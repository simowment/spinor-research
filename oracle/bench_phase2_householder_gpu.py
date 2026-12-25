"""Banc GPU Phase 2 : Duel souverain `Householder-WY` (`O(d)`, Triton `2+2` `ReWY`) vs `ModernTransformer` SOTA.

Exécute sur chemin réel (zéro mock) les 4 étapes de preuve de `reviews/phase2_householder_wy_design.md` :
  - **Stage 0 (`N0` GPU)** : parité exacte Triton `2+2` vs PyTorch `ReWY` (Fwd + Bwd) + micro-bench
    vitesse opérateur Triton `Householder-WY` vs `F.scaled_dot_product_attention` (FlashAttention-2)
    à `T in {1024, 2048, 4096, 8192}` (`B=16, H=8, d=64`, Fwd+Bwd).
  - **Stage 1 (`S_5` entraîné, `L_train=32 -> L_eval=512`)** : duel 2 couches sur `S_5` libre
    (`120` permutations) entre `Transformer_RoPE`, `DeltaNet_beta01` (`beta in [0, 1]`) et
    `HouseholderWY_nh2` (`beta in [0, 2], n_h=2`), avec exemples réels BON/MAUVAIS.
  - **Stage 2 (Duel prose `T=1024`, `35.4M` iso-params, temps mural égal)** :
    `ModernTransformer (B0_Gstack)` vs `HouseholderWY (n_h=1)` vs `HouseholderWY (n_h=2)` sur
    `FineWeb-2 FR` propre (`V=8192`, `FastMuon` + `Gstack L4->L8`), `DiaBLa P2`, générations `256` tok
    (`mean_d4`), **greffe préquentielle `TTT-FK` (`Kraft=1`, `0` coût train)** et exemples BON/MAUVAIS.
  - **Stage 3 (Passage à l'échelle contexte `T=4096`, temps mural égal)** :
    `ModernTransformer` vs `HouseholderWY (n_h=1)` à `T=4096` (débit `Ko/s`, `ms/st`, `VRAM`, `val_bpc`),
    + preuve inférence `O(1)` (`HouseholderWY`) vs `O(T)` KV (`Transformer`) jusqu'à `T=4096`.

Exécution locale CPU (`--n0-only`) :
    uv run --project oracle python -u oracle/bench_phase2_householder_gpu.py --n0-only
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle.bench_n2_unified import _cosine_lr, _seed_all, _sync
from oracle.bench_prose_duel_gpu import ModernTransformerLM
from oracle.data_cleanup import FastCurriculumBPE
from oracle.fast_optim import FastEmaRmsReadout, FastMuonAdamW, clip_grad_norm_fast
from oracle.householder_wy import (
    FLA_AVAILABLE,
    TRITON_AVAILABLE,
    HouseholderWYConfig,
    HouseholderWYLM,
    compute_matched_d_ff,
    householder_wy,
    run_householder_wy_n0,
)
from oracle.o1_memory_runtime import TttFkAdapter
from oracle.proto1_fast_latent import (
    Proto1Config,
    Proto1LanguageModel,
    _sample_next_token_nucleus,
)


def _distinct_n(ids: Sequence[int], n: int) -> float:
    """Calcule la fraction de n-grammes distincts (`distinct-n`) dans `ids`."""
    if len(ids) < n or n <= 0:
        return 1.0
    grams = {tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)}
    return float(len(grams)) / float(len(ids) - n + 1)


PROSE_PROMPTS: tuple[tuple[str, str], ...] = (
    ("A_sky", "Pourquoi le ciel est-il bleu en plein jour ? En physique, "),
    ("A_long", "Au début du vingtième siècle, les chercheurs européens ont découvert que "),
    ("F_ignorance", "Selon le traité inconnu du flurblop de Martinez publié en 1842, "),
    ("H_typos", "Pk le ciel é bleu kan il fé bo é ke le soleil brille ? "),
)


def _load_diabla_pairs(path: Path) -> list[tuple[str, str]]:
    """Charge les paires `(noisy, norm)` DiaBLa FR si le fichier existe."""
    if not path.exists():
        return []
    pairs: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        noisy = str(obj.get("original_text") or obj.get("orig") or obj.get("noisy") or "").strip()
        norm = str(obj.get("normalised_version") or obj.get("norm") or "").strip()
        if noisy and norm:
            pairs.append((noisy, norm))
    return pairs


def _compute_chunked_ce(
    hidden: Tensor,
    head_weight: Tensor,
    targets: Tensor,
    *,
    chunk_tok: int = 2048,
) -> Tensor:
    """Cross-entropy exacte découpée par blocs de tokens (évite le pic VRAM `[B, T, V]`)."""
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_t = targets.reshape(-1)
    n_tot = int(flat_t.numel())
    loss_sum = flat_h.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tot, chunk_tok):
        end = min(start + chunk_tok, n_tot)
        logits_c = F.linear(flat_h[start:end], head_weight)
        loss_sum = loss_sum + F.cross_entropy(logits_c.float(), flat_t[start:end], reduction="sum")
    return loss_sum / float(max(1, n_tot))


@torch.inference_mode()
def _eval_val_bpc_and_examples(
    model: nn.Module,
    val_tokens: Tensor,
    tokenizer: FastCurriculumBPE,
    *,
    seq_len: int,
    device: torch.device,
    max_windows: int = 24,
) -> dict[str, object]:
    """Évalue `val_bpc` (`raw`), `bpc` début/fin de contexte, et extrait 1 BON + 1 MAUVAIS exemple réel."""
    was_training = model.training
    model.eval()
    try:
        n_tok = int(val_tokens.numel())
        n_win = min(max_windows, max(1, (n_tok - 1) // seq_len))
        total_nll = 0.0
        total_bytes = 0
        early_nll = 0.0
        early_bytes = 0
        late_nll = 0.0
        late_bytes = 0
        early_cut = min(64, seq_len // 4)
        late_start = seq_len // 2

        win_scores: list[tuple[float, int, str, str, str]] = []
        for w in range(n_win):
            s = w * seq_len
            e = s + seq_len + 1
            if e > n_tok:
                break
            chunk = val_tokens[s:e].to(device=device, dtype=torch.long)
            x = chunk[:-1].unsqueeze(0)
            y = chunk[1:].unsqueeze(0)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                logits = model(x)
            per_tok = F.cross_entropy(logits[0].float(), y[0], reduction="none")  # [T]
            win_ids = chunk.tolist()
            n_bytes_win = max(1, len(tokenizer.decode_ids(win_ids[1:]).encode("utf-8")))
            n_bytes_early = max(
                1, len(tokenizer.decode_ids(win_ids[1 : early_cut + 1]).encode("utf-8"))
            )
            n_bytes_late = max(
                1, len(tokenizer.decode_ids(win_ids[late_start + 1 :]).encode("utf-8"))
            )

            w_nll = float(per_tok.sum().item())
            total_nll += w_nll
            total_bytes += n_bytes_win
            early_nll += float(per_tok[:early_cut].sum().item())
            early_bytes += n_bytes_early
            late_nll += float(per_tok[late_start:].sum().item())
            late_bytes += n_bytes_late

            win_bpc = (w_nll / math.log(2.0)) / float(n_bytes_win)
            # Garde un court extrait réel (prompt -> attendu -> prédit top-1) pour inspection qualitative.
            probe_i = min(48, seq_len - 12)
            pred_ids = logits[0, probe_i : probe_i + 12].argmax(dim=-1).tolist()
            prompt_txt = tokenizer.decode_ids(win_ids[:probe_i])[-140:]
            exp_txt = tokenizer.decode_ids(win_ids[probe_i + 1 : probe_i + 13])
            pred_txt = tokenizer.decode_ids(pred_ids)
            win_scores.append((win_bpc, w, prompt_txt, exp_txt, pred_txt))

        val_bpc = (total_nll / math.log(2.0)) / float(max(1, total_bytes))
        bpc_early = (early_nll / math.log(2.0)) / float(max(1, early_bytes))
        bpc_late = (late_nll / math.log(2.0)) / float(max(1, late_bytes))

        win_scores.sort(key=lambda r: r[0])
        good_ex = None
        bad_ex = None
        if win_scores:
            g = win_scores[0]
            b = win_scores[-1]
            good_ex = {"bpc": round(g[0], 4), "prompt": g[2], "expected": g[3], "predicted": g[4]}
            bad_ex = {"bpc": round(b[0], 4), "prompt": b[2], "expected": b[3], "predicted": b[4]}

        return {
            "val_bpc": round(val_bpc, 4),
            "bpc_early": round(bpc_early, 4),
            "bpc_late": round(bpc_late, 4),
            "delta_long": round(bpc_early - bpc_late, 4),
            "n_windows": len(win_scores),
            "example_good": good_ex,
            "example_bad": bad_ex,
        }
    finally:
        if was_training:
            model.train()


@torch.inference_mode()
def _eval_diabla_p2(
    model: nn.Module,
    pairs: Sequence[tuple[str, str]],
    tokenizer: FastCurriculumBPE,
    *,
    seq_len: int,
    device: torch.device,
    max_pairs: int = 200,
) -> dict[str, object]:
    """Évalue `DiaBLa P2` (bruité vs normalisé) avec 1 BON + 1 MAUVAIS exemple réel."""
    if not pairs:
        return {"n_pairs": 0, "noisy_bpc": 0.0, "norm_bpc": 0.0}
    was_training = model.training
    model.eval()
    try:
        sub = list(pairs[:max_pairs])
        noisy_nll = 0.0
        noisy_b = 0
        norm_nll = 0.0
        norm_b = 0
        scored: list[tuple[float, str, str]] = []
        for noisy, norm in sub:
            for is_noisy, text in ((True, noisy), (False, norm)):
                ids = [i for i in tokenizer.encode_docs([text]) if i != tokenizer.eos_id][
                    : seq_len + 1
                ]
                if len(ids) < 2:
                    continue
                t_ids = torch.tensor([ids], device=device, dtype=torch.long)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
                ):
                    logits = model(t_ids[:, :-1])
                nll = float(
                    F.cross_entropy(logits[0].float(), t_ids[0, 1:], reduction="sum").item()
                )
                n_bytes = max(1, len(tokenizer.decode_ids(ids[1:]).encode("utf-8")))
                if is_noisy:
                    noisy_nll += nll
                    noisy_b += n_bytes
                    scored.append(((nll / math.log(2.0)) / float(n_bytes), noisy, norm))
                else:
                    norm_nll += nll
                    norm_b += n_bytes
        scored.sort(key=lambda r: r[0])
        return {
            "n_pairs": len(sub),
            "noisy_bpc": round((noisy_nll / math.log(2.0)) / float(max(1, noisy_b)), 4),
            "norm_bpc": round((norm_nll / math.log(2.0)) / float(max(1, norm_b)), 4),
            "example_good": {
                "bpc": round(scored[0][0], 4),
                "noisy": scored[0][1],
                "norm": scored[0][2],
            }
            if scored
            else None,
            "example_bad": {
                "bpc": round(scored[-1][0], 4),
                "noisy": scored[-1][1],
                "norm": scored[-1][2],
            }
            if scored
            else None,
        }
    finally:
        if was_training:
            model.train()


@torch.inference_mode()
def _eval_ttt_fk_on_model(
    model: HouseholderWYLM | Proto1LanguageModel,
    val_tokens: Tensor,
    tokenizer: FastCurriculumBPE,
    *,
    seq_len: int,
    device: torch.device,
    n_windows: int = 8,
) -> dict[str, object]:
    """Mesure le gain réel `TTT-FK` (`Kraft=1`, `0` coût train) sur les états cachés du modèle entraîné."""
    was_training = model.training
    model.eval()
    try:
        ttt = TttFkAdapter(
            vocab_size=model.vocab_size,
            d_model=model.cfg.d_model,
            alpha=0.20,
            gamma_n=0.02,
            gamma_fs=0.005,
            device=device,
        )
        n_tok = int(val_tokens.numel())
        bits_slow = 0.0
        bits_ttt = 0.0
        total_bytes = 0
        max_kraft_err = 0.0

        for w in range(min(n_windows, max(1, (n_tok - 1) // seq_len))):
            s = w * seq_len
            e = s + seq_len + 1
            if e > n_tok:
                break
            chunk = val_tokens[s:e].to(device=device, dtype=torch.long)
            x = chunk[:-1].unsqueeze(0)
            y = chunk[1:]
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                logits, hidden = model.forward_logits_and_hidden(x)
            z_slow = logits[0].float()
            phi = hidden[0].float()
            # NLL base (slow)
            nll_s = float(F.cross_entropy(z_slow, y, reduction="sum").item()) / math.log(2.0)
            bits_slow += nll_s

            ttt.reset_doc(reset_sigma=True, reset_pi=True)
            win_bits_ttt = 0.0
            for start in range(0, seq_len, 32):
                end = min(start + 32, seq_len)
                _, stats = ttt.predict_and_update_chunk(
                    z_slow[start:end], phi[start:end], y[start:end]
                )
                win_bits_ttt += stats["mean_nll_bits"] * float(end - start)
                max_kraft_err = max(max_kraft_err, stats["kraft_err"])
            bits_ttt += win_bits_ttt
            total_bytes += max(1, len(tokenizer.decode_ids(chunk[1:].tolist()).encode("utf-8")))

        bpc_slow = bits_slow / float(max(1, total_bytes))
        bpc_ttt = bits_ttt / float(max(1, total_bytes))
        return {
            "bpc_before_ttt": round(bpc_slow, 4),
            "bpc_after_ttt": round(bpc_ttt, 4),
            "delta_bpc_ttt": round(bpc_ttt - bpc_slow, 4),
            "max_kraft_err": max_kraft_err,
            "n_windows": min(n_windows, max(1, (n_tok - 1) // seq_len)),
        }
    finally:
        if was_training:
            model.train()


@torch.inference_mode()
def _generate_prose_samples(
    model: HouseholderWYLM | Proto1LanguageModel,
    tokenizer: FastCurriculumBPE,
    *,
    device: torch.device,
    max_new_tokens: int = 128,
) -> dict[str, object]:
    """Génère des continuations réelles (`temperature=0.7, top_p=0.9`) et calcule `mean_d4`."""
    was_training = model.training
    model.eval()
    try:
        samples: dict[str, dict[str, object]] = {}
        d4_list: list[float] = []
        for name, prompt in PROSE_PROMPTS:
            ids = [i for i in tokenizer.encode_docs([prompt]) if i != tokenizer.eos_id]
            if not ids:
                ids = [0]
            if isinstance(model, HouseholderWYLM):
                st = model.init_decode_states(1, device, torch.float32)
                last_logits: Tensor | None = None
                for tid in ids:
                    t1 = torch.tensor([tid], device=device, dtype=torch.long)
                    last_logits, _, st = model.step_decode(t1, st)
                assert last_logits is not None
                gen_ids: list[int] = []
                for _ in range(max_new_tokens):
                    nxt = _sample_next_token_nucleus(
                        last_logits.float(), temperature=0.7, top_p=0.9
                    )
                    nxt_id = int(nxt.item())
                    gen_ids.append(nxt_id)
                    last_logits, _, st = model.step_decode(nxt.reshape(1), st)
            else:
                seq = list(ids)
                gen_ids = []
                for _ in range(max_new_tokens):
                    x_in = torch.tensor(
                        [seq[-model.cfg.max_seq_len :]], device=device, dtype=torch.long
                    )
                    with torch.amp.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=(device.type == "cuda"),
                    ):
                        logits = model(x_in)
                    nxt = _sample_next_token_nucleus(
                        logits[:, -1, :].float(), temperature=0.7, top_p=0.9
                    )
                    nxt_id = int(nxt.item())
                    gen_ids.append(nxt_id)
                    seq.append(nxt_id)
            text_out = tokenizer.decode_ids(gen_ids)
            d4 = float(_distinct_n(gen_ids, 4))
            d4_list.append(d4)
            samples[name] = {"prompt": prompt, "output": text_out[:320], "d4": round(d4, 4)}
        return {"mean_d4": round(sum(d4_list) / max(1, len(d4_list)), 4), "samples": samples}
    finally:
        if was_training:
            model.train()


# ============================================================================
# Stage 0 : Micro-benchmark Triton 2+2 vs FlashAttention-2 (SDPA) sur GPU
# ============================================================================
def run_stage0_operator_microbench(device: torch.device) -> dict[str, object]:
    """Mesure Fwd+Bwd `Householder-WY` Triton `2+2` vs `F.scaled_dot_product_attention` à `T=1024..8192`."""
    n0_rep = run_householder_wy_n0()
    if device.type != "cuda" or not TRITON_AVAILABLE:
        return {"n0": n0_rep, "operator_bench": []}

    rows: list[dict[str, object]] = []
    bsz, nh, dk = 8, 8, 64  # B*H = 64 (>= 58 SMs L4) et tient confortablement à T=8192 sur L4 24 Go
    for seq_len in (1024, 2048, 4096, 8192):
        # Ajuste B à T=8192 si VRAM serrée
        b_cur = bsz if seq_len <= 4096 else 4
        q = F.normalize(
            torch.randn(b_cur, nh, seq_len, dk, device=device, dtype=torch.float32), dim=-1
        ).to(torch.bfloat16)
        k = F.normalize(
            torch.randn(b_cur, nh, seq_len, dk, device=device, dtype=torch.float32), dim=-1
        ).to(torch.bfloat16)
        v = torch.randn(b_cur, nh, seq_len, dk, device=device, dtype=torch.bfloat16)
        beta = 1.5 * torch.rand(b_cur, nh, seq_len, device=device, dtype=torch.float32)
        g = -0.05 * torch.rand(b_cur, nh, seq_len, device=device, dtype=torch.float32)
        dy = torch.randn_like(v)

        def _bench_fn(
            is_wy: bool,
            q_ref: Tensor = q,
            k_ref: Tensor = k,
            v_ref: Tensor = v,
            b_ref: Tensor = beta,
            g_ref: Tensor = g,
            dy_ref: Tensor = dy,
            n_warmup: int = 3,
            n_iters: int = 10,
        ) -> tuple[float, float]:
            torch.cuda.reset_peak_memory_stats(device)
            for _ in range(n_warmup):
                q_i = q_ref.detach().requires_grad_(True)
                k_i = k_ref.detach().requires_grad_(True)
                v_i = v_ref.detach().requires_grad_(True)
                if is_wy:
                    b_i = b_ref.detach().requires_grad_(True)
                    g_i = g_ref.detach().requires_grad_(True)
                    y_i, _ = householder_wy(q_i, k_i, v_i, b_i, g_i, chunk_size=64, use_triton=True)
                else:
                    y_i = F.scaled_dot_product_attention(q_i, k_i, v_i, is_causal=True)
                (y_i * dy_ref).sum().backward()  # type: ignore[no-untyped-call]
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(n_iters):
                q_i = q_ref.detach().requires_grad_(True)
                k_i = k_ref.detach().requires_grad_(True)
                v_i = v_ref.detach().requires_grad_(True)
                if is_wy:
                    b_i = b_ref.detach().requires_grad_(True)
                    g_i = g_ref.detach().requires_grad_(True)
                    y_i, _ = householder_wy(q_i, k_i, v_i, b_i, g_i, chunk_size=64, use_triton=True)
                else:
                    y_i = F.scaled_dot_product_attention(q_i, k_i, v_i, is_causal=True)
                (y_i * dy_ref).sum().backward()  # type: ignore[no-untyped-call]
            _sync(device)
            ms = 1000.0 * (time.perf_counter() - t0) / float(n_iters)
            vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            return ms, vram_mb

        fa_ms, fa_vram = _bench_fn(is_wy=False)
        wy_ms, wy_vram = _bench_fn(is_wy=True)
        speedup = fa_ms / max(wy_ms, 1e-6)
        row: dict[str, object] = {
            "T": seq_len,
            "B": b_cur,
            "H": nh,
            "d": dk,
            "fa2_ms": round(fa_ms, 3),
            "wy_triton_ms": round(wy_ms, 3),
            "speedup_wy_vs_fa2": round(speedup, 3),
            "fa2_vram_mb": round(fa_vram, 1),
            "wy_vram_mb": round(wy_vram, 1),
        }
        rows.append(row)
        print(
            f"  [STAGE0 OP T={seq_len:4d} B={b_cur}] FA2={fa_ms:6.3f}ms ({fa_vram:6.1f}MB) | "
            f"WY-Triton={wy_ms:6.3f}ms ({wy_vram:6.1f}MB) | speedup={speedup:5.2f}x",
            flush=True,
        )
    return {"n0": n0_rep, "operator_bench": rows}


# ============================================================================
# Stage 1 : Suivi d'état S_5 libre entraîné (L_train = 32 -> L_eval = 512)
# ============================================================================
def _make_s5_batch(
    rng: random.Random,
    all_s5: list[tuple[int, ...]],
    perm_to_id: dict[tuple[int, ...], int],
    *,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Génère un lot `(x_tokens, y_cum_state)` sur `S_5` libre (`120` classes)."""
    xs = torch.empty((batch_size, seq_len), dtype=torch.long)
    ys = torch.empty((batch_size, seq_len), dtype=torch.long)
    for b in range(batch_size):
        cur: tuple[int, ...] = (0, 1, 2, 3, 4)
        for t in range(seq_len):
            p_id = rng.randrange(120)
            p = all_s5[p_id]
            cur = tuple(cur[p[i]] for i in range(5))
            xs[b, t] = p_id
            ys[b, t] = perm_to_id[cur]
    return xs.to(device), ys.to(device)


def run_stage1_s5_trained_probe(
    device: torch.device, *, steps: int = 500, seed: int = 0
) -> dict[str, object]:
    """Entraîne 3 modèles 2 couches (`Transformer_RoPE`, `DeltaNet_beta01`, `HouseholderWY_nh2`) sur `S_5`."""
    all_s5 = list(itertools.permutations(range(5)))
    perm_to_id = {p: i for i, p in enumerate(all_s5)}
    rng_eval = random.Random(seed + 999)
    x_id, y_id = _make_s5_batch(
        rng_eval, all_s5, perm_to_id, batch_size=32, seq_len=32, device=device
    )
    x_ood, y_ood = _make_s5_batch(
        rng_eval, all_s5, perm_to_id, batch_size=16, seq_len=512, device=device
    )

    results: dict[str, object] = {}
    for arm in ("Transformer_RoPE", "DeltaNet_beta01", "HouseholderWY_nh2"):
        _seed_all(seed)
        rng_tr = random.Random(seed + 17)
        if arm == "Transformer_RoPE":
            model: nn.Module = ModernTransformerLM(
                vocab_size=120, d_model=128, n_layers=2, n_heads=2, d_ff=256
            ).to(device)
        elif arm == "DeltaNet_beta01":
            cfg_dn = HouseholderWYConfig(
                vocab_size=120,
                d_model=128,
                n_layers=2,
                n_heads=2,
                d_ff=256,
                n_h=1,
                use_conv=False,
                beta_max=1.0,
                use_triton=(device.type == "cuda"),
            )
            model = HouseholderWYLM(cfg_dn).to(device)
        else:
            cfg_hw = HouseholderWYConfig(
                vocab_size=120,
                d_model=128,
                n_layers=2,
                n_heads=2,
                d_ff=256,
                n_h=2,
                use_conv=False,
                beta_max=2.0,
                use_triton=(device.type == "cuda"),
            )
            model = HouseholderWYLM(cfg_hw).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        t0 = time.perf_counter()
        model.train()
        for step in range(steps):
            # Curriculum progressif sur longueur (L=4 -> 8 -> 16 -> 32) pour apprendre la table S_5.
            frac = float(step) / float(max(1, steps))
            cur_l = 4 if frac < 0.25 else (8 if frac < 0.5 else (16 if frac < 0.75 else 32))
            xb, yb = _make_s5_batch(
                rng_tr, all_s5, perm_to_id, batch_size=64, seq_len=cur_l, device=device
            )
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                logits = model(xb)
                loss = F.cross_entropy(logits.reshape(-1, 120).float(), yb.reshape(-1))
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            _ = step

        model.eval()
        with torch.inference_mode():
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                pred_id = model(x_id).argmax(dim=-1)
                pred_ood = model(x_ood).argmax(dim=-1)
            acc_id = float((pred_id == y_id).float().mean().item())
            acc_ood = float((pred_ood == y_ood).float().mean().item())
            acc_ood_tail = float((pred_ood[:, 256:] == y_ood[:, 256:]).float().mean().item())
            # 1 exemple BON et 1 exemple MAUVAIS sur L=512
            good_idx = None
            bad_idx = None
            for t_i in range(512):
                ok = int(pred_ood[0, t_i].item()) == int(y_ood[0, t_i].item())
                if ok and good_idx is None:
                    good_idx = t_i
                if not ok and bad_idx is None:
                    bad_idx = t_i
                if good_idx is not None and bad_idx is not None:
                    break
            ex_good = (
                {
                    "pos": good_idx,
                    "expected_perm": list(all_s5[int(y_ood[0, good_idx].item())]),
                    "pred_perm": list(all_s5[int(pred_ood[0, good_idx].item())]),
                }
                if good_idx is not None
                else None
            )
            ex_bad = (
                {
                    "pos": bad_idx,
                    "expected_perm": list(all_s5[int(y_ood[0, bad_idx].item())]),
                    "pred_perm": list(all_s5[int(pred_ood[0, bad_idx].item())]),
                }
                if bad_idx is not None
                else None
            )

        wall = round(time.perf_counter() - t0, 2)
        results[arm] = {
            "steps": steps,
            "wall_s": wall,
            "acc_L32_id": round(acc_id, 4),
            "acc_L512_ood": round(acc_ood, 4),
            "acc_L256_512_tail": round(acc_ood_tail, 4),
            "example_good": ex_good,
            "example_bad": ex_bad,
        }
        print(
            f"  [STAGE1 S5] {arm:18s} wall={wall:5.1f}s | L32={acc_id:.4f} | "
            f"L512={acc_ood:.4f} | tail[256:512]={acc_ood_tail:.4f}",
            flush=True,
        )
    return results


# ============================================================================
# Stages 2 & 3 : Duel prose T=1024 et T=4096 (temps mural GPU strictement égal)
# ============================================================================
class _HiddenTrunk(nn.Module):
    """Enveloppe `forward` pure retournant `hidden_normed [B, T, D]` (0 double `lm_head`, 100 % `torch.compile`)."""

    def __init__(self, model: HouseholderWYLM | Proto1LanguageModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, token_ids: Tensor) -> Tensor:
        if isinstance(self.model, HouseholderWYLM):
            return self.model.forward_hidden(token_ids)
        # Passe avant tronc `Proto1LanguageModel` sans matmul `head`.
        h = self.model.emb(token_ids)
        if self.model.engram is not None:
            h = h + self.model.engram(token_ids, target_dtype=h.dtype)
        cos, sin = self.model._get_rope(token_ids.shape[1], token_ids.device)
        for blk in self.model.blocks:
            h = blk(h, cos, sin)
        h_normed: Tensor = self.model.norm_f(h)
        return h_normed


def _train_one_arm(
    arm_name: str,
    *,
    train_tokens: Tensor,
    val_tokens: Tensor,
    tokenizer: FastCurriculumBPE,
    diabla_pairs: Sequence[tuple[str, str]],
    seq_len: int,
    wall_budget_s: float,
    eff_tokens_per_step: int,
    micro_batch_size: int,
    use_gstack: bool,
    device: torch.device,
    seed: int,
) -> dict[str, object]:
    """Entraîne un bras (`ModernTransformer` ou `HouseholderWY`) à budget temps mural strictement égal."""
    _seed_all(seed)
    vocab_size = tokenizer.vocab_size
    n_train = int(train_tokens.numel())

    def _build_model(n_layers: int) -> HouseholderWYLM | Proto1LanguageModel:
        if arm_name == "ModernTransformer":
            cfg_tf = Proto1Config(
                vocab_size=vocab_size,
                d_model=512,
                n_layers=n_layers,
                n_heads=8,
                d_ff=1536,
                max_seq_len=max(1024, seq_len),
                use_engram=False,
                use_sc_cpc=False,
            )
            return Proto1LanguageModel(cfg_tf).to(device)
        nh_val = 2 if "nh2" in arm_name else 1
        dff = compute_matched_d_ff(
            vocab_size=vocab_size, d_model=512, n_layers=8, n_heads=8, n_h=nh_val
        )
        cfg_wy = HouseholderWYConfig(
            vocab_size=vocab_size,
            d_model=512,
            n_layers=n_layers,
            n_heads=8,
            d_ff=dff,
            n_h=nh_val,
            use_triton=(device.type == "cuda"),
        )
        return HouseholderWYLM(cfg_wy).to(device)

    cur_layers = 4 if use_gstack else 8
    cur_seq = 256 if (use_gstack and seq_len == 1024) else seq_len
    model = _build_model(cur_layers)
    n_params_init = sum(p.numel() for p in model.parameters())

    def _compile_hidden(m: HouseholderWYLM | Proto1LanguageModel) -> nn.Module:
        trunk = _HiddenTrunk(m)
        if device.type == "cuda":
            return torch.compile(trunk)  # type: ignore[return-value]
        return trunk

    run_hidden = _compile_hidden(model)
    opt = FastMuonAdamW(model, lr_muon=0.02, lr_adam=3e-3, wd_muon=0.01, wd_adam=0.01)
    ema = FastEmaRmsReadout(model, tau_ema=80.0, tau_rms=40.0)

    gstack_switch_s = wall_budget_s * 0.35 if use_gstack else -1.0
    gstack_done = not use_gstack
    gstack_step = 0
    init_compile_s = 0.0
    mid_compile_s = 0.0
    step = 0
    tokens_seen = 0
    last_loss = 0.0

    # Warmup / compile séparé AVANT t_start (audit #2 : ne jamais soustraire init_compile_s à elapsed !).
    _sync(device)
    t_c0 = time.perf_counter()
    x_w = (
        train_tokens[: micro_batch_size * (cur_seq + 1)]
        .view(micro_batch_size, cur_seq + 1)
        .to(device=device, dtype=torch.long)
    )
    opt.zero_grad()
    with torch.amp.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
    ):
        h_w = run_hidden(x_w[:, :-1])
        l_w = _compute_chunked_ce(h_w, model.head.weight, x_w[:, 1:])
    l_w.backward()  # type: ignore[no-untyped-call]
    opt.zero_grad()
    _sync(device)
    init_compile_s = time.perf_counter() - t_c0

    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    t_start = time.perf_counter()
    gen = torch.Generator(device="cpu").manual_seed(seed + 101)

    while True:
        elapsed = time.perf_counter() - t_start - mid_compile_s
        if elapsed >= wall_budget_s:
            break

        if not gstack_done and elapsed >= gstack_switch_s:
            _sync(device)
            t_g0 = time.perf_counter()
            del run_hidden, opt, ema
            if device.type == "cuda":
                torch.cuda.empty_cache()
            big_model = _build_model(8)
            if isinstance(big_model, HouseholderWYLM) and isinstance(model, HouseholderWYLM):
                big_model.grow_gstack_from(model)
            elif isinstance(big_model, Proto1LanguageModel) and isinstance(
                model, Proto1LanguageModel
            ):
                with torch.no_grad():
                    big_model.emb.weight.copy_(model.emb.weight)
                    big_model.norm_f.weight.copy_(model.norm_f.weight)
                    big_model.head.weight.copy_(model.head.weight)
                    for idx in range(8):
                        big_model.blocks[idx].load_state_dict(model.blocks[idx % 4].state_dict())
            model = big_model
            cur_seq = seq_len
            run_hidden = _compile_hidden(model)
            opt = FastMuonAdamW(model, lr_muon=0.02, lr_adam=3e-3, wd_muon=0.01, wd_adam=0.01)
            ema = FastEmaRmsReadout(model, tau_ema=80.0, tau_rms=40.0)
            gstack_done = True
            gstack_step = step
            # Warmup compilation phase L8/T1024
            x_w2 = (
                train_tokens[: micro_batch_size * (cur_seq + 1)]
                .view(micro_batch_size, cur_seq + 1)
                .to(device=device, dtype=torch.long)
            )
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                h_w2 = run_hidden(x_w2[:, :-1])
                l_w2 = _compute_chunked_ce(h_w2, model.head.weight, x_w2[:, 1:])
            l_w2.backward()  # type: ignore[no-untyped-call]
            opt.zero_grad()
            _sync(device)
            mid_compile_s += time.perf_counter() - t_g0
            print(
                f"  [{arm_name}] Gstack L4->L8 T={cur_seq} step={step} wall={elapsed:.1f}s",
                flush=True,
            )

        # Schedule LR basé sur la progression murale (équitable entre architectures à ms/step différents).
        prog = min(1.0, max(0.0, elapsed / max(wall_budget_s, 1e-6)))
        lr_scale = _cosine_lr(int(prog * 1000), 1000, 40)
        opt.set_lr_scale(lr_scale)
        opt.zero_grad()

        cur_ga = max(1, eff_tokens_per_step // (micro_batch_size * cur_seq))
        step_loss = 0.0
        for _ in range(cur_ga):
            starts = torch.randint(0, n_train - cur_seq - 1, (micro_batch_size,), generator=gen)
            batch_list = [train_tokens[int(s_i) : int(s_i) + cur_seq + 1] for s_i in starts]
            batch = torch.stack(batch_list, dim=0).to(device=device, dtype=torch.long)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                h_out = run_hidden(batch[:, :-1])
                loss = _compute_chunked_ce(h_out, model.head.weight, batch[:, 1:]) / float(cur_ga)
            loss.backward()  # type: ignore[no-untyped-call]
            step_loss += float(loss.item())
            tokens_seen += micro_batch_size * cur_seq

        clip_grad_norm_fast(model.parameters(), 1.0)
        opt.step()
        ema.update()
        last_loss = step_loss
        step += 1

    _sync(device)
    wall_excl = time.perf_counter() - t_start - mid_compile_s
    compile_s = init_compile_s + mid_compile_s
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)
        if device.type == "cuda"
        else 0.0
    )
    n_params_final = sum(p.numel() for p in model.parameters())

    eval_raw = _eval_val_bpc_and_examples(
        model, val_tokens, tokenizer, seq_len=seq_len, device=device
    )
    stash = ema.apply_and_stash()
    eval_ema = _eval_val_bpc_and_examples(
        model, val_tokens, tokenizer, seq_len=seq_len, device=device
    )
    diabla_res = _eval_diabla_p2(model, diabla_pairs, tokenizer, seq_len=seq_len, device=device)
    ttt_res = _eval_ttt_fk_on_model(model, val_tokens, tokenizer, seq_len=seq_len, device=device)
    gen_res = _generate_prose_samples(model, tokenizer, device=device, max_new_tokens=96)
    ema.restore(stash)
    del run_hidden, opt, ema, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ms_per_step = 1000.0 * wall_excl / float(max(1, step))
    tok_per_s = float(tokens_seen) / max(wall_excl, 1e-6)
    print(
        f"  [{arm_name} T={seq_len}] params={n_params_final:,} steps={step} wall={wall_excl:.1f}s "
        f"(comp={compile_s:.1f}s) {ms_per_step:.1f}ms/st {tok_per_s / 1000:.1f}Ktok/s VRAM={peak_vram_gb:.2f}G "
        f"bpc_raw={eval_raw['val_bpc']} bpc_ema={eval_ema['val_bpc']} "
        f"TTT={ttt_res['bpc_before_ttt']}->{ttt_res['bpc_after_ttt']} "
        f"P2={diabla_res['noisy_bpc']} d4={gen_res['mean_d4']}",
        flush=True,
    )
    return {
        "arm": arm_name,
        "seq_len": seq_len,
        "n_params_init": n_params_init,
        "n_params_final": n_params_final,
        "steps": step,
        "gstack_step": gstack_step,
        "wall_s_excl_compile": round(wall_excl, 2),
        "compile_s": round(compile_s, 2),
        "ms_per_step": round(ms_per_step, 2),
        "tok_per_s": round(tok_per_s, 1),
        "tokens_seen": tokens_seen,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "last_loss": round(last_loss, 4),
        "eval_raw": eval_raw,
        "eval_ema": eval_ema,
        "diabla_p2": diabla_res,
        "ttt_fk": ttt_res,
        "generations": gen_res,
    }


@torch.inference_mode()
def _bench_o1_vs_ot_inference(device: torch.device) -> dict[str, object]:
    """Compare VRAM & latence d'inférence `HouseholderWY (O(1))` vs `ModernTransformer (O(T))` à `T=4096`."""
    dff = compute_matched_d_ff(n_h=1)
    wy = (
        HouseholderWYLM(HouseholderWYConfig(d_ff=dff, n_h=1, use_triton=(device.type == "cuda")))
        .to(device)
        .eval()
    )
    tf = (
        Proto1LanguageModel(
            Proto1Config(
                vocab_size=8192,
                d_model=512,
                n_layers=8,
                n_heads=8,
                d_ff=1536,
                max_seq_len=4096,
                use_engram=False,
                use_sc_cpc=False,
            )
        )
        .to(device)
        .eval()
    )

    # Mesure Householder-WY en streaming O(1) sur 512..4096 tokens
    wy_states = wy.init_decode_states(1, device, torch.float32)
    wy_state_bytes = sum(
        st.s_mat.numel() * st.s_mat.element_size()
        + (0 if st.conv_q is None else st.conv_q.numel() * st.conv_q.element_size())
        + (0 if st.conv_k is None else st.conv_k.numel() * st.conv_k.element_size())
        + (0 if st.conv_v is None else st.conv_v.numel() * st.conv_v.element_size())
        for st in wy_states
    )
    tok1 = torch.zeros((1,), device=device, dtype=torch.long)
    for _ in range(5):
        _, _, wy_states = wy.step_decode(tok1, wy_states)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(128):
        _, _, wy_states = wy.step_decode(tok1, wy_states)
    _sync(device)
    wy_ms_per_tok = 1000.0 * (time.perf_counter() - t0) / 128.0

    # Empreinte KV théorique exacte du Transformer (8 couches, 8 têtes, d_h=64, K+V bf16)
    tf_kv_bytes_4096 = 8 * 2 * 8 * 4096 * 64 * 2
    tf_kv_bytes_32768 = 8 * 2 * 8 * 32768 * 64 * 2
    # Latence 1 pas forward Transformer à T=4096 (référence)
    x_4k = torch.zeros((1, 4096), device=device, dtype=torch.long)
    with torch.amp.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
    ):
        _ = tf(x_4k)
    _sync(device)
    t1 = time.perf_counter()
    with torch.amp.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
    ):
        _ = tf(x_4k)
    _sync(device)
    tf_prefill_4k_ms = 1000.0 * (time.perf_counter() - t1)

    return {
        "wy_state_bytes_o1": wy_state_bytes,
        "wy_state_mb_o1": round(wy_state_bytes / (1024.0 * 1024.0), 3),
        "wy_decode_ms_per_tok": round(wy_ms_per_tok, 3),
        "tf_kv_mb_at_4k": round(tf_kv_bytes_4096 / (1024.0 * 1024.0), 3),
        "tf_kv_mb_at_32k": round(tf_kv_bytes_32768 / (1024.0 * 1024.0), 3),
        "kv_compression_at_4k": round(tf_kv_bytes_4096 / max(1, wy_state_bytes), 2),
        "kv_compression_at_32k": round(tf_kv_bytes_32768 / max(1, wy_state_bytes), 2),
        "tf_prefill_4k_ms": round(tf_prefill_4k_ms, 2),
    }


def main() -> None:
    """Point d'entrée CLI du banc Phase 2 (`--n0-only` ou duel GPU complet)."""
    ap = argparse.ArgumentParser(
        description="Banc GPU Phase 2 : Householder-WY vs ModernTransformer"
    )
    ap.add_argument("--n0-only", action="store_true")
    ap.add_argument("--train-txt", type=Path, default=Path("data/cache/p2_clean_fr_train.txt"))
    ap.add_argument("--val-txt", type=Path, default=Path("data/cache/p2_clean_fr_val.txt"))
    ap.add_argument(
        "--diabla-jsonl", type=Path, default=Path("data/corpora/diabla/diabla_noisy_fr.jsonl")
    )
    ap.add_argument("--wall-1k-s", type=float, default=150.0)
    ap.add_argument("--wall-4k-s", type=float, default=120.0)
    ap.add_argument("--s5-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/research/results/bench_phase2_householder_gpu.json"),
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.n0_only:
        rep_n0 = run_householder_wy_n0()
        print(
            f"[BENCH PHASE2 N0] all_pass={rep_n0['all_n0_pass']} elapsed={rep_n0['elapsed_seconds']}s",
            flush=True,
        )
        if not rep_n0["all_n0_pass"]:
            raise SystemExit(1)
        return

    t_all = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    vram_tot = (
        round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0**3), 2)
        if device.type == "cuda"
        else 0.0
    )
    print(
        f"[PHASE2 START] device={device} ({gpu_name}, {vram_tot} GB) "
        f"triton={TRITON_AVAILABLE} fla={FLA_AVAILABLE}",
        flush=True,
    )

    stage0 = run_stage0_operator_microbench(device)
    if not bool(stage0["n0"]["all_n0_pass"]):  # type: ignore[index]
        raise RuntimeError(f"Stage 0 N0 FAIL: {stage0['n0']}")

    stage1: dict[str, object] = (
        run_stage1_s5_trained_probe(device, steps=args.s5_steps, seed=args.seed)
        if args.s5_steps > 0
        else {"skipped": True, "constructive_s5_512": stage0["n0"]["gate3_s5_512"]}  # type: ignore[index]
    )

    train_text = args.train_txt.read_text(encoding="utf-8", errors="replace")
    val_text = args.val_txt.read_text(encoding="utf-8", errors="replace")
    diabla_pairs = _load_diabla_pairs(args.diabla_jsonl)

    train_docs = [d for d in train_text.split("\n\n---\n\n") if d.strip()]
    val_docs = [d for d in val_text.split("\n\n---\n\n") if d.strip()]
    t_bpe = time.perf_counter()
    bpe_path = args.out.parent / "phase2_bpe_v8192.json"
    tokenizer = FastCurriculumBPE.fit_or_load(
        train_docs, cache_path=bpe_path, vocab_size=8192, fit_sample_bytes=16 * 1024 * 1024
    )
    train_ids = torch.tensor(tokenizer.encode_docs(train_docs), dtype=torch.int32)
    val_ids = torch.tensor(tokenizer.encode_docs(val_docs), dtype=torch.int32)
    print(
        f"[PHASE2 BPE] V={tokenizer.vocab_size} train_tok={train_ids.numel():,} "
        f"val_tok={val_ids.numel():,} diabla={len(diabla_pairs)} ({time.perf_counter() - t_bpe:.1f}s)",
        flush=True,
    )

    stage2_1k: dict[str, object] = {}
    for arm in ("ModernTransformer", "HouseholderWY_nh1", "HouseholderWY_nh2"):
        stage2_1k[arm] = _train_one_arm(
            arm,
            train_tokens=train_ids,
            val_tokens=val_ids,
            tokenizer=tokenizer,
            diabla_pairs=diabla_pairs,
            seq_len=1024,
            wall_budget_s=args.wall_1k_s,
            eff_tokens_per_step=65_536,
            micro_batch_size=32,
            use_gstack=True,
            device=device,
            seed=args.seed,
        )

    stage3_4k: dict[str, object] = {}
    for arm in ("ModernTransformer", "HouseholderWY_nh1"):
        stage3_4k[arm] = _train_one_arm(
            arm,
            train_tokens=train_ids,
            val_tokens=val_ids,
            tokenizer=tokenizer,
            diabla_pairs=diabla_pairs,
            seq_len=4096,
            wall_budget_s=args.wall_4k_s,
            eff_tokens_per_step=65_536,
            micro_batch_size=4,
            use_gstack=False,
            device=device,
            seed=args.seed,
        )

    o1_inf = _bench_o1_vs_ot_inference(device)

    total_s = round(time.perf_counter() - t_all, 2)
    report: dict[str, object] = {
        "experiment_id": "PHASE2_HOUSEHOLDER_WY_GPU_DUEL",
        "meta": {
            "gpu_name": gpu_name,
            "vram_gb": vram_tot,
            "triton_available": TRITON_AVAILABLE,
            "seed": args.seed,
            "wall_1k_s": args.wall_1k_s,
            "wall_4k_s": args.wall_4k_s,
            "s5_steps": args.s5_steps,
            "total_elapsed_s": total_s,
        },
        "stage0_operator": stage0,
        "stage1_s5_trained": stage1,
        "stage2_duel_1k": stage2_1k,
        "stage3_duel_4k": stage3_4k,
        "o1_vs_ot_inference": o1_inf,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[PHASE2 DONE] {total_s}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
