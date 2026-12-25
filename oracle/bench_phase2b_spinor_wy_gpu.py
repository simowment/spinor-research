"""Banc GPU Phase 2B : `Looped Contracting Spinor-WY` (`D4`, Axes A, B, C).

Implémente exactement le protocole Rev 2 audité (`reviews/phase2b_looped_spinor_wy_design.md`
et `reviews/phase2b_looped_spinor_wy_audit.md`) sur chemin réel (zéro mock) :
  - 6 bras orthogonaux (`~30.78M–31.76M`, `T=4096`, `120 s` muraux/bras, `seed=0`) :
    `A0_base_wy`, `A1_spinor_k1`, `A2_loop_k3`, `B1_light23`, `B2_pure0`, `C1_hybrid15_1`.
  - Supporte `--arms` (vagues L4 scindées) + `--merge-existing` pour fusion propre JSON.
  - Saute `Gate 5` GPU (noyau `householder_wy.py` inchangé) et `eval_ema` (`eval_raw` seul).
  - **Toutes les évaluations** appellent impérativement le modèle **non compilé** (`0` recompile).
  - Échantillons qualitatifs réels obligatoires (`>= 1` BON + `>= 1` MAUVAIS par banc) :
    validation FR, `DiaBLa P2` (120 paires), `Needle 4K` (delta NLL continu + exact match),
    générations libres.

Exécution locale smoke CPU (chemin réel, zéro mock) :
    uv run --project oracle python -u oracle/bench_phase2b_spinor_wy_gpu.py \\
        --smoke-cpu --arms A0_base_wy,A1_spinor_k1,A2_loop_k3,B1_light23,B2_pure0,C1_hybrid15_1
"""

from __future__ import annotations

import argparse
import gc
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
from oracle.bench_phase2_householder_gpu import (
    PROSE_PROMPTS,
    _compute_chunked_ce,
    _distinct_n,
    _eval_ttt_fk_on_model,
    _HiddenTrunk,
    _load_diabla_pairs,
)
from oracle.data_cleanup import CleanupConfig, FastCurriculumBPE, _doc_sha256, clean_fineweb2_fr
from oracle.fast_optim import clip_grad_norm_fast
from oracle.householder_wy import FLA_AVAILABLE, TRITON_AVAILABLE, HouseholderWYLM
from oracle.looped_spinor_wy import (
    GLIAL_WINDOW,
    TOPOLOGY_NAMES,
    LoopDecodeState,
    SpinorWYLM,
    build_spinor_optimizer,
    build_topology_model,
    compute_binary_auroc,
    compute_glial_metrics,
    measure_w8a8_layer_diagnostics,
    project_su2_manifold,
)
from oracle.o1_memory_runtime import TttFkAdapter
from oracle.proto1_fast_latent import _sample_next_token_nucleus

NEEDLE_WORDS: tuple[str, ...] = (
    "boussole",
    "lanterne",
    "falaise",
    "horloge",
    "cascade",
    "navire",
    "grange",
    "sentier",
    "marmotte",
    "ardoise",
    "couronne",
    "fontaine",
    "cabane",
    "galet",
    "orchidée",
    "trèfle",
)


# ============================================================================
# 1. Helpers modèle (unifiés `HouseholderWYLM` / `SpinorWYLM`) & état O(1)
# ============================================================================
def _emb_rms(model: HouseholderWYLM | SpinorWYLM) -> float:
    """Retourne la norme RMS courante de `emb.weight`."""
    if isinstance(model, SpinorWYLM):
        return model.emb_rms()
    return float(model.emb.weight.detach().float().pow(2).mean().sqrt().item())


def _logit_scale_val(model: HouseholderWYLM | SpinorWYLM) -> float:
    """Retourne le facteur d'échelle des logits (`1.0` pour `A0_base_wy`)."""
    if isinstance(model, SpinorWYLM):
        return float(model.logit_scale().detach().item())
    return 1.0


def _scaled_head_weight(model: HouseholderWYLM | SpinorWYLM) -> Tensor:
    """Retourne `s_logit * head.weight` pour `chunked CE` exacte."""
    if isinstance(model, SpinorWYLM):
        return model.scaled_head_weight()
    return model.head.weight


def _state_bytes_o1(
    model: HouseholderWYLM | SpinorWYLM, *, seq_len: int, device: torch.device
) -> dict[str, int]:
    """Mesure l'empreinte d'état de décodage `B=1` en octets (sépare le cache KV de `C1`)."""
    if isinstance(model, SpinorWYLM):
        st: LoopDecodeState = model.init_decode_states(1, device, torch.float32)
        state_bytes = st.nbytes()
        n_attn = len(model.cfg.attn_layer_indices)
        kv_bytes = n_attn * 2 * model.cfg.n_heads * seq_len * model.cfg.d_head * 2
        return {"state_bytes_o1": state_bytes, "kv_bytes_at_seq_len": kv_bytes}
    wy_states = model.init_decode_states(1, device, torch.float32)
    state_bytes = sum(
        int(s.s_mat.numel() * s.s_mat.element_size())
        + (0 if s.conv_q is None else int(s.conv_q.numel() * s.conv_q.element_size()))
        + (0 if s.conv_k is None else int(s.conv_k.numel() * s.conv_k.element_size()))
        + (0 if s.conv_v is None else int(s.conv_v.numel() * s.conv_v.element_size()))
        for s in wy_states
    )
    return {"state_bytes_o1": state_bytes, "kv_bytes_at_seq_len": 0}


def _compute_rare_token_mask(train_ids: Tensor, vocab_size: int) -> tuple[Tensor, int]:
    """Définit les 20 % d'IDs BPE les plus rares EXCLUSIVEMENT sur `train_ids` (zéro fuite val)."""
    counts = torch.bincount(train_ids.to(dtype=torch.long).reshape(-1), minlength=vocab_size)
    order = torch.argsort(counts, stable=True)
    n_rare = max(1, vocab_size // 5)
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    mask[order[:n_rare]] = True
    return mask, n_rare


def _precompute_token_byte_lens(tokenizer: FastCurriculumBPE) -> Tensor:
    """Réutilise `tokenizer.token_byte_lens()` (exact en octets UTF-8 bruts)."""
    return torch.tensor(tokenizer.token_byte_lens(), dtype=torch.float32)


def _seq_byte_len(tok_byte_lens: Tensor, ids: Sequence[int]) -> int:
    """Retourne le nombre exact d'octets UTF-8 bruts d'une suite d'IDs BPE (sans erreur mi-caractère)."""
    return max(1, int(sum(int(tok_byte_lens[int(i)].item()) for i in ids)))


def _safe_decode_ids(tokenizer: FastCurriculumBPE, ids: Sequence[int]) -> str:
    """Décode une prédiction brute du modèle sans planter sur un octet UTF-8 partiel."""
    try:
        return tokenizer.decode_ids(ids)
    except UnicodeDecodeError:
        clean_ids = [int(i) for i in ids if int(i) != tokenizer.eos_id]
        raw = b"".join(tokenizer._py_id_to_bytes[i] for i in clean_ids)
        return raw.decode("utf-8", errors="replace")


def _load_smoke_real_corpus(
    raw_fr_path: Path,
) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    """Extrait une micro-tranche réelle `FineWeb-2 FR` + quelques paires `DiaBLa` (zéro mock)."""
    if not raw_fr_path.exists():
        raise FileNotFoundError(f"Corpus réel introuvable pour --smoke-cpu : {raw_fr_path}")
    sep = b"\n\n---\n\n"
    with raw_fr_path.open("rb") as fh:
        fh.seek(355_000_000)
        tr_blob = fh.read(1_200_000)
        fh.seek(590_000_000)
        va_blob = fh.read(600_000)

    def _trim_sep(blob: bytes) -> bytes:
        first = blob.find(sep)
        last = blob.rfind(sep)
        if first < 0 or last <= first:
            return blob.strip()
        return blob[first + len(sep) : last].strip()

    cfg = CleanupConfig()
    tr_docs, _ = clean_fineweb2_fr(_trim_sep(tr_blob), cfg=cfg)
    va_docs_raw, _ = clean_fineweb2_fr(_trim_sep(va_blob), cfg=cfg)
    tr_hashes = {_doc_sha256(d) for d in tr_docs}
    va_docs = [d for d in va_docs_raw if _doc_sha256(d) not in tr_hashes]
    if not tr_docs or not va_docs:
        raise RuntimeError("Tranche smoke FineWeb-2 FR vide après nettoyage.")

    pairs: list[tuple[str, str]] = []
    diabla_dir = Path("data/corpora/diabla/DiaBLa-dataset-master/DiaBLa-corpus/dialogues")
    if diabla_dir.exists():
        for fp in sorted(diabla_dir.glob("*.json"))[:6]:
            payload = json.loads(fp.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                continue
            utts = payload.get("utterances")
            if not isinstance(utts, dict):
                continue
            for key in sorted(utts.keys(), key=lambda s: int(s) if s.isdigit() else 0):
                turn = utts[key]
                if not isinstance(turn, dict) or turn.get("language") != "french":
                    continue
                orig = str(turn.get("original_text") or "").strip()
                norm = str(turn.get("normalised_version") or "").strip()
                if orig and norm and orig != norm:
                    pairs.append((orig, norm))
                    if len(pairs) >= 6:
                        break
            if len(pairs) >= 6:
                break
    return tr_docs[:80], va_docs[:24], pairs


# ============================================================================
# 2. Évaluations (TOUJOURS sur modèle NON COMPILÉ)
# ============================================================================
@torch.inference_mode()
def _eval_val_rich(
    model: HouseholderWYLM | SpinorWYLM,
    val_tokens: Tensor,
    tokenizer: FastCurriculumBPE,
    rare_mask: Tensor,
    tok_byte_lens: Tensor,
    *,
    seq_len: int,
    device: torch.device,
    max_windows: int = 16,
    burn_in: int = GLIAL_WINDOW,
) -> tuple[dict[str, object], Tensor | None, Tensor | None]:
    """Évalue `val_bpc_raw`, rare/struct (`bpc` & `nats`), Glial (`t >= 64`) et 1 BON + 1 MAUVAIS exemple."""
    was_training = model.training
    model.eval()
    try:
        n_tok = int(val_tokens.numel())
        n_win = min(max_windows, max(1, (n_tok - 1) // seq_len))
        rare_mask_d = rare_mask.to(device)
        tok_bytes_d = tok_byte_lens.to(device)
        ln2 = math.log(2.0)

        total_nll = 0.0
        total_bytes = 0
        early_nll = 0.0
        early_bytes = 0
        late_nll = 0.0
        late_bytes = 0
        early_cut = min(64, max(1, seq_len // 4))
        late_start = seq_len // 2

        rare_nll = 0.0
        rare_bytes = 0.0
        rare_tok = 0
        struct_nll = 0.0
        struct_bytes = 0.0
        struct_tok = 0

        fp_losses: list[float] = []
        glial_tf_list: list[Tensor] = []
        glial_tg_list: list[Tensor] = []
        glial_logits_list: list[Tensor] = []
        glial_tgt_list: list[Tensor] = []
        id_tg_flat: list[Tensor] = []
        id_ent_flat: list[Tensor] = []

        win_scores: list[tuple[float, str, str, str]] = []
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
                if isinstance(model, SpinorWYLM):
                    out = model.forward_loop(x, compute_logits=True)
                    logits = out.logits
                    fp_losses.append(float(out.fp_loss.detach().item()))
                    tf_w = out.tau_fast.detach().cpu()
                    tg_w = out.tau_glia.detach().cpu()
                    glial_tf_list.append(tf_w)
                    glial_tg_list.append(tg_w)
                    glial_logits_list.append(logits.detach().float().cpu())
                    glial_tgt_list.append(y.detach().cpu())
                    b_start = burn_in if seq_len > burn_in else 0
                    id_tg_flat.append(tg_w[:, b_start:].reshape(-1))
                    probs_s = F.softmax(logits[0, b_start:].float(), dim=-1)
                    ent_s = -(probs_s * torch.log(probs_s.clamp_min(1e-12))).sum(dim=-1)
                    id_ent_flat.append(ent_s.detach().cpu())
                else:
                    logits = model(x)

            per_tok = F.cross_entropy(logits[0].float(), y[0], reduction="none")  # [T]
            win_ids = chunk.tolist()
            n_bytes_win = _seq_byte_len(tok_byte_lens, win_ids[1:])
            n_bytes_early = _seq_byte_len(tok_byte_lens, win_ids[1 : early_cut + 1])
            n_bytes_late = _seq_byte_len(tok_byte_lens, win_ids[late_start + 1 :])

            w_nll = float(per_tok.sum().item())
            total_nll += w_nll
            total_bytes += n_bytes_win
            early_nll += float(per_tok[:early_cut].sum().item())
            early_bytes += n_bytes_early
            late_nll += float(per_tok[late_start:].sum().item())
            late_bytes += n_bytes_late

            is_r = rare_mask_d[y[0]]
            is_s = ~is_r
            tb = tok_bytes_d[y[0]]
            r_cnt = int(is_r.sum().item())
            s_cnt = int(is_s.sum().item())
            if r_cnt > 0:
                rare_nll += float(per_tok[is_r].sum().item())
                rare_bytes += float(tb[is_r].sum().item())
                rare_tok += r_cnt
            if s_cnt > 0:
                struct_nll += float(per_tok[is_s].sum().item())
                struct_bytes += float(tb[is_s].sum().item())
                struct_tok += s_cnt

            win_bpc = (w_nll / ln2) / float(n_bytes_win)
            span = min(12, max(1, seq_len // 4))
            probe_i = min(max(1, seq_len // 4), max(1, seq_len - span))
            pred_ids = logits[0, probe_i : probe_i + span].argmax(dim=-1).tolist()
            prompt_txt = _safe_decode_ids(tokenizer, win_ids[:probe_i])[-140:]
            exp_txt = _safe_decode_ids(tokenizer, win_ids[probe_i + 1 : probe_i + 1 + span])
            pred_txt = _safe_decode_ids(tokenizer, pred_ids)
            win_scores.append((win_bpc, prompt_txt, exp_txt, pred_txt))

        val_bpc = (total_nll / ln2) / float(max(1, total_bytes))
        bpc_early = (early_nll / ln2) / float(max(1, early_bytes))
        bpc_late = (late_nll / ln2) / float(max(1, late_bytes))

        bpc_rare = (rare_nll / ln2) / max(1.0, rare_bytes) if rare_tok > 0 else 0.0
        nats_rare = rare_nll / float(max(1, rare_tok)) if rare_tok > 0 else 0.0
        bpc_struct = (struct_nll / ln2) / max(1.0, struct_bytes) if struct_tok > 0 else 0.0
        nats_struct = struct_nll / float(max(1, struct_tok)) if struct_tok > 0 else 0.0

        glial_res: dict[str, float] = {}
        if glial_tf_list:
            glial_res = compute_glial_metrics(
                torch.cat(glial_tf_list, dim=0),
                torch.cat(glial_tg_list, dim=0),
                torch.cat(glial_logits_list, dim=0),
                torch.cat(glial_tgt_list, dim=0),
                burn_in=burn_in,
            )

        win_scores.sort(key=lambda r: r[0])
        good_ex = (
            {
                "bpc": round(win_scores[0][0], 4),
                "prompt": win_scores[0][1],
                "expected": win_scores[0][2],
                "predicted": win_scores[0][3],
            }
            if win_scores
            else None
        )
        bad_ex = (
            {
                "bpc": round(win_scores[-1][0], 4),
                "prompt": win_scores[-1][1],
                "expected": win_scores[-1][2],
                "predicted": win_scores[-1][3],
            }
            if win_scores
            else None
        )

        metrics: dict[str, object] = {
            "val_bpc_raw": round(val_bpc, 4),
            "bpc_early": round(bpc_early, 4),
            "bpc_late": round(bpc_late, 4),
            "delta_long": round(bpc_early - bpc_late, 4),
            "bpc_rare_top20": round(bpc_rare, 4),
            "nats_rare_top20": round(nats_rare, 4),
            "n_rare_tok": rare_tok,
            "bpc_struct_top80": round(bpc_struct, 4),
            "nats_struct_top80": round(nats_struct, 4),
            "n_struct_tok": struct_tok,
            "fp_loss_val": round(sum(fp_losses) / len(fp_losses), 6) if fp_losses else 0.0,
            "glial": {k: round(v, 4) for k, v in glial_res.items()},
            "n_windows": len(win_scores),
            "example_good": good_ex,
            "example_bad": bad_ex,
        }
        id_tg = torch.cat(id_tg_flat, dim=0) if id_tg_flat else None
        id_ent = torch.cat(id_ent_flat, dim=0) if id_ent_flat else None
        return metrics, id_tg, id_ent
    finally:
        if was_training:
            model.train()


@torch.inference_mode()
def _eval_diabla_p2_rich(
    model: HouseholderWYLM | SpinorWYLM,
    pairs: Sequence[tuple[str, str]],
    tokenizer: FastCurriculumBPE,
    tok_byte_lens: Tensor,
    val_tokens: Tensor,
    *,
    seq_len: int,
    device: torch.device,
    max_pairs: int = 120,
) -> dict[str, object]:
    """Évalue `DiaBLa P2` (120 paires), AUROC OOD Glial apparié en longueur (`t>=1`), et 1 BON + 1 MAUVAIS."""
    if not pairs:
        return {"n_pairs": 0, "noisy_bpc": 0.0, "norm_bpc": 0.0}
    was_training = model.training
    model.eval()
    try:
        sub = list(pairs[:max_pairs])
        ln2 = math.log(2.0)
        noisy_nll = 0.0
        noisy_b = 0
        norm_nll = 0.0
        norm_b = 0
        ood_tg_list: list[Tensor] = []
        ood_ent_list: list[Tensor] = []
        norm_tg_list: list[Tensor] = []
        norm_ent_list: list[Tensor] = []
        id_tg_list: list[Tensor] = []
        id_ent_list: list[Tensor] = []
        n_val_tok = int(val_tokens.numel())
        id_cursor = 0
        scored: list[tuple[float, str, str, str]] = []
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
                    if isinstance(model, SpinorWYLM):
                        out = model.forward_loop(t_ids[:, :-1], compute_logits=True)
                        logits = out.logits
                        seq_l = int(t_ids.shape[1]) - 1
                        # Exclut t == 0 des deux côtés (tau_glia[:, 0] == 0.0 par construction).
                        if seq_l >= 2:
                            tg_s = out.tau_glia[0, 1:].detach().float().cpu()
                            p_s = F.softmax(logits[0, 1:].float(), dim=-1)
                            e_s = (
                                (-(p_s * torch.log(p_s.clamp_min(1e-12))).sum(dim=-1))
                                .detach()
                                .cpu()
                            )
                            if is_noisy:
                                ood_tg_list.append(tg_s)
                                ood_ent_list.append(e_s)
                                # Tranche ID `val_tokens` de même longueur exacte `seq_l`.
                                if n_val_tok > seq_l:
                                    off = id_cursor % (n_val_tok - seq_l)
                                    id_cursor += seq_l + 17
                                    id_x = (
                                        val_tokens[off : off + seq_l]
                                        .unsqueeze(0)
                                        .to(device=device, dtype=torch.long)
                                    )
                                    out_id = model.forward_loop(id_x, compute_logits=True)
                                    id_tg_list.append(out_id.tau_glia[0, 1:].detach().float().cpu())
                                    p_id = F.softmax(out_id.logits[0, 1:].float(), dim=-1)
                                    e_id = (
                                        (-(p_id * torch.log(p_id.clamp_min(1e-12))).sum(dim=-1))
                                        .detach()
                                        .cpu()
                                    )
                                    id_ent_list.append(e_id)
                            else:
                                norm_tg_list.append(tg_s)
                                norm_ent_list.append(e_s)
                    else:
                        logits = model(t_ids[:, :-1])
                nll = float(
                    F.cross_entropy(logits[0].float(), t_ids[0, 1:], reduction="sum").item()
                )
                n_bytes = _seq_byte_len(tok_byte_lens, ids[1:])
                if is_noisy:
                    noisy_nll += nll
                    noisy_b += n_bytes
                    pred_txt = _safe_decode_ids(tokenizer, logits[0].argmax(dim=-1).tolist())
                    scored.append(((nll / ln2) / float(n_bytes), noisy, norm, pred_txt))
                else:
                    norm_nll += nll
                    norm_b += n_bytes

        def _pair_auroc(
            id_tg_l: list[Tensor],
            id_e_l: list[Tensor],
            ood_tg_l: list[Tensor],
            ood_e_l: list[Tensor],
            suffix: str,
        ) -> dict[str, float]:
            if not id_tg_l or not ood_tg_l:
                return {}
            id_t = torch.cat(id_tg_l, dim=0)
            id_e = torch.cat(id_e_l, dim=0)
            oo_t = torch.cat(ood_tg_l, dim=0)
            oo_e = torch.cat(ood_e_l, dim=0)
            sc_t = torch.cat((id_t, oo_t), dim=0)
            sc_e = torch.cat((id_e, oo_e), dim=0)
            lab = torch.cat((torch.zeros_like(id_t), torch.ones_like(oo_t)), dim=0)
            z_t = (sc_t - sc_t.mean()) / sc_t.std().clamp_min(1e-6)
            z_e = (sc_e - sc_e.mean()) / sc_e.std().clamp_min(1e-6)
            return {
                f"auroc_entropy{suffix}": round(compute_binary_auroc(sc_e, lab), 4),
                f"auroc_tau_glia{suffix}": round(compute_binary_auroc(sc_t, lab), 4),
                f"auroc_entropy_plus_glia{suffix}": round(compute_binary_auroc(z_e + z_t, lab), 4),
            }

        ood_auroc: dict[str, float] = {}
        ood_auroc.update(_pair_auroc(id_tg_list, id_ent_list, ood_tg_list, ood_ent_list, "_ood"))
        ood_auroc.update(
            _pair_auroc(norm_tg_list, norm_ent_list, ood_tg_list, ood_ent_list, "_noisy_vs_norm")
        )

        scored.sort(key=lambda r: r[0])
        return {
            "n_pairs": len(sub),
            "note_comparison": "Comparer uniquement au A0_base_wy ré-exécuté sur ces mêmes paires (pas au 2.0356 historique sur 200 paires).",
            "noisy_bpc": round((noisy_nll / ln2) / float(max(1, noisy_b)), 4),
            "norm_bpc": round((norm_nll / ln2) / float(max(1, norm_b)), 4),
            "ood_glial": ood_auroc,
            "example_good": (
                {
                    "bpc": round(scored[0][0], 4),
                    "noisy": scored[0][1],
                    "norm": scored[0][2],
                    "predicted_top1": scored[0][3][:200],
                }
                if scored
                else None
            ),
            "example_bad": (
                {
                    "bpc": round(scored[-1][0], 4),
                    "noisy": scored[-1][1],
                    "norm": scored[-1][2],
                    "predicted_top1": scored[-1][3][:200],
                }
                if scored
                else None
            ),
        }
    finally:
        if was_training:
            model.train()


@torch.inference_mode()
def _eval_needle_4k(
    model: HouseholderWYLM | SpinorWYLM,
    val_tokens: Tensor,
    tokenizer: FastCurriculumBPE,
    *,
    seq_len: int,
    device: torch.device,
    n_windows: int = 16,
    seed: int = 0,
    with_ttt_fk: bool = False,
) -> dict[str, object]:
    """Sonde `Needle 4K` continue (`needle_delta_nll_bits` bonne vs fausse aiguille) + exact match."""
    was_training = model.training
    model.eval()
    try:
        rng = random.Random(seed + 777)
        ln2 = math.log(2.0)
        n_tok = int(val_tokens.numel())
        n_win = min(n_windows, max(1, (n_tok - 1) // seq_len))
        rel_positions = (0.10, 0.50, 0.90)

        deltas: list[float] = []
        nlls_ok: list[float] = []
        nlls_bad: list[float] = []
        exact_hits = 0
        scored: list[tuple[float, dict[str, object]]] = []
        base_cpu = val_tokens.cpu().tolist()

        for w in range(n_win):
            word = NEEDLE_WORDS[w % len(NEEDLE_WORDS)]
            digits = f"{rng.randrange(1000, 10000)}"
            wrong_digits = f"{((int(digits) + 4321) % 9000) + 1000}"

            needle_ok_txt = f" Code secret : {word} = {digits}. "
            needle_bad_txt = f" Code secret : {word} = {wrong_digits}. "
            query_prefix_txt = f" Quel est le code secret de {word} ? Réponse : "

            ok_ids = [i for i in tokenizer.encode_docs([needle_ok_txt]) if i != tokenizer.eos_id]
            bad_ids = [i for i in tokenizer.encode_docs([needle_bad_txt]) if i != tokenizer.eos_id]
            qp_ids = [i for i in tokenizer.encode_docs([query_prefix_txt]) if i != tokenizer.eos_id]
            tgt_ids = [i for i in tokenizer.encode_docs([digits]) if i != tokenizer.eos_id]
            if not ok_ids or not bad_ids or not qp_ids or not tgt_ids:
                continue

            # Garantit la longueur exacte `seq_len` en taillant le haystack.
            hay_budget = seq_len - len(ok_ids) - len(qp_ids) - len(tgt_ids)
            if hay_budget < 8:
                continue
            start = (w * seq_len) % max(1, n_tok - hay_budget)
            hay_ids = base_cpu[start : start + hay_budget]
            if len(hay_ids) < hay_budget:
                continue
            ins_pos = int(rel_positions[w % len(rel_positions)] * float(len(hay_ids)))

            def _score_seq(
                needle_ids: list[int],
                hay_ref: list[int] = hay_ids,
                ins_ref: int = ins_pos,
                qp_ref: list[int] = qp_ids,
                tgt_ref: list[int] = tgt_ids,
            ) -> tuple[float, str, bool]:
                full_ids = hay_ref[:ins_ref] + needle_ids + hay_ref[ins_ref:] + qp_ref + tgt_ref
                # Ajuste au besoin si bad_ids a une longueur légèrement différente
                if len(full_ids) > seq_len:
                    trim = len(full_ids) - seq_len
                    full_ids = (
                        hay_ref[: max(0, ins_ref - trim)]
                        + needle_ids
                        + hay_ref[ins_ref:]
                        + qp_ref
                        + tgt_ref
                    )
                t_in = torch.tensor([full_ids[:-1]], device=device, dtype=torch.long)
                t_tgt = torch.tensor(tgt_ref, device=device, dtype=torch.long)
                n_t = len(tgt_ref)
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=(device.type == "cuda"),
                ):
                    if with_ttt_fk:
                        logits, hidden = model.forward_logits_and_hidden(t_in)
                        z_s = logits[0].float()
                        phi = hidden[0].float()
                        ttt = TttFkAdapter(
                            vocab_size=model.vocab_size,
                            d_model=model.cfg.d_model,
                            alpha=0.20,
                            gamma_n=0.02,
                            gamma_fs=0.005,
                            device=device,
                        )
                        ttt.reset_doc(reset_sigma=True, reset_pi=True)
                        # Passe causale complète jusqu'aux n_t tokens cibles
                        t_all_y = torch.tensor(full_ids[1:], device=device, dtype=torch.long)
                        nll_bits = 0.0
                        pred_list: list[int] = []
                        tot_len = int(t_all_y.numel())
                        eval_start = tot_len - n_t
                        for s_c in range(0, tot_len, 32):
                            e_c = min(s_c + 32, tot_len)
                            p_mix, _ = ttt.predict_and_update_chunk(
                                z_s[s_c:e_c], phi[s_c:e_c], t_all_y[s_c:e_c]
                            )
                            if e_c > eval_start:
                                lo = max(0, eval_start - s_c)
                                p_sub = p_mix[lo:]
                                y_sub = t_all_y[max(s_c, eval_start) : e_c]
                                for row_i in range(int(y_sub.numel())):
                                    yi = int(y_sub[row_i].item())
                                    nll_bits += -math.log2(
                                        max(float(p_sub[row_i, yi].item()), 1e-12)
                                    )
                                    pred_list.append(int(p_sub[row_i].argmax().item()))
                        pred_txt = _safe_decode_ids(tokenizer, pred_list)
                        hit = pred_list == tgt_ref
                        return nll_bits, pred_txt, hit
                    logits = model(t_in)
                ans_logits = logits[0, -n_t:, :].float()
                nll_bits = float(F.cross_entropy(ans_logits, t_tgt, reduction="sum").item()) / ln2
                pred_ids = ans_logits.argmax(dim=-1).tolist()
                pred_txt = _safe_decode_ids(tokenizer, pred_ids)
                return nll_bits, pred_txt, (pred_ids == tgt_ref)

            nll_ok, pred_ok, hit_ok = _score_seq(ok_ids)
            nll_bad, _, _ = _score_seq(bad_ids)
            delta = nll_bad - nll_ok
            deltas.append(delta)
            nlls_ok.append(nll_ok)
            nlls_bad.append(nll_bad)
            if hit_ok:
                exact_hits += 1
            rec: dict[str, object] = {
                "rel_pos": rel_positions[w % len(rel_positions)],
                "prompt": f"...{needle_ok_txt.strip()} ... {query_prefix_txt.strip()}",
                "expected": digits,
                "predicted": pred_ok,
                "nll_bits_with_needle": round(nll_ok, 4),
                "nll_bits_wrong_needle": round(nll_bad, 4),
                "delta_nll_bits": round(delta, 4),
                "exact_match": hit_ok,
            }
            scored.append((delta, rec))

        scored.sort(key=lambda r: r[0])
        mean_delta = sum(deltas) / len(deltas) if deltas else 0.0
        mean_ok = sum(nlls_ok) / len(nlls_ok) if nlls_ok else 0.0
        mean_wrong = sum(nlls_bad) / len(nlls_bad) if nlls_bad else 0.0
        exact_rate = float(exact_hits) / float(max(1, len(deltas)))
        return {
            "n_windows": len(deltas),
            "with_ttt_fk": with_ttt_fk,
            "mean_nll_bits_with_needle": round(mean_ok, 4),
            "mean_nll_bits_wrong_needle": round(mean_wrong, 4),
            "needle_4k_delta_nll_bits": round(mean_delta, 4),
            "exact_match_rate": round(exact_rate, 4),
            "example_good": scored[-1][1] if scored else None,
            "example_bad": scored[0][1] if scored else None,
        }
    finally:
        if was_training:
            model.train()


@torch.inference_mode()
def _eval_w8a8(
    model: HouseholderWYLM | SpinorWYLM,
    val_tokens: Tensor,
    tok_byte_lens: Tensor,
    *,
    seq_len: int,
    device: torch.device,
    max_windows: int = 8,
) -> dict[str, object]:
    """Mesure `W8A8` (`trunk` `per_tensor`/`per_token`, `full`) et stats par catégorie."""
    n_tok = int(val_tokens.numel())
    n_win = min(max_windows, max(1, (n_tok - 1) // seq_len))
    ln2 = math.log(2.0)

    def _run_mode(
        *, qw: bool, qa: bool, mode: str, qh: bool
    ) -> tuple[float, dict[str, dict[str, float]], dict[str, dict[str, float]]]:
        tot_nll = 0.0
        tot_b = 0
        agg: dict[str, dict[str, float]] = {}
        attn_o_agg: dict[str, dict[str, float]] = {}
        for w in range(n_win):
            s = w * seq_len
            e = s + seq_len + 1
            if e > n_tok:
                break
            chunk = val_tokens[s:e].to(device=device, dtype=torch.long)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                diag = measure_w8a8_layer_diagnostics(
                    model,
                    chunk[:-1].unsqueeze(0),
                    quantize_weights=qw,
                    quantize_activations=qa,
                    act_mode=mode,
                    quantize_head=qh,
                    record_stats=(not qw and not qa),
                )
            logits = diag["logits"]
            assert isinstance(logits, Tensor)
            nll = float(F.cross_entropy(logits[0].float(), chunk[1:], reduction="sum").item())
            tot_nll += nll
            tot_b += _seq_byte_len(tok_byte_lens, chunk[1:].tolist())
            for grp in ("manifold", "w_o", "ff_down", "attn_proj"):
                d_grp = diag[grp]
                assert isinstance(d_grp, dict)
                if d_grp.get("count", 0.0) <= 0.0:
                    continue
                prev = agg.get(grp)
                if prev is None:
                    agg[grp] = dict(d_grp)
                else:
                    prev["max_abs"] = max(prev["max_abs"], float(d_grp["max_abs"]))
                    prev["max_outlier_ratio"] = max(
                        prev["max_outlier_ratio"], float(d_grp["max_outlier_ratio"])
                    )
                    prev["min_sqnr_per_tensor_db"] = min(
                        prev["min_sqnr_per_tensor_db"], float(d_grp["min_sqnr_per_tensor_db"])
                    )
                    prev["min_sqnr_per_token_db"] = min(
                        prev["min_sqnr_per_token_db"], float(d_grp["min_sqnr_per_token_db"])
                    )
            ao = diag["attn_o_proj"]
            assert isinstance(ao, dict)
            for k, v in ao.items():
                assert isinstance(v, dict)
                prev_a = attn_o_agg.get(k)
                if prev_a is None:
                    attn_o_agg[k] = {
                        "max_abs": float(v["max_abs"]),
                        "outlier_ratio": float(v["outlier_ratio"]),
                        "sqnr_per_tensor_db": float(v["sqnr_per_tensor_db"]),
                        "sqnr_per_token_db": float(v["sqnr_per_token_db"]),
                    }
                else:
                    prev_a["max_abs"] = max(prev_a["max_abs"], float(v["max_abs"]))
                    prev_a["outlier_ratio"] = max(
                        prev_a["outlier_ratio"], float(v["outlier_ratio"])
                    )
                    prev_a["sqnr_per_tensor_db"] = min(
                        prev_a["sqnr_per_tensor_db"], float(v["sqnr_per_tensor_db"])
                    )
                    prev_a["sqnr_per_token_db"] = min(
                        prev_a["sqnr_per_token_db"], float(v["sqnr_per_token_db"])
                    )
        bpb = (tot_nll / ln2) / float(max(1, tot_b))
        return bpb, agg, attn_o_agg

    bpb_base, grp_stats, attn_o_stats = _run_mode(qw=False, qa=False, mode="per_tensor", qh=False)
    bpb_trunk_pt, _, _ = _run_mode(qw=True, qa=True, mode="per_tensor", qh=False)
    bpb_trunk_tk, _, _ = _run_mode(qw=True, qa=True, mode="per_token", qh=False)
    bpb_full_pt, _, _ = _run_mode(qw=True, qa=True, mode="per_tensor", qh=True)

    return {
        "n_windows": n_win,
        "bpb_base": round(bpb_base, 4),
        "w8a8_trunk_delta_bpb": round(bpb_trunk_pt - bpb_base, 4),
        "w8a8_trunk_ptok_delta_bpb": round(bpb_trunk_tk - bpb_base, 4),
        "w8a8_full_delta_bpb": round(bpb_full_pt - bpb_base, 4),
        "groups": {g: {k: round(float(v), 4) for k, v in d.items()} for g, d in grp_stats.items()},
        "attn_o_proj": attn_o_stats,
    }


def _eval_probe_mlp_gain(
    model: HouseholderWYLM | SpinorWYLM,
    probe_train_tokens: Tensor,
    val_tokens: Tensor,
    tok_byte_lens: Tensor,
    *,
    seq_len: int,
    device: torch.device,
    n_train_windows: int = 16,
    n_val_windows: int = 8,
    steps: int = 50,
    seed: int = 0,
) -> dict[str, object]:
    """Entraîne une sonde MLP résiduelle EXCLUSIVEMENT sur `probe_train_tokens` (disjoint), évalue sur `val_tokens`."""
    was_training = model.training
    model.eval()
    d_model = model.cfg.d_model
    head_w = _scaled_head_weight(model).detach().float()
    ln2 = math.log(2.0)

    def _extract_hidden_pairs(toks: Tensor, max_w: int) -> tuple[list[Tensor], list[Tensor], int]:
        hs: list[Tensor] = []
        ys: list[Tensor] = []
        tot_b = 0
        n_tok = int(toks.numel())
        n_w = min(max_w, max(1, (n_tok - 1) // seq_len))
        # `torch.no_grad()` (et non `inference_mode`) pour réutiliser `h_out` en autograd sur la sonde MLP.
        with torch.no_grad():
            for w in range(n_w):
                s = w * seq_len
                e = s + seq_len + 1
                if e > n_tok:
                    break
                chunk = toks[s:e].to(device=device, dtype=torch.long)
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=(device.type == "cuda"),
                ):
                    _, h_out = model.forward_logits_and_hidden(chunk[:-1].unsqueeze(0))
                hs.append(h_out[0].detach().float().cpu())
                ys.append(chunk[1:].detach().cpu())
                tot_b += _seq_byte_len(tok_byte_lens, chunk[1:].tolist())
        return hs, ys, tot_b

    try:
        tr_hs, tr_ys, _ = _extract_hidden_pairs(probe_train_tokens, n_train_windows)
        va_hs, va_ys, va_bytes = _extract_hidden_pairs(val_tokens, n_val_windows)
        if not tr_hs or not va_hs:
            return {"probe_mlp_gain": 0.0, "bpc_lin": 0.0, "bpc_mlp": 0.0, "n_train_windows": 0}

        _seed_all(seed + 505)
        probe = nn.Sequential(
            nn.Linear(d_model, 2 * d_model, bias=False),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model, bias=False),
        ).to(device)
        nn.init.zeros_(probe[2].weight)  # type: ignore[arg-type]
        opt_p = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=0.01)

        def _renorm_probe(h_in: Tensor) -> Tensor:
            h_raw: Tensor = h_in + probe(h_in)
            orig_n = h_in.norm(dim=-1, keepdim=True)
            adj_n = h_raw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            scaled: Tensor = h_raw * (orig_n / adj_n)
            return scaled

        rng = random.Random(seed + 506)
        probe.train()
        for _ in range(steps):
            idx = rng.randrange(len(tr_hs))
            h_b = tr_hs[idx].to(device)
            y_b = tr_ys[idx].to(device)
            opt_p.zero_grad(set_to_none=True)
            h_adj = _renorm_probe(h_b)
            loss = _compute_chunked_ce(h_adj, head_w, y_b)
            loss.backward()  # type: ignore[no-untyped-call]
            opt_p.step()

        probe.eval()
        nll_lin = 0.0
        nll_mlp = 0.0
        # `torch.no_grad()` (et non `inference_mode`) pour réutiliser `h_out` en autograd sur la sonde MLP.
        with torch.no_grad():
            for h_c, y_c in zip(va_hs, va_ys, strict=True):
                h_b = h_c.to(device)
                y_b = y_c.to(device)
                nll_lin += float(_compute_chunked_ce(h_b, head_w, y_b).item()) * float(y_b.numel())
                nll_mlp += float(
                    _compute_chunked_ce(_renorm_probe(h_b), head_w, y_b).item()
                ) * float(y_b.numel())
        bpc_lin = (nll_lin / ln2) / float(max(1, va_bytes))
        bpc_mlp = (nll_mlp / ln2) / float(max(1, va_bytes))
        return {
            "probe_mlp_gain": round(bpc_lin - bpc_mlp, 4),
            "bpc_lin": round(bpc_lin, 4),
            "bpc_mlp": round(bpc_mlp, 4),
            "n_train_windows": len(tr_hs),
            "n_val_windows": len(va_hs),
            "steps": steps,
        }
    finally:
        if was_training:
            model.train()


@torch.inference_mode()
def _eval_loop_diagnostics(
    model: SpinorWYLM,
    val_tokens: Tensor,
    tok_byte_lens: Tensor,
    *,
    seq_len: int,
    device: torch.device,
    max_windows: int = 8,
    seed: int = 0,
) -> dict[str, object]:
    """Évalue `K=1,2,3,4,6`, permutation inter-séquences `h^(2)_pi`, *kick* géodésique et Lyapunov."""
    was_training = model.training
    model.eval()
    ln2 = math.log(2.0)
    try:
        n_tok = int(val_tokens.numel())
        n_win = min(max_windows, max(1, (n_tok - 1) // seq_len))
        # Assure un nombre pair >= 2 si possible pour la permutation inter-séquences.
        n_pair_win = n_win if n_win < 2 else (n_win - (n_win % 2))
        k_sweep: dict[str, dict[str, float]] = {}

        for k_val in (1, 2, 3, 4, 6):
            tot_nll = 0.0
            tot_b = 0
            r_sum = 0.0
            fp_sum = 0.0
            for w in range(n_win):
                s = w * seq_len
                chunk = val_tokens[s : s + seq_len + 1].to(device=device, dtype=torch.long)
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=(device.type == "cuda"),
                ):
                    out = model.forward_loop(chunk[:-1].unsqueeze(0), n_iters=k_val)
                tot_nll += float(
                    F.cross_entropy(out.logits[0].float(), chunk[1:], reduction="sum").item()
                )
                tot_b += _seq_byte_len(tok_byte_lens, chunk[1:].tolist())
                r_sum += float(out.tau_fast.mean().item())
                fp_sum += float(out.fp_loss.item())
            k_sweep[f"K={k_val}"] = {
                "val_bpc_raw": round((tot_nll / ln2) / float(max(1, tot_b)), 4),
                "mean_r_k": round(r_sum / float(max(1, n_win)), 6),
                "fp_loss": round(fp_sum / float(max(1, n_win)), 6),
            }

        # Contrôle causal sans shift marginal : permutation inter-séquences h^(2)_pi à k=3.
        perm_nll_clean = 0.0
        perm_nll_perm = 0.0
        perm_bytes = 0
        lyap_ratios: list[float] = []
        kick_d2_list: list[float] = []
        kick_d8_list: list[float] = []
        if n_pair_win >= 2:
            gen = torch.Generator(device="cpu").manual_seed(seed + 909)
            for p_start in range(0, n_pair_win, 2):
                c0 = val_tokens[p_start * seq_len : (p_start + 1) * seq_len + 1]
                c1 = val_tokens[(p_start + 1) * seq_len : (p_start + 2) * seq_len + 1]
                batch = torch.stack((c0, c1), dim=0).to(device=device, dtype=torch.long)
                x_b = batch[:, :-1]
                y_b = batch[:, 1:]
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=(device.type == "cuda"),
                ):
                    out_c = model.forward_loop(x_b, n_iters=3)
                    out_p = model.forward_loop(
                        x_b,
                        n_iters=3,
                        h_prev_hook=lambda k, hp: (
                            torch.roll(hp, shifts=1, dims=0) if k == 3 else hp
                        ),
                    )
                perm_nll_clean += float(
                    F.cross_entropy(
                        out_c.logits.reshape(-1, model.vocab_size).float(),
                        y_b.reshape(-1),
                        reduction="sum",
                    ).item()
                )
                perm_nll_perm += float(
                    F.cross_entropy(
                        out_p.logits.reshape(-1, model.vocab_size).float(),
                        y_b.reshape(-1),
                        reduction="sum",
                    ).item()
                )
                perm_bytes += _seq_byte_len(tok_byte_lens, c0[1:].tolist()) + _seq_byte_len(
                    tok_byte_lens, c1[1:].tolist()
                )

            # Exposant de Lyapunov empirique + récupération de perturbation géodésique (1 fenêtre).
            x_k = val_tokens[: seq_len + 1][:-1].unsqueeze(0).to(device=device, dtype=torch.long)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                out_8 = model.forward_loop(
                    x_k, n_iters=8, return_all_iters=True, compute_logits=False
                )
                xi = torch.randn(
                    (1, seq_len, model.cfg.d_model), generator=gen, dtype=torch.float32
                ).to(device=device, dtype=out_8.all_h[1].dtype)
                eps_m = model.cfg.manifold_eps

                def _kick_hook(
                    k: int, hp: Tensor, x_ref: Tensor = xi, e_m: float = eps_m
                ) -> Tensor:
                    return project_su2_manifold(hp + 0.5 * x_ref, eps=e_m) if k == 3 else hp

                out_kick = model.forward_loop(
                    x_k,
                    n_iters=8,
                    return_all_iters=True,
                    compute_logits=False,
                    h_prev_hook=_kick_hook,
                )
            r2 = max(float(out_8.all_r[1].mean().item()), 1e-8)
            r6 = max(float(out_8.all_r[5].mean().item()), 1e-8)
            lyap_ratios.append(math.log(r6 / r2) / 4.0)
            kick_d2_list.append(
                float((out_kick.all_h[1].float() - out_8.all_h[1].float()).norm().item())
            )
            # Distance à k=3 (après injection avant k=3) vs k=8.
            kick_d2_list.append(
                float((out_kick.all_h[2].float() - out_8.all_h[2].float()).norm().item())
            )
            kick_d8_list.append(
                float((out_kick.all_h[7].float() - out_8.all_h[7].float()).norm().item())
            )

        bpc_clean = (perm_nll_clean / ln2) / float(max(1, perm_bytes)) if perm_bytes > 0 else 0.0
        bpc_perm = (perm_nll_perm / ln2) / float(max(1, perm_bytes)) if perm_bytes > 0 else 0.0
        return {
            "k_sweep": k_sweep,
            "perm_bpc_clean_k3": round(bpc_clean, 4),
            "perm_bpc_shuffled_h2": round(bpc_perm, 4),
            "delta_bpc_perm": round(bpc_perm - bpc_clean, 4),
            "empirical_lyapunov_k2_to_k6": round(lyap_ratios[0], 4) if lyap_ratios else 0.0,
            "kick_dist_k3": round(kick_d2_list[-1], 4) if kick_d2_list else 0.0,
            "kick_dist_k8": round(kick_d8_list[0], 4) if kick_d8_list else 0.0,
        }
    finally:
        if was_training:
            model.train()


@torch.inference_mode()
def _generate_samples_uncompiled(
    model: HouseholderWYLM | SpinorWYLM,
    tokenizer: FastCurriculumBPE,
    *,
    device: torch.device,
    max_new_tokens: int = 64,
) -> dict[str, object]:
    """Génère des continuations `step_decode` non compilées (`temperature=0.7, top_p=0.9`)."""
    was_training = model.training
    model.eval()
    try:
        samples: dict[str, dict[str, object]] = {}
        d4_list: list[float] = []
        for name, prompt in PROSE_PROMPTS:
            ids = [i for i in tokenizer.encode_docs([prompt]) if i != tokenizer.eos_id] or [0]
            gen_ids: list[int] = []
            if isinstance(model, SpinorWYLM):
                st_sp = model.init_decode_states(1, device, torch.float32)
                last_logits: Tensor | None = None
                for tid in ids:
                    t1 = torch.tensor([tid], device=device, dtype=torch.long)
                    last_logits, _, _, st_sp = model.step_decode(t1, st_sp)
                assert last_logits is not None
                for _ in range(max_new_tokens):
                    nxt = _sample_next_token_nucleus(
                        last_logits.float(), temperature=0.7, top_p=0.9
                    )
                    gen_ids.append(int(nxt.item()))
                    last_logits, _, _, st_sp = model.step_decode(nxt.reshape(1), st_sp)
            else:
                st_wy = model.init_decode_states(1, device, torch.float32)
                last_logits = None
                for tid in ids:
                    t1 = torch.tensor([tid], device=device, dtype=torch.long)
                    last_logits, _, st_wy = model.step_decode(t1, st_wy)
                assert last_logits is not None
                for _ in range(max_new_tokens):
                    nxt = _sample_next_token_nucleus(
                        last_logits.float(), temperature=0.7, top_p=0.9
                    )
                    gen_ids.append(int(nxt.item()))
                    last_logits, _, st_wy = model.step_decode(nxt.reshape(1), st_wy)
            d4 = float(_distinct_n(gen_ids, 4))
            d4_list.append(d4)
            samples[name] = {
                "prompt": prompt,
                "output": _safe_decode_ids(tokenizer, gen_ids)[:260],
                "d4": round(d4, 4),
            }
        return {"mean_d4": round(sum(d4_list) / max(1, len(d4_list)), 4), "samples": samples}
    finally:
        if was_training:
            model.train()


# ============================================================================
# 3. Entraînement & évaluation d'un bras Phase 2B
# ============================================================================
def _train_and_eval_arm(
    arm_name: str,
    *,
    train_tokens: Tensor,
    probe_train_tokens: Tensor,
    val_tokens: Tensor,
    tokenizer: FastCurriculumBPE,
    rare_mask: Tensor,
    tok_byte_lens: Tensor,
    diabla_pairs: Sequence[tuple[str, str]],
    seq_len: int,
    wall_budget_s: float,
    eff_tokens_per_step: int,
    micro_batch_size: int,
    device: torch.device,
    seed: int,
    smoke_cpu: bool,
) -> dict[str, object]:
    """Entraîne un bras à budget temps mural strict (`--smoke-cpu`: 2 pas CPU réels) puis évalue sans compile."""
    _seed_all(seed)
    if device.type == "cuda":
        torch._dynamo.reset()

    n_train = int(train_tokens.numel())
    if smoke_cpu:
        d_model_use = 64
        n_heads_use = 2
        if arm_name == "A0_base_wy":
            from oracle.householder_wy import HouseholderWYConfig

            model: HouseholderWYLM | SpinorWYLM = HouseholderWYLM(
                HouseholderWYConfig(
                    vocab_size=tokenizer.vocab_size,
                    d_model=d_model_use,
                    n_layers=2,
                    n_heads=n_heads_use,
                    d_ff=128,
                    n_h=1,
                    use_triton=False,
                )
            )
        else:
            from oracle.looped_spinor_wy import SpinorWYConfig

            n_iters_s = 3 if arm_name == "A2_loop_k3" else 1
            d_ff_s = (
                0
                if arm_name == "B2_pure0"
                else (64 if arm_name in ("B1_light23", "C1_hybrid15_1") else 128)
            )
            attn_s = (1,) if arm_name == "C1_hybrid15_1" else ()
            model = SpinorWYLM(
                SpinorWYConfig(
                    vocab_size=tokenizer.vocab_size,
                    d_model=d_model_use,
                    n_layers=2,
                    n_heads=n_heads_use,
                    d_ff=d_ff_s,
                    n_iters=n_iters_s,
                    grad_steps=1,
                    attn_layer_indices=attn_s,
                    use_triton=False,
                )
            )
    else:
        model = build_topology_model(
            arm_name,
            vocab_size=tokenizer.vocab_size,
            d_model=512,
            n_heads=8,
            use_triton=(device.type == "cuda"),
        )
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    state_info = _state_bytes_o1(model, seq_len=seq_len, device=device)

    # Compilation uniquement sur CUDA pour le tronc fixe `[B, T, D] -> [B, T, D]`.
    if isinstance(model, SpinorWYLM):
        compiled_core = torch.compile(model.core_step) if device.type == "cuda" else model.core_step
        compiled_hidden: nn.Module | None = None
    else:
        compiled_core = None
        trunk = _HiddenTrunk(model)
        compiled_hidden = torch.compile(trunk) if device.type == "cuda" else trunk  # type: ignore[assignment]

    opt = build_spinor_optimizer(model, lr_muon=0.02, lr_adam=3e-3, wd_muon=0.01, wd_adam=0.01)
    use_fp_loss = isinstance(model, SpinorWYLM) and model.cfg.n_iters > 1

    # Warmup / compilation hors chronomètre avant t_start.
    _sync(device)
    t_c0 = time.perf_counter()
    w_len = micro_batch_size * (seq_len + 1)
    if w_len <= n_train:
        x_w = (
            train_tokens[:w_len]
            .view(micro_batch_size, seq_len + 1)
            .to(device=device, dtype=torch.long)
        )
    else:
        x_w = torch.stack([train_tokens[: seq_len + 1] for _ in range(micro_batch_size)], dim=0).to(
            device=device, dtype=torch.long
        )
    opt.zero_grad()
    with torch.amp.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
    ):
        if isinstance(model, SpinorWYLM):
            assert compiled_core is not None
            out_w = model.forward_loop(x_w[:, :-1], core_fn=compiled_core, compute_logits=False)
            l_w = _compute_chunked_ce(out_w.hidden, _scaled_head_weight(model), x_w[:, 1:])
            if use_fp_loss:
                l_w = l_w + model.cfg.lambda_fp * out_w.fp_loss
        else:
            assert compiled_hidden is not None
            h_w = compiled_hidden(x_w[:, :-1])
            l_w = _compute_chunked_ce(h_w, _scaled_head_weight(model), x_w[:, 1:])
    l_w.backward()  # type: ignore[no-untyped-call]
    # Préchauffe `_ns5_fn` sur chaque bucket Muon hors chrono (zéro mutation des poids).
    with torch.no_grad():
        for bucket in opt.buckets:
            _ = opt._ns5_fn(torch.zeros_like(bucket.bufs), opt.ns_steps)
    opt.zero_grad()
    _sync(device)
    compile_s = time.perf_counter() - t_c0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.perf_counter()
    gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    step = 0
    tokens_seen = 0
    last_loss = 0.0
    last_fp_loss = 0.0
    max_steps = 2 if smoke_cpu else 10**9
    cur_ga = max(1, eff_tokens_per_step // (micro_batch_size * seq_len))

    model.train()
    while step < max_steps:
        elapsed = time.perf_counter() - t_start
        if not smoke_cpu and elapsed >= wall_budget_s:
            break
        prog = min(1.0, max(0.0, elapsed / max(wall_budget_s, 1e-6)))
        opt.set_lr_scale(_cosine_lr(int(prog * 1000), 1000, 40))
        opt.zero_grad()

        step_loss = 0.0
        step_fp = 0.0
        for _ in range(cur_ga):
            starts = torch.randint(
                0, max(1, n_train - seq_len - 1), (micro_batch_size,), generator=gen
            )
            batch = torch.stack(
                [train_tokens[int(s_i) : int(s_i) + seq_len + 1] for s_i in starts], dim=0
            ).to(device=device, dtype=torch.long)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                if isinstance(model, SpinorWYLM):
                    assert compiled_core is not None
                    out = model.forward_loop(
                        batch[:, :-1], core_fn=compiled_core, compute_logits=False
                    )
                    loss_ce = _compute_chunked_ce(
                        out.hidden, _scaled_head_weight(model), batch[:, 1:]
                    )
                    if use_fp_loss:
                        loss_raw = loss_ce + model.cfg.lambda_fp * out.fp_loss
                        step_fp += float(out.fp_loss.detach().item()) / float(cur_ga)
                    else:
                        loss_raw = loss_ce
                else:
                    assert compiled_hidden is not None
                    h_out = compiled_hidden(batch[:, :-1])
                    loss_raw = _compute_chunked_ce(h_out, _scaled_head_weight(model), batch[:, 1:])
                loss = loss_raw / float(cur_ga)
            loss.backward()  # type: ignore[no-untyped-call]
            step_loss += float(loss.item())
            tokens_seen += micro_batch_size * seq_len

        clip_grad_norm_fast(model.parameters(), 1.0)
        opt.step()
        last_loss = step_loss
        last_fp_loss = step_fp
        step += 1

    _sync(device)
    wall_excl = time.perf_counter() - t_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    emb_rms_val = _emb_rms(model)
    s_logit_val = _logit_scale_val(model)

    # IMPORTANT : libère les wrappers compilés et réinitialise Dynamo avant toute éval brute.
    del compiled_core, compiled_hidden, opt
    if device.type == "cuda":
        torch._dynamo.reset()
        torch.cuda.empty_cache()

    eval_win = 2 if smoke_cpu else 16
    ttt_win = 2 if smoke_cpu else 6
    diabla_n = 6 if smoke_cpu else 120
    needle_win = 2 if smoke_cpu else 16
    w8a8_win = 2 if smoke_cpu else 8
    probe_tr_win = 2 if smoke_cpu else 16
    probe_va_win = 2 if smoke_cpu else 8
    probe_steps = 5 if smoke_cpu else 50
    gen_toks = 16 if smoke_cpu else 64
    loop_win = 2 if smoke_cpu else 8
    burn_in_use = 16 if smoke_cpu else GLIAL_WINDOW

    eval_raw, _, _ = _eval_val_rich(
        model,
        val_tokens,
        tokenizer,
        rare_mask,
        tok_byte_lens,
        seq_len=seq_len,
        device=device,
        max_windows=eval_win,
        burn_in=burn_in_use,
    )
    ttt_res = _eval_ttt_fk_on_model(
        model,  # type: ignore[arg-type]
        val_tokens,
        tokenizer,
        seq_len=seq_len,
        device=device,
        n_windows=ttt_win,
    )
    diabla_res = _eval_diabla_p2_rich(
        model,
        diabla_pairs,
        tokenizer,
        tok_byte_lens,
        val_tokens,
        seq_len=seq_len,
        device=device,
        max_pairs=diabla_n,
    )
    needle_res = _eval_needle_4k(
        model,
        val_tokens,
        tokenizer,
        seq_len=seq_len,
        device=device,
        n_windows=needle_win,
        seed=seed,
        with_ttt_fk=False,
    )
    needle_ttt_res: dict[str, object] | None = None
    if arm_name == "B1_light23":
        needle_ttt_res = _eval_needle_4k(
            model,
            val_tokens,
            tokenizer,
            seq_len=seq_len,
            device=device,
            n_windows=needle_win,
            seed=seed,
            with_ttt_fk=True,
        )
    w8a8_res = _eval_w8a8(
        model, val_tokens, tok_byte_lens, seq_len=seq_len, device=device, max_windows=w8a8_win
    )
    probe_res = _eval_probe_mlp_gain(
        model,
        probe_train_tokens,
        val_tokens,
        tok_byte_lens,
        seq_len=seq_len,
        device=device,
        n_train_windows=probe_tr_win,
        n_val_windows=probe_va_win,
        steps=probe_steps,
        seed=seed,
    )
    gen_res = _generate_samples_uncompiled(model, tokenizer, device=device, max_new_tokens=gen_toks)
    loop_diag: dict[str, object] | None = None
    if isinstance(model, SpinorWYLM) and model.cfg.n_iters > 1:
        loop_diag = _eval_loop_diagnostics(
            model,
            val_tokens,
            tok_byte_lens,
            seq_len=seq_len,
            device=device,
            max_windows=loop_win,
            seed=seed,
        )

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ms_per_step = 1000.0 * wall_excl / float(max(1, step))
    tok_per_s = float(tokens_seen) / max(wall_excl, 1e-6)
    print(
        f"  [{arm_name}] params={n_params:,} steps={step} {ms_per_step:.1f}ms/st "
        f"{tok_per_s / 1000:.1f}Ktok/s comp={compile_s:.1f}s VRAM={peak_vram_mb:.1f}MB "
        f"bpc_raw={eval_raw['val_bpc_raw']} ttt={ttt_res['bpc_after_ttt']} "
        f"P2={diabla_res['noisy_bpc']} needle_d={needle_res['needle_4k_delta_nll_bits']} "
        f"w8a8_d={w8a8_res['w8a8_trunk_delta_bpb']} probe={probe_res['probe_mlp_gain']}",
        flush=True,
    )

    return {
        "arm": arm_name,
        "seq_len": seq_len,
        "smoke_cpu": smoke_cpu,
        "n_params": n_params,
        "steps": step,
        "wall_s_excl_compile": round(wall_excl, 2),
        "compile_s": round(compile_s, 2),
        "ms_per_step": round(ms_per_step, 2),
        "tok_per_s": round(tok_per_s, 1),
        "tokens_seen": tokens_seen,
        "peak_vram_mb": round(peak_vram_mb, 1),
        "state_bytes_o1": state_info["state_bytes_o1"],
        "kv_bytes_at_seq_len": state_info["kv_bytes_at_seq_len"],
        "last_loss": round(last_loss, 4),
        "last_fp_loss": round(last_fp_loss, 6),
        "emb_rms": round(emb_rms_val, 6),
        "s_logit": round(s_logit_val, 4),
        "eval_raw": eval_raw,
        "ttt_fk": ttt_res,
        "diabla_p2": diabla_res,
        "needle_4k": needle_res,
        "needle_4k_ttt_fk": needle_ttt_res,
        "w8a8": w8a8_res,
        "probe_mlp": probe_res,
        "generations": gen_res,
        "loop_diagnostics": loop_diag,
    }


def main() -> None:
    """Point d'entrée CLI du banc Phase 2B (`--smoke-cpu` ou run GPU complet / par vagues `--arms`)."""
    ap = argparse.ArgumentParser(description="Banc GPU Phase 2B : Looped Contracting Spinor-WY")
    ap.add_argument("--arms", default=",".join(TOPOLOGY_NAMES))
    ap.add_argument("--train-txt", type=Path, default=Path("data/cache/p2_clean_fr_train.txt"))
    ap.add_argument("--val-txt", type=Path, default=Path("data/cache/p2_clean_fr_val.txt"))
    ap.add_argument(
        "--diabla-jsonl", type=Path, default=Path("data/corpora/diabla/diabla_noisy_fr.jsonl")
    )
    ap.add_argument("--wall-s", type=float, default=120.0)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--eff-tokens-per-step", type=int, default=65_536)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke-cpu", action="store_true")
    ap.add_argument("--merge-existing", action="store_true")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/research/results/bench_phase2b_spinor_wy_gpu.json"),
    )
    args = ap.parse_args()

    selected_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in selected_arms:
        if a not in TOPOLOGY_NAMES and a != "A2_loop_k2_bptt":
            raise ValueError(f"Bras inconnu : {a!r} (attendu dans {TOPOLOGY_NAMES})")

    device = torch.device(
        "cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    seq_len = 64 if args.smoke_cpu else args.seq_len
    micro_bs = 2 if args.smoke_cpu else args.micro_batch_size
    eff_toks = (micro_bs * seq_len) if args.smoke_cpu else args.eff_tokens_per_step

    t_all = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    vram_tot = (
        round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0**3), 2)
        if device.type == "cuda"
        else 0.0
    )
    print(
        f"[PHASE2B START] device={device} ({gpu_name}, {vram_tot} GB) "
        f"triton={TRITON_AVAILABLE} fla={FLA_AVAILABLE} smoke_cpu={args.smoke_cpu} "
        f"arms={selected_arms} seq_len={seq_len} wall_s={args.wall_s}",
        flush=True,
    )

    if args.smoke_cpu and (not args.train_txt.exists() or not args.val_txt.exists()):
        train_docs, val_docs, diabla_pairs = _load_smoke_real_corpus(
            Path("data/train_multidomain/general_fr.txt")
        )
        bpe_vocab = 512
        bpe_cache = Path("experiments/research/results/phase2b_smoke_bpe_v512.json")
    else:
        train_text = args.train_txt.read_text(encoding="utf-8", errors="replace")
        val_text = args.val_txt.read_text(encoding="utf-8", errors="replace")
        train_docs = [d for d in train_text.split("\n\n---\n\n") if d.strip()]
        val_docs = [d for d in val_text.split("\n\n---\n\n") if d.strip()]
        diabla_pairs = _load_diabla_pairs(args.diabla_jsonl)
        bpe_vocab = 8192
        bpe_cache = args.out.parent / "phase2b_bpe_v8192.json"

    tokenizer = FastCurriculumBPE.fit_or_load(
        train_docs,
        cache_path=bpe_cache,
        vocab_size=bpe_vocab,
        fit_sample_bytes=16 * 1024 * 1024,
    )
    all_train_ids = torch.tensor(tokenizer.encode_docs(train_docs), dtype=torch.int32)
    val_ids = torch.tensor(tokenizer.encode_docs(val_docs), dtype=torch.int32)

    # Réserve une tranche STRICTEMENT disjointe de `train_tokens` pour `probe_mlp_gain`.
    probe_reserve = (4 * (seq_len + 1)) if args.smoke_cpu else (20 * (seq_len + 1))
    assert all_train_ids.numel() > probe_reserve + 2 * (seq_len + 1), (
        f"train_tokens trop court ({all_train_ids.numel()}) pour réserver probe ({probe_reserve})"
    )
    train_ids = all_train_ids[:-probe_reserve]
    probe_train_ids = all_train_ids[-probe_reserve:]

    rare_mask, n_rare_vocab = _compute_rare_token_mask(train_ids, tokenizer.vocab_size)
    tok_byte_lens = _precompute_token_byte_lens(tokenizer)

    print(
        f"[PHASE2B DATA] V={tokenizer.vocab_size} train_tok={train_ids.numel():,} "
        f"probe_tok={probe_train_ids.numel():,} val_tok={val_ids.numel():,} "
        f"rare_vocab={n_rare_vocab} diabla={len(diabla_pairs)}",
        flush=True,
    )

    arms_results: dict[str, object] = {}
    if args.merge_existing and args.out.exists():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        if isinstance(prev, dict) and isinstance(prev.get("arms"), dict):
            arms_results.update(prev["arms"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for arm in selected_arms:
        arms_results[arm] = _train_and_eval_arm(
            arm,
            train_tokens=train_ids,
            probe_train_tokens=probe_train_ids,
            val_tokens=val_ids,
            tokenizer=tokenizer,
            rare_mask=rare_mask,
            tok_byte_lens=tok_byte_lens,
            diabla_pairs=diabla_pairs,
            seq_len=seq_len,
            wall_budget_s=args.wall_s,
            eff_tokens_per_step=eff_toks,
            micro_batch_size=micro_bs,
            device=device,
            seed=args.seed,
            smoke_cpu=args.smoke_cpu,
        )
        # Sauvegarde incrémentale après chaque bras (aucune perte si timeout global SIGALRM).
        partial_report: dict[str, object] = {
            "experiment_id": "PHASE2B_LOOPED_SPINOR_WY_GPU",
            "meta": {
                "gpu_name": gpu_name,
                "vram_gb": vram_tot,
                "triton_available": TRITON_AVAILABLE,
                "fla_available": FLA_AVAILABLE,
                "smoke_cpu": args.smoke_cpu,
                "seed": args.seed,
                "seq_len": seq_len,
                "wall_s": args.wall_s,
                "eff_tokens_per_step": eff_toks,
                "micro_batch_size": micro_bs,
                "vocab_size": tokenizer.vocab_size,
                "rare_vocab_ids": n_rare_vocab,
                "n_diabla_available": len(diabla_pairs),
                "gate5_gpu_skipped": True,
                "eval_ema_skipped": True,
                "uncompiled_evals_only": True,
                "total_elapsed_s": round(time.perf_counter() - t_all, 2),
                "complete": len(arms_results) >= len(selected_arms),
            },
            "arms": arms_results,
        }
        args.out.write_text(
            json.dumps(partial_report, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )

    total_s = round(time.perf_counter() - t_all, 2)
    print(f"[PHASE2B DONE] {total_s}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
