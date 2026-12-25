"""Banc GPU 3 bras sur prose FR réelle : `B0_opt` vs `Looped_Gated` vs `Looped_Gated_Polyphase`.

Compare loyalement à ~3,59 M iso-paramètres (`BF16` + `torch.compile` + `MuonAdamW` +
`EmaRmsReadout`) sur `data/train_multidomain/general_fr.txt` (`10 Mo`) -> val
`data/derived/oracle/test.txt` (`256 Ko`), `3` graines (`0, 1, 2`) :
  - Bras 1 : `B0_opt` (`ModernTransformerLM`, 8 couches plates, ~3,592 M),
  - Bras 2 : `Looped_Gated` (`PolyphaseLoopedLM(..., use_polyphase=False)`, R=4, ~3,592 M),
  - Bras 3 : `Looped_Gated_Polyphase` (`PolyphaseLoopedLM(..., use_polyphase=True, K=4)`, R=3 + 1
             tour parallèle sur K=4 phases, ~3,592 M).

Mesure simultanément :
  - `D2` : bpc validation à **temps mural d'entraînement égal** (`--wall-s 60`, timer mis en
    pause pendant les évaluations intermédiaires),
  - `matched_step_along_wall_schedule` : bpc validation aux pas `--eval-steps 200,400,800`
    le long du schedule cosinus mural (non iso-LR entre bras de vitesses différentes ; `lr_scale`
    enregistré explicitement dans chaque point),
  - Stabilité OOD en profondeur (`R_eval in {3, 4, 8, 12}` + arrêt adaptatif causal),
  - Calibration `P6` : ECE + AUROC de la JSD épistémique pour prédire les erreurs d'octet,
  - >= 1 vrai exemple BON et >= 1 vrai exemple MAUVAIS de continuation brute par bras.

Usage :
    uv run --project oracle python -u oracle/bench_polyphase_prose_gpu.py --n0-only
    uv run --project oracle python -u oracle/bench_polyphase_prose_gpu.py --dry-run
    uv run --project oracle python -u oracle/bench_polyphase_prose_gpu.py --device cuda --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from oracle.acol_fast_prose import BYTE_VOCAB, MuonAdamW
from oracle.bench_n2_unified import EmaRmsReadout, _load_bytes, _mean_std
from oracle.bench_prose_duel_gpu import ModernTransformerLM
from oracle.polyphase_loop import PolyphaseConfig, PolyphaseLoopedLM
from oracle.polyphase_loop import run_all_n0 as run_polyphase_n0

FR_TRAIN_PATH = ROOT / "data" / "train_multidomain" / "general_fr.txt"
FR_VAL_PATH = ROOT / "data" / "derived" / "oracle" / "test.txt"
DEFAULT_OUT = ROOT / "experiments" / "research" / "results" / "bench_polyphase_prose_gpu.json"

PROSE_PROMPTS = (
    "La science moderne repose sur l'observation et ",
    "Dans un système physique isolé, l'énergie ",
    "Pour comprendre un texte complexe, il faut ",
    "Au début du vingtième siècle, les chercheurs ",
)

ARM_ORDER = ("B0_opt", "Looped_Gated", "Looped_Gated_Polyphase")


def _as_float(val: object) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    raise TypeError(f"Attendu int/float, reçu {type(val).__name__}")


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _wall_cosine_lr(elapsed_s: float, wall_budget_s: float) -> float:
    """Schedule cosinus continu en fraction du temps mural (warmup 8 %, décroissance -> 0.1)."""
    prog = min(1.0, max(0.0, elapsed_s / max(wall_budget_s, 1e-6)))
    if prog < 0.08:
        return max(0.05, prog / 0.08)
    c_prog = (prog - 0.08) / 0.92
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * c_prog))


def compute_auroc_exact(scores: np.ndarray, labels: np.ndarray) -> float:
    """Calcule l'AUROC exact en O(N log N) avec rangs moyens pour les ex aequo."""
    y = labels.astype(np.int64, copy=False)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y[order]
    n = len(s_sorted)
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = s_sorted[1:] != s_sorted[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    avg_ranks = 0.5 * (starts.astype(np.float64) + 1.0 + ends.astype(np.float64))
    group_ids = np.cumsum(diff) - 1
    ranks = avg_ranks[group_ids]
    sum_ranks_pos = float(ranks[y_sorted == 1].sum())
    u = sum_ranks_pos - 0.5 * float(n_pos * (n_pos + 1))
    return float(u / float(n_pos * n_neg))


def compute_ece_from_conf_correct(
    confs: np.ndarray, correct: np.ndarray, n_bins: int = 10
) -> float:
    """Calcule l'Expected Calibration Error (ECE) exact depuis confiance max et justesse."""
    if len(confs) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(confs))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        if np.any(mask):
            ece += (float(mask.sum()) / n) * abs(
                float(correct[mask].mean()) - float(confs[mask].mean())
            )
    return float(ece)


def build_arm_model(arm_name: str, *, small: bool) -> nn.Module:
    """Construit l'un des 3 bras à ~3,59 M iso-paramètres (ou modèle réduit pour `--dry-run`)."""
    if small:
        if arm_name == "B0_opt":
            return ModernTransformerLM(
                vocab_size=BYTE_VOCAB, d_model=64, n_layers=4, n_heads=2, d_ff=128
            )
        if arm_name == "Looped_Gated":
            return PolyphaseLoopedLM(
                PolyphaseConfig(
                    vocab_size=BYTE_VOCAB,
                    d_model=64,
                    n_heads=2,
                    d_ff=112,
                    r_rounds=2,
                    n_phases=4,
                    use_polyphase=False,
                    use_gated_loop=True,
                )
            )
        if arm_name == "Looped_Gated_Polyphase":
            return PolyphaseLoopedLM(
                PolyphaseConfig(
                    vocab_size=BYTE_VOCAB,
                    d_model=64,
                    n_heads=2,
                    d_ff=112,
                    r_rounds=2,
                    n_phases=4,
                    use_polyphase=True,
                    use_gated_loop=True,
                )
            )
        raise ValueError(f"Bras inconnu : {arm_name}")

    if arm_name == "B0_opt":
        return ModernTransformerLM(
            vocab_size=BYTE_VOCAB, d_model=192, n_layers=8, n_heads=6, d_ff=512
        )
    if arm_name == "Looped_Gated":
        return PolyphaseLoopedLM(
            PolyphaseConfig(
                vocab_size=BYTE_VOCAB,
                d_model=192,
                n_heads=6,
                d_ff=736,
                n_prelude=2,
                n_loop_blocks=2,
                n_coda=2,
                r_rounds=4,
                n_phases=4,
                use_polyphase=False,
                use_gated_loop=True,
            )
        )
    if arm_name == "Looped_Gated_Polyphase":
        return PolyphaseLoopedLM(
            PolyphaseConfig(
                vocab_size=BYTE_VOCAB,
                d_model=192,
                n_heads=6,
                d_ff=736,
                n_prelude=2,
                n_loop_blocks=2,
                n_coda=2,
                r_rounds=3,
                n_phases=4,
                use_polyphase=True,
                use_gated_loop=True,
            )
        )
    raise ValueError(f"Bras inconnu : {arm_name}")


def _unwrap_model(model: nn.Module) -> nn.Module:
    """Retourne le module sous-jacent si `model` est encapsulé par `torch.compile`."""
    orig = getattr(model, "_orig_mod", None)
    return orig if isinstance(orig, nn.Module) else model


def _forward_log_probs(
    model: nn.Module,
    x: Tensor,
    *,
    targets: Tensor | None = None,
    r_rounds: int | None = None,
    adaptive: bool = False,
    compute_jsd: bool = False,
) -> tuple[Tensor, Tensor | None, Tensor | None, float, Tensor | None]:
    """Interface uniforme entre `ModernTransformerLM` et `PolyphaseLoopedLM` (y compris compilés)."""
    unwrapped = _unwrap_model(model)
    if isinstance(unwrapped, PolyphaseLoopedLM):
        out = model(
            x,
            targets=targets,
            r_rounds=r_rounds,
            adaptive=adaptive,
            compute_jsd=compute_jsd,
        )
        return (
            out.log_p_mix,
            out.loss,
            out.epistemic_jsd,
            out.avg_rounds_per_token,
            out.per_token_rounds,
        )
    logits: Tensor = model(x)
    log_p = F.log_softmax(logits.float(), dim=-1)
    loss = (
        F.nll_loss(log_p.reshape(-1, BYTE_VOCAB), targets.reshape(-1), reduction="mean")
        if targets is not None
        else None
    )
    return log_p, loss, None, 1.0, None


@torch.no_grad()
def eval_sliding_metrics(
    model: nn.Module,
    val_ids: Tensor,
    *,
    seq_len: int,
    device: torch.device,
    eval_bsz: int = 16,
    r_rounds: int | None = None,
    adaptive: bool = False,
    collect_calibration: bool = False,
) -> dict[str, object]:
    """Évalue bpc exact sur tous les `len(val_ids) - 1` octets + calibration P6 (ECE & AUROC JSD)."""
    model.eval()
    unwrapped = _unwrap_model(model)
    is_polyphase = isinstance(unwrapped, PolyphaseLoopedLM) and unwrapped.cfg.use_polyphase
    n_tot = int(val_ids.numel())
    stride = max(1, seq_len // 2)

    # Liste de paires `(start, win_len, s0)` couvrant exactement `n_tot - 1` octets cibles.
    windows: list[tuple[int, int, int]] = []
    if n_tot <= seq_len + 1:
        windows.append((0, n_tot - 1, 0))
    else:
        starts = list(range(0, n_tot - seq_len, stride))
        for s in starts:
            windows.append((s, seq_len, 0 if s == 0 else stride))
        covered = starts[-1] + seq_len
        if covered < n_tot - 1:
            rem = (n_tot - 1) - covered
            tail_start = (n_tot - 1) - seq_len
            windows.append((tail_start, seq_len, seq_len - rem))

    total_nll = 0.0
    total_bytes = 0
    rounds_tok_sum = 0.0

    confs_list: list[np.ndarray] = []
    correct_list: list[np.ndarray] = []
    ent_list: list[np.ndarray] = []
    jsd_list: list[np.ndarray] = []

    amp_on = device.type == "cuda"
    # Regrouper les fenêtres par longueur homogène (`seq_len` normalement) pour batching propre.
    idx = 0
    while idx < len(windows):
        cur_len = windows[idx][1]
        batch_w: list[tuple[int, int, int]] = []
        while idx < len(windows) and len(batch_w) < eval_bsz and windows[idx][1] == cur_len:
            batch_w.append(windows[idx])
            idx += 1

        x_b = torch.stack([val_ids[s : s + w_len] for s, w_len, _ in batch_w]).to(device)
        y_b = torch.stack([val_ids[s + 1 : s + w_len + 1] for s, w_len, _ in batch_w]).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            log_p, _, jsd, avg_r, per_tok_r = _forward_log_probs(
                model,
                x_b,
                r_rounds=r_rounds,
                adaptive=adaptive,
                compute_jsd=collect_calibration,
            )

        for row_i, (_, _, s0) in enumerate(batch_w):
            lp_row = log_p[row_i, s0:]  # [L, V]
            y_row = y_b[row_i, s0:]  # [L]
            nll = F.nll_loss(lp_row, y_row, reduction="sum")
            total_nll += float(nll.item())
            n_scored = int(y_row.numel())
            total_bytes += n_scored
            if per_tok_r is not None:
                rounds_tok_sum += float(per_tok_r[row_i, s0:].float().sum().item())
            else:
                rounds_tok_sum += avg_r * float(n_scored)

            if collect_calibration:
                probs = lp_row.exp()
                max_p, pred = probs.max(dim=-1)
                corr = (pred == y_row).to(torch.uint8)
                ent = -(probs * torch.where(probs > 0.0, lp_row, torch.zeros_like(lp_row))).sum(
                    dim=-1
                )
                confs_list.append(max_p.cpu().numpy())
                correct_list.append(corr.cpu().numpy())
                ent_list.append(ent.cpu().numpy())
                if jsd is not None and is_polyphase:
                    jsd_list.append(jsd[row_i, s0:].cpu().numpy())

    assert total_bytes == n_tot - 1, f"Coverage mismatch: {total_bytes} vs {n_tot - 1}"
    val_bpc = total_nll / (max(1, total_bytes) * math.log(2.0))
    res: dict[str, object] = {
        "val_bpc": round(val_bpc, 4),
        "total_bytes_scored": total_bytes,
        "avg_rounds": round(rounds_tok_sum / max(1, total_bytes), 2),
    }

    if collect_calibration and confs_list:
        confs = np.concatenate(confs_list)
        corr_arr = np.concatenate(correct_list)
        errors = 1 - corr_arr
        ents = np.concatenate(ent_list)
        res["ece"] = round(compute_ece_from_conf_correct(confs, corr_arr), 5)
        res["error_rate"] = round(float(errors.mean()), 4)
        res["entropy_auroc_error"] = round(compute_auroc_exact(ents, errors), 4)
        if jsd_list:
            jsds = np.concatenate(jsd_list)
            res["jsd_auroc_error"] = round(compute_auroc_exact(jsds, errors), 4)
            err_mask = errors == 1
            ok_mask = errors == 0
            res["jsd_mean_all"] = round(float(jsds.mean()), 6)
            res["jsd_mean_correct"] = round(
                float(jsds[ok_mask].mean()) if ok_mask.any() else 0.0, 6
            )
            res["jsd_mean_error"] = round(
                float(jsds[err_mask].mean()) if err_mask.any() else 0.0, 6
            )
    return res


@torch.no_grad()
def generate_prose_samples(
    model: nn.Module,
    val_ids: Tensor,
    *,
    device: torch.device,
    gen_bytes: int = 96,
) -> dict[str, object]:
    """Génère de vraies continuations brutes sur validation et extrait 1 BON + 1 MAUVAIS exemple."""
    model.eval()
    val_bytes = bytes(val_ids[:8192].tolist())
    val_text = val_bytes.decode("utf-8", errors="replace")
    snippets = [s.strip() for s in val_text.split("\n") if len(s.strip()) >= 110][:8]
    if len(snippets) < 2:
        snippets = [
            p + "le modèle apprend à partir d'expériences réelles sans surajustement."
            for p in PROSE_PROMPTS
        ]

    amp_on = device.type == "cuda"
    scored: list[dict[str, object]] = []
    for sn in snippets[:6]:
        raw = sn.encode("utf-8")
        if len(raw) < 80:
            continue
        prompt_b = raw[:48]
        target_b = raw[48 : min(len(raw), 48 + gen_bytes)]
        full = torch.tensor(list(prompt_b + target_b), dtype=torch.long, device=device).unsqueeze(0)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            log_p, _, jsd, _, _ = _forward_log_probs(model, full[:, :-1], compute_jsd=True)
        p_len = len(prompt_b)
        nll = F.nll_loss(
            log_p[:, p_len - 1 :, :].reshape(-1, BYTE_VOCAB),
            full[:, p_len:].reshape(-1),
            reduction="mean",
        )
        bpc = float(nll.item()) / math.log(2.0)

        ctx = torch.tensor(list(prompt_b), dtype=torch.long, device=device).unsqueeze(0)
        gen_out = bytearray()
        rng_gen = torch.Generator(device=device)
        rng_gen.manual_seed(123)
        for _ in range(min(gen_bytes, len(target_b))):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                g_lp, _, _, _, _ = _forward_log_probs(model, ctx[:, -256:], compute_jsd=False)
                probs = (g_lp[:, -1, :] / 0.8).softmax(dim=-1)
            sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum_p = torch.cumsum(sorted_p, dim=-1)
            keep = cum_p <= 0.9
            keep[:, 0] = True
            filtered = sorted_p * keep
            filtered = filtered / filtered.sum(dim=-1, keepdim=True)
            pick = torch.multinomial(filtered, num_samples=1, generator=rng_gen)
            tok = sorted_idx.gather(-1, pick)
            gen_out.append(int(tok.item()))
            ctx = torch.cat((ctx, tok), dim=1)

        item: dict[str, object] = {
            "prompt": prompt_b.decode("utf-8", errors="replace"),
            "expected": target_b.decode("utf-8", errors="replace"),
            "generated_raw": bytes(gen_out).decode("utf-8", errors="replace"),
            "bpc": round(bpc, 4),
        }
        if jsd is not None:
            item["mean_epistemic_jsd"] = round(float(jsd[:, p_len - 1 :].mean().item()), 6)
        scored.append(item)

    scored.sort(key=lambda d: float(d["bpc"]))  # type: ignore[arg-type]
    return {
        "good_example": scored[0] if scored else {},
        "bad_example": scored[-1] if scored else {},
        "all_checked": len(scored),
    }


def run_benchmark(
    *,
    device: torch.device,
    seeds: list[int],
    wall_budget_s: float,
    max_steps: int,
    eval_steps: tuple[int, ...],
    batch_size: int,
    seq_len: int,
    train_mb: int,
    val_kb: int,
    use_compile: bool,
    small: bool,
) -> dict[str, object]:
    """Exécute le duel 3 bras sur prose FR réelle (D2 temps mural + D1 pas/jetons + OOD + P6)."""
    train_ids = _load_bytes(FR_TRAIN_PATH, train_mb * 1_000_000)
    val_ids = _load_bytes(FR_VAL_PATH, val_kb * 1024)
    eval_bsz = 4 if small else 16

    print(
        f"\n[POLYPHASE PROSE DUEL] train={len(train_ids) / 1e6:.2f} Mo val={len(val_ids) / 1024:.1f} Ko "
        f"seeds={seeds} wall_budget={wall_budget_s:.0f}s/bras eval_steps={eval_steps}",
        flush=True,
    )

    arm_runs: dict[str, list[dict[str, object]]] = {arm: [] for arm in ARM_ORDER}
    samples: dict[str, object] = {}
    eval_steps_set = set(eval_steps)

    for arm_name in ARM_ORDER:
        if use_compile and device.type == "cuda":
            torch._dynamo.reset()
        for seed in seeds:
            _seed_all(seed)
            model = build_arm_model(arm_name, small=small).to(device)
            n_params = sum(p.numel() for p in model.parameters())
            opt = MuonAdamW(model, lr_muon=0.02, lr_adam=3e-3, wd_muon=0.01, wd_adam=0.01)
            ema_ro = EmaRmsReadout(model, tau_ema=80.0, tau_rms=40.0)

            train_mod: nn.Module = model
            if use_compile and device.type == "cuda":
                train_mod = torch.compile(model)  # type: ignore[assignment]

            max_start = len(train_ids) - seq_len - 2

            def _next_batch(
                gen: np.random.Generator, m_start: int = max_start
            ) -> tuple[Tensor, Tensor]:
                starts = gen.integers(0, m_start, size=batch_size)
                idx_mat = starts[:, None] + np.arange(seq_len + 1)[None, :]
                blk = train_ids[torch.from_numpy(idx_mat)].to(device, non_blocking=True)
                return blk[:, :-1], blk[:, 1:]

            if use_compile and device.type == "cuda":
                warm_rng = np.random.default_rng(seed * 1009 + 1)
                for _ in range(2):
                    xb, yb = _next_batch(warm_rng)
                    opt.zero_grad()
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _, loss_w, _, _, _ = _forward_log_probs(
                            train_mod, xb, targets=yb, compute_jsd=False
                        )
                        assert loss_w is not None
                    torch.autograd.backward(loss_w)
                    opt.zero_grad()
                _sync(device)

            rng = np.random.default_rng(seed * 1009 + 7)
            _sync(device)
            t_start = time.perf_counter()
            step = 0
            elapsed = 0.0
            step_checkpoints: dict[str, dict[str, float]] = {}
            curve: list[dict[str, float]] = []
            next_log_t = wall_budget_s / 4.0

            train_mod.train()
            while step < max_steps:
                xb, yb = _next_batch(rng)
                opt.zero_grad()
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    _, loss, _, _, _ = _forward_log_probs(
                        train_mod, xb, targets=yb, compute_jsd=False
                    )
                    assert loss is not None
                torch.autograd.backward(loss)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                cur_lr_scale = _wall_cosine_lr(elapsed, wall_budget_s)
                opt.set_lr_scale(cur_lr_scale)
                opt.step()
                ema_ro.update()
                step += 1

                if step in eval_steps_set:
                    _sync(device)
                    t_pause0 = time.perf_counter()
                    elapsed = t_pause0 - t_start
                    ev_raw = eval_sliding_metrics(
                        model, val_ids, seq_len=seq_len, device=device, eval_bsz=eval_bsz
                    )
                    stash_ck = ema_ro.apply_and_stash()
                    ev_ema = eval_sliding_metrics(
                        model, val_ids, seq_len=seq_len, device=device, eval_bsz=eval_bsz
                    )
                    ema_ro.restore(stash_ck)
                    train_mod.train()
                    step_checkpoints[str(step)] = {
                        "step": float(step),
                        "tokens_seen": float(step * batch_size * seq_len),
                        "train_wall_s": round(elapsed, 2),
                        "lr_scale": round(cur_lr_scale, 4),
                        "val_bpc_raw": _as_float(ev_raw["val_bpc"]),
                        "val_bpc_ema_rms": _as_float(ev_ema["val_bpc"]),
                    }
                    _sync(device)
                    t_start += time.perf_counter() - t_pause0

                if step % 10 == 0 or step == max_steps or small:
                    _sync(device)
                    elapsed = time.perf_counter() - t_start
                    if elapsed >= next_log_t and elapsed < wall_budget_s:
                        curve.append(
                            {
                                "wall_s": round(elapsed, 2),
                                "step": float(step),
                                "train_bpc": round(float(loss.item()) / math.log(2.0), 4),
                            }
                        )
                        next_log_t += wall_budget_s / 4.0
                    if elapsed >= wall_budget_s:
                        break

            _sync(device)
            wall_s = time.perf_counter() - t_start
            bytes_seen = step * batch_size * seq_len
            kb_s = (bytes_seen / 1024.0) / max(wall_s, 1e-6)
            ms_step = (wall_s * 1000.0) / max(1, step)

            # Évaluation finale brute + EMA-RMS + calibration P6.
            ev_final_raw = eval_sliding_metrics(
                model,
                val_ids,
                seq_len=seq_len,
                device=device,
                eval_bsz=eval_bsz,
                collect_calibration=False,
            )
            stash = ema_ro.apply_and_stash()
            ev_final_ema = eval_sliding_metrics(
                model,
                val_ids,
                seq_len=seq_len,
                device=device,
                eval_bsz=eval_bsz,
                collect_calibration=True,
            )

            # Stabilité OOD en profondeur + arrêt adaptatif sur modèles bouclés.
            ood_depth: dict[str, dict[str, object]] = {}
            if isinstance(model, PolyphaseLoopedLM):
                for r_eval in (3, 4, 8, 12):
                    ood_res = eval_sliding_metrics(
                        model,
                        val_ids,
                        seq_len=seq_len,
                        device=device,
                        eval_bsz=eval_bsz,
                        r_rounds=r_eval,
                        collect_calibration=False,
                    )
                    ood_depth[f"R={r_eval}"] = {
                        "val_bpc": ood_res["val_bpc"],
                        "total_f_rounds_per_branch": r_eval + (1 if model.cfg.use_polyphase else 0),
                    }
                adapt_res = eval_sliding_metrics(
                    model,
                    val_ids,
                    seq_len=seq_len,
                    device=device,
                    eval_bsz=eval_bsz,
                    r_rounds=12,
                    adaptive=True,
                    collect_calibration=False,
                )
                ood_depth["adaptive_max12"] = {
                    "val_bpc": adapt_res["val_bpc"],
                    "avg_rounds": adapt_res["avg_rounds"],
                }

            if seed == seeds[0]:
                samples[arm_name] = generate_prose_samples(
                    model, val_ids, device=device, gen_bytes=32 if small else 96
                )

            ema_ro.restore(stash)
            del train_mod, opt, ema_ro, model
            if device.type == "cuda":
                torch.cuda.empty_cache()

            run_rec: dict[str, object] = {
                "seed": seed,
                "n_params": n_params,
                "steps": step,
                "wall_s": round(wall_s, 2),
                "ms_per_step": round(ms_step, 2),
                "kb_per_s": round(kb_s, 1),
                "bytes_seen_mb": round(bytes_seen / 1e6, 2),
                "val_bpc_raw": ev_final_raw["val_bpc"],
                "val_bpc_ema_rms": ev_final_ema["val_bpc"],
                "ece": ev_final_ema.get("ece"),
                "error_rate": ev_final_ema.get("error_rate"),
                "entropy_auroc_error": ev_final_ema.get("entropy_auroc_error"),
                "jsd_auroc_error": ev_final_ema.get("jsd_auroc_error"),
                "jsd_mean_correct": ev_final_ema.get("jsd_mean_correct"),
                "jsd_mean_error": ev_final_ema.get("jsd_mean_error"),
                "step_checkpoints": step_checkpoints,
                "ood_depth": ood_depth,
                "curve": curve,
            }
            arm_runs[arm_name].append(run_rec)
            jsd_str = (
                f" jsd_auroc={run_rec['jsd_auroc_error']}"
                if run_rec["jsd_auroc_error"] is not None
                else ""
            )
            print(
                f"  [{arm_name:22s} s={seed}] params={n_params:,} steps={step:4d} wall={wall_s:5.1f}s "
                f"({ms_step:5.1f}ms/st, {kb_s:6.1f} Ko/s) raw={ev_final_raw['val_bpc']} "
                f"ema={ev_final_ema['val_bpc']}{jsd_str}",
                flush=True,
            )

    summary: dict[str, object] = {}
    for arm_name, recs in arm_runs.items():
        arm_sum: dict[str, object] = {
            "n_params": recs[0]["n_params"] if recs else 0,
            "steps_mean": round(float(np.mean([_as_float(r["steps"]) for r in recs])), 1),
            "kb_per_s": _mean_std([_as_float(r["kb_per_s"]) for r in recs]),
            "val_bpc_raw": _mean_std([_as_float(r["val_bpc_raw"]) for r in recs]),
            "val_bpc_ema_rms": _mean_std([_as_float(r["val_bpc_ema_rms"]) for r in recs]),
            "ece": _mean_std([_as_float(r["ece"]) for r in recs if r["ece"] is not None]),
            "entropy_auroc_error": _mean_std(
                [
                    _as_float(r["entropy_auroc_error"])
                    for r in recs
                    if r["entropy_auroc_error"] is not None
                ]
            ),
        }
        if any(r.get("jsd_auroc_error") is not None for r in recs):
            arm_sum["jsd_auroc_error"] = _mean_std(
                [
                    _as_float(r["jsd_auroc_error"])
                    for r in recs
                    if r.get("jsd_auroc_error") is not None
                ]
            )
            arm_sum["jsd_mean_correct"] = _mean_std(
                [
                    _as_float(r["jsd_mean_correct"])
                    for r in recs
                    if r.get("jsd_mean_correct") is not None
                ]
            )
            arm_sum["jsd_mean_error"] = _mean_std(
                [
                    _as_float(r["jsd_mean_error"])
                    for r in recs
                    if r.get("jsd_mean_error") is not None
                ]
            )

        # Agrégation des checkpoints appariés par pas le long du schedule mural (non iso-LR).
        matched_steps: dict[str, object] = {}
        for st in eval_steps:
            key = str(st)
            ck_list: list[dict[str, float]] = []
            for r in recs:
                cks = r.get("step_checkpoints")
                if isinstance(cks, dict) and key in cks:
                    ck_val = cks[key]
                    if isinstance(ck_val, dict):
                        ck_list.append(ck_val)
            if ck_list:
                matched_steps[key] = {
                    "n_seeds_reached": len(ck_list),
                    "lr_scale_mean": _mean_std([float(c["lr_scale"]) for c in ck_list]),
                    "val_bpc_raw": _mean_std([float(c["val_bpc_raw"]) for c in ck_list]),
                    "val_bpc_ema_rms": _mean_std([float(c["val_bpc_ema_rms"]) for c in ck_list]),
                }
        arm_sum["matched_step_along_wall_schedule"] = matched_steps

        # Agrégation OOD en profondeur.
        ood_summary: dict[str, object] = {}
        for ood_k in ("R=3", "R=4", "R=8", "R=12", "adaptive_max12"):
            vals: list[float] = []
            for r in recs:
                ood_d = r.get("ood_depth")
                if isinstance(ood_d, dict) and ood_k in ood_d:
                    entry = ood_d[ood_k]
                    if isinstance(entry, dict) and "val_bpc" in entry:
                        vals.append(_as_float(entry["val_bpc"]))
            if vals:
                ood_summary[ood_k] = _mean_std(vals)
        if ood_summary:
            arm_sum["ood_depth"] = ood_summary
        summary[arm_name] = arm_sum

    return {
        "summary": summary,
        "runs": arm_runs,
        "samples": samples,
    }


def run_bench_n0() -> dict[str, object]:
    """Exécute les portes N0 du modèle + vérifications du banc (iso-params, AUROC, ECE)."""
    n0_model = run_polyphase_n0()
    p_counts = {
        arm: sum(p.numel() for p in build_arm_model(arm, small=False).parameters())
        for arm in ARM_ORDER
    }
    p_ref = float(p_counts["B0_opt"])
    iso_err = max(abs(float(v) - p_ref) / p_ref for v in p_counts.values())

    # Parité AUROC exact O(N log N) vs force brute O(N^2) avec ex aequo.
    rng = np.random.default_rng(7)
    scores = np.round(rng.uniform(0.0, 1.0, size=64), 1)
    labels = rng.integers(0, 2, size=64)
    auroc_fast = compute_auroc_exact(scores, labels)
    pos_s = scores[labels == 1]
    neg_s = scores[labels == 0]
    auroc_bf = float(
        (pos_s[:, None] > neg_s[None, :]).mean() + 0.5 * (pos_s[:, None] == neg_s[None, :]).mean()
    )
    auroc_err = abs(auroc_fast - auroc_bf)

    ece_val = compute_ece_from_conf_correct(np.array([0.8, 0.8, 0.2, 0.2]), np.array([1, 1, 0, 0]))
    all_pass = (
        bool(n0_model["all_n0_pass"])
        and iso_err < 0.02
        and auroc_err < 1e-12
        and 0.0 <= ece_val <= 1.0
    )
    return {
        "polyphase_n0": n0_model,
        "iso_params": p_counts,
        "iso_max_rel_diff": round(iso_err, 6),
        "auroc_parity_err": auroc_err,
        "ece_sanity": round(ece_val, 4),
        "all_n0_pass": all_pass,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n0-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--wall-s", type=float, default=60.0)
    parser.add_argument("--max-steps", type=int, default=100000)
    parser.add_argument("--eval-steps", default="200,400,800")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--train-mb", type=int, default=10)
    parser.add_argument("--val-kb", type=int, default=256)
    parser.add_argument("--compile", type=int, default=1)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    n0 = run_bench_n0()
    print(
        f"[POLYPHASE N0] all_pass={n0['all_n0_pass']} iso_params={n0['iso_params']} "
        f"iso_diff={n0['iso_max_rel_diff']}",
        flush=True,
    )
    if args.n0_only:
        if not n0["all_n0_pass"]:
            sys.exit(1)
        return
    if not n0["all_n0_pass"]:
        raise RuntimeError("Échec d'une porte N0 bloquante — arrêt avant exécution.")

    eval_steps: tuple[int, ...]
    if args.dry_run:
        device = torch.device("cpu")
        seeds = [0]
        wall_s = 1.0
        max_steps = 4
        eval_steps = (2, 4)
        bsz, seq_len, train_mb, val_kb = 2, 128, 1, 2
        use_compile = False
        small = True
    else:
        device = torch.device(args.device)
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        wall_s = args.wall_s
        max_steps = args.max_steps
        eval_steps = tuple(int(s.strip()) for s in args.eval_steps.split(",") if s.strip())
        bsz, seq_len, train_mb, val_kb = args.batch_size, args.seq_len, args.train_mb, args.val_kb
        use_compile = bool(args.compile)
        small = False

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        gpu_name = torch.cuda.get_device_name(device)
    else:
        gpu_name = "CPU"

    t_all = time.perf_counter()
    duel = run_benchmark(
        device=device,
        seeds=seeds,
        wall_budget_s=wall_s,
        max_steps=max_steps,
        eval_steps=eval_steps,
        batch_size=bsz,
        seq_len=seq_len,
        train_mb=train_mb,
        val_kb=val_kb,
        use_compile=use_compile,
        small=small,
    )

    total_wall_s = round(time.perf_counter() - t_all, 2)
    report: dict[str, object] = {
        "meta": {
            "device": str(device),
            "gpu_name": gpu_name,
            "seeds": seeds,
            "wall_budget_s": wall_s,
            "eval_steps": list(eval_steps),
            "batch_size": bsz,
            "seq_len": seq_len,
            "train_mb": train_mb,
            "val_kb": val_kb,
            "compile": use_compile,
            "dry_run": args.dry_run,
            "total_wall_s": total_wall_s,
        },
        "n0_gates": n0,
        "summary": duel["summary"],
        "runs": duel["runs"],
        "samples": duel["samples"],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[POLYPHASE PROSE] Terminé en {total_wall_s}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
