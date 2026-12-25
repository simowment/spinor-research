"""Banc GPU Run 1 — Déblocage systèmes L1+L2 & Mini-Matrice L3/coda d=512 sur prose FR réelle.

Évalue en un seul run Colab GPU (< 10 min sur A100/H100, `seed=0`) le plan issu de #41/#44 :
  - **Porte L2 GPU** (`V=8192, K=4, B=64, T=270, d=512`) : parité numérique exacte
    (`|Δloss| < 1e-5`, `|Δjsd| < 1e-5`) et pic VRAM de la tête chunkée (`< 0.8 Go`).
  - **Partie A — Duel loyal `d=192`** (`V=256, B=16, T=1024, 30 s/bras, 10 Mo FR -> 256 Ko val`,
    `FastMuonAdamW + FastEmaRmsReadout`, `BF16 + torch.compile`) :
      1. `B0_opt_fast` (`ModernTransformerLM`, 8L)
      2. `Looped_Gated_fast` (`PolyphaseLoopedLM`, `R=4, use_polyphase=False`)
      3. `Polyphase_fast` (`PolyphaseLoopedLM`, `R=3, K=4, use_polyphase=True`)
  - **Partie B — Mini-Matrice `d=512`** (`64 Mo general_fr.txt -> 256 Ko test.txt` propre +
    sonde bruitée réelle `DiaBLa` P2, `60 s/bras`, checkpoints à `15, 30, 45, 60 s` hors eval,
    octets/pas & contexte appariés entre Byte et BPE `V=8192` train-only) :
      1. `Byte_V256_Poly_coda2`
      2. `BPE_V8192_Poly_coda2`
      3. `BPE_V8192_Poly_coda1`
      4. `BPE_V8192_Poly_coda0`
      5. `BPE_V8192_B0_opt` (iso-paramètres `< 1 %` de `BPE_V8192_Poly_coda2`)

Usage :
    uv run --project oracle python -u oracle/bench_polyphase_speed_run1.py --n0-only
    uv run --project oracle python -u oracle/bench_polyphase_speed_run1.py --dry-run
    uv run --project oracle python -u oracle/bench_polyphase_speed_run1.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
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
from oracle.bench_polyphase_prose_gpu import (
    PROSE_PROMPTS,
    _as_float,
    _seed_all,
    _sync,
    _unwrap_model,
    _wall_cosine_lr,
    compute_auroc_exact,
    compute_ece_from_conf_correct,
)
from oracle.bench_prose_duel_gpu import ExactByteBPE, ModernTransformerBlock, ModernTransformerLM
from oracle.fast_optim import FastEmaRmsReadout, FastMuonAdamW, clip_grad_norm_fast
from oracle.polyphase_loop import (
    PolyphaseConfig,
    PolyphaseLoopedLM,
    _chunked_polyphase_loss_and_jsd,
)
from oracle.polyphase_loop import run_all_n0 as run_polyphase_n0

FR_TRAIN_PATH = ROOT / "data" / "train_multidomain" / "general_fr.txt"
FR_VAL_PATH = ROOT / "data" / "derived" / "oracle" / "test.txt"
DIABLA_BUNDLE_PATH = ROOT / "data" / "corpora" / "diabla" / "diabla_noisy_fr.jsonl"
DIABLA_DIALOGUES_DIR = (
    ROOT / "data" / "corpora" / "diabla" / "DiaBLa-dataset-master" / "DiaBLa-corpus" / "dialogues"
)
DEFAULT_OUT = ROOT / "experiments" / "research" / "results" / "bench_polyphase_speed_run1.json"

PART_A_ARMS = ("B0_opt_fast", "Looped_Gated_fast", "Polyphase_fast")
PART_B_ARMS = (
    "Byte_V256_Poly_coda2",
    "BPE_V8192_Poly_coda2",
    "BPE_V8192_Poly_coda1",
    "BPE_V8192_Poly_coda0",
    "BPE_V8192_B0_opt",
)

# Temps par pas eager Muon mesurés dans bench_polyphase_prose_gpu.json (référence #41).
EAGER_MUON_BASELINE_MS: dict[str, float] = {
    "B0_opt_fast": 66.36,
    "Looped_Gated_fast": 61.46,
    "Polyphase_fast": 65.23,
}

# Pics BF16/FP16 Tensor Core denses (FLOP/s) pour calcul MFU transparent.
GPU_PEAK_BF16_FLOPS: tuple[tuple[str, float], ...] = (
    ("H100", 989e12),
    ("H200", 989e12),
    ("A100", 312e12),
    ("L40S", 362e12),
    ("L40", 181e12),
    ("L4", 121e12),
    ("T4", 65e12),
)


def _gpu_peak_bf16_flops(gpu_name: str) -> float:
    """Retourne le débit crête BF16 dense nominal du GPU détecté (en FLOP/s)."""
    upper = gpu_name.upper()
    for token, peak in GPU_PEAK_BF16_FLOPS:
        if token in upper:
            return peak
    return 0.0


def _round_to_16(value: float) -> int:
    """Arrondit une longueur de séquence au multiple de 16 le plus proche (>= 16)."""
    return max(16, round(value / 16.0) * 16)


def _slice_utf8_boundary(raw: bytes, idx: int) -> int:
    """Recule `idx` si nécessaire pour ne jamais couper un caractère UTF-8 multi-octets."""
    pos = min(len(raw), max(0, idx))
    while 0 < pos < len(raw) and (raw[pos] & 0xC0) == 0x80:
        pos -= 1
    return pos


def _bpe_raw_token_byte_lens(bpe: ExactByteBPE) -> list[int]:
    """Retourne la longueur exacte en octets bruts de chaque jeton BPE (sans U+FFFD de coupure)."""
    hf_tok = bpe._hf_tok
    if hf_tok is not None:
        id_to_tok = hf_tok.id_to_token  # type: ignore[attr-defined]
        lens: list[int] = []
        for tid in range(bpe.vocab_size):
            tok_str = id_to_tok(tid)
            if not isinstance(tok_str, str):
                raise TypeError(f"Jeton BPE introuvable pour id={tid}")
            # En ByteLevel (GPT-2), chaque octet brut 0..255 est bijecté vers 1 point de code.
            lens.append(len(tok_str))
        return lens
    return [len(chunk) for chunk in bpe._id_to_bytes]


def _load_clean_utf8(path: Path, max_bytes: int) -> tuple[bytes, str]:
    """Charge un préfixe borné en UTF-8 valide et recalé exactement sur sa ré-encodage UTF-8."""
    raw = path.read_bytes()[:max_bytes]
    text = raw.decode("utf-8", errors="replace")
    return text.encode("utf-8"), text


def load_diabla_noisy_pairs(max_pairs: int | None = None) -> list[tuple[str, str]]:
    """Charge les vraies paires françaises bruitées DiaBLa (`original_text != normalised_version`)."""
    pairs: list[tuple[str, str]] = []
    if DIABLA_BUNDLE_PATH.exists():
        for line in DIABLA_BUNDLE_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row: object = json.loads(line)
            if not isinstance(row, dict):
                continue
            orig = str(row.get("original_text") or "").strip()
            norm = str(row.get("normalised_version") or "").strip()
            if orig and norm and orig != norm:
                pairs.append((orig, norm))
    elif DIABLA_DIALOGUES_DIR.exists():
        for path in sorted(DIABLA_DIALOGUES_DIR.glob("*.json")):
            payload: object = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                continue
            utterances = payload.get("utterances")
            if not isinstance(utterances, dict):
                continue
            for key in sorted(utterances.keys(), key=lambda s: int(s) if s.isdigit() else 0):
                turn = utterances[key]
                if not isinstance(turn, dict) or turn.get("language") != "french":
                    continue
                orig = str(turn.get("original_text") or "").strip()
                norm = str(turn.get("normalised_version") or "").strip()
                if orig and norm and orig != norm:
                    pairs.append((orig, norm))
    else:
        raise FileNotFoundError(
            f"Données DiaBLa introuvables ({DIABLA_BUNDLE_PATH} ni {DIABLA_DIALOGUES_DIR})"
        )
    if not pairs:
        raise ValueError("Aucune paire DiaBLa française bruitée chargée")
    if max_pairs is not None:
        return pairs[:max_pairs]
    return pairs


def build_part_a_model(arm_name: str, *, small: bool) -> nn.Module:
    """Construit un des 3 bras du duel loyal `d=192` (`V=256`, ~3,59 M params)."""
    if small:
        if arm_name == "B0_opt_fast":
            return ModernTransformerLM(
                vocab_size=BYTE_VOCAB, d_model=64, n_layers=4, n_heads=2, d_ff=128
            )
        if arm_name == "Looped_Gated_fast":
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
                    chunk_head_tokens=0,
                )
            )
        if arm_name == "Polyphase_fast":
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
                    chunk_head_tokens=0,
                )
            )
        raise ValueError(f"Bras Partie A inconnu : {arm_name}")

    if arm_name == "B0_opt_fast":
        return ModernTransformerLM(
            vocab_size=BYTE_VOCAB, d_model=192, n_layers=8, n_heads=6, d_ff=512
        )
    if arm_name == "Looped_Gated_fast":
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
                chunk_head_tokens=0,
            )
        )
    if arm_name == "Polyphase_fast":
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
                chunk_head_tokens=0,
            )
        )
    raise ValueError(f"Bras Partie A inconnu : {arm_name}")


def build_part_b_model(
    arm_name: str,
    *,
    bpe_vocab_size: int,
    small: bool,
    chunk_head_tokens: int = 1024,
) -> nn.Module:
    """Construit un des 5 bras de la mini-matrice `d=512` (`B0_opt` iso-params < 1 % vs `Poly_coda2`)."""
    if small:
        if arm_name == "Byte_V256_Poly_coda2":
            return PolyphaseLoopedLM(
                PolyphaseConfig(
                    vocab_size=BYTE_VOCAB,
                    d_model=64,
                    n_heads=2,
                    d_ff=128,
                    n_prelude=1,
                    n_loop_blocks=1,
                    n_coda=2,
                    r_rounds=2,
                    n_phases=4,
                    use_polyphase=True,
                    use_gated_loop=True,
                    chunk_head_tokens=0,
                )
            )
        if arm_name in ("BPE_V8192_Poly_coda2", "BPE_V8192_Poly_coda1", "BPE_V8192_Poly_coda0"):
            n_coda = int(arm_name[-1])
            return PolyphaseLoopedLM(
                PolyphaseConfig(
                    vocab_size=bpe_vocab_size,
                    d_model=64,
                    n_heads=2,
                    d_ff=128,
                    n_prelude=1,
                    n_loop_blocks=1,
                    n_coda=n_coda,
                    r_rounds=2,
                    n_phases=4,
                    use_polyphase=True,
                    use_gated_loop=True,
                    chunk_head_tokens=64,
                )
            )
        if arm_name == "BPE_V8192_B0_opt":
            return ModernTransformerLM(
                vocab_size=bpe_vocab_size, d_model=64, n_layers=4, n_heads=2, d_ff=128
            )
        raise ValueError(f"Bras Partie B inconnu : {arm_name}")

    if arm_name == "Byte_V256_Poly_coda2":
        return PolyphaseLoopedLM(
            PolyphaseConfig(
                vocab_size=BYTE_VOCAB,
                d_model=512,
                n_heads=8,
                d_ff=1792,
                n_prelude=2,
                n_loop_blocks=2,
                n_coda=2,
                r_rounds=3,
                n_phases=4,
                use_polyphase=True,
                use_gated_loop=True,
                chunk_head_tokens=0,
            )
        )
    if arm_name in ("BPE_V8192_Poly_coda2", "BPE_V8192_Poly_coda1", "BPE_V8192_Poly_coda0"):
        n_coda = int(arm_name[-1])
        return PolyphaseLoopedLM(
            PolyphaseConfig(
                vocab_size=bpe_vocab_size,
                d_model=512,
                n_heads=8,
                d_ff=1792,
                n_prelude=2,
                n_loop_blocks=2,
                n_coda=n_coda,
                r_rounds=3,
                n_phases=4,
                use_polyphase=True,
                use_gated_loop=True,
                chunk_head_tokens=chunk_head_tokens,
            )
        )
    if arm_name == "BPE_V8192_B0_opt":
        # 8 couches, d=512, d_ff=1248 -> 27,928,064 params (+0,47 % vs BPE_V8192_Poly_coda2 27,797,248).
        return ModernTransformerLM(
            vocab_size=bpe_vocab_size, d_model=512, n_layers=8, n_heads=8, d_ff=1248
        )
    raise ValueError(f"Bras Partie B inconnu : {arm_name}")


def _block_step_flops(d_model: int, d_ff: int, bsz: int, seq_len: int) -> float:
    """Estime les FLOPs avant+arrière (6N + attention 12*B*T^2*d) d'un bloc ModernTransformer."""
    proj_params = 4 * d_model * d_model + 3 * d_model * d_ff
    return float(6 * proj_params * bsz * seq_len + 12 * bsz * seq_len * seq_len * d_model)


def estimate_step_flops(model: nn.Module, bsz: int, seq_len: int) -> float:
    """Estime les FLOPs avant+arrière d'un pas d'entraînement (couches bouclées et K branches inclus)."""
    unwrapped = _unwrap_model(model)
    if isinstance(unwrapped, PolyphaseLoopedLM):
        cfg = unwrapped.cfg
        one_blk = _block_step_flops(cfg.d_model, cfg.d_ff, bsz, seq_len)
        one_blk_k = _block_step_flops(
            cfg.d_model, cfg.d_ff, bsz * (cfg.n_phases if cfg.use_polyphase else 1), seq_len
        )
        prelude_f = cfg.n_prelude * one_blk
        loop_f = cfg.r_rounds * cfg.n_loop_blocks * one_blk
        branch_f = (cfg.n_loop_blocks * one_blk_k) if cfg.use_polyphase else 0.0
        coda_f = cfg.n_coda * (one_blk_k if cfg.use_polyphase else one_blk)
        k_mul = cfg.n_phases if cfg.use_polyphase else 1
        head_f = float(6 * cfg.d_model * cfg.vocab_size * k_mul * bsz * seq_len)
        return prelude_f + loop_f + branch_f + coda_f + head_f
    if isinstance(unwrapped, ModernTransformerLM):
        d_m = unwrapped.emb.embedding_dim
        first_blk = unwrapped.blocks[0]
        assert isinstance(first_blk, ModernTransformerBlock)
        d_ff = int(first_blk.ff_gate.out_features)
        n_layers = len(unwrapped.blocks)
        head_f = float(6 * d_m * unwrapped.vocab_size * bsz * seq_len)
        return float(n_layers) * _block_step_flops(d_m, d_ff, bsz, seq_len) + head_f
    raise TypeError(f"Type de modèle non géré pour estimation FLOPs : {type(unwrapped).__name__}")


def _forward_model(
    model: nn.Module,
    x: Tensor,
    *,
    targets: Tensor | None = None,
    compute_jsd: bool = False,
    return_log_p_mix: bool = True,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    """Interface uniforme entre `ModernTransformerLM` et `PolyphaseLoopedLM` (avec L2)."""
    unwrapped = _unwrap_model(model)
    if isinstance(unwrapped, PolyphaseLoopedLM):
        out = model(
            x,
            targets=targets,
            compute_jsd=compute_jsd,
            return_log_p_mix=return_log_p_mix,
        )
        return out.log_p_mix, out.loss, out.epistemic_jsd
    assert isinstance(unwrapped, ModernTransformerLM)
    logits: Tensor = model(x)
    log_p = F.log_softmax(logits.float(), dim=-1)
    loss = (
        F.nll_loss(
            log_p.reshape(-1, unwrapped.vocab_size),
            targets.reshape(-1),
            reduction="mean",
        )
        if targets is not None
        else None
    )
    return (log_p if return_log_p_mix else None), loss, None


def _build_windows(n_tot: int, seq_len: int) -> list[tuple[int, int, int]]:
    """Construit des fenêtres glissantes à recouvrement 50 % couvrant exactement `n_tot - 1` cibles."""
    stride = max(1, seq_len // 2)
    windows: list[tuple[int, int, int]] = []
    if n_tot <= seq_len + 1:
        windows.append((0, n_tot - 1, 0))
        return windows
    starts = list(range(0, n_tot - seq_len, stride))
    for s in starts:
        windows.append((s, seq_len, 0 if s == 0 else seq_len - stride))
    covered = starts[-1] + seq_len
    if covered < n_tot - 1:
        rem = (n_tot - 1) - covered
        tail_start = (n_tot - 1) - seq_len
        windows.append((tail_start, seq_len, seq_len - rem))
    return windows


@torch.no_grad()
def eval_sliding_utf8_metrics(
    model: nn.Module,
    ids_cpu: Tensor,
    *,
    seq_len: int,
    device: torch.device,
    eval_bsz: int,
    bpe: ExactByteBPE | None = None,
    collect_calibration: bool = False,
) -> dict[str, object]:
    """Évalue bpc UTF-8 exact (Byte ou BPE) sur toutes les cibles + calibration P6 (ECE, JSD AUROC)."""
    model.eval()
    unwrapped = _unwrap_model(model)
    is_polyphase = isinstance(unwrapped, PolyphaseLoopedLM) and unwrapped.cfg.use_polyphase
    n_tot = int(ids_cpu.numel())
    if n_tot < 2:
        raise ValueError(f"Séquence d'évaluation trop courte ({n_tot} jetons)")
    windows = _build_windows(n_tot, seq_len)

    total_nll = 0.0
    total_tokens = 0
    total_utf8_bytes = 0
    tok_byte_lens: list[int] | None = _bpe_raw_token_byte_lens(bpe) if bpe is not None else None
    confs_list: list[np.ndarray] = []
    correct_list: list[np.ndarray] = []
    ent_list: list[np.ndarray] = []
    jsd_list: list[np.ndarray] = []

    amp_on = device.type == "cuda"
    idx = 0
    while idx < len(windows):
        cur_len = windows[idx][1]
        batch_w: list[tuple[int, int, int]] = []
        while idx < len(windows) and len(batch_w) < eval_bsz and windows[idx][1] == cur_len:
            batch_w.append(windows[idx])
            idx += 1

        x_b = torch.stack([ids_cpu[s : s + w_len] for s, w_len, _ in batch_w]).to(device)
        y_b = torch.stack([ids_cpu[s + 1 : s + w_len + 1] for s, w_len, _ in batch_w]).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            log_p, _, jsd = _forward_model(
                model,
                x_b,
                targets=None,
                compute_jsd=collect_calibration,
                return_log_p_mix=True,
            )
        assert log_p is not None

        for row_i, (_, _, s0) in enumerate(batch_w):
            lp_row = log_p[row_i, s0:]
            y_row = y_b[row_i, s0:]
            nll = F.nll_loss(lp_row, y_row, reduction="sum")
            total_nll += float(nll.item())
            n_scored = int(y_row.numel())
            total_tokens += n_scored
            if tok_byte_lens is not None:
                scored_ids = y_row.cpu().tolist()
                total_utf8_bytes += sum(tok_byte_lens[tid] for tid in scored_ids)
            else:
                total_utf8_bytes += n_scored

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

    assert total_tokens == n_tot - 1, f"Couverture incomplète: {total_tokens} vs {n_tot - 1}"
    if tok_byte_lens is not None:
        expected_bytes = sum(tok_byte_lens[tid] for tid in ids_cpu[1:].tolist())
        assert total_utf8_bytes == expected_bytes, (
            f"Écart octets bruts BPE: {total_utf8_bytes} vs {expected_bytes}"
        )
    val_bpc = total_nll / (max(1, total_utf8_bytes) * math.log(2.0))
    res: dict[str, object] = {
        "val_bpc": round(val_bpc, 4),
        "total_tokens_scored": total_tokens,
        "total_utf8_bytes_scored": total_utf8_bytes,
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
def generate_prose_samples_any(
    model: nn.Module,
    val_text: str,
    *,
    device: torch.device,
    bpe: ExactByteBPE | None = None,
    gen_bytes: int = 96,
) -> dict[str, object]:
    """Génère de vraies continuations FR brutes (Byte ou BPE) et extrait 1 BON + 1 MAUVAIS exemple."""
    model.eval()
    unwrapped = _unwrap_model(model)
    assert isinstance(unwrapped, (PolyphaseLoopedLM, ModernTransformerLM))
    vocab_sz = unwrapped.vocab_size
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
        p_cut = _slice_utf8_boundary(raw, 48)
        t_end = _slice_utf8_boundary(raw, p_cut + gen_bytes)
        if p_cut == 0 or t_end <= p_cut:
            continue
        prompt_b = raw[:p_cut]
        target_b = raw[p_cut:t_end]
        prompt_str = prompt_b.decode("utf-8")
        expected_str = target_b.decode("utf-8")

        if bpe is not None:
            p_ids = bpe.encode_text(prompt_str)
            t_ids = bpe.encode_text(expected_str)
            if not p_ids or not t_ids:
                continue
            full_ids = p_ids + t_ids
            full_t = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                log_p, _, jsd = _forward_model(
                    model, full_t[:, :-1], compute_jsd=True, return_log_p_mix=True
                )
            assert log_p is not None
            p_len = len(p_ids)
            nll_sum = F.nll_loss(
                log_p[:, p_len - 1 :, :].reshape(-1, vocab_sz),
                full_t[:, p_len:].reshape(-1),
                reduction="sum",
            )
            scored_utf8 = max(1, len(bpe.decode_ids(t_ids).encode("utf-8")))
            bpc = float(nll_sum.item()) / (float(scored_utf8) * math.log(2.0))

            gen_ids: list[int] = list(p_ids)
            rng_gen = torch.Generator(device=device)
            rng_gen.manual_seed(123)
            max_new = max(12, len(t_ids))
            for _ in range(max_new):
                ctx = torch.tensor(gen_ids[-256:], dtype=torch.long, device=device).unsqueeze(0)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=amp_on
                ):
                    g_lp, _, _ = _forward_model(
                        model, ctx, compute_jsd=False, return_log_p_mix=True
                    )
                assert g_lp is not None
                probs = (g_lp[:, -1, :].float() / 0.8).softmax(dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                keep = torch.ones_like(sorted_p, dtype=torch.bool)
                keep[:, 1:] = torch.cumsum(sorted_p, dim=-1)[:, :-1] < 0.9
                filtered = sorted_p * keep
                filtered = filtered / filtered.sum(dim=-1, keepdim=True)
                pick = torch.multinomial(filtered, num_samples=1, generator=rng_gen)
                gen_ids.append(int(sorted_idx.gather(-1, pick).item()))
                if len(bpe.decode_ids(gen_ids[len(p_ids) :]).encode("utf-8")) >= len(target_b):
                    break
            gen_raw = bpe.decode_ids(gen_ids[len(p_ids) :])
            jsd_val = (
                round(float(jsd[:, p_len - 1 :].mean().item()), 6) if jsd is not None else None
            )
        else:
            full_t = torch.tensor(
                list(prompt_b + target_b), dtype=torch.long, device=device
            ).unsqueeze(0)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                log_p, _, jsd = _forward_model(
                    model, full_t[:, :-1], compute_jsd=True, return_log_p_mix=True
                )
            assert log_p is not None
            p_len = len(prompt_b)
            nll = F.nll_loss(
                log_p[:, p_len - 1 :, :].reshape(-1, BYTE_VOCAB),
                full_t[:, p_len:].reshape(-1),
                reduction="mean",
            )
            bpc = float(nll.item()) / math.log(2.0)

            ctx = torch.tensor(list(prompt_b), dtype=torch.long, device=device).unsqueeze(0)
            gen_out = bytearray()
            rng_gen = torch.Generator(device=device)
            rng_gen.manual_seed(123)
            for _ in range(len(target_b)):
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=amp_on
                ):
                    g_lp, _, _ = _forward_model(
                        model, ctx[:, -256:], compute_jsd=False, return_log_p_mix=True
                    )
                assert g_lp is not None
                probs = (g_lp[:, -1, :].float() / 0.8).softmax(dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                keep = torch.ones_like(sorted_p, dtype=torch.bool)
                keep[:, 1:] = torch.cumsum(sorted_p, dim=-1)[:, :-1] < 0.9
                filtered = sorted_p * keep
                filtered = filtered / filtered.sum(dim=-1, keepdim=True)
                pick = torch.multinomial(filtered, num_samples=1, generator=rng_gen)
                tok = sorted_idx.gather(-1, pick)
                gen_out.append(int(tok.item()))
                ctx = torch.cat((ctx, tok), dim=1)
            gen_raw = bytes(gen_out).decode("utf-8", errors="replace")
            jsd_val = (
                round(float(jsd[:, p_len - 1 :].mean().item()), 6) if jsd is not None else None
            )

        item: dict[str, object] = {
            "prompt": prompt_str,
            "expected": expected_str,
            "generated_raw": gen_raw,
            "bpc": round(bpc, 4),
        }
        if jsd_val is not None:
            item["mean_epistemic_jsd"] = jsd_val
        scored.append(item)

    scored.sort(key=lambda d: _as_float(d["bpc"]))
    return {
        "good_example": scored[0] if scored else {},
        "bad_example": scored[-1] if scored else {},
        "all_checked": len(scored),
    }


def verify_l2_head_gate(
    device: torch.device,
    *,
    small: bool,
    chunk_tok: int = 512,
) -> dict[str, object]:
    """Vérifie exactitude (`|Δloss|, |Δjsd| < 1e-5`) et pic VRAM (`< 0.8 Go`) de la tête L2."""
    if small or device.type != "cuda":
        # Vérification exactitude chunkée vs non chunkée sur CPU (petite taille).
        torch.manual_seed(17)
        cfg_ref = PolyphaseConfig(
            vocab_size=512,
            d_model=64,
            n_heads=2,
            d_ff=128,
            n_prelude=1,
            n_loop_blocks=1,
            n_coda=1,
            r_rounds=1,
            n_phases=4,
            use_polyphase=True,
            chunk_head_tokens=0,
        )
        cfg_chk = PolyphaseConfig(
            vocab_size=512,
            d_model=64,
            n_heads=2,
            d_ff=128,
            n_prelude=1,
            n_loop_blocks=1,
            n_coda=1,
            r_rounds=1,
            n_phases=4,
            use_polyphase=True,
            chunk_head_tokens=7,
        )
        m_ref = PolyphaseLoopedLM(cfg_ref).to(device)
        m_chk = PolyphaseLoopedLM(cfg_chk).to(device)
        m_chk.load_state_dict(m_ref.state_dict())
        x = torch.randint(0, 512, (2, 16), device=device)
        y = torch.randint(0, 512, (2, 16), device=device)

        m_ref.train()
        m_chk.train()
        m_ref.zero_grad(set_to_none=True)
        m_chk.zero_grad(set_to_none=True)
        out_r = m_ref(x, targets=y, phi_0=0.37, compute_jsd=True, return_log_p_mix=True)
        out_c = m_chk(x, targets=y, phi_0=0.37, compute_jsd=True, return_log_p_mix=False)
        assert out_r.loss is not None and out_c.loss is not None
        assert out_r.epistemic_jsd is not None and out_c.epistemic_jsd is not None
        loss_diff = float((out_r.loss - out_c.loss).abs().item())
        jsd_diff = float((out_r.epistemic_jsd - out_c.epistemic_jsd).abs().max().item())
        out_r.loss.backward()
        out_c.loss.backward()
        grad_diffs = [
            float((pr.grad - pc.grad).abs().max().item())
            for pr, pc in zip(m_ref.parameters(), m_chk.parameters(), strict=True)
            if pr.grad is not None and pc.grad is not None
        ]
        max_grad_diff = max(grad_diffs) if grad_diffs else 0.0
        passed = loss_diff < 1e-5 and jsd_diff < 1e-5 and max_grad_diff < 1e-4
        return {
            "mode": "cpu_parity",
            "loss_diff": loss_diff,
            "jsd_diff": jsd_diff,
            "max_grad_diff": max_grad_diff,
            "return_log_p_mix_is_none": out_c.log_p_mix is None,
            "head_peak_vram_gb": 0.0,
            "pass": passed,
        }

    # Mode GPU réel :
    #   1) parité exacte en FP32 (b_parity=16) : évite le bruit d'arrondi de tuiles cuBLAS BF16 ;
    #   2) diagnostic BF16 séparé (informatif) ;
    #   3) pic VRAM réel BF16 au format cible (B=64, T=270, K=4, V=8192, d=512).
    k_cnt, d_model, vocab_sz, seq_t = 4, 512, 8192, 270
    b_vram = 64
    b_parity = 16

    def _check_parity(dtype: torch.dtype) -> tuple[float, float, float, float]:
        torch.manual_seed(17)
        w_p = nn.Parameter(torch.randn(vocab_sz, d_model, device=device, dtype=dtype) * 0.02)
        h_base = torch.randn(k_cnt, b_parity, seq_t, d_model, device=device, dtype=dtype)
        y_p = torch.randint(0, vocab_sz, (b_parity, seq_t), device=device)

        h_r = h_base.clone().detach().requires_grad_(True)
        lg_r = F.linear(h_r, w_p)
        lp_r = F.log_softmax(lg_r.float(), dim=-1)
        lp_mix_r = torch.logsumexp(lp_r, dim=0) - math.log(float(k_cnt))
        p_mix_r = lp_mix_r.exp()
        h_mix_r = -(p_mix_r * torch.where(p_mix_r > 0.0, lp_mix_r, torch.zeros_like(lp_mix_r))).sum(
            dim=-1
        )
        p_b_r = lp_r.exp()
        h_b_r = (
            -(p_b_r * torch.where(p_b_r > 0.0, lp_r, torch.zeros_like(lp_r)))
            .sum(dim=-1)
            .mean(dim=0)
        )
        jsd_r = (h_mix_r - h_b_r).clamp_min(0.0).detach()
        loss_r = F.nll_loss(lp_mix_r.reshape(-1, vocab_sz), y_p.reshape(-1), reduction="mean")
        loss_r_val = float(loss_r.item())
        gh_r_raw, gw_r_raw = torch.autograd.grad(loss_r, (h_r, w_p))
        gh_r = gh_r_raw.detach().clone()
        gw_r = gw_r_raw.detach().clone()
        del lg_r, lp_r, lp_mix_r, p_mix_r, h_mix_r, p_b_r, h_b_r, loss_r, h_r, gh_r_raw, gw_r_raw
        torch.cuda.empty_cache()

        h_c = h_base.clone().detach().requires_grad_(True)
        loss_c, jsd_c = _chunked_polyphase_loss_and_jsd(
            h_c,
            w_p,
            y_p,
            chunk_tokens=chunk_tok,
            compute_jsd=True,
            use_checkpoint=True,
        )
        assert jsd_c is not None
        loss_c_val = float(loss_c.item())
        j_diff = float((jsd_r - jsd_c.detach()).abs().max().item())
        gh_c_raw, gw_c_raw = torch.autograd.grad(loss_c, (h_c, w_p))
        gh_diff = float((gh_r - gh_c_raw).abs().max().item())
        gw_diff = float((gw_r - gw_c_raw).abs().max().item())
        l_diff = abs(loss_r_val - loss_c_val)
        del h_c, loss_c, jsd_c, gh_r, gw_r, gh_c_raw, gw_c_raw, jsd_r, h_base, y_p, w_p
        torch.cuda.empty_cache()
        return l_diff, j_diff, gh_diff, gw_diff

    loss_diff, jsd_diff, grad_h_diff, grad_w_diff = _check_parity(torch.float32)
    loss_diff_bf16, jsd_diff_bf16, grad_h_diff_bf16, grad_w_diff_bf16 = _check_parity(
        torch.bfloat16
    )

    # 2b) Smoke check torch.compile sur _chunked_polyphase_loss_and_jsd (BF16, b_parity=16).
    torch._dynamo.reset()
    torch.manual_seed(17)
    w_cmp = nn.Parameter(torch.randn(vocab_sz, d_model, device=device, dtype=torch.bfloat16) * 0.02)
    h_cmp = torch.randn(
        k_cnt, b_parity, seq_t, d_model, device=device, dtype=torch.bfloat16
    ).requires_grad_(True)
    y_cmp = torch.randint(0, vocab_sz, (b_parity, seq_t), device=device)
    loss_eager_cmp, _ = _chunked_polyphase_loss_and_jsd(
        h_cmp,
        w_cmp,
        y_cmp,
        chunk_tokens=chunk_tok,
        compute_jsd=False,
        use_checkpoint=True,
    )
    loss_eager_cmp_val = float(loss_eager_cmp.item())
    compiled_head = torch.compile(_chunked_polyphase_loss_and_jsd)
    h_cmp2 = h_cmp.detach().clone().requires_grad_(True)
    loss_cmp, _ = compiled_head(
        h_cmp2,
        w_cmp,
        y_cmp,
        chunk_tokens=chunk_tok,
        compute_jsd=False,
        use_checkpoint=True,
    )
    compiled_loss_diff_bf16 = abs(loss_eager_cmp_val - float(loss_cmp.item()))
    torch.autograd.backward(loss_cmp)
    del w_cmp, h_cmp, h_cmp2, y_cmp, loss_eager_cmp, loss_cmp, compiled_head
    torch._dynamo.reset()
    torch.cuda.empty_cache()

    # 3) Pic VRAM tête chunkée BF16 au vrai format cible (B=64, T=270, K=4, V=8192, d=512).
    torch.manual_seed(17)
    weight_bf16 = nn.Parameter(
        torch.randn(vocab_sz, d_model, device=device, dtype=torch.bfloat16) * 0.02
    )
    h_full = torch.randn(
        k_cnt, b_vram, seq_t, d_model, device=device, dtype=torch.bfloat16
    ).requires_grad_(True)
    y_full = torch.randint(0, vocab_sz, (b_vram, seq_t), device=device)
    grad_tensors_gb = float((h_full.numel() + weight_bf16.numel()) * 2) / 1e9
    torch.cuda.synchronize(device)
    mem_before = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    loss_v, _ = _chunked_polyphase_loss_and_jsd(
        h_full,
        weight_bf16,
        y_full,
        chunk_tokens=chunk_tok,
        compute_jsd=False,
        use_checkpoint=True,
    )
    torch.autograd.backward(loss_v)
    torch.cuda.synchronize(device)
    mem_peak = torch.cuda.max_memory_allocated(device)
    head_peak_vram_gb = float(mem_peak - mem_before) / 1e9
    head_peak_excl_grads_gb = max(0.0, head_peak_vram_gb - grad_tensors_gb)
    del h_full, y_full, loss_v, weight_bf16
    torch.cuda.empty_cache()

    passed = (
        loss_diff < 1e-5
        and jsd_diff < 1e-5
        and grad_h_diff < 1e-4
        and grad_w_diff < 1e-4
        and loss_diff_bf16 < 5e-4
        and jsd_diff_bf16 < 5e-3
        and compiled_loss_diff_bf16 < 5e-4
        and head_peak_vram_gb < 0.8
    )
    return {
        "mode": "cuda_v8192",
        "b_vram": b_vram,
        "b_parity": b_parity,
        "seq_len": seq_t,
        "k_phases": k_cnt,
        "vocab_size": vocab_sz,
        "chunk_head_tokens": chunk_tok,
        "loss_diff": loss_diff,
        "jsd_diff": jsd_diff,
        "grad_h_diff": grad_h_diff,
        "grad_w_diff": grad_w_diff,
        "loss_diff_bf16": loss_diff_bf16,
        "jsd_diff_bf16": jsd_diff_bf16,
        "grad_h_diff_bf16": grad_h_diff_bf16,
        "grad_w_diff_bf16": grad_w_diff_bf16,
        "compiled_loss_diff_bf16": compiled_loss_diff_bf16,
        "head_peak_vram_gb": round(head_peak_vram_gb, 4),
        "head_grad_tensors_gb": round(grad_tensors_gb, 4),
        "head_peak_excl_grads_gb": round(head_peak_excl_grads_gb, 4),
        "pass": passed,
    }


def _train_single_arm(
    *,
    arm_name: str,
    model: nn.Module,
    train_ids: Tensor,
    val_ids: Tensor,
    val_text: str,
    device: torch.device,
    seed: int,
    wall_budget_s: float,
    max_steps: int,
    batch_size: int,
    seq_len: int,
    bytes_per_token: float,
    eval_bsz: int,
    eval_fracs: tuple[float, ...],
    use_compile: bool,
    bpe: ExactByteBPE | None = None,
    diabla_noisy_ids: Tensor | None = None,
    diabla_norm_ids: Tensor | None = None,
    grad_accum: int = 1,
    small: bool = False,
) -> dict[str, object]:
    """Entraîne un bras sur temps mural fixe (eval hors chrono) et renvoie toutes les métriques."""
    if grad_accum < 1 or batch_size % grad_accum != 0:
        raise ValueError(f"batch_size={batch_size} non divisible par grad_accum={grad_accum}")
    micro_bsz = batch_size // grad_accum

    if use_compile and device.type == "cuda":
        torch._dynamo.reset()
        torch.cuda.empty_cache()

    model = model.to(device)
    if isinstance(model, PolyphaseLoopedLM):
        model._get_rope(seq_len, device, model.emb.weight.dtype)
    n_params = sum(p.numel() for p in model.parameters())
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    opt = FastMuonAdamW(model, lr_muon=0.02, lr_adam=3e-3, wd_muon=0.01, wd_adam=0.01)
    ema_ro = FastEmaRmsReadout(model, tau_ema=80.0, tau_rms=40.0)
    train_mod: nn.Module = model
    if use_compile and device.type == "cuda":
        train_mod = torch.compile(model)  # type: ignore[assignment]

    max_start = int(train_ids.numel()) - seq_len - 2
    if max_start <= 0:
        raise ValueError(f"train_ids ({train_ids.numel()}) trop court pour seq_len={seq_len}")

    def _next_batch(gen: np.random.Generator, size: int) -> tuple[Tensor, Tensor]:
        starts = gen.integers(0, max_start, size=size)
        idx_mat = starts[:, None] + np.arange(seq_len + 1)[None, :]
        blk = train_ids[torch.from_numpy(idx_mat)].to(device, non_blocking=True)
        return blk[:, :-1], blk[:, 1:]

    amp_on = device.type == "cuda"
    # Warmup complet (fwd + bwd + opt.step + ema_ro.update) hors chrono puis remise à zéro exacte.
    if use_compile and device.type == "cuda":
        warm_rng = np.random.default_rng(seed * 1009 + 1)
        for _ in range(2):
            opt.zero_grad()
            for _ in range(grad_accum):
                xb, yb = _next_batch(warm_rng, micro_bsz)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss_w, _ = _forward_model(
                        train_mod,
                        xb,
                        targets=yb,
                        compute_jsd=False,
                        return_log_p_mix=False,
                    )
                    assert loss_w is not None
                    loss_w = loss_w / float(grad_accum)
                torch.autograd.backward(loss_w)
            clip_grad_norm_fast(model.parameters(), 1.0)
            opt.step()
            ema_ro.update()
        _sync(device)
        with torch.no_grad():
            model.load_state_dict(
                {k: v.to(device=device) for k, v in init_state.items()},
                strict=True,
            )
            for bucket in opt.buckets:
                bucket.bufs.zero_()
            opt.adam.state.clear()
            opt.set_lr_scale(1.0)
            ema_ro.ema_params.clear()
            ema_ro.rms_sq.clear()
            ema_ro._rms_sq_2d.clear()
            ema_ro.initialized = False
        opt.zero_grad()
        _seed_all(seed)
        _sync(device)
    del init_state

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rng = np.random.default_rng(seed * 1009 + 7)
    eval_targets_s = [wall_budget_s * frac for frac in eval_fracs if 0.0 < frac < 1.0]
    next_eval_idx = 0
    wall_checkpoints: list[dict[str, float]] = []

    _sync(device)
    t_start = time.perf_counter()
    step = 0
    elapsed = 0.0
    train_mod.train()

    while step < max_steps:
        opt.zero_grad()
        for _ in range(grad_accum):
            xb, yb = _next_batch(rng, micro_bsz)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                _, loss, _ = _forward_model(
                    train_mod,
                    xb,
                    targets=yb,
                    compute_jsd=False,
                    return_log_p_mix=False,
                )
                assert loss is not None
                loss = loss / float(grad_accum)
            torch.autograd.backward(loss)
        clip_grad_norm_fast(model.parameters(), 1.0)
        opt.set_lr_scale(_wall_cosine_lr(time.perf_counter() - t_start, wall_budget_s))
        opt.step()
        ema_ro.update()
        step += 1

        if step % 5 == 0 or step == max_steps or small:
            _sync(device)
            elapsed = time.perf_counter() - t_start
            if next_eval_idx < len(eval_targets_s) and elapsed >= eval_targets_s[next_eval_idx]:
                t_pause0 = time.perf_counter()
                ev_raw = eval_sliding_utf8_metrics(
                    model,
                    val_ids,
                    seq_len=seq_len,
                    device=device,
                    eval_bsz=eval_bsz,
                    bpe=bpe,
                    collect_calibration=False,
                )
                stash_ck = ema_ro.apply_and_stash()
                ev_ema = eval_sliding_utf8_metrics(
                    model,
                    val_ids,
                    seq_len=seq_len,
                    device=device,
                    eval_bsz=eval_bsz,
                    bpe=bpe,
                    collect_calibration=False,
                )
                ema_ro.restore(stash_ck)
                train_mod.train()
                while (
                    next_eval_idx < len(eval_targets_s) and elapsed >= eval_targets_s[next_eval_idx]
                ):
                    wall_checkpoints.append(
                        {
                            "target_wall_s": round(eval_targets_s[next_eval_idx], 1),
                            "wall_s": round(elapsed, 2),
                            "step": float(step),
                            "val_bpc_raw": _as_float(ev_raw["val_bpc"]),
                            "val_bpc_ema_rms": _as_float(ev_ema["val_bpc"]),
                        }
                    )
                    next_eval_idx += 1
                _sync(device)
                t_start += time.perf_counter() - t_pause0
                elapsed = time.perf_counter() - t_start
            if elapsed >= wall_budget_s:
                break

    _sync(device)
    wall_s = time.perf_counter() - t_start
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device)) / 1e9 if device.type == "cuda" else 0.0
    )
    tokens_seen = step * batch_size * seq_len
    bytes_seen = float(tokens_seen) * bytes_per_token
    kb_s = (bytes_seen / 1024.0) / max(wall_s, 1e-6)
    ms_step = (wall_s * 1000.0) / max(1, step)
    step_flops = estimate_step_flops(model, batch_size, seq_len)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    peak_flops = _gpu_peak_bf16_flops(gpu_name)
    mfu_pct = (
        ((step_flops / max(ms_step / 1000.0, 1e-9)) / peak_flops * 100.0)
        if peak_flops > 0.0
        else 0.0
    )

    # Évaluation finale propre (`raw` + `ema_rms` + calibration P6).
    ev_final_raw = eval_sliding_utf8_metrics(
        model,
        val_ids,
        seq_len=seq_len,
        device=device,
        eval_bsz=eval_bsz,
        bpe=bpe,
        collect_calibration=False,
    )
    stash = ema_ro.apply_and_stash()
    ev_final_ema = eval_sliding_utf8_metrics(
        model,
        val_ids,
        seq_len=seq_len,
        device=device,
        eval_bsz=eval_bsz,
        bpe=bpe,
        collect_calibration=True,
    )
    wall_checkpoints.append(
        {
            "target_wall_s": round(wall_budget_s, 1),
            "wall_s": round(wall_s, 2),
            "step": float(step),
            "val_bpc_raw": _as_float(ev_final_raw["val_bpc"]),
            "val_bpc_ema_rms": _as_float(ev_final_ema["val_bpc"]),
        }
    )

    diabla_res: dict[str, object] = {}
    if diabla_noisy_ids is not None and diabla_norm_ids is not None:
        ev_d_noisy = eval_sliding_utf8_metrics(
            model,
            diabla_noisy_ids,
            seq_len=seq_len,
            device=device,
            eval_bsz=eval_bsz,
            bpe=bpe,
            collect_calibration=False,
        )
        ev_d_norm = eval_sliding_utf8_metrics(
            model,
            diabla_norm_ids,
            seq_len=seq_len,
            device=device,
            eval_bsz=eval_bsz,
            bpe=bpe,
            collect_calibration=False,
        )
        noisy_bpc = _as_float(ev_d_noisy["val_bpc"])
        norm_bpc = _as_float(ev_d_norm["val_bpc"])
        diabla_res = {
            "noisy_bpc_ema_rms": noisy_bpc,
            "norm_bpc_ema_rms": norm_bpc,
            "noise_delta_bpc": round(noisy_bpc - norm_bpc, 4),
            "noisy_utf8_bytes": ev_d_noisy["total_utf8_bytes_scored"],
            "norm_utf8_bytes": ev_d_norm["total_utf8_bytes_scored"],
        }

    samples = generate_prose_samples_any(
        model,
        val_text,
        device=device,
        bpe=bpe,
        gen_bytes=32 if small else 96,
    )

    ema_ro.restore(stash)
    del train_mod, opt, ema_ro, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rec: dict[str, object] = {
        "arm": arm_name,
        "seed": seed,
        "n_params": n_params,
        "batch_size": batch_size,
        "micro_batch_size": micro_bsz,
        "grad_accum": grad_accum,
        "seq_len": seq_len,
        "bytes_per_token": round(bytes_per_token, 4),
        "steps": step,
        "wall_s": round(wall_s, 2),
        "ms_per_step": round(ms_step, 2),
        "kb_per_s": round(kb_s, 1),
        "bytes_seen_mb": round(bytes_seen / 1e6, 2),
        "mfu_pct": round(mfu_pct, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "val_bpc_raw": ev_final_raw["val_bpc"],
        "val_bpc_ema_rms": ev_final_ema["val_bpc"],
        "val_utf8_bytes_scored": ev_final_ema["total_utf8_bytes_scored"],
        "ece": ev_final_ema.get("ece"),
        "error_rate": ev_final_ema.get("error_rate"),
        "entropy_auroc_error": ev_final_ema.get("entropy_auroc_error"),
        "jsd_auroc_error": ev_final_ema.get("jsd_auroc_error"),
        "jsd_mean_correct": ev_final_ema.get("jsd_mean_correct"),
        "jsd_mean_error": ev_final_ema.get("jsd_mean_error"),
        "wall_checkpoints": wall_checkpoints,
        "diabla_p2": diabla_res,
        "samples": samples,
    }
    if arm_name in EAGER_MUON_BASELINE_MS:
        rec["speedup_vs_eager_muon"] = round(
            EAGER_MUON_BASELINE_MS[arm_name] / max(ms_step, 1e-6), 2
        )

    jsd_s = f" jsd={rec['jsd_auroc_error']}" if rec["jsd_auroc_error"] is not None else ""
    p2_s = f" P2={diabla_res['noisy_bpc_ema_rms']}" if diabla_res else ""
    print(
        f"  [{arm_name:22s}] params={n_params:,} steps={step:4d} "
        f"{ms_step:5.2f}ms/st {kb_s:7.1f}Ko/s MFU={mfu_pct:4.1f}% VRAM={peak_vram_gb:4.2f}G "
        f"raw={ev_final_raw['val_bpc']} ema={ev_final_ema['val_bpc']}{jsd_s}{p2_s}",
        flush=True,
    )
    return rec


def _compute_time_to_target_bpc(
    arms: dict[str, dict[str, object]],
    targets: tuple[float, ...] = (2.0, 1.8, 1.6, 1.5, 1.4, 1.3),
) -> dict[str, dict[str, float | None]]:
    """Calcule le premier temps mural (eval exclue) auquel chaque bras atteint chaque `val_bpc_ema_rms`."""
    table: dict[str, dict[str, float | None]] = {}
    for target in targets:
        row: dict[str, float | None] = {}
        for arm_name, rec in arms.items():
            cks = rec.get("wall_checkpoints")
            hit: float | None = None
            if isinstance(cks, list):
                for ck in cks:
                    if isinstance(ck, dict) and _as_float(ck["val_bpc_ema_rms"]) <= target:
                        hit = _as_float(ck["wall_s"])
                        break
            row[arm_name] = hit
        table[f"bpc<={target:.1f}"] = row
    return table


def run_bench_n0() -> dict[str, object]:
    """Vérifie toutes les portes N0 CPU : Polyphase, parité L1, parité L2, iso-params, BPE & DiaBLa."""
    t0 = time.perf_counter()
    n0_poly = run_polyphase_n0()

    # Parité L1 : FastMuonAdamW vs MuonAdamW et FastEmaRmsReadout vs EmaRmsReadout.
    torch.manual_seed(11)
    m_ref = build_part_a_model("Polyphase_fast", small=True)
    m_fast = build_part_a_model("Polyphase_fast", small=True)
    m_fast.load_state_dict(m_ref.state_dict())
    opt_ref = MuonAdamW(m_ref, lr_muon=0.02, lr_adam=3e-3, wd_muon=0.01, wd_adam=0.01)
    opt_fast = FastMuonAdamW(m_fast, lr_muon=0.02, lr_adam=3e-3, wd_muon=0.01, wd_adam=0.01)
    ema_ref = EmaRmsReadout(m_ref, tau_ema=80.0, tau_rms=40.0)
    ema_fast = FastEmaRmsReadout(m_fast, tau_ema=80.0, tau_rms=40.0)
    x_s = torch.randint(0, BYTE_VOCAB, (2, 16))
    y_s = torch.randint(0, BYTE_VOCAB, (2, 16))
    for _ in range(3):
        opt_ref.zero_grad()
        opt_fast.zero_grad()
        loss_r = m_ref(x_s, targets=y_s, phi_0=0.25).loss
        loss_f = m_fast(x_s, targets=y_s, phi_0=0.25).loss
        assert loss_r is not None and loss_f is not None
        loss_r.backward()
        loss_f.backward()
        opt_ref.step()
        opt_fast.step()
        ema_ref.update()
        ema_fast.update()
    muon_max_diff = max(
        float((pr - pf).abs().max().item())
        for pr, pf in zip(m_ref.parameters(), m_fast.parameters(), strict=True)
    )
    sr = ema_ref.apply_and_stash()
    sf = ema_fast.apply_and_stash()
    ema_max_diff = max(
        float((pr - pf).abs().max().item())
        for pr, pf in zip(m_ref.parameters(), m_fast.parameters(), strict=True)
    )
    ema_ref.restore(sr)
    ema_fast.restore(sf)

    # Parité L2 CPU chunked vs unchunked.
    l2_cpu = verify_l2_head_gate(torch.device("cpu"), small=True)

    # Iso-paramètres Partie A (< 2 %) et Partie B B0_opt vs Poly_coda2 (< 1 %).
    p_a = {
        a: sum(p.numel() for p in build_part_a_model(a, small=False).parameters())
        for a in PART_A_ARMS
    }
    p_a_ref = float(p_a["B0_opt_fast"])
    iso_a_err = max(abs(float(v) - p_a_ref) / p_a_ref for v in p_a.values())

    p_b = {
        a: sum(
            p.numel() for p in build_part_b_model(a, bpe_vocab_size=8192, small=False).parameters()
        )
        for a in PART_B_ARMS
    }
    iso_b_err = abs(float(p_b["BPE_V8192_B0_opt"]) - float(p_b["BPE_V8192_Poly_coda2"])) / float(
        p_b["BPE_V8192_Poly_coda2"]
    )

    # Bijection ExactByteBPE sur échantillon FR réel + présence DiaBLa P2.
    sample_raw, sample_txt = _load_clean_utf8(FR_VAL_PATH, 4096)
    bpe_test = ExactByteBPE(sample_raw, vocab_size=320)
    bpe_ids = bpe_test.encode_text(sample_txt)
    bpe_decoded = bpe_test.decode_ids(bpe_ids)
    bijection_exact = bpe_decoded == sample_txt
    bijection_diff = abs(len(bpe_decoded.encode("utf-8")) - len(sample_raw))
    raw_lens_n0 = _bpe_raw_token_byte_lens(bpe_test)
    raw_lens_diff_n0 = abs(sum(raw_lens_n0[tid] for tid in bpe_ids) - len(sample_raw))
    diabla_pairs = load_diabla_noisy_pairs(max_pairs=None)

    # AUROC exact + ECE sanity.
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
        bool(n0_poly["all_n0_pass"])
        and muon_max_diff < 1e-4
        and ema_max_diff < 1e-5
        and bool(l2_cpu["pass"])
        and iso_a_err < 0.02
        and iso_b_err < 0.01
        and bijection_exact
        and bijection_diff == 0
        and raw_lens_diff_n0 == 0
        and len(diabla_pairs) >= 100
        and auroc_err < 1e-12
        and 0.0 <= ece_val <= 1.0
    )
    return {
        "polyphase_n0": n0_poly,
        "l1_muon_max_diff": muon_max_diff,
        "l1_ema_max_diff": ema_max_diff,
        "l2_cpu_parity": l2_cpu,
        "part_a_iso_params": p_a,
        "part_a_iso_max_rel_diff": round(iso_a_err, 6),
        "part_b_params_v8192": p_b,
        "part_b_b0_vs_coda2_rel_diff": round(iso_b_err, 6),
        "bpe_bijection_diff_n0": bijection_diff,
        "diabla_pairs_available": len(diabla_pairs),
        "auroc_parity_err": auroc_err,
        "ece_sanity": round(ece_val, 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "all_n0_pass": all_pass,
    }


def main() -> None:
    """Point d'entrée CLI pour Run 1 (N0, dry-run CPU ou exécution complète Colab GPU)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n0-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-mb", type=int, default=64)
    parser.add_argument("--part-a-train-mb", type=int, default=10)
    parser.add_argument("--val-kb", type=int, default=256)
    parser.add_argument("--part-a-wall-s", type=float, default=30.0)
    parser.add_argument("--part-b-wall-s", type=float, default=60.0)
    parser.add_argument("--batch-kb", type=int, default=32)
    parser.add_argument("--chunk-head-tokens", type=int, default=512)
    parser.add_argument("--bpe-vocab", type=int, default=8192)
    parser.add_argument("--compile", type=int, default=1)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    if not args.n0_only and not args.dry_run:
        import importlib.util

        if importlib.util.find_spec("tokenizers") is None:
            raise RuntimeError(
                "HuggingFace `tokenizers` requis hors --dry-run (zéro fallback V=320)."
            )

    n0 = run_bench_n0()
    print(
        f"[RUN1 N0] all_pass={n0['all_n0_pass']} muon_diff={n0['l1_muon_max_diff']:.2e} "
        f"ema_diff={n0['l1_ema_max_diff']:.2e} iso_b={n0['part_b_b0_vs_coda2_rel_diff']:.5f} "
        f"diabla={n0['diabla_pairs_available']} paires",
        flush=True,
    )
    if args.n0_only:
        if not n0["all_n0_pass"]:
            sys.exit(1)
        return
    if not n0["all_n0_pass"]:
        raise RuntimeError("Échec d'une porte N0 bloquante — arrêt avant exécution.")

    if args.dry_run:
        device = torch.device("cpu")
        small = True
        use_compile = False
        part_a_wall_s = 1.0
        part_b_wall_s = 1.0
        max_steps = 4
        part_a_train_mb = 1
        train_mb = 1
        val_kb = 4
        batch_a, seq_a = 2, 128
        batch_b, seq_byte_b = 2, 128
        eval_bsz_a, eval_bsz_b = 2, 2
        diabla_pairs = load_diabla_noisy_pairs(max_pairs=40)
    else:
        device = torch.device(args.device)
        small = False
        use_compile = bool(args.compile)
        part_a_wall_s = args.part_a_wall_s
        part_b_wall_s = args.part_b_wall_s
        max_steps = 100000
        part_a_train_mb = args.part_a_train_mb
        train_mb = args.train_mb
        val_kb = args.val_kb
        batch_a, seq_a = 16, 1024
        seq_byte_b = 1024
        batch_b = max(1, (args.batch_kb * 1024) // seq_byte_b)
        eval_bsz_a, eval_bsz_b = 16, 8
        diabla_pairs = load_diabla_noisy_pairs(max_pairs=None)

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(device)
        gpu_vram_gb = round(float(torch.cuda.get_device_properties(device).total_memory) / 1e9, 2)
    else:
        gpu_name = "CPU"
        gpu_vram_gb = 0.0

    t_all = time.perf_counter()
    print(
        f"\n[RUN1 START] device={device} ({gpu_name}, {gpu_vram_gb} GB) seed={args.seed} "
        f"part_a={part_a_wall_s}s/arm part_b={part_b_wall_s}s/arm batch_kb={args.batch_kb}",
        flush=True,
    )

    # 1) Porte L2 GPU (VRAM & exactitude).
    l2_gate = verify_l2_head_gate(device, small=small, chunk_tok=args.chunk_head_tokens)
    print(f"[PART A — L2 GATE] {json.dumps(l2_gate)}", flush=True)
    if not small and not bool(l2_gate["pass"]):
        raise RuntimeError(f"Porte L2 GPU échouée : {l2_gate}")

    # 2) Partie A : Duel loyal d=192 (V=256, 10 Mo FR -> 256 Ko val).
    print(
        f"\n[PART A — d=192 LOYAL DUEL] B={batch_a} T={seq_a} {part_a_wall_s:.0f}s/bras", flush=True
    )
    tr_a_ids = _load_bytes(FR_TRAIN_PATH, part_a_train_mb * 1_000_000)
    va_raw, va_text = _load_clean_utf8(FR_VAL_PATH, val_kb * 1024)
    va_byte_ids = torch.tensor(list(va_raw), dtype=torch.long)

    part_a_results: dict[str, dict[str, object]] = {}
    for arm_name in PART_A_ARMS:
        _seed_all(args.seed)
        model_a = build_part_a_model(arm_name, small=small)
        part_a_results[arm_name] = _train_single_arm(
            arm_name=arm_name,
            model=model_a,
            train_ids=tr_a_ids,
            val_ids=va_byte_ids,
            val_text=va_text,
            device=device,
            seed=args.seed,
            wall_budget_s=part_a_wall_s,
            max_steps=max_steps,
            batch_size=batch_a,
            seq_len=seq_a,
            bytes_per_token=1.0,
            eval_bsz=eval_bsz_a,
            eval_fracs=(0.5,),
            use_compile=use_compile,
            bpe=None,
            small=small,
        )

    # 3) Partie B : Mini-Matrice d=512 (64 Mo FR -> 256 Ko propre + DiaBLa P2 bruité).
    tr_b_raw, tr_b_text = _load_clean_utf8(FR_TRAIN_PATH, train_mb * 1_000_000)
    diabla_noisy_text = "\n".join(o for o, _ in diabla_pairs)
    diabla_norm_text = "\n".join(n for _, n in diabla_pairs)
    diabla_noisy_raw = diabla_noisy_text.encode("utf-8")
    diabla_norm_raw = diabla_norm_text.encode("utf-8")

    t_bpe0 = time.perf_counter()
    bpe = ExactByteBPE(tr_b_raw, vocab_size=args.bpe_vocab)
    if not args.dry_run and bpe._hf_tok is None:
        raise RuntimeError("HuggingFace `tokenizers` requis hors --dry-run (zéro fallback V=320).")
    tr_bpe_ids_list = bpe.encode_text(tr_b_text)
    va_bpe_ids_list = bpe.encode_text(va_text)
    d_noisy_bpe_list = bpe.encode_text(diabla_noisy_text)
    d_norm_bpe_list = bpe.encode_text(diabla_norm_text)

    va_dec = bpe.decode_ids(va_bpe_ids_list)
    dn_dec = bpe.decode_ids(d_noisy_bpe_list)
    dm_dec = bpe.decode_ids(d_norm_bpe_list)
    va_bij_diff = abs(len(va_dec.encode("utf-8")) - len(va_raw))
    dn_bij_diff = abs(len(dn_dec.encode("utf-8")) - len(diabla_noisy_raw))
    dm_bij_diff = abs(len(dm_dec.encode("utf-8")) - len(diabla_norm_raw))
    raw_tok_lens = _bpe_raw_token_byte_lens(bpe)
    va_raw_len_diff = abs(sum(raw_tok_lens[tid] for tid in va_bpe_ids_list) - len(va_raw))
    dn_raw_len_diff = abs(
        sum(raw_tok_lens[tid] for tid in d_noisy_bpe_list) - len(diabla_noisy_raw)
    )
    dm_raw_len_diff = abs(sum(raw_tok_lens[tid] for tid in d_norm_bpe_list) - len(diabla_norm_raw))
    if (
        va_dec != va_text
        or dn_dec != diabla_noisy_text
        or dm_dec != diabla_norm_text
        or va_bij_diff != 0
        or dn_bij_diff != 0
        or dm_bij_diff != 0
        or va_raw_len_diff != 0
        or dn_raw_len_diff != 0
        or dm_raw_len_diff != 0
    ):
        raise RuntimeError(
            f"Bijection BPE rompue: exact=({va_dec == va_text}/{dn_dec == diabla_noisy_text}/"
            f"{dm_dec == diabla_norm_text}) byte_diff=({va_bij_diff}/{dn_bij_diff}/{dm_bij_diff}) "
            f"tok_len_diff=({va_raw_len_diff}/{dn_raw_len_diff}/{dm_raw_len_diff})"
        )
    bytes_per_tok = float(len(tr_b_raw)) / float(max(1, len(tr_bpe_ids_list)))
    seq_bpe_b = (
        max(32, seq_byte_b // 2) if small else _round_to_16(float(seq_byte_b) / bytes_per_tok)
    )
    bpe_fit_s = round(time.perf_counter() - t_bpe0, 2)
    print(
        f"\n[PART B — BPE] V={bpe.vocab_size} ratio={bytes_per_tok:.3f} B/tok "
        f"T_byte={seq_byte_b} T_bpe={seq_bpe_b} B={batch_b} "
        f"(bij_diff=0/0/0, fit+enc={bpe_fit_s}s, diabla={len(diabla_pairs)} paires)",
        flush=True,
    )

    tr_b_byte_ids = torch.tensor(list(tr_b_raw), dtype=torch.long)
    tr_b_bpe_ids = torch.tensor(tr_bpe_ids_list, dtype=torch.long)
    va_bpe_ids = torch.tensor(va_bpe_ids_list, dtype=torch.long)
    dn_byte_ids = torch.tensor(list(diabla_noisy_raw), dtype=torch.long)
    dm_byte_ids = torch.tensor(list(diabla_norm_raw), dtype=torch.long)
    dn_bpe_ids = torch.tensor(d_noisy_bpe_list, dtype=torch.long)
    dm_bpe_ids = torch.tensor(d_norm_bpe_list, dtype=torch.long)

    part_b_results: dict[str, dict[str, object]] = {}
    for arm_name in PART_B_ARMS:
        _seed_all(args.seed)
        is_byte = arm_name.startswith("Byte_")
        arm_grad_accum = (
            2 if (is_byte and 0.0 < gpu_vram_gb < 32.0 and batch_b >= 2 and batch_b % 2 == 0) else 1
        )
        model_b = build_part_b_model(
            arm_name,
            bpe_vocab_size=bpe.vocab_size,
            small=small,
            chunk_head_tokens=args.chunk_head_tokens,
        )
        part_b_results[arm_name] = _train_single_arm(
            arm_name=arm_name,
            model=model_b,
            train_ids=tr_b_byte_ids if is_byte else tr_b_bpe_ids,
            val_ids=va_byte_ids if is_byte else va_bpe_ids,
            val_text=va_text,
            device=device,
            seed=args.seed,
            wall_budget_s=part_b_wall_s,
            max_steps=max_steps,
            batch_size=batch_b,
            seq_len=seq_byte_b if is_byte else seq_bpe_b,
            bytes_per_token=1.0 if is_byte else bytes_per_tok,
            eval_bsz=eval_bsz_b,
            eval_fracs=(0.25, 0.50, 0.75),
            use_compile=use_compile,
            bpe=None if is_byte else bpe,
            diabla_noisy_ids=dn_byte_ids if is_byte else dn_bpe_ids,
            diabla_norm_ids=dm_byte_ids if is_byte else dm_bpe_ids,
            grad_accum=arm_grad_accum,
            small=small,
        )

    time_to_bpc = _compute_time_to_target_bpc(part_b_results)
    total_wall_s = round(time.perf_counter() - t_all, 2)

    # Synthèse des écarts rapides (mean_std non requis pour seed unique, gardé en structure claire).
    part_a_ms = {k: _as_float(v["ms_per_step"]) for k, v in part_a_results.items()}
    part_b_bpc = {k: _as_float(v["val_bpc_ema_rms"]) for k, v in part_b_results.items()}
    part_b_p2: dict[str, float] = {}
    for k, v in part_b_results.items():
        dp2 = v.get("diabla_p2")
        if isinstance(dp2, dict) and "noisy_bpc_ema_rms" in dp2:
            part_b_p2[k] = _as_float(dp2["noisy_bpc_ema_rms"])

    report: dict[str, object] = {
        "meta": {
            "device": str(device),
            "gpu_name": gpu_name,
            "gpu_vram_gb": gpu_vram_gb,
            "seed": args.seed,
            "train_mb": train_mb,
            "part_a_train_mb": part_a_train_mb,
            "val_kb": val_kb,
            "part_a_wall_s": part_a_wall_s,
            "part_b_wall_s": part_b_wall_s,
            "batch_kb": args.batch_kb,
            "bpe_vocab_requested": args.bpe_vocab,
            "bpe_vocab_actual": bpe.vocab_size,
            "bpe_bytes_per_token": round(bytes_per_tok, 4),
            "bpe_fit_encode_s": bpe_fit_s,
            "seq_len_byte_b": seq_byte_b,
            "seq_len_bpe_b": seq_bpe_b,
            "val_bijection_diff": va_bij_diff,
            "diabla_noisy_bijection_diff": dn_bij_diff,
            "diabla_norm_bijection_diff": dm_bij_diff,
            "diabla_pairs": len(diabla_pairs),
            "compile": use_compile,
            "dry_run": args.dry_run,
            "total_wall_s": total_wall_s,
        },
        "n0_gates": n0,
        "part_a_l2_gate": l2_gate,
        "part_a_d192": part_a_results,
        "part_b_d512": part_b_results,
        "summary": {
            "part_a_ms_per_step": part_a_ms,
            "part_b_val_bpc_ema_rms": part_b_bpc,
            "part_b_diabla_p2_bpc": part_b_p2,
            "part_b_time_to_target_bpc": time_to_bpc,
            "part_a_bpc_stats": _mean_std(
                [_as_float(v["val_bpc_ema_rms"]) for v in part_a_results.values()]
            ),
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"\n[RUN1 DONE] Terminé en {total_wall_s}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
