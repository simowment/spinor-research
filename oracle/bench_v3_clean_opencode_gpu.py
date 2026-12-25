"""Banc GPU N2 v3 : Clean-up FineWeb-2 FR + Curriculum propre→BPE-dropout + Agent OpenCode.

Objectif : mesurer proprement (1 variable par phase, `seed=0`, `B0_Gstack` `35,4M` `L4/T256->L8/T1024`) :
  - **Bras 1 — `Gstack_Raw`** (`240 s` mural) : témoin v2 sans clean-up sur `general_fr.txt[355:515 Mo]`
    brut (repli `U+FFFD` / doubles espaces uniquement), BPE canonique `V=8192`.
  - **Bras 2 — `Gstack_Clean_Curriculum_OpenCode`** (`360 s` mural, checkpoints toutes les `40 s`) :
      * Phase 1 (`0..75 %` = `0..270 s`, `Gstack` à `35 %` de Phase 1) : `FineWeb-2 FR` nettoyé
        (`clean_fineweb2_fr`) + `math_think` (`20 Mo`) + `code_python` (`20 Mo`), BPE canonique (`0.0`).
        Snapshot complet à **`t=240 s`** iso-temps vs `Gstack_Raw` !
      * Phase 2 (`75..100 %` = `270..360 s`) : `50 %` prose propre avec **`bpe_dropout=0.08`**
        + `50 %` traces OpenCode persistantes multi-tours (`convert_agent_traces_to_opencode`,
        auto-jugement `<done>` / `<abstain>`, zéro vérificateur externe).
  - **Sauvegarde checkpoint `bf16` (~70 Mo) + tokenizer JSON** (`--save-ckpt`, vrai par défaut)
    pour branchement direct sur `opencode` en local.

Usage :
    uv run --project oracle python -u oracle/bench_v3_clean_opencode_gpu.py --n0-only
    uv run --project oracle python -u oracle/bench_v3_clean_opencode_gpu.py --dry-run
    uv run --project oracle python -u oracle/bench_v3_clean_opencode_gpu.py --device cuda
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from oracle.bench_polyphase_prose_gpu import (
    _as_float,
    _seed_all,
    _sync,
    _unwrap_model,
    _wall_cosine_lr,
)
from oracle.bench_polyphase_speed_run1 import (
    _build_windows,
    _gpu_peak_bf16_flops,
    _slice_utf8_boundary,
    load_diabla_noisy_pairs,
)
from oracle.bench_v2_fast_active_gpu import (
    FIXED_PROMPTS,
    FastCachedByteBPE,
    _build_arm_cfg,
    _build_loss_step_fn,
    _compute_generation_diversity,
    _compute_time_to_bpc_ratios,
    _count_model_params_breakdown,
    _decode_clean_docs,
    _doc_sha256,
    _estimate_step_flops,
    _extract_a_long_prompt,
    _resolve_batch_layout,
    _restore_gstack_state,
    _snapshot_gstack_state_cpu,
    _train_compile_warmup,
)
from oracle.data_cleanup import (
    EOS_TOKEN_ID,
    FINEWEB_DOC_SEP,
    CleanupConfig,
    CleanupStats,
    FastCurriculumBPE,
    _normalize_doc_text,
    clean_fineweb2_fr,
    run_cleanup_n0,
    split_train_val_docs,
)
from oracle.fast_optim import FastEmaRmsReadout, FastMuonAdamW, clip_grad_norm_fast
from oracle.opencode_harness import (
    convert_agent_traces_to_opencode,
    evaluate_opencode_agent_suite,
    run_opencode_harness_n0,
)
from oracle.proto1_fast_latent import (
    Proto1Config,
    Proto1LanguageModel,
    derive_doc_ids_from_eos,
    gstack_expand_model,
    run_proto1_n0,
)

FR_RAW_PATH = ROOT / "data" / "train_multidomain" / "general_fr.txt"
MATH_RAW_PATH = ROOT / "data" / "train_multidomain" / "math_think.txt"
CODE_RAW_PATH = ROOT / "data" / "train_multidomain" / "code_python.txt"
TRACES_DIR = ROOT / "data" / "train_agent_traces"

FINEWEB_START_BYTE = 355_000_000
FINEWEB_EXTRA_START_BYTE = 515_000_000
FINEWEB_VAL_TAIL_OFFSET_BYTE = 590_000_000

SLICE_RAW_FR_TRAIN = ROOT / "data" / "cache" / "v3_raw_fr_train.txt"
SLICE_EXTRA_FR_TAIL = ROOT / "data" / "cache" / "v3_clean_fr_extra.txt"
SLICE_CLEAN_MANIFEST = ROOT / "data" / "cache" / "v3_clean_manifest.json"
SLICE_CLEANUP_STATS = ROOT / "data" / "cache" / "v3_cleanup_stats.json"
SLICE_CLEAN_FR_TRAIN = ROOT / "data" / "cache" / "v3_clean_fr_train.txt"
SLICE_CLEAN_FR_VAL = ROOT / "data" / "cache" / "v3_clean_fr_val.txt"
SLICE_MATH_PATH = ROOT / "data" / "cache" / "v3_math_think_20mb.txt"
SLICE_CODE_PATH = ROOT / "data" / "cache" / "v3_code_python_20mb.txt"
BPE_RAW_CACHE = ROOT / "data" / "cache" / "bpe_v3_raw_v8192.json"
BPE_CLEAN_CACHE = ROOT / "data" / "cache" / "bpe_v3_clean_v8192.json"

DEFAULT_OUT = ROOT / "experiments" / "research" / "results" / "bench_v3_clean_opencode_gpu.json"
DEFAULT_CKPT_OUT = ROOT / "outputs" / "checkpoints" / "v3_gstack_opencode.pt"
DEFAULT_BPE_OUT = ROOT / "outputs" / "checkpoints" / "v3_gstack_opencode_bpe.json"

ARM_RAW = "Gstack_Raw"
ARM_CLEAN_CURR_OC = "Gstack_Clean_Curriculum_OpenCode"
STOP_TAGS: tuple[str, ...] = ("</tool_call>", "</done>", "</abstain>")
OPENCODE_TAG_SEED_DOCS: tuple[str, ...] = (
    (
        "<goal>Exécuter la tâche demandée.</goal>\n"
        "<thought>Je vérifie avec bash.</thought>\n"
        '<tool_call>{"name": "bash", "arguments": {"command": "python3 -c \'print(1)\'"}}'
        "</tool_call>\n"
        '<tool_result name="bash" status="ok">1</tool_result>\n'
        "<thought>Résultat vérifié.</thought>\n"
        "<done>1</done>"
    ),
    (
        "<goal>Chercher une information absente.</goal>\n"
        "<thought>Je consulte websearch puis je m'abstiens si introuvable.</thought>\n"
        '<tool_call>{"name": "websearch", "arguments": {"query": "test"}}</tool_call>\n'
        '<tool_result name="websearch" status="ok">Aucun résultat.</tool_result>\n'
        "<abstain>Information introuvable.</abstain>"
    ),
)


class _TokenizerProto(Protocol):
    """Interface minimale commune entre `FastCachedByteBPE` et `FastCurriculumBPE`."""

    vocab_size: int

    def decode_ids(self, ids: Sequence[int]) -> str: ...


def _tok_eos_id(bpe: _TokenizerProto) -> int:
    """Retourne l'ID `<eos>` canonique quel que soit le wrapper BPE."""
    if isinstance(bpe, FastCurriculumBPE):
        return bpe.eos_id
    if isinstance(bpe, FastCachedByteBPE):
        return bpe.eos_token_id
    return EOS_TOKEN_ID


def _tok_byte_lens(bpe: _TokenizerProto) -> list[int]:
    """Retourne la longueur exacte en octets UTF-8 bruts de chaque jeton (`<eos>=0`)."""
    if isinstance(bpe, FastCurriculumBPE):
        return bpe.token_byte_lens()
    if isinstance(bpe, FastCachedByteBPE):
        return bpe.raw_token_byte_lens()
    raise TypeError(f"Tokenizer non supporté : {type(bpe).__name__}")


def _tok_encode_text(bpe: _TokenizerProto, text: str) -> list[int]:
    """Encode une chaîne UTF-8 brute sans jeton `<eos>` final."""
    if not text:
        return []
    if isinstance(bpe, FastCurriculumBPE):
        ids = bpe.encode_docs([text], eos_id=bpe.eos_id, bpe_dropout=0.0)
        return ids[:-1] if ids and ids[-1] == bpe.eos_id else ids
    if isinstance(bpe, FastCachedByteBPE):
        return bpe.encode_text(text)
    raise TypeError(f"Tokenizer non supporté : {type(bpe).__name__}")


def _tok_decode_generated(bpe: _TokenizerProto, ids: Sequence[int]) -> str:
    """Décode des jetons générés (tolère les octets UTF-8 incomplets produits en cours d'éval)."""
    try:
        return bpe.decode_ids(ids)
    except UnicodeDecodeError:
        if isinstance(bpe, FastCurriculumBPE) and bpe.backend == "python_fallback":
            clean = [int(i) for i in ids if int(i) != bpe.eos_id]
            return b"".join(bpe._py_id_to_bytes[i] for i in clean).decode("utf-8", errors="replace")
        raise


def _has_hf_bytelevel_tokenizers() -> bool:
    """Vérifie la présence d'une version compatible de `tokenizers` (`<1`, `ByteLevel`)."""
    if importlib.util.find_spec("tokenizers") is None:
        return False
    try:
        from tokenizers.pre_tokenizers import ByteLevel  # noqa: F401
        from tokenizers.trainers import BpeTrainer  # noqa: F401
    except ImportError:
        return False
    return True


def _stats_to_dict(stats: CleanupStats) -> dict[str, object]:
    """Sérialise `CleanupStats` en dictionnaire JSON sobre (sans pavé d'exemples)."""
    return {
        "raw_docs": stats.raw_docs,
        "raw_bytes": stats.raw_bytes,
        "kept_docs": stats.kept_docs,
        "kept_bytes": stats.kept_bytes,
        "kept_mb": round(stats.kept_mb, 3),
        "kept_doc_ratio": round(stats.kept_doc_ratio, 4),
        "kept_byte_ratio": round(stats.kept_byte_ratio, 4),
        "rejected_empty": stats.rejected_empty,
        "rejected_short": stats.rejected_short,
        "rejected_long": stats.rejected_long,
        "rejected_symbol": stats.rejected_symbol,
        "rejected_list_spam": stats.rejected_list_spam,
        "rejected_repetition": stats.rejected_repetition,
        "rejected_lang": stats.rejected_lang,
        "rejected_dup": stats.rejected_dup,
        "lang_median_bpc": round(stats.lang_median_bpc, 4),
        "lang_mad_bpc": round(stats.lang_mad_bpc, 4),
        "lang_threshold_bpc": round(stats.lang_threshold_bpc, 4),
        "lang_window_threshold_bpc": round(stats.lang_window_threshold_bpc, 4),
        "fffd_removed": stats.fffd_removed,
        "elapsed_s": round(stats.elapsed_s, 2),
    }


def _read_bounded_docs(path: Path, *, start_byte: int, max_bytes: int) -> bytes:
    """Lit une tranche alignée sur les frontières `\\n\\n---\\n\\n` d'un shard corpus."""
    with path.open("rb") as fh:
        fh.seek(start_byte)
        chunk = fh.read(max_bytes)
    first_sep = chunk.find(FINEWEB_DOC_SEP)
    last_sep = chunk.rfind(FINEWEB_DOC_SEP)
    if first_sep < 0:
        return chunk.strip()
    if last_sep <= first_sep:
        return chunk[first_sep + len(FINEWEB_DOC_SEP) :].strip()
    return chunk[first_sep + len(FINEWEB_DOC_SEP) : last_sep].strip()


def _load_plain_docs(path: Path, *, max_bytes: int) -> list[str]:
    """Charge des documents UTF-8 propres (sans `U+FFFD` ni double espace) depuis un shard."""
    raw = _read_bounded_docs(path, start_byte=0, max_bytes=max_bytes)
    return _decode_clean_docs(raw.split(FINEWEB_DOC_SEP))


def _prefix240_sha256(doc_text: str) -> str:
    """Empreinte SHA-256 du préfixe normalisé de `240` caractères."""
    norm = " ".join(doc_text.split())[:240].lower().encode("utf-8")
    return hashlib.sha256(norm).hexdigest()


def _para120_hashes(doc_text: str) -> set[str]:
    """Empreintes SHA-256 des paragraphes normalisés d'au moins `120` caractères."""
    out: set[str] = set()
    for para in doc_text.split("\n\n"):
        norm = " ".join(para.split())
        if len(norm) >= 120:
            out.add(hashlib.sha256(norm.lower().encode("utf-8")).hexdigest())
    return out


def _filter_val_disjoint(
    raw_docs: Sequence[str],
    clean_docs: Sequence[str],
    val_docs: Sequence[str],
) -> tuple[list[str], list[str], list[str], dict[str, int]]:
    """Garantit `0` fuite exacte, `prefix240` et `para120` entre `val_docs` et les deux trains."""
    val_hashes = {_doc_sha256(d) for d in val_docs}
    val_prefixes = {_prefix240_sha256(d) for d in val_docs}
    val_paras: set[str] = set()
    for d in val_docs:
        val_paras.update(_para120_hashes(d))

    def _keep(doc: str) -> bool:
        if _doc_sha256(doc) in val_hashes:
            return False
        if _prefix240_sha256(doc) in val_prefixes:
            return False
        return not (_para120_hashes(doc) & val_paras)

    raw_f = [d for d in raw_docs if _keep(d)]
    clean_f = [d for d in clean_docs if _keep(d)]

    def _overlaps(docs: Sequence[str]) -> tuple[int, int, int]:
        exact_ov = len({_doc_sha256(d) for d in docs} & val_hashes)
        pref_ov = len({_prefix240_sha256(d) for d in docs} & val_prefixes)
        para_ov = sum(1 for d in docs if _para120_hashes(d) & val_paras)
        return exact_ov, pref_ov, para_ov

    r_ex, r_pr, r_pa = _overlaps(raw_f)
    c_ex, c_pr, c_pa = _overlaps(clean_f)
    if any((r_ex, r_pr, r_pa, c_ex, c_pr, c_pa)):
        raise RuntimeError(
            f"Fuite résiduelle train/val : raw=({r_ex},{r_pr},{r_pa}) clean=({c_ex},{c_pr},{c_pa})"
        )
    ov_stats = {
        "raw_val_sha256_overlap": r_ex,
        "clean_val_sha256_overlap": c_ex,
        "prefix240_overlap": r_pr + c_pr,
        "para120_overlap": r_pa + c_pa,
        "raw_dropped_for_val_dedup": len(raw_docs) - len(raw_f),
        "clean_dropped_for_val_dedup": len(clean_docs) - len(clean_f),
    }
    return raw_f, clean_f, list(val_docs), ov_stats


def load_v3_corpora(
    *,
    train_mb: int,
    val_kb: int,
    math_mb: int,
    code_mb: int,
    max_traces: int | None,
    seed: int,
) -> tuple[
    list[str],
    list[str],
    list[str],
    list[str],
    list[str],
    list[str],
    dict[str, object],
]:
    """Charge les corpus v3 (brut, nettoyé, `val_clean`, `math_think`, `code_python`, traces OpenCode)."""
    cleanup_stats_dict: dict[str, object] = {}
    if SLICE_CLEANUP_STATS.exists():
        loaded_cs: object = json.loads(SLICE_CLEANUP_STATS.read_text(encoding="utf-8"))
        if isinstance(loaded_cs, dict):
            cleanup_stats_dict = loaded_cs

    if (
        SLICE_RAW_FR_TRAIN.exists()
        and SLICE_EXTRA_FR_TAIL.exists()
        and SLICE_CLEAN_MANIFEST.exists()
        and SLICE_CLEAN_FR_VAL.exists()
    ):
        raw_chunks = SLICE_RAW_FR_TRAIN.read_bytes().split(FINEWEB_DOC_SEP)
        extra_chunks = SLICE_EXTRA_FR_TAIL.read_bytes().split(FINEWEB_DOC_SEP)
        raw_fr_docs = _decode_clean_docs(raw_chunks)
        manifest_obj: object = json.loads(SLICE_CLEAN_MANIFEST.read_text(encoding="utf-8"))
        if not isinstance(manifest_obj, dict) or not isinstance(
            manifest_obj.get("kept_indices"), list
        ):
            raise RuntimeError("Manifeste v3_clean_manifest.json invalide")
        combined_chunks = raw_chunks + extra_chunks
        clean_fr_docs: list[str] = []
        for idx_raw in manifest_obj["kept_indices"]:
            idx = int(idx_raw)
            norm_txt, _ = _normalize_doc_text(combined_chunks[idx])
            if norm_txt:
                clean_fr_docs.append(norm_txt)
        val_clean_docs = _decode_clean_docs(SLICE_CLEAN_FR_VAL.read_bytes().split(FINEWEB_DOC_SEP))
        source_mode = "bundled_v3_dedup_manifest"
    elif (
        SLICE_RAW_FR_TRAIN.exists()
        and SLICE_CLEAN_FR_TRAIN.exists()
        and SLICE_CLEAN_FR_VAL.exists()
    ):
        raw_fr_docs = _decode_clean_docs(SLICE_RAW_FR_TRAIN.read_bytes().split(FINEWEB_DOC_SEP))
        clean_fr_docs = _decode_clean_docs(SLICE_CLEAN_FR_TRAIN.read_bytes().split(FINEWEB_DOC_SEP))
        val_clean_docs = _decode_clean_docs(SLICE_CLEAN_FR_VAL.read_bytes().split(FINEWEB_DOC_SEP))
        source_mode = "bundled_v3_slices"
    else:
        if not FR_RAW_PATH.exists():
            raise FileNotFoundError(f"Corpus source introuvable : {FR_RAW_PATH}")
        tr_bytes = train_mb * 1_000_000
        va_bytes = val_kb * 1024
        raw_tr_blob = _read_bounded_docs(
            FR_RAW_PATH,
            start_byte=FINEWEB_START_BYTE,
            max_bytes=tr_bytes + 4_000_000,
        )
        raw_fr_docs = _decode_clean_docs(raw_tr_blob.split(FINEWEB_DOC_SEP))
        bounded_raw: list[str] = []
        acc_b = 0
        for d in raw_fr_docs:
            bl = len(d.encode("utf-8"))
            if bounded_raw and acc_b + bl > tr_bytes:
                break
            bounded_raw.append(d)
            acc_b += bl
        raw_fr_docs = bounded_raw

        clean_read_bytes = (
            (FINEWEB_VAL_TAIL_OFFSET_BYTE - FINEWEB_START_BYTE)
            if train_mb >= 100
            else tr_bytes + 2_000_000
        )
        clean_pool_blob = _read_bounded_docs(
            FR_RAW_PATH, start_byte=FINEWEB_START_BYTE, max_bytes=clean_read_bytes
        )
        cfg_clean = CleanupConfig()
        clean_fr_docs, cl_stats = clean_fineweb2_fr(clean_pool_blob, cfg_clean)
        cleanup_stats_dict = _stats_to_dict(cl_stats)

        val_start = (
            FINEWEB_VAL_TAIL_OFFSET_BYTE
            if train_mb >= 100
            else FINEWEB_START_BYTE + clean_read_bytes + 4_000_000
        )
        tail_read_bytes = max(va_bytes * 10, 6_000_000)
        raw_tail_blob = _read_bounded_docs(
            FR_RAW_PATH, start_byte=val_start, max_bytes=tail_read_bytes
        )
        clean_tail_docs, _ = clean_fineweb2_fr(raw_tail_blob, cfg_clean)
        if len(clean_tail_docs) >= 2:
            _, val_clean_docs = split_train_val_docs(clean_tail_docs, val_target_bytes=va_bytes)
        else:
            clean_fr_docs, val_clean_docs = split_train_val_docs(
                clean_fr_docs, val_target_bytes=min(va_bytes, 64 * 1024)
            )
        source_mode = f"{FR_RAW_PATH.name}[{FINEWEB_START_BYTE}:]"

    raw_fr_docs, clean_fr_docs, val_clean_docs, ov_stats = _filter_val_disjoint(
        raw_fr_docs, clean_fr_docs, val_clean_docs
    )

    if SLICE_MATH_PATH.exists():
        math_docs = _decode_clean_docs(SLICE_MATH_PATH.read_bytes().split(FINEWEB_DOC_SEP))
    else:
        math_docs = _load_plain_docs(MATH_RAW_PATH, max_bytes=math_mb * 1_000_000 + 500_000)

    if SLICE_CODE_PATH.exists():
        code_docs = _decode_clean_docs(SLICE_CODE_PATH.read_bytes().split(FINEWEB_DOC_SEP))
    else:
        code_docs = _load_plain_docs(CODE_RAW_PATH, max_bytes=code_mb * 1_000_000 + 500_000)

    opencode_docs, trace_stats = convert_agent_traces_to_opencode(
        TRACES_DIR, max_traces=max_traces, seed=seed
    )
    if not raw_fr_docs or not clean_fr_docs or not val_clean_docs:
        raise RuntimeError(
            f"Corpus FR vide : raw={len(raw_fr_docs)} clean={len(clean_fr_docs)} val={len(val_clean_docs)}"
        )
    if not math_docs or not code_docs or not opencode_docs:
        raise RuntimeError(
            f"Corpus auxiliaire vide : math={len(math_docs)} code={len(code_docs)} oc={len(opencode_docs)}"
        )

    stats: dict[str, object] = {
        "source_mode": source_mode,
        "raw_fr_docs": len(raw_fr_docs),
        "raw_fr_mb": round(sum(len(d.encode("utf-8")) for d in raw_fr_docs) / 1e6, 3),
        "clean_fr_docs": len(clean_fr_docs),
        "clean_fr_mb": round(sum(len(d.encode("utf-8")) for d in clean_fr_docs) / 1e6, 3),
        "val_clean_docs": len(val_clean_docs),
        "val_clean_kb": round(sum(len(d.encode("utf-8")) for d in val_clean_docs) / 1024.0, 2),
        **ov_stats,
        "raw_double_spaces": sum(d.count("  ") for d in raw_fr_docs),
        "clean_double_spaces": sum(d.count("  ") for d in clean_fr_docs),
        "val_double_spaces": sum(d.count("  ") for d in val_clean_docs),
        "clean_fffd_count": sum(d.count("\ufffd") for d in clean_fr_docs),
        "val_fffd_count": sum(d.count("\ufffd") for d in val_clean_docs),
        "math_docs": len(math_docs),
        "math_mb": round(sum(len(d.encode("utf-8")) for d in math_docs) / 1e6, 3),
        "code_docs": len(code_docs),
        "code_mb": round(sum(len(d.encode("utf-8")) for d in code_docs) / 1e6, 3),
        "opencode_traces": len(opencode_docs),
        "opencode_mb": round(sum(len(d.encode("utf-8")) for d in opencode_docs) / 1e6, 3),
        "opencode_trace_stats": trace_stats,
        "cleanup_stats": cleanup_stats_dict,
    }
    return raw_fr_docs, clean_fr_docs, val_clean_docs, math_docs, code_docs, opencode_docs, stats


# ============================================================================
# Évaluations (prose longue, DiaBLa P2, générations 512 tok, suite OpenCode)
# ============================================================================


@torch.no_grad()
def _eval_sliding(
    model: nn.Module,
    ids_cpu: Tensor,
    *,
    seq_len: int,
    device: torch.device,
    eval_bsz: int,
    tok_byte_lens: Sequence[int],
    compute_position_buckets: bool = False,
) -> dict[str, object]:
    """Évalue `val_bpc` UTF-8 exact (couverture `100 %`) et optionnellement `Δbpc_long`."""
    model.eval()
    unwrapped = _unwrap_model(model)
    assert isinstance(unwrapped, Proto1LanguageModel)
    vocab_sz = unwrapped.cfg.vocab_size
    n_tot = int(ids_cpu.numel())
    if n_tot < 2:
        raise ValueError(f"Séquence d'évaluation trop courte ({n_tot} jetons)")

    windows = _build_windows(n_tot, seq_len)
    tok_len_t = torch.tensor(tok_byte_lens, dtype=torch.long)
    total_nll = 0.0
    total_tokens = 0
    total_utf8_bytes = 0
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
            logits, _ = unwrapped.forward_logits_and_hidden(x_b)
        for row_i, (_, _, s0) in enumerate(batch_w):
            lg_row = logits[row_i, s0:].float()
            y_row = y_b[row_i, s0:]
            total_nll += float(F.cross_entropy(lg_row, y_row, reduction="sum").item())
            total_tokens += int(y_row.numel())
            total_utf8_bytes += int(tok_len_t[y_row.cpu()].sum().item())

    if total_tokens != n_tot - 1:
        raise AssertionError(f"Couverture incomplète : {total_tokens} vs {n_tot - 1}")
    expected_bytes = int(tok_len_t[ids_cpu[1:]].sum().item())
    if total_utf8_bytes != expected_bytes:
        raise AssertionError(f"Écart octets UTF-8 : {total_utf8_bytes} vs {expected_bytes}")

    val_bpc = total_nll / (max(1, total_utf8_bytes) * math.log(2.0))
    res: dict[str, object] = {
        "val_bpc": round(val_bpc, 4),
        "total_tokens_scored": total_tokens,
        "total_utf8_bytes_scored": total_utf8_bytes,
    }
    if compute_position_buckets and n_tot >= seq_len + 1:
        short_end = min(64, seq_len // 4)
        long_start = min(512, seq_len // 2)
        starts = list(range(0, n_tot - seq_len, seq_len))
        nll_short = 0.0
        bytes_short = 0
        nll_long = 0.0
        bytes_long = 0
        b_idx = 0
        while b_idx < len(starts):
            bs = starts[b_idx : b_idx + eval_bsz]
            b_idx += eval_bsz
            x_b = torch.stack([ids_cpu[s : s + seq_len] for s in bs]).to(device)
            y_b = torch.stack([ids_cpu[s + 1 : s + seq_len + 1] for s in bs]).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                logits, _ = unwrapped.forward_logits_and_hidden(x_b)
            tok_nll = F.cross_entropy(
                logits.reshape(-1, vocab_sz).float(),
                y_b.reshape(-1),
                reduction="none",
            ).view(len(bs), seq_len)
            y_bytes = tok_len_t[y_b.cpu()]
            nll_short += float(tok_nll[:, :short_end].sum().item())
            bytes_short += int(y_bytes[:, :short_end].sum().item())
            nll_long += float(tok_nll[:, long_start:seq_len].sum().item())
            bytes_long += int(y_bytes[:, long_start:seq_len].sum().item())
        bpc_short = nll_short / (max(1, bytes_short) * math.log(2.0))
        bpc_long = nll_long / (max(1, bytes_long) * math.log(2.0))
        res["bpc_0_64"] = round(bpc_short, 4)
        res["bpc_512_1024"] = round(bpc_long, 4)
        res["delta_bpc_long"] = round(bpc_short - bpc_long, 4)
        res["bucket_windows"] = len(starts)
    return res


@torch.no_grad()
def _generate_long_suite(
    model: Proto1LanguageModel,
    bpe: _TokenizerProto,
    a_long_prompt: str,
    *,
    device: torch.device,
    max_new_tokens_a: int,
    max_new_tokens_fh: int,
) -> dict[str, object]:
    """Génère `A_sky`, `A_long`, `F_ignorance` et `H_typos` avec métriques `distinct-4` / `rep_4_rate`."""
    model.eval()
    eos_id = _tok_eos_id(bpe)
    prompts: list[tuple[str, str, str, int]] = [
        (FIXED_PROMPTS[0][0], FIXED_PROMPTS[0][1], FIXED_PROMPTS[0][2], max_new_tokens_a),
        ("A_long", "A_long", a_long_prompt, max_new_tokens_a),
        (FIXED_PROMPTS[1][0], FIXED_PROMPTS[1][1], FIXED_PROMPTS[1][2], max_new_tokens_fh),
        (FIXED_PROMPTS[2][0], FIXED_PROMPTS[2][1], FIXED_PROMPTS[2][2], max_new_tokens_fh),
    ]
    generations: list[dict[str, object]] = []
    d4_list: list[float] = []
    rep4_list: list[float] = []
    for label, sc_code, prompt, max_new in prompts:
        p_ids = _tok_encode_text(bpe, prompt)
        if not p_ids:
            continue
        p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        torch.manual_seed(123)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(123)
        out_t = model.generate(
            p_t,
            max_new_tokens=max_new,
            temperature=0.7,
            top_p=0.9,
            eos_token_id=eos_id,
        )
        gen_ids = [int(i) for i in out_t[0, len(p_ids) :].cpu().tolist()]
        div = _compute_generation_diversity(gen_ids)
        d4_list.append(div["distinct_4"])
        rep4_list.append(div["rep_4_rate"])
        generations.append(
            {
                "id": label,
                "scenario": sc_code,
                "prompt": prompt,
                "generated_raw": _tok_decode_generated(bpe, gen_ids),
                "new_tokens": len(gen_ids),
                "diversity": div,
            }
        )
    return {
        "mean_distinct_4": round(float(np.mean(d4_list)) if d4_list else 0.0, 4),
        "mean_rep_4_rate": round(float(np.mean(rep4_list)) if rep4_list else 0.0, 4),
        "generations": generations,
    }


@torch.no_grad()
def _collect_doc_samples(
    model: Proto1LanguageModel,
    docs: Sequence[str],
    bpe: _TokenizerProto,
    tok_byte_lens: Sequence[int],
    *,
    device: torch.device,
    gen_tokens: int,
    max_checked: int = 8,
) -> dict[str, object]:
    """Extrait ≥ 1 vrai BON et ≥ 1 vrai MAUVAIS exemple brut de continuation sur `val_clean`."""
    model.eval()
    amp_on = device.type == "cuda"
    vocab_sz = model.cfg.vocab_size
    max_ctx = model.cfg.max_seq_len
    eos_id = _tok_eos_id(bpe)
    tok_len_t = torch.tensor(tok_byte_lens, dtype=torch.long)
    scored: list[dict[str, object]] = []
    for doc in docs[:max_checked]:
        raw = doc.strip().encode("utf-8")
        if len(raw) < 120:
            continue
        p_cut = _slice_utf8_boundary(raw, 64)
        t_end = _slice_utf8_boundary(raw, min(len(raw), p_cut + 160))
        if p_cut == 0 or t_end <= p_cut:
            continue
        prompt_str = raw[:p_cut].decode("utf-8")
        expected_str = raw[p_cut:t_end].decode("utf-8")
        p_ids = _tok_encode_text(bpe, prompt_str)
        t_ids = _tok_encode_text(bpe, expected_str)
        if not p_ids or not t_ids:
            continue
        full_ids = (p_ids + t_ids)[:max_ctx]
        if len(full_ids) <= len(p_ids):
            continue
        t_eff = full_ids[len(p_ids) :]
        full_t = torch.tensor([full_ids], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            logits, _ = model.forward_logits_and_hidden(full_t[:, :-1])
        p_len = len(p_ids)
        nll = F.cross_entropy(
            logits[:, p_len - 1 :, :].reshape(-1, vocab_sz).float(),
            full_t[:, p_len:].reshape(-1),
            reduction="sum",
        )
        n_bytes = max(1, int(tok_len_t[torch.tensor(t_eff, dtype=torch.long)].sum().item()))
        bpc = float(nll.item()) / (float(n_bytes) * math.log(2.0))
        p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        torch.manual_seed(123)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(123)
        gen_out = model.generate(
            p_t,
            max_new_tokens=max(8, min(gen_tokens, len(t_eff))),
            temperature=0.7,
            top_p=0.9,
            eos_token_id=eos_id,
        )
        gen_ids = [int(i) for i in gen_out[0, p_len:].cpu().tolist()]
        scored.append(
            {
                "prompt": prompt_str,
                "expected": expected_str,
                "generated_raw": _tok_decode_generated(bpe, gen_ids),
                "bpc": round(bpc, 4),
            }
        )
    scored.sort(key=lambda d: _as_float(d["bpc"]))
    return {
        "good_example": scored[0] if scored else {},
        "bad_example": scored[-1] if scored else {},
        "all_checked": len(scored),
    }


@torch.no_grad()
def _collect_diabla_samples(
    model: Proto1LanguageModel,
    diabla_pairs: Sequence[tuple[str, str]],
    bpe: _TokenizerProto,
    tok_byte_lens: Sequence[int],
    *,
    device: torch.device,
    max_checked: int = 16,
) -> dict[str, object]:
    """Extrait ≥ 1 vrai BON et ≥ 1 vrai MAUVAIS exemple brut `DiaBLa P2`."""
    model.eval()
    amp_on = device.type == "cuda"
    vocab_sz = model.cfg.vocab_size
    max_ctx = model.cfg.max_seq_len
    tok_len_t = torch.tensor(tok_byte_lens, dtype=torch.long)
    scored: list[dict[str, object]] = []
    for orig, norm in diabla_pairs[:max_checked]:
        ids = _tok_encode_text(bpe, orig)[:max_ctx]
        if len(ids) < 3:
            continue
        x_t = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        y_t = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            logits, _ = model.forward_logits_and_hidden(x_t)
        nll = float(
            F.cross_entropy(
                logits.reshape(-1, vocab_sz).float(), y_t.reshape(-1), reduction="sum"
            ).item()
        )
        n_bytes = max(1, int(tok_len_t[torch.tensor(ids[1:], dtype=torch.long)].sum().item()))
        scored.append(
            {
                "original_noisy_text": orig,
                "normalised_version": norm,
                "bpc": round(nll / (float(n_bytes) * math.log(2.0)), 4),
            }
        )
    scored.sort(key=lambda d: _as_float(d["bpc"]))
    return {
        "good_example": scored[0] if scored else {},
        "bad_example": scored[-1] if scored else {},
        "all_checked": len(scored),
    }


def _truncate_at_stop_tag(text: str) -> str:
    """Coupe proprement la génération dès la première balise fermante d'action ou de fin."""
    best_end: int | None = None
    for tag in STOP_TAGS:
        pos = text.find(tag)
        if pos >= 0:
            end_pos = pos + len(tag)
            if best_end is None or end_pos < best_end:
                best_end = end_pos
    return text[:best_end] if best_end is not None else text


def _curriculum_lr_scale(
    elapsed_s: float,
    *,
    p1_budget_s: float,
    wall_budget_s: float,
    has_phase2: bool,
    p2_warmup_s: float = 8.0,
) -> float:
    """Schedule LR aligné : Phase 1 strictement identique à Bras 1 (`1.0->0.10`), puis recuit Phase 2."""
    if not has_phase2 or elapsed_s <= p1_budget_s:
        return _wall_cosine_lr(elapsed_s, p1_budget_s)
    p2_dur = max(1e-6, wall_budget_s - p1_budget_s)
    p2_el = min(p2_dur, elapsed_s - p1_budget_s)
    warm = min(p2_warmup_s, p2_dur * 0.25)
    if p2_el < warm:
        return 0.10 + (0.35 - 0.10) * (p2_el / max(1e-6, warm))
    prog = (p2_el - warm) / max(1e-6, p2_dur - warm)
    return 0.05 + (0.35 - 0.05) * 0.5 * (1.0 + math.cos(math.pi * prog))


def _make_opencode_turn_fn(
    model: Proto1LanguageModel,
    bpe: _TokenizerProto,
    *,
    device: torch.device,
    max_new_tokens: int,
    temperature: float = 0.2,
    top_p: float = 0.9,
) -> Callable[[str], str]:
    """Emballe `Proto1LanguageModel` en fonction de tour compatible `evaluate_opencode_agent_suite`."""
    eos_id = _tok_eos_id(bpe)
    max_prompt = max(16, model.cfg.max_seq_len - max_new_tokens)
    amp_on = device.type == "cuda"
    # Seed unique par suite d'évaluation (plus réinitialisé à chaque tour).
    torch.manual_seed(123)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(123)

    def _gen_turn(context: str) -> str:
        model.eval()
        p_ids = _tok_encode_text(bpe, context)
        if not p_ids:
            p_ids = [eos_id]
        if len(p_ids) > max_prompt:
            # Préserve l'en-tête `<goal>...</goal>` + la queue récente du transcript.
            goal_end = context.find("</goal>")
            head_cap = min(max_prompt // 3, 160)
            if goal_end >= 0:
                head_ids = _tok_encode_text(bpe, context[: goal_end + len("</goal>")])
                head_ids = head_ids[:head_cap]
            else:
                head_ids = p_ids[: min(head_cap, 64)]
            tail_len = max(1, max_prompt - len(head_ids))
            p_ids = head_ids + p_ids[-tail_len:]

        p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        chunk = min(32, max_new_tokens)
        generated: list[int] = []
        seq = p_t
        with (
            torch.inference_mode(),
            torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on),
        ):
            while len(generated) < max_new_tokens:
                step_n = min(chunk, max_new_tokens - len(generated))
                out_t = model.generate(
                    seq,
                    max_new_tokens=step_n,
                    temperature=temperature,
                    top_p=top_p,
                    eos_token_id=eos_id,
                )
                new_ids = [int(i) for i in out_t[0, seq.shape[1] :].cpu().tolist()]
                if not new_ids:
                    break
                generated.extend(new_ids)
                seq = out_t
                decoded = _tok_decode_generated(bpe, generated)
                if any(tag in decoded for tag in STOP_TAGS) or new_ids[-1] == eos_id:
                    return _truncate_at_stop_tag(decoded)
        return _truncate_at_stop_tag(_tok_decode_generated(bpe, generated))

    return _gen_turn


@torch.no_grad()
def _evaluate_full_snapshot(
    *,
    label: str,
    model: Proto1LanguageModel,
    bpe: _TokenizerProto,
    tok_byte_lens: Sequence[int],
    val_ids: Tensor,
    val_docs: Sequence[str],
    diabla_pairs: Sequence[tuple[str, str]],
    diabla_noisy_ids: Tensor,
    diabla_norm_ids: Tensor,
    a_long_prompt: str,
    device: torch.device,
    seq_len: int,
    eval_bsz: int,
    small: bool,
    run_opencode_suite: bool = True,
) -> dict[str, object]:
    """Évalue intégralement un snapshot (`val_clean`, `Δbpc_long`, `DiaBLa P2`, `512 tok`, suite OpenCode)."""
    ev_val = _eval_sliding(
        model,
        val_ids,
        seq_len=seq_len,
        device=device,
        eval_bsz=eval_bsz,
        tok_byte_lens=tok_byte_lens,
        compute_position_buckets=True,
    )
    ev_dn = _eval_sliding(
        model,
        diabla_noisy_ids,
        seq_len=seq_len,
        device=device,
        eval_bsz=eval_bsz,
        tok_byte_lens=tok_byte_lens,
    )
    ev_dm = _eval_sliding(
        model,
        diabla_norm_ids,
        seq_len=seq_len,
        device=device,
        eval_bsz=eval_bsz,
        tok_byte_lens=tok_byte_lens,
    )
    noisy_bpc = _as_float(ev_dn["val_bpc"])
    norm_bpc = _as_float(ev_dm["val_bpc"])
    long_gens = _generate_long_suite(
        model,
        bpe,
        a_long_prompt,
        device=device,
        max_new_tokens_a=24 if small else 512,
        max_new_tokens_fh=16 if small else 256,
    )
    doc_samples = _collect_doc_samples(
        model,
        val_docs,
        bpe,
        tok_byte_lens,
        device=device,
        gen_tokens=16 if small else 64,
        max_checked=4 if small else 8,
    )
    diabla_samples = _collect_diabla_samples(
        model,
        diabla_pairs,
        bpe,
        tok_byte_lens,
        device=device,
        max_checked=8 if small else 16,
    )
    oc_suite: dict[str, object] = {}
    if run_opencode_suite:
        turn_fn = _make_opencode_turn_fn(
            model,
            bpe,
            device=device,
            max_new_tokens=32 if small else 160,
            temperature=0.2,
            top_p=0.9,
        )
        oc_suite = evaluate_opencode_agent_suite(turn_fn, max_turns=2 if small else 6)
    return {
        "label": label,
        "val_bpc_ema_rms": ev_val["val_bpc"],
        "bpc_0_64": ev_val.get("bpc_0_64"),
        "bpc_512_1024": ev_val.get("bpc_512_1024"),
        "delta_bpc_long": ev_val.get("delta_bpc_long"),
        "val_utf8_bytes_scored": ev_val["total_utf8_bytes_scored"],
        "diabla_p2": {
            "noisy_bpc_ema_rms": noisy_bpc,
            "norm_bpc_ema_rms": norm_bpc,
            "noise_delta_bpc": round(noisy_bpc - norm_bpc, 4),
            "samples": diabla_samples,
        },
        "long_generations_512": long_gens,
        "val_samples": doc_samples,
        "opencode_agent_suite": oc_suite,
    }


# ============================================================================
# Échantillonnage pondéré multi-sources (Phase 1 propre / Phase 2 dropout+OpenCode)
# ============================================================================


def _sample_from_pools(
    pools: Sequence[tuple[Tensor, float]],
    rng: np.random.Generator,
    *,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    eos_token_id: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Tire un mini-lot `[B, T]` depuis plusieurs flux de jetons selon des poids normalisés."""
    weights = np.array([w for _, w in pools], dtype=np.float64)
    probs = weights / weights.sum()
    choices = rng.choice(len(pools), size=batch_size, p=probs)
    xs: list[Tensor] = []
    ys: list[Tensor] = []
    for pidx in choices:
        buf = pools[int(pidx)][0]
        m_start = int(buf.numel()) - seq_len - 2
        if m_start <= 0:
            # Repli propre si un petit flux de dry-run est plus court que seq_len.
            rep = (seq_len + 2 + int(buf.numel()) - 1) // max(1, int(buf.numel()))
            buf_eff = buf.repeat(rep)[: seq_len + 1]
            xs.append(buf_eff[:-1])
            ys.append(buf_eff[1:])
        else:
            s = int(rng.integers(0, m_start))
            blk = buf[s : s + seq_len + 1]
            xs.append(blk[:-1])
            ys.append(blk[1:])
    xb = torch.stack(xs, dim=0).to(device, non_blocking=True)
    yb = torch.stack(ys, dim=0).to(device, non_blocking=True)
    return xb, yb, derive_doc_ids_from_eos(xb, eos_token_id)


def _train_arm(
    *,
    arm_name: str,
    phase1_pools: Sequence[tuple[Tensor, float]],
    phase1_pool_names: Sequence[str],
    phase2_pools: Sequence[tuple[Tensor, float]] | None,
    phase2_pool_names: Sequence[str] | None,
    p1_budget_s: float,
    val_ids: Tensor,
    val_docs: Sequence[str],
    diabla_pairs: Sequence[tuple[str, str]],
    diabla_noisy_ids: Tensor,
    diabla_norm_ids: Tensor,
    bpe: _TokenizerProto,
    tok_byte_lens: Sequence[int],
    bytes_per_tok: float,
    a_long_prompt: str,
    device: torch.device,
    seed: int,
    wall_budget_s: float,
    checkpoint_every_s: float,
    iso_eval_at_s: float | None,
    gstack_switch_frac_of_p1: float,
    max_steps: int,
    eff_bsz: int,
    micro_bsz: int,
    grad_accum: int,
    seq_len: int,
    eval_bsz: int,
    use_compile: bool,
    small: bool,
) -> tuple[dict[str, object], dict[str, Tensor], Proto1Config]:
    """Entraîne un bras `B0_Gstack` (1 ou 2 phases de curriculum) avec éval iso-temps exacte."""
    _seed_all(seed)
    if device.type == "cuda":
        gc.collect()
        torch._dynamo.reset()
        torch.cuda.empty_cache()

    cfg_full = _build_arm_cfg(
        "B0_Gstack", vocab_size=bpe.vocab_size, small=small, max_seq_len=seq_len
    )
    half_layers = max(1, cfg_full.n_layers // 2)
    half_seq = max(16, seq_len // 4)
    cfg_cur = _build_arm_cfg(
        "B0_Gstack",
        vocab_size=bpe.vocab_size,
        small=small,
        n_layers_override=half_layers,
        max_seq_len=seq_len,
    )
    cur_seq_len = half_seq
    cur_micro_bsz = micro_bsz * 4
    gstack_done = False
    curriculum_phase = 1

    model = Proto1LanguageModel(cfg_cur).to(device)
    init_breakdown = _count_model_params_breakdown(model)
    opt = FastMuonAdamW(model, lr_muon=0.02, lr_adam=3e-3, wd_muon=0.01, wd_adam=0.01)
    ema_ro = FastEmaRmsReadout(model, tau_ema=80.0, tau_rms=40.0)
    loss_step_fn = _build_loss_step_fn(model, use_compile=use_compile, device=device)

    amp_on = device.type == "cuda"
    phase1_compile_s = 0.0
    phase2_compile_s = 0.0
    if use_compile and device.type == "cuda":
        phase1_compile_s = _train_compile_warmup(
            model=model,
            loss_step_fn=loss_step_fn,
            opt=opt,
            ema_ro=ema_ro,
            train_ids=phase1_pools[0][0],
            micro_bsz=cur_micro_bsz,
            grad_accum=grad_accum,
            seq_len=cur_seq_len,
            device=device,
            seed=seed,
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rng = np.random.default_rng(seed * 1009 + 11)
    has_phase2 = phase2_pools is not None
    eff_p1_budget_s = p1_budget_s if has_phase2 else wall_budget_s
    gstack_switch_s = eff_p1_budget_s * gstack_switch_frac_of_p1
    eval_targets_s: list[float] = []
    if checkpoint_every_s > 0.0:
        t_ck = checkpoint_every_s
        while t_ck < wall_budget_s - 1e-3:
            eval_targets_s.append(round(t_ck, 2))
            t_ck += checkpoint_every_s
    next_eval_idx = 0
    wall_checkpoints: list[dict[str, float | str]] = []
    iso_snapshot: dict[str, object] = {}
    iso_done = iso_eval_at_s is None
    lr_scale_at_iso = 0.0

    pool_tokens_seen: dict[str, int] = {name: 0 for name in phase1_pool_names}
    if phase2_pool_names is not None:
        for name in phase2_pool_names:
            pool_tokens_seen.setdefault(name, 0)
    pool_sizes_tok: dict[str, int] = {
        name: int(buf.numel())
        for (buf, _), name in zip(phase1_pools, phase1_pool_names, strict=True)
    }
    if phase2_pools is not None and phase2_pool_names is not None:
        for (buf, _), name in zip(phase2_pools, phase2_pool_names, strict=True):
            pool_sizes_tok.setdefault(name, int(buf.numel()))

    total_flops = 0.0
    tokens_seen = 0
    step = 0
    gstack_steps = 0
    p1_steps = 0
    p2_steps = 0
    gstack_wall_s = 0.0
    p2_switch_wall_s = 0.0
    last_ntp_loss = 0.0

    _sync(device)
    t_start = time.perf_counter()
    elapsed = 0.0
    model.train()

    while step < max_steps:
        active_pools = (
            phase2_pools if (curriculum_phase == 2 and phase2_pools is not None) else phase1_pools
        )
        active_names = (
            phase2_pool_names
            if (curriculum_phase == 2 and phase2_pool_names is not None)
            else phase1_pool_names
        )
        opt.zero_grad()
        ntp_acc = 0.0
        for _ in range(grad_accum):
            xb, yb, doc_ids = _sample_from_pools(
                active_pools,
                rng,
                batch_size=cur_micro_bsz,
                seq_len=cur_seq_len,
                device=device,
                eos_token_id=cfg_full.eos_token_id,
            )
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                loss, ntp_t, _ = loss_step_fn(xb, yb, doc_ids)
                loss = loss / float(grad_accum)
            torch.autograd.backward(loss)
            ntp_acc += float(ntp_t.detach().item()) / float(grad_accum)
        clip_grad_norm_fast(model.parameters(), 1.0)
        cur_elapsed_lr = time.perf_counter() - t_start
        cur_lr_scale = _curriculum_lr_scale(
            cur_elapsed_lr,
            p1_budget_s=eff_p1_budget_s,
            wall_budget_s=wall_budget_s,
            has_phase2=has_phase2,
        )
        opt.set_lr_scale(cur_lr_scale)
        opt.step()
        ema_ro.update()
        step += 1
        last_ntp_loss = ntp_acc
        cur_eff_bsz = cur_micro_bsz * grad_accum
        step_toks = cur_eff_bsz * cur_seq_len
        tokens_seen += step_toks
        w_sum = sum(w for _, w in active_pools)
        for (_, w), pname in zip(active_pools, active_names, strict=True):
            pool_tokens_seen[pname] += round(step_toks * (w / w_sum))
        total_flops += _estimate_step_flops(model.cfg, cur_eff_bsz, cur_seq_len)
        if not gstack_done:
            gstack_steps += 1
        if curriculum_phase == 1:
            p1_steps += 1
        else:
            p2_steps += 1

        check_now = (step % 5 == 0) or (step == max_steps) or small
        if not check_now:
            continue

        _sync(device)
        elapsed = time.perf_counter() - t_start

        if next_eval_idx < len(eval_targets_s) and elapsed >= eval_targets_s[next_eval_idx]:
            t_p0 = time.perf_counter()
            ev_raw = _eval_sliding(
                model,
                val_ids,
                seq_len=seq_len,
                device=device,
                eval_bsz=eval_bsz,
                tok_byte_lens=tok_byte_lens,
            )
            stash = ema_ro.apply_and_stash()
            ev_ema = _eval_sliding(
                model,
                val_ids,
                seq_len=seq_len,
                device=device,
                eval_bsz=eval_bsz,
                tok_byte_lens=tok_byte_lens,
            )
            ema_ro.restore(stash)
            model.train()
            while next_eval_idx < len(eval_targets_s) and elapsed >= eval_targets_s[next_eval_idx]:
                wall_checkpoints.append(
                    {
                        "target_wall_s": round(eval_targets_s[next_eval_idx], 1),
                        "wall_s": round(elapsed, 2),
                        "wall_s_incl_compile": round(
                            elapsed + phase1_compile_s + phase2_compile_s, 2
                        ),
                        "step": float(step),
                        "phase": f"C{curriculum_phase}",
                        "gstack": "L4" if not gstack_done else "L8",
                        "val_bpc_raw": _as_float(ev_raw["val_bpc"]),
                        "val_bpc_ema_rms": _as_float(ev_ema["val_bpc"]),
                    }
                )
                next_eval_idx += 1
            _sync(device)
            t_start += time.perf_counter() - t_p0
            elapsed = time.perf_counter() - t_start

        # Expansion Gstack L4/T256 -> L8/T1024 (migration exacte Muon + AdamW + EMA).
        should_expand = (not gstack_done) and (elapsed >= gstack_switch_s or (small and step == 1))
        if should_expand:
            gstack_wall_s = elapsed
            t_exp0 = time.perf_counter()
            gstack_snap = _snapshot_gstack_state_cpu(model, opt, ema_ro)
            del loss_step_fn, opt, ema_ro
            if device.type == "cuda":
                gc.collect()
                torch._dynamo.reset()
                torch.cuda.empty_cache()
            model = gstack_expand_model(model.cpu(), cfg_full).to(device)
            cur_seq_len = seq_len
            cur_micro_bsz = micro_bsz
            opt = FastMuonAdamW(model, lr_muon=0.02, lr_adam=3e-3, wd_muon=0.01, wd_adam=0.01)
            ema_ro = FastEmaRmsReadout(model, tau_ema=80.0, tau_rms=40.0)
            loss_step_fn = _build_loss_step_fn(model, use_compile=use_compile, device=device)
            if use_compile and device.type == "cuda":
                phase2_compile_s = _train_compile_warmup(
                    model=model,
                    loss_step_fn=loss_step_fn,
                    opt=opt,
                    ema_ro=ema_ro,
                    train_ids=phase1_pools[0][0],
                    micro_bsz=cur_micro_bsz,
                    grad_accum=grad_accum,
                    seq_len=cur_seq_len,
                    device=device,
                    seed=seed + 17,
                )
            _restore_gstack_state(
                gstack_snap,
                model,
                opt,
                ema_ro,
                half_layers=cfg_cur.n_layers,
                device=device,
            )
            del gstack_snap
            t_start += time.perf_counter() - t_exp0
            elapsed = time.perf_counter() - t_start
            opt.set_lr_scale(
                _curriculum_lr_scale(
                    elapsed,
                    p1_budget_s=eff_p1_budget_s,
                    wall_budget_s=wall_budget_s,
                    has_phase2=has_phase2,
                )
            )
            gstack_done = True
            model.train()
            print(
                f"  [{arm_name}] Gstack L{cfg_cur.n_layers}->L{cfg_full.n_layers} "
                f"T{half_seq}->T{seq_len} step={step} wall={gstack_wall_s:.2f}s "
                f"(compile={phase2_compile_s:.2f}s)",
                flush=True,
            )

        # Snapshot iso-temps complet (ex. t=240 s pour comparer Bras 2 Phase 1 vs Bras 1).
        if (
            not iso_done
            and iso_eval_at_s is not None
            and gstack_done
            and (elapsed >= iso_eval_at_s or (small and step == 2))
        ):
            t_iso0 = time.perf_counter()
            stash = ema_ro.apply_and_stash()
            iso_snapshot = _evaluate_full_snapshot(
                label=f"{arm_name}_iso_{int(iso_eval_at_s)}s",
                model=model,
                bpe=bpe,
                tok_byte_lens=tok_byte_lens,
                val_ids=val_ids,
                val_docs=val_docs,
                diabla_pairs=diabla_pairs,
                diabla_noisy_ids=diabla_noisy_ids,
                diabla_norm_ids=diabla_norm_ids,
                a_long_prompt=a_long_prompt,
                device=device,
                seq_len=seq_len,
                eval_bsz=eval_bsz,
                small=small,
                run_opencode_suite=True,
            )
            iso_snapshot["wall_s"] = round(elapsed, 2)
            iso_snapshot["step"] = step
            iso_snapshot["lr_scale_at_iso"] = round(cur_lr_scale, 4)
            lr_scale_at_iso = round(cur_lr_scale, 4)
            ema_ro.restore(stash)
            model.train()
            _sync(device)
            t_start += time.perf_counter() - t_iso0
            elapsed = time.perf_counter() - t_start
            iso_done = True
            print(
                f"  [{arm_name}] ISO snapshot t={elapsed:.1f}s bpc={iso_snapshot['val_bpc_ema_rms']} "
                f"P2={iso_snapshot['diabla_p2']['noisy_bpc_ema_rms']}",  # type: ignore[index]
                flush=True,
            )

        # Bascule curriculum Phase 1 (propre) -> Phase 2 (50% BPE-dropout + 50% OpenCode).
        if (
            phase2_pools is not None
            and curriculum_phase == 1
            and gstack_done
            and (elapsed >= eff_p1_budget_s or (small and step == max(2, max_steps // 2)))
        ):
            p2_switch_wall_s = elapsed
            curriculum_phase = 2
            print(
                f"  [{arm_name}] Switch Curriculum Phase 1->2 (BPE-dropout + OpenCode) "
                f"at step={step} wall={p2_switch_wall_s:.2f}s",
                flush=True,
            )

        if elapsed >= wall_budget_s:
            break

    _sync(device)
    wall_s_excl_compile = time.perf_counter() - t_start
    wall_s_incl_compile = wall_s_excl_compile + phase1_compile_s + phase2_compile_s
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device)) / 1e9 if device.type == "cuda" else 0.0
    )
    final_breakdown = _count_model_params_breakdown(model)
    bytes_seen = float(tokens_seen) * bytes_per_tok
    kb_s = (bytes_seen / 1024.0) / max(wall_s_excl_compile, 1e-6)
    ms_step = (wall_s_excl_compile * 1000.0) / max(1, step)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    peak_flops = _gpu_peak_bf16_flops(gpu_name)
    mfu_pct = (
        ((total_flops / max(wall_s_excl_compile, 1e-9)) / peak_flops * 100.0)
        if peak_flops > 0.0
        else 0.0
    )

    del loss_step_fn, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ev_final_raw = _eval_sliding(
        model,
        val_ids,
        seq_len=seq_len,
        device=device,
        eval_bsz=eval_bsz,
        tok_byte_lens=tok_byte_lens,
    )
    ema_ro.apply_and_stash()
    del ema_ro

    final_eval = _evaluate_full_snapshot(
        label=f"{arm_name}_final",
        model=model,
        bpe=bpe,
        tok_byte_lens=tok_byte_lens,
        val_ids=val_ids,
        val_docs=val_docs,
        diabla_pairs=diabla_pairs,
        diabla_noisy_ids=diabla_noisy_ids,
        diabla_norm_ids=diabla_norm_ids,
        a_long_prompt=a_long_prompt,
        device=device,
        seq_len=seq_len,
        eval_bsz=eval_bsz,
        small=small,
        run_opencode_suite=True,
    )
    wall_checkpoints.append(
        {
            "target_wall_s": round(wall_budget_s, 1),
            "wall_s": round(wall_s_excl_compile, 2),
            "wall_s_incl_compile": round(wall_s_incl_compile, 2),
            "step": float(step),
            "phase": f"C{curriculum_phase}",
            "gstack": "L8",
            "val_bpc_raw": _as_float(ev_final_raw["val_bpc"]),
            "val_bpc_ema_rms": _as_float(final_eval["val_bpc_ema_rms"]),
        }
    )

    ema_cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    final_cfg = model.cfg

    print(
        f"  [{arm_name}] steps={step} (gstack={gstack_steps} p1={p1_steps} p2={p2_steps}) "
        f"wall={wall_s_excl_compile:.1f}s (comp={phase1_compile_s + phase2_compile_s:.1f}s) "
        f"{ms_step:.2f}ms/st {kb_s:.1f}Ko/s MFU={mfu_pct:.1f}% VRAM={peak_vram_gb:.2f}G "
        f"bpc={final_eval['val_bpc_ema_rms']} dLong={final_eval['delta_bpc_long']} "
        f"P2={final_eval['diabla_p2']['noisy_bpc_ema_rms']} "  # type: ignore[index]
        f"d4={final_eval['long_generations_512']['mean_distinct_4']}",  # type: ignore[index]
        flush=True,
    )

    model = model.to("cpu")
    del model
    gc.collect()
    if device.type == "cuda":
        torch._dynamo.reset()
        torch.cuda.empty_cache()

    rec: dict[str, object] = {
        "arm": arm_name,
        "seed": seed,
        "n_params_init": init_breakdown["n_params_total"],
        "n_params_final": final_breakdown["n_params_total"],
        "effective_batch_size": eff_bsz,
        "micro_batch_size": micro_bsz,
        "grad_accum": grad_accum,
        "seq_len": seq_len,
        "bytes_per_token": round(bytes_per_tok, 4),
        "steps": step,
        "gstack_steps": gstack_steps,
        "phase1_steps": p1_steps,
        "phase2_steps": p2_steps,
        "gstack_wall_s": round(gstack_wall_s, 2),
        "phase2_switch_wall_s": round(p2_switch_wall_s, 2),
        "phase1_compile_s": round(phase1_compile_s, 2),
        "phase2_compile_s": round(phase2_compile_s, 2),
        "wall_s_excl_compile": round(wall_s_excl_compile, 2),
        "wall_s_incl_compile": round(wall_s_incl_compile, 2),
        "ms_per_step": round(ms_step, 2),
        "kb_per_s": round(kb_s, 1),
        "bytes_seen_mb": round(bytes_seen / 1e6, 2),
        "effective_epochs_per_pool": {
            name: round(pool_tokens_seen[name] / max(1, pool_sizes_tok[name]), 4)
            for name in sorted(pool_sizes_tok)
        },
        "lr_scale_at_iso_240s": lr_scale_at_iso if not (iso_eval_at_s is None) else None,
        "mfu_pct": round(mfu_pct, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "last_ntp_loss": round(last_ntp_loss, 4),
        "val_bpc_raw": ev_final_raw["val_bpc"],
        "val_bpc_ema_rms": final_eval["val_bpc_ema_rms"],
        "bpc_0_64": final_eval["bpc_0_64"],
        "bpc_512_1024": final_eval["bpc_512_1024"],
        "delta_bpc_long": final_eval["delta_bpc_long"],
        "wall_checkpoints": wall_checkpoints,
        "iso_snapshot_240s": iso_snapshot,
        "final_eval": final_eval,
    }
    return rec, ema_cpu_state, final_cfg


def _save_bf16_checkpoint(
    *,
    state_cpu: dict[str, Tensor],
    cfg: Proto1Config,
    arm_name: str,
    bpe_vocab: int,
    eos_token_id: int,
    val_bpc: float,
    seed: int,
    wall_s: float,
    ckpt_path: Path,
    bpe_src_path: Path | None,
    bpe_out_path: Path,
) -> dict[str, object]:
    """Sauve le checkpoint `bf16` (~70 Mo) et copie le tokenizer JSON prêt pour `opencode`."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    bf16_state = {k: v.detach().to(torch.bfloat16).cpu() for k, v in state_cpu.items()}
    payload: dict[str, object] = {
        "arm": arm_name,
        "config": asdict(cfg),
        "state_dict": bf16_state,
        "meta": {
            "dtype": "bfloat16",
            "seed": seed,
            "wall_s": round(wall_s, 2),
            "val_bpc_ema_rms": val_bpc,
            "bpe_vocab": bpe_vocab,
            "eos_token_id": eos_token_id,
        },
    }
    torch.save(payload, ckpt_path)
    ckpt_bytes = int(ckpt_path.stat().st_size)

    bpe_out_path.parent.mkdir(parents=True, exist_ok=True)
    if (
        bpe_src_path is not None
        and bpe_src_path.exists()
        and bpe_src_path.resolve() != bpe_out_path.resolve()
    ):
        bpe_out_path.write_bytes(bpe_src_path.read_bytes())
    bpe_bytes = int(bpe_out_path.stat().st_size) if bpe_out_path.exists() else 0
    return {
        "ckpt_path": str(ckpt_path),
        "ckpt_mb": round(ckpt_bytes / 1e6, 2),
        "bpe_path": str(bpe_out_path),
        "bpe_kb": round(bpe_bytes / 1024.0, 2),
    }


# ============================================================================
# Portes N0 locales (Proto 1 + data_cleanup + opencode_harness + troncature stop)
# ============================================================================


def run_bench_v3_n0() -> dict[str, object]:
    """Vérifie toutes les portes N0 des 3 briques avant tout run GPU (`0` allocation GPU)."""
    t0 = time.perf_counter()
    n0_p1 = run_proto1_n0()
    if FR_RAW_PATH.exists():
        n0_clean = run_cleanup_n0()
    elif SLICE_RAW_FR_TRAIN.exists():
        n0_clean = run_cleanup_n0(raw_path=SLICE_RAW_FR_TRAIN, start_byte=0)
    else:
        raise FileNotFoundError("Ni general_fr.txt ni v3_raw_fr_train.txt disponible pour N0")
    n0_oc = run_opencode_harness_n0()

    # Invariant de troncature sur balises d'action/arrêt (évite l'auto-hallucination `<tool_result>`).
    sample_gen = (
        '<thought>Calcul</thought><tool_call>{"name":"bash","arguments":{"command":"echo 1"}}'
        "</tool_call><tool_result>FAKE</tool_result>"
    )
    trunc_ok = _truncate_at_stop_tag(sample_gen).endswith("</tool_call>") and (
        "FAKE" not in _truncate_at_stop_tag(sample_gen)
    )

    diabla_pairs = load_diabla_noisy_pairs(max_pairs=None)
    raw_ok = FR_RAW_PATH.exists() or (SLICE_RAW_FR_TRAIN.exists() and SLICE_CLEAN_FR_VAL.exists())
    aux_ok = (MATH_RAW_PATH.exists() or SLICE_MATH_PATH.exists()) and (
        CODE_RAW_PATH.exists() or SLICE_CODE_PATH.exists()
    )
    traces_ok = TRACES_DIR.exists()
    clean_pass = bool(n0_clean.get("pass", n0_clean.get("all_pass", False)))
    oc_pass = bool(n0_oc.get("pass", n0_oc.get("all_pass", False)))
    p1_pass = bool(n0_p1.get("all_pass", False))

    # Vérifie que Phase 1 (240 s) est exactement alignée sur Bras 1 puis warmup Phase 2 propre.
    lr_raw_240 = _wall_cosine_lr(240.0, 240.0)
    lr_p1_240 = _curriculum_lr_scale(240.0, p1_budget_s=240.0, wall_budget_s=360.0, has_phase2=True)
    lr_p2_mid = _curriculum_lr_scale(248.0, p1_budget_s=240.0, wall_budget_s=360.0, has_phase2=True)
    lr_p2_end = _curriculum_lr_scale(360.0, p1_budget_s=240.0, wall_budget_s=360.0, has_phase2=True)
    lr_sched_ok = (
        abs(lr_raw_240 - 0.1) < 1e-6
        and abs(lr_p1_240 - lr_raw_240) < 1e-6
        and abs(lr_p2_mid - 0.35) < 1e-6
        and abs(lr_p2_end - 0.05) < 1e-6
    )

    all_pass = (
        p1_pass
        and clean_pass
        and oc_pass
        and trunc_ok
        and lr_sched_ok
        and raw_ok
        and aux_ok
        and traces_ok
        and len(diabla_pairs) >= 100
    )
    return {
        "proto1_n0_pass": p1_pass,
        "data_cleanup_n0_pass": clean_pass,
        "opencode_harness_n0_pass": oc_pass,
        "stop_tag_truncation_ok": trunc_ok,
        "lr_alignment_ok": lr_sched_ok,
        "corpora_present": raw_ok and aux_ok and traces_ok,
        "diabla_pairs_available": len(diabla_pairs),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "all_n0_pass": all_pass,
    }


def main() -> None:
    """Point d'entrée CLI du banc GPU v3 (`--n0-only`, `--dry-run`, ou `--device cuda`)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n0-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-mb", type=int, default=160)
    parser.add_argument("--val-kb", type=int, default=512)
    parser.add_argument("--math-mb", type=int, default=20)
    parser.add_argument("--code-mb", type=int, default=20)
    parser.add_argument("--bpe-vocab", type=int, default=8192)
    parser.add_argument("--bpe-fit-mb", type=int, default=16)
    parser.add_argument("--bpe-dropout", type=float, default=0.08)
    parser.add_argument("--raw-wall-s", type=float, default=240.0)
    parser.add_argument("--clean-wall-s", type=float, default=360.0)
    parser.add_argument("--phase1-frac", type=float, default=0.6667)
    parser.add_argument("--checkpoint-every-s", type=float, default=40.0)
    parser.add_argument("--gstack-switch-frac", type=float, default=0.35)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--eff-bsz", type=int, default=None)
    parser.add_argument("--micro-bsz", type=int, default=None)
    parser.add_argument("--compile", type=int, default=1)
    parser.add_argument("--save-ckpt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ckpt-out", default=str(DEFAULT_CKPT_OUT))
    parser.add_argument("--bpe-out", default=str(DEFAULT_BPE_OUT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    if not args.n0_only and not args.dry_run and not _has_hf_bytelevel_tokenizers():
        raise RuntimeError(
            "HuggingFace `tokenizers<1` (ByteLevel + BpeTrainer) requis hors --dry-run / --n0-only."
        )
    if not (0.0 < args.phase1_frac < 1.0):
        raise ValueError(f"--phase1-frac doit être dans (0, 1), reçu {args.phase1_frac}")
    if not (0.0 < args.bpe_dropout < 1.0):
        raise ValueError(f"--bpe-dropout doit être dans (0, 1), reçu {args.bpe_dropout}")

    n0 = run_bench_v3_n0()
    print(
        f"[BENCH V3 N0] all_pass={n0['all_n0_pass']} "
        f"p1={n0['proto1_n0_pass']} clean={n0['data_cleanup_n0_pass']} "
        f"opencode={n0['opencode_harness_n0_pass']} trunc={n0['stop_tag_truncation_ok']} "
        f"diabla={n0['diabla_pairs_available']} elapsed={n0['elapsed_s']}s",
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
        raw_wall_s = 10.0
        clean_wall_s = 15.0
        iso_eval_at_s = 5.0
        checkpoint_every_s = 5.0
        max_steps = 4
        train_mb = 2
        val_kb = 64
        math_mb = 1
        code_mb = 1
        max_traces: int | None = 64
        seq_len = 64
        eval_bsz = 2
        bpe_vocab_req = min(args.bpe_vocab, 320)
        bpe_raw_cache: Path | None = None
        bpe_clean_cache: Path | None = Path(args.bpe_out)
        diabla_pairs = load_diabla_noisy_pairs(max_pairs=24)
    else:
        device = torch.device(args.device)
        small = False
        use_compile = bool(args.compile)
        raw_wall_s = args.raw_wall_s
        clean_wall_s = args.clean_wall_s
        iso_eval_at_s = args.raw_wall_s
        checkpoint_every_s = args.checkpoint_every_s
        max_steps = 200_000
        train_mb = args.train_mb
        val_kb = args.val_kb
        math_mb = args.math_mb
        code_mb = args.code_mb
        max_traces = None
        seq_len = args.seq_len
        bpe_vocab_req = args.bpe_vocab
        bpe_raw_cache = BPE_RAW_CACHE
        bpe_clean_cache = BPE_CLEAN_CACHE
        diabla_pairs = load_diabla_noisy_pairs(max_pairs=None)

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(device)
        gpu_vram_gb = round(float(torch.cuda.get_device_properties(device).total_memory) / 1e9, 2)
        eval_bsz = 4 if gpu_vram_gb < 28.0 else 8
    else:
        gpu_name = "CPU"
        gpu_vram_gb = 0.0
        eval_bsz = 2

    eff_bsz, micro_bsz, grad_accum = _resolve_batch_layout(
        gpu_vram_gb=gpu_vram_gb,
        small=small,
        micro_bsz_override=args.micro_bsz,
        eff_bsz_override=args.eff_bsz,
    )

    t_all = time.perf_counter()
    print(
        f"\n[BENCH V3 START] device={device} ({gpu_name}, {gpu_vram_gb} GB) seed={args.seed} "
        f"raw={raw_wall_s}s clean+oc={clean_wall_s}s (p1={args.phase1_frac:.2f}) "
        f"T={seq_len} eff_B={eff_bsz} (micro={micro_bsz}x{grad_accum})",
        flush=True,
    )

    (
        raw_fr_docs,
        clean_fr_docs,
        val_clean_docs,
        math_docs,
        code_docs,
        opencode_docs,
        data_stats,
    ) = load_v3_corpora(
        train_mb=train_mb,
        val_kb=val_kb,
        math_mb=math_mb,
        code_mb=code_mb,
        max_traces=max_traces,
        seed=args.seed,
    )
    if args.dry_run:
        # Borne l'encodage pur Python en mode --dry-run (zéro impact sur le run GPU).
        raw_fr_docs = raw_fr_docs[:120]
        clean_fr_docs = clean_fr_docs[:120]
        math_docs = math_docs[:40]
        code_docs = code_docs[:40]
        opencode_docs = opencode_docs[:40]
    a_long_prompt = _extract_a_long_prompt(val_clean_docs, target_bytes=240)
    diabla_noisy_text = "\n".join(o for o, _ in diabla_pairs)
    diabla_norm_text = "\n".join(n for _, n in diabla_pairs)

    # ---- Bras 1 : Gstack_Raw (témoin v2 sans clean-up, 240 s) ----
    t_b1 = time.perf_counter()
    bpe_raw = FastCachedByteBPE(
        raw_fr_docs,
        vocab_size=bpe_vocab_req,
        cache_path=bpe_raw_cache,
        allow_python_fallback=args.dry_run,
        fit_max_bytes=args.bpe_fit_mb * 1_000_000,
    )
    raw_lens = bpe_raw.raw_token_byte_lens()
    raw_tr_ids_list, raw_tr_bytes = bpe_raw.encode_docs_with_eos(raw_fr_docs)
    raw_va_ids_list, raw_va_bytes = bpe_raw.encode_docs_with_eos(val_clean_docs)
    raw_dn_ids = torch.tensor(bpe_raw.encode_text(diabla_noisy_text), dtype=torch.long)
    raw_dm_ids = torch.tensor(bpe_raw.encode_text(diabla_norm_text), dtype=torch.long)
    if abs(sum(raw_lens[t] for t in raw_va_ids_list) - raw_va_bytes) != 0:
        raise RuntimeError("Bijection UTF-8 rompue sur BPE brut (val_clean)")
    raw_bpt = float(raw_tr_bytes) / float(max(1, len(raw_tr_ids_list) - len(raw_fr_docs)))
    raw_tr_ids = torch.tensor(raw_tr_ids_list, dtype=torch.long)
    raw_va_ids = torch.tensor(raw_va_ids_list, dtype=torch.long)
    print(
        f"[BPE RAW] V={bpe_raw.vocab_size} ratio={raw_bpt:.3f} B/tok "
        f"tr_tok={len(raw_tr_ids_list):,} fit+enc={time.perf_counter() - t_b1:.2f}s",
        flush=True,
    )

    arm_raw_rec, _, _ = _train_arm(
        arm_name=ARM_RAW,
        phase1_pools=((raw_tr_ids, 1.0),),
        phase1_pool_names=("raw_fr",),
        phase2_pools=None,
        phase2_pool_names=None,
        p1_budget_s=raw_wall_s,
        val_ids=raw_va_ids,
        val_docs=val_clean_docs,
        diabla_pairs=diabla_pairs,
        diabla_noisy_ids=raw_dn_ids,
        diabla_norm_ids=raw_dm_ids,
        bpe=bpe_raw,
        tok_byte_lens=raw_lens,
        bytes_per_tok=raw_bpt,
        a_long_prompt=a_long_prompt,
        device=device,
        seed=args.seed,
        wall_budget_s=raw_wall_s,
        checkpoint_every_s=checkpoint_every_s,
        iso_eval_at_s=None,
        gstack_switch_frac_of_p1=args.gstack_switch_frac,
        max_steps=max_steps,
        eff_bsz=eff_bsz,
        micro_bsz=micro_bsz,
        grad_accum=grad_accum,
        seq_len=seq_len,
        eval_bsz=eval_bsz,
        use_compile=use_compile,
        small=small,
    )
    del raw_tr_ids, raw_va_ids, raw_dn_ids, raw_dm_ids, bpe_raw
    gc.collect()

    # ---- Bras 2 : Gstack_Clean_Curriculum_OpenCode (360 s = 270 s P1 + 90 s P2) ----
    t_b2 = time.perf_counter()
    # Sous-échantillon équilibré pour apprendre un BPE propre couvrant FR, maths, code et balises OpenCode.
    bpe_fit_docs: list[str] = list(OPENCODE_TAG_SEED_DOCS)
    bpe_fit_docs.extend(clean_fr_docs[: max(1, len(clean_fr_docs))])
    if not args.dry_run:
        # Intercale maths/code dans la fenêtre `fit_sample_bytes` pour garder code/balises compacts.
        interleaved: list[str] = list(OPENCODE_TAG_SEED_DOCS)
        max_n = max(len(clean_fr_docs), len(math_docs), len(code_docs))
        for i in range(max_n):
            if i < len(clean_fr_docs):
                interleaved.append(clean_fr_docs[i])
            if i % 8 == 0 and (i // 8) < len(math_docs):
                interleaved.append(math_docs[i // 8])
            if i % 8 == 0 and (i // 8) < len(code_docs):
                interleaved.append(code_docs[i // 8])
        bpe_fit_docs = interleaved

    bpe_clean = FastCurriculumBPE.fit_or_load(
        bpe_fit_docs,
        cache_path=bpe_clean_cache,
        vocab_size=bpe_vocab_req,
        fit_sample_bytes=args.bpe_fit_mb * 1_000_000,
        eos_id=EOS_TOKEN_ID,
        allow_python_fallback=args.dry_run,
    )
    clean_lens = bpe_clean.token_byte_lens()
    clean_fr_ids_list = bpe_clean.encode_docs(clean_fr_docs, eos_id=EOS_TOKEN_ID, bpe_dropout=0.0)
    val_clean_ids_list = bpe_clean.encode_docs(val_clean_docs, eos_id=EOS_TOKEN_ID, bpe_dropout=0.0)
    math_ids_list = bpe_clean.encode_docs(math_docs, eos_id=EOS_TOKEN_ID, bpe_dropout=0.0)
    code_ids_list = bpe_clean.encode_docs(code_docs, eos_id=EOS_TOKEN_ID, bpe_dropout=0.0)
    oc_ids_list = bpe_clean.encode_docs(opencode_docs, eos_id=EOS_TOKEN_ID, bpe_dropout=0.0)
    # Mesure la distribution de longueurs des traces OpenCode (troncature éventuelle > T=seq_len).
    oc_doc_lens: list[int] = []
    cur_len = 0
    for tid in oc_ids_list:
        cur_len += 1
        if tid == EOS_TOKEN_ID:
            oc_doc_lens.append(cur_len)
            cur_len = 0
    oc_lens_arr = np.array(oc_doc_lens if oc_doc_lens else [0], dtype=np.int64)
    oc_len_stats: dict[str, object] = {
        "n_traces": len(oc_doc_lens),
        "p50": int(np.percentile(oc_lens_arr, 50)),
        "p90": int(np.percentile(oc_lens_arr, 90)),
        "max": int(oc_lens_arr.max()),
        "gt_seq_len_frac": round(float(np.mean(oc_lens_arr > seq_len)), 4),
    }

    # Phase 2 : 100 % de `clean_fr_docs` encodés une seule fois avec BPE-dropout (`0.08`).
    drop_ids_list = bpe_clean.encode_docs(
        clean_fr_docs, eos_id=EOS_TOKEN_ID, bpe_dropout=args.bpe_dropout, seed=args.seed + 101
    )

    # Vérification stricte de bijection UTF-8 + diversité effective du dropout.
    probe_doc = val_clean_docs[0][:1000]
    probe_canon = _tok_encode_text(bpe_clean, probe_doc)
    probe_drop = bpe_clean.encode_docs(
        [probe_doc], eos_id=EOS_TOKEN_ID, bpe_dropout=args.bpe_dropout, seed=args.seed + 7
    )[:-1]
    val_clean_raw_bytes = sum(len(d.encode("utf-8")) for d in val_clean_docs)
    if (
        bpe_clean.decode_ids(probe_canon) != probe_doc
        or bpe_clean.decode_ids(probe_drop) != probe_doc
        or abs(sum(clean_lens[t] for t in val_clean_ids_list) - val_clean_raw_bytes) != 0
    ):
        raise RuntimeError("Bijection UTF-8 rompue sur FastCurriculumBPE (canon ou dropout)")
    bpe_drop_diverse = probe_drop != probe_canon

    clean_fr_bytes = sum(len(d.encode("utf-8")) for d in clean_fr_docs)
    clean_bpt = float(clean_fr_bytes) / float(max(1, len(clean_fr_ids_list) - len(clean_fr_docs)))
    clean_dn_ids = torch.tensor(_tok_encode_text(bpe_clean, diabla_noisy_text), dtype=torch.long)
    clean_dm_ids = torch.tensor(_tok_encode_text(bpe_clean, diabla_norm_text), dtype=torch.long)

    clean_fr_t = torch.tensor(clean_fr_ids_list, dtype=torch.long)
    math_t = torch.tensor(math_ids_list, dtype=torch.long)
    code_t = torch.tensor(code_ids_list, dtype=torch.long)
    drop_t = torch.tensor(drop_ids_list, dtype=torch.long)
    oc_t = torch.tensor(oc_ids_list, dtype=torch.long)
    val_clean_t = torch.tensor(val_clean_ids_list, dtype=torch.long)

    print(
        f"[BPE CLEAN] backend={bpe_clean.backend} V={bpe_clean.vocab_size} "
        f"ratio={clean_bpt:.3f} B/tok fr_tok={len(clean_fr_ids_list):,} "
        f"math_tok={len(math_ids_list):,} code_tok={len(code_ids_list):,} "
        f"drop_tok={len(drop_ids_list):,} oc_tok={len(oc_ids_list):,} "
        f"drop_diverse={bpe_drop_diverse} fit+enc={time.perf_counter() - t_b2:.2f}s",
        flush=True,
    )

    arm_clean_rec, clean_state_cpu, clean_cfg = _train_arm(
        arm_name=ARM_CLEAN_CURR_OC,
        phase1_pools=((clean_fr_t, 0.80), (math_t, 0.10), (code_t, 0.10)),
        phase1_pool_names=("clean_fr", "math_think", "code_python"),
        phase2_pools=((clean_fr_t, 0.25), (drop_t, 0.25), (oc_t, 0.50)),
        phase2_pool_names=("clean_fr", "clean_fr_dropout", "opencode"),
        p1_budget_s=raw_wall_s,
        val_ids=val_clean_t,
        val_docs=val_clean_docs,
        diabla_pairs=diabla_pairs,
        diabla_noisy_ids=clean_dn_ids,
        diabla_norm_ids=clean_dm_ids,
        bpe=bpe_clean,
        tok_byte_lens=clean_lens,
        bytes_per_tok=clean_bpt,
        a_long_prompt=a_long_prompt,
        device=device,
        seed=args.seed,
        wall_budget_s=clean_wall_s,
        checkpoint_every_s=checkpoint_every_s,
        iso_eval_at_s=iso_eval_at_s,
        gstack_switch_frac_of_p1=args.gstack_switch_frac,
        max_steps=max_steps,
        eff_bsz=eff_bsz,
        micro_bsz=micro_bsz,
        grad_accum=grad_accum,
        seq_len=seq_len,
        eval_bsz=eval_bsz,
        use_compile=use_compile,
        small=small,
    )

    # Sauvegarde bf16 + tokenizer JSON pour usage local immédiat dans `opencode`.
    saved_ckpt: dict[str, object] = {}
    if args.save_ckpt:
        saved_ckpt = _save_bf16_checkpoint(
            state_cpu=clean_state_cpu,
            cfg=clean_cfg,
            arm_name=ARM_CLEAN_CURR_OC,
            bpe_vocab=bpe_clean.vocab_size,
            eos_token_id=bpe_clean.eos_id,
            val_bpc=_as_float(arm_clean_rec["val_bpc_ema_rms"]),
            seed=args.seed,
            wall_s=_as_float(arm_clean_rec["wall_s_excl_compile"]),
            ckpt_path=Path(args.ckpt_out),
            bpe_src_path=bpe_clean_cache,
            bpe_out_path=Path(args.bpe_out),
        )
        print(
            f"[CKPT SAVED] {saved_ckpt['ckpt_path']} ({saved_ckpt['ckpt_mb']} Mo) "
            f"+ {saved_ckpt['bpe_path']} ({saved_ckpt['bpe_kb']} Ko)",
            flush=True,
        )

    # Comparaisons propres : Bras 1 (240 s) vs Bras 2 iso-temps (240 s) vs Bras 2 final (360 s).
    raw_ckpts = arm_raw_rec["wall_checkpoints"]
    clean_ckpts = arm_clean_rec["wall_checkpoints"]
    assert isinstance(raw_ckpts, list) and isinstance(clean_ckpts, list)
    ttb = _compute_time_to_bpc_ratios(raw_ckpts, clean_ckpts)
    iso_snap = arm_clean_rec.get("iso_snapshot_240s")
    raw_final = arm_raw_rec["final_eval"]
    clean_final = arm_clean_rec["final_eval"]
    assert isinstance(raw_final, dict) and isinstance(clean_final, dict)
    raw_d = raw_final["diabla_p2"]
    clean_d = clean_final["diabla_p2"]
    assert isinstance(raw_d, dict) and isinstance(clean_d, dict)

    iso_delta_val_bpc: float | None = None
    iso_delta_diabla_bpc: float | None = None
    if isinstance(iso_snap, dict) and "val_bpc_ema_rms" in iso_snap:
        iso_delta_val_bpc = round(
            _as_float(iso_snap["val_bpc_ema_rms"]) - _as_float(raw_final["val_bpc_ema_rms"]), 4
        )
        iso_d = iso_snap.get("diabla_p2")
        if isinstance(iso_d, dict):
            iso_delta_diabla_bpc = round(
                _as_float(iso_d["noisy_bpc_ema_rms"]) - _as_float(raw_d["noisy_bpc_ema_rms"]), 4
            )

    comparisons: dict[str, object] = {
        "iso_240s_comparison_label": "clean_plus_math_code_vs_raw",
        "time_to_bpc_vs_raw": ttb,
        "iso_240s_delta_val_bpc_clean_minus_raw": iso_delta_val_bpc,
        "iso_240s_delta_diabla_noisy_clean_minus_raw": iso_delta_diabla_bpc,
        "final_360s_delta_val_bpc_vs_raw_240s": round(
            _as_float(clean_final["val_bpc_ema_rms"]) - _as_float(raw_final["val_bpc_ema_rms"]), 4
        ),
        "final_360s_delta_diabla_noisy_vs_raw_240s": round(
            _as_float(clean_d["noisy_bpc_ema_rms"]) - _as_float(raw_d["noisy_bpc_ema_rms"]), 4
        ),
    }

    report: dict[str, object] = {
        "meta": {
            "device": str(device),
            "gpu_name": gpu_name,
            "gpu_vram_gb": gpu_vram_gb,
            "seed": args.seed,
            "dry_run": args.dry_run,
            "compile": use_compile,
            "raw_wall_s": raw_wall_s,
            "clean_wall_s": clean_wall_s,
            "p1_aligned_budget_s": raw_wall_s,
            "phase1_frac_cli": args.phase1_frac,
            "checkpoint_every_s": checkpoint_every_s,
            "gstack_switch_frac_of_p1": args.gstack_switch_frac,
            "bpe_dropout": args.bpe_dropout,
            "bpe_dropout_diverse": bpe_drop_diverse,
            "bpe_dropout_deterministic": bpe_clean.backend == "python_fallback",
            "bpe_clean_backend": bpe_clean.backend,
            "bpe_vocab": bpe_clean.vocab_size,
            "opencode_token_len_stats": oc_len_stats,
            "seq_len": seq_len,
            "effective_batch_size": eff_bsz,
            "micro_batch_size": micro_bsz,
            "grad_accum": grad_accum,
            "diabla_pairs": len(diabla_pairs),
            "data_stats": data_stats,
            "saved_checkpoint": saved_ckpt,
            "total_wall_s": round(time.perf_counter() - t_all, 2),
        },
        "n0_gates": n0,
        "arms": {
            ARM_RAW: arm_raw_rec,
            ARM_CLEAN_CURR_OC: arm_clean_rec,
        },
        "comparisons": comparisons,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"\n[BENCH V3 DONE] {report['meta']['total_wall_s']}s -> {out_path}", flush=True)  # type: ignore[index]


if __name__ == "__main__":
    main()
