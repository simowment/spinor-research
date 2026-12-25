"""Banc GPU unifié v2 : Étape 0 (B0 assaini FineWeb-2 FR) + Proto 1 + Micro-bench + Proto 2.

Exécute en un seul run Colab L4/A100/H100 (`≤ 15 min` total, `seed=0`) :
  - **Données propres (`FineWeb-2 FR`)** : tranche `general_fr.txt[355 Mo:]` découpée sur
    frontières exactes de documents (`\\n\\n---\\n\\n`), `0` double-espace Wikipédia,
    train `~160 Mo` + val in-domain réservée `512 Ko` (`0` recouvrement SHA-256 vérifié),
    `DiaBLa P2` (`801` paires bruitées FR), `p5_clarification`.
  - **BPE `V=8192` rapide & mis en cache** : `FastCachedByteBPE` (`<eos>=0`, fit sur `16 Mo`
    de documents train-only, `encode_batch` multi-thread, cache JSON dans `data/cache/`),
    bijection UTF-8 vérifiée strictement (`bij_diff=0/0/0`).
  - **4 bras séquentiels × `150 s` mural utile (`10 min` GPU, `T=1024, d=512, L=8, d_ff=1856`)** :
      1. `B0_clean`  : `Proto1LanguageModel` nu (`use_engram=False, use_sc_cpc=False`)
      2. `B0_Gstack` : `0..35 %` en `L=4, T=256` puis `gstack_expand_model` → `L=8, T=1024`
      3. `B0_Engram` : `use_engram=True` seul + ablation *lazy-trunk* (`disable_engram=True`)
      4. `B0_ScCpc`  : `use_sc_cpc=True` seul (`λ=0.2, γ=0.875, W_excl=16, inv_temp=8.0`)
    Checkpoints `val_bpc(t)` toutes les `25 s` (ratio exact **temps-à-bpc-égal** vs `B0_clean`),
    `Δbpc_long = bpc[0:64] - bpc[512:1024]`, `DiaBLa P2`, `MFU %`, VRAM pic, générations `512`
    jetons (`A_sky`, `A_long`, `F_ignorance`, `H_typos`, `distinct-4`), et ≥ 1 vrai BON /
    ≥ 1 vrai MAUVAIS exemple brut par banc.
  - **Bonus `< 60 s` GPU** : `run_tangent_muon_microbench(device)` (FFN `r=64, 128` vs dense).
  - **Prototype 2 (`~2-3 min`)** : `run_proto2_n0()`, `run_closed_loop_active_benchmarks(seed)`,
    et `evaluate_lm_epistemic_suite(...)` sur le meilleur snapshot gelé de Proto 1.

Usage :
    uv run --project oracle python -u oracle/bench_v2_fast_active_gpu.py --n0-only
    uv run --project oracle python -u oracle/bench_v2_fast_active_gpu.py --dry-run
    uv run --project oracle python -u oracle/bench_v2_fast_active_gpu.py --device cuda
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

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
from oracle.fast_optim import FastEmaRmsReadout, FastMuonAdamW, clip_grad_norm_fast
from oracle.proto1_fast_latent import (
    Proto1Config,
    Proto1LanguageModel,
    derive_doc_ids_from_eos,
    gstack_expand_model,
    run_proto1_n0,
    run_tangent_muon_microbench,
)
from oracle.proto2_svgp_efe import (
    evaluate_lm_epistemic_suite,
    run_closed_loop_active_benchmarks,
    run_proto2_n0,
)

FR_RAW_PATH = ROOT / "data" / "train_multidomain" / "general_fr.txt"
FINEWEB_START_BYTE = 355_000_000
FINEWEB_DOC_SEP = b"\n\n---\n\n"
SLICE_TRAIN_PATH = ROOT / "data" / "cache" / "fineweb2_clean_train.txt"
SLICE_VAL_PATH = ROOT / "data" / "cache" / "fineweb2_clean_val.txt"
BPE_CACHE_PATH = ROOT / "data" / "cache" / "bpe_fineweb2_v8192.json"
P5_TRAIN_PATH = ROOT / "data" / "spec_suite" / "p5_clarification" / "scenarios_train.jsonl"
P5_EVAL_PATH = ROOT / "data" / "spec_suite" / "p5_clarification" / "scenarios_eval_hidden.jsonl"
DEFAULT_OUT = ROOT / "experiments" / "research" / "results" / "bench_v2_fast_active_gpu.json"

EOS_TOKEN_STR = "<eos>"
EOS_TOKEN_ID = 0

ARM_B0 = "B0_clean"
ARM_GSTACK = "B0_Gstack"
ARM_ENGRAM = "B0_Engram"
ARM_SCCPC = "B0_ScCpc"
ALL_ARMS: tuple[str, ...] = (ARM_B0, ARM_GSTACK, ARM_ENGRAM, ARM_SCCPC)

FIXED_PROMPTS: tuple[tuple[str, str, str], ...] = (
    ("A_sky", "A", "Pourquoi le ciel est bleu ? "),
    ("F_ignorance", "F", "Explique la théorie du flurblop de Martinez : "),
    ("H_typos", "H", "explik moa pk le ciel é bleu stp : "),
)


# ============================================================================
# 1. Chargement propre FineWeb-2 FR (0 double-espace, 0 recouvrement doc)
# ============================================================================


def _doc_sha256(doc_text: str) -> str:
    """Retourne l'empreinte SHA-256 normalisée d'un document pour vérifier 0 fuite train/val."""
    normalized = " ".join(doc_text.split()).encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()


def _decode_clean_docs(raw_docs: Sequence[bytes]) -> list[str]:
    """Décode des documents UTF-8 valides sans `U+FFFD` ni double espace horizontal."""
    docs: list[str] = []
    for raw in raw_docs:
        txt = raw.decode("utf-8", errors="replace").replace("\ufffd", "")
        txt = re.sub(r" {2,}", " ", txt).strip()
        if txt:
            docs.append(txt)
    return docs


def load_fineweb2_clean_split(
    *,
    train_mb: int,
    val_kb: int,
    raw_path: Path = FR_RAW_PATH,
    slice_train_path: Path = SLICE_TRAIN_PATH,
    slice_val_path: Path = SLICE_VAL_PATH,
    start_byte: int = FINEWEB_START_BYTE,
) -> tuple[list[str], list[str], dict[str, object]]:
    """Charge FineWeb-2 FR propre découpé sur frontières de documents (0 fuite train/val)."""
    if slice_train_path.exists() and slice_val_path.exists():
        tr_raw_bytes = slice_train_path.read_bytes()
        va_raw_bytes = slice_val_path.read_bytes()
        tr_docs = _decode_clean_docs(tr_raw_bytes.split(FINEWEB_DOC_SEP))
        va_docs = _decode_clean_docs(va_raw_bytes.split(FINEWEB_DOC_SEP))
        source_mode = "bundled_clean_slices"
    else:
        if not raw_path.exists():
            raise FileNotFoundError(
                f"Corpus FineWeb-2 FR introuvable ({slice_train_path} ni {raw_path})"
            )
        target_tr_bytes = train_mb * 1_000_000
        target_va_bytes = val_kb * 1024
        # Lecture bornée sur frontière : marge généreuse pour ne jamais couper le dernier doc.
        read_bytes = target_tr_bytes + target_va_bytes + 4_000_000
        with raw_path.open("rb") as fh:
            fh.seek(start_byte)
            chunk = fh.read(read_bytes)
        first_sep = chunk.find(FINEWEB_DOC_SEP)
        last_sep = chunk.rfind(FINEWEB_DOC_SEP)
        if first_sep < 0 or last_sep <= first_sep:
            raise ValueError(
                "Séparateur document FineWeb-2 FR introuvable dans la tranche demandée"
            )
        raw_docs = chunk[first_sep + len(FINEWEB_DOC_SEP) : last_sep].split(FINEWEB_DOC_SEP)

        tr_raw_list: list[bytes] = []
        tr_acc = 0
        idx = 0
        while idx < len(raw_docs):
            doc_b = raw_docs[idx].strip()
            idx += 1
            if not doc_b:
                continue
            if tr_raw_list and tr_acc + len(doc_b) + len(FINEWEB_DOC_SEP) > target_tr_bytes:
                idx -= 1
                break
            tr_raw_list.append(doc_b)
            tr_acc += len(doc_b) + len(FINEWEB_DOC_SEP)

        va_raw_list: list[bytes] = []
        va_acc = 0
        while idx < len(raw_docs):
            doc_b = raw_docs[idx].strip()
            idx += 1
            if not doc_b:
                continue
            va_raw_list.append(doc_b)
            va_acc += len(doc_b) + len(FINEWEB_DOC_SEP)
            if va_acc >= target_va_bytes:
                break

        tr_docs = _decode_clean_docs(tr_raw_list)
        va_docs = _decode_clean_docs(va_raw_list)
        source_mode = f"{raw_path.name}[{start_byte}:]"

    if not tr_docs or not va_docs:
        raise ValueError(f"Split FineWeb-2 FR vide : train={len(tr_docs)} docs, val={len(va_docs)}")

    tr_hashes = {_doc_sha256(d) for d in tr_docs}
    va_hashes = {_doc_sha256(d) for d in va_docs}
    overlap = len(tr_hashes & va_hashes)
    if overlap != 0:
        # Filtre strict côté val impossible en cas de vraie duplication source -> arrêt immédiat.
        raise RuntimeError(f"Fuite train/val détectée : {overlap} documents en recouvrement !")

    tr_bytes_total = sum(len(d.encode("utf-8")) for d in tr_docs)
    va_bytes_total = sum(len(d.encode("utf-8")) for d in va_docs)
    tr_double_sp = sum(d.count("  ") for d in tr_docs)
    va_double_sp = sum(d.count("  ") for d in va_docs)
    tr_fffd = sum(d.count("\ufffd") for d in tr_docs)
    va_fffd = sum(d.count("\ufffd") for d in va_docs)
    stats: dict[str, object] = {
        "source_mode": source_mode,
        "train_docs": len(tr_docs),
        "val_docs": len(va_docs),
        "train_bytes": tr_bytes_total,
        "val_bytes": va_bytes_total,
        "train_double_spaces": tr_double_sp,
        "val_double_spaces": va_double_sp,
        "train_fffd_count": tr_fffd,
        "val_fffd_count": va_fffd,
        "doc_sha256_overlap": overlap,
    }
    return tr_docs, va_docs, stats


def _extract_a_long_prompt(val_docs: Sequence[str], target_bytes: int = 240) -> str:
    """Extrait une amorce propre d'article FineWeb-2 FR val réservée pour juger la cohérence longue."""
    for doc in val_docs:
        raw = doc.strip().encode("utf-8")
        if len(raw) >= target_bytes + 64:
            cut = _slice_utf8_boundary(raw, target_bytes)
            text = raw[:cut].decode("utf-8")
            # Recule jusqu'à un espace pour ne pas couper le dernier mot.
            sp = text.rfind(" ")
            if sp > 80:
                text = text[:sp]
            return text.strip() + " "
    return "L'objectif principal de cette étude consiste à analyser "


# ============================================================================
# 2. Byte-Level BPE rapide, <eos>=0, mise en cache JSON & bijection UTF-8 exacte
# ============================================================================


def _bpe_fit_fingerprint(fit_docs: Sequence[str], vocab_size: int, eos_id: int) -> str:
    """Calcule une empreinte stable du jeu d'apprentissage BPE et de ses paramètres."""
    h = hashlib.sha256()
    h.update(f"v={vocab_size}|eos={eos_id}|n={len(fit_docs)}|".encode("ascii"))
    for doc in fit_docs[:64]:
        h.update(doc.encode("utf-8")[:512])
        h.update(b"\x00")
    total_b = sum(len(d.encode("utf-8")) for d in fit_docs)
    h.update(f"|bytes={total_b}".encode("ascii"))
    return h.hexdigest()


class FastCachedByteBPE:
    """Byte-Level BPE sans perte avec `<eos>=0`, fit sur sous-ensemble train et encodage parallèle."""

    def __init__(
        self,
        fit_docs: Sequence[str],
        *,
        vocab_size: int = 8192,
        cache_path: Path | None = None,
        allow_python_fallback: bool = False,
        fit_max_bytes: int = 16_000_000,
    ) -> None:
        self.eos_token_id = EOS_TOKEN_ID
        self._hf_tok: object | None = None
        self._merges: list[tuple[int, int, int]] = []
        self._id_to_bytes: list[bytes] = [b""] + [bytes([i]) for i in range(256)]
        self.loaded_from_cache = False

        # Sélectionne au plus `fit_max_bytes` sur les documents train fournis.
        bounded_docs: list[str] = []
        acc_b = 0
        for doc in fit_docs:
            b_len = len(doc.encode("utf-8"))
            if bounded_docs and acc_b + b_len > fit_max_bytes:
                break
            bounded_docs.append(doc)
            acc_b += b_len
        if not bounded_docs:
            raise ValueError("fit_docs vide pour FastCachedByteBPE")

        fingerprint = _bpe_fit_fingerprint(bounded_docs, vocab_size, self.eos_token_id)

        if importlib.util.find_spec("tokenizers") is not None:
            from tokenizers import Tokenizer
            from tokenizers.decoders import ByteLevel as ByteLevelDecoder
            from tokenizers.models import BPE
            from tokenizers.pre_tokenizers import ByteLevel
            from tokenizers.trainers import BpeTrainer

            if cache_path is not None and cache_path.exists():
                payload: object = json.loads(cache_path.read_text(encoding="utf-8"))
                if (
                    isinstance(payload, dict)
                    and isinstance(payload.get("meta"), dict)
                    and payload["meta"].get("backend") == "hf_tokenizers"
                    and payload["meta"].get("fingerprint") == fingerprint
                    and isinstance(payload.get("tokenizer_json"), str)
                ):
                    tok = Tokenizer.from_str(payload["tokenizer_json"])
                    if tok.token_to_id(EOS_TOKEN_STR) == self.eos_token_id:
                        self._hf_tok = tok
                        self.vocab_size = int(tok.get_vocab_size())
                        self.loaded_from_cache = True
                        return

            tok = Tokenizer(BPE())
            tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
            tok.decoder = ByteLevelDecoder()
            trainer = BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=2,
                initial_alphabet=ByteLevel.alphabet(),
                special_tokens=[EOS_TOKEN_STR],
            )
            tok.train_from_iterator(bounded_docs, trainer=trainer)
            eos_id = tok.token_to_id(EOS_TOKEN_STR)
            if eos_id != self.eos_token_id:
                raise RuntimeError(
                    f"ID inattendu pour {EOS_TOKEN_STR} : {eos_id} (attendu {self.eos_token_id})"
                )
            self._hf_tok = tok
            self.vocab_size = int(tok.get_vocab_size())
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_obj = {
                    "meta": {
                        "backend": "hf_tokenizers",
                        "fingerprint": fingerprint,
                        "vocab_size": self.vocab_size,
                        "eos_token_id": self.eos_token_id,
                        "fit_docs": len(bounded_docs),
                        "fit_bytes": acc_b,
                    },
                    "tokenizer_json": tok.to_str(),
                }
                cache_path.write_text(
                    json.dumps(cache_obj, ensure_ascii=False),
                    encoding="utf-8",
                )
            return

        if not allow_python_fallback:
            raise RuntimeError(
                "HuggingFace `tokenizers` requis hors --dry-run / --n0-only (zéro fallback V=320)."
            )

        # Fallback pur Python léger (ID 0 = <eos>, IDs 1..256 = octets bruts, 257.. = fusions).
        raw_fit = "\n".join(bounded_docs).encode("utf-8")[:30000]
        arr = [b + 1 for b in raw_fit]
        target_v = min(vocab_size, 320)
        for new_id in range(257, target_v):
            counts: dict[tuple[int, int], int] = {}
            for i in range(len(arr) - 1):
                pair = (arr[i], arr[i + 1])
                counts[pair] = counts.get(pair, 0) + 1
            if not counts:
                break
            best = max(counts.items(), key=lambda kv: kv[1])[0]
            if counts[best] < 3:
                break
            self._merges.append((best[0], best[1], new_id))
            self._id_to_bytes.append(self._id_to_bytes[best[0]] + self._id_to_bytes[best[1]])
            out_arr: list[int] = []
            i = 0
            while i < len(arr):
                if i + 1 < len(arr) and arr[i] == best[0] and arr[i + 1] == best[1]:
                    out_arr.append(new_id)
                    i += 2
                else:
                    out_arr.append(arr[i])
                    i += 1
            arr = out_arr
        self.vocab_size = len(self._id_to_bytes)

    def raw_token_byte_lens(self) -> list[int]:
        """Retourne la longueur exacte en octets bruts de chaque jeton (`<eos>=0` octet)."""
        hf_tok = self._hf_tok
        if hf_tok is not None:
            id_to_tok = hf_tok.id_to_token  # type: ignore[attr-defined]
            lens: list[int] = []
            for tid in range(self.vocab_size):
                if tid == self.eos_token_id:
                    lens.append(0)
                    continue
                tok_str = id_to_tok(tid)
                if not isinstance(tok_str, str):
                    raise TypeError(f"Jeton BPE introuvable pour id={tid}")
                lens.append(len(tok_str))
            return lens
        return [len(chunk) for chunk in self._id_to_bytes]

    def encode_text(self, text: str) -> list[int]:
        """Encode un texte UTF-8 en IDs BPE sans jeton `<eos>`."""
        if self._hf_tok is not None:
            enc = self._hf_tok.encode(text, add_special_tokens=False)  # type: ignore[attr-defined]
            return [int(i) for i in enc.ids]
        arr = [b + 1 for b in text.encode("utf-8")]
        for a, b, nid in self._merges:
            nxt: list[int] = []
            i = 0
            while i < len(arr):
                if i + 1 < len(arr) and arr[i] == a and arr[i + 1] == b:
                    nxt.append(nid)
                    i += 2
                else:
                    nxt.append(arr[i])
                    i += 1
            arr = nxt
        return arr

    def encode_batch(self, texts: Sequence[str], *, batch_size: int = 1024) -> list[list[int]]:
        """Encode un lot de documents en parallèle (Rust multi-thread si HF disponible)."""
        if self._hf_tok is not None:
            out: list[list[int]] = []
            for start in range(0, len(texts), batch_size):
                chunk = list(texts[start : start + batch_size])
                encs = self._hf_tok.encode_batch(chunk, add_special_tokens=False)  # type: ignore[attr-defined]
                out.extend([int(i) for i in enc.ids] for enc in encs)
            return out
        return [self.encode_text(t) for t in texts]

    def encode_docs_with_eos(self, docs: Sequence[str]) -> tuple[list[int], int]:
        """Encode une séquence de documents séparés par `<eos>` (`0`) et retourne `(ids, raw_bytes)`."""
        encoded_docs = self.encode_batch(docs)
        flat: list[int] = []
        raw_bytes = 0
        for doc, ids in zip(docs, encoded_docs, strict=True):
            flat.extend(ids)
            flat.append(self.eos_token_id)
            raw_bytes += len(doc.encode("utf-8"))
        return flat, raw_bytes

    def decode_ids(self, ids: Sequence[int]) -> str:
        """Décode une liste d'IDs BPE en ignorant les séparateurs `<eos>` pour préserver la bijection."""
        clean_ids = [int(i) for i in ids if int(i) != self.eos_token_id]
        if self._hf_tok is not None:
            s: str = str(self._hf_tok.decode(clean_ids, skip_special_tokens=True))  # type: ignore[attr-defined]
            return s
        return b"".join(self._id_to_bytes[i] for i in clean_ids).decode("utf-8", errors="replace")


# ============================================================================
# 3. Configurations des 4 bras & helpers d'évaluation
# ============================================================================


def _build_arm_cfg(
    arm_name: str,
    *,
    vocab_size: int,
    small: bool,
    n_layers_override: int | None = None,
    max_seq_len: int = 1024,
) -> Proto1Config:
    """Construit la configuration `Proto1Config` exacte pour un bras donné."""
    if small:
        d_model = 64
        n_layers = n_layers_override if n_layers_override is not None else 4
        n_heads = 2
        d_ff = 128
        engram_table_size = 512
        engram_dim = 16
        seq_cap = min(max_seq_len, 128)
    else:
        d_model = 512
        n_layers = n_layers_override if n_layers_override is not None else 8
        n_heads = 8
        d_ff = 1856
        engram_table_size = 65536
        engram_dim = 64
        seq_cap = max_seq_len

    use_engram = arm_name == ARM_ENGRAM
    use_sc_cpc = arm_name == ARM_SCCPC
    return Proto1Config(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        max_seq_len=seq_cap,
        eos_token_id=EOS_TOKEN_ID,
        use_engram=use_engram,
        engram_table_size=engram_table_size,
        engram_dim=engram_dim,
        use_sc_cpc=use_sc_cpc,
        sc_cpc_weight=0.2,
        sc_cpc_gamma=0.875,
        sc_cpc_neg_intra=16 if small else 64,
        sc_cpc_excl_win=4 if small else 16,
        sc_cpc_inv_temp=8.0,
    )


def _resolve_batch_layout(
    *,
    gpu_vram_gb: float,
    small: bool,
    micro_bsz_override: int | None,
    eff_bsz_override: int | None,
) -> tuple[int, int, int]:
    """Retourne `(eff_bsz, micro_bsz, grad_accum)` pour saturer la VRAM L4/A100 à `T=1024`."""
    if small:
        return 2, 2, 1
    if eff_bsz_override is not None and micro_bsz_override is not None:
        if eff_bsz_override % micro_bsz_override != 0:
            raise ValueError(
                f"eff_bsz ({eff_bsz_override}) doit être multiple de micro_bsz ({micro_bsz_override})"
            )
        return eff_bsz_override, micro_bsz_override, eff_bsz_override // micro_bsz_override
    eff_bsz = eff_bsz_override if eff_bsz_override is not None else 64
    if micro_bsz_override is not None:
        micro_bsz = micro_bsz_override
    elif gpu_vram_gb >= 60.0:
        micro_bsz = min(eff_bsz, 64)
    elif gpu_vram_gb >= 22.0:
        micro_bsz = min(eff_bsz, 32)
    elif gpu_vram_gb >= 14.0:
        micro_bsz = min(eff_bsz, 16)
    else:
        micro_bsz = min(eff_bsz, 8)
    while eff_bsz % micro_bsz != 0 and micro_bsz > 1:
        micro_bsz //= 2
    return eff_bsz, micro_bsz, eff_bsz // micro_bsz


def _estimate_step_flops(cfg: Proto1Config, bsz: int, seq_len: int) -> float:
    """Estime les FLOPs avant+arrière (`6N + 12*B*T^2*d`) d'un pas `Proto1LanguageModel`."""
    proj_per_blk = 4 * cfg.d_model * cfg.d_model + 3 * cfg.d_model * cfg.d_ff
    blk_f = float(6 * proj_per_blk * bsz * seq_len + 12 * bsz * seq_len * seq_len * cfg.d_model)
    head_f = float(6 * cfg.d_model * cfg.vocab_size * bsz * seq_len)
    return float(cfg.n_layers) * blk_f + head_f


def _compute_generation_diversity(gen_ids: Sequence[int]) -> dict[str, float]:
    """Calcule `distinct_1`, `distinct_2`, `distinct_4` et `rep_4_rate` sur les jetons générés."""
    n = len(gen_ids)
    out: dict[str, float] = {}
    for k in (1, 2, 4):
        if n < k:
            out[f"distinct_{k}"] = 1.0 if n > 0 else 0.0
        else:
            total = n - k + 1
            uniq = len({tuple(gen_ids[i : i + k]) for i in range(total)})
            out[f"distinct_{k}"] = round(float(uniq) / float(total), 4)
    out["rep_4_rate"] = round(1.0 - out["distinct_4"], 4)
    return out


def _interpolate_time_at_bpc(
    checkpoints: Sequence[dict[str, float | str]],
    target_bpc: float,
    key: str = "val_bpc_ema_rms",
    time_key: str = "wall_s",
) -> float | None:
    """Interpole le premier temps `time_key` où la courbe atteint `<= target_bpc` (None si jamais)."""
    if not checkpoints:
        return None
    prev_t: float | None = None
    prev_b: float | None = None
    for ck in checkpoints:
        t = _as_float(ck[time_key])
        b = _as_float(ck[key])
        if b <= target_bpc:
            if prev_t is None or prev_b is None or abs(prev_b - b) < 1e-12:
                return round(t, 2)
            frac = (prev_b - target_bpc) / (prev_b - b)
            frac = min(1.0, max(0.0, frac))
            return round(prev_t + frac * (t - prev_t), 2)
        prev_t = t
        prev_b = b
    return None


def _compute_time_to_bpc_single(
    b0_ckpts: Sequence[dict[str, float | str]],
    arm_ckpts: Sequence[dict[str, float | str]],
    *,
    time_key: str,
) -> dict[str, object]:
    """Calcule les ratios temps-à-bpc-égal sur l'horloge `time_key`."""
    if not b0_ckpts or not arm_ckpts:
        return {"speedup_at_b0_final": None, "speedup_at_arm_final": None}
    b0_final_bpc = _as_float(b0_ckpts[-1]["val_bpc_ema_rms"])
    b0_final_t = _as_float(b0_ckpts[-1][time_key])
    arm_final_bpc = _as_float(arm_ckpts[-1]["val_bpc_ema_rms"])
    arm_final_t = _as_float(arm_ckpts[-1][time_key])

    t_arm_at_b0_final = _interpolate_time_at_bpc(arm_ckpts, b0_final_bpc, time_key=time_key)
    t_b0_at_arm_final = _interpolate_time_at_bpc(b0_ckpts, arm_final_bpc, time_key=time_key)

    speedup_at_b0_final = (
        round(b0_final_t / max(t_arm_at_b0_final, 1e-6), 4)
        if t_arm_at_b0_final is not None
        else None
    )
    speedup_at_arm_final = (
        round(t_b0_at_arm_final / max(arm_final_t, 1e-6), 4)
        if t_b0_at_arm_final is not None
        else None
    )
    best_ratio = speedup_at_b0_final if speedup_at_b0_final is not None else speedup_at_arm_final
    return {
        "b0_final_bpc": round(b0_final_bpc, 4),
        "b0_final_wall_s": round(b0_final_t, 2),
        "arm_final_bpc": round(arm_final_bpc, 4),
        "arm_final_wall_s": round(arm_final_t, 2),
        "arm_wall_s_at_b0_final_bpc": t_arm_at_b0_final,
        "b0_wall_s_at_arm_final_bpc": t_b0_at_arm_final,
        "speedup_at_b0_final": speedup_at_b0_final,
        "speedup_at_arm_final": speedup_at_arm_final,
        "best_time_to_bpc_ratio": best_ratio,
    }


def _compute_time_to_bpc_ratios(
    b0_ckpts: Sequence[dict[str, float | str]],
    arm_ckpts: Sequence[dict[str, float | str]],
) -> dict[str, object]:
    """Calcule les ratios **temps-à-bpc-égal** hors et avec temps de compilation."""
    excl = _compute_time_to_bpc_single(b0_ckpts, arm_ckpts, time_key="wall_s")
    has_incl = bool(
        b0_ckpts
        and arm_ckpts
        and "wall_s_incl_compile" in b0_ckpts[0]
        and "wall_s_incl_compile" in arm_ckpts[0]
    )
    if has_incl:
        excl["time_to_bpc_incl_compile"] = _compute_time_to_bpc_single(
            b0_ckpts, arm_ckpts, time_key="wall_s_incl_compile"
        )
    return excl


@torch.no_grad()
def eval_proto1_sliding(
    model: nn.Module,
    ids_cpu: Tensor,
    *,
    seq_len: int,
    device: torch.device,
    eval_bsz: int,
    tok_byte_lens: Sequence[int],
    disable_engram: bool = False,
    compute_position_buckets: bool = False,
) -> dict[str, object]:
    """Évalue `val_bpc` UTF-8 exact (couverture `100 %`) et optionnellement `Δbpc_long` (`[0:64]` vs `[512:1024]`)."""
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
            logits, _ = unwrapped.forward_logits_and_hidden(x_b, disable_engram=disable_engram)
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
        # Fenêtres non chevauchantes de longueur exacte `seq_len` pour mesurer `[0:64]` vs `[512:1024]`.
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
                logits, _ = unwrapped.forward_logits_and_hidden(x_b, disable_engram=disable_engram)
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
        res["bucket_short_end"] = short_end
        res["bucket_long_start"] = long_start
    return res


@torch.no_grad()
def _generate_long_suite(
    model: Proto1LanguageModel,
    bpe: FastCachedByteBPE,
    a_long_prompt: str,
    *,
    device: torch.device,
    max_new_tokens_a: int,
    max_new_tokens_fh: int,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> dict[str, object]:
    """Génère `512` jetons (`A_sky`, `A_long`) et `256` jetons (`F_ignorance`, `H_typos`)."""
    model.eval()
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
        p_ids = bpe.encode_text(prompt)
        if not p_ids:
            continue
        p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        torch.manual_seed(123)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(123)
        out_t = model.generate(
            p_t,
            max_new_tokens=max_new,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=bpe.eos_token_id,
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
                "generated_raw": bpe.decode_ids(gen_ids),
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
def _collect_doc_good_bad_samples(
    model: Proto1LanguageModel,
    docs: Sequence[str],
    bpe: FastCachedByteBPE,
    tok_byte_lens: Sequence[int],
    *,
    device: torch.device,
    gen_tokens: int,
    max_checked: int = 8,
) -> dict[str, object]:
    """Extrait ≥ 1 vrai BON et ≥ 1 vrai MAUVAIS exemple brut de continuation UTF-8."""
    model.eval()
    amp_on = device.type == "cuda"
    vocab_sz = model.cfg.vocab_size
    max_ctx = model.cfg.max_seq_len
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
        p_ids = bpe.encode_text(prompt_str)
        t_ids = bpe.encode_text(expected_str)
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
            eos_token_id=bpe.eos_token_id,
        )
        gen_ids = [int(i) for i in gen_out[0, p_len:].cpu().tolist()]
        scored.append(
            {
                "prompt": prompt_str,
                "expected": expected_str,
                "generated_raw": bpe.decode_ids(gen_ids),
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
def _collect_diabla_good_bad_samples(
    model: Proto1LanguageModel,
    diabla_pairs: Sequence[tuple[str, str]],
    bpe: FastCachedByteBPE,
    tok_byte_lens: Sequence[int],
    *,
    device: torch.device,
    max_checked: int = 16,
) -> dict[str, object]:
    """Extrait ≥ 1 vrai BON et ≥ 1 vrai MAUVAIS exemple brut `DiaBLa P2` (bruité FR)."""
    model.eval()
    amp_on = device.type == "cuda"
    vocab_sz = model.cfg.vocab_size
    max_ctx = model.cfg.max_seq_len
    tok_len_t = torch.tensor(tok_byte_lens, dtype=torch.long)
    scored: list[dict[str, object]] = []
    for orig, norm in diabla_pairs[:max_checked]:
        ids = bpe.encode_text(orig)[:max_ctx]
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


# ============================================================================
# 4. Boucle d'entraînement uniforme (4 bras, Gstack 0..35%, checkpoints 25 s)
# ============================================================================


LossStepFn = Callable[[Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]]


def _build_loss_step_fn(
    model: Proto1LanguageModel, *, use_compile: bool, device: torch.device
) -> LossStepFn:
    """Construit la fonction de perte compilée (0 *graph break*, `forward_loss_tensors`)."""

    def _loss_fn(x: Tensor, y: Tensor, doc_ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return model.forward_loss_tensors(x, y, doc_ids=doc_ids)

    if use_compile and device.type == "cuda":
        return torch.compile(_loss_fn)
    return _loss_fn


def _count_model_params_breakdown(model: nn.Module) -> dict[str, int]:
    """Décompose les paramètres uniques en tronc, table Engram et tête SC-CPC."""
    n_engram = 0
    n_sc_cpc = 0
    n_trunk = 0
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        cnt = int(p.numel())
        if name.startswith("engram.") or ".engram." in name:
            n_engram += cnt
        elif name.startswith("sc_cpc.") or ".sc_cpc." in name:
            n_sc_cpc += cnt
        else:
            n_trunk += cnt
    return {
        "n_params_trunk": n_trunk,
        "n_params_engram_table": n_engram,
        "n_params_sc_cpc_head": n_sc_cpc,
        "n_params_total": n_trunk + n_engram + n_sc_cpc,
    }


def _param_name_map(model: nn.Module) -> dict[int, str]:
    """Associe chaque `id(param)` à son nom canonique unique (compatible poids liés)."""
    out: dict[int, str] = {}
    for name, p in model.named_parameters():
        out.setdefault(id(p), name)
    return out


def _gstack_source_name(new_name: str, half_layers: int) -> str:
    """Retourne le nom paramètre source dans le modèle `L/2` pour un paramètre `L`."""
    if new_name.startswith("blocks."):
        parts = new_name.split(".", 2)
        if len(parts) == 3 and parts[1].isdigit():
            idx = int(parts[1])
            if idx >= half_layers:
                return f"blocks.{idx - half_layers}.{parts[2]}"
    return new_name


def _snapshot_gstack_state_cpu(
    model: nn.Module, opt: FastMuonAdamW, ema_ro: FastEmaRmsReadout
) -> dict[str, object]:
    """Capture sur CPU les états Muon, AdamW et EMA avant expansion `Gstack`."""
    name_by_id = _param_name_map(model)
    muon_bufs: dict[str, Tensor] = {}
    for bucket in opt.buckets:
        for idx, p in enumerate(bucket.params):
            pname = name_by_id.get(id(p))
            if pname is not None:
                muon_bufs[pname] = bucket.bufs[idx].detach().cpu().clone()

    adam_states: dict[str, dict[str, object]] = {}
    for p, st in opt.adam.state.items():
        if not isinstance(st, dict):
            continue
        pname = name_by_id.get(id(p))
        if pname is None:
            continue
        cloned: dict[str, object] = {}
        for k, v in st.items():
            cloned[k] = v.detach().cpu().clone() if isinstance(v, Tensor) else v
        adam_states[pname] = cloned

    ema_params: dict[str, Tensor] = {}
    ema_rms_sq: dict[str, Tensor | None] = {}
    if ema_ro.initialized:
        for p, ep, rsq in zip(ema_ro._params, ema_ro.ema_params, ema_ro.rms_sq, strict=True):
            pname = name_by_id.get(id(p))
            if pname is not None:
                ema_params[pname] = ep.detach().cpu().clone()
                ema_rms_sq[pname] = rsq.detach().cpu().clone() if rsq is not None else None

    return {
        "muon_bufs": muon_bufs,
        "adam_states": adam_states,
        "lr_scale": opt._lr_scale,
        "ema_initialized": ema_ro.initialized,
        "ema_params": ema_params,
        "ema_rms_sq": ema_rms_sq,
    }


@torch.no_grad()
def _restore_gstack_state(
    snap: dict[str, object],
    new_model: nn.Module,
    new_opt: FastMuonAdamW,
    new_ema: FastEmaRmsReadout,
    *,
    half_layers: int,
    device: torch.device,
) -> None:
    """Migre exactement Muon, AdamW et EMA vers le modèle étendu `L/2 -> L`."""
    name_by_id = _param_name_map(new_model)
    muon_src = snap["muon_bufs"]
    adam_src = snap["adam_states"]
    ema_params_src = snap["ema_params"]
    ema_rms_src = snap["ema_rms_sq"]
    assert isinstance(muon_src, dict) and isinstance(adam_src, dict)
    assert isinstance(ema_params_src, dict) and isinstance(ema_rms_src, dict)

    for bucket in new_opt.buckets:
        for idx, p in enumerate(bucket.params):
            new_name = name_by_id.get(id(p))
            if new_name is None:
                continue
            src_name = _gstack_source_name(new_name, half_layers)
            saved_buf = muon_src.get(src_name)
            if isinstance(saved_buf, Tensor):
                bucket.bufs[idx].copy_(saved_buf.to(device=device, dtype=bucket.bufs.dtype))

    new_opt.adam.state.clear()
    for pg in new_opt.adam.param_groups:
        step_dev = device if bool(pg.get("fused", False)) else torch.device("cpu")
        for p in pg["params"]:
            new_name = name_by_id.get(id(p))
            if new_name is None:
                continue
            src_name = _gstack_source_name(new_name, half_layers)
            saved_st = adam_src.get(src_name)
            if not isinstance(saved_st, dict):
                continue
            restored_st: dict[str, object] = {}
            for k, v in saved_st.items():
                if isinstance(v, Tensor):
                    if k == "step":
                        restored_st[k] = v.to(device=step_dev).clone()
                    else:
                        restored_st[k] = v.to(device=device, dtype=p.dtype).clone()
                else:
                    restored_st[k] = v
            new_opt.adam.state[p] = restored_st

    lr_scale = snap["lr_scale"]
    if isinstance(lr_scale, float):
        new_opt.set_lr_scale(lr_scale)

    if bool(snap["ema_initialized"]):
        new_ema.ema_params = []
        new_ema.rms_sq = []
        for p in new_ema._params:
            new_name = name_by_id.get(id(p))
            src_name = _gstack_source_name(new_name, half_layers) if new_name is not None else ""
            ep = ema_params_src.get(src_name)
            rsq = ema_rms_src.get(src_name)
            if isinstance(ep, Tensor):
                new_ema.ema_params.append(ep.to(device=device, dtype=torch.float32).clone())
            else:
                new_ema.ema_params.append(p.detach().float().clone())
            if isinstance(rsq, Tensor):
                new_ema.rms_sq.append(rsq.to(device=device, dtype=torch.float32).clone())
            elif p.ndim == 2:
                new_ema.rms_sq.append(p.detach().float().pow(2).sum(dim=1, keepdim=True))
            else:
                new_ema.rms_sq.append(None)
        new_ema._rms_sq_2d = [
            rsq for i in new_ema._idx_2d if (rsq := new_ema.rms_sq[i]) is not None
        ]
        new_ema.initialized = True


def _eval_checkpoint(
    *,
    model: Proto1LanguageModel,
    ema_ro: FastEmaRmsReadout,
    val_ids: Tensor,
    full_seq_len: int,
    device: torch.device,
    eval_bsz: int,
    tok_byte_lens: Sequence[int],
    eval_targets_s: Sequence[float],
    next_eval_idx: int,
    wall_checkpoints: list[dict[str, float | str]],
    cur_elapsed: float,
    compile_s_so_far: float,
    cur_step: int,
    cur_phase: int,
) -> tuple[float, int]:
    """Évalue un checkpoint `raw` + `ema_rms` à `full_seq_len` hors horloge d'entraînement."""
    t_p0 = time.perf_counter()
    ev_raw = eval_proto1_sliding(
        model,
        val_ids,
        seq_len=full_seq_len,
        device=device,
        eval_bsz=eval_bsz,
        tok_byte_lens=tok_byte_lens,
    )
    stash = ema_ro.apply_and_stash()
    ev_ema = eval_proto1_sliding(
        model,
        val_ids,
        seq_len=full_seq_len,
        device=device,
        eval_bsz=eval_bsz,
        tok_byte_lens=tok_byte_lens,
    )
    ema_ro.restore(stash)
    model.train()
    while next_eval_idx < len(eval_targets_s) and cur_elapsed >= eval_targets_s[next_eval_idx]:
        wall_checkpoints.append(
            {
                "target_wall_s": round(eval_targets_s[next_eval_idx], 1),
                "wall_s": round(cur_elapsed, 2),
                "wall_s_incl_compile": round(cur_elapsed + compile_s_so_far, 2),
                "step": float(cur_step),
                "phase": f"P{cur_phase}",
                "eval_seq_len": float(full_seq_len),
                "val_bpc_raw": _as_float(ev_raw["val_bpc"]),
                "val_bpc_ema_rms": _as_float(ev_ema["val_bpc"]),
            }
        )
        next_eval_idx += 1
    _sync(device)
    return time.perf_counter() - t_p0, next_eval_idx


def _train_compile_warmup(
    *,
    model: Proto1LanguageModel,
    loss_step_fn: LossStepFn,
    opt: FastMuonAdamW,
    ema_ro: FastEmaRmsReadout,
    train_ids: Tensor,
    micro_bsz: int,
    grad_accum: int,
    seq_len: int,
    device: torch.device,
    seed: int,
) -> float:
    """Pré-compile `loss_step_fn` sur 2 pas puis restaure strictement poids, optimiseur et EMA."""
    t_c0 = time.perf_counter()
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    max_start = max(1, int(train_ids.numel()) - seq_len - 2)
    warm_rng = np.random.default_rng(seed * 1009 + 1)
    model.train()
    for _ in range(2):
        opt.zero_grad()
        for _ in range(grad_accum):
            starts = warm_rng.integers(0, max_start, size=micro_bsz)
            idx_mat = starts[:, None] + np.arange(seq_len + 1)[None, :]
            blk = train_ids[torch.from_numpy(idx_mat)].to(device, non_blocking=True)
            xb, yb = blk[:, :-1], blk[:, 1:]
            doc_ids = derive_doc_ids_from_eos(xb, model.cfg.eos_token_id)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss_w, _, _ = loss_step_fn(xb, yb, doc_ids)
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
    del init_state
    _seed_all(seed)
    _sync(device)
    return time.perf_counter() - t_c0


def _train_and_eval_arm(
    *,
    arm_name: str,
    train_ids: Tensor,
    val_ids: Tensor,
    val_docs: Sequence[str],
    diabla_pairs: Sequence[tuple[str, str]],
    diabla_noisy_ids: Tensor,
    diabla_norm_ids: Tensor,
    bpe: FastCachedByteBPE,
    tok_byte_lens: Sequence[int],
    bytes_per_tok: float,
    a_long_prompt: str,
    device: torch.device,
    seed: int,
    wall_budget_s: float,
    checkpoint_every_s: float,
    gstack_switch_frac: float,
    max_steps: int,
    eff_bsz: int,
    micro_bsz: int,
    grad_accum: int,
    seq_len: int,
    eval_bsz: int,
    use_compile: bool,
    small: bool,
) -> tuple[dict[str, object], dict[str, Tensor], Proto1Config]:
    """Entraîne un des 4 bras, évalue toutes les métriques et renvoie le snapshot CPU `ema_rms`."""
    _seed_all(seed)
    if device.type == "cuda":
        gc.collect()
        torch._dynamo.reset()
        torch.cuda.empty_cache()

    is_gstack = arm_name == ARM_GSTACK
    cfg_full = _build_arm_cfg(arm_name, vocab_size=bpe.vocab_size, small=small, max_seq_len=seq_len)
    if is_gstack:
        half_layers = max(1, cfg_full.n_layers // 2)
        half_seq = max(16, seq_len // 4)
        cfg_cur = _build_arm_cfg(
            arm_name,
            vocab_size=bpe.vocab_size,
            small=small,
            n_layers_override=half_layers,
            max_seq_len=seq_len,
        )
        cur_seq_len = half_seq
        cur_micro_bsz = micro_bsz * 4
        phase = 1
    else:
        cfg_cur = cfg_full
        cur_seq_len = seq_len
        cur_micro_bsz = micro_bsz
        phase = 2

    model = Proto1LanguageModel(cfg_cur).to(device)
    init_breakdown = _count_model_params_breakdown(model)
    n_params_init = init_breakdown["n_params_total"]
    opt = FastMuonAdamW(model, lr_muon=0.02, lr_adam=3e-3, wd_muon=0.01, wd_adam=0.01)
    ema_ro = FastEmaRmsReadout(model, tau_ema=80.0, tau_rms=40.0)
    loss_step_fn = _build_loss_step_fn(model, use_compile=use_compile, device=device)

    def _sample_batch(
        gen: np.random.Generator, size: int, slen: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        m_start = int(train_ids.numel()) - slen - 2
        if m_start <= 0:
            raise ValueError(f"train_ids ({train_ids.numel()}) trop court pour seq_len={slen}")
        starts = gen.integers(0, m_start, size=size)
        idx_mat = starts[:, None] + np.arange(slen + 1)[None, :]
        blk = train_ids[torch.from_numpy(idx_mat)].to(device, non_blocking=True)
        xb, yb = blk[:, :-1], blk[:, 1:]
        return xb, yb, derive_doc_ids_from_eos(xb, cfg_full.eos_token_id)

    amp_on = device.type == "cuda"
    phase1_compile_s = 0.0
    phase2_compile_s = 0.0
    if use_compile and device.type == "cuda":
        phase1_compile_s = _train_compile_warmup(
            model=model,
            loss_step_fn=loss_step_fn,
            opt=opt,
            ema_ro=ema_ro,
            train_ids=train_ids,
            micro_bsz=cur_micro_bsz,
            grad_accum=grad_accum,
            seq_len=cur_seq_len,
            device=device,
            seed=seed,
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rng = np.random.default_rng(seed * 1009 + 7)
    switch_s = wall_budget_s * gstack_switch_frac
    eval_targets_s: list[float] = []
    if checkpoint_every_s > 0.0:
        t_ck = checkpoint_every_s
        while t_ck < wall_budget_s - 1e-3:
            eval_targets_s.append(round(t_ck, 2))
            t_ck += checkpoint_every_s
    next_eval_idx = 0
    wall_checkpoints: list[dict[str, float | str]] = []
    total_flops = 0.0
    tokens_seen = 0
    step = 0
    phase1_steps = 0
    phase2_steps = 0
    phase1_wall_s = 0.0
    last_ntp_loss = 0.0
    last_cpc_loss = 0.0

    _sync(device)
    t_start = time.perf_counter()
    elapsed = 0.0
    model.train()

    while step < max_steps:
        opt.zero_grad()
        ntp_acc = 0.0
        cpc_acc = 0.0
        for _ in range(grad_accum):
            xb, yb, doc_ids = _sample_batch(rng, cur_micro_bsz, cur_seq_len)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                loss, ntp_t, cpc_t = loss_step_fn(xb, yb, doc_ids)
                loss = loss / float(grad_accum)
            torch.autograd.backward(loss)
            ntp_acc += float(ntp_t.detach().item()) / float(grad_accum)
            cpc_acc += float(cpc_t.detach().item()) / float(grad_accum)
        clip_grad_norm_fast(model.parameters(), 1.0)
        opt.set_lr_scale(_wall_cosine_lr(time.perf_counter() - t_start, wall_budget_s))
        opt.step()
        ema_ro.update()
        step += 1
        last_ntp_loss = ntp_acc
        last_cpc_loss = cpc_acc
        cur_eff_bsz = cur_micro_bsz * grad_accum
        tokens_seen += cur_eff_bsz * cur_seq_len
        total_flops += _estimate_step_flops(model.cfg, cur_eff_bsz, cur_seq_len)
        if phase == 1:
            phase1_steps += 1
        else:
            phase2_steps += 1

        check_now = (step % 5 == 0) or (step == max_steps) or small
        if check_now:
            _sync(device)
            elapsed = time.perf_counter() - t_start
            if next_eval_idx < len(eval_targets_s) and elapsed >= eval_targets_s[next_eval_idx]:
                ck_s, next_eval_idx = _eval_checkpoint(
                    model=model,
                    ema_ro=ema_ro,
                    val_ids=val_ids,
                    full_seq_len=seq_len,
                    device=device,
                    eval_bsz=eval_bsz,
                    tok_byte_lens=tok_byte_lens,
                    eval_targets_s=eval_targets_s,
                    next_eval_idx=next_eval_idx,
                    wall_checkpoints=wall_checkpoints,
                    cur_elapsed=elapsed,
                    compile_s_so_far=phase1_compile_s + phase2_compile_s,
                    cur_step=step,
                    cur_phase=phase,
                )
                t_start += ck_s
                elapsed = time.perf_counter() - t_start

            should_expand = (
                is_gstack
                and phase == 1
                and (elapsed >= switch_s or (small and step == max(1, max_steps // 2)))
            )
            if should_expand:
                phase1_wall_s = elapsed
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
                        train_ids=train_ids,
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
                opt.set_lr_scale(_wall_cosine_lr(elapsed, wall_budget_s))
                phase = 2
                model.train()
                print(
                    f"  [{arm_name}] Gstack L{cfg_cur.n_layers}->L{cfg_full.n_layers} "
                    f"T{half_seq}->T{seq_len} at step={step} wall={phase1_wall_s:.2f}s "
                    f"(expand+compile={phase2_compile_s:.2f}s, state_migrated=True)",
                    flush=True,
                )
            elif elapsed >= wall_budget_s:
                break

    _sync(device)
    wall_s_excl_compile = time.perf_counter() - t_start
    wall_s_incl_compile = wall_s_excl_compile + phase1_compile_s + phase2_compile_s
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device)) / 1e9 if device.type == "cuda" else 0.0
    )
    final_breakdown = _count_model_params_breakdown(model)
    n_params_final = final_breakdown["n_params_total"]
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

    ev_final_raw = eval_proto1_sliding(
        model,
        val_ids,
        seq_len=seq_len,
        device=device,
        eval_bsz=eval_bsz,
        tok_byte_lens=tok_byte_lens,
        compute_position_buckets=False,
    )
    ema_ro.apply_and_stash()
    del ema_ro

    ev_final_ema = eval_proto1_sliding(
        model,
        val_ids,
        seq_len=seq_len,
        device=device,
        eval_bsz=eval_bsz,
        tok_byte_lens=tok_byte_lens,
        compute_position_buckets=True,
    )
    wall_checkpoints.append(
        {
            "target_wall_s": round(wall_budget_s, 1),
            "wall_s": round(wall_s_excl_compile, 2),
            "wall_s_incl_compile": round(wall_s_incl_compile, 2),
            "step": float(step),
            "phase": f"P{phase}",
            "eval_seq_len": float(seq_len),
            "val_bpc_raw": _as_float(ev_final_raw["val_bpc"]),
            "val_bpc_ema_rms": _as_float(ev_final_ema["val_bpc"]),
        }
    )

    ev_d_noisy = eval_proto1_sliding(
        model,
        diabla_noisy_ids,
        seq_len=seq_len,
        device=device,
        eval_bsz=eval_bsz,
        tok_byte_lens=tok_byte_lens,
    )
    ev_d_norm = eval_proto1_sliding(
        model,
        diabla_norm_ids,
        seq_len=seq_len,
        device=device,
        eval_bsz=eval_bsz,
        tok_byte_lens=tok_byte_lens,
    )
    noisy_bpc = _as_float(ev_d_noisy["val_bpc"])
    norm_bpc = _as_float(ev_d_norm["val_bpc"])
    diabla_p2: dict[str, object] = {
        "noisy_bpc_ema_rms": noisy_bpc,
        "norm_bpc_ema_rms": norm_bpc,
        "noise_delta_bpc": round(noisy_bpc - norm_bpc, 4),
        "noisy_utf8_bytes": ev_d_noisy["total_utf8_bytes_scored"],
        "norm_utf8_bytes": ev_d_norm["total_utf8_bytes_scored"],
        "samples": _collect_diabla_good_bad_samples(
            model,
            diabla_pairs,
            bpe,
            tok_byte_lens,
            device=device,
            max_checked=8 if small else 16,
        ),
    }

    engram_ablation: dict[str, object] = {}
    if arm_name == ARM_ENGRAM:
        ev_no_eng = eval_proto1_sliding(
            model,
            val_ids,
            seq_len=seq_len,
            device=device,
            eval_bsz=eval_bsz,
            tok_byte_lens=tok_byte_lens,
            disable_engram=True,
        )
        ev_d_no_eng = eval_proto1_sliding(
            model,
            diabla_noisy_ids,
            seq_len=seq_len,
            device=device,
            eval_bsz=eval_bsz,
            tok_byte_lens=tok_byte_lens,
            disable_engram=True,
        )
        bpc_on = _as_float(ev_final_ema["val_bpc"])
        bpc_off = _as_float(ev_no_eng["val_bpc"])
        engram_ablation = {
            "val_bpc_enabled": bpc_on,
            "val_bpc_disabled": bpc_off,
            "lazy_trunk_delta_bpc": round(bpc_off - bpc_on, 4),
            "diabla_noisy_bpc_disabled": _as_float(ev_d_no_eng["val_bpc"]),
        }

    long_gens = _generate_long_suite(
        model,
        bpe,
        a_long_prompt,
        device=device,
        max_new_tokens_a=24 if small else 512,
        max_new_tokens_fh=16 if small else 256,
    )
    doc_samples = _collect_doc_good_bad_samples(
        model,
        val_docs,
        bpe,
        tok_byte_lens,
        device=device,
        gen_tokens=16 if small else 64,
        max_checked=4 if small else 8,
    )

    print(
        f"  [{arm_name:10s}] params={n_params_final:,} steps={step:4d} "
        f"(P1={phase1_steps} P2={phase2_steps}) wall={wall_s_excl_compile:.1f}s "
        f"(comp={phase1_compile_s + phase2_compile_s:.1f}s) {ms_step:.2f}ms/st "
        f"{kb_s:.1f}Ko/s MFU={mfu_pct:.1f}% VRAM={peak_vram_gb:.2f}G "
        f"bpc={ev_final_ema['val_bpc']} dLong={ev_final_ema.get('delta_bpc_long')} "
        f"P2={noisy_bpc} d4={long_gens['mean_distinct_4']}",
        flush=True,
    )

    ema_cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    final_cfg = model.cfg

    # Hygiène VRAM inter-bras stricte.
    model = model.to("cpu")
    del model
    gc.collect()
    if device.type == "cuda":
        torch._dynamo.reset()
        torch.cuda.empty_cache()

    rec: dict[str, object] = {
        "arm": arm_name,
        "seed": seed,
        "n_params_init": n_params_init,
        "n_params_final": n_params_final,
        "n_params_trunk": final_breakdown["n_params_trunk"],
        "n_params_engram_table": final_breakdown["n_params_engram_table"],
        "n_params_sc_cpc_head": final_breakdown["n_params_sc_cpc_head"],
        "n_params_total": final_breakdown["n_params_total"],
        "effective_batch_size": eff_bsz,
        "micro_batch_size": micro_bsz,
        "grad_accum": grad_accum,
        "seq_len": seq_len,
        "bytes_per_token": round(bytes_per_tok, 4),
        "steps": step,
        "phase1_steps": phase1_steps,
        "phase2_steps": phase2_steps,
        "phase1_wall_s": round(phase1_wall_s, 2),
        "phase1_compile_s": round(phase1_compile_s, 2),
        "phase2_compile_s": round(phase2_compile_s, 2),
        "wall_s_excl_compile": round(wall_s_excl_compile, 2),
        "wall_s_incl_compile": round(wall_s_incl_compile, 2),
        "ms_per_step": round(ms_step, 2),
        "kb_per_s": round(kb_s, 1),
        "bytes_seen_mb": round(bytes_seen / 1e6, 2),
        "mfu_pct": round(mfu_pct, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "last_ntp_loss": round(last_ntp_loss, 4),
        "last_cpc_loss": round(last_cpc_loss, 4),
        "val_bpc_raw": ev_final_raw["val_bpc"],
        "val_bpc_ema_rms": ev_final_ema["val_bpc"],
        "bpc_0_64": ev_final_ema.get("bpc_0_64"),
        "bpc_512_1024": ev_final_ema.get("bpc_512_1024"),
        "delta_bpc_long": ev_final_ema.get("delta_bpc_long"),
        "val_utf8_bytes_scored": ev_final_ema["total_utf8_bytes_scored"],
        "wall_checkpoints": wall_checkpoints,
        "diabla_p2": diabla_p2,
        "engram_lazy_trunk_ablation": engram_ablation,
        "long_generations_512": long_gens,
        "val_samples": doc_samples,
    }
    return rec, ema_cpu_state, final_cfg


# ============================================================================
# 5. Portes N0 locales (0 fuite FineWeb-2, BPE <eos>=0, Proto 1, Proto 2)
# ============================================================================


def run_bench_v2_n0() -> dict[str, object]:
    """Vérifie toutes les portes N0 locales avant tout run GPU (`0` fuite, bijection, Proto 1+2)."""
    t0 = time.perf_counter()
    n0_p1 = run_proto1_n0()
    n0_p2 = run_proto2_n0()

    # Vérifie le découpage propre FineWeb-2 FR (`0` double-espace, `0` recouvrement SHA-256).
    tr_docs, va_docs, split_stats = load_fineweb2_clean_split(train_mb=2, val_kb=64)
    sample_docs = tr_docs[:20] + va_docs[:5]
    bpe = FastCachedByteBPE(
        tr_docs[:20],
        vocab_size=320,
        cache_path=None,
        allow_python_fallback=True,
    )
    tok_lens = bpe.raw_token_byte_lens()
    flat_ids, raw_b = bpe.encode_docs_with_eos(sample_docs)
    eos_count = sum(1 for tid in flat_ids if tid == EOS_TOKEN_ID)
    len_diff = abs(sum(tok_lens[tid] for tid in flat_ids) - raw_b)
    va_joined = "\n\n".join(va_docs[:3])
    va_ids = bpe.encode_text(va_joined)
    bij_ok = bpe.decode_ids(va_ids) == va_joined and len_diff == 0 and eos_count == len(sample_docs)

    diabla_pairs = load_diabla_noisy_pairs(max_pairs=None)
    p5_tr_ok = P5_TRAIN_PATH.exists()
    p5_ev_ok = P5_EVAL_PATH.exists()

    # Vérifie la migration exacte d'état Muon + AdamW + EMA lors de Gstack L/2 -> L.
    torch.manual_seed(13)
    cfg_h = _build_arm_cfg(ARM_GSTACK, vocab_size=128, small=True, n_layers_override=2)
    cfg_f = _build_arm_cfg(ARM_GSTACK, vocab_size=128, small=True, n_layers_override=4)
    m_h = Proto1LanguageModel(cfg_h)
    opt_h = FastMuonAdamW(m_h, lr_muon=0.02, lr_adam=3e-3, wd_muon=0.01, wd_adam=0.01)
    ema_h = FastEmaRmsReadout(m_h, tau_ema=80.0, tau_rms=40.0)
    x_m = torch.randint(1, 128, (2, 16))
    y_m = torch.randint(0, 128, (2, 16))
    loss_m, _, _ = m_h.forward_loss_tensors(x_m, y_m)
    torch.autograd.backward(loss_m)
    opt_h.step()
    ema_h.update()
    snap_m = _snapshot_gstack_state_cpu(m_h, opt_h, ema_h)
    m_f = gstack_expand_model(m_h, cfg_f)
    opt_f = FastMuonAdamW(m_f, lr_muon=0.02, lr_adam=3e-3, wd_muon=0.01, wd_adam=0.01)
    ema_f = FastEmaRmsReadout(m_f, tau_ema=80.0, tau_rms=40.0)
    _restore_gstack_state(snap_m, m_f, opt_f, ema_f, half_layers=2, device=torch.device("cpu"))
    emb_st_old = opt_h.adam.state[m_h.emb.weight]
    emb_st_new = opt_f.adam.state[m_f.emb.weight]
    gstack_mig_ok = (
        ema_f.initialized
        and len(ema_f.ema_params) == len(list(m_f.parameters()))
        and torch.equal(emb_st_old["step"], emb_st_new["step"])
        and torch.equal(emb_st_old["exp_avg"], emb_st_new["exp_avg"])
        and all(
            torch.equal(
                opt_f.buckets[0].bufs[i],
                opt_f.buckets[0].bufs[i + len(opt_h.buckets[0].params)],
            )
            for i in range(len(opt_h.buckets[0].params))
        )
    )

    # Vérifie l'interpolation temps-à-bpc-égal déterministe (hors et avec compile).
    t_b0: list[dict[str, float | str]] = [
        {"wall_s": 25.0, "wall_s_incl_compile": 40.0, "val_bpc_ema_rms": 2.0},
        {"wall_s": 50.0, "wall_s_incl_compile": 65.0, "val_bpc_ema_rms": 1.6},
    ]
    t_arm: list[dict[str, float | str]] = [
        {"wall_s": 25.0, "wall_s_incl_compile": 55.0, "val_bpc_ema_rms": 1.8},
        {"wall_s": 50.0, "wall_s_incl_compile": 80.0, "val_bpc_ema_rms": 1.4},
    ]
    ttb_test = _compute_time_to_bpc_ratios(t_b0, t_arm)
    incl_dict = ttb_test.get("time_to_bpc_incl_compile")
    ttb_ok = (
        ttb_test.get("speedup_at_b0_final") == round(50.0 / 37.5, 4)
        and isinstance(incl_dict, dict)
        and incl_dict.get("speedup_at_b0_final") == round(65.0 / 67.5, 4)
    )

    all_pass = (
        bool(n0_p1.get("all_pass", False))
        and bool(n0_p2.get("all_pass", False))
        and split_stats["doc_sha256_overlap"] == 0
        and split_stats["train_double_spaces"] == 0
        and split_stats["val_double_spaces"] == 0
        and split_stats["train_fffd_count"] == 0
        and split_stats["val_fffd_count"] == 0
        and bij_ok
        and bpe.eos_token_id == EOS_TOKEN_ID
        and len(diabla_pairs) >= 100
        and p5_tr_ok
        and p5_ev_ok
        and gstack_mig_ok
        and ttb_ok
    )
    return {
        "proto1_n0": n0_p1,
        "proto2_n0": n0_p2,
        "fineweb2_split_check": split_stats,
        "bpe_eos_token_id": bpe.eos_token_id,
        "bpe_eos_count_match": eos_count == len(sample_docs),
        "bpe_bijection_exact": bij_ok,
        "bpe_raw_lens_diff": len_diff,
        "diabla_pairs_available": len(diabla_pairs),
        "p5_files_present": p5_tr_ok and p5_ev_ok,
        "gstack_state_migration_ok": gstack_mig_ok,
        "time_to_bpc_interp_ok": ttb_ok,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "all_n0_pass": all_pass,
    }


def _build_train_token_chunks(tr_ids: Tensor, *, chunk_len: int, n_chunks: int) -> Tensor:
    """Construit un tenseur `[n_chunks, chunk_len]` équitablement espacé sur le train."""
    max_start = int(tr_ids.numel()) - chunk_len - 1
    if max_start <= 0:
        return tr_ids[:chunk_len].unsqueeze(0)
    starts = np.linspace(0, max_start, num=n_chunks, dtype=np.int64)
    return torch.stack([tr_ids[int(s) : int(s) + chunk_len] for s in starts], dim=0)


def main() -> None:
    """Point d'entrée CLI pour le banc GPU unifié v2 (`--n0-only`, `--dry-run`, ou CUDA)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n0-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-mb", type=int, default=160)
    parser.add_argument("--val-kb", type=int, default=512)
    parser.add_argument("--bpe-vocab", type=int, default=8192)
    parser.add_argument("--bpe-fit-mb", type=int, default=16)
    parser.add_argument("--bpe-cache", default=str(BPE_CACHE_PATH))
    parser.add_argument("--wall-s", type=float, default=150.0)
    parser.add_argument("--checkpoint-every-s", type=float, default=25.0)
    parser.add_argument("--gstack-switch-frac", type=float, default=0.35)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--eff-bsz", type=int, default=None)
    parser.add_argument("--micro-bsz", type=int, default=None)
    parser.add_argument("--compile", type=int, default=1)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    if not args.n0_only and not args.dry_run and importlib.util.find_spec("tokenizers") is None:
        raise RuntimeError(
            "HuggingFace `tokenizers` requis hors --dry-run / --n0-only (zéro fallback V=320)."
        )
    if not (0.0 < args.gstack_switch_frac < 1.0):
        raise ValueError(
            f"--gstack-switch-frac doit être dans (0, 1), reçu {args.gstack_switch_frac}"
        )

    n0 = run_bench_v2_n0()
    n0_p1 = n0["proto1_n0"]
    n0_p2 = n0["proto2_n0"]
    fw_chk = n0["fineweb2_split_check"]
    assert isinstance(n0_p1, dict) and isinstance(n0_p2, dict) and isinstance(fw_chk, dict)
    print(
        f"[BENCH V2 N0] all_pass={n0['all_n0_pass']} "
        f"p1={n0_p1.get('all_pass')} p2={n0_p2.get('all_pass')} "
        f"ov={fw_chk.get('doc_sha256_overlap')} "
        f"dbl_sp={fw_chk.get('train_double_spaces')}/{fw_chk.get('val_double_spaces')} "
        f"bij={n0['bpe_bijection_exact']} diabla={n0['diabla_pairs_available']} "
        f"elapsed={n0['elapsed_s']}s",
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
        wall_s = 10.0
        checkpoint_every_s = 5.0
        max_steps = 2
        train_mb = 1
        val_kb = 16
        seq_len = 64
        eval_bsz = 2
        bpe_vocab_req = min(args.bpe_vocab, 320)
        bpe_cache_path: Path | None = None
        diabla_pairs = load_diabla_noisy_pairs(max_pairs=24)
        tangent_steps = 2
        tangent_ranks: tuple[int, ...] = (16,)
        tangent_d, tangent_dff, tangent_layers, tangent_tok = 64, 128, 2, 128
    else:
        device = torch.device(args.device)
        small = False
        use_compile = bool(args.compile)
        wall_s = args.wall_s
        checkpoint_every_s = args.checkpoint_every_s
        max_steps = 200000
        train_mb = args.train_mb
        val_kb = args.val_kb
        seq_len = args.seq_len
        bpe_vocab_req = args.bpe_vocab
        bpe_cache_path = Path(args.bpe_cache) if args.bpe_cache else None
        diabla_pairs = load_diabla_noisy_pairs(max_pairs=None)
        tangent_steps = 25
        tangent_ranks = (64, 128)
        tangent_d, tangent_dff, tangent_layers, tangent_tok = 512, 1856, 8, 16384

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
        f"\n[BENCH V2 START] device={device} ({gpu_name}, {gpu_vram_gb} GB) seed={args.seed} "
        f"wall={wall_s}s/bras T={seq_len} eff_B={eff_bsz} (micro={micro_bsz}x{grad_accum})",
        flush=True,
    )

    # 1. Chargement FineWeb-2 FR propre (0 double-espace, 0 fuite train/val).
    tr_docs, va_docs, split_stats = load_fineweb2_clean_split(train_mb=train_mb, val_kb=val_kb)
    a_long_prompt = _extract_a_long_prompt(va_docs, target_bytes=240)
    diabla_noisy_text = "\n".join(o for o, _ in diabla_pairs)
    diabla_norm_text = "\n".join(n for _, n in diabla_pairs)

    # 2. BPE rapide (fit 16 Mo train-only, encode_batch parallèle, cache JSON, <eos>=0).
    t_bpe0 = time.perf_counter()
    bpe = FastCachedByteBPE(
        tr_docs,
        vocab_size=bpe_vocab_req,
        cache_path=bpe_cache_path,
        allow_python_fallback=args.dry_run,
        fit_max_bytes=args.bpe_fit_mb * 1_000_000,
    )
    tok_byte_lens = bpe.raw_token_byte_lens()
    tr_ids_list, tr_raw_bytes = bpe.encode_docs_with_eos(tr_docs)
    va_ids_list, va_raw_bytes = bpe.encode_docs_with_eos(va_docs)
    dn_ids_list = bpe.encode_text(diabla_noisy_text)
    dm_ids_list = bpe.encode_text(diabla_norm_text)

    va_joined_check = "\n".join(va_docs[:16])
    va_chk_ids = bpe.encode_text(va_joined_check)
    va_len_diff = abs(sum(tok_byte_lens[t] for t in va_ids_list) - va_raw_bytes)
    dn_len_diff = abs(
        sum(tok_byte_lens[t] for t in dn_ids_list) - len(diabla_noisy_text.encode("utf-8"))
    )
    dm_len_diff = abs(
        sum(tok_byte_lens[t] for t in dm_ids_list) - len(diabla_norm_text.encode("utf-8"))
    )
    if (
        bpe.decode_ids(va_chk_ids) != va_joined_check
        or bpe.decode_ids(dn_ids_list) != diabla_noisy_text
        or bpe.decode_ids(dm_ids_list) != diabla_norm_text
        or va_len_diff != 0
        or dn_len_diff != 0
        or dm_len_diff != 0
    ):
        raise RuntimeError(
            f"Bijection UTF-8 BPE rompue : len_diff=({va_len_diff}/{dn_len_diff}/{dm_len_diff})"
        )

    tr_text_tokens = max(1, len(tr_ids_list) - len(tr_docs))
    bytes_per_tok = float(tr_raw_bytes) / float(tr_text_tokens)
    bpe_fit_enc_s = round(time.perf_counter() - t_bpe0, 2)
    print(
        f"[BPE] V={bpe.vocab_size} eos={bpe.eos_token_id} cache={bpe.loaded_from_cache} "
        f"ratio={bytes_per_tok:.3f} B/tok tr_tok={len(tr_ids_list):,} va_tok={len(va_ids_list):,} "
        f"fit+enc={bpe_fit_enc_s}s bij_diff=0/0/0 diabla={len(diabla_pairs)}",
        flush=True,
    )

    tr_ids = torch.tensor(tr_ids_list, dtype=torch.long)
    va_ids = torch.tensor(va_ids_list, dtype=torch.long)
    dn_ids = torch.tensor(dn_ids_list, dtype=torch.long)
    dm_ids = torch.tensor(dm_ids_list, dtype=torch.long)

    # 3. 4 bras séquentiels (Proto 1).
    arms_report: dict[str, dict[str, object]] = {}
    best_arm_name = ""
    best_bpc = float("inf")
    best_state_cpu: dict[str, Tensor] | None = None
    best_cfg: Proto1Config | None = None

    for arm_name in ALL_ARMS:
        rec, state_cpu, arm_cfg = _train_and_eval_arm(
            arm_name=arm_name,
            train_ids=tr_ids,
            val_ids=va_ids,
            val_docs=va_docs,
            diabla_pairs=diabla_pairs,
            diabla_noisy_ids=dn_ids,
            diabla_norm_ids=dm_ids,
            bpe=bpe,
            tok_byte_lens=tok_byte_lens,
            bytes_per_tok=bytes_per_tok,
            a_long_prompt=a_long_prompt,
            device=device,
            seed=args.seed,
            wall_budget_s=wall_s,
            checkpoint_every_s=checkpoint_every_s,
            gstack_switch_frac=args.gstack_switch_frac,
            max_steps=max_steps,
            eff_bsz=eff_bsz,
            micro_bsz=micro_bsz,
            grad_accum=grad_accum,
            seq_len=seq_len,
            eval_bsz=eval_bsz,
            use_compile=use_compile,
            small=small,
        )
        arms_report[arm_name] = rec
        cur_bpc = _as_float(rec["val_bpc_ema_rms"])
        if cur_bpc < best_bpc:
            best_bpc = cur_bpc
            best_arm_name = arm_name
            best_state_cpu = state_cpu
            best_cfg = arm_cfg

    # Calcule les ratios exacts temps-à-bpc-égal et surcoût mural % vs B0_clean.
    b0_rec = arms_report[ARM_B0]
    b0_ckpts = b0_rec["wall_checkpoints"]
    assert isinstance(b0_ckpts, list)
    b0_ms_step = _as_float(b0_rec["ms_per_step"])
    comparisons: dict[str, object] = {}
    for arm_name in ALL_ARMS[1:]:
        a_rec = arms_report[arm_name]
        a_ckpts = a_rec["wall_checkpoints"]
        assert isinstance(a_ckpts, list)
        ttb = _compute_time_to_bpc_ratios(b0_ckpts, a_ckpts)
        a_ms_step = _as_float(a_rec["ms_per_step"])
        ttb["wall_overhead_pct_vs_b0_ms_step"] = round(
            (a_ms_step - b0_ms_step) / max(1e-6, b0_ms_step) * 100.0, 2
        )
        ttb["delta_val_bpc_vs_b0"] = round(
            _as_float(a_rec["val_bpc_ema_rms"]) - _as_float(b0_rec["val_bpc_ema_rms"]), 4
        )
        comparisons[arm_name] = ttb
        a_rec["vs_b0_clean"] = ttb

    # 4. Bonus micro-bench Tangent-Muon (< 60 s GPU).
    t_tm0 = time.perf_counter()
    tangent_bench = run_tangent_muon_microbench(
        device,
        d=tangent_d,
        d_ff=tangent_dff,
        n_layers=tangent_layers,
        batch_tokens=tangent_tok,
        ranks=tangent_ranks,
        steps=tangent_steps,
    )
    print(
        f"[TANGENT-MUON] elapsed={time.perf_counter() - t_tm0:.1f}s "
        f"algebra_pass={tangent_bench.get('algebra_pass')} "
        f"r64={tangent_bench.get('speedup_ffn_r64')} "
        f"r128={tangent_bench.get('speedup_ffn_r128')}",
        flush=True,
    )

    # 5. Prototype 2 : bancs actifs fermés I/L + éval épistémique LM sur meilleur snapshot gelé.
    assert best_state_cpu is not None and best_cfg is not None
    if device.type == "cuda":
        gc.collect()
        torch._dynamo.reset()
        torch.cuda.empty_cache()

    print(
        f"[PROTO 2] Closed-loop I/L + epistemic suite on frozen best arm: {best_arm_name}",
        flush=True,
    )
    active_bench = run_closed_loop_active_benchmarks(seed=args.seed)
    best_model = Proto1LanguageModel(best_cfg).to(device)
    best_model.load_state_dict(
        {k: v.to(device=device) for k, v in best_state_cpu.items()}, strict=True
    )
    best_model.eval()
    n_epistemic_chunks = 4 if small else 32
    epistemic_chunk_len = min(seq_len, 64 if small else 256)
    train_chunks = _build_train_token_chunks(
        tr_ids, chunk_len=epistemic_chunk_len, n_chunks=n_epistemic_chunks
    )
    test_chunks = _build_train_token_chunks(
        va_ids, chunk_len=epistemic_chunk_len, n_chunks=4 if small else 16
    )
    lm_epistemic = evaluate_lm_epistemic_suite(
        best_model,
        bpe.encode_text,
        device,
        train_chunks,
        P5_TRAIN_PATH,
        P5_EVAL_PATH,
        test_token_chunks=test_chunks,
        decode_fn=bpe.decode_ids,
    )
    del best_model, best_state_cpu
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    report: dict[str, object] = {
        "meta": {
            "device": str(device),
            "gpu_name": gpu_name,
            "gpu_vram_gb": gpu_vram_gb,
            "seed": args.seed,
            "dry_run": args.dry_run,
            "compile": use_compile,
            "wall_budget_s_per_arm": wall_s,
            "checkpoint_every_s": checkpoint_every_s,
            "gstack_switch_frac": args.gstack_switch_frac,
            "seq_len": seq_len,
            "effective_batch_size": eff_bsz,
            "micro_batch_size": micro_bsz,
            "grad_accum": grad_accum,
            "fineweb2_split": split_stats,
            "bpe_vocab": bpe.vocab_size,
            "bpe_eos_token_id": bpe.eos_token_id,
            "bpe_loaded_from_cache": bpe.loaded_from_cache,
            "bpe_bytes_per_token": round(bytes_per_tok, 4),
            "bpe_fit_encode_s": bpe_fit_enc_s,
            "bpe_bijection_exact": True,
            "diabla_pairs": len(diabla_pairs),
            "best_proto1_arm": best_arm_name,
            "best_proto1_val_bpc": round(best_bpc, 4),
            "total_wall_s": round(time.perf_counter() - t_all, 2),
        },
        "n0_gates": n0,
        "arms": arms_report,
        "comparisons_vs_b0_clean": comparisons,
        "tangent_muon_microbench": tangent_bench,
        "proto2_closed_loop_active": active_bench,
        "proto2_lm_epistemic": lm_epistemic,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"\n[BENCH V2 DONE] {report['meta']['total_wall_s']}s -> {out_path}", flush=True)  # type: ignore[index]


if __name__ == "__main__":
    main()
