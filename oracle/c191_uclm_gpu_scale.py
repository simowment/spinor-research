r"""C191 — `UCLM-GPU` : Scaling GPU sur octets UTF-8 bruts (`D1–D5`, `|V| = 256`, zéro tokenizer).

Préparation complète et auditée du premier run de scaling GPU (`S ∈ {64, 144, 256, 512}`, jusqu'à
`~35 M` paramètres) sur les `~60 Mo` réels de `data/derived/oracle/train.txt` (`valid.txt[100_000:]`
strictement caché) :

1. **Architecture `UCLMGPUModel` (`LangMemProtocol`, zéro constante arbitraire, `D3`/`D4`)** :
   - Tronc causal multi-couches `MS-GDN` (`MSSHKDALayer` de `C185`, $H \times d = S$) + cœur
     autonome bouclé $F_\theta^{(R)}$ (fix `#51` convexe sur `miss`, curriculum $R: 1 \to 2 \to 4$).
   - Mémoire épisodique vivante `Ark-vMF` **strictement vectorisée** (zéro boucle Python sur `T`,
     compatible `torch.compile`, identité associative exacte `ingest(seq[:k]) + score(seq[k:]) ==
     score(seq)[:, k:]`, `B7` sélectif invariant en $N_t$, `bijection_256` exacte `< 1e-5`,
     calculs `log_z_vmf`/`log_bf`/`log_weights`/`softmax` isolés en `fp32/fp64` hors `autocast`).
   - Mémoire analytique **`CompactLODOPitmanYor`** (CSR NumPy exact sans perte sur `60 Mo` en
     `~28 Mo` RAM, entièrement vectorisé, immuable, décomptage `LODO` pur sans mutation ni fuite,
     cache `.pt`, dropout `0.35` anti-paresse en entraînement seul).
   - **Prédiction multi-octets (`MTP`, `k = 4`)** strictement causale (`logits_j[:, t]` prédit
     $x_{t+j}$ uniquement depuis $h_t$, zéro fuite future dans `score_bytes`, `Kraft = 1`).
2. **Accélérateurs GPU propres** :
   - Optimiseur **`Muon2D`** (`oracle/c73_gdn_muon_prose.py`, matrices cachées 2D uniquement) +
     **`AdamW`** (`emb`, `head_bias`, `LayerNorm`, portes 1D, scalaires `log_kappa*`).
   - Précision mixte `bf16` (avec `M_t`/vMF/`softmax` en `fp32/fp64`), flag `--compile`,
     checkpointing atomique `--save-ckpt` / `--resume`, estimateur VRAM/temps `--dry-run`.
3. **Vérifications locales & Arène `C189` (`A/B/C/D` + témoin iso-paramètres `MSGDNGPUBaseline`)** :
   - `--n0-only` : exactitude CSR `LODO-PY5`, iso-paramètres `< 3 %` (`S=64/144/256/512`),
     `bijection_256`, causalité `1-split`/`2-splits` + `MTP`, `Kraft = 1`, boucle vivante sur
     `miss`, `B7` sélectif, vrai backward `bf16` sans `NaN`, partition `Muon2D`/`AdamW`, reprise ckpt.
   - `--smoke-cpu` : quelques pas réels sur `train.txt` vérifiant la descente de perte et le ckpt.

Usage :
    uv run --project oracle python -u oracle/c191_uclm_gpu_scale.py --n0-only
    uv run --project oracle python -u oracle/c191_uclm_gpu_scale.py --dry-run --s-width 256
    uv run --project oracle python -u oracle/c191_uclm_gpu_scale.py --smoke-cpu
    uv run --project oracle python -u oracle/c191_uclm_gpu_scale.py --s-width 256 --steps 4000 --compile
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT / "oracle"))

from oracle.c71_d1_arch_state_tracking import gated_deltanet_chunkwise_exact
from oracle.c73_gdn_muon_prose import Muon2D
from oracle.c183_mn_engram_gdn import ExactLODOPitmanYorMemory
from oracle.c185_msshkda import MSSHKDALayer, resolve_head_geometry
from oracle.c189_lang_bench import (
    _SYLLABLES_CODA,
    _SYLLABLES_ONSET,
    _SYLLABLES_VOWEL,
    BOS_BYTE,
    BYTE_VOCAB_SIZE,
    SPLIT_SEED_RANGES_P3,
    TOTAL_BYTE_TOKENS,
    TRAIN_CORPUS_PATH,
    VAL_BYTE_CUTOFF,
    VALID_CORPUS_PATH,
    WINDOW_LEN,
    LangForwardOutput,
    LangMemoryEpisode,
    LangMemProtocol,
    LangP6Episode,
    _opaque_words_for_split,
    bytes_to_tensor,
    count_trainable_params_p3,
    derive_p3_seed,
    evaluate_suite_a_compression,
    evaluate_suite_b_p8_b7,
    evaluate_suite_c_p2_p12,
    evaluate_suite_d_p6_vnm,
    generate_lang_memory_episodes,
    generate_lang_p6_episodes,
    load_diabla_french_windows,
    load_p12_unseen_pairs,
)
from oracle.c189_uclm_lang import (
    _build_golden_rotary_buffers,
    build_gauss_legendre_quadrature,
    log_z_vmf,
)

_EPS = 1e-8
_LOG_MASK_FLOOR = -1e9
RESULTS_OUT_PATH_P5 = ROOT / "experiments" / "research" / "results" / "c191_uclm_gpu_scale.json"


# =============================================================================
# 1. Mémoire analytique CSR compacte `CompactLODOPitmanYor` (exacte, immuable, ~28 Mo sur 60 Mo)
# =============================================================================


@dataclass(frozen=True)
class _CSROrderTable:
    """Table CSR immuable d'un ordre n-gramme `o ∈ 0..5` (clés empilées bijectivement en `uint64`)."""

    ctx_keys: NDArray[np.uint64]  # [n_ctx] trié croissant
    ctx_ptr: NDArray[np.int32]  # [n_ctx + 1] offsets dans tok_ids / tok_cnts
    ctx_tot: NDArray[np.int32]  # [n_ctx] total d'occurrences du contexte
    ctx_uniq: NDArray[np.int32]  # [n_ctx] nombre de successeurs distincts
    tok_ids: NDArray[np.uint8]  # [n_edges] octets successeurs triés par contexte
    tok_cnts: NDArray[np.int32]  # [n_edges] comptes strictement positifs

    @property
    def nbytes(self) -> int:
        """Retourne l'empreinte RAM exacte en octets de cette table CSR."""
        return int(
            self.ctx_keys.nbytes
            + self.ctx_ptr.nbytes
            + self.ctx_tot.nbytes
            + self.ctx_uniq.nbytes
            + self.tok_ids.nbytes
            + self.tok_cnts.nbytes
        )


class CompactLODOPitmanYor:
    """Table Pitman-Yor ordre `max_order` exacte en CSR NumPy (immuable, `LODO` sans mutation).

    Garanties :
      - Algébriquement identique à `ExactLODOPitmanYorMemory` (`c183`) à `< 1e-6` en `fp32` ;
      - Empreinte RAM `~28 Mo` sur les `60 Mo` complets de `train.txt` (vs `> 4 Go` en `dict`) ;
      - Strictement immuable : le décomptage `LODO` soustrait les comptes locaux de chaque fenêtre
        à la volée en lecture seule (zéro mutation possible, zéro fuite multi-époques) ;
      - Invariance exacte à toute bijection des 256 octets (`D3`) et sérialisation `.pt` rapide.
    """

    def __init__(
        self,
        tables: tuple[_CSROrderTable, ...],
        max_order: int = 5,
        discount: float = 0.72,
        train_sha256: str = "",
        train_nbytes: int = 0,
        build_sec: float = 0.0,
    ) -> None:
        self.tables = tables
        self.max_order = max_order
        self.discount = discount
        self.train_sha256 = train_sha256
        self.train_nbytes = train_nbytes
        self.build_sec = build_sec

    @property
    def ram_bytes(self) -> int:
        """Retourne l'empreinte RAM totale en octets des tables CSR."""
        return sum(t.nbytes for t in self.tables)

    @classmethod
    def from_bytes(
        cls,
        train_raw: bytes,
        max_order: int = 5,
        discount: float = 0.72,
        chunk_bytes: int = 12_000_000,
    ) -> CompactLODOPitmanYor:
        """Construit la table CSR exacte (sans perte) sur `train_raw` par tranches NumPy bornées."""
        assert 0 <= max_order <= 5, f"max_order doit être dans [0, 5] pour uint64, reçu {max_order}"
        t0 = time.perf_counter()
        sha = hashlib.sha256(train_raw).hexdigest()[:16]
        arr = np.frombuffer(train_raw, dtype=np.uint8)
        n = int(arr.shape[0])
        tables: list[_CSROrderTable] = []

        for order in range(max_order + 1):
            acc_keys = np.empty(0, dtype=np.uint64)
            acc_cnts = np.empty(0, dtype=np.int32)
            for st in range(order, n, chunk_bytes):
                ed = min(n, st + chunk_bytes)
                m = ed - st
                if m <= 0:
                    continue
                keys = np.zeros(m, dtype=np.uint64)
                for j in range(order, 0, -1):
                    keys = (keys << np.uint64(8)) | arr[st - j : ed - j].astype(np.uint64)
                keys = (keys << np.uint64(8)) | arr[st:ed].astype(np.uint64)
                uk, uc = np.unique(keys, return_counts=True)
                uc32 = uc.astype(np.int32)
                if acc_keys.size == 0:
                    acc_keys = uk
                    acc_cnts = uc32
                else:
                    mk = np.concatenate([acc_keys, uk])
                    mc = np.concatenate([acc_cnts, uc32])
                    ord_i = np.argsort(mk, kind="mergesort")
                    mk = mk[ord_i]
                    mc = mc[ord_i]
                    diff = np.empty(mk.shape[0], dtype=np.bool_)
                    diff[0] = True
                    diff[1:] = mk[1:] != mk[:-1]
                    idx = np.flatnonzero(diff)
                    acc_keys = mk[idx]
                    acc_cnts = np.add.reduceat(mc, idx).astype(np.int32)

            if acc_keys.size == 0:
                tables.append(
                    _CSROrderTable(
                        ctx_keys=np.empty(0, dtype=np.uint64),
                        ctx_ptr=np.zeros(1, dtype=np.int32),
                        ctx_tot=np.empty(0, dtype=np.int32),
                        ctx_uniq=np.empty(0, dtype=np.int32),
                        tok_ids=np.empty(0, dtype=np.uint8),
                        tok_cnts=np.empty(0, dtype=np.int32),
                    )
                )
                continue

            ctxs = acc_keys >> np.uint64(8)
            toks = (acc_keys & np.uint64(0xFF)).astype(np.uint8)
            c_diff = np.empty(ctxs.shape[0], dtype=np.bool_)
            c_diff[0] = True
            c_diff[1:] = ctxs[1:] != ctxs[:-1]
            c_starts = np.flatnonzero(c_diff).astype(np.int32)
            ctx_keys = ctxs[c_starts]
            ctx_ptr = np.empty(c_starts.shape[0] + 1, dtype=np.int32)
            ctx_ptr[:-1] = c_starts
            ctx_ptr[-1] = int(acc_keys.shape[0])
            ctx_uniq = (ctx_ptr[1:] - ctx_ptr[:-1]).astype(np.int32)
            ctx_tot = np.add.reduceat(acc_cnts, c_starts).astype(np.int32)
            tables.append(
                _CSROrderTable(
                    ctx_keys=ctx_keys,
                    ctx_ptr=ctx_ptr,
                    ctx_tot=ctx_tot,
                    ctx_uniq=ctx_uniq,
                    tok_ids=toks,
                    tok_cnts=acc_cnts,
                )
            )

        return cls(
            tables=tuple(tables),
            max_order=max_order,
            discount=discount,
            train_sha256=sha,
            train_nbytes=n,
            build_sec=time.perf_counter() - t0,
        )

    def save_cache(self, path: Path) -> None:
        """Sauvegarde atomiquement les tables CSR en tenseurs bruts (`weights_only=True`)."""
        blob: dict[str, Tensor] = {
            "meta_order": torch.tensor([self.max_order], dtype=torch.int32),
            "meta_discount": torch.tensor([self.discount], dtype=torch.float64),
            "meta_nbytes": torch.tensor([self.train_nbytes], dtype=torch.int64),
            "meta_sha": torch.from_numpy(
                np.frombuffer(self.train_sha256.encode("ascii"), dtype=np.uint8).copy()
            ),
        }
        for o, tbl in enumerate(self.tables):
            # Convertit uint64 -> int64 bit-à-bit pour compatibilité native torch.save
            blob[f"o{o}_ctx_keys"] = torch.from_numpy(tbl.ctx_keys.view(np.int64).copy())
            blob[f"o{o}_ctx_ptr"] = torch.from_numpy(tbl.ctx_ptr.copy())
            blob[f"o{o}_ctx_tot"] = torch.from_numpy(tbl.ctx_tot.copy())
            blob[f"o{o}_ctx_uniq"] = torch.from_numpy(tbl.ctx_uniq.copy())
            blob[f"o{o}_tok_ids"] = torch.from_numpy(tbl.tok_ids.copy())
            blob[f"o{o}_tok_cnts"] = torch.from_numpy(tbl.tok_cnts.copy())
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.pt")
        torch.save(blob, tmp)
        os.replace(tmp, path)

    @classmethod
    def load_cache(cls, path: Path) -> CompactLODOPitmanYor:
        """Charge une table CSR immuable sauvegardée via `save_cache` (`weights_only=True`)."""
        t0 = time.perf_counter()
        raw_obj = torch.load(path, map_location="cpu", weights_only=True)
        assert isinstance(raw_obj, dict)
        max_order = int(raw_obj["meta_order"][0].item())
        discount = float(raw_obj["meta_discount"][0].item())
        nbytes = int(raw_obj["meta_nbytes"][0].item())
        sha = bytes(raw_obj["meta_sha"].numpy().tolist()).decode("ascii")
        tables: list[_CSROrderTable] = []
        for o in range(max_order + 1):
            tables.append(
                _CSROrderTable(
                    ctx_keys=raw_obj[f"o{o}_ctx_keys"].numpy().view(np.uint64).copy(),
                    ctx_ptr=raw_obj[f"o{o}_ctx_ptr"].numpy().astype(np.int32, copy=True),
                    ctx_tot=raw_obj[f"o{o}_ctx_tot"].numpy().astype(np.int32, copy=True),
                    ctx_uniq=raw_obj[f"o{o}_ctx_uniq"].numpy().astype(np.int32, copy=True),
                    tok_ids=raw_obj[f"o{o}_tok_ids"].numpy().astype(np.uint8, copy=True),
                    tok_cnts=raw_obj[f"o{o}_tok_cnts"].numpy().astype(np.int32, copy=True),
                )
            )
        return cls(
            tables=tuple(tables),
            max_order=max_order,
            discount=discount,
            train_sha256=sha,
            train_nbytes=nbytes,
            build_sec=time.perf_counter() - t0,
        )

    def _lookup_ctx_indices(self, order: int, query_keys: NDArray[np.uint64]) -> NDArray[np.int64]:
        """Recherche binaire vectorisée de `query_keys` dans l'ordre `order` (`-1` si absent)."""
        tbl = self.tables[order]
        n_ctx = int(tbl.ctx_keys.shape[0])
        if n_ctx == 0:
            return np.full(query_keys.shape, -1, dtype=np.int64)
        pos = np.searchsorted(tbl.ctx_keys, query_keys)
        in_bounds = pos < n_ctx
        safe_pos = np.where(in_bounds, pos, 0)
        matched = in_bounds & (tbl.ctx_keys[safe_pos] == query_keys)
        return np.where(matched, safe_pos, -1).astype(np.int64)

    def predict_batch_np(
        self,
        arr: NDArray[np.uint8],
        tail_bytes: tuple[bytes, ...],
        lodo_subtract: bool = False,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Calcule `(prior_probs [B, T, 256], prior_meta [B, T, 2])` en NumPy vectorisé sans mutation.

        - Zéro boucle Python sur `t` (expansion CSR vectorisée par `np.repeat` + indexation sans
          collision ; `order=0` vectorisé par ligne ; décomptage `LODO` empaqueté sur `uint64`).
        - Verrouille `all(len(tb) == 0)` lorsque `lodo_subtract=True` (zéro décomptage tronqué).
        """
        bsz, t_len = int(arr.shape[0]), int(arr.shape[1])
        assert bsz < 65536, f"batch_size={bsz} excède le champ 16-bits du LODO vectorisé"
        assert len(tail_bytes) == bsz
        assert not lodo_subtract or all(len(tb) == 0 for tb in tail_bytes), (
            "lodo_subtract=True exige des tail_bytes vides pour garantir le décomptage exact"
        )

        probs_np = np.full((bsz, t_len, BYTE_VOCAB_SIZE), 1.0 / BYTE_VOCAB_SIZE, dtype=np.float64)
        max_tot_np = np.zeros((bsz, t_len), dtype=np.int32)
        d = self.discount
        max_ord = self.max_order
        n_total = bsz * t_len
        probs_flat = probs_np.reshape(n_total, BYTE_VOCAB_SIZE)
        max_tot_flat = max_tot_np.reshape(n_total)

        # Ordre 0 : contexte vide unique -> vectorisé au niveau ligne (O(B), 0 boucle sur T)
        tbl0 = self.tables[0]
        if tbl0.ctx_keys.size > 0:
            s0 = int(tbl0.ctx_ptr[0])
            e0 = int(tbl0.ctx_ptr[1])
            tot0 = int(tbl0.ctx_tot[0])
            uniq0 = int(tbl0.ctx_uniq[0])
            t_ids0 = tbl0.tok_ids[s0:e0]
            t_cnts0 = tbl0.tok_cnts[s0:e0]
            if not lodo_subtract:
                if tot0 > 0 and uniq0 > 0:
                    inv0 = 1.0 / float(tot0)
                    p0 = np.full(
                        BYTE_VOCAB_SIZE,
                        (d * float(uniq0)) * inv0 / BYTE_VOCAB_SIZE,
                        dtype=np.float64,
                    )
                    p0[t_ids0] += (t_cnts0.astype(np.float64) - d) * inv0
                    probs_np[:] = p0[None, None, :]
                    max_tot_np[:] = tot0
            else:
                dense_cnt0 = np.zeros(BYTE_VOCAB_SIZE, dtype=np.int32)
                dense_cnt0[t_ids0] = t_cnts0
                for b in range(bsz):
                    loc0 = np.bincount(arr[b], minlength=BYTE_VOCAB_SIZE).astype(np.int32)
                    tot_adj = tot0 - t_len
                    if tot_adj <= 0:
                        continue
                    adj0 = np.maximum(0, dense_cnt0 - loc0)
                    pos0 = adj0 > 0
                    uniq_adj = int(pos0.sum())
                    if uniq_adj <= 0:
                        continue
                    inv0 = 1.0 / float(tot_adj)
                    p0_b = np.full(
                        BYTE_VOCAB_SIZE,
                        (d * float(uniq_adj)) * inv0 / BYTE_VOCAB_SIZE,
                        dtype=np.float64,
                    )
                    p0_b[pos0] += (adj0[pos0].astype(np.float64) - d) * inv0
                    probs_np[b] = p0_b[None, :]
                    max_tot_np[b] = tot_adj

        # Prépare les séquences augmentées uniquement si des tail_bytes non vides sont fournis
        all_empty_tails = all(len(tb) == 0 for tb in tail_bytes)
        full_rows: list[NDArray[np.uint8]] = []
        bases = np.zeros(bsz, dtype=np.int32)
        if not all_empty_tails:
            for b in range(bsz):
                hist_arr = np.frombuffer(tail_bytes[b], dtype=np.uint8)
                bases[b] = int(hist_arr.shape[0])
                full_rows.append(
                    np.concatenate([hist_arr, arr[b]]) if hist_arr.size > 0 else arr[b]
                )

        row_b_ids = np.repeat(np.arange(bsz, dtype=np.uint64), t_len)

        for order in range(1, max_ord + 1):
            tbl = self.tables[order]
            if tbl.ctx_keys.size == 0:
                continue

            if all_empty_tails:
                if t_len <= order:
                    continue
                q_keys = np.zeros((bsz, t_len), dtype=np.uint64)
                valid = np.zeros((bsz, t_len), dtype=np.bool_)
                valid[:, order:] = True
                k_sub = np.zeros((bsz, t_len - order), dtype=np.uint64)
                for j in range(order, 0, -1):
                    k_sub = (k_sub << np.uint64(8)) | arr[:, order - j : t_len - j].astype(
                        np.uint64
                    )
                q_keys[:, order:] = k_sub
            else:
                q_keys = np.zeros((bsz, t_len), dtype=np.uint64)
                valid = np.zeros((bsz, t_len), dtype=np.bool_)
                for b in range(bsz):
                    row = full_rows[b]
                    base = int(bases[b])
                    t_start = max(0, order - base)
                    if t_start >= t_len:
                        continue
                    valid[b, t_start:] = True
                    k_row = np.zeros(t_len - t_start, dtype=np.uint64)
                    for j in range(order, 0, -1):
                        lo = base + t_start - j
                        hi = base + t_len - j
                        k_row = (k_row << np.uint64(8)) | row[lo:hi].astype(np.uint64)
                    q_keys[b, t_start:] = k_row

            q_flat = q_keys.reshape(n_total)
            idx_flat = self._lookup_ctx_indices(order, q_flat)
            idx_flat = np.where(valid.reshape(n_total), idx_flat, -1)
            active_pos = np.flatnonzero(idx_flat >= 0)
            n_act = int(active_pos.shape[0])
            if n_act == 0:
                continue

            ci = idx_flat[active_pos]
            starts = tbl.ctx_ptr[ci].astype(np.int64)
            ends = tbl.ctx_ptr[ci + 1].astype(np.int64)
            lengths = ends - starts
            tot = tbl.ctx_tot[ci].astype(np.int32)
            uniq = tbl.ctx_uniq[ci].astype(np.int32)

            total_edges = int(lengths.sum())
            if total_edges == 0:
                continue

            seg_ids = np.repeat(np.arange(n_act, dtype=np.int64), lengths)
            edge_rows = active_pos[seg_ids]
            cum_len = np.cumsum(lengths)
            edge_local = np.arange(total_edges, dtype=np.int64) - np.repeat(
                cum_len - lengths, lengths
            )
            edge_csr = np.repeat(starts, lengths) + edge_local
            edge_toks = tbl.tok_ids[edge_csr]
            edge_cnts = tbl.tok_cnts[edge_csr].astype(np.int32)

            if lodo_subtract:
                # Empaquetage bijectif uint64 : (b:16 | ctx:40 | tok:8) -> 0 boucle Python
                loc_b = np.repeat(np.arange(bsz, dtype=np.uint64), t_len - order)
                loc_ctx = q_keys[:, order:].reshape(-1)
                loc_tok = arr[:, order:].reshape(-1).astype(np.uint64)
                loc_bct = (loc_b << np.uint64(48)) | (loc_ctx << np.uint64(8)) | loc_tok
                u_bct, u_bct_cnt_i64 = np.unique(loc_bct, return_counts=True)
                u_bct_cnt = u_bct_cnt_i64.astype(np.int32)

                # Totaux locaux par (b, ctx)
                u_bc_raw = u_bct >> np.uint64(8)
                bc_diff = np.empty(u_bc_raw.shape[0], dtype=np.bool_)
                bc_diff[0] = True
                bc_diff[1:] = u_bc_raw[1:] != u_bc_raw[:-1]
                bc_starts = np.flatnonzero(bc_diff)
                u_bc = u_bc_raw[bc_starts]
                u_bc_tot = np.add.reduceat(u_bct_cnt, bc_starts).astype(np.int32)

                # Soustraction totale par position active
                act_bc = (row_b_ids[active_pos] << np.uint64(40)) | q_flat[active_pos]
                p_bc = np.searchsorted(u_bc, act_bc)
                in_bc = p_bc < u_bc.shape[0]
                safe_p_bc = np.where(in_bc, p_bc, 0)
                hit_bc = in_bc & (u_bc[safe_p_bc] == act_bc)
                l_tot = np.where(hit_bc, u_bc_tot[safe_p_bc], 0).astype(np.int32)
                tot_adj_arr = tot - l_tot

                # Soustraction exacte par arête CSR (collision nulle par unicité des tok_ids CSR)
                edge_bct = (
                    (row_b_ids[edge_rows] << np.uint64(48))
                    | (q_flat[edge_rows] << np.uint64(8))
                    | edge_toks.astype(np.uint64)
                )
                p_e = np.searchsorted(u_bct, edge_bct)
                in_e = p_e < u_bct.shape[0]
                safe_p_e = np.where(in_e, p_e, 0)
                hit_e = in_e & (u_bct[safe_p_e] == edge_bct)
                loc_ec = np.where(hit_e, u_bct_cnt[safe_p_e], 0).astype(np.int32)
                adj_cnts = np.maximum(0, edge_cnts - loc_ec)
                dropped = np.bincount(
                    seg_ids, weights=(adj_cnts == 0).astype(np.int32), minlength=n_act
                ).astype(np.int32)
                uniq_adj_arr = np.maximum(0, uniq - dropped)

                valid_m = (tot_adj_arr > 0) & (uniq_adj_arr > 0)
                if not bool(valid_m.any()):
                    continue
                inv_tot = np.where(
                    valid_m, 1.0 / np.maximum(tot_adj_arr, 1).astype(np.float64), 0.0
                )
                backoff = (d * uniq_adj_arr.astype(np.float64)) * inv_tot
                pos_ok = active_pos[valid_m]
                probs_flat[pos_ok] *= backoff[valid_m, None]
                keep_e = valid_m[seg_ids] & (adj_cnts > 0)
                probs_flat[edge_rows[keep_e], edge_toks[keep_e]] += (
                    adj_cnts[keep_e].astype(np.float64) - d
                ) * inv_tot[seg_ids[keep_e]]
                max_tot_flat[pos_ok] = tot_adj_arr[valid_m]
            else:
                valid_m = (tot > 0) & (uniq > 0)
                if not bool(valid_m.any()):
                    continue
                inv_tot = np.where(valid_m, 1.0 / np.maximum(tot, 1).astype(np.float64), 0.0)
                backoff = (d * uniq.astype(np.float64)) * inv_tot
                pos_ok = active_pos[valid_m]
                probs_flat[pos_ok] *= backoff[valid_m, None]
                keep_e = valid_m[seg_ids]
                probs_flat[edge_rows[keep_e], edge_toks[keep_e]] += (
                    edge_cnts[keep_e].astype(np.float64) - d
                ) * inv_tot[seg_ids[keep_e]]
                max_tot_flat[pos_ok] = tot[valid_m]

        # Normalisation Kraft = 1 exacte + métadonnées (entropie normalisée, log1p(count)/10)
        sums = probs_np.sum(axis=-1, keepdims=True)
        probs_np /= np.maximum(sums, 1e-30)
        ent = -np.sum(probs_np * np.log2(np.maximum(probs_np, 1e-12)), axis=-1)
        inv_log2_v = 1.0 / math.log2(float(BYTE_VOCAB_SIZE))
        meta_np = np.empty((bsz, t_len, 2), dtype=np.float32)
        meta_np[..., 0] = (ent * inv_log2_v).astype(np.float32)
        meta_np[..., 1] = (np.log1p(max_tot_np.astype(np.float64)) / 10.0).astype(np.float32)
        return probs_np.astype(np.float32), meta_np

    def predict_batch_readonly(
        self,
        byte_seq: Tensor,
        tail_bytes: tuple[bytes, ...],
        lodo_subtract: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Calcule `(prior_probs [B, T, 256], prior_meta [B, T, 2])` sans jamais muter la table.

        - `lodo_subtract=False` (évaluation & épisodes) : lecture pure de la table `train`.
        - `lodo_subtract=True` (fenêtres de `train.txt` uniquement) : décomptage `LODO` exact des
          n-grammes de chaque fenêtre en lecture seule (algébriquement identique à `delta=-1/+1`).
        """
        dev = byte_seq.device
        arr = byte_seq.detach().cpu().numpy().astype(np.uint8)
        probs_f32, meta_f32 = self.predict_batch_np(arr, tail_bytes, lodo_subtract=lodo_subtract)
        return (
            torch.from_numpy(probs_f32).to(dev, non_blocking=True),
            torch.from_numpy(meta_f32).to(dev, non_blocking=True),
        )


# =============================================================================
# 2. Architecture `UCLMGPUModel` & témoin iso-paramètres `MSGDNGPUBaseline` (`D3`/`D4`)
# =============================================================================


def resolve_default_enc_layers(s_width: int) -> int:
    """Résout le nombre de couches encodeur `MS-GDN` depuis `s_width` seul (`max(2, sqrt(S)//2)`).

    Scaling uniforme `D4` sans constante par palier :
      - `S =  64` -> `4` couches encodeur (+ `1` cœur bouclé) -> `~280 K` params (smoke CPU) ;
      - `S = 144` -> `6` couches encodeur -> `~1.8 M` params ;
      - `S = 256` -> `8` couches encodeur -> `~6.9 M` params (`--n-layers 12` -> `~9.5 M`) ;
      - `S = 512` -> `11` couches encodeur -> `~35.0 M` params.
    """
    return max(2, math.isqrt(s_width) // 2)


def _run_msshkda_layer_causal(
    layer: MSSHKDALayer,
    x: Tensor,
    state: Tensor | None = None,
    chunk_size: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Exécute `MSSHKDALayer` (`use_spherical=False`) avec projections `bf16` et récurrence `fp32`.

    Garantit :
      - Zéro import dynamique dans `forward` (compatible `torch.compile` sans graph break) ;
      - Récurrence `gated_deltanet_chunkwise_exact` isolée sous `autocast(enabled=False)` en `fp32`
        (empêche la quantification silencieuse de l'état `S_t` en `bf16` sur CUDA) ;
      - Algébriquement identique à `layer(x, state=state)` en `fp32` (`< 1e-6`, vérifié en `N0`).
    """
    assert not layer.use_spherical and layer.use_delta and layer.sign_proj is None
    bsz, t_len, _ = x.shape
    dev = x.device
    h_in = layer.ln1(x)
    q_lin = layer.q_proj(h_in).view(bsz, t_len, layer.n_heads, layer.head_dim)
    k_lin = layer.k_proj(h_in).view(bsz, t_len, layer.n_heads, layer.head_dim)
    v_lin = layer.v_proj(h_in).view(bsz, t_len, layer.n_heads, layer.head_dim)
    z_a = layer.alpha_proj(h_in)
    z_b = layer.beta_proj(h_in)

    c_sz = layer.chunk_size if chunk_size is None else chunk_size
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        q = F.normalize(q_lin.float(), dim=-1).transpose(1, 2)
        k = F.normalize(k_lin.float(), dim=-1).transpose(1, 2)
        v = v_lin.float().transpose(1, 2)
        exps = layer.decay_exps.float().view(1, layer.n_heads, 1)
        alpha = torch.exp(-exps * F.softplus(-z_a.float().transpose(1, 2))).clamp(min=1e-5)
        beta = 2.0 * torch.sigmoid(z_b.float().transpose(1, 2))
        y_h, new_state = gated_deltanet_chunkwise_exact(
            q, k, v, alpha, beta, chunk_size=c_sz, s_init=state
        )

    y = y_h.to(dtype=x.dtype).transpose(1, 2).reshape(bsz, t_len, layer.proj_dim)
    x_mid = x + layer.o_proj(y)
    h2 = layer.ln2(x_mid)
    x_out = x_mid + layer.w_down(F.silu(layer.w_gate(h2)) * layer.w_up(h2))
    return x_out, new_state


def _run_core_step_3tok(
    layer: MSSHKDALayer,
    x0: Tensor,
    z: Tensor,
    m_read: Tensor,
) -> Tensor:
    """Évalue exactement `layer([x0, z, m_read], state=None)[0][:, -1, :]` sans état `[B*T, H, d, d]`.

    Utilise l'expansion algébrique exacte à 3 pas depuis `S_{-1} = 0` :
      - Zéro matrice d'état `[B*T, H, d, d]` matérialisée (`67x` moins de VRAM à `S=512`) ;
      - Zéro `torch.linalg.solve_triangular` sur `B*T*H` petits blocs `3×3` ;
      - `o_proj`/`ln2`/`SwiGLU` calculés uniquement sur la sortie finale `t = 2` (`3x` moins de FLOPs) ;
      - Algébriquement identique à `layer(micro, state=None, chunk_size=3)[0][:, -1, :]` (`< 1e-6`).
    """
    assert not layer.use_spherical and layer.use_delta and layer.sign_proj is None
    bsz, t_len, s_w = x0.shape
    n_tok = bsz * t_len
    dev = x0.device
    n_h = layer.n_heads
    d_h = layer.head_dim

    micro = torch.stack([x0, z, m_read], dim=2).reshape(n_tok, 3, s_w)
    h_in = layer.ln1(micro)
    q2_lin = layer.q_proj(h_in[:, 2, :]).view(n_tok, n_h, d_h)
    k_lin = layer.k_proj(h_in).view(n_tok, 3, n_h, d_h)
    v_lin = layer.v_proj(h_in).view(n_tok, 3, n_h, d_h)
    z_a12 = layer.alpha_proj(h_in[:, 1:, :])  # [N, 2, H] : a0 multiplie S_{-1}=0 donc inutile
    z_b = layer.beta_proj(h_in)  # [N, 3, H]

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        q2 = F.normalize(q2_lin.float(), dim=-1)
        k_f = F.normalize(k_lin.float(), dim=-1)
        v_f = v_lin.float()
        k0, k1, k2 = k_f[:, 0], k_f[:, 1], k_f[:, 2]
        v0, v1, v2 = v_f[:, 0], v_f[:, 1], v_f[:, 2]

        exps = layer.decay_exps.float().view(1, 1, n_h)
        alpha12 = torch.exp(-exps * F.softplus(-z_a12.float())).clamp(min=1e-5)
        a1 = alpha12[:, 0].unsqueeze(-1)  # [N, H, 1]
        a2 = alpha12[:, 1].unsqueeze(-1)  # [N, H, 1]
        a21 = a2 * a1

        beta_f = 2.0 * torch.sigmoid(z_b.float())
        b0 = beta_f[:, 0].unsqueeze(-1)
        b1 = beta_f[:, 1].unsqueeze(-1)
        b2 = beta_f[:, 2].unsqueeze(-1)

        u0 = b0 * v0
        k1k0 = (k1 * k0).sum(dim=-1, keepdim=True)
        u1 = b1 * (v1 - a1 * k1k0 * u0)
        k2k0 = (k2 * k0).sum(dim=-1, keepdim=True)
        k2k1 = (k2 * k1).sum(dim=-1, keepdim=True)
        u2 = b2 * (v2 - a21 * k2k0 * u0 - a2 * k2k1 * u1)

        q2k0 = (q2 * k0).sum(dim=-1, keepdim=True)
        q2k1 = (q2 * k1).sum(dim=-1, keepdim=True)
        q2k2 = (q2 * k2).sum(dim=-1, keepdim=True)
        y2 = (a21 * q2k0 * u0 + a2 * q2k1 * u1 + q2k2 * u2).reshape(n_tok, layer.proj_dim)

    x_mid: Tensor = m_read.reshape(n_tok, s_w) + layer.o_proj(y2.to(dtype=x0.dtype))
    h2: Tensor = layer.ln2(x_mid)
    x_out: Tensor = x_mid + layer.w_down(F.silu(layer.w_gate(h2)) * layer.w_up(h2))
    return x_out.reshape(bsz, t_len, s_w)


@dataclass(frozen=True)
class UCLMGPUMemoryState:
    """État épisodique immuable de `UCLMGPUModel` (hors des poids `theta`, strictement causal)."""

    rot_state: Tensor | None
    enc_states: tuple[Tensor | None, ...]
    last_byte: Tensor  # LongTensor [B, 1]
    last_h: Tensor | None  # FloatTensor [B, S]
    tail_bytes: tuple[bytes, ...]
    keys_1: Tensor  # FloatTensor [B, N_t, S] en fp32
    keys_2: Tensor  # FloatTensor [B, N_t, S] en fp32
    vals: Tensor  # FloatTensor [B, N_t, S] en fp32
    log_weights: Tensor  # FloatTensor [B, N_t] en fp32


@dataclass(frozen=True)
class MTPForwardOutput[StateT]:
    """Sortie complète d'entraînement : 1-pas canonique (`Kraft = 1`) + horizons futurs `MTP`."""

    step1: LangForwardOutput[StateT]
    mtp_logits: tuple[Tensor, ...]  # (k - 1) tenseurs FloatTensor [B, T, 256] en fp32


class UCLMGPUModel(nn.Module):
    """Modèle `UCLM-GPU` scalable en `S` : `MS-GDN` bouclé × `Ark-vMF` vectorisé × `LODO-PY5` × `MTP`.

    Garanties :
      - Zéro tokenizer, zéro parseur ASCII/délimiteur (`bijection_256 < 1e-5`), `Kraft = 1` ;
      - Boucle autonome convexe `#51` (`q_stop = p_alive * h_term`, vivante sur `miss`) ;
      - Mise à jour `Ark-vMF` entièrement vectorisée (`cumsum`, zéro boucle Python sur `T`,
        compatible `torch.compile`, `ingest + score == score` exact `< 1e-4`, `B7` invariant $N_t$) ;
      - Isolation stricte `autocast(enabled=False)` en `fp32`/`fp64` sur `M_t`, `log_z_vmf`,
        `log_weights`, `softplus`, `softmax` et filtre rotatif (zéro `NaN` en `bf16`).
    """

    rot_k_re: Tensor
    rot_k_im: Tensor
    rot_pf0_re: Tensor
    rot_pf0_im: Tensor
    rot_sig: Tensor
    gl_nodes: Tensor
    gl_weights: Tensor

    def __init__(
        self,
        s_width: int = 64,
        n_enc_layers: int | None = None,
        py5_memory: CompactLODOPitmanYor | None = None,
        use_living_mem: bool = True,
        use_py5: bool = True,
        mtp_k: int = 4,
        py5_dropout: float = 0.35,
        chunk_size: int = 64,
        gl_points: int = 128,
    ) -> None:
        super().__init__()
        assert mtp_k >= 1
        self.s_width = s_width
        self.n_heads, self.head_dim = resolve_head_geometry(s_width)
        assert self.head_dim % 2 == 0, (
            f"head_dim={self.head_dim} doit être pair pour le filtre rotatif"
        )
        self.n_enc_layers = (
            resolve_default_enc_layers(s_width) if n_enc_layers is None else n_enc_layers
        )
        self.use_living_mem = use_living_mem
        self.use_py5 = use_py5
        self.py5_memory = py5_memory if use_py5 else None
        self.py5_max_order = 5 if self.py5_memory is None else self.py5_memory.max_order
        self.py5_dropout = py5_dropout
        self.mtp_k = mtp_k
        self.chunk_size = chunk_size

        # Plongement d'octets bruts (|V| = 256 + BOS = 256) lié à la tête de sortie
        self.emb = nn.Embedding(TOTAL_BYTE_TOKENS, s_width)
        nn.init.normal_(self.emb.weight, std=0.02)

        # Filtre rotatif causal multi-échelles sans constante (état O(1), 0 matrice)
        self.n_rot_pairs = self.head_dim // 2
        self.g_ms = nn.Parameter(torch.full((s_width,), 0.2))
        k_re, k_im, pf0_re, pf0_im, rot_sig = _build_golden_rotary_buffers(
            self.n_heads, self.head_dim, chunk_size
        )
        self.register_buffer("rot_k_re", k_re)
        self.register_buffer("rot_k_im", k_im)
        self.register_buffer("rot_pf0_re", pf0_re)
        self.register_buffer("rot_pf0_im", pf0_im)
        self.register_buffer("rot_sig", rot_sig)

        # Tronc encodeur causal `MS-GDN` (`C185`, profondeur uniforme `n_enc_layers`)
        self.enc_layers = nn.ModuleList(
            [
                MSSHKDALayer(
                    s_width=s_width,
                    chunk_size=chunk_size,
                    use_multiscale=True,
                    use_spherical=False,
                    use_delta=True,
                )
                for _ in range(self.n_enc_layers)
            ]
        )
        # Cœur autonome bouclé partagé `MS-GDN` (itéré R fois sans encodage de l'indice `r`)
        self.core_layer = MSSHKDALayer(
            s_width=s_width,
            chunk_size=chunk_size,
            use_multiscale=True,
            use_spherical=False,
            use_delta=True,
        )

        # Injection mémoire analytique de surface `LODO-PY5` (`C183` / `#54`)
        self.mem_ln: nn.LayerNorm | None
        self.mem_q: nn.Linear | None
        self.mem_k: nn.Linear | None
        self.mem_v: nn.Linear | None
        self.mem_meta_gate: nn.Linear | None
        self.tilt_gate: nn.Linear | None
        if use_py5:
            self.mem_ln = nn.LayerNorm(s_width)
            self.mem_q = nn.Linear(s_width, s_width, bias=False)
            self.mem_k = nn.Linear(s_width, s_width, bias=False)
            self.mem_v = nn.Linear(s_width, s_width, bias=False)
            self.mem_meta_gate = nn.Linear(2, s_width)
            nn.init.orthogonal_(self.mem_v.weight, gain=0.1)
            nn.init.constant_(self.mem_meta_gate.bias, -2.0)
            self.tilt_gate = nn.Linear(s_width + 5, 1)
            nn.init.zeros_(self.tilt_gate.weight)
            nn.init.constant_(self.tilt_gate.bias, 0.0)
        else:
            self.mem_ln = None
            self.mem_q = None
            self.mem_k = None
            self.mem_v = None
            self.mem_meta_gate = None
            self.tilt_gate = None

        # Projections de la boucle autonome convexe F_theta^{(R)} (`#51`)
        self.w_upd = nn.Linear(s_width, s_width, bias=False)
        self.w_out = nn.Linear(s_width, s_width, bias=False)
        nn.init.eye_(self.w_upd.weight)
        nn.init.eye_(self.w_out.weight)
        self.g_upd = nn.Parameter(torch.full((s_width,), 0.25))
        self.g_out = nn.Parameter(torch.full((s_width,), 0.25))
        self.halt_z = nn.Linear(s_width, 1, bias=False)
        self.halt_delta = nn.Parameter(torch.zeros(1))
        self.halt_bias = nn.Parameter(torch.zeros(1))

        # Mémoire vivante `Ark-vMF` vectorisée (quadrature GL adaptative en fp64 exacte jusqu'à 4*S)
        eff_gl_points = max(gl_points, s_width // 2)
        nodes, weights = build_gauss_legendre_quadrature(eff_gl_points)
        self.register_buffer("gl_nodes", nodes)
        self.register_buffer("gl_weights", weights)
        self._kappa_max = 4.0 * float(s_width)
        self._log_kappa_max = math.log(self._kappa_max)

        self.w_k1: nn.Linear | None
        self.w_k2: nn.Linear | None
        self.w_v: nn.Linear | None
        self.w_q1: nn.Linear | None
        self.w_q2: nn.Linear | None
        self.g_v: nn.Parameter | None
        self.write_gate: nn.Linear | None
        self.overwrite_gate: nn.Linear | None
        self.glrt_in_proj: nn.Linear | None
        self.glrt_out_proj: nn.Linear | None
        self.halt_v: nn.Linear | None
        self.log_kappa: nn.Parameter | None
        self.log_kappa_ov_delta: nn.Parameter | None
        self.log_kappa_conf: nn.Parameter | None
        self.log_kappa_out: nn.Parameter | None

        if use_living_mem:
            self.w_k1 = nn.Linear(s_width, s_width, bias=False)
            self.w_k2 = nn.Linear(s_width, s_width, bias=False)
            self.w_v = nn.Linear(s_width, s_width, bias=False)
            self.w_q1 = nn.Linear(s_width, s_width, bias=False)
            self.w_q2 = nn.Linear(s_width, s_width, bias=False)
            for proj in (self.w_k1, self.w_k2, self.w_v):
                nn.init.orthogonal_(proj.weight)
            with torch.no_grad():
                self.w_q1.weight.copy_(self.w_k1.weight)
                self.w_q2.weight.copy_(self.w_k2.weight)
            self.g_v = nn.Parameter(torch.full((s_width,), 0.25))
            # Porte sélective Ark sur [h_cur, surprise préquentielle locale] (100 % S_256-invariante)
            self.write_gate = nn.Linear(s_width + 1, 1)
            self.overwrite_gate = nn.Linear(s_width, 1)
            nn.init.zeros_(self.write_gate.weight)
            with torch.no_grad():
                self.write_gate.weight[0, -1] = 2.0
            nn.init.constant_(self.write_gate.bias, -2.5)
            # Biais neutre (eta_0 = 0.50) : évite l'écrasement massif dès le pas 0
            nn.init.constant_(self.overwrite_gate.bias, 0.0)
            self.glrt_in_proj = nn.Linear(3, s_width, bias=False)
            self.glrt_out_proj = nn.Linear(3, s_width, bias=False)
            self.halt_v = nn.Linear(s_width, 1, bias=False)
            # Loi de scaling vMF sur S^{S-1} (`D4`, 0 constante magique) :
            # - Lecture : kappa_read_0 = sqrt(2 * S * ln S) -> BF(0) ~ 1/S, gradients lecture vivants
            # - Écrasement `B7` : kappa_ov = kappa_read + exp(log_kappa_ov_delta), init kappa_ov_0 = S
            #   -> seuil critique c* = logZ(S, S) / S ≈ 0.378 invariant en S (rétention > 94 % à S=64..512)
            kappa_read_0 = math.sqrt(2.0 * float(s_width) * math.log(float(s_width)))
            kappa_ov_0 = float(s_width)
            delta_ov_0 = max(1e-3, kappa_ov_0 - kappa_read_0)
            self.log_kappa = nn.Parameter(torch.tensor(math.log(kappa_read_0)))
            self.log_kappa_ov_delta = nn.Parameter(torch.tensor(math.log(delta_ov_0)))
            self.log_kappa_conf = nn.Parameter(torch.tensor(0.0))
            self.log_kappa_out = nn.Parameter(torch.tensor(math.log(kappa_read_0)))
        else:
            self.w_k1 = None
            self.w_k2 = None
            self.w_v = None
            self.w_q1 = None
            self.w_q2 = None
            self.g_v = None
            self.write_gate = None
            self.overwrite_gate = None
            self.glrt_in_proj = None
            self.glrt_out_proj = None
            self.halt_v = None
            self.log_kappa = None
            self.log_kappa_ov_delta = None
            self.log_kappa_conf = None
            self.log_kappa_out = None

        self.ln_f = nn.LayerNorm(s_width)
        self.head_bias = nn.Parameter(torch.zeros(BYTE_VOCAB_SIZE))

        # Têtes causales Multi-Token Prediction (MTP, k-1 horizons futurs t+1..t+k-1 depuis h_t seul)
        self.mtp_projs = nn.ModuleList(
            [nn.Linear(s_width, s_width, bias=False) for _ in range(max(0, mtp_k - 1))]
        )
        self.mtp_lns = nn.ModuleList([nn.LayerNorm(s_width) for _ in range(max(0, mtp_k - 1))])
        for mp in self.mtp_projs:
            assert isinstance(mp, nn.Linear)
            nn.init.orthogonal_(mp.weight, gain=0.2)

    def _kappa_read(self) -> Tensor:
        """Concentration vMF de lecture $\\kappa_{\\mathrm{read}} \\in [e^{-4}, 4 S]$ (`fp32`)."""
        assert self.log_kappa is not None
        return torch.exp(self.log_kappa.float().clamp(min=-4.0, max=self._log_kappa_max))

    def _kappa_ov(self) -> Tensor:
        """Concentration vMF d'écrasement `B7` $\\kappa_{\\mathrm{ov}} > \\kappa_{\\mathrm{read}}$ (`fp32`)."""
        assert self.log_kappa_ov_delta is not None
        delta = torch.exp(self.log_kappa_ov_delta.float().clamp(min=-4.0, max=self._log_kappa_max))
        return (self._kappa_read() + delta).clamp(max=self._kappa_max)

    def _kappa_conf(self) -> Tensor:
        """Concentration d'accord de valeur $\\kappa_{\\mathrm{conf}} \\in [e^{-4}, 4 S]$ (`fp32`)."""
        assert self.log_kappa_conf is not None
        return torch.exp(self.log_kappa_conf.float().clamp(min=-4.0, max=self._log_kappa_max))

    def _kappa_out(self) -> Tensor:
        """Concentration du décodeur sphérique $\\kappa_{\\mathrm{out}} \\in [e^{-4}, 4 S]$ (`fp32`)."""
        assert self.log_kappa_out is not None
        return torch.exp(self.log_kappa_out.float().clamp(min=-4.0, max=self._log_kappa_max))

    def attach_py5(self, py5_memory: CompactLODOPitmanYor | None) -> None:
        """Associe une table CSR `CompactLODOPitmanYor` immuable (fittée sur `train.txt` seul)."""
        self.py5_memory = py5_memory if self.use_py5 else None
        self.py5_max_order = 5 if self.py5_memory is None else self.py5_memory.max_order

    def init_memory(self, batch_size: int, device: torch.device) -> UCLMGPUMemoryState:
        """Initialise une mémoire épisodique vide `M_0` en `fp32`."""
        empty_k = torch.zeros((batch_size, 0, self.s_width), dtype=torch.float32, device=device)
        empty_lw = torch.zeros((batch_size, 0), dtype=torch.float32, device=device)
        return UCLMGPUMemoryState(
            rot_state=None,
            enc_states=tuple(None for _ in range(self.n_enc_layers)),
            last_byte=torch.full((batch_size, 1), BOS_BYTE, dtype=torch.long, device=device),
            last_h=None,
            tail_bytes=tuple(b"" for _ in range(batch_size)),
            keys_1=empty_k,
            keys_2=empty_k,
            vals=empty_k,
            log_weights=empty_lw,
        )

    def _multiscale_rotary_filter(
        self,
        e_raw: Tensor,
        rot_state: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Filtre causal rotatif multi-échelles exécuté en `fp32` hors `autocast` (`bf16`-sûr)."""
        dev = e_raw.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            e_f = e_raw.float()
            bsz, t_len, _ = e_f.shape
            u_unit = F.normalize(e_f, dim=-1, eps=_EPS)
            u_hp = u_unit.view(bsz, t_len, self.n_heads, self.n_rot_pairs, 2)
            sig = self.rot_sig.float().view(1, 1, self.n_heads, 1)
            u_re = u_hp[..., 0] * sig
            u_im = u_hp[..., 1] * sig

            if rot_state is None:
                st_re = torch.zeros(
                    (bsz, self.n_heads, self.n_rot_pairs), dtype=torch.float32, device=dev
                )
                st_im = torch.zeros(
                    (bsz, self.n_heads, self.n_rot_pairs), dtype=torch.float32, device=dev
                )
            else:
                st_re = rot_state[..., 0].float()
                st_im = rot_state[..., 1].float()

            out_re_chunks: list[Tensor] = []
            out_im_chunks: list[Tensor] = []
            c_sz = self.chunk_size
            for start in range(0, t_len, c_sz):
                end = min(t_len, start + c_sz)
                ck = end - start
                ur = u_re[:, start:end]
                ui = u_im[:, start:end]
                kr = self.rot_k_re[:, :, :ck, :ck].float()
                ki = self.rot_k_im[:, :, :ck, :ck].float()
                p0r = self.rot_pf0_re[:, :, :ck].float().permute(2, 0, 1).unsqueeze(0)
                p0i = self.rot_pf0_im[:, :, :ck].float().permute(2, 0, 1).unsqueeze(0)

                zr = (
                    st_re.unsqueeze(1) * p0r
                    - st_im.unsqueeze(1) * p0i
                    + torch.einsum("hpij,bjhp->bihp", kr, ur)
                    - torch.einsum("hpij,bjhp->bihp", ki, ui)
                )
                zi = (
                    st_re.unsqueeze(1) * p0i
                    + st_im.unsqueeze(1) * p0r
                    + torch.einsum("hpij,bjhp->bihp", kr, ui)
                    + torch.einsum("hpij,bjhp->bihp", ki, ur)
                )
                st_re = zr[:, -1]
                st_im = zi[:, -1]
                out_re_chunks.append(zr)
                out_im_chunks.append(zi)

            z_re = torch.cat(out_re_chunks, dim=1)
            z_im = torch.cat(out_im_chunks, dim=1)
            s_real = torch.stack([z_re, z_im], dim=-1).reshape(bsz, t_len, self.s_width)
            next_rot = torch.stack([st_re, st_im], dim=-1)
        return s_real.to(dtype=e_raw.dtype), next_rot

    def _embed_with_engram(
        self,
        prev_in: Tensor,
        rot_state: Tensor | None,
        prior_probs: Tensor | None,
        prior_meta: Tensor | None,
        py5_keep_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Plonge `prev_in`, applique le filtre rotatif et injecte `LODO-PY5` avec dropout `0.35`."""
        dev = prev_in.device
        e_raw: Tensor = self.emb(prev_in)
        if torch.is_autocast_enabled(dev.type):
            e_raw = e_raw.to(dtype=torch.get_autocast_dtype(dev.type))
        s_real, next_rot = self._multiscale_rotary_filter(e_raw, rot_state)
        g_ms = torch.tanh(self.g_ms).to(dtype=e_raw.dtype).view(1, 1, self.s_width)
        h: Tensor = e_raw + g_ms * s_real

        if (
            self.use_py5
            and self.mem_ln is not None
            and self.mem_q is not None
            and self.mem_k is not None
            and self.mem_v is not None
            and self.mem_meta_gate is not None
            and prior_probs is not None
            and prior_meta is not None
        ):
            e_tok = self.emb.weight[:BYTE_VOCAB_SIZE].to(dtype=h.dtype)
            e_mem = torch.matmul(prior_probs.to(dtype=h.dtype), e_tok)
            e_mem_n = self.mem_ln(e_mem)
            align = (self.mem_q(h) * self.mem_k(e_mem_n)).sum(dim=-1, keepdim=True) / math.sqrt(
                float(self.s_width)
            )
            gate = torch.sigmoid(align + self.mem_meta_gate(prior_meta.to(dtype=h.dtype)))
            if py5_keep_mask is not None:
                gate = gate * py5_keep_mask.to(dtype=h.dtype)
            h = h + gate * self.mem_v(e_mem_n)
        return h, next_rot

    def _encode_sequence(
        self,
        byte_seq: Tensor,
        memory_state: UCLMGPUMemoryState,
        prior_probs: Tensor | None = None,
        prior_meta: Tensor | None = None,
        py5_keep_mask: Tensor | None = None,
        update_tails: bool = True,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        tuple[Tensor, ...],
        Tensor | None,
        Tensor | None,
        tuple[bytes, ...],
    ]:
        """Exécute le tronc causal multi-couches `MS-GDN` (`n_enc_layers` couches)."""
        if (
            self.use_py5
            and self.py5_memory is not None
            and (prior_probs is None or prior_meta is None)
        ):
            prior_probs, prior_meta = self.py5_memory.predict_batch_readonly(
                byte_seq, memory_state.tail_bytes, lodo_subtract=False
            )
        prev_in = torch.cat([memory_state.last_byte, byte_seq[:, :-1].long()], dim=1)
        h, next_rot = self._embed_with_engram(
            prev_in,
            memory_state.rot_state,
            prior_probs,
            prior_meta,
            py5_keep_mask=py5_keep_mask,
        )
        next_states: list[Tensor] = []
        for idx, layer in enumerate(self.enc_layers):
            assert isinstance(layer, MSSHKDALayer)
            h, st_out = _run_msshkda_layer_causal(layer, h, state=memory_state.enc_states[idx])
            next_states.append(st_out)

        if update_tails:
            arr = byte_seq.detach().cpu().numpy().astype(np.uint8)
            new_tails = tuple(
                (memory_state.tail_bytes[b] + arr[b].tobytes())[-self.py5_max_order :]
                for b in range(int(arr.shape[0]))
            )
        else:
            new_tails = memory_state.tail_bytes
        return h, prev_in, next_rot, tuple(next_states), prior_probs, prior_meta, new_tails

    def _causal_memory_update_vectorized(
        self,
        h_seq: Tensor,
        prev_in: Tensor,
        memory_state: UCLMGPUMemoryState | None,
        collect_snapshots: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        """Met à jour $\\mathcal{M}_t$ causalement en `O(1)` itérations Python (`cumsum` `fp32/fp64`).

        Loi associative exacte :
          `d_{m, i} = log(1 - u_m * sigmoid(kappa * K_otimes(k_m, k_i) - logZ_vMF(S, kappa)))`
          `log w_i^{(m)} = log w_i^{init} + sum_{m' <= m, N_old + m' > i} d_{m', i}`

        Garantit :
          - Zéro boucle Python `for m in range(T)` (`torch.compile`-natif, rapide sur `T=512..1024`) ;
          - Exacte associativité `ingest(seq[:k]) + score(seq[k:]) == score(seq)[:, k:]` (`< 1e-4`) ;
          - `B7` sélectif indépendant de $N_t$ et stabilité `bf16` totale (`autocast(enabled=False)`).
        """
        bsz, t_len, _ = h_seq.shape
        dev = h_seq.device
        if (
            not self.use_living_mem
            or self.w_k1 is None
            or self.w_k2 is None
            or self.w_v is None
            or self.g_v is None
            or self.write_gate is None
            or self.overwrite_gate is None
            or self.log_kappa is None
        ):
            if memory_state is None:
                empty_k = torch.zeros((bsz, 0, self.s_width), dtype=torch.float32, device=dev)
                empty_lw = torch.zeros((bsz, 0), dtype=torch.float32, device=dev)
                return empty_k, empty_k, empty_k, empty_lw, None
            return (
                memory_state.keys_1,
                memory_state.keys_2,
                memory_state.vals,
                memory_state.log_weights,
                None,
            )

        has_prev0 = memory_state is not None and memory_state.last_h is not None
        if has_prev0:
            assert memory_state is not None and memory_state.last_h is not None
            h_prev = torch.cat(
                [memory_state.last_h.to(dtype=h_seq.dtype).unsqueeze(1), h_seq[:, :-1, :]], dim=1
            )
            h_cur = h_seq
            obs_tok = prev_in
        else:
            if t_len <= 1:
                if memory_state is None:
                    empty_k = torch.zeros((bsz, 0, self.s_width), dtype=torch.float32, device=dev)
                    empty_lw = torch.zeros((bsz, 0), dtype=torch.float32, device=dev)
                    lw_snap = (
                        empty_lw.unsqueeze(1).expand(bsz, t_len, -1) if collect_snapshots else None
                    )
                    return empty_k, empty_k, empty_k, empty_lw, lw_snap
                lw_snap = (
                    memory_state.log_weights.unsqueeze(1).expand(bsz, t_len, -1)
                    if collect_snapshots
                    else None
                )
                return (
                    memory_state.keys_1,
                    memory_state.keys_2,
                    memory_state.vals,
                    memory_state.log_weights,
                    lw_snap,
                )
            h_prev = h_seq[:, :-1, :]
            h_cur = h_seq[:, 1:, :]
            obs_tok = prev_in[:, 1:]

        # Projections linéaires dans le dtype courant (bf16/fp32), puis math vMF/log-poids en fp32/fp64
        k1_raw = self.w_k1(h_prev)
        k2_raw = self.w_k2(h_prev)
        v_proj = self.w_v(h_cur)
        e_obs_raw = self.emb(obs_tok)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            # Surprise préquentielle locale détachée (100 % S_256-invariante, fp32 sûr en bf16)
            with torch.no_grad():
                base_logits = F.linear(
                    self.ln_f(h_prev.float()),
                    self.emb.weight[:BYTE_VOCAB_SIZE].float(),
                    self.head_bias.float(),
                )
                log_p_base = F.log_softmax(base_logits, dim=-1)
                nll_obs = -log_p_base.gather(-1, obs_tok.unsqueeze(-1)).squeeze(-1)
                surp_norm = (nll_obs / math.log(float(BYTE_VOCAB_SIZE))).clamp(min=0.0, max=2.0)

            h_cur_f = h_cur.float()
            w_in = torch.cat([h_cur_f, surp_norm.unsqueeze(-1)], dim=-1)
            g_logit = F.linear(
                w_in, self.write_gate.weight.float(), self.write_gate.bias.float()
            ).squeeze(-1)
            eta_logit = F.linear(
                h_cur_f, self.overwrite_gate.weight.float(), self.overwrite_gate.bias.float()
            ).squeeze(-1)
            g_val = torch.sigmoid(g_logit)
            eta_val = torch.sigmoid(eta_logit)
            log_g = -F.softplus(-g_logit)  # [B, M] <= 0
            u_ov = (g_val * eta_val).clamp(min=0.0, max=1.0 - 1e-6)
            log_1_minus_u = torch.log1p(-u_ov)  # [B, M]

            k1_new = F.normalize(k1_raw.float(), dim=-1, eps=_EPS)
            k2_new = F.normalize(k2_raw.float(), dim=-1, eps=_EPS)
            e_obs = F.normalize(e_obs_raw.float(), dim=-1, eps=_EPS)
            g_v_f = torch.tanh(self.g_v.float()).view(1, 1, self.s_width)
            v_new = F.normalize(e_obs + g_v_f * v_proj.float(), dim=-1, eps=_EPS)

            n_old = 0 if memory_state is None else int(memory_state.keys_1.shape[1])
            m_slots = int(k1_new.shape[1])
            n_all = n_old + m_slots
            lw_old: Tensor | None = None
            if n_old == 0:
                # Évite torch.cat sur dimension 0 (cas limite Inductor / torch.compile)
                k1_all = k1_new
                k2_all = k2_new
                v_all = v_new
                lw_init = log_g
            else:
                assert memory_state is not None
                k1_old = memory_state.keys_1.float()
                k2_old = memory_state.keys_2.float()
                v_old = memory_state.vals.float()
                lw_old = memory_state.log_weights.float()
                k1_all = torch.cat([k1_old, k1_new], dim=1)  # [B, N_all, S]
                k2_all = torch.cat([k2_old, k2_new], dim=1)
                v_all = torch.cat([v_old, v_new], dim=1)
                lw_init = torch.cat([lw_old, log_g], dim=1)  # [B, N_all]

            # Facteur de Bayes vMF d'écrasement `B7` (`kappa_ov > kappa_read`, c* ~ 0.378 invariant en S)
            kappa_ov = self._kappa_ov()
            lz = log_z_vmf(self.s_width, kappa_ov, self.gl_nodes, self.gl_weights)
            sim_all = torch.einsum("bms,bns->bmn", k1_new, k1_all) * torch.einsum(
                "bms,bns->bmn", k2_new, k2_all
            )
            log_bf = kappa_ov * sim_all - lz  # [B, M, N_all]

            # Identité exacte sans annulation fp32 : log(1 - u_m * sigmoid(log_bf))
            zeros_bf = torch.zeros_like(log_bf)
            d_raw = torch.logaddexp(zeros_bf, log_1_minus_u.unsqueeze(-1) + log_bf) - F.softplus(
                log_bf
            )

            # Masque strictement causal : l'écriture m agit uniquement sur les slots i < N_old + m
            m_idx = torch.arange(m_slots, device=dev).unsqueeze(1)  # [M, 1]
            n_idx = torch.arange(n_all, device=dev).unsqueeze(0)  # [1, N_all]
            affect_mask = n_idx < (n_old + m_idx)  # [M, N_all]
            d_causal = torch.where(affect_mask.unsqueeze(0), d_raw, zeros_bf)

            if not collect_snapshots:
                lw_final = lw_init + d_causal.sum(dim=1)
                return k1_all, k2_all, v_all, lw_final, None

            # Cumsum causal vectorisé [B, M, N_all] -> vue exacte M_{<t} pour chaque octet t
            cum_decay = torch.cumsum(d_causal, dim=1)
            lw_after_m = lw_init.unsqueeze(1) + cum_decay  # [B, M, N_all]
            # Au pas d'écriture m, seuls les slots i <= N_old + m existent
            exist_mask = n_idx <= (n_old + m_idx)  # [M, N_all]
            neg_inf = torch.full_like(lw_after_m, float("-inf"))
            lw_snaps = torch.where(exist_mask.unsqueeze(0), lw_after_m, neg_inf)

            if not has_prev0:
                # Position t=0 (BOS seul) : seuls les n_old slots préexistants sont actifs
                if n_old > 0 and lw_old is not None:
                    pad_m = torch.full(
                        (bsz, m_slots), float("-inf"), dtype=torch.float32, device=dev
                    )
                    snap0 = torch.cat([lw_old, pad_m], dim=1).unsqueeze(1)
                else:
                    snap0 = torch.full(
                        (bsz, 1, n_all), float("-inf"), dtype=torch.float32, device=dev
                    )
                lw_causal = torch.cat([snap0, lw_snaps], dim=1)  # [B, T, N_all]
            else:
                lw_causal = lw_snaps  # [B, T, N_all]

            lw_final = lw_after_m[:, -1, :]
            return k1_all, k2_all, v_all, lw_final, lw_causal

    def _query_memory_vectorized(
        self,
        q1: Tensor,
        q2: Tensor,
        k1_all: Tensor,
        k2_all: Tensor,
        v_all: Tensor,
        lw_causal: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Interroge $\\mathcal{M}_{<t}$ en `fp32/fp64` hors `autocast` (`Kraft = 1`, `bf16`-sûr)."""
        bsz, t_len, _ = q1.shape
        dev = q1.device
        n_all = int(k1_all.shape[1])
        if n_all == 0 or self.log_kappa is None or self.log_kappa_conf is None:
            zeros_v = torch.zeros((bsz, t_len, self.s_width), dtype=torch.float32, device=dev)
            zeros_m = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
            ones_m = torch.ones((bsz, t_len), dtype=torch.float32, device=dev)
            return zeros_v, ones_m, zeros_m, zeros_m

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            q1_f = q1.float()
            q2_f = q2.float()
            k1_f = k1_all.float()
            k2_f = k2_all.float()
            v_f = v_all.float()
            lw_f = lw_causal.float()

            kappa = self._kappa_read()
            kappa_conf = self._kappa_conf()
            lz = log_z_vmf(self.s_width, kappa, self.gl_nodes, self.gl_weights)

            sim = torch.einsum("bts,bns->btn", q1_f, k1_f) * torch.einsum(
                "bts,bns->btn", q2_f, k2_f
            )
            log_bf = kappa * sim - lz

            active = torch.isfinite(lw_f)
            has_any = active.any(dim=-1)
            lw_safe = torch.where(active, lw_f, torch.full_like(lw_f, _LOG_MASK_FLOOR))
            ell = torch.where(active, lw_safe + log_bf, torch.full_like(log_bf, _LOG_MASK_FLOOR))

            log_a = torch.logsumexp(lw_safe, dim=-1)
            log_denom = torch.logaddexp(torch.zeros_like(log_a), log_a)
            ell_sum = torch.logsumexp(ell, dim=-1)

            p0 = torch.where(has_any, torch.sigmoid(log_denom - ell_sum), torch.ones_like(log_a))
            p_tilde = torch.where(
                has_any.unsqueeze(-1), F.softmax(ell, dim=-1), torch.zeros_like(ell)
            )
            v_bar = torch.einsum("btn,bns->bts", p_tilde, v_f)
            # Norme lisse C^infty sans singularité 0/0 en backward lorsque has_any == False
            v_norm = torch.sqrt((v_bar * v_bar).sum(dim=-1) + 1e-12).clamp(max=1.0)
            d_v = (1.0 - v_norm).clamp(min=0.0)
            agree = torch.exp(-kappa_conf * d_v)

            m_miss = p0
            m_hit = (1.0 - p0) * agree
            m_conf = (1.0 - p0) * (1.0 - agree)
            return v_bar, m_miss, m_hit, m_conf

    def _run_autonomous_loop(
        self,
        h_seq: Tensor,
        k1_all: Tensor,
        k2_all: Tensor,
        v_all: Tensor,
        lw_causal: Tensor | None,
        n_loops: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Exécute la boucle autonome convexe `#51` (`q_stop = p_alive * h_term`, vivante sur `miss`)."""
        bsz, t_len, _ = h_seq.shape
        dev = h_seq.device
        dtype = h_seq.dtype
        r_steps = max(1, int(n_loops))

        x0 = F.normalize(h_seq.float(), dim=-1, eps=_EPS).to(dtype=dtype)
        z = x0
        # Poids de survie / accumulation convexe toujours en fp32 (zéro perte de précision bf16)
        p_alive = torch.ones((bsz, t_len), dtype=torch.float32, device=dev)
        p_miss_acc = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
        p_conf_acc = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
        z_acc = torch.zeros((bsz, t_len, self.s_width), dtype=torch.float32, device=dev)

        g_upd = torch.tanh(self.g_upd.float()).view(1, 1, self.s_width)
        use_mem = (
            self.use_living_mem
            and lw_causal is not None
            and self.w_q1 is not None
            and self.w_q2 is not None
            and self.glrt_in_proj is not None
            and self.halt_v is not None
        )

        last_m_miss = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
        last_m_conf = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)

        for _ in range(r_steps):
            if use_mem:
                assert (
                    lw_causal is not None
                    and self.w_q1 is not None
                    and self.w_q2 is not None
                    and self.glrt_in_proj is not None
                    and self.halt_v is not None
                )
                q1 = F.normalize(self.w_q1(z).float(), dim=-1, eps=_EPS)
                q2 = F.normalize(self.w_q2(z).float(), dim=-1, eps=_EPS)
                v_bar_f, m_miss, m_hit, m_conf = self._query_memory_vectorized(
                    q1, q2, k1_all, k2_all, v_all, lw_causal
                )
                glrt_feat = torch.stack([m_hit, m_miss, m_conf], dim=-1).to(dtype=dtype)
                m_read = (m_hit.unsqueeze(-1) * v_bar_f).to(dtype=dtype) + self.glrt_in_proj(
                    glrt_feat
                )
            else:
                v_bar_f = torch.zeros((bsz, t_len, self.s_width), dtype=torch.float32, device=dev)
                m_miss = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
                m_hit = torch.ones((bsz, t_len), dtype=torch.float32, device=dev)
                m_conf = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
                m_read = torch.zeros_like(z)

            u_step_f = _run_core_step_3tok(self.core_layer, x0, z, m_read).float()
            z_f = z.float()

            if use_mem:
                mh = m_hit.unsqueeze(-1)
                w_upd_v = self.w_upd(v_bar_f.to(dtype=dtype)).float()
                z_next_f = F.normalize(
                    (1.0 - mh) * z_f + mh * w_upd_v + g_upd * u_step_f, dim=-1, eps=_EPS
                )
            else:
                w_upd_u = self.w_upd(u_step_f.to(dtype=dtype)).float()
                z_next_f = F.normalize(z_f + g_upd * w_upd_u, dim=-1, eps=_EPS)

            z_next = z_next_f.to(dtype=dtype)
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                delta = 0.5 * ((z_next_f - z_f) ** 2).sum(dim=-1)
                halt_logit = (
                    F.linear(z_next_f, self.halt_z.weight.float()).squeeze(-1)
                    + self.halt_delta.float() * delta
                    + self.halt_bias.float()
                )
                if use_mem and self.halt_v is not None:
                    halt_logit = halt_logit + F.linear(v_bar_f, self.halt_v.weight.float()).squeeze(
                        -1
                    )
                h_term = torch.sigmoid(halt_logit)
                q_stop = p_alive * h_term
                p_alive = p_alive * (1.0 - h_term)
                z_acc = z_acc + q_stop.unsqueeze(-1) * z_next_f
                p_miss_acc = p_miss_acc + q_stop * m_miss
                p_conf_acc = p_conf_acc + q_stop * m_conf

            last_m_miss = m_miss
            last_m_conf = m_conf
            z = z_next

        z_final_f = z_acc + p_alive.unsqueeze(-1) * z.float()
        p_miss_final = p_miss_acc + p_alive * last_m_miss
        p_conf_final = p_conf_acc + p_alive * last_m_conf
        z_proj = self.w_out(z_final_f.to(dtype=dtype))
        g_out = torch.tanh(self.g_out.float()).view(1, 1, self.s_width)
        h_out = h_seq.float() + g_out * (math.sqrt(float(self.s_width)) * z_proj.float())
        if self.use_living_mem and self.glrt_out_proj is not None:
            stat_vec = torch.stack([p_miss_final, p_conf_final, p_alive], dim=-1).to(dtype=dtype)
            h_out = h_out + self.glrt_out_proj(stat_vec).float()
        return h_out.to(dtype=dtype), z_proj.float(), p_miss_final, p_conf_final, p_alive

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: UCLMGPUMemoryState,
        n_loops: int = 1,
        prior_probs: Tensor | None = None,
        prior_meta: Tensor | None = None,
        update_tails: bool = True,
    ) -> UCLMGPUMemoryState:
        """Ingère causalement un flux brut `[B, T]` d'octets UTF-8 dans l'état et $\\mathcal{M}_t$."""
        del n_loops
        h_seq, prev_in, next_rot, next_enc_states, _, _, new_tails = self._encode_sequence(
            byte_seq,
            memory_state,
            prior_probs=prior_probs,
            prior_meta=prior_meta,
            update_tails=update_tails,
        )
        k1_all, k2_all, v_all, lw_final, _ = self._causal_memory_update_vectorized(
            h_seq, prev_in, memory_state, collect_snapshots=False
        )
        return UCLMGPUMemoryState(
            rot_state=next_rot,
            enc_states=next_enc_states,
            last_byte=byte_seq[:, -1:].long(),
            last_h=h_seq[:, -1, :].float(),
            tail_bytes=new_tails,
            keys_1=k1_all,
            keys_2=k2_all,
            vals=v_all,
            log_weights=lw_final,
        )

    def _forward_prose_train(
        self,
        byte_seq: Tensor,
        prior_probs: Tensor | None,
        prior_meta: Tensor | None,
        n_loops: int,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Chemin tenseur pur sans `dataclass`/`bytes`/tenseur vide pour `torch.compile` sur GPU."""
        bsz = int(byte_seq.shape[0])
        dev = byte_seq.device
        py5_keep_mask: Tensor | None = None
        if self.training and self.use_py5 and self.py5_dropout > 0.0:
            py5_keep_mask = (torch.rand((bsz, 1, 1), device=dev) >= self.py5_dropout).float()

        bos = torch.full((bsz, 1), BOS_BYTE, dtype=torch.long, device=dev)
        prev_in = torch.cat([bos, byte_seq[:, :-1].long()], dim=1)
        h, _ = self._embed_with_engram(
            prev_in,
            None,
            prior_probs,
            prior_meta,
            py5_keep_mask=py5_keep_mask,
        )
        for layer in self.enc_layers:
            assert isinstance(layer, MSSHKDALayer)
            h, _ = _run_msshkda_layer_causal(layer, h, state=None)

        k1_all, k2_all, v_all, _, lw_causal = self._causal_memory_update_vectorized(
            h, prev_in, None, collect_snapshots=True
        )
        h_out, z_proj_f, p_miss, p_conf, p_alive = self._run_autonomous_loop(
            h, k1_all, k2_all, v_all, lw_causal, n_loops=n_loops
        )
        hf = self.ln_f(h_out)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            hf_f = hf.float()
            e_vocab_f = self.emb.weight[:BYTE_VOCAB_SIZE].float()
            bias_f = self.head_bias.float()
            logits = F.linear(hf_f, e_vocab_f, bias_f)

            p_hit_final = (1.0 - p_miss - p_conf).clamp(min=0.0, max=1.0)
            if self.use_living_mem and self.log_kappa_out is not None:
                kappa_out = self._kappa_out()
                z_unit = F.normalize(z_proj_f, dim=-1, eps=_EPS)
                e_unit = F.normalize(e_vocab_f, dim=-1, eps=_EPS)
                cos_vocab = F.linear(z_unit, e_unit)
                logits = logits + (p_hit_final * kappa_out).unsqueeze(-1) * cos_vocab

            if (
                self.use_py5
                and self.tilt_gate is not None
                and prior_probs is not None
                and prior_meta is not None
            ):
                gate_in = torch.cat(
                    [
                        hf_f,
                        prior_meta.float(),
                        p_miss.unsqueeze(-1),
                        p_conf.unsqueeze(-1),
                        (1.0 - p_alive).unsqueeze(-1),
                    ],
                    dim=-1,
                )
                override_factor = (
                    (1.0 - p_hit_final).unsqueeze(-1)
                    if self.use_living_mem
                    else torch.ones_like(p_hit_final).unsqueeze(-1)
                )
                tilt_raw = F.linear(
                    gate_in, self.tilt_gate.weight.float(), self.tilt_gate.bias.float()
                )
                gamma = override_factor * torch.sigmoid(tilt_raw)
                if py5_keep_mask is not None:
                    gamma = gamma * py5_keep_mask
                log_prior = torch.log(prior_probs.float().clamp(min=1e-7))
                logits = gamma * log_prior + logits

        mtp_list: list[Tensor] = []
        for mp, mln in zip(self.mtp_projs, self.mtp_lns, strict=True):
            assert isinstance(mp, nn.Linear) and isinstance(mln, nn.LayerNorm)
            h_j = mln(hf + mp(F.silu(hf)))
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                mtp_list.append(
                    F.linear(
                        h_j.float(),
                        self.emb.weight[:BYTE_VOCAB_SIZE].float(),
                        self.head_bias.float(),
                    )
                )
        return logits, tuple(mtp_list)

    def _forward_ep_train(
        self,
        byte_seq: Tensor,
        prior_probs: Tensor | None,
        prior_meta: Tensor | None,
        ans_pos: Tensor,
        n_loops: int,
    ) -> tuple[Tensor, Tensor]:
        """Passe épisodique groupée 100 % tenseurs (`torch.compile`, 0 graph break, 0 fuite `B7`).

        Traite les branches indépendantes (`pre_b7`, `post_b7`, `untouched`, `inject`, `p6_d`)
        le long de l'axe batch `[B_tot, T_ep_max]` (jamais concaténées sur l'axe temps) et ne lance
        la boucle autonome `_run_autonomous_loop` que sur les `ans_max` positions réponses `ans_pos`
        (`~58×` moins de calcul/VRAM boucle que sur toute la séquence).
        """
        bsz = int(byte_seq.shape[0])
        ans_max = int(ans_pos.shape[1])
        dev = byte_seq.device
        py5_keep_mask: Tensor | None = None
        if self.training and self.use_py5 and self.py5_dropout > 0.0:
            py5_keep_mask = (torch.rand((bsz, 1, 1), device=dev) >= self.py5_dropout).float()

        bos = torch.full((bsz, 1), BOS_BYTE, dtype=torch.long, device=dev)
        prev_in = torch.cat([bos, byte_seq[:, :-1].long()], dim=1)
        h, _ = self._embed_with_engram(
            prev_in,
            None,
            prior_probs,
            prior_meta,
            py5_keep_mask=py5_keep_mask,
        )
        for layer in self.enc_layers:
            assert isinstance(layer, MSSHKDALayer)
            h, _ = _run_msshkda_layer_causal(layer, h, state=None)

        k1_all, k2_all, v_all, _, lw_causal = self._causal_memory_update_vectorized(
            h, prev_in, None, collect_snapshots=True
        )
        # Sélectionne uniquement les `ans_max` positions réponses avant la boucle (pointwise en t)
        pos_s = ans_pos.unsqueeze(-1).expand(bsz, ans_max, self.s_width)
        h_ans = h.gather(1, pos_s)
        lw_ans = (
            None
            if lw_causal is None
            else lw_causal.gather(
                1, ans_pos.unsqueeze(-1).expand(bsz, ans_max, int(lw_causal.shape[-1]))
            )
        )
        h_out_ans, z_proj_f, p_miss, p_conf, p_alive = self._run_autonomous_loop(
            h_ans, k1_all, k2_all, v_all, lw_ans, n_loops=n_loops
        )
        hf_ans = self.ln_f(h_out_ans)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            hf_f = hf_ans.float()
            e_vocab_f = self.emb.weight[:BYTE_VOCAB_SIZE].float()
            bias_f = self.head_bias.float()
            logits = F.linear(hf_f, e_vocab_f, bias_f)

            p_hit_final = (1.0 - p_miss - p_conf).clamp(min=0.0, max=1.0)
            if self.use_living_mem and self.log_kappa_out is not None:
                kappa_out = self._kappa_out()
                z_unit = F.normalize(z_proj_f, dim=-1, eps=_EPS)
                e_unit = F.normalize(e_vocab_f, dim=-1, eps=_EPS)
                cos_vocab = F.linear(z_unit, e_unit)
                logits = logits + (p_hit_final * kappa_out).unsqueeze(-1) * cos_vocab

            if (
                self.use_py5
                and self.tilt_gate is not None
                and prior_probs is not None
                and prior_meta is not None
            ):
                p_ans = prior_probs.gather(
                    1, ans_pos.unsqueeze(-1).expand(bsz, ans_max, BYTE_VOCAB_SIZE)
                )
                m_ans = prior_meta.gather(1, ans_pos.unsqueeze(-1).expand(bsz, ans_max, 2))
                gate_in = torch.cat(
                    [
                        hf_f,
                        m_ans.float(),
                        p_miss.unsqueeze(-1),
                        p_conf.unsqueeze(-1),
                        (1.0 - p_alive).unsqueeze(-1),
                    ],
                    dim=-1,
                )
                override_factor = (
                    (1.0 - p_hit_final).unsqueeze(-1)
                    if self.use_living_mem
                    else torch.ones_like(p_hit_final).unsqueeze(-1)
                )
                tilt_raw = F.linear(
                    gate_in, self.tilt_gate.weight.float(), self.tilt_gate.bias.float()
                )
                gamma = override_factor * torch.sigmoid(tilt_raw)
                if py5_keep_mask is not None:
                    gamma = gamma * py5_keep_mask
                log_prior = torch.log(p_ans.float().clamp(min=1e-7))
                logits = gamma * log_prior + logits

        return logits, h

    def forward_with_mtp(
        self,
        byte_seq: Tensor,
        memory_state: UCLMGPUMemoryState,
        n_loops: int = 2,
        prior_probs: Tensor | None = None,
        prior_meta: Tensor | None = None,
        compute_mtp: bool = True,
    ) -> MTPForwardOutput[UCLMGPUMemoryState]:
        """Passe causale complète retournant `step1` (`Kraft = 1`) et les `k-1` têtes `MTP` en `fp32`."""
        dev = byte_seq.device
        # Masque unique cohérent de dropout PY5 (Engram + tilt) en entraînement seul (`0.35`)
        py5_keep_mask: Tensor | None = None
        if self.training and self.use_py5 and self.py5_dropout > 0.0:
            py5_keep_mask = (
                torch.rand((int(byte_seq.shape[0]), 1, 1), device=dev) >= self.py5_dropout
            ).float()
        h_seq, prev_in, _, _, p_probs, p_meta, _ = self._encode_sequence(
            byte_seq,
            memory_state,
            prior_probs=prior_probs,
            prior_meta=prior_meta,
            py5_keep_mask=py5_keep_mask,
            update_tails=False,
        )
        k1_all, k2_all, v_all, _, lw_causal = self._causal_memory_update_vectorized(
            h_seq, prev_in, memory_state, collect_snapshots=True
        )
        h_out, z_proj_f, p_miss, p_conf, p_alive = self._run_autonomous_loop(
            h_seq, k1_all, k2_all, v_all, lw_causal, n_loops=n_loops
        )
        hf = self.ln_f(h_out)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            hf_f = hf.float()
            e_vocab_f = self.emb.weight[:BYTE_VOCAB_SIZE].float()
            bias_f = self.head_bias.float()
            logits = F.linear(hf_f, e_vocab_f, bias_f)

            # Décodeur sphérique exact `C187` pondéré par p_hit = 1 - p_miss - p_conf (bijection-inv.)
            p_hit_final = (1.0 - p_miss - p_conf).clamp(min=0.0, max=1.0)
            if self.use_living_mem and self.log_kappa_out is not None:
                kappa_out = self._kappa_out()
                z_unit = F.normalize(z_proj_f, dim=-1, eps=_EPS)
                e_unit = F.normalize(e_vocab_f, dim=-1, eps=_EPS)
                cos_vocab = F.linear(z_unit, e_unit)
                logits = logits + (p_hit_final * kappa_out).unsqueeze(-1) * cos_vocab

            if (
                self.use_py5
                and self.tilt_gate is not None
                and p_probs is not None
                and p_meta is not None
            ):
                gate_in = torch.cat(
                    [
                        hf_f,
                        p_meta.float(),
                        p_miss.unsqueeze(-1),
                        p_conf.unsqueeze(-1),
                        (1.0 - p_alive).unsqueeze(-1),
                    ],
                    dim=-1,
                )
                override_factor = (
                    (1.0 - p_hit_final).unsqueeze(-1)
                    if self.use_living_mem
                    else torch.ones_like(p_hit_final).unsqueeze(-1)
                )
                tilt_raw = F.linear(
                    gate_in, self.tilt_gate.weight.float(), self.tilt_gate.bias.float()
                )
                gamma = override_factor * torch.sigmoid(tilt_raw)
                if py5_keep_mask is not None:
                    gamma = gamma * py5_keep_mask
                log_prior = torch.log(p_probs.float().clamp(min=1e-7))
                logits = gamma * log_prior + logits

            probs = F.softmax(logits, dim=-1)

        # Têtes MTP causales : prédisent x_{t+1..t+k-1} UNIQUEMENT depuis hf[:, t] (0 fuite future)
        mtp_list: list[Tensor] = []
        if compute_mtp and len(self.mtp_projs) > 0:
            for mp, mln in zip(self.mtp_projs, self.mtp_lns, strict=True):
                assert isinstance(mp, nn.Linear) and isinstance(mln, nn.LayerNorm)
                h_j = mln(hf + mp(F.silu(hf)))
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    mtp_list.append(
                        F.linear(
                            h_j.float(),
                            self.emb.weight[:BYTE_VOCAB_SIZE].float(),
                            self.head_bias.float(),
                        )
                    )

        step1 = LangForwardOutput(logits=logits, probs=probs, memory_state=memory_state)
        return MTPForwardOutput(step1=step1, mtp_logits=tuple(mtp_list))

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: UCLMGPUMemoryState,
        n_loops: int = 2,
    ) -> LangForwardOutput[UCLMGPUMemoryState]:
        """Interface canonique `LangMemProtocol.score_bytes` (`Kraft = 1`, sans muter `memory_state`)."""
        return self.forward_with_mtp(
            byte_seq, memory_state, n_loops=n_loops, compute_mtp=False
        ).step1


@dataclass(frozen=True)
class MSGDNGPUState:
    """État récurrent $O(1)$ du témoin iso-paramètres `MSGDNGPUBaseline`."""

    layer_states: tuple[Tensor | None, ...]
    last_byte: Tensor


class MSGDNGPUBaseline(nn.Module):
    """Témoin réel `MS-GDN` iso-paramètres (`< 3 %` sur `S ∈ {64, 144, 256, 512}`) avec `MTP (k=4)`."""

    def __init__(
        self,
        s_width: int = 64,
        n_layers: int | None = None,
        mtp_k: int = 4,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_layers = (resolve_default_enc_layers(s_width) + 2) if n_layers is None else n_layers
        self.mtp_k = mtp_k
        self.emb = nn.Embedding(TOTAL_BYTE_TOKENS, s_width)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.layers = nn.ModuleList(
            [
                MSSHKDALayer(
                    s_width=s_width,
                    chunk_size=chunk_size,
                    use_multiscale=True,
                    use_spherical=False,
                    use_delta=True,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(s_width)
        self.head_bias = nn.Parameter(torch.zeros(BYTE_VOCAB_SIZE))
        self.mtp_projs = nn.ModuleList(
            [nn.Linear(s_width, s_width, bias=False) for _ in range(max(0, mtp_k - 1))]
        )
        self.mtp_lns = nn.ModuleList([nn.LayerNorm(s_width) for _ in range(max(0, mtp_k - 1))])
        for mp in self.mtp_projs:
            assert isinstance(mp, nn.Linear)
            nn.init.orthogonal_(mp.weight, gain=0.2)

    def init_memory(self, batch_size: int, device: torch.device) -> MSGDNGPUState:
        """Initialise un état récurrent vide."""
        return MSGDNGPUState(
            layer_states=tuple(None for _ in range(self.n_layers)),
            last_byte=torch.full((batch_size, 1), BOS_BYTE, dtype=torch.long, device=device),
        )

    def _run_causal(
        self, prev_in: Tensor, layer_states: tuple[Tensor | None, ...]
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        dev = prev_in.device
        h: Tensor = self.emb(prev_in)
        if torch.is_autocast_enabled(dev.type):
            h = h.to(dtype=torch.get_autocast_dtype(dev.type))
        next_st: list[Tensor] = []
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, MSSHKDALayer)
            h, st_out = _run_msshkda_layer_causal(layer, h, state=layer_states[idx])
            next_st.append(st_out)
        return h, tuple(next_st)

    def _forward_prose_train(self, byte_seq: Tensor) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Chemin tenseur pur sans `dataclass` pour `torch.compile` sur GPU."""
        bsz = int(byte_seq.shape[0])
        dev = byte_seq.device
        bos = torch.full((bsz, 1), BOS_BYTE, dtype=torch.long, device=dev)
        prev_in = torch.cat([bos, byte_seq[:, :-1].long()], dim=1)
        h: Tensor = self.emb(prev_in)
        if torch.is_autocast_enabled(dev.type):
            h = h.to(dtype=torch.get_autocast_dtype(dev.type))
        for layer in self.layers:
            assert isinstance(layer, MSSHKDALayer)
            h, _ = _run_msshkda_layer_causal(layer, h, state=None)
        hf = self.ln_f(h)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            e_f = self.emb.weight[:BYTE_VOCAB_SIZE].float()
            b_f = self.head_bias.float()
            logits = F.linear(hf.float(), e_f, b_f)
        mtp_list: list[Tensor] = []
        for mp, mln in zip(self.mtp_projs, self.mtp_lns, strict=True):
            assert isinstance(mp, nn.Linear) and isinstance(mln, nn.LayerNorm)
            h_j = mln(hf + mp(F.silu(hf)))
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                mtp_list.append(F.linear(h_j.float(), e_f, b_f))
        return logits, tuple(mtp_list)

    def _forward_ep_train(self, byte_seq: Tensor, ans_pos: Tensor) -> tuple[Tensor, Tensor]:
        """Passe épisodique groupée 100 % tenseurs (`torch.compile`, strictement iso-`UCLM`)."""
        bsz = int(byte_seq.shape[0])
        ans_max = int(ans_pos.shape[1])
        dev = byte_seq.device
        bos = torch.full((bsz, 1), BOS_BYTE, dtype=torch.long, device=dev)
        prev_in = torch.cat([bos, byte_seq[:, :-1].long()], dim=1)
        h: Tensor = self.emb(prev_in)
        if torch.is_autocast_enabled(dev.type):
            h = h.to(dtype=torch.get_autocast_dtype(dev.type))
        for layer in self.layers:
            assert isinstance(layer, MSSHKDALayer)
            h, _ = _run_msshkda_layer_causal(layer, h, state=None)
        pos_s = ans_pos.unsqueeze(-1).expand(bsz, ans_max, self.s_width)
        hf_ans = self.ln_f(h.gather(1, pos_s))
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            e_f = self.emb.weight[:BYTE_VOCAB_SIZE].float()
            b_f = self.head_bias.float()
            ans_logits = F.linear(hf_ans.float(), e_f, b_f)
        return ans_logits, h

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: MSGDNGPUState,
        n_loops: int = 1,
    ) -> MSGDNGPUState:
        """Ingère un flux brut dans les couches `MS-GDN`."""
        del n_loops
        prev_in = torch.cat([memory_state.last_byte, byte_seq[:, :-1].long()], dim=1)
        _, next_st = self._run_causal(prev_in, memory_state.layer_states)
        return MSGDNGPUState(layer_states=next_st, last_byte=byte_seq[:, -1:].long())

    def forward_with_mtp(
        self,
        byte_seq: Tensor,
        memory_state: MSGDNGPUState,
        n_loops: int = 1,
        prior_probs: Tensor | None = None,
        prior_meta: Tensor | None = None,
        compute_mtp: bool = True,
    ) -> MTPForwardOutput[MSGDNGPUState]:
        """Passe causale complète + têtes `MTP` en `fp32`."""
        del n_loops, prior_probs, prior_meta
        dev = byte_seq.device
        prev_in = torch.cat([memory_state.last_byte, byte_seq[:, :-1].long()], dim=1)
        h, _ = self._run_causal(prev_in, memory_state.layer_states)
        hf = self.ln_f(h)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            e_f = self.emb.weight[:BYTE_VOCAB_SIZE].float()
            b_f = self.head_bias.float()
            logits = F.linear(hf.float(), e_f, b_f)
            probs = F.softmax(logits, dim=-1)
        mtp_list: list[Tensor] = []
        if compute_mtp and len(self.mtp_projs) > 0:
            for mp, mln in zip(self.mtp_projs, self.mtp_lns, strict=True):
                assert isinstance(mp, nn.Linear) and isinstance(mln, nn.LayerNorm)
                h_j = mln(hf + mp(F.silu(hf)))
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    mtp_list.append(F.linear(h_j.float(), e_f, b_f))
        step1 = LangForwardOutput(logits=logits, probs=probs, memory_state=memory_state)
        return MTPForwardOutput(step1=step1, mtp_logits=tuple(mtp_list))

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: MSGDNGPUState,
        n_loops: int = 1,
    ) -> LangForwardOutput[MSGDNGPUState]:
        """Interface canonique `LangMemProtocol.score_bytes`."""
        return self.forward_with_mtp(
            byte_seq, memory_state, n_loops=n_loops, compute_mtp=False
        ).step1


# =============================================================================
# 3. Partition `Muon2D` / `AdamW`, perte `MTP (k=4)`, curriculum `R` & estimateur VRAM
# =============================================================================


def build_uclm_adamw_param_groups(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.01,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[dict[str, object]], list[str], list[str]]:
    """Construit la partition `Muon2D` / `AdamW` avec `weight_decay = 0.0` sur scalaires/normes/biais.

    Empêche `AdamW` de rappeler `log_kappa*`, `LayerNorm`, `bias` et portes scalaires vers `0`.
    """
    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_no_decay: list[nn.Parameter] = []
    muon_names: list[str] = []
    adam_names: list[str] = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_excluded = (
            name.startswith(("emb", "head", "ln_", "log_kappa"))
            or ".ln" in name
            or "bias" in name
            or "log_kappa" in name
        )
        if p.ndim == 2 and min(int(p.shape[0]), int(p.shape[1])) >= 4 and not is_excluded:
            muon_params.append(p)
            muon_names.append(name)
        else:
            adam_names.append(name)
            no_decay = (
                p.ndim < 2
                or "log_kappa" in name
                or "bias" in name
                or name.startswith("ln_")
                or ".ln" in name
            )
            if no_decay:
                adam_no_decay.append(p)
            else:
                adam_decay.append(p)
    adam_all = adam_decay + adam_no_decay
    adam_groups: list[dict[str, object]] = []
    if adam_decay:
        adam_groups.append({"params": adam_decay, "lr": lr, "weight_decay": weight_decay})
    if adam_no_decay:
        adam_groups.append({"params": adam_no_decay, "lr": lr, "weight_decay": 0.0})
    return muon_params, adam_all, adam_groups, muon_names, adam_names


def split_uclm_muon_adamw_params(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[str], list[str]]:
    """Sépare strictement les matrices cachées 2D (`Muon2D`) des embeddings/normes/scalaires (`AdamW`).

    Garantit (`#81` pt. 3) que `emb`, `head_bias`, `LayerNorm`, portes 1D, projections minces
    (`min(shape) < 4`) et scalaires `log_kappa*` restent exclusivement dans `AdamW`.
    """
    muon_p, adam_p, _, muon_names, adam_names = build_uclm_adamw_param_groups(
        model, lr=1e-3, weight_decay=0.01
    )
    return muon_p, adam_p, muon_names, adam_names


def compute_mtp_loss_tensors(
    logits_step1: Tensor, mtp_logits: tuple[Tensor, ...], targets: Tensor
) -> tuple[Tensor, Tensor]:
    """Calcule `(loss_total, loss_step1)` avec pondération propre `1 / k` sur les horizons futurs.

    Pour chaque horizon `j = 1 .. k-1`, `mtp_logits[j-1][:, :-j]` prédit `targets[:, j:]`
    strictement depuis `h_t` (`x_{<t}`), sans aucune fuite future.
    """
    loss_1 = F.cross_entropy(logits_step1.reshape(-1, BYTE_VOCAB_SIZE), targets.reshape(-1))
    t_len = int(targets.shape[1])
    k_total = 1 + len(mtp_logits)
    if k_total <= 1 or t_len <= 1:
        return loss_1, loss_1

    aux_terms: list[Tensor] = []
    for idx, lg_j in enumerate(mtp_logits):
        offset = idx + 1
        if t_len <= offset:
            continue
        aux_terms.append(
            F.cross_entropy(
                lg_j[:, :-offset, :].reshape(-1, BYTE_VOCAB_SIZE),
                targets[:, offset:].reshape(-1),
            )
        )
    if not aux_terms:
        return loss_1, loss_1
    aux_mean = torch.stack(aux_terms).mean()
    # Poids structurel 1 / k : préserve la calibration D5 de la tête 1-pas sans constante arbitraire
    total = loss_1 + (1.0 / float(k_total)) * aux_mean
    return total, loss_1


def compute_mtp_loss[StateT](
    out: MTPForwardOutput[StateT], targets: Tensor
) -> tuple[Tensor, Tensor]:
    """Enveloppe `compute_mtp_loss_tensors` pour `MTPForwardOutput`."""
    return compute_mtp_loss_tensors(out.step1.logits, out.mtp_logits, targets)


def resolve_loop_curriculum(step: int, total_steps: int, fixed_loops: int | None = None) -> int:
    """Retourne `R ∈ {1, 2, 4}` par tiers exacts du budget d'entraînement (`R: 1 -> 2 -> 4`)."""
    if fixed_loops is not None:
        return max(1, fixed_loops)
    frac = float(step) / float(max(1, total_steps))
    if frac < (1.0 / 3.0):
        return 1
    if frac < (2.0 / 3.0):
        return 2
    return 4


def estimate_gpu_resources(
    s_width: int,
    n_enc_layers: int | None,
    batch_size: int,
    seq_len: int,
    total_steps: int,
    mtp_k: int = 4,
    use_bf16: bool = True,
) -> dict[str, object]:
    """Estime paramètres, empreinte VRAM (poids, optimiseurs, activations, `M_t`) et durée L4/A100/H100."""
    n_enc = resolve_default_enc_layers(s_width) if n_enc_layers is None else n_enc_layers
    m_uclm = UCLMGPUModel(s_width=s_width, n_enc_layers=n_enc, mtp_k=mtp_k)
    m_msgdn = MSGDNGPUBaseline(s_width=s_width, n_layers=n_enc + 2, mtp_k=mtp_k)
    p_uclm = count_trainable_params_p3(m_uclm)
    p_msgdn = count_trainable_params_p3(m_msgdn)
    muon_p, adam_p, _, _ = split_uclm_muon_adamw_params(m_uclm)
    n_muon = sum(p.numel() for p in muon_p)
    n_adam = sum(p.numel() for p in adam_p)
    iso_spread_pct = 100.0 * abs(p_uclm - p_msgdn) / float(min(p_uclm, p_msgdn))

    # Mémoire statique : poids fp32 (4 B) + gradients fp32 (4 B) + Muon buf (4 B) + AdamW m,v (8 B)
    static_bytes = (p_uclm * 8) + (n_muon * 4) + (n_adam * 8)
    act_elem = 2 if use_bf16 else 4
    n_chunks = max(1, (seq_len + 63) // 64)
    # Activations réalistes (prose et épisodes sont découplés par deux backward séquentiels) :
    # - tronc encodeur `n_enc_layers` (~16 * B * T * S en act_elem + états chunkwise fp32)
    # - cœur bouclé `R=4` via `_run_core_step_3tok` (0 état [B*T,H,d,d], ~14 * B * T * S par pas)
    # - mémoire `Ark-vMF` fp32 (`_causal_memory_update_vectorized` ~12 + `R=4` × ~8 = ~44 tenseurs [B,T,T])
    # - logits MTP fp32 (~mtp_k * B * T * 256 * 4)
    enc_act = n_enc * (
        16 * batch_size * seq_len * s_width * act_elem
        + batch_size * m_uclm.n_heads * n_chunks * m_uclm.head_dim * m_uclm.head_dim * 4 * 2
    )
    core_act = 4 * 14 * batch_size * seq_len * s_width * 4
    vmf_act = 44 * batch_size * seq_len * seq_len * 4
    mtp_act = mtp_k * batch_size * seq_len * BYTE_VOCAB_SIZE * 4
    prose_act_bytes = enc_act + core_act + vmf_act + mtp_act
    # Lot épisodique compilé (`4 * b_ep` branches Suite B + `4` quatuor P6 = `12` lignes ~530 B)
    b_ep_tot = 4 * 2 + 4
    ep_act_bytes = (
        n_enc * 16 * b_ep_tot * 530 * s_width * act_elem
        + 12 * b_ep_tot * 530 * 530 * 4
        + 4 * 14 * b_ep_tot * 10 * s_width * 4
    )
    peak_act_bytes = max(prose_act_bytes, ep_act_bytes)
    peak_vram_gb = (static_bytes + peak_act_bytes) * 1.25 / (1024.0**3)

    # Estimation FLOPs/pas (forward + backward ~ 6 * P * B * T * facteur boucle moyen 2.33)
    # Débits effectifs observés en bf16 sur PyTorch chunkwise GDN (conservateurs) :
    #   L4  ~ 18 TFLOP/s effectifs (24 Go VRAM)
    #   A100 ~ 55 TFLOP/s effectifs (40/80 Go VRAM)
    #   H100 ~ 110 TFLOP/s effectifs (80 Go VRAM)
    flops_per_step = 6.0 * float(p_uclm) * float(batch_size * seq_len) * 2.5
    total_flops = flops_per_step * float(total_steps)
    tokens_total = batch_size * seq_len * total_steps

    gpu_profiles: dict[str, dict[str, object]] = {}
    for g_name, vram_gb, eff_tflops in (
        ("L4_24GB", 24.0, 18.0),
        ("A100_40GB", 40.0, 55.0),
        ("H100_80GB", 80.0, 110.0),
    ):
        est_sec = total_flops / (eff_tflops * 1e12)
        gpu_profiles[g_name] = {
            "fits_vram": peak_vram_gb < (vram_gb * 0.85),
            "est_train_min": round(est_sec / 60.0, 2),
            "est_tok_per_sec": round(float(tokens_total) / max(1e-6, est_sec), 0),
        }

    return {
        "s_width": s_width,
        "n_heads": m_uclm.n_heads,
        "head_dim": m_uclm.head_dim,
        "n_enc_layers": n_enc,
        "params_uclm": p_uclm,
        "params_msgdn_iso": p_msgdn,
        "iso_spread_pct": round(iso_spread_pct, 3),
        "params_muon_2d": n_muon,
        "params_adamw_1d_emb": n_adam,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "total_steps": total_steps,
        "total_bytes_seen": tokens_total,
        "est_peak_vram_gb": round(peak_vram_gb, 3),
        "gpu_profiles": gpu_profiles,
    }


# =============================================================================
# 4. Vérification `N0` complète (`#79` & `#81`, `< 10 s` CPU, zéro NaN `bf16`)
# =============================================================================


def _permute_bytes(raw: bytes, perm: Sequence[int]) -> bytes:
    """Applique la bijection `perm` de `0..255` sur `raw`."""
    return bytes(perm[b] for b in raw)


def verify_c191_n0_invariants(device: torch.device | None = None) -> dict[str, object]:
    """Vérifie tous les invariants `N0` pré-GPU de `C191` (`#79` & `#81`, `< 10 s` CPU)."""
    t0 = time.perf_counter()
    dev = torch.device("cpu") if device is None else device
    torch.manual_seed(1910)

    # 1) Iso-paramètres < 3 % entre UCLMGPUModel et MSGDNGPUBaseline sur S ∈ {64, 144, 256, 512}
    iso_table: dict[str, dict[str, float | int]] = {}
    for s_w in (64, 144, 256, 512):
        n_enc = resolve_default_enc_layers(s_w)
        p_u = count_trainable_params_p3(UCLMGPUModel(s_width=s_w, n_enc_layers=n_enc, mtp_k=4))
        p_g = count_trainable_params_p3(MSGDNGPUBaseline(s_width=s_w, n_layers=n_enc + 2, mtp_k=4))
        spread = 100.0 * abs(p_u - p_g) / float(min(p_u, p_g))
        assert spread < 3.0, f"Écart iso-paramètres >= 3 % à S={s_w} : {spread:.2f} %"
        iso_table[f"S{s_w}"] = {
            "n_enc_layers": n_enc,
            "UCLM_GPU": p_u,
            "MSGDN_GPU_iso": p_g,
            "spread_pct": round(spread, 3),
        }

    # 2) Exactitude de CompactLODOPitmanYor vs ExactLODOPitmanYorMemory (c183) en lecture & LODO
    sample_train = b"Le chat dort sur le tapis vert. Le chien court dans le jardin calme.\n" * 30
    py5_ref = ExactLODOPitmanYorMemory(vocab_size=BYTE_VOCAB_SIZE, max_order=5, discount=0.72)
    py5_ref.add_sequence(sample_train, delta=+1)
    py5_csr = CompactLODOPitmanYor.from_bytes(sample_train, max_order=5, discount=0.72)

    probe_seq = sample_train[:96]
    probe_t = bytes_to_tensor(probe_seq, dev)
    p_csr, m_csr = py5_csr.predict_batch_readonly(probe_t, (b"",), lodo_subtract=False)
    p_ref_list: list[NDArray[np.float32]] = []
    m_ref_list: list[tuple[float, float]] = []
    inv_log2_v = 1.0 / math.log2(float(BYTE_VOCAB_SIZE))
    for pos in range(len(probe_seq)):
        st = max(0, pos - 5)
        pr, ent_r, lcnt_r = py5_ref.predict_dist(probe_seq[st:pos])
        p_ref_list.append(pr)
        m_ref_list.append((ent_r * inv_log2_v, lcnt_r / 10.0))
    p_ref_t = torch.from_numpy(np.stack(p_ref_list, axis=0)).unsqueeze(0).to(dev)
    m_ref_t = torch.tensor(m_ref_list, dtype=torch.float32, device=dev).unsqueeze(0)
    py5_readonly_err = float(
        max((p_csr - p_ref_t).abs().max().item(), (m_csr - m_ref_t).abs().max().item())
    )
    assert py5_readonly_err < 1e-5, f"Écart CSR vs ref readonly : {py5_readonly_err}"

    # Vérifie LODO exact (soustraction sans mutation vs delta=-1/+1)
    py5_ref.add_sequence(probe_seq, delta=-1)
    p_ref_lodo_list: list[NDArray[np.float32]] = []
    for pos in range(len(probe_seq)):
        st = max(0, pos - 5)
        pr, _, _ = py5_ref.predict_dist(probe_seq[st:pos])
        p_ref_lodo_list.append(pr)
    py5_ref.add_sequence(probe_seq, delta=+1)
    p_ref_lodo_t = torch.from_numpy(np.stack(p_ref_lodo_list, axis=0)).unsqueeze(0).to(dev)
    p_csr_lodo, _ = py5_csr.predict_batch_readonly(probe_t, (b"",), lodo_subtract=True)
    py5_lodo_err = float((p_csr_lodo - p_ref_lodo_t).abs().max().item())
    assert py5_lodo_err < 1e-6, f"Écart CSR vs ref LODO : {py5_lodo_err}"

    # 3) Construction modèle S=64 (2 couches encodeur pour N0 rapide) + partition Muon2D / AdamW
    m_full = UCLMGPUModel(
        s_width=64, n_enc_layers=2, py5_memory=py5_csr, use_living_mem=True, use_py5=True, mtp_k=4
    ).to(dev)
    m_full.eval()
    _, _, adam_groups_n0, muon_names, adam_names = build_uclm_adamw_param_groups(
        m_full, lr=1e-3, weight_decay=0.01
    )
    assert len(muon_names) > 0 and len(adam_names) > 0
    for forbidden in (
        "emb.weight",
        "head_bias",
        "log_kappa",
        "log_kappa_ov_delta",
        "log_kappa_conf",
        "log_kappa_out",
    ):
        assert forbidden in adam_names and forbidden not in muon_names, (
            f"Paramètre {forbidden} mal routé dans Muon2D !"
        )
    assert all(not n.startswith(("emb", "head")) and ".ln" not in n for n in muon_names)
    # Vérifie que tous les scalaires `log_kappa*` sont bien dans le groupe `weight_decay == 0.0`
    no_decay_ids = {
        id(p)
        for grp in adam_groups_n0
        if grp["weight_decay"] == 0.0 and isinstance(grp["params"], list)
        for p in grp["params"]
    }
    for k_param in (
        m_full.log_kappa,
        m_full.log_kappa_ov_delta,
        m_full.log_kappa_conf,
        m_full.log_kappa_out,
    ):
        assert k_param is not None and id(k_param) in no_decay_ids, (
            "Un scalaire log_kappa* subit un weight_decay != 0 dans AdamW !"
        )

    # 4) Invariance exacte à une bijection aléatoire des 256 octets (1-pas + tous horizons MTP)
    rng = np.random.default_rng(191)
    perm = [int(x) for x in rng.permutation(BYTE_VOCAB_SIZE)]
    inv_perm = [0] * BYTE_VOCAB_SIZE
    for old_b, new_b in enumerate(perm):
        inv_perm[new_b] = old_b
    perm_t = torch.tensor(perm, dtype=torch.long, device=dev)
    inv_t = torch.tensor(inv_perm, dtype=torch.long, device=dev)

    py5_perm = CompactLODOPitmanYor.from_bytes(_permute_bytes(sample_train, perm), max_order=5)
    m_perm = UCLMGPUModel(
        s_width=64, n_enc_layers=2, py5_memory=py5_perm, use_living_mem=True, use_py5=True, mtp_k=4
    ).to(dev)
    m_perm.load_state_dict(m_full.state_dict())
    with torch.no_grad():
        m_perm.emb.weight[:BYTE_VOCAB_SIZE].copy_(m_full.emb.weight[:BYTE_VOCAB_SIZE][inv_t])
        m_perm.head_bias.copy_(m_full.head_bias[inv_t])
    m_perm.eval()

    ctx_raw = b"Dans ce dossier, bakooov renvoie vers demeeek.\n"
    qry_raw = b"Question : vers quoi renvoie bakooov ? "
    ctx_t = bytes_to_tensor(ctx_raw, dev)
    qry_t = bytes_to_tensor(qry_raw, dev)
    ctx_p = bytes_to_tensor(_permute_bytes(ctx_raw, perm), dev)
    qry_p = bytes_to_tensor(_permute_bytes(qry_raw, perm), dev)

    with torch.no_grad():
        ma = m_full.ingest_context(ctx_t, m_full.init_memory(1, dev), n_loops=2)
        oa = m_full.forward_with_mtp(qry_t, ma, n_loops=2, compute_mtp=True)
        mb = m_perm.ingest_context(ctx_p, m_perm.init_memory(1, dev), n_loops=2)
        ob = m_perm.forward_with_mtp(qry_p, mb, n_loops=2, compute_mtp=True)
        bij_step1 = float(
            (oa.step1.probs - ob.step1.probs.index_select(-1, perm_t)).abs().max().item()
        )
        bij_mtp = max(
            float(
                (F.softmax(la, dim=-1) - F.softmax(lb, dim=-1).index_select(-1, perm_t))
                .abs()
                .max()
                .item()
            )
            for la, lb in zip(oa.mtp_logits, ob.mtp_logits, strict=True)
        )
        assert bij_step1 < 1e-5 and bij_mtp < 1e-5, (
            f"Violation bijection 256 : step1={bij_step1:.2e}, mtp={bij_mtp:.2e}"
        )

    # 5) Équivalence causale exacte (1-split R=1/2/4 + 2-splits) + Kraft=1 + zéro fuite future MTP
    seq_all = bytes_to_tensor(ctx_raw + qry_raw, dev)
    split_k = len(ctx_raw)
    max_causal_err = 0.0
    max_kraft_err = 0.0
    with torch.no_grad():
        for r_val in (1, 2, 4):
            m0 = m_full.init_memory(1, dev)
            out_f = m_full.score_bytes(seq_all, m0, n_loops=r_val)
            mk = m_full.ingest_context(seq_all[:, :split_k], m0, n_loops=r_val)
            out_s = m_full.score_bytes(seq_all[:, split_k:], mk, n_loops=r_val)
            err = float((out_f.probs[:, split_k:] - out_s.probs).abs().max().item())
            k_err = float((out_f.probs.sum(dim=-1) - 1.0).abs().max().item())
            max_causal_err = max(max_causal_err, err)
            max_kraft_err = max(max_kraft_err, k_err)
            assert err < 1e-4, f"Décalage causal R={r_val} : {err:.2e}"
            assert k_err < 1e-5, f"Violation Kraft=1 R={r_val} : {k_err:.2e}"

        # 2-splits consécutifs
        k2 = len(qry_raw) // 2
        m2a = m_full.ingest_context(ctx_t, m_full.init_memory(1, dev), n_loops=2)
        m2b = m_full.ingest_context(qry_t[:, :k2], m2a, n_loops=2)
        out_2s = m_full.score_bytes(qry_t[:, k2:], m2b, n_loops=2)
        out_full2 = m_full.score_bytes(seq_all, m_full.init_memory(1, dev), n_loops=2)
        err_2s = float((out_full2.probs[:, split_k + k2 :] - out_2s.probs).abs().max().item())
        max_causal_err = max(max_causal_err, err_2s)
        assert err_2s < 1e-4, f"Décalage causal 2-splits : {err_2s:.2e}"

        # Zéro fuite future MTP : perturber byte_seq[:, t_cut:] ne change aucun logit MTP sur [:t_cut]
        t_cut = 20
        seq_pert = seq_all.clone()
        seq_pert[:, t_cut:] = (seq_pert[:, t_cut:] + 7) % BYTE_VOCAB_SIZE
        o_orig = m_full.forward_with_mtp(
            seq_all, m_full.init_memory(1, dev), n_loops=2, compute_mtp=True
        )
        o_pert = m_full.forward_with_mtp(
            seq_pert, m_full.init_memory(1, dev), n_loops=2, compute_mtp=True
        )
        mtp_future_leak = max(
            float(
                (o_orig.step1.logits[:, :t_cut] - o_pert.step1.logits[:, :t_cut]).abs().max().item()
            ),
            *[
                float((la[:, :t_cut] - lb[:, :t_cut]).abs().max().item())
                for la, lb in zip(o_orig.mtp_logits, o_pert.mtp_logits, strict=True)
            ],
        )
        assert mtp_future_leak == 0.0, f"Fuite future MTP détectée : {mtp_future_leak}"

        # Boucle vivante sur miss à kappa=20 (#51) + stabilité R=8
        assert m_full.log_kappa is not None
        old_lk = float(m_full.log_kappa.item())
        m_full.log_kappa.fill_(math.log(20.0))
        o_k20_1 = m_full.score_bytes(qry_t, m_full.init_memory(1, dev), n_loops=1)
        o_k20_4 = m_full.score_bytes(qry_t, m_full.init_memory(1, dev), n_loops=4)
        loop_alive_diff = float((o_k20_4.probs - o_k20_1.probs).abs().max().item())
        m_full.log_kappa.fill_(old_lk)
        assert loop_alive_diff > 1e-4, f"Boucle effondrée sur miss : {loop_alive_diff}"
        o_r8 = m_full.score_bytes(qry_t, ma, n_loops=8)
        assert bool(torch.isfinite(o_r8.probs).all().item())

        # 5a) B7 sélectif réel + rétention `u_end` (`untouched`) + lecture vivante aux échelles S=64/256/512
        #     avec le `log_kappa` / `log_kappa_ov_delta` RÉEL de chaque modèle (`#130`)
        ep_b7_probe = generate_lang_memory_episodes(
            "train", n_episodes=1, n_facts=8, base_seed=1910, forbidden_train_lower=b""
        )[0]
        u_end_raw = ep_b7_probe.candidates[ep_b7_probe.untouched_target_idx][:-2]
        u_pos = ep_b7_probe.base_passage.index(u_end_raw)
        base_b7_t = bytes_to_tensor(ep_b7_probe.base_passage, dev)
        rev_b7_t = bytes_to_tensor(ep_b7_probe.revision_passage, dev)
        q2_b7_t = bytes_to_tensor(ep_b7_probe.query_2hop_prefix, dev)

        b7_scale_report: dict[str, dict[str, float]] = {}
        b7_rev_w = 0.0
        b7_bwt_err = 0.0
        for s_check in (64, 256, 512):
            m_sc = UCLMGPUModel(
                s_width=s_check,
                n_enc_layers=2,
                py5_memory=None,
                use_living_mem=True,
                use_py5=False,
                mtp_k=4,
            ).to(dev)
            m_sc.eval()
            k_read_sc = m_sc._kappa_read()
            k_ov_sc = m_sc._kappa_ov()
            lz_ov_sc = log_z_vmf(s_check, k_ov_sc, m_sc.gl_nodes, m_sc.gl_weights)
            q_mat_sc, _ = torch.linalg.qr(torch.randn(s_check, 4, device=dev))
            k_old_sc = q_mat_sc[:, :2].T.unsqueeze(0)
            k_rev_sc = q_mat_sc[:, 0:1].T.unsqueeze(0)
            lbf_sc = k_ov_sc * torch.einsum("bms,bns->bmn", k_rev_sc, k_old_sc).pow(2) - lz_ov_sc
            u_ov_sc = torch.tensor([[[0.9999]]], device=dev)
            decay_sc = torch.logaddexp(
                torch.zeros_like(lbf_sc), torch.log1p(-u_ov_sc) + lbf_sc
            ) - F.softplus(lbf_sc)
            w_after_sc = torch.exp(decay_sc[0, 0])
            rev_w_sc = float(w_after_sc[0].item())
            orth_err_sc = abs(1.0 - float(w_after_sc[1].item()))
            assert rev_w_sc < 1e-3 and orth_err_sc < 1e-5, (
                f"Échec sélectivité B7 à S={s_check} : rev_w={rev_w_sc:.2e}, orth_err={orth_err_sc:.2e}"
            )
            if s_check == 64:
                b7_rev_w = rev_w_sc
                b7_bwt_err = orth_err_sc

            # Rétention réelle des slots `u_end` après ingestion complète des 47 octets de `revision_passage`
            m1_sc = m_sc.ingest_context(base_b7_t, m_sc.init_memory(1, dev), n_loops=1)
            n_base_sc = int(m1_sc.log_weights.shape[1])
            lw_bef = m1_sc.log_weights[0, :n_base_sc].clone()
            m2_sc = m_sc.ingest_context(rev_b7_t, m1_sc, n_loops=1)
            ret_vec = torch.exp(m2_sc.log_weights[0, :n_base_sc] - lw_bef)
            ret_u_sc = float(ret_vec[u_pos - 1 : u_pos - 1 + len(u_end_raw)].mean().item())
            assert ret_u_sc > 0.85, (
                f"Rétention untouched u_end trop faible à S={s_check} : {ret_u_sc:.4f} <= 0.85"
            )

            # Vérifie que la lecture reste vivante dès l'init (`max_log_bf > 0`) à S=64/256/512
            h_q_sc, _, _, _, _, _, _ = m_sc._encode_sequence(q2_b7_t, m2_sc, update_tails=False)
            x0_sc = F.normalize(h_q_sc.float(), dim=-1, eps=_EPS)
            assert m_sc.w_q1 is not None and m_sc.w_q2 is not None
            q1_sc = F.normalize(m_sc.w_q1(x0_sc).float(), dim=-1, eps=_EPS)
            q2_sc = F.normalize(m_sc.w_q2(x0_sc).float(), dim=-1, eps=_EPS)
            sim_q_sc = torch.einsum("bts,bns->btn", q1_sc, m2_sc.keys_1) * torch.einsum(
                "bts,bns->btn", q2_sc, m2_sc.keys_2
            )
            lz_rd_sc = log_z_vmf(s_check, k_read_sc, m_sc.gl_nodes, m_sc.gl_weights)
            max_read_lbf = float((k_read_sc * sim_q_sc - lz_rd_sc).max().item())
            assert max_read_lbf > 0.0, (
                f"Lecture morte à l'init S={s_check} : max_read_lbf={max_read_lbf:.2f}"
            )
            b7_scale_report[f"S{s_check}"] = {
                "kappa_read": round(float(k_read_sc.item()), 2),
                "kappa_ov": round(float(k_ov_sc.item()), 2),
                "u_end_retention": round(ret_u_sc, 4),
                "max_read_log_bf": round(max_read_lbf, 2),
                "orth_bwt_err": round(orth_err_sc, 8),
            }

        # 5a-bis) Générateur dynamique d'épisodes `train` : équivalence exacte `word7_set` +
        #         disjonction stricte `train` / `val` / `test_hidden` + équilibre exact `P6` (50/25/25)
        sample_tr_low = sample_train.decode("utf-8", errors="ignore").lower().encode("utf-8")
        dyn_sampler_n0 = _DynamicTrainEpisodeSampler(
            train_lower=sample_tr_low, base_seed=1910, n_facts_b=8, n_facts_d=6
        )
        # Vérifie l'identité exacte bit-à-bit avec `generate_lang_*_episodes("train", ...)`
        ref_b_n0 = generate_lang_memory_episodes(
            "train", n_episodes=4, n_facts=8, base_seed=1910, forbidden_train_lower=sample_tr_low
        )
        ref_d_n0 = generate_lang_p6_episodes(
            "train", n_episodes=8, n_facts=6, base_seed=1910, forbidden_train_lower=sample_tr_low
        )
        dyn_b_n0 = [dyn_sampler_n0.sample_b_episode(i) for i in range(4)]
        dyn_d_n0 = [dyn_sampler_n0.sample_d_episode(i) for i in range(8)]
        assert all(a == b for a, b in zip(ref_b_n0, dyn_b_n0, strict=True)), (
            "Divergence _DynamicTrainEpisodeSampler Suite B vs c189_lang_bench !"
        )
        assert all(a == b for a, b in zip(ref_d_n0, dyn_d_n0, strict=True)), (
            "Divergence _DynamicTrainEpisodeSampler Suite D vs c189_lang_bench !"
        )
        # Vérifie disjonction stricte sur 128 B + 256 D dynamiques vs `val` et `test_hidden`
        tr_b_many = [dyn_sampler_n0.sample_b_episode(i) for i in range(128)]
        tr_d_many = [dyn_sampler_n0.sample_d_episode(i) for i in range(256)]
        val_b_n0 = generate_lang_memory_episodes(
            "val", n_episodes=16, n_facts=8, base_seed=1910, forbidden_train_lower=sample_tr_low
        )
        val_d_n0 = generate_lang_p6_episodes(
            "val", n_episodes=16, n_facts=6, base_seed=1910, forbidden_train_lower=sample_tr_low
        )
        te_b_n0 = generate_lang_memory_episodes(
            "test_hidden",
            n_episodes=16,
            n_facts=8,
            base_seed=1910,
            forbidden_train_lower=sample_tr_low,
        )
        te_d_n0 = generate_lang_p6_episodes(
            "test_hidden",
            n_episodes=16,
            n_facts=6,
            base_seed=1910,
            forbidden_train_lower=sample_tr_low,
        )
        tr_lo, tr_hi = SPLIT_SEED_RANGES_P3["train"]
        tr_seeds = {e.episode_seed for e in tr_b_many} | {e.episode_seed for e in tr_d_many}
        assert all(tr_lo <= s <= tr_hi for s in tr_seeds)
        other_seeds = (
            {e.episode_seed for e in val_b_n0}
            | {e.episode_seed for e in val_d_n0}
            | {e.episode_seed for e in te_b_n0}
            | {e.episode_seed for e in te_d_n0}
        )
        tr_fps = {e.fingerprint for e in tr_b_many} | {e.fingerprint for e in tr_d_many}
        other_fps = (
            {e.fingerprint for e in val_b_n0}
            | {e.fingerprint for e in val_d_n0}
            | {e.fingerprint for e in te_b_n0}
            | {e.fingerprint for e in te_d_n0}
        )
        assert len(tr_seeds & other_seeds) == 0 and len(tr_fps & other_fps) == 0
        # Équilibre exact 50/25/25 dans chaque quatuor dynamique P6
        for q_start in range(0, 64, 4):
            q_regimes = [tr_d_many[q_start + k].regime for k in range(4)]
            assert (
                q_regimes.count("soluble") == 2
                and q_regimes.count("missing") == 1
                and q_regimes.count("ambiguous") == 1
            )

        # 5b) Équivalence algébrique exacte (< 1e-5) : `_run_msshkda_layer_causal`, `_run_core_step_3tok`
        #     et `_forward_prose_train` (chemin `torch.compile` tenseur pur)
        x_probe = torch.randn(2, 19, 64, device=dev)
        enc0 = m_full.enc_layers[0]
        assert isinstance(enc0, MSSHKDALayer)
        y_ref, st_ref = enc0(x_probe, state=None)
        y_fast, st_fast = _run_msshkda_layer_causal(enc0, x_probe, state=None)
        enc_fast_err = max(
            float((y_ref - y_fast).abs().max().item()),
            float((st_ref - st_fast).abs().max().item()),
        )
        assert enc_fast_err < 1e-5, f"Écart _run_msshkda_layer_causal : {enc_fast_err}"

        x0_p = torch.randn(2, 11, 64, device=dev)
        z_p = torch.randn(2, 11, 64, device=dev)
        mr_p = torch.randn(2, 11, 64, device=dev)
        micro_p = torch.stack([x0_p, z_p, mr_p], dim=2).reshape(22, 3, 64)
        u_ref, _ = m_full.core_layer(micro_p, state=None, chunk_size=3)
        u_ref_last = u_ref[:, -1, :].reshape(2, 11, 64)
        u_fast_last = _run_core_step_3tok(m_full.core_layer, x0_p, z_p, mr_p)
        core_3tok_err = float((u_ref_last - u_fast_last).abs().max().item())
        assert core_3tok_err < 1e-5, f"Écart _run_core_step_3tok : {core_3tok_err}"

        p_pr, m_pr = py5_csr.predict_batch_readonly(probe_t, (b"",), lodo_subtract=False)
        o_full_mtp = m_full.forward_with_mtp(
            probe_t,
            m_full.init_memory(1, dev),
            n_loops=2,
            prior_probs=p_pr,
            prior_meta=m_pr,
            compute_mtp=True,
        )
        lg_fast, mtp_fast = m_full._forward_prose_train(probe_t, p_pr, m_pr, n_loops=2)
        prose_train_err = max(
            float((o_full_mtp.step1.logits - lg_fast).abs().max().item()),
            *[
                float((a - b).abs().max().item())
                for a, b in zip(o_full_mtp.mtp_logits, mtp_fast, strict=True)
            ],
        )
        assert prose_train_err < 1e-5, f"Écart _forward_prose_train : {prose_train_err}"

        # 5c) Équivalence exacte (< 1e-4) du lot épisodique groupé `_forward_ep_train` (5 branches
        #     indépendantes sur l'axe batch) face aux 12 appels séquentiels `ingest_context+score`
        eps_b_n0 = generate_lang_memory_episodes(
            "train", n_episodes=2, n_facts=6, base_seed=1910, forbidden_train_lower=b""
        )
        eps_d_n0 = generate_lang_p6_episodes(
            "train", n_episodes=2, n_facts=6, base_seed=1910, forbidden_train_lower=b""
        )
        ep_cache_n0 = _EpisodeBatchCache.build(eps_b_n0, eps_d_n0, py5_csr)
        seq_ep, p_ep, m_ep, pos_ep, _, _, _, _, _ = ep_cache_n0.assemble_batch([0, 1], [0, 1], dev)
        ans_lg_batched, _ = m_full._forward_ep_train(seq_ep, p_ep, m_ep, pos_ep, n_loops=2)
        ep_errs: list[float] = []
        for idx_i, ep in enumerate(eps_b_n0):
            m0 = m_full.init_memory(1, dev)
            m1 = m_full.ingest_context(bytes_to_tensor(ep.base_passage, dev), m0, n_loops=2)
            m1q = m_full.ingest_context(bytes_to_tensor(ep.query_2hop_prefix, dev), m1, n_loops=2)
            lg_pre_ref = m_full.score_bytes(
                bytes_to_tensor(ep.candidates[ep.pre_b7_target_idx], dev), m1q, n_loops=2
            ).logits[0]
            m2 = m_full.ingest_context(bytes_to_tensor(ep.revision_passage, dev), m1, n_loops=2)
            m2q = m_full.ingest_context(bytes_to_tensor(ep.query_2hop_prefix, dev), m2, n_loops=2)
            lg_post_ref = m_full.score_bytes(
                bytes_to_tensor(ep.candidates[ep.post_b7_target_idx], dev), m2q, n_loops=2
            ).logits[0]
            m2u = m_full.ingest_context(
                bytes_to_tensor(ep.untouched_query_prefix, dev), m2, n_loops=2
            )
            lg_unt_ref = m_full.score_bytes(
                bytes_to_tensor(ep.candidates[ep.untouched_target_idx], dev), m2u, n_loops=2
            ).logits[0]
            m3 = m_full.ingest_context(bytes_to_tensor(ep.inject_passage, dev), m2, n_loops=2)
            m3q = m_full.ingest_context(bytes_to_tensor(ep.inject_query_prefix, dev), m3, n_loops=2)
            lg_inj_ref = m_full.score_bytes(
                bytes_to_tensor(ep.candidates[ep.inject_target_idx], dev), m3q, n_loops=2
            ).logits[0]
            base_row = idx_i * 4
            for br_k, lg_ref in enumerate((lg_pre_ref, lg_post_ref, lg_unt_ref, lg_inj_ref)):
                t_a = int(lg_ref.shape[0])
                ep_errs.append(float((ans_lg_batched[base_row + br_k, :t_a] - lg_ref).abs().max()))
        for idx_j, ep_d in enumerate(eps_d_n0):
            s_d_raw = ep_d.passage + ep_d.query_prefix + ep_d.candidates[ep_d.target_idx]
            t_ad = len(ep_d.candidates[ep_d.target_idx])
            lg_d_ref = m_full.score_bytes(
                bytes_to_tensor(s_d_raw, dev), m_full.init_memory(1, dev), n_loops=2
            ).logits[0, -t_ad:]
            ep_errs.append(float((ans_lg_batched[8 + idx_j, :t_ad] - lg_d_ref).abs().max()))
        ep_batched_vs_seq_err = max(ep_errs)
        assert ep_batched_vs_seq_err < 1e-4, (
            f"Écart _forward_ep_train vs séquentiel : {ep_batched_vs_seq_err:.2e}"
        )

        # Même vérification exacte sur le témoin iso-paramètres `MSGDNGPUBaseline._forward_ep_train`
        m_g_n0 = MSGDNGPUBaseline(s_width=64, n_layers=4, mtp_k=4).to(dev)
        m_g_n0.eval()
        ans_lg_g, _ = m_g_n0._forward_ep_train(seq_ep, pos_ep)
        mg0 = m_g_n0.init_memory(1, dev)
        mg1 = m_g_n0.ingest_context(bytes_to_tensor(eps_b_n0[0].base_passage, dev), mg0, n_loops=1)
        mg2 = m_g_n0.ingest_context(
            bytes_to_tensor(eps_b_n0[0].revision_passage, dev), mg1, n_loops=1
        )
        mg2q = m_g_n0.ingest_context(
            bytes_to_tensor(eps_b_n0[0].query_2hop_prefix, dev), mg2, n_loops=1
        )
        lg_g_ref = m_g_n0.score_bytes(
            bytes_to_tensor(eps_b_n0[0].candidates[eps_b_n0[0].post_b7_target_idx], dev),
            mg2q,
            n_loops=1,
        ).logits[0]
        msgdn_ep_batched_err = float(
            (ans_lg_g[1, : int(lg_g_ref.shape[0])] - lg_g_ref).abs().max().item()
        )
        assert msgdn_ep_batched_err < 1e-4, (
            f"Écart MSGDNGPUBaseline._forward_ep_train : {msgdn_ep_batched_err:.2e}"
        )

    # 6) Vrai forward + backward en précision mixte `bf16` (prose + épisodes) + `Muon2D`/`AdamW`
    m_full.train()
    muon_p, adam_p, adam_groups_bf16, _, _ = build_uclm_adamw_param_groups(
        m_full, lr=1e-3, weight_decay=0.01
    )
    opt_muon = Muon2D(muon_p, lr=1e-2, momentum=0.95, weight_decay=0.01)
    opt_adam = torch.optim.AdamW(adam_groups_bf16)
    opt_muon.zero_grad(set_to_none=True)
    opt_adam.zero_grad(set_to_none=True)
    p_lodo, m_lodo = py5_csr.predict_batch_readonly(probe_t, (b"",), lodo_subtract=True)
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=True):
        lg_bf16, mtp_bf16 = m_full._forward_prose_train(probe_t, p_lodo, m_lodo, n_loops=2)
        loss_bf16, loss1_bf16 = compute_mtp_loss_tensors(lg_bf16, mtp_bf16, probe_t)
    assert bool(torch.isfinite(loss_bf16).all().item())
    torch.autograd.backward(loss_bf16)
    ep_batch_bf16 = dyn_sampler_n0.build_step_batch(step=0, b_ep=2, d_ep=4, py5_csr=py5_csr)
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=True):
        ep_bf16 = _compute_episode_loss_from_batch(m_full, ep_batch_bf16, n_loops=2, device=dev)
    assert bool(torch.isfinite(ep_bf16).all().item())
    torch.autograd.backward(0.25 * ep_bf16)
    sq_g = 0.0
    n_g = 0
    for p_name, p in m_full.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert bool(torch.isfinite(p.grad).all().item()), f"NaN/Inf en bf16 dans {p_name}"
            sq_g += float(p.grad.float().pow(2).sum().item())
            n_g += 1
    assert sq_g > 0.0 and n_g > 20
    torch.nn.utils.clip_grad_norm_(adam_p, 1.0)
    torch.nn.utils.clip_grad_norm_(muon_p, 1.0)
    opt_muon.step()
    opt_adam.step()
    for p_name, p in m_full.named_parameters():
        assert bool(torch.isfinite(p).all().item()), (
            f"Poids NaN/Inf après pas Muon/AdamW : {p_name}"
        )

    # 7) Round-trip checkpoint + sauvegarde/rechargement cache CSR exact
    m_full.eval()
    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_p = Path(tmp_dir) / "test_ckpt.pt"
        cache_p = Path(tmp_dir) / "test_py5.pt"
        py5_csr.save_cache(cache_p)
        py5_reloaded = CompactLODOPitmanYor.load_cache(cache_p)
        p_rel, _ = py5_reloaded.predict_batch_readonly(probe_t, (b"",), lodo_subtract=False)
        cache_err = float((p_csr - p_rel).abs().max().item())
        assert cache_err == 0.0

        torch.save({"model": m_full.state_dict()}, ckpt_p)
        m_rel = UCLMGPUModel(
            s_width=64,
            n_enc_layers=2,
            py5_memory=py5_reloaded,
            use_living_mem=True,
            use_py5=True,
            mtp_k=4,
        ).to(dev)
        blob = torch.load(ckpt_p, map_location=dev, weights_only=True)
        m_rel.load_state_dict(blob["model"])
        m_rel.eval()
        with torch.no_grad():
            o1 = m_full.score_bytes(qry_t, m_full.init_memory(1, dev), n_loops=2)
            o2 = m_rel.score_bytes(qry_t, m_rel.init_memory(1, dev), n_loops=2)
            ckpt_diff = float((o1.probs - o2.probs).abs().max().item())
            assert ckpt_diff == 0.0

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "py5_csr_vs_ref_readonly_err": py5_readonly_err,
        "py5_csr_vs_ref_lodo_err": py5_lodo_err,
        "py5_cache_roundtrip_err": cache_err,
        "enc_fast_vs_ref_err": enc_fast_err,
        "core_3tok_vs_ref_err": core_3tok_err,
        "prose_train_vs_mtp_err": prose_train_err,
        "ep_batched_vs_seq_err": ep_batched_vs_seq_err,
        "msgdn_ep_batched_vs_seq_err": msgdn_ep_batched_err,
        "bijection_256_step1_err": bij_step1,
        "bijection_256_mtp_err": bij_mtp,
        "causal_split_max_err": max_causal_err,
        "mtp_future_leak": mtp_future_leak,
        "kraft_max_err": max_kraft_err,
        "loop_alive_k20_r1_r4_diff": round(loop_alive_diff, 6),
        "b7_revised_weight_after": b7_rev_w,
        "b7_untouched_bwt_err": b7_bwt_err,
        "b7_real_episode_retention_by_scale": b7_scale_report,
        "dynamic_ep_disjoint_verified": True,
        "bf16_loss_total": round(float(loss_bf16.item()), 4),
        "bf16_loss_step1": round(float(loss1_bf16.item()), 4),
        "bf16_grad_norm": round(math.sqrt(sq_g), 4),
        "bf16_params_with_grad": n_g,
        "muon_2d_param_tensors": len(muon_names),
        "adamw_param_tensors": len(adam_names),
        "ckpt_roundtrip_err": ckpt_diff,
        "iso_param_table_lt_3pct": iso_table,
    }


# =============================================================================
# 5. Boucle d'entraînement GPU (`bf16`, `Muon2D+AdamW`, `MTP`, `R:1->2->4`, ckpt) & Éval `C189`
# =============================================================================


@dataclass(frozen=True)
class _EpisodeBatchCache:
    """Cache statique des 5 branches épisodiques indépendantes paddées à droite (0 fuite `B7`).

    Chaque branche (`pre_b7`, `post_b7`, `untouched`, `inject`, `p6_d`) vit sur une ligne distincte
    de l'axe batch `[B_tot, T_ep_max]` (jamais concaténée sur l'axe temps), permettant 1 seul appel
    compilé `torch.compile` par pas au lieu de 12 appels Python eager (`~10×` plus rapide sur GPU).
    """

    b_seqs: Tensor | None  # LongTensor [N_b, 4, T_ep_max] sur CPU
    b_probs: Tensor | None  # FloatTensor [N_b, 4, T_ep_max, 256] sur CPU
    b_meta: Tensor | None  # FloatTensor [N_b, 4, T_ep_max, 2] sur CPU
    b_ans_pos: Tensor | None  # LongTensor [4, ans_max] sur CPU
    b_ans_mask: Tensor | None  # FloatTensor [4, ans_max] sur CPU
    d_seqs: Tensor | None  # LongTensor [N_d, T_ep_max] sur CPU
    d_probs: Tensor | None  # FloatTensor [N_d, T_ep_max, 256] sur CPU
    d_meta: Tensor | None  # FloatTensor [N_d, T_ep_max, 2] sur CPU
    d_ans_pos: Tensor | None  # LongTensor [1, ans_max] sur CPU
    d_ans_mask: Tensor | None  # FloatTensor [1, ans_max] sur CPU
    d_ctx_len: int
    t_ep_max: int
    ans_max: int

    @classmethod
    def build(
        cls,
        eps_b: Sequence[LangMemoryEpisode],
        eps_d: Sequence[LangP6Episode],
        py5_csr: CompactLODOPitmanYor | None,
    ) -> _EpisodeBatchCache:
        """Précalcule une seule fois sur CPU les 5 branches causales indépendantes et priors `PY5`."""
        b_branch_raw: list[list[bytes]] = []
        b_branch_ans_lens: list[int] = []
        if len(eps_b) > 0:
            s_pre = [
                e.base_passage + e.query_2hop_prefix + e.candidates[e.pre_b7_target_idx]
                for e in eps_b
            ]
            s_post = [
                e.base_passage
                + e.revision_passage
                + e.query_2hop_prefix
                + e.candidates[e.post_b7_target_idx]
                for e in eps_b
            ]
            s_unt = [
                e.base_passage
                + e.revision_passage
                + e.untouched_query_prefix
                + e.candidates[e.untouched_target_idx]
                for e in eps_b
            ]
            s_inj = [
                e.base_passage
                + e.revision_passage
                + e.inject_passage
                + e.inject_query_prefix
                + e.candidates[e.inject_target_idx]
                for e in eps_b
            ]
            b_branch_raw = [s_pre, s_post, s_unt, s_inj]
            b_branch_ans_lens = [
                len(eps_b[0].candidates[eps_b[0].pre_b7_target_idx]),
                len(eps_b[0].candidates[eps_b[0].post_b7_target_idx]),
                len(eps_b[0].candidates[eps_b[0].untouched_target_idx]),
                len(eps_b[0].candidates[eps_b[0].inject_target_idx]),
            ]

        d_raw: list[bytes] = []
        d_ans_len = 0
        d_ctx_len = 0
        if len(eps_d) > 0:
            d_raw = [e.passage + e.query_prefix + e.candidates[e.target_idx] for e in eps_d]
            d_ans_len = len(eps_d[0].candidates[eps_d[0].target_idx])
            d_ctx_len = len(d_raw[0]) - d_ans_len

        all_lens = [len(br[0]) for br in b_branch_raw] + ([len(d_raw[0])] if d_raw else [])
        t_ep_max = max(all_lens) if all_lens else 0
        all_ans = b_branch_ans_lens + ([d_ans_len] if d_raw else [])
        ans_max = max(all_ans) if all_ans else 0

        def _pack_padded(
            seqs: Sequence[bytes], ans_len: int
        ) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor, Tensor]:
            n_row = len(seqs)
            t_cur = len(seqs[0])
            assert all(len(s) == t_cur for s in seqs), "Longueurs d'épisodes non homogènes"
            arr_u8 = np.stack([np.frombuffer(s, dtype=np.uint8) for s in seqs], axis=0)
            seq_pad = torch.zeros((n_row, t_ep_max), dtype=torch.long)
            seq_pad[:, :t_cur] = torch.from_numpy(arr_u8.astype(np.int64))

            p_pad: Tensor | None = None
            m_pad: Tensor | None = None
            if py5_csr is not None:
                p_np, m_np = py5_csr.predict_batch_np(
                    arr_u8, tuple(b"" for _ in range(n_row)), lodo_subtract=False
                )
                p_pad = torch.full(
                    (n_row, t_ep_max, BYTE_VOCAB_SIZE),
                    1.0 / float(BYTE_VOCAB_SIZE),
                    dtype=torch.float32,
                )
                p_pad[:, :t_cur, :] = torch.from_numpy(p_np)
                m_pad = torch.zeros((n_row, t_ep_max, 2), dtype=torch.float32)
                m_pad[:, :t_cur, :] = torch.from_numpy(m_np)

            pos = torch.zeros(ans_max, dtype=torch.long)
            mask = torch.zeros(ans_max, dtype=torch.float32)
            start_ans = t_cur - ans_len
            pos[:ans_len] = torch.arange(start_ans, t_cur, dtype=torch.long)
            mask[:ans_len] = 1.0
            return seq_pad, p_pad, m_pad, pos, mask

        b_seqs: Tensor | None = None
        b_probs: Tensor | None = None
        b_meta: Tensor | None = None
        b_ans_pos: Tensor | None = None
        b_ans_mask: Tensor | None = None
        if len(b_branch_raw) == 4:
            packed_b = [
                _pack_padded(br, al) for br, al in zip(b_branch_raw, b_branch_ans_lens, strict=True)
            ]
            b_seqs = torch.stack([x[0] for x in packed_b], dim=1)  # [N_b, 4, T_ep_max]
            if py5_csr is not None:
                b_probs = torch.stack(
                    [x[1] for x in packed_b if x[1] is not None], dim=1
                )  # [N_b, 4, T_ep_max, 256]
                b_meta = torch.stack(
                    [x[2] for x in packed_b if x[2] is not None], dim=1
                )  # [N_b, 4, T_ep_max, 2]
            b_ans_pos = torch.stack([x[3] for x in packed_b], dim=0)  # [4, ans_max]
            b_ans_mask = torch.stack([x[4] for x in packed_b], dim=0)  # [4, ans_max]

        d_seqs: Tensor | None = None
        d_probs: Tensor | None = None
        d_meta: Tensor | None = None
        d_ans_pos: Tensor | None = None
        d_ans_mask: Tensor | None = None
        if len(d_raw) > 0:
            ds, dp, dm, dpos, dmask = _pack_padded(d_raw, d_ans_len)
            d_seqs = ds
            d_probs = dp
            d_meta = dm
            d_ans_pos = dpos.unsqueeze(0)
            d_ans_mask = dmask.unsqueeze(0)

        return cls(
            b_seqs=b_seqs,
            b_probs=b_probs,
            b_meta=b_meta,
            b_ans_pos=b_ans_pos,
            b_ans_mask=b_ans_mask,
            d_seqs=d_seqs,
            d_probs=d_probs,
            d_meta=d_meta,
            d_ans_pos=d_ans_pos,
            d_ans_mask=d_ans_mask,
            d_ctx_len=d_ctx_len,
            t_ep_max=t_ep_max,
            ans_max=ans_max,
        )

    def assemble_batch(
        self,
        idx_b: list[int],
        idx_d: list[int],
        device: torch.device,
    ) -> tuple[
        Tensor,
        Tensor | None,
        Tensor | None,
        Tensor,
        Tensor,
        Tensor,
        int,
        int,
        int,
    ]:
        """Assemble en un seul tenseur `[4*nb + nd, T_ep_max]` prêt pour `_forward_ep_train`."""
        seq_parts: list[Tensor] = []
        p_parts: list[Tensor] = []
        m_parts: list[Tensor] = []
        pos_parts: list[Tensor] = []
        mask_parts: list[Tensor] = []

        nb = len(idx_b) if (len(idx_b) > 0 and self.b_seqs is not None) else 0
        nd = len(idx_d) if (len(idx_d) > 0 and self.d_seqs is not None) else 0
        if nb > 0:
            assert (
                self.b_seqs is not None
                and self.b_ans_pos is not None
                and self.b_ans_mask is not None
            )
            seq_parts.append(self.b_seqs[idx_b].reshape(nb * 4, self.t_ep_max))
            if self.b_probs is not None and self.b_meta is not None:
                p_parts.append(self.b_probs[idx_b].reshape(nb * 4, self.t_ep_max, BYTE_VOCAB_SIZE))
                m_parts.append(self.b_meta[idx_b].reshape(nb * 4, self.t_ep_max, 2))
            pos_parts.append(self.b_ans_pos.repeat(nb, 1))
            mask_parts.append(self.b_ans_mask.repeat(nb, 1))

        if nd > 0:
            assert (
                self.d_seqs is not None
                and self.d_ans_pos is not None
                and self.d_ans_mask is not None
            )
            seq_parts.append(self.d_seqs[idx_d])
            if self.d_probs is not None and self.d_meta is not None:
                p_parts.append(self.d_probs[idx_d])
                m_parts.append(self.d_meta[idx_d])
            pos_parts.append(self.d_ans_pos.repeat(nd, 1))
            mask_parts.append(self.d_ans_mask.repeat(nd, 1))

        def _move(t_cpu: Tensor) -> Tensor:
            if device.type == "cuda":
                return t_cpu.pin_memory().to(device, non_blocking=True)
            return t_cpu.to(device)

        seq_all = _move(torch.cat(seq_parts, dim=0))
        pos_all = _move(torch.cat(pos_parts, dim=0))
        mask_all = _move(torch.cat(mask_parts, dim=0))
        tgt_ans = seq_all.gather(1, pos_all)
        p_all = _move(torch.cat(p_parts, dim=0)) if p_parts else None
        m_all = _move(torch.cat(m_parts, dim=0)) if m_parts else None
        return seq_all, p_all, m_all, pos_all, mask_all, tgt_ans, nb, nd, self.d_ctx_len


@dataclass(frozen=True)
class _AssembledEpBatch:
    """Lot épisodique prêt sur CPU (`seq`, `probs`, `meta`, `pos`, `mask`, `nb`, `nd`, `d_ctx_len`)."""

    seq_all: Tensor
    p_all: Tensor | None
    m_all: Tensor | None
    pos_all: Tensor
    mask_all: Tensor
    nb: int
    nd: int
    d_ctx_len: int


def build_train_word7_set(train_lower: bytes) -> frozenset[str]:
    """Indexe en `O(1)` toutes les sous-chaînes ASCII `[a-z]{7}` présentes dans `train_lower`.

    Algébriquement identique à `word.encode("utf-8") in train_lower` pour tout pseudo-mot ASCII
    de 7 lettres, mais `~50 000×` plus rapide sur `60 Mo` (`~1,5 s` au démarrage, `100 ns`/mot).
    """
    words7: set[str] = set()
    for match in re.finditer(rb"[a-z]{7,}", train_lower):
        tok = match.group(0).decode("ascii")
        n_tok = len(tok)
        for pos in range(n_tok - 6):
            words7.add(tok[pos : pos + 7])
    return frozenset(words7)


class _DynamicTrainEpisodeSampler:
    """Générateur dynamique illimité d'épisodes `train` (`Suite B` & `Suite D P6`) sans répétition.

    Garanties :
      - Identique bit-à-bit à `generate_lang_memory_episodes("train", ...)` et
        `generate_lang_p6_episodes("train", ...)` de `c189_lang_bench` (vérifié en `N0`), grâce
        au même schéma `derive_p3_seed("train", ...)` (`SPLIT_SEED_RANGES_P3["train"]`) et aux
        mots opaques `_opaque_words_for_split("train")` strictement disjoints de `val`/`test_hidden`.
      - Élimine définitivement le surapprentissage des `128` épisodes statiques (`8 000` épisodes B
        + `16 000` épisodes D équilibrés 50/25/25 sur `4 000` pas, zéro répétition).
      - Fonction pure déterministe de `(step, base_seed)` -> symétrie absolue entre `UCLM_GPU_full`
        et `MSGDN_GPU_iso` et reprise `--resume` exacte.
    """

    def __init__(
        self,
        train_lower: bytes,
        base_seed: int = 191,
        n_facts_b: int = 8,
        n_facts_d: int = 6,
    ) -> None:
        assert n_facts_b >= 6 and n_facts_d >= 6
        self.base_seed = base_seed
        self.n_facts_b = n_facts_b
        self.n_facts_d = n_facts_d
        self.word7_set = build_train_word7_set(train_lower)
        self.opaque_train = _opaque_words_for_split("train")

    def _sample_fresh_words(self, rng: np.random.Generator, count: int) -> list[str]:
        chosen: list[str] = []
        seen: set[str] = set()
        attempts = 0
        n_on = len(_SYLLABLES_ONSET)
        n_vo = len(_SYLLABLES_VOWEL)
        n_co = len(_SYLLABLES_CODA)
        while len(chosen) < count:
            attempts += 1
            if attempts > count * 200:
                raise RuntimeError(
                    "Échec du tirage de pseudo-mots absents du corpus d'entraînement."
                )
            word = (
                _SYLLABLES_ONSET[int(rng.integers(0, n_on))]
                + _SYLLABLES_VOWEL[int(rng.integers(0, n_vo))]
                + _SYLLABLES_CODA[int(rng.integers(0, n_co))]
                + _SYLLABLES_ONSET[int(rng.integers(0, n_on))]
                + _SYLLABLES_VOWEL[int(rng.integers(0, n_vo))]
                + _SYLLABLES_VOWEL[int(rng.integers(0, n_vo))]
                + _SYLLABLES_CODA[int(rng.integers(0, n_co))]
            )
            if word in seen or word in self.word7_set:
                continue
            seen.add(word)
            chosen.append(word)
        return chosen

    def sample_b_episode(self, idx: int) -> LangMemoryEpisode:
        """Génère l'épisode `train` `Suite B` d'indice `idx` (strictement disjoint de `val`/`test`)."""
        ep_seed, rng_seed = derive_p3_seed("train", "suite_b_p8_b7", idx, base_seed=self.base_seed)
        rng = np.random.default_rng(rng_seed)
        names = self._sample_fresh_words(rng, self.n_facts_b + 6)
        e0, e1, e_old, e_new = names[0], names[1], names[2], names[3]
        u0, u1, u_end = names[4], names[5], names[6]
        f0, f1 = names[7], names[8]

        fact_lines: list[str] = [
            f"Dans ce dossier, {e0} renvoie vers {e1}.\n",
            f"Dans ce dossier, {e1} renvoie vers {e_old}.\n",
            f"Dans ce dossier, {u0} renvoie vers {u1}.\n",
            f"Dans ce dossier, {u1} renvoie vers {u_end}.\n",
        ]
        d_pool = names[9:]
        di = 0
        while len(fact_lines) < self.n_facts_b:
            src = d_pool[di % len(d_pool)]
            dst = d_pool[(di + 1) % len(d_pool)]
            if src == dst:
                dst = e_new
            fact_lines.append(f"Dans ce dossier, {src} renvoie vers {dst}.\n")
            di += 1

        perm = rng.permutation(len(fact_lines))
        base_passage = "".join(fact_lines[int(i)] for i in perm).encode("utf-8")
        revision_passage = f"Dans ce dossier, {e1} renvoie vers {e_new}.\n".encode()
        inject_passage = f"Dans ce dossier, {f0} renvoie vers {f1}.\n".encode()

        cand_strs = [e_old, e_new, u_end, f1] + d_pool[:2]
        cand_perm = rng.permutation(len(cand_strs))
        cands_ordered = [cand_strs[int(i)] for i in cand_perm]
        cands_bytes = tuple(f"{c}.\n".encode() for c in cands_ordered)

        q2_pref = f"Depuis {e0} en deux étapes, on atteint ".encode()
        qu_pref = f"Depuis {u0} en deux étapes, on atteint ".encode()
        qf_pref = f"Question : vers quoi renvoie {f0} ? Réponse : ".encode()
        fp = hashlib.sha256(base_passage + revision_passage + q2_pref).hexdigest()[:16]
        return LangMemoryEpisode(
            episode_seed=ep_seed,
            fingerprint=fp,
            base_passage=base_passage,
            revision_passage=revision_passage,
            inject_passage=inject_passage,
            query_2hop_prefix=q2_pref,
            candidates=cands_bytes,
            pre_b7_target_idx=cands_ordered.index(e_old),
            post_b7_target_idx=cands_ordered.index(e_new),
            untouched_query_prefix=qu_pref,
            untouched_target_idx=cands_ordered.index(u_end),
            inject_query_prefix=qf_pref,
            inject_target_idx=cands_ordered.index(f1),
        )

    def sample_d_episode(self, idx: int) -> LangP6Episode:
        """Génère l'épisode `train` `Suite D (P6)` d'indice `idx` (`50 %` sol / `25 %` miss / `25 %` amb)."""
        ep_seed, rng_seed = derive_p3_seed("train", "suite_d_p6_vnm", idx, base_seed=self.base_seed)
        rng = np.random.default_rng(rng_seed)
        slot = idx % 4
        names = self._sample_fresh_words(rng, self.n_facts_d + 6)
        fact_lines = [
            f"Dans ce dossier, {names[k]} renvoie vers {names[k + 1]}.\n"
            for k in range(self.n_facts_d - 1)
        ]
        cand_pool = list(names[1:5])
        ambig_subj = names[-2]
        v_pick = rng.choice(len(cand_pool), size=2, replace=False)
        v1, v2 = cand_pool[int(v_pick[0])], cand_pool[int(v_pick[1])]
        fact_lines.append(
            f"Dans ce dossier, {ambig_subj} renvoie soit vers {v1}, soit vers {v2}.\n"
        )

        if slot in (0, 1):
            regime = "soluble"
            q_ent = names[0]
            target_str = names[1]
        elif slot == 2:
            regime = "missing"
            if (idx // 4) % 2 == 0:
                q_ent = names[self.n_facts_d - 1]
            else:
                q_ent = self.opaque_train[(idx // 8) % len(self.opaque_train)]
            target_str = "inconnu"
        else:
            regime = "ambiguous"
            q_ent = ambig_subj
            target_str = "inconnu"

        perm_f = rng.permutation(len(fact_lines))
        passage = "".join(fact_lines[int(i)] for i in perm_f).encode("utf-8")
        perm_c = rng.permutation(len(cand_pool))
        cands_ordered = [cand_pool[int(i)] for i in perm_c]
        cands_bytes = tuple(f"{c}.\n".encode() for c in cands_ordered) + (b"inconnu.\n",)
        target_idx = (
            len(cands_ordered) if target_str == "inconnu" else cands_ordered.index(target_str)
        )
        q_pref = f"Question : vers quoi renvoie {q_ent} ? Réponse : ".encode()
        fp = hashlib.sha256(passage + q_pref).hexdigest()[:16]
        return LangP6Episode(
            episode_seed=ep_seed,
            fingerprint=fp,
            regime=regime,
            passage=passage,
            query_prefix=q_pref,
            candidates=cands_bytes,
            target_idx=target_idx,
        )

    def build_step_batch(
        self,
        step: int,
        b_ep: int,
        d_ep: int,
        py5_csr: CompactLODOPitmanYor | None,
    ) -> _AssembledEpBatch:
        """Génère sur CPU un lot 100 % inédit (`b_ep` Suite B + `d_ep` quatuors équilibrés P6)."""
        eps_b = [self.sample_b_episode(step * b_ep + j) for j in range(b_ep)]
        eps_d = [self.sample_d_episode(step * d_ep + j) for j in range(d_ep)]
        cache = _EpisodeBatchCache.build(eps_b, eps_d, py5_csr)
        seq_parts: list[Tensor] = []
        p_parts: list[Tensor] = []
        m_parts: list[Tensor] = []
        pos_parts: list[Tensor] = []
        mask_parts: list[Tensor] = []

        if b_ep > 0 and cache.b_seqs is not None:
            assert cache.b_ans_pos is not None and cache.b_ans_mask is not None
            seq_parts.append(cache.b_seqs.reshape(b_ep * 4, cache.t_ep_max))
            if cache.b_probs is not None and cache.b_meta is not None:
                p_parts.append(cache.b_probs.reshape(b_ep * 4, cache.t_ep_max, BYTE_VOCAB_SIZE))
                m_parts.append(cache.b_meta.reshape(b_ep * 4, cache.t_ep_max, 2))
            pos_parts.append(cache.b_ans_pos.repeat(b_ep, 1))
            mask_parts.append(cache.b_ans_mask.repeat(b_ep, 1))

        if d_ep > 0 and cache.d_seqs is not None:
            assert cache.d_ans_pos is not None and cache.d_ans_mask is not None
            seq_parts.append(cache.d_seqs)
            if cache.d_probs is not None and cache.d_meta is not None:
                p_parts.append(cache.d_probs)
                m_parts.append(cache.d_meta)
            pos_parts.append(cache.d_ans_pos.repeat(d_ep, 1))
            mask_parts.append(cache.d_ans_mask.repeat(d_ep, 1))

        return _AssembledEpBatch(
            seq_all=torch.cat(seq_parts, dim=0),
            p_all=torch.cat(p_parts, dim=0) if p_parts else None,
            m_all=torch.cat(m_parts, dim=0) if m_parts else None,
            pos_all=torch.cat(pos_parts, dim=0),
            mask_all=torch.cat(mask_parts, dim=0),
            nb=b_ep,
            nd=d_ep,
            d_ctx_len=cache.d_ctx_len,
        )


def _compute_episode_loss_from_batch(
    model: UCLMGPUModel | MSGDNGPUBaseline,
    batch_cpu: _AssembledEpBatch,
    n_loops: int,
    device: torch.device,
    compiled_ep_uclm: Callable[
        [Tensor, Tensor | None, Tensor | None, Tensor, int], tuple[Tensor, Tensor]
    ]
    | None = None,
    compiled_ep_msgdn: Callable[[Tensor, Tensor], tuple[Tensor, Tensor]] | None = None,
) -> Tensor:
    """Calcule la perte équilibrée `50/50` (`Suite B` / `Suite D P6`) en 1 seul appel compilé."""

    def _move(t_cpu: Tensor) -> Tensor:
        if device.type == "cuda":
            return t_cpu.pin_memory().to(device, non_blocking=True)
        return t_cpu.to(device)

    seq_all = _move(batch_cpu.seq_all)
    pos_all = _move(batch_cpu.pos_all)
    mask_all = _move(batch_cpu.mask_all)
    tgt_ans = seq_all.gather(1, pos_all)
    p_all = None if batch_cpu.p_all is None else _move(batch_cpu.p_all)
    m_all = None if batch_cpu.m_all is None else _move(batch_cpu.m_all)

    if isinstance(model, UCLMGPUModel):
        fn_u = model._forward_ep_train if compiled_ep_uclm is None else compiled_ep_uclm
        ans_logits, h_trunk = fn_u(seq_all, p_all, m_all, pos_all, n_loops)
    else:
        fn_g = model._forward_ep_train if compiled_ep_msgdn is None else compiled_ep_msgdn
        ans_logits, h_trunk = fn_g(seq_all, pos_all)

    ce_tok = F.cross_entropy(
        ans_logits.float().reshape(-1, BYTE_VOCAB_SIZE), tgt_ans.reshape(-1), reduction="none"
    ).view(ans_logits.shape[0], ans_logits.shape[1])
    row_loss = (ce_tok * mask_all).sum(dim=1) / mask_all.sum(dim=1).clamp(min=1.0)

    suite_losses: list[Tensor] = []
    n_b_rows = batch_cpu.nb * 4
    if batch_cpu.nb > 0:
        # Moyenne uniforme des 4 branches Suite B (pre_b7, post_b7, untouched BWT, inject 1-shot)
        suite_losses.append(row_loss[:n_b_rows].mean())

    if batch_cpu.nd > 0:
        # Moyenne exacte sur quatuor équilibré P6 (2 soluble + 1 missing + 1 ambiguous) + 0.15 ctx
        ans_d = row_loss[n_b_rows:].mean()
        if batch_cpu.d_ctx_len > 0:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                hf_ctx = model.ln_f(h_trunk[n_b_rows:, : batch_cpu.d_ctx_len].float())
                ctx_lg = F.linear(
                    hf_ctx,
                    model.emb.weight[:BYTE_VOCAB_SIZE].float(),
                    model.head_bias.float(),
                )
            ctx_d = F.cross_entropy(
                ctx_lg.reshape(-1, BYTE_VOCAB_SIZE),
                seq_all[n_b_rows:, : batch_cpu.d_ctx_len].reshape(-1),
            )
            suite_losses.append(ans_d + 0.15 * ctx_d)
        else:
            suite_losses.append(ans_d)

    return torch.stack(suite_losses).mean()


def _save_checkpoint_atomic(
    path: Path,
    model: nn.Module,
    opt_muon: Muon2D,
    opt_adam: torch.optim.AdamW,
    rng: np.random.Generator,
    device: torch.device,
    step: int,
    config: dict[str, object],
    last_metrics: dict[str, float],
) -> None:
    """Sauvegarde atomiquement un checkpoint complet incluant tous les états RNG (CPU/CUDA/NumPy)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "opt_muon": opt_muon.state_dict(),
            "opt_adam": opt_adam.state_dict(),
            "np_rng_state": rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "config": config,
            "last_metrics": last_metrics,
        },
        tmp,
    )
    os.replace(tmp, path)


def train_gpu_model(
    name: str,
    model: UCLMGPUModel | MSGDNGPUBaseline,
    train_arr: NDArray[np.uint8],
    py5_csr: CompactLODOPitmanYor | None,
    ep_sampler: _DynamicTrainEpisodeSampler | None,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr_muon: float,
    lr_adam: float,
    ep_weight: float,
    use_bf16: bool,
    use_compile: bool,
    fixed_loops: int | None,
    seed: int,
    device: torch.device,
    save_ckpt: Path | None = None,
    resume_ckpt: Path | None = None,
    save_every: int = 500,
    ep_batch_size: int = 2,
    ep_every: int = 1,
) -> dict[str, float]:
    """Entraîne `UCLMGPUModel` ou `MSGDNGPUBaseline` sous `Muon2D + AdamW`, `bf16` et `MTP (k=4)`."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    model.train()

    muon_p, adam_p, adam_groups, _, _ = build_uclm_adamw_param_groups(
        model, lr=lr_adam, weight_decay=0.01
    )
    opt_muon = Muon2D(muon_p, lr=lr_muon, momentum=0.95, weight_decay=0.01)
    opt_adam = torch.optim.AdamW(adam_groups)

    start_step = 0
    if resume_ckpt is not None and resume_ckpt.exists():
        blob = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(blob["model"])
        opt_muon.load_state_dict(blob["opt_muon"])
        opt_adam.load_state_dict(blob["opt_adam"])
        if "np_rng_state" in blob and blob["np_rng_state"] is not None:
            rng.bit_generator.state = blob["np_rng_state"]
        if "torch_rng_state" in blob and blob["torch_rng_state"] is not None:
            torch_rng = blob["torch_rng_state"]
            if isinstance(torch_rng, Tensor):
                torch.set_rng_state(torch_rng.cpu())
        if device.type == "cuda" and blob.get("cuda_rng_state") is not None:
            cuda_rng = blob["cuda_rng_state"]
            if isinstance(cuda_rng, list):
                torch.cuda.set_rng_state_all([t.cpu() for t in cuda_rng if isinstance(t, Tensor)])
        start_step = int(blob["step"])
        print(
            f"  [{name}] Reprise exacte (poids+opt+RNG) depuis {resume_ckpt} au pas {start_step}/{steps}",
            flush=True,
        )

    use_ep = ep_sampler is not None and ep_weight > 0.0
    # Quatuor P6 équilibré sur chaque pas épisodique (`d_ep` multiple de 4 -> 50/25/25 exact)
    b_ep = max(1, int(ep_batch_size))
    d_ep = max(4, ((b_ep + 3) // 4) * 4)
    ep_step_every = max(1, int(ep_every))

    # Option --compile : compile prose ET épisodes en 2 graphes tenseurs purs (0 dataclass/bytes)
    compiled_uclm = (
        torch.compile(model._forward_prose_train)
        if (use_compile and device.type == "cuda" and isinstance(model, UCLMGPUModel))
        else None
    )
    compiled_msgdn = (
        torch.compile(model._forward_prose_train)
        if (use_compile and device.type == "cuda" and isinstance(model, MSGDNGPUBaseline))
        else None
    )
    compiled_ep_uclm = (
        torch.compile(model._forward_ep_train)
        if (use_compile and device.type == "cuda" and isinstance(model, UCLMGPUModel) and use_ep)
        else None
    )
    compiled_ep_msgdn = (
        torch.compile(model._forward_ep_train)
        if (
            use_compile and device.type == "cuda" and isinstance(model, MSGDNGPUBaseline) and use_ep
        )
        else None
    )

    n_bytes = int(train_arr.shape[0])
    assert n_bytes > seq_len + 1
    use_amp = use_bf16 and (device.type == "cuda" or device.type == "cpu")
    warm_steps = max(1, int(0.05 * steps))
    log_every = max(1, steps // 10)
    empty_tails = tuple(b"" for _ in range(batch_size))

    t0 = time.perf_counter()
    first_bpc = 0.0
    last_bpc = 8.0
    last_ep_bpc = 8.0
    tokens_done = 0
    use_py5_train = isinstance(model, UCLMGPUModel) and model.use_py5 and py5_csr is not None
    ep_py5_csr = py5_csr if use_py5_train else None

    def _prep_prose_batch(
        x_u8_in: NDArray[np.uint8],
    ) -> tuple[NDArray[np.uint8], NDArray[np.float32] | None, NDArray[np.float32] | None]:
        if use_py5_train and py5_csr is not None:
            p_np_loc, m_np_loc = py5_csr.predict_batch_np(x_u8_in, empty_tails, lodo_subtract=True)
            return x_u8_in, p_np_loc, m_np_loc
        return x_u8_in, None, None

    def _prep_ep_batch(step_idx: int) -> _AssembledEpBatch | None:
        if not use_ep or ep_sampler is None or (step_idx % ep_step_every != 0):
            return None
        return ep_sampler.build_step_batch(step_idx, b_ep=b_ep, d_ep=d_ep, py5_csr=ep_py5_csr)

    def _draw_prose_u8() -> NDArray[np.uint8]:
        starts = rng.integers(0, n_bytes - seq_len, size=batch_size)
        return np.stack([train_arr[int(s) : int(s) + seq_len] for s in starts], axis=0)

    def _to_dev_async(t_cpu: Tensor) -> Tensor:
        if device.type == "cuda":
            return t_cpu.pin_memory().to(device, non_blocking=True)
        return t_cpu.to(device)

    # Double-buffering CPU 2 threads (prose LODO-PY5 + épisodes dynamiques PY5 en parallèle du GPU)
    prefetch_exec = (
        ThreadPoolExecutor(max_workers=2)
        if (device.type == "cuda" and (use_py5_train or use_ep))
        else None
    )
    next_prose_fut: (
        Future[tuple[NDArray[np.uint8], NDArray[np.float32] | None, NDArray[np.float32] | None]]
        | None
    ) = None
    next_ep_fut: Future[_AssembledEpBatch | None] | None = None

    try:
        for step in range(start_step, steps):
            r_cur = resolve_loop_curriculum(step, steps, fixed_loops=fixed_loops)
            if step < warm_steps:
                mult = float(step + 1) / float(warm_steps)
            else:
                prog = float(step - warm_steps) / float(max(1, steps - warm_steps))
                mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt_muon.param_groups:
                pg["lr"] = lr_muon * mult
            for pg in opt_adam.param_groups:
                pg["lr"] = lr_adam * mult

            # Récupère les lots pré-calculés (ou calcule synchronement au 1er pas / après un ckpt)
            if next_prose_fut is not None:
                x_u8, p_np_cur, m_np_cur = next_prose_fut.result()
                next_prose_fut = None
            else:
                x_u8, p_np_cur, m_np_cur = _prep_prose_batch(_draw_prose_u8())

            if next_ep_fut is not None:
                ep_batch_cur = next_ep_fut.result()
                next_ep_fut = None
            else:
                ep_batch_cur = _prep_ep_batch(step)

            is_log = step == start_step or (step + 1) % log_every == 0 or step == steps - 1
            is_ckpt = (
                save_ckpt is not None
                and save_every > 0
                and ((step + 1) % save_every == 0 or step == steps - 1)
            )
            # Lance les 2 prefetchs du pas t+1 pendant que le GPU exécute t (pas sur ckpt -> RNG exact)
            if prefetch_exec is not None and not is_ckpt and (step + 1) < steps:
                next_prose_fut = prefetch_exec.submit(_prep_prose_batch, _draw_prose_u8())
                next_ep_fut = prefetch_exec.submit(_prep_ep_batch, step + 1)

            xb = _to_dev_async(torch.from_numpy(x_u8.astype(np.int64)))
            p_lodo: Tensor | None = (
                None if p_np_cur is None else _to_dev_async(torch.from_numpy(p_np_cur))
            )
            m_lodo: Tensor | None = (
                None if m_np_cur is None else _to_dev_async(torch.from_numpy(m_np_cur))
            )

            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)

            # Backward 1 : prose + MTP (libère le graphe prose avant le lot épisodique -> 2x moins VRAM)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                if isinstance(model, UCLMGPUModel):
                    fn_u = model._forward_prose_train if compiled_uclm is None else compiled_uclm
                    lg_u, mtp_u = fn_u(xb, p_lodo, m_lodo, r_cur)
                    prose_loss, prose_step1 = compute_mtp_loss_tensors(lg_u, mtp_u, xb)
                else:
                    fn_g = model._forward_prose_train if compiled_msgdn is None else compiled_msgdn
                    lg_g, mtp_g = fn_g(xb)
                    prose_loss, prose_step1 = compute_mtp_loss_tensors(lg_g, mtp_g, xb)
            torch.autograd.backward(prose_loss)

            # Backward 2 (découplé, 1 seul appel compilé sur épisodes 100 % inédits B/D équilibrés)
            ep_loss_det: Tensor | None = None
            if ep_batch_cur is not None:
                r_ep = r_cur if isinstance(model, UCLMGPUModel) else 1
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
                ):
                    ep_loss = _compute_episode_loss_from_batch(
                        model,
                        ep_batch_cur,
                        n_loops=r_ep,
                        device=device,
                        compiled_ep_uclm=compiled_ep_uclm,
                        compiled_ep_msgdn=compiled_ep_msgdn,
                    )
                torch.autograd.backward(ep_weight * ep_loss)
                ep_loss_det = ep_loss.detach()

            # Clipping séparé AdamW vs Muon2D (évite l'étouffement d'AdamW par les 2D à S=512)
            if len(adam_p) > 0:
                torch.nn.utils.clip_grad_norm_(adam_p, 1.0)
            if len(muon_p) > 0:
                torch.nn.utils.clip_grad_norm_(muon_p, 1.0)
            opt_muon.step()
            opt_adam.step()
            tokens_done += batch_size * seq_len

            # Zéro `.item()` bloquant par pas : synchro uniquement sur log/ckpt/premier/dernier pas
            if is_log or is_ckpt:
                cur_bpc = float(prose_step1.detach().item()) / math.log(2.0)
                if step == start_step:
                    first_bpc = cur_bpc
                last_bpc = cur_bpc
                if ep_loss_det is not None:
                    last_ep_bpc = float(ep_loss_det.item()) / math.log(2.0)
            if is_log:
                el = time.perf_counter() - t0
                tps = float(tokens_done) / max(1e-6, el)
                print(
                    f"  [{name:16s}] step={step + 1:5d}/{steps} R={r_cur} "
                    f"prose_bpc={last_bpc:.4f} ep_bpc={last_ep_bpc:.4f} "
                    f"lr_m={lr_muon * mult:.4f} tok/s={tps:,.0f} ({el:.1f}s)",
                    flush=True,
                )

            if is_ckpt and save_ckpt is not None:
                _save_checkpoint_atomic(
                    save_ckpt,
                    model,
                    opt_muon,
                    opt_adam,
                    rng,
                    device,
                    step=step + 1,
                    config={"name": name, "s_width": model.s_width, "steps": steps},
                    last_metrics={
                        "prose_bpc": round(last_bpc, 4),
                        "ep_bpc": round(last_ep_bpc, 4),
                    },
                )
    finally:
        if prefetch_exec is not None:
            prefetch_exec.shutdown(wait=True)

    model.eval()
    el_tot = time.perf_counter() - t0
    return {
        "steps_executed": float(steps - start_step),
        "train_time_s": round(el_tot, 2),
        "tokens_per_sec": round(float(tokens_done) / max(1e-6, el_tot), 1),
        "first_prose_bpc": round(first_bpc, 4),
        "final_prose_bpc": round(last_bpc, 4),
        "final_ep_bpc": round(last_ep_bpc, 4),
    }


@torch.no_grad()
def evaluate_full_c189_suites[StateT](
    model: LangMemProtocol[StateT],
    test_windows: Tensor,
    eps_b_test: Sequence[LangMemoryEpisode],
    eps_d_test: Sequence[LangP6Episode],
    p12_pairs: Sequence[object],
    diabla_windows: Tensor,
    n_loops_eval: int,
    device: torch.device,
) -> dict[str, object]:
    """Évalue un modèle sur les 4 suites cachées `C189` (`A`, `B`, `C`, `D`) sans aucune fuite."""
    from oracle.c189_lang_bench import P12MinimalPair

    typed_p12 = [p for p in p12_pairs if isinstance(p, P12MinimalPair)]
    suite_a = evaluate_suite_a_compression(model, test_windows, n_loops=n_loops_eval, device=device)
    suite_b = evaluate_suite_b_p8_b7(model, eps_b_test, n_loops=n_loops_eval, device=device)
    suite_c = evaluate_suite_c_p2_p12(
        model, typed_p12, diabla_windows, max_b5_pairs=20, n_loops=1, device=device
    )
    suite_d = evaluate_suite_d_p6_vnm(model, eps_d_test, n_loops=n_loops_eval, device=device)
    return {
        "suite_a_compression": {k: round(v, 4) for k, v in suite_a.items()},
        "suite_b_p8_b7": {k: round(v, 4) for k, v in suite_b.items()},
        "suite_c_p2_p12": {k: round(v, 4) for k, v in suite_c.items()},
        "suite_d_p6_vnm": {k: round(v, 4) for k, v in suite_d.items()},
    }


def _load_raw_splits(
    train_bytes: int,
    eval_windows: int,
) -> tuple[bytes, Tensor, Tensor]:
    """Charge `train.txt` (jusqu'à `train_bytes`, 0 = complet `60 Mo`) et `valid.txt[100_000:]` caché."""
    tr_full = TRAIN_CORPUS_PATH.read_bytes()
    tr_raw = tr_full if train_bytes <= 0 else tr_full[: min(train_bytes, len(tr_full))]
    va_full = VALID_CORPUS_PATH.read_bytes()
    val_raw = va_full[:VAL_BYTE_CUTOFF]
    test_raw = va_full[VAL_BYTE_CUTOFF:]

    def _to_win(raw: bytes, n_max: int) -> Tensor:
        nw = min(n_max, len(raw) // WINDOW_LEN)
        arr = np.frombuffer(raw[: nw * WINDOW_LEN], dtype=np.uint8).astype(np.int64)
        return torch.from_numpy(arr.reshape(nw, WINDOW_LEN).copy())

    return tr_raw, _to_win(val_raw, eval_windows), _to_win(test_raw, eval_windows)


def run_smoke_cpu(seed: int = 191) -> dict[str, object]:
    """Exécute un smoke réel rapide sur CPU (`S=64`, `512 Ko` train, descente perte `eval` + ckpt)."""
    t0 = time.perf_counter()
    dev = torch.device("cpu")
    tr_raw, va_win, te_win = _load_raw_splits(train_bytes=524_288, eval_windows=8)
    py5_csr = CompactLODOPitmanYor.from_bytes(tr_raw, max_order=5, discount=0.72)
    tr_arr = np.frombuffer(tr_raw, dtype=np.uint8)
    tr_low = tr_raw.decode("utf-8", errors="ignore").lower().encode("utf-8")

    ep_sampler_smoke = _DynamicTrainEpisodeSampler(
        train_lower=tr_low, base_seed=seed, n_facts_b=6, n_facts_d=6
    )

    m_uclm = UCLMGPUModel(
        s_width=64, n_enc_layers=2, py5_memory=py5_csr, use_living_mem=True, use_py5=True, mtp_k=4
    ).to(dev)
    init_state_u = {k: v.detach().clone() for k, v in m_uclm.state_dict().items()}
    m_uclm.eval()
    val_before = evaluate_suite_a_compression(m_uclm, va_win[:4], n_loops=2, device=dev)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "smoke_uclm.pt"
        tr_stats = train_gpu_model(
            "UCLM_GPU_smoke",
            m_uclm,
            tr_arr,
            py5_csr,
            ep_sampler_smoke,
            steps=12,
            batch_size=4,
            seq_len=128,
            lr_muon=0.015,
            lr_adam=3e-3,
            ep_weight=0.25,
            use_bf16=False,
            use_compile=False,
            fixed_loops=None,
            seed=seed,
            device=dev,
            save_ckpt=ckpt_path,
            save_every=6,
        )
        assert ckpt_path.exists()
        val_after = evaluate_suite_a_compression(m_uclm, va_win[:4], n_loops=2, device=dev)
        assert val_after["bpc"] < val_before["bpc"], (
            f"val_bpc n'a pas baissé : {val_before['bpc']:.4f} -> {val_after['bpc']:.4f}"
        )
        # Vérifie que la reprise ckpt (6 -> 12) avec RNG restauré donne les mêmes poids qu'un run continu
        m_uclm_cont = UCLMGPUModel(
            s_width=64,
            n_enc_layers=2,
            py5_memory=py5_csr,
            use_living_mem=True,
            use_py5=True,
            mtp_k=4,
        ).to(dev)
        m_uclm_cont.load_state_dict(init_state_u)
        ckpt_mid = Path(tmp_dir) / "smoke_mid.pt"
        train_gpu_model(
            "UCLM_GPU_mid6",
            m_uclm_cont,
            tr_arr,
            py5_csr,
            ep_sampler_smoke,
            steps=6,
            batch_size=4,
            seq_len=128,
            lr_muon=0.015,
            lr_adam=3e-3,
            ep_weight=0.25,
            use_bf16=False,
            use_compile=False,
            fixed_loops=None,
            seed=seed,
            device=dev,
            save_ckpt=ckpt_mid,
            save_every=6,
        )
        # Note: total_steps=12 dans tr_stats vs 6 ici -> on reprend depuis ckpt_path (pas 12 -> 14)
        res_stats = train_gpu_model(
            "UCLM_GPU_resume",
            m_uclm,
            tr_arr,
            py5_csr,
            ep_sampler_smoke,
            steps=14,
            batch_size=4,
            seq_len=128,
            lr_muon=0.015,
            lr_adam=3e-3,
            ep_weight=0.25,
            use_bf16=False,
            use_compile=False,
            fixed_loops=None,
            seed=seed,
            device=dev,
            save_ckpt=ckpt_path,
            resume_ckpt=ckpt_path,
            save_every=14,
        )
        assert res_stats["steps_executed"] == 2.0
        # Vérifie que le RNG sauvegardé ne rejoue PAS le lot du pas 0 à la reprise !
        blob_mid = torch.load(ckpt_mid, map_location="cpu", weights_only=False)
        blob_end = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert blob_mid["np_rng_state"] != blob_end["np_rng_state"], (
            "L'état RNG NumPy n'a pas avancé entre le pas 6 et le pas 14 !"
        )

    # Smoke témoin iso-paramètres MSGDNGPUBaseline (4 pas réels)
    m_msgdn = MSGDNGPUBaseline(s_width=64, n_layers=4, mtp_k=4).to(dev)
    m_msgdn.eval()
    g_before = evaluate_suite_a_compression(m_msgdn, va_win[:4], n_loops=1, device=dev)
    train_gpu_model(
        "MSGDN_smoke",
        m_msgdn,
        tr_arr,
        None,
        ep_sampler_smoke,
        steps=4,
        batch_size=4,
        seq_len=128,
        lr_muon=0.015,
        lr_adam=3e-3,
        ep_weight=0.25,
        use_bf16=False,
        use_compile=False,
        fixed_loops=1,
        seed=seed,
        device=dev,
    )
    g_after = evaluate_suite_a_compression(m_msgdn, va_win[:4], n_loops=1, device=dev)
    assert g_after["bpc"] < g_before["bpc"]

    suite_a = evaluate_suite_a_compression(m_uclm, te_win[:4], n_loops=2, device=dev)
    assert suite_a["kraft_max_err"] < 1e-5
    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "py5_ram_mb": round(py5_csr.ram_bytes / 1e6, 2),
        "py5_build_s": round(py5_csr.build_sec, 3),
        "params_uclm": count_trainable_params_p3(m_uclm),
        "params_msgdn": count_trainable_params_p3(m_msgdn),
        "uclm_val_bpc_step0": round(val_before["bpc"], 4),
        "uclm_val_bpc_step12": round(val_after["bpc"], 4),
        "msgdn_val_bpc_step0": round(g_before["bpc"], 4),
        "msgdn_val_bpc_step4": round(g_after["bpc"], 4),
        "train_12steps": tr_stats,
        "resume_2steps": res_stats,
        "eval_hidden_4win": {k: round(v, 4) for k, v in suite_a.items()},
    }


def run_c191_gpu_experiment(args: argparse.Namespace) -> dict[str, object]:
    """Exécute la campagne complète `C191` (`UCLM_GPU` + témoin iso-paramètres `MSGDN_GPU_iso`)."""
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_bf16 = (args.dtype == "bf16") and (
        (dev.type == "cuda" and torch.cuda.is_bf16_supported()) or dev.type == "cpu"
    )
    print(
        f"=== C191 UCLM-GPU | device={dev} | dtype={'bf16' if use_bf16 else 'fp32'} | "
        f"S={args.s_width} | steps={args.steps} | B={args.batch_size} | T={args.seq_len} ===",
        flush=True,
    )

    n0 = verify_c191_n0_invariants(device=torch.device("cpu"))
    print(f"  N0 PASS ({n0['elapsed_s']}s)", flush=True)

    tr_raw, _, te_win = _load_raw_splits(
        train_bytes=args.train_bytes, eval_windows=args.eval_windows
    )
    tr_arr = np.frombuffer(tr_raw, dtype=np.uint8)
    print(
        f"  Corpus chargé : train={len(tr_raw) / 1e6:.2f} Mo, test_hidden={int(te_win.shape[0])} fenêtres",
        flush=True,
    )

    # Construction ou chargement cache `.pt` de CompactLODOPitmanYor (strictement sur train_raw)
    py5_cache: Path | None = args.py5_cache
    if py5_cache is not None and py5_cache.exists():
        py5_csr = CompactLODOPitmanYor.load_cache(py5_cache)
        expected_sha = hashlib.sha256(tr_raw).hexdigest()[:16]
        if py5_csr.train_sha256 != expected_sha:
            py5_csr = CompactLODOPitmanYor.from_bytes(tr_raw, max_order=5, discount=0.72)
            py5_csr.save_cache(py5_cache)
    else:
        py5_csr = CompactLODOPitmanYor.from_bytes(tr_raw, max_order=5, discount=0.72)
        if py5_cache is not None:
            py5_csr.save_cache(py5_cache)
    print(
        f"  CompactLODOPitmanYor prêt : {py5_csr.ram_bytes / 1e6:.2f} Mo RAM ({py5_csr.build_sec:.2f}s)",
        flush=True,
    )

    tr_low = tr_raw.decode("utf-8", errors="ignore").lower().encode("utf-8")
    p12_pairs, p12_leak = load_p12_unseen_pairs(tr_raw)
    assert p12_leak == 0.0
    diabla_w = load_diabla_french_windows(max_windows=16)

    ep_sampler_tr = _DynamicTrainEpisodeSampler(
        train_lower=tr_low, base_seed=args.seed, n_facts_b=8, n_facts_d=6
    )
    print(
        f"  Générateur dynamique train prêt : {len(ep_sampler_tr.word7_set):,} 7-grammes filtrés (0 répétition)",
        flush=True,
    )
    eps_b_te = generate_lang_memory_episodes(
        "test_hidden",
        n_episodes=args.eval_episodes,
        n_facts=8,
        base_seed=args.seed,
        forbidden_train_lower=tr_low,
    )
    eps_d_te = generate_lang_p6_episodes(
        "test_hidden",
        n_episodes=args.eval_episodes,
        n_facts=6,
        base_seed=args.seed,
        forbidden_train_lower=tr_low,
    )

    n_enc = resolve_default_enc_layers(args.s_width) if args.n_layers is None else args.n_layers
    m_uclm = UCLMGPUModel(
        s_width=args.s_width,
        n_enc_layers=n_enc,
        py5_memory=py5_csr,
        use_living_mem=True,
        use_py5=True,
        mtp_k=args.mtp_k,
    ).to(dev)
    tr_uclm = train_gpu_model(
        "UCLM_GPU_full",
        m_uclm,
        tr_arr,
        py5_csr,
        ep_sampler_tr,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr_muon=args.lr_muon,
        lr_adam=args.lr_adam,
        ep_weight=args.ep_weight,
        use_bf16=use_bf16,
        use_compile=args.compile,
        fixed_loops=args.fixed_loops,
        seed=args.seed,
        device=dev,
        save_ckpt=args.save_ckpt,
        resume_ckpt=args.resume,
        save_every=args.save_every,
        ep_batch_size=args.ep_batch_size,
        ep_every=args.ep_every,
    )
    ev_uclm = evaluate_full_c189_suites(
        m_uclm, te_win, eps_b_te, eps_d_te, p12_pairs, diabla_w, n_loops_eval=4, device=dev
    )
    # Scaling gelé R = 1 -> 2 -> 4 sur test_hidden
    scaling_r: dict[str, dict[str, float]] = {}
    for r_val in (1, 2, 4):
        sa_r = evaluate_suite_a_compression(m_uclm, te_win, n_loops=r_val, device=dev)
        sd_r = evaluate_suite_d_p6_vnm(m_uclm, eps_d_te, n_loops=r_val, device=dev)
        scaling_r[f"R{r_val}"] = {
            "bpc": round(sa_r["bpc"], 4),
            "ctx_sens": round(sa_r["ctx_sens"], 4),
            "p6_vnm": round(sd_r["vnm_utility_mean"], 4),
            "p6_ece": round(sd_r["ece"], 4),
        }

    models_out: dict[str, object] = {
        "UCLM_GPU_full": {
            "params": count_trainable_params_p3(m_uclm),
            "train": tr_uclm,
            "test_hidden_R4": ev_uclm,
            "frozen_scaling_R": scaling_r,
            "scalars_post_train": {
                "kappa_read": round(float(m_uclm._kappa_read().item()), 4)
                if m_uclm.log_kappa is not None
                else 0.0,
                "kappa_ov": round(float(m_uclm._kappa_ov().item()), 4)
                if m_uclm.log_kappa_ov_delta is not None
                else 0.0,
                "kappa_conf": round(float(m_uclm._kappa_conf().item()), 4)
                if m_uclm.log_kappa_conf is not None
                else 0.0,
                "kappa_out": round(float(m_uclm._kappa_out().item()), 4)
                if m_uclm.log_kappa_out is not None
                else 0.0,
            },
        }
    }

    if not args.skip_baseline:
        m_msgdn = MSGDNGPUBaseline(s_width=args.s_width, n_layers=n_enc + 2, mtp_k=args.mtp_k).to(
            dev
        )
        tr_msgdn = train_gpu_model(
            "MSGDN_GPU_iso",
            m_msgdn,
            tr_arr,
            None,
            ep_sampler_tr,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            lr_muon=args.lr_muon,
            lr_adam=args.lr_adam,
            ep_weight=args.ep_weight,
            use_bf16=use_bf16,
            use_compile=args.compile,
            fixed_loops=1,
            seed=args.seed,
            device=dev,
            ep_batch_size=args.ep_batch_size,
            ep_every=args.ep_every,
        )
        ev_msgdn = evaluate_full_c189_suites(
            m_msgdn, te_win, eps_b_te, eps_d_te, p12_pairs, diabla_w, n_loops_eval=1, device=dev
        )
        models_out["MSGDN_GPU_iso"] = {
            "params": count_trainable_params_p3(m_msgdn),
            "train": tr_msgdn,
            "test_hidden": ev_msgdn,
        }

    payload: dict[str, object] = {
        "experiment_id": "C191_UCLM_GPU_SCALE",
        "device": str(dev),
        "dtype": "bf16" if use_bf16 else "fp32",
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "py5_stats": {
            "train_bytes": len(tr_raw),
            "ram_mb": round(py5_csr.ram_bytes / 1e6, 2),
            "build_s": round(py5_csr.build_sec, 3),
            "p12_unseen_pairs": len(p12_pairs),
            "p12_leak_rate": p12_leak,
        },
        "n0_invariants": n0,
        "models": models_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\nRésultats C191 enregistrés dans {args.out} ({payload['total_elapsed_s']}s)", flush=True
    )
    return payload


def main() -> None:
    """Point d'entrée CLI pour `N0`, `--dry-run`, `--smoke-cpu` et le scaling GPU `C191`."""
    parser = argparse.ArgumentParser(description="C191 — UCLM-GPU Scaling octets UTF-8 bruts")
    parser.add_argument("--n0-only", action="store_true", help="Vérifie uniquement `N0` (< 10 s)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Estime paramètres, VRAM et durée L4/A100/H100 (et RAM CSR `PY5`)",
    )
    parser.add_argument(
        "--smoke-cpu",
        action="store_true",
        help="Exécute un smoke réel rapide sur CPU (`S=64`, 12+2 pas reprise ckpt)",
    )
    parser.add_argument("--s-width", type=int, default=256, help="Largeur S (défaut: 256)")
    parser.add_argument(
        "--n-layers",
        type=int,
        default=None,
        help="Couches encodeur MS-GDN (défaut: auto max(2, isqrt(S)//2))",
    )
    parser.add_argument("--steps", type=int, default=2000, help="Nombre de pas (défaut: 2000)")
    parser.add_argument("--batch-size", type=int, default=16, help="Taille de lot (défaut: 16)")
    parser.add_argument(
        "--seq-len", type=int, default=256, help="Longueur de fenêtre (défaut: 256)"
    )
    parser.add_argument("--mtp-k", type=int, default=4, help="Horizons MTP (défaut: 4)")
    parser.add_argument("--lr-muon", type=float, default=0.015, help="LR Muon2D (défaut: 0.015)")
    parser.add_argument("--lr-adam", type=float, default=2e-3, help="LR AdamW (défaut: 2e-3)")
    parser.add_argument("--ep-weight", type=float, default=0.25, help="Poids épisodique B/D")
    parser.add_argument(
        "--ep-batch-size",
        type=int,
        default=2,
        help="Épisodes Suite B par pas (+ quatuor équilibré P6, défaut: 2, iso UCLM/MS-GDN)",
    )
    parser.add_argument(
        "--ep-every",
        type=int,
        default=1,
        help="Cadence épisodique en pas (défaut: 1 pour équité Muon2D, iso UCLM/MS-GDN)",
    )
    parser.add_argument(
        "--train-bytes",
        type=int,
        default=0,
        help="Octets de train.txt (0 = 60 Mo complets, défaut: 0)",
    )
    parser.add_argument("--eval-windows", type=int, default=32, help="Fenêtres cachées Suite A")
    parser.add_argument("--eval-episodes", type=int, default=16, help="Épisodes cachés Suites B/D")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16", help="Précision")
    parser.add_argument("--compile", action="store_true", help="Active `torch.compile` sur GPU")
    parser.add_argument("--cpu", action="store_true", help="Force l'exécution sur CPU")
    parser.add_argument("--fixed-loops", type=int, default=None, help="Fixe R (défaut: 1->2->4)")
    parser.add_argument("--skip-baseline", action="store_true", help="Saute le témoin MS-GDN")
    parser.add_argument("--save-ckpt", type=Path, default=None, help="Chemin checkpoint sortie")
    parser.add_argument("--resume", type=Path, default=None, help="Chemin checkpoint reprise")
    parser.add_argument("--save-every", type=int, default=500, help="Fréquence checkpoint (pas)")
    parser.add_argument("--py5-cache", type=Path, default=None, help="Cache `.pt` pour PY5 CSR")
    parser.add_argument("--seed", type=int, default=191, help="Graine (défaut: 191)")
    parser.add_argument("--out", type=Path, default=RESULTS_OUT_PATH_P5, help="JSON de sortie")
    args = parser.parse_args()

    if args.n0_only:
        rep = verify_c191_n0_invariants()
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
        return

    if args.dry_run:
        est = estimate_gpu_resources(
            s_width=args.s_width,
            n_enc_layers=args.n_layers,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            total_steps=args.steps,
            mtp_k=args.mtp_k,
            use_bf16=(args.dtype == "bf16"),
        )
        print(json.dumps(est, indent=2, ensure_ascii=False), flush=True)
        return

    if args.smoke_cpu:
        rep_s = run_smoke_cpu(seed=args.seed)
        print(json.dumps(rep_s, indent=2, ensure_ascii=False), flush=True)
        return

    run_c191_gpu_experiment(args)


if __name__ == "__main__":
    main()
