r"""C209 — H-BCTO (Verrou 1) : Pont Bayésien–Neuronal Multi-Échelles Hiérarchique.

Variante expérimentale de la spécification gelée `H-BCTO` (`reviews/hbcto_verrou1_spec.md`).
  1. **Éq. 1 (`PTW12_FS` borné + détecteur à redémarrage + $H(p_w)$)** : noyau C99 exact (`oracle/ptw_beff.c`),
     racine bayésienne à 3 experts (`Uniform + KT(V/2) + PY0`), détection de structure par
     rapport de vraisemblance (risque empirique, sans borne de Ville), et frontières causales d'entropie
     $H(p_w)$ évaluées strictement AVANT $y_{t+1}$.
  2. **Éq. 2 (`BEFF v2`, score de clé `3 × sc_k`)** : mémoire épisodique associative 4-voies LRU (`B7`) avec faisceau
     séquentiel (facteur de Bayes exact `>= 0` sur match) + pont multi-pics par rareté PTW native.
  3. **Éq. 3 (`CausalEntropyMSSHKDAPyramid`)** : pyramide continue 100 % `D4` (zéro quantification,
     zéro boucle Python dans `forward`, 1 seul paramètre d'échelle `s_width`) combinant encodeur fin
     `L=0`, cœur compressé `L=1` sur les frontières causales d'entropie (`~4.5x` compression),
     et décodeur fin `L=0` conditionné par FiLM continu, consolidée par rejeu hippocampique
     (`K_c = 4`, 50 % ancre réservoir uniforme de Vitter) sous `BatchedMuon2D + AdamW`.
  4. **Éq. 4 (Mode continu)** : opérateurs partagés Woodbury–Fisher + rotations non involutives
     `SO(d)` + composition 2-pas 0-shot `P4` avec propagation de variance calibrée.
  5. **Éq. 5 (Fusion exacte `Kraft = 1`)** : produit d'experts log-linéaire à 3 scalaires avec
     matrice de Fisher exponentielle (suivi non stationnaire de `p_deep`).

Commandes :
    uv run --project oracle python -u oracle/model_hbcto_ptw.py --n0-only
    uv run --project oracle python -u oracle/model_hbcto_ptw.py --e0-bench --diagnostic \
        --bytes-list 1000000,3000000,10000000 --seeds 42,43,44 --s-width 256
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol, Self

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from oracle.core_msshkda import MSSHKDALayer
from oracle.core_fast_gdn import (
    BatchedMuon2D,
    _gdn_schur_chunk16,
    _run_msshkda_layer_fused_c16,
)

BYTE_VOCAB: int = 256
C_KERNEL_SRC: Path = ROOT / "oracle" / "ptw_beff.c"
RESULTS_DIR: Path = ROOT / "experiments" / "research" / "results"
N0_PATH: Path = RESULTS_DIR / "model_hbcto_n0.json"
FR_TRAIN_PATH: Path = ROOT / "data" / "train_multidomain" / "general_fr.txt"
FR_TEST_PATH: Path = ROOT / "data" / "derived" / "oracle" / "test.txt"
EN_TRAIN_PATH: Path = ROOT / "data" / "train_multidomain" / "general_en.txt"
EN_TEST_PATH: Path = ROOT / "data" / "benchmarks" / "wikitext103" / "test.txt"
WT103_VAL_PATH: Path = ROOT / "data" / "benchmarks" / "wikitext103" / "validation.txt"


# =============================================================================
# 1. Compilation & Wrapper ctypes strictement typé pour `oracle/ptw_beff.c`
# =============================================================================

_C_LIB_CACHE: ctypes.CDLL | None = None


def load_hbcto_c_lib() -> ctypes.CDLL:
    """Compile et charge le noyau une seule fois par processus, sans partager son ABI."""
    global _C_LIB_CACHE
    if _C_LIB_CACHE is not None:
        return _C_LIB_CACHE
    if not C_KERNEL_SRC.exists():
        raise FileNotFoundError(f"Noyau C99 introuvable : {C_KERNEL_SRC}")
    # Un .so partagé entre copies du dépôt peut avoir une signature ctypes incompatible.
    with TemporaryDirectory(prefix="c209-") as workdir:
        kernel = Path(workdir) / "c209_ptw_beff.so"
        cmd = [
            "gcc",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            str(C_KERNEL_SRC),
            "-lm",
            "-o",
            str(kernel),
        ]
        subprocess.run(cmd, check=True)
        lib = ctypes.CDLL(str(kernel))
    lib.hbcto_create.argtypes = [ctypes.c_int, ctypes.c_int32, ctypes.c_int, ctypes.c_double]
    lib.hbcto_create.restype = ctypes.c_void_p
    lib.hbcto_free.argtypes = [ctypes.c_void_p]
    lib.hbcto_free.restype = None
    lib.hbcto_state_snapshot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.hbcto_state_snapshot.restype = ctypes.c_size_t
    lib.hbcto_step_block.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.hbcto_step_block.restype = None
    lib.hbcto_fuse_block.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.hbcto_fuse_block.restype = None
    lib.hbcto_eval_readonly_block.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.hbcto_eval_readonly_block.restype = ctypes.c_int
    lib.hbcto_fuse_readonly_block.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.hbcto_fuse_readonly_block.restype = ctypes.c_double
    lib.hbcto_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.hbcto_get_stats.restype = None
    _C_LIB_CACHE = lib
    return lib


@dataclass(frozen=True)
class StepBlockOutput:
    """Sorties causales d'un bloc PTW + BEFF v2 avant observation du symbole cible."""

    pw: NDArray[np.float32]  # float32 [blen, 256]
    pep: NDArray[np.float32]  # float32 [blen, 256]
    ep_act: NDArray[np.uint8]  # uint8 [blen]
    armed: NDArray[np.uint8]  # uint8 [blen]
    seg_mask: NDArray[np.uint8]  # uint8 [blen]
    info_feats: NDArray[np.float32]  # float32 [blen, 3] = [surp/8, h_pw/8, info_rate]


@dataclass(frozen=True)
class FuseBlockOutput:
    """Pertes exactes en bits/octet (`Kraft = 1`) pour H-BCTO et ses ablations 2x2."""

    loss_ptw: NDArray[np.float64]
    loss_ptw_cal: NDArray[np.float64]
    loss_beff: NDArray[np.float64]
    loss_deep: NDArray[np.float64]
    loss_ptw_deep: NDArray[np.float64]
    loss_hbcto: NDArray[np.float64]
    pred_hbcto: NDArray[np.uint8]
    p_true_hbcto: NDArray[np.float64]


@dataclass(frozen=True)
class ReadonlyEvalOutput:
    """Sorties lecture seule (0 mutation PTW/train) avec mémoire épisodique BEFF intra-doc."""

    pw: NDArray[np.float32]  # float32 [blen, 256]
    pep: NDArray[np.float32]  # float32 [blen, 256]
    ep_act: NDArray[np.uint8]  # uint8 [blen]
    seg_mask: NDArray[np.uint8]  # uint8 [blen]
    info_feats: NDArray[np.float32]  # float32 [blen, 3]


@dataclass(frozen=True)
class ReadonlyFuseOutput:
    """Pertes en lecture seule (0 mutation d'état) sur document held-out ou rappel BWT."""

    loss_ptw: NDArray[np.float64]
    loss_ptw_cal: NDArray[np.float64]
    loss_beff: NDArray[np.float64]
    loss_deep: NDArray[np.float64]
    loss_ptw_deep: NDArray[np.float64]
    loss_fused: NDArray[np.float64]
    pred_fused: NDArray[np.uint8]
    p_true_fused: NDArray[np.float64]
    max_kraft_err: float


@dataclass(frozen=True)
class HBCTOStats:
    """Compteurs exacts d'état du noyau C99 (`PTW + BEFF + mélangeurs`)."""

    n_nodes: int
    n_entries: int
    armed_steps: int
    n_segs: int
    t_step: int
    ptw_saturated_step: int
    max_kraft_err: float
    max_mix_kraft_err: float
    beta_full: tuple[float, float, float]
    beta_nd: tuple[float, float]
    beta_ep: tuple[float, float]


def _validate_bytes(raw: NDArray[np.uint8]) -> None:
    """Refuse les tampons sans octets, non contigus ou hors du domaine C int32."""
    if (
        raw.ndim != 1
        or raw.dtype != np.uint8
        or not raw.flags.c_contiguous
        or not 0 < raw.size <= np.iinfo(np.int32).max
    ):
        raise ValueError("Vecteur uint8 contigu non vide requis (taille int32).")


def _validate_fusion(
    targets: NDArray[np.uint8],
    pw: NDArray[np.float32],
    pep: NDArray[np.float32],
    logp_deep: NDArray[np.float32],
    *masks: NDArray[np.uint8],
) -> None:
    """Vérifie tous les tampons lus par les deux fusions avant d'exposer leurs adresses."""
    _validate_bytes(targets)
    for mask in masks:
        _validate_bytes(mask)
        if mask.shape != targets.shape:
            raise ValueError("Longueur du masque incompatible avec les cibles.")
    for matrix in (pw, pep, logp_deep):
        if (
            matrix.shape != (targets.size, BYTE_VOCAB)
            or matrix.dtype != np.float32
            or not matrix.flags.c_contiguous
            or not matrix.flags.aligned
        ):
            raise ValueError("Matrice float32 contiguë et alignée de forme (n, 256) requise.")
    if not np.isfinite(logp_deep).all():
        raise FloatingPointError("Log-probabilité neuronale non finie avant fusion.")


class HBCTOCoreC:
    """Interface RAII sûre vers l'état natif C99 `HBCTOState`."""

    def __init__(
        self,
        max_depth: int = 12,
        max_nodes: int = 12_000_000,
        use_fast: bool = True,
        gamma_mix: float = 5e-4,
    ) -> None:
        self._ptr: int = 0
        if not 1 <= max_nodes <= np.iinfo(np.int32).max // 3:
            raise ValueError("La taille du pool de trois entrées par nœud doit tenir en int32.")
        if not 0 <= gamma_mix <= 1:
            raise ValueError("gamma_mix doit appartenir à [0, 1].")
        self._lib = load_hbcto_c_lib()
        ptr = self._lib.hbcto_create(
            int(max_depth), int(max_nodes), 1 if use_fast else 0, float(gamma_mix)
        )
        if not ptr:
            raise MemoryError(f"Échec allocation HBCTOState (max_nodes={max_nodes})")
        self._ptr = int(ptr)

    def _require_open(self) -> int:
        """Garantit un pointeur valide avant tout accès à l'état C."""
        if not self._ptr:
            raise RuntimeError("Le noyau est fermé.")
        return self._ptr

    def close(self) -> None:
        """Libère explicitement la mémoire C allouée."""
        if self._ptr:
            self._lib.hbcto_free(self._require_open())
            self._ptr = 0

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def state_snapshot(self) -> bytes:
        """Copie l'état natif complet pour comparer octet par octet les petits noyaux de N0."""
        size = self._lib.hbcto_state_snapshot(self._require_open(), None, 0)
        buf = ctypes.create_string_buffer(size)
        if self._lib.hbcto_state_snapshot(self._require_open(), buf, size) != size:
            raise RuntimeError("État PTW modifié pendant la capture.")
        return buf.raw

    def step_block(self, raw_with_next: NDArray[np.uint8]) -> StepBlockOutput:
        """Exécute `blen = len(raw_with_next) - 1` transitions causales PTW + BEFF v2."""
        _validate_bytes(raw_with_next)
        blen = len(raw_with_next) - 1
        if blen <= 0:
            raise ValueError("raw_with_next doit contenir au moins 2 octets.")
        pw = np.empty((blen, BYTE_VOCAB), dtype=np.float32)
        pep = np.empty((blen, BYTE_VOCAB), dtype=np.float32)
        ep_act = np.empty(blen, dtype=np.uint8)
        armed = np.empty(blen, dtype=np.uint8)
        seg_mask = np.empty(blen, dtype=np.uint8)
        info_feats = np.empty((blen, 3), dtype=np.float32)
        self._lib.hbcto_step_block(
            self._require_open(),
            raw_with_next.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            blen,
            pw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pep.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ep_act.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            armed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            seg_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            info_feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return StepBlockOutput(
            pw=pw,
            pep=pep,
            ep_act=ep_act,
            armed=armed,
            seg_mask=seg_mask,
            info_feats=info_feats,
        )

    def fuse_block(
        self,
        targets: NDArray[np.uint8],
        step_out: StepBlockOutput,
        logp_deep: NDArray[np.float32],
    ) -> FuseBlockOutput:
        """Fusionne `p_w`, `p_ep` et `log p_deep` (Éq. 5, `Kraft = 1`, Fisher exponentiel)."""
        _validate_fusion(
            targets, step_out.pw, step_out.pep, logp_deep, step_out.ep_act, step_out.armed
        )
        blen = len(targets)
        loss_ptw = np.empty(blen, dtype=np.float64)
        loss_ptw_cal = np.empty(blen, dtype=np.float64)
        loss_beff = np.empty(blen, dtype=np.float64)
        loss_deep = np.empty(blen, dtype=np.float64)
        loss_ptw_deep = np.empty(blen, dtype=np.float64)
        loss_hbcto = np.empty(blen, dtype=np.float64)
        pred_hbcto = np.empty(blen, dtype=np.uint8)
        p_true_hbcto = np.empty(blen, dtype=np.float64)
        self._lib.hbcto_fuse_block(
            self._require_open(),
            targets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            step_out.pw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            step_out.pep.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            logp_deep.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            step_out.ep_act.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            step_out.armed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            blen,
            loss_ptw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            loss_ptw_cal.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            loss_beff.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            loss_deep.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            loss_ptw_deep.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            loss_hbcto.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pred_hbcto.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            p_true_hbcto.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return FuseBlockOutput(
            loss_ptw=loss_ptw,
            loss_ptw_cal=loss_ptw_cal,
            loss_beff=loss_beff,
            loss_deep=loss_deep,
            loss_ptw_deep=loss_ptw_deep,
            loss_hbcto=loss_hbcto,
            pred_hbcto=pred_hbcto,
            p_true_hbcto=p_true_hbcto,
        )

    def eval_readonly_block(self, raw_inputs: NDArray[np.uint8]) -> ReadonlyEvalOutput:
        """Évalue l'arbre PTW gelé en lecture seule + BEFF intra-document (`0` mutation)."""
        _validate_bytes(raw_inputs)
        blen = len(raw_inputs)
        pw = np.empty((blen, BYTE_VOCAB), dtype=np.float32)
        pep = np.empty((blen, BYTE_VOCAB), dtype=np.float32)
        ep_act = np.empty(blen, dtype=np.uint8)
        seg_mask = np.empty(blen, dtype=np.uint8)
        info_feats = np.empty((blen, 3), dtype=np.float32)
        success = self._lib.hbcto_eval_readonly_block(
            self._require_open(),
            raw_inputs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            blen,
            pw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pep.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ep_act.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            seg_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            info_feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if not success:
            raise MemoryError("Allocation impossible pour la mémoire BEFF intra-document.")
        return ReadonlyEvalOutput(
            pw=pw,
            pep=pep,
            ep_act=ep_act,
            seg_mask=seg_mask,
            info_feats=info_feats,
        )

    def fuse_readonly_block(
        self,
        targets: NDArray[np.uint8],
        pw: NDArray[np.float32],
        pep: NDArray[np.float32],
        logp_deep: NDArray[np.float32],
        ep_act: NDArray[np.uint8],
    ) -> ReadonlyFuseOutput:
        """Fusionne en lecture seule `p_w`, `p_ep` intra-doc et `log p_deep` avec betas gelés."""
        _validate_fusion(targets, pw, pep, logp_deep, ep_act)
        blen = len(targets)
        loss_ptw = np.empty(blen, dtype=np.float64)
        loss_ptw_cal = np.empty(blen, dtype=np.float64)
        loss_beff = np.empty(blen, dtype=np.float64)
        loss_deep = np.empty(blen, dtype=np.float64)
        loss_ptw_deep = np.empty(blen, dtype=np.float64)
        loss_fused = np.empty(blen, dtype=np.float64)
        pred_fused = np.empty(blen, dtype=np.uint8)
        p_true_fused = np.empty(blen, dtype=np.float64)
        max_kraft_err = self._lib.hbcto_fuse_readonly_block(
            self._require_open(),
            targets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pep.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            logp_deep.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ep_act.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            blen,
            loss_ptw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            loss_ptw_cal.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            loss_beff.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            loss_deep.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            loss_ptw_deep.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            loss_fused.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pred_fused.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            p_true_fused.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if not math.isfinite(max_kraft_err):
            raise FloatingPointError("Distribution non finie dans la fusion gelée.")
        return ReadonlyFuseOutput(
            loss_ptw=loss_ptw,
            loss_ptw_cal=loss_ptw_cal,
            loss_beff=loss_beff,
            loss_deep=loss_deep,
            loss_ptw_deep=loss_ptw_deep,
            loss_fused=loss_fused,
            pred_fused=pred_fused,
            p_true_fused=p_true_fused,
            max_kraft_err=max_kraft_err,
        )

    def stats(self) -> HBCTOStats:
        """Retourne les compteurs courants et l'erreur maximale de Kraft."""
        i64 = np.zeros(6, dtype=np.int64)
        f64 = np.zeros(9, dtype=np.float64)
        self._lib.hbcto_get_stats(
            self._require_open(),
            i64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return HBCTOStats(
            n_nodes=int(i64[0]),
            n_entries=int(i64[1]),
            armed_steps=int(i64[2]),
            n_segs=int(i64[3]),
            t_step=int(i64[4]),
            ptw_saturated_step=int(i64[5]),
            max_kraft_err=float(f64[0]),
            max_mix_kraft_err=float(f64[1]),
            beta_full=(float(f64[2]), float(f64[3]), float(f64[4])),
            beta_nd=(float(f64[5]), float(f64[6])),
            beta_ep=(float(f64[7]), float(f64[8])),
        )


# =============================================================================
# 2. Pyramide Causale Continue `CausalEntropyMSSHKDAPyramid` (Éq. 3, 100 % D4)
#    + Baselines iso-paramètres (`MS-GDN flat`, `RCH-MSGDN P=4`, `RoPE Transformer`)
# =============================================================================


@dataclass(frozen=True)
class PyramidStreamState:
    """État récurrent complet pour évaluation causale streaming sans troncature."""

    enc_state: Tensor
    core_states: tuple[Tensor | None, ...]
    dec_state: Tensor
    last_c: Tensor  # [B, 1, S]


_FLA_GDN_STATE: str = "untested"  # "untested" | "ok" | "unavailable"


class _FlaChunkGDN(Protocol):
    """Signature du noyau facultatif chargé sur les machines CUDA."""

    def __call__(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        /,
        *,
        scale: float,
        initial_state: Tensor | None,
        output_final_state: bool,
    ) -> tuple[Tensor, Tensor]: ...


_FLA_CHUNK_GDN: _FlaChunkGDN | None = None


def _init_fla_triton_if_available(device: torch.device) -> bool:
    """Vérifie une fois la parité numérique de `fla-core` avec le calcul de référence."""
    global _FLA_GDN_STATE, _FLA_CHUNK_GDN
    if device.type != "cuda":
        return False
    if _FLA_GDN_STATE == "ok":
        return True
    if _FLA_GDN_STATE == "unavailable":
        return False
    try:
        from fla.ops.gated_delta_rule import (  # type: ignore[import-not-found]
            chunk_gated_delta_rule,
        )

        with torch.no_grad():
            g = torch.Generator(device=device).manual_seed(0)
            q_h = F.normalize(torch.randn((2, 4, 64, 16), device=device, generator=g), dim=-1)
            k_h = F.normalize(torch.randn((2, 4, 64, 16), device=device, generator=g), dim=-1)
            v_h = torch.randn((2, 4, 64, 16), device=device, generator=g)
            alpha_h = torch.sigmoid(torch.randn((2, 4, 64), device=device, generator=g)).clamp(
                min=0.05
            )
            beta_h = 2.0 * torch.sigmoid(torch.randn((2, 4, 64), device=device, generator=g))
            s0 = torch.randn((2, 4, 16, 16), device=device, generator=g) * 0.1

            o_ref, s_ref = _gdn_schur_chunk16(q_h, k_h, v_h, alpha_h, beta_h, s_init=s0)
            # fla attend [B, T, H, K/V] et g, beta [B, T, H] avec scale=1.0
            o_fla, s_fla = chunk_gated_delta_rule(
                q_h.transpose(1, 2).contiguous(),
                k_h.transpose(1, 2).contiguous(),
                v_h.transpose(1, 2).contiguous(),
                torch.log(alpha_h.clamp(min=1e-6)).transpose(1, 2).contiguous(),
                beta_h.transpose(1, 2).contiguous(),
                scale=1.0,
                initial_state=s0.contiguous(),
                output_final_state=True,
            )
            o_diff = float((o_ref - o_fla.transpose(1, 2)).abs().max().item())
            s_diff = float((s_ref - s_fla).abs().max().item())
            o_cos = float(
                F.cosine_similarity(
                    o_ref.reshape(-1), o_fla.transpose(1, 2).reshape(-1), dim=0
                ).item()
            )
            # Triton chunk_gated_delta_rule utilise TF32 (mantisse 10 bits -> ~5e-3 max abs)
            if o_diff < 1.5e-2 and s_diff < 1.5e-2 and o_cos > 0.9999:
                _FLA_CHUNK_GDN = chunk_gated_delta_rule
                _FLA_GDN_STATE = "ok"
                print(
                    f"[CUDA] Triton fla chunk_gated_delta_rule parité OK "
                    f"(o_diff={o_diff:.2e}, s_diff={s_diff:.2e}, cos={o_cos:.6f})",
                    flush=True,
                )
                return True
            print(
                f"[CUDA] fla parité insuffisante (o_diff={o_diff:.2e}, s_diff={s_diff:.2e}, "
                f"cos={o_cos:.6f}), repli PyTorch C=16.",
                flush=True,
            )
    except (ImportError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
        print(f"[CUDA] fla-core indisponible ({exc}), repli PyTorch C=16.", flush=True)
    _FLA_GDN_STATE = "unavailable"
    return False


def _run_msshkda_layer_fast(
    layer: MSSHKDALayer,
    x: Tensor,
    state: Tensor | None = None,
    info_rate: Tensor | None = None,
    eta_info: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Exécute `MSSHKDALayer` via Triton `fla-core` sur CUDA ou Schur `C=16` sur CPU.

    Si `info_rate [B, T]` et `eta_info [H]` sont fournis, module l'horloge propre
    d'information $\\Delta\\tau_t^{(h)} = (1 - \\gamma_h) + \\gamma_h s_t \\in [0.05, 1]$
    sur `(log_a, beta)` sans casser la stabilité Triton ni jeter un seul octet.
    """
    use_triton = _init_fla_triton_if_available(x.device)
    if (not use_triton) and (info_rate is None or eta_info is None):
        return _run_msshkda_layer_fused_c16(layer, x, state=state)

    assert not layer.use_spherical and layer.use_delta and layer.sign_proj is None
    bsz, t_len, _ = x.shape
    h_in = layer.ln1(x)
    w_qkv = torch.cat([layer.q_proj.weight, layer.k_proj.weight, layer.v_proj.weight], dim=0)
    qkv = F.linear(h_in, w_qkv).view(bsz, t_len, 3, layer.n_heads, layer.head_dim)
    q_lin, k_lin, v_lin = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

    assert layer.alpha_proj.bias is not None and layer.beta_proj.bias is not None
    w_ab = torch.cat([layer.alpha_proj.weight, layer.beta_proj.weight], dim=0)
    b_ab = torch.cat([layer.alpha_proj.bias, layer.beta_proj.bias], dim=0)
    ab = F.linear(h_in, w_ab, b_ab)
    z_a = ab[..., : layer.n_heads]
    z_b = ab[..., layer.n_heads :]

    dev = x.device
    d_h = layer.head_dim
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        q = F.normalize(q_lin.float(), dim=-1)
        k = F.normalize(k_lin.float(), dim=-1)
        v = v_lin.float()
        exps = layer.decay_exps.float().view(1, 1, layer.n_heads)
        log_a = (-exps * F.softplus(-z_a.float())).clamp(min=math.log(1e-5))
        beta = 2.0 * torch.sigmoid(z_b.float())
        if info_rate is not None and eta_info is not None:
            gamma_h = torch.sigmoid(eta_info.float()).view(1, 1, layer.n_heads)
            dtau = (1.0 - gamma_h) + gamma_h * info_rate.float().clamp(0.05, 1.0).unsqueeze(-1)
            log_a = log_a * dtau
            beta = beta * dtau

        s0 = None if state is None else state.float()
        if use_triton:
            pad_d = max(0, 16 - d_h)
            if pad_d > 0:
                q = F.pad(q, (0, pad_d))
                k = F.pad(k, (0, pad_d))
                v = F.pad(v, (0, pad_d))
                if s0 is not None:
                    s0 = F.pad(s0, (0, pad_d, 0, pad_d))
            # Triton spécialise USE_INITIAL_STATE. Dès le préchauffage, utiliser en
            # inférence le même noyau que pour la reprise du bloc suivant.
            if s0 is None and not torch.is_grad_enabled():
                s0 = q.new_zeros((bsz, layer.n_heads, k.shape[-1], v.shape[-1]))
            assert _FLA_CHUNK_GDN is not None
            o_out, s_out = _FLA_CHUNK_GDN(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                log_a.contiguous(),
                beta.contiguous(),
                scale=1.0,
                initial_state=None if s0 is None else s0.contiguous(),
                output_final_state=True,
            )
            if pad_d > 0:
                o_out = o_out[..., :d_h]
                s_out = s_out[:, :, :d_h, :d_h]
        else:
            o_h, s_out = _gdn_schur_chunk16(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                torch.exp(log_a).transpose(1, 2),
                beta.transpose(1, 2),
                s_init=s0,
            )
            o_out = o_h.transpose(1, 2)

    y = o_out.to(dtype=x.dtype).reshape(bsz, t_len, layer.proj_dim)
    x_mid = x + layer.o_proj(y)
    h2 = layer.ln2(x_mid)
    w_gu = torch.cat([layer.w_gate.weight, layer.w_up.weight], dim=0)
    gu = F.linear(h2, w_gu)
    g_part, u_part = gu.chunk(2, dim=-1)
    x_out = x_mid + layer.w_down(F.silu(g_part) * u_part)
    return x_out, s_out


class CausalEntropyMSSHKDAPyramid(nn.Module):
    """Pyramide causale continue par entropie H(p_w) (Éq. 3, 0 quantification, 0 boucle Python).

    Paramètre unique d'échelle `s_width` (`D4`) :
      - `enc` (`1` couche `MSSHKDALayer`, niveau fin `L=0`),
      - regroupement causal sur les frontières d'entropie `seg_mask` (`cumsum` + `gather`),
      - `core` (`n_core_layers` couches `MSSHKDALayer`, niveau segment `L=1`, `~4.5x` plus court),
      - diffusion causale `c_per_byte` (état macro strictement antérieur ou au bord courant) + FiLM,
      - `dec` (`1` couche `MSSHKDALayer`, niveau fin `L=0`) + tête linéaire `256`.
    """

    def __init__(self, s_width: int = 256, n_core_layers: int = 6) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_core_layers = n_core_layers
        self.emb = nn.Embedding(BYTE_VOCAB, s_width)
        self.enc = MSSHKDALayer(s_width, use_spherical=False)
        self.core = nn.ModuleList(
            [MSSHKDALayer(s_width, use_spherical=False) for _ in range(n_core_layers)]
        )
        self.dec = MSSHKDALayer(s_width, use_spherical=False)
        self.init_c = nn.Parameter(torch.zeros(1, 1, s_width))
        self.film = nn.Linear(s_width, 2 * s_width)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.ln_out = nn.LayerNorm(s_width)
        self.head = nn.Linear(s_width, BYTE_VOCAB)

    def _pack_boundaries_vectorized(
        self,
        h0: Tensor,
        seg_mask_bool: Tensor,
    ) -> tuple[Tensor, Tensor, int]:
        """Extrait les états de frontières `z_segs [B, M_max, S]` et `seg_id [B, T]` sans boucle.

        Garantit la causalité stricte : `seg_id[b, t]` vaut `0` avant la 1re frontière et `j`
        à partir de la `j`-ème frontière (`j >= 1`), de sorte que `c_pad[b, seg_id[b, t]]` ne
        dépend jamais d'un octet futur `t' > t`.
        """
        bsz, t_len, dim = h0.shape
        seg_id = seg_mask_bool.long().cumsum(dim=1)  # [B, T] dans [0, n_segs[b]]
        counts = seg_id[:, -1]  # [B]
        m_max = int(counts.max().item()) if t_len > 0 else 0
        if m_max == 0:
            empty = torch.zeros((bsz, 0, dim), device=h0.device, dtype=h0.dtype)
            return empty, seg_id, 0

        # Placement direct en O(B*T) sans synchronisation GPU->CPU (`scatter_add_` masqué)
        slot_idx = (seg_id - 1).clamp(min=0).unsqueeze(-1).expand(-1, -1, dim)
        z_segs = torch.zeros((bsz, m_max, dim), device=h0.device, dtype=h0.dtype)
        z_segs.scatter_add_(1, slot_idx, h0 * seg_mask_bool.unsqueeze(-1).to(h0.dtype))
        return z_segs, seg_id, m_max

    def _forward_impl(
        self,
        x_bytes: Tensor,
        seg_mask: Tensor | None,
        state: PyramidStreamState | None,
    ) -> tuple[Tensor, PyramidStreamState]:
        bsz, t_len = x_bytes.shape
        dev = x_bytes.device
        if seg_mask is None:
            # Repli uniforme déterministe uniquement si aucun masque causal n'est fourni
            seg_mask_bool = (torch.arange(t_len, device=dev) % 4 == 3).unsqueeze(0).expand(bsz, -1)
        else:
            seg_mask_bool = seg_mask.bool()

        x_emb = self.emb(x_bytes)
        h0, enc_new = _run_msshkda_layer_fast(
            self.enc, x_emb, state=None if state is None else state.enc_state
        )

        z_segs, seg_id, m_max = self._pack_boundaries_vectorized(h0, seg_mask_bool)
        c_prev = (
            self.init_c.to(dtype=h0.dtype, device=dev).expand(bsz, 1, -1)
            if state is None
            else state.last_c.to(dtype=h0.dtype, device=dev)
        )
        new_core_states: list[Tensor | None] = []
        if m_max > 0:
            c_cur = z_segs
            for idx, layer in enumerate(self.core):
                assert isinstance(layer, MSSHKDALayer)
                st_i = None if state is None else state.core_states[idx]
                c_cur, st_new = _run_msshkda_layer_fast(layer, c_cur, state=st_i)
                new_core_states.append(st_new)
            c_pad = torch.cat([c_prev, c_cur], dim=1)  # [B, 1 + m_max, S]
            c_per_byte = c_pad.gather(1, seg_id.unsqueeze(-1).expand(bsz, t_len, self.s_width))
            last_idx = seg_id[:, -1].view(bsz, 1, 1).expand(bsz, 1, self.s_width)
            next_last_c = c_pad.gather(1, last_idx)
        else:
            new_core_states = (
                [None] * self.n_core_layers if state is None else list(state.core_states)
            )
            c_per_byte = c_prev.expand(bsz, t_len, self.s_width)
            next_last_c = c_prev

        # Chemin résiduel direct `h0 + c_per_byte` + modulation FiLM (flux de gradient O(1) dès le pas 1)
        gamma, beta = self.film(c_per_byte).chunk(2, dim=-1)
        h_dec_in = (h0 + c_per_byte) * (1.0 + gamma) + beta
        h_dec, dec_new = _run_msshkda_layer_fast(
            self.dec, h_dec_in, state=None if state is None else state.dec_state
        )
        logits = self.head(self.ln_out(h_dec))
        next_state = PyramidStreamState(
            enc_state=enc_new.detach(),
            core_states=tuple(None if s is None else s.detach() for s in new_core_states),
            dec_state=dec_new.detach(),
            last_c=next_last_c.detach(),
        )
        return logits, next_state

    def forward_logits(self, x_bytes: Tensor, seg_mask: Tensor | None = None) -> Tensor:
        """Retourne les logits `[B, T, 256]` sans portage d'état (entraînement batché)."""
        logits, _ = self._forward_impl(x_bytes, seg_mask, state=None)
        return logits

    def forward_streaming(
        self,
        x_bytes: Tensor,
        seg_mask: Tensor | None,
        state: object,
    ) -> tuple[Tensor, object]:
        """Retourne `(logits, next_state)` avec portage récurrent exact entre blocs (`B=1`)."""
        st = state if isinstance(state, PyramidStreamState) else None
        return self._forward_impl(x_bytes, seg_mask, state=st)


class MSGDNFlatModel(nn.Module):
    """Baseline iso-paramètres `MS-GDN` plate (`n_layers` couches `MSSHKDALayer` sans pyramide)."""

    def __init__(self, s_width: int = 256, n_layers: int = 8) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_layers = n_layers
        self.emb = nn.Embedding(BYTE_VOCAB, s_width)
        self.layers = nn.ModuleList(
            [MSSHKDALayer(s_width, use_spherical=False) for _ in range(n_layers)]
        )
        self.ln_out = nn.LayerNorm(s_width)
        self.head = nn.Linear(s_width, BYTE_VOCAB)

    def _run(
        self, x_bytes: Tensor, states: tuple[Tensor, ...] | None
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        h = self.emb(x_bytes)
        new_states: list[Tensor] = []
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, MSSHKDALayer)
            st = None if states is None else states[idx]
            h, st_new = _run_msshkda_layer_fast(layer, h, state=st)
            new_states.append(st_new.detach())
        return self.head(self.ln_out(h)), tuple(new_states)

    def forward_logits(self, x_bytes: Tensor, seg_mask: Tensor | None = None) -> Tensor:
        _ = seg_mask
        logits, _ = self._run(x_bytes, states=None)
        return logits

    def forward_streaming(
        self,
        x_bytes: Tensor,
        seg_mask: Tensor | None,
        state: object,
    ) -> tuple[Tensor, object]:
        _ = seg_mask
        st = state if isinstance(state, tuple) else None
        return self._run(x_bytes, states=st)


class ITMSGDNModel(nn.Module):
    """Information-Time Multi-Scale Gated DeltaNet (`D4` homogène, 100 % natif Triton).

    Chaque couche `MSSHKDALayer` conserve la résolution octet complète (`L=0`) tandis que
    les têtes lentes évoluent en temps propre d'information $\\Delta\\tau_t^{(h)}$ piloté
    par la surprise causale réalisée $I_w(x_t)$ (et l'entropie prédictive $H(p_w)$ injectée
    en entrée de couche 0). En mode `residual_mode=True`, `head` est initialisée à zéro
    afin que $f_\\theta \\equiv 0$ au pas 0 (dérivée de Radon–Nikodym sur `PTW`).
    """

    def __init__(
        self,
        s_width: int = 256,
        n_layers: int = 8,
        use_info_time: bool = True,
        zero_init_head: bool = True,
        use_info_proj: bool = True,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_layers = n_layers
        self.use_info_time = use_info_time
        self.use_info_proj = use_info_proj
        self.uses_info_feats = use_info_time or use_info_proj
        self.emb = nn.Embedding(BYTE_VOCAB, s_width)
        self.info_proj: nn.Linear | None = None
        self.eta_info = nn.ParameterList()
        self.layers = nn.ModuleList(
            [MSSHKDALayer(s_width, use_spherical=False) for _ in range(n_layers)]
        )
        if use_info_time:
            first_layer = self.layers[0]
            assert isinstance(first_layer, MSSHKDALayer)
            n_h = first_layer.n_heads
            # h=0 rapide -> gamma=0.05 (horloge octet) ; h=H-1 lent -> gamma=0.90 (temps d'info)
            g_init = torch.linspace(0.05, 0.90, n_h, dtype=torch.float32)
            eta_init = torch.log(g_init / (1.0 - g_init))
            for _ in range(n_layers):
                self.eta_info.append(nn.Parameter(eta_init.clone()))
        self.ln_out = nn.LayerNorm(s_width)
        self.head = nn.Linear(s_width, BYTE_VOCAB)
        if zero_init_head:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        # Construire la projection en dernier préserve les poids communs à graine fixée.
        if use_info_proj:
            self.info_proj = nn.Linear(2, s_width, bias=False)
            nn.init.zeros_(self.info_proj.weight)

    def _run(
        self,
        x_bytes: Tensor,
        info_feats: Tensor | None,
        states: tuple[Tensor, ...] | None,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        h = self.emb(x_bytes)
        info_rate: Tensor | None = None
        if info_feats is not None:
            if self.use_info_proj:
                assert self.info_proj is not None
                h = h + self.info_proj(info_feats[..., :2].to(dtype=h.dtype))
            if self.use_info_time:
                info_rate = info_feats[..., 2]
        new_states: list[Tensor] = []
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, MSSHKDALayer)
            st = None if states is None else states[idx]
            eta = self.eta_info[idx] if (self.use_info_time and info_rate is not None) else None
            h, st_new = _run_msshkda_layer_fast(
                layer, h, state=st, info_rate=info_rate, eta_info=eta
            )
            new_states.append(st_new.detach())
        return self.head(self.ln_out(h)), tuple(new_states)

    def forward_logits(
        self,
        x_bytes: Tensor,
        seg_mask: Tensor | None = None,
        info_feats: Tensor | None = None,
    ) -> Tensor:
        """Retourne les logits (ou résidus en log-cotes) `[B, T, 256]`."""
        _ = seg_mask
        logits, _ = self._run(x_bytes, info_feats=info_feats, states=None)
        return logits

    def forward_streaming(
        self,
        x_bytes: Tensor,
        seg_mask: Tensor | None,
        state: object,
        info_feats: Tensor | None = None,
    ) -> tuple[Tensor, object]:
        """Retourne `(logits, next_state)` avec portage récurrent exact entre blocs (`B=1`)."""
        _ = seg_mask
        st = state if isinstance(state, tuple) else None
        return self._run(x_bytes, info_feats=info_feats, states=st)


class RCHFixedPyramidModel(nn.Module):
    """Baseline iso-paramètres `RCH-MSGDN (P=4)` (`UCLM v3` cœur patch fixe sans entropie)."""

    def __init__(self, s_width: int = 256, n_core_layers: int = 6, patch: int = 4) -> None:
        super().__init__()
        self.patch = patch
        self.pyr = CausalEntropyMSSHKDAPyramid(s_width=s_width, n_core_layers=n_core_layers)

    def _fixed_mask(self, bsz: int, t_len: int, device: torch.device, offset: int) -> Tensor:
        idx = torch.arange(t_len, device=device) + offset
        return (idx % self.patch == (self.patch - 1)).unsqueeze(0).expand(bsz, -1)

    def forward_logits(self, x_bytes: Tensor, seg_mask: Tensor | None = None) -> Tensor:
        _ = seg_mask
        bsz, t_len = x_bytes.shape
        return self.pyr.forward_logits(x_bytes, self._fixed_mask(bsz, t_len, x_bytes.device, 0))

    def forward_streaming(
        self,
        x_bytes: Tensor,
        seg_mask: Tensor | None,
        state: object,
    ) -> tuple[Tensor, object]:
        _ = seg_mask
        bsz, t_len = x_bytes.shape
        if isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], int):
            pyr_st, offset = state
        else:
            pyr_st, offset = None, 0
        mask = self._fixed_mask(bsz, t_len, x_bytes.device, offset)
        logits, next_st = self.pyr.forward_streaming(x_bytes, mask, pyr_st)
        return logits, (next_st, offset + t_len)


def _apply_rope(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    """Applique RoPE sur `q, k [B, H, T, d_h]`."""

    def _rot(x: Tensor) -> Tensor:
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    return q * cos + _rot(q) * sin, k * cos + _rot(k) * sin


class RoPEBlock(nn.Module):
    """Bloc Transformer causal standard RoPE + LayerNorm + SwiGLU (iso-architecture)."""

    def __init__(self, s_width: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = s_width // n_heads
        self.ln1 = nn.LayerNorm(s_width)
        self.qkv = nn.Linear(s_width, 3 * s_width, bias=False)
        self.o_proj = nn.Linear(s_width, s_width, bias=False)
        self.ln2 = nn.LayerNorm(s_width)
        ff_dim = round(2.125 * s_width)
        ff_dim = max(64, (ff_dim + 15) // 16 * 16)
        self.w_gate = nn.Linear(s_width, ff_dim, bias=False)
        self.w_up = nn.Linear(s_width, ff_dim, bias=False)
        self.w_down = nn.Linear(ff_dim, s_width, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        bsz, t_len, dim = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(bsz, t_len, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(bsz, t_len, dim)
        x = x + self.o_proj(y)
        h2 = self.ln2(x)
        output: Tensor = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return output


class RoPETransformerModel(nn.Module):
    """Baseline iso-paramètres Transformer causal RoPE (`n_layers = 8`, `ctx_len = 512`)."""

    def __init__(self, s_width: int = 256, n_layers: int = 8, ctx_len: int = 512) -> None:
        super().__init__()
        if s_width < 2 or s_width % 2 or ctx_len < 1:
            raise ValueError("RoPE exige une largeur positive paire et un contexte positif.")
        self.s_width = s_width
        # Choisir la dimension paire la plus proche de 32 qui couvre exactement la largeur.
        self.n_heads = min(
            (h for h in range(1, s_width // 2 + 1) if s_width % h == 0 and (s_width // h) % 2 == 0),
            key=lambda h: abs(s_width // h - 32),
        )
        self.head_dim = s_width // self.n_heads
        self.ctx_len = ctx_len
        self.emb = nn.Embedding(BYTE_VOCAB, s_width)
        self.blocks = nn.ModuleList([RoPEBlock(s_width, self.n_heads) for _ in range(n_layers)])
        self.ln_out = nn.LayerNorm(s_width)
        self.head = nn.Linear(s_width, BYTE_VOCAB)
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.inv_freq: Tensor
        self.register_buffer("inv_freq", inv_freq)

    def _rope_tables(
        self, t_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[Tensor, Tensor]:
        pos = torch.arange(t_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device))
        emb = torch.repeat_interleave(freqs, 2, dim=-1)
        return emb.cos().to(dtype).view(1, 1, t_len, -1), emb.sin().to(dtype).view(1, 1, t_len, -1)

    def _encode(self, x_bytes: Tensor) -> Tensor:
        """Expose le préfixe normalisé avant sa projection dans le vocabulaire."""
        h = self.emb(x_bytes)
        cos, sin = self._rope_tables(int(x_bytes.shape[1]), h.device, h.dtype)
        for blk in self.blocks:
            assert isinstance(blk, RoPEBlock)
            h = blk(h, cos, sin)
        hidden: Tensor = self.ln_out(h)
        return hidden

    def forward_logits(self, x_bytes: Tensor, seg_mask: Tensor | None = None) -> Tensor:
        _ = seg_mask
        logits: Tensor = self.head(self._encode(x_bytes))
        return logits

    def forward_streaming(
        self,
        x_bytes: Tensor,
        seg_mask: Tensor | None,
        state: object,
    ) -> tuple[Tensor, object]:
        """Ancre les fenêtres sur le flux, avec 449 à 512 octets après amorçage à contexte 512."""
        _ = seg_mask
        return self._stream_windows(x_bytes, state, self.forward_logits)

    def _stream_windows(
        self, x_bytes: Tensor, state: object, project: Callable[[Tensor], Tensor]
    ) -> tuple[Tensor, Tensor]:
        """Conserve une seule sortie par position, avant toute lecture de mémoire externe."""
        prefix = state if isinstance(state, Tensor) else x_bytes[:, :0]
        full = torch.cat((prefix, x_bytes), dim=1)
        batch, total = full.shape
        stride = max(1, self.ctx_len // 8)
        # Le masque causal rend le remplissage droit invisible aux sorties conservées.
        pad = self.ctx_len - total if total < self.ctx_len else (self.ctx_len - total) % stride
        windows = F.pad(full, (0, pad)).unfold(1, self.ctx_len, stride)
        scores = project(windows.flatten(0, 1)).reshape(batch, windows.size(1), self.ctx_len, -1)
        tails = scores[:, 1:, -stride:].flatten(1, 2)
        logits = torch.cat((scores[:, 0], tails), dim=1)[:, prefix.shape[1] : total]
        # Le suffixe démarre à la première fenêtre inachevée, même pour une coupe au milieu.
        start = max(0, (total - self.ctx_len) // stride + 1) * stride
        return logits, full[:, start:].detach().clone()


@torch.no_grad()
def _check_rope_streaming(device: torch.device) -> tuple[float, int, int]:
    """Compare le flux entier, les coupes irrégulières et les fenêtres causales de référence."""
    model = RoPETransformerModel(s_width=64, n_layers=2).to(device).eval()
    x = torch.randint(BYTE_VOCAB, (1, 768), device=device)
    whole, _ = model.forward_streaming(x, None, None)
    state: object = None
    errors: list[Tensor] = []
    contexts: list[int] = []
    start = 0
    # Après amorçage, chaque morceau reste dans une seule fenêtre de référence.
    for end in (17, 511, 512, 513, 569, 576, 640, 692, 704, 768):
        part, next_state = model.forward_streaming(x[:, start:end], None, state)
        errors.append((part - whole[:, start:end]).abs().max())
        if start >= model.ctx_len:
            assert isinstance(state, Tensor)
            history = state.shape[1]
            contexts.extend(range(history + 1, history + end - start + 1))
            reference = model.forward_logits(x[:, start - history : end])[:, history:]
            errors.append((part - reference).abs().max())
        state = next_state
        start = end
    return float(torch.stack(errors).max().item()), min(contexts), max(contexts)


CausalByteModel = (
    ITMSGDNModel
    | CausalEntropyMSSHKDAPyramid
    | RoPETransformerModel
    | RCHFixedPyramidModel
    | MSGDNFlatModel
)


def count_params(model: nn.Module) -> int:
    """Compte le nombre total de paramètres entraînables."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# 3. Consolidation hippocampique uniforme (`BatchedMuon2D + AdamW` + réservoir Vitter)
# =============================================================================


class HippocampalTrainer:
    """Optimiseur en ligne `BatchedMuon2D + AdamW` + ancre réservoir uniforme de Vitter (`K_c=4`).

    Appliqué identiquement à `H-BCTO` (`p_deep` ou résiduel `L_res`) et à toutes les baselines `E0`.
    """

    def __init__(
        self,
        model: CausalByteModel,
        device: torch.device,
        seed: int = 42,
        chunk_len: int = 512,
        reservoir_cap: int = 2048,
        lr_muon: float = 0.015,
        lr_adam: float = 1.5e-3,
        k_cons: int = 4,
        use_amp_bf16: bool = True,
        residual_mode: bool = False,
        store_info_feats: bool = False,
    ) -> None:
        if chunk_len < 1 or k_cons < 1:
            raise ValueError("La consolidation exige une longueur et un nombre de pas positifs.")
        self.model = model.to(device)
        self.device = device
        self.chunk_len = chunk_len
        self.reservoir_cap = reservoir_cap
        self.k_cons = k_cons
        self.use_amp = use_amp_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.residual_mode = residual_mode
        self.store_info_feats = store_info_feats
        self.rng = np.random.default_rng(seed)

        muon_params: list[nn.Parameter] = []
        adam_params: list[nn.Parameter] = []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if (
                p.ndim == 2
                and ("emb" not in name)
                and ("head" not in name)
                and ("film" not in name)
                and ("info_proj" not in name)
            ):
                muon_params.append(p)
            else:
                adam_params.append(p)

        self.base_lr_muon = lr_muon
        self.base_lr_adam = lr_adam
        self.warmup_steps = 32
        self.opt_steps = 0
        self.opt_muon: BatchedMuon2D | None = (
            BatchedMuon2D(muon_params, lr=lr_muon, momentum=0.92, weight_decay=0.01)
            if muon_params
            else None
        )
        self.opt_adam = torch.optim.AdamW(adam_params, lr=lr_adam, weight_decay=0.01)

        # Réservoir uniforme de Vitter en RAM CPU
        self.res_x = np.zeros((reservoir_cap, chunk_len), dtype=np.uint8)
        # Le marqueur de perte ignorée doit survivre au rejeu et rester distinct des 256 octets.
        self.res_y = np.zeros((reservoir_cap, chunk_len), dtype=np.int16)
        self.res_m = np.zeros((reservoir_cap, chunk_len), dtype=np.uint8)
        self.res_pw_q: NDArray[np.uint8] | None = (
            np.zeros((reservoir_cap, chunk_len, BYTE_VOCAB), dtype=np.uint8)
            if residual_mode
            else None
        )
        self.res_info: NDArray[np.float16] | None = (
            np.zeros((reservoir_cap, chunk_len, 3), dtype=np.float16) if store_info_feats else None
        )
        self.res_size: int = 0
        self.chunks_seen: int = 0

    def _reservoir_add(
        self,
        x_c: NDArray[np.uint8],
        y_c: NDArray[np.int16],
        m_c: NDArray[np.uint8],
        pw_q_c: NDArray[np.uint8] | None = None,
        info_c: NDArray[np.float16] | None = None,
    ) -> None:
        """Algorithme R de Vitter : chaque chunk passé a probabilité exacte `cap / seen`."""
        self.chunks_seen += 1
        if self.res_size < self.reservoir_cap:
            slot = self.res_size
            self.res_size += 1
        else:
            j = int(self.rng.integers(0, self.chunks_seen))
            if j >= self.reservoir_cap:
                return
            slot = j
        self.res_x[slot] = x_c
        self.res_y[slot] = y_c
        self.res_m[slot] = m_c
        if self.res_pw_q is not None and pw_q_c is not None:
            self.res_pw_q[slot] = pw_q_c
        if self.res_info is not None and info_c is not None:
            self.res_info[slot] = info_c

    def _batch_loss(
        self, bx: Tensor, by: Tensor, bm: Tensor | None, bi: Tensor | None, lw_t: Tensor | None
    ) -> Tensor:
        """Calcule la perte du lot courant et des ancres, sans compter le remplissage."""
        if isinstance(self.model, ITMSGDNModel) and self.model.uses_info_feats:
            assert bi is not None
            logits = self.model.forward_logits(bx, bm, info_feats=bi)
        else:
            logits = self.model.forward_logits(bx, bm)
        if lw_t is not None:
            logits_eff = lw_t + logits.float()
        else:
            logits_eff = logits
        return F.cross_entropy(
            logits_eff.reshape(-1, BYTE_VOCAB), by.reshape(-1), ignore_index=-100
        )

    def consolidate_window(
        self,
        x_win: NDArray[np.uint8],
        y_win: NDArray[np.uint8],
        seg_win: NDArray[np.uint8] | None,
        pw_win: NDArray[np.float32] | None = None,
        info_win: NDArray[np.float32] | None = None,
    ) -> None:
        """Consolide toutes les transitions jusqu'au gel, avec rejeu des seules cibles réelles."""
        n = int(x_win.shape[0])
        if n == 0 or y_win.shape != (n,):
            raise ValueError("Chaque entrée de la fenêtre non vide doit avoir une cible.")
        c_len = self.chunk_len
        n_cur = (n + c_len - 1) // c_len

        def as_chunks[T: np.generic](values: NDArray[T], fill: int = 0) -> NDArray[T]:
            """Complète à droite le dernier segment causal sans lire le bloc suivant."""
            if len(values) != n:
                raise ValueError("Les signaux de consolidation doivent couvrir la même fenêtre.")
            if n == n_cur * c_len:
                return values.reshape(n_cur, c_len, *values.shape[1:])
            padded = np.full((n_cur * c_len, *values.shape[1:]), fill, dtype=values.dtype)
            padded[:n] = values
            return padded.reshape(n_cur, c_len, *values.shape[1:])

        x_cur = as_chunks(x_win)
        y_cur = as_chunks(y_win.astype(np.int16), fill=-100)
        m_cur = (
            as_chunks(seg_win) if seg_win is not None else np.zeros((n_cur, c_len), dtype=np.uint8)
        )
        pw_q_cur: NDArray[np.uint8] | None = None
        if self.residual_mode:
            assert pw_win is not None
            lw_cur = np.clip(np.log(np.maximum(pw_win, 1e-12)), -12.0, 0.0)
            pw_q_cur = as_chunks(np.rint((-lw_cur) * (255.0 / 12.0)).astype(np.uint8))
        info_cur: NDArray[np.float16] | None = None
        if self.store_info_feats:
            assert info_win is not None
            info_cur = as_chunks(info_win.astype(np.float16))

        self.model.train()
        for _ in range(self.k_cons):
            if self.res_size > 0:
                n_anc = min(n_cur, self.res_size)
                anc_idx = self.rng.integers(0, self.res_size, size=n_anc)
                bx_np = np.concatenate([x_cur, self.res_x[anc_idx]], axis=0)
                by_np = np.concatenate([y_cur, self.res_y[anc_idx]], axis=0)
                bm_np = np.concatenate([m_cur, self.res_m[anc_idx]], axis=0)
                bpw_np = (
                    np.concatenate([pw_q_cur, self.res_pw_q[anc_idx]], axis=0)
                    if (pw_q_cur is not None and self.res_pw_q is not None)
                    else None
                )
                bi_np = (
                    np.concatenate([info_cur, self.res_info[anc_idx]], axis=0)
                    if (info_cur is not None and self.res_info is not None)
                    else None
                )
            else:
                bx_np, by_np, bm_np = x_cur, y_cur, m_cur
                bpw_np = pw_q_cur
                bi_np = info_cur

            bx = torch.from_numpy(bx_np).to(device=self.device, dtype=torch.long)
            by = torch.from_numpy(by_np).to(device=self.device, dtype=torch.long)
            bm = (
                torch.from_numpy(bm_np).to(device=self.device, dtype=torch.bool)
                if seg_win is not None
                else None
            )
            bi = (
                torch.from_numpy(bi_np).to(device=self.device, dtype=torch.float32)
                if bi_np is not None
                else None
            )
            lw_t = (
                (-torch.from_numpy(bpw_np).to(device=self.device, dtype=torch.float32))
                * (12.0 / 255.0)
                if bpw_np is not None
                else None
            )

            self.opt_steps += 1
            lr_scale = (
                float(self.opt_steps) / float(self.warmup_steps)
                if self.opt_steps <= self.warmup_steps
                else 1.0
            )
            for pg in self.opt_adam.param_groups:
                pg["lr"] = self.base_lr_adam * lr_scale
            if self.opt_muon is not None:
                for pg in self.opt_muon.param_groups:
                    pg["lr"] = self.base_lr_muon * lr_scale

            self.opt_adam.zero_grad(set_to_none=True)
            if self.opt_muon is not None:
                self.opt_muon.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp
            ):
                loss = self._batch_loss(bx, by, bm, bi, lw_t)
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt_adam.step()
            if self.opt_muon is not None:
                self.opt_muon.step()

        for idx in range(n_cur):
            self._reservoir_add(
                x_cur[idx],
                y_cur[idx],
                m_cur[idx],
                pw_q_c=None if pw_q_cur is None else pw_q_cur[idx],
                info_c=None if info_cur is None else info_cur[idx],
            )


# =============================================================================
# 4. Mode continu Éq. 4 (Woodbury-Fisher + SO(d) non involutive + P4 + Lorenz)
# =============================================================================


def _norm_vec(v: NDArray[np.float64]) -> NDArray[np.float64]:
    return v / (float(np.linalg.norm(v)) + 1e-12)


class NonInvolutiveSOd:
    """Rotation orthogonale de plein rang `Omega(u) = W D(u) in SO(d)` en `O(d)`."""

    def __init__(self, d: int) -> None:
        if d % 2 != 0:
            raise ValueError("d doit être pair.")
        self.d = d
        self.sqrt_d = math.sqrt(float(d))
        self.phi_shift = math.pi / ((1.0 + math.sqrt(5.0)) * 0.5)
        self.c_w = math.cos(0.7)
        self.s_w = math.sin(0.7)

    def apply(self, u: NDArray[np.float64], z: NDArray[np.float64]) -> NDArray[np.float64]:
        """Applique `W D(u) z` en conservant exactement la norme L2."""
        phi = self.sqrt_d * u[0::2] + self.phi_shift
        cp = np.cos(phi)
        sp = np.sin(phi)
        z0 = z[0::2]
        z1 = z[1::2]
        y = np.empty_like(z)
        y[0::2] = cp * z0 - sp * z1
        y[1::2] = sp * z0 + cp * z1
        # Couplage inter-paires W orthogonal sur paires décalées (2i+1, (2i+2)%d)
        out = y.copy()
        idx_a = np.arange(1, self.d, 2)
        idx_b = (idx_a + 1) % self.d
        ya = y[idx_a]
        yb = y[idx_b]
        out[idx_a] = self.c_w * ya - self.s_w * yb
        out[idx_b] = self.s_w * ya + self.c_w * yb
        return out


class ContinuousWoodburyOperators:
    """Opérateurs continus gaussiens Woodbury–Fisher découplés (Éq. 4 exacte, 1-shot + P4 + B7)."""

    def __init__(
        self,
        d_y: int = 8,
        k_max: int = 8,
        lambda0: float = 1.0,
        residual_init: bool = False,
        ctx_eps: float = 0.25,
        beta_init: float = 0.5,
        nu_init: float = 4.0,
        beta_vmf: float = 14.0,
    ) -> None:
        self.d_y = d_y
        self.p_dim = d_y + 1
        self.k_max = k_max
        self.lambda0 = lambda0
        self.residual_init = residual_init
        self.ctx_eps = ctx_eps
        self.beta_init = beta_init
        self.nu_init = nu_init
        self.beta_vmf = beta_vmf
        self.ops_m: list[NDArray[np.float64]] = []
        self.ops_p: list[NDArray[np.float64]] = []
        self.ops_nu: list[float] = []
        self.ops_beta: list[float] = []
        self.ctxs: list[NDArray[np.float64]] = []
        self.ctx_op_cnt: list[NDArray[np.float64]] = []

    def _spawn_op(self) -> int:
        idx = len(self.ops_m)
        m0 = np.zeros((self.d_y, self.p_dim), dtype=np.float64)
        if self.residual_init:
            m0[:, : self.d_y] = np.eye(self.d_y, dtype=np.float64)
        self.ops_m.append(m0)
        self.ops_p.append(
            (1.0 / (self.lambda0 * float(self.p_dim))) * np.eye(self.p_dim, dtype=np.float64)
        )
        self.ops_nu.append(self.nu_init)
        self.ops_beta.append(self.beta_init)
        for j in range(len(self.ctx_op_cnt)):
            self.ctx_op_cnt[j] = np.append(self.ctx_op_cnt[j], 0.0)
        return idx

    def _match_or_add_ctx(self, ctx_vec: NDArray[np.float64]) -> int:
        if self.ctxs:
            sims = [float(np.dot(c, ctx_vec)) for c in self.ctxs]
            best = int(np.argmax(sims))
            if 1.0 - sims[best] < self.ctx_eps:
                return best
        self.ctxs.append(ctx_vec.copy())
        self.ctx_op_cnt.append(np.zeros(len(self.ops_m), dtype=np.float64))
        return len(self.ctxs) - 1

    def _student_t_logpdf(
        self, y: NDArray[np.float64], mean: NDArray[np.float64], scale2: float, nu: float
    ) -> float:
        diff = y - mean
        sq = float(np.dot(diff, diff))
        d = float(self.d_y)
        sc = max(scale2, 1e-12)
        c = (
            math.lgamma(0.5 * (nu + d))
            - math.lgamma(0.5 * nu)
            - 0.5 * d * math.log(nu * math.pi * sc)
        )
        return c - 0.5 * (nu + d) * math.log1p(sq / max(nu * sc, 1e-12))

    def route(self, ctx_vec: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
        """Pondère les opérateurs et la nouveauté avant observation de la cible."""
        k_cur = len(self.ops_m)
        alpha_py = 0.5
        d_py = 0.2

        # Routage Pitman–Yor vMF sur les prototypes existants (strictement causal)
        if k_cur == 0:
            w_ops = np.empty(0, dtype=np.float64)
            w_new = 1.0
        else:
            pi_bar = np.full(k_cur, 1.0 / float(k_cur + 1), dtype=np.float64)
            pi_new = 1.0 / float(k_cur + 1)
            if self.ctxs:
                sims = np.array([float(np.dot(c, ctx_vec)) for c in self.ctxs], dtype=np.float64)
                top_k = min(8, len(self.ctxs))
                top_idx = np.argpartition(sims, -top_k)[-top_k:]
                logits_a = self.beta_vmf * (sims[top_idx] - float(np.max(sims[top_idx])))
                a_c = np.exp(logits_a)
                a_c /= float(np.sum(a_c))
                w_ops = np.zeros(k_cur, dtype=np.float64)
                w_new = 0.0
                for j_pos, idx in enumerate(top_idx):
                    cnts = self.ctx_op_cnt[int(idx)]
                    n_tot = float(np.sum(cnts))
                    k_nz = int(np.sum(cnts > 1e-6))
                    denom_c = n_tot + alpha_py
                    w_j = (
                        np.maximum(cnts - d_py, 0.0) + (alpha_py + d_py * k_nz) * pi_bar
                    ) / denom_c
                    wn_j = ((alpha_py + d_py * k_nz) * pi_new) / denom_c
                    w_ops += float(a_c[j_pos]) * w_j
                    w_new += float(a_c[j_pos]) * wn_j
                s_tot = float(np.sum(w_ops)) + w_new
                w_ops /= s_tot
                w_new /= s_tot
            else:
                w_ops = pi_bar
                w_new = pi_new
        return w_ops, w_new

    def step(
        self,
        y: NDArray[np.float64],
        y_next: NDArray[np.float64],
        ctx_vec: NDArray[np.float64],
        update: bool = True,
    ) -> tuple[float, float]:
        """Prédit `y_next` (retourne `(mse, loss_bits)`), puis met à jour Éq. 4 (Woodbury–Fisher)."""
        psi = np.concatenate([y, [1.0]])
        k_cur = len(self.ops_m)
        w_ops, w_new = self.route(ctx_vec)

        prior_mean = y if self.residual_init else np.zeros(self.d_y, dtype=np.float64)
        prior_sig2 = 2.0 * self.beta_init / max(self.nu_init, 1e-6)
        prior_scale2 = prior_sig2 + float(np.dot(psi, psi)) / (self.lambda0 * float(self.p_dim))
        lp_new = self._student_t_logpdf(y_next, prior_mean, prior_scale2, self.nu_init)

        logps = np.empty(k_cur + 1, dtype=np.float64)
        mus: list[NDArray[np.float64]] = []
        s_ks: list[float] = []
        sig2_ks: list[float] = []
        for k in range(k_cur):
            s_k = float(psi @ (self.ops_p[k] @ psi))
            sig2_k = 2.0 * self.ops_beta[k] / max(self.ops_nu[k], 1e-6)
            mu_k = self.ops_m[k] @ psi
            mus.append(mu_k)
            s_ks.append(s_k)
            sig2_ks.append(sig2_k)
            logps[k] = math.log(max(float(w_ops[k]), 1e-15)) + self._student_t_logpdf(
                y_next, mu_k, sig2_k + s_k, self.ops_nu[k]
            )
        logps[k_cur] = math.log(max(w_new, 1e-15)) + lp_new

        max_lp = float(np.max(logps))
        logp_mix = max_lp + math.log(float(np.sum(np.exp(logps - max_lp))))
        loss_bits = -logp_mix / math.log(2.0)

        mu_mix = w_new * prior_mean
        for k in range(k_cur):
            mu_mix = mu_mix + float(w_ops[k]) * mus[k]
        mse = float(np.mean((y_next - mu_mix) ** 2))
        if not update:
            return mse, loss_bits

        resp = np.exp(logps - logp_mix)
        r_ops = resp[:k_cur]
        r_new = float(resp[k_cur])
        c_id = self._match_or_add_ctx(ctx_vec)

        if r_new > 0.5 and k_cur < self.k_max:
            k_new = self._spawn_op()
            p_mat = self.ops_p[k_new]
            m_mat = self.ops_m[k_new]
            u_k = p_mat @ psi
            s_k = float(psi @ u_k)
            sig2_k = 2.0 * self.ops_beta[k_new] / max(self.ops_nu[k_new], 1e-6)
            err = y_next - (m_mat @ psi)
            denom = sig2_k + s_k
            self.ops_m[k_new] = m_mat + np.outer(err / denom, u_k)
            self.ops_p[k_new] = p_mat - np.outer(u_k, u_k) / denom
            c_ep = sig2_k / denom
            self.ops_nu[k_new] += float(self.d_y) * c_ep
            self.ops_beta[k_new] += 0.5 * float(np.dot(err, err)) * (c_ep * c_ep)
            self.ctx_op_cnt[c_id][k_new] += 1.0
        else:
            for k in range(k_cur):
                rk = float(r_ops[k])
                if rk < 1e-4:
                    continue
                s_k = s_ks[k]
                sig2_k = sig2_ks[k]
                u_k = self.ops_p[k] @ psi
                err = y_next - mus[k]
                denom = sig2_k + rk * s_k
                self.ops_m[k] = self.ops_m[k] + rk * np.outer(err / denom, u_k)
                self.ops_p[k] = self.ops_p[k] - (rk / denom) * np.outer(u_k, u_k)
                c_ep = sig2_k / (sig2_k + s_k)
                self.ops_nu[k] += rk * float(self.d_y) * c_ep
                self.ops_beta[k] += 0.5 * rk * float(np.dot(err, err)) * (c_ep * c_ep)
            r_sum = float(np.sum(r_ops))
            if r_sum > 1e-12:
                self.ctx_op_cnt[c_id] += r_ops / r_sum
        return mse, loss_bits


# =============================================================================
# 5. Suite de tests locaux N0 (zéro mock, contre-exemples + non-fuite causale)
# =============================================================================


def run_n0_suite(device: torch.device) -> dict[str, object]:
    """Exécute toutes les portes locales N0 de la spec gelée H-BCTO."""
    report: dict[str, object] = {}

    # --- N0-0 : Vérification causale stricte de CausalEntropyMSSHKDAPyramid ---
    print(
        "\n=== N0-0 : Vérification stricte de non-fuite causale (`CausalEntropyMSSHKDAPyramid`) ===",
        flush=True,
    )
    torch.manual_seed(0)
    pyr = CausalEntropyMSSHKDAPyramid(s_width=64, n_core_layers=2).to(device).eval()
    rng = np.random.default_rng(7)
    x_np = rng.integers(0, 256, size=(2, 64), dtype=np.int64)
    m_np = (rng.random((2, 64)) < 0.25).astype(np.bool_)
    t_cut = 37
    x_pert = x_np.copy()
    m_pert = m_np.copy()
    x_pert[:, t_cut:] = rng.integers(0, 256, size=(2, 64 - t_cut), dtype=np.int64)
    m_pert[:, t_cut:] = (rng.random((2, 64 - t_cut)) < 0.25).astype(np.bool_)
    with torch.no_grad():
        lg1 = pyr.forward_logits(
            torch.from_numpy(x_np).to(device), torch.from_numpy(m_np).to(device)
        )
        lg2 = pyr.forward_logits(
            torch.from_numpy(x_pert).to(device), torch.from_numpy(m_pert).to(device)
        )
        causal_diff = float((lg1[:, :t_cut] - lg2[:, :t_cut]).abs().max().item())
        # Parité streaming vs full-sequence sur B=1
        lg_full = pyr.forward_logits(
            torch.from_numpy(x_np[:1]).to(device), torch.from_numpy(m_np[:1]).to(device)
        )
        lg_a, st_a = pyr.forward_streaming(
            torch.from_numpy(x_np[:1, :32]).to(device),
            torch.from_numpy(m_np[:1, :32]).to(device),
            None,
        )
        lg_b, _ = pyr.forward_streaming(
            torch.from_numpy(x_np[:1, 32:]).to(device),
            torch.from_numpy(m_np[:1, 32:]).to(device),
            st_a,
        )
        stream_diff = float((lg_full - torch.cat([lg_a, lg_b], dim=1)).abs().max().item())

        # Vérif causale + parité streaming sur IT-MSGDN (Brique 2) + noyau C99 info_feats
        it_mdl = ITMSGDNModel(s_width=64, n_layers=3, use_info_time=True, zero_init_head=False).to(
            device
        )
        it_mdl.eval()
        # La projection est nulle à l'initialisation, ce qui masquerait une fuite de ses entrées.
        assert it_mdl.info_proj is not None
        nn.init.xavier_uniform_(it_mdl.info_proj.weight)
        info_np = rng.uniform(0.05, 1.0, size=(2, 64, 3)).astype(np.float32)
        info_pert = info_np.copy()
        info_pert[:, t_cut:, :] = rng.uniform(0.05, 1.0, size=(2, 64 - t_cut, 3)).astype(np.float32)

        def measure_parity(model: ITMSGDNModel) -> tuple[float, float]:
            """Mesure la fuite et l'écart de découpage avec les mêmes perturbations."""
            x = torch.from_numpy(x_np).to(device)
            info = torch.from_numpy(info_np).to(device)
            original = model.forward_logits(x, info_feats=info)
            changed = model.forward_logits(
                torch.from_numpy(x_pert).to(device),
                info_feats=torch.from_numpy(info_pert).to(device),
            )
            leak = (original[:, :t_cut] - changed[:, :t_cut]).abs().max()
            full = model.forward_logits(x[:1], info_feats=info[:1])
            left, state = model.forward_streaming(x[:1, :32], None, None, info[:1, :32])
            right, _ = model.forward_streaming(x[:1, 32:], None, state, info[:1, 32:])
            diff = (full - torch.cat([left, right], dim=1)).abs().max()
            return float(leak.item()), float(diff.item())

        it_causal_diff, it_stream_diff = measure_parity(it_mdl)
        clk_mdl = (
            ITMSGDNModel(
                s_width=64,
                n_layers=3,
                use_info_time=True,
                use_info_proj=False,
                zero_init_head=False,
            )
            .to(device)
            .eval()
        )
        clk_causal_diff, clk_stream_diff = measure_parity(clk_mdl)
        # À t_cut, le premier octet perturbé est précisément la cible à prédire.
        raw_c1 = rng.integers(0, 256, size=65, dtype=np.uint8)
        raw_c2 = raw_c1.copy()
        raw_c2[t_cut + 1 :] = rng.integers(0, 256, size=65 - (t_cut + 1), dtype=np.uint8)
        with (
            HBCTOCoreC(max_depth=8, max_nodes=8192) as c_a,
            HBCTOCoreC(max_depth=8, max_nodes=8192) as c_b,
        ):
            so_a = c_a.step_block(raw_c1)
            so_b = c_b.step_block(raw_c2)
            c99_info_leak = float(
                np.max(np.abs(so_a.info_feats[: t_cut + 1] - so_b.info_feats[: t_cut + 1]))
            )
            # Armer la mémoire puis tester la lecture seule sur un document distinct.
            repeated = np.resize(raw_c1[:16], 257)
            active = c_a.step_block(repeated)
            logits = it_mdl.forward_logits(
                torch.from_numpy(repeated[:-1]).long().to(device)[None],
                info_feats=torch.from_numpy(active.info_feats).to(device)[None],
            )
            c_a.fuse_block(repeated[1:], active, F.log_softmax(logits[0], dim=-1).cpu().numpy())
            before = c_a.state_snapshot()
            document = np.resize(raw_c2[-16:], 257)
            ro_out = c_a.eval_readonly_block(document[:-1])
            ro_immutable = before == c_a.state_snapshot()
            ro_logits = it_mdl.forward_logits(
                torch.from_numpy(document[:-1]).long().to(device)[None],
                info_feats=torch.from_numpy(ro_out.info_feats).to(device)[None],
            )
            frozen = c_a.fuse_readonly_block(
                document[1:],
                ro_out.pw,
                ro_out.pep,
                F.log_softmax(ro_logits[0], dim=-1).cpu().numpy(),
                ro_out.ep_act,
            )
            ro_immutable = ro_immutable and before == c_a.state_snapshot()
            ro_kraft_err = frozen.max_kraft_err
            ro_pep_err = float(np.max(np.abs(ro_out.pep.sum(axis=1, dtype=np.float64) - 1)))
            ro_active = int(ro_out.ep_act.sum())

    rope_block_parity, rope_min_ctx, rope_max_ctx = _check_rope_streaming(device)
    # Contre-exemple de la revue. Le softmax annule le signal neuronal constant,
    # mais l'apprentissage de la température PTW produit à lui seul un gain réel.
    periodic = (np.arange(4097) % 128).astype(np.uint8)
    uniform = np.full((4096, BYTE_VOCAB), -math.log(BYTE_VOCAB), dtype=np.float32)
    with HBCTOCoreC(max_nodes=8192) as core:
        online = core.fuse_block(periodic[1:], core.step_block(periodic), uniform)
        ro = core.eval_readonly_block(periodic[:-1])
        readonly = core.fuse_readonly_block(periodic[1:], ro.pw, ro.pep, uniform, ro.ep_act)
    calibration_gain = float(online.loss_ptw.mean() - online.loss_ptw_cal.mean())
    uniform_gains = {
        "online_ptw_cal": float(online.loss_ptw_cal.mean() - online.loss_ptw_deep.mean()),
        "online_ptw_beff": float(online.loss_beff.mean() - online.loss_hbcto.mean()),
        "readonly_ptw_cal": float(readonly.loss_ptw_cal.mean() - readonly.loss_ptw_deep.mean()),
        "readonly_ptw_beff": float(readonly.loss_beff.mean() - readonly.loss_fused.mean()),
    }
    n0_0_pass = (
        causal_diff < 1e-5
        and stream_diff < 1e-4
        and it_causal_diff < 1e-5
        and it_stream_diff < 1e-4
        and clk_causal_diff < 1e-5
        and clk_stream_diff < 1e-4
        and 0 < ro_active < len(ro_out.ep_act)
        and ro_kraft_err < 1e-13
        and ro_pep_err < 1e-6
        and c99_info_leak == 0.0
        and ro_immutable
        and rope_block_parity < 1e-5
        and (rope_min_ctx, rope_max_ctx) == (449, 512)
        and calibration_gain > 0
        and all(abs(gain) < 1e-9 for gain in uniform_gains.values())
    )
    report["n0_0_causal"] = {
        "max_causal_leak": causal_diff,
        "max_stream_parity_diff": stream_diff,
        "it_msgdn_causal_leak": it_causal_diff,
        "it_msgdn_stream_parity_diff": it_stream_diff,
        "r0_clock_causal_leak": clk_causal_diff,
        "r0_clock_stream_parity_diff": clk_stream_diff,
        "ro_kraft_err": ro_kraft_err,
        "ro_pep_err": ro_pep_err,
        "ro_active": ro_active,
        "c99_info_feats_leak": c99_info_leak,
        "rope_block_parity": rope_block_parity,
        "rope_context_range": [rope_min_ctx, rope_max_ctx],
        "ptw_calibration_gain": calibration_gain,
        "uniform_neural_gain": uniform_gains,
        "readonly_zero_mutation": ro_immutable,
        "pass": n0_0_pass,
    }
    print(
        f"  pyr(leak={causal_diff:.3e}, stream={stream_diff:.3e}) | "
        f"it_msgdn(leak={it_causal_diff:.3e}, stream={it_stream_diff:.3e}) | "
        f"r0_clock(leak={clk_causal_diff:.3e}, stream={clk_stream_diff:.3e}) | "
        f"ro_kraft_err={ro_kraft_err:.3e} ro_active={ro_active} | "
        f"rope_block_parity={rope_block_parity:.3e} ctx={rope_min_ctx}…{rope_max_ctx} | "
        f"uniform_max_gain={max(map(abs, uniform_gains.values())):.4f} | "
        f"c99_info_leak={c99_info_leak:.1e} ro_immut={ro_immutable} PASS={n0_0_pass}",
        flush=True,
    )

    # --- N0-4 : Bruit (20 Uniforme + 20 Zipf(1.15) + 20 Zipf(2.0), 1024 B) via noyau C99 ---
    print("\n=== N0-4 : Bruit (60 graines × 1024 B, noyau C99) ===", flush=True)
    ranks = np.arange(1, 257, dtype=np.float64)
    p_z115 = 1.0 / (ranks**1.15)
    p_z115 /= p_z115.sum()
    p_z200 = 1.0 / (ranks**2.0)
    p_z200 /= p_z200.sum()
    unif_bpcs: list[float] = []
    z115_bpcs: list[float] = []
    z200_bpcs: list[float] = []
    unif_arm = z115_arm = z200_arm = 0
    max_kraft = 0.0
    for sd in range(20):
        r = np.random.default_rng(1000 + sd)
        for seq, bag, tag in (
            (r.integers(0, 256, size=1025, dtype=np.uint8), unif_bpcs, "u"),
            (r.choice(256, size=1025, p=p_z115).astype(np.uint8), z115_bpcs, "z1"),
            (r.choice(256, size=1025, p=p_z200).astype(np.uint8), z200_bpcs, "z2"),
        ):
            with HBCTOCoreC(max_depth=12, max_nodes=32_768) as core:
                so = core.step_block(seq)
                tg = seq[1:]
                pt = so.pw[np.arange(len(tg)), tg].astype(np.float64)
                bag.append(float(-np.mean(np.log2(np.maximum(pt, 1e-300)))))
                st = core.stats()
                max_kraft = max(max_kraft, st.max_kraft_err)
                if st.armed_steps > 0:
                    if tag == "u":
                        unif_arm += 1
                    elif tag == "z1":
                        z115_arm += 1
                    else:
                        z200_arm += 1
    n0_4_pass = (
        unif_arm == 0
        and z115_arm == 0
        and z200_arm == 0
        and float(np.max(unif_bpcs)) <= 8.02
        and max_kraft <= 1e-13
    )
    report["n0_4_noise"] = {
        "unif_bpc_mean": round(float(np.mean(unif_bpcs)), 4),
        "unif_bpc_max": round(float(np.max(unif_bpcs)), 4),
        "unif_armed": unif_arm,
        "z115_bpc_mean": round(float(np.mean(z115_bpcs)), 4),
        "z115_armed": z115_arm,
        "z200_bpc_mean": round(float(np.mean(z200_bpcs)), 4),
        "z200_armed": z200_arm,
        "max_kraft_err": max_kraft,
        "pass": n0_4_pass,
    }
    print(f"  {report['n0_4_noise']}", flush=True)

    # --- N0-5a : Rotation SO(d) non involutive ---
    print("\n=== N0-5a : Rotation SO(d) non involutive ===", flush=True)
    d = 32
    rng_rot = np.random.default_rng(2026)
    q_mat, _ = np.linalg.qr(rng_rot.standard_normal((256, d)))
    e_mat = q_mat.T / (np.linalg.norm(q_mat.T, axis=0, keepdims=True) + 1e-12)
    rot = NonInvolutiveSOd(d)
    lam = 0.85

    def enc_seq(bs: bytes) -> NDArray[np.float64]:
        z = np.zeros(d, dtype=np.float64)
        for b in bs:
            u = _norm_vec(e_mat[:, b])
            z = lam * rot.apply(u, z) + math.sqrt(1.0 - lam * lam) * u
        return _norm_vec(z)

    z_rnd = _norm_vec(rng_rot.standard_normal(d))
    norm_err = abs(float(np.linalg.norm(rot.apply(_norm_vec(e_mat[:, 65]), z_rnd))) - 1.0)
    cos_ab_ba = float(np.dot(enc_seq(b"ab"), enc_seq(b"ba")))
    cos_xaa_x = float(np.dot(enc_seq(b"xaa"), enc_seq(b"x")))
    n0_5a_pass = norm_err < 1e-12 and cos_ab_ba < 0.50 and cos_xaa_x < 0.80
    report["n0_5a_sod"] = {
        "norm_err": norm_err,
        "cos_ab_ba": round(cos_ab_ba, 4),
        "cos_xaa_x": round(cos_xaa_x, 4),
        "pass": n0_5a_pass,
    }
    print(f"  {report['n0_5a_sod']}", flush=True)

    # --- N0-5b : 18 mots distracteurs ou 64 chiffres pour no_space ---
    print("\n=== N0-5b : buried_fact (4 régimes × 40 essais, BEFF v2 C99) ===", flush=True)
    keys_w = [b"alpha", b"bravo", b"charlie", b"delta", b"echo", b"foxtrot", b"golf", b"hotel"]
    vals_w = [b"rouge", b"bleue", b"verte", b"jaune", b"noire", b"grise", b"doree", b"mauve"]
    distr = [
        b"le",
        b"vent",
        b"souffle",
        b"sur",
        b"la",
        b"plaine",
        b"et",
        b"les",
        b"arbres",
        b"bougent",
    ]
    bf_res: dict[str, dict[str, object]] = {}
    n0_5b_pass = True
    for regime in ("verbatim", "reformulated", "multi_3facts", "no_space"):
        r_bf = np.random.default_rng(777)
        with HBCTOCoreC(max_depth=12, max_nodes=262_144) as core:
            # Flux continu réel sans coupure entre essais (pré-chauffage + 40 essais)
            stream_parts: list[bytes] = [
                b"le vent souffle sur la plaine et les arbres bougent. " * 25
            ]
            cursor = len(stream_parts[0])
            targets_meta: list[tuple[int, bytes]] = []
            n_trials = 40
            for _ in range(n_trials):
                idx_k = int(r_bf.integers(0, len(keys_w)))
                idx_v = int(r_bf.integers(0, len(vals_w)))
                kw, vw = keys_w[idx_k], vals_w[idx_v]
                pad_words = [distr[int(r_bf.integers(0, len(distr)))] for _ in range(18)]
                pad_txt = b" ".join(pad_words)
                if regime == "verbatim":
                    ep = (
                        b" "
                        + kw
                        + b" vaut "
                        + vw
                        + b". "
                        + pad_txt
                        + b". "
                        + kw
                        + b" vaut "
                        + vw
                        + b"."
                    )
                elif regime == "reformulated":
                    ep = (
                        b" "
                        + kw
                        + b" donne "
                        + vw
                        + b". "
                        + pad_txt
                        + b". "
                        + kw
                        + b" vaut "
                        + vw
                        + b"."
                    )
                elif regime == "multi_3facts":
                    perm = r_bf.permutation(len(keys_w))[:3]
                    vperm = r_bf.permutation(len(vals_w))[:3]
                    facts = b" ".join(
                        keys_w[int(perm[i])] + b" vaut " + vals_w[int(vperm[i])] + b"."
                        for i in range(3)
                    )
                    pick = int(r_bf.integers(0, 3))
                    kw, vw = keys_w[int(perm[pick])], vals_w[int(vperm[pick])]
                    ep = b" " + facts + b" " + pad_txt + b". " + kw + b" vaut " + vw + b"."
                else:
                    pad_ns = bytes(r_bf.integers(ord("0"), ord("9") + 1, size=64, dtype=np.uint8))
                    ep = kw + b"=" + vw + pad_ns + kw + b"=" + vw + b";"
                q_start = cursor + len(ep) - len(vw) - 1
                targets_meta.append((q_start, vw))
                stream_parts.append(ep)
                cursor += len(ep)

            arr = np.frombuffer(b"".join(stream_parts), dtype=np.uint8)
            so = core.step_block(arr)
            first_ok = 0
            word_exact_ok = 0
            byte_ok = 0
            byte_tot = 0
            good_ex: dict[str, object] | None = None
            bad_ex: dict[str, object] | None = None
            for q_start, vw in targets_meta:
                # Chaque prédiction utilise le préfixe réel. Une seule erreur invalide le mot.
                rows = so.pep[q_start - 1 : q_start - 1 + len(vw)]
                pred_bytes = rows.argmax(axis=1).astype(np.uint8).tobytes()
                first_ok += int(pred_bytes[0] == vw[0])
                is_exact = pred_bytes == vw
                word_exact_ok += int(is_exact)
                byte_ok += sum(p == e for p, e in zip(pred_bytes, vw, strict=True))
                byte_tot += len(vw)
                if (good_ex if is_exact else bad_ex) is None:
                    prompt = arr[:q_start].tobytes().decode("ascii")
                    sample: dict[str, object] = {
                        "prompt": prompt,
                        "prompt_tail": prompt[-36:],
                        "expected": vw.decode("ascii"),
                        "predicted": pred_bytes.decode("ascii", errors="backslashreplace"),
                    }
                    if is_exact:
                        good_ex = sample
                    else:
                        bad_ex = sample
        first_acc = first_ok / n_trials
        word_exact_acc = word_exact_ok / n_trials
        n0_5b_pass &= (
            word_exact_acc >= 0.80 and first_acc >= 0.60
            if regime == "reformulated"
            else word_exact_acc >= 0.90
        )
        bf_res[regime] = {
            "first_acc": round(first_acc, 3),
            "word_exact_acc": round(word_exact_acc, 3),
            "byte_tf_acc": round(byte_ok / byte_tot, 3),
            "good_sample": good_ex,
            "bad_sample": bad_ex,
        }
    report["n0_5b_buried_fact"] = {
        "beff_key_score": "3 * sc_k",
        "regimes": bf_res,
        "pass": n0_5b_pass,
    }
    summary_bf = {
        k: {m: v[m] for m in ("first_acc", "word_exact_acc", "byte_tf_acc")}
        for k, v in bf_res.items()
    }
    print(f"  {summary_bf} PASS={n0_5b_pass}", flush=True)

    # --- N0-2 : SO(8) non commutatif + P4 composition 2-pas 0-shot + B7 BWT ---
    print("\n=== N0-2 : SO(8) + P4 composition 2-pas 0-shot + B7 (Éq. 4 continu) ===", flush=True)
    r_so = np.random.default_rng(123)
    ops: list[NDArray[np.float64]] = []
    while True:
        ops = []
        for _ in range(3):
            q, _ = np.linalg.qr(r_so.standard_normal((8, 8)))
            if np.linalg.det(q) < 0:
                q[:, 0] *= -1.0
            ops.append(q)
        if float(np.linalg.norm(ops[0] @ ops[1] - ops[1] @ ops[0], ord="fro")) > 2.0:
            break
    ctxs = [_norm_vec(r_so.standard_normal(8)) for _ in range(6)]
    sig_ctx, sig_y = 0.04, 0.10
    cont = ContinuousWoodburyOperators(
        d_y=8, k_max=8, lambda0=1.0, residual_init=False, ctx_eps=0.25
    )
    frozen_bwt: list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]] = []
    for c in range(3):
        for _ in range(80):
            cv = _norm_vec(ctxs[c] + sig_ctx * r_so.standard_normal(8))
            y = _norm_vec(r_so.standard_normal(8))
            yn = ops[c] @ y + sig_y * r_so.standard_normal(8)
            cont.step(y, yn, cv, update=True)
        if c in (1, 2):
            for _ in range(20):
                cv = _norm_vec(ctxs[c] + sig_ctx * r_so.standard_normal(8))
                y = _norm_vec(r_so.standard_normal(8))
                yn = ops[c] @ y + sig_y * r_so.standard_normal(8)
                frozen_bwt.append((cv, y, yn))
    ops_after_train = len(cont.ops_m)
    # Transfert 1-shot sur contextes inédits 3,4,5 (associés aux ops 0,1,2)
    tr_step2p: list[float] = []
    tr_one_shot: list[float] = []
    transfer_contexts: list[NDArray[np.float64]] = []
    for c_new, op_idx in ((3, 0), (4, 1), (5, 2)):
        for t_i in range(6):
            cv = _norm_vec(ctxs[c_new] + sig_ctx * r_so.standard_normal(8))
            y = _norm_vec(r_so.standard_normal(8))
            yn = ops[op_idx] @ y + sig_y * r_so.standard_normal(8)
            _, lb = cont.step(y, yn, cv, update=True)
            if t_i == 0:
                transfer_contexts.append(cv)
            else:
                tr_step2p.append(lb)
                if t_i == 1:
                    tr_one_shot.append(lb)
    # BWT gelé avant/après rupture B7 sur contexte 0 (op 0 -> op 2)
    pre_b7 = float(np.mean([cont.step(y, yn, cv, update=False)[1] for cv, y, yn in frozen_bwt]))
    for _ in range(30):
        cv = _norm_vec(ctxs[0] + sig_ctx * r_so.standard_normal(8))
        y = _norm_vec(r_so.standard_normal(8))
        yn = ops[2] @ y + sig_y * r_so.standard_normal(8)
        cont.step(y, yn, cv, update=True)
    post_b7 = float(np.mean([cont.step(y, yn, cv, update=False)[1] for cv, y, yn in frozen_bwt]))
    bwt_so8 = pre_b7 - post_b7

    # Les deux premiers contextes de transfert restent stables après B7.
    # Leur première observation détermine le routage, jamais les matrices vraies.
    ka, kb = (int(np.argmax(cont.route(cv)[0])) for cv in transfer_contexts[:2])
    ma, pa = cont.ops_m[ka], cont.ops_p[ka]
    mb, pb = cont.ops_m[kb], cont.ops_p[kb]
    sa2 = 2.0 * cont.ops_beta[ka] / cont.ops_nu[ka]
    sb2 = 2.0 * cont.ops_beta[kb] / cont.ops_nu[kb]
    errs_p4: list[float] = []
    cal_z2: list[float] = []
    for _ in range(200):
        y0 = _norm_vec(r_so.standard_normal(8))
        y1 = ops[0] @ y0 + sig_y * r_so.standard_normal(8)
        y2 = ops[1] @ y1 + sig_y * r_so.standard_normal(8)
        psi0 = np.concatenate([y0, [1.0]])
        mu1 = ma @ psi0
        psi1 = np.concatenate([mu1, [1.0]])
        mu2 = mb @ psi1
        v1 = sa2 + float(psi0 @ (pa @ psi0))
        v2 = sb2 + float(psi1 @ (pb @ psi1)) + (float(np.sum(mb[:, :8] ** 2)) / 8.0) * v1
        sq = float(np.mean((y2 - mu2) ** 2))
        errs_p4.append(sq)
        cal_z2.append(sq / max(v2, 1e-9))
    p4_mse = float(np.mean(errs_p4))
    p4_cal = float(np.mean(cal_z2))
    tr_bits = float(np.mean(tr_step2p))
    n0_2_pass = (
        ops_after_train == 3
        and bwt_so8 >= -1e-3
        and tr_bits < -7.5
        and p4_mse < 0.04
        and 0.4 <= p4_cal <= 2.5
    )
    report["n0_2_so8_p4"] = {
        "ops_discovered": ops_after_train,
        "transfer_one_shot_bits": round(float(np.mean(tr_one_shot)), 3),
        "transfer_step2p_bits": round(tr_bits, 3),
        "p4_routing": "observed_context",
        "bwt_bits": round(bwt_so8, 4),
        "p4_0shot_2step_mse": round(p4_mse, 5),
        "noise_floor_mse": round(2.0 * sig_y * sig_y, 5),
        "p4_var_cal_ratio": round(p4_cal, 3),
        "pass": n0_2_pass,
    }
    print(f"  {report['n0_2_so8_p4']}", flush=True)

    # --- N0-3 : Lorenz-63 chaotique bruité (3 graines, RK4 dt=0.02, noise=0.03) ---
    print("\n=== N0-3 : Lorenz-63 chaotique (3 graines, Woodbury continu Éq. 4) ===", flush=True)
    lor_mses: list[float] = []
    lor_persist: list[float] = []
    lor_rls: list[float] = []
    dt = 0.02
    for sd in (11, 22, 33):
        r_l = np.random.default_rng(sd)
        st_l = np.array([1.0, 1.0, 1.0], dtype=np.float64) + 0.5 * r_l.standard_normal(3)

        def f_lor(s: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.array(
                [
                    10.0 * (s[1] - s[0]),
                    s[0] * (28.0 - s[2]) - s[1],
                    s[0] * s[1] - (8.0 / 3.0) * s[2],
                ],
                dtype=np.float64,
            )

        for _ in range(500):
            k1 = f_lor(st_l)
            k2 = f_lor(st_l + 0.5 * dt * k1)
            k3 = f_lor(st_l + 0.5 * dt * k2)
            k4 = f_lor(st_l + dt * k3)
            st_l = st_l + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj = np.zeros((801, 3), dtype=np.float64)
        for t in range(801):
            traj[t] = st_l
            k1 = f_lor(st_l)
            k2 = f_lor(st_l + 0.5 * dt * k1)
            k3 = f_lor(st_l + 0.5 * dt * k2)
            k4 = f_lor(st_l + dt * k3)
            st_l = st_l + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        # Le préfixe s'arrête à la dernière entrée connue avant la première cible mesurée.
        prefix = traj[:401]
        mean_l = np.mean(prefix, axis=0)
        std_l = np.std(prefix, axis=0) + 1e-8
        traj_n = (traj - mean_l) / std_l + 0.03 * r_l.standard_normal(traj.shape)

        # Baseline RLS linéaire global
        w_rls = np.eye(3, 4, dtype=np.float64)
        p_rls = np.eye(4, dtype=np.float64)
        rls_sq: list[float] = []
        mdl_l = ContinuousWoodburyOperators(
            d_y=3,
            k_max=6,
            lambda0=1.0,
            residual_init=True,
            ctx_eps=0.06,
            beta_init=0.5,
            nu_init=4.0,
            beta_vmf=14.0,
        )
        ms_l: list[float] = []
        ps_l: list[float] = []
        for t in range(800):
            psi_l = np.concatenate([traj_n[t], [1.0]])
            pred_rls = w_rls @ psi_l
            if t >= 400:
                rls_sq.append(float(np.mean((traj_n[t + 1] - pred_rls) ** 2)))
            u_r = p_rls @ psi_l
            d_r = 1.0 + float(psi_l @ u_r)
            w_rls += np.outer(traj_n[t + 1] - pred_rls, u_r) / d_r
            p_rls -= np.outer(u_r, u_r) / d_r

            cv = _norm_vec(np.concatenate([traj_n[t], [0.5]]))
            mse_t, _ = mdl_l.step(traj_n[t], traj_n[t + 1], cv, update=True)
            if t >= 400:
                ms_l.append(mse_t)
                ps_l.append(float(np.mean((traj_n[t + 1] - traj_n[t]) ** 2)))
        lor_mses.append(float(np.mean(ms_l)))
        lor_persist.append(float(np.mean(ps_l)))
        lor_rls.append(float(np.mean(rls_sq)))
    lor_mse_mean = float(np.mean(lor_mses))
    lor_rls_mean = float(np.mean(lor_rls))
    lor_pers_mean = float(np.mean(lor_persist))
    n0_3_pass = lor_mse_mean <= 0.0090 and lor_mse_mean < 0.50 * lor_rls_mean
    report["n0_3_lorenz"] = {
        "woodbury_mse_mean": round(lor_mse_mean, 5),
        "rls_mse_mean": round(lor_rls_mean, 5),
        "persist_mse_mean": round(lor_pers_mean, 5),
        "ratio_vs_rls": round(lor_mse_mean / max(lor_rls_mean, 1e-12), 4),
        "pass": n0_3_pass,
    }
    print(f"  {report['n0_3_lorenz']}", flush=True)

    all_ok = n0_0_pass and n0_4_pass and n0_5a_pass and n0_5b_pass and n0_2_pass and n0_3_pass
    report["all_n0_pass"] = all_ok
    print(f"\n>>> VERDICT N0 GLOBAL : {'PASS' if all_ok else 'FAIL'}", flush=True)
    return report


# =============================================================================
# 6. Évaluation comparative aveugle E0 (1 Mo, 3 Mo, 10 Mo ; FR & EN ; BWT + Samples)
# =============================================================================


def _make_sample(
    raw: NDArray[np.uint8], pos: int, pred: int, p_true: float, loss_bits: float
) -> dict[str, object]:
    """Conserve les 256 derniers octets du préfixe et la position dans le document."""
    prompt = raw[max(0, pos - 255) : pos + 1].tobytes().decode("utf-8", errors="backslashreplace")
    exp_b = int(raw[pos + 1])
    exp_s = chr(exp_b) if 32 <= exp_b < 127 else hex(exp_b)
    prd_s = chr(pred) if 32 <= pred < 127 else hex(pred)
    return {
        "pos": pos,
        "prompt": prompt,
        "context": prompt[-41:],
        "expected": exp_s,
        "predicted": prd_s,
        "p_true": round(p_true, 6),
        "loss_bits": round(loss_bits, 5),
    }


@torch.no_grad()
def _eval_neural_frozen(
    model: CausalByteModel,
    raw_bytes: NDArray[np.uint8],
    seg_mask_all: NDArray[np.uint8] | None,
    device: torch.device,
    blk_size: int = 2048,
    use_amp_bf16: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.uint8], NDArray[np.float64]]:
    """Évalue un modèle neuronal gelé en streaming causal exact (`logp [N, 256]` ou pertes)."""
    n = int(raw_bytes.shape[0]) - 1
    losses = np.empty(n, dtype=np.float64)
    preds = np.empty(n, dtype=np.uint8)
    p_trues = np.empty(n, dtype=np.float64)
    use_amp = use_amp_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    inv_ln2 = 1.0 / math.log(2.0)

    model.eval()
    st: object = None
    for off in range(0, n, blk_size):
        blen = min(blk_size, n - off)
        bx = (
            torch.from_numpy(raw_bytes[off : off + blen])
            .to(device=device, dtype=torch.long)
            .unsqueeze(0)
        )
        bm = (
            torch.from_numpy(seg_mask_all[off : off + blen])
            .to(device=device, dtype=torch.bool)
            .unsqueeze(0)
            if seg_mask_all is not None
            else None
        )
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            lg, st = model.forward_streaming(bx, bm, st)
        lp = F.log_softmax(lg[0].float(), dim=-1)
        tg = torch.from_numpy(raw_bytes[off + 1 : off + blen + 1]).to(
            device=device, dtype=torch.long
        )
        lp_t = lp[torch.arange(blen, device=device), tg]
        losses[off : off + blen] = (-lp_t * inv_ln2).cpu().numpy()
        preds[off : off + blen] = lp.argmax(dim=-1).to(torch.uint8).cpu().numpy()
        p_trues[off : off + blen] = lp_t.exp().cpu().numpy()
    return losses, preds, p_trues


@dataclass(frozen=True)
class FrozenEvalResult:
    """Pertes moyennes en bits par octet et exemples de la distribution fusionnée."""

    ptw: float
    ptw_cal: float
    ptw_beff: float
    deep_solo: float
    ptw_deep: float
    hbcto: float
    ep_act_rate: float
    good_sample: dict[str, object] | None
    bad_sample: dict[str, object] | None


@torch.no_grad()
def _stream_log_probs(
    model: CausalByteModel,
    raw: NDArray[np.uint8],
    seg_mask: NDArray[np.uint8],
    info_feats: NDArray[np.float32],
    state: object,
    device: torch.device,
    use_amp: bool,
) -> tuple[NDArray[np.float32], object]:
    """Applique la même prédiction neuronale en ligne et sur document gelé."""
    model.eval()
    bx = torch.from_numpy(raw).to(device=device, dtype=torch.long).unsqueeze(0)
    bm = torch.from_numpy(seg_mask).to(device=device, dtype=torch.bool).unsqueeze(0)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        if isinstance(model, ITMSGDNModel) and model.uses_info_feats:
            bi = torch.from_numpy(info_feats).to(device=device, dtype=torch.float32).unsqueeze(0)
            logits, state = model.forward_streaming(bx, bm, state, info_feats=bi)
        else:
            logits, state = model.forward_streaming(bx, bm, state)
    return F.log_softmax(logits[0].float(), dim=-1).cpu().numpy(), state


@torch.no_grad()
def _eval_hbcto_frozen(
    core: HBCTOCoreC,
    model: CausalByteModel,
    raw_bytes: NDArray[np.uint8],
    device: torch.device,
    blk_size: int = 2048,
    use_amp_bf16: bool = True,
) -> FrozenEvalResult:
    """Mesure un document entier avec un seul historique BEFF local et les poids gelés."""
    n = len(raw_bytes) - 1
    if n < 1:
        raise ValueError("Il faut au moins une transition pour l'évaluation gelée.")
    use_amp = use_amp_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    ro = core.eval_readonly_block(raw_bytes[:-1])
    tot_ptw = tot_ptw_cal = tot_beff = tot_deep = tot_ptw_deep = tot_fused = 0.0
    best_good_p = -1.0
    worst_bad_p = 2.0
    good_s: dict[str, object] | None = None
    bad_s: dict[str, object] | None = None

    st: object = None
    for off in range(0, n, blk_size):
        blen = min(blk_size, n - off)
        block = slice(off, off + blen)
        lp_np, st = _stream_log_probs(
            model, raw_bytes[block], ro.seg_mask[block], ro.info_feats[block], st, device, use_amp
        )
        tg = raw_bytes[off + 1 : off + blen + 1]
        fr = core.fuse_readonly_block(tg, ro.pw[block], ro.pep[block], lp_np, ro.ep_act[block])
        tot_ptw += float(fr.loss_ptw.sum())
        tot_ptw_cal += float(fr.loss_ptw_cal.sum())
        tot_beff += float(fr.loss_beff.sum())
        tot_deep += float(fr.loss_deep.sum())
        tot_ptw_deep += float(fr.loss_ptw_deep.sum())
        tot_fused += float(fr.loss_fused.sum())

        # Capture 1 vrai BON + 1 vrai MAUVAIS sur octets ASCII lisibles
        for j in range(blen):
            pos = off + j
            if pos < 64:
                continue
            b_exp = int(tg[j])
            if not (97 <= b_exp <= 122):
                continue
            pr = int(fr.pred_fused[j])
            pt = float(fr.p_true_fused[j])
            lb = float(fr.loss_fused[j])
            if pr == b_exp and pt > best_good_p:
                best_good_p = pt
                good_s = _make_sample(raw_bytes, pos, pr, pt, lb)
            elif pr != b_exp and pt < worst_bad_p:
                worst_bad_p = pt
                bad_s = _make_sample(raw_bytes, pos, pr, pt, lb)

    return FrozenEvalResult(
        ptw=tot_ptw / n,
        ptw_cal=tot_ptw_cal / n,
        ptw_beff=tot_beff / n,
        deep_solo=tot_deep / n,
        ptw_deep=tot_ptw_deep / n,
        hbcto=tot_fused / n,
        ep_act_rate=float(ro.ep_act.mean()),
        good_sample=good_s,
        bad_sample=bad_s,
    )


def _warmup_cuda_kernels(
    model: CausalByteModel, device: torch.device, blk_size: int, chunk_len: int, use_amp: bool
) -> float:
    """Compile les chemins de prédiction et de consolidation hors chronométrage."""
    if device.type != "cuda":
        return 0.0
    started = time.perf_counter()
    gpu = torch.cuda.current_device() if device.index is None else device.index
    with torch.random.fork_rng(devices=[gpu]):
        probe = deepcopy(model)
        probe.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            stream = torch.randint(BYTE_VOCAB, (1, blk_size), device=device)
            if isinstance(probe, ITMSGDNModel) and probe.uses_info_feats:
                probe.forward_streaming(
                    stream, None, None, torch.rand(1, blk_size, 3, device=device)
                )
            else:
                probe.forward_streaming(stream, None, None)
        probe.train()
        current_batch = max(1, blk_size // chunk_len)
        for batch in (current_batch, 2 * current_batch):
            probe.zero_grad(set_to_none=True)
            x = torch.randint(BYTE_VOCAB, (batch, chunk_len), device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                if isinstance(probe, ITMSGDNModel) and probe.uses_info_feats:
                    logits = probe.forward_logits(
                        x, info_feats=torch.rand(batch, chunk_len, 3, device=device)
                    )
                else:
                    logits = probe.forward_logits(x)
                loss = F.cross_entropy(logits.reshape(-1, BYTE_VOCAB), x.reshape(-1))
            torch.autograd.backward(loss)
        del loss, logits, stream, x, probe
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter() - started


def _stream_blocks(
    checkpoints: Sequence[int], early_len: int, blk_size: int
) -> Iterator[tuple[int, int, int]]:
    """Arrête toute lecture anticipée au prochain gel, même si le bloc est incomplet."""
    start = 0
    for boundary in sorted({early_len, *checkpoints}):
        for off in range(start, boundary, blk_size):
            yield off, min(off + blk_size, boundary), boundary
        start = boundary


def _measure_bwt(post: FrozenEvalResult, late: FrozenEvalResult, prefix: str) -> dict[str, float]:
    """Compare deux évaluations gelées de la même tranche, en bits par octet."""
    return {
        f"{prefix}_deep": round(post.deep_solo, 4),
        "late_deep": round(late.deep_solo, 4),
        "bwt_deep": round(post.deep_solo - late.deep_solo, 4),
        f"{prefix}_hbcto": round(post.hbcto, 4),
        "late_hbcto": round(late.hbcto, 4),
        "bwt_hbcto": round(post.hbcto - late.hbcto, 4),
        f"{prefix}_ptw": round(post.ptw, 4),
        "late_ptw": round(late.ptw, 4),
    }


def run_hbcto_stream_experiment(
    train_bytes: NDArray[np.uint8],
    heldout_bytes: NDArray[np.uint8],
    checkpoints: Sequence[int],
    s_width: int,
    n_core_layers: int,
    seed: int,
    device: torch.device,
    blk_size: int = 4096,
    chunk_len: int = 512,
    k_cons: int = 4,
    max_nodes: int = 12_000_000,
    variant: str = "r2",
    dom: str = "",
    repeat_from: int = 0,
) -> dict[str, object]:
    """Compare les prédicteurs sur le même flux causal, avec le même noyau et le même rejeu."""
    n_max = max(checkpoints)
    if len(train_bytes) < n_max + 1 or min(checkpoints) < 4:
        raise ValueError("Le flux doit couvrir les checkpoints et leurs quatre quarts.")
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_total_layers = n_core_layers + 2
    residual_mode = variant in ("r1", "r2")
    it_variants = {
        "r0": ("H-BCTO_R0", False, False),
        "r0_clock": ("H-BCTO_R0_clock", True, False),
        "r0_proj": ("H-BCTO_R0_proj", False, True),
        "r0_it": ("H-BCTO_R0_IT", True, True),
        "r1": ("H-BCTO_R1", False, False),
        "r2": ("H-BCTO", True, True),
    }
    net: CausalByteModel
    if variant in it_variants:
        label, use_info_time, use_info_proj = it_variants[variant]
        net = ITMSGDNModel(
            s_width,
            n_total_layers,
            use_info_time=use_info_time,
            use_info_proj=use_info_proj,
            zero_init_head=residual_mode,
        )
    elif variant == "pyr":
        label = "H-BCTO_pyr"
        net = CausalEntropyMSSHKDAPyramid(s_width=s_width, n_core_layers=n_core_layers)
    elif variant == "rope_hbcto":
        label = "RoPE_HBCTO"
        net = RoPETransformerModel(s_width=s_width, n_layers=n_total_layers, ctx_len=chunk_len)
    elif variant == "rch_hbcto":
        label = "RCH_HBCTO"
        net = RCHFixedPyramidModel(s_width=s_width, n_core_layers=n_core_layers, patch=4)
    else:
        raise ValueError(f"Variante H-BCTO inconnue : {variant}")
    store_info = isinstance(net, ITMSGDNModel) and net.uses_info_feats

    n_params = count_params(net)
    trainer = HippocampalTrainer(
        net,
        device=device,
        seed=seed,
        chunk_len=chunk_len,
        k_cons=k_cons,
        residual_mode=residual_mode,
        store_info_feats=store_info,
    )
    use_amp = trainer.use_amp
    warmup_s = _warmup_cuda_kernels(net, device, blk_size, chunk_len, use_amp)
    t0 = time.perf_counter()
    first_ckpt = min(checkpoints)
    early_len = min(32_768, first_ckpt)
    early_raw = train_bytes[: early_len + 1]
    mid_raw = train_bytes[first_ckpt - early_len : first_ckpt + 1]
    post_early: FrozenEvalResult | None = None
    post_mid: FrozenEvalResult | None = None
    losses = {
        key: np.empty(n_max, dtype=np.float64)
        for key in ("ptw", "ptw_cal", "ptw_beff", "deep_solo", "ptw_deep", "hbcto")
    }

    def summarize_bpc(means: dict[str, float]) -> dict[str, float]:
        """Isole la contribution neuronale à calibration égale, avant tout arrondi."""
        return {
            **{key: round(value, 4) for key, value in means.items()},
            "neural_gain_over_ptw_cal": round(means["ptw_cal"] - means["ptw_deep"], 4),
            "neural_gain_over_ptw_beff": round(means["ptw_beff"] - means["hbcto"], 4),
        }

    def summarize_online(start: int, end: int) -> dict[str, float]:
        """Calcule les moyennes sur les seules transitions de l'intervalle."""
        return summarize_bpc(
            {key: float(values[start:end].mean()) for key, values in losses.items()}
        )

    n0_1_verdict: dict[str, object] | None = None

    ckpt_reports: dict[str, dict[str, object]] = {}
    stream_state: object = None
    with (
        HBCTOCoreC(max_depth=12, max_nodes=max_nodes, use_fast=True, gamma_mix=5e-4) as core,
        ThreadPoolExecutor(max_workers=1) as c_pool,
    ):
        next_step_fut: Future[StepBlockOutput] | None = None
        for off, done, boundary in _stream_blocks(checkpoints, early_len, blk_size):
            sub = train_bytes[off : done + 1]
            if next_step_fut is not None:
                step_out = next_step_fut.result()
                next_step_fut = None
            else:
                step_out = core.step_block(sub)

            # Prédiction et fusion strictement avant consolidation du bloc.
            lp_np, stream_state = _stream_log_probs(
                net, sub[:-1], step_out.seg_mask, step_out.info_feats, stream_state, device, use_amp
            )
            tg = sub[1:]
            fr = core.fuse_block(tg, step_out, lp_np)
            losses["ptw"][off:done] = fr.loss_ptw
            losses["ptw_cal"][off:done] = fr.loss_ptw_cal
            losses["ptw_beff"][off:done] = fr.loss_beff
            losses["deep_solo"][off:done] = fr.loss_deep
            losses["ptw_deep"][off:done] = fr.loss_ptw_deep
            losses["hbcto"][off:done] = fr.loss_hbcto

            if done < boundary:
                next_sub = train_bytes[done : min(done + blk_size, boundary) + 1]
                next_step_fut = c_pool.submit(core.step_block, next_sub)

            # Consolidation hippocampique causale APRÈS observation du bloc (Éq. 4 : si armé)
            if bool(step_out.armed.any()):
                trainer.consolidate_window(
                    sub[:-1],
                    tg,
                    step_out.seg_mask,
                    pw_win=step_out.pw if residual_mode else None,
                    info_win=step_out.info_feats if store_info else None,
                )

            if done == early_len:
                post_early = _eval_hbcto_frozen(core, net, early_raw, device, blk_size, use_amp)
            if done not in checkpoints:
                continue

            n_ck = done
            ho = _eval_hbcto_frozen(core, net, heldout_bytes, device, blk_size, use_amp)
            assert post_early is not None
            late_early = (
                post_early
                if done == early_len
                else _eval_hbcto_frozen(core, net, early_raw, device, blk_size, use_amp)
            )
            # Si le premier checkpoint tient dans 32 Kio, les deux fenêtres coïncident.
            late_mid = (
                late_early
                if first_ckpt == early_len
                else _eval_hbcto_frozen(core, net, mid_raw, device, blk_size, use_amp)
            )
            if post_mid is None:
                post_mid = late_mid
            bwt_early = _measure_bwt(post_early, late_early, "post_learn")
            bwt_mid = _measure_bwt(post_mid, late_mid, "post_ckpt0")
            tail = summarize_online(n_ck - min(n_ck // 2, 1_000_000), n_ck)
            st_c = core.stats()
            if dom == "wt103" and repeat_from == 0 and s_width == 128 and n_ck == 500_000:
                # Figer aussi les coefficients et le BWT au bon checkpoint. Les tranches
                # ultérieures du même run ne doivent pas pouvoir modifier ce verdict.
                window = slice(250_000, 500_000)
                raw = {key: float(values[window].mean()) for key, values in losses.items()}
                gain_hb = raw["ptw"] - raw["hbcto"]
                gain_deep = raw["ptw_cal"] - raw["ptw_deep"]
                bwt_hb = post_early.hbcto - late_early.hbcto
                bwt_deep = post_early.deep_solo - late_early.deep_solo
                n0_1_verdict = {
                    "variant": variant,
                    "gain_hbcto_vs_ptw": gain_hb,
                    "gain_deep_vs_ptw_cal": gain_deep,
                    "gain_hbcto_vs_ptw_beff": raw["ptw_beff"] - raw["hbcto"],
                    "beta_2": st_c.beta_full[2],
                    "bwt_hbcto": bwt_hb,
                    "bwt_deep": bwt_deep,
                    "pass": (
                        st_c.ptw_saturated_step == -1
                        and gain_hb >= 0.15
                        and gain_deep >= 0.10
                        and st_c.beta_full[2] >= 0.30
                        and bwt_hb >= -0.02
                        and bwt_deep >= -0.02
                    ),
                }
            beta_full = [round(x, 4) for x in st_c.beta_full]
            elapsed = time.perf_counter() - t0
            ckpt_reports[str(n_ck)] = {
                "bytes": n_ck,
                "elapsed_s": round(elapsed, 2),
                "online_tail_bpc": tail,
                "online_cum_bpc": summarize_online(0, n_ck),
                "online_halves": {
                    "first_half": summarize_online(0, n_ck // 2),
                    "second_half": summarize_online(n_ck // 2, n_ck),
                },
                "online_quarters": {
                    f"q{i + 1}": summarize_online(i * n_ck // 4, (i + 1) * n_ck // 4)
                    for i in range(4)
                },
                "heldout_frozen_bpc": {
                    **summarize_bpc(
                        {
                            "ptw": ho.ptw,
                            "ptw_cal": ho.ptw_cal,
                            "ptw_beff": ho.ptw_beff,
                            "deep_solo": ho.deep_solo,
                            "ptw_deep": ho.ptw_deep,
                            "hbcto": ho.hbcto,
                        }
                    ),
                    "ep_act_rate": round(ho.ep_act_rate, 6),
                },
                "bwt_early32k": bwt_early,
                "bwt_ckpt0_32k": bwt_mid,
                "stats": {
                    "opt_steps": trainer.opt_steps,
                    "max_nodes": max_nodes,
                    "ptw_saturated_step": st_c.ptw_saturated_step,
                    "n_nodes": st_c.n_nodes,
                    "n_entries": st_c.n_entries,
                    "n_segs": st_c.n_segs,
                    "avg_seg_len": round(n_ck / max(st_c.n_segs, 1), 3),
                    "max_kraft_err": st_c.max_kraft_err,
                    "max_mix_kraft_err": st_c.max_mix_kraft_err,
                    "beta_full": beta_full,
                    "beta_nd": [round(x, 4) for x in st_c.beta_nd],
                },
                "good_sample": ho.good_sample,
                "bad_sample": ho.bad_sample,
            }
            print(
                f"  [{label:10s} s={seed} @{n_ck / 1_000_000:.2f}Mo {elapsed:.1f}s] "
                f"tail(PTW={tail['ptw']}, Deep={tail['deep_solo']}, "
                f"PTW+D={tail['ptw_deep']}, HB={tail['hbcto']}) | "
                f"heldout(PTW={ho.ptw:.4f}, PTW+B={ho.ptw_beff:.4f}, "
                f"Deep={ho.deep_solo:.4f}, HB={ho.hbcto:.4f}) | "
                f"BWT_e={bwt_early['bwt_hbcto']} BWT_m={bwt_mid['bwt_hbcto']} | beta={beta_full}",
                flush=True,
            )

    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)
        if device.type == "cuda"
        else 0.0
    )
    result: dict[str, object] = {
        "model": label,
        "variant": variant,
        "params": n_params,
        "seed": seed,
        "peak_vram_mb": peak_vram_mb,
        "warmup_s": round(warmup_s, 3),
        "checkpoints": ckpt_reports,
    }
    if n0_1_verdict is not None:
        result["n0_1_verdict"] = n0_1_verdict
    return result


def run_neural_baseline_experiment(
    name: str,
    model: CausalByteModel,
    train_bytes: NDArray[np.uint8],
    heldout_bytes: NDArray[np.uint8],
    checkpoints: Sequence[int],
    seed: int,
    device: torch.device,
    blk_size: int = 4096,
    chunk_len: int = 512,
    k_cons: int = 4,
) -> dict[str, object]:
    """Exécute une baseline neuronale iso-données/iso-optimiseur sur `max(checkpoints)` octets."""
    n_max = max(checkpoints)
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_params = count_params(model)
    trainer = HippocampalTrainer(
        model, device=device, seed=seed, chunk_len=chunk_len, k_cons=k_cons
    )
    use_amp = trainer.use_amp
    inv_ln2 = 1.0 / math.log(2.0)

    warmup_s = _warmup_cuda_kernels(model, device, blk_size, chunk_len, use_amp)
    t0 = time.perf_counter()
    early_len = min(32_768, min(checkpoints))
    early_raw = train_bytes[: early_len + 1].copy()
    post_early_captured = False
    post_early_bpc = 0.0
    mid_raw: NDArray[np.uint8] | None = None
    post_mid_bpc = 0.0

    loss_all = np.empty(n_max, dtype=np.float32)

    def mean_bpc(start: int, end: int) -> float:
        """Agrège les pertes du témoin en double précision, comme pour les hybrides."""
        return round(float(loss_all[start:end].mean(dtype=np.float64)), 4)

    ckpt_set = sorted(set(checkpoints))
    ckpt_ptr = 0
    ckpt_reports: dict[str, dict[str, object]] = {}
    stream_state: object = None

    for off, done, _ in _stream_blocks(checkpoints, early_len, blk_size):
        blen = done - off
        sub = train_bytes[off : off + blen + 1]
        model.eval()
        with torch.no_grad():
            bx = torch.from_numpy(sub[:blen]).to(device=device, dtype=torch.long).unsqueeze(0)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                lg, stream_state = model.forward_streaming(bx, None, stream_state)
            lp = F.log_softmax(lg[0].float(), dim=-1)
            tg_t = torch.from_numpy(sub[1 : blen + 1]).to(device=device, dtype=torch.long)
            l_blk = (-lp[torch.arange(blen, device=device), tg_t] * inv_ln2).cpu().numpy()
        loss_all[off : off + blen] = l_blk.astype(np.float32)

        trainer.consolidate_window(sub[:blen], sub[1 : blen + 1], None)

        if (not post_early_captured) and (done >= early_len):
            el_post, _, _ = _eval_neural_frozen(
                model,
                early_raw,
                None,
                device=device,
                blk_size=blk_size,
                use_amp_bf16=use_amp,
            )
            post_early_bpc = float(el_post.mean())
            post_early_captured = True

        while ckpt_ptr < len(ckpt_set) and done >= ckpt_set[ckpt_ptr]:
            n_ck = ckpt_set[ckpt_ptr]
            tail_start = max(0, n_ck - min(n_ck // 2, 1_000_000))
            ho_l, ho_p, ho_pt = _eval_neural_frozen(
                model,
                heldout_bytes,
                None,
                device=device,
                blk_size=blk_size,
                use_amp_bf16=use_amp,
            )
            bwt_l, _, _ = _eval_neural_frozen(
                model,
                early_raw,
                None,
                device=device,
                blk_size=blk_size,
                use_amp_bf16=use_amp,
            )
            if mid_raw is None:
                mid_start = max(0, n_ck - min(32_768, n_ck))
                mid_raw = train_bytes[mid_start : n_ck + 1].copy()
                ml_post, _, _ = _eval_neural_frozen(
                    model,
                    mid_raw,
                    None,
                    device=device,
                    blk_size=blk_size,
                    use_amp_bf16=use_amp,
                )
                post_mid_bpc = float(ml_post.mean())
                bwt_mid_info = {
                    "post_ckpt0": round(post_mid_bpc, 4),
                    "late": round(post_mid_bpc, 4),
                    "bwt": 0.0,
                }
            else:
                ml_late, _, _ = _eval_neural_frozen(
                    model,
                    mid_raw,
                    None,
                    device=device,
                    blk_size=blk_size,
                    use_amp_bf16=use_amp,
                )
                late_m = float(ml_late.mean())
                bwt_mid_info = {
                    "post_ckpt0": round(post_mid_bpc, 4),
                    "late": round(late_m, 4),
                    "bwt": round(post_mid_bpc - late_m, 4),
                }

            good_s: dict[str, object] | None = None
            bad_s: dict[str, object] | None = None
            bg = -1.0
            wb = 2.0
            for pos in range(64, len(ho_l)):
                b_exp = int(heldout_bytes[pos + 1])
                if not (97 <= b_exp <= 122):
                    continue
                pr = int(ho_p[pos])
                pt = float(ho_pt[pos])
                lb = float(ho_l[pos])
                if pr == b_exp and pt > bg:
                    bg = pt
                    good_s = _make_sample(heldout_bytes, pos, pr, pt, lb)
                elif pr != b_exp and pt < wb:
                    wb = pt
                    bad_s = _make_sample(heldout_bytes, pos, pr, pt, lb)
            elapsed = time.perf_counter() - t0
            late_e = float(bwt_l.mean())
            rec: dict[str, object] = {
                "bytes": n_ck,
                "elapsed_s": round(elapsed, 2),
                "stats": {"opt_steps": trainer.opt_steps},
                "online_tail_bpc": mean_bpc(tail_start, n_ck),
                "online_cum_bpc": mean_bpc(0, n_ck),
                "online_halves": {
                    "first_half": mean_bpc(0, n_ck // 2),
                    "second_half": mean_bpc(n_ck // 2, n_ck),
                },
                "online_quarters": {
                    f"q{i + 1}": mean_bpc(i * n_ck // 4, (i + 1) * n_ck // 4) for i in range(4)
                },
                "heldout_frozen_bpc": round(float(ho_l.mean()), 4),
                "bwt_early32k": {
                    "post_learn": round(post_early_bpc, 4),
                    "late": round(late_e, 4),
                    "bwt": round(post_early_bpc - late_e, 4),
                },
                "bwt_ckpt0_32k": bwt_mid_info,
                "good_sample": good_s,
                "bad_sample": bad_s,
            }
            ckpt_reports[str(n_ck)] = rec
            print(
                f"  [{name:14s} s={seed} @{n_ck / 1_000_000:.2f}Mo {elapsed:.1f}s] "
                f"tail={rec['online_tail_bpc']} | heldout={rec['heldout_frozen_bpc']} | "
                f"BWT_e={post_early_bpc - late_e:.4f} BWT_m={bwt_mid_info['bwt']}",
                flush=True,
            )
            ckpt_ptr += 1

    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)
        if device.type == "cuda"
        else 0.0
    )
    return {
        "model": name,
        "params": n_params,
        "seed": seed,
        "peak_vram_mb": peak_vram_mb,
        "warmup_s": round(warmup_s, 3),
        "checkpoints": ckpt_reports,
    }


def _read_bytes_slice(path: Path, n_bytes: int, offset: int = 0) -> NDArray[np.uint8]:
    """Lit exactement la tranche demandée et refuse tout corpus trop court."""
    if not path.exists():
        raise FileNotFoundError(f"Corpus introuvable : {path}")
    with path.open("rb") as f:
        f.seek(offset)
        raw = f.read(n_bytes)
    if len(raw) < n_bytes:
        raise ValueError(f"{path} trop court ({len(raw)} < {n_bytes} octets)")
    return np.frombuffer(raw, dtype=np.uint8).copy()


def _read_training_stream(
    path: Path, n_max: int, offset: int, repeat_from: int, swap: bool
) -> NDArray[np.uint8]:
    """Construit le flux et sa dernière cible, en permutant la période avant répétition."""
    if not 0 <= repeat_from <= n_max:
        raise ValueError("--repeat-from doit être compris entre 0 et la taille maximale.")
    raw = _read_bytes_slice(path, repeat_from or n_max + 1, offset=offset)
    if swap:
        period = repeat_from or n_max
        half = period // 2
        # Hors répétition, conserver amorce et successeur pour permuter à la fois
        # les entrées et les cibles. En répétition, la période est cyclique.
        start = 0 if repeat_from else 1
        raw[start:period] = np.concatenate((raw[half:period], raw[start:half]))
    return np.resize(raw, n_max + 1) if repeat_from else raw


def run_e0_benchmark(
    bytes_list: Sequence[int],
    seeds: Sequence[int],
    s_width: int,
    n_core_layers: int,
    domains: Sequence[str],
    models_to_run: Sequence[str],
    heldout_bytes_len: int,
    out_path: Path,
    device: torch.device,
    blk_size: int = 4096,
    chunk_len: int = 512,
    k_cons: int = 4,
    repeat_from: int = 0,
    diagnostic: bool = False,
) -> dict[str, object]:
    """Lance le banc comparatif aveugle `E0` (`1–10 Mo`) ou sonde `N0-1` (`500 Ko` `wt103`)."""
    if (
        not bytes_list
        or min(bytes_list) < 4
        or min(heldout_bytes_len, blk_size, chunk_len, k_cons) < 1
    ):
        raise ValueError("Il faut quatre octets par checkpoint et des tailles positives.")
    if not seeds or not domains or not models_to_run:
        raise ValueError("Préciser au moins une graine, un domaine et un modèle.")
    n_max = max(bytes_list)
    if not 0 <= repeat_from <= n_max:
        raise ValueError("--repeat-from doit être compris entre 0 et la taille maximale.")
    if diagnostic:
        print("Campagne diagnostique uniquement, sans validation E0.", flush=True)
    else:
        n0: object = json.loads(N0_PATH.read_text(encoding="utf-8")) if N0_PATH.is_file() else None
        if not isinstance(n0, dict) or n0.get("all_n0_pass") is not True:
            raise ValueError("Validation E0 bloquée par N0. Utiliser --diagnostic pour une sonde.")
    hbcto_variants = {
        "hbcto": "r2",
        "hbcto_r2": "r2",
        "hbcto_r1": "r1",
        "hbcto_r0": "r0",
        "hbcto_r0_clock": "r0_clock",
        "hbcto_r0_proj": "r0_proj",
        "hbcto_r0_it": "r0_it",
        "hbcto_pyr": "pyr",
        "rope_hbcto": "rope_hbcto",
        "rch_hbcto": "rch_hbcto",
    }
    domain_paths: dict[str, tuple[Path, Path]] = {
        "fr": (FR_TRAIN_PATH, FR_TEST_PATH),
        "en": (EN_TRAIN_PATH, EN_TEST_PATH),
        "wt103": (WT103_VAL_PATH, EN_TEST_PATH),
        "wt103_swap": (WT103_VAL_PATH, EN_TEST_PATH),
    }
    runs_dict: dict[str, list[dict[str, object]]] = {}
    results: dict[str, object] = {
        "meta": {
            "diagnostic": diagnostic,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "s_width": s_width,
            "n_core_layers": n_core_layers,
            "bytes_list": list(bytes_list),
            "seeds": list(seeds),
            "blk_size": blk_size,
            "chunk_len": chunk_len,
            "k_cons": k_cons,
            "heldout_bytes": heldout_bytes_len,
            "repeat_from": repeat_from,
        },
        "runs": runs_dict,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for dom in domains:
        tr_p, ho_p = domain_paths[dom]
        ho_raw = _read_bytes_slice(ho_p, heldout_bytes_len + 1, offset=0)
        dom_runs: list[dict[str, object]] = []
        runs_dict[dom] = dom_runs
        for seed_idx, seed in enumerate(seeds):
            # Décalage non chevauchant par graine sur le corpus (valable pour toutes graines)
            seed_offset = seed_idx * ((repeat_from or n_max) + 4096)
            tr_raw = _read_training_stream(
                tr_p, n_max, seed_offset, repeat_from, swap=dom == "wt103_swap"
            )
            print(
                f"\n================ E0 [{dom.upper()}] seed={seed} offset={seed_offset} "
                f"N_max={n_max / 1_000_000:.2f}Mo S={s_width} ================",
                flush=True,
            )
            for m_name in models_to_run:
                if m_name in hbcto_variants:
                    rec = run_hbcto_stream_experiment(
                        tr_raw,
                        ho_raw,
                        checkpoints=bytes_list,
                        s_width=s_width,
                        n_core_layers=n_core_layers,
                        seed=seed,
                        device=device,
                        blk_size=blk_size,
                        chunk_len=chunk_len,
                        k_cons=k_cons,
                        variant=hbcto_variants[m_name],
                        dom=dom,
                        repeat_from=repeat_from,
                    )
                else:
                    # La graine doit précéder la création des poids, quel que soit l'ordre du duel.
                    torch.manual_seed(seed)
                    mdl: CausalByteModel
                    if m_name == "msgdn_flat":
                        name = "MS-GDN_flat"
                        mdl = MSGDNFlatModel(s_width=s_width, n_layers=n_core_layers + 2)
                    elif m_name == "rch_p4":
                        name = "RCH_P4_fixed"
                        mdl = RCHFixedPyramidModel(
                            s_width=s_width, n_core_layers=n_core_layers, patch=4
                        )
                    elif m_name == "rope":
                        name = "RoPE_Transf"
                        mdl = RoPETransformerModel(
                            s_width=s_width, n_layers=n_core_layers + 2, ctx_len=chunk_len
                        )
                    else:
                        raise ValueError(f"Modèle inconnu : {m_name}")
                    rec = run_neural_baseline_experiment(
                        name,
                        mdl,
                        tr_raw,
                        ho_raw,
                        checkpoints=bytes_list,
                        seed=seed,
                        device=device,
                        blk_size=blk_size,
                        chunk_len=chunk_len,
                        k_cons=k_cons,
                    )
                    del mdl
                rec["model_id"] = m_name
                dom_runs.append(rec)
                if "n0_1_verdict" in rec:
                    print(
                        f"  >>> N0-1 VERDICT [{dom} {rec['model']} s={seed}]: {rec['n0_1_verdict']}",
                        flush=True,
                    )
                # Un arrêt en cours d'écriture laisse le dernier rapport complet récupérable.
                pending = out_path.with_suffix(out_path.suffix + ".tmp")
                pending.write_text(
                    json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8",
                )
                pending.replace(out_path)
    return results


def parse_args() -> argparse.Namespace:
    """Analyse les arguments CLI."""
    p = argparse.ArgumentParser(description="C209 H-BCTO — Verrou 1 (N0 local + E0 comparatif GPU)")
    p.add_argument("--n0-only", action="store_true", help="Exécute uniquement la suite N0 locale.")
    p.add_argument("--e0-bench", action="store_true", help="Exécute le banc comparatif E0.")
    p.add_argument(
        "--diagnostic", action="store_true", help="Autorise une sonde E0 sans validation N0."
    )
    p.add_argument("--bytes-list", type=str, default="1000000,3000000,10000000")
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--domains", type=str, default="fr,en")
    p.add_argument("--models", type=str, default="hbcto,msgdn_flat,rch_p4,rope")
    p.add_argument("--s-width", type=int, default=256)
    p.add_argument("--n-core-layers", type=int, default=6)
    p.add_argument("--heldout-bytes", type=int, default=131072)
    p.add_argument("--blk-size", type=int, default=4096)
    p.add_argument("--chunk-len", type=int, default=512)
    p.add_argument("--k-cons", type=int, default=4)
    p.add_argument(
        "--repeat-from",
        type=int,
        default=0,
        help="Répète ce nombre d'octets d'entraînement par graine (0 désactive la répétition).",
    )
    p.add_argument("--out", type=str, default=str(RESULTS_DIR / "model_hbcto_e0.json"))
    return p.parse_args()


def main() -> None:
    """Point d'entrée principal C209."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"C209 H-BCTO | device={device} | torch={torch.__version__}", flush=True)

    if args.n0_only or not args.e0_bench:
        n0_rep = run_n0_suite(device)
        N0_PATH.parent.mkdir(parents=True, exist_ok=True)
        N0_PATH.write_text(
            json.dumps(n0_rep, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        if not n0_rep["all_n0_pass"]:
            sys.exit(1)

    if args.e0_bench:
        bytes_list = [int(x) for x in args.bytes_list.split(",") if x.strip()]
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
        domains = [x.strip() for x in args.domains.split(",") if x.strip()]
        models = [x.strip() for x in args.models.split(",") if x.strip()]
        run_e0_benchmark(
            bytes_list=bytes_list,
            seeds=seeds,
            s_width=args.s_width,
            n_core_layers=args.n_core_layers,
            domains=domains,
            models_to_run=models,
            heldout_bytes_len=args.heldout_bytes,
            out_path=Path(args.out),
            device=device,
            blk_size=args.blk_size,
            chunk_len=args.chunk_len,
            k_cons=args.k_cons,
            repeat_from=args.repeat_from,
            diagnostic=args.diagnostic,
        )


if __name__ == "__main__":
    main()
