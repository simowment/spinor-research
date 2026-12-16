r"""C187 — `UCLM-P1` (*Universal Cognitive Looped Core with Living Memory*, Palier 1).

Implémentation complète, strictement typée (`mypy --strict`, zéro `Any`) et sans constante
arbitraire (`AGENTS.md` #1, `docs/MODEL.md` `D1–D5`) de `outputs/uclm_p1_spec.md` (rév. 2) :

1. **`UCLMModel`** conforme à `UCLMProtocol[UCLMMemoryState]` :
   - **`raw_tokens=True` (`UCLMRawToken`, modèle canonique 100 % loyal `D3`/`D4`)** : lit
     strictement les mêmes entrées brutes que `RoPE` et `MS-GDN` (`facts.tokens`,
     `facts.valid_mask`, `query_tokens`, `candidate_codes`), zéro accès à `key_codes`,
     `val_codes`, `is_terminal` ou index métier câblé, unique vecteur valeur `v_i` par slot,
     cœur autonome bouclé `MS-GDN` (`C185`, $H=d=\sqrt{S}$) avec ré-injection `x_0`, noyau
     tensoriel exact $K_\otimes$, mémoire vivante vMF–GLRT (quadrature Gauss–Legendre 128 pts
     en `float64`), révision 1-shot `B7` (`step_memory == revise_memory`, zéro tag), chaîne
     absorbante 4-états (`Kraft = 1`, épuisement budgétaire vers `ABSTAIN`) et décision VNM.
   - **`raw_tokens=False` (`UCLMStructured`, sonde géométrique de référence)** : sous-espaces
     orthogonaux entrelacés sur `(key_codes, val_codes, tokens[..., 9])`, journalisant le score
     à l'étape 0, $\|\tanh(g)\|$ et l'ablation diagnostique `use_msgdn=False` (`no_msgdn`).
2. **Ablations factorielles 2×2 à iso-paramètres `S`** :
   - **`LoopedCoreNoMem`** (`loop_only`) : même cœur autonome bouclé `MS-GDN` sans mémoire
     externe `M_t` (faits compressés séquentiellement dans l'état récurrent $O(1)$).
   - **`NoLoopWithMem`** (`mem_only`) : même `UCLMModel` avec mémoire vivante `M_t` vMF–GLRT
     et $K_\otimes$, figé à `n_loops = 1` en entraînement et évaluation.
3. **`verify_c187_n0_invariants()`** : batterie complète `N0` (`< 10 s` CPU) prouvant la
   quadrature GL128, `Kraft = 1` + `m_conf >= 0` (y compris $p_0 \to 1 - 10^{-30}$), brisure
   `B4`, invariance padding + écrasement multi-slots `B7` (`BWT = 0`), flux BPTT sans `NaN`
   sur `log_weights == -inf`, stabilité sphérique jusqu'à `R = 16`, et fuite nulle (`0.0`)
   des champs structurés sur `UCLMRawToken`.
4. **Expérience complète Palier 1 (`run_c187_experiment`)** : entraînement réel strictement
   équitable (même flux `train`, même optimiseur, zéro mock) et évaluation aveugle sur les
   splits cachés `test_hidden` de `oracle/c187_uclm_bench.py`, exportée dans
   `experiments/research/results/c187_uclm.json`.

Exécution :
    uv run --project oracle python -u oracle/c187_uclm.py --n0-only
    uv run --project oracle python -u oracle/c187_uclm.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT / "oracle"))

from oracle.c185_msshkda import MSSHKDALayer, resolve_head_geometry
from oracle.c187_uclm_bench import (
    DEFAULT_CAPACITIES,
    DEFAULT_LOOP_BUDGETS,
    DEFAULT_VNM_UTILITY,
    VOCAB_SIZE,
    ArenaEvalReport,
    FactBatch,
    MSGDNUCLMBaseline,
    OracleUCLMBaseline,
    RandomMajorityUCLMBaseline,
    RecurrentLayerStates,
    RoPEUCLMBaseline,
    UCLMDecision,
    UCLMForwardOutput,
    UCLMProtocol,
    VNMUtilitySpec,
    count_trainable_params,
    evaluate_uclm_full_arena,
    generate_episode_batch,
    vnm_decide_from_belief,
)

# Unique constante numérique spécifiée (`outputs/uclm_p1_spec.md` §1)
_EPS = 1e-8
_LOG_MASK_FLOOR = -1e9
RESULTS_OUT_PATH = ROOT / "experiments" / "research" / "results" / "c187_uclm.json"


# =============================================================================
# 1. Primitives géométriques exactes : Quadrature vMF, noyau K_otimes, GLRT, B7
# =============================================================================


def build_gauss_legendre_quadrature(n_points: int = 128) -> tuple[Tensor, Tensor]:
    """Calcule les nœuds et poids de Gauss–Legendre sur `[-1, 1]` en `float64` (Golub–Welsch).

    Garantit une quadrature déterministe en PyTorch pur (zéro `scipy`) dont l'erreur absolue
    sur $\\log Z_{\\mathrm{vMF}}(S, \\kappa)$ reste `< 1e-10` pour $\\kappa \\le 256$ et `< 1e-6`
    jusqu'à $\\kappa = 1024$.
    """
    idx = torch.arange(1, n_points, dtype=torch.float64)
    beta = idx / torch.sqrt(4.0 * idx * idx - 1.0)
    jacobi = torch.diag(beta, diagonal=1) + torch.diag(beta, diagonal=-1)
    nodes, eigvecs = torch.linalg.eigh(jacobi)
    weights = 2.0 * (eigvecs[0] ** 2)
    return nodes, weights


def log_z_vmf(
    s_width: int,
    kappa: Tensor,
    gl_nodes: Tensor,
    gl_weights: Tensor,
) -> Tensor:
    """Évalue exactement $\\log Z_{\\mathrm{vMF}}(S, \\kappa)$ par quadrature GL en `float64`.

    Garantit la différentiabilité exacte (`autograd`) par rapport à `kappa > 0` sans débordement
    ni annulation numérique en `float32`.
    """
    k64 = kappa.to(dtype=torch.float64)
    nodes = gl_nodes.to(device=kappa.device, dtype=torch.float64)
    weights = gl_weights.to(device=kappa.device, dtype=torch.float64)
    half_nu = 0.5 * float(s_width - 3)
    log_w = torch.log(weights.clamp(min=1e-300))
    log_sin = half_nu * torch.log((1.0 - nodes * nodes).clamp(min=1e-30))
    base = log_w + log_sin
    log_norm = torch.logsumexp(base, dim=0)
    log_num = torch.logsumexp(base + k64 * nodes, dim=0)
    return (log_num - log_norm).to(dtype=kappa.dtype)


def _sinusoidal_pos(length: int, dim: int, base: float, device: torch.device) -> Tensor:
    """Construit un encodage positionnel sinusoïdal canonique `[L, dim]` de base `base`."""
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    half = dim // 2
    out = torch.zeros((length, dim), device=device, dtype=torch.float32)
    if half > 0:
        freqs = torch.exp(
            torch.arange(half, device=device, dtype=torch.float32)
            * (-math.log(max(base, 2.0)) / float(half))
        )
        angles = pos * freqs.unsqueeze(0)
        out[:, 0 : 2 * half : 2] = torch.sin(angles)
        out[:, 1 : 2 * half : 2] = torch.cos(angles)
    return out


def _encode_strided_orthogonal(codes: Tensor, emb: nn.Embedding) -> Tensor:
    """Projette un code de longueur arbitraire `L` sur `L` sous-espaces orthogonaux entrelacés.

    Pour chaque position $p \\in \\{0, \\dots, L-1\\}$, seule la tranche de coordonnées
    $j \\equiv p \\pmod L$ est conservée (orthogonalité exacte $P_p^\\top P_{p'} = 0$ pour
    $p \\neq p'$, zéro constante de longueur câblée, zéro biais d'asymétrie `roll`).
    """
    seq_len = int(codes.shape[-1])
    raw = emb(codes)  # [..., L, S]
    s_width = int(raw.shape[-1])
    if seq_len == 1:
        return F.normalize(raw.squeeze(-2), dim=-1, eps=_EPS)
    coord_mod = torch.arange(s_width, device=codes.device) % seq_len  # [S]
    pos_idx = torch.arange(seq_len, device=codes.device).unsqueeze(1)  # [L, 1]
    mask = (coord_mod.unsqueeze(0) == pos_idx).to(dtype=raw.dtype)  # [L, S]
    summed = (raw * mask).sum(dim=-2)  # [..., S]
    return F.normalize(summed, dim=-1, eps=_EPS)


def _kronecker_kernel(q1: Tensor, q2: Tensor, k1: Tensor, k2: Tensor) -> Tensor:
    """Évalue le noyau tensoriel bilinéaire exact $K_\\otimes((q_1, q_2), (k_1, k_2))$ en $O(N S)$.

    Entrées : `q1, q2 [B, S]` et `k1, k2 [B, N, S]` (ou `q1, q2 [B, M, S]` pour mise à jour).
    Garantit zéro variance Wishart et brisure exacte de `B4`.
    """
    if q1.ndim == 2:
        return torch.einsum("bs,bns->bn", q1, k1) * torch.einsum("bs,bns->bn", q2, k2)
    return torch.einsum("bms,bns->bmn", q1, k1) * torch.einsum("bms,bns->bmn", q2, k2)


@dataclass(frozen=True)
class UCLMMemoryState:
    """État immuable de la mémoire vivante vMF `M_t` (hors des poids `theta`).

    Formes (`N_t >= 0` slots ; `n_val = 1` pour `UCLMRawToken`, `3` pour `UCLMStructured`) :
      - `keys_1`, `keys_2` : `[B, N_t, S]` sur $\\mathbb{S}^{S-1}$ (noyau tensoriel $K_\\otimes$) ;
      - `vals` : `[B, N_t, n_val, S]` sur $\\mathbb{S}^{S-1}$ ;
      - `log_weights` : `[B, N_t]` dans `(-inf, 0]` (`-inf` pour slots paddés ou supprimés `B7`).
    """

    keys_1: Tensor
    keys_2: Tensor
    vals: Tensor
    log_weights: Tensor


def _update_living_memory(
    old_state: UCLMMemoryState,
    k1_new: Tensor,
    k2_new: Tensor,
    vals_new: Tensor,
    valid_mask: Tensor,
    s_width: int,
    kappa: Tensor,
    gl_nodes: Tensor,
    gl_weights: Tensor,
) -> UCLMMemoryState:
    """Applique la loi bayésienne unifiée d'écriture 1-shot & révision `B7` (Éq. 3).

    Garantit :
      - identité stricte `step_memory == revise_memory` (zéro tag `is_revision`) ;
      - suppression différentiable multi-slots en log-poids (zéro annulation `fp32` et zéro
        `0 * -inf = NaN` en rétropropagation par assainissement préalable des slots inactifs) ;
      - invariance exacte au padding `valid_mask` et `BWT ≈ 0` sur les slots non révisés.
    """
    lw_new = torch.where(
        valid_mask,
        torch.zeros(valid_mask.shape, dtype=k1_new.dtype, device=k1_new.device),
        torch.full(valid_mask.shape, float("-inf"), dtype=k1_new.dtype, device=k1_new.device),
    )

    if int(old_state.keys_1.shape[1]) > 0:
        lw_old = old_state.log_weights
        active_old = torch.isfinite(lw_old)
        lw_safe = torch.where(
            active_old, lw_old, torch.full_like(lw_old, _LOG_MASK_FLOOR)
        )  # Assaini avant tout calcul pour éviter `0 * -inf = NaN` en backward
        has_old = active_old.any(dim=-1, keepdim=True)  # [B, 1]
        log_a = torch.where(
            has_old,
            torch.logsumexp(lw_safe, dim=-1, keepdim=True),
            torch.zeros_like(has_old, dtype=k1_new.dtype),
        )  # [B, 1]

        lz = log_z_vmf(s_width, kappa, gl_nodes, gl_weights)
        sim = _kronecker_kernel(k1_new, k2_new, old_state.keys_1, old_state.keys_2)  # [B, M, N_old]
        log_bf = kappa * sim - lz
        slot_logit = log_bf + lw_safe.unsqueeze(1) - log_a.unsqueeze(1)  # [B, M, N_old]
        pair_active = valid_mask.unsqueeze(-1) & active_old.unsqueeze(1) & has_old.unsqueeze(1)
        decay = torch.where(pair_active, -F.softplus(slot_logit), torch.zeros_like(slot_logit))
        lw_upd = torch.where(active_old, lw_safe + decay.sum(dim=1), lw_old)
    else:
        lw_upd = old_state.log_weights

    return UCLMMemoryState(
        keys_1=torch.cat([old_state.keys_1, k1_new], dim=1),
        keys_2=torch.cat([old_state.keys_2, k2_new], dim=1),
        vals=torch.cat([old_state.vals, vals_new], dim=1),
        log_weights=torch.cat([lw_upd, lw_new], dim=1),
    )


def _query_living_memory(
    q1: Tensor,
    q2: Tensor,
    state: UCLMMemoryState,
    s_width: int,
    kappa: Tensor,
    kappa_conf: Tensor,
    gl_nodes: Tensor,
    gl_weights: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Interroge `M_t` par facteur de Bayes vMF + GLRT exact en log-espace (Éq. 2).

    Retourne `(bar_vals [B, n_val, S], m_hit [B], m_miss [B], m_conf [B])` garantissant :
      - `m_hit, m_miss, m_conf >= 0.0` et `m_hit + m_miss + m_conf == 1.0` en `fp32` ;
      - stabilité totale même si la mémoire est vide (`N_t == 0`) ou si `p_0 -> 1 - 1e-30`.
    """
    bsz = int(q1.shape[0])
    n_slots = int(state.keys_1.shape[1])
    n_val = int(state.vals.shape[2])
    dev = q1.device
    dtype = q1.dtype

    if n_slots == 0:
        zeros_v = torch.zeros((bsz, n_val, s_width), dtype=dtype, device=dev)
        zeros_b = torch.zeros((bsz,), dtype=dtype, device=dev)
        ones_b = torch.ones((bsz,), dtype=dtype, device=dev)
        return zeros_v, zeros_b, ones_b, zeros_b

    lw = state.log_weights
    active = torch.isfinite(lw)
    has_mem = active.any(dim=-1)  # [B]
    lw_safe = torch.where(active, lw, torch.full_like(lw, _LOG_MASK_FLOOR))
    log_a = torch.where(
        has_mem,
        torch.logsumexp(lw_safe, dim=-1),
        torch.zeros((bsz,), dtype=dtype, device=dev),
    )

    lz = log_z_vmf(s_width, kappa, gl_nodes, gl_weights)
    sim = _kronecker_kernel(q1, q2, state.keys_1, state.keys_2)  # [B, N]
    log_bf = kappa * sim - lz
    ell = torch.where(active, lw_safe + log_bf, torch.full_like(log_bf, _LOG_MASK_FLOOR))
    l_sum = torch.logsumexp(ell, dim=-1)  # [B]

    p_0 = torch.where(
        has_mem, torch.sigmoid(log_a - l_sum), torch.ones((bsz,), dtype=dtype, device=dev)
    )
    one_minus_p0 = torch.where(
        has_mem, torch.sigmoid(l_sum - log_a), torch.zeros((bsz,), dtype=dtype, device=dev)
    )
    p_tilde = torch.where(active, F.softmax(ell, dim=-1), torch.zeros_like(ell))
    bar_vals = torch.einsum("bn,bnvs->bvs", p_tilde, state.vals)  # [B, n_val, S]

    # GLRT vMF exact : d_v = sum_v (1 - clamp(||bar_v||_2, max=1.0)) >= 0
    norms = torch.linalg.norm(bar_vals, dim=-1).clamp(max=1.0)  # [B, n_val]
    d_v = (1.0 - norms).sum(dim=-1).clamp(min=0.0)  # [B]
    exp_neg = torch.exp((-kappa_conf * d_v).clamp(min=-80.0, max=0.0))

    m_miss = p_0
    m_hit = one_minus_p0 * exp_neg
    m_conf = one_minus_p0 * (1.0 - exp_neg)
    return bar_vals, m_hit, m_miss, m_conf


# =============================================================================
# 2. Modèle canonique `UCLMModel` (`UCLMRawToken` & sonde `UCLMStructured`)
# =============================================================================


class _SharedHeadPool(nn.Module):
    """Pooling multi-têtes homogène ($H = d = \\sqrt{S}$) sur attention positionnelle + contenu.

    Garantit zéro indice de position câblé et un scaling uniforme `D4` en $S = H^2$.
    """

    def __init__(self, s_width: int, n_heads: int) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_heads = n_heads
        self.head_dim = s_width // n_heads
        self.q_pos = nn.Parameter(torch.randn(n_heads, self.head_dim) * 0.5)
        self.q_tok = nn.Parameter(torch.zeros(n_heads, self.head_dim))

    def forward(self, h_val: Tensor, k_pos: Tensor, k_tok: Tensor) -> Tensor:
        """Agrège `h_val [..., L, H, d]` en un vecteur unitaire `[..., S]` sur $\\mathbb{S}^{S-1}$."""
        lead = h_val.shape[:-3]
        scale = 1.0 / math.sqrt(float(self.head_dim))
        score_pos = torch.einsum("hd,lhd->lh", self.q_pos, k_pos)
        score_tok = torch.einsum("hd,...lhd->...lh", self.q_tok, k_tok)
        attn = F.softmax((score_pos + score_tok) * scale, dim=-2)
        pooled = torch.einsum("...lh,...lhd->...hd", attn, h_val).reshape(*lead, self.s_width)
        return F.normalize(pooled, dim=-1, eps=_EPS)


def _init_orthonormal_embedding(emb: nn.Embedding) -> None:
    """Initialise `emb` en base orthonormée exacte `E E^T = I_V` (Walsh–Hadamard ou QR).

    Si `S >= V` et `S` est une puissance de 2, utilise la base orthogonale de Walsh–Hadamard
    à indices bit-inversés (strictement orthonormée dans `R^S` ET simultanément dans tout
    sous-espace entrelacé `j % 2^m == p`, sans aucune constante de longueur câblée). Sinon,
    utilise une décomposition `QR` déterministe (ou normalisation isotrope si `S < V`).
    """
    vocab_size, s_width = emb.weight.shape
    with torch.no_grad():
        if s_width >= vocab_size and (s_width & (s_width - 1)) == 0:
            bits = s_width.bit_length() - 1
            j_idx = torch.arange(s_width, dtype=torch.int64)
            rows: list[Tensor] = []
            for k in range(vocab_size):
                k_rev = 0
                tmp = k
                for _ in range(bits):
                    k_rev = (k_rev << 1) | (tmp & 1)
                    tmp >>= 1
                masked = j_idx & k_rev
                parity = torch.zeros_like(masked)
                for bit in range(bits):
                    parity = parity ^ ((masked >> bit) & 1)
                rows.append(torch.where(parity == 0, 1.0, -1.0))
            mat = torch.stack(rows, dim=0) / math.sqrt(float(s_width))
            emb.weight.copy_(mat.to(dtype=emb.weight.dtype, device=emb.weight.device))
        elif s_width >= vocab_size:
            q_mat, _ = torch.linalg.qr(torch.randn(s_width, vocab_size))
            emb.weight.copy_(q_mat.T.to(dtype=emb.weight.dtype, device=emb.weight.device))
        else:
            emb.weight.copy_(
                F.normalize(torch.randn(vocab_size, s_width), dim=-1, eps=_EPS).to(
                    dtype=emb.weight.dtype, device=emb.weight.device
                )
            )


class UCLMModel(nn.Module):
    """Cœur bouclé autonome `F_theta^{(R)}` × Mémoire vivante vMF–GLRT `M_t` (`C187`).

    Modes :
      - `raw_tokens=True` (canonique `UCLMRawToken`, 100 % loyal `D3`/`D4`) : lit uniquement
        `facts.tokens`, `facts.valid_mask`, `query_tokens`, `candidate_codes`.
      - `raw_tokens=False` (sonde géométrique `UCLMStructured`) : sous-espaces orthogonaux
        entrelacés sur `key_codes`, `val_codes` et `tokens[..., 9]`.
    """

    gl_nodes: Tensor
    gl_weights: Tensor

    def __init__(
        self,
        s_width: int = 64,
        vocab_size: int = VOCAB_SIZE,
        raw_tokens: bool = True,
        use_msgdn: bool = True,
        gl_points: int = 128,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.vocab_size = vocab_size
        self.raw_tokens = raw_tokens
        self.use_msgdn = use_msgdn
        self.n_heads, self.head_dim = resolve_head_geometry(s_width)
        self.n_val = 1 if raw_tokens else 3

        # Table d'embeddings initialisée orthonormée (`QR` si S >= V, sinon isotrope normée)
        self.emb = nn.Embedding(vocab_size, s_width)
        _init_orthonormal_embedding(self.emb)

        # Cœur `MS-GDN` partagé (`C185`, zéro duplication)
        self.enc_gdn: MSSHKDALayer | None = (
            MSSHKDALayer(s_width=s_width, use_spherical=False) if use_msgdn else None
        )
        self.core_gdn: MSSHKDALayer | None = (
            MSSHKDALayer(s_width=s_width, use_spherical=False) if use_msgdn else None
        )

        # Portes ReZero à gradient strictement non nul dès l'étape 0
        g_enc_init = (1.0 / float(s_width)) if raw_tokens else (1.0 / float(s_width * s_width))
        self.g_enc = nn.Parameter(torch.full((s_width,), g_enc_init))

        if raw_tokens:
            # Encodage positionnel multi-fréquences par tête (zéro constante arbitraire)
            self.k_pos_proj = nn.Linear(s_width, s_width, bias=False)
            nn.init.orthogonal_(self.k_pos_proj.weight)
            self.pool_k1 = _SharedHeadPool(s_width, self.n_heads)
            self.pool_k2 = _SharedHeadPool(s_width, self.n_heads)
            self.pool_v = _SharedHeadPool(s_width, self.n_heads)
            self.pool_cand = _SharedHeadPool(s_width, self.n_heads)

            self.g_core = nn.Parameter(torch.full((s_width,), 1.0 / float(s_width)))
            self.g_upd = nn.Parameter(torch.full((s_width,), 1.0 / float(s_width)))
            self.w_q1 = nn.Linear(s_width, s_width, bias=False)
            self.w_q2 = nn.Linear(s_width, s_width, bias=False)
            self.w_val = nn.Linear(s_width, s_width, bias=False)
            self.w_out = nn.Linear(s_width, s_width, bias=False)
            with torch.no_grad():
                idx_s = torch.arange(s_width)
                mask_even = (idx_s % 2 == 0).to(dtype=torch.float32)
                mask_odd = 1.0 - mask_even
                self.w_q1.weight.copy_(torch.diag(mask_even))
                self.w_q2.weight.copy_(torch.diag(mask_odd))
                self.w_val.weight.copy_(torch.eye(s_width))
                self.w_out.weight.copy_(torch.diag(mask_even))
            self.w_halt_v = nn.Linear(s_width, 1, bias=False)
            self.w_halt_z = nn.Linear(s_width, 1, bias=False)
        else:
            self.g_u = nn.Parameter(torch.full((s_width,), 1.0 / float(s_width * s_width)))
            self.g_op = nn.Parameter(torch.full((s_width,), 1.0 / float(s_width * s_width)))
            self.w_halt_m = nn.Linear(s_width, 1, bias=False)

        self.w_delta = nn.Parameter(torch.tensor(0.0))
        self.b_halt = nn.Parameter(torch.tensor(0.0))

        # 2 scalaires positifs appris uniquement (spécification §1, paramétrisation log `#34`) :
        # - `UCLMRawToken` : kappa_0 = kout_0 = sqrt(S) (log Z ≈ 0.50 invariant en S)
        # - `UCLMStructured` : kappa_0 = kout_0 = S (c_crit ≈ 0.378 invariant en S)
        k_init = float(self.n_heads) if raw_tokens else float(s_width)
        self.log_kappa = nn.Parameter(torch.tensor(math.log(k_init)))
        self.log_kout = nn.Parameter(torch.tensor(math.log(k_init)))

        nodes, weights = build_gauss_legendre_quadrature(gl_points)
        self.register_buffer("gl_nodes", nodes)
        self.register_buffer("gl_weights", weights)

    def _kappa(self) -> Tensor:
        """Retourne la concentration vMF positive bornée dans le régime exact `GL128` (`<= 4*S`)."""
        return torch.exp(self.log_kappa.clamp(min=-4.0, max=math.log(4.0 * float(self.s_width))))

    def _kout(self) -> Tensor:
        """Retourne la concentration vMF du décodeur de candidats (`<= 4*S`)."""
        return torch.exp(self.log_kout.clamp(min=-4.0, max=math.log(4.0 * float(self.s_width))))

    def gate_norms(self) -> dict[str, float]:
        """Retourne `||tanh(g)||_2` des portes ReZero et les 2 concentrations apprises (audit `#12`)."""
        out: dict[str, float] = {
            "g_enc_norm": float(torch.tanh(self.g_enc).norm().item()),
            "kappa": float(self._kappa().item()),
            "kappa_out": float(self._kout().item()),
        }
        if self.raw_tokens:
            out["g_core_norm"] = float(torch.tanh(self.g_core).norm().item())
            out["g_upd_norm"] = float(torch.tanh(self.g_upd).norm().item())
        else:
            out["g_u_norm"] = float(torch.tanh(self.g_u).norm().item())
            out["g_op_norm"] = float(torch.tanh(self.g_op).norm().item())
        return out

    def _encode_raw_seq(self, tokens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Encode une séquence brute `[..., L]` via `E + tanh(g_enc) * MS-GDN` pour le pooling."""
        lead = tokens.shape[:-1]
        seq_len = int(tokens.shape[-1])
        flat = tokens.reshape(-1, seq_len)
        e = self.emb(flat)
        if self.enc_gdn is not None:
            h_gdn, _ = self.enc_gdn(e, chunk_size=min(18, seq_len))
            h_flat = e + torch.tanh(self.g_enc) * h_gdn
        else:
            h_flat = e
        h = h_flat.view(*lead, seq_len, self.s_width)
        pe = _sinusoidal_pos(seq_len, self.s_width, float(self.s_width), tokens.device)
        k_pos = self.k_pos_proj(pe).view(seq_len, self.n_heads, self.head_dim)
        h_view = h.view(*lead, seq_len, self.n_heads, self.head_dim)
        return h_view, k_pos, h_view

    def _encode_structured_code(self, codes: Tensor) -> Tensor:
        """Encode un code structuré `[..., L]` par sous-espaces orthogonaux + résiduel `MS-GDN`."""
        phi_orth = _encode_strided_orthogonal(codes, self.emb)
        if self.enc_gdn is None:
            return phi_orth
        lead = codes.shape[:-1]
        seq_len = int(codes.shape[-1])
        flat = codes.reshape(-1, seq_len)
        h_gdn, _ = self.enc_gdn(self.emb(flat), chunk_size=min(18, seq_len))
        res = h_gdn[:, -1, :].view(*lead, self.s_width)
        return F.normalize(phi_orth + torch.tanh(self.g_enc) * res, dim=-1, eps=_EPS)

    def init_memory(self, batch_size: int, device: torch.device) -> UCLMMemoryState:
        """Initialise une mémoire vivante vide `M_0` (0 slot)."""
        empty_k = torch.empty((batch_size, 0, self.s_width), dtype=torch.float32, device=device)
        empty_v = torch.empty(
            (batch_size, 0, self.n_val, self.s_width), dtype=torch.float32, device=device
        )
        empty_lw = torch.empty((batch_size, 0), dtype=torch.float32, device=device)
        return UCLMMemoryState(keys_1=empty_k, keys_2=empty_k, vals=empty_v, log_weights=empty_lw)

    def step_memory(self, memory_state: UCLMMemoryState, facts: FactBatch) -> UCLMMemoryState:
        """Ingère ou révise `facts` dans `M_t` par l'unique loi bayésienne unifiée (Éq. 3)."""
        if self.raw_tokens:
            # Accès STRICTEMENT limité à `facts.tokens` et `facts.valid_mask` (zéro fuite D3/D4)
            h_val, k_pos, k_tok = self._encode_raw_seq(facts.tokens)
            k1_new = F.normalize(self.w_q1(self.pool_k1(h_val, k_pos, k_tok)), dim=-1, eps=_EPS)
            k2_new = F.normalize(self.w_q2(self.pool_k2(h_val, k_pos, k_tok)), dim=-1, eps=_EPS)
            vals_new = self.pool_v(h_val, k_pos, k_tok).unsqueeze(-2)  # [B, M, 1, S]
        else:
            k1_new = self._encode_structured_code(facts.key_codes[:, :, 0, :])
            k2_new = self._encode_structured_code(facts.key_codes[:, :, 1, :])
            v_u = self._encode_structured_code(facts.val_codes[:, :, 0, :])
            v_op = self._encode_structured_code(facts.val_codes[:, :, 1, :])
            v_m = self._encode_structured_code(facts.tokens[:, :, 9:10])
            vals_new = torch.stack([v_u, v_op, v_m], dim=-2)  # [B, M, 3, S]

        return _update_living_memory(
            old_state=memory_state,
            k1_new=k1_new,
            k2_new=k2_new,
            vals_new=vals_new,
            valid_mask=facts.valid_mask,
            s_width=self.s_width,
            kappa=self._kappa(),
            gl_nodes=self.gl_nodes,
            gl_weights=self.gl_weights,
        )

    def revise_memory(self, memory_state: UCLMMemoryState, facts: FactBatch) -> UCLMMemoryState:
        """Applique exactement la même loi bayésienne `step_memory` (Éq. 3, zéro tag)."""
        return self.step_memory(memory_state, facts)

    def _run_raw_loop(
        self,
        query_tokens: Tensor,
        candidate_codes: Tensor,
        memory_state: UCLMMemoryState,
        n_loops: int,
        record_norms: bool = False,
    ) -> tuple[UCLMForwardOutput[UCLMMemoryState], list[float]]:
        """Exécute la boucle autonome canonique `UCLMRawToken` (strictement tokens bruts)."""
        bsz = int(query_tokens.shape[0])
        n_ent = int(candidate_codes.shape[1])
        dev = query_tokens.device

        qh_val, qk_pos, qk_tok = self._encode_raw_seq(query_tokens)
        q1_init = F.normalize(self.w_q1(self.pool_k1(qh_val, qk_pos, qk_tok)), dim=-1, eps=_EPS)
        q2_init = F.normalize(self.w_q2(self.pool_k2(qh_val, qk_pos, qk_tok)), dim=-1, eps=_EPS)
        x0 = F.normalize(q1_init + q2_init, dim=-1, eps=_EPS)

        ch_val, ck_pos, ck_tok = self._encode_raw_seq(candidate_codes)
        u_cand = F.normalize(self.w_out(self.pool_cand(ch_val, ck_pos, ck_tok)), dim=-1, eps=_EPS)

        kappa = self._kappa()
        kout = self._kout()

        z = x0
        p_alive = torch.ones((bsz,), dtype=torch.float32, device=dev)
        p_cand = torch.zeros((bsz, n_ent), dtype=torch.float32, device=dev)
        p_miss = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        p_conf = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        stops: list[Tensor] = []
        norm_trace: list[float] = []

        for _ in range(n_loops):
            if self.core_gdn is not None:
                h_gdn, _ = self.core_gdn(torch.stack([x0, z], dim=1), chunk_size=2)
                h = z + torch.tanh(self.g_core) * h_gdn[:, -1, :]
            else:
                h = z
            q1 = F.normalize(self.w_q1(h), dim=-1, eps=_EPS)
            q2 = F.normalize(self.w_q2(h), dim=-1, eps=_EPS)

            bar_vals, m_hit, m_miss, m_conf = _query_living_memory(
                q1=q1,
                q2=q2,
                state=memory_state,
                s_width=self.s_width,
                kappa=kappa,
                kappa_conf=kappa,
                gl_nodes=self.gl_nodes,
                gl_weights=self.gl_weights,
            )
            bar_v = bar_vals[:, 0, :]

            if self.core_gdn is not None:
                upd_gdn, _ = self.core_gdn(torch.stack([x0, z, bar_v], dim=1), chunk_size=3)
                z_next = F.normalize(
                    self.w_val(bar_v) + torch.tanh(self.g_upd) * upd_gdn[:, -1, :],
                    dim=-1,
                    eps=_EPS,
                )
            else:
                z_next = F.normalize(self.w_val(bar_v), dim=-1, eps=_EPS)

            if record_norms:
                norm_trace.append(
                    float((torch.linalg.norm(z_next, dim=-1) - 1.0).abs().max().item())
                )

            delta = 0.5 * ((z_next - z) ** 2).sum(dim=-1)
            h_term = torch.sigmoid(
                self.w_halt_v(bar_v).squeeze(-1)
                + self.w_halt_z(z_next).squeeze(-1)
                + self.w_delta * delta
                + self.b_halt
            )

            q_halt = p_alive * m_hit * h_term
            q_miss = p_alive * m_miss
            q_conf = p_alive * m_conf
            p_alive_next = p_alive * m_hit * (1.0 - h_term)

            out_vec = F.normalize(self.w_out(z_next), dim=-1, eps=_EPS)
            cand_logits = kout * torch.einsum("bs,bes->be", out_vec, u_cand)
            p_cand_r = F.softmax(cand_logits, dim=-1)

            p_cand = p_cand + q_halt.unsqueeze(-1) * p_cand_r
            p_miss = p_miss + q_miss
            p_conf = p_conf + q_conf
            stops.append(q_halt + q_miss + q_conf)

            z = z_next
            p_alive = p_alive_next

        # Épuisement budgétaire (`p_alive > 0` après R boucles) -> masse dans `ABSTAIN` (`E + 1`)
        stops[-1] = stops[-1] + p_alive
        p_conf_final = p_conf + p_alive
        probs_raw = torch.cat([p_cand, p_miss.unsqueeze(-1), p_conf_final.unsqueeze(-1)], dim=-1)
        probs = probs_raw / probs_raw.sum(dim=-1, keepdim=True).clamp(min=_EPS)
        stop_raw = torch.stack(stops, dim=-1)
        stop_probs = stop_raw / stop_raw.sum(dim=-1, keepdim=True).clamp(min=_EPS)
        steps_vec = torch.arange(1, n_loops + 1, dtype=torch.float32, device=dev)
        exp_steps = (stop_probs * steps_vec).sum(dim=-1)
        logits = torch.log(probs.clamp(min=_EPS))
        return (
            UCLMForwardOutput(
                logits=logits,
                probs=probs,
                stop_probs=stop_probs,
                expected_steps=exp_steps,
                memory_state=memory_state,
            ),
            norm_trace,
        )

    def _run_structured_loop(
        self,
        query_codes: Tensor,
        candidate_codes: Tensor,
        memory_state: UCLMMemoryState,
        n_loops: int,
        record_norms: bool = False,
    ) -> tuple[UCLMForwardOutput[UCLMMemoryState], list[float]]:
        """Exécute la boucle autonome de la sonde géométrique `UCLMStructured`."""
        bsz = int(query_codes.shape[0])
        n_ent = int(candidate_codes.shape[1])
        dev = query_codes.device

        x0_u = self._encode_structured_code(query_codes[:, 0, :])
        x0_op = self._encode_structured_code(query_codes[:, 1, :])
        u_cand = self._encode_structured_code(candidate_codes)  # [B, E, S]

        kappa = self._kappa()
        kout = self._kout()

        z_u = x0_u
        z_op = x0_op
        p_alive = torch.ones((bsz,), dtype=torch.float32, device=dev)
        p_cand = torch.zeros((bsz, n_ent), dtype=torch.float32, device=dev)
        p_miss = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        p_conf = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        stops: list[Tensor] = []
        norm_trace: list[float] = []

        for _ in range(n_loops):
            if self.core_gdn is not None:
                seq_in = torch.stack([x0_u, x0_op, z_u, z_op], dim=1)
                h_gdn, _ = self.core_gdn(seq_in, chunk_size=4)
                q1 = F.normalize(z_u + torch.tanh(self.g_u) * h_gdn[:, 2, :], dim=-1, eps=_EPS)
                q2 = F.normalize(z_op + torch.tanh(self.g_op) * h_gdn[:, 3, :], dim=-1, eps=_EPS)
            else:
                q1 = z_u
                q2 = z_op

            bar_vals, m_hit, m_miss, m_conf = _query_living_memory(
                q1=q1,
                q2=q2,
                state=memory_state,
                s_width=self.s_width,
                kappa=kappa,
                kappa_conf=kappa,
                gl_nodes=self.gl_nodes,
                gl_weights=self.gl_weights,
            )
            bar_u = bar_vals[:, 0, :]
            bar_op = bar_vals[:, 1, :]
            bar_m = bar_vals[:, 2, :]

            z_u_next = F.normalize(bar_u, dim=-1, eps=_EPS)
            z_op_next = F.normalize(bar_op, dim=-1, eps=_EPS)
            if record_norms:
                err_u = float((torch.linalg.norm(z_u_next, dim=-1) - 1.0).abs().max().item())
                err_op = float((torch.linalg.norm(z_op_next, dim=-1) - 1.0).abs().max().item())
                norm_trace.append(max(err_u, err_op))

            delta = 0.25 * (
                ((z_u_next - z_u) ** 2).sum(dim=-1) + ((z_op_next - z_op) ** 2).sum(dim=-1)
            )
            h_term = torch.sigmoid(
                self.w_halt_m(bar_m).squeeze(-1) + self.w_delta * delta + self.b_halt
            )

            q_halt = p_alive * m_hit * h_term
            q_miss = p_alive * m_miss
            q_conf = p_alive * m_conf
            p_alive_next = p_alive * m_hit * (1.0 - h_term)

            cand_logits = kout * torch.einsum("bs,bes->be", z_u_next, u_cand)
            p_cand_r = F.softmax(cand_logits, dim=-1)

            p_cand = p_cand + q_halt.unsqueeze(-1) * p_cand_r
            p_miss = p_miss + q_miss
            p_conf = p_conf + q_conf
            stops.append(q_halt + q_miss + q_conf)

            z_u = z_u_next
            z_op = z_op_next
            p_alive = p_alive_next

        stops[-1] = stops[-1] + p_alive
        p_conf_final = p_conf + p_alive
        probs_raw = torch.cat([p_cand, p_miss.unsqueeze(-1), p_conf_final.unsqueeze(-1)], dim=-1)
        probs = probs_raw / probs_raw.sum(dim=-1, keepdim=True).clamp(min=_EPS)
        stop_raw = torch.stack(stops, dim=-1)
        stop_probs = stop_raw / stop_raw.sum(dim=-1, keepdim=True).clamp(min=_EPS)
        steps_vec = torch.arange(1, n_loops + 1, dtype=torch.float32, device=dev)
        exp_steps = (stop_probs * steps_vec).sum(dim=-1)
        logits = torch.log(probs.clamp(min=_EPS))
        return (
            UCLMForwardOutput(
                logits=logits,
                probs=probs,
                stop_probs=stop_probs,
                expected_steps=exp_steps,
                memory_state=memory_state,
            ),
            norm_trace,
        )

    def forward(
        self,
        query_codes: Tensor,
        query_tokens: Tensor,
        candidate_codes: Tensor,
        memory_state: UCLMMemoryState,
        n_loops: int = 4,
    ) -> UCLMForwardOutput[UCLMMemoryState]:
        """Exécute `n_loops` (`R`) itérations autonomes sur `M_t` et retourne la croyance `D5`."""
        assert n_loops >= 1, f"n_loops doit être >= 1, reçu {n_loops}"
        if self.raw_tokens:
            del query_codes
            out, _ = self._run_raw_loop(query_tokens, candidate_codes, memory_state, n_loops)
            return out
        del query_tokens
        out, _ = self._run_structured_loop(query_codes, candidate_codes, memory_state, n_loops)
        return out

    def trace_sphere_norms(
        self,
        query_codes: Tensor,
        query_tokens: Tensor,
        candidate_codes: Tensor,
        memory_state: UCLMMemoryState,
        n_loops: int = 16,
    ) -> list[float]:
        """Mesure l'écart maximal `| ||z^{(r)}||_2 - 1 |` à chaque itération `r = 1..n_loops`."""
        if self.raw_tokens:
            _, trace = self._run_raw_loop(
                query_tokens, candidate_codes, memory_state, n_loops, record_norms=True
            )
            return trace
        _, trace = self._run_structured_loop(
            query_codes, candidate_codes, memory_state, n_loops, record_norms=True
        )
        return trace

    def decide(
        self,
        output: UCLMForwardOutput[UCLMMemoryState],
        utility: VNMUtilitySpec = DEFAULT_VNM_UTILITY,
    ) -> UCLMDecision:
        """Sélectionne l'action VNM exacte (`ANSWER`, `ABSTAIN`, `ASK`) depuis `output.probs`."""
        return vnm_decide_from_belief(output.probs, utility=utility)


# =============================================================================
# 3. Ablations factorielles 2×2 iso-paramètres (`LoopedCoreNoMem`, `NoLoopWithMem`)
# =============================================================================


class LoopedCoreNoMem(nn.Module):
    """Ablation 2×2 `loop_only` : cœur autonome bouclé `MS-GDN` SANS mémoire externe `M_t`.

    Strictement iso-paramètres (`S`) et strictement `raw_tokens` : les faits sont compressés
    séquentiellement dans l'état récurrent $O(1)$ d'un bloc `MSSHKDALayer` (`step_memory ==
    revise_memory`), puis le second bloc `MSSHKDALayer` boucle `R = n_loops` fois avec
    ré-injection `x_0`, chaîne absorbante 4-états (`Kraft = 1`) et décision VNM.
    """

    def __init__(
        self,
        s_width: int = 64,
        vocab_size: int = VOCAB_SIZE,
        chunk_size: int = 32,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.vocab_size = vocab_size
        self.n_heads, self.head_dim = resolve_head_geometry(s_width)

        self.emb = nn.Embedding(vocab_size, s_width)
        _init_orthonormal_embedding(self.emb)

        self.ingest_gdn = MSSHKDALayer(s_width=s_width, chunk_size=chunk_size, use_spherical=False)
        self.core_gdn = MSSHKDALayer(s_width=s_width, chunk_size=4, use_spherical=False)

        self.k_pos_proj = nn.Linear(s_width, s_width, bias=False)
        nn.init.orthogonal_(self.k_pos_proj.weight)
        self.pool_cand = _SharedHeadPool(s_width, self.n_heads)

        self.g_core = nn.Parameter(torch.full((s_width,), 1.0 / float(s_width)))
        self.w_upd = nn.Linear(s_width, s_width, bias=False)
        self.w_out = nn.Linear(s_width, s_width, bias=False)
        nn.init.eye_(self.w_upd.weight)
        nn.init.eye_(self.w_out.weight)

        # Têtes absorbantes 4-états (invariantes en `r`, innovation linéaire bornée `delta`)
        self.gate_head = nn.Linear(s_width + 1, 3)
        self.halt_head = nn.Linear(s_width + 1, 1)
        self.log_kout = nn.Parameter(torch.tensor(math.log(float(self.n_heads))))

    def init_memory(self, batch_size: int, device: torch.device) -> RecurrentLayerStates:
        """Initialise l'état récurrent $O(1)$ vide de la couche d'ingestion."""
        del batch_size, device
        return RecurrentLayerStates(layer_states=(None,))

    def _stream_tokens(
        self,
        tokens: Tensor,
        memory_state: RecurrentLayerStates,
        row_valid: Tensor | None = None,
    ) -> tuple[Tensor, RecurrentLayerStates]:
        """Fait circuler `tokens` dans `ingest_gdn` en préservant l'état si `row_valid == False`."""
        h_in = self.emb(tokens)
        st_in = memory_state.layer_states[0]
        h_out, st_out = self.ingest_gdn(h_in, state=st_in, chunk_size=min(32, int(tokens.shape[1])))
        if row_valid is not None and not bool(row_valid.all()):
            st_prev = (
                torch.zeros_like(st_out)
                if st_in is None
                else st_in.to(dtype=st_out.dtype, device=st_out.device)
            )
            mask = row_valid.view(-1, *([1] * (st_out.ndim - 1)))
            st_out = torch.where(mask, st_out, st_prev)
        return h_out, RecurrentLayerStates(layer_states=(st_out,))

    def _ingest(self, memory_state: RecurrentLayerStates, facts: FactBatch) -> RecurrentLayerStates:
        bsz, n_f, f_len = facts.tokens.shape
        if bool(facts.valid_mask.all()):
            _, new_st = self._stream_tokens(facts.tokens.reshape(bsz, n_f * f_len), memory_state)
            return new_st
        cur = memory_state
        for idx in range(n_f):
            _, cur = self._stream_tokens(
                facts.tokens[:, idx, :], cur, row_valid=facts.valid_mask[:, idx]
            )
        return cur

    def step_memory(
        self, memory_state: RecurrentLayerStates, facts: FactBatch
    ) -> RecurrentLayerStates:
        """Compresse les faits dans l'état récurrent $O(1)$ sans mémoire externe."""
        return self._ingest(memory_state, facts)

    def revise_memory(
        self, memory_state: RecurrentLayerStates, facts: FactBatch
    ) -> RecurrentLayerStates:
        """Applique exactement le même flux continu `step_memory` (zéro tag de révision)."""
        return self._ingest(memory_state, facts)

    def forward(
        self,
        query_codes: Tensor,
        query_tokens: Tensor,
        candidate_codes: Tensor,
        memory_state: RecurrentLayerStates,
        n_loops: int = 4,
    ) -> UCLMForwardOutput[RecurrentLayerStates]:
        """Exécute `n_loops` boucles autonomes sur l'état compressé `O(1)` sans `M_t`."""
        del query_codes
        assert n_loops >= 1
        bsz = int(query_tokens.shape[0])
        n_ent = int(candidate_codes.shape[1])
        dev = query_tokens.device

        # Ne mute pas `memory_state` pour permettre plusieurs requêtes sur le même état
        h_q, _ = self._stream_tokens(query_tokens, memory_state)
        x0 = F.normalize(h_q[:, -1, :], dim=-1, eps=_EPS)

        # Encodage des candidats dans le même espace sphérique
        c_len = int(candidate_codes.shape[-1])
        c_emb = self.emb(candidate_codes)
        c_view = c_emb.view(bsz, n_ent, c_len, self.n_heads, self.head_dim)
        pe_c = _sinusoidal_pos(c_len, self.s_width, float(self.s_width), dev)
        k_pos_c = self.k_pos_proj(pe_c).view(c_len, self.n_heads, self.head_dim)
        u_cand = self.pool_cand(c_view, k_pos_c, c_view)  # [B, E, S]

        kout = torch.exp(self.log_kout.clamp(min=-4.0, max=math.log(4.0 * float(self.s_width))))

        z = x0
        p_alive = torch.ones((bsz,), dtype=torch.float32, device=dev)
        p_cand = torch.zeros((bsz, n_ent), dtype=torch.float32, device=dev)
        p_miss = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        p_conf = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        stops: list[Tensor] = []

        for _ in range(n_loops):
            h_gdn, _ = self.core_gdn(torch.stack([x0, z], dim=1), chunk_size=2)
            z_next = F.normalize(
                self.w_upd(z) + torch.tanh(self.g_core) * h_gdn[:, -1, :], dim=-1, eps=_EPS
            )
            delta = 0.5 * ((z_next - z) ** 2).sum(dim=-1)
            feat = torch.cat([z_next, delta.unsqueeze(-1)], dim=-1)
            tri = F.softmax(self.gate_head(feat), dim=-1)
            m_hit = tri[:, 0]
            m_miss = tri[:, 1]
            m_conf = tri[:, 2]
            h_term = torch.sigmoid(self.halt_head(feat).squeeze(-1))

            q_halt = p_alive * m_hit * h_term
            q_miss = p_alive * m_miss
            q_conf = p_alive * m_conf
            p_alive_next = p_alive * m_hit * (1.0 - h_term)

            out_vec = F.normalize(self.w_out(z_next), dim=-1, eps=_EPS)
            cand_logits = kout * torch.einsum("bs,bes->be", out_vec, u_cand)
            p_cand_r = F.softmax(cand_logits, dim=-1)

            p_cand = p_cand + q_halt.unsqueeze(-1) * p_cand_r
            p_miss = p_miss + q_miss
            p_conf = p_conf + q_conf
            stops.append(q_halt + q_miss + q_conf)

            z = z_next
            p_alive = p_alive_next

        stops[-1] = stops[-1] + p_alive
        p_conf_final = p_conf + p_alive
        probs_raw = torch.cat([p_cand, p_miss.unsqueeze(-1), p_conf_final.unsqueeze(-1)], dim=-1)
        probs = probs_raw / probs_raw.sum(dim=-1, keepdim=True).clamp(min=_EPS)
        stop_raw = torch.stack(stops, dim=-1)
        stop_probs = stop_raw / stop_raw.sum(dim=-1, keepdim=True).clamp(min=_EPS)
        steps_vec = torch.arange(1, n_loops + 1, dtype=torch.float32, device=dev)
        exp_steps = (stop_probs * steps_vec).sum(dim=-1)
        logits = torch.log(probs.clamp(min=_EPS))
        return UCLMForwardOutput(
            logits=logits,
            probs=probs,
            stop_probs=stop_probs,
            expected_steps=exp_steps,
            memory_state=memory_state,
        )

    def decide(
        self,
        output: UCLMForwardOutput[RecurrentLayerStates],
        utility: VNMUtilitySpec = DEFAULT_VNM_UTILITY,
    ) -> UCLMDecision:
        """Sélectionne l'action VNM exacte depuis `output.probs`."""
        return vnm_decide_from_belief(output.probs, utility=utility)


class NoLoopWithMem(nn.Module):
    """Ablation 2×2 `mem_only` : même `UCLMModel` + `M_t` vMF–GLRT figé à `R = 1` itération.

    Garantit strictement les mêmes paramètres que `UCLMModel` tout en désactivant l'itération
    multi-sauts (`n_loops` forcé à `1` en entraînement et en évaluation).
    """

    def __init__(
        self,
        s_width: int = 64,
        vocab_size: int = VOCAB_SIZE,
        raw_tokens: bool = True,
        use_msgdn: bool = True,
        gl_points: int = 128,
    ) -> None:
        super().__init__()
        self.core = UCLMModel(
            s_width=s_width,
            vocab_size=vocab_size,
            raw_tokens=raw_tokens,
            use_msgdn=use_msgdn,
            gl_points=gl_points,
        )

    def init_memory(self, batch_size: int, device: torch.device) -> UCLMMemoryState:
        """Délègue l'initialisation mémoire à `UCLMModel`."""
        return self.core.init_memory(batch_size, device)

    def step_memory(self, memory_state: UCLMMemoryState, facts: FactBatch) -> UCLMMemoryState:
        """Délègue l'écriture 1-shot à `UCLMModel`."""
        return self.core.step_memory(memory_state, facts)

    def revise_memory(self, memory_state: UCLMMemoryState, facts: FactBatch) -> UCLMMemoryState:
        """Délègue la révision `B7` à `UCLMModel`."""
        return self.core.revise_memory(memory_state, facts)

    def forward(
        self,
        query_codes: Tensor,
        query_tokens: Tensor,
        candidate_codes: Tensor,
        memory_state: UCLMMemoryState,
        n_loops: int = 4,
    ) -> UCLMForwardOutput[UCLMMemoryState]:
        """Exécute strictement 1 seule passe (`r = 1`), quel que soit le budget `n_loops`."""
        assert n_loops >= 1
        out1 = self.core.forward(
            query_codes, query_tokens, candidate_codes, memory_state, n_loops=1
        )
        if n_loops == 1:
            return out1
        bsz = int(out1.probs.shape[0])
        pad = torch.zeros(
            (bsz, n_loops - 1), dtype=out1.stop_probs.dtype, device=out1.stop_probs.device
        )
        stop_probs = torch.cat([out1.stop_probs, pad], dim=-1)
        return UCLMForwardOutput(
            logits=out1.logits,
            probs=out1.probs,
            stop_probs=stop_probs,
            expected_steps=out1.expected_steps,
            memory_state=out1.memory_state,
        )

    def decide(
        self,
        output: UCLMForwardOutput[UCLMMemoryState],
        utility: VNMUtilitySpec = DEFAULT_VNM_UTILITY,
    ) -> UCLMDecision:
        """Sélectionne l'action VNM exacte depuis `output.probs`."""
        return self.core.decide(output, utility=utility)


# =============================================================================
# 4. Vérification `N0` complète (`< 10 s` CPU, zéro mock)
# =============================================================================


def verify_c187_n0_invariants(s_width: int = 64) -> dict[str, object]:
    """Vérifie tous les invariants mathématiques `N0` de `UCLM-P1` en `< 10 s` CPU.

    Couvre :
      1. Quadrature Gauss–Legendre `GL128` vs `GL256` (`S ∈ {36, 64, 144, 256}`, `kappa <= 4*S`)
         et positivité du gradient exact `d(log Z)/d(kappa)`.
      2. `Kraft = 1` exact (`probs` et `stop_probs`), `min(probs) >= 0` sur `N ∈ {0, 16, 128}`
         et `R ∈ {1, 2, 4, 8}`, plus cas extrême `fp32` $p_0 \\to 1 - 10^{-30}$ (`m_conf >= 0`).
      3. Antisymétrie / non-commutativité `B4` : $K_\\otimes((A, B), (B, A)) \\le 0.0625$ sur MDS.
      4. Invariance au padding `valid_mask` (`< 1e-6`) et écrasement `B7` multi-slots (2 doublons
         sur la même clé supprimés simultanément à `< 1e-4`, slot intact `> 0.999` -> `BWT = 0`).
      5. Rétropropagation BPTT sur `R = 4` avec `log_weights == -inf` sans aucun `NaN`/`Inf`
         (`#15`) et stabilité de norme sphérique `||z^{(r)}||_2 == 1` jusqu'à `R = 16`.
      6. Zéro fuite de champs structurés sur `UCLMRawToken` (mise à zéro de `query_codes`,
         `key_codes`, `val_codes`, `is_terminal` -> différence bit-à-bit `0.0`).
    """
    t0 = time.perf_counter()
    torch.manual_seed(187)
    dev = torch.device("cpu")

    # 1) Quadrature GL128 vs GL256 + autograd en kappa
    nodes128, weights128 = build_gauss_legendre_quadrature(128)
    nodes256, weights256 = build_gauss_legendre_quadrature(256)
    gl_err_le_256 = 0.0
    gl_err_le_1024 = 0.0
    min_grad_k = float("inf")
    for s_val in (36, 64, 144, 256):
        grid = [
            0.1,
            1.0,
            math.sqrt(float(s_val)),
            float(s_val),
            2.0 * float(s_val),
            4.0 * float(s_val),
        ]
        for k_val in grid:
            k_t = torch.tensor(k_val, dtype=torch.float32, requires_grad=True)
            lz128 = log_z_vmf(s_val, k_t, nodes128, weights128)
            lz256 = log_z_vmf(s_val, k_t.detach(), nodes256, weights256)
            err = float((lz128.detach() - lz256).abs().item())
            if k_val <= 256.0:
                gl_err_le_256 = max(gl_err_le_256, err)
            gl_err_le_1024 = max(gl_err_le_1024, err)
            grad_k = torch.autograd.grad(lz128, k_t)[0]
            assert torch.isfinite(grad_k), f"Gradient log_z_vmf non fini pour S={s_val}, k={k_val}"
            min_grad_k = min(min_grad_k, float(grad_k.item()))
    assert gl_err_le_256 < 1e-10, f"Erreur GL128 (> 1e-10 pour kappa<=256) : {gl_err_le_256}"
    assert gl_err_le_1024 < 1e-6, f"Erreur GL128 (> 1e-6 pour kappa<=1024) : {gl_err_le_1024}"
    assert min_grad_k > 0.0, f"Gradient d(log_z)/d(kappa) non positif : {min_grad_k}"

    # 2) Kraft=1 exact & non-négativité sur N in {0, 16, 128}, R in {1, 2, 4, 8} + p0 -> 1 - 1e-30
    m_raw = UCLMModel(s_width=s_width, raw_tokens=True)
    m_str = UCLMModel(s_width=s_width, raw_tokens=False)
    m_loop = LoopedCoreNoMem(s_width=s_width)
    m_mem1 = NoLoopWithMem(s_width=s_width, raw_tokens=True)

    max_kraft_err = 0.0
    max_stop_err = 0.0
    min_prob_seen = 1.0
    with torch.no_grad():
        for n_f in (0, 16, 128):
            b_eval = generate_episode_batch(
                "val", "T1_id", batch_size=2, n_facts=max(16, n_f), base_seed=n_f
            )
            for mdl in (m_raw, m_str, m_mem1):
                mem = mdl.init_memory(b_eval.batch_size, dev)
                if n_f > 0:
                    mem = mdl.step_memory(mem, b_eval.base_facts)
                for r_val in DEFAULT_LOOP_BUDGETS:
                    out = mdl.forward(
                        b_eval.query_codes, b_eval.query_tokens, b_eval.candidate_codes, mem, r_val
                    )
                    max_kraft_err = max(
                        max_kraft_err, float((out.probs.sum(dim=-1) - 1.0).abs().max().item())
                    )
                    max_stop_err = max(
                        max_stop_err, float((out.stop_probs.sum(dim=-1) - 1.0).abs().max().item())
                    )
                    min_prob_seen = min(min_prob_seen, float(out.probs.min().item()))
            mem_l = m_loop.init_memory(b_eval.batch_size, dev)
            if n_f > 0:
                mem_l = m_loop.step_memory(mem_l, b_eval.base_facts)
            out_l = m_loop.forward(
                b_eval.query_codes, b_eval.query_tokens, b_eval.candidate_codes, mem_l, n_loops=4
            )
            max_kraft_err = max(
                max_kraft_err, float((out_l.probs.sum(dim=-1) - 1.0).abs().max().item())
            )
            max_stop_err = max(
                max_stop_err, float((out_l.stop_probs.sum(dim=-1) - 1.0).abs().max().item())
            )
            min_prob_seen = min(min_prob_seen, float(out_l.probs.min().item()))

        # Stress test extrême fp32 : p_0 -> 1 - 1e-30 (sim = -1.0, kappa = 4*S = 256)
        q_ext = F.normalize(torch.ones((2, s_width)), dim=-1)
        k_opp = -q_ext.unsqueeze(1)
        v_ext = torch.stack([q_ext, -q_ext], dim=1).unsqueeze(2)
        st_ext = UCLMMemoryState(
            keys_1=torch.cat([k_opp, k_opp], dim=1),
            keys_2=torch.cat([q_ext.unsqueeze(1), q_ext.unsqueeze(1)], dim=1),
            vals=v_ext,
            log_weights=torch.zeros((2, 2)),
        )
        _, mh_e, mm_e, mc_e = _query_living_memory(
            q1=q_ext,
            q2=q_ext,
            state=st_ext,
            s_width=s_width,
            kappa=torch.tensor(4.0 * float(s_width)),
            kappa_conf=torch.tensor(4.0 * float(s_width)),
            gl_nodes=nodes128,
            gl_weights=weights128,
        )
        assert float(mc_e.min().item()) >= 0.0, f"m_conf négatif en fp32 extrême : {mc_e}"
        assert float((mh_e + mm_e + mc_e - 1.0).abs().max().item()) < 1e-6

    assert max_kraft_err < 1e-6, f"Violation Kraft=1 sur probs : {max_kraft_err}"
    assert max_stop_err < 1e-6, f"Violation Kraft=1 sur stop_probs : {max_stop_err}"
    assert min_prob_seen >= 0.0, f"Probabilité négative détectée : {min_prob_seen}"

    # 3) Antisymétrie B4 sur codes MDS : K_otimes((A, B), (B, A)) <= 0.0625
    b_mds = generate_episode_batch("val", "T1_id", batch_size=2, n_facts=16, base_seed=7)
    with torch.no_grad():
        c_all = _encode_strided_orthogonal(b_mds.candidate_codes[0], m_str.emb)  # [E, S]
        max_b4_cross = 0.0
        for i in range(8):
            for j in range(i + 1, 8):
                a_v = c_all[i : i + 1]
                b_v = c_all[j : j + 1]
                k_cross = float(
                    _kronecker_kernel(a_v, b_v, b_v.unsqueeze(1), a_v.unsqueeze(1)).item()
                )
                max_b4_cross = max(max_b4_cross, abs(k_cross))
    assert max_b4_cross <= 0.0625 + 1e-6, f"Violation antisymétrie B4 : {max_b4_cross}"

    # 4) Invariance padding `valid_mask` + révision B7 multi-slots (2 doublons sur même clé)
    with torch.no_grad():
        b_pad = generate_episode_batch("val", "T1_id", batch_size=2, n_facts=16, base_seed=11)
        f_base = b_pad.base_facts
        pad_mask = torch.zeros((2, 4), dtype=torch.bool)
        pad_facts = FactBatch(
            key_codes=torch.cat([f_base.key_codes, f_base.key_codes[:, :4]], dim=1),
            val_codes=torch.cat([f_base.val_codes, f_base.val_codes[:, :4]], dim=1),
            is_terminal=torch.cat([f_base.is_terminal, f_base.is_terminal[:, :4]], dim=1),
            valid_mask=torch.cat([f_base.valid_mask, pad_mask], dim=1),
            tokens=torch.cat([f_base.tokens, f_base.tokens[:, :4]], dim=1),
        )
        max_pad_diff = 0.0
        for mdl in (m_raw, m_str):
            m_clean = mdl.step_memory(mdl.init_memory(2, dev), f_base)
            m_padded = mdl.step_memory(mdl.init_memory(2, dev), pad_facts)
            o_clean = mdl.forward(
                b_pad.query_codes, b_pad.query_tokens, b_pad.candidate_codes, m_clean, n_loops=4
            )
            o_padded = mdl.forward(
                b_pad.query_codes, b_pad.query_tokens, b_pad.candidate_codes, m_padded, n_loops=4
            )
            max_pad_diff = max(
                max_pad_diff, float((o_clean.probs - o_padded.probs).abs().max().item())
            )
        assert max_pad_diff < 1e-6, f"Violation invariance padding valid_mask : {max_pad_diff}"

        # Multi-slots B7 : 2 anciens slots partageant la même clé + 1 slot intact
        k_a1 = c_all[0:1].unsqueeze(0)  # [1, 1, S]
        k_a2 = c_all[1:2].unsqueeze(0)
        k_b1 = c_all[2:3].unsqueeze(0)
        k_b2 = c_all[3:4].unsqueeze(0)
        v_old = torch.stack([c_all[4], c_all[5], c_all[6]], dim=0).view(1, 3, 1, s_width)
        st_multi = UCLMMemoryState(
            keys_1=torch.cat([k_a1, k_a1, k_b1], dim=1),
            keys_2=torch.cat([k_a2, k_a2, k_b2], dim=1),
            vals=v_old,
            log_weights=torch.zeros((1, 3)),
        )
        st_rev = _update_living_memory(
            old_state=st_multi,
            k1_new=k_a1,
            k2_new=k_a2,
            vals_new=c_all[7:8].view(1, 1, 1, s_width),
            valid_mask=torch.ones((1, 1), dtype=torch.bool),
            s_width=s_width,
            kappa=torch.tensor(float(s_width)),
            gl_nodes=nodes128,
            gl_weights=weights128,
        )
        w_after = torch.exp(st_rev.log_weights[0])
        dup_old_max = float(w_after[:2].max().item())
        untouched_w = float(w_after[2].item())
        new_slot_w = float(w_after[3].item())
        assert dup_old_max < 1e-4, f"Doublons B7 mal supprimés : {w_after.tolist()}"
        assert untouched_w > 0.999, f"Oubli BWT sur slot intact : {untouched_w}"
        assert abs(new_slot_w - 1.0) < 1e-6

    # 5) BPTT R=4 sans NaN avec `log_weights == -inf` (#15) + norme sphérique R=16
    grad_norms: dict[str, float] = {}
    max_sphere_err_r16 = 0.0
    b_grad = generate_episode_batch("train", "T1_id", batch_size=2, n_facts=16, base_seed=19)
    pad_grad = FactBatch(
        key_codes=torch.cat(
            [b_grad.base_facts.key_codes, b_grad.base_facts.key_codes[:, :2]], dim=1
        ),
        val_codes=torch.cat(
            [b_grad.base_facts.val_codes, b_grad.base_facts.val_codes[:, :2]], dim=1
        ),
        is_terminal=torch.cat(
            [b_grad.base_facts.is_terminal, b_grad.base_facts.is_terminal[:, :2]], dim=1
        ),
        valid_mask=torch.cat(
            [b_grad.base_facts.valid_mask, torch.zeros((2, 2), dtype=torch.bool)], dim=1
        ),
        tokens=torch.cat([b_grad.base_facts.tokens, b_grad.base_facts.tokens[:, :2]], dim=1),
    )
    for name, mdl in (("UCLMRawToken", m_raw), ("UCLMStructured", m_str)):
        mdl.train()
        mdl.zero_grad(set_to_none=True)
        mem1 = mdl.step_memory(mdl.init_memory(2, dev), pad_grad)
        mem2 = mdl.revise_memory(mem1, b_grad.base_facts)
        out_g = mdl.forward(
            b_grad.query_codes, b_grad.query_tokens, b_grad.candidate_codes, mem2, n_loops=4
        )
        p_t = out_g.probs.gather(1, b_grad.target_class.unsqueeze(1)).squeeze(1).clamp(min=_EPS)
        loss_g = -torch.log(p_t).mean()
        torch.autograd.backward(loss_g)
        sq_sum = 0.0
        for p_name, param in mdl.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"NaN/Inf gradient dans {name}.{p_name}"
                sq_sum += float(param.grad.pow(2).sum().item())
        gn = math.sqrt(sq_sum)
        assert gn > 0.0 and math.isfinite(gn), f"Norme gradient invalide pour {name}: {gn}"
        grad_norms[name] = round(gn, 6)
        mdl.zero_grad(set_to_none=True)

        with torch.no_grad():
            tr = mdl.trace_sphere_norms(
                b_grad.query_codes, b_grad.query_tokens, b_grad.candidate_codes, mem1, n_loops=16
            )
            max_sphere_err_r16 = max(max_sphere_err_r16, max(tr))
    assert max_sphere_err_r16 < 1e-5, f"Dérive de norme sphérique R=16 : {max_sphere_err_r16}"

    # 6) Preuve absolue zéro fuite structurée sur `UCLMRawToken`
    with torch.no_grad():
        zeroed_facts = FactBatch(
            key_codes=torch.zeros_like(b_grad.base_facts.key_codes),
            val_codes=torch.zeros_like(b_grad.base_facts.val_codes),
            is_terminal=torch.zeros_like(b_grad.base_facts.is_terminal),
            valid_mask=b_grad.base_facts.valid_mask,
            tokens=b_grad.base_facts.tokens,
        )
        m_a = m_raw.step_memory(m_raw.init_memory(2, dev), b_grad.base_facts)
        m_b = m_raw.step_memory(m_raw.init_memory(2, dev), zeroed_facts)
        o_a = m_raw.forward(
            b_grad.query_codes, b_grad.query_tokens, b_grad.candidate_codes, m_a, n_loops=4
        )
        o_b = m_raw.forward(
            torch.zeros_like(b_grad.query_codes),
            b_grad.query_tokens,
            b_grad.candidate_codes,
            m_b,
            n_loops=4,
        )
        raw_leak_diff = float((o_a.probs - o_b.probs).abs().max().item())
        assert raw_leak_diff == 0.0, (
            f"Fuite de champs structurés sur UCLMRawToken : {raw_leak_diff}"
        )

    # 7) Vérification scaling uniforme D4 des paramètres S in {36, 64, 144}
    d4_param_scaling: dict[str, dict[str, int]] = {}
    for s_val in (36, 64, 144):
        d4_param_scaling[f"S{s_val}"] = {
            "UCLMRawToken": count_trainable_params(UCLMModel(s_width=s_val, raw_tokens=True)),
            "UCLMStructured": count_trainable_params(UCLMModel(s_width=s_val, raw_tokens=False)),
            "LoopedCoreNoMem": count_trainable_params(LoopedCoreNoMem(s_width=s_val)),
            "NoLoopWithMem": count_trainable_params(NoLoopWithMem(s_width=s_val, raw_tokens=True)),
            "RoPE": count_trainable_params(RoPEUCLMBaseline(s_width=s_val, n_layers=2)),
            "MSGDN": count_trainable_params(MSGDNUCLMBaseline(s_width=s_val, n_layers=2)),
        }

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "gl128_max_err_kappa_le_256": gl_err_le_256,
        "gl128_max_err_kappa_le_1024": gl_err_le_1024,
        "gl128_min_grad_kappa": min_grad_k,
        "kraft_max_err": max_kraft_err,
        "stop_probs_max_err": max_stop_err,
        "min_prob_seen": min_prob_seen,
        "b4_max_cross_kernel": max_b4_cross,
        "valid_mask_pad_max_diff": max_pad_diff,
        "multislot_b7_old_max_weight": dup_old_max,
        "multislot_b7_untouched_weight": untouched_w,
        "multislot_b7_new_weight": new_slot_w,
        "bptt_r4_grad_norms_with_neg_inf_mask": grad_norms,
        "sphere_norm_max_err_r16": max_sphere_err_r16,
        "raw_token_structured_leak_diff": raw_leak_diff,
        "d4_iso_param_scaling": d4_param_scaling,
    }


# =============================================================================
# 5. Entraînement réel strictement équitable & arène cachée complète (Palier 1)
# =============================================================================


class _TrainableUCLMModel[StateT](UCLMProtocol[StateT], Protocol):
    """Sous-protocole typé pour l'entraînement unifié de tout modèle `C187`."""

    def train(self, mode: bool = True) -> nn.Module: ...

    def eval(self) -> nn.Module: ...

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]: ...


def train_uclm_model[StateT](
    name: str,
    model: _TrainableUCLMModel[StateT],
    n_steps: int,
    seed: int = 187,
    lr: float = 5e-3,
    batch_size: int = 10,
    train_loops: int = 4,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Entraîne un modèle sur le même flux `train` (`T1_id + T3_p2_vnm + T2_b7`, objectif `D5`).

    Garantit une stricte équité : même graines `train`, même optimiseur unique `AdamW`
    (zéro multiplicateur spécifique par paramètre), même règle de score propre `-log P(y*)`.
    """
    dev = torch.device("cpu") if device is None else device
    torch.manual_seed(seed)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps), eta_min=lr * 0.1)

    t0 = time.perf_counter()
    first_loss = 0.0
    last_loss = 0.0
    log_every = max(1, n_steps // 5)

    for step in range(n_steps):
        n_f = 16 if step < (n_steps // 3) else 32
        seed_base = seed * 10_000 + step * 23

        b1 = generate_episode_batch(
            "train", "T1_id", batch_size=batch_size, n_facts=n_f, base_seed=seed_base, device=dev
        )
        b3 = generate_episode_batch(
            "train",
            "T3_p2_vnm",
            batch_size=batch_size,
            n_facts=n_f,
            base_seed=seed_base + 1,
            device=dev,
        )

        # Co-entraînement `T1_id` + `T3_p2_vnm` dès le pas 0 (évite le collapse positif-seul)
        # + `T2_b7` 1 pas sur 3 (révision 1-shot & injection 1-shot)
        sub_losses: list[Tensor] = []
        for batch in (b1, b3):
            mem = model.step_memory(model.init_memory(batch.batch_size, dev), batch.base_facts)
            out = model.forward(
                batch.query_codes,
                batch.query_tokens,
                batch.candidate_codes,
                mem,
                n_loops=train_loops,
            )
            p_true = out.probs.gather(1, batch.target_class.unsqueeze(1)).squeeze(1).clamp(min=_EPS)
            sub_losses.append(-torch.log(p_true).mean())

        if step % 3 == 2:
            b2 = generate_episode_batch(
                "train",
                "T2_b7",
                batch_size=max(4, (batch_size // 2) * 2),
                n_facts=n_f,
                base_seed=seed_base + 2,
                device=dev,
            )
            assert b2.revision_facts is not None and b2.post_revision_target is not None
            mem2 = model.step_memory(model.init_memory(b2.batch_size, dev), b2.base_facts)
            mem2 = model.revise_memory(mem2, b2.revision_facts)
            out2 = model.forward(
                b2.query_codes,
                b2.query_tokens,
                b2.candidate_codes,
                mem2,
                n_loops=train_loops,
            )
            p_t2 = (
                out2.probs.gather(1, b2.post_revision_target.unsqueeze(1))
                .squeeze(1)
                .clamp(min=_EPS)
            )
            sub_losses.append(-torch.log(p_t2).mean())

        loss = sum(sub_losses[1:], sub_losses[0]) / float(len(sub_losses))
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        loss_val = float(loss.item())
        if step == 0:
            first_loss = loss_val
        last_loss = loss_val
        if step == 0 or (step + 1) % log_every == 0 or step == n_steps - 1:
            print(
                f"  [{name:24s}] step={step + 1:4d}/{n_steps} loss={loss_val:.4f} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    model.eval()
    return {
        "n_steps": float(n_steps),
        "train_time_s": round(time.perf_counter() - t0, 2),
        "first_loss": round(first_loss, 4),
        "final_loss": round(last_loss, 4),
    }


def _summarize_arena_line(name: str, params: int, report: ArenaEvalReport) -> str:
    """Formate une ligne de synthèse compacte pour le journal console."""
    r1_id = report.t1_id.by_r["R4"]
    r1_o = report.t1_ood.by_r
    t2_128 = report.t2_b7["N128"]
    t3 = report.t3_p2_vnm
    return (
        f"  {name:24s} | P={params:6d} | "
        f"ID_R4={r1_id['acc']:.3f} | "
        f"OOD R1={r1_o['R1']['acc']:.3f} R2={r1_o['R2']['acc']:.3f} "
        f"R4={r1_o['R4']['acc']:.3f} R8={r1_o['R8']['acc']:.3f}(vnm={r1_o['R8']['vnm_acc']:.3f},B4={r1_o['R8']['b4_pair_acc']:.3f}) | "
        f"T2_N128 post={t2_128['post_rev_comp_acc']:.3f} inj={t2_128['inject_1shot_comp_acc']:.3f} BWT={t2_128['bwt']:+.3f} | "
        f"T3 clean={t3['p2_clean_acc']:.3f} p2={t3['p2_noisy_acc']:.3f} "
        f"ask={t3['ask_rate_missing']:.3f} abst={t3['abstain_rate_ambiguous']:.3f} "
        f"VNM={t3['vnm_utility_mean']:+.3f} ECE={t3['ece']:.3f}"
    )


def _train_and_evaluate_one[StateT](
    name: str,
    model: _TrainableUCLMModel[StateT],
    n_params: int,
    is_raw_only: bool,
    n_steps: int,
    seed: int,
    n_t1: int,
    n_t2: int,
    n_t3: int,
    device: torch.device,
    gate_norms_fn: dict[str, float] | None = None,
    step0_audit: dict[str, object] | None = None,
) -> tuple[dict[str, object], ArenaEvalReport]:
    """Entraîne et évalue un modèle neuronal sur le même flux `train` et l'arène `test_hidden`."""
    print(
        f"\n--- {name} (params={n_params}, raw_only={is_raw_only}, steps={n_steps}) ---",
        flush=True,
    )
    tr_info = train_uclm_model(name, model, n_steps=n_steps, seed=seed, device=device)
    arena = evaluate_uclm_full_arena(
        model,
        split="test_hidden",
        n_t1=n_t1,
        n_t2=n_t2,
        n_t3=n_t3,
        loop_budgets=DEFAULT_LOOP_BUDGETS,
        capacities=DEFAULT_CAPACITIES,
        base_seed=0,
        device=device,
        utility=DEFAULT_VNM_UTILITY,
    )
    print(_summarize_arena_line(name, n_params, arena), flush=True)
    entry: dict[str, object] = {
        "params": n_params,
        "raw_tokens_only": is_raw_only,
        "train": tr_info,
        "arena_test_hidden": arena.to_dict(),
    }
    if gate_norms_fn is not None:
        entry["gate_norms_post_train"] = gate_norms_fn
    if step0_audit is not None:
        entry["step0_audit"] = step0_audit
    return entry, arena


def run_c187_experiment(
    s_width: int = 64,
    n_steps: int = 450,
    n_t1: int = 48,
    n_t2: int = 24,
    n_t3: int = 48,
    seed: int = 187,
    out_path: Path = RESULTS_OUT_PATH,
) -> dict[str, object]:
    """Exécute la preuve complète Palier 1 (`N0` + entraînement réel + évaluation aveugle cachée)."""
    t_start = time.perf_counter()
    dev = torch.device("cpu")

    print("=== 1/3 Vérification N0 (invariants mathématiques exacts) ===", flush=True)
    n0_report = verify_c187_n0_invariants(s_width=s_width)
    print(
        f"  N0 PASS ({n0_report['elapsed_s']}s) | "
        f"GL128<=256: {n0_report['gl128_max_err_kappa_le_256']:.2e} | "
        f"Kraft: {n0_report['kraft_max_err']:.2e} | "
        f"B4_cross: {n0_report['b4_max_cross_kernel']:.4f} | "
        f"raw_leak: {n0_report['raw_token_structured_leak_diff']:.1f}",
        flush=True,
    )

    print(
        "\n=== 2/3 Évaluation des références analytiques (Oracle / Random / Majority) ===",
        flush=True,
    )
    models_out: dict[str, dict[str, object]] = {}

    def _eval_ref[StateT](ref_name: str, ref_model: UCLMProtocol[StateT], raw_only: bool) -> None:
        arena = evaluate_uclm_full_arena(
            ref_model,
            split="test_hidden",
            n_t1=n_t1,
            n_t2=n_t2,
            n_t3=n_t3,
            loop_budgets=DEFAULT_LOOP_BUDGETS,
            capacities=DEFAULT_CAPACITIES,
            base_seed=0,
            device=dev,
            utility=DEFAULT_VNM_UTILITY,
        )
        print(_summarize_arena_line(ref_name, 0, arena), flush=True)
        models_out[ref_name] = {
            "params": 0,
            "raw_tokens_only": raw_only,
            "arena_test_hidden": arena.to_dict(),
        }

    _eval_ref("Oracle", OracleUCLMBaseline(), False)
    _eval_ref("Random", RandomMajorityUCLMBaseline(mode="random", seed=seed), True)
    _eval_ref("Majority", RandomMajorityUCLMBaseline(mode="majority", seed=seed), True)

    print(
        f"\n=== 3/3 Entraînement réel ({n_steps} pas, S={s_width}, seed={seed}) & éval aveugle `test_hidden` ===",
        flush=True,
    )

    # Instanciation reproductible de chaque modèle neuronal iso-paramètres
    torch.manual_seed(seed)
    uclm_raw = UCLMModel(s_width=s_width, raw_tokens=True, use_msgdn=True).to(dev)
    torch.manual_seed(seed)
    uclm_struct = UCLMModel(s_width=s_width, raw_tokens=False, use_msgdn=True).to(dev)
    torch.manual_seed(seed)
    uclm_struct_nomsgdn = UCLMModel(s_width=s_width, raw_tokens=False, use_msgdn=False).to(dev)
    torch.manual_seed(seed)
    loop_only = LoopedCoreNoMem(s_width=s_width).to(dev)
    torch.manual_seed(seed)
    mem_only = NoLoopWithMem(s_width=s_width, raw_tokens=True, use_msgdn=True).to(dev)
    torch.manual_seed(seed)
    rope_base = RoPEUCLMBaseline(s_width=s_width, n_layers=2).to(dev)
    torch.manual_seed(seed)
    msgdn_base = MSGDNUCLMBaseline(s_width=s_width, n_layers=2).to(dev)

    # Audit étape 0 (avant entraînement) obligatoire sur `UCLMRawToken` et `UCLMStructured` (`#12`)
    step0_reports: dict[str, dict[str, object]] = {}
    for s0_name, s0_mdl in (
        ("UCLMRawToken", uclm_raw),
        ("UCLMStructured", uclm_struct),
        ("UCLMStructured_no_msgdn", uclm_struct_nomsgdn),
    ):
        s0_mdl.eval()
        s0_arena = evaluate_uclm_full_arena(
            s0_mdl,
            split="test_hidden",
            n_t1=n_t1,
            n_t2=n_t2,
            n_t3=n_t3,
            loop_budgets=DEFAULT_LOOP_BUDGETS,
            capacities=DEFAULT_CAPACITIES,
            base_seed=0,
            device=dev,
            utility=DEFAULT_VNM_UTILITY,
        )
        print(
            _summarize_arena_line(f"{s0_name}@step0", count_trainable_params(s0_mdl), s0_arena),
            flush=True,
        )
        step0_reports[s0_name] = {
            "gate_norms_step0": s0_mdl.gate_norms(),
            "arena_test_hidden_step0": s0_arena.to_dict(),
        }

    # Boucle d'entraînement strictement identique + évaluation aveugle cachée
    e_raw, _ = _train_and_evaluate_one(
        "UCLMRawToken",
        uclm_raw,
        count_trainable_params(uclm_raw),
        True,
        n_steps,
        seed,
        n_t1,
        n_t2,
        n_t3,
        dev,
        step0_audit=step0_reports["UCLMRawToken"],
    )
    e_raw["gate_norms_post_train"] = uclm_raw.gate_norms()
    models_out["UCLMRawToken"] = e_raw

    e_mem, _ = _train_and_evaluate_one(
        "NoLoopWithMem",
        mem_only,
        count_trainable_params(mem_only),
        True,
        n_steps,
        seed,
        n_t1,
        n_t2,
        n_t3,
        dev,
    )
    e_mem["gate_norms_post_train"] = mem_only.core.gate_norms()
    models_out["NoLoopWithMem"] = e_mem

    e_loop, _ = _train_and_evaluate_one(
        "LoopedCoreNoMem",
        loop_only,
        count_trainable_params(loop_only),
        True,
        n_steps,
        seed,
        n_t1,
        n_t2,
        n_t3,
        dev,
    )
    models_out["LoopedCoreNoMem"] = e_loop

    e_rope, _ = _train_and_evaluate_one(
        "RoPE_iso",
        rope_base,
        count_trainable_params(rope_base),
        True,
        n_steps,
        seed,
        n_t1,
        n_t2,
        n_t3,
        dev,
    )
    models_out["RoPE_iso"] = e_rope

    e_msgdn, _ = _train_and_evaluate_one(
        "MSGDN_iso",
        msgdn_base,
        count_trainable_params(msgdn_base),
        True,
        n_steps,
        seed,
        n_t1,
        n_t2,
        n_t3,
        dev,
    )
    models_out["MSGDN_iso"] = e_msgdn

    s_steps = min(n_steps, 250)
    e_str, _ = _train_and_evaluate_one(
        "UCLMStructured",
        uclm_struct,
        count_trainable_params(uclm_struct),
        False,
        s_steps,
        seed,
        n_t1,
        n_t2,
        n_t3,
        dev,
        step0_audit=step0_reports["UCLMStructured"],
    )
    e_str["gate_norms_post_train"] = uclm_struct.gate_norms()
    models_out["UCLMStructured"] = e_str

    e_str_no, _ = _train_and_evaluate_one(
        "UCLMStructured_no_msgdn",
        uclm_struct_nomsgdn,
        count_trainable_params(uclm_struct_nomsgdn),
        False,
        s_steps,
        seed,
        n_t1,
        n_t2,
        n_t3,
        dev,
        step0_audit=step0_reports["UCLMStructured_no_msgdn"],
    )
    e_str_no["gate_norms_post_train"] = uclm_struct_nomsgdn.gate_norms()
    models_out["UCLMStructured_no_msgdn"] = e_str_no

    total_elapsed = round(time.perf_counter() - t_start, 2)
    payload: dict[str, object] = {
        "experiment_id": "C187_UCLM_P1",
        "command": (
            f"uv run --project oracle python -u oracle/c187_uclm.py "
            f"--s-width {s_width} --steps {n_steps} --n-t1 {n_t1} --n-t2 {n_t2} --n-t3 {n_t3} --seed {seed}"
        ),
        "config": {
            "s_width": s_width,
            "n_steps": n_steps,
            "n_t1_hidden": n_t1,
            "n_t2_hidden": n_t2,
            "n_t3_hidden": n_t3,
            "seed": seed,
            "loop_budgets": list(DEFAULT_LOOP_BUDGETS),
            "capacities": list(DEFAULT_CAPACITIES),
            "optimizer": "AdamW(lr=5e-3, wd=1e-4) + CosineAnnealingLR(eta_min=5e-4)",
            "budget_exhaustion_target": "ABSTAIN (E+1, exact Kraft=1)",
        },
        "total_elapsed_s": total_elapsed,
        "n0_invariants": n0_report,
        "models": models_out,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nRésultats complets enregistrés dans {out_path} ({total_elapsed:.1f}s)", flush=True)
    return payload


def main() -> None:
    """Point d'entrée CLI pour la vérification `N0` et l'expérience Palier 1 `C187`."""
    parser = argparse.ArgumentParser(
        description="C187 — UCLM-P1 (vérification N0 & expérience complète)"
    )
    parser.add_argument(
        "--n0-only", action="store_true", help="Exécute uniquement les invariants N0 (<10s)"
    )
    parser.add_argument(
        "--s-width", type=int, default=64, help="Largeur scalaire S = k^2 (défaut: 64)"
    )
    parser.add_argument(
        "--steps", type=int, default=450, help="Nombre de pas d'entraînement (défaut: 450)"
    )
    parser.add_argument(
        "--n-t1", type=int, default=48, help="Épisodes cachés T1_id / T1_ood (défaut: 48)"
    )
    parser.add_argument(
        "--n-t2", type=int, default=24, help="Épisodes cachés T2_b7 par capacité (défaut: 24)"
    )
    parser.add_argument(
        "--n-t3", type=int, default=48, help="Épisodes cachés T3_p2_vnm (défaut: 48)"
    )
    parser.add_argument(
        "--seed", type=int, default=187, help="Graine aléatoire globale (défaut: 187)"
    )
    parser.add_argument("--out", type=Path, default=RESULTS_OUT_PATH, help="Fichier JSON de sortie")
    args = parser.parse_args()

    if args.n0_only:
        rep = verify_c187_n0_invariants(s_width=args.s_width)
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
        return

    run_c187_experiment(
        s_width=args.s_width,
        n_steps=args.steps,
        n_t1=args.n_t1,
        n_t2=args.n_t2,
        n_t3=args.n_t3,
        seed=args.seed,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
