"""Architecture Phase 2B : `Looped Contracting Spinor-WY` (`D4`, 3 équations, 2 constantes).

Implémente exactement la spécification Rev 2 auditée (`reviews/phase2b_looped_spinor_wy_design.md`)
et les 4 points de vigilance MINOR (`reviews/phase2b_looped_spinor_wy_audit.md`) :
  - Équation (1) — Précession symplectique `SO(2)^{d_h/2}` en jauge co-rotative `R(-Phi_t)`
    devant le noyau `Householder-WY` (`oracle/householder_wy.py`) strictement inchangé.
  - Équation (2) — Contraction bouclée de Gilbert–Mann sur la variété compacte
    `M = (sqrt(4) * S^3)^{D/4}` (`eps = 1e-6` en `fp32` strict), température inverse bornée
    `tau_log.clamp(-2.0, 5.0)`, et contrat `forward_logits_and_hidden` compatible `TTT-FK`.
  - Équation (3) — Perte de point fixe `lambda_fp * MSE(h_tilde^(K), sg(h^(K-1)))` et Tension
    Gliale causale `tau_glia = relu(r_t - r_bar_{t-1})` (`r_bar_0 = r_0`, fenêtre `C = 64`).
  - Constantes sans dimension : `alpha_gilb = 0.5`, `lambda_fp = 0.05`.
  - 6 topologies exactes (`30.78M–31.76M`) : `A0_base_wy`, `A1_spinor_k1`, `A2_loop_k3`,
    `B1_light23`, `B2_pure0`, `C1_hybrid15_1` (+ sonde optionnelle `A2_loop_k2_bptt`).
  - Routage exact `FastMuonAdamW` (`w_omega`, `freq_log` -> `adam_gates` ; `logit_scale_log`,
    `q_norm`, `k_norm` -> `adam_nodecay` ; `q_proj/k_proj/v_proj/o_proj` -> `Muon`).
  - Diagnostics `W8A8` symétriques honnêtes séparant couches `Pi_M`, `w_o`, `ff_down` et attention.

Vérification N0 CPU (`< 10 s`) :
    uv run --project oracle python -u oracle/looped_spinor_wy.py --n0-only
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle.fast_optim import FastMuonAdamW, _batched_ns5, _MuonBucket
from oracle.householder_wy import (
    HouseholderWYConfig,
    HouseholderWYLM,
    _causal_conv1d_forward,
    _causal_conv1d_step,
    _init_identity_causal_conv,
    householder_wy,
    householder_wy_chunk_pytorch,
    householder_wy_sequential_ref,
    householder_wy_step_decode,
)

# ============================================================================
# 1. Constantes normatives & projection variété spineur compacte M
# ============================================================================
ALPHA_GILB: float = 0.5
LAMBDA_FP: float = 0.05
MANIFOLD_EPS: float = 1e-6
TAU_LOG_MIN: float = -2.0
TAU_LOG_MAX: float = 5.0
GLIAL_WINDOW: int = 64

TOPOLOGY_NAMES: tuple[str, ...] = (
    "A0_base_wy",
    "A1_spinor_k1",
    "A2_loop_k3",
    "B1_light23",
    "B2_pure0",
    "C1_hybrid15_1",
)

EXPECTED_TOPOLOGY_PARAMS: dict[str, int] = {
    "A0_base_wy": 31_319_232,
    "A1_spinor_k1": 31_344_897,
    "A2_loop_k3": 31_344_897,
    "B1_light23": 31_756_801,
    "B2_pure0": 30_783_105,
    "C1_hybrid15_1": 31_476_065,
}


def project_su2_manifold(u: Tensor, *, eps: float = MANIFOLD_EPS) -> Tensor:
    """Projette chaque quadruplet sur `sqrt(4) * S^3` avec `eps = 1e-6` en `fp32` strict.

    Garantit `||u_g||_2 <= 2.0`, `RMS(u) <= 1.0`, et un gradient borné même en `u_g = 0`
    (`||grad|| <= 1 / sqrt(eps) = 1e3`).
    """
    if u.shape[-1] % 4 != 0:
        raise ValueError(f"Dernière dimension non divisible par 4 : {u.shape[-1]}")
    orig_dtype = u.dtype
    u_f = u if u.dtype == torch.float64 else u.float()
    grouped = u_f.view(*u_f.shape[:-1], -1, 4)
    sq_norm = grouped.pow(2).sum(dim=-1, keepdim=True)
    denom = torch.sqrt(0.25 * sq_norm + eps)
    proj = (grouped / denom).view_as(u_f)
    return proj.to(orig_dtype)


def apply_so2_rotation(x: Tensor, phi: Tensor) -> Tensor:
    """Applique la rotation bloc-diagonale `R(phi) in SO(2)^{d_h/2}` sur la dernière dimension.

    Formes : `x [..., d_h]`, `phi [..., d_h // 2]` (diffusables).
    Conserve exactement la norme euclidienne par paire `2x2` (`R(-phi)` pour la jauge co-rotative).
    """
    if x.shape[-1] % 2 != 0:
        raise ValueError(f"d_h doit être pair pour SO(2), reçu {x.shape[-1]}")
    work_dtype = (
        torch.float64 if (x.dtype == torch.float64 or phi.dtype == torch.float64) else torch.float32
    )
    x_w = x.to(work_dtype)
    phi_w = phi.to(work_dtype)
    c = torch.cos(phi_w)
    s = torch.sin(phi_w)
    x_even = x_w[..., 0::2]
    x_odd = x_w[..., 1::2]
    y_even = x_even * c - x_odd * s
    y_odd = x_even * s + x_odd * c
    return torch.stack((y_even, y_odd), dim=-1).flatten(-2)


def compute_wrapped_phase(
    delta: Tensor,
    theta: Tensor,
    *,
    prev_phase: Tensor | None = None,
) -> Tensor:
    """Calcule la phase cumulée `Phi_{t,h,m} = theta_{h,m} * sum_{r<=t} delta_{r,h}` wrappée dans `[-pi, pi)`.

    Entrées : `delta [B, H, T]`, `theta [H, d_h // 2]`.
    En `T >= 65536` (hors `fp64`), accumule `cumsum` en `fp64` avant modulo `2*pi`.
    """
    if delta.dtype == torch.float64 or theta.dtype == torch.float64:
        c_th = torch.cumsum(delta.double(), dim=-1)
        phi = c_th.unsqueeze(-1) * theta.double().view(1, theta.shape[0], 1, theta.shape[1])
    elif delta.shape[-1] >= 65536:
        c_th = torch.cumsum(delta.double(), dim=-1)
        phi = (
            c_th.unsqueeze(-1) * theta.double().view(1, theta.shape[0], 1, theta.shape[1])
        ).float()
    else:
        c_th = torch.cumsum(delta.float(), dim=-1)
        phi = c_th.unsqueeze(-1) * theta.float().view(1, theta.shape[0], 1, theta.shape[1])
    if prev_phase is not None:
        phi = phi + prev_phase.to(phi.dtype).unsqueeze(2)
    two_pi = 2.0 * math.pi
    return torch.remainder(phi + math.pi, two_pi) - math.pi


def _causal_ema_trace(r: Tensor, *, window: int = GLIAL_WINDOW) -> Tensor:
    """Trace causale exacte `r_bar_0 = r_0`, `r_bar_t = (1 - 1/C)*r_bar_{t-1} + (1/C)*r_t` en `O(log T)`."""
    if r.ndim != 2:
        raise ValueError(f"r doit être [B, T], reçu {tuple(r.shape)}")
    seq_len = int(r.shape[1])
    if seq_len == 0:
        return r.clone()
    r_f = r.float()
    inv_c = 1.0 / float(max(1, window))
    a = torch.full_like(r_f, 1.0 - inv_c)
    a[:, 0] = 0.0
    b = r_f * inv_c
    b[:, 0] = r_f[:, 0]
    step = 1
    while step < seq_len:
        a_prev = a[:, :-step]
        b_prev = b[:, :-step]
        a_cur = a[:, step:]
        b_cur = b[:, step:]
        new_b = a_cur * b_prev + b_cur
        new_a = a_cur * a_prev
        a = torch.cat((a[:, :step], new_a), dim=1)
        b = torch.cat((b[:, :step], new_b), dim=1)
        step *= 2
    return b


def compute_glial_tension(r: Tensor, *, window: int = GLIAL_WINDOW) -> tuple[Tensor, Tensor]:
    """Retourne `(tau_glia, r_bar)` causaux avec `r_bar_0 = r_0` (`tau_glia[:, 0] == 0`)."""
    r_f = r.float()
    r_bar = _causal_ema_trace(r_f, window=window)
    if r_f.shape[1] == 0:
        return r_f.clone(), r_bar
    r_bar_prev = torch.cat((r_f[:, :1], r_bar[:, :-1]), dim=1)
    tau_glia = F.relu(r_f - r_bar_prev)
    return tau_glia, r_bar


def compute_binary_auroc(scores: Tensor, labels: Tensor) -> float:
    """Calcule l'AUROC exacte par statistique de Mann–Whitney (zéro dépendance externe)."""
    s = scores.detach().float().reshape(-1)
    y = labels.detach().float().reshape(-1) > 0.5
    n_pos = int(y.sum().item())
    n_neg = int(y.numel()) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = torch.argsort(s)
    ranks = torch.empty_like(s)
    ranks[order] = torch.arange(1, s.numel() + 1, device=s.device, dtype=torch.float32)
    # Correction des ex-æquo par rang moyen.
    s_sorted = s[order]
    n_tot = int(s_sorted.numel())
    if n_tot > 1:
        is_new = torch.ones(n_tot, device=s.device, dtype=torch.bool)
        is_new[1:] = s_sorted[1:] != s_sorted[:-1]
        starts = torch.nonzero(is_new, as_tuple=False).squeeze(-1)
        ends = torch.cat((starts[1:], torch.tensor([n_tot], device=s.device)))
        tie_mask = (ends - starts) > 1
        if bool(tie_mask.any().item()):
            for st, en in zip(starts[tie_mask].tolist(), ends[tie_mask].tolist(), strict=True):
                ranks[order[st:en]] = 0.5 * float(st + 1 + en)
    rank_sum_pos = float(ranks[y].sum().item())
    auc = (rank_sum_pos - 0.5 * float(n_pos * (n_pos + 1))) / float(n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def compute_glial_metrics(
    tau_fast: Tensor,
    tau_glia: Tensor,
    logits: Tensor,
    targets: Tensor,
    *,
    burn_in: int = GLIAL_WINDOW,
) -> dict[str, float]:
    """Compare Glial (`tau_fast`, `tau_glia`) au témoin entropie `H(p_t)` sur `t >= burn_in`."""
    seq_len = int(targets.shape[1])
    start = burn_in if seq_len > burn_in else 0
    logits_s = logits[:, start:].float()
    targets_s = targets[:, start:]
    probs = F.softmax(logits_s, dim=-1)
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
    pred = logits_s.argmax(dim=-1)
    is_err = (pred != targets_s).float()
    tf = tau_fast[:, start:].float()
    tg = tau_glia[:, start:].float()

    def _zscore(x: Tensor) -> Tensor:
        flat = x.reshape(-1)
        return (flat - flat.mean()) / flat.std().clamp_min(1e-6)

    combined = _zscore(entropy) + _zscore(tg)
    return {
        "burn_in": float(start),
        "n_tokens": float(targets_s.numel()),
        "err_rate": float(is_err.mean().item()),
        "auroc_entropy": compute_binary_auroc(entropy, is_err),
        "auroc_tau_fast": compute_binary_auroc(tf, is_err),
        "auroc_tau_glia": compute_binary_auroc(tg, is_err),
        "auroc_entropy_plus_glia": compute_binary_auroc(combined, is_err),
        "mean_tau_fast": float(tf.mean().item()),
        "mean_tau_glia": float(tg.mean().item()),
    }


def _apply_rope(x: Tensor, *, pos_offset: int = 0, base: float = 10000.0) -> Tensor:
    """Applique RoPE sur `x [B, H, T, d_h]` en conservant la norme."""
    seq_len = int(x.shape[2])
    d_h = int(x.shape[3])
    half = d_h // 2
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    inv_freq = torch.pow(
        base, -torch.arange(0, half, device=x.device, dtype=work_dtype) / float(half)
    )
    positions = torch.arange(pos_offset, pos_offset + seq_len, device=x.device, dtype=work_dtype)
    angles = positions[:, None] * inv_freq[None, :]  # [T, d_h//2]
    rotated = apply_so2_rotation(x.to(work_dtype), angles.view(1, 1, seq_len, half))
    return rotated.to(x.dtype)


# ============================================================================
# 2. Configuration & états de décodage O(1)
# ============================================================================
@dataclass(frozen=True)
class SpinorWYConfig:
    """Configuration complète `Looped Contracting Spinor-WY` (`D4`, Phase 2B)."""

    vocab_size: int = 8192
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 1344
    conv_kernel: int = 4
    chunk_size: int = 64
    use_triton: bool = True
    use_conv: bool = True
    beta_max: float = 2.0
    tie_weights: bool = True
    use_precession: bool = True
    n_iters: int = 1
    grad_steps: int = 1
    alpha_gilb: float = ALPHA_GILB
    lambda_fp: float = LAMBDA_FP
    manifold_eps: float = MANIFOLD_EPS
    tau_log_min: float = TAU_LOG_MIN
    tau_log_max: float = TAU_LOG_MAX
    attn_layer_indices: tuple[int, ...] = ()

    @property
    def d_head(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} non divisible par n_heads={self.n_heads}")
        return self.d_model // self.n_heads

    @property
    def d_model_valid(self) -> bool:
        return self.d_model % 4 == 0 and self.d_head % 2 == 0


@dataclass
class SpinorLayerDecodeState:
    """État `O(1)` complet d'une couche `SpinorWYLayer` (`S`, `conv`, `phi_phase`)."""

    s_mat: Tensor  # [B, H, d_h, d_h] fp32
    conv_q: Tensor | None  # [B, D, k-1]
    conv_k: Tensor | None  # [B, D, k-1]
    conv_v: Tensor | None  # [B, D, k-1]
    phi_phase: Tensor  # [B, H, d_h // 2] fp32

    def nbytes(self) -> int:
        """Retourne l'empreinte mémoire exacte en octets."""
        total = int(self.s_mat.numel() * self.s_mat.element_size())
        total += int(self.phi_phase.numel() * self.phi_phase.element_size())
        for t in (self.conv_q, self.conv_k, self.conv_v):
            if t is not None:
                total += int(t.numel() * t.element_size())
        return total


@dataclass
class AttentionDecodeState:
    """Cache KV de la couche attention diagnostique `C1_hybrid15_1`."""

    k_cache: Tensor  # [B, H, T_seen, d_h]
    v_cache: Tensor  # [B, H, T_seen, d_h]
    pos_offset: int

    def nbytes(self) -> int:
        """Retourne l'empreinte mémoire exacte en octets."""
        return int(
            self.k_cache.numel() * self.k_cache.element_size()
            + self.v_cache.numel() * self.v_cache.element_size()
        )


LayerState = SpinorLayerDecodeState | AttentionDecodeState


@dataclass
class LoopDecodeState:
    """Banc d'états `O(1)` sur `K x L` emplacements + trace Gliale causale."""

    iter_states: list[list[LayerState]]
    r_bar: Tensor | None  # [B] fp32
    max_active_k: int

    def nbytes(self) -> int:
        """Retourne l'empreinte totale en octets de tous les états de décodage."""
        total = 0
        for layer_list in self.iter_states:
            for st in layer_list:
                total += st.nbytes()
        if self.r_bar is not None:
            total += self.r_bar.numel() * self.r_bar.element_size()
        return total


@dataclass
class LoopForwardOutput:
    """Sortie structurée de `SpinorWYLM.forward_loop` (inclut `fp_loss` et Tension Gliale)."""

    logits: Tensor
    hidden: Tensor
    fp_loss: Tensor
    tau_fast: Tensor
    tau_glia: Tensor
    r_bar: Tensor
    all_h: tuple[Tensor, ...] = ()
    all_r: tuple[Tensor, ...] = ()


# ============================================================================
# 3. Couches `SpinorWYLayer`, `SpinorWYBlock` & `SpinorAttentionBlock` (`C1`)
# ============================================================================
class SpinorWYLayer(nn.Module):
    """Couche `Householder-WY` avec précession `SO(2)^{d_h/2}` co-rotative et porte `tanh`."""

    def __init__(self, cfg: SpinorWYConfig) -> None:
        super().__init__()
        if not cfg.d_model_valid:
            raise ValueError(
                f"Exige d_model % 4 == 0 et d_head % 2 == 0, reçu d_model={cfg.d_model}, d_head={cfg.d_head}"
            )
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.half_d = cfg.d_head // 2
        self.use_conv = cfg.use_conv
        self.conv_kernel = cfg.conv_kernel
        self.use_precession = cfg.use_precession

        # Projections 2D -> Muon.
        self.w_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_z = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        # Portes scalaires -> adam_gates (0.5 * lr_adam, wd=0.0).
        self.w_beta = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
        self.w_gamma = nn.Linear(cfg.d_model, cfg.n_heads, bias=False)
        self.a_log = nn.Parameter(torch.zeros(cfg.n_heads))
        dt_targets = torch.logspace(math.log10(0.002), math.log10(0.15), steps=cfg.n_heads)
        self.dt_bias = nn.Parameter(torch.log(torch.expm1(dt_targets)))

        if cfg.use_precession:
            self.w_omega: nn.Linear | None = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
            rope_freq = torch.pow(
                10000.0,
                -2.0 * torch.arange(0, self.half_d, dtype=torch.float32) / float(cfg.d_head),
            )
            self.freq_log: nn.Parameter | None = nn.Parameter(
                torch.log(rope_freq).unsqueeze(0).repeat(cfg.n_heads, 1).contiguous()
            )
        else:
            self.w_omega = None
            self.freq_log = None

        if cfg.use_conv:
            self.conv_q: nn.Conv1d | None = nn.Conv1d(
                cfg.d_model, cfg.d_model, cfg.conv_kernel, groups=cfg.d_model, bias=False
            )
            self.conv_k: nn.Conv1d | None = nn.Conv1d(
                cfg.d_model, cfg.d_model, cfg.conv_kernel, groups=cfg.d_model, bias=False
            )
            self.conv_v: nn.Conv1d | None = nn.Conv1d(
                cfg.d_model, cfg.d_model, cfg.conv_kernel, groups=cfg.d_model, bias=False
            )
        else:
            self.conv_q = None
            self.conv_k = None
            self.conv_v = None

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        std_in = 0.02
        std_out = 0.02 / math.sqrt(2.0 * float(max(1, self.cfg.n_layers)))
        for lin in (self.w_q, self.w_k, self.w_v, self.w_z):
            nn.init.normal_(lin.weight, std=std_in)
        nn.init.normal_(self.w_o.weight, std=std_out)

        nn.init.normal_(self.w_beta.weight, std=0.01)
        nn.init.constant_(self.w_beta.bias, -1.1)
        nn.init.normal_(self.w_gamma.weight, std=0.01)

        if self.w_omega is not None:
            # Variance d'entrée 0.25^2 invariante en D (D4).
            nn.init.normal_(
                self.w_omega.weight, mean=0.0, std=0.25 / math.sqrt(float(self.d_model))
            )
            nn.init.zeros_(self.w_omega.bias)

        if self.conv_q is not None:
            _init_identity_causal_conv(self.conv_q)
        if self.conv_k is not None:
            _init_identity_causal_conv(self.conv_k)
        if self.conv_v is not None:
            _init_identity_causal_conv(self.conv_v)

    def _larmor_theta(self, dtype: torch.dtype) -> Tensor:
        """Retourne `theta_{h,m} = pi * tanh(exp(freq_log) / pi) in (0, pi)`."""
        assert self.freq_log is not None
        fl = self.freq_log.double() if dtype == torch.float64 else self.freq_log.float()
        return math.pi * torch.tanh(torch.exp(fl) / math.pi)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> SpinorLayerDecodeState:
        """Alloue un état `O(1)` vierge (`S`, `conv`, `phi_phase`)."""
        state_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        s_mat = torch.zeros(
            (batch_size, self.n_heads, self.d_head, self.d_head), device=device, dtype=state_dtype
        )
        phi_phase = torch.zeros(
            (batch_size, self.n_heads, self.half_d), device=device, dtype=state_dtype
        )
        if self.use_conv:
            km1 = self.conv_kernel - 1
            cq = torch.zeros((batch_size, self.d_model, km1), device=device, dtype=dtype)
            ck = torch.zeros((batch_size, self.d_model, km1), device=device, dtype=dtype)
            cv = torch.zeros((batch_size, self.d_model, km1), device=device, dtype=dtype)
            return SpinorLayerDecodeState(
                s_mat=s_mat, conv_q=cq, conv_k=ck, conv_v=cv, phi_phase=phi_phase
            )
        return SpinorLayerDecodeState(
            s_mat=s_mat, conv_q=None, conv_k=None, conv_v=None, phi_phase=phi_phase
        )

    def _quantized_norm_compensated_beta(
        self, k_rot: Tensor, beta_raw: Tensor, target_dtype: torch.dtype
    ) -> tuple[Tensor, Tensor]:
        """Cast `k_rot` vers `target_dtype` puis compense exactement `||k_hat||_2^2` en `fp32/fp64`."""
        k_hat = k_rot.to(target_dtype)
        work_dtype = torch.float64 if target_dtype == torch.float64 else torch.float32
        k_sq = k_hat.to(work_dtype).pow(2).sum(dim=-1).detach().clamp_min(1e-6)
        beta_eff = beta_raw.to(work_dtype) / k_sq
        return k_hat, beta_eff

    def forward(
        self,
        x: Tensor,
        s0: Tensor | None = None,
        *,
        hook_wo_in: Callable[[Tensor], Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Passe avant parallèle `[B, T, D] -> (out [B, T, D], s_final)` via noyau `Householder-WY`."""
        bsz, seq_len, _ = x.shape
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32

        q_raw = self.w_q(x)
        k_raw = self.w_k(x)
        v_raw = self.w_v(x)
        z_gate = self.w_z(x)

        if self.conv_q is not None and self.conv_k is not None and self.conv_v is not None:
            q_raw = _causal_conv1d_forward(q_raw, self.conv_q)
            k_raw = _causal_conv1d_forward(k_raw, self.conv_k)
            v_raw = _causal_conv1d_forward(v_raw, self.conv_v)

        v_act = F.silu(v_raw)

        q_h = F.normalize(
            q_raw.view(bsz, seq_len, self.n_heads, self.d_head).to(work_dtype),
            p=2.0,
            dim=-1,
            eps=1e-6,
        ).transpose(1, 2)
        k_h = F.normalize(
            k_raw.view(bsz, seq_len, self.n_heads, self.d_head).to(work_dtype),
            p=2.0,
            dim=-1,
            eps=1e-6,
        ).transpose(1, 2)
        v_h = v_act.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        beta_raw = self.cfg.beta_max * torch.sigmoid(self.w_beta(x).to(work_dtype)).transpose(1, 2)
        g_h = (
            -torch.exp(self.a_log.to(work_dtype))
            * F.softplus(self.w_gamma(x).to(work_dtype) + self.dt_bias.to(work_dtype))
        ).transpose(1, 2)

        if self.use_precession and self.w_omega is not None and self.freq_log is not None:
            delta = torch.tanh(self.w_omega(x).to(work_dtype)).transpose(1, 2)  # [B, H, T]
            theta = self._larmor_theta(work_dtype)
            phi = compute_wrapped_phase(delta, theta)  # [B, H, T, d_h//2]
            q_rot = apply_so2_rotation(q_h, -phi)
            k_rot = apply_so2_rotation(k_h, -phi)
        else:
            q_rot = q_h
            k_rot = k_h

        # Cast vers le dtype exact du noyau Triton/FLA AVANT la compensation de norme beta_eff
        # (évite que beta_eff ne compense ||k_fp32||^2 == 1.0 sous autocast bf16).
        fla_dtype = (
            torch.bfloat16
            if (self.cfg.use_triton and x.is_cuda and x.dtype != torch.float64)
            else x.dtype
        )
        q_hat = q_rot.to(fla_dtype)
        k_hat, b_eff = self._quantized_norm_compensated_beta(k_rot, beta_raw, fla_dtype)
        v_fla = v_h.to(fla_dtype) if v_h.dtype != fla_dtype else v_h

        y_h, s_final = householder_wy(
            q_hat,
            k_hat,
            v_fla,
            b_eff,
            g_h,
            s0=s0,
            chunk_size=self.cfg.chunk_size,
            use_triton=self.cfg.use_triton,
        )

        # Projection compacte sur M puis gating borné tanh(z) (|a_i| <= 2.0 exact).
        y_flat = y_h.transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        y_man = project_su2_manifold(y_flat, eps=self.cfg.manifold_eps)
        wo_in = y_man * torch.tanh(z_gate.to(y_man.dtype))
        if hook_wo_in is not None:
            wo_in = hook_wo_in(wo_in)
        if wo_in.dtype != self.w_o.weight.dtype and not (
            x.is_cuda and torch.is_autocast_enabled("cuda")
        ):
            wo_in = wo_in.to(self.w_o.weight.dtype)
        out: Tensor = self.w_o(wo_in)
        return out, s_final

    def step_decode(
        self, x_1: Tensor, state: SpinorLayerDecodeState
    ) -> tuple[Tensor, SpinorLayerDecodeState]:
        """Pas incrémental `O(1)` VRAM strictement équivalent à `forward`."""
        bsz = x_1.shape[0]
        work_dtype = torch.float64 if x_1.dtype == torch.float64 else torch.float32

        q_raw = self.w_q(x_1)
        k_raw = self.w_k(x_1)
        v_raw = self.w_v(x_1)
        z_gate = self.w_z(x_1)

        cq, ck, cv = state.conv_q, state.conv_k, state.conv_v
        if self.conv_q is not None and self.conv_k is not None and self.conv_v is not None:
            assert cq is not None and ck is not None and cv is not None
            q_raw, cq = _causal_conv1d_step(q_raw, self.conv_q, cq)
            k_raw, ck = _causal_conv1d_step(k_raw, self.conv_k, ck)
            v_raw, cv = _causal_conv1d_step(v_raw, self.conv_v, cv)

        v_act = F.silu(v_raw)
        q_h = F.normalize(
            q_raw.view(bsz, self.n_heads, self.d_head).to(work_dtype), p=2.0, dim=-1, eps=1e-6
        )
        k_h = F.normalize(
            k_raw.view(bsz, self.n_heads, self.d_head).to(work_dtype), p=2.0, dim=-1, eps=1e-6
        )
        v_h = v_act.view(bsz, self.n_heads, self.d_head)

        beta_raw = self.cfg.beta_max * torch.sigmoid(self.w_beta(x_1).to(work_dtype))
        g_tok = -torch.exp(self.a_log.to(work_dtype)) * F.softplus(
            self.w_gamma(x_1).to(work_dtype) + self.dt_bias.to(work_dtype)
        )

        if self.use_precession and self.w_omega is not None and self.freq_log is not None:
            delta = torch.tanh(self.w_omega(x_1).to(work_dtype))  # [B, H]
            theta = self._larmor_theta(work_dtype)  # [H, d_h//2]
            omega_t = delta.unsqueeze(-1) * theta.unsqueeze(0)
            two_pi = 2.0 * math.pi
            phi_next = (
                torch.remainder(state.phi_phase.to(work_dtype) + omega_t + math.pi, two_pi)
                - math.pi
            )
            q_rot = apply_so2_rotation(q_h, -phi_next)
            k_rot = apply_so2_rotation(k_h, -phi_next)
        else:
            phi_next = state.phi_phase
            q_rot = q_h
            k_rot = k_h

        q_hat = q_rot.to(x_1.dtype)
        k_hat, b_eff = self._quantized_norm_compensated_beta(k_rot, beta_raw, x_1.dtype)

        y_h, s_next = householder_wy_step_decode(q_hat, k_hat, v_h, b_eff, g_tok, state.s_mat)
        y_flat = y_h.reshape(bsz, self.d_model)
        y_man = project_su2_manifold(y_flat, eps=self.cfg.manifold_eps)
        out: Tensor = self.w_o(y_man * torch.tanh(z_gate))
        return out, SpinorLayerDecodeState(
            s_mat=s_next,
            conv_q=cq,
            conv_k=ck,
            conv_v=cv,
            phi_phase=phi_next.to(state.phi_phase.dtype),
        )


class SpinorWYBlock(nn.Module):
    """Bloc résiduel `Pi_M -> SpinorWYLayer -> (+ Pi_M -> SwiGLU si d_ff > 0)`."""

    def __init__(self, cfg: SpinorWYConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wy = SpinorWYLayer(cfg)
        self.has_mlp = cfg.d_ff > 0
        if self.has_mlp:
            self.ff_gate: nn.Linear | None = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.ff_up: nn.Linear | None = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.ff_down: nn.Linear | None = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
            std_out = 0.02 / math.sqrt(2.0 * float(max(1, cfg.n_layers)))
            nn.init.normal_(self.ff_gate.weight, std=0.02)
            nn.init.normal_(self.ff_up.weight, std=0.02)
            nn.init.normal_(self.ff_down.weight, std=std_out)
        else:
            self.ff_gate = None
            self.ff_up = None
            self.ff_down = None

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> SpinorLayerDecodeState:
        """Alloue un état `O(1)` vierge."""
        return self.wy.init_state(batch_size, device, dtype)

    def forward(self, x: Tensor, s0: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Passe avant parallèle `[B, T, D] -> (out, s_final)`."""
        h1 = project_su2_manifold(x, eps=self.cfg.manifold_eps)
        wy_out, s_final = self.wy(h1, s0=s0)
        x = x + wy_out
        if self.ff_gate is not None and self.ff_up is not None and self.ff_down is not None:
            h2 = project_su2_manifold(x, eps=self.cfg.manifold_eps)
            x = x + self.ff_down(F.silu(self.ff_gate(h2)) * self.ff_up(h2))
        return x, s_final

    def step_decode(
        self, x_1: Tensor, state: SpinorLayerDecodeState
    ) -> tuple[Tensor, SpinorLayerDecodeState]:
        """Pas incrémental `O(1)` VRAM sur `[B, D]`."""
        h1 = project_su2_manifold(x_1, eps=self.cfg.manifold_eps)
        wy_out, next_state = self.wy.step_decode(h1, state)
        x_1 = x_1 + wy_out
        if self.ff_gate is not None and self.ff_up is not None and self.ff_down is not None:
            h2 = project_su2_manifold(x_1, eps=self.cfg.manifold_eps)
            x_1 = x_1 + self.ff_down(F.silu(self.ff_gate(h2)) * self.ff_up(h2))
        return x_1, next_state


class SpinorAttentionBlock(nn.Module):
    """Couche attention causale RoPE + QK-Norm pour le contrôle diagnostique `C1_hybrid15_1`."""

    def __init__(self, cfg: SpinorWYConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.d_model = cfg.d_model

        # Projections 2D -> Muon.
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # QK-Norm -> adam_nodecay.
        self.q_norm = nn.RMSNorm(cfg.d_head)
        self.k_norm = nn.RMSNorm(cfg.d_head)

        std_out = 0.02 / math.sqrt(2.0 * float(max(1, cfg.n_layers)))
        for lin in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.normal_(lin.weight, std=0.02)
        nn.init.normal_(self.o_proj.weight, std=std_out)

        self.has_mlp = cfg.d_ff > 0
        if self.has_mlp:
            self.ff_gate: nn.Linear | None = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.ff_up: nn.Linear | None = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.ff_down: nn.Linear | None = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
            nn.init.normal_(self.ff_gate.weight, std=0.02)
            nn.init.normal_(self.ff_up.weight, std=0.02)
            nn.init.normal_(self.ff_down.weight, std=std_out)
        else:
            self.ff_gate = None
            self.ff_up = None
            self.ff_down = None

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> AttentionDecodeState:
        """Alloue un cache KV vide."""
        empty_k = torch.empty(
            (batch_size, self.n_heads, 0, self.d_head), device=device, dtype=dtype
        )
        empty_v = torch.empty(
            (batch_size, self.n_heads, 0, self.d_head), device=device, dtype=dtype
        )
        return AttentionDecodeState(k_cache=empty_k, v_cache=empty_v, pos_offset=0)

    def forward(self, x: Tensor) -> Tensor:
        """Passe avant causale FlashAttention-2 (`F.scaled_dot_product_attention`)."""
        bsz, seq_len, _ = x.shape
        h1 = project_su2_manifold(x, eps=self.cfg.manifold_eps)
        q_raw = self.q_proj(h1).view(bsz, seq_len, self.n_heads, self.d_head)
        k_raw = self.k_proj(h1).view(bsz, seq_len, self.n_heads, self.d_head)
        q = F.rms_norm(
            q_raw, (self.d_head,), self.q_norm.weight.to(q_raw.dtype), self.q_norm.eps
        ).transpose(1, 2)
        k = F.rms_norm(
            k_raw, (self.d_head,), self.k_norm.weight.to(k_raw.dtype), self.k_norm.eps
        ).transpose(1, 2)
        v = self.v_proj(h1).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        q = _apply_rope(q, pos_offset=0).to(v.dtype)
        k = _apply_rope(k, pos_offset=0).to(v.dtype)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(y.transpose(1, 2).reshape(bsz, seq_len, self.d_model))
        if self.ff_gate is not None and self.ff_up is not None and self.ff_down is not None:
            h2 = project_su2_manifold(x, eps=self.cfg.manifold_eps)
            x = x + self.ff_down(F.silu(self.ff_gate(h2)) * self.ff_up(h2))
        return x

    def step_decode(
        self, x_1: Tensor, state: AttentionDecodeState
    ) -> tuple[Tensor, AttentionDecodeState]:
        """Pas incrémental avec cache KV complet (diagnostic `C1_hybrid15_1`)."""
        bsz = x_1.shape[0]
        h1 = project_su2_manifold(x_1, eps=self.cfg.manifold_eps)
        q_raw = self.q_proj(h1).view(bsz, 1, self.n_heads, self.d_head)
        k_raw = self.k_proj(h1).view(bsz, 1, self.n_heads, self.d_head)
        q = F.rms_norm(
            q_raw, (self.d_head,), self.q_norm.weight.to(q_raw.dtype), self.q_norm.eps
        ).transpose(1, 2)
        k = F.rms_norm(
            k_raw, (self.d_head,), self.k_norm.weight.to(k_raw.dtype), self.k_norm.eps
        ).transpose(1, 2)
        v = self.v_proj(h1).view(bsz, 1, self.n_heads, self.d_head).transpose(1, 2)
        q = _apply_rope(q, pos_offset=state.pos_offset).to(v.dtype)
        k = _apply_rope(k, pos_offset=state.pos_offset).to(v.dtype)
        k_all = torch.cat((state.k_cache.to(k.dtype), k), dim=2)
        v_all = torch.cat((state.v_cache.to(v.dtype), v), dim=2)
        y = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
        x_1 = x_1 + self.o_proj(y.transpose(1, 2).reshape(bsz, self.d_model))
        if self.ff_gate is not None and self.ff_up is not None and self.ff_down is not None:
            h2 = project_su2_manifold(x_1, eps=self.cfg.manifold_eps)
            x_1 = x_1 + self.ff_down(F.silu(self.ff_gate(h2)) * self.ff_up(h2))
        return x_1, AttentionDecodeState(
            k_cache=k_all, v_cache=v_all, pos_offset=state.pos_offset + 1
        )


# ============================================================================
# 4. Modèle `SpinorWYLM` (boucle contractante de Gilbert–Mann, `TTT-FK`, Glial)
# ============================================================================
class SpinorWYLM(nn.Module):
    """Modèle de langage `Looped Contracting Spinor-WY` (`D4`, `Kraft = 1`, état `O(1)`)."""

    def __init__(self, cfg: SpinorWYConfig) -> None:
        super().__init__()
        if cfg.n_iters < 1:
            raise ValueError(f"n_iters doit être >= 1, reçu {cfg.n_iters}")
        if cfg.grad_steps < 1:
            raise ValueError(f"grad_steps doit être >= 1, reçu {cfg.grad_steps}")
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        attn_set = set(cfg.attn_layer_indices)
        blocks: list[nn.Module] = []
        for idx in range(cfg.n_layers):
            if idx in attn_set:
                blocks.append(SpinorAttentionBlock(cfg))
            else:
                blocks.append(SpinorWYBlock(cfg))
        self.blocks = nn.ModuleList(blocks)
        self.logit_scale_log = nn.Parameter(torch.zeros(()))
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        if cfg.tie_weights:
            self.head.weight = self.emb.weight
        else:
            nn.init.normal_(self.head.weight, std=0.02)

    def num_parameters(self) -> int:
        """Retourne le nombre exact de paramètres entraînables."""
        return sum(p.numel() for p in self.parameters())

    def logit_scale(self) -> Tensor:
        """Retourne `s_logit = exp(clamp(tau_log, -2.0, 5.0)) in [0.135, 148.4]`."""
        return torch.exp(
            self.logit_scale_log.float().clamp(self.cfg.tau_log_min, self.cfg.tau_log_max)
        )

    def emb_rms(self) -> float:
        """Retourne la norme RMS courante de `emb.weight` (suivi anti-dérive de jauge)."""
        return float(self.emb.weight.detach().float().pow(2).mean().sqrt().item())

    def core_step(self, h_in: Tensor) -> Tensor:
        """Applique une passe du cœur partagé `Core_theta` (`[B, T, D] -> [B, T, D]`, compilable)."""
        h = h_in
        for blk in self.blocks:
            if isinstance(blk, SpinorWYBlock):
                h, _ = blk(h)
            elif isinstance(blk, SpinorAttentionBlock):
                h = blk(h)
            else:
                raise TypeError(f"Bloc inattendu : {type(blk)!r}")
        return h

    def _run_loop_hidden(
        self,
        token_ids: Tensor,
        *,
        n_iters: int | None = None,
        grad_steps: int | None = None,
        core_fn: Callable[[Tensor], Tensor] | None = None,
        h_prev_hook: Callable[[int, Tensor], Tensor] | None = None,
        return_all_iters: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, tuple[Tensor, ...], tuple[Tensor, ...]]:
        """Exécute la boucle contractante `k = 1..K` sans aucune rétention de graphe sur `no_grad`."""
        k_total = self.cfg.n_iters if n_iters is None else n_iters
        if k_total < 1:
            raise ValueError(f"n_iters doit être >= 1, reçu {k_total}")
        g_steps = self.cfg.grad_steps if grad_steps is None else grad_steps
        g_steps = max(1, min(k_total, g_steps))
        fn = self.core_step if core_fn is None else core_fn
        alpha = self.cfg.alpha_gilb
        eps = self.cfg.manifold_eps
        no_grad_cutoff = k_total - g_steps  # k <= no_grad_cutoff : 0 graphe retenu

        h0_live = project_su2_manifold(self.emb(token_ids), eps=eps)
        h_prev = h0_live
        h_tilde = h0_live
        h_cur = h0_live
        all_h: list[Tensor] = []
        all_r: list[Tensor] = []
        sqrt_d = math.sqrt(float(self.cfg.d_model))

        for k in range(1, k_total + 1):
            use_grad = k > no_grad_cutoff and torch.is_grad_enabled()
            if k > 1 and h_prev_hook is not None:
                h_prev = h_prev_hook(k, h_prev)

            if use_grad:
                # À k > no_grad_cutoff, h0_live reste connecté à emb.weight même si h_prev est détaché.
                h_in = h0_live if k == 1 else project_su2_manifold(h_prev + h0_live, eps=eps)
                h_tilde = project_su2_manifold(fn(h_in), eps=eps)
                if k == 1:
                    h_cur = h_tilde
                else:
                    h_cur = project_su2_manifold((1.0 - alpha) * h_prev + alpha * h_tilde, eps=eps)
            else:
                with torch.no_grad():
                    h0_ng = h0_live.detach()
                    hp_ng = h_prev.detach()
                    h_in_ng = h0_ng if k == 1 else project_su2_manifold(hp_ng + h0_ng, eps=eps)
                    h_tilde = project_su2_manifold(fn(h_in_ng), eps=eps).detach()
                    if k == 1:
                        h_cur = h_tilde
                    else:
                        h_cur = project_su2_manifold(
                            (1.0 - alpha) * hp_ng + alpha * h_tilde, eps=eps
                        ).detach()

            if return_all_iters:
                r_k = (h_tilde.float() - h_prev.detach().float()).norm(dim=-1) / sqrt_d
                all_h.append(h_cur)
                all_r.append(r_k)

            if k < k_total:
                h_prev = h_cur if use_grad else h_cur.detach()

        return h_cur, h_tilde, h_prev, tuple(all_h), tuple(all_r)

    def forward_loop(
        self,
        token_ids: Tensor,
        *,
        n_iters: int | None = None,
        grad_steps: int | None = None,
        core_fn: Callable[[Tensor], Tensor] | None = None,
        h_prev_hook: Callable[[int, Tensor], Tensor] | None = None,
        return_all_iters: bool = False,
        compute_logits: bool = True,
    ) -> LoopForwardOutput:
        """Passe avant complète retournant logits, `hidden`, `fp_loss` et Tension Gliale causale."""
        h_cur, h_tilde, h_prev, all_h, all_r = self._run_loop_hidden(
            token_ids,
            n_iters=n_iters,
            grad_steps=grad_steps,
            core_fn=core_fn,
            h_prev_hook=h_prev_hook,
            return_all_iters=return_all_iters,
        )
        diff = h_tilde.float() - h_prev.detach().float()
        fp_loss = diff.pow(2).sum(dim=-1).mean() / float(self.cfg.d_model)
        tau_fast = diff.detach().norm(dim=-1) / math.sqrt(float(self.cfg.d_model))
        tau_glia, r_bar = compute_glial_tension(tau_fast, window=GLIAL_WINDOW)
        if compute_logits:
            s_logit = self.logit_scale().to(h_cur.dtype)
            logits = s_logit * self.head(h_cur)
        else:
            logits = h_cur.new_empty((token_ids.shape[0], token_ids.shape[1], 0))
        return LoopForwardOutput(
            logits=logits,
            hidden=h_cur,
            fp_loss=fp_loss,
            tau_fast=tau_fast,
            tau_glia=tau_glia,
            r_bar=r_bar,
            all_h=all_h,
            all_r=all_r,
        )

    def forward_hidden(self, token_ids: Tensor, *, n_iters: int | None = None) -> Tensor:
        """Retourne uniquement `h^{(K)}` (`[B, T, D]`) sans matmul `head`."""
        h_cur, _, _, _, _ = self._run_loop_hidden(token_ids, n_iters=n_iters)
        return h_cur

    def forward_logits_and_hidden(
        self, token_ids: Tensor, *, n_iters: int | None = None
    ) -> tuple[Tensor, Tensor]:
        """Contrat exact `TTT-FK` : retourne `(s_logit * head(h^{(K)}), h^{(K)})`."""
        h_cur, _, _, _, _ = self._run_loop_hidden(token_ids, n_iters=n_iters)
        s_logit = self.logit_scale().to(h_cur.dtype)
        logits = s_logit * self.head(h_cur)
        return logits, h_cur

    def forward(self, token_ids: Tensor, *, n_iters: int | None = None) -> Tensor:
        """Passe avant standard retournant `logits [B, T, V]`."""
        logits, _ = self.forward_logits_and_hidden(token_ids, n_iters=n_iters)
        return logits

    def scaled_head_weight(self) -> Tensor:
        """Retourne `s_logit * head.weight` pour `chunked CE` exacte."""
        s_logit = self.logit_scale().to(self.head.weight.dtype)
        return self.head.weight * s_logit

    def init_decode_states(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        n_iters: int | None = None,
    ) -> LoopDecodeState:
        """Alloue `K x L` états de décodage (strictement `O(1)` en `T` hors `C1`)."""
        k_total = self.cfg.n_iters if n_iters is None else n_iters
        iter_states: list[list[LayerState]] = []
        for _ in range(k_total):
            layer_list: list[LayerState] = []
            for blk in self.blocks:
                assert isinstance(blk, (SpinorWYBlock, SpinorAttentionBlock))
                layer_list.append(blk.init_state(batch_size, device, dtype))
            iter_states.append(layer_list)
        return LoopDecodeState(iter_states=iter_states, r_bar=None, max_active_k=k_total)

    def _core_step_decode(
        self, h_in: Tensor, states: list[LayerState]
    ) -> tuple[Tensor, list[LayerState]]:
        """Exécute un pas incrémental `O(1)` sur l'ensemble des blocs d'une itération `k`."""
        h = h_in
        next_states: list[LayerState] = []
        for idx, blk in enumerate(self.blocks):
            st = states[idx]
            if isinstance(blk, SpinorWYBlock):
                assert isinstance(st, SpinorLayerDecodeState)
                h, st_wy_next = blk.step_decode(h, st)
                next_states.append(st_wy_next)
            elif isinstance(blk, SpinorAttentionBlock):
                assert isinstance(st, AttentionDecodeState)
                h, st_attn_next = blk.step_decode(h, st)
                next_states.append(st_attn_next)
            else:
                raise TypeError(f"Bloc inattendu : {type(blk)!r}")
        return h, next_states

    def step_decode(
        self,
        token_id_1: Tensor,
        state: LoopDecodeState,
        *,
        eps_halt: float | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, LoopDecodeState]:
        """Avance d'un seul token (`token_id_1 [B]`) -> `(logits, hidden, tau_glia_1, next_state)`.

        Si `eps_halt` est fourni, applique l'arrêt à plafond monotone décroissant `K_max(t) <= K_max(t-1)`
        (un banc fermé `k > K_max` n'est jamais rouvert, zéro corruption d'état).
        """
        eps = self.cfg.manifold_eps
        alpha = self.cfg.alpha_gilb
        sqrt_d = math.sqrt(float(self.cfg.d_model))

        h0 = project_su2_manifold(self.emb(token_id_1), eps=eps)
        h_prev = h0
        h_tilde = h0
        h_cur = h0
        k_limit = min(state.max_active_k, len(state.iter_states))
        new_iter_states: list[list[LayerState]] = list(state.iter_states)
        new_max_active = k_limit
        r_last = h0.new_zeros((token_id_1.shape[0],), dtype=torch.float32)

        for k in range(1, k_limit + 1):
            h_in = h0 if k == 1 else project_su2_manifold(h_prev + h0, eps=eps)
            raw_out, st_next = self._core_step_decode(h_in, state.iter_states[k - 1])
            new_iter_states[k - 1] = st_next
            h_tilde = project_su2_manifold(raw_out, eps=eps)
            if k == 1:
                h_cur = h_tilde
            else:
                h_cur = project_su2_manifold((1.0 - alpha) * h_prev + alpha * h_tilde, eps=eps)
            r_last = (h_tilde.float() - h_prev.float()).norm(dim=-1) / sqrt_d
            if eps_halt is not None and float(r_last.max().item()) < eps_halt:
                new_max_active = k
                break
            h_prev = h_cur

        if state.r_bar is None:
            tau_glia_1 = torch.zeros_like(r_last)
            r_bar_next = r_last
        else:
            tau_glia_1 = F.relu(r_last - state.r_bar)
            inv_c = 1.0 / float(GLIAL_WINDOW)
            r_bar_next = (1.0 - inv_c) * state.r_bar + inv_c * r_last

        s_logit = self.logit_scale().to(h_cur.dtype)
        logits = s_logit * self.head(h_cur)
        return (
            logits,
            h_cur,
            tau_glia_1,
            LoopDecodeState(
                iter_states=new_iter_states, r_bar=r_bar_next, max_active_k=new_max_active
            ),
        )


# ============================================================================
# 5. Optimiseur `SpinorMuonAdamW` (routage exact invariant en H=8 et H>=16)
# ============================================================================
class SpinorMuonAdamW(FastMuonAdamW):
    """Étend `FastMuonAdamW` avec routage exact de `w_omega`, `freq_log`, `logit_scale_log`, `q_norm/k_norm`."""

    def __init__(
        self,
        model: nn.Module,
        *,
        lr_muon: float = 0.02,
        lr_adam: float = 3e-3,
        wd_muon: float = 0.01,
        wd_adam: float = 0.01,
        momentum: float = 0.95,
        ns_steps: int = 5,
    ) -> None:
        if ns_steps < 1:
            raise ValueError(f"ns_steps doit être >= 1, reçu {ns_steps}")
        self.lr_muon_base = lr_muon
        self.lr_adam_base = lr_adam
        self.wd_muon = wd_muon
        self.momentum = momentum
        self.ns_steps = ns_steps

        muon_params: list[nn.Parameter] = []
        adam_decay: list[nn.Parameter] = []
        adam_nodecay: list[nn.Parameter] = []
        adam_gates: list[nn.Parameter] = []
        adam_router: list[nn.Parameter] = []

        self.param_routing: dict[str, str] = {}
        seen: set[int] = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            low = name.lower()
            if "router_" in low:
                adam_router.append(p)
                self.param_routing[name] = "adam_router"
            elif any(k in low for k in ("w_gamma", "w_beta", "a_log", "w_omega", "freq_log")):
                adam_gates.append(p)
                self.param_routing[name] = "adam_gates"
            elif any(k in low for k in ("emb", "head")):
                adam_decay.append(p)
                self.param_routing[name] = "adam_decay"
            elif any(
                k in low
                for k in ("dt_bias", "conv_", "logit_scale_log", "q_norm", "k_norm", "norm")
            ):
                adam_nodecay.append(p)
                self.param_routing[name] = "adam_nodecay"
            elif p.ndim == 2 and min(p.shape) >= 16:
                muon_params.append(p)
                self.param_routing[name] = "muon"
            else:
                adam_nodecay.append(p)
                self.param_routing[name] = "adam_nodecay"

        self.muon_params = muon_params
        grouped: dict[tuple[int, int, torch.dtype, torch.device], list[nn.Parameter]] = {}
        for p in muon_params:
            key = (int(p.shape[0]), int(p.shape[1]), p.dtype, p.device)
            grouped.setdefault(key, []).append(p)

        self.buckets: list[_MuonBucket] = []
        has_cuda_muon = False
        for (rows, cols, dtype, device), params in grouped.items():
            if device.type == "cuda":
                has_cuda_muon = True
            bufs = torch.zeros((len(params), rows, cols), dtype=dtype, device=device)
            rms_scale = math.sqrt(max(1.0, float(rows) / float(cols)))
            self.buckets.append(_MuonBucket(params=tuple(params), bufs=bufs, rms_scale=rms_scale))

        self._ns5_fn = torch.compile(_batched_ns5) if has_cuda_muon else _batched_ns5

        all_adam = adam_decay + adam_nodecay + adam_gates + adam_router
        use_fused = len(all_adam) > 0 and all(p.is_cuda and p.is_floating_point() for p in all_adam)
        adam_candidates: tuple[tuple[list[nn.Parameter], float, float], ...] = (
            (adam_decay, lr_adam, wd_adam),
            (adam_nodecay, lr_adam, 0.0),
            (adam_gates, 0.5 * lr_adam, 0.0),
            (adam_router, 0.3 * lr_adam, 0.0),
        )
        adam_groups = [
            {"params": params_g, "lr": lr_g, "weight_decay": wd_g}
            for params_g, lr_g, wd_g in adam_candidates
            if params_g
        ]
        self._adam_base_lrs = tuple(lr_g for params_g, lr_g, _ in adam_candidates if params_g)
        self.adam = torch.optim.AdamW(
            adam_groups,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=use_fused,
        )
        self._lr_scale = 1.0


def build_spinor_optimizer(
    model: nn.Module,
    *,
    lr_muon: float = 0.02,
    lr_adam: float = 3e-3,
    wd_muon: float = 0.01,
    wd_adam: float = 0.01,
) -> SpinorMuonAdamW:
    """Construit `SpinorMuonAdamW` garantissant le routage exact `D4` pour tout `H`."""
    return SpinorMuonAdamW(
        model,
        lr_muon=lr_muon,
        lr_adam=lr_adam,
        wd_muon=wd_muon,
        wd_adam=wd_adam,
    )


# ============================================================================
# 6. Fabrique des 6 topologies Phase 2B (+ sonde `A2_loop_k2_bptt`)
# ============================================================================
def build_topology_model(
    name: str,
    *,
    vocab_size: int = 8192,
    d_model: int = 512,
    n_heads: int = 8,
    use_triton: bool = True,
) -> HouseholderWYLM | SpinorWYLM:
    """Instancie exactement l'une des 6 topologies Phase 2B (ou `A2_loop_k2_bptt`)."""
    if name == "A0_base_wy":
        return HouseholderWYLM(
            HouseholderWYConfig(
                vocab_size=vocab_size,
                d_model=d_model,
                n_layers=8,
                n_heads=n_heads,
                d_ff=1344,
                n_h=1,
                conv_kernel=4,
                use_conv=True,
                tie_weights=True,
                use_triton=use_triton,
            )
        )
    if name == "A1_spinor_k1":
        return SpinorWYLM(
            SpinorWYConfig(
                vocab_size=vocab_size,
                d_model=d_model,
                n_layers=8,
                n_heads=n_heads,
                d_ff=1344,
                n_iters=1,
                grad_steps=1,
                use_triton=use_triton,
            )
        )
    if name == "A2_loop_k3":
        return SpinorWYLM(
            SpinorWYConfig(
                vocab_size=vocab_size,
                d_model=d_model,
                n_layers=8,
                n_heads=n_heads,
                d_ff=1344,
                n_iters=3,
                grad_steps=1,
                use_triton=use_triton,
            )
        )
    if name == "A2_loop_k2_bptt":
        return SpinorWYLM(
            SpinorWYConfig(
                vocab_size=vocab_size,
                d_model=d_model,
                n_layers=8,
                n_heads=n_heads,
                d_ff=1344,
                n_iters=2,
                grad_steps=2,
                use_triton=use_triton,
            )
        )
    if name == "B1_light23":
        return SpinorWYLM(
            SpinorWYConfig(
                vocab_size=vocab_size,
                d_model=d_model,
                n_layers=16,
                n_heads=n_heads,
                d_ff=256,
                n_iters=1,
                grad_steps=1,
                use_triton=use_triton,
            )
        )
    if name == "B2_pure0":
        return SpinorWYLM(
            SpinorWYConfig(
                vocab_size=vocab_size,
                d_model=d_model,
                n_layers=20,
                n_heads=n_heads,
                d_ff=0,
                n_iters=1,
                grad_steps=1,
                use_triton=use_triton,
            )
        )
    if name == "C1_hybrid15_1":
        return SpinorWYLM(
            SpinorWYConfig(
                vocab_size=vocab_size,
                d_model=d_model,
                n_layers=16,
                n_heads=n_heads,
                d_ff=256,
                n_iters=1,
                grad_steps=1,
                attn_layer_indices=(8,),
                use_triton=use_triton,
            )
        )
    raise ValueError(f"Topologie inconnue : {name!r}")


def count_topology_params_analytic(
    name: str, *, vocab_size: int = 8192, d_model: int = 512, n_heads: int = 8
) -> int:
    """Calcule analytiquement le nombre exact de paramètres d'une topologie sans l'allouer."""
    d_head = d_model // n_heads
    emb = vocab_size * d_model
    if name == "A0_base_wy":
        per_wy = (
            2 * d_model
            + 5 * d_model * d_model
            + n_heads * (d_model + 1)
            + n_heads * d_model
            + 2 * n_heads
            + d_head
        )
        per_conv = 3 * d_model * 4
        per_mlp = 3 * d_model * 1344
        return emb + d_model + 8 * (per_wy + per_conv + per_mlp)
    per_spinor = (
        5 * d_model * d_model
        + n_heads * (d_model + 1)  # w_beta
        + n_heads * d_model  # w_gamma
        + 2 * n_heads  # a_log, dt_bias
        + n_heads * (d_model + 1)  # w_omega
        + n_heads * (d_head // 2)  # freq_log
        + 3 * d_model * 4  # conv_q, conv_k, conv_v
    )
    if name in ("A1_spinor_k1", "A2_loop_k3", "A2_loop_k2_bptt"):
        return emb + 1 + 8 * (per_spinor + 3 * d_model * 1344)
    if name == "B1_light23":
        return emb + 1 + 16 * (per_spinor + 3 * d_model * 256)
    if name == "B2_pure0":
        return emb + 1 + 20 * per_spinor
    if name == "C1_hybrid15_1":
        per_attn = 4 * d_model * d_model + 2 * d_head + 3 * d_model * 256
        return emb + 1 + 15 * (per_spinor + 3 * d_model * 256) + per_attn
    raise ValueError(f"Topologie inconnue : {name!r}")


# ============================================================================
# 7. Diagnostics W8A8 symétriques honnêtes (`Pi_M` vs `w_o` vs `ff_down` vs `C1`)
# ============================================================================
def compute_sqnr_db(orig: Tensor, approx: Tensor) -> float:
    """Calcule le SQNR en décibels (`10 * log10(||x||^2 / ||x - x_q||^2)`)."""
    x = orig.detach().float()
    err = x - approx.detach().float()
    sig_pow = float(x.pow(2).sum().item())
    err_pow = float(err.pow(2).sum().item())
    if err_pow <= 1e-20:
        return 120.0
    if sig_pow <= 1e-20:
        return 0.0
    return float(10.0 * math.log10(sig_pow / err_pow))


def quantize_weight_w8_per_channel(w: Tensor) -> Tensor:
    """Quantification symétrique `INT8` par canal de sortie (`[-127, 127]`)."""
    wf = w.detach().float()
    max_abs = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = max_abs / 127.0
    q = torch.round(wf / scale).clamp(-127.0, 127.0)
    return (q * scale).to(w.dtype)


def quantize_act_a8_symmetric(a: Tensor, *, mode: str = "per_tensor") -> Tensor:
    """Quantification symétrique dynamique `INT8` (`per_tensor` ou `per_token`)."""
    af = a.detach().float()
    if mode == "per_tensor":
        max_abs = af.abs().amax().clamp_min(1e-12)
    elif mode == "per_token":
        max_abs = af.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    else:
        raise ValueError(f"Mode A8 inconnu : {mode!r}")
    scale = max_abs / 127.0
    q = torch.round(af / scale).clamp(-127.0, 127.0)
    return (q * scale).to(a.dtype)


def _activation_group_name(layer_name: str) -> str:
    """Classe chaque projection dans `manifold`, `w_o`, `ff_down`, `attn_proj`, ou `other`."""
    if layer_name.endswith(".w_o"):
        return "w_o"
    if layer_name.endswith(".ff_down"):
        return "ff_down"
    if any(layer_name.endswith(s) for s in (".q_proj", ".k_proj", ".v_proj", ".o_proj")):
        return "attn_proj"
    if layer_name == "head" or any(
        layer_name.endswith(s) for s in (".w_q", ".w_k", ".w_v", ".w_z", ".ff_gate", ".ff_up")
    ):
        return "manifold"
    return "other"


@torch.no_grad()
def measure_w8a8_layer_diagnostics(
    model: nn.Module,
    token_ids: Tensor,
    *,
    quantize_weights: bool = False,
    quantize_activations: bool = False,
    act_mode: str = "per_tensor",
    quantize_head: bool = False,
    record_stats: bool = True,
) -> dict[str, object]:
    """Mesure `max_abs`, `outlier_ratio`, `SQNR` par groupe de couches et applique optionnellement W8A8.

    Remplace temporairement `mod.weight` par un `nn.Parameter` quantifié sans muter `emb.weight`
    lorsque `head.weight` est lié à `emb.weight`.
    """
    stats_by_layer: dict[str, dict[str, float]] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []
    param_backup: dict[str, tuple[nn.Linear, nn.Parameter]] = {}

    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        grp = _activation_group_name(name)
        if grp == "other":
            continue
        is_head = name == "head"
        if quantize_weights and (not is_head or quantize_head):
            orig_param = mod.weight
            assert isinstance(orig_param, nn.Parameter)
            param_backup[name] = (mod, orig_param)
            mod.weight = nn.Parameter(
                quantize_weight_w8_per_channel(orig_param), requires_grad=False
            )

        need_quant_act = quantize_activations and (not is_head or quantize_head)
        if not record_stats and not need_quant_act:
            continue

        def _make_hook(
            l_name: str, do_quant: bool
        ) -> Callable[[nn.Module, tuple[Tensor, ...]], Tensor]:
            def _pre_hook(_m: nn.Module, args: tuple[Tensor, ...]) -> Tensor:
                a = args[0]
                if not record_stats:
                    if do_quant:
                        return quantize_act_a8_symmetric(a, mode=act_mode)
                    return a
                af = a.detach().float()
                max_abs = float(af.abs().max().item())
                rms = float(af.pow(2).mean().sqrt().clamp_min(1e-12).item())
                ratio = max_abs / rms
                aq_pt = quantize_act_a8_symmetric(af, mode="per_tensor")
                aq_tk = quantize_act_a8_symmetric(af, mode="per_token")
                prev = stats_by_layer.get(l_name)
                sq_pt = compute_sqnr_db(af, aq_pt)
                sq_tk = compute_sqnr_db(af, aq_tk)
                if prev is None:
                    stats_by_layer[l_name] = {
                        "group_id": float(
                            ("manifold", "w_o", "ff_down", "attn_proj").index(
                                _activation_group_name(l_name)
                            )
                        ),
                        "max_abs": max_abs,
                        "outlier_ratio": ratio,
                        "sqnr_per_tensor_db": sq_pt,
                        "sqnr_per_token_db": sq_tk,
                    }
                else:
                    prev["max_abs"] = max(prev["max_abs"], max_abs)
                    prev["outlier_ratio"] = max(prev["outlier_ratio"], ratio)
                    prev["sqnr_per_tensor_db"] = min(prev["sqnr_per_tensor_db"], sq_pt)
                    prev["sqnr_per_token_db"] = min(prev["sqnr_per_token_db"], sq_tk)
                if do_quant:
                    return aq_pt.to(a.dtype) if act_mode == "per_tensor" else aq_tk.to(a.dtype)
                return a

            return _pre_hook

        handles.append(mod.register_forward_pre_hook(_make_hook(name, need_quant_act)))

    was_training = model.training
    model.eval()
    try:
        logits: Tensor = model(token_ids)
    finally:
        for h in handles:
            h.remove()
        for mod, orig_param in param_backup.values():
            mod.weight = orig_param
        if was_training:
            model.train()

    def _summarize(grp_name: str) -> dict[str, float]:
        entries = [v for k, v in stats_by_layer.items() if _activation_group_name(k) == grp_name]
        if not entries:
            return {"count": 0.0}
        return {
            "count": float(len(entries)),
            "max_abs": max(e["max_abs"] for e in entries),
            "max_outlier_ratio": max(e["outlier_ratio"] for e in entries),
            "min_sqnr_per_tensor_db": min(e["sqnr_per_tensor_db"] for e in entries),
            "min_sqnr_per_token_db": min(e["sqnr_per_token_db"] for e in entries),
        }

    attn_o = {k: v for k, v in stats_by_layer.items() if k.endswith(".o_proj")}
    summary: dict[str, object] = {
        "logits": logits,
        "manifold": _summarize("manifold"),
        "w_o": _summarize("w_o"),
        "ff_down": _summarize("ff_down"),
        "attn_proj": _summarize("attn_proj"),
        "attn_o_proj": {
            k: {
                "max_abs": round(v["max_abs"], 5),
                "outlier_ratio": round(v["outlier_ratio"], 5),
                "sqnr_per_tensor_db": round(v["sqnr_per_tensor_db"], 3),
                "sqnr_per_token_db": round(v["sqnr_per_token_db"], 3),
            }
            for k, v in attn_o.items()
        },
        "per_layer": stats_by_layer,
    }
    return summary


# ============================================================================
# 8. Suite N0 CPU bloquante (`N0-1..N0-5`, < 10 s, zéro mock)
# ============================================================================
def _direct_lab_precession_ref(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    omega: Tensor,
    s0: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Référence physique `S_tilde_t = exp(g_t) S_tilde_{t-1} R(omega_t)^T (I - beta k k^T) + beta v k^T`."""
    bsz, n_heads, seq_len, d_k = k.shape
    d_v = v.shape[-1]
    state = (
        torch.zeros((bsz, n_heads, d_v, d_k), device=k.device, dtype=k.dtype)
        if s0 is None
        else s0.clone()
    )
    phi_cum = torch.zeros((bsz, n_heads, d_k // 2), device=k.device, dtype=k.dtype)
    ys: list[Tensor] = []
    for t in range(seq_len):
        k_t = k[:, :, t, :]
        v_t = v[:, :, t, :]
        q_t = q[:, :, t, :]
        b_t = beta[:, :, t].unsqueeze(-1)
        a_t = torch.exp(g[:, :, t]).unsqueeze(-1).unsqueeze(-1)
        om_t = omega[:, :, t, :]
        phi_cum = phi_cum + om_t

        # S_rot = S_tilde @ R(omega_t)^T = S_tilde @ R(-omega_t) = (R(+omega_t) @ S_tilde^T)^T
        s_rot = apply_so2_rotation(state, om_t.unsqueeze(2))
        s_dec = a_t * s_rot
        sk = torch.einsum("bhvk,bhk->bhv", s_dec, k_t)
        u_t = b_t * (v_t - sk)
        state = s_dec + torch.einsum("bhv,bhk->bhvk", u_t, k_t)
        y_t = torch.einsum("bhvk,bhk->bhv", state, q_t)
        ys.append(y_t)
    return torch.stack(ys, dim=2), state, phi_cum


def run_looped_spinor_wy_n0() -> dict[str, object]:
    """Exécute les 5 portes mathématiques `N0-1..N0-5` sur CPU compact (`< 10 s`)."""
    t0 = time.perf_counter()
    torch.manual_seed(42)

    # ------------------------------------------------------------------
    # N0-1 : Précession & Jauge co-rotative exacte (fp64, Fwd + Bwd)
    # ------------------------------------------------------------------
    n01_errs: dict[str, float] = {}
    for label, seq_len in (("T128", 128), ("T93", 93)):
        bsz, nh, dh = 2, 2, 16
        q1 = F.normalize(
            torch.randn(bsz, nh, seq_len, dh, dtype=torch.float64), dim=-1
        ).requires_grad_(True)
        k1 = F.normalize(
            torch.randn(bsz, nh, seq_len, dh, dtype=torch.float64), dim=-1
        ).requires_grad_(True)
        v1 = torch.randn(bsz, nh, seq_len, dh, dtype=torch.float64, requires_grad=True)
        b1 = (2.0 * torch.rand(bsz, nh, seq_len, dtype=torch.float64)).requires_grad_(True)
        g1 = (-0.1 * torch.rand(bsz, nh, seq_len, dtype=torch.float64)).requires_grad_(True)
        om1 = (0.3 * torch.randn(bsz, nh, seq_len, dh // 2, dtype=torch.float64)).requires_grad_(
            True
        )
        s0_1 = torch.randn(bsz, nh, dh, dh, dtype=torch.float64, requires_grad=True)

        q2, k2, v2, b2, g2, om2, s0_2 = (
            t.detach().clone().requires_grad_(True) for t in (q1, k1, v1, b1, g1, om1, s0_1)
        )

        # Référence physique directe
        y_lab, sf_lab, phi_end = _direct_lab_precession_ref(q1, k1, v1, b1, g1, om1, s0=s0_1)

        # Jauge co-rotative + householder_wy_chunk_pytorch inchangé
        phi_all = torch.cumsum(om2, dim=2)
        q_hat = apply_so2_rotation(q2, -phi_all)
        k_hat = apply_so2_rotation(k2, -phi_all)
        y_gauge, sf_hat = householder_wy_chunk_pytorch(
            q_hat, k_hat, v2, b2, g2, s0=s0_2, chunk_size=64
        )
        sf_from_gauge = apply_so2_rotation(sf_hat, phi_end.unsqueeze(2))

        norm_err = float((k_hat.norm(dim=-1) - 1.0).abs().max().item())
        y_err = float((y_gauge - y_lab).abs().max().item())
        s_err = float((sf_from_gauge - sf_lab).abs().max().item())

        # Référence séquentielle jauge pour grad domega exact
        q3, k3, v3, b3, g3, om3, s0_3 = (
            t.detach().clone().requires_grad_(True) for t in (q1, k1, v1, b1, g1, om1, s0_1)
        )
        phi3 = torch.cumsum(om3, dim=2)
        y_seq, sf_seq = householder_wy_sequential_ref(
            apply_so2_rotation(q3, -phi3),
            apply_so2_rotation(k3, -phi3),
            v3,
            b3,
            g3,
            s0=s0_3,
        )

        dy = torch.randn_like(y_lab)
        ds = torch.randn_like(sf_lab)
        ((y_gauge * dy).sum() + (sf_hat * ds).sum()).backward()  # type: ignore[no-untyped-call]
        ((y_seq * dy).sum() + (sf_seq * ds).sum()).backward()  # type: ignore[no-untyped-call]

        max_grad_rel = 0.0
        for gr, gt in (
            (q3.grad, q2.grad),
            (k3.grad, k2.grad),
            (v3.grad, v2.grad),
            (b3.grad, b2.grad),
            (g3.grad, g2.grad),
            (om3.grad, om2.grad),
            (s0_3.grad, s0_2.grad),
        ):
            assert gr is not None and gt is not None
            rel = float((gt - gr).abs().max().item() / max(float(gr.abs().max().item()), 1e-12))
            max_grad_rel = max(max_grad_rel, rel)

        n01_errs[f"{label}_norm_err"] = norm_err
        n01_errs[f"{label}_y_err"] = y_err
        n01_errs[f"{label}_s_err"] = s_err
        n01_errs[f"{label}_grad_rel"] = max_grad_rel

    n01_ok = all(
        (v <= 1e-14 if k.endswith("_norm_err") else v <= 1e-12) for k, v in n01_errs.items()
    )

    # ------------------------------------------------------------------
    # N0-2 : Causalité stricte & streaming O(1) (K=3)
    # ------------------------------------------------------------------
    cfg_c = SpinorWYConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        n_iters=3,
        grad_steps=1,
        use_triton=False,
    )
    mc = SpinorWYLM(cfg_c).eval()
    t0_cut = 10
    tok_a = torch.randint(0, 128, (2, 19), dtype=torch.long)
    tok_b = tok_a.clone()
    tok_b[:, t0_cut:] = (tok_b[:, t0_cut:] + 13) % 128
    with torch.no_grad():
        out_a = mc.forward_loop(tok_a)
        out_b = mc.forward_loop(tok_b)
        causal_logits_err = float(
            (out_a.logits[:, :t0_cut] - out_b.logits[:, :t0_cut]).abs().max().item()
        )
        causal_glia_err = float(
            (out_a.tau_glia[:, :t0_cut] - out_b.tau_glia[:, :t0_cut]).abs().max().item()
        )

        st = mc.init_decode_states(2, tok_a.device, torch.float32)
        step_logits: list[Tensor] = []
        step_glia: list[Tensor] = []
        for t_i in range(19):
            l_i, _, tg_i, st = mc.step_decode(tok_a[:, t_i], st)
            step_logits.append(l_i)
            step_glia.append(tg_i)
        dec_logits = torch.stack(step_logits, dim=1)
        dec_glia = torch.stack(step_glia, dim=1)
        stream_diff = float((out_a.logits - dec_logits).abs().max().item())
        stream_glia_diff = float((out_a.tau_glia - dec_glia).abs().max().item())
        bytes_t19 = st.nbytes()

        # Vérifie taille O(1) après 19 puis 51 pas (32 pas supplémentaires sans historique).
        st_long = mc.init_decode_states(1, tok_a.device, torch.float32)
        bytes_init_b1 = st_long.nbytes()
        for _ in range(19):
            _, _, _, st_long = mc.step_decode(tok_a[:1, 0], st_long)
        bytes_19_b1 = st_long.nbytes()
        for _ in range(32):
            _, _, _, st_long = mc.step_decode(tok_a[:1, 1], st_long)
        bytes_51_b1 = st_long.nbytes()
        # La taille est strictement déterminée par les tenseurs d'état (s_mat, conv, phi_phase, r_bar).
        r_bar_bytes = 1 * 4
        bytes_19_excl_rbar = bytes_19_b1 - r_bar_bytes
        bytes_51_excl_rbar = bytes_51_b1 - r_bar_bytes
        bytes_o1_ok = (bytes_19_excl_rbar == bytes_init_b1) and (
            bytes_51_excl_rbar == bytes_init_b1
        )

    n02_ok = (
        causal_logits_err == 0.0
        and causal_glia_err == 0.0
        and stream_diff < 1e-4
        and stream_glia_diff < 1e-5
        and bytes_o1_ok
    )

    # ------------------------------------------------------------------
    # N0-3 : Variété M, singularité antipodale, W8A8 & bf16 colinéaire avec précession
    # ------------------------------------------------------------------
    cfg_m = SpinorWYConfig(
        vocab_size=128,
        d_model=64,
        n_layers=4,
        n_heads=2,
        d_ff=0,
        n_iters=3,
        grad_steps=1,
        use_triton=False,
    )
    mm = SpinorWYLM(cfg_m).eval()
    tok_m = torch.randint(0, 128, (2, 32), dtype=torch.long)
    # Pic Dirac 1e4 directement sur project_su2_manifold
    u_dirac = torch.zeros(2, 32, 64, dtype=torch.float32)
    u_dirac[..., 0] = 1e4
    p_dirac = project_su2_manifold(u_dirac)
    dirac_max = float(p_dirac.abs().max().item())

    # Test antipodal exact sur un seul groupe [1, 4] (audit MINOR #1 : borne dérivée 0.5/sqrt(eps)=500 <= 2e3)
    h1_ant = torch.tensor([[2.0, 0.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
    h2_ant = torch.tensor([[-2.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    mid_ant = 0.5 * h1_ant + 0.5 * h2_ant
    out_ant = project_su2_manifold(mid_ant, eps=MANIFOLD_EPS)
    out_ant.sum().backward()  # type: ignore[no-untyped-call]
    assert h1_ant.grad is not None
    ant_grad_max = float(h1_ant.grad.abs().max().item())
    ant_ok = bool(
        torch.isfinite(out_ant).all().item()
        and torch.isfinite(h1_ant.grad).all().item()
        and ant_grad_max <= 2e3
    )

    # Diagnostics W8A8 sur modèle L=4, d_ff=0
    diag_w8 = measure_w8a8_layer_diagnostics(mm, tok_m)
    man_stats = diag_w8["manifold"]
    wo_stats = diag_w8["w_o"]
    assert isinstance(man_stats, dict) and isinstance(wo_stats, dict)
    man_max_abs = float(man_stats["max_abs"])
    man_ratio = float(man_stats["max_outlier_ratio"])
    man_sqnr = float(man_stats["min_sqnr_per_tensor_db"])
    wo_max_abs = float(wo_stats["max_abs"])
    wo_ratio = float(wo_stats["max_outlier_ratio"])
    wo_sqnr = float(wo_stats["min_sqnr_per_tensor_db"])

    # 512 réflexions colinéaires bf16 avec beta=2 et précession omega_t != 0
    k_raw_bf = torch.full((64,), 1.0 / math.sqrt(64.0), dtype=torch.float32)
    k_raw_bf[0] += 0.004
    k_norm_bf = F.normalize(k_raw_bf, dim=-1)
    omega_step = torch.linspace(0.01, 0.2, 32, dtype=torch.float32)
    s_bf = torch.eye(64, dtype=torch.float32)
    phi_acc = torch.zeros(32, dtype=torch.float32)
    for _ in range(512):
        phi_acc = torch.remainder(phi_acc + omega_step + math.pi, 2.0 * math.pi) - math.pi
        k_hat_t = apply_so2_rotation(k_norm_bf, -phi_acc).to(torch.bfloat16).float()
        k_sq_t = max(float(k_hat_t.pow(2).sum().item()), 1e-6)
        b_eff_t = 2.0 / k_sq_t
        sk = s_bf @ k_hat_t
        s_bf = s_bf - b_eff_t * torch.outer(sk, k_hat_t)
    s_lab_final = apply_so2_rotation(s_bf, phi_acc.unsqueeze(0))
    bf16_ratio = float(
        torch.linalg.norm(s_lab_final @ k_norm_bf).item() / torch.linalg.norm(k_norm_bf).item()
    )
    bf16_orth = float(torch.linalg.norm(s_lab_final.T @ s_lab_final - torch.eye(64)).item())

    n03_ok = (
        dirac_max <= 2.0 + 1e-5
        and ant_ok
        and man_max_abs <= 2.0 + 1e-5
        and man_ratio <= 2.0 + 1e-4
        and man_sqnr >= 40.0
        and wo_max_abs <= 2.0 + 1e-5
        and abs(bf16_ratio - 1.0) < 1e-3
        and bf16_orth < 1e-3
    )

    # ------------------------------------------------------------------
    # N0-4 : Contraction, K-extrapolation K=1..12 & récupération kick
    # ------------------------------------------------------------------
    cfg_k = SpinorWYConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        n_iters=3,
        grad_steps=1,
        use_triton=False,
    )
    mk = SpinorWYLM(cfg_k)
    opt_k = build_spinor_optimizer(mk, lr_muon=0.02, lr_adam=3e-3)
    tok_k = torch.randint(0, 128, (2, 33), dtype=torch.long)
    xk = tok_k[:, :-1]
    yk = tok_k[:, 1:]
    for _ in range(15):
        opt_k.zero_grad()
        out_k = mk.forward_loop(xk)
        ce = F.cross_entropy(out_k.logits.reshape(-1, 128), yk.reshape(-1))
        loss = ce + mk.cfg.lambda_fp * out_k.fp_loss
        loss.backward()  # type: ignore[no-untyped-call]
        opt_k.step()

    mk.eval()
    with torch.no_grad():
        out_12 = mk.forward_loop(xk, n_iters=12, return_all_iters=True)
        rms_ok = all(
            abs(float(hk.float().pow(2).mean().sqrt().item()) - 1.0) < 1e-5
            and bool(torch.isfinite(hk).all().item())
            for hk in out_12.all_h
        )
        r_vals = [float(rk.mean().item()) for rk in out_12.all_r]
        r2, r6 = r_vals[1], r_vals[5]
        # Kick géodésique sur h^(2) -> mesure ||h^(8)_kick - h^(8)_clean|| vs ||h^(2)_kick - h^(2)_clean||
        noise = torch.randn_like(out_12.all_h[1])
        h2_kick_delta: list[float] = []

        def _kick_hook(k_idx: int, hp: Tensor) -> Tensor:
            if k_idx == 3:
                kicked = project_su2_manifold(hp + 0.5 * noise)
                h2_kick_delta.append(float((kicked - hp).norm().item()))
                return kicked
            return hp

        out_kick = mk.forward_loop(xk, n_iters=8, h_prev_hook=_kick_hook, return_all_iters=True)
        d2 = h2_kick_delta[0]
        d8 = float((out_kick.all_h[7] - out_12.all_h[7]).norm().item())
        kick_ok = d8 < d2

    n04_ok = bool(rms_ok and r6 < r2 and kick_ok)

    # ------------------------------------------------------------------
    # N0-5 : Gradients, FastMuon (H=8 & H=16), 6 topologies & Kraft=1
    # ------------------------------------------------------------------
    grad_checks: dict[str, dict[str, float]] = {}
    grad_ok = True
    for arm_name, n_it, g_st in (("K3_grad1", 3, 1), ("K2_grad2", 2, 2)):
        mg = SpinorWYLM(
            SpinorWYConfig(
                vocab_size=128,
                d_model=64,
                n_layers=2,
                n_heads=2,
                d_ff=64,
                n_iters=n_it,
                grad_steps=g_st,
                use_triton=False,
            )
        )
        out_g = mg.forward_loop(xk)
        ce_g = F.cross_entropy(out_g.logits.reshape(-1, 128), yk.reshape(-1))
        (ce_g + mg.cfg.lambda_fp * out_g.fp_loss).backward()  # type: ignore[no-untyped-call]
        key_norms: dict[str, float] = {}
        for pname, p in mg.named_parameters():
            if any(
                tag in pname for tag in ("w_omega", "freq_log", "emb.weight", "logit_scale_log")
            ):
                gn = 0.0 if p.grad is None else float(p.grad.float().norm().item())
                key_norms[pname] = gn
                if not (1e-7 < gn < 1e3):
                    grad_ok = False
        grad_checks[arm_name] = key_norms

    # Vérification Kraft = 1
    with torch.no_grad():
        logits_k, _ = mk.forward_logits_and_hidden(xk)
        probs_k = F.softmax(logits_k.float(), dim=-1)
        kraft_err = float((probs_k.sum(dim=-1) - 1.0).abs().max().item())

    # Routage FastMuon à H=8 (D=512) et H=16 (D=1024), incluant C1_hybrid15_1 (q/k/v/o_proj & q/k_norm)
    routing_forbidden: dict[str, list[str]] = {}
    c1_routing_ok = True
    for h_val, d_val in ((8, 512), (16, 1024)):
        mh = SpinorWYLM(
            SpinorWYConfig(
                vocab_size=128,
                d_model=d_val,
                n_layers=2,
                n_heads=h_val,
                d_ff=64,
                attn_layer_indices=(1,),
                use_triton=False,
            )
        )
        opt_h = build_spinor_optimizer(mh)
        muon_ids = {id(p) for p in opt_h.muon_params}
        bad = [
            pname
            for pname, p in mh.named_parameters()
            if id(p) in muon_ids
            and any(
                tag in pname
                for tag in (
                    "w_beta",
                    "w_gamma",
                    "a_log",
                    "dt_bias",
                    "w_omega",
                    "freq_log",
                    "logit_scale_log",
                    "conv_",
                    "norm",
                )
            )
        ]
        routing_forbidden[f"H{h_val}_D{d_val}"] = bad
        for proj_tag in (".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight"):
            matched = [pname for pname in opt_h.param_routing if proj_tag in pname]
            if not matched or any(opt_h.param_routing[pname] != "muon" for pname in matched):
                c1_routing_ok = False
        for norm_tag in (".q_norm.weight", ".k_norm.weight"):
            matched_n = [pname for pname in opt_h.param_routing if norm_tag in pname]
            if not matched_n or any(
                opt_h.param_routing[pname] != "adam_nodecay" for pname in matched_n
            ):
                c1_routing_ok = False

    # Comptage exact des 6 topologies
    target_params = 31_467_008
    topo_params: dict[str, int] = {}
    topo_match = True
    for tname in TOPOLOGY_NAMES:
        cnt = count_topology_params_analytic(tname)
        topo_params[tname] = cnt
        if cnt != EXPECTED_TOPOLOGY_PARAMS[tname]:
            topo_match = False
        if abs(cnt - target_params) / float(target_params) > 0.022:
            topo_match = False

    n05_ok = (
        grad_ok
        and kraft_err < 1e-6
        and all(len(v) == 0 for v in routing_forbidden.values())
        and c1_routing_ok
        and topo_match
    )

    all_pass = bool(n01_ok and n02_ok and n03_ok and n04_ok and n05_ok)
    return {
        "experiment_id": "PHASE2B_LOOPED_SPINOR_WY_N0",
        "n0_1_precession_gauge_fp64": {**n01_errs, "pass": n01_ok},
        "n0_2_causality_stream_o1": {
            "causal_logits_err": causal_logits_err,
            "causal_glia_err": causal_glia_err,
            "stream_logits_diff": round(stream_diff, 8),
            "stream_glia_diff": round(stream_glia_diff, 8),
            "state_bytes_b2_k3": bytes_t19,
            "state_bytes_o1_ok": bytes_o1_ok,
            "pass": n02_ok,
        },
        "n0_3_manifold_antipodal_w8a8_bf16": {
            "dirac_max": round(dirac_max, 6),
            "antipodal_grad_max": round(ant_grad_max, 4),
            "manifold_max_abs": round(man_max_abs, 6),
            "manifold_outlier_ratio": round(man_ratio, 6),
            "manifold_min_sqnr_db": round(man_sqnr, 3),
            "w_o_max_abs": round(wo_max_abs, 6),
            "w_o_outlier_ratio": round(wo_ratio, 6),
            "w_o_min_sqnr_db": round(wo_sqnr, 3),
            "bf16_collinear_ratio": round(bf16_ratio, 7),
            "bf16_collinear_orth_err": round(bf16_orth, 7),
            "pass": n03_ok,
        },
        "n0_4_contraction_k12_kick": {
            "rms_ok": rms_ok,
            "r_k2": round(r2, 6),
            "r_k6": round(r6, 6),
            "r_trace_12": [round(rv, 6) for rv in r_vals],
            "kick_d2": round(d2, 6),
            "kick_d8": round(d8, 6),
            "kick_ok": kick_ok,
            "pass": n04_ok,
        },
        "n0_5_grads_muon_params_kraft": {
            "grad_ok": grad_ok,
            "kraft_err": kraft_err,
            "routing_forbidden": routing_forbidden,
            "c1_routing_ok": c1_routing_ok,
            "topology_params": topo_params,
            "topo_match": topo_match,
            "pass": n05_ok,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "all_n0_pass": all_pass,
    }


def main() -> None:
    """Point d'entrée CLI pour la vérification `N0` de `looped_spinor_wy.py`."""
    ap = argparse.ArgumentParser(description="Vérification N0 Phase 2B Looped Spinor-WY")
    ap.add_argument("--n0-only", action="store_true", help="Exécuter les portes N0-1..N0-5")
    ap.parse_args()
    rep = run_looped_spinor_wy_n0()
    status = "PASS" if rep["all_n0_pass"] else "FAIL"
    print(f"PHASE2B_LOOPED_SPINOR_WY N0 {status}: {json.dumps(rep, ensure_ascii=False)}")
    if not rep["all_n0_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
