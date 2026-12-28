"""`Chunk-Parallel BW-vMF-CRP` souverain sur Tensor Cores : mémoire associative blanchie `O(1)` en `T`.

Implémente la dérivation `reviews/bw_vmf_chunk_parallel_neon_design.md` simplifiée par R1–R5,
l'audit anti-rustines (`reviews/global_arch_anti_rustines_xhigh.md`) et l'Étape 1 vitesse GPU
(`reviews/bw_vmf_triton_speed_neon_design.md`) :
  - 100 % autonome (zéro import fossile) : primitives riemanniennes exactes `exp_sphere` (borne
    lisse unique `theta in [0, pi)`) et `log_sphere` (logarithme géodésique intrinsèque).
  - R1 — Un seul softmax CRP exact `[M slots passés || j < i locaux || b_birth appris]` (masquage
    `_NEG_INF` sur slots vides `c <= 0`, zéro `occ_ev` / `cos_0` figé).
  - R2 — Couplage monotone sans seuil (`scatter_`, 2 `argsort` au lieu de 3) + inversion explicite
    `M = (I - R)^{-1}` par doublement nilpotent + renormalisation FP32.
  - R3 — Oubli homogène unique `alpha_c * g_eff * dt` sur `(K, V, c, Sigma)` (`Sigma >= I`).
  - R4 — Invariance géométrique de `tau` en fonction de `sqrt(head_dim)` (`[1, 32], init 8` à `d_h=64`).
  - R5 — Mode `read_only=True` pour boucles persistantes `CLRS` (`forward_equilibrium` / `forward_adaptive`).
  - Backward analytique exact compilable `fullgraph=True` : 9 `bmm`, 0 `torch.autograd.grad`,
    0 recomputation du forward, 0 sync `.item()` dans `_bw_vmf_update_sigma_whitener`.
  - Interface multimodale (`token_ids` ou `inputs_embeds`) et expansion zéro-choc `expand_capacity`.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from oracle.bw_vmf_kernels import (
    TRITON_AVAILABLE,
    bw_vmf_cholesky_trsm_64,
    bw_vmf_nilp_assign_bwd,
    bw_vmf_nilp_assign_fwd,
    is_cuda_ext_loaded,
)
from torch import Tensor, nn

_EPS = 1e-6
_NORM_EPS = 1e-6
_LOG_EPS = 1e-30
_NEG_INF = -1e9
_WRITE_CAP = 1.0 - 1e-4


def _raw_tau_for_init(tau_init: float, tau_min: float, tau_max: float) -> float:
    """Inverse sigmoïde de `tau = tau_min + (tau_max - tau_min) * sigmoid(raw_tau)`."""
    if not (tau_min < tau_init < tau_max):
        raise ValueError(f"Exige tau_min < tau_init < tau_max ({tau_min}, {tau_init}, {tau_max})")
    ratio = (tau_init - tau_min) / (tau_max - tau_min)
    return math.log(ratio / (1.0 - ratio))


def _tau_bounded(raw_tau: Tensor, tau_min: float, tau_max: float) -> Tensor:
    """Borne la température par tête dans `(tau_min, tau_max)`."""
    return tau_min + (tau_max - tau_min) * torch.sigmoid(raw_tau.float())


def _tau_from_raw(raw_tau: Tensor, tau_max: float) -> Tensor:
    """Borne la température sphérique dans `(0, tau_max)` (init `sqrt(hd)` pour `raw=-log(3)`)."""
    return tau_max * torch.sigmoid(raw_tau.float())


def _resolve_tau_bounds(
    head_dim: int,
    tau_min: float | None = None,
    tau_max: float | None = None,
    tau_init: float | None = None,
) -> tuple[float, float, float]:
    """Dérive `(tau_min, tau_max, tau_init)` de `sqrt(head_dim)` (valeurs `[1, 32], init 8` à `d_h=64`)."""
    s_dh = math.sqrt(float(head_dim))
    t_min = 1.0 if tau_min is None else float(tau_min)
    t_max = 4.0 * s_dh if tau_max is None else float(tau_max)
    t_init = s_dh if tau_init is None else float(tau_init)
    return t_min, t_max, t_init


def max_sphere_norm_drift(state: Tensor) -> float:
    """Dérive maximale `| ||state_s||_2 - 1 |` sur l'ensemble des sphères `S^{d_s-1}`."""
    return float((state.detach().float().norm(p=2.0, dim=-1) - 1.0).abs().max().item())


def normalize_spheres(x: Tensor, n_spheres: int, d_sphere: int) -> Tensor:
    """Projette `x [..., n_spheres * d_sphere]` sur le produit de sphères `(S^{d_sphere-1})^H`."""
    shaped = x.float().reshape(*x.shape[:-1], n_spheres, d_sphere)
    return F.normalize(shaped, p=2.0, dim=-1, eps=1e-6)


def exp_sphere(x: Tensor, v: Tensor) -> Tensor:
    """Rétraction projective hémisphérique sur `S^{d_s-1}` (`theta = arctan(||v_perp||) in [0, pi/2)`)."""
    xf = x.float()
    vf = v.float()
    v_perp = vf - (vf * xf).sum(dim=-1, keepdim=True) * xf
    return F.normalize(xf + v_perp, p=2.0, dim=-1, eps=1e-12)


def log_sphere(x: Tensor, y: Tensor) -> Tensor:
    """Logarithme géodésique intrinsèque `Log_x(y) = theta * u_hat`, stable près de `theta = 0`."""
    xf = x.float()
    yf = y.float()
    dot_raw = (xf * yf).sum(dim=-1, keepdim=True)
    u = yf - dot_raw * xf
    theta = torch.acos(dot_raw.clamp(-1.0 + _EPS, 1.0 - _EPS))
    return u * (theta / (torch.sin(theta) + 1e-12))


def _geodesic_dist(nxt: Tensor, prev: Tensor) -> Tensor:
    """Distance géodésique `arccos(<nxt, prev>)` par sphère `[..., n_s, d_s]` -> `[..., n_s]`."""
    dot = (nxt.float() * prev.float()).sum(dim=-1).clamp(-1.0 + _EPS, 1.0 - _EPS)
    return torch.acos(dot)


def _select_query_vel(vel_bt: Tensor, query_pos: Tensor | int | None) -> Tensor:
    """Sélectionne la vitesse géodésique de requête sur `[B, T]` -> `[B]`."""
    if query_pos is None:
        return vel_bt[:, -1]
    if isinstance(query_pos, int):
        return vel_bt[:, query_pos]
    if query_pos.ndim == 2:
        idx = torch.arange(int(vel_bt.shape[0]), device=vel_bt.device).unsqueeze(1)
        return vel_bt[idx, query_pos].max(dim=-1).values
    return vel_bt[torch.arange(int(vel_bt.shape[0]), device=vel_bt.device), query_pos]


@dataclass(frozen=True)
class EquilibriumOutput:
    """Sortie de `forward_equilibrium` (logits, résidus géodésiques et dérive sphérique)."""

    logits: Tensor
    final_vel: Tensor
    mean_vel_tail: float
    max_sphere_drift: float | None
    vel_trace: tuple[float, ...] | None
    logits_prev: Tensor | None = None
    vel_sq_last: Tensor | None = None
    vel_sq_prev: Tensor | None = None


@dataclass(frozen=True)
class AdaptiveOutput:
    """Sortie de `forward_adaptive` sans tête d'arrêt apprise."""

    logits: Tensor
    k_used: Tensor
    vel_trace: Tensor
    max_sphere_drift: float | None


@dataclass(frozen=True)
class BWVMFChunkState:
    """État récurrent `O(1)` en `T` d'une couche `BWVMFChunkLayer` (mémoire + anneau local `< B`)."""

    keys: Tensor  # [B_bsz, H, M, d_h] FP32
    values: Tensor  # [B_bsz, H, M, d_h] FP32
    sigma: Tensor  # [B_bsz, H, d_h, d_h] FP32, >= I
    whitener: Tensor  # [B_bsz, H, d_h, d_h] FP32, = L^{-T} avec Sigma = L L^T (P = W^T W)
    counts: Tensor  # [B_bsz, H, M] FP32, >= 0
    loc_k: Tensor | None = None  # [B_bsz, H, B_chunk, d_h] anneau intra-bloc (decode FP32)
    loc_v: Tensor | None = None  # [B_bsz, H, B_chunk, d_h]
    loc_g: Tensor | None = None  # [B_bsz, H, B_chunk]
    loc_geff: Tensor | None = None  # [B_bsz, H, B_chunk]
    loc_alpha: Tensor | None = None  # [B_bsz, H, B_chunk]
    loc_len: int = 0
    chunk_idx: int = 0

    @property
    def prec(self) -> Tensor:
        """Retourne la matrice de précision exacte `P = Sigma^{-1} = L^{-T} L^{-1}`."""
        return torch.matmul(self.whitener, self.whitener.transpose(-1, -2))


def _detach_chunk_state(st: BWVMFChunkState) -> BWVMFChunkState:
    """Détache tous les tenseurs d'un `BWVMFChunkState` (coupe net le graphe BPTT)."""
    return BWVMFChunkState(
        keys=st.keys.detach(),
        values=st.values.detach(),
        sigma=st.sigma.detach(),
        whitener=st.whitener.detach(),
        counts=st.counts.detach(),
        loc_k=(None if st.loc_k is None else st.loc_k.detach()),
        loc_v=(None if st.loc_v is None else st.loc_v.detach()),
        loc_g=(None if st.loc_g is None else st.loc_g.detach()),
        loc_geff=(None if st.loc_geff is None else st.loc_geff.detach()),
        loc_alpha=(None if st.loc_alpha is None else st.loc_alpha.detach()),
        loc_len=st.loc_len,
        chunk_idx=st.chunk_idx,
    )


@dataclass(frozen=True)
class BWVMFChunkConfig:
    """Configuration du modèle unifié `BWVMFChunkLM` (`Chunk-Parallel BW-vMF-CRP` sur `(S^{d_h-1})^H`)."""

    vocab_size: int = 8192
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 1520
    n_slots: int = 64
    chunk_size: int = 64
    kappa: float = 8.0
    tau_min: float | None = None
    tau_max: float | None = None
    tau_init: float | None = None
    alpha_bias: float = -6.0
    alpha_bias_range: tuple[float, float] | None = (-8.52, -3.89)
    gate_bias: float = 2.0
    read_null_init: float = 0.0
    birth_init: float = 0.0
    lam_0_init: float = 0.05
    use_x0_skip: bool = True
    tie_weights: bool = False
    k_train: int = 1
    compile_chunk: bool = True
    use_kernels: bool = True
    prec_update_every: int = 1

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def d_sphere(self) -> int:
        return self.head_dim

    @property
    def resolved_tau_bounds(self) -> tuple[float, float, float]:
        """Retourne `(tau_min, tau_max, tau_init)` dérivés de `head_dim`."""
        return _resolve_tau_bounds(self.head_dim, self.tau_min, self.tau_max, self.tau_init)


def bw_vmf_chunk_init_state(
    batch_size: int,
    n_heads: int,
    n_slots: int,
    head_dim: int,
    device: torch.device,
) -> BWVMFChunkState:
    """Initialise l'état vierge `(0, 0, I, I, 0)` en FP32 contigu sur `device`."""
    keys = torch.zeros((batch_size, n_heads, n_slots, head_dim), device=device, dtype=torch.float32)
    values = torch.zeros(
        (batch_size, n_heads, n_slots, head_dim), device=device, dtype=torch.float32
    )
    eye = torch.eye(head_dim, device=device, dtype=torch.float32)
    sigma = eye.view(1, 1, head_dim, head_dim).expand(batch_size, n_heads, -1, -1).contiguous()
    whitener = sigma.clone()
    counts = torch.zeros((batch_size, n_heads, n_slots), device=device, dtype=torch.float32)
    return BWVMFChunkState(keys=keys, values=values, sigma=sigma, whitener=whitener, counts=counts)


def _bw_vmf_update_sigma_whitener(
    sigma_prev: Tensor,
    k_c: Tensor,
    g_eff: Tensor,
    alpha_c: Tensor,
    kappa: float,
    *,
    dt: float = 1.0,
    eye: Tensor | None = None,
    eye_b: Tensor | None = None,
    whitener_prev: Tensor | None = None,
    update_whitener: bool = True,
    use_kernels: bool = True,
) -> tuple[Tensor, Tensor]:
    """Met à jour `Sigma >= I` et (si demandé) `W_T = L^{-T}` en FP32 strict sans sync CPU-GPU.

    Garantit `Sigma_new >= I` par construction (`alpha_cov_min = 1/(kappa * d_h)`), donc aucune
    synchronisation `.item()` sur `info` n'est exécutée.
    """
    del eye_b
    _, _, d_h = k_c.shape
    alpha_cov_min = 1.0 / (float(kappa) * float(d_h))
    with torch.no_grad(), torch.amp.autocast(device_type=k_c.device.type, enabled=False):
        g_det = g_eff.detach().float()
        ag_det = alpha_c.detach().float().clamp_min(alpha_cov_min) * g_det * float(dt)
        kc_det = k_c.detach().float()
        g_inc = ag_det.cumsum(dim=-1)  # [BH, B]
        g_tot = g_inc[:, -1:]  # [BH, 1]
        w_sig = torch.exp(-(g_tot - g_inc)) * (float(kappa) * g_det)
        u_mat = w_sig.clamp_min(0.0).sqrt().unsqueeze(-1) * kc_det  # [BH, B, d_h]
        rho_c = torch.exp(-g_tot).unsqueeze(-1)  # [BH, 1, 1]
        eye_m = torch.eye(d_h, device=k_c.device, dtype=torch.float32) if eye is None else eye
        sigma_new = (
            rho_c * sigma_prev.detach().float()
            + (1.0 - rho_c) * eye_m
            + torch.bmm(u_mat.transpose(1, 2), u_mat)
        )
        sigma_new = (0.5 * (sigma_new + sigma_new.transpose(-1, -2))).contiguous()
        if not update_whitener and whitener_prev is not None:
            return sigma_new, whitener_prev.detach().float()
        w_t = bw_vmf_cholesky_trsm_64(sigma_new, use_cuda_ext=use_kernels, use_triton=use_kernels)
    return sigma_new, w_t


def _bw_vmf_monotone_assign_with_m(
    p_mem: Tensor,
    p_loc: Tensor,
    p_birth: Tensor,
    g_eff: Tensor,
    c_det: Tensor,
    mm_dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Couplage monotone (`scatter_`, 2 `argsort`) + `M = (I - R)^{-1}` explicite + renorm FP32.

    Retourne `(w_assign, m_mat, x_sol, inv_s, s_ok, slot_idx)`.
    """
    b_len = int(p_loc.shape[1])
    m_slots = int(c_det.shape[1])
    pi_slots = torch.argsort(c_det, dim=-1, stable=True)  # [BH, M] croissant déterministe
    birth_mass = p_birth.detach() * g_eff.detach()  # [BH, B]
    pi_tok = torch.argsort(birth_mass, dim=-1, descending=True, stable=True)  # [BH, B] décroissant
    rank_mod = torch.arange(b_len, device=p_loc.device) % m_slots
    slot_idx = torch.empty_like(pi_tok)  # [BH, B] int64
    slot_idx.scatter_(1, pi_tok, pi_slots[:, rank_mod])
    b_oh = F.one_hot(slot_idx, num_classes=m_slots).to(torch.float32)  # [BH, B, M]

    w_dir = p_mem + p_birth.unsqueeze(-1) * b_oh  # [BH, B, M]
    r_mat = p_loc.to(mm_dtype)  # [BH, B, B] strict. triang. inf.

    # Doublement nilpotent exact pour M = (I - R)^{-1} = I + R + R^2 + ... + R^{B-1}
    eye_b = torch.eye(b_len, device=p_loc.device, dtype=mm_dtype).unsqueeze(0)
    if b_len == 1:
        m_mat = eye_b.expand(int(p_loc.shape[0]), 1, 1).contiguous()
    else:
        m_mat = eye_b + r_mat
        a_pow = r_mat
        n_steps = (b_len - 1).bit_length()
        for _ in range(n_steps - 1):
            a_pow = torch.bmm(a_pow, a_pow)
            m_mat = m_mat + torch.bmm(a_pow, m_mat)
    x_sol = torch.bmm(m_mat, w_dir.to(mm_dtype))  # [BH, B, M]
    x_pos = x_sol.float().clamp_min(0.0)
    s_raw = x_pos.sum(dim=-1, keepdim=True)
    s_ok = s_raw >= _EPS
    inv_s = 1.0 / s_raw.clamp_min(_EPS)
    w_assign = x_pos * inv_s
    return w_assign, m_mat, x_sol, inv_s, s_ok, slot_idx


def _bw_vmf_monotone_assign(
    p_mem: Tensor,
    p_loc: Tensor,
    p_birth: Tensor,
    g_eff: Tensor,
    c_det: Tensor,
    mm_dtype: torch.dtype,
) -> Tensor:
    """Couplage monotone sans seuil + `(I - R)^{-1} W_dir` renormalisé en FP32."""
    w_assign, _, _, _, _, _ = _bw_vmf_monotone_assign_with_m(
        p_mem, p_loc, p_birth, g_eff, c_det, mm_dtype
    )
    return w_assign


def _bw_vmf_read_only(
    q: Tensor,
    k_mem: Tensor,
    v_mem: Tensor,
    w_t: Tensor,
    c_mem: Tensor,
    tau: Tensor,
    b_null: Tensor,
) -> Tensor:
    """Lecture blanchie Éq. 1 contre un état figé `(K, V, W_T, c)` sans écriture ni mise à jour `Sigma`."""
    bsz, n_heads, seq_len, d_h = q.shape
    m_slots = int(k_mem.shape[2])
    bh = bsz * n_heads
    mm_dtype = q.dtype

    q_bh = q.contiguous().reshape(bh, seq_len, d_h)
    k_f = k_mem.float().contiguous().reshape(bh, m_slots, d_h)
    v_f = v_mem.float().contiguous().reshape(bh, m_slots, d_h)
    wt_mm = w_t.detach().to(mm_dtype).contiguous().reshape(bh, d_h, d_h)
    c_det = c_mem.detach().float().contiguous().reshape(bh, m_slots)
    tau_col = tau.float().view(1, n_heads).expand(bsz, n_heads).reshape(bh, 1, 1)
    bnull_col = b_null.float().view(1, n_heads).expand(bsz, n_heads).reshape(bh, 1, 1)

    u_q = torch.bmm(q_bh, wt_mm).float()
    u_m = torch.bmm(k_f.to(mm_dtype), wt_mm).float()
    uh_q = (u_q * torch.rsqrt((u_q * u_q).sum(dim=-1, keepdim=True).clamp_min(_EPS))).to(mm_dtype)
    uh_m = (u_m * torch.rsqrt((u_m * u_m).sum(dim=-1, keepdim=True).clamp_min(_EPS))).to(mm_dtype)

    s_q_mem = torch.bmm(uh_q, uh_m.transpose(1, 2)).float().clamp(-1.0, 1.0)
    empty_mem = (c_det <= 0.0).unsqueeze(1)
    log_pres = torch.log((-torch.expm1(-c_det.clamp_min(_LOG_EPS))).clamp_min(_LOG_EPS)).unsqueeze(
        1
    )
    ql_mem = torch.where(empty_mem, _NEG_INF, log_pres + tau_col * s_q_mem)
    ql_null = (tau_col * bnull_col).expand(bh, seq_len, 1)
    a_all = torch.softmax(torch.cat((ql_mem, ql_null), dim=-1), dim=-1)
    y_bh = torch.bmm(a_all[..., :m_slots].to(mm_dtype), v_f.to(mm_dtype))
    return y_bh.reshape(bsz, n_heads, seq_len, d_h)


def _rope_angles(g_omega: Tensor, phi_rot: Tensor, pos: Tensor) -> tuple[Tensor, Tensor]:
    """Calcule `(cos_theta, sin_theta)` FP32 `[BH, L, n_pairs]` pour RoPE partiel intra-bloc."""
    theta = (
        g_omega.float().view(-1, 1, 1) * pos.float().view(1, -1, 1) * phi_rot.float().view(1, 1, -1)
    )
    return torch.cos(theta), torch.sin(theta)


def _rotate_partial_fwd(u: Tensor, cos_t: Tensor, sin_t: Tensor) -> Tensor:
    """Applique `R(theta)` sur les `2 * n_pairs` premières dims de `u` et garde le reste NoPE."""
    n_pairs = int(cos_t.shape[-1])
    if n_pairs == 0:
        return u
    d_rot = 2 * n_pairs
    u_f = u[..., :d_rot].float()
    u_e = u_f[..., 0::2]
    u_o = u_f[..., 1::2]
    r_e = u_e * cos_t - u_o * sin_t
    r_o = u_e * sin_t + u_o * cos_t
    u_rot_part = torch.stack((r_e, r_o), dim=-1).flatten(-2).to(u.dtype)
    if d_rot == int(u.shape[-1]):
        return u_rot_part
    return torch.cat((u_rot_part, u[..., d_rot:]), dim=-1)


def _rotate_partial_bwd(
    g_u_rot: Tensor, u_rot: Tensor, cos_t: Tensor, sin_t: Tensor
) -> tuple[Tensor, Tensor]:
    """Inverse `R(-theta)` sur `g_u_rot` et retourne `(g_u_unrot, g_theta)` en FP32."""
    n_pairs = int(cos_t.shape[-1])
    if n_pairs == 0:
        z_theta = torch.zeros(
            (int(g_u_rot.shape[0]), int(g_u_rot.shape[1]), 0),
            device=g_u_rot.device,
            dtype=torch.float32,
        )
        return g_u_rot.float(), z_theta
    d_rot = 2 * n_pairs
    g_f = g_u_rot[..., :d_rot].float()
    g_e = g_f[..., 0::2]
    g_o = g_f[..., 1::2]
    ur_f = u_rot[..., :d_rot].float()
    ur_e = ur_f[..., 0::2]
    ur_o = ur_f[..., 1::2]
    g_theta = g_o * ur_e - g_e * ur_o
    gu_e = g_e * cos_t + g_o * sin_t
    gu_o = -g_e * sin_t + g_o * cos_t
    g_rot_part = torch.stack((gu_e, gu_o), dim=-1).flatten(-2)
    if d_rot == int(g_u_rot.shape[-1]):
        return g_rot_part, g_theta
    return torch.cat((g_rot_part, g_u_rot[..., d_rot:].float()), dim=-1), g_theta


def _resolve_rot_params(
    g_omega: Tensor | None, phi_rot: Tensor | None, n_heads: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    gw = torch.zeros((n_heads,), device=device, dtype=torch.float32) if g_omega is None else g_omega
    pr = torch.empty((0,), device=device, dtype=torch.float32) if phi_rot is None else phi_rot
    return gw, pr


_PreAssignCtx = tuple[
    Tensor,  # 0: uh_qkm [BH, 2B+M, d_h] mm_dtype
    Tensor,  # 1: u_inv_norm [BH, 2B+M, 1] fp32
    Tensor,  # 2: u_norm_ok [BH, 2B+M, 1] bool
    Tensor,  # 3: probs_k [BH, B, M+B+1] save_dtype
    Tensor,  # 4: a_all [BH, B, M+B+1] save_dtype
    Tensor,  # 5: v_hat [BH, B, d_h] save_dtype
    Tensor,  # 6: sigma_c [BH, B] fp32
    Tensor,  # 7: g_eff [BH, B] fp32
    Tensor,  # 8: p_birth [BH, B] fp32
]

_PostAssignCtx = tuple[
    Tensor,  # 0: w_eff [BH, B, M] fp32
    Tensor,  # 1: beta_old [BH, M] fp32
    Tensor,  # 2: inv_nk_norm [BH, M, 1] fp32
    Tensor,  # 3: c_new [BH, M] fp32
    Tensor,  # 4: v_new [BH, M, d_h] mm_dtype
]


def _bw_vmf_chunk_pre_assign(
    q_c: Tensor,
    k_c: Tensor,
    v_c: Tensor,
    g_c: Tensor,
    alpha_c: Tensor,
    k_prev: Tensor,
    v_prev: Tensor,
    w_t_prev: Tensor,
    c_prev: Tensor,
    tau: Tensor,
    b_null: Tensor,
    b_birth: Tensor,
    g_omega: Tensor,
    phi_rot: Tensor,
    tril: Tensor,
    kappa: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, _PreAssignCtx]:
    """Étape 1 compilable `fullgraph=True` : `bmm #1..#6` + RoPE partiel `s_q_loc` + Éq. 2 + Éq. 1."""
    bh, b_len, d_h = q_c.shape
    m_slots = int(k_prev.shape[1])
    mm_dtype = q_c.dtype
    save_dtype = mm_dtype  # BF16 sur CUDA autocast (VRAM compacte), FP32 sur CPU/tests

    wt_mm = w_t_prev.detach().to(mm_dtype)
    c_det = c_prev.detach().float()
    k_mm = k_prev.float().to(mm_dtype)
    v_mm = v_prev.float().to(mm_dtype)
    vc_f = v_c.float()
    g_f = g_c.float()
    a_f = alpha_c.float()
    tau_col = tau.float().view(bh, 1, 1)
    bnull_col = b_null.float().view(bh, 1, 1)
    bbirth_col = b_birth.float().view(bh, 1, 1)

    # 1. bmm #1 fusionné : projections blanchies u = x @ L^{-T}
    x_qkm = torch.cat((q_c, k_c, k_mm), dim=1)  # [BH, 2B + M, d_h]
    u_qkm = torch.bmm(x_qkm, wt_mm).float()
    u_r_sq = (u_qkm * u_qkm).sum(dim=-1, keepdim=True)
    u_norm_ok = u_r_sq >= _EPS
    u_inv_norm = torch.rsqrt(u_r_sq.clamp_min(_EPS))
    uh_qkm = (u_qkm * u_inv_norm).to(mm_dtype)
    uh_q = uh_qkm[:, :b_len, :]
    uh_k = uh_qkm[:, b_len : 2 * b_len, :]
    uh_m = uh_qkm[:, 2 * b_len :, :]

    # 2. Similarités cosinus blanchies : NoPE pur 64D sur (s_k_mem, s_k_loc, s_q_mem), RoPE partiel sur s_q_loc
    s_kq_mem = (
        torch.bmm(torch.cat((uh_k, uh_q), dim=1), uh_m.transpose(1, 2)).float().clamp(-1.0, 1.0)
    )
    s_k_mem = s_kq_mem[:, :b_len, :]
    s_q_mem = s_kq_mem[:, b_len:, :]
    s_k_loc = torch.bmm(uh_k, uh_k.transpose(1, 2)).float().clamp(-1.0, 1.0)
    if int(phi_rot.shape[0]) > 0:
        pos = torch.arange(b_len, device=q_c.device, dtype=torch.float32)
        cos_t, sin_t = _rope_angles(g_omega, phi_rot, pos)
        uh_q_rot = _rotate_partial_fwd(uh_q, cos_t, sin_t)
        uh_k_rot = _rotate_partial_fwd(uh_k, cos_t, sin_t)
    else:
        uh_q_rot, uh_k_rot = uh_q, uh_k
    s_q_loc = torch.bmm(uh_q_rot, uh_k_rot.transpose(1, 2)).float().clamp(-1.0, 1.0)

    # 3. Éq. 2 : Softmax CRP exact unifié [M slots passés || j < i locaux || b_birth]
    empty_mem = (c_det <= 0.0).unsqueeze(1)  # [BH, 1, M]
    g_det = g_f.detach()
    empty_loc = (g_det <= 0.0).unsqueeze(1)  # [BH, 1, B]
    pres_raw = -torch.expm1(-c_det.clamp_min(0.0))  # [BH, M] in [0, 1]
    log_pres = torch.log(pres_raw.clamp_min(_LOG_EPS)).unsqueeze(1)  # [BH, 1, M]
    log_g = torch.log(g_det.clamp_min(_LOG_EPS)).unsqueeze(1)  # [BH, 1, B]
    l_mem = torch.where(empty_mem, _NEG_INF, log_pres + tau_col * s_k_mem)
    l_loc = torch.where(tril & (~empty_loc), log_g + tau_col * s_k_loc, _NEG_INF)
    k_eff = pres_raw.sum(dim=-1, keepdim=True) + (
        g_det.clamp_min(0.0).cumsum(dim=-1) - g_det.clamp_min(0.0)
    )
    l_birth = (
        torch.log(k_eff + 1.0).unsqueeze(-1) + (tau_col * tau_col) / (2.0 * float(d_h)) + bbirth_col
    )

    logits_k = torch.cat((l_mem, l_loc, l_birth), dim=-1)  # [BH, B, M + B + 1]
    probs_k = torch.softmax(logits_k, dim=-1)
    p_mem = probs_k[..., :m_slots]
    p_loc = torch.where(tril, probs_k[..., m_slots : m_slots + b_len], 0.0)
    p_birth = probs_k[..., -1]  # [BH, B]

    # Surprise lisse avec v_mc détaché (zéro bmm en backward !)
    v_mc = torch.cat((v_mm, v_c), dim=1)  # [BH, M + B, d_h]
    p_comb_d = torch.cat((p_mem.detach(), p_loc.detach()), dim=-1).to(mm_dtype)
    v_hat = torch.bmm(p_comb_d, v_mc.detach()).float()
    v_dist_sq = (v_hat - vc_f).pow(2).sum(dim=-1)  # [BH, B]
    sigma_c = 1.0 - torch.exp((-0.5 * float(kappa)) * v_dist_sq)
    g_eff = g_f * sigma_c  # [BH, B]

    # 4. Éq. 1 : Lecture causale hybride [M slots passés || j < i || bucket nul b_null]
    ag_step = a_f * g_eff
    a_cum = ag_step.cumsum(dim=-1)
    a_exc = a_cum - ag_step
    decay_mem = -a_exc.unsqueeze(-1)
    decay_loc = -(a_exc.unsqueeze(-1) - a_cum.unsqueeze(1)).clamp_min(0.0)

    ql_mem = torch.where(empty_mem, _NEG_INF, log_pres + decay_mem + tau_col * s_q_mem)
    ql_loc = torch.where(tril, decay_loc + tau_col * s_q_loc, _NEG_INF)
    ql_null = (tau_col * bnull_col).expand(bh, b_len, 1)

    a_all = torch.softmax(torch.cat((ql_mem, ql_loc, ql_null), dim=-1), dim=-1)
    a_comb = torch.cat(
        (a_all[..., :m_slots], torch.where(tril, a_all[..., m_slots : m_slots + b_len], 0.0)),
        dim=-1,
    ).to(mm_dtype)
    # Lecture hybride [M + B]
    y_c = torch.bmm(a_comb, v_mc)  # [BH, B, d_h]

    pre_ctx: _PreAssignCtx = (
        uh_qkm.detach(),
        u_inv_norm.detach(),
        u_norm_ok.detach(),
        probs_k.to(save_dtype).detach(),
        a_all.to(save_dtype).detach(),
        v_hat.to(save_dtype).detach(),
        sigma_c.detach(),
        g_eff.detach(),
        p_birth.float().detach(),
    )
    return y_c, p_mem, p_loc, p_birth, g_eff, pre_ctx


def _bw_vmf_chunk_post_assign(
    k_c: Tensor,
    v_c: Tensor,
    g_eff: Tensor,
    alpha_c: Tensor,
    p_birth: Tensor,
    w_assign: Tensor,
    slot_idx: Tensor,
    k_prev: Tensor,
    v_prev: Tensor,
    sigma_prev: Tensor,
    c_prev: Tensor,
    eye: Tensor,
    kappa: float,
    dt: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor, _PostAssignCtx]:
    """Étape 3 compilable `fullgraph=True` : Éq. 3 (éviction directe `p_birth * b_oh`) + `sigma_new` SPD."""
    bh, b_len, d_h = k_c.shape
    m_slots = int(k_prev.shape[1])
    mm_dtype = k_c.dtype

    c_det = c_prev.detach().float()
    k_f = k_prev.float()
    v_f = v_prev.float()
    a_f = alpha_c.float()
    g_eff_f = g_eff.float()
    p_birth_f = p_birth.float()
    w_assign_f = w_assign.float()
    b_oh = F.one_hot(slot_idx.to(torch.int64), num_classes=m_slots).to(torch.float32)

    # 6. Éq. 3 : Mise à jour causale exacte en log-espace (éviction directe sur naissance b_oh)
    a_total = g_eff_f.unsqueeze(-1) * w_assign_f  # [BH, B, M]
    raw_ae = (g_eff_f * p_birth_f).unsqueeze(-1) * b_oh
    a_evict = raw_ae.clamp(0.0, _WRITE_CAP)  # [BH, B, M]
    decay_step = -(a_f * g_eff_f).unsqueeze(-1)
    log_stay = decay_step + torch.log1p(-a_evict)  # [BH, B, M] <= 0
    l_rev_inc = log_stay.flip(1).cumsum(dim=1).flip(1)  # [BH, B, M]
    if b_len > 1:
        zero_tail = torch.zeros((bh, 1, m_slots), device=k_c.device, dtype=torch.float32)
        s_rev = torch.cat((l_rev_inc[:, 1:, :], zero_tail), dim=1)
    else:
        s_rev = torch.zeros_like(log_stay)
    beta_old = torch.exp(l_rev_inc[:, 0, :])  # [BH, M]
    w_eff = torch.exp(s_rev) * a_total  # [BH, B, M]

    c_new = (beta_old * c_det + w_eff.sum(dim=1)).clamp_min(0.0)  # [BH, M]
    old_w = (beta_old * c_det).unsqueeze(-1)  # [BH, M, 1]
    w_eff_t = w_eff.transpose(1, 2).to(mm_dtype)  # [BH, M, B]
    nvk_delta = torch.bmm(w_eff_t, torch.cat((v_c, k_c), dim=-1)).float()  # [BH, M, 2*d_h]
    nv_new = old_w * v_f + nvk_delta[:, :, :d_h]
    nk_new = old_w * k_f + nvk_delta[:, :, d_h:]
    v_new = nv_new / (c_new.unsqueeze(-1) + _EPS)
    inv_nk_norm = torch.rsqrt((nk_new * nk_new).sum(dim=-1, keepdim=True) + _NORM_EPS)
    k_new = nk_new * inv_nk_norm

    # Mise à jour SPD exacte de Sigma >= I en FP32 (sans Cholesky ni sync .item())
    alpha_cov_min = 1.0 / (float(kappa) * float(d_h))
    g_det = g_eff_f.detach()
    ag_det = a_f.detach().clamp_min(alpha_cov_min) * g_det * float(dt)
    kc_det = k_c.detach().float()
    g_inc = ag_det.cumsum(dim=-1)
    g_tot = g_inc[:, -1:]
    w_sig = torch.exp(-(g_tot - g_inc)) * (float(kappa) * g_det)
    u_mat = w_sig.clamp_min(0.0).sqrt().unsqueeze(-1) * kc_det  # [BH, B, d_h]
    rho_c = torch.exp(-g_tot).unsqueeze(-1)  # [BH, 1, 1]
    with torch.amp.autocast(device_type=k_c.device.type, enabled=False):
        cov_add = torch.bmm(u_mat.transpose(1, 2), u_mat)
    sigma_new = rho_c * sigma_prev.detach().float() + (1.0 - rho_c) * eye + cov_add
    sigma_new = (0.5 * (sigma_new + sigma_new.transpose(-1, -2))).contiguous()

    post_ctx: _PostAssignCtx = (
        w_eff.detach(),
        beta_old.detach(),
        inv_nk_norm.detach(),
        c_new.detach(),
        v_new.detach().to(mm_dtype),
    )
    return k_new, v_new, c_new, sigma_new, post_ctx


def _bw_vmf_chunk_core(
    q_c: Tensor,
    k_c: Tensor,
    v_c: Tensor,
    g_c: Tensor,
    alpha_c: Tensor,
    k_prev: Tensor,
    v_prev: Tensor,
    w_t_prev: Tensor,
    c_prev: Tensor,
    tau: Tensor,
    b_null: Tensor,
    b_birth: Tensor,
    kappa: float,
    *,
    g_omega: Tensor | None = None,
    phi_rot: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Cœur de référence pur PyTorch retournant `(y_c, k_new, v_new, c_new, g_eff)`."""
    bh, b_len, d_h = q_c.shape
    m_slots = int(k_prev.shape[1])
    mm_dtype = q_c.dtype

    wt_mm = w_t_prev.detach().to(mm_dtype)
    c_det = c_prev.detach().float()
    k_f = k_prev.float()
    v_f = v_prev.float()
    vc_f = v_c.float()
    g_f = g_c.float()
    a_f = alpha_c.float()
    tau_col = tau.float().view(bh, 1, 1)
    bnull_col = b_null.float().view(bh, 1, 1)
    bbirth_col = b_birth.float().view(bh, 1, 1)

    x_qkm = torch.cat((q_c, k_c, k_f.to(mm_dtype)), dim=1)
    u_qkm = torch.bmm(x_qkm, wt_mm).float()
    u_inv_norm = torch.rsqrt((u_qkm * u_qkm).sum(dim=-1, keepdim=True).clamp_min(_EPS))
    uh_qkm = (u_qkm * u_inv_norm).to(mm_dtype)
    uh_q = uh_qkm[:, :b_len, :]
    uh_k = uh_qkm[:, b_len : 2 * b_len, :]
    uh_m = uh_qkm[:, 2 * b_len :, :]

    s_kq_mem = (
        torch.bmm(torch.cat((uh_k, uh_q), dim=1), uh_m.transpose(1, 2)).float().clamp(-1.0, 1.0)
    )
    s_k_mem = s_kq_mem[:, :b_len, :]
    s_q_mem = s_kq_mem[:, b_len:, :]
    s_k_loc = torch.bmm(uh_k, uh_k.transpose(1, 2)).float().clamp(-1.0, 1.0)
    if phi_rot is not None and int(phi_rot.shape[0]) > 0:
        assert g_omega is not None
        pos = torch.arange(b_len, device=q_c.device, dtype=torch.float32)
        cos_t, sin_t = _rope_angles(g_omega, phi_rot, pos)
        uh_q_rot = _rotate_partial_fwd(uh_q, cos_t, sin_t)
        uh_k_rot = _rotate_partial_fwd(uh_k, cos_t, sin_t)
    else:
        uh_q_rot, uh_k_rot = uh_q, uh_k
    s_q_loc = torch.bmm(uh_q_rot, uh_k_rot.transpose(1, 2)).float().clamp(-1.0, 1.0)

    tril = torch.ones((b_len, b_len), device=q_c.device, dtype=torch.bool).tril(diagonal=-1)
    empty_mem = (c_det <= 0.0).unsqueeze(1)
    g_det = g_f.detach()
    empty_loc = (g_det <= 0.0).unsqueeze(1)
    pres_raw = -torch.expm1(-c_det.clamp_min(0.0))
    log_pres = torch.log(pres_raw.clamp_min(_LOG_EPS)).unsqueeze(1)
    log_g = torch.log(g_det.clamp_min(_LOG_EPS)).unsqueeze(1)
    l_mem = torch.where(empty_mem, _NEG_INF, log_pres + tau_col * s_k_mem)
    l_loc = torch.where(tril & (~empty_loc), log_g + tau_col * s_k_loc, _NEG_INF)
    k_eff = pres_raw.sum(dim=-1, keepdim=True) + (
        g_det.clamp_min(0.0).cumsum(dim=-1) - g_det.clamp_min(0.0)
    )
    l_birth = (
        torch.log(k_eff + 1.0).unsqueeze(-1) + (tau_col * tau_col) / (2.0 * float(d_h)) + bbirth_col
    )

    probs_k = torch.softmax(torch.cat((l_mem, l_loc, l_birth), dim=-1), dim=-1)
    p_mem = probs_k[..., :m_slots]
    p_loc = torch.where(tril, probs_k[..., m_slots : m_slots + b_len], 0.0)
    p_birth = probs_k[..., -1]

    v_mc = torch.cat((v_f.to(mm_dtype), v_c), dim=1)
    p_comb_d = torch.cat((p_mem.detach(), p_loc.detach()), dim=-1).to(mm_dtype)
    v_hat = torch.bmm(p_comb_d, v_mc.detach()).float()
    sigma_c = 1.0 - torch.exp((-0.5 * float(kappa)) * (v_hat - vc_f).pow(2).sum(dim=-1))
    g_eff = g_f * sigma_c

    ag_step = a_f * g_eff
    a_cum = ag_step.cumsum(dim=-1)
    a_exc = a_cum - ag_step
    decay_mem = -a_exc.unsqueeze(-1)
    decay_loc = -(a_exc.unsqueeze(-1) - a_cum.unsqueeze(1)).clamp_min(0.0)

    ql_mem = torch.where(empty_mem, _NEG_INF, log_pres + decay_mem + tau_col * s_q_mem)
    ql_loc = torch.where(tril, decay_loc + tau_col * s_q_loc, _NEG_INF)
    ql_null = (tau_col * bnull_col).expand(bh, b_len, 1)
    a_all = torch.softmax(torch.cat((ql_mem, ql_loc, ql_null), dim=-1), dim=-1)
    a_comb = torch.cat(
        (a_all[..., :m_slots], torch.where(tril, a_all[..., m_slots : m_slots + b_len], 0.0)),
        dim=-1,
    ).to(mm_dtype)
    y_c = torch.bmm(a_comb, v_mc)

    w_assign, _, _, _, _, slot_idx = _bw_vmf_monotone_assign_with_m(
        p_mem, p_loc, p_birth, g_eff, c_det, mm_dtype
    )
    b_oh = F.one_hot(slot_idx.to(torch.int64), num_classes=m_slots).to(torch.float32)
    a_total = g_eff.unsqueeze(-1) * w_assign
    a_evict = ((g_eff * p_birth).unsqueeze(-1) * b_oh).clamp(0.0, _WRITE_CAP)
    log_stay = -(a_f * g_eff).unsqueeze(-1) + torch.log1p(-a_evict)
    l_rev_inc = log_stay.flip(1).cumsum(dim=1).flip(1)
    if b_len > 1:
        zero_tail = torch.zeros((bh, 1, m_slots), device=q_c.device, dtype=torch.float32)
        s_rev = torch.cat((l_rev_inc[:, 1:, :], zero_tail), dim=1)
    else:
        s_rev = torch.zeros_like(log_stay)
    beta_old = torch.exp(l_rev_inc[:, 0, :])
    w_eff = torch.exp(s_rev) * a_total

    c_new = (beta_old * c_det + w_eff.sum(dim=1)).clamp_min(0.0)
    old_w = (beta_old * c_det).unsqueeze(-1)
    nvk_delta = torch.bmm(w_eff.transpose(1, 2).to(mm_dtype), torch.cat((v_c, k_c), dim=-1)).float()
    nv_new = old_w * v_f + nvk_delta[:, :, :d_h]
    nk_new = old_w * k_f + nvk_delta[:, :, d_h:]
    v_new = nv_new / (c_new.unsqueeze(-1) + _EPS)
    k_new = nk_new * torch.rsqrt((nk_new * nk_new).sum(dim=-1, keepdim=True) + _NORM_EPS)
    return y_c, k_new, v_new, c_new, g_eff


def _bw_vmf_chunk_bwd_post(
    dk_new: Tensor,
    dv_new: Tensor,
    k_c: Tensor,
    v_c: Tensor,
    g_eff: Tensor,
    alpha_c: Tensor,
    p_birth_s: Tensor,
    k_prev: Tensor,
    v_prev: Tensor,
    c_prev: Tensor,
    w_assign_s: Tensor,
    slot_idx_s: Tensor,
    w_eff: Tensor,
    beta_old: Tensor,
    k_new: Tensor,
    inv_nk_norm: Tensor,
    c_new: Tensor,
    v_new_s: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Étape 1 backward compilable `fullgraph=True` (2 `bmm`, 0 `autograd.grad`).

    Retourne `(g_w_assign, g_g_eff_post, g_p_birth_post, g_ag_from_write, g_k_c_post, g_v_c_post,
    g_k_prev_post, g_v_prev_post)`.
    """
    bh, b_len, d_h = k_c.shape
    m_slots = int(k_prev.shape[1])
    mm_dtype = k_c.dtype

    c_det = c_prev.detach().float()
    k_f = k_prev.float()
    v_f = v_prev.float()
    a_f = alpha_c.float()
    p_birth_f = p_birth_s.float()
    w_assign = w_assign_s.float()

    # Écriture K/V : v_new, k_new, nvk_delta (bmm #1 et bmm #2)
    g_nv_new = dv_new.float() / (c_new.unsqueeze(-1) + _EPS)
    dk_f = dk_new.float()
    k_new_f = k_new.float()
    g_nk_new = (dk_f - (dk_f * k_new_f).sum(dim=-1, keepdim=True) * k_new_f) * inv_nk_norm
    g_nvk_delta = torch.cat((g_nv_new, g_nk_new), dim=-1)  # [BH, M, 2*d_h]
    old_w = (beta_old * c_det).unsqueeze(-1)  # [BH, M, 1]
    g_v_prev_post = old_w * g_nv_new
    g_k_prev_post = old_w * g_nk_new
    g_old_w = (g_nv_new * v_f + g_nk_new * k_f).sum(dim=-1)  # [BH, M]
    # Gradient à travers c_new dans v_new = nv_new / (c_new + _EPS)
    g_c_new = -(g_nv_new * v_new_s.float()).sum(dim=-1)  # [BH, M]
    c_raw = beta_old * c_det + w_eff.sum(dim=1)
    g_c_raw = torch.where(c_raw >= 0.0, g_c_new, 0.0)
    g_beta_old = (g_old_w + g_c_raw) * c_det  # [BH, M]

    vk_c_mm = torch.cat((v_c, k_c), dim=-1)  # [BH, B, 2*d_h]
    g_nvk_mm = g_nvk_delta.to(mm_dtype)
    g_w_eff = torch.bmm(vk_c_mm, g_nvk_mm.transpose(1, 2)).float() + g_c_raw.unsqueeze(
        1
    )  # bmm #1 -> [BH, B, M]
    g_vk_c = torch.bmm(w_eff.to(mm_dtype), g_nvk_mm).float()  # bmm #2 -> [BH, B, 2*d_h]
    g_v_c_post = g_vk_c[:, :, :d_h]
    g_k_c_post = g_vk_c[:, :, d_h:]

    # Log-espace causale Éq. 3 : beta_old, w_eff -> a_total, a_evict (p_birth * b_oh direct)
    s_i64 = slot_idx_s.to(torch.int64)
    b_oh = F.one_hot(s_i64, num_classes=m_slots).to(torch.float32)
    raw_ae = (g_eff * p_birth_f).unsqueeze(-1) * b_oh
    a_evict = raw_ae.clamp(0.0, _WRITE_CAP)
    decay_step = -(a_f * g_eff).unsqueeze(-1)
    log_stay = decay_step + torch.log1p(-a_evict)
    if b_len > 1:
        l_rev_inc = log_stay.flip(1).cumsum(dim=1).flip(1)
        zero_tail = torch.zeros((bh, 1, m_slots), device=k_c.device, dtype=torch.float32)
        s_rev = torch.cat((l_rev_inc[:, 1:, :], zero_tail), dim=1)
        exp_s_rev = torch.exp(s_rev)
    else:
        exp_s_rev = torch.ones_like(log_stay)

    g_s_rev = g_w_eff * w_eff
    g_srev_cum = g_s_rev.cumsum(dim=1) - g_s_rev
    g_log_stay = g_srev_cum + (g_beta_old * beta_old).unsqueeze(1)
    g_ag_from_write = -g_log_stay.sum(dim=-1)  # [BH, B]
    g_a_total = g_w_eff * exp_s_rev
    g_a_evict = -g_log_stay / (1.0 - a_evict)
    mask_ae = (raw_ae >= 0.0) & (raw_ae <= _WRITE_CAP)
    g_raw_ae = torch.where(mask_ae, g_a_evict, 0.0)
    g_w_assign = g_a_total * g_eff.unsqueeze(-1)
    g_ae_slot = g_raw_ae.gather(-1, s_i64.unsqueeze(-1)).squeeze(-1)
    g_g_eff_post = (g_a_total * w_assign).sum(dim=-1) + g_ae_slot * p_birth_f
    g_p_birth_post = g_ae_slot * g_eff
    return (
        g_w_assign,
        g_g_eff_post,
        g_p_birth_post,
        g_ag_from_write,
        g_k_c_post,
        g_v_c_post,
        g_k_prev_post,
        g_v_prev_post,
    )


def _bw_vmf_chunk_bwd_pre(
    dy_c: Tensor,
    g_p_mem: Tensor,
    g_p_loc: Tensor,
    g_p_birth: Tensor,
    g_g_eff_post: Tensor,
    g_ag_from_write: Tensor,
    g_k_c_post: Tensor,
    g_v_c_post: Tensor,
    g_k_prev_post: Tensor,
    g_v_prev_post: Tensor,
    q_c: Tensor,
    k_c: Tensor,
    v_c: Tensor,
    g_c: Tensor,
    alpha_c: Tensor,
    k_prev: Tensor,
    v_prev: Tensor,
    w_t_prev: Tensor,
    c_prev: Tensor,
    tau: Tensor,
    b_null: Tensor,
    b_birth: Tensor,
    g_omega: Tensor,
    phi_rot: Tensor,
    uh_qkm: Tensor,
    u_inv_norm: Tensor,
    u_norm_ok: Tensor,
    probs_k_s: Tensor,
    a_all_s: Tensor,
    v_hat_s: Tensor,
    sigma_c: Tensor,
    g_eff: Tensor,
    tril: Tensor,
    kappa: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Étape 3 backward compilable `fullgraph=True` (11 `bmm`, 0 `autograd.grad`, 0 noyau externe).

    Retourne `(dq_c, dk_c, dv_c, dg_c, da_c, dtau, db_null, db_birth, dg_omega, dk_prev, dv_prev)`.
    """
    bh, b_len, d_h = q_c.shape
    m_slots = int(k_prev.shape[1])
    mm_dtype = q_c.dtype

    wt_mm = w_t_prev.detach().to(mm_dtype)
    c_det = c_prev.detach().float()
    v_f = v_prev.float()
    vc_f = v_c.float()
    g_f = g_c.float()
    a_f = alpha_c.float()
    tau_col = tau.float().view(bh, 1, 1)
    bnull_col = b_null.float().view(bh, 1, 1)

    probs_k = probs_k_s.float()
    a_all = a_all_s.float()
    v_hat = v_hat_s.float()
    uh_qkm_mm = uh_qkm.to(mm_dtype)
    uh_q = uh_qkm_mm[:, :b_len, :]
    uh_k = uh_qkm_mm[:, b_len : 2 * b_len, :]
    uh_m = uh_qkm_mm[:, 2 * b_len :, :]
    uh_kq_nope = torch.cat((uh_k, uh_q), dim=1)

    s_kq_mem_raw = torch.bmm(uh_kq_nope, uh_m.transpose(1, 2)).float()  # bmm #1
    s_kq_mem_ok = (s_kq_mem_raw >= -1.0) & (s_kq_mem_raw <= 1.0)
    s_kq_mem = s_kq_mem_raw.clamp(-1.0, 1.0)
    s_k_mem = s_kq_mem[:, :b_len, :]
    s_q_mem = s_kq_mem[:, b_len:, :]

    s_k_loc_raw = torch.bmm(uh_k, uh_k.transpose(1, 2)).float()  # bmm #2
    s_k_loc_ok = (s_k_loc_raw >= -1.0) & (s_k_loc_raw <= 1.0)
    s_k_loc = s_k_loc_raw.clamp(-1.0, 1.0)

    has_rot = int(phi_rot.shape[0]) > 0
    if has_rot:
        pos = torch.arange(b_len, device=q_c.device, dtype=torch.float32)
        cos_t, sin_t = _rope_angles(g_omega, phi_rot, pos)
        uh_q_rot = _rotate_partial_fwd(uh_q, cos_t, sin_t)
        uh_k_rot = _rotate_partial_fwd(uh_k, cos_t, sin_t)
    else:
        pos = torch.empty((0,), device=q_c.device, dtype=torch.float32)
        cos_t = torch.empty((bh, b_len, 0), device=q_c.device, dtype=torch.float32)
        sin_t = cos_t
        uh_q_rot, uh_k_rot = uh_q, uh_k
    s_q_loc_raw = torch.bmm(uh_q_rot, uh_k_rot.transpose(1, 2)).float()  # bmm #3
    s_q_loc_ok = (s_q_loc_raw >= -1.0) & (s_q_loc_raw <= 1.0)
    s_q_loc = s_q_loc_raw.clamp(-1.0, 1.0)

    # 1. Lecture y_c = a_comb @ v_mc (bmm #4 et bmm #5)
    a_comb_mm = torch.cat(
        (a_all[..., :m_slots], torch.where(tril, a_all[..., m_slots : m_slots + b_len], 0.0)),
        dim=-1,
    ).to(mm_dtype)
    v_mc_mm = torch.cat((v_f.to(mm_dtype), v_c), dim=1)
    dy_mm = dy_c.to(mm_dtype)
    g_a_comb = torch.bmm(dy_mm, v_mc_mm.transpose(1, 2)).float()  # bmm #4
    g_v_mc = torch.bmm(a_comb_mm.transpose(1, 2), dy_mm).float()  # bmm #5
    g_v_prev = g_v_prev_post + g_v_mc[:, :m_slots, :]
    g_v_c = g_v_c_post + g_v_mc[:, m_slots:, :]

    # 2. Softmax de lecture Éq. 1 + décroissance causale intra-bloc
    empty_mem = (c_det <= 0.0).unsqueeze(1)
    g_a_all = torch.cat(
        (
            g_a_comb[:, :, :m_slots],
            torch.where(tril, g_a_comb[:, :, m_slots:], 0.0),
            torch.zeros((bh, b_len, 1), device=q_c.device, dtype=torch.float32),
        ),
        dim=-1,
    )
    g_ql = a_all * (g_a_all - (g_a_all * a_all).sum(dim=-1, keepdim=True))
    g_ql_mem = torch.where(empty_mem, 0.0, g_ql[..., :m_slots])
    g_ql_loc = torch.where(tril, g_ql[..., m_slots : m_slots + b_len], 0.0)
    g_ql_null = g_ql[..., -1]

    ag_step = a_f * g_eff
    a_cum = ag_step.cumsum(dim=-1)
    a_exc = a_cum - ag_step
    raw_dloc = a_exc.unsqueeze(-1) - a_cum.unsqueeze(1)
    g_raw_dloc = torch.where(raw_dloc >= 0.0, -g_ql_loc, 0.0)
    g_a_exc = -g_ql_mem.sum(dim=-1) + g_raw_dloc.sum(dim=-1)
    g_a_cum = -g_raw_dloc.sum(dim=-2) + g_a_exc
    g_ag_step = -g_a_exc + g_a_cum.flip(1).cumsum(dim=1).flip(1) + g_ag_from_write
    g_a_f = g_ag_step * g_eff
    g_g_eff = g_g_eff_post + g_ag_step * a_f

    g_s_q_mem = g_ql_mem * tau_col
    g_s_q_loc = g_ql_loc * tau_col
    g_tau_q = (
        (g_ql_mem * s_q_mem).sum(dim=(1, 2))
        + (g_ql_loc * s_q_loc).sum(dim=(1, 2))
        + (g_ql_null * bnull_col.squeeze(-1)).sum(dim=1)
    )
    g_b_null = (g_ql_null * tau_col.squeeze(-1)).sum(dim=1)

    # 3. Surprise sigma_c, g_eff (v_hat détaché -> 0 bmm !)
    g_g_f = g_g_eff * sigma_c
    g_sigma_c = g_g_eff * g_f
    g_v_c = g_v_c + (g_sigma_c * float(kappa) * (1.0 - sigma_c)).unsqueeze(-1) * (vc_f - v_hat)

    # 4. Softmax CRP Éq. 2
    empty_loc = (g_f.detach() <= 0.0).unsqueeze(1)
    g_probs_k = torch.cat(
        (g_p_mem.float(), torch.where(tril, g_p_loc.float(), 0.0), g_p_birth.float().unsqueeze(-1)),
        dim=-1,
    )
    g_logits_k = probs_k * (g_probs_k - (g_probs_k * probs_k).sum(dim=-1, keepdim=True))
    g_l_mem = torch.where(empty_mem, 0.0, g_logits_k[..., :m_slots])
    g_l_loc = torch.where(tril & (~empty_loc), g_logits_k[..., m_slots : m_slots + b_len], 0.0)
    g_l_birth = g_logits_k[..., -1]

    g_s_k_mem = g_l_mem * tau_col
    g_s_k_loc = g_l_loc * tau_col
    g_tau = (
        g_tau_q
        + (g_l_mem * s_k_mem).sum(dim=(1, 2))
        + (g_l_loc * s_k_loc).sum(dim=(1, 2))
        + (g_l_birth * (tau_col.squeeze(-1) / float(d_h))).sum(dim=1)
    )
    g_b_birth = g_l_birth.sum(dim=1)

    # 5. Similarités cosinus blanchies + RoPE inverse sur s_q_loc (bmm #6..#10)
    g_s_kq_mem = torch.where(s_kq_mem_ok, torch.cat((g_s_k_mem, g_s_q_mem), dim=1), 0.0).to(
        mm_dtype
    )
    g_uh_kq_mem = torch.bmm(g_s_kq_mem, uh_m).float()  # bmm #6
    g_uh_m = torch.bmm(g_s_kq_mem.transpose(1, 2), uh_kq_nope).float()  # bmm #7

    g_s_k_loc_mm = torch.where(s_k_loc_ok, g_s_k_loc, 0.0).to(mm_dtype)
    g_uh_k_loc = torch.bmm(g_s_k_loc_mm + g_s_k_loc_mm.transpose(1, 2), uh_k).float()  # bmm #8

    g_s_q_loc_mm = torch.where(s_q_loc_ok, g_s_q_loc, 0.0).to(mm_dtype)
    g_uq_r_full = torch.bmm(g_s_q_loc_mm, uh_k_rot).float()  # bmm #9
    g_uk_r_full = torch.bmm(g_s_q_loc_mm.transpose(1, 2), uh_q_rot).float()  # bmm #10
    if has_rot:
        g_uh_q_rot, g_theta_q = _rotate_partial_bwd(g_uq_r_full, uh_q_rot, cos_t, sin_t)
        g_uh_k_rot, g_theta_k = _rotate_partial_bwd(g_uk_r_full, uh_k_rot, cos_t, sin_t)
        g_theta = g_theta_q + g_theta_k
        dg_omega = (g_theta * (pos.float().view(1, b_len, 1) * phi_rot.float().view(1, 1, -1))).sum(
            dim=(1, 2)
        )
    else:
        g_uh_q_rot = g_uq_r_full
        g_uh_k_rot = g_uk_r_full
        dg_omega = torch.zeros((bh,), device=q_c.device, dtype=torch.float32)

    g_uh_q = g_uh_kq_mem[:, b_len:, :] + g_uh_q_rot
    g_uh_k = g_uh_kq_mem[:, :b_len, :] + g_uh_k_loc + g_uh_k_rot
    g_uh_qkm = torch.cat((g_uh_q, g_uh_k, g_uh_m), dim=1)

    # 6. Normalisation + projection blanchie u_qkm = x_qkm @ W_T (bmm #11, W_T détaché)
    uh_f = uh_qkm.float()
    proj = (g_uh_qkm * uh_f).sum(dim=-1, keepdim=True) * uh_f
    g_u_qkm = (g_uh_qkm - torch.where(u_norm_ok, proj, 0.0)) * u_inv_norm
    g_x_qkm = torch.bmm(g_u_qkm.to(mm_dtype), wt_mm.transpose(1, 2)).float()  # bmm #11
    g_q_c = g_x_qkm[:, :b_len, :].to(q_c.dtype)
    g_k_c = (g_k_c_post + g_x_qkm[:, b_len : 2 * b_len, :]).to(k_c.dtype)
    g_k_prev = g_k_prev_post + g_x_qkm[:, 2 * b_len :, :]
    return (
        g_q_c,
        g_k_c,
        g_v_c.to(v_c.dtype),
        g_g_f,
        g_a_f,
        g_tau,
        g_b_null,
        g_b_birth,
        dg_omega,
        g_k_prev,
        g_v_prev,
    )


def _bw_vmf_chunk_step_impl(
    q_c: Tensor,
    k_c: Tensor,
    v_c: Tensor,
    g_c: Tensor,
    alpha_c: Tensor,
    k_prev: Tensor,
    v_prev: Tensor,
    sigma_prev: Tensor,
    w_t_prev: Tensor,
    c_prev: Tensor,
    tau: Tensor,
    b_null: Tensor,
    b_birth: Tensor,
    kappa: float,
    *,
    dt: float = 1.0,
    eye: Tensor | None = None,
    eye_b: Tensor | None = None,
    update_whitener: bool = True,
    g_omega: Tensor | None = None,
    phi_rot: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Un bloc complet `Chunk-Parallel BW-vMF-CRP` (`core` + mise à jour SPD `Sigma, W_T`)."""
    y_c, k_new, v_new, c_new, g_eff = _bw_vmf_chunk_core(
        q_c,
        k_c,
        v_c,
        g_c,
        alpha_c,
        k_prev,
        v_prev,
        w_t_prev,
        c_prev,
        tau,
        b_null,
        b_birth,
        kappa,
        g_omega=g_omega,
        phi_rot=phi_rot,
    )
    sigma_new, wt_new = _bw_vmf_update_sigma_whitener(
        sigma_prev,
        k_c,
        g_eff,
        alpha_c,
        kappa,
        dt=dt,
        eye=eye,
        eye_b=eye_b,
        whitener_prev=w_t_prev,
        update_whitener=update_whitener,
    )
    return y_c, k_new, v_new, sigma_new, wt_new, c_new


_COMPILED_CHUNK_CORE_CACHE: dict[tuple[str, torch.dtype, int], object] = {}


_GraphKey = tuple[int, int, int, int, int, int, int, torch.dtype]


class _GraphLease:
    """Bail léger suivi par `weakref.ref` garantissant l'exclusivité d'un runner CUDAGraph."""

    __slots__ = ("__weakref__",)


class _ChunkScanGraphRunner:
    """Runner `torch.cuda.CUDAGraph` full-chunks par couche et signature `(bh,n_full,cs,m,d_h,pe,nr,dt)`.

    Partage un `graph_pool_handle` unique entre `fwd_graph` et `bwd_graph` pour épingler les
    tenseurs sauvegardés directement sans aucune copie `.copy_()` intermédiaire.
    """

    def __init__(
        self, key: _GraphKey, device: torch.device, mm_dtype: torch.dtype, kappa: float
    ) -> None:
        bh, n_full, cs, m_slots, d_h, p_every, n_rot_pairs, _ = key
        self.key = key
        self.bh = bh
        self.n_full = n_full
        self.cs = cs
        self.m_slots = m_slots
        self.d_h = d_h
        self.pe = p_every
        self.n_rot_pairs = n_rot_pairs
        self.kappa = float(kappa)
        self.mm_dtype = mm_dtype
        self.pool = torch.cuda.graph_pool_handle()
        self.fwd_graph = torch.cuda.CUDAGraph()
        self.bwd_graph = torch.cuda.CUDAGraph()
        self.captured = False
        self._lease_ref: weakref.ReferenceType[_GraphLease] | None = None

        self.q_full = torch.empty((n_full, bh, cs, d_h), device=device, dtype=mm_dtype)
        self.k_full = torch.empty_like(self.q_full)
        self.v_full = torch.empty_like(self.q_full)
        self.g_full = torch.empty((n_full, bh, cs), device=device, dtype=torch.float32)
        self.a_full = torch.empty_like(self.g_full)
        self.tau_bh = torch.empty((bh,), device=device, dtype=torch.float32)
        self.bn_bh = torch.empty_like(self.tau_bh)
        self.bb_bh = torch.empty_like(self.tau_bh)
        self.g_omega_bh = torch.empty_like(self.tau_bh)
        self.phi_rot = torch.empty((n_rot_pairs,), device=device, dtype=torch.float32)
        self.k0 = torch.empty((bh, m_slots, d_h), device=device, dtype=torch.float32)
        self.v0 = torch.empty_like(self.k0)
        self.s0 = torch.empty((bh, d_h, d_h), device=device, dtype=torch.float32)
        self.p0 = torch.empty_like(self.s0)
        self.c0 = torch.empty((bh, m_slots), device=device, dtype=torch.float32)
        self.dy_full = torch.empty_like(self.q_full)
        self.dk_fin = torch.empty_like(self.k0)
        self.dv_fin = torch.empty_like(self.k0)
        self.eye = torch.eye(d_h, device=device, dtype=torch.float32)
        self.tril = torch.ones((cs, cs), device=device, dtype=torch.bool).tril(diagonal=-1)

        self._saved: list[
            tuple[
                Tensor,
                Tensor,
                Tensor,
                Tensor,
                Tensor,
                _PreAssignCtx,
                Tensor,
                Tensor,
                Tensor,
                Tensor,
                Tensor,
                _PostAssignCtx,
            ]
        ] = []
        self.y_out: Tensor = torch.empty((bh, n_full, cs, d_h), device=device, dtype=mm_dtype)
        self.k_fin: Tensor = self.k0
        self.v_fin: Tensor = self.v0
        self.s_fin: Tensor = self.s0
        self.p_fin: Tensor = self.p0
        self.c_fin: Tensor = self.c0
        self.dq_out: Tensor = torch.empty_like(self.y_out)
        self.dk_out: Tensor = torch.empty_like(self.y_out)
        self.dv_out: Tensor = torch.empty_like(self.y_out)
        self.dg_out: Tensor = torch.empty((bh, n_full, cs), device=device, dtype=torch.float32)
        self.da_out: Tensor = torch.empty_like(self.dg_out)
        self.dtau_out: Tensor = self.tau_bh
        self.dbn_out: Tensor = self.bn_bh
        self.dbb_out: Tensor = self.bb_bh
        self.dg_omega_out: Tensor = self.g_omega_bh
        self.dk0_out: Tensor = self.k0
        self.dv0_out: Tensor = self.v0

        with torch.no_grad():
            q_val = F.normalize(
                torch.randn((n_full, bh, cs, d_h), device=device, dtype=torch.float32),
                p=2.0,
                dim=-1,
            ).to(mm_dtype)
            k_val = F.normalize(
                torch.randn((n_full, bh, cs, d_h), device=device, dtype=torch.float32),
                p=2.0,
                dim=-1,
            ).to(mm_dtype)
            v_val = F.normalize(
                torch.randn((n_full, bh, cs, d_h), device=device, dtype=torch.float32),
                p=2.0,
                dim=-1,
            ).to(mm_dtype)
            self.q_full.copy_(q_val)
            self.k_full.copy_(k_val)
            self.v_full.copy_(v_val)
            self.g_full.fill_(0.5)
            self.a_full.fill_(0.05)
            self.tau_bh.fill_(8.0)
            self.bn_bh.fill_(0.0)
            self.bb_bh.fill_(0.0)
            self.g_omega_bh.fill_(0.5)
            if n_rot_pairs > 0:
                self.phi_rot.copy_(
                    10000.0
                    ** (
                        -2.0
                        * torch.arange(n_rot_pairs, device=device, dtype=torch.float32)
                        / float(2 * n_rot_pairs)
                    )
                )
            self.k0.copy_(
                F.normalize(
                    torch.randn((bh, m_slots, d_h), device=device, dtype=torch.float32),
                    p=2.0,
                    dim=-1,
                )
            )
            self.v0.copy_(
                F.normalize(
                    torch.randn((bh, m_slots, d_h), device=device, dtype=torch.float32),
                    p=2.0,
                    dim=-1,
                )
            )
            eye_b = self.eye.unsqueeze(0).expand(bh, d_h, d_h)
            self.s0.copy_(eye_b)
            self.p0.copy_(eye_b)
            self.c0.zero_()
            self.dy_full.zero_()
            self.dk_fin.zero_()
            self.dv_fin.zero_()

    def is_leased(self) -> bool:
        """Indique si un `forward` est toujours en attente de son `backward` sur ce runner."""
        return self._lease_ref is not None and self._lease_ref() is not None

    def acquire_lease(self) -> _GraphLease:
        """Prend un bail exclusif sur ce runner (libéré en `backward` ou au GC de `ctx`)."""
        if self.is_leased():
            raise RuntimeError("Bail CUDAGraph déjà actif sur _ChunkScanGraphRunner.")
        lease = _GraphLease()
        self._lease_ref = weakref.ref(lease)
        return lease

    def release_lease(self) -> None:
        """Libère explicitement le bail actif après la fin de `bwd_graph.replay()`."""
        self._lease_ref = None

    def capture(
        self, pre_fn: object, post_fn: object, bwd_post_fn: object, bwd_pre_fn: object
    ) -> None:
        """Échauffe puis capture `fwd_graph` et `bwd_graph` dans un pool CUDA isolé."""
        dev = self.q_full.device
        stream = torch.cuda.Stream(device=dev)  # type: ignore[no-untyped-call]
        stream.wait_stream(torch.cuda.current_stream(dev))
        with (
            torch.cuda.stream(stream),
            torch.no_grad(),
            torch.amp.autocast(device_type=dev.type, enabled=False),
        ):
            for _ in range(3):
                _, pm, pl, pb, ge, pre_c = pre_fn(  # type: ignore[operator]
                    self.q_full[0],
                    self.k_full[0],
                    self.v_full[0],
                    self.g_full[0],
                    self.a_full[0],
                    self.k0,
                    self.v0,
                    self.p0,
                    self.c0,
                    self.tau_bh,
                    self.bn_bh,
                    self.bb_bh,
                    self.g_omega_bh,
                    self.phi_rot,
                    self.tril,
                    self.kappa,
                )
                wa, mi, xs, is_, si = bw_vmf_nilp_assign_fwd(
                    pm, pl, pb, ge, self.c0, use_triton=True
                )
                kn, _, _, sn, post_c = post_fn(  # type: ignore[operator]
                    self.k_full[0],
                    self.v_full[0],
                    ge,
                    self.a_full[0],
                    pre_c[8],
                    wa,
                    si,
                    self.k0,
                    self.v0,
                    self.s0,
                    self.c0,
                    self.eye,
                    self.kappa,
                )
                _ = bw_vmf_cholesky_trsm_64(sn, use_cuda_ext=True, use_triton=True)
                bp = bwd_post_fn(  # type: ignore[operator]
                    self.dk_fin,
                    self.dv_fin,
                    self.k_full[0],
                    self.v_full[0],
                    pre_c[7],
                    self.a_full[0],
                    pre_c[8],
                    self.k0,
                    self.v0,
                    self.c0,
                    wa,
                    si,
                    post_c[0],
                    post_c[1],
                    kn,
                    post_c[2],
                    post_c[3],
                    post_c[4],
                )
                gpm, gpl, gpb = bw_vmf_nilp_assign_bwd(bp[0], wa, mi, xs, is_, si, use_triton=True)
                _ = bwd_pre_fn(  # type: ignore[operator]
                    self.dy_full[0],
                    gpm,
                    gpl,
                    gpb + bp[2],
                    bp[1],
                    *bp[3:],
                    self.q_full[0],
                    self.k_full[0],
                    self.v_full[0],
                    self.g_full[0],
                    self.a_full[0],
                    self.k0,
                    self.v0,
                    self.p0,
                    self.c0,
                    self.tau_bh,
                    self.bn_bh,
                    self.bb_bh,
                    self.g_omega_bh,
                    self.phi_rot,
                    *pre_c[:8],
                    self.tril,
                    self.kappa,
                )
        torch.cuda.current_stream(dev).wait_stream(stream)

        self._saved = []
        y_chunks: list[Tensor] = []
        with (
            torch.cuda.graph(self.fwd_graph, pool=self.pool),
            torch.no_grad(),
            torch.amp.autocast(device_type=dev.type, enabled=False),
        ):
            kc, vc, sc, pc, cc = self.k0, self.v0, self.s0, self.p0, self.c0
            for ci in range(self.n_full):
                k_in, v_in, p_in, c_in = kc, vc, pc, cc
                y_c, pm, pl, pb, ge, pre_c = pre_fn(  # type: ignore[operator]
                    self.q_full[ci],
                    self.k_full[ci],
                    self.v_full[ci],
                    self.g_full[ci],
                    self.a_full[ci],
                    k_in,
                    v_in,
                    p_in,
                    c_in,
                    self.tau_bh,
                    self.bn_bh,
                    self.bb_bh,
                    self.g_omega_bh,
                    self.phi_rot,
                    self.tril,
                    self.kappa,
                )
                wa, mi, xs, is_, si = bw_vmf_nilp_assign_fwd(pm, pl, pb, ge, c_in, use_triton=True)
                kc, vc, cc, sc, post_c = post_fn(  # type: ignore[operator]
                    self.k_full[ci],
                    self.v_full[ci],
                    ge,
                    self.a_full[ci],
                    pre_c[8],
                    wa,
                    si,
                    k_in,
                    v_in,
                    sc,
                    c_in,
                    self.eye,
                    self.kappa,
                )
                if ci == 0 or (ci % self.pe == 0):
                    pc = bw_vmf_cholesky_trsm_64(sc, use_cuda_ext=True, use_triton=True)
                self._saved.append((k_in, v_in, p_in, c_in, kc, pre_c, wa, mi, xs, is_, si, post_c))
                y_chunks.append(y_c)
            self.y_out = torch.stack(y_chunks, dim=1)
            self.k_fin, self.v_fin, self.s_fin, self.p_fin, self.c_fin = kc, vc, sc, pc, cc

        dq_l: list[Tensor] = []
        dk_l: list[Tensor] = []
        dv_l: list[Tensor] = []
        dg_l: list[Tensor] = []
        da_l: list[Tensor] = []
        with (
            torch.cuda.graph(self.bwd_graph, pool=self.pool),
            torch.no_grad(),
            torch.amp.autocast(device_type=dev.type, enabled=False),
        ):
            dkc, dvc = self.dk_fin, self.dv_fin
            dtau = torch.zeros_like(self.tau_bh)
            dbn = torch.zeros_like(self.bn_bh)
            dbb = torch.zeros_like(self.bb_bh)
            dg_omega = torch.zeros_like(self.g_omega_bh)
            for ci in range(self.n_full - 1, -1, -1):
                k_in, v_in, p_in, c_in, k_nxt, pre_c, wa, mi, xs, is_, si, post_c = self._saved[ci]
                bp = bwd_post_fn(  # type: ignore[operator]
                    dkc,
                    dvc,
                    self.k_full[ci],
                    self.v_full[ci],
                    pre_c[7],
                    self.a_full[ci],
                    pre_c[8],
                    k_in,
                    v_in,
                    c_in,
                    wa,
                    si,
                    post_c[0],
                    post_c[1],
                    k_nxt,
                    post_c[2],
                    post_c[3],
                    post_c[4],
                )
                gpm, gpl, gpb = bw_vmf_nilp_assign_bwd(bp[0], wa, mi, xs, is_, si, use_triton=True)
                gr = bwd_pre_fn(  # type: ignore[operator]
                    self.dy_full[ci],
                    gpm,
                    gpl,
                    gpb + bp[2],
                    bp[1],
                    *bp[3:],
                    self.q_full[ci],
                    self.k_full[ci],
                    self.v_full[ci],
                    self.g_full[ci],
                    self.a_full[ci],
                    k_in,
                    v_in,
                    p_in,
                    c_in,
                    self.tau_bh,
                    self.bn_bh,
                    self.bb_bh,
                    self.g_omega_bh,
                    self.phi_rot,
                    *pre_c[:8],
                    self.tril,
                    self.kappa,
                )
                dq_l.append(gr[0])
                dk_l.append(gr[1])
                dv_l.append(gr[2])
                dg_l.append(gr[3])
                da_l.append(gr[4])
                dtau.add_(gr[5])
                dbn.add_(gr[6])
                dbb.add_(gr[7])
                dg_omega.add_(gr[8])
                dkc, dvc = gr[9], gr[10]
            self.dq_out = torch.stack(dq_l[::-1], dim=1)
            self.dk_out = torch.stack(dk_l[::-1], dim=1)
            self.dv_out = torch.stack(dv_l[::-1], dim=1)
            self.dg_out = torch.stack(dg_l[::-1], dim=1)
            self.da_out = torch.stack(da_l[::-1], dim=1)
            self.dtau_out = dtau
            self.dbn_out = dbn
            self.dbb_out = dbb
            self.dg_omega_out = dg_omega
            self.dk0_out = dkc
            self.dv0_out = dvc
        self.captured = True


def _get_chunk_core_fn(
    use_compile: bool, mode: str, dtype: torch.dtype, n_rot_pairs: int = 0
) -> object:
    """Retourne une étape compilable cléée par `(mode, dtype, n_rot_pairs)` (0 noyau dans Dynamo)."""
    fn_map: dict[str, object] = {
        "pre_assign": _bw_vmf_chunk_pre_assign,
        "post_assign": _bw_vmf_chunk_post_assign,
        "bwd_post": _bw_vmf_chunk_bwd_post,
        "bwd_pre": _bw_vmf_chunk_bwd_pre,
    }
    base_fn = fn_map[mode]
    if not use_compile:
        return base_fn
    key = (mode, dtype, int(n_rot_pairs))
    if key not in _COMPILED_CHUNK_CORE_CACHE:
        _COMPILED_CHUNK_CORE_CACHE[key] = torch.compile(base_fn, fullgraph=True, mode="default")  # type: ignore[call-overload]
    return _COMPILED_CHUNK_CORE_CACHE[key]


def bw_vmf_chunk_scan_ref(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    alpha: Tensor,
    tau: Tensor,
    b_null: Tensor,
    b_birth: Tensor,
    init_state: BWVMFChunkState,
    *,
    chunk_size: int = 64,
    kappa: float = 8.0,
    prec_update_every: int = 1,
    g_omega: Tensor | None = None,
    phi_rot: Tensor | None = None,
) -> tuple[Tensor, BWVMFChunkState]:
    """Scan de référence PyTorch non-checkpointé (autograd direct) sur `q, k, v [B_bsz, H, T, d_h]`."""
    bsz, n_heads, seq_len, d_h = q.shape
    m_slots = int(init_state.keys.shape[2])
    bh = bsz * n_heads
    cs = max(1, int(chunk_size))
    p_every = max(1, int(prec_update_every))

    g_omega_use, phi_rot_use = _resolve_rot_params(g_omega, phi_rot, n_heads, q.device)
    q_bh = q.reshape(bh, seq_len, d_h)
    k_bh = k.reshape(bh, seq_len, d_h)
    v_bh = v.reshape(bh, seq_len, d_h)
    g_bh = g.reshape(bh, seq_len)
    a_bh = alpha.reshape(bh, seq_len)
    tau_bh = tau.view(1, n_heads).expand(bsz, n_heads).reshape(bh)
    bn_bh = b_null.view(1, n_heads).expand(bsz, n_heads).reshape(bh)
    bb_bh = b_birth.view(1, n_heads).expand(bsz, n_heads).reshape(bh)
    gw_bh = g_omega_use.view(1, n_heads).expand(bsz, n_heads).reshape(bh)

    k_cur = init_state.keys.reshape(bh, m_slots, d_h)
    v_cur = init_state.values.reshape(bh, m_slots, d_h)
    sig_cur = init_state.sigma.reshape(bh, d_h, d_h)
    wt_cur = init_state.whitener.reshape(bh, d_h, d_h)
    c_cur = init_state.counts.reshape(bh, m_slots)
    eye = torch.eye(d_h, device=q.device, dtype=torch.float32)
    eye_b = eye.unsqueeze(0).expand(bh, d_h, d_h).contiguous()

    ys: list[Tensor] = []
    for ci, t0 in enumerate(range(0, seq_len, cs)):
        t1 = min(seq_len, t0 + cs)
        update_prec = (ci == 0) or (ci % p_every == 0)
        y_c, k_cur, v_cur, sig_cur, wt_cur, c_cur = _bw_vmf_chunk_step_impl(
            q_bh[:, t0:t1],
            k_bh[:, t0:t1],
            v_bh[:, t0:t1],
            g_bh[:, t0:t1],
            a_bh[:, t0:t1],
            k_cur,
            v_cur,
            sig_cur,
            wt_cur,
            c_cur,
            tau_bh,
            bn_bh,
            bb_bh,
            kappa,
            eye=eye,
            eye_b=eye_b,
            update_whitener=update_prec,
            g_omega=gw_bh,
            phi_rot=phi_rot_use,
        )
        ys.append(y_c)

    y_out = torch.cat(ys, dim=1).reshape(bsz, n_heads, seq_len, d_h)
    fin = BWVMFChunkState(
        keys=k_cur.reshape(bsz, n_heads, m_slots, d_h),
        values=v_cur.reshape(bsz, n_heads, m_slots, d_h),
        sigma=sig_cur.reshape(bsz, n_heads, d_h, d_h),
        whitener=wt_cur.reshape(bsz, n_heads, d_h, d_h),
        counts=c_cur.reshape(bsz, n_heads, m_slots),
    )
    return y_out, fin


def _bw_vmf_chunk_scan_eval_compiled(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    alpha: Tensor,
    tau: Tensor,
    b_null: Tensor,
    b_birth: Tensor,
    g_omega: Tensor,
    phi_rot: Tensor,
    init_state: BWVMFChunkState,
    *,
    chunk_size: int,
    kappa: float,
    use_compile: bool,
    use_kernels: bool = True,
    prec_update_every: int = 1,
) -> tuple[Tensor, BWVMFChunkState]:
    """Scan inférence rapide (`no_grad`) 3 étapes avec `B1`/`B2` hors `torch.compile`."""
    bsz, n_heads, seq_len, d_h = q.shape
    m_slots = int(init_state.keys.shape[2])
    bh = bsz * n_heads
    cs = max(1, int(chunk_size))
    p_every = max(1, int(prec_update_every))
    n_full = seq_len // cs
    t_full = n_full * cs
    n_rot_pairs = int(phi_rot.shape[0])

    q_bh = q.contiguous().reshape(bh, seq_len, d_h)
    k_bh = k.contiguous().reshape(bh, seq_len, d_h)
    v_bh = v.contiguous().reshape(bh, seq_len, d_h)
    g_bh = g.float().contiguous().reshape(bh, seq_len)
    a_bh = alpha.float().contiguous().reshape(bh, seq_len)
    tau_bh = tau.float().view(1, n_heads).expand(bsz, n_heads).contiguous().reshape(bh)
    bn_bh = b_null.float().view(1, n_heads).expand(bsz, n_heads).contiguous().reshape(bh)
    bb_bh = b_birth.float().view(1, n_heads).expand(bsz, n_heads).contiguous().reshape(bh)
    gw_bh = g_omega.float().view(1, n_heads).expand(bsz, n_heads).contiguous().reshape(bh)
    pr_f = phi_rot.float().contiguous()

    k_cur = init_state.keys.float().contiguous().reshape(bh, m_slots, d_h)
    v_cur = init_state.values.float().contiguous().reshape(bh, m_slots, d_h)
    sig_cur = init_state.sigma.float().contiguous().reshape(bh, d_h, d_h)
    wt_cur = init_state.whitener.float().contiguous().reshape(bh, d_h, d_h)
    c_cur = init_state.counts.float().contiguous().reshape(bh, m_slots)
    eye = torch.eye(d_h, device=q.device, dtype=torch.float32)
    y_out = torch.empty((bh, seq_len, d_h), device=q.device, dtype=q.dtype)

    # Compile sur séquences >= 2 blocs (eval T=4096 B=1 rapide) ; garde DiaBLa court eager
    compile_active = bool(use_compile and q.is_cuda and (bh >= 32 or n_full >= 2))
    pre_fn = _get_chunk_core_fn(compile_active, "pre_assign", q.dtype, n_rot_pairs)
    post_fn = _get_chunk_core_fn(compile_active, "post_assign", q.dtype, n_rot_pairs)
    with torch.no_grad():
        if n_full > 0:
            tril_cs = torch.ones((cs, cs), device=q.device, dtype=torch.bool).tril(diagonal=-1)
            q_full = q_bh[:, :t_full].view(bh, n_full, cs, d_h).transpose(0, 1).contiguous()
            k_full = k_bh[:, :t_full].view(bh, n_full, cs, d_h).transpose(0, 1).contiguous()
            v_full = v_bh[:, :t_full].view(bh, n_full, cs, d_h).transpose(0, 1).contiguous()
            g_full = g_bh[:, :t_full].view(bh, n_full, cs).transpose(0, 1).contiguous()
            a_full = a_bh[:, :t_full].view(bh, n_full, cs).transpose(0, 1).contiguous()
            y_full = torch.empty((n_full, bh, cs, d_h), device=q.device, dtype=q.dtype)
            for ci in range(n_full):
                y_c, p_mem, p_loc, p_birth, g_eff, _ = pre_fn(  # type: ignore[operator]
                    q_full[ci],
                    k_full[ci],
                    v_full[ci],
                    g_full[ci],
                    a_full[ci],
                    k_cur,
                    v_cur,
                    wt_cur,
                    c_cur,
                    tau_bh,
                    bn_bh,
                    bb_bh,
                    gw_bh,
                    pr_f,
                    tril_cs,
                    kappa,
                )
                w_assign, _, _, _, slot_idx = bw_vmf_nilp_assign_fwd(
                    p_mem, p_loc, p_birth, g_eff, c_cur, use_triton=use_kernels
                )
                k_cur, v_cur, c_cur, sig_cur, _ = post_fn(  # type: ignore[operator]
                    k_full[ci],
                    v_full[ci],
                    g_eff,
                    a_full[ci],
                    p_birth,
                    w_assign,
                    slot_idx,
                    k_cur,
                    v_cur,
                    sig_cur,
                    c_cur,
                    eye,
                    kappa,
                )
                if ci == 0 or (ci % p_every == 0):
                    wt_cur = bw_vmf_cholesky_trsm_64(
                        sig_cur, use_cuda_ext=use_kernels, use_triton=use_kernels
                    )
                y_full[ci].copy_(y_c)
            y_out[:, :t_full].copy_(y_full.transpose(0, 1).reshape(bh, t_full, d_h))
        if t_full < seq_len:
            ci = n_full
            t_len = seq_len - t_full
            tril_t = torch.ones((t_len, t_len), device=q.device, dtype=torch.bool).tril(diagonal=-1)
            kt_c = k_bh[:, t_full:].contiguous()
            vt_c = v_bh[:, t_full:].contiguous()
            at_c = a_bh[:, t_full:].contiguous()
            y_c, p_mem, p_loc, p_birth, g_eff, _ = _bw_vmf_chunk_pre_assign(
                q_bh[:, t_full:].contiguous(),
                kt_c,
                vt_c,
                g_bh[:, t_full:].contiguous(),
                at_c,
                k_cur,
                v_cur,
                wt_cur,
                c_cur,
                tau_bh,
                bn_bh,
                bb_bh,
                gw_bh,
                pr_f,
                tril_t,
                kappa,
            )
            w_assign, _, _, _, slot_idx = bw_vmf_nilp_assign_fwd(
                p_mem, p_loc, p_birth, g_eff, c_cur, use_triton=use_kernels
            )
            k_cur, v_cur, c_cur, sig_cur, _ = _bw_vmf_chunk_post_assign(
                kt_c,
                vt_c,
                g_eff,
                at_c,
                p_birth,
                w_assign,
                slot_idx,
                k_cur,
                v_cur,
                sig_cur,
                c_cur,
                eye,
                kappa,
            )
            if ci == 0 or (ci % p_every == 0):
                wt_cur = bw_vmf_cholesky_trsm_64(
                    sig_cur, use_cuda_ext=use_kernels, use_triton=use_kernels
                )
            y_out[:, t_full:].copy_(y_c)
    fin = BWVMFChunkState(
        keys=k_cur.reshape(bsz, n_heads, m_slots, d_h),
        values=v_cur.reshape(bsz, n_heads, m_slots, d_h),
        sigma=sig_cur.reshape(bsz, n_heads, d_h, d_h),
        whitener=wt_cur.reshape(bsz, n_heads, d_h, d_h),
        counts=c_cur.reshape(bsz, n_heads, m_slots),
    )
    return y_out.reshape(bsz, n_heads, seq_len, d_h), fin


class _BWVMFChunkAutogradFn(torch.autograd.Function):
    """Autograd 3 étapes avec `B1`/`B2` hors `torch.compile` (13 `bmm`, 0 `autograd.grad`)."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        alpha: Tensor,
        tau: Tensor,
        b_null: Tensor,
        b_birth: Tensor,
        g_omega: Tensor,
        phi_rot: Tensor,
        k_init: Tensor,
        v_init: Tensor,
        sigma_init: Tensor,
        p_init: Tensor,
        c_init: Tensor,
        chunk_size: int,
        kappa: float,
        use_compile: bool,
        use_kernels: bool,
        prec_update_every: int,
        graph_cache: dict[_GraphKey, _ChunkScanGraphRunner] | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        ctx.set_materialize_grads(False)
        bsz, n_heads, seq_len, d_h = q.shape
        m_slots = int(k_init.shape[2])
        bh = bsz * n_heads
        cs = max(1, int(chunk_size))
        p_every = max(1, int(prec_update_every))
        n_chunks = (seq_len + cs - 1) // cs
        n_full = seq_len // cs
        t_full = n_full * cs
        has_tail = t_full < seq_len
        n_rot_pairs = int(phi_rot.shape[0])

        q_dtype, k_dtype, v_dtype = q.dtype, k.dtype, v.dtype
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if (q.is_cuda and torch.is_autocast_enabled("cuda"))
            else q.dtype
        )
        compile_active = bool(use_compile and q.is_cuda)
        ctx._graph_runner = None  # type: ignore[attr-defined]
        ctx._graph_lease = None  # type: ignore[attr-defined]

        can_graph = (
            graph_cache is not None
            and q.is_cuda
            and compile_active
            and bool(use_kernels)
            and n_full > 0
            and not has_tail
            and cs == 64
            and m_slots == 64
            and d_h == 64
            and not torch.cuda.is_current_stream_capturing()
            and (is_cuda_ext_loaded() or TRITON_AVAILABLE)
        )
        if can_graph:
            assert graph_cache is not None
            g_key: _GraphKey = (bh, n_full, cs, m_slots, d_h, p_every, n_rot_pairs, mm_dtype)
            runner = graph_cache.get(g_key)
            if runner is None:
                runner = _ChunkScanGraphRunner(g_key, q.device, mm_dtype, float(kappa))
            if not runner.is_leased():
                if not runner.captured:
                    runner.capture(
                        _get_chunk_core_fn(True, "pre_assign", mm_dtype, n_rot_pairs),
                        _get_chunk_core_fn(True, "post_assign", mm_dtype, n_rot_pairs),
                        _get_chunk_core_fn(True, "bwd_post", mm_dtype, n_rot_pairs),
                        _get_chunk_core_fn(True, "bwd_pre", mm_dtype, n_rot_pairs),
                    )
                    graph_cache[g_key] = runner
                with torch.no_grad():
                    runner.q_full.copy_(
                        q.to(mm_dtype).contiguous().view(bh, n_full, cs, d_h).transpose(0, 1)
                    )
                    runner.k_full.copy_(
                        k.to(mm_dtype).contiguous().view(bh, n_full, cs, d_h).transpose(0, 1)
                    )
                    runner.v_full.copy_(
                        v.to(mm_dtype).contiguous().view(bh, n_full, cs, d_h).transpose(0, 1)
                    )
                    runner.g_full.copy_(g.float().contiguous().view(bh, n_full, cs).transpose(0, 1))
                    runner.a_full.copy_(
                        alpha.float().contiguous().view(bh, n_full, cs).transpose(0, 1)
                    )
                    runner.tau_bh.copy_(
                        tau.float().view(1, n_heads).expand(bsz, n_heads).reshape(bh)
                    )
                    runner.bn_bh.copy_(
                        b_null.float().view(1, n_heads).expand(bsz, n_heads).reshape(bh)
                    )
                    runner.bb_bh.copy_(
                        b_birth.float().view(1, n_heads).expand(bsz, n_heads).reshape(bh)
                    )
                    runner.g_omega_bh.copy_(
                        g_omega.float().view(1, n_heads).expand(bsz, n_heads).reshape(bh)
                    )
                    if n_rot_pairs > 0:
                        runner.phi_rot.copy_(phi_rot.float())
                    runner.k0.copy_(k_init.float().reshape(bh, m_slots, d_h))
                    runner.v0.copy_(v_init.float().reshape(bh, m_slots, d_h))
                    runner.s0.copy_(sigma_init.float().reshape(bh, d_h, d_h))
                    runner.p0.copy_(p_init.float().reshape(bh, d_h, d_h))
                    runner.c0.copy_(c_init.float().reshape(bh, m_slots))
                    runner.fwd_graph.replay()
                    y_v = runner.y_out.clone().reshape(bsz, n_heads, seq_len, d_h).to(q_dtype)
                    kf_v = runner.k_fin.clone().reshape(bsz, n_heads, m_slots, d_h)
                    vf_v = runner.v_fin.clone().reshape(bsz, n_heads, m_slots, d_h)
                    sf_v = runner.s_fin.clone().reshape(bsz, n_heads, d_h, d_h)
                    pf_v = runner.p_fin.clone().reshape(bsz, n_heads, d_h, d_h)
                    cf_v = runner.c_fin.clone().reshape(bsz, n_heads, m_slots)
                ctx._graph_runner = runner  # type: ignore[attr-defined]
                ctx._graph_lease = runner.acquire_lease()  # type: ignore[attr-defined]
                ctx._graph_meta = (  # type: ignore[attr-defined]
                    bsz,
                    n_heads,
                    seq_len,
                    m_slots,
                    d_h,
                    cs,
                    n_full,
                    tuple(tau.shape),
                    tuple(b_null.shape),
                    tuple(b_birth.shape),
                    tuple(g_omega.shape),
                    q_dtype,
                    k_dtype,
                    v_dtype,
                )
                ctx.mark_non_differentiable(sf_v, pf_v, cf_v)
                return y_v, kf_v, vf_v, sf_v, pf_v, cf_v
        q_bh = q.to(mm_dtype).contiguous().reshape(bh, seq_len, d_h)
        k_bh = k.to(mm_dtype).contiguous().reshape(bh, seq_len, d_h)
        v_bh = v.to(mm_dtype).contiguous().reshape(bh, seq_len, d_h)
        g_bh = g.float().contiguous().reshape(bh, seq_len)
        a_bh = alpha.float().contiguous().reshape(bh, seq_len)
        tau_bh = tau.float().view(1, n_heads).expand(bsz, n_heads).contiguous().reshape(bh)
        bn_bh = b_null.float().view(1, n_heads).expand(bsz, n_heads).contiguous().reshape(bh)
        bb_bh = b_birth.float().view(1, n_heads).expand(bsz, n_heads).contiguous().reshape(bh)
        gw_bh = g_omega.float().view(1, n_heads).expand(bsz, n_heads).contiguous().reshape(bh)
        pr_f = phi_rot.float().contiguous()

        k_cur = k_init.float().contiguous().reshape(bh, m_slots, d_h)
        v_cur = v_init.float().contiguous().reshape(bh, m_slots, d_h)
        sig_cur = sigma_init.float().contiguous().reshape(bh, d_h, d_h)
        p_cur = p_init.float().contiguous().reshape(bh, d_h, d_h)
        c_cur = c_init.float().contiguous().reshape(bh, m_slots)

        k_ckpt = torch.empty((n_chunks + 1, bh, m_slots, d_h), device=q.device, dtype=torch.float32)
        v_ckpt = torch.empty((n_chunks, bh, m_slots, d_h), device=q.device, dtype=torch.float32)
        p_ckpt = torch.empty((n_chunks, bh, d_h, d_h), device=q.device, dtype=torch.float32)
        c_ckpt = torch.empty((n_chunks, bh, m_slots), device=q.device, dtype=torch.float32)
        y_out = torch.empty((bh, seq_len, d_h), device=q.device, dtype=mm_dtype)
        eye = torch.eye(d_h, device=q.device, dtype=torch.float32)

        saved_full: list[Tensor] = []
        q_full: Tensor | None = None
        k_full: Tensor | None = None
        v_full: Tensor | None = None
        g_full: Tensor | None = None
        a_full: Tensor | None = None
        y_full: Tensor | None = None
        if n_full > 0:
            q_full = q_bh[:, :t_full].view(bh, n_full, cs, d_h).transpose(0, 1).contiguous()
            k_full = k_bh[:, :t_full].view(bh, n_full, cs, d_h).transpose(0, 1).contiguous()
            v_full = v_bh[:, :t_full].view(bh, n_full, cs, d_h).transpose(0, 1).contiguous()
            g_full = g_bh[:, :t_full].view(bh, n_full, cs).transpose(0, 1).contiguous()
            a_full = a_bh[:, :t_full].view(bh, n_full, cs).transpose(0, 1).contiguous()
            y_full = torch.empty((n_full, bh, cs, d_h), device=q.device, dtype=mm_dtype)
            # Pré-allocation contiguë des 19 tenseurs sauvegardés (9 pre + 5 B1 + 5 post)
            saved_full = [
                # pre [0..8] : uh_qkm, u_inv_norm, u_norm_ok, probs_k, a_all, v_hat, sigma_c, g_eff, p_birth
                torch.empty((n_full, bh, 2 * cs + m_slots, d_h), device=q.device, dtype=mm_dtype),
                torch.empty(
                    (n_full, bh, 2 * cs + m_slots, 1), device=q.device, dtype=torch.float32
                ),
                torch.empty((n_full, bh, 2 * cs + m_slots, 1), device=q.device, dtype=torch.bool),
                torch.empty((n_full, bh, cs, m_slots + cs + 1), device=q.device, dtype=mm_dtype),
                torch.empty((n_full, bh, cs, m_slots + cs + 1), device=q.device, dtype=mm_dtype),
                torch.empty((n_full, bh, cs, d_h), device=q.device, dtype=mm_dtype),
                torch.empty((n_full, bh, cs), device=q.device, dtype=torch.float32),
                torch.empty((n_full, bh, cs), device=q.device, dtype=torch.float32),
                torch.empty((n_full, bh, cs), device=q.device, dtype=torch.float32),
                # B1 [9..13] : m_inv, x_sol, w_assign (FP32 critique près de _WRITE_CAP), inv_s, slot_idx
                torch.empty((n_full, bh, cs, cs), device=q.device, dtype=mm_dtype),
                torch.empty((n_full, bh, cs, m_slots), device=q.device, dtype=mm_dtype),
                torch.empty((n_full, bh, cs, m_slots), device=q.device, dtype=torch.float32),
                torch.empty((n_full, bh, cs), device=q.device, dtype=torch.float32),
                torch.empty((n_full, bh, cs), device=q.device, dtype=torch.uint8),
                # post [14..18] : w_eff, beta_old, inv_nk_norm, c_new, v_new (mm_dtype)
                torch.empty((n_full, bh, cs, m_slots), device=q.device, dtype=torch.float32),
                torch.empty((n_full, bh, m_slots), device=q.device, dtype=torch.float32),
                torch.empty((n_full, bh, m_slots, 1), device=q.device, dtype=torch.float32),
                torch.empty((n_full, bh, m_slots), device=q.device, dtype=torch.float32),
                torch.empty((n_full, bh, m_slots, d_h), device=q.device, dtype=mm_dtype),
            ]

        pre_fn_full = _get_chunk_core_fn(compile_active, "pre_assign", mm_dtype, n_rot_pairs)
        post_fn_full = _get_chunk_core_fn(compile_active, "post_assign", mm_dtype, n_rot_pairs)
        saved_tail: list[Tensor] = []
        with torch.no_grad():
            if n_full > 0:
                tril_cs = torch.ones((cs, cs), device=q.device, dtype=torch.bool).tril(diagonal=-1)
                for ci in range(n_full):
                    assert (
                        q_full is not None
                        and k_full is not None
                        and v_full is not None
                        and g_full is not None
                        and a_full is not None
                        and y_full is not None
                    )
                    k_ckpt[ci].copy_(k_cur)
                    v_ckpt[ci].copy_(v_cur)
                    p_ckpt[ci].copy_(p_cur)
                    c_ckpt[ci].copy_(c_cur)
                    y_c, p_mem, p_loc, p_birth, g_eff, pre_ctx = pre_fn_full(  # type: ignore[operator]
                        q_full[ci],
                        k_full[ci],
                        v_full[ci],
                        g_full[ci],
                        a_full[ci],
                        k_cur,
                        v_cur,
                        p_cur,
                        c_cur,
                        tau_bh,
                        bn_bh,
                        bb_bh,
                        gw_bh,
                        pr_f,
                        tril_cs,
                        kappa,
                    )
                    w_assign, m_inv, x_sol, inv_s, slot_idx = bw_vmf_nilp_assign_fwd(
                        p_mem, p_loc, p_birth, g_eff, c_cur, use_triton=use_kernels
                    )
                    k_cur, v_cur, c_cur, sig_cur, post_ctx = post_fn_full(  # type: ignore[operator]
                        k_full[ci],
                        v_full[ci],
                        g_eff,
                        a_full[ci],
                        pre_ctx[8],
                        w_assign,
                        slot_idx,
                        k_cur,
                        v_cur,
                        sig_cur,
                        c_cur,
                        eye,
                        kappa,
                    )
                    if ci == 0 or (ci % p_every == 0):
                        p_cur = bw_vmf_cholesky_trsm_64(
                            sig_cur, use_cuda_ext=use_kernels, use_triton=use_kernels
                        )
                    for buf, src in zip(
                        saved_full,
                        (*pre_ctx, m_inv, x_sol, w_assign, inv_s, slot_idx, *post_ctx),
                        strict=True,
                    ):
                        buf[ci].copy_(src)
                    y_full[ci].copy_(y_c)
                if y_full is not None:
                    y_out[:, :t_full].copy_(y_full.transpose(0, 1).reshape(bh, t_full, d_h))
            if has_tail:
                ci = n_full
                t_len = seq_len - t_full
                tril_t = torch.ones((t_len, t_len), device=q.device, dtype=torch.bool).tril(
                    diagonal=-1
                )
                k_ckpt[ci].copy_(k_cur)
                v_ckpt[ci].copy_(v_cur)
                p_ckpt[ci].copy_(p_cur)
                c_ckpt[ci].copy_(c_cur)
                qt_c = q_bh[:, t_full:].contiguous()
                kt_c = k_bh[:, t_full:].contiguous()
                vt_c = v_bh[:, t_full:].contiguous()
                gt_c = g_bh[:, t_full:].contiguous()
                at_c = a_bh[:, t_full:].contiguous()
                y_c, p_mem, p_loc, p_birth, g_eff, pre_ctx_t = _bw_vmf_chunk_pre_assign(
                    qt_c,
                    kt_c,
                    vt_c,
                    gt_c,
                    at_c,
                    k_cur,
                    v_cur,
                    p_cur,
                    c_cur,
                    tau_bh,
                    bn_bh,
                    bb_bh,
                    gw_bh,
                    pr_f,
                    tril_t,
                    kappa,
                )
                w_assign, m_inv, x_sol, inv_s, slot_idx = bw_vmf_nilp_assign_fwd(
                    p_mem, p_loc, p_birth, g_eff, c_cur, use_triton=use_kernels
                )
                k_cur, v_cur, c_cur, sig_cur, post_ctx_t = _bw_vmf_chunk_post_assign(
                    kt_c,
                    vt_c,
                    g_eff,
                    at_c,
                    pre_ctx_t[8],
                    w_assign,
                    slot_idx,
                    k_cur,
                    v_cur,
                    sig_cur,
                    c_cur,
                    eye,
                    kappa,
                )
                if ci == 0 or (ci % p_every == 0):
                    p_cur = bw_vmf_cholesky_trsm_64(
                        sig_cur, use_cuda_ext=use_kernels, use_triton=use_kernels
                    )
                saved_tail = [
                    *pre_ctx_t,
                    m_inv.to(mm_dtype),
                    x_sol.to(mm_dtype),
                    w_assign.float(),
                    inv_s,
                    slot_idx,
                    *post_ctx_t,
                ]
                y_out[:, t_full:].copy_(y_c)
            k_ckpt[n_chunks].copy_(k_cur)

        ctx.save_for_backward(
            q_bh,
            k_bh,
            v_bh,
            g_bh,
            a_bh,
            tau_bh,
            bn_bh,
            bb_bh,
            gw_bh,
            pr_f,
            k_ckpt,
            v_ckpt,
            p_ckpt,
            c_ckpt,
            *saved_full,
            *saved_tail,
        )
        ctx.meta = (  # type: ignore[attr-defined]
            bsz,
            n_heads,
            seq_len,
            m_slots,
            d_h,
            cs,
            float(kappa),
            compile_active,
            bool(use_kernels),
            tuple(tau.shape),
            tuple(b_null.shape),
            tuple(b_birth.shape),
            tuple(g_omega.shape),
            n_full > 0,
            has_tail,
            q_dtype,
            k_dtype,
            v_dtype,
        )
        y_v = y_out.reshape(bsz, n_heads, seq_len, d_h).to(q_dtype)
        kf_v = k_cur.reshape(bsz, n_heads, m_slots, d_h)
        vf_v = v_cur.reshape(bsz, n_heads, m_slots, d_h)
        sf_v = sig_cur.reshape(bsz, n_heads, d_h, d_h)
        pf_v = p_cur.reshape(bsz, n_heads, d_h, d_h)
        cf_v = c_cur.reshape(bsz, n_heads, m_slots)
        ctx.mark_non_differentiable(sf_v, pf_v, cf_v)
        return y_v, kf_v, vf_v, sf_v, pf_v, cf_v

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        dy: Tensor | None,
        d_k_fin: Tensor | None,
        d_v_fin: Tensor | None,
        d_s_fin: Tensor | None,
        d_p_fin: Tensor | None,
        d_c_fin: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        del d_s_fin, d_p_fin, d_c_fin
        runner: _ChunkScanGraphRunner | None = getattr(ctx, "_graph_runner", None)
        if runner is not None:
            (
                bsz,
                n_heads,
                seq_len,
                m_slots,
                d_h,
                cs,
                n_full,
                tau_shape,
                bn_shape,
                bb_shape,
                gw_shape,
                q_dtype,
                k_dtype,
                v_dtype,
            ) = ctx._graph_meta  # type: ignore[attr-defined]
            bh = bsz * n_heads
            try:
                with torch.no_grad():
                    if dy is None:
                        runner.dy_full.zero_()
                    else:
                        runner.dy_full.copy_(
                            dy.to(runner.mm_dtype)
                            .contiguous()
                            .view(bh, n_full, cs, d_h)
                            .transpose(0, 1)
                        )
                    if d_k_fin is None:
                        runner.dk_fin.zero_()
                    else:
                        runner.dk_fin.copy_(d_k_fin.float().reshape(bh, m_slots, d_h))
                    if d_v_fin is None:
                        runner.dv_fin.zero_()
                    else:
                        runner.dv_fin.copy_(d_v_fin.float().reshape(bh, m_slots, d_h))
                    runner.bwd_graph.replay()
                    dq_g = runner.dq_out.clone().reshape(bsz, n_heads, seq_len, d_h).to(q_dtype)
                    dk_g = runner.dk_out.clone().reshape(bsz, n_heads, seq_len, d_h).to(k_dtype)
                    dv_g = runner.dv_out.clone().reshape(bsz, n_heads, seq_len, d_h).to(v_dtype)
                    dg_g = runner.dg_out.clone().reshape(bsz, n_heads, seq_len)
                    da_g = runner.da_out.clone().reshape(bsz, n_heads, seq_len)
                    dtau_g = (
                        runner.dtau_out.clone().view(bsz, n_heads).sum(dim=0).view(tau_shape)
                        if ctx.needs_input_grad[5]  # type: ignore[attr-defined]
                        else None
                    )
                    dbn_g = (
                        runner.dbn_out.clone().view(bsz, n_heads).sum(dim=0).view(bn_shape)
                        if ctx.needs_input_grad[6]  # type: ignore[attr-defined]
                        else None
                    )
                    dbb_g = (
                        runner.dbb_out.clone().view(bsz, n_heads).sum(dim=0).view(bb_shape)
                        if ctx.needs_input_grad[7]  # type: ignore[attr-defined]
                        else None
                    )
                    dgw_g = (
                        runner.dg_omega_out.clone().view(bsz, n_heads).sum(dim=0).view(gw_shape)
                        if ctx.needs_input_grad[8]  # type: ignore[attr-defined]
                        else None
                    )
                    dk0_g = runner.dk0_out.clone().reshape(bsz, n_heads, m_slots, d_h)
                    dv0_g = runner.dv0_out.clone().reshape(bsz, n_heads, m_slots, d_h)
            finally:
                runner.release_lease()
                ctx._graph_lease = None  # type: ignore[attr-defined]
                ctx._graph_runner = None  # type: ignore[attr-defined]
            return (
                dq_g,
                dk_g,
                dv_g,
                dg_g,
                da_g,
                dtau_g,
                dbn_g,
                dbb_g,
                dgw_g,
                None,
                dk0_g,
                dv0_g,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        all_saved = ctx.saved_tensors  # type: ignore[attr-defined]
        (
            q_bh,
            k_bh,
            v_bh,
            g_bh,
            a_bh,
            tau_bh,
            bn_bh,
            bb_bh,
            gw_bh,
            pr_f,
            k_ckpt,
            v_ckpt,
            p_ckpt,
            c_ckpt,
        ) = all_saved[:14]
        (
            bsz,
            n_heads,
            seq_len,
            m_slots,
            d_h,
            cs,
            kappa,
            use_compile,
            use_kernels,
            tau_shape,
            bn_shape,
            bb_shape,
            gw_shape,
            n_full_flag,
            has_tail,
            q_dtype,
            k_dtype,
            v_dtype,
        ) = ctx.meta  # type: ignore[attr-defined]
        has_full = n_full_flag
        n_ctx = 19
        offset = 14
        saved_full: tuple[Tensor, ...] = all_saved[offset : offset + n_ctx] if has_full else ()
        if has_full:
            offset += n_ctx
        saved_tail: tuple[Tensor, ...] = all_saved[offset : offset + n_ctx] if has_tail else ()

        bh = bsz * n_heads
        n_full = seq_len // cs
        t_full = n_full * cs
        n_rot_pairs = int(pr_f.shape[0])

        dy_bh = (
            torch.zeros((bh, seq_len, d_h), device=q_bh.device, dtype=q_bh.dtype)
            if dy is None
            else dy.to(q_bh.dtype).contiguous().reshape(bh, seq_len, d_h)
        )
        dk_cur = (
            torch.zeros((bh, m_slots, d_h), device=q_bh.device, dtype=torch.float32)
            if d_k_fin is None
            else d_k_fin.float().contiguous().reshape(bh, m_slots, d_h)
        )
        dv_cur = (
            torch.zeros((bh, m_slots, d_h), device=q_bh.device, dtype=torch.float32)
            if d_v_fin is None
            else d_v_fin.float().contiguous().reshape(bh, m_slots, d_h)
        )

        dq = torch.empty_like(q_bh)
        dk = torch.empty_like(k_bh)
        dv = torch.empty_like(v_bh)
        dg = torch.empty_like(g_bh)
        da = torch.empty_like(a_bh)
        dtau_tot = torch.zeros((bh,), device=q_bh.device, dtype=torch.float32)
        dbn_tot = torch.zeros((bh,), device=q_bh.device, dtype=torch.float32)
        dbb_tot = torch.zeros((bh,), device=q_bh.device, dtype=torch.float32)
        dgw_tot = torch.zeros((bh,), device=q_bh.device, dtype=torch.float32)

        bwd_post_fn = _get_chunk_core_fn(use_compile, "bwd_post", q_bh.dtype, n_rot_pairs)
        bwd_pre_fn = _get_chunk_core_fn(use_compile, "bwd_pre", q_bh.dtype, n_rot_pairs)
        with torch.no_grad():
            if has_tail:
                ci = n_full
                t_len = seq_len - t_full
                tril_t = torch.ones((t_len, t_len), device=q_bh.device, dtype=torch.bool).tril(
                    diagonal=-1
                )
                pre_t = saved_tail[:9]
                m_inv_t, x_sol_t, w_assign_t, inv_s_t, slot_idx_t = saved_tail[9:14]
                post_t = saved_tail[14:]
                g_wa, g_ge_p, g_pb_p, g_ag_w, g_kc_p, g_vc_p, g_kp_p, g_vp_p = (
                    _bw_vmf_chunk_bwd_post(
                        dk_cur,
                        dv_cur,
                        k_bh[:, t_full:].contiguous(),
                        v_bh[:, t_full:].contiguous(),
                        pre_t[7],
                        a_bh[:, t_full:].contiguous(),
                        pre_t[8],
                        k_ckpt[ci],
                        v_ckpt[ci],
                        c_ckpt[ci],
                        w_assign_t,
                        slot_idx_t,
                        post_t[0],
                        post_t[1],
                        k_ckpt[ci + 1],
                        post_t[2],
                        post_t[3],
                        post_t[4],
                    )
                )
                g_pm, g_pl, g_pb = bw_vmf_nilp_assign_bwd(
                    g_wa,
                    w_assign_t,
                    m_inv_t,
                    x_sol_t,
                    inv_s_t,
                    slot_idx_t,
                    use_triton=use_kernels,
                )
                g_res = _bw_vmf_chunk_bwd_pre(
                    dy_bh[:, t_full:].contiguous(),
                    g_pm,
                    g_pl,
                    g_pb + g_pb_p,
                    g_ge_p,
                    g_ag_w,
                    g_kc_p,
                    g_vc_p,
                    g_kp_p,
                    g_vp_p,
                    q_bh[:, t_full:].contiguous(),
                    k_bh[:, t_full:].contiguous(),
                    v_bh[:, t_full:].contiguous(),
                    g_bh[:, t_full:].contiguous(),
                    a_bh[:, t_full:].contiguous(),
                    k_ckpt[ci],
                    v_ckpt[ci],
                    p_ckpt[ci],
                    c_ckpt[ci],
                    tau_bh,
                    bn_bh,
                    bb_bh,
                    gw_bh,
                    pr_f,
                    pre_t[0],
                    pre_t[1],
                    pre_t[2],
                    pre_t[3],
                    pre_t[4],
                    pre_t[5],
                    pre_t[6],
                    pre_t[7],
                    tril_t,
                    kappa,
                )
                dq[:, t_full:].copy_(g_res[0])
                dk[:, t_full:].copy_(g_res[1])
                dv[:, t_full:].copy_(g_res[2])
                dg[:, t_full:].copy_(g_res[3])
                da[:, t_full:].copy_(g_res[4])
                dtau_tot.add_(g_res[5])
                dbn_tot.add_(g_res[6])
                dbb_tot.add_(g_res[7])
                dgw_tot.add_(g_res[8])
                dk_cur = g_res[9]
                dv_cur = g_res[10]

            if has_full:
                q_full = q_bh[:, :t_full].view(bh, n_full, cs, d_h).transpose(0, 1).contiguous()
                k_full = k_bh[:, :t_full].view(bh, n_full, cs, d_h).transpose(0, 1).contiguous()
                v_full = v_bh[:, :t_full].view(bh, n_full, cs, d_h).transpose(0, 1).contiguous()
                g_full = g_bh[:, :t_full].view(bh, n_full, cs).transpose(0, 1).contiguous()
                a_full = a_bh[:, :t_full].view(bh, n_full, cs).transpose(0, 1).contiguous()
                dy_full = dy_bh[:, :t_full].view(bh, n_full, cs, d_h).transpose(0, 1).contiguous()
                dq_full = torch.empty((n_full, bh, cs, d_h), device=q_bh.device, dtype=q_bh.dtype)
                dk_full = torch.empty((n_full, bh, cs, d_h), device=q_bh.device, dtype=k_bh.dtype)
                dv_full = torch.empty((n_full, bh, cs, d_h), device=q_bh.device, dtype=v_bh.dtype)
                dg_full = torch.empty((n_full, bh, cs), device=q_bh.device, dtype=g_bh.dtype)
                da_full = torch.empty((n_full, bh, cs), device=q_bh.device, dtype=a_bh.dtype)
                tril_cs = torch.ones((cs, cs), device=q_bh.device, dtype=torch.bool).tril(
                    diagonal=-1
                )

                for ci in range(n_full - 1, -1, -1):
                    g_wa, g_ge_p, g_pb_p, g_ag_w, g_kc_p, g_vc_p, g_kp_p, g_vp_p = bwd_post_fn(  # type: ignore[operator]
                        dk_cur,
                        dv_cur,
                        k_full[ci],
                        v_full[ci],
                        saved_full[7][ci],
                        a_full[ci],
                        saved_full[8][ci],
                        k_ckpt[ci],
                        v_ckpt[ci],
                        c_ckpt[ci],
                        saved_full[11][ci],
                        saved_full[13][ci],
                        saved_full[14][ci],
                        saved_full[15][ci],
                        k_ckpt[ci + 1],
                        saved_full[16][ci],
                        saved_full[17][ci],
                        saved_full[18][ci],
                    )
                    g_pm, g_pl, g_pb = bw_vmf_nilp_assign_bwd(
                        g_wa,
                        saved_full[11][ci],
                        saved_full[9][ci],
                        saved_full[10][ci],
                        saved_full[12][ci],
                        saved_full[13][ci],
                        use_triton=use_kernels,
                    )
                    g_res = bwd_pre_fn(  # type: ignore[operator]
                        dy_full[ci],
                        g_pm,
                        g_pl,
                        g_pb + g_pb_p,
                        g_ge_p,
                        g_ag_w,
                        g_kc_p,
                        g_vc_p,
                        g_kp_p,
                        g_vp_p,
                        q_full[ci],
                        k_full[ci],
                        v_full[ci],
                        g_full[ci],
                        a_full[ci],
                        k_ckpt[ci],
                        v_ckpt[ci],
                        p_ckpt[ci],
                        c_ckpt[ci],
                        tau_bh,
                        bn_bh,
                        bb_bh,
                        gw_bh,
                        pr_f,
                        *(buf[ci] for buf in saved_full[:8]),
                        tril_cs,
                        kappa,
                    )
                    dq_full[ci].copy_(g_res[0])
                    dk_full[ci].copy_(g_res[1])
                    dv_full[ci].copy_(g_res[2])
                    dg_full[ci].copy_(g_res[3])
                    da_full[ci].copy_(g_res[4])
                    dtau_tot.add_(g_res[5])
                    dbn_tot.add_(g_res[6])
                    dbb_tot.add_(g_res[7])
                    dgw_tot.add_(g_res[8])
                    dk_cur = g_res[9]
                    dv_cur = g_res[10]

                dq[:, :t_full].copy_(dq_full.transpose(0, 1).reshape(bh, t_full, d_h))
                dk[:, :t_full].copy_(dk_full.transpose(0, 1).reshape(bh, t_full, d_h))
                dv[:, :t_full].copy_(dv_full.transpose(0, 1).reshape(bh, t_full, d_h))
                dg[:, :t_full].copy_(dg_full.transpose(0, 1).reshape(bh, t_full))
                da[:, :t_full].copy_(da_full.transpose(0, 1).reshape(bh, t_full))

        dtau = (
            dtau_tot.view(bsz, n_heads).sum(dim=0).view(tau_shape)
            if ctx.needs_input_grad[5]  # type: ignore[attr-defined]
            else None
        )
        dbn = (
            dbn_tot.view(bsz, n_heads).sum(dim=0).view(bn_shape)
            if ctx.needs_input_grad[6]  # type: ignore[attr-defined]
            else None
        )
        dbb = (
            dbb_tot.view(bsz, n_heads).sum(dim=0).view(bb_shape)
            if ctx.needs_input_grad[7]  # type: ignore[attr-defined]
            else None
        )
        dgw = (
            dgw_tot.view(bsz, n_heads).sum(dim=0).view(gw_shape)
            if ctx.needs_input_grad[8]  # type: ignore[attr-defined]
            else None
        )
        return (
            dq.reshape(bsz, n_heads, seq_len, d_h).to(q_dtype),
            dk.reshape(bsz, n_heads, seq_len, d_h).to(k_dtype),
            dv.reshape(bsz, n_heads, seq_len, d_h).to(v_dtype),
            dg.reshape(bsz, n_heads, seq_len),
            da.reshape(bsz, n_heads, seq_len),
            dtau,
            dbn,
            dbb,
            dgw,
            None,
            dk_cur.reshape(bsz, n_heads, m_slots, d_h),
            dv_cur.reshape(bsz, n_heads, m_slots, d_h),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


@torch.compiler.disable  # type: ignore[untyped-decorator]
def bw_vmf_chunk_scan(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    alpha: Tensor,
    tau: Tensor,
    b_null: Tensor,
    b_birth: Tensor,
    init_state: BWVMFChunkState,
    *,
    chunk_size: int = 64,
    kappa: float = 8.0,
    use_compile: bool = True,
    use_kernels: bool = True,
    prec_update_every: int = 1,
    graph_cache: dict[_GraphKey, _ChunkScanGraphRunner] | None = None,
    g_omega: Tensor | None = None,
    phi_rot: Tensor | None = None,
) -> tuple[Tensor, BWVMFChunkState]:
    """Point d'entrée public du scan `Chunk-Parallel BW-vMF-CRP` (3 étapes + noyaux `B1`/`B2`)."""
    if prec_update_every < 1:
        raise ValueError(f"prec_update_every doit être >= 1 (reçu {prec_update_every})")
    n_heads = int(q.shape[1])
    g_omega_use, phi_rot_use = _resolve_rot_params(g_omega, phi_rot, n_heads, q.device)
    needs_grad = torch.is_grad_enabled() and any(
        t.requires_grad
        for t in (
            q,
            k,
            v,
            g,
            alpha,
            tau,
            b_null,
            b_birth,
            g_omega_use,
            init_state.keys,
            init_state.values,
        )
    )
    if needs_grad:
        y, k_f, v_f, s_f, wt_f, c_f = _BWVMFChunkAutogradFn.apply(
            q,
            k,
            v,
            g,
            alpha,
            tau,
            b_null,
            b_birth,
            g_omega_use,
            phi_rot_use,
            init_state.keys,
            init_state.values,
            init_state.sigma,
            init_state.whitener,
            init_state.counts,
            int(chunk_size),
            float(kappa),
            bool(use_compile),
            bool(use_kernels),
            int(prec_update_every),
            graph_cache,
        )
        return y, BWVMFChunkState(keys=k_f, values=v_f, sigma=s_f, whitener=wt_f, counts=c_f)
    return _bw_vmf_chunk_scan_eval_compiled(
        q,
        k,
        v,
        g,
        alpha,
        tau,
        b_null,
        b_birth,
        g_omega_use,
        phi_rot_use,
        init_state,
        chunk_size=chunk_size,
        kappa=kappa,
        use_compile=use_compile,
        use_kernels=use_kernels,
        prec_update_every=prec_update_every,
    )


class BWVMFChunkLayer(nn.Module):
    """Couche `Chunk-Parallel BW-vMF-CRP` `O(1)` en `T` (Tensor Cores + streaming exact `< 1e-5`)."""

    phi_rot: Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        n_slots: int = 64,
        chunk_size: int = 64,
        kappa: float = 8.0,
        tau_min: float | None = None,
        tau_max: float | None = None,
        tau_init: float | None = None,
        alpha_bias: float = -6.0,
        alpha_bias_range: tuple[float, float] | None = (-8.52, -3.89),
        gate_bias: float = 2.0,
        read_null_init: float = 0.0,
        birth_init: float = 0.0,
        n_eff_layers: int = 8,
        compile_chunk: bool = True,
        use_kernels: bool = True,
        prec_update_every: int = 1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0 or n_slots < 1 or chunk_size < 1 or kappa <= 0.0:
            raise ValueError(
                f"Config BWVMFChunkLayer invalide : d={d_model}, h={n_heads}, M={n_slots}, B={chunk_size}"
            )
        if prec_update_every < 1:
            raise ValueError(f"prec_update_every doit être >= 1 (reçu {prec_update_every})")
        if not (-2.0 < read_null_init < 2.0):
            raise ValueError(f"read_null_init doit être dans (-2, 2) (reçu {read_null_init})")
        if not (-4.0 < birth_init < 4.0):
            raise ValueError(f"birth_init doit être dans (-4, 4) (reçu {birth_init})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        t_min, t_max, t_init = _resolve_tau_bounds(self.head_dim, tau_min, tau_max, tau_init)
        if not (0.0 < t_min < t_init < t_max):
            raise ValueError(f"Bornes tau invalides : min={t_min}, init={t_init}, max={t_max}")
        self.n_slots = n_slots
        self.chunk_size = int(chunk_size)
        self.kappa = float(kappa)
        self.tau_min = t_min
        self.tau_max = t_max
        self.alpha_bias = float(alpha_bias)
        self.alpha_bias_range = alpha_bias_range
        self.compile_chunk = bool(compile_chunk)
        self.use_kernels = bool(use_kernels)
        self.prec_update_every = int(prec_update_every)
        self._graph_cache: dict[_GraphKey, _ChunkScanGraphRunner] = {}

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.w_gates = nn.Linear(d_model, 2 * n_heads, bias=True)

        raw_init = _raw_tau_for_init(t_init, t_min, t_max)
        self.raw_tau = nn.Parameter(torch.full((n_heads,), raw_init, dtype=torch.float32))
        raw_b_init = 2.0 * math.atanh(read_null_init / 2.0)
        self.raw_b_null = nn.Parameter(torch.full((n_heads,), raw_b_init, dtype=torch.float32))
        raw_birth_init = 4.0 * math.atanh(birth_init / 4.0)
        self.raw_b_birth = nn.Parameter(torch.full((n_heads,), raw_birth_init, dtype=torch.float32))
        self.raw_omega = nn.Parameter(torch.zeros((n_heads,), dtype=torch.float32))

        n_rot_pairs = self.head_dim // 4
        self.d_rot = 2 * n_rot_pairs
        if n_rot_pairs > 0:
            phi_rot = 10000.0 ** (
                -2.0 * torch.arange(n_rot_pairs, dtype=torch.float32) / float(self.d_rot)
            )
        else:
            phi_rot = torch.empty((0,), dtype=torch.float32)
        self.register_buffer("phi_rot", phi_rot, persistent=False)

        for lin in (self.w_q, self.w_k, self.w_v):
            nn.init.normal_(lin.weight, std=0.5 / math.sqrt(float(d_model)))
        nn.init.normal_(self.w_o.weight, std=0.02 / math.sqrt(2.0 * float(max(1, n_eff_layers))))
        nn.init.normal_(self.w_gates.weight, std=0.02)
        with torch.no_grad():
            self.w_gates.bias[:n_heads].fill_(float(gate_bias))
            if alpha_bias_range is not None and n_heads > 1:
                lo_a, hi_a = float(alpha_bias_range[0]), float(alpha_bias_range[1])
                self.w_gates.bias[n_heads:].copy_(
                    torch.linspace(
                        lo_a,
                        hi_a,
                        n_heads,
                        device=self.w_gates.bias.device,
                        dtype=self.w_gates.bias.dtype,
                    )
                )
            else:
                self.w_gates.bias[n_heads:].fill_(float(alpha_bias))

    def tau_values(self) -> Tensor:
        """Retourne `tau` par tête dans `(tau_min, tau_max)`."""
        return _tau_bounded(self.raw_tau, self.tau_min, self.tau_max)

    def b_null_values(self) -> Tensor:
        """Retourne `b_null` par tête dans `(-2, 2)`."""
        return 2.0 * torch.tanh(0.5 * self.raw_b_null.float())

    def b_birth_values(self) -> Tensor:
        """Retourne `log alpha_CRP` par tête dans `(-4, 4)`."""
        return 4.0 * torch.tanh(0.25 * self.raw_b_birth.float())

    def g_omega_values(self) -> Tensor:
        """Retourne `g_omega` par tête dans `(0, 1)` pour RoPE partiel intra-bloc."""
        return torch.sigmoid(self.raw_omega.float())

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> BWVMFChunkState:
        """Construit l'état initial `O(1)` (mémoire + anneau local `< B`)."""
        del dtype
        base = bw_vmf_chunk_init_state(
            batch_size, self.n_heads, self.n_slots, self.head_dim, device
        )
        loc_k = torch.zeros(
            (batch_size, self.n_heads, self.chunk_size, self.head_dim),
            device=device,
            dtype=torch.float32,
        )
        loc_v = torch.zeros(
            (batch_size, self.n_heads, self.chunk_size, self.head_dim),
            device=device,
            dtype=torch.float32,
        )
        loc_g = torch.zeros(
            (batch_size, self.n_heads, self.chunk_size), device=device, dtype=torch.float32
        )
        loc_geff = torch.zeros(
            (batch_size, self.n_heads, self.chunk_size), device=device, dtype=torch.float32
        )
        loc_alpha = torch.zeros(
            (batch_size, self.n_heads, self.chunk_size), device=device, dtype=torch.float32
        )
        return BWVMFChunkState(
            keys=base.keys,
            values=base.values,
            sigma=base.sigma,
            whitener=base.whitener,
            counts=base.counts,
            loc_k=loc_k,
            loc_v=loc_v,
            loc_g=loc_g,
            loc_geff=loc_geff,
            loc_alpha=loc_alpha,
            loc_len=0,
        )

    def _mm_dtype(self, x_in: Tensor) -> torch.dtype:
        if x_in.is_cuda and torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda")
        if x_in.is_cuda and x_in.dtype == torch.bfloat16:
            return torch.bfloat16
        return torch.float32

    def _project_inputs(self, x_in: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        bsz, seq_len, _ = x_in.shape
        h, hd = self.n_heads, self.head_dim
        mm_dtype = self._mm_dtype(x_in)
        q_raw, k_raw, v_raw = self.w_q(x_in), self.w_k(x_in), self.w_v(x_in)
        q = F.normalize(
            q_raw.float().view(bsz, seq_len, h, hd).transpose(1, 2), p=2.0, dim=-1, eps=1e-6
        ).to(mm_dtype)
        k = F.normalize(
            k_raw.float().view(bsz, seq_len, h, hd).transpose(1, 2), p=2.0, dim=-1, eps=1e-6
        ).to(mm_dtype)
        v = F.normalize(
            v_raw.float().view(bsz, seq_len, h, hd).transpose(1, 2), p=2.0, dim=-1, eps=1e-6
        ).to(mm_dtype)
        gates = self.w_gates(x_in).float().view(bsz, seq_len, 2, h).permute(0, 3, 1, 2).contiguous()
        g = torch.sigmoid(gates[..., 0])
        alpha = torch.sigmoid(gates[..., 1])
        return q, k, v, g, alpha

    def forward_with_state(
        self,
        x_in: Tensor,
        state: BWVMFChunkState | None = None,
        *,
        read_only: bool = False,
    ) -> tuple[Tensor, BWVMFChunkState]:
        """Exécute `Chunk-Parallel BW-vMF-CRP` sur `[B, T, d]` -> `(out, état)`.

        Avec `read_only=True`, lit uniquement contre l'état figé `(K, V, W_T, c)` sans écriture
        ni mise à jour de `Sigma` (mode `persistent_memory` CLRS `r >= 2`).
        """
        bsz, seq_len, d = x_in.shape
        cur = (
            bw_vmf_chunk_init_state(bsz, self.n_heads, self.n_slots, self.head_dim, x_in.device)
            if state is None
            else state
        )
        if read_only:
            mm_dtype = self._mm_dtype(x_in)
            q_h = F.normalize(
                self.w_q(x_in)
                .float()
                .view(bsz, seq_len, self.n_heads, self.head_dim)
                .transpose(1, 2),
                p=2.0,
                dim=-1,
                eps=1e-6,
            ).to(mm_dtype)
            y_h = _bw_vmf_read_only(
                q_h,
                cur.keys,
                cur.values,
                cur.whitener,
                cur.counts,
                self.tau_values(),
                self.b_null_values(),
            )
            y_bt = y_h.transpose(1, 2).contiguous().reshape(bsz, seq_len, d)
            out_ro: Tensor = self.w_o(y_bt.to(self.w_o.weight.dtype))
            return out_ro, cur

        q, k, v, g, alpha = self._project_inputs(x_in)
        y_h, nxt = bw_vmf_chunk_scan(
            q,
            k,
            v,
            g,
            alpha,
            self.tau_values(),
            self.b_null_values(),
            self.b_birth_values(),
            cur,
            chunk_size=self.chunk_size,
            kappa=self.kappa,
            use_compile=self.compile_chunk,
            use_kernels=self.use_kernels,
            prec_update_every=self.prec_update_every,
            graph_cache=self._graph_cache,
            g_omega=self.g_omega_values(),
            phi_rot=self.phi_rot,
        )
        y_bt = y_h.transpose(1, 2).contiguous().reshape(bsz, seq_len, d)
        out: Tensor = self.w_o(y_bt.to(self.w_o.weight.dtype))
        return out, nxt

    @torch.no_grad()
    def step_decode(self, x_t: Tensor, state: BWVMFChunkState) -> tuple[Tensor, BWVMFChunkState]:
        """Pas incrémental `O(1)` exact (`< 1e-5` vs `forward`), flush tous les `B` tokens."""
        is_2d = x_t.ndim == 2
        x_seq = x_t.unsqueeze(1) if is_2d else x_t
        if x_seq.shape[1] != 1:
            raise ValueError(f"step_decode attend T=1 (reçu {tuple(x_t.shape)})")
        if (
            state.loc_k is None
            or state.loc_v is None
            or state.loc_g is None
            or state.loc_geff is None
            or state.loc_alpha is None
        ):
            raise ValueError("Anneau local manquant dans BWVMFChunkState (utiliser init_state)")
        bsz = int(x_seq.shape[0])
        h, hd = self.n_heads, self.head_dim
        bh = bsz * h
        x_1 = x_seq[:, 0, :]
        q_raw, k_raw, v_raw = self.w_q(x_1), self.w_k(x_1), self.w_v(x_1)

        with torch.amp.autocast(device_type=x_1.device.type, enabled=False):
            q1 = F.normalize(q_raw.float().view(bh, 1, hd), p=2.0, dim=-1, eps=1e-6)
            k1 = F.normalize(k_raw.float().view(bh, 1, hd), p=2.0, dim=-1, eps=1e-6)
            v1 = F.normalize(v_raw.float().view(bh, 1, hd), p=2.0, dim=-1, eps=1e-6)
            gates = (
                self.w_gates(x_1.to(self.w_gates.weight.dtype))
                .float()
                .view(bsz, 2, h)
                .transpose(1, 2)
                .contiguous()
                .view(bh, 2)
            )
            g1 = torch.sigmoid(gates[:, 0:1])
            a1 = torch.sigmoid(gates[:, 1:2])

            tau_bh = self.tau_values().view(1, h).expand(bsz, h).reshape(bh, 1, 1)
            bn_bh = self.b_null_values().view(1, h).expand(bsz, h).reshape(bh, 1, 1)
            bb_bh = self.b_birth_values().view(1, h).expand(bsz, h).reshape(bh, 1, 1)
            g_omega_bh = self.g_omega_values().view(1, h).expand(bsz, h).reshape(bh)
            k_mem = state.keys.float().reshape(bh, self.n_slots, hd)
            v_mem = state.values.float().reshape(bh, self.n_slots, hd)
            wt_m = state.whitener.float().reshape(bh, hd, hd)
            c_mem = state.counts.float().reshape(bh, self.n_slots)

            r = state.loc_len
            u_q = torch.bmm(q1, wt_m)
            u_k1 = torch.bmm(k1, wt_m)
            u_km = torch.bmm(k_mem, wt_m)
            uh_q = u_q * torch.rsqrt((u_q * u_q).sum(-1, keepdim=True).clamp_min(_EPS))
            uh_k1 = u_k1 * torch.rsqrt((u_k1 * u_k1).sum(-1, keepdim=True).clamp_min(_EPS))
            uh_km = u_km * torch.rsqrt((u_km * u_km).sum(-1, keepdim=True).clamp_min(_EPS))

            empty_mem = (c_mem <= 0.0).unsqueeze(1)
            s_k_mem = torch.bmm(uh_k1, uh_km.transpose(1, 2)).clamp(-1.0, 1.0)
            pres_raw = -torch.expm1(-c_mem.clamp_min(0.0))
            log_pres = torch.log(pres_raw.clamp_min(_LOG_EPS)).unsqueeze(1)
            l_mem = torch.where(empty_mem, _NEG_INF, log_pres + tau_bh * s_k_mem)
            m_occ = pres_raw.sum(dim=-1, keepdim=True)

            if r > 0:
                lk_prev = state.loc_k[:, :, :r, :].float().reshape(bh, r, hd)
                lv_prev = state.loc_v[:, :, :r, :].float().reshape(bh, r, hd)
                lg_prev = state.loc_g[:, :, :r].float().reshape(bh, r)
                lge_prev = state.loc_geff[:, :, :r].float().reshape(bh, r)
                u_lk = torch.bmm(lk_prev, wt_m)
                uh_lk = u_lk * torch.rsqrt((u_lk * u_lk).sum(-1, keepdim=True).clamp_min(_EPS))
                s_k_loc = torch.bmm(uh_k1, uh_lk.transpose(1, 2)).clamp(-1.0, 1.0)
                l_loc = torch.where(
                    (lg_prev <= 0.0).unsqueeze(1),
                    _NEG_INF,
                    torch.log(lg_prev.clamp_min(_LOG_EPS)).unsqueeze(1) + tau_bh * s_k_loc,
                )
                k_eff_1 = m_occ + lg_prev.clamp_min(0.0).sum(dim=-1, keepdim=True)
                l_birth = (
                    torch.log(k_eff_1 + 1.0).unsqueeze(-1)
                    + (tau_bh * tau_bh) / (2.0 * float(hd))
                    + bb_bh
                )
                logits_k = torch.cat((l_mem, l_loc, l_birth), dim=-1)
                probs_k = torch.softmax(logits_k, dim=-1)
                p_m = probs_k[..., : self.n_slots]
                p_l = probs_k[..., self.n_slots : self.n_slots + r]
                v_hat = torch.bmm(p_m, v_mem) + torch.bmm(p_l, lv_prev)
            else:
                l_birth = (
                    torch.log(m_occ + 1.0).unsqueeze(-1)
                    + (tau_bh * tau_bh) / (2.0 * float(hd))
                    + bb_bh
                )
                logits_k = torch.cat((l_mem, l_birth), dim=-1)
                probs_k = torch.softmax(logits_k, dim=-1)
                p_m = probs_k[..., : self.n_slots]
                v_hat = torch.bmm(p_m, v_mem)

            sigma_1 = 1.0 - torch.exp((-0.5 * self.kappa) * (v_hat - v1).pow(2).sum(-1))
            g_eff_1 = g1 * sigma_1

            s_q_mem = torch.bmm(uh_q, uh_km.transpose(1, 2)).clamp(-1.0, 1.0)
            ql_null = tau_bh * bn_bh
            if r > 0:
                la_prev = state.loc_alpha[:, :, :r].float().reshape(bh, r)
                a_cum_prev = (la_prev * lge_prev).cumsum(dim=-1)
                a_exc_r = a_cum_prev[:, -1:].unsqueeze(-1)
                decay_loc_r = -(a_cum_prev[:, -1:] - a_cum_prev).clamp_min(0.0).unsqueeze(1)
                ql_mem = torch.where(empty_mem, _NEG_INF, log_pres - a_exc_r + tau_bh * s_q_mem)
                if self.d_rot > 0:
                    pos_q = torch.full((1,), float(r), device=x_1.device, dtype=torch.float32)
                    pos_lk = torch.arange(r, device=x_1.device, dtype=torch.float32)
                    cos_q, sin_q = _rope_angles(g_omega_bh, self.phi_rot, pos_q)
                    cos_lk, sin_lk = _rope_angles(g_omega_bh, self.phi_rot, pos_lk)
                    uh_q_rot = _rotate_partial_fwd(uh_q, cos_q, sin_q)
                    uh_lk_rot = _rotate_partial_fwd(uh_lk, cos_lk, sin_lk)
                else:
                    uh_q_rot, uh_lk_rot = uh_q, uh_lk
                s_q_loc = torch.bmm(uh_q_rot, uh_lk_rot.transpose(1, 2)).clamp(-1.0, 1.0)
                ql_loc = decay_loc_r + tau_bh * s_q_loc
                a_all = torch.softmax(torch.cat((ql_mem, ql_loc, ql_null), dim=-1), dim=-1)
                y_1 = torch.bmm(a_all[..., : self.n_slots], v_mem) + torch.bmm(
                    a_all[..., self.n_slots : self.n_slots + r], lv_prev
                )
            else:
                ql_mem = torch.where(empty_mem, _NEG_INF, log_pres + tau_bh * s_q_mem)
                a_all = torch.softmax(torch.cat((ql_mem, ql_null), dim=-1), dim=-1)
                y_1 = torch.bmm(a_all[..., : self.n_slots], v_mem)

            loc_k = state.loc_k.clone()
            loc_v = state.loc_v.clone()
            loc_g = state.loc_g.clone()
            loc_geff = state.loc_geff.clone()
            loc_alpha = state.loc_alpha.clone()
            loc_k[:, :, r, :].copy_(k1.view(bsz, h, hd).to(loc_k.dtype))
            loc_v[:, :, r, :].copy_(v1.view(bsz, h, hd).to(loc_v.dtype))
            loc_g[:, :, r].copy_(g1.view(bsz, h))
            loc_geff[:, :, r].copy_(g_eff_1.view(bsz, h))
            loc_alpha[:, :, r].copy_(a1.view(bsz, h))

            if r + 1 == self.chunk_size:
                update_prec = (state.chunk_idx == 0) or (
                    state.chunk_idx % self.prec_update_every == 0
                )
                _, k_new, v_new, sig_new, wt_new, c_new = _bw_vmf_chunk_step_impl(
                    loc_k.float().reshape(bh, self.chunk_size, hd),
                    loc_k.float().reshape(bh, self.chunk_size, hd),
                    loc_v.float().reshape(bh, self.chunk_size, hd),
                    loc_g.float().reshape(bh, self.chunk_size),
                    loc_alpha.float().reshape(bh, self.chunk_size),
                    k_mem,
                    v_mem,
                    state.sigma.float().reshape(bh, hd, hd),
                    wt_m,
                    c_mem,
                    tau_bh.view(bh),
                    bn_bh.view(bh),
                    bb_bh.view(bh),
                    self.kappa,
                    update_whitener=update_prec,
                    g_omega=g_omega_bh,
                    phi_rot=self.phi_rot,
                )
                nxt_state = BWVMFChunkState(
                    keys=k_new.reshape(bsz, h, self.n_slots, hd),
                    values=v_new.reshape(bsz, h, self.n_slots, hd),
                    sigma=sig_new.reshape(bsz, h, hd, hd),
                    whitener=wt_new.reshape(bsz, h, hd, hd),
                    counts=c_new.reshape(bsz, h, self.n_slots),
                    loc_k=loc_k,
                    loc_v=loc_v,
                    loc_g=loc_g,
                    loc_geff=loc_geff,
                    loc_alpha=loc_alpha,
                    loc_len=0,
                    chunk_idx=state.chunk_idx + 1,
                )
            else:
                nxt_state = BWVMFChunkState(
                    keys=state.keys,
                    values=state.values,
                    sigma=state.sigma,
                    whitener=state.whitener,
                    counts=state.counts,
                    loc_k=loc_k,
                    loc_v=loc_v,
                    loc_g=loc_g,
                    loc_geff=loc_geff,
                    loc_alpha=loc_alpha,
                    loc_len=r + 1,
                    chunk_idx=state.chunk_idx,
                )

        out_bt = y_1.reshape(bsz, 1, self.d_model)
        out: Tensor = self.w_o(out_bt.to(self.w_o.weight.dtype))
        return (out[:, 0, :] if is_2d else out), nxt_state

    @torch.no_grad()
    def inspect_batch(self, x_in: Tensor) -> tuple[Tensor, Tensor]:
        """Retourne `(g [B, T, H], counts_final [B, H, M])` pour diagnostic."""
        _, _, _, g, _ = self._project_inputs(x_in)
        _, nxt = self.forward_with_state(x_in)
        return g.transpose(1, 2).contiguous(), nxt.counts

    def forward(self, x_in: Tensor) -> Tensor:
        out, _ = self.forward_with_state(x_in)
        return out


class BWVMFChunkBlock(nn.Module):
    """Bloc sphérique pur `BWVMFChunkLayer + SwiGLU` avec `exp_sphere` symétrique (zéro `RMSNorm`)."""

    def __init__(self, cfg: BWVMFChunkConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.scale_rms = math.sqrt(float(cfg.d_sphere))
        self.lam_0 = (
            nn.Parameter(torch.full((1,), float(cfg.lam_0_init))) if cfg.use_x0_skip else None
        )
        t_min, t_max, t_init = cfg.resolved_tau_bounds
        self.mem = BWVMFChunkLayer(
            cfg.d_model,
            cfg.n_heads,
            n_slots=cfg.n_slots,
            chunk_size=cfg.chunk_size,
            kappa=cfg.kappa,
            tau_min=t_min,
            tau_max=t_max,
            tau_init=t_init,
            alpha_bias=cfg.alpha_bias,
            alpha_bias_range=cfg.alpha_bias_range,
            gate_bias=cfg.gate_bias,
            read_null_init=cfg.read_null_init,
            birth_init=cfg.birth_init,
            n_eff_layers=cfg.n_layers * cfg.k_train,
            compile_chunk=cfg.compile_chunk,
            use_kernels=cfg.use_kernels,
            prec_update_every=cfg.prec_update_every,
        )
        std_o = 0.02 / math.sqrt(2.0 * float(max(1, cfg.n_layers * cfg.k_train)))
        self.ff_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.ff_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.ff_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        nn.init.normal_(self.ff_gate.weight, std=0.02)
        nn.init.normal_(self.ff_up.weight, std=0.02)
        nn.init.normal_(self.ff_down.weight, std=std_o)

    def _sphere_to_model(self, st: Tensor) -> Tensor:
        return (self.scale_rms * st.float()).reshape(
            int(st.shape[0]), int(st.shape[1]), self.cfg.d_model
        )

    def _add_anchor(self, x: Tensor, v: Tensor, x0: Tensor | None) -> Tensor:
        if self.lam_0 is not None and x0 is not None:
            return v.float() + self.lam_0.float() * log_sphere(x, x0)
        return v.float()

    def _apply_ff(self, q: Tensor, x0: Tensor | None) -> Tensor:
        n_s, d_s = int(q.shape[-2]), int(q.shape[-1])
        x_q = (self.scale_rms * q.float()).reshape(*q.shape[:-2], self.cfg.d_model)
        x_q = x_q.to(self.ff_gate.weight.dtype)
        h_ff_f = F.silu(self.ff_gate(x_q)).float() * self.ff_up(x_q).float()
        h_klein = h_ff_f * torch.rsqrt(1.0 + h_ff_f.pow(2).mean(dim=-1, keepdim=True))
        v_ff = (
            self.ff_down(h_klein.to(self.ff_down.weight.dtype))
            .float()
            .reshape(*q.shape[:-2], n_s, d_s)
            / self.scale_rms
        )
        return exp_sphere(q, self._add_anchor(q, v_ff, x0))

    def forward_with_state(
        self,
        st: Tensor,
        *,
        x0: Tensor | None = None,
        mem_state: BWVMFChunkState | None = None,
        read_only: bool = False,
    ) -> tuple[Tensor, BWVMFChunkState]:
        bsz, seq_len, n_s, d_s = st.shape
        x_in = self._sphere_to_model(st)
        y_mem, nxt = self.mem.forward_with_state(
            x_in.to(self.mem.w_q.weight.dtype), mem_state, read_only=read_only
        )
        v_mem = y_mem.float().reshape(bsz, seq_len, n_s, d_s) / self.scale_rms
        q = exp_sphere(st, self._add_anchor(st, v_mem, x0))
        return self._apply_ff(q, x0), nxt

    def forward(self, st: Tensor, *, x0: Tensor | None = None) -> Tensor:
        out, _ = self.forward_with_state(st, x0=x0)
        return out

    def step_decode_block(
        self, st_t: Tensor, x0_t: Tensor | None, state: BWVMFChunkState
    ) -> tuple[Tensor, BWVMFChunkState]:
        bsz, n_s, d_s = st_t.shape
        x_in = (self.scale_rms * st_t.float()).reshape(bsz, self.cfg.d_model)
        y_mem, nxt = self.mem.step_decode(x_in.to(self.mem.w_q.weight.dtype), state)
        v_mem = y_mem.float().reshape(bsz, n_s, d_s) / self.scale_rms
        q = exp_sphere(st_t, self._add_anchor(st_t, v_mem, x0_t))
        return self._apply_ff(q, x0_t), nxt


class BWVMFChunkLM(nn.Module):
    """Modèle sphérique autonome multimodal `Chunk-Parallel BW-vMF-CRP` (`O(1)` en `T`)."""

    def __init__(self, cfg: BWVMFChunkConfig) -> None:
        if cfg.n_layers < 1:
            raise ValueError(f"n_layers doit être >= 1 (reçu {cfg.n_layers})")
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model={cfg.d_model} non divisible par n_heads={cfg.n_heads}")
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.d_model = cfg.d_model
        self.d_sphere = cfg.d_sphere
        self.n_spheres = cfg.d_model // cfg.d_sphere
        self.scale_rms = math.sqrt(float(cfg.d_sphere))
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        if cfg.tie_weights:
            self.head.weight = self.emb.weight
        else:
            nn.init.normal_(self.head.weight, std=0.02)
        self.tau_out_max = 4.0 * math.sqrt(float(cfg.d_sphere))
        self.raw_tau_out = nn.Parameter(torch.full((self.n_spheres,), -math.log(3.0)))
        self.blocks = nn.ModuleList([BWVMFChunkBlock(cfg) for _ in range(cfg.n_layers)])

    def num_parameters(self) -> int:
        """Retourne le nombre total de paramètres entraînables."""
        return sum(p.numel() for p in self.parameters())

    def _init_state(self, ids: Tensor) -> Tensor:
        return normalize_spheres(self.emb(ids).float(), self.n_spheres, self.d_sphere)

    def _init_embeds(self, inputs_embeds: Tensor) -> Tensor:
        return normalize_spheres(inputs_embeds.float(), self.n_spheres, self.d_sphere)

    def _resolve_init(self, token_ids: Tensor | None, inputs_embeds: Tensor | None) -> Tensor:
        if (token_ids is None) == (inputs_embeds is None):
            raise ValueError("Passer exactement un argument parmi token_ids et inputs_embeds")
        if inputs_embeds is not None:
            return self._init_embeds(inputs_embeds)
        assert token_ids is not None
        return self._init_state(token_ids)

    def _iter_blocks(
        self,
        st: Tensor,
        x0: Tensor | None,
        mem_states: list[BWVMFChunkState] | None = None,
        *,
        read_only: bool = False,
    ) -> tuple[Tensor, list[BWVMFChunkState]]:
        next_states: list[BWVMFChunkState] = []
        for idx, blk in enumerate(self.blocks):
            assert isinstance(blk, BWVMFChunkBlock)
            pre = None if mem_states is None else mem_states[idx]
            st, nxt = blk.forward_with_state(st, x0=x0, mem_state=pre, read_only=read_only)
            next_states.append(nxt)
        return st.float(), next_states

    def _hidden_from_state(self, st: Tensor) -> Tensor:
        tau_out = _tau_from_raw(self.raw_tau_out, self.tau_out_max)
        h = (st.float() * tau_out.view(1, 1, self.n_spheres, 1)).reshape(
            int(st.shape[0]), int(st.shape[1]), self.cfg.d_model
        )
        return h.to(self.head.weight.dtype)

    def _readout_logits(self, st: Tensor) -> Tensor:
        logits: Tensor = self.head(self._hidden_from_state(st))
        return logits

    def forward_equilibrium(
        self,
        token_ids: Tensor | None = None,
        k_iters: int = 4,
        grad_iters: int = 2,
        *,
        dt: float | None = None,
        return_trace: bool = False,
        inputs_embeds: Tensor | None = None,
    ) -> EquilibriumOutput:
        """Itère `k_iters` fois (`r=1` en écriture, `r>=2` en `read_only=True`) avec BPTT tronquée."""
        del dt
        if k_iters < 1 or grad_iters < 0:
            raise ValueError(f"Paramètres invalides : k_iters={k_iters}, grad_iters={grad_iters}")
        active_iters = min(k_iters, grad_iters)
        warm = k_iters - active_iters
        x0 = self._resolve_init(token_ids, inputs_embeds)
        x0_use = x0 if self.cfg.use_x0_skip else None
        st = x0
        mem_states: list[BWVMFChunkState] | None = None
        vel_trace: list[float] | None = [] if return_trace else None
        logits_prev: Tensor | None = None
        vel_sq_last: Tensor | None = None
        vel_sq_prev: Tensor | None = None
        geo_bt = torch.zeros((int(x0.shape[0]), int(x0.shape[1])), device=x0.device)

        if warm > 0:
            with torch.no_grad():
                for r in range(warm):
                    nxt, mem_states = self._iter_blocks(st, x0_use, mem_states, read_only=(r > 0))
                    geo_bt = _geodesic_dist(nxt, st).mean(dim=-1)
                    vel_sq_prev = vel_sq_last
                    vel_sq_last = geo_bt.pow(2)
                    if r == k_iters - 2:
                        logits_prev = self._readout_logits(nxt)
                    if vel_trace is not None:
                        vel_trace.append(float(geo_bt.detach().mean().item()))
                    st = nxt
            st = st.detach()
            if mem_states is not None:
                mem_states = [_detach_chunk_state(ms) for ms in mem_states]

        for r in range(warm, k_iters):
            nxt, mem_states = self._iter_blocks(st, x0_use, mem_states, read_only=(r > 0))
            geo_bt = _geodesic_dist(nxt, st).mean(dim=-1)
            vel_sq_prev = vel_sq_last
            vel_sq_last = geo_bt.pow(2)
            if r == k_iters - 2:
                logits_prev = self._readout_logits(nxt)
            if vel_trace is not None:
                vel_trace.append(float(geo_bt.detach().mean().item()))
            st = nxt

        logits = self._readout_logits(st)
        final_vel = geo_bt.detach()
        return EquilibriumOutput(
            logits=logits,
            final_vel=final_vel,
            mean_vel_tail=float(final_vel.mean().item()),
            max_sphere_drift=max_sphere_norm_drift(st),
            vel_trace=(tuple(vel_trace) if vel_trace is not None else None),
            logits_prev=logits_prev,
            vel_sq_last=vel_sq_last,
            vel_sq_prev=vel_sq_prev,
        )

    @torch.no_grad()
    def forward_adaptive(
        self,
        token_ids: Tensor | None = None,
        k_min: int = 2,
        k_max: int = 32,
        eps_halt: float = 0.04,
        *,
        dt: float | None = None,
        query_pos: Tensor | int | None = None,
        inputs_embeds: Tensor | None = None,
    ) -> AdaptiveOutput:
        """Arrêt adaptatif sans tête apprise sur distance géodésique exacte `arccos(<nxt, prev>)`."""
        del dt
        if k_min < 1 or k_max < k_min:
            raise ValueError(f"Bornes invalides : k_min={k_min}, k_max={k_max}")
        x0 = self._resolve_init(token_ids, inputs_embeds)
        x0_use = x0 if self.cfg.use_x0_skip else None
        bsz = int(x0.shape[0])
        st = x0
        mem_states: list[BWVMFChunkState] | None = None
        active = torch.ones((bsz,), device=x0.device, dtype=torch.bool)
        k_used = torch.full((bsz,), k_max, device=x0.device, dtype=torch.long)
        out_logits: Tensor | None = None
        vel_trace_list: list[Tensor] = []

        for step in range(1, k_max + 1):
            nxt, mem_states = self._iter_blocks(st, x0_use, mem_states, read_only=(step > 1))
            geo_bt = _geodesic_dist(nxt, st).mean(dim=-1)
            geo_b = _select_query_vel(geo_bt, query_pos)
            vel_trace_list.append(geo_b)
            step_logits = self._readout_logits(nxt)
            if out_logits is None:
                out_logits = step_logits.clone()
            else:
                out_logits[active] = step_logits[active]
            if step >= k_min:
                halt_now = active & (geo_b < float(eps_halt))
                k_used = torch.where(halt_now, step, k_used)
                active = active & (~halt_now)
            st = nxt
            if not bool(active.any().item()):
                break

        assert out_logits is not None
        return AdaptiveOutput(
            logits=out_logits,
            k_used=k_used,
            vel_trace=torch.stack(vel_trace_list, dim=0),
            max_sphere_drift=max_sphere_norm_drift(st),
        )

    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        k_iters: int | None = None,
        inputs_embeds: Tensor | None = None,
    ) -> Tensor:
        if k_iters is None:
            return self.forward_prose(input_ids, inputs_embeds=inputs_embeds)
        return self.forward_equilibrium(
            input_ids, k_iters=k_iters, grad_iters=k_iters, inputs_embeds=inputs_embeds
        ).logits

    def forward_prose(
        self,
        token_ids: Tensor | None = None,
        *,
        n_loops: int | None = None,
        dt: float | None = None,
        return_hidden: bool = False,
        inputs_embeds: Tensor | None = None,
    ) -> Tensor:
        del dt
        k = self.cfg.k_train if n_loops is None else int(n_loops)
        x0 = st = self._resolve_init(token_ids, inputs_embeds)
        x0_use = x0 if self.cfg.use_x0_skip else None
        for _ in range(max(1, k)):
            st, _ = self._iter_blocks(st, x0_use)
        h = self._hidden_from_state(st)
        if return_hidden:
            return h
        logits: Tensor = self.head(h)
        return logits

    def forward_logits_hidden_drift(
        self,
        token_ids: Tensor | None = None,
        *,
        n_loops: int | None = None,
        dt: float | None = None,
        inputs_embeds: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, float]:
        del dt
        k = self.cfg.k_train if n_loops is None else int(n_loops)
        x0 = st = self._resolve_init(token_ids, inputs_embeds)
        x0_use = x0 if self.cfg.use_x0_skip else None
        for _ in range(max(1, k)):
            st, _ = self._iter_blocks(st, x0_use)
        h = self._hidden_from_state(st)
        logits: Tensor = self.head(h)
        return logits, h, max_sphere_norm_drift(st)

    def init_decode_states(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> list[BWVMFChunkState]:
        states: list[BWVMFChunkState] = []
        for blk in self.blocks:
            assert isinstance(blk, BWVMFChunkBlock)
            states.append(blk.mem.init_state(batch_size, device, dtype))
        return states

    @torch.no_grad()
    def step_decode(
        self,
        token_ids: Tensor | None = None,
        states: list[BWVMFChunkState] | None = None,
        *,
        inputs_embeds: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, list[BWVMFChunkState]]:
        """Pas incrémental `O(1)` (`token_ids` ou `inputs_embeds`) -> `(logits, hidden, next_states)`."""
        if states is None:
            raise ValueError("states est requis pour step_decode")
        if self.cfg.k_train != 1:
            raise ValueError("step_decode incrémental exige k_train=1")
        if (token_ids is None) == (inputs_embeds is None):
            raise ValueError("Passer exactement un argument parmi token_ids et inputs_embeds")

        if inputs_embeds is not None:
            is_single = inputs_embeds.ndim == 2
            emb_seq = inputs_embeds.unsqueeze(1) if is_single else inputs_embeds
            if emb_seq.shape[1] != 1:
                raise ValueError(f"step_decode attend T=1 (reçu {tuple(inputs_embeds.shape)})")
            x0_t = self._init_embeds(emb_seq)[:, 0]
        else:
            assert token_ids is not None
            is_single = token_ids.ndim == 1
            ids = token_ids.unsqueeze(1) if is_single else token_ids
            if ids.shape[1] != 1:
                raise ValueError(f"step_decode attend T=1 (reçu {tuple(token_ids.shape)})")
            x0_t = self._init_state(ids)[:, 0]

        st_t = x0_t
        x0_use = x0_t if self.cfg.use_x0_skip else None
        next_states: list[BWVMFChunkState] = []
        for blk, pre_st in zip(self.blocks, states, strict=True):
            assert isinstance(blk, BWVMFChunkBlock)
            st_t, nxt_st = blk.step_decode_block(st_t, x0_use, pre_st)
            next_states.append(nxt_st)
        h = self._hidden_from_state(st_t.unsqueeze(1))
        logits: Tensor = self.head(h)
        if is_single:
            return logits[:, 0, :], h[:, 0, :], next_states
        return logits, h, next_states

    def expand_capacity(
        self,
        new_n_heads: int | None = None,
        new_d_ff: int | None = None,
    ) -> BWVMFChunkLM:
        """Guided Capacity Expansion à choc nul (`|Δlogits_0| == 0`, One-Way Active Channels).

        Conserve `d_sphere = head_dim` invariant lorsque `new_n_heads` augmente.
        Les chemins entrants nouveaux (`emb[:, old_d:]`, `w_q/k/v[old_d:, :]`, `ff_gate/up[old_ff:, :]`)
        sont initialisés à amplitude `O(1)` complète et les chemins sortants correspondants
        (`head[:, old_d:]`, `w_o[:, old_d:]`, `ff_down[:, old_ff:]`, et les blocs croisés
        nouveau -> ancien) sont à zéro exact.
        """
        old_cfg = self.cfg
        old_h = old_cfg.n_heads
        old_d = old_cfg.d_model
        old_ff = old_cfg.d_ff
        hd = old_cfg.head_dim

        target_h = old_h if new_n_heads is None else int(new_n_heads)
        target_ff = old_ff if new_d_ff is None else int(new_d_ff)
        if target_h < old_h:
            raise ValueError(f"new_n_heads={target_h} < n_heads={old_h}")
        if target_ff < old_ff:
            raise ValueError(f"new_d_ff={target_ff} < d_ff={old_ff}")
        if target_h > old_h and old_cfg.tie_weights:
            raise ValueError(
                "expand_capacity avec new_n_heads > n_heads exige tie_weights=False "
                "(emb[:, new] doit être actif et head[:, new] à 0)"
            )
        target_d = target_h * hd
        new_cfg = BWVMFChunkConfig(
            vocab_size=old_cfg.vocab_size,
            d_model=target_d,
            n_layers=old_cfg.n_layers,
            n_heads=target_h,
            d_ff=target_ff,
            n_slots=old_cfg.n_slots,
            chunk_size=old_cfg.chunk_size,
            kappa=old_cfg.kappa,
            tau_min=old_cfg.tau_min,
            tau_max=old_cfg.tau_max,
            tau_init=old_cfg.tau_init,
            alpha_bias=old_cfg.alpha_bias,
            alpha_bias_range=old_cfg.alpha_bias_range,
            gate_bias=old_cfg.gate_bias,
            read_null_init=old_cfg.read_null_init,
            birth_init=old_cfg.birth_init,
            lam_0_init=old_cfg.lam_0_init,
            use_x0_skip=old_cfg.use_x0_skip,
            tie_weights=old_cfg.tie_weights,
            k_train=old_cfg.k_train,
            compile_chunk=old_cfg.compile_chunk,
            use_kernels=old_cfg.use_kernels,
            prec_update_every=old_cfg.prec_update_every,
        )
        ref_p = self.emb.weight
        expanded = BWVMFChunkLM(new_cfg).to(device=ref_p.device, dtype=ref_p.dtype)

        with torch.no_grad():
            expanded.emb.weight[:, :old_d].copy_(self.emb.weight)
            if target_h > old_h:
                nn.init.normal_(expanded.emb.weight[:, old_d:], std=0.02)
            expanded.head.weight[:, :old_d].copy_(self.head.weight)
            if target_h > old_h:
                expanded.head.weight[:, old_d:].zero_()
            expanded.raw_tau_out[:old_h].copy_(self.raw_tau_out)

            for old_blk, new_blk in zip(self.blocks, expanded.blocks, strict=True):
                assert isinstance(old_blk, BWVMFChunkBlock)
                assert isinstance(new_blk, BWVMFChunkBlock)
                if old_blk.lam_0 is not None and new_blk.lam_0 is not None:
                    new_blk.lam_0.copy_(old_blk.lam_0)

                om, nm = old_blk.mem, new_blk.mem
                for o_lin, n_lin in ((om.w_q, nm.w_q), (om.w_k, nm.w_k), (om.w_v, nm.w_v)):
                    n_lin.weight[:old_d, :old_d].copy_(o_lin.weight)
                    if target_h > old_h:
                        n_lin.weight[:old_d, old_d:].zero_()
                        nn.init.normal_(
                            n_lin.weight[old_d:, :], std=0.5 / math.sqrt(float(target_d))
                        )

                nm.w_o.weight[:old_d, :old_d].copy_(om.w_o.weight)
                if target_h > old_h:
                    nm.w_o.weight[:old_d, old_d:].zero_()
                    nm.w_o.weight[old_d:, :].zero_()

                # w_gates: [gate_0..gate_{H-1}, alpha_0..alpha_{H-1}]
                nm.w_gates.weight[:old_h, :old_d].copy_(om.w_gates.weight[:old_h, :old_d])
                nm.w_gates.weight[target_h : target_h + old_h, :old_d].copy_(
                    om.w_gates.weight[old_h:, :old_d]
                )
                nm.w_gates.bias[:old_h].copy_(om.w_gates.bias[:old_h])
                nm.w_gates.bias[target_h : target_h + old_h].copy_(om.w_gates.bias[old_h:])
                if target_h > old_h:
                    nm.w_gates.weight[:old_h, old_d:].zero_()
                    nm.w_gates.weight[target_h : target_h + old_h, old_d:].zero_()
                    nn.init.normal_(nm.w_gates.weight[old_h:target_h, :], std=0.02)
                    nn.init.normal_(nm.w_gates.weight[target_h + old_h :, :], std=0.02)
                    nm.w_gates.bias[old_h:target_h].fill_(float(old_cfg.gate_bias))
                    if old_cfg.alpha_bias_range is not None:
                        lo_a, hi_a = (
                            float(old_cfg.alpha_bias_range[0]),
                            float(old_cfg.alpha_bias_range[1]),
                        )
                        n_new_h = target_h - old_h
                        if n_new_h > 1:
                            nm.w_gates.bias[target_h + old_h :].copy_(
                                torch.linspace(
                                    lo_a,
                                    hi_a,
                                    n_new_h,
                                    device=nm.w_gates.bias.device,
                                    dtype=nm.w_gates.bias.dtype,
                                )
                            )
                        else:
                            nm.w_gates.bias[target_h + old_h :].fill_(0.5 * (lo_a + hi_a))
                    else:
                        nm.w_gates.bias[target_h + old_h :].fill_(float(old_cfg.alpha_bias))

                nm.raw_tau[:old_h].copy_(om.raw_tau)
                nm.raw_b_null[:old_h].copy_(om.raw_b_null)
                nm.raw_b_birth[:old_h].copy_(om.raw_b_birth)
                nm.raw_omega[:old_h].copy_(om.raw_omega)

                for o_lin, n_lin in (
                    (old_blk.ff_gate, new_blk.ff_gate),
                    (old_blk.ff_up, new_blk.ff_up),
                ):
                    n_lin.weight[:old_ff, :old_d].copy_(o_lin.weight)
                    if target_h > old_h:
                        n_lin.weight[:old_ff, old_d:].zero_()
                    if target_ff > old_ff:
                        nn.init.normal_(n_lin.weight[old_ff:, :], std=0.02)

                new_blk.ff_down.weight[:old_d, :old_ff].copy_(old_blk.ff_down.weight)
                if target_ff > old_ff:
                    new_blk.ff_down.weight[:old_d, old_ff:].zero_()
                if target_h > old_h:
                    new_blk.ff_down.weight[old_d:, :].zero_()

                old_blk.mem._graph_cache.clear()

        return expanded
