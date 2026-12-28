"""Cœur souverain unifié `G1-Klein-GDN` : `Spherical RKHS Klein-Hadamard Gated Delta-Rule WY`.

Implémente la dérivation `reviews/rkhs_delta_wy_neon_design.md` (§4.2) sur `(S^{d_h-1})^H` :
  - 100 % autonome (zéro import legacy, zéro `RMSNorm`, zéro `conv1d`) : rétraction projective
    hémisphérique `exp_sphere` et logarithme géodésique intrinsèque `log_sphere`, FFN boule de Klein.
  - Carte RKHS **Klein-Hadamard** partagée `Q/K` (`tanh(tau P_1 u) * tanh(tau P_2 u)` normalisé
    sur `S^{D-1}`), initialisation orthogonale `P_1 _|_ P_2` à moyenne nulle (zéro cône positif,
    sous-gaussienne native `W8A8`).
  - Rotation partielle `Loxo-Rel` (`D_rot = D/2`) avec spectre mixte `NoPE` / `Loxo-Rel` et
    repère co-mobile exact `M_t = S_t R(omega_h t)` pour parité `O(1)` infinie en `step_decode`.
  - Portes multi-échelles (`log_alpha <= 0`, `beta in [0, 2]`, porte scalaire de lecture `g_o`).
  - Backend récurrent unifié : `fla.ops.gated_delta_rule.chunk_gated_delta_rule` sur CUDA
    (si disponible) et bloc-UT `WY` PyTorch différentiable exact en repli CPU/FP64.
  - Mode `read_only=True` pour boucles à point fixe (`CLRS`), interface multimodale
    `inputs_embeds` et expansion zéro-choc `expand_capacity`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

try:
    from fla.ops.gated_delta_rule import (  # type: ignore[import-not-found]
        chunk_gated_delta_rule as _fla_chunk_gated_delta_rule,
    )

    FLA_AVAILABLE = True
except ImportError:
    _fla_chunk_gated_delta_rule = None
    FLA_AVAILABLE = False

_EPS = 1e-6


def _work_dtype(t: Tensor) -> torch.dtype:
    """Préserve `float64` pour les preuves `N0` exactes et utilise `float32` sinon."""
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def max_sphere_norm_drift(state: Tensor) -> float:
    """Dérive maximale `| ||state_s||_2 - 1 |` sur l'ensemble des sphères `S^{d_s-1}`."""
    return float((state.detach().float().norm(p=2.0, dim=-1) - 1.0).abs().max().item())


def normalize_spheres(x: Tensor, n_spheres: int, d_sphere: int) -> Tensor:
    """Projette `x [..., n_spheres * d_sphere]` sur le produit de sphères `(S^{d_sphere-1})^H`."""
    shaped = x.to(_work_dtype(x)).reshape(*x.shape[:-1], n_spheres, d_sphere)
    return F.normalize(shaped, p=2.0, dim=-1, eps=1e-6)


def exp_sphere(x: Tensor, v: Tensor) -> Tensor:
    """Rétraction projective hémisphérique sur `S^{d_s-1}` (`theta = arctan(||v_perp||) in [0, pi/2)`)."""
    wd = _work_dtype(x)
    xf = x.to(wd)
    vf = v.to(wd)
    v_perp = vf - (vf * xf).sum(dim=-1, keepdim=True) * xf
    return F.normalize(xf + v_perp, p=2.0, dim=-1, eps=1e-12)


def log_sphere(x: Tensor, y: Tensor) -> Tensor:
    """Logarithme géodésique intrinsèque `Log_x(y) = theta * u_hat`, stable près de `theta = 0`."""
    wd = _work_dtype(x)
    xf = x.to(wd)
    yf = y.to(wd)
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


def _tau_out_from_raw(raw_tau: Tensor, tau_max: float) -> Tensor:
    """Borne la température de sortie sphérique dans `(0, tau_max)`."""
    return tau_max * torch.sigmoid(raw_tau.float())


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
class KleinGDNState:
    """État récurrent `O(1)` en `T` d'une couche `KleinGDNLayer`.

    - `comoving=False` : repère laboratoire `S_{step-1}` (sortie de `forward_with_state`).
    - `comoving=True`  : repère co-mobile `M_{step-1} = S_{step-1} R(omega_h (step-1))`
      (requis par `step_decode` et retourné par `init_state` / `prefill_to_comoving`).
    """

    m_mat: Tensor  # [B, H, d_v, D]
    step: int = 0
    comoving: bool = False


def _detach_klein_state(st: KleinGDNState) -> KleinGDNState:
    """Détache l'état récurrent (coupe net le graphe BPTT)."""
    return KleinGDNState(m_mat=st.m_mat.detach(), step=st.step, comoving=st.comoving)


@dataclass(frozen=True)
class KleinGDNConfig:
    """Configuration du modèle unifié `G1-Klein-GDN` sur `(S^{d_h-1})^H`."""

    vocab_size: int = 8192
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_state: int = 128
    d_ff: int = 1440
    rot_frac: float = 0.5
    tau_init: float = 1.0
    lam_0_init: float = 0.05
    use_x0_skip: bool = True
    tie_weights: bool = False
    k_train: int = 1
    use_fla: bool = True
    chunk_size: int = 64

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def d_sphere(self) -> int:
        return self.head_dim


# ============================================================================
# 1. Noyaux récurrents exacts Gated Delta-Rule (`[B, T, H, D]`) & Loxo-Rel
# ============================================================================
def klein_gdn_sequential_ref(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    s0: Tensor | None = None,
    *,
    output_final_state: bool = True,
) -> tuple[Tensor, Tensor | None]:
    """Récurrence séquentielle exacte `S_t = exp(g_t) S_{t-1}(I - beta_t k_t k_t^T) + beta_t v_t k_t^T`.

    Formes : `q, k [B, T, H, D]`, `v [B, T, H, d_v]`, `beta, g [B, T, H]`, `s0 [B, H, d_v, D]`.
    Retourne `(y [B, T, H, d_v], s_final [B, H, d_v, D] | None)`.
    """
    bsz, seq_len, n_heads, d_k = k.shape
    d_v = v.shape[-1]
    wd = _work_dtype(k)
    q_w = q.to(wd)
    k_w = k.to(wd)
    v_w = v.to(wd)
    b_w = beta.to(wd)
    g_w = g.to(wd)
    s_dtype = wd if s0 is None else s0.dtype
    state = (
        torch.zeros((bsz, n_heads, d_v, d_k), device=k.device, dtype=wd)
        if s0 is None
        else s0.to(wd).clone()
    )
    ys: list[Tensor] = []
    for t in range(seq_len):
        k_t = k_w[:, t]  # [B, H, D]
        v_t = v_w[:, t]  # [B, H, d_v]
        q_t = q_w[:, t]  # [B, H, D]
        b_t = b_w[:, t].unsqueeze(-1)  # [B, H, 1]
        a_t = torch.exp(g_w[:, t]).unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
        s_dec = a_t * state
        sk = torch.einsum("bhvd,bhd->bhv", s_dec, k_t)
        u_t = b_t * (v_t - sk)
        state = s_dec + torch.einsum("bhv,bhd->bhvd", u_t, k_t)
        y_t = torch.einsum("bhvd,bhd->bhv", state, q_t)
        ys.append(y_t)
    y_all = (
        torch.stack(ys, dim=1)
        if ys
        else torch.empty((bsz, 0, n_heads, d_v), device=k.device, dtype=wd)
    )
    return y_all.to(q.dtype), (state.to(s_dtype) if output_final_state else None)


def _solve_unit_lower_tri(l_strict: Tensor) -> Tensor:
    """Résout exactement `T = (I + L)^{-1}` pour `L` strictement triangulaire inférieure."""
    c_len = int(l_strict.shape[-1])
    eye = torch.eye(c_len, device=l_strict.device, dtype=l_strict.dtype)
    mat = eye + l_strict
    out: Tensor = torch.linalg.solve_triangular(
        mat, eye.expand_as(mat), upper=False, unitriangular=True
    )
    return out


def klein_gdn_chunk_wy_ref(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    s0: Tensor | None = None,
    *,
    chunk_size: int = 64,
    output_final_state: bool = True,
) -> tuple[Tensor, Tensor | None]:
    """Référence PyTorch différentiable bloc-UT `WY` (`[B, T, H, ...]`).

    Équivalente algébriquement à `klein_gdn_sequential_ref` (`< 1e-12` FP64, `< 1e-5` FP32).
    """
    bsz, seq_len, n_heads, d_k = k.shape
    d_v = v.shape[-1]
    wd = _work_dtype(k)
    s_dtype = wd if s0 is None else s0.dtype
    if seq_len == 0:
        if not output_final_state:
            return torch.empty((bsz, 0, n_heads, d_v), device=q.device, dtype=q.dtype), None
        state0 = (
            torch.zeros((bsz, n_heads, d_v, d_k), device=k.device, dtype=s_dtype)
            if s0 is None
            else s0.clone()
        )
        return torch.empty((bsz, 0, n_heads, d_v), device=q.device, dtype=q.dtype), state0

    cs = max(1, int(chunk_size))
    pad = (-seq_len) % cs
    if pad > 0:
        q_p = F.pad(q, (0, 0, 0, 0, 0, pad))
        k_p = F.pad(k, (0, 0, 0, 0, 0, pad))
        v_p = F.pad(v, (0, 0, 0, 0, 0, pad))
        b_p = F.pad(beta, (0, 0, 0, pad))
        g_p = F.pad(g, (0, 0, 0, pad))
    else:
        q_p, k_p, v_p, b_p, g_p = q, k, v, beta, g

    t_pad = seq_len + pad
    n_chunks = t_pad // cs
    q_c = q_p.to(wd).transpose(1, 2).reshape(bsz, n_heads, n_chunks, cs, d_k)
    k_c = k_p.to(wd).transpose(1, 2).reshape(bsz, n_heads, n_chunks, cs, d_k)
    v_c = v_p.to(wd).transpose(1, 2).reshape(bsz, n_heads, n_chunks, cs, d_v)
    b_c = b_p.to(wd).transpose(1, 2).reshape(bsz, n_heads, n_chunks, cs)
    g_c = g_p.to(wd).transpose(1, 2).reshape(bsz, n_heads, n_chunks, cs)

    idx = torch.arange(cs, device=k.device)
    mask_le = idx[:, None] >= idx[None, :]
    mask_lt = idx[:, None] > idx[None, :]

    big_g = torch.cumsum(g_c, dim=-1)
    g_diff = big_g.unsqueeze(-1) - big_g.unsqueeze(-2)
    d_le = torch.where(mask_le, torch.exp(g_diff.clamp(max=0.0)), torch.zeros_like(g_diff))
    d_lt = torch.where(mask_lt, torch.exp(g_diff.clamp(max=0.0)), torch.zeros_like(g_diff))

    kk_t = torch.matmul(k_c, k_c.transpose(-1, -2))
    l_mat = b_c.unsqueeze(-1) * d_lt * kk_t
    t_mat = _solve_unit_lower_tri(l_mat)

    exp_g = torch.exp(big_g)
    g_end = big_g[..., -1]
    exp_g_end = torch.exp(g_end)
    exp_g_tail = torch.exp((g_end.unsqueeze(-1) - big_g).clamp(max=0.0))

    v_b = b_c.unsqueeze(-1) * v_c
    k_b = (b_c * exp_g).unsqueeze(-1) * k_c
    q_g = exp_g.unsqueeze(-1) * q_c
    k_dec = exp_g_tail.unsqueeze(-1) * k_c
    a_mat = d_le * torch.matmul(q_c, k_c.transpose(-1, -2))

    state = (
        torch.zeros((bsz, n_heads, d_v, d_k), device=k.device, dtype=wd)
        if s0 is None
        else s0.to(wd).clone()
    )
    y_chunks: list[Tensor] = []
    for c in range(n_chunks):
        rhs = v_b[:, :, c] - torch.matmul(k_b[:, :, c], state.transpose(-1, -2))
        u_eff = torch.matmul(t_mat[:, :, c], rhs)
        y_c = torch.matmul(q_g[:, :, c], state.transpose(-1, -2)) + torch.matmul(
            a_mat[:, :, c], u_eff
        )
        y_chunks.append(y_c)
        state = exp_g_end[:, :, c].unsqueeze(-1).unsqueeze(-1) * state + torch.matmul(
            u_eff.transpose(-1, -2), k_dec[:, :, c]
        )

    y_all = torch.cat(y_chunks, dim=2).transpose(1, 2)[:, :seq_len]
    return y_all.to(q.dtype), (state.to(s_dtype) if output_final_state else None)


@torch.compiler.disable  # type: ignore[untyped-decorator]
def _apply_klein_gdn_fla(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    s0: Tensor | None,
    *,
    output_final_state: bool = True,
) -> tuple[Tensor, Tensor | None]:
    """Dispatche vers `fla.ops.gated_delta_rule.chunk_gated_delta_rule` (`[B, T, H, ...]`)."""
    assert _fla_chunk_gated_delta_rule is not None
    h0 = None if s0 is None else s0.transpose(-1, -2).to(torch.float32).contiguous()
    out_t, final_h = _fla_chunk_gated_delta_rule(
        q=q.to(torch.bfloat16).contiguous(),
        k=k.to(torch.bfloat16).contiguous(),
        v=v.to(torch.bfloat16).contiguous(),
        g=g.to(torch.float32).contiguous(),
        beta=beta.to(torch.float32).contiguous(),
        scale=1.0,
        initial_state=h0,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=False,
    )
    assert isinstance(out_t, Tensor)
    if not output_final_state:
        return out_t.to(q.dtype), None
    assert isinstance(final_h, Tensor)
    s_dtype = torch.float32 if s0 is None else s0.dtype
    return out_t.to(q.dtype), final_h.transpose(-1, -2).to(s_dtype)


def klein_gdn_scan(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    s0: Tensor | None = None,
    *,
    chunk_size: int = 64,
    use_fla: bool = True,
    output_final_state: bool = True,
) -> tuple[Tensor, Tensor | None]:
    """Point d'entrée unifié : `fla` Triton sur CUDA sinon bloc-UT `WY` PyTorch exact."""
    if use_fla and FLA_AVAILABLE and q.is_cuda and q.dtype != torch.float64:
        res_fla: tuple[Tensor, Tensor | None] = _apply_klein_gdn_fla(
            q, k, v, beta, g, s0, output_final_state=output_final_state
        )
        return res_fla
    return klein_gdn_chunk_wy_ref(
        q, k, v, beta, g, s0=s0, chunk_size=chunk_size, output_final_state=output_final_state
    )


def _rotate_vec_partial(u: Tensor, cos_t: Tensor, sin_t: Tensor) -> Tensor:
    """Applique `R(theta)` sur les `2 * n_pairs` premières coordonnées de `u [..., D]`."""
    n_pairs = int(cos_t.shape[-1])
    if n_pairs == 0:
        return u
    d_rot = 2 * n_pairs
    u_rot = u[..., :d_rot].reshape(*u.shape[:-1], n_pairs, 2)
    u_e, u_o = u_rot[..., 0], u_rot[..., 1]
    out_e = u_e * cos_t - u_o * sin_t
    out_o = u_e * sin_t + u_o * cos_t
    out_rot = torch.stack((out_e, out_o), dim=-1).reshape(*u.shape[:-1], d_rot)
    if d_rot < int(u.shape[-1]):
        return torch.cat((out_rot, u[..., d_rot:]), dim=-1)
    return out_rot


def _rotate_state_right(m_mat: Tensor, cos_t: Tensor, sin_t: Tensor) -> Tensor:
    """Multiplie à droite `M [..., d_v, D]` par `R(theta)` sur les `2 * n_pairs` premières colonnes."""
    n_pairs = int(cos_t.shape[-1])
    if n_pairs == 0:
        return m_mat
    d_rot = 2 * n_pairs
    m_rot = m_mat[..., :d_rot].reshape(*m_mat.shape[:-1], n_pairs, 2)
    m_e, m_o = m_rot[..., 0], m_rot[..., 1]
    out_e = m_e * cos_t + m_o * sin_t
    out_o = -m_e * sin_t + m_o * cos_t
    out_rot = torch.stack((out_e, out_o), dim=-1).reshape(*m_mat.shape[:-1], d_rot)
    if d_rot < int(m_mat.shape[-1]):
        return torch.cat((out_rot, m_mat[..., d_rot:]), dim=-1)
    return out_rot


def _init_orthogonal_rkhs(n_heads: int, d_state: int, d_head: int) -> Tensor:
    """Initialise `P_h = [P_{h,1}; P_{h,2}]` (`[H, 2, D, d_h]`): QR empilés orthogonaux, norme `sqrt(d_h)`."""
    scale = math.sqrt(float(d_head))
    n_blocks = (d_state + d_head - 1) // d_head
    out = torch.empty((n_heads, 2, d_state, d_head), dtype=torch.float32)
    for h in range(n_heads):
        p1_blocks = [torch.linalg.qr(torch.randn((d_head, d_head)))[0] for _ in range(n_blocks)]
        p2_blocks = [torch.linalg.qr(torch.randn((d_head, d_head)))[0] for _ in range(n_blocks)]
        p1 = torch.cat(p1_blocks, dim=0)[:d_state] * scale
        p2 = torch.cat(p2_blocks, dim=0)[:d_state] * scale
        dot12 = (p2 * p1).sum(dim=-1, keepdim=True)
        norm1_sq = (p1 * p1).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        p2_orth = p2 - (dot12 / norm1_sq) * p1
        p2_orth = F.normalize(p2_orth, p=2.0, dim=-1, eps=1e-12) * scale
        out[h, 0].copy_(p1)
        out[h, 1].copy_(p2_orth)
    return out


def _init_omega_values(n_heads: int) -> Tensor:
    """Moitié `NoPE` (`-12.0`), moitié `Loxo-Rel` spanning `[0.05, 0.20, 0.50, 0.90]`."""
    n_nope = n_heads // 2
    n_rot = n_heads - n_nope
    raw = torch.empty((n_heads,), dtype=torch.float32)
    if n_nope > 0:
        raw[:n_nope].fill_(-12.0)
    if n_rot > 0:
        if n_rot == 4:
            targets = torch.tensor([0.05, 0.20, 0.50, 0.90], dtype=torch.float32)
        elif n_rot == 1:
            targets = torch.tensor([0.20], dtype=torch.float32)
        else:
            targets = torch.exp(torch.linspace(math.log(0.05), math.log(0.90), n_rot))
        raw[n_nope:] = torch.log(targets / (1.0 - targets))
    return raw


def _init_gate_biases(n_heads: int) -> tuple[Tensor, Tensor, Tensor]:
    """Initialise les biais multi-échelles `(bias_a, bias_b, bias_go)`."""
    n_nope = n_heads // 2
    n_rot = n_heads - n_nope
    bias_a = torch.empty((n_heads,), dtype=torch.float32)
    if n_nope > 0:
        if n_nope == 4:
            hl_long = torch.tensor([4096.0, 16384.0, 65536.0, 262144.0], dtype=torch.float32)
        elif n_nope == 1:
            hl_long = torch.tensor([16384.0], dtype=torch.float32)
        else:
            hl_long = torch.exp(torch.linspace(math.log(4096.0), math.log(262144.0), n_nope))
        bias_a[:n_nope] = torch.log(torch.expm1(math.log(2.0) / hl_long))
    if n_rot > 0:
        if n_rot == 4:
            hl_local = torch.tensor([16.0, 64.0, 256.0, 1024.0], dtype=torch.float32)
        elif n_rot == 1:
            hl_local = torch.tensor([64.0], dtype=torch.float32)
        else:
            hl_local = torch.exp(torch.linspace(math.log(16.0), math.log(1024.0), n_rot))
        bias_a[n_nope:] = torch.log(torch.expm1(math.log(2.0) / hl_local))

    bias_b = torch.empty((n_heads,), dtype=torch.float32)
    if n_nope > 0:
        bias_b[:n_nope].fill_(-3.5)
    if n_rot > 0:
        bias_b[n_nope:].fill_(-1.5)
    bias_go = torch.zeros((n_heads,), dtype=torch.float32)
    return bias_a, bias_b, bias_go


# ============================================================================
# 2. Couche, Bloc et Modèle unifiés `G1-Klein-GDN`
# ============================================================================
class KleinGDNLayer(nn.Module):
    """Couche `Spherical RKHS Klein-Hadamard Gated Delta-Rule WY` `O(1)` en `T`."""

    phi_rot: Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        d_state: int = 128,
        rot_frac: float = 0.5,
        tau_init: float = 1.0,
        n_eff_layers: int = 8,
        use_fla: bool = True,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0 or d_state < 2 or chunk_size < 1:
            raise ValueError(
                f"Config KleinGDNLayer invalide : d={d_model}, h={n_heads}, D={d_state}, C={chunk_size}"
            )
        if tau_init <= 0.0:
            raise ValueError(f"tau_init doit être > 0 (reçu {tau_init})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_v = self.head_dim
        self.d_state = int(d_state)
        self.rot_frac = float(rot_frac)
        self.tau_init = float(tau_init)
        self.use_fla = bool(use_fla)
        self.chunk_size = int(chunk_size)

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.w_gates = nn.Linear(d_model, 3 * n_heads, bias=True)

        self.p_rkhs = nn.Parameter(_init_orthogonal_rkhs(n_heads, self.d_state, self.head_dim))
        raw_tau_0 = math.log(math.expm1(float(tau_init)))
        self.raw_tau = nn.Parameter(torch.full((n_heads,), raw_tau_0, dtype=torch.float32))
        self.raw_omega = nn.Parameter(_init_omega_values(n_heads))

        self.d_rot = 2 * int((self.d_state * self.rot_frac) // 2)
        n_rot_pairs = self.d_rot // 2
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
        bias_a, bias_b, bias_go = _init_gate_biases(n_heads)
        with torch.no_grad():
            self.w_gates.bias[:n_heads].copy_(bias_a)
            self.w_gates.bias[n_heads : 2 * n_heads].copy_(bias_b)
            self.w_gates.bias[2 * n_heads :].copy_(bias_go)

    def tau_values(self) -> Tensor:
        """Retourne `tau = softplus(raw_tau)` par tête (`> 0`)."""
        return F.softplus(self.raw_tau.to(_work_dtype(self.raw_tau)))

    def g_omega_values(self) -> Tensor:
        """Retourne `g_omega = sigmoid(raw_omega)` par tête dans `(0, 1)`."""
        return torch.sigmoid(self.raw_omega.to(_work_dtype(self.raw_omega)))

    def compute_phi(self, u: Tensor, *, mm_dtype: torch.dtype | None = None) -> Tensor:
        """Carte RKHS Klein-Hadamard `phi_h(u) = normalize(tanh(tau P_1 u) * tanh(tau P_2 u))`.

        Exécute les projections `einsum` dans `mm_dtype` (BF16 sous autocast CUDA pour éviter
        16 GiB de VRAM FP32) et normalise sur `S^{D-1}` dans le dtype de travail.
        """
        wd = _work_dtype(u)
        proj_dt = self._mm_dtype(u) if mm_dtype is None else mm_dtype
        u_p = u.to(proj_dt)
        p1 = self.p_rkhs[:, 0].to(proj_dt)
        p2 = self.p_rkhs[:, 1].to(proj_dt)
        tau = self.tau_values().to(proj_dt).view(1, 1, self.n_heads, 1)
        z1 = torch.einsum("bthd,hmd->bthm", u_p, p1) * tau
        z2 = torch.einsum("bthd,hmd->bthm", u_p, p2) * tau
        prod = torch.tanh(z1) * torch.tanh(z2)
        return F.normalize(prod.to(wd), p=2.0, dim=-1, eps=1e-6)

    def _rot_cos_sin(self, positions: Tensor, wd: torch.dtype) -> tuple[Tensor, Tensor]:
        """Angles `(cos, sin)` de forme `[1, T_pos, H, n_pairs]`."""
        n_pairs = int(self.phi_rot.shape[0])
        if n_pairs == 0:
            empty = torch.empty(
                (1, int(positions.shape[0]), self.n_heads, 0), device=positions.device, dtype=wd
            )
            return empty, empty
        gw = self.g_omega_values().to(wd).view(1, 1, self.n_heads, 1)
        pos = positions.to(wd).view(1, -1, 1, 1)
        pr = self.phi_rot.to(wd).view(1, 1, 1, n_pairs)
        theta = gw * pos * pr
        return torch.cos(theta), torch.sin(theta)

    def _mm_dtype(self, x_in: Tensor) -> torch.dtype:
        if x_in.dtype == torch.float64:
            return torch.float64
        if x_in.is_cuda and (torch.is_autocast_enabled("cuda") or x_in.dtype == torch.bfloat16):
            return (
                torch.get_autocast_dtype("cuda")
                if torch.is_autocast_enabled("cuda")
                else torch.bfloat16
            )
        return torch.float32

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> KleinGDNState:
        """Construit l'état initial vierge `O(1)` co-mobile (`[B, H, d_v, D]`)."""
        s_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        m_mat = torch.zeros(
            (batch_size, self.n_heads, self.d_v, self.d_state), device=device, dtype=s_dtype
        )
        return KleinGDNState(m_mat=m_mat, step=0, comoving=True)

    def prefill_to_comoving(self, state: KleinGDNState) -> KleinGDNState:
        """Convertit l'état labo `S_{T-1}` en repère co-mobile `M_{T-1} = S_{T-1} R(omega_h (T-1))`."""
        if state.comoving or state.step <= 1 or self.d_rot == 0:
            return KleinGDNState(m_mat=state.m_mat, step=state.step, comoving=True)
        wd = _work_dtype(state.m_mat)
        pos = torch.tensor([float(state.step - 1)], device=state.m_mat.device, dtype=wd)
        cos_p, sin_p = self._rot_cos_sin(pos, wd)  # [1, 1, H, n_pairs]
        c_s = cos_p[0, 0].unsqueeze(0).unsqueeze(2)  # [1, H, 1, n_pairs]
        s_s = sin_p[0, 0].unsqueeze(0).unsqueeze(2)
        m_comov = _rotate_state_right(state.m_mat.to(wd), c_s, s_s)
        return KleinGDNState(m_mat=m_comov.to(state.m_mat.dtype), step=state.step, comoving=True)

    def _to_lab_frame(self, state: KleinGDNState, wd: torch.dtype) -> Tensor:
        """Ramène un état éventuel `comoving=True` vers le repère laboratoire `S_{step-1}`."""
        s0 = state.m_mat.to(wd)
        if state.comoving and state.step > 1 and self.d_rot > 0:
            pos0 = torch.tensor([float(state.step - 1)], device=s0.device, dtype=wd)
            c0, s0_sin = self._rot_cos_sin(pos0, wd)
            return _rotate_state_right(
                s0, c0[0, 0].unsqueeze(0).unsqueeze(2), -s0_sin[0, 0].unsqueeze(0).unsqueeze(2)
            )
        return s0

    def forward_with_state(
        self,
        x_in: Tensor,
        state: KleinGDNState | None = None,
        *,
        read_only: bool = False,
        need_final_state: bool = True,
    ) -> tuple[Tensor, KleinGDNState | None]:
        """Exécute `KleinGDNLayer` sur `[B, T, d]` -> `(out, état labo | None)`."""
        bsz, seq_len, d = x_in.shape
        h, hd = self.n_heads, self.head_dim
        wd = _work_dtype(x_in)
        mm_dtype = self._mm_dtype(x_in)

        q_u = F.normalize(self.w_q(x_in).to(wd).view(bsz, seq_len, h, hd), p=2.0, dim=-1, eps=1e-6)
        psi = self.compute_phi(q_u, mm_dtype=mm_dtype).to(mm_dtype)

        t_start = 0 if (read_only or state is None) else state.step
        positions = torch.arange(t_start, t_start + seq_len, device=x_in.device, dtype=wd)
        cos_t, sin_t = self._rot_cos_sin(positions, wd)
        psi_rot = _rotate_vec_partial(psi, cos_t.to(mm_dtype), sin_t.to(mm_dtype))

        gates = self.w_gates(x_in).to(wd).view(bsz, seq_len, 3, h)
        g_o = torch.sigmoid(gates[:, :, 2, :])  # [B, T, H]

        if read_only:
            if state is None:
                raise ValueError("state est requis lorsque read_only=True")
            s_lab = self._to_lab_frame(state, wd)
            y_ro = torch.einsum("bhvd,bthd->bthv", s_lab, psi_rot.to(wd))
            y_gated = (g_o.unsqueeze(-1) * y_ro).reshape(bsz, seq_len, d).to(self.w_o.weight.dtype)
            out_ro: Tensor = self.w_o(y_gated)
            return out_ro, state

        k_u = F.normalize(self.w_k(x_in).to(wd).view(bsz, seq_len, h, hd), p=2.0, dim=-1, eps=1e-6)
        phi = self.compute_phi(k_u, mm_dtype=mm_dtype).to(mm_dtype)
        phi_rot = _rotate_vec_partial(phi, cos_t.to(mm_dtype), sin_t.to(mm_dtype))
        v = self.w_v(x_in).view(bsz, seq_len, h, self.d_v)

        log_alpha = -F.softplus(gates[:, :, 0, :])
        beta = 2.0 * torch.sigmoid(gates[:, :, 1, :])

        s0: Tensor | None = None if state is None else self._to_lab_frame(state, wd)
        y_h, s_final = klein_gdn_scan(
            psi_rot,
            phi_rot,
            v.to(mm_dtype),
            beta.to(wd),
            log_alpha.to(wd),
            s0=s0,
            chunk_size=self.chunk_size,
            use_fla=self.use_fla,
            output_final_state=need_final_state,
        )
        y_gated = (
            (g_o.unsqueeze(-1) * y_h.to(wd)).reshape(bsz, seq_len, d).to(self.w_o.weight.dtype)
        )
        out: Tensor = self.w_o(y_gated)
        if not need_final_state:
            return out, None
        assert s_final is not None
        return out, KleinGDNState(m_mat=s_final.to(wd), step=t_start + seq_len, comoving=False)

    @torch.no_grad()
    def step_decode(self, x_t: Tensor, state: KleinGDNState) -> tuple[Tensor, KleinGDNState]:
        """Pas incrémental `O(1)` co-mobile exact (`M_t = S_t R(omega_h t)`)."""
        if not state.comoving:
            raise ValueError(
                "step_decode exige un état co-mobile (comoving=True via init_state ou prefill_to_comoving)"
            )
        is_2d = x_t.ndim == 2
        x_seq = x_t.unsqueeze(1) if is_2d else x_t
        if int(x_seq.shape[1]) != 1:
            raise ValueError(f"step_decode attend T=1 (reçu {tuple(x_t.shape)})")

        bsz = int(x_seq.shape[0])
        h, hd = self.n_heads, self.head_dim
        wd = _work_dtype(state.m_mat if state.m_mat.dtype == torch.float64 else x_seq)
        x_w = x_seq.to(self.w_q.weight.dtype)

        q_u = F.normalize(self.w_q(x_w).to(wd).view(bsz, 1, h, hd), p=2.0, dim=-1, eps=1e-6)
        k_u = F.normalize(self.w_k(x_w).to(wd).view(bsz, 1, h, hd), p=2.0, dim=-1, eps=1e-6)
        psi = self.compute_phi(q_u, mm_dtype=wd)[:, 0]  # [B, H, D]
        phi = self.compute_phi(k_u, mm_dtype=wd)[:, 0]  # [B, H, D]
        v = self.w_v(x_w).to(wd).view(bsz, h, self.d_v)

        gates = self.w_gates(x_w).to(wd).view(bsz, 3, h)
        alpha = torch.exp(-F.softplus(gates[:, 0, :]))  # [B, H]
        beta = 2.0 * torch.sigmoid(gates[:, 1, :])  # [B, H]
        g_o = torch.sigmoid(gates[:, 2, :])  # [B, H]

        m_prev = state.m_mat.to(wd)
        if state.step > 0 and self.d_rot > 0:
            pos1 = torch.ones((1,), device=x_seq.device, dtype=wd)
            cos_1, sin_1 = self._rot_cos_sin(pos1, wd)
            m_rot = _rotate_state_right(
                m_prev, cos_1[0, 0].unsqueeze(0).unsqueeze(2), sin_1[0, 0].unsqueeze(0).unsqueeze(2)
            )
        else:
            m_rot = m_prev

        m_dot_phi = torch.einsum("bhvd,bhd->bhv", m_rot, phi)
        u_t = beta.unsqueeze(-1) * (v - alpha.unsqueeze(-1) * m_dot_phi)
        m_next = alpha.unsqueeze(-1).unsqueeze(-1) * m_rot + torch.einsum("bhv,bhd->bhvd", u_t, phi)
        y_t = g_o.unsqueeze(-1) * torch.einsum("bhvd,bhd->bhv", m_next, psi)
        out_bt = y_t.reshape(bsz, 1, self.d_model).to(self.w_o.weight.dtype)
        out: Tensor = self.w_o(out_bt)
        return (out[:, 0, :] if is_2d else out), KleinGDNState(
            m_mat=m_next.to(state.m_mat.dtype), step=state.step + 1, comoving=True
        )

    @torch.no_grad()
    def inspect_batch(self, x_in: Tensor) -> dict[str, float]:
        """Retourne les statistiques de portes `(alpha, beta, g_o, tau, g_omega)` pour diagnostic."""
        bsz, seq_len, _ = x_in.shape
        gates = self.w_gates(x_in).float().view(bsz, seq_len, 3, self.n_heads)
        alpha = torch.exp(-F.softplus(gates[:, :, 0, :]))
        beta = 2.0 * torch.sigmoid(gates[:, :, 1, :])
        g_o = torch.sigmoid(gates[:, :, 2, :])
        return {
            "mean_alpha": float(alpha.mean().item()),
            "mean_beta": float(beta.mean().item()),
            "mean_go": float(g_o.mean().item()),
            "tau_mean": float(self.tau_values().float().mean().item()),
            "g_omega_mean": float(self.g_omega_values().float().mean().item()),
        }

    def forward(self, x_in: Tensor) -> Tensor:
        out, _ = self.forward_with_state(x_in)
        return out


class KleinGDNBlock(nn.Module):
    """Bloc sphérique pur `KleinGDNLayer + SwiGLU` avec `exp_sphere` symétrique (zéro `RMSNorm`)."""

    def __init__(self, cfg: KleinGDNConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.scale_rms = math.sqrt(float(cfg.d_sphere))
        self.lam_0 = (
            nn.Parameter(torch.full((1,), float(cfg.lam_0_init))) if cfg.use_x0_skip else None
        )
        self.mem = KleinGDNLayer(
            cfg.d_model,
            cfg.n_heads,
            d_state=cfg.d_state,
            rot_frac=cfg.rot_frac,
            tau_init=cfg.tau_init,
            n_eff_layers=cfg.n_layers * cfg.k_train,
            use_fla=cfg.use_fla,
            chunk_size=cfg.chunk_size,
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
        d_ff = int(h_ff_f.shape[-1])
        g_ff = 32 if d_ff % 32 == 0 else (16 if d_ff % 16 == 0 else d_ff)
        h_g = h_ff_f.view(*h_ff_f.shape[:-1], -1, g_ff)
        h_klein = (h_g * torch.rsqrt(1.0 + h_g.pow(2).mean(dim=-1, keepdim=True))).reshape_as(
            h_ff_f
        )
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
        mem_state: KleinGDNState | None = None,
        read_only: bool = False,
        need_final_state: bool = True,
    ) -> tuple[Tensor, KleinGDNState | None]:
        bsz, seq_len, n_s, d_s = st.shape
        x_in = self._sphere_to_model(st)
        y_mem, nxt = self.mem.forward_with_state(
            x_in.to(self.mem.w_q.weight.dtype),
            mem_state,
            read_only=read_only,
            need_final_state=need_final_state,
        )
        v_mem = y_mem.float().reshape(bsz, seq_len, n_s, d_s) / self.scale_rms
        q = exp_sphere(st, self._add_anchor(st, v_mem, x0))
        return self._apply_ff(q, x0), nxt

    def forward(self, st: Tensor, *, x0: Tensor | None = None) -> Tensor:
        out, _ = self.forward_with_state(st, x0=x0, need_final_state=False)
        return out

    def step_decode_block(
        self, st_t: Tensor, x0_t: Tensor | None, state: KleinGDNState
    ) -> tuple[Tensor, KleinGDNState]:
        bsz, n_s, d_s = st_t.shape
        x_in = (self.scale_rms * st_t.float()).reshape(bsz, self.cfg.d_model)
        y_mem, nxt = self.mem.step_decode(x_in.to(self.mem.w_q.weight.dtype), state)
        v_mem = y_mem.float().reshape(bsz, n_s, d_s) / self.scale_rms
        q = exp_sphere(st_t, self._add_anchor(st_t, v_mem, x0_t))
        return self._apply_ff(q, x0_t), nxt


class KleinGDNLM(nn.Module):
    """Modèle sphérique autonome multimodal `G1-Klein-GDN` (`O(1)` en `T`)."""

    def __init__(self, cfg: KleinGDNConfig) -> None:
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
        self.blocks = nn.ModuleList([KleinGDNBlock(cfg) for _ in range(cfg.n_layers)])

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
        mem_states: list[KleinGDNState] | None = None,
        *,
        read_only: bool = False,
        need_final_state: bool = True,
    ) -> tuple[Tensor, list[KleinGDNState] | None]:
        next_states: list[KleinGDNState] | None = [] if need_final_state else None
        for idx, blk in enumerate(self.blocks):
            assert isinstance(blk, KleinGDNBlock)
            pre = None if mem_states is None else mem_states[idx]
            st, nxt = blk.forward_with_state(
                st, x0=x0, mem_state=pre, read_only=read_only, need_final_state=need_final_state
            )
            if next_states is not None:
                assert nxt is not None
                next_states.append(nxt)
        return st.float(), next_states

    def _hidden_from_state(self, st: Tensor) -> Tensor:
        tau_out = _tau_out_from_raw(self.raw_tau_out, self.tau_out_max)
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
        query_pos: Tensor | int | None = None,
        return_trace: bool = False,
        return_prev: bool = False,
        inputs_embeds: Tensor | None = None,
    ) -> EquilibriumOutput:
        """Itère `k_iters` fois (`r=1` en écriture, `r>=2` en `read_only=True`) avec BPTT tronquée."""
        del dt, query_pos, return_prev
        if k_iters < 1 or grad_iters < 0:
            raise ValueError(f"Paramètres invalides : k_iters={k_iters}, grad_iters={grad_iters}")
        active_iters = min(k_iters, grad_iters)
        warm = k_iters - active_iters
        x0 = self._resolve_init(token_ids, inputs_embeds)
        x0_use = x0 if self.cfg.use_x0_skip else None
        st = x0
        mem_states: list[KleinGDNState] | None = None
        vel_trace: list[float] | None = [] if return_trace else None
        logits_prev: Tensor | None = None
        vel_sq_last: Tensor | None = None
        vel_sq_prev: Tensor | None = None
        geo_bt = torch.zeros((int(x0.shape[0]), int(x0.shape[1])), device=x0.device)

        if warm > 0:
            if grad_iters > 0:
                # r=0 (read_only=False) reste dans le graphe autograd pour propager les gradients
                # vers w_k, w_v, log_alpha et beta même quand grad_iters < k_iters.
                nxt0, mem_states = self._iter_blocks(
                    st, x0_use, mem_states, read_only=False, need_final_state=True
                )
                geo_bt = _geodesic_dist(nxt0, st).mean(dim=-1)
                vel_sq_prev = vel_sq_last
                vel_sq_last = geo_bt.pow(2)
                if 0 == k_iters - 2:
                    logits_prev = self._readout_logits(nxt0)
                if vel_trace is not None:
                    vel_trace.append(float(geo_bt.detach().mean().item()))
                st = nxt0.detach()
                r_start = 1
            else:
                r_start = 0

            if r_start < warm:
                mem_warm: list[KleinGDNState] | None = (
                    None if mem_states is None else [_detach_klein_state(ms) for ms in mem_states]
                )
                with torch.no_grad():
                    for r in range(r_start, warm):
                        nxt, mem_warm = self._iter_blocks(
                            st, x0_use, mem_warm, read_only=(r > 0), need_final_state=True
                        )
                        geo_bt = _geodesic_dist(nxt, st).mean(dim=-1)
                        vel_sq_prev = vel_sq_last
                        vel_sq_last = geo_bt.pow(2)
                        if r == k_iters - 2:
                            logits_prev = self._readout_logits(nxt)
                        if vel_trace is not None:
                            vel_trace.append(float(geo_bt.detach().mean().item()))
                        st = nxt
                st = st.detach()
                if grad_iters == 0:
                    mem_states = mem_warm

        for r in range(warm, k_iters):
            nxt, nxt_mem = self._iter_blocks(
                st, x0_use, mem_states, read_only=(r > 0), need_final_state=(r == 0)
            )
            if r == 0:
                mem_states = nxt_mem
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
        mem_states: list[KleinGDNState] | None = None
        active = torch.ones((bsz,), device=x0.device, dtype=torch.bool)
        k_used = torch.full((bsz,), k_max, device=x0.device, dtype=torch.long)
        out_logits: Tensor | None = None
        vel_trace_list: list[Tensor] = []

        for step in range(1, k_max + 1):
            nxt, nxt_mem = self._iter_blocks(
                st, x0_use, mem_states, read_only=(step > 1), need_final_state=(step == 1)
            )
            if step == 1:
                mem_states = nxt_mem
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

    def forward_prose(
        self,
        token_ids: Tensor | None = None,
        *,
        n_loops: int | None = None,
        dt: float | None = None,
        return_hidden: bool = False,
        inputs_embeds: Tensor | None = None,
    ) -> Tensor:
        """Passe prose directe (`n_loops` passes, défaut `cfg.k_train`, sans état final)."""
        del dt
        k = self.cfg.k_train if n_loops is None else int(n_loops)
        x0 = st = self._resolve_init(token_ids, inputs_embeds)
        x0_use = x0 if self.cfg.use_x0_skip else None
        for _ in range(max(1, k)):
            st, _ = self._iter_blocks(st, x0_use, need_final_state=False)
        h = self._hidden_from_state(st)
        if return_hidden:
            return h
        logits: Tensor = self.head(h)
        return logits

    def forward(
        self,
        token_ids: Tensor | None = None,
        *,
        n_loops: int | None = None,
        k_iters: int | None = None,
        return_hidden: bool = False,
        inputs_embeds: Tensor | None = None,
    ) -> Tensor:
        """Interface unifiée (`forward_prose` ou `forward_equilibrium` si `k_iters` fourni)."""
        if k_iters is not None:
            return self.forward_equilibrium(
                token_ids, k_iters=k_iters, grad_iters=k_iters, inputs_embeds=inputs_embeds
            ).logits
        return self.forward_prose(
            token_ids, n_loops=n_loops, return_hidden=return_hidden, inputs_embeds=inputs_embeds
        )

    def forward_logits_hidden_drift(
        self,
        token_ids: Tensor | None = None,
        *,
        n_loops: int | None = None,
        dt: float | None = None,
        inputs_embeds: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, float]:
        """Retourne `(logits, hidden, max_sphere_norm_drift)`."""
        del dt
        k = self.cfg.k_train if n_loops is None else int(n_loops)
        x0 = st = self._resolve_init(token_ids, inputs_embeds)
        x0_use = x0 if self.cfg.use_x0_skip else None
        for _ in range(max(1, k)):
            st, _ = self._iter_blocks(st, x0_use, need_final_state=False)
        h = self._hidden_from_state(st)
        logits: Tensor = self.head(h)
        return logits, h, max_sphere_norm_drift(st)

    def init_decode_states(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> list[KleinGDNState]:
        """Initialise la liste des états co-mobiles `O(1)` par couche."""
        states: list[KleinGDNState] = []
        for blk in self.blocks:
            assert isinstance(blk, KleinGDNBlock)
            states.append(blk.mem.init_state(batch_size, device, dtype))
        return states

    @torch.no_grad()
    def prefill_decode_states(
        self,
        token_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        state_dtype: torch.dtype = torch.float32,
    ) -> tuple[Tensor, Tensor, list[KleinGDNState]]:
        """Préfill `O(1)` complet converti en états co-mobiles prêts pour `step_decode`."""
        if self.cfg.k_train != 1:
            raise ValueError("prefill_decode_states exige k_train=1")
        x0 = st = self._resolve_init(token_ids, inputs_embeds)
        x0_use = x0 if self.cfg.use_x0_skip else None
        st_fin, mem_states = self._iter_blocks(st, x0_use, need_final_state=True)
        assert mem_states is not None
        comov_states: list[KleinGDNState] = []
        for blk, ms in zip(self.blocks, mem_states, strict=True):
            assert isinstance(blk, KleinGDNBlock)
            cm = blk.mem.prefill_to_comoving(ms)
            comov_states.append(
                KleinGDNState(m_mat=cm.m_mat.to(state_dtype), step=cm.step, comoving=True)
            )
        h = self._hidden_from_state(st_fin)
        logits: Tensor = self.head(h)
        return logits, h, comov_states

    @torch.no_grad()
    def step_decode(
        self,
        token_ids: Tensor | None = None,
        states: list[KleinGDNState] | None = None,
        *,
        inputs_embeds: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, list[KleinGDNState]]:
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
            if int(emb_seq.shape[1]) != 1:
                raise ValueError(f"step_decode attend T=1 (reçu {tuple(inputs_embeds.shape)})")
            x0_t = self._init_embeds(emb_seq)[:, 0]
        else:
            assert token_ids is not None
            is_single = token_ids.ndim == 1
            ids = token_ids.unsqueeze(1) if is_single else token_ids
            if int(ids.shape[1]) != 1:
                raise ValueError(f"step_decode attend T=1 (reçu {tuple(token_ids.shape)})")
            x0_t = self._init_state(ids)[:, 0]

        st_t = x0_t
        x0_use = x0_t if self.cfg.use_x0_skip else None
        next_states: list[KleinGDNState] = []
        for blk, pre_st in zip(self.blocks, states, strict=True):
            assert isinstance(blk, KleinGDNBlock)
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
    ) -> KleinGDNLM:
        """Guided Capacity Expansion à choc nul (`|Δlogits_0| == 0`, One-Way Active Channels)."""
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
            raise ValueError("expand_capacity avec new_n_heads > n_heads exige tie_weights=False")

        target_d = target_h * hd
        new_cfg = KleinGDNConfig(
            vocab_size=old_cfg.vocab_size,
            d_model=target_d,
            n_layers=old_cfg.n_layers,
            n_heads=target_h,
            d_state=old_cfg.d_state,
            d_ff=target_ff,
            rot_frac=old_cfg.rot_frac,
            tau_init=old_cfg.tau_init,
            lam_0_init=old_cfg.lam_0_init,
            use_x0_skip=old_cfg.use_x0_skip,
            tie_weights=old_cfg.tie_weights,
            k_train=old_cfg.k_train,
            use_fla=old_cfg.use_fla,
            chunk_size=old_cfg.chunk_size,
        )
        ref_p = self.emb.weight
        expanded = KleinGDNLM(new_cfg).to(device=ref_p.device, dtype=ref_p.dtype)

        with torch.no_grad():
            expanded.emb.weight[:, :old_d].copy_(self.emb.weight)
            if target_h > old_h:
                nn.init.normal_(expanded.emb.weight[:, old_d:], std=0.02)
            expanded.head.weight[:, :old_d].copy_(self.head.weight)
            if target_h > old_h:
                expanded.head.weight[:, old_d:].zero_()
            expanded.raw_tau_out[:old_h].copy_(self.raw_tau_out)

            for old_blk, new_blk in zip(self.blocks, expanded.blocks, strict=True):
                assert isinstance(old_blk, KleinGDNBlock)
                assert isinstance(new_blk, KleinGDNBlock)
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

                for g_idx in range(3):
                    o_off = g_idx * old_h
                    n_off = g_idx * target_h
                    nm.w_gates.weight[n_off : n_off + old_h, :old_d].copy_(
                        om.w_gates.weight[o_off : o_off + old_h, :old_d]
                    )
                    nm.w_gates.bias[n_off : n_off + old_h].copy_(
                        om.w_gates.bias[o_off : o_off + old_h]
                    )
                    if target_h > old_h:
                        nm.w_gates.weight[n_off : n_off + old_h, old_d:].zero_()
                        nn.init.normal_(
                            nm.w_gates.weight[n_off + old_h : n_off + target_h, :], std=0.02
                        )

                nm.p_rkhs[:old_h].copy_(om.p_rkhs)
                nm.raw_tau[:old_h].copy_(om.raw_tau)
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

        return expanded
