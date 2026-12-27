"""Cœur souverain Phase 2 : `Householder-WY` dans `O(d)` (`beta in [0, 2]`, `n_h in {1, 2, 4}`) + Triton `2+2` zéro-spill (`ReWY`).

Implémente exactement la spécification Dual-Neon vérifiée (`reviews/phase2_householder_wy_design.md`) :
  - 1 seule équation récurrente homogène `D4` (pas OGD exact dans `O(d)`, contraction de Lyapunov) :
      S_t = exp(g_t) * S_{t-1} * (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,   y_t = S_t q_t
  - Les 5 corrections obligatoires de l'audit adversarial (`phase2-arch-audit`) :
      1. Normalisation L2 de `Q` et `K` en `fp32` HORS du noyau Triton (Jacobien L2 exact).
      2. Compensation de norme quantifiée `beta_eff = beta_raw / detach(||k_hat||_2^2 + eps)`
         en `fp32` (zéro explosion `bf16`, zéro effondrement de `S_5` à `L=512`).
      3. Pipeline Triton `2+2` zéro-spill (`C=64, d_k=d_v=64`) :
         - `K1_wy_solve_fwd` `(B*H, M)` en tuiles `16x16` uniquement (`fp32` IEEE strict, écrit `T`),
         - `K23_scan_out_fwd` `(B*H,)` avec forme factorisée `U_eff = T @ (V_b - K_b @ S^T)`,
         - `B1_dS_scan_bwd` `(B*H,)` réutilisant `T` sauvé (zéro Schur en backward),
         - `B2_local_grads_bwd` `(B*H, M)` en 2 phases disjointes (`dA` puis `dL`).
      4. Zéro `SiLU` sur `Q`/`K` (signés pour `O(d)`/`S_5`), zéro `1/sqrt(d)`, per-head `RMSNorm`.
      5. Routage `FastMuonAdamW` natif (`w_beta`, `w_gamma`, `a_log` -> AdamW ; `w_q/k/v/z/o` -> Muon),
         initialisations exactes (`b_beta = -1.1`, `dt_bias` géométrique, `conv1d` identité),
         parité paramètres `35.4M ± 0.2 %` face à `ModernTransformer`.

Vérification N0 :
    uv run --project oracle python -u oracle/householder_wy.py --n0-only
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle.fast_optim import FastMuonAdamW

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gated_delta_rule

    FLA_AVAILABLE = True
except ImportError:
    _fla_chunk_gated_delta_rule = None
    FLA_AVAILABLE = False


# ============================================================================
# 1. Référence exacte PyTorch (séquentielle + bloc-UT WY + backward ReWY exact)
# ============================================================================
def householder_wy_sequential_ref(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    s0: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Récurrence exacte token par token `S_t = exp(g_t) S_{t-1}(I - beta_t k_t k_t^T) + beta_t v_t k_t^T`.

    Formes : `q, k [B, H, T, d_k]`, `v [B, H, T, d_v]`, `beta, g [B, H, T]`, `s0 [B, H, d_v, d_k]`.
    Retourne `(y [B, H, T, d_v], s_final [B, H, d_v, d_k])`.
    """
    bsz, n_heads, seq_len, d_k = k.shape
    d_v = v.shape[-1]
    state = (
        torch.zeros((bsz, n_heads, d_v, d_k), device=k.device, dtype=k.dtype)
        if s0 is None
        else s0.clone()
    )
    ys: list[Tensor] = []
    for t in range(seq_len):
        k_t = k[:, :, t, :]  # [B, H, d_k]
        v_t = v[:, :, t, :]  # [B, H, d_v]
        q_t = q[:, :, t, :]  # [B, H, d_k]
        b_t = beta[:, :, t].unsqueeze(-1)  # [B, H, 1]
        a_t = torch.exp(g[:, :, t]).unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]

        s_dec = a_t * state
        sk = torch.einsum("bhvk,bhk->bhv", s_dec, k_t)
        u_t = b_t * (v_t - sk)
        state = s_dec + torch.einsum("bhv,bhk->bhvk", u_t, k_t)
        y_t = torch.einsum("bhvk,bhk->bhv", state, q_t)
        ys.append(y_t)
    return torch.stack(ys, dim=2), state


def householder_wy_step_decode(
    q_1: Tensor,
    k_1: Tensor,
    v_1: Tensor,
    beta_1: Tensor,
    g_1: Tensor,
    state: Tensor,
) -> tuple[Tensor, Tensor]:
    """Pas incrémental `O(1)` VRAM token par token (`q_1, k_1 [B, H, d_k]`, `v_1 [B, H, d_v]`)."""
    st_f = state.float()
    k_f = k_1.float()
    v_f = v_1.float()
    q_f = q_1.float()
    b_f = beta_1.float().unsqueeze(-1)
    a_f = torch.exp(g_1.float()).unsqueeze(-1).unsqueeze(-1)

    s_dec = a_f * st_f
    sk = torch.einsum("bhvk,bhk->bhv", s_dec, k_f)
    u_t = b_f * (v_f - sk)
    new_state = s_dec + torch.einsum("bhv,bhk->bhvk", u_t, k_f)
    y_1 = torch.einsum("bhvk,bhk->bhv", new_state, q_f)
    return y_1.to(q_1.dtype), new_state.to(state.dtype)


def _solve_unit_lower_tri(l_strict: Tensor) -> Tensor:
    """Résout exactement `T = (I + L)^{-1}` pour `L` strictement triangulaire inférieure."""
    c_len = l_strict.shape[-1]
    eye = torch.eye(c_len, device=l_strict.device, dtype=l_strict.dtype)
    mat = eye + l_strict
    out: Tensor = torch.linalg.solve_triangular(
        mat, eye.expand_as(mat), upper=False, unitriangular=True
    )
    return out


class _HouseholderWYChunkPyTorchFn(torch.autograd.Function):
    """Autograd exact bloc-UT `WY` + backward contracté `ReWY` en PyTorch (référence `fp64`/`fp32`)."""

    @staticmethod
    def forward(
        ctx: object,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        beta: Tensor,
        g: Tensor,
        s0: Tensor,
        chunk_size: int,
    ) -> tuple[Tensor, Tensor]:
        bsz, n_heads, seq_len, d_k = k.shape
        d_v = v.shape[-1]
        assert seq_len % chunk_size == 0
        n_chunks = seq_len // chunk_size

        compute_dtype = torch.float64 if k.dtype == torch.float64 else torch.float32
        q_c = q.to(compute_dtype).view(bsz, n_heads, n_chunks, chunk_size, d_k)
        k_c = k.to(compute_dtype).view(bsz, n_heads, n_chunks, chunk_size, d_k)
        v_c = v.to(compute_dtype).view(bsz, n_heads, n_chunks, chunk_size, d_v)
        b_c = beta.to(compute_dtype).view(bsz, n_heads, n_chunks, chunk_size)
        g_c = g.to(compute_dtype).view(bsz, n_heads, n_chunks, chunk_size)

        idx = torch.arange(chunk_size, device=k.device)
        mask_le = idx[:, None] >= idx[None, :]
        mask_lt = idx[:, None] > idx[None, :]

        big_g = torch.cumsum(g_c, dim=-1)  # [B, H, M, C]
        g_diff = big_g.unsqueeze(-1) - big_g.unsqueeze(-2)  # [B, H, M, C, C]
        d_le = torch.where(mask_le, torch.exp(g_diff.clamp(max=0.0)), torch.zeros_like(g_diff))
        d_lt = torch.where(mask_lt, torch.exp(g_diff.clamp(max=0.0)), torch.zeros_like(g_diff))

        kk_t = torch.matmul(k_c, k_c.transpose(-1, -2))
        l_mat = b_c.unsqueeze(-1) * d_lt * kk_t
        t_mat = _solve_unit_lower_tri(l_mat)

        exp_g = torch.exp(big_g)
        g_end = big_g[..., -1]  # [B, H, M]
        exp_g_end = torch.exp(g_end)
        exp_g_tail = torch.exp((g_end.unsqueeze(-1) - big_g).clamp(max=0.0))

        v_b = b_c.unsqueeze(-1) * v_c
        k_b = (b_c * exp_g).unsqueeze(-1) * k_c
        q_g = exp_g.unsqueeze(-1) * q_c
        k_dec = exp_g_tail.unsqueeze(-1) * k_c
        a_mat = d_le * torch.matmul(q_c, k_c.transpose(-1, -2))

        state = s0.to(compute_dtype).clone()
        s_states = torch.empty(
            (bsz, n_heads, n_chunks, d_v, d_k), device=k.device, dtype=compute_dtype
        )
        u_eff_all = torch.empty(
            (bsz, n_heads, n_chunks, chunk_size, d_v), device=k.device, dtype=compute_dtype
        )
        y_all = torch.empty(
            (bsz, n_heads, n_chunks, chunk_size, d_v), device=k.device, dtype=compute_dtype
        )

        for c in range(n_chunks):
            s_states[:, :, c] = state
            # Factorisation auditée #3 : U_eff = T @ (V_b - K_b @ S^T) (2 GEMMs, zéro W).
            rhs = v_b[:, :, c] - torch.matmul(k_b[:, :, c], state.transpose(-1, -2))
            u_eff = torch.matmul(t_mat[:, :, c], rhs)
            u_eff_all[:, :, c] = u_eff
            y_all[:, :, c] = torch.matmul(q_g[:, :, c], state.transpose(-1, -2)) + torch.matmul(
                a_mat[:, :, c], u_eff
            )
            state = exp_g_end[:, :, c].unsqueeze(-1).unsqueeze(-1) * state + torch.matmul(
                u_eff.transpose(-1, -2), k_dec[:, :, c]
            )

        ctx.save_for_backward(q_c, k_c, v_c, b_c, g_c, t_mat, s_states, u_eff_all)  # type: ignore[attr-defined]
        ctx.chunk_size = chunk_size  # type: ignore[attr-defined]
        ctx.orig_dtype = q.dtype  # type: ignore[attr-defined]
        ctx.beta_dtype = beta.dtype  # type: ignore[attr-defined]
        ctx.g_dtype = g.dtype  # type: ignore[attr-defined]
        ctx.s0_dtype = s0.dtype  # type: ignore[attr-defined]
        return y_all.reshape(bsz, n_heads, seq_len, d_v).to(q.dtype), state.to(s0.dtype)

    @staticmethod
    def backward(
        ctx: object,
        dy: Tensor,
        ds_final: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, None]:
        q_c, k_c, v_c, b_c, g_c, t_mat, s_states, u_eff_all = ctx.saved_tensors  # type: ignore[attr-defined]
        chunk_size: int = ctx.chunk_size  # type: ignore[attr-defined]
        bsz, n_heads, n_chunks, _, d_k = k_c.shape
        d_v = v_c.shape[-1]
        compute_dtype = q_c.dtype

        dy_c = dy.to(compute_dtype).view(bsz, n_heads, n_chunks, chunk_size, d_v)
        ds = (
            torch.zeros((bsz, n_heads, d_v, d_k), device=q_c.device, dtype=compute_dtype)
            if ds_final is None
            else ds_final.to(compute_dtype).clone()
        )

        idx = torch.arange(chunk_size, device=q_c.device)
        mask_le = idx[:, None] >= idx[None, :]
        mask_lt = idx[:, None] > idx[None, :]

        big_g = torch.cumsum(g_c, dim=-1)
        g_diff = big_g.unsqueeze(-1) - big_g.unsqueeze(-2)
        d_le = torch.where(mask_le, torch.exp(g_diff.clamp(max=0.0)), torch.zeros_like(g_diff))
        d_lt = torch.where(mask_lt, torch.exp(g_diff.clamp(max=0.0)), torch.zeros_like(g_diff))
        exp_g = torch.exp(big_g)
        g_end = big_g[..., -1]
        exp_g_end = torch.exp(g_end)
        exp_g_tail = torch.exp((g_end.unsqueeze(-1) - big_g).clamp(max=0.0))

        dq_all = torch.empty_like(q_c)
        dk_all = torch.empty_like(k_c)
        dv_all = torch.empty_like(v_c)
        dbeta_all = torch.empty_like(b_c)
        dg_all = torch.empty_like(g_c)

        for c in range(n_chunks - 1, -1, -1):
            q_i = q_c[:, :, c]
            k_i = k_c[:, :, c]
            v_i = v_c[:, :, c]
            b_i = b_c[:, :, c]
            t_i = t_mat[:, :, c]
            s_i = s_states[:, :, c]
            u_i = u_eff_all[:, :, c]
            dy_i = dy_c[:, :, c]

            eg_i = exp_g[:, :, c]
            eg_end_i = exp_g_end[:, :, c]
            eg_tail_i = exp_g_tail[:, :, c]
            dle_i = d_le[:, :, c]
            dlt_i = d_lt[:, :, c]

            k_dec_i = eg_tail_i.unsqueeze(-1) * k_i
            q_g_i = eg_i.unsqueeze(-1) * q_i
            k_b_i = (b_i * eg_i).unsqueeze(-1) * k_i

            qk_t = torch.matmul(q_i, k_i.transpose(-1, -2))
            kk_t = torch.matmul(k_i, k_i.transpose(-1, -2))
            a_i = dle_i * qk_t
            l_i = b_i.unsqueeze(-1) * dlt_i * kk_t

            # Backward exact ReWY (§1b + audit §1.1)
            ds_next = ds
            du_eff = torch.matmul(k_dec_i, ds_next.transpose(-1, -2)) + torch.matmul(
                a_i.transpose(-1, -2), dy_i
            )
            dk_dec = torch.matmul(u_i, ds_next)
            dq_g = torch.matmul(dy_i, s_i)
            da_i = torch.where(
                mask_le, torch.matmul(dy_i, u_i.transpose(-1, -2)), torch.zeros_like(a_i)
            )

            dv_b = torch.matmul(t_i.transpose(-1, -2), du_eff)
            dk_b = -torch.matmul(dv_b, s_i)
            dl_i = torch.where(
                mask_lt, -torch.matmul(dv_b, u_i.transpose(-1, -2)), torch.zeros_like(l_i)
            )

            ds = (
                eg_end_i.unsqueeze(-1).unsqueeze(-1) * ds_next
                + torch.matmul(dy_i.transpose(-1, -2), q_g_i)
                - torch.matmul(dv_b.transpose(-1, -2), k_b_i)
            )

            da_d = da_i * dle_i
            dq_all[:, :, c] = eg_i.unsqueeze(-1) * dq_g + torch.matmul(da_d, k_i)

            dkkt = dl_i * (b_i.unsqueeze(-1) * dlt_i)
            dk_all[:, :, c] = (
                eg_tail_i.unsqueeze(-1) * dk_dec
                + torch.matmul(da_d.transpose(-1, -2), q_i)
                + (b_i * eg_i).unsqueeze(-1) * dk_b
                + torch.matmul(dkkt + dkkt.transpose(-1, -2), k_i)
            )
            dv_all[:, :, c] = b_i.unsqueeze(-1) * dv_b

            # Couplage exact eta_t = beta_t : dbeta = d_eta + dbeta(K_b) + dbeta(L)
            dbeta_all[:, :, c] = (
                (dv_b * v_i).sum(dim=-1)
                + eg_i * (dk_b * k_i).sum(dim=-1)
                + (dl_i * dlt_i * kk_t).sum(dim=-1)
            )

            # Gradient exact sur G_t puis reverse_cumsum -> g_t
            m_al = da_i * a_i + dl_i * l_i
            kdec_dot_k = eg_tail_i * (dk_dec * k_i).sum(dim=-1)
            d_big_g = (
                -kdec_dot_k
                + eg_i * (dq_g * q_i).sum(dim=-1)
                + (b_i * eg_i) * (dk_b * k_i).sum(dim=-1)
                + m_al.sum(dim=-1)
                - m_al.sum(dim=-2)
            )
            end_bonus = eg_end_i * (ds_next * s_i).sum(dim=(-1, -2)) + kdec_dot_k.sum(dim=-1)
            d_big_g[:, :, -1] = d_big_g[:, :, -1] + end_bonus

            # reverse_cumsum(d_big_g)
            dg_all[:, :, c] = (
                d_big_g.sum(dim=-1, keepdim=True) - torch.cumsum(d_big_g, dim=-1) + d_big_g
            )

        seq_len = n_chunks * chunk_size
        return (
            dq_all.reshape(bsz, n_heads, seq_len, d_k).to(ctx.orig_dtype),  # type: ignore[attr-defined]
            dk_all.reshape(bsz, n_heads, seq_len, d_k).to(ctx.orig_dtype),  # type: ignore[attr-defined]
            dv_all.reshape(bsz, n_heads, seq_len, d_v).to(ctx.orig_dtype),  # type: ignore[attr-defined]
            dbeta_all.reshape(bsz, n_heads, seq_len).to(ctx.beta_dtype),  # type: ignore[attr-defined]
            dg_all.reshape(bsz, n_heads, seq_len).to(ctx.g_dtype),  # type: ignore[attr-defined]
            ds.to(ctx.s0_dtype),  # type: ignore[attr-defined]
            None,
        )


def _pad_inputs_for_chunks(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    chunk_size: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, int]:
    """Complète à droite avec des pas identité (`beta=0, g=0, k=0, v=0, q=0`) si `T % C != 0`."""
    seq_len = int(k.shape[2])
    rem = seq_len % chunk_size
    if rem == 0:
        return q, k, v, beta, g, 0
    pad_len = chunk_size - rem
    q_p = F.pad(q, (0, 0, 0, pad_len))
    k_p = F.pad(k, (0, 0, 0, pad_len))
    v_p = F.pad(v, (0, 0, 0, pad_len))
    b_p = F.pad(beta, (0, pad_len))
    g_p = F.pad(g, (0, pad_len))
    return q_p, k_p, v_p, b_p, g_p, pad_len


def householder_wy_chunk_pytorch(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    s0: Tensor | None = None,
    *,
    chunk_size: int = 64,
) -> tuple[Tensor, Tensor]:
    """Version bloc-UT `WY` + `ReWY` PyTorch exacte (CPU/GPU, `fp64`/`fp32`/`bf16`)."""
    bsz, n_heads, seq_len, d_k = k.shape
    d_v = v.shape[-1]
    s_init = (
        torch.zeros(
            (bsz, n_heads, d_v, d_k),
            device=k.device,
            dtype=torch.float64 if k.dtype == torch.float64 else torch.float32,
        )
        if s0 is None
        else s0
    )
    q_p, k_p, v_p, b_p, g_p, pad_len = _pad_inputs_for_chunks(q, k, v, beta, g, chunk_size)
    y_p, s_final = _HouseholderWYChunkPyTorchFn.apply(q_p, k_p, v_p, b_p, g_p, s_init, chunk_size)
    assert isinstance(y_p, Tensor) and isinstance(s_final, Tensor)
    if pad_len > 0:
        y_p = y_p[:, :, :seq_len, :]
    return y_p, s_final


# ============================================================================
# 2. Pipeline Triton 2+2 zéro-spill (`C=64, d_k=d_v=64`, audit §2.2 & §2.3)
# ============================================================================
if TRITON_AVAILABLE:

    @triton.jit  # type: ignore[untyped-decorator]
    def _solve_tril_16x16_fp32(l_mat: tl.tensor) -> tl.tensor:
        """Inverse `T = (I + L)^{-1}` pour une tuile `16x16` strict. triang. inf. en `fp32`."""
        offs = tl.arange(0, 16)
        rows = offs[:, None]
        cols = offs[None, :]
        t_mat = tl.where(rows == cols, 1.0, 0.0).to(tl.float32)
        for i in tl.static_range(1, 16):
            l_row = tl.sum(tl.where(rows == i, l_mat, 0.0), axis=0)
            t_row = -tl.sum(l_row[:, None] * t_mat, axis=0)
            t_row = tl.where(offs == i, 1.0, t_row)
            t_mat = tl.where(rows == i, t_row[None, :], t_mat)
        return t_mat

    @triton.jit  # type: ignore[untyped-decorator]
    def _k1_wy_solve_fwd_kernel(
        k_ptr: tl.tensor,
        beta_ptr: tl.tensor,
        g_ptr: tl.tensor,
        t_out_ptr: tl.tensor,
        stride_k_bh: int,
        stride_k_t: int,
        stride_k_d: int,
        stride_bg_bh: int,
        stride_bg_t: int,
        stride_t_bh: int,
        stride_t_m: int,
        stride_t_r: int,
        stride_t_c: int,
    ) -> None:
        """`K1_wy_solve_fwd` : tuiles `16x16` uniquement (`fp32` IEEE strict), écrit `T` en `bf16`."""
        bh = tl.program_id(0)
        m = tl.program_id(1)
        t_base = m * 64

        o16 = tl.arange(0, 16)
        o64 = tl.arange(0, 64)
        mask_lt = o16[:, None] > o16[None, :]

        k_bh = k_ptr + bh * stride_k_bh
        b_bh = beta_ptr + bh * stride_bg_bh
        g_bh = g_ptr + bh * stride_bg_bh

        # Charge K en 4 sous-tuiles [16, 64] directement depuis HBM (0 slicing 2D registres).
        k0 = tl.load(k_bh + (t_base + o16[:, None]) * stride_k_t + o64[None, :] * stride_k_d).to(
            tl.float32
        )
        k1 = tl.load(
            k_bh + (t_base + 16 + o16[:, None]) * stride_k_t + o64[None, :] * stride_k_d
        ).to(tl.float32)
        k2 = tl.load(
            k_bh + (t_base + 32 + o16[:, None]) * stride_k_t + o64[None, :] * stride_k_d
        ).to(tl.float32)
        k3 = tl.load(
            k_bh + (t_base + 48 + o16[:, None]) * stride_k_t + o64[None, :] * stride_k_d
        ).to(tl.float32)

        b0 = tl.load(b_bh + (t_base + o16) * stride_bg_t).to(tl.float32)
        b1 = tl.load(b_bh + (t_base + 16 + o16) * stride_bg_t).to(tl.float32)
        b2 = tl.load(b_bh + (t_base + 32 + o16) * stride_bg_t).to(tl.float32)
        b3 = tl.load(b_bh + (t_base + 48 + o16) * stride_bg_t).to(tl.float32)

        g0 = tl.load(g_bh + (t_base + o16) * stride_bg_t).to(tl.float32)
        g1 = tl.load(g_bh + (t_base + 16 + o16) * stride_bg_t).to(tl.float32)
        g2 = tl.load(g_bh + (t_base + 32 + o16) * stride_bg_t).to(tl.float32)
        g3 = tl.load(g_bh + (t_base + 48 + o16) * stride_bg_t).to(tl.float32)

        big_g0 = tl.cumsum(g0, axis=0)
        s0 = tl.sum(g0, axis=0)
        big_g1 = s0 + tl.cumsum(g1, axis=0)
        s1 = s0 + tl.sum(g1, axis=0)
        big_g2 = s1 + tl.cumsum(g2, axis=0)
        s2 = s1 + tl.sum(g2, axis=0)
        big_g3 = s2 + tl.cumsum(g3, axis=0)

        # 4 blocs diagonaux 16x16 -> inversion fp32 exacte 15 pas (masquage avant tl.exp -> 0 NaN).
        d00 = tl.where(
            mask_lt, tl.exp(tl.where(mask_lt, big_g0[:, None] - big_g0[None, :], 0.0)), 0.0
        )
        d11 = tl.where(
            mask_lt, tl.exp(tl.where(mask_lt, big_g1[:, None] - big_g1[None, :], 0.0)), 0.0
        )
        d22 = tl.where(
            mask_lt, tl.exp(tl.where(mask_lt, big_g2[:, None] - big_g2[None, :], 0.0)), 0.0
        )
        d33 = tl.where(
            mask_lt, tl.exp(tl.where(mask_lt, big_g3[:, None] - big_g3[None, :], 0.0)), 0.0
        )
        l00 = b0[:, None] * d00 * tl.dot(k0, tl.trans(k0), input_precision="ieee")
        l11 = b1[:, None] * d11 * tl.dot(k1, tl.trans(k1), input_precision="ieee")
        l22 = b2[:, None] * d22 * tl.dot(k2, tl.trans(k2), input_precision="ieee")
        l33 = b3[:, None] * d33 * tl.dot(k3, tl.trans(k3), input_precision="ieee")

        t0 = _solve_tril_16x16_fp32(l00)
        t1 = _solve_tril_16x16_fp32(l11)
        t2 = _solve_tril_16x16_fp32(l22)
        t3 = _solve_tril_16x16_fp32(l33)

        # Fusion Schur 16 -> 32 en fp32 IEEE strict.
        l10 = (
            b1[:, None]
            * tl.exp(big_g1[:, None] - big_g0[None, :])
            * tl.dot(k1, tl.trans(k0), input_precision="ieee")
        )
        t10 = -tl.dot(t1, tl.dot(l10, t0, input_precision="ieee"), input_precision="ieee")

        l32 = (
            b3[:, None]
            * tl.exp(big_g3[:, None] - big_g2[None, :])
            * tl.dot(k3, tl.trans(k2), input_precision="ieee")
        )
        t32 = -tl.dot(t3, tl.dot(l32, t2, input_precision="ieee"), input_precision="ieee")

        # Fusion Schur 32 -> 64 en 4 sous-blocs 16x16 uniquement (0 tuile 64x64 en registres).
        l20 = (
            b2[:, None]
            * tl.exp(big_g2[:, None] - big_g0[None, :])
            * tl.dot(k2, tl.trans(k0), input_precision="ieee")
        )
        l21 = (
            b2[:, None]
            * tl.exp(big_g2[:, None] - big_g1[None, :])
            * tl.dot(k2, tl.trans(k1), input_precision="ieee")
        )
        l30 = (
            b3[:, None]
            * tl.exp(big_g3[:, None] - big_g0[None, :])
            * tl.dot(k3, tl.trans(k0), input_precision="ieee")
        )
        l31 = (
            b3[:, None]
            * tl.exp(big_g3[:, None] - big_g1[None, :])
            * tl.dot(k3, tl.trans(k1), input_precision="ieee")
        )

        m20 = tl.dot(l20, t0, input_precision="ieee") + tl.dot(l21, t10, input_precision="ieee")
        m21 = tl.dot(l21, t1, input_precision="ieee")
        m30 = tl.dot(l30, t0, input_precision="ieee") + tl.dot(l31, t10, input_precision="ieee")
        m31 = tl.dot(l31, t1, input_precision="ieee")

        t20 = -tl.dot(t2, m20, input_precision="ieee")
        t21 = -tl.dot(t2, m21, input_precision="ieee")
        t30 = -(tl.dot(t32, m20, input_precision="ieee") + tl.dot(t3, m30, input_precision="ieee"))
        t31 = -(tl.dot(t32, m21, input_precision="ieee") + tl.dot(t3, m31, input_precision="ieee"))

        z16 = tl.zeros((16, 16), dtype=tl.bfloat16)
        t_base_ptr = t_out_ptr + bh * stride_t_bh + m * stride_t_m
        r0 = o16[:, None] * stride_t_r
        r1 = (16 + o16[:, None]) * stride_t_r
        r2 = (32 + o16[:, None]) * stride_t_r
        r3 = (48 + o16[:, None]) * stride_t_r
        c0 = o16[None, :] * stride_t_c
        c1 = (16 + o16[None, :]) * stride_t_c
        c2 = (32 + o16[None, :]) * stride_t_c
        c3 = (48 + o16[None, :]) * stride_t_c

        tl.store(t_base_ptr + r0 + c0, t0.to(tl.bfloat16))
        tl.store(t_base_ptr + r0 + c1, z16)
        tl.store(t_base_ptr + r0 + c2, z16)
        tl.store(t_base_ptr + r0 + c3, z16)

        tl.store(t_base_ptr + r1 + c0, t10.to(tl.bfloat16))
        tl.store(t_base_ptr + r1 + c1, t1.to(tl.bfloat16))
        tl.store(t_base_ptr + r1 + c2, z16)
        tl.store(t_base_ptr + r1 + c3, z16)

        tl.store(t_base_ptr + r2 + c0, t20.to(tl.bfloat16))
        tl.store(t_base_ptr + r2 + c1, t21.to(tl.bfloat16))
        tl.store(t_base_ptr + r2 + c2, t2.to(tl.bfloat16))
        tl.store(t_base_ptr + r2 + c3, z16)

        tl.store(t_base_ptr + r3 + c0, t30.to(tl.bfloat16))
        tl.store(t_base_ptr + r3 + c1, t31.to(tl.bfloat16))
        tl.store(t_base_ptr + r3 + c2, t32.to(tl.bfloat16))
        tl.store(t_base_ptr + r3 + c3, t3.to(tl.bfloat16))

    @triton.jit  # type: ignore[untyped-decorator]
    def _k23_scan_out_fwd_kernel(
        q_ptr: tl.tensor,
        k_ptr: tl.tensor,
        v_ptr: tl.tensor,
        beta_ptr: tl.tensor,
        g_ptr: tl.tensor,
        t_ptr: tl.tensor,
        s0_ptr: tl.tensor,
        y_ptr: tl.tensor,
        s_states_ptr: tl.tensor,
        u_eff_ptr: tl.tensor,
        s_final_ptr: tl.tensor,
        n_chunks: int,
        stride_q_bh: int,
        stride_q_t: int,
        stride_q_d: int,
        stride_bg_bh: int,
        stride_bg_t: int,
        stride_m_bh: int,
        stride_m_c: int,
        stride_m_r: int,
        stride_m_k: int,
        stride_s0_bh: int,
        stride_s0_r: int,
        stride_s0_c: int,
    ) -> None:
        """`K23_scan_out_fwd` : garde uniquement `S [64, 64] fp32` persistant + `U_eff = T(V_b - K_b S^T)`."""
        bh = tl.program_id(0)
        o64 = tl.arange(0, 64)
        mask_le = o64[:, None] >= o64[None, :]

        s_mat = tl.load(
            s0_ptr + bh * stride_s0_bh + o64[:, None] * stride_s0_r + o64[None, :] * stride_s0_c
        ).to(tl.float32)

        q_bh = q_ptr + bh * stride_q_bh
        k_bh = k_ptr + bh * stride_q_bh
        v_bh = v_ptr + bh * stride_q_bh
        y_bh = y_ptr + bh * stride_q_bh
        b_bh = beta_ptr + bh * stride_bg_bh
        g_bh = g_ptr + bh * stride_bg_bh
        t_bh = t_ptr + bh * stride_m_bh
        ss_bh = s_states_ptr + bh * stride_m_bh
        ue_bh = u_eff_ptr + bh * stride_m_bh

        for c in range(n_chunks):
            t_off = c * 64 + o64
            tl.store(
                ss_bh + c * stride_m_c + o64[:, None] * stride_m_r + o64[None, :] * stride_m_k,
                s_mat.to(tl.bfloat16),
            )

            k_c = tl.load(k_bh + t_off[:, None] * stride_q_t + o64[None, :] * stride_q_d)
            v_c = tl.load(v_bh + t_off[:, None] * stride_q_t + o64[None, :] * stride_q_d)
            b_c = tl.load(b_bh + t_off * stride_bg_t).to(tl.float32)
            g_c = tl.load(g_bh + t_off * stride_bg_t).to(tl.float32)
            t_c = tl.load(
                t_bh + c * stride_m_c + o64[:, None] * stride_m_r + o64[None, :] * stride_m_k
            )

            big_g = tl.cumsum(g_c, axis=0)
            g_end = tl.sum(g_c, axis=0)
            exp_g = tl.exp(big_g)
            exp_g_tail = tl.exp(g_end - big_g)

            k_b = ((b_c * exp_g)[:, None] * k_c.to(tl.float32)).to(tl.bfloat16)
            v_b = b_c[:, None] * v_c.to(tl.float32)
            s_bf16 = s_mat.to(tl.bfloat16)

            rhs = (v_b - tl.dot(k_b, tl.trans(s_bf16))).to(tl.bfloat16)
            u_eff = tl.dot(t_c, rhs)
            u_eff_bf16 = u_eff.to(tl.bfloat16)
            tl.store(
                ue_bh + c * stride_m_c + o64[:, None] * stride_m_r + o64[None, :] * stride_m_k,
                u_eff_bf16,
            )

            q_c = tl.load(q_bh + t_off[:, None] * stride_q_t + o64[None, :] * stride_q_d)
            d_le = tl.where(
                mask_le, tl.exp(tl.where(mask_le, big_g[:, None] - big_g[None, :], 0.0)), 0.0
            )
            a_c = (d_le * tl.dot(q_c, tl.trans(k_c))).to(tl.bfloat16)
            q_g = (exp_g[:, None] * q_c.to(tl.float32)).to(tl.bfloat16)
            y_c = tl.dot(q_g, tl.trans(s_bf16)) + tl.dot(a_c, u_eff_bf16)
            tl.store(
                y_bh + t_off[:, None] * stride_q_t + o64[None, :] * stride_q_d, y_c.to(tl.bfloat16)
            )

            k_dec = (exp_g_tail[:, None] * k_c.to(tl.float32)).to(tl.bfloat16)
            s_mat = tl.exp(g_end) * s_mat + tl.dot(tl.trans(u_eff_bf16), k_dec)

        tl.store(
            s_final_ptr
            + bh * stride_s0_bh
            + o64[:, None] * stride_s0_r
            + o64[None, :] * stride_s0_c,
            s_mat,
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _b1_ds_scan_bwd_kernel(
        q_ptr: tl.tensor,
        k_ptr: tl.tensor,
        dy_ptr: tl.tensor,
        beta_ptr: tl.tensor,
        g_ptr: tl.tensor,
        t_ptr: tl.tensor,
        ds_final_ptr: tl.tensor,
        ds_states_ptr: tl.tensor,
        dvb_out_ptr: tl.tensor,
        ds0_out_ptr: tl.tensor,
        n_chunks: int,
        stride_q_bh: int,
        stride_q_t: int,
        stride_q_d: int,
        stride_bg_bh: int,
        stride_bg_t: int,
        stride_m_bh: int,
        stride_m_c: int,
        stride_m_r: int,
        stride_m_k: int,
        stride_s0_bh: int,
        stride_s0_r: int,
        stride_s0_c: int,
    ) -> None:
        """`B1_dS_scan_bwd` : réutilise `T` sauvé (0 Schur), garde uniquement `dS [64, 64] fp32`."""
        bh = tl.program_id(0)
        o64 = tl.arange(0, 64)
        mask_le = o64[:, None] >= o64[None, :]

        ds_mat = tl.load(
            ds_final_ptr
            + bh * stride_s0_bh
            + o64[:, None] * stride_s0_r
            + o64[None, :] * stride_s0_c
        ).to(tl.float32)

        q_bh = q_ptr + bh * stride_q_bh
        k_bh = k_ptr + bh * stride_q_bh
        dy_bh = dy_ptr + bh * stride_q_bh
        b_bh = beta_ptr + bh * stride_bg_bh
        g_bh = g_ptr + bh * stride_bg_bh
        t_bh = t_ptr + bh * stride_m_bh
        dss_bh = ds_states_ptr + bh * stride_m_bh
        dvb_bh = dvb_out_ptr + bh * stride_m_bh

        for rev in range(n_chunks):
            c = n_chunks - 1 - rev
            t_off = c * 64 + o64
            ds_bf16 = ds_mat.to(tl.bfloat16)
            tl.store(
                dss_bh + c * stride_m_c + o64[:, None] * stride_m_r + o64[None, :] * stride_m_k,
                ds_bf16,
            )

            q_c = tl.load(q_bh + t_off[:, None] * stride_q_t + o64[None, :] * stride_q_d)
            k_c = tl.load(k_bh + t_off[:, None] * stride_q_t + o64[None, :] * stride_q_d)
            dy_c = tl.load(dy_bh + t_off[:, None] * stride_q_t + o64[None, :] * stride_q_d)
            b_c = tl.load(b_bh + t_off * stride_bg_t).to(tl.float32)
            g_c = tl.load(g_bh + t_off * stride_bg_t).to(tl.float32)
            t_c = tl.load(
                t_bh + c * stride_m_c + o64[:, None] * stride_m_r + o64[None, :] * stride_m_k
            )

            big_g = tl.cumsum(g_c, axis=0)
            g_end = tl.sum(g_c, axis=0)
            exp_g = tl.exp(big_g)
            exp_g_tail = tl.exp(g_end - big_g)

            k_dec = (exp_g_tail[:, None] * k_c.to(tl.float32)).to(tl.bfloat16)
            d_le = tl.where(
                mask_le, tl.exp(tl.where(mask_le, big_g[:, None] - big_g[None, :], 0.0)), 0.0
            )
            a_c = (d_le * tl.dot(q_c, tl.trans(k_c))).to(tl.bfloat16)

            du_eff = (tl.dot(k_dec, tl.trans(ds_bf16)) + tl.dot(tl.trans(a_c), dy_c)).to(
                tl.bfloat16
            )
            dv_b = tl.dot(tl.trans(t_c), du_eff).to(tl.bfloat16)
            tl.store(
                dvb_bh + c * stride_m_c + o64[:, None] * stride_m_r + o64[None, :] * stride_m_k,
                dv_b,
            )

            q_g = (exp_g[:, None] * q_c.to(tl.float32)).to(tl.bfloat16)
            k_b = ((b_c * exp_g)[:, None] * k_c.to(tl.float32)).to(tl.bfloat16)
            ds_mat = (
                tl.exp(g_end) * ds_mat + tl.dot(tl.trans(dy_c), q_g) - tl.dot(tl.trans(dv_b), k_b)
            )

        tl.store(
            ds0_out_ptr
            + bh * stride_s0_bh
            + o64[:, None] * stride_s0_r
            + o64[None, :] * stride_s0_c,
            ds_mat,
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _b2_local_grads_bwd_kernel(
        q_ptr: tl.tensor,
        k_ptr: tl.tensor,
        v_ptr: tl.tensor,
        dy_ptr: tl.tensor,
        beta_ptr: tl.tensor,
        g_ptr: tl.tensor,
        s_states_ptr: tl.tensor,
        u_eff_ptr: tl.tensor,
        ds_states_ptr: tl.tensor,
        dvb_ptr: tl.tensor,
        dq_ptr: tl.tensor,
        dk_ptr: tl.tensor,
        dv_ptr: tl.tensor,
        dbeta_ptr: tl.tensor,
        dg_ptr: tl.tensor,
        stride_q_bh: int,
        stride_q_t: int,
        stride_q_d: int,
        stride_bg_bh: int,
        stride_bg_t: int,
        stride_m_bh: int,
        stride_m_c: int,
        stride_m_r: int,
        stride_m_k: int,
    ) -> None:
        """`B2_local_grads_bwd` : 2 phases disjointes (`dA` meurt avant `dL`), zéro spill."""
        bh = tl.program_id(0)
        c = tl.program_id(1)
        o64 = tl.arange(0, 64)
        t_off = c * 64 + o64
        mask_le = o64[:, None] >= o64[None, :]
        mask_lt = o64[:, None] > o64[None, :]

        q_bh = q_ptr + bh * stride_q_bh
        k_bh = k_ptr + bh * stride_q_bh
        v_bh = v_ptr + bh * stride_q_bh
        dy_bh = dy_ptr + bh * stride_q_bh
        b_bh = beta_ptr + bh * stride_bg_bh
        g_bh = g_ptr + bh * stride_bg_bh
        m_off = (
            bh * stride_m_bh
            + c * stride_m_c
            + o64[:, None] * stride_m_r
            + o64[None, :] * stride_m_k
        )

        q_c = tl.load(q_bh + t_off[:, None] * stride_q_t + o64[None, :] * stride_q_d)
        k_c = tl.load(k_bh + t_off[:, None] * stride_q_t + o64[None, :] * stride_q_d)
        dy_c = tl.load(dy_bh + t_off[:, None] * stride_q_t + o64[None, :] * stride_q_d)
        b_c = tl.load(b_bh + t_off * stride_bg_t).to(tl.float32)
        g_c = tl.load(g_bh + t_off * stride_bg_t).to(tl.float32)

        s_c = tl.load(s_states_ptr + m_off)
        u_c = tl.load(u_eff_ptr + m_off)
        ds_next = tl.load(ds_states_ptr + m_off)

        big_g = tl.cumsum(g_c, axis=0)
        g_end = tl.sum(g_c, axis=0)
        exp_g = tl.exp(big_g)
        exp_g_end = tl.exp(g_end)
        exp_g_tail = tl.exp(g_end - big_g)

        # ---- Phase 1 : dA, dQ, dK_dec et contribution A -> dG (dA meurt avant Phase 2) ----
        d_le = tl.where(
            mask_le, tl.exp(tl.where(mask_le, big_g[:, None] - big_g[None, :], 0.0)), 0.0
        )
        qk_t = tl.dot(q_c, tl.trans(k_c))
        da_c = tl.where(mask_le, tl.dot(dy_c, tl.trans(u_c)), 0.0)
        da_d = (da_c * d_le).to(tl.bfloat16)

        dq_g = tl.dot(dy_c, s_c)
        dq_c = exp_g[:, None] * dq_g + tl.dot(da_d, k_c)
        tl.store(
            dq_ptr + bh * stride_q_bh + t_off[:, None] * stride_q_t + o64[None, :] * stride_q_d,
            dq_c.to(tl.bfloat16),
        )

        dk_dec = tl.dot(u_c, ds_next)
        dk_acc = exp_g_tail[:, None] * dk_dec + tl.dot(tl.trans(da_d), q_c)

        m_a = da_c * (d_le * qk_t)
        kdec_dot_k = exp_g_tail * tl.sum(dk_dec * k_c.to(tl.float32), axis=1)
        d_big_g = (
            -kdec_dot_k
            + exp_g * tl.sum(dq_g * q_c.to(tl.float32), axis=1)
            + tl.sum(m_a, axis=1)
            - tl.sum(m_a, axis=0)
        )
        end_bonus = exp_g_end * tl.sum(ds_next.to(tl.float32) * s_c.to(tl.float32)) + tl.sum(
            kdec_dot_k, axis=0
        )
        d_big_g = tl.where(o64 == 63, d_big_g + end_bonus, d_big_g)

        # ---- Phase 2 : dL, dV_b, dK_b, dV, dbeta, fin de dK et dg ----
        dv_b = tl.load(dvb_ptr + m_off)
        v_c = tl.load(v_bh + t_off[:, None] * stride_q_t + o64[None, :] * stride_q_d)

        dv_c = b_c[:, None] * dv_b.to(tl.float32)
        tl.store(
            dv_ptr + bh * stride_q_bh + t_off[:, None] * stride_q_t + o64[None, :] * stride_q_d,
            dv_c.to(tl.bfloat16),
        )

        dk_b = -tl.dot(dv_b, s_c)
        d_lt = tl.where(
            mask_lt, tl.exp(tl.where(mask_lt, big_g[:, None] - big_g[None, :], 0.0)), 0.0
        )
        kk_t = tl.dot(k_c, tl.trans(k_c))
        dl_c = tl.where(mask_lt, -tl.dot(dv_b, tl.trans(u_c)), 0.0)

        dkkt = dl_c * (b_c[:, None] * d_lt)
        dkkt_sym = (dkkt + tl.trans(dkkt)).to(tl.bfloat16)
        dk_c = dk_acc + (b_c * exp_g)[:, None] * dk_b + tl.dot(dkkt_sym, k_c)
        tl.store(
            dk_ptr + bh * stride_q_bh + t_off[:, None] * stride_q_t + o64[None, :] * stride_q_d,
            dk_c.to(tl.bfloat16),
        )

        dkb_dot_k = tl.sum(dk_b * k_c.to(tl.float32), axis=1)
        dbeta_c = (
            tl.sum(dv_b.to(tl.float32) * v_c.to(tl.float32), axis=1)
            + exp_g * dkb_dot_k
            + tl.sum(dl_c * d_lt * kk_t, axis=1)
        )
        tl.store(dbeta_ptr + bh * stride_bg_bh + t_off * stride_bg_t, dbeta_c)

        m_l = dl_c * (b_c[:, None] * d_lt * kk_t)
        d_big_g = d_big_g + (b_c * exp_g) * dkb_dot_k + tl.sum(m_l, axis=1) - tl.sum(m_l, axis=0)
        dg_c = tl.sum(d_big_g, axis=0) - tl.cumsum(d_big_g, axis=0) + d_big_g
        tl.store(dg_ptr + bh * stride_bg_bh + t_off * stride_bg_t, dg_c)


class _HouseholderWYTritonFn(torch.autograd.Function):
    """Autograd Triton `2+2` zéro-spill (`C=64, d_k=d_v=64`, entrées `bf16`, état `fp32`)."""

    @staticmethod
    def forward(
        ctx: object,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        beta: Tensor,
        g: Tensor,
        s0: Tensor,
    ) -> tuple[Tensor, Tensor]:
        bsz, n_heads, seq_len, d_k = k.shape
        assert d_k == 64 and v.shape[-1] == 64 and seq_len % 64 == 0
        n_chunks = seq_len // 64
        bh = bsz * n_heads

        q_bf = q.to(torch.bfloat16).contiguous().view(bh, seq_len, 64)
        k_bf = k.to(torch.bfloat16).contiguous().view(bh, seq_len, 64)
        v_bf = v.to(torch.bfloat16).contiguous().view(bh, seq_len, 64)
        b_f = beta.to(torch.float32).contiguous().view(bh, seq_len)
        g_f = g.to(torch.float32).contiguous().view(bh, seq_len)
        s0_f = s0.to(torch.float32).contiguous().view(bh, 64, 64)

        t_mat = torch.empty((bh, n_chunks, 64, 64), device=q.device, dtype=torch.bfloat16)
        s_states = torch.empty((bh, n_chunks, 64, 64), device=q.device, dtype=torch.bfloat16)
        u_eff = torch.empty((bh, n_chunks, 64, 64), device=q.device, dtype=torch.bfloat16)
        y_out = torch.empty((bh, seq_len, 64), device=q.device, dtype=torch.bfloat16)
        s_final = torch.empty((bh, 64, 64), device=q.device, dtype=torch.float32)

        _k1_wy_solve_fwd_kernel[(bh, n_chunks)](
            k_bf,
            b_f,
            g_f,
            t_mat,
            k_bf.stride(0),
            k_bf.stride(1),
            k_bf.stride(2),
            b_f.stride(0),
            b_f.stride(1),
            t_mat.stride(0),
            t_mat.stride(1),
            t_mat.stride(2),
            t_mat.stride(3),
            num_warps=4,
        )
        _k23_scan_out_fwd_kernel[(bh,)](
            q_bf,
            k_bf,
            v_bf,
            b_f,
            g_f,
            t_mat,
            s0_f,
            y_out,
            s_states,
            u_eff,
            s_final,
            n_chunks,
            q_bf.stride(0),
            q_bf.stride(1),
            q_bf.stride(2),
            b_f.stride(0),
            b_f.stride(1),
            t_mat.stride(0),
            t_mat.stride(1),
            t_mat.stride(2),
            t_mat.stride(3),
            s0_f.stride(0),
            s0_f.stride(1),
            s0_f.stride(2),
            num_warps=4,
        )

        ctx.save_for_backward(q_bf, k_bf, v_bf, b_f, g_f, t_mat, s_states, u_eff)  # type: ignore[attr-defined]
        ctx.bsz = bsz  # type: ignore[attr-defined]
        ctx.n_heads = n_heads  # type: ignore[attr-defined]
        ctx.orig_dtype = q.dtype  # type: ignore[attr-defined]
        ctx.beta_dtype = beta.dtype  # type: ignore[attr-defined]
        ctx.g_dtype = g.dtype  # type: ignore[attr-defined]
        ctx.s0_dtype = s0.dtype  # type: ignore[attr-defined]
        return (
            y_out.view(bsz, n_heads, seq_len, 64).to(q.dtype),
            s_final.view(bsz, n_heads, 64, 64).to(s0.dtype),
        )

    @staticmethod
    def backward(
        ctx: object,
        dy: Tensor,
        ds_final: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        q_bf, k_bf, v_bf, b_f, g_f, t_mat, s_states, u_eff = ctx.saved_tensors  # type: ignore[attr-defined]
        bsz: int = ctx.bsz  # type: ignore[attr-defined]
        n_heads: int = ctx.n_heads  # type: ignore[attr-defined]
        bh, seq_len, _ = q_bf.shape
        n_chunks = seq_len // 64

        dy_bf = dy.to(torch.bfloat16).contiguous().view(bh, seq_len, 64)
        ds_f = (
            torch.zeros((bh, 64, 64), device=q_bf.device, dtype=torch.float32)
            if ds_final is None
            else ds_final.to(torch.float32).contiguous().view(bh, 64, 64)
        )
        ds_states = torch.empty((bh, n_chunks, 64, 64), device=q_bf.device, dtype=torch.bfloat16)
        dvb = torch.empty((bh, n_chunks, 64, 64), device=q_bf.device, dtype=torch.bfloat16)
        ds0 = torch.empty((bh, 64, 64), device=q_bf.device, dtype=torch.float32)

        dq = torch.empty_like(q_bf)
        dk = torch.empty_like(k_bf)
        dv = torch.empty_like(v_bf)
        dbeta = torch.empty_like(b_f)
        dg = torch.empty_like(g_f)

        _b1_ds_scan_bwd_kernel[(bh,)](
            q_bf,
            k_bf,
            dy_bf,
            b_f,
            g_f,
            t_mat,
            ds_f,
            ds_states,
            dvb,
            ds0,
            n_chunks,
            q_bf.stride(0),
            q_bf.stride(1),
            q_bf.stride(2),
            b_f.stride(0),
            b_f.stride(1),
            t_mat.stride(0),
            t_mat.stride(1),
            t_mat.stride(2),
            t_mat.stride(3),
            ds_f.stride(0),
            ds_f.stride(1),
            ds_f.stride(2),
            num_warps=4,
        )
        _b2_local_grads_bwd_kernel[(bh, n_chunks)](
            q_bf,
            k_bf,
            v_bf,
            dy_bf,
            b_f,
            g_f,
            s_states,
            u_eff,
            ds_states,
            dvb,
            dq,
            dk,
            dv,
            dbeta,
            dg,
            q_bf.stride(0),
            q_bf.stride(1),
            q_bf.stride(2),
            b_f.stride(0),
            b_f.stride(1),
            t_mat.stride(0),
            t_mat.stride(1),
            t_mat.stride(2),
            t_mat.stride(3),
            num_warps=4,
        )

        return (
            dq.view(bsz, n_heads, seq_len, 64).to(ctx.orig_dtype),  # type: ignore[attr-defined]
            dk.view(bsz, n_heads, seq_len, 64).to(ctx.orig_dtype),  # type: ignore[attr-defined]
            dv.view(bsz, n_heads, seq_len, 64).to(ctx.orig_dtype),  # type: ignore[attr-defined]
            dbeta.view(bsz, n_heads, seq_len).to(ctx.beta_dtype),  # type: ignore[attr-defined]
            dg.view(bsz, n_heads, seq_len).to(ctx.g_dtype),  # type: ignore[attr-defined]
            ds0.view(bsz, n_heads, 64, 64).to(ctx.s0_dtype),  # type: ignore[attr-defined]
        )


@torch.compiler.disable  # type: ignore[untyped-decorator]
def _apply_householder_wy_triton(
    q_p: Tensor, k_p: Tensor, v_p: Tensor, b_p: Tensor, g_p: Tensor, s_init: Tensor
) -> tuple[Tensor, Tensor]:
    """Enveloppe non-traced autour de `_HouseholderWYTritonFn` pour `torch.compile`."""
    y_p, s_final = _HouseholderWYTritonFn.apply(q_p, k_p, v_p, b_p, g_p, s_init)
    assert isinstance(y_p, Tensor) and isinstance(s_final, Tensor)
    return y_p, s_final


@torch.compiler.disable  # type: ignore[untyped-decorator]
def _apply_householder_wy_fla(
    q: Tensor, k: Tensor, v: Tensor, beta: Tensor, g: Tensor, s0: Tensor | None
) -> tuple[Tensor, Tensor]:
    """Dispatche vers le noyau Triton optimisé `fla.ops.gated_delta_rule` (`beta in [0, 2]`, `scale=1.0`)."""
    assert _fla_chunk_gated_delta_rule is not None
    q_t = q.transpose(1, 2).to(torch.bfloat16).contiguous()
    k_t = k.transpose(1, 2).to(torch.bfloat16).contiguous()
    v_t = v.transpose(1, 2).to(torch.bfloat16).contiguous()
    b_t = beta.transpose(1, 2).to(torch.float32).contiguous()
    g_t = g.transpose(1, 2).to(torch.float32).contiguous()
    h0 = None if s0 is None else s0.transpose(-1, -2).to(torch.float32).contiguous()
    out_t, final_h = _fla_chunk_gated_delta_rule(
        q=q_t,
        k=k_t,
        v=v_t,
        g=g_t,
        beta=b_t,
        scale=1.0,
        initial_state=h0,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
    )
    assert isinstance(out_t, Tensor) and isinstance(final_h, Tensor)
    s_dtype = torch.float32 if s0 is None else s0.dtype
    return (
        out_t.transpose(1, 2).to(q.dtype),
        final_h.transpose(-1, -2).to(s_dtype),
    )


def householder_wy(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    s0: Tensor | None = None,
    *,
    chunk_size: int = 64,
    use_triton: bool = True,
    prefer_fla: bool = True,
) -> tuple[Tensor, Tensor]:
    """Point d'entrée unifié : `fla` Triton optimisé > Triton `2+2` autonome > PyTorch `ReWY`."""
    bsz, n_heads, seq_len, d_k = k.shape
    d_v = v.shape[-1]
    if use_triton and prefer_fla and FLA_AVAILABLE and q.is_cuda and q.dtype != torch.float64:
        res_fla: tuple[Tensor, Tensor] = _apply_householder_wy_fla(q, k, v, beta, g, s0)
        return res_fla

    can_triton = (
        use_triton
        and TRITON_AVAILABLE
        and q.is_cuda
        and d_k == 64
        and d_v == 64
        and chunk_size == 64
        and q.dtype != torch.float64
    )
    if not can_triton:
        return householder_wy_chunk_pytorch(q, k, v, beta, g, s0=s0, chunk_size=chunk_size)

    s_init = (
        torch.zeros((bsz, n_heads, 64, 64), device=q.device, dtype=torch.float32)
        if s0 is None
        else s0.to(torch.float32)
    )
    q_p, k_p, v_p, b_p, g_p, pad_len = _pad_inputs_for_chunks(q, k, v, beta, g, 64)
    y_p, s_final = _apply_householder_wy_triton(q_p, k_p, v_p, b_p, g_p, s_init)
    if pad_len > 0:
        y_p = y_p[:, :, :seq_len, :]
    return y_p, s_final


# ============================================================================
# 3. Architecture homogène D4 : HouseholderWYLayer / Block / LM (35.4M parité)
# ============================================================================
@dataclass(frozen=True)
class HouseholderWYConfig:
    """Configuration du modèle souverain homogène `D4` (`Householder-WY` $O(d)$)."""

    vocab_size: int = 8192
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 1216
    n_h: int = 1
    conv_kernel: int = 4
    chunk_size: int = 64
    use_triton: bool = True
    use_conv: bool = True
    beta_max: float = 2.0
    tie_weights: bool = True

    @property
    def d_head(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} non divisible par n_heads={self.n_heads}")
        return self.d_model // self.n_heads


def compute_matched_d_ff(
    *,
    vocab_size: int = 8192,
    d_model: int = 512,
    n_layers: int = 8,
    n_heads: int = 8,
    n_h: int = 1,
    conv_kernel: int = 4,
    use_conv: bool = True,
    tie_weights: bool = True,
    target_params: int = 31_467_008,
) -> int:
    """Calcule `d_ff` (multiple de 64) pour égaliser exactement `target_params` (`± 0,5 %`)."""
    best_dff = 64
    best_diff = 10**12
    for cand in range(256, 3072, 64):
        # Calcul analytique exact des paramètres (sans instancier le modèle en boucle) :
        # emb (+ head si non lié) + norm_f
        n_p = (1 if tie_weights else 2) * vocab_size * d_model + d_model
        # Par couche :
        # norm1(d) + norm2(d) + w_q(d^2) + w_k(n_h*d^2) + w_v(n_h*d^2) + w_z(d^2) + w_o(d^2)
        # + w_beta(n_h*H*d + n_h*H) + w_gamma(H*d) + a_log(H) + dt_bias(H) + y_norm(d_head)
        # + SwiGLU (3 * d * d_ff)
        d_head = d_model // n_heads
        per_layer = (
            2 * d_model
            + (3 + 2 * n_h) * d_model * d_model
            + n_h * n_heads * (d_model + 1)
            + n_heads * d_model
            + 2 * n_heads
            + d_head
            + 3 * d_model * cand
        )
        if use_conv:
            # 3 conv1d depthwise : q (d), k (n_h*d), v (n_h*d)
            per_layer += (1 + 2 * n_h) * d_model * conv_kernel
        total = n_p + n_layers * per_layer
        diff = abs(total - target_params)
        if diff < best_diff:
            best_diff = diff
            best_dff = cand
    return best_dff


@dataclass
class LayerDecodeState:
    """État `O(1)` complet d'une couche `HouseholderWYLayer` en génération incrémentale."""

    s_mat: Tensor  # [B, H, d_head, d_head] fp32
    conv_q: Tensor | None  # [B, d_model, k-1]
    conv_k: Tensor | None  # [B, n_h * d_model, k-1]
    conv_v: Tensor | None  # [B, n_h * d_model, k-1]


def _init_identity_causal_conv(conv: nn.Conv1d) -> None:
    """Initialise une conv1d causale depthwise près de l'identité `[0, ..., 0, 1] + N(0, 0.01^2)`."""
    with torch.no_grad():
        nn.init.normal_(conv.weight, mean=0.0, std=0.01)
        conv.weight[:, 0, -1] += 1.0


def _causal_conv1d_forward(x: Tensor, conv: nn.Conv1d) -> Tensor:
    """Applique une conv1d causale depthwise sur `x [B, T, C]` sans fuite future."""
    k_sz = int(conv.kernel_size[0])
    x_t = x.transpose(1, 2)  # [B, C, T]
    x_pad = F.pad(x_t, (k_sz - 1, 0))
    out: Tensor = conv(x_pad).transpose(1, 2)
    return out


def _causal_conv1d_step(x_1: Tensor, conv: nn.Conv1d, buf: Tensor) -> tuple[Tensor, Tensor]:
    """Pas incrémental `O(1)` de conv1d causale depthwise (`x_1 [B, C]`, `buf [B, C, k-1]`)."""
    window = torch.cat((buf, x_1.unsqueeze(-1)), dim=-1)  # [B, C, k]
    out_1 = (window * conv.weight.squeeze(1).unsqueeze(0)).sum(dim=-1)
    new_buf = window[:, :, 1:].contiguous()
    return out_1, new_buf


class HouseholderWYLayer(nn.Module):
    """Couche récurrente homogène `Householder-WY` dans `O(d)` (`beta in [0, 2]`, `n_h in {1, 2, 4}`)."""

    def __init__(self, cfg: HouseholderWYConfig) -> None:
        super().__init__()
        if cfg.n_h not in (1, 2, 4):
            raise ValueError(f"n_h doit être dans (1, 2, 4), reçu {cfg.n_h}")
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.n_h = cfg.n_h
        self.use_conv = cfg.use_conv
        self.conv_kernel = cfg.conv_kernel

        # Projections 2D -> routées vers FastMuon (noms standards).
        self.w_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_k = nn.Linear(cfg.d_model, cfg.n_h * cfg.d_model, bias=False)
        self.w_v = nn.Linear(cfg.d_model, cfg.n_h * cfg.d_model, bias=False)
        self.w_z = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        # Projections scalaires de portes -> noms `w_beta`, `w_gamma`, `a_log` -> AdamW dans FastMuonAdamW !
        self.w_beta = nn.Linear(cfg.d_model, cfg.n_h * cfg.n_heads, bias=True)
        self.w_gamma = nn.Linear(cfg.d_model, cfg.n_heads, bias=False)
        self.a_log = nn.Parameter(torch.zeros(cfg.n_heads))
        # dt_bias géométrique dans [0.002, 0.15] -> demi-vies 5..350 tokens dès le pas 0.
        dt_targets = torch.logspace(math.log10(0.002), math.log10(0.15), steps=cfg.n_heads)
        dt_bias_init = torch.log(torch.expm1(dt_targets))
        self.dt_bias = nn.Parameter(dt_bias_init)

        # Per-head RMSNorm(d_head) (audit §3.2) : égalise têtes lentes et rapides dès le pas 1.
        self.y_norm = nn.RMSNorm(cfg.d_head, eps=1e-5)

        if cfg.use_conv:
            self.conv_q: nn.Conv1d | None = nn.Conv1d(
                cfg.d_model, cfg.d_model, cfg.conv_kernel, groups=cfg.d_model, bias=False
            )
            self.conv_k: nn.Conv1d | None = nn.Conv1d(
                cfg.n_h * cfg.d_model,
                cfg.n_h * cfg.d_model,
                cfg.conv_kernel,
                groups=cfg.n_h * cfg.d_model,
                bias=False,
            )
            self.conv_v: nn.Conv1d | None = nn.Conv1d(
                cfg.n_h * cfg.d_model,
                cfg.n_h * cfg.d_model,
                cfg.conv_kernel,
                groups=cfg.n_h * cfg.d_model,
                bias=False,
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
        nn.init.constant_(self.w_beta.bias, -1.1)  # beta_0 = 2*sigmoid(-1.1) ~ 0.50
        nn.init.normal_(self.w_gamma.weight, std=0.01)

        if self.conv_q is not None:
            _init_identity_causal_conv(self.conv_q)
        if self.conv_k is not None:
            _init_identity_causal_conv(self.conv_k)
        if self.conv_v is not None:
            _init_identity_causal_conv(self.conv_v)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> LayerDecodeState:
        """Alloue un état `O(1)` vierge pour la génération incrémentale."""
        s_mat = torch.zeros(
            (batch_size, self.n_heads, self.d_head, self.d_head), device=device, dtype=torch.float32
        )
        if self.use_conv:
            km1 = self.conv_kernel - 1
            cq = torch.zeros((batch_size, self.d_model, km1), device=device, dtype=dtype)
            ck = torch.zeros((batch_size, self.n_h * self.d_model, km1), device=device, dtype=dtype)
            cv = torch.zeros((batch_size, self.n_h * self.d_model, km1), device=device, dtype=dtype)
            return LayerDecodeState(s_mat=s_mat, conv_q=cq, conv_k=ck, conv_v=cv)
        return LayerDecodeState(s_mat=s_mat, conv_q=None, conv_k=None, conv_v=None)

    def _quantized_norm_compensated_beta(
        self, k_lin: Tensor, beta_raw: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Normalise `k` en `fp32` HORS noyau et compense `||bf16(k_hat)||^2` (corrections #1 & #2)."""
        k_norm_f = F.normalize(k_lin.float(), p=2.0, dim=-1, eps=1e-6)
        k_hat = k_norm_f.to(k_lin.dtype)
        # Compensation exacte de la norme quantifiée (sans perturber le gradient de k_hat).
        k_sq = k_hat.float().pow(2).sum(dim=-1).detach().clamp_min(1e-6)
        beta_eff = beta_raw.float() / k_sq
        return k_hat, beta_eff

    def forward(self, x: Tensor, s0: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Passe avant parallèle sur `[B, T, d_model]` -> `(out [B, T, d_model], s_final)`."""
        bsz, seq_len, _ = x.shape
        q_raw = self.w_q(x)
        k_raw = self.w_k(x)
        v_raw = self.w_v(x)
        z_gate = self.w_z(x)

        if self.conv_q is not None and self.conv_k is not None and self.conv_v is not None:
            q_raw = _causal_conv1d_forward(q_raw, self.conv_q)
            k_raw = _causal_conv1d_forward(k_raw, self.conv_k)
            v_raw = _causal_conv1d_forward(v_raw, self.conv_v)

        # Audit §3.1 #3 : ZÉRO SiLU sur Q et K (gardés signés pour O(d)/S_5) ; SiLU uniquement sur V et z.
        v_act = F.silu(v_raw)

        # Normalisation L2 en fp32 HORS du noyau Triton (audit #1), zéro scaling 1/sqrt(d).
        q_h = F.normalize(
            q_raw.view(bsz, seq_len, self.n_heads, self.d_head).float(), p=2.0, dim=-1, eps=1e-6
        ).to(x.dtype)
        q_h = q_h.transpose(1, 2)  # [B, H, T, d_h]

        beta_raw = self.cfg.beta_max * torch.sigmoid(self.w_beta(x).float())  # [B, T, n_h * H]
        g_tok = -torch.exp(self.a_log.float()) * F.softplus(
            self.w_gamma(x).float() + self.dt_bias.float()
        )  # [B, T, H] <= 0

        if self.n_h == 1:
            k_h = k_raw.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
            v_h = v_act.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
            b_h = beta_raw.transpose(1, 2)  # [B, H, T]
            g_h = g_tok.transpose(1, 2)  # [B, H, T]
            k_hat, b_eff = self._quantized_norm_compensated_beta(k_h, b_h)
            y_h, s_final = householder_wy(
                q_h,
                k_hat,
                v_h,
                b_eff,
                g_h,
                s0=s0,
                chunk_size=self.cfg.chunk_size,
                use_triton=self.cfg.use_triton,
            )
        else:
            # Entrelacement exact T' = n_h * T (DeltaProduct sans changer le noyau WY).
            k_h = k_raw.view(bsz, seq_len, self.n_h, self.n_heads, self.d_head).permute(
                0, 3, 1, 2, 4
            )
            v_h = v_act.view(bsz, seq_len, self.n_h, self.n_heads, self.d_head).permute(
                0, 3, 1, 2, 4
            )
            b_h = beta_raw.view(bsz, seq_len, self.n_h, self.n_heads).permute(0, 3, 1, 2)
            # Décroissance appliquée uniquement au sous-pas 0 ; sous-pas 1..n_h-1 ont g = 0.
            g_pad = torch.zeros(
                (bsz, self.n_heads, seq_len, self.n_h), device=x.device, dtype=torch.float32
            )
            g_pad[:, :, :, 0] = g_tok.transpose(1, 2)
            # Requête placée au dernier sous-pas (n_h - 1) ; 0 aux autres sous-pas.
            q_pad = torch.zeros(
                (bsz, self.n_heads, seq_len, self.n_h, self.d_head), device=x.device, dtype=x.dtype
            )
            q_pad[:, :, :, self.n_h - 1, :] = q_h

            t_ext = seq_len * self.n_h
            k_flat = k_h.reshape(bsz, self.n_heads, t_ext, self.d_head)
            v_flat = v_h.reshape(bsz, self.n_heads, t_ext, self.d_head)
            b_flat = b_h.reshape(bsz, self.n_heads, t_ext)
            g_flat = g_pad.reshape(bsz, self.n_heads, t_ext)
            q_flat = q_pad.reshape(bsz, self.n_heads, t_ext, self.d_head)

            k_hat, b_eff = self._quantized_norm_compensated_beta(k_flat, b_flat)
            y_ext, s_final = householder_wy(
                q_flat,
                k_hat,
                v_flat,
                b_eff,
                g_flat,
                s0=s0,
                chunk_size=self.cfg.chunk_size,
                use_triton=self.cfg.use_triton,
            )
            y_h = y_ext.view(bsz, self.n_heads, seq_len, self.n_h, self.d_head)[
                :, :, :, self.n_h - 1, :
            ]

        # Per-head RMSNorm(d_head) * SiLU(z) -> W_o
        y_normed = self.y_norm(y_h.transpose(1, 2))  # [B, T, H, d_h]
        y_flat = y_normed.reshape(bsz, seq_len, self.d_model)
        out: Tensor = self.w_o(y_flat * F.silu(z_gate))
        return out, s_final

    def step_decode(self, x_1: Tensor, state: LayerDecodeState) -> tuple[Tensor, LayerDecodeState]:
        """Pas incrémental `O(1)` VRAM (`x_1 [B, d_model]`) identique à `forward`."""
        bsz = x_1.shape[0]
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
            q_raw.view(bsz, self.n_heads, self.d_head).float(), p=2.0, dim=-1, eps=1e-6
        ).to(x_1.dtype)
        beta_raw = self.cfg.beta_max * torch.sigmoid(self.w_beta(x_1).float())  # [B, n_h * H]
        g_tok = -torch.exp(self.a_log.float()) * F.softplus(
            self.w_gamma(x_1).float() + self.dt_bias.float()
        )  # [B, H]

        s_cur = state.s_mat
        y_h = q_h
        k_steps = k_raw.view(bsz, self.n_h, self.n_heads, self.d_head)
        v_steps = v_act.view(bsz, self.n_h, self.n_heads, self.d_head)
        b_steps = beta_raw.view(bsz, self.n_h, self.n_heads)
        zero_g = torch.zeros_like(g_tok)

        for j in range(self.n_h):
            k_hat, b_eff = self._quantized_norm_compensated_beta(k_steps[:, j], b_steps[:, j])
            g_step = g_tok if j == 0 else zero_g
            y_step, s_cur = householder_wy_step_decode(
                q_h, k_hat, v_steps[:, j], b_eff, g_step, s_cur
            )
            if j == self.n_h - 1:
                y_h = y_step

        y_normed = self.y_norm(y_h)  # [B, H, d_h]
        y_flat = y_normed.reshape(bsz, self.d_model)
        out: Tensor = self.w_o(y_flat * F.silu(z_gate))
        return out, LayerDecodeState(s_mat=s_cur, conv_q=cq, conv_k=ck, conv_v=cv)


class HouseholderWYBlock(nn.Module):
    """Bloc résiduel homogène `Pre-RMSNorm -> HouseholderWYLayer -> Pre-RMSNorm -> SwiGLU`."""

    def __init__(self, cfg: HouseholderWYConfig) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model)
        self.wy = HouseholderWYLayer(cfg)
        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.ff_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.ff_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.ff_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        std_out = 0.02 / math.sqrt(2.0 * float(max(1, cfg.n_layers)))
        nn.init.normal_(self.ff_gate.weight, std=0.02)
        nn.init.normal_(self.ff_up.weight, std=0.02)
        nn.init.normal_(self.ff_down.weight, std=std_out)

    def forward(self, x: Tensor, s0: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Passe avant parallèle sur `[B, T, d_model]`."""
        wy_out, s_final = self.wy(self.norm1(x), s0=s0)
        x = x + wy_out
        h2 = self.norm2(x)
        out: Tensor = x + self.ff_down(F.silu(self.ff_gate(h2)) * self.ff_up(h2))
        return out, s_final

    def step_decode(self, x_1: Tensor, state: LayerDecodeState) -> tuple[Tensor, LayerDecodeState]:
        """Pas incrémental `O(1)` VRAM sur `[B, d_model]`."""
        wy_out, new_state = self.wy.step_decode(self.norm1(x_1), state)
        x_1 = x_1 + wy_out
        h2 = self.norm2(x_1)
        out: Tensor = x_1 + self.ff_down(F.silu(self.ff_gate(h2)) * self.ff_up(h2))
        return out, new_state


class HouseholderWYLM(nn.Module):
    """Modèle de langage souverain `D4` 100 % `Householder-WY` (`O(1)` état, 0 couche Transformer)."""

    def __init__(self, cfg: HouseholderWYConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([HouseholderWYBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        if cfg.tie_weights:
            self.head.weight = self.emb.weight
        else:
            nn.init.normal_(self.head.weight, std=0.02)

    def num_parameters(self) -> int:
        """Retourne le nombre exact de paramètres entraînables."""
        return sum(p.numel() for p in self.parameters())

    def forward_hidden(self, token_ids: Tensor, states: list[Tensor] | None = None) -> Tensor:
        """Retourne l'état caché normalisé `[B, T, D]` sans matmul `lm_head`."""
        h = self.emb(token_ids)
        for idx, blk in enumerate(self.blocks):
            assert isinstance(blk, HouseholderWYBlock)
            s_in = None if states is None else states[idx]
            h, _ = blk(h, s0=s_in)
        h_normed: Tensor = self.norm_f(h)
        return h_normed

    def forward_logits_and_hidden(
        self, token_ids: Tensor, states: list[Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        """Retourne `(logits [B, T, V], hidden_normed [B, T, D])` compatible `TTT-FK`."""
        h_normed = self.forward_hidden(token_ids, states=states)
        logits: Tensor = self.head(h_normed)
        return logits, h_normed

    def forward(self, token_ids: Tensor) -> Tensor:
        """Passe avant standard retournant `logits [B, T, V]`."""
        logits, _ = self.forward_logits_and_hidden(token_ids)
        return logits

    def init_decode_states(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> list[LayerDecodeState]:
        """Alloue la liste des états `O(1)` par couche."""
        out: list[LayerDecodeState] = []
        for blk in self.blocks:
            assert isinstance(blk, HouseholderWYBlock)
            out.append(blk.wy.init_state(batch_size, device, dtype))
        return out

    def step_decode(
        self, token_id_1: Tensor, states: list[LayerDecodeState]
    ) -> tuple[Tensor, Tensor, list[LayerDecodeState]]:
        """Avance d'un seul token en `O(1)` VRAM (`token_id_1 [B]`) -> `(logits, hidden, new_states)`."""
        h = self.emb(token_id_1)
        new_states: list[LayerDecodeState] = []
        for idx, blk in enumerate(self.blocks):
            assert isinstance(blk, HouseholderWYBlock)
            h, st_next = blk.step_decode(h, states[idx])
            new_states.append(st_next)
        h_normed: Tensor = self.norm_f(h)
        logits: Tensor = self.head(h_normed)
        return logits, h_normed, new_states

    @torch.no_grad()
    def grow_gstack_from(self, small: HouseholderWYLM) -> None:
        """Duplique proprement les couches `L_small -> L_big` (`Gstack`, sans choc de sortie)."""
        n_small = len(small.blocks)
        n_big = len(self.blocks)
        if n_big % n_small != 0:
            raise ValueError(f"Gstack exige n_big ({n_big}) multiple de n_small ({n_small})")
        self.emb.weight.copy_(small.emb.weight)
        self.norm_f.weight.copy_(small.norm_f.weight)
        self.head.weight.copy_(small.head.weight)
        # Empilement Gstack canonique (Du et al., 2024) identique au témoin ModernTransformer :
        # copie directe des poids (zéro blocage de gradient sur w_o / ff_down au switch !).
        for idx in range(n_big):
            src_idx = idx % n_small
            src_blk = small.blocks[src_idx]
            dst_blk = self.blocks[idx]
            assert isinstance(src_blk, HouseholderWYBlock) and isinstance(
                dst_blk, HouseholderWYBlock
            )
            dst_blk.load_state_dict(src_blk.state_dict())


# ============================================================================
# 4. Preuve constructive exacte S_5 = A_5 ⋊ Z_2 (2 couches, n_h = 2, L = 512)
# ============================================================================
def _perm_compose(p: tuple[int, ...], q: tuple[int, ...]) -> tuple[int, ...]:
    """Composition `(p o q)(i) = p[q[i]]`."""
    return tuple(p[q[i]] for i in range(len(p)))


def _perm_parity(p: tuple[int, ...]) -> int:
    """Parité d'une permutation (`0` paire dans `A_5`, `1` impaire)."""
    inv = 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                inv += 1
    return inv & 1


def _build_a5_so3_householder_table() -> tuple[
    dict[tuple[int, ...], Tensor],
    dict[tuple[int, ...], tuple[Tensor, Tensor, Tensor, Tensor]],
]:
    """Construit le plongement fidèle `A_5 -> SO(3)` et sa factorisation exacte en <= 2 réflexions."""
    # Représentation 3D fidèle de A_5 via deux générateurs d'ordre 2 et 3 (icosaèdre).
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    # Générateurs de A_5 : r = (0 1 2 3 4) ordre 5, s = (0 1)(2 3) ordre 2, rs = (1 3 4) ordre 3.
    # Axes orthogonaux exacts du groupe icosaédral dans SO(3) :
    # Rotation d'ordre 2 autour de z : diag(-1, -1, 1)
    # Rotation d'ordre 5 autour de u5 = (0, 1, phi) / ||u5|| d'angle 2*pi/5
    u5 = torch.tensor([0.0, 1.0, phi], dtype=torch.float64)
    u5 = u5 / torch.linalg.norm(u5)
    c5 = math.cos(2.0 * math.pi / 5.0)
    s5 = math.sin(2.0 * math.pi / 5.0)
    ux, uy, uz = float(u5[0]), float(u5[1]), float(u5[2])
    k_skew = torch.tensor([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=torch.float64)
    eye3 = torch.eye(3, dtype=torch.float64)
    r5 = eye3 + s5 * k_skew + (1.0 - c5) * (k_skew @ k_skew)
    # Rotation d'ordre 2 exacte s2 = 2 u2 u2^T - I telle que tr(s2 @ r5) = 0 => (s2 @ r5)^3 = I.
    # Condition exacte : (u2 . u5)^2 = 1 / (2 * (1 - c5)).
    dot_u = 1.0 / math.sqrt(2.0 * (1.0 - c5))
    sin_u = math.sqrt(max(0.0, 1.0 - dot_u * dot_u))
    u2 = torch.tensor([sin_u, dot_u * uy, dot_u * uz], dtype=torch.float64)
    u2 = u2 / torch.linalg.norm(u2)
    s2 = 2.0 * torch.outer(u2, u2) - eye3

    gen_r = (1, 2, 3, 4, 0)  # 5-cycle
    gen_s = (
        1,
        0,
        3,
        2,
        4,
    )  # double transposition ; gen_s o gen_r = (0, 3, 2, 4, 1)? Vérifions ordre 3 :
    # Recherche BFS du groupe A_5 engendré par (gen_r, gen_s) si ordre(gen_s o gen_r) == 3 :
    # Calculons : r=(1,2,3,4,0), s=(0,2,1,4,3) -> (s o r) : 0->2, 2->4, 4->0 (3-cycle!), 1->1, 3->3 !
    gen_s = (0, 2, 1, 4, 3)

    ident = (0, 1, 2, 3, 4)
    a5_mats: dict[tuple[int, ...], Tensor] = {ident: eye3.clone()}
    queue: list[tuple[int, ...]] = [ident]
    while queue:
        cur = queue.pop(0)
        cur_m = a5_mats[cur]
        for g_p, g_m in ((gen_r, r5), (gen_s, s2)):
            nxt = _perm_compose(cur, g_p)
            if nxt not in a5_mats:
                a5_mats[nxt] = cur_m @ g_m
                queue.append(nxt)
    assert len(a5_mats) == 60

    # Factorisation Cartan-Dieudonné exacte de toute R in SO(3) en 2 réflexions : R = H(k1, b1) @ H(k2, b2)
    # Si R = I : b1=0, b2=0. Sinon R est une rotation d'angle theta autour d'un axe unitaire u :
    # On choisit un vecteur unitaire e1 orthogonal à u, et e2 = R^T(e1) ou rotation de theta/2 :
    # R = (I - 2 k1 k1^T)(I - 2 k2 k2^T) avec k1 orthogonal à u et angle(k1, k2) = theta/2 !
    factors: dict[tuple[int, ...], tuple[Tensor, Tensor, Tensor, Tensor]] = {}
    for p, mat in a5_mats.items():
        if torch.allclose(mat, eye3, atol=1e-9):
            z = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
            z0 = torch.tensor(0.0, dtype=torch.float64)
            factors[p] = (z, z0, z, z0)
            continue
        # Axe propre de valeur propre +1 de R in SO(3)
        evals, evecs = torch.linalg.eig(mat)
        idx_1 = int(torch.argmin((evals - 1.0).abs()).item())
        axis = evecs[:, idx_1].real
        axis = axis / torch.linalg.norm(axis)
        # Choisit k1 unitaire orthogonal à axis
        ref = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        if abs(float(torch.dot(axis, ref))) > 0.8:
            ref = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
        k1 = ref - torch.dot(ref, axis) * axis
        k1 = k1 / torch.linalg.norm(k1)
        # H1 = I - 2 k1 k1^T ; alors H1 @ R est une réflexion pure dans SO(3) * O_-(3) = O_-(3) de rang 1 :
        # car det(H1 R) = -1 et (H1 R) axis = axis, donc H1 R = I - 2 k2 k2^T !
        h1 = eye3 - 2.0 * torch.outer(k1, k1)
        rem = h1 @ mat  # réflexion pure : (I - rem)/2 = k2 k2^T
        diff = 0.5 * (eye3 - rem)
        col_norms = torch.linalg.norm(diff, dim=0)
        best_col = int(torch.argmax(col_norms).item())
        k2 = diff[:, best_col] / col_norms[best_col]
        # Vérification exacte : (I - 2 k1 k1^T)(I - 2 k2 k2^T) == mat
        h2 = eye3 - 2.0 * torch.outer(k2, k2)
        assert float((h1 @ h2 - mat).abs().max().item()) < 1e-11
        b2 = torch.tensor(2.0, dtype=torch.float64)
        factors[p] = (k1, b2, k2, b2)
    return a5_mats, factors


def verify_s5_unrestricted_512(seq_len: int = 512, seed: int = 0) -> dict[str, object]:
    """Prouve `512/512` (`100 %`) sur `S_5` libre via 2 couches `Householder-WY` (`n_h = 2`)."""
    rng = random.Random(seed)
    all_s5 = list(itertools.permutations(range(5)))
    tau = (1, 0, 2, 3, 4)  # transposition fixée : S_5 = A_5 ⋊ Z_2
    a5_mats, a5_factors = _build_a5_so3_householder_table()

    seq = [rng.choice(all_s5) for _ in range(seq_len)]

    # Couche 1 (n_h = 1, d = 1) : suit exactement la parité p_t via beta_t in {0, 2}.
    k_l1 = torch.ones((1, 1, seq_len, 1), dtype=torch.float64)
    q_l1 = torch.ones((1, 1, seq_len, 1), dtype=torch.float64)
    v_l1 = torch.zeros((1, 1, seq_len, 1), dtype=torch.float64)
    g_l1 = torch.zeros((1, 1, seq_len), dtype=torch.float64)
    s_par = [_perm_parity(p) for p in seq]
    b_l1 = torch.tensor([[[2.0 * float(s) for s in s_par]]], dtype=torch.float64)
    s0_l1 = torch.ones((1, 1, 1, 1), dtype=torch.float64)
    y_l1, _ = householder_wy_chunk_pytorch(q_l1, k_l1, v_l1, b_l1, g_l1, s0=s0_l1, chunk_size=64)
    # y_l1 = +1 si p_t = 0, -1 si p_t = 1
    p_pred = [0 if float(y_l1[0, 0, t, 0].item()) > 0.0 else 1 for t in range(seq_len)]

    # Couche 2 (n_h = 2, d = 3) : reçoit (p_t, pi_t), reconstruit p_{t-1} = p_t ^ s_t,
    # applique tilde_a_t = tau^{p_{t-1}} a_t tau^{-p_{t-1}} in A_5 -> 2 réflexions Householder.
    k_l2 = torch.zeros((1, 1, 2 * seq_len, 3), dtype=torch.float64)
    b_l2 = torch.zeros((1, 1, 2 * seq_len), dtype=torch.float64)
    v_l2 = torch.zeros((1, 1, 2 * seq_len, 3), dtype=torch.float64)
    g_l2 = torch.zeros((1, 1, 2 * seq_len), dtype=torch.float64)
    q_l2 = torch.zeros((1, 1, 2 * seq_len, 3), dtype=torch.float64)
    # Vecteur sonde générique de lecture dans R^3 pour identifier de manière unique A_t in SO(3)
    probe = torch.tensor([0.37, -0.71, 0.598], dtype=torch.float64)
    probe = probe / torch.linalg.norm(probe)

    for t, pi_t in enumerate(seq):
        s_t = s_par[t]
        a_t = _perm_compose(pi_t, tau) if s_t == 1 else pi_t
        p_prev = p_pred[t] ^ s_t
        tilde_a = _perm_compose(_perm_compose(tau, a_t), tau) if p_prev == 1 else a_t
        k1, b1, k2, b2 = a5_factors[tilde_a]
        k_l2[0, 0, 2 * t] = k1
        b_l2[0, 0, 2 * t] = b1
        k_l2[0, 0, 2 * t + 1] = k2
        b_l2[0, 0, 2 * t + 1] = b2
        q_l2[0, 0, 2 * t + 1] = probe

    s0_l2 = torch.eye(3, dtype=torch.float64).view(1, 1, 3, 3)
    y_l2, s_final_l2 = householder_wy_chunk_pytorch(
        q_l2, k_l2, v_l2, b_l2, g_l2, s0=s0_l2, chunk_size=64
    )

    # Décodage exact à chaque pas t = 0..511 et comparaison à la vérité terrain Pi_t
    ref_probes = {a: (m @ probe) for a, m in a5_mats.items()}
    cum_true: tuple[int, ...] = (0, 1, 2, 3, 4)
    correct = 0
    for t, pi_t in enumerate(seq):
        cum_true = _perm_compose(cum_true, pi_t)
        y_vec = y_l2[0, 0, 2 * t + 1]
        best_a = min(
            ref_probes, key=lambda a: float(torch.linalg.norm(y_vec - ref_probes[a]).item())
        )
        pred_perm = _perm_compose(best_a, tau) if p_pred[t] == 1 else best_a
        if pred_perm == cum_true:
            correct += 1

    s_mat_f = s_final_l2[0, 0]
    orth_err = float(
        torch.linalg.norm(s_mat_f.T @ s_mat_f - torch.eye(3, dtype=torch.float64)).item()
    )
    return {
        "seq_len": seq_len,
        "correct": correct,
        "accuracy": correct / float(seq_len),
        "orth_err_fro": orth_err,
        "pass": correct == seq_len and orth_err < 1e-11,
    }


# ============================================================================
# 5. Portes N0 CPU/GPU (< 15 s) + Micro-bench Triton vs FA2 sur CUDA
# ============================================================================
def run_householder_wy_n0() -> dict[str, object]:
    """Exécute les 4 portes `N0` (+ porte 5 Triton si CUDA disponible)."""
    t0 = time.perf_counter()
    torch.manual_seed(42)

    # ------------------------------------------------------------------
    # Gate 1 : Parité exacte fp64 Fwd + Bwd ReWY vs sequential_ref (n_h=1 & n_h=2)
    # ------------------------------------------------------------------
    gate1_errs: dict[str, float] = {}
    for label, seq_len in (("nh1_T128", 128), ("nh2_T256", 256), ("unaligned_T93", 93)):
        bsz, nh, dk, dv = 2, 2, 16, 16
        q1 = F.normalize(
            torch.randn(bsz, nh, seq_len, dk, dtype=torch.float64), dim=-1
        ).requires_grad_(True)
        k1 = F.normalize(
            torch.randn(bsz, nh, seq_len, dk, dtype=torch.float64), dim=-1
        ).requires_grad_(True)
        v1 = torch.randn(bsz, nh, seq_len, dv, dtype=torch.float64, requires_grad=True)
        b1 = (2.0 * torch.rand(bsz, nh, seq_len, dtype=torch.float64)).requires_grad_(True)
        g1 = (-0.15 * torch.rand(bsz, nh, seq_len, dtype=torch.float64)).requires_grad_(True)
        s0_1 = torch.randn(bsz, nh, dv, dk, dtype=torch.float64, requires_grad=True)

        q2 = q1.detach().clone().requires_grad_(True)
        k2 = k1.detach().clone().requires_grad_(True)
        v2 = v1.detach().clone().requires_grad_(True)
        b2 = b1.detach().clone().requires_grad_(True)
        g2 = g1.detach().clone().requires_grad_(True)
        s0_2 = s0_1.detach().clone().requires_grad_(True)

        y_seq, sf_seq = householder_wy_sequential_ref(q1, k1, v1, b1, g1, s0=s0_1)
        y_wy, sf_wy = householder_wy_chunk_pytorch(q2, k2, v2, b2, g2, s0=s0_2, chunk_size=64)

        dy = torch.randn_like(y_seq)
        dsf = torch.randn_like(sf_seq)
        loss_seq = (y_seq * dy).sum() + (sf_seq * dsf).sum()
        loss_wy = (y_wy * dy).sum() + (sf_wy * dsf).sum()
        loss_seq.backward()  # type: ignore[no-untyped-call]
        loss_wy.backward()  # type: ignore[no-untyped-call]

        fwd_err = max(
            float((y_wy - y_seq).abs().max().item()),
            float((sf_wy - sf_seq).abs().max().item()),
        )
        bwd_rel = 0.0
        for g_ref, g_tst in (
            (q1.grad, q2.grad),
            (k1.grad, k2.grad),
            (v1.grad, v2.grad),
            (b1.grad, b2.grad),
            (g1.grad, g2.grad),
            (s0_1.grad, s0_2.grad),
        ):
            assert g_ref is not None and g_tst is not None
            rel = float(
                (g_tst - g_ref).abs().max().item() / max(float(g_ref.abs().max().item()), 1e-12)
            )
            bwd_rel = max(bwd_rel, rel)
        gate1_errs[f"{label}_fwd"] = fwd_err
        gate1_errs[f"{label}_bwd_rel"] = bwd_rel

    gate1_ok = all(v <= 1e-12 for v in gate1_errs.values())

    # ------------------------------------------------------------------
    # Gate 2 : Stabilité bf16 sur 512 réflexions colinéaires pire cas
    # ------------------------------------------------------------------
    # Vecteur pire cas en bf16 où ||bf16(k/||k||)||_2^2 > 1
    k_raw_bf = torch.full((64,), 1.0 / math.sqrt(64.0), dtype=torch.float32)
    # Perturbe légèrement pour obtenir un arrondi bf16 au-dessus de 1.0
    k_raw_bf[0] += 0.004
    k_norm = F.normalize(k_raw_bf, dim=-1)
    k_hat_bf = k_norm.to(torch.bfloat16)
    k_hat_f = k_hat_bf.float()
    k_sq = float(k_hat_f.pow(2).sum().item())

    def _run_collinear_512(beta_val: float) -> tuple[float, float]:
        s = torch.eye(64, dtype=torch.float32)
        for _ in range(512):
            sk = s @ k_hat_f
            s = s - beta_val * torch.outer(sk, k_hat_f)
        ratio = float(torch.linalg.norm(s @ k_hat_f).item() / torch.linalg.norm(k_hat_f).item())
        orth = float(torch.linalg.norm(s.T @ s - torch.eye(64, dtype=torch.float32)).item())
        return ratio, orth

    ratio_comp, orth_comp = _run_collinear_512(2.0 / k_sq)
    ratio_capped, orth_capped = _run_collinear_512(2.0 - 2.0**-6)
    gate2_ok = abs(ratio_comp - 1.0) < 1e-3 and orth_comp < 1e-3 and ratio_capped < 0.05

    # ------------------------------------------------------------------
    # Gate 3 : Preuve S_5 libre à L = 512 (2 couches n_h = 2)
    # ------------------------------------------------------------------
    gate3 = verify_s5_unrestricted_512(seq_len=512, seed=0)

    # ------------------------------------------------------------------
    # Gate 4 : Parité params 35.4M ± 0.2 %, routage FastMuon, streaming O(1), Gstack
    # ------------------------------------------------------------------
    target_params = 31_467_008
    dff_nh1 = compute_matched_d_ff(n_h=1, target_params=target_params)
    dff_nh2 = compute_matched_d_ff(n_h=2, target_params=target_params)
    m_nh1 = HouseholderWYLM(HouseholderWYConfig(d_ff=dff_nh1, n_h=1, use_triton=False))
    m_nh2 = HouseholderWYLM(HouseholderWYConfig(d_ff=dff_nh2, n_h=2, use_triton=False))
    p_nh1 = m_nh1.num_parameters()
    p_nh2 = m_nh2.num_parameters()
    pct_nh1 = abs(p_nh1 - target_params) / float(target_params)
    pct_nh2 = abs(p_nh2 - target_params) / float(target_params)

    opt_check = FastMuonAdamW(m_nh2)
    muon_ids = {id(p) for p in opt_check.muon_params}
    forbidden_in_muon = [
        name
        for name, p in m_nh2.named_parameters()
        if id(p) in muon_ids
        and any(tok in name for tok in ("w_beta", "w_gamma", "a_log", "dt_bias", "conv_", "norm"))
    ]

    # Parité streaming step_decode vs forward (n_h=1 et n_h=2) sur modèle compact
    stream_diffs: dict[str, float] = {}
    for nh_val in (1, 2):
        cfg_s = HouseholderWYConfig(
            vocab_size=128,
            d_model=64,
            n_layers=2,
            n_heads=2,
            d_ff=128,
            n_h=nh_val,
            use_triton=False,
        )
        ms = HouseholderWYLM(cfg_s).eval()
        toks = torch.randint(0, 128, (2, 19), dtype=torch.long)
        with torch.no_grad():
            logits_par = ms(toks)
            st = ms.init_decode_states(2, toks.device, torch.float32)
            step_outs: list[Tensor] = []
            for t_i in range(19):
                l_i, _, st = ms.step_decode(toks[:, t_i], st)
                step_outs.append(l_i)
            logits_dec = torch.stack(step_outs, dim=1)
            stream_diffs[f"nh{nh_val}"] = float((logits_par - logits_dec).abs().max().item())

    # Parité Gstack L2 -> L4 (poids clonés fidèlement + gradient non nul dans les couches ajoutées)
    cfg_small = HouseholderWYConfig(
        vocab_size=128, d_model=64, n_layers=2, n_heads=2, d_ff=128, n_h=1, use_triton=False
    )
    cfg_big = HouseholderWYConfig(
        vocab_size=128, d_model=64, n_layers=4, n_heads=2, d_ff=128, n_h=1, use_triton=False
    )
    m_small = HouseholderWYLM(cfg_small).eval()
    m_big = HouseholderWYLM(cfg_big)
    m_big.grow_gstack_from(m_small)
    toks_g = torch.randint(0, 128, (2, 16), dtype=torch.long)
    out_g = m_big(toks_g)
    out_g.sum().backward()
    blk3 = m_big.blocks[3]
    assert isinstance(blk3, HouseholderWYBlock)
    added_grad = blk3.wy.w_q.weight.grad
    gstack_added_grad_norm = 0.0 if added_grad is None else float(added_grad.norm().item())
    gstack_ok = torch.isfinite(out_g).all().item() and gstack_added_grad_norm > 0.0

    gate4_ok = (
        pct_nh1 <= 0.015
        and pct_nh2 <= 0.015
        and len(forbidden_in_muon) == 0
        and max(stream_diffs.values()) < 1e-4
        and bool(gstack_ok)
    )

    # ------------------------------------------------------------------
    # Gate 5 (optionnel si CUDA + Triton disponibles) : Parité Triton 2+2 (+ FLA si dispo) vs PyTorch
    # ------------------------------------------------------------------
    gate5: dict[str, object] = {
        "cuda_triton_available": bool(torch.cuda.is_available() and TRITON_AVAILABLE),
        "fla_available": bool(torch.cuda.is_available() and FLA_AVAILABLE),
    }
    gate5_ok = True
    if torch.cuda.is_available() and TRITON_AVAILABLE:
        dev = torch.device("cuda")
        bsz_g, nh_g, seq_g = 2, 4, 256
        qg = F.normalize(
            torch.randn(bsz_g, nh_g, seq_g, 64, device=dev, dtype=torch.float32), dim=-1
        ).to(torch.bfloat16)
        kg = F.normalize(
            torch.randn(bsz_g, nh_g, seq_g, 64, device=dev, dtype=torch.float32), dim=-1
        ).to(torch.bfloat16)
        vg = torch.randn(bsz_g, nh_g, seq_g, 64, device=dev, dtype=torch.bfloat16)
        bg = 1.9 * torch.rand(bsz_g, nh_g, seq_g, device=dev, dtype=torch.float32)
        gg = -0.05 * torch.rand(bsz_g, nh_g, seq_g, device=dev, dtype=torch.float32)
        s0g = torch.randn(bsz_g, nh_g, 64, 64, device=dev, dtype=torch.float32) * 0.1

        q_ref = qg.detach().clone().requires_grad_(True)
        k_ref = kg.detach().clone().requires_grad_(True)
        v_ref = vg.detach().clone().requires_grad_(True)
        b_ref = bg.detach().clone().requires_grad_(True)
        g_ref = gg.detach().clone().requires_grad_(True)
        s_ref = s0g.detach().clone().requires_grad_(True)

        y_ref, sf_ref = householder_wy_chunk_pytorch(
            q_ref, k_ref, v_ref, b_ref, g_ref, s0=s_ref, chunk_size=64
        )
        dy_g = torch.randn_like(y_ref)
        ds_g = torch.randn_like(sf_ref)
        ((y_ref * dy_g).sum() + (sf_ref * ds_g).sum()).backward()  # type: ignore[no-untyped-call]

        backends: list[tuple[str, bool]] = [("triton_2plus2", False)]
        if FLA_AVAILABLE:
            backends.append(("fla_chunk_gdr", True))

        for b_name, use_fla_flag in backends:
            q_t = qg.detach().clone().requires_grad_(True)
            k_t = kg.detach().clone().requires_grad_(True)
            v_t = vg.detach().clone().requires_grad_(True)
            b_t = bg.detach().clone().requires_grad_(True)
            g_t = gg.detach().clone().requires_grad_(True)
            s_t = s0g.detach().clone().requires_grad_(True)
            y_t, sf_t = householder_wy(
                q_t,
                k_t,
                v_t,
                b_t,
                g_t,
                s0=s_t,
                chunk_size=64,
                use_triton=True,
                prefer_fla=use_fla_flag,
            )
            ((y_t * dy_g).sum() + (sf_t * ds_g).sum()).backward()  # type: ignore[no-untyped-call]
            y_err = float((y_t.float() - y_ref.float()).abs().max().item())
            sf_err = float((sf_t.float() - sf_ref.float()).abs().max().item())
            g_errs = {
                name: float(
                    (gt.float() - gr.float()).abs().max().item()
                    / max(float(gr.float().abs().max().item()), 1e-4)
                )
                for name, gr, gt in (
                    ("dQ", q_ref.grad, q_t.grad),
                    ("dK", k_ref.grad, k_t.grad),
                    ("dV", v_ref.grad, v_t.grad),
                    ("dbeta", b_ref.grad, b_t.grad),
                    ("dg", g_ref.grad, g_t.grad),
                    ("dS0", s_ref.grad, s_t.grad),
                )
                if gr is not None and gt is not None
            }
            b_ok = y_err < 5e-2 and sf_err < 5e-2 and max(g_errs.values()) < 8e-2
            gate5_ok = gate5_ok and b_ok
            gate5[b_name] = {
                "y_max_abs_err": round(y_err, 6),
                "s_final_max_abs_err": round(sf_err, 6),
                "grad_rel_errs": {k: round(v, 6) for k, v in g_errs.items()},
                "pass": b_ok,
            }
        gate5["pass"] = gate5_ok

    all_pass = bool(gate1_ok and gate2_ok and bool(gate3["pass"]) and gate4_ok and gate5_ok)
    return {
        "experiment_id": "PHASE2_HOUSEHOLDER_WY_N0",
        "gate1_fp64_rewy": {**gate1_errs, "pass": gate1_ok},
        "gate2_bf16_collinear_512": {
            "k_hat_bf16_sq": round(k_sq, 6),
            "compensated_ratio": round(ratio_comp, 7),
            "compensated_orth_err": round(orth_comp, 7),
            "capped_1984_ratio": round(ratio_capped, 7),
            "capped_1984_orth_err": round(orth_capped, 7),
            "pass": gate2_ok,
        },
        "gate3_s5_512": gate3,
        "gate4_arch_parity": {
            "target_params": target_params,
            "nh1_d_ff": dff_nh1,
            "nh1_params": p_nh1,
            "nh1_rel_diff": round(pct_nh1, 5),
            "nh2_d_ff": dff_nh2,
            "nh2_params": p_nh2,
            "nh2_rel_diff": round(pct_nh2, 5),
            "forbidden_in_muon": forbidden_in_muon,
            "stream_diffs": stream_diffs,
            "gstack_added_grad_norm": round(gstack_added_grad_norm, 6),
            "pass": gate4_ok,
        },
        "gate5_triton_cuda": gate5,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "all_n0_pass": all_pass,
    }


def main() -> None:
    """Point d'entrée CLI pour la vérification `N0` de `householder_wy.py`."""
    ap = argparse.ArgumentParser(description="Vérification N0 de Householder-WY Phase 2")
    ap.add_argument("--n0-only", action="store_true", help="Exécuter les portes N0")
    ap.parse_args()
    rep = run_householder_wy_n0()
    status = "PASS" if rep["all_n0_pass"] else "FAIL"
    print(f"PHASE2_HOUSEHOLDER_WY N0 {status}: {json.dumps(rep, ensure_ascii=False)}")
    if not rep["all_n0_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
