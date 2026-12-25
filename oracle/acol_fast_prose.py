"""ACOL-FastWY v2 & ACOL-H-FastWY — Architecture D4 homogène haute vitesse optimisée pour la prose.

Implémentation exacte issue de la revue mathématique Tour 67 (`reviews/tour67_opti_prose.md`) :
  1. **Decay-Folded WY exact (zéro division `1/G`, zéro NaN même pour `gamma_t -> 0`)** :
       S_t = gamma_t (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T,   o_t = q_t^T S_t (write-then-read)
       g_t = cumsum(ln gamma_t) <= 0,  ln gamma_t = -exp(a_h) * softplus(s_t),  tau_h in [2, 2048]
       L_{t,j} = beta_t * exp(g_t - g_j) * (k_t^T k_j)  (t > j),   (I + L) [U_loc, M] = [beta*V, beta*e^g*K]
       W_c = U_loc - M S_c,   S_{c+1} = e^{g_C} S_c + (e^{g_C - g} * K_c)^T W_c
       O_c = e^g * (Q_c S_c) + (tril_0(Q_c K_c^T) * e^{g_t - g_j}) W_c
  2. **Inversion triangulaire exacte par Blocs de Schur** (`log2(C)-1` matmuls batchés Tensor Cores,
     algébriquement exacte même sur le pire cas clés alignées `beta=1.95`, 100 % `torch.compile`).
  3. **Micro-noyau Triton `chunk_state_scan_triton`** (sur CUDA, `d_head` puissance de 2 : `32` ou `64`)
     gardant `S_c` en SRAM/registres sur tous les `N_c` chunks — zéro lancement CUDA par chunk.
  4. **`FastWYBlockV2`** : projections **séparées** (`W_q, W_k, W_v, W_g`) pour Muon sans couplage
     spectral, `DWConv1d(k=4)` séparée sur `Q, K, V` (jamais sur `gamma/beta/g_out`), `Value Residual v_first`.
  5. **`ACOLHFastWYLM` (`1+7+1`, `r=4.0`)** : hiérarchie dynamique causale 100 % apprise (`E -> Routeur
     cosinus -> Tronc M (T/r) -> EMA causale + STE -> D`), `Kraft = 1`, `Sym(256)` exact, `0.0` fuite.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

BYTE_VOCAB = 256
EPS = 1e-6


# ============================================================================
# 1. Inversion triangulaire unitaire inférieure exacte par Blocs de Schur (Tensor Cores)
# ============================================================================
def block_schur_inv_unit_lower(a_mat: Tensor) -> Tensor:
    """Inverse exact d'une matrice triangulaire inférieure unitaire `[..., C, C]` (C puissance de 2).

    Récurrence de Schur :
        [[A11, 0], [A21, A22]]^{-1} = [[A11^{-1}, 0], [-A22^{-1} A21 A11^{-1}, A22^{-1}]].
    Coût : `log2(C) - 1` niveaux de matmuls batchés purs (Tensor Cores, 100 % `torch.compile`).
    """
    c_sz = a_mat.shape[-1]
    if c_sz == 1:
        return torch.ones_like(a_mat)
    assert (c_sz & (c_sz - 1)) == 0, f"block_schur_inv exige C puissance de 2, reçu {c_sz}"
    lead = a_mat.shape[:-2]
    # Niveau 1 (blocs 2x2) : [[1, 0], [a, 1]]^{-1} = [[1, 0], [-a, 1]] (0 FLOPs !).
    m2 = a_mat.view(*lead, c_sz // 2, 2, c_sz // 2, 2)
    diag2 = torch.diagonal(m2, dim1=-4, dim2=-2).movedim(-1, -3)  # [..., C/2, 2, 2]
    inv = diag2.clone()
    inv[..., 1, 0] = -diag2[..., 1, 0]

    blk = 2
    while blk < c_sz:
        n_pairs = c_sz // (2 * blk)
        a_blocks = a_mat.view(*lead, n_pairs, 2 * blk, n_pairs, 2 * blk)
        a_diag = torch.diagonal(a_blocks, dim1=-4, dim2=-2).movedim(
            -1, -3
        )  # [..., n_pairs, 2b, 2b]
        a21 = a_diag[..., blk:, :blk]  # [..., n_pairs, blk, blk]

        inv_pairs = inv.view(*lead, n_pairs, 2, blk, blk)
        inv11 = inv_pairs[..., 0, :, :]
        inv22 = inv_pairs[..., 1, :, :]
        inv21 = -torch.matmul(torch.matmul(inv22, a21), inv11)

        zeros = torch.zeros_like(inv11)
        top = torch.cat((inv11, zeros), dim=-1)
        bot = torch.cat((inv21, inv22), dim=-1)
        inv = torch.cat((top, bot), dim=-2)  # [..., n_pairs, 2*blk, 2*blk]
        blk *= 2

    return inv.squeeze(-3)


# ============================================================================
# 2. Micro-noyau Triton pour le scan inter-blocs S_c (SRAM/registres sur A100)
# ============================================================================
if _HAS_TRITON:

    @triton.jit  # type: ignore[untyped-decorator]
    def _chunk_state_fwd_kernel(  # type: ignore[no-untyped-def]
        u_loc_ptr,
        m_ptr,
        ke_ptr,
        ge_ptr,
        s0_ptr,
        s_all_ptr,
        w_all_ptr,
        s_last_ptr,
        n_chunks,
        stride_bh_u,
        stride_c_u,
        stride_t_u,
        stride_bh_s,
        stride_c_s,
        stride_bh_g,
        C_SZ: tl.constexpr,
        D_HEAD: tl.constexpr,
        HAS_S0: tl.constexpr,
    ) -> None:
        bh = tl.program_id(0)
        offs_c = tl.arange(0, C_SZ)
        offs_d = tl.arange(0, D_HEAD)

        if HAS_S0:
            s_ptrs = s0_ptr + bh * stride_bh_s + offs_d[:, None] * D_HEAD + offs_d[None, :]
            s = tl.load(s_ptrs).to(tl.float32)
        else:
            s = tl.zeros((D_HEAD, D_HEAD), dtype=tl.float32)

        for c in range(n_chunks):
            sa_ptrs = (
                s_all_ptr
                + bh * (n_chunks * stride_bh_s)
                + c * stride_c_s
                + offs_d[:, None] * D_HEAD
                + offs_d[None, :]
            )
            tl.store(sa_ptrs, s)

            base_u = bh * stride_bh_u + c * stride_c_u
            u_c = tl.load(u_loc_ptr + base_u + offs_c[:, None] * stride_t_u + offs_d[None, :]).to(
                tl.float32
            )
            m_c = tl.load(m_ptr + base_u + offs_c[:, None] * stride_t_u + offs_d[None, :]).to(
                tl.float32
            )
            ke_c = tl.load(ke_ptr + base_u + offs_c[:, None] * stride_t_u + offs_d[None, :]).to(
                tl.float32
            )
            g_end = tl.load(ge_ptr + bh * stride_bh_g + c).to(tl.float32)

            w_c = u_c - tl.dot(m_c, s, input_precision="tf32")
            tl.store(w_all_ptr + base_u + offs_c[:, None] * stride_t_u + offs_d[None, :], w_c)
            s = g_end * s + tl.dot(tl.trans(ke_c), w_c, input_precision="tf32")

        tl.store(s_last_ptr + bh * stride_bh_s + offs_d[:, None] * D_HEAD + offs_d[None, :], s)

    @triton.jit  # type: ignore[untyped-decorator]
    def _chunk_state_bwd_kernel(  # type: ignore[no-untyped-def]
        m_ptr,
        ke_ptr,
        ge_ptr,
        s_all_ptr,
        w_all_ptr,
        ds_all_ptr,
        dw_all_ptr,
        ds_last_ptr,
        du_loc_ptr,
        dm_ptr,
        dke_ptr,
        dge_ptr,
        ds0_ptr,
        n_chunks,
        stride_bh_u,
        stride_c_u,
        stride_t_u,
        stride_bh_s,
        stride_c_s,
        stride_bh_g,
        C_SZ: tl.constexpr,
        D_HEAD: tl.constexpr,
        HAS_S0: tl.constexpr,
    ) -> None:
        bh = tl.program_id(0)
        offs_c = tl.arange(0, C_SZ)
        offs_d = tl.arange(0, D_HEAD)

        ds = tl.load(
            ds_last_ptr + bh * stride_bh_s + offs_d[:, None] * D_HEAD + offs_d[None, :]
        ).to(tl.float32)

        for rev in range(n_chunks):
            c = n_chunks - 1 - rev
            base_u = bh * stride_bh_u + c * stride_c_u
            s_ptrs = (
                s_all_ptr
                + bh * (n_chunks * stride_bh_s)
                + c * stride_c_s
                + offs_d[:, None] * D_HEAD
                + offs_d[None, :]
            )
            s_c = tl.load(s_ptrs).to(tl.float32)
            m_c = tl.load(m_ptr + base_u + offs_c[:, None] * stride_t_u + offs_d[None, :]).to(
                tl.float32
            )
            ke_c = tl.load(ke_ptr + base_u + offs_c[:, None] * stride_t_u + offs_d[None, :]).to(
                tl.float32
            )
            w_c = tl.load(w_all_ptr + base_u + offs_c[:, None] * stride_t_u + offs_d[None, :]).to(
                tl.float32
            )
            g_end = tl.load(ge_ptr + bh * stride_bh_g + c).to(tl.float32)

            dw_ext = tl.load(
                dw_all_ptr + base_u + offs_c[:, None] * stride_t_u + offs_d[None, :]
            ).to(tl.float32)
            ds_ext = tl.load(
                ds_all_ptr
                + bh * (n_chunks * stride_bh_s)
                + c * stride_c_s
                + offs_d[:, None] * D_HEAD
                + offs_d[None, :]
            ).to(tl.float32)

            dge = tl.sum(ds * s_c)
            tl.store(dge_ptr + bh * stride_bh_g + c, dge)
            dke_c = tl.dot(w_c, tl.trans(ds), input_precision="tf32")
            tl.store(dke_ptr + base_u + offs_c[:, None] * stride_t_u + offs_d[None, :], dke_c)
            dw_tot = dw_ext + tl.dot(ke_c, ds, input_precision="tf32")

            tl.store(du_loc_ptr + base_u + offs_c[:, None] * stride_t_u + offs_d[None, :], dw_tot)
            dm_c = -tl.dot(dw_tot, tl.trans(s_c), input_precision="tf32")
            tl.store(dm_ptr + base_u + offs_c[:, None] * stride_t_u + offs_d[None, :], dm_c)

            ds = ds_ext + g_end * ds - tl.dot(tl.trans(m_c), dw_tot, input_precision="tf32")

        if HAS_S0:
            tl.store(ds0_ptr + bh * stride_bh_s + offs_d[:, None] * D_HEAD + offs_d[None, :], ds)


class _TritonChunkStateScan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        u_loc: Tensor,
        m_mat: Tensor,
        ke_mat: Tensor,
        g_end: Tensor,
        s0: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        bsz, n_h, n_c, c_sz, d = u_loc.shape
        bh = bsz * n_h
        u_c = u_loc.contiguous().view(bh, n_c, c_sz, d)
        m_c = m_mat.contiguous().view(bh, n_c, c_sz, d)
        ke_c = ke_mat.contiguous().view(bh, n_c, c_sz, d)
        ge_c = g_end.contiguous().view(bh, n_c)
        has_s0 = s0 is not None
        s0_c = (
            s0.contiguous().view(bh, d, d)
            if s0 is not None
            else torch.empty(1, device=u_loc.device, dtype=torch.float32)
        )

        s_all = torch.empty((bh, n_c, d, d), device=u_loc.device, dtype=torch.float32)
        w_all = torch.empty_like(u_c)
        s_last = torch.empty((bh, d, d), device=u_loc.device, dtype=torch.float32)

        _chunk_state_fwd_kernel[(bh,)](
            u_c,
            m_c,
            ke_c,
            ge_c,
            s0_c,
            s_all,
            w_all,
            s_last,
            n_c,
            n_c * c_sz * d,
            c_sz * d,
            d,
            d * d,
            d * d,
            n_c,
            C_SZ=c_sz,
            D_HEAD=d,
            HAS_S0=has_s0,
        )
        ctx.save_for_backward(m_c, ke_c, ge_c, s_all, w_all)
        ctx.has_s0 = has_s0  # type: ignore[attr-defined]
        ctx.shape_info = (bsz, n_h, n_c, c_sz, d)  # type: ignore[attr-defined]
        return (
            s_all.view(bsz, n_h, n_c, d, d),
            w_all.view(bsz, n_h, n_c, c_sz, d),
            s_last.view(bsz, n_h, d, d),
        )

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        ds_all: Tensor,
        dw_all: Tensor,
        ds_last: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        m_c, ke_c, ge_c, s_all, w_all = ctx.saved_tensors  # type: ignore[attr-defined]
        has_s0: bool = ctx.has_s0  # type: ignore[attr-defined]
        bsz, n_h, n_c, c_sz, d = ctx.shape_info  # type: ignore[attr-defined]
        bh = bsz * n_h

        ds_all_c = ds_all.contiguous().view(bh, n_c, d, d)
        dw_all_c = dw_all.contiguous().view(bh, n_c, c_sz, d)
        ds_last_c = (
            ds_last.contiguous().view(bh, d, d)
            if ds_last is not None
            else torch.zeros((bh, d, d), device=m_c.device, dtype=torch.float32)
        )
        du_loc = torch.empty_like(m_c)
        dm = torch.empty_like(m_c)
        dke = torch.empty_like(m_c)
        dge = torch.empty_like(ge_c)
        ds0 = (
            torch.empty((bh, d, d), device=m_c.device, dtype=torch.float32)
            if has_s0
            else torch.empty(1, device=m_c.device, dtype=torch.float32)
        )

        _chunk_state_bwd_kernel[(bh,)](
            m_c,
            ke_c,
            ge_c,
            s_all,
            w_all,
            ds_all_c,
            dw_all_c,
            ds_last_c,
            du_loc,
            dm,
            dke,
            dge,
            ds0,
            n_c,
            n_c * c_sz * d,
            c_sz * d,
            d,
            d * d,
            d * d,
            n_c,
            C_SZ=c_sz,
            D_HEAD=d,
            HAS_S0=has_s0,
        )
        return (
            du_loc.view(bsz, n_h, n_c, c_sz, d),
            dm.view(bsz, n_h, n_c, c_sz, d),
            dke.view(bsz, n_h, n_c, c_sz, d),
            dge.view(bsz, n_h, n_c),
            ds0.view(bsz, n_h, d, d) if has_s0 else None,
        )


def _chunk_state_scan(
    u_loc: Tensor,
    m_mat: Tensor,
    ke_mat: Tensor,
    g_end: Tensor,
    s0: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Scan inter-blocs S_c : Triton SRAM sur CUDA si (C, d) puissances de 2 >= 16, sinon PyTorch exact."""
    bsz, n_h, n_c, c_sz, d = u_loc.shape
    can_triton = (
        _HAS_TRITON
        and u_loc.is_cuda
        and c_sz >= 16
        and d >= 16
        and (c_sz & (c_sz - 1)) == 0
        and (d & (d - 1)) == 0
    )
    if can_triton:
        res = _TritonChunkStateScan.apply(u_loc, m_mat, ke_mat, g_end, s0)
        assert isinstance(res, tuple) and len(res) == 3
        return res[0], res[1], res[2]

    state = u_loc.new_zeros(bsz, n_h, d, d) if s0 is None else s0.float()
    s_starts: list[Tensor] = []
    w_list: list[Tensor] = []
    for c_idx in range(n_c):
        s_starts.append(state)
        w_c = u_loc[:, :, c_idx] - torch.matmul(m_mat[:, :, c_idx], state)
        w_list.append(w_c)
        g_e = g_end[:, :, c_idx].unsqueeze(-1).unsqueeze(-1)
        state = g_e * state + torch.matmul(ke_mat[:, :, c_idx].transpose(-1, -2), w_c)
    return torch.stack(s_starts, dim=2), torch.stack(w_list, dim=2), state


# ============================================================================
# 3. Decay-Folded WY exact (zéro 1/G, Block-Schur, Triton S_c, write-then-read)
# ============================================================================
def decay_folded_delta_rule(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    log_gamma: Tensor,
    beta: Tensor,
    s0: Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[Tensor, Tensor, Tensor]:
    """Householder Gated Delta-Rule Decay-Folded WY exact (Tour 67 Q1).

    Équation exacte (write-then-read causale, `o_t = q_t^T S_t`) :
        S_t = exp(log_gamma_t) * (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T.
    Retourne `(o_seq [B, H, T, d], s_last [B, H, d, d], w_nov [B, H, T])`.
    """
    bsz, n_h, seq_len, d = q.shape
    c_sz = chunk_size
    while c_sz > 16 and c_sz > seq_len * 2:
        c_sz //= 2
    pad = (-seq_len) % c_sz
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        log_gamma = F.pad(log_gamma, (0, pad), value=0.0)
        beta = F.pad(beta, (0, pad), value=0.0)

    n_c = (seq_len + pad) // c_sz
    qc = q.float().view(bsz, n_h, n_c, c_sz, d)
    kc = k.float().view(bsz, n_h, n_c, c_sz, d)
    vc = v.float().view(bsz, n_h, n_c, c_sz, d)
    lg = log_gamma.float().clamp(min=-30.0, max=0.0).view(bsz, n_h, n_c, c_sz)
    bc = beta.float().view(bsz, n_h, n_c, c_sz)

    # Cumsum g_t <= 0 dans chaque bloc (zéro division par G !).
    g = torch.cumsum(lg, dim=-1)  # [B, H, N_c, C]
    g_end = g[..., -1]  # [B, H, N_c]
    exp_g = torch.exp(g)  # in (0, 1]
    exp_g_end = torch.exp(g_end)  # in (0, 1]
    exp_tail = torch.exp((g_end.unsqueeze(-1) - g).clamp(min=-30.0, max=0.0))

    # Matrice de décroissance relative e^{g_t - g_j} pour t >= j (toujours <= 1 !).
    g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
    mask_strict = torch.tril(torch.ones(c_sz, c_sz, device=q.device, dtype=torch.bool), diagonal=-1)
    mask_incl = torch.tril(torch.ones(c_sz, c_sz, device=q.device, dtype=torch.bool), diagonal=0)
    decay_strict = torch.exp(g_diff.masked_fill(~mask_strict, -30.0)).masked_fill(~mask_strict, 0.0)
    decay_incl = torch.exp(g_diff.masked_fill(~mask_incl, -30.0)).masked_fill(~mask_incl, 0.0)

    # A = I + strict_lower(beta_t * e^{g_t - g_j} * (k_t^T k_j)) -> inversion exacte par Blocs de Schur !
    # En CUDA, utiliser bf16 Tensor Cores pour les produits K K^T et la lecture O_c (hors récurrence S_c).
    kk = torch.matmul(kc, kc.transpose(-1, -2))
    eye_c = torch.eye(c_sz, device=q.device, dtype=torch.float32)
    a_tri = eye_c + bc.unsqueeze(-1) * decay_strict * kk
    a_inv = block_schur_inv_unit_lower(a_tri)  # [B, H, N_c, C, C]

    # [U_loc, M] = A^{-1} [beta * V, (beta * e^g) * K] en un seul matmul !
    rhs_u = bc.unsqueeze(-1) * vc
    rhs_m = (bc * exp_g).unsqueeze(-1) * kc
    sol = torch.matmul(a_inv, torch.cat((rhs_u, rhs_m), dim=-1))
    u_loc = sol[..., :d]
    m_mat = sol[..., d:]

    # Scan inter-blocs (Triton SRAM sur CUDA, fallback PyTorch sur CPU).
    ke_mat = exp_tail.unsqueeze(-1) * kc
    s_all, w_all, s_last = _chunk_state_scan(u_loc, m_mat, ke_mat, exp_g_end, s0)

    # Sorties write-then-read exactes EN PARALLÈLE : O_c = e^g * (Q_c S_c) + (tril_0(Q K^T) * e^{g_t - g_j}) W_c
    if q.is_cuda:
        qk = torch.matmul(qc.bfloat16(), kc.bfloat16().transpose(-1, -2)).float() * decay_incl
        o_all = (
            exp_g.unsqueeze(-1) * torch.matmul(qc.bfloat16(), s_all.bfloat16()).float()
            + torch.matmul(qk.bfloat16(), w_all.bfloat16()).float()
        )
    else:
        qk = torch.matmul(qc, kc.transpose(-1, -2)) * decay_incl
        o_all = exp_g.unsqueeze(-1) * torch.matmul(qc, s_all) + torch.matmul(qk, w_all)

    # Nouveauté associative D4 gratuite (0 FLOPs de matmul) : ||w_t|| / (beta_t * ||v_t|| + eps)
    w_nov = w_all.norm(dim=-1) / (bc * vc.norm(dim=-1) + EPS)

    o_flat = o_all.reshape(bsz, n_h, n_c * c_sz, d)
    nov_flat = w_nov.reshape(bsz, n_h, n_c * c_sz)
    if pad > 0:
        o_flat = o_flat[:, :, :seq_len, :]
        nov_flat = nov_flat[:, :, :seq_len]
    return o_flat, s_last, nov_flat


# ============================================================================
# 4. FastWYBlock v2 : projections séparées (Muon), DWConv Q/K/V, v_first, SwiGLU
# ============================================================================
@dataclass(frozen=True)
class FastWYConfig:
    d_model: int = 192
    n_layers: int = 8
    n_heads: int = 3
    d_head: int = 64
    d_ff: int = 448
    conv_k: int = 4
    chunk_size: int = 64


class FastWYBlockV2(nn.Module):
    """Bloc homogène D4 v2 : Decay-Folded WY + DWConv séparée sur Q/K/V + Value Residual + SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        d_ff: int,
        *,
        n_layers_total: int = 8,
        layer_idx: int = 0,
        conv_k: int = 4,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_inner = n_heads * d_head
        self.kernel_size = conv_k
        self.chunk_size = chunk_size
        self.layer_idx = layer_idx

        self.norm1 = nn.RMSNorm(d_model)
        # Projections 2D SÉPARÉES (indispensable pour Muon sans couplage spectral !).
        self.w_q = nn.Linear(d_model, self.d_inner, bias=False)
        self.w_k = nn.Linear(d_model, self.d_inner, bias=False)
        self.w_v = nn.Linear(d_model, self.d_inner, bias=False)
        self.w_g = nn.Linear(d_model, self.d_inner, bias=False)

        # DWConv1d(k=4) séparée sur Q, K, V UNIQUEMENT (jamais sur gamma/beta/g_out !).
        self.conv_q = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=conv_k, groups=self.d_inner)
        self.conv_k = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=conv_k, groups=self.d_inner)
        self.conv_v = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=conv_k, groups=self.d_inner)

        # Value Residual v_first (ResFormer) pour couches >= 1.
        self.v_res_alpha = nn.Parameter(torch.full((n_heads,), -2.2)) if layer_idx > 0 else None

        # Portes dynamiques (AdamW uniquement, jamais Muon !) : ln gamma = -exp(a_h) * softplus(s_t)
        self.w_gamma = nn.Linear(d_model, n_heads, bias=True)
        self.a_log = nn.Parameter(torch.zeros(n_heads))
        self.w_beta = nn.Linear(d_model, n_heads, bias=True)
        with torch.no_grad():
            if n_heads > 1:
                taus = torch.logspace(math.log10(2.0), math.log10(2048.0), n_heads)
            else:
                taus = torch.tensor([64.0])
            self.a_log.copy_(torch.log(1.0 / (taus * math.log(2.0))))
            self.w_gamma.bias.zero_()
            self.w_beta.bias.fill_(-1.0986)  # beta_0 ~ 0.5

        self.o_norm = nn.RMSNorm(d_head)
        self.w_o = nn.Linear(self.d_inner, d_model, bias=False)

        self.norm2 = nn.RMSNorm(d_model)
        self.ff_gate = nn.Linear(d_model, d_ff, bias=False)
        self.ff_up = nn.Linear(d_model, d_ff, bias=False)
        self.ff_down = nn.Linear(d_ff, d_model, bias=False)

        scale = 1.0 / math.sqrt(2.0 * max(1, n_layers_total))
        with torch.no_grad():
            self.w_o.weight.mul_(scale)
            self.ff_down.weight.mul_(scale)

    def _causal_conv(
        self, conv: nn.Conv1d, x_seq: Tensor, hist: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        xt = x_seq.transpose(1, 2)
        pad = self.kernel_size - 1
        cin = F.pad(xt, (pad, 0)) if hist is None else torch.cat((hist, xt), dim=-1)
        next_h = cin[:, :, -pad:].detach()
        return conv(cin).transpose(1, 2), next_h

    def forward(
        self,
        x: Tensor,
        v_first: Tensor | None = None,
        state: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, tuple[Tensor, Tensor, Tensor, Tensor]]:
        """Retourne `(y, v0_out, w_nov_mean, next_state)`."""
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        s_prev = None if state is None else state[0]
        hq_p = None if state is None else state[1]
        hk_p = None if state is None else state[2]
        hv_p = None if state is None else state[3]

        q_lin = self.w_q(h)
        k_lin = self.w_k(h)
        v_lin = self.w_v(h)
        g_out = self.w_g(h)

        q_c, hq_n = self._causal_conv(self.conv_q, q_lin, hq_p)
        k_c, hk_n = self._causal_conv(self.conv_k, k_lin, hk_p)
        v_c, hv_n = self._causal_conv(self.conv_v, v_lin, hv_p)

        q = F.silu(q_c).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = F.silu(k_c).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v_raw = (v_lin + F.silu(v_c)).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        if v_first is None:
            v_use = v_raw
            v0_out = v_raw
        else:
            assert self.v_res_alpha is not None
            lam = torch.sigmoid(self.v_res_alpha).view(1, self.n_heads, 1, 1).to(v_raw.dtype)
            v_use = (1.0 - lam) * v_raw + lam * v_first
            v0_out = v_first

        q_hat = F.normalize(q.float(), dim=-1, eps=EPS)
        k_hat = F.normalize(k.float(), dim=-1, eps=EPS)

        a_scale = torch.exp(self.a_log.float().clamp(min=-10.0, max=4.0)).view(1, self.n_heads, 1)
        s_g = self.w_gamma(h).float().transpose(1, 2)
        log_gamma = -a_scale * F.softplus(s_g)
        beta = 2.0 * torch.sigmoid(self.w_beta(h).float().transpose(1, 2))

        o_seq, s_next, w_nov = decay_folded_delta_rule(
            q_hat, k_hat, v_use, log_gamma, beta, s0=s_prev, chunk_size=self.chunk_size
        )
        o_normed = (
            self.o_norm(o_seq.to(x.dtype)).transpose(1, 2).reshape(bsz, seq_len, self.d_inner)
        )
        x = x + self.w_o(o_normed * F.silu(g_out))

        h2 = self.norm2(x)
        x = x + self.ff_down(F.silu(self.ff_gate(h2)) * self.ff_up(h2))
        return x, v0_out, w_nov.mean(dim=1), (s_next.detach(), hq_n, hk_n, hv_n)


class ACOLFastProseLM(nn.Module):
    """Bras 1 : Modèle octet plat ACOL-FastWY v2 (O(1) inférence, O(T) parallèle, Kraft = 1)."""

    def __init__(self, cfg: FastWYConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(BYTE_VOCAB, cfg.d_model)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [
                FastWYBlockV2(
                    cfg.d_model,
                    cfg.n_heads,
                    cfg.d_head,
                    cfg.d_ff,
                    n_layers_total=cfg.n_layers,
                    layer_idx=i,
                    conv_k=cfg.conv_k,
                    chunk_size=cfg.chunk_size,
                )
                for i in range(cfg.n_layers)
            ]
        )
        self.norm_f = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, BYTE_VOCAB, bias=False)
        self.head.weight = self.emb.weight

    def forward(
        self,
        x: Tensor,
        states: list[tuple[Tensor, Tensor, Tensor, Tensor]] | None = None,
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor, Tensor, Tensor]]]:
        h = self.emb(x)
        v0: Tensor | None = None
        next_states: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
        for idx, blk in enumerate(self.blocks):
            assert isinstance(blk, FastWYBlockV2)
            st_in = None if states is None else states[idx]
            h, v0, _, st_out = blk(h, v_first=v0, state=st_in)
            next_states.append(st_out)
        logits: Tensor = self.head(self.norm_f(h))
        return logits, next_states


# ============================================================================
# 5. Bras 2 : ACOL-H-FastWY (Hiérarchie dynamique apprise D3/D4/Kraft=1/Sym(256))
# ============================================================================
@dataclass(frozen=True)
class HFastWYConfig:
    d_byte: int = 96
    h_byte: int = 3
    d_head_byte: int = 32
    d_ff_byte: int = 256
    l_enc: int = 1
    l_dec: int = 1
    d_main: int = 192
    h_main: int = 3
    d_head_main: int = 64
    d_ff_main: int = 448
    l_main: int = 7
    target_ratio: float = 4.0
    alpha_ratio: float = 0.03
    chunk_byte: int = 64
    chunk_main: int = 32


def _block_causal_ema(z: Tensor, p: Tensor, blk_sz: int = 16) -> Tensor:
    """EMA causale exacte z_bar_t = p_t z_t + (1 - p_t) z_bar_{t-1} (p_0 = 1) par blocs de taille blk_sz."""
    bsz, m_len, d = z.shape
    if m_len <= 1:
        return z
    pad = (-m_len) % blk_sz
    zf = z.float()
    pf = p.float().clamp(1e-5, 1.0)
    if pad > 0:
        zf = F.pad(zf, (0, 0, 0, pad))
        pf = F.pad(pf, (0, pad), value=1.0)
    n_b = (m_len + pad) // blk_sz
    zb = zf.view(bsz, n_b, blk_sz, d)
    pb = pf.view(bsz, n_b, blk_sz)
    log_q = torch.log((1.0 - pb).clamp_min(1e-7))  # <= 0
    cs = torch.cumsum(log_q, dim=-1)  # [B, n_b, blk]
    diff = (cs.unsqueeze(-1) - cs.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
    mask = torch.tril(torch.ones(blk_sz, blk_sz, device=z.device, dtype=torch.bool))
    # w[i, j] = p_j * prod_{u=j+1}^i (1 - p_u) pour i >= j (exact, zéro division !)
    w_loc = torch.exp(diff.masked_fill(~mask, -30.0)).masked_fill(~mask, 0.0) * pb.unsqueeze(-2)
    y_loc = torch.matmul(w_loc, zb)  # [B, n_b, blk, d]
    decay_from_start = torch.exp(cs.clamp(min=-30.0))  # [B, n_b, blk]

    carry = zf.new_zeros(bsz, d)
    outs: list[Tensor] = []
    for bi in range(n_b):
        yb = y_loc[:, bi] + decay_from_start[:, bi].unsqueeze(-1) * carry.unsqueeze(1)
        outs.append(yb)
        carry = yb[:, -1]
    res = torch.cat(outs, dim=1)[:, :m_len]
    return res.to(z.dtype)


class ACOLHFastWYLM(nn.Module):
    """Hiérarchie dynamique causale 100 % apprise (Tour 67 Q2) : E -> Routeur cosinus -> M (T/r) -> EMA+STE -> D."""

    def __init__(self, cfg: HFastWYConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(BYTE_VOCAB, cfg.d_byte)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.enc_blocks = nn.ModuleList(
            [
                FastWYBlockV2(
                    cfg.d_byte,
                    cfg.h_byte,
                    cfg.d_head_byte,
                    cfg.d_ff_byte,
                    n_layers_total=cfg.l_enc + cfg.l_dec,
                    layer_idx=i,
                    chunk_size=cfg.chunk_byte,
                )
                for i in range(cfg.l_enc)
            ]
        )
        self.router_norm = nn.RMSNorm(cfg.d_byte)
        self.router_q = nn.Linear(cfg.d_byte, cfg.d_byte, bias=False)
        self.router_k = nn.Linear(cfg.d_byte, cfg.d_byte, bias=False)
        with torch.no_grad():
            self.router_q.weight.copy_(torch.eye(cfg.d_byte))
            self.router_k.weight.copy_(torch.eye(cfg.d_byte))

        self.w_up = nn.Linear(cfg.d_byte, cfg.d_main, bias=False)
        self.main_blocks = nn.ModuleList(
            [
                FastWYBlockV2(
                    cfg.d_main,
                    cfg.h_main,
                    cfg.d_head_main,
                    cfg.d_ff_main,
                    n_layers_total=cfg.l_main,
                    layer_idx=i,
                    chunk_size=cfg.chunk_main,
                )
                for i in range(cfg.l_main)
            ]
        )
        self.main_norm = nn.RMSNorm(cfg.d_main)
        self.w_down = nn.Linear(cfg.d_main, cfg.d_byte, bias=False)
        self.w_res = nn.Linear(cfg.d_byte, cfg.d_byte, bias=False)
        with torch.no_grad():
            self.w_res.weight.copy_(torch.eye(cfg.d_byte))

        self.dec_blocks = nn.ModuleList(
            [
                FastWYBlockV2(
                    cfg.d_byte,
                    cfg.h_byte,
                    cfg.d_head_byte,
                    cfg.d_ff_byte,
                    n_layers_total=cfg.l_enc + cfg.l_dec,
                    layer_idx=i,
                    chunk_size=cfg.chunk_byte,
                )
                for i in range(cfg.l_dec)
            ]
        )
        self.norm_f = nn.RMSNorm(cfg.d_byte)
        self.head = nn.Linear(cfg.d_byte, BYTE_VOCAB, bias=False)
        self.head.weight = self.emb.weight

    def forward(
        self, x: Tensor, *, return_aux: bool = False
    ) -> tuple[Tensor, dict[str, Tensor]] | Tensor:
        bsz, _ = x.shape
        h = self.emb(x)
        v0: Tensor | None = None
        for blk in self.enc_blocks:
            assert isinstance(blk, FastWYBlockV2)
            h, v0, _, _ = blk(h, v_first=v0)

        hr = self.router_norm(h)
        qr = F.normalize(self.router_q(hr).float(), dim=-1, eps=EPS)
        kr = F.normalize(self.router_k(hr).float(), dim=-1, eps=EPS)
        cos = (qr[:, 1:] * kr[:, :-1]).sum(dim=-1)
        p_rest = (0.5 * (1.0 - cos)).clamp(1e-5, 1.0 - 1e-5)
        p_all = torch.cat((torch.ones(bsz, 1, device=x.device, dtype=torch.float32), p_rest), dim=1)
        b_mask = p_all >= 0.5

        # Compression causale 100 % vectorisée (zéro boucle Python `for bi` + padding multiple de chunk_main) !
        counts = b_mask.sum(dim=1)  # [B]
        m_max_raw = int(counts.max().item())
        c_m = self.cfg.chunk_main
        m_max = max(c_m, ((m_max_raw + c_m - 1) // c_m) * c_m)
        # Position de chaque élément sélectionné dans [0, m_max-1]
        pos_in_m = (b_mask.long().cumsum(dim=1) - 1).clamp(0, m_max - 1)  # [B, T]
        h_up = self.w_up(h)
        z_pad = h_up.new_zeros(bsz, m_max, self.cfg.d_main)
        p_pad = p_all.new_ones(bsz, m_max)
        # Scatter vectorisé en une seule op GPU (seulement aux positions b_mask == True) !
        b_idx, t_idx = b_mask.nonzero(as_tuple=True)
        m_dst = pos_in_m[b_idx, t_idx]
        z_pad[b_idx, m_dst] = h_up[b_idx, t_idx]
        p_pad[b_idx, m_dst] = p_all[b_idx, t_idx]

        z_m = z_pad
        v0_m: Tensor | None = None
        for blk in self.main_blocks:
            assert isinstance(blk, FastWYBlockV2)
            z_m, v0_m, _, _ = blk(z_m, v_first=v0_m)
        z_m = self.main_norm(z_m)

        # 4) Lissage EMA causal vectorisé par blocs C_e=16 (16x moins de lancements CUDA, exact sans division !).
        z_bar = _block_causal_ema(z_m, p_pad, blk_sz=16)

        m_idx = (b_mask.long().cumsum(dim=1) - 1).clamp(0, m_max - 1)
        z_exp = torch.gather(z_bar, 1, m_idx.unsqueeze(-1).expand(-1, -1, self.cfg.d_main))
        b_f = b_mask.float()
        conf = b_f * p_all + (1.0 - b_f) * (1.0 - p_all)
        ste_conf = (conf + (1.0 - conf).detach()).to(h.dtype).unsqueeze(-1)
        u = self.w_res(h) + ste_conf * self.w_down(z_exp)

        y = u
        v0_d: Tensor | None = None
        for blk in self.dec_blocks:
            assert isinstance(blk, FastWYBlockV2)
            y, v0_d, _, _ = blk(y, v_first=v0_d)
        logits: Tensor = self.head(self.norm_f(y))

        if not return_aux:
            return logits
        r = self.cfg.target_ratio
        f_emp = b_f.mean()
        g_emp = p_all.mean()
        l_ratio = (r / (r - 1.0)) * ((r - 1.0) * f_emp * g_emp + (1.0 - f_emp) * (1.0 - g_emp))
        return logits, {
            "l_ratio": l_ratio,
            "frac_kept": f_emp.detach(),
            "eff_ratio": (1.0 / f_emp.detach().clamp_min(1e-4)),
        }


# ============================================================================
# 6. Optimiseur Muon (2D séparés) + AdamW (portes/conv/embed/routeur) — Tour 67 Q3
# ============================================================================
def _newton_schulz5(g: Tensor, steps: int = 5) -> Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16() if g.is_cuda else g.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.transpose(0, 1)
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_m = x @ x.transpose(0, 1)
        b_m = b * a_m + c * (a_m @ a_m)
        x = a * x + b_m @ x
    if transposed:
        x = x.transpose(0, 1)
    out: Tensor = x.to(g.dtype)
    return out


class MuonAdamW:
    """Partition chirurgicale Muon (matrices 2D associatives séparées) + AdamW (portes/conv/embed/routeur)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        lr_muon: float = 0.02,
        lr_adam: float = 3e-3,
        wd_muon: float = 0.01,
        wd_adam: float = 0.01,
        momentum: float = 0.95,
    ) -> None:
        self.lr_muon_base = lr_muon
        self.lr_adam_base = lr_adam
        self.wd_muon = wd_muon
        self.momentum = momentum

        muon_params: list[nn.Parameter] = []
        adam_decay: list[nn.Parameter] = []
        adam_nodecay: list[nn.Parameter] = []
        adam_gates: list[nn.Parameter] = []
        adam_router: list[nn.Parameter] = []

        seen: set[int] = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            low = name.lower()
            if "router_" in low:
                adam_router.append(p)
            elif any(k in low for k in ("w_gamma", "w_beta", "a_log")):
                adam_gates.append(p)
            elif any(k in low for k in ("emb", "head")):
                adam_decay.append(p)
            elif p.ndim == 2 and min(p.shape) >= 16 and "norm" not in low:
                muon_params.append(p)
            else:
                adam_nodecay.append(p)

        self.muon_params = muon_params
        self.muon_bufs = [torch.zeros_like(p) for p in muon_params]
        self.adam = torch.optim.AdamW(
            [
                {"params": adam_decay, "lr": lr_adam, "weight_decay": wd_adam},
                {"params": adam_nodecay, "lr": lr_adam, "weight_decay": 0.0},
                {"params": adam_gates, "lr": 0.5 * lr_adam, "weight_decay": 0.0},
                {"params": adam_router, "lr": 0.3 * lr_adam, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        self._lr_scale = 1.0

    def set_lr_scale(self, scale: float) -> None:
        self._lr_scale = scale
        base_lrs = (
            self.lr_adam_base,
            self.lr_adam_base,
            0.5 * self.lr_adam_base,
            0.3 * self.lr_adam_base,
        )
        for pg, blr in zip(self.adam.param_groups, base_lrs, strict=True):
            pg["lr"] = blr * scale

    def zero_grad(self) -> None:
        self.adam.zero_grad(set_to_none=True)
        for p in self.muon_params:
            p.grad = None

    @torch.no_grad()
    def step(self) -> None:
        lr_m = self.lr_muon_base * self._lr_scale
        for p, buf in zip(self.muon_params, self.muon_bufs, strict=True):
            if p.grad is None:
                continue
            g = p.grad
            buf.mul_(self.momentum).add_(g)
            g_nes = g + self.momentum * buf
            upd = _newton_schulz5(g_nes, steps=5)
            rms_scale = math.sqrt(max(1.0, float(p.shape[0]) / float(p.shape[1])))
            p.mul_(1.0 - lr_m * self.wd_muon)
            p.add_(upd, alpha=-lr_m * rms_scale)
        self.adam.step()


# ============================================================================
# 7. Gates N0 bloquants (Tour 67 Q4)
# ============================================================================
def run_n0_gates() -> dict[str, object]:
    """Vérifie N0-1 (Decay-Folded + Block-Schur sur gamma rapide & beta=1.95 aligné), N0-2 (causalité/Kraft/stream), N0-3 (Sym(256))."""
    torch.manual_seed(0)
    bsz, n_h, t_len, d = 2, 3, 140, 16
    q = F.normalize(torch.randn(bsz, n_h, t_len, d), dim=-1)
    k = F.normalize(torch.randn(bsz, n_h, t_len, d), dim=-1)
    v = torch.randn(bsz, n_h, t_len, d)
    gam = torch.empty(bsz, n_h, t_len).uniform_(0.05, 0.35)
    bet = torch.empty(bsz, n_h, t_len).uniform_(0.1, 1.9)
    o_wy, s_wy, _ = decay_folded_delta_rule(q, k, v, gam.log(), bet, chunk_size=64)

    s_ref = torch.zeros(bsz, n_h, d, d, dtype=torch.float64)
    o_ref_l: list[Tensor] = []
    for t in range(t_len):
        kt, vt, qt = k[:, :, t].double(), v[:, :, t].double(), q[:, :, t].double()
        gt = gam[:, :, t].double().unsqueeze(-1).unsqueeze(-1)
        bt = bet[:, :, t].double().unsqueeze(-1).unsqueeze(-1)
        ks = torch.einsum("bhd,bhde->bhe", kt, s_ref)
        s_ref = gt * (s_ref - bt * torch.einsum("bhd,bhe->bhde", kt, ks)) + bt * torch.einsum(
            "bhd,bhe->bhde", kt, vt
        )
        o_ref_l.append(torch.einsum("bhd,bhde->bhe", qt, s_ref))
    o_ref = torch.stack(o_ref_l, dim=2)
    err_fast_decay = float((o_wy.double() - o_ref).abs().max().item())
    err_s_fast = float((s_wy.double() - s_ref).abs().max().item())
    assert math.isfinite(err_fast_decay) and err_fast_decay < 1e-5 and err_s_fast < 1e-5

    kw = torch.zeros(1, 1, 64, 16)
    kw[..., 0] = 1.0
    bw = torch.full((1, 1, 64), 1.95)
    lgw = torch.zeros(1, 1, 64)
    qw = F.normalize(torch.randn(1, 1, 64, 16), dim=-1)
    vw = torch.randn(1, 1, 64, 16)
    ow_wy, _, _ = decay_folded_delta_rule(qw, kw, vw, lgw, bw, chunk_size=64)
    sw_r = torch.zeros(1, 1, 16, 16, dtype=torch.float64)
    ow_l: list[Tensor] = []
    for t in range(64):
        kt, vt, qt = kw[:, :, t].double(), vw[:, :, t].double(), qw[:, :, t].double()
        ks = torch.einsum("bhd,bhde->bhe", kt, sw_r)
        sw_r = (
            sw_r
            - 1.95 * torch.einsum("bhd,bhe->bhde", kt, ks)
            + 1.95 * torch.einsum("bhd,bhe->bhde", kt, vt)
        )
        ow_l.append(torch.einsum("bhd,bhde->bhe", qt, sw_r))
    err_worst_householder = float((ow_wy.double() - torch.stack(ow_l, dim=2)).abs().max().item())
    assert err_worst_householder < 1e-4

    lm_flat = ACOLFastProseLM(
        FastWYConfig(d_model=64, n_layers=2, n_heads=2, d_head=32, d_ff=128, chunk_size=32)
    ).eval()
    lm_h = ACOLHFastWYLM(
        HFastWYConfig(
            d_byte=48,
            h_byte=3,
            d_head_byte=16,
            d_ff_byte=96,
            l_enc=1,
            l_dec=1,
            d_main=64,
            h_main=2,
            d_head_main=32,
            d_ff_main=128,
            l_main=2,
            chunk_byte=32,
            chunk_main=16,
        )
    ).eval()
    x = torch.randint(0, BYTE_VOCAB, (2, 96))
    x_alt = x.clone()
    x_alt[:, 50:] = (x_alt[:, 50:] + 37) % BYTE_VOCAB
    with torch.no_grad():
        lg_f, _ = lm_flat(x)
        lg1, st = lm_flat(x[:, :51])
        lg2, _ = lm_flat(x[:, 51:], st)
        stream_err = float((torch.cat((lg1, lg2), dim=1) - lg_f).abs().max().item())
        lg_fa, _ = lm_flat(x_alt)
        causal_flat = float((lg_f[:, :50] - lg_fa[:, :50]).abs().max().item())
        kraft_flat = float((F.softmax(lg_f, dim=-1).sum(-1) - 1.0).abs().max().item())

        out_h = lm_h(x, return_aux=True)
        assert isinstance(out_h, tuple)
        lg_h, aux_h = out_h
        lg_ha = lm_h(x_alt, return_aux=False)
        assert isinstance(lg_ha, Tensor)
        causal_h = float((lg_h[:, :50] - lg_ha[:, :50]).abs().max().item())
        kraft_h = float((F.softmax(lg_h, dim=-1).sum(-1) - 1.0).abs().max().item())

        perm = torch.randperm(BYTE_VOCAB)
        inv_perm = torch.argsort(perm)
        x_perm = perm[x]
        old_w = lm_h.emb.weight.data.clone()
        lm_h.emb.weight.data.copy_(old_w[inv_perm])
        lg_h_perm = lm_h(x_perm, return_aux=False)
        assert isinstance(lg_h_perm, Tensor)
        sym256_err = float((lg_h_perm[..., perm] - lg_h).abs().max().item())
        lm_h.emb.weight.data.copy_(old_w)

    assert stream_err < 1e-4 and causal_flat == 0.0 and kraft_flat < 1e-6
    assert causal_h == 0.0 and kraft_h < 1e-6 and sym256_err < 1e-5

    rep: dict[str, object] = {
        "N0_decay_folded_fast_gamma_err": err_fast_decay,
        "N0_worst_aligned_beta195_err": err_worst_householder,
        "N0_flat_stream_err": stream_err,
        "N0_flat_causal_leak": causal_flat,
        "N0_flat_kraft_err": kraft_flat,
        "N0_h_causal_leak": causal_h,
        "N0_h_kraft_err": kraft_h,
        "N0_h_sym256_equiv_err": sym256_err,
        "N0_h_init_eff_ratio": round(float(aux_h["eff_ratio"].item()), 2),
        "has_triton": _HAS_TRITON,
        "PASS": True,
    }
    print(json.dumps(rep, indent=2), flush=True)
    return rep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n0", action="store_true")
    _ = parser.parse_args()
    run_n0_gates()


if __name__ == "__main__":
    main()
