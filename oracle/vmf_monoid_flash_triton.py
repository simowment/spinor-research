"""Noyaux Triton SRAM-résidents Flash-Monoid pour `SphericalVMFMonoidLayer` (v4.1).

Implémente deux primitives autograd exactes à zéro matérialisation HBM des matrices
d'attention `[C, C]` / `[C, M]` et zéro `atomic_add` en backward :

1. `flash_vmf_monoid_read` (Éq. (2)) :
   - Online softmax en registres SRAM sur 3 passes (`curr` causal `c`, `prev` `c - 1`,
     `slots` persistants `c - 2` avec `surv_log = l_pref[c-1, C-1, m] + l_pref[c, i, m]`
     calculé à la volée en SRAM sans jamais matérialiser `surv_log` en HBM) + hypothèse
     nulle bayésienne `b0` (`Kraft = 1`).
   - Backward analytique exact en 2 noyaux disjoints sans aucun `atomic_add` :
     * `_flash_vmf_read_bwd_dq_dslot_kernel` : `dQ`, `dmu_m`, `dv_bar_m`, `dlog_k_norm`,
       `dl_pref`, réductions par bloc `dgamma_blk`, `dkappa_blk`, `db0_blk`.
     * `_flash_vmf_read_bwd_dkv_kernel` : `dK`, `dV` (contribution locale `c` + bloc
       suivant `c + 1` lisant `c` comme `prev`).

2. `fused_vmf_chunk_write_prep` (Éq. (1)) :
   - Calcule `(l_pref, a_tot, w_decayed_t)` en une seule passe SRAM sans `torch.flip`
     ni matérialisation HBM de `l_suff`, avec backward analytique exact.

Repli PyTorch analytique exact automatique sur CPU, FP64 (`gradcheck`), dimensions
hors-grille ou Triton indisponible.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False

_TRITON_READ_DIMS = (16, 32, 64)
_TRITON_PREP_MAX_DIM = 64


def _work_dtype(t: Tensor) -> torch.dtype:
    """Préserve `float64` pour `gradcheck` et force `float32` sous BF16/FP16/FP32."""
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def _next_pow2(n: int) -> int:
    """Retourne la plus petite puissance de 2 supérieure ou égale à `n`."""
    p = 1
    while p < n:
        p <<= 1
    return p


def _resolve_bf16_dot(q_blk: Tensor, wd: torch.dtype, use_bf16_dot: bool | None) -> bool:
    """Résout le mode Tensor Core BF16 pour les produits matriciels internes."""
    if wd != torch.float32:
        return False
    if use_bf16_dot is not None:
        return bool(use_bf16_dot)
    if q_blk.dtype == torch.bfloat16:
        return True
    return bool(q_blk.is_cuda and torch.is_autocast_enabled("cuda"))


def _ref_dot(a: Tensor, b: Tensor, use_bf16_dot: bool) -> Tensor:
    """Produit matriciel de référence aligné sur `_tl_dot` (BF16 TC -> FP32 ou strict)."""
    if use_bf16_dot and a.dtype == torch.float32:
        return torch.matmul(a.to(torch.bfloat16), b.to(torch.bfloat16)).float()
    return torch.matmul(a, b)


# ============================================================================
# 1. Noyaux Triton SRAM-résidents (CUDA)
# ============================================================================
if TRITON_AVAILABLE:

    @triton.jit  # type: ignore[untyped-decorator]
    def _tl_dot(a, b, USE_BF16_DOT: tl.constexpr):  # type: ignore[no-untyped-def]
        if USE_BF16_DOT:
            return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), out_dtype=tl.float32)
        return tl.dot(
            a.to(tl.float32),
            b.to(tl.float32),
            input_precision="ieee",
            out_dtype=tl.float32,
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _flash_vmf_read_fwd_kernel(  # type: ignore[no-untyped-def]
        q_ptr,
        k_ptr,
        v_ptr,
        mu_ptr,
        vbar_ptr,
        log_kn_ptr,
        valid_ptr,
        lpref_ptr,
        gamma_ptr,
        kappa_ptr,
        b0_ptr,
        y_ptr,
        lse_ptr,
        n_heads,
        n_c,
        C: tl.constexpr,
        M: tl.constexpr,
        D: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        c = pid % n_c
        bh = pid // n_c
        h = bh % n_heads

        offs_i = tl.arange(0, C)
        offs_j = tl.arange(0, C)
        offs_d = tl.arange(0, D)
        offs_m = tl.arange(0, M)

        gamma_h = tl.load(gamma_ptr + h).to(tl.float32)
        kappa_h = tl.load(kappa_ptr + h).to(tl.float32)
        b0_h = tl.load(b0_ptr + h).to(tl.float32)

        blk_base = pid * (C * D)
        row_base = pid * C

        q = tl.load(q_ptr + blk_base + offs_i[:, None] * D + offs_d[None, :]).to(tl.float32)

        # État online softmax initialisé sur l'hypothèse nulle b0[h] (valeur 0, poids exp(b0-lse))
        m_i = tl.zeros([C], dtype=tl.float32) + b0_h
        l_i = tl.full([C], 1.0, dtype=tl.float32)
        acc = tl.zeros([C, D], dtype=tl.float32)

        # Passe 1 : bloc courant c (masque causal i >= j)
        k_cur = tl.load(k_ptr + blk_base + offs_j[:, None] * D + offs_d[None, :]).to(tl.float32)
        dot_cur = _tl_dot(q, tl.trans(k_cur), USE_BF16_DOT)
        causal = offs_i[:, None] >= offs_j[None, :]
        dist_cur = tl.where(causal, (offs_i[:, None] - offs_j[None, :]).to(tl.float32), 0.0)
        s_cur = tl.where(causal, kappa_h * dot_cur - gamma_h * dist_cur, -float("inf"))
        m_cur = tl.max(s_cur, axis=1)
        m_new_0 = tl.maximum(m_i, m_cur)
        alpha_0 = tl.exp(m_i - m_new_0)
        p_cur = tl.where(causal, tl.exp(s_cur - m_new_0[:, None]), 0.0)
        l_i = l_i * alpha_0 + tl.sum(p_cur, axis=1)
        v_cur = tl.load(v_ptr + blk_base + offs_j[:, None] * D + offs_d[None, :]).to(tl.float32)
        acc = acc * alpha_0[:, None] + _tl_dot(p_cur, v_cur, USE_BF16_DOT)
        m_i = m_new_0

        # Passe 2 : bloc précédent c - 1 (non masqué)
        if c >= 1:
            prev_base = (pid - 1) * (C * D)
            k_prev = tl.load(k_ptr + prev_base + offs_j[:, None] * D + offs_d[None, :]).to(
                tl.float32
            )
            dot_prev = _tl_dot(q, tl.trans(k_prev), USE_BF16_DOT)
            dist_prev = (C + offs_i[:, None] - offs_j[None, :]).to(tl.float32)
            s_prev = kappa_h * dot_prev - gamma_h * dist_prev
            m_prev = tl.max(s_prev, axis=1)
            m_new_1 = tl.maximum(m_i, m_prev)
            alpha_1 = tl.exp(m_i - m_new_1)
            p_prev = tl.exp(s_prev - m_new_1[:, None])
            l_i = l_i * alpha_1 + tl.sum(p_prev, axis=1)
            v_prev = tl.load(v_ptr + prev_base + offs_j[:, None] * D + offs_d[None, :]).to(
                tl.float32
            )
            acc = acc * alpha_1[:, None] + _tl_dot(p_prev, v_prev, USE_BF16_DOT)
            m_i = m_new_1

        # Passe 3 : slots persistants S[c - 2] (surv_log calculé à la volée en SRAM)
        if c >= 2:
            s_idx = c - 2
            n_cm = n_c - 2
            slot_bhc = bh * n_cm + s_idx
            slot_md_base = slot_bhc * (M * D)
            slot_m_base = slot_bhc * M

            valid = tl.load(valid_ptr + slot_m_base + offs_m) != 0
            mu = tl.load(mu_ptr + slot_md_base + offs_m[:, None] * D + offs_d[None, :]).to(
                tl.float32
            )
            mu = tl.where(valid[:, None], mu, 0.0)
            dot_slot = _tl_dot(q, tl.trans(mu), USE_BF16_DOT)

            log_kn = tl.load(log_kn_ptr + slot_m_base + offs_m).to(tl.float32)
            lpref_prev_end_base = ((pid - 1) * C + (C - 1)) * M
            lpref_cur_base = pid * (C * M)
            l_prev_end = tl.load(lpref_ptr + lpref_prev_end_base + offs_m).to(tl.float32)
            l_cur = tl.load(lpref_ptr + lpref_cur_base + offs_i[:, None] * M + offs_m[None, :]).to(
                tl.float32
            )

            s_slot_raw = kappa_h * dot_slot + log_kn[None, :] + l_prev_end[None, :] + l_cur
            s_slot = tl.where(valid[None, :], s_slot_raw, -float("inf"))
            m_slot = tl.max(s_slot, axis=1)
            m_new_2 = tl.maximum(m_i, m_slot)
            alpha_2 = tl.exp(m_i - m_new_2)
            p_slot = tl.where(valid[None, :], tl.exp(s_slot - m_new_2[:, None]), 0.0)
            l_i = l_i * alpha_2 + tl.sum(p_slot, axis=1)
            vbar = tl.load(vbar_ptr + slot_md_base + offs_m[:, None] * D + offs_d[None, :]).to(
                tl.float32
            )
            vbar = tl.where(valid[:, None], vbar, 0.0)
            acc = acc * alpha_2[:, None] + _tl_dot(p_slot, vbar, USE_BF16_DOT)
            m_i = m_new_2

        y = acc / l_i[:, None]
        lse = m_i + tl.log(l_i)
        tl.store(
            y_ptr + blk_base + offs_i[:, None] * D + offs_d[None, :],
            y.to(y_ptr.dtype.element_ty),
        )
        tl.store(lse_ptr + row_base + offs_i, lse)

    @triton.jit  # type: ignore[untyped-decorator]
    def _flash_vmf_read_bwd_dq_dslot_kernel(  # type: ignore[no-untyped-def]
        q_ptr,
        k_ptr,
        v_ptr,
        mu_ptr,
        vbar_ptr,
        log_kn_ptr,
        valid_ptr,
        lpref_ptr,
        gamma_ptr,
        kappa_ptr,
        b0_ptr,
        dy_ptr,
        lse_ptr,
        delta_ptr,
        dq_ptr,
        dmu_ptr,
        dvbar_ptr,
        dlog_kn_ptr,
        dlpref_ptr,
        dgamma_blk_ptr,
        dkappa_blk_ptr,
        db0_blk_ptr,
        n_heads,
        n_c,
        C: tl.constexpr,
        M: tl.constexpr,
        D: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        c = pid % n_c
        bh = pid // n_c
        h = bh % n_heads

        offs_i = tl.arange(0, C)
        offs_j = tl.arange(0, C)
        offs_d = tl.arange(0, D)
        offs_m = tl.arange(0, M)

        gamma_h = tl.load(gamma_ptr + h).to(tl.float32)
        kappa_h = tl.load(kappa_ptr + h).to(tl.float32)
        b0_h = tl.load(b0_ptr + h).to(tl.float32)

        blk_base = pid * (C * D)
        row_base = pid * C

        q = tl.load(q_ptr + blk_base + offs_i[:, None] * D + offs_d[None, :]).to(tl.float32)
        dy = tl.load(dy_ptr + blk_base + offs_i[:, None] * D + offs_d[None, :]).to(tl.float32)
        lse = tl.load(lse_ptr + row_base + offs_i).to(tl.float32)
        delta = tl.load(delta_ptr + row_base + offs_i).to(tl.float32)

        # Gradient exact de l'hypothèse nulle : dL/db0 = -sum_i exp(b0 - lse[i]) * delta[i]
        db0_val = -tl.sum(tl.exp(b0_h - lse) * delta, axis=0)
        tl.store(db0_blk_ptr + pid, db0_val)

        # Passe 1 : bloc courant c
        k_cur = tl.load(k_ptr + blk_base + offs_j[:, None] * D + offs_d[None, :]).to(tl.float32)
        dot_cur = _tl_dot(q, tl.trans(k_cur), USE_BF16_DOT)
        causal = offs_i[:, None] >= offs_j[None, :]
        dist_cur = tl.where(causal, (offs_i[:, None] - offs_j[None, :]).to(tl.float32), 0.0)
        s_cur = tl.where(causal, kappa_h * dot_cur - gamma_h * dist_cur, -float("inf"))
        p_cur = tl.where(causal, tl.exp(s_cur - lse[:, None]), 0.0)
        v_cur = tl.load(v_ptr + blk_base + offs_j[:, None] * D + offs_d[None, :]).to(tl.float32)
        dp_cur = _tl_dot(dy, tl.trans(v_cur), USE_BF16_DOT)
        ds_cur = tl.where(causal, p_cur * (dp_cur - delta[:, None]), 0.0)

        dq = kappa_h * _tl_dot(ds_cur, k_cur, USE_BF16_DOT)
        dkappa_val = tl.sum(tl.sum(ds_cur * dot_cur, axis=1), axis=0)
        dgamma_val = -tl.sum(tl.sum(ds_cur * dist_cur, axis=1), axis=0)

        # Passe 2 : bloc précédent c - 1
        if c >= 1:
            prev_base = (pid - 1) * (C * D)
            k_prev = tl.load(k_ptr + prev_base + offs_j[:, None] * D + offs_d[None, :]).to(
                tl.float32
            )
            dot_prev = _tl_dot(q, tl.trans(k_prev), USE_BF16_DOT)
            dist_prev = (C + offs_i[:, None] - offs_j[None, :]).to(tl.float32)
            s_prev = kappa_h * dot_prev - gamma_h * dist_prev
            p_prev = tl.exp(s_prev - lse[:, None])
            v_prev = tl.load(v_ptr + prev_base + offs_j[:, None] * D + offs_d[None, :]).to(
                tl.float32
            )
            dp_prev = _tl_dot(dy, tl.trans(v_prev), USE_BF16_DOT)
            ds_prev = p_prev * (dp_prev - delta[:, None])

            dq = dq + kappa_h * _tl_dot(ds_prev, k_prev, USE_BF16_DOT)
            dkappa_val = dkappa_val + tl.sum(tl.sum(ds_prev * dot_prev, axis=1), axis=0)
            dgamma_val = dgamma_val - tl.sum(tl.sum(ds_prev * dist_prev, axis=1), axis=0)

        # Passe 3 : slots persistants S[c - 2] (écriture unique par c >= 2, zéro conflit)
        lpref_cur_base = pid * (C * M)
        if c >= 2:
            s_idx = c - 2
            n_cm = n_c - 2
            slot_bhc = bh * n_cm + s_idx
            slot_md_base = slot_bhc * (M * D)
            slot_m_base = slot_bhc * M

            valid = tl.load(valid_ptr + slot_m_base + offs_m) != 0
            mu = tl.load(mu_ptr + slot_md_base + offs_m[:, None] * D + offs_d[None, :]).to(
                tl.float32
            )
            mu = tl.where(valid[:, None], mu, 0.0)
            dot_slot = _tl_dot(q, tl.trans(mu), USE_BF16_DOT)

            log_kn = tl.load(log_kn_ptr + slot_m_base + offs_m).to(tl.float32)
            lpref_prev_end_base = ((pid - 1) * C + (C - 1)) * M
            l_prev_end = tl.load(lpref_ptr + lpref_prev_end_base + offs_m).to(tl.float32)
            l_cur = tl.load(lpref_ptr + lpref_cur_base + offs_i[:, None] * M + offs_m[None, :]).to(
                tl.float32
            )

            s_slot_raw = kappa_h * dot_slot + log_kn[None, :] + l_prev_end[None, :] + l_cur
            s_slot = tl.where(valid[None, :], s_slot_raw, -float("inf"))
            p_slot = tl.where(valid[None, :], tl.exp(s_slot - lse[:, None]), 0.0)
            vbar = tl.load(vbar_ptr + slot_md_base + offs_m[:, None] * D + offs_d[None, :]).to(
                tl.float32
            )
            vbar = tl.where(valid[:, None], vbar, 0.0)
            dp_slot = _tl_dot(dy, tl.trans(vbar), USE_BF16_DOT)
            ds_slot = tl.where(valid[None, :], p_slot * (dp_slot - delta[:, None]), 0.0)

            dq = dq + kappa_h * _tl_dot(ds_slot, mu, USE_BF16_DOT)
            dkappa_val = dkappa_val + tl.sum(tl.sum(ds_slot * dot_slot, axis=1), axis=0)

            dmu = kappa_h * _tl_dot(tl.trans(ds_slot), q, USE_BF16_DOT)
            dvbar = _tl_dot(tl.trans(p_slot), dy, USE_BF16_DOT)
            dlog_kn = tl.sum(ds_slot, axis=0)

            tl.store(
                dmu_ptr + slot_md_base + offs_m[:, None] * D + offs_d[None, :],
                dmu.to(dmu_ptr.dtype.element_ty),
            )
            tl.store(
                dvbar_ptr + slot_md_base + offs_m[:, None] * D + offs_d[None, :],
                dvbar.to(dvbar_ptr.dtype.element_ty),
            )
            tl.store(dlog_kn_ptr + slot_m_base + offs_m, dlog_kn)
            tl.store(dlpref_ptr + lpref_cur_base + offs_i[:, None] * M + offs_m[None, :], ds_slot)
        else:
            tl.store(
                dlpref_ptr + lpref_cur_base + offs_i[:, None] * M + offs_m[None, :],
                tl.zeros([C, M], dtype=tl.float32),
            )

        tl.store(
            dq_ptr + blk_base + offs_i[:, None] * D + offs_d[None, :],
            dq.to(dq_ptr.dtype.element_ty),
        )
        tl.store(dkappa_blk_ptr + pid, dkappa_val)
        tl.store(dgamma_blk_ptr + pid, dgamma_val)

    @triton.jit  # type: ignore[untyped-decorator]
    def _flash_vmf_read_bwd_dkv_kernel(  # type: ignore[no-untyped-def]
        q_ptr,
        k_ptr,
        v_ptr,
        dy_ptr,
        lse_ptr,
        delta_ptr,
        gamma_ptr,
        kappa_ptr,
        dk_ptr,
        dv_ptr,
        n_heads,
        n_c,
        C: tl.constexpr,
        D: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        c = pid % n_c
        bh = pid // n_c
        h = bh % n_heads

        offs_i = tl.arange(0, C)
        offs_j = tl.arange(0, C)
        offs_d = tl.arange(0, D)

        gamma_h = tl.load(gamma_ptr + h).to(tl.float32)
        kappa_h = tl.load(kappa_ptr + h).to(tl.float32)

        blk_base = pid * (C * D)
        row_base = pid * C

        k_cur = tl.load(k_ptr + blk_base + offs_j[:, None] * D + offs_d[None, :]).to(tl.float32)
        v_cur = tl.load(v_ptr + blk_base + offs_j[:, None] * D + offs_d[None, :]).to(tl.float32)

        # Contribution locale : bloc c lisant bloc c (causal i >= j)
        q_cur = tl.load(q_ptr + blk_base + offs_i[:, None] * D + offs_d[None, :]).to(tl.float32)
        dy_cur = tl.load(dy_ptr + blk_base + offs_i[:, None] * D + offs_d[None, :]).to(tl.float32)
        lse_cur = tl.load(lse_ptr + row_base + offs_i).to(tl.float32)
        delta_cur = tl.load(delta_ptr + row_base + offs_i).to(tl.float32)

        dot_cur = _tl_dot(q_cur, tl.trans(k_cur), USE_BF16_DOT)
        causal = offs_i[:, None] >= offs_j[None, :]
        dist_cur = tl.where(causal, (offs_i[:, None] - offs_j[None, :]).to(tl.float32), 0.0)
        s_cur = tl.where(causal, kappa_h * dot_cur - gamma_h * dist_cur, -float("inf"))
        p_cur = tl.where(causal, tl.exp(s_cur - lse_cur[:, None]), 0.0)
        dp_cur = _tl_dot(dy_cur, tl.trans(v_cur), USE_BF16_DOT)
        ds_cur = tl.where(causal, p_cur * (dp_cur - delta_cur[:, None]), 0.0)

        dv = _tl_dot(tl.trans(p_cur), dy_cur, USE_BF16_DOT)
        dk = kappa_h * _tl_dot(tl.trans(ds_cur), q_cur, USE_BF16_DOT)

        # Contribution suivante : bloc c + 1 lisant bloc c comme prev (non masqué)
        if c + 1 < n_c:
            next_blk_base = (pid + 1) * (C * D)
            next_row_base = (pid + 1) * C
            q_next = tl.load(q_ptr + next_blk_base + offs_i[:, None] * D + offs_d[None, :]).to(
                tl.float32
            )
            dy_next = tl.load(dy_ptr + next_blk_base + offs_i[:, None] * D + offs_d[None, :]).to(
                tl.float32
            )
            lse_next = tl.load(lse_ptr + next_row_base + offs_i).to(tl.float32)
            delta_next = tl.load(delta_ptr + next_row_base + offs_i).to(tl.float32)

            dot_next = _tl_dot(q_next, tl.trans(k_cur), USE_BF16_DOT)
            dist_next = (C + offs_i[:, None] - offs_j[None, :]).to(tl.float32)
            s_next = kappa_h * dot_next - gamma_h * dist_next
            p_next = tl.exp(s_next - lse_next[:, None])
            dp_next = _tl_dot(dy_next, tl.trans(v_cur), USE_BF16_DOT)
            ds_next = p_next * (dp_next - delta_next[:, None])

            dv = dv + _tl_dot(tl.trans(p_next), dy_next, USE_BF16_DOT)
            dk = dk + kappa_h * _tl_dot(tl.trans(ds_next), q_next, USE_BF16_DOT)

        tl.store(
            dk_ptr + blk_base + offs_j[:, None] * D + offs_d[None, :],
            dk.to(dk_ptr.dtype.element_ty),
        )
        tl.store(
            dv_ptr + blk_base + offs_j[:, None] * D + offs_d[None, :],
            dv.to(dv_ptr.dtype.element_ty),
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _fused_vmf_write_prep_fwd_kernel(  # type: ignore[no-untyped-def]
        la_ptr,
        w_ptr,
        lpref_ptr,
        atot_ptr,
        wdec_t_ptr,
        C: tl.constexpr,
        M: tl.constexpr,
        C_PAD: tl.constexpr,
        M_PAD: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        base_cm = pid * (C * M)
        base_m = pid * M

        offs_i = tl.arange(0, C_PAD)
        offs_m = tl.arange(0, M_PAD)
        mask_cm = (offs_i[:, None] < C) & (offs_m[None, :] < M)
        mask_mc = (offs_m[:, None] < M) & (offs_i[None, :] < C)

        la = tl.load(
            la_ptr + base_cm + offs_i[:, None] * M + offs_m[None, :],
            mask=mask_cm,
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            w_ptr + base_cm + offs_i[:, None] * M + offs_m[None, :],
            mask=mask_cm,
            other=0.0,
        ).to(tl.float32)

        l_pref = tl.cumsum(la, axis=0)
        tl.store(
            lpref_ptr + base_cm + offs_i[:, None] * M + offs_m[None, :],
            l_pref,
            mask=mask_cm,
        )

        a_tot = tl.exp(tl.sum(la, axis=0))
        tl.store(atot_ptr + base_m + offs_m, a_tot, mask=offs_m < M)

        mask_next = ((offs_i[:, None] + 1) < C) & (offs_m[None, :] < M)
        la_next = tl.load(
            la_ptr + base_cm + (offs_i[:, None] + 1) * M + offs_m[None, :],
            mask=mask_next,
            other=0.0,
        ).to(tl.float32)
        l_suff = tl.cumsum(la_next, axis=0, reverse=True)
        w_dec_t = tl.trans(tl.exp(l_suff) * w)
        tl.store(
            wdec_t_ptr + base_cm + offs_m[:, None] * C + offs_i[None, :],
            w_dec_t,
            mask=mask_mc,
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _fused_vmf_write_prep_bwd_kernel(  # type: ignore[no-untyped-def]
        la_ptr,
        atot_ptr,
        wdec_t_ptr,
        glpref_ptr,
        gatot_ptr,
        gwdec_t_ptr,
        gla_ptr,
        gw_ptr,
        C: tl.constexpr,
        M: tl.constexpr,
        C_PAD: tl.constexpr,
        M_PAD: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        base_cm = pid * (C * M)
        base_m = pid * M

        offs_i = tl.arange(0, C_PAD)
        offs_m = tl.arange(0, M_PAD)
        mask_cm = (offs_i[:, None] < C) & (offs_m[None, :] < M)
        mask_mc = (offs_m[:, None] < M) & (offs_i[None, :] < C)

        mask_next = ((offs_i[:, None] + 1) < C) & (offs_m[None, :] < M)
        la_next = tl.load(
            la_ptr + base_cm + (offs_i[:, None] + 1) * M + offs_m[None, :],
            mask=mask_next,
            other=0.0,
        ).to(tl.float32)
        e_suff = tl.exp(tl.cumsum(la_next, axis=0, reverse=True))

        gwdec_t = tl.load(
            gwdec_t_ptr + base_cm + offs_m[:, None] * C + offs_i[None, :],
            mask=mask_mc,
            other=0.0,
        ).to(tl.float32)
        gw = tl.trans(gwdec_t) * e_suff
        tl.store(gw_ptr + base_cm + offs_i[:, None] * M + offs_m[None, :], gw, mask=mask_cm)

        glpref = tl.load(
            glpref_ptr + base_cm + offs_i[:, None] * M + offs_m[None, :],
            mask=mask_cm,
            other=0.0,
        ).to(tl.float32)
        gla_pref = tl.cumsum(glpref, axis=0, reverse=True)

        atot = tl.load(atot_ptr + base_m + offs_m, mask=offs_m < M, other=0.0).to(tl.float32)
        gatot = tl.load(gatot_ptr + base_m + offs_m, mask=offs_m < M, other=0.0).to(tl.float32)
        gla_atot = (gatot * atot)[None, :]

        mask_prev_mc = (offs_m[:, None] < M) & (offs_i[None, :] > 0) & (offs_i[None, :] < C)
        gw_prev_t = tl.load(
            gwdec_t_ptr + base_cm + offs_m[:, None] * C + (offs_i[None, :] - 1),
            mask=mask_prev_mc,
            other=0.0,
        ).to(tl.float32)
        wd_prev_t = tl.load(
            wdec_t_ptr + base_cm + offs_m[:, None] * C + (offs_i[None, :] - 1),
            mask=mask_prev_mc,
            other=0.0,
        ).to(tl.float32)
        gla_suff = tl.cumsum(tl.trans(gw_prev_t * wd_prev_t), axis=0)

        gla = gla_pref + gla_atot + gla_suff
        tl.store(gla_ptr + base_cm + offs_i[:, None] * M + offs_m[None, :], gla, mask=mask_cm)


# ============================================================================
# 2. Implémentations dispatch + repli PyTorch analytique exact (Éq. (2))
# ============================================================================
def _validate_read_inputs(
    q_blk: Tensor,
    k_blk: Tensor,
    v_blk: Tensor,
    mu_m: Tensor,
    v_bar_m: Tensor,
    log_k_norm: Tensor,
    slot_valid: Tensor,
    l_pref: Tensor,
    gamma: Tensor,
    kappa_attn: Tensor,
    b0: Tensor,
) -> tuple[int, int, int, int, int, int]:
    """Valide les formes des tenseurs d'entrée de `flash_vmf_monoid_read`."""
    if q_blk.ndim != 5:
        raise ValueError(f"Attendu q_blk 5D [B, H, N_c, C, D], reçu {tuple(q_blk.shape)}")
    bsz, n_heads, n_c, c_sz, d_s = q_blk.shape
    if k_blk.shape != q_blk.shape or v_blk.shape != q_blk.shape:
        raise ValueError(
            f"k_blk {tuple(k_blk.shape)} et v_blk {tuple(v_blk.shape)} doivent égaler "
            f"q_blk {tuple(q_blk.shape)}"
        )
    if l_pref.ndim != 5 or l_pref.shape[:4] != (bsz, n_heads, n_c, c_sz):
        raise ValueError(
            f"Attendu l_pref [B, H, N_c, C, M] compatible avec {tuple(q_blk.shape[:4])}, "
            f"reçu {tuple(l_pref.shape)}"
        )
    n_slots = int(l_pref.shape[4])
    n_cm = max(0, n_c - 2)
    if mu_m.shape != (bsz, n_heads, n_cm, n_slots, d_s):
        raise ValueError(
            f"Attendu mu_m {(bsz, n_heads, n_cm, n_slots, d_s)}, reçu {tuple(mu_m.shape)}"
        )
    if v_bar_m.shape != (bsz, n_heads, n_cm, n_slots, d_s):
        raise ValueError(
            f"Attendu v_bar_m {(bsz, n_heads, n_cm, n_slots, d_s)}, reçu {tuple(v_bar_m.shape)}"
        )
    if log_k_norm.shape != (bsz, n_heads, n_cm, n_slots):
        raise ValueError(
            f"Attendu log_k_norm {(bsz, n_heads, n_cm, n_slots)}, reçu {tuple(log_k_norm.shape)}"
        )
    if slot_valid.shape != (bsz, n_heads, n_cm, n_slots):
        raise ValueError(
            f"Attendu slot_valid {(bsz, n_heads, n_cm, n_slots)}, reçu {tuple(slot_valid.shape)}"
        )
    for name, vec in (("gamma", gamma), ("kappa_attn", kappa_attn), ("b0", b0)):
        if vec.shape != (n_heads,):
            raise ValueError(f"Attendu {name} {(n_heads,)}, reçu {tuple(vec.shape)}")
    return bsz, n_heads, n_c, c_sz, n_slots, d_s


def _can_use_triton_read(
    q_blk: Tensor,
    all_tensors: tuple[Tensor, ...],
    diff_tensors: tuple[Tensor, ...],
    wd: torch.dtype,
    c_sz: int,
    n_slots: int,
    d_s: int,
    use_triton: bool,
) -> bool:
    """Indique si la passe CUDA Triton de lecture Éq. (2) peut s'exécuter."""
    dev = q_blk.device
    return bool(
        use_triton
        and TRITON_AVAILABLE
        and q_blk.is_cuda
        and wd == torch.float32
        and c_sz in _TRITON_READ_DIMS
        and n_slots in _TRITON_READ_DIMS
        and d_s in _TRITON_READ_DIMS
        and all(t.device == dev for t in all_tensors)
        and all(t.dtype != torch.float64 for t in diff_tensors)
    )


def _flash_vmf_read_fwd_ref(
    q_blk: Tensor,
    k_blk: Tensor,
    v_blk: Tensor,
    mu_m: Tensor,
    v_bar_m: Tensor,
    log_k_norm: Tensor,
    slot_valid: Tensor,
    l_pref: Tensor,
    gamma: Tensor,
    kappa_attn: Tensor,
    b0: Tensor,
    use_bf16_dot: bool,
) -> tuple[Tensor, Tensor]:
    """Forward online softmax de référence exacte pour `flash_vmf_monoid_read`."""
    bsz, n_heads, n_c, c_sz, d_s = q_blk.shape
    wd = q_blk.dtype
    dev = q_blk.device
    if bsz == 0 or n_heads == 0 or n_c == 0 or c_sz == 0:
        return (
            torch.empty((bsz, n_heads, n_c, c_sz, d_s), device=dev, dtype=wd),
            torch.empty((bsz, n_heads, n_c, c_sz), device=dev, dtype=wd),
        )

    idx = torch.arange(c_sz, device=dev, dtype=wd)
    causal = idx.unsqueeze(1) >= idx.unsqueeze(0)
    dist_cur = torch.where(
        causal,
        idx.unsqueeze(1) - idx.unsqueeze(0),
        torch.zeros((c_sz, c_sz), device=dev, dtype=wd),
    )
    kappa_5 = kappa_attn[None, :, None, None, None]
    gamma_5 = gamma[None, :, None, None, None]

    # Initialisation sur l'hypothèse nulle b0[h] (valeur 0, poids unitaire exp(b0 - b0) = 1)
    m_i = b0[None, :, None, None].expand(bsz, n_heads, n_c, c_sz).clone()
    l_i = torch.ones((bsz, n_heads, n_c, c_sz), device=dev, dtype=wd)
    acc = torch.zeros((bsz, n_heads, n_c, c_sz, d_s), device=dev, dtype=wd)

    # Passe 1 : bloc courant c (causal)
    dot_cur = _ref_dot(q_blk, k_blk.transpose(-1, -2), use_bf16_dot)
    s_cur = torch.where(
        causal[None, None, None],
        kappa_5 * dot_cur - gamma_5 * dist_cur[None, None, None],
        -math.inf,
    )
    m_cur = s_cur.max(dim=-1).values
    m_new = torch.maximum(m_i, m_cur)
    alpha = torch.exp(m_i - m_new)
    p_cur = torch.where(
        causal[None, None, None],
        torch.exp(s_cur - m_new.unsqueeze(-1)),
        torch.zeros_like(s_cur),
    )
    l_i = l_i * alpha + p_cur.sum(dim=-1)
    acc = acc * alpha.unsqueeze(-1) + _ref_dot(p_cur, v_blk, use_bf16_dot)
    m_i = m_new

    # Passe 2 : bloc précédent c - 1
    if n_c >= 2:
        dist_prev = float(c_sz) + idx.unsqueeze(1) - idx.unsqueeze(0)
        dot_prev = _ref_dot(q_blk[:, :, 1:], k_blk[:, :, :-1].transpose(-1, -2), use_bf16_dot)
        s_prev = kappa_5 * dot_prev - gamma_5 * dist_prev[None, None, None]
        m_prev = s_prev.max(dim=-1).values
        m_old_1 = m_i[:, :, 1:]
        m_new_1 = torch.maximum(m_old_1, m_prev)
        alpha_1 = torch.exp(m_old_1 - m_new_1)
        p_prev = torch.exp(s_prev - m_new_1.unsqueeze(-1))
        l_1 = l_i[:, :, 1:] * alpha_1 + p_prev.sum(dim=-1)
        acc_1 = acc[:, :, 1:] * alpha_1.unsqueeze(-1) + _ref_dot(
            p_prev, v_blk[:, :, :-1], use_bf16_dot
        )
        m_i = torch.cat([m_i[:, :, :1], m_new_1], dim=2)
        l_i = torch.cat([l_i[:, :, :1], l_1], dim=2)
        acc = torch.cat([acc[:, :, :1], acc_1], dim=2)

    # Passe 3 : slots persistants S[c - 2]
    if n_c >= 3:
        dot_slot = _ref_dot(q_blk[:, :, 2:], mu_m.transpose(-1, -2), use_bf16_dot)
        surv_log = l_pref[:, :, 1:-1, -1:, :] + l_pref[:, :, 2:, :, :]
        s_slot_raw = kappa_5 * dot_slot + log_k_norm.unsqueeze(3) + surv_log
        valid_5 = slot_valid.bool().unsqueeze(3)
        s_slot = torch.where(valid_5, s_slot_raw, -math.inf)
        m_slot = s_slot.max(dim=-1).values
        m_old_2 = m_i[:, :, 2:]
        m_new_2 = torch.maximum(m_old_2, m_slot)
        alpha_2 = torch.exp(m_old_2 - m_new_2)
        p_slot = torch.where(
            valid_5,
            torch.exp(s_slot - m_new_2.unsqueeze(-1)),
            torch.zeros_like(s_slot),
        )
        l_2 = l_i[:, :, 2:] * alpha_2 + p_slot.sum(dim=-1)
        acc_2 = acc[:, :, 2:] * alpha_2.unsqueeze(-1) + _ref_dot(p_slot, v_bar_m, use_bf16_dot)
        m_i = torch.cat([m_i[:, :, :2], m_new_2], dim=2)
        l_i = torch.cat([l_i[:, :, :2], l_2], dim=2)
        acc = torch.cat([acc[:, :, :2], acc_2], dim=2)

    y = acc / l_i.unsqueeze(-1)
    lse = m_i + torch.log(l_i)
    return y, lse


def _flash_vmf_read_bwd_ref(
    q_blk: Tensor,
    k_blk: Tensor,
    v_blk: Tensor,
    mu_m: Tensor,
    v_bar_m: Tensor,
    log_k_norm: Tensor,
    slot_valid: Tensor,
    l_pref: Tensor,
    gamma: Tensor,
    kappa_attn: Tensor,
    b0: Tensor,
    y_blk: Tensor,
    lse: Tensor,
    grad_y: Tensor,
    use_bf16_dot: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Backward analytique exact de référence (algébriquement identique aux noyaux Triton)."""
    bsz, n_heads, n_c, c_sz, _ = q_blk.shape
    wd = q_blk.dtype
    dev = q_blk.device
    if bsz == 0 or n_heads == 0 or n_c == 0 or c_sz == 0:
        return (
            torch.zeros_like(q_blk),
            torch.zeros_like(k_blk),
            torch.zeros_like(v_blk),
            torch.zeros_like(mu_m),
            torch.zeros_like(v_bar_m),
            torch.zeros_like(log_k_norm),
            torch.zeros_like(l_pref),
            torch.zeros_like(gamma),
            torch.zeros_like(kappa_attn),
            torch.zeros_like(b0),
        )

    idx = torch.arange(c_sz, device=dev, dtype=wd)
    causal = idx.unsqueeze(1) >= idx.unsqueeze(0)
    dist_cur = torch.where(
        causal,
        idx.unsqueeze(1) - idx.unsqueeze(0),
        torch.zeros((c_sz, c_sz), device=dev, dtype=wd),
    )
    kappa_5 = kappa_attn[None, :, None, None, None]
    gamma_5 = gamma[None, :, None, None, None]

    delta = (grad_y * y_blk).sum(dim=-1)  # [B, H, N_c, C]
    db0 = -(torch.exp(b0[None, :, None, None] - lse) * delta).sum(dim=(0, 2, 3))

    # Passe 1 : bloc courant c
    dot_cur = _ref_dot(q_blk, k_blk.transpose(-1, -2), use_bf16_dot)
    s_cur = torch.where(
        causal[None, None, None],
        kappa_5 * dot_cur - gamma_5 * dist_cur[None, None, None],
        -math.inf,
    )
    p_cur = torch.where(
        causal[None, None, None],
        torch.exp(s_cur - lse.unsqueeze(-1)),
        torch.zeros_like(s_cur),
    )
    dp_cur = _ref_dot(grad_y, v_blk.transpose(-1, -2), use_bf16_dot)
    ds_cur = torch.where(
        causal[None, None, None],
        p_cur * (dp_cur - delta.unsqueeze(-1)),
        torch.zeros_like(p_cur),
    )

    dq = kappa_5 * _ref_dot(ds_cur, k_blk, use_bf16_dot)
    dk = kappa_5 * _ref_dot(ds_cur.transpose(-1, -2), q_blk, use_bf16_dot)
    dv = _ref_dot(p_cur.transpose(-1, -2), grad_y, use_bf16_dot)
    dkappa = (ds_cur * dot_cur).sum(dim=(0, 2, 3, 4))
    dgamma = -(ds_cur * dist_cur[None, None, None]).sum(dim=(0, 2, 3, 4))

    # Passe 2 : bloc précédent c - 1
    if n_c >= 2:
        dist_prev = float(c_sz) + idx.unsqueeze(1) - idx.unsqueeze(0)
        dot_prev = _ref_dot(q_blk[:, :, 1:], k_blk[:, :, :-1].transpose(-1, -2), use_bf16_dot)
        s_prev = kappa_5 * dot_prev - gamma_5 * dist_prev[None, None, None]
        p_prev = torch.exp(s_prev - lse[:, :, 1:].unsqueeze(-1))
        dp_prev = _ref_dot(grad_y[:, :, 1:], v_blk[:, :, :-1].transpose(-1, -2), use_bf16_dot)
        ds_prev = p_prev * (dp_prev - delta[:, :, 1:].unsqueeze(-1))

        dq[:, :, 1:] = dq[:, :, 1:] + kappa_5 * _ref_dot(ds_prev, k_blk[:, :, :-1], use_bf16_dot)
        dk[:, :, :-1] = dk[:, :, :-1] + kappa_5 * _ref_dot(
            ds_prev.transpose(-1, -2), q_blk[:, :, 1:], use_bf16_dot
        )
        dv[:, :, :-1] = dv[:, :, :-1] + _ref_dot(
            p_prev.transpose(-1, -2), grad_y[:, :, 1:], use_bf16_dot
        )
        dkappa = dkappa + (ds_prev * dot_prev).sum(dim=(0, 2, 3, 4))
        dgamma = dgamma - (ds_prev * dist_prev[None, None, None]).sum(dim=(0, 2, 3, 4))

    # Passe 3 : slots persistants S[c - 2]
    dl_pref = torch.zeros_like(l_pref)
    if n_c >= 3:
        dot_slot = _ref_dot(q_blk[:, :, 2:], mu_m.transpose(-1, -2), use_bf16_dot)
        surv_log = l_pref[:, :, 1:-1, -1:, :] + l_pref[:, :, 2:, :, :]
        s_slot_raw = kappa_5 * dot_slot + log_k_norm.unsqueeze(3) + surv_log
        valid_5 = slot_valid.bool().unsqueeze(3)
        s_slot = torch.where(valid_5, s_slot_raw, -math.inf)
        p_slot = torch.where(
            valid_5,
            torch.exp(s_slot - lse[:, :, 2:].unsqueeze(-1)),
            torch.zeros_like(s_slot),
        )
        dp_slot = _ref_dot(grad_y[:, :, 2:], v_bar_m.transpose(-1, -2), use_bf16_dot)
        ds_slot = torch.where(
            valid_5,
            p_slot * (dp_slot - delta[:, :, 2:].unsqueeze(-1)),
            torch.zeros_like(p_slot),
        )

        dq[:, :, 2:] = dq[:, :, 2:] + kappa_5 * _ref_dot(ds_slot, mu_m, use_bf16_dot)
        dkappa = dkappa + (ds_slot * dot_slot).sum(dim=(0, 2, 3, 4))
        dmu_m = kappa_5 * _ref_dot(ds_slot.transpose(-1, -2), q_blk[:, :, 2:], use_bf16_dot)
        dv_bar_m = _ref_dot(p_slot.transpose(-1, -2), grad_y[:, :, 2:], use_bf16_dot)
        dlog_k_norm = ds_slot.sum(dim=3)

        dl_pref[:, :, 2:, :, :] = ds_slot
        dl_pref[:, :, 1:-1, -1, :] = dl_pref[:, :, 1:-1, -1, :] + dlog_k_norm
    else:
        dmu_m = torch.zeros_like(mu_m)
        dv_bar_m = torch.zeros_like(v_bar_m)
        dlog_k_norm = torch.zeros_like(log_k_norm)

    return dq, dk, dv, dmu_m, dv_bar_m, dlog_k_norm, dl_pref, dgamma, dkappa, db0


def _flash_vmf_read_fwd_dispatch(
    q_blk: Tensor,
    k_blk: Tensor,
    v_blk: Tensor,
    mu_m: Tensor,
    v_bar_m: Tensor,
    log_k_norm: Tensor,
    slot_valid: Tensor,
    l_pref: Tensor,
    gamma: Tensor,
    kappa_attn: Tensor,
    b0: Tensor,
    *,
    use_triton: bool,
    use_bf16_dot: bool,
) -> tuple[Tensor, Tensor]:
    """Dispatch forward Triton SRAM vs repli PyTorch exact."""
    bsz, n_heads, n_c, c_sz, n_slots, d_s = _validate_read_inputs(
        q_blk, k_blk, v_blk, mu_m, v_bar_m, log_k_norm, slot_valid, l_pref, gamma, kappa_attn, b0
    )
    wd = _work_dtype(q_blk)
    n_grid = bsz * n_heads * n_c

    all_in = (
        q_blk,
        k_blk,
        v_blk,
        mu_m,
        v_bar_m,
        log_k_norm,
        slot_valid,
        l_pref,
        gamma,
        kappa_attn,
        b0,
    )
    diff_in = (q_blk, k_blk, v_blk, mu_m, v_bar_m, log_k_norm, l_pref, gamma, kappa_attn, b0)

    if n_grid > 0 and _can_use_triton_read(
        q_blk, all_in, diff_in, wd, c_sz, n_slots, d_s, use_triton
    ):
        q_c = q_blk.contiguous()
        k_c = k_blk.contiguous()
        v_c = v_blk.contiguous()
        mu_c = mu_m.contiguous()
        vbar_c = v_bar_m.contiguous()
        log_kn_c = log_k_norm.to(torch.float32).contiguous()
        valid_u8 = slot_valid.bool().to(torch.uint8).contiguous()
        lpref_c = l_pref.to(torch.float32).contiguous()
        gamma_c = gamma.to(torch.float32).contiguous()
        kappa_c = kappa_attn.to(torch.float32).contiguous()
        b0_c = b0.to(torch.float32).contiguous()

        # Pointeurs non nuls de même dtype garantis si N_c < 3 (branche c >= 2 jamais exécutée)
        mu_arg = mu_c if n_c >= 3 else torch.empty((1,), device=q_c.device, dtype=mu_c.dtype)
        vbar_arg = vbar_c if n_c >= 3 else torch.empty((1,), device=q_c.device, dtype=vbar_c.dtype)
        log_kn_arg = (
            log_kn_c if n_c >= 3 else torch.empty((1,), device=q_c.device, dtype=torch.float32)
        )
        valid_arg = (
            valid_u8 if n_c >= 3 else torch.empty((1,), device=q_c.device, dtype=torch.uint8)
        )

        y_out = torch.empty_like(q_c)
        lse_out = torch.empty((bsz, n_heads, n_c, c_sz), device=q_c.device, dtype=torch.float32)
        fwd_warps = 8 if max(c_sz, n_slots, d_s) >= 64 else 4

        _flash_vmf_read_fwd_kernel[(n_grid,)](
            q_c,
            k_c,
            v_c,
            mu_arg,
            vbar_arg,
            log_kn_arg,
            valid_arg,
            lpref_c,
            gamma_c,
            kappa_c,
            b0_c,
            y_out,
            lse_out,
            n_heads,
            n_c,
            C=c_sz,
            M=n_slots,
            D=d_s,
            USE_BF16_DOT=use_bf16_dot,
            num_warps=fwd_warps,
        )
        return y_out, lse_out

    y_ref, lse_ref = _flash_vmf_read_fwd_ref(
        q_blk.to(wd),
        k_blk.to(wd),
        v_blk.to(wd),
        mu_m.to(wd),
        v_bar_m.to(wd),
        log_k_norm.to(wd),
        slot_valid,
        l_pref.to(wd),
        gamma.to(wd),
        kappa_attn.to(wd),
        b0.to(wd),
        use_bf16_dot=use_bf16_dot,
    )
    return y_ref.to(q_blk.dtype), lse_ref


def _flash_vmf_read_bwd_dispatch(
    q_blk: Tensor,
    k_blk: Tensor,
    v_blk: Tensor,
    mu_m: Tensor,
    v_bar_m: Tensor,
    log_k_norm: Tensor,
    slot_valid: Tensor,
    l_pref: Tensor,
    gamma: Tensor,
    kappa_attn: Tensor,
    b0: Tensor,
    y_blk: Tensor,
    lse: Tensor,
    grad_y: Tensor,
    *,
    use_triton: bool,
    use_bf16_dot: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Dispatch backward Triton sans `atomic_add` vs repli PyTorch analytique exact."""
    bsz, n_heads, n_c, c_sz, d_s = q_blk.shape
    n_slots = int(l_pref.shape[4])
    wd = _work_dtype(q_blk)
    n_grid = bsz * n_heads * n_c

    all_in = (
        q_blk,
        k_blk,
        v_blk,
        mu_m,
        v_bar_m,
        log_k_norm,
        slot_valid,
        l_pref,
        gamma,
        kappa_attn,
        b0,
        y_blk,
        lse,
        grad_y,
    )
    diff_in = (
        q_blk,
        k_blk,
        v_blk,
        mu_m,
        v_bar_m,
        log_k_norm,
        l_pref,
        gamma,
        kappa_attn,
        b0,
        y_blk,
        lse,
        grad_y,
    )

    if n_grid > 0 and _can_use_triton_read(
        q_blk, all_in, diff_in, wd, c_sz, n_slots, d_s, use_triton
    ):
        q_c = q_blk.contiguous()
        k_c = k_blk.contiguous()
        v_c = v_blk.contiguous()
        mu_c = mu_m.contiguous()
        vbar_c = v_bar_m.contiguous()
        log_kn_c = log_k_norm.to(torch.float32).contiguous()
        valid_u8 = slot_valid.bool().to(torch.uint8).contiguous()
        lpref_c = l_pref.to(torch.float32).contiguous()
        gamma_c = gamma.to(torch.float32).contiguous()
        kappa_c = kappa_attn.to(torch.float32).contiguous()
        b0_c = b0.to(torch.float32).contiguous()
        y_c = y_blk.contiguous()
        lse_c = lse.to(torch.float32).contiguous()
        dy_c = grad_y.contiguous()

        delta = (dy_c.float() * y_c.float()).sum(dim=-1).contiguous()

        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)
        dmu = torch.empty_like(mu_c)
        dvbar = torch.empty_like(vbar_c)
        dlog_kn = torch.empty_like(log_kn_c)
        dlpref = torch.empty_like(lpref_c)
        dgamma_blk = torch.empty((n_grid,), device=q_c.device, dtype=torch.float32)
        dkappa_blk = torch.empty((n_grid,), device=q_c.device, dtype=torch.float32)
        db0_blk = torch.empty((n_grid,), device=q_c.device, dtype=torch.float32)

        mu_arg = mu_c if n_c >= 3 else torch.empty((1,), device=q_c.device, dtype=mu_c.dtype)
        vbar_arg = vbar_c if n_c >= 3 else torch.empty((1,), device=q_c.device, dtype=vbar_c.dtype)
        log_kn_arg = (
            log_kn_c if n_c >= 3 else torch.empty((1,), device=q_c.device, dtype=torch.float32)
        )
        valid_arg = (
            valid_u8 if n_c >= 3 else torch.empty((1,), device=q_c.device, dtype=torch.uint8)
        )
        dmu_arg = dmu if n_c >= 3 else torch.empty((1,), device=q_c.device, dtype=dmu.dtype)
        dvbar_arg = dvbar if n_c >= 3 else torch.empty((1,), device=q_c.device, dtype=dvbar.dtype)
        dlog_kn_arg = (
            dlog_kn if n_c >= 3 else torch.empty((1,), device=q_c.device, dtype=torch.float32)
        )

        bwd_warps = 8 if max(c_sz, n_slots, d_s) >= 64 else 4

        _flash_vmf_read_bwd_dq_dslot_kernel[(n_grid,)](
            q_c,
            k_c,
            v_c,
            mu_arg,
            vbar_arg,
            log_kn_arg,
            valid_arg,
            lpref_c,
            gamma_c,
            kappa_c,
            b0_c,
            dy_c,
            lse_c,
            delta,
            dq,
            dmu_arg,
            dvbar_arg,
            dlog_kn_arg,
            dlpref,
            dgamma_blk,
            dkappa_blk,
            db0_blk,
            n_heads,
            n_c,
            C=c_sz,
            M=n_slots,
            D=d_s,
            USE_BF16_DOT=use_bf16_dot,
            num_warps=bwd_warps,
        )

        if n_c >= 3:
            dlpref[:, :, 1:-1, -1, :] += dlog_kn

        _flash_vmf_read_bwd_dkv_kernel[(n_grid,)](
            q_c,
            k_c,
            v_c,
            dy_c,
            lse_c,
            delta,
            gamma_c,
            kappa_c,
            dk,
            dv,
            n_heads,
            n_c,
            C=c_sz,
            D=d_s,
            USE_BF16_DOT=use_bf16_dot,
            num_warps=bwd_warps,
        )

        dgamma = dgamma_blk.view(bsz, n_heads, n_c).sum(dim=(0, 2))
        dkappa = dkappa_blk.view(bsz, n_heads, n_c).sum(dim=(0, 2))
        db0 = db0_blk.view(bsz, n_heads, n_c).sum(dim=(0, 2))
        return (
            dq.to(q_blk.dtype),
            dk.to(k_blk.dtype),
            dv.to(v_blk.dtype),
            dmu.to(mu_m.dtype),
            dvbar.to(v_bar_m.dtype),
            dlog_kn.to(log_k_norm.dtype),
            dlpref.to(l_pref.dtype),
            dgamma.to(gamma.dtype),
            dkappa.to(kappa_attn.dtype),
            db0.to(b0.dtype),
        )

    dq_r, dk_r, dv_r, dmu_r, dvbar_r, dlog_kn_r, dlpref_r, dgamma_r, dkappa_r, db0_r = (
        _flash_vmf_read_bwd_ref(
            q_blk.to(wd),
            k_blk.to(wd),
            v_blk.to(wd),
            mu_m.to(wd),
            v_bar_m.to(wd),
            log_k_norm.to(wd),
            slot_valid,
            l_pref.to(wd),
            gamma.to(wd),
            kappa_attn.to(wd),
            b0.to(wd),
            y_blk.to(wd),
            lse.to(wd),
            grad_y.to(wd),
            use_bf16_dot=use_bf16_dot,
        )
    )
    return (
        dq_r.to(q_blk.dtype),
        dk_r.to(k_blk.dtype),
        dv_r.to(v_blk.dtype),
        dmu_r.to(mu_m.dtype),
        dvbar_r.to(v_bar_m.dtype),
        dlog_kn_r.to(log_k_norm.dtype),
        dlpref_r.to(l_pref.dtype),
        dgamma_r.to(gamma.dtype),
        dkappa_r.to(kappa_attn.dtype),
        db0_r.to(b0.dtype),
    )


class FlashVMFMonoidReadFn(torch.autograd.Function):
    """Fonction autograd SRAM-résidente pour la lecture Éq. (2) de `SphericalVMFMonoidLayer`.

    Ne sauvegarde aucun tenseur `[C, C]` ou `[C, M]` (ni `surv_log`) : uniquement les entrées
    déjà présentes + `(y_blk, lse)` pour un backward analytique exact sans `atomic_add`.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        q_blk: Tensor,
        k_blk: Tensor,
        v_blk: Tensor,
        mu_m: Tensor,
        v_bar_m: Tensor,
        log_k_norm: Tensor,
        slot_valid: Tensor,
        l_pref: Tensor,
        gamma: Tensor,
        kappa_attn: Tensor,
        b0: Tensor,
        use_triton: bool = True,
        use_bf16_dot: bool = False,
    ) -> Tensor:
        with torch.amp.autocast(device_type=q_blk.device.type, enabled=False):
            y_blk, lse = _flash_vmf_read_fwd_dispatch(
                q_blk,
                k_blk,
                v_blk,
                mu_m,
                v_bar_m,
                log_k_norm,
                slot_valid,
                l_pref,
                gamma,
                kappa_attn,
                b0,
                use_triton=use_triton,
                use_bf16_dot=use_bf16_dot,
            )
        ctx.save_for_backward(
            q_blk,
            k_blk,
            v_blk,
            mu_m,
            v_bar_m,
            log_k_norm,
            slot_valid,
            l_pref,
            gamma,
            kappa_attn,
            b0,
            y_blk,
            lse,
        )
        ctx.use_triton = bool(use_triton)  # type: ignore[attr-defined]
        ctx.use_bf16_dot = bool(use_bf16_dot)  # type: ignore[attr-defined]
        return y_blk

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_y: Tensor,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        None,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        None,
        None,
    ]:
        (
            q_blk,
            k_blk,
            v_blk,
            mu_m,
            v_bar_m,
            log_k_norm,
            slot_valid,
            l_pref,
            gamma,
            kappa_attn,
            b0,
            y_blk,
            lse,
        ) = ctx.saved_tensors  # type: ignore[attr-defined]
        use_triton: bool = ctx.use_triton  # type: ignore[attr-defined]
        use_bf16_dot: bool = ctx.use_bf16_dot  # type: ignore[attr-defined]

        with torch.amp.autocast(device_type=q_blk.device.type, enabled=False):
            dq, dk, dv, dmu, dvbar, dlog_kn, dlpref, dgamma, dkappa, db0 = (
                _flash_vmf_read_bwd_dispatch(
                    q_blk,
                    k_blk,
                    v_blk,
                    mu_m,
                    v_bar_m,
                    log_k_norm,
                    slot_valid,
                    l_pref,
                    gamma,
                    kappa_attn,
                    b0,
                    y_blk,
                    lse,
                    grad_y,
                    use_triton=use_triton,
                    use_bf16_dot=use_bf16_dot,
                )
            )
        return (
            dq,
            dk,
            dv,
            dmu,
            dvbar,
            dlog_kn,
            None,
            dlpref,
            dgamma,
            dkappa,
            db0,
            None,
            None,
        )


@torch.compiler.disable  # type: ignore[untyped-decorator]
def _flash_vmf_monoid_read_disabled(
    q_blk: Tensor,
    k_blk: Tensor,
    v_blk: Tensor,
    mu_m: Tensor,
    v_bar_m: Tensor,
    log_k_norm: Tensor,
    slot_valid: Tensor,
    l_pref: Tensor,
    gamma: Tensor,
    kappa_attn: Tensor,
    b0: Tensor,
    use_triton: bool,
    use_bf16_dot: bool,
) -> Tensor:
    out = FlashVMFMonoidReadFn.apply(
        q_blk,
        k_blk,
        v_blk,
        mu_m,
        v_bar_m,
        log_k_norm,
        slot_valid,
        l_pref,
        gamma,
        kappa_attn,
        b0,
        use_triton,
        use_bf16_dot,
    )
    assert isinstance(out, Tensor)
    return out


def flash_vmf_monoid_read(
    q_blk: Tensor,
    k_blk: Tensor,
    v_blk: Tensor,
    mu_m: Tensor,
    v_bar_m: Tensor,
    log_k_norm: Tensor,
    slot_valid: Tensor,
    l_pref: Tensor,
    gamma: Tensor,
    kappa_attn: Tensor,
    b0: Tensor,
    *,
    use_triton: bool = True,
    use_bf16_dot: bool | None = None,
) -> Tensor:
    """Exécute la lecture Éq. (2) SRAM-résidente sans matérialiser `[C, C]` ni `surv_log`.

    Garantit une parité algébrique exacte avec `SphericalVMFMonoidLayer.forward_monoid`
    (hypothèse nulle `b0`, bloc courant causal `c`, bloc précédent `c - 1` et slots `c - 2`)
    ainsi qu'une frontière sûre vis-à-vis de `torch.compile`.
    """
    wd = _work_dtype(q_blk)
    bf16_flag = _resolve_bf16_dot(q_blk, wd, use_bf16_dot)
    out = _flash_vmf_monoid_read_disabled(
        q_blk,
        k_blk,
        v_blk,
        mu_m,
        v_bar_m,
        log_k_norm,
        slot_valid,
        l_pref,
        gamma,
        kappa_attn,
        b0,
        bool(use_triton),
        bf16_flag,
    )
    assert isinstance(out, Tensor)
    return out


# ============================================================================
# 3. Bonus : préparation d'écriture fusionnée `fused_vmf_chunk_write_prep`
# ============================================================================
def _can_use_triton_prep(
    la_blk: Tensor, wd: torch.dtype, c_sz: int, n_slots: int, use_triton: bool
) -> bool:
    """Indique si la passe CUDA Triton fusionnée `write_prep` peut s'exécuter."""
    return bool(
        use_triton
        and TRITON_AVAILABLE
        and la_blk.is_cuda
        and wd == torch.float32
        and 2 <= c_sz <= _TRITON_PREP_MAX_DIM
        and 1 <= n_slots <= _TRITON_PREP_MAX_DIM
    )


def _fused_write_prep_fwd_ref(la_blk: Tensor, w_blk: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Forward exact de référence pour `(l_pref, a_tot, w_decayed_t)`."""
    c_sz = int(la_blk.shape[3])
    l_pref = torch.cumsum(la_blk, dim=3)
    if c_sz > 1:
        rev_cum = torch.cumsum(torch.flip(la_blk[:, :, :, 1:, :], dims=[3]), dim=3)
        l_suff = F.pad(torch.flip(rev_cum, dims=[3]), (0, 0, 0, 1), value=0.0)
    else:
        l_suff = torch.zeros_like(la_blk)
    a_tot = torch.exp(l_pref[:, :, :, -1, :])
    w_decayed_t = (torch.exp(l_suff) * w_blk).transpose(-1, -2).contiguous()
    return l_pref, a_tot, w_decayed_t


def _fused_write_prep_bwd_ref(
    la_blk: Tensor,
    a_tot: Tensor,
    w_decayed_t: Tensor,
    grad_l_pref: Tensor,
    grad_a_tot: Tensor,
    grad_w_decayed_t: Tensor,
) -> tuple[Tensor, Tensor]:
    """Backward analytique exact de référence pour `fused_vmf_chunk_write_prep`."""
    c_sz = int(la_blk.shape[3])
    if c_sz > 1:
        rev_cum = torch.cumsum(torch.flip(la_blk[:, :, :, 1:, :], dims=[3]), dim=3)
        l_suff = F.pad(torch.flip(rev_cum, dims=[3]), (0, 0, 0, 1), value=0.0)
    else:
        l_suff = torch.zeros_like(la_blk)

    grad_w_dec = grad_w_decayed_t.transpose(-1, -2)  # [B, H, N_c, C, M]
    grad_w = grad_w_dec * torch.exp(l_suff)

    # Contribution l_pref : cumsum inversé inclusif
    gla_pref = torch.flip(torch.cumsum(torch.flip(grad_l_pref, dims=[3]), dim=3), dims=[3])
    # Contribution a_tot : identique sur tous les t in 0..C-1
    gla_atot = (grad_a_tot * a_tot).unsqueeze(3)
    # Contribution l_suff : cumsum avant exclusif de grad_w_dec * w_dec
    if c_sz > 1:
        g_lsuff = grad_w_dec * w_decayed_t.transpose(-1, -2)
        gla_suff = F.pad(torch.cumsum(g_lsuff[:, :, :, :-1, :], dim=3), (0, 0, 1, 0), value=0.0)
    else:
        gla_suff = torch.zeros_like(la_blk)

    grad_la = gla_pref + gla_atot + gla_suff
    return grad_la, grad_w


class FusedVMFChunkWritePrepFn(torch.autograd.Function):
    """Calcule `(l_pref, a_tot, w_decayed_t)` en SRAM sans `torch.flip` ni `l_suff` HBM."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        la_blk: Tensor,
        w_blk: Tensor,
        use_triton: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if la_blk.ndim != 5 or w_blk.shape != la_blk.shape:
            raise ValueError(
                f"Attendu la_blk et w_blk 5D [B, H, N_c, C, M] identiques, reçu "
                f"{tuple(la_blk.shape)} et {tuple(w_blk.shape)}"
            )
        bsz, n_heads, n_c, c_sz, n_slots = la_blk.shape
        wd = _work_dtype(la_blk)
        n_grid = bsz * n_heads * n_c

        with torch.amp.autocast(device_type=la_blk.device.type, enabled=False):
            la_w = la_blk.to(wd).contiguous()
            w_w = w_blk.to(wd).contiguous()
            if n_grid > 0 and _can_use_triton_prep(la_w, wd, c_sz, n_slots, use_triton):
                l_pref = torch.empty_like(la_w)
                a_tot = torch.empty((bsz, n_heads, n_c, n_slots), device=la_w.device, dtype=wd)
                w_decayed_t = torch.empty(
                    (bsz, n_heads, n_c, n_slots, c_sz), device=la_w.device, dtype=wd
                )
                c_pad = max(2, _next_pow2(c_sz))
                m_pad = max(2, _next_pow2(n_slots))
                prep_warps = 4 if max(c_pad, m_pad) >= 32 else 2
                _fused_vmf_write_prep_fwd_kernel[(n_grid,)](
                    la_w,
                    w_w,
                    l_pref,
                    a_tot,
                    w_decayed_t,
                    C=c_sz,
                    M=n_slots,
                    C_PAD=c_pad,
                    M_PAD=m_pad,
                    num_warps=prep_warps,
                )
            elif n_grid == 0 or c_sz == 0 or n_slots == 0:
                l_pref = torch.empty_like(la_w)
                a_tot = torch.empty((bsz, n_heads, n_c, n_slots), device=la_w.device, dtype=wd)
                w_decayed_t = torch.empty(
                    (bsz, n_heads, n_c, n_slots, c_sz), device=la_w.device, dtype=wd
                )
            else:
                l_pref, a_tot, w_decayed_t = _fused_write_prep_fwd_ref(la_w, w_w)

        ctx.save_for_backward(la_w, a_tot, w_decayed_t)
        ctx.la_dtype = la_blk.dtype  # type: ignore[attr-defined]
        ctx.w_dtype = w_blk.dtype  # type: ignore[attr-defined]
        ctx.use_triton = bool(use_triton)  # type: ignore[attr-defined]
        return l_pref.to(la_blk.dtype), a_tot.to(la_blk.dtype), w_decayed_t.to(w_blk.dtype)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_l_pref: Tensor | None,
        grad_a_tot: Tensor | None,
        grad_w_decayed_t: Tensor | None,
    ) -> tuple[Tensor, Tensor, None]:
        la_w, a_tot, w_decayed_t = ctx.saved_tensors  # type: ignore[attr-defined]
        la_dtype: torch.dtype = ctx.la_dtype  # type: ignore[attr-defined]
        w_dtype: torch.dtype = ctx.w_dtype  # type: ignore[attr-defined]
        use_triton: bool = ctx.use_triton  # type: ignore[attr-defined]

        bsz, n_heads, n_c, c_sz, n_slots = la_w.shape
        wd = la_w.dtype
        n_grid = bsz * n_heads * n_c

        with torch.amp.autocast(device_type=la_w.device.type, enabled=False):
            glp = torch.zeros_like(la_w) if grad_l_pref is None else grad_l_pref.to(wd).contiguous()
            gat = torch.zeros_like(a_tot) if grad_a_tot is None else grad_a_tot.to(wd).contiguous()
            gwd = (
                torch.zeros_like(w_decayed_t)
                if grad_w_decayed_t is None
                else grad_w_decayed_t.to(wd).contiguous()
            )

            if n_grid > 0 and _can_use_triton_prep(la_w, wd, c_sz, n_slots, use_triton):
                grad_la = torch.empty_like(la_w)
                grad_w = torch.empty_like(la_w)
                c_pad = max(2, _next_pow2(c_sz))
                m_pad = max(2, _next_pow2(n_slots))
                prep_warps = 4 if max(c_pad, m_pad) >= 32 else 2
                _fused_vmf_write_prep_bwd_kernel[(n_grid,)](
                    la_w,
                    a_tot,
                    w_decayed_t,
                    glp,
                    gat,
                    gwd,
                    grad_la,
                    grad_w,
                    C=c_sz,
                    M=n_slots,
                    C_PAD=c_pad,
                    M_PAD=m_pad,
                    num_warps=prep_warps,
                )
            elif n_grid == 0 or c_sz == 0 or n_slots == 0:
                grad_la = torch.zeros_like(la_w)
                grad_w = torch.zeros_like(la_w)
            else:
                grad_la, grad_w = _fused_write_prep_bwd_ref(la_w, a_tot, w_decayed_t, glp, gat, gwd)

        return grad_la.to(la_dtype), grad_w.to(w_dtype), None


@torch.compiler.disable  # type: ignore[untyped-decorator]
def _fused_vmf_chunk_write_prep_disabled(
    la_blk: Tensor,
    w_blk: Tensor,
    use_triton: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    out = FusedVMFChunkWritePrepFn.apply(la_blk, w_blk, use_triton)
    assert isinstance(out, tuple) and len(out) == 3
    l_pref, a_tot, w_decayed_t = out
    assert isinstance(l_pref, Tensor)
    assert isinstance(a_tot, Tensor)
    assert isinstance(w_decayed_t, Tensor)
    return l_pref, a_tot, w_decayed_t


def fused_vmf_chunk_write_prep(
    la_blk: Tensor,
    w_blk: Tensor,
    *,
    use_triton: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Calcule `(l_pref, a_tot, w_decayed_t)` en une passe SRAM avec backward analytique exact.

    Garantit la parité algébrique avec `l_pref = cumsum(la_blk)`, `a_tot = exp(l_pref[..., -1, :])`
    et `w_decayed_t = (exp(l_suff) * w_blk).transpose(-1, -2)` sans matérialiser `l_suff` en HBM.
    """
    out = _fused_vmf_chunk_write_prep_disabled(la_blk, w_blk, bool(use_triton))
    assert isinstance(out, tuple) and len(out) == 3
    l_pref, a_tot, w_decayed_t = out
    assert isinstance(l_pref, Tensor)
    assert isinstance(a_tot, Tensor)
    assert isinstance(w_decayed_t, Tensor)
    return l_pref, a_tot, w_decayed_t
