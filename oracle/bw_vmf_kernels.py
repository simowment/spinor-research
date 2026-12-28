"""Noyaux GPU `BW-vMF-CRP` : assignation nilpotente Triton (`B1`) et `Cholesky+TRSM` CUDA (`B2`).

Implémente la section Levier B de `reviews/bw_vmf_triton_speed_neon_design.md` avec repli
PyTorch exact automatique sur CPU, tailles `!= 64` ou dépendances GPU indisponibles.
"""

from __future__ import annotations

import shutil
import subprocess
import warnings
from typing import Protocol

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

_EPS = 1e-6
_OK_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_CUDA_EXT_MODULE: _CholeskyExt | None = None
_CUDA_EXT_FAILED = False
_CUDA_EXT_WARNED = False
_CUDA_EXT_ERROR: str | None = None


def _detect_cuda_ext_available() -> bool:
    if not torch.cuda.is_available():
        return False
    if shutil.which("nvcc") is not None:
        return True
    from torch.utils.cpp_extension import CUDA_HOME

    return CUDA_HOME is not None


CUDA_EXT_AVAILABLE = _detect_cuda_ext_available()


def is_cuda_ext_loaded() -> bool:
    """Indique si l'extension CUDA compilée `B2` est effectivement chargée en mémoire."""
    return _CUDA_EXT_MODULE is not None


def b2_backend_name(*, use_cuda_ext: bool = True, use_triton: bool = True) -> str:
    """Retourne le backend actif pour `B2` (`cuda_sram`, `triton` ou `pytorch_cusolver`)."""
    if use_cuda_ext and _CUDA_EXT_MODULE is not None:
        return "cuda_sram"
    if use_triton and TRITON_AVAILABLE and torch.cuda.is_available():
        return "triton"
    return "pytorch_cusolver"


def get_cuda_ext_error() -> str | None:
    """Retourne l'erreur de compilation/chargement `B2`, ou `None` si aucun échec."""
    return _CUDA_EXT_ERROR


class _CholeskyExt(Protocol):
    """Interface typée du module CUDA compilé paresseusement pour `B2`."""

    def bw_vmf_cholesky_trsm_64_cuda(self, sigma: Tensor) -> Tensor: ...


def _monotone_slot_idx_uint64_ref(c_det: Tensor, birth_mass: Tensor) -> Tensor:
    """Calcule `slot_idx` (`uint8`) par tri bit-packé monotone égal à `argsort(stable=True)`."""
    bh, m_slots = c_det.shape
    b_len = int(birth_mass.shape[1])
    if m_slots > 256:
        raise ValueError(f"slot_idx uint8 requiert M <= 256 (reçu M={m_slots}).")
    cf, bf = c_det.detach().float(), birth_mass.detach().float()
    c_pos = torch.where(cf > 0.0, cf, torch.zeros((), device=cf.device)).contiguous()
    b_pos = torch.where(bf > 0.0, bf, torch.zeros((), device=bf.device)).contiguous()
    sm, sb = max(6, (m_slots - 1).bit_length()), max(6, (b_len - 1).bit_length())
    mm, mb = (1 << sm) - 1, (1 << sb) - 1
    idx_m = torch.arange(m_slots, device=cf.device, dtype=torch.int64).unsqueeze(0)
    idx_b = torch.arange(b_len, device=bf.device, dtype=torch.int64).unsqueeze(0)
    c_keys = (c_pos.view(torch.int32).to(torch.int64) << sm) | idx_m
    b_keys = ((0xFFFFFFFF - b_pos.view(torch.int32).to(torch.int64)) << sb) | idx_b
    pi_slots, pi_tok = torch.sort(c_keys, -1).values & mm, torch.sort(b_keys, -1).values & mb
    if b_len == m_slots:
        sidx = torch.sort((pi_tok << sb) | pi_slots, -1).values & mb
    else:
        sidx = torch.gather(
            pi_slots, 1, (torch.sort((pi_tok << sb) | idx_b, -1).values & mb) % m_slots
        )
    return sidx.to(torch.uint8).reshape(bh, b_len)


def _invert_unit_lower_block(r_blk: Tensor) -> Tensor:
    """Inverse `(I - R)` sur `[..., K, K]` strictement triangulaire inférieur."""
    size = int(r_blk.shape[-1])
    eye = torch.eye(size, device=r_blk.device, dtype=r_blk.dtype).expand_as(r_blk)
    rows: list[Tensor] = [eye[..., 0:1, :]]
    for row in range(1, size):
        m_prev = torch.cat(rows, dim=-2)
        new_row = torch.matmul(r_blk[..., row : row + 1, :row], m_prev) + eye[..., row : row + 1, :]
        rows.append(new_row)
    return torch.cat(rows, dim=-2)


def _invert_unit_lower_64_block_ref(r_mat: Tensor) -> Tensor:
    """Inverse `(I - R)` (`[BH, 64, 64]`) via 4 blocs diagonaux `16×16` et fusion par blocs."""
    if r_mat.ndim != 3 or r_mat.shape[1] != 64 or r_mat.shape[2] != 64:
        raise ValueError(f"Attendu r_mat [BH, 64, 64], reçu {tuple(r_mat.shape)}.")
    bh, bmm = int(r_mat.shape[0]), torch.bmm
    rb = torch.tril(r_mat, diagonal=-1).reshape(bh, 4, 16, 4, 16).permute(0, 1, 3, 2, 4)
    dm = _invert_unit_lower_block(torch.stack([rb[:, i, i] for i in range(4)], dim=1))
    m11, m22, m33, m44 = dm[:, 0], dm[:, 1], dm[:, 2], dm[:, 3]
    t21, t32, t43 = bmm(rb[:, 1, 0], m11), bmm(rb[:, 2, 1], m22), bmm(rb[:, 3, 2], m33)
    m21, m32, m43 = bmm(m22, t21), bmm(m33, t32), bmm(m44, t43)
    t31, t42, t41 = bmm(rb[:, 2, 0], m11), bmm(rb[:, 3, 1], m22), bmm(rb[:, 3, 0], m11)
    m31, m42 = bmm(m33, t31) + bmm(m32, t21), bmm(m44, t42) + bmm(m43, t32)
    m41 = bmm(m44, t41) + bmm(m43, t31) + bmm(m42, t21)
    z = torch.zeros_like(m11)
    rows = (torch.cat((m11, z, z, z), -1), torch.cat((m21, m22, z, z), -1))
    rows2 = (torch.cat((m31, m32, m33, z), -1), torch.cat((m41, m42, m43, m44), -1))
    return torch.cat((*rows, *rows2), dim=-2).contiguous()


def _nilp_assign_fwd_ref(
    p_mem: Tensor, p_loc: Tensor, p_birth: Tensor, g_eff: Tensor, c_det: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Référence PyTorch exacte du forward `bw_vmf_nilp_assign`."""
    dt, bl, ms = p_mem.dtype, int(p_loc.shape[1]), int(c_det.shape[1])
    sidx = _monotone_slot_idx_uint64_ref(c_det, p_birth.detach().float() * g_eff.detach().float())
    b_oh = F.one_hot(sidx.to(torch.int64), num_classes=ms).to(torch.float32)
    r_low = torch.tril(p_loc.float(), diagonal=-1)
    m_f = _invert_unit_lower_64_block_ref(r_low) if bl == 64 else _invert_unit_lower_block(r_low)
    x_f = torch.bmm(m_f, p_mem.float() + p_birth.float().unsqueeze(-1) * b_oh)
    x_pos = x_f.clamp_min(0.0)
    inv_s = 1.0 / x_pos.sum(dim=-1).clamp_min(_EPS)
    w_a = (x_pos * inv_s.unsqueeze(-1)).contiguous()
    return w_a, m_f.to(dt).contiguous(), x_f.to(dt).contiguous(), inv_s.contiguous(), sidx


def _nilp_assign_bwd_ref(
    gw_a: Tensor, w_a: Tensor, m_inv: Tensor, x_sol: Tensor, inv_s: Tensor, sidx: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Référence PyTorch exacte du backward analytique `bw_vmf_nilp_assign`."""
    gw, wf, mf, xf = gw_a.float(), w_a.float(), m_inv.float(), x_sol.float()
    inv_s_f = inv_s.float().unsqueeze(-1)
    s_ok = inv_s_f < (1.0 / _EPS - 1.0)
    dot_gw = (gw * wf).sum(dim=-1, keepdim=True)
    gx = torch.where(
        xf > 0.0, inv_s_f * (gw - torch.where(s_ok, dot_gw, 0.0)), torch.zeros_like(xf)
    )
    gwd = torch.bmm(mf.transpose(-1, -2), gx)
    gpl = torch.tril(torch.bmm(gwd, xf.transpose(-1, -2)), diagonal=-1)
    gpb = torch.gather(gwd, -1, sidx.to(torch.int64).unsqueeze(-1)).squeeze(-1)
    return gwd.contiguous(), gpl.contiguous(), gpb.contiguous()


if TRITON_AVAILABLE:

    @triton.jit
    def _d32(a, b):  # type: ignore[no-untyped-def]
        return tl.dot(a, b, input_precision="ieee")

    @triton.jit
    def _inv16(r_blk):  # type: ignore[no-untyped-def]
        i = tl.arange(0, 16)
        m = (i[:, None] == i[None, :]).to(tl.float32)
        for k in range(1, 16):
            rk = tl.sum(tl.where(i[:, None] == k, r_blk, 0.0), axis=0)
            row = tl.sum(rk[:, None] * m, axis=0) + tl.where(i == k, 1.0, 0.0)
            m = tl.where(i[:, None] == k, row[None, :], m)
        return m

    @triton.jit  # type: ignore[untyped-decorator]
    def _ldr(p, pid, rb: tl.constexpr, cb: tl.constexpr):  # type: ignore[no-untyped-def]
        r, c = rb * 16 + tl.arange(0, 16), cb * 16 + tl.arange(0, 16)
        v = tl.load(p + pid * 4096 + r[:, None] * 64 + c[None, :]).to(tl.float32)
        return tl.where(r[:, None] > c[None, :], v, 0.0) if rb == cb else v

    @triton.jit  # type: ignore[untyped-decorator]
    def _stm(p, val, pid, rb: tl.constexpr, cb: tl.constexpr):  # type: ignore[no-untyped-def]
        r, c = rb * 16 + tl.arange(0, 16), cb * 16 + tl.arange(0, 16)
        tl.store(p + pid * 4096 + r[:, None] * 64 + c[None, :], val.to(p.dtype.element_ty))

    @triton.jit  # type: ignore[untyped-decorator]
    def _stm4(p, pid, rb: tl.constexpr, b0, b1, b2, b3):  # type: ignore[no-untyped-def]
        _stm(p, b0, pid, rb, 0)
        _stm(p, b1, pid, rb, 1)
        _stm(p, b2, pid, rb, 2)
        _stm(p, b3, pid, rb, 3)

    @triton.jit  # type: ignore[untyped-decorator]
    def _ldw(pm_p, pb_p, si, pid, rb: tl.constexpr):  # type: ignore[no-untyped-def]
        r, c = rb * 16 + tl.arange(0, 16), tl.arange(0, 64)
        pm = tl.load(pm_p + pid * 4096 + r[:, None] * 64 + c[None, :]).to(tl.float32)
        pb = tl.load(pb_p + pid * 64 + r).to(tl.float32)
        sr = tl.sum(tl.where(c[None, :] == r[:, None], si[None, :], 0), axis=1)
        return pm + tl.where(c[None, :] == sr[:, None], pb[:, None], 0.0)

    @triton.jit  # type: ignore[untyped-decorator]
    def _ns(xr, x_p, w_p, is_p, pid, rb: tl.constexpr):  # type: ignore[no-untyped-def]
        r, c = rb * 16 + tl.arange(0, 16), tl.arange(0, 64)
        off = pid * 4096 + r[:, None] * 64 + c[None, :]
        tl.store(x_p + off, xr.to(x_p.dtype.element_ty))
        xp = tl.where(xr > 0.0, xr, 0.0)
        iv = 1.0 / tl.maximum(tl.sum(xp, axis=1), 1e-6)
        tl.store(is_p + pid * 64 + r, iv)
        tl.store(w_p + off, xp * iv[:, None])

    @triton.jit
    def _bw_vmf_nilp_assign_fwd_kernel(  # type: ignore[no-untyped-def]
        pm_p, pl_p, pb_p, ge_p, cd_p, w_p, m_p, x_p, is_p, s_p
    ):
        pid, idx = tl.program_id(0).to(tl.int64), tl.arange(0, 64).to(tl.int64)
        cv = tl.load(cd_p + pid * 64 + idx).to(tl.float32)
        bm = tl.load(pb_p + pid * 64 + idx).to(tl.float32)
        bm = bm * tl.load(ge_p + pid * 64 + idx).to(tl.float32)
        c64 = tl.where(cv > 0.0, cv, 0.0).to(tl.int32, bitcast=True).to(tl.int64)
        b64 = tl.where(bm > 0.0, bm, 0.0).to(tl.int32, bitcast=True).to(tl.int64)
        im = tl.full((64,), 0x7FFFFFFF, dtype=tl.int64)
        pi_s = tl.sort((c64 << 6) | idx) & 63
        pi_t = tl.sort(((im - b64) << 6) | idx) & 63
        sidx = tl.sort((pi_t.to(tl.int32) << 6) | pi_s.to(tl.int32)) & 63
        tl.store(s_p + pid * 64 + idx, sidx.to(tl.uint8))
        si = sidx.to(tl.int32)
        m11, m22 = _inv16(_ldr(pl_p, pid, 0, 0)), _inv16(_ldr(pl_p, pid, 1, 1))
        m33, m44 = _inv16(_ldr(pl_p, pid, 2, 2)), _inv16(_ldr(pl_p, pid, 3, 3))
        t21, t32 = _d32(_ldr(pl_p, pid, 1, 0), m11), _d32(_ldr(pl_p, pid, 2, 1), m22)
        t43, t31 = _d32(_ldr(pl_p, pid, 3, 2), m33), _d32(_ldr(pl_p, pid, 2, 0), m11)
        t42, t41 = _d32(_ldr(pl_p, pid, 3, 1), m22), _d32(_ldr(pl_p, pid, 3, 0), m11)
        m21, m32, m43 = _d32(m22, t21), _d32(m33, t32), _d32(m44, t43)
        m31, m42 = _d32(m33, t31) + _d32(m32, t21), _d32(m44, t42) + _d32(m43, t32)
        m41 = _d32(m44, t41) + _d32(m43, t31) + _d32(m42, t21)
        z = tl.zeros((16, 16), dtype=tl.float32)
        _stm4(m_p, pid, 0, m11, z, z, z)
        _stm4(m_p, pid, 1, m21, m22, z, z)
        _stm4(m_p, pid, 2, m31, m32, m33, z)
        _stm4(m_p, pid, 3, m41, m42, m43, m44)
        w0 = _ldw(pm_p, pb_p, si, pid, 0)
        _ns(_d32(m11, w0), x_p, w_p, is_p, pid, 0)
        w1 = _ldw(pm_p, pb_p, si, pid, 1)
        _ns(_d32(m21, w0) + _d32(m22, w1), x_p, w_p, is_p, pid, 1)
        w2 = _ldw(pm_p, pb_p, si, pid, 2)
        _ns(_d32(m31, w0) + _d32(m32, w1) + _d32(m33, w2), x_p, w_p, is_p, pid, 2)
        w3 = _ldw(pm_p, pb_p, si, pid, 3)
        _ns(_d32(m41, w0) + _d32(m42, w1) + _d32(m43, w2) + _d32(m44, w3), x_p, w_p, is_p, pid, 3)

    @triton.jit
    def _bw_vmf_nilp_assign_bwd_kernel(  # type: ignore[no-untyped-def]
        gw_p, w_p, m_p, x_p, is_p, s_p, gpm_p, gpl_p, gpb_p
    ):
        pid, r, c = tl.program_id(0).to(tl.int64), tl.arange(0, 64), tl.arange(0, 64)
        off = pid * 4096 + r[:, None] * 64 + c[None, :]
        gw = tl.load(gw_p + off).to(tl.float32)
        wf, xf = tl.load(w_p + off).to(tl.float32), tl.load(x_p + off).to(tl.float32)
        iv = tl.load(is_p + pid * 64 + r).to(tl.float32)
        s_ok = iv < 999999.0
        dot_gw = tl.sum(gw * wf, axis=1)
        gx = tl.where(xf > 0.0, iv[:, None] * (gw - tl.where(s_ok, dot_gw, 0.0)[:, None]), 0.0)
        gwd = _d32(tl.trans(tl.load(m_p + off).to(tl.float32)), gx)
        tl.store(gpm_p + off, gwd)
        si = tl.load(s_p + pid * 64 + r).to(tl.int32)
        tl.store(gpb_p + pid * 64 + r, tl.sum(tl.where(c[None, :] == si[:, None], gwd, 0.0), 1))
        tl.store(gpl_p + off, tl.where(r[:, None] > c[None, :], _d32(gwd, tl.trans(xf)), 0.0))

    @triton.jit
    def _bw_vmf_cholesky_trsm_64_triton_kernel(sig_p, wt_p):  # type: ignore[no-untyped-def]
        pid = tl.program_id(0).to(tl.int64)
        base = pid * 4096
        r = tl.arange(0, 64)
        c = tl.arange(0, 64)
        s = tl.load(sig_p + base + r[:, None] * 64 + c[None, :]).to(tl.float32)
        inv_d = tl.zeros((64,), dtype=tl.float32)
        for k in range(64):
            diag_k = tl.sum(tl.where((r[:, None] == k) & (c[None, :] == k), s, 0.0))
            l_kk = tl.sqrt(tl.maximum(diag_k, 1e-6))
            inv_lkk = 1.0 / l_kk
            col_k = tl.sum(tl.where(c[None, :] == k, s, 0.0), axis=1)
            l_col = tl.where(r > k, col_k * inv_lkk, tl.where(r == k, l_kk, 0.0))
            s = tl.where(c[None, :] == k, l_col[:, None], s)
            sub_mask = (r[:, None] > k) & (c[None, :] > k) & (c[None, :] <= r[:, None])
            s = tl.where(sub_mask, s - l_col[:, None] * l_col[None, :], s)
            inv_d = tl.where(r == k, inv_lkk, inv_d)
        w = tl.where(r[:, None] == c[None, :], inv_d[:, None], 0.0)
        for k in range(63):
            wk_row = tl.sum(tl.where(r[:, None] == k, w, 0.0), axis=0)
            lk_col = tl.sum(tl.where(c[None, :] == k, s, 0.0), axis=1)
            v = w - lk_col[:, None] * wk_row[None, :]
            v = tl.where(r[:, None] == k + 1, v * inv_d[:, None], v)
            w = tl.where((r[:, None] > k) & (c[None, :] <= k), v, w)
        tl.store(wt_p + base + r[:, None] * 64 + c[None, :], tl.trans(w))


def _can_triton(
    enabled: bool,
    ref: Tensor,
    mats: tuple[Tensor, ...],
    vecs: tuple[Tensor, ...],
    *,
    slot_idx: Tensor | None = None,
) -> bool:
    if not (enabled and TRITON_AVAILABLE):
        return False
    if not (ref.is_cuda and ref.ndim == 3 and ref.shape[1] == 64 and ref.shape[2] == 64):
        return False
    bh = int(ref.shape[0])
    mat_shape = (bh, 64, 64)
    vec_shape = (bh, 64)
    all_ts = (*mats, *vecs)
    if not all(t.device == ref.device and t.dtype in _OK_DTYPES for t in all_ts):
        return False
    if not all(t.ndim == 3 and t.shape == mat_shape for t in mats):
        return False
    if not all(t.ndim == 2 and t.shape == vec_shape for t in vecs):
        return False
    return slot_idx is None or (
        slot_idx.device == ref.device
        and slot_idx.ndim == 2
        and slot_idx.shape == vec_shape
        and slot_idx.dtype == torch.uint8
    )


def bw_vmf_nilp_assign_fwd(
    p_mem: Tensor,
    p_loc: Tensor,
    p_birth: Tensor,
    g_eff: Tensor,
    c_det: Tensor,
    *,
    use_triton: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Forward `B1` : couplage monotone + `(I - R)^{-1} W_dir` + renormalisation FP32."""
    mats = (p_mem, p_loc)
    vecs = (p_birth, g_eff, c_det)
    if not _can_triton(use_triton, p_mem, mats, vecs):
        return _nilp_assign_fwd_ref(p_mem, p_loc, p_birth, g_eff, c_det)
    bh, dt, dev = int(p_mem.shape[0]), p_mem.dtype, p_mem.device
    w = torch.empty((bh, 64, 64), device=dev, dtype=torch.float32)
    m = torch.empty((bh, 64, 64), device=dev, dtype=dt)
    x = torch.empty((bh, 64, 64), device=dev, dtype=dt)
    iv = torch.empty((bh, 64), device=dev, dtype=torch.float32)
    sidx = torch.empty((bh, 64), device=dev, dtype=torch.uint8)
    if bh > 0:
        _bw_vmf_nilp_assign_fwd_kernel[(bh,)](
            *(t.contiguous() for t in (*mats, *vecs)), w, m, x, iv, sidx, num_warps=4
        )
    return w, m, x, iv, sidx


def bw_vmf_nilp_assign_bwd(
    g_w_assign: Tensor,
    w_assign: Tensor,
    m_inv: Tensor,
    x_sol: Tensor,
    inv_s: Tensor,
    slot_idx: Tensor,
    *,
    use_triton: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Backward analytique exact `B1` retournant `(g_p_mem, g_p_loc, g_p_birth)` en FP32."""
    mats = (g_w_assign, w_assign, m_inv, x_sol)
    vecs = (inv_s,)
    if not _can_triton(use_triton, w_assign, mats, vecs, slot_idx=slot_idx):
        return _nilp_assign_bwd_ref(g_w_assign, w_assign, m_inv, x_sol, inv_s, slot_idx)
    bh, dev = int(w_assign.shape[0]), w_assign.device
    g_pm = torch.empty((bh, 64, 64), device=dev, dtype=torch.float32)
    g_pl = torch.empty((bh, 64, 64), device=dev, dtype=torch.float32)
    g_pb = torch.empty((bh, 64), device=dev, dtype=torch.float32)
    if bh > 0:
        _bw_vmf_nilp_assign_bwd_kernel[(bh,)](
            *(t.contiguous() for t in (*mats, *vecs, slot_idx)), g_pm, g_pl, g_pb, num_warps=8
        )
    return g_pm, g_pl, g_pb


_CHOLESKY_TRSM_64_CPP_SRC = "#include <torch/extension.h>\ntorch::Tensor bw_vmf_cholesky_trsm_64_cuda(torch::Tensor sigma);\n"

_CHOLESKY_TRSM_64_CUDA_SRC = r"""
#include <torch/types.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
__global__ void bw_vmf_cholesky_trsm_64_kernel(
    const float* __restrict__ sigma_ptr, float* __restrict__ wt_ptr) {
    __shared__ float S[64][65]; __shared__ float W[64][65]; __shared__ float inv_d[64];
    const int tid = threadIdx.x, col = tid & 63, grp = tid >> 6;
    const int64_t base = static_cast<int64_t>(blockIdx.x) * 4096;
    for (int i = tid; i < 4096; i += 256) S[i >> 6][i & 63] = sigma_ptr[base + i];
    __syncthreads();
    for (int k = 0; k < 64; ++k) {
        if (tid == 0) { float l = sqrtf(fmaxf(S[k][k], 1e-6f)); S[k][k] = l; inv_d[k] = 1.0f / l; }
        __syncthreads();
        if (k < 63) {
            for (int r = k + 1 + tid; r < 64; r += 256) S[r][k] *= inv_d[k];
            __syncthreads();
            for (int r = k + 1 + grp; r < 64; r += 4)
                if (col > k && col <= r) S[r][col] -= S[r][k] * S[col][k];
            __syncthreads();
        }
    }
    for (int i = tid; i < 4096; i += 256) W[i >> 6][i & 63] = ((i >> 6) == (i & 63)) ? inv_d[i >> 6] : 0.0f;
    __syncthreads();
    for (int k = 0; k < 63; ++k) {
        if (col <= k) {
            for (int r = k + 1 + grp; r < 64; r += 4) {
                float v = W[r][col] - S[r][k] * W[k][col]; W[r][col] = (r == k + 1) ? v * inv_d[k + 1] : v;
            }
        }
        __syncthreads();
    }
    for (int i = tid; i < 4096; i += 256) wt_ptr[base + i] = W[i & 63][i >> 6];
}
torch::Tensor bw_vmf_cholesky_trsm_64_cuda(torch::Tensor sigma) {
    TORCH_CHECK(sigma.is_cuda() && sigma.scalar_type() == torch::kFloat32, "CUDA FP32 requis");
    TORCH_CHECK(sigma.dim() == 3 && sigma.size(1) == 64 && sigma.size(2) == 64, "shape [BH,64,64]");
    c10::cuda::CUDAGuard guard(sigma.device()); auto sig_c = sigma.contiguous(); auto wt = torch::empty_like(sig_c);
    if (sig_c.size(0) > 0) {
        bw_vmf_cholesky_trsm_64_kernel<<<static_cast<int>(sig_c.size(0)), 256, 0,
            at::cuda::getCurrentCUDAStream().stream()>>>(sig_c.data_ptr<float>(), wt.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return wt;
}
"""


def _get_cholesky_trsm_64_ext() -> _CholeskyExt | None:
    """Compile paresseusement et met en cache l'extension CUDA `bw_vmf_cholesky_trsm_64`."""
    global _CUDA_EXT_MODULE, _CUDA_EXT_FAILED, _CUDA_EXT_WARNED, _CUDA_EXT_ERROR
    if _CUDA_EXT_MODULE is not None:
        return _CUDA_EXT_MODULE
    if _CUDA_EXT_FAILED or not CUDA_EXT_AVAILABLE:
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        mod: _CholeskyExt = load_inline(  # type: ignore[no-untyped-call]
            name="bw_vmf_cholesky_trsm_64_ext",
            cpp_sources=_CHOLESKY_TRSM_64_CPP_SRC,
            cuda_sources=_CHOLESKY_TRSM_64_CUDA_SRC,
            functions=["bw_vmf_cholesky_trsm_64_cuda"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
        _CUDA_EXT_MODULE = mod
        _CUDA_EXT_ERROR = None
        return mod
    except (OSError, RuntimeError, ImportError, ValueError, subprocess.SubprocessError) as exc:
        _CUDA_EXT_FAILED = True
        _CUDA_EXT_ERROR = str(exc)
        if not _CUDA_EXT_WARNED:
            _CUDA_EXT_WARNED = True
            warnings.warn(f"Repli PyTorch bw_vmf_cholesky_trsm_64 : {exc}", RuntimeWarning, 2)
        return None


def bw_vmf_cholesky_trsm_64_triton(sigma: Tensor) -> Tensor:
    """Calcule `W_T = L^{-T}` FP32 contigu via le noyau Triton pur `B2` (CUDAGraph-safe)."""
    if sigma.ndim != 3 or sigma.shape[1] != 64 or sigma.shape[2] != 64:
        raise ValueError(f"Attendu sigma [BH, 64, 64], reçu {tuple(sigma.shape)}.")
    if not (TRITON_AVAILABLE and sigma.is_cuda):
        raise RuntimeError("bw_vmf_cholesky_trsm_64_triton requiert CUDA et Triton.")
    sig_f = sigma.float().contiguous()
    wt = torch.empty_like(sig_f)
    bh = int(sig_f.shape[0])
    if bh > 0:
        _bw_vmf_cholesky_trsm_64_triton_kernel[(bh,)](sig_f, wt, num_warps=8)
    return wt


def bw_vmf_cholesky_trsm_64(
    sigma: Tensor, *, use_cuda_ext: bool = True, use_triton: bool = True
) -> Tensor:
    """Calcule `W_T = L^{-T}` FP32 contigu (`W_T W_T^T = Sigma^{-1}`) depuis `Sigma [BH,d,d]`."""
    if sigma.ndim != 3 or sigma.shape[1] != sigma.shape[2]:
        raise ValueError(f"Attendu sigma [BH, d_h, d_h], reçu {tuple(sigma.shape)}.")
    bh, d_h, sig_f = int(sigma.shape[0]), int(sigma.shape[1]), sigma.float().contiguous()
    if use_cuda_ext and sig_f.is_cuda and d_h == 64 and (ext := _get_cholesky_trsm_64_ext()):
        return ext.bw_vmf_cholesky_trsm_64_cuda(sig_f)
    if use_triton and TRITON_AVAILABLE and sig_f.is_cuda and d_h == 64:
        wt = torch.empty_like(sig_f)
        if bh > 0:
            _bw_vmf_cholesky_trsm_64_triton_kernel[(bh,)](sig_f, wt, num_warps=8)
        return wt
    l_chol, _ = torch.linalg.cholesky_ex(sig_f, check_errors=False)
    eye = torch.eye(d_h, device=sig_f.device, dtype=torch.float32).expand(bh, d_h, d_h)
    w_inv: Tensor = torch.linalg.solve_triangular(l_chol, eye.contiguous(), upper=False)
    return w_inv.transpose(-1, -2).contiguous()
