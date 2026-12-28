"""Tests `N0` CPU de parité exacte pour `oracle/bw_vmf_kernels.py` (`B1` et `B2`)."""

from __future__ import annotations

import ast
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest  # type: ignore[import-not-found]
import torch
import torch.nn.functional as F
from oracle.bw_vmf_kernels import (
    _CHOLESKY_TRSM_64_CUDA_SRC,
    _invert_unit_lower_64_block_ref,
    _monotone_slot_idx_uint64_ref,
    b2_backend_name,
    bw_vmf_cholesky_trsm_64,
    bw_vmf_cholesky_trsm_64_triton,
    bw_vmf_nilp_assign_bwd,
    bw_vmf_nilp_assign_fwd,
)
from torch import Tensor


def _slot_idx_argsort_ref(c_det: Tensor, birth_mass: Tensor) -> Tensor:
    m_slots = int(c_det.shape[1])
    pi_s = torch.argsort(c_det, dim=-1, stable=True)
    pi_t = torch.argsort(birth_mass, dim=-1, descending=True, stable=True)
    return torch.gather(pi_s, 1, torch.argsort(pi_t, dim=-1) % m_slots)


def _nilp_assign_autograd_ref(
    p_mem: Tensor, p_loc: Tensor, p_birth: Tensor, g_eff: Tensor, c_det: Tensor, mm: torch.dtype
) -> Tensor:
    b_len, m_slots = int(p_loc.shape[1]), int(c_det.shape[1])
    sidx = _slot_idx_argsort_ref(c_det, p_birth.detach() * g_eff.detach())
    w_dir = p_mem.to(mm) + p_birth.to(mm).unsqueeze(-1) * F.one_hot(sidx, num_classes=m_slots).to(
        mm
    )
    x_sol, a_pow = w_dir, torch.tril(p_loc, diagonal=-1).to(mm)
    n_steps = (b_len - 1).bit_length()
    for step_s in range(n_steps):
        x_sol = x_sol + torch.bmm(a_pow, x_sol)
        if step_s < n_steps - 1:
            a_pow = torch.bmm(a_pow, a_pow)
    out_dt = torch.float64 if mm == torch.float64 else torch.float32
    w = x_sol.to(out_dt).clamp_min(0.0)
    return w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)


def test_01_uint64_monotone_sort_exact_parity() -> None:
    """Tri bit-packé identique bit-à-bit à `argsort(stable=True)` sur ex-aequo et `-0.0`."""
    gen = torch.Generator().manual_seed(0)
    cz, bz = torch.zeros((8, 64)), torch.zeros((8, 64))
    cz[0, 3::5], bz[1, 2::4] = -0.0, -0.0
    assert torch.equal(
        _monotone_slot_idx_uint64_ref(cz, bz), _slot_idx_argsort_ref(cz, bz).to(torch.uint8)
    )
    for _ in range(50):
        c = torch.rand((8, 64), generator=gen)
        b = torch.rand((8, 64), generator=gen)
        c = torch.where(torch.rand((8, 64), generator=gen) < 0.3, 0.0, c)
        b = torch.where(torch.rand((8, 64), generator=gen) < 0.3, torch.tensor(-0.0), b)
        got = _monotone_slot_idx_uint64_ref(c, b)
        exp = _slot_idx_argsort_ref(c.clamp_min(0.0) + 0.0, b.clamp_min(0.0) + 0.0).to(torch.uint8)
        assert got.dtype == torch.uint8 and torch.equal(got, exp)


def test_02_block_16x16_unit_lower_inverse_exact() -> None:
    """Inversion par blocs `16×16 → 64×64` contre `inv(I - R)` (`< 1e-5` FP32, `< 1e-12` FP64)."""
    gen = torch.Generator().manual_seed(1)
    for dtype, tol in ((torch.float32, 1e-5), (torch.float64, 1e-12)):
        r_raw = torch.tril(torch.rand((6, 64, 64), generator=gen, dtype=torch.float64), diagonal=-1)
        r_mat = (r_raw * (0.99 / r_raw.sum(dim=-1, keepdim=True).clamp_min(1.0))).to(dtype)
        m_got = _invert_unit_lower_64_block_ref(r_mat)
        eye = torch.eye(64, dtype=dtype).unsqueeze(0).expand_as(r_mat)
        err = float((m_got - torch.linalg.inv(eye - r_mat)).abs().max().item())
        assert err < tol, f"dtype={dtype}, max_err={err:.3e}"


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    ("dtype", "ftol", "btol"), [(torch.float32, 1e-6, 1e-5), (torch.bfloat16, 2e-2, 2e-2)]
)
def test_03_nilp_assign_fwd_bwd_exact_vs_autograd(
    dtype: torch.dtype, ftol: float, btol: float
) -> None:
    """Parité forward et des 3 gradients analytiques contre `torch.autograd.grad`."""
    gen = torch.Generator().manual_seed(7)
    bh, b_len, m_slots = 4, 64, 64
    tril = torch.ones((b_len, b_len), dtype=torch.bool).tril(diagonal=-1)
    probs = torch.softmax(torch.randn((bh, b_len, m_slots + b_len + 1), generator=gen) * 0.7, -1)
    pm0 = probs[..., :m_slots].to(dtype).detach()
    pl0 = torch.where(tril, probs[..., m_slots : m_slots + b_len], 0.0).to(dtype).detach()
    pb0 = probs[..., -1].to(dtype).detach()
    ge, cd = torch.rand((bh, b_len), generator=gen), torch.rand((bh, m_slots), generator=gen)
    g_w = torch.randn((bh, b_len, m_slots), generator=gen)
    pm_r = pm0.float().requires_grad_(True)
    pl_r = pl0.float().requires_grad_(True)
    pb_r = pb0.float().requires_grad_(True)
    w_ref = _nilp_assign_autograd_ref(pm_r, pl_r, pb_r, ge, cd, torch.float32)
    g_ref = torch.autograd.grad(w_ref, (pm_r, pl_r, pb_r), grad_outputs=g_w)
    w_g, m_inv, x_sol, inv_s, sidx = bw_vmf_nilp_assign_fwd(pm0, pl0, pb0, ge, cd, use_triton=False)
    assert w_g.dtype == torch.float32 and inv_s.dtype == torch.float32 and sidx.dtype == torch.uint8
    assert m_inv.dtype == dtype and x_sol.dtype == dtype
    assert float((w_g - w_ref.detach()).abs().max().item()) < ftol
    g_got = bw_vmf_nilp_assign_bwd(g_w, w_g, m_inv, x_sol, inv_s, sidx, use_triton=False)
    for name, got, exp in zip(("g_p_mem", "g_p_loc", "g_p_birth"), g_got, g_ref, strict=True):
        err = float((got - exp).abs().max().item())
        assert got.dtype == torch.float32 and err < btol, f"{dtype} {name}: {err:.3e}"
    if dtype == torch.bfloat16:
        # Vérifie aussi la parité relative contre l'ancien autograd doublement nilpotent en BF16.
        pm_b, pl_b, pb_b = (
            pm0.float().requires_grad_(True),
            pl0.float().requires_grad_(True),
            pb0.float().requires_grad_(True),
        )
        w_bf = _nilp_assign_autograd_ref(pm_b, pl_b, pb_b, ge, cd, dtype)
        g_bf = torch.autograd.grad(w_bf, (pm_b, pl_b, pb_b), grad_outputs=g_w)
        assert float((w_g - w_bf.detach()).abs().max().item()) < 5e-3
        for got, exp in zip(g_got, g_bf, strict=True):
            assert float((got - exp).abs().max() / exp.abs().max().clamp_min(1e-6)) < 2e-2


def test_04_cholesky_trsm_64_ref_and_source_syntax() -> None:
    """Vérifie `W_T W_T^T Sigma ≈ I` à `cond=3000` et invariants/syntaxe CUDA `B2`."""
    gen = torch.Generator().manual_seed(13)
    bh, d_h = 4, 64
    q_m, _ = torch.linalg.qr(torch.randn((bh, d_h, d_h), generator=gen, dtype=torch.float64))
    ev = torch.exp(torch.linspace(0.0, math.log(3000.0), d_h, dtype=torch.float64))
    sig64 = q_m @ torch.diag_embed(ev.expand(bh, d_h)) @ q_m.transpose(-1, -2)
    sigma = (0.5 * (sig64 + sig64.transpose(-1, -2))).float()
    w_t = bw_vmf_cholesky_trsm_64(sigma, use_cuda_ext=False)
    assert w_t.dtype == torch.float32 and w_t.is_contiguous()
    eye = torch.eye(d_h).unsqueeze(0).expand_as(sigma)
    resid = float((w_t @ w_t.transpose(-1, -2) @ sigma - eye).abs().max().item())
    assert resid < 1e-4, f"resid={resid:.3e}"
    assert float(torch.tril(w_t, diagonal=-1).abs().max().item()) == 0.0
    assert "float S[64][65];" in _CHOLESKY_TRSM_64_CUDA_SRC
    assert "float W[64][65];" in _CHOLESKY_TRSM_64_CUDA_SRC
    assert "bw_vmf_cholesky_trsm_64_kernel<<<" in _CHOLESKY_TRSM_64_CUDA_SRC
    nvcc = shutil.which("nvcc")
    if nvcc is not None:
        with tempfile.TemporaryDirectory() as tmp:
            cu_path = Path(tmp) / "chol_trsm_64.cu"
            cu_path.write_text(_CHOLESKY_TRSM_64_CUDA_SRC, encoding="utf-8")
            proc = subprocess.run(
                [nvcc, "-c", str(cu_path), "-o", str(Path(tmp) / "o.o")],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, proc.stderr


def test_05_nilp_assign_s_raw_below_eps_and_bh_zero() -> None:
    """Vérifie le backward exact quand `s_raw < _EPS` (différences finies) et `bh == 0`."""
    # 1) s_raw < 1e-6 : inv_s est clampé à 1e6 constant, donc dot_gw ne doit pas être soustrait
    torch.manual_seed(29)
    bh, b_len, m_slots = 1, 64, 64
    x_small = torch.zeros((bh, b_len, m_slots), dtype=torch.float32)
    x_small[0, 0, 0] = 2e-7
    x_small[0, 0, 1] = 3e-7
    x_small[0, 1, 5] = 0.4
    x_small[0, 1, 6] = 0.6
    inv_s = 1.0 / x_small.sum(dim=-1).clamp_min(1e-6)
    w_a = x_small * inv_s.unsqueeze(-1)
    m_inv = torch.eye(b_len, dtype=torch.float32).unsqueeze(0).expand(bh, b_len, b_len).clone()
    sidx = torch.arange(b_len, dtype=torch.uint8).unsqueeze(0).expand(bh, b_len).clone()
    g_w = torch.randn((bh, b_len, m_slots), dtype=torch.float32)

    g_pm, _, _ = bw_vmf_nilp_assign_bwd(g_w, w_a, m_inv, x_small, inv_s, sidx, use_triton=False)

    # Différences finies sur x_small[0, 0, 0] (régime s_raw < 1e-6) et [0, 1, 5] (nominal)
    eps_fd = 1e-8
    for row, col in ((0, 0), (0, 1)):
        xp = x_small.clone()
        xm = x_small.clone()
        xp[0, row, col] += eps_fd
        xm[0, row, col] -= eps_fd
        wp = xp * (1.0 / xp.sum(dim=-1, keepdim=True).clamp_min(1e-6))
        wm = xm * (1.0 / xm.sum(dim=-1, keepdim=True).clamp_min(1e-6))
        fd = float(((wp - wm) * g_w).sum().item() / (2.0 * eps_fd))
        got = float(g_pm[0, row, col].item())
        assert math.isclose(got, fd, rel_tol=1e-3, abs_tol=1e-1), (
            f"({row},{col}): analytic={got:.3e}, fd={fd:.3e}"
        )
    # Row 0 (s_raw=5e-7 < 1e-6) -> dérivée exacte = inv_s * g_w = 1e6 * g_w[0, 0, 0]
    assert math.isclose(float(g_pm[0, 0, 0].item()), 1e6 * float(g_w[0, 0, 0].item()), rel_tol=1e-5)

    # 2) bh == 0 : aucune erreur, formes et dtypes exacts
    pm0 = torch.empty((0, 64, 64), dtype=torch.float32)
    pl0 = torch.empty((0, 64, 64), dtype=torch.float32)
    pb0 = torch.empty((0, 64), dtype=torch.float32)
    ge0 = torch.empty((0, 64), dtype=torch.float32)
    cd0 = torch.empty((0, 64), dtype=torch.float32)
    w0, m0, x0, iv0, si0 = bw_vmf_nilp_assign_fwd(pm0, pl0, pb0, ge0, cd0, use_triton=True)
    assert w0.shape == (0, 64, 64) and w0.dtype == torch.float32
    assert m0.shape == (0, 64, 64) and x0.shape == (0, 64, 64)
    assert iv0.shape == (0, 64) and si0.shape == (0, 64) and si0.dtype == torch.uint8
    gpm0, gpl0, gpb0 = bw_vmf_nilp_assign_bwd(w0, w0, m0, x0, iv0, si0, use_triton=True)
    assert gpm0.shape == (0, 64, 64) and gpl0.shape == (0, 64, 64) and gpb0.shape == (0, 64)


def test_06_b2_backend_and_triton_jit_no_module_globals() -> None:
    """Vérifie `b2_backend_name`, `use_triton=False` et zéro constante globale dans `@triton.jit`."""
    assert b2_backend_name() in ("cuda_sram", "triton", "pytorch_cusolver")
    assert b2_backend_name(use_cuda_ext=False, use_triton=False) == "pytorch_cusolver"
    assert callable(bw_vmf_cholesky_trsm_64_triton)

    src = Path(__file__).with_name("bw_vmf_kernels.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    # Constantes globales Python (hors fonctions/imports/tl/triton)
    forbidden_globals = {
        node.targets[0].id
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id.startswith("_")
    }
    jit_fns = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any((isinstance(d, ast.Attribute) and d.attr == "jit") for d in node.decorator_list)
    ]
    assert len(jit_fns) >= 3
    for fn in jit_fns:
        used_names = {
            n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }
        leaked = used_names & forbidden_globals
        assert not leaked, f"Constantes globales interdites dans {fn.name}: {leaked}"


def test_07_b1_gradcheck() -> None:
    """Gate N0 #1 : `gradcheck` FP64 sur `(p_mem, p_loc, p_birth)` avec `B1` 5-sorties."""
    gen = torch.Generator().manual_seed(42)
    bh, b_len, m_slots = 1, 8, 8
    tril = torch.ones((b_len, b_len), dtype=torch.bool).tril(diagonal=-1)
    ge = torch.linspace(0.2, 1.0, b_len, dtype=torch.float64).unsqueeze(0).expand(bh, b_len)
    cd = torch.linspace(0.1, 1.5, m_slots, dtype=torch.float64).unsqueeze(0).expand(bh, m_slots)
    g_wa = torch.randn((bh, b_len, m_slots), generator=gen, dtype=torch.float64)

    def _run_case(
        pm_in: Tensor, pl_in: Tensor, pb_in: Tensor, *, check_pm: bool, eps: float = 1e-7
    ) -> None:
        def _loss_fn(pm: Tensor, pl: Tensor, pb: Tensor) -> Tensor:
            w_a = _nilp_assign_autograd_ref(pm, pl, pb, ge, cd, torch.float64)
            return (w_a * g_wa).sum()

        pm_t = pm_in.detach().clone().requires_grad_(check_pm)
        pl_t = pl_in.detach().clone().requires_grad_(True)
        pb_t = pb_in.detach().clone().requires_grad_(True)
        if check_pm:
            assert torch.autograd.gradcheck(
                _loss_fn, (pm_t, pl_t, pb_t), eps=eps, atol=1e-5, rtol=1e-4
            )
        else:
            assert torch.autograd.gradcheck(
                lambda pl, pb: _loss_fn(pm_t, pl, pb),
                (pl_t, pb_t),
                eps=eps,
                atol=1e-5,
                rtol=1e-4,
            )

        pm_f = pm_in.float().detach().clone().requires_grad_(True)
        pl_f = pl_in.float().detach().clone().requires_grad_(True)
        pb_f = pb_in.float().detach().clone().requires_grad_(True)
        w_a, m_inv, x_sol, inv_s, sidx = bw_vmf_nilp_assign_fwd(
            pm_f, pl_f, pb_f, ge.float(), cd.float(), use_triton=False
        )
        g_ana = bw_vmf_nilp_assign_bwd(
            g_wa.float(), w_a, m_inv, x_sol, inv_s, sidx, use_triton=False
        )
        loss_64 = _loss_fn(pm_f.double(), pl_f.double(), pb_f.double())
        g_auto = torch.autograd.grad(loss_64, (pm_f, pl_f, pb_f))
        for name, ga, ge_t in zip(("g_pm", "g_pl", "g_pb"), g_ana, g_auto, strict=True):
            abs_err = float((ga - ge_t.float()).abs().max().item())
            denom = float(ge_t.float().abs().max().clamp_min(1.0).item())
            assert abs_err / denom < 1e-4, f"{name}: abs={abs_err:.3e}, rel={abs_err / denom:.3e}"

    probs = torch.softmax(
        torch.randn((bh, b_len, m_slots + b_len + 1), generator=gen, dtype=torch.float64) * 0.5, -1
    )
    pm1 = probs[..., :m_slots]
    pl1 = torch.where(tril, probs[..., m_slots : m_slots + b_len], 0.0)
    pb1 = torch.linspace(0.30, 0.10, b_len, dtype=torch.float64).unsqueeze(0)
    _run_case(pm1, pl1, pb1, check_pm=True)
    _run_case(torch.zeros_like(pm1), pl1, pb1, check_pm=False)
    pb_tiny = torch.linspace(8.0e-8, 1.0e-8, b_len, dtype=torch.float64).unsqueeze(0)
    pl_tiny = torch.where(tril, torch.full((bh, b_len, b_len), 0.1, dtype=torch.float64), 0.0)
    _run_case(torch.zeros_like(pm1), pl_tiny, pb_tiny, check_pm=False, eps=1e-10)
