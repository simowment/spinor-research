"""Tests d'invariants `N0` pour `oracle/mp2s_optimizer.py` (parité `src/mp2s_optimizer.h`)."""

from __future__ import annotations

import math

import pytest
import torch
from oracle.mp2s_optimizer import (
    MP2SHybridOptimizer,
    compute_exact_q_from_p4,
    polar_ns5,
    refresh_p4_and_z,
    wsd_1sqrt_lr,
)
from torch import Tensor, nn


def test_wsd_1sqrt_schedule_matches_header() -> None:
    """Vérifie les 3 phases : warmup linéaire, plateau constant, trempe `1 - sqrt(q)`."""
    base_lr = 3.0e-3
    assert wsd_1sqrt_lr(0, 100, base_lr) == pytest.approx(0.0, abs=1e-12)
    assert wsd_1sqrt_lr(2, 100, base_lr) == pytest.approx(base_lr * 0.4, rel=1e-6)
    assert wsd_1sqrt_lr(5, 100, base_lr) == pytest.approx(base_lr, rel=1e-6)
    assert wsd_1sqrt_lr(50, 100, base_lr) == pytest.approx(base_lr, rel=1e-6)
    assert wsd_1sqrt_lr(80, 100, base_lr) == pytest.approx(base_lr, rel=1e-6)
    # q = (0.85 - 0.80) / 0.20 = 0.25 => 1 - sqrt(0.25) = 0.5
    expected_mid = base_lr * (0.005 + 0.995 * 0.5)
    assert wsd_1sqrt_lr(85, 100, base_lr) == pytest.approx(expected_mid, rel=1e-6)
    assert wsd_1sqrt_lr(100, 100, base_lr) == pytest.approx(base_lr * 0.005, rel=1e-6)


def test_gate_b_exact_q_cancels_orthogonal_gauge() -> None:
    """Reproduit Gate B de `mp2s_optimizer.h` : `Q=(P4 P4^T)^2 == C^{-1}` (`kappa=64`)."""
    d = 16
    eigs = torch.tensor(
        [2.0 ** (-3.0 + 6.0 * float(i) / float(d - 1)) for i in range(d)],
        dtype=torch.float64,
    )
    c_mat = torch.diag(eigs)
    for p in range(d - 1):
        ang = 0.41 * (p + 1)
        rot = torch.eye(d, dtype=torch.float64)
        cs, sn = math.cos(ang), math.sin(ang)
        rot[p, p], rot[p, p + 1] = cs, -sn
        rot[p + 1, p], rot[p + 1, p + 1] = sn, cs
        c_mat = rot @ c_mat @ rot.T

    z_init = torch.eye(d, dtype=torch.float64)
    p4_init = torch.eye(d, dtype=torch.float64)
    cs, sn = math.cos(0.73), math.sin(0.73)
    for p in range(0, d - 1, 2):
        p4_init[p, p], p4_init[p, p + 1] = cs, -sn
        p4_init[p + 1, p], p4_init[p + 1, p + 1] = sn, cs

    _, p4_out = refresh_p4_and_z(c_mat, z_init, p4_init, iters_z=14, iters_p4=14)
    q_mat = compute_exact_q_from_p4(p4_out)

    eye = torch.eye(d, dtype=torch.float64)
    q_err = float(torch.linalg.matrix_norm(q_mat @ c_mat - eye, ord="fro").item()) / math.sqrt(d)
    p4_asym = float(torch.linalg.matrix_norm(p4_out - p4_out.T, ord="fro").item()) / math.sqrt(d)
    assert p4_asym > 0.1  # la jauge O est bien non symétrique
    assert q_err < 1e-10

    # Vérifie aussi Gate C : descente stricte <M, U_MP> > 0
    idx = torch.arange(d * d, dtype=torch.float64).reshape(d, d)
    m_mat = torch.sin(1.7 * idx + 0.3)
    m_tilde = p4_out.T @ m_mat @ p4_out
    u_pol = polar_ns5(m_tilde)
    u_mp = p4_out @ u_pol @ p4_out.T
    assert float((m_mat * u_mp).sum().item()) > 0.0


def test_step_parity_with_reference_equations() -> None:
    """Parité numérique exacte d'un pas complet (AdamW 1D + MP-2S 2D + MP-1S)."""
    torch.manual_seed(7)
    model = nn.Module()
    w2d = nn.Parameter(torch.randn(6, 5, dtype=torch.float64))
    w_wide = nn.Parameter(torch.randn(4, 12, dtype=torch.float64))
    b1d = nn.Parameter(torch.randn(6, dtype=torch.float64))
    model.register_parameter("w2d", w2d)
    model.register_parameter("w_wide", w_wide)
    model.register_parameter("b1d", b1d)

    g2d = torch.randn_like(w2d) * 0.4
    g_wide = torch.randn_like(w_wide) * 0.4
    gb = torch.randn_like(b1d) * 0.4
    w2d.grad, w_wide.grad, b1d.grad = g2d.clone(), g_wide.clone(), gb.clone()

    # max_precond_dim=8 => w2d (6x5) est MP-2S, w_wide (4x12) est MP-1S (L seul)
    lr, wd, clip, rms_mult, mat_lr_mult = 0.01, 0.05, 0.5, 0.25, 1.5
    opt = MP2SHybridOptimizer(
        model,
        lr=lr,
        weight_decay=wd,
        mu_mom=0.90,
        beta_cov=0.95,
        lam_min=0.05,
        rms_mult=rms_mult,
        mat_lr_mult=mat_lr_mult,
        refresh_every=5,
        max_precond_dim=8,
        clip=clip,
    )
    w2d_0, ww_0, b_0 = w2d.detach().clone(), w_wide.detach().clone(), b1d.detach().clone()
    opt.step(lr=lr)

    # Calcul de référence indépendant
    gnorm = math.sqrt(float((g2d**2).sum() + (g_wide**2).sum() + (gb**2).sum()))
    gs = clip / (gnorm + 1e-12) if gnorm > clip else 1.0

    # 1D AdamW (step=1 => m_hat = g_c, v_hat = g_c^2)
    gb_c = (gb * gs).float()
    b_ref = b_0.float() - lr * gb_c / (torch.sqrt(gb_c * gb_c) + 1e-8)
    assert torch.allclose(b1d.detach().float(), b_ref, atol=1e-6)

    # 2D MP-2S sur w2d (step=1 => m_ema = 0.1*g, m_nes = (0.9*0.1 + 0.1)*g = 0.19*g)
    g_c = g2d * gs
    m_nes = 0.19 * g_c
    g_f2 = float((g_c**2).sum().item())
    l_ema = (g_c @ g_c.T) * (6.0 / g_f2)
    r_ema = (g_c.T @ g_c) * (5.0 / g_f2)
    n_eff = 1.0 * 6.0
    lam_l = min(0.50, max(0.05, math.sqrt(6.0 / n_eff)))
    lam_r = min(0.50, max(0.05, math.sqrt(5.0 / n_eff)))
    l_hat = (1.0 - lam_l) * (0.5 * (l_ema + l_ema.T)) + lam_l * torch.eye(6, dtype=torch.float64)
    r_hat = (1.0 - lam_r) * (0.5 * (r_ema + r_ema.T)) + lam_r * torch.eye(5, dtype=torch.float64)
    _, p4_l = refresh_p4_and_z(
        l_hat, torch.eye(6, dtype=torch.float64), torch.eye(6, dtype=torch.float64), 6, 6
    )
    _, p4_r = refresh_p4_and_z(
        r_hat, torch.eye(5, dtype=torch.float64), torch.eye(5, dtype=torch.float64), 6, 6
    )
    u_pol = polar_ns5(p4_l.T @ m_nes @ p4_r)
    u_mp = p4_l @ u_pol @ p4_r.T
    sc = (
        (lr * mat_lr_mult)
        * rms_mult
        * math.sqrt(6.0)
        * (
            float(torch.linalg.matrix_norm(u_pol, ord="fro"))
            / float(torch.linalg.matrix_norm(u_mp, ord="fro"))
        )
    )
    w2d_ref = w2d_0 * (1.0 - lr * wd) - sc * u_mp
    assert torch.allclose(w2d.detach(), w2d_ref, atol=1e-12)

    # Vérifie que w_wide est bien MP-1S (use_l=True, use_r=False)
    q_l, q_r = opt.get_exact_q_pair("w_wide")
    assert q_l is not None and q_r is None
    assert not torch.allclose(w_wide.detach(), ww_0)

    # Invariance de jauge orthogonale (O_L, O_R) sur U_MP = P4_L NS5(P4_L^T M P4_R) P4_R^T
    m_test = torch.randn(6, 5, dtype=torch.float64)
    p4_l_g = torch.randn(6, 6, dtype=torch.float64)
    p4_r_g = torch.randn(5, 5, dtype=torch.float64)
    o_l, _ = torch.linalg.qr(torch.randn(6, 6, dtype=torch.float64))
    o_r, _ = torch.linalg.qr(torch.randn(5, 5, dtype=torch.float64))
    u1 = p4_l_g @ polar_ns5(p4_l_g.T @ m_test @ p4_r_g) @ p4_r_g.T
    u2 = (p4_l_g @ o_l) @ polar_ns5((p4_l_g @ o_l).T @ m_test @ (p4_r_g @ o_r)) @ (p4_r_g @ o_r).T
    assert torch.allclose(u1, u2, atol=1e-11)


def test_exact_decoupled_weight_decay_and_zero_grad_safety() -> None:
    """Gradient nul : decay exact `(1 - lr * wd)` (basé sur `lr`, pas `eta_mat`), 0 NaN."""
    torch.manual_seed(0)
    layer = nn.Linear(8, 8, bias=True, dtype=torch.float64)
    w_init = layer.weight.detach().clone()
    b_init = layer.bias.detach().clone()
    lr, wd = 0.02, 0.1
    opt = MP2SHybridOptimizer(layer, lr=lr, weight_decay=wd, mat_lr_mult=2.5)
    layer.weight.grad = torch.zeros_like(layer.weight)
    layer.bias.grad = torch.zeros_like(layer.bias)
    opt.step(lr=lr)
    assert torch.allclose(layer.weight.detach(), w_init * (1.0 - lr * wd), atol=1e-14)
    assert torch.allclose(layer.bias.detach(), b_init, atol=1e-14)

    # Gradients extrêmes (tiny et huge) : zéro NaN/Inf
    for scale in (1e-12, 1e6):
        layer.weight.grad = torch.randn_like(layer.weight) * scale
        layer.bias.grad = torch.randn_like(layer.bias) * scale
        opt.step(lr=lr)
        assert torch.isfinite(layer.weight).all()
        assert torch.isfinite(layer.bias).all()


def test_ill_conditioned_quadratic_convergence_and_determinism() -> None:
    """Converge sur quadratique tournée `kappa=100` et est déterministe."""
    d = 12
    eigs = torch.logspace(0.0, 2.0, d, dtype=torch.float64)
    gen = torch.Generator().manual_seed(123)
    q_orth, _ = torch.linalg.qr(torch.randn((d, d), generator=gen, dtype=torch.float64))
    h_mat = q_orth @ torch.diag(eigs) @ q_orth.T

    def run_once() -> tuple[float, Tensor]:
        torch.manual_seed(42)
        mod = nn.Module()
        w = nn.Parameter(torch.randn((d, d), dtype=torch.float64))
        mod.register_parameter("w", w)
        opt = MP2SHybridOptimizer(mod, lr=0.25, weight_decay=0.0, rms_mult=0.20, refresh_every=5)
        init_loss = float(0.5 * (w * (h_mat @ w)).sum().item())
        for t in range(150):
            opt.zero_grad()
            loss = 0.5 * (w * (h_mat @ w)).sum()
            torch.autograd.backward(loss)
            opt.step(lr=wsd_1sqrt_lr(t, 150, 0.25))
        final_loss = float(0.5 * (w * (h_mat @ w)).sum().item())
        assert final_loss < init_loss * 1e-2
        return final_loss, w.detach().clone()

    loss_a, w_a = run_once()
    loss_b, w_b = run_once()
    assert loss_a == loss_b
    assert torch.equal(w_a, w_b)
