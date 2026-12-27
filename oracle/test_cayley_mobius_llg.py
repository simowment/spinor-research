"""Tests invariants `N0` de l'intégrateur exact Cayley–Möbius LLG sur `S^{d_s-1}`."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from oracle.cayley_mobius_llg import (
    LLGGeodesicFixedPointLM,
    LLGUnifiedBlock,
    cayley_mobius_llg_step,
    cayley_precession_step,
    mobius_gilbert_step,
)
from oracle.geodesic_fixed_point import GeodesicFPConfig
from torch import Tensor


def _unit_vectors(shape: tuple[int, ...], seed: int, dtype: torch.dtype) -> Tensor:
    gen = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(shape, generator=gen, dtype=dtype), p=2.0, dim=-1)


@pytest.mark.parametrize("d_s", [3, 4, 32, 64])
@pytest.mark.parametrize(
    ("dtype", "tol"),
    [(torch.float64, 1e-12), (torch.float32, 1e-5)],
)
def test_norm_preservation_128_ticks(d_s: int, dtype: torch.dtype, tol: float) -> None:
    """`||s_t||_2 == 1` préservé sur 128 ticks avec champs modérés, forts (`1e4`) et faibles."""
    gen = torch.Generator().manual_seed(100 + d_s)
    s = _unit_vectors((6, 8, d_s), 10 + d_s, dtype)
    omega = torch.randn(1, 8, 1, generator=gen, dtype=dtype)
    gamma_logit = torch.randn(1, 8, 1, generator=gen, dtype=dtype)
    for tick in range(128):
        scale = 1e4 if tick % 16 == 0 else (1e-8 if tick % 16 == 8 else 1.5)
        b_field = torch.randn(6, 8, d_s, generator=gen, dtype=dtype) * scale
        s = cayley_mobius_llg_step(s, b_field, omega, gamma_logit)
        assert s.dtype == dtype and bool(torch.isfinite(s).all().item())
    err = float((s.norm(p=2.0, dim=-1) - 1.0).abs().max().item())
    assert err < tol, f"Dérive norme d_s={d_s} dtype={dtype} après 128 ticks : {err}"


@pytest.mark.parametrize("d_s", [3, 4, 32, 64])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_fixed_points_parallel_and_zero_field(d_s: int, sign: float) -> None:
    """`s = ±B_hat => s' = s` et `B = 0 => s' = s` exactement en FP64."""
    b_hat = _unit_vectors((4, 6, d_s), 200 + d_s, torch.float64)
    s = sign * b_hat
    b_field = b_hat * 2.7
    out_llg = cayley_mobius_llg_step(s, b_field, 0.8, 0.5)
    out_prec = cayley_precession_step(s, b_field, 0.9)
    out_mob = mobius_gilbert_step(s, b_field, 0.6)
    out_zero = cayley_mobius_llg_step(s, torch.zeros_like(b_field), 0.8, 0.5)
    assert float((out_llg - s).abs().max().item()) < 1e-14
    assert float((out_prec - s).abs().max().item()) < 1e-14
    assert float((out_mob - s).abs().max().item()) < 1e-14
    assert float((out_zero - s).abs().max().item()) < 1e-15


def test_marsv4_s2_exact_formula_parity() -> None:
    """Parité exacte à `d_s=3` avec la formule analytique MarsV4 (Cayley `×` + Möbius)."""
    gen = torch.Generator().manual_seed(42)
    s = _unit_vectors((8, 12, 3), 42, torch.float64)
    b_field = torch.randn(8, 12, 3, generator=gen, dtype=torch.float64) * 3.0
    omega = torch.tensor(0.7, dtype=torch.float64)
    gamma_logit = torch.tensor(0.2, dtype=torch.float64)
    c_omega = 0.5 * F.softplus(omega)
    gamma = 0.8 * torch.sigmoid(gamma_logit)
    b_sq = (b_field * b_field).sum(-1, keepdim=True)
    r = (c_omega / torch.sqrt(1.0 + c_omega * c_omega * b_sq / (1.25 * 1.25))) * b_field
    s_rot = s + (2.0 / (1.0 + (r * r).sum(-1, keepdim=True))) * (
        torch.linalg.cross(r, s, dim=-1)
        + torch.linalg.cross(r, torch.linalg.cross(r, s, dim=-1), dim=-1)
    )
    p = (gamma / (2.0 * torch.sqrt(1.0 + b_sq))) * b_field
    p_sq = (p * p).sum(-1, keepdim=True)
    ps = (p * s_rot).sum(-1, keepdim=True)
    p0 = 1.0 + 0.25 * p_sq
    ref = ((p0 * p0 - p_sq) * s_rot + 2.0 * (ps + p0) * p) / ((p0 * p0 + p_sq) + 2.0 * p0 * ps)
    got = cayley_mobius_llg_step(s, b_field, omega, gamma_logit, u_max=1.25)
    assert float((got - ref).abs().max().item()) < 1e-14


@pytest.mark.parametrize("d_s", [3, 4, 32])
@pytest.mark.parametrize("case", ["zero_b", "plus_b", "minus_b", "zero_w"])
def test_singularities_finite_forward_and_backward(d_s: int, case: str) -> None:
    """Aucune valeur `NaN`/`Inf` ni gradient explosé en `B=0`, `q=0` (`s=±B_hat`) et `w=0`."""
    if case == "zero_w" and d_s == 3:
        return
    b_hat = _unit_vectors((4, d_s), 300 + d_s, torch.float64)
    if case == "zero_b":
        s_val = _unit_vectors((4, d_s), 350 + d_s, torch.float64)
        b_val = torch.zeros_like(b_hat)
    elif case == "plus_b":
        s_val, b_val = b_hat.clone(), b_hat * 2.0
    elif case == "minus_b":
        s_val, b_val = -b_hat.clone(), b_hat * 2.0
    else:
        # Construit q = J^T b_hat = -J b_hat pour que J q = b_hat soit parallèle à b_hat -> w = 0.
        j_b = torch.stack((-b_hat[..., 1::2], b_hat[..., 0::2]), dim=-1).reshape_as(b_hat)
        s_val, b_val = (-j_b).clone(), b_hat * 2.0

    s = s_val.clone().requires_grad_(True)
    b_field = b_val.clone().requires_grad_(True)
    omega = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
    gamma_logit = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)

    out = cayley_mobius_llg_step(s, b_field, omega, gamma_logit)
    assert bool(torch.isfinite(out).all().item())
    assert float((out.norm(dim=-1) - 1.0).abs().max().item()) < 1e-13
    loss = (out * _unit_vectors((4, d_s), 400 + d_s, torch.float64)).sum()
    torch.autograd.backward(loss)
    for name, tens in (("s", s), ("B", b_field), ("omega", omega), ("gamma_logit", gamma_logit)):
        assert tens.grad is not None and bool(torch.isfinite(tens.grad).all().item()), (
            f"Gradient invalide ({name}) pour d_s={d_s}, case={case}"
        )


@pytest.mark.parametrize("d_s", [3, 4, 8])
def test_gradcheck_fp64(d_s: int) -> None:
    """Différentiabilité exacte (`gradcheck`) sur des entrées génériques FP64."""
    s = _unit_vectors((2, d_s), 500 + d_s, torch.float64).requires_grad_(True)
    b_field = (
        torch.randn(2, d_s, generator=torch.Generator().manual_seed(600 + d_s), dtype=torch.float64)
        * 1.2
    ).requires_grad_(True)
    omega = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    gamma_logit = torch.tensor(-0.2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda si, bi, oi, gi: cayley_mobius_llg_step(si, bi, oi, gi),
        (s, b_field, omega, gamma_logit),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


@pytest.mark.parametrize("d_s", [3, 4, 32])
def test_monotonic_gilbert_contraction_and_precession_conservation(d_s: int) -> None:
    """`cos(s, B_hat)` croît strictement sous Möbius pur et reste constant sous précession."""
    s0 = _unit_vectors((8, d_s), 700 + d_s, torch.float64)
    b_hat = _unit_vectors((8, d_s), 750 + d_s, torch.float64)
    b_field = b_hat * 1.8

    s_prec = s0.clone()
    cos_prec0 = (s_prec * b_hat).sum(dim=-1)
    for _ in range(32):
        s_prec = cayley_precession_step(s_prec, b_field, 0.7)
        assert float(((s_prec * b_hat).sum(dim=-1) - cos_prec0).abs().max().item()) < 1e-13

    s_mob = s0.clone()
    prev_cos = (s_mob * b_hat).sum(dim=-1)
    for _ in range(32):
        s_mob = mobius_gilbert_step(s_mob, b_field, 0.5)
        cur_cos = (s_mob * b_hat).sum(dim=-1)
        assert bool((cur_cos >= prev_cos - 1e-14).all().item())
        assert bool((cur_cos > prev_cos).any().item())
        prev_cos = cur_cos
    assert float(prev_cos.mean().item()) > 0.99


@pytest.mark.parametrize(("d_sphere", "use_prec"), [(32, True), (3, True), (32, False)])
def test_llg_lm_strict_causality_drift_and_grads(d_sphere: int, use_prec: bool) -> None:
    """Causalité stricte, norme `< 1e-5` FP32 et gradients finis sur `LLGGeodesicFixedPointLM`."""
    torch.manual_seed(13)
    d_model, n_heads = 96, 3
    cfg = GeodesicFPConfig(
        vocab_size=32,
        d_model=d_model,
        n_blocks_per_iter=2,
        n_heads=n_heads,
        d_ff=128,
        d_sphere=d_sphere,
        chunk_size=8,
        parallel_block=False,
        use_x0_skip=True,
        dt_step=0.5,
        lam_fp=0.05,
        use_triton=False,
        use_conv=False,
    )
    model = LLGGeodesicFixedPointLM(cfg, use_precession=use_prec)
    assert all(isinstance(b, LLGUnifiedBlock) for b in model.blocks)
    if not use_prec:
        assert all(b.omega is None for b in model.blocks if isinstance(b, LLGUnifiedBlock))

    ids_a = torch.randint(0, 32, (2, 16))
    ids_b = ids_a.clone()
    ids_b[:, 10:] = (ids_b[:, 10:] + 1) % 32
    model.eval()
    with torch.no_grad():
        eq_a = model.forward_equilibrium(ids_a, k_iters=6, grad_iters=0)
        eq_b = model.forward_equilibrium(ids_b, k_iters=6, grad_iters=0)
    assert eq_a.max_sphere_drift is not None and eq_a.max_sphere_drift < 1e-5
    assert float((eq_a.logits[:, :10] - eq_b.logits[:, :10]).abs().max().item()) == 0.0
    assert float((eq_a.logits[:, 10:] - eq_b.logits[:, 10:]).abs().max().item()) > 0.0

    model.train()
    eq = model.forward_equilibrium(ids_a, k_iters=4, grad_iters=2)
    loss = F.cross_entropy(eq.logits[:, :-1].reshape(-1, 32), ids_a[:, 1:].reshape(-1))
    torch.autograd.backward(loss)
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert bool(torch.isfinite(p.grad).all().item()), f"Grad non fini sur {name}"


def test_dimension_validation_and_bf16_autocast() -> None:
    """Rejette `d_s < 3` ou impair `>= 5` pour la précession, et préserve `bfloat16`."""
    s_bad = _unit_vectors((2, 5), 1, torch.float32)
    with pytest.raises(ValueError, match="pair"):
        cayley_precession_step(s_bad, s_bad, 0.5)
    with pytest.raises(ValueError, match="d_s"):
        cayley_precession_step(s_bad[..., :2], s_bad[..., :2], 0.5)
    with pytest.raises(ValueError, match="LLGUnifiedBlock"):
        LLGGeodesicFixedPointLM(
            GeodesicFPConfig(vocab_size=16, d_model=60, n_heads=3, d_ff=64, d_sphere=5)
        )

    s_bf = _unit_vectors((2, 4, 32), 2, torch.float32).bfloat16()
    b_bf = torch.randn(2, 4, 32).bfloat16()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf = cayley_mobius_llg_step(s_bf, b_bf, 0.3, 0.1)
    assert out_bf.dtype == torch.bfloat16 and bool(torch.isfinite(out_bf).all().item())


@pytest.mark.parametrize("d_s", [3, 32])
def test_h1_antiparallel_fp32_no_radial_blowup(d_s: int) -> None:
    """Régression H1 : 160 ticks antiparallèles FP32 restent finis et `< 1e-5` de norme."""
    gen = torch.Generator().manual_seed(900 + d_s)
    s = _unit_vectors((16, d_s), 950 + d_s, torch.float32)
    for _ in range(160):
        b_anti = -2.0 * s + 1e-3 * torch.randn(s.shape, generator=gen, dtype=torch.float32)
        s = mobius_gilbert_step(s, b_anti, 0.4)
        assert bool(torch.isfinite(s).all().item())
    err = float((s.norm(p=2.0, dim=-1) - 1.0).abs().max().item())
    assert err < 1e-5, f"Dérive radiale H1 d_s={d_s} : {err}"
    with pytest.raises(ValueError, match="gamma"):
        mobius_gilbert_step(s, s, 4.0)


def test_h2_mobius_step_size_matches_gnomonic_across_dimensions() -> None:
    """Régression H2 : `LLGUnifiedBlock` (Möbius) apparie `||dx||` de `Gnomonic` en `d_s=3,32`."""
    from oracle.unified_od_lm import UnifiedODBlock, UnifiedODConfig

    for d_s in (3, 32):
        torch.manual_seed(77)
        cfg = UnifiedODConfig(
            vocab_size=8,
            d_model=96,
            n_layers=2,
            k_train=1,
            n_heads=3,
            d_ff=128,
            d_sphere=d_s,
            dt_train=0.5,
            use_x0_skip=True,
            chunk_size=16,
            use_triton=False,
            use_conv=False,
            mlp_type="relu2",
            parallel_block=False,
        )
        gk = UnifiedODBlock(cfg)
        torch.manual_seed(77)
        mob = LLGUnifiedBlock(cfg, use_precession=False)
        lam_val = 0.1 * gk.scale_rms / 32.0
        assert gk.lam_0 is not None and mob.lam_0 is not None
        with torch.no_grad():
            gk.lam_0.fill_(lam_val)
            mob.lam_0.fill_(lam_val)
            st = _unit_vectors((2, 8, 96 // d_s, d_s), 88 + d_s, torch.float32)
            v_flat = torch.randn(2, 8, 96) * 0.01
            dx_gk = float((gk._step(v_flat, st, 0.5, st) - st).norm(dim=-1).mean().item())
            dx_mob = float((mob._step(v_flat, st, 0.5, st) - st).norm(dim=-1).mean().item())
        ratio = dx_mob / max(1e-12, dx_gk)
        assert 0.85 <= ratio <= 1.15, f"Écart pas H2 d_s={d_s} : ratio={ratio:.3f}"
