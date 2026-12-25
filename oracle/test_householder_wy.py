"""Tests déterministes CPU pour `oracle/householder_wy.py` (zéro mock)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from oracle.fast_optim import FastMuonAdamW
from oracle.householder_wy import (
    HouseholderWYConfig,
    HouseholderWYLM,
    compute_matched_d_ff,
    householder_wy_chunk_pytorch,
    householder_wy_sequential_ref,
    run_householder_wy_n0,
    verify_s5_unrestricted_512,
)


def test_householder_wy_n0_all_pass() -> None:
    """Toutes les portes N0 (`fp64 ReWY`, `bf16 512`, `S_5 512`, parité params/stream/Gstack) passent."""
    rep = run_householder_wy_n0()
    assert rep["all_n0_pass"] is True


def test_rewy_backward_matches_finite_differences_fp64() -> None:
    """Le backward analytique `ReWY` coïncide avec `torch.autograd.gradcheck` en `fp64`."""
    torch.manual_seed(7)
    bsz, nh, seq_len, dk, dv = 1, 1, 10, 4, 4
    q = F.normalize(torch.randn(bsz, nh, seq_len, dk, dtype=torch.float64), dim=-1).requires_grad_(
        True
    )
    k = F.normalize(torch.randn(bsz, nh, seq_len, dk, dtype=torch.float64), dim=-1).requires_grad_(
        True
    )
    v = torch.randn(bsz, nh, seq_len, dv, dtype=torch.float64, requires_grad=True)
    beta = (2.0 * torch.rand(bsz, nh, seq_len, dtype=torch.float64)).requires_grad_(True)
    g = (-0.2 * torch.rand(bsz, nh, seq_len, dtype=torch.float64)).requires_grad_(True)
    s0 = torch.randn(bsz, nh, dv, dk, dtype=torch.float64, requires_grad=True)

    def _fn(
        q_i: torch.Tensor,
        k_i: torch.Tensor,
        v_i: torch.Tensor,
        b_i: torch.Tensor,
        g_i: torch.Tensor,
        s_i: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return householder_wy_chunk_pytorch(q_i, k_i, v_i, b_i, g_i, s0=s_i, chunk_size=4)

    assert torch.autograd.gradcheck(_fn, (q, k, v, beta, g, s0), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_s5_unrestricted_512_exact() -> None:
    """2 couches `Householder-WY` (`n_h = 2`) suivent `S_5` libre sur `L = 512` à `100 %`."""
    res = verify_s5_unrestricted_512(seq_len=512, seed=123)
    assert res["pass"] is True
    assert res["correct"] == 512


def test_fast_muon_routing_and_causality() -> None:
    """Aucune porte/conv/norme n'entre dans `FastMuon`, et `HouseholderWYLM` est strictement causal."""
    dff = compute_matched_d_ff(n_h=2)
    model = HouseholderWYLM(
        HouseholderWYConfig(
            vocab_size=64, d_model=64, n_layers=2, n_heads=2, d_ff=128, n_h=2, use_triton=False
        )
    ).eval()
    opt = FastMuonAdamW(model)
    muon_ids = {id(p) for p in opt.muon_params}
    for name, p in model.named_parameters():
        if any(tag in name for tag in ("w_beta", "w_gamma", "a_log", "dt_bias", "conv_", "norm")):
            assert id(p) not in muon_ids, f"{name} ne doit pas être dans FastMuon"

    x_a = torch.randint(0, 64, (1, 24), dtype=torch.long)
    x_b = x_a.clone()
    x_b[0, 12:] = (x_b[0, 12:] + 7) % 64
    with torch.no_grad():
        y_a = model(x_a)
        y_b = model(x_b)
    assert float((y_a[:, :12] - y_b[:, :12]).abs().max().item()) == 0.0
    assert dff % 64 == 0


def test_fixed_point_lyapunov_invariant_beta_2() -> None:
    """À `alpha=1, beta=2, S_0 k = v`, l'association est préservée exactement (`S_1 k = v`)."""
    k = F.normalize(torch.randn(1, 1, 1, 8, dtype=torch.float64), dim=-1)
    s0 = torch.randn(1, 1, 8, 8, dtype=torch.float64)
    v = torch.einsum("bhvk,bhk->bhv", s0, k[:, :, 0]).unsqueeze(2)
    beta = torch.full((1, 1, 1), 2.0, dtype=torch.float64)
    g = torch.zeros((1, 1, 1), dtype=torch.float64)
    y, s1 = householder_wy_sequential_ref(k, k, v, beta, g, s0=s0)
    assert float((y - v).abs().max().item()) < 1e-13
    assert float((s1 - s0).abs().max().item()) < 1e-13
