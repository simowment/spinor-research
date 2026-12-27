"""Invariants `N0` pour `DMSphereAttention`, `CausalSphereVCycle`, `SphereDMLoopedLM` et `VCycleUnifiedFPLM`."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from oracle.sphere_vcycle_dm import (
    CausalSphereVCycle,
    DMSphereAttention,
    DMSphereConfig,
    SphereDMLoopedLM,
    VCycleFPConfig,
    VCycleUnifiedFPLM,
)


def test_strict_causality_dm_attention() -> None:
    torch.manual_seed(0)
    mod = DMSphereAttention(d_model=48, n_heads=3, use_dm=True, dm_rank=4)
    mod.eval()
    x = torch.randn(2, 13, 48)
    for t in (0, 3, 6, 11):
        with torch.no_grad():
            y0 = mod(x)
            xp = x.clone()
            xp[:, t + 1 :] = xp[:, t + 1 :] + 3.0 * torch.randn_like(xp[:, t + 1 :])
            y1 = mod(xp)
        diff = float((y0[:, : t + 1] - y1[:, : t + 1]).abs().max().item())
        assert diff == 0.0, f"Fuite causale DMSphereAttention à t={t}: {diff}"


def test_strict_causality_vcycle_intra_and_inter_block() -> None:
    torch.manual_seed(1)
    vc = CausalSphereVCycle(d_model=48, n_heads=3, d_sphere=16, block_size=4)
    vc.eval()
    for seq_len in (1, 3, 4, 11, 16, 44, 45):
        st = F.normalize(torch.randn(2, seq_len, 3, 16), p=2.0, dim=-1)
        x0 = F.normalize(torch.randn(2, seq_len, 3, 16), p=2.0, dim=-1)
        # Vérifie y compris à l'intérieur du bloc 0 (t=0) et aux frontières de blocs
        cutoffs = sorted({0, min(seq_len - 1, 2), min(seq_len - 1, 4), seq_len - 2})
        for t in cutoffs:
            if t < 0 or t >= seq_len - 1:
                continue
            with torch.no_grad():
                y0 = vc(st, dt=0.5, x0=x0)
                st_p, x0_p = st.clone(), x0.clone()
                st_p[:, t + 1 :] = F.normalize(torch.randn_like(st_p[:, t + 1 :]), p=2.0, dim=-1)
                x0_p[:, t + 1 :] = F.normalize(torch.randn_like(x0_p[:, t + 1 :]), p=2.0, dim=-1)
                y1 = vc(st_p, dt=0.5, x0=x0_p)
            diff = float((y0[:, : t + 1] - y1[:, : t + 1]).abs().max().item())
            assert diff == 0.0, f"Fuite causale CausalSphereVCycle T={seq_len} t={t}: {diff}"


def test_strict_causality_looped_models() -> None:
    torch.manual_seed(2)
    dm_lm = SphereDMLoopedLM(
        DMSphereConfig(
            vocab_size=8, d_model=48, n_blocks_per_iter=2, n_heads=3, d_ff=96, d_sphere=16
        )
    ).eval()
    vc_lm = VCycleUnifiedFPLM(
        VCycleFPConfig(
            vocab_size=8,
            d_model=48,
            n_blocks_per_iter=2,
            n_heads=3,
            d_ff=96,
            d_sphere=16,
            block_size=4,
            chunk_size=8,
        )
    ).eval()
    for name, model in (("SphereDMLoopedLM", dm_lm), ("VCycleUnifiedFPLM", vc_lm)):
        emb = torch.randn(2, 13, 48)
        for t in (0, 3, 4, 7, 11):
            with torch.no_grad():
                y0 = model.forward_equilibrium(k_iters=4, grad_iters=0, inputs_embeds=emb).logits
                emb_p = emb.clone()
                emb_p[:, t + 1 :] = emb_p[:, t + 1 :] + 3.0 * torch.randn_like(emb_p[:, t + 1 :])
                y1 = model.forward_equilibrium(k_iters=4, grad_iters=0, inputs_embeds=emb_p).logits
            diff = float((y0[:, : t + 1] - y1[:, : t + 1]).abs().max().item())
            assert diff == 0.0, f"Fuite causale {name} à t={t}: {diff}"


def test_sphere_norm_drift_at_k40() -> None:
    torch.manual_seed(3)
    emb = torch.randn(2, 17, 48)
    for name, model in (
        (
            "SphereDM",
            SphereDMLoopedLM(
                DMSphereConfig(
                    vocab_size=8,
                    d_model=48,
                    n_blocks_per_iter=2,
                    n_heads=3,
                    d_ff=96,
                    d_sphere=16,
                    use_dm=True,
                )
            ),
        ),
        (
            "SphereSym",
            SphereDMLoopedLM(
                DMSphereConfig(
                    vocab_size=8,
                    d_model=48,
                    n_blocks_per_iter=2,
                    n_heads=3,
                    d_ff=96,
                    d_sphere=16,
                    use_dm=False,
                )
            ),
        ),
        (
            "VCycle",
            VCycleUnifiedFPLM(
                VCycleFPConfig(
                    vocab_size=8,
                    d_model=48,
                    n_blocks_per_iter=2,
                    n_heads=3,
                    d_ff=96,
                    d_sphere=16,
                    block_size=4,
                    chunk_size=8,
                )
            ),
        ),
    ):
        model.eval()
        with torch.no_grad():
            eq = model.forward_equilibrium(k_iters=40, grad_iters=0, inputs_embeds=emb)
        assert eq.max_sphere_drift is not None
        assert eq.max_sphere_drift < 1e-5, f"{name} drift K=40: {eq.max_sphere_drift}"
        assert torch.isfinite(eq.logits).all(), f"{name} logits non finis à K=40"


def test_dm_antisymmetry_and_gradients() -> None:
    torch.manual_seed(4)
    attn = DMSphereAttention(d_model=48, n_heads=3, use_dm=True, dm_rank=4)
    s_hat = F.normalize(torch.randn(2, 3, 12, 16), p=2.0, dim=-1)
    m = attn.dm_logits(s_hat)
    skew_err = float((m + m.transpose(-2, -1)).abs().max().item())
    diag_err = float(torch.diagonal(m, dim1=-2, dim2=-1).abs().max().item())
    assert skew_err < 1e-6, f"Erreur antisymétrie DM : {skew_err}"
    assert diag_err < 1e-6, f"Diagonale DM non nulle : {diag_err}"

    # Vérification directe s_i^T A_h s_j = -s_j^T A_h s_i sur la matrice explicite A_h
    u_hat, v_hat, beta = attn.dm_factors()
    for h in range(attn.n_heads):
        a_h = (beta[h] / (2.0**0.5)) * (u_hat[h] @ v_hat[h].T - v_hat[h] @ u_hat[h].T)
        lhs = s_hat[0, h] @ a_h @ s_hat[0, h].T
        err = float((lhs - m[0, h]).abs().max().item())
        assert err < 1e-6, f"Divergence matrice explicite A_h tête {h}: {err}"

    # Gradients finis et non nuls sur dm_u, dm_v, dm_raw_beta
    x = torch.randn(2, 12, 48, requires_grad=True)
    loss = attn(x).pow(2).sum()
    loss.backward()
    assert attn.dm_u is not None and attn.dm_v is not None and attn.dm_raw_beta is not None
    for name, p in (
        ("dm_u", attn.dm_u),
        ("dm_v", attn.dm_v),
        ("dm_raw_beta", attn.dm_raw_beta),
    ):
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Grad invalide sur {name}"
        assert float(p.grad.abs().sum().item()) > 0.0, f"Grad nul sur {name}"


def test_vcycle_length_invariance_non_multiple_of_b() -> None:
    torch.manual_seed(5)
    vc = CausalSphereVCycle(d_model=48, n_heads=3, d_sphere=16, block_size=4)
    vc.eval()
    st_45 = F.normalize(torch.randn(2, 45, 3, 16), p=2.0, dim=-1)
    x0_45 = F.normalize(torch.randn(2, 45, 3, 16), p=2.0, dim=-1)
    with torch.no_grad():
        y_44 = vc(st_45[:, :44], dt=0.5, x0=x0_45[:, :44])
        y_45 = vc(st_45, dt=0.5, x0=x0_45)
    assert y_44.shape == (2, 44, 3, 16)
    assert y_45.shape == (2, 45, 3, 16)
    diff = float((y_44 - y_45[:, :44]).abs().max().item())
    assert diff < 1e-6, f"Invariance T=44 vs T=45 (B=4) violée : {diff}"

    # Vérifie que les gradients du V-Cycle passent proprement sans NaN même pour T=45
    vc.train()
    st_g = st_45.clone().requires_grad_(True)
    vc(st_g, dt=0.5, x0=x0_45).pow(2).sum().backward()
    for name, p in vc.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Grad invalide VCycle.{name}"
    assert st_g.grad is not None and torch.isfinite(st_g.grad).all()
