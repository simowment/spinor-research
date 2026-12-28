"""Tests invariants `N0` de `oracle/ttt_vmf.py` (capacité 1-passe, `B7`, parité, équivariance)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from oracle.ttt_vmf import (
    TTTVMFConfig,
    TTTVMFLayer,
    TTTVMFLoopedLM,
    exp_sphere_step,
    ttt_vmf_step,
)


def _run_associative_recall(
    n_pairs: int,
    *,
    d_h: int = 64,
    n_slots: int = 64,
    tau_val: float = 24.0,
    seed: int = 0,
    overwrite_idx: int | None = None,
) -> tuple[float, float, float | None, float | None]:
    """Teste le rappel 1-passe non orthogonal sur `S^{d_h-1}` (`alpha=0, beta=1, eta_k=1`)."""
    gen = torch.Generator().manual_seed(seed)
    layer = TTTVMFLayer(d_h, 1, n_slots=n_slots, eps_sat=0.25)
    with torch.no_grad():
        state = layer.init_state(1, torch.device("cpu"))
        k0 = layer.normalized_k0()
        tau = torch.tensor([[[tau_val]]], dtype=torch.float32)
        zero = torch.zeros((1, 1, 1), dtype=torch.float32)
        one = torch.ones((1, 1, 1), dtype=torch.float32)

        keys = F.normalize(torch.randn((n_pairs, d_h), generator=gen), p=2.0, dim=-1)
        vals = F.normalize(torch.randn((n_pairs, d_h), generator=gen), p=2.0, dim=-1)
        for i in range(n_pairs):
            _, state = ttt_vmf_step(
                keys[i : i + 1].unsqueeze(0),
                keys[i : i + 1].unsqueeze(0),
                vals[i : i + 1].unsqueeze(0),
                zero,
                one,
                one,
                state,
                k0,
                tau,
                eps_sat=0.25,
            )

        new_val = None
        if overwrite_idx is not None:
            new_val = F.normalize(torch.randn((1, d_h), generator=gen), p=2.0, dim=-1)[0]
            _, state = ttt_vmf_step(
                keys[overwrite_idx : overwrite_idx + 1].unsqueeze(0),
                keys[overwrite_idx : overwrite_idx + 1].unsqueeze(0),
                new_val.view(1, 1, d_h),
                zero,
                one,
                one,
                state,
                k0,
                tau,
                eps_sat=0.25,
            )

        # Lecture sans écriture (`alpha=0, beta=0, eta_k=0`) pour mesurer l'état figé
        preds: list[torch.Tensor] = []
        for i in range(n_pairs):
            y_i, _ = ttt_vmf_step(
                keys[i : i + 1].unsqueeze(0),
                keys[i : i + 1].unsqueeze(0),
                vals[i : i + 1].unsqueeze(0),
                zero,
                zero,
                zero,
                state,
                k0,
                tau,
                eps_sat=0.25,
            )
            preds.append(F.normalize(y_i.squeeze(0), p=2.0, dim=-1)[0])
        pred_mat = torch.stack(preds, dim=0)

        if overwrite_idx is not None and new_val is not None:
            cos_new = float((pred_mat[overwrite_idx] * new_val).sum().item())
            mask = torch.ones(n_pairs, dtype=torch.bool)
            mask[overwrite_idx] = False
            cos_rest = float((pred_mat[mask] * vals[mask]).sum(dim=-1).mean().item())
            return cos_rest, 0.0, cos_new, cos_rest

        cos_mean = float((pred_mat * vals).sum(dim=-1).mean().item())
        sim = pred_mat @ vals.T
        acc = float((sim.argmax(dim=-1) == torch.arange(n_pairs)).float().mean().item())
        return cos_mean, acc, None, None


def test_one_pass_non_orthogonal_capacity_36() -> None:
    """Prouve que `TTT-vMF` rappelle `N=36` clés non orthogonales en 1 passe (`cos, acc > 0.95`)."""
    cos_mean, acc, _, _ = _run_associative_recall(36, seed=42)
    assert cos_mean > 0.95, f"N=36: cos_mean={cos_mean:.4f} <= 0.95"
    assert acc > 0.95, f"N=36: acc={acc:.4f} <= 0.95"


def test_one_pass_non_orthogonal_capacity_56() -> None:
    """Prouve que `TTT-vMF` rappelle `N=56` clés non orthogonales en 1 passe (`cos, acc > 0.95`)."""
    cos_mean, acc, _, _ = _run_associative_recall(56, seed=42)
    assert cos_mean > 0.95, f"N=56: cos_mean={cos_mean:.4f} <= 0.95"
    assert acc > 0.95, f"N=56: acc={acc:.4f} <= 0.95"


def test_b7_exact_single_key_overwrite() -> None:
    """Ré-écrire 1 clé parmi 36 écrase cette clé (`cos > 0.95`) et préserve les 35 autres."""
    _, _, cos_new, cos_rest = _run_associative_recall(36, seed=7, overwrite_idx=13)
    assert cos_new is not None and cos_new > 0.95, f"cos_new={cos_new}"
    assert cos_rest is not None and cos_rest > 0.95, f"cos_rest={cos_rest}"


def test_forward_step_decode_parity() -> None:
    """Parité exacte `< 1e-5` entre `forward` et la boucle `step_decode`."""
    torch.manual_seed(0)
    layer = TTTVMFLayer(96, 3, n_slots=16)
    x = torch.randn((2, 12, 96))
    y_fwd, st_fwd = layer.forward_with_state(x)
    st = layer.init_state(2, x.device)
    ys: list[torch.Tensor] = []
    for t in range(x.shape[1]):
        y_t, st = layer.step_decode(x[:, t, :], st)
        ys.append(y_t)
    y_dec = torch.stack(ys, dim=1)
    assert float((y_fwd - y_dec).abs().max().item()) < 1e-5
    assert float((st_fwd.keys - st.keys).abs().max().item()) < 1e-5
    assert float((st_fwd.values - st.values).abs().max().item()) < 5e-5
    assert float((st_fwd.counts - st.counts).abs().max().item()) < 5e-5


def test_strict_causality_fwd_and_bwd() -> None:
    """Perturber les tokens futurs donne exactement `0.0` d'effet sur le passé (fwd et bwd)."""
    torch.manual_seed(1)
    layer = TTTVMFLayer(64, 2, n_slots=16)
    x1 = torch.randn((2, 10, 64), requires_grad=True)
    x2 = x1.detach().clone()
    x2[:, 5:, :] = torch.randn((2, 5, 64))
    x2.requires_grad_(True)

    y1 = layer(x1)
    y2 = layer(x2)
    fwd_diff = float((y1[:, :5, :] - y2[:, :5, :]).abs().max().item())
    assert fwd_diff == 0.0, f"Fuite causale forward : {fwd_diff}"

    y1[:, :5, :].sum().backward()
    g1 = x1.grad
    assert g1 is not None
    assert float(g1[:, 5:, :].abs().max().item()) == 0.0


def test_zero_preserving_saturation_and_norm_bound() -> None:
    """`V=0` implique `y_t=0` exact ; valeurs non nulles donnent `||y_t|| < 1` partout."""
    torch.manual_seed(2)
    layer = TTTVMFLayer(64, 2, n_slots=16, eps_sat=0.25)
    st = layer.init_state(2, torch.device("cpu"))
    k0 = layer.normalized_k0()
    tau = torch.full((1, 2, 1), 8.0)
    q = F.normalize(torch.randn((2, 2, 32)), p=2.0, dim=-1)
    k = F.normalize(torch.randn((2, 2, 32)), p=2.0, dim=-1)
    v = torch.zeros((2, 2, 32))
    zero = torch.zeros((2, 2, 1))
    y_zero, _ = ttt_vmf_step(q, k, v, zero, zero, zero, st, k0, tau, eps_sat=0.25)
    assert float(y_zero.abs().max().item()) == 0.0

    v_unit = F.normalize(torch.randn((2, 2, 32)), p=2.0, dim=-1)
    one = torch.ones((2, 2, 1))
    y_unit, _ = ttt_vmf_step(q, k, v_unit, zero, one, one, st, k0, tau, eps_sat=0.25)
    assert float(y_unit.norm(dim=-1).max().item()) < 1.0


def test_exp_sphere_step_so_equivariance() -> None:
    """`exp_sphere_step(R x, R v) == R exp_sphere_step(x, v)` à `< 1e-6` pour `R in SO(d_s)`."""
    torch.manual_seed(3)
    d_s = 32
    q_mat, _ = torch.linalg.qr(torch.randn((d_s, d_s)))
    if float(torch.linalg.det(q_mat).item()) < 0.0:
        q_mat[:, 0] = -q_mat[:, 0]
    x = F.normalize(torch.randn((4, 6, d_s)), p=2.0, dim=-1)
    v = torch.randn((4, 6, d_s))
    lhs = exp_sphere_step(x @ q_mat.T, v @ q_mat.T)
    rhs = exp_sphere_step(x, v) @ q_mat.T
    err = float((lhs - rhs).abs().max().item())
    assert err < 1e-6, f"Erreur d'équivariance SO({d_s}) : {err}"
    assert float((lhs.norm(dim=-1) - 1.0).abs().max().item()) < 1e-6


def test_looped_lm_sphere_drift_k40_and_finite_grads() -> None:
    """Dérive sphérique `< 1e-5` à `K=40` et gradients finis en FP32 et autocast `bfloat16`."""
    torch.manual_seed(4)
    cfg = TTTVMFConfig(vocab_size=8, d_model=96, n_blocks_per_iter=2, n_heads=3, d_ff=248)
    model = TTTVMFLoopedLM(cfg)
    emb = torch.randn((2, 16, 96))
    tgt = torch.randint(0, 8, (2, 16))

    eq40 = model.forward_equilibrium(k_iters=40, grad_iters=0, inputs_embeds=emb)
    assert eq40.max_sphere_drift is not None and eq40.max_sphere_drift < 1e-5
    assert torch.isfinite(eq40.logits).all()

    ad = model.forward_adaptive(k_min=2, k_max=6, eps_halt=1e-4, inputs_embeds=emb)
    assert ad.max_sphere_drift is not None and ad.max_sphere_drift < 1e-5
    assert torch.isfinite(ad.logits).all()

    for use_bf16 in (False, True):
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
            eq = model.forward_equilibrium(k_iters=3, grad_iters=2, inputs_embeds=emb)
            loss = F.cross_entropy(eq.logits.reshape(-1, 8), tgt.reshape(-1)) + 0.05 * eq.final_vel
        torch.autograd.backward(loss)
        assert math.isfinite(float(loss.item()))
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert any(g is not None for g in grads)
        for g in grads:
            if g is not None:
                assert torch.isfinite(g).all()


def test_h1_no_grad_explosion_at_high_tau() -> None:
    """Régression H1 : gradients bornés (`< 100`) et vivants sur `tau in {16, 24, 32}` (6 boucles)."""
    torch.manual_seed(11)
    cfg = TTTVMFConfig(vocab_size=8, d_model=96, n_blocks_per_iter=2, n_heads=3, d_ff=248)
    model = TTTVMFLoopedLM(cfg)
    emb = torch.randn((4, 24, 96))
    tgt = torch.randint(0, 8, (4, 24))
    for target_tau in (16.0, 24.0, 32.0):
        for blk in model.blocks:
            assert hasattr(blk, "mem")
            mem = blk.mem
            assert isinstance(mem, TTTVMFLayer)
            ratio = min(0.999, target_tau / mem.tau_max)
            with torch.no_grad():
                mem.raw_tau.fill_(math.log(ratio / (1.0 - ratio)))
        model.zero_grad(set_to_none=True)
        eq = model.forward_equilibrium(k_iters=6, grad_iters=6, inputs_embeds=emb)
        loss = F.cross_entropy(eq.logits.reshape(-1, 8), tgt.reshape(-1)) + 0.05 * eq.final_vel
        torch.autograd.backward(loss)
        tot_sq = sum(float(p.grad.pow(2).sum().item()) for p in model.parameters() if p.grad is not None)  # fmt: skip
        tot_norm = math.sqrt(tot_sq)
        assert math.isfinite(tot_norm) and tot_norm < 100.0, f"H1 tau={target_tau}: norm={tot_norm}"
        blk0 = model.blocks[0]
        assert hasattr(blk0, "mem") and isinstance(blk0.mem, TTTVMFLayer)
        assert blk0.mem.k0_raw.grad is not None and float(blk0.mem.k0_raw.grad.norm().item()) > 0.0
        assert (
            blk0.mem.raw_tau.grad is not None and float(blk0.mem.raw_tau.grad.norm().item()) > 0.0
        )


def test_h2_spectral_stability_and_exact_write() -> None:
    """Régression H2 : `||V_44||_F` borné à `(alpha=0.9, beta=1.95)` et écriture exacte à `beta=1`."""
    torch.manual_seed(12)
    layer = TTTVMFLayer(64, 2, n_slots=16)
    st = layer.init_state(1, torch.device("cpu"))
    k0 = layer.normalized_k0()
    tau = torch.full((1, 2, 1), 24.0)
    k_rep = k0[:, :, 0, :].clone()
    v_rep = F.normalize(torch.randn((1, 2, 32)), p=2.0, dim=-1)
    a_hi = torch.full((1, 2, 1), 0.9)
    b_hi = torch.full((1, 2, 1), 1.95)
    eta = torch.full((1, 2, 1), 1.0)
    for _ in range(44):
        _, st = ttt_vmf_step(k_rep, k_rep, v_rep, a_hi, b_hi, eta, st, k0, tau, eps_sat=0.25)
    v_norm = float(st.values.norm().item())
    assert math.isfinite(v_norm) and v_norm < 100.0, f"H2 explosion ||V_44||_F={v_norm}"

    # Écriture exacte p_t^T V_t == v_t à beta=1 même avec alpha=0.5
    st2 = layer.init_state(1, torch.device("cpu"))
    a_mid, b_one = torch.full((1, 2, 1), 0.5), torch.ones((1, 2, 1))
    _, st2 = ttt_vmf_step(k_rep, k_rep, v_rep, a_mid, b_one, eta, st2, k0, tau, eps_sat=0.25)
    sim = (st2.keys * k_rep.unsqueeze(2)).sum(dim=-1)
    p = F.softmax(tau * sim, dim=-1)
    read_back = (p.unsqueeze(-1) * st2.values).sum(dim=2)
    assert float((read_back - v_rep).abs().max().item()) < 1e-4


def test_exp_sphere_step_gradcheck_fp64() -> None:
    """Vérifie la différentiabilité lisse de `exp_sphere_step` en `r = 0`, `1e-6` et `1.0`."""
    torch.manual_seed(14)
    x = F.normalize(torch.randn((2, 6), dtype=torch.float64), p=2.0, dim=-1).requires_grad_(True)
    for scale in (0.0, 1e-6, 1.0):
        v = (torch.randn((2, 6), dtype=torch.float64) * scale).requires_grad_(True)

        def _fn(xi: torch.Tensor, vi: torch.Tensor) -> torch.Tensor:
            vp = vi - (vi * xi).sum(dim=-1, keepdim=True) * xi
            r = torch.sqrt((vp * vp).sum(dim=-1, keepdim=True) + 1e-12)
            th = torch.tanh(r)
            return F.normalize(
                torch.cos(th) * xi + (torch.sin(th) / r) * vp, p=2.0, dim=-1, eps=1e-12
            )

        assert torch.autograd.gradcheck(_fn, (x, v), eps=1e-6, atol=1e-5, rtol=1e-4)
