"""Tests unitaires `N0` stricts pour `oracle/geodesic_fixed_point.py` (zéro mock)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from oracle.geodesic_fixed_point import (
    GeodesicFixedPointLM,
    GeodesicFPConfig,
    LoopedModdedGPTLM,
)
from oracle.unified_od_lm import ModdedNanoGPTConfig


def _make_gk_model(seed: int = 0) -> GeodesicFixedPointLM:
    cfg = GeodesicFPConfig(
        vocab_size=32,
        d_model=64,
        n_blocks_per_iter=2,
        n_heads=4,
        d_ff=128,
        d_sphere=32,
        chunk_size=16,
        parallel_block=True,
        use_x0_skip=True,
        dt_step=0.25,
        lam_fp=0.1,
        use_triton=False,
        use_conv=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return GeodesicFixedPointLM(cfg)


def _make_gpt_model(seed: int = 0) -> LoopedModdedGPTLM:
    cfg = ModdedNanoGPTConfig(
        vocab_size=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=64,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return LoopedModdedGPTLM(cfg, lam_fp=0.1)


def _sample_ids(seed: int = 123, bsz: int = 4, seq_len: int = 24) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 32, (bsz, seq_len), generator=g, dtype=torch.long)


def test_sphere_norm_invariance_over_64_loops() -> None:
    """La norme sur `S^{d_s-1}` reste invariante (`drift < 1e-4`) après `k_iters=64`."""
    model = _make_gk_model(0).eval()
    ids = _sample_ids(7, bsz=2, seq_len=20)
    out = model.forward_equilibrium(ids, k_iters=64, grad_iters=0, return_trace=True)
    assert out.max_sphere_drift is not None
    assert out.max_sphere_drift < 1e-4
    assert out.vel_trace is not None and len(out.vel_trace) == 64
    assert torch.isfinite(out.logits).all()


def test_truncated_backprop_o1_memory_and_exact_warm_match() -> None:
    """`grad_iters=2` à `k_iters=12` donne des gradients finis non nuls et égale un warm détaché."""
    model = _make_gk_model(1).train()
    ids = _sample_ids(11, bsz=3, seq_len=16)
    targets = _sample_ids(12, bsz=3, seq_len=16)

    out = model.forward_equilibrium(ids, k_iters=12, grad_iters=2, return_trace=True)
    loss = (
        F.cross_entropy(out.logits.reshape(-1, 32), targets.reshape(-1))
        + model.cfg.lam_fp * out.final_vel
    )
    loss.backward()  # type: ignore[no-untyped-call]
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Gradient manquant sur {name}"
        assert torch.isfinite(p.grad).all(), f"NaN/Inf sur {name}"
    for i, blk in enumerate(model.blocks):
        blk_grad_norm = sum(
            float(p.grad.abs().sum().item()) for p in blk.parameters() if p.grad is not None
        )
        assert blk_grad_norm > 0.0, f"Gradient nul sur bloc {i}"

    # Vérifie la parité exacte avec une exécution manuelle 10 warm + detach + 2 grad
    model.eval()
    with torch.no_grad():
        x0 = model._init_state(ids)
        st = x0
        for _ in range(10):
            st = model._iter_blocks(st, x0, model.cfg.dt_step)
        st = st.detach()
        x0_d = x0.detach()
        for _ in range(2):
            st = model._iter_blocks(st, x0_d, model.cfg.dt_step)
        ref_logits = model._readout_logits(st)
    assert (out.logits.detach() - ref_logits).abs().max().item() < 1e-6


def test_adaptive_zero_eps_matches_equilibrium() -> None:
    """`forward_adaptive(eps_halt=0.0)` correspond exactement à `forward_equilibrium(k_iters=k_max)`."""
    for model in (_make_gk_model(2).eval(), _make_gpt_model(2).eval()):
        ids = _sample_ids(21, bsz=3, seq_len=18)
        eq = model.forward_equilibrium(ids, k_iters=8, grad_iters=0, return_trace=True)
        ad = model.forward_adaptive(ids, k_min=2, k_max=8, eps_halt=0.0)
        assert (ad.logits - eq.logits).abs().max().item() < 1e-5
        assert torch.equal(ad.k_used, torch.full((3,), 8, dtype=torch.long))
        assert tuple(ad.vel_trace.shape) == (8, 3)
        if isinstance(model, GeodesicFixedPointLM):
            assert ad.max_sphere_drift is not None and ad.max_sphere_drift < 1e-4
        else:
            assert ad.max_sphere_drift is None


def test_adaptive_early_halt_freezes_without_cross_batch_leak() -> None:
    """Un échantillon arrêté tôt reste figé bit-à-bit sans perturber les autres éléments du lot."""
    for model in (_make_gk_model(3).eval(), _make_gpt_model(3).eval()):
        ids = _sample_ids(31, bsz=3, seq_len=16)
        # Seuil très large : tout le lot s'arrête exactement à k_min=2.
        ad_stop2 = model.forward_adaptive(ids, k_min=2, k_max=10, eps_halt=10.0)
        eq2 = model.forward_equilibrium(ids, k_iters=2, grad_iters=0)
        assert torch.equal(ad_stop2.k_used, torch.full((3,), 2, dtype=torch.long))
        assert (ad_stop2.logits - eq2.logits).abs().max().item() < 1e-5

        # Isolation d'un seul élément arrêté tôt face à deux éléments poursuivant jusqu'à k_max.
        ids_mix = ids.clone()
        ids_mix[0] = ids_mix[0, 0]  # Séquence uniforme -> dynamique distincte
        ad_full = model.forward_adaptive(ids_mix, k_min=2, k_max=8, eps_halt=0.0)
        # Calibre un seuil qui arrête uniquement la vitesse minimale à step=2.
        v2 = ad_full.vel_trace[1]
        order = torch.argsort(v2)
        lo, hi = float(v2[order[0]].item()), float(v2[order[1]].item())
        assert hi > lo, "Les vitesses du lot doivent être distinctes pour tester l'isolation"
        eps = 0.5 * (lo + hi)

        ad_mix = model.forward_adaptive(ids_mix, k_min=2, k_max=8, eps_halt=eps)
        idx_fast = int(order[0].item())
        idx_slow = int(order[1].item())
        assert int(ad_mix.k_used[idx_fast].item()) == 2
        assert int(ad_mix.k_used[idx_slow].item()) > 2
        # L'échantillon rapide arrêté à k=2 est exactement égal à son évaluation à k=2 seul.
        eq2_fast = model.forward_equilibrium(
            ids_mix[idx_fast : idx_fast + 1], k_iters=2, grad_iters=0
        )
        assert (ad_mix.logits[idx_fast] - eq2_fast.logits[0]).abs().max().item() < 1e-5
        # L'échantillon lent ne doit pas être altéré par l'arrêt du rapide (vitesse identique au pas k).
        k_slow = int(ad_mix.k_used[idx_slow].item())
        eq_slow = model.forward_equilibrium(
            ids_mix[idx_slow : idx_slow + 1], k_iters=k_slow, grad_iters=0
        )
        assert (ad_mix.logits[idx_slow] - eq_slow.logits[0]).abs().max().item() < 1e-5


def test_deterministic_fork_rng_seeding() -> None:
    """Deux initialisations via `fork_rng` avec la même graine sont bit-à-bit identiques."""
    ids = _sample_ids(41, bsz=2, seq_len=16)
    g1 = _make_gk_model(99).eval()
    g2 = _make_gk_model(99).eval()
    out1 = g1.forward_equilibrium(ids, k_iters=6, grad_iters=0)
    out2 = g2.forward_equilibrium(ids, k_iters=6, grad_iters=0)
    assert torch.equal(out1.logits, out2.logits)

    m1 = _make_gpt_model(99).eval()
    m2 = _make_gpt_model(99).eval()
    mout1 = m1.forward_equilibrium(ids, k_iters=6, grad_iters=0)
    mout2 = m2.forward_equilibrium(ids, k_iters=6, grad_iters=0)
    assert torch.equal(mout1.logits, mout2.logits)


def test_looped_modded_gpt_parity_and_finite_grads() -> None:
    """`LoopedModdedGPTLM` respecte la rétropropagation tronquée avec gradients finis non nuls."""
    model = _make_gpt_model(5).train()
    ids = _sample_ids(51, bsz=3, seq_len=16)
    targets = _sample_ids(52, bsz=3, seq_len=16)

    out = model.forward_equilibrium(ids, k_iters=10, grad_iters=2, return_trace=True)
    assert out.max_sphere_drift is None
    assert out.vel_trace is not None and len(out.vel_trace) == 10

    loss = (
        F.cross_entropy(out.logits.reshape(-1, 32), targets.reshape(-1))
        + model.lam_fp * out.final_vel
    )
    loss.backward()  # type: ignore[no-untyped-call]
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Gradient manquant sur {name}"
        assert torch.isfinite(p.grad).all(), f"NaN/Inf sur {name}"
    for i, blk in enumerate(model.core.blocks):
        blk_grad_norm = sum(
            float(p.grad.abs().sum().item()) for p in blk.parameters() if p.grad is not None
        )
        assert blk_grad_norm > 0.0, f"Gradient nul sur bloc GPT {i}"

    # Parité à k_iters=1 avec ModdedNanoGPTCore.forward
    model.eval()
    with torch.no_grad():
        eq1 = model.forward_equilibrium(ids, k_iters=1, grad_iters=0)
        core_out = model.core(ids)
    assert (eq1.logits - core_out).abs().max().item() < 1e-6


def test_vel_sq_is_invariant_to_d_sphere() -> None:
    """`_vel_sq` vaut exactement `2(1 - cos θ)` quelle que soit la dimension `d_sphere`."""
    theta = 0.63
    expected = 2.0 * (1.0 - math.cos(theta))
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    for d_sphere in (4, 16, 32, 64, 128):
        prev = torch.zeros(2, 5, 3, d_sphere, dtype=torch.float32)
        nxt = torch.zeros(2, 5, 3, d_sphere, dtype=torch.float32)
        prev[..., 0] = 1.0
        nxt[..., 0] = cos_t
        nxt[..., 1] = sin_t
        vel_sq = GeodesicFixedPointLM._vel_sq(nxt, prev)
        assert tuple(vel_sq.shape) == (2, 5)
        assert (vel_sq - expected).abs().max().item() < 1e-6
    # Cas antipodal et identité
    p = torch.zeros(1, 2, 4, 32)
    p[..., 0] = 1.0
    assert GeodesicFixedPointLM._vel_sq(p, p).abs().max().item() < 1e-6
    assert (GeodesicFixedPointLM._vel_sq(-p, p) - 4.0).abs().max().item() < 1e-6


def test_logits_prev_matches_previous_iteration() -> None:
    """`logits_prev` égale `forward_equilibrium(k_iters - 1).logits` quand `k, grad >= 2`."""
    ids = _sample_ids(61, bsz=3, seq_len=16)
    targets = _sample_ids(62, bsz=3, seq_len=16)
    for model in (_make_gk_model(6), _make_gpt_model(6)):
        model.eval()
        eq5 = model.forward_equilibrium(ids, k_iters=5, grad_iters=3)
        eq4 = model.forward_equilibrium(ids, k_iters=4, grad_iters=0)
        assert eq5.logits_prev is not None
        assert (eq5.logits_prev - eq4.logits).abs().max().item() < 1e-5
        assert eq4.logits_prev is None

        eq2 = model.forward_equilibrium(ids, k_iters=2, grad_iters=2)
        eq1 = model.forward_equilibrium(ids, k_iters=1, grad_iters=0)
        assert eq2.logits_prev is not None
        assert (eq2.logits_prev - eq1.logits).abs().max().item() < 1e-5
        assert eq1.logits_prev is None
        assert model.forward_equilibrium(ids, k_iters=4, grad_iters=1).logits_prev is None
        assert model.forward_equilibrium(ids, k_iters=1, grad_iters=2).logits_prev is None

        model.train()
        model.zero_grad(set_to_none=True)
        out = model.forward_equilibrium(ids, k_iters=4, grad_iters=2)
        assert out.logits_prev is not None
        loss = 0.5 * (
            F.cross_entropy(out.logits_prev.reshape(-1, 32), targets.reshape(-1))
            + F.cross_entropy(out.logits.reshape(-1, 32), targets.reshape(-1))
        )
        loss.backward()  # type: ignore[no-untyped-call]
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Grad invalide sur {name}"
