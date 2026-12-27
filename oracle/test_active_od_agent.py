"""Tests déterministes `N0` pour `oracle/active_od_agent.py` (zéro mock)."""

from __future__ import annotations

import math

import torch
from oracle.active_od_agent import (
    ActiveODConfig,
    ActiveUnifiedODAgent,
    FixedShareDirichletMemory,
    RolloutForecast,
    clone_decode_states,
    compute_epistemic_jsd,
)
from torch import Tensor


def _make_agent(seed: int = 0) -> ActiveUnifiedODAgent:
    cfg = ActiveODConfig(
        vocab_size=16,
        out_vocab_size=6,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        d_sphere=16,
        chunk_size=8,
        use_conv=False,
        k_heads=4,
    )
    return ActiveUnifiedODAgent(cfg, seed=seed)


def test_kraft_exact_on_heads_and_mean() -> None:
    """Chaque tête `p^{(k)}` et `p_bar` vérifient `|sum - 1| < 1e-6` et `IG >= 0`."""
    agent = _make_agent(seed=0)
    fc = agent.fork_rollout(
        agent.init_states(1), torch.tensor([1, 2, 3, 4]), use_episodic_mem=False
    )
    assert float((fc.probs_k.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6
    assert float((fc.p_bar.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6
    assert bool((fc.ig_jsd >= 0.0).all().item())


def test_noisy_tv_algebraic_immunity() -> None:
    """`Uniform(V)` => `H = log(V)` et `IG = 0` ; désaccord fort => `IG > 0.5`."""
    v_out = 6
    unif = torch.full((1, 4, v_out), 1.0 / float(v_out))
    p_bar_u, h_tot_u, h_alea_u, ig_u = compute_epistemic_jsd(unif)
    assert abs(float(p_bar_u.sum().item()) - 1.0) < 1e-6
    assert abs(float(h_tot_u.item()) - math.log(float(v_out))) < 1e-5
    assert abs(float(h_alea_u.item()) - math.log(float(v_out))) < 1e-5
    assert float(ig_u.item()) < 1e-6
    disagree = torch.zeros((1, 4, v_out))
    for k in range(4):
        disagree[0, k, k] = 1.0
    assert float(compute_epistemic_jsd(disagree)[3].item()) > 0.5


def test_fork_rollout_non_mutating_and_parity() -> None:
    """`fork_rollout` ne mute pas `states` et égale `step_decode` (`< 1e-5`)."""
    agent = _make_agent(seed=3)
    with torch.no_grad():
        _, _, states = agent.backbone.step_decode(torch.tensor([2]), agent.init_states(1))
    snapshot = clone_decode_states(states)
    cands = torch.tensor([1, 5, 7, 9])
    fc = agent.fork_rollout(states, cands, use_episodic_mem=False)
    for orig, snap in zip(states, snapshot, strict=True):
        assert float((orig.s_mat - snap.s_mat).abs().max().item()) == 0.0
    with torch.no_grad():
        for i in range(int(cands.shape[0])):
            _, h_ref, st_ref = agent.backbone.step_decode(
                cands[i : i + 1], clone_decode_states(snapshot)
            )
            assert float((fc.hidden[i] - h_ref[0]).abs().max().item()) < 1e-5
            for s_b, s_r in zip(fc.next_states, st_ref, strict=True):
                assert float((s_b.s_mat[i] - s_r.s_mat[0]).abs().max().item()) < 1e-5


def test_emergence_abstain_ask_act_without_thresholds() -> None:
    """L'unique `argmax [E[U] + λ·IG]` produit `abstain`, `ask`, puis `act` sans `if/else`."""
    agent = _make_agent(seed=7)
    states = agent.init_states(1)
    cands = torch.tensor([0, 1, 2, 3])
    base = agent.fork_rollout(states, cands, use_episodic_mem=False)

    def _util(p_bar: Tensor, action: int) -> float:
        return 0.0 if action == 3 else (-0.3 if action == 2 else 7.0 * float(p_bar[action]) - 5.0)

    def _ov(pk: Tensor, ig: Tensor) -> RolloutForecast:
        return RolloutForecast(
            pk, pk.mean(-2), base.h_total, base.h_alea, ig, base.hidden, base.next_states
        )

    p_unc = torch.full((4, 4, 6), 1.0 / 6.0)
    assert (
        agent.select_action(
            states, cands, _util, 1.0, forecast_override=_ov(p_unc, torch.zeros(4))
        ).chosen_action
        == 3
    )
    p_amb = torch.zeros((4, 4, 6))
    p_amb[:, :, :2] = 0.5
    ig_amb = torch.tensor([0.0, 0.0, math.log(2.0), 0.0])
    assert (
        agent.select_action(
            states, cands, _util, 1.0, forecast_override=_ov(p_amb, ig_amb)
        ).chosen_action
        == 2
    )
    p_conf = torch.full((4, 4, 6), 0.04 / 5.0)
    p_conf[:, :, 0] = 0.96
    assert (
        agent.select_action(
            states, cands, _util, 1.0, forecast_override=_ov(p_conf, torch.zeros(4))
        ).chosen_action
        == 0
    )


def test_fixed_share_b7_local_switch() -> None:
    """`Bayes_2L` détecte en 1 pas, bascule en 2, `BWT = 0` sur les autres clés."""
    mem = FixedShareDirichletMemory(out_vocab_size=8, alpha_0=0.15, alpha_fs=0.05)
    for k in range(8):
        for _ in range(10):
            mem.update((k, 0), k)
    p_intact_pre, _, _ = mem.predict((3, 0))
    assert mem.update((0, 0), 7) > 0.30
    assert mem.update((0, 0), 7) > 0.70
    assert mem.update((0, 0), 7) >= 0.85
    p_flipped, _, _ = mem.predict((0, 0))
    assert int(torch.argmax(p_flipped).item()) == 7
    p_intact_post, _, _ = mem.predict((3, 0))
    assert float((p_intact_pre - p_intact_post).abs().max().item()) == 0.0
