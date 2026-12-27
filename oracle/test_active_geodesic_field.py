"""Tests déterministes `N0` pour `ActiveGeodesicField` et `GeodesicLaplaceHead`."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from oracle.active_geodesic_field import ActiveGeodesicField, GeodesicConfig, GeodesicLaplaceHead


def _utility_matrix(v_out: int, u_ok: float = 2.0, u_wrong: float = -5.0) -> torch.Tensor:
    """Construit `[V+1, V]` : lignes `0..V-1` = `do(y)`, ligne `V` = `a_abstain` (`0.0`)."""
    u = torch.full((v_out + 1, v_out), u_wrong, dtype=torch.float32)
    for idx in range(v_out):
        u[idx, idx] = u_ok
    u[v_out].zero_()
    return u


def test_joseph_covariance_matches_exact_ridge_inverse() -> None:
    """La covariance Joseph rang 1 égale `(lam_0 I + r^-1 Φ^T Φ)^-1` (`< 1e-5`, PSD)."""
    v_out, rff_dim, lam_0, r_obs = 6, 64, 0.2, 0.25
    head = GeodesicLaplaceHead(16, v_out, rff_dim=rff_dim, ell=0.8, lam_0=lam_0, seed=3)
    gen = torch.Generator().manual_seed(42)
    us = F.normalize(torch.randn((24, 16), generator=gen), dim=-1)
    phis = []
    for i in range(us.shape[0]):
        phis.append(head.feature_map(us[i]))
        head.update_online(us[i], int(i % v_out), r_obs=r_obs, q_shift=0.0)
    phi_mat = torch.stack(phis, dim=0)
    prec = lam_0 * torch.eye(rff_dim) + (1.0 / r_obs) * (phi_mat.T @ phi_mat)
    sigma_exact = torch.linalg.inv(prec)
    err = float((head.Sigma - sigma_exact).abs().max().item())
    sym_err = float((head.Sigma - head.Sigma.T).abs().max().item())
    min_eig = float(torch.linalg.eigvalsh(head.Sigma).min().item())
    assert err < 1e-5
    assert sym_err < 1e-6
    assert min_eig > 0.0


def test_kraft_bald_evoi_noisy_tv_iid_and_ood_abstain() -> None:
    """`Kraft=1`, `Noisy TV` i.i.d. uniforme sans faux reset dès `t=0`, `EVOI==0` et OOD."""
    v_out, d_in = 8, 32
    head = GeodesicLaplaceHead(d_in, v_out, rff_dim=128, ell=0.6, lam_0=0.50, n_probes=16, seed=7)
    u_mat = _utility_matrix(v_out)
    u_tv = F.normalize(torch.ones((d_in,)), dim=-1)
    u_ood = torch.zeros((d_in,))
    u_ood[0] = 1.0
    u_ood[1] = -1.0
    u_ood = F.normalize(u_ood, dim=-1)
    assert abs(float(torch.dot(u_tv, u_ood).item())) < 1e-5

    # Avant visite, Kraft=1 et BALD strictement positif sur u_tv.
    pk0, pb0, _, _, bald0, sig0, _ = head.predict(u_tv)
    assert float((pk0.sum(-1) - 1.0).abs().max().item()) < 1e-6
    assert float((pb0.sum(-1) - 1.0).abs().max().item()) < 1e-6
    assert float(bald0.item()) > 0.0

    # Visites i.i.d. uniformes sur Noisy TV : vérifie TOUS les pas 0..47 (aucun masquage !).
    noise_gen = torch.Generator().manual_seed(2026)
    deltas_iid: list[float] = []
    max_eu_tv = -1e9
    for _ in range(48):
        y_rnd = int(torch.randint(0, v_out, (1,), generator=noise_gen).item())
        d_sh, _ = head.update_online(u_tv, y_rnd, alpha_fs=0.05, q_shift=10.0)
        deltas_iid.append(d_sh)
        eu_cur = float((head.predict(u_tv)[1] @ u_mat[:v_out].T).max().item())
        max_eu_tv = max(max_eu_tv, eu_cur)
    assert max(deltas_iid) < 0.05
    assert max_eu_tv < 0.3

    pk_tv, pb_tv, _, _, bald_tv, sig_tv, _ = head.predict(u_tv)
    evoi_tv = float(head.compute_evoi(pk_tv, pb_tv, u_mat).item())
    assert float(sig_tv.item()) < float(sig0.item()) * 0.25
    assert float(bald_tv.item()) < float(bald0.item())
    assert evoi_tv == 0.0

    # Sur OOD jamais vu, la tête doit s'abstenir automatiquement via select_action.
    pk_o, pb_o, _, _, bald_o, sig_o, _ = head.predict(u_ood)
    assert float(sig_o.item()) > float(sig_tv.item()) * 5.0
    assert float(bald_o.item()) > float(bald_tv.item())
    cfg = GeodesicConfig(vocab_size=16, out_vocab_size=v_out, d_model=16, d_sphere=8, d_ff=32)
    agent = ActiveGeodesicField(cfg, seed=7)
    choice, _, _, _ = agent.select_action(pk_o, pb_o, u_mat, lam_evoi=0.0)
    assert choice == v_out


def test_b7_local_shift_adapts_fast_with_near_zero_orthogonal_bwt() -> None:
    """Rupture locale `B7` réparée en `<= 3` pas avec `|BWT| < 0.01` sur région orthogonale."""
    v_out, d_in = 8, 32
    head = GeodesicLaplaceHead(d_in, v_out, rff_dim=256, ell=0.55, lam_0=0.50, n_probes=16, seed=11)
    gen = torch.Generator().manual_seed(101)
    q_mat, _ = torch.linalg.qr(torch.randn((d_in, 3), generator=gen))
    u_shift, u_intact = q_mat[:, 0], q_mat[:, 1]

    for _ in range(12):
        head.update_online(u_shift, 1, alpha_fs=0.05, q_shift=10.0)
        head.update_online(u_intact, 5, alpha_fs=0.05, q_shift=10.0)

    p_intact_pre = float(head.predict(u_intact)[1][5].item())
    assert int(head.predict(u_shift)[1].argmax().item()) == 1
    assert p_intact_pre > 0.8

    # Rupture locale : u_shift bascule de 1 -> 6.
    recovered_step: int | None = None
    max_delta = 0.0
    for step in range(1, 6):
        d_sh, _ = head.update_online(u_shift, 6, alpha_fs=0.05, q_shift=10.0)
        max_delta = max(max_delta, d_sh)
        if recovered_step is None and int(head.predict(u_shift)[1].argmax().item()) == 6:
            recovered_step = step

    p_intact_post = float(head.predict(u_intact)[1][5].item())
    assert max_delta > 0.03
    assert recovered_step is not None and recovered_step <= 3
    assert int(head.predict(u_shift)[1].argmax().item()) == 6
    assert int(head.predict(u_intact)[1].argmax().item()) == 5
    assert abs(p_intact_post - p_intact_pre) < 0.01


def test_fork_rollout_multi_parity_non_mutation_and_determinism() -> None:
    """`fork_rollout_multi` (`H=1,3`) non-mutant (`s_mat` + `conv_q/k/v`), exact et déterministe."""
    cfg = GeodesicConfig(
        vocab_size=16,
        out_vocab_size=6,
        d_model=16,
        n_layers=2,
        n_heads=4,
        d_ff=32,
        d_sphere=8,
        chunk_size=8,
        use_conv=True,
        rff_dim=64,
    )
    a1 = ActiveGeodesicField(cfg, seed=5)
    a2 = ActiveGeodesicField(cfg, seed=5)
    u_mat = _utility_matrix(6)
    st1 = a1.init_states(1)
    st2 = a2.init_states(1)
    _, st1 = a1.encode_step(torch.tensor([3]), st1)
    _, st2 = a2.encode_step(torch.tensor([3]), st2)

    snap = [
        (
            s.s_mat.clone(),
            None if s.conv_q is None else s.conv_q.clone(),
            None if s.conv_k is None else s.conv_k.clone(),
            None if s.conv_v is None else s.conv_v.clone(),
        )
        for s in st1
    ]

    for seqs in (
        torch.tensor([0, 2, 5, 9], dtype=torch.long),
        torch.tensor([[1, 2, 3], [4, 0, 2], [7, 5, 1]], dtype=torch.long),
    ):
        fc1 = a1.fork_rollout_multi(st1, seqs, u_mat, lam_evoi=1.0)
        fc2 = a2.fork_rollout_multi(st2, seqs, u_mat, lam_evoi=1.0)
        # Non-mutation stricte de s_mat et des tampons conv_q/k/v.
        for (ps, pq, pk, pv), cur in zip(snap, st1, strict=True):
            assert float((ps - cur.s_mat).abs().max().item()) == 0.0
            for pre_c, cur_c in ((pq, cur.conv_q), (pk, cur.conv_k), (pv, cur.conv_v)):
                assert (pre_c is None) == (cur_c is None)
                if pre_c is not None and cur_c is not None:
                    assert float((pre_c - cur_c).abs().max().item()) == 0.0
        # Déterminisme strict entre deux instances de même graine.
        assert float((fc1.p_bar - fc2.p_bar).abs().max().item()) == 0.0
        assert float((fc1.evoi - fc2.evoi).abs().max().item()) == 0.0
        # Parité exacte avec step_decode séquentiel branche par branche.
        s2d = seqs.unsqueeze(1) if seqs.ndim == 1 else seqs
        for br in range(s2d.shape[0]):
            st_ref = a1.init_states(1)
            _, st_ref = a1.encode_step(torch.tensor([3]), st_ref)
            u_ref = torch.empty(0)
            for t in range(s2d.shape[1]):
                u_ref, st_ref = a1.encode_step(s2d[br, t : t + 1], st_ref)
            p_ref = a1.geodesic.predict(u_ref)[1][0]
            assert float((fc1.p_bar[br] - p_ref).abs().max().item()) < 1e-5
            assert (
                float((fc1.next_states[0].s_mat[br : br + 1] - st_ref[0].s_mat).abs().max().item())
                < 1e-5
            )


def test_tree_search_o1_respects_budget_and_constant_state() -> None:
    """`tree_search_o1` respecte le budget d'expansions et conserve un état `O(1)` fixe."""
    cfg = GeodesicConfig(
        vocab_size=12,
        out_vocab_size=4,
        d_model=16,
        n_layers=2,
        n_heads=4,
        d_ff=32,
        d_sphere=8,
        chunk_size=8,
        use_conv=False,
        rff_dim=64,
    )
    agent = ActiveGeodesicField(cfg, seed=9)
    st0 = agent.init_states(1)
    u_mat = _utility_matrix(4)
    cands = torch.tensor([1, 2, 3], dtype=torch.long)
    res_short = agent.tree_search_o1(
        st0, cands, depth=3, budget_expansions=12, utility_matrix=u_mat
    )
    st_long = agent.init_states(1)
    for t in range(40):
        _, st_long = agent.encode_step(torch.tensor([t % 12]), st_long)
    res_long = agent.tree_search_o1(
        st_long, cands, depth=3, budget_expansions=12, utility_matrix=u_mat
    )
    assert res_short.expansions_used <= 12
    assert res_long.expansions_used <= 12
    assert len(res_short.best_seq) == 3
    assert res_short.state_bytes_per_node == res_long.state_bytes_per_node


def test_reducible_ig_and_normalized_spherical_mean() -> None:
    """`encode_sequence_mean` est unitaire (`||u||==1`) et `compute_reducible_ig` est positif."""
    cfg = GeodesicConfig(
        vocab_size=16, out_vocab_size=6, d_model=16, n_layers=2, n_heads=4, d_ff=32, d_sphere=8
    )
    agent = ActiveGeodesicField(cfg, seed=13)
    wins = torch.randint(0, 16, (5, 10), dtype=torch.long)
    l_mod = torch.tensor([2.5, 1.0, 2.0, 2.1, 0.4])
    l_ref = torch.tensor([1.0, 1.2, 1.9, 0.5, 0.4])
    scores, sigma2, u_mean = agent.score_reducible_ig(wins, l_mod, l_ref)
    norms = u_mean.norm(dim=-1)
    assert float((norms - 1.0).abs().max().item()) < 1e-5
    assert float(scores[1].item()) == 0.0  # L_mod < L_ref => clamped to 0
    assert float(scores[4].item()) == 0.0  # boilerplate déjà appris
    assert float(scores[0].item()) > 0.0
    assert float(scores[3].item()) > float(scores[2].item())
    assert float(sigma2.min().item()) > 0.0
