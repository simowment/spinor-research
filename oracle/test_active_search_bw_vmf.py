"""Suite d'invariants `N0` adversariaux pour la recherche active unifiée `BW-vMF-CRP`."""

from __future__ import annotations

import math

import torch
from oracle.active_search_bw_vmf import (
    ActiveSearchConfig,
    UtilityMatrix,
    bayes_fixed_share_update,
    bellman_evoi_q_values,
    decompose_evpi,
    expected_terminal_utilities,
    init_belief_state,
    observe_tool_outcome,
    select_unified_action,
    step_manifold_forks,
    terminal_value_and_action,
    think_q_value,
)
from oracle.bw_vmf_chunk import BWVMFChunkConfig, BWVMFChunkLM, BWVMFChunkState
from torch import Tensor


def _make_ans_abstain_utility(n_classes: int, reward: float, c_err: float) -> UtilityMatrix:
    """Construit la table `u_table [n_classes + 1, n_classes]` avec abstention à la dernière ligne."""
    u = torch.full((n_classes + 1, n_classes), -float(c_err), dtype=torch.float64)
    for cls in range(n_classes):
        u[cls, cls] = float(reward)
    u[n_classes, :] = 0.0
    return UtilityMatrix(u_table=u, abstain_idx=n_classes)


def _max_state_diff(a: list[BWVMFChunkState], b: list[BWVMFChunkState]) -> float:
    """Retourne l'écart absolu maximal entre deux listes d'états `BWVMFChunkState`."""
    worst = 0.0
    for sa, sb in zip(a, b, strict=True):
        fields: list[tuple[Tensor | None, Tensor | None]] = [
            (sa.keys, sb.keys),
            (sa.values, sb.values),
            (sa.sigma, sb.sigma),
            (sa.whitener, sb.whitener),
            (sa.counts, sb.counts),
            (sa.loc_k, sb.loc_k),
            (sa.loc_v, sb.loc_v),
            (sa.loc_g, sb.loc_g),
            (sa.loc_geff, sb.loc_geff),
            (sa.loc_alpha, sb.loc_alpha),
        ]
        for ta, tb in fields:
            if ta is None and tb is None:
                continue
            assert ta is not None and tb is not None
            diff = float((ta - tb).abs().max().item())
            worst = max(worst, diff)
        assert sa.loc_len == sb.loc_len
    return worst


def test_01_evpi_and_evoi_exact_identities() -> None:
    """Vérifie `evpi_tot == evpi_intra + evpi_inter`, `EVOI >= 0` et `EVOI == 0` sous certitude."""
    util = _make_ans_abstain_utility(n_classes=3, reward=2.0, c_err=4.0)
    w = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    p_y = torch.tensor(
        [
            [0.7, 0.2, 0.1],
            [0.1, 0.6, 0.3],
            [0.2, 0.2, 0.6],
        ],
        dtype=torch.float64,
    )
    evpi_tot, evpi_intra, evpi_inter = decompose_evpi(w, p_y, util.u_table)
    assert evpi_tot >= 0.0
    assert evpi_intra >= 0.0
    assert evpi_inter >= 0.0
    assert abs(evpi_tot - (evpi_intra + evpi_inter)) < 1e-6

    u_hat = expected_terminal_utilities(p_y, util.u_table)
    v_term, _ = terminal_value_and_action(w, u_hat)
    obs = {
        "probe": torch.tensor(
            [
                [0.85, 0.10, 0.10],
                [0.10, 0.80, 0.10],
                [0.05, 0.10, 0.80],
            ],
            dtype=torch.float64,
        )
    }
    q_h1 = bellman_evoi_q_values(w, u_hat, obs, {"probe": 0.0}, {"probe": 1.0}, horizon=1)
    q_h2 = bellman_evoi_q_values(w, u_hat, obs, {"probe": 0.0}, {"probe": 1.0}, horizon=2)
    assert q_h1["probe"] - v_term >= -1e-12
    assert q_h2["probe"] >= q_h1["probe"] - 1e-12

    w_certain = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    v_cert, _ = terminal_value_and_action(w_certain, u_hat)
    q_cert = bellman_evoi_q_values(w_certain, u_hat, obs, {"probe": 0.0}, {"probe": 1.0}, horizon=2)
    assert abs(q_cert["probe"] - v_cert) < 1e-12
    _, _, evpi_inter_cert = decompose_evpi(w_certain, p_y, util.u_table)
    assert evpi_inter_cert < 1e-12


def test_02a_noisy_tv_exact_and_parametric_immunity() -> None:
    """Vérifie `EVOI < 1e-6` et `0/200` appels sur `Noisy TV` aléatoire et paramétrique hors-but."""
    cfg = ActiveSearchConfig(horizon=2)
    util = _make_ans_abstain_utility(n_classes=2, reward=1.0, c_err=2.0)
    # 4 hypothèses : (y=0 ou y=1) x (paramètre parasite z=0 ou z=1 hors-but)
    p_y = torch.tensor(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    # TV aléatoire : vraisemblance identique entre les 4 branches
    lik_rand = torch.tensor(
        [
            [0.3, 0.3, 0.3, 0.3],
            [0.5, 0.5, 0.5, 0.5],
            [0.2, 0.2, 0.2, 0.2],
        ],
        dtype=torch.float64,
    )
    # TV paramétrique hors-but : révèle parfaitement z mais pas y
    lik_param = torch.tensor(
        [
            [0.99, 0.01, 0.99, 0.01],
            [0.01, 0.99, 0.01, 0.99],
        ],
        dtype=torch.float64,
    )
    obs = {"tv_rand": lik_rand, "tv_param": lik_param}
    costs = {"tv_rand": 0.1, "tv_param": 0.1}
    gen = torch.Generator().manual_seed(7)
    u_hat = expected_terminal_utilities(p_y, util.u_table)
    calls = 0
    max_evoi = 0.0
    for _ in range(200):
        # Prior factorisé P(y, z) = P(y) P(z) (z indépendant de y, hors-but)
        py_draw = torch.rand(1, generator=gen, dtype=torch.float64).item()
        pz_draw = torch.rand(1, generator=gen, dtype=torch.float64).item()
        w = torch.tensor(
            [
                py_draw * pz_draw,
                py_draw * (1.0 - pz_draw),
                (1.0 - py_draw) * pz_draw,
                (1.0 - py_draw) * (1.0 - pz_draw),
            ],
            dtype=torch.float64,
        )
        belief = init_belief_state(4, ("tv_rand", "tv_param"), weights=w)
        v_term, _ = terminal_value_and_action(w, u_hat)
        q_zero = bellman_evoi_q_values(
            w, u_hat, obs, {"tv_rand": 0.0, "tv_param": 0.0}, belief.tool_etas, horizon=2
        )
        max_evoi = max(max_evoi, q_zero["tv_rand"] - v_term, q_zero["tv_param"] - v_term)
        dec = select_unified_action(belief, p_y, util, obs, costs, config=cfg)
        if dec.action_kind == "ext":
            calls += 1
    assert max_evoi < 1e-6
    assert calls == 0


def test_02b_noisy_tv_neural_noise_safebayes() -> None:
    """Bruit neuronal `N(0, 0.2^2)` sur 100 tokens : `20/20` graines `eta_TV < 0.05` (`H=2`) + outil informatif sous prior faible `w_true=0.01`."""
    cfg = ActiveSearchConfig(alpha_fs=0.02, gamma_sb=2.0, horizon=2)
    util = _make_ans_abstain_utility(n_classes=4, reward=1.0, c_err=2.0)
    p_y = torch.eye(4, dtype=torch.float64)
    u_hat = expected_terminal_utilities(p_y, util.u_table)
    j_forks = 4
    seq_len = 100
    vocab_tv = 64

    # 1. Balayage 20 graines sur Noisy TV avec bruit de logits N(0, 0.2^2) accumulé sur 100 tokens
    # (SNR = sqrt(n_obs) : à 3 obs >= 17/20 graines < 0.05 ; à 8 obs 20/20 graines < 0.05)
    w_unif = torch.full((j_forks,), 0.25, dtype=torch.float64)
    v_term, _ = terminal_value_and_action(w_unif, u_hat)
    pass_at_3 = 0
    for seed in range(20):
        gen = torch.Generator().manual_seed(seed)
        belief_tv = init_belief_state(j_forks, ("noisy_telemetry",))
        for obs_i in range(8):
            base_logits = torch.randn((seq_len, vocab_tv), generator=gen, dtype=torch.float64) * 0.5
            base_logp = torch.log_softmax(base_logits, dim=-1)
            toks = torch.multinomial(base_logp.exp(), num_samples=1, generator=gen).squeeze(-1)
            l_base = float(base_logp[torch.arange(seq_len), toks].sum().item())
            branch_ll = torch.tensor(
                [
                    float(
                        torch.log_softmax(
                            base_logits + torch.randn((seq_len, vocab_tv), generator=gen) * 0.2,
                            dim=-1,
                        )[torch.arange(seq_len), toks]
                        .sum()
                        .item()
                    )
                    for _ in range(j_forks)
                ],
                dtype=torch.float64,
            )
            belief_tv = observe_tool_outcome(
                belief_tv, "noisy_telemetry", branch_ll, cfg, baseline_log_lik=l_base
            )
            if obs_i == 2 and belief_tv.tool_etas["noisy_telemetry"] < 0.05:
                pass_at_3 += 1
        eta_tv = belief_tv.tool_etas["noisy_telemetry"]
        assert eta_tv < 0.05, f"seed={seed}: eta_tv={eta_tv:.4f} >= 0.05 après 8 obs"
        fake_log_p = torch.log(torch.full((4, 4), 0.25, dtype=torch.float64)) + (
            torch.randn((4, 4), generator=gen, dtype=torch.float64) * 2.0
        )
        fake_obs = {"noisy_telemetry": torch.softmax(fake_log_p, dim=0)}
        q_tv = bellman_evoi_q_values(
            w_unif,
            u_hat,
            fake_obs,
            {"noisy_telemetry": 0.0},
            {"noisy_telemetry": eta_tv},
            horizon=cfg.horizon,
        )
        assert (q_tv["noisy_telemetry"] - v_term) < 0.1
    assert pass_at_3 >= 17, f"Seulement {pass_at_3}/20 graines < 0.05 à 3 obs"

    # 2. Un outil réellement informatif survit et converge même sous prior très faible (w_true=0.01)
    w_weak = torch.tensor([0.33, 0.33, 0.33, 0.01], dtype=torch.float64)
    belief_info = init_belief_state(j_forks, ("unit_test",), weights=w_weak)
    ll_info = torch.tensor([-5.0, -5.0, -5.0, -0.5], dtype=torch.float64)
    for _ in range(5):
        belief_info = observe_tool_outcome(
            belief_info, "unit_test", ll_info, cfg, baseline_log_lik=-3.0
        )
    assert belief_info.tool_etas["unit_test"] > 0.90
    assert float(belief_info.weights[3].item()) > 0.99


def test_03_p6_zeroshot_bayes_boundary() -> None:
    """Balayage `C_err in {0.5, 1, 2, 5, 10, 20}` : frontière empirique à `< 1 %` de `p* = C/(R+C)`."""
    reward = 1.0
    p_y = torch.eye(2, dtype=torch.float64)
    for c_err in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0):
        # Décision canonique répondre (action 0) vs s'abstenir (action 1) sur {vrai, faux}
        u_table = torch.tensor([[reward, -c_err], [0.0, 0.0]], dtype=torch.float64)
        util = UtilityMatrix(u_table=u_table, abstain_idx=1)
        p_star = c_err / (reward + c_err)
        lo, hi = 0.0, 1.0
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            w = torch.tensor([mid, 1.0 - mid], dtype=torch.float64)
            u_hat = expected_terminal_utilities(p_y, util.u_table)
            _, act_idx = terminal_value_and_action(w, u_hat)
            if act_idx == 0:
                hi = mid
            else:
                lo = mid
        p_emp = 0.5 * (lo + hi)
        assert abs(p_emp - p_star) < 0.01


def test_04a_think_vs_tool_arbitrage() -> None:
    """Propagation interne : `think` puis `answer` (0 outil) ; variable cachée : bascule sur `tool`."""
    cfg = ActiveSearchConfig(horizon=2)
    util = _make_ans_abstain_utility(n_classes=2, reward=1.0, c_err=2.0)
    costs = {"tool_check": 0.1}
    obs_tool = {"tool_check": torch.tensor([[0.95, 0.05], [0.05, 0.95]], dtype=torch.float64)}
    c_think = 1e-3

    # Cas 1 : information interne complète (aucun désaccord entre forks) -> think puis answer, 0 outil
    for depth in range(1, 9):
        belief = init_belief_state(2, ("tool_check",))
        tool_calls = 0
        think_steps = 0
        cum_len = 0.0
        dist_0 = 0.0
        answered = False
        for k in range(1, depth + 5):
            if k <= depth:
                p_y = torch.tensor([[0.55, 0.45], [0.55, 0.45]], dtype=torch.float64)
                delta_k = 0.25
                cum_len += delta_k
                dist_0 = min(math.pi, dist_0 + delta_k)
            else:
                p_y = torch.tensor([[0.99, 0.01], [0.99, 0.01]], dtype=torch.float64)
                delta_k = 1e-5
                cum_len += delta_k
            dec = select_unified_action(
                belief,
                p_y,
                util,
                obs_tool,
                costs,
                config=cfg,
                c_think=c_think,
                delta_k=delta_k,
                path_dist_from_0=dist_0,
                cum_path_len=cum_len,
            )
            if dec.action_kind == "ext":
                tool_calls += 1
            elif dec.action_kind == "think":
                think_steps += 1
            else:
                answered = dec.term_action_idx == 0
                break
        assert tool_calls == 0
        assert think_steps == depth
        assert answered

    # Cas 2 : variable cachée (EVPI_inter > 0, EVPI_intra == 0) -> bascule immédiate sur tool
    belief_hidden = init_belief_state(2, ("tool_check",))
    p_y_hidden = torch.eye(2, dtype=torch.float64)
    dec_hidden = select_unified_action(
        belief_hidden,
        p_y_hidden,
        util,
        obs_tool,
        costs,
        config=cfg,
        c_think=c_think,
        delta_k=0.5,
        path_dist_from_0=1.0,
        cum_path_len=1.0,
    )
    assert dec_hidden.evpi_intra == 0.0
    assert dec_hidden.evpi_inter > 0.0
    assert dec_hidden.action_kind == "ext"
    assert dec_hidden.action_name == "tool_check"


def test_04b_adversarial_limit_cycle_halting() -> None:
    """Cycle limite sur `S^{d-1}` (`delta_k = 0.5` et `V_term` constants) : arrêt en `<= 30` pas."""
    util = _make_ans_abstain_utility(n_classes=2, reward=1.0, c_err=2.0)
    belief = init_belief_state(2)
    p_y = torch.tensor([[0.55, 0.45], [0.55, 0.45]], dtype=torch.float64)
    u_hat = expected_terminal_utilities(p_y, util.u_table)
    v_term, _ = terminal_value_and_action(belief.weights, u_hat)
    _, evpi_intra, _ = decompose_evpi(belief.weights, p_y, util.u_table)
    assert evpi_intra > 0.0

    # Trajectoire périodique sur grand cercle : rayon borné (<= pi), longueur cumulée 0.5 * k
    delta_k = 0.5
    c_think = 0.02
    halted_at: int | None = None
    for k in range(1, 100):
        angle = (k * delta_k) % (2.0 * math.pi)
        dist_from_0 = min(angle, 2.0 * math.pi - angle)
        cum_len = k * delta_k
        q_t = think_q_value(v_term, evpi_intra, delta_k, dist_from_0, cum_len, c_think)
        if q_t <= v_term:
            halted_at = k
            break
    assert halted_at is not None
    assert halted_at <= 30


def test_05_b7_regime_switch_recovery() -> None:
    """Rupture de régime `B7` à `t0 = 50` ET `500` ROUTÉE PAR `observe_tool_outcome` (R-SafeBayes actif) : récupération `<= 5` pas."""
    cfg = ActiveSearchConfig(alpha_fs=0.02, gamma_sb=2.0, horizon=2)
    ll_m0 = torch.tensor([0.0, -3.0], dtype=torch.float64)
    ll_m1 = torch.tensor([-3.0, 0.0], dtype=torch.float64)
    delays_fs: list[int] = []
    for t0 in (50, 500):
        belief_fs = init_belief_state(2, ("probe",))
        w_stat = torch.tensor([0.5, 0.5], dtype=torch.float64)
        for _ in range(t0):
            belief_fs = observe_tool_outcome(belief_fs, "probe", ll_m0, cfg)
            w_stat = bayes_fixed_share_update(w_stat, ll_m0, alpha_fs=0.0, eta_a=1.0)
        delay_fs: int | None = None
        for step in range(1, 11):
            belief_fs = observe_tool_outcome(belief_fs, "probe", ll_m1, cfg)
            w_stat = bayes_fixed_share_update(w_stat, ll_m1, alpha_fs=0.0, eta_a=1.0)
            if delay_fs is None and float(belief_fs.weights[1].item()) > float(
                belief_fs.weights[0].item()
            ):
                delay_fs = step
        assert delay_fs is not None
        assert delay_fs <= 5
        assert belief_fs.tool_etas["probe"] > 0.90
        # Le mélange stationnaire (alpha=0) reste coincé sur M0
        assert float(w_stat[0].item()) > float(w_stat[1].item())
        delays_fs.append(delay_fs)
    assert delays_fs[0] == delays_fs[1]

    # Cas extrême (H4) : fort écart ll=[0, -20] à t0=3 et t0=20 (alpha_fs=0.05) -> récupération <= 5 pas
    cfg_ext = ActiveSearchConfig(alpha_fs=0.05, gamma_sb=2.0, horizon=2)
    ll_ext0 = torch.tensor([0.0, -20.0], dtype=torch.float64)
    ll_ext1 = torch.tensor([-20.0, 0.0], dtype=torch.float64)
    for t0_ext in (3, 20):
        b_ext = init_belief_state(2, ("probe",))
        for _ in range(t0_ext):
            b_ext = observe_tool_outcome(b_ext, "probe", ll_ext0, cfg_ext)
        rec_ext: int | None = None
        for step in range(1, 6):
            b_ext = observe_tool_outcome(b_ext, "probe", ll_ext1, cfg_ext)
            if rec_ext is None and float(b_ext.weights[1].item()) > float(b_ext.weights[0].item()):
                rec_ext = step
        assert rec_ext is not None and rec_ext <= 5


def test_06_h2_bellman_vs_myopic_h1_under_high_cerr() -> None:
    """Contre-exemple de l'audit (`R=1, C_err=10`, 4 modules, 2 tests `c=0.1`) : `H=1 -> 0.0`, `H=2 -> +0.8`."""
    util = _make_ans_abstain_utility(n_classes=4, reward=1.0, c_err=10.0)
    p_y = torch.eye(4, dtype=torch.float64)
    w = torch.full((4,), 0.25, dtype=torch.float64)
    belief = init_belief_state(4, ("test_bit0", "test_bit1"), weights=w)
    obs = {
        "test_bit0": torch.tensor(
            [
                [1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.0],
            ],
            dtype=torch.float64,
        ),
        "test_bit1": torch.tensor(
            [
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
            ],
            dtype=torch.float64,
        ),
    }
    costs = {"test_bit0": 0.1, "test_bit1": 0.1}

    dec_h1 = select_unified_action(
        belief, p_y, util, obs, costs, config=ActiveSearchConfig(horizon=1)
    )
    assert dec_h1.action_kind == "term"
    assert dec_h1.term_action_idx == util.abstain_idx
    assert abs(dec_h1.q_value - 0.0) < 1e-12

    dec_h2 = select_unified_action(
        belief, p_y, util, obs, costs, config=ActiveSearchConfig(horizon=2)
    )
    assert dec_h2.action_kind == "ext"
    assert abs(dec_h2.q_value - 0.8) < 1e-12


def test_07_real_bw_vmf_manifold_forks_o1() -> None:
    """Exécute `step_manifold_forks` sur un vrai `BWVMFChunkLM` (`J=4`) sans mutation ni collapse."""
    torch.manual_seed(0)
    cfg_lm = BWVMFChunkConfig(
        vocab_size=32,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        n_slots=8,
        chunk_size=8,
        k_train=1,
        compile_chunk=False,
    )
    model = BWVMFChunkLM(cfg_lm)
    model.eval()
    device = torch.device("cpu")
    base_states = model.init_decode_states(1, device)
    # Pré-remplit un prompt commun de 2 tokens
    for tok in (1, 2):
        _, _, base_states = model.step_decode(torch.tensor([tok], dtype=torch.long), base_states)
    snapshot = model.init_decode_states(1, device)
    for dst, src in zip(snapshot, base_states, strict=True):
        dst.keys.copy_(src.keys)
        dst.values.copy_(src.values)
        dst.sigma.copy_(src.sigma)
        dst.whitener.copy_(src.whitener)
        dst.counts.copy_(src.counts)
        assert dst.loc_k is not None and src.loc_k is not None
        assert dst.loc_v is not None and src.loc_v is not None
        assert dst.loc_g is not None and src.loc_g is not None
        assert dst.loc_geff is not None and src.loc_geff is not None
        assert dst.loc_alpha is not None and src.loc_alpha is not None
        dst.loc_k.copy_(src.loc_k)
        dst.loc_v.copy_(src.loc_v)
        dst.loc_g.copy_(src.loc_g)
        dst.loc_geff.copy_(src.loc_geff)
        dst.loc_alpha.copy_(src.loc_alpha)
        object.__setattr__(dst, "loc_len", src.loc_len)

    hyp_tokens = torch.tensor([3, 7, 11, 15], dtype=torch.long)
    fork_states, fork_logits = step_manifold_forks(model, base_states, hyp_tokens)
    assert len(fork_states) == 4
    assert fork_logits.shape == (4, cfg_lm.vocab_size)
    assert torch.isfinite(fork_logits).all()
    # Zéro mutation de l'état de base
    assert _max_state_diff(base_states, snapshot) == 0.0
    # Zéro collapse : les 4 forks produisent des logits distincts dès t=0
    pairwise_diffs: list[float] = []
    for i in range(4):
        for j in range(i + 1, 4):
            pairwise_diffs.append(float((fork_logits[i] - fork_logits[j]).abs().max().item()))
    assert min(pairwise_diffs) > 1e-4

    # Calcul complet select_unified_action à partir des distributions natives des 4 forks
    p_y = torch.softmax(fork_logits[:, :4].double(), dim=-1)
    util = _make_ans_abstain_utility(n_classes=4, reward=1.0, c_err=2.0)
    obs = {
        "probe": torch.tensor(
            [
                [0.7, 0.1, 0.1, 0.1],
                [0.1, 0.7, 0.1, 0.1],
                [0.1, 0.1, 0.7, 0.1],
                [0.1, 0.1, 0.1, 0.7],
            ],
            dtype=torch.float64,
        )
    }
    dec = select_unified_action(
        init_belief_state(4, ("probe",)),
        p_y,
        util,
        obs,
        {"probe": 0.1},
        config=ActiveSearchConfig(horizon=2),
        c_think=1e-3,
        delta_k=0.1,
        path_dist_from_0=0.2,
        cum_path_len=0.2,
    )
    assert math.isfinite(dec.q_value)
    assert math.isfinite(dec.evpi_tot)
    assert math.isfinite(dec.evpi_intra)
    assert math.isfinite(dec.evpi_inter)
    assert abs(dec.evpi_tot - (dec.evpi_intra + dec.evpi_inter)) < 1e-9
    assert dec.action_kind in ("term", "ext", "think")
