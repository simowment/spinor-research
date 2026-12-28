"""Tests bloquants `N0-1..N0-8` pour la boucle unifiée `Action -> Vérifieur Réel -> Internalisation`.

Conforme à §C.3.3 de `reviews/active_internalization_neon_audit.md` (`< 15 s` CPU, zéro mock).
"""

from __future__ import annotations

import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from oracle.active_internalization import (
    GAMMA,
    LAMBDA_C,
    ActionCandidate,
    AnytimeLoopWrapper,
    CalibrationRecord,
    ConsolidationSample,
    InternalizationConsolidator,
    OpenWorldEVOI,
    SphericalVMFSupport,
    bessel_ratio_a_d,
    expand_meta_klein_heads,
)
from oracle.meta_klein_gdn import MetaKleinGDNConfig, MetaKleinGDNLM
from oracle.pysynth_env import (
    RHO_LOOP,
    RHO_ORACLE,
    RHO_TRACE,
    RHO_TV,
    ASTByteTokenizer,
    ProgramGrammar,
    PySynthEpisode,
    SafeASTExecutor,
    compute_mdl_h0,
    verify_unsat_certificate,
)
from torch import nn


def _make_tiny_meta_klein(n_heads: int = 4, d_s: int = 16) -> MetaKleinGDNLM:
    cfg = MetaKleinGDNConfig(
        vocab_size=384,
        tie_weights=False,
        d_model=n_heads * d_s,
        n_heads=n_heads,
        l_enc=1,
        l_macro=2,
        l_dec=1,
        d_key_micro=d_s,
        d_key_macro=2 * d_s,
        d_ff_micro=64,
        d_ff_macro=64,
        g_ff=16,
        use_fla=False,
    )
    return MetaKleinGDNLM(cfg)


def _sample_vmf_wood(
    mu: NDArray[np.float64], kappa: float, n_samples: int, seed: int
) -> NDArray[np.float64]:
    """Échantillonnage exact sur S^{d-1} de von Mises-Fisher (algorithme de Wood, 1994)."""
    rng = np.random.default_rng(seed)
    d = len(mu)
    mu_u = mu / np.linalg.norm(mu)
    b = (-2.0 * kappa + math.sqrt(4.0 * kappa * kappa + (d - 1) ** 2)) / float(d - 1)
    x0 = (1.0 - b) / (1.0 + b)
    c = kappa * x0 + (d - 1) * math.log(1.0 - x0 * x0)

    w_out = np.empty((n_samples,), dtype=np.float64)
    filled = 0
    alpha = 0.5 * (d - 1)
    while filled < n_samples:
        batch = max(1024, (n_samples - filled) * 2)
        z = rng.beta(alpha, alpha, size=batch)
        u = rng.uniform(0.0, 1.0, size=batch)
        w = (1.0 - (1.0 + b) * z) / (1.0 - (1.0 - b) * z)
        accept = (kappa * w + (d - 1) * np.log(1.0 - x0 * w) - c) >= np.log(u)
        acc_w = w[accept]
        take = min(len(acc_w), n_samples - filled)
        w_out[filled : filled + take] = acc_w[:take]
        filled += take

    v = rng.normal(size=(n_samples, d))
    v = v - np.outer(v @ mu_u, mu_u)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    scale = np.sqrt(np.maximum(0.0, 1.0 - w_out * w_out))[:, None]
    out_arr: NDArray[np.float64] = w_out[:, None] * mu_u[None, :] + scale * v
    return out_arr


def test_n0_1_vmf_non_saturation_and_ood_sensitivity() -> None:
    """N0-1 : Non-saturation vMF-EM à N=8000 & triple sensibilité OOD vs échec Laplace linéaire."""
    torch.manual_seed(101)
    n_pts, n_heads, d_s, n_clusters = 8000, 8, 48, 16

    centers = F.normalize(torch.randn((n_clusters, n_heads, d_s), dtype=torch.float64), dim=-1)
    cluster_ids = torch.arange(n_pts) % n_clusters
    noise = 0.08 * torch.randn((n_pts, n_heads, d_s), dtype=torch.float64)
    z_ver = F.normalize(centers[cluster_ids] + noise, dim=-1)

    # 1. Reproduction exacte de l'effondrement de Laplace linéaire sur tête 0
    z_h0 = z_ver[:, 0, :]  # [8000, 48]
    alpha_bar = 0.1
    lambda_h = torch.eye(d_s, dtype=torch.float64) + alpha_bar * (z_h0.T @ z_h0)
    lambda_inv = torch.linalg.inv(lambda_h)

    z_id_sample = z_ver[0:1]  # [1, 8, 48]
    z_ood_rand = F.normalize(torch.randn((1, n_heads, d_s), dtype=torch.float64), dim=-1)
    s2_id = float((z_id_sample[0, 0] @ lambda_inv @ z_id_sample[0, 0]).item())
    s2_ood = float((z_ood_rand[0, 0] @ lambda_inv @ z_ood_rand[0, 0]).item())
    s2_anti = float(((-z_id_sample[0, 0]) @ lambda_inv @ (-z_id_sample[0, 0])).item())
    assert s2_ood < 0.2 * float(n_heads), f"Laplace attendu saturé (< 1.6), obtenu {s2_ood}"
    assert abs(s2_anti - s2_id) < 1e-10, "Cécité antipodale exacte attendue pour Laplace"

    # 2. Succès de SphericalVMFSupport à N=8000 et N=800
    sup_8000 = SphericalVMFSupport(num_heads=n_heads, head_dim=d_s, max_clusters=64)
    sup_8000.fit(z_ver, n_iters=20)

    sup_800 = SphericalVMFSupport(num_heads=n_heads, head_dim=d_s, max_clusters=64)
    sup_800.fit(z_ver[:800], n_iters=20)

    # Échantillons de test
    z_id_test = F.normalize(
        centers[:8] + 0.08 * torch.randn((8, n_heads, d_s), dtype=torch.float64), dim=-1
    )
    z_1head = z_id_test.clone()
    z_1head[:, 3, :] = F.normalize(torch.randn((8, d_s), dtype=torch.float64), dim=-1)
    z_comp = z_id_test.clone()
    z_comp[:, 4:, :] = F.normalize(
        centers[8:16, 4:, :] + 0.08 * torch.randn((8, 4, d_s), dtype=torch.float64), dim=-1
    )
    z_full = F.normalize(torch.randn((8, n_heads, d_s), dtype=torch.float64), dim=-1)
    z_anti = -z_id_test

    w_id_8000 = float(sup_8000.support_weight(z_id_test).mean().item())
    w_1h = float(sup_8000.support_weight(z_1head).mean().item())
    w_comp = float(sup_8000.support_weight(z_comp).mean().item())
    w_full_8000 = float(sup_8000.support_weight(z_full).mean().item())
    w_anti = float(sup_8000.support_weight(z_anti).mean().item())

    w_id_800 = float(sup_800.support_weight(z_id_test).mean().item())
    w_full_800 = float(sup_800.support_weight(z_full).mean().item())

    assert w_id_8000 > 0.97, f"w_ID(8000)={w_id_8000}"
    assert w_id_800 > 0.97, f"w_ID(800)={w_id_800}"
    assert w_1h < 0.05, f"w_1head={w_1h}"
    assert w_comp < 0.05, f"w_comp={w_comp}"
    assert w_full_8000 < 1e-3, f"w_full(8000)={w_full_8000}"
    assert w_full_800 < 1e-3, f"w_full(800)={w_full_800}"
    assert w_anti < 1e-3, f"w_anti={w_anti}"


def test_n0_2_open_world_evoi_and_zero_noisy_tv() -> None:
    """N0-2 : Bornes EVOI, zéro Noisy-TV exact, fin de l'angle mort OOD et requête répétée."""
    evoi = OpenWorldEVOI(lambda_c=LAMBDA_C, gamma=GAMMA)
    rng = random.Random(202)
    tv_chosen = 0

    for _ in range(1000):
        w_id = rng.random()
        m_cnt = rng.randint(1, 4)
        codes = [f"def f(xs):\n    return [x + {k} for x in xs]" for k in range(m_cnt)]
        probs = [rng.random() for _ in range(m_cnt)]
        p_bot = rng.random() * 0.5
        pi_bot = rng.random() * 0.4
        h0 = rng.uniform(1.0, 50.0)
        r_a = rng.random()

        bel = evoi.build_belief(
            w_id=w_id,
            beam_codes=codes,
            verifier_probs=probs,
            p_bot_id=p_bot,
            pi_bot=pi_bot,
            probe_inputs=[[1, 2, 3]],
        )
        r_stop = evoi.terminal_risk(bel, h0)
        act_oracle = ActionCandidate(kind="oracle", cost=RHO_ORACLE, inp=(1, 2, 3))
        act_trace = ActionCandidate(
            kind="trace", cost=RHO_TRACE, inp=(1, 2, 3), target_code=codes[0], target_class_idx=0
        )
        act_tv = ActionCandidate(kind="tv", cost=RHO_TV)

        for act in (act_oracle, act_trace, act_tv):
            val = evoi.compute_evoi(act, bel, h0, r_a)
            assert val >= -1e-12, f"EVOI négatif : {val}"
            assert val <= r_stop + 1e-12, f"EVOI > R_stop : {val} > {r_stop}"

        val_tv = evoi.compute_evoi(act_tv, bel, h0, r_a)
        assert val_tv < 1e-12, f"Noisy-TV non nul : {val_tv}"
        if val_tv > LAMBDA_C * RHO_TV:
            tv_chosen += 1

    assert tv_chosen == 0

    # Cas q_other = 1.0 sur Noisy-TV
    bel_other1 = evoi.build_belief(
        w_id=0.0,
        beam_codes=["def f(xs):\n    return xs"],
        verifier_probs=[0.0],
        p_bot_id=0.0,
        pi_bot=0.0,
    )
    assert evoi.compute_evoi(ActionCandidate(kind="tv", cost=RHO_TV), bel_other1, 20.0, 0.9) < 1e-12

    # Angle mort OOD : 4 candidats identiques et faux (q_1..4 = 0, q_other = 0.85, q_bot = 0.15)
    same_code = "def f(xs):\n    return [x + 1 for x in xs]"
    bel_blind = evoi.build_belief(
        w_id=0.0,
        beam_codes=[same_code] * 4,
        verifier_probs=[0.0] * 4,
        p_bot_id=0.0,
        pi_bot=0.15,
        probe_inputs=[[1, 2, 3]],
    )
    assert len(bel_blind.classes) == 1
    assert abs(bel_blind.q_other - 0.85) < 1e-12
    h0_val = 20.0
    r_rate = 0.6
    evoi_ora = evoi.compute_evoi(
        ActionCandidate(kind="oracle", cost=RHO_ORACLE, inp=(0, -1, 2)), bel_blind, h0_val, r_rate
    )
    evoi_tr = evoi.compute_evoi(
        ActionCandidate(
            kind="trace", cost=RHO_TRACE, inp=(0, -1, 2), target_code=same_code, target_class_idx=0
        ),
        bel_blind,
        h0_val,
        r_rate,
    )
    expected = 0.85 * r_rate * h0_val
    assert abs(evoi_ora - expected) < 1e-9 and evoi_ora > LAMBDA_C * RHO_ORACLE
    assert evoi_tr > 0.0 and evoi_ora > evoi_tr
    # Sans ambiguïté UNSAT (q_bot = 0, q_other = 1.0), trace résout aussi l'angle mort à 100 %
    bel_blind_nobot = evoi.build_belief(
        w_id=0.0,
        beam_codes=[same_code] * 4,
        verifier_probs=[0.0] * 4,
        p_bot_id=0.0,
        pi_bot=0.0,
        probe_inputs=[[1, 2, 3]],
    )
    evoi_tr_nobot = evoi.compute_evoi(
        ActionCandidate(
            kind="trace", cost=RHO_TRACE, inp=(0, -1, 2), target_code=same_code, target_class_idx=0
        ),
        bel_blind_nobot,
        h0_val,
        r_rate,
    )
    assert (
        abs(evoi_tr_nobot - (1.0 * r_rate * h0_val)) < 1e-9 and evoi_tr_nobot > LAMBDA_C * RHO_TRACE
    )

    # Requête répétée -> EVOI == 0.0
    bel_rep = evoi.build_belief(
        w_id=0.0,
        beam_codes=[same_code],
        verifier_probs=[0.0],
        p_bot_id=0.0,
        pi_bot=0.15,
        queried_oracle_inputs=frozenset({(0, -1, 2)}),
        observed_traces=frozenset({(same_code, (0, -1, 2))}),
    )
    assert (
        evoi.compute_evoi(
            ActionCandidate(kind="oracle", cost=RHO_ORACLE, inp=(0, -1, 2)), bel_rep, h0_val, r_rate
        )
        == 0.0
    )
    assert (
        evoi.compute_evoi(
            ActionCandidate(
                kind="trace",
                cost=RHO_TRACE,
                inp=(0, -1, 2),
                target_code=same_code,
                target_class_idx=0,
            ),
            bel_rep,
            h0_val,
            r_rate,
        )
        == 0.0
    )

    # Type III : trace ne détecte jamais UNSAT -> oracle bat strictement trace
    bel_iii = evoi.build_belief(
        w_id=0.6,
        beam_codes=[same_code],
        verifier_probs=[0.5],
        p_bot_id=0.5,
        pi_bot=0.5,
    )
    act_o3 = ActionCandidate(kind="oracle", cost=RHO_ORACLE, inp=(1, 2, 3))
    act_t3 = ActionCandidate(
        kind="trace", cost=RHO_TRACE, inp=(1, 2, 3), target_code=same_code, target_class_idx=0
    )
    evoi_o3 = evoi.compute_evoi(act_o3, bel_iii, 20.0, 0.65)
    evoi_t3 = evoi.compute_evoi(act_t3, bel_iii, 20.0, 0.65)
    assert (evoi_o3 - LAMBDA_C * RHO_ORACLE) > (evoi_t3 - LAMBDA_C * RHO_TRACE)
    act_t3_pass = ActionCandidate(
        kind="trace",
        cost=RHO_TRACE,
        inp=(1, 2, 3),
        target_code=same_code,
        target_class_idx=0,
        target_already_passes=True,
    )
    assert evoi.compute_evoi(act_t3_pass, bel_iii, 20.0, 0.65) == 0.0


def test_n0_3_post_internalization_cutoff_and_scale_invariant_p6() -> None:
    """N0-3 : Coupure dure post-internalisation & abstention P6 invariante d'échelle."""
    evoi = OpenWorldEVOI(lambda_c=LAMBDA_C, gamma=GAMMA)
    rng = random.Random(303)

    # (i) Invariance de Ans/Abst pour H_0 in [1, 1000]
    for _ in range(50):
        bel = evoi.build_belief(
            w_id=rng.random(),
            beam_codes=["def f(xs):\n    return xs"],
            verifier_probs=[rng.random()],
            p_bot_id=rng.random() * 0.9,
            pi_bot=rng.random() * 0.9,
        )
        decisions = {
            evoi.select_decision(bel, [], h0, {}).kind for h0 in (1.0, 10.0, 100.0, 1000.0)
        }
        assert len(decisions) == 1, f"Ans/Abst dépend de H_0 : {decisions}"

    # (ii) Coupure dure sur familles maîtrisées : 1 - q_1 < (lambda_c * rho_act) / (gamma * H_0)
    h0 = 20.0
    bel_mastered = evoi.build_belief(
        w_id=0.998,
        beam_codes=["def f(xs):\n    return [x + 1 for x in xs]"],
        verifier_probs=[0.995],
        p_bot_id=0.0,
        pi_bot=0.01,
    )
    assert (1.0 - bel_mastered.q_classes[0]) < (LAMBDA_C * RHO_TRACE) / (GAMMA * h0)
    actions = [
        ActionCandidate(kind="oracle", cost=RHO_ORACLE, inp=(1, 2)),
        ActionCandidate(
            kind="trace",
            cost=RHO_TRACE,
            inp=(1, 2),
            target_code=bel_mastered.classes[0].rep_code,
            target_class_idx=0,
        ),
        ActionCandidate(kind="tv", cost=RHO_TV),
    ]
    ext_calls = 0
    for _ in range(50):
        dec = evoi.select_decision(
            bel_mastered, actions, h0, {"oracle": 0.9, "trace": 0.9, "tv": 0.9}
        )
        if dec.kind == "Act":
            ext_calls += 1
        assert dec.kind == "Ans"
    assert ext_calls == 0

    # (iii) Abstention propre quand q_bot = 0.97 ou après t_fail échecs consécutifs
    bel_unsat = evoi.build_belief(
        w_id=0.99,
        beam_codes=["def f(xs):\n    return xs"],
        verifier_probs=[0.01],
        p_bot_id=0.98,
        pi_bot=0.5,
    )
    assert bel_unsat.q_bot > 0.96
    dec_unsat = evoi.select_decision(
        bel_unsat, actions, h0, {"oracle": 0.8, "trace": 0.8, "tv": 0.8}
    )
    assert dec_unsat.kind == "Abst"

    # (v) Calibration empirique 85% PASS / 15% FAIL -> mean(c_head on PASS) > 0.80 (zéro écrasement 50/50)
    from oracle.active_internalization import calibrate_logistic_heads

    torch.manual_seed(304)
    vh_cal = nn.Linear(16, 1)
    bh_cal = nn.Linear(16, 1)
    nn.init.zeros_(vh_cal.weight)
    nn.init.zeros_(vh_cal.bias)
    nn.init.zeros_(bh_cal.weight)
    nn.init.constant_(bh_cal.bias, -2.0)
    z_pass_dir = F.normalize(torch.ones((1, 4, 4)), dim=-1)[0]
    z_fail_dir = F.normalize(-torch.ones((1, 4, 4)), dim=-1)[0]
    cal_85_15: list[CalibrationRecord] = []
    for _ in range(85):
        z_p = F.normalize(z_pass_dir + 0.15 * torch.randn((4, 4)), dim=-1)
        cal_85_15.append(CalibrationRecord(z_state=z_p, passed=1.0, is_unsat=0.0))
    for _ in range(15):
        z_f = F.normalize(z_fail_dir + 0.15 * torch.randn((4, 4)), dim=-1)
        cal_85_15.append(CalibrationRecord(z_state=z_f, passed=0.0, is_unsat=0.0))
    for _ in range(12):
        z_u = F.normalize(torch.randn((4, 4)), dim=-1)
        cal_85_15.append(CalibrationRecord(z_state=z_u, passed=0.0, is_unsat=1.0))
    calibrate_logistic_heads(vh_cal, bh_cal, cal_85_15, steps=100, pi_bot_empirical=0.15)
    with torch.no_grad():
        x_pass = torch.stack([r.z_state.reshape(-1) for r in cal_85_15[:85]], dim=0)
        mean_c_pass = float(torch.sigmoid(vh_cal(x_pass)).mean().item())
    assert mean_c_pass > 0.80, f"c_head sur PASS écrasé : {mean_c_pass:.3f} <= 0.80"

    # Après t_fail échecs consécutifs : r_a^(t) = alpha / (alpha + beta + t_fail) décroît
    bel_fail = evoi.build_belief(
        w_id=0.0,
        beam_codes=["def f(xs):\n    return xs"],
        verifier_probs=[0.0],
        p_bot_id=0.0,
        pi_bot=0.2,
    )
    t_fail = 40
    r_decayed = 1.0 / (1.0 + 1.0 + float(t_fail))  # ~0.0238 -> EVOI < lambda_c * rho_act
    dec_fail = evoi.select_decision(
        bel_fail, actions, h0, {"oracle": r_decayed, "trace": r_decayed, "tv": r_decayed}
    )
    assert dec_fail.kind == "Abst"


def test_n0_4_anytime_loop_without_reinforce() -> None:
    """N0-4 : AnytimeLoop sans REINFORCE, sortie k=0, arrêt OOD et monotonie en lambda_c."""
    torch.manual_seed(404)
    model = _make_tiny_meta_klein(n_heads=4, d_s=16)
    wrapper = AnytimeLoopWrapper(model, rho_loop=RHO_LOOP, k_max=3, lambda_c=LAMBDA_C)

    # (i) Zéro paramètre de routeur supplémentaire & gradients déterministes exacts
    assert sum(p.numel() for p in wrapper.parameters()) == model.num_parameters()
    x = torch.randint(0, 384, (2, 16))
    y = torch.randint(0, 384, (2, 16))
    force_z = torch.ones((2, 16))

    model.eval()
    model.zero_grad(set_to_none=True)
    loss1, _ = wrapper.train_free_energy(x, y, tau=0.5, force_z=force_z)
    torch.autograd.backward(loss1)
    grads1 = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    model.zero_grad(set_to_none=True)
    loss2, _ = wrapper.train_free_energy(x, y, tau=0.5, force_z=force_z)
    torch.autograd.backward(loss2)
    grads2 = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    assert len(grads1) > 0
    for g1, g2 in zip(grads1, grads2, strict=True):
        assert torch.allclose(g1, g2, atol=1e-7, rtol=0.0)

    # Parité exacte prefill_meta_state_batch (router_phase) vs step_decode séquentiel
    from oracle.active_internalization import ModdedNanoGPTBaseline
    from oracle.bench_active_internalization_gpu import (
        _decode_beam_gpt_batch,
        prefill_meta_state_batch,
    )

    with torch.no_grad():
        seq_p = torch.randint(0, 384, (2, 12))
        st_seq = model.init_decode_states(2, torch.device("cpu"), torch.float32)
        for t_i in range(12):
            lg_seq, _, st_seq = model.step_decode(seq_p[:, t_i], st_seq)
        lg_pre, _, st_pre = prefill_meta_state_batch(model, seq_p)
        assert torch.allclose(lg_seq, lg_pre, atol=1e-5)
        nxt_t = torch.tensor([11, 22], dtype=torch.long)
        lg_s2, _, _ = model.step_decode(nxt_t, st_seq)
        lg_p2, _, _ = model.step_decode(nxt_t, st_pre)
        assert torch.allclose(lg_s2, lg_p2, atol=1e-5)

        # Parité exacte _decode_beam_gpt_batch B=2 (longueurs distinctes) vs B=1 (< 1e-5)
        gpt = ModdedNanoGPTBaseline(
            vocab_size=384, d_model=64, n_heads=4, n_layers=2, d_ff=64, max_seq_len=64
        )
        tok_g = ASTByteTokenizer(384)
        p_pair = [torch.randint(4, 380, (10,)).tolist(), torch.randint(4, 380, (17,)).tolist()]
        c_b, pr_b, z_b = _decode_beam_gpt_batch(
            gpt,
            p_pair,
            tok_g,
            beam_size=2,
            max_gen_tokens=6,
            device=torch.device("cpu"),
            use_bf16=False,
        )
        for i_g, p_one in enumerate(p_pair):
            c1, pr1, z1 = _decode_beam_gpt_batch(
                gpt,
                [p_one],
                tok_g,
                beam_size=2,
                max_gen_tokens=6,
                device=torch.device("cpu"),
                use_bf16=False,
            )
            assert c_b[i_g] == c1[0]
            assert torch.allclose(z_b[i_g], z1[0], atol=1e-5)
            assert all(abs(a - b) < 1e-5 for a, b in zip(pr_b[i_g], pr1[0], strict=True))

    # Gradient non nul vers le routeur (w_cur / baseline_head) quand force_z=None
    model.train()
    model.zero_grad(set_to_none=True)
    loss_r, _ = wrapper.train_free_energy(x, y, tau=0.5, force_z=None)
    torch.autograd.backward(loss_r)
    assert (
        model.router.w_cur.weight.grad is not None
        and float(model.router.w_cur.weight.grad.abs().sum()) > 0.0
    )
    assert (
        model.router.baseline_head.weight.grad is not None
        and float(model.router.baseline_head.weight.grad.abs().sum()) > 0.0
    )
    model.eval()

    # Têtes calibrées et support pour tester l'arrêt inférence
    sup = SphericalVMFSupport(num_heads=4, head_dim=16, max_clusters=16)
    vh = nn.Linear(64, 1)
    bh = nn.Linear(64, 1)

    with torch.no_grad():
        x0 = model._resolve_init(x, None)
        st_enc = model._run_enc(x0)
        st_dec_0 = model._run_dec(st_enc, x0)
        z_0 = st_dec_0[:, -1]

        # (ii) Sortie k=0 si R_stop(z^(0)) <= lambda_c * rho_loop (ici 0.16)
        z_cluster = F.normalize(z_0.repeat(8, 1, 1) + 0.01 * torch.randn((16, 4, 16)), dim=-1)
        sup.fit(z_cluster, n_iters=15)
        vh.weight.zero_()
        vh.bias.fill_(8.0)  # c_m -> ~1
        bh.weight.zero_()
        bh.bias.fill_(-8.0)  # p_bot -> ~0
        res_fast = wrapper.infer_equilibrium(
            x, h0=2.0, support_model=sup, verifier_head=vh, bot_head=bh, pi_bot=0.0, force_z=force_z
        )
        assert res_fast.k_used == 0 and len(res_fast.risks) == 1

        # (iii) Arrêt immédiat si Delta R_0 == 0 (OOD pur : support vide / lointain)
        sup_far = SphericalVMFSupport(num_heads=4, head_dim=16, max_clusters=16)
        sup_far.fit(-z_cluster, n_iters=15)
        res_ood = wrapper.infer_equilibrium(
            x,
            h0=20.0,
            support_model=sup_far,
            verifier_head=vh,
            bot_head=bh,
            pi_bot=0.15,
            force_z=force_z,
        )
        assert res_ood.k_used == 0 and len(res_ood.risks) == 2

        # (iv) Décroissance monotone de k_used quand lambda_c augmente
        # Construire z^(0..3) tel que R_k décroît strictement le long des itérations
        st_decs, _, _ = wrapper._run_k_states(x[:1], max_k=3, force_z=force_z[:1])
        z_seq = [s[:, -1].float() for s in st_decs]
        # Ajuster un cluster autour de z^(3) pour que w_id et c croissent avec k
        z_target = z_seq[3]
        sup_mono = SphericalVMFSupport(num_heads=4, head_dim=16, max_clusters=8)
        sup_mono.fit(
            F.normalize(z_target.repeat(16, 1, 1) + 0.05 * torch.randn((16, 4, 16)), dim=-1),
            n_iters=15,
        )
        # Orienter vh sur la direction (z_3 - z_0)
        dir_flat = (z_seq[3] - z_seq[0]).reshape(1, -1)
        dir_flat = dir_flat / dir_flat.norm().clamp_min(1e-6)
        vh.weight.copy_(8.0 * dir_flat)
        vh.bias.copy_(-8.0 * (dir_flat @ z_seq[1].reshape(-1, 1)).squeeze())

        k_trace: list[int] = []
        for lam in (1e-4, 0.04, 0.5, 5.0):
            w_lam = AnytimeLoopWrapper(model, rho_loop=RHO_LOOP, k_max=3, lambda_c=lam)
            res_l = w_lam.infer_equilibrium(
                x[:1],
                h0=10.0,
                support_model=sup_mono,
                verifier_head=vh,
                bot_head=bh,
                pi_bot=0.1,
                force_z=force_z[:1],
            )
            k_trace.append(res_l.k_used)
        assert k_trace == sorted(k_trace, reverse=True), f"k_used non monotone : {k_trace}"


def test_n0_5_vmf_distillation_kl_and_fisher_rao_scaling() -> None:
    """N0-5 : Exactitude KL vMF analytique vs Monte-Carlo (< 2 %) & échelle mini-batch (Éq. 8)."""
    d_s = 48
    rng = np.random.default_rng(505)
    mu1 = rng.normal(size=d_s)
    mu1 /= np.linalg.norm(mu1)
    mu2 = rng.normal(size=d_s)
    mu2 /= np.linalg.norm(mu2)
    mu2 = 0.7 * mu1 + 0.7 * (mu2 - np.dot(mu2, mu1) * mu1)
    mu2 /= np.linalg.norm(mu2)

    for kappa in (35.0, 120.0):
        samples = _sample_vmf_wood(mu1, kappa, n_samples=50_000, seed=int(kappa))
        mc_kl = float(np.mean(kappa * (samples @ (mu1 - mu2))))
        a_d = float(bessel_ratio_a_d(d_s, torch.tensor([kappa], dtype=torch.float64)).item())
        exact_kl = kappa * a_d * float(1.0 - np.dot(mu1, mu2))
        rel_err = abs(exact_kl - mc_kl) / max(1e-8, mc_kl)
        assert rel_err < 0.02, f"KL mismatch kappa={kappa}: exact={exact_kl:.4f}, mc={mc_kl:.4f}"

    # Échelle mini-batch exacte de Éq. (8) : espérance indépendante de B
    torch.manual_seed(506)
    model = _make_tiny_meta_klein(n_heads=4, d_s=16)
    model.eval()
    sup = SphericalVMFSupport(num_heads=4, head_dim=16, max_clusters=8)
    sup.fit(F.normalize(torch.randn((32, 4, 16)), dim=-1), n_iters=10)
    consolidator = InternalizationConsolidator(model, sup)

    n_total, n_prev = 16, 32
    samples_c = [
        ConsolidationSample(
            zero_ids=torch.randint(0, 384, (12,)),
            zero_targets=torch.randint(0, 384, (12,)),
            prompt_pos=4,
            z_post_star=F.normalize(torch.randn((4, 16)), dim=-1),
        )
        for _ in range(n_total)
    ]
    theta_prev = consolidator.snapshot_params()
    # Perturber theta pour avoir une vraie pénalité Fisher-Rao non nulle
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.02 * torch.randn_like(p))
    fisher = {name: torch.ones_like(p) * 0.5 for name, p in model.named_parameters()}

    def eval_mean_for_bsz(bsz: int) -> float:
        losses: list[float] = []
        for s in range(0, n_total, bsz):
            chunk = samples_c[s : s + bsz]
            z_ids = torch.stack([c.zero_ids for c in chunk], dim=0)
            z_tgts = torch.stack([c.zero_targets for c in chunk], dim=0)
            p_pos = torch.tensor([c.prompt_pos for c in chunk], dtype=torch.long)
            z_post = torch.stack([c.z_post_star for c in chunk], dim=0)
            with torch.no_grad():
                loss, _ = consolidator.compute_m_step_batch_loss(
                    z_ids, z_tgts, p_pos, z_post, fisher, theta_prev, n_prev=n_prev, n_total=n_total
                )
            losses.append(float(loss.item()))
        return sum(losses) / float(len(losses))

    l_full = eval_mean_for_bsz(16)
    l_b4 = eval_mean_for_bsz(4)
    l_b8 = eval_mean_for_bsz(8)
    assert abs(l_b4 - l_full) < 1e-4, f"B=4 ({l_b4}) != full ({l_full})"
    assert abs(l_b8 - l_full) < 1e-4, f"B=8 ({l_b8}) != full ({l_full})"

    # Parité Fisher sans biais batch_size (B=1 == B=8)
    f_b1 = consolidator.compute_fisher_diagonal(samples_c[:8], batch_size=1)
    f_b8 = consolidator.compute_fisher_diagonal(samples_c[:8], batch_size=8)
    sum_f1 = sum(float(v.sum().item()) for v in f_b1.values())
    sum_f8 = sum(float(v.sum().item()) for v in f_b8.values())
    assert sum_f1 > 0.0 and abs(sum_f1 - sum_f8) / sum_f1 < 1e-6


def test_n0_6_spherical_integrity_expand_capacity_and_bwt() -> None:
    """N0-6 : Expansion zéro-choc (< 1e-6), intégrité sphérique (< 1e-6) et BWT >= 0 sur 2 tâches."""
    torch.manual_seed(606)
    model = _make_tiny_meta_klein(n_heads=4, d_s=16)
    model.eval()
    x = torch.randint(0, 384, (2, 16))
    with torch.no_grad():
        logits_before, _, drift = model.forward_logits_hidden_drift(x)
        assert drift < 1e-6, f"Dérive sphérique excessive : {drift}"

        expanded = expand_meta_klein_heads(model, delta_heads=2)
        expanded.eval()
        logits_after, _, drift_after = expanded.forward_logits_hidden_drift(x)
        max_delta = float((logits_before - logits_after).abs().max().item())
        assert expanded.n_spheres == 6
        assert max_delta < 1e-6, f"Choc d'expansion trop grand : {max_delta}"
        assert drift_after < 1e-6, f"Dérive post-expansion : {drift_after}"

    # BWT >= 0 sur consolidation séquentielle 2 tâches CPU sous Éq. (8)
    torch.manual_seed(607)
    m2 = _make_tiny_meta_klein(n_heads=4, d_s=16)
    sup = SphericalVMFSupport(num_heads=4, head_dim=16, max_clusters=16)
    consolidator = InternalizationConsolidator(m2, sup)

    def make_task_batch(prefix_tok: int, target_tok: int, count: int) -> list[ConsolidationSample]:
        out: list[ConsolidationSample] = []
        for idx in range(count):
            full_seq = torch.tensor(
                [1, prefix_tok, 10 + (idx % 3), 8, target_tok, target_tok + 1, 2],
                dtype=torch.long,
            )
            inp_seq = full_seq[:-1]
            tgts = full_seq[1:].clone()
            tgts[
                :3
            ] = -100  # prédit à partir de pos 3 (<target>) -> [target_tok, target_tok+1, <eos>]
            out.append(
                ConsolidationSample(
                    zero_ids=inp_seq,
                    zero_targets=tgts,
                    prompt_pos=3,
                    z_post_star=F.normalize(torch.ones((4, 16)), dim=-1),
                )
            )
        return out

    task1 = make_task_batch(20, 40, 8)
    task2 = make_task_batch(30, 50, 8)

    def task_acc(samples: list[ConsolidationSample]) -> float:
        m2.eval()
        ok = 0
        with torch.no_grad():
            for s in samples:
                lg = m2(s.zero_ids.unsqueeze(0))[0]
                pred4 = int(lg[3].argmax().item())
                pred5 = int(lg[4].argmax().item())
                if pred4 == int(s.zero_targets[3].item()) and pred5 == int(
                    s.zero_targets[4].item()
                ):
                    ok += 1
        return float(ok) / float(len(samples))

    # Apprendre Tâche 1 (< 2 s CPU)
    consolidator.m_step(task1, [], fisher_diag=None, n_prev=0, epochs=12, batch_size=4, lr=6e-3)
    acc_t1_before = task_acc(task1)
    assert acc_t1_before >= 0.85, f"Tâche 1 non apprise : {acc_t1_before}"

    # Capturer Fisher & consolider Tâche 2 avec replay
    fisher1 = consolidator.compute_fisher_diagonal(task1)
    consolidator.m_step(
        task2, task1, fisher_diag=fisher1, n_prev=len(task1), epochs=12, batch_size=4, lr=6e-3
    )
    acc_t1_after = task_acc(task1)
    bwt = acc_t1_after - acc_t1_before
    assert bwt >= 0.0, f"Oubli catastrophique : BWT={bwt:.3f} ({acc_t1_before} -> {acc_t1_after})"

    # Expansion en cours de cycle suivie d'un second m_step sur replay_buffer mixte sans crash
    cal_recs = [
        CalibrationRecord(z_state=s.z_post_star, passed=1.0, is_unsat=0.0) for s in task1[:4]
    ]
    consolidator.expand_if_stagnating(
        fisher1, delta_heads=2, samples=task1, calibration_records=cal_recs
    )
    assert consolidator.model.n_spheres == 6
    consolidator.m_step(
        task1[:4],
        task1[4:],
        fisher_diag=fisher1,
        n_prev=4,
        calibration_records=cal_recs,
        epochs=1,
        batch_size=4,
        lr=1e-3,
    )


def test_n0_7_autograd_leak_tightness() -> None:
    """N0-7 : Étanchéité autograd stricte (zéro fuite sur H_0, sg(z_post^*), V et vMF.fit)."""
    ex = SafeASTExecutor(256)
    gram = ProgramGrammar(ex)
    spec = gram.generate(family="A", spec_type="TypeI", seed=0)
    h0 = compute_mdl_h0(spec)
    assert isinstance(h0, float) and math.isfinite(h0)

    ep = PySynthEpisode(spec, ex)
    assert spec.gold_code is not None
    assert isinstance(ep.verify_final(spec.gold_code), bool)

    z_ver = F.normalize(torch.randn((24, 4, 16)), dim=-1).requires_grad_(True)
    sup = SphericalVMFSupport(num_heads=4, head_dim=16, max_clusters=8)
    sup.fit(z_ver, n_iters=10)
    assert z_ver.grad is None

    model = _make_tiny_meta_klein(n_heads=4, d_s=16)
    consolidator = InternalizationConsolidator(model, sup)
    z_post_probe = F.normalize(torch.randn((2, 4, 16)), dim=-1).requires_grad_(True)
    z_ids = torch.randint(0, 384, (2, 10))
    z_tgts = torch.randint(0, 384, (2, 10))

    loss, _ = consolidator.compute_m_step_batch_loss(
        z_ids, z_tgts, 4, z_post_probe, None, None, n_prev=0, n_total=2
    )
    torch.autograd.backward(loss)
    assert z_post_probe.grad is None, "Fuite autograd à travers sg(z_post^*)"


def test_n0_8_pysynth_sandbox_determinism_and_safety() -> None:
    """N0-8 : Sécurité, fuel exact, vitesse >= 5 000 exec/s et 100 % certificats Type III."""
    ex = SafeASTExecutor(fuel_limit=256)

    # 1. Blocage boucle / fuel exact
    long_loop = (
        "def f(xs):\n    acc = 0\n    for i in range(400):\n        acc += i\n    return acc"
    )
    res_loop = ex.run(long_loop, [1, 2])
    assert not res_loop.ok and res_loop.error_type == "FuelExhausted"
    assert res_loop.fuel_used == 256

    # 2. Blocage imports, dunder, attributs, while
    forbidden_codes = [
        "import os\ndef f(xs):\n    return xs",
        "def f(xs):\n    return __import__('os')",
        "def f(xs):\n    return open('/etc/passwd')",
        "def f(xs):\n    while True:\n        pass\n    return xs",
        "def f(xs):\n    return xs.__class__",
    ]
    for bad in forbidden_codes:
        r_bad = ex.run(bad, [1, 2, 3])
        assert not r_bad.ok, f"Code dangereux non bloqué : {bad}"

    # 3. Déterminisme & vitesse >= 5 000 exec/s CPU mono-cœur
    fast_code = "def f(xs):\n    return [x * 2 + 1 for x in xs]"
    r1 = ex.run(fast_code, [1, 2, 3])
    r2 = ex.run(fast_code, [1, 2, 3])
    assert r1 == r2 and r1.ok and r1.value == [3, 5, 7]

    n_runs = 5000
    t0 = time.perf_counter()
    for _ in range(n_runs):
        ex.run(fast_code, [1, 2, 3, 4])
    elapsed = time.perf_counter() - t0
    rate = float(n_runs) / max(1e-6, elapsed)
    assert rate >= 5000.0, f"Vitesse insuffisante : {rate:.0f} exec/s < 5000"

    # 4. Certificat exact V_bot(x)=1 sur 100 % des Type III + 0 OOV C0 + 0 % troncature à 256 (500 graines/fam)
    gram = ProgramGrammar(ex)
    tok = ASTByteTokenizer(384)
    c0_toks: set[int] = set()
    for s in range(250):
        sp_a = gram.generate(family="A", spec_type="TypeI", seed=s)
        assert sp_a.gold_code is not None
        c0_toks.update(tok.encode_text(sp_a.gold_code))

    for fam in ("A", "B", "C", "D", "E"):
        for s in range(500):
            sp_f = gram.generate(family=fam, spec_type="TypeI", seed=s)
            assert sp_f.gold_code is not None
            assert len(sp_f.heldout_io) == 16
            assert set(tok.encode_text(sp_f.gold_code)).issubset(c0_toks)
            ids_f, plen_f = tok.encode_episode_sample(
                sp_f,
                attempt=sp_f.initial_attempt,
                feedback="trace:[1,2]->[3]:ok",
                target=sp_f.gold_code,
                max_len=256,
            )
            assert tok.decode_ids(ids_f[plen_f:], strip_special=True) == sp_f.gold_code

    for seed in range(60):
        sp_ii = gram.generate(family="B", spec_type="TypeII", seed=seed)
        assert sp_ii.gold_code is not None
        assert len(sp_ii.heldout_io) == 16
        assert set(tok.encode_text(sp_ii.gold_code)).issubset(c0_toks)

        spec_iii = gram.generate(family="A", spec_type="TypeIII", seed=seed)
        assert verify_unsat_certificate(spec_iii)
        ep = PySynthEpisode(spec_iii, ex)
        assert not ep.verify_final(spec_iii.initial_attempt)
        assert ep.query_spec_oracle([1, 2, 3]).is_unsat
        assert ep.verify_abstention(True)
        ids, _ = tok.encode_episode_sample(spec_iii, max_len=256)
        assert len(ids) <= 256

    # 5. _filter_valid_candidates avec observed_oracle_io élimine un leurre Type II
    from oracle.bench_active_internalization_gpu import _filter_valid_candidates

    sp_ii_dec = gram.generate(family="B", spec_type="TypeII", seed=7)
    assert sp_ii_dec.gold_code is not None
    assert sp_ii_dec.decoy_code is not None
    assert sp_ii_dec.distinguishing_input is not None
    ep_ii = PySynthEpisode(sp_ii_dec, ex)
    obs_dist = ep_ii.query_spec_oracle(list(sp_ii_dec.distinguishing_input))
    assert obs_dist.ok and not obs_dist.is_unsat and obs_dist.value is not None
    dist_val: int | tuple[int, ...] = (
        tuple(obs_dist.value) if isinstance(obs_dist.value, list) else int(obs_dist.value)
    )
    c_before, _, _ = _filter_valid_candidates(
        [sp_ii_dec.decoy_code, sp_ii_dec.gold_code],
        [0.5, 0.5],
        list(sp_ii_dec.prompt_io),
        ex,
    )
    assert sp_ii_dec.decoy_code in c_before and sp_ii_dec.gold_code in c_before
    c_after, _, _ = _filter_valid_candidates(
        [sp_ii_dec.decoy_code, sp_ii_dec.gold_code],
        [0.5, 0.5],
        [*sp_ii_dec.prompt_io, (sp_ii_dec.distinguishing_input, dist_val)],
        ex,
    )
    assert c_after == [sp_ii_dec.gold_code], f"Leurre Type II non éliminé : {c_after}"
