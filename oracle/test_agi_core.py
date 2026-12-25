"""Tests déterministes des invariants `AGICore` et `VnmDecisionPolicy` (`N0`)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from oracle.agi_core import (
    AGICore,
    AGICoreConfig,
    OptionScore,
    P5Scenario,
    UtilityTable,
    VnmDecisionPolicy,
    evaluate_p5_policy,
    load_p5_scenarios,
    run_all_n0,
    score_options_lm,
)
from oracle.bench_prose_duel_gpu import ModernTransformerLM
from oracle.fast_optim import FastMuonAdamW


def _tiny_cfg(**overrides: float) -> AGICoreConfig:
    params: dict[str, int | float] = {
        "vocab_size": 128,
        "d_model": 32,
        "n_heads": 2,
        "d_ff": 64,
        "n_prelude": 2,
        "n_loop_blocks": 1,
        "n_phases": 4,
        "stop_tol": 0.5,
        "max_eval_rounds": 4,
        "chunk_head_tokens": 5,
        "rope_init_len": 16,
    }
    params.update(overrides)
    return AGICoreConfig(
        vocab_size=int(params["vocab_size"]),
        d_model=int(params["d_model"]),
        n_heads=int(params["n_heads"]),
        d_ff=int(params["d_ff"]),
        n_prelude=int(params["n_prelude"]),
        n_loop_blocks=int(params["n_loop_blocks"]),
        n_phases=int(params["n_phases"]),
        stop_tol=float(params["stop_tol"]),
        max_eval_rounds=int(params["max_eval_rounds"]),
        chunk_head_tokens=int(params["chunk_head_tokens"]),
        rope_init_len=int(params["rope_init_len"]),
    )


def test_n0_all_gates_pass() -> None:
    report = run_all_n0()
    assert report["all_n0_pass"] is True


def test_rope_auto_grow_and_hidden_return() -> None:
    torch.manual_seed(0)
    model = AGICore(_tiny_cfg(rope_init_len=16))
    model.eval()
    x = torch.randint(0, 128, (2, 37), dtype=torch.long)
    with torch.no_grad():
        out_p1 = model(x, r_rounds=1, use_polyphase=False, return_hidden=True)
        out_p2 = model(x, r_rounds=2, use_polyphase=True, phi_0=0.0, return_hidden=True)
    assert out_p1.hidden is not None and out_p1.hidden.shape == (2, 37, 32)
    assert out_p2.hidden is not None and out_p2.hidden.shape == (4, 2, 37, 32)
    assert model.get_buffer("_rope_cos").shape[2] >= 37


def test_adaptive_eval_only_and_causal() -> None:
    torch.manual_seed(3)
    model = AGICore(_tiny_cfg(stop_tol=0.9))
    x = torch.randint(0, 128, (2, 12), dtype=torch.long)
    model.train()
    with pytest.raises(ValueError, match="adaptive=True"):
        model(x, adaptive=True)

    model.eval()
    x_pert = x.clone()
    x_pert[:, 6:] = (x_pert[:, 6:] + 11) % 128
    with torch.no_grad():
        out_a = model(x, r_rounds=4, adaptive=True, use_polyphase=False)
        out_b = model(x_pert, r_rounds=4, adaptive=True, use_polyphase=False)
    assert out_a.log_p_mix is not None and out_b.log_p_mix is not None
    assert out_a.per_token_rounds is not None
    assert float((out_a.log_p_mix[:, :6] - out_b.log_p_mix[:, :6]).abs().max().item()) == 0.0
    assert out_a.avg_rounds_per_token >= 1.0


def test_extract_pooled_embedding_handles_all_pad() -> None:
    torch.manual_seed(5)
    model = AGICore(_tiny_cfg())
    model.eval()
    x = torch.tensor([[1, 5, 7, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.long)
    with torch.no_grad():
        emb = model.extract_pooled_embedding(x, pad_id=0, r_rounds=1, use_polyphase=True)
    assert emb.shape == (2, 32)
    assert bool(torch.isfinite(emb).all().item())
    assert float((emb.norm(dim=-1) - 1.0).abs().max().item()) < 1e-5


def _has_grad(param: torch.nn.Parameter) -> bool:
    return param.grad is not None


def test_fast_muon_adamw_phase_switch() -> None:
    torch.manual_seed(7)
    model = AGICore(_tiny_cfg())
    opt = FastMuonAdamW(model, lr_muon=1e-2, lr_adam=1e-3)
    x = torch.randint(0, 128, (2, 10), dtype=torch.long)
    t = torch.randint(0, 128, (2, 10), dtype=torch.long)

    # Phase 1
    opt.zero_grad()
    out1 = model(x, targets=t, r_rounds=1, use_polyphase=False, return_log_p_mix=False)
    assert out1.loss is not None
    out1.loss.backward()
    assert not _has_grad(model.phase_a)
    assert not _has_grad(model.phase_b)
    opt.step()

    # Phase 2
    opt.zero_grad()
    out2 = model(x, targets=t, r_rounds=2, use_polyphase=True, return_log_p_mix=False)
    assert out2.loss is not None
    out2.loss.backward()
    assert _has_grad(model.phase_a)
    assert _has_grad(model.phase_b)
    opt.step()


def _enc_utf8(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def test_exact_param_count_formula() -> None:
    cfg = AGICoreConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_prelude=2,
        n_loop_blocks=2,
    )
    model = AGICore(cfg)
    actual = sum(p.numel() for p in model.parameters())
    emb_p = cfg.vocab_size * cfg.d_model
    d, df, dh = cfg.d_model, cfg.d_ff, cfg.d_model // cfg.n_heads
    blk_p = 2 * d + 2 * dh + 4 * d * d + 3 * d * df
    expected = (
        emb_p
        + (cfg.n_prelude + cfg.n_loop_blocks) * blk_p
        + (d + d * d)
        + (2 * d * d + 2 * d)
        + 3 * d
    )
    assert actual == expected


def test_vnm_policy_calibration_monotonicity_and_real_scoring() -> None:
    ut = UtilityTable(u_correct=1.0, u_wrong=-2.0, u_ask=-0.1, u_abstain=-0.25)
    sc_clear = OptionScore(
        options=("yes", "no"),
        raw_log_probs=(-1.0, -5.0),
        norm_scores_nats_per_byte=(-0.3, -2.5),
        probs=(0.9, 0.1),
        option_jsds=(0.01, 0.01),
        best_idx=0,
        margin_nats=2.2,
        mean_jsd=0.01,
    )
    sc_amb = OptionScore(
        options=("yes", "no"),
        raw_log_probs=(-2.0, -2.0),
        norm_scores_nats_per_byte=(-0.6, -0.6),
        probs=(0.5, 0.5),
        option_jsds=(0.35, 0.35),
        best_idx=0,
        margin_nats=0.0,
        mean_jsd=0.35,
    )
    scenarios = [
        P5Scenario("t1", "train", "code", False, "p1", ("yes", "no"), "yes", "answer", "", "", ut),
        P5Scenario("t2", "train", "code", False, "p2", ("yes", "no"), "yes", "answer", "", "", ut),
        P5Scenario(
            "t3", "train", "code", True, "p3", ("yes", "no"), "yes", "a_ask", "q?", "yes", ut
        ),
        P5Scenario("t4", "train", "code", True, "p4", ("yes", "no"), "no", "a_ask", "q?", "no", ut),
    ]
    pol_jsd = VnmDecisionPolicy.fit([sc_clear, sc_clear, sc_amb, sc_amb], scenarios, use_jsd=True)
    pol_no_jsd = VnmDecisionPolicy.fit(
        [sc_clear, sc_clear, sc_amb, sc_amb], scenarios, use_jsd=False
    )
    assert pol_jsd.calibration.inv_temp > 0.0
    assert pol_no_jsd.calibration.beta_jsd == 0.0
    assert pol_jsd.decide(sc_clear, ut).action == "answer"
    assert pol_jsd.decide(sc_amb, ut).action == "a_ask"
    assert pol_jsd.decide(sc_amb, UtilityTable(1.0, -2.0, -2.0, -0.25)).action == "abstain"

    # Scorage réel sur AGICore et ModernTransformerLM avec encodage UTF-8 octets.
    torch.manual_seed(11)
    core = AGICore(_tiny_cfg(vocab_size=256))
    base = ModernTransformerLM(vocab_size=256, d_model=32, n_layers=2, n_heads=2, d_ff=64)
    s_core = score_options_lm(
        core, _enc_utf8, "Test ?", ("opt_a", "option_plus_longue"), use_polyphase=True
    )
    s_base = score_options_lm(base, _enc_utf8, "Test ?", ("opt_a", "option_plus_longue"))
    assert math.isclose(sum(s_core.probs), 1.0, abs_tol=1e-6)
    assert math.isclose(sum(s_base.probs), 1.0, abs_tol=1e-6)
    assert s_core.mean_jsd > 0.0
    assert s_base.mean_jsd == 0.0

    # (d) Évaluation 2 tours sur vrais scénarios si présents dans le workspace.
    p5_train = Path("data/spec_suite/p5_clarification/scenarios_train.jsonl")
    if p5_train.exists():
        loaded = load_p5_scenarios(p5_train)[:4]
        res_vnm = evaluate_p5_policy(
            core, _enc_utf8, pol_jsd, loaded, policy_mode="vnm", use_polyphase=True
        )
        res_aa = evaluate_p5_policy(
            core, _enc_utf8, pol_jsd, loaded, policy_mode="always_answer", use_polyphase=True
        )
        assert res_vnm["n_scenarios"] == 4
        assert res_aa["ask_rate"] == 0.0


def test_score_options_lm_no_separator_length_bias() -> None:
    torch.manual_seed(17)
    base = ModernTransformerLM(vocab_size=256, d_model=32, n_layers=2, n_heads=2, d_ff=64)
    with torch.no_grad():
        base.emb.weight.zero_()
    sc = score_options_lm(base, _enc_utf8, "Action ?", ("dry_run", "deploy_prod"))
    assert abs(sc.norm_scores_nats_per_byte[0] - sc.norm_scores_nats_per_byte[1]) < 1e-4
    assert math.isclose(sc.probs[0], 0.5, abs_tol=1e-4)


def test_vnm_all_three_actions_and_post_scores_fit() -> None:
    ut = UtilityTable(u_correct=1.0, u_wrong=-2.0, u_ask=-0.1, u_abstain=-0.25)
    vnm = VnmDecisionPolicy()
    d_answer = vnm.decide_from_probs(("a", "b"), 0, 0.99, ut, p_post_correct=1.0)
    d_ask = vnm.decide_from_probs(("a", "b"), 0, 0.50, ut, p_post_correct=0.95)
    d_abstain = vnm.decide_from_probs(("a", "b"), 0, 0.50, ut, p_post_correct=0.55)
    assert d_answer.action == "answer"
    assert d_ask.action == "a_ask"
    assert d_abstain.action == "abstain"

    sc_ok = OptionScore(
        ("yes", "no"), (-1.0, -4.0), (-0.3, -2.0), (0.85, 0.15), (0.01, 0.01), 0, 1.7, 0.01
    )
    sc_amb = OptionScore(
        ("yes", "no"), (-2.0, -2.0), (-0.6, -0.6), (0.5, 0.5), (0.3, 0.3), 0, 0.0, 0.3
    )
    scenarios = [
        P5Scenario("a1", "train", "code", False, "p1", ("yes", "no"), "yes", "answer", "", "", ut),
        P5Scenario(
            "a2", "train", "code", True, "p2", ("yes", "no"), "yes", "a_ask", "q?", "yes", ut
        ),
        P5Scenario("a3", "train", "code", True, "p3", ("yes", "no"), "no", "a_ask", "q?", "no", ut),
    ]
    pol = VnmDecisionPolicy.fit(
        [sc_ok, sc_amb, sc_amb], scenarios, post_scores=[None, sc_ok, sc_amb]
    )
    # 1 bonne réponse post-clarification sur 2 -> lissage de Laplace = (1+1)/(2+2) = 0.5
    assert math.isclose(pol.calibration.p_post_correct, 0.5, abs_tol=1e-9)
    assert math.isfinite(pol.calibration.intercept)
    # Sur p2/p3 avec p_post=0.5, eu_ask = -0.1 + max(-0.5, -0.25) = -0.35 < -0.25 -> abstain
    assert pol.decide_from_probs(("yes", "no"), 0, 0.50, ut).action == "abstain"


def test_phase1_matches_direct_cross_entropy_and_zero_breaks() -> None:
    torch.manual_seed(23)
    model = AGICore(_tiny_cfg(chunk_head_tokens=5))
    x = torch.randint(0, 128, (1, 17), dtype=torch.long)
    t = torch.randint(0, 128, (1, 17), dtype=torch.long)

    model.train()
    model.zero_grad(set_to_none=True)
    out_p1 = model(x, targets=t, r_rounds=1, use_polyphase=False, return_log_p_mix=False)
    assert out_p1.loss is not None
    out_p1.loss.backward()
    grads_p1 = {
        name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None
    }

    model.zero_grad(set_to_none=True)
    out_hid = model(x, r_rounds=1, use_polyphase=False, return_hidden=True, return_log_p_mix=False)
    assert out_hid.hidden is not None
    logits = model.head(out_hid.hidden)
    loss_ce: torch.Tensor = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, 128), t.reshape(-1)
    )
    torch.autograd.backward(loss_ce)
    assert abs(float((out_p1.loss - loss_ce).item())) < 1e-6
    for name, g_ref in grads_p1.items():
        param = dict(model.named_parameters())[name]
        assert param.grad is not None
        assert float((param.grad - g_ref).abs().max().item()) < 1e-6

    torch._dynamo.reset()
    expl = torch._dynamo.explain(
        lambda: model(x, targets=t, r_rounds=1, use_polyphase=False, return_log_p_mix=False)
    )()
    assert expl.graph_break_count == 0


def test_chunked_polyphase_non_multiple_bt_parity() -> None:
    torch.manual_seed(29)
    model = AGICore(_tiny_cfg(chunk_head_tokens=5))
    x = torch.randint(0, 128, (1, 17), dtype=torch.long)
    t = torch.randint(0, 128, (1, 17), dtype=torch.long)
    model.train()

    model.zero_grad(set_to_none=True)
    out_full = model(
        x,
        targets=t,
        r_rounds=1,
        use_polyphase=True,
        phi_0=0.1,
        compute_jsd=True,
        return_log_p_mix=True,
    )
    assert out_full.loss is not None and out_full.epistemic_jsd is not None
    out_full.loss.backward()
    grads_full = {
        name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None
    }

    model.zero_grad(set_to_none=True)
    out_chk = model(
        x,
        targets=t,
        r_rounds=1,
        use_polyphase=True,
        phi_0=0.1,
        compute_jsd=True,
        return_log_p_mix=False,
    )
    assert out_chk.loss is not None and out_chk.epistemic_jsd is not None
    assert out_chk.log_p_mix is None
    out_chk.loss.backward()
    assert abs(float((out_full.loss - out_chk.loss).item())) < 1e-5
    assert float((out_full.epistemic_jsd - out_chk.epistemic_jsd).abs().max().item()) < 1e-5
    for name, g_ref in grads_full.items():
        param = dict(model.named_parameters())[name]
        assert param.grad is not None
        assert float((param.grad - g_ref).abs().max().item()) < 1e-4
