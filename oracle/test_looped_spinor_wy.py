"""Tests déterministes CPU pour `oracle/looped_spinor_wy.py` (zéro mock)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from oracle.looped_spinor_wy import (
    EXPECTED_TOPOLOGY_PARAMS,
    MANIFOLD_EPS,
    TAU_LOG_MAX,
    TAU_LOG_MIN,
    TOPOLOGY_NAMES,
    SpinorWYConfig,
    SpinorWYLM,
    build_spinor_optimizer,
    build_topology_model,
    compute_binary_auroc,
    compute_glial_metrics,
    compute_glial_tension,
    count_topology_params_analytic,
    measure_w8a8_layer_diagnostics,
    project_su2_manifold,
    run_looped_spinor_wy_n0,
)


def test_looped_spinor_wy_n0_all_pass() -> None:
    """Toutes les portes `N0-1..N0-5` passent sur CPU compact (`< 10 s`)."""
    rep = run_looped_spinor_wy_n0()
    assert rep["all_n0_pass"] is True


def test_all_six_topologies_exact_instantiated_params() -> None:
    """Les 6 topologies instanciées correspondent exactement aux comptages analytiques et audités."""
    for name in TOPOLOGY_NAMES:
        expected = EXPECTED_TOPOLOGY_PARAMS[name]
        assert count_topology_params_analytic(name) == expected
        model = build_topology_model(name, use_triton=False)
        assert model.num_parameters() == expected


def test_no_graph_retention_phantom1_and_bptt_k2() -> None:
    """`A2_loop_k3` (`grad_steps=1`) ne retient aucun graphe sur `k=1,2`, mais propage à `emb` via `h0`."""
    torch.manual_seed(0)
    cfg_p1 = SpinorWYConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=32,
        n_iters=3,
        grad_steps=1,
        use_triton=False,
    )
    m_p1 = SpinorWYLM(cfg_p1)
    x = torch.randint(0, 64, (2, 16), dtype=torch.long)
    y = torch.randint(0, 64, (2, 16), dtype=torch.long)

    call_grad_flags: list[bool] = []
    orig_core = m_p1.core_step

    def _spy_core(h_in: torch.Tensor) -> torch.Tensor:
        call_grad_flags.append(torch.is_grad_enabled())
        return orig_core(h_in)

    out_p1 = m_p1.forward_loop(x, core_fn=_spy_core)
    assert call_grad_flags == [False, False, True]
    loss = F.cross_entropy(out_p1.logits.reshape(-1, 64), y.reshape(-1)) + 0.05 * out_p1.fp_loss
    loss.backward()
    assert m_p1.emb.weight.grad is not None
    assert float(m_p1.emb.weight.grad.abs().max().item()) > 0.0

    # Sonde optionnelle K_train=2, grad_steps=2 (BPTT exact)
    call_grad_bptt: list[bool] = []
    m_k2 = SpinorWYLM(
        SpinorWYConfig(
            vocab_size=64,
            d_model=32,
            n_layers=2,
            n_heads=2,
            d_ff=32,
            n_iters=2,
            grad_steps=2,
            use_triton=False,
        )
    )
    orig_core_k2 = m_k2.core_step

    def _spy_core_k2(h_in: torch.Tensor) -> torch.Tensor:
        call_grad_bptt.append(torch.is_grad_enabled())
        return orig_core_k2(h_in)

    out_k2 = m_k2.forward_loop(x, core_fn=_spy_core_k2)
    assert call_grad_bptt == [True, True]
    assert torch.isfinite(out_k2.logits).all()


def test_tau_log_clamp_and_tttfk_contract() -> None:
    """`tau_log` est borné à `[-2, 5]` et `forward_logits_and_hidden` respecte exactement `TTT-FK`."""
    cfg = SpinorWYConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=0,
        n_iters=2,
        grad_steps=1,
        use_triton=False,
    )
    model = SpinorWYLM(cfg).eval()
    x = torch.randint(0, 64, (2, 12), dtype=torch.long)

    with torch.no_grad():
        model.logit_scale_log.fill_(99.0)
        assert float(model.logit_scale().item()) == pytest.approx(math.exp(TAU_LOG_MAX), rel=1e-6)
        logits_hi, h_hi = model.forward_logits_and_hidden(x)
        expected_hi = model.logit_scale() * model.head(h_hi)
        assert float((logits_hi - expected_hi).abs().max().item()) < 1e-5

        model.logit_scale_log.fill_(-99.0)
        assert float(model.logit_scale().item()) == pytest.approx(math.exp(TAU_LOG_MIN), rel=1e-6)
        logits_lo, h_lo = model.forward_logits_and_hidden(x)
        expected_lo = model.logit_scale() * model.head(h_lo)
        assert float((logits_lo - expected_lo).abs().max().item()) < 1e-5


def test_glial_tension_k1_and_auroc_ties() -> None:
    """Glial est bien défini à `K=1` (`r_bar_0 = r_0`, `tau_glia[:, 0] == 0`) et l'AUROC gère les ex-æquo."""
    scores = torch.tensor([0.1, 0.5, 0.5, 0.9])
    labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
    assert compute_binary_auroc(scores, labels) == pytest.approx(0.875, abs=1e-6)

    # Vérification exacte de _causal_ema_trace via compute_glial_tension
    r = torch.tensor([[0.4, 0.8, 0.2, 1.0, 0.6]], dtype=torch.float32)
    tau_glia, r_bar = compute_glial_tension(r, window=4)
    assert float(tau_glia[0, 0].item()) == 0.0
    assert float(r_bar[0, 0].item()) == pytest.approx(0.4, abs=1e-6)
    expected_r1 = 0.75 * 0.4 + 0.25 * 0.8
    assert float(r_bar[0, 1].item()) == pytest.approx(expected_r1, abs=1e-6)
    assert float(tau_glia[0, 1].item()) == pytest.approx(max(0.0, 0.8 - 0.4), abs=1e-6)

    # Test sur modèle K=1 avec burn-in t >= 64
    cfg = SpinorWYConfig(
        vocab_size=64,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=0,
        n_iters=1,
        grad_steps=1,
        use_triton=False,
    )
    model = SpinorWYLM(cfg).eval()
    toks = torch.randint(0, 64, (1, 80), dtype=torch.long)
    with torch.no_grad():
        out = model.forward_loop(toks[:, :-1])
        metrics = compute_glial_metrics(out.tau_fast, out.tau_glia, out.logits, toks[:, 1:])
    assert metrics["burn_in"] == 64.0
    assert metrics["n_tokens"] == 15.0
    assert 0.0 <= metrics["auroc_tau_glia"] <= 1.0


def test_w8a8_diagnostics_separates_c1_attention_and_ff_down() -> None:
    """Les diagnostics `W8A8` séparent `manifold`, `w_o`, `ff_down` et `attn_o_proj` (`C1`)."""
    cfg = SpinorWYConfig(
        vocab_size=64,
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        attn_layer_indices=(1,),
        use_triton=False,
    )
    model = SpinorWYLM(cfg).eval()
    toks = torch.randint(0, 64, (2, 16), dtype=torch.long)
    rep = measure_w8a8_layer_diagnostics(
        model, toks, quantize_weights=True, quantize_activations=True, act_mode="per_tensor"
    )
    man = rep["manifold"]
    wo = rep["w_o"]
    ffd = rep["ff_down"]
    attn_o = rep["attn_o_proj"]
    assert isinstance(man, dict) and isinstance(wo, dict) and isinstance(ffd, dict)
    assert isinstance(attn_o, dict) and "blocks.1.o_proj" in attn_o
    assert float(man["max_outlier_ratio"]) <= 2.0 + 1e-4
    assert float(man["min_sqnr_per_tensor_db"]) >= 40.0
    assert float(wo["max_abs"]) <= 2.0 + 1e-5
    assert float(ffd["count"]) == 2.0


def test_adaptive_halting_monotone_and_antipodal_bound() -> None:
    """Le plafond adaptatif `max_active_k` est monotone décroissant et la borne antipodale est `500 <= 2e3`."""
    h1 = torch.tensor([[2.0, 0.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
    h2 = torch.tensor([[-2.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    out = project_su2_manifold(0.5 * h1 + 0.5 * h2, eps=MANIFOLD_EPS)
    out.sum().backward()
    assert h1.grad is not None
    assert float(h1.grad.abs().max().item()) == pytest.approx(500.0, abs=1e-2)

    cfg = SpinorWYConfig(
        vocab_size=64,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=0,
        n_iters=3,
        grad_steps=1,
        use_triton=False,
    )
    model = SpinorWYLM(cfg).eval()
    st = model.init_decode_states(1, torch.device("cpu"), torch.float32)
    tok = torch.tensor([3], dtype=torch.long)
    with torch.no_grad():
        prev_k = st.max_active_k
        for _ in range(4):
            _, _, _, st = model.step_decode(tok, st, eps_halt=10.0)
            assert st.max_active_k <= prev_k
            prev_k = st.max_active_k
    assert st.max_active_k == 1

    # Vérifie que SpinorMuonAdamW ne met jamais w_omega/freq_log/q_norm/k_norm dans Muon à H=16.
    m16 = SpinorWYLM(
        SpinorWYConfig(
            vocab_size=64,
            d_model=512,
            n_layers=2,
            n_heads=16,
            d_ff=64,
            attn_layer_indices=(1,),
            use_triton=False,
        )
    )
    opt = build_spinor_optimizer(m16)
    assert opt.param_routing["blocks.0.wy.w_omega.weight"] == "adam_gates"
    assert opt.param_routing["blocks.0.wy.freq_log"] == "adam_gates"
    assert opt.param_routing["logit_scale_log"] == "adam_nodecay"
    assert opt.param_routing["blocks.1.q_proj.weight"] == "muon"
    assert opt.param_routing["blocks.1.q_norm.weight"] == "adam_nodecay"


def test_c1_hybrid_forward_matches_step_decode() -> None:
    """Parité exacte `forward_loop == step_decode` sur `C1_hybrid15_1` (`KV-cache + pos_offset`)."""
    torch.manual_seed(11)
    for n_it in (1, 2):
        cfg = SpinorWYConfig(
            vocab_size=64,
            d_model=64,
            n_layers=2,
            n_heads=2,
            d_ff=64,
            n_iters=n_it,
            grad_steps=1,
            attn_layer_indices=(1,),
            use_triton=False,
        )
        model = SpinorWYLM(cfg).eval()
        toks = torch.randint(0, 64, (2, 17), dtype=torch.long)
        with torch.no_grad():
            out_par = model.forward_loop(toks)
            st = model.init_decode_states(2, toks.device, torch.float32)
            dec_logits: list[torch.Tensor] = []
            dec_glia: list[torch.Tensor] = []
            for t_i in range(17):
                l_i, _, tg_i, st = model.step_decode(toks[:, t_i], st)
                dec_logits.append(l_i)
                dec_glia.append(tg_i)
            logits_seq = torch.stack(dec_logits, dim=1)
            glia_seq = torch.stack(dec_glia, dim=1)
            assert float((out_par.logits - logits_seq).abs().max().item()) < 1e-4
            assert float((out_par.tau_glia - glia_seq).abs().max().item()) < 1e-5


def test_measure_w8a8_preserves_tied_emb_identity() -> None:
    """`quantize_weights=True, quantize_head=True` ne mute jamais `emb.weight` sous `tie_weights=True`."""
    torch.manual_seed(5)
    cfg = SpinorWYConfig(
        vocab_size=64,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=0,
        tie_weights=True,
        use_triton=False,
    )
    model = SpinorWYLM(cfg).eval()
    emb_param_orig = model.emb.weight
    emb_snapshot = model.emb.weight.detach().clone()
    toks = torch.randint(0, 64, (1, 12), dtype=torch.long)

    rep_fast = measure_w8a8_layer_diagnostics(
        model,
        toks,
        quantize_weights=True,
        quantize_activations=True,
        quantize_head=True,
        record_stats=False,
    )
    assert model.emb.weight is emb_param_orig
    assert model.head.weight is model.emb.weight
    assert torch.equal(model.emb.weight, emb_snapshot)
    assert isinstance(rep_fast["per_layer"], dict) and len(rep_fast["per_layer"]) == 0


def test_ttt_fk_strict_causality_in_needle_template() -> None:
    """Perturber les cibles après `eval_start` ne change ni `m`, `sigma`, `pi` ni les probas avant `eval_start`."""
    from oracle.o1_memory_runtime import TttFkAdapter

    torch.manual_seed(13)
    vocab, dim = 64, 16
    eval_start = 10
    z_slow = torch.randn((20, vocab), dtype=torch.float32) * 0.5
    phi = F.normalize(torch.randn((20, dim), dtype=torch.float32), p=2.0, dim=-1)
    y_a = torch.randint(0, vocab, (20,), dtype=torch.long)
    y_b = y_a.clone()
    y_b[eval_start:] = (y_b[eval_start:] + 7) % vocab

    ttt_a = TttFkAdapter(vocab_size=vocab, d_model=dim, alpha=0.20, gamma_n=0.02, gamma_fs=0.005)
    p_a_pre, _ = ttt_a.predict_and_update_chunk(
        z_slow[:eval_start], phi[:eval_start], y_a[:eval_start]
    )
    m_a, sig_a, pi_a = ttt_a.m.clone(), ttt_a.sigma.clone(), float(ttt_a.pi)
    # Continuation avec cibles y_a[eval_start:]
    _ = ttt_a.predict_and_update_chunk(z_slow[eval_start:], phi[eval_start:], y_a[eval_start:])

    ttt_b = TttFkAdapter(vocab_size=vocab, d_model=dim, alpha=0.20, gamma_n=0.02, gamma_fs=0.005)
    p_b_pre, _ = ttt_b.predict_and_update_chunk(
        z_slow[:eval_start], phi[:eval_start], y_b[:eval_start]
    )
    m_b, sig_b, pi_b = ttt_b.m.clone(), ttt_b.sigma.clone(), float(ttt_b.pi)
    _ = ttt_b.predict_and_update_chunk(z_slow[eval_start:], phi[eval_start:], y_b[eval_start:])

    assert float((p_a_pre - p_b_pre).abs().max().item()) == 0.0
    assert float((m_a - m_b).abs().max().item()) == 0.0
    assert float((sig_a - sig_b).abs().max().item()) == 0.0
    assert pi_a == pi_b

    # Vérifie aussi la causalité d'un seul chunk complet couvrant [0:20]
    ttt_fa = TttFkAdapter(vocab_size=vocab, d_model=dim, alpha=0.20, gamma_n=0.02, gamma_fs=0.005)
    p_fa, _ = ttt_fa.predict_and_update_chunk(z_slow, phi, y_a)
    ttt_fb = TttFkAdapter(vocab_size=vocab, d_model=dim, alpha=0.20, gamma_n=0.02, gamma_fs=0.005)
    p_fb, _ = ttt_fb.predict_and_update_chunk(z_slow, phi, y_b)
    assert float((p_fa[: eval_start + 1] - p_fb[: eval_start + 1]).abs().max().item()) == 0.0
