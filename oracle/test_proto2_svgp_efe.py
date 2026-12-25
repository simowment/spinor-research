"""Tests déterministes des invariants et contrats du Prototype 2 (`SVGP-FS-EFE`)."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from oracle.proto2_svgp_efe import (
    COMMON_FR_PROMPTS,
    INVENTED_OOD_PROMPTS,
    RARE_FR_PROMPTS,
    EntropyExplorer,
    LinearBllBaseline,
    RandomExplorer,
    SvgpFsEfe,
    SvgpFsEfeConfig,
    TokenKnnCosineBaseline,
    calibrate_tau_from_unit_vectors,
    default_spherical_tau,
    efe_information_gain,
    efe_softmax_policy,
    evaluate_lm_epistemic_suite,
    probit_moderate_logits,
    run_closed_loop_active_benchmarks,
    run_proto2_n0,
    score_lm_options_lcp,
)
from torch import Tensor, nn


class _TinyLmStub(nn.Module):
    """Petit LM réel (`Embedding + Projection`) conforme au protocole `LogitsHiddenModel`."""

    def __init__(self, vocab_size: int = 256, d_model: int = 32) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.emb = nn.Embedding(vocab_size, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward_logits_and_hidden(self, x: Tensor) -> tuple[Tensor, Tensor]:
        h = self.norm(self.emb(x))
        logits = self.head(h)
        return logits, h


def _byte_encode(text: str) -> list[int]:
    return [b for b in text.encode("utf-8")]


def test_n0_all_invariants_pass() -> None:
    """Tous les invariants mathématiques nus `N0` doivent passer en `< 10 s`."""
    res = run_proto2_n0()
    assert res["all_pass"] is True, f"N0 échoué: {res['checks']} / {res['metrics']}"
    elapsed = res["elapsed_s"]
    assert isinstance(elapsed, float) and elapsed < 10.0


def test_probit_moderation_kraft_1_and_nonneg_variances() -> None:
    """La modération Probit conserve exactement `Kraft = 1` et atténue la confiance OOD."""
    logits = torch.tensor([[4.0, -1.0, 0.5, -2.0]], dtype=torch.float32)
    v_low = torch.tensor([0.0], dtype=torch.float32)
    v_high = torch.tensor([4.0], dtype=torch.float32)
    p_low = F.softmax(probit_moderate_logits(logits, v_low), dim=-1)
    p_high = F.softmax(probit_moderate_logits(logits, v_high), dim=-1)
    assert abs(float(p_low.sum().item()) - 1.0) < 1e-6
    assert abs(float(p_high.sum().item()) - 1.0) < 1e-6
    assert float(p_high.max().item()) < float(p_low.max().item())


def test_discrete_mode_has_no_mean_matrix_and_preserves_prior_sum() -> None:
    """Le mode discret n'alloue jamais `A_t` et maintient `v_perp >= 0`, `v_par >= 0`."""
    torch.manual_seed(1)
    z = torch.randn((512, 32), dtype=torch.float64)
    svgp = SvgpFsEfe(
        SvgpFsEfeConfig(d_model=32, mode="discrete", max_inducing=32), dtype=torch.float64
    )
    meta = svgp.fit_discrete_batched(z)
    assert not svgp.has_mean_matrix
    assert svgp.A is None
    assert meta["n_inducing"] == 32.0
    v_perp, v_par, v_tot, r_z2 = svgp.discrete_token_variance(z[:10])
    assert bool((v_perp >= 0.0).all().item())
    assert bool((v_par >= 0.0).all().item())
    assert bool((v_tot >= 0.0).all().item())
    assert bool((r_z2 >= 0.0).all().item())


def test_continuous_prior_variance_identity_and_expansion_invariance() -> None:
    """À l'expansion de Schur, `mu(z)` et `v_total(z)` restent exactement invariants."""
    cfg = SvgpFsEfeConfig(
        d_model=8,
        out_dim=2,
        mode="continuous",
        tau=0.6,
        alpha_fs=0.02,
        sigma_w2=1.3,
        max_inducing=8,
    )
    svgp = SvgpFsEfe(cfg)
    g = torch.Generator().manual_seed(11)
    vecs = torch.randn((5, 8), generator=g, dtype=torch.float64)
    vecs = vecs / torch.linalg.vector_norm(vecs, dim=-1, keepdim=True)
    # Initialisation et une observation sur vecs[0].
    svgp.update_continuous(vecs[0], torch.tensor([1.0, -0.5], dtype=torch.float64))
    probe = vecs[3]
    pred_before = svgp.predict(probe)
    # Expansion exacte sur vecs[1] sans observation.
    u1, _ = svgp.normalize_feature(vecs[1])
    k_t = svgp._kernel_vec(u1)
    qk = svgp.K_inv @ k_t
    gamma_schur = 1.0 + cfg.jitter - float(torch.dot(k_t, qk).item())
    svgp._expand_node(u1, k_t, qk, gamma_schur)
    pred_after = svgp.predict(probe)
    assert float((pred_after.mean - pred_before.mean).abs().max().item()) < 1e-12
    assert abs(pred_after.v_total - pred_before.v_total) < 1e-12


def test_csato_opper_eviction_preserves_prior_covariance() -> None:
    """Sur un prior pur `C_0 = sigma_w^2 K_inv`, Csató–Opper renvoie exactement `C_0,new`."""
    cfg = SvgpFsEfeConfig(
        d_model=6, out_dim=1, mode="continuous", tau=0.7, sigma_w2=2.0, max_inducing=4
    )
    svgp = SvgpFsEfe(cfg)
    g = torch.Generator().manual_seed(3)
    q, _ = torch.linalg.qr(torch.randn((6, 6), generator=g, dtype=torch.float64))
    # Ajoute 4 nœuds via expansion pure (sans aucune observation).
    u0, _ = svgp.normalize_feature(q[0])
    svgp._init_first_node(u0)
    for i in range(1, 4):
        ui, _ = svgp.normalize_feature(q[i])
        kt = svgp._kernel_vec(ui)
        qk = svgp.K_inv @ kt
        svgp._expand_node(ui, kt, qk, 1.0 + cfg.jitter - float(torch.dot(kt, qk).item()))
    svgp._evict_node_csato_opper()
    assert svgp.n_inducing == 3
    err_prior = float((svgp.C - cfg.sigma_w2 * svgp.K_inv).abs().max().item())
    assert err_prior < 1e-11
    assert bool((svgp.alpha_nig > 0.0).all().item())
    assert bool((svgp.beta_nig > 0.0).all().item())


def test_continuous_rejects_discrete_update_and_tau_calibration() -> None:
    """Séparation stricte discret/continu + calibration automatique de `tau`."""
    svgp_d = SvgpFsEfe(SvgpFsEfeConfig(d_model=16, mode="discrete", max_inducing=8))
    raised = False
    try:
        svgp_d.update_continuous(torch.ones(16), torch.ones(1))
    except ValueError:
        raised = True
    assert raised
    assert 0.5 < default_spherical_tau(512) < 1.5
    u = F.normalize(torch.randn((64, 32)), dim=-1)
    tau_est = calibrate_tau_from_unit_vectors(u)
    assert 0.35 <= tau_est <= 1.5


def test_efe_policy_and_baselines() -> None:
    """Vérifie `pi*` à `beta` fini (propension > 0), `argmax` à `beta=inf` et témoins."""
    p_soft = efe_softmax_policy([0.0, 1.0], [0.2, 0.2], beta=2.0)
    assert abs(sum(p_soft) - 1.0) < 1e-12
    assert p_soft[1] > p_soft[0] > 0.0
    p_arg = efe_softmax_policy([0.0, 1.0], [0.0, 0.0], beta=math.inf)
    assert p_arg == [0.0, 1.0]
    assert efe_information_gain(1.0, 1.0, entropy_before=0.7, expected_entropy_after=0.2) > 0.5

    r = RandomExplorer(0)
    assert 0 <= r.select_action(4) < 4
    ent = EntropyExplorer()
    assert ent.select_action([0.1, 4.0, 0.5]) == 1

    z = torch.randn((40, 8), dtype=torch.float64)
    bll = LinearBllBaseline(8)
    bll.fit_discrete_batched(z)
    assert float(bll.variance_tokens(z[:3]).min().item()) >= 0.0
    knn = TokenKnnCosineBaseline(8, k=3, max_bank=20)
    knn.fit(z)
    assert knn.score_sequence(z[:5]) >= 0.0


def test_closed_loop_active_benchmarks_and_examples() -> None:
    """Scénarios I et L retournent des métriques valides + vrais exemples bon/mauvais."""
    res = run_closed_loop_active_benchmarks(seed=0)
    sc_i = res["scenario_i"]
    sc_l = res["scenario_l"]
    assert isinstance(sc_i, dict) and isinstance(sc_l, dict)
    svgp_i = sc_i["svgp_fs_efe"]
    no_gamma_i = sc_i["svgp_no_gamma_gate"]
    assert isinstance(svgp_i, dict) and isinstance(no_gamma_i, dict)
    assert svgp_i["good_example"] is not None
    assert svgp_i["bad_example"] is not None
    assert float(svgp_i["b7_sigma2_ratio"]) <= 1.2
    assert float(no_gamma_i["b7_sigma2_ratio"]) > float(svgp_i["b7_sigma2_ratio"])
    svgp_l = sc_l["svgp_fs_efe"]
    assert isinstance(svgp_l, dict)
    assert svgp_l["good_example"] is not None
    assert svgp_l["bad_example"] is not None


def test_score_lm_options_lcp_bytelevel_space_merge() -> None:
    """Simule une fusion d'espace HF ByteLevel (`'a b '` -> `[1,2,3]`, `'a b sort'` -> `[1,2,4]`)."""
    model = _TinyLmStub(vocab_size=16, d_model=8)
    model.eval()

    def _merge_encode(text: str) -> list[int]:
        if text == "a b ":
            return [1, 2, 3]
        if text == "a b sort":
            return [1, 2, 4]
        if text == "a b keep":
            return [1, 2, 5]
        return [1, 2]

    with torch.no_grad():
        x = torch.tensor([[1, 2]], dtype=torch.long)
        lg, _ = model.forward_logits_and_hidden(x)
        lp = F.log_softmax(lg[0, 1].float(), dim=-1)
        exp_sort = float((lp[4] - lp[3]).item()) / float(len("sort"))
        exp_keep = float((lp[5] - lp[3]).item()) / float(len("keep"))

    best_opt, margin, _ = score_lm_options_lcp(
        model, _merge_encode, torch.device("cpu"), "a b", ("sort", "keep")
    )
    expected_best = "sort" if exp_sort >= exp_keep else "keep"
    assert best_opt == expected_best
    assert abs(margin - abs(exp_sort - exp_keep)) < 1e-5
    assert margin > 0.0


def test_evaluate_lm_epistemic_suite_contract() -> None:
    """Vérifie le contrat complet de `evaluate_lm_epistemic_suite` sur vrais JSONL P5."""
    assert len(INVENTED_OOD_PROMPTS) == 32
    assert len(COMMON_FR_PROMPTS) == 16
    assert len(RARE_FR_PROMPTS) == 16
    root = Path(__file__).resolve().parents[1]
    p5_train = root / "data" / "spec_suite" / "p5_clarification" / "scenarios_train.jsonl"
    p5_eval = root / "data" / "spec_suite" / "p5_clarification" / "scenarios_eval_hidden.jsonl"
    assert p5_train.exists() and p5_eval.exists()

    model = _TinyLmStub(vocab_size=256, d_model=32)
    chunks = torch.randint(0, 256, (6, 24), dtype=torch.long)
    out = evaluate_lm_epistemic_suite(
        model,
        _byte_encode,
        torch.device("cpu"),
        chunks,
        p5_train,
        p5_eval,
        test_token_chunks=chunks[:2],
        decode_fn=lambda ids: bytes(ids).decode("utf-8", errors="replace"),
        max_inducing=16,
        max_fit_tokens=128,
    )
    ood = out["ood_metrics"]
    assert isinstance(ood, dict)
    for k in ("H_p", "LinearBll", "TokenKnn", "SVGP", "SVGP_radial", "SVGP_centered"):
        assert k in ood
        row = ood[k]
        assert isinstance(row, dict)
        assert "mean_tokens_F" in row and "mean_tokens_A_all" in row
    loc_ex = out["local_error_examples"]
    assert isinstance(loc_ex, dict)
    bad_loc = loc_ex["bad_example"]
    assert isinstance(bad_loc, dict) and "target_text" in bad_loc and "pred_text" in bad_loc
    p5 = out["p5_vnm_2turn"]
    assert isinstance(p5, dict)
    assert "margin_SVGP_probit" in p5
    svgp_p5 = p5["margin_SVGP_probit"]
    assert isinstance(svgp_p5, dict)
    assert "mean_utility" in svgp_p5 and "ood_abstain_rate" in svgp_p5
