"""Tests invariants `N3` (`bench_n3_scaling_v4_gpu.py`) : parité `S1–S3`, `RHO-1`, `R`, `A–H, K`."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from oracle.bench_n3_scaling_v4_gpu import (
    ROADMAP_SCENARIOS,
    SCALES,
    _adapted_mbs,
    compute_decoupled_rho1_loss,
    compute_reducible_surprise_mask,
    fit_and_score_reference,
    get_scale_spec,
    split_train_disjoint,
    verify_scale_param_parity,
)
from oracle.exact_copy_sam import exact_sam_batch_q
from oracle.meta_klein_v4 import MetaKleinV4Config, MetaKleinV4LM


def test_n3_iso_params_parity_all_gpu_scales() -> None:
    """Vérifie la parité `n_params` (`< 1 %`) sur les 3 vraies configs GPU `S1_18M`, `S2_35M`, `S3_72M`."""
    with torch.device("meta"):
        for scale in SCALES:
            info = verify_scale_param_parity(
                scale,
                vocab_size=8192,
                smoke=False,
                chunk_size=64,
                use_triton=False,
                seq_len=4096,
            )
            rel_diff = info["rel_diff"]
            m4_p = info["m4_params"]
            gpt_p = info["gpt_params"]
            assert isinstance(rel_diff, float) and isinstance(m4_p, int) and isinstance(gpt_p, int)
            assert rel_diff < 0.01, f"{scale} : écart {rel_diff:.4%} >= 1 %"
            assert m4_p > 15_000_000 and gpt_p > 15_000_000

    # Sécurité VRAM L4 (22.5 GB < 28 GB) : grad_checkpoint actif sur S2_35M et S3_72M
    assert get_scale_spec("S2_35M", smoke=False, chunk_size=64, vram_gb=22.5).grad_checkpoint
    assert get_scale_spec("S3_72M", smoke=False, chunk_size=64, vram_gb=22.5).grad_checkpoint
    assert not get_scale_spec("S2_35M", smoke=False, chunk_size=64, vram_gb=80.0).grad_checkpoint
    assert _adapted_mbs("S1_18M", 8, 4096, True, 22.5, False) <= 4
    assert _adapted_mbs("S2_35M", 8, 4096, True, 22.5, False) <= 4
    assert _adapted_mbs("S3_72M", 8, 4096, True, 22.5, False) <= 2


def test_rho1_reducible_surprise_selection_and_disjoint_split() -> None:
    """Vérifie que `RHO-1` garde ~50 % des tokens, ne fuit jamais sur `val` et rétropropage des gradients finis."""
    torch.manual_seed(17)
    train_ids = torch.randint(0, 64, (2000,), dtype=torch.int32)
    ref_tr, main_tr = split_train_disjoint(train_ids, seq_len=64)
    assert int(ref_tr.numel()) + int(main_tr.numel()) == int(train_ids.numel())
    assert torch.equal(torch.cat((ref_tr, main_tr), dim=0), train_ids)

    cfg = MetaKleinV4Config(
        vocab_size=64,
        d_model=64,
        n_heads=2,
        l_enc=1,
        l_macro=2,
        l_dec=1,
        d_ff=64,
        chunk_size=16,
        n_slots=16,
        use_triton=False,
    )
    model = MetaKleinV4LM(cfg)
    model.train()

    x = torch.randint(0, 64, (2, 32), dtype=torch.long)
    y = torch.randint(0, 64, (2, 32), dtype=torch.long)
    ref_nll = torch.randn((2, 32), dtype=torch.float32) * 0.5 + 3.0

    out = model.forward_with_aux(x, r_steps=1)
    log_probs = F.log_softmax(out.logits.float(), dim=-1)
    ell_model = -log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1)

    mask, stats = compute_reducible_surprise_mask(ell_model, ref_nll)
    kept_frac = float(stats["kept_frac"])
    assert 0.45 <= kept_frac <= 0.55, f"Fraction conservée inattendue : {kept_frac:.4f}"

    q_tgt = exact_sam_batch_q(x, y, cfg.vocab_size, use_cpp=True)
    log_q = torch.log(q_tgt.clamp_min(1e-30))
    loss_unif, aux_unif = compute_decoupled_rho1_loss(
        ell_model,
        log_q,
        mask_sel=None,
        omega=0.5,
        use_triton=False,
    )
    loss_om, aux_rho = compute_decoupled_rho1_loss(
        ell_model,
        log_q,
        mask_sel=mask,
        omega=0.5,
        use_triton=False,
    )
    # [H1] Fixed-Share doit voir 100 % du flux : alpha_q et gamma_neural strictement identiques
    assert torch.equal(aux_rho["alpha_q"], aux_unif["alpha_q"])
    assert float(aux_rho["alpha_q"].mean().item()) == float(aux_unif["alpha_q"].mean().item())
    assert torch.equal(aux_rho["gamma_neural"], aux_unif["gamma_neural"])
    m_f = mask.float()
    expected_rho_loss = (aux_unif["ell_omega"] * m_f).sum() / m_f.sum().clamp_min(1.0)
    assert torch.allclose(loss_om, expected_rho_loss, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(loss_om, loss_unif, atol=1e-6, rtol=1e-6)

    total_loss = (
        loss_om
        + float(cfg.lambda_jepa) * out.l_jepa.float()
        + float(cfg.lambda_bal) * out.l_bal.float()
    )
    torch.autograd.backward(total_loss)

    has_grad = False
    for name, p in model.named_parameters():
        if p.grad is not None:
            has_grad = True
            assert bool(torch.isfinite(p.grad).all().item()), f"Gradient non fini : {name}"
    assert has_grad


def test_fit_and_score_reference_steps_and_full_coverage() -> None:
    """Vérifie `[B2]` : `ref_steps >= 1`, warmup séparé et couverture 100 % de `ref_nll_flat[1:]`."""
    torch.manual_seed(23)
    seq_len = 32
    # Longueur volontairement non multiple de seq_len pour tester la fenêtre finale de queue
    train_ids = torch.randint(0, 64, (503,), dtype=torch.int32)
    ref_tr, main_tr = split_train_disjoint(train_ids, seq_len=seq_len)

    ref_nll_flat, meta = fit_and_score_reference(
        ref_tr,
        main_tr,
        vocab_size=64,
        seq_len=seq_len,
        mbs=2,
        eff_tokens_per_step=64,
        ref_wall_s=1e-6,
        chunk_size=16,
        dev=torch.device("cpu"),
        seed=7,
        smoke=False,
    )
    ref_steps = meta["ref_steps"]
    ref_compile_s = meta["ref_compile_s"]
    ref_train_s = meta["ref_train_s"]
    ref_score_s = meta["ref_score_s"]
    ref_overhead_s = meta["ref_overhead_s"]
    assert isinstance(ref_steps, int) and ref_steps >= 1
    assert isinstance(ref_compile_s, float) and ref_compile_s >= 0.0
    assert isinstance(ref_train_s, float) and ref_train_s >= 0.0
    assert isinstance(ref_score_s, float) and ref_score_s >= 0.0
    assert isinstance(ref_overhead_s, float)
    assert abs(ref_overhead_s - (ref_compile_s + ref_train_s + ref_score_s)) < 0.01

    assert ref_nll_flat.shape == (int(main_tr.numel()),)
    assert bool(torch.isfinite(ref_nll_flat[1:]).all().item())
    assert bool((ref_nll_flat[1:] > 0.0).all().item()), (
        "Positions non couvertes dans ref_nll_flat[1:]"
    )


def test_smoke_cpu_mode_all_end_to_end(tmp_path: Path) -> None:
    """Exécute `--mode all --smoke-cpu` de bout en bout (< 60 s) et vérifie le schéma JSON complet."""
    out_json = tmp_path / "n3_smoke.json"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            "-u",
            "oracle/bench_n3_scaling_v4_gpu.py",
            "--mode",
            "all",
            "--smoke-cpu",
            "--out",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, (
        f"Échec smoke-cpu ({proc.returncode}) :\n{proc.stderr}\n{proc.stdout}"
    )
    assert elapsed < 60.0, f"Smoke CPU trop lent : {elapsed:.2f}s >= 60s"
    assert out_json.exists()

    payload = json.loads(out_json.read_text("utf-8"))
    for key in (
        "s_curve",
        "n_r_curation",
        "r_axis",
        "scenarios_ahk",
        "example_good",
        "example_bad",
    ):
        assert key in payload and payload[key] is not None, f"Clé manquante ou nulle : {key}"

    # Vérification Axe S
    s_curve = payload["s_curve"]
    for scale in SCALES:
        assert scale in s_curve
        arms_s = s_curve[scale]["arms"]
        assert "M4_v4" in arms_s and "A0_gpt" in arms_s
        for arm_rec in arms_s.values():
            assert arm_rec["fineweb_4k"]["example_good"] is not None
            assert arm_rec["fineweb_4k"]["example_bad"] is not None
            assert arm_rec["needle_4k"]["example_good"] is not None
            assert arm_rec["needle_4k"]["example_bad"] is not None
            assert arm_rec["diabla_p2"]["example_good"] is not None
            assert arm_rec["diabla_p2"]["example_bad"] is not None

    # Vérification Axe N + RHO-1 + coût D2
    n_cur = payload["n_r_curation"]
    assert n_cur["target_tokens"] > 0
    assert "train_data_frac" in n_cur
    assert (
        n_cur["train_data_frac"]["M4_reducible_surprise"] > n_cur["train_data_frac"]["M4_uniform"]
    )
    assert n_cur["ref_overhead"]["ref_steps"] >= 1
    assert n_cur["ref_overhead"]["ref_compile_s"] >= 0.0
    assert n_cur["ref_overhead"]["ref_train_s"] >= 0.0
    assert n_cur["ref_overhead"]["ref_overhead_s"] >= 0.0
    assert set(n_cur["arms"].keys()) == {"M4_uniform", "M4_reducible_surprise", "A0_gpt"}
    assert n_cur["arms"]["M4_reducible_surprise"]["ref_overhead_s"] > 0.0
    assert n_cur["example_good"] is not None and n_cur["example_bad"] is not None

    # Vérification Axe R (r1 vs r2)
    r_ax = payload["r_axis"]
    assert "r1" in r_ax and "r2" in r_ax and "delta_r2_minus_r1" in r_ax
    assert r_ax["example_good"] is not None and r_ax["example_bad"] is not None

    # Vérification Scénarios A-H, K
    sc_ahk = payload["scenarios_ahk"]
    assert sc_ahk["example_good"] is not None and sc_ahk["example_bad"] is not None
    assert len(sc_ahk["arms"]) >= 1
    expected_keys = {s.key for s in ROADMAP_SCENARIOS}
    for arm_name_sc, arm_sc in sc_ahk["arms"].items():
        assert set(arm_sc["scenarios"].keys()) == expected_keys
        assert "p6_calibration" in arm_sc and "p2_noise_invariance" in arm_sc
        assert "uncertainty_ratio_f_over_a" in arm_sc["p6_calibration"]
        if arm_name_sc != "A0_gpt":
            assert "M4_trunk" in arm_sc["p6_calibration"]
            assert "uncertainty_ratio_f_over_a" in arm_sc["p6_calibration"]["M4_trunk"]
        assert "cosine_last_token" in arm_sc["p2_noise_invariance"]
