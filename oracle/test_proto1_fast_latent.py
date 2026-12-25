"""Tests unitaires déterministes pour `oracle/proto1_fast_latent.py` (invariants `N0`)."""

from __future__ import annotations

import math

import pytest
import torch
from oracle.bench_prose_duel_gpu import ModernTransformerLM
from oracle.fast_optim import FastMuonAdamW
from oracle.proto1_fast_latent import (
    Proto1Config,
    Proto1LanguageModel,
    ScCpcHead,
    TangentMuonState,
    cholesky_qr2_batched,
    derive_doc_ids_from_eos,
    gstack_expand_model,
    run_proto1_n0,
    run_tangent_muon_microbench,
    tangent_muon_step_batched,
)


def test_proto1_n0_suite_passes() -> None:
    """La suite `N0` complète doit réussir sans échec ni dépassement de budget."""
    res = run_proto1_n0()
    assert res["all_pass"] is True, f"Échec N0 : {res}"


def test_iso_params_with_b0_opt_bpe() -> None:
    """Sans `Engram`, `SC-CPC` ni `ReLU^2`, le nombre de params égale `ModernTransformerLM`."""
    cfg = Proto1Config(
        vocab_size=256,
        d_model=64,
        n_layers=4,
        n_heads=4,
        d_ff=128,
        max_seq_len=64,
        use_engram=False,
        use_sc_cpc=False,
        use_relu2=False,
    )
    m_proto = Proto1LanguageModel(cfg)
    m_ref = ModernTransformerLM(vocab_size=256, d_model=64, n_layers=4, n_heads=4, d_ff=128)
    n_proto = sum(p.numel() for p in m_proto.parameters())
    n_ref = sum(p.numel() for p in m_ref.parameters())
    assert n_proto == n_ref
    assert m_proto.head.weight is m_proto.emb.weight


def test_engram_routed_to_adamw_not_muon() -> None:
    """Les tables hachées `Engram` (`bi_emb`/`tri_emb`) doivent aller dans AdamW, pas Muon."""
    cfg = Proto1Config(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=32,
        use_engram=True,
        engram_table_size=256,
        engram_dim=32,
    )
    model = Proto1LanguageModel(cfg)
    assert model.engram is not None
    opt = FastMuonAdamW(model)
    muon_ids = {id(p) for p in opt.muon_params}
    assert id(model.engram.bi_emb.weight) not in muon_ids
    assert id(model.engram.tri_emb.weight) not in muon_ids


def test_sc_cpc_excl_window_and_eos_blocking() -> None:
    """Aucun négatif intra-doc dans `|t' - (t+k)| < W_excl` ni paire cross-`<eos>`."""
    torch.manual_seed(0)
    cfg = Proto1Config(
        vocab_size=128,
        d_model=64,
        n_layers=3,
        n_heads=4,
        d_ff=128,
        max_seq_len=64,
        eos_token_id=0,
        use_sc_cpc=True,
        sc_cpc_neg_intra=16,
        sc_cpc_excl_win=8,
        sc_cpc_inv_temp=8.0,
    )
    head = ScCpcHead(cfg)
    x = torch.randint(1, 128, (2, 32), dtype=torch.long)
    x[0, 12] = 0
    x[1, 19] = 0
    doc_ids = derive_doc_ids_from_eos(x, 0)
    z = torch.nn.functional.normalize(torch.randn((2, 32, 64)), dim=-1)
    intra_idx = torch.arange(0, 32, 2, dtype=torch.int64)
    logits, _, valid_q = head.compute_logits_and_mask(
        z, z, doc_ids, horizon_k=3, intra_indices=intra_idx
    )
    sim_intra = logits[:, :, 3:]
    for b in range(2):
        for t in range(32):
            if bool(valid_q[b, t].item()):
                assert int(doc_ids[b, t].item()) == int(doc_ids[b, t + 3].item())
            for j, tp in enumerate(intra_idx.tolist()):
                too_close = abs(tp - (t + 3)) < cfg.sc_cpc_excl_win
                diff_doc = int(doc_ids[b, t].item()) != int(doc_ids[b, tp].item())
                if too_close or diff_doc:
                    assert math.isinf(float(sim_intra[b, t, j].item()))
                    assert float(sim_intra[b, t, j].item()) < 0.0


def test_relu2_and_generate_and_gstack_validation() -> None:
    """Couvre `use_relu2=True`, `generate` (greedy/nucleus/`eos`), et gardes `Gstack`."""
    torch.manual_seed(5)
    cfg = Proto1Config(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=16,
        eos_token_id=0,
        use_engram=True,
        engram_table_size=64,
        engram_dim=8,
        use_sc_cpc=True,
        sc_cpc_neg_intra=8,
        sc_cpc_excl_win=2,
        use_relu2=True,
    )
    model = Proto1LanguageModel(cfg)
    prompt = torch.randint(1, 64, (2, 6), dtype=torch.long)
    out_seq = model.generate(prompt, max_new_tokens=5, temperature=0.0, eos_token_id=0)
    assert out_seq.shape[0] == 2
    assert 6 <= out_seq.shape[1] <= 11

    x = torch.randint(1, 64, (2, 12), dtype=torch.long)
    y = torch.randint(0, 64, (2, 12), dtype=torch.long)
    loss, metrics = model.forward_loss(x, y, cpc_k=2)
    assert torch.isfinite(loss)
    assert "ntp_loss" in metrics and "cpc_loss" in metrics

    cfg_bad = Proto1Config(
        vocab_size=64, d_model=32, n_layers=3, n_heads=4, d_ff=64, max_seq_len=16, use_relu2=True
    )
    with pytest.raises(ValueError):
        gstack_expand_model(model, cfg_bad)


def test_tangent_muon_momentum_and_qr2_fallback() -> None:
    """Vérifie le transport du momentum, `||P_tilde||_2 <= 1`, et le repli QR2 `fp64`."""
    torch.manual_seed(7)
    m, n, r = 64, 32, 8
    u0, _ = torch.linalg.qr(torch.randn((2, m, r)), mode="reduced")
    v0, _ = torch.linalg.qr(torch.randn((2, n, r)), mode="reduced")
    st = TangentMuonState(
        u=u0,
        s=torch.full((2, r), 0.5),
        v=v0,
        m_u=u0.clone(),
        m_c=torch.zeros((2, r, r)),
        m_v=v0.clone(),
    )
    for _ in range(3):
        g = torch.randn((2, m, n))
        kg = torch.bmm(g, st.v)
        lg = torch.bmm(g.mT, st.u)
        st, _, _, p_tilde = tangent_muon_step_batched(st, kg, lg, lr=0.01, momentum=0.95)
        assert float(torch.linalg.svdvals(p_tilde).amax().item()) <= 1.0 + 1e-5
        assert torch.isfinite(st.m_c).all()

    q_bad = torch.randn((1, m, r))
    q_bad[:, :, -1] = q_bad[:, :, 0]  # Rang déficient exact -> repli QR2 sans NaN.
    q_out, _ = cholesky_qr2_batched(q_bad, allow_qr_fallback=True)
    assert torch.isfinite(q_out).all()
    orth_err = float((torch.bmm(q_out.mT, q_out) - torch.eye(r).unsqueeze(0)).abs().max().item())
    assert orth_err < 1e-5


def test_tangent_muon_microbench_smoke() -> None:
    """Smoke CPU du micro-bench `Tangent-Muon` (`run_tangent_muon_microbench`)."""
    res = run_tangent_muon_microbench(
        torch.device("cpu"),
        d=64,
        d_ff=192,
        n_layers=2,
        batch_tokens=256,
        ranks=(8, 16),
        steps=2,
    )
    assert res["algebra_pass"] is True
    assert "dense_ns5_compiled" in res
    assert res["r8_all_finite"] is True
    assert res["r16_all_finite"] is True
    assert res["r8_cholesky_info_failures"] == 0
    assert res["r16_cholesky_info_failures"] == 0
    assert "speedup_ffn_r8" in res
    assert "speedup_ffn_r16" in res
