"""Tests invariants `N0` complets pour les Jalons 2.1, 2.2 et 2.3 du Chantier #2 v4.

Couvre strictement les 5 gates :
  1. `test_cayley_rank2_so_isometry_bf16_and_anti_saddle`
  2. `test_macro_contractive_banach_and_o1_cache_parity_r3`
  3. `test_epistemic_kraft_and_blackwell_evoi_5000_trials`
  4. `test_selective_s2_cached_grad_exact_parity_and_bwt`
  5. `test_pysynth_v4_cpu_smoke`
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from oracle.bench_pysynth_v4_gpu import (
    AtomicProgramCase,
    _collate_encoded_samples,
    _generate_top_k_edits_agent,
    _generate_top_k_edits_gpt,
    _iter_length_bucketed_chunks,
    apply_line_edit,
    encode_atomic_prompt,
    evaluate_residual_program,
    generate_family_cases,
    get_scale_config_v4,
    reconstruct_code,
    run_non_monotone_beam_episodes,
)
from oracle.macro_so_slots_v4 import (
    AgentV4DecodeState,
    CayleyRank2SOSlots,
    EpistemicRepulsiveEVOI,
    MetaKleinV4AgentConfig,
    MetaKleinV4AgentLM,
    SelectiveS2FisherConsolidator,
    _prefill_monoid_block,
    clone_agent_decode_state_gather,
)
from oracle.meta_klein_v4 import MetaKleinV4Config, normalize_spheres
from oracle.pysynth_env import ASTByteTokenizer, ProgramSpec, SafeASTExecutor
from oracle.unified_od_lm import ModdedNanoGPTConfig, ModdedNanoGPTCore
from torch import Tensor


def _small_agent_cfg(
    *,
    vocab_size: int = 48,
    d_model: int = 64,
    n_heads: int = 4,
    d_ff: int = 64,
    chunk_size: int = 16,
    n_slots: int = 16,
    r_max: int = 3,
) -> MetaKleinV4AgentConfig:
    base = MetaKleinV4Config(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        l_enc=2,
        l_macro=8,
        l_dec=2,
        d_ff=d_ff,
        chunk_size=chunk_size,
        n_slots=n_slots,
        r_steps=1,
        use_triton=False,
    )
    return MetaKleinV4AgentConfig(base=base, r_max=r_max, stochastic_bptt=False)


# ============================================================================
# Gate 1 : Cayley Rank-2 SO(d_s) Isométrie, BF16 stabilité & Anti-point-selle
# ============================================================================
def test_cayley_rank2_so_isometry_bf16_and_anti_saddle() -> None:
    """`||R(z)|| == ||z|| < 1e-5`, `det=+1`, 0 NaN en BF16 (`u=v` et `u=0`), grads > 0 step 0."""
    torch.manual_seed(11)
    slots = CayleyRank2SOSlots(n_heads=5, d_sphere=64, k_op=4)
    z = torch.randn((3, 12, 5, 64), dtype=torch.float32) * 1.7
    out = slots(z)

    norm_diff = float((out.norm(dim=-1) - z.norm(dim=-1)).abs().max().item())
    assert norm_diff < 1e-5, f"Dérive d'isométrie Cayley >= 1e-5 : {norm_diff:.3e}"

    # Vérification matricielle R^T R == I et det(R) == +1 pour chaque tête
    for h in range(5):
        r_mat = slots.matrix_representation(h, z[0, 0, h])
        orth_err = float((r_mat.T @ r_mat - torch.eye(64)).abs().max().item())
        det_val = float(torch.linalg.det(r_mat).item())
        assert orth_err < 1e-5, f"R^T R != I tête {h} : {orth_err:.3e}"
        assert abs(det_val - 1.0) < 1e-5, f"det(R) != +1 tête {h} : {det_val:.6f}"

    # Autocast BF16 : isométrie conservée (< 1e-5) et 0 NaN
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_ac = slots(z)
    assert float((out_ac.float().norm(dim=-1) - z.norm(dim=-1)).abs().max().item()) < 1e-5
    assert torch.isfinite(out_ac).all()

    # Gradients strictement > 0 sur u_raw, v_raw, k_raw, gamma dès le step 0
    slots.zero_grad(set_to_none=True)
    z_unit = F.normalize(torch.randn((2, 8, 5, 64)), p=2.0, dim=-1)
    target = F.normalize(torch.randn((2, 8, 5, 64)), p=2.0, dim=-1)
    loss_0 = ((slots(z_unit) - target) ** 2).sum()
    torch.autograd.backward(loss_0)
    for pname in ("u_raw", "v_raw", "k_raw", "gamma"):
        p = getattr(slots, pname)
        assert p.grad is not None, f"Gradient manquant sur {pname}"
        gnorm = float(p.grad.norm().item())
        assert math.isfinite(gnorm) and gnorm > 1e-7, (
            f"Point selle sur {pname} au step 0 : ||grad||={gnorm:.3e}"
        )

    # Pure BF16 avec cas dégénérés u_m = v_m et u_m = 0 : 0 NaN/Inf en forward et backward
    for case_name in ("u_eq_v", "u_eq_zero"):
        s_bf16 = CayleyRank2SOSlots(n_heads=4, d_sphere=16, k_op=4).to(torch.bfloat16)
        with torch.no_grad():
            if case_name == "u_eq_v":
                s_bf16.u_raw.copy_(s_bf16.v_raw)
            else:
                s_bf16.u_raw.zero_()
        z_bf = F.normalize(torch.randn((2, 6, 4, 16)), p=2.0, dim=-1).to(torch.bfloat16)
        z_bf.requires_grad_(True)
        r_bf = s_bf16(z_bf)
        assert torch.isfinite(r_bf).all(), f"NaN/Inf forward BF16 ({case_name})"
        # Doit être exactement l'identité quand u=v ou u=0
        id_err = float((r_bf.float() - z_bf.float()).abs().max().item())
        assert id_err < 1e-3, f"Rotation non triviale pour {case_name} : {id_err:.3e}"
        torch.autograd.backward(r_bf.float().sum())
        assert z_bf.grad is not None and torch.isfinite(z_bf.grad).all()
        for pname in ("u_raw", "v_raw", "k_raw", "gamma"):
            g = getattr(s_bf16, pname).grad
            assert g is not None and torch.isfinite(g).all(), (
                f"NaN/Inf backward BF16 ({case_name}) sur {pname}"
            )


# ============================================================================
# Gate 2 : Récurrence contractive A.2 (Banach-hinge) & Parité O(1) à R=3
# ============================================================================
def test_macro_contractive_banach_and_o1_cache_parity_r3() -> None:
    """`prefill == step_decode < 1e-4` à `R=3`, état `O(1)`, Banach-hinge différentiable."""
    torch.manual_seed(22)
    cfg = _small_agent_cfg(chunk_size=16, n_slots=16, r_max=3)
    model = MetaKleinV4AgentLM(cfg)
    model.eval()

    seq_len = 40  # > 2*C = 32 pour exercer MacroSlotCrossRead aussi
    ids = torch.randint(0, cfg.base.vocab_size, (2, seq_len))

    with torch.no_grad():
        out_full = model.forward_with_aux(ids, r_steps=3, adaptive_stop=False)
        state = model.init_decode_states(2, ids.device, torch.float32, r_max=3)
        step_logits: list[Tensor] = []
        step_hidden: list[Tensor] = []
        for t in range(seq_len):
            lg_t, h_t, state = model.step_decode(ids[:, t], state, r_steps=3)
            step_logits.append(lg_t)
            step_hidden.append(h_t)
        nbytes_40 = model.state_nbytes(state)

        for _ in range(40):
            _, _, state = model.step_decode(
                torch.randint(0, cfg.base.vocab_size, (2,)), state, r_steps=3
            )
        nbytes_80 = model.state_nbytes(state)

        # Vérifier aussi prefill_decode_states == forward_with_aux à R=3
        lg_pf, h_pf, st_pf = model.prefill_decode_states(ids, r_steps=3)
        tok_next = torch.randint(0, cfg.base.vocab_size, (2,))
        lg_nxt_pf, _, _ = model.step_decode(tok_next, st_pf, r_steps=3)
        out_plus1 = model.forward_with_aux(
            torch.cat([ids, tok_next.unsqueeze(1)], dim=1), r_steps=3, adaptive_stop=False
        )

        # Vérifier exactitude du préfixe caché S2 à R=3
        x_enc, z_m03, z_1 = model.extract_frozen_prefix(ids)
        out_cached = model.forward_from_cached_prefix(
            x_enc, z_m03, z_1, r_steps=3, adaptive_stop=False
        )

    y_step = torch.stack(step_hidden, dim=1)
    lg_step = torch.stack(step_logits, dim=1)
    max_h_diff = float((out_full.x_dec - y_step).abs().max().item())
    max_l_diff = float((out_full.logits - lg_step).abs().max().item())
    assert max_h_diff < 1e-4, f"Divergence hidden R=3 : {max_h_diff:.3e}"
    assert max_l_diff < 1e-4, f"Divergence logits R=3 : {max_l_diff:.3e}"
    assert nbytes_40 == nbytes_80 and nbytes_40 > 0, (
        f"État non O(1) à R=3 : T=40 -> {nbytes_40}, T=80 -> {nbytes_80}"
    )

    pf_diff = float((out_full.logits[:, -1] - lg_pf).abs().max().item())
    pf_h_diff = float((out_full.x_dec[:, -1] - h_pf).abs().max().item())
    pf_next_diff = float((out_plus1.logits[:, -1] - lg_nxt_pf).abs().max().item())
    assert pf_diff < 1e-5 and pf_h_diff < 1e-5 and pf_next_diff < 1e-4, (
        f"Divergence prefill_decode_states R=3 : {pf_diff:.3e}, {pf_h_diff:.3e}, {pf_next_diff:.3e}"
    )

    cache_diff = float((out_full.logits - out_cached.logits).abs().max().item())
    assert cache_diff < 1e-5, f"Divergence cache S2 R=3 : {cache_diff:.3e}"

    # Perte Banach-hinge différentiable & non dégénérée
    model.train()
    # Utiliser une marge delta_free nulle temporairement pour tester la sensibilité même si d_cur proche
    old_delta = model.agent_cfg
    model.agent_cfg = MetaKleinV4AgentConfig(
        base=old_delta.base,
        k_op=old_delta.k_op,
        beta_inj=old_delta.beta_inj,
        alpha_contr=0.85,
        gamma_banach=0.30,
        delta_free=0.0,
        lambda_fp=0.05,
        r_max=3,
        stochastic_bptt=False,
    )
    tgts = torch.randint(0, cfg.base.vocab_size, (2, seq_len))
    out_tr = model.forward_with_aux(ids, r_steps=3, adaptive_stop=False)
    assert torch.isfinite(out_tr.l_contract)
    assert float(out_tr.l_contract.item()) > 0.0, "Banach-hinge dégénérée à 0 sous gamma=0.3"
    model.zero_grad(set_to_none=True)
    torch.autograd.backward(out_tr.l_contract)
    high_grad = math.sqrt(
        sum(
            float(p.grad.pow(2).sum().item())
            for p in model.base.macro_blocks[4:].parameters()
            if p.grad is not None
        )
    )
    slot_grad = math.sqrt(
        sum(
            float(p.grad.pow(2).sum().item())
            for p in model.so_slots.parameters()
            if p.grad is not None
        )
    )
    low_grad = math.sqrt(
        sum(
            float(p.grad.pow(2).sum().item())
            for p in model.base.macro_blocks[:4].parameters()
            if p.grad is not None
        )
    )
    assert high_grad > 1e-6 and slot_grad > 1e-6, (
        f"Gradient Banach-hinge mort : high={high_grad:.3e}, slot={slot_grad:.3e}"
    )
    assert math.isfinite(low_grad)
    _ = tgts


# ============================================================================
# Gate 3 : Kraft = 1 exact & Blackwell EVOI >= 0 (5000 tirages) & TypeII/TypeI
# ============================================================================
def test_epistemic_kraft_and_blackwell_evoi_5000_trials() -> None:
    """`Kraft == 1.0`, `0` violation `EVOI < 0` sur 5000 tirages, `q_other > 0`, `TypeII/TypeI`."""
    torch.manual_seed(33)
    evoi = EpistemicRepulsiveEVOI(
        k_particles=8,
        h_floor=0.30,
        lambda_div=0.6,
        tau_ece=1.4,
        rho_ok=0.10,
        eps_other=1e-6,
        c_oracle=0.05,
        u_abs=0.0,
    )

    # 1. Kraft == 1.0 exact sur logits token + somme exhaustive d'arbre préfixe V=4, profondeur <= 3
    logits = torch.randn((4, 10, 64))
    for tau in (0.7, 1.0, 1.4, 2.5):
        k_err = evoi.verify_kraft_prefix_distribution(logits, tau)
        assert k_err < 1e-6, f"Violation Kraft prefix tau={tau} : {k_err:.3e}"

    # Arbre complet sur V=4 (0=EOS, 1..3=symboles) jusqu'à profondeur 3 (à profondeur 3 force EOS)
    eos_id = 0
    vocab_sz = 4
    total_tree_mass = 0.0
    rng_t = torch.Generator(device="cpu").manual_seed(99)

    def _dfs_mass(prefix: tuple[int, ...], p_acc: float) -> None:
        nonlocal total_tree_mass
        if len(prefix) == 3:
            total_tree_mass += p_acc
            return
        lg = torch.randn((vocab_sz,), generator=rng_t)
        probs = F.softmax(lg / 1.4, dim=-1).tolist()
        total_tree_mass += p_acc * probs[eos_id]
        for sym in range(1, vocab_sz):
            _dfs_mass((*prefix, sym), p_acc * probs[sym])

    _dfs_mass((), 1.0)
    assert abs(total_tree_mass - 1.0) < 1e-6, f"Kraft arbre != 1 : {total_tree_mass:.9f}"

    # 2. Orthogonalité des K-1 = 7 directions tangentes autour de z_base
    z_base = F.normalize(torch.randn((2, 5, 64)), p=2.0, dim=-1)
    dirs = evoi.sample_orthogonal_tangent_directions(z_base, k_particles=8, generator=rng_t)
    assert dirs.shape == (7, 2, 5, 64)
    tan_err = float((dirs * z_base.unsqueeze(0)).sum(dim=-1).abs().max().item())
    assert tan_err < 1e-5, f"Directions non tangentes : {tan_err:.3e}"
    for i in range(7):
        for j in range(i + 1, 7):
            dot_ij = float((dirs[i] * dirs[j]).sum(dim=-1).abs().max().item())
            assert dot_ij < 1e-5, f"Directions non orthogonales ({i}, {j}) : {dot_ij:.3e}"

    # 3. 5000 tirages aléatoires Blackwell : 0 violation EVOI < 0
    prng = random.Random(4242)
    violations = 0
    for _ in range(5000):
        m_cls = prng.randint(0, 8)
        raw_w = [prng.random() ** 2 + 1e-4 for _ in range(m_cls)]
        w_other = max(1e-6, prng.random() * 0.5)
        z_sum = w_other + sum(raw_w)
        q_cls = [w / z_sum for w in raw_w]
        q_other = w_other / z_sum
        outs = [prng.randint(0, 3) for _ in range(m_cls)]
        u_abs = prng.uniform(0.0, 0.95)
        val = evoi.compute_evoi_from_distribution(q_cls, q_other, outs, u_abs=u_abs)
        if val < 0.0:
            violations += 1
    assert violations == 0, f"{violations} violations Blackwell EVOI < 0 sur 5000 tirages"

    # 4. q_other > 0 même si S_ok est vide (zéro 0/0)
    post_empty = evoi.build_posterior(
        [("bad1", (1, 2), 0.2, False, ("ERR",)), ("bad2", (1, 3), 0.1, False, ("ERR2",))]
    )
    assert len(post_empty.classes) == 0
    assert abs(post_empty.q_other - 1.0) < 1e-12
    dec_empty = evoi.select_oracle_query(post_empty, [(-2, 1)], lambda _c, _x: 0)
    assert dec_empty.abstain is True and dec_empty.best_evoi == 0.0

    # 5. TypeI unique classe -> EVOI == 0.0 ; TypeII (gold vs decoy) -> EVOI > c_oracle
    post_type1 = evoi.build_posterior(
        [
            ("def f(xs): return [x + 4 for x in xs]", (1, 2), 0.90, True, (5, 6)),
            ("def f(xs): return [4 + x for x in xs]", (2, 1), 0.05, True, (5, 6)),
        ]
    )
    assert len(post_type1.classes) == 1
    assert post_type1.q_other > 0.0
    dec_t1 = evoi.select_oracle_query(post_type1, [(-2, 1), (0, 2)], lambda _c, x: sum(x) + 4)
    assert dec_t1.best_evoi == 0.0 and dec_t1.query_oracle is False

    post_type2 = evoi.build_posterior(
        [
            ("decoy", (1, 2), 0.70, True, ("decoy",)),
            ("gold", (2, 3), 0.25, True, ("gold",)),
        ]
    )
    assert len(post_type2.classes) == 2
    assert post_type2.q_other > 0.0
    dec_t2 = evoi.select_oracle_query(
        post_type2,
        [(1, 2), (-2, 1)],
        lambda cls, x: 10 if (cls.rep_text == "gold" and min(x) < 0) else 0,
    )
    assert dec_t2.query_oracle is True and dec_t2.best_input == (-2, 1)
    assert dec_t2.best_evoi > evoi.c_oracle


# ============================================================================
# Gate 4 : Parité gradient S2 caché vs non-caché (< 1e-4) & BWT >= 0
# ============================================================================
def test_selective_s2_cached_grad_exact_parity_and_bwt() -> None:
    """Parité exacte `< 1e-4` gradients `S2` cachés vs non cachés (`seed=0` & `44`), et `BWT >= 0`."""
    for seed_val in (0, 44):
        torch.manual_seed(seed_val)
        cfg = _small_agent_cfg(chunk_size=16, n_slots=16, r_max=3)
        model = MetaKleinV4AgentLM(cfg)
        cons = SelectiveS2FisherConsolidator(model, lr=1e-3, max_backtracks=5)

        # 1. Vérifier que le gel S2 gèle exactement emb, Enc, RG_down, Macro[0..3], Dec, head
        orig_flags, active_named = cons.configure_s2_freeze()
        active_names = {n for n, _ in active_named}
        frozen_names = {n for n, p in model.named_parameters() if not p.requires_grad}

        assert any(n.startswith("base.emb.") for n in frozen_names)
        assert any(n.startswith("base.enc_blocks.") for n in frozen_names)
        assert any(n.startswith("base.rg_down.") for n in frozen_names)
        for i in range(4):
            assert all(not p.requires_grad for p in model.base.macro_blocks[i].parameters()), (
                f"Macro[{i}] non gelé!"
            )
        assert all(not p.requires_grad for p in model.base.dec_blocks.parameters()), "Dec non gelé!"
        assert not model.base.head.weight.requires_grad, "head non gelé!"
        for i in range(4, 8):
            assert all(p.requires_grad for p in model.base.macro_blocks[i].parameters()), (
                f"Macro[{i}] gelé à tort!"
            )
        assert all(p.requires_grad for p in model.so_slots.parameters()), "so_slots gelés à tort!"
        assert all(p.requires_grad for p in model.base.macro_up.parameters()), "macro_up gelé!"
        if model.base.cross_read is not None:
            assert all(p.requires_grad for p in model.base.cross_read.parameters()), (
                "cross_read gelé!"
            )

        # 2. Parité exacte des gradients entre passe complète non-cachée et préfixe S2 caché
        ids = torch.randint(0, cfg.base.vocab_size, (3, 40))
        tgts = torch.full((3, 40), -100, dtype=torch.long)
        tgts[:, 24:] = torch.randint(0, cfg.base.vocab_size, (3, 16))

        model.eval()
        params = [p for _, p in active_named]

        out_uncached = model.forward_with_aux(ids, r_steps=3, return_logits=True)
        loss_uncached = (
            F.cross_entropy(
                out_uncached.logits.float().reshape(-1, cfg.base.vocab_size),
                tgts.reshape(-1),
                ignore_index=-100,
                reduction="mean",
            )
            + float(model.cfg.lambda_jepa) * out_uncached.l_jepa.float()
            + float(model.cfg.lambda_bal) * out_uncached.l_bal.float()
            + out_uncached.l_contract.float()
        )
        grads_uncached = torch.autograd.grad(loss_uncached, params, allow_unused=True)

        cached_batch = cons.cache_prefix_batches([(ids, tgts)])[0]
        loss_cached = cons.compute_cached_loss(cached_batch, r_steps=3)
        grads_cached = torch.autograd.grad(loss_cached, params, allow_unused=True)

        out_c_cmp = model.forward_from_cached_prefix(
            cached_batch.x_enc,
            cached_batch.z_macro_0_3,
            cached_batch.z_1,
            r_steps=3,
            return_logits=True,
        )
        logits_diff = float((out_uncached.logits - out_c_cmp.logits).abs().max().item())
        assert logits_diff < 1e-5, (
            f"seed={seed_val} Divergence logits S2 caché vs non-caché : {logits_diff:.3e}"
        )

        non_zero_grads = 0
        for name, gu, gc in zip(
            [n for n, _ in active_named], grads_uncached, grads_cached, strict=True
        ):
            assert (gu is None) == (gc is None), f"Disponibilité grad incohérente sur {name}"
            if gu is not None and gc is not None:
                d = float((gu - gc).abs().max().item())
                if float(gc.norm().item()) > 1e-8:
                    non_zero_grads += 1
                assert d < 1e-4, f"seed={seed_val} Divergence gradient S2 sur {name} : {d:.3e}"
        assert non_zero_grads > 0
        assert len(active_names) > 0
        cons.restore_freeze(orig_flags)

    # 3. Monotonie backtracking + BWT >= 0 + revert strict
    res_ids = torch.randint(0, cfg.base.vocab_size, (2, 32))
    res_tgts = torch.full((2, 32), -100, dtype=torch.long)
    res_tgts[:, 16:] = torch.randint(0, cfg.base.vocab_size, (2, 16))

    new_ids = torch.randint(0, cfg.base.vocab_size, (2, 32))
    new_tgts = torch.full((2, 32), -100, dtype=torch.long)
    new_tgts[:, 16:] = torch.randint(0, cfg.base.vocab_size, (2, 16))

    cons_res = cons.consolidate([(new_ids, new_tgts)], [(res_ids, res_tgts)], epochs=3, r_steps=2)
    assert cons_res["loss_r_end"] <= cons_res["loss_r_start"] + 1e-7, (
        f"Régression réservoir : start={cons_res['loss_r_start']:.6f}, end={cons_res['loss_r_end']:.6f}"
    )
    assert cons_res["bwt_loss_delta"] >= -1e-7

    # Vérifier le revert strict : après descente vers un minimum local du réservoir,
    # un pas géant conflictuel (lr=100.0, max_backtracks=0) dégrade L_R et doit revert à l'identique.
    cons_revert = SelectiveS2FisherConsolidator(model, lr=100.0, max_backtracks=0)
    orig_f2, active2 = cons_revert.configure_s2_freeze()
    try:
        c_new = cons_revert.cache_prefix_batches([(new_ids, new_tgts)])[0]
        c_res = cons_revert.cache_prefix_batches([(res_ids, res_tgts)])
        opt_min = torch.optim.AdamW([p for _, p in active2], lr=1e-2)
        for _ in range(15):
            opt_min.zero_grad(set_to_none=True)
            l_res_fit = cons_revert.compute_cached_loss(c_res[0], r_steps=2)
            torch.autograd.backward(l_res_fit)
            opt_min.step()
        cons_revert.snapshot_and_compute_fisher(c_res, active2, r_steps=2)
        snap_before = [p.detach().clone() for _, p in active2]
        step_info = cons_revert.step_natural_projected(c_new, c_res, active2, n_new=32, r_steps=2)
        assert step_info["accepted"] == 0.0
        assert step_info["loss_r_after"] == step_info["loss_r_before"]
        for p_0, (_, p_now) in zip(snap_before, active2, strict=True):
            assert float((p_0 - p_now.detach()).abs().max().item()) == 0.0, "Revert non exact!"
    finally:
        cons_revert.restore_freeze(orig_f2)


# ============================================================================
# Gate 5 : Smoke CPU complet `T3_v4` vs `T5_gpt` (JSON strict + P6 + exemples)
# ============================================================================
def test_pysynth_v4_cpu_smoke(tmp_path: Path) -> None:
    """Exécute `bench_pysynth_v4_gpu.py --smoke-cpu` pour `T3_v4` et `T5_gpt`."""
    repo_root = Path(__file__).resolve().parents[1]
    bench_script = repo_root / "oracle" / "bench_pysynth_v4_gpu.py"

    for arm in ("T3_v4", "T5_gpt"):
        out_json = tmp_path / f"smoke_{arm}.json"
        cmd = [
            sys.executable,
            str(bench_script),
            "--smoke-cpu",
            "--arm",
            arm,
            "--seed",
            "0",
            "--out",
            str(out_json),
        ]
        proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
        assert proc.returncode == 0, (
            f"Smoke {arm} échoué (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        raw_text = out_json.read_text(encoding="utf-8")
        assert "NaN" not in raw_text and "Infinity" not in raw_text
        data = json.loads(raw_text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        arm_res = data["arms"][arm]

        # Couverture loyale C0 sur LINE 1..6
        line_dist = arm_res["c0_line_distribution"]
        for k_line in ("1", "2", "3", "4", "5", "6"):
            assert int(line_dist[k_line]) > 0, f"LINE {k_line} absente dans C0 ({arm})"

        fm = arm_res["final_metrics"]
        assert float(fm["p6_cert_type3"]) == 1.0, (
            f"p6_cert_type3 != 1.0 sur {arm} : {fm['p6_cert_type3']}"
        )
        assert float(fm["p6_model_abstain_type3"]) == 1.0, (
            f"p6_model_abstain_type3 != 1.0 sur {arm} : {fm['p6_model_abstain_type3']}"
        )
        assert 0.0 <= float(fm["P6"]) <= 1.0
        assert int(fm["kraft_violations"]) == 0, f"kraft_violations != 0 ({arm})"
        assert int(fm["evoi_violations"]) == 0, f"evoi_violations != 0 ({arm})"
        assert 0.0 <= float(fm["ece"]) <= 1.0
        assert float(fm["mean_q_other"]) > 0.0
        assert "non_monotone_escape_rate" in fm
        assert arm_res["ptq_probe"]["weights_restored_ok"] is True
        if arm == "T3_v4":
            assert float(arm_res["s2_cache_step_speedup"]) > 0.0

        # Vérifier la présence des 7 familles, des champs [M2], et l'absence de <fam_
        examples = arm_res["examples"]
        for fam in ("A", "B", "C", "D", "E", "TypeII", "TypeIII"):
            assert fam in examples, f"Famille {fam} absente des exemples ({arm})"
            assert "good" in examples[fam] and "bad" in examples[fam]
            assert "note" in examples[fam]
            all_ex = examples[fam]["good"] + examples[fam]["bad"]
            assert len(all_ex) >= 1
            for ex in all_ex:
                assert "raw_prompt" in ex and isinstance(ex["raw_prompt"], str)
                assert len(ex["raw_prompt"]) > 0
                assert "<fam_" not in ex["raw_prompt"]
                assert "raw_model_output" in ex and isinstance(ex["raw_model_output"], str)
                for req_k in ("expected_gold", "final_code", "oracle_called", "q_other"):
                    assert req_k in ex


# ============================================================================
# Gate 6 : Parité solo == batched mixtes (B2), Kraft sur particules (B3),
#          Ancre k=0 (B4) et trajectoire edit_hist multi-pas non-monotone (H3)
# ============================================================================
def test_mixed_length_solo_vs_batched_parity_t3_and_t5() -> None:
    """Parité bit-à-bit `solo == batched` sur longueurs mixtes (`10` & `27`) pour T3_v4 et T5_gpt."""
    torch.manual_seed(101)
    tok = ASTByteTokenizer(vocab_size=384)
    dev = torch.device("cpu")

    p_even = [tok.bos_id, *[10 + i for i in range(8)], tok.target_id]
    p_odd = [tok.bos_id, *[40 + i for i in range(25)], tok.target_id]
    assert len(p_even) == 10 and len(p_odd) == 27

    agent = MetaKleinV4AgentLM(_small_agent_cfg(vocab_size=384, chunk_size=16, r_max=3))
    agent.eval()
    solo_e_a = _generate_top_k_edits_agent(
        agent, [p_even], tok, k_cands=3, max_gen_tokens=10, r_steps=2, device=dev, use_bf16=False
    )[0]
    solo_o_a = _generate_top_k_edits_agent(
        agent, [p_odd], tok, k_cands=3, max_gen_tokens=10, r_steps=2, device=dev, use_bf16=False
    )[0]
    batched_a = _generate_top_k_edits_agent(
        agent,
        [p_even, p_odd, p_even],
        tok,
        k_cands=3,
        max_gen_tokens=10,
        r_steps=2,
        device=dev,
        use_bf16=False,
        prompt_chunk_size=16,
    )
    for solo_res, batch_res in ((solo_e_a, batched_a[0]), (solo_o_a, batched_a[1])):
        assert len(solo_res) == len(batch_res)
        for (txt_s, sc_s), (txt_b, sc_b) in zip(solo_res, batch_res, strict=True):
            assert txt_s == txt_b
            assert abs(sc_s - sc_b) < 1e-5

    gpt = ModdedNanoGPTCore(
        ModdedNanoGPTConfig(
            vocab_size=384, d_model=64, n_layers=4, n_heads=4, d_ff=128, max_seq_len=128
        )
    )
    gpt.eval()
    solo_e_g = _generate_top_k_edits_gpt(
        gpt, [p_even], tok, k_cands=3, max_gen_tokens=10, device=dev, use_bf16=False
    )[0]
    solo_o_g = _generate_top_k_edits_gpt(
        gpt, [p_odd], tok, k_cands=3, max_gen_tokens=10, device=dev, use_bf16=False
    )[0]
    batched_g = _generate_top_k_edits_gpt(
        gpt,
        [p_even, p_odd, p_even],
        tok,
        k_cands=3,
        max_gen_tokens=10,
        device=dev,
        use_bf16=False,
        prompt_chunk_size=32,
    )
    for solo_res, batch_res in ((solo_e_g, batched_g[0]), (solo_o_g, batched_g[1])):
        assert len(solo_res) == len(batch_res)
        for (txt_s, sc_s), (txt_b, sc_b) in zip(solo_res, batch_res, strict=True):
            assert txt_s == txt_b
            assert abs(sc_s - sc_b) < 1e-5


def test_particles_kraft_and_anchor_k0_even_prompt_parity() -> None:
    """`sum_{h in S_unique} p_{theta, tau}(h) <= 1.0 + 1e-6` (K=4) & ancre `k=0 == prefill`."""
    torch.manual_seed(202)
    cfg = _small_agent_cfg(vocab_size=24, chunk_size=16, r_max=3)
    model = MetaKleinV4AgentLM(cfg)
    model.eval()
    evoi = EpistemicRepulsiveEVOI(
        k_particles=4, h_floor=1.2, lambda_div=1.2, tau_ece=0.9, rho_ok=0.10
    )

    p_even = torch.randint(1, 24, (1, 12))  # longueur paire = 12
    eos_id = 2
    pad_id = 0
    with torch.no_grad():
        lg_pf, x_pf, st_pf = model.prefill_decode_states(p_even, r_steps=3)

        # Référence gloutonne pure depuis prefill + step_decode
        ref_toks: list[int] = []
        ref_lp = 0.0
        tok_0 = torch.argmax(lg_pf.float(), dim=-1)
        ref_toks.append(int(tok_0.item()))
        ref_lp += float(evoi.tempered_token_logprob(lg_pf, tok_0, evoi.tau_ece).item())
        cur_st = clone_agent_decode_state_gather(st_pf, torch.zeros(1, dtype=torch.long))
        cur_tok = tok_0
        if int(tok_0.item()) != eos_id:
            for _ in range(1, 8):
                lg_t, _, cur_st = model.step_decode(cur_tok, cur_st, r_steps=3)
                tok_t = torch.argmax(lg_t.float(), dim=-1)
                ref_toks.append(int(tok_t.item()))
                ref_lp += float(evoi.tempered_token_logprob(lg_t, tok_t, evoi.tau_ece).item())
                cur_tok = tok_t
                if int(tok_t.item()) == eos_id:
                    break

        def _init_fn_agent(z_pert: Tensor, k_idx: Tensor) -> tuple[AgentV4DecodeState, Tensor]:
            st_k = clone_agent_decode_state_gather(st_pf, torch.zeros(1, dtype=torch.long))
            if int(k_idx.item()) == 0:
                return st_k, lg_pf
            return st_k, model.base.emit_logits(z_pert)

        def _step_fn_agent(tok_t: Tensor, st_obj: object) -> tuple[Tensor, object]:
            assert isinstance(st_obj, AgentV4DecodeState)
            lg_n, _, nst = model.step_decode(tok_t, st_obj, r_steps=3)
            return lg_n, nst

        rng = torch.Generator(device="cpu").manual_seed(77)
        seqs, probs = evoi.generate_particles_stepwise(
            lg_pf,
            x_pf,
            _step_fn_agent,
            _init_fn_agent,
            eos_id=eos_id,
            pad_id=pad_id,
            max_gen_tokens=8,
            generator=rng,
        )

    assert len(seqs[0]) == len(set(seqs[0])) >= 2, "Particules non distinctes ou non dédupliquées"
    assert seqs[0][0] == tuple(ref_toks), (
        f"Ancre k=0 diverge de prefill : {seqs[0][0]} != {ref_toks}"
    )
    assert abs(probs[0][0] - math.exp(max(-80.0, ref_lp))) < 1e-5
    kraft_sum = sum(probs[0])
    assert kraft_sum <= 1.0 + 1e-6, f"Kraft violé sur particules : {kraft_sum:.6f} > 1.0"

    # Vérifier que build_posterior somme les masses des séquences distinctes de même classe
    post = evoi.build_posterior(
        [
            ("def f(xs): return xs", (1, 3), 0.25, True, ("sigA",)),
            ("def f(xs): return xs ", (1, 4), 0.15, True, ("sigA",)),
        ]
    )
    assert abs(post.kraft_sum - 0.40) < 1e-12
    assert post.kraft_violated is False
    assert abs(post.classes[0].weight_p_tau - 0.40) < 1e-12

    # Vérifier également la parité ancre k=0 pour ModdedNanoGPTCore sur longueur paire
    gpt = ModdedNanoGPTCore(
        ModdedNanoGPTConfig(vocab_size=24, d_model=64, n_layers=4, n_heads=4, d_ff=128)
    )
    gpt.eval()
    with torch.no_grad():
        kv0 = gpt.init_decode_states(1, torch.device("cpu"), torch.float32)
        lg_s, h_s, kv_pf = gpt.prefill_kv(p_even, kv0)
        lg_g0, h_g0 = lg_s[:, -1], h_s[:, -1]
        z_g0 = normalize_spheres(h_g0.float(), 4, 16)

        ref_g_toks: list[int] = []
        tok_g = torch.argmax(lg_g0.float(), dim=-1)
        ref_g_toks.append(int(tok_g.item()))
        kv_cur = [(k.clone(), v.clone()) for k, v in kv_pf]
        if int(tok_g.item()) != eos_id:
            for _ in range(1, 8):
                lg_gt, _, kv_cur = gpt.step_decode(tok_g, kv_cur)
                tok_g = torch.argmax(lg_gt.float(), dim=-1)
                ref_g_toks.append(int(tok_g.item()))
                if int(tok_g.item()) == eos_id:
                    break

        def _init_fn_gpt(
            z_pert: Tensor, k_idx: Tensor
        ) -> tuple[list[tuple[Tensor, Tensor]], Tensor]:
            st_k = [(k.clone(), v.clone()) for k, v in kv_pf]
            if int(k_idx.item()) == 0:
                return st_k, lg_g0
            h_p = (z_pert * 4.0).reshape(1, 64)
            return st_k, gpt.apply_softcap(gpt.head(h_p))

        def _step_fn_gpt(tok_t: Tensor, st_obj: object) -> tuple[Tensor, object]:
            assert isinstance(st_obj, list)
            lg_n, _, nkv = gpt.step_decode(tok_t, st_obj)
            return lg_n, nkv

        seqs_g, probs_g = evoi.generate_particles_stepwise(
            lg_g0,
            z_g0,
            _step_fn_gpt,
            _init_fn_gpt,
            eos_id=eos_id,
            pad_id=pad_id,
            max_gen_tokens=8,
            generator=torch.Generator(device="cpu").manual_seed(77),
        )
    assert seqs_g[0][0] == tuple(ref_g_toks)
    assert sum(probs_g[0]) <= 1.0 + 1e-6


def test_beam_edit_hist_non_monotone_multistep_trajectory() -> None:
    """Vérifie `edit_hist` complet et `non_monotone_escape_rate` sur trajectoire 2-pas réelle."""
    torch.manual_seed(303)
    executor = SafeASTExecutor(fuel_limit=256)
    tok = ASTByteTokenizer(vocab_size=384)

    gold_lines = (
        "a = [x + 1 for x in xs]",
        "b = [x * 2 for x in a]",
        "return sum(b) + len(b)",
    )
    buggy_lines = (
        "a = [x + 2 for x in xs]",
        "b = [x * 2 for x in a]",
        "return sum(b) - 2",
    )
    mid_lines = (
        "a = [x + 1 for x in xs]",
        "b = [x * 2 for x in a]",
        "return sum(b) - 2",
    )
    edit_1 = "LINE 1: a = [x + 1 for x in xs]"
    edit_2 = "LINE 3: return sum(b) + len(b)"

    gold_code = reconstruct_code(gold_lines)

    def _run_int(arr: tuple[int, ...]) -> int:
        r = executor.run(gold_code, list(arr))
        assert isinstance(r.value, int)
        return r.value

    inps = [(1, 2), (1, 2, 3), (0, 1, 2, 3)]
    prompt_io = tuple((arr, _run_int(arr)) for arr in inps)
    held_inps = [
        (2, 4),
        (-1, 0, 2),
        (3, 1, 5, 2),
        (0, 0),
        (5, -2, 1),
        (1, 1, 1, 1),
        (-3, 4),
        (2, 2, 2),
        (4, 5, 6),
        (-2, -1, 0),
        (3, 3),
        (1, 4, 2, 0),
        (6, -1),
        (0, 2, 4, 6),
        (-4, 2, 1),
        (7, 0, -2),
    ]
    heldout_io = tuple((arr, _run_int(arr)) for arr in held_inps)

    ev_bug = evaluate_residual_program(buggy_lines, prompt_io, executor)
    ev_mid = evaluate_residual_program(mid_lines, prompt_io, executor)
    alt_lines = apply_line_edit(buggy_lines, edit_2)
    assert alt_lines is not None
    ev_alt = evaluate_residual_program(alt_lines, prompt_io, executor)
    assert ev_mid.score < ev_bug.score and ev_alt.score < ev_bug.score, (
        "Les 2 enfants 1-pas doivent baisser S(P) pour forcer une trajectoire non-monotone"
    )

    spec = ProgramSpec(
        spec_id="nm_test_2step",
        family="C",
        spec_type="TypeI",
        prompt_io=prompt_io,
        heldout_io=heldout_io,
        initial_attempt=reconstruct_code(buggy_lines),
        gold_code=gold_code,
        decoy_code=None,
        distinguishing_input=inps[0],
        unsat_certificate=None,
        n_ast_ops=4,
    )
    case = AtomicProgramCase(
        spec=spec, gold_lines=gold_lines, buggy_lines=buggy_lines, bug_line_indices=(1, 3)
    )

    # Petit modèle réel entraîné sur les 2 transitions exactes (0 mock)
    cfg = MetaKleinV4AgentConfig(
        base=MetaKleinV4Config(
            vocab_size=384,
            d_model=32,
            n_heads=2,
            l_enc=1,
            l_macro=4,
            l_dec=1,
            d_ff=32,
            chunk_size=16,
            n_slots=8,
            r_steps=1,
            use_triton=False,
        ),
        r_max=2,
        stochastic_bptt=False,
    )
    model = MetaKleinV4AgentLM(cfg)
    seq1, pl1 = encode_atomic_prompt(
        tok, spec, buggy_lines, ev_bug.feedback_str, target_edit=edit_1, max_len=256
    )
    seq2, pl2 = encode_atomic_prompt(
        tok, spec, mid_lines, ev_mid.feedback_str, target_edit=edit_2, max_len=256
    )
    inps_t, tgts_t = _collate_encoded_samples([(seq1, pl1), (seq2, pl2)], torch.device("cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    model.train()
    for _ in range(90):
        opt.zero_grad(set_to_none=True)
        loss, _ = model.compute_loss(inps_t, tgts_t, r_steps=2)
        torch.autograd.backward(loss)
        opt.step()

    res = run_non_monotone_beam_episodes(
        model,
        [case],
        tok,
        executor,
        beam_width=3,
        max_turns=4,
        max_gen_tokens=40,
        max_seq_len=256,
        r_eval=2,
        device=torch.device("cpu"),
        use_bf16=False,
    )
    assert res.acc == 1.0
    assert res.non_monotone_escape_rate == 1.0
    assert len(res.solved_trajectories) == 1
    _, traj = res.solved_trajectories[0]
    assert len(traj) == 2
    assert traj[0][0] == buggy_lines
    step1_lines = apply_line_edit(traj[0][0], traj[0][2])
    assert step1_lines is not None
    assert traj[1][0] == step1_lines
    step2_lines = apply_line_edit(traj[1][0], traj[1][2])
    assert step2_lines == gold_lines


def test_fused_prefill_chunk_multiple_and_prompt_quantization_16() -> None:
    """Vérifie `_prefill_monoid_block` (`rem == 0`) & quantification neutre `len % 16 == 0`."""
    torch.manual_seed(404)
    cfg = _small_agent_cfg(chunk_size=16, n_slots=16, r_max=3)
    model = MetaKleinV4AgentLM(cfg)
    model.eval()

    # Parité exacte sur multiple exact de chunk_size (seq_len=32, rem=0) et r_steps=2
    ids_32 = torch.randint(0, cfg.base.vocab_size, (2, 32))
    tok_next = torch.randint(0, cfg.base.vocab_size, (2,))
    with torch.no_grad():
        x0 = normalize_spheres(model.base.emb(ids_32), model.n_heads, model.d_sphere)
        blk0 = model.base.enc_blocks[0]
        from oracle.meta_klein_v4 import SphericalVMFMonoidBlock

        assert isinstance(blk0, SphericalVMFMonoidBlock)
        out_ref, _, _, _ = blk0.forward(x0, x0=x0)
        out_fused, _, _ = _prefill_monoid_block(blk0, x0, x0)
        assert float((out_ref - out_fused).abs().max().item()) < 1e-5

        out_full = model.forward_with_aux(ids_32, r_steps=2, adaptive_stop=False)
        lg_pf, h_pf, st_pf = model.prefill_decode_states(ids_32, r_steps=2)
        lg_nxt, _, _ = model.step_decode(tok_next, st_pf, r_steps=2)
        out_plus1 = model.forward_with_aux(
            torch.cat([ids_32, tok_next.unsqueeze(1)], dim=1), r_steps=2, adaptive_stop=False
        )

    assert float((out_full.logits[:, -1] - lg_pf).abs().max().item()) < 1e-5
    assert float((out_full.x_dec[:, -1] - h_pf).abs().max().item()) < 1e-5
    assert float((out_plus1.logits[:, -1] - lg_nxt).abs().max().item()) < 1e-4

    # Quantification neutre PySynth-v4 : multiple exact de 16, train == eval, <= 6 buckets / 32
    executor = SafeASTExecutor(fuel_limit=256)
    tok = ASTByteTokenizer(vocab_size=384)
    cases = generate_family_cases("C", 32, seed=1234, executor=executor)
    eval_prompts: list[list[int]] = []
    for c in cases:
        ev = evaluate_residual_program(c.buggy_lines, c.spec.prompt_io, executor)
        p_eval, plen_eval = encode_atomic_prompt(
            tok, c.spec, c.buggy_lines, ev.feedback_str, target_edit=None, max_len=256
        )
        edit_tgt = f"LINE {c.bug_line_indices[0]}: {c.gold_lines[c.bug_line_indices[0] - 1]}"
        p_train, plen_train = encode_atomic_prompt(
            tok, c.spec, c.buggy_lines, ev.feedback_str, target_edit=edit_tgt, max_len=256
        )
        assert plen_eval == len(p_eval)
        assert plen_eval % 16 == 0, f"Prompt non aligné sur 16 : len={plen_eval}"
        assert plen_train == plen_eval
        assert p_train[:plen_train] == p_eval
        eval_prompts.append(p_eval)

    chunks = _iter_length_bucketed_chunks(eval_prompts, chunk_size=16)
    distinct_lens = {len(p) for p in eval_prompts}
    assert len(distinct_lens) <= 6, f"Trop de buckets distincts : {sorted(distinct_lens)}"
    assert len(chunks) <= 8, f"Trop de micro-lots pour 32 prompts : {len(chunks)}"

    scale_gpu = get_scale_config_v4("gpu")
    assert scale_gpu.c0_examples == 2400
    assert scale_gpu.c0_epochs == 12
    assert scale_gpu.max_gen_tokens == 36
    assert scale_gpu.r_eval == 2
    assert scale_gpu.s2_epochs == 8
