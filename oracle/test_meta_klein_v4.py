"""Tests invariants `N0-1..N0-5` pour `oracle/meta_klein_v4.py` (`Meta-Klein-GDN v4.1`)."""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F
from oracle.exact_copy_sam import decoupled_omega_loss, fixed_share_switch_2
from oracle.meta_klein_v4 import (
    MetaKleinV4Config,
    MetaKleinV4LM,
    MonoidScanFn,
    SphericalVMFMonoidBlock,
    SphericalVMFMonoidLayer,
    build_etf_prototypes,
    max_sphere_norm_drift,
)
from oracle.unified_od_lm import build_duel_arm
from torch import Tensor


def _small_cfg(
    *,
    vocab_size: int = 64,
    d_model: int = 64,
    n_heads: int = 4,
    l_enc: int = 1,
    l_macro: int = 2,
    l_dec: int = 1,
    d_ff: int = 64,
    chunk_size: int = 32,
    n_slots: int = 16,
    r_steps: int = 1,
    grad_checkpoint: bool = False,
) -> MetaKleinV4Config:
    return MetaKleinV4Config(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        l_enc=l_enc,
        l_macro=l_macro,
        l_dec=l_dec,
        d_ff=d_ff,
        chunk_size=chunk_size,
        n_slots=n_slots,
        r_steps=r_steps,
        use_triton=False,
        grad_checkpoint=grad_checkpoint,
    )


def test_n0_1_bit_exact_causality_even_and_odd_t() -> None:
    """`N0-1` : causalité bit-à-bit exacte pour `t0 in {0,1,2,127,128,129}` sur `T=140, 141`."""
    torch.manual_seed(101)
    for r_steps in (1, 2):
        cfg = _small_cfg(chunk_size=64, n_slots=16, r_steps=r_steps)
        model = MetaKleinV4LM(cfg)
        model.eval()
        for seq_len in (140, 141):
            base_ids = torch.randint(0, cfg.vocab_size, (1, seq_len))
            with torch.no_grad():
                logits_base = model(base_ids)
            for t0 in (0, 1, 2, 127, 128, 129):
                pert_ids = base_ids.clone()
                pert_ids[0, t0] = (int(pert_ids[0, t0].item()) + 1) % cfg.vocab_size
                with torch.no_grad():
                    logits_pert = model(pert_ids)
                if t0 > 0:
                    pre_diff = float((logits_base[:, :t0] - logits_pert[:, :t0]).abs().max().item())
                    assert pre_diff == 0.0, (
                        f"Fuite future à r={r_steps}, T={seq_len}, t0={t0} : {pre_diff:.3e}"
                    )
                post_diff = float((logits_base[:, t0:] - logits_pert[:, t0:]).abs().max().item())
                assert post_diff > 1e-5, (
                    f"Perturbation sans effet à r={r_steps}, T={seq_len}, t0={t0}"
                )


def test_n0_2_chunk_vs_step_exact_parity_and_o1_state() -> None:
    """`N0-2` : parité `chunk == step` (`< 1e-5` FP32) sur `T=257` + `beta->0.9999` + état `O(1)`."""
    torch.manual_seed(202)
    seq_len = 257
    for r_steps in (1, 2):
        cfg = _small_cfg(chunk_size=32, n_slots=16, r_steps=r_steps)
        model = MetaKleinV4LM(cfg)
        model.eval()
        # Force beta extrême (~0.9999) dans toutes les couches
        for blk in (*model.enc_blocks, *model.macro_blocks, *model.dec_blocks):
            assert isinstance(blk, SphericalVMFMonoidBlock)
            assert blk.attn.w_beta.bias is not None
            torch.nn.init.constant_(blk.attn.w_beta.bias, 20.0)

        ids = torch.randint(0, cfg.vocab_size, (2, seq_len))
        with torch.no_grad():
            out_chunk = model.forward_with_aux(ids)
            state = model.init_decode_states(2, ids.device, torch.float32, r_steps=r_steps)
            step_logits: list[Tensor] = []
            step_hidden: list[Tensor] = []
            nbytes_256 = 0
            for t in range(seq_len):
                lg_t, h_t, state = model.step_decode(ids[:, t], state)
                step_logits.append(lg_t)
                step_hidden.append(h_t)
                if t == 255:
                    nbytes_256 = model.state_nbytes(state)

            # Poursuit jusqu'à T=512 pour vérifier la platitude stricte de state_nbytes
            for t in range(seq_len, 512):
                tok = torch.randint(0, cfg.vocab_size, (2,))
                _, _, state = model.step_decode(tok, state)
            nbytes_512 = model.state_nbytes(state)

        y_step = torch.stack(step_hidden, dim=1)
        lg_step = torch.stack(step_logits, dim=1)
        max_h_diff = float((out_chunk.x_dec - y_step).abs().max().item())
        max_l_diff = float((out_chunk.logits - lg_step).abs().max().item())
        assert max_h_diff < 1e-5, f"Divergence hidden r={r_steps} : {max_h_diff:.3e}"
        assert max_l_diff < 1e-5, f"Divergence logits r={r_steps} : {max_l_diff:.3e}"
        assert nbytes_256 == nbytes_512 and nbytes_256 > 0, (
            f"État non O(1) à r={r_steps} : 256={nbytes_256}, 512={nbytes_512}"
        )

    # Longueurs limites T in {1, 2, 2*C, 2*C+1} : parité chunk == step
    c_edge = 16
    cfg_e = _small_cfg(chunk_size=c_edge, n_slots=16, r_steps=2)
    m_e = MetaKleinV4LM(cfg_e)
    m_e.eval()
    for t_edge in (1, 2, 2 * c_edge, 2 * c_edge + 1):
        ids_e = torch.randint(0, cfg_e.vocab_size, (1, t_edge))
        with torch.no_grad():
            out_c = m_e.forward_with_aux(ids_e)
            st_e = m_e.init_decode_states(1, ids_e.device, torch.float32, r_steps=2)
            lgs_e: list[Tensor] = []
            for t_i in range(t_edge):
                lg_i, _, st_e = m_e.step_decode(ids_e[:, t_i], st_e)
                lgs_e.append(lg_i)
            diff_e = float((out_c.logits - torch.stack(lgs_e, dim=1)).abs().max().item())
        assert diff_e < 1e-5, f"Parité bord T={t_edge} rompue : {diff_e:.3e}"


def test_n0_3_associative_capacity_n64_overwrites_o1() -> None:
    """`N0-3` : capacité associative `N=64` non orthogonale + `20` écrasements dans `T=4096`."""
    torch.manual_seed(303)
    h, ds, m, c_sz = 8, 64, 64, 64
    phi = build_etf_prototypes(h, m, ds, seed=42)

    # Vérification stricte de la géométrie ETF centrée
    mean_norm = float(phi.sum(dim=1).norm(dim=-1).max().item())
    unit_err = float((phi.norm(dim=-1) - 1.0).abs().max().item())
    gram = torch.matmul(phi, phi.transpose(-1, -2))
    off_mask = ~torch.eye(m, dtype=torch.bool).unsqueeze(0).expand(h, m, m)
    expected_dot = -1.0 / float(m - 1)
    etf_err = float((gram[off_mask] - expected_dot).abs().max().item())
    assert mean_norm < 1e-5, f"Prototypes ETF non centrés : {mean_norm:.3e}"
    assert unit_err < 1e-5, f"Prototypes ETF non unitaires : {unit_err:.3e}"
    assert etf_err < 1e-5, f"Gram ETF != -1/(M-1) : {etf_err:.3e}"

    layer = SphericalVMFMonoidLayer(
        d_model=h * ds,
        n_heads=h,
        n_slots=m,
        chunk_size=c_sz,
        n_total_layers=12,
        kappa_route_init=32.0,
    )
    with torch.no_grad():
        layer.raw_gamma.fill_(-12.0)  # gamma ~ 6e-6 (mémoire persistante)
        layer.raw_kappa_attn.fill_(16.0)
        layer.raw_kappa_route.fill_(32.0)
        layer.b0.fill_(0.0)

    n_pairs = 64
    n_overwrites = 20
    t_total = 4096

    # Clés non orthogonales (E[<k_i, k_j>] ~ 0.08-0.10) sans recouvrement lexical
    shared = F.normalize(torch.randn((h, ds)), p=2.0, dim=-1)
    raw_k = torch.randn((n_pairs, h, ds))
    keys = F.normalize(
        math.sqrt(0.92) * raw_k + math.sqrt(0.08) * shared.unsqueeze(0), p=2.0, dim=-1
    )

    # Codebook de 84 valeurs (64 initiales + 20 nouvelles valeurs d'écrasement)
    val_bank = F.normalize(torch.randn((n_pairs + n_overwrites, h, ds)), p=2.0, dim=-1)

    q = F.normalize(torch.randn((1, t_total, h, ds)), p=2.0, dim=-1)
    k = F.normalize(torch.randn((1, t_total, h, ds)), p=2.0, dim=-1)
    v = F.normalize(torch.randn((1, t_total, h, ds)), p=2.0, dim=-1)
    beta = torch.full((1, t_total, h), 0.02, dtype=torch.float32)

    # Place les 64 paires initiales dans [0, 1999]
    write_pos = torch.linspace(10, 1980, n_pairs).long()
    latest_val_idx = list(range(n_pairs))
    for i in range(n_pairs):
        pos = int(write_pos[i].item())
        k[0, pos] = keys[i]
        v[0, pos] = val_bank[i]
        beta[0, pos] = 0.99

    # 20 écrasements dans [2000, 3800]
    overwrite_keys = torch.randperm(n_pairs)[:n_overwrites].tolist()
    ow_positions = torch.linspace(2020, 3780, n_overwrites).long()
    for ow_idx, key_idx in enumerate(overwrite_keys):
        pos = int(ow_positions[ow_idx].item())
        new_v_idx = n_pairs + ow_idx
        k[0, pos] = keys[key_idx]
        v[0, pos] = val_bank[new_v_idx]
        beta[0, pos] = 0.99
        latest_val_idx[key_idx] = new_v_idx

    # Requêtes hors fenêtre locale (t in [4032, 4095], > 2*C après 3800)
    query_start = t_total - n_pairs
    for i in range(n_pairs):
        t_q = query_start + i
        q[0, t_q] = keys[i]
        beta[0, t_q] = 0.0

    with torch.no_grad():
        y_out, _, _, _ = layer.forward_monoid(q, k, v, beta)

    y_queries = F.normalize(y_out[0, query_start:], p=2.0, dim=-1)  # [64, H, d_s]
    scores = torch.einsum("nhd,mhd->nm", y_queries, val_bank)  # [64, 84]
    preds = scores.argmax(dim=-1).tolist()

    correct_global = sum(int(preds[i] == latest_val_idx[i]) for i in range(n_pairs))
    correct_ow = sum(int(preds[k_idx] == latest_val_idx[k_idx]) for k_idx in overwrite_keys)
    acc_global = float(correct_global) / float(n_pairs)
    acc_ow = float(correct_ow) / float(n_overwrites)

    assert acc_global > 0.85, f"Top-1 global insuffisant : {acc_global:.3f} (attendu > 0.85)"
    assert acc_ow > 0.95, f"Top-1 écrasements insuffisant : {acc_ow:.3f} (attendu > 0.95)"


def test_n0_4_nan_free_backward_extreme_beta_and_diabla_macro_grad() -> None:
    """`N0-4` : backward sans NaN/Inf (`u_t=+20`, `b=0,1`, slots vides), `gradcheck` & `Macro` `T=10`."""
    torch.manual_seed(404)

    # 1. Gradcheck analytique exact sur MonoidScanFn en float64
    a_gc = torch.sigmoid(torch.randn((1, 2, 4, 3), dtype=torch.float64)).requires_grad_(True)
    b_gc = torch.randn((1, 2, 4, 3, 5), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        MonoidScanFn.apply,
        (a_gc, b_gc),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # 2. Backward complet avec saturation beta (u_t = +20), b=0, 1, slots vides et ExactSAM
    cfg = _small_cfg(chunk_size=32, n_slots=16, r_steps=1)
    model = MetaKleinV4LM(cfg)
    model.train()
    for blk in (*model.enc_blocks, *model.macro_blocks, *model.dec_blocks):
        assert isinstance(blk, SphericalVMFMonoidBlock)
        assert blk.attn.w_beta.bias is not None
        torch.nn.init.constant_(blk.attn.w_beta.bias, 20.0)

    ids = torch.randint(0, cfg.vocab_size, (2, 140))
    targets = torch.randint(0, cfg.vocab_size, (2, 140))
    loss, _ = model.compute_loss(ids, targets, use_exact_sam=True, use_cpp_sam=False)
    assert torch.isfinite(loss), f"Perte non finie : {loss.item()}"
    torch.autograd.backward(loss)
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Gradient manquant pour {name}"
        assert torch.isfinite(p.grad).all(), f"NaN/Inf détecté dans grad({name})"

    # 2b. Slots vides (beta -> 0, b_beta = -30) et T in {1, 2, 2*C, 2*C+1} : 0 NaN/Inf
    for blk in (*model.enc_blocks, *model.macro_blocks, *model.dec_blocks):
        assert isinstance(blk, SphericalVMFMonoidBlock)
        assert blk.attn.w_beta.bias is not None
        torch.nn.init.constant_(blk.attn.w_beta.bias, -30.0)
    for t_edge in (1, 2, 64, 65):
        model.zero_grad()
        ids_e = torch.randint(0, cfg.vocab_size, (2, t_edge))
        tgts_e = torch.randint(0, cfg.vocab_size, (2, t_edge))
        loss_e, _ = model.compute_loss(ids_e, tgts_e, use_exact_sam=False)
        assert torch.isfinite(loss_e), f"Perte non finie à T={t_edge} (beta->0)"
        torch.autograd.backward(loss_e)
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"NaN/Inf T={t_edge} beta->0 : {name}"

    # 2c. Autocast BF16 CPU : s_scan et logits restent FP32 et sans NaN
    layer_ac = SphericalVMFMonoidLayer(64, 4, 16, 16, 4, use_triton=False)
    m_ac = MetaKleinV4LM(_small_cfg(chunk_size=16, n_slots=16, r_steps=2))
    m_ac.train()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        q_ac = F.normalize(torch.randn((2, 48, 4, 16)), p=2.0, dim=-1)
        k_ac = F.normalize(torch.randn((2, 48, 4, 16)), p=2.0, dim=-1)
        v_ac = F.normalize(torch.randn((2, 48, 4, 16)), p=2.0, dim=-1)
        b_ac = torch.full((2, 48, 4), 0.5)
        y_ac, _, s_scan_ac, _ = layer_ac.forward_monoid(
            q_ac, k_ac, v_ac, b_ac, return_scan_state=True
        )
        assert s_scan_ac is not None and s_scan_ac.dtype == torch.float32
        assert y_ac.dtype == torch.float32 and torch.isfinite(y_ac).all()
        ids_ac = torch.randint(0, 64, (2, 48))
        tgts_ac = torch.randint(0, 64, (2, 48))
        loss_ac, _ = m_ac.compute_loss(ids_ac, tgts_ac, use_exact_sam=False)
        assert loss_ac.dtype == torch.float32 and torch.isfinite(loss_ac)
    torch.autograd.backward(loss_ac)
    for name, p in m_ac.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN/Inf sous autocast BF16 : {name}"

    # 3. Gradient non nul vers Macro, rg_down et enc_blocks sur séquence courte (T=10) pour r=1, 2
    for r_steps in (1, 2):
        cfg_d = _small_cfg(chunk_size=64, n_slots=16, r_steps=r_steps)
        m_d = MetaKleinV4LM(cfg_d)
        m_d.train()
        ids_10 = torch.randint(0, cfg_d.vocab_size, (2, 10))
        tgts_10 = torch.randint(0, cfg_d.vocab_size, (2, 10))
        loss_10, _ = m_d.compute_loss(ids_10, tgts_10, use_exact_sam=False)
        torch.autograd.backward(loss_10)
        macro_grad_norm = math.sqrt(
            sum(
                float(p.grad.pow(2).sum().item())
                for p in m_d.macro_blocks.parameters()
                if p.grad is not None
            )
        )
        assert macro_grad_norm > 1e-6, (
            f"Macro orphelin sur DiaBLa T=10 (r={r_steps}) : ||grad||={macro_grad_norm:.3e}"
        )
        assert m_d.rg_down.w_rg.grad is not None
        assert m_d.rg_down.w_diff.grad is not None
        rg_grad = float(m_d.rg_down.w_rg.grad.norm().item())
        wdiff_grad = float(m_d.rg_down.w_diff.grad.norm().item())
        enc_grad = math.sqrt(
            sum(
                float(p.grad.pow(2).sum().item())
                for p in m_d.enc_blocks.parameters()
                if p.grad is not None
            )
        )
        assert rg_grad > 1e-6 and wdiff_grad > 1e-6, (
            f"Gradient mort vers rg_down à r={r_steps} : w_rg={rg_grad:.3e}, w_diff={wdiff_grad:.3e}"
        )
        assert enc_grad > 1e-6, f"Gradient mort vers enc_blocks à r={r_steps} : {enc_grad:.3e}"

    # 4. Parité exacte grad_checkpoint=True vs False + forward_hidden
    torch.manual_seed(405)
    m_nockpt = MetaKleinV4LM(
        _small_cfg(chunk_size=16, n_slots=16, r_steps=2, grad_checkpoint=False)
    )
    m_ckpt = MetaKleinV4LM(_small_cfg(chunk_size=16, n_slots=16, r_steps=2, grad_checkpoint=True))
    m_ckpt.load_state_dict(m_nockpt.state_dict())
    m_nockpt.train()
    m_ckpt.train()
    ids_ck = torch.randint(0, 64, (2, 48))
    tgts_ck = torch.randint(0, 64, (2, 48))
    h_hid, l_j_hid, l_b_hid = m_ckpt.forward_hidden(ids_ck)
    out_nockpt = m_nockpt.forward_with_aux(ids_ck)
    assert float((h_hid - out_nockpt.x_dec).abs().max().item()) < 1e-6
    assert float((l_j_hid - out_nockpt.l_jepa).abs().item()) < 1e-6
    assert float((l_b_hid - out_nockpt.l_bal).abs().item()) < 1e-6

    loss_nc, _ = m_nockpt.compute_loss(ids_ck, tgts_ck, use_exact_sam=False)
    loss_ck, _ = m_ckpt.compute_loss(ids_ck, tgts_ck, use_exact_sam=False)
    assert float((loss_nc - loss_ck).abs().item()) < 1e-6
    torch.autograd.backward(loss_nc)
    torch.autograd.backward(loss_ck)
    for (name, p_nc), (_, p_ck) in zip(
        m_nockpt.named_parameters(), m_ckpt.named_parameters(), strict=True
    ):
        if p_nc.grad is not None or p_ck.grad is not None:
            assert p_nc.grad is not None and p_ck.grad is not None
            g_diff = float((p_nc.grad - p_ck.grad).abs().max().item())
            assert g_diff < 1e-5, f"Divergence grad_checkpoint sur {name} : {g_diff:.3e}"


def test_n0_5_kraft_calibration_sphere_norm_and_jepa_non_collapse() -> None:
    """`N0-5` : `Kraft=1`, norme sphère `d=512, L=12`, iso-35.5M et non-effondrement JEPA/Bal."""
    torch.manual_seed(505)

    # 1. Calibration Kraft = 1 sur b = 0, 1, >= 2
    cfg_k = _small_cfg(chunk_size=32, n_slots=16, r_steps=1)
    m_k = MetaKleinV4LM(cfg_k)
    m_k.eval()
    with torch.no_grad():
        out_k = m_k.forward_with_aux(
            torch.randint(0, cfg_k.vocab_size, (2, 96)), return_kraft_err=True
        )
    assert out_k.max_kraft_err < 1e-5, f"Violation Kraft = 1 : {out_k.max_kraft_err:.3e}"

    # 2. Iso-paramètres 35.5M vs ModdedNanoGPTCore et norme sphérique sur d=512, L=12
    cfg_35m = MetaKleinV4Config.prose_35m(vocab_size=8192)
    m_35m = MetaKleinV4LM(cfg_35m)
    m_35m.eval()
    p_v4 = m_35m.num_parameters()
    p_a0 = build_duel_arm("A0_modded_gpt_sota", vocab_size=8192, use_triton=False).num_parameters()
    rel_diff = abs(p_v4 - p_a0) / float(p_a0)
    assert rel_diff < 0.005, (
        f"Écart paramètres vs A0_modded_gpt_sota > 0.5 % : v4={p_v4:,} vs A0={p_a0:,} ({rel_diff:.4%})"
    )

    with torch.no_grad():
        out_35m = m_35m.forward_with_aux(torch.randint(0, 8192, (1, 32)))
    drift_dec = max_sphere_norm_drift(out_35m.x_dec)
    drift_mac = max_sphere_norm_drift(out_35m.z_out)
    assert drift_dec < 1e-5, f"Dérive sphérique x_dec >= 1e-5 : {drift_dec:.3e}"
    assert drift_mac < 1e-5, f"Dérive sphérique z_out >= 1e-5 : {drift_mac:.3e}"

    # 3. Non-effondrement JEPA-InfoNCE sur flux Markov corrélé et sensibilité L_bal
    cfg_j = _small_cfg(vocab_size=32, d_model=64, n_heads=4, chunk_size=16, n_slots=16)
    m_j = MetaKleinV4LM(cfg_j)
    m_j.train()
    opt = torch.optim.AdamW(m_j.parameters(), lr=1e-3)

    # Flux Markov déterministe périodique corrélé (T = 64, B = 4)
    bsz, seq_len = 4, 64
    base_seq = (torch.arange(seq_len) * 3 + 1) % cfg_j.vocab_size
    ids_mk = torch.stack([(base_seq + b * 5) % cfg_j.vocab_size for b in range(bsz)], dim=0)
    tgts_mk = torch.roll(ids_mk, shifts=-1, dims=1)
    n_jepa_samples = bsz * (seq_len // 2 - 1)
    ceil_log_n = math.log(float(n_jepa_samples))

    for _ in range(8):
        opt.zero_grad()
        loss_mk, _ = m_j.compute_loss(ids_mk, tgts_mk, use_exact_sam=False)
        torch.autograd.backward(loss_mk)
        opt.step()

    with torch.no_grad():
        out_j = m_j.forward_with_aux(ids_mk)
        z1_var = float(out_j.z_1.var(dim=(0, 1)).mean().item())
        jepa_val = float(out_j.l_jepa.item())
    assert z1_var > 0.8 / float(cfg_j.d_sphere), (
        f"Effondrement variance z_1 : {z1_var:.5f} <= {0.8 / cfg_j.d_sphere:.5f}"
    )
    assert jepa_val < ceil_log_n - 0.1, (
        f"JEPA-InfoNCE non discriminatif / effondré : {jepa_val:.3f} vs log(N)={ceil_log_n:.3f}"
    )

    # Pénalité L_bal détecte un effondrement de clés sur un prototype unique
    layer_bal = SphericalVMFMonoidLayer(64, 4, 16, 16, 4, kappa_route_init=28.0)
    with torch.no_grad():
        phi0 = layer_bal.phi[:, 0, :]  # [H, d_s]
        q_b = F.normalize(torch.randn((2, 32, 4, 16)), p=2.0, dim=-1)
        v_b = F.normalize(torch.randn((2, 32, 4, 16)), p=2.0, dim=-1)
        beta_b = torch.full((2, 32, 4), 0.5)
        k_unif = F.normalize(torch.randn((2, 32, 4, 16)), p=2.0, dim=-1)
        k_coll = phi0[None, None, :, :].expand(2, 32, 4, 16).clone()
        _, l_bal_unif, _, _ = layer_bal.forward_monoid(q_b, k_unif, v_b, beta_b)
        _, l_bal_coll, _, _ = layer_bal.forward_monoid(q_b, k_coll, v_b, beta_b)
    assert float(l_bal_unif.item()) < 2.0 and float(l_bal_coll.item()) > 8.0, (
        f"L_bal insensible : unif={float(l_bal_unif):.3f}, coll={float(l_bal_coll):.3f}"
    )

    # 4. Vérification D5 ExactSAM : anti-lazy-trunk (w_eff >= 0.5) & zéro fuite hors trunk
    m_sam = MetaKleinV4LM(_small_cfg(chunk_size=16, n_slots=16, r_steps=1))
    m_sam.train()
    ids_s = torch.randint(0, 64, (2, 32))
    tgts_s = torch.randint(0, 64, (2, 32))
    out_s = m_sam.forward_with_aux(ids_s)
    lp_s = F.log_softmax(out_s.logits.float(), dim=-1).gather(-1, tgts_s.unsqueeze(-1)).squeeze(-1)
    lp_leaf = lp_s.detach().requires_grad_(True)
    lq_s = torch.full_like(lp_leaf, math.log(0.99))
    loss_om, aux_om = decoupled_omega_loss(lp_leaf, lq_s, omega=0.5, use_triton=False)
    torch.autograd.backward(loss_om)
    assert lp_leaf.grad is not None
    _, _, gamma_ref = fixed_share_switch_2(lp_leaf.detach(), lq_s, use_triton=False)
    expected_g = -(0.5 + 0.5 * gamma_ref) / float(lp_leaf.numel())
    assert float((lp_leaf.grad - expected_g).abs().max().item()) < 1e-6
    assert float((-lp_leaf.grad * float(lp_leaf.numel())).min().item()) >= 0.5 - 1e-6
    assert float(aux_om["gamma_neural"].mean().item()) >= 0.0


def test_n0_6_functional_4_helpers_parity_r1_and_r2() -> None:
    """`N0-6` : parité exacte (`< 1e-5`) des 4 helpers fonctionnels vs chemin eager (`r=1, 2`)."""
    torch.manual_seed(606)
    for r_steps in (1, 2):
        for seq_len in (64, 128):
            cfg = _small_cfg(chunk_size=16, n_slots=16, r_steps=r_steps)
            m_eager = MetaKleinV4LM(cfg)
            m_func = MetaKleinV4LM(cfg)
            m_func.load_state_dict(m_eager.state_dict())
            m_func.enable_functional_blocks(compile_kernels=False, allow_cpu=True)

            m_eager.train()
            m_func.train()
            ids = torch.randint(0, cfg.vocab_size, (2, seq_len))
            tgts = torch.randint(0, cfg.vocab_size, (2, seq_len))

            out_e = m_eager.forward_with_aux(ids)
            out_f = m_func.forward_with_aux(ids)
            for label, diff in (
                ("logits", float((out_e.logits - out_f.logits).abs().max().item())),
                ("x_dec", float((out_e.x_dec - out_f.x_dec).abs().max().item())),
                ("z_out", float((out_e.z_out - out_f.z_out).abs().max().item())),
                ("l_bal", float((out_e.l_bal - out_f.l_bal).abs().item())),
                ("l_jepa", float((out_e.l_jepa - out_f.l_jepa).abs().item())),
            ):
                assert diff < 1e-5, (
                    f"Divergence forward {label} (r={r_steps}, T={seq_len}) : {diff:.3e}"
                )

            loss_e, _ = m_eager.compute_loss(ids, tgts, use_exact_sam=False)
            loss_f, _ = m_func.compute_loss(ids, tgts, use_exact_sam=False)
            loss_diff = float((loss_e - loss_f).abs().item())
            assert loss_diff < 1e-5, f"Divergence loss (r={r_steps}, T={seq_len}) : {loss_diff:.3e}"
            torch.autograd.backward(loss_e)
            torch.autograd.backward(loss_f)
            for (name, p_e), (_, p_f) in zip(
                m_eager.named_parameters(), m_func.named_parameters(), strict=True
            ):
                if p_e.grad is not None or p_f.grad is not None:
                    assert p_e.grad is not None and p_f.grad is not None
                    g_diff = float((p_e.grad - p_f.grad).abs().max().item())
                    assert g_diff < 1e-5, (
                        f"Divergence grad {name} (r={r_steps}, T={seq_len}) : {g_diff:.3e}"
                    )

            # Repli propre sur chemin standard : disable_compiled_blocks() + seq_len % C != 0
            m_func.disable_compiled_blocks()
            ids_odd = torch.randint(0, cfg.vocab_size, (1, seq_len + 3))
            with torch.no_grad():
                diff_odd = float((m_eager(ids_odd) - m_func(ids_odd)).abs().max().item())
            assert diff_odd == 0.0, f"Repli eager non identique après disable : {diff_odd:.3e}"


if __name__ == "__main__":
    t0 = time.perf_counter()
    test_n0_1_bit_exact_causality_even_and_odd_t()
    test_n0_2_chunk_vs_step_exact_parity_and_o1_state()
    test_n0_3_associative_capacity_n64_overwrites_o1()
    test_n0_4_nan_free_backward_extreme_beta_and_diabla_macro_grad()
    test_n0_5_kraft_calibration_sphere_norm_and_jepa_non_collapse()
    test_n0_6_functional_4_helpers_parity_r1_and_r2()
    dt = time.perf_counter() - t0
    print(f"ALL 6 N0 TESTS PASSED in {dt:.2f}s")
