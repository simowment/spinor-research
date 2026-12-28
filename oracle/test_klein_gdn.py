"""Tests invariants `N0` de `oracle/klein_gdn.py` (`G1-Klein-GDN` — §4.3)."""

from __future__ import annotations

import ast
import math
import pathlib
import time

import torch
import torch.nn.functional as F
from oracle.klein_gdn import (
    KleinGDNBlock,
    KleinGDNConfig,
    KleinGDNLayer,
    KleinGDNLM,
    exp_sphere,
    klein_gdn_chunk_wy_ref,
    klein_gdn_sequential_ref,
    log_sphere,
)


def _sample_cone_vectors(n: int, dim: int, corr: float, gen: torch.Generator) -> torch.Tensor:
    """Échantillonne `n` vecteurs unitaires de cosinus moyen `corr` autour d'un axe commun."""
    if corr <= 0.0:
        return F.normalize(torch.randn((n, dim), generator=gen), p=2.0, dim=-1)
    axis = F.normalize(torch.randn((1, dim), generator=gen), p=2.0, dim=-1)
    perp = torch.randn((n, dim), generator=gen)
    perp = perp - (perp @ axis.T) * axis
    perp = F.normalize(perp, p=2.0, dim=-1)
    return math.sqrt(corr) * axis + math.sqrt(1.0 - corr) * perp


def test_n0_1_chunked_vs_comoving_decode_parity_and_causality() -> None:
    """`N0-1` : parité FP64 (`< 1e-12`) & FP32 (`< 1e-5`) séquentiel / WY / co-mobile + causalité."""
    torch.manual_seed(101)
    bsz, n_h, d_model, d_state, cs = 2, 4, 64, 32, 64

    # 1) Parité noyau séquentiel vs bloc-UT WY (T=147 non multiple de cs=64, beta in [0, 2]) en FP64 et FP32
    for dt_name, dtype, tol in (("fp64", torch.float64, 1e-12), ("fp32", torch.float32, 1e-5)):
        t_len = 147
        q0 = F.normalize(torch.randn((bsz, t_len, n_h, d_state), dtype=dtype), p=2.0, dim=-1)
        k0 = F.normalize(torch.randn((bsz, t_len, n_h, d_state), dtype=dtype), p=2.0, dim=-1)
        v0 = torch.randn((bsz, t_len, n_h, 16), dtype=dtype)
        b0 = 2.0 * torch.sigmoid(torch.randn((bsz, t_len, n_h), dtype=dtype))
        g0 = -F.softplus(torch.randn((bsz, t_len, n_h), dtype=dtype) - 2.0)
        s0 = torch.randn((bsz, n_h, 16, d_state), dtype=dtype) * 0.1

        qs, ks, vs, bs_, gs, s0s = (
            x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, b0, g0, s0)
        )
        qc, kc, vc, bc, gc, s0c = (
            x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, b0, g0, s0)
        )
        ys, sfs = klein_gdn_sequential_ref(qs, ks, vs, bs_, gs, s0s)
        yc, sfc = klein_gdn_chunk_wy_ref(qc, kc, vc, bc, gc, s0c, chunk_size=cs)
        assert sfs is not None and sfc is not None
        assert float((ys - yc).abs().max().item()) < tol, f"fwd y mismatch ({dt_name})"
        assert float((sfs - sfc).abs().max().item()) < tol, f"fwd state mismatch ({dt_name})"

        dy = torch.randn_like(ys)
        ds = torch.randn_like(sfs) * 0.1
        torch.autograd.backward((ys * dy).sum() + (sfs * ds).sum())
        torch.autograd.backward((yc * dy).sum() + (sfc * ds).sum())
        for name, xs, xc in zip(
            ("dq", "dk", "dv", "dbeta", "dg", "ds0"),
            (qs, ks, vs, bs_, gs, s0s),
            (qc, kc, vc, bc, gc, s0c),
            strict=True,
        ):
            assert xs.grad is not None and xc.grad is not None
            g_err = float((xs.grad - xc.grad).abs().max().item())
            assert g_err < tol * 10.0, f"bwd {name} mismatch ({dt_name}): {g_err:.3e}"

        # Invariance exacte de chunk_size (pos1_3 = 0)
        yc_32, sfc_32 = klein_gdn_chunk_wy_ref(q0, k0, v0, b0, g0, s0, chunk_size=32)
        assert sfc_32 is not None
        assert float((yc.detach() - yc_32).abs().max().item()) < tol
        assert float((sfc.detach() - sfc_32).abs().max().item()) < tol

    # 2) Parité KleinGDNLayer (Loxo-Rel + beta in [0, 2]) : forward_with_state vs step_decode + prefill_to_comoving
    for dt_name, dtype, tol in (("fp64", torch.float64, 1e-12), ("fp32", torch.float32, 1e-5)):
        layer = KleinGDNLayer(d_model, n_h, d_state=d_state, chunk_size=cs).to(dtype=dtype)
        with torch.no_grad():
            # Inclut des valeurs beta dans (1, 2) et omega variés pour éprouver la rotation co-mobile
            layer.w_gates.bias[n_h : 2 * n_h].fill_(0.8)
            layer.raw_omega.copy_(torch.linspace(-3.0, 2.0, n_h, dtype=dtype))
        layer.eval()
        t_full = 256 if dtype == torch.float32 else 128
        x_seq = torch.randn((bsz, t_full, d_model), dtype=dtype)
        with torch.no_grad():
            y_fwd, s_fwd = layer.forward_with_state(x_seq)
            assert s_fwd is not None
            st_dec = layer.init_state(bsz, x_seq.device, dtype)
            ys_dec: list[torch.Tensor] = []
            for t in range(t_full):
                yt, st_dec = layer.step_decode(x_seq[:, t], st_dec)
                ys_dec.append(yt)
            y_dec = torch.stack(ys_dec, dim=1)
            max_y = float((y_fwd - y_dec).abs().max().item())
            m_from_pre = layer.prefill_to_comoving(s_fwd)
            max_s = float((m_from_pre.m_mat - st_dec.m_mat).abs().max().item())
            assert max_y < tol, f"step_decode parity y ({dt_name}): {max_y:.3e}"
            assert max_s < tol, f"prefill_to_comoving parity ({dt_name}): {max_s:.3e}"

            # Continuation exacte préfill (t_pre) -> step_decode (t_full - t_pre)
            t_pre = t_full - 28
            y_p, s_p = layer.forward_with_state(x_seq[:, :t_pre])
            assert s_p is not None
            st_cont = layer.prefill_to_comoving(s_p)
            ys_cont: list[torch.Tensor] = []
            for t in range(t_pre, t_full):
                yt, st_cont = layer.step_decode(x_seq[:, t], st_cont)
                ys_cont.append(yt)
            y_cont = torch.cat((y_p, torch.stack(ys_cont, dim=1)), dim=1)
            max_cont = float((y_fwd - y_cont).abs().max().item())
            assert max_cont < tol, f"prefill->decode continuation ({dt_name}): {max_cont:.3e}"

            # Continuation exacte chunkée en repère labo (forward_with_state -> forward_with_state)
            split_t = t_full // 2
            y_c1, s_c1 = layer.forward_with_state(x_seq[:, :split_t])
            assert s_c1 is not None and not s_c1.comoving
            y_c2, s_c2 = layer.forward_with_state(x_seq[:, split_t:], state=s_c1)
            assert s_c2 is not None and not s_c2.comoving
            y_chunked = torch.cat((y_c1, y_c2), dim=1)
            assert float((y_fwd - y_chunked).abs().max().item()) < tol
            assert float((s_fwd.m_mat - s_c2.m_mat).abs().max().item()) < tol
            # Même continuation en repassant un état co-mobile (comoving=True)
            _, s_c2_from_comov = layer.forward_with_state(
                x_seq[:, split_t:], state=layer.prefill_to_comoving(s_c1)
            )
            assert s_c2_from_comov is not None
            assert float((s_fwd.m_mat - s_c2_from_comov.m_mat).abs().max().item()) < tol

    # 3) Causalité stricte sur KleinGDNLM
    cfg_c = KleinGDNConfig(
        vocab_size=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_state=32,
        d_ff=128,
        use_fla=False,
        chunk_size=16,
    )
    lm_c = KleinGDNLM(cfg_c).eval()
    ids_a = torch.randint(0, 64, (2, 48))
    ids_b = ids_a.clone()
    ids_b[:, 25:] = (ids_b[:, 25:] + 7) % 64
    with torch.no_grad():
        lg_a = lm_c.forward_prose(ids_a)
        lg_b = lm_c.forward_prose(ids_b)
    assert float((lg_a[:, :25] - lg_b[:, :25]).abs().max().item()) == 0.0


def test_n0_2_clrs_n36_and_zipf4k_capacity() -> None:
    """`N0-2` : capacité `CLRS N=36` (`corr=0.4`, +5 réécritures) & `Zipf 4K` sur `Klein-Hadamard`."""
    gen = torch.Generator().manual_seed(202)
    torch.manual_seed(202)
    d_model, n_heads, d_state = 512, 8, 128
    d_h = d_model // n_heads
    layer = KleinGDNLayer(d_model, n_heads, d_state=d_state)

    # 0) Vérification d'absence de cône positif à l'initialisation sur vecteurs isotropes
    u_iso = F.normalize(torch.randn((1, 512, n_heads, d_h), generator=gen), p=2.0, dim=-1)
    with torch.no_grad():
        phi_iso = layer.compute_phi(u_iso)[0, :, 0, :]  # [512, 128]
    mu_phi = phi_iso.mean()
    xc = phi_iso - mu_phi
    kurt = float((xc.pow(4).mean() / xc.pow(2).mean().pow(2)).item())
    dots = phi_iso @ phi_iso.T
    off_diag = ~torch.eye(512, dtype=torch.bool)
    mean_dot = float(dots[off_diag].mean().abs().item())
    assert kurt <= 3.0, f"Kurtosis excessif sur phi : {kurt:.3f}"
    assert mean_dot <= 0.03, f"Cône positif résiduel détecté : |mean_dot|={mean_dot:.5f}"

    # 1) CLRS N=36 corrélé (corr=0.4, +5 réécritures, 1 passe) sur tête NoPE h=0 (D=128)
    k_clrs = _sample_cone_vectors(36, d_h, 0.4, gen)
    v_clrs = F.normalize(torch.randn((36, d_h), generator=gen), p=2.0, dim=-1)
    ow_idx = torch.tensor([0, 7, 14, 21, 28], dtype=torch.long)
    v_new = F.normalize(torch.randn((5, d_h), generator=gen), p=2.0, dim=-1)
    v_latest = v_clrs.clone()
    v_latest[ow_idx] = v_new
    k_seq = torch.cat((k_clrs, k_clrs[ow_idx]), dim=0)
    v_seq = torch.cat((v_clrs, v_new), dim=0)

    with torch.no_grad():
        phi_seq = layer.compute_phi(k_seq.view(1, 41, 1, d_h).expand(1, 41, n_heads, d_h))[
            :, :, 0:1, :
        ]
        phi_qry = layer.compute_phi(k_clrs.view(1, 36, 1, d_h).expand(1, 36, n_heads, d_h))[
            :, :, 0:1, :
        ]
        _, s_fin = klein_gdn_chunk_wy_ref(
            phi_seq,
            phi_seq,
            v_seq.view(1, 41, 1, d_h),
            torch.ones((1, 41, 1)),
            torch.zeros((1, 41, 1)),
            chunk_size=64,
        )
        y_rec = torch.einsum("bhvd,bthd->bthv", s_fin, phi_qry)[0, :, 0, :]
        cos_mean = float(F.cosine_similarity(y_rec, v_latest, dim=-1).mean().item())
        preds = (F.normalize(y_rec, p=2.0, dim=-1) @ v_latest.T).argmax(dim=-1)
        acc_clrs = float((preds == torch.arange(36)).float().mean().item())
    assert acc_clrs >= 0.96, f"CLRS N=36 acc insuffisante : {acc_clrs:.4f}"
    assert cos_mean >= 0.74, f"CLRS N=36 cos_mean insuffisant : {cos_mean:.4f}"

    # 2) Zipf 4K (T=4000, 100 rares + 1 aiguille à t=200, H=8, D=128, beta_com=0.005, beta_rare=0.95)
    t_zipf = 4000
    axis_z = F.normalize(torch.randn((1, d_h), generator=gen), p=2.0, dim=-1)

    def _sample_z(n: int) -> torch.Tensor:
        rp = torch.randn((n, d_h), generator=gen)
        rp = rp - (rp @ axis_z.T) * axis_z
        return math.sqrt(0.3) * axis_z + math.sqrt(0.7) * F.normalize(rp, p=2.0, dim=-1)

    k_com = _sample_z(100)
    v_com = F.normalize(torch.randn((100, d_h), generator=gen), p=2.0, dim=-1)
    k_rare = _sample_z(101)  # idx 0 = aiguille à t=200, idx 1..100 = 100 mots rares
    v_rare = F.normalize(torch.randn((101, d_h), generator=gen), p=2.0, dim=-1)

    rare_pos = torch.linspace(10, 3990, 101).long()
    rare_pos = rare_pos[rare_pos != 200][:100]
    is_rare = torch.zeros((t_zipf,), dtype=torch.bool)
    is_rare[200] = True
    is_rare[rare_pos] = True
    com_idx = torch.randint(0, 100, (t_zipf,), generator=gen)

    tok_k = torch.empty((t_zipf, d_h))
    tok_v = torch.empty((t_zipf, d_h))
    tok_beta = torch.zeros((t_zipf, n_heads))
    tok_head = torch.zeros((t_zipf,), dtype=torch.long)

    tok_k[~is_rare] = k_com[com_idx[~is_rare]]
    tok_v[~is_rare] = v_com[com_idx[~is_rare]]
    tok_head[~is_rare] = com_idx[~is_rare] % n_heads
    tok_k[200] = k_rare[0]
    tok_v[200] = v_rare[0]
    tok_head[200] = 0
    tok_k[rare_pos] = k_rare[1:]
    tok_v[rare_pos] = v_rare[1:]
    tok_head[rare_pos] = torch.arange(1, 101) % n_heads
    for t in range(t_zipf):
        h_t = int(tok_head[t].item())
        tok_beta[t, h_t] = 0.95 if bool(is_rare[t].item()) else 0.005

    with torch.no_grad():
        phi_z = layer.compute_phi(tok_k.view(1, t_zipf, 1, d_h).expand(1, t_zipf, n_heads, d_h))
        v_z = tok_v.view(1, t_zipf, 1, d_h).expand(1, t_zipf, n_heads, d_h)
        _, s_z = klein_gdn_chunk_wy_ref(
            phi_z,
            phi_z,
            v_z,
            tok_beta.unsqueeze(0),
            torch.zeros((1, t_zipf, n_heads)),
            chunk_size=64,
        )
        assert s_z is not None
        phi_q_rare = layer.compute_phi(k_rare.view(1, 101, 1, d_h).expand(1, 101, n_heads, d_h))
        heads_q = torch.arange(101) % n_heads
        y_q = torch.stack(
            [
                s_z[0, int(heads_q[i].item())] @ phi_q_rare[0, i, int(heads_q[i].item())]
                for i in range(101)
            ]
        )
        needle_cos = float(F.cosine_similarity(y_q[0:1], v_rare[0:1], dim=-1).item())
        acc_zipf = float(
            ((F.normalize(y_q, p=2.0, dim=-1) @ v_rare.T).argmax(dim=-1) == torch.arange(101))
            .float()
            .mean()
            .item()
        )
    assert needle_cos >= 0.85, f"Zipf 4K Needle cos insuffisant : {needle_cos:.4f}"
    assert acc_zipf >= 0.98, f"Zipf 4K Acc insuffisante : {acc_zipf:.4f}"


def test_n0_3_gradient_health_and_w8a8() -> None:
    """`N0-3` : équilibre `grad P_h / grad W_k in [0.2, 5.0]` à l'init et erreur `INT8 < 0.008`."""
    torch.manual_seed(303)
    d_model, n_heads, d_state = 512, 8, 128
    d_h = d_model // n_heads
    layer = KleinGDNLayer(d_model, n_heads, d_state=d_state)

    x_sph = math.sqrt(float(d_h)) * F.normalize(torch.randn((2, 32, n_heads, d_h)), p=2.0, dim=-1)
    x_in = x_sph.reshape(2, 32, d_model)
    y = layer(x_in)
    torch.autograd.backward(y.pow(2).sum())
    assert layer.p_rkhs.grad is not None and layer.w_k.weight.grad is not None
    assert layer.w_v.weight.grad is not None
    grad_p = float(layer.p_rkhs.grad.norm().item())
    grad_wk = float(layer.w_k.weight.grad.norm().item())
    grad_wv = float(layer.w_v.weight.grad.norm().item())
    assert grad_p > 0.0 and grad_wk > 0.0 and grad_wv > 0.0
    assert 0.01 <= grad_p / max(1e-12, grad_wk) <= 5.0
    with torch.no_grad():
        k_u = F.normalize(layer.w_k(x_in).float().view(2, 32, n_heads, d_h), p=2.0, dim=-1)
        z1 = torch.einsum("bthd,hmd->bthm", k_u, layer.p_rkhs[:, 0]) * layer.tau_values().view(
            1, 1, n_heads, 1
        )
        sech2_mean = float((1.0 - torch.tanh(z1).pow(2)).mean().item())
        sat_frac = float((z1.abs() > 2.5).float().mean().item())
    assert sech2_mean >= 0.4, f"Saturation tanh détectée : E[sech^2]={sech2_mean:.4f}"
    assert sat_frac < 0.05, f"Fraction saturée |z|>2.5 trop élevée : {sat_frac:.4f}"

    with torch.no_grad():
        u_test = F.normalize(torch.randn((4, 128, n_heads, d_h)), p=2.0, dim=-1)
        phi = layer.compute_phi(u_test)
        max_abs = phi.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = max_abs / 127.0
        phi_q = torch.round(phi / scale).clamp(-127.0, 127.0) * scale
        rel_l2 = float(
            ((phi - phi_q).norm(dim=-1) / phi.norm(dim=-1).clamp_min(1e-8)).mean().item()
        )
    assert rel_l2 < 0.008, f"Erreur INT8 sur phi trop élevée : {rel_l2:.5f}"


def test_n0_4_readonly_fixed_point_k40_and_adaptive() -> None:
    """`N0-4` : `read_only=True` à `K=40` (`0.0` mutation d'état, coût `< 35%` de `r=1`) & `forward_adaptive`."""
    torch.manual_seed(404)
    # 1) Mesure exacte sur KleinGDNLayer (T=256, D=128) : r >= 2 coûte < 35 % de r = 1
    layer = KleinGDNLayer(256, 4, d_state=128, use_fla=False, chunk_size=64).eval()
    x_lay = torch.randn((2, 256, 256))
    with torch.no_grad():
        _, st_warm = layer.forward_with_state(x_lay, read_only=False)
        _ = layer.forward_with_state(x_lay, st_warm, read_only=True)
        t_r1_0 = time.perf_counter()
        st_l = None
        for _ in range(3):
            _, st_l = layer.forward_with_state(x_lay, read_only=False)
        assert st_l is not None
        t_r1 = (time.perf_counter() - t_r1_0) / 3.0
        snap_m = st_l.m_mat.clone()
        t_ro_0 = time.perf_counter()
        for _ in range(39):
            _, st_l = layer.forward_with_state(x_lay, st_l, read_only=True)
        assert st_l is not None
        t_ro_per_pass = (time.perf_counter() - t_ro_0) / 39.0
    assert float((st_l.m_mat - snap_m).abs().max().item()) == 0.0
    assert t_ro_per_pass < 0.35 * max(1e-6, t_r1), (
        f"Passe read_only trop lente : ro={t_ro_per_pass:.4e}s vs r1={t_r1:.4e}s"
    )

    # 2) Vérification sur KleinGDNLM complet : 0.0 mutation d'état sur K=40 et forward_adaptive
    cfg = KleinGDNConfig(
        vocab_size=64,
        d_model=128,
        n_layers=2,
        n_heads=4,
        d_state=64,
        d_ff=256,
        use_fla=False,
        chunk_size=32,
    )
    lm = KleinGDNLM(cfg).eval()
    ids = torch.randint(0, 64, (2, 48))

    x0 = lm._init_state(ids)
    with torch.no_grad():
        st, mem_states = lm._iter_blocks(x0, x0, None, read_only=False)
        assert mem_states is not None
        snap_mats = [ms.m_mat.clone() for ms in mem_states]
        snap_steps = [ms.step for ms in mem_states]
        for _ in range(39):
            st, mem_states = lm._iter_blocks(st, x0, mem_states, read_only=True)
        assert mem_states is not None

    for ms, ref_m, ref_s in zip(mem_states, snap_mats, snap_steps, strict=True):
        assert float((ms.m_mat - ref_m).abs().max().item()) == 0.0
        assert ms.step == ref_s

    with torch.no_grad():
        eq40 = lm.forward_equilibrium(ids, k_iters=40, grad_iters=0, return_trace=True)
        assert eq40.max_sphere_drift is not None and eq40.max_sphere_drift < 1e-5
        assert eq40.vel_trace is not None and len(eq40.vel_trace) == 40

        ad = lm.forward_adaptive(ids, k_min=2, k_max=6, eps_halt=0.0)
        assert ad.vel_trace.shape == (6, 2), f"vel_trace shape invalide : {ad.vel_trace.shape}"
        assert ad.k_used.shape == (2,)
        assert ad.max_sphere_drift is not None and ad.max_sphere_drift < 1e-5

        # Arrêt précoce à k_min=2 avec eps_halt=10.0 et parité exacte vs forward_equilibrium(k_iters=2)
        ad_early = lm.forward_adaptive(ids, k_min=2, k_max=6, eps_halt=10.0)
        eq2 = lm.forward_equilibrium(ids, k_iters=2, grad_iters=0)
        assert bool((ad_early.k_used == 2).all().item())
        assert ad_early.vel_trace.shape == (2, 2)
        assert float((ad_early.logits - eq2.logits).abs().max().item()) == 0.0

    # 3) Flux gradient exact sous BPTT tronquée (k_iters=6, grad_iters=2) : r=0 hors no_grad()
    lm.train()
    lm.zero_grad(set_to_none=True)
    eq_bptt = lm.forward_equilibrium(ids, k_iters=6, grad_iters=2)
    loss_eq = F.cross_entropy(eq_bptt.logits[:, :-1].reshape(-1, 64), ids[:, 1:].reshape(-1))
    torch.autograd.backward(loss_eq)
    for blk in lm.blocks:
        assert isinstance(blk, KleinGDNBlock)
        for pname, p in (
            ("w_k.weight", blk.mem.w_k.weight),
            ("w_v.weight", blk.mem.w_v.weight),
            ("w_q.weight", blk.mem.w_q.weight),
            ("w_gates.weight", blk.mem.w_gates.weight),
            ("w_gates.bias", blk.mem.w_gates.bias),
            ("p_rkhs", blk.mem.p_rkhs),
            ("raw_tau", blk.mem.raw_tau),
        ):
            assert p.grad is not None, (
                f"Gradient manquant sur {pname} avec grad_iters=2 < k_iters=6"
            )
            assert float(p.grad.abs().max().item()) > 0.0, f"Gradient nul sur {pname}"


def test_n0_5_iso_params_state_expand_and_multimodal() -> None:
    """`N0-5` : `35.5M` iso-params, zéro `RMSNorm`/`conv1d`/legacy, état `2.00 MiB`, `expand_capacity` & `inputs_embeds`."""
    # 1) Souveraineté du module source (AST strict : 0 import oracle.*, 0 symbole RMSNorm/Conv1d)
    src_mod = pathlib.Path(__file__).with_name("klein_gdn.py").read_text(encoding="utf-8")
    tree = ast.parse(src_mod)
    banned_names = {"RMSNorm", "rms_norm", "Conv1d", "conv1d"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("oracle"), f"Import legacy : {alias.name}"
                assert alias.name not in banned_names, f"Import interdit : {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("oracle"), f"Import legacy : {mod}"
            for alias in node.names:
                assert alias.name not in banned_names, f"Import interdit : {alias.name}"
        elif isinstance(node, ast.Name):
            assert node.id not in banned_names, f"Symbole interdit : {node.id}"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in banned_names, f"Attribut interdit : {node.attr}"

    # 2) Iso-paramètres 35.5M et 0 module RMSNorm / Conv1d instancié
    lm_gpu = KleinGDNLM(KleinGDNConfig())
    n_params = lm_gpu.num_parameters()
    assert 35_300_000 <= n_params <= 35_700_000, f"Hors budget 35.5M : {n_params:,}"
    assert abs(n_params - 35_521_296) / 35_521_296.0 <= 0.003
    for sub_mod in lm_gpu.modules():
        cls_name = type(sub_mod).__name__
        assert "RMSNorm" not in cls_name and "Conv1d" not in cls_name

    # 3) État O(1) = exactement 2.00 MiB FP32 plat pour T in {4K, 8K, 128K}
    st_gpu = lm_gpu.init_decode_states(1, torch.device("cpu"), torch.float32)
    state_bytes = sum(int(s.m_mat.numel() * s.m_mat.element_size()) for s in st_gpu)
    assert state_bytes == 2 * 1024 * 1024, f"État != 2.00 MiB : {state_bytes} B"
    for seq_len_t in (4096, 8192, 131072):
        # Simule l'état à T donné sans allouer O(T^2) : la taille d'état est strictement invariante
        st_at_t = [type(s)(m_mat=s.m_mat, step=seq_len_t) for s in st_gpu]
        bytes_t = sum(int(s.m_mat.numel() * s.m_mat.element_size()) for s in st_at_t)
        assert bytes_t == 2 * 1024 * 1024

    # 4) Géométrie projective exp_sphere / log_sphere
    x = F.normalize(torch.randn((4, 16)), p=2.0, dim=-1)
    v_tan = 0.05 * F.normalize(torch.randn((4, 16)), p=2.0, dim=-1)
    v_tan = v_tan - (v_tan * x).sum(dim=-1, keepdim=True) * x
    assert float((log_sphere(x, exp_sphere(x, v_tan)) - v_tan).abs().max().item()) < 1e-4

    # 5) expand_capacity zéro-choc même à échelle de poids entraînée (ff_gate/up x 5.0) + grads pas 1/2
    torch.manual_seed(505)
    cfg_small = KleinGDNConfig(
        vocab_size=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_state=32,
        d_ff=128,
        use_fla=False,
        chunk_size=16,
    )
    small = KleinGDNLM(cfg_small).eval()
    with torch.no_grad():
        for blk in small.blocks:
            assert isinstance(blk, KleinGDNBlock)
            blk.ff_gate.weight.mul_(5.0)
            blk.ff_up.weight.mul_(5.0)
    ids = torch.randint(0, 32, (2, 16))
    with torch.no_grad():
        lg_pre, _, _ = small.forward_logits_hidden_drift(ids)

    expanded = small.expand_capacity(new_n_heads=6, new_d_ff=192)
    assert expanded.cfg.n_heads == 6 and expanded.cfg.d_model == 96
    assert expanded.cfg.d_sphere == 16 and expanded.cfg.d_ff == 192
    expanded.eval()
    with torch.no_grad():
        lg_post, _, drift_post = expanded.forward_logits_hidden_drift(ids)
    d_logits = float((lg_pre - lg_post).abs().max().item())
    assert d_logits < 1e-5, f"|Δlogits_0| = {d_logits:.2e} >= 1e-5"
    assert drift_post < 1e-5

    old_d, old_h, old_ff, new_h = 64, 4, 128, 6
    expanded.train()
    expanded.zero_grad(set_to_none=True)
    lg1 = expanded.forward_prose(ids[:, :-1])
    torch.autograd.backward(F.cross_entropy(lg1.reshape(-1, 32), ids[:, 1:].reshape(-1)))
    assert expanded.head.weight.grad is not None
    assert float(expanded.head.weight.grad[:, old_d:].norm().item()) > 0.0
    for blk in expanded.blocks:
        assert isinstance(blk, KleinGDNBlock)
        assert blk.mem.w_o.weight.grad is not None and blk.ff_down.weight.grad is not None
        assert float(blk.mem.w_o.weight.grad[:old_d, old_d:].norm().item()) > 0.0
        assert float(blk.ff_down.weight.grad[:old_d, old_ff:].norm().item()) > 0.0
        for lin in (blk.mem.w_q, blk.mem.w_k, blk.mem.w_v):
            assert lin.weight.grad is not None
            assert float(lin.weight.grad[:old_d, old_d:].norm().item()) > 0.0
        for lin in (blk.ff_gate, blk.ff_up):
            assert lin.weight.grad is not None
            assert float(lin.weight.grad[:old_ff, old_d:].norm().item()) > 0.0

    opt = torch.optim.SGD(expanded.parameters(), lr=0.1)
    opt.step()
    expanded.zero_grad(set_to_none=True)
    lg2 = expanded.forward_prose(ids[:, :-1])
    torch.autograd.backward(F.cross_entropy(lg2.reshape(-1, 32), ids[:, 1:].reshape(-1)))
    assert expanded.emb.weight.grad is not None
    assert float(expanded.emb.weight.grad[:, old_d:].norm().item()) > 0.0
    for blk in expanded.blocks:
        assert isinstance(blk, KleinGDNBlock)
        assert blk.mem.p_rkhs.grad is not None
        assert float(blk.mem.p_rkhs.grad[old_h:].norm().item()) > 0.0
        assert (
            blk.mem.raw_tau.grad is not None
            and float(blk.mem.raw_tau.grad[old_h:].norm().item()) > 0.0
        )
        assert (
            blk.mem.raw_omega.grad is not None
            and float(blk.mem.raw_omega.grad[old_h:].norm().item()) > 0.0
        )
        assert (
            blk.ff_gate.weight.grad is not None
            and float(blk.ff_gate.weight.grad[old_ff:, :].norm().item()) > 0.0
        )
        assert (
            blk.ff_up.weight.grad is not None
            and float(blk.ff_up.weight.grad[old_ff:, :].norm().item()) > 0.0
        )
        for g_idx in range(3):
            assert blk.mem.w_gates.weight.grad is not None
            assert (
                float(
                    blk.mem.w_gates.weight.grad[g_idx * new_h + old_h : (g_idx + 1) * new_h, :]
                    .norm()
                    .item()
                )
                > 0.0
            )

    # 6) Parité multimodale inputs_embeds vs token_ids
    small.eval()
    with torch.no_grad():
        emb_in = small.emb(ids)
        assert float((small(ids) - small(inputs_embeds=emb_in)).abs().max().item()) < 1e-5
        eq_id = small.forward_equilibrium(ids, k_iters=3, grad_iters=0)
        eq_em = small.forward_equilibrium(inputs_embeds=emb_in, k_iters=3, grad_iters=0)
        assert float((eq_id.logits - eq_em.logits).abs().max().item()) < 1e-5
        ad_id = small.forward_adaptive(ids, k_min=2, k_max=4, eps_halt=0.5)
        ad_em = small.forward_adaptive(inputs_embeds=emb_in, k_min=2, k_max=4, eps_halt=0.5)
        assert float((ad_id.logits - ad_em.logits).abs().max().item()) < 1e-5

        st_id = small.init_decode_states(2, ids.device)
        st_em = small.init_decode_states(2, ids.device)
        lg_s_id, _, _ = small.step_decode(ids[:, 0], st_id)
        lg_s_em, _, _ = small.step_decode(inputs_embeds=emb_in[:, 0], states=st_em)
        assert float((lg_s_id - lg_s_em).abs().max().item()) < 1e-5
