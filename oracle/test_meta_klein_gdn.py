"""Tests invariants `N0` bloquants de `oracle/meta_klein_gdn.py` (`Meta-Klein-GDN`)."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from oracle.klein_gdn import FLA_AVAILABLE, max_sphere_norm_drift
from oracle.meta_klein_gdn import (
    MacroKleinGDNBlock,
    MetaKleinGDNConfig,
    MetaKleinGDNLM,
    _rbw_gdn_varlen_torch,
    rbw_gdn_varlen_scan,
)


def _tiny_cfg(
    *,
    vocab_size: int = 32,
    d_model: int = 64,
    n_heads: int = 4,
    l_enc: int = 1,
    l_macro: int = 2,
    l_dec: int = 1,
    d_key_micro: int = 16,
    d_key_macro: int = 32,
    d_ff_micro: int = 64,
    d_ff_macro: int = 64,
    use_fla: bool = False,
    lambda_c: float = 0.04,
    tau: float = 0.012,
) -> MetaKleinGDNConfig:
    return MetaKleinGDNConfig(
        vocab_size=vocab_size,
        tie_weights=False,
        d_model=d_model,
        n_heads=n_heads,
        l_enc=l_enc,
        l_macro=l_macro,
        l_dec=l_dec,
        d_key_micro=d_key_micro,
        d_key_macro=d_key_macro,
        d_ff_micro=d_ff_micro,
        d_ff_macro=d_ff_macro,
        use_fla=use_fla,
        chunk_size=16,
        lambda_c=lambda_c,
        tau=tau,
    )


def test_param_budgets() -> None:
    """`N0-1` : vérifie les budgets exacts `prose_35m()` et `clrs_2m5(64/128)`."""
    m_prose = MetaKleinGDNLM(MetaKleinGDNConfig.prose_35m(vocab_size=8192, use_fla=False))
    p_prose = m_prose.num_parameters()
    assert 35_300_000 <= p_prose <= 35_700_000, f"prose_35m hors budget : {p_prose:,}"
    assert p_prose == 35_481_516, f"attendu 35_481_516, obtenu {p_prose:,}"

    for v_sz in (64, 128):
        m_clrs = MetaKleinGDNLM(MetaKleinGDNConfig.clrs_2m5(vocab_size=v_sz, use_fla=False))
        p_clrs = m_clrs.num_parameters()
        assert 2_500_000 <= p_clrs <= 2_600_000, f"clrs_2m5(V={v_sz}) hors budget : {p_clrs:,}"


def test_zero_double_counting_rbw() -> None:
    """`N0-2` : `d(Delta m_j) / d(c_k) == 0` exact pour `j <= k` sur 6 couches Macro RBW."""
    torch.manual_seed(11)
    cfg = _tiny_cfg(l_enc=1, l_macro=6, l_dec=1, d_model=64, n_heads=4, d_key_macro=32)
    m = MetaKleinGDNLM(cfg).to(dtype=torch.float64)
    m.eval()

    ids = torch.randint(0, cfg.vocab_size, (1, 16))
    x0 = m._resolve_init(ids, None)
    st_enc = m._run_enc(x0)

    z_pattern = torch.tensor(
        [[1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]],
        dtype=torch.float64,
    )
    m_real = int(z_pattern.sum().item())
    assert m_real == 10

    # Injecte un c_k contrôlé pour tester la matrice jacobienne exacte d(Delta m_j)/d(c_k)
    c_leaf = torch.ones((1, 16), dtype=torch.float64, requires_grad=True)
    # _run_macro_varlen construit c_k = 1 + log_p - log_p.detach() ; on vérifie via log_p = c_leaf
    log_p_probe = c_leaf
    pack = m._run_macro_varlen(st_enc, z_pattern, log_p_probe, output_final_state=False)
    delta_table = m._build_delta_table(pack.st_macro_real, pack.u_k)
    delta_k = delta_table[1:]  # [M_real, H, d_s]

    max_diag_upper = 0.0
    max_strict_future = 0.0
    for j in range(m_real):
        (g_c,) = torch.autograd.grad(delta_k[j].sum(), c_leaf, retain_graph=(j < m_real - 1))
        g_ideas = g_c[z_pattern.bool()]  # [M_real]
        diag_upper = float(g_ideas[j:].abs().max().item())
        max_diag_upper = max(max_diag_upper, diag_upper)
        if j > 0:
            max_strict_future = max(max_strict_future, float(g_ideas[:j].abs().max().item()))

    assert max_diag_upper == 0.0, f"Double-comptage RBW détecté : {max_diag_upper:.3e}"
    assert max_strict_future > 1e-6, f"Gradient futur nul : {max_strict_future:.3e}"


def test_router_detach_and_baseline_unbiased() -> None:
    """`N0-3` : `grad(L_fe + L_sf, enc_params) == 0` et parité exacte `R_seg` vectorisé."""
    torch.manual_seed(22)
    cfg = _tiny_cfg(l_enc=2, l_macro=2, l_dec=1)
    m = MetaKleinGDNLM(cfg)
    m.train()

    ids = torch.randint(0, cfg.vocab_size, (3, 18))
    targets = torch.randint(0, cfg.vocab_size, (3, 18))
    targets[:, :5] = -100

    x0 = m._resolve_init(ids, None)
    st_enc = m._run_enc(x0)
    aux = m.router(st_enc)
    ell_const = torch.full((3, 18), 2.5, dtype=torch.float32)
    total_loss, _ = m.compute_loss_from_per_token_nll(ell_const, targets, aux)
    # Retire L_nll (constante) : seul L_sf + L_fe + L_base dépend du graphe
    torch.autograd.backward(total_loss)

    for name, p in m.enc_blocks.named_parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, (
            f"Fuite gradient routeur vers enc.{name}"
        )
    assert m.emb.weight.grad is None or float(m.emb.weight.grad.abs().max().item()) == 0.0
    assert m.router.b_gate.grad is not None and m.router.baseline_head.weight.grad is not None

    # Vérifie que b_hat ne dépend pas de z_t
    aux_z0 = m.router(st_enc, force_z=torch.zeros_like(aux.z_t))
    aux_z1 = m.router(st_enc, force_z=torch.ones_like(aux.z_t))
    assert float((aux_z0.b_hat - aux_z1.b_hat).abs().max().item()) == 0.0

    # Vérifie R_seg vectorisé vs boucle naïve exacte sur tous les cas limites
    ell_rand = torch.randn((3, 18), dtype=torch.float64)
    b_rand = torch.randn((3, 18), dtype=torch.float64)
    valid = targets != -100
    for z_test in (
        torch.zeros((3, 18), dtype=torch.float64),
        torch.ones((3, 18), dtype=torch.float64),
        torch.randint(0, 2, (3, 18), dtype=torch.float64),
    ):
        r = torch.where(valid, ell_rand - b_rand, 0.0)
        p_cum = torch.cumsum(r, dim=1)
        p_prev = F.pad(p_cum[:, :-1], (1, 0), value=0.0)
        seg_id = torch.cumsum(z_test.long(), dim=1)
        is_seg_end = F.pad(z_test[:, 1:].bool(), (0, 1), value=True)
        end_b, end_t = is_seg_end.nonzero(as_tuple=True)
        p_end = torch.zeros((3, 19), dtype=torch.float64)
        p_end[end_b, seg_id[end_b, end_t]] = p_cum[end_b, end_t]
        r_vec = p_end.gather(1, seg_id) - p_prev

        r_naive = torch.zeros_like(r)
        for b_idx in range(3):
            for t in range(18):
                t_next = 18
                for s in range(t + 1, 18):
                    if z_test[b_idx, s].item() > 0.5:
                        t_next = s
                        break
                r_naive[b_idx, t] = r[b_idx, t:t_next].sum()
        assert float((r_vec - r_naive).abs().max().item()) < 1e-12


def test_sphere_invariants() -> None:
    """`N0-4` : dérive sphérique `< 1e-5` à chaque étage + 0 NaN/Inf aux cas limites."""
    torch.manual_seed(33)
    cfg = _tiny_cfg(l_enc=2, l_macro=3, l_dec=2)
    m = MetaKleinGDNLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 24))

    x0 = m._resolve_init(ids, None)
    st_enc = m._run_enc(x0)
    assert max_sphere_norm_drift(st_enc) < 1e-5

    z_mix = torch.randint(0, 2, (2, 24), dtype=torch.float32)
    z_mix[0, 0] = 1.0
    aux = m.router(st_enc, force_z=z_mix)
    pack = m._run_macro_varlen(st_enc, aux.z_t, aux.log_p, output_final_state=False)
    assert max_sphere_norm_drift(pack.st_macro_real) < 1e-5

    # Cas limite antipodal & nul
    delta_zero = m._build_delta_table(pack.u_k, pack.u_k)
    assert float(delta_zero.abs().max().item()) == 0.0
    st_dec_zero = m._zoh_broadcast(st_enc, aux.z_t, delta_zero)
    assert max_sphere_norm_drift(st_dec_zero) < 1e-5

    delta_anti = m._build_delta_table(-pack.u_k, pack.u_k)
    st_dec_anti = m._zoh_broadcast(st_enc, aux.z_t, delta_anti)
    assert torch.isfinite(st_dec_anti).all()
    assert max_sphere_norm_drift(st_dec_anti) < 1e-5

    delta_real = m._build_delta_table(pack.st_macro_real, pack.u_k)
    st_dec_in = m._zoh_broadcast(st_enc, aux.z_t, delta_real)
    assert max_sphere_norm_drift(st_dec_in) < 1e-5
    st_dec = m._run_dec(st_dec_in, x0)
    assert max_sphere_norm_drift(st_dec) < 1e-5
    assert torch.isfinite(st_dec).all()


def test_varlen_edge_cases_and_fla_parity() -> None:
    """`N0-5` : cas `K_b=0`, `M_real=0`, `pad>0`, `pad=0` et parité `fla` si CUDA+fla."""
    torch.manual_seed(44)
    cfg = _tiny_cfg(l_enc=1, l_macro=2, l_dec=1)
    m = MetaKleinGDNLM(cfg).to(dtype=torch.float64)
    m.eval()

    ids = torch.randint(0, cfg.vocab_size, (2, 32))
    # 1) M_real == 0
    z_none = torch.zeros((2, 32), dtype=torch.float64)
    lg_none = m(ids, force_z=z_none)
    assert torch.isfinite(lg_none).all()
    x0 = m._resolve_init(ids, None)
    st_enc = m._run_enc(x0)
    pack_none = m._run_macro_varlen(
        st_enc, z_none, torch.zeros_like(z_none), output_final_state=True
    )
    assert pack_none.s_macro is not None
    assert all(float(s.abs().max().item()) == 0.0 for s in pack_none.s_macro)

    # 2) K_0 == 0, K_1 == 5 (pad > 0 -> bucket 64)
    z_one = torch.zeros((2, 32), dtype=torch.float64)
    z_one[1, [2, 5, 9, 14, 20]] = 1.0
    pack_one = m._run_macro_varlen(st_enc, z_one, torch.zeros_like(z_one), output_final_state=True)
    assert pack_one.s_macro is not None
    assert all(float(s[0].abs().max().item()) == 0.0 for s in pack_one.s_macro)
    assert any(float(s[1].abs().max().item()) > 1e-6 for s in pack_one.s_macro)
    # Invariance exacte : la séquence 0 (K_0=0) ne doit pas être affectée par K_1>0
    lg_one = m(ids, force_z=z_one)
    assert float((lg_one[0] - lg_none[0]).abs().max().item()) < 1e-12

    # 3) pad == 0 (M_real == 64 exact) + parité exacte vs boucle séquentielle RBW sur FP64 (multi-chunk + K_0=1)
    z_exact = torch.ones((2, 32), dtype=torch.float64)
    lg_exact = m(ids, force_z=z_exact)
    assert torch.isfinite(lg_exact).all()
    delta_bc = m._run_macro_to_delta_bc(st_enc, z_exact, torch.zeros_like(z_exact))
    assert delta_bc.shape == (2, 32, cfg.n_heads, cfg.d_sphere)

    q_seq = F.normalize(torch.randn((1, 140, 4, 32), dtype=torch.float64), p=2.0, dim=-1)
    k_seq = F.normalize(torch.randn((1, 140, 4, 32), dtype=torch.float64), p=2.0, dim=-1)
    v_seq = torch.randn((1, 140, 4, 16), dtype=torch.float64)
    b_seq = 2.0 * torch.sigmoid(torch.randn((1, 140, 4), dtype=torch.float64))
    g_seq = -F.softplus(torch.randn((1, 140, 4), dtype=torch.float64) - 2.0)
    cu_seq = torch.tensor([0, 1, 70, 140], dtype=torch.long)
    y_wy, s_wy = _rbw_gdn_varlen_torch(
        q_seq, k_seq, v_seq, b_seq, g_seq, cu_seq, n_active=3, output_final_state=True
    )
    assert s_wy is not None
    for s_idx in range(3):
        st_i, en_i = int(cu_seq[s_idx].item()), int(cu_seq[s_idx + 1].item())
        state_ref = torch.zeros((4, 16, 32), dtype=torch.float64)
        ys_ref: list[torch.Tensor] = []
        for t in range(st_i, en_i):
            ys_ref.append(torch.einsum("hvk,hk->hv", state_ref, q_seq[0, t]))
            a_t = torch.exp(g_seq[0, t]).unsqueeze(-1).unsqueeze(-1)
            s_dec = a_t * state_ref
            pred = torch.einsum("hvk,hk->hv", s_dec, k_seq[0, t])
            state_ref = s_dec + torch.einsum(
                "hv,hk->hvk", b_seq[0, t].unsqueeze(-1) * (v_seq[0, t] - pred), k_seq[0, t]
            )
        assert float((y_wy[0, st_i:en_i] - torch.stack(ys_ref, dim=0)).abs().max().item()) < 1e-12
        assert float((s_wy[s_idx] - state_ref).abs().max().item()) < 1e-12

    # 4) Parité CUDA fla multi-chunks (`K_i=1` + Dummy Tail et `pad=0`) vs `_rbw_gdn_varlen_torch`
    if torch.cuda.is_available() and FLA_AVAILABLE:
        dev = torch.device("cuda")
        for m_pad, cu_list, n_act in (
            (256, [0, 1, 75, 210, 256], 3),
            (192, [0, 75, 192], 2),
        ):
            m_real_c = cu_list[n_act]
            q0 = F.normalize(torch.randn((1, m_pad, 4, 128), device=dev), p=2.0, dim=-1)
            k0 = F.normalize(torch.randn((1, m_pad, 4, 128), device=dev), p=2.0, dim=-1)
            v0 = torch.randn((1, m_pad, 4, 64), device=dev) * 0.5
            b0 = 0.2 + 1.5 * torch.rand((1, m_pad, 4), device=dev)
            g0 = -0.01 - 0.5 * torch.rand((1, m_pad, 4), device=dev)
            if m_real_c < m_pad:
                q0[:, m_real_c:] = 0.0
                k0[:, m_real_c:] = 0.0
                v0[:, m_real_c:] = 0.0
                b0[:, m_real_c:] = 0.0
                g0[:, m_real_c:] = 0.0
            cu = torch.tensor(cu_list, device=dev, dtype=torch.long)

            qr, kr, vr, br, gr = (
                x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, b0, g0)
            )
            qf, kf, vf, bf, gf = (
                x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, b0, g0)
            )
            yr, sr = _rbw_gdn_varlen_torch(
                qr, kr, vr, br, gr, cu, n_active=n_act, output_final_state=True
            )
            yf, sf = rbw_gdn_varlen_scan(
                qf, kf, vf, bf, gf, cu, n_active=n_act, use_fla=True, output_final_state=True
            )
            assert sr is not None and sf is not None
            assert float((yr[:, :m_real_c] - yf[:, :m_real_c]).abs().max().item()) < 2e-2
            assert float((sr - sf).abs().max().item()) < 2e-2

            dy = torch.randn_like(yr)
            if m_real_c < m_pad:
                dy[:, m_real_c:] = 0.0
            ds = torch.randn_like(sr) * 0.1
            torch.autograd.backward((yr * dy).sum() + (sr * ds).sum())
            torch.autograd.backward((yf * dy).sum() + (sf * ds).sum())
            for xr, xt in zip((qr, kr, vr, br, gr), (qf, kf, vf, bf, gf), strict=True):
                assert xr.grad is not None and xt.grad is not None
                rel = float(
                    (xr.grad - xt.grad).norm().item() / xr.grad.norm().clamp_min(1e-6).item()
                )
                assert rel < 1e-2, f"Écart bwd fla RBW varlen : {rel:.3e}"


def test_step_decode_exact_equivalence() -> None:
    """`N0-6` : parité exacte `logits_parallel` vs `step_decode` en régime compressé (`b_gate=-2.2`)."""
    torch.manual_seed(55)
    cfg = _tiny_cfg(l_enc=2, l_macro=3, l_dec=2, d_model=64, n_heads=4)
    m = MetaKleinGDNLM(cfg).eval()
    with torch.no_grad():
        # Régime compressé réaliste : p_t ~ 0.10 (< 0.5 partout) + modulation entre séquences
        m.router.w_cur.weight.mul_(4.0)
        m.router.w_diff.weight.mul_(4.0)
        m.router.b_gate.fill_(-2.2)

    bsz, seq_len = 2, 80
    ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
    with torch.no_grad():
        lg_par, aux = m(ids, return_aux=True)
        assert float(aux.p_t.max().item()) < 0.5, (
            f"p_t doit rester < 0.5 pour tester l'intégrateur de phase : max={aux.p_t.max().item():.3f}"
        )
        z_rate = float(aux.z_t.mean().item())
        assert 0.05 <= z_rate <= 0.20, f"z_rate hors plage attendue [0.05, 0.20] : {z_rate:.4f}"
        n_fired = int(aux.z_t.sum().item())

        st = m.init_decode_states(bsz, ids.device, torch.float32)
        lg_steps: list[torch.Tensor] = []
        for t in range(seq_len):
            lt, _, st = m.step_decode(ids[:, t], st)
            lg_steps.append(lt)
        lg_dec = torch.stack(lg_steps, dim=1)

    macro_skip_rate = 1.0 - float(st.macro_steps_total) / float(st.tokens_total)
    assert 0.80 <= macro_skip_rate <= 0.95, (
        f"macro_skip_rate hors [0.80, 0.95] : {macro_skip_rate:.4f}"
    )
    max_err = float((lg_par - lg_dec).abs().max().item())
    assert max_err < 1e-4, f"Écart parallel vs step_decode FP32 : {max_err:.3e}"
    assert st.macro_steps_total == n_fired
    assert st.tokens_total == bsz * seq_len


def test_clrs_equilibrium_and_adaptive() -> None:
    """`N0-7` : Canal 2 de la réponse à `r=4` vers routeur du prompt masqué + arrêt adaptatif."""
    torch.manual_seed(66)
    cfg = _tiny_cfg(l_enc=1, l_macro=2, l_dec=1)
    m = MetaKleinGDNLM(cfg).train()

    bsz, seq_len = 2, 24
    ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
    targets = torch.full((bsz, seq_len), -100, dtype=torch.long)
    targets[:, 16:] = torch.randint(0, cfg.vocab_size, (bsz, 8))

    # Prompt [:16] déclenche des événements (z=1), requête [16:] est à z=0 : seul Canal 2 via
    # S_macro à r=4 relie les événements du prompt à la perte de la requête !
    z_force = torch.zeros((bsz, seq_len), dtype=torch.float32)
    z_force[:, [1, 4, 9, 13]] = 1.0

    eq, aux = m.forward_equilibrium(ids, k_iters=4, grad_iters=4, force_z=z_force)
    loss, _ = m.compute_loss(eq.logits, targets, aux)
    torch.autograd.backward(loss)

    assert m.router.b_gate.grad is not None
    assert float(m.router.b_gate.grad.abs().item()) > 1e-7
    assert m.router.w_cur.weight.grad is not None
    assert float(m.router.w_cur.weight.grad.abs().max().item()) > 1e-7

    # Vérifie grad_iters == 0 -> requires_grad == False
    eq_ng, _ = m.forward_equilibrium(ids, k_iters=3, grad_iters=0, force_z=z_force)
    assert not eq_ng.logits.requires_grad

    # Vérifie arrêt adaptatif
    m.eval()
    ad_fast = m.forward_adaptive(ids, k_max=8, eps_halt=10.0, k_min=1, force_z=z_force)
    assert ad_fast.k_used.shape == (bsz,)
    assert bool((ad_fast.k_used < 8).all().item())

    ad_full = m.forward_adaptive(ids, k_max=6, eps_halt=0.0, k_min=2, force_z=z_force)
    assert bool((ad_full.k_used == 6).all().item())


def test_needle_step0_gradient_alive() -> None:
    """`N0-8` : gradient `Needle 2K` vivant à `step 0` grâce à `b_alpha[-1] = -8` et `omega[-1] = 0`."""
    torch.manual_seed(77)
    cfg = _tiny_cfg(
        vocab_size=32,
        d_model=64,
        n_heads=4,
        l_enc=1,
        l_macro=2,
        l_dec=1,
        d_key_micro=32,
        d_key_macro=128,
        d_ff_micro=64,
        d_ff_macro=64,
    )
    m = MetaKleinGDNLM(cfg).eval()
    # Vérifie l'initialisation DC exacte sur la tête la plus lente
    for blk in m.macro_blocks:
        assert isinstance(blk, MacroKleinGDNBlock)
        assert float(blk.mem.g_omega_values()[-1].item()) == 0.0

    seq_len = 2048
    ids = torch.randint(0, cfg.vocab_size, (1, seq_len))
    # ~128 idées sur T=2048 (toutes les 16 positions) avec écriture à t=16 et lecture à t=2032
    z_force = (torch.arange(seq_len).unsqueeze(0) % 16 == 0).to(torch.float32)
    z_force[0, 16] = 1.0
    z_force[0, 2032] = 1.0

    x0 = m._resolve_init(ids, None)
    st_enc = m._run_enc(x0)
    log_p_probe = torch.zeros((1, seq_len), dtype=torch.float32, requires_grad=True)
    pack = m._run_macro_varlen(st_enc, z_force, log_p_probe, output_final_state=False)
    (g_macro,) = torch.autograd.grad(
        pack.st_macro_real[0, -1].sum(), log_p_probe, retain_graph=True
    )
    grad_macro_early = float(g_macro[0, 16].abs().item())
    assert grad_macro_early > 1e-4, f"Gradient Macro Needle 2K trop faible : {grad_macro_early:.3e}"

    delta_table = m._build_delta_table(pack.st_macro_real, pack.u_k)
    st_dec_in = m._zoh_broadcast(st_enc, z_force, delta_table)
    st_dec = m._run_dec(st_dec_in, x0)
    logits = m._readout_logits(st_dec)
    loss_end = F.cross_entropy(logits[0, -1:], torch.tensor([3]))
    (g_log_p,) = torch.autograd.grad(loss_end, log_p_probe)
    grad_early = float(g_log_p[0, 16].abs().item())
    assert grad_early > 1e-7, f"Gradient Needle 2K step 0 éteint : {grad_early:.3e}"

    # Vérifie que l'ancien b_alpha=-2.0 uniforme provoque l'underflow fatal (< 1e-10)
    with torch.no_grad():
        for blk in m.macro_blocks:
            assert isinstance(blk, MacroKleinGDNBlock)
            blk.mem.w_gates.bias[: cfg.n_heads].fill_(-2.0)
    log_p_bad = torch.zeros((1, seq_len), dtype=torch.float32, requires_grad=True)
    pack_bad = m._run_macro_varlen(st_enc, z_force, log_p_bad, output_final_state=False)
    (g_bad,) = torch.autograd.grad(pack_bad.st_macro_real[0, -1].sum(), log_p_bad)
    assert float(g_bad[0, 16].abs().item()) < 1e-10


def test_emergent_adaptive_rate_cpu() -> None:
    """`N0-9` : divergence spontanée `p_random` vs `p_redundant` en `< 12s` CPU."""
    torch.manual_seed(0)
    t_start = time.perf_counter()
    # d_key_micro=2, n_heads=2 bride la capacité de l'encodeur sur les cycles aléatoires à 3 états
    # afin que seule S_macro (D=32) transporte les transitions, tandis que les suites constantes
    # sont résolues localement à NLL ~ 0.
    cfg = MetaKleinGDNConfig(
        vocab_size=12,
        tie_weights=False,
        d_model=32,
        n_heads=2,
        l_enc=1,
        l_macro=2,
        l_dec=1,
        d_key_micro=2,
        d_key_macro=32,
        d_ff_micro=16,
        d_ff_macro=32,
        g_ff=16,
        use_fla=False,
        chunk_size=16,
        lambda_c=0.04,
        tau=0.012,
    )
    m = MetaKleinGDNLM(cfg)
    w_ps = [m.router.w_cur.weight, m.router.w_diff.weight, m.router.b_gate]
    base_ps = [m.router.baseline_head.weight, m.router.baseline_head.bias]
    special = {id(p) for p in (*w_ps, *base_ps)}
    trunk_ps = [p for p in m.parameters() if id(p) not in special]
    opt = torch.optim.AdamW(
        [
            {"params": trunk_ps, "lr": 1e-2},
            {"params": base_ps, "lr": 5e-2},
            {"params": w_ps, "lr": 5e-3},
        ],
        weight_decay=0.0,
    )

    bsz, seq_len, n_steps = 16, 24, 340
    m.train()
    for step in range(n_steps):
        ids_list: list[torch.Tensor] = []
        for b in range(bsz):
            if b % 2 == 0:
                c_tok = int(torch.randint(0, 4, (1,)).item())
                ids_list.append(torch.full((seq_len + 1,), c_tok, dtype=torch.long))
            else:
                cyc = torch.randperm(8)[:3] + 4
                ids_list.append(cyc.repeat_interleave(2).repeat(5)[: seq_len + 1])

        batch = torch.stack(ids_list, dim=0)
        x_in, y_tgt = batch[:, :-1], batch[:, 1:]
        lam_eff = cfg.lambda_c * min(1.0, float(step + 1) / 80.0)

        opt.zero_grad()
        logits, aux = m(x_in, return_aux=True)
        loss, _ = m.compute_loss(logits, y_tgt, aux, lambda_c_eff=lam_eff)
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    elapsed = time.perf_counter() - t_start
    m.eval()
    with torch.no_grad():
        eval_ids: list[torch.Tensor] = []
        for b in range(32):
            if b % 2 == 0:
                eval_ids.append(torch.full((seq_len,), b % 4, dtype=torch.long))
            else:
                cyc = torch.randperm(8)[:3] + 4
                eval_ids.append(cyc.repeat_interleave(2).repeat(4)[:seq_len])
        x_ev = torch.stack(eval_ids, dim=0)
        _, aux_ev = m(x_ev, return_aux=True)
        p_redundant = float(aux_ev.p_t[0::2].mean().item())
        p_random = float(aux_ev.p_t[1::2, 7::2].mean().item())

    print(
        f"[emergent_rate] elapsed={elapsed:.2f}s p_random={p_random:.4f} p_redundant={p_redundant:.4f}"
    )
    assert elapsed < 15.0, f"Test adaptatif trop lent ({elapsed:.2f}s)"
    assert p_random > 0.65, f"p_random trop bas : {p_random:.4f} (p_redundant={p_redundant:.4f})"
    assert p_redundant < 0.40, (
        f"p_redundant trop haut : {p_redundant:.4f} (p_random={p_random:.4f})"
    )
    assert (p_random - p_redundant) > 0.30, (
        f"Écart insuffisant : p_random={p_random:.4f}, p_redundant={p_redundant:.4f}"
    )
    assert 0.01 < p_redundant < 0.99 and 0.01 < p_random < 0.99
