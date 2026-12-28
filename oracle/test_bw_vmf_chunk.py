"""Tests invariants `N0` de `oracle/bw_vmf_chunk.py` (`Chunk-Parallel BW-vMF-CRP` R1–R5)."""

from __future__ import annotations

import ast
import gc
import inspect
import math
import pathlib
import weakref

import torch
import torch.nn.functional as F
from oracle.bw_vmf_chunk import (
    _NEG_INF,
    BWVMFChunkBlock,
    BWVMFChunkConfig,
    BWVMFChunkLayer,
    BWVMFChunkLM,
    BWVMFChunkState,
    _bw_vmf_chunk_bwd_post,
    _bw_vmf_chunk_bwd_pre,
    _bw_vmf_chunk_post_assign,
    _bw_vmf_chunk_pre_assign,
    _bw_vmf_chunk_step_impl,
    _bw_vmf_monotone_assign,
    _ChunkScanGraphRunner,
    _GraphKey,
    _GraphLease,
    bw_vmf_chunk_init_state,
    bw_vmf_chunk_scan,
    bw_vmf_chunk_scan_ref,
    exp_sphere,
    log_sphere,
)


def _sample_cone_keys(n: int, d_h: int, cone: float, gen: torch.Generator) -> torch.Tensor:
    if cone == 0.0:
        return F.normalize(torch.randn((n, d_h), generator=gen), p=2.0, dim=-1)
    axis = F.normalize(torch.randn((1, d_h), generator=gen), p=2.0, dim=-1)
    perp = torch.randn((n, d_h), generator=gen)
    perp = perp - (perp @ axis.T) * axis
    perp = F.normalize(perp, p=2.0, dim=-1)
    return math.sqrt(cone) * axis + math.sqrt(1.0 - cone) * perp


def test_01_nilpotent_doubling_exact_and_no_birth_collision_clrs44() -> None:
    """Invariant 1 : 44 clés distinctes (même valeur partagée) -> 44/44 slots distincts + rappel > 0.995."""
    torch.manual_seed(1)
    bh, b_len, m_slots, d_h = 2, 44, 64, 64
    k_c = F.normalize(torch.randn((bh, b_len, d_h)), p=2.0, dim=-1)
    # Pire cas : même valeur partagée par toutes les clés (teste la naissance CRP unifiée)
    v_shared = F.normalize(torch.randn((bh, 1, d_h)), p=2.0, dim=-1).expand(bh, b_len, d_h).clone()
    g_c = torch.full((bh, b_len), 0.95)
    a_c = torch.full((bh, b_len), 0.002)
    st0 = bw_vmf_chunk_init_state(1, bh, m_slots, d_h, torch.device("cpu"))
    tau = torch.full((bh,), 12.0)
    b_null = torch.full((bh,), 0.35)
    # Équivalent exact du logit de naissance l_birth=7.8 sous C2 (tau^2 / (2 d_h) + log alpha_CRP)
    b_birth = torch.full((bh,), 7.8 - (12.0 * 12.0) / (2.0 * float(d_h)))

    _, k1, v1, sig1, p1, c1 = _bw_vmf_chunk_step_impl(
        k_c,
        k_c,
        v_shared,
        g_c,
        a_c,
        st0.keys.reshape(bh, m_slots, d_h),
        st0.values.reshape(bh, m_slots, d_h),
        st0.sigma.reshape(bh, d_h, d_h),
        st0.whitener.reshape(bh, d_h, d_h),
        st0.counts.reshape(bh, m_slots),
        tau,
        b_null,
        b_birth,
        8.0,
    )
    used = (c1 > 0.5).sum(dim=-1)
    assert bool((used == 44).all().item()), f"Collision de naissances : used={used.tolist()}"
    assert float(c1.min().item()) >= 0.0
    # Vérifier le rappel exact à r=2 sur des valeurs distinctes
    v_dist = F.normalize(torch.randn((bh, b_len, d_h)), p=2.0, dim=-1)
    _, k2, v2, sig2, p2, c2 = _bw_vmf_chunk_step_impl(
        k_c,
        k_c,
        v_dist,
        g_c,
        a_c,
        st0.keys.reshape(bh, m_slots, d_h),
        st0.values.reshape(bh, m_slots, d_h),
        st0.sigma.reshape(bh, d_h, d_h),
        st0.whitener.reshape(bh, d_h, d_h),
        st0.counts.reshape(bh, m_slots),
        tau,
        b_null,
        b_birth,
        8.0,
    )
    y_recall, _, _, _, _, _ = _bw_vmf_chunk_step_impl(
        k_c,
        k_c,
        v_dist,
        torch.zeros_like(g_c),
        torch.zeros_like(a_c),
        k2,
        v2,
        sig2,
        p2,
        c2,
        tau,
        b_null,
        b_birth,
        8.0,
    )
    cos = F.cosine_similarity(y_recall, v_dist, dim=-1)
    assert float(cos.mean().item()) > 0.995, f"Rappel 44 clés insuffisant : {cos.mean().item():.4f}"
    del k1, v1, sig1, p1


def test_02_duplicate_dedup_and_cone_whitening_spd() -> None:
    """Invariant 2 : doublons intra-bloc -> 1 seul slot ; Sigma >= I ; P in (0, I] ; cône 0.85."""
    gen = torch.Generator().manual_seed(2)
    bh, b_len, m_slots, d_h = 1, 32, 32, 32
    # 4 clés répétées 8 fois chacune dans le même bloc -> ne doivent consommer que ~4 slots
    base_k = F.normalize(torch.randn((1, 4, d_h), generator=gen), p=2.0, dim=-1)
    base_v = F.normalize(torch.randn((1, 4, d_h), generator=gen), p=2.0, dim=-1)
    k_dup = base_k.repeat(1, 8, 1)
    v_dup = base_v.repeat(1, 8, 1)
    g_c = torch.full((bh, b_len), 0.9)
    a_c = torch.full((bh, b_len), 0.002)
    st0 = bw_vmf_chunk_init_state(1, 1, m_slots, d_h, torch.device("cpu"))
    tau = torch.tensor([12.0])
    b_null = torch.tensor([0.35])
    b_birth = torch.tensor([4.0])
    _, _, _, sig, wt, c_dup = _bw_vmf_chunk_step_impl(
        k_dup,
        k_dup,
        v_dup,
        g_c,
        a_c,
        st0.keys.reshape(1, m_slots, d_h),
        st0.values.reshape(1, m_slots, d_h),
        st0.sigma.reshape(1, d_h, d_h),
        st0.whitener.reshape(1, d_h, d_h),
        st0.counts.reshape(1, m_slots),
        tau,
        b_null,
        b_birth,
        8.0,
    )
    used_dup = int((c_dup > 0.2).sum().item())
    assert used_dup <= 6, f"Duplication excessive de 4 clés répétées : {used_dup} slots"
    prec = wt[0] @ wt[0].T
    eig_sig = torch.linalg.eigvalsh(sig[0])
    eig_p = torch.linalg.eigvalsh(prec)
    assert float(eig_sig.min().item()) >= 1.0 - 1e-5
    assert float(eig_p.min().item()) > 0.0 and float(eig_p.max().item()) <= 1.0 + 1e-5

    # Blanchiment dans le cône 0.85 sur 4 blocs de 8 clés (24 clés uniques)
    n_keys = 24
    k_cone = _sample_cone_keys(n_keys, d_h, 0.85, gen).unsqueeze(0).unsqueeze(0)  # [1, 1, 24, d]
    v_cone = F.normalize(torch.randn((1, 1, n_keys, d_h), generator=gen), p=2.0, dim=-1)
    st_c = bw_vmf_chunk_init_state(1, 1, 64, d_h, torch.device("cpu"))
    _, st_c = bw_vmf_chunk_scan_ref(
        k_cone,
        k_cone,
        v_cone,
        torch.full((1, 1, n_keys), 0.95),
        torch.full((1, 1, n_keys), 0.001),
        torch.tensor([14.0]),
        torch.tensor([0.0]),
        torch.tensor([4.0]),
        st_c,
        chunk_size=8,
    )
    y_c, _ = bw_vmf_chunk_scan_ref(
        k_cone,
        k_cone,
        v_cone,
        torch.zeros((1, 1, n_keys)),
        torch.zeros((1, 1, n_keys)),
        torch.tensor([14.0]),
        torch.tensor([0.0]),
        torch.tensor([4.0]),
        st_c,
        chunk_size=n_keys,
    )
    cos_cone = float(F.cosine_similarity(y_c, v_cone, dim=-1).mean().item())
    assert cos_cone > 0.85, f"Blanchiment cône 0.85 trop faible : {cos_cone:.4f}"


def _check_scan_backward_parity(
    bsz: int, n_h: int, t_len: int, m_slots: int, d_h: int, cs: int, prec_every: int, seed: int
) -> None:
    torch.manual_seed(seed)
    q0 = F.normalize(torch.randn((bsz, n_h, t_len, d_h)), p=2.0, dim=-1)
    k0 = F.normalize(torch.randn((bsz, n_h, t_len, d_h)), p=2.0, dim=-1)
    v0 = F.normalize(torch.randn((bsz, n_h, t_len, d_h)), p=2.0, dim=-1)
    g0 = torch.sigmoid(torch.randn((bsz, n_h, t_len)) + 1.0)
    a0 = torch.sigmoid(torch.randn((bsz, n_h, t_len)) - 3.0)
    t0 = torch.linspace(7.5, 14.0, n_h, dtype=torch.float32)
    bn0 = torch.linspace(-0.2, 0.45, n_h, dtype=torch.float32)
    bb0 = torch.linspace(0.35, 0.85, n_h, dtype=torch.float32)
    gw0 = torch.sigmoid(torch.linspace(-1.0, 1.0, n_h, dtype=torch.float32))
    n_rp = d_h // 4
    pr0 = (
        10000.0 ** (-2.0 * torch.arange(n_rp, dtype=torch.float32) / float(2 * n_rp))
        if n_rp > 0
        else torch.empty((0,), dtype=torch.float32)
    )
    st0 = bw_vmf_chunk_init_state(bsz, n_h, m_slots, d_h, torch.device("cpu"))

    qr, kr, vr, gr, ar, tr, bnr, bbr, gwr = (
        x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, a0, t0, bn0, bb0, gw0)
    )
    qc, kc, vc, gc, ac, tc, bnc, bbc, gwc = (
        x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, a0, t0, bn0, bb0, gw0)
    )
    ki_r = st0.keys.detach().clone().requires_grad_(True)
    vi_r = st0.values.detach().clone().requires_grad_(True)
    ki_c = st0.keys.detach().clone().requires_grad_(True)
    vi_c = st0.values.detach().clone().requires_grad_(True)
    st_r = BWVMFChunkState(ki_r, vi_r, st0.sigma, st0.whitener, st0.counts)
    st_c = BWVMFChunkState(ki_c, vi_c, st0.sigma, st0.whitener, st0.counts)

    y_r, sf_r = bw_vmf_chunk_scan_ref(
        qr,
        kr,
        vr,
        gr,
        ar,
        tr,
        bnr,
        bbr,
        st_r,
        chunk_size=cs,
        prec_update_every=prec_every,
        g_omega=gwr,
        phi_rot=pr0,
    )
    y_c, sf_c = bw_vmf_chunk_scan(
        qc,
        kc,
        vc,
        gc,
        ac,
        tc,
        bnc,
        bbc,
        st_c,
        chunk_size=cs,
        use_compile=False,
        use_kernels=True,
        prec_update_every=prec_every,
        g_omega=gwc,
        phi_rot=pr0,
    )
    assert float((y_r - y_c).abs().max().item()) < 1e-6
    assert float((sf_r.keys - sf_c.keys).abs().max().item()) < 1e-6
    assert float((sf_r.values - sf_c.values).abs().max().item()) < 1e-6
    assert float((sf_r.counts - sf_c.counts).abs().max().item()) < 1e-6
    assert float((sf_r.whitener - sf_c.whitener).abs().max().item()) < 1e-6

    dy = torch.randn_like(y_r)
    dk_f = torch.randn_like(sf_r.keys) * 0.1
    dv_f = torch.randn_like(sf_r.values) * 0.1
    torch.autograd.backward(
        (y_r * dy).sum() + (sf_r.keys * dk_f).sum() + (sf_r.values * dv_f).sum()
    )
    torch.autograd.backward(
        (y_c * dy).sum() + (sf_c.keys * dk_f).sum() + (sf_c.values * dv_f).sum()
    )
    for name, xr, xc in zip(
        ("dq", "dk", "dv", "dg", "da", "dtau", "db_null", "db_birth", "dg_omega", "dki", "dvi"),
        (qr, kr, vr, gr, ar, tr, bnr, bbr, gwr, ki_r, vi_r),
        (qc, kc, vc, gc, ac, tc, bnc, bbc, gwc, ki_c, vi_c),
        strict=True,
    ):
        assert xr.grad is not None and xc.grad is not None
        diff = float((xr.grad - xc.grad).abs().max().item())
        denom = float(xr.grad.abs().max().clamp_min(1e-6).item())
        assert diff < 1e-4, f"cs={cs} pe={prec_every} {name}: abs={diff:.2e}"
        assert diff / denom < 1e-4, (
            f"cs={cs} pe={prec_every} {name}: rel={diff / denom:.2e} (abs={diff:.2e})"
        )


def test_03_checkpointed_autograd_exact_parity_incomplete_tail() -> None:
    """Invariant 3 : backward 3 étapes + `B1`/`B2` (13 `bmm` + 2 `B1`, 0 noyau dans Dynamo) == ref."""
    bmm_calls = 0
    autograd_refs = 0
    for fn in (_bw_vmf_chunk_bwd_post, _bw_vmf_chunk_bwd_pre):
        tree = ast.parse(inspect.getsource(fn))
        bmm_calls += sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "bmm"
        )
        autograd_refs += sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr == "autograd"
        )
    assert bmm_calls == 13, f"Attendu 13 bmm (post+pre) + 2 B1, trouvé {bmm_calls}"
    assert autograd_refs == 0, f"autograd interdit dans le backward manuel ({autograd_refs})"
    # Aucun noyau Triton/CUDA ne doit être appelé dans les fonctions compilées fullgraph=True
    for stage_fn in (
        _bw_vmf_chunk_pre_assign,
        _bw_vmf_chunk_post_assign,
        _bw_vmf_chunk_bwd_post,
        _bw_vmf_chunk_bwd_pre,
    ):
        src_fn = inspect.getsource(stage_fn)
        for forbidden in (
            "bw_vmf_nilp_assign_fwd",
            "bw_vmf_nilp_assign_bwd",
            "bw_vmf_cholesky_trsm_64",
        ):
            assert forbidden not in src_fn, f"{forbidden} interdit dans {stage_fn.__name__}"
    # T=150, B=32 (queue incomplète + recyclage de slots), prec_update_every=1 et 4
    _check_scan_backward_parity(
        bsz=2, n_h=2, t_len=150, m_slots=16, d_h=16, cs=32, prec_every=1, seed=3
    )
    _check_scan_backward_parity(
        bsz=2, n_h=2, t_len=150, m_slots=16, d_h=16, cs=32, prec_every=4, seed=33
    )
    # T=150, B=64, M=64, d_h=64 (taille native des noyaux B1/B2)
    _check_scan_backward_parity(
        bsz=1, n_h=2, t_len=150, m_slots=64, d_h=64, cs=64, prec_every=1, seed=35
    )
    # Limite B=1 (multi-pas avec T=7, cs=1)
    _check_scan_backward_parity(
        bsz=2, n_h=2, t_len=7, m_slots=8, d_h=16, cs=1, prec_every=1, seed=34
    )
    # Parité eval no_grad 3 étapes (B1/B2) vs ref
    torch.manual_seed(36)
    st_e = bw_vmf_chunk_init_state(1, 2, 16, 16, torch.device("cpu"))
    qe = F.normalize(torch.randn((1, 2, 70, 16)), p=2.0, dim=-1)
    ke = F.normalize(torch.randn((1, 2, 70, 16)), p=2.0, dim=-1)
    ve = F.normalize(torch.randn((1, 2, 70, 16)), p=2.0, dim=-1)
    ge = torch.sigmoid(torch.randn((1, 2, 70)) + 1.0)
    ae = torch.sigmoid(torch.randn((1, 2, 70)) - 3.0)
    te = torch.tensor([8.0, 12.0])
    bne = torch.tensor([0.0, 0.3])
    bbe = torch.tensor([0.5, 0.8])
    with torch.no_grad():
        ye_r, se_r = bw_vmf_chunk_scan_ref(qe, ke, ve, ge, ae, te, bne, bbe, st_e, chunk_size=32)
        ye_k, se_k = bw_vmf_chunk_scan(
            qe,
            ke,
            ve,
            ge,
            ae,
            te,
            bne,
            bbe,
            st_e,
            chunk_size=32,
            use_compile=False,
            use_kernels=True,
        )
    assert float((ye_r - ye_k).abs().max().item()) < 1e-6
    assert float((se_r.keys - se_k.keys).abs().max().item()) < 1e-6
    assert float((se_r.values - se_k.values).abs().max().item()) < 1e-6
    assert float((se_r.whitener - se_k.whitener).abs().max().item()) < 1e-6


def test_04_causality_streaming_o1_parity_and_bf16() -> None:
    """Invariant 4 : causalité stricte (`0.0`), parité `step_decode` `O(1)` (`< 1e-5` sur 3 blocs), BF16."""
    torch.manual_seed(40)
    cfg = BWVMFChunkConfig(
        vocab_size=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        n_slots=16,
        chunk_size=8,
        k_train=1,
        compile_chunk=False,
    )
    model = BWVMFChunkLM(cfg)
    # T = 21 traverse 2 frontières de blocs (8, 16) + queue incomplète (5)
    ids_a = torch.randint(0, 32, (2, 21))
    ids_b = ids_a.clone()
    ids_b[:, 11:] = (ids_b[:, 11:] + 5) % 32

    model.eval()
    with torch.no_grad():
        la, ha, dr = model.forward_logits_hidden_drift(ids_a)
        lb = model.forward_prose(ids_b)
        assert torch.equal(model(ids_a), la)
        assert float((la[:, :11] - lb[:, :11]).abs().max().item()) == 0.0
        assert float((la - model.head(ha)).abs().max().item()) < 1e-5
        assert dr < 1e-5

        # Parité exacte forward vs step_decode O(1) à travers plusieurs flush de blocs
        states = model.init_decode_states(2, ids_a.device, torch.float32)
        dec_lg: list[torch.Tensor] = []
        for t in range(ids_a.shape[1]):
            lg_t, _, states = model.step_decode(ids_a[:, t], states)
            dec_lg.append(lg_t)
        dec_all = torch.stack(dec_lg, dim=1)
        err = float((la - dec_all).abs().max().item())
        assert err < 1e-5, f"decode O(1) parity err={err:.2e}"

        # Sonde BF16 decode avec et sans autocast
        st_bf = model.init_decode_states(2, ids_a.device, torch.bfloat16)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            lg1, _, st_bf = model.step_decode(ids_a[:, 0], st_bf)
        lg2, _, _ = model.step_decode(ids_a[:, 1], st_bf)
        assert torch.isfinite(lg1).all() and torch.isfinite(lg2).all()

    # Gradients finis et non nuls sous autocast BF16 (incluant raw_b_null et raw_b_birth)
    model.train()
    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        h_bf = model.forward_prose(ids_a[:, :-1], return_hidden=True)
        loss = F.cross_entropy(model.head(h_bf).reshape(-1, 32), ids_a[:, 1:].reshape(-1))
    torch.autograd.backward(loss)
    assert math.isfinite(float(loss.item()))
    for name, param in model.named_parameters():
        assert param.grad is not None, f"grad manquant sur {name}"
        assert torch.isfinite(param.grad).all(), f"grad non fini {name}"
        assert float(param.grad.norm().item()) > 0.0, f"grad nul {name}"


def test_05_b1_limit_empty_read_and_intra_block_decay() -> None:
    """Invariant 5 : limite `B=1`, lecture vierge `y_0=0`, oubli causal intra-bloc actif."""
    gen = torch.Generator().manual_seed(55)
    bh, m_slots, d_h = 2, 16, 16
    q1 = F.normalize(torch.randn((bh, 1, d_h), generator=gen), p=2.0, dim=-1)
    k1 = F.normalize(torch.randn((bh, 1, d_h), generator=gen), p=2.0, dim=-1)
    v1 = F.normalize(torch.randn((bh, 1, d_h), generator=gen), p=2.0, dim=-1)
    g1 = torch.full((bh, 1), 0.9)
    a1 = torch.full((bh, 1), 0.002)
    st0 = bw_vmf_chunk_init_state(1, bh, m_slots, d_h, torch.device("cpu"))
    y0, k_n, v_n, sig_n, p_n, c_n = _bw_vmf_chunk_step_impl(
        q1,
        k1,
        v1,
        g1,
        a1,
        st0.keys.reshape(bh, m_slots, d_h),
        st0.values.reshape(bh, m_slots, d_h),
        st0.sigma.reshape(bh, d_h, d_h),
        st0.whitener.reshape(bh, d_h, d_h),
        st0.counts.reshape(bh, m_slots),
        torch.full((bh,), 10.0),
        torch.full((bh,), 0.0),
        torch.full((bh,), 0.65),
        8.0,
    )
    assert float(y0.abs().max().item()) == 0.0, f"Lecture vierge non nulle : {y0.abs().max()}"
    assert bool(((c_n > 0.5).sum(dim=-1) == 1).all().item())
    del k_n, v_n, sig_n, p_n

    # Décroissance causale intra-bloc : une tête à alpha élevé préfère la valeur la plus récente
    k_same = F.normalize(torch.randn((1, 1, d_h), generator=gen), p=2.0, dim=-1).expand(1, 6, d_h)
    v_old = F.normalize(torch.randn((1, 4, d_h), generator=gen), p=2.0, dim=-1)
    v_new = F.normalize(torch.randn((1, 1, d_h), generator=gen), p=2.0, dim=-1)
    v_seq = torch.cat((v_old, v_new, v_new), dim=1)
    st_r = bw_vmf_chunk_init_state(1, 1, m_slots, d_h, torch.device("cpu"))
    y_fast, _, _, _, _, _ = _bw_vmf_chunk_step_impl(
        k_same,
        k_same,
        v_seq,
        torch.full((1, 6), 0.95),
        torch.full((1, 6), 1.0),
        st_r.keys.reshape(1, m_slots, d_h),
        st_r.values.reshape(1, m_slots, d_h),
        st_r.sigma.reshape(1, d_h, d_h),
        st_r.whitener.reshape(1, d_h, d_h),
        st_r.counts.reshape(1, m_slots),
        torch.tensor([10.0]),
        torch.tensor([-0.5]),
        torch.tensor([0.65]),
        8.0,
    )
    y_slow, _, _, _, _, _ = _bw_vmf_chunk_step_impl(
        k_same,
        k_same,
        v_seq,
        torch.full((1, 6), 0.95),
        torch.full((1, 6), 0.0),
        st_r.keys.reshape(1, m_slots, d_h),
        st_r.values.reshape(1, m_slots, d_h),
        st_r.sigma.reshape(1, d_h, d_h),
        st_r.whitener.reshape(1, d_h, d_h),
        st_r.counts.reshape(1, m_slots),
        torch.tensor([10.0]),
        torch.tensor([-0.5]),
        torch.tensor([0.65]),
        8.0,
    )
    cos_fast_new = float(F.cosine_similarity(y_fast[:, -1:], v_new, dim=-1).item())
    cos_slow_new = float(F.cosine_similarity(y_slow[:, -1:], v_new, dim=-1).item())
    assert cos_fast_new > cos_slow_new + 0.15, (
        f"Oubli causal intra-bloc inactif : fast={cos_fast_new:.3f} vs slow={cos_slow_new:.3f}"
    )


def test_06_tau_scale_invariance_and_w_assign_simplex() -> None:
    """R1/R2/R4 : `tau` dérive de `sqrt(d_h)`, mémoire vide -> `p_birth[0] == 1`, `w_assign.sum(-1) == 1`."""
    for d_h, exp_max, exp_init in ((16, 16.0, 4.0), (64, 32.0, 8.0)):
        cfg = BWVMFChunkConfig(d_model=4 * d_h, n_heads=4, n_layers=1, n_slots=16, chunk_size=8)
        t_min, t_max, t_init = cfg.resolved_tau_bounds
        assert t_min == 1.0 and math.isclose(t_max, exp_max) and math.isclose(t_init, exp_init)
        layer = BWVMFChunkLayer(4 * d_h, 4, n_slots=16, chunk_size=8, compile_chunk=False)
        assert layer.tau_min == 1.0 and math.isclose(layer.tau_max, exp_max)
        assert torch.allclose(layer.tau_values(), torch.full((4,), exp_init), atol=1e-5)
        assert torch.allclose(layer.b_birth_values(), torch.full((4,), 0.0), atol=1e-5)
        assert torch.allclose(layer.g_omega_values(), torch.full((4,), 0.5), atol=1e-5)
        assert torch.allclose(layer.w_gates.bias[4:], torch.linspace(-8.52, -3.89, 4), atol=1e-5)

    # Exactitude CRP mémoire vide (i=0) + somme de ligne w_assign == 1 en FP32 et BF16
    torch.manual_seed(66)
    bh, b_len, m_slots = 3, 24, 16
    tril = torch.ones((b_len, b_len), dtype=torch.bool).tril(diagonal=-1)
    c_empty = torch.zeros((bh, m_slots))
    l_mem = torch.where((c_empty <= 0.0).unsqueeze(1), _NEG_INF, torch.zeros((bh, b_len, m_slots)))
    l_loc = torch.where(tril, torch.randn((bh, b_len, b_len)), _NEG_INF)
    l_birth = torch.full((bh, b_len, 1), 8.0 * 0.65)
    probs_0 = torch.softmax(torch.cat((l_mem, l_loc, l_birth), dim=-1), dim=-1)
    assert float((probs_0[:, 0, -1] - 1.0).abs().max().item()) == 0.0
    assert float(probs_0[:, 0, :-1].abs().max().item()) == 0.0

    c_mix = torch.rand((bh, m_slots)) * (torch.rand((bh, m_slots)) > 0.3).float()
    lm = torch.where((c_mix <= 0.0).unsqueeze(1), _NEG_INF, torch.randn((bh, b_len, m_slots)))
    ll = torch.where(tril, torch.randn((bh, b_len, b_len)), _NEG_INF)
    lb = torch.randn((bh, b_len, 1))
    pk = torch.softmax(torch.cat((lm, ll, lb), dim=-1), dim=-1)
    p_mem = pk[..., :m_slots]
    p_loc = torch.where(tril, pk[..., m_slots : m_slots + b_len], 0.0)
    p_birth = pk[..., -1]
    g_eff = torch.rand((bh, b_len))
    for mm_dtype in (torch.float32, torch.bfloat16):
        w_assign = _bw_vmf_monotone_assign(p_mem, p_loc, p_birth, g_eff, c_mix, mm_dtype)
        assert float(w_assign.min().item()) >= 0.0
        err_sum = float((w_assign.sum(dim=-1) - 1.0).abs().max().item())
        assert err_sum < 1e-5, f"mm_dtype={mm_dtype}: w_assign sum err={err_sum:.2e}"


def test_07_read_only_preserves_state_and_matches_zero_gate() -> None:
    """R5 : `read_only=True` ne modifie jamais l'état et équivaut à une lecture `g=0, alpha=0`."""
    torch.manual_seed(77)
    bsz, seq_len, d_model, n_heads, n_slots, cs = 2, 12, 64, 4, 16, 8
    layer = BWVMFChunkLayer(d_model, n_heads, n_slots=n_slots, chunk_size=cs, compile_chunk=False)
    layer.eval()
    x_write = torch.randn((bsz, 10, d_model))
    x_read = torch.randn((bsz, seq_len, d_model))
    with torch.no_grad():
        # Lecture sur état vierge -> sortie exactement nulle et état inchangé
        st0 = layer.init_state(bsz, torch.device("cpu"))
        y_empty, st_empty = layer.forward_with_state(x_read, st0, read_only=True)
        assert float(y_empty.abs().max().item()) == 0.0
        assert st_empty is st0

        # Écriture puis lecture read_only -> état rigoureusement intact
        _, st_mem = layer.forward_with_state(x_write, st0)
        k_ref, v_ref = st_mem.keys.clone(), st_mem.values.clone()
        s_ref, w_ref, c_ref = st_mem.sigma.clone(), st_mem.whitener.clone(), st_mem.counts.clone()
        y_ro, st_after = layer.forward_with_state(x_read, st_mem, read_only=True)
        assert st_after is st_mem
        assert torch.equal(st_after.keys, k_ref)
        assert torch.equal(st_after.values, v_ref)
        assert torch.equal(st_after.sigma, s_ref)
        assert torch.equal(st_after.whitener, w_ref)
        assert torch.equal(st_after.counts, c_ref)

        # Comparaison exacte avec bw_vmf_chunk_scan à g=0, alpha=0
        q_h, k_h, v_h, g_h, a_h = layer._project_inputs(x_read)
        y_zg, _ = bw_vmf_chunk_scan(
            q_h,
            k_h,
            v_h,
            torch.zeros_like(g_h),
            torch.zeros_like(a_h),
            layer.tau_values(),
            layer.b_null_values(),
            layer.b_birth_values(),
            st_mem,
            chunk_size=cs,
            kappa=layer.kappa,
            use_compile=False,
        )
        y_zg_out = layer.w_o(y_zg.transpose(1, 2).contiguous().reshape(bsz, seq_len, d_model))
        # Sous C2.3, ql_loc ne dépend plus de g_eff : parité exacte à t=0 (tril vide) et à cs=1
        assert float((y_ro[:, 0] - y_zg_out[:, 0]).abs().max().item()) < 1e-6
        y_zg1, _ = bw_vmf_chunk_scan(
            q_h,
            k_h,
            v_h,
            torch.zeros_like(g_h),
            torch.zeros_like(a_h),
            layer.tau_values(),
            layer.b_null_values(),
            layer.b_birth_values(),
            st_mem,
            chunk_size=1,
            kappa=layer.kappa,
            use_compile=False,
        )
        y_zg1_out = layer.w_o(y_zg1.transpose(1, 2).contiguous().reshape(bsz, seq_len, d_model))
        assert float((y_ro - y_zg1_out).abs().max().item()) < 1e-6


def test_08_long_stream_rank1_zero_alpha_sigma_stability() -> None:
    """Invariant 8 (H2) : 16 384 clés identiques rang-1 à `alpha=0` -> `Sigma >= I`, `cond(W_T) <= 70`."""
    from oracle.bw_vmf_chunk import _bw_vmf_update_sigma_whitener

    d_h, b_len = 64, 64
    k_axis = F.normalize(torch.ones((1, 1, d_h), dtype=torch.float32), p=2.0, dim=-1).expand(
        1, b_len, d_h
    )
    g_ones = torch.full((1, b_len), 0.9, dtype=torch.float32)
    a_zero = torch.zeros((1, b_len), dtype=torch.float32)
    eye = torch.eye(d_h, dtype=torch.float32)
    sig = eye.unsqueeze(0).clone()
    wt = eye.unsqueeze(0).clone()
    for _ in range(256):  # 16 384 tokens rang-1 identiques
        sig, wt = _bw_vmf_update_sigma_whitener(sig, k_axis, g_ones, a_zero, kappa=8.0, eye=eye)
    assert bool(torch.isfinite(sig).all().item()) and bool(torch.isfinite(wt).all().item())
    eigs_s = torch.linalg.eigvalsh(sig[0])
    svals_w = torch.linalg.svdvals(wt[0])
    cond_w = float((svals_w.max() / svals_w.min().clamp_min(1e-12)).item())
    assert float(eigs_s.min().item()) >= 0.99
    assert cond_w <= 70.0, f"Conditionnement W_T excessif : {cond_w:.2f}"


def test_09_multimodal_equilibrium_and_zero_shock_expansion() -> None:
    """Invariant 9 : souveraineté, `exp_sphere`/`log_sphere`, `inputs_embeds`, CLRS et `expand_capacity`."""
    # 0. Zéro import fossile et zéro .item() de sync Cholesky dans bw_vmf_chunk.py
    src_mod = pathlib.Path(__file__).with_name("bw_vmf_chunk.py").read_text(encoding="utf-8")
    for banned in (
        "bw_vmf_crp",
        "sphere_vcycle_dm",
        "ttt_vmf",
        "unified_od_lm",
        "householder_wy",
        "info != 0",
    ):
        assert banned not in src_mod, f"Référence interdite détectée : {banned}"

    # 1. Géométrie riemannienne projective (norme=1, inverse exacte avec theta=arctan(r))
    torch.manual_seed(90)
    x = F.normalize(torch.randn((4, 16)), p=2.0, dim=-1).requires_grad_(True)
    v = (0.3 * torch.randn((4, 16))).requires_grad_(True)
    y = exp_sphere(x, v)
    assert float((y.norm(dim=-1) - 1.0).abs().max().item()) < 1e-5
    v_tan = v - (v * x).sum(dim=-1, keepdim=True) * x
    r_tan = v_tan.norm(dim=-1, keepdim=True)
    theta_exp = torch.atan(r_tan)
    v_expected = v_tan * (theta_exp / r_tan.clamp_min(1e-12))
    v_rec = log_sphere(x, y)
    assert float((v_rec - v_expected).abs().max().item()) < 1e-4
    # Régime petit angle : Log(x, Exp(x, v_small)) == v_small
    v_small = 0.05 * F.normalize(v_tan.detach(), p=2.0, dim=-1)
    assert (
        float(
            (log_sphere(x.detach(), exp_sphere(x.detach(), v_small)) - v_small).abs().max().item()
        )
        < 1e-4
    )
    # Stabilité backward à theta = 0 (y = x) et theta = pi (y = -x)
    x0 = F.normalize(torch.randn((2, 8)), p=2.0, dim=-1).requires_grad_(True)
    y0 = x0.detach().clone().requires_grad_(True)
    torch.autograd.backward(log_sphere(x0, y0).sum())
    assert x0.grad is not None and y0.grad is not None
    assert torch.isfinite(x0.grad).all() and torch.isfinite(y0.grad).all()
    x1 = F.normalize(torch.randn((2, 8)), p=2.0, dim=-1).requires_grad_(True)
    y1 = (-x1.detach()).clone().requires_grad_(True)
    torch.autograd.backward(log_sphere(x1, y1).sum())
    assert x1.grad is not None and y1.grad is not None
    assert torch.isfinite(x1.grad).all() and torch.isfinite(y1.grad).all()

    # 2. (a) Multimodal inputs_embeds : parité forward_prose / step_decode (< 1e-5) + adaptive/equilibrium
    cfg = BWVMFChunkConfig(
        vocab_size=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        n_slots=16,
        chunk_size=8,
        use_x0_skip=False,
        k_train=1,
        compile_chunk=False,
    )
    model = BWVMFChunkLM(cfg)
    model.eval()
    embeds = torch.randn((2, 13, 64))
    with torch.no_grad():
        lg_emb = model.forward_prose(inputs_embeds=embeds)
        assert lg_emb.shape == (2, 13, 32) and torch.isfinite(lg_emb).all()
        states = model.init_decode_states(2, embeds.device)
        dec_list: list[torch.Tensor] = []
        for t in range(embeds.shape[1]):
            lg_t, _, states = model.step_decode(inputs_embeds=embeds[:, t], states=states)
            dec_list.append(lg_t)
        dec_emb = torch.stack(dec_list, dim=1)
        emb_err = float((lg_emb - dec_emb).abs().max().item())
        assert emb_err < 1e-5, f"inputs_embeds decode parity err={emb_err:.2e}"

        adap = model.forward_adaptive(inputs_embeds=embeds, k_min=2, k_max=6, eps_halt=1e-6)
        assert adap.logits.shape == (2, 13, 32)
        assert adap.k_used.shape == (2,)
        assert adap.max_sphere_drift is not None and adap.max_sphere_drift < 1e-5
        assert torch.isfinite(adap.vel_trace).all()

    # forward_equilibrium avec ancrage géodésique log_sphere actif (use_x0_skip=True)
    cfg_eq = BWVMFChunkConfig(
        vocab_size=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        n_slots=16,
        chunk_size=8,
        use_x0_skip=True,
        k_train=1,
        compile_chunk=False,
    )
    m_eq = BWVMFChunkLM(cfg_eq)
    m_eq.train()
    eq_out = m_eq.forward_equilibrium(
        inputs_embeds=embeds, k_iters=4, grad_iters=2, return_trace=True
    )
    assert eq_out.logits.shape == (2, 13, 32)
    assert eq_out.vel_trace is not None and len(eq_out.vel_trace) == 4
    assert eq_out.max_sphere_drift is not None and eq_out.max_sphere_drift < 1e-5
    torch.autograd.backward(eq_out.logits.pow(2).mean())
    for name, p in m_eq.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"grad non fini {name}"

    # 3. (b) Expansion zéro-choc : 4 têtes / d_ff=128 -> 6 têtes / d_ff=192
    ids = torch.randint(0, 32, (2, 11))
    model.eval()
    with torch.no_grad():
        lg_pre = model.forward_prose(ids)
    expanded = model.expand_capacity(new_n_heads=6, new_d_ff=192)
    assert expanded.cfg.n_heads == 6
    assert expanded.cfg.d_model == 96
    assert expanded.cfg.d_sphere == 16  # invariant !
    assert expanded.cfg.d_ff == 192
    expanded.eval()
    with torch.no_grad():
        lg_post, _, drift_post = expanded.forward_logits_hidden_drift(ids)
    d_logits = float((lg_pre - lg_post).abs().max().item())
    assert d_logits < 1e-5, f"|Δlogits_0| = {d_logits:.2e} >= 1e-5"
    assert drift_post < 1e-5, f"drift sphérique post-expansion = {drift_post:.2e}"

    # Pas 1 backward : gradients strictement non nuls sur les canaux sortants/croisés nouveaux
    old_d, old_h, old_ff = 64, 4, 128
    new_h = 6
    expanded.train()
    expanded.zero_grad(set_to_none=True)
    lg_step1 = expanded.forward_prose(ids[:, :-1])
    loss1 = F.cross_entropy(lg_step1.reshape(-1, 32), ids[:, 1:].reshape(-1))
    torch.autograd.backward(loss1)

    assert expanded.head.weight.grad is not None
    assert float(expanded.head.weight.grad[:, old_d:].norm().item()) > 0.0
    for blk in expanded.blocks:
        assert isinstance(blk, BWVMFChunkBlock)
        assert blk.mem.w_o.weight.grad is not None
        assert blk.ff_down.weight.grad is not None
        assert float(blk.mem.w_o.weight.grad[:old_d, old_d:].norm().item()) > 0.0
        assert float(blk.ff_down.weight.grad[:old_d, old_ff:].norm().item()) > 0.0
        for lin in (blk.mem.w_q, blk.mem.w_k, blk.mem.w_v):
            assert lin.weight.grad is not None
            assert float(lin.weight.grad[:old_d, old_d:].norm().item()) > 0.0
        for lin in (blk.ff_gate, blk.ff_up):
            assert lin.weight.grad is not None
            assert float(lin.weight.grad[:old_ff, old_d:].norm().item()) > 0.0
        assert blk.mem.w_gates.weight.grad is not None
        assert float(blk.mem.w_gates.weight.grad[:old_h, old_d:].norm().item()) > 0.0
        assert float(blk.mem.w_gates.weight.grad[new_h : new_h + old_h, old_d:].norm().item()) > 0.0
        assert blk.mem.raw_omega.grad is not None
        assert float(blk.mem.raw_omega.grad[:old_h].norm().item()) > 0.0

    # Après 1 pas d'optimiseur, 100 % des nouvelles tranches reçoivent un gradient non nul
    opt = torch.optim.SGD(expanded.parameters(), lr=0.1)
    opt.step()
    expanded.zero_grad(set_to_none=True)
    lg_step2 = expanded.forward_prose(ids[:, :-1])
    loss2 = F.cross_entropy(lg_step2.reshape(-1, 32), ids[:, 1:].reshape(-1))
    torch.autograd.backward(loss2)
    assert expanded.emb.weight.grad is not None
    assert float(expanded.emb.weight.grad[:, old_d:].norm().item()) > 0.0
    assert expanded.raw_tau_out.grad is not None
    assert float(expanded.raw_tau_out.grad[old_h:].norm().item()) > 0.0
    for blk in expanded.blocks:
        assert isinstance(blk, BWVMFChunkBlock)
        assert blk.mem.raw_tau.grad is not None
        assert float(blk.mem.raw_tau.grad[old_h:].norm().item()) > 0.0
        assert blk.mem.raw_b_null.grad is not None
        assert float(blk.mem.raw_b_null.grad[old_h:].norm().item()) > 0.0
        assert blk.mem.raw_b_birth.grad is not None
        assert float(blk.mem.raw_b_birth.grad[old_h:].norm().item()) > 0.0
        assert blk.mem.raw_omega.grad is not None
        assert float(blk.mem.raw_omega.grad[old_h:].norm().item()) > 0.0
        assert blk.ff_gate.weight.grad is not None and blk.ff_up.weight.grad is not None
        assert float(blk.ff_gate.weight.grad[old_ff:, :].norm().item()) > 0.0
        assert float(blk.ff_up.weight.grad[old_ff:, :].norm().item()) > 0.0


def test_10_step_decode_prec_update_every_and_bf16_write_cap() -> None:
    """Vérifie `step_decode` vs `forward` avec `prec_update_every=2` et `w_assign` FP32 en BF16."""
    # 1) Parité exacte step_decode vs forward avec prec_update_every=2 (sur 4 chunks + tail)
    torch.manual_seed(100)
    cfg = BWVMFChunkConfig(
        vocab_size=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        n_slots=16,
        chunk_size=8,
        k_train=1,
        compile_chunk=False,
        prec_update_every=2,
    )
    model = BWVMFChunkLM(cfg)
    model.eval()
    ids = torch.randint(0, 32, (2, 35))
    with torch.no_grad():
        lg_fwd = model.forward_prose(ids)
        states = model.init_decode_states(2, ids.device, torch.float32)
        dec_lg: list[torch.Tensor] = []
        for t in range(ids.shape[1]):
            lg_t, _, states = model.step_decode(ids[:, t], states)
            dec_lg.append(lg_t)
        dec_all = torch.stack(dec_lg, dim=1)
        err = float((lg_fwd - dec_all).abs().max().item())
        assert err < 1e-5, f"step_decode parity (prec_update_every=2) err={err:.2e}"
        assert all(st.chunk_idx == 4 for st in states)

    # 2) Parité exacte FP32 + stockage FP32 de p_birth/w_assign en BF16 proche de _WRITE_CAP
    torch.manual_seed(101)
    bsz, n_h, t_len, m_slots, d_h, cs = 1, 2, 70, 16, 16, 32
    q0_f = F.normalize(torch.randn((bsz, n_h, t_len, d_h)), p=2.0, dim=-1)
    k0_f = F.normalize(torch.randn((bsz, n_h, t_len, d_h)), p=2.0, dim=-1)
    v0_f = F.normalize(torch.randn((bsz, n_h, t_len, d_h)), p=2.0, dim=-1)
    g0 = torch.full((bsz, n_h, t_len), 0.995, dtype=torch.float32)
    a0 = torch.sigmoid(torch.randn((bsz, n_h, t_len)) - 3.0)
    t0 = torch.tensor([8.0, 12.0])
    bn0 = torch.tensor([0.0, 0.2])
    bb0 = torch.tensor([0.8, 0.95])
    st0 = bw_vmf_chunk_init_state(bsz, n_h, m_slots, d_h, torch.device("cpu"))

    # 2a) FP32 multi-chunks (T=70 > M=16) proche de _WRITE_CAP : parité exacte < 1e-5
    qr_f, kr_f, vr_f, gr_f, ar_f, tr_f, bnr_f, bbr_f = (
        x.detach().clone().requires_grad_(True) for x in (q0_f, k0_f, v0_f, g0, a0, t0, bn0, bb0)
    )
    qc_f, kc_f, vc_f, gc_f, ac_f, tc_f, bnc_f, bbc_f = (
        x.detach().clone().requires_grad_(True) for x in (q0_f, k0_f, v0_f, g0, a0, t0, bn0, bb0)
    )
    yr_f, _ = bw_vmf_chunk_scan_ref(
        qr_f, kr_f, vr_f, gr_f, ar_f, tr_f, bnr_f, bbr_f, st0, chunk_size=cs
    )
    yc_f, _ = bw_vmf_chunk_scan(
        qc_f,
        kc_f,
        vc_f,
        gc_f,
        ac_f,
        tc_f,
        bnc_f,
        bbc_f,
        st0,
        chunk_size=cs,
        use_compile=False,
        use_kernels=True,
    )
    dy_f = torch.randn_like(yr_f)
    torch.autograd.backward((yr_f * dy_f).sum())
    torch.autograd.backward((yc_f * dy_f).sum())
    for name, xr, xc in zip(
        ("dq", "dk", "dv", "dg", "da", "dtau", "db_null", "db_birth"),
        (qr_f, kr_f, vr_f, gr_f, ar_f, tr_f, bnr_f, bbr_f),
        (qc_f, kc_f, vc_f, gc_f, ac_f, tc_f, bnc_f, bbc_f),
        strict=True,
    ):
        assert xr.grad is not None and xc.grad is not None
        diff = float((xr.grad - xc.grad).abs().max().item())
        denom = float(xr.grad.abs().max().clamp_min(1e-6).item())
        assert diff / denom < 1e-5, f"FP32 near _WRITE_CAP {name}: rel={diff / denom:.3e}"

    # 2b) BF16 multi-chunks (T=70) : p_birth et w_assign sauvegardés strictement FP32 + grads finis
    q0 = q0_f.to(torch.bfloat16)
    k0 = k0_f.to(torch.bfloat16)
    v0 = v0_f.to(torch.bfloat16)
    qr, kr, vr, gr, ar, tr, bnr, bbr = (
        x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, a0, t0, bn0, bb0)
    )
    qc, kc, vc, gc, ac, tc, bnc, bbc = (
        x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, a0, t0, bn0, bb0)
    )
    y_r, _ = bw_vmf_chunk_scan_ref(qr, kr, vr, gr, ar, tr, bnr, bbr, st0, chunk_size=cs)
    saved_info: list[tuple[tuple[int, ...], torch.dtype]] = []

    def _pack(t: torch.Tensor) -> torch.Tensor:
        saved_info.append((tuple(t.shape), t.dtype))
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
        y_c, _ = bw_vmf_chunk_scan(
            qc,
            kc,
            vc,
            gc,
            ac,
            tc,
            bnc,
            bbc,
            st0,
            chunk_size=cs,
            use_compile=False,
            use_kernels=True,
        )
    # Vérifie que p_birth (index 14 + 8) et w_assign (index 14 + 11) restent strictement FP32
    assert saved_info[14 + 8] == ((2, 2, cs), torch.float32), saved_info[14 + 8]
    assert saved_info[14 + 11] == ((2, 2, cs, m_slots), torch.float32), saved_info[14 + 11]
    dy = torch.randn_like(y_r)
    torch.autograd.backward((y_r * dy).sum())
    torch.autograd.backward((y_c * dy).sum())
    for name, xr, xc in zip(
        ("dq", "dk", "dv", "dg", "da", "dtau", "db_null", "db_birth"),
        (qr, kr, vr, gr, ar, tr, bnr, bbr),
        (qc, kc, vc, gc, ac, tc, bnc, bbc),
        strict=True,
    ):
        assert xr.grad is not None and xc.grad is not None
        assert torch.isfinite(xc.grad).all(), f"grad non fini {name}"

    # 2c) BF16 chunk 0 (T=32, sans swap d'argsort inter-chunks BF16 vs FP32) : parité < 3.5e-2
    qr1, kr1, vr1, gr1, ar1, tr1, bnr1, bbr1 = (
        x.detach().clone().requires_grad_(True)
        for x in (
            q0[:, :, :cs],
            k0[:, :, :cs],
            v0[:, :, :cs],
            g0[:, :, :cs],
            a0[:, :, :cs],
            t0,
            bn0,
            bb0,
        )
    )
    qc1, kc1, vc1, gc1, ac1, tc1, bnc1, bbc1 = (
        x.detach().clone().requires_grad_(True)
        for x in (
            q0[:, :, :cs],
            k0[:, :, :cs],
            v0[:, :, :cs],
            g0[:, :, :cs],
            a0[:, :, :cs],
            t0,
            bn0,
            bb0,
        )
    )
    yr1, sr1 = bw_vmf_chunk_scan_ref(qr1, kr1, vr1, gr1, ar1, tr1, bnr1, bbr1, st0, chunk_size=cs)
    yc1, sc1 = bw_vmf_chunk_scan(
        qc1,
        kc1,
        vc1,
        gc1,
        ac1,
        tc1,
        bnc1,
        bbc1,
        st0,
        chunk_size=cs,
        use_compile=False,
        use_kernels=True,
    )
    dy1 = torch.randn_like(yr1)
    dk1 = torch.randn_like(sr1.keys) * 0.1
    dv1 = torch.randn_like(sr1.values) * 0.1
    torch.autograd.backward((yr1 * dy1).sum() + (sr1.keys * dk1).sum() + (sr1.values * dv1).sum())
    torch.autograd.backward((yc1 * dy1).sum() + (sc1.keys * dk1).sum() + (sc1.values * dv1).sum())
    for name, xr, xc in zip(
        ("dq", "dk", "dv", "dg", "da", "dtau", "db_null", "db_birth"),
        (qr1, kr1, vr1, gr1, ar1, tr1, bnr1, bbr1),
        (qc1, kc1, vc1, gc1, ac1, tc1, bnc1, bbc1),
        strict=True,
    ):
        assert xr.grad is not None and xc.grad is not None
        assert torch.isfinite(xc.grad).all(), f"grad non fini {name}"
        diff = float((xr.grad.float() - xc.grad.float()).abs().max().item())
        denom = float(xr.grad.float().abs().max().clamp_min(1e-6).item())
        assert diff / denom < 3.5e-2, f"BF16 chunk0 near _WRITE_CAP {name}: rel={diff / denom:.3e}"


def test_11_graph_lease_cache_and_expand_capacity_clears_cache() -> None:
    """Vérifie le bail weakref `_GraphLease`, le repli CPU bit-exact et la purge à `expand_capacity`."""
    # 1) Cycle de vie weakref du bail _GraphLease
    lease = _GraphLease()
    ref: weakref.ReferenceType[_GraphLease] = weakref.ref(lease)
    assert ref() is lease
    del lease
    gc.collect()
    assert ref() is None

    # 2) Repli CPU avec graph_cache fourni : bit-exact vs ref et cache laissé vide
    torch.manual_seed(110)
    bsz, n_h, t_len, m_slots, d_h, cs = 1, 2, 128, 16, 16, 64
    q0 = F.normalize(torch.randn((bsz, n_h, t_len, d_h)), p=2.0, dim=-1)
    k0 = F.normalize(torch.randn((bsz, n_h, t_len, d_h)), p=2.0, dim=-1)
    v0 = F.normalize(torch.randn((bsz, n_h, t_len, d_h)), p=2.0, dim=-1)
    g0 = torch.sigmoid(torch.randn((bsz, n_h, t_len)) + 1.0)
    a0 = torch.sigmoid(torch.randn((bsz, n_h, t_len)) - 3.0)
    t0 = torch.tensor([8.0, 12.0])
    bn0 = torch.tensor([0.0, 0.2])
    bb0 = torch.tensor([0.5, 0.8])
    st0 = bw_vmf_chunk_init_state(bsz, n_h, m_slots, d_h, torch.device("cpu"))
    cache: dict[_GraphKey, _ChunkScanGraphRunner] = {}

    qr, kr, vr, gr, ar, tr, bnr, bbr = (
        x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, a0, t0, bn0, bb0)
    )
    qc, kc, vc, gc_t, ac, tc, bnc, bbc = (
        x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, a0, t0, bn0, bb0)
    )
    y_r, sf_r = bw_vmf_chunk_scan_ref(qr, kr, vr, gr, ar, tr, bnr, bbr, st0, chunk_size=cs)
    y_c, sf_c = bw_vmf_chunk_scan(
        qc,
        kc,
        vc,
        gc_t,
        ac,
        tc,
        bnc,
        bbc,
        st0,
        chunk_size=cs,
        use_compile=True,
        use_kernels=True,
        graph_cache=cache,
    )
    assert cache == {}
    assert float((y_r - y_c).abs().max().item()) < 1e-6
    assert float((sf_r.keys - sf_c.keys).abs().max().item()) < 1e-6
    dy = torch.randn_like(y_r)
    torch.autograd.backward((y_r * dy).sum())
    torch.autograd.backward((y_c * dy).sum())
    for xr, xc in zip(
        (qr, kr, vr, gr, ar, tr, bnr, bbr),
        (qc, kc, vc, gc_t, ac, tc, bnc, bbc),
        strict=True,
    ):
        assert xr.grad is not None and xc.grad is not None
        assert float((xr.grad - xc.grad).abs().max().item()) < 1e-4

    # 3) expand_capacity vide bien _graph_cache sur chaque bloc de l'ancien modèle
    cfg = BWVMFChunkConfig(
        vocab_size=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        n_slots=16,
        chunk_size=8,
        compile_chunk=False,
    )
    model = BWVMFChunkLM(cfg)
    dummy_key: _GraphKey = (4, 2, 64, 64, 64, 1, 16, torch.float32)
    sentinel = object()
    for blk in model.blocks:
        assert isinstance(blk, BWVMFChunkBlock)
        blk.mem._graph_cache[dummy_key] = sentinel  # type: ignore[assignment]
        assert len(blk.mem._graph_cache) == 1
    expanded = model.expand_capacity(new_n_heads=6, new_d_ff=192)
    for blk in model.blocks:
        assert isinstance(blk, BWVMFChunkBlock)
        assert len(blk.mem._graph_cache) == 0
    for blk in expanded.blocks:
        assert isinstance(blk, BWVMFChunkBlock)
        assert len(blk.mem._graph_cache) == 0


def test_12_needle_retention_and_klein_ff_bound() -> None:
    """Vérifie C2 (rétention Needle sur 16 chunks `T=1024`) et C1 (borne Klein `rms <= 1.0` sur `ff_down`)."""
    # 1) Rétention Needle sur 16 chunks (T=1024, B=64, M=64, d_h=64)
    gen = torch.Generator().manual_seed(120)
    bsz, n_h, cs, m_slots, d_h = 1, 1, 64, 64, 64
    n_chunks = 16
    t_len = n_chunks * cs
    # Base orthonormale pour garantir l'orthogonalité du Needle face aux motifs familiers
    q_orth, _ = torch.linalg.qr(torch.randn((d_h, d_h), generator=gen))
    k_needle = q_orth[0]
    v_needle = F.normalize(torch.randn((d_h,), generator=gen), p=2.0, dim=-1)
    # 32 motifs familiers orthogonaux au Needle (répétés sur les chunks 1..15)
    fam_k = q_orth[1:33]
    fam_v = F.normalize(torch.randn((32, d_h), generator=gen), p=2.0, dim=-1)

    idx_c0 = torch.randint(0, 32, (cs,), generator=gen)
    k_seq = fam_k[idx_c0].clone()
    v_seq = fam_v[idx_c0].clone()
    # Placé en fin de chunk 0 (évite le mélange local des 63 premiers tokens inédits d'un chunk 0 vierge)
    k_seq[cs - 1] = k_needle
    v_seq[cs - 1] = v_needle
    k_chunks = [k_seq]
    v_chunks = [v_seq]
    for _ in range(1, n_chunks):
        idx_ci = torch.randint(0, 32, (cs,), generator=gen)
        k_chunks.append(fam_k[idx_ci])
        v_chunks.append(fam_v[idx_ci])

    k_all = torch.cat(k_chunks, dim=0).view(bsz, n_h, t_len, d_h)
    v_all = torch.cat(v_chunks, dim=0).view(bsz, n_h, t_len, d_h)
    g_all = torch.full((bsz, n_h, t_len), 0.9)
    a_all = torch.full((bsz, n_h, t_len), 1e-4)
    tau = torch.tensor([12.0])
    b_null = torch.tensor([0.0])
    b_birth = torch.tensor([0.0])
    st0 = bw_vmf_chunk_init_state(bsz, n_h, m_slots, d_h, torch.device("cpu"))

    with torch.no_grad():
        _, st_fin = bw_vmf_chunk_scan(
            k_all,
            k_all,
            v_all,
            g_all,
            a_all,
            tau,
            b_null,
            b_birth,
            st0,
            chunk_size=cs,
            kappa=8.0,
            use_compile=False,
            use_kernels=True,
        )
        active = st_fin.counts[0, 0] > 0.0
        key_cos = F.cosine_similarity(st_fin.keys[0, 0][active], k_needle.unsqueeze(0), dim=-1)
        best_key_cos = float(key_cos.max().item())
        assert best_key_cos > 0.85, f"Cosinus clé Needle trop faible : {best_key_cos:.4f}"

        q_probe = k_needle.view(bsz, n_h, 1, d_h)
        y_probe, _ = bw_vmf_chunk_scan(
            q_probe,
            q_probe,
            v_needle.view(bsz, n_h, 1, d_h),
            torch.zeros((bsz, n_h, 1)),
            torch.zeros((bsz, n_h, 1)),
            tau,
            b_null,
            b_birth,
            st_fin,
            chunk_size=cs,
            kappa=8.0,
            use_compile=False,
            use_kernels=True,
        )
        val_cos = float(
            F.cosine_similarity(y_probe[0, 0, 0:1], v_needle.unsqueeze(0), dim=-1).item()
        )
        assert val_cos > 0.75, f"Cosinus valeur Needle rappelée trop faible : {val_cos:.4f}"

    # 2) Borne Klein radiale sur l'entrée de ff_down même avec ff_gate / ff_up gonflés x50
    torch.manual_seed(121)
    cfg = BWVMFChunkConfig(
        vocab_size=32,
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        n_slots=16,
        chunk_size=8,
        compile_chunk=False,
    )
    blk = BWVMFChunkBlock(cfg)
    with torch.no_grad():
        blk.ff_gate.weight.mul_(50.0)
        blk.ff_up.weight.mul_(50.0)
    captured: list[torch.Tensor] = []

    def _hook(_mod: torch.nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
        captured.append(inp[0].detach())

    handle = blk.ff_down.register_forward_pre_hook(_hook)
    try:
        st_in = F.normalize(torch.randn((2, 16, 4, 16)), p=2.0, dim=-1)
        with torch.no_grad():
            _ = blk(st_in, x0=st_in)
    finally:
        handle.remove()
    assert len(captured) == 1
    rms_per_tok = captured[0].float().pow(2).mean(dim=-1).sqrt()
    max_rms = float(rms_per_tok.max().item())
    assert max_rms <= 1.0, f"Borne Klein violée sur ff_down : max_rms={max_rms:.6f}"


def test_step_decode_parity_loxo_rel() -> None:
    """Gate N0 #3 : parité exacte `forward` vs `step_decode` sur `T=192` (3 blocs `B=64`, `raw_omega != 0`)."""
    torch.manual_seed(130)
    cfg = BWVMFChunkConfig(
        vocab_size=32,
        d_model=128,
        n_layers=2,
        n_heads=2,
        d_ff=256,
        n_slots=64,
        chunk_size=64,
        k_train=1,
        compile_chunk=False,
    )
    model = BWVMFChunkLM(cfg)
    with torch.no_grad():
        for idx_blk, blk in enumerate(model.blocks):
            assert isinstance(blk, BWVMFChunkBlock)
            blk.mem.raw_omega.copy_(torch.tensor([-1.2 + 0.3 * idx_blk, 0.9 - 0.2 * idx_blk]))
    model.eval()
    ids = torch.randint(0, 32, (1, 192))
    with torch.no_grad():
        x0 = st = model._init_state(ids)
        logits_fwd, st_fwd = model._iter_blocks(st, x0)
        lg_fwd = model._readout_logits(logits_fwd)

        dec_states = model.init_decode_states(1, ids.device, torch.float32)
        dec_lgs: list[torch.Tensor] = []
        for t in range(ids.shape[1]):
            lg_t, _, dec_states = model.step_decode(ids[:, t], dec_states)
            dec_lgs.append(lg_t)
        lg_dec = torch.stack(dec_lgs, dim=1)
        err_lg = float((lg_fwd - lg_dec).abs().max().item())
        assert err_lg < 1e-5, f"step_decode loxo_rel logits err={err_lg:.2e}"
        for st_f, st_d in zip(st_fwd, dec_states, strict=True):
            err_k = float((st_f.keys - st_d.keys).abs().max().item())
            assert err_k < 1e-5, f"step_decode loxo_rel K_mem err={err_k:.2e}"


def test_init_calibration_chunk0_and_match() -> None:
    """Gate N0 #4 : calibration `b_birth=0.0, d_h=64, tau=8` sur Chunk 0 (64 ortho) et match `K_eff=64`."""
    d_h, b_len, m_slots = 64, 64, 64
    tau = 8.0
    b_birth = 0.0
    g_val = torch.sigmoid(torch.tensor(2.0)).item()

    # 1) Chunk 0 (c_prev = 0) sur 64 clés orthogonales : sum(p_birth) dans [20, 45]
    tril = torch.ones((b_len, b_len), dtype=torch.bool).tril(diagonal=-1)
    g_det = torch.full((1, b_len), g_val)
    k_eff_c0 = g_det.cumsum(dim=-1) - g_det
    l_mem_c0 = torch.full((1, b_len, m_slots), _NEG_INF)
    l_loc_c0 = torch.where(tril, torch.log(g_det).unsqueeze(1), _NEG_INF)
    l_birth_c0 = (
        torch.log(k_eff_c0 + 1.0).unsqueeze(-1) + (tau * tau) / (2.0 * float(d_h)) + b_birth
    )
    p_birth_c0 = torch.softmax(torch.cat((l_mem_c0, l_loc_c0, l_birth_c0), dim=-1), dim=-1)[..., -1]
    expected_slots = float(p_birth_c0.sum().item())
    assert 20.0 <= expected_slots <= 45.0, f"Effondrement/thrashing Chunk 0 : {expected_slots:.2f}"

    # 2) K_eff = 64 avec match s = 0.85 : p_birth < 0.20
    s_mem = torch.zeros((1, 1, m_slots))
    s_mem[0, 0, 0] = 0.85
    c_full = torch.full((1, m_slots), 20.0)
    pres_raw = -torch.expm1(-c_full)
    l_mem_m = torch.log(pres_raw).unsqueeze(1) + tau * s_mem
    k_eff_m = pres_raw.sum(dim=-1, keepdim=True).unsqueeze(-1)
    l_birth_m = torch.log(k_eff_m + 1.0) + (tau * tau) / (2.0 * float(d_h)) + b_birth
    p_birth_m = float(
        torch.softmax(torch.cat((l_mem_m, l_birth_m), dim=-1), dim=-1)[0, 0, -1].item()
    )
    assert p_birth_m < 0.20, f"Thrashing sur match s=0.85 : p_birth={p_birth_m:.4f}"


def test_layer_analytic_backward_parity_with_dg_omega() -> None:
    """Parité backward analytique complète de `BWVMFChunkLayer` incluant `dg_omega` (< 1e-4)."""
    torch.manual_seed(140)
    bsz, seq_len, d_model, n_heads, n_slots, cs = 2, 20, 64, 4, 16, 8
    layer_a = BWVMFChunkLayer(
        d_model, n_heads, n_slots=n_slots, chunk_size=cs, compile_chunk=False, use_kernels=True
    )
    with torch.no_grad():
        layer_a.raw_omega.copy_(torch.linspace(-0.8, 0.8, n_heads))
    x_in = torch.randn((bsz, seq_len, d_model))
    dy = torch.randn((bsz, seq_len, d_model))

    # Backward analytique via BWVMFChunkLayer
    xa = x_in.detach().clone().requires_grad_(True)
    ya, _ = layer_a.forward_with_state(xa)
    torch.autograd.backward((ya * dy).sum())

    # Backward de référence via bw_vmf_chunk_scan_ref sur les mêmes poids
    layer_r = BWVMFChunkLayer(
        d_model, n_heads, n_slots=n_slots, chunk_size=cs, compile_chunk=False, use_kernels=False
    )
    layer_r.load_state_dict(layer_a.state_dict())
    xr = x_in.detach().clone().requires_grad_(True)
    qr, kr, vr, gr, ar = layer_r._project_inputs(xr)
    st0 = bw_vmf_chunk_init_state(bsz, n_heads, n_slots, d_model // n_heads, xr.device)
    yr_h, _ = bw_vmf_chunk_scan_ref(
        qr,
        kr,
        vr,
        gr,
        ar,
        layer_r.tau_values(),
        layer_r.b_null_values(),
        layer_r.b_birth_values(),
        st0,
        chunk_size=cs,
        kappa=layer_r.kappa,
        g_omega=layer_r.g_omega_values(),
        phi_rot=layer_r.phi_rot,
    )
    yr = layer_r.w_o(yr_h.transpose(1, 2).contiguous().reshape(bsz, seq_len, d_model))
    assert float((ya.detach() - yr.detach()).abs().max().item()) < 1e-6
    torch.autograd.backward((yr * dy).sum())

    assert xa.grad is not None and xr.grad is not None
    assert float((xa.grad - xr.grad).abs().max().item()) < 1e-4
    for (na, pa), (nr, pr) in zip(
        layer_a.named_parameters(), layer_r.named_parameters(), strict=True
    ):
        assert na == nr
        assert pa.grad is not None and pr.grad is not None, f"grad manquant sur {na}"
        err = float((pa.grad - pr.grad).abs().max().item())
        assert err < 1e-4, f"layer backward parity {na}: err={err:.3e}"
    assert layer_a.raw_omega.grad is not None
    assert float(layer_a.raw_omega.grad.abs().max().item()) > 0.0


def test_no_intra_chunk_self_eviction() -> None:
    """Blocker #1 : en Chunk 0 (`c_prev==0`), 3 fusions `p_loc` accumulent `c_new > 2.0`, 0 fuite."""
    from oracle.bw_vmf_chunk import _bw_vmf_chunk_core

    bh, b_len, m_slots, d_h = 1, 4, 8, 16
    q_orth, _ = torch.linalg.qr(torch.eye(d_h, dtype=torch.float32))
    k_same = q_orth[0].view(1, 1, d_h).expand(bh, b_len, d_h).clone()
    v_dist = q_orth[:b_len].view(bh, b_len, d_h).clone()
    g_c = torch.full((bh, b_len), 0.9, dtype=torch.float32)
    a_zero = torch.zeros((bh, b_len), dtype=torch.float32)
    tau = torch.full((bh,), 16.0)
    b_null = torch.zeros((bh,))
    b_birth = torch.zeros((bh,))

    # 1) Chunk 0 (c_prev == 0) : naissance à t=0 + 3 fusions p_loc -> c_new > 2.0 & fondateur préservé
    st0 = bw_vmf_chunk_init_state(1, bh, m_slots, d_h, torch.device("cpu"))
    _, _, v_new, c_new, _ = _bw_vmf_chunk_core(
        k_same,
        k_same,
        v_dist,
        g_c,
        a_zero,
        st0.keys.reshape(bh, m_slots, d_h),
        st0.values.reshape(bh, m_slots, d_h),
        st0.whitener.reshape(bh, d_h, d_h),
        st0.counts.reshape(bh, m_slots),
        tau,
        b_null,
        b_birth,
        8.0,
    )
    born_slot = int(c_new[0].argmax().item())
    c_born = float(c_new[0, born_slot].item())
    assert c_born > 2.0, f"Effondrement c_new <= 1.0 détecté : c_new={c_born:.4f}"
    # Le poids du token fondateur (v_dist[0, 0]) doit être préservé (> 0.15 vs ~0.007 sous auto-éviction)
    founder_dot = float((v_new[0, born_slot] * v_dist[0, 0]).sum().item())
    assert founder_dot > 0.15, f"Token fondateur auto-évincé : dot={founder_dot:.4f}"

    # 2) Zéro fuite d'éviction sur les slots intacts (alpha == 0 -> beta_old[m'] == 1.0 exact)
    c_prev_mix = torch.zeros((bh, m_slots), dtype=torch.float32)
    c_prev_mix[0, 5] = 5.0
    k_prev_mix = torch.zeros((bh, m_slots, d_h), dtype=torch.float32)
    k_prev_mix[0, 5] = q_orth[6]  # orthogonal à k_same
    v_prev_mix = torch.zeros((bh, m_slots, d_h), dtype=torch.float32)
    v_prev_mix[0, 5] = q_orth[7]
    _, _, _, c_after, _ = _bw_vmf_chunk_core(
        k_same,
        k_same,
        v_dist,
        g_c,
        a_zero,
        k_prev_mix,
        v_prev_mix,
        st0.whitener.reshape(bh, d_h, d_h),
        c_prev_mix,
        tau,
        b_null,
        b_birth,
        8.0,
    )
    assert float(c_after[0, 5].item()) >= 5.0, (
        f"Éviction croisée parasite sur slot intact 5 : {c_after[0, 5].item():.6f}"
    )

    # Vérifie directement beta_old[m'] == 1.0 quand tous les tokens naissent/fusionnent sur le slot 0
    w_assign_s0 = torch.zeros((bh, b_len, m_slots), dtype=torch.float32)
    w_assign_s0[:, :, 0] = 1.0
    p_birth_s0 = torch.tensor([[0.95, 0.05, 0.05, 0.05]], dtype=torch.float32)
    slot_idx_s0 = torch.zeros((bh, b_len), dtype=torch.int64)
    _, _, _, _, post_ctx = _bw_vmf_chunk_post_assign(
        k_same,
        v_dist,
        g_c,
        a_zero,
        p_birth_s0,
        w_assign_s0,
        slot_idx_s0,
        k_prev_mix,
        v_prev_mix,
        st0.sigma.reshape(bh, d_h, d_h),
        c_prev_mix,
        torch.eye(d_h, dtype=torch.float32),
        8.0,
    )
    beta_old = post_ctx[1]
    assert math.isclose(float(beta_old[0, 5].item()), 1.0, abs_tol=1e-6), (
        f"beta_old[5] != 1.0 : {beta_old[0, 5].item():.6f}"
    )
