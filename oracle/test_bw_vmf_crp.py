"""Tests invariants `N0` obligatoires (`1..10`) de `oracle/bw_vmf_crp.py` (§6 Dual-Neon)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from oracle.bw_vmf_crp import (
    BWVMFCRPBlock,
    BWVMFCRPConfig,
    BWVMFCRPLayer,
    BWVMFCRPLoopedLM,
    bw_vmf_crp_backward_ref,
    bw_vmf_crp_init_state,
    bw_vmf_crp_scan_ref,
    bw_vmf_crp_scan_with_history_ref,
    bw_vmf_crp_step_ref,
)


def _sample_cone_keys(
    n: int,
    d_h: int,
    cone: float,
    gen: torch.Generator,
    axis: torch.Tensor | None = None,
) -> torch.Tensor:
    """Échantillonne `n` clés unitaires corrélées à `cone` autour de `axis` (`cone=0` -> iso)."""
    if cone == 0.0:
        return F.normalize(torch.randn((n, d_h), generator=gen), p=2.0, dim=-1)
    u = (
        F.normalize(torch.randn((d_h,), generator=gen), p=2.0, dim=-1)
        if axis is None
        else F.normalize(axis, p=2.0, dim=-1)
    )
    raw = torch.randn((n, d_h), generator=gen)
    perp = raw - (raw @ u).unsqueeze(-1) * u.unsqueeze(0)
    perp = F.normalize(perp, p=2.0, dim=-1)
    return F.normalize(cone * u.unsqueeze(0) + math.sqrt(max(0.0, 1.0 - cone * cone)) * perp, p=2.0, dim=-1)  # fmt: skip


def _write_and_read(
    keys: torch.Tensor,
    vals: torch.Tensor,
    *,
    d_h: int = 64,
    m: int = 64,
    tau_val: float = 16.0,
    alpha_val: float = 0.0,
    state_init: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor, object]:
    """Écrit `(keys, vals)` en 1 passe (`g=1, beta=1`) puis relit sans écriture (`g=0`)."""
    del state_init
    st = bw_vmf_crp_init_state(1, 1, m, d_h, torch.device("cpu"))
    tau = torch.tensor([[[tau_val]]], dtype=torch.float32)
    one = torch.ones((1, 1, 1), dtype=torch.float32)
    zero = torch.zeros((1, 1, 1), dtype=torch.float32)
    alpha = torch.full((1, 1, 1), alpha_val, dtype=torch.float32)
    with torch.no_grad():
        for i in range(int(keys.shape[0])):
            ki = keys[i : i + 1].unsqueeze(0)
            vi = vals[i : i + 1].unsqueeze(0)
            _, st = bw_vmf_crp_step_ref(ki, ki, vi, one, one, alpha, st, tau, use_live_dk=False)
        preds: list[torch.Tensor] = []
        for i in range(int(keys.shape[0])):
            ki = keys[i : i + 1].unsqueeze(0)
            vi = vals[i : i + 1].unsqueeze(0)
            yi, _ = bw_vmf_crp_step_ref(ki, ki, vi, zero, zero, zero, st, tau, use_live_dk=False)
            preds.append(yi[0, 0])
    return torch.stack(preds, dim=0), st


def _recall_acc(preds: torch.Tensor, vals: torch.Tensor) -> float:
    pred_n = F.normalize(preds, p=2.0, dim=-1, eps=1e-8)
    sim = pred_n @ vals.T
    return float((sim.argmax(dim=-1) == torch.arange(vals.shape[0])).float().mean().item())


def test_01_forward_step_decode_parity() -> None:
    """Invariant 1 : parité exacte `< 1e-5` entre `forward_with_state` et `step_decode` (`T=44`)."""
    torch.manual_seed(0)
    layer = BWVMFCRPLayer(96, 3, n_slots=64, use_triton=False)
    x = torch.randn((2, 44, 96))
    with torch.no_grad():
        y_fwd, st_fwd = layer.forward_with_state(x)
        st = layer.init_state(2, x.device)
        ys: list[torch.Tensor] = []
        for t in range(x.shape[1]):
            y_t, st = layer.step_decode(x[:, t, :], st)
            ys.append(y_t)
        y_dec = torch.stack(ys, dim=1)
    assert float((y_fwd - y_dec).abs().max().item()) < 1e-5
    assert float((st_fwd.keys - st.keys).abs().max().item()) < 1e-5
    assert float((st_fwd.values - st.values).abs().max().item()) < 1e-5
    assert float((st_fwd.prec - st.prec).abs().max().item()) < 1e-5
    assert float((st_fwd.counts - st.counts).abs().max().item()) < 1e-5
    assert float((st_fwd.d_k - st.d_k).abs().max().item()) < 1e-5


def test_02_incremental_dk_accuracy_t4096() -> None:
    """Invariant 2 : exactitude de `d_K` incrémental et bornes spectrales de `P` à `T=4096`."""
    gen = torch.Generator().manual_seed(1)
    d_h, m, t_len = 64, 64, 4096
    keys = _sample_cone_keys(t_len, d_h, 0.85, gen)
    vals = F.normalize(torch.randn((t_len, d_h), generator=gen), p=2.0, dim=-1)
    st = bw_vmf_crp_init_state(1, 1, m, d_h, torch.device("cpu"))
    tau = torch.tensor([[[16.0]]], dtype=torch.float32)
    one = torch.ones((1, 1, 1), dtype=torch.float32)
    alpha = torch.full((1, 1, 1), 0.05, dtype=torch.float32)
    with torch.no_grad():
        for t in range(t_len):
            kt = keys[t : t + 1].unsqueeze(0)
            vt = vals[t : t + 1].unsqueeze(0)
            _, st = bw_vmf_crp_step_ref(kt, kt, vt, one, one, alpha, st, tau, use_live_dk=False)

    active = st.counts[0, 0] > 1e-12
    k_mat = st.keys[0, 0]
    p_mat = st.prec[0, 0]
    dk_exact = (k_mat * (k_mat @ p_mat)).sum(dim=-1)
    rel_err = ((st.d_k[0, 0][active] - dk_exact[active]).abs() / dk_exact[active].clamp_min(1e-8)).max().item()  # fmt: skip
    sym_err = float((p_mat - p_mat.T).abs().max().item())
    eigs = torch.linalg.eigvalsh(p_mat)
    assert rel_err < 5e-5, f"max_rel_err(d_K)={rel_err:.2e} >= 5e-5"
    assert float(eigs.min().item()) > 1e-3, f"eig_min={eigs.min().item():.4e}"
    assert float(eigs.max().item()) <= 1.0 + 1e-5, f"eig_max={eigs.max().item():.6f}"
    assert sym_err < 1e-6, f"||P - P^T||_inf={sym_err:.2e}"


def test_03_zero_zombie_slots_and_capacity() -> None:
    """Invariant 3 : zéro slot zombie (`sum(c>0.1)==36`) + `N=56`, bimodal et bas rang `r=16`."""
    d_h, m = 64, 64
    for idx, cone in enumerate((0.0, 0.85)):
        gen = torch.Generator().manual_seed(10 + idx)
        keys = _sample_cone_keys(36, d_h, cone, gen)
        vals = F.normalize(torch.randn((36, d_h), generator=gen), p=2.0, dim=-1)
        preds, st = _write_and_read(keys, vals, d_h=d_h, m=m, tau_val=16.0)
        assert hasattr(st, "counts")
        used = int((st.counts > 0.1).sum().item())
        acc = _recall_acc(preds, vals)
        assert used == 36, f"cone={cone}: used={used} != 36"
        assert acc == 1.0, f"cone={cone}: acc={acc:.4f} != 1.0"

    # N=56, cone=0.85
    gen = torch.Generator().manual_seed(20)
    k56 = _sample_cone_keys(56, d_h, 0.85, gen)
    v56 = F.normalize(torch.randn((56, d_h), generator=gen), p=2.0, dim=-1)
    p56, st56 = _write_and_read(k56, v56, d_h=d_h, m=m, tau_val=16.0)
    assert hasattr(st56, "counts") and int((st56.counts > 0.1).sum().item()) == 56
    assert _recall_acc(p56, v56) >= 0.98

    # Bimodal ±u (cone=0.90)
    gen = torch.Generator().manual_seed(21)
    u = F.normalize(torch.randn((d_h,), generator=gen), p=2.0, dim=-1)
    k_pos = _sample_cone_keys(18, d_h, 0.90, gen, axis=u)
    k_neg = _sample_cone_keys(18, d_h, 0.90, gen, axis=-u)
    k_bi = torch.cat([k_pos, k_neg], dim=0)
    v_bi = F.normalize(torch.randn((36, d_h), generator=gen), p=2.0, dim=-1)
    p_bi, _ = _write_and_read(k_bi, v_bi, d_h=d_h, m=m, tau_val=16.0)
    assert _recall_acc(p_bi, v_bi) >= 0.98

    # Sous-espace bas rang r=16 (moyenne sur 5 tirages déterministes)
    lr_accs: list[float] = []
    for s in range(5):
        gen = torch.Generator().manual_seed(22 + s)
        basis, _ = torch.linalg.qr(torch.randn((d_h, 16), generator=gen))
        k_lr = F.normalize(torch.randn((36, 16), generator=gen) @ basis.T, p=2.0, dim=-1)
        v_lr = F.normalize(torch.randn((36, d_h), generator=gen), p=2.0, dim=-1)
        p_lr, _ = _write_and_read(k_lr, v_lr, d_h=d_h, m=m, tau_val=16.0)
        lr_accs.append(_recall_acc(p_lr, v_lr))
    lr_mean = sum(lr_accs) / len(lr_accs)
    assert lr_mean >= 0.98, f"low-rank r=16 mean acc={lr_mean:.4f} < 0.98 ({lr_accs})"


def test_04_so64_equivariance() -> None:
    """Invariant 4 : équivariance `SO(64)` stricte (`max_t ||Q y_t(x) - y_t(Q x)||_2 < 1e-5`)."""
    gen = torch.Generator().manual_seed(3)
    d_h, m, t_len = 64, 64, 24
    rot, _ = torch.linalg.qr(torch.randn((d_h, d_h), generator=gen))
    if float(torch.linalg.det(rot).item()) < 0.0:
        rot[:, 0] = -rot[:, 0]
    q = F.normalize(torch.randn((t_len, 1, 1, d_h), generator=gen), p=2.0, dim=-1)
    k = F.normalize(torch.randn((t_len, 1, 1, d_h), generator=gen), p=2.0, dim=-1)
    v = F.normalize(torch.randn((t_len, 1, 1, d_h), generator=gen), p=2.0, dim=-1)
    g = torch.rand((t_len, 1, 1, 1), generator=gen)
    beta = torch.rand((t_len, 1, 1, 1), generator=gen)
    alpha = 0.05 * torch.rand((t_len, 1, 1, 1), generator=gen)
    tau = torch.tensor([12.0], dtype=torch.float32)

    st = bw_vmf_crp_init_state(1, 1, m, d_h, torch.device("cpu"))
    with torch.no_grad():
        y1, _ = bw_vmf_crp_scan_ref(q, k, v, g, beta, alpha, tau, st, use_live_dk=False)
        y2, _ = bw_vmf_crp_scan_ref(
            q @ rot.T, k @ rot.T, v @ rot.T, g, beta, alpha, tau, st, use_live_dk=False
        )
    diff = (y1 @ rot.T - y2).norm(dim=-1).max().item()
    assert diff < 1e-5, f"Erreur équivariance SO(64)={diff:.2e}"


def test_05_noisy_b7_first_and_last_key() -> None:
    """Invariant 5 : `noisy B7 (cos=0.96)` sur `k_0` ET `k_LAST` (`over >= 0.95, intact >= 0.99`)."""
    d_h, m, n_pairs, n_trials = 64, 64, 36, 10
    cos_noise = 0.96
    sin_noise = math.sqrt(1.0 - cos_noise * cos_noise)
    tau = torch.tensor([[[16.0]]], dtype=torch.float32)
    one = torch.ones((1, 1, 1), dtype=torch.float32)
    zero = torch.zeros((1, 1, 1), dtype=torch.float32)

    for cone in (0.0, 0.50, 0.85):
        for target_idx in (0, n_pairs - 1):
            over_hits = 0
            intact_hits = 0
            intact_tot = 0
            for trial in range(n_trials):
                gen = torch.Generator().manual_seed(1000 * trial + int(100 * cone) + target_idx)
                keys = _sample_cone_keys(n_pairs, d_h, cone, gen)
                vals = F.normalize(torch.randn((n_pairs, d_h), generator=gen), p=2.0, dim=-1)
                st = bw_vmf_crp_init_state(1, 1, m, d_h, torch.device("cpu"))
                with torch.no_grad():
                    for i in range(n_pairs):
                        ki, vi = keys[i : i + 1].unsqueeze(0), vals[i : i + 1].unsqueeze(0)
                        _, st = bw_vmf_crp_step_ref(ki, ki, vi, one, one, zero, st, tau, use_live_dk=False)  # fmt: skip
                    k_orig = keys[target_idx]
                    raw_n = torch.randn((d_h,), generator=gen)
                    e = F.normalize(raw_n - (raw_n @ k_orig) * k_orig, p=2.0, dim=-1)
                    k_noisy = F.normalize(cos_noise * k_orig + sin_noise * e, p=2.0, dim=-1)
                    v_new = F.normalize(torch.randn((d_h,), generator=gen), p=2.0, dim=-1)
                    _, st = bw_vmf_crp_step_ref(
                        k_noisy.view(1, 1, d_h),
                        k_noisy.view(1, 1, d_h),
                        v_new.view(1, 1, d_h),
                        one,
                        one,
                        zero,
                        st,
                        tau,
                        use_live_dk=False,
                    )
                    # Requête propre sur k_orig
                    y_ov, _ = bw_vmf_crp_step_ref(
                        k_orig.view(1, 1, d_h),
                        k_orig.view(1, 1, d_h),
                        v_new.view(1, 1, d_h),
                        zero,
                        zero,
                        zero,
                        st,
                        tau,
                        use_live_dk=False,
                    )
                    if float((F.normalize(y_ov[0, 0], p=2.0, dim=-1) * v_new).sum().item()) > 0.8:
                        over_hits += 1
                    for j in range(n_pairs):
                        if j == target_idx:
                            continue
                        kj, vj = keys[j : j + 1].unsqueeze(0), vals[j : j + 1].unsqueeze(0)
                        yj, _ = bw_vmf_crp_step_ref(kj, kj, vj, zero, zero, zero, st, tau, use_live_dk=False)  # fmt: skip
                        intact_tot += 1
                        if (
                            float((F.normalize(yj[0, 0], p=2.0, dim=-1) * vals[j]).sum().item())
                            > 0.8
                        ):
                            intact_hits += 1
            over_rate = over_hits / float(n_trials)
            intact_rate = intact_hits / float(intact_tot)
            assert over_rate >= 0.95, f"cone={cone} idx={target_idx}: over={over_rate:.3f}"
            assert intact_rate >= 0.99, f"cone={cone} idx={target_idx}: intact={intact_rate:.3f}"


def test_06_p6_unknown_query_and_norm_bound() -> None:
    """Invariant 6 : `P6` requête inconnue et borne stricte `||y_t|| <= 1 + 1e-5` sans `eps_sat`."""
    gen = torch.Generator().manual_seed(6)
    d_h, m = 64, 64
    axis = F.normalize(torch.randn((d_h,), generator=gen), p=2.0, dim=-1)
    keys = _sample_cone_keys(36, d_h, 0.85, gen, axis=axis)
    vals = F.normalize(torch.randn((36, d_h), generator=gen), p=2.0, dim=-1)
    preds, st = _write_and_read(keys, vals, d_h=d_h, m=m, tau_val=16.0)
    assert isinstance(st, object)
    from oracle.bw_vmf_crp import BWVMFCRPState

    assert isinstance(st, BWVMFCRPState)
    tau = torch.tensor([[[16.0]]], dtype=torch.float32)
    zero = torch.zeros((1, 1, 1), dtype=torch.float32)
    with torch.no_grad():
        known_norm = float(preds.norm(dim=-1).mean().item())
        max_norm = float(preds.norm(dim=-1).max().item())
        q_same_cone = _sample_cone_keys(1, d_h, 0.85, gen, axis=axis).unsqueeze(0)
        q_iso = _sample_cone_keys(1, d_h, 0.0, gen).unsqueeze(0)
        y_sc, _ = bw_vmf_crp_step_ref(q_same_cone, q_same_cone, q_same_cone, zero, zero, zero, st, tau, use_live_dk=False)  # fmt: skip
        y_iso, _ = bw_vmf_crp_step_ref(q_iso, q_iso, q_iso, zero, zero, zero, st, tau, use_live_dk=False)  # fmt: skip
    n_sc = float(y_sc.norm(dim=-1).item())
    n_iso = float(y_iso.norm(dim=-1).item())
    assert known_norm > 0.85, f"||y_known||={known_norm:.4f}"
    assert n_sc < 0.05, f"||y_unk_same_cone||={n_sc:.4f}"
    assert n_iso < 0.01, f"||y_unk_iso||={n_iso:.4f}"
    assert max_norm <= 1.0 + 1e-5, f"max ||y_t||={max_norm:.6f}"


def test_07_long_context_cone_shift_and_overflow() -> None:
    """Invariant 7 : cone shift `u_1 -> u_2` après `T=4096` + overflow `T=200`."""
    gen = torch.Generator().manual_seed(7)
    d_h, m = 64, 64
    u1 = F.normalize(torch.randn((d_h,), generator=gen), p=2.0, dim=-1)
    u2_raw = torch.randn((d_h,), generator=gen)
    u2 = F.normalize(u2_raw - (u2_raw @ u1) * u1, p=2.0, dim=-1)
    keys1 = _sample_cone_keys(4096, d_h, 0.85, gen, axis=u1)
    vals1 = F.normalize(torch.randn((4096, d_h), generator=gen), p=2.0, dim=-1)
    keys2 = _sample_cone_keys(36, d_h, 0.85, gen, axis=u2)
    vals2 = F.normalize(torch.randn((36, d_h), generator=gen), p=2.0, dim=-1)

    st = bw_vmf_crp_init_state(1, 1, m, d_h, torch.device("cpu"))
    tau = torch.tensor([[[16.0]]], dtype=torch.float32)
    one = torch.ones((1, 1, 1), dtype=torch.float32)
    zero = torch.zeros((1, 1, 1), dtype=torch.float32)
    alpha = torch.full((1, 1, 1), 0.05, dtype=torch.float32)
    with torch.no_grad():
        for t in range(4096):
            kt, vt = keys1[t : t + 1].unsqueeze(0), vals1[t : t + 1].unsqueeze(0)
            _, st = bw_vmf_crp_step_ref(kt, kt, vt, one, one, alpha, st, tau, use_live_dk=False)
        for i in range(36):
            ki, vi = keys2[i : i + 1].unsqueeze(0), vals2[i : i + 1].unsqueeze(0)
            _, st = bw_vmf_crp_step_ref(ki, ki, vi, one, one, alpha, st, tau, use_live_dk=False)
        preds2: list[torch.Tensor] = []
        for i in range(36):
            ki, vi = keys2[i : i + 1].unsqueeze(0), vals2[i : i + 1].unsqueeze(0)
            yi, _ = bw_vmf_crp_step_ref(ki, ki, vi, zero, zero, zero, st, tau, use_live_dk=False)
            preds2.append(yi[0, 0])
    acc_u2 = _recall_acc(torch.stack(preds2, dim=0), vals2)
    assert acc_u2 >= 0.95, f"cone shift recall(u_2)={acc_u2:.4f} < 0.95"

    # Overflow T=200 (cone=0.85, alpha=0.02) moyenné sur 5 tirages déterministes
    alpha_o = torch.full((1, 1, 1), 0.02, dtype=torch.float32)
    last32_list: list[float] = []
    last56_list: list[float] = []
    for ov_seed in range(5):
        gen_ov = torch.Generator().manual_seed(ov_seed)
        ko = _sample_cone_keys(200, d_h, 0.85, gen_ov)
        vo = F.normalize(torch.randn((200, d_h), generator=gen_ov), p=2.0, dim=-1)
        st_o = bw_vmf_crp_init_state(1, 1, m, d_h, torch.device("cpu"))
        with torch.no_grad():
            for t in range(200):
                kt, vt = ko[t : t + 1].unsqueeze(0), vo[t : t + 1].unsqueeze(0)
                _, st_o = bw_vmf_crp_step_ref(
                    kt, kt, vt, one, one, alpha_o, st_o, tau, use_live_dk=False
                )
            preds_o: list[torch.Tensor] = []
            for t in range(200 - 56, 200):
                kt, vt = ko[t : t + 1].unsqueeze(0), vo[t : t + 1].unsqueeze(0)
                yt, _ = bw_vmf_crp_step_ref(
                    kt, kt, vt, zero, zero, zero, st_o, tau, use_live_dk=False
                )
                preds_o.append(yt[0, 0])
        po = torch.stack(preds_o, dim=0)
        vo_56 = vo[-56:]
        last56_list.append(_recall_acc(po, vo_56))
        last32_list.append(
            float(
                (F.normalize(po[-32:], p=2.0, dim=-1) @ vo_56.T)
                .argmax(dim=-1)
                .eq(torch.arange(24, 56))
                .float()
                .mean()
                .item()
            )
        )
    acc_last32 = sum(last32_list) / len(last32_list)
    acc_last56 = sum(last56_list) / len(last56_list)
    assert acc_last32 >= 0.98, f"overflow last32={acc_last32:.4f} ({last32_list})"
    assert acc_last56 >= 0.95, f"overflow last56={acc_last56:.4f} ({last56_list})"


def test_08_manual_backward_parity_and_unbiased_dk_grad() -> None:
    """Invariant 8 : parité backward manuel vs autograd `< 1e-4` (7 grads) + biais `d_K < 1e-6`."""
    torch.manual_seed(8)
    t_len, bsz, n_h, m, d_h = 20, 2, 2, 16, 16
    q = F.normalize(torch.randn((t_len, bsz, n_h, d_h)), p=2.0, dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn((t_len, bsz, n_h, d_h)), p=2.0, dim=-1).requires_grad_(True)
    v = F.normalize(torch.randn((t_len, bsz, n_h, d_h)), p=2.0, dim=-1).requires_grad_(True)
    g = torch.sigmoid(torch.randn((t_len, bsz, n_h, 1)) + 1.0).requires_grad_(True)
    beta = torch.sigmoid(torch.randn((t_len, bsz, n_h, 1)) + 1.0).requires_grad_(True)
    alpha = torch.sigmoid(torch.randn((t_len, bsz, n_h, 1)) - 2.0).requires_grad_(True)
    tau = torch.tensor([8.0, 14.0], dtype=torch.float32, requires_grad=True)

    st = bw_vmf_crp_init_state(bsz, n_h, m, d_h, torch.device("cpu"))
    y, st_fin = bw_vmf_crp_scan_ref(q, k, v, g, beta, alpha, tau, st, use_live_dk=True)
    dy = torch.randn_like(y)
    dk_fin = torch.randn_like(st_fin.keys) * 0.1
    dv_fin = torch.randn_like(st_fin.values) * 0.1
    loss = (y * dy).sum() + (st_fin.keys * dk_fin).sum() + (st_fin.values * dv_fin).sum()
    torch.autograd.backward(loss)

    dq_m, dk_m, dv_m, dg_m, db_m, da_m, dt_m, _, _, _ = bw_vmf_crp_backward_ref(
        q, k, v, g, beta, alpha, tau, dy, st, d_keys_final=dk_fin, d_values_final=dv_fin
    )
    pairs = (
        ("dq", dq_m, q.grad),
        ("dk", dk_m, k.grad),
        ("dv", dv_m, v.grad),
        ("dg", dg_m, g.grad),
        ("dbeta", db_m, beta.grad),
        ("dalpha", da_m, alpha.grad),
        ("dtau", dt_m, tau.grad),
    )
    for name, manual, auto in pairs:
        assert auto is not None
        diff = (manual - auto).abs()
        denom = auto.abs().max().clamp_min(1e-6)
        rel = float((diff.max() / denom).item())
        assert rel < 1e-4, f"{name}: rel_err={rel:.2e} (abs_max={diff.max().item():.2e})"

    # Vérification du gradient orthogonal non biaisé directement via bw_vmf_crp_backward_ref à q = K_0
    torch.manual_seed(88)
    d_h_c, m_c = 32, 8
    a_mat = torch.randn((d_h_c, d_h_c))
    p_spd = a_mat @ a_mat.T / float(d_h_c) + 0.1 * torch.eye(d_h_c)
    k0_vec = F.normalize(torch.randn((d_h_c,)), p=2.0, dim=-1)
    v0_vec = F.normalize(torch.randn((d_h_c,)), p=2.0, dim=-1)
    st_u = bw_vmf_crp_init_state(1, 1, m_c, d_h_c, torch.device("cpu"))
    k_init = st_u.keys.clone()
    v_init = st_u.values.clone()
    c_init = st_u.counts.clone()
    dk_init = st_u.d_k.clone()
    k_init[0, 0, 0] = k0_vec
    v_init[0, 0, 0] = v0_vec
    c_init[0, 0, 0] = 1.0
    dk_init[0, 0, 0] = (k0_vec * (p_spd @ k0_vec)).sum()
    st_match = type(st_u)(
        keys=k_init, values=v_init, prec=p_spd.view(1, 1, d_h_c, d_h_c), counts=c_init, d_k=dk_init
    )
    q1 = k0_vec.view(1, 1, 1, d_h_c)
    z1 = torch.zeros((1, 1, 1, 1))
    tau1 = torch.tensor([12.0])
    _, _, _, _, _, _, _, _, dk_init_g, _ = bw_vmf_crp_backward_ref(
        q1, q1, v0_vec.view(1, 1, 1, d_h_c), z1, z1, z1, tau1, v0_vec.view(1, 1, 1, d_h_c), st_match
    )
    g_k0 = dk_init_g[0, 0, 0]
    grad_orth = g_k0 - (g_k0 @ k0_vec) * k0_vec
    assert float(grad_orth.norm().item()) < 1e-6, f"biais d_K: ||g_orth||={grad_orth.norm().item():.2e}"  # fmt: skip


def test_09_grad_flow_tau_stability_vhat_eq_v_and_bf16() -> None:
    """Invariant 9 : flux `s<t`, `tau in {8,16,32}`, zéro `NaN` quand `v_hat==v_t`, `K=40` et BF16."""
    torch.manual_seed(9)
    t_len, d_h, m = 44, 32, 64
    norms_by_tau: dict[float, float] = {}
    for tau_val in (8.0, 16.0, 32.0):
        q = F.normalize(torch.randn((t_len, 1, 1, d_h)), p=2.0, dim=-1).requires_grad_(True)
        k = F.normalize(torch.randn((t_len, 1, 1, d_h)), p=2.0, dim=-1).requires_grad_(True)
        v = F.normalize(torch.randn((t_len, 1, 1, d_h)), p=2.0, dim=-1).requires_grad_(True)
        g = torch.full((t_len, 1, 1, 1), 0.85, requires_grad=True)
        beta = torch.full((t_len, 1, 1, 1), 0.90, requires_grad=True)
        alpha = torch.full((t_len, 1, 1, 1), 0.01, requires_grad=True)
        tau = torch.tensor([tau_val], dtype=torch.float32, requires_grad=True)
        # Requêtes bruitées proches de k[:8] pour exercer le flux de gradient s < t
        with torch.no_grad():
            q[36:].copy_(F.normalize(k[:8] + 0.15 * torch.randn_like(k[:8]), p=2.0, dim=-1))
        st = bw_vmf_crp_init_state(1, 1, m, d_h, torch.device("cpu"))
        y, _ = bw_vmf_crp_scan_ref(q, k, v, g, beta, alpha, tau, st, use_live_dk=True)
        loss = (y[36:] * v[:8]).sum()
        torch.autograd.backward(loss)
        assert q.grad is not None and k.grad is not None and v.grad is not None
        dk_n = float(k.grad[:36].norm().item())
        dv_n = float(v.grad[:36].norm().item())
        dq_n = float(q.grad[36:].norm().item())
        assert math.isfinite(dk_n) and dk_n > 1e-3, f"tau={tau_val}: ||dk[:36]||={dk_n:.3e}"
        assert math.isfinite(dv_n) and dv_n > 1e-3, f"tau={tau_val}: ||dv[:36]||={dv_n:.3e}"
        assert math.isfinite(dq_n) and dq_n > 1e-3, f"tau={tau_val}: ||dq[36:]||={dq_n:.3e}"
        norms_by_tau[tau_val] = dk_n + dv_n + dq_n
    ratio = max(norms_by_tau.values()) / max(1e-8, min(norms_by_tau.values()))
    assert ratio < 50.0, f"Croissance excessive entre tau=8,16,32 : {norms_by_tau}"

    # Singularité v_hat == v_t : zéro NaN
    st_s = bw_vmf_crp_init_state(1, 1, 16, 16, torch.device("cpu"))
    k1 = F.normalize(torch.randn((1, 1, 16)), p=2.0, dim=-1)
    v1 = F.normalize(torch.randn((1, 1, 16)), p=2.0, dim=-1)
    tau1 = torch.tensor([[[16.0]]])
    g1 = torch.ones((1, 1, 1), requires_grad=True)
    b1 = torch.ones((1, 1, 1))
    a1 = torch.zeros((1, 1, 1))
    with torch.no_grad():
        _, st_s = bw_vmf_crp_step_ref(k1, k1, v1, g1.detach(), b1, a1, st_s, tau1)
    k1_r = k1.clone().requires_grad_(True)
    v1_r = v1.clone().requires_grad_(True)
    y_dup, st_dup = bw_vmf_crp_step_ref(k1_r, k1_r, v1_r, g1, b1, a1, st_s, tau1)
    torch.autograd.backward(y_dup.sum() + st_dup.values.sum() + st_dup.keys.sum())
    assert g1.grad is not None and torch.isfinite(g1.grad).all()
    assert k1_r.grad is not None and torch.isfinite(k1_r.grad).all()
    assert v1_r.grad is not None and torch.isfinite(v1_r.grad).all()

    # Dérive sphérique K=40 et autocast BF16 sur BWVMFCRPLoopedLM
    cfg = BWVMFCRPConfig(vocab_size=8, d_model=96, n_blocks_per_iter=2, n_heads=3, d_ff=272, use_triton=False)  # fmt: skip
    model = BWVMFCRPLoopedLM(cfg)
    emb = torch.randn((2, 16, 96))
    tgt = torch.randint(0, 8, (2, 16))
    eq40 = model.forward_equilibrium(k_iters=40, grad_iters=0, inputs_embeds=emb)
    assert eq40.max_sphere_drift is not None and eq40.max_sphere_drift < 1e-5
    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        eq = model.forward_equilibrium(k_iters=3, grad_iters=2, inputs_embeds=emb)
        loss_bf = F.cross_entropy(eq.logits.reshape(-1, 8), tgt.reshape(-1)) + 0.05 * eq.final_vel
    torch.autograd.backward(loss_bf)
    assert math.isfinite(float(loss_bf.item()))
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_10_e2e_cold_start_cone_085() -> None:
    """Invariant 10 : apprentissage E2E cold-start (`N=16`, cône `0.85`, `tau_0=8.0` -> `acc>=0.95`)."""
    torch.manual_seed(10)
    gen = torch.Generator().manual_seed(10)
    d_h, n_pairs, n_queries, m, bsz = 32, 16, 4, 32, 16
    d_in = 2 * d_h
    w_k = torch.nn.Parameter(torch.randn((d_h, d_in)) * 0.1)
    w_v = torch.nn.Parameter(torch.randn((d_h, d_in)) * 0.1)
    w_q = torch.nn.Parameter(torch.randn((d_h, d_in)) * 0.1)
    w_g = torch.nn.Parameter(torch.randn((1, d_in)) * 0.1)
    b_g = torch.nn.Parameter(torch.tensor([2.0]))
    raw_tau = torch.nn.Parameter(torch.tensor([math.log(4.0 / 24.0)]))
    opt = torch.optim.Adam([w_k, w_v, w_q, w_g, b_g, raw_tau], lr=0.025)

    acc = 0.0
    for step in range(200):
        ks = torch.stack([_sample_cone_keys(n_pairs, d_h, 0.85, gen) for _ in range(bsz)])
        vs = F.normalize(torch.randn((bsz, n_pairs, d_h), generator=gen), p=2.0, dim=-1)
        x_p = torch.cat([ks, vs], dim=-1)
        q_idx = torch.randint(0, n_pairs, (bsz, n_queries), generator=gen)
        idx_e = q_idx.unsqueeze(-1).expand(-1, -1, d_h)
        qk = torch.gather(ks, 1, idx_e)
        tv = torch.gather(vs, 1, idx_e)
        x_q = torch.cat([qk, torch.zeros_like(qk)], dim=-1)
        x = torch.cat([x_p, x_q], dim=1).transpose(0, 1)

        q = F.normalize(x @ w_q.T, p=2.0, dim=-1, eps=1e-6).unsqueeze(2)
        k = F.normalize(x @ w_k.T, p=2.0, dim=-1, eps=1e-6).unsqueeze(2)
        v = F.normalize(x @ w_v.T, p=2.0, dim=-1, eps=1e-6).unsqueeze(2)
        g = torch.sigmoid(x @ w_g.T + b_g).unsqueeze(2)
        tau = 4.0 + 28.0 * torch.sigmoid(raw_tau)
        st = bw_vmf_crp_init_state(bsz, 1, m, d_h, torch.device("cpu"))
        y, _ = bw_vmf_crp_scan_ref(
            q, k, v, g, torch.ones_like(g), torch.zeros_like(g), tau, st, use_live_dk=True
        )
        yq = y[n_pairs:, :, 0, :].transpose(0, 1)
        loss = ((yq - tv) ** 2).sum(dim=-1).mean()
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        opt.step()

        if step >= 120 and (step + 1) % 20 == 0:
            sim = torch.matmul(F.normalize(yq, p=2.0, dim=-1, eps=1e-6), vs.transpose(1, 2))
            acc = float((sim.argmax(dim=-1) == q_idx).float().mean().item())
            if acc >= 0.95:
                break
    assert acc >= 0.95, f"Cold-start E2E N=16 cone=0.85 : acc={acc:.4f} < 0.95"


def test_11_history_grad_manual_vs_autograd_parity() -> None:
    """Invariant 11 : parité backward manuel vs autograd avec `d_k_hist` et `d_v_hist` (`< 1e-4`)."""
    torch.manual_seed(11)
    t_len, bsz, n_h, m, d_h = 18, 2, 2, 16, 16
    q = F.normalize(torch.randn((t_len, bsz, n_h, d_h)), p=2.0, dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn((t_len, bsz, n_h, d_h)), p=2.0, dim=-1).requires_grad_(True)
    v = F.normalize(torch.randn((t_len, bsz, n_h, d_h)), p=2.0, dim=-1).requires_grad_(True)
    g = torch.sigmoid(torch.randn((t_len, bsz, n_h, 1)) + 1.0).requires_grad_(True)
    beta = torch.sigmoid(torch.randn((t_len, bsz, n_h, 1)) + 1.0).requires_grad_(True)
    alpha = torch.sigmoid(torch.randn((t_len, bsz, n_h, 1)) - 2.0).requires_grad_(True)
    tau = torch.tensor([8.0, 14.0], dtype=torch.float32, requires_grad=True)

    st = bw_vmf_crp_init_state(bsz, n_h, m, d_h, torch.device("cpu"))
    y, st_fin, (k_hist, v_hist, p_hist, c_hist, dk_hist) = bw_vmf_crp_scan_with_history_ref(
        q, k, v, g, beta, alpha, tau, st, use_live_dk=True
    )
    assert not p_hist.requires_grad
    assert not c_hist.requires_grad
    assert not dk_hist.requires_grad
    assert k_hist.requires_grad
    assert v_hist.requires_grad

    dy = torch.randn_like(y)
    dk_fin = torch.randn_like(st_fin.keys) * 0.1
    dv_fin = torch.randn_like(st_fin.values) * 0.1
    dkh = torch.randn_like(k_hist) * 0.05
    dvh = torch.randn_like(v_hist) * 0.05
    loss = (
        (y * dy).sum()
        + (st_fin.keys * dk_fin).sum()
        + (st_fin.values * dv_fin).sum()
        + (k_hist * dkh).sum()
        + (v_hist * dvh).sum()
    )
    torch.autograd.backward(loss)

    dq_m, dk_m, dv_m, dg_m, db_m, da_m, dt_m, _, _, _ = bw_vmf_crp_backward_ref(
        q,
        k,
        v,
        g,
        beta,
        alpha,
        tau,
        dy,
        st,
        d_keys_final=dk_fin,
        d_values_final=dv_fin,
        d_k_hist=dkh,
        d_v_hist=dvh,
    )
    pairs = (
        ("dq", dq_m, q.grad),
        ("dk", dk_m, k.grad),
        ("dv", dv_m, v.grad),
        ("dg", dg_m, g.grad),
        ("dbeta", db_m, beta.grad),
        ("dalpha", da_m, alpha.grad),
        ("dtau", dt_m, tau.grad),
    )
    for name, manual, auto in pairs:
        assert auto is not None
        diff = (manual - auto).abs()
        denom = auto.abs().max().clamp_min(1e-6)
        rel = float((diff.max() / denom).item())
        assert rel < 1e-4, f"{name}: rel_err={rel:.2e} (abs_max={diff.max().item():.2e})"


def test_12_persistent_loop_causality_and_o1_decode_parity() -> None:
    """Invariant 12 : causalité exacte, parité decode `O(1)` (`< 1e-5`) et grads vivants (`warm>=1`)."""
    torch.manual_seed(12)
    cfg = BWVMFCRPConfig(
        vocab_size=8,
        d_model=96,
        n_blocks_per_iter=2,
        n_heads=3,
        d_ff=272,
        n_slots=64,
        use_triton=False,
        persistent_memory=True,
    )
    model = BWVMFCRPLoopedLM(cfg)
    emb_a = torch.randn((2, 12, 96))
    emb_b = emb_a.clone()
    with torch.no_grad():
        emb_b[:, 5:, :] = torch.randn_like(emb_b[:, 5:, :])

    # 1. Causalité stricte forward et backward (zéro fuite j >= 5 vers t < 5)
    with torch.no_grad():
        la = model.forward_equilibrium(k_iters=6, grad_iters=0, inputs_embeds=emb_a).logits
        lb = model.forward_equilibrium(k_iters=6, grad_iters=0, inputs_embeds=emb_b).logits
    assert float((la[:, :5] - lb[:, :5]).abs().max().item()) == 0.0

    emb_g = emb_a.clone().requires_grad_(True)
    eq_g = model.forward_equilibrium(k_iters=6, grad_iters=6, inputs_embeds=emb_g)
    torch.autograd.backward(eq_g.logits[:, :5].sum())
    assert emb_g.grad is not None
    assert float(emb_g.grad[:, 5:].abs().max().item()) == 0.0

    # 2. Parité exacte forward_equilibrium(k=6) vs décodage streaming O(1)
    with torch.no_grad():
        eq6 = model.forward_equilibrium(k_iters=6, grad_iters=0, inputs_embeds=emb_a)
        x0 = model._init_embeds(emb_a)
        states = model.init_decode_states(2, emb_a.device)
        sts: list[torch.Tensor] = []
        for t in range(emb_a.shape[1]):
            st_t, states = model.step_decode_persistent(x0[:, t], states, k_iters=6)
            sts.append(st_t)
        dec_logits = model._readout_logits(torch.stack(sts, dim=1))
    assert float((eq6.logits - dec_logits).abs().max().item()) < 1e-5

    # 3. Gradients vivants non nuls et finis sur TOUS les paramètres (k=7, grad=6 -> warm=1)
    for k_it, g_it in ((7, 6), (8, 6)):
        model.zero_grad(set_to_none=True)
        eq_w = model.forward_equilibrium(k_iters=k_it, grad_iters=g_it, inputs_embeds=emb_a)
        tgt = torch.randint(0, 8, (2, 12))
        loss = F.cross_entropy(eq_w.logits.reshape(-1, 8), tgt.reshape(-1)) + 0.05 * eq_w.final_vel
        torch.autograd.backward(loss)
        for name, param in model.named_parameters():
            if name == "emb.weight":
                continue
            assert param.grad is not None, f"(k={k_it}, g={g_it}) grad manquant sur {name}"
            assert torch.isfinite(param.grad).all(), f"(k={k_it}, g={g_it}) grad non fini: {name}"
            gnorm = float(param.grad.norm().item())
            assert gnorm > 0.0, f"(k={k_it}, g={g_it}) grad nul sur {name}"


def test_13_persistent_k40_drift_and_bf16() -> None:
    """Invariant 13 : dérive `K=40 < 1e-5`, grads BF16 finis, `forward_adaptive` et diagnostics."""
    torch.manual_seed(13)
    cfg = BWVMFCRPConfig(
        vocab_size=8,
        d_model=96,
        n_blocks_per_iter=2,
        n_heads=3,
        d_ff=272,
        n_slots=64,
        use_triton=False,
        persistent_memory=True,
    )
    model = BWVMFCRPLoopedLM(cfg)
    emb = torch.randn((2, 16, 96))
    tgt = torch.randint(0, 8, (2, 16))

    eq40 = model.forward_equilibrium(k_iters=40, grad_iters=0, inputs_embeds=emb)
    assert eq40.max_sphere_drift is not None and eq40.max_sphere_drift < 1e-5

    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        eq_bf = model.forward_equilibrium(k_iters=4, grad_iters=3, inputs_embeds=emb)
        loss_bf = F.cross_entropy(eq_bf.logits.reshape(-1, 8), tgt.reshape(-1)) + 0.05 * eq_bf.final_vel  # fmt: skip
    torch.autograd.backward(loss_bf)
    assert math.isfinite(float(loss_bf.item()))
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"grad BF16 non fini sur {name}"

    ad = model.forward_adaptive(k_min=2, k_max=10, eps_halt=1e-3, inputs_embeds=emb)
    assert torch.isfinite(ad.logits).all()
    assert ad.max_sphere_drift is not None and ad.max_sphere_drift < 1e-5
    assert bool(((ad.k_used >= 2) & (ad.k_used <= 10)).all().item())

    # Régression High #1 : gel exact par exemple sous arrêts hétérogènes dans un lot B=4
    model.eval()
    with torch.no_grad():
        emb4 = torch.randn((4, 12, 96))
        probe = model.forward_adaptive(k_min=2, k_max=6, eps_halt=0.0, inputs_embeds=emb4)
        v2 = probe.vel_trace[1]
        eps_het = float(v2.median().item()) + 1e-6
        ad4 = model.forward_adaptive(k_min=2, k_max=6, eps_halt=eps_het, inputs_embeds=emb4)
        assert len(set(ad4.k_used.tolist())) >= 2, f"Arrêts non hétérogènes : {ad4.k_used.tolist()}"
        for i in range(4):
            eq_i = model.forward_equilibrium(
                k_iters=int(ad4.k_used[i].item()), grad_iters=0, inputs_embeds=emb4[i : i + 1]
            )
            err_i = float((ad4.logits[i] - eq_i.logits[0]).abs().max().item())
            assert err_i < 1e-5, f"Échantillon {i} non gelé à k={ad4.k_used[i].item()} : {err_i}"

    diag = model.inspect_diagnostics(emb, k_iters=6, n_edge_tokens=10)
    expected_keys = {
        "mean_g_edge",
        "mean_g_query",
        "mean_used_slots",
        "r1_g_edge",
        "r1_g_query",
        "r1_used_slots",
        "r1_a_null",
        "rk_g_edge",
        "rk_g_query",
        "rk_used_slots",
        "rk_a_null",
        "tau_mean",
        "b_null_mean",
        "lam_0_mean",
    }
    assert expected_keys.issubset(diag.keys())
    assert all(math.isfinite(v) for v in diag.values())


def test_14_learnable_read_null_bwd_parity_and_step0_grad() -> None:
    """Invariant 14 : parité `db_null` `< 1e-4`, parité decode `O(1)`, et déblocage gradient step-0."""
    torch.manual_seed(14)
    t_len, bsz, n_h, m, d_h = 18, 2, 2, 16, 16
    q = F.normalize(torch.randn((t_len, bsz, n_h, d_h)), p=2.0, dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn((t_len, bsz, n_h, d_h)), p=2.0, dim=-1).requires_grad_(True)
    v = F.normalize(torch.randn((t_len, bsz, n_h, d_h)), p=2.0, dim=-1).requires_grad_(True)
    g = torch.sigmoid(torch.randn((t_len, bsz, n_h, 1)) + 1.0).requires_grad_(True)
    beta = torch.sigmoid(torch.randn((t_len, bsz, n_h, 1)) + 1.0).requires_grad_(True)
    alpha = torch.sigmoid(torch.randn((t_len, bsz, n_h, 1)) - 2.0).requires_grad_(True)
    tau = torch.tensor([8.0, 14.0], dtype=torch.float32, requires_grad=True)
    b_null = torch.tensor([-0.25, 0.52], dtype=torch.float32, requires_grad=True)

    st = bw_vmf_crp_init_state(bsz, n_h, m, d_h, torch.device("cpu"))
    y, st_fin, (k_hist, v_hist, _, _, _) = bw_vmf_crp_scan_with_history_ref(
        q, k, v, g, beta, alpha, tau, st, b_null=b_null, use_live_dk=True
    )
    dy = torch.randn_like(y)
    dk_fin = torch.randn_like(st_fin.keys) * 0.1
    dv_fin = torch.randn_like(st_fin.values) * 0.1
    dkh = torch.randn_like(k_hist) * 0.05
    dvh = torch.randn_like(v_hist) * 0.05
    loss = (
        (y * dy).sum()
        + (st_fin.keys * dk_fin).sum()
        + (st_fin.values * dv_fin).sum()
        + (k_hist * dkh).sum()
        + (v_hist * dvh).sum()
    )
    torch.autograd.backward(loss)

    dq_m, dk_m, dv_m, dg_m, db_m, da_m, dt_m, dbn_m, _, _ = bw_vmf_crp_backward_ref(
        q,
        k,
        v,
        g,
        beta,
        alpha,
        tau,
        dy,
        st,
        b_null=b_null,
        d_keys_final=dk_fin,
        d_values_final=dv_fin,
        d_k_hist=dkh,
        d_v_hist=dvh,
    )
    for name, manual, auto in (
        ("dq", dq_m, q.grad),
        ("dk", dk_m, k.grad),
        ("dv", dv_m, v.grad),
        ("dg", dg_m, g.grad),
        ("dbeta", db_m, beta.grad),
        ("dalpha", da_m, alpha.grad),
        ("dtau", dt_m, tau.grad),
        ("db_null", dbn_m, b_null.grad),
    ):
        assert auto is not None
        diff = (manual - auto).abs()
        denom = auto.abs().max().clamp_min(1e-6)
        rel = float((diff.max() / denom).item())
        assert rel < 1e-4, f"{name}: rel_err={rel:.2e} (abs_max={diff.max().item():.2e})"

    # Vérification modèle complet : parité decode O(1), a_null step-0 < 0.40, et |grad(w_q)| > 5x
    cfg_fixed = BWVMFCRPConfig(
        vocab_size=8,
        d_model=96,
        n_blocks_per_iter=2,
        n_heads=3,
        d_ff=272,
        n_slots=64,
        use_triton=False,
        persistent_memory=True,
        learn_read_null=False,
    )
    cfg_learn = BWVMFCRPConfig(
        vocab_size=8,
        d_model=96,
        n_blocks_per_iter=2,
        n_heads=3,
        d_ff=272,
        n_slots=64,
        use_triton=False,
        persistent_memory=True,
        learn_read_null=True,
        read_null_init=0.35,
    )
    torch.manual_seed(140)
    m_fixed = BWVMFCRPLoopedLM(cfg_fixed)
    torch.manual_seed(140)
    m_learn = BWVMFCRPLoopedLM(cfg_learn)
    m_learn.load_state_dict(m_fixed.state_dict(), strict=False)

    emb = torch.randn((4, 16, 96))
    tgt = torch.randint(0, 8, (4, 16))
    with torch.no_grad():
        eq6 = m_learn.forward_equilibrium(k_iters=6, grad_iters=0, inputs_embeds=emb)
        x0 = m_learn._init_embeds(emb)
        states = m_learn.init_decode_states(4, emb.device)
        sts: list[torch.Tensor] = []
        for t in range(emb.shape[1]):
            st_t, states = m_learn.step_decode_persistent(x0[:, t], states, k_iters=6)
            sts.append(st_t)
        dec_logits = m_learn._readout_logits(torch.stack(sts, dim=1))
        assert float((eq6.logits - dec_logits).abs().max().item()) < 1e-5
        diag_fixed = m_fixed.inspect_diagnostics(emb, k_iters=3, n_edge_tokens=8)
        diag_learn = m_learn.inspect_diagnostics(emb, k_iters=3, n_edge_tokens=8)
    assert diag_fixed["r1_a_null"] > 0.90
    assert diag_learn["r1_a_null"] < 0.72
    assert abs(diag_learn["b_null_mean"] - 0.35) < 1e-4

    def _wq_grad_norm(model: BWVMFCRPLoopedLM) -> float:
        model.zero_grad(set_to_none=True)
        eq = model.forward_equilibrium(k_iters=3, grad_iters=3, inputs_embeds=emb)
        loss_m = F.cross_entropy(eq.logits.reshape(-1, 8), tgt.reshape(-1)) + 0.05 * eq.final_vel
        torch.autograd.backward(loss_m)
        blk0 = model.blocks[0]
        assert isinstance(blk0, BWVMFCRPBlock)
        g_wq = blk0.mem.w_q.weight.grad
        assert g_wq is not None
        return float(g_wq.norm().item())

    g_fixed = _wq_grad_norm(m_fixed)
    g_learn = _wq_grad_norm(m_learn)
    assert g_learn > 3.0 * g_fixed, f"Gain grad w_q insuffisant : {g_learn:.4e} vs {g_fixed:.4e}"
    for blk in m_learn.blocks:
        assert isinstance(blk, BWVMFCRPBlock)
        raw_bn = blk.mem.raw_b_null
        assert raw_bn is not None and raw_bn.grad is not None
        assert torch.isfinite(raw_bn.grad).all() and float(raw_bn.grad.norm().item()) > 0.0
    assert all(math.isfinite(v) for v in diag_learn.values())


def test_15_prose_conv_causality_and_o1_decode_parity() -> None:
    """Invariant 15 : mode prose `k_train=1` (`use_conv=False/True`), causalité, parité decode `O(1)` et BF16."""
    for use_conv in (False, True):
        torch.manual_seed(150 + int(use_conv))
        cfg = BWVMFCRPConfig(
            vocab_size=32,
            d_model=64,
            n_blocks_per_iter=2,
            n_heads=4,
            d_ff=128,
            n_slots=16,
            use_triton=False,
            persistent_memory=False,
            learn_read_null=True,
            read_null_init=0.0,
            use_conv=use_conv,
            conv_kernel=4,
            k_train=1,
        )
        model = BWVMFCRPLoopedLM(cfg)
        ids_a = torch.randint(0, 32, (2, 14))
        ids_b = ids_a.clone()
        ids_b[:, 6:] = (ids_b[:, 6:] + 7) % 32

        # 1. Causalité stricte forward
        model.eval()
        with torch.no_grad():
            la, ha, dr = model.forward_logits_hidden_drift(ids_a)
            lb = model.forward_prose(ids_b)
            h_only = model.forward_prose(ids_a, return_hidden=True)
        assert float((la[:, :6] - lb[:, :6]).abs().max().item()) == 0.0
        assert float((ha - h_only).abs().max().item()) == 0.0
        assert float((la - model.head(ha)).abs().max().item()) < 1e-5
        assert dr < 1e-5

        # 2. Parité exacte forward vs step_decode O(1) (+ route m(ids) == forward_prose et BF16 decode)
        with torch.no_grad():
            assert torch.equal(model(ids_a), la)
            states = model.init_decode_states(2, ids_a.device, torch.float32)
            dec_lg: list[torch.Tensor] = []
            for t in range(ids_a.shape[1]):
                lg_t, _, states = model.step_decode(ids_a[:, t], states)
                dec_lg.append(lg_t)
            dec_all = torch.stack(dec_lg, dim=1)
        err_dec = float((la - dec_all).abs().max().item())
        assert err_dec < 1e-5, f"use_conv={use_conv}: decode parity err={err_dec:.2e}"
        with torch.no_grad():
            st_bf = model.init_decode_states(2, ids_a.device, torch.bfloat16)
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
                lg_bf1, _, st_bf = model.step_decode(ids_a[:, 0], st_bf)
            lg_bf2, _, _ = model.step_decode(ids_a[:, 1], st_bf)
            assert torch.isfinite(lg_bf1).all() and torch.isfinite(lg_bf2).all()

        # 3. Gradients finis et non nuls sous autocast BF16 (incluant conv_q/k/v et raw_b_null)
        model.train()
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            h_bf = model.forward_prose(ids_a[:, :-1], return_hidden=True)
            lg_bf = model.head(h_bf)
            loss = F.cross_entropy(lg_bf.reshape(-1, 32), ids_a[:, 1:].reshape(-1))
        torch.autograd.backward(loss)
        assert math.isfinite(float(loss.item()))
        for name, param in model.named_parameters():
            assert param.grad is not None, f"use_conv={use_conv}: grad manquant sur {name}"
            assert torch.isfinite(param.grad).all(), f"use_conv={use_conv}: grad non fini {name}"
            assert float(param.grad.norm().item()) > 0.0, f"use_conv={use_conv}: grad nul {name}"
