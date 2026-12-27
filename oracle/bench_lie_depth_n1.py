"""Banc `N0/N1` : boucle en profondeur sur groupes de Lie vs `Euler+RMSNorm` (`3` graines, CPU).

Usage :
    uv run --project oracle python -u oracle/bench_lie_depth_n1.py
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle.lie_depth_loop import (
    ArmName,
    LieDepthLoopConfig,
    LieDepthLoopModel,
    W1ArmName,
    W1DepthLoopModel,
    count_parameters,
    sl2c_exp_apply,
    su2_exp_apply,
    su2_geodesic_torque,
    su2_to_so3_matrix,
)

OUT_PATH = Path("experiments/research/results/bench_lie_depth_n1.json")
SEEDS: tuple[int, ...] = (0, 1, 2)
BENCH_ARMS: tuple[ArmName, ...] = (
    "L0a_euler_postln",
    "L0b_euler_preln",
    "L1_lie_su2_euler",
    "L4a_klein_torque_euler",
    "L4b_klein_torque_mk2",
)


def _slope(dts: list[float], errs: list[float]) -> float:
    xs, ys = [math.log(d) for d in dts], [math.log(max(e, 1e-16)) for e in errs]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum(
        (x - mx) ** 2 for x in xs
    )


def _mean_dict(runs: list[dict[str, float]]) -> dict[str, float]:
    return {k: round(sum(r[k] for r in runs) / len(runs), 4) for k in runs[0]}


def _std_dict(runs: list[dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in runs[0]:
        vals = [r[k] for r in runs]
        mu = sum(vals) / len(vals)
        out[k] = round(math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)), 4)
    return out


def _pick_idx(match: Tensor) -> tuple[int, int]:
    ok, bad = match.nonzero(as_tuple=False).flatten(), (~match).nonzero(as_tuple=False).flatten()
    return (
        int(ok[0]) if ok.numel() else 0,
        int(bad[0]) if bad.numel() else min(1, match.numel() - 1),
    )


def _build_s4_table() -> tuple[list[tuple[int, ...]], Tensor]:
    perms = list(itertools.permutations(range(4)))
    idx = {p: i for i, p in enumerate(perms)}
    mul = torch.empty((24, 24), dtype=torch.long)
    for gi, g in enumerate(perms):
        for pi, p in enumerate(perms):
            mul[gi, pi] = idx[tuple(g[p[x]] for x in range(4))]
    return perms, mul


def _sample_cycle(
    bsz: int, m: int, max_h: int, gen: torch.Generator
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Cycle hamiltonien `M` nœuds (copie `q_0` = 0 % pour `H < M`)."""
    u, v = torch.empty((bsz, m), dtype=torch.long), torch.empty((bsz, m), dtype=torch.long)
    q0, seq = torch.empty(bsz, dtype=torch.long), torch.full((bsz, 2 * m + 1), m, dtype=torch.long)
    ch = torch.empty((bsz, max_h + 1), dtype=torch.long)
    for b in range(bsz):
        cyc, order = torch.randperm(m, generator=gen), torch.randperm(m, generator=gen)
        perm = torch.empty(m, dtype=torch.long)
        perm[cyc] = torch.roll(cyc, -1)
        u[b], v[b] = order, perm[order]
        seq[b, 0 : 2 * m : 2], seq[b, 1 : 2 * m : 2] = u[b], v[b]
        q = int(torch.randint(0, m, (1,), generator=gen).item())
        q0[b], seq[b, -1], ch[b, 0] = q, q, q
        for h in range(1, max_h + 1):
            q = int(perm[q].item())
            ch[b, h] = q
    return u, v, q0, seq, ch


def _sample_s4(
    bsz: int, k_steps: int, mul: Tensor, gen: torch.Generator
) -> tuple[Tensor, Tensor, Tensor]:
    pi0 = torch.randint(0, 24, (bsz,), generator=gen)
    pool = torch.tensor([1, 2, 6, 7, 10, 15], dtype=torch.long)
    sg = pool[torch.randint(0, len(pool), (bsz, k_steps), generator=gen)]
    ch = torch.empty((bsz, k_steps + 1), dtype=torch.long)
    ch[:, 0], cur = pi0, pi0
    for k in range(k_steps):
        cur = mul[sg[:, k], cur]
        ch[:, k + 1] = cur
    return torch.stack((sg[:, 0], pi0), dim=1), sg, ch


def run_t0() -> dict[str, object]:
    """Invariants ODE/groupe : normes `K=256`, pentes `dt->0`, collapse commutatif + speedup."""
    gen = torch.Generator().manual_seed(0)
    norms: dict[str, float] = {}
    for name, dt_t in (("fp32", torch.float32), ("fp64", torch.float64)):
        q_su = F.normalize(torch.randn(16, 16, 4, generator=gen, dtype=dt_t), dim=-1)
        q_sl = q_su.clone()
        for _ in range(256):
            om = torch.randn(16, 16, 3, generator=gen, dtype=dt_t) * 0.8
            eta = torch.randn(16, 16, 3, generator=gen, dtype=dt_t) * 1.5
            q_su, q_sl = su2_exp_apply(om, q_su, 0.5), sl2c_exp_apply(om, eta, q_sl, 0.5, 1.0)
        norms[f"su2_k256_max_err_{name}"] = float((q_su.norm(dim=-1) - 1.0).abs().max())
        norms[f"sl2c_k256_max_err_{name}"] = float((q_sl.norm(dim=-1) - 1.0).abs().max())
    q0 = F.normalize(torch.randn(16, 8, 4, generator=gen, dtype=torch.float64), dim=-1)

    def _vf(x: Tensor) -> Tensor:
        qv, qw = x[..., 1:], x[..., :1]
        return 1.2 * torch.linalg.cross(qv, torch.roll(qv, -1, -2), dim=-1) + 0.7 * qw * torch.roll(
            qv, 1, -2
        )

    def _vf4(x: Tensor) -> Tensor:
        return (
            0.9 * torch.roll(x, -1, -2)
            + 0.5 * torch.roll(x, 1, -2) * x
            - 0.3 * torch.roll(x, 2, -2)
        )

    def _int(arm: ArmName, n: int) -> Tensor:
        dt, q = 1.0 / n, q0.clone()
        for _ in range(n):
            if arm == "L0a_euler_postln":
                q = F.rms_norm(
                    q + dt * torch.cat((torch.zeros_like(q[..., :1]), _vf(q)), -1), (4,), eps=1e-12
                )
            elif arm == "L0b_euler_preln":
                qn = F.rms_norm(q, (4,), eps=1e-12)
                q = q + dt * torch.cat((torch.zeros_like(qn[..., :1]), _vf(qn)), -1)
            elif arm == "L1_lie_su2_euler":
                q = su2_exp_apply(_vf(q), q, dt)
            elif arm == "L4a_klein_torque_euler":
                q = su2_exp_apply(su2_geodesic_torque(_vf4(q), q, bound_klein=True), q, dt)
            elif arm in ("L4b_klein_torque_mk2", "L5_torque_so3_mk2"):
                om1 = su2_geodesic_torque(_vf4(q), q, bound_klein=True)
                mid = su2_exp_apply(om1, q, 0.5 * dt)
                q = su2_exp_apply(su2_geodesic_torque(_vf4(mid), mid, bound_klein=True), q, dt)
            elif arm == "L2_lie_su2_mk2":
                q = su2_exp_apply(_vf(su2_exp_apply(_vf(q), q, 0.5 * dt)), q, dt)
            else:
                q = sl2c_exp_apply(
                    _vf(q), 0.5 * torch.roll(q[..., 1:], 1, -2) - 0.3 * q[..., 1:], q, dt, 1.0
                )
        return q

    def _ref_arm(arm: ArmName) -> ArmName:
        if arm in ("L1_lie_su2_euler", "L2_lie_su2_mk2"):
            return "L2_lie_su2_mk2"
        if arm in ("L4a_klein_torque_euler", "L4b_klein_torque_mk2", "L5_torque_so3_mk2"):
            return "L4b_klein_torque_mk2"
        return arm

    ns, dts = [4, 8, 16, 32], [1.0 / n for n in (4, 8, 16, 32)]
    slopes = {
        arm: round(
            _slope(dts, [float((_int(arm, n) - _int(_ref_arm(arm), 512)).norm()) for n in ns]),
            4,
        )
        for arm in BENCH_ARMS
    }
    # Vérifications directes du couple géodésique (linéaire + borné Klein) et de `R(q) ∈ SO(3)`.
    vt = torch.randn(16, 8, 4, generator=gen, dtype=torch.float64)
    om_t = su2_geodesic_torque(vt, q0, bound_klein=False)
    om_huge = su2_geodesic_torque(F.normalize(vt, dim=-1) * 1e4, q0, bound_klein=True)
    eps = 1e-6
    dq_dt = (su2_exp_apply(om_t, q0, eps) - su2_exp_apply(om_t, q0, -eps)) / (2.0 * eps)
    v_tan = vt - (vt * q0).sum(dim=-1, keepdim=True) * q0
    v_perp = F.normalize(v_tan, dim=-1)
    q_tr = su2_exp_apply(
        (0.5 * math.pi) * su2_geodesic_torque(v_perp, q0, bound_klein=False), q0, 1.0
    )
    rot = su2_to_so3_matrix(q0)
    eye3 = torch.eye(3, dtype=torch.float64).expand_as(rot)
    geom_checks = {
        "torque_deriv_max_err": float((dq_dt - v_tan).abs().max()),
        "torque_transport_max_err": float((q_tr - v_perp).abs().max()),
        "klein_torque_max_norm_v1e4": float(om_huge.norm(dim=-1).max()),
        "klein_torque_bound_ok": float(om_huge.norm(dim=-1).max()) <= math.pi + 1e-12,
        "so3_orth_max_err": float((rot.transpose(-1, -2) @ rot - eye3).abs().max()),
        "so3_det_max_err": float((torch.linalg.det(rot) - 1.0).abs().max()),
        "so3_antipodal_max_err": float((su2_to_so3_matrix(-q0) - rot).abs().max()),
    }
    qc = F.normalize(torch.randn(512, 16, 4, generator=gen, dtype=torch.float64), dim=-1)
    omc = torch.randn(512, 16, 3, generator=gen, dtype=torch.float64) * 0.4
    t0, qs = time.perf_counter(), qc
    for _ in range(32):
        qs = su2_exp_apply(omc, qs, 0.05)
    t_seq, t1 = time.perf_counter() - t0, time.perf_counter()
    q1 = su2_exp_apply(omc, qc, 1.6)
    t_one = time.perf_counter() - t1
    return {
        "norm_errors_k256": norms,
        "geometry_checks_fp64": geom_checks,
        "ode_convergence_slopes": slopes,
        "commutative_collapse_k32": {
            "max_err_fp64": float((qs - q1).abs().max().item()),
            "seq_ms": round(t_seq * 1000.0, 3),
            "fused_ms": round(t_one * 1000.0, 3),
            "speedup": round(t_seq / max(t_one, 1e-9), 2),
        },
    }


def run_t1(m_nodes: int = 13, steps: int = 360) -> dict[str, object]:
    """Tâche `T1` : pointer chasing sur cycle hamiltonien `M=13` (`H=1..4 -> 6,8,12` + diag)."""
    cfg = LieDepthLoopConfig(vocab_size=m_nodes, d_model=64, n_heads=4, base_d_ff=128)
    eg = torch.Generator().manual_seed(9001)
    eval_sets = {h: _sample_cycle(256, m_nodes, h, eg) for h in (4, 6, 8, 12)}
    results: dict[str, object] = {}
    best_preds: dict[str, tuple[float, int, Tensor]] = {}
    for arm in BENCH_ARMS:
        runs, diags, n_params = [], [], 0
        for seed in SEEDS:
            torch.manual_seed(seed)
            m = LieDepthLoopModel(arm, cfg)
            n_params = count_parameters(m)
            gen, opt = (
                torch.Generator().manual_seed(1000 + seed * 97),
                torch.optim.AdamW(m.parameters(), lr=4e-3),
            )
            m.train()
            for s in range(steps):
                h = int(
                    torch.randint(1, min(4, 1 + s // (steps // 4)) + 1, (1,), generator=gen).item()
                )
                u, v, q0, _, ch = _sample_cycle(64, m_nodes, h, gen)
                loss = F.cross_entropy(
                    m.readout(m.forward_memory_trajectory(u, v, q0, h, 1.0)[-1].squeeze(1)),
                    ch[:, h],
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            met: dict[str, float] = {}
            with torch.no_grad():
                for h, (u, v, q0, _, ch) in eval_sets.items():
                    lg = m.readout(m.forward_memory_trajectory(u, v, q0, h, 1.0)[-1].squeeze(1))
                    met[f"acc_H{h}"] = round(float((lg.argmax(-1) == ch[:, h]).float().mean()), 4)
                u4, v4, q4, _, c4 = eval_sets[4]
                for mult in (2, 4):
                    lg = m.readout(
                        m.forward_memory_trajectory(u4, v4, q4, 4 * mult, 1.0 / mult)[-1].squeeze(1)
                    )
                    met[f"acc_H4_dt{1.0 / mult:.2f}"] = round(
                        float((lg.argmax(-1) == c4[:, 4]).float().mean()), 4
                    )
                u8, v8, q8, _, c8 = eval_sets[8]
                inter, fin, rep, kr, preds = [], [], [], [], []
                prev_t1: Tensor | None = None
                prev_p: Tensor | None = None
                for k, st in enumerate(m.forward_memory_trajectory(u8, v8, q8, 8, 1.0), 1):
                    probs = m.readout(st.squeeze(1)).softmax(-1)
                    tp, t1 = probs.max(-1)
                    preds.append(t1)
                    inter.append(round(float((t1 == c8[:, k]).float().mean()), 4))
                    fin.append(round(float((t1 == c8[:, 8]).float().mean()), 4))
                    if prev_t1 is not None and prev_p is not None:
                        same = t1 == prev_t1
                        rep.append(round(float((~same).float().mean()), 4))
                        kr.append(
                            round(
                                float(
                                    (same & (tp > prev_p.gather(-1, t1.unsqueeze(-1)).squeeze(-1)))
                                    .float()
                                    .mean()
                                ),
                                4,
                            )
                        )
                    prev_t1, prev_p = t1, probs
                dt050_step = [
                    round(
                        float((m.readout(st.squeeze(1)).argmax(-1) == c8[:, k]).float().mean()), 4
                    )
                    for k, st in enumerate(m.forward_memory_trajectory(u8, v8, q8, 8, 0.5), 1)
                ]
                p8 = torch.stack(preds, 1)
                if arm not in best_preds or met["acc_H8"] > best_preds[arm][0]:
                    best_preds[arm] = (met["acc_H8"], seed, p8)
            runs.append(met)
            diags.append(
                {
                    "intermediate_acc_k1_8": inter,
                    "final_acc_k1_8": fin,
                    "top1_replace_rate_k2_8": rep,
                    "top1_keep_raise_rate_k2_8": kr,
                    "dt050_step_acc_k1_8": dt050_step,
                }
            )
        md = {
            k: [round(sum(d[k][i] for d in diags) / len(diags), 4) for i in range(len(diags[0][k]))]
            for k in diags[0]
        }
        results[arm] = {
            "params": n_params,
            "per_seed": runs,
            "metrics_mean": _mean_dict(runs),
            "metrics_std": _std_dict(runs),
            "diag_H8_mean": md,
        }
    u8, v8, _, _, c8 = eval_sets[8]
    _, s_ref, pr = best_preds["L0b_euler_preln"]
    _, s_l1, pl1 = best_preds["L1_lie_su2_euler"]
    _, s_l4a, pl4a = best_preds["L4a_klein_torque_euler"]
    _, s_l4b, pl4b = best_preds["L4b_klein_torque_mk2"]
    ig, ib = _pick_idx(pl4a[:, -1] == c8[:, 8])
    fmt = lambda i: {
        "edges": [[int(u8[i, j]), int(v8[i, j])] for j in range(m_nodes)],
        "query": int(c8[i, 0]),
        "true_chain_k0_8": [int(x) for x in c8[i].tolist()],
        "expected_H8": int(c8[i, 8]),
        f"preds_L0b_seed{s_ref}_k1_8": [int(x) for x in pr[i].tolist()],
        f"preds_L1_seed{s_l1}_k1_8": [int(x) for x in pl1[i].tolist()],
        f"preds_L4a_seed{s_l4a}_k1_8": [int(x) for x in pl4a[i].tolist()],
        f"preds_L4b_seed{s_l4b}_k1_8": [int(x) for x in pl4b[i].tolist()],
    }
    return {
        "m_nodes": m_nodes,
        "steps": steps,
        "arms": results,
        "examples": {"good": fmt(ig), "bad": fmt(ib)},
    }


def run_t1b_multidt(m_nodes: int = 13, steps: int = 360) -> dict[str, object]:
    """Sonde `T1b_multidt` : entraînement mixte `dt ∈ {1.0, 0.5}` -> zéro-shot `dt=0.25` & `H=8`."""
    cfg = LieDepthLoopConfig(vocab_size=m_nodes, d_model=64, n_heads=4, base_d_ff=128)
    eg = torch.Generator().manual_seed(9004)
    eval_sets = {h: _sample_cycle(256, m_nodes, h, eg) for h in (4, 8)}
    arms: tuple[ArmName, ...] = (
        "L0b_euler_preln",
        "L4a_klein_torque_euler",
        "L4b_klein_torque_mk2",
    )
    results: dict[str, object] = {}
    best_preds: dict[str, tuple[float, int, Tensor]] = {}
    for arm in arms:
        runs, diags, n_params = [], [], 0
        for seed in SEEDS:
            torch.manual_seed(seed)
            m = LieDepthLoopModel(arm, cfg)
            n_params = count_parameters(m)
            gen, opt = (
                torch.Generator().manual_seed(1500 + seed * 97),
                torch.optim.AdamW(m.parameters(), lr=4e-3),
            )
            m.train()
            for s in range(steps):
                h = int(
                    torch.randint(1, min(4, 1 + s // (steps // 4)) + 1, (1,), generator=gen).item()
                )
                dt = 1.0 if int(torch.randint(0, 2, (1,), generator=gen).item()) == 0 else 0.5
                n_sub = round(h / dt)
                u, v, q0, _, ch = _sample_cycle(64, m_nodes, h, gen)
                loss = F.cross_entropy(
                    m.readout(m.forward_memory_trajectory(u, v, q0, n_sub, dt)[-1].squeeze(1)),
                    ch[:, h],
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            met: dict[str, float] = {}
            with torch.no_grad():
                u4, v4, q4, _, c4 = eval_sets[4]
                for dt_eval, mult in ((1.0, 1), (0.5, 2), (0.25, 4)):
                    traj = m.forward_memory_trajectory(u4, v4, q4, 4 * mult, dt_eval)
                    pred = m.readout(traj[-1].squeeze(1)).argmax(-1)
                    met[f"acc_H4_dt{dt_eval:.2f}"] = round(
                        float((pred == c4[:, 4]).float().mean()), 4
                    )
                    if mult == 4:
                        dt025_milestones = [
                            round(
                                float(
                                    (m.readout(traj[4 * j - 1].squeeze(1)).argmax(-1) == c4[:, j])
                                    .float()
                                    .mean()
                                ),
                                4,
                            )
                            for j in (1, 2, 3, 4)
                        ]
                        if arm not in best_preds or met["acc_H4_dt0.25"] > best_preds[arm][0]:
                            best_preds[arm] = (met["acc_H4_dt0.25"], seed, pred)
                u8, v8, q8, _, c8 = eval_sets[8]
                lg8 = m.readout(m.forward_memory_trajectory(u8, v8, q8, 8, 1.0)[-1].squeeze(1))
                met["acc_H8_dt1.00"] = round(float((lg8.argmax(-1) == c8[:, 8]).float().mean()), 4)
                dt050_step = [
                    round(
                        float((m.readout(st.squeeze(1)).argmax(-1) == c8[:, k]).float().mean()), 4
                    )
                    for k, st in enumerate(m.forward_memory_trajectory(u8, v8, q8, 8, 0.5), 1)
                ]
            runs.append(met)
            diags.append(
                {
                    "dt050_step_acc_k1_8": dt050_step,
                    "dt025_milestone_acc_H1_4": dt025_milestones,
                }
            )
        md = {
            k: [round(sum(d[k][i] for d in diags) / len(diags), 4) for i in range(len(diags[0][k]))]
            for k in diags[0]
        }
        results[arm] = {
            "params": n_params,
            "per_seed": runs,
            "metrics_mean": _mean_dict(runs),
            "metrics_std": _std_dict(runs),
            "diag_mean": md,
        }
    _, _, _, _, c4 = eval_sets[4]
    _, s_l0b, p_l0b = best_preds["L0b_euler_preln"]
    _, s_l4a, p_l4a = best_preds["L4a_klein_torque_euler"]
    _, s_l4b, p_l4b = best_preds["L4b_klein_torque_mk2"]
    ig, ib = _pick_idx(p_l4a == c4[:, 4])
    fmt = lambda i: {
        "query": int(c4[i, 0]),
        "true_chain_k0_4": [int(x) for x in c4[i].tolist()],
        "expected_H4": int(c4[i, 4]),
        f"pred_L0b_seed{s_l0b}_dt0.25": int(p_l0b[i]),
        f"pred_L4a_seed{s_l4a}_dt0.25": int(p_l4a[i]),
        f"pred_L4b_seed{s_l4b}_dt0.25": int(p_l4b[i]),
    }
    return {
        "m_nodes": m_nodes,
        "steps": steps,
        "dt_train": [1.0, 0.5],
        "arms": results,
        "examples_dt0.25": {"good": fmt(ig), "bad": fmt(ib)},
    }


def run_t2(steps: int = 320) -> dict[str, object]:
    """Tâche `T2` : composition non-abélienne `S_4` (`K=1..4 -> 8,12` + invariance `dt`)."""
    perms, mul = _build_s4_table()
    cfg = LieDepthLoopConfig(
        vocab_size=24, d_model=64, n_heads=4, base_d_ff=128, causal=False, conv_kernel=1
    )
    eg = torch.Generator().manual_seed(9002)
    eval_sets = {k: _sample_s4(256, k, mul, eg) for k in (4, 8, 12)}
    results: dict[str, object] = {}
    best_preds: dict[str, tuple[float, int, Tensor]] = {}
    for arm in BENCH_ARMS:
        runs, n_params = [], 0
        for seed in SEEDS:
            torch.manual_seed(seed)
            m = LieDepthLoopModel(arm, cfg)
            n_params = count_parameters(m)
            gen, opt = (
                torch.Generator().manual_seed(2000 + seed * 97),
                torch.optim.AdamW(m.parameters(), lr=3.5e-3),
            )
            m.train()
            for s in range(steps):
                k = int(
                    torch.randint(1, min(4, 1 + s // (steps // 4)) + 1, (1,), generator=gen).item()
                )
                toks, sg, ch = _sample_s4(64, k, mul, gen)
                loss = F.cross_entropy(m(toks, k, 1.0, step_tokens=sg)[:, 1, :], ch[:, k])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            met: dict[str, float] = {}
            with torch.no_grad():
                for k, (toks, sg, ch) in eval_sets.items():
                    pred = m(toks, k, 1.0, step_tokens=sg)[:, 1, :].argmax(-1)
                    met[f"acc_K{k}"] = round(float((pred == ch[:, k]).float().mean()), 4)
                    if k == 4 and (arm not in best_preds or met["acc_K4"] > best_preds[arm][0]):
                        best_preds[arm] = (met["acc_K4"], seed, pred)
                t4, sg4, c4 = eval_sets[4]
                for mult in (2, 4):
                    lg = m(t4, 4 * mult, 1.0 / mult, step_tokens=sg4.repeat_interleave(mult, 1))[
                        :, 1, :
                    ]
                    met[f"acc_K4_dt{1.0 / mult:.2f}"] = round(
                        float((lg.argmax(-1) == c4[:, 4]).float().mean()), 4
                    )
            runs.append(met)
        results[arm] = {
            "params": n_params,
            "per_seed": runs,
            "metrics_mean": _mean_dict(runs),
            "metrics_std": _std_dict(runs),
        }
    _, sg4, c4 = eval_sets[4]
    _, s_ref, pr = best_preds["L0a_euler_postln"]
    _, s_l4a, pl4a = best_preds["L4a_klein_torque_euler"]
    _, s_l4b, pl4b = best_preds["L4b_klein_torque_mk2"]
    ig, ib = _pick_idx(pl4a == c4[:, 4])
    fmt = lambda i: {
        "pi0_perm": list(perms[int(c4[i, 0])]),
        "generators": [list(perms[int(g)]) for g in sg4[i].tolist()],
        "expected_perm": list(perms[int(c4[i, 4])]),
        f"pred_L0a_seed{s_ref}_perm": list(perms[int(pr[i])]),
        f"pred_L4a_seed{s_l4a}_perm": list(perms[int(pl4a[i])]),
        f"pred_L4b_seed{s_l4b}_perm": list(perms[int(pl4b[i])]),
    }
    return {"steps": steps, "arms": results, "examples": {"good": fmt(ig), "bad": fmt(ib)}}


def run_t3(m_nodes: int = 13, steps: int = 300) -> dict[str, object]:
    """Tâche `T3` : greffe `W1_euler` vs `W1_torque_su2` sur `T1` causal (`H=1..4 -> 6,8`)."""
    eg = torch.Generator().manual_seed(9003)
    eval_sets = {h: _sample_cycle(160, m_nodes, h, eg) for h in (4, 6, 8)}
    results: dict[str, object] = {}
    best_preds: dict[str, tuple[float, int, Tensor]] = {}
    arms: tuple[W1ArmName, ...] = ("W1_euler", "W1_torque_su2")
    for arm in arms:
        runs, n_params = [], 0
        for seed in SEEDS:
            torch.manual_seed(seed)
            m = W1DepthLoopModel(arm, vocab_size=m_nodes + 1, d_model=64, n_heads=4, chunk_size=32)
            n_params = count_parameters(m)
            gen, opt = (
                torch.Generator().manual_seed(3000 + seed * 97),
                torch.optim.AdamW(m.parameters(), lr=3e-3),
            )
            m.train()
            for s in range(steps):
                h = int(
                    torch.randint(1, min(4, 1 + s // (steps // 4)) + 1, (1,), generator=gen).item()
                )
                _, _, _, seq, ch = _sample_cycle(48, m_nodes, h, gen)
                loss = F.cross_entropy(m(seq, h, 1.0)[:, -1, :m_nodes], ch[:, h])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            met: dict[str, float] = {}
            with torch.no_grad():
                for h, (_, _, _, seq, ch) in eval_sets.items():
                    pred = m(seq, h, 1.0)[:, -1, :m_nodes].argmax(-1)
                    met[f"acc_H{h}"] = round(float((pred == ch[:, h]).float().mean()), 4)
                    if h == 4 and (arm not in best_preds or met["acc_H4"] > best_preds[arm][0]):
                        best_preds[arm] = (met["acc_H4"], seed, pred)
                _, _, _, sq4, c4 = eval_sets[4]
                met["acc_H4_dt0.50"] = round(
                    float((m(sq4, 8, 0.5)[:, -1, :m_nodes].argmax(-1) == c4[:, 4]).float().mean()),
                    4,
                )
            runs.append(met)
        results[arm] = {
            "params": n_params,
            "per_seed": runs,
            "metrics_mean": _mean_dict(runs),
            "metrics_std": _std_dict(runs),
        }
    _, _, _, _, c4 = eval_sets[4]
    _, s_ref, pr = best_preds["W1_euler"]
    _, s_oth, po = best_preds["W1_torque_su2"]
    ig, ib = _pick_idx(po == c4[:, 4])
    fmt = lambda i: {
        "query": int(c4[i, 0]),
        "true_chain_k0_4": [int(x) for x in c4[i].tolist()],
        f"pred_W1_euler_seed{s_ref}": int(pr[i]),
        f"pred_W1_torque_su2_seed{s_oth}": int(po[i]),
    }
    return {
        "m_nodes": m_nodes,
        "steps": steps,
        "arms": results,
        "examples": {"good": fmt(ig), "bad": fmt(ib)},
    }


def main() -> None:
    torch.set_num_threads(4)
    t_s = time.perf_counter()
    print("[T0] invariants ODE/groupe...", flush=True)
    t0 = run_t0()
    print(f"  {time.perf_counter() - t_s:.1f}s | slopes={t0['ode_convergence_slopes']}", flush=True)
    print("[T1] pointer chasing cycle M=13 (3 graines, 5 bras)...", flush=True)
    t1 = run_t1()
    print(f"  {time.perf_counter() - t_s:.1f}s", flush=True)
    print("[T1b] sonde multi-dt mixte {1.0, 0.5} -> dt=0.25 zero-shot...", flush=True)
    t1b = run_t1b_multidt()
    print(f"  {time.perf_counter() - t_s:.1f}s", flush=True)
    print("[T2] groupe non-abelien S_4 (3 graines, 5 bras)...", flush=True)
    t2 = run_t2()
    print(f"  {time.perf_counter() - t_s:.1f}s", flush=True)
    print("[T3] greffe W1_euler vs W1_torque_su2 (3 graines, 300 pas)...", flush=True)
    t3 = run_t3()
    elapsed = time.perf_counter() - t_s
    payload: dict[str, object] = {
        "wall_time_s": round(elapsed, 2),
        "seeds": list(SEEDS),
        "T0_invariants": t0,
        "T1_pointer_chasing": t1,
        "T1b_multidt": t1b,
        "T2_s4_group": t2,
        "T3_w1_graft": t3,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[DONE] {elapsed:.2f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
