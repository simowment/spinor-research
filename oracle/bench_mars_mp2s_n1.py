"""Banc `N1` CPU contrôlé : `AdamW` vs `WSD 1-sqrt` vs `MP-2S` sur `clrs_sink_color`."""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from oracle import bench_clrs_fp as clrs
from oracle import exp_harness
from oracle.mp2s_optimizer import MP2SHybridOptimizer, wsd_1sqrt_lr

CondName = Literal["adamw_cos", "adamw_wsd", "mp2s_cos", "mp2s_wsd"]
CONDS: tuple[CondName, ...] = ("adamw_cos", "adamw_wsd", "mp2s_cos", "mp2s_wsd")
ARMS: tuple[clrs.ArmName, ...] = ("M1_modded_gpt_looped", "M3_unified_gk_fp")
DEFAULT_OUT = ROOT / "experiments/research/results/bench_mars_mp2s_n1.json"


def _step_lr(cond: CondName, step: int, total: int, base_lr: float) -> float:
    if cond.endswith("_wsd"):
        return wsd_1sqrt_lr(
            step, total, base_lr, warmup_frac=0.05, quench_start=0.80, min_ratio=0.1
        )
    return exp_harness.cosine_lr(step, total, base_lr, warmup_frac=0.08, min_ratio=0.1)


def _run_job(
    job: tuple[clrs.ArmName, CondName, int, int, int, float, int, int, float, float, int, bool],
) -> tuple[clrs.ArmName, CondName, dict[str, object]]:
    (
        arm,
        cond,
        seed,
        steps,
        batch_size,
        lr,
        n_eval,
        k_eval,
        rms_mult,
        mat_lr_mult,
        refresh_every,
        single_thread,
    ) = job
    if single_thread:
        torch.set_num_threads(1)
    exp_harness.seed_all(seed)
    eval_sets = {
        d: clrs.sample_batch(
            "clrs_sink_color",
            clrs.N_NODES,
            d,
            n_eval,
            random.Random(10_000 + d),
            exact_depth=True,
            is_eval=True,
        )
        for d in clrs.ALL_DEPTHS
    }
    model = clrs.build_arm(arm, seed, "cpu", False)
    use_mp2s = cond.startswith("mp2s_")
    mp2s = (
        MP2SHybridOptimizer(
            model,
            lr=lr,
            weight_decay=0.01,
            rms_mult=rms_mult,
            mat_lr_mult=mat_lr_mult,
            refresh_every=refresh_every,
        )
        if use_mp2s
        else None
    )
    adam = (
        None
        if use_mp2s
        else exp_harness.build_adamw_groups(model, lr=lr, weight_decay=0.01, fused=False)
    )
    rng, t0, last_loss = random.Random(seed + 17), time.perf_counter(), 0.0
    model.train()
    for step in range(steps):
        f = step / float(max(1, steps))
        n_a, q_d, k_it = (
            (8, 1, 3)
            if f < 0.20
            else (12, 2, 4)
            if f < 0.35
            else (16, 3, 5)
            if f < 0.50
            else (24, 4, 6)
            if f < 0.70
            else (clrs.N_NODES, 5, rng.randint(6, 8))
        )
        b = clrs.sample_batch("clrs_sink_color", n_a, q_d, batch_size, rng, q_max_d=q_d)
        cur_lr = _step_lr(cond, step, steps, lr)
        if mp2s is not None:
            mp2s.zero_grad(set_to_none=True)
        else:
            assert adam is not None
            for pg in adam.param_groups:
                pg["lr"] = cur_lr
            adam.zero_grad(set_to_none=True)
        lq, lp, vel_q = model.forward_queries(b.records, k_it, min(k_it, 6))
        ce = F.cross_entropy(lq.reshape(-1, clrs.N_CLASSES), b.targets.reshape(-1))
        if lp is not None:
            ce = 0.5 * (ce + F.cross_entropy(lp.reshape(-1, clrs.N_CLASSES), b.targets.reshape(-1)))
        loss = ce + model.lam_fp * vel_q
        torch.autograd.backward(loss)
        if mp2s is not None:
            mp2s.step(lr=cur_lr)
        else:
            assert adam is not None
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            adam.step()
        last_loss = float(loss.item())
    model.eval()
    acc_k: dict[str, float] = {}
    good_ex: dict[str, object] | None = None
    bad_ex: dict[str, object] | None = None
    with torch.no_grad():
        for d, b in eval_sets.items():
            idx = torch.arange(int(b.targets.shape[0]))
            gold = b.targets[idx, b.target_slot]
            preds = (
                model.forward_queries(b.records, k_eval, 0)[0]
                .float()[idx, b.target_slot]
                .argmax(-1)
            )
            acc_k[f"d{d}"] = round(float((preds == gold).float().mean().item()), 4)
            for i in range(len(gold)):
                ok = bool(preds[i].item() == gold[i].item())
                if (ok and good_ex is None) or (not ok and bad_ex is None):
                    ex: dict[str, object] = {
                        "depth": d,
                        "prompt": clrs.decode_prompt(
                            "clrs_sink_color", b.records[i].tolist(), int(b.target_slot[i].item())
                        ),
                        "expected": int(gold[i].item()),
                        "predicted": int(preds[i].item()),
                    }
                    good_ex, bad_ex = (ex, bad_ex) if ok else (good_ex, ex)
    aid = sum(acc_k[f"d{d}"] for d in clrs.ID_DEPTHS) / len(clrs.ID_DEPTHS)
    aod = sum(acc_k[f"d{d}"] for d in clrs.OOD_DEPTHS) / len(clrs.OOD_DEPTHS)
    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"  {arm} | {cond:9s} | s={seed} | loss={last_loss:.3f} | ID={aid:.3f} OOD={aod:.3f} | {elapsed:.1f}s",
        flush=True,
    )
    return (
        arm,
        cond,
        {
            "seed": seed,
            "params": model.num_parameters(),
            "final_loss": round(last_loss, 4),
            "acc_id": round(aid, 4),
            "acc_ood": round(aod, 4),
            "acc_kmax": acc_k,
            "good_example": good_ex,
            "bad_example": bad_ex,
            "elapsed_s": elapsed,
        },
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--n-eval", type=int, default=128)
    p.add_argument("--k-eval", type=int, default=18)
    p.add_argument("--rms-mult", type=float, default=0.20)
    p.add_argument("--mat-lr-mult", type=float, default=1.0)
    p.add_argument("--refresh-every", type=int, default=5)
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    p.add_argument("--conds", default=",".join(CONDS))
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    conds: list[CondName] = [c for c in CONDS if c in args.conds.split(",")]
    steps, batch_size, lr = int(args.steps), int(args.batch_size), float(args.lr)
    n_eval, k_eval, workers = int(args.n_eval), int(args.k_eval), int(args.workers)
    rms_mult, mat_lr_mult = float(args.rms_mult), float(args.mat_lr_mult)
    refresh_every = int(args.refresh_every)
    arms_order: tuple[clrs.ArmName, ...] = ("M3_unified_gk_fp", "M1_modded_gpt_looped")
    jobs = [
        (
            arm,
            cond,
            s,
            steps,
            batch_size,
            lr,
            n_eval,
            k_eval,
            rms_mult,
            mat_lr_mult,
            refresh_every,
            workers > 1,
        )
        for arm in arms_order
        for cond in conds
        for s in seeds
    ]
    t_all = time.perf_counter()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_run_job, jobs))
    else:
        rows = [_run_job(j) for j in jobs]
    results: dict[str, dict[str, object]] = {}
    for arm in ARMS:
        arm_res: dict[str, object] = {}
        for cond in conds:
            runs = sorted(
                (r for a, c, r in rows if a == arm and c == cond), key=lambda r: int(str(r["seed"]))
            )
            arm_res[cond] = {
                "runs": runs,
                **{
                    k: exp_harness.mean_std([float(str(r[k])) for r in runs])
                    for k in ("acc_id", "acc_ood", "final_loss")
                },
            }
        results[arm] = arm_res
    payload: dict[str, object] = {
        "config": {
            "task": "clrs_sink_color",
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seeds": seeds,
            "n_eval": args.n_eval,
            "k_eval": args.k_eval,
            "rms_mult": args.rms_mult,
            "mat_lr_mult": args.mat_lr_mult,
            "refresh_every": args.refresh_every,
            "workers": args.workers,
            "total_wall_s": round(time.perf_counter() - t_all, 2),
        },
        "arms": results,
    }
    exp_harness.save_strict_json(args.out, payload)
    print(f"Sauvegardé : {args.out} ({time.perf_counter() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
