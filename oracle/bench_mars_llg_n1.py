"""Banc `N1` CPU : `Cayley–Möbius LLG` (`S^{31}`, `S^2`, Möbius seul) vs `Gnomonic-Klein`."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from oracle import bench_clrs_fp as clrs
from oracle import cayley_mobius_llg as llg
from oracle import exp_harness, geodesic_fixed_point, unified_od_lm

LLGArm = Literal["B0_gk_fp", "B1_llg_s31", "B2_llg_s2", "B3_mobius_only"]
LLG_ARMS: tuple[LLGArm, ...] = ("B0_gk_fp", "B1_llg_s31", "B2_llg_s2", "B3_mobius_only")
TASK: clrs.TaskName = "clrs_sink_color"
DEFAULT_OUT = ROOT / "experiments/research/results/bench_mars_llg_n1.json"


def build_llg_arm(arm: LLGArm, seed: int) -> clrs.CLRSModel:
    """Construit l'un des 4 bras appariés (`d_model=96`, `n_heads=3`, `d_ff=360`, 2 blocs)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if arm == "B0_gk_fp":
            return clrs.build_arm("M3_unified_gk_fp", seed, "cpu", use_triton=False)
        d_s = 3 if arm == "B2_llg_s2" else 32
        cfg = geodesic_fixed_point.GeodesicFPConfig(
            clrs.N_CLASSES, 96, 2, 3, 360, d_s, chunk_size=32, parallel_block=False,
            use_x0_skip=True, dt_step=0.5, lam_fp=0.05, use_triton=False, use_conv=False,
        )  # fmt: skip
        bb: geodesic_fixed_point.GeodesicFixedPointLM = llg.LLGGeodesicFixedPointLM(
            cfg, use_precession=(arm != "B3_mobius_only")
        )
        for blk in bb.blocks:
            assert isinstance(blk, unified_od_lm.UnifiedODBlock) and blk.lam_0 is not None
            with torch.no_grad():
                # Invariant en d_s (`||v|| ∝ sqrt(d_s)`, `||x0|| = 1`) : ratio ancre identique S²/S³¹.
                blk.lam_0.fill_(0.1 * blk.scale_rms / 32.0)
        return clrs.CLRSModel(bb, 96, lam_fp=0.05)


def _train_eval_one(
    arm: LLGArm, seed: int, args: argparse.Namespace,
    eval_sets: dict[int, clrs.Batch], cal_batch: clrs.Batch,
) -> dict[str, object]:  # fmt: skip
    model = build_llg_arm(arm, seed)
    assert isinstance(model.backbone, geodesic_fixed_point.GeodesicFixedPointLM)
    opt = exp_harness.build_adamw_groups(model, lr=args.lr, weight_decay=0.01)
    rng, t0, last_loss = random.Random(seed + 17), time.perf_counter(), 0.0
    model.train()
    for step in range(args.steps):
        f = step / float(max(1, args.steps))
        n_a, q_d, k_it = (8, 1, 3) if f < 0.2 else (12, 2, 4) if f < 0.35 else (16, 3, 5) if f < 0.5 else (24, 4, 6) if f < 0.7 else (clrs.N_NODES, 5, rng.randint(6, 8))  # fmt: skip
        b = clrs.sample_batch(TASK, n_a, q_d, args.batch_size, rng, q_max_d=q_d)
        lr_cur = exp_harness.cosine_lr(step, args.steps, args.lr, warmup_frac=0.08, min_ratio=0.1)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        opt.zero_grad(set_to_none=True)
        lq, lp, vel_q = model.forward_queries(b.records, k_it, min(k_it, 6))
        ce = F.cross_entropy(lq.reshape(-1, clrs.N_CLASSES), b.targets.reshape(-1))
        if lp is not None:
            ce = 0.5 * (ce + F.cross_entropy(lp.reshape(-1, clrs.N_CLASSES), b.targets.reshape(-1)))
        loss = ce + model.lam_fp * vel_q
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())

    model.eval()
    with torch.no_grad():
        cal_vel = model.forward_adaptive(cal_batch.records, 11, 0.0).vel_trace[-1]
        eps_halt = float(torch.quantile(cal_vel.detach().float(), 0.90).item())
        acc_k, acc_ad, kh_map = {}, {}, {}
        k40_id: list[float] = []
        k40_ood: list[float] = []
        ds_all: list[float] = []
        ks_all: list[float] = []
        drift_k40, good_ex, bad_ex = 0.0, None, None
        for d, b in eval_sets.items():
            idx = torch.arange(int(b.targets.shape[0]))
            gold = b.targets[idx, b.target_slot]
            pk = model.forward_queries(b.records, args.k_eval, 0)[0].float()[idx, b.target_slot].argmax(-1)  # fmt: skip
            ad = model.forward_adaptive(b.records, args.k_adapt_max, eps_halt)
            eq40 = model.backbone.forward_equilibrium(
                k_iters=40, grad_iters=0, inputs_embeds=model.encoder(b.records)
            )
            p40 = eq40.logits[:, -clrs.N_QUERIES :].float()[idx, b.target_slot].argmax(-1)
            drift_k40 = max(drift_k40, float(eq40.max_sphere_drift or 0.0))
            preds = ad.logits[:, -clrs.N_QUERIES :].float()[idx, b.target_slot].argmax(-1)
            kc = ad.k_used
            acc_k[f"d{d}"] = round(float((pk == gold).float().mean().item()), 4)
            acc_ad[f"d{d}"] = round(float((preds == gold).float().mean().item()), 4)
            kh_map[f"d{d}"] = round(float(kc.float().mean().item()), 3)
            ds_all.extend([float(d)] * len(gold))
            ks_all.extend(float(v) for v in kc.tolist())
            (k40_id if d in clrs.ID_DEPTHS else k40_ood).append(float((p40 == gold).float().mean().item()))  # fmt: skip
            for i in range(len(gold)):
                ok = bool(preds[i].item() == gold[i].item())
                if (ok and good_ex is None) or (not ok and bad_ex is None):
                    ex: dict[str, object] = {
                        "depth": d,
                        "prompt": clrs.decode_prompt(TASK, b.records[i].tolist(), int(b.target_slot[i].item())),
                        "expected": int(gold[i].item()), "predicted": int(preds[i].item()), "k_halt": int(kc[i].item()),
                    }  # fmt: skip
                    good_ex, bad_ex = (ex, bad_ex) if ok else (good_ex, ex)

    aid, aod = sum(acc_k[f"d{d}"] for d in clrs.ID_DEPTHS) / len(clrs.ID_DEPTHS), sum(acc_k[f"d{d}"] for d in clrs.OOD_DEPTHS) / len(clrs.OOD_DEPTHS)  # fmt: skip
    aid_ad, aod_ad = sum(acc_ad[f"d{d}"] for d in clrs.ID_DEPTHS) / len(clrs.ID_DEPTHS), sum(acc_ad[f"d{d}"] for d in clrs.OOD_DEPTHS) / len(clrs.OOD_DEPTHS)  # fmt: skip
    ak40_id, ak40_ood = sum(k40_id) / len(k40_id), sum(k40_ood) / len(k40_ood)
    rdk, elapsed = exp_harness.pearson_r(ds_all, ks_all), time.perf_counter() - t0
    print(
        f"  {arm} | s={seed} | p={model.num_parameters():,} | loss={last_loss:.3f} | "
        f"ID={aid:.3f} ID_ad={aid_ad:.3f} OOD={aod:.3f} K40_id={ak40_id:.3f} "
        f"drift={drift_k40:.2e} r(d,K)={rdk:.3f} | {elapsed:.1f}s", flush=True,
    )  # fmt: skip
    return {
        "seed": seed, "params": model.num_parameters(), "final_loss": round(last_loss, 4),
        "acc_id": round(aid, 4), "acc_id_adapt": round(aid_ad, 4),
        "acc_ood": round(aod, 4), "acc_ood_adapt": round(aod_ad, 4),
        "acc_k40_id": round(ak40_id, 4), "acc_k40_ood": round(ak40_ood, 4),
        "drift_k40": drift_k40, "r_d_k": round(rdk, 4), "eps_halt": round(eps_halt, 6),
        "acc_kmax": acc_k, "acc_adapt": acc_ad, "k_halt": kh_map,
        "good_example": good_ex, "bad_example": bad_ex, "elapsed_s": round(elapsed, 2),
    }  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--arms", default=",".join(LLG_ARMS))
    p.add_argument("--n-eval", type=int, default=128)
    p.add_argument("--k-eval", type=int, default=18)
    p.add_argument("--k-adapt-max", type=int, default=28)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms: list[LLGArm] = [a for a in LLG_ARMS if a in args.arms.split(",")]
    exp_harness.seed_all(seeds[0])
    eval_sets = {
        d: clrs.sample_batch(TASK, clrs.N_NODES, d, args.n_eval, random.Random(10_000 + d), exact_depth=True, is_eval=True)
        for d in clrs.ALL_DEPTHS
    }  # fmt: skip
    cal_batch = clrs.sample_batch(TASK, clrs.N_NODES, max(clrs.ID_DEPTHS), args.n_eval, random.Random(20_000))  # fmt: skip
    ks = ("acc_id", "acc_id_adapt", "acc_ood", "acc_k40_id", "drift_k40", "r_d_k")
    arm_res: dict[str, object] = {}
    for arm in arms:
        runs = [_train_eval_one(arm, s, args, eval_sets, cal_batch) for s in seeds]
        arm_res[arm] = {
            "runs": runs,
            **{k: exp_harness.mean_std([float(str(r[k])) for r in runs], 6) for k in ks},
        }
    exp_harness.save_strict_json(args.out, {
        "config": {
            "task": TASK, "device": "cpu", "steps": args.steps, "batch_size": args.batch_size,
            "lr": args.lr, "seeds": seeds, "n_nodes": clrs.N_NODES, "n_eval": args.n_eval,
            "k_eval": args.k_eval, "k_adapt_max": args.k_adapt_max,
        },
        "shortcuts": clrs.audit_shortcuts(TASK, eval_sets), "arms": arm_res,
    })  # fmt: skip
    print(f"Sauvegardé : {args.out}", flush=True)


if __name__ == "__main__":
    main()
