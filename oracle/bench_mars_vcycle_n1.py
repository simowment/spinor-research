"""Banc `N1` CPU contrôlé sur `clrs_sink_color` (`N=36`, 5 bras appariés ~237K params)."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from oracle import bench_clrs_fp as clrs
from oracle import exp_harness, geodesic_fixed_point
from oracle.sphere_vcycle_dm import (
    DMSphereConfig,
    SphereDMLoopedLM,
    VCycleFPConfig,
    VCycleUnifiedFPLM,
)

ArmName = Literal[
    "V0_modded_gpt_looped",
    "V1_unified_gk_fp",
    "V2_vcycle_wy_fp",
    "V3_dm_sphere_fp",
    "V4_sym_sphere_fp",
]
ARMS: tuple[ArmName, ...] = (
    "V0_modded_gpt_looped",
    "V1_unified_gk_fp",
    "V2_vcycle_wy_fp",
    "V3_dm_sphere_fp",
    "V4_sym_sphere_fp",
)
TASK: clrs.TaskName = "clrs_sink_color"
DEFAULT_OUT = ROOT / "experiments/research/results/bench_mars_vcycle_n1.json"
METRIC_KEYS: tuple[str, ...] = (
    "acc_id",
    "acc_id_adapt",
    "acc_ood",
    "acc_ood_adapt",
    "acc_k40_id",
    "acc_k40",
    "r_d_k",
)
LoopedBackbone = (
    geodesic_fixed_point.GeodesicFixedPointLM
    | geodesic_fixed_point.LoopedModdedGPTLM
    | SphereDMLoopedLM
    | VCycleUnifiedFPLM
)


class _CLRSWrapper(nn.Module):
    """Réutilise `RecordEncoder` de `bench_clrs_fp` sur les 5 backbones bouclés."""

    def __init__(self, backbone: LoopedBackbone, d_model: int, lam_fp: float = 0.05) -> None:
        super().__init__()
        self.encoder = clrs.RecordEncoder(clrs.N_NODES + 1, clrs.N_CLASSES + 1, d_model)
        self.backbone, self.lam_fp = backbone, lam_fp

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_queries(
        self, records: Tensor, k_iters: int, grad_iters: int
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        eq = self.backbone.forward_equilibrium(
            k_iters=k_iters, grad_iters=grad_iters, inputs_embeds=self.encoder(records)
        )
        lp = eq.logits_prev[:, -clrs.N_QUERIES :] if eq.logits_prev is not None else None
        vl = (
            eq.vel_sq_last[:, -clrs.N_QUERIES :].mean()
            if eq.vel_sq_last is not None
            else eq.final_vel
        )
        vp = eq.vel_sq_prev[:, -clrs.N_QUERIES :].mean() if eq.vel_sq_prev is not None else vl
        return eq.logits[:, -clrs.N_QUERIES :], lp, 0.5 * (vp + vl)

    @torch.no_grad()
    def forward_adaptive(
        self, records: Tensor, k_max: int, eps_halt: float
    ) -> geodesic_fixed_point.AdaptiveOutput:
        t = int(records.shape[1])
        q = torch.arange(t - clrs.N_QUERIES, t, device=records.device).expand(
            int(records.shape[0]), -1
        )
        return self.backbone.forward_adaptive(
            k_min=2,
            k_max=k_max,
            eps_halt=eps_halt,
            query_pos=q,
            inputs_embeds=self.encoder(records),
        )


def build_arm(arm: ArmName, seed: int) -> _CLRSWrapper:
    """Construit l'un des 5 bras CPU alignés sur `build_arm` de `bench_clrs_fp` (~237K params)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if arm == "V0_modded_gpt_looped":
            bb = clrs.build_arm("M1_modded_gpt_looped", seed, "cpu", False).backbone
            assert isinstance(bb, geodesic_fixed_point.LoopedModdedGPTLM)
            return _CLRSWrapper(bb, d_model=96)
        if arm == "V1_unified_gk_fp":
            bb = clrs.build_arm("M3_unified_gk_fp", seed, "cpu", False).backbone
            assert isinstance(bb, geodesic_fixed_point.GeodesicFixedPointLM)
            return _CLRSWrapper(bb, d_model=96)
        if arm == "V2_vcycle_wy_fp":
            return _CLRSWrapper(
                VCycleUnifiedFPLM(
                    VCycleFPConfig(vocab_size=clrs.N_CLASSES, d_ff=264, block_size=4)
                ),
                d_model=96,
            )
        cfg = DMSphereConfig(
            vocab_size=clrs.N_CLASSES, d_ff=408, use_dm=(arm == "V3_dm_sphere_fp"), dm_rank=4
        )
        return _CLRSWrapper(SphereDMLoopedLM(cfg), d_model=96)


def _train_and_eval(
    arm: ArmName,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
    eval_sets: dict[int, clrs.Batch],
    cal_batch: clrs.Batch,
) -> dict[str, object]:
    model = build_arm(arm, seed).to(device)
    opt = exp_harness.build_adamw_groups(model, lr=args.lr, weight_decay=0.01)
    rng, t0, last_loss = random.Random(seed + 17), time.perf_counter(), 0.0
    model.train()
    for step in range(args.steps):
        f = step / float(max(1, args.steps))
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
        b = clrs.sample_batch(TASK, n_a, q_d, args.batch_size, rng, q_max_d=q_d)
        rec, tgt = b.records.to(device), b.targets.to(device)
        lr_now = exp_harness.cosine_lr(step, args.steps, args.lr, warmup_frac=0.08, min_ratio=0.1)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        lq, lp, vel_q = model.forward_queries(rec, k_it, min(k_it, 6))
        ce = F.cross_entropy(lq.reshape(-1, clrs.N_CLASSES), tgt.reshape(-1))
        if lp is not None:
            ce = 0.5 * (ce + F.cross_entropy(lp.reshape(-1, clrs.N_CLASSES), tgt.reshape(-1)))
        loss = ce + model.lam_fp * vel_q
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
        if (step + 1) % 200 == 0:
            print(
                f"    [{arm} s={seed}] step {step + 1}/{args.steps} loss={last_loss:.3f} ({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )

    model.eval()
    with torch.no_grad():
        cal_vel = (
            model.forward_adaptive(cal_batch.records.to(device), 11, 0.0).vel_trace[-1].float()
        )
        eps_halt = float(torch.quantile(cal_vel, 0.90).item())
    acc_k: dict[str, float] = {}
    acc_ad: dict[str, float] = {}
    kh_map: dict[str, float] = {}
    k40_id: list[float] = []
    k40_ood: list[float] = []
    ds_all: list[float] = []
    ks_all: list[float] = []
    good_ex: dict[str, object] | None = None
    bad_ex: dict[str, object] | None = None
    with torch.no_grad():
        for d, b in eval_sets.items():
            rec, slot = b.records.to(device), b.target_slot.to(device)
            idx = torch.arange(int(b.targets.shape[0]))
            gold, idx_d = b.targets[idx, b.target_slot], idx.to(device)
            pk = model.forward_queries(rec, args.k_eval, 0)[0].float()[idx_d, slot].argmax(-1).cpu()
            ad = model.forward_adaptive(rec, args.k_adapt_max, eps_halt)
            p40 = model.forward_queries(rec, 40, 0)[0].float()[idx_d, slot].argmax(-1).cpu()
            preds = ad.logits[:, -clrs.N_QUERIES :].float()[idx_d, slot].argmax(-1).cpu()
            kc = ad.k_used.cpu()
            acc_k[f"d{d}"] = round(float((pk == gold).float().mean().item()), 4)
            acc_ad[f"d{d}"] = round(float((preds == gold).float().mean().item()), 4)
            kh_map[f"d{d}"] = round(float(kc.float().mean().item()), 3)
            ds_all.extend([float(d)] * len(gold))
            ks_all.extend(float(v) for v in kc.tolist())
            (k40_id if d in clrs.ID_DEPTHS else k40_ood).append(
                float((p40 == gold).float().mean().item())
            )
            for i in range(len(gold)):
                ok = bool(preds[i].item() == gold[i].item())
                if (ok and good_ex is None) or (not ok and bad_ex is None):
                    ex: dict[str, object] = {
                        "depth": d,
                        "prompt": clrs.decode_prompt(
                            TASK, b.records[i].tolist(), int(b.target_slot[i].item())
                        ),
                        "expected": int(gold[i].item()),
                        "predicted": int(preds[i].item()),
                        "k_halt": int(kc[i].item()),
                    }
                    good_ex, bad_ex = (ex, bad_ex) if ok else (good_ex, ex)

    aid = sum(acc_k[f"d{d}"] for d in clrs.ID_DEPTHS) / len(clrs.ID_DEPTHS)
    aid_ad = sum(acc_ad[f"d{d}"] for d in clrs.ID_DEPTHS) / len(clrs.ID_DEPTHS)
    aod = sum(acc_k[f"d{d}"] for d in clrs.OOD_DEPTHS) / len(clrs.OOD_DEPTHS)
    aod_ad = sum(acc_ad[f"d{d}"] for d in clrs.OOD_DEPTHS) / len(clrs.OOD_DEPTHS)
    ak40_id, ak40, rdk = (
        sum(k40_id) / len(k40_id),
        sum(k40_ood) / len(k40_ood),
        exp_harness.pearson_r(ds_all, ks_all),
    )
    elapsed = time.perf_counter() - t0
    print(
        f"  {arm:20s} | s={seed} | p={model.num_parameters():,} | loss={last_loss:.3f} | ID={aid:.3f} (ad={aid_ad:.3f}) OOD={aod:.3f} K40_id={ak40_id:.3f} K40_ood={ak40:.3f} r(d,K)={rdk:.3f} | {elapsed:.1f}s",
        flush=True,
    )
    return {
        "seed": seed,
        "params": model.num_parameters(),
        "final_loss": round(last_loss, 4),
        "acc_id": round(aid, 4),
        "acc_id_adapt": round(aid_ad, 4),
        "acc_ood": round(aod, 4),
        "acc_ood_adapt": round(aod_ad, 4),
        "acc_k40_id": round(ak40_id, 4),
        "acc_k40": round(ak40, 4),
        "r_d_k": round(rdk, 4),
        "eps_halt": round(eps_halt, 6),
        "acc_kmax": acc_k,
        "acc_adapt": acc_ad,
        "k_halt": kh_map,
        "good_example": good_ex,
        "bad_example": bad_ex,
        "elapsed_s": round(elapsed, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--seeds", default="0")
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--n-eval", type=int, default=64)
    p.add_argument("--k-eval", type=int, default=18)
    p.add_argument("--k-adapt-max", type=int, default=28)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    device, seeds = torch.device("cpu"), [int(s) for s in args.seeds.split(",") if s.strip()]
    arms: list[ArmName] = [a for a in ARMS if a in args.arms.split(",")]
    exp_harness.seed_all(seeds[0])
    eval_sets = {
        d: clrs.sample_batch(
            TASK,
            clrs.N_NODES,
            d,
            args.n_eval,
            random.Random(10_000 + d),
            exact_depth=True,
            is_eval=True,
        )
        for d in clrs.ALL_DEPTHS
    }
    cal_batch = clrs.sample_batch(
        TASK, clrs.N_NODES, max(clrs.ID_DEPTHS), args.n_eval, random.Random(20_000)
    )
    arm_res = {
        arm: {
            "runs": (
                runs := [_train_and_eval(arm, s, args, device, eval_sets, cal_batch) for s in seeds]
            ),
            **{k: exp_harness.mean_std([float(str(r[k])) for r in runs]) for k in METRIC_KEYS},
        }
        for arm in arms
    }
    payload: dict[str, object] = {
        "config": {
            "task": TASK,
            "device": "cpu",
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seeds": seeds,
            "n_eval": args.n_eval,
            "k_eval": args.k_eval,
            "k_adapt_max": args.k_adapt_max,
            "n_nodes": clrs.N_NODES,
            "n_queries": clrs.N_QUERIES,
            "seq_len": clrs.N_NODES + clrs.N_QUERIES,
            "id_depths": list(clrs.ID_DEPTHS),
            "ood_depths": list(clrs.OOD_DEPTHS),
        },
        "shortcuts": clrs.audit_shortcuts(TASK, eval_sets),
        "arms": arm_res,
    }
    exp_harness.save_strict_json(args.out, payload)
    print(f"Sauvegardé : {args.out}")


if __name__ == "__main__":
    main()
