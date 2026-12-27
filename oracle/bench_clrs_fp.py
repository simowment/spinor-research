"""Banc CLRS multi-sauts à point fixe (`N=36`, `Q=8`, `T=44`, 4 bras appariés)."""

from __future__ import annotations

import argparse
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from oracle import exp_harness, geodesic_fixed_point, unified_od_lm

TaskName = Literal["clrs_sink_color", "clrs_chain_mod"]
ArmName = Literal["M0_modded_gpt_fixed", "M1_modded_gpt_looped", "M2_unified_gk_fixed", "M3_unified_gk_fp"]  # fmt: skip
TASKS: tuple[TaskName, ...] = ("clrs_sink_color", "clrs_chain_mod")
ARMS: tuple[ArmName, ...] = ("M0_modded_gpt_fixed", "M1_modded_gpt_looped", "M2_unified_gk_fixed", "M3_unified_gk_fp")  # fmt: skip
N_NODES, N_CLASSES, N_QUERIES = 36, 8, 8
Q_SENT, NO_VAL = N_NODES, N_CLASSES
ID_DEPTHS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
OOD_DEPTHS: tuple[int, ...] = (7, 10, 14, 16)
ALL_DEPTHS: tuple[int, ...] = (*ID_DEPTHS, *OOD_DEPTHS)
DEFAULT_OUT = ROOT / "experiments/research/results/bench_clrs_fp_n1.json"


@dataclass(frozen=True)
class Batch:
    """Lot dense `Q=8` (`records [B, N+8, 3]`, `targets [B, 8]`, `target_slot [B]`)."""

    records: Tensor
    targets: Tensor
    target_slot: Tensor


class RecordEncoder(nn.Module):
    """Encodeur CLRS partagé : `cat(emb_node(src), emb_node(dst)) + emb_val(val)`."""

    def __init__(self, n_nodes: int, n_vals: int, d_model: int) -> None:
        super().__init__()
        self.emb_node = nn.Embedding(n_nodes, d_model // 2)
        self.emb_val = nn.Embedding(n_vals, d_model)
        nn.init.normal_(self.emb_node.weight, std=0.02)
        nn.init.normal_(self.emb_val.weight, std=0.02)

    def forward(self, records: Tensor) -> Tensor:
        pair = torch.cat((self.emb_node(records[..., 0]), self.emb_node(records[..., 1])), dim=-1)
        out: Tensor = pair + self.emb_val(records[..., 2])
        return out


class CLRSModel(nn.Module):
    """Enveloppe `RecordEncoder` + backbone (`M0..M3`) garantissant un encodage identique."""

    def __init__(self, backbone: nn.Module, d_model: int, lam_fp: float = 0.05) -> None:
        super().__init__()
        self.encoder = RecordEncoder(N_NODES + 1, N_CLASSES + 1, d_model)
        self.backbone, self.lam_fp = backbone, lam_fp
        self.is_looped = isinstance(backbone, (geodesic_fixed_point.GeodesicFixedPointLM, geodesic_fixed_point.LoopedModdedGPTLM))  # fmt: skip

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_queries(self, records: Tensor, k_iters: int, grad_iters: int) -> tuple[Tensor, Tensor | None, Tensor]:  # fmt: skip
        emb: Tensor = self.encoder(records)
        if self.is_looped:
            assert isinstance(self.backbone, (geodesic_fixed_point.GeodesicFixedPointLM, geodesic_fixed_point.LoopedModdedGPTLM))  # fmt: skip
            eq = self.backbone.forward_equilibrium(k_iters=k_iters, grad_iters=grad_iters, inputs_embeds=emb)  # fmt: skip
            lp = eq.logits_prev[:, -N_QUERIES:] if eq.logits_prev is not None else None
            vl = eq.vel_sq_last[:, -N_QUERIES:].mean() if eq.vel_sq_last is not None else eq.final_vel  # fmt: skip
            vp = eq.vel_sq_prev[:, -N_QUERIES:].mean() if eq.vel_sq_prev is not None else vl
            return eq.logits[:, -N_QUERIES:], lp, 0.5 * (vp + vl)
        if isinstance(self.backbone, unified_od_lm.UnifiedODLM):
            x0 = st = self.backbone._init_state(emb)
            for blk in self.backbone.blocks:
                st, _ = blk(st, dt=self.backbone.cfg.eff_dt, x0=x0)
            logits: Tensor = self.backbone.head(self.backbone._readout(st, (int(emb.shape[0]), int(emb.shape[1]))))  # fmt: skip
        else:
            assert isinstance(self.backbone, unified_od_lm.ModdedNanoGPTCore)
            t, dev_t = int(emb.shape[1]), emb.device.type
            if t > int(self.backbone._rope_cos.shape[2]):
                self.backbone._build_rope(t)
            dt = torch.get_autocast_dtype(dev_t) if torch.is_autocast_enabled(dev_t) else emb.dtype
            x = x0 = F.rms_norm(emb, (self.backbone.cfg.d_model,)).to(dt)
            cos, sin = self.backbone._rope_cos[:, :, :t].to(dt), self.backbone._rope_sin[:, :, :t].to(dt)  # fmt: skip
            for blk in self.backbone.blocks:
                x = blk(x, x0, None, cos, sin)
            logits = self.backbone.apply_softcap(self.backbone.head(F.rms_norm(x, (self.backbone.cfg.d_model,)).to(dt)))  # fmt: skip
        return logits[:, -N_QUERIES:], None, torch.zeros((), device=records.device)

    @torch.no_grad()
    def forward_adaptive(self, records: Tensor, k_max: int, eps_halt: float) -> geodesic_fixed_point.AdaptiveOutput:  # fmt: skip
        assert isinstance(self.backbone, (geodesic_fixed_point.GeodesicFixedPointLM, geodesic_fixed_point.LoopedModdedGPTLM))  # fmt: skip
        t = int(records.shape[1])
        q = torch.arange(t - N_QUERIES, t, device=records.device).expand(int(records.shape[0]), -1)
        return self.backbone.forward_adaptive(k_min=2, k_max=k_max, eps_halt=eps_halt, query_pos=q, inputs_embeds=self.encoder(records))  # fmt: skip


def _sample_one(task: TaskName, n_act: int, depth: int, rng: random.Random, is_eval: bool, q_max_d: int | None) -> tuple[list[tuple[int, int, int]], list[int], int]:  # fmt: skip
    """Génère `n_act` nœuds avec 2 chaînes disjointes de profondeur exacte `depth`."""
    perm = list(range(n_act))
    rng.shuffle(perm)
    cl, is_sink = depth + 1, task == "clrs_sink_color"
    n_anc = min(4 if is_sink else 3, max(2, n_act // 2))
    ch_a, ch_b, rem = perm[:cl], perm[cl : 2 * cl], perm[2 * cl :]
    cols = rng.sample(range(N_CLASSES), n_anc) if is_sink else [0] * n_anc
    deltas = {u: rng.randrange(N_CLASSES) for u in perm}
    nxt, ndep, nval = {}, {}, {}
    for ch, col in zip((ch_a, ch_b), cols[:2], strict=True):
        r = ch[depth]
        nxt[r], ndep[r], nval[r] = r, 0, (col if is_sink else deltas[r])
        for i in range(depth - 1, -1, -1):
            u, v = ch[i], ch[i + 1]
            nxt[u], ndep[u], nval[u] = v, depth - i, (col if is_sink else (deltas[u] + nval[v]) % N_CLASSES)  # fmt: skip
    dist, att = rem[: n_anc - 2], list(rem[: n_anc - 2])
    for dr, col in zip(dist, cols[2:], strict=True):
        nxt[dr], ndep[dr], nval[dr] = dr, 0, (col if is_sink else deltas[dr])
    max_d = max(depth, 1) if is_eval else (q_max_d if q_max_d is not None else max(ID_DEPTHS))
    if not is_eval and depth < max_d:
        att.extend(u for ch in (ch_a, ch_b) for u in ch if ndep[u] < max_d)
    for u in rem[n_anc - 2 :]:
        p = rng.choice([p for p in att if ndep[p] < max_d] or att)
        nxt[u], ndep[u], nval[u] = p, ndep[p] + 1, (nval[p] if is_sink else (deltas[u] + nval[p]) % N_CLASSES)  # fmt: skip
        if ndep[u] < max_d:
            att.append(u)
    recs = [(u, nxt[u], (nval[u] if nxt[u] == u else NO_VAL) if is_sink else deltas[u]) for u in perm]  # fmt: skip
    rng.shuffle(recs)
    if q_max_d is not None and not is_eval:
        qs, slot = [rng.choice([u for u in perm if ndep[u] <= q_max_d]) for _ in range(N_QUERIES)], 0  # fmt: skip
    else:
        tgt = rng.choice((ch_a[0], ch_b[0]))
        qs = [tgt, *rng.sample([u for u in perm if u != tgt], N_QUERIES - 1)]
        rng.shuffle(qs)
        slot = qs.index(tgt)
    return [*recs, *((q, Q_SENT, NO_VAL) for q in qs)], [nval[q] for q in qs], slot


def sample_batch(task: TaskName, n_act: int, max_d: int, bsz: int, rng: random.Random, *, exact_depth: bool = False, is_eval: bool = False, q_max_d: int | None = None) -> Batch:  # fmt: skip
    n_anc = min(4 if task == "clrs_sink_color" else 3, max(2, n_act // 2))
    d_cap = min(max_d, max(0, (n_act - n_anc) // 2))
    rows = [_sample_one(task, n_act, d_cap if exact_depth else rng.randint(0, d_cap), rng, is_eval, q_max_d) for _ in range(bsz)]  # fmt: skip
    return Batch(torch.tensor([r[0] for r in rows]), torch.tensor([r[1] for r in rows]), torch.tensor([r[2] for r in rows]))  # fmt: skip


def audit_shortcuts(task: TaskName, eval_sets: dict[int, Batch]) -> dict[str, dict[str, float]]:
    """Vérifie `first_anchor_acc`, `last_anchor_acc` et `struct_shortcut_acc`."""
    out: dict[str, dict[str, float]] = {}
    for d, b in eval_sets.items():
        n, f_ok, l_ok, s_ok = int(b.targets.shape[0]), 0, 0, 0
        for i in range(n):
            y, recs = int(b.targets[i, int(b.target_slot[i].item())].item()), b.records[i, :N_NODES].tolist()  # fmt: skip
            ancs = [int(v) for s, t, v in recs if s == t]
            f_ok, l_ok = f_ok + int(bool(ancs) and ancs[0] == y), l_ok + int(bool(ancs) and ancs[-1] == y)  # fmt: skip
            if task == "clrs_sink_color":
                cols, deg = {int(s): int(v) for s, t, v in recs if s == t}, {int(t): sum(1 for a, b_, _ in recs if a != b_ and b_ == t) for _, t, _ in recs}  # fmt: skip
                s_ok += int(cols[max(cols, key=lambda k: deg.get(k, 0))] == y)
            else:
                s_ok += int(sum(int(v) for _, _, v in recs) % N_CLASSES == y)
        out[f"d{d}"] = {"first_anchor_acc": round(f_ok / n, 4), "last_anchor_acc": round(l_ok / n, 4), "struct_shortcut_acc": round(s_ok / n, 4)}  # fmt: skip
    return out


def decode_prompt(task: TaskName, recs: list[list[int]], slot: int) -> str:
    """Décode `(src, dst, val)` et marque la requête évaluée `[*n_q*]`."""
    sink = task == "clrs_sink_color"
    body = [(f"n{s}:c{v}" if s == t else f"n{s}->n{t}") if sink else (f"n{s}:R+{v}" if s == t else f"n{s}->n{t}+{v}") for s, t, v in recs[:N_NODES]]  # fmt: skip
    qs = " ".join(f"[*n{s}*]" if i == slot else f"n{s}" for i, (s, _, _) in enumerate(recs[N_NODES:]))  # fmt: skip
    return "; ".join(body) + f" | Q: {qs}"


def build_arm(arm: ArmName, seed: int, scale: Literal["cpu", "gpu"], use_triton: bool) -> CLRSModel:
    """Construit l'un des 4 bras appariés (`use_conv=False`, `lam_0=0.1` normalisé)."""
    g = scale == "gpu"
    d = (320 if g else 96) if arm in ("M1_modded_gpt_looped", "M3_unified_gk_fp") else (192 if g else 64)  # fmt: skip
    core: nn.Module
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if arm == "M0_modded_gpt_fixed":
            core = unified_od_lm.ModdedNanoGPTCore(unified_od_lm.ModdedNanoGPTConfig(N_CLASSES, d, 6, 3 if g else 4, 720 if g else 176, 64, use_value_residual=False))  # fmt: skip
        elif arm == "M1_modded_gpt_looped":
            core = geodesic_fixed_point.LoopedModdedGPTLM(unified_od_lm.ModdedNanoGPTConfig(N_CLASSES, d, 2, 5 if g else 4, 1344 if g else 416, 64, use_value_residual=False), lam_fp=0.05)  # fmt: skip
        elif arm == "M2_unified_gk_fixed":
            core = unified_od_lm.UnifiedODLM(unified_od_lm.UnifiedODConfig(N_CLASSES, d, 6, 1, 3 if g else 4, 624 if g else 144, 64 if g else 32, use_x0_skip=True, chunk_size=16 if g else 32, use_triton=use_triton, use_conv=False, mlp_type="relu2", parallel_block=False))  # fmt: skip
        else:
            fp_bb = geodesic_fixed_point.GeodesicFixedPointLM(geodesic_fixed_point.GeodesicFPConfig(N_CLASSES, d, 2, 5 if g else 3, 1184 if g else 360, 64 if g else 32, chunk_size=16 if g else 32, parallel_block=False, use_x0_skip=True, dt_step=0.5, lam_fp=0.05, use_triton=use_triton, use_conv=False))  # fmt: skip
            for blk in fp_bb.blocks:
                assert isinstance(blk, unified_od_lm.UnifiedODBlock) and blk.lam_0 is not None
                with torch.no_grad():
                    blk.lam_0.fill_(0.1 / blk.scale_rms)
            core = fp_bb
    return CLRSModel(core, d, lam_fp=0.05)


def _train_and_eval(task: TaskName, arm: ArmName, seed: int, args: argparse.Namespace, device: torch.device, eval_sets: dict[int, Batch], cal_batch: Batch) -> dict[str, object]:  # fmt: skip
    model = build_arm(arm, seed, args.scale, args.use_triton).to(device)
    opt = exp_harness.build_adamw_groups(model, lr=args.lr, weight_decay=0.01, fused=device.type == "cuda")  # fmt: skip
    rng, amp, t0, last_loss = random.Random(seed + 17), device.type == "cuda", time.perf_counter(), 0.0  # fmt: skip
    model.train()
    for step in range(args.steps):
        f = step / float(max(1, args.steps))
        n_a, q_d, k_it = (8, 1, 3) if f < 0.20 else (12, 2, 4) if f < 0.35 else (16, 3, 5) if f < 0.50 else (24, 4, 6) if f < 0.70 else (N_NODES, 5, rng.randint(6, 8))  # fmt: skip
        b = sample_batch(task, n_a, q_d, args.batch_size, rng, q_max_d=q_d)
        rec, tgt = b.records.to(device), b.targets.to(device)
        for pg in opt.param_groups:
            pg["lr"] = exp_harness.cosine_lr(step, args.steps, args.lr, warmup_frac=0.08, min_ratio=0.1)  # fmt: skip
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            lq, lp, vel_q = model.forward_queries(rec, k_it, min(k_it, 6))
            ce = F.cross_entropy(lq.reshape(-1, N_CLASSES), tgt.reshape(-1))
            ce = 0.5 * (ce + F.cross_entropy(lp.reshape(-1, N_CLASSES), tgt.reshape(-1))) if lp is not None else ce  # fmt: skip
            loss = ce + (model.lam_fp * vel_q if model.is_looped else 0.0)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
    model.eval()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):  # fmt: skip
        eps_halt: float | None = float(torch.quantile(model.forward_adaptive(cal_batch.records.to(device), 11, 0.0).vel_trace[-1].detach().float(), 0.90).item()) if model.is_looped else None  # fmt: skip
    acc_k, acc_ad, kh_map = {}, {}, {}
    k40_id: list[float] = []
    k40_ood: list[float] = []
    ds_all: list[float] = []
    ks_all: list[float] = []
    good_ex: dict[str, object] | None = None
    bad_ex: dict[str, object] | None = None
    with torch.no_grad():
        for d, b in eval_sets.items():
            rec, slot, idx = b.records.to(device), b.target_slot.to(device), torch.arange(int(b.targets.shape[0]))  # fmt: skip
            gold, idx_d = b.targets[idx, b.target_slot], idx.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                pk = model.forward_queries(rec, args.k_eval, 0)[0].float()[idx_d, slot].argmax(-1).cpu()  # fmt: skip
            acc_k[f"d{d}"], kc = round(float((pk == gold).float().mean().item()), 4), None
            if model.is_looped and eps_halt is not None:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    ad = model.forward_adaptive(rec, args.k_adapt_max, eps_halt)
                    p40 = model.forward_queries(rec, 40, 0)[0].float()[idx_d, slot].argmax(-1).cpu()
                preds, kc = ad.logits[:, -N_QUERIES:].float()[idx_d, slot].argmax(-1).cpu(), ad.k_used.cpu()  # fmt: skip
                acc_ad[f"d{d}"], kh_map[f"d{d}"] = round(float((preds == gold).float().mean().item()), 4), round(float(kc.float().mean().item()), 3)  # fmt: skip
                ds_all, ks_all = [*ds_all, *([float(d)] * len(gold))], [*ks_all, *(float(v) for v in kc.tolist())]  # fmt: skip
                (k40_id if d in ID_DEPTHS else k40_ood).append(float((p40 == gold).float().mean().item()))  # fmt: skip
            else:
                preds, acc_ad[f"d{d}"], kh_map[f"d{d}"] = pk, acc_k[f"d{d}"], 1.0
                (k40_id if d in ID_DEPTHS else k40_ood).append(acc_k[f"d{d}"])
            for i in range(len(gold)):
                ok = bool(preds[i].item() == gold[i].item())
                if (ok and good_ex is None) or (not ok and bad_ex is None):
                    ex: dict[str, object] = {"depth": d, "prompt": decode_prompt(task, b.records[i].tolist(), int(b.target_slot[i].item())), "expected": int(gold[i].item()), "predicted": int(preds[i].item()), "k_halt": int(kc[i].item()) if kc is not None else 1}  # fmt: skip
                    good_ex, bad_ex = (ex, bad_ex) if ok else (good_ex, ex)
    aid, aod = sum(acc_k[f"d{d}"] for d in ID_DEPTHS) / len(ID_DEPTHS), sum(acc_k[f"d{d}"] for d in OOD_DEPTHS) / len(OOD_DEPTHS)  # fmt: skip
    aid_ad = sum(acc_ad[f"d{d}"] for d in ID_DEPTHS) / len(ID_DEPTHS)
    aod_ad = sum(acc_ad[f"d{d}"] for d in OOD_DEPTHS) / len(OOD_DEPTHS)
    ak40_id, ak40, rdk = sum(k40_id) / len(k40_id), sum(k40_ood) / len(k40_ood), (exp_harness.pearson_r(ds_all, ks_all) if model.is_looped else 0.0)  # fmt: skip
    print(f"  {task} | {arm} | s={seed} | p={model.num_parameters():,} | loss={last_loss:.3f} | ID={aid:.3f} (ad={aid_ad:.3f}) OOD={aod:.3f} (ad={aod_ad:.3f}) K40_id={ak40_id:.3f} K40_ood={ak40:.3f} r(d,K)={rdk:.3f} | {time.perf_counter()-t0:.1f}s")  # fmt: skip
    return {"seed": seed, "params": model.num_parameters(), "final_loss": round(last_loss, 4), "acc_id": round(aid, 4), "acc_id_adapt": round(aid_ad, 4), "acc_ood": round(aod, 4), "acc_ood_adapt": round(aod_ad, 4), "acc_k40_id": round(ak40_id, 4), "acc_k40": round(ak40, 4), "r_d_k": round(rdk, 4), "eps_halt": round(eps_halt, 6) if eps_halt is not None else None, "acc_kmax": acc_k, "acc_adapt": acc_ad, "k_halt": kh_map, "good_example": good_ex, "bad_example": bad_ex, "elapsed_s": round(time.perf_counter() - t0, 2)}  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    for name, kw in [("--device", {"default": "auto"}), ("--scale", {"choices": ("cpu", "gpu"), "default": "cpu"}), ("--steps", {"type": int, "default": 1200}), ("--batch-size", {"type": int, "default": 32}), ("--lr", {"type": float, "default": 1.5e-3}), ("--seeds", {"default": "0"}), ("--tasks", {"default": ",".join(TASKS)}), ("--arms", {"default": ",".join(ARMS)}), ("--n-eval", {"type": int, "default": 128}), ("--k-eval", {"type": int, "default": 18}), ("--k-adapt-max", {"type": int, "default": 28}), ("--use-triton", {"action": "store_true"}), ("--out", {"type": Path, "default": DEFAULT_OUT})]:  # fmt: skip
        p.add_argument(name, **kw)  # type: ignore[arg-type]
    args = p.parse_args()
    device, seeds = exp_harness.resolve_device(args.device), [int(s) for s in args.seeds.split(",") if s.strip()]  # fmt: skip
    tasks: list[TaskName] = [t for t in TASKS if t in args.tasks.split(",")]
    arms: list[ArmName] = [a for a in ARMS if a in args.arms.split(",")]
    exp_harness.seed_all(seeds[0])
    results: dict[str, object] = {}
    for task in tasks:
        eval_sets = {d: sample_batch(task, N_NODES, d, args.n_eval, random.Random(10_000 + d), exact_depth=True, is_eval=True) for d in ALL_DEPTHS}  # fmt: skip
        cal_batch = sample_batch(task, N_NODES, max(ID_DEPTHS), args.n_eval, random.Random(20_000))
        arm_res: dict[str, object] = {}
        for arm in arms:
            runs = [_train_and_eval(task, arm, s, args, device, eval_sets, cal_batch) for s in seeds]  # fmt: skip
            arm_res[arm] = {"runs": runs, **{k: exp_harness.mean_std([float(str(r[k])) for r in runs]) for k in ("acc_id", "acc_id_adapt", "acc_ood", "acc_ood_adapt", "acc_k40_id", "acc_k40", "r_d_k")}}  # fmt: skip
        results[task] = {"shortcuts": audit_shortcuts(task, eval_sets), "arms": arm_res}
    payload: dict[str, object] = {"config": {"scale": args.scale, "device": str(device), "steps": args.steps, "batch_size": args.batch_size, "lr": args.lr, "seeds": seeds, "n_nodes": N_NODES, "n_queries": N_QUERIES, "seq_len": N_NODES + N_QUERIES, "id_depths": list(ID_DEPTHS), "ood_depths": list(OOD_DEPTHS)}, "tasks": results}  # fmt: skip
    exp_harness.save_strict_json(args.out, payload)
    print(f"Sauvegardé : {args.out}")


if __name__ == "__main__":
    main()
