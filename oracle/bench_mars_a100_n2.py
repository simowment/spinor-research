"""Shootout A100 unifié (7 bras MarsV4 -> UnifiedODLM) sur `clrs_sink_color` (`N=36`).

Compare 7 bras appariés (~2.56M params en mode GPU, `chunk_size=64` avec backend rapide
`fla_chunk_gdr` / Triton `2+2` sur `HouseholderWY`) avec contrôle des confondeurs (`A1` sans
`RoPE` + `tau` appris vs `A5` sphérique cosinus), `CausalSphereVCycle`, `Möbius-Gilbert`
corrigé (`gamma_max=2.0`, H1/H2 clos) et levier optimiseur (`FastMuonAdamW + WSD 1-sqrt`).
"""

from __future__ import annotations

import argparse
import math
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
from oracle import (
    bw_vmf_chunk,
    cayley_mobius_llg,
    exp_harness,
    fast_optim,
    geodesic_fixed_point,
    householder_wy,
    mp2s_optimizer,
    sphere_vcycle_dm,
    unified_od_lm,
)

ShootoutArm = Literal[
    "A0_modded_gpt_looped",
    "A1_gpt_norope_learntau",
    "A2_unified_gk_fp",
    "A3_vcycle_wy_fp",
    "A4_vcycle_muon_wsd",
    "A5_sym_sphere_fp",
    "A6_mobius_wy_fp",
]
ALL_ARMS: tuple[ShootoutArm, ...] = (
    "A0_modded_gpt_looped",
    "A1_gpt_norope_learntau",
    "A2_unified_gk_fp",
    "A3_vcycle_wy_fp",
    "A4_vcycle_muon_wsd",
    "A5_sym_sphere_fp",
    "A6_mobius_wy_fp",
)
TASK: clrs.TaskName = "clrs_sink_color"
DEFAULT_OUT = ROOT / "experiments/research/results/bench_mars_a100_n2.json"


def _safe_float(val: float, default: float = 0.0) -> float:
    return val if math.isfinite(val) else default


class NoRoPELearnTauGPTLM(geodesic_fixed_point.LoopedModdedGPTLM):
    """Témoin de contrôle `ModdedNanoGPT` sans `RoPE` et avec `tau` appris (`<= 4*sqrt(hd)`)."""

    def __init__(self, cfg: unified_od_lm.ModdedNanoGPTConfig, *, lam_fp: float = 0.05) -> None:
        super().__init__(cfg, lam_fp=lam_fp)
        self.tau_max = 4.0 * math.sqrt(float(cfg.head_dim))
        self.raw_taus = nn.ParameterList(
            [nn.Parameter(torch.full((cfg.n_heads,), -math.log(3.0))) for _ in range(cfg.n_layers)]
        )

    def _iter_blocks(
        self, x: Tensor, x0: Tensor, ve: Tensor | None, cos: Tensor, sin: Tensor
    ) -> Tensor:
        bsz, seq_len, d = x.shape
        h, hd = self.cfg.n_heads, self.cfg.head_dim
        inv_sqrt_hd = 1.0 / math.sqrt(float(hd))
        ones, zeros = torch.ones_like(cos), torch.zeros_like(sin)
        for blk, raw_tau in zip(self.core.blocks, self.raw_taus, strict=True):
            assert isinstance(blk, unified_od_lm._ModdedNanoGPTBlock)
            x, q, k, v = blk._qkv(x, x0, ve, ones, zeros)
            tau = self.tau_max * torch.sigmoid(raw_tau.float())
            q_s = (q.float() * (tau * inv_sqrt_hd).view(1, h, 1, 1)).to(v.dtype)
            y = F.scaled_dot_product_attention(q_s, k.to(v.dtype), v, is_causal=True)
            x = x + blk.w_o(y.transpose(1, 2).contiguous().view(bsz, seq_len, d))
            x = x + blk.c_proj(F.relu(blk.c_fc(F.rms_norm(x, (d,)).to(x.dtype))).square())
        return x


class WrappedCLRS(nn.Module):
    """Enveloppe `RecordEncoder` + backbone bouclé compatible `A0..A6`."""

    def __init__(self, backbone: nn.Module, d_model: int, lam_fp: float = 0.05) -> None:
        super().__init__()
        self.encoder = clrs.RecordEncoder(clrs.N_NODES + 1, clrs.N_CLASSES + 1, d_model)
        self.backbone = backbone
        self.lam_fp = lam_fp

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_queries(
        self, records: Tensor, k_iters: int, grad_iters: int
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        emb: Tensor = self.encoder(records)
        eq = self._call_eq(emb, k_iters, grad_iters)
        lp = eq.logits_prev[:, -clrs.N_QUERIES :] if eq.logits_prev is not None else None
        vl = eq.vel_sq_last[:, -clrs.N_QUERIES :].mean() if eq.vel_sq_last is not None else eq.final_vel  # fmt: skip
        vp = eq.vel_sq_prev[:, -clrs.N_QUERIES :].mean() if eq.vel_sq_prev is not None else vl
        return eq.logits[:, -clrs.N_QUERIES :], lp, 0.5 * (vp + vl)

    def _call_eq(
        self, emb: Tensor, k_iters: int, grad_iters: int
    ) -> geodesic_fixed_point.EquilibriumOutput | bw_vmf_chunk.EquilibriumOutput:
        bb = self.backbone
        assert isinstance(
            bb,
            (
                geodesic_fixed_point.GeodesicFixedPointLM,
                geodesic_fixed_point.LoopedModdedGPTLM,
                sphere_vcycle_dm._SphericalFPLMBase,
                bw_vmf_chunk.BWVMFChunkLM,
            ),
        )
        return bb.forward_equilibrium(k_iters=k_iters, grad_iters=grad_iters, inputs_embeds=emb)

    @torch.no_grad()
    def forward_adaptive(
        self, records: Tensor, k_max: int, eps_halt: float
    ) -> geodesic_fixed_point.AdaptiveOutput | bw_vmf_chunk.AdaptiveOutput:
        bb = self.backbone
        assert isinstance(
            bb,
            (
                geodesic_fixed_point.GeodesicFixedPointLM,
                geodesic_fixed_point.LoopedModdedGPTLM,
                sphere_vcycle_dm._SphericalFPLMBase,
                bw_vmf_chunk.BWVMFChunkLM,
            ),
        )
        t = int(records.shape[1])
        q = torch.arange(t - clrs.N_QUERIES, t, device=records.device).expand(
            int(records.shape[0]), -1
        )
        return bb.forward_adaptive(
            k_min=2,
            k_max=k_max,
            eps_halt=eps_halt,
            query_pos=q,
            inputs_embeds=self.encoder(records),
        )


def build_arm(
    arm: ShootoutArm, seed: int, scale: Literal["cpu", "gpu"], use_triton: bool
) -> WrappedCLRS:
    """Construit l'un des 7 bras appariés (~2.56M GPU ou ~236K CPU, `chunk_size=64` GPU)."""
    g = scale == "gpu"
    d, h, ds, cs = (320, 5, 64, 64) if g else (96, 3, 32, 32)
    lam_sphere = 0.1 * math.sqrt(float(ds)) / 32.0
    bb: nn.Module
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if arm in ("A0_modded_gpt_looped", "A1_gpt_norope_learntau"):
            gcfg = unified_od_lm.ModdedNanoGPTConfig(
                clrs.N_CLASSES, d, 2, h, 1344 if g else 408, 64, use_value_residual=False
            )
            bb = (
                geodesic_fixed_point.LoopedModdedGPTLM(gcfg, lam_fp=0.05)
                if arm == "A0_modded_gpt_looped"
                else NoRoPELearnTauGPTLM(gcfg, lam_fp=0.05)
            )
        elif arm in ("A2_unified_gk_fp", "A6_mobius_wy_fp"):
            fcfg = geodesic_fixed_point.GeodesicFPConfig(
                clrs.N_CLASSES, d, 2, h, 1184 if g else 360, ds, chunk_size=cs,
                parallel_block=False, use_x0_skip=True, dt_step=0.5, lam_fp=0.05,
                use_triton=use_triton, use_conv=False,
            )  # fmt: skip
            bb = (
                geodesic_fixed_point.GeodesicFixedPointLM(fcfg)
                if arm == "A2_unified_gk_fp"
                else cayley_mobius_llg.LLGGeodesicFixedPointLM(
                    fcfg, use_precession=False, gamma_max=2.0
                )
            )
            for blk in bb.blocks:
                assert isinstance(blk, unified_od_lm.UnifiedODBlock) and blk.lam_0 is not None
                with torch.no_grad():
                    blk.lam_0.fill_(lam_sphere)
        elif arm in ("A3_vcycle_wy_fp", "A4_vcycle_muon_wsd"):
            vcfg = sphere_vcycle_dm.VCycleFPConfig(
                clrs.N_CLASSES, d, 2, h, 864 if g else 264, ds, block_size=4, chunk_size=cs,
                dt_step=0.5, lam_fp=0.05, use_triton=use_triton, use_conv=False,
            )  # fmt: skip
            bb = sphere_vcycle_dm.VCycleUnifiedFPLM(vcfg)
            for blk in bb.blocks:
                assert isinstance(blk, unified_od_lm.UnifiedODBlock) and blk.lam_0 is not None
                with torch.no_grad():
                    blk.lam_0.fill_(lam_sphere)
            if bb.vcycle.lam_0 is not None:
                with torch.no_grad():
                    bb.vcycle.lam_0.fill_(lam_sphere)
        else:
            scfg = sphere_vcycle_dm.DMSphereConfig(
                clrs.N_CLASSES, d, 2, h, 1344 if g else 408, ds, use_dm=False, dt_step=0.5,
                lam_fp=0.05,
            )  # fmt: skip
            bb = sphere_vcycle_dm.SphereDMLoopedLM(scfg)
            for blk in bb.blocks:
                assert isinstance(blk, sphere_vcycle_dm.SphereDMBlock) and blk.lam_0 is not None
                with torch.no_grad():
                    blk.lam_0.fill_(lam_sphere)
    return WrappedCLRS(bb, d, lam_fp=0.05)


def _preflight_cuda_probe(device: torch.device, scale: Literal["cpu", "gpu"], use_triton: bool) -> dict[str, object]:  # fmt: skip
    """Sonde fail-fast 1-pas sur `(B=2, T=44)` vérifiant backend `WY`, BF16 et routage Muon."""
    backend = (
        "fla"
        if (use_triton and householder_wy.FLA_AVAILABLE and device.type == "cuda")
        else (
            "triton_2plus2"
            if (use_triton and householder_wy.TRITON_AVAILABLE and device.type == "cuda")
            else "pytorch"
        )
    )
    b = clrs.sample_batch(TASK, clrs.N_NODES, 3, 2, random.Random(999))
    rec, tgt = b.records.to(device), b.targets.to(device)
    amp = device.type == "cuda"
    muon_bad: list[str] = []
    for arm in ("A1_gpt_norope_learntau", "A4_vcycle_muon_wsd", "A6_mobius_wy_fp"):
        m = build_arm(arm, 0, scale, use_triton).to(device)
        if arm == "A4_vcycle_muon_wsd":
            opt = fast_optim.FastMuonAdamW(m, lr_muon=0.015, lr_adam=1.5e-3)
            m_ids = {id(p) for p in opt.muon_params}
            for name, p in m.named_parameters():
                if id(p) in m_ids and any(tok in name.lower() for tok in ("emb", "head", "w_res")):
                    muon_bad.append(name)
            del opt
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            lq, _, vel = m.forward_queries(rec, 3, 2)
            loss = F.cross_entropy(lq.reshape(-1, clrs.N_CLASSES), tgt.reshape(-1)) + 0.05 * vel
        torch.autograd.backward(loss)
        if not math.isfinite(float(loss.item())):
            raise RuntimeError(f"Sonde pré-vol non finie sur {arm}")
        del m
    if muon_bad:
        raise RuntimeError(f"Paramètres interdits dans FastMuonAdamW : {muon_bad}")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    info: dict[str, object] = {
        "wy_backend": backend,
        "device": str(device),
        "muon_routing_ok": True,
    }
    print(f"[preflight] {info}", flush=True)
    return info


def _measure_2d_rms(cur: list[Tensor], snap: list[Tensor]) -> float:
    sq = sum(float((a - b).pow(2).sum().item()) for a, b in zip(cur, snap, strict=True))
    n = sum(int(p.numel()) for p in cur)
    return math.sqrt(sq / max(1, n))


def _train_eval_one(
    arm: ShootoutArm, seed: int, args: argparse.Namespace, device: torch.device,
    eval_sets: dict[int, clrs.Batch], cal_batch: clrs.Batch,
) -> dict[str, object]:  # fmt: skip
    model = build_arm(arm, seed, args.scale, args.use_triton).to(device)
    is_muon = arm == "A4_vcycle_muon_wsd"
    muon_opt = (
        fast_optim.FastMuonAdamW(
            model, lr_muon=args.lr_muon, lr_adam=args.lr, wd_muon=0.01, wd_adam=0.01
        )
        if is_muon
        else None
    )
    adam_opt = (
        None
        if is_muon
        else exp_harness.build_adamw_groups(
            model, lr=args.lr, weight_decay=0.01, fused=device.type == "cuda"
        )
    )
    muon_ids = {id(p) for p in muon_opt.muon_params} if muon_opt is not None else set()
    rng, amp, t0, last_loss = random.Random(seed + 17), device.type == "cuda", time.perf_counter(), 0.0  # fmt: skip
    probe_step = min(max(0, args.steps - 1), int(0.2 * args.steps))
    plateau_rms: float | None = None
    muon_rms: float | None = None
    adam2d_rms: float | None = None
    model.train()
    for step in range(args.steps):
        f = step / float(max(1, args.steps))
        n_a, q_d, k_it = (8, 1, 3) if f < 0.2 else (12, 2, 4) if f < 0.35 else (16, 3, 5) if f < 0.5 else (24, 4, 6) if f < 0.7 else (clrs.N_NODES, 5, rng.randint(6, 8))  # fmt: skip
        b = clrs.sample_batch(TASK, n_a, q_d, args.batch_size, rng, q_max_d=q_d)
        rec, tgt = b.records.to(device), b.targets.to(device)
        if muon_opt is not None:
            sc = mp2s_optimizer.wsd_1sqrt_lr(step + 1, args.steps, 1.0, warmup_frac=0.08, quench_start=0.80, min_ratio=0.05)  # fmt: skip
            muon_opt.set_lr_scale(sc)
            muon_opt.zero_grad()
        else:
            assert adam_opt is not None
            lr_cur = exp_harness.cosine_lr(step, args.steps, args.lr, warmup_frac=0.08, min_ratio=0.1)  # fmt: skip
            for pg in adam_opt.param_groups:
                pg["lr"] = lr_cur
            adam_opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            lq, lp, vel_q = model.forward_queries(rec, k_it, min(k_it, 6))
            ce = F.cross_entropy(lq.reshape(-1, clrs.N_CLASSES), tgt.reshape(-1))
            if lp is not None:
                ce = 0.5 * (ce + F.cross_entropy(lp.reshape(-1, clrs.N_CLASSES), tgt.reshape(-1)))
            loss = ce + model.lam_fp * vel_q
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        snap_all = (
            [p.detach().float().clone() for p in model.parameters() if p.ndim == 2]
            if step == probe_step
            else None
        )
        snap_m = (
            [p.detach().float().clone() for p in model.parameters() if id(p) in muon_ids]
            if step == probe_step and muon_ids
            else None
        )
        snap_a = (
            [p.detach().float().clone() for p in model.parameters() if p.ndim == 2 and id(p) not in muon_ids]
            if step == probe_step
            else None
        )  # fmt: skip
        if muon_opt is not None:
            muon_opt.step()
        else:
            assert adam_opt is not None
            adam_opt.step()
        if snap_all is not None:
            plateau_rms = _measure_2d_rms([p.detach().float() for p in model.parameters() if p.ndim == 2], snap_all)  # fmt: skip
            if snap_m is not None:
                muon_rms = _measure_2d_rms([p.detach().float() for p in model.parameters() if id(p) in muon_ids], snap_m)  # fmt: skip
            if snap_a is not None:
                adam2d_rms = _measure_2d_rms([p.detach().float() for p in model.parameters() if p.ndim == 2 and id(p) not in muon_ids], snap_a)  # fmt: skip
        last_loss = _safe_float(float(loss.item()), 99.0)

    # Évaluation en FP32 pur pour éliminer tout plancher ULP BF16 sur `eps_halt`, `r(d,K)` et `drift_k40`.
    model.eval()
    with torch.no_grad():
        cal_vel = (
            model.forward_adaptive(cal_batch.records.to(device), 11, 0.0)
            .vel_trace[-1]
            .detach()
            .float()
        )
        eps_halt = max(1e-6, _safe_float(float(torch.quantile(cal_vel, 0.90).item()), 1e-4))
    acc_k, acc_ad, kh_map = {}, {}, {}
    k40_id: list[float] = []
    k40_ood: list[float] = []
    ds_all: list[float] = []
    ks_all: list[float] = []
    drift_max: float | None = None
    good_ex: dict[str, object] | None = None
    bad_ex: dict[str, object] | None = None
    with torch.no_grad():
        for d, b in eval_sets.items():
            rec, slot, idx = b.records.to(device), b.target_slot.to(device), torch.arange(int(b.targets.shape[0]))  # fmt: skip
            gold, idx_d = b.targets[idx, b.target_slot], idx.to(device)
            pk = model.forward_queries(rec, args.k_eval, 0)[0].float()[idx_d, slot].argmax(-1).cpu()
            ad = model.forward_adaptive(rec, args.k_adapt_max, eps_halt)
            eq40 = model._call_eq(model.encoder(rec), 40, 0)
            if eq40.max_sphere_drift is not None:
                dm = _safe_float(float(eq40.max_sphere_drift), 1.0)
                drift_max = dm if drift_max is None else max(drift_max, dm)
            p40 = eq40.logits[:, -clrs.N_QUERIES :].float()[idx_d, slot].argmax(-1).cpu()
            preds, kc = ad.logits[:, -clrs.N_QUERIES :].float()[idx_d, slot].argmax(-1).cpu(), ad.k_used.cpu()  # fmt: skip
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
                        "expected": int(gold[i].item()),
                        "predicted": int(preds[i].item()),
                        "k_halt": int(kc[i].item()),
                    }  # fmt: skip
                    good_ex, bad_ex = (ex, bad_ex) if ok else (good_ex, ex)
    aid = sum(acc_k[f"d{d}"] for d in clrs.ID_DEPTHS) / len(clrs.ID_DEPTHS)
    aid_ad = sum(acc_ad[f"d{d}"] for d in clrs.ID_DEPTHS) / len(clrs.ID_DEPTHS)
    aod = sum(acc_k[f"d{d}"] for d in clrs.OOD_DEPTHS) / len(clrs.OOD_DEPTHS)
    aod_ad = sum(acc_ad[f"d{d}"] for d in clrs.OOD_DEPTHS) / len(clrs.OOD_DEPTHS)
    ak40_id, ak40_ood = sum(k40_id) / len(k40_id), sum(k40_ood) / len(k40_ood)
    rdk = _safe_float(exp_harness.pearson_r(ds_all, ks_all), 0.0)
    n_params = model.num_parameters()
    el = time.perf_counter() - t0
    del model, muon_opt, adam_opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch._dynamo.reset()
    d_str = f"{drift_max:.2e}" if drift_max is not None else "n/a"
    print(
        f"  {arm} | s={seed} | p={n_params:,} | loss={last_loss:.3f} | "
        f"ID={aid:.3f} (ad={aid_ad:.3f}) OOD={aod:.3f} (ad={aod_ad:.3f}) "
        f"K40_id={ak40_id:.3f} r(d,K)={rdk:.3f} drift={d_str} rms={plateau_rms or 0.0:.2e} | {el:.1f}s",
        flush=True,
    )
    return {
        "seed": seed, "params": n_params, "final_loss": round(last_loss, 4),
        "acc_id": round(aid, 4), "acc_id_adapt": round(aid_ad, 4), "acc_ood": round(aod, 4),
        "acc_ood_adapt": round(aod_ad, 4), "acc_k40_id": round(ak40_id, 4),
        "acc_k40_ood": round(ak40_ood, 4), "r_d_k": round(rdk, 4), "eps_halt": round(eps_halt, 6),
        "drift_k40": drift_max, "plateau_update_rms": plateau_rms,
        "plateau_muon_rms": muon_rms, "plateau_adam2d_rms": adam2d_rms, "acc_kmax": acc_k,
        "acc_adapt": acc_ad, "k_halt": kh_map, "good_example": good_ex, "bad_example": bad_ex,
        "elapsed_s": round(el, 2),
    }  # fmt: skip


def _parse_arms(raw: str) -> list[ShootoutArm]:
    req = [tok.strip() for tok in raw.split(",") if tok.strip()]
    unknown = [tok for tok in req if tok not in ALL_ARMS]
    if unknown:
        raise ValueError(f"Bras inconnus dans --arms : {unknown} (valides : {ALL_ARMS})")
    return [a for a in ALL_ARMS if a in req]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="auto")
    p.add_argument("--scale", choices=("cpu", "gpu"), default="gpu")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--lr-muon", type=float, default=0.015)
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--arms", default=",".join(ALL_ARMS))
    p.add_argument("--n-eval", type=int, default=128)
    p.add_argument("--k-eval", type=int, default=18)
    p.add_argument("--k-adapt-max", type=int, default=28)
    p.add_argument("--use-triton", action="store_true")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    device = exp_harness.resolve_device(args.device)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = _parse_arms(args.arms)
    exp_harness.seed_all(seeds[0])
    preflight = _preflight_cuda_probe(device, args.scale, args.use_triton)
    eval_sets = {
        d: clrs.sample_batch(TASK, clrs.N_NODES, d, args.n_eval, random.Random(10_000 + d), exact_depth=True, is_eval=True)
        for d in clrs.ALL_DEPTHS
    }  # fmt: skip
    cal_batch = clrs.sample_batch(TASK, clrs.N_NODES, max(clrs.ID_DEPTHS), args.n_eval, random.Random(20_000))  # fmt: skip
    shortcuts = clrs.audit_shortcuts(TASK, eval_sets)
    arm_res: dict[str, object] = {}
    metrics = ("acc_id", "acc_id_adapt", "acc_ood", "acc_ood_adapt", "acc_k40_id", "acc_k40_ood", "r_d_k")  # fmt: skip

    def _flush() -> None:
        payload: dict[str, object] = {
            "config": {
                "task": TASK, "scale": args.scale, "device": str(device), "steps": args.steps,
                "batch_size": args.batch_size, "lr": args.lr, "lr_muon": args.lr_muon,
                "seeds": seeds, "arms": list(arms), "use_triton": bool(args.use_triton),
                "n_eval": args.n_eval, "k_eval": args.k_eval, "k_adapt_max": args.k_adapt_max,
                "preflight": preflight,
            },
            "shortcuts": shortcuts,
            "arms": arm_res,
        }  # fmt: skip
        exp_harness.save_strict_json(args.out, payload)

    for arm in arms:
        runs: list[dict[str, object]] = []
        for s in seeds:
            runs.append(_train_eval_one(arm, s, args, device, eval_sets, cal_batch))
            arm_res[arm] = {
                "runs": list(runs),
                **{k: exp_harness.mean_std([float(str(r[k])) for r in runs]) for k in metrics},
            }
            _flush()
    print(f"Sauvegardé : {args.out}", flush=True)


if __name__ == "__main__":
    main()
