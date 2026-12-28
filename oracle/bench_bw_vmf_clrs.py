"""Banc comparatif décisif `CLRS N=36` : `NoRoPE+tau` vs `Householder-WY` vs `BW-vMF-CRP`."""

from __future__ import annotations

import argparse
import math
import random
import statistics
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
from oracle import bench_mars_a100_n2 as mars
from oracle import (
    bw_vmf_chunk,
    bw_vmf_crp,
    exp_harness,
    geodesic_fixed_point,
    householder_wy,
    klein_gdn,
    meta_klein_gdn,
    unified_od_lm,
)

ArmName = Literal[
    "T0_gpt_norope_learntau",
    "T1_householder_wy_fp",
    "T3_bw_vmf_crp_fp",
    "T4_bw_vmf_persist_fp",
    "T5_bw_vmf_persist_bnull_fp",
    "T6_bw_vmf_sovereign_fp",
    "T7_klein_gdn_fp",
    "T8_meta_klein_gdn_fp",
]
ALL_ARMS: tuple[ArmName, ...] = (
    "T0_gpt_norope_learntau",
    "T1_householder_wy_fp",
    "T3_bw_vmf_crp_fp",
    "T4_bw_vmf_persist_fp",
    "T5_bw_vmf_persist_bnull_fp",
    "T6_bw_vmf_sovereign_fp",
    "T7_klein_gdn_fp",
    "T8_meta_klein_gdn_fp",
)
TASK: clrs.TaskName = "clrs_sink_color"
DEFAULT_OUT = ROOT / "experiments/research/results/bench_bw_vmf_clrs.json"
METRICS = (
    "acc_id",
    "acc_id_adapt",
    "acc_ood",
    "acc_ood_adapt",
    "acc_k40_id",
    "acc_k40_ood",
    "r_d_k",
)


def _sf(val: float, default: float = 0.0) -> float:
    return val if math.isfinite(val) else default


class _CLRSKleinGDNWrapper(mars.WrappedCLRS):
    """Enveloppe CLRS dédiée à `KleinGDNLM` sans modifier `bench_mars_a100_n2.py`."""

    def _call_eq(
        self, emb: torch.Tensor, k_iters: int, grad_iters: int
    ) -> bw_vmf_chunk.EquilibriumOutput:
        assert isinstance(self.backbone, klein_gdn.KleinGDNLM)
        eq = self.backbone.forward_equilibrium(
            k_iters=k_iters, grad_iters=grad_iters, inputs_embeds=emb
        )
        return bw_vmf_chunk.EquilibriumOutput(
            logits=eq.logits,
            final_vel=eq.final_vel,
            mean_vel_tail=eq.mean_vel_tail,
            max_sphere_drift=eq.max_sphere_drift,
            vel_trace=eq.vel_trace,
            logits_prev=eq.logits_prev,
            vel_sq_last=eq.vel_sq_last,
            vel_sq_prev=eq.vel_sq_prev,
        )

    @torch.no_grad()
    def forward_adaptive(
        self, records: torch.Tensor, k_max: int, eps_halt: float
    ) -> bw_vmf_chunk.AdaptiveOutput:
        assert isinstance(self.backbone, klein_gdn.KleinGDNLM)
        t = int(records.shape[1])
        q = torch.arange(t - clrs.N_QUERIES, t, device=records.device).expand(
            int(records.shape[0]), -1
        )
        ad = self.backbone.forward_adaptive(
            k_min=2,
            k_max=k_max,
            eps_halt=eps_halt,
            query_pos=q,
            inputs_embeds=self.encoder(records),
        )
        return bw_vmf_chunk.AdaptiveOutput(
            logits=ad.logits,
            k_used=ad.k_used,
            vel_trace=ad.vel_trace,
            max_sphere_drift=ad.max_sphere_drift,
        )


class _CLRSMetaKleinGDNWrapper(mars.WrappedCLRS):
    """Enveloppe CLRS dédiée à `MetaKleinGDNLM` (point fixe Macro RBW + routeur causal)."""

    backbone: meta_klein_gdn.MetaKleinGDNLM

    def forward_queries_with_aux(
        self, records: torch.Tensor, k_iters: int, grad_iters: int
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        meta_klein_gdn.MetaRouterAux,
    ]:
        emb: torch.Tensor = self.encoder(records)
        eq, aux = self.backbone.forward_equilibrium(
            k_iters=k_iters, grad_iters=grad_iters, inputs_embeds=emb
        )
        lp = eq.logits_prev[:, -clrs.N_QUERIES :] if eq.logits_prev is not None else None
        vl = eq.vel_sq_last[:, -clrs.N_QUERIES :].mean() if eq.vel_sq_last is not None else eq.final_vel.mean()  # fmt: skip
        vp = eq.vel_sq_prev[:, -clrs.N_QUERIES :].mean() if eq.vel_sq_prev is not None else vl
        return eq.logits[:, -clrs.N_QUERIES :], lp, 0.5 * (vp + vl), aux

    def _call_eq(
        self, emb: torch.Tensor, k_iters: int, grad_iters: int
    ) -> bw_vmf_chunk.EquilibriumOutput:
        assert isinstance(self.backbone, meta_klein_gdn.MetaKleinGDNLM)
        eq, _ = self.backbone.forward_equilibrium(
            k_iters=k_iters, grad_iters=grad_iters, inputs_embeds=emb
        )
        return bw_vmf_chunk.EquilibriumOutput(
            logits=eq.logits,
            final_vel=eq.final_vel,
            mean_vel_tail=eq.mean_vel_tail,
            max_sphere_drift=eq.max_sphere_drift,
            vel_trace=eq.vel_trace,
            logits_prev=eq.logits_prev,
            vel_sq_last=eq.vel_sq_last,
            vel_sq_prev=eq.vel_sq_prev,
        )

    @torch.no_grad()
    def forward_adaptive(
        self, records: torch.Tensor, k_max: int, eps_halt: float
    ) -> bw_vmf_chunk.AdaptiveOutput:
        assert isinstance(self.backbone, meta_klein_gdn.MetaKleinGDNLM)
        ad = self.backbone.forward_adaptive(
            k_max=k_max,
            eps_halt=eps_halt,
            k_min=2,
            inputs_embeds=self.encoder(records),
        )
        return bw_vmf_chunk.AdaptiveOutput(
            logits=ad.logits,
            k_used=ad.k_used,
            vel_trace=ad.vel_trace,
            max_sphere_drift=ad.max_sphere_drift,
        )


def build_arm(
    arm: ArmName, seed: int, scale: Literal["cpu", "gpu", "smoke"], use_triton: bool
) -> mars.WrappedCLRS:
    """Construit l'un des bras appariés (~2.56M GPU / ~235K CPU, écart `< 1 %`)."""
    g = scale == "gpu"
    d, h, ds, cs = (320, 5, 64, 64) if g else (96, 3, 32, 32)
    bb: nn.Module
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if arm == "T8_meta_klein_gdn_fp":
            if g:
                mcfg = meta_klein_gdn.MetaKleinGDNConfig.clrs_2m5(
                    vocab_size=clrs.N_CLASSES, use_fla=use_triton
                )
            else:
                mcfg = meta_klein_gdn.MetaKleinGDNConfig(
                    vocab_size=clrs.N_CLASSES,
                    tie_weights=False,
                    d_model=96,
                    n_heads=3,
                    l_enc=1,
                    l_macro=2,
                    l_dec=1,
                    d_key_micro=32,
                    d_key_macro=64,
                    d_ff_micro=96,
                    d_ff_macro=128,
                    use_fla=use_triton,
                    chunk_size=cs,
                )
            return _CLRSMetaKleinGDNWrapper(
                meta_klein_gdn.MetaKleinGDNLM(mcfg), mcfg.d_model, lam_fp=0.05
            )
        if arm == "T0_gpt_norope_learntau":
            gcfg = unified_od_lm.ModdedNanoGPTConfig(
                clrs.N_CLASSES, d, 2, h, 1344 if g else 408, 64, use_value_residual=False
            )
            bb = mars.NoRoPELearnTauGPTLM(gcfg, lam_fp=0.05)
        elif arm == "T1_householder_wy_fp":
            fcfg = geodesic_fixed_point.GeodesicFPConfig(
                clrs.N_CLASSES,
                d,
                2,
                h,
                1184 if g else 360,
                ds,
                chunk_size=cs,
                parallel_block=False,
                use_x0_skip=True,
                dt_step=0.5,
                lam_fp=0.05,
                use_triton=use_triton,
                use_conv=False,
            )
            bb = geodesic_fixed_point.GeodesicFixedPointLM(fcfg)
            lam_s = 0.1 * math.sqrt(float(ds)) / 32.0
            for blk in bb.blocks:
                assert isinstance(blk, unified_od_lm.UnifiedODBlock) and blk.lam_0 is not None
                with torch.no_grad():
                    blk.lam_0.fill_(lam_s)
        elif arm == "T6_bw_vmf_sovereign_fp":
            scfg = bw_vmf_chunk.BWVMFChunkConfig(
                vocab_size=clrs.N_CLASSES,
                d_model=d,
                n_layers=2,
                n_heads=h,
                d_ff=896 if g else 272,
                n_slots=64,
                chunk_size=cs,
                kappa=8.0,
                lam_0_init=0.05,
                use_x0_skip=True,
                k_train=6,
                compile_chunk=False,
                use_kernels=use_triton,
                prec_update_every=1,
            )
            bb = bw_vmf_chunk.BWVMFChunkLM(scfg)
        elif arm == "T7_klein_gdn_fp":
            kcfg = klein_gdn.KleinGDNConfig(
                vocab_size=clrs.N_CLASSES,
                d_model=d,
                n_layers=2,
                n_heads=h,
                d_state=128 if g else 64,
                d_ff=800 if g else 224,
                rot_frac=0.5,
                tau_init=1.0,
                lam_0_init=0.05,
                use_x0_skip=True,
                tie_weights=False,
                k_train=6,
                use_fla=use_triton,
                chunk_size=cs,
            )
            return _CLRSKleinGDNWrapper(klein_gdn.KleinGDNLM(kcfg), d, lam_fp=0.05)
        else:
            bcfg = bw_vmf_crp.BWVMFCRPConfig(
                clrs.N_CLASSES,
                d,
                2,
                h,
                896 if g else 272,
                n_slots=64,
                cos_0=0.65,
                kappa=8.0,
                tau_min=4.0,
                tau_max=32.0,
                tau_init=8.0,
                alpha_bias=-6.0,
                gate_bias=2.0,
                beta_bias=2.0,
                lam_fp=0.05,
                lam_0_init=0.03,
                use_x0_skip=True,
                use_triton=use_triton,
                persistent_memory=(arm in ("T4_bw_vmf_persist_fp", "T5_bw_vmf_persist_bnull_fp")),
                learn_read_null=(arm == "T5_bw_vmf_persist_bnull_fp"),
                read_null_init=0.35,
            )
            bb = bw_vmf_crp.BWVMFCRPLoopedLM(bcfg)
    return mars.WrappedCLRS(bb, d, lam_fp=0.05)


def _check_triton_parity_cuda(
    dev: torch.device, scale: Literal["cpu", "gpu", "smoke"]
) -> dict[str, float]:
    """Vérifie strictement la parité Triton vs PyTorch ref (fwd `< 1e-4`, bwd `< 5e-4`)."""
    t_len, bsz, n_h, m = 44, 4, (5 if scale == "gpu" else 3), 64
    d_h = 64 if scale == "gpu" else 32
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(123)
        q0 = F.normalize(torch.randn((t_len, bsz, n_h, d_h), device=dev), p=2.0, dim=-1)
        k0 = F.normalize(torch.randn((t_len, bsz, n_h, d_h), device=dev), p=2.0, dim=-1)
        v0 = F.normalize(torch.randn((t_len, bsz, n_h, d_h), device=dev), p=2.0, dim=-1)
        g0 = torch.sigmoid(torch.randn((t_len, bsz, n_h, 1), device=dev) + 1.0)
        b0 = torch.sigmoid(torch.randn((t_len, bsz, n_h, 1), device=dev) + 1.0)
        a0 = torch.sigmoid(torch.randn((t_len, bsz, n_h, 1), device=dev) - 2.0)
        t0 = torch.linspace(4.5, 30.0, n_h, device=dev)
        bn0 = torch.linspace(0.05, 0.72, n_h, device=dev)
        st0 = bw_vmf_crp.bw_vmf_crp_init_state(bsz, n_h, m, d_h, dev)

        qr, kr, vr, gr, br, ar, tr, bnr = (
            x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0, a0, t0, bn0)
        )
        qt, kt, vt, gt, bt, at, tt, bnt = (
            x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0, a0, t0, bn0)
        )
        inputs_ref = (qr, kr, vr, gr, br, ar, tr, bnr)
        inputs_tri = (qt, kt, vt, gt, bt, at, tt, bnt)

        y_ref, st_ref = bw_vmf_crp.bw_vmf_crp_scan_ref(
            qr, kr, vr, gr, br, ar, tr, st0, b_null=bnr, use_live_dk=True
        )
        y_tri, st_tri = bw_vmf_crp.bw_vmf_crp_scan_triton(
            qt, kt, vt, gt, bt, at, tt, st0, b_null=bnt
        )
        with torch.no_grad():
            y_ng, _ = bw_vmf_crp.bw_vmf_crp_scan_triton(q0, k0, v0, g0, b0, a0, t0, st0, b_null=bn0)

        dy = torch.randn_like(y_ref)
        dk_f = torch.randn_like(st_ref.keys) * 0.1
        dv_f = torch.randn_like(st_ref.values) * 0.1

        fwd_y = float((y_ref - y_tri).abs().max().item())
        fwd_ng = float((y_ref.detach() - y_ng).abs().max().item())
        fwd_k = float((st_ref.keys - st_tri.keys).abs().max().item())
        fwd_v = float((st_ref.values - st_tri.values).abs().max().item())
        fwd_p = float((st_ref.prec - st_tri.prec).abs().max().item())
        fwd_c = float((st_ref.counts - st_tri.counts).abs().max().item())
        fwd_dk = float((st_ref.d_k - st_tri.d_k).abs().max().item())
        fwd_max = max(fwd_y, fwd_ng, fwd_k, fwd_v, fwd_p, fwd_c, fwd_dk)

        loss_ref = (y_ref * dy).sum() + (st_ref.keys * dk_f).sum() + (st_ref.values * dv_f).sum()
        loss_tri = (y_tri * dy).sum() + (st_tri.keys * dk_f).sum() + (st_tri.values * dv_f).sum()
        torch.autograd.backward(loss_ref)
        torch.autograd.backward(loss_tri)

        grad_names = ("dq", "dk", "dv", "dg", "dbeta", "dalpha", "dtau", "db_null")
        bwd_errs: dict[str, float] = {}
        for name, xr, xt in zip(grad_names, inputs_ref, inputs_tri, strict=True):
            assert xr.grad is not None and xt.grad is not None
            bwd_errs[name] = float((xr.grad - xt.grad).abs().max().item())
        bwd_max = max(bwd_errs.values())

        # Parité avec historique pré-écriture différenciable (d_k_hist, d_v_hist)
        qr_h, kr_h, vr_h, gr_h, br_h, ar_h, tr_h, bnr_h = (
            x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0, a0, t0, bn0)
        )
        qt_h, kt_h, vt_h, gt_h, bt_h, at_h, tt_h, bnt_h = (
            x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0, a0, t0, bn0)
        )
        yr_h, str_h, (khr, vhr, phr, chr_, dkhr) = bw_vmf_crp.bw_vmf_crp_scan_with_history_ref(
            qr_h, kr_h, vr_h, gr_h, br_h, ar_h, tr_h, st0, b_null=bnr_h, use_live_dk=True
        )
        yt_h, stt_h, (kht, vht, pht, cht, dkht) = bw_vmf_crp.bw_vmf_crp_scan_with_history_triton(
            qt_h, kt_h, vt_h, gt_h, bt_h, at_h, tt_h, st0, b_null=bnt_h
        )
        with torch.no_grad():
            yr_ng, _, h_ref_ng = bw_vmf_crp.bw_vmf_crp_scan_with_history_ref(
                q0, k0, v0, g0, b0, a0, t0, st0, b_null=bn0, use_live_dk=True
            )
            yt_ng, _, h_tri_ng = bw_vmf_crp.bw_vmf_crp_scan_with_history_triton(
                q0, k0, v0, g0, b0, a0, t0, st0, b_null=bn0
            )
        fwd_hist_ng = max(
            float((yr_ng - yt_ng).abs().max().item()),
            *(float((a - b).abs().max().item()) for a, b in zip(h_ref_ng, h_tri_ng, strict=True)),
        )
        fwd_hist_max = max(
            float((yr_h - yt_h).abs().max().item()),
            float((str_h.keys - stt_h.keys).abs().max().item()),
            float((str_h.values - stt_h.values).abs().max().item()),
            float((str_h.prec - stt_h.prec).abs().max().item()),
            float((str_h.counts - stt_h.counts).abs().max().item()),
            float((str_h.d_k - stt_h.d_k).abs().max().item()),
            float((khr - kht).abs().max().item()),
            float((vhr - vht).abs().max().item()),
            float((phr - pht).abs().max().item()),
            float((chr_ - cht).abs().max().item()),
            float((dkhr - dkht).abs().max().item()),
        )
        dkh_g = torch.randn_like(khr) * 0.05
        dvh_g = torch.randn_like(vhr) * 0.05
        loss_rh = (
            (yr_h * dy).sum()
            + (str_h.keys * dk_f).sum()
            + (str_h.values * dv_f).sum()
            + (khr * dkh_g).sum()
            + (vhr * dvh_g).sum()
        )
        loss_th = (
            (yt_h * dy).sum()
            + (stt_h.keys * dk_f).sum()
            + (stt_h.values * dv_f).sum()
            + (kht * dkh_g).sum()
            + (vht * dvh_g).sum()
        )
        torch.autograd.backward(loss_rh)
        torch.autograd.backward(loss_th)
        hist_bwd_errs: dict[str, float] = {}
        for name, xr, xt in zip(
            grad_names,
            (qr_h, kr_h, vr_h, gr_h, br_h, ar_h, tr_h, bnr_h),
            (qt_h, kt_h, vt_h, gt_h, bt_h, at_h, tt_h, bnt_h),
            strict=True,
        ):
            assert xr.grad is not None and xt.grad is not None
            hist_bwd_errs[name] = float((xr.grad - xt.grad).abs().max().item())
        hist_bwd_max = max(hist_bwd_errs.values())

        # Parité du chemin `b_null=None` (`ctx.needs_input_grad[7] == False`, T3/T4)
        qn_r, kn_r, vn_r, gn_r, bn_r, an_r, tn_r = (
            x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0, a0, t0)
        )
        qn_t, kn_t, vn_t, gn_t, bn_t, an_t, tn_t = (
            x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0, a0, t0)
        )
        yn_r, _ = bw_vmf_crp.bw_vmf_crp_scan_ref(
            qn_r, kn_r, vn_r, gn_r, bn_r, an_r, tn_r, st0, b_null=None, use_live_dk=True
        )
        yn_t, _ = bw_vmf_crp.bw_vmf_crp_scan_triton(
            qn_t, kn_t, vn_t, gn_t, bn_t, an_t, tn_t, st0, b_null=None
        )
        torch.autograd.backward((yn_r * dy).sum())
        torch.autograd.backward((yn_t * dy).sum())
        none_fwd = float((yn_r - yn_t).abs().max().item())
        none_bwd = max(
            float((xr.grad - xt.grad).abs().max().item())
            for xr, xt in zip(
                (qn_r, kn_r, vn_r, gn_r, bn_r, an_r, tn_r),
                (qn_t, kn_t, vn_t, gn_t, bn_t, an_t, tn_t),
                strict=True,
            )
            if xr.grad is not None and xt.grad is not None
        )

        report = {
            "fwd_max_abs": fwd_max,
            "fwd_nograd_abs": fwd_ng,
            "fwd_hist_max_abs": fwd_hist_max,
            "fwd_hist_nograd_abs": fwd_hist_ng,
            "bwd_max_abs": bwd_max,
            "hist_bwd_max_abs": hist_bwd_max,
            "none_bnull_fwd_abs": none_fwd,
            "none_bnull_bwd_abs": none_bwd,
            **{f"bwd_{k}": v for k, v in bwd_errs.items()},
            **{f"hist_bwd_{k}": v for k, v in hist_bwd_errs.items()},
        }
        if (
            fwd_max >= 1e-4
            or fwd_hist_max >= 1e-4
            or fwd_hist_ng >= 1e-4
            or none_fwd >= 1e-4
            or bwd_max >= 5e-4
            or hist_bwd_max >= 5e-4
            or none_bwd >= 5e-4
        ):
            raise RuntimeError(f"Échec parité Triton vs PyTorch ref BW-vMF-CRP : {report}")
        return report
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _check_klein_gdn_fla_parity_clrs_cuda(dev: torch.device) -> dict[str, object]:
    """Vérifie `fla` sur la géométrie exacte `CLRS` (`T=44, H=5, K=128, V=64, beta in [0.1, 1.8]`)."""
    if not klein_gdn.FLA_AVAILABLE:
        raise RuntimeError("fla.ops.gated_delta_rule requis pour T7_klein_gdn_fp sur CUDA")
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(2029)
        bsz, t_len, n_h, d_k, d_v = 2, 44, 5, 128, 64
        q0 = F.normalize(torch.randn((bsz, t_len, n_h, d_k), device=dev), p=2.0, dim=-1)
        k0 = F.normalize(torch.randn((bsz, t_len, n_h, d_k), device=dev), p=2.0, dim=-1)
        v0 = torch.randn((bsz, t_len, n_h, d_v), device=dev) * 0.5
        b0 = 0.1 + 1.7 * torch.rand((bsz, t_len, n_h), device=dev)
        g0 = -0.001 - 0.999 * torch.rand((bsz, t_len, n_h), device=dev)
        qr, kr, vr, br, gr = (x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, b0, g0))
        qf, kf, vf, bf, gf = (x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, b0, g0))
        y_ref, sf_ref = klein_gdn.klein_gdn_sequential_ref(qr, kr, vr, br, gr, None)
        y_tst, sf_tst = klein_gdn.klein_gdn_scan(
            qf, kf, vf, bf, gf, None, chunk_size=64, use_fla=True
        )
        assert sf_ref is not None and sf_tst is not None
        fwd_y = float((y_ref - y_tst).abs().max().item())
        fwd_s = float((sf_ref - sf_tst).abs().max().item())
        dy = torch.randn_like(y_ref)
        ds = torch.randn_like(sf_ref) * 0.1
        torch.autograd.backward((y_ref * dy).sum() + (sf_ref * ds).sum())
        torch.autograd.backward((y_tst * dy).sum() + (sf_tst * ds).sum())
        bwd_rel = {
            name: float((xr.grad - xt.grad).norm().item() / xr.grad.norm().clamp_min(1e-6).item())
            for name, xr, xt in zip(
                ("dq", "dk", "dv", "dbeta", "dg"),
                (qr, kr, vr, br, gr),
                (qf, kf, vf, bf, gf),
                strict=True,
            )
            if xr.grad is not None and xt.grad is not None
        }
        if fwd_y >= 2e-2 or fwd_s >= 2e-2 or max(bwd_rel.values()) >= 5e-2:
            raise RuntimeError(
                f"Échec parité fla CLRS (T=44,H=5) : fwd_y={fwd_y:.3e}, fwd_s={fwd_s:.3e}, bwd={bwd_rel}"
            )
        return {"fwd_y_abs": round(fwd_y, 6), "fwd_s_abs": round(fwd_s, 6), "bwd_rel_l2": bwd_rel}
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _check_meta_klein_gdn_fla_varlen_clrs_cuda(dev: torch.device) -> dict[str, object]:
    """Vérifie `fla` varlen RBW multi-chunks + `K_i=1` + Dummy Tail & `pad=0` (`K=128, V=64`)."""
    if not klein_gdn.FLA_AVAILABLE:
        raise RuntimeError("fla.ops.gated_delta_rule requis pour T8_meta_klein_gdn_fp sur CUDA")
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(2031)
        n_h, d_k, d_v = 4, 128, 64
        cases = (
            ("multi_chunk_k1_tail", 256, [0, 1, 75, 210, 256], 3),
            ("multi_chunk_exact_pad0", 192, [0, 75, 192], 2),
        )
        reports: dict[str, object] = {}
        for case_name, m_pad, cu_list, n_active in cases:
            m_real = cu_list[n_active]
            q0 = F.normalize(torch.randn((1, m_pad, n_h, d_k), device=dev), p=2.0, dim=-1)
            k0 = F.normalize(torch.randn((1, m_pad, n_h, d_k), device=dev), p=2.0, dim=-1)
            v0 = torch.randn((1, m_pad, n_h, d_v), device=dev) * 0.5
            b0 = 0.2 + 1.5 * torch.rand((1, m_pad, n_h), device=dev)
            g0 = -0.002 - 0.5 * torch.rand((1, m_pad, n_h), device=dev)
            if m_real < m_pad:
                q0[:, m_real:] = 0.0
                k0[:, m_real:] = 0.0
                v0[:, m_real:] = 0.0
                b0[:, m_real:] = 0.0
                g0[:, m_real:] = 0.0
            cu = torch.tensor(cu_list, device=dev, dtype=torch.long)
            qr, kr, vr, br, gr = (
                x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, b0, g0)
            )
            qf, kf, vf, bf, gf = (
                x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, b0, g0)
            )
            yr, sr = meta_klein_gdn._rbw_gdn_varlen_torch(
                qr, kr, vr, br, gr, cu, n_active=n_active, output_final_state=True
            )
            yf, sf = meta_klein_gdn.rbw_gdn_varlen_scan(
                qf, kf, vf, bf, gf, cu, n_active=n_active, use_fla=True, output_final_state=True
            )
            assert sr is not None and sf is not None
            fwd_y = float((yr[:, :m_real] - yf[:, :m_real]).abs().max().item())
            fwd_s = float((sr - sf).abs().max().item())
            dy = torch.randn_like(yr)
            if m_real < m_pad:
                dy[:, m_real:] = 0.0
            ds = torch.randn_like(sr) * 0.1
            torch.autograd.backward((yr * dy).sum() + (sr * ds).sum())
            torch.autograd.backward((yf * dy).sum() + (sf * ds).sum())
            bwd_rel: dict[str, float] = {}
            for name, xr, xt in zip(
                ("dq", "dk", "dv", "dbeta", "dg"),
                (qr, kr, vr, br, gr),
                (qf, kf, vf, bf, gf),
                strict=True,
            ):
                assert xr.grad is not None and xt.grad is not None, (
                    f"Gradient manquant pour {name} ({case_name})"
                )
                bwd_rel[name] = float(
                    (xr.grad - xt.grad).norm().item() / xr.grad.norm().clamp_min(1e-6).item()
                )
            if fwd_y >= 2e-2 or fwd_s >= 2e-2 or max(bwd_rel.values()) >= 2e-2:
                raise RuntimeError(
                    f"Échec parité fla varlen CLRS ({case_name}) : "
                    f"fwd_y={fwd_y:.3e}, fwd_s={fwd_s:.3e}, bwd={bwd_rel}"
                )
            reports[case_name] = {
                "fwd_y_abs": round(fwd_y, 6),
                "fwd_s_abs": round(fwd_s, 6),
                "bwd_rel_l2": bwd_rel,
            }
        return reports
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _preflight(
    dev: torch.device,
    scale: Literal["cpu", "gpu", "smoke"],
    triton: bool,
    bsz: int,
    arms: list[ArmName],
) -> dict[str, object]:
    use_cuda = triton and dev.type == "cuda"
    wy_backend = (
        "fla"
        if (use_cuda and householder_wy.FLA_AVAILABLE)
        else ("triton_2plus2" if (use_cuda and householder_wy.TRITON_AVAILABLE) else "pytorch")
    )
    bw_backend = "triton_sram" if (use_cuda and bw_vmf_crp.TRITON_AVAILABLE) else "pytorch_ref"
    has_bw = any(
        a in ("T3_bw_vmf_crp_fp", "T4_bw_vmf_persist_fp", "T5_bw_vmf_persist_bnull_fp")
        for a in arms
    )
    triton_parity: dict[str, float] | None = None
    if has_bw and use_cuda and bw_vmf_crp.TRITON_AVAILABLE:
        triton_parity = _check_triton_parity_cuda(dev, scale)
    klein_fla_parity: dict[str, object] | None = None
    if "T7_klein_gdn_fp" in arms and dev.type == "cuda" and triton:
        klein_fla_parity = _check_klein_gdn_fla_parity_clrs_cuda(dev)
    meta_klein_fla_parity: dict[str, object] | None = None
    if "T8_meta_klein_gdn_fp" in arms and dev.type == "cuda" and triton:
        meta_klein_fla_parity = _check_meta_klein_gdn_fla_varlen_clrs_cuda(dev)

    b = clrs.sample_batch(
        TASK, clrs.N_NODES, 3, min(bsz, 32 if dev.type == "cuda" else 4), random.Random(999)
    )
    rec, tgt, amp = b.records.to(dev), b.targets.to(dev), dev.type == "cuda"
    params: dict[str, int] = {}
    ms_step: dict[str, float] = {}
    peak_gb: dict[str, float] = {}
    for arm in arms:
        m = build_arm(arm, 0, scale, triton).to(dev)
        params[arm] = m.num_parameters()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = 0.0
        for it in range(3 if dev.type == "cuda" else 1):
            if it == 1 and dev.type == "cuda":
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            m.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                if isinstance(m, _CLRSMetaKleinGDNWrapper):
                    lq, _, vel, aux = m.forward_queries_with_aux(
                        rec, 7 if dev.type == "cuda" else 3, 6 if dev.type == "cuda" else 2
                    )
                    full_tgt = torch.full(
                        (rec.shape[0], rec.shape[1]), -100, device=dev, dtype=torch.long
                    )
                    full_tgt[:, -clrs.N_QUERIES :] = tgt
                    ell = torch.zeros_like(full_tgt, dtype=torch.float32)
                    ell[:, -clrs.N_QUERIES :] = F.cross_entropy(
                        lq.float().reshape(-1, clrs.N_CLASSES),
                        tgt.reshape(-1),
                        reduction="none",
                    ).reshape(rec.shape[0], clrs.N_QUERIES)
                    fe_loss, _ = m.backbone.compute_loss_from_per_token_nll(
                        ell, full_tgt, aux, lambda_c_eff=m.backbone.cfg.lambda_c
                    )
                    loss = fe_loss + m.lam_fp * vel
                else:
                    lq, _, vel = m.forward_queries(
                        rec, 7 if dev.type == "cuda" else 3, 6 if dev.type == "cuda" else 2
                    )
                    loss = (
                        F.cross_entropy(lq.reshape(-1, clrs.N_CLASSES), tgt.reshape(-1))
                        + 0.05 * vel
                    )
            torch.autograd.backward(loss)
            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"Sonde pré-vol non finie sur {arm}")
            if not all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None):
                raise RuntimeError(f"Gradient non fini en sonde pré-vol sur {arm}")
        if dev.type == "cuda":
            torch.cuda.synchronize()
            ms_step[arm] = round(1000.0 * (time.perf_counter() - t0) / 2.0, 2)
            peak_gb[arm] = round(torch.cuda.max_memory_allocated(dev) / float(2**30), 2)
        del m
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    info: dict[str, object] = {
        "wy_backend": wy_backend,
        "bw_backend": bw_backend,
        "triton_parity": triton_parity,
        "klein_fla_parity": klein_fla_parity,
        "meta_klein_fla_parity": meta_klein_fla_parity,
        "device": str(dev),
        "params": params,
        "ms_per_step_k7": ms_step,
        "peak_vram_gb": peak_gb,
    }
    print(f"[preflight] {info}", flush=True)
    return info


def _build_clrs_optimizer(
    arm: ArmName, m: nn.Module, lr: float, dev: torch.device
) -> torch.optim.AdamW:
    """Construit AdamW en excluant `p_rkhs`, `w_gates.weight`, `.router.*`, `.gamma_macro` du `weight_decay`."""
    if arm not in ("T7_klein_gdn_fp", "T8_meta_klein_gdn_fp"):
        return exp_harness.build_adamw_groups(m, lr=lr, weight_decay=0.01, fused=dev.type == "cuda")
    no_decay_suffixes = (".p_rkhs", ".w_gates.weight", ".gamma_macro")

    def _is_no_decay(name: str, p: torch.Tensor) -> bool:
        return (
            p.ndim < 2
            or name.endswith(no_decay_suffixes)
            or name == "gamma_macro"
            or ".router." in name
            or name.startswith("router.")
        )

    decay = [p for n, p in m.named_parameters() if p.requires_grad and not _is_no_decay(n, p)]
    no_decay = [p for n, p in m.named_parameters() if p.requires_grad and _is_no_decay(n, p)]
    groups: list[dict[str, object]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": 0.01})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lr, fused=dev.type == "cuda")


def _train_eval_one(
    arm: ArmName,
    seed: int,
    args: argparse.Namespace,
    dev: torch.device,
    eval_sets: dict[int, clrs.Batch],
    cal_batch: clrs.Batch,
) -> dict[str, object]:
    m = build_arm(arm, seed, args.scale, args.use_triton).to(dev)
    opt = _build_clrs_optimizer(arm, m, args.lr, dev)
    rng, amp, t0, last_loss = random.Random(seed + 17), dev.type == "cuda", time.perf_counter(), 0.0  # fmt: skip
    last_meta_met: dict[str, float] | None = None
    m.train()
    for step in range(args.steps):
        f = step / float(max(1, args.steps))
        n_a, q_d, k_it = (
            (8, 1, 3)
            if f < 0.2
            else (12, 2, 4)
            if f < 0.35
            else (16, 3, 5)
            if f < 0.5
            else (24, 4, 6)
            if f < 0.7
            else (clrs.N_NODES, 5, rng.randint(6, 8))
        )
        b = clrs.sample_batch(TASK, n_a, q_d, args.batch_size, rng, q_max_d=q_d)
        rec, tgt = b.records.to(dev), b.targets.to(dev)
        lr_c = exp_harness.cosine_lr(step, args.steps, args.lr, warmup_frac=0.08, min_ratio=0.1)
        for pg in opt.param_groups:
            pg["lr"] = lr_c
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
            if isinstance(m, _CLRSMetaKleinGDNWrapper):
                lq, lp, vel_q, aux = m.forward_queries_with_aux(rec, k_it, min(k_it, 6))
                full_targets = torch.full(
                    (rec.shape[0], rec.shape[1]), -100, device=dev, dtype=torch.long
                )
                full_targets[:, -clrs.N_QUERIES :] = tgt
                ell = torch.zeros_like(full_targets, dtype=torch.float32)
                ell[:, -clrs.N_QUERIES :] = F.cross_entropy(
                    lq.float().reshape(-1, clrs.N_CLASSES),
                    tgt.reshape(-1),
                    reduction="none",
                ).reshape(rec.shape[0], clrs.N_QUERIES)
                lam_c_eff = m.backbone.cfg.lambda_c * min(
                    1.0,
                    float(step + 1)
                    / float(max(1, int(m.backbone.cfg.lambda_warmup_frac * args.steps))),
                )
                fe_loss, last_meta_met = m.backbone.compute_loss_from_per_token_nll(
                    ell, full_targets, aux, lambda_c_eff=lam_c_eff
                )
                if lp is not None:
                    ce_cur = F.cross_entropy(lq.reshape(-1, clrs.N_CLASSES), tgt.reshape(-1))
                    ce_prev = F.cross_entropy(lp.reshape(-1, clrs.N_CLASSES), tgt.reshape(-1))
                    fe_loss = fe_loss + 0.5 * (ce_prev - ce_cur)
                loss = fe_loss + m.lam_fp * vel_q
            else:
                lq, lp, vel_q = m.forward_queries(rec, k_it, min(k_it, 6))
                ce = F.cross_entropy(lq.reshape(-1, clrs.N_CLASSES), tgt.reshape(-1))
                if lp is not None:
                    ce = 0.5 * (
                        ce + F.cross_entropy(lp.reshape(-1, clrs.N_CLASSES), tgt.reshape(-1))
                    )
                loss = ce + m.lam_fp * vel_q
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        last_loss = _sf(float(loss.item()), 99.0)
        if (step + 1) % 500 == 0:
            meta_log = (
                f" p={last_meta_met['p_mean']:.3f} comp={last_meta_met['compression_ratio']:.2f}x"
                if last_meta_met is not None
                else ""
            )
            print(
                f"    [{arm} s={seed}] step {step + 1}/{args.steps} loss={last_loss:.3f}"
                f"{meta_log} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    m.eval()
    with torch.no_grad():
        cv = m.forward_adaptive(cal_batch.records.to(dev), 11, 0.0).vel_trace[-1].detach().float()
        eps_halt = max(1e-6, _sf(float(torch.quantile(cv, 0.90).item()), 1e-4))
    acc_k: dict[str, float] = {}
    acc_ad: dict[str, float] = {}
    kh_map: dict[str, float] = {}
    k40_id: list[float] = []
    k40_ood: list[float] = []
    ds_all: list[float] = []
    ks_all: list[float] = []
    drift_max: float | None = None
    good_ex: dict[str, object] | None = None
    bad_ex: dict[str, object] | None = None
    bw_diag_acc: dict[str, list[float]] = {
        "mean_g_edge": [],
        "mean_g_query": [],
        "mean_used_slots": [],
        "r1_g_edge": [],
        "r1_g_query": [],
        "r1_used_slots": [],
        "r1_a_null": [],
        "rk_g_edge": [],
        "rk_g_query": [],
        "rk_used_slots": [],
        "rk_a_null": [],
        "tau_mean": [],
        "b_null_mean": [],
        "b_null_min": [],
        "b_null_max": [],
        "lam_0_mean": [],
    }
    meta_eval_p: list[float] = []
    meta_eval_ent: list[float] = []
    meta_b_gate: float | None = None
    meta_gamma: float | None = None
    with torch.no_grad():
        for d, b in eval_sets.items():
            rec = b.records.to(dev)
            slot = b.target_slot.to(dev)
            idx = torch.arange(int(b.targets.shape[0]))
            gold, idx_d = b.targets[idx, b.target_slot], idx.to(dev)
            pk = m.forward_queries(rec, args.k_eval, 0)[0].float()[idx_d, slot].argmax(-1).cpu()
            ad = m.forward_adaptive(rec, args.k_adapt_max, eps_halt)
            emb = m.encoder(rec)
            eq40 = m._call_eq(emb, 40, 0)
            if isinstance(m.backbone, meta_klein_gdn.MetaKleinGDNLM):
                _, aux_e = m.backbone.forward_equilibrium(
                    k_iters=args.k_eval, grad_iters=0, inputs_embeds=emb
                )
                meta_eval_p.append(float(aux_e.p_t.mean().item()))
                meta_eval_ent.append(
                    float(
                        -(aux_e.p_t * aux_e.log_p + (1.0 - aux_e.p_t) * aux_e.log_1mp).mean().item()
                    )
                )
                meta_b_gate = float(m.backbone.router.b_gate.detach().float().item())
                meta_gamma = float(m.backbone.gamma_macro.detach().float().mean().item())
            if isinstance(m.backbone, bw_vmf_crp.BWVMFCRPLoopedLM):
                diag = m.backbone.inspect_diagnostics(
                    emb, k_iters=args.k_eval, n_edge_tokens=int(emb.shape[1]) - clrs.N_QUERIES
                )
                for key, val in diag.items():
                    bw_diag_acc[key].append(val)
            if eq40.max_sphere_drift is not None:
                dm = _sf(float(eq40.max_sphere_drift), 1.0)
                drift_max = dm if drift_max is None else max(drift_max, dm)
            p40 = eq40.logits[:, -clrs.N_QUERIES :].float()[idx_d, slot].argmax(-1).cpu()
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
    ak40_id = sum(k40_id) / len(k40_id)
    ak40_ood = sum(k40_ood) / len(k40_ood)
    rdk = _sf(exp_harness.pearson_r(ds_all, ks_all))
    n_p = m.num_parameters()
    el = time.perf_counter() - t0
    bw_diag: dict[str, float] | None = None
    if bw_diag_acc["tau_mean"]:
        bw_diag = {k: round(sum(v) / len(v), 4) for k, v in bw_diag_acc.items()}
    meta_diag: dict[str, float] | None = None
    if meta_eval_p:
        p_eval_m = sum(meta_eval_p) / len(meta_eval_p)
        meta_diag = {
            "p_mean_eval": round(p_eval_m, 4),
            "compression_ratio_eval": round(1.0 / max(1e-4, p_eval_m), 3),
            "router_entropy_eval": round(sum(meta_eval_ent) / len(meta_eval_ent), 4),
            "b_gate": round(meta_b_gate or 0.0, 4),
            "gamma_macro_mean": round(meta_gamma or 1.0, 4),
        }
        if last_meta_met is not None:
            meta_diag["p_mean_train"] = round(last_meta_met["p_mean"], 4)
            meta_diag["compression_ratio_train"] = round(last_meta_met["compression_ratio"], 3)
    del m, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    diag_str = (
        f" | diag={bw_diag}"
        if bw_diag is not None
        else (f" | meta={meta_diag}" if meta_diag is not None else "")
    )
    print(
        f"  {arm} | s={seed} | p={n_p:,} | loss={last_loss:.3f} | ID={aid:.3f} "
        f"OOD={aod:.3f} (ad={aod_ad:.3f}) K40_id={ak40_id:.3f} r(d,K)={rdk:.3f}"
        f"{diag_str} | {el:.1f}s",
        flush=True,
    )
    res: dict[str, object] = {
        "seed": seed,
        "params": n_p,
        "final_loss": round(last_loss, 4),
        "acc_id": round(aid, 4),
        "acc_id_adapt": round(aid_ad, 4),
        "acc_ood": round(aod, 4),
        "acc_ood_adapt": round(aod_ad, 4),
        "acc_k40_id": round(ak40_id, 4),
        "acc_k40_ood": round(ak40_ood, 4),
        "r_d_k": round(rdk, 4),
        "eps_halt": round(eps_halt, 6),
        "drift_k40": drift_max,
        "acc_kmax": acc_k,
        "acc_adapt": acc_ad,
        "k_halt": kh_map,
        "good_example": good_ex,
        "bad_example": bad_ex,
        "elapsed_s": round(el, 2),
    }
    if bw_diag is not None:
        res.update(bw_diag)
    if meta_diag is not None:
        res.update(meta_diag)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="auto")
    p.add_argument("--scale", choices=("cpu", "gpu", "smoke"), default="gpu")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--seeds", default="0,1,2,3")
    p.add_argument("--arms", default=",".join(ALL_ARMS))
    p.add_argument("--n-eval", type=int, default=128)
    p.add_argument("--k-eval", type=int, default=18)
    p.add_argument("--k-adapt-max", type=int, default=28)
    p.add_argument("--use-triton", action="store_true")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    dev = exp_harness.resolve_device(args.device)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    req = [t.strip() for t in args.arms.split(",") if t.strip()]
    if bad := [t for t in req if t not in ALL_ARMS]:
        raise ValueError(f"Bras inconnus : {bad} (valides : {ALL_ARMS})")
    arms: list[ArmName] = [a for a in ALL_ARMS if a in req]
    exp_harness.seed_all(seeds[0])
    preflight = _preflight(dev, args.scale, args.use_triton, args.batch_size, arms)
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
    shortcuts, arm_res = clrs.audit_shortcuts(TASK, eval_sets), {}
    for arm in arms:
        runs: list[dict[str, object]] = []
        for s in seeds:
            runs.append(_train_eval_one(arm, s, args, dev, eval_sets, cal_batch))
            stats = {
                k: {
                    **exp_harness.mean_std([float(str(r[k])) for r in runs]),
                    "median": round(float(statistics.median(float(str(r[k])) for r in runs)), 4),
                }
                for k in METRICS
            }
            arm_res[arm] = {"runs": list(runs), **stats}
            exp_harness.save_strict_json(
                args.out,
                {
                    "config": {
                        "task": TASK,
                        "scale": args.scale,
                        "device": str(dev),
                        "steps": args.steps,
                        "batch_size": args.batch_size,
                        "lr": args.lr,
                        "seeds": seeds,
                        "arms": list(arms),
                        "use_triton": bool(args.use_triton),
                        "n_eval": args.n_eval,
                        "k_eval": args.k_eval,
                        "k_adapt_max": args.k_adapt_max,
                        "preflight": preflight,
                    },
                    "shortcuts": shortcuts,
                    "arms": arm_res,
                },
            )
        if dev.type == "cuda":
            torch._dynamo.reset()
    print(f"Sauvegardé : {args.out}", flush=True)


if __name__ == "__main__":
    main()
