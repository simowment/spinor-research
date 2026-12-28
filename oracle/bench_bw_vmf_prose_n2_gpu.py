"""Banc GPU `N2` prose longue `T=4096` : `BW-vMF-CRP` chunké `O(1)` vs `ModdedNanoGPT` & `UnifiedODLM`."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle import bench_bounds_n2_gpu as _bn2
from oracle import bench_compiled_wy_n2_gpu as _cwyn2
from oracle import bench_lie_depth_n2_gpu as _ld
from oracle import bench_multiplier_n2_gpu as _mn2
from oracle import bench_phase2_householder_gpu as _p2
from oracle import bench_phase2b_spinor_wy_gpu as _p2b
from oracle import bench_unified_vs_modded_n2_gpu as _uvm
from oracle import bw_vmf_crp as _bw
from oracle import sl2c_spinor as _sl2c
from oracle import unified_od_lm as _uod
from oracle.bench_n2_unified import _seed_all, _sync
from oracle.data_cleanup import FastCurriculumBPE
from oracle.fast_optim import _MuonBucket, clip_grad_norm_fast
from oracle.householder_wy import FLA_AVAILABLE, TRITON_AVAILABLE

PROSE_BW_ARMS: tuple[str, ...] = (
    "A0_modded_gpt_sota",
    "A2_unified_gk_8l",
    "A6_bw_vmf_8l",
    "A7_bw_vmf_conv_8l",
)


@dataclass(frozen=True)
class _CompatCfg:
    k_train: int
    dt_train: float


class _ProseEvalAdapter(nn.Module):
    """Adapte `ModdedNanoGPTCore`, `UnifiedODLM` et `BWVMFCRPLoopedLM` aux évaluateurs `N2`."""

    def __init__(self, m: nn.Module) -> None:
        super().__init__()
        self.m = m
        self.is_gpt = isinstance(m, _uod.ModdedNanoGPTCore)
        self.is_bw = isinstance(m, _bw.BWVMFCRPLoopedLM)
        self.is_gk = isinstance(m, _uod.UnifiedODLM)
        self.mode = "gk" if (self.is_gk or self.is_bw) else "euler"
        if self.is_gpt:
            self.cfg = _CompatCfg(1, 1.0)
        elif self.is_bw:
            assert isinstance(m, _bw.BWVMFCRPLoopedLM)
            self.cfg = _CompatCfg(m.cfg.k_train, 1.0)
        else:
            assert isinstance(m, _uod.UnifiedODLM)
            self.cfg = _CompatCfg(m.cfg.k_train, m.cfg.eff_dt)

    def forward(self, x: Tensor, *, n_loops: int | None = None, dt: float | None = None) -> Tensor:
        if isinstance(self.m, _uod.ModdedNanoGPTCore):
            out: Tensor = self.m(x)
            return out
        if isinstance(self.m, _bw.BWVMFCRPLoopedLM):
            return self.m.forward_prose(x, n_loops=n_loops, dt=dt)
        out2: Tensor = self.m(x, n_loops=n_loops, dt=dt)
        return out2

    def forward_logits_hidden_drift(
        self, x: Tensor, *, n_loops: int | None = None, dt: float | None = None
    ) -> tuple[Tensor, Tensor, float | None]:
        if isinstance(self.m, _uod.ModdedNanoGPTCore):
            h = self.m(x, return_hidden=True)
            return self.m.apply_softcap(self.m.head(h)), h, None
        assert isinstance(self.m, (_uod.UnifiedODLM, _bw.BWVMFCRPLoopedLM))
        return self.m.forward_logits_hidden_drift(x, n_loops=n_loops, dt=dt)

    def init_decode_states(self, bsz: int, dev: torch.device, dtype: torch.dtype) -> object:
        assert isinstance(self.m, (_uod.ModdedNanoGPTCore, _uod.UnifiedODLM, _bw.BWVMFCRPLoopedLM))
        return self.m.init_decode_states(bsz, dev, dtype)

    def step_decode(self, tok: Tensor, st: object) -> tuple[Tensor, Tensor, object]:
        assert isinstance(self.m, (_uod.ModdedNanoGPTCore, _uod.UnifiedODLM, _bw.BWVMFCRPLoopedLM))
        return self.m.step_decode(tok, st)  # type: ignore[arg-type]


class _ProseHiddenTrunk(nn.Module):
    def __init__(self, m: nn.Module) -> None:
        super().__init__()
        self.m = m

    def forward(self, ids: Tensor) -> Tensor:
        if isinstance(self.m, _bw.BWVMFCRPLoopedLM):
            return self.m.forward_prose(ids, return_hidden=True)
        out: Tensor = self.m(ids, return_hidden=True)
        return out


class _ProseMuonAdamW(_sl2c.BoundsMuonAdamW):
    """Étend `BoundsMuonAdamW` en routant `w_gates`, `raw_tau`, `raw_b_null` vers `adam_gates`."""

    def __init__(self, model: nn.Module, **kw: float) -> None:
        super().__init__(model, **kw)
        gate_suffixes = (".w_gates.weight", ".w_gates.bias", ".raw_tau", ".raw_b_null")
        move = [
            p for n, p in model.named_parameters() if p.requires_grad and n.endswith(gate_suffixes)
        ]
        if not move:
            return
        ids = {id(p) for p in move}
        self.muon_params = [p for p in self.muon_params if id(p) not in ids]
        kept = []
        for pg, lr in zip(self.adam.param_groups, self._adam_base_lrs, strict=True):
            pg["params"] = [p for p in pg["params"] if id(p) not in ids]
            if pg["params"]:
                kept.append((pg, lr))
        self.adam.param_groups[:] = [pg for pg, _ in kept]
        self._adam_base_lrs = tuple(lr for _, lr in kept)
        grp: dict[tuple[int, int, torch.dtype, torch.device], list[Tensor]] = {}
        for p in self.muon_params:
            grp.setdefault((p.shape[0], p.shape[1], p.dtype, p.device), []).append(p)

        def _mk_bucket(
            ps: list[Tensor], r: int, c: int, dt: torch.dtype, dv: torch.device
        ) -> _MuonBucket:
            return _MuonBucket(
                tuple(ps),
                torch.zeros((len(ps), r, c), dtype=dt, device=dv),
                math.sqrt(max(1.0, r / c)),
            )

        self.buckets = [_mk_bucket(ps, *k) for k, ps in grp.items()]
        lr_g = 0.5 * self.lr_adam_base
        self.adam.add_param_group({"params": move, "lr": lr_g, "weight_decay": 0.0})
        self._adam_base_lrs = (*self._adam_base_lrs, lr_g)
        for n in [k for k in self.param_routing if k.endswith(gate_suffixes)]:
            self.param_routing[n] = "adam_gates"


def build_prose_arm(
    arm: str, *, vocab_size: int, smoke: bool, use_triton: bool, chunk_size: int
) -> nn.Module:
    """Construit l'un des 4 bras iso-paramètres (~35.5M GPU / ~190K smoke CPU, écart `< 0.1 %`)."""
    if arm in ("A0_modded_gpt_sota", "A2_unified_gk_8l"):
        kw = (
            {"d_model": 64, "n_heads": 4, "d_ff": 128, "d_sphere": 16, "use_triton": False}
            if smoke
            else {
                "d_model": 512,
                "n_heads": 8,
                "d_ff": 1344,
                "d_sphere": 64,
                "use_triton": use_triton,
            }
        )
        return _uod.build_duel_arm(arm, vocab_size=vocab_size, tie_weights=False, **kw)  # type: ignore[arg-type]
    if arm in ("A6_bw_vmf_8l", "A7_bw_vmf_conv_8l"):
        use_conv = arm == "A7_bw_vmf_conv_8l"
        cfg = _bw.BWVMFCRPConfig(
            vocab_size=vocab_size,
            d_model=64 if smoke else 512,
            n_blocks_per_iter=2 if smoke else 8,
            n_heads=4 if smoke else 8,
            d_ff=(128 if smoke else (1512 if use_conv else 1520)),
            n_slots=16 if smoke else 64,
            cos_0=0.65,
            kappa=8.0,
            tau_min=4.0,
            tau_max=32.0,
            tau_init=8.0,
            alpha_bias=-6.0,
            gate_bias=2.0,
            beta_bias=2.0,
            lam_0_init=0.03,
            use_x0_skip=True,
            tie_weights=False,
            use_triton=use_triton,
            persistent_memory=False,
            learn_read_null=True,
            read_null_init=0.0,
            chunk_size=chunk_size,
            use_conv=use_conv,
            conv_kernel=4,
            k_train=1,
        )
        return _bw.BWVMFCRPLoopedLM(cfg)
    raise ValueError(f"Bras inconnu : {arm} (attendu dans {PROSE_BW_ARMS})")


def _check_chunked_triton_parity_cuda(dev: torch.device, chunk_size: int) -> dict[str, float]:
    """Vérifie en preflight :
    1) Parité Triton chunké (`T=60, C=24`, 3 tronçons `24+24+12`) vs PyTorch autograd ref
       (tous les 10 gradients + `b_null=None`, sans permutation 1-ULP de slots pleins `T>M`).
    2) Parité exacte Triton chunké (`C=chunk_size`) vs Triton non chunké (`C=T`) à `T=2*C+22`
       sous recyclage intensif `T > M` (prouve l'invariance exacte du découpage en tronçons).
    3) Sonde CUDA `step_decode` BF16 (avec et sans autocast) sur `A7_bw_vmf_conv_8l`.
    """
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        # 1) Parité Chunked Triton (C=24) vs PyTorch autograd ref sur T=60 (< M=64, 3 tronçons)
        t_ref, c_ref, bsz, n_h, m, d_h = 60, 24, 2, 4, 64, 64
        torch.manual_seed(2026)
        q0 = F.normalize(torch.randn((t_ref, bsz, n_h, d_h), device=dev), p=2.0, dim=-1)
        k0 = F.normalize(torch.randn((t_ref, bsz, n_h, d_h), device=dev), p=2.0, dim=-1)
        v0 = F.normalize(torch.randn((t_ref, bsz, n_h, d_h), device=dev), p=2.0, dim=-1)
        g0 = torch.sigmoid(torch.randn((t_ref, bsz, n_h, 1), device=dev) + 1.0)
        b0 = torch.sigmoid(torch.randn((t_ref, bsz, n_h, 1), device=dev) + 1.0)
        a0 = torch.sigmoid(torch.randn((t_ref, bsz, n_h, 1), device=dev) - 3.0)
        t0 = torch.linspace(4.5, 24.0, n_h, device=dev)
        bn0 = torch.linspace(-0.25, 0.55, n_h, device=dev)
        st0 = _bw.bw_vmf_crp_init_state(bsz, n_h, m, d_h, dev)

        qr, kr, vr, gr, br, ar, tr, bnr = (
            x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0, a0, t0, bn0)
        )
        qt, kt, vt, gt, bt, at, tt, bnt = (
            x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0, a0, t0, bn0)
        )
        ki_r = st0.keys.detach().clone().requires_grad_(True)
        vi_r = st0.values.detach().clone().requires_grad_(True)
        ki_t = st0.keys.detach().clone().requires_grad_(True)
        vi_t = st0.values.detach().clone().requires_grad_(True)
        st_r = _bw.BWVMFCRPState(ki_r, vi_r, st0.prec, st0.counts, st0.d_k)
        st_t = _bw.BWVMFCRPState(ki_t, vi_t, st0.prec, st0.counts, st0.d_k)

        y_r, sf_r = _bw.bw_vmf_crp_scan_ref(
            qr, kr, vr, gr, br, ar, tr, st_r, b_null=bnr, use_live_dk=True
        )
        y_t, sf_t = _bw.bw_vmf_crp_scan_triton(
            qt, kt, vt, gt, bt, at, tt, st_t, b_null=bnt, chunk_size=c_ref
        )
        with torch.no_grad():
            y_ng, _ = _bw.bw_vmf_crp_scan_triton(
                q0, k0, v0, g0, b0, a0, t0, st0, b_null=bn0, chunk_size=c_ref
            )

        dy = torch.randn_like(y_r)
        dk_f = torch.randn_like(sf_r.keys) * 0.1
        dv_f = torch.randn_like(sf_r.values) * 0.1
        fwd_max = max(
            float((y_r - y_t).abs().max().item()),
            float((y_r.detach() - y_ng).abs().max().item()),
            float((sf_r.keys - sf_t.keys).abs().max().item()),
            float((sf_r.values - sf_t.values).abs().max().item()),
            float((sf_r.prec - sf_t.prec).abs().max().item()),
            float((sf_r.counts - sf_t.counts).abs().max().item()),
            float((sf_r.d_k - sf_t.d_k).abs().max().item()),
        )

        torch.autograd.backward(
            (y_r * dy).sum() + (sf_r.keys * dk_f).sum() + (sf_r.values * dv_f).sum()
        )
        torch.autograd.backward(
            (y_t * dy).sum() + (sf_t.keys * dk_f).sum() + (sf_t.values * dv_f).sum()
        )
        names = ("dq", "dk", "dv", "dg", "dbeta", "dalpha", "dtau", "db_null", "dki", "dvi")
        bwd_errs: dict[str, float] = {}
        for name, xr, xt in zip(
            names,
            (qr, kr, vr, gr, br, ar, tr, bnr, ki_r, vi_r),
            (qt, kt, vt, gt, bt, at, tt, bnt, ki_t, vi_t),
            strict=True,
        ):
            assert xr.grad is not None and xt.grad is not None
            bwd_errs[name] = float((xr.grad - xt.grad).abs().max().item())
        bwd_max = max(bwd_errs.values())

        # Parité du chemin `b_null=None` en mode chunké (`ctx.needs_input_grad[7] == False`)
        qn_r, kn_r, vn_r, gn_r, bn_r, an_r, tn_r = (
            x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0, a0, t0)
        )
        qn_t, kn_t, vn_t, gn_t, bn_t, an_t, tn_t = (
            x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0, a0, t0)
        )
        yn_r, _ = _bw.bw_vmf_crp_scan_ref(
            qn_r, kn_r, vn_r, gn_r, bn_r, an_r, tn_r, st0, b_null=None, use_live_dk=True
        )
        yn_t, _ = _bw.bw_vmf_crp_scan_triton(
            qn_t, kn_t, vn_t, gn_t, bn_t, an_t, tn_t, st0, b_null=None, chunk_size=c_ref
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

        # 2) Parité exacte Triton chunké (C=chunk_size) vs Triton non chunké à T=2*C+22 (> M)
        t_long = 2 * int(chunk_size) + 22
        q_l = F.normalize(torch.randn((t_long, bsz, n_h, d_h), device=dev), p=2.0, dim=-1)
        k_l = F.normalize(torch.randn((t_long, bsz, n_h, d_h), device=dev), p=2.0, dim=-1)
        v_l = F.normalize(torch.randn((t_long, bsz, n_h, d_h), device=dev), p=2.0, dim=-1)
        g_l = torch.sigmoid(torch.randn((t_long, bsz, n_h, 1), device=dev) + 1.0)
        b_l = torch.sigmoid(torch.randn((t_long, bsz, n_h, 1), device=dev) + 1.0)
        a_l = torch.sigmoid(torch.randn((t_long, bsz, n_h, 1), device=dev) - 3.0)
        qc_a, kc_a, vc_a, gc_a, bc_a, ac_a, tc_a, bnc_a = (
            x.detach().clone().requires_grad_(True) for x in (q_l, k_l, v_l, g_l, b_l, a_l, t0, bn0)
        )
        qc_b, kc_b, vc_b, gc_b, bc_b, ac_b, tc_b, bnc_b = (
            x.detach().clone().requires_grad_(True) for x in (q_l, k_l, v_l, g_l, b_l, a_l, t0, bn0)
        )
        ya_l, sa_l = _bw.bw_vmf_crp_scan_triton(
            qc_a, kc_a, vc_a, gc_a, bc_a, ac_a, tc_a, st0, b_null=bnc_a, chunk_size=chunk_size
        )
        yb_l, sb_l = _bw.bw_vmf_crp_scan_triton(
            qc_b, kc_b, vc_b, gc_b, bc_b, ac_b, tc_b, st0, b_null=bnc_b, chunk_size=t_long + 1
        )
        dy_l = torch.randn_like(ya_l)
        torch.autograd.backward(
            (ya_l * dy_l).sum() + (sa_l.keys * dk_f).sum() + (sa_l.values * dv_f).sum()
        )
        torch.autograd.backward(
            (yb_l * dy_l).sum() + (sb_l.keys * dk_f).sum() + (sb_l.values * dv_f).sum()
        )
        long_fwd = max(
            float((ya_l - yb_l).abs().max().item()),
            float((sa_l.keys - sb_l.keys).abs().max().item()),
            float((sa_l.values - sb_l.values).abs().max().item()),
            float((sa_l.counts - sb_l.counts).abs().max().item()),
        )
        long_bwd = max(
            float((xa.grad - xb.grad).abs().max().item())
            for xa, xb in zip(
                (qc_a, kc_a, vc_a, gc_a, bc_a, ac_a, tc_a, bnc_a),
                (qc_b, kc_b, vc_b, gc_b, bc_b, ac_b, tc_b, bnc_b),
                strict=True,
            )
            if xa.grad is not None and xb.grad is not None
        )

        # 3) Sonde CUDA BF16 (avec et sans autocast) de `step_decode` sur `A7` (`use_conv=True`)
        m_probe = build_prose_arm(
            "A7_bw_vmf_conv_8l", vocab_size=64, smoke=True, use_triton=False, chunk_size=chunk_size
        ).to(dev)
        assert isinstance(m_probe, _bw.BWVMFCRPLoopedLM)
        tok_p = torch.randint(0, 64, (1,), device=dev)
        with torch.inference_mode():
            for dt_s in (torch.bfloat16, torch.float32):
                st_p = m_probe.init_decode_states(1, dev, dt_s)
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=True):
                    lg_a, _, st_p = m_probe.step_decode(tok_p, st_p)
                lg_b, _, st_p = m_probe.step_decode(tok_p, st_p)
                if not (torch.isfinite(lg_a).all() and torch.isfinite(lg_b).all()):
                    raise RuntimeError(f"Logits non finis dans sonde step_decode BF16 ({dt_s})")
        del m_probe

        report = {
            "T_ref": float(t_ref),
            "C_ref": float(c_ref),
            "T_long": float(t_long),
            "C_long": float(chunk_size),
            "fwd_max_abs": fwd_max,
            "bwd_max_abs": bwd_max,
            "none_bnull_fwd_abs": none_fwd,
            "none_bnull_bwd_abs": none_bwd,
            "chunk_vs_full_fwd_abs": long_fwd,
            "chunk_vs_full_bwd_abs": long_bwd,
            **bwd_errs,
        }
        if (
            fwd_max >= 1e-4
            or none_fwd >= 1e-4
            or bwd_max >= 5e-4
            or none_bwd >= 5e-4
            or long_fwd >= 1e-5
            or long_bwd >= 1e-4
        ):
            raise RuntimeError(f"Échec parité Triton chunké BW-vMF-CRP : {report}")
        print(f"[chunked_triton_parity] {report}", flush=True)
        return report
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@torch.inference_mode()
def _probe_inference_all(
    m: nn.Module, va: Tensor, dev: torch.device, ctxs: tuple[int, ...], ng: int
) -> dict[str, object]:
    """Mesure VRAM & `ms/tok` réels (`B=1`) pour `ModdedNanoGPT`, `UnifiedODLM` et `BW-vMF-CRP`."""
    if isinstance(m, (_uod.ModdedNanoGPTCore, _uod.UnifiedODLM)):
        return _uvm._probe_inference(m, va, dev, ctxs, ng)
    assert isinstance(m, _bw.BWVMFCRPLoopedLM)
    cu, wt = dev.type == "cuda", m.training
    out: dict[str, object] = {}
    dt_s = torch.bfloat16 if cu else torch.float32
    m.eval()
    try:
        for tl in ctxs:
            if cu:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            pf = va[:tl].to(dev, torch.long).unsqueeze(0)
            st = m.init_decode_states(1, dev, dt_s)
            for i in range(min(tl, 8)):
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                    _, _, st = m.step_decode(pf[:, i], st)
            sb = sum(
                int(t.numel() * t.element_size())
                for s in st
                for t in (s.keys, s.values, s.prec, s.counts, s.d_k, s.conv_q, s.conv_k, s.conv_v)
                if t is not None
            )
            tok1 = pf[:, -1]
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                _, _, _ = m.step_decode(tok1, st)
            if cu:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            _sync(dev)
            t0 = time.perf_counter()
            for _ in range(ng):
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                    _, _, st = m.step_decode(tok1, st)
            _sync(dev)
            ms = 1000.0 * (time.perf_counter() - t0) / max(1, ng)
            vr = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2) if cu else 0.0
            out[f"T{tl}"] = {
                "ctx_len": tl,
                "mode": "o1_bw_vmf_crp_state",
                "state_mb": round(sb / (1024.0**2), 3),
                "ms_per_tok": round(ms, 3),
                "peak_vram_mb": round(vr, 1),
            }
            del st
    finally:
        if wt:
            m.train()
    return out


@torch.inference_mode()
def _bw_prose_diagnostics(
    m: _bw.BWVMFCRPLoopedLM, va: Tensor, sl: int, dev: torch.device
) -> dict[str, object]:
    """Mesure `tau`, `b_null`, `used_slots` et `mean_g` sur une vraie fenêtre `T=sl`."""
    was_t = m.training
    m.eval()
    try:
        x_ids = va[:sl].to(dev, torch.long).unsqueeze(0)
        x0 = st = m._init_state(x_ids)
        taus, bns, slots, gs = [], [], [], []
        for blk in m.blocks:
            assert isinstance(blk, _bw.BWVMFCRPBlock)
            x_in = blk._sphere_to_model(st).to(blk.mem.w_q.weight.dtype)
            g_bth, counts = blk.mem.inspect_batch(x_in)
            gs.append(float(g_bth.mean().item()))
            slots.append(float((counts > 0.1).float().sum(dim=-1).mean().item()))
            taus.append(blk.mem.tau_values().detach().float())
            bn = blk.mem.b_null_values()
            if bn is not None:
                bns.append(bn.detach().float())
            st = blk(st, x0=x0)
        all_t = torch.cat(taus, dim=0)
        all_b = torch.cat(bns, dim=0) if bns else torch.tensor([m.cfg.cos_0])
        return {
            "tau_mean": round(float(all_t.mean().item()), 4),
            "tau_min": round(float(all_t.min().item()), 4),
            "tau_max": round(float(all_t.max().item()), 4),
            "b_null_mean": round(float(all_b.mean().item()), 4),
            "b_null_min": round(float(all_b.min().item()), 4),
            "b_null_max": round(float(all_b.max().item()), 4),
            "mean_used_slots": round(sum(slots) / len(slots), 2),
            "mean_g": round(sum(gs) / len(gs), 4),
        }
    finally:
        if was_t:
            m.train()


def _train_and_eval_arm(
    arm: str,
    data: _cwyn2._BenchData,
    tr_dev: Tensor,
    ar: Tensor,
    sl: int,
    wall_s: float,
    eff: int,
    mbs: int,
    dev: torch.device,
    seed: int,
    smoke: bool,
    chunk_size: int,
) -> dict[str, object]:
    _, va, tok, rm, tb, diabla = data
    cu = dev.type == "cuda"
    _seed_all(seed)
    if cu:
        torch._dynamo.reset()
    m = build_prose_arm(arm, vocab_size=tok.vocab_size, smoke=smoke, use_triton=cu, chunk_size=chunk_size).to(dev)  # fmt: skip
    assert hasattr(m, "head") and hasattr(m, "emb") and isinstance(m.head, nn.Linear)
    assert m.head.weight is not m.emb.weight  # type: ignore[union-attr]
    adp = _ProseEvalAdapter(m)
    sc = m.cfg.logit_softcap if isinstance(m, _uod.ModdedNanoGPTCore) else None
    opt = _ProseMuonAdamW(m, **_mn2._OPT_KW)
    comp: nn.Module = torch.compile(_ProseHiddenTrunk(m)) if cu else _ProseHiddenTrunk(m)  # type: ignore[assignment]
    wl, n_tr = mbs * (sl + 1), int(tr_dev.numel())
    xw = tr_dev[:wl].view(mbs, sl + 1) if wl <= n_tr else tr_dev[: sl + 1].expand(mbs, -1)
    _sync(dev)
    t0 = time.perf_counter()
    opt.zero_grad()
    with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
        loss_w = _uvm._chunked_ce(comp(xw[:, :-1]), m.head.weight, xw[:, 1:], sc)
    torch.autograd.backward(loss_w)
    with torch.no_grad():
        for bkt in opt.buckets:
            _ = opt._ns5_fn(torch.zeros_like(bkt.bufs), opt.ns_steps)
    opt.zero_grad()
    _sync(dev)
    comp_s, g0, ga = time.perf_counter() - t0, _bn2._dynamo_graphs(cu), max(1, eff // (mbs * sl))
    if cu:
        torch.cuda.reset_peak_memory_stats(dev)
    ck_ts = [wall_s * f for f in (0.25, 0.50, 0.75, 1.0)]
    gen = torch.Generator(device=dev).manual_seed(seed + 101)
    curve, s_st, train_s, step, toks, ck_i, last_l = [], 3, 0.0, 0, 0, 0, 0.0
    m.train()
    while (step < s_st) if smoke else (train_s < wall_s):
        t_st = time.perf_counter()
        opt.set_lr_scale(_mn2._wsd_sqrt_lr((step / float(s_st)) if smoke else (train_s / wall_s)))
        opt.zero_grad()
        sloss = torch.zeros((), device=dev, dtype=torch.float32)
        for _ in range(ga):
            idx = torch.randint(0, max(1, n_tr - sl - 1), (mbs,), device=dev, generator=gen)
            b = tr_dev[idx.unsqueeze(1) + ar]
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                loss = _uvm._chunked_ce(comp(b[:, :-1]), m.head.weight, b[:, 1:], sc) / float(ga)
            torch.autograd.backward(loss)
            sloss, toks = sloss + loss.detach(), toks + mbs * sl
        clip_grad_norm_fast(m.parameters(), 1.0)
        opt.step()
        _sync(dev)
        train_s, step, last_l = train_s + (time.perf_counter() - t_st), step + 1, float(sloss.item())  # fmt: skip
        if (step == s_st) if smoke else (ck_i < len(ck_ts) and train_s >= ck_ts[ck_i]):
            bc, dc = _ld._eval_bpc_cfg(
                adp,  # type: ignore[arg-type]
                va,
                tb,
                sl,
                dev,
                2 if smoke else 8,
                adp.cfg.k_train,
                adp.cfg.dt_train,
            )
            curve.append({"t_s": round(train_s, 3), "step": step, "tokens": toks, "bpc": bc, "drift": dc})  # fmt: skip
            while ck_i < len(ck_ts) and train_s >= ck_ts[ck_i]:
                ck_i += 1
            m.train()
    xg = max(0, _bn2._dynamo_graphs(cu) - g0)
    vr = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2) if cu else 0.0
    del opt, comp
    if cu:
        torch.cuda.empty_cache()

    ew, dn, nw, ww, gt, ctxs, ng = (
        (2, 4, 2, 2, 12, (64, 128), 4) if smoke else (16, 120, 16, 8, 64, (4096, 8192), 16)
    )
    fw = _ld._eval_fineweb_and_e2(adp, va, tok, rm, tb, sl, dev, ew)  # type: ignore[arg-type]
    fw["max_sphere_norm_drift"] = fw.pop("max_quat_norm_drift")
    ndl = _ld._eval_needle(adp, va, tok, sl, dev, nw, seed, adp.cfg.k_train, dt=adp.cfg.dt_train)  # type: ignore[arg-type]
    dia = _ld._eval_diabla(adp, diabla, tok, tb, sl, dev, dn)  # type: ignore[arg-type]
    w8 = _uvm._eval_w8a8(m, va, tb, sl, dev, ww)  # type: ignore[arg-type]
    inf = _probe_inference_all(m, va, dev, ctxs, ng)
    gens = _ld._eval_gens(adp, tok, dev, gt)  # type: ignore[arg-type]
    bw_diag = _bw_prose_diagnostics(m, va, sl, dev) if isinstance(m, _bw.BWVMFCRPLoopedLM) else None
    n_p = sum(p.numel() for p in m.parameters())
    del m, adp
    gc.collect()
    if cu:
        torch.cuda.empty_cache()
    tps = float(toks) / max(train_s, 1e-6)
    rr_obj = fw["repeat_rare"]
    assert isinstance(rr_obj, dict)
    print(
        f"  [{arm}] p={n_p:,} st={step} {tps / 1000:.1f}Kt/s bpc={fw['val_bpc_raw']} "
        f"rep_gain={rr_obj['repeat_gain_bpc']} ndl_tf={ndl['delta_bits_sum_tf_q1']} "
        f"dia={dia['noisy_bpc']} w8={w8['w8a8_delta_bpb']} vram={vr:.0f}MB xg={xg}",
        flush=True,
    )
    return {
        "arm": arm,
        "n_params": n_p,
        "steps": step,
        "tokens_seen": toks,
        "tok_per_s": round(tps, 1),
        "actual_train_s": round(train_s, 3),
        "compile_s": round(comp_s, 2),
        "peak_vram_mb": round(vr, 1),
        "extra_dynamo_graphs": xg,
        "last_loss": round(last_l, 4),
        "bw_diag": bw_diag,
        "curve": curve,
        "fineweb_4k": fw,
        "diabla_p2": dia,
        "needle_4k": ndl,
        "w8a8": w8,
        "inference_probe": inf,
        "generations": gens,
    }


def main() -> None:
    """Point d'entrée CLI du duel prose longue `T=4096` (`BW-vMF-CRP` vs `GPT SOTA` & `UnifiedODLM`)."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", default=",".join(PROSE_BW_ARMS))
    for flag, d_path in (
        ("--train-txt", "data/cache/p2_clean_fr_train.txt"),
        ("--val-txt", "data/cache/p2_clean_fr_val.txt"),
        ("--diabla-jsonl", "data/corpora/diabla/diabla_noisy_fr.jsonl"),
        ("--out", "experiments/research/results/bench_bw_vmf_prose_n2_gpu.json"),
    ):
        ap.add_argument(flag, type=Path, default=Path(d_path))
    for flag, d_int in (
        ("--seq-len", 4096),
        ("--eff-tokens-per-step", 65_536),
        ("--micro-batch-size", 16),
        ("--chunk-size", 128),
        ("--seed", 0),
    ):
        ap.add_argument(flag, type=int, default=d_int)
    ap.add_argument("--wall-s", type=float, default=240.0)
    ap.add_argument("--smoke-cpu", action="store_true")
    args = ap.parse_args()
    sel = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not sel or any(a not in PROSE_BW_ARMS for a in sel):
        raise ValueError(f"Bras invalides : {sel} (attendu dans {PROSE_BW_ARMS})")
    t_all = time.perf_counter()
    dev = torch.device("cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))  # fmt: skip
    cu = dev.type == "cuda"
    if cu:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    gpu, vgb = (
        (
            torch.cuda.get_device_name(0),
            round(torch.cuda.get_device_properties(0).total_memory / (1024.0**3), 2),
        )
        if cu
        else ("cpu", 0.0)
    )
    chunk_parity: dict[str, float] | None = None
    if cu and any("bw_vmf" in a for a in sel):
        chunk_parity = _check_chunked_triton_parity_cuda(dev, args.chunk_size)

    sl = 64 if args.smoke_cpu else args.seq_len
    mbs = 2 if args.smoke_cpu else args.micro_batch_size
    eff = mbs * sl if args.smoke_cpu else args.eff_tokens_per_step
    print(
        f"[BW PROSE 4K START] dev={dev} ({gpu}, {vgb} GB) arms={sel} T={sl} mbs={mbs} "
        f"eff={eff} C={args.chunk_size} wall_s={args.wall_s}",
        flush=True,
    )

    def _read_docs(p: Path) -> list[str]:
        return [
            doc
            for doc in p.read_text("utf-8", errors="replace").split("\n\n---\n\n")
            if doc.strip()
        ]

    if args.smoke_cpu and (not args.train_txt.exists() or not args.val_txt.exists()):
        tr_docs, va_docs, diabla = _p2b._load_smoke_real_corpus(Path("data/train_multidomain/general_fr.txt"))  # fmt: skip
        vocab, bpe = 512, args.out.parent / "bw_prose_smoke_bpe_v512.json"
    else:
        tr_docs, va_docs, diabla = _read_docs(args.train_txt), _read_docs(args.val_txt), _p2._load_diabla_pairs(args.diabla_jsonl)  # fmt: skip
        vocab, bpe = 8192, args.out.parent / "bw_prose_bpe_v8192.json"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tok = FastCurriculumBPE.fit_or_load(
        tr_docs, cache_path=bpe, vocab_size=vocab, fit_sample_bytes=16 * 1024 * 1024
    )
    tr_ids = torch.tensor(tok.encode_docs(tr_docs), dtype=torch.int32)
    va_ids = torch.tensor(tok.encode_docs(va_docs), dtype=torch.int32)
    rm, n_rare = _p2b._compute_rare_token_mask(tr_ids, tok.vocab_size)
    tb = _p2b._precompute_token_byte_lens(tok)
    data = (tr_ids, va_ids, tok, rm, tb, diabla)
    tr_dev = tr_ids.to(dev, torch.long)
    ar = torch.arange(sl + 1, device=dev).unsqueeze(0)
    res: dict[str, object] = {}
    for arm in sel:
        res[arm] = _train_and_eval_arm(
            arm, data, tr_dev, ar, sl, float(args.wall_s), eff, mbs, dev, args.seed, args.smoke_cpu, args.chunk_size
        )  # fmt: skip
        rep = {
            "experiment_id": "BW_VMF_CRP_VS_GPT_UNIFIED_PROSE_4K_N2_GPU",
            "meta": {
                "gpu_name": gpu,
                "vram_total_gb": vgb,
                "torch_version": torch.__version__,
                "triton_available": TRITON_AVAILABLE,
                "fla_available": FLA_AVAILABLE,
                "chunked_triton_parity": chunk_parity,
                "smoke_cpu": args.smoke_cpu,
                "seed": args.seed,
                "seq_len": sl,
                "chunk_size": args.chunk_size,
                "eff_tokens_per_step": eff,
                "micro_batch_size": mbs,
                "wall_s": float(args.wall_s),
                "vocab_size": tok.vocab_size,
                "rare_vocab": n_rare,
                "train_tokens": int(tr_ids.numel()),
                "val_tokens": int(va_ids.numel()),
                "diabla_pairs": len(diabla),
                "total_elapsed_s": round(time.perf_counter() - t_all, 2),
            },
            "arms": res,
        }
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")
        tmp.replace(args.out)
    if args.smoke_cpu and bpe.exists():
        bpe.unlink()
    print(f"[BW PROSE 4K DONE] {len(res)} bras -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
