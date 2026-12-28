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
from torch.utils.checkpoint import checkpoint as _ckpt

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle import bench_bounds_n2_gpu as _bn2
from oracle import bench_compiled_wy_n2_gpu as _cwyn2
from oracle import bench_lie_depth_n2_gpu as _ld
from oracle import bench_multiplier_n2_gpu as _mn2
from oracle import bench_phase2_householder_gpu as _p2
from oracle import bench_phase2b_spinor_wy_gpu as _p2b
from oracle import bench_unified_vs_modded_n2_gpu as _uvm
from oracle import bw_vmf_chunk as _bwc
from oracle import bw_vmf_crp as _bw
from oracle import bw_vmf_kernels as _bwk
from oracle import klein_gdn as _kgdn
from oracle import meta_klein_gdn as _mkgdn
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
    "A8_bw_vmf_chunk_8l",
    "G1_klein_gdn_8l",
    "M1_meta_klein_gdn",
)


@dataclass(frozen=True)
class _CompatCfg:
    k_train: int
    dt_train: float


class _ProseEvalAdapter(nn.Module):
    """Adapte `ModdedNanoGPTCore`, `UnifiedODLM`, `BWVMF*` et `KleinGDNLM` aux évaluateurs `N2`."""

    def __init__(self, m: nn.Module) -> None:
        super().__init__()
        self.m = m
        self.is_gpt = isinstance(m, _uod.ModdedNanoGPTCore)
        self.is_bw = isinstance(m, (_bw.BWVMFCRPLoopedLM, _bwc.BWVMFChunkLM))
        self.is_kgdn = isinstance(m, _kgdn.KleinGDNLM)
        self.is_mkgdn = isinstance(m, _mkgdn.MetaKleinGDNLM)
        self.is_gk = isinstance(m, _uod.UnifiedODLM)
        self.mode = "gk" if (self.is_gk or self.is_bw or self.is_kgdn or self.is_mkgdn) else "euler"
        if self.is_gpt:
            self.cfg = _CompatCfg(1, 1.0)
        elif isinstance(
            m, (_bw.BWVMFCRPLoopedLM, _bwc.BWVMFChunkLM, _kgdn.KleinGDNLM, _mkgdn.MetaKleinGDNLM)
        ):
            self.cfg = _CompatCfg(m.cfg.k_train, 1.0)
        else:
            assert isinstance(m, _uod.UnifiedODLM)
            self.cfg = _CompatCfg(m.cfg.k_train, m.cfg.eff_dt)

    def forward(self, x: Tensor, *, n_loops: int | None = None, dt: float | None = None) -> Tensor:
        if isinstance(self.m, _uod.ModdedNanoGPTCore):
            out: Tensor = self.m(x)
            return out
        if isinstance(
            self.m,
            (_bw.BWVMFCRPLoopedLM, _bwc.BWVMFChunkLM, _kgdn.KleinGDNLM, _mkgdn.MetaKleinGDNLM),
        ):
            return self.m.forward_prose(x, n_loops=n_loops, dt=dt)
        out2: Tensor = self.m(x, n_loops=n_loops, dt=dt)
        return out2

    def forward_logits_hidden_drift(
        self, x: Tensor, *, n_loops: int | None = None, dt: float | None = None
    ) -> tuple[Tensor, Tensor, float | None]:
        if isinstance(self.m, _uod.ModdedNanoGPTCore):
            h = self.m(x, return_hidden=True)
            return self.m.apply_softcap(self.m.head(h)), h, None
        assert isinstance(
            self.m,
            (
                _uod.UnifiedODLM,
                _bw.BWVMFCRPLoopedLM,
                _bwc.BWVMFChunkLM,
                _kgdn.KleinGDNLM,
                _mkgdn.MetaKleinGDNLM,
            ),
        )
        return self.m.forward_logits_hidden_drift(x, n_loops=n_loops, dt=dt)

    def init_decode_states(self, bsz: int, dev: torch.device, dtype: torch.dtype) -> object:
        assert isinstance(
            self.m,
            (
                _uod.ModdedNanoGPTCore,
                _uod.UnifiedODLM,
                _bw.BWVMFCRPLoopedLM,
                _bwc.BWVMFChunkLM,
                _kgdn.KleinGDNLM,
                _mkgdn.MetaKleinGDNLM,
            ),
        )
        return self.m.init_decode_states(bsz, dev, dtype)

    def step_decode(self, tok: Tensor, st: object) -> tuple[Tensor, Tensor, object]:
        assert isinstance(
            self.m,
            (
                _uod.ModdedNanoGPTCore,
                _uod.UnifiedODLM,
                _bw.BWVMFCRPLoopedLM,
                _bwc.BWVMFChunkLM,
                _kgdn.KleinGDNLM,
                _mkgdn.MetaKleinGDNLM,
            ),
        )
        return self.m.step_decode(tok, st)  # type: ignore[arg-type]


class _ProseHiddenTrunk(nn.Module):
    def __init__(self, m: nn.Module) -> None:
        super().__init__()
        self.m = m

    def forward(self, ids: Tensor) -> Tensor:
        if isinstance(self.m, (_bw.BWVMFCRPLoopedLM, _bwc.BWVMFChunkLM, _kgdn.KleinGDNLM)):
            return self.m.forward_prose(ids, return_hidden=True)
        out: Tensor = self.m(ids, return_hidden=True)
        return out


class _MetaProseHiddenTrunk(nn.Module):
    """Tronc compilable pour `MetaKleinGDNLM` retournant un tuple plat de tenseurs."""

    def __init__(self, m: _mkgdn.MetaKleinGDNLM) -> None:
        super().__init__()
        self.m = m

    def forward(self, ids: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        h, aux = self.m(ids, return_hidden=True, return_aux=True)
        return h, aux.p_t, aux.log_p, aux.log_1mp, aux.z_t, aux.b_hat


def _ce_chunk_per_token(fh_c: Tensor, hw: Tensor, ft_c: Tensor) -> Tensor:
    lg = F.linear(fh_c, hw)
    return F.cross_entropy(lg.float(), ft_c, ignore_index=-100, reduction="none")


def _chunked_ce_per_token(h: Tensor, hw: Tensor, tgt: Tensor, ck: int = 4096) -> Tensor:
    """Calcule `ell [B, T]` par chunks avec checkpointing VRAM sans matérialiser `[B, T, V]`."""
    fh, ft = h.reshape(-1, int(h.shape[-1])), tgt.reshape(-1)
    n = int(ft.numel())
    use_ckpt = torch.is_grad_enabled() and (fh.requires_grad or hw.requires_grad)
    parts: list[Tensor] = []
    for s in range(0, n, ck):
        hc, tc = fh[s : s + ck], ft[s : s + ck]
        if use_ckpt:
            part = _ckpt(_ce_chunk_per_token, hc, hw, tc, use_reentrant=False)
            assert isinstance(part, Tensor)
        else:
            part = _ce_chunk_per_token(hc, hw, tc)
        parts.append(part)
    return torch.cat(parts, dim=0).reshape_as(tgt)


class _ProseMuonAdamW(_sl2c.BoundsMuonAdamW):
    """Étend `BoundsMuonAdamW` en routant `w_gates`, `raw_tau`, `raw_b_*`, `raw_omega`, `.router.*` et `.gamma_macro` vers `adam_gates` (`wd=0.0`)."""

    def __init__(self, model: nn.Module, **kw: float) -> None:
        super().__init__(model, **kw)
        gate_suffixes = (
            ".w_gates.weight",
            ".w_gates.bias",
            ".raw_tau",
            ".raw_b_null",
            ".raw_b_birth",
            ".raw_omega",
            ".gamma_macro",
        )

        def _is_gate_param(name: str) -> bool:
            return (
                name.endswith(gate_suffixes)
                or name == "gamma_macro"
                or ".router." in name
                or name.startswith("router.")
            )

        move = [p for n, p in model.named_parameters() if p.requires_grad and _is_gate_param(n)]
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
        for n in [k for k in self.param_routing if _is_gate_param(k)]:
            self.param_routing[n] = "adam_gates"


def build_prose_arm(
    arm: str,
    *,
    vocab_size: int,
    smoke: bool,
    use_triton: bool,
    chunk_size: int,
    prec_update_every: int = 1,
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
    if arm == "A8_bw_vmf_chunk_8l":
        cfg_c = _bwc.BWVMFChunkConfig(
            vocab_size=vocab_size,
            d_model=64 if smoke else 512,
            n_layers=2 if smoke else 8,
            n_heads=4 if smoke else 8,
            d_ff=128 if smoke else 1520,
            n_slots=16 if smoke else 64,
            chunk_size=(16 if smoke else min(int(chunk_size), 64)),
            kappa=8.0,
            alpha_bias=-6.0,
            alpha_bias_range=(-8.52, -3.89),
            gate_bias=2.0,
            read_null_init=0.0,
            birth_init=0.0,
            lam_0_init=0.05,
            use_x0_skip=True,
            tie_weights=False,
            k_train=1,
            compile_chunk=use_triton,
            use_kernels=use_triton,
            prec_update_every=prec_update_every,
        )
        return _bwc.BWVMFChunkLM(cfg_c)
    if arm == "G1_klein_gdn_8l":
        cfg_g = _kgdn.KleinGDNConfig(
            vocab_size=vocab_size,
            d_model=64 if smoke else 512,
            n_layers=2 if smoke else 8,
            n_heads=4 if smoke else 8,
            d_state=32 if smoke else 128,
            d_ff=128 if smoke else 1440,
            rot_frac=0.5,
            tau_init=1.0,
            lam_0_init=0.05,
            use_x0_skip=True,
            tie_weights=False,
            k_train=1,
            use_fla=use_triton,
            chunk_size=(16 if smoke else min(int(chunk_size), 64)),
        )
        return _kgdn.KleinGDNLM(cfg_g)
    if arm == "M1_meta_klein_gdn":
        if smoke:
            cfg_m = _mkgdn.MetaKleinGDNConfig(
                vocab_size=vocab_size,
                tie_weights=False,
                d_model=64,
                n_heads=4,
                l_enc=1,
                l_macro=2,
                l_dec=1,
                d_key_micro=16,
                d_key_macro=32,
                d_ff_micro=64,
                d_ff_macro=128,
                use_fla=use_triton,
                chunk_size=16,
            )
        else:
            cfg_m = _mkgdn.MetaKleinGDNConfig.prose_35m(vocab_size=vocab_size, use_fla=use_triton)
        return _mkgdn.MetaKleinGDNLM(cfg_m)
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
        _bwc._COMPILED_CHUNK_CORE_CACHE.clear()
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _check_chunk_parallel_parity_cuda(
    dev: torch.device, chunk_size: int, prec_update_every: int = 1
) -> dict[str, object]:
    """Vérifie en preflight CUDA les noyaux `B1`/`B2`, la parité CUDAGraph et le débit 1 couche.

    0a) `B1` Triton vs PyTorch ref (`[16, 64, 64]` FP32 & BF16, fwd + bwd).
    0b) `B2` CUDA SRAM & Triton pur vs cuSOLVER ref (`[16, 64, 64]` SPD `cond=3000`).
    1)  `bw_vmf_chunk_scan(..., use_compile=True, use_kernels=True)` vs `bw_vmf_chunk_scan_ref`
        sur `T=58 < M=64` (tous les 10 gradients) et `T=2*C+18 > M=64` (FP32 & BF16).
    2b) Parité `CUDAGraph` vs PyTorch ref sur `T=2*chunk_size` exact (`has_tail=False`, replay
        + repli double-forward avant backward).
    4)  Micro-chronométrage 5 steps sur `[mbs=16, H=8, T=4096, B=64]` d'une couche `BWVMFChunkLayer`.
    """
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        # 0a) Parité B1 Triton vs PyTorch ref sur [16, 64, 64] FP32 & BF16
        torch.manual_seed(202601)
        bh_k, b_k, m_k = 16, 64, 64
        tril_k = torch.ones((b_k, b_k), device=dev, dtype=torch.bool).tril(diagonal=-1)
        b1_errs: dict[str, float] = {}
        for dt_tag, dt_k in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            pr_k = torch.softmax(torch.randn((bh_k, b_k, m_k + b_k + 1), device=dev) * 0.7, -1)
            pm_k = pr_k[..., :m_k].to(dt_k).contiguous()
            pl_k = torch.where(tril_k, pr_k[..., m_k : m_k + b_k], 0.0).to(dt_k).contiguous()
            pb_k = pr_k[..., -1].to(dt_k).contiguous()
            ge_k = torch.rand((bh_k, b_k), device=dev, dtype=torch.float32)
            cd_k = torch.rand((bh_k, m_k), device=dev, dtype=torch.float32)
            gw_k = torch.randn((bh_k, b_k, m_k), device=dev, dtype=torch.float32)
            w_r, m_r, x_r, is_r, si_r = _bwk.bw_vmf_nilp_assign_fwd(
                pm_k, pl_k, pb_k, ge_k, cd_k, use_triton=False
            )
            w_t, m_t, x_t, is_t, si_t = _bwk.bw_vmf_nilp_assign_fwd(
                pm_k, pl_k, pb_k, ge_k, cd_k, use_triton=True
            )
            if not torch.equal(si_r, si_t):
                raise RuntimeError(f"B1 slot_idx mismatch ({dt_tag})")
            b1_errs[f"b1_{dt_tag}_w_abs"] = float((w_r - w_t).abs().max().item())
            b1_errs[f"b1_{dt_tag}_mx_abs"] = max(
                float((m_r.float() - m_t.float()).abs().max().item()),
                float((x_r.float() - x_t.float()).abs().max().item()),
            )
            b1_errs[f"b1_{dt_tag}_fwd_abs"] = max(
                b1_errs[f"b1_{dt_tag}_w_abs"],
                b1_errs[f"b1_{dt_tag}_mx_abs"],
                float((is_r - is_t).abs().max().item()),
            )
            g_r = _bwk.bw_vmf_nilp_assign_bwd(gw_k, w_r, m_r, x_r, is_r, si_r, use_triton=False)
            g_t = _bwk.bw_vmf_nilp_assign_bwd(gw_k, w_t, m_t, x_t, is_t, si_t, use_triton=True)
            b1_errs[f"b1_{dt_tag}_bwd_abs"] = max(
                float((a - b).abs().max().item()) for a, b in zip(g_r, g_t, strict=True)
            )
        if (
            b1_errs["b1_fp32_fwd_abs"] >= 1e-4
            or b1_errs["b1_fp32_bwd_abs"] >= 1e-4
            or b1_errs["b1_bf16_w_abs"] >= 2e-4
            or b1_errs["b1_bf16_mx_abs"] >= 1e-2
            or b1_errs["b1_bf16_bwd_abs"] >= 1e-3
        ):
            raise RuntimeError(f"Échec parité B1 Triton vs PyTorch : {b1_errs}")

        # 0b) Parité B2 CUDA SRAM & Triton pur vs cuSOLVER ref sur [16, 64, 64] SPD cond=3000
        q_spd, _ = torch.linalg.qr(torch.randn((bh_k, 64, 64), device=dev, dtype=torch.float64))
        ev_spd = torch.exp(
            torch.linspace(0.0, math.log(3000.0), 64, device=dev, dtype=torch.float64)
        )
        sig64 = q_spd @ torch.diag_embed(ev_spd.expand(bh_k, 64)) @ q_spd.transpose(-1, -2)
        sig_spd = (0.5 * (sig64 + sig64.transpose(-1, -2))).float().contiguous()
        wt_ref_b2 = _bwk.bw_vmf_cholesky_trsm_64(sig_spd, use_cuda_ext=False, use_triton=False)
        wt_ext_b2 = _bwk.bw_vmf_cholesky_trsm_64(sig_spd, use_cuda_ext=True, use_triton=True)
        eye_spd = torch.eye(64, device=dev, dtype=torch.float32).unsqueeze(0).expand_as(sig_spd)
        b2_vs_ref = float((wt_ext_b2 - wt_ref_b2).abs().max().item())
        b2_resid = float(
            (wt_ext_b2 @ wt_ext_b2.transpose(-1, -2) @ sig_spd - eye_spd).abs().max().item()
        )
        if b2_vs_ref >= 1e-4 or b2_resid >= 3e-4:
            raise RuntimeError(
                f"Échec parité B2 CUDA SRAM vs cuSOLVER : vs_ref={b2_vs_ref:.3e}, resid={b2_resid:.3e}"
            )
        b2_triton_vs_ref = -1.0
        b2_triton_resid = -1.0
        if _bwk.TRITON_AVAILABLE:
            wt_triton_b2 = _bwk.bw_vmf_cholesky_trsm_64_triton(sig_spd)
            b2_triton_vs_ref = float((wt_triton_b2 - wt_ref_b2).abs().max().item())
            b2_triton_resid = float(
                (wt_triton_b2 @ wt_triton_b2.transpose(-1, -2) @ sig_spd - eye_spd)
                .abs()
                .max()
                .item()
            )
            if b2_triton_vs_ref >= 1e-4 or b2_triton_resid >= 3e-4:
                raise RuntimeError(
                    f"Échec parité B2 Triton vs cuSOLVER : "
                    f"vs_ref={b2_triton_vs_ref:.3e}, resid={b2_triton_resid:.3e}"
                )

        # Benchmarks temps moyen (ms sur 20 appels après 3 warmups) sur [64, 64, 64] (mbs=8, H=8)
        bh_bm = 64
        pr_bm = torch.softmax(torch.randn((bh_bm, 64, 129), device=dev) * 0.7, -1)
        pm_bm = pr_bm[..., :64].to(torch.bfloat16).contiguous()
        pl_bm = torch.where(tril_k, pr_bm[..., 64:128], 0.0).to(torch.bfloat16).contiguous()
        pb_bm = pr_bm[..., -1].to(torch.bfloat16).contiguous()
        ge_bm = torch.rand((bh_bm, 64), device=dev, dtype=torch.float32)
        cd_bm = torch.rand((bh_bm, 64), device=dev, dtype=torch.float32)
        gw_bm = torch.randn((bh_bm, 64, 64), device=dev, dtype=torch.float32)
        q_bm, _ = torch.linalg.qr(torch.randn((bh_bm, 64, 64), device=dev, dtype=torch.float64))
        s64_bm = q_bm @ torch.diag_embed(ev_spd.expand(bh_bm, 64)) @ q_bm.transpose(-1, -2)
        sig_bm = (0.5 * (s64_bm + s64_bm.transpose(-1, -2))).float().contiguous()

        def _time_ms(fn: object, n_warm: int = 3, n_run: int = 20) -> float:
            for _ in range(n_warm):
                fn()  # type: ignore[operator]
            _sync(dev)
            t0 = time.perf_counter()
            for _ in range(n_run):
                fn()  # type: ignore[operator]
            _sync(dev)
            return round(1000.0 * (time.perf_counter() - t0) / float(n_run), 4)

        w_b1, m_b1, x_b1, is_b1, si_b1 = _bwk.bw_vmf_nilp_assign_fwd(
            pm_bm, pl_bm, pb_bm, ge_bm, cd_bm, use_triton=True
        )
        b1_triton_fwd_ms = _time_ms(
            lambda: _bwk.bw_vmf_nilp_assign_fwd(pm_bm, pl_bm, pb_bm, ge_bm, cd_bm, use_triton=True)
        )
        b1_ref_fwd_ms = _time_ms(
            lambda: _bwk.bw_vmf_nilp_assign_fwd(pm_bm, pl_bm, pb_bm, ge_bm, cd_bm, use_triton=False)
        )
        b1_triton_bwd_ms = _time_ms(
            lambda: _bwk.bw_vmf_nilp_assign_bwd(
                gw_bm, w_b1, m_b1, x_b1, is_b1, si_b1, use_triton=True
            )
        )
        b1_ref_bwd_ms = _time_ms(
            lambda: _bwk.bw_vmf_nilp_assign_bwd(
                gw_bm, w_b1, m_b1, x_b1, is_b1, si_b1, use_triton=False
            )
        )
        b2_ext_ms = _time_ms(
            lambda: _bwk.bw_vmf_cholesky_trsm_64(sig_bm, use_cuda_ext=True, use_triton=True)
        )
        b2_triton_ms = (
            _time_ms(lambda: _bwk.bw_vmf_cholesky_trsm_64_triton(sig_bm))
            if _bwk.TRITON_AVAILABLE
            else -1.0
        )
        b2_ref_ms = _time_ms(
            lambda: _bwk.bw_vmf_cholesky_trsm_64(sig_bm, use_cuda_ext=False, use_triton=False)
        )
        b2_backend = _bwk.b2_backend_name()
        kernel_timings = {
            "b1_triton_fwd_ms": b1_triton_fwd_ms,
            "b1_ref_fwd_ms": b1_ref_fwd_ms,
            "b1_triton_bwd_ms": b1_triton_bwd_ms,
            "b1_ref_bwd_ms": b1_ref_bwd_ms,
            "b2_ext_ms": b2_ext_ms,
            "b2_triton_ms": b2_triton_ms,
            "b2_ref_ms": b2_ref_ms,
        }
        print(
            f"[kernels_parity] triton={_bwk.TRITON_AVAILABLE} cuda_ext={_bwk.CUDA_EXT_AVAILABLE} "
            f"cuda_ext_loaded={_bwk.is_cuda_ext_loaded()} b2_backend={b2_backend} "
            f"cuda_ext_err={_bwk.get_cuda_ext_error()} B1={b1_errs} "
            f"B2_vs_ref={b2_vs_ref:.3e} B2_resid={b2_resid:.3e} "
            f"B2_triton_vs_ref={b2_triton_vs_ref:.3e} B2_triton_resid={b2_triton_resid:.3e} "
            f"timings_64={kernel_timings}",
            flush=True,
        )

        bsz, n_h, m_slots, d_h = 2, 4, 64, 64
        t0 = torch.linspace(4.5, 24.0, n_h, device=dev)
        bn0 = torch.linspace(-0.25, 0.55, n_h, device=dev)
        bb0 = torch.linspace(-0.5, 0.5, n_h, device=dev)
        gw0 = torch.sigmoid(torch.linspace(-1.0, 1.0, n_h, device=dev))
        n_rp = d_h // 4
        pr0 = 10000.0 ** (
            -2.0 * torch.arange(n_rp, device=dev, dtype=torch.float32) / float(2 * n_rp)
        )
        st0 = _bwc.bw_vmf_chunk_init_state(bsz, n_h, m_slots, d_h, dev)

        # 1) Parité compilé + noyaux vs ref sur T=58 < M=64 (cs=24 : 24+24+10, tous les 11 gradients)
        t_ref, cs_ref = 58, 24
        torch.manual_seed(2027)
        q_s = F.normalize(torch.randn((bsz, n_h, t_ref, d_h), device=dev), p=2.0, dim=-1)
        k_s = F.normalize(torch.randn((bsz, n_h, t_ref, d_h), device=dev), p=2.0, dim=-1)
        v_s = F.normalize(torch.randn((bsz, n_h, t_ref, d_h), device=dev), p=2.0, dim=-1)
        g_s = torch.sigmoid(torch.randn((bsz, n_h, t_ref), device=dev) + 1.0)
        a_s = torch.sigmoid(torch.randn((bsz, n_h, t_ref), device=dev) - 3.0)
        qr, kr, vr, gr, ar, tr, bnr, bbr, gwr = (
            x.detach().clone().requires_grad_(True)
            for x in (q_s, k_s, v_s, g_s, a_s, t0, bn0, bb0, gw0)
        )
        qc, kc, vc, gc, ac, tc, bnc, bbc, gwc = (
            x.detach().clone().requires_grad_(True)
            for x in (q_s, k_s, v_s, g_s, a_s, t0, bn0, bb0, gw0)
        )
        ki_r = st0.keys.detach().clone().requires_grad_(True)
        vi_r = st0.values.detach().clone().requires_grad_(True)
        ki_c = st0.keys.detach().clone().requires_grad_(True)
        vi_c = st0.values.detach().clone().requires_grad_(True)
        st_r = _bwc.BWVMFChunkState(ki_r, vi_r, st0.sigma, st0.whitener, st0.counts)
        st_c = _bwc.BWVMFChunkState(ki_c, vi_c, st0.sigma, st0.whitener, st0.counts)

        y_r, sf_r = _bwc.bw_vmf_chunk_scan_ref(
            qr, kr, vr, gr, ar, tr, bnr, bbr, st_r, chunk_size=cs_ref, g_omega=gwr, phi_rot=pr0
        )
        y_c, sf_c = _bwc.bw_vmf_chunk_scan(
            qc,
            kc,
            vc,
            gc,
            ac,
            tc,
            bnc,
            bbc,
            st_c,
            chunk_size=cs_ref,
            use_compile=True,
            use_kernels=True,
            g_omega=gwc,
            phi_rot=pr0,
        )
        fwd_max = max(
            float((y_r - y_c).abs().max().item()),
            float((sf_r.keys - sf_c.keys).abs().max().item()),
            float((sf_r.values - sf_c.values).abs().max().item()),
            float((sf_r.counts - sf_c.counts).abs().max().item()),
        )
        dy_s = torch.randn_like(y_r)
        dk_f = torch.randn_like(sf_r.keys) * 0.1
        dv_f = torch.randn_like(sf_r.values) * 0.1
        torch.autograd.backward(
            (y_r * dy_s).sum() + (sf_r.keys * dk_f).sum() + (sf_r.values * dv_f).sum()
        )
        torch.autograd.backward(
            (y_c * dy_s).sum() + (sf_c.keys * dk_f).sum() + (sf_c.values * dv_f).sum()
        )
        names = (
            "dq",
            "dk",
            "dv",
            "dg",
            "da",
            "dtau",
            "db_null",
            "db_birth",
            "dg_omega",
            "dki",
            "dvi",
        )
        bwd_errs: dict[str, float] = {}
        for name, xr, xc in zip(
            names,
            (qr, kr, vr, gr, ar, tr, bnr, bbr, gwr, ki_r, vi_r),
            (qc, kc, vc, gc, ac, tc, bnc, bbc, gwc, ki_c, vi_c),
            strict=True,
        ):
            assert xr.grad is not None and xc.grad is not None
            bwd_errs[name] = float((xr.grad - xc.grad).abs().max().item())
        bwd_max = max(bwd_errs.values())
        _bwc._COMPILED_CHUNK_CORE_CACHE.clear()

        # 2) Recyclage intensif T=2*C+18 (> M=64) : parité compilé + B1/B2 vs ref
        t_len = 2 * int(chunk_size) + 18
        q0 = F.normalize(torch.randn((bsz, n_h, t_len, d_h), device=dev), p=2.0, dim=-1)
        k0 = F.normalize(torch.randn((bsz, n_h, t_len, d_h), device=dev), p=2.0, dim=-1)
        v0 = F.normalize(torch.randn((bsz, n_h, t_len, d_h), device=dev), p=2.0, dim=-1)
        g0 = torch.sigmoid(torch.randn((bsz, n_h, t_len), device=dev) + 1.0)
        a0 = torch.sigmoid(torch.randn((bsz, n_h, t_len), device=dev) - 3.0)
        q1, k1, v1, g1, a1, t1, bn1, bb1, gw1 = (
            x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, a0, t0, bn0, bb0, gw0)
        )
        q2, k2, v2, g2, a2, t2, bn2, bb2, gw2 = (
            x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, a0, t0, bn0, bb0, gw0)
        )
        q3, k3, v3, g3, a3, t3, bn3, bb3, gw3 = (
            x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, a0, t0, bn0, bb0, gw0)
        )
        y_ref_l, sf_ref_l = _bwc.bw_vmf_chunk_scan_ref(
            q1,
            k1,
            v1,
            g1,
            a1,
            t1,
            bn1,
            bb1,
            st0,
            chunk_size=chunk_size,
            prec_update_every=prec_update_every,
            g_omega=gw1,
            phi_rot=pr0,
        )
        y_ckp_l, sf_ckp_l = _bwc.bw_vmf_chunk_scan(
            q2,
            k2,
            v2,
            g2,
            a2,
            t2,
            bn2,
            bb2,
            st0,
            chunk_size=chunk_size,
            use_compile=False,
            use_kernels=True,
            prec_update_every=prec_update_every,
            g_omega=gw2,
            phi_rot=pr0,
        )
        y_cmp_l, _ = _bwc.bw_vmf_chunk_scan(
            q3,
            k3,
            v3,
            g3,
            a3,
            t3,
            bn3,
            bb3,
            st0,
            chunk_size=chunk_size,
            use_compile=True,
            use_kernels=True,
            prec_update_every=prec_update_every,
            g_omega=gw3,
            phi_rot=pr0,
        )
        dy_l = torch.randn_like(y_ref_l)
        torch.autograd.backward((y_ref_l * dy_l).sum())
        torch.autograd.backward((y_ckp_l * dy_l).sum())
        torch.autograd.backward((y_cmp_l * dy_l).sum())
        long_ckp_fwd = max(
            float((y_ref_l - y_ckp_l).abs().max().item()),
            float((sf_ref_l.keys - sf_ckp_l.keys).abs().max().item()),
            float((sf_ref_l.values - sf_ckp_l.values).abs().max().item()),
        )
        long_cmp_y_fwd = float((y_ref_l - y_cmp_l).abs().max().item())
        long_cmp_y_bwd = max(
            float((xa.grad - xb.grad).abs().max().item())
            for xa, xb in zip(
                (q1, k1, v1, g1, a1, t1, bn1, bb1, gw1),
                (q3, k3, v3, g3, a3, t3, bn3, bb3, gw3),
                strict=True,
            )
            if xa.grad is not None and xb.grad is not None
        )

        # 2b) Parité CUDAGraph vs PyTorch ref sur T=2*64=128 exact (replay + double-forward fallback)
        cg_cs = 64
        t_cg = 2 * cg_cs
        cg_cache: dict[_bwc._GraphKey, _bwc._ChunkScanGraphRunner] = {}
        q_cg0 = F.normalize(torch.randn((bsz, n_h, t_cg, d_h), device=dev), p=2.0, dim=-1)
        k_cg0 = F.normalize(torch.randn((bsz, n_h, t_cg, d_h), device=dev), p=2.0, dim=-1)
        v_cg0 = F.normalize(torch.randn((bsz, n_h, t_cg, d_h), device=dev), p=2.0, dim=-1)
        g_cg0 = torch.sigmoid(torch.randn((bsz, n_h, t_cg), device=dev) + 1.0)
        a_cg0 = torch.sigmoid(torch.randn((bsz, n_h, t_cg), device=dev) - 3.0)
        dy_cg = torch.randn_like(q_cg0)
        cg_fwd_abs = 0.0
        cg_bwd_abs = 0.0
        for rep_i in range(2):
            scale_r = 1.0 if rep_i == 0 else 0.85
            qr_cg, kr_cg, vr_cg, gr_cg, ar_cg, tr_cg, bnr_cg, bbr_cg, gwr_cg = (
                (x * scale_r).detach().clone().requires_grad_(True)
                for x in (q_cg0, k_cg0, v_cg0, g_cg0, a_cg0, t0, bn0, bb0, gw0)
            )
            qg_cg, kg_cg, vg_cg, gg_cg, ag_cg, tg_cg, bng_cg, bbg_cg, gwg_cg = (
                (x * scale_r).detach().clone().requires_grad_(True)
                for x in (q_cg0, k_cg0, v_cg0, g_cg0, a_cg0, t0, bn0, bb0, gw0)
            )
            y_ref_cg, sf_ref_cg = _bwc.bw_vmf_chunk_scan_ref(
                qr_cg,
                kr_cg,
                vr_cg,
                gr_cg,
                ar_cg,
                tr_cg,
                bnr_cg,
                bbr_cg,
                st0,
                chunk_size=cg_cs,
                prec_update_every=prec_update_every,
                g_omega=gwr_cg,
                phi_rot=pr0,
            )
            y_got_cg, sf_got_cg = _bwc.bw_vmf_chunk_scan(
                qg_cg,
                kg_cg,
                vg_cg,
                gg_cg,
                ag_cg,
                tg_cg,
                bng_cg,
                bbg_cg,
                st0,
                chunk_size=cg_cs,
                use_compile=True,
                use_kernels=True,
                prec_update_every=prec_update_every,
                graph_cache=cg_cache,
                g_omega=gwg_cg,
                phi_rot=pr0,
            )
            cg_fwd_abs = max(
                cg_fwd_abs,
                float((y_ref_cg - y_got_cg).abs().max().item()),
                float((sf_ref_cg.keys - sf_got_cg.keys).abs().max().item()),
                float((sf_ref_cg.values - sf_got_cg.values).abs().max().item()),
            )
            torch.autograd.backward((y_ref_cg * dy_cg).sum())
            torch.autograd.backward((y_got_cg * dy_cg).sum())
            cg_bwd_abs = max(
                cg_bwd_abs,
                *(
                    float((xa.grad - xb.grad).abs().max().item())
                    for xa, xb in zip(
                        (qr_cg, kr_cg, vr_cg, gr_cg, ar_cg, tr_cg, bnr_cg, bbr_cg, gwr_cg),
                        (qg_cg, kg_cg, vg_cg, gg_cg, ag_cg, tg_cg, bng_cg, bbg_cg, gwg_cg),
                        strict=True,
                    )
                    if xa.grad is not None and xb.grad is not None
                ),
            )
        # Repli double-forward avant backward (le 2e appel doit contourner le bail actif)
        q_d1, k_d1, v_d1, g_d1, a_d1, t_d1, bn_d1, bb_d1, gw_d1 = (
            x.detach().clone().requires_grad_(True)
            for x in (q_cg0, k_cg0, v_cg0, g_cg0, a_cg0, t0, bn0, bb0, gw0)
        )
        q_d2, k_d2, v_d2, g_d2, a_d2, t_d2, bn_d2, bb_d2, gw_d2 = (
            x.detach().clone().requires_grad_(True)
            for x in (q_cg0, k_cg0, v_cg0, g_cg0, a_cg0, t0, bn0, bb0, gw0)
        )
        y_d1, _ = _bwc.bw_vmf_chunk_scan(
            q_d1,
            k_d1,
            v_d1,
            g_d1,
            a_d1,
            t_d1,
            bn_d1,
            bb_d1,
            st0,
            chunk_size=cg_cs,
            use_compile=True,
            use_kernels=True,
            prec_update_every=prec_update_every,
            graph_cache=cg_cache,
            g_omega=gw_d1,
            phi_rot=pr0,
        )
        y_d2, _ = _bwc.bw_vmf_chunk_scan(
            q_d2,
            k_d2,
            v_d2,
            g_d2,
            a_d2,
            t_d2,
            bn_d2,
            bb_d2,
            st0,
            chunk_size=cg_cs,
            use_compile=True,
            use_kernels=True,
            prec_update_every=prec_update_every,
            graph_cache=cg_cache,
            g_omega=gw_d2,
            phi_rot=pr0,
        )
        cg_double_fwd_abs = float((y_d1 - y_d2).abs().max().item())
        torch.autograd.backward((y_d1 * dy_cg).sum() + (y_d2 * dy_cg).sum())
        cg_cache.clear()
        if cg_fwd_abs >= 1e-5 or cg_bwd_abs >= 5e-5 or cg_double_fwd_abs >= 1e-5:
            raise RuntimeError(
                f"Échec parité CUDAGraph : fwd={cg_fwd_abs:.3e}, "
                f"bwd={cg_bwd_abs:.3e}, double_fwd={cg_double_fwd_abs:.3e}"
            )
        print(
            f"[cudagraph_parity] T={t_cg} cs={cg_cs} pe={prec_update_every} "
            f"b2_backend={b2_backend} cg_fwd_abs={cg_fwd_abs:.3e} "
            f"cg_bwd_abs={cg_bwd_abs:.3e} cg_double_fwd_abs={cg_double_fwd_abs:.3e}",
            flush=True,
        )

        # 3) Sonde BF16 Tensor Core compilé + B1/B2 (fwd + bwd) + step_decode BF16 avec flush
        qb = q0.to(torch.bfloat16).detach().requires_grad_(True)
        kb = k0.to(torch.bfloat16).detach().requires_grad_(True)
        vb = v0.to(torch.bfloat16).detach().requires_grad_(True)
        gb = g0.detach().clone().requires_grad_(True)
        ab = a0.detach().clone().requires_grad_(True)
        tb = t0.detach().clone().requires_grad_(True)
        bnb = bn0.detach().clone().requires_grad_(True)
        bbb = bb0.detach().clone().requires_grad_(True)
        gwb = gw0.detach().clone().requires_grad_(True)
        y_bf, _ = _bwc.bw_vmf_chunk_scan(
            qb,
            kb,
            vb,
            gb,
            ab,
            tb,
            bnb,
            bbb,
            st0,
            chunk_size=chunk_size,
            use_compile=True,
            use_kernels=True,
            prec_update_every=prec_update_every,
            g_omega=gwb,
            phi_rot=pr0,
        )
        torch.autograd.backward((y_bf * dy_l.to(torch.bfloat16)).sum())
        if not all(
            t.grad is not None and bool(torch.isfinite(t.grad).all().item())
            for t in (qb, kb, vb, gb, ab, tb, bnb, bbb, gwb)
        ):
            raise RuntimeError("Gradient non fini en BF16 Tensor Core sur BWVMFChunk")

        # Parité gradients BF16 vs FP32 à g_eff élevé (g0 = 0.995 près de _WRITE_CAP)
        g_hi = torch.full_like(g0, 0.995)
        qh_r, kh_r, vh_r, gh_r, ah_r, th_r, bnh_r, bbh_r, gwh_r = (
            x.detach().clone().requires_grad_(True)
            for x in (q0, k0, v0, g_hi, a0, t0, bn0, bb0, gw0)
        )
        qh_b, kh_b, vh_b = (
            x.to(torch.bfloat16).detach().requires_grad_(True) for x in (q0, k0, v0)
        )
        gh_b, ah_b, th_b, bnh_b, bbh_b, gwh_b = (
            x.detach().clone().requires_grad_(True) for x in (g_hi, a0, t0, bn0, bb0, gw0)
        )
        yh_r, _ = _bwc.bw_vmf_chunk_scan_ref(
            qh_r,
            kh_r,
            vh_r,
            gh_r,
            ah_r,
            th_r,
            bnh_r,
            bbh_r,
            st0,
            chunk_size=chunk_size,
            prec_update_every=prec_update_every,
            g_omega=gwh_r,
            phi_rot=pr0,
        )
        yh_b, _ = _bwc.bw_vmf_chunk_scan(
            qh_b,
            kh_b,
            vh_b,
            gh_b,
            ah_b,
            th_b,
            bnh_b,
            bbh_b,
            st0,
            chunk_size=chunk_size,
            use_compile=True,
            use_kernels=True,
            prec_update_every=prec_update_every,
            g_omega=gwh_b,
            phi_rot=pr0,
        )
        torch.autograd.backward((yh_r * dy_l).sum())
        torch.autograd.backward((yh_b * dy_l.to(torch.bfloat16)).sum())
        bf16_hi_g_bwd_rel = max(
            float(
                (a.grad - b.grad.float()).abs().max().item()
                / a.grad.abs().max().clamp_min(1e-6).item()
            )
            for a, b in zip(
                (qh_r, kh_r, vh_r, gh_r, ah_r, gwh_r),
                (qh_b, kh_b, vh_b, gh_b, ah_b, gwh_b),
                strict=True,
            )
            if a.grad is not None and b.grad is not None
        )

        m_probe = build_prose_arm(
            "A8_bw_vmf_chunk_8l",
            vocab_size=64,
            smoke=True,
            use_triton=False,
            chunk_size=16,
            prec_update_every=prec_update_every,
        ).to(dev)
        assert isinstance(m_probe, _bwc.BWVMFChunkLM)
        toks_p = torch.randint(0, 64, (1, 18), device=dev)
        with torch.inference_mode():
            for dt_s in (torch.bfloat16, torch.float32):
                st_p = m_probe.init_decode_states(1, dev, dt_s)
                for step_i in range(18):
                    with torch.amp.autocast(dev.type, torch.bfloat16, enabled=(step_i % 2 == 0)):
                        lg_a, _, st_p = m_probe.step_decode(toks_p[:, step_i], st_p)
                    if not bool(torch.isfinite(lg_a).all().item()):
                        raise RuntimeError(
                            f"Logits non finis dans step_decode BF16 chunk ({dt_s}, t={step_i})"
                        )
        del m_probe

        # 4) Micro-chronométrage 5 steps d'une couche BWVMFChunkLayer [mbs=16, H=8, T=4096, B=64]
        _bwc._COMPILED_CHUNK_CORE_CACHE.clear()
        mbs_bm = 16
        layer_bench = _bwc.BWVMFChunkLayer(
            512,
            8,
            n_slots=64,
            chunk_size=64,
            compile_chunk=True,
            use_kernels=True,
            prec_update_every=prec_update_every,
        ).to(dev)
        x_bm = torch.randn(
            (mbs_bm, 4096, 512), device=dev, dtype=torch.bfloat16, requires_grad=True
        )
        for _ in range(2):
            layer_bench.zero_grad(set_to_none=True)
            x_bm.grad = None
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=True):
                y_bm = layer_bench(x_bm)
            torch.autograd.backward(y_bm.float().pow(2).mean())
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        _sync(dev)
        fwd_s_tot = 0.0
        bwd_s_tot = 0.0
        n_bm_steps = 5
        for _ in range(n_bm_steps):
            layer_bench.zero_grad(set_to_none=True)
            x_bm.grad = None
            _sync(dev)
            t_f0 = time.perf_counter()
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=True):
                y_bm = layer_bench(x_bm)
            loss_bm = y_bm.float().pow(2).mean()
            _sync(dev)
            t_f1 = time.perf_counter()
            torch.autograd.backward(loss_bm)
            _sync(dev)
            t_f2 = time.perf_counter()
            fwd_s_tot += t_f1 - t_f0
            bwd_s_tot += t_f2 - t_f1
        peak_vram_gb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3)
        layer_fwd_ms = 1000.0 * fwd_s_tot / float(n_bm_steps)
        layer_bwd_ms = 1000.0 * bwd_s_tot / float(n_bm_steps)
        est_8l_kt_s = (
            (float(mbs_bm) * 4096.0)
            / max(1e-6, 8.0 * (layer_fwd_ms + layer_bwd_ms) / 1000.0)
            / 1000.0
        )
        print(
            f"[chunk_layer_microbench] [{mbs_bm},H=8,T=4096,B=64,pe={prec_update_every}] "
            f"b2_backend={_bwk.b2_backend_name()} "
            f"layer_fwd_ms={layer_fwd_ms:.2f} layer_bwd_ms={layer_bwd_ms:.2f} "
            f"peak_vram_gb={peak_vram_gb:.2f} est_8l_Kt/s={est_8l_kt_s:.1f}",
            flush=True,
        )
        layer_bench._graph_cache.clear()
        del layer_bench, x_bm, y_bm, loss_bm

        report: dict[str, object] = {
            "T_ref": float(t_ref),
            "B_ref": float(cs_ref),
            "T_long": float(t_len),
            "B_long": float(chunk_size),
            "prec_update_every": float(prec_update_every),
            "b2_backend": _bwk.b2_backend_name(),
            **b1_errs,
            **kernel_timings,
            "b2_chol_vs_ref_abs": b2_vs_ref,
            "b2_chol_resid_abs": b2_resid,
            "b2_triton_vs_ref_abs": b2_triton_vs_ref,
            "b2_triton_resid_abs": b2_triton_resid,
            "cg_fwd_abs": cg_fwd_abs,
            "cg_bwd_abs": cg_bwd_abs,
            "cg_double_fwd_abs": cg_double_fwd_abs,
            "fwd_max_abs": fwd_max,
            "bwd_max_abs": bwd_max,
            "long_ckp_fwd_abs": long_ckp_fwd,
            "long_cmp_y_fwd_abs": long_cmp_y_fwd,
            "long_cmp_y_bwd_abs": long_cmp_y_bwd,
            "bf16_fwd_vs_fp32_mean_abs": float(
                (y_bf.float() - y_ref_l.detach()).abs().mean().item()
            ),
            "bf16_hi_g_bwd_rel": bf16_hi_g_bwd_rel,
            "layer_fwd_ms": round(layer_fwd_ms, 2),
            "layer_bwd_ms": round(layer_bwd_ms, 2),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "est_8l_kt_s": round(est_8l_kt_s, 1),
            **bwd_errs,
        }
        if (
            fwd_max >= 1e-4
            or bwd_max >= 5e-4
            or long_ckp_fwd >= 1e-5
            or long_cmp_y_fwd >= 1e-4
            or long_cmp_y_bwd >= 5e-4
        ):
            raise RuntimeError(f"Échec parité Chunk-Parallel BW-vMF-CRP CUDA : {report}")
        print(f"[chunk_parallel_parity] {report}", flush=True)
        return report
    finally:
        _bwc._COMPILED_CHUNK_CORE_CACHE.clear()
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _check_klein_gdn_fla_parity_cuda(
    dev: torch.device,
    chunk_size: int,
    vgb: float,
    mbs: int = 16,
    seq_len_bm: int = 4096,
) -> dict[str, object]:
    """Vérifie en preflight CUDA `fla` `K=128, V=64` (fwd/bwd `s0!=None` & `s0=None`, `beta>1`), `step_decode` et débit `G1`."""
    if not _kgdn.FLA_AVAILABLE:
        raise RuntimeError("fla.ops.gated_delta_rule requis pour G1_klein_gdn_8l sur CUDA")
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(2028)

        def _run_fla_case(
            bsz: int, seq_len: int, n_h: int, *, with_s0: bool
        ) -> tuple[float, float, dict[str, float]]:
            d_k, d_v = 128, 64
            q0 = F.normalize(torch.randn((bsz, seq_len, n_h, d_k), device=dev), p=2.0, dim=-1)
            k0 = F.normalize(torch.randn((bsz, seq_len, n_h, d_k), device=dev), p=2.0, dim=-1)
            v0 = torch.randn((bsz, seq_len, n_h, d_v), device=dev) * 0.5
            b0 = 0.1 + 1.7 * torch.rand((bsz, seq_len, n_h), device=dev)
            g0 = -0.001 - 0.999 * torch.rand((bsz, seq_len, n_h), device=dev)
            s0 = torch.randn((bsz, n_h, d_v, d_k), device=dev) * 0.05 if with_s0 else None
            qr = q0.detach().clone().requires_grad_(True)
            kr = k0.detach().clone().requires_grad_(True)
            vr = v0.detach().clone().requires_grad_(True)
            br = b0.detach().clone().requires_grad_(True)
            gr = g0.detach().clone().requires_grad_(True)
            s0r = s0.detach().clone().requires_grad_(True) if s0 is not None else None
            qf = q0.detach().clone().requires_grad_(True)
            kf = k0.detach().clone().requires_grad_(True)
            vf = v0.detach().clone().requires_grad_(True)
            bf = b0.detach().clone().requires_grad_(True)
            gf = g0.detach().clone().requires_grad_(True)
            s0f = s0.detach().clone().requires_grad_(True) if s0 is not None else None

            y_ref, sf_ref = _kgdn.klein_gdn_sequential_ref(qr, kr, vr, br, gr, s0r)
            y_tst, sf_tst = _kgdn.klein_gdn_scan(
                qf, kf, vf, bf, gf, s0f, chunk_size=chunk_size, use_fla=True
            )
            assert sf_ref is not None and sf_tst is not None
            fwd_y = float((y_ref - y_tst).abs().max().item())
            fwd_s = float((sf_ref - sf_tst).abs().max().item())
            dy = torch.randn_like(y_ref)
            ds = torch.randn_like(sf_ref) * 0.1
            torch.autograd.backward((y_ref * dy).sum() + (sf_ref * ds).sum())
            torch.autograd.backward((y_tst * dy).sum() + (sf_tst * ds).sum())
            pairs: list[tuple[str, Tensor, Tensor]] = [
                ("dq", qr, qf),
                ("dk", kr, kf),
                ("dv", vr, vf),
                ("dbeta", br, bf),
                ("dg", gr, gf),
            ]
            if s0r is not None and s0f is not None:
                pairs.append(("ds0", s0r, s0f))
            bwd_rel: dict[str, float] = {}
            for name, xr, xt in pairs:
                assert xr.grad is not None and xt.grad is not None
                bwd_rel[name] = float(
                    (xr.grad - xt.grad).norm().item() / xr.grad.norm().clamp_min(1e-6).item()
                )
            return fwd_y, fwd_s, bwd_rel

        fwd_y_abs, fwd_s_abs, bwd_rel = _run_fla_case(2, 128, 4, with_s0=True)
        fwd_y_clrs, fwd_s_clrs, bwd_rel_clrs = _run_fla_case(2, 44, 5, with_s0=False)
        if (
            fwd_y_abs >= 2e-2
            or fwd_s_abs >= 2e-2
            or max(bwd_rel.values()) >= 5e-2
            or fwd_y_clrs >= 2e-2
            or fwd_s_clrs >= 2e-2
            or max(bwd_rel_clrs.values()) >= 5e-2
        ):
            raise RuntimeError(
                f"Échec parité fla K=128,V=64 : s0!=None=({fwd_y_abs:.3e},{fwd_s_abs:.3e},{bwd_rel}) "
                f"clrs(T=44,H=5,s0=None)=({fwd_y_clrs:.3e},{fwd_s_clrs:.3e},{bwd_rel_clrs})"
            )

        # Parité co-mobile step_decode sur CUDA (FP32 ref & BF16 fla prefill)
        for use_fla_p, tol_p in ((False, 1e-4), (True, 2e-2)):
            layer_p = _kgdn.KleinGDNLayer(
                128, 4, d_state=128, chunk_size=chunk_size, use_fla=use_fla_p
            ).to(dev)
            layer_p.eval()
            x_p = torch.randn((2, 40, 128), device=dev)
            with torch.no_grad():
                y_pf, s_pf = layer_p.forward_with_state(x_p)
                assert s_pf is not None
                st_d = layer_p.init_state(2, dev, torch.float32)
                ys_d = []
                for t in range(40):
                    yt_d, st_d = layer_p.step_decode(x_p[:, t], st_d)
                    ys_d.append(yt_d)
                step_decode_abs = float((y_pf - torch.stack(ys_d, dim=1)).abs().max().item())
                state_comov_abs = float(
                    (layer_p.prefill_to_comoving(s_pf).m_mat - st_d.m_mat).abs().max().item()
                )
            if step_decode_abs >= tol_p or state_comov_abs >= tol_p:
                raise RuntimeError(
                    f"Échec parité step_decode G1 CUDA (fla={use_fla_p}) : "
                    f"y={step_decode_abs:.3e}, s={state_comov_abs:.3e}"
                )
            del layer_p
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # Micro-chronométrage 1 couche G1 avec TF32 restauré et mbs plafonné sur <45GB
    mbs_bm = min(int(mbs), 8 if vgb < 45.0 else 16)
    if seq_len_bm >= 16384 and vgb < 45.0:
        mbs_bm = min(mbs_bm, 2)
    layer_bm = _kgdn.KleinGDNLayer(
        512, 8, d_state=128, use_fla=True, chunk_size=min(64, chunk_size)
    ).to(dev)
    x_bm = torch.randn(
        (mbs_bm, seq_len_bm, 512), device=dev, dtype=torch.bfloat16, requires_grad=True
    )
    for _ in range(2):
        layer_bm.zero_grad(set_to_none=True)
        x_bm.grad = None
        with torch.amp.autocast(dev.type, torch.bfloat16, enabled=True):
            y_bm = layer_bm(x_bm)
        torch.autograd.backward(y_bm.float().pow(2).mean())
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    _sync(dev)
    fwd_s_tot, bwd_s_tot, n_bm_steps = 0.0, 0.0, 5
    for _ in range(n_bm_steps):
        layer_bm.zero_grad(set_to_none=True)
        x_bm.grad = None
        _sync(dev)
        t0 = time.perf_counter()
        with torch.amp.autocast(dev.type, torch.bfloat16, enabled=True):
            y_bm = layer_bm(x_bm)
        loss_bm = y_bm.float().pow(2).mean()
        _sync(dev)
        t1 = time.perf_counter()
        torch.autograd.backward(loss_bm)
        _sync(dev)
        t2 = time.perf_counter()
        fwd_s_tot += t1 - t0
        bwd_s_tot += t2 - t1
    peak_vram_gb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3)
    layer_fwd_ms = 1000.0 * fwd_s_tot / float(n_bm_steps)
    layer_bwd_ms = 1000.0 * bwd_s_tot / float(n_bm_steps)
    est_8l_kt_s = (
        (float(mbs_bm) * float(seq_len_bm))
        / max(1e-6, 8.0 * (layer_fwd_ms + layer_bwd_ms) / 1000.0)
        / 1000.0
    )
    del layer_bm, x_bm, y_bm, loss_bm
    report: dict[str, object] = {
        "fla_available": _kgdn.FLA_AVAILABLE,
        "fwd_y_max_abs": round(fwd_y_abs, 6),
        "fwd_s_max_abs": round(fwd_s_abs, 6),
        "bwd_rel_l2": {k: round(v, 6) for k, v in bwd_rel.items()},
        "clrs_t44_h5_fwd_y_abs": round(fwd_y_clrs, 6),
        "clrs_t44_h5_fwd_s_abs": round(fwd_s_clrs, 6),
        "clrs_t44_h5_bwd_rel_l2": {k: round(v, 6) for k, v in bwd_rel_clrs.items()},
        "step_decode_max_abs": step_decode_abs,
        "state_comov_max_abs": state_comov_abs,
        "mbs_bench": mbs_bm,
        "seq_len_bench": seq_len_bm,
        "layer_fwd_ms": round(layer_fwd_ms, 2),
        "layer_bwd_ms": round(layer_bwd_ms, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "est_8l_kt_s": round(est_8l_kt_s, 1),
    }
    print(f"[klein_gdn_fla_parity] {report}", flush=True)
    return report


def _check_meta_klein_gdn_fla_varlen_parity_cuda(
    dev: torch.device,
    chunk_size: int,
) -> dict[str, object]:
    """Vérifie en preflight CUDA `fla` varlen RBW multi-chunks + `K_i=1` + Dummy Tail & `pad=0`."""
    del chunk_size
    if not _kgdn.FLA_AVAILABLE:
        raise RuntimeError("fla.ops.gated_delta_rule requis pour M1_meta_klein_gdn sur CUDA")
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(2030)
        n_h, d_k, d_v = 4, 128, 64
        cases = (
            ("multi_chunk_k1_tail", 256, [0, 1, 75, 210, 256], 3),
            ("multi_chunk_exact_pad0", 192, [0, 75, 192], 2),
        )
        case_reports: dict[str, dict[str, object]] = {}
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
            yr, sr = _mkgdn._rbw_gdn_varlen_torch(
                qr, kr, vr, br, gr, cu, n_active=n_active, output_final_state=True
            )
            yf, sf = _mkgdn.rbw_gdn_varlen_scan(
                qf, kf, vf, bf, gf, cu, n_active=n_active, use_fla=True, output_final_state=True
            )
            assert sr is not None and sf is not None
            fwd_y_abs = float((yr[:, :m_real] - yf[:, :m_real]).abs().max().item())
            fwd_s_abs = float((sr - sf).abs().max().item())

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
            if fwd_y_abs >= 2e-2 or fwd_s_abs >= 2e-2 or max(bwd_rel.values()) >= 2e-2:
                raise RuntimeError(
                    f"Échec parité fla varlen RBW ({case_name}) : "
                    f"fwd_y={fwd_y_abs:.3e}, fwd_s={fwd_s_abs:.3e}, bwd={bwd_rel}"
                )
            case_reports[case_name] = {
                "fwd_y_max_abs": round(fwd_y_abs, 6),
                "fwd_s_max_abs": round(fwd_s_abs, 6),
                "bwd_rel_l2": {k: round(v, 6) for k, v in bwd_rel.items()},
            }

        # Sonde modèle complet avec K_0=0, K_1>0 (Dummy Tail + BF16 autocast + gradients finis)
        m_probe = build_prose_arm(
            "M1_meta_klein_gdn", vocab_size=64, smoke=True, use_triton=True, chunk_size=16
        ).to(dev)
        assert isinstance(m_probe, _mkgdn.MetaKleinGDNLM)
        ids_p = torch.randint(0, 64, (2, 24), device=dev)
        z_p = torch.zeros((2, 24), device=dev)
        z_p[1, [2, 7, 13, 19]] = 1.0
        with torch.amp.autocast(dev.type, torch.bfloat16, enabled=True):
            lg_p = m_probe(ids_p, force_z=z_p)
        torch.autograd.backward(lg_p.float().pow(2).mean())
        if not bool(torch.isfinite(lg_p).all().item()):
            raise RuntimeError("Logits non finis en sonde preflight M1_meta_klein_gdn")
        for p_name, p_val in m_probe.named_parameters():
            if p_val.grad is not None and not bool(torch.isfinite(p_val.grad).all().item()):
                raise RuntimeError(f"Gradient non fini en sonde M1_meta_klein_gdn : {p_name}")
        del m_probe

        report: dict[str, object] = {
            "fla_available": _kgdn.FLA_AVAILABLE,
            "cases": case_reports,
        }
        print(f"[meta_klein_gdn_fla_varlen_parity] {report}", flush=True)
        return report
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@torch.inference_mode()
def _probe_inference_all(
    m: nn.Module, va: Tensor, dev: torch.device, ctxs: tuple[int, ...], ng: int
) -> dict[str, object]:
    """Mesure VRAM & `ms/tok` réels (`B=1`) pour `ModdedNanoGPT`, `UnifiedODLM`, `BW-vMF*`, `KleinGDNLM` et `MetaKleinGDNLM`."""
    if isinstance(m, (_uod.ModdedNanoGPTCore, _uod.UnifiedODLM)):
        return _uvm._probe_inference(m, va, dev, ctxs, ng)
    assert isinstance(
        m, (_bw.BWVMFCRPLoopedLM, _bwc.BWVMFChunkLM, _kgdn.KleinGDNLM, _mkgdn.MetaKleinGDNLM)
    )
    cu, wt = dev.type == "cuda", m.training
    out: dict[str, object] = {}
    dt_s = torch.bfloat16 if cu else torch.float32
    mode_name = (
        "o1_meta_klein_gdn_state"
        if isinstance(m, _mkgdn.MetaKleinGDNLM)
        else (
            "o1_klein_gdn_state"
            if isinstance(m, _kgdn.KleinGDNLM)
            else (
                "o1_bw_vmf_chunk_state"
                if isinstance(m, _bwc.BWVMFChunkLM)
                else "o1_bw_vmf_crp_state"
            )
        )
    )
    m.eval()
    try:
        for tl in ctxs:
            if cu:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            pf = va[:tl].to(dev, torch.long).unsqueeze(0)
            st = m.init_decode_states(1, dev, dt_s)
            prefill_n = (
                min(tl, max(8, m.cfg.chunk_size - 4))
                if isinstance(m, _bwc.BWVMFChunkLM)
                else min(tl, 8)
            )
            for i in range(prefill_n):
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                    _, _, st = m.step_decode(pf[:, i], st)  # type: ignore[arg-type]
            if isinstance(m, _mkgdn.MetaKleinGDNLM):
                assert isinstance(st, _mkgdn.MetaDecodeState)
                sb = (
                    sum(
                        int(s.m_mat.numel() * s.m_mat.element_size())
                        for s in (*st.enc_states, *st.macro_states, *st.dec_states)
                    )
                    + int(st.prev_h_enc.numel() * st.prev_h_enc.element_size())
                    + int(st.last_delta_m.numel() * st.last_delta_m.element_size())
                    + int(st.router_phase.numel() * st.router_phase.element_size())
                )
            elif isinstance(m, _kgdn.KleinGDNLM):
                assert isinstance(st, list)
                sb = sum(
                    int(s.m_mat.numel() * s.m_mat.element_size())
                    for s in st
                    if isinstance(s, _kgdn.KleinGDNState)
                )
            elif isinstance(m, _bwc.BWVMFChunkLM):
                assert isinstance(st, list)
                sb = sum(
                    int(t.numel() * t.element_size())
                    for s in st
                    if isinstance(s, _bwc.BWVMFChunkState)
                    for t in (
                        s.keys,
                        s.values,
                        s.sigma,
                        s.whitener,
                        s.counts,
                        s.loc_k,
                        s.loc_v,
                        s.loc_g,
                        s.loc_geff,
                        s.loc_alpha,
                    )
                    if t is not None
                )
            else:
                assert isinstance(st, list)
                sb = sum(
                    int(t.numel() * t.element_size())
                    for s in st
                    if isinstance(s, _bw.BWVMFCRPState)
                    for t in (
                        s.keys,
                        s.values,
                        s.prec,
                        s.counts,
                        s.d_k,
                        s.conv_q,
                        s.conv_k,
                        s.conv_v,
                    )
                    if t is not None
                )
            tok1 = pf[:, -1]
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                _, _, _ = m.step_decode(tok1, st)  # type: ignore[arg-type]
            if cu:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            _sync(dev)
            t0 = time.perf_counter()
            for step_i in range(ng):
                tok_step = (
                    pf[:, (prefill_n + step_i) % tl]
                    if isinstance(m, _mkgdn.MetaKleinGDNLM)
                    else tok1
                )
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                    _, _, st = m.step_decode(tok_step, st)  # type: ignore[arg-type]
            _sync(dev)
            ms = 1000.0 * (time.perf_counter() - t0) / max(1, ng)
            vr = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2) if cu else 0.0
            entry: dict[str, object] = {
                "ctx_len": tl,
                "mode": mode_name,
                "state_mb": round(sb / (1024.0**2), 3),
                "ms_per_tok": round(ms, 3),
                "peak_vram_mb": round(vr, 1),
            }
            if isinstance(m, _mkgdn.MetaKleinGDNLM):
                assert isinstance(st, _mkgdn.MetaDecodeState)
                entry["macro_skip_rate"] = round(
                    1.0 - float(st.macro_steps_total) / float(max(1, st.tokens_total)), 4
                )
            out[f"T{tl}"] = entry
            del st
    finally:
        if wt:
            m.train()
    return out


@torch.inference_mode()
def _bw_prose_diagnostics(
    m: _bw.BWVMFCRPLoopedLM | _bwc.BWVMFChunkLM | _kgdn.KleinGDNLM | _mkgdn.MetaKleinGDNLM,
    va: Tensor,
    sl: int,
    dev: torch.device,
) -> dict[str, object]:
    """Mesure les diagnostics par couche (`tau`, `b_null`, `g_omega`, `alpha`, `beta`, `g_o`, routeur)."""
    was_t = m.training
    m.eval()
    try:
        x_ids = va[:sl].to(dev, torch.long).unsqueeze(0)
        if isinstance(m, _mkgdn.MetaKleinGDNLM):
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                _, aux = m(x_ids, return_aux=True)
            p_mean = float(aux.p_t.detach().float().mean().item())
            ent = float(
                -(aux.p_t * aux.log_p + (1.0 - aux.p_t) * aux.log_1mp)
                .detach()
                .float()
                .mean()
                .item()
            )
            st_enc = m._run_enc(m._resolve_init(x_ids, None))
            z_bool = aux.z_t.bool()
            m_real = int(z_bool.sum().item())
            macro_stats: dict[str, list[float]] = {
                "tau_mean": [],
                "g_omega_mean": [],
                "mean_alpha": [],
                "mean_beta": [],
                "mean_go": [],
            }
            if m_real > 0:
                u_k = st_enc[z_bool].float().unsqueeze(0)
                k_act = z_bool.sum(dim=1).to(torch.long)
                k_act = k_act[k_act > 0]
                n_active = int(k_act.numel())
                m_pad = _mkgdn._choose_bucket(m_real, m.cfg.buckets)
                cu_act = torch.cat(
                    (torch.zeros((1,), device=dev, dtype=torch.long), k_act.cumsum(dim=0)), dim=0
                )
                seq_ids = torch.arange(n_active, device=dev, dtype=torch.long)
                pos_real = (
                    torch.arange(m_real, device=dev, dtype=torch.long)
                    - cu_act[torch.repeat_interleave(seq_ids, k_act)]
                )
                cu_seqlens = (
                    torch.cat((cu_act, torch.tensor([m_pad], device=dev, dtype=torch.long)), dim=0)
                    if m_pad > m_real
                    else cu_act
                )
                c_write = torch.ones((1, m_real), device=dev, dtype=torch.float32)
                x0_m = u_k if m.cfg.use_x0_skip else None
                st_cur = u_k
                for blk in m.macro_blocks:
                    assert isinstance(blk, _mkgdn.MacroKleinGDNBlock)
                    x_in = blk._sphere_to_model(st_cur).to(blk.mem.w_q.weight.dtype)
                    for k_name, v_val in blk.mem.inspect_batch(x_in).items():
                        macro_stats[k_name].append(v_val)
                    st_cur, _ = blk.forward_rbw_varlen(
                        st_cur,
                        x0=x0_m,
                        pos_real=pos_real,
                        c_write=c_write,
                        cu_seqlens=cu_seqlens,
                        n_active=n_active,
                        m_pad=m_pad,
                        output_final_state=False,
                    )
            diag_m: dict[str, object] = {
                "n_ideas": m_real,
                "p_mean": round(p_mean, 4),
                "compression_ratio": round(1.0 / max(1e-4, p_mean), 3),
                "router_entropy": round(ent, 4),
                "z_rate": round(float(aux.z_t.detach().float().mean().item()), 4),
                "b_gate": round(float(m.router.b_gate.detach().float().item()), 4),
                "gamma_macro_mean": round(float(m.gamma_macro.detach().float().mean().item()), 4),
            }
            if m_real > 0:
                for k_name, vs in macro_stats.items():
                    diag_m[f"macro_{k_name}"] = round(sum(vs) / len(vs), 4)
            return diag_m
        x0 = st = m._init_state(x_ids)
        if isinstance(m, _kgdn.KleinGDNLM):
            stats: dict[str, list[float]] = {
                "tau_mean": [],
                "g_omega_mean": [],
                "mean_alpha": [],
                "mean_beta": [],
                "mean_go": [],
            }
            for blk in m.blocks:
                assert isinstance(blk, _kgdn.KleinGDNBlock)
                x_in = blk._sphere_to_model(st).to(blk.mem.w_q.weight.dtype)
                d_lay = blk.mem.inspect_batch(x_in)
                for k_name, v_val in d_lay.items():
                    stats[k_name].append(v_val)
                st = blk(st, x0=x0)
            return {k_name: round(sum(vs) / len(vs), 4) for k_name, vs in stats.items()}
        taus, bns, bbs, gws, slots, gs = [], [], [], [], [], []
        for blk in m.blocks:
            assert isinstance(blk, (_bw.BWVMFCRPBlock, _bwc.BWVMFChunkBlock))
            x_in = blk._sphere_to_model(st).to(blk.mem.w_q.weight.dtype)
            g_bth, counts = blk.mem.inspect_batch(x_in)
            gs.append(float(g_bth.mean().item()))
            slots.append(float((counts > 0.1).float().sum(dim=-1).mean().item()))
            taus.append(blk.mem.tau_values().detach().float())
            bn = blk.mem.b_null_values()
            if bn is not None:
                bns.append(bn.detach().float())
            if isinstance(blk.mem, _bwc.BWVMFChunkLayer):
                bbs.append(blk.mem.b_birth_values().detach().float())
                gws.append(blk.mem.g_omega_values().detach().float())
            st = blk(st, x0=x0)
        all_t = torch.cat(taus, dim=0)
        cos_fallback = m.cfg.cos_0 if isinstance(m, _bw.BWVMFCRPLoopedLM) else 0.0
        all_b = torch.cat(bns, dim=0) if bns else torch.tensor([cos_fallback])
        diag: dict[str, object] = {
            "tau_mean": round(float(all_t.mean().item()), 4),
            "tau_min": round(float(all_t.min().item()), 4),
            "tau_max": round(float(all_t.max().item()), 4),
            "b_null_mean": round(float(all_b.mean().item()), 4),
            "b_null_min": round(float(all_b.min().item()), 4),
            "b_null_max": round(float(all_b.max().item()), 4),
            "mean_used_slots": round(sum(slots) / len(slots), 2),
            "mean_g": round(sum(gs) / len(gs), 4),
        }
        if bbs:
            all_bb = torch.cat(bbs, dim=0)
            diag["b_birth_mean"] = round(float(all_bb.mean().item()), 4)
            diag["b_birth_min"] = round(float(all_bb.min().item()), 4)
            diag["b_birth_max"] = round(float(all_bb.max().item()), 4)
        if gws:
            all_gw = torch.cat(gws, dim=0)
            diag["g_omega_mean"] = round(float(all_gw.mean().item()), 4)
            diag["g_omega_min"] = round(float(all_gw.min().item()), 4)
            diag["g_omega_max"] = round(float(all_gw.max().item()), 4)
        return diag
    finally:
        if was_t:
            m.train()


@torch.inference_mode()
def _eval_nll_by_chunk_pos(
    adp: _ProseEvalAdapter,
    va: Tensor,
    sl: int,
    dev: torch.device,
    nw: int,
    chunk_size: int = 64,
) -> dict[str, float | None]:
    """Calcule la NLL moyenne (nats/tok) en régime stationnaire (`t >= chunk_size`) par `pos % chunk_size`."""
    was_t = adp.training
    k = min(nw, max(1, (int(va.numel()) - 1) // sl))
    pos_idx = torch.arange(sl, device=dev)
    steady = pos_idx >= int(chunk_size)
    pos = pos_idx % int(chunk_size)
    masks = {
        "pos0": steady & (pos == 0),
        "pos1_3": steady & (pos >= 1) & (pos <= 3),
        "pos4_15": steady & (pos >= 4) & (pos <= 15),
        "pos16_63": steady & (pos >= 16) & (pos <= 63),
    }
    sums = {name: 0.0 for name in masks}
    cnts = {name: 0 for name in masks}
    adp.eval()
    try:
        for wi in range(k):
            wf = va[wi * sl : (wi + 1) * sl + 1].to(dev, torch.long)
            x, y = wf[:-1], wf[1:]
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                lg = adp(x.unsqueeze(0))
            nll = F.cross_entropy(lg[0].float(), y, reduction="none")
            for name, mask in masks.items():
                c = int(mask.sum().item())
                if c > 0:
                    sums[name] += float(nll[mask].sum().item())
                    cnts[name] += c
    finally:
        if was_t:
            adp.train()
    return {name: (round(sums[name] / cnts[name], 4) if cnts[name] > 0 else None) for name in masks}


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
    prec_update_every: int = 1,
    max_tokens: int = 0,
) -> dict[str, object]:
    _, va, tok, rm, tb, diabla = data
    cu = dev.type == "cuda"
    _seed_all(seed)
    if cu:
        torch._dynamo.reset()
        _bwc._COMPILED_CHUNK_CORE_CACHE.clear()
    m = build_prose_arm(
        arm,
        vocab_size=tok.vocab_size,
        smoke=smoke,
        use_triton=cu,
        chunk_size=chunk_size,
        prec_update_every=prec_update_every,
    ).to(dev)
    assert hasattr(m, "head") and hasattr(m, "emb") and isinstance(m.head, nn.Linear)
    assert m.head.weight is not m.emb.weight  # type: ignore[union-attr]
    adp = _ProseEvalAdapter(m)
    sc = m.cfg.logit_softcap if isinstance(m, _uod.ModdedNanoGPTCore) else None
    opt = _ProseMuonAdamW(m, **_mn2._OPT_KW)
    if isinstance(m, _mkgdn.MetaKleinGDNLM):
        trunk_m = _MetaProseHiddenTrunk(m)
        comp: nn.Module = torch.compile(trunk_m) if cu else trunk_m  # type: ignore[assignment]
    else:
        trunk_p = _ProseHiddenTrunk(m)
        comp = torch.compile(trunk_p) if cu else trunk_p  # type: ignore[assignment]
    wl, n_tr = mbs * (sl + 1), int(tr_dev.numel())
    xw = tr_dev[:wl].view(mbs, sl + 1) if wl <= n_tr else tr_dev[: sl + 1].expand(mbs, -1)
    _sync(dev)
    t0 = time.perf_counter()
    opt.zero_grad()
    with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
        if isinstance(m, _mkgdn.MetaKleinGDNLM):
            h_w, p_w, lp_w, l1p_w, z_w, bh_w = comp(xw[:, :-1])
            ell_w = _chunked_ce_per_token(h_w, m.head.weight, xw[:, 1:])
            loss_w, _ = m.compute_loss_from_per_token_nll(
                ell_w,
                xw[:, 1:],
                _mkgdn.MetaRouterAux(p_w, lp_w, l1p_w, z_w, bh_w),
                lambda_c_eff=0.0,
            )
        else:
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
    iso_tok_mode = (not smoke) and (max_tokens > 0)
    ck_targets = [
        (float(max_tokens) * f if iso_tok_mode else wall_s * f) for f in (0.25, 0.50, 0.75, 1.0)
    ]
    gen = torch.Generator(device=dev).manual_seed(seed + 101)
    curve, s_st, train_s, step, toks, ck_i, last_l = [], 3, 0.0, 0, 0, 0, 0.0
    last_meta_met: dict[str, float] | None = None
    m.train()
    while (step < s_st) if smoke else (toks < max_tokens if iso_tok_mode else train_s < wall_s):
        t_st = time.perf_counter()
        prog = (
            (step / float(s_st))
            if smoke
            else (min(1.0, float(toks) / float(max_tokens)) if iso_tok_mode else (train_s / wall_s))
        )
        opt.set_lr_scale(_mn2._wsd_sqrt_lr(prog))
        opt.zero_grad()
        sloss = torch.zeros((), device=dev, dtype=torch.float32)
        meta_acc: dict[str, float] = {}
        for _ in range(ga):
            idx = torch.randint(0, max(1, n_tr - sl - 1), (mbs,), device=dev, generator=gen)
            b = tr_dev[idx.unsqueeze(1) + ar]
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                if isinstance(m, _mkgdn.MetaKleinGDNLM):
                    lam_c_eff = m.cfg.lambda_c * min(
                        1.0, prog / max(1e-6, m.cfg.lambda_warmup_frac)
                    )
                    h_b, p_b, lp_b, l1p_b, z_b, bh_b = comp(b[:, :-1])
                    ell_b = _chunked_ce_per_token(h_b, m.head.weight, b[:, 1:])
                    loss_b, met_b = m.compute_loss_from_per_token_nll(
                        ell_b,
                        b[:, 1:],
                        _mkgdn.MetaRouterAux(p_b, lp_b, l1p_b, z_b, bh_b),
                        lambda_c_eff=lam_c_eff,
                    )
                    loss = loss_b / float(ga)
                    for mk, mv in met_b.items():
                        meta_acc[mk] = meta_acc.get(mk, 0.0) + mv / float(ga)
                else:
                    loss = _uvm._chunked_ce(comp(b[:, :-1]), m.head.weight, b[:, 1:], sc) / float(
                        ga
                    )
            torch.autograd.backward(loss)
            sloss, toks = sloss + loss.detach(), toks + mbs * sl
        clip_grad_norm_fast(m.parameters(), 1.0)
        opt.step()
        _sync(dev)
        train_s, step, last_l = train_s + (time.perf_counter() - t_st), step + 1, float(sloss.item())  # fmt: skip
        if meta_acc:
            last_meta_met = {k: round(v, 4) for k, v in meta_acc.items()}
        prog_val = float(toks) if iso_tok_mode else train_s
        if (step == s_st) if smoke else (ck_i < len(ck_targets) and prog_val >= ck_targets[ck_i]):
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
            pt_c: dict[str, object] = {
                "t_s": round(train_s, 3),
                "step": step,
                "tokens": toks,
                "bpc": bc,
                "drift": dc,
            }
            if last_meta_met is not None:
                pt_c.update(
                    {
                        "p_mean": last_meta_met["p_mean"],
                        "compression_ratio": last_meta_met["compression_ratio"],
                        "loss_sf": last_meta_met["loss_sf"],
                        "loss_base": last_meta_met["loss_base"],
                    }
                )
            curve.append(pt_c)
            while ck_i < len(ck_targets) and prog_val >= ck_targets[ck_i]:
                ck_i += 1
            m.train()
    xg = max(0, _bn2._dynamo_graphs(cu) - g0)
    vr = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2) if cu else 0.0
    del opt, comp
    if isinstance(m, _bwc.BWVMFChunkLM):
        for blk in m.blocks:
            if isinstance(blk, _bwc.BWVMFChunkBlock):
                blk.mem._graph_cache.clear()
    if cu:
        torch.cuda.empty_cache()
    print(
        f"  [{arm}] train_done st={step} {float(toks) / max(train_s, 1e-6) / 1000:.1f}Kt/s "
        f"vram={vr:.0f}MB comp={comp_s:.1f}s -> evals...",
        flush=True,
    )

    ew, dn, nw, ww, gt, ctxs, ng = (
        (2, 4, 2, 2, 12, (64, 128), 4) if smoke else (16, 120, 16, 8, 64, (4096, 8192), 16)
    )
    fw = _ld._eval_fineweb_and_e2(adp, va, tok, rm, tb, sl, dev, ew)  # type: ignore[arg-type]
    fw["max_sphere_norm_drift"] = fw.pop("max_quat_norm_drift")
    cs_eval = int(getattr(getattr(m, "cfg", None), "chunk_size", chunk_size))
    fw["nll_by_chunk_pos"] = _eval_nll_by_chunk_pos(adp, va, sl, dev, ew, chunk_size=cs_eval)
    ndl = _ld._eval_needle(adp, va, tok, sl, dev, nw, seed, adp.cfg.k_train, dt=adp.cfg.dt_train)  # type: ignore[arg-type]
    dia = _ld._eval_diabla(adp, diabla, tok, tb, sl, dev, dn)  # type: ignore[arg-type]
    w8 = _uvm._eval_w8a8(m, va, tb, sl, dev, ww)  # type: ignore[arg-type]
    inf = _probe_inference_all(m, va, dev, ctxs, ng)
    gens = _ld._eval_gens(adp, tok, dev, gt)  # type: ignore[arg-type]
    bw_diag = (
        _bw_prose_diagnostics(m, va, sl, dev)
        if isinstance(
            m, (_bw.BWVMFCRPLoopedLM, _bwc.BWVMFChunkLM, _kgdn.KleinGDNLM, _mkgdn.MetaKleinGDNLM)
        )
        else None
    )
    n_p = sum(p.numel() for p in m.parameters())
    del m, adp
    gc.collect()
    if cu:
        torch.cuda.empty_cache()
    tps = float(toks) / max(train_s, 1e-6)
    rr_obj = fw["repeat_rare"]
    assert isinstance(rr_obj, dict)
    meta_str = (
        f" p={last_meta_met['p_mean']:.3f} comp={last_meta_met['compression_ratio']:.2f}x"
        if last_meta_met is not None
        else ""
    )
    print(
        f"  [{arm}] p={n_p:,} st={step} {tps / 1000:.1f}Kt/s bpc={fw['val_bpc_raw']} "
        f"rep_gain={rr_obj['repeat_gain_bpc']} ndl_tf={ndl['delta_bits_sum_tf_q1']} "
        f"dia={dia['noisy_bpc']} w8={w8['w8a8_delta_bpb']} vram={vr:.0f}MB xg={xg}{meta_str}",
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
        "meta_train_metrics": last_meta_met,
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
        ("--chunk-size", 64),
        ("--prec-update-every", 1),
        ("--max-tokens", 0),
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
    chunk_parallel_parity: dict[str, object] | None = None
    klein_gdn_parity: dict[str, object] | None = None
    meta_klein_gdn_parity: dict[str, object] | None = None
    if cu and any(a in ("A6_bw_vmf_8l", "A7_bw_vmf_conv_8l") for a in sel):
        chunk_parity = _check_chunked_triton_parity_cuda(dev, args.chunk_size)
    if cu and "A8_bw_vmf_chunk_8l" in sel:
        chunk_parallel_parity = _check_chunk_parallel_parity_cuda(
            dev, args.chunk_size, args.prec_update_every
        )
    if cu and "G1_klein_gdn_8l" in sel:
        klein_gdn_parity = _check_klein_gdn_fla_parity_cuda(
            dev, args.chunk_size, vgb, args.micro_batch_size, args.seq_len
        )
    if cu and "M1_meta_klein_gdn" in sel:
        meta_klein_gdn_parity = _check_meta_klein_gdn_fla_varlen_parity_cuda(dev, args.chunk_size)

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
        mbs_arm = min(mbs, max(1, eff // sl))
        if (
            arm in ("A8_bw_vmf_chunk_8l", "G1_klein_gdn_8l", "M1_meta_klein_gdn")
            and cu
            and vgb < 45.0
        ):
            mbs_arm = min(mbs_arm, 8)
        if sl >= 16384 and cu and vgb < 45.0:
            mbs_arm = min(mbs_arm, 2)
        res[arm] = _train_and_eval_arm(
            arm,
            data,
            tr_dev,
            ar,
            sl,
            float(args.wall_s),
            eff,
            mbs_arm,
            dev,
            args.seed,
            args.smoke_cpu,
            args.chunk_size,
            args.prec_update_every,
            args.max_tokens,
        )
        rep = {
            "experiment_id": "BW_VMF_CRP_VS_GPT_UNIFIED_PROSE_4K_N2_GPU",
            "meta": {
                "gpu_name": gpu,
                "vram_total_gb": vgb,
                "torch_version": torch.__version__,
                "triton_available": TRITON_AVAILABLE,
                "fla_available": FLA_AVAILABLE,
                "bw_triton_available": _bwk.TRITON_AVAILABLE,
                "bw_cuda_ext_available": _bwk.CUDA_EXT_AVAILABLE,
                "bw_cuda_ext_loaded": _bwk.is_cuda_ext_loaded(),
                "bw_cuda_ext_error": _bwk.get_cuda_ext_error(),
                "chunked_triton_parity": chunk_parity,
                "chunk_parallel_parity": chunk_parallel_parity,
                "klein_gdn_parity": klein_gdn_parity,
                "meta_klein_gdn_parity": meta_klein_gdn_parity,
                "smoke_cpu": args.smoke_cpu,
                "seed": args.seed,
                "seq_len": sl,
                "chunk_size": args.chunk_size,
                "prec_update_every": args.prec_update_every,
                "max_tokens": int(args.max_tokens),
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
