"""Banc GPU `N2` prose longue `T=4096` : `BW-vMF-CRP` chunké `O(1)` vs `ModdedNanoGPT` & `UnifiedODLM`."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from collections.abc import Sequence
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
from oracle import macro_first_v3 as _mfv3
from oracle import meta_klein_gdn as _mkgdn
from oracle import meta_klein_v4 as _mkv4
from oracle import sl2c_spinor as _sl2c
from oracle import unified_od_lm as _uod
from oracle.bench_n2_unified import _seed_all, _sync
from oracle.data_cleanup import FastCurriculumBPE
from oracle.exact_copy_sam import (
    ExactSAMDecoder,
    _fixed_share_switch_2_ref,
    decoupled_omega_loss,
    exact_sam_batch_q,
    exact_sam_full_dists_batch,
    fixed_share_switch_2,
    fixed_share_switch_step,
    fixed_share_update_weights,
    get_cpp_sam_error,
    is_cpp_sam_loaded,
    kl_project_anti_repeat,
    kl_project_anti_repeat_batch,
    z_algo_cycle_tokens,
)
from oracle.fast_optim import _MuonBucket, clip_grad_norm_fast
from oracle.householder_wy import FLA_AVAILABLE, TRITON_AVAILABLE
from oracle.looped_spinor_wy import (
    compute_sqnr_db,
    quantize_act_a8_symmetric,
    quantize_weight_w8_per_channel,
)

PROSE_BW_ARMS: tuple[str, ...] = (
    "A0_modded_gpt_sota",
    "A2_unified_gk_8l",
    "A6_bw_vmf_8l",
    "A7_bw_vmf_conv_8l",
    "A8_bw_vmf_chunk_8l",
    "G1_klein_gdn_8l",
    "M1_meta_klein_gdn",
    "M2_meta_klein_v2_copy",
    "M3_meta_klein_v3_macro",
    "M4_meta_klein_v4",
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
        self.is_mkv4 = isinstance(m, _mkv4.MetaKleinV4LM)
        self.is_gk = isinstance(m, _uod.UnifiedODLM)
        self.mode = (
            "gk"
            if (self.is_gk or self.is_bw or self.is_kgdn or self.is_mkgdn or self.is_mkv4)
            else "euler"
        )
        if self.is_gpt:
            self.cfg = _CompatCfg(1, 1.0)
        elif isinstance(m, _mkv4.MetaKleinV4LM):
            self.cfg = _CompatCfg(m.cfg.r_steps, 1.0)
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
        if isinstance(self.m, _mkv4.MetaKleinV4LM):
            r_use = (
                int(n_loops)
                if (n_loops is not None and int(n_loops) in (1, 2))
                else self.m.cfg.r_steps
            )
            return self.m.forward(x, r_steps=r_use)
        if isinstance(self.m, _mkgdn.MetaKleinGDNLM) and self.m.cfg.use_looped_macro_v3:
            r_use = int(n_loops) if (n_loops is not None and int(n_loops) >= 2) else 2
            out_v3 = self.m.forward_looped_v3(x, r_steps=r_use, adaptive_stop=False)
            lg = out_v3["logits"]
            assert isinstance(lg, Tensor)
            return lg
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
        if isinstance(self.m, _mkv4.MetaKleinV4LM):
            r_use = (
                int(n_loops)
                if (n_loops is not None and int(n_loops) in (1, 2))
                else self.m.cfg.r_steps
            )
            out_v4 = self.m.forward_with_aux(x, r_steps=r_use)
            h_v4 = out_v4.x_dec.reshape(int(x.shape[0]), int(x.shape[1]), self.m.cfg.d_model)
            return out_v4.logits, h_v4, _mkv4.max_sphere_norm_drift(out_v4.x_dec)
        if isinstance(self.m, _mkgdn.MetaKleinGDNLM) and self.m.cfg.use_looped_macro_v3:
            r_use = int(n_loops) if (n_loops is not None and int(n_loops) >= 2) else 2
            out_v3 = self.m.forward_looped_v3(x, r_steps=r_use, adaptive_stop=False)
            lg = out_v3["logits"]
            h = out_v3["hidden"]
            st_dec_in = out_v3["st_dec_in"]
            assert (
                isinstance(lg, Tensor) and isinstance(h, Tensor) and isinstance(st_dec_in, Tensor)
            )
            return lg, h, _kgdn.max_sphere_norm_drift(st_dec_in)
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
        if isinstance(self.m, _mkv4.MetaKleinV4LM):
            return self.m.init_decode_states(bsz, dev, dtype, r_steps=self.m.cfg.r_steps)
        if isinstance(self.m, _mkgdn.MetaKleinGDNLM) and self.m.cfg.use_looped_macro_v3:
            return self.m.init_looped_decode_states_v3(bsz, dev, dtype, r_eff=2)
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
        if isinstance(self.m, _mkv4.MetaKleinV4LM) and isinstance(st, _mkv4.MetaV4DecodeState):
            tok_1d = tok.reshape(-1)
            lg_t, h_t, next_st = self.m.step_decode(tok_1d, st, r_steps=self.m.cfg.r_steps)
            return lg_t, h_t.reshape(int(tok_1d.shape[0]), self.m.cfg.d_model), next_st
        if isinstance(self.m, _mkgdn.MetaKleinGDNLM) and isinstance(st, _mkgdn.LoopedDecodeStateV3):
            return self.m.step_decode_looped_v3(tok, st)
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

    def __init__(self, m: _mkgdn.MetaKleinGDNLM, *, return_enc: bool = False) -> None:
        super().__init__()
        self.m = m
        self.return_enc = return_enc

    def forward(
        self, ids: Tensor
    ) -> (
        tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
        | tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
    ):
        if self.return_enc:
            h, aux, st_enc = self.m.forward_prose_with_enc(ids)
            return h, aux.p_t, aux.log_p, aux.log_1mp, aux.z_t, aux.b_hat, st_enc
        h, aux = self.m(ids, return_hidden=True, return_aux=True)
        return h, aux.p_t, aux.log_p, aux.log_1mp, aux.z_t, aux.b_hat


class _MetaV3ProseHiddenTrunk(nn.Module):
    """Tronc compilable pour `MetaKleinGDNLM v3` (`R` tiré hors graphe)."""

    def __init__(self, m: _mkgdn.MetaKleinGDNLM) -> None:
        super().__init__()
        self.m = m

    def forward(
        self, ids: Tensor, r_steps: int = 1
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        h, aux, jepa_loss, jepa_pairs = self.m.forward_prose_v3_trunk(ids, r_steps=r_steps)
        return h, aux.p_t, aux.log_p, aux.log_1mp, aux.z_t, aux.b_hat, jepa_loss, jepa_pairs


class _MetaV4ProseHiddenTrunk(nn.Module):
    """Tronc compilable pour `MetaKleinV4LM` (`R` tiré hors graphe, `xg = 0`)."""

    def __init__(self, m: _mkv4.MetaKleinV4LM) -> None:
        super().__init__()
        self.m = m

    def forward(self, ids: Tensor, r_steps: int = 1) -> tuple[Tensor, Tensor, Tensor]:
        return self.m.forward_hidden(ids, r_steps=r_steps)


@dataclass(frozen=True)
class _MetaV2CopyDecodeState:
    """État incrémental `M2`/`M3`/`M4` : état cœur + `ExactSAMDecoder` + Switch Bayésien."""

    inner: _mkgdn.MetaDecodeState | _mkgdn.LoopedDecodeStateV3 | _mkv4.MetaV4DecodeState
    sams: tuple[ExactSAMDecoder, ...]
    alpha: Tensor  # [B, 2]
    step_1idx: int
    histories: tuple[tuple[int, ...], ...]
    last_expert_probs: tuple[Tensor, Tensor] | None


class _MetaV2CopyEvalAdapter(nn.Module):
    """Adaptateur d'évaluation `M2`/`M3`/`M4` combinant `p_t`, `ExactSAM` et Fixed-Share.

    Retourne `log r_t` exact (`[B, T, V]`) en forward séquentiel causal et applique
    `z_algo_cycle_tokens` (`W=128`) + `kl_project_anti_repeat` lors de `step_decode`.
    """

    def __init__(
        self, m: _mkgdn.MetaKleinGDNLM | _mkv4.MetaKleinV4LM, *, apply_anti_repeat: bool = True
    ) -> None:
        super().__init__()
        self.m = m
        self.apply_anti_repeat = apply_anti_repeat
        self.mode = "gk"
        k_train = m.cfg.r_steps if isinstance(m, _mkv4.MetaKleinV4LM) else m.cfg.k_train
        self.cfg = _CompatCfg(k_train, 1.0)

    def _mix_log_r(self, logits: Tensor, x: Tensor) -> Tensor:
        bsz, seq_len = int(x.shape[0]), int(x.shape[1])
        log_p = F.log_softmax(logits.float(), dim=-1)
        p_all = torch.exp(log_p)
        q_all = exact_sam_full_dists_batch(
            x,
            self.m.vocab_size,
            device=logits.device,
            dtype=torch.float32,
            use_cpp=True,
        )
        if seq_len <= 1:
            alpha_q = torch.full((bsz, seq_len), 0.5, device=logits.device, dtype=torch.float32)
        else:
            y_obs = (
                x[:, 1:].to(device=logits.device, dtype=torch.long).clamp(0, self.m.vocab_size - 1)
            )
            p_y = p_all[:, :-1, :].gather(-1, y_obs.unsqueeze(-1)).squeeze(-1)
            q_y = q_all[:, :-1, :].gather(-1, y_obs.unsqueeze(-1)).squeeze(-1)
            lp_pad = torch.log(torch.cat((p_y, p_y[:, -1:]), dim=1).clamp_min(1e-30))
            lq_pad = torch.log(torch.cat((q_y, q_y[:, -1:]), dim=1).clamp_min(1e-30))
            _, alpha_q, _ = fixed_share_switch_2(lp_pad, lq_pad, use_triton=logits.is_cuda)
        r_all = (1.0 - alpha_q).unsqueeze(-1) * p_all + alpha_q.unsqueeze(-1) * q_all
        return torch.log(r_all.clamp_min(1e-30))

    def forward(self, x: Tensor, *, n_loops: int | None = None, dt: float | None = None) -> Tensor:
        if isinstance(self.m, _mkv4.MetaKleinV4LM):
            r_use = (
                int(n_loops)
                if (n_loops is not None and int(n_loops) in (1, 2))
                else self.m.cfg.r_steps
            )
            logits = self.m.forward(x, r_steps=r_use)
            return self._mix_log_r(logits, x)
        if self.m.cfg.use_looped_macro_v3:
            r_use = int(n_loops) if (n_loops is not None and int(n_loops) >= 2) else 2
            out_v3 = self.m.forward_looped_v3(x, r_steps=r_use, adaptive_stop=False)
            lg_v3 = out_v3["logits"]
            assert isinstance(lg_v3, Tensor)
            logits = lg_v3
        else:
            logits = self.m.forward_prose(x, n_loops=n_loops, dt=dt)
        return self._mix_log_r(logits, x)

    def forward_logits_hidden_drift(
        self, x: Tensor, *, n_loops: int | None = None, dt: float | None = None
    ) -> tuple[Tensor, Tensor, float | None]:
        if isinstance(self.m, _mkv4.MetaKleinV4LM):
            r_use = (
                int(n_loops)
                if (n_loops is not None and int(n_loops) in (1, 2))
                else self.m.cfg.r_steps
            )
            out_v4 = self.m.forward_with_aux(x, r_steps=r_use)
            h_v4 = out_v4.x_dec.reshape(int(x.shape[0]), int(x.shape[1]), self.m.cfg.d_model)
            return (
                self._mix_log_r(out_v4.logits, x),
                h_v4,
                _mkv4.max_sphere_norm_drift(out_v4.x_dec),
            )
        if self.m.cfg.use_looped_macro_v3:
            r_use = int(n_loops) if (n_loops is not None and int(n_loops) >= 2) else 2
            out_v3 = self.m.forward_looped_v3(x, r_steps=r_use, adaptive_stop=False)
            logits = out_v3["logits"]
            h = out_v3["hidden"]
            st_dec_in = out_v3["st_dec_in"]
            assert (
                isinstance(logits, Tensor)
                and isinstance(h, Tensor)
                and isinstance(st_dec_in, Tensor)
            )
            return self._mix_log_r(logits, x), h, _kgdn.max_sphere_norm_drift(st_dec_in)
        logits, h, drift = self.m.forward_logits_hidden_drift(x, n_loops=n_loops, dt=dt)
        return self._mix_log_r(logits, x), h, drift

    def init_decode_states(
        self, bsz: int, dev: torch.device, dtype: torch.dtype
    ) -> _MetaV2CopyDecodeState:
        inner: _mkgdn.MetaDecodeState | _mkgdn.LoopedDecodeStateV3 | _mkv4.MetaV4DecodeState
        if isinstance(self.m, _mkv4.MetaKleinV4LM):
            inner = self.m.init_decode_states(bsz, dev, dtype, r_steps=self.m.cfg.r_steps)
        elif self.m.cfg.use_looped_macro_v3:
            inner = self.m.init_looped_decode_states_v3(bsz, dev, dtype, r_eff=2)
        else:
            inner = self.m.init_decode_states(bsz, dev, dtype)
        sams = tuple(ExactSAMDecoder(self.m.vocab_size) for _ in range(bsz))
        alpha = torch.full((bsz, 2), 0.5, device=dev, dtype=torch.float32)
        histories = tuple(() for _ in range(bsz))
        return _MetaV2CopyDecodeState(
            inner=inner,
            sams=sams,
            alpha=alpha,
            step_1idx=1,
            histories=histories,
            last_expert_probs=None,
        )

    @torch.no_grad()
    def step_decode(
        self,
        tok: Tensor,
        st: _MetaV2CopyDecodeState,
        *,
        clone_sam: bool = True,
    ) -> tuple[Tensor, Tensor, _MetaV2CopyDecodeState]:
        tok_1d = tok.reshape(-1)
        bsz = int(tok_1d.numel())
        alpha_cur = st.alpha
        step_cur = st.step_1idx
        if st.last_expert_probs is not None:
            p_prev, q_prev = st.last_expert_probs
            idx_y = tok_1d.to(device=p_prev.device, dtype=torch.long).clamp(
                0, self.m.vocab_size - 1
            )
            p_at_y = p_prev.gather(-1, idx_y.unsqueeze(-1)).squeeze(-1)
            q_at_y = q_prev.gather(-1, idx_y.unsqueeze(-1)).squeeze(-1)
            alpha_cur = fixed_share_update_weights(
                torch.stack((p_at_y, q_at_y), dim=-1), alpha_cur, step_cur
            )
            step_cur += 1

        inner_next: _mkgdn.MetaDecodeState | _mkgdn.LoopedDecodeStateV3 | _mkv4.MetaV4DecodeState
        if isinstance(self.m, _mkv4.MetaKleinV4LM) and isinstance(
            st.inner, _mkv4.MetaV4DecodeState
        ):
            logits_t, h_raw, inner_next = self.m.step_decode(
                tok_1d, st.inner, r_steps=self.m.cfg.r_steps
            )
            h_t = h_raw.reshape(bsz, self.m.cfg.d_model)
        elif isinstance(self.m, _mkgdn.MetaKleinGDNLM) and isinstance(
            st.inner, _mkgdn.LoopedDecodeStateV3
        ):
            logits_t, h_t, inner_next = self.m.step_decode_looped_v3(tok, st.inner)
        else:
            assert isinstance(self.m, _mkgdn.MetaKleinGDNLM)
            assert isinstance(st.inner, _mkgdn.MetaDecodeState)
            logits_t, h_t, inner_next = self.m.step_decode(tok, st.inner)
        logits_2d = logits_t[:, 0, :] if logits_t.ndim == 3 else logits_t
        tok_list = [int(t) for t in tok_1d.tolist()]
        new_sams: list[ExactSAMDecoder] = []
        new_hists: list[tuple[int, ...]] = []
        q_rows: list[Tensor] = []
        for b in range(bsz):
            sam_b = st.sams[b].clone() if clone_sam else st.sams[b]
            t_id = tok_list[b]
            if 0 <= t_id < self.m.vocab_size:
                sam_b.extend(t_id)
            new_sams.append(sam_b)
            new_hists.append((*st.histories[b][-255:], t_id))
            q_rows.append(sam_b.query_dist_tensor(logits_2d.device, torch.float32))

        p_t = F.softmax(logits_2d.float(), dim=-1)
        q_t = torch.stack(q_rows, dim=0)
        r_t, alpha_cur = fixed_share_switch_step((p_t, q_t), alpha_cur, step_cur)
        if self.apply_anti_repeat:
            proj_rows = [
                kl_project_anti_repeat(r_t[b], z_algo_cycle_tokens(new_hists[b], window=128))
                for b in range(bsz)
            ]
            r_out = torch.stack(proj_rows, dim=0)
        else:
            r_out = r_t
        log_r_out = torch.log(r_out.clamp_min(1e-30))
        if logits_t.ndim == 3:
            log_r_out = log_r_out.unsqueeze(1)
        next_st = _MetaV2CopyDecodeState(
            inner=inner_next,
            sams=tuple(new_sams),
            alpha=alpha_cur,
            step_1idx=step_cur,
            histories=tuple(new_hists),
            last_expert_probs=(p_t, q_t),
        )
        return log_r_out, h_t, next_st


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


def _v4_chunked_ce_per_token(m: _mkv4.MetaKleinV4LM, x_dec: Tensor, tgt: Tensor) -> Tensor:
    """Calcule `ell [B, T]` exact de la tête sphérique `MetaKleinV4LM` sans matérialiser `[B, T, V]`."""
    bsz, seq_len = int(x_dec.shape[0]), int(x_dec.shape[1])
    x_flat = x_dec.float().reshape(bsz, seq_len, m.cfg.d_model) / math.sqrt(float(m.cfg.n_heads))
    w_unit = F.normalize(m.head.weight.float(), p=2.0, dim=-1, eps=1e-6)
    kappa_out = F.softplus(m.raw_kappa_out.float()) + 1e-2
    hw = kappa_out * w_unit
    if x_dec.is_cuda and torch.is_autocast_enabled("cuda"):
        return _chunked_ce_per_token(x_flat.to(torch.bfloat16), hw.to(torch.bfloat16), tgt)
    return _chunked_ce_per_token(x_flat, hw, tgt)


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
            ".w_beta.weight",
            ".w_beta.bias",
            ".w_gate.weight",
            ".w_gate.bias",
            ".w_rg",
            ".b_rg",
            ".raw_gamma",
            ".raw_kappa_route",
            ".raw_kappa_attn",
            ".raw_kappa",
            ".raw_kappa_jepa",
            ".raw_kappa_out",
            ".b0",
            ".b0_cross",
            ".lam_0",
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
    if arm in ("M1_meta_klein_gdn", "M2_meta_klein_v2_copy", "M3_meta_klein_v3_macro"):
        use_jepa = arm == "M2_meta_klein_v2_copy"
        use_v3 = arm == "M3_meta_klein_v3_macro"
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
                use_macro_jepa=use_jepa,
                use_looped_macro_v3=use_v3,
            )
        elif use_v3:
            cfg_m = _mkgdn.MetaKleinGDNConfig.prose_35m_v3(
                vocab_size=vocab_size, use_fla=use_triton
            )
        elif use_jepa:
            cfg_m = _mkgdn.MetaKleinGDNConfig.prose_35m_v2(
                vocab_size=vocab_size, use_fla=use_triton
            )
        else:
            cfg_m = _mkgdn.MetaKleinGDNConfig.prose_35m(vocab_size=vocab_size, use_fla=use_triton)
        return _mkgdn.MetaKleinGDNLM(cfg_m)
    if arm == "M4_meta_klein_v4":
        if smoke:
            cfg_v4 = _mkv4.MetaKleinV4Config(
                vocab_size=vocab_size,
                d_model=128,
                n_heads=4,
                l_enc=1,
                l_macro=2,
                l_dec=1,
                d_ff=256,
                chunk_size=16,
                n_slots=16,
                use_triton=use_triton,
            )
        else:
            cfg_v4 = _mkv4.MetaKleinV4Config.prose_35m(vocab_size=vocab_size)
        return _mkv4.MetaKleinV4LM(cfg_v4)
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

        # Sonde M2 preflight : ExactSAM C++ chargé, Triton Fixed-Share vs fp64, JEPA bf16, KL CUDA
        if not is_cpp_sam_loaded():
            raise RuntimeError(
                f"ExactSAM C++ non chargé sur CUDA (fail-fast) : {get_cpp_sam_error()}"
            )
        assert is_cpp_sam_loaded()

        lp_fs = torch.randn((4, 64), device=dev, dtype=torch.float32) * 3.0 - 2.0
        lq_fs = torch.randn((4, 64), device=dev, dtype=torch.float32) * 3.0 - 2.0
        lr_t, aq_t, gn_t = fixed_share_switch_2(lp_fs, lq_fs, use_triton=True)
        lr_r, aq_r, gn_r = _fixed_share_switch_2_ref(lp_fs, lq_fs)
        fs_err = max(
            float((lr_t - lr_r).abs().max().item()),
            float((aq_t - aq_r).abs().max().item()),
            float((gn_t - gn_r).abs().max().item()),
        )
        if fs_err >= 1e-5:
            raise RuntimeError(f"Échec parité Triton fixed_share_switch_2 sans mask : {fs_err:.3e}")

        mask_fs = torch.ones((4, 64), device=dev, dtype=torch.bool)
        mask_fs[:, :7] = False
        mask_fs[:, 20:25] = False
        lr_tm, aq_tm, gn_tm = fixed_share_switch_2(lp_fs, lq_fs, mask=mask_fs, use_triton=True)
        lr_rm, aq_rm, gn_rm = _fixed_share_switch_2_ref(lp_fs, lq_fs, mask=mask_fs)
        fs_mask_err = max(
            float((lr_tm - lr_rm).abs().max().item()),
            float((aq_tm - aq_rm).abs().max().item()),
            float((gn_tm - gn_rm).abs().max().item()),
        )
        if fs_mask_err >= 1e-5:
            raise RuntimeError(
                f"Échec parité Triton fixed_share_switch_2 avec mask : {fs_mask_err:.3e}"
            )

        lp_inf = lp_fs.clone()
        lq_inf = lq_fs.clone()
        lp_inf[:, 10] = float("-inf")
        lq_inf[:, 10] = float("-inf")
        lr_inf, aq_inf, gn_inf = fixed_share_switch_2(lp_inf, lq_inf, use_triton=True)
        if not (
            bool(torch.isfinite(lr_inf).all().item())
            and bool(torch.isfinite(aq_inf).all().item())
            and bool(torch.isfinite(gn_inf).all().item())
        ):
            raise RuntimeError("NaN/Inf détecté dans fixed_share_switch_2 Triton sur entrée -inf")

        m_jepa = build_prose_arm(
            "M2_meta_klein_v2_copy", vocab_size=64, smoke=True, use_triton=True, chunk_size=16
        ).to(dev)
        assert isinstance(m_jepa, _mkgdn.MetaKleinGDNLM) and m_jepa.w_pred is not None
        z_jepa = torch.zeros((2, 24), device=dev)
        z_jepa[:, [3, 8, 14, 20]] = 1.0
        m_jepa.zero_grad(set_to_none=True)
        with torch.amp.autocast(dev.type, torch.bfloat16, enabled=True):
            _, aux_j, st_enc_j = m_jepa.forward_prose_with_enc(ids_p, force_z=z_jepa)
            loss_j, _ = m_jepa.compute_macro_jepa_loss(st_enc_j, aux_j.z_t, aux_j.log_p)
        torch.autograd.backward(loss_j)
        if not bool(torch.isfinite(loss_j).all().item()):
            raise RuntimeError("loss_jepa non finie en preflight M2")
        if m_jepa.w_pred.weight.grad is None or not bool(
            torch.isfinite(m_jepa.w_pred.weight.grad).all().item()
        ):
            raise RuntimeError("Gradient w_pred manquant ou non fini en preflight M2")
        for r_name, r_param in m_jepa.router.named_parameters():
            if r_param.grad is not None and float(r_param.grad.abs().max().item()) != 0.0:
                raise RuntimeError(
                    f"Fuite gradient routeur depuis compute_macro_jepa_loss : {r_name}"
                )
        del m_jepa

        g_cu = F.softmax(torch.randn((2, 128), device=dev), dim=-1)
        g_cu[0, 3] = 5.0
        g_cu = g_cu / g_cu.sum(dim=-1, keepdim=True)
        g_kl = kl_project_anti_repeat(g_cu, {3, 7})
        kl_sum_err = float((g_kl.sum(dim=-1) - 1.0).abs().max().item())
        kl_forb_max = float(g_kl[:, [3, 7]].sum(dim=-1).max().item())
        if kl_sum_err >= 1e-5 or kl_forb_max > 0.5 + 1e-6:
            raise RuntimeError(
                f"Échec kl_project_anti_repeat CUDA : sum_err={kl_sum_err:.3e}, forb={kl_forb_max:.4f}"
            )
        forb_m = torch.zeros((2, 128), device=dev, dtype=torch.bool)
        forb_m[:, [3, 7]] = True
        g_kl_b = kl_project_anti_repeat_batch(g_cu, forb_m)
        if float((g_kl_b - g_kl).abs().max().item()) >= 1e-5:
            raise RuntimeError(
                "Divergence kl_project_anti_repeat_batch vs kl_project_anti_repeat CUDA"
            )

        report: dict[str, object] = {
            "fla_available": _kgdn.FLA_AVAILABLE,
            "cpp_sam_loaded": True,
            "triton_fs_max_err": round(fs_err, 8),
            "triton_fs_mask_max_err": round(fs_mask_err, 8),
            "kl_cuda_forb_max": round(kl_forb_max, 6),
            "cases": case_reports,
        }
        print(f"[meta_klein_gdn_fla_varlen_parity] {report}", flush=True)
        return report
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _check_meta_klein_v4_parity_cuda(
    dev: torch.device,
    chunk_size: int,
) -> dict[str, object]:
    """Vérifie en preflight CUDA `MonoidScanFn` Triton vs PyTorch (`fwd+bwd`) et `chunk == step`."""
    if not _mkv4.TRITON_AVAILABLE:
        raise RuntimeError("Triton requis pour MonoidScanFn de M4_meta_klein_v4 sur CUDA")
    if not is_cpp_sam_loaded():
        raise RuntimeError(f"ExactSAM C++ non chargé sur CUDA (fail-fast) : {get_cpp_sam_error()}")
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(2041)
        bsz, n_h, n_c, n_slots, d_st = 2, 4, 8, 16, 129
        a0 = torch.sigmoid(torch.randn((bsz, n_h, n_c, n_slots), device=dev, dtype=torch.float32))
        b0 = torch.randn((bsz, n_h, n_c, n_slots, d_st), device=dev, dtype=torch.float32)

        ar, br = a0.detach().clone().requires_grad_(True), b0.detach().clone().requires_grad_(True)
        at, bt = a0.detach().clone().requires_grad_(True), b0.detach().clone().requires_grad_(True)

        # Référence PyTorch pure sur CPU-équivalent (hors noyau Triton)
        s_list: list[Tensor] = []
        acc = br[:, :, 0]
        s_list.append(acc)
        for c in range(1, n_c):
            acc = ar[:, :, c].unsqueeze(-1) * acc + br[:, :, c]
            s_list.append(acc)
        sr = torch.stack(s_list, dim=2)
        st = _mkv4.monoid_scan(at, bt)

        scan_fwd_err = float((sr - st).abs().max().item())
        gs = torch.randn_like(sr)
        torch.autograd.backward((sr * gs).sum())
        torch.autograd.backward((st * gs).sum())
        assert ar.grad is not None and at.grad is not None
        assert br.grad is not None and bt.grad is not None
        scan_bwd_a_err = float((ar.grad - at.grad).abs().max().item())
        scan_bwd_b_err = float((br.grad - bt.grad).abs().max().item())
        if max(scan_fwd_err, scan_bwd_a_err, scan_bwd_b_err) >= 1e-4:
            raise RuntimeError(
                f"Échec parité MonoidScanFn Triton vs PyTorch CUDA : "
                f"fwd={scan_fwd_err:.3e}, ga={scan_bwd_a_err:.3e}, gb={scan_bwd_b_err:.3e}"
            )

        # Preflight rapide (< 1 s) : `fused_vmf_chunk_write_prep` + `flash_vmf_monoid_read`
        from oracle.vmf_monoid_flash_triton import (
            flash_vmf_monoid_read,
            fused_vmf_chunk_write_prep,
        )

        bsz_fl, n_h_fl, n_c_fl, dim_fl = 1, 2, 4, 64
        la0 = -torch.rand((bsz_fl, n_h_fl, n_c_fl, dim_fl, dim_fl), device=dev) * 0.2
        w0 = torch.rand((bsz_fl, n_h_fl, n_c_fl, dim_fl, dim_fl), device=dev) * 0.2
        la_r, w_r = (
            la0.detach().clone().requires_grad_(True),
            w0.detach().clone().requires_grad_(True),
        )
        la_t, w_t = (
            la0.detach().clone().requires_grad_(True),
            w0.detach().clone().requires_grad_(True),
        )
        lp_r, at_r, wd_r = fused_vmf_chunk_write_prep(la_r, w_r, use_triton=False)
        lp_t, at_t, wd_t = fused_vmf_chunk_write_prep(la_t, w_t, use_triton=True)
        prep_fwd_err = max(
            float((lp_t - lp_r).abs().max().item()),
            float((at_t - at_r).abs().max().item()),
            float((wd_t - wd_r).abs().max().item()),
        )
        g_lp = torch.randn_like(lp_r) / math.sqrt(float(lp_r.numel()))
        g_at = torch.randn_like(at_r) / math.sqrt(float(at_r.numel()))
        g_wd = torch.randn_like(wd_r) / math.sqrt(float(wd_r.numel()))
        torch.autograd.backward((lp_r * g_lp).sum() + (at_r * g_at).sum() + (wd_r * g_wd).sum())
        torch.autograd.backward((lp_t * g_lp).sum() + (at_t * g_at).sum() + (wd_t * g_wd).sum())
        assert la_r.grad is not None and la_t.grad is not None
        assert w_r.grad is not None and w_t.grad is not None
        prep_bwd_err = max(
            float((la_t.grad - la_r.grad).abs().max().item()),
            float((w_t.grad - w_r.grad).abs().max().item()),
        )
        if prep_fwd_err >= 1e-4 or prep_bwd_err >= 5e-4:
            raise RuntimeError(
                f"Échec parité fused_vmf_chunk_write_prep Triton vs PyTorch CUDA : "
                f"fwd={prep_fwd_err:.3e}, bwd={prep_bwd_err:.3e}"
            )

        n_cm_fl = n_c_fl - 2
        q_fl0 = F.normalize(
            torch.randn((bsz_fl, n_h_fl, n_c_fl, dim_fl, dim_fl), device=dev), dim=-1
        )
        k_fl0 = F.normalize(
            torch.randn((bsz_fl, n_h_fl, n_c_fl, dim_fl, dim_fl), device=dev), dim=-1
        )
        v_fl0 = F.normalize(
            torch.randn((bsz_fl, n_h_fl, n_c_fl, dim_fl, dim_fl), device=dev), dim=-1
        )
        mu_fl0 = F.normalize(
            torch.randn((bsz_fl, n_h_fl, n_cm_fl, dim_fl, dim_fl), device=dev), dim=-1
        )
        vb_fl0 = torch.randn((bsz_fl, n_h_fl, n_cm_fl, dim_fl, dim_fl), device=dev) * 0.5
        lkn_fl0 = torch.randn((bsz_fl, n_h_fl, n_cm_fl, dim_fl), device=dev) * 0.7 - 0.5
        val_fl0 = torch.rand((bsz_fl, n_h_fl, n_cm_fl, dim_fl), device=dev) > 0.25
        lpref_fl0 = torch.cumsum(la0, dim=3)
        gam_fl0 = 0.02 + 0.3 * torch.rand((n_h_fl,), device=dev)
        kap_fl0 = 2.0 + 6.0 * torch.rand((n_h_fl,), device=dev)
        b0_fl0 = torch.randn((n_h_fl,), device=dev) * 0.5
        fl_base = (
            q_fl0,
            k_fl0,
            v_fl0,
            mu_fl0,
            vb_fl0,
            lkn_fl0,
            val_fl0,
            lpref_fl0,
            gam_fl0,
            kap_fl0,
            b0_fl0,
        )
        diff_idx_fl = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10)
        fl_r = [t.detach().clone().requires_grad_(i in diff_idx_fl) for i, t in enumerate(fl_base)]
        fl_t = [t.detach().clone().requires_grad_(i in diff_idx_fl) for i, t in enumerate(fl_base)]
        y_fl_r = flash_vmf_monoid_read(*fl_r, use_triton=False, use_bf16_dot=False)
        y_fl_t = flash_vmf_monoid_read(*fl_t, use_triton=True, use_bf16_dot=False)
        flash_fwd_err = float((y_fl_t - y_fl_r).abs().max().item())
        gy_fl = torch.randn_like(y_fl_r) / math.sqrt(float(y_fl_r.numel()))
        torch.autograd.backward((y_fl_r * gy_fl).sum())
        torch.autograd.backward((y_fl_t * gy_fl).sum())
        flash_bwd_err = 0.0
        for idx_fl in diff_idx_fl:
            gr_i, gt_i = fl_r[idx_fl].grad, fl_t[idx_fl].grad
            assert gr_i is not None and gt_i is not None
            flash_bwd_err = max(flash_bwd_err, float((gt_i - gr_i).abs().max().item()))
        if flash_fwd_err >= 1e-4 or flash_bwd_err >= 5e-4:
            raise RuntimeError(
                f"Échec parité flash_vmf_monoid_read Triton vs PyTorch CUDA : "
                f"fwd={flash_fwd_err:.3e}, bwd={flash_bwd_err:.3e}"
            )

        # Parité chunk == step CUDA pour r_steps in (1, 2) + platitude O(1)
        c_test = min(32, max(16, int(chunk_size)))
        t_test = 2 * c_test + 5
        chunk_step_lg_err: dict[str, float] = {}
        chunk_step_h_err: dict[str, float] = {}
        max_kraft = 0.0
        nbytes_o1 = 0
        for r_st in (1, 2):
            cfg_p = _mkv4.MetaKleinV4Config(
                vocab_size=64,
                d_model=128,
                n_heads=4,
                l_enc=1,
                l_macro=2,
                l_dec=1,
                d_ff=256,
                chunk_size=c_test,
                n_slots=16,
                r_steps=r_st,
                use_triton=True,
            )
            mp = _mkv4.MetaKleinV4LM(cfg_p).to(dev)
            mp.eval()
            ids_p = torch.randint(0, 64, (2, t_test), device=dev)
            with torch.no_grad():
                out_c = mp.forward_with_aux(ids_p, r_steps=r_st, return_kraft_err=True)
                max_kraft = max(max_kraft, out_c.max_kraft_err)
                dec_st = mp.init_decode_states(2, dev, torch.float32, r_steps=r_st)
                lgs: list[Tensor] = []
                hs: list[Tensor] = []
                for t_i in range(t_test):
                    lg_i, h_i, dec_st = mp.step_decode(ids_p[:, t_i], dec_st, r_steps=r_st)
                    lgs.append(lg_i)
                    hs.append(h_i)
                nb_a = mp.state_nbytes(dec_st)
                for _ in range(c_test):
                    _, _, dec_st = mp.step_decode(
                        torch.randint(0, 64, (2,), device=dev), dec_st, r_steps=r_st
                    )
                nb_b = mp.state_nbytes(dec_st)
                if nb_a != nb_b or nb_a <= 0:
                    raise RuntimeError(f"État M4 non O(1) à r={r_st} : {nb_a} != {nb_b}")
                if r_st == 1:
                    nbytes_o1 = nb_a
            lg_err = float((out_c.logits - torch.stack(lgs, dim=1)).abs().max().item())
            h_err = float((out_c.x_dec - torch.stack(hs, dim=1)).abs().max().item())
            if lg_err >= 1e-4 or h_err >= 1e-4 or max_kraft >= 1e-5:
                raise RuntimeError(
                    f"Échec parité chunk==step M4 CUDA (r={r_st}) : "
                    f"lg={lg_err:.3e}, h={h_err:.3e}, kraft={max_kraft:.3e}"
                )
            chunk_step_lg_err[f"r{r_st}"] = round(lg_err, 7)
            chunk_step_h_err[f"r{r_st}"] = round(h_err, 7)

            # Sonde BF16 autocast fwd+bwd avec ExactSAM
            mp.train()
            mp.zero_grad(set_to_none=True)
            tg_p = torch.randint(0, 64, (2, t_test), device=dev)
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=True):
                loss_p, _ = mp.compute_loss(
                    ids_p, tg_p, use_exact_sam=True, r_steps=r_st, use_cpp_sam=True
                )
            torch.autograd.backward(loss_p)
            if not bool(torch.isfinite(loss_p).all().item()):
                raise RuntimeError(f"Loss BF16 non finie en preflight M4 (r={r_st})")
            for p_name, p_val in mp.named_parameters():
                if p_val.grad is not None and not bool(torch.isfinite(p_val.grad).all().item()):
                    raise RuntimeError(f"Gradient BF16 non fini en preflight M4 : {p_name}")
            del mp

        report: dict[str, object] = {
            "triton_available": _mkv4.TRITON_AVAILABLE,
            "cpp_sam_loaded": True,
            "monoid_scan_fwd_err": round(scan_fwd_err, 8),
            "monoid_scan_bwd_a_err": round(scan_bwd_a_err, 8),
            "monoid_scan_bwd_b_err": round(scan_bwd_b_err, 8),
            "flash_vmf_read_fwd_err": round(flash_fwd_err, 8),
            "flash_vmf_read_bwd_err": round(flash_bwd_err, 8),
            "write_prep_fwd_err": round(prep_fwd_err, 8),
            "write_prep_bwd_err": round(prep_bwd_err, 8),
            "chunk_step_logits_err": chunk_step_lg_err,
            "chunk_step_hidden_err": chunk_step_h_err,
            "max_kraft_err": round(max_kraft, 8),
            "o1_state_nbytes_r1": nbytes_o1,
        }
        print(f"[meta_klein_v4_cuda_parity] {report}", flush=True)
        return report
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@torch.inference_mode()
def _probe_inference_all(
    m: nn.Module,
    va: Tensor,
    dev: torch.device,
    ctxs: tuple[int, ...],
    ng: int,
    *,
    adp_v2: _MetaV2CopyEvalAdapter | None = None,
) -> dict[str, object]:
    """Mesure VRAM & `ms/tok` réels (`B=1`) pour `ModdedNanoGPT`, `UnifiedODLM`, `BW-vMF*`, `KleinGDNLM`, `MetaKleinGDNLM` et `MetaKleinV4LM`."""
    if isinstance(m, (_uod.ModdedNanoGPTCore, _uod.UnifiedODLM)):
        return _uvm._probe_inference(m, va, dev, ctxs, ng)
    assert isinstance(
        m,
        (
            _bw.BWVMFCRPLoopedLM,
            _bwc.BWVMFChunkLM,
            _kgdn.KleinGDNLM,
            _mkgdn.MetaKleinGDNLM,
            _mkv4.MetaKleinV4LM,
        ),
    )
    cu, wt = dev.type == "cuda", m.training
    out: dict[str, object] = {}
    dt_s = torch.bfloat16 if cu else torch.float32
    mode_name = (
        "o1_meta_klein_v4_state"
        if isinstance(m, _mkv4.MetaKleinV4LM)
        else (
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
    )
    m.eval()
    try:
        for tl in ctxs:
            if cu:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            pf = va[:tl].to(dev, torch.long).unsqueeze(0)
            is_mkgdn_v3 = isinstance(m, _mkgdn.MetaKleinGDNLM) and m.cfg.use_looped_macro_v3
            st: object = (
                m.init_looped_decode_states_v3(1, dev, dt_s, r_eff=2)
                if is_mkgdn_v3 and isinstance(m, _mkgdn.MetaKleinGDNLM)
                else m.init_decode_states(1, dev, dt_s)
            )
            prefill_n = (
                min(tl, max(8, m.cfg.chunk_size - 4))
                if isinstance(m, _bwc.BWVMFChunkLM)
                else min(tl, 8)
            )
            for i in range(prefill_n):
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                    if isinstance(m, _mkv4.MetaKleinV4LM):
                        assert isinstance(st, _mkv4.MetaV4DecodeState)
                        _, _, st = m.step_decode(pf[:, i], st)
                    elif is_mkgdn_v3 and isinstance(m, _mkgdn.MetaKleinGDNLM):
                        assert isinstance(st, _mkgdn.LoopedDecodeStateV3)
                        _, _, st = m.step_decode_looped_v3(pf[:, i], st)
                    else:
                        _, _, st = m.step_decode(pf[:, i], st)  # type: ignore[arg-type]
            if isinstance(m, _mkv4.MetaKleinV4LM):
                assert isinstance(st, _mkv4.MetaV4DecodeState)
                sb = m.state_nbytes(st)
            elif isinstance(m, _mkgdn.MetaKleinGDNLM) and isinstance(
                st, _mkgdn.LoopedDecodeStateV3
            ):
                sb = (
                    sum(
                        int(s.m_mat.numel() * s.m_mat.element_size())
                        for s in (*st.enc_states, *st.dec_states)
                    )
                    + sum(
                        int(s.m_mat.numel() * s.m_mat.element_size())
                        for r_states in st.macro_states_by_r
                        for s in r_states
                    )
                    + int(st.prev_h_enc.numel() * st.prev_h_enc.element_size())
                    + int(st.last_delta_m.numel() * st.last_delta_m.element_size())
                    + int(st.last_st_macro.numel() * st.last_st_macro.element_size())
                    + int(st.last_kappa.numel() * st.last_kappa.element_size())
                    + int(st.router_phase.numel() * st.router_phase.element_size())
                )
            elif isinstance(m, _mkgdn.MetaKleinGDNLM):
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
                if isinstance(m, _mkv4.MetaKleinV4LM):
                    assert isinstance(st, _mkv4.MetaV4DecodeState)
                    _, _, _ = m.step_decode(tok1, st)
                elif is_mkgdn_v3 and isinstance(m, _mkgdn.MetaKleinGDNLM):
                    assert isinstance(st, _mkgdn.LoopedDecodeStateV3)
                    _, _, _ = m.step_decode_looped_v3(tok1, st)
                else:
                    _, _, _ = m.step_decode(tok1, st)  # type: ignore[arg-type]
            if cu:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            _sync(dev)
            t0 = time.perf_counter()
            for step_i in range(ng):
                tok_step = (
                    pf[:, (prefill_n + step_i) % tl]
                    if isinstance(m, (_mkgdn.MetaKleinGDNLM, _mkv4.MetaKleinV4LM))
                    else tok1
                )
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                    if isinstance(m, _mkv4.MetaKleinV4LM):
                        assert isinstance(st, _mkv4.MetaV4DecodeState)
                        _, _, st = m.step_decode(tok_step, st)
                    elif is_mkgdn_v3 and isinstance(m, _mkgdn.MetaKleinGDNLM):
                        assert isinstance(st, _mkgdn.LoopedDecodeStateV3)
                        _, _, st = m.step_decode_looped_v3(tok_step, st)
                    else:
                        _, _, st = m.step_decode(tok_step, st)  # type: ignore[arg-type]
            _sync(dev)
            ms = 1000.0 * (time.perf_counter() - t0) / max(1, ng)
            vr = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2) if cu else 0.0
            entry: dict[str, object] = {
                "ctx_len": tl,
                "mode": mode_name,
                "state_nbytes": sb,
                "state_mb": round(sb / (1024.0**2), 3),
                "ms_per_tok": round(ms, 3),
                "peak_vram_mb": round(vr, 1),
            }
            if isinstance(m, _mkgdn.MetaKleinGDNLM):
                assert isinstance(st, (_mkgdn.MetaDecodeState, _mkgdn.LoopedDecodeStateV3))
                entry["macro_skip_rate"] = round(
                    1.0 - float(st.macro_steps_total) / float(max(1, st.tokens_total)), 4
                )
            if isinstance(m, (_mkgdn.MetaKleinGDNLM, _mkv4.MetaKleinV4LM)) and adp_v2 is not None:
                h_cap = 16
                target_h = max(16, 6 * int(tl))
                while h_cap < target_h:
                    h_cap <<= 1
                sam_bytes = (32 + 36) * int(tl) + 12 * h_cap + 4 * int(m.vocab_size)
                st_adp = adp_v2.init_decode_states(1, dev, dt_s)
                for i in range(prefill_n):
                    with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                        _, _, st_adp = adp_v2.step_decode(pf[:, i], st_adp, clone_sam=False)
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                    _, _, _ = adp_v2.step_decode(tok1, st_adp, clone_sam=True)
                _sync(dev)
                t_adp0 = time.perf_counter()
                for step_i in range(ng):
                    tok_step = pf[:, (prefill_n + step_i) % tl]
                    with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                        _, _, st_adp = adp_v2.step_decode(tok_step, st_adp, clone_sam=False)
                _sync(dev)
                ms_adp = 1000.0 * (time.perf_counter() - t_adp0) / max(1, ng)
                entry["sam_state_mib"] = round(sam_bytes / (1024.0**2), 3)
                entry["total_state_with_sam_mib"] = round((sb + sam_bytes) / (1024.0**2), 3)
                entry["m2_adapter_ms_per_tok"] = round(ms_adp, 3)
                del st_adp
            out[f"T{tl}"] = entry
            del st
    finally:
        if wt:
            m.train()
    return out


@torch.inference_mode()
def _bw_prose_diagnostics(
    m: _bw.BWVMFCRPLoopedLM
    | _bwc.BWVMFChunkLM
    | _kgdn.KleinGDNLM
    | _mkgdn.MetaKleinGDNLM
    | _mkv4.MetaKleinV4LM,
    va: Tensor,
    sl: int,
    dev: torch.device,
) -> dict[str, object]:
    """Mesure les diagnostics par couche (`tau`, `b_null`, `g_omega`, `alpha`, `beta`, `g_o`, routeur, v4)."""
    was_t = m.training
    m.eval()
    try:
        x_ids = va[:sl].to(dev, torch.long).unsqueeze(0)
        if isinstance(m, _mkv4.MetaKleinV4LM):
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                out_v4 = m.forward_with_aux(x_ids, r_steps=m.cfg.r_steps, return_kraft_err=True)
            gammas: list[Tensor] = []
            k_routes: list[Tensor] = []
            k_attns: list[Tensor] = []
            b0s: list[Tensor] = []
            for blk in (*m.enc_blocks, *m.macro_blocks, *m.dec_blocks):
                assert isinstance(blk, _mkv4.SphericalVMFMonoidBlock)
                g_h, kr_h, ka_h, b0_h = blk.attn._effective_scalars(torch.float32)
                gammas.append(g_h.detach())
                k_routes.append(kr_h.detach())
                k_attns.append(ka_h.detach())
                b0s.append(b0_h.detach())
            all_g = torch.cat(gammas, dim=0)
            all_kr = torch.cat(k_routes, dim=0)
            all_ka = torch.cat(k_attns, dim=0)
            all_b0 = torch.cat(b0s, dim=0)
            return {
                "max_kraft_err": round(out_v4.max_kraft_err, 8),
                "l_bal": round(float(out_v4.l_bal.detach().item()), 4),
                "l_jepa": round(float(out_v4.l_jepa.detach().item()), 4),
                "drift_dec": round(_mkv4.max_sphere_norm_drift(out_v4.x_dec), 8),
                "drift_macro": round(_mkv4.max_sphere_norm_drift(out_v4.z_out), 8),
                "gamma_min": round(float(all_g.min().item()), 6),
                "gamma_max": round(float(all_g.max().item()), 4),
                "kappa_route_mean": round(float(all_kr.mean().item()), 3),
                "kappa_attn_mean": round(float(all_ka.mean().item()), 3),
                "b0_mean": round(float(all_b0.mean().item()), 4),
                "kappa_out": round(
                    float((F.softplus(m.raw_kappa_out.detach().float()) + 1e-2).item()), 3
                ),
                "kappa_jepa": round(
                    float((F.softplus(m.raw_kappa_jepa.detach().float()) + 1e-2).item()), 3
                ),
            }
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
    adp: _ProseEvalAdapter | _MetaV2CopyEvalAdapter,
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


def _has_periodic_loop(tokens: list[int], min_len: int = 10) -> bool:
    """Détecte toute répétition périodique de longueur totale `>= min_len` tokens."""
    n = len(tokens)
    if n < min_len:
        return False
    for d in range(1, (n // 2) + 1):
        run = 0
        for t in range(d, n):
            if tokens[t] == tokens[t - d]:
                run += 1
                if run >= d and (d + run) >= min_len:
                    return True
            else:
                run = 0
    return False


@torch.inference_mode()
def _eval_m2_free_rollouts(
    adp: _MetaV2CopyEvalAdapter,
    tok: FastCurriculumBPE,
    dev: torch.device,
    max_new: int,
) -> dict[str, object]:
    """Génère les rollouts libres `M2` avec `ExactSAM` + Z-algo + `Pi_F^KL` après température."""
    was_t = adp.training
    adp_raw = _MetaV2CopyEvalAdapter(adp.m, apply_anti_repeat=False)
    out: dict[str, object] = {}
    d4s: list[float] = []
    n_loops = 0
    adp_raw.eval()
    try:
        for nm, pr in _ld.PROMPTS_AF:
            st = adp_raw.init_decode_states(1, dev, torch.float32)
            lg: Tensor | None = None
            for tid in [i for i in tok.encode_docs([pr]) if i != tok.eos_id] or [0]:
                lg, _, st = adp_raw.step_decode(
                    torch.tensor([tid], device=dev, dtype=torch.long), st, clone_sam=False
                )
            gen: list[int] = []
            for _ in range(max_new):
                assert lg is not None
                probs = F.softmax(lg.float() / 0.7, dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                keep = torch.ones_like(sorted_p, dtype=torch.bool)
                keep[:, 1:] = cum_p[:, :-1] < 0.9
                probs_nuc = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_p * keep)
                probs_nuc = probs_nuc / probs_nuc.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                forb = z_algo_cycle_tokens(st.histories[0], window=128)
                probs_final = kl_project_anti_repeat(probs_nuc[0], forb).unsqueeze(0)
                nxt = torch.multinomial(probs_final.clamp_min(0.0), num_samples=1)
                gen.append(int(nxt.item()))
                lg, _, st = adp_raw.step_decode(nxt.reshape(1), st, clone_sam=False)
            d4 = float(_p2._distinct_n(gen, 4))
            has_loop = _has_periodic_loop(gen, min_len=10)
            if has_loop:
                n_loops += 1
            d4s.append(d4)
            out[nm] = {
                "prompt": pr,
                "output": _p2b._safe_decode_ids(tok, gen)[:240],
                "d4": round(d4, 4),
                "has_periodic_loop_10": has_loop,
            }
    finally:
        if was_t:
            adp.train()
    loop_rate = round(float(n_loops) / float(max(1, len(_ld.PROMPTS_AF))), 4)
    return {
        "mean_d4": round(sum(d4s) / max(1, len(d4s)), 4),
        "loop_rate_free_rollouts": loop_rate,
        "samples": out,
    }


def _prepare_m2_step_batches(
    tr_cpu: Tensor,
    ar_cpu: Tensor,
    idx_list: Sequence[Tensor],
    vocab_size: int,
) -> list[tuple[Tensor, Tensor]]:
    """Calcule `b` et `q_target` (`ExactSAM` C++ OpenMP, ~0.3 ms) sans thread CUDA."""
    batches: list[tuple[Tensor, Tensor]] = []
    for idx_c in idx_list:
        b_c = tr_cpu[idx_c.unsqueeze(1) + ar_cpu].to(torch.long)
        q_c = exact_sam_batch_q(b_c[:, :-1], b_c[:, 1:], vocab_size, use_cpp=True)
        batches.append((b_c, q_c))
    return batches


@torch.inference_mode()
def _eval_w8a8_meta(
    m: _mkgdn.MetaKleinGDNLM | _mkv4.MetaKleinV4LM,
    va: Tensor,
    tb: Tensor,
    sl: int,
    dev: torch.device,
    nw_max: int,
) -> dict[str, object]:
    """Quantifie `MetaKleinGDNLM v3` / `MetaKleinV4LM` (hors `head`, `lm_head`, `jepa`)."""
    nw = min(nw_max, max(1, (int(va.numel()) - 1) // sl))
    tg = [
        (n, md)
        for n, md in m.named_modules()
        if isinstance(md, nn.Linear)
        and n.rsplit(".", 1)[-1] not in ("head", "lm_head")
        and not n.startswith("jepa_v3.")
        and "jepa" not in n.lower()
    ]
    op = {n: md.weight for n, md in tg}
    w0 = {n: p.detach().clone() for n, p in op.items()}
    w8 = {n: nn.Parameter(quantize_weight_w8_per_channel(p), False) for n, p in w0.items()}
    nb = nq = npk = 0.0
    tbt = 0
    sqs: list[float] = []
    wt = m.training
    m.eval()

    def _run_logits(x_in: Tensor) -> Tensor:
        if isinstance(m, _mkv4.MetaKleinV4LM):
            return m.forward(x_in, r_steps=1)
        lg = m.forward_looped_v3(x_in, r_steps=1, adaptive_stop=False)["logits"]
        assert isinstance(lg, Tensor)
        return lg

    try:
        for w in range(nw):
            ch = va[w * sl : (w + 1) * sl + 1].to(dev, torch.long)
            x, y = ch[:-1].unsqueeze(0), ch[1:]
            tbt += _p2b._seq_byte_len(tb, y.tolist())
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                lg_base = _run_logits(x)
                nb += float(F.cross_entropy(lg_base[0].float(), y, reduction="sum"))
                for is_pt in (False, True):
                    hs: list[torch.utils.hooks.RemovableHandle] = []
                    sw: list[float] = []
                    mode = "per_token" if is_pt else "per_tensor"
                    for n, md in tg:
                        md.weight = w8[n]

                        def _hk(
                            _m: nn.Module,
                            a: tuple[Tensor, ...],
                            d: str = mode,
                            r: bool = not is_pt,
                            o: list[float] = sw,
                        ) -> Tensor:
                            q = quantize_act_a8_symmetric(a[0], mode=d)
                            if r:
                                o.append(compute_sqnr_db(a[0].detach().float(), q.detach().float()))
                            return q

                        hs.append(md.register_forward_pre_hook(_hk))
                    try:
                        lg_q = _run_logits(x)
                        val = float(F.cross_entropy(lg_q[0].float(), y, reduction="sum"))
                        if is_pt:
                            npk += val
                        else:
                            nq, sqs = nq + val, sqs + sw
                    finally:
                        for h in hs:
                            h.remove()
                        for n, md in tg:
                            md.weight = op[n]
    finally:
        for n, md in tg:
            md.weight = op[n]
        if wt:
            m.train()
    rd = max((float((md.weight.detach() - w0[n]).abs().max()) for n, md in tg), default=0.0)
    b0, bq, bk = ((v / _uvm._LN2) / max(1, tbt) for v in (nb, nq, npk))
    return {
        "n_windows": nw,
        "n_quant_layers": len(tg),
        "bpb_base": round(b0, 4),
        "w8a8_delta_bpb": round(bq - b0, 4),
        "w8a8_ptok_delta_bpb": round(bk - b0, 4),
        "min_sqnr_per_tensor_db": round(min(sqs), 3) if sqs else None,
        "mean_sqnr_per_tensor_db": round(sum(sqs) / len(sqs), 3) if sqs else None,
        "weights_restored_ok": rd == 0.0,
    }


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
    n2_pre_smoke: bool = False,
) -> dict[str, object]:
    tr_cpu, va, tok, rm, tb, diabla = data
    cu = dev.type == "cuda"
    is_m2 = arm == "M2_meta_klein_v2_copy"
    is_m3 = arm == "M3_meta_klein_v3_macro"
    is_m4 = arm == "M4_meta_klein_v4"
    use_copy_sam = is_m2 or is_m3 or is_m4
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
    adp: _ProseEvalAdapter | _MetaV2CopyEvalAdapter = (
        _MetaV2CopyEvalAdapter(m)
        if (use_copy_sam and isinstance(m, (_mkgdn.MetaKleinGDNLM, _mkv4.MetaKleinV4LM)))
        else _ProseEvalAdapter(m)
    )
    sc = m.cfg.logit_softcap if isinstance(m, _uod.ModdedNanoGPTCore) else None
    opt = _ProseMuonAdamW(m, **_mn2._OPT_KW)
    if isinstance(m, _mkv4.MetaKleinV4LM) and is_m4:
        trunk_v4 = _MetaV4ProseHiddenTrunk(m)
        if cu:
            m.enable_compiled_blocks()
        comp: nn.Module = trunk_v4
    elif isinstance(m, _mkgdn.MetaKleinGDNLM) and is_m3:
        trunk_v3 = _MetaV3ProseHiddenTrunk(m)
        comp = torch.compile(trunk_v3) if cu else trunk_v3  # type: ignore[assignment]
    elif isinstance(m, _mkgdn.MetaKleinGDNLM):
        trunk_m = _MetaProseHiddenTrunk(m, return_enc=is_m2)
        comp = torch.compile(trunk_m) if cu else trunk_m  # type: ignore[assignment]
    else:
        trunk_p = _ProseHiddenTrunk(m)
        comp = torch.compile(trunk_p) if cu else trunk_p  # type: ignore[assignment]
    wl, n_tr = mbs * (sl + 1), int(tr_dev.numel())
    xw = tr_dev[:wl].view(mbs, sl + 1) if wl <= n_tr else tr_dev[: sl + 1].expand(mbs, -1)
    q_w = (
        exact_sam_batch_q(xw[:, :-1], xw[:, 1:], tok.vocab_size, use_cpp=True).to(dev)
        if use_copy_sam
        else None
    )
    _sync(dev)
    t0 = time.perf_counter()
    opt.zero_grad()
    if isinstance(m, _mkv4.MetaKleinV4LM) and is_m4:
        assert q_w is not None
        log_qw = torch.log(q_w.clamp_min(1e-30))
        for r_warm in (1, 2):
            opt.zero_grad()
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                h_w, jepa_w, bal_w = comp(xw[:, :-1], r_steps=r_warm)
                ell_w = _v4_chunked_ce_per_token(m, h_w, xw[:, 1:])
                loss_om_w, _ = decoupled_omega_loss(
                    -ell_w,
                    log_qw,
                    omega=0.5,
                    use_triton=cu,
                )
                loss_w = (
                    loss_om_w
                    + float(m.cfg.lambda_jepa) * jepa_w.float()
                    + float(m.cfg.lambda_bal) * bal_w.float()
                )
            torch.autograd.backward(loss_w)
    elif isinstance(m, _mkgdn.MetaKleinGDNLM) and is_m3:
        assert q_w is not None
        for r_warm in (1, 2):
            opt.zero_grad()
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                h_w, p_w, lp_w, l1p_w, z_w, bh_w, jepa_w, _ = comp(xw[:, :-1], r_steps=r_warm)
                ell_w = _chunked_ce_per_token(h_w, m.head.weight, xw[:, 1:])
                _, aux_copy_w = decoupled_omega_loss(
                    -ell_w,
                    torch.log(q_w.clamp_min(1e-12)),
                    omega=0.5,
                    use_triton=cu,
                )
                loss_meta_w, _ = m.compute_loss_from_per_token_nll(
                    aux_copy_w["ell_omega"],
                    xw[:, 1:],
                    _mkgdn.MetaRouterAux(p_w, lp_w, l1p_w, z_w, bh_w),
                    lambda_c_eff=0.0,
                )
                loss_w = loss_meta_w + jepa_w
            torch.autograd.backward(loss_w)
    else:
        with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
            if isinstance(m, _mkgdn.MetaKleinGDNLM):
                if is_m2:
                    assert q_w is not None
                    h_w, p_w, lp_w, l1p_w, z_w, bh_w, st_enc_w = comp(xw[:, :-1])
                    ell_w = _chunked_ce_per_token(h_w, m.head.weight, xw[:, 1:])
                    loss_om_w, aux_copy_w = decoupled_omega_loss(
                        -ell_w,
                        torch.log(q_w.clamp_min(1e-12)),
                        omega=0.5,
                        use_triton=cu,
                    )
                    del loss_om_w
                    loss_meta_w, _ = m.compute_loss_from_per_token_nll(
                        aux_copy_w["ell_omega"],
                        xw[:, 1:],
                        _mkgdn.MetaRouterAux(p_w, lp_w, l1p_w, z_w, bh_w),
                        lambda_c_eff=0.0,
                    )
                    loss_jepa_w, _ = m.compute_macro_jepa_loss(st_enc_w, z_w, lp_w)
                    loss_w = loss_meta_w + loss_jepa_w
                else:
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
    print(f"  [{arm}] warmup_done comp={comp_s:.1f}s g0={g0} ga={ga}", flush=True)
    if cu:
        torch.cuda.reset_peak_memory_stats(dev)
    iso_tok_mode = (not smoke) and (not n2_pre_smoke) and (max_tokens > 0)
    pre_smoke_steps = 50
    ck_targets = [
        (
            float(pre_smoke_steps) * f
            if n2_pre_smoke
            else (float(max_tokens) * f if iso_tok_mode else wall_s * f)
        )
        for f in (0.25, 0.50, 0.75, 1.0)
    ]
    gen = torch.Generator(device=dev).manual_seed(seed + 101)
    gen_cpu = torch.Generator(device="cpu").manual_seed(seed + 101)
    r_rng = random.Random(seed + 777)
    ar_cpu = torch.arange(sl + 1, dtype=torch.long).unsqueeze(0)
    curve, s_st, train_s, step, toks, ck_i, last_l = [], 3, 0.0, 0, 0, 0, 0.0
    last_meta_met: dict[str, float] | None = None
    last_log_s = 0.0

    def _sample_idx_list() -> list[Tensor]:
        return [
            torch.randint(0, max(1, n_tr - sl - 1), (mbs,), generator=gen_cpu) for _ in range(ga)
        ]

    m.train()
    while (
        (step < s_st)
        if smoke
        else (
            (step < pre_smoke_steps)
            if n2_pre_smoke
            else (toks < max_tokens if iso_tok_mode else train_s < wall_s)
        )
    ):
        t_st = time.perf_counter()
        prog = (
            (step / float(s_st))
            if smoke
            else (
                (step / float(pre_smoke_steps))
                if n2_pre_smoke
                else (
                    min(1.0, float(toks) / float(max_tokens))
                    if iso_tok_mode
                    else (train_s / wall_s)
                )
            )
        )
        opt.set_lr_scale(_mn2._wsd_sqrt_lr(prog))
        opt.zero_grad()
        sloss = torch.zeros((), device=dev, dtype=torch.float32)
        meta_acc: dict[str, float] = {}
        step_batches = (
            _prepare_m2_step_batches(tr_cpu, ar_cpu, _sample_idx_list(), tok.vocab_size)
            if use_copy_sam
            else None
        )

        for g_idx in range(ga):
            if use_copy_sam:
                assert step_batches is not None
                b_cpu, q_cpu = step_batches[g_idx]
                b = b_cpu.to(dev)
                q_target = q_cpu.to(dev)
            else:
                idx = torch.randint(0, max(1, n_tr - sl - 1), (mbs,), device=dev, generator=gen)
                b = tr_dev[idx.unsqueeze(1) + ar]
                q_target = None

            r_draw = (
                r_rng.choice((1, 2)) if (is_m3 or is_m4) else 1
            )  # tiré hors graphe torch.compile
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                if isinstance(m, _mkv4.MetaKleinV4LM) and is_m4:
                    assert q_target is not None
                    h_b, loss_jepa, loss_bal = comp(b[:, :-1], r_steps=r_draw)
                    ell_b = _v4_chunked_ce_per_token(m, h_b, b[:, 1:])
                    loss_om_b, aux_copy = decoupled_omega_loss(
                        -ell_b,
                        torch.log(q_target.clamp_min(1e-30)),
                        omega=0.5,
                        use_triton=cu,
                    )
                    loss_b = (
                        loss_om_b
                        + float(m.cfg.lambda_jepa) * loss_jepa.float()
                        + float(m.cfg.lambda_bal) * loss_bal.float()
                    )
                    met_b = {
                        "jepa_loss": float(loss_jepa.detach().item()),
                        "bal_loss": float(loss_bal.detach().item()),
                        "r_draw": float(r_draw),
                        "trunk_nll": float(ell_b.detach().mean().item()),
                        "loss_omega": float(loss_om_b.detach().item()),
                        "alpha_q_mean": float(aux_copy["alpha_q"].detach().mean().item()),
                        "gamma_neural_mean": float(aux_copy["gamma_neural"].detach().mean().item()),
                    }
                    loss = loss_b / float(ga)
                    for mk, mv in met_b.items():
                        meta_acc[mk] = meta_acc.get(mk, 0.0) + mv / float(ga)
                elif isinstance(m, _mkgdn.MetaKleinGDNLM):
                    lam_c_eff = m.cfg.lambda_c * min(
                        1.0, prog / max(1e-6, m.cfg.lambda_warmup_frac)
                    )
                    if is_m3:
                        assert q_target is not None
                        h_b, p_b, lp_b, l1p_b, z_b, bh_b, loss_jepa, jepa_pairs_t = comp(
                            b[:, :-1], r_steps=r_draw
                        )
                        ell_b = _chunked_ce_per_token(h_b, m.head.weight, b[:, 1:])
                        loss_om_b, aux_copy = decoupled_omega_loss(
                            -ell_b,
                            torch.log(q_target.clamp_min(1e-12)),
                            omega=0.5,
                            use_triton=cu,
                        )
                        loss_meta, met_b = m.compute_loss_from_per_token_nll(
                            aux_copy["ell_omega"],
                            b[:, 1:],
                            _mkgdn.MetaRouterAux(p_b, lp_b, l1p_b, z_b, bh_b),
                            lambda_c_eff=lam_c_eff,
                        )
                        loss_b = loss_meta + loss_jepa
                        met_b = {
                            **met_b,
                            "jepa_loss": float(loss_jepa.detach().item()),
                            "jepa_pairs": float(jepa_pairs_t.detach().item()),
                            "r_draw": float(r_draw),
                            "trunk_nll": float(ell_b.detach().mean().item()),
                            "loss_omega": float(loss_om_b.detach().item()),
                            "alpha_q_mean": float(aux_copy["alpha_q"].detach().mean().item()),
                            "gamma_neural_mean": float(
                                aux_copy["gamma_neural"].detach().mean().item()
                            ),
                        }
                    elif is_m2:
                        assert q_target is not None
                        h_b, p_b, lp_b, l1p_b, z_b, bh_b, st_enc_b = comp(b[:, :-1])
                        ell_b = _chunked_ce_per_token(h_b, m.head.weight, b[:, 1:])
                        loss_om_b, aux_copy = decoupled_omega_loss(
                            -ell_b,
                            torch.log(q_target.clamp_min(1e-12)),
                            omega=0.5,
                            use_triton=cu,
                        )
                        loss_meta, met_b = m.compute_loss_from_per_token_nll(
                            aux_copy["ell_omega"],
                            b[:, 1:],
                            _mkgdn.MetaRouterAux(p_b, lp_b, l1p_b, z_b, bh_b),
                            lambda_c_eff=lam_c_eff,
                        )
                        loss_jepa, jepa_met = m.compute_macro_jepa_loss(st_enc_b, z_b, lp_b)
                        loss_b = loss_meta + loss_jepa
                        met_b = {
                            **met_b,
                            **jepa_met,
                            "trunk_nll": float(ell_b.detach().mean().item()),
                            "loss_omega": float(loss_om_b.detach().item()),
                            "alpha_q_mean": float(aux_copy["alpha_q"].detach().mean().item()),
                            "gamma_neural_mean": float(
                                aux_copy["gamma_neural"].detach().mean().item()
                            ),
                        }
                    else:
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
        train_s, step, last_l = (
            train_s + (time.perf_counter() - t_st),
            step + 1,
            float(sloss.item()),
        )
        if meta_acc:
            last_meta_met = {k: round(v, 4) for k, v in meta_acc.items()}
        if (step in (1, 5, 20)) or (train_s - last_log_s >= 30.0):
            last_log_s = train_s
            vr_cur = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2) if cu else 0.0
            kt_s = float(toks) / max(train_s, 1e-6) / 1000.0
            extra_m = (
                f" p={last_meta_met.get('p_mean', 0.0):.3f} jepa={last_meta_met.get('jepa_loss', 0.0):.3f}"
                if last_meta_met is not None
                else ""
            )
            print(
                f"  [{arm}] st={step} t={train_s:.1f}s {kt_s:.1f}Kt/s loss={last_l:.3f} vram={vr_cur:.0f}MB{extra_m}",
                flush=True,
            )
        prog_val = float(step) if n2_pre_smoke else (float(toks) if iso_tok_mode else train_s)
        if (step == s_st) if smoke else (ck_i < len(ck_targets) and prog_val >= ck_targets[ck_i]):
            bc, dc = _ld._eval_bpc_cfg(
                adp,  # type: ignore[arg-type]
                va,
                tb,
                sl,
                dev,
                2 if (smoke or n2_pre_smoke) else 8,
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
                for k_opt in (
                    "p_mean",
                    "compression_ratio",
                    "loss_sf",
                    "loss_base",
                    "jepa_loss",
                    "bal_loss",
                    "alpha_q_mean",
                    "trunk_nll",
                ):
                    if k_opt in last_meta_met:
                        pt_c[k_opt] = last_meta_met[k_opt]
            curve.append(pt_c)
            print(f"  [{arm}] ck={ck_i + 1} st={step} t={train_s:.1f}s bpc={bc}", flush=True)
            while ck_i < len(ck_targets) and prog_val >= ck_targets[ck_i]:
                ck_i += 1
            m.train()
    xg = max(0, _bn2._dynamo_graphs(cu) - g0)
    vr = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2) if cu else 0.0
    del opt, comp
    if isinstance(m, _mkv4.MetaKleinV4LM):
        m.disable_compiled_blocks()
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
        (2, 4, 2, 2, 12, (64, 128), 4)
        if smoke
        else (
            (1, 4, 1, 1, 16, (sl,), 4) if n2_pre_smoke else (16, 120, 16, 8, 64, (4096, 8192), 16)
        )
    )
    fw = _ld._eval_fineweb_and_e2(adp, va, tok, rm, tb, sl, dev, ew)  # type: ignore[arg-type]
    fw["max_sphere_norm_drift"] = fw.pop("max_quat_norm_drift")
    cs_eval = int(getattr(getattr(m, "cfg", None), "chunk_size", chunk_size))
    fw["nll_by_chunk_pos"] = _eval_nll_by_chunk_pos(adp, va, sl, dev, ew, chunk_size=cs_eval)
    ndl = _ld._eval_needle(adp, va, tok, sl, dev, nw, seed, adp.cfg.k_train, dt=adp.cfg.dt_train)  # type: ignore[arg-type]
    dia = _ld._eval_diabla(adp, diabla, tok, tb, sl, dev, dn)  # type: ignore[arg-type]
    if (isinstance(m, _mkgdn.MetaKleinGDNLM) and m.cfg.use_looped_macro_v3) or isinstance(
        m, _mkv4.MetaKleinV4LM
    ):
        w8 = _eval_w8a8_meta(m, va, tb, sl, dev, ww)
    else:
        w8 = _uvm._eval_w8a8(m, va, tb, sl, dev, ww)  # type: ignore[arg-type]
    lowbit_probe: dict[str, object] | None = None
    if is_m3 or is_m4 or arm in ("A0_modded_gpt_sota", "M2_meta_klein_v2_copy"):
        n_w = min(4, int(va.numel()) // (sl + 1))
        if n_w >= 1:
            probe_ids = va[: n_w * (sl + 1)].to(dev, torch.long).view(n_w, sl + 1)
        else:
            probe_ids = va[: min(int(va.numel()), sl + 1)].to(dev, torch.long).unsqueeze(0)
        lowbit_probe = _mfv3.eval_lowbit_quantization_probe(
            m, probe_ids, group_size=64, include_embeddings=False, r_steps_v3=1
        )
    inf = _probe_inference_all(
        m,
        va,
        dev,
        ctxs,
        ng,
        adp_v2=(adp if (use_copy_sam and isinstance(adp, _MetaV2CopyEvalAdapter)) else None),
    )
    if use_copy_sam and isinstance(adp, _MetaV2CopyEvalAdapter):
        gens = _eval_m2_free_rollouts(adp, tok, dev, gt)
        loop_rate_rollouts = gens["loop_rate_free_rollouts"]
        adp_trunk = _ProseEvalAdapter(m)
        fw_trunk = _ld._eval_fineweb_and_e2(adp_trunk, va, tok, rm, tb, sl, dev, ew)  # type: ignore[arg-type]
        dia_trunk = _ld._eval_diabla(adp_trunk, diabla, tok, tb, sl, dev, dn)  # type: ignore[arg-type]
        ndl_trunk = _ld._eval_needle(
            adp_trunk,  # type: ignore[arg-type]
            va,
            tok,
            sl,
            dev,
            nw,
            seed,
            adp_trunk.cfg.k_train,
            dt=adp_trunk.cfg.dt_train,
        )
        trunk_only_ablation: dict[str, object] | None = {
            "arm": f"{arm}_ablation_trunk",
            "val_bpc_raw": fw_trunk["val_bpc_raw"],
            "bpc_early": fw_trunk["bpc_early"],
            "bpc_late": fw_trunk["bpc_late"],
            "repeat_rare": fw_trunk["repeat_rare"],
            "diabla_p2": dia_trunk,
            "needle_4k": ndl_trunk,
        }
    else:
        gens = _ld._eval_gens(adp, tok, dev, gt)  # type: ignore[arg-type]
        loop_rate_rollouts = None
        trunk_only_ablation = None
    bw_diag = (
        _bw_prose_diagnostics(m, va, sl, dev)
        if isinstance(
            m,
            (
                _bw.BWVMFCRPLoopedLM,
                _bwc.BWVMFChunkLM,
                _kgdn.KleinGDNLM,
                _mkgdn.MetaKleinGDNLM,
                _mkv4.MetaKleinV4LM,
            ),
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
    if last_meta_met is not None and "p_mean" in last_meta_met:
        meta_str = (
            f" p={last_meta_met['p_mean']:.3f} comp={last_meta_met['compression_ratio']:.2f}x"
        )
    elif last_meta_met is not None and "jepa_loss" in last_meta_met:
        meta_str = (
            f" jepa={last_meta_met['jepa_loss']:.3f} bal={last_meta_met.get('bal_loss', 0.0):.3f}"
        )
    else:
        meta_str = ""
    print(
        f"  [{arm}] p={n_p:,} st={step} {tps / 1000:.1f}Kt/s bpc={fw['val_bpc_raw']} "
        f"rep_gain={rr_obj['repeat_gain_bpc']} ndl_tf={ndl['delta_bits_sum_tf_q1']} "
        f"dia={dia['noisy_bpc']} w8={w8['w8a8_delta_bpb']} vram={vr:.0f}MB xg={xg}{meta_str}",
        flush=True,
    )
    arm_out: dict[str, object] = {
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
    if loop_rate_rollouts is not None:
        arm_out["loop_rate_free_rollouts"] = loop_rate_rollouts
    if trunk_only_ablation is not None:
        arm_out["trunk_only_ablation"] = trunk_only_ablation
    if lowbit_probe is not None:
        arm_out["lowbit_probe"] = lowbit_probe
    return arm_out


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
    ap.add_argument("--smoke-cpu", "--smoke", action="store_true", dest="smoke_cpu")
    ap.add_argument("--n2-pre-smoke", action="store_true", dest="n2_pre_smoke")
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
    meta_klein_v4_parity: dict[str, object] | None = None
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
    if cu and any(
        a in ("M1_meta_klein_gdn", "M2_meta_klein_v2_copy", "M3_meta_klein_v3_macro") for a in sel
    ):
        meta_klein_gdn_parity = _check_meta_klein_gdn_fla_varlen_parity_cuda(dev, args.chunk_size)
    if cu and "M4_meta_klein_v4" in sel:
        meta_klein_v4_parity = _check_meta_klein_v4_parity_cuda(dev, args.chunk_size)

    sl = 64 if args.smoke_cpu else args.seq_len
    mbs = (
        2
        if args.smoke_cpu
        else (min(8, args.micro_batch_size) if args.n2_pre_smoke else args.micro_batch_size)
    )
    eff = mbs * sl if (args.smoke_cpu or args.n2_pre_smoke) else args.eff_tokens_per_step
    print(
        f"[BW PROSE 4K START] dev={dev} ({gpu}, {vgb} GB) arms={sel} T={sl} mbs={mbs} "
        f"eff={eff} C={args.chunk_size} wall_s={args.wall_s} n2_pre_smoke={args.n2_pre_smoke}",
        flush=True,
    )

    def _read_docs(p: Path) -> list[str]:
        return [
            doc
            for doc in p.read_text("utf-8", errors="replace").split("\n\n---\n\n")
            if doc.strip()
        ]

    if (args.smoke_cpu or args.n2_pre_smoke) and (
        not args.train_txt.exists() or not args.val_txt.exists()
    ):
        tr_docs, va_docs, diabla = _p2b._load_smoke_real_corpus(Path("data/train_multidomain/general_fr.txt"))  # fmt: skip
        if args.n2_pre_smoke:
            tr_docs = tr_docs * 8
            va_docs = va_docs * 8
            vocab, bpe = 8192, args.out.parent / "bw_prose_presmoke_bpe_v8192.json"
        else:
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
            arm
            in (
                "A8_bw_vmf_chunk_8l",
                "G1_klein_gdn_8l",
                "M1_meta_klein_gdn",
                "M2_meta_klein_v2_copy",
                "M3_meta_klein_v3_macro",
                "M4_meta_klein_v4",
            )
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
            n2_pre_smoke=args.n2_pre_smoke,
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
                "meta_klein_v4_parity": meta_klein_v4_parity,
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
