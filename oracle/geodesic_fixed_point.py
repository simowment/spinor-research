"""Raisonnement géodésique adaptatif à point fixe intrinsèque sur `UnifiedODLM`.

Implémente `GeodesicFixedPointLM` (champ vectoriel ancré $V_{x_0}(x)$ sur $S^{d_s-1}$ via
`UnifiedODBlock` partagés avec `use_x0_skip=True`) et le témoin loyal `LoopedModdedGPTLM`
construit directement sur `ModdedNanoGPTCore` (`RoPE + QK-Norm + ReLU² + Value Residual
+ x_0 skip + softcap`), sans aucune tête d'arrêt apprise.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from oracle.unified_od_lm import (
    ModdedNanoGPTConfig,
    ModdedNanoGPTCore,
    UnifiedODBlock,
    UnifiedODConfig,
    _ModdedNanoGPTBlock,
    max_sphere_norm_drift,
    normalize_spheres,
)
from torch import Tensor, nn


@dataclass(frozen=True)
class GeodesicFPConfig:
    """Configuration du modèle bouclé à point fixe géodésique `GeodesicFixedPointLM`."""

    vocab_size: int = 64
    d_model: int = 96
    n_blocks_per_iter: int = 2
    n_heads: int = 4
    d_ff: int = 256
    d_sphere: int = 32
    chunk_size: int = 32
    parallel_block: bool = True
    use_x0_skip: bool = True
    dt_step: float = 0.25
    lam_fp: float = 0.1
    use_triton: bool = False
    use_conv: bool = False
    use_gamma: bool = True
    beta_max: float = 2.0
    tie_weights: bool = False
    mlp_type: Literal["swiglu", "relu2"] = "relu2"

    @property
    def n_spheres(self) -> int:
        return self.d_model // self.d_sphere

    def to_unified_config(self) -> UnifiedODConfig:
        """Convertit la configuration en `UnifiedODConfig` pour réutiliser `UnifiedODBlock`."""
        return UnifiedODConfig(
            self.vocab_size, self.d_model, self.n_blocks_per_iter, 1, self.n_heads, self.d_ff,
            self.d_sphere, self.dt_step, self.use_x0_skip, self.use_gamma, self.chunk_size,
            self.use_triton, self.use_conv, self.beta_max, self.tie_weights, self.mlp_type,
            self.parallel_block,
        )  # fmt: skip


@dataclass(frozen=True)
class EquilibriumOutput:
    """Sortie de `forward_equilibrium` (logits, résidus de vitesse et dérive sphérique)."""

    logits: Tensor
    final_vel: Tensor
    mean_vel_tail: float
    max_sphere_drift: float | None
    vel_trace: tuple[float, ...] | None
    logits_prev: Tensor | None = None
    vel_sq_last: Tensor | None = None
    vel_sq_prev: Tensor | None = None


@dataclass(frozen=True)
class AdaptiveOutput:
    """Sortie de `forward_adaptive` sans tête d'arrêt apprise."""

    logits: Tensor
    k_used: Tensor
    vel_trace: Tensor
    max_sphere_drift: float | None


def _select_query_vel(vel_bt: Tensor, query_pos: Tensor | int | None) -> Tensor:
    if query_pos is None:
        return vel_bt[:, -1]
    if isinstance(query_pos, int):
        return vel_bt[:, query_pos]
    if query_pos.ndim == 2:
        idx = torch.arange(int(vel_bt.shape[0]), device=vel_bt.device).unsqueeze(1)
        return vel_bt[idx, query_pos].max(dim=-1).values
    return vel_bt[torch.arange(int(vel_bt.shape[0]), device=vel_bt.device), query_pos]


def _run_equilibrium(
    init_fn: Callable[[], Tensor],
    step_fn: Callable[[Tensor, Tensor], Tensor],
    vel_sq_fn: Callable[[Tensor, Tensor], Tensor],
    readout_fn: Callable[[Tensor], Tensor],
    drift_fn: Callable[[Tensor], float | None],
    k_iters: int,
    grad_iters: int,
    return_trace: bool,
    device: torch.device,
) -> EquilibriumOutput:
    """Itère `k_iters` fois avec rétropropagation tronquée sur les `grad_iters` dernières."""
    if k_iters < 1 or grad_iters < 0:
        raise ValueError(f"Paramètres invalides : k_iters={k_iters}, grad_iters={grad_iters}")
    active = min(k_iters, grad_iters)
    warm = k_iters - active
    trace: list[float] | None = [] if return_trace else None
    tail_vels: list[float] = []
    last_sq = torch.zeros((), device=device, dtype=torch.float32)

    with torch.no_grad():
        x0_ng = st_ng = init_fn()
        for _ in range(warm):
            nxt = step_fn(st_ng, x0_ng)
            sq = vel_sq_fn(nxt, st_ng)
            last_sq, v_mean = sq.mean(), float(sq.sqrt().mean().item())
            if trace is not None:
                trace.append(v_mean)
            tail_vels.append(v_mean)
            st_ng = nxt

    logits_prev: Tensor | None = None
    vel_sq_prev: Tensor | None = None
    vel_sq_last: Tensor | None = None
    if active > 0:
        x0 = init_fn()
        st = x0 if warm == 0 else st_ng.detach()
        for step_idx in range(active):
            if step_idx == active - 1 and k_iters >= 2 and grad_iters >= 2:
                logits_prev = readout_fn(st)
                vel_sq_prev = vel_sq_last
            nxt = step_fn(st, x0)
            sq = vel_sq_fn(nxt, st)
            vel_sq_last = sq
            last_sq, v_mean = sq.mean(), float(sq.detach().sqrt().mean().item())
            if trace is not None:
                trace.append(v_mean)
            tail_vels.append(v_mean)
            st = nxt
        logits = readout_fn(st)
    else:
        st = st_ng
        with torch.no_grad():
            logits = readout_fn(st)

    n_tail = max(1, min(3, len(tail_vels)))
    return EquilibriumOutput(
        logits, last_sq, sum(tail_vels[-n_tail:]) / float(n_tail), drift_fn(st),
        tuple(trace) if trace is not None else None, logits_prev, vel_sq_last, vel_sq_prev,
    )  # fmt: skip


def _run_adaptive(
    init_fn: Callable[[], Tensor],
    step_full_fn: Callable[[Tensor, Tensor], Tensor],
    vel_fn: Callable[[Tensor, Tensor], Tensor],
    readout_fn: Callable[[Tensor], Tensor],
    drift_fn: Callable[[Tensor], float | None],
    bsz: int,
    k_min: int,
    k_max: int,
    eps_halt: float,
    query_pos: Tensor | int | None,
    device: torch.device,
) -> AdaptiveOutput:
    """Arrêt adaptatif par masque statique (zéro ré-indexation dynamique Triton, 0 paramètre)."""
    if k_min < 1 or k_max < k_min or eps_halt < 0.0:
        raise ValueError(f"Bornes invalides : k_min={k_min}, k_max={k_max}, eps_halt={eps_halt}")
    x0 = init_fn()
    st = x0.clone()
    halted = torch.zeros(bsz, dtype=torch.bool, device=device)
    k_used = torch.full((bsz,), k_max, dtype=torch.long, device=device)
    vel_steps: list[Tensor] = []

    for step in range(1, k_max + 1):
        if bool(halted.all().item()):
            break
        nxt = step_full_fn(st, x0)
        vel_all = _select_query_vel(vel_fn(nxt, st), query_pos)
        step_vel = torch.where(halted, torch.zeros_like(vel_all), vel_all)
        vel_steps.append(step_vel)
        mask = halted.view(bsz, *([1] * (st.ndim - 1)))
        st = torch.where(mask, st, nxt)
        if step >= k_min:
            newly = (~halted) & (vel_all < eps_halt)
            if bool(newly.any().item()):
                halted = halted | newly
                k_used = torch.where(newly, torch.full_like(k_used, step), k_used)

    return AdaptiveOutput(readout_fn(st), k_used, torch.stack(vel_steps, dim=0), drift_fn(st))


class GeodesicFixedPointLM(nn.Module):
    """Modèle bouclé `O(d_h) × S^{d_s-1}` à point fixe géodésique intrinsèque."""

    def __init__(self, cfg: GeodesicFPConfig) -> None:
        super().__init__()
        if cfg.n_blocks_per_iter < 1:
            raise ValueError(f"n_blocks_per_iter doit être >= 1 (reçu {cfg.n_blocks_per_iter})")
        self.cfg, self.u_cfg = cfg, cfg.to_unified_config()
        self.scale_rms = math.sqrt(float(cfg.d_sphere))
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [UnifiedODBlock(self.u_cfg) for _ in range(cfg.n_blocks_per_iter)]
        )
        self.gamma_f = nn.Parameter(torch.ones(cfg.d_model)) if cfg.use_gamma else None
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        if cfg.tie_weights:
            self.head.weight = self.emb.weight
        else:
            nn.init.normal_(self.head.weight, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _init_state(self, ids: Tensor) -> Tensor:
        return normalize_spheres(self.emb(ids).float(), self.cfg.n_spheres, self.cfg.d_sphere)

    def _init_embeds(self, inputs_embeds: Tensor) -> Tensor:
        return normalize_spheres(inputs_embeds.float(), self.cfg.n_spheres, self.cfg.d_sphere)

    def _iter_blocks(self, st: Tensor, x0: Tensor, sdt: float) -> Tensor:
        for blk in self.blocks:
            st, _ = blk(st, dt=sdt, x0=x0)
        return st.float()

    def _readout_logits(self, st: Tensor) -> Tensor:
        h = (self.scale_rms * st).reshape(int(st.shape[0]), int(st.shape[1]), self.cfg.d_model)
        logits: Tensor = self.head(h * self.gamma_f.to(h.dtype) if self.gamma_f is not None else h)
        return logits

    @staticmethod
    def _vel_sq(nxt: Tensor, prev: Tensor) -> Tensor:
        return (nxt.float() - prev.float()).pow(2).sum(dim=-1).mean(dim=-1)

    def _resolve_init(
        self, input_ids: Tensor | None, inputs_embeds: Tensor | None
    ) -> tuple[Callable[[], Tensor], Tensor]:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Passer exactement un argument parmi input_ids et inputs_embeds")
        if inputs_embeds is not None:
            return lambda: self._init_embeds(inputs_embeds), inputs_embeds
        assert input_ids is not None
        return lambda: self._init_state(input_ids), input_ids

    def forward_equilibrium(
        self, input_ids: Tensor | None = None, *, k_iters: int, grad_iters: int = 2,
        dt: float | None = None, return_trace: bool = False,
        inputs_embeds: Tensor | None = None,
    ) -> EquilibriumOutput:  # fmt: skip
        """Itère `k_iters` fois avec rétropropagation tronquée sur `grad_iters` pas."""
        sdt = self.cfg.dt_step if dt is None else float(dt)
        init_fn, ref = self._resolve_init(input_ids, inputs_embeds)
        return _run_equilibrium(
            init_fn, lambda st, x0: self._iter_blocks(st, x0, sdt),
            self._vel_sq, self._readout_logits, max_sphere_norm_drift,
            k_iters, grad_iters, return_trace, ref.device,
        )  # fmt: skip

    @torch.no_grad()
    def forward_adaptive(
        self, input_ids: Tensor | None = None, *, k_min: int = 2, k_max: int = 32,
        eps_halt: float = 0.04, dt: float | None = None, query_pos: Tensor | int | None = None,
        inputs_embeds: Tensor | None = None,
    ) -> AdaptiveOutput:  # fmt: skip
        """Arrêt adaptatif sans paramètre appris sur vitesse géodésique (masque statique)."""
        sdt = self.cfg.dt_step if dt is None else float(dt)
        init_fn, ref = self._resolve_init(input_ids, inputs_embeds)
        return _run_adaptive(
            init_fn, lambda st, x0: self._iter_blocks(st, x0, sdt),
            lambda nxt, prev: self._vel_sq(nxt, prev).sqrt(),
            self._readout_logits, max_sphere_norm_drift,
            int(ref.shape[0]), k_min, k_max, eps_halt, query_pos, ref.device,
        )  # fmt: skip

    def forward(
        self, input_ids: Tensor | None = None, *, k_iters: int = 4,
        inputs_embeds: Tensor | None = None,
    ) -> Tensor:  # fmt: skip
        return self.forward_equilibrium(
            input_ids, k_iters=k_iters, grad_iters=k_iters, inputs_embeds=inputs_embeds
        ).logits


class LoopedModdedGPTLM(nn.Module):
    """Témoin loyal bouclé réutilisant `ModdedNanoGPTCore` et `_ModdedNanoGPTBlock`."""

    def __init__(self, cfg: ModdedNanoGPTConfig, *, lam_fp: float = 0.1) -> None:
        super().__init__()
        if cfg.n_layers < 1:
            raise ValueError(f"n_layers doit être >= 1 (reçu {cfg.n_layers})")
        self.cfg, self.lam_fp, self.core = cfg, lam_fp, ModdedNanoGPTCore(cfg)
        for blk in self.core.blocks:
            assert isinstance(blk, _ModdedNanoGPTBlock)
            with torch.no_grad():
                blk.lam_0.fill_(0.1)

    def num_parameters(self) -> int:
        return self.core.num_parameters()

    def _embed_normed_embeds(self, inputs_embeds: Tensor) -> Tensor:
        dev_t = inputs_embeds.device.type
        dt = (
            torch.get_autocast_dtype(dev_t)
            if torch.is_autocast_enabled(dev_t)
            else inputs_embeds.dtype
        )
        return F.rms_norm(inputs_embeds, (self.cfg.d_model,)).to(dt)

    def _resolve_context(
        self, ids: Tensor | None, inputs_embeds: Tensor | None
    ) -> tuple[Callable[[], Tensor], Tensor | None, Tensor, Tensor, Tensor]:
        if (ids is None) == (inputs_embeds is None):
            raise ValueError("Passer exactement un argument parmi input_ids et inputs_embeds")
        if inputs_embeds is not None:
            if self.core.value_embed is not None:
                raise ValueError("inputs_embeds incompatible avec use_value_residual=True")
            ref, init_emb = inputs_embeds, self._embed_normed_embeds(inputs_embeds)
            ve: Tensor | None = None
        else:
            assert ids is not None
            ref, init_emb = ids, self.core._embed_normed(ids)
            ve = (
                self.core.value_embed(ids).to(init_emb.dtype)
                if self.core.value_embed is not None
                else None
            )
        t = int(ref.shape[1])
        if t > int(self.core._rope_cos.shape[2]):
            self.core._build_rope(t)
        dt = init_emb.dtype
        cos, sin = self.core._rope_cos[:, :, :t].to(dt), self.core._rope_sin[:, :, :t].to(dt)
        return (lambda: init_emb.float()), ve, cos, sin, ref

    def _iter_blocks(
        self, x: Tensor, x0: Tensor, ve: Tensor | None, cos: Tensor, sin: Tensor
    ) -> Tensor:
        for blk in self.core.blocks:
            assert isinstance(blk, _ModdedNanoGPTBlock)
            x = blk(x, x0, ve, cos, sin)
        return x

    def _readout_logits(self, x: Tensor) -> Tensor:
        return self.core.apply_softcap(
            self.core.head(F.rms_norm(x, (self.cfg.d_model,)).to(x.dtype))
        )

    @staticmethod
    def _rel_vel_sq(nxt: Tensor, prev: Tensor) -> Tensor:
        nf, pf = nxt.float(), prev.float()
        return (nf - pf).pow(2).mean(dim=-1) / (nf.pow(2).mean(dim=-1).sqrt() + 1e-6).pow(2)

    def forward_equilibrium(
        self, input_ids: Tensor | None = None, *, k_iters: int, grad_iters: int = 2,
        dt: float | None = None, return_trace: bool = False,
        inputs_embeds: Tensor | None = None,
    ) -> EquilibriumOutput:  # fmt: skip
        """Exécute la boucle `ModdedNanoGPT` avec rétropropagation tronquée."""
        del dt
        init_fn, ve, cos, sin, ref = self._resolve_context(input_ids, inputs_embeds)
        return _run_equilibrium(
            init_fn,
            lambda x, x0: self._iter_blocks(x, x0, ve, cos, sin).float(),
            self._rel_vel_sq, self._readout_logits, lambda _x: None,
            k_iters, grad_iters, return_trace, ref.device,
        )  # fmt: skip

    @torch.no_grad()
    def forward_adaptive(
        self, input_ids: Tensor | None = None, *, k_min: int = 2, k_max: int = 32,
        eps_halt: float = 0.04, dt: float | None = None, query_pos: Tensor | int | None = None,
        inputs_embeds: Tensor | None = None,
    ) -> AdaptiveOutput:  # fmt: skip
        """Arrêt adaptatif sans paramètre appris sur vitesse résiduelle relative `RMS`."""
        del dt
        init_fn, ve, cos, sin, ref = self._resolve_context(input_ids, inputs_embeds)
        return _run_adaptive(
            init_fn,
            lambda x, x0: self._iter_blocks(x, x0, ve, cos, sin).float(),
            lambda nxt, prev: self._rel_vel_sq(nxt, prev).sqrt(),
            self._readout_logits, lambda _x: None,
            int(ref.shape[0]), k_min, k_max, eps_halt, query_pos, ref.device,
        )  # fmt: skip

    def forward(
        self, input_ids: Tensor | None = None, *, k_iters: int = 4,
        inputs_embeds: Tensor | None = None,
    ) -> Tensor:  # fmt: skip
        return self.forward_equilibrium(
            input_ids, k_iters=k_iters, grad_iters=k_iters, inputs_embeds=inputs_embeds
        ).logits
