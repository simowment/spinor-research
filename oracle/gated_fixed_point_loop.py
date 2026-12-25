"""Boucle à point fixe gâtée + Truncated BPTT + arrêt adaptatif pour `oracle/`.

Intègre la recette validée (3/3 graines OOD, `weight_editor/RESEARCH.md` §6.5–6.6) sous forme
strictement additive et réutilisable :
  1. Agrégation invariante à la taille (`aggregate_size_invariant`, tropicale `max` ou `mean`),
  2. Cellule résiduelle gâtée GRU `h_{k+1} = (1 - z_k) * h_k + z_k * cand` à biais de porte négatif
     (`gate_bias_init` dans `[-1.0, -0.5]`) verrouillant les états convergés,
  3. Profondeur aléatoire `K in [k_min, k_max]` + Truncated BPTT (gradients uniquement sur les
     `grad_steps` derniers pas) + pénalité de contraction
     `fp_penalty_weight * mean((h_{K+1} - sg(h_K))^2)`,
  4. Arrêt adaptatif en inférence sur `||h_{k+1} - h_k|| / (||h_k|| + eps) < stop_tol`,
  5. Découplage strict de la mémoire externe (`ExternalMemoryHook` lecture seule, détachée) et
     enveloppe opt-in `D4GatedLoopRefiner` branchée sur `oracle/d4_unified.py` (`D4Model`).

Exécution des vérifications N0 :
    uv run --project oracle python -u oracle/gated_fixed_point_loop.py --n0-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle.d4_unified import FIXED_SHARE_EPS, D4Block, D4BlockState, D4Config, D4Model, D4State


@dataclass(frozen=True)
class GatedLoopConfig:
    """Hyperparamètres de la boucle à point fixe gâtée (validation stricte aux bornes)."""

    d_state: int
    d_input: int | None = None
    d_memory: int = 0
    k_min: int = 4
    k_max: int = 12
    grad_steps: int = 3
    gate_bias_init: float = -0.75
    fp_penalty_weight: float = 0.05
    stop_tol: float = 1e-2
    max_eval_steps: int = 32
    eps: float = 1e-8
    detach_memory: bool = True

    def __post_init__(self) -> None:
        if self.d_state < 1:
            raise ValueError(f"d_state doit être >= 1, reçu {self.d_state}")
        if self.d_input is not None and self.d_input < 1:
            raise ValueError(f"d_input doit être >= 1, reçu {self.d_input}")
        if self.d_memory < 0:
            raise ValueError(f"d_memory doit être >= 0, reçu {self.d_memory}")
        if self.k_min < 1 or self.k_max < self.k_min:
            raise ValueError(f"bornes K invalides : k_min={self.k_min}, k_max={self.k_max}")
        if self.grad_steps < 1:
            raise ValueError(f"grad_steps doit être >= 1, reçu {self.grad_steps}")
        if self.fp_penalty_weight < 0.0:
            raise ValueError(
                f"fp_penalty_weight doit être >= 0.0, reçu {self.fp_penalty_weight}"
            )
        if self.stop_tol <= 0.0:
            raise ValueError(f"stop_tol doit être > 0.0, reçu {self.stop_tol}")
        if self.max_eval_steps < 1:
            raise ValueError(f"max_eval_steps doit être >= 1, reçu {self.max_eval_steps}")
        if self.eps <= 0.0:
            raise ValueError(f"eps doit être > 0.0, reçu {self.eps}")

    @property
    def resolved_d_input(self) -> int:
        """Retourne la dimension effective du contexte d'entrée."""
        return self.d_state if self.d_input is None else self.d_input


@dataclass(frozen=True)
class GatedLoopResult:
    """Sortie structurée d'une passe de `GatedFixedPointLoop`."""

    state: Tensor
    fp_penalty: Tensor
    steps_executed: int
    rel_residual: Tensor
    converged: bool
    detached_prefix_steps: int


class ExternalMemoryHook(Protocol):
    """Contrat lecture seule d'une mémoire externe découplée (faits hors boucle récurrente)."""

    def read(self, query: Tensor) -> Tensor:
        """Retourne un contexte mémoire aligné sur `query.shape[:-1]` sans muter la mémoire."""
        ...


def aggregate_size_invariant(
    x: Tensor,
    *,
    dim: int,
    mode: Literal["max", "mean"] = "max",
    mask: Tensor | None = None,
    keepdim: bool = False,
) -> Tensor:
    """Agrégation strictement invariante à la taille `N` (tropicale `max` ou `mean`, sans `1/sqrt(N)`).

    Garantit l'absence de dérive d'échelle lorsque la taille `N` change en OOD et gère les masques
    booléens sans produire de `NaN` ni de `-inf`.
    """
    if mode not in ("max", "mean"):
        raise ValueError(f"mode d'agrégation non supporté : {mode!r}")
    if mask is None:
        if mode == "max":
            return x.amax(dim=dim, keepdim=keepdim)
        return x.mean(dim=dim, keepdim=keepdim)

    mask_bool = mask.to(device=x.device, dtype=torch.bool)
    while mask_bool.ndim < x.ndim:
        mask_bool = mask_bool.unsqueeze(-1)
    mask_exp = mask_bool.expand_as(x)
    has_any = mask_exp.any(dim=dim, keepdim=keepdim)

    if mode == "max":
        neg_inf = torch.tensor(float("-inf"), device=x.device, dtype=x.dtype)
        masked = torch.where(mask_exp, x, neg_inf)
        reduced = masked.amax(dim=dim, keepdim=keepdim)
        return torch.where(has_any, reduced, torch.zeros_like(reduced))

    zero = torch.zeros((), device=x.device, dtype=x.dtype)
    masked_sum = torch.where(mask_exp, x, zero).sum(dim=dim, keepdim=keepdim)
    count = mask_exp.to(dtype=x.dtype).sum(dim=dim, keepdim=keepdim).clamp_min(1.0)
    return torch.where(has_any, masked_sum / count, torch.zeros_like(masked_sum))


def compute_relative_residual(h_next: Tensor, h_prev: Tensor, eps: float = 1e-8) -> Tensor:
    """Calcule le résidu relatif `||h_next - h_prev||_2 / (||h_prev||_2 + eps)` sur la dernière dim."""
    delta_norm: Tensor = torch.linalg.vector_norm(h_next - h_prev, dim=-1)
    base_norm: Tensor = torch.linalg.vector_norm(h_prev, dim=-1)
    return delta_norm / (base_norm + eps)


class GatedFixedPointCell(nn.Module):
    """Cellule de transition gâtée GRU `h_{k+1} = (1 - z_k) * h_k + z_k * cand`.

    Garantit le verrouillage progressif des états résolus via un biais de porte initial négatif
    et accepte un contexte mémoire externe en lecture seule strictement détaché.
    """

    def __init__(
        self,
        d_state: int,
        d_input: int | None = None,
        d_memory: int = 0,
        *,
        gate_bias_init: float = -0.75,
        detach_memory: bool = True,
        candidate_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.d_state = d_state
        self.d_input = d_state if d_input is None else d_input
        self.d_memory = d_memory
        self.detach_memory = detach_memory
        self.candidate_fn = candidate_fn

        in_dim = self.d_state + self.d_input + self.d_memory
        self.norm = nn.RMSNorm(self.d_state)
        self.gate_proj = nn.Linear(in_dim, self.d_state, bias=True)
        self.cand_proj = nn.Linear(in_dim, self.d_state, bias=True)
        nn.init.constant_(self.gate_proj.bias, gate_bias_init)

    def forward(
        self,
        h: Tensor,
        x_ctx: Tensor,
        *,
        mem_ctx: Tensor | None = None,
    ) -> Tensor:
        """Effectue un pas de contraction gâtée et retourne `h_next` de même forme que `h`."""
        h_norm: Tensor = self.norm(h)
        parts: list[Tensor] = [h_norm, x_ctx]
        if self.d_memory > 0:
            if mem_ctx is None:
                mem_part = h.new_zeros((*h.shape[:-1], self.d_memory))
            else:
                mem_part = mem_ctx.detach() if self.detach_memory else mem_ctx
            parts.append(mem_part)
        feats = torch.cat(parts, dim=-1)

        z = torch.sigmoid(self.gate_proj(feats))
        cand: Tensor = (
            self.candidate_fn(h_norm, x_ctx)
            if self.candidate_fn is not None
            else torch.tanh(self.cand_proj(feats))
        )
        return (1.0 - z) * h + z * cand


class GatedFixedPointLoop(nn.Module):
    """Boucle récurrente à point fixe avec Truncated BPTT et arrêt adaptatif.

    En entraînement (`adaptive=False`) : tire `K ~ Uniform{k_min..k_max}` (ou utilise `k_steps`),
    exécute `max(0, K - grad_steps)` pas sous `torch.no_grad()` suivis d'un `detach()`, puis
    propage les gradients sur les `min(K, grad_steps)` derniers pas et calcule la pénalité de
    contraction `fp_penalty_weight * mean((h_{K+1} - h_K.detach())^2)`.
    En inférence (`adaptive=True`) : déroule jusqu'à `max_eval_steps` et s'arrête dès que
    `max(||h_{k+1} - h_k|| / (||h_k|| + eps)) < stop_tol`.
    """

    def __init__(
        self,
        cfg: GatedLoopConfig,
        *,
        cell: GatedFixedPointCell | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.cell = (
            cell
            if cell is not None
            else GatedFixedPointCell(
                d_state=cfg.d_state,
                d_input=cfg.resolved_d_input,
                d_memory=cfg.d_memory,
                gate_bias_init=cfg.gate_bias_init,
                detach_memory=cfg.detach_memory,
            )
        )

    def _resolve_memory(
        self,
        h_ref: Tensor,
        memory_hook: ExternalMemoryHook | None,
        mem_ctx: Tensor | None,
    ) -> Tensor | None:
        if mem_ctx is not None:
            return mem_ctx.detach() if self.cfg.detach_memory else mem_ctx
        if memory_hook is not None:
            with torch.no_grad():
                read_val = memory_hook.read(h_ref.detach())
            return read_val.detach() if self.cfg.detach_memory else read_val
        return None

    def forward(
        self,
        h_init: Tensor,
        x_ctx: Tensor,
        *,
        memory_hook: ExternalMemoryHook | None = None,
        mem_ctx: Tensor | None = None,
        k_steps: int | None = None,
        adaptive: bool | None = None,
        compute_fp_penalty: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> GatedLoopResult:
        """Exécute la boucle à point fixe et retourne `GatedLoopResult`."""
        use_adaptive = (not self.training) if adaptive is None else adaptive
        do_fp_penalty = self.training if compute_fp_penalty is None else compute_fp_penalty
        resolved_mem = self._resolve_memory(h_init, memory_hook, mem_ctx)

        if use_adaptive:
            max_steps = self.cfg.max_eval_steps if k_steps is None else k_steps
            if max_steps < 1:
                raise ValueError(f"k_steps doit être >= 1, reçu {max_steps}")
            h = h_init
            rel_res = h.new_zeros(h.shape[:-1])
            converged = False
            steps_executed = 0
            for step in range(1, max_steps + 1):
                h_next: Tensor = self.cell(h, x_ctx, mem_ctx=resolved_mem)
                rel_res = compute_relative_residual(h_next, h, self.cfg.eps)
                h = h_next
                steps_executed = step
                if float(rel_res.amax().item()) < self.cfg.stop_tol:
                    converged = True
                    break
            if do_fp_penalty and self.cfg.fp_penalty_weight > 0.0:
                h_extra: Tensor = self.cell(h, x_ctx, mem_ctx=resolved_mem)
                fp_penalty = self.cfg.fp_penalty_weight * ((h_extra - h.detach()) ** 2).mean()
            else:
                fp_penalty = h.new_zeros(())
            return GatedLoopResult(
                state=h,
                fp_penalty=fp_penalty,
                steps_executed=steps_executed,
                rel_residual=rel_res,
                converged=converged,
                detached_prefix_steps=0,
            )

        if k_steps is None:
            total_k = int(
                torch.randint(
                    self.cfg.k_min,
                    self.cfg.k_max + 1,
                    (1,),
                    generator=generator,
                ).item()
            )
        else:
            if k_steps < 1:
                raise ValueError(f"k_steps doit être >= 1, reçu {k_steps}")
            total_k = k_steps

        n_grad = min(total_k, self.cfg.grad_steps)
        n_prefix = total_k - n_grad

        h = h_init
        if n_prefix > 0:
            x_ctx_ng = x_ctx.detach()
            with torch.no_grad():
                for _ in range(n_prefix):
                    h = self.cell(h, x_ctx_ng, mem_ctx=resolved_mem)
            h = h.detach()

        rel_res = h.new_zeros(h.shape[:-1])
        for _ in range(n_grad):
            h_prev = h
            h = self.cell(h, x_ctx, mem_ctx=resolved_mem)
            rel_res = compute_relative_residual(h, h_prev, self.cfg.eps)

        if do_fp_penalty and self.cfg.fp_penalty_weight > 0.0:
            h_extra = self.cell(h, x_ctx, mem_ctx=resolved_mem)
            fp_penalty = self.cfg.fp_penalty_weight * ((h_extra - h.detach()) ** 2).mean()
        else:
            fp_penalty = h.new_zeros(())

        converged = float(rel_res.amax().item()) < self.cfg.stop_tol
        return GatedLoopResult(
            state=h,
            fp_penalty=fp_penalty,
            steps_executed=total_k,
            rel_residual=rel_res,
            converged=converged,
            detached_prefix_steps=n_prefix,
        )


class DetachedKVMemoryHook:
    """Adaptateur mémoire externe clé-valeur en lecture seule (découplé de la boucle).

    Permet de fournir un rappel factuel associatif (cosinus) sans jamais propager de gradient ni
    forcer les poids de la boucle à mémoriser des faits purs.
    """

    def __init__(self, keys: Tensor, values: Tensor, *, temperature: float = 10.0) -> None:
        if keys.ndim != 2 or values.ndim != 2 or keys.size(0) != values.size(0):
            raise ValueError("keys [M, d_k] et values [M, d_v] doivent partager M")
        self._keys = F.normalize(keys.detach(), dim=-1)
        self._values = values.detach()
        self._temperature = temperature

    @torch.no_grad()
    def read(self, query: Tensor) -> Tensor:
        """Lecture associative normalisée `Kraft = 1` sur la mémoire figée."""
        q_norm = F.normalize(query.detach(), dim=-1)
        keys = self._keys.to(device=q_norm.device, dtype=q_norm.dtype)
        values = self._values.to(device=q_norm.device, dtype=q_norm.dtype)
        scores = self._temperature * torch.matmul(q_norm, keys.transpose(0, 1))
        weights = F.softmax(scores, dim=-1)
        return torch.matmul(weights, values)


class D4GatedLoopRefiner(nn.Module):
    """Enveloppe opt-in reliant `D4Model` (`oracle/d4_unified.py`) à `GatedFixedPointLoop`.

    Raffine l'état relationnel `h_rel` par point fixe gâté en conditionnant sur la lecture
    épisodique Kalman-RLS détachée (`ep_o`), tout en préservant strictement :
      - la causalité (application point-par-point en temps `t`, 0 fuite future),
      - l'invariance `Kraft = 1` sur `p_mix` (mélange Fixed-Share canonique de `D4Model`),
      - le découplage entre mémoire factuelle épisodique et raisonnement itératif.
    """

    def __init__(
        self,
        base_model: D4Model,
        loop_cfg: GatedLoopConfig | None = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        cfg = (
            loop_cfg
            if loop_cfg is not None
            else GatedLoopConfig(
                d_state=base_model.cfg.d_rel,
                d_input=base_model.cfg.d_rel,
                d_memory=base_model.cfg.d_head,
            )
        )
        if cfg.d_state != base_model.cfg.d_rel:
            raise ValueError(
                f"loop_cfg.d_state ({cfg.d_state}) doit égaler base_model.cfg.d_rel "
                f"({base_model.cfg.d_rel})"
            )
        self.loop = GatedFixedPointLoop(cfg)

    def forward(
        self,
        x: Tensor,
        state: D4State | None = None,
        *,
        use_chunk_wy: bool = True,
        k_steps: int | None = None,
        adaptive: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor | D4State | GatedLoopResult]:
        """Passe avant `D4Model` enrichie du raffinement à point fixe gâté sur `h_rel`."""
        bm = self.base_model
        u_seq, stats, kappa_seq, next_frame = bm._build_dynamic_frame_and_stats(
            x, prev_frame=None if state is None else state.frame
        )
        h_rel: Tensor = bm.in_rel(torch.cat((u_seq, stats), dim=-1))
        h_sem: Tensor = bm.e_lex(x)

        next_blocks: list[D4BlockState] = []
        ep_o_acc: Tensor | None = None
        ep_v_acc: Tensor | None = None
        n_ep_seen = 0
        for idx, blk in enumerate(bm.blocks):
            assert isinstance(blk, D4Block)
            b_in = None if state is None else state.blocks[idx]
            h_rel, h_sem, b_out, ep_o, ep_v = blk(
                h_rel, h_sem, u_seq, state=b_in, use_chunk_wy=use_chunk_wy
            )
            next_blocks.append(b_out)
            if ep_o is not None and ep_v is not None:
                ep_o_acc = ep_o if ep_o_acc is None else ep_o_acc + ep_o
                ep_v_acc = ep_v if ep_v_acc is None else ep_v_acc + ep_v
                n_ep_seen += 1

        ep_mean = (
            (ep_o_acc / float(n_ep_seen))
            if ep_o_acc is not None
            else h_rel.new_zeros((x.size(0), x.size(1), bm.cfg.d_head))
        )
        mem_ctx: Tensor | None = ep_mean if self.loop.cfg.d_memory > 0 else None
        loop_res: GatedLoopResult = self.loop(
            h_rel,
            h_rel,
            mem_ctx=mem_ctx,
            k_steps=k_steps,
            adaptive=adaptive,
            generator=generator,
        )
        h_rel_refined = loop_res.state

        o_rel: Tensor = bm.out_rel_proj(bm.out_rel_norm(h_rel_refined)).float()
        if ep_o_acc is not None:
            o_rel = o_rel + F.softplus(bm.ep_readout_gain) * (ep_o_acc / float(n_ep_seen))
        v_kal_mean = (
            torch.zeros(x.shape, device=x.device, dtype=torch.float32)
            if ep_v_acc is None
            else (ep_v_acc / float(n_ep_seen))
        )

        tau = bm.log_tau.clamp(-2.0, 5.0).exp()
        u_frame_pad = bm.get_buffer("u_frame_pad").float()
        o_scores = tau * torch.matmul(o_rel, u_frame_pad)
        logits_mem = o_scores.gather(-1, kappa_seq)
        p_mem = F.softmax(logits_mem, dim=-1)

        logits_sem = bm.out_sem_head(bm.out_sem_norm(h_sem)).float()
        p_sem = F.softmax(logits_sem, dim=-1)

        bsz, seq_len = x.shape
        if state is None:
            w_sem = p_mem.new_full((bsz,), 0.5)
            w_mem = p_mem.new_full((bsz,), 0.5)
            prev_ps: Tensor | None = None
            prev_pm: Tensor | None = None
        else:
            w_sem = state.w_sem.to(device=p_mem.device, dtype=p_mem.dtype)
            w_mem = state.w_mem.to(device=p_mem.device, dtype=p_mem.dtype)
            prev_ps = (
                None
                if state.last_p_sem is None
                else state.last_p_sem.to(device=p_mem.device, dtype=p_mem.dtype)
            )
            prev_pm = (
                None
                if state.last_p_mem is None
                else state.last_p_mem.to(device=p_mem.device, dtype=p_mem.dtype)
            )

        p_mix_list: list[Tensor] = []
        w_mem_list: list[Tensor] = []
        x_long = x.to(dtype=torch.long)
        for t in range(seq_len):
            if t == 0 and prev_ps is not None and prev_pm is not None:
                xt = x_long[:, 0]
                ps_prev = prev_ps.gather(-1, xt.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
                pm_prev = prev_pm.gather(-1, xt.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
                num_s = w_sem * ps_prev
                num_m = w_mem * pm_prev
                denom = (num_s + num_m).clamp_min(1e-20)
                w_sem = (1.0 - FIXED_SHARE_EPS) * (num_s / denom) + 0.5 * FIXED_SHARE_EPS
                w_mem = (1.0 - FIXED_SHARE_EPS) * (num_m / denom) + 0.5 * FIXED_SHARE_EPS
            elif t > 0:
                xt = x_long[:, t]
                ps_prev = p_sem[:, t - 1].gather(-1, xt.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
                pm_prev = p_mem[:, t - 1].gather(-1, xt.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
                num_s = w_sem * ps_prev
                num_m = w_mem * pm_prev
                denom = (num_s + num_m).clamp_min(1e-20)
                w_sem = (1.0 - FIXED_SHARE_EPS) * (num_s / denom) + 0.5 * FIXED_SHARE_EPS
                w_mem = (1.0 - FIXED_SHARE_EPS) * (num_m / denom) + 0.5 * FIXED_SHARE_EPS
            w_mem_list.append(w_mem)
            p_t = w_sem.view(bsz, 1) * p_sem[:, t] + w_mem.view(bsz, 1) * p_mem[:, t]
            p_mix_list.append(p_t)
        p_mix = torch.stack(p_mix_list, dim=1)
        w_mem_seq = torch.stack(w_mem_list, dim=1)

        h_ent = -(p_mix * p_mix.clamp_min(1e-12).log()).sum(dim=-1)
        m_conf = o_rel.norm(dim=-1)
        p_avg = 0.5 * (p_sem + p_mem)
        jsd = 0.5 * (
            (p_sem * (p_sem.clamp_min(1e-12).log() - p_avg.clamp_min(1e-12).log())).sum(dim=-1)
            + (p_mem * (p_mem.clamp_min(1e-12).log() - p_avg.clamp_min(1e-12).log())).sum(dim=-1)
        )
        xi = torch.stack(
            (
                h_ent,
                m_conf,
                w_mem_seq,
                jsd,
                torch.log1p(v_kal_mean.clamp_min(0.0)),
                torch.ones_like(h_ent),
            ),
            dim=-1,
        )
        voi = F.softplus(bm.w_voi(xi)).squeeze(-1)
        risk = torch.sigmoid(bm.w_abs(xi)).squeeze(-1)
        next_state = D4State(
            frame=next_frame,
            blocks=tuple(next_blocks),
            w_sem=w_sem.detach(),
            w_mem=w_mem.detach(),
            last_p_sem=p_sem[:, -1].detach(),
            last_p_mem=p_mem[:, -1].detach(),
        )
        return {
            "p_mix": p_mix,
            "p_mem": p_mem,
            "p_sem": p_sem,
            "h_rel": h_rel_refined,
            "v_kal": v_kal_mean,
            "voi": voi,
            "risk": risk,
            "state": next_state,
            "fp_penalty": loop_res.fp_penalty,
            "loop_result": loop_res,
        }


def run_all_n0() -> dict[str, object]:
    """Exécute les portes N0 rapides (< 5 s CPU) sur la boucle gâtée et le branchement D4."""
    t0 = time.perf_counter()
    torch.manual_seed(42)

    # N0-1 : Truncated BPTT exact (0 fuite sur h_init, gradients finis sur les derniers pas).
    cfg = GatedLoopConfig(d_state=16, k_min=4, k_max=10, grad_steps=3, fp_penalty_weight=0.05)
    loop = GatedFixedPointLoop(cfg)
    loop.train()
    h_init = torch.randn(4, 16, requires_grad=True)
    x_ctx = torch.randn(4, 16, requires_grad=True)
    res: GatedLoopResult = loop(h_init, x_ctx, k_steps=8, adaptive=False)
    loss = res.state.pow(2).mean() + res.fp_penalty
    loss.backward()  # type: ignore[no-untyped-call]
    tbptt_no_leak = h_init.grad is None
    grads_finite = all(
        p.grad is not None and bool(torch.isfinite(p.grad).all().item())
        for p in loop.parameters()
    )
    n0_1 = {
        "detached_prefix_steps": res.detached_prefix_steps,
        "h_init_grad_none": tbptt_no_leak,
        "params_grads_finite": grads_finite,
        "pass": res.detached_prefix_steps == 5 and tbptt_no_leak and grads_finite,
    }

    # N0-2 : Invariance de taille de l'agrégation tropicale `max` (N=8 -> N=24).
    base = torch.randn(3, 8, 16)
    tiled = base.repeat(1, 3, 1)
    agg_err = float(
        (
            aggregate_size_invariant(base, dim=1, mode="max")
            - aggregate_size_invariant(tiled, dim=1, mode="max")
        )
        .abs()
        .max()
        .item()
    )
    n0_2 = {"max_abs_err_N8_vs_N24": agg_err, "pass": agg_err < 1e-6}

    # N0-3 : Intégration D4GatedLoopRefiner (Kraft=1 + causalité stricte 0.0).
    d4 = D4Model(D4Config())
    refiner = D4GatedLoopRefiner(d4)
    refiner.eval()
    seq = torch.randint(0, 256, (2, 16), dtype=torch.long)
    seq_pert = seq.clone()
    seq_pert[:, 8:] = (seq_pert[:, 8:] + 13) % 256
    with torch.no_grad():
        out_a = refiner(seq, adaptive=True)
        out_b = refiner(seq_pert, adaptive=True)
    p_a = out_a["p_mix"]
    p_b = out_b["p_mix"]
    assert isinstance(p_a, Tensor) and isinstance(p_b, Tensor)
    kraft_err = float((p_a.sum(dim=-1) - 1.0).abs().max().item())
    causal_leak = float((p_a[:, :8] - p_b[:, :8]).abs().max().item())
    n0_3 = {
        "kraft_err": kraft_err,
        "causal_leak": causal_leak,
        "pass": kraft_err < 1e-6 and causal_leak == 0.0,
    }

    all_pass = bool(n0_1["pass"] and n0_2["pass"] and n0_3["pass"])
    return {
        "experiment_id": "GATED_FIXED_POINT_LOOP_N0",
        "N0_1_truncated_bptt": n0_1,
        "N0_2_size_invariant_agg": n0_2,
        "N0_3_d4_refiner_kraft_causality": n0_3,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "all_n0_pass": all_pass,
    }


def main() -> None:
    """Point d'entrée CLI pour la vérification N0."""
    parser = argparse.ArgumentParser(description="Vérification N0 de GatedFixedPointLoop")
    parser.add_argument("--n0-only", action="store_true", help="Exécuter les portes N0 CPU")
    parser.parse_args()
    report = run_all_n0()
    status = "PASS" if report["all_n0_pass"] else "FAIL"
    print(f"GATED_FIXED_POINT_LOOP N0 {status}: {json.dumps(report)}")
    if not report["all_n0_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
