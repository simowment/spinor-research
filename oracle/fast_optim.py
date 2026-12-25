"""Optimiseurs et readout vectorisés à faible overhead Python/CUDA pour `oracle/`.

Fournit deux équivalents algébriquement exacts de `MuonAdamW` et `EmaRmsReadout` :
  1. `FastMuonAdamW` : même partition chirurgicale de paramètres que `MuonAdamW`, avec
     regroupement des matrices 2D Muon par forme `(rows, cols, dtype, device)` dans des
     seaux contigus `[G, rows, cols]` pour exécuter le momentum de Nesterov et
     Newton-Schulz 5 en `torch.bmm` batché (compilé via `torch.compile` sur CUDA) et
     les groupes AdamW via `torch.optim.AdamW(..., fused=...)` sur CUDA.
  2. `FastEmaRmsReadout` : même loi EMA + restauration de norme RMS par ligne que
     `EmaRmsReadout`, mais exécutée via `torch._foreach_*` et réductions 2D regroupées
     par forme pour éliminer les dizaines de lancements de noyaux séquentiels.
  3. `clip_grad_norm_fast` : écrêtage global via le chemin vectorisé `foreach` de PyTorch.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
from torch import Tensor, nn


def _batched_ns5(g: Tensor, steps: int = 5) -> Tensor:
    """Orthogonalisation Newton-Schulz d'ordre 5 batchée sur `[G, rows, cols]`."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16() if g.is_cuda else g.float()
    transposed = x.shape[1] > x.shape[2]
    if transposed:
        x = x.transpose(1, 2)
    norms = torch.linalg.matrix_norm(x, ord="fro", keepdim=True)
    x = x / (norms + 1e-7)
    for _ in range(steps):
        a_m = torch.bmm(x, x.transpose(1, 2))
        b_m = b * a_m + c * torch.bmm(a_m, a_m)
        x = a * x + torch.bmm(b_m, x)
    if transposed:
        x = x.transpose(1, 2)
    out: Tensor = x.to(g.dtype)
    return out


@dataclass
class _MuonBucket:
    """Seau contigu de matrices 2D Muon partageant `(rows, cols, dtype, device)`."""

    params: tuple[Tensor, ...]
    bufs: Tensor
    rms_scale: float


class FastMuonAdamW:
    """Partition Muon (2D batché par forme) + AdamW (`fused` sur CUDA), parité exacte `MuonAdamW`."""

    def __init__(
        self,
        model: nn.Module,
        *,
        lr_muon: float = 0.02,
        lr_adam: float = 3e-3,
        wd_muon: float = 0.01,
        wd_adam: float = 0.01,
        momentum: float = 0.95,
        ns_steps: int = 5,
    ) -> None:
        if ns_steps < 1:
            raise ValueError(f"ns_steps doit être >= 1, reçu {ns_steps}")
        self.lr_muon_base = lr_muon
        self.lr_adam_base = lr_adam
        self.wd_muon = wd_muon
        self.momentum = momentum
        self.ns_steps = ns_steps

        muon_params: list[nn.Parameter] = []
        adam_decay: list[nn.Parameter] = []
        adam_nodecay: list[nn.Parameter] = []
        adam_gates: list[nn.Parameter] = []
        adam_router: list[nn.Parameter] = []

        seen: set[int] = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            low = name.lower()
            if "router_" in low:
                adam_router.append(p)
            elif any(k in low for k in ("w_gamma", "w_beta", "a_log")):
                adam_gates.append(p)
            elif any(k in low for k in ("emb", "head")):
                adam_decay.append(p)
            elif p.ndim == 2 and min(p.shape) >= 16 and "norm" not in low:
                muon_params.append(p)
            else:
                adam_nodecay.append(p)

        self.muon_params = muon_params
        grouped: dict[tuple[int, int, torch.dtype, torch.device], list[nn.Parameter]] = {}
        for p in muon_params:
            key = (int(p.shape[0]), int(p.shape[1]), p.dtype, p.device)
            grouped.setdefault(key, []).append(p)

        self.buckets: list[_MuonBucket] = []
        has_cuda_muon = False
        for (rows, cols, dtype, device), params in grouped.items():
            if device.type == "cuda":
                has_cuda_muon = True
            bufs = torch.zeros((len(params), rows, cols), dtype=dtype, device=device)
            rms_scale = math.sqrt(max(1.0, float(rows) / float(cols)))
            self.buckets.append(_MuonBucket(params=tuple(params), bufs=bufs, rms_scale=rms_scale))

        self._ns5_fn: Callable[[Tensor, int], Tensor]
        if has_cuda_muon:
            self._ns5_fn = torch.compile(_batched_ns5)
        else:
            self._ns5_fn = _batched_ns5

        all_adam = adam_decay + adam_nodecay + adam_gates + adam_router
        use_fused = len(all_adam) > 0 and all(p.is_cuda and p.is_floating_point() for p in all_adam)
        adam_candidates: tuple[tuple[list[nn.Parameter], float, float], ...] = (
            (adam_decay, lr_adam, wd_adam),
            (adam_nodecay, lr_adam, 0.0),
            (adam_gates, 0.5 * lr_adam, 0.0),
            (adam_router, 0.3 * lr_adam, 0.0),
        )
        adam_groups = [
            {"params": params_g, "lr": lr_g, "weight_decay": wd_g}
            for params_g, lr_g, wd_g in adam_candidates
            if params_g
        ]
        self._adam_base_lrs: tuple[float, ...] = tuple(
            lr_g for params_g, lr_g, _ in adam_candidates if params_g
        )
        self.adam = torch.optim.AdamW(
            adam_groups,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=use_fused,
        )
        self._lr_scale = 1.0

    def set_lr_scale(self, scale: float) -> None:
        """Applique un facteur multiplicatif global aux taux d'apprentissage Muon et AdamW."""
        self._lr_scale = scale
        for pg, blr in zip(self.adam.param_groups, self._adam_base_lrs, strict=True):
            pg["lr"] = blr * scale

    def zero_grad(self) -> None:
        """Réinitialise tous les gradients à `None` sans allocation."""
        self.adam.zero_grad(set_to_none=True)
        for p in self.muon_params:
            p.grad = None

    @torch.no_grad()
    def step(self) -> None:
        """Exécute un pas Muon batché (`torch.bmm` + NS5) puis un pas AdamW."""
        lr_m = self.lr_muon_base * self._lr_scale
        mom = self.momentum
        wd_factor = 1.0 - lr_m * self.wd_muon

        for bucket in self.buckets:
            n_total = len(bucket.params)
            active_indices: list[int] = []
            active_params: list[Tensor] = []
            active_grads: list[Tensor] = []
            for idx, p in enumerate(bucket.params):
                if p.grad is not None:
                    active_indices.append(idx)
                    active_params.append(p)
                    active_grads.append(p.grad)
            n_active = len(active_params)
            if n_active == 0:
                continue

            if n_active == n_total:
                grads = active_grads[0].unsqueeze(0) if n_total == 1 else torch.stack(active_grads)
                bucket.bufs.mul_(mom).add_(grads)
                g_nes = torch.add(grads, bucket.bufs, alpha=mom)
                upd = self._ns5_fn(g_nes, self.ns_steps).to(bucket.bufs.dtype)
                torch._foreach_mul_(bucket.params, wd_factor)
                updates = [upd[0]] if n_total == 1 else list(upd.unbind(0))
                torch._foreach_add_(bucket.params, updates, alpha=-lr_m * bucket.rms_scale)
            else:
                idx_t = torch.tensor(active_indices, dtype=torch.long, device=bucket.bufs.device)
                grads = active_grads[0].unsqueeze(0) if n_active == 1 else torch.stack(active_grads)
                sub_bufs = bucket.bufs.index_select(0, idx_t)
                sub_bufs.mul_(mom).add_(grads)
                bucket.bufs.index_copy_(0, idx_t, sub_bufs)
                g_nes = torch.add(grads, sub_bufs, alpha=mom)
                upd = self._ns5_fn(g_nes, self.ns_steps).to(bucket.bufs.dtype)
                torch._foreach_mul_(active_params, wd_factor)
                updates = [upd[0]] if n_active == 1 else list(upd.unbind(0))
                torch._foreach_add_(active_params, updates, alpha=-lr_m * bucket.rms_scale)

        self.adam.step()


class FastEmaRmsReadout:
    """EMA des poids + restauration de norme RMS par ligne vectorisés via `torch._foreach_*`."""

    def __init__(self, model: nn.Module, tau_ema: float = 80.0, tau_rms: float = 40.0) -> None:
        self.decay_ema = math.exp(-1.0 / max(1.0, tau_ema))
        self.decay_rms = math.exp(-1.0 / max(1.0, tau_rms))
        self.ema_params: list[Tensor] = []
        self.rms_sq: list[Tensor | None] = []
        self.initialized = False
        self._params: list[nn.Parameter] = [p for p in model.parameters() if p.requires_grad]
        self._params_t: tuple[Tensor, ...] = tuple(self._params)
        self._all_fp32: bool = all(p.dtype == torch.float32 for p in self._params)
        self._dtype_groups: dict[torch.dtype, list[int]] = {}
        self._idx_2d: list[int] = []
        self._rms_sq_2d: list[Tensor] = []
        self._rms_groups: list[list[int]] = []

        shape_to_positions: dict[tuple[int, int, torch.device], list[int]] = {}
        for idx, p in enumerate(self._params):
            self._dtype_groups.setdefault(p.dtype, []).append(idx)
            if p.ndim == 2:
                pos_2d = len(self._idx_2d)
                self._idx_2d.append(idx)
                key = (int(p.shape[0]), int(p.shape[1]), p.device)
                shape_to_positions.setdefault(key, []).append(pos_2d)
        self._rms_groups = list(shape_to_positions.values())

    @torch.no_grad()
    def update(self) -> None:
        """Met à jour les tampons EMA et RMS-carré par ligne en opérations vectorisées."""
        if not self.initialized:
            self.ema_params = [p.detach().float().clone() for p in self._params]
            self.rms_sq = [
                p.detach().float().pow(2).sum(dim=1, keepdim=True) if p.ndim == 2 else None
                for p in self._params
            ]
            self._rms_sq_2d = [rsq for i in self._idx_2d if (rsq := self.rms_sq[i]) is not None]
            self.initialized = True
            return

        if not self._params:
            return
        d_e = self.decay_ema
        d_r = self.decay_rms
        pf_list: list[Tensor] = (
            [p.detach() for p in self._params]
            if self._all_fp32
            else [
                p.detach() if p.dtype == torch.float32 else p.detach().float() for p in self._params
            ]
        )
        torch._foreach_mul_(self.ema_params, d_e)
        torch._foreach_add_(self.ema_params, pf_list, alpha=1.0 - d_e)

        if self._idx_2d:
            n_2d = len(self._idx_2d)
            cur_sq_2d: list[Tensor | None] = [None] * n_2d
            for grp in self._rms_groups:
                if len(grp) == 1:
                    pos = grp[0]
                    t = pf_list[self._idx_2d[pos]]
                    cur_sq_2d[pos] = t.pow(2).sum(dim=1, keepdim=True)
                else:
                    stacked = torch.stack([pf_list[self._idx_2d[pos]] for pos in grp], dim=0)
                    sq_stacked = stacked.pow(2).sum(dim=2, keepdim=True)
                    for pos, sq_t in zip(grp, sq_stacked.unbind(0), strict=True):
                        cur_sq_2d[pos] = sq_t
            cur_sq_ready = [t for t in cur_sq_2d if t is not None]
            torch._foreach_mul_(self._rms_sq_2d, d_r)
            torch._foreach_add_(self._rms_sq_2d, cur_sq_ready, alpha=1.0 - d_r)

    @torch.no_grad()
    def apply_and_stash(self) -> list[Tensor]:
        """Applique les poids EMA restaurés en norme par ligne et retourne les poids originaux."""
        stash = [p.detach().clone() for p in self._params]
        if not self.initialized or not self._params:
            return stash

        targets = [t.clone() for t in self.ema_params]
        if self._idx_2d:
            for grp in self._rms_groups:
                if len(grp) == 1:
                    pos = grp[0]
                    target = targets[self._idx_2d[pos]]
                    rsq = self._rms_sq_2d[pos]
                    cur_norm = target.norm(dim=1, keepdim=True).clamp_min(1e-12)
                    target.mul_(rsq.sqrt() / cur_norm)
                else:
                    stacked = torch.stack([targets[self._idx_2d[pos]] for pos in grp], dim=0)
                    rsq_s = torch.stack([self._rms_sq_2d[pos] for pos in grp], dim=0)
                    cur_norm = stacked.norm(dim=2, keepdim=True).clamp_min(1e-12)
                    stacked.mul_(rsq_s.sqrt() / cur_norm)
                    for pos, t_scaled in zip(grp, stacked.unbind(0), strict=True):
                        targets[self._idx_2d[pos]] = t_scaled

        if self._all_fp32:
            torch._foreach_copy_(self._params_t, targets)
        else:
            for dtype, indices in self._dtype_groups.items():
                dst_list: list[Tensor] = [self._params_t[i] for i in indices]
                src_list = [
                    targets[i] if targets[i].dtype == dtype else targets[i].to(dtype)
                    for i in indices
                ]
                torch._foreach_copy_(dst_list, src_list)
        return stash

    @torch.no_grad()
    def restore(self, stash: list[Tensor]) -> None:
        """Restaure les poids originaux avant la suite de l'entraînement."""
        if len(stash) != len(self._params):
            raise ValueError(
                f"Taille de stash incohérente : reçu {len(stash)}, attendu {len(self._params)}"
            )
        if self._params_t:
            torch._foreach_copy_(self._params_t, stash)


def clip_grad_norm_fast(
    params: Iterable[nn.Parameter] | Iterable[Tensor],
    max_norm: float,
    norm_type: float = 2.0,
) -> Tensor:
    """Écrête la norme globale des gradients via le chemin vectorisé `foreach` de PyTorch."""
    param_list = list(params)
    if not param_list:
        return torch.tensor(0.0)
    return torch.nn.utils.clip_grad_norm_(param_list, max_norm, norm_type=norm_type, foreach=True)
