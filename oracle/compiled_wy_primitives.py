"""Compilation analytique de primitives `Householder-WY` dans `KleinBoundedWYLM` / `HouseholderWYLM`.

Injecte des têtes algorithmiques exactes (induction 1-pas, RAM sélective 2-pas, réflexion `O(d)`)
directement dans les poids existants sans ajouter de paramètres ni de surcoût en `forward` ou
`step_decode`. Fournit le gel sélectif bit-exact compatible `BoundsMuonAdamW`, l'ablation causale
temporaire et la mesure des portes `beta`.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import torch
from oracle.householder_wy import HouseholderWYBlock, HouseholderWYLayer, HouseholderWYLM
from oracle.sl2c_spinor import _KleinLinear
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

PrimitiveKind = Literal["induct_1", "induct_2", "orth_reflect"]


@dataclass(frozen=True)
class CompiledHeadSpec:
    """Spécification d'une primitive compilée dans une tête `(layer_idx, head_idx)`."""

    layer_idx: int
    head_idx: int
    kind: PrimitiveKind
    freeze_core: bool = True
    beta_bias: float = 0.0
    dt_target: float = 1e-4
    w_o_scale: float | None = None


@dataclass(frozen=True)
class _FrozenSlice:
    """Snapshot immuable d'une tranche gelée sur la dimension `0` d'un paramètre."""

    param: nn.Parameter
    sl: slice
    snapshot: Tensor


@dataclass(frozen=True)
class _CompiledOutputSlice:
    """Référence vers les colonnes `w_o[:, sl]` d'une tête compilée (ablation causale)."""

    w_o_weight: nn.Parameter
    sl: slice


def _unwrap_linear(mod: nn.Module) -> nn.Linear:
    """Retourne le `nn.Linear` interne si `mod` est enveloppé par `_KleinLinear`."""
    lin = mod.linear if isinstance(mod, _KleinLinear) else mod
    if not isinstance(lin, nn.Linear):
        raise TypeError(f"Attendu nn.Linear ou _KleinLinear, reçu {type(mod).__name__}")
    return lin


def _get_wy_layer(model: HouseholderWYLM, layer_idx: int) -> HouseholderWYLayer:
    """Valide `layer_idx` et retourne la couche `HouseholderWYLayer` correspondante."""
    if not (0 <= layer_idx < len(model.blocks)):
        raise IndexError(f"layer_idx={layer_idx} hors de [0, {len(model.blocks) - 1}]")
    blk = model.blocks[layer_idx]
    if not isinstance(blk, HouseholderWYBlock):
        raise TypeError(f"Bloc {layer_idx} n'est pas un HouseholderWYBlock")
    return blk.wy


def _validate_specs(model: HouseholderWYLM, specs: Sequence[CompiledHeadSpec]) -> None:
    """Vérifie la compatibilité géométrique et l'unicité `(layer_idx, head_idx)` des specs."""
    seen: set[tuple[int, int]] = set()
    for spec in specs:
        key = (spec.layer_idx, spec.head_idx)
        if key in seen:
            raise ValueError(f"Spec dupliquée pour (layer_idx={key[0]}, head_idx={key[1]})")
        seen.add(key)
        wy = _get_wy_layer(model, spec.layer_idx)
        if not (0 <= spec.head_idx < wy.n_heads):
            raise IndexError(f"head_idx={spec.head_idx} hors de [0, {wy.n_heads - 1}]")
        if wy.n_h != 1:
            raise ValueError(f"Couche {spec.layer_idx}: n_h={wy.n_h} non supporté (attendu n_h=1)")
        if not wy.use_conv or wy.conv_q is None or wy.conv_k is None or wy.conv_v is None:
            raise ValueError(f"Couche {spec.layer_idx}: use_conv=True requis")
        min_k = 3 if spec.kind == "induct_2" else (2 if spec.kind == "induct_1" else 1)
        if wy.conv_kernel < min_k:
            raise ValueError(f"Couche {spec.layer_idx}: conv_kernel {wy.conv_kernel} < {min_k}")
        if not math.isfinite(spec.beta_bias) or not math.isfinite(spec.dt_target):
            raise ValueError("beta_bias et dt_target doivent être finis")
        if spec.dt_target < 0.0:
            raise ValueError(f"dt_target négatif: {spec.dt_target}")
        s = spec.w_o_scale
        if s is not None and (not math.isfinite(s) or s <= 0.0):
            raise ValueError(f"w_o_scale invalide (fini > 0 requis): {s}")


def _sample_semi_orthogonal(
    rows: int, cols: int, gen: torch.Generator, *, device: torch.device, dtype: torch.dtype
) -> Tensor:
    """Échantillonne `Q ∈ R^{rows × cols}` avec `Q Q^T = I_{rows}` exactement via QR `fp32`."""
    if rows > cols:
        raise ValueError(f"rows={rows} > cols={cols} impossible pour une semi-orthogonale")
    q_mat, r_mat = torch.linalg.qr(
        torch.randn((cols, rows), generator=gen, dtype=torch.float32), mode="reduced"
    )
    signs = torch.where(torch.diagonal(r_mat) >= 0.0, 1.0, -1.0)
    return (q_mat * signs.unsqueeze(0)).T.contiguous().to(device=device, dtype=dtype)


def _apply_gate_priors(wy: HouseholderWYLayer, spec: CompiledHeadSpec) -> None:
    """Applique les priors de portes (`beta`, `gamma`, `a_log`, `dt_bias`) de `spec`."""
    h = spec.head_idx
    wy.w_beta.weight[h].zero_()
    assert wy.w_beta.bias is not None
    wy.w_beta.bias[h] = float(spec.beta_bias)
    wy.w_gamma.weight[h].zero_()
    wy.a_log[h] = 0.0
    wy.dt_bias[h] = math.log(math.expm1(max(float(spec.dt_target), 1e-6)))


@torch.no_grad()
def apply_gate_priors_only(model: HouseholderWYLM, specs: Sequence[CompiledHeadSpec]) -> None:
    """Applique uniquement les priors de portes sans modifier `w_q/k/v/o` ni `conv_*`."""
    spec_tuple = tuple(specs)
    _validate_specs(model, spec_tuple)
    for spec in spec_tuple:
        _apply_gate_priors(_get_wy_layer(model, spec.layer_idx), spec)


def default_n2_compiled_specs(
    n_layers: int, n_heads: int, *, freeze_core: bool = True
) -> tuple[CompiledHeadSpec, ...]:
    """Retourne les 4 têtes `N2` (6.25 % de 8×8), filtrées si `n_layers < 4` ou `n_heads < 4`."""
    if n_layers < 1 or n_heads < 1:
        raise ValueError(f"n_layers={n_layers} et n_heads={n_heads} doivent être >= 1")
    cands = (
        CompiledHeadSpec(0, 0, "induct_1", freeze_core, beta_bias=0.0, dt_target=1e-4),
        CompiledHeadSpec(1, 1, "induct_2", freeze_core, beta_bias=-2.5, dt_target=1e-5),
        CompiledHeadSpec(2, 2, "induct_1", freeze_core, beta_bias=-2.5, dt_target=1e-5),
        CompiledHeadSpec(3, 3, "orth_reflect", freeze_core, beta_bias=1.4, dt_target=1e-4),
    )
    return tuple(s for s in cands if s.layer_idx < n_layers and s.head_idx < n_heads)


def default_induction_specs(
    n_layers: int, n_heads: int, *, freeze_core: bool = True
) -> tuple[CompiledHeadSpec, ...]:
    """Pré-configuration sobre sur couche 0 (et 1 si `n_layers >= 2`) : `induct_1` + `induct_2`."""
    if n_layers < 1 or n_heads < 1:
        raise ValueError(f"n_layers={n_layers} et n_heads={n_heads} doivent être >= 1")
    out: list[CompiledHeadSpec] = []
    for layer_idx in (0, 1) if n_layers >= 2 else (0,):
        out.append(CompiledHeadSpec(layer_idx, 0, "induct_1", freeze_core, 0.0, 1e-4))
        if n_heads >= 2:
            out.append(CompiledHeadSpec(layer_idx, 1, "induct_2", freeze_core, -3.0, 1e-5))
    return tuple(out)


class CompiledHeadHandle:
    """Poignée de gel sélectif (`grad_masks` + restauration bit-exacte) et d'ablation causale."""

    def __init__(
        self,
        specs: tuple[CompiledHeadSpec, ...],
        frozen_slices: tuple[_FrozenSlice, ...],
        output_slices: tuple[_CompiledOutputSlice, ...],
    ) -> None:
        self.specs, self._frozen_slices, self._output_slices = specs, frozen_slices, output_slices
        self._hooks: list[RemovableHandle] = []

    def install_grad_masks(self) -> None:
        """Installe des hooks backward annulant uniquement les gradients des tranches gelées."""
        self.remove_grad_masks()
        grouped: dict[int, tuple[nn.Parameter, list[slice]]] = {}
        for item in self._frozen_slices:
            grouped.setdefault(id(item.param), (item.param, []))[1].append(item.sl)
        for param, slices in grouped.values():
            sls = tuple(slices)

            def _mask_hook(grad: Tensor, _sls: tuple[slice, ...] = sls) -> Tensor:
                masked = grad.clone()
                for sl in _sls:
                    masked[sl].zero_()
                return masked

            self._hooks.append(param.register_hook(_mask_hook))

    def remove_grad_masks(self) -> None:
        """Retire proprement tous les hooks de masquage de gradients installés."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    @torch.no_grad()
    def zero_frozen_grads(self) -> None:
        """Annule les gradients gelés après `backward()` sans hook (compatible `torch.compile`)."""
        for item in self._frozen_slices:
            if item.param.grad is not None:
                item.param.grad[item.sl].zero_()

    @torch.no_grad()
    def restore_frozen_cores(self) -> None:
        """Réinjecte bit-à-bit les snapshots gelés (immunité totale au `weight_decay`/NS5)."""
        for item in self._frozen_slices:
            item.param[item.sl].copy_(
                item.snapshot.to(device=item.param.device, dtype=item.param.dtype)
            )

    @torch.no_grad()
    def max_frozen_drift(self) -> float:
        """Retourne l'écart absolu maximal entre les tranches gelées et leurs snapshots initiaux."""
        max_err = 0.0
        for item in self._frozen_slices:
            snap = item.snapshot.to(device=item.param.device, dtype=item.param.dtype)
            max_err = max(max_err, float((item.param[item.sl] - snap).abs().max().item()))
        return max_err

    @contextmanager
    def ablate_compiled_heads_context(self) -> Iterator[None]:
        """Met à zéro `w_o[:, sl]` des têtes compilées le temps du contexte puis les restaure."""
        backups: list[tuple[nn.Parameter, slice, Tensor]] = []
        with torch.no_grad():
            for o in self._output_slices:
                backups.append((o.w_o_weight, o.sl, o.w_o_weight[:, o.sl].detach().clone()))
                o.w_o_weight[:, o.sl].zero_()
        try:
            yield
        finally:
            with torch.no_grad():
                for weight, sl, saved in backups:
                    weight[:, sl].copy_(saved)

    @contextmanager
    def ablate_single_head_context(self, layer_idx: int, head_idx: int) -> Iterator[None]:
        """Met à zéro `w_o[:, sl]` de la seule tête `(layer_idx, head_idx)` puis restaure."""
        pairs = zip(self.specs, self._output_slices, strict=True)
        hit = next(
            (o for s, o in pairs if (s.layer_idx, s.head_idx) == (layer_idx, head_idx)), None
        )
        if hit is None:
            raise ValueError(f"Tête (layer_idx={layer_idx}, head_idx={head_idx}) absente des specs")
        with torch.no_grad():
            saved = hit.w_o_weight[:, hit.sl].detach().clone()
            hit.w_o_weight[:, hit.sl].zero_()
        try:
            yield
        finally:
            with torch.no_grad():
                hit.w_o_weight[:, hit.sl].copy_(saved)


@torch.no_grad()
def compile_wy_primitives(
    model: HouseholderWYLM, specs: Sequence[CompiledHeadSpec], *, seed: int = 0
) -> CompiledHeadHandle:
    """Compile analytiquement les primitives `specs` dans `model` et retourne leur poignée."""
    spec_tuple = tuple(specs)
    _validate_specs(model, spec_tuple)
    frozen_slices: list[_FrozenSlice] = []
    output_slices: list[_CompiledOutputSlice] = []
    for spec in spec_tuple:
        wy = _get_wy_layer(model, spec.layer_idx)
        assert wy.conv_q is not None and wy.conv_k is not None and wy.conv_v is not None
        h, d_h, d_m = spec.head_idx, wy.d_head, wy.d_model
        sl = slice(h * d_h, (h + 1) * d_h)
        gen = torch.Generator(device="cpu").manual_seed(seed + 1009 * spec.layer_idx + 37 * h)
        w_o_lin = _unwrap_linear(wy.w_o)
        p_h = _sample_semi_orthogonal(
            d_h, d_m, gen, device=wy.w_k.weight.device, dtype=wy.w_k.weight.dtype
        )
        if spec.kind in ("induct_1", "induct_2"):
            q_h = _sample_semi_orthogonal(
                d_h, d_m, gen, device=wy.w_v.weight.device, dtype=wy.w_v.weight.dtype
            )
            scale = (1.0 / math.sqrt(float(d_m))) if spec.w_o_scale is None else spec.w_o_scale
            wy.w_q.weight[sl].copy_(p_h)
            wy.w_k.weight[sl].copy_(p_h)
            wy.w_v.weight[sl].copy_(q_h)
            w_o_lin.weight[:, sl].copy_((scale * q_h.T).to(w_o_lin.weight.dtype))
            for conv in (wy.conv_q, wy.conv_k, wy.conv_v):
                conv.weight[sl, 0, :].zero_()
            wy.conv_v.weight[sl, 0, -1] = 1.0
            # induct_1: k=x_{t-1}, q=x_t ; induct_2: k=x_{t-2}, q=x_{t-1} (précision #318).
            if spec.kind == "induct_1":
                wy.conv_q.weight[sl, 0, -1], wy.conv_k.weight[sl, 0, -2] = 1.0, 1.0
            else:
                wy.conv_q.weight[sl, 0, -2], wy.conv_k.weight[sl, 0, -3] = 1.0, 1.0
            frozen_params: tuple[nn.Parameter, ...] = (
                wy.w_q.weight, wy.w_k.weight, wy.w_v.weight,
                wy.conv_q.weight, wy.conv_k.weight, wy.conv_v.weight,
            )  # fmt: skip
        elif spec.kind == "orth_reflect":
            wy.w_k.weight[sl].copy_(p_h)
            wy.conv_k.weight[sl, 0, :].zero_()
            wy.conv_k.weight[sl, 0, -1] = 1.0
            frozen_params = (wy.w_k.weight, wy.conv_k.weight)
        else:
            raise ValueError(f"Type de primitive inconnu: {spec.kind!r}")

        if spec.freeze_core:
            frozen_slices.extend(_FrozenSlice(p, sl, p[sl].detach().clone()) for p in frozen_params)

        # Portes toujours entraînables pour apprendre quand écrire et oublier.
        _apply_gate_priors(wy, spec)
        output_slices.append(_CompiledOutputSlice(w_o_lin.weight, sl))

    return CompiledHeadHandle(spec_tuple, tuple(frozen_slices), tuple(output_slices))


@torch.no_grad()
def measure_head_gate_stats(
    model: HouseholderWYLM,
    specs: Sequence[CompiledHeadSpec],
    token_ids: Tensor,
    write_mask: Tensor,
) -> dict[str, float]:
    """Mesure `beta` moyen sur `write_mask` vs hors masque (et ratio) par tête compilée."""
    spec_tuple = tuple(specs)
    _validate_specs(model, spec_tuple)
    if write_mask.shape != token_ids.shape:
        raise ValueError(f"write_mask {write_mask.shape} != token_ids {token_ids.shape}")
    if not spec_tuple:
        return {"mean_beta_on_write": 0.0, "mean_beta_on_other": 0.0, "ratio": 0.0}

    mask = write_mask.to(device=token_ids.device, dtype=torch.bool)
    captured: dict[int, Tensor] = {}
    hooks: list[RemovableHandle] = []
    for layer_idx in {spec.layer_idx for spec in spec_tuple}:
        wy = _get_wy_layer(model, layer_idx)
        beta_max = float(wy.cfg.beta_max)

        def _capture_beta(
            _mod: nn.Module,
            _inp: tuple[Tensor, ...],
            out: Tensor,
            _li: int = layer_idx,
            _bm: float = beta_max,
        ) -> None:
            captured[_li] = _bm * torch.sigmoid(out.detach().float())

        hooks.append(wy.w_beta.register_forward_hook(_capture_beta))

    was_training = model.training
    model.eval()
    try:
        with torch.amp.autocast(
            token_ids.device.type, dtype=torch.bfloat16, enabled=token_ids.device.type == "cuda"
        ):
            model(token_ids)
    finally:
        for hook in hooks:
            hook.remove()
        if was_training:
            model.train()

    stats: dict[str, float] = {}
    writes: list[float] = []
    others: list[float] = []
    for spec in spec_tuple:
        beta_h = captured[spec.layer_idx][..., spec.head_idx]
        m_w = float(beta_h[mask].mean().item()) if bool(mask.any().item()) else 0.0
        m_o = float(beta_h[~mask].mean().item()) if bool((~mask).any().item()) else 0.0
        prefix = f"L{spec.layer_idx}_H{spec.head_idx}_{spec.kind}"
        stats[f"{prefix}_beta_write"], stats[f"{prefix}_beta_other"] = m_w, m_o
        stats[f"{prefix}_ratio"] = m_w / max(m_o, 1e-8)
        writes.append(m_w)
        others.append(m_o)
    mean_w, mean_o = sum(writes) / len(writes), sum(others) / len(others)
    stats.update(
        mean_beta_on_write=mean_w, mean_beta_on_other=mean_o, ratio=mean_w / max(mean_o, 1e-8)
    )
    return stats
