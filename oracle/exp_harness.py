"""Primitifs génériques d'entraînement, statistiques, JSON strict et parité CUDA pour `oracle/`."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn


def seed_all(seed: int) -> None:
    """Fixe les graines Python, NumPy, Torch CPU et Torch CUDA (si disponible)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(spec: str = "auto") -> torch.device:
    """Résout le périphérique cible (`auto`, `cpu`, `cuda`, etc.) sans repli silencieux."""
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(spec)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA demandé mais indisponible")
    return device


def cosine_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_frac: float = 0.08,
    min_ratio: float = 0.1,
) -> float:
    """Calcule le taux d'apprentissage warmup linéaire puis décroissance cosinus."""
    if total_steps < 1:
        raise ValueError(f"total_steps doit être >= 1 (reçu {total_steps})")
    if base_lr < 0.0:
        raise ValueError(f"base_lr doit être >= 0 (reçu {base_lr})")
    if not 0.0 <= warmup_frac < 1.0:
        raise ValueError(f"warmup_frac hors [0, 1) (reçu {warmup_frac})")
    if not 0.0 <= min_ratio <= 1.0:
        raise ValueError(f"min_ratio hors [0, 1] (reçu {min_ratio})")
    frac = min(1.0, max(0.0, float(step + 1) / float(total_steps)))
    if warmup_frac > 0.0 and frac < warmup_frac:
        return base_lr * (frac / warmup_frac)
    cos_t = (frac - warmup_frac) / (1.0 - warmup_frac)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * cos_t)))


def build_adamw_groups(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float = 0.01,
    fused: bool = False,
) -> torch.optim.AdamW:
    """Construit AdamW avec `weight_decay=0.0` sur tous les tenseurs de dimension `< 2`."""
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    groups: list[dict[str, object]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    if not groups:
        raise ValueError("Aucun paramètre entraînable dans le modèle")
    return torch.optim.AdamW(groups, lr=lr, fused=fused)


def mean_std(vals: Sequence[float], ndigits: int = 4) -> dict[str, float]:
    """Retourne moyenne et écart-type population arrondis à `ndigits` décimales."""
    if not vals:
        raise ValueError("mean_std exige une séquence non vide")
    n = float(len(vals))
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / n
    return {"mean": round(mean, ndigits), "std": round(math.sqrt(var), ndigits)}


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Calcule la corrélation de Pearson (`0.0` si `n < 2` ou variance nulle)."""
    if len(xs) != len(ys):
        raise ValueError(f"Longueurs différentes : {len(xs)} != {len(ys)}")
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / float(n)
    my = sum(ys) / float(n)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    den = math.sqrt(dx * dy)
    return 0.0 if den < 1e-12 else num / den


def _reject_constant(token: str) -> object:
    """Rejette les constantes JSON non finies (`NaN`, `Infinity`, `-Infinity`)."""
    raise ValueError(f"Constante JSON non finie refusée : {token}")


def verify_strict_json(path: Path) -> dict[str, object]:
    """Relit un fichier JSON objet en rejetant `NaN` et `Infinity`."""
    parsed: object = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    if not isinstance(parsed, dict) or not all(isinstance(k, str) for k in parsed):
        raise ValueError(f"Objet JSON racine invalide dans {path}")
    out: dict[str, object] = {k: v for k, v in parsed.items() if isinstance(k, str)}
    json.dumps(out, allow_nan=False)
    return out


def save_strict_json(path: Path, payload: Mapping[str, object]) -> None:
    """Sauvegarde atomique `.tmp` avec `allow_nan=False` et vérification par relecture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(payload), indent=2, ensure_ascii=False, allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        verify_strict_json(tmp)
        tmp.replace(path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def verify_cuda_parity(
    build_ref: Callable[[], nn.Module],
    build_fast: Callable[[], nn.Module],
    sample_inputs: Sequence[Tensor],
    *,
    fwd_tol: float = 0.15,
    bwd_tol: float = 0.25,
) -> dict[str, float]:
    """Contrôle la parité `fwd+bwd` entre un modèle de référence et son chemin rapide."""
    ref = build_ref()
    fast = build_fast()
    fast.load_state_dict(ref.state_dict(), strict=True)
    ref.zero_grad(set_to_none=True)
    fast.zero_grad(set_to_none=True)
    ref_params = list(ref.parameters())
    device = ref_params[0].device if ref_params else sample_inputs[0].device
    use_amp = device.type == "cuda"

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        out_ref: object = ref(*sample_inputs)
        out_fast: object = fast(*sample_inputs)
    if not isinstance(out_ref, Tensor) or not isinstance(out_fast, Tensor):
        raise TypeError("verify_cuda_parity attend des sorties Tensor")
    ref_f = out_ref.float()
    fast_f = out_fast.float()
    fwd_err = float((ref_f - fast_f).abs().max().item())

    torch.autograd.backward(ref_f.pow(2).mean())
    torch.autograd.backward(fast_f.pow(2).mean())
    bwd_errs: list[float] = []
    for p_ref, p_fast in zip(ref.parameters(), fast.parameters(), strict=True):
        if (p_ref.grad is None) != (p_fast.grad is None):
            raise RuntimeError("Désalignement des gradients None entre référence et chemin rapide")
        if p_ref.grad is not None and p_fast.grad is not None:
            bwd_errs.append(float((p_ref.grad.float() - p_fast.grad.float()).abs().max().item()))
    bwd_err = max(bwd_errs, default=0.0)
    if (
        not math.isfinite(fwd_err)
        or not math.isfinite(bwd_err)
        or fwd_err > fwd_tol
        or bwd_err > bwd_tol
    ):
        raise RuntimeError(
            f"Échec parité fwd+bwd : fwd_err={fwd_err:.4e} (tol={fwd_tol}), "
            f"bwd_err={bwd_err:.4e} (tol={bwd_tol})"
        )
    return {"fwd_err": fwd_err, "bwd_err": bwd_err}
