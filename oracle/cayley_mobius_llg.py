"""Intégrateur géodésique exact **Cayley–Möbius LLG** sur `S^{d_s-1}` (`d_s=3` et pair `>=4`).

Généralise les deux cartes sans `sin`/`cos`/`exp` de MarsV4 (`S^2`, `d_s=3`) :
1. Précession de Cayley bornée (`d_s=3` par produit vectoriel exact ; `d_s` pair `>=4` par
   rotation de Cayley 2D dans le plan `(q, J_perp q)` orthogonal à `B_hat`).
2. Amortissement de Gilbert par transformation de Möbius (algébriquement exact pour tout `d_s>=2`).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from oracle.geodesic_fixed_point import GeodesicFixedPointLM, GeodesicFPConfig
from oracle.unified_od_lm import UnifiedODBlock, UnifiedODConfig
from torch import Tensor, nn

DEFAULT_U_MAX: float = 1.25
DEFAULT_OMEGA_SCALE: float = 0.5
DEFAULT_GAMMA_MAX: float = 0.8


def _validate_sphere_pair(s: Tensor, b_field: Tensor, *, allow_d2: bool) -> int:
    if s.shape != b_field.shape:
        raise ValueError(f"Formes incompatibles : s={tuple(s.shape)} vs B={tuple(b_field.shape)}")
    if s.ndim < 1:
        raise ValueError(f"Un tenseur >= 1D est requis (reçu {s.ndim}D)")
    d_s = int(s.shape[-1])
    min_d = 2 if allow_d2 else 3
    if d_s < min_d:
        raise ValueError(f"Dimension sphérique invalide : d_s={d_s} (attendu >= {min_d})")
    return d_s


def _working_dtype(s: Tensor, b_field: Tensor) -> torch.dtype:
    if s.dtype == torch.float64 or b_field.dtype == torch.float64:
        return torch.float64
    return torch.float32


def _apply_canonical_j(x: Tensor) -> Tensor:
    """Applique la structure complexe canonique `J` : `(x_{2k}, x_{2k+1}) -> (-x_{2k+1}, x_{2k})`."""
    even = x[..., 0::2]
    odd = x[..., 1::2]
    return torch.stack((-odd, even), dim=-1).reshape_as(x)


def mobius_gilbert_step(s: Tensor, b_field: Tensor, gamma: Tensor | float) -> Tensor:
    """Amortissement de Gilbert par transformation de Möbius, exact pour tout `d_s >= 2`.

    Garantit `||out||_2 == ||s||_2 == 1` (renormalisation finale contre l'amplification radiale
    FP32 en `cos(s, B) < 0`), point fixe attractif `s = B / ||B||`, identité en `B = 0` et
    absence de `sin`/`cos`/`exp`. Exige `0 <= gamma < 4` pour garantir `den > 0`.
    """
    _validate_sphere_pair(s, b_field, allow_d2=True)
    if not isinstance(gamma, Tensor) and not (0.0 <= float(gamma) < 4.0):
        raise ValueError(f"gamma doit vérifier 0 <= gamma < 4 (reçu {gamma})")
    out_dtype = s.dtype
    w_dtype = _working_dtype(s, b_field)
    sf = s.to(w_dtype)
    bf = b_field.to(w_dtype)
    gam = (
        torch.as_tensor(gamma, dtype=w_dtype, device=sf.device)
        if not isinstance(gamma, Tensor)
        else gamma.to(dtype=w_dtype, device=sf.device)
    )
    b_sq = (bf * bf).sum(dim=-1, keepdim=True)
    p = (0.5 * gam * torch.rsqrt(1.0 + b_sq)) * bf
    p_sq = (p * p).sum(dim=-1, keepdim=True)
    p_dot_s = (p * sf).sum(dim=-1, keepdim=True)
    p0 = 1.0 + 0.25 * p_sq
    p0_sq = p0 * p0
    num = (p0_sq - p_sq) * sf + 2.0 * (p_dot_s + p0) * p
    den = (p0_sq + p_sq) + 2.0 * p0 * p_dot_s
    return F.normalize(num / den, p=2.0, dim=-1, eps=1e-12).to(out_dtype)


def cayley_precession_step(
    s: Tensor,
    b_field: Tensor,
    c_omega: Tensor | float,
    u_max: float = DEFAULT_U_MAX,
) -> Tensor:
    """Précession de Cayley bornée sur `S^{d_s-1}` (`d_s=3` via `×`, `d_s` pair `>=4` via `J_⊥`).

    Conserve exactement `||s||_2` et `s · B_hat`, reste lisse et sans singularité en `B = 0`,
    `q = 0` (`s = ±B_hat`) et `w = 0` (`J q || B_hat`), y compris en rétropropagation.
    """
    d_s = _validate_sphere_pair(s, b_field, allow_d2=False)
    if u_max <= 0.0:
        raise ValueError(f"u_max doit être > 0 (reçu {u_max})")
    if d_s != 3 and d_s % 2 != 0:
        raise ValueError(
            f"Précession de Cayley définie pour d_s=3 ou d_s pair >= 4 (reçu d_s={d_s})"
        )
    out_dtype = s.dtype
    w_dtype = _working_dtype(s, b_field)
    sf = s.to(w_dtype)
    bf = b_field.to(w_dtype)
    cw = (
        torch.as_tensor(c_omega, dtype=w_dtype, device=sf.device)
        if not isinstance(c_omega, Tensor)
        else c_omega.to(dtype=w_dtype, device=sf.device)
    )
    b_sq = (bf * bf).sum(dim=-1, keepdim=True)
    cw_sq = cw * cw
    sat = torch.rsqrt(1.0 + (cw_sq / (u_max * u_max)) * b_sq)

    if d_s == 3:
        r = (cw * sat) * bf
        r_sq = (r * r).sum(dim=-1, keepdim=True)
        r_cross_s = torch.linalg.cross(r, sf, dim=-1)
        r_cross_rs = torch.linalg.cross(r, r_cross_s, dim=-1)
        s_rot: Tensor = sf + (2.0 / (1.0 + r_sq)) * (r_cross_s + r_cross_rs)
        return s_rot.to(out_dtype)

    # Branche paire d_s >= 4 : rotation de Cayley 2D exacte dans (q, w) ⊂ B_hat^⊥.
    # La substitution t = α ||w|| / ||q|| élimine la division par ||w|| :
    # s_rot = s + 2 * (α ||q||² w - α² ||w||² q) / (||q||² + α² ||w||²).
    sq_tiny = 1e-30 if w_dtype == torch.float64 else 1e-24
    has_b = b_sq > sq_tiny
    safe_b_sq = torch.where(has_b, b_sq, torch.ones_like(b_sq))
    b_norm = torch.where(has_b, torch.sqrt(safe_b_sq), torch.zeros_like(b_sq))
    b_hat = torch.where(has_b, bf / torch.sqrt(safe_b_sq), torch.zeros_like(bf))

    s_par = (sf * b_hat).sum(dim=-1, keepdim=True) * b_hat
    q = sf - s_par
    jq = _apply_canonical_j(q)
    w = jq - (jq * b_hat).sum(dim=-1, keepdim=True) * b_hat

    alpha = (cw * sat) * b_norm
    alpha_sq = alpha * alpha
    q_sq = (q * q).sum(dim=-1, keepdim=True)
    w_sq = (w * w).sum(dim=-1, keepdim=True)
    raw_d = q_sq + alpha_sq * w_sq
    has_d = raw_d > sq_tiny
    safe_d = torch.where(has_d, raw_d, torch.ones_like(raw_d))
    delta = torch.where(
        has_d,
        2.0 * (alpha * q_sq * w - alpha_sq * w_sq * q) / safe_d,
        torch.zeros_like(sf),
    )
    return (sf + delta).to(out_dtype)


def cayley_mobius_llg_step(
    s: Tensor,
    b_field: Tensor,
    omega: Tensor | float,
    gamma_logit: Tensor | float,
    u_max: float = DEFAULT_U_MAX,
) -> Tensor:
    """Pas complet Cayley–Möbius LLG : précession bornée puis amortissement de Gilbert."""
    w_dtype = _working_dtype(s, b_field)
    om = (
        torch.as_tensor(omega, dtype=w_dtype, device=s.device)
        if not isinstance(omega, Tensor)
        else omega.to(dtype=w_dtype, device=s.device)
    )
    gl = (
        torch.as_tensor(gamma_logit, dtype=w_dtype, device=s.device)
        if not isinstance(gamma_logit, Tensor)
        else gamma_logit.to(dtype=w_dtype, device=s.device)
    )
    c_omega = DEFAULT_OMEGA_SCALE * F.softplus(om)
    gamma = DEFAULT_GAMMA_MAX * torch.sigmoid(gl)
    s_rot = cayley_precession_step(s, b_field, c_omega, u_max=u_max)
    return mobius_gilbert_step(s_rot, b_field, gamma)


class LLGUnifiedBlock(UnifiedODBlock):
    """Bloc `UnifiedODBlock` dont la rétraction `_step` est l'intégrateur Cayley–Möbius LLG."""

    def __init__(
        self,
        cfg: UnifiedODConfig,
        *,
        u_max: float = DEFAULT_U_MAX,
        use_precession: bool = True,
        omega_init: float = 0.0,
        gamma_logit_init: float = 0.0,
        gamma_max: float = 2.0,
    ) -> None:
        if cfg.d_sphere != 3 and (cfg.d_sphere < 4 or cfg.d_sphere % 2 != 0):
            raise ValueError(f"LLGUnifiedBlock exige d_sphere=3 ou pair >= 4 (reçu {cfg.d_sphere})")
        if u_max <= 0.0:
            raise ValueError(f"u_max doit être > 0 (reçu {u_max})")
        if not (0.0 < gamma_max < 4.0):
            raise ValueError(f"gamma_max doit vérifier 0 < gamma_max < 4 (reçu {gamma_max})")
        super().__init__(cfg)
        self.u_max = float(u_max)
        self.gamma_max = float(gamma_max)
        self.use_precession = bool(use_precession)
        self.gamma_logit = nn.Parameter(torch.full((cfg.n_spheres,), float(gamma_logit_init)))
        if self.use_precession:
            self.omega: nn.Parameter | None = nn.Parameter(
                torch.full((cfg.n_spheres,), float(omega_init))
            )
        else:
            self.register_parameter("omega", None)

    def _step(
        self, v_flat: Tensor, st: Tensor, dt: float, x0: Tensor | None, *, x0_scale: float = 1.0
    ) -> Tensor:
        v = v_flat.reshape(*st.shape)
        if self.lam_0 is not None and x0 is not None:
            v = v + self.lam_0.to(v.dtype) * (x0.to(v.dtype) * x0_scale)
        # Invariance d'échelle en d_s appariée 1:1 à `gnomonic_klein_step` sans gonfler `||B||^2`
        # (pour `gamma_max=2.0`, `gamma_init=1.0`, `dx ≈ dt_s * v_perp` et portée jusqu'à pi/2).
        dt_s = float(dt) / math.sqrt(float(st.shape[-1]) / 4.0)
        b_field = v * dt_s
        view_shape = (1,) * (st.ndim - 2) + (self.cfg.n_spheres, 1)
        gamma = self.gamma_max * torch.sigmoid(self.gamma_logit.view(view_shape).float())
        if self.omega is None:
            return mobius_gilbert_step(st, b_field, gamma)
        c_omega = DEFAULT_OMEGA_SCALE * F.softplus(self.omega.view(view_shape).float())
        s_rot = cayley_precession_step(st, b_field, c_omega, u_max=self.u_max)
        return mobius_gilbert_step(s_rot, b_field, gamma)


class LLGGeodesicFixedPointLM(GeodesicFixedPointLM):
    """Variante `GeodesicFixedPointLM` intégrant l'état sur `S^{d_s-1}` par Cayley–Möbius LLG."""

    def __init__(
        self,
        cfg: GeodesicFPConfig,
        *,
        u_max: float = DEFAULT_U_MAX,
        use_precession: bool = True,
        omega_init: float = 0.0,
        gamma_logit_init: float = 0.0,
        gamma_max: float = 2.0,
    ) -> None:
        nn.Module.__init__(self)
        if cfg.n_blocks_per_iter < 1:
            raise ValueError(f"n_blocks_per_iter doit être >= 1 (reçu {cfg.n_blocks_per_iter})")
        self.cfg, self.u_cfg = cfg, cfg.to_unified_config()
        self.u_max = float(u_max)
        self.gamma_max = float(gamma_max)
        self.use_precession = bool(use_precession)
        self.scale_rms = math.sqrt(float(cfg.d_sphere))
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                LLGUnifiedBlock(
                    self.u_cfg,
                    u_max=self.u_max,
                    use_precession=self.use_precession,
                    omega_init=omega_init,
                    gamma_logit_init=gamma_logit_init,
                    gamma_max=self.gamma_max,
                )
                for _ in range(cfg.n_blocks_per_iter)
            ]
        )
        self.gamma_f = nn.Parameter(torch.ones(cfg.d_model)) if cfg.use_gamma else None
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        if cfg.tie_weights:
            self.head.weight = self.emb.weight
        else:
            nn.init.normal_(self.head.weight, std=0.02)
