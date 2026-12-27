"""Spinors hyperboliques de Cayley sur la boule de Klein `B^4` et bras d'ablation `LieV2W1LM`.

Fournit trois mises à jour résiduelles rationnelles/bornées sans `RMSNorm` sur le flux :
- `cayley_su2_step` : carte de Cayley exacte dans `SU(2)^m` (zéro `sin/cos/sqrt/where`).
- `hyperbolic_cayley_spinor_step` : `SO(1,1) × SU(2)` sur `B^4` (`||x|| < 2`, 4 DDL).
- `mobius_klein_step` : addition gyroscopique de Möbius sur `B^4` (`c = 1/4`, `||x|| < 2`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from oracle.householder_wy import HouseholderWYConfig, HouseholderWYLayer
from oracle.lie_w1_lm import (
    _cross3,
    _quat_left_i,
    normalize_s3_blocks,
    su2_klein_torque_step_fast,
)
from oracle.sl2c_spinor import _KleinLinear
from torch import Tensor, nn

V2ArmName = Literal[
    "B0_euler",
    "B1_su2_old",
    "B2_su2_cayley_gamma",
    "B3_hyperbolic_cayley",
    "B4_mobius_klein",
]
V2_ARMS: tuple[V2ArmName, ...] = (
    "B0_euler",
    "B1_su2_old",
    "B2_su2_cayley_gamma",
    "B3_hyperbolic_cayley",
    "B4_mobius_klein",
)
_RHO_MAX, _R_BALL, _MOBIUS_C, _MOBIUS_EPS = 6.0, 2.0, 0.25, 1e-3


def _work_dtype(dt: torch.dtype) -> torch.dtype:
    return torch.float64 if dt == torch.float64 else torch.float32


def _quat_mul(p: Tensor, q: Tensor) -> Tensor:
    """Produit de Hamilton `p · q` sur des blocs `[..., 4]`."""
    pw, pv, qw, qv = p[..., :1], p[..., 1:], q[..., :1], q[..., 1:]
    return torch.cat(
        (pw * qw - (pv * qv).sum(dim=-1, keepdim=True), pw * qv + qw * pv + _cross3(pv, qv)),
        dim=-1,
    )


def cayley_su2_step_from_omega(omega: Tensor, q_hat: Tensor, dt: float = 1.0) -> Tensor:
    """Applique `cay((dt/2) ω) · q_hat` dans `SU(2)^m` (zéro `sin/cos/sqrt/where`).

    Garantit `||q_next||_2 == ||q_hat||_2` à la précision machine, `C^∞` en `ω = 0`,
    angle automatiquement borné dans `(-π, π)` pour tout `ω ∈ R^3`.
    """
    wd = _work_dtype(q_hat.dtype)
    u = (0.5 * float(dt)) * omega.to(wd)
    qf = q_hat.to(wd)
    inv = torch.rsqrt(1.0 + (u * u).sum(dim=-1, keepdim=True))
    return _quat_mul(torch.cat((inv, u * inv), dim=-1), qf).to(wd)


def _omega_torque(v: Tensor, q: Tensor) -> Tensor:
    return 2.0 * (
        q[..., :1] * v[..., 1:] - v[..., :1] * q[..., 1:] + _cross3(q[..., 1:], v[..., 1:])
    )


def cayley_su2_step(v: Tensor, q_hat: Tensor, dt: float = 1.0) -> Tensor:
    """Pas géodésique rationnel de Cayley dans `SU(2)^m` depuis un champ cible `v`."""
    wd = _work_dtype(q_hat.dtype)
    qf = q_hat.to(wd)
    return cayley_su2_step_from_omega(_omega_torque(v.to(wd), qf), qf, dt)


def init_hyperbolic_from_emb(e_b: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Encode exactement `e_b` en `(x_0, rho_0, q_hat_0)` (`2 tanh(rho_0/2) q_hat_0 == e_b`).

    Garantit `||q_hat_0||_2 == 1` même si `e_b == 0` et un jacobien borné (`~1×`, zéro `25×`).
    """
    wd = _work_dtype(e_b.dtype)
    ef = e_b.to(wd)
    sq = (ef * ef).sum(dim=-1, keepdim=True)
    is_zero = sq < 1e-24
    r_safe = torch.sqrt(torch.where(is_zero, torch.ones_like(sq), sq))
    e0 = torch.zeros_like(ef)
    e0[..., 0] = 1.0
    q_hat = torch.where(is_zero, e0, ef / r_safe)
    r_raw = torch.where(is_zero, torch.zeros_like(sq), r_safe)
    rho = 2.0 * torch.atanh(0.5 * r_raw.clamp(max=_R_BALL * (1.0 - 1e-4)))
    return (_R_BALL * torch.tanh(0.5 * rho)) * q_hat, rho, q_hat


def hyperbolic_cayley_spinor_step(
    v: Tensor, rho: Tensor, q_hat: Tensor, dt: float = 1.0
) -> tuple[Tensor, Tensor, Tensor]:
    """Pas `SO(1,1) × SU(2)` sur `B^4` (4 DDL, boost radial signé `rho ∈ [-6, 6]` + Cayley)."""
    wd = _work_dtype(q_hat.dtype)
    vf, rhof, qf = v.to(wd), rho.to(wd), q_hat.to(wd)
    rho_next = (rhof + float(dt) * (vf * qf).sum(dim=-1, keepdim=True)).clamp(-_RHO_MAX, _RHO_MAX)
    q_next = cayley_su2_step_from_omega(_omega_torque(vf, qf), qf, dt)
    return (_R_BALL * torch.tanh(0.5 * rho_next)) * q_next, rho_next, q_next


def mobius_klein_step(v: Tensor, x: Tensor, dt: float = 1.0, c: float = _MOBIUS_C) -> Tensor:
    """Addition de Möbius `x ⊕_c y` sur `B^4` (additif près de `0`, `||out|| < 1/sqrt(c)`)."""
    wd = _work_dtype(x.dtype)
    xf, dv = x.to(wd), float(dt) * v.to(wd)
    y = dv * torch.rsqrt(1.0 + c * (1.0 + 2.0 * _MOBIUS_EPS) * (dv * dv).sum(dim=-1, keepdim=True))
    x2, y2 = (xf * xf).sum(dim=-1, keepdim=True), (y * y).sum(dim=-1, keepdim=True)
    xy = (xf * y).sum(dim=-1, keepdim=True)
    num = (1.0 + 2.0 * c * xy + c * y2) * xf + (1.0 - c * x2) * y
    out = num / (1.0 + 2.0 * c * xy + (c * c) * x2 * y2).clamp_min(1e-6)
    r_cap = (1.0 - _MOBIUS_EPS) / math.sqrt(c)
    return out * (r_cap * torch.rsqrt((out * out).sum(dim=-1, keepdim=True) + 1e-12)).clamp(max=1.0)


@dataclass(frozen=True)
class LieV2Config:
    """Configuration commune des 5 bras d'ablation `B0..B4`."""

    vocab_size: int = 8192
    d_model: int = 192
    n_layers: int = 4
    k_train: int = 1
    n_heads: int = 4
    d_ff: int = 512
    arm: V2ArmName = "B3_hyperbolic_cayley"
    chunk_size: int = 64
    use_triton: bool = False
    use_conv: bool = True
    beta_max: float = 2.0
    tie_weights: bool = True

    @property
    def n_eff_layers(self) -> int:
        return self.n_layers * self.k_train

    @property
    def n_blocks(self) -> int:
        return self.d_model // 4


class LieV2Block(nn.Module):
    """Bloc `WY + SwiGLU` (`Π_1` sur `w_o` et `ff_down`) selon le bras `B0..B4`."""

    def __init__(self, cfg: LieV2Config) -> None:
        super().__init__()
        if cfg.d_model % 4 != 0 or cfg.d_ff % 4 != 0 or cfg.arm not in V2_ARMS:
            raise ValueError(f"Config invalide : d={cfg.d_model}, ff={cfg.d_ff}, arm={cfg.arm!r}")
        self.cfg, self.arm, self.n_blocks = cfg, cfg.arm, cfg.n_blocks
        wy_cfg = HouseholderWYConfig(
            vocab_size=cfg.vocab_size, d_model=cfg.d_model, n_layers=cfg.n_eff_layers,
            n_heads=cfg.n_heads, d_ff=cfg.d_ff, n_h=1, conv_kernel=4, chunk_size=cfg.chunk_size,
            use_triton=cfg.use_triton, use_conv=cfg.use_conv, beta_max=cfg.beta_max,
            tie_weights=cfg.tie_weights,
        )  # fmt: skip
        self.norm1: nn.RMSNorm | None = nn.RMSNorm(cfg.d_model) if cfg.arm == "B0_euler" else None
        self.norm2: nn.RMSNorm | None = nn.RMSNorm(cfg.d_model) if cfg.arm == "B0_euler" else None
        has_g = cfg.arm == "B2_su2_cayley_gamma"
        self.gamma_in1 = nn.Parameter(torch.ones(cfg.d_model)) if has_g else None
        self.gamma_in2 = nn.Parameter(torch.ones(cfg.d_model)) if has_g else None
        self.wy = HouseholderWYLayer(wy_cfg)
        self.wy.w_o = _KleinLinear(self.wy.w_o)  # type: ignore[assignment]
        self.ff_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.ff_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.ff_down = _KleinLinear(nn.Linear(cfg.d_ff, cfg.d_model, bias=False))
        std_out = 0.02 / math.sqrt(2.0 * float(max(1, cfg.n_eff_layers)))
        nn.init.normal_(self.ff_gate.weight, std=0.02)
        nn.init.normal_(self.ff_up.weight, std=0.02)
        nn.init.normal_(self.wy.w_o.linear.weight, std=std_out)  # type: ignore[union-attr]
        nn.init.normal_(self.ff_down.linear.weight, std=std_out)

    def _ffn(self, x_in: Tensor) -> Tensor:
        return self.ff_down(F.silu(self.ff_gate(x_in)) * self.ff_up(x_in))  # type: ignore[no-any-return]

    def forward(
        self, s: Tensor, rho: Tensor | None = None, qh: Tensor | None = None, *, dt: float = 1.0
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Exécute un bloc `WY + SwiGLU` et retourne `(x_next, rho_next, q_hat_next)`."""
        b, t, d, m = s.shape[0], s.shape[1], self.cfg.d_model, self.n_blocks
        if self.arm == "B0_euler":
            assert self.norm1 is not None and self.norm2 is not None
            x = s + dt * self.wy(self.norm1(s))[0]
            return x + dt * self._ffn(self.norm2(x)), None, None
        if self.arm in ("B1_su2_old", "B2_su2_cayley_gamma"):
            fn = su2_klein_torque_step_fast if self.arm == "B1_su2_old" else cayley_su2_step
            i1 = (2.0 * s).reshape(b, t, d)
            q = fn(
                self.wy(i1 * self.gamma_in1 if self.gamma_in1 is not None else i1)[0].reshape(
                    b, t, m, 4
                ),
                s,
                dt,
            )
            i2 = (2.0 * q).reshape(b, t, d)
            return (
                fn(
                    self._ffn(i2 * self.gamma_in2 if self.gamma_in2 is not None else i2).reshape(
                        b, t, m, 4
                    ),
                    q,
                    dt,
                ),
                None,
                None,
            )
        if self.arm == "B3_hyperbolic_cayley":
            assert rho is not None and qh is not None
            x1, r1, q1 = hyperbolic_cayley_spinor_step(
                self.wy(s.reshape(b, t, d))[0].reshape(b, t, m, 4), rho, qh, dt
            )
            return hyperbolic_cayley_spinor_step(
                self._ffn(x1.reshape(b, t, d)).reshape(b, t, m, 4), r1, q1, dt
            )
        x1 = mobius_klein_step(self.wy(s.reshape(b, t, d))[0].reshape(b, t, m, 4), s, dt)
        return (
            mobius_klein_step(self._ffn(x1.reshape(b, t, d)).reshape(b, t, m, 4), x1, dt),
            None,
            None,
        )


class LieV2W1LM(nn.Module):
    """Modèle de langage causal unifié pour les 5 bras d'ablation `B0..B4`."""

    def __init__(self, cfg: LieV2Config) -> None:
        super().__init__()
        self.cfg, self.vocab_size, self.arm = cfg, cfg.vocab_size, cfg.arm
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([LieV2Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f: nn.RMSNorm | None = nn.RMSNorm(cfg.d_model) if cfg.arm == "B0_euler" else None
        self.gamma_f: nn.Parameter | None = (
            nn.Parameter(torch.ones(cfg.d_model))
            if cfg.arm not in ("B0_euler", "B1_su2_old")
            else None
        )
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        if cfg.tie_weights:
            self.head.weight = self.emb.weight
        else:
            nn.init.normal_(self.head.weight, std=0.02)

    def num_parameters(self) -> int:
        """Retourne le nombre total de paramètres du modèle."""
        return sum(p.numel() for p in self.parameters())

    def encode_init_state(self, token_ids: Tensor) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Encode `token_ids` en état initial propre au bras `self.arm`."""
        x = self.emb(token_ids)
        if self.arm == "B0_euler":
            return x, None, None
        if self.arm in ("B1_su2_old", "B2_su2_cayley_gamma"):
            return normalize_s3_blocks(x, self.cfg.n_blocks), None, None
        eb = x.reshape(*x.shape[:-1], self.cfg.n_blocks, 4)
        return (
            init_hyperbolic_from_emb(eb)
            if self.arm == "B3_hyperbolic_cayley"
            else (eb.to(_work_dtype(eb.dtype)), None, None)
        )

    def readout_hidden(self, state: Tensor) -> Tensor:
        """Convertit l'état final en représentation `h [B, T, D]` pour `head`."""
        bsz, seq_len = state.shape[0], state.shape[1]
        if self.arm == "B0_euler":
            assert self.norm_f is not None
            return self.norm_f(state)  # type: ignore[no-any-return]
        src = (
            2.0 * _quat_left_i(state)
            if self.arm in ("B1_su2_old", "B2_su2_cayley_gamma")
            else state
        )
        h = src.reshape(bsz, seq_len, self.cfg.d_model)
        return h * self.gamma_f if self.gamma_f is not None else h

    def forward(
        self,
        token_ids: Tensor,
        *,
        n_loops: int | None = None,
        dt: float = 1.0,
        return_hidden: bool = False,
    ) -> Tensor:
        """Retourne `logits [B, T, V]` ou `h_final [B, T, D]` si `return_hidden=True`."""
        loops = self.cfg.k_train if n_loops is None else n_loops
        if loops < 1:
            raise ValueError(f"n_loops doit être >= 1, reçu {loops}")
        state, rho, q_hat = self.encode_init_state(token_ids)
        for _ in range(loops):
            for blk in self.blocks:
                state, rho, q_hat = blk(state, rho, q_hat, dt=dt)
        h = self.readout_hidden(state)
        return h if return_hidden else self.head(h)  # type: ignore[no-any-return]
