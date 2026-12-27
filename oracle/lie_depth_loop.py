"""Boucles en profondeur sur groupes de Lie (`SU(2)`, `SL(2,C)`, `Munthe-Kaas RK2`) vs `Euler+RMSNorm`.

Primitives exactes sans `LayerNorm`/`RMSNorm` dans la boucle :
- `su2_exp_apply` : exponentielle de Rodrigues `SU(2)^m` (Taylor pair en `omega -> 0`, interne FP64).
- `su2_geodesic_torque` : couple géodésique exact `ω = 2 Im(v · conj(q))` tangent à `S^3`,
  borné par défaut via `klein_bound_tangent` (`||ω_b|| <= π`, zéro chaos de phase BPTT).
- `su2_to_so3_matrix` : carte adjointe exacte `q ∈ S^3 -> R(q) ∈ SO(3)` (`±q`-invariante).
- `sl2c_exp_apply` : exponentielle `2x2` complexe `SL(2,C)^m` avec borne de boost `Π_κ` et
  normalisation projective sur `S^3 ⊂ B_κ` (évite la contraction `Π_1^K(q) -> 0`).
- 8 modèles bouclés iso-paramètres (`L0a..L5`) + `W1DepthLoopModel` (`Householder-WY` hybride).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from oracle.householder_wy import HouseholderWYConfig, HouseholderWYLayer
from oracle.sl2c_spinor import project_klein
from torch import Tensor, nn

ArmName = Literal[
    "L0a_euler_postln",
    "L0b_euler_preln",
    "L1_lie_su2_euler",
    "L2_lie_su2_mk2",
    "L3_lie_sl2c_klein",
    "L4a_klein_torque_euler",
    "L4b_klein_torque_mk2",
    "L5_torque_so3_mk2",
]
ARM_NAMES: tuple[ArmName, ...] = (
    "L0a_euler_postln",
    "L0b_euler_preln",
    "L1_lie_su2_euler",
    "L2_lie_su2_mk2",
    "L3_lie_sl2c_klein",
    "L4a_klein_torque_euler",
    "L4b_klein_torque_mk2",
    "L5_torque_so3_mk2",
)
W1ArmName = Literal["W1_euler", "W1_lie_su2", "W1_torque_su2"]


def normalize_quaternion_blocks(x: Tensor, n_blocks: int, eps: float = 1e-6) -> Tensor:
    """Projette chaque bloc `R^4` sur la sphère unité `S^3` (une seule fois à `k=0`)."""
    return F.normalize(x.reshape(*x.shape[:-1], n_blocks, 4), p=2.0, dim=-1, eps=eps).reshape(
        x.shape
    )


def su2_exp_apply(omega: Tensor, q: Tensor, dt: float) -> Tensor:
    """Applique `exp((dt/2) omega · (i,j,k)) * q` sur `SU(2)^m` (`||out||_2 == ||q||_2`)."""
    if omega.shape[-1] != 3 or q.shape[-1] != 4 or omega.shape[:-1] != q.shape[:-1]:
        raise ValueError(f"Formes incompatibles: omega={omega.shape}, q={q.shape}")
    in_dtype = q.dtype
    om, qf = omega.to(torch.float64), q.to(torch.float64)
    half_dt = 0.5 * float(dt)
    h2 = (half_dt * half_dt) * (om * om).sum(dim=-1, keepdim=True)
    small = h2 < 1e-6
    h = torch.sqrt(torch.where(small, torch.ones_like(h2), h2))
    c = torch.where(small, 1.0 - 0.5 * h2 + (h2 * h2) / 24.0, torch.cos(h))
    s = torch.where(
        small, half_dt * (1.0 - h2 / 6.0 + (h2 * h2) / 120.0), half_dt * (torch.sin(h) / h)
    )
    u = s * om
    qw, qv = qf[..., :1], qf[..., 1:]
    out_w = c * qw - (u * qv).sum(dim=-1, keepdim=True)
    out_v = c * qv + qw * u + torch.linalg.cross(u, qv, dim=-1)
    return torch.cat((out_w, out_v), dim=-1).to(in_dtype)


def klein_bound_tangent(v: Tensor) -> Tensor:
    """Projette chaque bloc 4D dans la boule de Klein `(π/2) · v / sqrt(1 + ||v||^2)`."""
    if v.shape[-1] != 4:
        raise ValueError(f"Forme invalide pour klein_bound_tangent: v={v.shape}")
    in_dtype = v.dtype
    vf = v.to(torch.float64)
    scale = (0.5 * math.pi) / torch.sqrt(1.0 + (vf * vf).sum(dim=-1, keepdim=True))
    return (vf * scale).to(in_dtype)


def su2_geodesic_torque(v: Tensor, q: Tensor, bound_klein: bool = True) -> Tensor:
    """Couple géodésique exact `ω = 2 Im(v · conj(q))` (borné `||ω_b|| <= π` si `bound_klein`)."""
    if v.shape != q.shape or q.shape[-1] != 4:
        raise ValueError(f"Formes incompatibles: v={v.shape}, q={q.shape}")
    in_dtype = q.dtype
    v_eff = klein_bound_tangent(v) if bound_klein else v
    vf, qf = v_eff.to(torch.float64), q.to(torch.float64)
    vw, vv = vf[..., :1], vf[..., 1:]
    qw, qv = qf[..., :1], qf[..., 1:]
    omega = 2.0 * (qw * vv - vw * qv + torch.linalg.cross(qv, vv, dim=-1))
    return omega.to(in_dtype)


def su2_to_so3_matrix(q: Tensor) -> Tensor:
    """Carte adjointe exacte `q ∈ S^3 -> R(q) ∈ SO(3)` (`±q`-invariante, fidèle aux 3 DDL)."""
    if q.shape[-1] != 4:
        raise ValueError(f"Forme invalide pour su2_to_so3_matrix: q={q.shape}")
    in_dtype = q.dtype
    w, x, y, z = q.to(torch.float64).unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r0 = torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1)
    r1 = torch.stack((2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1)
    r2 = torch.stack((2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1)
    return torch.stack((r0, r1, r2), dim=-2).to(in_dtype)


def _pauli_complex_linear(v: Tensor) -> Tensor:
    """Matrice `2x2` complexe `v_x σ_1 + v_y σ_2 + v_z σ_3` (`v [..., 3]`)."""
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    r0 = torch.stack((vz, vx - 1j * vy), dim=-1)
    r1 = torch.stack((vx + 1j * vy, -vz), dim=-1)
    return torch.stack((r0, r1), dim=-2)


def sl2c_exp_apply(omega: Tensor, eta: Tensor, q: Tensor, dt: float, kappa: float = 1.0) -> Tensor:
    """Exponentielle `SL(2,C)^m` `cosh(z)I + (sinh(z)/z)Ω`, boost borné `Π_κ`, sortie `S^3`."""
    if omega.shape != eta.shape or omega.shape[-1] != 3 or q.shape[-1] != 4:
        raise ValueError(f"Formes incompatibles: omega={omega.shape}, eta={eta.shape}, q={q.shape}")
    if kappa <= 0.0:
        raise ValueError(f"kappa doit être > 0, reçu {kappa}")
    in_dtype = q.dtype
    om, et, qf = omega.to(torch.float64), eta.to(torch.float64), q.to(torch.float64)
    eta_b = et / torch.sqrt(0.25 * (et * et).sum(dim=-1, keepdim=True) + kappa)
    v_c = (0.5 * float(dt)) * torch.complex(eta_b, -om)
    s_c = (v_c * v_c).sum(dim=-1)
    small = (s_c.real * s_c.real + s_c.imag * s_c.imag) < 1e-12
    z = torch.sqrt(torch.where(small, torch.ones_like(s_c), s_c))
    ch = torch.where(small, 1.0 + 0.5 * s_c + (s_c * s_c) / 24.0, torch.cosh(z))
    shc = torch.where(small, 1.0 + s_c / 6.0 + (s_c * s_c) / 120.0, torch.sinh(z) / z)
    gen = _pauli_complex_linear(v_c)
    eye = torch.eye(2, device=q.device, dtype=gen.dtype)
    mat = ch[..., None, None] * eye + shc[..., None, None] * gen
    qc = torch.complex(qf[..., 0::2], qf[..., 1::2])
    out_r = torch.stack(
        ((mat @ qc.unsqueeze(-1)).squeeze(-1).real, (mat @ qc.unsqueeze(-1)).squeeze(-1).imag), -1
    ).reshape(q.shape)
    return F.normalize(out_r, p=2.0, dim=-1, eps=1e-12).to(in_dtype)


def _out_dim_for_arm(arm: ArmName, d_model: int, n_blocks: int) -> int:
    """Dimension de sortie du champ `field` pour chaque bras."""
    if arm.startswith("L0") or arm in (
        "L4a_klein_torque_euler",
        "L4b_klein_torque_mk2",
        "L5_torque_so3_mk2",
    ):
        return d_model
    return 6 * n_blocks if arm == "L3_lie_sl2c_klein" else 3 * n_blocks


def _match_ffn_dim(
    arm: ArmName, d_model: int, n_blocks: int, base_ffn: int = 128, vocab_size: int = 0
) -> int:
    """Calibre `d_ff` pour égaliser strictement le nombre de paramètres (`< 1 %`)."""
    out_dim = _out_dim_for_arm(arm, d_model, n_blocks)
    norm_delta = d_model if arm.startswith("L0") else 0
    head_delta = (9 * n_blocks - d_model) * vocab_size if arm == "L5_torque_so3_mk2" else 0
    return max(
        16,
        round(
            (3 * d_model * base_ffn + d_model - norm_delta - head_delta) / (2 * d_model + out_dim)
        ),
    )


class _LoopAttentionFFNField(nn.Module):
    """Champ d'interaction partagé (self/cross-attention + SwiGLU) sans `RMSNorm` interne."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        out_dim: int,
        *,
        causal: bool,
        init_scale: float,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} non divisible par n_heads={n_heads}")
        self.d_model, self.n_heads, self.d_head, self.causal = (
            d_model, n_heads, d_model // n_heads, causal,
        )  # fmt: skip
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.ff_gate = nn.Linear(d_model, d_ff, bias=False)
        self.ff_up = nn.Linear(d_model, d_ff, bias=False)
        self.ff_down = nn.Linear(d_ff, out_dim, bias=False)
        std_in = 0.08 * math.sqrt(64.0 / d_model)
        for lin in (self.w_q, self.w_k, self.w_v, self.w_o, self.ff_gate, self.ff_up):
            nn.init.normal_(lin.weight, std=std_in)
        nn.init.normal_(self.ff_down.weight, std=init_scale / math.sqrt(d_ff))

    def forward(self, h: Tensor, mem: Tensor | None = None) -> Tensor:
        bsz, seq_q, _ = h.shape
        kv = h if mem is None else mem
        seq_k = kv.shape[1]
        q = self.w_q(h).view(bsz, seq_q, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(kv).view(bsz, seq_k, self.n_heads, self.d_head).transpose(1, 2)
        v = self.w_v(kv).view(bsz, seq_k, self.n_heads, self.d_head).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=(self.causal and mem is None))
        u = h + self.w_o(attn.transpose(1, 2).reshape(bsz, seq_q, self.d_model))
        return self.ff_down(F.silu(self.ff_gate(u)) * self.ff_up(u))  # type: ignore[no-any-return]


@dataclass(frozen=True)
class LieDepthLoopConfig:
    """Configuration commune des 5 modèles bouclés en profondeur."""

    vocab_size: int = 16
    d_model: int = 64
    n_heads: int = 4
    base_d_ff: int = 128
    causal: bool = True
    conv_kernel: int = 2
    kappa: float = 1.0


class LieDepthLoopModel(nn.Module):
    """Modèle bouclé iso-paramètres supportant les 8 intégrateurs `L0a..L5`."""

    def __init__(self, arm: ArmName, cfg: LieDepthLoopConfig) -> None:
        super().__init__()
        if arm not in ARM_NAMES or cfg.d_model % 4 != 0:
            raise ValueError(f"Config invalide: arm={arm!r}, d_model={cfg.d_model}")
        self.arm, self.cfg, self.n_blocks = arm, cfg, cfg.d_model // 4
        self.is_lie = not arm.startswith("L0")
        self.is_torque = arm in (
            "L4a_klein_torque_euler",
            "L4b_klein_torque_mk2",
            "L5_torque_so3_mk2",
        )
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.stem_conv = nn.Conv1d(
            cfg.d_model, cfg.d_model, cfg.conv_kernel, groups=cfg.d_model, bias=False
        )
        self.stem_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        nn.init.normal_(self.emb.weight, std=0.3)
        with torch.no_grad():
            self.stem_conv.weight.zero_()
            if cfg.conv_kernel >= 2:
                self.stem_conv.weight[:, 0, -2] = 0.5
            self.stem_conv.weight[:, 0, -1] = 1.0
        nn.init.normal_(self.stem_proj.weight, std=0.2)
        out_dim = _out_dim_for_arm(arm, cfg.d_model, self.n_blocks)
        d_ff = _match_ffn_dim(arm, cfg.d_model, self.n_blocks, cfg.base_d_ff, cfg.vocab_size)
        init_scale = 0.35 if (self.is_lie and not self.is_torque) else 0.15
        self.field = _LoopAttentionFFNField(
            cfg.d_model, cfg.n_heads, d_ff, out_dim, causal=cfg.causal, init_scale=init_scale
        )
        self.loop_norm: nn.RMSNorm | None = (
            nn.RMSNorm(cfg.d_model, eps=1e-5) if arm.startswith("L0") else None
        )
        head_in_dim = 9 * self.n_blocks if arm == "L5_torque_so3_mk2" else cfg.d_model
        self.head = nn.Linear(head_in_dim, cfg.vocab_size, bias=False)
        nn.init.normal_(self.head.weight, std=0.15 * math.sqrt(cfg.d_model / head_in_dim))

    def readout(self, h: Tensor) -> Tensor:
        """Projette l'état latent en logits (`h` pour `L4a`, `2·h` pour `L4b`, `√3·R(q)` pour `L5`)."""
        if self.arm == "L4b_klein_torque_mk2":
            return self.head(2.0 * h)  # type: ignore[no-any-return]
        if self.arm == "L5_torque_so3_mk2":
            q = h.reshape(*h.shape[:-1], self.n_blocks, 4)
            r_flat = math.sqrt(3.0) * su2_to_so3_matrix(q).reshape(*h.shape[:-1], 9 * self.n_blocks)
            return self.head(r_flat)  # type: ignore[no-any-return]
        return self.head(h)  # type: ignore[no-any-return]

    def encode_inputs(self, token_ids: Tensor) -> Tensor:
        """Encode les tokens via une conv causale partagée puis normalise si Lie."""
        x = self.emb(token_ids)
        x_p = F.pad(x.transpose(1, 2), (self.cfg.conv_kernel - 1, 0))
        h: Tensor = self.stem_proj(self.stem_conv(x_p).transpose(1, 2))
        return normalize_quaternion_blocks(h, self.n_blocks) if self.is_lie else h

    def step(
        self, h: Tensor, dt: float, mem: Tensor | None = None, *, pin_ctrl: bool = False
    ) -> Tensor:
        """Exécute un seul pas de profondeur avec l'intégrateur propre au bras `self.arm`."""
        if self.arm == "L0a_euler_postln":
            assert self.loop_norm is not None
            return self.loop_norm(h + dt * self.field(h, mem))  # type: ignore[no-any-return]
        if self.arm == "L0b_euler_preln":
            assert self.loop_norm is not None
            mn = None if mem is None else self.loop_norm(mem)
            return h + dt * self.field(self.loop_norm(h), mn)
        q = h.reshape(*h.shape[:-1], self.n_blocks, 4)
        if self.arm == "L1_lie_su2_euler":
            return su2_exp_apply(
                self.field(h, mem).reshape(*h.shape[:-1], self.n_blocks, 3), q, dt
            ).reshape(h.shape)
        if self.arm == "L2_lie_su2_mk2":
            om1 = self.field(h, mem).reshape(*h.shape[:-1], self.n_blocks, 3)
            q_mid = su2_exp_apply(om1, q, 0.5 * dt)
            if pin_ctrl:
                q_mid = torch.cat((q[:, :1], q_mid[:, 1:]), dim=1)
            om2 = self.field(q_mid.reshape(h.shape), mem).reshape(*h.shape[:-1], self.n_blocks, 3)
            q_next = su2_exp_apply(om2, q, dt)
            if pin_ctrl:
                q_next = torch.cat((q[:, :1], q_next[:, 1:]), dim=1)
            return q_next.reshape(h.shape)
        if self.arm == "L4a_klein_torque_euler":
            mem2 = None if mem is None else 2.0 * mem
            om = su2_geodesic_torque(
                self.field(2.0 * h, mem2).reshape(*q.shape), q, bound_klein=True
            )
            q_next = su2_exp_apply(om, q, dt)
            if pin_ctrl:
                q_next = torch.cat((q[:, :1], q_next[:, 1:]), dim=1)
            return q_next.reshape(h.shape)
        if self.is_torque:
            h2 = 2.0 * h
            mem2 = None if mem is None else 2.0 * mem
            om1 = su2_geodesic_torque(self.field(h2, mem2).reshape(*q.shape), q, bound_klein=True)
            q_mid = su2_exp_apply(om1, q, 0.5 * dt)
            if pin_ctrl:
                q_mid = torch.cat((q[:, :1], q_mid[:, 1:]), dim=1)
            om2 = su2_geodesic_torque(
                self.field(2.0 * q_mid.reshape(h.shape), mem2).reshape(*q.shape),
                q_mid,
                bound_klein=True,
            )
            q_next = su2_exp_apply(om2, q, dt)
            if pin_ctrl:
                q_next = torch.cat((q[:, :1], q_next[:, 1:]), dim=1)
            return q_next.reshape(h.shape)
        mk = None if mem is None else project_klein(mem, kappa=self.cfg.kappa)
        raw = self.field(project_klein(h, kappa=self.cfg.kappa), mk)
        om = raw[..., : 3 * self.n_blocks].reshape(*h.shape[:-1], self.n_blocks, 3)
        eta = raw[..., 3 * self.n_blocks :].reshape(*h.shape[:-1], self.n_blocks, 3)
        return sl2c_exp_apply(om, eta, q, dt, kappa=self.cfg.kappa).reshape(h.shape)

    def forward_trajectory(
        self, token_ids: Tensor, n_steps: int, dt: float = 1.0, *, step_tokens: Tensor | None = None
    ) -> list[Tensor]:
        """Retourne `[h^(1), ..., h^(n_steps)]` (contrôle optionnel figé à l'indice `0`)."""
        h, states = self.encode_inputs(token_ids), []
        for k in range(n_steps):
            if step_tokens is not None:
                ctrl = self.emb(step_tokens[:, k : k + 1])
                if self.is_lie:
                    ctrl = normalize_quaternion_blocks(ctrl, self.n_blocks)
                hn = self.step(torch.cat((ctrl, h[:, 1:, :]), dim=1), dt, pin_ctrl=True)
                h = torch.cat((ctrl, hn[:, 1:, :]), dim=1)
            else:
                h = self.step(h, dt)
            states.append(h)
        return states

    def forward_memory_trajectory(
        self, edge_u: Tensor, edge_v: Tensor, q0: Tensor, n_steps: int, dt: float = 1.0
    ) -> list[Tensor]:
        """Graphe figé `mem = emb(u) + stem_proj(emb(v))` et état requête bouclé `n_steps` fois."""
        mem = self.emb(edge_u) + self.stem_proj(self.emb(edge_v))
        h = self.emb(q0).unsqueeze(1)
        if self.is_lie:
            mem = normalize_quaternion_blocks(mem, self.n_blocks)
            h = normalize_quaternion_blocks(h, self.n_blocks)
        states: list[Tensor] = []
        for _ in range(n_steps):
            h = self.step(h, dt, mem=mem)
            states.append(h)
        return states

    def forward(
        self, token_ids: Tensor, n_steps: int, dt: float = 1.0, *, step_tokens: Tensor | None = None
    ) -> Tensor:
        """Retourne les logits `[B, T, V]` après `n_steps` boucles en profondeur."""
        return self.readout(
            self.forward_trajectory(token_ids, n_steps, dt, step_tokens=step_tokens)[-1]
        )


class _KleinLinearOut(nn.Module):
    """Applique `Π_1` juste avant une projection linéaire (comme `W1_klein`)."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        nn.init.normal_(self.linear.weight, std=0.05)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(project_klein(x, kappa=1.0))  # type: ignore[no-any-return]


class W1DepthLoopModel(nn.Module):
    """Greffe `W1_klein` (1 bloc `Householder-WY` causal) bouclé en `Euler`, `SU(2)` ou `torque`."""

    def __init__(
        self, arm: W1ArmName, *, vocab_size: int = 16, d_model: int = 64,
        n_heads: int = 4, base_d_ff: int = 128, chunk_size: int = 64,
    ) -> None:  # fmt: skip
        super().__init__()
        if arm not in ("W1_euler", "W1_lie_su2", "W1_torque_su2"):
            raise ValueError(f"Bras W1 inconnu: {arm!r}")
        self.arm, self.d_model, self.n_blocks = arm, d_model, d_model // 4
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, std=0.3)
        wy_cfg = HouseholderWYConfig(
            vocab_size=vocab_size, d_model=d_model, n_layers=1, n_heads=n_heads, d_ff=base_d_ff,
            n_h=1, conv_kernel=4, chunk_size=chunk_size, use_triton=False, use_conv=True,
            beta_max=2.0, tie_weights=False,
        )  # fmt: skip
        self.wy = HouseholderWYLayer(wy_cfg)
        self.wy.w_o = _KleinLinearOut(d_model, d_model)  # type: ignore[assignment]
        out_dim = d_model if arm in ("W1_euler", "W1_torque_su2") else 3 * self.n_blocks
        d_ff = (
            base_d_ff
            if arm in ("W1_euler", "W1_torque_su2")
            else max(16, round((3 * d_model * base_d_ff + d_model) / (2 * d_model + out_dim)))
        )
        self.ff_gate, self.ff_up = nn.Linear(d_model, d_ff, False), nn.Linear(d_model, d_ff, False)
        self.ff_down = _KleinLinearOut(d_ff, out_dim)
        nn.init.normal_(self.ff_gate.weight, std=0.05)
        nn.init.normal_(self.ff_up.weight, std=0.05)
        nn.init.normal_(self.ff_down.linear.weight, std=0.25 / math.sqrt(d_ff))
        self.loop_norm: nn.RMSNorm | None = (
            nn.RMSNorm(d_model, eps=1e-5) if arm == "W1_euler" else None
        )
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        nn.init.normal_(self.head.weight, std=0.15)

    def _w1_field(self, h_in: Tensor) -> Tensor:
        """Évalue `WY + SwiGLU` avec projections de Klein sans normalisation de boucle."""
        a, _ = self.wy(h_in)
        u = h_in + a
        return self.ff_down(F.silu(self.ff_gate(u)) * self.ff_up(u))  # type: ignore[no-any-return]

    def forward(self, token_ids: Tensor, n_steps: int, dt: float = 1.0) -> Tensor:
        h = self.emb(token_ids)
        if self.arm in ("W1_lie_su2", "W1_torque_su2"):
            h = normalize_quaternion_blocks(h, self.n_blocks)
        for _ in range(n_steps):
            if self.arm == "W1_euler":
                assert self.loop_norm is not None
                h = self.loop_norm(h + dt * self._w1_field(h))
            elif self.arm == "W1_lie_su2":
                om = self._w1_field(h).reshape(*h.shape[:-1], self.n_blocks, 3)
                h = su2_exp_apply(om, h.reshape(*h.shape[:-1], self.n_blocks, 4), dt).reshape(
                    h.shape
                )
            else:
                q = h.reshape(*h.shape[:-1], self.n_blocks, 4)
                om = su2_geodesic_torque(
                    self._w1_field(2.0 * h).reshape(*q.shape), q, bound_klein=True
                )
                h = su2_exp_apply(om, q, dt).reshape(h.shape)
        return self.head(h)  # type: ignore[no-any-return]


def count_parameters(model: nn.Module) -> int:
    """Retourne le nombre total de paramètres entraînables."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
