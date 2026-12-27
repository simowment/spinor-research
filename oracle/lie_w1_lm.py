"""Modèles `W1_klein` et boucles `SU(2)` à couple géodésique borné Klein `Π_1` (`L4a`)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from oracle.householder_wy import HouseholderWYConfig, HouseholderWYLayer, LayerDecodeState
from oracle.sl2c_spinor import _KleinLinear
from torch import Tensor, nn

ResidualMode = Literal["euler", "su2_torque", "su2_cayley_gamma"]
LIE_N2_V2_ARMS: tuple[str, ...] = (
    "K0_w1_8l_euler",
    "K1v2_8l_cayley_dt050",
    "K1v2_8l_cayley_dt025",
    "K3v2_4lx2_cayley_dt035",
)
LIE_N2_ARMS: tuple[str, ...] = (
    "K0_w1_8l_euler",
    "K1_w1_8l_su2_torque",
    "K2_loop_4lx2_euler",
    "K3_loop_4lx2_su2_torque",
    "K1v2_8l_cayley_dt050",
    "K1v2_8l_cayley_dt025",
    "K3v2_4lx2_cayley_dt035",
)
_HALF_PI = 0.5 * math.pi


def _cross3(a: Tensor, b: Tensor) -> Tensor:
    """Produit vectoriel 3D élément par élément (zéro graph break `torch.compile`)."""
    ax, ay, az = a.unbind(dim=-1)
    bx, by, bz = b.unbind(dim=-1)
    return torch.stack((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx), dim=-1)


def _omega_torque(v: Tensor, q: Tensor) -> Tensor:
    """Calcule `ω = 2 Im(v · q̄)` sur des blocs `[..., 4]` dans le dtype courant."""
    return 2.0 * (
        q[..., :1] * v[..., 1:] - v[..., :1] * q[..., 1:] + _cross3(q[..., 1:], v[..., 1:])
    )


def _quat_mul(p: Tensor, q: Tensor) -> Tensor:
    """Produit de Hamilton `p · q` sur des blocs `[..., 4]`."""
    pw, pv, qw, qv = p[..., :1], p[..., 1:], q[..., :1], q[..., 1:]
    return torch.cat(
        (pw * qw - (pv * qv).sum(dim=-1, keepdim=True), pw * qv + qw * pv + _cross3(pv, qv)),
        dim=-1,
    )


def cayley_su2_step_bf16(v: Tensor, q: Tensor, dt: float = 0.5) -> Tensor:
    """Pas géodésique rationnel de Cayley dans `SU(2)^m` en dtype natif (`BF16`/`FP32`).

    Garantit zéro `sin/cos/sqrt/where`, aucun cast FP32 forcé (suit `v.dtype` sous
    autocast CUDA), et une dérive `| ||q_next||_2 - 1 |` bornée par `F.normalize`
    (`<= 0.006` en BF16, `<= 1e-6` en FP32).
    """
    qt = q if q.dtype == v.dtype else q.to(v.dtype)
    omega = _omega_torque(v, qt)
    u = (0.5 * float(dt)) * omega
    inv = torch.rsqrt(1.0 + (u * u).sum(dim=-1, keepdim=True))
    p = torch.cat((inv, u * inv), dim=-1)
    return F.normalize(_quat_mul(p, qt), p=2.0, dim=-1, eps=1e-5).to(qt.dtype)


def su2_klein_torque_step_fast(v: Tensor, q: Tensor, dt: float = 1.0) -> Tensor:
    """Pas géodésique `SU(2)^m` borné Klein en FP32 pur (sans branch, 0 graph break).

    Calcule `v~ = (π/2) v / sqrt(1 + ||v||²)`, `ω = 2 Im(v~ · q̄)`, puis
    `q_next = exp((dt/2) ω) · q` (Taylor pair pour `h² < 1e-4`, backward fini à `ω = 0`).
    """
    vf, qf = v.float(), q.float()
    vb = vf * (_HALF_PI * torch.rsqrt(1.0 + (vf * vf).sum(dim=-1, keepdim=True)))
    qw, qv = qf[..., :1], qf[..., 1:]
    omega = _omega_torque(vb, qf)
    half_dt = 0.5 * float(dt)
    h2 = (half_dt * half_dt) * (omega * omega).sum(dim=-1, keepdim=True)
    small = h2 < 1e-4
    h_safe = torch.sqrt(torch.where(small, torch.ones_like(h2), h2))
    c = torch.where(small, 1.0 - 0.5 * h2 + (h2 * h2) * (1.0 / 24.0), torch.cos(h_safe))
    s = torch.where(
        small,
        half_dt * (1.0 - h2 * (1.0 / 6.0) + (h2 * h2) * (1.0 / 120.0)),
        half_dt * (torch.sin(h_safe) / h_safe),
    )
    u = s * omega
    out_w = c * qw - (u * qv).sum(dim=-1, keepdim=True)
    out_v = c * qv + qw * u + _cross3(u, qv)
    return torch.cat((out_w, out_v), dim=-1)


def normalize_s3_blocks(
    x: Tensor, n_blocks: int, eps: float = 1e-6, *, keep_dtype: bool = False
) -> Tensor:
    """Projette chaque bloc `R^4` sur la sphère unité `S^3` (FP32 ou dtype natif)."""
    src = x if keep_dtype else x.float()
    return F.normalize(src.reshape(*x.shape[:-1], n_blocks, 4), p=2.0, dim=-1, eps=eps)


def _quat_left_i(q: Tensor) -> Tensor:
    """Isométrie fixe `q ↦ i·q` sur `S^3` : `⟨i·q, q⟩ ≡ 0` (supprime l'auto-écho `O(D)` lié)."""
    q0, q1, q2, q3 = q.unbind(dim=-1)
    return torch.stack((-q1, q0, -q3, q2), dim=-1)


def max_quat_norm_drift(hidden_2q: Tensor) -> float:
    """Dérive maximale `| ||(0.5 * h)_b||_2 - 1 |` des blocs spinors `S^3`."""
    q = 0.5 * hidden_2q.detach().float().reshape(*hidden_2q.shape[:-1], -1, 4)
    return float((q.norm(p=2.0, dim=-1) - 1.0).abs().max().item())


@dataclass(frozen=True)
class LieW1Config:
    """Configuration commune des bras `K0..K3` et `v2` (`Householder-WY` `n_h=1`, `Π_1`)."""

    vocab_size: int = 8192
    d_model: int = 512
    n_layers: int = 8
    k_train: int = 1
    n_heads: int = 8
    d_ff: int = 1344
    mode: ResidualMode = "euler"
    dt_train: float = 1.0
    chunk_size: int = 64
    use_triton: bool = True
    use_conv: bool = True
    beta_max: float = 2.0
    tie_weights: bool = True

    @property
    def n_eff_layers(self) -> int:
        return self.n_layers * self.k_train

    @property
    def n_blocks(self) -> int:
        return self.d_model // 4


class LieW1Block(nn.Module):
    """Bloc `WY + SwiGLU` (`Π_1` sur `w_o` et `ff_down`) : `euler`, `su2_torque`, `su2_cayley_gamma`.

    En modes `SU(2)`, aucune `RMSNorm` ne s'applique au flux résiduel :
    l'état est un tenseur de spinors unitaires `q [B, T, m, 4]` (`RMS(2*q) == 1.0`).
    """

    def __init__(self, cfg: LieW1Config) -> None:
        super().__init__()
        if (
            cfg.d_model % 4 != 0
            or cfg.d_ff % 4 != 0
            or cfg.dt_train <= 0.0
            or cfg.mode not in ("euler", "su2_torque", "su2_cayley_gamma")
        ):
            raise ValueError(
                f"Config invalide : d={cfg.d_model}, ff={cfg.d_ff}, "
                f"dt={cfg.dt_train}, mode={cfg.mode!r}"
            )
        self.cfg, self.mode, self.n_blocks = cfg, cfg.mode, cfg.n_blocks
        wy_cfg = HouseholderWYConfig(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            n_layers=cfg.n_eff_layers,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            n_h=1,
            conv_kernel=4,
            chunk_size=cfg.chunk_size,
            use_triton=cfg.use_triton,
            use_conv=cfg.use_conv,
            beta_max=cfg.beta_max,
            tie_weights=cfg.tie_weights,
        )
        is_euler = cfg.mode == "euler"
        is_cayley = cfg.mode == "su2_cayley_gamma"
        self.norm1: nn.RMSNorm | None = nn.RMSNorm(cfg.d_model) if is_euler else None
        self.norm2: nn.RMSNorm | None = nn.RMSNorm(cfg.d_model) if is_euler else None
        self.gamma_in1: nn.Parameter | None = (
            nn.Parameter(torch.ones(cfg.d_model)) if is_cayley else None
        )
        self.gamma_in2: nn.Parameter | None = (
            nn.Parameter(torch.ones(cfg.d_model)) if is_cayley else None
        )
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

    def _s3_input(self, state: Tensor, flat_shape: tuple[int, ...], gamma: Tensor | None) -> Tensor:
        inp = (2.0 * state).reshape(*flat_shape, self.cfg.d_model)
        return inp * gamma.to(inp.dtype) if gamma is not None else inp

    def _s3_step(self, v_blocks: Tensor, q: Tensor, dt: float) -> Tensor:
        if self.mode == "su2_cayley_gamma":
            return cayley_su2_step_bf16(v_blocks, q, dt)
        return su2_klein_torque_step_fast(v_blocks, q, dt)

    def forward(
        self, state: Tensor, *, dt: float | None = None, s0: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Exécute un bloc `WY + SwiGLU` et retourne `(next_state, s_final)`."""
        step_dt = self.cfg.dt_train if dt is None else float(dt)
        if self.mode == "euler":
            assert self.norm1 is not None and self.norm2 is not None
            wy_out, s_final = self.wy(self.norm1(state), s0=s0)
            x = state + step_dt * wy_out
            return x + step_dt * self._ffn(self.norm2(x)), s_final
        bsz, seq_len, _, _ = state.shape
        v1, s_final = self.wy(self._s3_input(state, (bsz, seq_len), self.gamma_in1), s0=s0)
        q = self._s3_step(v1.reshape(bsz, seq_len, self.n_blocks, 4), state, step_dt)
        v2 = self._ffn(self._s3_input(q, (bsz, seq_len), self.gamma_in2))
        return self._s3_step(v2.reshape(bsz, seq_len, self.n_blocks, 4), q, step_dt), s_final

    def step_decode(
        self, state: Tensor, layer_st: LayerDecodeState, *, dt: float | None = None
    ) -> tuple[Tensor, LayerDecodeState]:
        """Pas incrémental `O(1)` VRAM (`state [B, D]` ou `[B, m, 4]`)."""
        step_dt = self.cfg.dt_train if dt is None else float(dt)
        if self.mode == "euler":
            assert self.norm1 is not None and self.norm2 is not None
            wy_out, new_st = self.wy.step_decode(self.norm1(state), layer_st)
            x = state + step_dt * wy_out
            return x + step_dt * self._ffn(self.norm2(x)), new_st
        bsz = state.shape[0]
        v1, new_st = self.wy.step_decode(self._s3_input(state, (bsz,), self.gamma_in1), layer_st)
        q = self._s3_step(v1.reshape(bsz, self.n_blocks, 4), state, step_dt)
        v2 = self._ffn(self._s3_input(q, (bsz,), self.gamma_in2))
        return self._s3_step(v2.reshape(bsz, self.n_blocks, 4), q, step_dt), new_st


class LieW1LM(nn.Module):
    """Modèle de langage `W1_klein` ou boucle `4×2` (`euler` / `su2_torque` / `su2_cayley_gamma`)."""

    def __init__(self, cfg: LieW1Config) -> None:
        super().__init__()
        self.cfg, self.vocab_size, self.mode = cfg, cfg.vocab_size, cfg.mode
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([LieW1Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f: nn.RMSNorm | None = nn.RMSNorm(cfg.d_model) if cfg.mode == "euler" else None
        self.gamma_f: nn.Parameter | None = (
            nn.Parameter(torch.ones(cfg.d_model)) if cfg.mode == "su2_cayley_gamma" else None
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

    def _init_state(self, x: Tensor) -> Tensor:
        if self.mode == "euler":
            return x
        is_cayley = self.mode == "su2_cayley_gamma"
        return normalize_s3_blocks(
            x, self.cfg.n_blocks, eps=1e-5 if is_cayley else 1e-6, keep_dtype=is_cayley
        )

    def _readout_state(self, state: Tensor, lead_shape: tuple[int, ...]) -> Tensor:
        if self.mode == "euler":
            assert self.norm_f is not None
            return self.norm_f(state)  # type: ignore[no-any-return]
        h = (2.0 * _quat_left_i(state)).reshape(*lead_shape, self.cfg.d_model)
        return h * self.gamma_f.to(h.dtype) if self.gamma_f is not None else h

    def _run_trunk_with_state(
        self, token_ids: Tensor, *, n_loops: int | None = None, dt: float | None = None
    ) -> tuple[Tensor, Tensor]:
        loops = self.cfg.k_train if n_loops is None else n_loops
        if loops < 1:
            raise ValueError(f"n_loops doit être >= 1, reçu {loops}")
        step_dt = self.cfg.dt_train if dt is None else float(dt)
        state = self._init_state(self.emb(token_ids))
        for _ in range(loops):
            for blk in self.blocks:
                state, _ = blk(state, dt=step_dt)
        return self._readout_state(state, (token_ids.shape[0], token_ids.shape[1])), state

    def _run_trunk(
        self, token_ids: Tensor, *, n_loops: int | None = None, dt: float | None = None
    ) -> Tensor:
        return self._run_trunk_with_state(token_ids, n_loops=n_loops, dt=dt)[0]

    def forward_logits_and_hidden(
        self, token_ids: Tensor, *, n_loops: int | None = None, dt: float | None = None
    ) -> tuple[Tensor, Tensor]:
        """Retourne `(logits [B, T, V], h_final [B, T, D])` en une seule passe."""
        h = self._run_trunk(token_ids, n_loops=n_loops, dt=dt)
        return self.head(h), h

    def forward_logits_hidden_drift(
        self, token_ids: Tensor, *, n_loops: int | None = None, dt: float | None = None
    ) -> tuple[Tensor, Tensor, float | None]:
        """Retourne `(logits, h_final, drift_S3)` mesuré avant `gamma_f`."""
        h, state = self._run_trunk_with_state(token_ids, n_loops=n_loops, dt=dt)
        drift = None if self.mode == "euler" else max_quat_norm_drift(2.0 * state)
        return self.head(h), h, drift

    def forward(
        self,
        token_ids: Tensor,
        *,
        n_loops: int | None = None,
        dt: float | None = None,
        return_hidden: bool = False,
    ) -> Tensor:
        """Retourne `h_final` si `return_hidden=True`, sinon `logits [B, T, V]`."""
        h = self._run_trunk(token_ids, n_loops=n_loops, dt=dt)
        return h if return_hidden else self.head(h)  # type: ignore[no-any-return]

    def init_decode_states(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        n_loops: int | None = None,
    ) -> list[LayerDecodeState]:
        """Alloue un état `O(1)` par évaluation effective de bloc (`n_layers * n_loops`)."""
        loops = self.cfg.k_train if n_loops is None else n_loops
        return [
            blk.wy.init_state(batch_size, device, dtype)
            for _ in range(loops)
            for blk in self.blocks
            if isinstance(blk, LieW1Block)
        ]

    def step_decode(
        self,
        token_id: Tensor,
        states: list[LayerDecodeState],
        *,
        n_loops: int | None = None,
        dt: float | None = None,
    ) -> tuple[Tensor, Tensor, list[LayerDecodeState]]:
        """Pas incrémental `O(1)` VRAM identique à `forward(ids, n_loops=loops, dt=dt)`."""
        loops = self.cfg.k_train if n_loops is None else n_loops
        step_dt = self.cfg.dt_train if dt is None else float(dt)
        state = self._init_state(self.emb(token_id))
        new_states: list[LayerDecodeState] = []
        idx = 0
        for _ in range(loops):
            for blk in self.blocks:
                state, nst = blk.step_decode(state, states[idx], dt=step_dt)
                new_states.append(nst)
                idx += 1
        h = self._readout_state(state, (token_id.shape[0],))
        return self.head(h), h, new_states


@torch.no_grad()
def probe_su2_angle_stats(
    model: LieW1LM,
    token_ids: Tensor,
    *,
    dt: float | None = None,
    n_loops: int | None = None,
) -> dict[str, float | None]:
    """Mesure `mean_v_norm`, `p99_dt_omega` et `frac_v_gt1` en éval (0 coût train)."""
    if model.mode == "euler":
        return {"mean_v_norm": None, "p99_dt_omega": None, "frac_v_gt1": None}
    loops = model.cfg.k_train if n_loops is None else n_loops
    step_dt = model.cfg.dt_train if dt is None else float(dt)
    was_t = model.training
    model.eval()
    v_norms: list[Tensor] = []
    dt_omegas: list[Tensor] = []

    def _record(v_b: Tensor, q_b: Tensor) -> None:
        vf, qf = v_b.float(), q_b.float()
        vb = (
            vf * (_HALF_PI * torch.rsqrt(1.0 + (vf * vf).sum(dim=-1, keepdim=True)))
            if model.mode == "su2_torque"
            else vf
        )
        v_norms.append(vf.norm(dim=-1).reshape(-1))
        dt_omegas.append((step_dt * _omega_torque(vb, qf).norm(dim=-1)).reshape(-1))

    try:
        state = model._init_state(model.emb(token_ids))
        for _ in range(loops):
            for blk in model.blocks:
                assert isinstance(blk, LieW1Block)
                bsz, seq_len, _, _ = state.shape
                v1, _ = blk.wy(blk._s3_input(state, (bsz, seq_len), blk.gamma_in1))
                v1b = v1.reshape(bsz, seq_len, blk.n_blocks, 4)
                _record(v1b, state)
                q = blk._s3_step(v1b, state, step_dt)
                v2b = blk._ffn(blk._s3_input(q, (bsz, seq_len), blk.gamma_in2)).reshape(
                    bsz, seq_len, blk.n_blocks, 4
                )
                _record(v2b, q)
                state = blk._s3_step(v2b, q, step_dt)
    finally:
        if was_t:
            model.train()
    all_v = torch.cat(v_norms)
    all_om = torch.cat(dt_omegas)
    om_q = (
        all_om
        if all_om.numel() <= 1_000_000
        else all_om[:: (max(1, all_om.numel() // 1_000_000) | 1)]
    )
    return {
        "mean_v_norm": round(float(all_v.mean().item()), 5),
        "p99_dt_omega": round(float(torch.quantile(om_q, 0.99).item()), 5),
        "frac_v_gt1": round(float((all_v > 1.0).float().mean().item()), 5),
    }


def build_lie_w1_arm(
    arm: str,
    *,
    vocab_size: int = 8192,
    d_model: int = 512,
    n_heads: int = 8,
    d_ff: int = 1344,
    use_triton: bool = True,
    chunk_size: int = 64,
    use_conv: bool = True,
    tie_weights: bool = True,
) -> LieW1LM:
    """Construit l'un des bras `K0..K3` ou `v2` (`n_eff_layers == 8` partout)."""
    specs: dict[str, tuple[int, int, ResidualMode, float]] = {
        "K0_w1_8l_euler": (8, 1, "euler", 1.0),
        "K1_w1_8l_su2_torque": (8, 1, "su2_torque", 1.0),
        "K2_loop_4lx2_euler": (4, 2, "euler", 1.0),
        "K3_loop_4lx2_su2_torque": (4, 2, "su2_torque", 1.0),
        "K1v2_8l_cayley_dt050": (8, 1, "su2_cayley_gamma", 0.50),
        "K1v2_8l_cayley_dt025": (8, 1, "su2_cayley_gamma", 0.25),
        "K3v2_4lx2_cayley_dt035": (4, 2, "su2_cayley_gamma", 0.35),
    }
    if arm not in specs:
        raise ValueError(f"Bras inconnu : {arm!r} (attendu parmi {LIE_N2_ARMS})")
    n_layers, k_train, mode, dt_train = specs[arm]
    return LieW1LM(
        LieW1Config(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            k_train=k_train,
            n_heads=n_heads,
            d_ff=d_ff,
            mode=mode,
            dt_train=dt_train,
            chunk_size=chunk_size,
            use_triton=use_triton,
            use_conv=use_conv,
            tie_weights=tie_weights,
        )
    )
