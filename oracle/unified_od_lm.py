"""Modèle unifié `O(d_h)` (`Householder-WY` + `Gnomonic-Klein` sur `S^{d_s-1}`) et témoin SOTA."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from oracle.householder_wy import HouseholderWYConfig, HouseholderWYLayer, LayerDecodeState
from oracle.lie_w1_lm import LieW1Config, LieW1LM
from oracle.sl2c_spinor import _KleinLinear
from torch import Tensor, nn

DUEL_ARMS: tuple[str, ...] = (
    "A0_modded_gpt_sota",
    "A1_w1_klein_euler",
    "A2_unified_gk_8l",
    "A3_unified_gk_4lx2",
)
DUEL_PARALLEL_ARMS: tuple[str, ...] = (
    "A0_modded_gpt_sota",
    "A2_unified_gk_8l",
    "A4_parallel_gk_8l",
    "A5_parallel_gk_4lx2",
)
ALL_DUEL_ARMS: tuple[str, ...] = (
    *DUEL_ARMS,
    "A4_parallel_gk_8l",
    "A5_parallel_gk_4lx2",
)
DEFAULT_DUEL_D_SPHERE: int = 64


def gnomonic_klein_step(v: Tensor, x: Tensor, dt: float) -> Tensor:
    """Rétraction projective Gnomonique–Klein exacte sur `S^{d_s-1}` (zéro `sin/cos/cross3`).

    Algébriquement identique à `cayley_su2_step` à `d_s=4` et à `(x+u)*rsqrt(1+||u||^2)`
    sur `S^{d_s-1}` (`<u, x> = 0`), avec invariance d'échelle `dt_s = dt / sqrt(d_s / 4)`.
    Normaliser `xt + u` directement élimine la dérive multiplicative BF16 cumulée (`K=32/256`).
    Garantit `||out||_2 == 1`, `<out, x> > 0` et préserve `xt.dtype` sous `AutocastCUDA`.
    """
    xt = x if x.dtype == v.dtype else x.to(v.dtype)
    v_perp = v - (v * xt).sum(dim=-1, keepdim=True) * xt
    dt_s = float(dt) / math.sqrt(float(xt.shape[-1]) / 4.0)
    return F.normalize(xt + dt_s * v_perp, p=2.0, dim=-1, eps=1e-5).to(xt.dtype)


def normalize_spheres(x: Tensor, n_spheres: int, d_sphere: int) -> Tensor:
    """Projette chaque tranche `R^{d_s}` sur `S^{d_s-1}` en conservant `x.dtype`."""
    return F.normalize(x.reshape(*x.shape[:-1], n_spheres, d_sphere), 2.0, -1, 1e-5).to(x.dtype)


def max_sphere_norm_drift(state: Tensor) -> float:
    """Dérive maximale `| ||state_s||_2 - 1 |` sur l'ensemble des sphères `S^{d_s-1}`."""
    return float((state.detach().float().norm(p=2.0, dim=-1) - 1.0).abs().max().item())


@dataclass(frozen=True)
class UnifiedODConfig:
    """Configuration du modèle unifié `O(d_h)` (`Householder-WY` + `Gnomonic-Klein`)."""

    vocab_size: int = 8192
    d_model: int = 512
    n_layers: int = 8
    k_train: int = 1
    n_heads: int = 8
    d_ff: int = 1344
    d_sphere: int = DEFAULT_DUEL_D_SPHERE
    dt_train: float | None = None
    use_x0_skip: bool = False
    use_gamma: bool = True
    chunk_size: int = 64
    use_triton: bool = True
    use_conv: bool = True
    beta_max: float = 2.0
    tie_weights: bool = False
    mlp_type: Literal["swiglu", "relu2"] = "swiglu"
    parallel_block: bool = False

    @property
    def n_eff_layers(self) -> int:
        return self.n_layers * self.k_train

    @property
    def n_spheres(self) -> int:
        return self.d_model // self.d_sphere

    @property
    def eff_dt(self) -> float:
        if self.dt_train is not None:
            return float(self.dt_train)
        if self.parallel_block:
            return 1.0 / (2.0 * math.sqrt(float(max(1, self.n_eff_layers))))
        return 1.0 / math.sqrt(float(2 * max(1, self.n_eff_layers)))


class UnifiedODBlock(nn.Module):
    """Bloc `WY + MLP` (`Π_1` sur `w_o`/`ff_down`|`c_proj`) séquentiel ou parallèle sur `S^{d_s-1}`."""

    def __init__(self, cfg: UnifiedODConfig) -> None:
        super().__init__()
        if (
            cfg.d_sphere < 2
            or cfg.d_model % cfg.d_sphere
            or cfg.d_model % 4
            or cfg.d_ff % 4
            or cfg.mlp_type not in ("swiglu", "relu2")
        ):
            raise ValueError(
                f"Config invalide: d={cfg.d_model} ff={cfg.d_ff} ds={cfg.d_sphere} mlp={cfg.mlp_type}"
            )
        self.cfg, self.scale_rms = cfg, math.sqrt(float(cfg.d_sphere))
        wy_c = HouseholderWYConfig(
            cfg.vocab_size, cfg.d_model, cfg.n_eff_layers, cfg.n_heads, cfg.d_ff, 1, 4,
            cfg.chunk_size, cfg.use_triton, cfg.use_conv, cfg.beta_max, cfg.tie_weights,
        )  # fmt: skip
        mk_g = lambda: nn.Parameter(torch.ones(cfg.d_model)) if cfg.use_gamma else None
        self.gamma_in1 = mk_g()
        self.gamma_in2 = None if cfg.parallel_block else mk_g()
        self.lam_0 = nn.Parameter(torch.zeros(1)) if cfg.use_x0_skip else None
        self.wy = HouseholderWYLayer(wy_c)
        self.wy.w_o = _KleinLinear(self.wy.w_o)  # type: ignore[assignment]
        std_o = 0.02 / math.sqrt(2.0 * max(1, cfg.n_eff_layers))
        nn.init.normal_(self.wy.w_o.linear.weight, std=std_o)  # type: ignore[union-attr]
        if cfg.mlp_type == "relu2":
            self.c_fc = nn.Linear(cfg.d_model, cfg.d_ff, False)
            self.c_proj = _KleinLinear(nn.Linear(cfg.d_ff, cfg.d_model, False))
            nn.init.normal_(self.c_fc.weight, std=0.02)
            nn.init.normal_(self.c_proj.linear.weight, std=std_o)
        else:
            self.ff_gate = nn.Linear(cfg.d_model, cfg.d_ff, False)
            self.ff_up = nn.Linear(cfg.d_model, cfg.d_ff, False)
            self.ff_down = _KleinLinear(nn.Linear(cfg.d_ff, cfg.d_model, False))
            nn.init.normal_(self.ff_gate.weight, std=0.02)
            nn.init.normal_(self.ff_up.weight, std=0.02)
            nn.init.normal_(self.ff_down.linear.weight, std=std_o)

    def _inp(self, st: Tensor, lead: tuple[int, ...], g: Tensor | None) -> Tensor:
        x = (self.scale_rms * st).reshape(*lead, self.cfg.d_model)
        return x * g.to(x.dtype) if g is not None else x

    def _ffn(self, x: Tensor) -> Tensor:
        if self.cfg.mlp_type == "relu2":
            return self.c_proj(F.relu(self.c_fc(x)).square())  # type: ignore[no-any-return]
        return self.ff_down(F.silu(self.ff_gate(x)) * self.ff_up(x))  # type: ignore[no-any-return]

    def _step(
        self, v_flat: Tensor, st: Tensor, dt: float, x0: Tensor | None, *, x0_scale: float = 1.0
    ) -> Tensor:
        v = v_flat.reshape(*st.shape)
        if self.lam_0 is not None and x0 is not None:
            v = v + self.lam_0.to(v.dtype) * (x0.to(v.dtype) * x0_scale)
        return gnomonic_klein_step(v, st, dt)

    def forward(
        self,
        st: Tensor,
        *,
        dt: float | None = None,
        x0: Tensor | None = None,
        s0: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Exécute un bloc `WY + MLP` sur `S^{d_s-1}` et retourne `(next_state, s_final)`."""
        sdt, lead = (
            self.cfg.eff_dt if dt is None else float(dt),
            (int(st.shape[0]), int(st.shape[1])),
        )
        if self.cfg.parallel_block:
            x_in = self._inp(st, lead, self.gamma_in1)
            v_dyn, sf = self.wy(x_in, s0=s0)
            v_tot = v_dyn + self._ffn(x_in)
            return self._step(v_tot, st, sdt, x0, x0_scale=self.scale_rms), sf
        v1, sf = self.wy(self._inp(st, lead, self.gamma_in1), s0=s0)
        q = self._step(v1, st, sdt, x0)
        return self._step(self._ffn(self._inp(q, lead, self.gamma_in2)), q, sdt, x0), sf

    def step_decode(
        self,
        st: Tensor,
        lst: LayerDecodeState,
        *,
        dt: float | None = None,
        x0: Tensor | None = None,
    ) -> tuple[Tensor, LayerDecodeState]:
        """Pas incrémental `O(1)` VRAM identique à `forward`."""
        sdt, lead = self.cfg.eff_dt if dt is None else float(dt), (int(st.shape[0]),)
        if self.cfg.parallel_block:
            x_in = self._inp(st, lead, self.gamma_in1)
            v_dyn, nst = self.wy.step_decode(x_in, lst)
            v_tot = v_dyn + self._ffn(x_in)
            return self._step(v_tot, st, sdt, x0, x0_scale=self.scale_rms), nst
        v1, nst = self.wy.step_decode(self._inp(st, lead, self.gamma_in1), lst)
        q = self._step(v1, st, sdt, x0)
        return self._step(self._ffn(self._inp(q, lead, self.gamma_in2)), q, sdt, x0), nst


class UnifiedODLM(nn.Module):
    """Modèle unifié `O(d_h)` (`Householder-WY` + `Gnomonic-Klein`), `emb`/`head` déliés."""

    def __init__(self, cfg: UnifiedODConfig) -> None:
        super().__init__()
        self.cfg, self.vocab_size = cfg, cfg.vocab_size
        self.scale_rms = math.sqrt(float(cfg.d_sphere))
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([UnifiedODBlock(cfg) for _ in range(cfg.n_layers)])
        self.gamma_f = nn.Parameter(torch.ones(cfg.d_model)) if cfg.use_gamma else None
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        if cfg.tie_weights:
            self.head.weight = self.emb.weight
        else:
            nn.init.normal_(self.head.weight, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _init_state(self, x: Tensor) -> Tensor:
        return normalize_spheres(x, self.cfg.n_spheres, self.cfg.d_sphere)

    def _readout(self, st: Tensor, lead: tuple[int, ...]) -> Tensor:
        h = (self.scale_rms * st).reshape(*lead, self.cfg.d_model)
        return h * self.gamma_f.to(h.dtype) if self.gamma_f is not None else h

    def _run(self, ids: Tensor, n_loops: int | None, dt: float | None) -> tuple[Tensor, Tensor]:
        loops = self.cfg.k_train if n_loops is None else n_loops
        sdt = self.cfg.eff_dt if dt is None else float(dt)
        x0 = st = self._init_state(self.emb(ids))
        for _ in range(loops):
            for blk in self.blocks:
                st, _ = blk(st, dt=sdt, x0=x0)
        return self._readout(st, (int(ids.shape[0]), int(ids.shape[1]))), st

    def forward_logits_hidden_drift(
        self, token_ids: Tensor, *, n_loops: int | None = None, dt: float | None = None
    ) -> tuple[Tensor, Tensor, float]:
        """Retourne `(logits [B, T, V], h_final [B, T, D], drift_S)`."""
        h, st = self._run(token_ids, n_loops, dt)
        return self.head(h), h, max_sphere_norm_drift(st)

    def forward(
        self,
        token_ids: Tensor,
        *,
        n_loops: int | None = None,
        dt: float | None = None,
        return_hidden: bool = False,
    ) -> Tensor:
        """Retourne `h_final` si `return_hidden=True`, sinon `logits [B, T, V]`."""
        h, _ = self._run(token_ids, n_loops, dt)
        return h if return_hidden else self.head(h)  # type: ignore[no-any-return]

    def init_decode_states(
        self, bsz: int, dev: torch.device, dtype: torch.dtype, *, n_loops: int | None = None
    ) -> list[LayerDecodeState]:
        """Alloue un état `O(1)` par évaluation effective de bloc."""
        loops = self.cfg.k_train if n_loops is None else n_loops
        return [
            blk.wy.init_state(bsz, dev, dtype)
            for _ in range(loops)
            for blk in self.blocks
            if isinstance(blk, UnifiedODBlock)
        ]

    def step_decode(
        self,
        token_id: Tensor,
        states: list[LayerDecodeState],
        *,
        n_loops: int | None = None,
        dt: float | None = None,
    ) -> tuple[Tensor, Tensor, list[LayerDecodeState]]:
        """Pas incrémental `O(1)` VRAM identique à `forward`."""
        loops = self.cfg.k_train if n_loops is None else n_loops
        sdt = self.cfg.eff_dt if dt is None else float(dt)
        x0 = st = self._init_state(self.emb(token_id))
        nxt, idx = [], 0
        for _ in range(loops):
            for blk in self.blocks:
                st, nst = blk.step_decode(st, states[idx], dt=sdt, x0=x0)
                nxt.append(nst)
                idx += 1
        h = self._readout(st, (int(token_id.shape[0]),))
        return self.head(h), h, nxt


@torch.no_grad()
def probe_so_angle_stats(
    model: UnifiedODLM, token_ids: Tensor, *, dt: float | None = None, n_loops: int | None = None
) -> dict[str, float]:
    """Mesure `mean_v_norm`, `p99_dt_omega` (`dt_s * ||v_perp||`) et `p99_angle_rad`."""
    loops = model.cfg.k_train if n_loops is None else n_loops
    sdt, was_t = model.cfg.eff_dt if dt is None else float(dt), model.training
    dt_s = sdt / math.sqrt(float(model.cfg.d_sphere) / 4.0)
    model.eval()
    v_n, dt_o = [], []
    try:
        x0 = st = model._init_state(model.emb(token_ids))
        for _ in range(loops):
            for blk in model.blocks:
                assert isinstance(blk, UnifiedODBlock)
                lead = (int(st.shape[0]), int(st.shape[1]))
                if blk.cfg.parallel_block:
                    x_in = blk._inp(st, lead, blk.gamma_in1)
                    vs = (blk.wy(x_in)[0] + blk._ffn(x_in)).reshape(*st.shape).float()
                    if blk.lam_0 is not None:
                        vs = vs + blk.lam_0.float() * (x0.float() * blk.scale_rms)
                    sf = st.float()
                    vp = vs - (vs * sf).sum(-1, keepdim=True) * sf
                    v_n.append(vs.norm(dim=-1).reshape(-1))
                    dt_o.append((dt_s * vp.norm(dim=-1)).reshape(-1))
                    st = gnomonic_klein_step(vs, sf, sdt).to(st.dtype)
                else:
                    for is_ffn in (False, True):
                        vt = (
                            blk._ffn(blk._inp(st, lead, blk.gamma_in2))
                            if is_ffn
                            else blk.wy(blk._inp(st, lead, blk.gamma_in1))[0]
                        )
                        vs = vt.reshape(*st.shape).float()
                        if blk.lam_0 is not None:
                            vs = vs + blk.lam_0.float() * x0.float()
                        sf = st.float()
                        vp = vs - (vs * sf).sum(-1, keepdim=True) * sf
                        v_n.append(vs.norm(dim=-1).reshape(-1))
                        dt_o.append((dt_s * vp.norm(dim=-1)).reshape(-1))
                        st = gnomonic_klein_step(vs, sf, sdt).to(st.dtype)
    finally:
        if was_t:
            model.train()
    all_v, all_o = torch.cat(v_n), torch.cat(dt_o)
    om_q = (
        all_o if all_o.numel() <= 1_000_000 else all_o[:: (max(1, all_o.numel() // 1_000_000) | 1)]
    )
    p99 = float(torch.quantile(om_q, 0.99).item())
    return {
        "mean_v_norm": round(float(all_v.mean()), 5),
        "p99_dt_omega": round(p99, 5),
        "p99_angle_rad": round(math.atan(p99), 5),
    }


@dataclass(frozen=True)
class ModdedNanoGPTConfig:
    """Configuration du témoin loyal `ModdedNanoGPTCore` (cœur architectural 2026)."""

    vocab_size: int = 8192
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 1344
    max_seq_len: int = 2048
    rope_base: float = 10000.0
    logit_softcap: float | None = 15.0
    use_value_residual: bool = True
    tie_weights: bool = False

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


def _rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    h = int(x.shape[-1]) // 2
    return torch.cat((x[..., :h] * cos - x[..., h:] * sin, x[..., :h] * sin + x[..., h:] * cos), -1)


class _ModdedNanoGPTBlock(nn.Module):
    def __init__(self, cfg: ModdedNanoGPTConfig) -> None:
        super().__init__()
        d, h, hd = cfg.d_model, cfg.n_heads, cfg.head_dim
        self.cfg, self.ve_c = cfg, min(6, hd)
        self.lam_r, self.lam_0 = nn.Parameter(torch.ones(1)), nn.Parameter(torch.zeros(1))
        self.w_q = nn.Linear(d, d, False)
        self.w_k = nn.Linear(d, d, False)
        self.w_v = nn.Linear(d, d, False)
        self.w_o = nn.Linear(d, d, False)
        self.ve_gate = (
            nn.Parameter(torch.zeros(h, 2 * self.ve_c)) if cfg.use_value_residual else None
        )
        self.c_fc, self.c_proj = nn.Linear(d, cfg.d_ff, False), nn.Linear(cfg.d_ff, d, False)
        for lin in (self.w_q, self.w_k, self.w_v, self.c_fc):
            nn.init.normal_(lin.weight, std=0.5 / math.sqrt(d))
        nn.init.normal_(self.w_o.weight, std=0.02 / math.sqrt(2.0 * max(1, cfg.n_layers)))
        nn.init.zeros_(self.c_proj.weight)

    def _qkv(
        self, x: Tensor, x0: Tensor, ve: Tensor | None, cos: Tensor, sin: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        bsz, seq_len, d = x.shape
        h, hd = self.cfg.n_heads, self.cfg.head_dim
        x = self.lam_r.to(x.dtype) * x + self.lam_0.to(x.dtype) * x0
        xn = F.rms_norm(x, (d,)).to(x.dtype)
        q = self.w_q(xn).view(bsz, seq_len, h, hd).transpose(1, 2)
        k = self.w_k(xn).view(bsz, seq_len, h, hd).transpose(1, 2)
        v = self.w_v(xn).view(bsz, seq_len, h, hd).transpose(1, 2)
        q = _rope(F.rms_norm(q, (hd,)).to(x.dtype), cos, sin)
        k = _rope(F.rms_norm(k, (hd,)).to(x.dtype), cos, sin)
        if ve is not None and self.ve_gate is not None:
            gi = torch.cat((xn[..., : self.ve_c], ve[..., : self.ve_c]), -1)
            vg = (2.0 * torch.sigmoid(F.linear(gi, self.ve_gate.to(x.dtype)))).to(x.dtype)
            v = v + (vg.view(bsz, seq_len, h, 1) * ve.view(bsz, seq_len, h, hd)).transpose(1, 2)
        return x, q, k, v

    def forward(self, x: Tensor, x0: Tensor, ve: Tensor | None, cos: Tensor, sin: Tensor) -> Tensor:
        bsz, seq_len, d = x.shape
        x, q, k, v = self._qkv(x, x0, ve, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.w_o(y.transpose(1, 2).contiguous().view(bsz, seq_len, d))
        return x + self.c_proj(F.relu(self.c_fc(F.rms_norm(x, (d,)).to(x.dtype))).square())

    def forward_kv(
        self,
        x: Tensor,
        x0: Tensor,
        ve: Tensor | None,
        cos: Tensor,
        sin: Tensor,
        kv: tuple[Tensor, Tensor],
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Passe causale ou pas `T=1` avec mise à jour du cache KV `O(T)`."""
        bsz, seq_len, d = x.shape
        kp, vp = kv
        if seq_len > 1 and kp.shape[2] > 0:
            raise ValueError("forward_kv ne supporte pas le chunked prefill (seq_len>1 et kv>0)")
        x, q, k, v = self._qkv(x, x0, ve, cos, sin)
        k, v = k.to(kp.dtype), v.to(vp.dtype)
        ka = k if kp.shape[2] == 0 else torch.cat((kp, k), dim=2)
        va = v if vp.shape[2] == 0 else torch.cat((vp, v), dim=2)
        y = F.scaled_dot_product_attention(q, ka, va, is_causal=(seq_len > 1 and kp.shape[2] == 0))
        x = x + self.w_o(y.transpose(1, 2).contiguous().view(bsz, seq_len, d))
        return x + self.c_proj(F.relu(self.c_fc(F.rms_norm(x, (d,)).to(x.dtype))).square()), (
            ka,
            va,
        )


class ModdedNanoGPTCore(nn.Module):
    """Témoin loyal Transformer 2026 (RoPE, QK-Norm, ReLU², Value Residual, `x_0`, softcap)."""

    def __init__(self, cfg: ModdedNanoGPTConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads or cfg.head_dim % 2:
            raise ValueError(f"Config invalide: d_model={cfg.d_model} n_heads={cfg.n_heads}")
        self.cfg, self.vocab_size = cfg, cfg.vocab_size
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.value_embed = (
            nn.Embedding(cfg.vocab_size, cfg.d_model) if cfg.use_value_residual else None
        )
        self.blocks = nn.ModuleList([_ModdedNanoGPTBlock(cfg) for _ in range(cfg.n_layers)])
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        if self.value_embed is not None:
            nn.init.normal_(self.value_embed.weight, std=0.01)
        if cfg.tie_weights:
            self.head.weight = self.emb.weight
        else:
            nn.init.normal_(self.head.weight, std=0.02)
        inv = 1.0 / (cfg.rope_base ** (torch.arange(0, cfg.head_dim, 2).float() / cfg.head_dim))
        self.register_buffer("_inv_freq", inv, persistent=False)
        self.register_buffer("_rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("_rope_sin", torch.empty(0), persistent=False)
        self._build_rope(cfg.max_seq_len)

    def _build_rope(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self._inv_freq.device, dtype=torch.float32)  # type: ignore[arg-type]
        ang = torch.outer(t, self._inv_freq)  # type: ignore[arg-type]
        self._rope_cos, self._rope_sin = ang.cos()[None, None], ang.sin()[None, None]

    def apply_softcap(self, logits: Tensor) -> Tensor:
        """Applique `softcap * tanh(logits / softcap)` si configuré."""
        sc = self.cfg.logit_softcap
        return logits if sc is None else float(sc) * torch.tanh(logits / float(sc))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _embed_normed(self, token_ids: Tensor) -> Tensor:
        dev_t = token_ids.device.type
        dt = (
            torch.get_autocast_dtype(dev_t)
            if torch.is_autocast_enabled(dev_t)
            else self.emb.weight.dtype
        )
        return F.rms_norm(self.emb(token_ids), (self.cfg.d_model,)).to(dt)

    def forward(self, token_ids: Tensor, *, return_hidden: bool = False) -> Tensor:
        """Retourne `h_final` si `return_hidden=True`, sinon `logits [B, T, V]`."""
        seq_len = int(token_ids.shape[1])
        if seq_len > int(self._rope_cos.shape[2]):  # type: ignore[index]
            self._build_rope(seq_len)
        x = x0 = self._embed_normed(token_ids)
        ve = self.value_embed(token_ids).to(x.dtype) if self.value_embed is not None else None
        cos = self._rope_cos[:, :, :seq_len].to(x.dtype)  # type: ignore[index]
        sin = self._rope_sin[:, :, :seq_len].to(x.dtype)  # type: ignore[index]
        for blk in self.blocks:
            x = blk(x, x0, ve, cos, sin)
        h = F.rms_norm(x, (self.cfg.d_model,)).to(x.dtype)
        return h if return_hidden else self.apply_softcap(self.head(h))

    def init_decode_states(
        self, bsz: int, dev: torch.device, dtype: torch.dtype
    ) -> list[tuple[Tensor, Tensor]]:
        """Alloue un cache KV vide `[B, H, 0, hd]` par couche (`O(T)` en décodage)."""
        sh = (bsz, self.cfg.n_heads, 0, self.cfg.head_dim)
        return [
            (torch.empty(sh, device=dev, dtype=dtype), torch.empty(sh, device=dev, dtype=dtype))
            for _ in self.blocks
        ]

    def prefill_kv(
        self, token_ids: Tensor, kv_states: list[tuple[Tensor, Tensor]]
    ) -> tuple[Tensor, Tensor, list[tuple[Tensor, Tensor]]]:
        """Pré-remplit le cache KV sur `token_ids [B, T]` et retourne `(logits, h, kv)`."""
        seq_len = int(token_ids.shape[1])
        pos0 = int(kv_states[0][0].shape[2])
        if pos0 + seq_len > int(self._rope_cos.shape[2]):  # type: ignore[index]
            self._build_rope(pos0 + seq_len)
        x = x0 = self._embed_normed(token_ids)
        ve = self.value_embed(token_ids).to(x.dtype) if self.value_embed is not None else None
        cos = self._rope_cos[:, :, pos0 : pos0 + seq_len].to(x.dtype)  # type: ignore[index]
        sin = self._rope_sin[:, :, pos0 : pos0 + seq_len].to(x.dtype)  # type: ignore[index]
        nxt: list[tuple[Tensor, Tensor]] = []
        for idx, blk in enumerate(self.blocks):
            assert isinstance(blk, _ModdedNanoGPTBlock)
            x, kv_n = blk.forward_kv(x, x0, ve, cos, sin, kv_states[idx])
            nxt.append(kv_n)
        h = F.rms_norm(x, (self.cfg.d_model,)).to(x.dtype)
        return self.apply_softcap(self.head(h)), h, nxt

    def step_decode(
        self, token_id: Tensor, kv_states: list[tuple[Tensor, Tensor]]
    ) -> tuple[Tensor, Tensor, list[tuple[Tensor, Tensor]]]:
        """Pas incrémental `O(T)` avec cache KV (`token_id [B]`)."""
        lg, h, nxt = self.prefill_kv(token_id.unsqueeze(1), kv_states)
        return lg[:, 0], h[:, 0], nxt


def match_nanogpt_dff(
    target_params: int, vocab_size: int, d_model: int, n_layers: int, n_heads: int
) -> int:
    """Ajuste `d_ff` de `ModdedNanoGPTCore` (multiple de 8) pour iso-paramètres exacts."""
    base = ModdedNanoGPTCore(
        ModdedNanoGPTConfig(vocab_size, d_model, n_layers, n_heads, 8, tie_weights=False)
    ).num_parameters()
    per_dff = 2 * d_model * n_layers
    return max(8, round((target_params - base + 8 * per_dff) / (per_dff * 8)) * 8)


AnyDuelModel = ModdedNanoGPTCore | LieW1LM | UnifiedODLM


def build_duel_arm(
    arm: str,
    *,
    vocab_size: int = 8192,
    d_model: int = 512,
    n_heads: int = 8,
    d_ff: int = 1344,
    d_sphere: int = DEFAULT_DUEL_D_SPHERE,
    chunk_size: int = 64,
    use_triton: bool = True,
    use_conv: bool = True,
    tie_weights: bool = False,
) -> AnyDuelModel:
    """Construit l'un des bras loyaux du duel `A0..A5` (`emb`/`head` déliés par défaut)."""
    if arm == "A0_modded_gpt_sota":
        ref_p = UnifiedODLM(
            UnifiedODConfig(
                vocab_size, d_model, 8, 1, n_heads, d_ff, d_sphere,
                chunk_size=chunk_size, use_triton=False, use_conv=use_conv, tie_weights=tie_weights,
            )
        ).num_parameters()  # fmt: skip
        dff_g = match_nanogpt_dff(ref_p, vocab_size, d_model, 8, n_heads)
        return ModdedNanoGPTCore(
            ModdedNanoGPTConfig(
                vocab_size, d_model, 8, n_heads, dff_g, max_seq_len=4096, tie_weights=tie_weights
            )
        )
    if arm == "A1_w1_klein_euler":
        return LieW1LM(
            LieW1Config(
                vocab_size, d_model, 8, 1, n_heads, d_ff, "euler", 1.0,
                chunk_size, use_triton, use_conv, 2.0, tie_weights,
            )
        )  # fmt: skip
    if arm in ("A2_unified_gk_8l", "A3_unified_gk_4lx2"):
        nl, kt = (8, 1) if arm == "A2_unified_gk_8l" else (4, 2)
        return UnifiedODLM(
            UnifiedODConfig(
                vocab_size, d_model, nl, kt, n_heads, d_ff, d_sphere, None, False, True,
                chunk_size, use_triton, use_conv, 2.0, tie_weights,
            )
        )  # fmt: skip
    if arm in ("A4_parallel_gk_8l", "A5_parallel_gk_4lx2"):
        nl, kt = (8, 1) if arm == "A4_parallel_gk_8l" else (4, 2)
        d_ff_par = max(8, ((3 * d_ff) // 2 // 8) * 8)
        return UnifiedODLM(
            UnifiedODConfig(
                vocab_size, d_model, nl, kt, n_heads, d_ff_par, d_sphere, None, True, True,
                chunk_size, use_triton, use_conv, 2.0, tie_weights, "relu2", True,
            )
        )  # fmt: skip
    raise ValueError(f"Bras inconnu : {arm!r} (attendu parmi {ALL_DUEL_ARMS})")
