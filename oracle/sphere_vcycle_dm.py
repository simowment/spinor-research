"""Couplages sphériques strictement causaux sur `S^{d_s-1}` : DM antisymétrique et V-Cycle.

Transposition 100 % générale (`D3`/`D4`, zéro feature métier, strictement causal) :
1. `DMSphereAttention` : attention sphérique softmax causale avec couplage bilinéaire
   antisymétrique Dzyaloshinskii–Moriya `A_h = (U_h V_h^T - V_h U_h^T) / sqrt(2)`.
2. `CausalSphereVCycle` : restriction causale par blocs `B` (`T -> M = ceil(T/B)`),
   relaxation globale strictement passée (`j < c`) sur les macro-états `S^{d_s-1}`, et
   prolongation causale micro (`t`) -> macro (`j < floor(t/B)`) avec zéro fuite intra-bloc.
3. `SphereDMLoopedLM` et `VCycleUnifiedFPLM` : modèles bouclés à point fixe partageant
   exactement l'interface de `GeodesicFixedPointLM`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from oracle.geodesic_fixed_point import (
    AdaptiveOutput,
    EquilibriumOutput,
    _run_adaptive,
    _run_equilibrium,
)
from oracle.sl2c_spinor import _KleinLinear
from oracle.unified_od_lm import (
    UnifiedODBlock,
    UnifiedODConfig,
    gnomonic_klein_step,
    max_sphere_norm_drift,
    normalize_spheres,
)
from torch import Tensor, nn


@dataclass(frozen=True)
class DMSphereConfig:
    """Configuration du modèle bouclé `SphereDMLoopedLM` sur `S^{d_s-1}`."""

    vocab_size: int = 8
    d_model: int = 96
    n_blocks_per_iter: int = 2
    n_heads: int = 3
    d_ff: int = 408
    d_sphere: int = 32
    use_dm: bool = True
    dm_rank: int = 4
    dm_beta_max: float = 4.0
    dt_step: float = 0.5
    lam_fp: float = 0.05
    use_x0_skip: bool = True
    use_gamma: bool = True
    tie_weights: bool = False
    mlp_type: Literal["swiglu", "relu2"] = "relu2"

    @property
    def n_spheres(self) -> int:
        return self.d_model // self.d_sphere

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


@dataclass(frozen=True)
class VCycleFPConfig:
    """Configuration du modèle bouclé `VCycleUnifiedFPLM` (`WY` + `CausalSphereVCycle`)."""

    vocab_size: int = 8
    d_model: int = 96
    n_blocks_per_iter: int = 2
    n_heads: int = 3
    d_ff: int = 264
    d_sphere: int = 32
    block_size: int = 4
    chunk_size: int = 32
    dt_step: float = 0.5
    lam_fp: float = 0.05
    use_triton: bool = False
    use_conv: bool = False
    use_x0_skip: bool = True
    use_gamma: bool = True
    tie_weights: bool = False
    mlp_type: Literal["swiglu", "relu2"] = "relu2"

    @property
    def n_spheres(self) -> int:
        return self.d_model // self.d_sphere

    def to_unified_config(self) -> UnifiedODConfig:
        """Convertit la configuration en `UnifiedODConfig` pour réutiliser `UnifiedODBlock`."""
        return UnifiedODConfig(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_layers=self.n_blocks_per_iter,
            k_train=1,
            n_heads=self.n_heads,
            d_ff=self.d_ff,
            d_sphere=self.d_sphere,
            dt_train=self.dt_step,
            use_x0_skip=self.use_x0_skip,
            use_gamma=self.use_gamma,
            chunk_size=self.chunk_size,
            use_triton=self.use_triton,
            use_conv=self.use_conv,
            tie_weights=self.tie_weights,
            mlp_type=self.mlp_type,
            parallel_block=False,
        )


def _tau_from_raw(raw_tau: Tensor, tau_max: float) -> Tensor:
    """Borne la température sphérique dans `(0, tau_max)` (init `sqrt(hd)` pour `raw=-log(3)`)."""
    return tau_max * torch.sigmoid(raw_tau.float())


def _strictly_past_sphere_attn(
    q_hat: Tensor, k_hat: Tensor, v: Tensor, allow_mask: Tensor, tau: Tensor
) -> Tensor:
    """Attention softmax sphérique sans `NaN` (forward et backward) si une ligne est vide."""
    has_valid = allow_mask.any(dim=-1)
    safe_mask = allow_mask.clone()
    safe_mask[~has_valid, 0] = True
    logits = (q_hat.float() @ k_hat.float().transpose(-2, -1)) * tau.float().view(1, -1, 1, 1)
    logits = logits.masked_fill(~safe_mask[None, None, :, :], float("-inf"))
    attn = F.softmax(logits, dim=-1) * has_valid[None, None, :, None].to(logits.dtype)
    out: Tensor = attn.to(v.dtype) @ v
    return out


def _project_klein_linear(layer: _KleinLinear, x: Tensor) -> Tensor:
    """Applique la projection `project_klein` interne puis la couche linéaire avec typage strict."""
    g = x.float().reshape(*x.shape[:-1], -1, 4)
    den = (0.25 * g.pow(2).sum(-1, keepdim=True) + 1.0).sqrt()
    proj = (g / den).reshape(x.shape).to(x.dtype)
    out: Tensor = layer.linear(proj)
    return out


class DMSphereAttention(nn.Module):
    """Attention causale sur `S^{hd-1}` avec couplage antisymétrique Dzyaloshinskii–Moriya."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        use_dm: bool = True,
        dm_rank: int = 4,
        dm_beta_max: float = 4.0,
        n_eff_layers: int = 2,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0 or d_model % 4 != 0 or dm_rank < 1:
            raise ValueError(f"Config DM invalide : d={d_model}, h={n_heads}, r={dm_rank}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_dm = use_dm
        self.dm_rank = dm_rank
        self.dm_beta_max = dm_beta_max
        self.tau_max = 4.0 * math.sqrt(float(self.head_dim))

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = _KleinLinear(nn.Linear(d_model, d_model, bias=False))
        # raw_tau = -log(3) => tau_init = 0.25 * (4 * sqrt(hd)) = sqrt(hd)
        self.raw_tau = nn.Parameter(torch.full((n_heads,), -math.log(3.0)))

        for lin in (self.w_q, self.w_k, self.w_v):
            nn.init.normal_(lin.weight, std=0.5 / math.sqrt(float(d_model)))
        std_o = 0.02 / math.sqrt(2.0 * float(max(1, n_eff_layers)))
        nn.init.normal_(self.w_o.linear.weight, std=std_o)

        if use_dm:
            self.dm_u: nn.Parameter | None = nn.Parameter(
                torch.randn(n_heads, self.head_dim, dm_rank) * 0.1
            )
            self.dm_v: nn.Parameter | None = nn.Parameter(
                torch.randn(n_heads, self.head_dim, dm_rank) * 0.1
            )
            self.dm_raw_beta: nn.Parameter | None = nn.Parameter(torch.full((n_heads,), 0.15))
        else:
            self.dm_u = None
            self.dm_v = None
            self.dm_raw_beta = None

    def dm_factors(self) -> tuple[Tensor, Tensor, Tensor]:
        """Retourne `(U_hat, V_hat, beta)` normalisés en norme de Frobenius (`||A_h||_op <= |beta|`)."""
        if self.dm_u is None or self.dm_v is None or self.dm_raw_beta is None:
            raise RuntimeError("Couplage DM désactivé (use_dm=False)")
        u = self.dm_u.float()
        v = self.dm_v.float()
        u_hat = u / (u.pow(2).sum(dim=(-2, -1), keepdim=True).sqrt() + 1e-6)
        v_hat = v / (v.pow(2).sum(dim=(-2, -1), keepdim=True).sqrt() + 1e-6)
        beta = self.dm_beta_max * torch.tanh(self.dm_raw_beta.float())
        return u_hat, v_hat, beta

    def dm_logits(self, s_hat: Tensor) -> Tensor:
        """Calcule `beta_h * s_i^T ((U_h V_h^T - V_h U_h^T) / sqrt(2)) s_j` en `[B, H, T, T]`."""
        u_hat, v_hat, beta = self.dm_factors()
        sf = s_hat.float()
        p = torch.einsum("bhtd,hdr->bhtr", sf, u_hat)
        w = torch.einsum("bhtd,hdr->bhtr", sf, v_hat)
        skew = torch.einsum("bhtr,bhsr->bhts", p, w) - torch.einsum("bhtr,bhsr->bhts", w, p)
        return (beta / math.sqrt(2.0)).view(1, -1, 1, 1) * skew

    def forward(self, x_in: Tensor) -> Tensor:
        """Applique l'attention sphérique strictement causale et projette via `_KleinLinear`."""
        bsz, seq_len, d = x_in.shape
        h, hd = self.n_heads, self.head_dim
        q = self.w_q(x_in).view(bsz, seq_len, h, hd).transpose(1, 2)
        k = self.w_k(x_in).view(bsz, seq_len, h, hd).transpose(1, 2)
        v = self.w_v(x_in).view(bsz, seq_len, h, hd).transpose(1, 2)
        q_hat = F.normalize(q.float(), p=2.0, dim=-1, eps=1e-5)
        k_hat = F.normalize(k.float(), p=2.0, dim=-1, eps=1e-5)
        tau = _tau_from_raw(self.raw_tau, self.tau_max)
        logits = (q_hat @ k_hat.transpose(-2, -1)) * tau.view(1, -1, 1, 1)
        if self.use_dm:
            s_hat = F.normalize(
                x_in.float().view(bsz, seq_len, h, hd).transpose(1, 2),
                p=2.0,
                dim=-1,
                eps=1e-5,
            )
            logits = logits + self.dm_logits(s_hat)
        causal = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=x_in.device), diagonal=1
        )
        attn = F.softmax(logits.masked_fill(causal[None, None, :, :], float("-inf")), dim=-1)
        y = (attn.to(v.dtype) @ v).transpose(1, 2).contiguous().view(bsz, seq_len, d)
        return _project_klein_linear(self.w_o, y)


class SphereDMBlock(nn.Module):
    """Bloc séquentiel `DMSphereAttention + MLP` sur `S^{d_s-1}` avec `gnomonic_klein_step`."""

    def __init__(self, cfg: DMSphereConfig) -> None:
        super().__init__()
        if (
            cfg.d_sphere < 2
            or cfg.d_model % cfg.d_sphere != 0
            or cfg.d_model % 4 != 0
            or cfg.d_ff % 4 != 0
        ):
            raise ValueError(f"Config SphereDMBlock invalide : d={cfg.d_model}, ff={cfg.d_ff}")
        self.cfg = cfg
        self.scale_rms = math.sqrt(float(cfg.d_sphere))
        self.gamma_in1 = nn.Parameter(torch.ones(cfg.d_model)) if cfg.use_gamma else None
        self.gamma_in2 = nn.Parameter(torch.ones(cfg.d_model)) if cfg.use_gamma else None
        self.lam_0 = (
            nn.Parameter(torch.full((1,), 0.1 / self.scale_rms)) if cfg.use_x0_skip else None
        )
        self.attn = DMSphereAttention(
            cfg.d_model,
            cfg.n_heads,
            use_dm=cfg.use_dm,
            dm_rank=cfg.dm_rank,
            dm_beta_max=cfg.dm_beta_max,
            n_eff_layers=cfg.n_blocks_per_iter,
        )
        std_o = 0.02 / math.sqrt(2.0 * float(max(1, cfg.n_blocks_per_iter)))
        if cfg.mlp_type == "relu2":
            self.c_fc: nn.Linear | None = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.c_proj: _KleinLinear | None = _KleinLinear(
                nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
            )
            self.ff_gate: nn.Linear | None = None
            self.ff_up: nn.Linear | None = None
            self.ff_down: _KleinLinear | None = None
            nn.init.normal_(self.c_fc.weight, std=0.02)
            nn.init.normal_(self.c_proj.linear.weight, std=std_o)
        else:
            self.c_fc = None
            self.c_proj = None
            self.ff_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.ff_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.ff_down = _KleinLinear(nn.Linear(cfg.d_ff, cfg.d_model, bias=False))
            nn.init.normal_(self.ff_gate.weight, std=0.02)
            nn.init.normal_(self.ff_up.weight, std=0.02)
            nn.init.normal_(self.ff_down.linear.weight, std=std_o)

    def _inp(self, st: Tensor, lead: tuple[int, ...], g: Tensor | None) -> Tensor:
        x = (self.scale_rms * st).reshape(*lead, self.cfg.d_model)
        return x * g.to(x.dtype) if g is not None else x

    def _ffn(self, x: Tensor) -> Tensor:
        if self.c_fc is not None and self.c_proj is not None:
            return _project_klein_linear(self.c_proj, F.relu(self.c_fc(x)).square())
        assert self.ff_gate is not None and self.ff_up is not None and self.ff_down is not None
        return _project_klein_linear(self.ff_down, F.silu(self.ff_gate(x)) * self.ff_up(x))

    def _step(self, v_flat: Tensor, st: Tensor, dt: float, x0: Tensor | None) -> Tensor:
        v = v_flat.reshape(*st.shape)
        if self.lam_0 is not None and x0 is not None:
            v = v + self.lam_0.to(v.dtype) * x0.to(v.dtype)
        return gnomonic_klein_step(v, st, dt)

    def forward(self, st: Tensor, *, dt: float, x0: Tensor | None = None) -> Tensor:
        """Exécute un bloc `DMSphereAttention + MLP` en restant exactement sur `S^{d_s-1}`."""
        lead = (int(st.shape[0]), int(st.shape[1]))
        q = self._step(self.attn(self._inp(st, lead, self.gamma_in1)), st, dt, x0)
        return self._step(self._ffn(self._inp(q, lead, self.gamma_in2)), q, dt, x0)


class CausalSphereVCycle(nn.Module):
    """V-Cycle multi-échelle strictement causal (`j < floor(t/B)`) sur `S^{d_s-1}`."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_sphere: int,
        *,
        block_size: int = 4,
        use_x0_skip: bool = True,
        use_gamma: bool = True,
        n_eff_layers: int = 2,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0 or d_model % d_sphere != 0 or d_model % 4 != 0 or block_size < 1:
            raise ValueError(
                f"Config V-Cycle invalide : d={d_model}, h={n_heads}, ds={d_sphere}, B={block_size}"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_sphere = d_sphere
        self.n_spheres = d_model // d_sphere
        self.block_size = block_size
        self.scale_rms = math.sqrt(float(d_sphere))
        self.tau_max = 4.0 * math.sqrt(float(self.head_dim))

        # Restriction pondérée par sphère (`T -> M = ceil(T/B)`)
        self.w_res = nn.Linear(d_model, self.n_spheres, bias=False)
        # Opérateur partagé entre relaxation macro (`M x M`) et prolongation micro (`T x M`)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = _KleinLinear(nn.Linear(d_model, d_model, bias=False))
        self.raw_tau_m = nn.Parameter(torch.full((n_heads,), -math.log(3.0)))
        self.raw_tau_p = nn.Parameter(torch.full((n_heads,), -math.log(3.0)))
        self.gamma_in = nn.Parameter(torch.ones(d_model)) if use_gamma else None
        self.gamma_macro = nn.Parameter(torch.ones(d_model)) if use_gamma else None
        self.lam_0 = nn.Parameter(torch.full((1,), 0.1 / self.scale_rms)) if use_x0_skip else None

        for lin in (self.w_res, self.w_q, self.w_k, self.w_v):
            nn.init.normal_(lin.weight, std=0.5 / math.sqrt(float(d_model)))
        std_o = 0.02 / math.sqrt(2.0 * float(max(1, n_eff_layers)))
        nn.init.normal_(self.w_o.linear.weight, std=std_o)

    def _inp(self, st: Tensor, lead: tuple[int, ...], g: Tensor | None) -> Tensor:
        x = (self.scale_rms * st).reshape(*lead, self.d_model)
        return x * g.to(x.dtype) if g is not None else x

    def _split(self, x: Tensor) -> Tensor:
        return x.view(int(x.shape[0]), int(x.shape[1]), self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, st: Tensor, *, dt: float, x0: Tensor | None = None) -> Tensor:
        """Restriction `T->M`, relaxation causale `j<c`, prolongation `j<floor(t/B)` sur `S^{d_s-1}`."""
        bsz, seq_len, n_s, d_s = st.shape
        blk = self.block_size
        n_macro = math.ceil(seq_len / blk)
        pad_len = n_macro * blk - seq_len
        st_pad = F.pad(st, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else st
        st_blk = st_pad.view(bsz, n_macro, blk, n_s, d_s)

        # 1) Restriction sur S^{d_s-1} : moyenne sphérique extrinsèque pondérée par saillance
        x_blk = (self.scale_rms * st_blk).reshape(bsz, n_macro, blk, self.d_model)
        w_r = F.softmax(self.w_res(x_blk).float(), dim=2)
        macro_st = F.normalize(
            (w_r.unsqueeze(-1) * st_blk.float()).sum(dim=2), p=2.0, dim=-1, eps=1e-5
        ).to(st.dtype)

        # 2) Relaxation macro strictement passée (`j < c`) sur M x M
        xm = self._inp(macro_st, (bsz, n_macro), self.gamma_macro)
        mq_hat = F.normalize(self._split(self.w_q(xm)).float(), p=2.0, dim=-1, eps=1e-5)
        mk_hat = F.normalize(self._split(self.w_k(xm)).float(), p=2.0, dim=-1, eps=1e-5)
        mv = self._split(self.w_v(xm))
        m_idx = torch.arange(n_macro, device=st.device)
        macro_mask = m_idx[:, None] > m_idx[None, :]
        ym = _strictly_past_sphere_attn(
            mq_hat, mk_hat, mv, macro_mask, _tau_from_raw(self.raw_tau_m, self.tau_max)
        )
        vm = _project_klein_linear(
            self.w_o, ym.transpose(1, 2).contiguous().view(bsz, n_macro, self.d_model)
        ).reshape(bsz, n_macro, n_s, d_s)
        macro_rel = gnomonic_klein_step(vm, macro_st, dt)

        # 3) Prolongation strictement causale (`j < floor(t / B)`) vers chaque token micro t
        xt = self._inp(st, (bsz, seq_len), self.gamma_in)
        xmr = self._inp(macro_rel, (bsz, n_macro), self.gamma_macro)
        pq_hat = F.normalize(self._split(self.w_q(xt)).float(), p=2.0, dim=-1, eps=1e-5)
        pk_hat = F.normalize(self._split(self.w_k(xmr)).float(), p=2.0, dim=-1, eps=1e-5)
        pv = self._split(self.w_v(xmr))
        blk_idx = torch.arange(seq_len, device=st.device) // blk
        prolong_mask = blk_idx[:, None] > m_idx[None, :]
        yp = _strictly_past_sphere_attn(
            pq_hat, pk_hat, pv, prolong_mask, _tau_from_raw(self.raw_tau_p, self.tau_max)
        )
        vp = _project_klein_linear(
            self.w_o, yp.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        ).reshape(bsz, seq_len, n_s, d_s)
        if self.lam_0 is not None and x0 is not None:
            vp = vp + self.lam_0.to(vp.dtype) * x0.to(vp.dtype)
        return gnomonic_klein_step(vp, st, dt)


class _SphericalFPLMBase(nn.Module):
    """Socle commun `forward_equilibrium` / `forward_adaptive` pour les variantes sphériques."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        d_sphere: int,
        dt_step: float,
        *,
        use_gamma: bool,
        tie_weights: bool,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_sphere = d_sphere
        self.n_spheres = d_model // d_sphere
        self.dt_step = dt_step
        self.scale_rms = math.sqrt(float(d_sphere))
        self.emb = nn.Embedding(vocab_size, d_model)
        self.gamma_f = nn.Parameter(torch.ones(d_model)) if use_gamma else None
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        if tie_weights:
            self.head.weight = self.emb.weight
        else:
            nn.init.normal_(self.head.weight, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _init_state(self, ids: Tensor) -> Tensor:
        return normalize_spheres(self.emb(ids).float(), self.n_spheres, self.d_sphere)

    def _init_embeds(self, inputs_embeds: Tensor) -> Tensor:
        return normalize_spheres(inputs_embeds.float(), self.n_spheres, self.d_sphere)

    def _iter_blocks(self, st: Tensor, x0: Tensor, sdt: float) -> Tensor:
        raise NotImplementedError

    def _readout_logits(self, st: Tensor) -> Tensor:
        h = (self.scale_rms * st).reshape(int(st.shape[0]), int(st.shape[1]), self.d_model)
        if self.gamma_f is not None:
            h = h * self.gamma_f.to(h.dtype)
        logits: Tensor = self.head(h)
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
        self,
        input_ids: Tensor | None = None,
        *,
        k_iters: int,
        grad_iters: int = 2,
        dt: float | None = None,
        return_trace: bool = False,
        inputs_embeds: Tensor | None = None,
    ) -> EquilibriumOutput:
        """Itère `k_iters` fois avec rétropropagation tronquée sur `grad_iters` pas."""
        sdt = self.dt_step if dt is None else float(dt)
        init_fn, ref = self._resolve_init(input_ids, inputs_embeds)
        return _run_equilibrium(
            init_fn,
            lambda st, x0: self._iter_blocks(st, x0, sdt),
            self._vel_sq,
            self._readout_logits,
            max_sphere_norm_drift,
            k_iters,
            grad_iters,
            return_trace,
            ref.device,
        )

    @torch.no_grad()
    def forward_adaptive(
        self,
        input_ids: Tensor | None = None,
        *,
        k_min: int = 2,
        k_max: int = 32,
        eps_halt: float = 0.04,
        dt: float | None = None,
        query_pos: Tensor | int | None = None,
        inputs_embeds: Tensor | None = None,
    ) -> AdaptiveOutput:
        """Arrêt adaptatif sans paramètre appris sur vitesse géodésique (masque statique)."""
        sdt = self.dt_step if dt is None else float(dt)
        init_fn, ref = self._resolve_init(input_ids, inputs_embeds)
        return _run_adaptive(
            init_fn,
            lambda st, x0: self._iter_blocks(st, x0, sdt),
            lambda nxt, prev: self._vel_sq(nxt, prev).sqrt(),
            self._readout_logits,
            max_sphere_norm_drift,
            int(ref.shape[0]),
            k_min,
            k_max,
            eps_halt,
            query_pos,
            ref.device,
        )

    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        k_iters: int = 4,
        inputs_embeds: Tensor | None = None,
    ) -> Tensor:
        return self.forward_equilibrium(
            input_ids, k_iters=k_iters, grad_iters=k_iters, inputs_embeds=inputs_embeds
        ).logits


class SphereDMLoopedLM(_SphericalFPLMBase):
    """Modèle bouclé remplaçant `Householder-WY` par `DMSphereAttention` sur `S^{d_s-1}`."""

    def __init__(self, cfg: DMSphereConfig) -> None:
        if cfg.n_blocks_per_iter < 1:
            raise ValueError(f"n_blocks_per_iter doit être >= 1 (reçu {cfg.n_blocks_per_iter})")
        super().__init__(
            cfg.vocab_size,
            cfg.d_model,
            cfg.d_sphere,
            cfg.dt_step,
            use_gamma=cfg.use_gamma,
            tie_weights=cfg.tie_weights,
        )
        self.cfg = cfg
        self.blocks = nn.ModuleList([SphereDMBlock(cfg) for _ in range(cfg.n_blocks_per_iter)])

    def _iter_blocks(self, st: Tensor, x0: Tensor, sdt: float) -> Tensor:
        for blk in self.blocks:
            assert isinstance(blk, SphereDMBlock)
            st = blk(st, dt=sdt, x0=x0)
        return st.float()


class VCycleUnifiedFPLM(_SphericalFPLMBase):
    """Modèle bouclé `UnifiedODBlock` (`WY`) intercalé avec `CausalSphereVCycle`."""

    def __init__(self, cfg: VCycleFPConfig) -> None:
        if cfg.n_blocks_per_iter < 1:
            raise ValueError(f"n_blocks_per_iter doit être >= 1 (reçu {cfg.n_blocks_per_iter})")
        super().__init__(
            cfg.vocab_size,
            cfg.d_model,
            cfg.d_sphere,
            cfg.dt_step,
            use_gamma=cfg.use_gamma,
            tie_weights=cfg.tie_weights,
        )
        self.cfg = cfg
        self.u_cfg = cfg.to_unified_config()
        self.blocks = nn.ModuleList(
            [UnifiedODBlock(self.u_cfg) for _ in range(cfg.n_blocks_per_iter)]
        )
        for blk in self.blocks:
            assert isinstance(blk, UnifiedODBlock)
            if blk.lam_0 is not None:
                with torch.no_grad():
                    blk.lam_0.fill_(0.1 / blk.scale_rms)
        self.vcycle = CausalSphereVCycle(
            cfg.d_model,
            cfg.n_heads,
            cfg.d_sphere,
            block_size=cfg.block_size,
            use_x0_skip=cfg.use_x0_skip,
            use_gamma=cfg.use_gamma,
            n_eff_layers=cfg.n_blocks_per_iter + 1,
        )

    def _iter_blocks(self, st: Tensor, x0: Tensor, sdt: float) -> Tensor:
        mid = len(self.blocks) // 2
        for idx, blk in enumerate(self.blocks):
            st, _ = blk(st, dt=sdt, x0=x0)
            if idx == mid - 1:
                st = self.vcycle(st, dt=sdt, x0=x0)
        if mid == 0:
            st = self.vcycle(st, dt=sdt, x0=x0)
        return st.float()
