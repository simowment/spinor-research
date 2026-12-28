"""Primitive unifiée `TTT-vMF` : mémoire associative non-linéaire continue `O(1)` sur `(S^{d_h-1})^H`.

Implémente exactement la spécification issue de `reviews/global_arch_neon_synthesis.md` :
  - Zéro `RMSNorm`/`y_norm`, zéro `project_klein` par blocs de 4, zéro `gamma` vectoriel,
    zéro `RoPE`, 100 % `SO(d_h)`-équivariant.
  - État strictement `O(1)` en `T` par tête : `K_t in (S^{d_h-1})^M`, `V_t in R^{M x d_h}`,
    `c_t in R_{>=0}^M` (`M` prototypes continus, `V_0 = 0`, `c_0 = 0`).
  - Mise à jour causale différentiable (zéro éviction discrète, zéro `if/else`) :
      1. Routage d'écriture & MAJ riemannienne vMF-EM sur `K_t`.
      2. Occupation `c_t` & MAJ exacte LMS/Householder dans `Delta^{M-1}` sur `V_t`.
      3. Lecture exponentielle `NoRoPE + tau_h` sur slots actifs + saturation `y / sqrt(||y||^2 + eps^2)`.
  - Bloc sphérique pur `TTTVMFBlock` avec flot géodésique exact `exp_sphere_step` et
    `SwiGLU` saturé `SO(d_s)`-équivariant, et tronc `TTTVMFLoopedLM` compatible `WrappedCLRS`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from oracle.sphere_vcycle_dm import _SphericalFPLMBase, _tau_from_raw
from torch import Tensor, nn


@dataclass(frozen=True)
class TTTVMFState:
    """État récurrent `O(1)` en `T` d'une couche `TTTVMFLayer` (tenseurs contigus FP32)."""

    keys: Tensor  # [B, H, M, d_h], norme L2 == 1
    values: Tensor  # [B, H, M, d_h]
    counts: Tensor  # [B, H, M], >= 0


@dataclass(frozen=True)
class TTTVMFConfig:
    """Configuration du modèle bouclé sphérique pur `TTTVMFLoopedLM` (`d_s == d_h`)."""

    vocab_size: int = 8
    d_model: int = 96
    n_blocks_per_iter: int = 2
    n_heads: int = 3
    d_ff: int = 248
    n_slots: int = 64
    eps_sat: float = 0.25
    alpha_bias: float = -6.0
    lam_fp: float = 0.05
    lam_0_init: float = 0.03
    use_x0_skip: bool = True
    tie_weights: bool = False

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def d_sphere(self) -> int:
        return self.head_dim


def exp_sphere_step(x: Tensor, v_tan: Tensor) -> Tensor:
    """Flot géodésique `SO(d_s)`-équivariant exact en FP32 sur `S^{d_s-1}` (`theta = tanh(||v_perp||)`)."""
    xf = x.float()
    vf = v_tan.float()
    v_perp = vf - (vf * xf).sum(dim=-1, keepdim=True) * xf
    r_sq = (v_perp * v_perp).sum(dim=-1, keepdim=True)
    r_safe = torch.sqrt(r_sq + 1e-12)
    theta = torch.tanh(r_safe)
    nxt = torch.cos(theta) * xf + (torch.sin(theta) / r_safe) * v_perp
    return F.normalize(nxt, p=2.0, dim=-1, eps=1e-12)


def _init_spread_prototypes(n_heads: int, n_slots: int, head_dim: int) -> Tensor:
    """Initialise `M` prototypes bien étalés quasi-orthogonaux sur `S^{d_h-1}` par tête."""
    out = torch.empty((n_heads, n_slots, head_dim), dtype=torch.float32)
    for h in range(n_heads):
        if n_slots <= head_dim:
            mat = torch.randn((head_dim, head_dim), dtype=torch.float32)
            q_mat, _ = torch.linalg.qr(mat)
            out[h] = q_mat[:n_slots]
        else:
            full_blocks: list[Tensor] = []
            rem = n_slots
            while rem > 0:
                take = min(rem, head_dim)
                mat = torch.randn((head_dim, head_dim), dtype=torch.float32)
                q_mat, _ = torch.linalg.qr(mat)
                full_blocks.append(q_mat[:take])
                rem -= take
            out[h] = torch.cat(full_blocks, dim=0)
    return F.normalize(out, p=2.0, dim=-1, eps=1e-6)


def _ttt_vmf_step_tensors(
    q_t: Tensor,
    k_t: Tensor,
    v_t: Tensor,
    alpha_t: Tensor,
    beta_t: Tensor,
    eta_k_t: Tensor,
    k_prev: Tensor,
    v_prev: Tensor,
    c_prev: Tensor,
    k0: Tensor,
    tau: Tensor,
    eps_sat: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Noyau tenseur pur d'un pas causal `TTT-vMF` en FP32 (compilable `torch.compile`).

    Intègre les correctifs H1/H2/M3 : stop-grad EM sur `p_minus`/`c_prev`/`log(c_cur)`
    (supprime l'explosion `O(tau^2)^T` pour `tau >= 16`) et décroissance `v_dec` avant LMS
    (garantit `|(1-a)(1-b)| < 1` et écriture exacte `p_t^T V_t == v_t` à `beta_t = 1`).
    """
    one_minus_a = 1.0 - alpha_t  # [B, H, 1]
    oma_4 = one_minus_a.unsqueeze(-1)  # [B, H, 1, 1]
    a_4 = alpha_t.unsqueeze(-1)

    # 1. Routage d'écriture net (2*tau, stop-grad EM H1) & MAJ vMF-EM convexe des clés
    sim_prev = (k_prev * k_t.unsqueeze(2)).sum(dim=-1)  # [B, H, M]
    logits_w = (2.0 * tau) * (sim_prev - 0.5 * torch.tanh(c_prev))
    p_minus = F.softmax(logits_w, dim=-1).detach()
    w_k = ((eta_k_t * p_minus) / (1.0 + c_prev.detach())).clamp(max=1.0).unsqueeze(-1)
    k_ema = (1.0 - w_k) * k_prev + w_k * k_t.unsqueeze(2)
    k_tilde = oma_4 * k_ema + a_4 * k0
    k_cur = F.normalize(k_tilde, p=2.0, dim=-1, eps=1e-6)

    # 2. Masse d'occupation & MAJ spectrale stable (H2) LMS/Householder des valeurs dans Delta^{M-1}
    sim_cur = (k_cur * k_t.unsqueeze(2)).sum(dim=-1)  # [B, H, M]
    p_cur = F.softmax(tau * sim_cur, dim=-1)
    c_cur = one_minus_a * c_prev + p_cur
    v_dec = oma_4 * v_prev
    v_pred = (p_cur.unsqueeze(-1) * v_dec).sum(dim=2)  # V_dec^T p_t : [B, H, d_h]
    err_v = v_pred - v_t
    p_sq = (p_cur * p_cur).sum(dim=-1, keepdim=True)  # [B, H, 1]
    gain_v = beta_t / (p_sq + 1e-6)  # [B, H, 1]
    v_cur = v_dec - (gain_v * p_cur).unsqueeze(-1) * err_v.unsqueeze(2)

    # 3. Lecture exponentielle NoRoPE + tau_h (clamp_min 1e-12 sans hijacking des slots vides)
    sim_q = (k_cur * q_t.unsqueeze(2)).sum(dim=-1)  # [B, H, M]
    a_read = F.softmax(tau * sim_q + torch.log(c_cur.detach().clamp_min(1e-12)), dim=-1)
    y_raw = (a_read.unsqueeze(-1) * v_cur).sum(dim=2)  # [B, H, d_h]
    y_norm_sq = (y_raw * y_raw).sum(dim=-1, keepdim=True)
    y_t = y_raw * torch.rsqrt(y_norm_sq + eps_sat * eps_sat)
    return y_t, k_cur, v_cur, c_cur


_COMPILED_STEP_CUDA = torch.compile(_ttt_vmf_step_tensors, fullgraph=True, mode="default")


def ttt_vmf_step(
    q_t: Tensor,
    k_t: Tensor,
    v_t: Tensor,
    alpha_t: Tensor,
    beta_t: Tensor,
    eta_k_t: Tensor,
    state: TTTVMFState,
    k0: Tensor,
    tau: Tensor,
    eps_sat: float,
) -> tuple[Tensor, TTTVMFState]:
    """Applique un pas causal exact `TTT-vMF` en FP32 (partagé entre `forward` et `step_decode`)."""
    y_t, k_cur, v_cur, c_cur = _ttt_vmf_step_tensors(
        q_t, k_t, v_t, alpha_t, beta_t, eta_k_t,
        state.keys, state.values, state.counts, k0, tau, eps_sat,
    )  # fmt: skip
    return y_t, TTTVMFState(keys=k_cur, values=v_cur, counts=c_cur)


class TTTVMFLayer(nn.Module):
    """Couche mémoire associative continue `TTT-vMF` `O(1)` en `T` (100 % `SO(d_h)`-équivariante)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        n_slots: int = 64,
        eps_sat: float = 0.25,
        alpha_bias: float = -6.0,
        n_eff_layers: int = 2,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0 or n_slots < 1 or eps_sat <= 0.0:
            raise ValueError(f"Config TTTVMFLayer invalide : d={d_model}, h={n_heads}, M={n_slots}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_slots = n_slots
        self.eps_sat = float(eps_sat)
        self.tau_max = 4.0 * math.sqrt(float(self.head_dim))

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.w_gates = nn.Linear(d_model, 3 * n_heads, bias=True)
        # raw_tau = 0.0 -> tau_init = 2 * sqrt(d_h) (16.0 à d_h=64) pour séparer M=64 prototypes
        self.raw_tau = nn.Parameter(torch.zeros((n_heads,)))
        self.k0_raw = nn.Parameter(_init_spread_prototypes(n_heads, n_slots, self.head_dim))

        for lin in (self.w_q, self.w_k, self.w_v):
            nn.init.normal_(lin.weight, std=0.5 / math.sqrt(float(d_model)))
        nn.init.normal_(self.w_o.weight, std=0.02 / math.sqrt(2.0 * float(max(1, n_eff_layers))))
        nn.init.normal_(self.w_gates.weight, std=0.02)
        with torch.no_grad():
            self.w_gates.bias.zero_()
            self.w_gates.bias[:n_heads].fill_(float(alpha_bias))

    def normalized_k0(self) -> Tensor:
        """Retourne les prototypes initiaux normalisés sur `(S^{d_h-1})^M` en `[1, H, M, d_h]`."""
        return F.normalize(self.k0_raw.float(), p=2.0, dim=-1, eps=1e-6).unsqueeze(0)

    def init_state(self, batch_size: int, device: torch.device) -> TTTVMFState:
        """Construit l'état initial `(K_0, 0, 0)` en FP32 contigu sur `device`."""
        k0 = self.normalized_k0().to(device=device, dtype=torch.float32)
        keys = k0.expand(batch_size, -1, -1, -1).contiguous()
        values = torch.zeros(
            (batch_size, self.n_heads, self.n_slots, self.head_dim),
            device=device,
            dtype=torch.float32,
        )
        counts = torch.zeros(
            (batch_size, self.n_heads, self.n_slots),
            device=device,
            dtype=torch.float32,
        )
        return TTTVMFState(keys=keys, values=values, counts=counts)

    def _project_inputs(
        self, x_in: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        bsz, seq_len, _ = x_in.shape
        h, hd = self.n_heads, self.head_dim
        # Mise en page contiguë [T, B, H, d_h] / [T, B, H, 1] pour éviter toute vue stridée par pas
        q = F.normalize(
            self.w_q(x_in).float().view(bsz, seq_len, h, hd).transpose(0, 1).contiguous(),
            p=2.0,
            dim=-1,
            eps=1e-6,
        )
        k = F.normalize(
            self.w_k(x_in).float().view(bsz, seq_len, h, hd).transpose(0, 1).contiguous(),
            p=2.0,
            dim=-1,
            eps=1e-6,
        )
        v = F.normalize(
            self.w_v(x_in).float().view(bsz, seq_len, h, hd).transpose(0, 1).contiguous(),
            p=2.0,
            dim=-1,
            eps=1e-6,
        )
        gates = self.w_gates(x_in).float().view(bsz, seq_len, 3, h).permute(1, 0, 3, 2).contiguous()
        alpha = torch.sigmoid(gates[..., 0:1])
        beta = 2.0 * torch.sigmoid(gates[..., 1:2])
        eta_k = torch.sigmoid(gates[..., 2:3])
        return q, k, v, alpha, beta, eta_k

    def forward_with_state(
        self, x_in: Tensor, state: TTTVMFState | None = None
    ) -> tuple[Tensor, TTTVMFState]:
        """Exécute la récurrence causale `TTT-vMF` sur `[B, T, d]` et retourne `(y, état_final)`."""
        bsz, seq_len, d = x_in.shape
        q, k, v, alpha, beta, eta_k = self._project_inputs(x_in)
        cur = self.init_state(bsz, x_in.device) if state is None else state
        k_cur, v_cur, c_cur = cur.keys, cur.values, cur.counts
        k0 = self.normalized_k0().to(device=x_in.device, dtype=torch.float32)
        tau = _tau_from_raw(self.raw_tau, self.tau_max).view(1, self.n_heads, 1)
        step_fn = _COMPILED_STEP_CUDA if x_in.is_cuda else _ttt_vmf_step_tensors
        ys: list[Tensor] = []
        with torch.autocast(device_type=x_in.device.type, enabled=False):
            for qt, kt, vt, at, bt, et in zip(
                q.unbind(0),
                k.unbind(0),
                v.unbind(0),
                alpha.unbind(0),
                beta.unbind(0),
                eta_k.unbind(0),
                strict=True,
            ):
                y_t, k_cur, v_cur, c_cur = step_fn(
                    qt, kt, vt, at, bt, et, k_cur, v_cur, c_cur, k0, tau, self.eps_sat
                )
                ys.append(y_t)
        y_stack = torch.stack(ys, dim=1).reshape(bsz, seq_len, d)
        out: Tensor = self.w_o(y_stack.to(self.w_o.weight.dtype))
        return out, TTTVMFState(keys=k_cur, values=v_cur, counts=c_cur)

    def step_decode(self, x_t: Tensor, state: TTTVMFState) -> tuple[Tensor, TTTVMFState]:
        """Exécute un unique pas incrémental `O(1)` (`x_t [B, d]` ou `[B, 1, d]`)."""
        is_2d = x_t.ndim == 2
        x_seq = x_t.unsqueeze(1) if is_2d else x_t
        if x_seq.shape[1] != 1:
            raise ValueError(f"step_decode attend T=1 (reçu {tuple(x_t.shape)})")
        out, nxt = self.forward_with_state(x_seq, state=state)
        return (out[:, 0, :] if is_2d else out), nxt

    def forward(self, x_in: Tensor) -> Tensor:
        """Applique `TTT-vMF` causalement sur `[B, T, d]` et retourne `[B, T, d]`."""
        out, _ = self.forward_with_state(x_in)
        return out


class TTTVMFBlock(nn.Module):
    """Bloc sphérique pur `TTTVMFLayer + SwiGLU saturé` sur `(S^{d_h-1})^H` (zéro `RMSNorm`)."""

    def __init__(self, cfg: TTTVMFConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0 or cfg.d_ff < 1:
            raise ValueError(f"Config TTTVMFBlock invalide : d={cfg.d_model}, h={cfg.n_heads}")
        self.cfg = cfg
        self.scale_rms = math.sqrt(float(cfg.d_sphere))
        self.lam_0 = (
            nn.Parameter(torch.full((1,), float(cfg.lam_0_init))) if cfg.use_x0_skip else None
        )
        self.mem = TTTVMFLayer(
            cfg.d_model,
            cfg.n_heads,
            n_slots=cfg.n_slots,
            eps_sat=cfg.eps_sat,
            alpha_bias=cfg.alpha_bias,
            n_eff_layers=cfg.n_blocks_per_iter,
        )
        std_o = 0.02 / math.sqrt(2.0 * float(max(1, cfg.n_blocks_per_iter)))
        self.ff_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.ff_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.ff_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        nn.init.normal_(self.ff_gate.weight, std=0.02)
        nn.init.normal_(self.ff_up.weight, std=0.02)
        nn.init.normal_(self.ff_down.weight, std=std_o)

    def _sphere_to_model(self, st: Tensor) -> Tensor:
        return (self.scale_rms * st.float()).reshape(
            int(st.shape[0]), int(st.shape[1]), self.cfg.d_model
        )

    def _add_anchor(self, v: Tensor, x0: Tensor | None) -> Tensor:
        if self.lam_0 is not None and x0 is not None:
            return v.float() + self.lam_0.float() * x0.float()
        return v.float()

    def forward(self, st: Tensor, *, x0: Tensor | None = None) -> Tensor:
        """Exécute un bloc `TTT-vMF + SwiGLU` par deux pas géodésiques exacts `exp_sphere_step`."""
        bsz, seq_len, n_s, d_s = st.shape
        x_in = self._sphere_to_model(st)
        v_mem = self.mem(x_in.to(self.mem.w_q.weight.dtype)).reshape(bsz, seq_len, n_s, d_s)
        q = exp_sphere_step(st, self._add_anchor(v_mem, x0))

        x_q = self._sphere_to_model(q).to(self.ff_gate.weight.dtype)
        h_ff = F.silu(self.ff_gate(x_q)) * self.ff_up(x_q)
        v_ff = self.ff_down(h_ff).float().reshape(bsz, seq_len, n_s, d_s)
        v_ff_sat = v_ff * torch.rsqrt((v_ff * v_ff).sum(dim=-1, keepdim=True) + 1.0)
        return exp_sphere_step(q, self._add_anchor(v_ff_sat, x0))


class TTTVMFLoopedLM(_SphericalFPLMBase):
    """Tronc bouclé sphérique pur `TTT-vMF` avec `1` scalaire isotrope `tau_out` par sphère."""

    def __init__(self, cfg: TTTVMFConfig) -> None:
        if cfg.n_blocks_per_iter < 1:
            raise ValueError(f"n_blocks_per_iter doit être >= 1 (reçu {cfg.n_blocks_per_iter})")
        super().__init__(
            cfg.vocab_size,
            cfg.d_model,
            cfg.d_sphere,
            dt_step=1.0,
            use_gamma=False,
            tie_weights=cfg.tie_weights,
        )
        self.cfg = cfg
        self.tau_out_max = 4.0 * math.sqrt(float(cfg.d_sphere))
        self.raw_tau_out = nn.Parameter(torch.full((self.n_spheres,), -math.log(3.0)))
        self.blocks = nn.ModuleList([TTTVMFBlock(cfg) for _ in range(cfg.n_blocks_per_iter)])

    def _iter_blocks(self, st: Tensor, x0: Tensor, sdt: float) -> Tensor:
        del sdt
        for blk in self.blocks:
            assert isinstance(blk, TTTVMFBlock)
            st = blk(st, x0=x0)
        return st.float()

    def _readout_logits(self, st: Tensor) -> Tensor:
        tau_out = _tau_from_raw(self.raw_tau_out, self.tau_out_max)
        h = (st.float() * tau_out.view(1, 1, self.n_spheres, 1)).reshape(
            int(st.shape[0]), int(st.shape[1]), self.cfg.d_model
        )
        logits: Tensor = self.head(h.to(self.head.weight.dtype))
        return logits
