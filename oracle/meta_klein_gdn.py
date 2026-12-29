"""Cœur souverain `Meta-Klein-GDN` : horloge émergente par idées latentes & Énergie Libre.

Implémente la spécification normative `reviews/meta_klein_gdn_neon_audit.md` (§1–§5.3)
au-dessus des primitives sphériques `(S^{d_s-1})^H` de `oracle/klein_gdn.py` :
  - Routeur causal par token `CausalIdeaRouter` lisant `h_hat_enc.detach()` avec baseline
    micro par token `b_hat` non biaisée (zéro reward hacking).
  - Pile Macro en mode **Read-Before-Write (RBW)** exact sur `cu_seqlens` varlen avec
    Dummy Tail Bucket (`@torch.compiler.disable` autour du packing + `fla`), garantissant
    zéro double-comptage local (`d(Delta m_j) / d(c_k) == 0` pour tout `j <= k`).
  - Diffusion ZOH sphérique `exp_sphere(st_enc, delta_m_broadcast)` sans `log_sphere`
    sur le saut Macro (`C^inf` partout, zéro singularité).
  - Initialisation neutre multi-échelle (`b_beta = 0.0`, `b_alpha` micro `[-1.5, -5.0]`,
    `b_alpha` macro `[-2.0, -8.0]`, tête la plus lente `omega[H-1] = 0.0` DC exacte).
  - Boucle à point fixe `forward_equilibrium` / `forward_adaptive` (`CLRS`) et décodage
    co-mobile `O(1)` exact `step_decode` (`0 FLOP` Macro quand `z_t = 0`).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Literal, overload

import torch
import torch.nn.functional as F
from oracle.klein_gdn import (
    FLA_AVAILABLE,
    AdaptiveOutput,
    EquilibriumOutput,
    KleinGDNBlock,
    KleinGDNConfig,
    KleinGDNLayer,
    KleinGDNState,
    _rotate_state_right,
    _rotate_vec_partial,
    _tau_out_from_raw,
    _work_dtype,
    exp_sphere,
    klein_gdn_chunk_wy_ref,
    max_sphere_norm_drift,
    normalize_spheres,
)
from oracle.macro_first_v3 import (
    K_EXPLORE_V3,
    R_MAX_V3,
    MultiHorizonJEPAHead,
    SphericalOperatorBank,
    exp_sphere_cinf,
    log_sphere_cinf,
)
from torch import Tensor, nn

try:
    from fla.ops.gated_delta_rule import (  # type: ignore[import-not-found]
        chunk_gated_delta_rule as _fla_chunk_gated_delta_rule,
    )
except ImportError:
    _fla_chunk_gated_delta_rule = None


# ============================================================================
# 1. Configuration & Structures d'état / auxiliaires
# ============================================================================
@dataclass(frozen=True)
class MetaKleinGDNConfig:
    """Configuration complète de `Meta-Klein-GDN` (Prose 35.5M & CLRS 2.55M)."""

    vocab_size: int = 8192
    tie_weights: bool = False
    d_model: int = 512
    n_heads: int = 8
    l_enc: int = 2
    l_macro: int = 6
    l_dec: int = 2
    d_key_micro: int = 64
    d_key_macro: int = 128
    d_ff_micro: int = 640
    d_ff_macro: int = 1248
    g_ff: int = 32
    rot_frac: float = 0.5
    tau_init: float = 1.0
    lam_0_init: float = 0.05
    use_x0_skip: bool = True
    use_fla: bool = True
    chunk_size: int = 64
    lambda_c: float = 0.04
    tau: float = 0.012
    lambda_warmup_frac: float = 0.05
    use_macro_jepa: bool = False
    use_looped_macro_v3: bool = False
    r_max_v3: int = R_MAX_V3
    k_explore_v3: int = K_EXPLORE_V3
    buckets: tuple[int, ...] = (
        64,
        128,
        256,
        512,
        1024,
        2048,
        4096,
        6144,
        8192,
        12288,
        16384,
        24576,
        32768,
        49152,
        65536,
    )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def d_sphere(self) -> int:
        return self.head_dim

    @property
    def k_train(self) -> int:
        return 1

    @classmethod
    def prose_35m(cls, vocab_size: int = 8192, use_fla: bool = True) -> MetaKleinGDNConfig:
        """Preset iso-paramètres `35.48M` (`-0.11 %` vs `A0_modded_gpt_sota`) pour Prose 4K."""
        return cls(
            vocab_size=vocab_size,
            tie_weights=False,
            d_model=512,
            n_heads=8,
            l_enc=2,
            l_macro=6,
            l_dec=2,
            d_key_micro=64,
            d_key_macro=128,
            d_ff_micro=640,
            d_ff_macro=1248,
            use_fla=use_fla,
        )

    @classmethod
    def prose_35m_v2(cls, vocab_size: int = 8192, use_fla: bool = True) -> MetaKleinGDNConfig:
        """Preset `Meta-Klein-GDN v2` (`35.45M`, iso-paramètres `<= 0.5 %` vs `A0_modded_gpt_sota`) avec JEPA Macro."""
        return cls(
            vocab_size=vocab_size,
            tie_weights=False,
            d_model=512,
            n_heads=8,
            l_enc=2,
            l_macro=6,
            l_dec=2,
            d_key_micro=64,
            d_key_macro=128,
            d_ff_micro=640,
            d_ff_macro=1216,
            use_fla=use_fla,
            use_macro_jepa=True,
        )

    @classmethod
    def prose_35m_v3(cls, vocab_size: int = 8192, use_fla: bool = True) -> MetaKleinGDNConfig:
        """Preset `Meta-Klein-GDN v3` (`35.38M`, iso-paramètres `<= 0.5 %` vs `A0_modded_gpt_sota`) avec JEPA multi-horizon."""
        return cls(
            vocab_size=vocab_size,
            tie_weights=False,
            d_model=512,
            n_heads=8,
            l_enc=2,
            l_macro=6,
            l_dec=2,
            d_key_micro=64,
            d_key_macro=128,
            d_ff_micro=640,
            d_ff_macro=1152,
            use_fla=use_fla,
            use_macro_jepa=False,
            use_looped_macro_v3=True,
            r_max_v3=R_MAX_V3,
            k_explore_v3=K_EXPLORE_V3,
        )

    @classmethod
    def clrs_2m5(cls, vocab_size: int = 128, use_fla: bool = True) -> MetaKleinGDNConfig:
        """Preset `2.56M` (`K=128, V=64`) pour raisonnement algorithmique `CLRS N=36`."""
        return cls(
            vocab_size=vocab_size,
            tie_weights=False,
            d_model=256,
            n_heads=4,
            l_enc=1,
            l_macro=3,
            l_dec=1,
            d_key_micro=64,
            d_key_macro=128,
            d_ff_micro=224,
            d_ff_macro=256,
            use_fla=use_fla,
        )


@dataclass(frozen=True)
class MetaRouterAux:
    """Sorties auxiliaires causales du routeur pour le calcul bicanal de l'énergie libre."""

    p_t: Tensor  # [B, T]
    log_p: Tensor  # [B, T]
    log_1mp: Tensor  # [B, T]
    z_t: Tensor  # [B, T]
    b_hat: Tensor  # [B, T]


@dataclass(frozen=True)
class MetaDecodeState:
    """État incrémental `O(1)` co-mobile exact pour `MetaKleinGDNLM.step_decode`."""

    enc_states: list[KleinGDNState]
    macro_states: list[KleinGDNState]
    dec_states: list[KleinGDNState]
    prev_h_enc: Tensor  # [B, d_model]
    last_delta_m: Tensor  # [B, H, d_s]
    router_phase: Tensor  # [B]
    macro_steps_total: int = 0
    tokens_total: int = 0
    last_st_macro: Tensor | None = None  # [B, H, d_s]
    last_z_t: Tensor | None = None  # [B] bool


@dataclass(frozen=True)
class LoopedDecodeStateV3:
    """État incrémental `O(1)` co-mobile exact à `r_eff` boucles RBW pour `Meta-Klein-GDN v3`."""

    enc_states: list[KleinGDNState]
    macro_states_by_r: list[list[KleinGDNState]]
    dec_states: list[KleinGDNState]
    prev_h_enc: Tensor  # [B, d_model]
    last_delta_m: Tensor  # [B, H, d_s]
    last_st_macro: Tensor  # [B, H, d_s]
    last_kappa: Tensor  # [B, H]
    last_z_t: Tensor  # [B] bool
    router_phase: Tensor  # [B]
    r_eff: int
    macro_steps_total: int = 0
    tokens_total: int = 0
    last_st_macro_raw: Tensor | None = None  # [B, H, d_s] pré-operator_bank


@dataclass(frozen=True)
class _MacroPackResult:
    """Résultat interne du passage Macro RBW varlen (utilisé par `forward` et boucles FP)."""

    st_macro_real: Tensor  # [1, M_real, H, d_s]
    u_k: Tensor  # [1, M_real, H, d_s]
    s_macro: list[Tensor] | None
    pos_real: Tensor  # [M_real]
    batch_idx: Tensor  # [M_real]
    k_max: int


# ============================================================================
# 2. Noyaux varlen Read-Before-Write (`_rbw_gdn_varlen_torch` & `fla`)
# ============================================================================
def _choose_bucket(m_real: int, buckets: tuple[int, ...]) -> int:
    """Choisit le plus petit palier `M_pad` dans `buckets` (ou multiple supérieur de 64)."""
    for b in sorted(buckets):
        if m_real <= b:
            return int(b)
    return ((m_real + 63) // 64) * 64


def _rbw_gdn_varlen_torch(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    cu_seqlens: Tensor,
    *,
    n_active: int | None = None,
    output_final_state: bool = True,
) -> tuple[Tensor, Tensor | None]:
    """Récurrence exacte Read-Before-Write (RBW) varlen via bloc-UT `WY` sur `cu_seqlens`.

    Formes : `q, k [1, M_pad, H, K]`, `v [1, M_pad, H, V]`, `beta, g [1, M_pad, H]`,
    `cu_seqlens [N_seqs + 1]`. Retourne `(y [1, M_pad, H, V], s_final [n_active, H, V, K] | None)`.
    """
    if int(q.shape[0]) != 1:
        raise ValueError(f"_rbw_gdn_varlen_torch exige B=1 (reçu {tuple(q.shape)})")
    m_pad = int(q.shape[1])
    n_heads = int(q.shape[2])
    d_k = int(q.shape[3])
    d_v = int(v.shape[3])
    n_seqs_total = int(cu_seqlens.numel()) - 1
    n_act = n_seqs_total if n_active is None else int(n_active)
    wd = _work_dtype(q)
    cu_l = cu_seqlens.to(device=q.device, dtype=torch.long)

    if n_act == 0:
        y_zero = torch.zeros((1, m_pad, n_heads, d_v), device=q.device, dtype=q.dtype)
        s_zero = (
            torch.zeros((0, n_heads, d_v, d_k), device=q.device, dtype=wd)
            if output_final_state
            else None
        )
        return y_zero, s_zero

    lengths = cu_l[1 : n_act + 1] - cu_l[:n_act]
    if bool((lengths <= 0).any().item()):
        raise ValueError("Séquence de longueur nulle interdite dans cu_seqlens")

    m_real = int(cu_l[n_act].item())
    k_max = int(lengths.max().item())

    # Décalage à droite de 1 avec zéro aux débuts de séquences (RBW exact)
    seq_starts = cu_l[:n_act]
    keep_mask = torch.ones((1, m_pad, 1), device=q.device, dtype=torch.bool)
    keep_mask[:, seq_starts, :] = False
    k_s = torch.where(keep_mask.unsqueeze(-1), torch.roll(k, 1, dims=1), 0.0)
    v_s = torch.where(keep_mask.unsqueeze(-1), torch.roll(v, 1, dims=1), 0.0)
    beta_s = torch.where(keep_mask, torch.roll(beta, 1, dims=1), 0.0)
    g_s = torch.where(keep_mask, torch.roll(g, 1, dims=1), 0.0)

    seq_ids = torch.arange(n_act, device=q.device, dtype=torch.long)
    batch_idx = torch.repeat_interleave(seq_ids, lengths)
    pos_real = torch.arange(m_real, device=q.device, dtype=torch.long) - cu_l[batch_idx]
    flat_idx = batch_idx * k_max + pos_real

    n_slots = n_act * k_max
    q_b = (
        torch.zeros((n_slots, n_heads, d_k), device=q.device, dtype=wd)
        .index_copy(0, flat_idx, q[0, :m_real].to(wd))
        .view(n_act, k_max, n_heads, d_k)
    )
    ks_b = (
        torch.zeros((n_slots, n_heads, d_k), device=q.device, dtype=wd)
        .index_copy(0, flat_idx, k_s[0, :m_real].to(wd))
        .view(n_act, k_max, n_heads, d_k)
    )
    vs_b = (
        torch.zeros((n_slots, n_heads, d_v), device=q.device, dtype=wd)
        .index_copy(0, flat_idx, v_s[0, :m_real].to(wd))
        .view(n_act, k_max, n_heads, d_v)
    )
    bs_b = (
        torch.zeros((n_slots, n_heads), device=q.device, dtype=wd)
        .index_copy(0, flat_idx, beta_s[0, :m_real].to(wd))
        .view(n_act, k_max, n_heads)
    )
    gs_b = (
        torch.zeros((n_slots, n_heads), device=q.device, dtype=wd)
        .index_copy(0, flat_idx, g_s[0, :m_real].to(wd))
        .view(n_act, k_max, n_heads)
    )

    y_b, s_before_last = klein_gdn_chunk_wy_ref(
        q_b, ks_b, vs_b, bs_b, gs_b, chunk_size=64, output_final_state=output_final_state
    )
    y_real = y_b.reshape(n_slots, n_heads, d_v).index_select(0, flat_idx)
    if m_real < m_pad:
        y_all = torch.cat(
            (y_real, torch.zeros((m_pad - m_real, n_heads, d_v), device=q.device, dtype=wd)),
            dim=0,
        ).unsqueeze(0)
    else:
        y_all = y_real.unsqueeze(0)

    if not output_final_state:
        return y_all.to(q.dtype), None
    assert s_before_last is not None
    last_idx = cu_l[1 : n_act + 1] - 1
    k_l = k[0, last_idx].to(wd)
    v_l = v[0, last_idx].to(wd)
    b_l = beta[0, last_idx].to(wd)
    a_l = torch.exp(g[0, last_idx].to(wd))
    s_prev = a_l[..., None, None] * s_before_last.to(wd)
    pred = torch.einsum("nhvk,nhk->nhv", s_prev, k_l)
    s_final = s_prev + b_l[..., None, None] * torch.einsum("nhv,nhk->nhvk", v_l - pred, k_l)
    return y_all.to(q.dtype), s_final


@torch.compiler.disable  # type: ignore[untyped-decorator]
def _apply_rbw_gdn_varlen_fla(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    cu_seqlens: Tensor,
    *,
    n_active: int,
    output_final_state: bool = True,
) -> tuple[Tensor, Tensor | None]:
    """Implémentation exacte RBW varlen via décalage à droite + `fla.chunk_gated_delta_rule`."""
    assert _fla_chunk_gated_delta_rule is not None
    m_pad = int(q.shape[1])
    wd = _work_dtype(q)
    cu_l = cu_seqlens.to(device=q.device, dtype=torch.long)
    seq_starts = cu_l[:-1]
    keep_mask = torch.ones((1, m_pad, 1), device=q.device, dtype=torch.bool)
    keep_mask[:, seq_starts, :] = False

    k_s = torch.where(keep_mask.unsqueeze(-1), torch.roll(k, 1, dims=1), 0.0)
    v_s = torch.where(keep_mask.unsqueeze(-1), torch.roll(v, 1, dims=1), 0.0)
    beta_s = torch.where(keep_mask, torch.roll(beta, 1, dims=1), 0.0)
    g_s = torch.where(keep_mask, torch.roll(g, 1, dims=1), 0.0)

    out_t, final_h = _fla_chunk_gated_delta_rule(
        q=q.to(torch.bfloat16).contiguous(),
        k=k_s.to(torch.bfloat16).contiguous(),
        v=v_s.to(torch.bfloat16).contiguous(),
        g=g_s.to(torch.float32).contiguous(),
        beta=beta_s.to(torch.float32).contiguous(),
        scale=1.0,
        initial_state=None,
        output_final_state=output_final_state,
        cu_seqlens=cu_l,
        use_qk_l2norm_in_kernel=False,
    )
    assert isinstance(out_t, Tensor)
    if not output_final_state:
        return out_t.to(q.dtype), None

    assert isinstance(final_h, Tensor)
    s_act = final_h[:n_active].transpose(-1, -2).to(wd)  # [n_active, H, V, K]
    if n_active == 0:
        d_v, d_k = int(v.shape[-1]), int(k.shape[-1])
        return out_t.to(q.dtype), torch.zeros(
            (0, int(q.shape[2]), d_v, d_k), device=q.device, dtype=wd
        )

    last_idx = cu_l[1 : n_active + 1] - 1
    k_l = k[0, last_idx].to(wd)
    v_l = v[0, last_idx].to(wd)
    b_l = beta[0, last_idx].to(wd)
    a_l = torch.exp(g[0, last_idx].to(wd))
    s_prev = a_l[..., None, None] * s_act
    pred = torch.einsum("nhvk,nhk->nhv", s_prev, k_l)
    s_final = s_prev + b_l[..., None, None] * torch.einsum("nhv,nhk->nhvk", v_l - pred, k_l)
    return out_t.to(q.dtype), s_final


def rbw_gdn_varlen_scan(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    cu_seqlens: Tensor,
    *,
    n_active: int,
    use_fla: bool = True,
    output_final_state: bool = True,
) -> tuple[Tensor, Tensor | None]:
    """Point d'entrée unifié RBW varlen : `fla` CUDA sinon référence exacte PyTorch."""
    if use_fla and FLA_AVAILABLE and q.is_cuda and q.dtype != torch.float64:
        res_fla: tuple[Tensor, Tensor | None] = _apply_rbw_gdn_varlen_fla(
            q, k, v, beta, g, cu_seqlens, n_active=n_active, output_final_state=output_final_state
        )
        return res_fla
    return _rbw_gdn_varlen_torch(
        q, k, v, beta, g, cu_seqlens, n_active=n_active, output_final_state=output_final_state
    )


# ============================================================================
# 3. Initialisations neutres & Routeur causal
# ============================================================================
def _init_meta_micro_gates(blk: KleinGDNBlock) -> None:
    """Initialise les portes Micro (`b_alpha in [-1.5, -5.0]`, `b_beta = 0.0`)."""
    h = blk.mem.n_heads
    with torch.no_grad():
        blk.mem.w_gates.bias[:h].copy_(torch.linspace(-1.5, -5.0, h, dtype=torch.float32))
        blk.mem.w_gates.bias[h : 2 * h].zero_()


def _init_meta_macro_gates_and_omega(layer: MacroKleinGDNLayer) -> None:
    """Initialise les portes Macro (`b_alpha in [-2.0, -8.0]`, `b_beta = 0.0`, DC `H-1`)."""
    h = layer.n_heads
    with torch.no_grad():
        layer.w_gates.bias[:h].copy_(torch.linspace(-2.0, -8.0, h, dtype=torch.float32))
        layer.w_gates.bias[h : 2 * h].zero_()
        if h > 1:
            if h - 1 == 1:
                targets = torch.tensor([0.20], dtype=torch.float32)
            else:
                targets = torch.exp(torch.linspace(math.log(0.90), math.log(0.05), h - 1))
            layer.raw_omega[: h - 1].copy_(torch.log(targets / (1.0 - targets)))
        layer.raw_omega[h - 1].fill_(-20.0)


class CausalIdeaRouter(nn.Module):
    """Routeur causal pur observateur (`h_hat_enc.detach()`) + baseline micro par token."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.w_cur = nn.Linear(d_model, 1, bias=False)
        self.w_diff = nn.Linear(d_model, 1, bias=False)
        self.b_gate = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
        self.baseline_head = nn.Linear(d_model, 1, bias=True)
        nn.init.normal_(self.w_cur.weight, std=0.02)
        nn.init.normal_(self.w_diff.weight, std=0.02)
        nn.init.normal_(self.baseline_head.weight, std=0.02)
        nn.init.zeros_(self.baseline_head.bias)

    def forward(self, st_enc: Tensor, *, force_z: Tensor | None = None) -> MetaRouterAux:
        """Calcule `(p_t, log_p, log_1mp, z_t, b_hat)` sur `st_enc [B, T, H, d_s]` détaché."""
        bsz, seq_len = int(st_enc.shape[0]), int(st_enc.shape[1])
        wd = _work_dtype(st_enc)
        h_hat = st_enc.reshape(bsz, seq_len, self.d_model).detach()
        h_in = h_hat.to(self.w_cur.weight.dtype)
        diff = h_in - F.pad(h_in[:, :-1], (0, 0, 1, 0))
        a_t = (self.w_cur(h_in) + self.w_diff(diff)).to(wd).squeeze(-1) + self.b_gate.to(wd)
        p_t = torch.sigmoid(a_t)
        log_p = F.logsigmoid(a_t)
        log_1mp = F.logsigmoid(-a_t)
        if force_z is not None:
            z_t = force_z.to(device=p_t.device, dtype=p_t.dtype)
        elif self.training:
            z_t = torch.bernoulli(p_t)
        else:
            phi = torch.cumsum(p_t.to(wd), dim=1)
            phi_prev = F.pad(phi[:, :-1], (1, 0), value=0.0)
            z_t = (torch.floor(phi) > torch.floor(phi_prev)).to(p_t.dtype)
        b_hat = self.baseline_head(h_in).to(wd).squeeze(-1)
        return MetaRouterAux(p_t=p_t, log_p=log_p, log_1mp=log_1mp, z_t=z_t, b_hat=b_hat)

    @torch.no_grad()
    def step_decode(
        self, st_enc_t: Tensor, prev_h_enc: Tensor, router_phase: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Pas déterministe causal `O(1)` par intégrateur de phase -> `(z_t [B], h_enc_t [B, d], phase_next [B])`."""
        bsz = int(st_enc_t.shape[0])
        wd = _work_dtype(st_enc_t)
        h_enc_t = st_enc_t.reshape(bsz, self.d_model)
        h_in = h_enc_t.to(self.w_cur.weight.dtype)
        diff = h_in - prev_h_enc.to(self.w_cur.weight.dtype)
        a_t = (self.w_cur(h_in) + self.w_diff(diff)).to(wd).squeeze(-1) + self.b_gate.to(wd)
        p_t = torch.sigmoid(a_t)
        phase_new = router_phase.to(wd) + p_t.to(wd)
        z_t = phase_new >= 1.0
        phase_next = phase_new - z_t.to(wd)
        return z_t, h_enc_t, phase_next


# ============================================================================
# 4. Couches & Blocs Macro Read-Before-Write (RBW)
# ============================================================================
class MacroKleinGDNLayer(KleinGDNLayer):
    """Couche Macro `KleinGDNLayer` étendue pour RBW varlen, `omega_mask` DC et `read_only`."""

    omega_mask: Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        d_state: int = 128,
        rot_frac: float = 0.5,
        tau_init: float = 1.0,
        n_eff_layers: int = 10,
        use_fla: bool = True,
        chunk_size: int = 64,
    ) -> None:
        super().__init__(
            d_model,
            n_heads,
            d_state=d_state,
            rot_frac=rot_frac,
            tau_init=tau_init,
            n_eff_layers=n_eff_layers,
            use_fla=use_fla,
            chunk_size=chunk_size,
        )
        omega_mask = torch.ones((n_heads,), dtype=torch.float32)
        omega_mask[-1] = 0.0
        self.register_buffer("omega_mask", omega_mask, persistent=False)
        _init_meta_macro_gates_and_omega(self)

    def g_omega_values(self) -> Tensor:
        """Retourne `g_omega` par tête avec tête la plus lente exactement nulle (`DC`)."""
        wd = _work_dtype(self.raw_omega)
        return torch.sigmoid(self.raw_omega.to(wd)) * self.omega_mask.to(wd)

    def forward_rbw_varlen(
        self,
        x_in: Tensor,
        pos_real: Tensor,
        c_write: Tensor,
        cu_seqlens: Tensor,
        n_active: int,
        m_pad: int,
        *,
        output_final_state: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        """Passe Macro RBW varlen sur `[1, M_real, d_model]` (zéro FLOP dummy hors scan)."""
        m_real, d = int(x_in.shape[1]), self.d_model
        h, hd = self.n_heads, self.head_dim
        wd = _work_dtype(x_in)
        mm_dtype = self._mm_dtype(x_in)

        q_u = F.normalize(self.w_q(x_in).to(wd).view(1, m_real, h, hd), p=2.0, dim=-1, eps=1e-6)
        k_u = F.normalize(self.w_k(x_in).to(wd).view(1, m_real, h, hd), p=2.0, dim=-1, eps=1e-6)
        psi = self.compute_phi(q_u, mm_dtype=mm_dtype).to(mm_dtype)
        phi = self.compute_phi(k_u, mm_dtype=mm_dtype).to(mm_dtype)

        cos_t, sin_t = self._rot_cos_sin(pos_real, wd)
        psi_rot = _rotate_vec_partial(psi, cos_t.to(mm_dtype), sin_t.to(mm_dtype))
        phi_rot = _rotate_vec_partial(phi, cos_t.to(mm_dtype), sin_t.to(mm_dtype))
        v = self.w_v(x_in).view(1, m_real, h, self.d_v)

        gates = self.w_gates(x_in).to(wd).view(1, m_real, 3, h)
        log_alpha = -F.softplus(gates[:, :, 0, :])
        beta = 2.0 * torch.sigmoid(gates[:, :, 1, :])
        g_o = torch.sigmoid(gates[:, :, 2, :])

        cw = c_write.to(wd).view(1, m_real, 1)
        beta_eff = beta * cw
        g_eff = log_alpha * cw

        pad = m_pad - m_real
        if pad > 0:
            psi_scan = F.pad(psi_rot, (0, 0, 0, 0, 0, pad), value=0.0)
            phi_scan = F.pad(phi_rot, (0, 0, 0, 0, 0, pad), value=0.0)
            v_scan = F.pad(v.to(mm_dtype), (0, 0, 0, 0, 0, pad), value=0.0)
            beta_scan = F.pad(beta_eff.to(wd), (0, 0, 0, pad), value=0.0)
            g_scan = F.pad(g_eff.to(wd), (0, 0, 0, pad), value=0.0)
        else:
            psi_scan = psi_rot
            phi_scan = phi_rot
            v_scan = v.to(mm_dtype)
            beta_scan = beta_eff.to(wd)
            g_scan = g_eff.to(wd)

        y_pad, s_final = rbw_gdn_varlen_scan(
            psi_scan,
            phi_scan,
            v_scan,
            beta_scan,
            g_scan,
            cu_seqlens,
            n_active=n_active,
            use_fla=self.use_fla,
            output_final_state=output_final_state,
        )
        y_h = y_pad[:, :m_real]
        y_gated = (g_o.unsqueeze(-1) * y_h.to(wd)).reshape(1, m_real, d).to(self.w_o.weight.dtype)
        out: Tensor = self.w_o(y_gated)
        return out, s_final

    def forward_rbw_read_only(
        self,
        x_in: Tensor,
        pos_real: Tensor,
        s_macro: Tensor,
        batch_idx: Tensor,
        k_max: int,
    ) -> Tensor:
        """Passe Macro en lecture seule sur `s_macro [B, H, d_s, D_macro]` (`r >= 2`)."""
        m_real, d = int(x_in.shape[1]), self.d_model
        bsz = int(s_macro.shape[0])
        h, hd = self.n_heads, self.head_dim
        wd = _work_dtype(x_in)
        mm_dtype = self._mm_dtype(x_in)

        q_u = F.normalize(self.w_q(x_in).to(wd).view(1, m_real, h, hd), p=2.0, dim=-1, eps=1e-6)
        psi = self.compute_phi(q_u, mm_dtype=mm_dtype).to(mm_dtype)
        cos_t, sin_t = self._rot_cos_sin(pos_real, wd)
        psi_rot = _rotate_vec_partial(psi, cos_t.to(mm_dtype), sin_t.to(mm_dtype))

        gates = self.w_gates(x_in).to(wd).view(1, m_real, 3, h)
        g_o = torch.sigmoid(gates[:, :, 2, :])

        flat_idx = batch_idx * k_max + pos_real
        q_flat = torch.zeros((bsz * k_max, h, self.d_state), device=x_in.device, dtype=wd)
        q_pad = q_flat.index_copy(0, flat_idx, psi_rot[0].to(wd)).view(bsz, k_max, h, self.d_state)
        y_pad = torch.einsum("bhvk,bthk->bthv", s_macro.to(wd), q_pad)
        y_ro = y_pad.reshape(bsz * k_max, h, self.d_v).index_select(0, flat_idx).unsqueeze(0)
        y_gated = (g_o.unsqueeze(-1) * y_ro).reshape(1, m_real, d).to(self.w_o.weight.dtype)
        out: Tensor = self.w_o(y_gated)
        return out

    @torch.no_grad()
    def step_decode_rbw(self, x_t: Tensor, m_prev: Tensor) -> tuple[Tensor, Tensor]:
        """Pas incrémental `O(1)` co-mobile exact en mode Read-Before-Write (RBW)."""
        bsz = int(x_t.shape[0])
        h, hd = self.n_heads, self.head_dim
        wd = _work_dtype(m_prev if m_prev.dtype == torch.float64 else x_t)
        x_w = x_t.unsqueeze(1).to(self.w_q.weight.dtype)

        q_u = F.normalize(self.w_q(x_w).to(wd).view(bsz, 1, h, hd), p=2.0, dim=-1, eps=1e-6)
        k_u = F.normalize(self.w_k(x_w).to(wd).view(bsz, 1, h, hd), p=2.0, dim=-1, eps=1e-6)
        psi = self.compute_phi(q_u, mm_dtype=wd)[:, 0]  # [B_act, H, D]
        phi = self.compute_phi(k_u, mm_dtype=wd)[:, 0]  # [B_act, H, D]
        v = self.w_v(x_w[:, 0]).to(wd).view(bsz, h, self.d_v)

        gates = self.w_gates(x_w[:, 0]).to(wd).view(bsz, 3, h)
        alpha = torch.exp(-F.softplus(gates[:, 0, :]))
        beta = 2.0 * torch.sigmoid(gates[:, 1, :])
        g_o = torch.sigmoid(gates[:, 2, :])

        if self.d_rot > 0:
            pos1 = torch.ones((1,), device=x_t.device, dtype=wd)
            cos_1, sin_1 = self._rot_cos_sin(pos1, wd)
            m_rot = _rotate_state_right(
                m_prev.to(wd),
                cos_1[0, 0].unsqueeze(0).unsqueeze(2),
                sin_1[0, 0].unsqueeze(0).unsqueeze(2),
            )
        else:
            m_rot = m_prev.to(wd)

        # Lecture AVANT écriture : y_k = g_o * (M_rot @ psi_k)
        y_t = g_o.unsqueeze(-1) * torch.einsum("bhvd,bhd->bhv", m_rot, psi)
        m_dot_phi = torch.einsum("bhvd,bhd->bhv", m_rot, phi)
        u_t = beta.unsqueeze(-1) * (v - alpha.unsqueeze(-1) * m_dot_phi)
        m_next = alpha.unsqueeze(-1).unsqueeze(-1) * m_rot + torch.einsum("bhv,bhd->bhvd", u_t, phi)
        out_bt = y_t.reshape(bsz, self.d_model).to(self.w_o.weight.dtype)
        out: Tensor = self.w_o(out_bt)
        return out, m_next.to(m_prev.dtype)


class _ConfigurableKleinGDNBlock(KleinGDNBlock):
    """Étend `KleinGDNBlock` uniquement pour respecter `g_ff` arbitraire de `MetaKleinGDNConfig`."""

    def __init__(self, cfg: KleinGDNConfig, *, g_ff: int = 32) -> None:
        super().__init__(cfg)
        self.g_ff = int(g_ff)

    def _apply_ff(self, q: Tensor, x0: Tensor | None) -> Tensor:
        if self.g_ff == 32:
            return super()._apply_ff(q, x0)
        n_s, d_s = int(q.shape[-2]), int(q.shape[-1])
        x_q = (self.scale_rms * q.float()).reshape(*q.shape[:-2], self.cfg.d_model)
        x_q = x_q.to(self.ff_gate.weight.dtype)
        h_ff_f = F.silu(self.ff_gate(x_q)).float() * self.ff_up(x_q).float()
        d_ff = int(h_ff_f.shape[-1])
        g_ff = (
            self.g_ff
            if d_ff % self.g_ff == 0
            else (32 if d_ff % 32 == 0 else (16 if d_ff % 16 == 0 else d_ff))
        )
        h_g = h_ff_f.view(*h_ff_f.shape[:-1], -1, g_ff)
        h_klein = (h_g * torch.rsqrt(1.0 + h_g.pow(2).mean(dim=-1, keepdim=True))).reshape_as(
            h_ff_f
        )
        v_ff = (
            self.ff_down(h_klein.to(self.ff_down.weight.dtype))
            .float()
            .reshape(*q.shape[:-2], n_s, d_s)
            / self.scale_rms
        )
        return exp_sphere(q, self._add_anchor(q, v_ff, x0))


class MacroKleinGDNBlock(_ConfigurableKleinGDNBlock):
    """Bloc sphérique Macro `MacroKleinGDNLayer + SwiGLU Klein` en mode RBW."""

    mem: MacroKleinGDNLayer

    def __init__(self, cfg: KleinGDNConfig, *, g_ff: int = 32) -> None:
        super().__init__(cfg, g_ff=g_ff)
        self.mem = MacroKleinGDNLayer(
            cfg.d_model,
            cfg.n_heads,
            d_state=cfg.d_state,
            rot_frac=cfg.rot_frac,
            tau_init=cfg.tau_init,
            n_eff_layers=cfg.n_layers * cfg.k_train,
            use_fla=cfg.use_fla,
            chunk_size=cfg.chunk_size,
        )

    @overload
    def forward_rbw_varlen(
        self,
        st: Tensor,
        *,
        x0: Tensor | None,
        pos_real: Tensor,
        c_write: Tensor,
        cu_seqlens: Tensor,
        n_active: int,
        m_pad: int,
        output_final_state: bool = False,
        return_v_mem_norm: Literal[False] = False,
    ) -> tuple[Tensor, Tensor | None]: ...

    @overload
    def forward_rbw_varlen(
        self,
        st: Tensor,
        *,
        x0: Tensor | None,
        pos_real: Tensor,
        c_write: Tensor,
        cu_seqlens: Tensor,
        n_active: int,
        m_pad: int,
        output_final_state: bool = False,
        return_v_mem_norm: Literal[True],
    ) -> tuple[Tensor, Tensor | None, Tensor]: ...

    def forward_rbw_varlen(
        self,
        st: Tensor,
        *,
        x0: Tensor | None,
        pos_real: Tensor,
        c_write: Tensor,
        cu_seqlens: Tensor,
        n_active: int,
        m_pad: int,
        output_final_state: bool = False,
        return_v_mem_norm: bool = False,
    ) -> tuple[Tensor, Tensor | None] | tuple[Tensor, Tensor | None, Tensor]:
        """Exécute le bloc Macro RBW varlen sur `[1, M_real, H, d_s]`."""
        m_real, n_s, d_s = int(st.shape[1]), int(st.shape[2]), int(st.shape[3])
        x_in = self._sphere_to_model(st)
        y_mem, s_final = self.mem.forward_rbw_varlen(
            x_in.to(self.mem.w_q.weight.dtype),
            pos_real=pos_real,
            c_write=c_write,
            cu_seqlens=cu_seqlens,
            n_active=n_active,
            m_pad=m_pad,
            output_final_state=output_final_state,
        )
        v_mem = y_mem.float().reshape(1, m_real, n_s, d_s) / self.scale_rms
        q = exp_sphere(st, self._add_anchor(st, v_mem, x0))
        out = self._apply_ff(q, x0)
        if return_v_mem_norm:
            return out, s_final, v_mem.norm(p=2.0, dim=-1)
        return out, s_final

    def forward_rbw_read_only(
        self,
        st: Tensor,
        *,
        x0: Tensor | None,
        pos_real: Tensor,
        s_macro: Tensor,
        batch_idx: Tensor,
        k_max: int,
    ) -> Tensor:
        """Exécute le bloc Macro en lecture seule sur `[1, M_real, H, d_s]`."""
        m_real, n_s, d_s = int(st.shape[1]), int(st.shape[2]), int(st.shape[3])
        x_in = self._sphere_to_model(st)
        y_mem = self.mem.forward_rbw_read_only(
            x_in.to(self.mem.w_q.weight.dtype),
            pos_real=pos_real,
            s_macro=s_macro,
            batch_idx=batch_idx,
            k_max=k_max,
        )
        v_mem = y_mem.float().reshape(1, m_real, n_s, d_s) / self.scale_rms
        q = exp_sphere(st, self._add_anchor(st, v_mem, x0))
        return self._apply_ff(q, x0)

    @overload
    def step_decode_rbw(
        self,
        st_t: Tensor,
        x0_t: Tensor | None,
        m_prev: Tensor,
        *,
        return_v_mem_norm: Literal[False] = False,
    ) -> tuple[Tensor, Tensor]: ...

    @overload
    def step_decode_rbw(
        self,
        st_t: Tensor,
        x0_t: Tensor | None,
        m_prev: Tensor,
        *,
        return_v_mem_norm: Literal[True],
    ) -> tuple[Tensor, Tensor, Tensor]: ...

    @torch.no_grad()
    def step_decode_rbw(
        self,
        st_t: Tensor,
        x0_t: Tensor | None,
        m_prev: Tensor,
        *,
        return_v_mem_norm: bool = False,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
        """Pas incrémental `O(1)` co-mobile RBW sur lignes actives `[B_act, H, d_s]`."""
        bsz, n_s, d_s = int(st_t.shape[0]), int(st_t.shape[1]), int(st_t.shape[2])
        x_in = (self.scale_rms * st_t.float()).reshape(bsz, self.cfg.d_model)
        y_mem, m_next = self.mem.step_decode_rbw(x_in.to(self.mem.w_q.weight.dtype), m_prev)
        v_mem = y_mem.float().reshape(bsz, n_s, d_s) / self.scale_rms
        q = exp_sphere(st_t, self._add_anchor(st_t, v_mem, x0_t))
        out = self._apply_ff(q, x0_t)
        if return_v_mem_norm:
            return out, m_next, v_mem.norm(p=2.0, dim=-1)
        return out, m_next


# ============================================================================
# 5. Modèle unifié `MetaKleinGDNLM`
# ============================================================================
class MetaKleinGDNLM(nn.Module):
    """Modèle sphérique à horloge émergente par idées latentes (`Meta-Klein-GDN`)."""

    def __init__(self, cfg: MetaKleinGDNConfig) -> None:
        if cfg.l_enc < 1 or cfg.l_macro < 1 or cfg.l_dec < 1:
            raise ValueError(f"Profondeurs invalides : ({cfg.l_enc}, {cfg.l_macro}, {cfg.l_dec})")
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model={cfg.d_model} non divisible par n_heads={cfg.n_heads}")
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.d_model = cfg.d_model
        self.d_sphere = cfg.d_sphere
        self.n_spheres = cfg.n_heads
        self.scale_rms = math.sqrt(float(cfg.d_sphere))

        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        if cfg.tie_weights:
            self.head.weight = self.emb.weight
        else:
            nn.init.normal_(self.head.weight, std=0.02)

        self.tau_out_max = 4.0 * math.sqrt(float(cfg.d_sphere))
        self.raw_tau_out = nn.Parameter(torch.full((self.n_spheres,), -math.log(3.0)))
        self.gamma_macro = nn.Parameter(torch.ones((self.n_spheres,), dtype=torch.float32))
        self.router = CausalIdeaRouter(cfg.d_model)

        n_tot = cfg.l_enc + cfg.l_macro + cfg.l_dec
        micro_cfg = KleinGDNConfig(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            n_layers=n_tot,
            n_heads=cfg.n_heads,
            d_state=cfg.d_key_micro,
            d_ff=cfg.d_ff_micro,
            rot_frac=cfg.rot_frac,
            tau_init=cfg.tau_init,
            lam_0_init=cfg.lam_0_init,
            use_x0_skip=cfg.use_x0_skip,
            tie_weights=cfg.tie_weights,
            k_train=1,
            use_fla=cfg.use_fla,
            chunk_size=cfg.chunk_size,
        )
        macro_cfg = KleinGDNConfig(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            n_layers=n_tot,
            n_heads=cfg.n_heads,
            d_state=cfg.d_key_macro,
            d_ff=cfg.d_ff_macro,
            rot_frac=cfg.rot_frac,
            tau_init=cfg.tau_init,
            lam_0_init=cfg.lam_0_init,
            use_x0_skip=cfg.use_x0_skip,
            tie_weights=cfg.tie_weights,
            k_train=1,
            use_fla=cfg.use_fla,
            chunk_size=cfg.chunk_size,
        )

        self.enc_blocks = nn.ModuleList(
            [_ConfigurableKleinGDNBlock(micro_cfg, g_ff=cfg.g_ff) for _ in range(cfg.l_enc)]
        )
        self.macro_blocks = nn.ModuleList(
            [MacroKleinGDNBlock(macro_cfg, g_ff=cfg.g_ff) for _ in range(cfg.l_macro)]
        )
        self.dec_blocks = nn.ModuleList(
            [_ConfigurableKleinGDNBlock(micro_cfg, g_ff=cfg.g_ff) for _ in range(cfg.l_dec)]
        )
        for blk in (*self.enc_blocks, *self.dec_blocks):
            assert isinstance(blk, KleinGDNBlock)
            _init_meta_micro_gates(blk)

        if cfg.use_macro_jepa:
            self.w_pred: nn.Linear | None = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            nn.init.orthogonal_(self.w_pred.weight)
        else:
            self.w_pred = None

        if cfg.use_looped_macro_v3:
            self.jepa_v3: MultiHorizonJEPAHead | None = MultiHorizonJEPAHead(
                cfg.d_model, cfg.n_heads, horizons=(1, 2, 4)
            )
        else:
            self.jepa_v3 = None

    def num_parameters(self) -> int:
        """Retourne le nombre total de paramètres entraînables."""
        return sum(p.numel() for p in self.parameters())

    def _init_state(self, ids: Tensor) -> Tensor:
        return normalize_spheres(self.emb(ids).float(), self.n_spheres, self.d_sphere)

    def _init_embeds(self, inputs_embeds: Tensor) -> Tensor:
        return normalize_spheres(inputs_embeds.float(), self.n_spheres, self.d_sphere)

    def _resolve_init(self, input_ids: Tensor | None, inputs_embeds: Tensor | None) -> Tensor:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Passer exactement un argument parmi input_ids et inputs_embeds")
        if inputs_embeds is not None:
            return self._init_embeds(inputs_embeds)
        assert input_ids is not None
        return self._init_state(input_ids)

    def _run_enc(self, x0: Tensor) -> Tensor:
        st = x0
        x0_use = x0 if self.cfg.use_x0_skip else None
        for blk in self.enc_blocks:
            assert isinstance(blk, KleinGDNBlock)
            st, _ = blk.forward_with_state(st, x0=x0_use, need_final_state=False)
        return st.float()

    def _run_dec(self, st_dec_in: Tensor, x0: Tensor) -> Tensor:
        st = st_dec_in
        x0_use = x0 if self.cfg.use_x0_skip else None
        for blk in self.dec_blocks:
            assert isinstance(blk, KleinGDNBlock)
            st, _ = blk.forward_with_state(st, x0=x0_use, need_final_state=False)
        return st.float()

    def _hidden_from_state(self, st: Tensor) -> Tensor:
        tau_out = _tau_out_from_raw(self.raw_tau_out, self.tau_out_max)
        h = (st.float() * tau_out.view(1, 1, self.n_spheres, 1)).reshape(
            int(st.shape[0]), int(st.shape[1]), self.cfg.d_model
        )
        return h.to(self.head.weight.dtype)

    def _readout_logits(self, st: Tensor) -> Tensor:
        logits: Tensor = self.head(self._hidden_from_state(st))
        return logits

    @torch.compiler.disable  # type: ignore[untyped-decorator]
    def _run_macro_varlen(
        self,
        st_enc: Tensor,
        z_t: Tensor,
        log_p: Tensor,
        *,
        output_final_state: bool = False,
    ) -> _MacroPackResult:
        """Packing dynamique `z_t == 1` + Dummy Tail Bucket + pile Macro RBW varlen."""
        bsz = int(st_enc.shape[0])
        h, d_s = self.n_spheres, self.d_sphere
        wd = _work_dtype(st_enc)
        dev = st_enc.device

        z_bool = z_t.bool()
        k_per_seq = z_bool.sum(dim=1).to(torch.long)  # [B]
        m_real = int(k_per_seq.sum().item())

        if m_real == 0:
            s_zero = (
                [
                    torch.zeros((bsz, h, d_s, self.cfg.d_key_macro), device=dev, dtype=wd)
                    for _ in range(self.cfg.l_macro)
                ]
                if output_final_state
                else None
            )
            return _MacroPackResult(
                st_macro_real=torch.empty((1, 0, h, d_s), device=dev, dtype=wd),
                u_k=torch.empty((1, 0, h, d_s), device=dev, dtype=wd),
                s_macro=s_zero,
                pos_real=torch.empty((0,), device=dev, dtype=torch.long),
                batch_idx=torch.empty((0,), device=dev, dtype=torch.long),
                k_max=0,
            )

        active_b = (k_per_seq > 0).nonzero(as_tuple=False).squeeze(-1)
        k_act = k_per_seq.index_select(0, active_b)
        n_active = int(active_b.numel())
        k_max = int(k_act.max().item())

        # Extraction NON détachée vers Macro (Canal 2 + BPTT vers enc), zéro FLOP dummy hors scan
        u_k_flat = st_enc[z_bool].to(wd)  # [M_real, H, d_s]
        c_k = 1.0 + log_p[z_bool].to(wd) - log_p[z_bool].detach().to(wd)

        m_pad = _choose_bucket(m_real, self.cfg.buckets)
        pad = m_pad - m_real
        cu_active = torch.cat(
            (torch.zeros((1,), device=dev, dtype=torch.long), k_act.cumsum(dim=0)), dim=0
        )
        seq_ids_act = torch.arange(n_active, device=dev, dtype=torch.long)
        seq_id_real = torch.repeat_interleave(seq_ids_act, k_act)
        pos_real = torch.arange(m_real, device=dev, dtype=torch.long) - cu_active[seq_id_real]
        batch_idx = torch.repeat_interleave(active_b, k_act)

        if pad > 0:
            cu_seqlens = torch.cat(
                (cu_active, torch.tensor([m_pad], device=dev, dtype=torch.long)), dim=0
            )
        else:
            cu_seqlens = cu_active

        st_cur = u_k_flat.unsqueeze(0)
        c_write = c_k.unsqueeze(0)
        x0_macro = st_cur if self.cfg.use_x0_skip else None
        s_macro_list: list[Tensor] | None = [] if output_final_state else None
        for blk in self.macro_blocks:
            assert isinstance(blk, MacroKleinGDNBlock)
            st_cur, s_act = blk.forward_rbw_varlen(
                st_cur,
                x0=x0_macro,
                pos_real=pos_real,
                c_write=c_write,
                cu_seqlens=cu_seqlens,
                n_active=n_active,
                m_pad=m_pad,
                output_final_state=output_final_state,
            )
            if s_macro_list is not None:
                assert s_act is not None
                s_full = torch.zeros(
                    (bsz, h, d_s, self.cfg.d_key_macro), device=dev, dtype=s_act.dtype
                )
                s_full = s_full.index_copy(0, active_b, s_act)
                s_macro_list.append(s_full)

        return _MacroPackResult(
            st_macro_real=st_cur.to(wd),
            u_k=u_k_flat.unsqueeze(0),
            s_macro=s_macro_list,
            pos_real=pos_real,
            batch_idx=batch_idx,
            k_max=k_max,
        )

    @torch.compiler.disable  # type: ignore[untyped-decorator]
    def _build_delta_table(self, st_macro_real: Tensor, u_k: Tensor) -> Tensor:
        """Construit `delta_table [1 + M_real, H, d_s]` avec zéro prépendu à l'indice `0`."""
        wd = _work_dtype(st_macro_real)
        h, d_s = self.n_spheres, self.d_sphere
        zero_row = torch.zeros((1, h, d_s), device=st_macro_real.device, dtype=wd)
        if int(st_macro_real.shape[1]) == 0:
            return zero_row
        gamma = self.gamma_macro.to(wd).view(1, h, 1)
        delta_k = gamma * (st_macro_real[0].to(wd) - u_k[0].to(wd))
        return torch.cat((zero_row, delta_k), dim=0)

    def _run_macro_read_only(
        self,
        st_macro_real: Tensor,
        u_k: Tensor,
        s_macro: list[Tensor],
        pos_real: Tensor,
        batch_idx: Tensor,
        k_max: int,
    ) -> Tensor:
        """Itération Macro en lecture seule (`r >= 2`) sur `st_macro_real [1, M_real, H, d_s]`."""
        if int(st_macro_real.shape[1]) == 0:
            return st_macro_real
        x0_macro = u_k if self.cfg.use_x0_skip else None
        st_cur = st_macro_real
        for blk, s_l in zip(self.macro_blocks, s_macro, strict=True):
            assert isinstance(blk, MacroKleinGDNBlock)
            st_cur = blk.forward_rbw_read_only(
                st_cur,
                x0=x0_macro,
                pos_real=pos_real,
                s_macro=s_l,
                batch_idx=batch_idx,
                k_max=k_max,
            )
        return st_cur.to(_work_dtype(st_macro_real))

    def _zoh_gather_delta(self, z_t: Tensor, delta_table: Tensor) -> Tensor:
        """Indexe `delta_table` en `O(BT)` et retourne un tenseur de forme statique `[B, T, H, d_s]`."""
        bsz, seq_len = int(z_t.shape[0]), int(z_t.shape[1])
        h, d_s = self.n_spheres, self.d_sphere
        z_long = z_t.long()
        seg_id = torch.cumsum(z_long, dim=1)  # [B, T]
        k_per_seq = z_long.sum(dim=1)  # [B]
        offset_b = F.pad(torch.cumsum(k_per_seq[:-1], dim=0), (1, 0), value=0)  # [B]
        idx_bt = torch.where(seg_id > 0, offset_b.unsqueeze(1) + seg_id, 0)
        return delta_table.index_select(0, idx_bt.reshape(-1)).view(bsz, seq_len, h, d_s)

    @torch.compiler.disable  # type: ignore[untyped-decorator]
    def _run_macro_to_delta_bc(self, st_enc: Tensor, z_t: Tensor, log_p: Tensor) -> Tensor:
        """Unique frontière dynamique `@torch.compiler.disable` retournant `[B, T, H, d_s]` statique."""
        pack = self._run_macro_varlen(st_enc, z_t, log_p, output_final_state=False)
        delta_table = self._build_delta_table(pack.st_macro_real, pack.u_k)
        return self._zoh_gather_delta(z_t, delta_table)

    def _zoh_broadcast(self, st_enc: Tensor, z_t: Tensor, delta_table: Tensor) -> Tensor:
        """Diffusion Zero-Order Hold sphérique `O(BT)` entièrement vectorisée et compilable."""
        return exp_sphere(st_enc, self._zoh_gather_delta(z_t, delta_table))

    def _forward_trunk(
        self,
        input_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        force_z: Tensor | None = None,
    ) -> tuple[Tensor, MetaRouterAux, Tensor]:
        x0 = self._resolve_init(input_ids, inputs_embeds)
        st_enc = self._run_enc(x0)
        aux = self.router(st_enc, force_z=force_z)
        delta_bc = self._run_macro_to_delta_bc(st_enc, aux.z_t, aux.log_p)
        st_dec_in = exp_sphere(st_enc, delta_bc)
        st_dec = self._run_dec(st_dec_in, x0)
        return st_dec, aux, st_enc

    def compute_loss_from_per_token_nll(
        self,
        ell: Tensor,
        targets: Tensor,
        aux: MetaRouterAux,
        lambda_c_eff: float | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Calcule la perte Énergie Libre + REINFORCE bicanal sans matérialiser `[B, T, V]`."""
        bsz, seq_len = int(targets.shape[0]), int(targets.shape[1])
        lam_c = self.cfg.lambda_c if lambda_c_eff is None else float(lambda_c_eff)
        ell_f = ell.float()
        valid = targets != -100
        n_valid = valid.sum().clamp_min(1)

        p_t = aux.p_t.float()
        log_p = aux.log_p.float()
        log_1mp = aux.log_1mp.float()
        z_t = aux.z_t.float()
        b_hat = aux.b_hat.float()

        loss_nll = (ell_f * valid).sum() / n_valid
        loss_base = (((b_hat - ell_f.detach()) ** 2) * valid).sum() / n_valid

        # R_seg[b, t] = sum_{s=t}^{t_next(t)-1} r_s, déterministe O(BT)
        r = torch.where(valid, (ell_f - b_hat).detach(), 0.0)
        p_cum = torch.cumsum(r, dim=1)
        p_prev = F.pad(p_cum[:, :-1], (1, 0), value=0.0)
        seg_id = torch.cumsum(z_t.long(), dim=1)
        is_seg_end = F.pad(z_t[:, 1:].bool(), (0, 1), value=True)
        end_b, end_t = is_seg_end.nonzero(as_tuple=True)
        p_end = torch.zeros((bsz, seq_len + 1), device=r.device, dtype=r.dtype)
        p_end[end_b, seg_id[end_b, end_t]] = p_cum[end_b, end_t]
        r_seg = p_end.gather(1, seg_id) - p_prev

        loss_sf = (r_seg * (z_t * log_p + (1.0 - z_t) * log_1mp)).sum() / n_valid
        h_p = -(p_t * log_p + (1.0 - p_t) * log_1mp)
        p_mean_t = p_t.mean()
        ent_mean_t = h_p.mean()
        loss_fe = (lam_c * p_t - self.cfg.tau * h_p).mean()
        total_loss = loss_nll + loss_sf + loss_fe + loss_base

        vals_cpu = (
            torch.stack((loss_nll, p_mean_t, ent_mean_t, loss_sf, loss_base, loss_fe))
            .detach()
            .float()
            .cpu()
        )
        nll_v = float(vals_cpu[0])
        p_mean = float(vals_cpu[1])
        ent_v = float(vals_cpu[2])
        sf_v = float(vals_cpu[3])
        base_v = float(vals_cpu[4])
        fe_v = float(vals_cpu[5])
        metrics: dict[str, float] = {
            "nll": nll_v,
            "p_mean": p_mean,
            "compression_ratio": 1.0 / max(1e-4, p_mean),
            "entropy": ent_v,
            "loss_sf": sf_v,
            "loss_base": base_v,
            "loss_fe": fe_v,
        }
        return total_loss, metrics

    def compute_loss(
        self,
        logits: Tensor,
        targets: Tensor,
        aux: MetaRouterAux,
        lambda_c_eff: float | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Calcule la perte totale depuis `logits [B, T, V]` et `targets [B, T]`."""
        ell = F.cross_entropy(
            logits.float().reshape(-1, int(logits.shape[-1])),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape_as(targets)
        return self.compute_loss_from_per_token_nll(ell, targets, aux, lambda_c_eff=lambda_c_eff)

    @overload
    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        targets: None = None,
        lambda_c_eff: float | None = None,
        inputs_embeds: Tensor | None = None,
        return_hidden: bool = False,
        return_aux: Literal[False] = False,
        force_z: Tensor | None = None,
    ) -> Tensor: ...

    @overload
    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        targets: None = None,
        lambda_c_eff: float | None = None,
        inputs_embeds: Tensor | None = None,
        return_hidden: bool = False,
        return_aux: Literal[True],
        force_z: Tensor | None = None,
    ) -> tuple[Tensor, MetaRouterAux]: ...

    @overload
    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        targets: Tensor,
        lambda_c_eff: float | None = None,
        inputs_embeds: Tensor | None = None,
        return_hidden: bool = False,
        return_aux: bool = False,
        force_z: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]: ...

    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        targets: Tensor | None = None,
        lambda_c_eff: float | None = None,
        inputs_embeds: Tensor | None = None,
        return_hidden: bool = False,
        return_aux: bool = False,
        force_z: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, MetaRouterAux] | tuple[Tensor, dict[str, float]]:
        """Passe unifiée (`k_iters=1`) retournant `logits`/`hidden`, `(out, aux)` ou `(loss, metrics)`."""
        st_dec, aux, _ = self._forward_trunk(
            input_ids, inputs_embeds=inputs_embeds, force_z=force_z
        )
        h = self._hidden_from_state(st_dec)
        if targets is not None:
            logits: Tensor = self.head(h)
            return self.compute_loss(logits, targets, aux, lambda_c_eff=lambda_c_eff)
        out: Tensor = h if return_hidden else self.head(h)
        if return_aux:
            return out, aux
        return out

    def forward_prose(
        self,
        token_ids: Tensor | None = None,
        *,
        n_loops: int | None = None,
        dt: float | None = None,
        return_hidden: bool = False,
        inputs_embeds: Tensor | None = None,
    ) -> Tensor:
        """Interface prose directe compatible avec les évaluateurs `N2`."""
        del dt
        if self.cfg.use_looped_macro_v3 and token_ids is not None:
            r_use = int(n_loops) if n_loops is not None else None
            out_v3 = self.forward_looped_v3(token_ids, r_steps=r_use, adaptive_stop=(r_use is None))
            key = "hidden" if return_hidden else "logits"
            res = out_v3[key]
            assert isinstance(res, Tensor)
            return res
        if n_loops is not None and int(n_loops) > 1:
            eq, _ = self.forward_equilibrium(
                token_ids,
                k_iters=int(n_loops),
                grad_iters=0 if not torch.is_grad_enabled() else int(n_loops),
                inputs_embeds=inputs_embeds,
            )
            return eq.logits
        return self.forward(token_ids, inputs_embeds=inputs_embeds, return_hidden=return_hidden)

    def forward_prose_with_enc(
        self,
        token_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        force_z: Tensor | None = None,
    ) -> tuple[Tensor, MetaRouterAux, Tensor]:
        """Retourne `(hidden, aux, st_enc)` pour l'entraînement `v2` avec JEPA Macro isolé."""
        st_dec, aux, st_enc = self._forward_trunk(
            token_ids, inputs_embeds=inputs_embeds, force_z=force_z
        )
        return self._hidden_from_state(st_dec), aux, st_enc

    def compute_macro_jepa_loss(
        self,
        st_enc: Tensor,
        z_t: Tensor,
        log_p: Tensor,
        *,
        non_pad_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Perte JEPA-sphérique Macro isolée (`0.0` gradient vers `router` et `Micro_enc`)."""
        if self.w_pred is None:
            raise RuntimeError("compute_macro_jepa_loss requiert cfg.use_macro_jepa=True")
        bsz, seq_len = int(st_enc.shape[0]), int(st_enc.shape[1])
        h, d_s = self.n_spheres, self.d_sphere
        if non_pad_mask is not None:
            if non_pad_mask.shape != z_t.shape:
                raise ValueError(
                    f"non_pad_mask doit avoir la forme {tuple(z_t.shape)} (reçu {tuple(non_pad_mask.shape)})"
                )
            z_use = z_t.detach() * non_pad_mask.to(device=z_t.device, dtype=z_t.dtype)
            denom_t: Tensor | float = non_pad_mask.detach().float().sum().clamp_min(1.0)
        else:
            z_use = z_t.detach()
            denom_t = float(max(1, bsz * seq_len))
        pack = self._run_macro_varlen(
            st_enc.detach(), z_use, log_p.detach(), output_final_state=False
        )
        m_real = int(pack.st_macro_real.shape[1])
        if m_real < 2:
            zero = self.w_pred.weight.float().sum() * 0.0
            return zero, {"jepa_loss": 0.0, "jepa_pairs": 0.0}

        valid_pair = pack.batch_idx[:-1] == pack.batch_idx[1:]
        n_pairs = int(valid_pair.sum().item())
        if n_pairs == 0:
            zero = self.w_pred.weight.float().sum() * 0.0
            return zero, {"jepa_loss": 0.0, "jepa_pairs": 0.0}

        m_src = pack.st_macro_real[0, :-1][valid_pair]  # [P, H, d_s]
        pred_raw = (
            self.w_pred(m_src.reshape(n_pairs, self.d_model).to(self.w_pred.weight.dtype))
            .float()
            .view(n_pairs, h, d_s)
        )
        s_hat = F.normalize(pred_raw, p=2.0, dim=-1, eps=1e-6)
        s_bar = F.normalize(pack.u_k[0].detach().float(), p=2.0, dim=-1, eps=1e-6)
        pos_idx = torch.nonzero(valid_pair, as_tuple=False).squeeze(-1) + 1
        blk_sz = 512

        def _jepa_ce_block(s_h_c: Tensor, s_b_c: Tensor, local_pos_c: Tensor) -> Tensor:
            lg = math.sqrt(float(d_s)) * torch.einsum("phd,mhd->hpm", s_h_c, s_b_c)
            return F.cross_entropy(
                lg.reshape(h * int(s_h_c.shape[0]), int(s_b_c.shape[0])),
                local_pos_c.unsqueeze(0).expand(h, -1).reshape(-1),
                reduction="sum",
            )

        if m_real <= blk_sz:
            ell_jepa_sum = _jepa_ce_block(s_hat, s_bar, pos_idx) / float(h)
        else:
            # InfoNCE locale par blocs contigus de `blk_sz=512` (O(M_real) linéaire, zéro OOM/boucle 1000x)
            blk_ids = pos_idx // blk_sz
            n_blks = (m_real + blk_sz - 1) // blk_sz
            acc = s_hat.new_zeros(())
            for g in range(n_blks):
                sel = blk_ids == g
                if not bool(sel.any()):
                    continue
                k0 = g * blk_sz
                k1 = min(m_real, k0 + blk_sz)
                acc = acc + _jepa_ce_block(s_hat[sel], s_bar[k0:k1], pos_idx[sel] - k0)
            ell_jepa_sum = acc / float(h)
        loss_jepa = ell_jepa_sum / denom_t
        return loss_jepa, {
            "jepa_loss": float(loss_jepa.detach().item()),
            "jepa_pairs": float(n_pairs),
        }

    def predict_next_idea(self, st_macro: Tensor) -> Tensor:
        """Prédit la clé sphérique de la prochaine idée `s_hat in (S^{d_s-1})^H`."""
        if self.w_pred is None:
            raise RuntimeError("predict_next_idea requiert cfg.use_macro_jepa=True")
        if st_macro.ndim < 2 or st_macro.shape[-2:] != (self.n_spheres, self.d_sphere):
            raise ValueError(
                f"Forme [..., {self.n_spheres}, {self.d_sphere}] attendue (reçu {tuple(st_macro.shape)})"
            )
        lead = st_macro.shape[:-2]
        flat = st_macro.reshape(-1, self.d_model).to(self.w_pred.weight.dtype)
        proj = self.w_pred(flat).float().reshape(*lead, self.n_spheres, self.d_sphere)
        return F.normalize(proj, p=2.0, dim=-1, eps=1e-6)

    def forward_logits_hidden_drift(
        self,
        token_ids: Tensor | None = None,
        *,
        n_loops: int | None = None,
        dt: float | None = None,
        inputs_embeds: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, float]:
        """Retourne `(logits, hidden, max_sphere_norm_drift)`."""
        del n_loops, dt
        st_dec, _, _ = self._forward_trunk(token_ids, inputs_embeds=inputs_embeds)
        h = self._hidden_from_state(st_dec)
        logits: Tensor = self.head(h)
        return logits, h, max_sphere_norm_drift(st_dec)

    @staticmethod
    def _chordal_vel_per_seq(
        nxt_real: Tensor, prev_real: Tensor, batch_idx: Tensor, bsz: int
    ) -> Tensor:
        """Vitesse cordale moyenne par séquence `[B]` sur les idées latentes `[1, M_real, H, d_s]`."""
        vel = torch.zeros((bsz,), device=nxt_real.device, dtype=torch.float32)
        if int(nxt_real.shape[1]) == 0:
            return vel
        diff_norm = (nxt_real[0].float() - prev_real[0].float()).norm(p=2.0, dim=-1).mean(dim=-1)
        counts = torch.zeros((bsz,), device=nxt_real.device, dtype=torch.float32)
        vel = vel.index_add(0, batch_idx, diff_norm)
        counts = counts.index_add(0, batch_idx, torch.ones_like(diff_norm)).clamp_min(1.0)
        return vel / counts

    def forward_equilibrium(
        self,
        input_ids: Tensor | None = None,
        k_iters: int = 4,
        grad_iters: int | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        force_z: Tensor | None = None,
        return_trace: bool = False,
    ) -> tuple[EquilibriumOutput, MetaRouterAux]:
        """Boucle à point fixe sur l'espace des idées Macro (`r=1` RBW + `r>=2` `read_only=True`)."""
        if k_iters < 1:
            raise ValueError(f"k_iters doit être >= 1 (reçu {k_iters})")
        g_it = k_iters if grad_iters is None else int(grad_iters)
        if g_it < 0:
            raise ValueError(f"grad_iters doit être >= 0 (reçu {g_it})")

        active_iters = min(k_iters, g_it)
        warm = k_iters - active_iters

        with contextlib.nullcontext() if g_it > 0 else torch.no_grad():
            x0 = self._resolve_init(input_ids, inputs_embeds)
            bsz = int(x0.shape[0])
            st_enc = self._run_enc(x0)
            aux = self.router(st_enc, force_z=force_z)
            pack = self._run_macro_varlen(st_enc, aux.z_t, aux.log_p, output_final_state=True)
            assert pack.s_macro is not None

            st_cur = pack.st_macro_real
            vel_b = self._chordal_vel_per_seq(st_cur, pack.u_k, pack.batch_idx, bsz)
            vel_trace: list[float] | None = (
                [float(vel_b.detach().mean().item())] if return_trace else None
            )
            vel_sq_last: Tensor | None = vel_b.pow(2).unsqueeze(1)
            vel_sq_prev: Tensor | None = None

            if k_iters > 1:
                if warm > 1:
                    if g_it > 0:
                        st_cur = st_cur.detach()
                    with torch.no_grad():
                        for _ in range(1, warm):
                            nxt = self._run_macro_read_only(
                                st_cur,
                                pack.u_k,
                                pack.s_macro,
                                pack.pos_real,
                                pack.batch_idx,
                                pack.k_max,
                            )
                            vel_b = self._chordal_vel_per_seq(nxt, st_cur, pack.batch_idx, bsz)
                            vel_sq_prev = vel_sq_last
                            vel_sq_last = vel_b.pow(2).unsqueeze(1)
                            if vel_trace is not None:
                                vel_trace.append(float(vel_b.detach().mean().item()))
                            st_cur = nxt
                    st_cur = st_cur.detach()

                start_r = max(1, warm)
                for _ in range(start_r, k_iters):
                    nxt = self._run_macro_read_only(
                        st_cur, pack.u_k, pack.s_macro, pack.pos_real, pack.batch_idx, pack.k_max
                    )
                    vel_b = self._chordal_vel_per_seq(nxt, st_cur, pack.batch_idx, bsz)
                    vel_sq_prev = vel_sq_last
                    vel_sq_last = vel_b.pow(2).unsqueeze(1)
                    if vel_trace is not None:
                        vel_trace.append(float(vel_b.detach().mean().item()))
                    st_cur = nxt

            delta_table = self._build_delta_table(st_cur, pack.u_k)
            st_dec_in = self._zoh_broadcast(st_enc, aux.z_t, delta_table)
            st_dec = self._run_dec(st_dec_in, x0)
            logits = self._readout_logits(st_dec)
            final_vel = vel_b.detach()
        eq = EquilibriumOutput(
            logits=logits,
            final_vel=final_vel,
            mean_vel_tail=float(final_vel.mean().item()),
            max_sphere_drift=max_sphere_norm_drift(st_dec),
            vel_trace=(tuple(vel_trace) if vel_trace is not None else None),
            logits_prev=None,
            vel_sq_last=vel_sq_last,
            vel_sq_prev=vel_sq_prev,
        )
        return eq, aux

    @torch.no_grad()
    def forward_adaptive(
        self,
        input_ids: Tensor | None = None,
        k_max: int = 8,
        eps_halt: float = 1e-2,
        *,
        k_min: int = 1,
        inputs_embeds: Tensor | None = None,
        force_z: Tensor | None = None,
    ) -> AdaptiveOutput:
        """Arrêt adaptatif par séquence selon la vitesse cordale `v_b^(r) < eps_halt`."""
        if k_min < 1 or k_max < k_min:
            raise ValueError(f"Bornes invalides : k_min={k_min}, k_max={k_max}")
        x0 = self._resolve_init(input_ids, inputs_embeds)
        bsz = int(x0.shape[0])
        st_enc = self._run_enc(x0)
        aux = self.router(st_enc, force_z=force_z)
        pack = self._run_macro_varlen(st_enc, aux.z_t, aux.log_p, output_final_state=True)
        assert pack.s_macro is not None

        st_cur = pack.st_macro_real
        st_frozen = st_cur.clone()
        active = torch.ones((bsz,), device=x0.device, dtype=torch.bool)
        k_used = torch.full((bsz,), k_max, device=x0.device, dtype=torch.long)
        vel_trace_list: list[Tensor] = []

        m_real = int(st_cur.shape[1])
        vel_b = self._chordal_vel_per_seq(st_cur, pack.u_k, pack.batch_idx, bsz)
        vel_trace_list.append(vel_b)
        if m_real == 0:
            k_used.fill_(1)
            active.fill_(False)
        elif k_min <= 1:
            halt_now = active & (vel_b < float(eps_halt))
            k_used = torch.where(halt_now, 1, k_used)
            active = active & (~halt_now)

        if bool(active.any().item()):
            for step in range(2, k_max + 1):
                nxt = self._run_macro_read_only(
                    st_cur, pack.u_k, pack.s_macro, pack.pos_real, pack.batch_idx, pack.k_max
                )
                vel_b = self._chordal_vel_per_seq(nxt, st_cur, pack.batch_idx, bsz)
                vel_trace_list.append(vel_b)
                if m_real > 0:
                    tok_active = active[pack.batch_idx]
                    st_frozen = torch.where(tok_active.view(1, m_real, 1, 1), nxt, st_frozen)
                st_cur = nxt
                if step >= k_min:
                    halt_now = active & (vel_b < float(eps_halt))
                    k_used = torch.where(halt_now, step, k_used)
                    active = active & (~halt_now)
                if not bool(active.any().item()):
                    break

        delta_table = self._build_delta_table(st_frozen, pack.u_k)
        st_dec_in = self._zoh_broadcast(st_enc, aux.z_t, delta_table)
        st_dec = self._run_dec(st_dec_in, x0)
        logits = self._readout_logits(st_dec)
        return AdaptiveOutput(
            logits=logits,
            k_used=k_used,
            vel_trace=torch.stack(vel_trace_list, dim=0),
            max_sphere_drift=max_sphere_norm_drift(st_dec),
        )

    def init_decode_states(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> MetaDecodeState:
        """Initialise l'état incrémental `O(1)` co-mobile exact."""
        s_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        enc_states: list[KleinGDNState] = []
        for blk in self.enc_blocks:
            assert isinstance(blk, KleinGDNBlock)
            enc_states.append(blk.mem.init_state(batch_size, device, s_dtype))
        macro_states: list[KleinGDNState] = []
        for blk in self.macro_blocks:
            assert isinstance(blk, MacroKleinGDNBlock)
            macro_states.append(blk.mem.init_state(batch_size, device, s_dtype))
        dec_states: list[KleinGDNState] = []
        for blk in self.dec_blocks:
            assert isinstance(blk, KleinGDNBlock)
            dec_states.append(blk.mem.init_state(batch_size, device, s_dtype))
        return MetaDecodeState(
            enc_states=enc_states,
            macro_states=macro_states,
            dec_states=dec_states,
            prev_h_enc=torch.zeros((batch_size, self.d_model), device=device, dtype=s_dtype),
            last_delta_m=torch.zeros(
                (batch_size, self.n_spheres, self.d_sphere), device=device, dtype=s_dtype
            ),
            router_phase=torch.zeros((batch_size,), device=device, dtype=s_dtype),
            macro_steps_total=0,
            tokens_total=0,
            last_st_macro=torch.zeros(
                (batch_size, self.n_spheres, self.d_sphere), device=device, dtype=s_dtype
            ),
            last_z_t=torch.zeros((batch_size,), device=device, dtype=torch.bool),
        )

    @torch.no_grad()
    def step_decode(
        self,
        token_ids: Tensor | None = None,
        state: MetaDecodeState | None = None,
        *,
        inputs_embeds: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, MetaDecodeState]:
        """Pas incrémental `O(1)` co-mobile exact (`0 FLOP` Macro si `z_t = 0`)."""
        if state is None:
            raise ValueError("state est requis pour step_decode")
        if (token_ids is None) == (inputs_embeds is None):
            raise ValueError("Passer exactement un argument parmi token_ids et inputs_embeds")

        if inputs_embeds is not None:
            is_single = inputs_embeds.ndim == 2
            emb_seq = inputs_embeds.unsqueeze(1) if is_single else inputs_embeds
            if int(emb_seq.shape[1]) != 1:
                raise ValueError(f"step_decode attend T=1 (reçu {tuple(inputs_embeds.shape)})")
            x0_t = self._init_embeds(emb_seq)[:, 0]
        else:
            assert token_ids is not None
            is_single = token_ids.ndim == 1
            ids = token_ids.unsqueeze(1) if is_single else token_ids
            if int(ids.shape[1]) != 1:
                raise ValueError(f"step_decode attend T=1 (reçu {tuple(token_ids.shape)})")
            x0_t = self._init_state(ids)[:, 0]

        bsz = int(x0_t.shape[0])
        wd = _work_dtype(state.last_delta_m)
        x0_use = x0_t if self.cfg.use_x0_skip else None

        st_enc_t = x0_t
        nxt_enc_states: list[KleinGDNState] = []
        for blk, pre_st in zip(self.enc_blocks, state.enc_states, strict=True):
            assert isinstance(blk, KleinGDNBlock)
            st_enc_t, nxt_st = blk.step_decode_block(st_enc_t, x0_use, pre_st)
            nxt_enc_states.append(nxt_st)

        z_t, h_enc_t, phase_next = self.router.step_decode(
            st_enc_t, state.prev_h_enc, state.router_phase
        )
        z_t_bool = z_t.bool()
        n_fired = int(z_t_bool.sum().item())
        prev_st_macro = (
            state.last_st_macro
            if state.last_st_macro is not None
            else torch.zeros(
                (bsz, self.n_spheres, self.d_sphere),
                device=x0_t.device,
                dtype=state.last_delta_m.dtype,
            )
        )

        if n_fired == 0:
            nxt_macro_states = state.macro_states
            nxt_delta_m = state.last_delta_m
            nxt_st_macro = prev_st_macro
        else:
            st_m = st_enc_t[z_t_bool]
            x0_m = st_m if self.cfg.use_x0_skip else None
            nxt_macro_states = []
            for blk, pre_st in zip(self.macro_blocks, state.macro_states, strict=True):
                assert isinstance(blk, MacroKleinGDNBlock)
                st_m, m_next = blk.step_decode_rbw(st_m, x0_m, pre_st.m_mat[z_t_bool])
                m_full = pre_st.m_mat.clone()
                m_full[z_t_bool] = m_next.to(m_full.dtype)
                nxt_macro_states.append(
                    KleinGDNState(m_mat=m_full, step=pre_st.step + 1, comoving=True)
                )
            nxt_st_macro = prev_st_macro.clone()
            nxt_st_macro[z_t_bool] = st_m.to(nxt_st_macro.dtype)
            gamma = self.gamma_macro.to(wd).view(1, self.n_spheres, 1)
            delta_act = gamma * (st_m.to(wd) - st_enc_t[z_t_bool].to(wd))
            nxt_delta_m = state.last_delta_m.clone()
            nxt_delta_m[z_t_bool] = delta_act.to(nxt_delta_m.dtype)

        st_dec_t = exp_sphere(st_enc_t, nxt_delta_m)
        nxt_dec_states: list[KleinGDNState] = []
        for blk, pre_st in zip(self.dec_blocks, state.dec_states, strict=True):
            assert isinstance(blk, KleinGDNBlock)
            st_dec_t, nxt_st = blk.step_decode_block(st_dec_t, x0_use, pre_st)
            nxt_dec_states.append(nxt_st)

        h = self._hidden_from_state(st_dec_t.unsqueeze(1))
        logits: Tensor = self.head(h)
        nxt_state = MetaDecodeState(
            enc_states=nxt_enc_states,
            macro_states=nxt_macro_states,
            dec_states=nxt_dec_states,
            prev_h_enc=h_enc_t.to(state.prev_h_enc.dtype),
            last_delta_m=nxt_delta_m,
            router_phase=phase_next.to(state.router_phase.dtype),
            macro_steps_total=state.macro_steps_total + n_fired,
            tokens_total=state.tokens_total + bsz,
            last_st_macro=nxt_st_macro,
            last_z_t=z_t_bool,
        )
        if is_single:
            return logits[:, 0, :], h[:, 0, :], nxt_state
        return logits, h, nxt_state

    # ========================================================================
    # 6. Cœur bouclé causal `Meta-Klein-GDN v3` (`forward_looped_v3` & exploration)
    # ========================================================================
    @torch.compiler.disable  # type: ignore[untyped-decorator]
    def _run_macro_looped_v3_core(
        self,
        st_enc: Tensor,
        aux: MetaRouterAux,
        *,
        r_steps: int,
        non_pad_mask: Tensor | None = None,
        operator_bank: SphericalOperatorBank | None = None,
        adaptive_stop: bool = False,
        need_states: bool = False,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        int,
        Tensor,
        dict[str, float],
        list[list[KleinGDNState]] | None,
    ]:
        """Boucle causale Macro RBW `r = 1..R` + `MultiHorizonJEPAHead` sans fuite ni graph break."""
        bsz, seq_len = int(st_enc.shape[0]), int(st_enc.shape[1])
        h, d_s = self.n_spheres, self.d_sphere
        wd = _work_dtype(st_enc)
        dev = st_enc.device
        r_target = max(1, int(r_steps))

        if non_pad_mask is not None:
            if non_pad_mask.shape != aux.z_t.shape:
                raise ValueError(
                    f"non_pad_mask doit avoir la forme {tuple(aux.z_t.shape)} (reçu {tuple(non_pad_mask.shape)})"
                )
            z_use = aux.z_t * non_pad_mask.to(device=aux.z_t.device, dtype=aux.z_t.dtype)
            denom_t: Tensor | float = non_pad_mask.detach().float().sum().clamp_min(1.0)
        else:
            z_use = aux.z_t
            denom_t = float(max(1, bsz * seq_len))

        z_bool = z_use.bool()
        k_per_seq = z_bool.sum(dim=1).to(torch.long)
        m_real = int(k_per_seq.sum().item())

        if self.jepa_v3 is not None:
            w0 = self.jepa_v3.w_pred_h[0]
            assert isinstance(w0, nn.Linear)
            zero_jepa = w0.weight.float().sum() * 0.0
        else:
            zero_jepa = st_enc.new_zeros((), dtype=torch.float32)
        zero_jepa_met = {"jepa_loss": 0.0, "jepa_pairs": 0.0}

        if m_real == 0:
            delta_bc = torch.zeros((bsz, seq_len, h, d_s), device=dev, dtype=wd)
            empty_u = torch.empty((1, 0, h, d_s), device=dev, dtype=wd)
            empty_k = torch.empty((1, 0, h), device=dev, dtype=wd)
            empty_b = torch.empty((0,), device=dev, dtype=torch.long)
            states_zero = (
                [
                    [
                        KleinGDNState(
                            m_mat=torch.zeros(
                                (bsz, h, d_s, self.cfg.d_key_macro), device=dev, dtype=wd
                            ),
                            step=0,
                            comoving=False,
                        )
                        for _ in self.macro_blocks
                    ]
                ]
                if need_states
                else None
            )
            return (
                delta_bc,
                empty_u,
                empty_u,
                empty_u,
                empty_k,
                empty_b,
                1,
                zero_jepa,
                zero_jepa_met,
                states_zero,
            )

        active_b = (k_per_seq > 0).nonzero(as_tuple=False).squeeze(-1)
        k_act = k_per_seq.index_select(0, active_b)
        n_active = int(active_b.numel())

        st_enc_u = st_enc[z_bool].to(wd).unsqueeze(0)  # [1, M_real, H, d_s], attaché à st_enc
        m_pad = _choose_bucket(m_real, self.cfg.buckets)
        pad = m_pad - m_real
        cu_active = torch.cat(
            (torch.zeros((1,), device=dev, dtype=torch.long), k_act.cumsum(dim=0)), dim=0
        )
        seq_ids_act = torch.arange(n_active, device=dev, dtype=torch.long)
        seq_id_real = torch.repeat_interleave(seq_ids_act, k_act)
        pos_real = torch.arange(m_real, device=dev, dtype=torch.long) - cu_active[seq_id_real]
        batch_idx = torch.repeat_interleave(active_b, k_act)
        cu_seqlens = (
            torch.cat((cu_active, torch.tensor([m_pad], device=dev, dtype=torch.long)), dim=0)
            if pad > 0
            else cu_active
        )
        last_idea_idx = cu_active[1:] - 1

        c_write_attached = (
            1.0 + aux.log_p[z_bool].to(wd) - aux.log_p[z_bool].detach().to(wd)
        ).unsqueeze(0)
        c_write_detached = torch.ones((1, m_real), device=dev, dtype=wd)
        gamma = self.gamma_macro.to(wd).view(1, 1, h, 1)
        sqrt_ds = math.sqrt(float(d_s))

        u_cur = st_enc_u
        kappa_cur = torch.full((1, m_real, h), sqrt_ds, device=dev, dtype=wd)
        h_cur = st_enc_u
        v_final = torch.zeros_like(st_enc_u)
        r_eff = 1
        states_by_r: list[list[KleinGDNState]] | None = [] if need_states else None
        grad_enabled = torch.is_grad_enabled()

        for r in range(1, r_target + 1):
            use_no_grad = grad_enabled and (not adaptive_stop) and (r < r_target)
            is_single_train_step = (r_target == 1) and grad_enabled and (not adaptive_stop)
            c_write_r = c_write_attached if is_single_train_step else c_write_detached

            with torch.no_grad() if use_no_grad else contextlib.nullcontext():
                st_in = u_cur.detach() if (grad_enabled and r >= 2) else u_cur
                x0_macro = st_in if self.cfg.use_x0_skip else None
                st_cur = st_in
                v_mem_norms_r: list[Tensor] = []
                states_r: list[KleinGDNState] | None = [] if need_states else None

                for blk in self.macro_blocks:
                    assert isinstance(blk, MacroKleinGDNBlock)
                    st_cur, s_act, v_norm = blk.forward_rbw_varlen(
                        st_cur,
                        x0=x0_macro,
                        pos_real=pos_real,
                        c_write=c_write_r,
                        cu_seqlens=cu_seqlens,
                        n_active=n_active,
                        m_pad=m_pad,
                        output_final_state=need_states,
                        return_v_mem_norm=True,
                    )
                    v_mem_norms_r.append(v_norm)
                    if states_r is not None:
                        assert s_act is not None
                        s_full = torch.zeros(
                            (bsz, h, d_s, self.cfg.d_key_macro), device=dev, dtype=s_act.dtype
                        ).index_copy(0, active_b, s_act)
                        states_r.append(
                            KleinGDNState(
                                m_mat=s_full,
                                step=int(k_per_seq.max().item()),
                                comoving=False,
                            )
                        )

                h_r = st_cur.to(wd)
                v_mem_norm_r = torch.stack(v_mem_norms_r, dim=0).mean(dim=0)
                v_r = gamma * (h_r - (h_r * st_enc_u).sum(dim=-1, keepdim=True) * st_enc_u)
                u_next = exp_sphere_cinf(st_enc_u, v_r)
                kappa_next = sqrt_ds * (1.0 + v_mem_norm_r.to(wd))

            if states_by_r is not None and states_r is not None:
                states_by_r.append(states_r)

            if adaptive_stop:
                u_prev_l = u_cur[0, last_idea_idx]
                u_next_l = u_next[0, last_idea_idx]
                k_prev_l = kappa_cur[0, last_idea_idx]
                k_next_l = kappa_next[0, last_idea_idx]
                df_seq = 0.5 * (
                    (k_next_l + k_prev_l) * (1.0 - (u_next_l * u_prev_l).sum(dim=-1))
                ).mean(dim=-1)
                delta_f_r = float(df_seq.max().item())
                u_cur, kappa_cur, h_cur, v_final, r_eff = u_next, kappa_next, h_r, v_r, r
                if delta_f_r < math.log(1.0 + 1.0 / float(r)):
                    break
            else:
                u_cur, kappa_cur, h_cur, v_final, r_eff = u_next, kappa_next, h_r, v_r, r

        if operator_bank is not None and operator_bank.entries:
            u_op = operator_bank.apply(u_cur[0]).unsqueeze(0)
            delta_k = log_sphere_cinf(st_enc_u[0], u_op[0])
            u_final = u_op
        else:
            delta_k = v_final[0]
            u_final = u_cur

        zero_row = torch.zeros((1, h, d_s), device=dev, dtype=wd)
        delta_table = torch.cat((zero_row, delta_k), dim=0)
        delta_bc = self._zoh_gather_delta(z_use, delta_table)

        if self.jepa_v3 is not None and r_eff >= 2:
            jepa_loss, jepa_metrics = self.jepa_v3.forward_loss(h_cur, st_enc_u, batch_idx, denom_t)
        else:
            jepa_loss, jepa_metrics = zero_jepa, zero_jepa_met

        return (
            delta_bc,
            u_final,
            h_cur,
            st_enc_u,
            kappa_cur,
            batch_idx,
            r_eff,
            jepa_loss,
            jepa_metrics,
            states_by_r,
        )

    def forward_looped_v3(
        self,
        token_ids: Tensor,
        *,
        r_steps: int | None = None,
        force_z: Tensor | None = None,
        non_pad_mask: Tensor | None = None,
        operator_bank: SphericalOperatorBank | None = None,
        adaptive_stop: bool = False,
        return_states: bool = False,
    ) -> dict[str, object]:
        """Passe complète `Meta-Klein-GDN v3` (`R` boucles RBW + `exp_sphere_cinf` + `jepa_v3`)."""
        r_target = self.cfg.r_max_v3 if r_steps is None else int(r_steps)
        if r_target < 1:
            raise ValueError(f"r_steps doit être >= 1 (reçu {r_target})")
        x0 = self._resolve_init(token_ids, None)
        st_enc = self._run_enc(x0)
        aux = self.router(st_enc, force_z=force_z)
        need_states = bool(return_states)
        (
            delta_bc,
            u_macro,
            h_macro,
            s_enc_ideas,
            kappa,
            batch_idx,
            r_eff,
            jepa_loss,
            jepa_metrics,
            states_by_r,
        ) = self._run_macro_looped_v3_core(
            st_enc,
            aux,
            r_steps=r_target,
            non_pad_mask=non_pad_mask,
            operator_bank=operator_bank,
            adaptive_stop=adaptive_stop,
            need_states=need_states,
        )
        st_dec_in = exp_sphere_cinf(st_enc, delta_bc)
        st_dec = self._run_dec(st_dec_in, x0)
        hidden = self._hidden_from_state(st_dec)
        logits: Tensor = self.head(hidden)
        return {
            "logits": logits,
            "hidden": hidden,
            "aux": aux,
            "st_enc": st_enc,
            "st_dec_in": st_dec_in,
            "u_macro": u_macro,
            "h_macro": h_macro,
            "s_enc_ideas": s_enc_ideas,
            "kappa": kappa,
            "batch_idx": batch_idx,
            "r_eff": r_eff,
            "jepa_loss": jepa_loss,
            "jepa_metrics": jepa_metrics,
            "states_by_r": states_by_r,
        }

    @torch.compiler.disable  # type: ignore[untyped-decorator]
    def _run_macro_prose_v3_core(
        self,
        st_enc: Tensor,
        aux: MetaRouterAux,
        *,
        r_steps: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Pont `@torch.compiler.disable` pour `forward_prose_v3_trunk` (retourne `jepa_pairs_t` en tenseur, `xg=0`)."""
        delta_bc, _, _, _, _, _, _, jepa_loss, jepa_metrics, _ = self._run_macro_looped_v3_core(
            st_enc,
            aux,
            r_steps=r_steps,
            adaptive_stop=False,
            need_states=False,
        )
        jepa_pairs_t = st_enc.new_tensor(jepa_metrics["jepa_pairs"], dtype=torch.float32)
        return delta_bc, jepa_loss, jepa_pairs_t

    def forward_prose_v3_trunk(
        self,
        token_ids: Tensor,
        *,
        r_steps: int = 1,
    ) -> tuple[Tensor, MetaRouterAux, Tensor, Tensor]:
        """Tronc compilable pour prose `M3` retournant `(hidden, aux, jepa_loss, jepa_pairs_t)`."""
        x0 = self._resolve_init(token_ids, None)
        st_enc = self._run_enc(x0)
        aux = self.router(st_enc)
        delta_bc, jepa_loss, jepa_pairs_t = self._run_macro_prose_v3_core(
            st_enc, aux, r_steps=r_steps
        )
        st_dec_in = exp_sphere_cinf(st_enc, delta_bc)
        st_dec = self._run_dec(st_dec_in, x0)
        hidden = self._hidden_from_state(st_dec)
        return hidden, aux, jepa_loss, jepa_pairs_t

    def init_looped_decode_states_v3(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        r_eff: int = 1,
    ) -> LoopedDecodeStateV3:
        """Initialise l'état incrémental `O(1)` co-mobile exact à `r_eff` boucles RBW."""
        r_use = max(1, int(r_eff))
        s_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        enc_states: list[KleinGDNState] = []
        for blk in self.enc_blocks:
            assert isinstance(blk, KleinGDNBlock)
            enc_states.append(blk.mem.init_state(batch_size, device, s_dtype))
        macro_states_by_r: list[list[KleinGDNState]] = []
        for _ in range(r_use):
            states_r: list[KleinGDNState] = []
            for blk in self.macro_blocks:
                assert isinstance(blk, MacroKleinGDNBlock)
                states_r.append(blk.mem.init_state(batch_size, device, s_dtype))
            macro_states_by_r.append(states_r)
        dec_states: list[KleinGDNState] = []
        for blk in self.dec_blocks:
            assert isinstance(blk, KleinGDNBlock)
            dec_states.append(blk.mem.init_state(batch_size, device, s_dtype))
        return LoopedDecodeStateV3(
            enc_states=enc_states,
            macro_states_by_r=macro_states_by_r,
            dec_states=dec_states,
            prev_h_enc=torch.zeros((batch_size, self.d_model), device=device, dtype=s_dtype),
            last_delta_m=torch.zeros(
                (batch_size, self.n_spheres, self.d_sphere), device=device, dtype=s_dtype
            ),
            last_st_macro=torch.zeros(
                (batch_size, self.n_spheres, self.d_sphere), device=device, dtype=s_dtype
            ),
            last_kappa=torch.full(
                (batch_size, self.n_spheres),
                math.sqrt(float(self.d_sphere)),
                device=device,
                dtype=s_dtype,
            ),
            last_z_t=torch.zeros((batch_size,), device=device, dtype=torch.bool),
            router_phase=torch.zeros((batch_size,), device=device, dtype=s_dtype),
            r_eff=r_use,
            macro_steps_total=0,
            tokens_total=0,
            last_st_macro_raw=torch.zeros(
                (batch_size, self.n_spheres, self.d_sphere), device=device, dtype=s_dtype
            ),
        )

    @torch.no_grad()
    def step_decode_looped_v3(
        self,
        token_ids: Tensor | None = None,
        state: LoopedDecodeStateV3 | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        operator_bank: SphericalOperatorBank | None = None,
    ) -> tuple[Tensor, Tensor, LoopedDecodeStateV3]:
        """Pas incrémental `O(1)` co-mobile exact à `r_eff` états RBW indépendants."""
        if state is None:
            raise ValueError("state est requis pour step_decode_looped_v3")
        if (token_ids is None) == (inputs_embeds is None):
            raise ValueError("Passer exactement un argument parmi token_ids et inputs_embeds")

        if inputs_embeds is not None:
            is_single = inputs_embeds.ndim == 2
            emb_seq = inputs_embeds.unsqueeze(1) if is_single else inputs_embeds
            if int(emb_seq.shape[1]) != 1:
                raise ValueError(
                    f"step_decode_looped_v3 attend T=1 (reçu {tuple(inputs_embeds.shape)})"
                )
            x0_t = self._init_embeds(emb_seq)[:, 0]
        else:
            assert token_ids is not None
            is_single = token_ids.ndim == 1
            ids = token_ids.unsqueeze(1) if is_single else token_ids
            if int(ids.shape[1]) != 1:
                raise ValueError(
                    f"step_decode_looped_v3 attend T=1 (reçu {tuple(token_ids.shape)})"
                )
            x0_t = self._init_state(ids)[:, 0]

        bsz = int(x0_t.shape[0])
        wd = _work_dtype(state.last_delta_m)
        x0_use = x0_t if self.cfg.use_x0_skip else None

        st_enc_t = x0_t
        nxt_enc_states: list[KleinGDNState] = []
        for blk, pre_st in zip(self.enc_blocks, state.enc_states, strict=True):
            assert isinstance(blk, KleinGDNBlock)
            st_enc_t, nxt_st = blk.step_decode_block(st_enc_t, x0_use, pre_st)
            nxt_enc_states.append(nxt_st)

        z_t, h_enc_t, phase_next = self.router.step_decode(
            st_enc_t, state.prev_h_enc, state.router_phase
        )
        z_t_bool = z_t.bool()
        n_fired = int(z_t_bool.sum().item())

        prev_raw = (
            state.last_st_macro_raw if state.last_st_macro_raw is not None else state.last_st_macro
        )
        if n_fired == 0:
            nxt_macro_states_by_r = state.macro_states_by_r
            nxt_delta_m = state.last_delta_m
            nxt_st_macro = state.last_st_macro
            nxt_st_macro_raw = prev_raw
            nxt_kappa = state.last_kappa
        else:
            st_enc_act = st_enc_t[z_t_bool].to(wd)
            u_cur = st_enc_act
            gamma = self.gamma_macro.to(wd).view(1, self.n_spheres, 1)
            sqrt_ds = math.sqrt(float(self.d_sphere))
            v_r = torch.zeros_like(st_enc_act)
            kappa_act = torch.full((n_fired, self.n_spheres), sqrt_ds, device=x0_t.device, dtype=wd)
            nxt_macro_states_by_r = []

            for r_idx in range(state.r_eff):
                h_cur = u_cur
                x0_m = h_cur if self.cfg.use_x0_skip else None
                nxt_macro_r: list[KleinGDNState] = []
                v_mem_norms_r: list[Tensor] = []
                for blk, pre_st in zip(
                    self.macro_blocks, state.macro_states_by_r[r_idx], strict=True
                ):
                    assert isinstance(blk, MacroKleinGDNBlock)
                    h_cur, m_next, v_norm = blk.step_decode_rbw(
                        h_cur, x0_m, pre_st.m_mat[z_t_bool], return_v_mem_norm=True
                    )
                    m_full = pre_st.m_mat.clone()
                    m_full[z_t_bool] = m_next.to(m_full.dtype)
                    nxt_macro_r.append(
                        KleinGDNState(m_mat=m_full, step=pre_st.step + 1, comoving=True)
                    )
                    v_mem_norms_r.append(v_norm)
                nxt_macro_states_by_r.append(nxt_macro_r)
                v_mem_mean = torch.stack(v_mem_norms_r, dim=0).mean(dim=0).to(wd)
                h_f = h_cur.to(wd)
                v_r = gamma * (h_f - (h_f * st_enc_act).sum(dim=-1, keepdim=True) * st_enc_act)
                u_cur = exp_sphere_cinf(st_enc_act, v_r)
                kappa_act = sqrt_ds * (1.0 + v_mem_mean)

            nxt_st_macro_raw = prev_raw.clone()
            nxt_st_macro_raw[z_t_bool] = u_cur.to(nxt_st_macro_raw.dtype)

            if operator_bank is not None and operator_bank.entries:
                u_final_act = operator_bank.apply(u_cur)
                delta_act = log_sphere_cinf(st_enc_act, u_final_act)
            else:
                u_final_act = u_cur
                delta_act = v_r

            nxt_st_macro = state.last_st_macro.clone()
            nxt_st_macro[z_t_bool] = u_final_act.to(nxt_st_macro.dtype)
            nxt_delta_m = state.last_delta_m.clone()
            nxt_delta_m[z_t_bool] = delta_act.to(nxt_delta_m.dtype)
            nxt_kappa = state.last_kappa.clone()
            nxt_kappa[z_t_bool] = kappa_act.to(nxt_kappa.dtype)

        st_dec_t = exp_sphere_cinf(st_enc_t.to(wd), nxt_delta_m)
        nxt_dec_states: list[KleinGDNState] = []
        for blk, pre_st in zip(self.dec_blocks, state.dec_states, strict=True):
            assert isinstance(blk, KleinGDNBlock)
            st_dec_t, nxt_st = blk.step_decode_block(st_dec_t, x0_use, pre_st)
            nxt_dec_states.append(nxt_st)

        h = self._hidden_from_state(st_dec_t.unsqueeze(1))
        logits: Tensor = self.head(h)
        nxt_state = LoopedDecodeStateV3(
            enc_states=nxt_enc_states,
            macro_states_by_r=nxt_macro_states_by_r,
            dec_states=nxt_dec_states,
            prev_h_enc=h_enc_t.to(state.prev_h_enc.dtype),
            last_delta_m=nxt_delta_m,
            last_st_macro=nxt_st_macro,
            last_kappa=nxt_kappa,
            last_z_t=z_t_bool,
            router_phase=phase_next.to(state.router_phase.dtype),
            r_eff=state.r_eff,
            macro_steps_total=state.macro_steps_total + n_fired,
            tokens_total=state.tokens_total + bsz,
            last_st_macro_raw=nxt_st_macro_raw,
        )
        if is_single:
            return logits[:, 0, :], h[:, 0, :], nxt_state
        return logits, h, nxt_state

    @torch.no_grad()
    def prefill_looped_v3_states(
        self,
        token_ids: Tensor,
        *,
        r_steps: int | None = None,
        operator_bank: SphericalOperatorBank | None = None,
        adaptive_stop: bool = False,
        state_dtype: torch.dtype = torch.float32,
    ) -> tuple[Tensor, Tensor, LoopedDecodeStateV3]:
        """Préremplissage parallèle exact `O(T/C)` retournant `(logits, hidden, LoopedDecodeStateV3)`."""
        was_tr = self.training
        self.eval()
        try:
            r_target = self.cfg.r_max_v3 if r_steps is None else max(1, int(r_steps))
            x0 = self._resolve_init(token_ids, None)
            bsz, seq_len = int(x0.shape[0]), int(x0.shape[1])
            dev = x0.device
            s_dtype = torch.float64 if state_dtype == torch.float64 else torch.float32
            wd = _work_dtype(x0)
            x0_use = x0 if self.cfg.use_x0_skip else None

            st_enc = x0
            enc_states: list[KleinGDNState] = []
            for blk in self.enc_blocks:
                assert isinstance(blk, KleinGDNBlock)
                st_enc, ms_enc = blk.forward_with_state(st_enc, x0=x0_use, need_final_state=True)
                assert ms_enc is not None
                cm_enc = blk.mem.prefill_to_comoving(ms_enc)
                enc_states.append(
                    KleinGDNState(m_mat=cm_enc.m_mat.to(s_dtype), step=cm_enc.step, comoving=True)
                )
            st_enc = st_enc.float()

            aux = self.router(st_enc)
            phi = torch.cumsum(aux.p_t.to(wd), dim=1)
            router_phase = (phi[:, -1] - torch.floor(phi[:, -1])).to(s_dtype)
            prev_h_enc = st_enc[:, -1].reshape(bsz, self.d_model).to(s_dtype)

            (
                delta_bc,
                u_final,
                _,
                _,
                kappa_cur,
                _,
                r_eff,
                _,
                _,
                states_by_r_lab,
            ) = self._run_macro_looped_v3_core(
                st_enc,
                aux,
                r_steps=r_target,
                non_pad_mask=None,
                operator_bank=operator_bank,
                adaptive_stop=adaptive_stop,
                need_states=True,
            )
            assert states_by_r_lab is not None

            z_bool = aux.z_t.bool()
            k_per_seq = z_bool.sum(dim=1).to(torch.long)
            active_b = (k_per_seq > 0).nonzero(as_tuple=False).squeeze(-1)
            k_act = k_per_seq.index_select(0, active_b)
            n_fired_tot = int(k_per_seq.sum().item())

            macro_states_by_r: list[list[KleinGDNState]] = []
            for states_r in states_by_r_lab:
                comov_r: list[KleinGDNState] = []
                for blk, ms_m in zip(self.macro_blocks, states_r, strict=True):
                    assert isinstance(blk, MacroKleinGDNBlock)
                    m_full = ms_m.m_mat.to(wd).clone()
                    if int(active_b.numel()) > 0 and blk.mem.d_rot > 0:
                        pos_last = (k_act - 1).clamp_min(0).to(wd)
                        cos_p, sin_p = blk.mem._rot_cos_sin(pos_last, wd)  # [1, n_act, H, n_pairs]
                        m_act_rot = _rotate_state_right(
                            m_full.index_select(0, active_b),
                            cos_p[0].unsqueeze(2),
                            sin_p[0].unsqueeze(2),
                        )
                        m_full = m_full.index_copy(0, active_b, m_act_rot)
                    comov_r.append(
                        KleinGDNState(m_mat=m_full.to(s_dtype), step=ms_m.step, comoving=True)
                    )
                macro_states_by_r.append(comov_r)

            st_dec_in = exp_sphere_cinf(st_enc, delta_bc)
            st_dec = st_dec_in
            dec_states: list[KleinGDNState] = []
            for blk in self.dec_blocks:
                assert isinstance(blk, KleinGDNBlock)
                st_dec, ms_dec = blk.forward_with_state(st_dec, x0=x0_use, need_final_state=True)
                assert ms_dec is not None
                cm_dec = blk.mem.prefill_to_comoving(ms_dec)
                dec_states.append(
                    KleinGDNState(m_mat=cm_dec.m_mat.to(s_dtype), step=cm_dec.step, comoving=True)
                )
            st_dec = st_dec.float()
            hidden = self._hidden_from_state(st_dec)
            logits: Tensor = self.head(hidden)

            last_st_macro = torch.zeros(
                (bsz, self.n_spheres, self.d_sphere), device=dev, dtype=s_dtype
            )
            last_kappa = torch.full(
                (bsz, self.n_spheres),
                math.sqrt(float(self.d_sphere)),
                device=dev,
                dtype=s_dtype,
            )
            if int(active_b.numel()) > 0 and int(u_final.shape[1]) > 0:
                last_idx = k_act.cumsum(dim=0) - 1
                last_st_macro = last_st_macro.index_copy(
                    0, active_b, u_final[0].index_select(0, last_idx).to(s_dtype)
                )
                last_kappa = last_kappa.index_copy(
                    0, active_b, kappa_cur[0].index_select(0, last_idx).to(s_dtype)
                )

            st_out = LoopedDecodeStateV3(
                enc_states=enc_states,
                macro_states_by_r=macro_states_by_r,
                dec_states=dec_states,
                prev_h_enc=prev_h_enc,
                last_delta_m=delta_bc[:, -1].to(s_dtype),
                last_st_macro=last_st_macro,
                last_kappa=last_kappa,
                last_z_t=z_bool[:, -1],
                router_phase=router_phase,
                r_eff=int(r_eff),
                macro_steps_total=n_fired_tot,
                tokens_total=bsz * seq_len,
                last_st_macro_raw=last_st_macro.clone(),
            )
            return logits, hidden, st_out
        finally:
            self.train(was_tr)

    @torch.no_grad()
    def explore_latent_basins_v3(
        self,
        st_ctx: LoopedDecodeStateV3,
        *,
        operator_bank: SphericalOperatorBank | None = None,
        k_particles: int = K_EXPLORE_V3,
    ) -> tuple[list[Tensor], list[int]]:
        """Génère `K` particules (MAP exact + opérateurs exacts Macro->Micro_dec + tangentes relaxées)."""
        k_tgt = max(1, int(k_particles))
        wd = _work_dtype(st_ctx.last_st_macro)
        dev = st_ctx.last_st_macro.device
        raw_cand = (
            st_ctx.last_st_macro_raw[0].to(wd)
            if st_ctx.last_st_macro_raw is not None
            else st_ctx.last_st_macro[0].to(wd)
        )
        if float(raw_cand.norm().item()) < 1e-6:
            raw_cand = normalize_spheres(
                st_ctx.prev_h_enc[:1].to(wd), self.n_spheres, self.d_sphere
            )[0]
        u_base_raw = F.normalize(raw_cand, p=2.0, dim=-1, eps=1e-12)

        map_cand = st_ctx.last_st_macro[0].to(wd)
        if float(map_cand.norm().item()) < 1e-6:
            u_map = u_base_raw
        else:
            u_map = F.normalize(map_cand, p=2.0, dim=-1, eps=1e-12)
        kappa_0 = st_ctx.last_kappa[0].to(wd).clamp_min(1.0)

        # Opérateurs sphériques gardés exactement dans l'espace Macro -> Micro_dec
        # (particule 1 = composition simultanée apply(), suivie des images top-k individuelles).
        op_particles: list[Tensor] = []
        if operator_bank is not None and operator_bank.entries and k_tgt > 1:
            u_comp = F.normalize(operator_bank.apply(u_base_raw).to(wd), p=2.0, dim=-1, eps=1e-12)
            op_particles.append(u_comp)
            if 1 + len(op_particles) < k_tgt:
                for img in operator_bank.top_operator_images(
                    u_base_raw, k_tgt - 1 - len(op_particles)
                ):
                    op_particles.append(F.normalize(img.to(wd), p=2.0, dim=-1, eps=1e-12))

        tan_particles: list[Tensor] = []
        if 1 + len(op_particles) < k_tgt:
            gen = torch.Generator(device=dev).manual_seed(0)
            tan_basis: list[Tensor] = []
            amp = (2.0 / torch.sqrt(kappa_0)).unsqueeze(-1)
            while 1 + len(op_particles) + len(tan_particles) < k_tgt:
                raw = torch.randn(u_map.shape, device=dev, dtype=wd, generator=gen)
                raw = raw - (raw * u_map).sum(dim=-1, keepdim=True) * u_map
                for prev_d in tan_basis:
                    raw = raw - (raw * prev_d).sum(dim=-1, keepdim=True) * prev_d
                d_unit = F.normalize(raw, p=2.0, dim=-1, eps=1e-12)
                tan_basis.append(d_unit)
                tan_particles.append(exp_sphere_cinf(u_map, amp * d_unit))

        relaxed_tan: list[Tensor] = []
        if tan_particles:
            u_tan_batch = torch.stack(tan_particles, dim=0)  # [K_tan, H, d_s]
            k_tan = int(u_tan_batch.shape[0])
            r_relax = min(len(st_ctx.macro_states_by_r), self.cfg.r_max_v3)
            u_tan_cur = u_tan_batch
            if r_relax > 0:
                gamma = self.gamma_macro.to(wd).view(1, self.n_spheres, 1)
                for r_idx in range(r_relax):
                    h_cur = u_tan_cur
                    x0_m = h_cur if self.cfg.use_x0_skip else None
                    for blk, pre_st in zip(
                        self.macro_blocks, st_ctx.macro_states_by_r[r_idx], strict=True
                    ):
                        assert isinstance(blk, MacroKleinGDNBlock)
                        m_k = pre_st.m_mat[:1].expand(k_tan, -1, -1, -1)
                        h_cur, _ = blk.step_decode_rbw(h_cur, x0_m, m_k)
                    h_f = h_cur.to(wd)
                    v_r = gamma * (
                        h_f - (h_f * u_tan_batch).sum(dim=-1, keepdim=True) * u_tan_batch
                    )
                    u_tan_cur = exp_sphere_cinf(u_tan_batch, v_r)
            relaxed_tan = [u_tan_cur[i] for i in range(k_tan)]

        u_cur = torch.stack([u_map, *op_particles, *relaxed_tan], dim=0)
        k_tot = int(u_cur.shape[0])

        # Déduplication géodésique au plancher thermique vMF de 1 nat
        survivors: list[tuple[int, Tensor]] = [(0, u_cur[0])]
        for k_idx in range(1, k_tot):
            u_k = u_cur[k_idx]
            min_kl = min(
                float((kappa_0 * (1.0 - (u_rep * u_k).sum(dim=-1))).mean().item())
                for _, u_rep in survivors
            )
            if min_kl >= 1.0:
                survivors.append((k_idx, u_k))

        out_dtype = (
            st_ctx.last_st_macro.dtype
            if st_ctx.last_st_macro.dtype in (torch.float32, torch.float64)
            else wd
        )
        if len(survivors) == 1:
            return [survivors[0][1].to(out_dtype)], [survivors[0][0]]

        u_first = survivors[0][1]
        best_div = max(
            survivors[1:],
            key=lambda item: float((1.0 - (u_first * item[1]).sum(dim=-1)).mean().item()),
        )
        return [u_first.to(out_dtype), best_div[1].to(out_dtype)], [survivors[0][0], best_div[0]]
