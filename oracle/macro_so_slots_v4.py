"""Noyau géométrique & consolidation `Chantier #2 v4` (`Meta-Klein v4.1` + `SO(d_s)` + `EVOI` + `S2`).

Implémente les Jalons 2.1, 2.2 et 2.3 au-dessus de `oracle/meta_klein_v4.py` selon la
spécification gelée et auditée `reviews/chantier2_v4_neon_audit.md` (§1, §2, §4, §5.1) :
  - `CayleyRank2SOSlots` : composition séquentielle exacte de `K_op = 4` rotations de
    Cayley rang-2 dans `SO(d_s)` (FP32 strict sous `autocast(enabled=False)`), zéro
    singularité `0/0` (même `u_m = v_m` ou `u_m = 0`), initialisation anti-point-selle.
  - `MetaKleinV4AgentLM` : encapsule `MetaKleinV4LM` (`2 Enc + 8 Macro + 2 Dec`), ajoute
    `CayleyRank2SOSlots` et la récurrence contractive `A.2` cantonnée à `Macro[4..7]`,
    perte Banach-hinge exacte, cache préfixe `S2` 100 % exact (`extract_frozen_prefix`,
    `forward_from_cached_prefix`), et mode incrémental `O(1)` (`init_decode_states`,
    `step_decode`) avec `R_max` états monoïdes distincts pour `Macro[4..7]`.
  - `EpistemicRepulsiveEVOI` : `K = 8` particules (`k=1` gloutonne, `k=2..8` à plancher
    `sqrt(max(H_0, 0.30))` + directions tangentes orthogonales Gram-Schmidt + Diverse Beam
    `lambda_div = 0.6`), probabilité tempérée au niveau des logits token (`Kraft = 1` exact),
    postérieur exact avec masse résiduelle `q_other` (`rho_ok = 0.10`, plancher `1e-6`),
    et sélection `EVOI(x) >= 0` (Blackwell) à `q` gelé.
  - `SelectiveS2FisherConsolidator` : gèle `emb, Enc, RG_down, Macro[0..3], Dec, head`,
    dégèle uniquement `Macro[4..7] + CayleyRank2SOSlots + macro_up + cross_read`, pré-cache
    le préfixe en `no_grad()`, tranche `lm_head` sur `targets != -100`, et applique Fisher-Rao
    Natural SGD projeté avec backtracking monotone et revert strict (`BWT >= 0`).
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from oracle.meta_klein_v4 import (
    MetaKleinV4Config,
    MetaKleinV4LM,
    MonoidLayerDecodeState,
    SphericalVMFMonoidBlock,
    SphericalVMFMonoidLayer,
    _inv_softplus,
    _tensor_nbytes,
    _work_dtype,
    monoid_scan,
    normalize_spheres,
    retract_gnomonic,
)
from oracle.vmf_monoid_flash_triton import (
    TRITON_AVAILABLE,
    flash_vmf_monoid_read,
    fused_vmf_chunk_write_prep,
)
from torch import Tensor, nn

_EPS_NORM = 1e-12
_EPS_SLOT = 1e-8
_MONOID_EPS_NORM = 1e-5
_MONOID_SLOT_Z_THRESH = 1e-5
_MONOID_NEG_INF = -math.inf


def _use_bf16_tc_prefill(t: Tensor, wd: torch.dtype) -> bool:
    """Active les Tensor Cores BF16 sur CUDA autocast en cohérence avec `forward_monoid`."""
    return bool(t.is_cuda and wd == torch.float32 and torch.is_autocast_enabled("cuda"))


def _tc_matmul_prefill(a: Tensor, b: Tensor, use_bf16: bool) -> Tensor:
    """Produit matriciel aligné sur `_tc_matmul` de `meta_klein_v4`."""
    if use_bf16:
        return torch.matmul(a.to(torch.bfloat16), b.to(torch.bfloat16)).float()
    return torch.matmul(a, b)


# ============================================================================
# 1. Slots Isométriques `CayleyRank2SOSlots` dans `SO(d_s)^H` (§1 audit)
# ============================================================================
class CayleyRank2SOSlots(nn.Module):
    """Composition séquentielle exacte de `K_op` rotations de Cayley rang-2 dans `SO(d_s)^H`."""

    def __init__(
        self,
        n_heads: int,
        d_sphere: int,
        *,
        k_op: int = 4,
        kappa_init: float = 4.0,
        gamma_init: float = 0.02,
        seed: int = 17,
    ) -> None:
        super().__init__()
        if n_heads < 1 or d_sphere < 2 or k_op < 1:
            raise ValueError(
                f"Dimensions invalides : n_heads={n_heads}, d_sphere={d_sphere}, k_op={k_op}"
            )
        self.n_heads = int(n_heads)
        self.d_sphere = int(d_sphere)
        self.k_op = int(k_op)

        self.k_raw = nn.Parameter(torch.empty((n_heads, k_op, d_sphere), dtype=torch.float32))
        self.u_raw = nn.Parameter(torch.empty((n_heads, k_op, d_sphere), dtype=torch.float32))
        self.v_raw = nn.Parameter(torch.empty((n_heads, k_op, d_sphere), dtype=torch.float32))
        # Alternance (-1)^m * 0.02 (sans point selle à l'étape 0)
        signs = torch.tensor(
            [((-1.0) ** m) * float(gamma_init) for m in range(k_op)],
            dtype=torch.float32,
        )
        self.gamma = nn.Parameter(signs.unsqueeze(0).expand(n_heads, k_op).clone())
        self.raw_kappa = nn.Parameter(
            _inv_softplus(torch.full((n_heads,), float(kappa_init) - 1e-2, dtype=torch.float32))
        )

        self._init_orthogonal_anti_saddle(seed=seed)

    def _init_orthogonal_anti_saddle(self, *, seed: int) -> None:
        """Initialise `(k_m, u_m, v_m)` orthogonaux unitaires par tête sans symétrie dégénérée."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        h, k_op, ds = self.n_heads, self.k_op, self.d_sphere
        with torch.no_grad():
            for head_idx in range(h):
                if ds >= 3 * k_op:
                    mat = torch.randn((ds, 3 * k_op), generator=gen, dtype=torch.float64)
                    q_mat, r_mat = torch.linalg.qr(mat, mode="reduced")
                    diag_s = torch.sign(torch.diag(r_mat))
                    diag_s = torch.where(diag_s == 0.0, torch.ones_like(diag_s), diag_s)
                    q_mat = (q_mat * diag_s.unsqueeze(0)).T  # [3*K_op, ds]
                    self.k_raw[head_idx].copy_(q_mat[0:k_op].float())
                    self.u_raw[head_idx].copy_(q_mat[k_op : 2 * k_op].float())
                    self.v_raw[head_idx].copy_(q_mat[2 * k_op : 3 * k_op].float())
                else:
                    for m in range(k_op):
                        if ds >= 3:
                            mat = torch.randn((ds, 3), generator=gen, dtype=torch.float64)
                            q_mat, r_mat = torch.linalg.qr(mat, mode="reduced")
                            diag_s = torch.sign(torch.diag(r_mat))
                            diag_s = torch.where(diag_s == 0.0, torch.ones_like(diag_s), diag_s)
                            q_mat = (q_mat * diag_s.unsqueeze(0)).T  # [3, ds]
                            self.k_raw[head_idx, m].copy_(q_mat[0].float())
                            self.u_raw[head_idx, m].copy_(q_mat[1].float())
                            self.v_raw[head_idx, m].copy_(q_mat[2].float())
                        else:
                            vecs = F.normalize(
                                torch.randn((3, ds), generator=gen, dtype=torch.float64),
                                p=2.0,
                                dim=-1,
                            )
                            self.k_raw[head_idx, m].copy_(vecs[0].float())
                            self.u_raw[head_idx, m].copy_(vecs[1].float())
                            self.v_raw[head_idx, m].copy_(vecs[2].float())

    def no_weight_decay_parameters(self) -> list[nn.Parameter]:
        """Retourne les paramètres géodésiques exemptés de weight decay (`wd = 0.0`)."""
        return [self.k_raw, self.u_raw, self.v_raw, self.gamma, self.raw_kappa]

    def _safe_unit_or_zero(self, raw: Tensor, wd: torch.dtype) -> Tensor:
        """Normalisation lisse `x / sqrt(||x||^2 + eps)` sans singularité en `x = 0`."""
        rf = raw.to(wd)
        return rf / torch.sqrt((rf * rf).sum(dim=-1, keepdim=True) + _EPS_SLOT)

    def forward(self, z: Tensor) -> Tensor:
        """Applique `R(z) = z^{(K_op)} in SO(d_s)^H` sur `z [..., H, d_s]` en FP32 strict."""
        if z.ndim < 2 or int(z.shape[-2]) != self.n_heads or int(z.shape[-1]) != self.d_sphere:
            raise ValueError(
                f"Forme attendue [..., {self.n_heads}, {self.d_sphere}], reçu {tuple(z.shape)}"
            )
        wd = _work_dtype(z)
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            z0 = z.to(wd)
            k_hat = self._safe_unit_or_zero(self.k_raw, wd)  # [H, K, ds]
            u_hat = self._safe_unit_or_zero(self.u_raw, wd)  # [H, K, ds]
            v_hat = self._safe_unit_or_zero(self.v_raw, wd)  # [H, K, ds]
            kappa = F.softplus(self.raw_kappa.to(wd)) + 1e-2  # [H]
            gamma = self.gamma.to(wd)  # [H, K]

            # Routage unique à l'entrée z^(0)
            dots_k = torch.einsum("...hd,hmd->...hm", z0, k_hat)
            logits_route = kappa.unsqueeze(-1) * dots_k
            w_m = F.softmax(logits_route, dim=-1)  # [..., H, K]
            c_all = w_m * gamma  # [..., H, K]

            # Composition séquentielle exacte dans SO(d_s) pour m = 1..K_op
            z_cur = z0
            for m in range(self.k_op):
                u_m = u_hat[:, m, :]  # [H, ds]
                v_m = v_hat[:, m, :]  # [H, ds]
                c_m = c_all[..., m]  # [..., H]

                uu = (u_m * u_m).sum(dim=-1)  # [H]
                vv = (v_m * v_m).sum(dim=-1)  # [H]
                uv = (u_m * v_m).sum(dim=-1)  # [H]

                uz = torch.einsum("...hd,hd->...h", z_cur, u_m)
                vz = torch.einsum("...hd,hd->...h", z_cur, v_m)

                c2 = c_m * c_m
                det_uv = (uu * vv - uv * uv).clamp_min(0.0)
                delta = 1.0 + c2 * det_uv  # >= 1 toujours (Cauchy-Schwarz)

                alpha = (c_m * vz + c2 * (uv * vz - vv * uz)) / delta
                beta = (-c_m * uz + c2 * (uv * uz - uu * vz)) / delta

                z_cur = z_cur + 2.0 * (alpha.unsqueeze(-1) * u_m + beta.unsqueeze(-1) * v_m)

        return z_cur.to(z.dtype)

    @torch.no_grad()
    def matrix_representation(self, head_idx: int, z_ref: Tensor) -> Tensor:
        """Construit la matrice orthogonale exacte `R_h in SO(d_s)` associée au routage sur `z_ref`."""
        wd = _work_dtype(z_ref)
        ds = self.d_sphere
        dev = z_ref.device
        z_h = z_ref.to(wd)
        if z_h.ndim > 1:
            z_h = z_h.reshape(-1, ds)[0]

        k_hat = self._safe_unit_or_zero(self.k_raw[head_idx], wd).to(dev)
        u_hat = self._safe_unit_or_zero(self.u_raw[head_idx], wd).to(dev)
        v_hat = self._safe_unit_or_zero(self.v_raw[head_idx], wd).to(dev)
        kappa = (F.softplus(self.raw_kappa[head_idx].to(wd)) + 1e-2).to(dev)
        gamma = self.gamma[head_idx].to(wd).to(dev)

        w_m = F.softmax(kappa * torch.matmul(k_hat, z_h), dim=-1)
        c_all = w_m * gamma

        eye = torch.eye(ds, device=dev, dtype=wd)
        r_tot = eye.clone()
        for m in range(self.k_op):
            u_m = u_hat[m]
            v_m = v_hat[m]
            c_m = c_all[m]
            b_m = c_m * (torch.outer(u_m, v_m) - torch.outer(v_m, u_m))
            r_m = torch.linalg.solve(eye - b_m, eye + b_m)
            r_tot = r_m @ r_tot
        return r_tot


# ============================================================================
# 2. `MetaKleinV4AgentLM` : Slots `SO(d_s)` + Récurrence `A.2` sur `Macro[4..7]`
# ============================================================================
@dataclass(frozen=True)
class MetaKleinV4AgentConfig:
    """Configuration complète de `MetaKleinV4AgentLM` (presets `~10.7M` PySynth & `~12M` ToolBench)."""

    base: MetaKleinV4Config
    k_op: int = 4
    beta_inj: float = 0.15
    alpha_contr: float = 0.5
    gamma_banach: float = 0.80
    delta_free: float = 1e-3
    lambda_fp: float = 0.05
    r_max: int = 3
    c_step: float = 1e-3
    stochastic_bptt: bool = True

    @classmethod
    def pysynth_10m(
        cls, vocab_size: int = 384, *, use_triton: bool = True
    ) -> MetaKleinV4AgentConfig:
        """Preset `~10.72M` iso-paramètres avec `ModdedNanoGPTCore` pour `PySynth-Repair`."""
        base = MetaKleinV4Config(
            vocab_size=vocab_size,
            d_model=320,
            n_heads=5,  # d_s = 64 exact pour ETF
            l_enc=2,
            l_macro=8,
            l_dec=2,
            d_ff=392,
            chunk_size=32,
            n_slots=64,
            r_steps=1,
            use_triton=use_triton,
        )
        return cls(base=base)

    @classmethod
    def realpy_12m(
        cls, vocab_size: int = 2048, *, use_triton: bool = True
    ) -> MetaKleinV4AgentConfig:
        """Preset `~12.01M` iso-paramètres pour `RealPyToolBench-v1`."""
        base = MetaKleinV4Config(
            vocab_size=vocab_size,
            d_model=320,
            n_heads=5,
            l_enc=2,
            l_macro=8,
            l_dec=2,
            d_ff=416,
            chunk_size=32,
            n_slots=64,
            r_steps=1,
            use_triton=use_triton,
        )
        return cls(base=base)

    @classmethod
    def smoke_cpu(cls, vocab_size: int = 384) -> MetaKleinV4AgentConfig:
        """Preset léger `< 5 s` CPU pour tests `N0` et `--smoke-cpu`."""
        base = MetaKleinV4Config(
            vocab_size=vocab_size,
            d_model=64,
            n_heads=4,
            l_enc=2,
            l_macro=8,
            l_dec=2,
            d_ff=64,
            chunk_size=16,
            n_slots=16,
            r_steps=1,
            use_triton=False,
        )
        return cls(base=base, r_max=3)


@dataclass(frozen=True)
class AgentV4DecodeState:
    """État incrémental `O(1)` complet avec `R_max` états monoïdes distincts pour `Macro[4..7]`."""

    enc_states: list[MonoidLayerDecodeState]
    macro_low_states: list[MonoidLayerDecodeState]
    macro_high_states: list[list[MonoidLayerDecodeState]]  # [r_max][n_high]
    dec_states: list[MonoidLayerDecodeState]
    prev_even_x_enc: Tensor
    last_z_macro_out: Tensor
    macro_snapshot: Tensor
    has_macro_snapshot: bool
    step_idx: int


@dataclass(frozen=True)
class AgentV4Output:
    """Sortie structurée de `MetaKleinV4AgentLM.forward_with_aux`."""

    logits: Tensor
    x_dec: Tensor
    z_1: Tensor
    z_macro_0_3: Tensor
    z_out: Tensor
    l_bal: Tensor
    l_jepa: Tensor
    l_contract: Tensor
    r_used: int
    max_kraft_err: float


def _layer_state_nbytes(st: MonoidLayerDecodeState) -> int:
    return (
        _tensor_nbytes(st.prev_x)
        + _tensor_nbytes(st.s_mem_b2)
        + _tensor_nbytes(st.s_mem_b1)
        + _tensor_nbytes(st.prev_k)
        + _tensor_nbytes(st.prev_v)
        + _tensor_nbytes(st.prev_l_tot)
        + _tensor_nbytes(st.curr_k)
        + _tensor_nbytes(st.curr_v)
        + _tensor_nbytes(st.curr_l_pref)
        + _tensor_nbytes(st.curr_b_state)
    )


def _prefill_monoid_layer(
    layer: SphericalVMFMonoidLayer,
    x: Tensor,
    *,
    return_scan_state: bool = False,
) -> tuple[Tensor, MonoidLayerDecodeState, Tensor | None]:
    """Exécute `layer` UNE seule fois en préfill pour `(u_attn, layer_state, s_scan)`.

    Algébriquement identique à `layer.forward(x)` + construction de `MonoidLayerDecodeState`
    sans jamais recalculer les projections Q/K/V, le routage vMF ou `monoid_scan`.
    """
    bsz, seq_len, n_heads, d_s = x.shape
    c_sz = layer.chunk_size
    n_slots = layer.n_slots
    wd = torch.float64 if x.dtype == torch.float64 else torch.float32

    if seq_len == 0:
        return x.new_empty(x.shape), layer.init_state(bsz, x.device, x.dtype), None

    x_prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
    q, k, v, beta = layer._project_qkv_beta(x, x_prev)
    use_bf16 = _use_bf16_tc_prefill(q, wd)

    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        qf, kf, vf, betaf = q.to(wd), k.to(wd), v.to(wd), beta.to(wd)
        phi = layer.phi.to(wd)
        gamma, kappa_route, kappa_attn, b0 = layer._effective_scalars(wd)

        dot_route = _tc_matmul_prefill(
            kf.permute(0, 2, 1, 3), phi.transpose(-1, -2).unsqueeze(0), use_bf16
        ).permute(0, 2, 1, 3)
        logits_route = kappa_route[None, None, :, None] * dot_route
        r_route = F.softmax(logits_route, dim=-1)
        w_write = betaf.unsqueeze(-1) * r_route
        log_a = -gamma[None, None, :, None] + torch.log1p(-w_write)

        n_c = max(1, math.ceil(seq_len / c_sz))
        t_pad = n_c * c_sz
        pad_len = t_pad - seq_len
        if pad_len > 0:
            qf_p = F.pad(qf, (0, 0, 0, 0, 0, pad_len), value=0.0)
            kf_p = F.pad(kf, (0, 0, 0, 0, 0, pad_len), value=0.0)
            vf_p = F.pad(vf, (0, 0, 0, 0, 0, pad_len), value=0.0)
            w_p = F.pad(w_write, (0, 0, 0, 0, 0, pad_len), value=0.0)
            la_p = F.pad(log_a, (0, 0, 0, 0, 0, pad_len), value=0.0)
            ones_z: Tensor | None = F.pad(
                torch.ones((bsz, seq_len, n_heads, 1), device=qf.device, dtype=wd),
                (0, 0, 0, 0, 0, pad_len),
                value=0.0,
            )
        else:
            qf_p, kf_p, vf_p, w_p, la_p = qf, kf, vf, w_write, log_a
            ones_z = None

        q_blk = qf_p.view(bsz, n_c, c_sz, n_heads, d_s).permute(0, 3, 1, 2, 4)
        k_blk = kf_p.view(bsz, n_c, c_sz, n_heads, d_s).permute(0, 3, 1, 2, 4)
        v_blk = vf_p.view(bsz, n_c, c_sz, n_heads, d_s).permute(0, 3, 1, 2, 4)
        w_blk = w_p.view(bsz, n_c, c_sz, n_heads, n_slots).permute(0, 3, 1, 2, 4)
        la_blk = la_p.view(bsz, n_c, c_sz, n_heads, n_slots).permute(0, 3, 1, 2, 4)

        use_flash_triton = (
            layer.use_triton
            and TRITON_AVAILABLE
            and qf.is_cuda
            and wd == torch.float32
            and c_sz in (16, 32, 64)
            and n_slots in (16, 32, 64)
            and d_s in (16, 32, 64)
        )
        if use_flash_triton:
            l_pref, a_tot, w_decayed_t = fused_vmf_chunk_write_prep(la_blk, w_blk, use_triton=True)
        else:
            l_pref = torch.cumsum(la_blk, dim=3)
            if c_sz > 1:
                rev_cum = torch.cumsum(torch.flip(la_blk[:, :, :, 1:, :], dims=[3]), dim=3)
                l_suff = F.pad(torch.flip(rev_cum, dims=[3]), (0, 0, 0, 1), value=0.0)
            else:
                l_suff = torch.zeros_like(la_blk)
            a_tot = torch.exp(l_pref[:, :, :, -1, :])
            w_decayed_t = (torch.exp(l_suff) * w_blk).transpose(-1, -2)

        kv_blk = torch.cat([k_blk, v_blk], dim=-1)
        b_kv = _tc_matmul_prefill(w_decayed_t, kv_blk, use_bf16)
        if ones_z is not None:
            z_blk = ones_z.view(bsz, n_c, c_sz, n_heads, 1).permute(0, 3, 1, 2, 4)
            b_z = torch.matmul(w_decayed_t, z_blk)
        else:
            b_z = w_decayed_t.sum(dim=-1, keepdim=True)
        b_state = torch.cat([b_kv, b_z], dim=-1)
        s_scan = monoid_scan(a_tot, b_state, use_triton=layer.use_triton)

        if use_flash_triton:
            if n_c >= 3:
                s_b2 = s_scan[:, :, :-2]
                k_s = s_b2[..., :d_s]
                v_s = s_b2[..., d_s : 2 * d_s]
                z_s = s_b2[..., 2 * d_s]
                k_norm_sq = (k_s * k_s).sum(dim=-1) + (_MONOID_EPS_NORM * _MONOID_EPS_NORM)
                k_norm = torch.sqrt(k_norm_sq)
                mu_m = k_s / k_norm.unsqueeze(-1)
                v_bar_m = v_s / (z_s.unsqueeze(-1) + _MONOID_EPS_NORM)
                log_k_norm = 0.5 * torch.log(k_norm_sq)
                slot_valid = z_s > _MONOID_SLOT_Z_THRESH
            else:
                mu_m = torch.empty((bsz, n_heads, 0, n_slots, d_s), device=qf.device, dtype=wd)
                v_bar_m = torch.empty((bsz, n_heads, 0, n_slots, d_s), device=qf.device, dtype=wd)
                log_k_norm = torch.empty((bsz, n_heads, 0, n_slots), device=qf.device, dtype=wd)
                slot_valid = torch.empty(
                    (bsz, n_heads, 0, n_slots), device=qf.device, dtype=torch.bool
                )

            y_blk = flash_vmf_monoid_read(
                q_blk,
                k_blk,
                v_blk,
                mu_m,
                v_bar_m,
                log_k_norm,
                slot_valid,
                l_pref,
                gamma,
                kappa_attn,
                b0,
                use_triton=True,
                use_bf16_dot=use_bf16,
            )
        else:
            idx_c = torch.arange(c_sz, device=qf.device, dtype=wd)
            dist_curr = idx_c.unsqueeze(1) - idx_c.unsqueeze(0)
            causal_mask_curr = dist_curr >= 0
            dist_curr_safe = torch.where(causal_mask_curr, dist_curr, torch.zeros_like(dist_curr))

            dot_curr = _tc_matmul_prefill(q_blk, k_blk.transpose(-1, -2), use_bf16)
            logit_curr_raw = (
                kappa_attn[None, :, None, None, None] * dot_curr
                - gamma[None, :, None, None, None] * dist_curr_safe[None, None, None, :, :]
            )
            logit_curr = torch.where(
                causal_mask_curr[None, None, None, :, :], logit_curr_raw, _MONOID_NEG_INF
            )
            logit_null = b0[None, :, None, None, None].expand(bsz, n_heads, n_c, c_sz, 1)

            m_cur = torch.maximum(logit_curr.max(dim=-1, keepdim=True).values, logit_null)
            e_curr = torch.exp(logit_curr - m_cur)
            e_null = torch.exp(logit_null - m_cur)
            num = _tc_matmul_prefill(e_curr, v_blk, use_bf16)
            den = e_curr.sum(dim=-1, keepdim=True) + e_null

            if n_c >= 2:
                dist_prev = float(c_sz) + idx_c.unsqueeze(1) - idx_c.unsqueeze(0)
                q_b1 = q_blk[:, :, 1:]
                k_p1 = k_blk[:, :, :-1]
                v_p1 = v_blk[:, :, :-1]
                dot_prev = _tc_matmul_prefill(q_b1, k_p1.transpose(-1, -2), use_bf16)
                logit_prev = (
                    kappa_attn[None, :, None, None, None] * dot_prev
                    - gamma[None, :, None, None, None] * dist_prev[None, None, None, :, :]
                )
                m_prev = logit_prev.max(dim=-1, keepdim=True).values
                m_new_1 = torch.maximum(m_cur[:, :, 1:], m_prev)
                s_old_1 = torch.exp(m_cur[:, :, 1:] - m_new_1)
                s_prev_1 = torch.exp(m_prev - m_new_1)
                e_prev = torch.exp(logit_prev - m_prev)
                num_1 = (
                    num[:, :, 1:] * s_old_1 + _tc_matmul_prefill(e_prev, v_p1, use_bf16) * s_prev_1
                )
                den_1 = den[:, :, 1:] * s_old_1 + e_prev.sum(dim=-1, keepdim=True) * s_prev_1
                num = torch.cat([num[:, :, :1], num_1], dim=2)
                den = torch.cat([den[:, :, :1], den_1], dim=2)
                m_cur = torch.cat([m_cur[:, :, :1], m_new_1], dim=2)

            if n_c >= 3:
                s_b2 = s_scan[:, :, :-2]
                k_s = s_b2[..., :d_s]
                v_s = s_b2[..., d_s : 2 * d_s]
                z_s = s_b2[..., 2 * d_s]
                k_norm_sq = (k_s * k_s).sum(dim=-1) + (_MONOID_EPS_NORM * _MONOID_EPS_NORM)
                k_norm = torch.sqrt(k_norm_sq)
                mu_m = k_s / k_norm.unsqueeze(-1)
                v_bar_m = v_s / (z_s.unsqueeze(-1) + _MONOID_EPS_NORM)
                log_k_norm = 0.5 * torch.log(k_norm_sq)
                slot_valid = z_s > _MONOID_SLOT_Z_THRESH

                q_b2 = q_blk[:, :, 2:]
                dot_slot = _tc_matmul_prefill(q_b2, mu_m.transpose(-1, -2), use_bf16)
                surv_log = l_pref[:, :, 1:-1, -1:, :] + l_pref[:, :, 2:, :, :]
                logit_slot_raw = (
                    kappa_attn[None, :, None, None, None] * dot_slot
                    + log_k_norm.unsqueeze(3)
                    + surv_log
                )
                logit_slot = torch.where(slot_valid.unsqueeze(3), logit_slot_raw, _MONOID_NEG_INF)
                m_new_2 = torch.maximum(
                    m_cur[:, :, 2:], logit_slot.max(dim=-1, keepdim=True).values
                )
                s_old_2 = torch.exp(m_cur[:, :, 2:] - m_new_2)
                e_slot = torch.exp(logit_slot - m_new_2)
                num_2 = num[:, :, 2:] * s_old_2 + _tc_matmul_prefill(e_slot, v_bar_m, use_bf16)
                den_2 = den[:, :, 2:] * s_old_2 + e_slot.sum(dim=-1, keepdim=True)
                num = torch.cat([num[:, :, :2], num_2], dim=2)
                den = torch.cat([den[:, :, :2], den_2], dim=2)

            y_blk = num / den

        y_flat = y_blk.permute(0, 2, 3, 1, 4).reshape(bsz, t_pad, n_heads, d_s)[:, :seq_len]

    u_attn = layer.w_o(y_flat.to(layer.w_o.weight.dtype).reshape(bsz, seq_len, layer.d_model))
    u_attn = u_attn.reshape(bsz, seq_len, n_heads, d_s)

    rem = seq_len % c_sz
    d_st = 2 * d_s + 1
    zeros_mem = torch.zeros((bsz, n_heads, n_slots, d_st), device=x.device, dtype=wd)
    zeros_blk = torch.zeros((bsz, n_heads, c_sz, d_s), device=x.device, dtype=wd)
    zeros_l = torch.zeros((bsz, n_heads, n_slots), device=x.device, dtype=wd)

    if rem == 0:
        s_mem_b1 = s_scan[:, :, -1].to(wd)
        s_mem_b2 = s_scan[:, :, -2].to(wd) if n_c >= 2 else zeros_mem
        layer_state = MonoidLayerDecodeState(
            prev_x=x[:, -1].detach(),
            has_prev=True,
            s_mem_b2=s_mem_b2,
            s_mem_b1=s_mem_b1,
            has_mem=(n_c >= 2),
            prev_k=k_blk[:, :, -1].to(wd),
            prev_v=v_blk[:, :, -1].to(wd),
            prev_l_tot=l_pref[:, :, -1, -1, :].to(wd),
            has_prev_blk=True,
            curr_k=zeros_blk,
            curr_v=zeros_blk.clone(),
            curr_l_pref=zeros_l,
            curr_b_state=zeros_mem.clone(),
            curr_len=0,
        )
    else:
        has_prev_blk = n_c >= 2
        has_mem = n_c >= 3
        s_mem_b1 = s_scan[:, :, -2].to(wd) if n_c >= 2 else zeros_mem
        s_mem_b2 = s_scan[:, :, -3].to(wd) if n_c >= 3 else zeros_mem.clone()
        prev_k = k_blk[:, :, -2].to(wd) if n_c >= 2 else zeros_blk.clone()
        prev_v = v_blk[:, :, -2].to(wd) if n_c >= 2 else zeros_blk.clone()
        prev_l_tot = l_pref[:, :, -2, -1, :].to(wd) if n_c >= 2 else zeros_l.clone()

        curr_k = zeros_blk.clone()
        curr_v = zeros_blk.clone()
        curr_k[:, :, :rem, :] = k_blk[:, :, -1, :rem, :].to(wd)
        curr_v[:, :, :rem, :] = v_blk[:, :, -1, :rem, :].to(wd)
        curr_l_pref = l_pref[:, :, -1, rem - 1, :].to(wd)
        curr_b_state = b_state[:, :, -1].to(wd)
        layer_state = MonoidLayerDecodeState(
            prev_x=x[:, -1].detach(),
            has_prev=True,
            s_mem_b2=s_mem_b2,
            s_mem_b1=s_mem_b1,
            has_mem=has_mem,
            prev_k=prev_k,
            prev_v=prev_v,
            prev_l_tot=prev_l_tot,
            has_prev_blk=has_prev_blk,
            curr_k=curr_k,
            curr_v=curr_v,
            curr_l_pref=curr_l_pref,
            curr_b_state=curr_b_state,
            curr_len=rem,
        )

    return u_attn, layer_state, (s_scan if return_scan_state else None)


def _prefill_monoid_block(
    blk: SphericalVMFMonoidBlock,
    st: Tensor,
    x0: Tensor | None,
    *,
    return_scan_state: bool = False,
) -> tuple[Tensor, MonoidLayerDecodeState, Tensor | None]:
    """Fusionne préfill `blk.attn` + rétractions gnomoniques + FFN en 1 seule passe."""
    u_attn, layer_state, s_scan = _prefill_monoid_layer(
        blk.attn, st, return_scan_state=return_scan_state
    )
    mid = blk._retract_with_x0(st, u_attn, x0)
    out = blk._retract_with_x0(mid, blk._ffn(mid), x0)
    return out, layer_state, s_scan


def _prefill_monoid_layer_state(
    layer: SphericalVMFMonoidLayer, x: Tensor
) -> MonoidLayerDecodeState:
    """Construit l'état `O(1)` exact de `layer` après un préfill parallèle `x [B, T, H, d_s]`."""
    _, layer_state, _ = _prefill_monoid_layer(layer, x, return_scan_state=False)
    return layer_state


class MetaKleinV4AgentLM(nn.Module):
    """Agent `Meta-Klein v4.1` avec `CayleyRank2SOSlots` et récurrence `A.2` sur `Macro[4..7]`."""

    def __init__(self, cfg: MetaKleinV4AgentConfig) -> None:
        super().__init__()
        self.agent_cfg = cfg
        self.cfg = cfg.base
        if cfg.base.l_macro < 2 or cfg.base.l_macro % 2 != 0:
            raise ValueError(f"l_macro doit être pair >= 2 (reçu {cfg.base.l_macro})")
        if cfg.r_max < 1:
            raise ValueError(f"r_max doit être >= 1 (reçu {cfg.r_max})")

        self.base = MetaKleinV4LM(cfg.base)
        self.vocab_size = cfg.base.vocab_size
        self.n_heads = cfg.base.n_heads
        self.d_sphere = cfg.base.d_sphere
        self.split_idx = cfg.base.l_macro // 2
        n_high = cfg.base.l_macro - self.split_idx

        self.so_slots = nn.ModuleList(
            [
                CayleyRank2SOSlots(
                    cfg.base.n_heads,
                    cfg.base.d_sphere,
                    k_op=cfg.k_op,
                    seed=100 + i * 31,
                )
                for i in range(n_high)
            ]
        )

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def no_weight_decay_parameters(self) -> list[nn.Parameter]:
        """Paramètres des slots géodésiques exemptés de weight decay."""
        out: list[nn.Parameter] = []
        for slot in self.so_slots:
            assert isinstance(slot, CayleyRank2SOSlots)
            out.extend(slot.no_weight_decay_parameters())
        return out

    def _run_macro_low(
        self,
        z_1: Tensor,
        *,
        return_kraft_err: bool = False,
    ) -> tuple[Tensor, list[Tensor], float]:
        """Exécute `Macro[0..3]` sur `z_1` -> `(z_0_3, bal_terms, max_kraft)`."""
        if int(z_1.shape[1]) == 0:
            return z_1, [], 0.0
        z_cur = z_1
        bals: list[Tensor] = []
        max_kraft = 0.0
        for blk in self.base.macro_blocks[: self.split_idx]:
            assert isinstance(blk, SphericalVMFMonoidBlock)
            z_cur, l_bal, _, k_err = self.base._call_block(
                blk, z_cur, z_1, return_scan_state=False, return_kraft_err=return_kraft_err
            )
            bals.append(l_bal)
            max_kraft = max(max_kraft, k_err)
        return z_cur, bals, max_kraft

    def _mix_spheres(self, a: Tensor, b: Tensor, weight_b: float) -> Tensor:
        """Mélange sphérique exact `Pi_S((1 - w) * a + w * b)` en FP32 sous `autocast(enabled=False)`."""
        wd = _work_dtype(a)
        with torch.amp.autocast(device_type=a.device.type, enabled=False):
            af = a.to(wd)
            bf = b.to(wd)
            mixed = (1.0 - float(weight_b)) * af + float(weight_b) * bf
            out = F.normalize(mixed, p=2.0, dim=-1, eps=_EPS_NORM)
        return out.to(a.dtype)

    def _run_macro_high_contractive(
        self,
        z_0: Tensor,
        z_1: Tensor,
        *,
        r_steps: int,
        adaptive_stop: bool = False,
        return_kraft_err: bool = False,
        k_no_grad_passes: int = 0,
    ) -> tuple[Tensor, list[Tensor], Tensor | None, Tensor, int, float]:
        """Exécute la récurrence contractive `A.2` cantonnée à `Macro[4..7] + CayleyRank2SOSlots`."""
        if int(z_0.shape[1]) == 0:
            zero_c = z_0.new_zeros((), dtype=_work_dtype(z_0))
            return z_0, [], None, zero_c, 0, 0.0

        r_eff = max(1, min(int(r_steps), self.agent_cfg.r_max))
        beta_inj = self.agent_cfg.beta_inj
        alpha_c = self.agent_cfg.alpha_contr
        gamma_sq = self.agent_cfg.gamma_banach * self.agent_cfg.gamma_banach
        delta_free = self.agent_cfg.delta_free
        lambda_fp = self.agent_cfg.lambda_fp

        high_blocks = self.base.macro_blocks[self.split_idx :]
        n_high = len(high_blocks)

        z_cur = z_0
        d_prev: Tensor | None = None
        contract_terms: list[Tensor] = []
        bal_accum: list[Tensor] = []
        s_macro_last: Tensor | None = None
        max_kraft = 0.0
        r_used = 0

        for r_idx in range(r_eff):
            r_used = r_idx + 1
            use_ng = self.training and torch.is_grad_enabled() and (r_idx < k_no_grad_passes)
            ctx = torch.no_grad() if use_ng else contextlib.nullcontext()
            with ctx:
                z_tilde = z_0 if r_idx == 0 else self._mix_spheres(z_cur, z_0, beta_inj)
                u = z_tilde
                pass_bals: list[Tensor] = []
                s_pass_last: Tensor | None = None

                for idx_h, (blk, slot) in enumerate(zip(high_blocks, self.so_slots, strict=True)):
                    assert isinstance(blk, SphericalVMFMonoidBlock)
                    assert isinstance(slot, CayleyRank2SOSlots)
                    need_scan = self.base.cfg.use_cross_read and (idx_h == n_high - 1)
                    u, l_bal, s_scan, k_err = self.base._call_block(
                        blk,
                        u,
                        z_1,
                        return_scan_state=need_scan,
                        return_kraft_err=return_kraft_err,
                    )
                    u = slot(u)
                    max_kraft = max(max_kraft, k_err)
                    if not use_ng:
                        pass_bals.append(l_bal)
                    if need_scan:
                        s_pass_last = s_scan

                z_next = self._mix_spheres(z_cur, u, alpha_c)
                if s_pass_last is not None:
                    s_macro_last = s_pass_last

                # Distance sphérique 1 - <Z^(r+1), Z^(r)> et perte Banach-hinge
                with torch.amp.autocast(device_type=z_next.device.type, enabled=False):
                    d_cur = (
                        1.0 - (z_next.to(torch.float32) * z_cur.to(torch.float32)).sum(dim=-1)
                    ).clamp_min(0.0)
                    if d_prev is not None and not use_ng:
                        hinge = F.relu(d_cur - gamma_sq * d_prev.detach() - delta_free)
                        contract_terms.append(lambda_fp * hinge.mean())
                d_prev = d_cur.detach()

                if not use_ng and pass_bals:
                    if not bal_accum:
                        bal_accum = pass_bals
                    else:
                        bal_accum = [
                            0.5 * (p + c) for p, c in zip(bal_accum, pass_bals, strict=True)
                        ]

            z_cur = z_next
            if adaptive_stop and r_idx >= 1 and float(d_cur.max().item()) < self.agent_cfg.c_step:
                break

        l_contract = (
            torch.stack(contract_terms).mean()
            if contract_terms
            else z_0.new_zeros((), dtype=torch.float32)
        )
        return z_cur, bal_accum, s_macro_last, l_contract, r_used, max_kraft

    @torch.no_grad()
    def extract_frozen_prefix(self, token_ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Pré-calcule en `no_grad()` le préfixe gelé `(x_enc, z_macro_0_3, z_1)` pour `S2`."""
        x0 = normalize_spheres(self.base.emb(token_ids), self.n_heads, self.d_sphere)
        st = x0
        for blk in self.base.enc_blocks:
            assert isinstance(blk, SphericalVMFMonoidBlock)
            st, _, _, _ = self.base._call_block(blk, st, x0)
        x_enc = st
        z_1 = self.base.rg_down(x_enc)
        z_macro_0_3, _, _ = self._run_macro_low(z_1)
        return x_enc, z_macro_0_3, z_1

    def forward_from_cached_prefix(
        self,
        x_enc: Tensor,
        z_macro_0_3: Tensor,
        z_1: Tensor,
        *,
        r_steps: int | None = None,
        adaptive_stop: bool = False,
        return_logits: bool = True,
        return_kraft_err: bool = False,
        k_no_grad_passes: int = 0,
    ) -> AgentV4Output:
        """Exécute `Macro[4..7] + Slots + Up + Cross + Dec` depuis le préfixe `S2` caché."""
        r_eff = self.agent_cfg.r_max if r_steps is None else int(r_steps)
        z_out, bal_high, s_macro_last, l_contract, r_used, max_kraft = (
            self._run_macro_high_contractive(
                z_macro_0_3,
                z_1,
                r_steps=r_eff,
                adaptive_stop=adaptive_stop,
                return_kraft_err=return_kraft_err,
                k_no_grad_passes=k_no_grad_passes,
            )
        )

        x_dec_in = self.base.macro_up(x_enc, z_out)
        x_dec = (
            self.base.cross_read(x_dec_in, s_macro_last)
            if self.base.cross_read is not None
            else x_dec_in
        )

        bal_terms = list(bal_high)
        for blk in self.base.dec_blocks:
            assert isinstance(blk, SphericalVMFMonoidBlock)
            x_dec, l_bal, _, k_err = self.base._call_block(
                blk, x_dec, x_dec_in, return_kraft_err=return_kraft_err
            )
            bal_terms.append(l_bal)
            max_kraft = max(max_kraft, k_err)

        n_prefix_bal = len(self.base.enc_blocks) + (self.split_idx if int(z_1.shape[1]) > 0 else 0)
        n_total_bal = max(1, n_prefix_bal + len(bal_terms))
        l_bal_total = (
            torch.stack(bal_terms).sum() / float(n_total_bal)
            if bal_terms
            else x_dec.new_zeros((), dtype=torch.float32)
        )
        l_jepa = self.base._compute_jepa_infonce(z_out, z_1)
        logits = self.base.emit_logits(x_dec) if return_logits else x_dec.new_empty(0)
        return AgentV4Output(
            logits=logits,
            x_dec=x_dec,
            z_1=z_1,
            z_macro_0_3=z_macro_0_3,
            z_out=z_out,
            l_bal=l_bal_total,
            l_jepa=l_jepa,
            l_contract=l_contract,
            r_used=r_used,
            max_kraft_err=max_kraft,
        )

    def forward_with_aux(
        self,
        token_ids: Tensor,
        *,
        r_steps: int | None = None,
        adaptive_stop: bool = False,
        return_logits: bool = True,
        return_kraft_err: bool = False,
        k_no_grad_passes: int | None = None,
    ) -> AgentV4Output:
        """Passe complète retournant logits, états et pertes (`l_bal, l_jepa, l_contract`)."""
        x0 = st = normalize_spheres(self.base.emb(token_ids), self.n_heads, self.d_sphere)
        bal_terms: list[Tensor] = []
        max_kraft = 0.0

        for blk in self.base.enc_blocks:
            assert isinstance(blk, SphericalVMFMonoidBlock)
            st, l_bal, _, k_err = self.base._call_block(
                blk, st, x0, return_kraft_err=return_kraft_err
            )
            bal_terms.append(l_bal)
            max_kraft = max(max_kraft, k_err)
        x_enc = st

        z_1 = self.base.rg_down(x_enc)
        z_macro_0_3, bal_low, k_err_low = self._run_macro_low(
            z_1, return_kraft_err=return_kraft_err
        )
        bal_terms.extend(bal_low)
        max_kraft = max(max_kraft, k_err_low)

        r_eff = self.agent_cfg.r_max if r_steps is None else int(r_steps)
        if k_no_grad_passes is None:
            if self.training and self.agent_cfg.stochastic_bptt and r_eff >= 3:
                k_ng = int(torch.randint(0, r_eff - 1, (1,)).item())
            else:
                k_ng = 0
        else:
            k_ng = int(k_no_grad_passes)

        z_out, bal_high, s_macro_last, l_contract, r_used, k_err_high = (
            self._run_macro_high_contractive(
                z_macro_0_3,
                z_1,
                r_steps=r_eff,
                adaptive_stop=adaptive_stop,
                return_kraft_err=return_kraft_err,
                k_no_grad_passes=k_ng,
            )
        )
        bal_terms.extend(bal_high)
        max_kraft = max(max_kraft, k_err_high)

        x_dec_in = self.base.macro_up(x_enc, z_out)
        x_dec = (
            self.base.cross_read(x_dec_in, s_macro_last)
            if self.base.cross_read is not None
            else x_dec_in
        )

        for blk in self.base.dec_blocks:
            assert isinstance(blk, SphericalVMFMonoidBlock)
            x_dec, l_bal, _, k_err_d = self.base._call_block(
                blk, x_dec, x_dec_in, return_kraft_err=return_kraft_err
            )
            bal_terms.append(l_bal)
            max_kraft = max(max_kraft, k_err_d)

        n_total_bal = max(1, len(bal_terms))
        l_bal_total = (
            torch.stack(bal_terms).sum() / float(n_total_bal)
            if bal_terms
            else x_dec.new_zeros((), dtype=torch.float32)
        )
        l_jepa = self.base._compute_jepa_infonce(z_out, z_1)
        logits = self.base.emit_logits(x_dec) if return_logits else x_dec.new_empty(0)
        return AgentV4Output(
            logits=logits,
            x_dec=x_dec,
            z_1=z_1,
            z_macro_0_3=z_macro_0_3,
            z_out=z_out,
            l_bal=l_bal_total,
            l_jepa=l_jepa,
            l_contract=l_contract,
            r_used=r_used,
            max_kraft_err=max_kraft,
        )

    def forward(
        self,
        token_ids: Tensor,
        *,
        r_steps: int | None = None,
        return_hidden: bool = False,
    ) -> Tensor:
        """Interface standard compatible `nn.Module` (`logits` ou `x_dec`)."""
        out = self.forward_with_aux(token_ids, r_steps=r_steps, return_logits=not return_hidden)
        return out.x_dec if return_hidden else out.logits

    def compute_loss(
        self,
        input_ids: Tensor,
        targets: Tensor,
        *,
        r_steps: int | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Perte complète avec troncage `lm_head` sur `targets != -100` + `JEPA` + `Bal` + `Banach`."""
        out = self.forward_with_aux(input_ids, r_steps=r_steps, return_logits=False)
        valid = targets.ne(-100)
        n_valid = valid.sum()
        if int(n_valid.item()) > 0:
            x_act = out.x_dec[valid]
            t_act = targets[valid]
            logits_act = self.base.emit_logits(x_act)
            l_ce = F.cross_entropy(logits_act.float(), t_act, reduction="mean")
        else:
            l_ce = out.x_dec.new_zeros((), dtype=torch.float32)

        total = (
            l_ce
            + float(self.cfg.lambda_jepa) * out.l_jepa.float()
            + float(self.cfg.lambda_bal) * out.l_bal.float()
            + out.l_contract.float()
        )
        metrics = {
            "l_ce": l_ce.detach(),
            "l_jepa": out.l_jepa.detach(),
            "l_bal": out.l_bal.detach(),
            "l_contract": out.l_contract.detach(),
        }
        return total, metrics

    # ------------------------------------------------------------------------
    # Mode incrémental `O(1)` avec `R_max` états monoïdes distincts (`Macro[4..7]`)
    # ------------------------------------------------------------------------
    def init_decode_states(
        self,
        bsz: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        r_max: int | None = None,
    ) -> AgentV4DecodeState:
        """Alloue un état `O(1)` avec `R_max` bancs monoïdes distincts pour `Macro[4..7]`."""
        r_alloc = self.agent_cfg.r_max if r_max is None else int(r_max)
        if r_alloc < 1:
            raise ValueError(f"r_max doit être >= 1 (reçu {r_alloc})")
        wd = torch.float64 if dtype == torch.float64 else torch.float32
        h, ds, m = self.n_heads, self.d_sphere, self.cfg.n_slots

        enc_states = [
            blk.init_state(bsz, device, dtype)
            for blk in self.base.enc_blocks
            if isinstance(blk, SphericalVMFMonoidBlock)
        ]
        macro_low = [
            blk.init_state(bsz, device, dtype)
            for blk in self.base.macro_blocks[: self.split_idx]
            if isinstance(blk, SphericalVMFMonoidBlock)
        ]
        macro_high = [
            [
                blk.init_state(bsz, device, dtype)
                for blk in self.base.macro_blocks[self.split_idx :]
                if isinstance(blk, SphericalVMFMonoidBlock)
            ]
            for _ in range(r_alloc)
        ]
        dec_states = [
            blk.init_state(bsz, device, dtype)
            for blk in self.base.dec_blocks
            if isinstance(blk, SphericalVMFMonoidBlock)
        ]
        return AgentV4DecodeState(
            enc_states=enc_states,
            macro_low_states=macro_low,
            macro_high_states=macro_high,
            dec_states=dec_states,
            prev_even_x_enc=torch.zeros((bsz, h, ds), device=device, dtype=dtype),
            last_z_macro_out=torch.zeros((bsz, h, ds), device=device, dtype=dtype),
            macro_snapshot=torch.zeros((bsz, h, m, 2 * ds + 1), device=device, dtype=wd),
            has_macro_snapshot=False,
            step_idx=0,
        )

    def state_nbytes(self, state: AgentV4DecodeState) -> int:
        """Taille exacte en octets de l'état de décodage `O(1)`."""
        total = (
            _tensor_nbytes(state.prev_even_x_enc)
            + _tensor_nbytes(state.last_z_macro_out)
            + _tensor_nbytes(state.macro_snapshot)
        )
        for st in state.enc_states:
            total += _layer_state_nbytes(st)
        for st in state.macro_low_states:
            total += _layer_state_nbytes(st)
        for r_list in state.macro_high_states:
            for st in r_list:
                total += _layer_state_nbytes(st)
        for st in state.dec_states:
            total += _layer_state_nbytes(st)
        return total

    @torch.no_grad()
    def prefill_decode_states(
        self,
        token_ids: Tensor,
        *,
        r_steps: int | None = None,
    ) -> tuple[Tensor, Tensor, AgentV4DecodeState]:
        """Préfill vectorisé en 1 passe algébriquement identique à `forward` + `step_decode`."""
        bsz, seq_len = int(token_ids.shape[0]), int(token_ids.shape[1])
        r_eff = self.agent_cfg.r_max if r_steps is None else int(r_steps)
        if seq_len == 0:
            st0 = self.init_decode_states(bsz, token_ids.device, torch.float32, r_max=r_eff)
            z0 = torch.zeros((bsz, self.n_heads, self.d_sphere), device=token_ids.device)
            return self.base.emit_logits(z0), z0, st0

        x0 = st = normalize_spheres(self.base.emb(token_ids), self.n_heads, self.d_sphere)
        enc_states: list[MonoidLayerDecodeState] = []
        for blk in self.base.enc_blocks:
            assert isinstance(blk, SphericalVMFMonoidBlock)
            st, layer_st, _ = _prefill_monoid_block(blk, st, x0)
            enc_states.append(layer_st)
        x_enc = st

        t_m = seq_len // 2
        z_1 = self.base.rg_down(x_enc)
        macro_low_states: list[MonoidLayerDecodeState] = []
        z_low = z_1
        for blk in self.base.macro_blocks[: self.split_idx]:
            assert isinstance(blk, SphericalVMFMonoidBlock)
            if t_m > 0:
                z_low, layer_st, _ = _prefill_monoid_block(blk, z_low, z_1)
                macro_low_states.append(layer_st)
            else:
                macro_low_states.append(blk.init_state(bsz, token_ids.device, x_enc.dtype))
        z_0 = z_low

        high_blocks = self.base.macro_blocks[self.split_idx :]
        macro_high_states: list[list[MonoidLayerDecodeState]] = []
        z_cur = z_0
        s_macro_last: Tensor | None = None
        for r_idx in range(r_eff):
            z_tilde = (
                z_0
                if r_idx == 0 or t_m == 0
                else self._mix_spheres(z_cur, z_0, self.agent_cfg.beta_inj)
            )
            u = z_tilde
            r_layer_states: list[MonoidLayerDecodeState] = []
            for idx_h, (blk, slot) in enumerate(zip(high_blocks, self.so_slots, strict=True)):
                assert isinstance(blk, SphericalVMFMonoidBlock)
                assert isinstance(slot, CayleyRank2SOSlots)
                if t_m > 0:
                    need_scan = (
                        self.base.cfg.use_cross_read
                        and (r_idx == r_eff - 1)
                        and (idx_h == len(high_blocks) - 1)
                    )
                    u, layer_st, s_scan = _prefill_monoid_block(
                        blk, u, z_1, return_scan_state=need_scan
                    )
                    r_layer_states.append(layer_st)
                    u = slot(u)
                    if need_scan:
                        s_macro_last = s_scan
                else:
                    r_layer_states.append(blk.init_state(bsz, token_ids.device, x_enc.dtype))
            macro_high_states.append(r_layer_states)
            if t_m > 0:
                z_cur = self._mix_spheres(z_cur, u, self.agent_cfg.alpha_contr)

        z_out = z_cur
        x_dec_in = self.base.macro_up(x_enc, z_out)
        x_dec = (
            self.base.cross_read(x_dec_in, s_macro_last)
            if self.base.cross_read is not None
            else x_dec_in
        )
        dec_states: list[MonoidLayerDecodeState] = []
        for blk in self.base.dec_blocks:
            assert isinstance(blk, SphericalVMFMonoidBlock)
            x_dec, layer_st, _ = _prefill_monoid_block(blk, x_dec, x_dec_in)
            dec_states.append(layer_st)

        last_x_dec = x_dec[:, -1]
        logits_last = self.base.emit_logits(last_x_dec)

        c_sz = self.cfg.chunk_size
        n_full_macro_blks = t_m // c_sz
        wd = torch.float64 if x_enc.dtype == torch.float64 else torch.float32
        if self.base.cfg.use_cross_read and n_full_macro_blks >= 1 and s_macro_last is not None:
            macro_snapshot = s_macro_last[:, :, n_full_macro_blks - 1].to(wd)
            has_snap = True
        else:
            macro_snapshot = torch.zeros(
                (bsz, self.n_heads, self.cfg.n_slots, 2 * self.d_sphere + 1),
                device=token_ids.device,
                dtype=wd,
            )
            has_snap = False

        # prev_even_x_enc correspond à la dernière position paire traitée si seq_len impair
        if seq_len % 2 == 1:
            prev_even = x_enc[:, -1].detach()
        else:
            prev_even = x_enc[:, -2].detach()
        last_z_out = (
            z_out[:, -1]
            if t_m > 0
            else torch.zeros((bsz, self.n_heads, self.d_sphere), device=token_ids.device)
        )

        st_out = AgentV4DecodeState(
            enc_states=enc_states,
            macro_low_states=macro_low_states,
            macro_high_states=macro_high_states,
            dec_states=dec_states,
            prev_even_x_enc=prev_even,
            last_z_macro_out=last_z_out,
            macro_snapshot=macro_snapshot,
            has_macro_snapshot=has_snap,
            step_idx=seq_len,
        )
        return logits_last, last_x_dec, st_out

    def step_decode(
        self,
        token_id: Tensor,
        state: AgentV4DecodeState,
        *,
        r_steps: int | None = None,
    ) -> tuple[Tensor, Tensor, AgentV4DecodeState]:
        """Pas autorégressif `O(1)` VRAM avec parité exacte `prefill == decode` pour tout `R`."""
        r_eff = len(state.macro_high_states) if r_steps is None else int(r_steps)
        if r_eff < 1 or r_eff > len(state.macro_high_states):
            raise ValueError(f"r_steps={r_eff} hors plage [1, {len(state.macro_high_states)}]")

        t = state.step_idx
        x0 = st = normalize_spheres(self.base.emb(token_id), self.n_heads, self.d_sphere)

        new_enc: list[MonoidLayerDecodeState] = []
        for idx, blk in enumerate(self.base.enc_blocks):
            assert isinstance(blk, SphericalVMFMonoidBlock)
            st, nst = blk.step_decode(st, state.enc_states[idx], x0=x0)
            new_enc.append(nst)
        x_enc = st

        next_snapshot = state.macro_snapshot
        next_has_snapshot = state.has_macro_snapshot

        if t % 2 == 0:
            new_prev_even = x_enc.detach()
            new_z_macro_out = state.last_z_macro_out
            new_macro_low = state.macro_low_states
            new_macro_high = state.macro_high_states
        else:
            k_macro = t // 2
            z_1 = self.base.rg_down.step(state.prev_even_x_enc, x_enc)

            z_low = z_1
            new_macro_low = []
            for idx, blk in enumerate(self.base.macro_blocks[: self.split_idx]):
                assert isinstance(blk, SphericalVMFMonoidBlock)
                z_low, nst = blk.step_decode(z_low, state.macro_low_states[idx], x0=z_1)
                new_macro_low.append(nst)
            z_0 = z_low

            high_blocks = self.base.macro_blocks[self.split_idx :]
            new_macro_high = list(state.macro_high_states)
            z_cur = z_0
            last_macro_st: MonoidLayerDecodeState | None = None

            for r_idx in range(r_eff):
                z_tilde = (
                    z_0 if r_idx == 0 else self._mix_spheres(z_cur, z_0, self.agent_cfg.beta_inj)
                )
                u = z_tilde
                r_nxt: list[MonoidLayerDecodeState] = []
                for idx_h, (blk, slot) in enumerate(zip(high_blocks, self.so_slots, strict=True)):
                    assert isinstance(blk, SphericalVMFMonoidBlock)
                    assert isinstance(slot, CayleyRank2SOSlots)
                    u, nst = blk.step_decode(u, state.macro_high_states[r_idx][idx_h], x0=z_1)
                    u = slot(u)
                    r_nxt.append(nst)
                new_macro_high[r_idx] = r_nxt
                z_cur = self._mix_spheres(z_cur, u, self.agent_cfg.alpha_contr)
                if r_idx == r_eff - 1:
                    last_macro_st = r_nxt[-1]

            new_prev_even = state.prev_even_x_enc
            new_z_macro_out = z_cur
            if (
                self.base.cfg.use_cross_read
                and last_macro_st is not None
                and (k_macro + 1) % self.cfg.chunk_size == 0
            ):
                next_snapshot = last_macro_st.s_mem_b1
                next_has_snapshot = True

        x_dec_in = (
            x_enc if t == 0 else self.base.macro_up.step(x_enc, new_z_macro_out, parity=t % 2)
        )
        x_dec = (
            self.base.cross_read.step(x_dec_in, state.macro_snapshot)
            if (self.base.cross_read is not None and state.has_macro_snapshot)
            else x_dec_in
        )

        new_dec: list[MonoidLayerDecodeState] = []
        for idx, blk in enumerate(self.base.dec_blocks):
            assert isinstance(blk, SphericalVMFMonoidBlock)
            x_dec, nst = blk.step_decode(x_dec, state.dec_states[idx], x0=x_dec_in)
            new_dec.append(nst)

        logits = self.base.emit_logits(x_dec)
        next_state = AgentV4DecodeState(
            enc_states=new_enc,
            macro_low_states=new_macro_low,
            macro_high_states=new_macro_high,
            dec_states=new_dec,
            prev_even_x_enc=new_prev_even,
            last_z_macro_out=new_z_macro_out,
            macro_snapshot=next_snapshot,
            has_macro_snapshot=next_has_snapshot,
            step_idx=t + 1,
        )
        return logits, x_dec, next_state


def clone_agent_decode_state_gather(state: AgentV4DecodeState, idx: Tensor) -> AgentV4DecodeState:
    """Réindexe un `AgentV4DecodeState` batché selon `idx [N]` pour le faisceau/particules."""

    def _gather_monoid(s: MonoidLayerDecodeState) -> MonoidLayerDecodeState:
        return MonoidLayerDecodeState(
            prev_x=s.prev_x.index_select(0, idx),
            has_prev=s.has_prev,
            s_mem_b2=s.s_mem_b2.index_select(0, idx),
            s_mem_b1=s.s_mem_b1.index_select(0, idx),
            has_mem=s.has_mem,
            prev_k=s.prev_k.index_select(0, idx),
            prev_v=s.prev_v.index_select(0, idx),
            prev_l_tot=s.prev_l_tot.index_select(0, idx),
            has_prev_blk=s.has_prev_blk,
            curr_k=s.curr_k.index_select(0, idx),
            curr_v=s.curr_v.index_select(0, idx),
            curr_l_pref=s.curr_l_pref.index_select(0, idx),
            curr_b_state=s.curr_b_state.index_select(0, idx),
            curr_len=s.curr_len,
        )

    return AgentV4DecodeState(
        enc_states=[_gather_monoid(s) for s in state.enc_states],
        macro_low_states=[_gather_monoid(s) for s in state.macro_low_states],
        macro_high_states=[[_gather_monoid(s) for s in r_l] for r_l in state.macro_high_states],
        dec_states=[_gather_monoid(s) for s in state.dec_states],
        prev_even_x_enc=state.prev_even_x_enc.index_select(0, idx),
        last_z_macro_out=state.last_z_macro_out.index_select(0, idx),
        macro_snapshot=state.macro_snapshot.index_select(0, idx),
        has_macro_snapshot=state.has_macro_snapshot,
        step_idx=state.step_idx,
    )


# ============================================================================
# 3. `EpistemicRepulsiveEVOI` : Particules orthogonales, Kraft=1 & Blackwell (§4)
# ============================================================================
@dataclass(frozen=True)
class EpistemicClass:
    """Classe d'équivalence comportementale dans `S_ok`."""

    rep_text: str
    rep_tokens: tuple[int, ...]
    weight_p_tau: float
    signature: tuple[object, ...]


@dataclass(frozen=True)
class EpistemicPosterior:
    """Postérieur exact sur `{C_1, ..., C_M, other}` avec masse résiduelle `q_other > 0`."""

    classes: tuple[EpistemicClass, ...]
    q_classes: tuple[float, ...]
    q_other: float
    sum_p_explored: float
    kraft_sum: float = 0.0
    kraft_violated: bool = False


@dataclass(frozen=True)
class EpistemicQueryDecision:
    """Décision optimale issue de `EVOI(x)` à `q` gelé."""

    query_oracle: bool
    best_input: tuple[int, ...] | None
    best_evoi: float
    best_net_gain: float
    abstain: bool
    best_text: str | None
    evoi_violated: bool = False


class EpistemicRepulsiveEVOI:
    """Générateur épistémique répulsif (`K=8`), `Kraft=1` exact et Blackwell `EVOI(x) >= 0`."""

    def __init__(
        self,
        *,
        k_particles: int = 8,
        h_floor: float = 0.30,
        lambda_div: float = 0.6,
        tau_ece: float = 1.35,
        rho_ok: float = 0.10,
        eps_other: float = 1e-6,
        c_oracle: float = 0.05,
        u_abs: float = 0.0,
    ) -> None:
        if k_particles < 1:
            raise ValueError(f"k_particles doit être >= 1 (reçu {k_particles})")
        if tau_ece <= 0.0:
            raise ValueError(f"tau_ece doit être > 0 (reçu {tau_ece})")
        if not (0.0 < rho_ok <= 1.0):
            raise ValueError(f"rho_ok doit être dans (0, 1] (reçu {rho_ok})")
        if not (0.0 <= u_abs < 1.0):
            raise ValueError(f"u_abs doit être dans [0, 1) (reçu {u_abs})")
        self.k_particles = int(k_particles)
        self.h_floor = float(h_floor)
        self.lambda_div = float(lambda_div)
        self.tau_ece = float(tau_ece)
        self.rho_ok = float(rho_ok)
        self.eps_other = float(eps_other)
        self.c_oracle = float(c_oracle)
        self.u_abs = float(u_abs)

    @staticmethod
    def tempered_token_logprob(logits_step: Tensor, token_id: Tensor, tau_ece: float) -> Tensor:
        """Calcule `log p_{theta, tau}(y_t | y_{<t})` au niveau des logits (`Kraft = 1` exact)."""
        log_p = F.log_softmax(logits_step.float() / float(tau_ece), dim=-1)
        return log_p.gather(-1, token_id.unsqueeze(-1)).squeeze(-1)

    @staticmethod
    def verify_kraft_prefix_distribution(logits: Tensor, tau_ece: float) -> float:
        """Mesure l'erreur maximale `|sum_v p_{theta, tau}(v | y_{<t}) - 1|` (`Kraft = 1`)."""
        probs = F.softmax(logits.detach().float() / float(tau_ece), dim=-1)
        return float((probs.sum(dim=-1) - 1.0).abs().max().item())

    def sample_orthogonal_tangent_directions(
        self,
        z_base: Tensor,
        *,
        k_particles: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Construit `k_particles - 1` directions tangentes unitaires mutuellement orthogonales sur `z_base`."""
        k_tot = self.k_particles if k_particles is None else int(k_particles)
        if k_tot <= 1:
            return torch.empty((0, *z_base.shape), device=z_base.device, dtype=torch.float32)

        z_f = F.normalize(z_base.detach().float(), p=2.0, dim=-1, eps=1e-12)
        n_tang = k_tot - 1
        d_s = int(z_f.shape[-1])
        use_per_head = d_s > k_tot

        dirs: list[Tensor] = []
        for _ in range(n_tang):
            if generator is not None:
                raw = torch.randn(
                    z_f.shape, generator=generator, device="cpu", dtype=torch.float32
                ).to(z_f.device)
            else:
                raw = torch.randn(z_f.shape, device=z_f.device, dtype=torch.float32)

            # Projection dans T_{z_base} S^{d_s-1}
            u = raw - (raw * z_f).sum(dim=-1, keepdim=True) * z_f
            # Gram-Schmidt contre les directions précédentes
            if use_per_head:
                for prev in dirs:
                    u = u - (u * prev).sum(dim=-1, keepdim=True) * prev
                u_norm = u.norm(p=2.0, dim=-1, keepdim=True)
                u = u / u_norm.clamp_min(1e-12)
            else:
                lead = z_f.shape[:-2]
                u_flat = u.reshape(*lead, -1)
                for prev in dirs:
                    p_flat = prev.reshape(*lead, -1)
                    u_flat = u_flat - (u_flat * p_flat).sum(dim=-1, keepdim=True) * p_flat
                u_flat = F.normalize(u_flat, p=2.0, dim=-1, eps=1e-12)
                u = u_flat.reshape_as(z_f)
            dirs.append(u)
        return torch.stack(dirs, dim=0)  # [K-1, ..., H, d_s]

    def compute_sigma_epi(self, logits_0: Tensor) -> Tensor:
        """Calcule `sigma_epi = sqrt(max(H_0, h_floor))` depuis les logits initiaux `[B, V]`."""
        p0 = F.softmax(logits_0.detach().float(), dim=-1)
        log_p0 = F.log_softmax(logits_0.detach().float(), dim=-1)
        h0 = -(p0 * log_p0).sum(dim=-1).clamp_min(0.0)
        return torch.sqrt(h0.clamp_min(self.h_floor))

    @torch.no_grad()
    def generate_particles_stepwise(
        self,
        logits_0: Tensor,
        z_state_0: Tensor,
        step_fn: Callable[[Tensor, object], tuple[Tensor, object]],
        init_state_fn: Callable[[Tensor, Tensor], object],
        *,
        eos_id: int,
        pad_id: int,
        max_gen_tokens: int,
        generator: torch.Generator | None = None,
        score_unperturbed_fn: Callable[[list[list[tuple[int, ...]]]], list[list[float]]]
        | None = None,
    ) -> tuple[list[list[tuple[int, ...]]], list[list[float]]]:
        """Génère `K` propositions (`k=0` gloutonne + `k=1..K-1` orthogonales + Diverse Beam)
        puis déduplique sur `tuple(tokens)` et ré-évalue exactement sous la loi unique non perturbée.

        `init_state_fn(z_perturbed [B, H, d_s], particle_idx)` initialise la proposition `k`
        (`k=0` strictement non perturbé), et `step_fn(tok_t [B], state)` avance d'un token.
        Retourne `(unique_token_seqs [B][U_b], p_tau_probs [B][U_b])` avec `sum_u p_tau <= 1`.
        """
        bsz = int(logits_0.shape[0])
        dev = logits_0.device
        vocab_sz = int(logits_0.shape[-1])
        sigma_epi = self.compute_sigma_epi(logits_0)  # [B]
        tang_dirs = self.sample_orthogonal_tangent_directions(z_state_0, generator=generator)

        proposed_seqs: list[list[tuple[int, ...]]] = [[] for _ in range(bsz)]
        k0_probs: list[float] = [0.0] * bsz
        chosen_counts = torch.zeros(
            (bsz, max_gen_tokens, vocab_sz), device=dev, dtype=torch.float32
        )

        # 1. Génération des K propositions (k=0 ancre non perturbée, k>=1 propositions répulsives)
        for k_idx in range(self.k_particles):
            if k_idx == 0:
                z_k = z_state_0
                div_w = 0.0
            else:
                u_k = tang_dirs[k_idx - 1]
                z_k = retract_gnomonic(z_state_0, sigma_epi.view(bsz, 1, 1) * u_k)
                div_w = self.lambda_div

            state_k = init_state_fn(z_k, torch.tensor(k_idx, device=dev))
            if isinstance(state_k, tuple) and len(state_k) == 2 and isinstance(state_k[1], Tensor):
                cur_state, lg_cur = state_k[0], state_k[1]
            else:
                cur_state, lg_cur = state_k, logits_0

            log_p_raw = F.log_softmax(lg_cur.float(), dim=-1)
            score_0 = log_p_raw - div_w * chosen_counts[:, 0, :]
            tok_0 = torch.argmax(score_0, dim=-1)  # [B]
            log_p_tau_k0 = (
                self.tempered_token_logprob(logits_0, tok_0, self.tau_ece) if k_idx == 0 else None
            )

            seqs_k = torch.full((bsz, max_gen_tokens), pad_id, dtype=torch.long, device=dev)
            seqs_k[:, 0] = tok_0
            finished = tok_0 == eos_id
            cur_tok = tok_0

            chosen_counts[torch.arange(bsz, device=dev), 0, tok_0] += 1.0

            for t in range(1, max_gen_tokens):
                if bool(finished.all()):
                    break
                lg_t, cur_state = step_fn(cur_tok, cur_state)
                lp_t = F.log_softmax(lg_t.float(), dim=-1)
                penalized = lp_t - div_w * chosen_counts[:, t, :]
                tok_t = torch.argmax(penalized, dim=-1)
                tok_use = torch.where(finished, pad_id, tok_t)

                if log_p_tau_k0 is not None:
                    lp_tau_t = self.tempered_token_logprob(lg_t, tok_t, self.tau_ece)
                    log_p_tau_k0 = log_p_tau_k0 + torch.where(finished, 0.0, lp_tau_t)
                seqs_k[:, t] = tok_use

                active_idx = (~finished).nonzero(as_tuple=False).squeeze(-1)
                if active_idx.numel() > 0:
                    chosen_counts[active_idx, t, tok_t[active_idx]] += 1.0

                finished = finished | (tok_t == eos_id)
                cur_tok = tok_use

            seqs_cpu = seqs_k.cpu().tolist()
            if log_p_tau_k0 is not None:
                k0_probs = [
                    float(v) for v in torch.exp(log_p_tau_k0.clamp_min(-80.0)).cpu().tolist()
                ]
            for b in range(bsz):
                seq_b: list[int] = []
                for tid in seqs_cpu[b]:
                    seq_b.append(int(tid))
                    if tid == eos_id:
                        break
                proposed_seqs[b].append(tuple(seq_b))

        # 2. Déduplication stricte sur tuple(tokens) en préservant k=0 en tête
        unique_seqs: list[list[tuple[int, ...]]] = []
        for b in range(bsz):
            seen_b: set[tuple[int, ...]] = set()
            uniq_b: list[tuple[int, ...]] = []
            for seq_t in proposed_seqs[b]:
                if seq_t not in seen_b:
                    seen_b.add(seq_t)
                    uniq_b.append(seq_t)
            unique_seqs.append(uniq_b)

        # 3. Ré-évaluation exacte sous la loi unique non perturbée du modèle gelé (Kraft <= 1)
        if score_unperturbed_fn is not None:
            return unique_seqs, score_unperturbed_fn(unique_seqs)

        max_u = max((len(u) for u in unique_seqs), default=0)
        unique_probs: list[list[float]] = [[k0_probs[b]] for b in range(bsz)]

        for u_idx in range(1, max_u):
            batch_seqs_u = [
                unique_seqs[b][u_idx] if u_idx < len(unique_seqs[b]) else unique_seqs[b][0]
                for b in range(bsz)
            ]
            lens_u = [len(s) for s in batch_seqs_u]
            max_len_u = max(lens_u)

            state_0 = init_state_fn(z_state_0, torch.tensor(0, device=dev))
            cur_st_u = (
                state_0[0]
                if isinstance(state_0, tuple)
                and len(state_0) == 2
                and isinstance(state_0[1], Tensor)
                else state_0
            )
            tok_0_u = torch.tensor([s[0] for s in batch_seqs_u], dtype=torch.long, device=dev)
            log_p_u = self.tempered_token_logprob(logits_0, tok_0_u, self.tau_ece)
            prev_tok_u = tok_0_u

            for t in range(1, max_len_u):
                active_u = torch.tensor([t < ln for ln in lens_u], dtype=torch.bool, device=dev)
                if not bool(active_u.any()):
                    break
                lg_t_u, cur_st_u = step_fn(prev_tok_u, cur_st_u)
                tok_t_u = torch.tensor(
                    [s[t] if t < len(s) else pad_id for s in batch_seqs_u],
                    dtype=torch.long,
                    device=dev,
                )
                lp_t_u = self.tempered_token_logprob(lg_t_u, tok_t_u, self.tau_ece)
                log_p_u = log_p_u + torch.where(active_u, lp_t_u, 0.0)
                prev_tok_u = tok_t_u

            probs_u = torch.exp(log_p_u.clamp_min(-80.0)).cpu().tolist()
            for b in range(bsz):
                if u_idx < len(unique_seqs[b]):
                    unique_probs[b].append(float(probs_u[b]))

        return unique_seqs, unique_probs

    def build_posterior(
        self,
        hypotheses: Sequence[tuple[str, tuple[int, ...], float, bool, tuple[object, ...]]],
    ) -> EpistemicPosterior:
        """Construit le postérieur calibré avec déduplication sur `tuple(tokens)` et `q_other > 0`.

        Chaque élément de `hypotheses` est `(text, tokens, p_tau, is_consistent_visible, probe_sig)`.
        """
        # 1. Déduplication stricte des hypothèses générées S sur tuple(tokens)
        dedup_tok: dict[
            tuple[int, ...], tuple[str, tuple[int, ...], float, bool, tuple[object, ...]]
        ] = {}
        for text, tokens, p_tau, is_ok, sig in hypotheses:
            tok_key = tuple(int(t) for t in tokens)
            p_val = max(0.0, float(p_tau))
            if tok_key not in dedup_tok or p_val > dedup_tok[tok_key][2]:
                dedup_tok[tok_key] = (text, tok_key, p_val, bool(is_ok), sig)

        kraft_sum = sum(item[2] for item in dedup_tok.values())
        kraft_violated = kraft_sum > 1.0 + 1e-6
        sum_p_explored = min(1.0, kraft_sum)
        w_other = max(self.eps_other, self.rho_ok * max(0.0, 1.0 - kraft_sum))

        # 2. Regroupement des hypothèses consistantes S_ok en classes comportementales C_m
        #    (les masses des séquences de tokens distinctes sont sommées)
        grouped: dict[tuple[object, ...], list[tuple[str, tuple[int, ...], float]]] = {}
        for text, tokens, p_val, is_ok, sig in dedup_tok.values():
            if not is_ok:
                continue
            grouped.setdefault(sig, []).append((text, tokens, p_val))

        classes: list[EpistemicClass] = []
        weights: list[float] = []
        for sig, members in grouped.items():
            best_text, best_toks, _ = max(members, key=lambda x: x[2])
            w_c = sum(m[2] for m in members)
            classes.append(
                EpistemicClass(
                    rep_text=best_text,
                    rep_tokens=best_toks,
                    weight_p_tau=w_c,
                    signature=sig,
                )
            )
            weights.append(w_c)

        z_norm = w_other + sum(weights)
        q_classes = tuple(w / z_norm for w in weights)
        q_other = w_other / z_norm
        return EpistemicPosterior(
            classes=tuple(classes),
            q_classes=q_classes,
            q_other=q_other,
            sum_p_explored=sum_p_explored,
            kraft_sum=kraft_sum,
            kraft_violated=kraft_violated,
        )

    @staticmethod
    def compute_evoi_from_distribution(
        q_classes: Sequence[float],
        q_other: float,
        class_outputs: Sequence[Hashable],
        *,
        u_abs: float = 0.0,
    ) -> float:
        """Calcule `EVOI(x)` exact à `q` gelé avec `P(bot_other | other) = 1` et `U(a, other) = 0`.

        Garantit mathématiquement `EVOI(x) >= 0` (Blackwell) pour toute loi et tout `u_abs in [0, 1)`.
        """
        if len(q_classes) != len(class_outputs):
            raise ValueError("q_classes et class_outputs doivent avoir la même longueur")
        if not q_classes:
            return 0.0

        u_a = float(u_abs)
        prior_val = max(u_a, max(float(q) for q in q_classes))

        by_outcome: dict[Hashable, list[float]] = {}
        for q_m, out_m in zip(q_classes, class_outputs, strict=True):
            by_outcome.setdefault(out_m, []).append(float(q_m))

        expected_post = float(q_other) * u_a  # issue bot_other : P(bot_other | other) = 1
        for qs in by_outcome.values():
            q_y = sum(qs)
            if q_y <= 0.0:
                continue
            best_given_y = max(u_a, max(qs) / q_y)
            expected_post += q_y * best_given_y

        evoi = expected_post - prior_val
        if -1e-13 < evoi < 0.0:
            return 0.0
        return evoi

    def select_oracle_query(
        self,
        posterior: EpistemicPosterior,
        candidate_inputs: Sequence[tuple[int, ...]],
        eval_class_fn: Callable[[EpistemicClass, tuple[int, ...]], Hashable],
        *,
        is_unsat_proven: bool = False,
        c_oracle: float | None = None,
    ) -> EpistemicQueryDecision:
        """Sélectionne la requête `x*` maximisant `EVOI(x) - c_oracle`, ou décide `Ans`/`Abst`."""
        cost = self.c_oracle if c_oracle is None else float(c_oracle)
        if is_unsat_proven:
            return EpistemicQueryDecision(
                query_oracle=False,
                best_input=None,
                best_evoi=0.0,
                best_net_gain=0.0,
                abstain=True,
                best_text=None,
            )

        if not posterior.classes:
            return EpistemicQueryDecision(
                query_oracle=False,
                best_input=None,
                best_evoi=0.0,
                best_net_gain=0.0,
                abstain=True,
                best_text=None,
            )

        best_idx = max(range(len(posterior.q_classes)), key=lambda i: posterior.q_classes[i])
        best_text = posterior.classes[best_idx].rep_text

        best_x: tuple[int, ...] | None = None
        best_evoi = 0.0
        best_net = 0.0
        evoi_violated = False
        for x in candidate_inputs:
            outs = [eval_class_fn(cls, x) for cls in posterior.classes]
            evoi_x = self.compute_evoi_from_distribution(
                posterior.q_classes, posterior.q_other, outs, u_abs=self.u_abs
            )
            if evoi_x < -1e-7:
                evoi_violated = True
            net_x = evoi_x - cost
            if net_x > best_net:
                best_net = net_x
                best_evoi = evoi_x
                best_x = x

        if best_x is not None and best_net > 0.0:
            return EpistemicQueryDecision(
                query_oracle=True,
                best_input=best_x,
                best_evoi=best_evoi,
                best_net_gain=best_net,
                abstain=False,
                best_text=best_text,
                evoi_violated=evoi_violated,
            )

        abstain = posterior.q_classes[best_idx] < self.u_abs
        return EpistemicQueryDecision(
            query_oracle=False,
            best_input=None,
            best_evoi=best_evoi,
            best_net_gain=best_net,
            abstain=abstain,
            best_text=None if abstain else best_text,
            evoi_violated=evoi_violated,
        )


# ============================================================================
# 4. `SelectiveS2FisherConsolidator` : Cache `S2` exact & Fisher-Rao (`BWT >= 0`)
# ============================================================================
@dataclass(frozen=True)
class CachedPrefixBatch:
    """Batch pré-calculé en `no_grad()` pour `SelectiveS2FisherConsolidator`."""

    x_enc: Tensor
    z_macro_0_3: Tensor
    z_1: Tensor
    targets: Tensor
    active_mask: Tensor
    active_targets: Tensor


class SelectiveS2FisherConsolidator:
    """Consolidateur `S2` : gèle `emb, Enc, RG, Macro[0..3], Dec, head`, cache préfixe & Fisher-Rao."""

    def __init__(
        self,
        model: MetaKleinV4AgentLM,
        *,
        lr: float = 2e-2,
        max_backtracks: int = 10,
        use_bf16: bool = False,
    ) -> None:
        self.model = model
        self.lr = float(lr)
        self.max_backtracks = int(max_backtracks)
        self.use_bf16 = bool(use_bf16)
        self.theta_old: dict[str, Tensor] = {}
        self.fisher_diag: dict[str, Tensor] = {}
        self.precond: dict[str, Tensor] = {}

    def s2_trainable_parameter_names(self) -> set[str]:
        """Retourne l'ensemble exact des paramètres dégelés en `S2` (`Macro[4..7] + Slots + up + cross`)."""
        split_idx = self.model.split_idx
        allowed_prefixes: list[str] = [
            f"base.macro_blocks.{i}." for i in range(split_idx, len(self.model.base.macro_blocks))
        ]
        allowed_prefixes.append("so_slots.")
        allowed_prefixes.append("base.macro_up.")
        if self.model.base.cross_read is not None:
            allowed_prefixes.append("base.cross_read.")
        return {
            name
            for name, _ in self.model.named_parameters()
            if any(name.startswith(pref) for pref in allowed_prefixes)
        }

    def configure_s2_freeze(self) -> tuple[dict[str, bool], list[tuple[str, nn.Parameter]]]:
        """Gèle `emb, Enc, RG_down, Macro[0..3], Dec, head` et retourne `(orig_flags, active_named)`."""
        orig_flags = {name: p.requires_grad for name, p in self.model.named_parameters()}
        s2_names = self.s2_trainable_parameter_names()
        active: list[tuple[str, nn.Parameter]] = []
        for name, p in self.model.named_parameters():
            is_s2 = name in s2_names
            p.requires_grad_(is_s2)
            if is_s2:
                active.append((name, p))
        return orig_flags, active

    def restore_freeze(self, orig_flags: dict[str, bool]) -> None:
        """Restaure les drapeaux `requires_grad` d'origine."""
        for name, p in self.model.named_parameters():
            if name in orig_flags:
                p.requires_grad_(orig_flags[name])

    @torch.no_grad()
    def cache_prefix_batches(
        self, batches: Sequence[tuple[Tensor, Tensor]]
    ) -> list[CachedPrefixBatch]:
        """Pré-calcule `(x_enc, z_macro_0_3, z_1)` une seule fois en `no_grad()` pour tout le cycle `S2`."""
        was_training = self.model.training
        self.model.eval()
        dev = self.model.base.emb.weight.device
        cached: list[CachedPrefixBatch] = []
        try:
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(self.use_bf16 and dev.type == "cuda")
            ):
                for ids, tgts in batches:
                    ids_d = ids.to(dev)
                    tgts_d = tgts.to(dev)
                    x_enc, z_m03, z_1 = self.model.extract_frozen_prefix(ids_d)
                    mask = tgts_d.ne(-100)
                    cached.append(
                        CachedPrefixBatch(
                            x_enc=x_enc.detach(),
                            z_macro_0_3=z_m03.detach(),
                            z_1=z_1.detach(),
                            targets=tgts_d,
                            active_mask=mask,
                            active_targets=tgts_d[mask],
                        )
                    )
        finally:
            self.model.train(was_training)
        return cached

    def compute_cached_loss(
        self,
        batch: CachedPrefixBatch,
        *,
        r_steps: int | None = None,
    ) -> Tensor:
        """Calcule la perte `S2` depuis le préfixe caché avec troncage `lm_head` sur `targets != -100`."""
        dev = batch.x_enc.device
        with torch.amp.autocast(
            "cuda", dtype=torch.bfloat16, enabled=(self.use_bf16 and dev.type == "cuda")
        ):
            out = self.model.forward_from_cached_prefix(
                batch.x_enc,
                batch.z_macro_0_3,
                batch.z_1,
                r_steps=r_steps,
                return_logits=False,
            )
            if int(batch.active_targets.numel()) > 0:
                x_act = out.x_dec[batch.active_mask]
                logits_act = self.model.base.emit_logits(x_act)
                l_ce = F.cross_entropy(logits_act.float(), batch.active_targets, reduction="mean")
            else:
                l_ce = out.x_dec.new_zeros((), dtype=torch.float32)

        return (
            l_ce.float()
            + float(self.model.cfg.lambda_jepa) * out.l_jepa.float()
            + float(self.model.cfg.lambda_bal) * out.l_bal.float()
            + out.l_contract.float()
        )

    def snapshot_and_compute_fisher(
        self,
        reservoir_cached: Sequence[CachedPrefixBatch],
        active_named: Sequence[tuple[str, nn.Parameter]],
        *,
        r_steps: int | None = None,
    ) -> None:
        """Capture `theta_old` et estime la diagonale de Fisher + préconditionneur `P` sur le réservoir."""
        self.theta_old = {n: p.detach().clone() for n, p in active_named}
        fisher_acc = {n: torch.zeros_like(p.detach(), dtype=torch.float32) for n, p in active_named}

        if reservoir_cached and active_named:
            was_training = self.model.training
            self.model.eval()
            n_b = float(len(reservoir_cached))
            params = [p for _, p in active_named]
            try:
                for batch in reservoir_cached:
                    if int(batch.active_targets.numel()) == 0:
                        continue
                    loss_r = self.compute_cached_loss(batch, r_steps=r_steps)
                    grads = torch.autograd.grad(loss_r, params, allow_unused=True)
                    for (n, _), g in zip(active_named, grads, strict=True):
                        if g is not None:
                            fisher_acc[n] = fisher_acc[n] + g.detach().float().pow(2) / n_b
            finally:
                self.model.train(was_training)
                self.model.zero_grad(set_to_none=True)

        total_sum = sum(float(f.sum().item()) for f in fisher_acc.values())
        total_cnt = sum(int(f.numel()) for f in fisher_acc.values())
        f_bar = total_sum / float(max(1, total_cnt)) + 1e-8

        self.fisher_diag = fisher_acc
        self.precond = {n: f_bar / (f + f_bar) for n, f in fisher_acc.items()}

    def _eval_reservoir_loss(
        self,
        reservoir_cached: Sequence[CachedPrefixBatch],
        *,
        r_steps: int | None = None,
    ) -> float:
        """Évalue la perte moyenne du réservoir batch par batch sans graphe autograd."""
        if not reservoir_cached:
            return 0.0
        total = 0.0
        with torch.no_grad():
            for b in reservoir_cached:
                total += float(self.compute_cached_loss(b, r_steps=r_steps).detach().float().item())
        return total / float(len(reservoir_cached))

    def _accum_reservoir_loss_and_grad(
        self,
        reservoir_cached: Sequence[CachedPrefixBatch],
        active_named: Sequence[tuple[str, nn.Parameter]],
        *,
        r_steps: int | None = None,
    ) -> tuple[float, list[Tensor]]:
        """Accumule `(loss_r, g_r)` un lot à la fois pour éviter tout pic VRAM `O(N_res)`."""
        params = [p for _, p in active_named]
        g_acc = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        if not reservoir_cached:
            return 0.0, g_acc
        n_res = float(len(reservoir_cached))
        loss_sum = 0.0
        for b in reservoir_cached:
            lb = self.compute_cached_loss(b, r_steps=r_steps).float()
            loss_sum += float(lb.detach().item())
            gs = torch.autograd.grad(lb / n_res, params, allow_unused=True)
            for idx, g in enumerate(gs):
                if g is not None:
                    g_acc[idx].add_(g.detach().float())
            del lb, gs
        return loss_sum / n_res, g_acc

    def step_natural_projected(
        self,
        new_batch: CachedPrefixBatch,
        reservoir_cached: Sequence[CachedPrefixBatch],
        active_named: Sequence[tuple[str, nn.Parameter]],
        *,
        n_new: int,
        r_steps: int | None = None,
    ) -> dict[str, float]:
        """Pas de SGD Naturel projeté dans la métrique de Fisher-Rao `P` avec backtracking strict."""
        params = [p for _, p in active_named]
        if not params:
            return {
                "loss_new": 0.0,
                "loss_r_before": 0.0,
                "loss_r_after": 0.0,
                "accepted": 1.0,
                "backtracks": 0.0,
            }

        dev = params[0].device
        was_training = self.model.training

        # 1) Gradient du réservoir en mode eval() déterministe (accumulation lot par lot O(1) VRAM)
        self.model.eval()
        try:
            loss_r_before, g_r_list = self._accum_reservoir_loss_and_grad(
                reservoir_cached, active_named, r_steps=r_steps
            )
        finally:
            self.model.train(was_training)

        # 2) Gradient sur la nouvelle tâche + pénalité quadratique Fisher-Rao
        loss_new_base = self.compute_cached_loss(new_batch, r_steps=r_steps).float()
        if self.theta_old and self.fisher_diag:
            inv_2n = 0.5 / float(max(1, n_new))
            quad_pen = loss_new_base.new_zeros((), dtype=torch.float32)
            for n, p in active_named:
                if n in self.theta_old and n in self.fisher_diag:
                    diff = p.float() - self.theta_old[n].to(device=dev, dtype=torch.float32)
                    f_n = self.fisher_diag[n].to(device=dev, dtype=torch.float32)
                    quad_pen = quad_pen + inv_2n * (f_n * diff * diff).sum()
            loss_new_tot = loss_new_base + quad_pen
        else:
            loss_new_tot = loss_new_base

        loss_new_val = float(loss_new_tot.detach().item())
        grads_new_raw = torch.autograd.grad(loss_new_tot, params, allow_unused=True)

        g_new_list = [
            g.detach().float() if g is not None else torch.zeros_like(p, dtype=torch.float32)
            for (_, p), g in zip(active_named, grads_new_raw, strict=True)
        ]
        p_list = [
            self.precond[n].to(device=dev, dtype=torch.float32)
            if n in self.precond
            else torch.ones_like(p, dtype=torch.float32)
            for n, p in active_named
        ]

        # 3) Pas trust-region Fisher-Rao invariant d'échelle dans le cône `<g_R, d>_P >= 0`
        dot_gn_gr_p = 0.0
        norm_gr_p_sq = 0.0
        for p_n, gn, gr in zip(p_list, g_new_list, g_r_list, strict=True):
            dot_gn_gr_p += float((p_n * gn * gr).sum().item())
            norm_gr_p_sq += float((p_n * gr * gr).sum().item())

        proj_coeff = min(0.0, dot_gn_gr_p) / (norm_gr_p_sq + 1e-12)
        g_proj_list = [gn - proj_coeff * gr for gn, gr in zip(g_new_list, g_r_list, strict=True)]
        norm_gp_p = math.sqrt(
            sum(
                float((p_n * gp * gp).sum().item())
                for p_n, gp in zip(p_list, g_proj_list, strict=True)
            )
        )
        norm_gr_p = math.sqrt(norm_gr_p_sq)
        if norm_gp_p > 1e-12 and norm_gr_p > 1e-12:
            inv_gp = 1.0 / norm_gp_p
            inv_gr = 0.5 / norm_gr_p
            g_step_list = [
                gp * inv_gp + gr * inv_gr for gp, gr in zip(g_proj_list, g_r_list, strict=True)
            ]
        elif norm_gp_p > 1e-12:
            inv_gp = 1.0 / norm_gp_p
            g_step_list = [gp * inv_gp for gp in g_proj_list]
        else:
            g_step_list = [torch.zeros_like(gp) for gp in g_proj_list]

        # 4) Backtracking monotone avec revert strict (BWT >= 0 garanti)
        theta_cur = [p.detach().clone() for p in params]
        eta = self.lr
        bt_used = 0
        loss_r_after = loss_r_before
        accepted = False

        self.model.eval()
        try:
            for bt in range(self.max_backtracks + 1):
                with torch.no_grad():
                    for p, p_0, p_n, gs in zip(params, theta_cur, p_list, g_step_list, strict=True):
                        p.copy_((p_0.float() - eta * p_n * gs).to(p.dtype))
                loss_r_after = self._eval_reservoir_loss(reservoir_cached, r_steps=r_steps)
                bt_used = bt
                if math.isfinite(loss_r_after) and (
                    not reservoir_cached or loss_r_after <= loss_r_before
                ):
                    accepted = True
                    break
                if bt < self.max_backtracks:
                    eta *= 0.5
        finally:
            self.model.train(was_training)

        if not accepted:
            with torch.no_grad():
                for p, p_0 in zip(params, theta_cur, strict=True):
                    p.copy_(p_0)
            loss_r_after = loss_r_before

        self.model.zero_grad(set_to_none=True)
        return {
            "loss_new": loss_new_val,
            "loss_r_before": loss_r_before,
            "loss_r_after": loss_r_after,
            "backtracks": float(bt_used),
            "accepted": 1.0 if accepted else 0.0,
        }

    def consolidate(
        self,
        new_batches: Sequence[tuple[Tensor, Tensor]],
        reservoir_batches: Sequence[tuple[Tensor, Tensor]],
        *,
        epochs: int = 3,
        r_steps: int | None = None,
    ) -> dict[str, float]:
        """Exécute un cycle complet `S2` (pré-cache + Fisher + pas naturels projetés)."""
        if not new_batches:
            return {
                "steps": 0.0,
                "accepted_steps": 0.0,
                "loss_r_start": 0.0,
                "loss_r_end": 0.0,
                "bwt_loss_delta": 0.0,
                "trainable_frac": 0.0,
            }

        orig_flags, active_named = self.configure_s2_freeze()
        was_training = self.model.training
        was_enc_t = [b.training for b in self.model.base.enc_blocks]
        was_dec_t = [b.training for b in self.model.base.dec_blocks]
        was_low_t = [b.training for b in self.model.base.macro_blocks[: self.model.split_idx]]

        total_params = sum(p.numel() for p in self.model.parameters())
        active_params = sum(p.numel() for _, p in active_named)
        trainable_frac = float(active_params) / float(max(1, total_params))

        try:
            self.model.base.enc_blocks.eval()
            for b in self.model.base.macro_blocks[: self.model.split_idx]:
                b.eval()
            self.model.base.dec_blocks.eval()

            cached_new = self.cache_prefix_batches(new_batches)
            cached_res = self.cache_prefix_batches(reservoir_batches)
            self.snapshot_and_compute_fisher(cached_res, active_named, r_steps=r_steps)

            self.model.eval()
            loss_r_start = self._eval_reservoir_loss(cached_res, r_steps=r_steps)
            self.model.train()
            self.model.base.enc_blocks.eval()
            for b in self.model.base.macro_blocks[: self.model.split_idx]:
                b.eval()
            self.model.base.dec_blocks.eval()

            n_new_items = sum(int(b.active_targets.numel()) for b in cached_new)
            steps = 0
            acc_steps = 0
            last_res: dict[str, float] = {}
            for _ in range(max(1, int(epochs))):
                for nb in cached_new:
                    res = self.step_natural_projected(
                        nb,
                        cached_res,
                        active_named,
                        n_new=max(1, n_new_items),
                        r_steps=r_steps,
                    )
                    steps += 1
                    acc_steps += int(res["accepted"])
                    last_res = res

            self.model.eval()
            loss_r_end = self._eval_reservoir_loss(cached_res, r_steps=r_steps)

            return {
                "steps": float(steps),
                "accepted_steps": float(acc_steps),
                "loss_r_start": loss_r_start,
                "loss_r_end": loss_r_end,
                "bwt_loss_delta": loss_r_start - loss_r_end,
                "loss_new_last": float(last_res.get("loss_new", 0.0)),
                "trainable_frac": trainable_frac,
            }
        finally:
            self.restore_freeze(orig_flags)
            self.model.train(was_training)
            for b, fl in zip(self.model.base.enc_blocks, was_enc_t, strict=True):
                b.train(fl)
            for b, fl in zip(self.model.base.dec_blocks, was_dec_t, strict=True):
                b.train(fl)
            for b, fl in zip(
                self.model.base.macro_blocks[: self.model.split_idx], was_low_t, strict=True
            ):
                b.train(fl)
