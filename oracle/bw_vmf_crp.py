"""Primitive unifiée `BW-vMF-CRP` : mémoire associative blanchie bornée `O(1)` en `T` sur `(S^{d_h-1})^H`.

Implémente exactement la spécification figée `reviews/bw_vmf_crp_dual_neon_design.md` (§4) :
  - Zéro `K_0`, zéro `eps_sat`, zéro `KP` dans l'état (`48.50 KB` FP32 en SRAM à `M=d_h=64`).
  - Exactement 2 constantes sans dimension : `cos_0 = 0.65`, `kappa = 8.0` (`gamma = 1/(kappa*M)`).
  - Read-BEFORE-Write (Éq. 1), routage Match-or-Birth + stick-breaking exact sans slot zombie
    et surprise `sigma_t` lisse (Éq. 2), EMA convexe contractante + blanchiment borné relaxé
    sur `(0, I]` + mise à jour incrémentale exacte de `d_K` (Éq. 3).
  - Référence exacte PyTorch autograd (`bw_vmf_crp_scan_ref`), backward manuel exact
    (`bw_vmf_crp_backward_ref`) et noyaux Triton fusionnés SRAM (`_bw_vmf_crp_fwd_kernel`,
    `_bw_vmf_crp_bwd_kernel`, `_BWVMFCRPAutogradFn`) avec fallback transparent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from oracle.geodesic_fixed_point import (
    AdaptiveOutput,
    EquilibriumOutput,
    _select_query_vel,
)
from oracle.householder_wy import (
    _causal_conv1d_forward,
    _causal_conv1d_step,
    _init_identity_causal_conv,
)
from oracle.sphere_vcycle_dm import _SphericalFPLMBase, _tau_from_raw
from oracle.ttt_vmf import exp_sphere_step
from oracle.unified_od_lm import max_sphere_norm_drift
from torch import Tensor, nn

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False

_EPS = 1e-8
_LOG_EPS = 1e-30
_MIN_COUNT_ACTIVE = 1e-12
_STICK_BREAK_LOG_CUT = -50.0


@dataclass(frozen=True)
class BWVMFCRPState:
    """État récurrent `O(1)` en `T` d'une couche `BWVMFCRPLayer` (tenseurs contigus FP32)."""

    keys: Tensor  # [B, H, M, d_h]
    values: Tensor  # [B, H, M, d_h]
    prec: Tensor  # [B, H, d_h, d_h], symétrique dans (0, I]
    counts: Tensor  # [B, H, M], dans [0, 1]
    d_k: Tensor  # [B, H, M], diag(K P K^T) > 0 (1.0 sur slots vides)
    conv_q: Tensor | None = None  # [B, d_model, k-1] si use_conv
    conv_k: Tensor | None = None  # [B, d_model, k-1] si use_conv
    conv_v: Tensor | None = None  # [B, d_model, k-1] si use_conv


@dataclass(frozen=True)
class BWVMFCRPCache:
    """Cache d'historique pré-écriture (`t -> état t-1`) partagé pour les lectures `r >= 2`."""

    k_hist: Tensor  # [T, B, H, M, d_h], différenciable si r=1 avec grad
    v_hist: Tensor  # [T, B, H, M, d_h], différenciable si r=1 avec grad
    p_hist: Tensor  # [T, B, H, d_h, d_h], détaché
    c_hist: Tensor  # [T, B, H, M], détaché
    dk_live_hist: Tensor  # [T, B, H, M], diag(K P K^T) vivant calculé une fois


@dataclass(frozen=True)
class BWVMFCRPConfig:
    """Configuration du modèle bouclé sphérique pur `BWVMFCRPLoopedLM`."""

    vocab_size: int = 8
    d_model: int = 96
    n_blocks_per_iter: int = 2
    n_heads: int = 3
    d_ff: int = 248
    n_slots: int = 64
    cos_0: float = 0.65
    kappa: float = 8.0
    tau_min: float = 4.0
    tau_max: float = 32.0
    tau_init: float = 8.0
    alpha_bias: float = -6.0
    gate_bias: float = 2.0
    beta_bias: float = 2.0
    lam_fp: float = 0.05
    lam_0_init: float = 0.03
    use_x0_skip: bool = True
    tie_weights: bool = False
    use_triton: bool = True
    persistent_memory: bool = False
    learn_read_null: bool = False
    read_null_init: float = 0.35
    chunk_size: int = 64
    use_conv: bool = False
    conv_kernel: int = 4
    k_train: int = 1

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def d_sphere(self) -> int:
        return self.head_dim


def _raw_tau_for_init(tau_init: float, tau_min: float, tau_max: float) -> float:
    """Inverse sigmoïde de `tau = tau_min + (tau_max - tau_min) * sigmoid(raw_tau)`."""
    if not (tau_min < tau_init < tau_max):
        raise ValueError(f"Exige tau_min < tau_init < tau_max ({tau_min}, {tau_init}, {tau_max})")
    ratio = (tau_init - tau_min) / (tau_max - tau_min)
    return math.log(ratio / (1.0 - ratio))


def _tau_bounded(raw_tau: Tensor, tau_min: float, tau_max: float) -> Tensor:
    """Borne la température par tête dans `(tau_min, tau_max)`."""
    return tau_min + (tau_max - tau_min) * torch.sigmoid(raw_tau.float())


def _stick_breaking_exact(c_rt: Tensor, tau_det: Tensor, n_slots: int) -> Tensor:
    """Stick-breaking algébrique exact sans constante `0.9999` ni slot zombie."""
    c_min = c_rt.min(dim=-1, keepdim=True).values
    u = torch.exp(-(tau_det * float(n_slots)) * (c_rt - c_min))
    log_1mu = torch.log((1.0 - u).clamp_min(_LOG_EPS))
    excl_log = torch.cumsum(log_1mu, dim=-1) - log_1mu
    safe_exp = torch.exp(excl_log.clamp_min(_STICK_BREAK_LOG_CUT))
    return torch.where(excl_log > _STICK_BREAK_LOG_CUT, u * safe_exp, torch.zeros_like(u))


def bw_vmf_crp_init_state(
    batch_size: int,
    n_heads: int,
    n_slots: int,
    head_dim: int,
    device: torch.device,
) -> BWVMFCRPState:
    """Initialise l'état `(0, 0, I, 0, 1)` en FP32 contigu sur `device`."""
    keys = torch.zeros((batch_size, n_heads, n_slots, head_dim), device=device, dtype=torch.float32)
    values = torch.zeros(
        (batch_size, n_heads, n_slots, head_dim), device=device, dtype=torch.float32
    )
    eye = torch.eye(head_dim, device=device, dtype=torch.float32)
    prec = eye.view(1, 1, head_dim, head_dim).expand(batch_size, n_heads, -1, -1).contiguous()
    counts = torch.zeros((batch_size, n_heads, n_slots), device=device, dtype=torch.float32)
    d_k = torch.ones((batch_size, n_heads, n_slots), device=device, dtype=torch.float32)
    return BWVMFCRPState(keys=keys, values=values, prec=prec, counts=counts, d_k=d_k)


def bw_vmf_crp_step_ref(
    q_t: Tensor,
    k_t: Tensor,
    v_t: Tensor,
    g_t: Tensor,
    beta_t: Tensor,
    alpha_t: Tensor,
    state: BWVMFCRPState,
    tau: Tensor,
    *,
    b_null: Tensor | None = None,
    cos_0: float = 0.65,
    kappa: float = 8.0,
    use_live_dk: bool = True,
) -> tuple[Tensor, BWVMFCRPState]:
    """Un pas causal exact `BW-vMF-CRP` en FP32 (Read-BEFORE-Write, sémantique `detach` figée).

    Formes : `q_t, k_t, v_t [B, H, d_h]`, `g_t, beta_t, alpha_t [B, H, 1]`, `tau [1, H, 1]`.
    `b_null` (optionnel, `[H]` ou `[1, H, 1]`) fixe le seuil nul de lecture (Éq. 1 uniquement) ;
    l'écriture (Éq. 2) conserve toujours `cos_0`.
    """
    n_heads = int(state.keys.shape[1])
    n_slots = int(state.keys.shape[2])
    head_dim = int(state.keys.shape[3])
    gamma = 1.0 / (kappa * float(n_slots))

    k_prev = state.keys
    v_prev = state.values
    p_det = state.prec.detach()
    c_det = state.counts.detach()
    dk_det = state.d_k.detach()
    log_c = torch.log(c_det.clamp_min(_LOG_EPS))

    # Éq. 1 — Lecture causale à masse nulle sur l'état t-1 (K, V vivants ; P, c détachés)
    if use_live_dk:
        pk_all = torch.matmul(k_prev, p_det)  # [B, H, M, d_h]
        dk_read = (k_prev * pk_all).sum(dim=-1).clamp_min(_EPS)
    else:
        dk_read = dk_det.clamp_min(_EPS)
    pq = torch.matmul(p_det, q_t.unsqueeze(-1)).squeeze(-1)  # [B, H, d_h]
    qpq = (q_t * pq).sum(dim=-1).clamp_min(_EPS)  # [B, H]
    s_q = (k_prev * pq.unsqueeze(-2)).sum(dim=-1) * torch.rsqrt(dk_read * qpq.unsqueeze(-1))
    logits_q = log_c + tau * s_q
    log_null_write = tau * cos_0
    log_null_read = (
        tau * b_null.float().view(1, n_heads, 1) if b_null is not None else log_null_write
    )
    lse_occ_q = torch.logsumexp(logits_q, dim=-1, keepdim=True)
    lse_all = torch.logaddexp(lse_occ_q, log_null_read)
    a_t = torch.exp(logits_q - lse_all)
    y_t = (a_t.unsqueeze(-1) * v_prev).sum(dim=-2)

    # Éq. 2 — Routage Match-or-Birth & surprise lisse (état t-1 entièrement détaché)
    k_rt = k_prev.detach()
    v_rt = v_prev.detach()
    pk = torch.matmul(p_det, k_t.unsqueeze(-1)).squeeze(-1)  # [B, H, d_h]
    kpk = (k_t * pk).sum(dim=-1).clamp_min(_EPS)  # [B, H]
    k_prev_pk_live = (k_rt * pk.unsqueeze(-2)).sum(dim=-1)  # [B, H, M]
    s_k = k_prev_pk_live * torch.rsqrt(dk_det.clamp_min(_EPS) * kpk.unsqueeze(-1))
    logits_k = log_c + tau * s_k
    p_match = F.softmax(logits_k, dim=-1)
    occ_ev = (p_match * logits_k).sum(dim=-1, keepdim=True)
    p_birth = torch.sigmoid(log_null_write - occ_ev)
    b = _stick_breaking_exact(c_det, tau.detach(), n_slots)
    p_w = (1.0 - p_birth) * p_match + p_birth * b

    v_hat = (p_match.detach().unsqueeze(-1) * v_rt).sum(dim=-2)
    diff_v = v_hat - v_t
    v_dist_sq = (diff_v * diff_v).sum(dim=-1, keepdim=True)
    sigma_t = 1.0 - torch.exp((-0.5 * kappa) * v_dist_sq)
    g_eff = g_t * sigma_t
    b_eff = g_eff * p_birth * b
    alpha_eff = alpha_t * g_eff

    # Éq. 3 — Mise à jour contractante (K, V, c) + blanchiment borné P + d_K exact
    a_coef = (1.0 - b_eff) * (1.0 - alpha_eff) * c_det
    b_coef = g_eff * p_w
    s_k_mat = a_coef.unsqueeze(-1) * k_prev + b_coef.unsqueeze(-1) * k_t.unsqueeze(-2)
    r_sq = (s_k_mat * s_k_mat).sum(dim=-1) + _EPS
    k_new = s_k_mat * torch.rsqrt(r_sq).unsqueeze(-1)

    c_dec = (1.0 - alpha_eff) * c_det
    c_new = c_dec + b_coef * (1.0 - c_dec)

    w_v = g_eff * beta_t * p_w
    d_v = (1.0 - w_v) * (1.0 - b_eff) * (1.0 - alpha_eff)
    v_new = d_v.unsqueeze(-1) * v_prev + w_v.unsqueeze(-1) * v_t.unsqueeze(-2)

    with torch.no_grad():
        g_eff_det = g_eff.detach()  # [B, H, 1]
        k_t_det = k_t.detach()  # [B, H, d_h]
        gam_g = (gamma * g_eff_det).unsqueeze(-1)  # [B, H, 1, 1]
        gam_g_1d = gamma * g_eff_det  # [B, H, 1]
        eye = torch.eye(head_dim, device=p_det.device, dtype=torch.float32).view(
            1, 1, head_dim, head_dim
        )
        p_tilde = (1.0 - gam_g) * p_det + gam_g * eye
        ptk = torch.matmul(p_tilde, k_t_det.unsqueeze(-1)).squeeze(-1)  # [B, H, d_h]
        kptk = (k_t_det * ptk).sum(dim=-1, keepdim=True).clamp_min(0.0)  # [B, H, 1]
        kg = kappa * g_eff_det
        eta_p = kg / (1.0 + kg * kptk)  # [B, H, 1]
        p_new = p_tilde - eta_p.unsqueeze(-1) * (ptk.unsqueeze(-1) * ptk.unsqueeze(-2))
        p_new = 0.5 * (p_new + p_new.transpose(-1, -2))

        a_det = a_coef.detach()
        b_det = b_coef.detach()
        r_sq_det = r_sq.detach()
        pk_det = torch.matmul(p_det, k_t_det.unsqueeze(-1)).squeeze(-1)
        kpk_det = (k_t_det * pk_det).sum(dim=-1, keepdim=True).clamp_min(_EPS)
        k_prev_pk_det = (k_rt * pk_det.unsqueeze(-2)).sum(dim=-1)
        dk_tmp = (
            a_det * a_det * dk_det + 2.0 * a_det * b_det * k_prev_pk_det + b_det * b_det * kpk_det
        ) / r_sq_det
        k_new_det = k_new.detach()
        k_new_norm_sq = (k_new_det * k_new_det).sum(dim=-1)
        dk_tilde = (1.0 - gam_g_1d) * dk_tmp + gam_g_1d * k_new_norm_sq
        k_new_ptk = (k_new_det * ptk.unsqueeze(-2)).sum(dim=-1)
        dk_new = (dk_tilde - eta_p * (k_new_ptk * k_new_ptk)).clamp_min(_EPS)
        c_new_det = c_new.detach()
        dk_new = torch.where(c_new_det > _MIN_COUNT_ACTIVE, dk_new, torch.ones_like(dk_new))

    return y_t, BWVMFCRPState(keys=k_new, values=v_new, prec=p_new, counts=c_new, d_k=dk_new)


def _run_scan_ref(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    alpha: Tensor,
    tau: Tensor,
    init_state: BWVMFCRPState | None,
    *,
    b_null: Tensor | None,
    cos_0: float,
    kappa: float,
    use_live_dk: bool,
    save_history: bool,
) -> tuple[Tensor, BWVMFCRPState, tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None]:
    """Scan séquentiel FP32 de référence avec capture optionnelle de l'état pré-écriture `t-1`."""
    seq_len, bsz, n_heads, head_dim = q.shape
    state = (
        bw_vmf_crp_init_state(bsz, n_heads, 64, head_dim, q.device)
        if init_state is None
        else init_state
    )
    tau_view = tau.view(1, n_heads, 1).float()
    b_null_view = b_null.view(1, n_heads, 1).float() if b_null is not None else None
    ys: list[Tensor] = []
    k_hists: list[Tensor] = []
    v_hists: list[Tensor] = []
    p_hists: list[Tensor] = []
    c_hists: list[Tensor] = []
    dk_hists: list[Tensor] = []
    with torch.autocast(device_type=q.device.type, enabled=False):
        qf, kf, vf = q.float(), k.float(), v.float()
        gf, bf, af = g.float(), beta.float(), alpha.float()
        for t in range(seq_len):
            if save_history:
                k_hists.append(state.keys)
                v_hists.append(state.values)
                p_hists.append(state.prec.detach())
                c_hists.append(state.counts.detach())
                dk_hists.append(state.d_k.detach())
            y_t, state = bw_vmf_crp_step_ref(
                qf[t],
                kf[t],
                vf[t],
                gf[t],
                bf[t],
                af[t],
                state,
                tau_view,
                b_null=b_null_view,
                cos_0=cos_0,
                kappa=kappa,
                use_live_dk=use_live_dk,
            )
            ys.append(y_t)
    hist: tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None = None
    if save_history:
        hist = (
            torch.stack(k_hists, dim=0),
            torch.stack(v_hists, dim=0),
            torch.stack(p_hists, dim=0),
            torch.stack(c_hists, dim=0),
            torch.stack(dk_hists, dim=0),
        )
    return torch.stack(ys, dim=0), state, hist


def bw_vmf_crp_scan_ref(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    alpha: Tensor,
    tau: Tensor,
    init_state: BWVMFCRPState | None = None,
    *,
    b_null: Tensor | None = None,
    cos_0: float = 0.65,
    kappa: float = 8.0,
    use_live_dk: bool = True,
) -> tuple[Tensor, BWVMFCRPState]:
    """Scan séquentiel de référence PyTorch sur `q, k, v [T, B, H, d_h]` et portes `[T, B, H, 1]`."""
    y, state, _ = _run_scan_ref(
        q,
        k,
        v,
        g,
        beta,
        alpha,
        tau,
        init_state,
        b_null=b_null,
        cos_0=cos_0,
        kappa=kappa,
        use_live_dk=use_live_dk,
        save_history=False,
    )
    return y, state


def bw_vmf_crp_scan_with_history_ref(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    alpha: Tensor,
    tau: Tensor,
    init_state: BWVMFCRPState | None = None,
    *,
    b_null: Tensor | None = None,
    cos_0: float = 0.65,
    kappa: float = 8.0,
    use_live_dk: bool = True,
) -> tuple[Tensor, BWVMFCRPState, tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]:
    """Scan séquentiel retournant aussi `(k_hist, v_hist, p_hist, c_hist, dk_hist)` pré-écriture.

    `k_hist[t] = K_{t-1}` et `v_hist[t] = V_{t-1}` restent différenciables dans autograd,
    tandis que `p_hist`, `c_hist`, `dk_hist` sont détachés (strictement causal `j < t`).
    """
    y, state, hist = _run_scan_ref(
        q,
        k,
        v,
        g,
        beta,
        alpha,
        tau,
        init_state,
        b_null=b_null,
        cos_0=cos_0,
        kappa=kappa,
        use_live_dk=use_live_dk,
        save_history=True,
    )
    assert hist is not None
    return y, state, hist


def bw_vmf_crp_backward_ref(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    alpha: Tensor,
    tau: Tensor,
    dy: Tensor,
    init_state: BWVMFCRPState,
    *,
    b_null: Tensor | None = None,
    d_keys_final: Tensor | None = None,
    d_values_final: Tensor | None = None,
    d_k_hist: Tensor | None = None,
    d_v_hist: Tensor | None = None,
    cos_0: float = 0.65,
    kappa: float = 8.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Backward manuel exact (boucle inverse pure PyTorch) miroir du noyau Triton SRAM.

    Retourne `(dq, dk, dv, dg, dbeta, dalpha, dtau, db_null, d_keys_init, d_values_init)`.
    Supporte les gradients entrants sur l'historique pré-écriture `(d_k_hist, d_v_hist)`.
    """
    seq_len, bsz, n_heads, _head_dim = q.shape
    n_slots = int(init_state.keys.shape[2])
    gamma = 1.0 / (kappa * float(n_slots))

    qf, kf, vf = q.detach().float(), k.detach().float(), v.detach().float()
    gf, bf, af = g.detach().float(), beta.detach().float(), alpha.detach().float()
    tau_f = tau.detach().float().view(1, n_heads, 1)
    b_null_f = (
        b_null.detach().float().view(1, n_heads, 1)
        if b_null is not None
        else torch.full((1, n_heads, 1), float(cos_0), device=qf.device, dtype=torch.float32)
    )
    dy_f = dy.detach().float()
    dkh_f = d_k_hist.detach().float() if d_k_hist is not None else None
    dvh_f = d_v_hist.detach().float() if d_v_hist is not None else None
    log_null_write = tau_f * cos_0
    log_null_read = tau_f * b_null_f

    # 1. Passe avant sans grad : enregistre l'état avant chaque pas t
    k_hist: list[Tensor] = []
    v_hist: list[Tensor] = []
    p_hist: list[Tensor] = []
    c_hist: list[Tensor] = []
    dk_hist: list[Tensor] = []
    st = BWVMFCRPState(
        keys=init_state.keys.detach().float().clone(),
        values=init_state.values.detach().float().clone(),
        prec=init_state.prec.detach().float().clone(),
        counts=init_state.counts.detach().float().clone(),
        d_k=init_state.d_k.detach().float().clone(),
    )
    with torch.no_grad():
        for t in range(seq_len):
            k_hist.append(st.keys)
            v_hist.append(st.values)
            p_hist.append(st.prec)
            c_hist.append(st.counts)
            dk_hist.append(st.d_k)
            _, st = bw_vmf_crp_step_ref(
                qf[t],
                kf[t],
                vf[t],
                gf[t],
                bf[t],
                af[t],
                st,
                tau_f,
                b_null=b_null_f,
                cos_0=cos_0,
                kappa=kappa,
                use_live_dk=True,
            )

    # 2. Boucle inverse exacte t = T-1 .. 0
    dq = torch.zeros_like(qf)
    dk = torch.zeros_like(kf)
    dv = torch.zeros_like(vf)
    dg = torch.zeros_like(gf)
    dbeta = torch.zeros_like(bf)
    dalpha = torch.zeros_like(af)
    dtau_bh = torch.zeros((bsz, n_heads, 1), device=qf.device, dtype=torch.float32)
    db_null_bh = torch.zeros((bsz, n_heads, 1), device=qf.device, dtype=torch.float32)

    dk_out = (
        torch.zeros_like(st.keys) if d_keys_final is None else d_keys_final.detach().float().clone()
    )
    dv_out = (
        torch.zeros_like(st.values)
        if d_values_final is None
        else d_values_final.detach().float().clone()
    )

    for t in range(seq_len - 1, -1, -1):
        k_prev = k_hist[t]
        v_prev = v_hist[t]
        p_prev = p_hist[t]
        c_prev = c_hist[t]
        dk_prev = dk_hist[t]

        qt, kt, vt = qf[t], kf[t], vf[t]
        gt, bt, at = gf[t], bf[t], af[t]
        dyt = dy_f[t]

        log_c = torch.log(c_prev.clamp_min(_LOG_EPS))

        # Recompute forward step t (exact FP32)
        pk_all = torch.matmul(k_prev, p_prev)  # [B, H, M, d_h]
        dk_live_raw = (k_prev * pk_all).sum(dim=-1)
        dk_live = dk_live_raw.clamp_min(_EPS)
        mask_dk = (dk_live_raw > _EPS).to(torch.float32)

        pq = torch.matmul(p_prev, qt.unsqueeze(-1)).squeeze(-1)
        qpq_raw = (qt * pq).sum(dim=-1)
        qpq = qpq_raw.clamp_min(_EPS)
        mask_q = (qpq_raw > _EPS).to(torch.float32)
        inv_sq_q = torch.rsqrt(qpq)
        inv_sq_dk_live = torch.rsqrt(dk_live)
        s_q = (k_prev * pq.unsqueeze(-2)).sum(dim=-1) * inv_sq_dk_live * inv_sq_q.unsqueeze(-1)
        logits_q = log_c + tau_f * s_q
        lse_occ_q = torch.logsumexp(logits_q, dim=-1, keepdim=True)
        lse_all = torch.logaddexp(lse_occ_q, log_null_read)
        a_t = torch.exp(logits_q - lse_all)
        a_null = torch.exp(log_null_read - lse_all)

        pk = torch.matmul(p_prev, kt.unsqueeze(-1)).squeeze(-1)
        kpk_raw = (kt * pk).sum(dim=-1)
        kpk = kpk_raw.clamp_min(_EPS)
        mask_k = (kpk_raw > _EPS).to(torch.float32)
        inv_sq_k = torch.rsqrt(kpk)
        inv_sq_dk_det = torch.rsqrt(dk_prev.clamp_min(_EPS))
        s_k = (k_prev * pk.unsqueeze(-2)).sum(dim=-1) * inv_sq_dk_det * inv_sq_k.unsqueeze(-1)
        logits_k = log_c + tau_f * s_k
        p_match = F.softmax(logits_k, dim=-1)
        occ_ev = (p_match * logits_k).sum(dim=-1, keepdim=True)
        p_birth = torch.sigmoid(log_null_write - occ_ev)
        b = _stick_breaking_exact(c_prev, tau_f, n_slots)
        p_w = (1.0 - p_birth) * p_match + p_birth * b

        v_hat = (p_match.unsqueeze(-1) * v_prev).sum(dim=-2)
        diff_v = v_hat - vt
        v_dist_sq = (diff_v * diff_v).sum(dim=-1, keepdim=True)
        exp_v = torch.exp((-0.5 * kappa) * v_dist_sq)
        sigma_t = 1.0 - exp_v
        g_eff = gt * sigma_t
        b_eff = g_eff * p_birth * b
        alpha_eff = at * g_eff

        a_coef = (1.0 - b_eff) * (1.0 - alpha_eff) * c_prev
        b_coef = g_eff * p_w
        s_k_mat = a_coef.unsqueeze(-1) * k_prev + b_coef.unsqueeze(-1) * kt.unsqueeze(-2)
        r_sq = (s_k_mat * s_k_mat).sum(dim=-1) + _EPS
        inv_r = torch.rsqrt(r_sq)
        k_new = s_k_mat * inv_r.unsqueeze(-1)

        w_v = g_eff * bt * p_w
        d_v = (1.0 - w_v) * (1.0 - b_eff) * (1.0 - alpha_eff)

        # B1. Éq. 3 backward (depuis dk_out, dv_out)
        dv_prev_v = d_v.unsqueeze(-1) * dv_out
        dv_t = (w_v.unsqueeze(-1) * dv_out).sum(dim=-2)
        d_d_v = (dv_out * v_prev).sum(dim=-1)
        d_w_v = (dv_out * vt.unsqueeze(-2)).sum(dim=-1)
        oma_b_a = (1.0 - b_eff) * (1.0 - alpha_eff)
        d_w_v_tot = d_w_v - d_d_v * oma_b_a
        d_b_eff_v = -d_d_v * (1.0 - w_v) * (1.0 - alpha_eff)
        d_alpha_eff_v = -(d_d_v * (1.0 - w_v) * (1.0 - b_eff)).sum(dim=-1, keepdim=True)
        dbeta_t = (d_w_v_tot * g_eff * p_w).sum(dim=-1, keepdim=True)
        d_g_eff_v = (d_w_v_tot * bt * p_w).sum(dim=-1, keepdim=True)
        d_p_w_v = d_w_v_tot * (g_eff * bt)

        dot_dk_k = (dk_out * k_new).sum(dim=-1)
        d_s_k_mat = inv_r.unsqueeze(-1) * (dk_out - dot_dk_k.unsqueeze(-1) * k_new)
        dk_prev_k = a_coef.unsqueeze(-1) * d_s_k_mat
        dk_t_k = (b_coef.unsqueeze(-1) * d_s_k_mat).sum(dim=-2)
        d_a_coef = (d_s_k_mat * k_prev).sum(dim=-1)
        d_b_coef = (d_s_k_mat * kt.unsqueeze(-2)).sum(dim=-1)
        d_b_eff_k = -d_a_coef * (1.0 - alpha_eff) * c_prev
        d_alpha_eff_k = -(d_a_coef * (1.0 - b_eff) * c_prev).sum(dim=-1, keepdim=True)
        d_g_eff_k = (d_b_coef * p_w).sum(dim=-1, keepdim=True)
        d_p_w_k = d_b_coef * g_eff

        d_b_eff = d_b_eff_v + d_b_eff_k
        d_alpha_eff = d_alpha_eff_v + d_alpha_eff_k
        d_p_w = d_p_w_v + d_p_w_k
        d_g_eff = d_g_eff_v + d_g_eff_k

        # B2. Éq. 2 backward (routage + surprise)
        dalpha_t = d_alpha_eff * g_eff
        d_g_eff = d_g_eff + d_alpha_eff * at
        d_g_eff = d_g_eff + (d_b_eff * p_birth * b).sum(dim=-1, keepdim=True)
        d_p_birth_b = (d_b_eff * g_eff * b).sum(dim=-1, keepdim=True)

        dg_t = d_g_eff * sigma_t
        d_sigma_t = d_g_eff * gt
        dv_t = dv_t + (d_sigma_t * (kappa * exp_v)) * (vt - v_hat)

        d_p_match = d_p_w * (1.0 - p_birth)
        d_p_birth = d_p_birth_b + (d_p_w * (b - p_match)).sum(dim=-1, keepdim=True)
        d_zb = d_p_birth * p_birth * (1.0 - p_birth)
        dtau_birth = d_zb * cos_0
        d_occ_ev = -d_zb

        dot_pm = (d_p_match * p_match).sum(dim=-1, keepdim=True)
        d_logits_k = p_match * (d_p_match - dot_pm + d_occ_ev * (1.0 + logits_k - occ_ev))
        dtau_k = (d_logits_k * s_k).sum(dim=-1, keepdim=True)
        d_sk = d_logits_k * tau_f

        u_k = d_sk * inv_sq_dk_det * inv_sq_k.unsqueeze(-1)
        d_pk = (u_k.unsqueeze(-1) * k_prev).sum(dim=-2)
        d_kpk_raw = -0.5 * (d_sk * s_k).sum(dim=-1) * (mask_k / kpk)
        dk_t_route = torch.matmul(
            p_prev, (d_pk + 2.0 * d_kpk_raw.unsqueeze(-1) * kt).unsqueeze(-1)
        ).squeeze(-1)
        dk_t = dk_t_k + dk_t_route

        # B3. Éq. 1 backward (lecture causale + terme exact non biaisé d_K)
        dv_prev_y = a_t.unsqueeze(-1) * dyt.unsqueeze(-2)
        d_a = (v_prev * dyt.unsqueeze(-2)).sum(dim=-1)
        dot_a = (a_t * d_a).sum(dim=-1, keepdim=True)
        d_logits_q = a_t * (d_a - dot_a)
        d_log_null = -a_null * dot_a
        dtau_q = (d_logits_q * s_q).sum(dim=-1, keepdim=True) + d_log_null * b_null_f
        db_null_q = d_log_null * tau_f
        d_sq = d_logits_q * tau_f

        u_q = d_sq * inv_sq_dk_live * inv_sq_q.unsqueeze(-1)
        d_pq = (u_q.unsqueeze(-1) * k_prev).sum(dim=-2)
        d_qpq_raw = -0.5 * (d_sq * s_q).sum(dim=-1) * (mask_q / qpq)
        dq_t = torch.matmul(
            p_prev, (d_pq + 2.0 * d_qpq_raw.unsqueeze(-1) * qt).unsqueeze(-1)
        ).squeeze(-1)

        w_kp = (d_sq * s_q / dk_live) * mask_dk
        dk_prev_y = u_q.unsqueeze(-1) * pq.unsqueeze(-2) - torch.matmul(
            w_kp.unsqueeze(-1) * k_prev, p_prev
        )

        dq[t] = dq_t
        dk[t] = dk_t
        dv[t] = dv_t
        dg[t] = dg_t
        dbeta[t] = dbeta_t
        dalpha[t] = dalpha_t
        dtau_bh = dtau_bh + dtau_q + dtau_k + dtau_birth
        db_null_bh = db_null_bh + db_null_q

        dk_out = dk_prev_k + dk_prev_y
        dv_out = dv_prev_v + dv_prev_y
        if dkh_f is not None:
            dk_out = dk_out + dkh_f[t]
        if dvh_f is not None:
            dv_out = dv_out + dvh_f[t]

    del gamma
    dtau = dtau_bh.sum(dim=0, keepdim=False).view(n_heads)
    db_null = db_null_bh.sum(dim=0, keepdim=False).view(n_heads)
    return dq, dk, dv, dg, dbeta, dalpha, dtau, db_null, dk_out, dv_out


# ============================================================================
# Noyaux Triton fusionnés SRAM (FP32 strict, 48.50 KB fwd / 32 KB bwd à M=d_h=64)
# ============================================================================
if TRITON_AVAILABLE:

    @triton.jit
    def _safe_sigmoid(x):  # type: ignore[no-untyped-def]
        z = tl.exp(-tl.abs(x))
        return tl.where(x >= 0.0, 1.0 / (1.0 + z), z / (1.0 + z))

    @triton.jit  # type: ignore[untyped-decorator]
    def _bw_vmf_crp_fwd_kernel(  # type: ignore[no-untyped-def]
        Q_ptr,
        K_ptr,
        V_ptr,
        G_ptr,
        Beta_ptr,
        Alpha_ptr,
        Tau_ptr,
        BNull_ptr,
        K_init_ptr,
        V_init_ptr,
        P_init_ptr,
        C_init_ptr,
        DK_init_ptr,
        Y_ptr,
        K_hist_ptr,
        V_hist_ptr,
        P_hist_ptr,
        C_hist_ptr,
        DK_hist_ptr,
        K_final_ptr,
        V_final_ptr,
        P_final_ptr,
        C_final_ptr,
        DK_final_ptr,
        T,
        BH,
        COS_0: tl.constexpr,
        KAPPA: tl.constexpr,
        GAMMA: tl.constexpr,
        M: tl.constexpr,
        D_H: tl.constexpr,
        SAVE_HIST: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        offs_m = tl.arange(0, M)
        offs_d = tl.arange(0, D_H)

        # Chargement de l'état initial dans les registres/SRAM du CTA
        base_md = bh * M * D_H + offs_m[:, None] * D_H + offs_d[None, :]
        base_dd = bh * D_H * D_H + offs_d[:, None] * D_H + offs_d[None, :]
        base_m = bh * M + offs_m

        K_cur = tl.load(K_init_ptr + base_md).to(tl.float32)
        V_cur = tl.load(V_init_ptr + base_md).to(tl.float32)
        P_cur = tl.load(P_init_ptr + base_dd).to(tl.float32)
        c_cur = tl.load(C_init_ptr + base_m).to(tl.float32)
        dK_cur = tl.load(DK_init_ptr + base_m).to(tl.float32)
        tau = tl.load(Tau_ptr + bh).to(tl.float32)
        b_null = tl.load(BNull_ptr + bh).to(tl.float32)
        log_null_read = tau * b_null
        log_null_write = tau * COS_0

        eps: tl.constexpr = 1e-8
        log_eps: tl.constexpr = 1e-30
        sb_cut: tl.constexpr = -50.0
        min_c: tl.constexpr = 1e-12

        for t in range(T):
            step_bh = t * BH + bh
            step_d = step_bh * D_H + offs_d

            # Sauvegarde de l'état t-1 uniquement si backward requis (zéro trafic HBM en eval)
            if SAVE_HIST:
                step_md = step_bh * M * D_H + offs_m[:, None] * D_H + offs_d[None, :]
                step_dd = step_bh * D_H * D_H + offs_d[:, None] * D_H + offs_d[None, :]
                step_m = step_bh * M + offs_m
                tl.store(K_hist_ptr + step_md, K_cur)
                tl.store(V_hist_ptr + step_md, V_cur)
                tl.store(P_hist_ptr + step_dd, P_cur)
                tl.store(C_hist_ptr + step_m, c_cur)
                tl.store(DK_hist_ptr + step_m, dK_cur)

            q_t = tl.load(Q_ptr + step_d).to(tl.float32)
            k_t = tl.load(K_ptr + step_d).to(tl.float32)
            v_t = tl.load(V_ptr + step_d).to(tl.float32)
            g_t = tl.load(G_ptr + step_bh).to(tl.float32)
            beta_t = tl.load(Beta_ptr + step_bh).to(tl.float32)
            alpha_t = tl.load(Alpha_ptr + step_bh).to(tl.float32)

            log_c = tl.log(tl.maximum(c_cur, log_eps))

            # Éq. 1 — Lecture causale à masse nulle (Read-BEFORE-Write)
            Pq = tl.sum(P_cur * q_t[None, :], axis=1)
            qPq = tl.maximum(tl.sum(q_t * Pq, axis=0), eps)
            dK_safe = tl.maximum(dK_cur, eps)
            s_q = tl.sum(K_cur * Pq[None, :], axis=1) * tl.rsqrt(dK_safe * qPq)
            logits_q = log_c + tau * s_q
            max_q = tl.max(logits_q, axis=0)
            lse_occ_q = max_q + tl.log(tl.sum(tl.exp(logits_q - max_q), axis=0))
            max_all = tl.maximum(lse_occ_q, log_null_read)
            lse_all = max_all + tl.log(
                tl.exp(lse_occ_q - max_all) + tl.exp(log_null_read - max_all)
            )
            a_t = tl.exp(logits_q - lse_all)
            y_t = tl.sum(V_cur * a_t[:, None], axis=0)
            tl.store(Y_ptr + step_d, y_t)

            # Éq. 2 — Routage Match-or-Birth + stick-breaking exact + surprise
            Pk = tl.sum(P_cur * k_t[None, :], axis=1)
            kPk = tl.maximum(tl.sum(k_t * Pk, axis=0), eps)
            K_prev_Pk = tl.sum(K_cur * Pk[None, :], axis=1)
            s_k = K_prev_Pk * tl.rsqrt(dK_safe * kPk)
            logits_k = log_c + tau * s_k
            max_k = tl.max(logits_k, axis=0)
            exp_k = tl.exp(logits_k - max_k)
            sum_exp_k = tl.sum(exp_k, axis=0)
            p_match = exp_k / sum_exp_k
            occ_ev = tl.sum(p_match * logits_k, axis=0)
            p_birth = _safe_sigmoid(log_null_write - occ_ev)

            c_min = tl.min(c_cur, axis=0)
            u = tl.exp(-(tau * M) * (c_cur - c_min))
            log_1mu = tl.log(tl.maximum(1.0 - u, log_eps))
            excl_log = tl.cumsum(log_1mu, axis=0) - log_1mu
            b = tl.where(excl_log > sb_cut, u * tl.exp(tl.maximum(excl_log, sb_cut)), 0.0)
            p_w = (1.0 - p_birth) * p_match + p_birth * b

            v_hat = tl.sum(V_cur * p_match[:, None], axis=0)
            diff_v = v_hat - v_t
            v_dist_sq = tl.sum(diff_v * diff_v, axis=0)
            sigma_t = 1.0 - tl.exp((-0.5 * KAPPA) * v_dist_sq)
            g_eff = g_t * sigma_t
            b_eff = g_eff * p_birth * b
            alpha_eff = alpha_t * g_eff

            # Éq. 3 — Mise à jour contractante (K, V, c) + P borné relaxé + d_K exact
            A = (1.0 - b_eff) * (1.0 - alpha_eff) * c_cur
            B = g_eff * p_w
            S_K = A[:, None] * K_cur + B[:, None] * k_t[None, :]
            r_sq = tl.sum(S_K * S_K, axis=1) + eps
            K_new = S_K * tl.rsqrt(r_sq)[:, None]

            c_dec = (1.0 - alpha_eff) * c_cur
            c_new = c_dec + B * (1.0 - c_dec)

            w_v = g_eff * beta_t * p_w
            D_v = (1.0 - w_v) * (1.0 - b_eff) * (1.0 - alpha_eff)
            V_new = D_v[:, None] * V_cur + w_v[:, None] * v_t[None, :]

            gam_g = GAMMA * g_eff
            P_scaled = (1.0 - gam_g) * P_cur
            P_tilde = tl.where(offs_d[:, None] == offs_d[None, :], P_scaled + gam_g, P_scaled)
            Ptk = tl.sum(P_tilde * k_t[None, :], axis=1)
            kPtk = tl.maximum(tl.sum(k_t * Ptk, axis=0), 0.0)
            kg = KAPPA * g_eff
            eta_P = kg / (1.0 + kg * kPtk)
            P_new = P_tilde - eta_P * (Ptk[:, None] * Ptk[None, :])
            P_new = 0.5 * (P_new + tl.trans(P_new))

            dK_tmp = (A * A * dK_cur + 2.0 * A * B * K_prev_Pk + B * B * kPk) / r_sq
            K_new_norm_sq = tl.sum(K_new * K_new, axis=1)
            dK_tilde = (1.0 - gam_g) * dK_tmp + gam_g * K_new_norm_sq
            K_new_Ptk = tl.sum(K_new * Ptk[None, :], axis=1)
            dK_new = tl.maximum(dK_tilde - eta_P * (K_new_Ptk * K_new_Ptk), eps)
            dK_new = tl.where(c_new > min_c, dK_new, 1.0)

            K_cur = K_new
            V_cur = V_new
            P_cur = P_new
            c_cur = c_new
            dK_cur = dK_new

        tl.store(K_final_ptr + base_md, K_cur)
        tl.store(V_final_ptr + base_md, V_cur)
        tl.store(P_final_ptr + base_dd, P_cur)
        tl.store(C_final_ptr + base_m, c_cur)
        tl.store(DK_final_ptr + base_m, dK_cur)

    @triton.jit  # type: ignore[untyped-decorator]
    def _bw_vmf_crp_bwd_kernel(  # type: ignore[no-untyped-def]
        Q_ptr,
        K_ptr,
        V_ptr,
        G_ptr,
        Beta_ptr,
        Alpha_ptr,
        Tau_ptr,
        BNull_ptr,
        DY_ptr,
        K_hist_ptr,
        V_hist_ptr,
        P_hist_ptr,
        C_hist_ptr,
        DK_hist_ptr,
        DK_final_grad_ptr,
        DV_final_grad_ptr,
        DK_hist_grad_ptr,
        DV_hist_grad_ptr,
        DQ_ptr,
        DK_grad_ptr,
        DV_grad_ptr,
        DG_ptr,
        DBeta_ptr,
        DAlpha_ptr,
        DTau_bh_ptr,
        DBNull_bh_ptr,
        DK_init_grad_ptr,
        DV_init_grad_ptr,
        T,
        BH,
        COS_0: tl.constexpr,
        KAPPA: tl.constexpr,
        M: tl.constexpr,
        D_H: tl.constexpr,
        HAS_HIST_GRAD: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        offs_m = tl.arange(0, M)
        offs_d = tl.arange(0, D_H)

        base_md = bh * M * D_H + offs_m[:, None] * D_H + offs_d[None, :]
        dK_out = tl.load(DK_final_grad_ptr + base_md).to(tl.float32)
        dV_out = tl.load(DV_final_grad_ptr + base_md).to(tl.float32)
        tau = tl.load(Tau_ptr + bh).to(tl.float32)
        b_null = tl.load(BNull_ptr + bh).to(tl.float32)
        log_null_read = tau * b_null
        log_null_write = tau * COS_0
        dtau_acc = tau * 0.0
        db_null_acc = b_null * 0.0

        eps: tl.constexpr = 1e-8
        log_eps: tl.constexpr = 1e-30
        sb_cut: tl.constexpr = -50.0

        for idx in range(T):
            t = T - 1 - idx
            step_bh = t * BH + bh
            step_md = step_bh * M * D_H + offs_m[:, None] * D_H + offs_d[None, :]
            step_dd = step_bh * D_H * D_H + offs_d[:, None] * D_H + offs_d[None, :]
            step_m = step_bh * M + offs_m
            step_d = step_bh * D_H + offs_d

            K_prev = tl.load(K_hist_ptr + step_md).to(tl.float32)
            V_prev = tl.load(V_hist_ptr + step_md).to(tl.float32)
            P_prev = tl.load(P_hist_ptr + step_dd).to(tl.float32)
            c_prev = tl.load(C_hist_ptr + step_m).to(tl.float32)
            dK_prev = tl.load(DK_hist_ptr + step_m).to(tl.float32)

            q_t = tl.load(Q_ptr + step_d).to(tl.float32)
            k_t = tl.load(K_ptr + step_d).to(tl.float32)
            v_t = tl.load(V_ptr + step_d).to(tl.float32)
            g_t = tl.load(G_ptr + step_bh).to(tl.float32)
            beta_t = tl.load(Beta_ptr + step_bh).to(tl.float32)
            alpha_t = tl.load(Alpha_ptr + step_bh).to(tl.float32)
            dy_t = tl.load(DY_ptr + step_d).to(tl.float32)

            log_c = tl.log(tl.maximum(c_prev, log_eps))

            # Recalcul Éq. 1 + B3 immédiat (réutilise PK_prev -> supprime le 2e tl.dot IEEE)
            PK_prev = tl.dot(K_prev, P_prev, input_precision="ieee")
            dK_live_raw = tl.sum(K_prev * PK_prev, axis=1)
            dK_live = tl.maximum(dK_live_raw, eps)
            mask_dk = tl.where(dK_live_raw > eps, 1.0, 0.0)

            Pq = tl.sum(P_prev * q_t[None, :], axis=1)
            qPq_raw = tl.sum(q_t * Pq, axis=0)
            qPq = tl.maximum(qPq_raw, eps)
            mask_q = tl.where(qPq_raw > eps, 1.0, 0.0)
            inv_sq_q = tl.rsqrt(qPq)
            inv_sq_dK_live = tl.rsqrt(dK_live)
            s_q = tl.sum(K_prev * Pq[None, :], axis=1) * inv_sq_dK_live * inv_sq_q
            logits_q = log_c + tau * s_q
            max_q = tl.max(logits_q, axis=0)
            lse_occ_q = max_q + tl.log(tl.sum(tl.exp(logits_q - max_q), axis=0))
            max_all = tl.maximum(lse_occ_q, log_null_read)
            lse_all = max_all + tl.log(
                tl.exp(lse_occ_q - max_all) + tl.exp(log_null_read - max_all)
            )
            a_t = tl.exp(logits_q - lse_all)
            a_null = tl.exp(log_null_read - lse_all)

            d_a = tl.sum(V_prev * dy_t[None, :], axis=1)
            dot_a = tl.sum(a_t * d_a, axis=0)
            d_logits_q = a_t * (d_a - dot_a)
            d_log_null = -a_null * dot_a
            dtau_q = tl.sum(d_logits_q * s_q, axis=0) + d_log_null * b_null
            db_null_acc += d_log_null * tau
            d_sq = d_logits_q * tau

            u_q = d_sq * inv_sq_dK_live * inv_sq_q
            d_Pq = tl.sum(u_q[:, None] * K_prev, axis=0)
            d_qPq_raw = -0.5 * tl.sum(d_sq * s_q, axis=0) * (mask_q / qPq)
            dq_t = tl.sum(P_prev * (d_Pq + 2.0 * d_qPq_raw * q_t)[None, :], axis=1)
            tl.store(DQ_ptr + step_d, dq_t)

            w_KP = (d_sq * s_q / dK_live) * mask_dk
            dK_prev_y = u_q[:, None] * Pq[None, :] - w_KP[:, None] * PK_prev

            Pk = tl.sum(P_prev * k_t[None, :], axis=1)
            kPk_raw = tl.sum(k_t * Pk, axis=0)
            kPk = tl.maximum(kPk_raw, eps)
            mask_k = tl.where(kPk_raw > eps, 1.0, 0.0)
            inv_sq_k = tl.rsqrt(kPk)
            inv_sq_dK_det = tl.rsqrt(tl.maximum(dK_prev, eps))
            s_k = tl.sum(K_prev * Pk[None, :], axis=1) * inv_sq_dK_det * inv_sq_k
            logits_k = log_c + tau * s_k
            max_k = tl.max(logits_k, axis=0)
            exp_k = tl.exp(logits_k - max_k)
            sum_exp_k = tl.sum(exp_k, axis=0)
            p_match = exp_k / sum_exp_k
            occ_ev = tl.sum(p_match * logits_k, axis=0)
            p_birth = _safe_sigmoid(log_null_write - occ_ev)

            c_min = tl.min(c_prev, axis=0)
            u = tl.exp(-(tau * M) * (c_prev - c_min))
            log_1mu = tl.log(tl.maximum(1.0 - u, log_eps))
            excl_log = tl.cumsum(log_1mu, axis=0) - log_1mu
            b = tl.where(excl_log > sb_cut, u * tl.exp(tl.maximum(excl_log, sb_cut)), 0.0)
            p_w = (1.0 - p_birth) * p_match + p_birth * b

            v_hat = tl.sum(V_prev * p_match[:, None], axis=0)
            diff_v = v_hat - v_t
            v_dist_sq = tl.sum(diff_v * diff_v, axis=0)
            exp_v = tl.exp((-0.5 * KAPPA) * v_dist_sq)
            sigma_t = 1.0 - exp_v
            g_eff = g_t * sigma_t
            b_eff = g_eff * p_birth * b
            alpha_eff = alpha_t * g_eff

            A = (1.0 - b_eff) * (1.0 - alpha_eff) * c_prev
            B = g_eff * p_w
            S_K = A[:, None] * K_prev + B[:, None] * k_t[None, :]
            r_sq = tl.sum(S_K * S_K, axis=1) + eps
            inv_r = tl.rsqrt(r_sq)
            K_new = S_K * inv_r[:, None]

            w_v = g_eff * beta_t * p_w
            D_v = (1.0 - w_v) * (1.0 - b_eff) * (1.0 - alpha_eff)

            # B1. Éq. 3 backward (dV replié immédiatement pour libérer V_prev et dV_out)
            dv_t = tl.sum(w_v[:, None] * dV_out, axis=0)
            d_D_v = tl.sum(dV_out * V_prev, axis=1)
            d_w_v = tl.sum(dV_out * v_t[None, :], axis=1)
            dV_out = D_v[:, None] * dV_out + a_t[:, None] * dy_t[None, :]
            if HAS_HIST_GRAD:
                dV_out = dV_out + tl.load(DV_hist_grad_ptr + step_md).to(tl.float32)
            d_w_v_tot = d_w_v - d_D_v * (1.0 - b_eff) * (1.0 - alpha_eff)
            d_b_eff_v = -d_D_v * (1.0 - w_v) * (1.0 - alpha_eff)
            d_alpha_eff_v = -tl.sum(d_D_v * (1.0 - w_v) * (1.0 - b_eff), axis=0)
            dbeta_t = tl.sum(d_w_v_tot * g_eff * p_w, axis=0)
            d_g_eff_v = tl.sum(d_w_v_tot * beta_t * p_w, axis=0)
            d_p_w_v = d_w_v_tot * (g_eff * beta_t)

            dot_dK_K = tl.sum(dK_out * K_new, axis=1)
            dS_K = inv_r[:, None] * (dK_out - dot_dK_K[:, None] * K_new)
            dk_t_k = tl.sum(B[:, None] * dS_K, axis=0)
            d_A = tl.sum(dS_K * K_prev, axis=1)
            d_B = tl.sum(dS_K * k_t[None, :], axis=1)
            dK_out = A[:, None] * dS_K + dK_prev_y
            if HAS_HIST_GRAD:
                dK_out = dK_out + tl.load(DK_hist_grad_ptr + step_md).to(tl.float32)
            d_b_eff_k = -d_A * (1.0 - alpha_eff) * c_prev
            d_alpha_eff_k = -tl.sum(d_A * (1.0 - b_eff) * c_prev, axis=0)
            d_g_eff_k = tl.sum(d_B * p_w, axis=0)
            d_p_w_k = d_B * g_eff

            d_b_eff = d_b_eff_v + d_b_eff_k
            d_alpha_eff = d_alpha_eff_v + d_alpha_eff_k
            d_p_w = d_p_w_v + d_p_w_k
            d_g_eff = d_g_eff_v + d_g_eff_k

            # B2. Éq. 2 backward
            dalpha_t = d_alpha_eff * g_eff
            d_g_eff = d_g_eff + d_alpha_eff * alpha_t
            d_g_eff = d_g_eff + tl.sum(d_b_eff * p_birth * b, axis=0)
            d_p_birth_b = tl.sum(d_b_eff * g_eff * b, axis=0)

            dg_t = d_g_eff * sigma_t
            dv_t = dv_t + (d_g_eff * g_t * (KAPPA * exp_v)) * (v_t - v_hat)

            d_p_match = d_p_w * (1.0 - p_birth)
            d_p_birth = d_p_birth_b + tl.sum(d_p_w * (b - p_match), axis=0)
            d_zb = d_p_birth * p_birth * (1.0 - p_birth)
            dtau_birth = d_zb * COS_0
            d_occ_ev = -d_zb

            dot_pm = tl.sum(d_p_match * p_match, axis=0)
            d_logits_k = p_match * (d_p_match - dot_pm + d_occ_ev * (1.0 + logits_k - occ_ev))
            dtau_k = tl.sum(d_logits_k * s_k, axis=0)
            d_sk = d_logits_k * tau

            u_k = d_sk * inv_sq_dK_det * inv_sq_k
            d_Pk = tl.sum(u_k[:, None] * K_prev, axis=0)
            d_kPk_raw = -0.5 * tl.sum(d_sk * s_k, axis=0) * (mask_k / kPk)
            dk_t_route = tl.sum(P_prev * (d_Pk + 2.0 * d_kPk_raw * k_t)[None, :], axis=1)
            dk_t = dk_t_k + dk_t_route

            tl.store(DK_grad_ptr + step_d, dk_t)
            tl.store(DV_grad_ptr + step_d, dv_t)
            tl.store(DG_ptr + step_bh, dg_t)
            tl.store(DBeta_ptr + step_bh, dbeta_t)
            tl.store(DAlpha_ptr + step_bh, dalpha_t)
            dtau_acc += dtau_q + dtau_k + dtau_birth

        tl.store(DTau_bh_ptr + bh, dtau_acc)
        tl.store(DBNull_bh_ptr + bh, db_null_acc)
        tl.store(DK_init_grad_ptr + base_md, dK_out)
        tl.store(DV_init_grad_ptr + base_md, dV_out)


class _BWVMFCRPAutogradFn(torch.autograd.Function):
    """Pont autograd PyTorch -> noyaux Triton SRAM fusionnés `BW-vMF-CRP`."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        alpha: Tensor,
        tau: Tensor,
        b_null: Tensor,
        k_init: Tensor,
        v_init: Tensor,
        p_init: Tensor,
        c_init: Tensor,
        dk_init: Tensor,
        cos_0: float,
        kappa: float,
    ) -> tuple[
        Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor
    ]:
        if not TRITON_AVAILABLE:
            raise RuntimeError("Triton indisponible pour _BWVMFCRPAutogradFn")
        ctx.set_materialize_grads(False)
        seq_len, bsz, n_heads, head_dim = q.shape
        n_slots = int(k_init.shape[2])
        bh = bsz * n_heads
        gamma = 1.0 / (kappa * float(n_slots))

        q_c = q.float().contiguous().view(seq_len, bh, head_dim)
        k_c = k.float().contiguous().view(seq_len, bh, head_dim)
        v_c = v.float().contiguous().view(seq_len, bh, head_dim)
        g_c = g.float().contiguous().view(seq_len, bh)
        b_c = beta.float().contiguous().view(seq_len, bh)
        a_c = alpha.float().contiguous().view(seq_len, bh)
        tau_bh = tau.float().view(1, n_heads).expand(bsz, n_heads).contiguous().view(bh)
        b_null_bh = b_null.float().view(1, n_heads).expand(bsz, n_heads).contiguous().view(bh)

        ki_c = k_init.float().contiguous().view(bh, n_slots, head_dim)
        vi_c = v_init.float().contiguous().view(bh, n_slots, head_dim)
        pi_c = p_init.float().contiguous().view(bh, head_dim, head_dim)
        ci_c = c_init.float().contiguous().view(bh, n_slots)
        dki_c = dk_init.float().contiguous().view(bh, n_slots)

        y_out = torch.empty((seq_len, bh, head_dim), device=q.device, dtype=torch.float32)
        k_hist = torch.empty((seq_len, bh, n_slots, head_dim), device=q.device, dtype=torch.float32)
        v_hist = torch.empty((seq_len, bh, n_slots, head_dim), device=q.device, dtype=torch.float32)
        p_hist = torch.empty(
            (seq_len, bh, head_dim, head_dim), device=q.device, dtype=torch.float32
        )
        c_hist = torch.empty((seq_len, bh, n_slots), device=q.device, dtype=torch.float32)
        dk_hist = torch.empty((seq_len, bh, n_slots), device=q.device, dtype=torch.float32)

        k_fin = torch.empty_like(ki_c)
        v_fin = torch.empty_like(vi_c)
        p_fin = torch.empty_like(pi_c)
        c_fin = torch.empty_like(ci_c)
        dk_fin = torch.empty_like(dki_c)

        n_warps = 8 if (n_slots == 64 or head_dim == 64) else 4
        _bw_vmf_crp_fwd_kernel[(bh,)](
            q_c,
            k_c,
            v_c,
            g_c,
            b_c,
            a_c,
            tau_bh,
            b_null_bh,
            ki_c,
            vi_c,
            pi_c,
            ci_c,
            dki_c,
            y_out,
            k_hist,
            v_hist,
            p_hist,
            c_hist,
            dk_hist,
            k_fin,
            v_fin,
            p_fin,
            c_fin,
            dk_fin,
            seq_len,
            bh,
            COS_0=float(cos_0),
            KAPPA=float(kappa),
            GAMMA=float(gamma),
            M=n_slots,
            D_H=head_dim,
            SAVE_HIST=True,
            num_warps=n_warps,
            num_stages=1,
        )
        ctx.save_for_backward(
            q_c,
            k_c,
            v_c,
            g_c,
            b_c,
            a_c,
            tau_bh,
            b_null_bh,
            k_hist,
            v_hist,
            p_hist,
            c_hist,
            dk_hist,
        )
        ctx.shape_info = (seq_len, bsz, n_heads, n_slots, head_dim)  # type: ignore[attr-defined]
        ctx.tau_shape = tuple(tau.shape)  # type: ignore[attr-defined]
        ctx.b_null_shape = tuple(b_null.shape)  # type: ignore[attr-defined]
        ctx.cos_0 = float(cos_0)  # type: ignore[attr-defined]
        ctx.kappa = float(kappa)  # type: ignore[attr-defined]
        y_v = y_out.view(seq_len, bsz, n_heads, head_dim)
        kf_v = k_fin.view(bsz, n_heads, n_slots, head_dim)
        vf_v = v_fin.view(bsz, n_heads, n_slots, head_dim)
        pf_v = p_fin.view(bsz, n_heads, head_dim, head_dim)
        cf_v = c_fin.view(bsz, n_heads, n_slots)
        dkf_v = dk_fin.view(bsz, n_heads, n_slots)
        kh_v = k_hist.view(seq_len, bsz, n_heads, n_slots, head_dim)
        vh_v = v_hist.view(seq_len, bsz, n_heads, n_slots, head_dim)
        ph_v = p_hist.view(seq_len, bsz, n_heads, head_dim, head_dim)
        ch_v = c_hist.view(seq_len, bsz, n_heads, n_slots)
        dkh_v = dk_hist.view(seq_len, bsz, n_heads, n_slots)
        ctx.mark_non_differentiable(pf_v, cf_v, dkf_v, ph_v, ch_v, dkh_v)
        return y_v, kf_v, vf_v, pf_v, cf_v, dkf_v, kh_v, vh_v, ph_v, ch_v, dkh_v

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        dy: Tensor | None,
        d_k_fin: Tensor | None,
        d_v_fin: Tensor | None,
        d_p_fin: Tensor | None,
        d_c_fin: Tensor | None,
        d_dk_fin: Tensor | None,
        d_k_hist: Tensor | None,
        d_v_hist: Tensor | None,
        d_p_hist: Tensor | None,
        d_c_hist: Tensor | None,
        d_dk_hist: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        del d_p_fin, d_c_fin, d_dk_fin, d_p_hist, d_c_hist, d_dk_hist
        (
            q_c,
            k_c,
            v_c,
            g_c,
            b_c,
            a_c,
            tau_bh,
            b_null_bh,
            k_hist,
            v_hist,
            p_hist,
            c_hist,
            dk_hist,
        ) = ctx.saved_tensors  # type: ignore[attr-defined]
        seq_len, bsz, n_heads, n_slots, head_dim = ctx.shape_info  # type: ignore[attr-defined]
        tau_shape: tuple[int, ...] = ctx.tau_shape  # type: ignore[attr-defined]
        b_null_shape: tuple[int, ...] = ctx.b_null_shape  # type: ignore[attr-defined]
        cos_0: float = ctx.cos_0  # type: ignore[attr-defined]
        kappa: float = ctx.kappa  # type: ignore[attr-defined]
        bh = bsz * n_heads

        dy_c = (
            torch.zeros((seq_len, bh, head_dim), device=q_c.device, dtype=torch.float32)
            if dy is None
            else dy.float().contiguous().view(seq_len, bh, head_dim)
        )
        d_kf_c = (
            torch.zeros((bh, n_slots, head_dim), device=q_c.device, dtype=torch.float32)
            if d_k_fin is None
            else d_k_fin.float().contiguous().view(bh, n_slots, head_dim)
        )
        d_vf_c = (
            torch.zeros((bh, n_slots, head_dim), device=q_c.device, dtype=torch.float32)
            if d_v_fin is None
            else d_v_fin.float().contiguous().view(bh, n_slots, head_dim)
        )
        has_hist_grad = (d_k_hist is not None) or (d_v_hist is not None)
        if has_hist_grad:
            d_kh_c = (
                torch.zeros(
                    (seq_len, bh, n_slots, head_dim), device=q_c.device, dtype=torch.float32
                )
                if d_k_hist is None
                else d_k_hist.float().contiguous().view(seq_len, bh, n_slots, head_dim)
            )
            d_vh_c = (
                torch.zeros(
                    (seq_len, bh, n_slots, head_dim), device=q_c.device, dtype=torch.float32
                )
                if d_v_hist is None
                else d_v_hist.float().contiguous().view(seq_len, bh, n_slots, head_dim)
            )
        else:
            dummy_hg = torch.empty((1,), device=q_c.device, dtype=torch.float32)
            d_kh_c = dummy_hg
            d_vh_c = dummy_hg

        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)
        dg = torch.empty_like(g_c)
        dbeta = torch.empty_like(b_c)
        dalpha = torch.empty_like(a_c)
        dtau_bh = torch.empty((bh,), device=q_c.device, dtype=torch.float32)
        db_null_bh = torch.empty((bh,), device=q_c.device, dtype=torch.float32)
        d_ki = torch.empty((bh, n_slots, head_dim), device=q_c.device, dtype=torch.float32)
        d_vi = torch.empty((bh, n_slots, head_dim), device=q_c.device, dtype=torch.float32)

        n_warps = 8 if (n_slots == 64 or head_dim == 64) else 4
        _bw_vmf_crp_bwd_kernel[(bh,)](
            q_c,
            k_c,
            v_c,
            g_c,
            b_c,
            a_c,
            tau_bh,
            b_null_bh,
            dy_c,
            k_hist,
            v_hist,
            p_hist,
            c_hist,
            dk_hist,
            d_kf_c,
            d_vf_c,
            d_kh_c,
            d_vh_c,
            dq,
            dk,
            dv,
            dg,
            dbeta,
            dalpha,
            dtau_bh,
            db_null_bh,
            d_ki,
            d_vi,
            seq_len,
            bh,
            COS_0=cos_0,
            KAPPA=kappa,
            M=n_slots,
            D_H=head_dim,
            HAS_HIST_GRAD=has_hist_grad,
            num_warps=n_warps,
            num_stages=1,
        )
        dtau = dtau_bh.view(bsz, n_heads).sum(dim=0).view(tau_shape)
        db_null = (
            db_null_bh.view(bsz, n_heads).sum(dim=0).view(b_null_shape)
            if ctx.needs_input_grad[7]  # type: ignore[attr-defined]
            else None
        )
        return (
            dq.view(seq_len, bsz, n_heads, head_dim),
            dk.view(seq_len, bsz, n_heads, head_dim),
            dv.view(seq_len, bsz, n_heads, head_dim),
            dg.view(seq_len, bsz, n_heads, 1),
            dbeta.view(seq_len, bsz, n_heads, 1),
            dalpha.view(seq_len, bsz, n_heads, 1),
            dtau,
            db_null,
            d_ki.view(bsz, n_heads, n_slots, head_dim),
            d_vi.view(bsz, n_heads, n_slots, head_dim),
            None,
            None,
            None,
            None,
            None,
        )


class _BWVMFCRPChunkedAutogradFn(torch.autograd.Function):
    """Pont autograd Triton SRAM avec checkpointing par tronçons `O(T/C)` pour longues séquences (`T=4096`)."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        alpha: Tensor,
        tau: Tensor,
        b_null: Tensor,
        k_init: Tensor,
        v_init: Tensor,
        p_init: Tensor,
        c_init: Tensor,
        dk_init: Tensor,
        cos_0: float,
        kappa: float,
        chunk_size: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        if not TRITON_AVAILABLE:
            raise RuntimeError("Triton indisponible pour _BWVMFCRPChunkedAutogradFn")
        ctx.set_materialize_grads(False)
        seq_len, bsz, n_heads, head_dim = q.shape
        n_slots = int(k_init.shape[2])
        bh = bsz * n_heads
        gamma = 1.0 / (kappa * float(n_slots))
        cs = max(1, int(chunk_size))
        n_chunks = (seq_len + cs - 1) // cs

        q_c = q.float().contiguous().view(seq_len, bh, head_dim)
        k_c = k.float().contiguous().view(seq_len, bh, head_dim)
        v_c = v.float().contiguous().view(seq_len, bh, head_dim)
        g_c = g.float().contiguous().view(seq_len, bh)
        b_c = beta.float().contiguous().view(seq_len, bh)
        a_c = alpha.float().contiguous().view(seq_len, bh)
        tau_bh = tau.float().view(1, n_heads).expand(bsz, n_heads).contiguous().view(bh)
        b_null_bh = b_null.float().view(1, n_heads).expand(bsz, n_heads).contiguous().view(bh)

        ki_c = k_init.float().contiguous().view(bh, n_slots, head_dim)
        vi_c = v_init.float().contiguous().view(bh, n_slots, head_dim)
        pi_c = p_init.float().contiguous().view(bh, head_dim, head_dim)
        ci_c = c_init.float().contiguous().view(bh, n_slots)
        dki_c = dk_init.float().contiguous().view(bh, n_slots)

        y_out = torch.empty((seq_len, bh, head_dim), device=q.device, dtype=torch.float32)
        k_ckpt = torch.empty(
            (n_chunks, bh, n_slots, head_dim), device=q.device, dtype=torch.float32
        )
        v_ckpt = torch.empty(
            (n_chunks, bh, n_slots, head_dim), device=q.device, dtype=torch.float32
        )
        p_ckpt = torch.empty(
            (n_chunks, bh, head_dim, head_dim), device=q.device, dtype=torch.float32
        )
        c_ckpt = torch.empty((n_chunks, bh, n_slots), device=q.device, dtype=torch.float32)
        dk_ckpt = torch.empty((n_chunks, bh, n_slots), device=q.device, dtype=torch.float32)

        k_ckpt[0].copy_(ki_c)
        v_ckpt[0].copy_(vi_c)
        p_ckpt[0].copy_(pi_c)
        c_ckpt[0].copy_(ci_c)
        dk_ckpt[0].copy_(dki_c)

        k_fin = torch.empty_like(ki_c)
        v_fin = torch.empty_like(vi_c)
        p_fin = torch.empty_like(pi_c)
        c_fin = torch.empty_like(ci_c)
        dk_fin = torch.empty_like(dki_c)
        dummy = torch.empty((1,), device=q.device, dtype=torch.float32)

        n_warps = 8 if (n_slots == 64 or head_dim == 64) else 4
        for ci in range(n_chunks):
            t0 = ci * cs
            t1 = min(seq_len, t0 + cs)
            c_len = t1 - t0
            dst_k = k_ckpt[ci + 1] if ci + 1 < n_chunks else k_fin
            dst_v = v_ckpt[ci + 1] if ci + 1 < n_chunks else v_fin
            dst_p = p_ckpt[ci + 1] if ci + 1 < n_chunks else p_fin
            dst_c = c_ckpt[ci + 1] if ci + 1 < n_chunks else c_fin
            dst_dk = dk_ckpt[ci + 1] if ci + 1 < n_chunks else dk_fin
            _bw_vmf_crp_fwd_kernel[(bh,)](
                q_c[t0:t1],
                k_c[t0:t1],
                v_c[t0:t1],
                g_c[t0:t1],
                b_c[t0:t1],
                a_c[t0:t1],
                tau_bh,
                b_null_bh,
                k_ckpt[ci],
                v_ckpt[ci],
                p_ckpt[ci],
                c_ckpt[ci],
                dk_ckpt[ci],
                y_out[t0:t1],
                dummy,
                dummy,
                dummy,
                dummy,
                dummy,
                dst_k,
                dst_v,
                dst_p,
                dst_c,
                dst_dk,
                c_len,
                bh,
                COS_0=float(cos_0),
                KAPPA=float(kappa),
                GAMMA=float(gamma),
                M=n_slots,
                D_H=head_dim,
                SAVE_HIST=False,
                num_warps=n_warps,
                num_stages=1,
            )

        ctx.save_for_backward(
            q_c,
            k_c,
            v_c,
            g_c,
            b_c,
            a_c,
            tau_bh,
            b_null_bh,
            k_ckpt,
            v_ckpt,
            p_ckpt,
            c_ckpt,
            dk_ckpt,
        )
        ctx.shape_info = (seq_len, bsz, n_heads, n_slots, head_dim)  # type: ignore[attr-defined]
        ctx.tau_shape = tuple(tau.shape)  # type: ignore[attr-defined]
        ctx.b_null_shape = tuple(b_null.shape)  # type: ignore[attr-defined]
        ctx.cos_0 = float(cos_0)  # type: ignore[attr-defined]
        ctx.kappa = float(kappa)  # type: ignore[attr-defined]
        ctx.chunk_size = cs  # type: ignore[attr-defined]

        y_v = y_out.view(seq_len, bsz, n_heads, head_dim)
        kf_v = k_fin.view(bsz, n_heads, n_slots, head_dim)
        vf_v = v_fin.view(bsz, n_heads, n_slots, head_dim)
        pf_v = p_fin.view(bsz, n_heads, head_dim, head_dim)
        cf_v = c_fin.view(bsz, n_heads, n_slots)
        dkf_v = dk_fin.view(bsz, n_heads, n_slots)
        ctx.mark_non_differentiable(pf_v, cf_v, dkf_v)
        return y_v, kf_v, vf_v, pf_v, cf_v, dkf_v

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        dy: Tensor | None,
        d_k_fin: Tensor | None,
        d_v_fin: Tensor | None,
        d_p_fin: Tensor | None,
        d_c_fin: Tensor | None,
        d_dk_fin: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        del d_p_fin, d_c_fin, d_dk_fin
        (
            q_c,
            k_c,
            v_c,
            g_c,
            b_c,
            a_c,
            tau_bh,
            b_null_bh,
            k_ckpt,
            v_ckpt,
            p_ckpt,
            c_ckpt,
            dk_ckpt,
        ) = ctx.saved_tensors  # type: ignore[attr-defined]
        seq_len, bsz, n_heads, n_slots, head_dim = ctx.shape_info  # type: ignore[attr-defined]
        tau_shape: tuple[int, ...] = ctx.tau_shape  # type: ignore[attr-defined]
        b_null_shape: tuple[int, ...] = ctx.b_null_shape  # type: ignore[attr-defined]
        cos_0: float = ctx.cos_0  # type: ignore[attr-defined]
        kappa: float = ctx.kappa  # type: ignore[attr-defined]
        cs: int = ctx.chunk_size  # type: ignore[attr-defined]
        bh = bsz * n_heads
        gamma = 1.0 / (kappa * float(n_slots))
        n_chunks = int(k_ckpt.shape[0])
        max_c = min(cs, seq_len)

        dy_c = (
            torch.zeros((seq_len, bh, head_dim), device=q_c.device, dtype=torch.float32)
            if dy is None
            else dy.float().contiguous().view(seq_len, bh, head_dim)
        )
        d_ki_cur = (
            torch.zeros((bh, n_slots, head_dim), device=q_c.device, dtype=torch.float32)
            if d_k_fin is None
            else d_k_fin.float().contiguous().view(bh, n_slots, head_dim).clone()
        )
        d_vi_cur = (
            torch.zeros((bh, n_slots, head_dim), device=q_c.device, dtype=torch.float32)
            if d_v_fin is None
            else d_v_fin.float().contiguous().view(bh, n_slots, head_dim).clone()
        )
        d_ki_nxt = torch.empty_like(d_ki_cur)
        d_vi_nxt = torch.empty_like(d_vi_cur)

        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)
        dg = torch.empty_like(g_c)
        dbeta = torch.empty_like(b_c)
        dalpha = torch.empty_like(a_c)
        dtau_tot = torch.zeros((bh,), device=q_c.device, dtype=torch.float32)
        db_null_tot = torch.zeros((bh,), device=q_c.device, dtype=torch.float32)
        dtau_ck = torch.empty((bh,), device=q_c.device, dtype=torch.float32)
        db_null_ck = torch.empty((bh,), device=q_c.device, dtype=torch.float32)

        # Un unique tampon scratch réutilisé pour tous les tronçons (libéré en sortie de backward)
        k_buf = torch.empty((max_c, bh, n_slots, head_dim), device=q_c.device, dtype=torch.float32)
        v_buf = torch.empty((max_c, bh, n_slots, head_dim), device=q_c.device, dtype=torch.float32)
        p_buf = torch.empty((max_c, bh, head_dim, head_dim), device=q_c.device, dtype=torch.float32)
        c_buf = torch.empty((max_c, bh, n_slots), device=q_c.device, dtype=torch.float32)
        dk_buf = torch.empty((max_c, bh, n_slots), device=q_c.device, dtype=torch.float32)
        y_tmp = torch.empty((max_c, bh, head_dim), device=q_c.device, dtype=torch.float32)
        kf_tmp = torch.empty((bh, n_slots, head_dim), device=q_c.device, dtype=torch.float32)
        vf_tmp = torch.empty((bh, n_slots, head_dim), device=q_c.device, dtype=torch.float32)
        pf_tmp = torch.empty((bh, head_dim, head_dim), device=q_c.device, dtype=torch.float32)
        cf_tmp = torch.empty((bh, n_slots), device=q_c.device, dtype=torch.float32)
        dkf_tmp = torch.empty((bh, n_slots), device=q_c.device, dtype=torch.float32)
        dummy_hg = torch.empty((1,), device=q_c.device, dtype=torch.float32)

        n_warps = 8 if (n_slots == 64 or head_dim == 64) else 4
        for ci in range(n_chunks - 1, -1, -1):
            t0 = ci * cs
            t1 = min(seq_len, t0 + cs)
            c_len = t1 - t0
            _bw_vmf_crp_fwd_kernel[(bh,)](
                q_c[t0:t1],
                k_c[t0:t1],
                v_c[t0:t1],
                g_c[t0:t1],
                b_c[t0:t1],
                a_c[t0:t1],
                tau_bh,
                b_null_bh,
                k_ckpt[ci],
                v_ckpt[ci],
                p_ckpt[ci],
                c_ckpt[ci],
                dk_ckpt[ci],
                y_tmp[:c_len],
                k_buf[:c_len],
                v_buf[:c_len],
                p_buf[:c_len],
                c_buf[:c_len],
                dk_buf[:c_len],
                kf_tmp,
                vf_tmp,
                pf_tmp,
                cf_tmp,
                dkf_tmp,
                c_len,
                bh,
                COS_0=cos_0,
                KAPPA=kappa,
                GAMMA=gamma,
                M=n_slots,
                D_H=head_dim,
                SAVE_HIST=True,
                num_warps=n_warps,
                num_stages=1,
            )
            _bw_vmf_crp_bwd_kernel[(bh,)](
                q_c[t0:t1],
                k_c[t0:t1],
                v_c[t0:t1],
                g_c[t0:t1],
                b_c[t0:t1],
                a_c[t0:t1],
                tau_bh,
                b_null_bh,
                dy_c[t0:t1],
                k_buf[:c_len],
                v_buf[:c_len],
                p_buf[:c_len],
                c_buf[:c_len],
                dk_buf[:c_len],
                d_ki_cur,
                d_vi_cur,
                dummy_hg,
                dummy_hg,
                dq[t0:t1],
                dk[t0:t1],
                dv[t0:t1],
                dg[t0:t1],
                dbeta[t0:t1],
                dalpha[t0:t1],
                dtau_ck,
                db_null_ck,
                d_ki_nxt,
                d_vi_nxt,
                c_len,
                bh,
                COS_0=cos_0,
                KAPPA=kappa,
                M=n_slots,
                D_H=head_dim,
                HAS_HIST_GRAD=False,
                num_warps=n_warps,
                num_stages=1,
            )
            dtau_tot.add_(dtau_ck)
            db_null_tot.add_(db_null_ck)
            d_ki_cur, d_ki_nxt = d_ki_nxt, d_ki_cur
            d_vi_cur, d_vi_nxt = d_vi_nxt, d_vi_cur

        dtau = dtau_tot.view(bsz, n_heads).sum(dim=0).view(tau_shape)
        db_null = (
            db_null_tot.view(bsz, n_heads).sum(dim=0).view(b_null_shape)
            if ctx.needs_input_grad[7]  # type: ignore[attr-defined]
            else None
        )
        return (
            dq.view(seq_len, bsz, n_heads, head_dim),
            dk.view(seq_len, bsz, n_heads, head_dim),
            dv.view(seq_len, bsz, n_heads, head_dim),
            dg.view(seq_len, bsz, n_heads, 1),
            dbeta.view(seq_len, bsz, n_heads, 1),
            dalpha.view(seq_len, bsz, n_heads, 1),
            dtau,
            db_null,
            d_ki_cur.view(bsz, n_heads, n_slots, head_dim),
            d_vi_cur.view(bsz, n_heads, n_slots, head_dim),
            None,
            None,
            None,
            None,
            None,
            None,
        )


@torch._dynamo.disable  # type: ignore[untyped-decorator]
def _run_scan_triton(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    alpha: Tensor,
    tau: Tensor,
    init_state: BWVMFCRPState,
    *,
    b_null: Tensor | None,
    cos_0: float,
    kappa: float,
    return_history: bool,
    chunk_size: int = 64,
) -> tuple[Tensor, BWVMFCRPState, tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None]:
    """Implémentation partagée du scan SRAM Triton avec checkpointing `O(T/C)` si `T > chunk_size`."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton indisponible : impossible d'appeler bw_vmf_crp_scan_triton")
    if not q.is_cuda:
        raise ValueError("bw_vmf_crp_scan_triton exige des tenseurs CUDA")
    seq_len = int(q.shape[0])
    n_heads = int(q.shape[2])
    n_slots = int(init_state.keys.shape[2])
    head_dim = int(init_state.keys.shape[3])
    if n_slots not in (32, 64) or head_dim not in (32, 64):
        raise ValueError(f"Triton exige M, d_h in (32, 64), reçu M={n_slots}, d_h={head_dim}")
    b_null_t = (
        b_null.float()
        if b_null is not None
        else torch.full((n_heads,), float(cos_0), device=q.device, dtype=torch.float32)
    )
    needs_grad = torch.is_grad_enabled() and any(
        t.requires_grad
        for t in (q, k, v, g, beta, alpha, tau, b_null_t, init_state.keys, init_state.values)
    )
    hist: tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None = None
    with torch.autocast(device_type=q.device.type, enabled=False):
        if needs_grad and (not return_history) and seq_len > int(chunk_size):
            y, k_f, v_f, p_f, c_f, dk_f = _BWVMFCRPChunkedAutogradFn.apply(
                q.float(),
                k.float(),
                v.float(),
                g.float(),
                beta.float(),
                alpha.float(),
                tau.float(),
                b_null_t,
                init_state.keys.float(),
                init_state.values.float(),
                init_state.prec.float(),
                init_state.counts.float(),
                init_state.d_k.float(),
                float(cos_0),
                float(kappa),
                int(chunk_size),
            )
        elif needs_grad:
            y, k_f, v_f, p_f, c_f, dk_f, k_h, v_h, p_h, c_h, dk_h = _BWVMFCRPAutogradFn.apply(
                q.float(),
                k.float(),
                v.float(),
                g.float(),
                beta.float(),
                alpha.float(),
                tau.float(),
                b_null_t,
                init_state.keys.float(),
                init_state.values.float(),
                init_state.prec.float(),
                init_state.counts.float(),
                init_state.d_k.float(),
                float(cos_0),
                float(kappa),
            )
            if return_history:
                hist = (k_h, v_h, p_h, c_h, dk_h)
        else:
            seq_len, bsz, n_heads, _ = q.shape
            bh = bsz * n_heads
            gamma = 1.0 / (kappa * float(n_slots))
            q_c = q.float().contiguous().view(seq_len, bh, head_dim)
            k_c = k.float().contiguous().view(seq_len, bh, head_dim)
            v_c = v.float().contiguous().view(seq_len, bh, head_dim)
            g_c = g.float().contiguous().view(seq_len, bh)
            b_c = beta.float().contiguous().view(seq_len, bh)
            a_c = alpha.float().contiguous().view(seq_len, bh)
            tau_bh = tau.float().view(1, n_heads).expand(bsz, n_heads).contiguous().view(bh)
            b_null_bh = b_null_t.view(1, n_heads).expand(bsz, n_heads).contiguous().view(bh)
            ki_c = init_state.keys.float().contiguous().view(bh, n_slots, head_dim)
            vi_c = init_state.values.float().contiguous().view(bh, n_slots, head_dim)
            pi_c = init_state.prec.float().contiguous().view(bh, head_dim, head_dim)
            ci_c = init_state.counts.float().contiguous().view(bh, n_slots)
            dki_c = init_state.d_k.float().contiguous().view(bh, n_slots)
            y_out = torch.empty((seq_len, bh, head_dim), device=q.device, dtype=torch.float32)
            if return_history:
                k_hist = torch.empty(
                    (seq_len, bh, n_slots, head_dim), device=q.device, dtype=torch.float32
                )
                v_hist = torch.empty(
                    (seq_len, bh, n_slots, head_dim), device=q.device, dtype=torch.float32
                )
                p_hist = torch.empty(
                    (seq_len, bh, head_dim, head_dim), device=q.device, dtype=torch.float32
                )
                c_hist = torch.empty((seq_len, bh, n_slots), device=q.device, dtype=torch.float32)
                dk_hist = torch.empty((seq_len, bh, n_slots), device=q.device, dtype=torch.float32)
            else:
                dummy = torch.empty((1,), device=q.device, dtype=torch.float32)
                k_hist = v_hist = p_hist = c_hist = dk_hist = dummy
            k_fin = torch.empty_like(ki_c)
            v_fin = torch.empty_like(vi_c)
            p_fin = torch.empty_like(pi_c)
            c_fin = torch.empty_like(ci_c)
            dk_fin = torch.empty_like(dki_c)
            n_warps = 8 if (n_slots == 64 or head_dim == 64) else 4
            _bw_vmf_crp_fwd_kernel[(bh,)](
                q_c,
                k_c,
                v_c,
                g_c,
                b_c,
                a_c,
                tau_bh,
                b_null_bh,
                ki_c,
                vi_c,
                pi_c,
                ci_c,
                dki_c,
                y_out,
                k_hist,
                v_hist,
                p_hist,
                c_hist,
                dk_hist,
                k_fin,
                v_fin,
                p_fin,
                c_fin,
                dk_fin,
                seq_len,
                bh,
                COS_0=float(cos_0),
                KAPPA=float(kappa),
                GAMMA=float(gamma),
                M=n_slots,
                D_H=head_dim,
                SAVE_HIST=return_history,
                num_warps=n_warps,
                num_stages=1,
            )
            y = y_out.view(seq_len, bsz, n_heads, head_dim)
            k_f = k_fin.view(bsz, n_heads, n_slots, head_dim)
            v_f = v_fin.view(bsz, n_heads, n_slots, head_dim)
            p_f = p_fin.view(bsz, n_heads, head_dim, head_dim)
            c_f = c_fin.view(bsz, n_heads, n_slots)
            dk_f = dk_fin.view(bsz, n_heads, n_slots)
            if return_history:
                hist = (
                    k_hist.view(seq_len, bsz, n_heads, n_slots, head_dim),
                    v_hist.view(seq_len, bsz, n_heads, n_slots, head_dim),
                    p_hist.view(seq_len, bsz, n_heads, head_dim, head_dim),
                    c_hist.view(seq_len, bsz, n_heads, n_slots),
                    dk_hist.view(seq_len, bsz, n_heads, n_slots),
                )
    return y, BWVMFCRPState(keys=k_f, values=v_f, prec=p_f, counts=c_f, d_k=dk_f), hist


def bw_vmf_crp_scan_triton(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    alpha: Tensor,
    tau: Tensor,
    init_state: BWVMFCRPState,
    *,
    b_null: Tensor | None = None,
    cos_0: float = 0.65,
    kappa: float = 8.0,
    chunk_size: int = 64,
) -> tuple[Tensor, BWVMFCRPState]:
    """Point d'entrée public du scan SRAM Triton `BW-vMF-CRP` (exige CUDA + `M, d_h in {32, 64}`)."""
    y, state, _ = _run_scan_triton(
        q,
        k,
        v,
        g,
        beta,
        alpha,
        tau,
        init_state,
        b_null=b_null,
        cos_0=cos_0,
        kappa=kappa,
        return_history=False,
        chunk_size=chunk_size,
    )
    return y, state


def bw_vmf_crp_scan_with_history_triton(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    alpha: Tensor,
    tau: Tensor,
    init_state: BWVMFCRPState,
    *,
    b_null: Tensor | None = None,
    cos_0: float = 0.65,
    kappa: float = 8.0,
) -> tuple[Tensor, BWVMFCRPState, tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]:
    """Scan SRAM Triton retournant aussi `(k_hist, v_hist, p_hist, c_hist, dk_hist)` pré-écriture."""
    y, state, hist = _run_scan_triton(
        q,
        k,
        v,
        g,
        beta,
        alpha,
        tau,
        init_state,
        b_null=b_null,
        cos_0=cos_0,
        kappa=kappa,
        return_history=True,
    )
    assert hist is not None
    return y, state, hist


# ============================================================================
# Couche, Bloc et Modèle bouclé sphérique pur `BWVMFCRPLoopedLM`
# ============================================================================
class BWVMFCRPLayer(nn.Module):
    """Couche mémoire associative blanchie bornée `BW-vMF-CRP` `O(1)` en `T` (`SO(d_h)`-équivariante)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        n_slots: int = 64,
        cos_0: float = 0.65,
        kappa: float = 8.0,
        tau_min: float = 4.0,
        tau_max: float = 32.0,
        tau_init: float = 8.0,
        alpha_bias: float = -6.0,
        gate_bias: float = 2.0,
        beta_bias: float = 2.0,
        n_eff_layers: int = 2,
        use_triton: bool = True,
        learn_read_null: bool = False,
        read_null_init: float = 0.35,
        chunk_size: int = 64,
        use_conv: bool = False,
        conv_kernel: int = 4,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0 or n_slots < 1 or kappa <= 0.0:
            raise ValueError(
                f"Config BWVMFCRPLayer invalide : d={d_model}, h={n_heads}, M={n_slots}"
            )
        if learn_read_null and not (-2.0 < read_null_init < 2.0):
            raise ValueError(f"read_null_init doit être dans (-2, 2) (reçu {read_null_init})")
        if use_conv and conv_kernel < 2:
            raise ValueError(f"conv_kernel doit être >= 2 (reçu {conv_kernel})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_slots = n_slots
        self.cos_0 = float(cos_0)
        self.kappa = float(kappa)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.use_triton = bool(use_triton)
        self.learn_read_null = bool(learn_read_null)
        self.chunk_size = max(1, int(chunk_size))
        self.use_conv = bool(use_conv)
        self.conv_kernel = int(conv_kernel)

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.w_gates = nn.Linear(d_model, 3 * n_heads, bias=True)
        if self.use_conv:
            self.conv_q: nn.Conv1d | None = nn.Conv1d(
                d_model, d_model, kernel_size=self.conv_kernel, groups=d_model, bias=False
            )
            self.conv_k: nn.Conv1d | None = nn.Conv1d(
                d_model, d_model, kernel_size=self.conv_kernel, groups=d_model, bias=False
            )
            self.conv_v: nn.Conv1d | None = nn.Conv1d(
                d_model, d_model, kernel_size=self.conv_kernel, groups=d_model, bias=False
            )
            _init_identity_causal_conv(self.conv_q)
            _init_identity_causal_conv(self.conv_k)
            _init_identity_causal_conv(self.conv_v)
        else:
            self.conv_q = None
            self.conv_k = None
            self.conv_v = None
        raw_init = _raw_tau_for_init(tau_init, tau_min, tau_max)
        self.raw_tau = nn.Parameter(torch.full((n_heads,), raw_init, dtype=torch.float32))
        if self.learn_read_null:
            raw_b_init = 2.0 * math.atanh(read_null_init / 2.0)
            self.raw_b_null: nn.Parameter | None = nn.Parameter(
                torch.full((n_heads,), raw_b_init, dtype=torch.float32)
            )
        else:
            self.raw_b_null = None

        for lin in (self.w_q, self.w_k, self.w_v):
            nn.init.normal_(lin.weight, std=0.5 / math.sqrt(float(d_model)))
        nn.init.normal_(self.w_o.weight, std=0.02 / math.sqrt(2.0 * float(max(1, n_eff_layers))))
        nn.init.normal_(self.w_gates.weight, std=0.02)
        with torch.no_grad():
            self.w_gates.bias[:n_heads].fill_(float(gate_bias))
            self.w_gates.bias[n_heads : 2 * n_heads].fill_(float(beta_bias))
            self.w_gates.bias[2 * n_heads :].fill_(float(alpha_bias))

    def tau_values(self) -> Tensor:
        """Retourne le vecteur température `tau` par tête dans `(tau_min, tau_max)`."""
        return _tau_bounded(self.raw_tau, self.tau_min, self.tau_max)

    def b_null_values(self) -> Tensor | None:
        """Retourne le seuil nul de lecture `b_null` par tête dans `(-2, 2)`, ou `None` si fixé à `cos_0`."""
        if self.raw_b_null is None:
            return None
        return 2.0 * torch.tanh(0.5 * self.raw_b_null.float())

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> BWVMFCRPState:
        """Construit l'état initial `(0, 0, I, 0, 1)` (plus tampons `conv1d` si `use_conv`)."""
        base = bw_vmf_crp_init_state(batch_size, self.n_heads, self.n_slots, self.head_dim, device)
        if not self.use_conv:
            return base
        km1 = self.conv_kernel - 1
        return BWVMFCRPState(
            keys=base.keys,
            values=base.values,
            prec=base.prec,
            counts=base.counts,
            d_k=base.d_k,
            conv_q=torch.zeros((batch_size, self.d_model, km1), device=device, dtype=dtype),
            conv_k=torch.zeros((batch_size, self.d_model, km1), device=device, dtype=dtype),
            conv_v=torch.zeros((batch_size, self.d_model, km1), device=device, dtype=dtype),
        )

    def _project_inputs(
        self, x_in: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        bsz, seq_len, _ = x_in.shape
        h, hd = self.n_heads, self.head_dim
        q_raw, k_raw, v_raw = self.w_q(x_in), self.w_k(x_in), self.w_v(x_in)
        if self.conv_q is not None and self.conv_k is not None and self.conv_v is not None:
            q_raw = _causal_conv1d_forward(q_raw, self.conv_q)
            k_raw = _causal_conv1d_forward(k_raw, self.conv_k)
            v_raw = _causal_conv1d_forward(v_raw, self.conv_v)
        q = F.normalize(
            q_raw.float().view(bsz, seq_len, h, hd).transpose(0, 1).contiguous(),
            p=2.0,
            dim=-1,
            eps=1e-6,
        )
        k = F.normalize(
            k_raw.float().view(bsz, seq_len, h, hd).transpose(0, 1).contiguous(),
            p=2.0,
            dim=-1,
            eps=1e-6,
        )
        v = F.normalize(
            v_raw.float().view(bsz, seq_len, h, hd).transpose(0, 1).contiguous(),
            p=2.0,
            dim=-1,
            eps=1e-6,
        )
        gates = self.w_gates(x_in).float().view(bsz, seq_len, 3, h).permute(1, 0, 3, 2).contiguous()
        g = torch.sigmoid(gates[..., 0:1])
        beta = torch.sigmoid(gates[..., 1:2])
        alpha = torch.sigmoid(gates[..., 2:3])
        return q, k, v, g, beta, alpha

    def build_cache(
        self, k_hist: Tensor, v_hist: Tensor, p_hist: Tensor, c_hist: Tensor
    ) -> BWVMFCRPCache:
        """Construit le cache lecture seule partagé pour `r >= 2` (`dk_live_hist` calculé 1 fois)."""
        p_det = p_hist.detach().float()
        c_det = c_hist.detach().float()
        with torch.autocast(device_type=k_hist.device.type, enabled=False):
            kf = k_hist.float()
            vf = v_hist.float()
            pk_hist = torch.matmul(kf, p_det)
            dk_live_hist = (kf * pk_hist).sum(dim=-1).clamp_min(_EPS)
        return BWVMFCRPCache(
            k_hist=kf, v_hist=vf, p_hist=p_det, c_hist=c_det, dk_live_hist=dk_live_hist
        )

    def _can_use_triton(self, x_in: Tensor, seq_len: int, *, require_history: bool = False) -> bool:
        return (
            self.use_triton
            and TRITON_AVAILABLE
            and x_in.is_cuda
            and self.n_slots in (32, 64)
            and self.head_dim in (32, 64)
            and (not require_history or seq_len <= 128)
        )

    def forward_with_state(
        self, x_in: Tensor, state: BWVMFCRPState | None = None
    ) -> tuple[Tensor, BWVMFCRPState]:
        """Exécute la récurrence causale `BW-vMF-CRP` sur `[B, T, d]` et retourne `(y, état)`."""
        bsz, seq_len, d = x_in.shape
        q, k, v, g, beta, alpha = self._project_inputs(x_in)
        cur = self.init_state(bsz, x_in.device, x_in.dtype) if state is None else state
        tau = self.tau_values()
        b_null = self.b_null_values()
        if self._can_use_triton(x_in, seq_len, require_history=False):
            y_seq, nxt = bw_vmf_crp_scan_triton(
                q,
                k,
                v,
                g,
                beta,
                alpha,
                tau,
                cur,
                b_null=b_null,
                cos_0=self.cos_0,
                kappa=self.kappa,
                chunk_size=self.chunk_size,
            )
        else:
            y_seq, nxt = bw_vmf_crp_scan_ref(
                q,
                k,
                v,
                g,
                beta,
                alpha,
                tau,
                cur,
                b_null=b_null,
                cos_0=self.cos_0,
                kappa=self.kappa,
                use_live_dk=torch.is_grad_enabled(),
            )
        y_bt = y_seq.transpose(0, 1).contiguous().reshape(bsz, seq_len, d)
        out: Tensor = self.w_o(y_bt.to(self.w_o.weight.dtype))
        return out, nxt

    def forward_with_cache(
        self, x_in: Tensor, state: BWVMFCRPState | None = None
    ) -> tuple[Tensor, BWVMFCRPState, BWVMFCRPCache]:
        """Exécute `r=1` et retourne `(y, état_final, cache_pré_écriture)` pour les passes `r>=2`."""
        bsz, seq_len, d = x_in.shape
        q, k, v, g, beta, alpha = self._project_inputs(x_in)
        cur = self.init_state(bsz, x_in.device, x_in.dtype) if state is None else state
        tau = self.tau_values()
        b_null = self.b_null_values()
        if self._can_use_triton(x_in, seq_len, require_history=True):
            y_seq, nxt, (k_h, v_h, p_h, c_h, _) = bw_vmf_crp_scan_with_history_triton(
                q, k, v, g, beta, alpha, tau, cur, b_null=b_null, cos_0=self.cos_0, kappa=self.kappa
            )
        else:
            y_seq, nxt, (k_h, v_h, p_h, c_h, _) = bw_vmf_crp_scan_with_history_ref(
                q,
                k,
                v,
                g,
                beta,
                alpha,
                tau,
                cur,
                b_null=b_null,
                cos_0=self.cos_0,
                kappa=self.kappa,
                use_live_dk=torch.is_grad_enabled(),
            )
        cache = self.build_cache(k_h, v_h, p_h, c_h)
        y_bt = y_seq.transpose(0, 1).contiguous().reshape(bsz, seq_len, d)
        out: Tensor = self.w_o(y_bt.to(self.w_o.weight.dtype))
        return out, nxt, cache

    def _read_attention_from_cache(
        self, x_in: Tensor, cache: BWVMFCRPCache
    ) -> tuple[Tensor, Tensor]:
        """Calcule `(y_seq [T,B,H,d_h], a_null [T,B,H,1])` en FP32 via Éq. 1 depuis `cache`."""
        bsz, seq_len, _ = x_in.shape
        h, hd = self.n_heads, self.head_dim
        q = F.normalize(
            self.w_q(x_in).float().view(bsz, seq_len, h, hd).transpose(0, 1).contiguous(),
            p=2.0,
            dim=-1,
            eps=1e-6,
        )
        tau = self.tau_values().view(1, 1, h, 1)
        b_null = self.b_null_values()
        with torch.autocast(device_type=x_in.device.type, enabled=False):
            pq = torch.matmul(cache.p_hist, q.unsqueeze(-1)).squeeze(-1)
            qpq = (q * pq).sum(dim=-1).clamp_min(_EPS)
            s_q = torch.matmul(cache.k_hist, pq.unsqueeze(-1)).squeeze(-1) * torch.rsqrt(
                cache.dk_live_hist * qpq.unsqueeze(-1)
            )
            log_c = torch.log(cache.c_hist.clamp_min(_LOG_EPS))
            logits_q = log_c + tau * s_q
            log_null = tau * (b_null.view(1, 1, h, 1) if b_null is not None else self.cos_0)
            lse_all = torch.logaddexp(torch.logsumexp(logits_q, dim=-1, keepdim=True), log_null)
            a_t = torch.exp(logits_q - lse_all)
            a_null = torch.exp(log_null - lse_all)
            y_seq = torch.matmul(a_t.unsqueeze(-2), cache.v_hist).squeeze(-2)
        return y_seq, a_null

    def read_from_cache(self, x_in: Tensor, cache: BWVMFCRPCache) -> Tensor:
        """Lecture seule vectorisée Éq. 1 (ne projette que `w_q`, ne modifie jamais la mémoire)."""
        bsz, seq_len, d = x_in.shape
        y_seq, _ = self._read_attention_from_cache(x_in, cache)
        y_bt = y_seq.transpose(0, 1).contiguous().reshape(bsz, seq_len, d)
        out: Tensor = self.w_o(y_bt.to(self.w_o.weight.dtype))
        return out

    def read_from_state(self, x_t: Tensor, state: BWVMFCRPState) -> Tensor:
        """Lecture seule `O(1)` à `T=1` sur l'état pré-écriture `state` (Éq. 1 exact)."""
        is_2d = x_t.ndim == 2
        x_seq = x_t.unsqueeze(1) if is_2d else x_t
        if x_seq.shape[1] != 1:
            raise ValueError(f"read_from_state attend T=1 (reçu {tuple(x_t.shape)})")
        bsz = int(x_seq.shape[0])
        h, hd = self.n_heads, self.head_dim
        q = F.normalize(
            self.w_q(x_seq).float().view(bsz, 1, h, hd).squeeze(1),
            p=2.0,
            dim=-1,
            eps=1e-6,
        )
        tau = self.tau_values().view(1, h, 1)
        b_null = self.b_null_values()
        with torch.autocast(device_type=x_t.device.type, enabled=False):
            p_det = state.prec.detach().float()
            c_det = state.counts.detach().float()
            kf = state.keys.float()
            vf = state.values.float()
            pk_all = torch.matmul(kf, p_det)
            dk_live = (kf * pk_all).sum(dim=-1).clamp_min(_EPS)
            pq = torch.matmul(p_det, q.unsqueeze(-1)).squeeze(-1)
            qpq = (q * pq).sum(dim=-1).clamp_min(_EPS)
            s_q = torch.matmul(kf, pq.unsqueeze(-1)).squeeze(-1) * torch.rsqrt(
                dk_live * qpq.unsqueeze(-1)
            )
            log_c = torch.log(c_det.clamp_min(_LOG_EPS))
            logits_q = log_c + tau * s_q
            log_null = tau * (b_null.view(1, h, 1) if b_null is not None else self.cos_0)
            lse_all = torch.logaddexp(torch.logsumexp(logits_q, dim=-1, keepdim=True), log_null)
            a_t = torch.exp(logits_q - lse_all)
            y_t = torch.matmul(a_t.unsqueeze(-2), vf).squeeze(-2)
        out_bt = y_t.reshape(bsz, 1, self.d_model)
        out: Tensor = self.w_o(out_bt.to(self.w_o.weight.dtype))
        return out[:, 0, :] if is_2d else out

    def step_decode(self, x_t: Tensor, state: BWVMFCRPState) -> tuple[Tensor, BWVMFCRPState]:
        """Exécute un unique pas incrémental `O(1)` (`x_t [B, d]` ou `[B, 1, d]`)."""
        is_2d = x_t.ndim == 2
        x_seq = x_t.unsqueeze(1) if is_2d else x_t
        if x_seq.shape[1] != 1:
            raise ValueError(f"step_decode attend T=1 (reçu {tuple(x_t.shape)})")
        bsz = int(x_seq.shape[0])
        h, hd = self.n_heads, self.head_dim
        x_1 = x_seq[:, 0, :]
        q_raw, k_raw, v_raw = self.w_q(x_1), self.w_k(x_1), self.w_v(x_1)
        new_cq: Tensor | None = None
        new_ck: Tensor | None = None
        new_cv: Tensor | None = None
        if self.conv_q is not None and self.conv_k is not None and self.conv_v is not None:
            if state.conv_q is None or state.conv_k is None or state.conv_v is None:
                raise ValueError("Tampons conv manquants dans BWVMFCRPState avec use_conv=True")
            q_raw, new_cq = _causal_conv1d_step(q_raw, self.conv_q, state.conv_q)
            k_raw, new_ck = _causal_conv1d_step(k_raw, self.conv_k, state.conv_k)
            v_raw, new_cv = _causal_conv1d_step(v_raw, self.conv_v, state.conv_v)
        q1 = F.normalize(q_raw.float().view(bsz, h, hd), p=2.0, dim=-1, eps=1e-6)
        k1 = F.normalize(k_raw.float().view(bsz, h, hd), p=2.0, dim=-1, eps=1e-6)
        v1 = F.normalize(v_raw.float().view(bsz, h, hd), p=2.0, dim=-1, eps=1e-6)
        gates = self.w_gates(x_1).float().view(bsz, 3, h).transpose(1, 2).contiguous()
        g1 = torch.sigmoid(gates[..., 0:1])
        b1 = torch.sigmoid(gates[..., 1:2])
        a1 = torch.sigmoid(gates[..., 2:3])
        tau = self.tau_values().view(1, h, 1)
        b_null = self.b_null_values()
        with torch.autocast(device_type=x_t.device.type, enabled=False):
            y_t, nxt = bw_vmf_crp_step_ref(
                q1,
                k1,
                v1,
                g1,
                b1,
                a1,
                state,
                tau,
                b_null=b_null,
                cos_0=self.cos_0,
                kappa=self.kappa,
                use_live_dk=False,
            )
        nxt_full = BWVMFCRPState(
            keys=nxt.keys,
            values=nxt.values,
            prec=nxt.prec,
            counts=nxt.counts,
            d_k=nxt.d_k,
            conv_q=new_cq,
            conv_k=new_ck,
            conv_v=new_cv,
        )
        out_bt = y_t.reshape(bsz, 1, self.d_model)
        out: Tensor = self.w_o(out_bt.to(self.w_o.weight.dtype))
        return (out[:, 0, :] if is_2d else out), nxt_full

    @torch.no_grad()
    def inspect_batch(self, x_in: Tensor) -> tuple[Tensor, Tensor]:
        """Retourne `(g [B, T, H], counts_final [B, H, M])` pour le diagnostic hors chemin chaud."""
        _, _, _, g, _, _ = self._project_inputs(x_in)
        _, nxt = self.forward_with_state(x_in)
        return g.squeeze(-1).transpose(0, 1).contiguous(), nxt.counts

    @torch.no_grad()
    def inspect_gates_and_null(self, x_in: Tensor, cache: BWVMFCRPCache) -> tuple[Tensor, float]:
        """Retourne `(g [B, T, H], mean_a_null)` calculés sur `cache` sans rescan mémoire."""
        _, _, _, g, _, _ = self._project_inputs(x_in)
        _, a_null = self._read_attention_from_cache(x_in, cache)
        return g.squeeze(-1).transpose(0, 1).contiguous(), float(a_null.mean().item())

    def forward(self, x_in: Tensor) -> Tensor:
        """Applique `BW-vMF-CRP` causalement sur `[B, T, d]` et retourne `[B, T, d]`."""
        out, _ = self.forward_with_state(x_in)
        return out


class BWVMFCRPBlock(nn.Module):
    """Bloc sphérique pur `BWVMFCRPLayer + SwiGLU saturé` sur `(S^{d_h-1})^H` (zéro `RMSNorm`)."""

    def __init__(self, cfg: BWVMFCRPConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0 or cfg.d_ff < 1:
            raise ValueError(f"Config BWVMFCRPBlock invalide : d={cfg.d_model}, h={cfg.n_heads}")
        self.cfg = cfg
        self.scale_rms = math.sqrt(float(cfg.d_sphere))
        self.lam_0 = (
            nn.Parameter(torch.full((1,), float(cfg.lam_0_init))) if cfg.use_x0_skip else None
        )
        self.mem = BWVMFCRPLayer(
            cfg.d_model,
            cfg.n_heads,
            n_slots=cfg.n_slots,
            cos_0=cfg.cos_0,
            kappa=cfg.kappa,
            tau_min=cfg.tau_min,
            tau_max=cfg.tau_max,
            tau_init=cfg.tau_init,
            alpha_bias=cfg.alpha_bias,
            gate_bias=cfg.gate_bias,
            beta_bias=cfg.beta_bias,
            n_eff_layers=cfg.n_blocks_per_iter,
            use_triton=cfg.use_triton,
            learn_read_null=cfg.learn_read_null,
            read_null_init=cfg.read_null_init,
            chunk_size=cfg.chunk_size,
            use_conv=cfg.use_conv,
            conv_kernel=cfg.conv_kernel,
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

    def _apply_ff(self, q: Tensor, x0: Tensor | None) -> Tensor:
        bsz, n_s, d_s = int(q.shape[0]), int(q.shape[-2]), int(q.shape[-1])
        x_q = (self.scale_rms * q.float()).reshape(*q.shape[:-2], self.cfg.d_model)
        x_q = x_q.to(self.ff_gate.weight.dtype)
        h_ff = F.silu(self.ff_gate(x_q)) * self.ff_up(x_q)
        v_ff = self.ff_down(h_ff).float().reshape(*q.shape[:-2], n_s, d_s)
        v_ff_sat = v_ff * torch.rsqrt((v_ff * v_ff).sum(dim=-1, keepdim=True) + 1.0)
        del bsz
        return exp_sphere_step(q, self._add_anchor(v_ff_sat, x0))

    def forward(self, st: Tensor, *, x0: Tensor | None = None) -> Tensor:
        """Exécute un bloc `BW-vMF-CRP + SwiGLU` par deux pas géodésiques exacts."""
        bsz, seq_len, n_s, d_s = st.shape
        x_in = self._sphere_to_model(st)
        v_mem = self.mem(x_in.to(self.mem.w_q.weight.dtype)).reshape(bsz, seq_len, n_s, d_s)
        q = exp_sphere_step(st, self._add_anchor(v_mem, x0))
        return self._apply_ff(q, x0)

    def forward_with_cache(
        self, st: Tensor, *, x0: Tensor | None = None, state: BWVMFCRPState | None = None
    ) -> tuple[Tensor, BWVMFCRPState, BWVMFCRPCache]:
        """Exécute `r=1` et retourne `(st_out, état_final, cache_pré_écriture)`."""
        bsz, seq_len, n_s, d_s = st.shape
        x_in = self._sphere_to_model(st)
        y_mem, nxt, cache = self.mem.forward_with_cache(x_in.to(self.mem.w_q.weight.dtype), state)
        v_mem = y_mem.reshape(bsz, seq_len, n_s, d_s)
        q = exp_sphere_step(st, self._add_anchor(v_mem, x0))
        return self._apply_ff(q, x0), nxt, cache

    def forward_read_only(
        self, st: Tensor, cache: BWVMFCRPCache, *, x0: Tensor | None = None
    ) -> Tensor:
        """Exécute un bloc en lecture seule sur `cache` (`r >= 2`, aucune écriture mémoire)."""
        bsz, seq_len, n_s, d_s = st.shape
        x_in = self._sphere_to_model(st)
        y_mem = self.mem.read_from_cache(x_in.to(self.mem.w_q.weight.dtype), cache)
        v_mem = y_mem.reshape(bsz, seq_len, n_s, d_s)
        q = exp_sphere_step(st, self._add_anchor(v_mem, x0))
        return self._apply_ff(q, x0)

    def step_decode_block(
        self, st_t: Tensor, x0_t: Tensor, state: BWVMFCRPState
    ) -> tuple[Tensor, BWVMFCRPState]:
        """Exécute un pas `O(1)` d'écriture/lecture (`r=1`) sur un token `st_t [B, n_s, d_s]`."""
        bsz, n_s, d_s = st_t.shape
        x_in = (self.scale_rms * st_t.float()).reshape(bsz, self.cfg.d_model)
        y_mem, nxt = self.mem.step_decode(x_in.to(self.mem.w_q.weight.dtype), state)
        v_mem = y_mem.reshape(bsz, n_s, d_s)
        q = exp_sphere_step(st_t, self._add_anchor(v_mem, x0_t))
        return self._apply_ff(q, x0_t), nxt

    def step_read_only_block(self, st_t: Tensor, x0_t: Tensor, state: BWVMFCRPState) -> Tensor:
        """Exécute un pas `O(1)` lecture seule (`r >= 2`) sur l'état pré-écriture `state`."""
        bsz, n_s, d_s = st_t.shape
        x_in = (self.scale_rms * st_t.float()).reshape(bsz, self.cfg.d_model)
        y_mem = self.mem.read_from_state(x_in.to(self.mem.w_q.weight.dtype), state)
        v_mem = y_mem.reshape(bsz, n_s, d_s)
        q = exp_sphere_step(st_t, self._add_anchor(v_mem, x0_t))
        return self._apply_ff(q, x0_t)


class BWVMFCRPLoopedLM(_SphericalFPLMBase):
    """Tronc bouclé sphérique pur `BW-vMF-CRP` avec `1` scalaire isotrope `tau_out` par sphère."""

    def __init__(self, cfg: BWVMFCRPConfig) -> None:
        if cfg.n_blocks_per_iter < 1:
            raise ValueError(f"n_blocks_per_iter doit être >= 1 (reçu {cfg.n_blocks_per_iter})")
        if cfg.persistent_memory and cfg.use_conv:
            raise ValueError("use_conv=True est incompatible avec persistent_memory=True")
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
        self.blocks = nn.ModuleList([BWVMFCRPBlock(cfg) for _ in range(cfg.n_blocks_per_iter)])

    def _iter_blocks(self, st: Tensor, x0: Tensor, sdt: float) -> Tensor:
        del sdt
        for blk in self.blocks:
            assert isinstance(blk, BWVMFCRPBlock)
            st = blk(st, x0=x0)
        return st.float()

    def _hidden_from_state(self, st: Tensor) -> Tensor:
        tau_out = _tau_from_raw(self.raw_tau_out, self.tau_out_max)
        h = (st.float() * tau_out.view(1, 1, self.n_spheres, 1)).reshape(
            int(st.shape[0]), int(st.shape[1]), self.cfg.d_model
        )
        return h.to(self.head.weight.dtype)

    def _readout_logits(self, st: Tensor) -> Tensor:
        logits: Tensor = self.head(self._hidden_from_state(st))
        return logits

    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        k_iters: int | None = None,
        inputs_embeds: Tensor | None = None,
    ) -> Tensor:
        """Route `m(token_ids)` vers `forward_prose` en mode non persistant, sinon `forward_equilibrium`."""
        if (
            k_iters is None
            and inputs_embeds is None
            and input_ids is not None
            and not self.cfg.persistent_memory
        ):
            return self.forward_prose(input_ids)
        return super().forward(
            input_ids,
            k_iters=(4 if k_iters is None else k_iters),
            inputs_embeds=inputs_embeds,
        )

    def forward_prose(
        self,
        token_ids: Tensor,
        *,
        n_loops: int | None = None,
        dt: float | None = None,
        return_hidden: bool = False,
    ) -> Tensor:
        """Passe avant prose `O(1)` (`k_train` itérations de `n_blocks_per_iter` blocs)."""
        del dt
        k = self.cfg.k_train if n_loops is None else int(n_loops)
        x0 = st = self._init_state(token_ids)
        for _ in range(max(1, k)):
            st = self._iter_blocks(st, x0, 1.0)
        h = self._hidden_from_state(st)
        if return_hidden:
            return h
        logits: Tensor = self.head(h)
        return logits

    def forward_logits_hidden_drift(
        self,
        token_ids: Tensor,
        *,
        n_loops: int | None = None,
        dt: float | None = None,
    ) -> tuple[Tensor, Tensor, float]:
        """Retourne `(logits, hidden, max_sphere_norm_drift)` pour le banc prose `N2`."""
        del dt
        k = self.cfg.k_train if n_loops is None else int(n_loops)
        x0 = st = self._init_state(token_ids)
        for _ in range(max(1, k)):
            st = self._iter_blocks(st, x0, 1.0)
        h = self._hidden_from_state(st)
        logits: Tensor = self.head(h)
        return logits, h, max_sphere_norm_drift(st)

    def _run_first_iter_with_caches(self, x0: Tensor) -> tuple[Tensor, list[BWVMFCRPCache]]:
        st = x0
        caches: list[BWVMFCRPCache] = []
        for blk in self.blocks:
            assert isinstance(blk, BWVMFCRPBlock)
            st, _, cache = blk.forward_with_cache(st, x0=x0)
            caches.append(cache)
        return st.float(), caches

    def _run_read_only_iter(self, st: Tensor, x0: Tensor, caches: list[BWVMFCRPCache]) -> Tensor:
        for blk, cache in zip(self.blocks, caches, strict=True):
            assert isinstance(blk, BWVMFCRPBlock)
            st = blk.forward_read_only(st, cache, x0=x0)
        return st.float()

    def init_decode_states(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> list[BWVMFCRPState]:
        """Initialise un état `O(1)` par bloc pour `step_decode` ou `step_decode_persistent`."""
        states: list[BWVMFCRPState] = []
        for blk in self.blocks:
            assert isinstance(blk, BWVMFCRPBlock)
            states.append(blk.mem.init_state(batch_size, device, dtype))
        return states

    @torch.no_grad()
    def step_decode(
        self, token_ids: Tensor, states: list[BWVMFCRPState]
    ) -> tuple[Tensor, Tensor, list[BWVMFCRPState]]:
        """Pas incrémental `O(1)` (`token_ids [B]` ou `[B, 1]`) -> `(logits, hidden, next_states)`."""
        is_1d = token_ids.ndim == 1
        ids = token_ids.unsqueeze(1) if is_1d else token_ids
        if ids.shape[1] != 1:
            raise ValueError(f"step_decode attend T=1 (reçu {tuple(token_ids.shape)})")
        if self.cfg.k_train != 1:
            raise ValueError("step_decode incrémental non persistant exige k_train=1")
        x0_t = self._init_state(ids)[:, 0]
        st_t = x0_t
        next_states: list[BWVMFCRPState] = []
        for blk, pre_st in zip(self.blocks, states, strict=True):
            assert isinstance(blk, BWVMFCRPBlock)
            st_t, nxt_st = blk.step_decode_block(st_t, x0_t, pre_st)
            next_states.append(nxt_st)
        h = self._hidden_from_state(st_t.unsqueeze(1))
        logits: Tensor = self.head(h)
        if is_1d:
            return logits[:, 0, :], h[:, 0, :], next_states
        return logits, h, next_states

    @torch.no_grad()
    def step_decode_persistent(
        self, x0_t: Tensor, states: list[BWVMFCRPState], k_iters: int
    ) -> tuple[Tensor, list[BWVMFCRPState]]:
        """Décodage streaming `O(1)` : `r=1` met à jour `states`, `r=2..k_iters` relit pré-écriture."""
        if k_iters < 1:
            raise ValueError(f"k_iters doit être >= 1 (reçu {k_iters})")
        st_t = x0_t.float()
        next_states: list[BWVMFCRPState] = []
        for blk, pre_st in zip(self.blocks, states, strict=True):
            assert isinstance(blk, BWVMFCRPBlock)
            st_t, nxt_st = blk.step_decode_block(st_t, x0_t, pre_st)
            next_states.append(nxt_st)
        for _ in range(k_iters - 1):
            for blk, pre_st in zip(self.blocks, states, strict=True):
                assert isinstance(blk, BWVMFCRPBlock)
                st_t = blk.step_read_only_block(st_t, x0_t, pre_st)
        return st_t.float(), next_states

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
        """Itère `k_iters` fois ; si `persistent_memory`, `r=1` écrit et `r>=2` lit en lecture seule."""
        if not self.cfg.persistent_memory:
            return super().forward_equilibrium(
                input_ids,
                k_iters=k_iters,
                grad_iters=grad_iters,
                dt=dt,
                return_trace=return_trace,
                inputs_embeds=inputs_embeds,
            )
        if k_iters < 1 or grad_iters < 0:
            raise ValueError(f"Paramètres invalides : k_iters={k_iters}, grad_iters={grad_iters}")
        del dt
        init_fn, ref = self._resolve_init(input_ids, inputs_embeds)
        active = min(k_iters, grad_iters)
        warm = k_iters - active
        trace: list[float] | None = [] if return_trace else None
        tail_vels: list[float] = []
        last_sq = torch.zeros((), device=ref.device, dtype=torch.float32)
        logits_prev: Tensor | None = None
        vel_sq_prev: Tensor | None = None
        vel_sq_last: Tensor | None = None

        if active == 0:
            with torch.no_grad():
                x0_ng = init_fn()
                st, caches = self._run_first_iter_with_caches(x0_ng)
                sq = self._vel_sq(st, x0_ng)
                vel_sq_last = sq
                last_sq, v_mean = sq.mean(), float(sq.sqrt().mean().item())
                if trace is not None:
                    trace.append(v_mean)
                tail_vels.append(v_mean)
                for _ in range(k_iters - 1):
                    nxt = self._run_read_only_iter(st, x0_ng, caches)
                    sq = self._vel_sq(nxt, st)
                    vel_sq_last = sq
                    last_sq, v_mean = sq.mean(), float(sq.sqrt().mean().item())
                    if trace is not None:
                        trace.append(v_mean)
                    tail_vels.append(v_mean)
                    st = nxt
                logits = self._readout_logits(st)
        else:
            # r=1 s'exécute TOUJOURS avec grad afin de garder `caches` vivants pour r >= 2.
            x0 = init_fn()
            st_1, caches = self._run_first_iter_with_caches(x0)
            sq_1 = self._vel_sq(st_1, x0)
            vel_sq_last = sq_1.detach() if warm > 0 else sq_1
            last_sq = sq_1.detach().mean() if warm > 0 else sq_1.mean()
            v_mean_1 = float(sq_1.detach().sqrt().mean().item())
            if trace is not None:
                trace.append(v_mean_1)
            tail_vels.append(v_mean_1)

            if k_iters == 1:
                st = st_1
            elif warm == 0:
                st = st_1
                for step_idx in range(1, k_iters):
                    if step_idx == k_iters - 1 and grad_iters >= 2:
                        logits_prev = self._readout_logits(st)
                        vel_sq_prev = vel_sq_last
                    nxt = self._run_read_only_iter(st, x0, caches)
                    sq = self._vel_sq(nxt, st)
                    vel_sq_last = sq
                    last_sq, v_mean = sq.mean(), float(sq.detach().sqrt().mean().item())
                    if trace is not None:
                        trace.append(v_mean)
                    tail_vels.append(v_mean)
                    st = nxt
            else:
                st_ng = st_1.detach()
                with torch.no_grad():
                    for _ in range(warm - 1):
                        nxt_ng = self._run_read_only_iter(st_ng, x0, caches)
                        sq_ng = self._vel_sq(nxt_ng, st_ng)
                        vel_sq_last = sq_ng
                        last_sq, v_mean = sq_ng.mean(), float(sq_ng.sqrt().mean().item())
                        if trace is not None:
                            trace.append(v_mean)
                        tail_vels.append(v_mean)
                        st_ng = nxt_ng
                st = st_ng.detach()
                for step_idx in range(active):
                    if step_idx == active - 1 and k_iters >= 2 and grad_iters >= 2:
                        logits_prev = self._readout_logits(st)
                        vel_sq_prev = vel_sq_last
                    nxt = self._run_read_only_iter(st, x0, caches)
                    sq = self._vel_sq(nxt, st)
                    vel_sq_last = sq
                    last_sq, v_mean = sq.mean(), float(sq.detach().sqrt().mean().item())
                    if trace is not None:
                        trace.append(v_mean)
                    tail_vels.append(v_mean)
                    st = nxt
            logits = self._readout_logits(st)

        n_tail = max(1, min(3, len(tail_vels)))
        return EquilibriumOutput(
            logits,
            last_sq,
            sum(tail_vels[-n_tail:]) / float(n_tail),
            max_sphere_norm_drift(st),
            tuple(trace) if trace is not None else None,
            logits_prev,
            vel_sq_last,
            vel_sq_prev,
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
        """Arrêt adaptatif sans paramètre appris ; en mode persistant, `r=1` écrit et `r>=2` lit."""
        if not self.cfg.persistent_memory:
            return super().forward_adaptive(
                input_ids,
                k_min=k_min,
                k_max=k_max,
                eps_halt=eps_halt,
                dt=dt,
                query_pos=query_pos,
                inputs_embeds=inputs_embeds,
            )
        if k_min < 1 or k_max < k_min or eps_halt < 0.0:
            raise ValueError(
                f"Bornes invalides : k_min={k_min}, k_max={k_max}, eps_halt={eps_halt}"
            )
        del dt
        init_fn, ref = self._resolve_init(input_ids, inputs_embeds)
        bsz = int(ref.shape[0])
        x0 = init_fn()
        st = x0.clone()
        halted = torch.zeros(bsz, dtype=torch.bool, device=ref.device)
        k_used = torch.full((bsz,), k_max, dtype=torch.long, device=ref.device)
        vel_steps: list[Tensor] = []

        nxt, caches = self._run_first_iter_with_caches(x0)
        vel_all = _select_query_vel(self._vel_sq(nxt, st).sqrt(), query_pos)
        vel_steps.append(vel_all)
        st = nxt
        if 1 >= k_min:
            newly = (~halted) & (vel_all < eps_halt)
            if bool(newly.any().item()):
                halted = halted | newly
                k_used = torch.where(newly, torch.full_like(k_used, 1), k_used)

        for step in range(2, k_max + 1):
            if bool(halted.all().item()):
                break
            nxt = self._run_read_only_iter(st, x0, caches)
            vel_all = _select_query_vel(self._vel_sq(nxt, st).sqrt(), query_pos)
            vel_steps.append(torch.where(halted, torch.zeros_like(vel_all), vel_all))
            mask = halted.view(bsz, *([1] * (st.ndim - 1)))
            st = torch.where(mask, st, nxt)
            if step >= k_min:
                newly = (~halted) & (vel_all < eps_halt)
                if bool(newly.any().item()):
                    halted = halted | newly
                    k_used = torch.where(newly, torch.full_like(k_used, step), k_used)

        return AdaptiveOutput(
            self._readout_logits(st),
            k_used,
            torch.stack(vel_steps, dim=0),
            max_sphere_norm_drift(st),
        )

    @torch.no_grad()
    def inspect_diagnostics(
        self, inputs_embeds: Tensor, *, k_iters: int, n_edge_tokens: int = 36
    ) -> dict[str, float]:
        """Mesure les diagnostics à `r=1` et `r=k_iters` (portes, slots utilisés, `a_null`, `tau`, `lam_0`)."""
        x0 = st_r1 = self._init_embeds(inputs_embeds)
        caches_r1: list[BWVMFCRPCache] = []
        r1_ge: list[float] = []
        r1_gq: list[float] = []
        r1_us: list[float] = []
        r1_an: list[float] = []
        taus: list[float] = []
        b_nulls: list[float] = []
        b_null_vals: list[Tensor] = []
        lam0s: list[float] = []
        for blk in self.blocks:
            assert isinstance(blk, BWVMFCRPBlock)
            x_in = blk._sphere_to_model(st_r1).to(blk.mem.w_q.weight.dtype)
            st_r1, nxt, cache = blk.forward_with_cache(st_r1, x0=x0)
            caches_r1.append(cache)
            g_bth, a_null = blk.mem.inspect_gates_and_null(x_in, cache)
            r1_ge.append(float(g_bth[:, :n_edge_tokens, :].mean().item()))
            r1_gq.append(float(g_bth[:, n_edge_tokens:, :].mean().item()))
            r1_us.append(float((nxt.counts > 0.1).float().sum(dim=-1).mean().item()))
            r1_an.append(a_null)
            taus.append(float(blk.mem.tau_values().mean().item()))
            bn = blk.mem.b_null_values()
            if bn is not None:
                b_nulls.append(float(bn.mean().item()))
                b_null_vals.append(bn.detach().float())
            else:
                b_nulls.append(blk.mem.cos_0)
                b_null_vals.append(
                    torch.full((blk.mem.n_heads,), blk.mem.cos_0, dtype=torch.float32)
                )
            if blk.lam_0 is not None:
                lam0s.append(float(blk.lam_0.mean().item()))

        st_k = st_r1
        rk_ge: list[float] = []
        rk_gq: list[float] = []
        rk_us: list[float] = []
        rk_an: list[float] = []
        if k_iters <= 1:
            rk_ge, rk_gq, rk_us, rk_an = list(r1_ge), list(r1_gq), list(r1_us), list(r1_an)
        elif self.cfg.persistent_memory:
            for _ in range(max(0, k_iters - 2)):
                st_k = self._run_read_only_iter(st_k, x0, caches_r1)
            for idx_b, (blk, cache) in enumerate(zip(self.blocks, caches_r1, strict=True)):
                assert isinstance(blk, BWVMFCRPBlock)
                x_in = blk._sphere_to_model(st_k).to(blk.mem.w_q.weight.dtype)
                g_bth, a_null = blk.mem.inspect_gates_and_null(x_in, cache)
                rk_ge.append(float(g_bth[:, :n_edge_tokens, :].mean().item()))
                rk_gq.append(float(g_bth[:, n_edge_tokens:, :].mean().item()))
                rk_us.append(r1_us[idx_b])
                rk_an.append(a_null)
                st_k = blk.forward_read_only(st_k, cache, x0=x0)
        else:
            for _ in range(max(0, k_iters - 2)):
                st_k = self._iter_blocks(st_k, x0, self.dt_step)
            for blk in self.blocks:
                assert isinstance(blk, BWVMFCRPBlock)
                x_in = blk._sphere_to_model(st_k).to(blk.mem.w_q.weight.dtype)
                st_k, nxt, cache = blk.forward_with_cache(st_k, x0=x0)
                g_bth, a_null = blk.mem.inspect_gates_and_null(x_in, cache)
                rk_ge.append(float(g_bth[:, :n_edge_tokens, :].mean().item()))
                rk_gq.append(float(g_bth[:, n_edge_tokens:, :].mean().item()))
                rk_us.append(float((nxt.counts > 0.1).float().sum(dim=-1).mean().item()))
                rk_an.append(a_null)

        n = float(len(self.blocks))
        all_bn = torch.cat(b_null_vals, dim=0)
        r1_ge_m = sum(r1_ge) / n
        r1_gq_m = sum(r1_gq) / n
        r1_us_m = sum(r1_us) / n
        return {
            "mean_g_edge": r1_ge_m,
            "mean_g_query": r1_gq_m,
            "mean_used_slots": r1_us_m,
            "r1_g_edge": r1_ge_m,
            "r1_g_query": r1_gq_m,
            "r1_used_slots": r1_us_m,
            "r1_a_null": sum(r1_an) / n,
            "rk_g_edge": sum(rk_ge) / n,
            "rk_g_query": sum(rk_gq) / n,
            "rk_used_slots": sum(rk_us) / n,
            "rk_a_null": sum(rk_an) / n,
            "tau_mean": sum(taus) / n,
            "b_null_mean": sum(b_nulls) / n,
            "b_null_min": float(all_bn.min().item()),
            "b_null_max": float(all_bn.max().item()),
            "lam_0_mean": (sum(lam0s) / float(len(lam0s))) if lam0s else 0.0,
        }
