r"""Architecture unifiée homogène D4 (v2A — PathSig Chen-2 + Kalman-RLS Top-k Flash-Cholesky-Woodbury).

Implémente les équations maîtresses dans UNE SEULE classe homogène `D4Model` :
  - `D4Block` bloc-triangulaire strict `rel -> sem` (`W_{sem->rel} == 0`),
  - trame canonique dynamique `Sym(256)` $M_t$ vectorisée sans boucle Python ni matérialisation `[B,T,d,256]`,
  - voie dense : liaison bilinéaire causale + Householder Gated Delta-Rule via Flash-WY `C=64` en `fp32`,
  - voie épisodique Top-k (Jalon A, 100 % `Sym(256)`-équivariante) :
      * clés continues multi-échelles par **signature de chemin de Chen d'ordre 2** (`pathsig_chen2_chunk`),
        invariantes par insertion de délimiteurs et dilatation temporelle (`"lise="` <-> `"lise?="`),
      * mémoire associative **Kalman-RLS par banques Top-k** (alignement causal 1-pas `k_{t-1} -> v_t`),
        calculée exactement en parallèle par blocs via **Flash-Cholesky-Woodbury** (`kalman_rls_chunk_cholesky`),
        avec gel exact des banques inactives ($\omega_{t,e}=0 \implies \gamma_{t,e}=1, \beta_{t,e}=0$),
        calibration automatique par variance prédictive $v_t^{\text{kal}} = q_t^\top P_{t-1} q_t$,
        et réécriture locale sans oublier les clés intactes orthogonales (`B7`),
  - mélange bayésien en ligne Fixed-Share canonique ($\varepsilon = 1/64$, `Kraft = 1` exact),
  - têtes `VoI` boîte noire et abstention `P6` sur $\xi_t \in \mathbb{R}^6$ `Sym(256)`-invariant
    incluant la variance épistémique analytique $\log(1 + v_t^{\text{kal}})$.

Vérifie les 9 portes bloquantes `N0` :
  - N0-1 : Équivalence exacte Flash-WY vs récurrent (avant + gradients < 1e-4).
  - N0-2 : Invariance de jauge `Sym(256)` exacte sur `p_mem` après 100 pas avec $E_{lex} \neq 0$,
           et fuite gradient `||d h_rel / d E_lex||_inf == 0.0` (étanchéité bloc-triangulaire).
  - N0-3 : Stabilité Householder `bf16/fp32` sur stress-test quasi-colinéaire ($\beta = 1.99$, `C=64`).
  - N0-4 : Conservation `Kraft = 1` (< 1e-6) et causalité stricte (`0.0` fuite future).
  - N0-5 : État inférence $O(1)$ constant en $T$ (`Δstate_bytes == 0` entre `T=128` et `T=1024`).
  - N0-6 : Parité streaming exacte (`[A] + [B] + [C]` vs `[A + B + C]` : écart `< 1e-4`).
  - N0-7 : Gel exact des banques épisodiques inactives (`omega == 0 => ΔW == 0.0 et ΔP == 0.0`).
  - N0-8 : Parité exacte Flash-Cholesky-Woodbury vs Joseph-Woodbury (fp64 `< 1e-10`, fp32 `< 5e-3`, SPD $\lambda_{\min}(P) > 0$, zéro NaN sur banques gelées).
  - N0-9 : Réécriture locale Kalman-RLS (`gamma < 1`) sans oubli d'une clé intacte orthogonale (`Δintact < 1e-6`).

Exécution :
    uv run --project oracle python -u oracle/d4_unified.py --n0-only
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle.model_hbcto_ptw import BYTE_VOCAB, RESULTS_DIR

OUTPUT = RESULTS_DIR / "d4_unified_n0.json"
EPS = 1e-8
FIXED_SHARE_EPS = 1.0 / 64.0


@dataclass(frozen=True)
class D4Config:
    """Configuration multi-échelle D4 (`E0`, `E1`, `E2`, `E3`, `D4-537M`) paramétrée uniformément."""

    d_model: int = 32
    n_layers: int = 2
    h_rel: int = 2
    h_sem: int = 2
    d_head: int = 8
    d_ff_rel: int = 32
    d_ff_sem: int = 32
    n_ep_banks: int = 16
    ep_top_k: int = 4
    ep_layers: tuple[int, ...] = (1,)
    ep_sig_scales: int = 2
    ep_rls_lam: float = 1e-2
    w_conv: int = 4
    chunk_size: int = 64

    @property
    def d_rel(self) -> int:
        return self.h_rel * self.d_head

    @property
    def d_sem(self) -> int:
        return self.h_sem * self.d_head

    @property
    def d_ep_key(self) -> int:
        return self.ep_sig_scales * self.d_head

    @classmethod
    def e1(cls, *, use_episodic: bool = True, chunk_size: int = 32) -> D4Config:
        """Configuration E1 (~106k params), iso-paramètres face à MS-GDN / RoPE (~118k) sur les bancs CPU."""
        return cls(
            d_model=64,
            n_layers=2,
            h_rel=2,
            h_sem=2,
            d_head=16,
            d_ff_rel=64,
            d_ff_sem=64,
            n_ep_banks=16 if use_episodic else 0,
            ep_top_k=4,
            ep_layers=(1,) if use_episodic else (),
            ep_sig_scales=2,
            ep_rls_lam=1e-2,
            w_conv=4,
            chunk_size=chunk_size,
        )


@dataclass(frozen=True)
class FrameState:
    """État causal O(1) de la trame dynamique `Sym(256)` $M_t$ et des statistiques d'entrée."""

    kappa: Tensor  # [B, 256] long dans [0..256]
    counts: Tensor  # [B, 256] long
    last_t: Tensor  # [B, 256] long (-1 si jamais vu)
    n_seen: Tensor  # [B] long
    tail_bytes: Tensor  # [B, 8] long (-1 avant t=0)
    t_offset: int

    def nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.kappa, self.counts, self.last_t, self.n_seen, self.tail_bytes)
        )

    def expand_batch(self, bsz: int) -> FrameState:
        return FrameState(
            kappa=self.kappa.expand(bsz, -1).contiguous(),
            counts=self.counts.expand(bsz, -1).contiguous(),
            last_t=self.last_t.expand(bsz, -1).contiguous(),
            n_seen=self.n_seen.expand(bsz).contiguous(),
            tail_bytes=self.tail_bytes.expand(bsz, -1).contiguous(),
            t_offset=self.t_offset,
        )


@dataclass(frozen=True)
class EpisodicKalmanState:
    """État récurrent O(1) de la mémoire épisodique PathSig Chen-2 + Kalman-RLS Top-k."""

    z_last: Tensor  # [B, M, d_h] fp32
    sig_last: Tensor  # [B, M, d_h] fp32
    prev_k: Tensor  # [B, d_k] fp32
    p_ep: Tensor  # [B, E, d_k, d_k] fp32 (covariance SPD)
    w_ep: Tensor  # [B, E, d_k, d_h] fp32 (poids RLS)

    def nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.z_last, self.sig_last, self.prev_k, self.p_ep, self.w_ep)
        )

    def expand_batch(self, bsz: int) -> EpisodicKalmanState:
        return EpisodicKalmanState(
            z_last=self.z_last.expand(bsz, -1, -1).contiguous(),
            sig_last=self.sig_last.expand(bsz, -1, -1).contiguous(),
            prev_k=self.prev_k.expand(bsz, -1).contiguous(),
            p_ep=self.p_ep.expand(bsz, -1, -1, -1).contiguous(),
            w_ep=self.w_ep.expand(bsz, -1, -1, -1).contiguous(),
        )


@dataclass(frozen=True)
class D4BlockState:
    """État récurrent O(1) complet d'un bloc `D4Block` (dense + tampons + Kalman-RLS épisodique)."""

    s_dense: Tensor  # [B, H, d_h, d_h] fp32
    q_buf: Tensor  # [B, H, W-1, d_h] fp32
    k_buf: Tensor  # [B, H, W-1, d_h] fp32
    ep: EpisodicKalmanState | None

    def nbytes(self) -> int:
        total = (
            self.s_dense.numel() * self.s_dense.element_size()
            + self.q_buf.numel() * self.q_buf.element_size()
            + self.k_buf.numel() * self.k_buf.element_size()
        )
        if self.ep is not None:
            total += self.ep.nbytes()
        return total

    def expand_batch(self, bsz: int) -> D4BlockState:
        return D4BlockState(
            s_dense=self.s_dense.expand(bsz, -1, -1, -1).contiguous(),
            q_buf=self.q_buf.expand(bsz, -1, -1, -1).contiguous(),
            k_buf=self.k_buf.expand(bsz, -1, -1, -1).contiguous(),
            ep=None if self.ep is None else self.ep.expand_batch(bsz),
        )


@dataclass(frozen=True)
class D4State:
    """État causal O(1) complet de `D4Model` permettant un streaming bit-à-bit exact."""

    frame: FrameState
    blocks: tuple[D4BlockState, ...]
    w_sem: Tensor  # [B] fp32
    w_mem: Tensor  # [B] fp32
    last_p_sem: Tensor | None  # [B, 256] fp32
    last_p_mem: Tensor | None  # [B, 256] fp32

    def nbytes(self) -> int:
        total = (
            self.frame.nbytes()
            + sum(b.nbytes() for b in self.blocks)
            + self.w_sem.numel() * self.w_sem.element_size()
            + self.w_mem.numel() * self.w_mem.element_size()
        )
        if self.last_p_sem is not None:
            total += self.last_p_sem.numel() * self.last_p_sem.element_size()
        if self.last_p_mem is not None:
            total += self.last_p_mem.numel() * self.last_p_mem.element_size()
        return total

    def expand_batch(self, bsz: int) -> D4State:
        """Duplique un état `B=1` sur un lot de taille `bsz`."""
        return D4State(
            frame=self.frame.expand_batch(bsz),
            blocks=tuple(b.expand_batch(bsz) for b in self.blocks),
            w_sem=self.w_sem.expand(bsz).contiguous(),
            w_mem=self.w_mem.expand(bsz).contiguous(),
            last_p_sem=None
            if self.last_p_sem is None
            else self.last_p_sem.expand(bsz, -1).contiguous(),
            last_p_mem=None
            if self.last_p_mem is None
            else self.last_p_mem.expand(bsz, -1).contiguous(),
        )

    @classmethod
    def concat(cls, states: list[D4State]) -> D4State:
        """Regroupe une liste d'états `B=1` (longueurs potentiellement différentes) en un état batché."""
        t_max = max(s.frame.t_offset for s in states)
        aligned_last_t = [
            torch.where(
                s.frame.last_t >= 0,
                s.frame.last_t + (t_max - s.frame.t_offset),
                s.frame.last_t,
            )
            for s in states
        ]
        frame = FrameState(
            kappa=torch.cat([s.frame.kappa for s in states], dim=0),
            counts=torch.cat([s.frame.counts for s in states], dim=0),
            last_t=torch.cat(aligned_last_t, dim=0),
            n_seen=torch.cat([s.frame.n_seen for s in states], dim=0),
            tail_bytes=torch.cat([s.frame.tail_bytes for s in states], dim=0),
            t_offset=t_max,
        )
        blocks: list[D4BlockState] = []
        for idx in range(len(states[0].blocks)):
            has_ep = states[0].blocks[idx].ep is not None
            ep_cat: EpisodicKalmanState | None = None
            if has_ep:
                eps = [s.blocks[idx].ep for s in states]
                assert all(e is not None for e in eps)
                ep_cat = EpisodicKalmanState(
                    z_last=torch.cat([e.z_last for e in eps if e is not None], dim=0),
                    sig_last=torch.cat([e.sig_last for e in eps if e is not None], dim=0),
                    prev_k=torch.cat([e.prev_k for e in eps if e is not None], dim=0),
                    p_ep=torch.cat([e.p_ep for e in eps if e is not None], dim=0),
                    w_ep=torch.cat([e.w_ep for e in eps if e is not None], dim=0),
                )
            blocks.append(
                D4BlockState(
                    s_dense=torch.cat([s.blocks[idx].s_dense for s in states], dim=0),
                    q_buf=torch.cat([s.blocks[idx].q_buf for s in states], dim=0),
                    k_buf=torch.cat([s.blocks[idx].k_buf for s in states], dim=0),
                    ep=ep_cat,
                )
            )
        p_sems = [s.last_p_sem for s in states]
        p_mems = [s.last_p_mem for s in states]
        return cls(
            frame=frame,
            blocks=tuple(blocks),
            w_sem=torch.cat([s.w_sem for s in states], dim=0),
            w_mem=torch.cat([s.w_mem for s in states], dim=0),
            last_p_sem=None
            if any(p is None for p in p_sems)
            else torch.cat([p for p in p_sems if p is not None], dim=0),
            last_p_mem=None
            if any(p is None for p in p_mems)
            else torch.cat([p for p in p_mems if p is not None], dim=0),
        )


def _l2_norm_fp32(x: Tensor, eps: float = 1e-8) -> Tensor:
    """Normalisation L2 strictement en fp32 (contrat mixte Tour 64/65)."""
    xf = x.float()
    normed: Tensor = xf / xf.norm(dim=-1, keepdim=True).clamp_min(eps)
    return normed


def delta_rule_recurrent(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gamma: Tensor,
    beta: Tensor,
    s0: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Récurrence exacte Householder Gated Delta-Rule en fp32 :
    S_t = gamma_t (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T,   o_t = q_t^T S_{t-1}.
    """
    bsz, n_h, seq_len, d = q.shape
    qf, kf, vf = q.float(), k.float(), v.float()
    gf, bf = gamma.float(), beta.float()
    state = qf.new_zeros(bsz, n_h, d, d) if s0 is None else s0.float().clone()
    outs: list[Tensor] = []
    for t in range(seq_len):
        qt = qf[:, :, t, :]
        kt = kf[:, :, t, :]
        vt = vf[:, :, t, :]
        gt = gf[:, :, t].unsqueeze(-1).unsqueeze(-1)
        bt = bf[:, :, t].unsqueeze(-1).unsqueeze(-1)
        ot = torch.einsum("bhd,bhde->bhe", qt, state)
        outs.append(ot)
        ks = torch.einsum("bhd,bhde->bhe", kt, state)
        state = gt * (state - bt * torch.einsum("bhd,bhe->bhde", kt, ks)) + bt * torch.einsum(
            "bhd,bhe->bhde", kt, vt
        )
    return torch.stack(outs, dim=2), state


def delta_rule_chunk_wy(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gamma: Tensor,
    beta: Tensor,
    s0: Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[Tensor, Tensor]:
    """Scan parallèle par blocs Flash-WY en fp32 (parité exacte avec `delta_rule_recurrent`)."""
    bsz, n_h, seq_len, d = q.shape
    qf, kf, vf = q.float(), k.float(), v.float()
    gf = gamma.float().clamp_min(1e-6)
    bf = beta.float()
    state = qf.new_zeros(bsz, n_h, d, d) if s0 is None else s0.float().clone()
    outs: list[Tensor] = []

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        c_len = end - start
        qc = qf[:, :, start:end, :]
        kc = kf[:, :, start:end, :]
        vc = vf[:, :, start:end, :]
        gc = gf[:, :, start:end]
        bc = bf[:, :, start:end]

        log_g = gc.log()
        log_g_cum = torch.cumsum(log_g, dim=-1)
        g_cum = log_g_cum.exp()
        g_prev = torch.cat((g_cum.new_ones(bsz, n_h, 1), g_cum[:, :, :-1]), dim=-1)

        kk = torch.matmul(kc, kc.transpose(-1, -2))
        mask_strict = torch.tril(
            torch.ones(c_len, c_len, device=qf.device, dtype=torch.bool), diagonal=-1
        )
        lower_mat = (bc.unsqueeze(-1) * kk).masked_fill(~mask_strict, 0.0)
        tri = torch.eye(c_len, device=qf.device, dtype=torch.float32) + lower_mat

        w_scaled = (bc / g_cum).unsqueeze(-1) * vc
        k_s0 = torch.matmul(kc, state)
        rhs = w_scaled - bc.unsqueeze(-1) * k_s0

        u_mat = torch.linalg.solve_triangular(tri, rhs, upper=False, unitriangular=True)

        qk = torch.matmul(qc, kc.transpose(-1, -2)).masked_fill(~mask_strict, 0.0)
        o_scaled = torch.matmul(qc, state) + torch.matmul(qk, u_mat)
        outs.append(g_prev.unsqueeze(-1) * o_scaled)

        g_last = g_cum[:, :, -1].unsqueeze(-1).unsqueeze(-1)
        state = g_last * (state + torch.matmul(kc.transpose(-1, -2), u_mat))

    return torch.cat(outs, dim=2), state


def pathsig_chen2_chunk(
    x_sig: Tensor,
    rho: Tensor,
    p1: Tensor,
    p2: Tensor,
    p3: Tensor,
    p4: Tensor,
    alpha: Tensor,
    *,
    z_prev: Tensor | None = None,
    sig_prev: Tensor | None = None,
    chunk_size: int = 32,
) -> tuple[Tensor, Tensor, Tensor]:
    """Signature de chemin de Chen d'ordre 2 multi-échelles par blocs (O(T*C), état O(1)).

    Calcule exactement en `fp32` pour chaque échelle $m \in \{0..M-1\}$ :
        z_t = rho_m z_{t-1} + (1 - rho_m) x_t
        sig_t = rho_m sig_{t-1} + (1 - rho_m) ((z_{t-1} P1_m) * (x_t P2_m))
        k_{t,m} = a_{m,0} (x_t P4_m) + a_{m,1} (z_t P3_m) + a_{m,2} sig_t
    Retourne `(k_seq [B, T, M*d_h] normalisé L2, z_last [B, M, d_h], sig_last [B, M, d_h])`.
    """
    bsz, seq_len, d_h = x_sig.shape
    n_scales = rho.shape[0]
    xf = x_sig.float()
    rf = rho.float()  # [M]
    p1f, p2f, p3f, p4f = p1.float(), p2.float(), p3.float(), p4.float()
    af = alpha.float()  # [M, 3]

    z_st = xf.new_zeros(bsz, n_scales, d_h) if z_prev is None else z_prev.float()
    sig_st = xf.new_zeros(bsz, n_scales, d_h) if sig_prev is None else sig_prev.float()

    chunks_out: list[Tensor] = []
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        c_len = end - start
        xc = xf[:, start:end, :]  # [B, C, d_h]
        idx = torch.arange(c_len, device=xf.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # [C, C]
        mask_le = diff >= 0
        # Filtre IIR 1-pôle exact [M, C, C] et décroissance de l'état initial [M, C]
        pow_diff = rf.view(n_scales, 1, 1) ** diff.clamp_min(0).float().unsqueeze(0)
        w_iir = torch.where(
            mask_le.unsqueeze(0),
            (1.0 - rf).view(n_scales, 1, 1) * pow_diff,
            torch.zeros_like(pow_diff),
        )  # [M, C, C]
        r_pow = rf.view(n_scales, 1) ** (idx.float() + 1.0).unsqueeze(0)  # [M, C]

        xc_m = xc.unsqueeze(1).expand(-1, n_scales, -1, -1)  # [B, M, C, d_h]
        z_c = r_pow.view(1, n_scales, c_len, 1) * z_st.unsqueeze(2) + torch.matmul(w_iir, xc_m)
        z_prev_seq = torch.cat((z_st.unsqueeze(2), z_c[:, :, :-1, :]), dim=2)  # [B, M, C, d_h]

        u1 = torch.einsum("bmcd,mde->bmce", z_prev_seq, p1f)
        u2 = torch.einsum("bmcd,mde->bmce", xc_m, p2f)
        u_int = u1 * u2
        sig_c = r_pow.view(1, n_scales, c_len, 1) * sig_st.unsqueeze(2) + torch.matmul(
            w_iir, u_int
        )

        term0 = af[:, 0].view(1, n_scales, 1, 1) * torch.einsum("bmcd,mde->bmce", xc_m, p4f)
        term1 = af[:, 1].view(1, n_scales, 1, 1) * torch.einsum("bmcd,mde->bmce", z_c, p3f)
        term2 = af[:, 2].view(1, n_scales, 1, 1) * sig_c
        k_c = (term0 + term1 + term2).transpose(1, 2).reshape(bsz, c_len, n_scales * d_h)
        chunks_out.append(k_c)

        z_st = z_c[:, :, -1, :]
        sig_st = sig_c[:, :, -1, :]

    k_seq = _l2_norm_fp32(torch.cat(chunks_out, dim=1))
    return k_seq, z_st.detach(), sig_st.detach()


def kalman_rls_recurrent_joseph(
    q: Tensor,
    k_write: Tensor,
    v: Tensor,
    gamma: Tensor,
    beta: Tensor,
    *,
    lam: float = 1e-2,
    p0: Tensor | None = None,
    w0: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Récurrence exacte Kalman-RLS en forme de Joseph-Woodbury (sans singularité à `beta=0`).

    Alignement causal 1-pas : écrit `(k_write[t], v[t])` (avec `k_write[t] = k_{t-1}`) PUIS lit `q[t]`.
    Garantit `ΔW == 0` et `ΔP == 0` dès que `beta == 0` et `gamma == 1`, et préserve SPD exact.
    Formes : q, k_write [B, E, T, d_k], v [B, E, T, d_h], gamma, beta [B, E, T].
    """
    bsz, n_e, seq_len, d_k = q.shape
    d_h = v.shape[-1]
    dtype = q.dtype
    eye = torch.eye(d_k, device=q.device, dtype=dtype)
    p_mat = (
        (1.0 / lam) * eye.expand(bsz, n_e, d_k, d_k).clone()
        if p0 is None
        else p0.to(dtype=dtype).clone()
    )
    w_mat = (
        q.new_zeros(bsz, n_e, d_k, d_h, dtype=dtype) if w0 is None else w0.to(dtype=dtype).clone()
    )
    outs: list[Tensor] = []
    vars_out: list[Tensor] = []

    for t in range(seq_len):
        qt = q[:, :, t]
        kt = k_write[:, :, t]
        vt = v[:, :, t]
        gt = gamma[:, :, t].clamp_min(1e-6)
        bt = beta[:, :, t].clamp_min(0.0)

        # 1. Mise à jour exacte Joseph-Woodbury de la transition causale (k_{t-1}, v_t)
        u = torch.einsum("bedf,bef->bed", p_mat, kt)
        s = (kt * u).sum(dim=-1)
        denom = gt + bt * s
        alpha = bt / denom
        gain = alpha.unsqueeze(-1) * u
        err = vt - torch.einsum("bed,bedh->beh", kt, w_mat)
        w_mat = w_mat + torch.einsum("bed,beh->bedh", gain, err)

        i_gk = eye - torch.einsum("bed,bef->bedf", gain, kt)
        j_coeff = (gt * alpha / denom).unsqueeze(-1).unsqueeze(-1)
        p_new = (
            torch.matmul(torch.matmul(i_gk, p_mat), i_gk.transpose(-1, -2))
            + j_coeff * torch.einsum("bed,bef->bedf", u, u)
        ) / gt.unsqueeze(-1).unsqueeze(-1)
        p_mat = 0.5 * (p_new + p_new.transpose(-1, -2))

        # 2. Lecture causale (prédiction de x_{t+1} depuis contexte x_{<=t})
        ot = torch.einsum("bed,bedh->beh", qt, w_mat)
        pqt = torch.einsum("bedf,bef->bed", p_mat, qt)
        vt_kal = (qt * pqt).sum(dim=-1)
        outs.append(ot)
        vars_out.append(vt_kal)

    return torch.stack(outs, dim=2), torch.stack(vars_out, dim=2), p_mat, w_mat


def kalman_rls_chunk_cholesky(
    q: Tensor,
    k_write: Tensor,
    v: Tensor,
    gamma: Tensor,
    beta: Tensor,
    *,
    lam: float = 1e-2,
    p0: Tensor | None = None,
    w0: Tensor | None = None,
    chunk_size: int = 32,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Scan parallèle exact par blocs Flash-Cholesky-Woodbury (parité exacte avec Joseph-Woodbury).

    Une seule factorisation Cholesky `C x C` (valeurs propres >= 1 inconditionnellement) et un
    seul `solve_triangular` par bloc ; gradient 100 % lisse et sans NaN sur les banques gelées (`beta == 0`).
    """
    bsz, n_e, seq_len, d_k = q.shape
    d_h = v.shape[-1]
    dtype = q.dtype
    eye_d = torch.eye(d_k, device=q.device, dtype=dtype)
    p_mat = (
        (1.0 / lam) * eye_d.expand(bsz, n_e, d_k, d_k).clone()
        if p0 is None
        else p0.to(dtype=dtype).clone()
    )
    w_mat = (
        q.new_zeros(bsz, n_e, d_k, d_h, dtype=dtype) if w0 is None else w0.to(dtype=dtype).clone()
    )
    outs: list[Tensor] = []
    vars_out: list[Tensor] = []

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        c_len = end - start
        qc = q[:, :, start:end]
        kc = k_write[:, :, start:end]
        vc = v[:, :, start:end]
        gc = gamma[:, :, start:end].clamp_min(1e-6)
        bc = beta[:, :, start:end].clamp_min(0.0)

        g_cum = torch.cumsum(gc.log(), dim=-1).exp()  # [B, E, C]
        pos = bc > 0.0
        safe_ratio = torch.where(pos, bc / g_cum, torch.ones_like(bc))
        scale = torch.where(pos, torch.sqrt(safe_ratio), torch.zeros_like(bc))
        kt = scale.unsqueeze(-1) * kc  # [B, E, C, d_k]
        vt = scale.unsqueeze(-1) * vc  # [B, E, C, d_h]

        kt_p = torch.matmul(kt, p_mat)  # [B, E, C, d_k]
        gram = torch.matmul(kt_p, kt.transpose(-1, -2))  # [B, E, C, C]
        m_mat = torch.eye(c_len, device=q.device, dtype=dtype) + 0.5 * (
            gram + gram.transpose(-1, -2)
        )
        l_chol = torch.linalg.cholesky(m_mat)  # [B, E, C, C], diag >= 1

        innov = vt - torch.matmul(kt, w_mat)  # [B, E, C, d_h]
        rhs = torch.cat((kt_p, innov), dim=-1)  # [B, E, C, d_k + d_h]
        z_sol = torch.linalg.solve_triangular(l_chol, rhs, upper=False)
        z_k = z_sol[..., :d_k]
        z_e = z_sol[..., d_k:]

        # diagonal=0 inclut j <= t : écriture causale (k_{j-1}, v_j) AVANT lecture de q_t
        mask_le = torch.tril(
            torch.ones(c_len, c_len, device=q.device, dtype=torch.bool), diagonal=0
        )
        q_zk = torch.matmul(qc, z_k.transpose(-1, -2)).masked_fill(~mask_le, 0.0)
        o_c = torch.matmul(qc, w_mat) + torch.matmul(q_zk, z_e)
        qpq0 = (qc * torch.matmul(qc, p_mat)).sum(dim=-1)
        v_c = (qpq0 - (q_zk * q_zk).sum(dim=-1)).clamp_min(0.0) / g_cum
        outs.append(o_c)
        vars_out.append(v_c)

        w_mat = w_mat + torch.matmul(z_k.transpose(-1, -2), z_e)
        g_last = g_cum[:, :, -1].unsqueeze(-1).unsqueeze(-1)
        p_new = (p_mat - torch.matmul(z_k.transpose(-1, -2), z_k)) / g_last
        p_mat = 0.5 * (p_new + p_new.transpose(-1, -2))

    return torch.cat(outs, dim=2), torch.cat(vars_out, dim=2), p_mat, w_mat


class BlockTriangularLinear(nn.Module):
    """Projection bloc-triangulaire inférieure stricte `rel -> sem` (`W_{sem->rel} == 0`)."""

    def __init__(
        self, in_rel: int, in_sem: int, out_rel: int, out_sem: int, bias: bool = False
    ) -> None:
        super().__init__()
        self.w_rr = nn.Linear(in_rel, out_rel, bias=bias)
        self.w_rs = nn.Linear(in_rel, out_sem, bias=bias)
        self.w_ss = nn.Linear(in_sem, out_sem, bias=bias)

    def forward(self, h_rel: Tensor, h_sem: Tensor) -> tuple[Tensor, Tensor]:
        y_rel = self.w_rr(h_rel)
        y_sem = self.w_rs(h_rel) + self.w_ss(h_sem)
        return y_rel, y_sem


class D4Block(nn.Module):
    """Bloc homogène D4-v2A : bloc-triangulaire `rel -> sem`, Flash-WY dense + PathSig/Kalman-RLS Top-k."""

    def __init__(self, cfg: D4Config, *, is_episodic: bool) -> None:
        super().__init__()
        self.cfg = cfg
        self.is_episodic = is_episodic and cfg.n_ep_banks > 0
        d_r, d_s = cfg.d_rel, cfg.d_sem
        n_h = cfg.h_rel + cfg.h_sem
        self.norm1_rel = nn.RMSNorm(d_r)
        self.norm1_sem = nn.RMSNorm(d_s)

        # Projections Q, K, V, O strictement bloc-triangulaires (zéro fuite sem -> rel).
        self.q_proj = BlockTriangularLinear(d_r, d_s, d_r, d_s)
        self.k_proj = BlockTriangularLinear(d_r, d_s, d_r, d_s)
        self.v_proj = BlockTriangularLinear(d_r, d_s, d_r, d_s)
        self.o_proj = BlockTriangularLinear(d_r, d_s, d_r, d_s)

        # Portes gamma (oubli appris) et beta (écriture Householder) bloc-triangulaires.
        self.gamma_proj = BlockTriangularLinear(d_r, d_s, cfg.h_rel, cfg.h_sem, bias=True)
        self.beta_proj = BlockTriangularLinear(d_r, d_s, cfg.h_rel, cfg.h_sem, bias=True)
        nn.init.constant_(self.gamma_proj.w_rr.bias, 4.0)
        nn.init.constant_(self.gamma_proj.w_ss.bias, 4.0)
        nn.init.constant_(self.beta_proj.w_rr.bias, -1.0)
        nn.init.constant_(self.beta_proj.w_ss.bias, -1.0)

        # Liaison bilinéaire Hadamard causale sur fenêtre W=4 pour voie dense.
        lag_init = torch.randn(cfg.w_conv, n_h, cfg.d_head, cfg.d_head) / math.sqrt(
            float(cfg.d_head)
        )
        self.k_lag = nn.Parameter(lag_init.clone())
        self.q_lag = nn.Parameter(lag_init.clone())

        # FFN SwiGLU bloc-triangulaire strict.
        self.norm2_rel = nn.RMSNorm(d_r)
        self.norm2_sem = nn.RMSNorm(d_s)
        self.ff_up = BlockTriangularLinear(d_r, d_s, cfg.d_ff_rel, cfg.d_ff_sem)
        self.ff_gate = BlockTriangularLinear(d_r, d_s, cfg.d_ff_rel, cfg.d_ff_sem)
        self.ff_down = BlockTriangularLinear(cfg.d_ff_rel, cfg.d_ff_sem, d_r, d_s)

        # Voie épisodique PathSig Chen-2 + Kalman-RLS Top-k (100 % sur rel -> Sym(256) exact).
        self.ep_logit_rho: nn.Parameter | None = None
        self.ep_p1: nn.Parameter | None = None
        self.ep_p2: nn.Parameter | None = None
        self.ep_p3: nn.Parameter | None = None
        self.ep_p4: nn.Parameter | None = None
        self.ep_sig_alpha: nn.Parameter | None = None
        self.ep_x_delta: nn.Linear | None = None
        self.ep_v_delta: nn.Linear | None = None
        self.ep_q_delta: nn.Linear | None = None
        self.ep_bank_keys: nn.Parameter | None = None
        self.ep_router_scale: nn.Parameter | None = None
        self.ep_gamma_proj: nn.Linear | None = None
        self.ep_beta_proj: nn.Linear | None = None
        self.ep_var_scale: nn.Parameter | None = None
        self.ep_out_proj: nn.Linear | None = None

        if self.is_episodic:
            m_sc = cfg.ep_sig_scales
            d_h = cfg.d_head
            d_k = cfg.d_ep_key
            # Échelles géométriques de départ dans (0.1, 0.95) : ex. [0.45, 0.75]
            rho_init = torch.linspace(0.45, 0.75, m_sc) if m_sc > 1 else torch.tensor([0.60])
            norm_rho = ((rho_init - 0.10) / 0.85).clamp(1e-3, 1.0 - 1e-3)
            self.ep_logit_rho = nn.Parameter(torch.logit(norm_rho))

            def _orth_stack() -> nn.Parameter:
                mats = [torch.linalg.qr(torch.randn(d_h, d_h))[0] for _ in range(m_sc)]
                return nn.Parameter(torch.stack(mats, dim=0))

            self.ep_p1 = _orth_stack()
            self.ep_p2 = _orth_stack()
            self.ep_p3 = _orth_stack()
            self.ep_p4 = _orth_stack()
            self.ep_sig_alpha = nn.Parameter(
                torch.tensor([0.15, 0.35, 1.0], dtype=torch.float32).repeat(m_sc, 1)
            )
            # Résiduels zero-init : au pas 0, x_sig = u_seq, v = u_seq, q = k (rappel immédiat sans famine)
            self.ep_x_delta = nn.Linear(d_r, d_h, bias=False)
            self.ep_v_delta = nn.Linear(d_r, d_h, bias=False)
            self.ep_q_delta = nn.Linear(d_k, d_k, bias=False)
            nn.init.zeros_(self.ep_x_delta.weight)
            nn.init.zeros_(self.ep_v_delta.weight)
            nn.init.zeros_(self.ep_q_delta.weight)

            self.ep_bank_keys = nn.Parameter(
                _l2_norm_fp32(torch.randn(cfg.n_ep_banks, d_k))
            )
            self.ep_router_scale = nn.Parameter(torch.tensor(4.0))
            self.ep_gamma_proj = nn.Linear(d_r, 1, bias=True)
            self.ep_beta_proj = nn.Linear(d_r, 1, bias=True)
            nn.init.constant_(self.ep_gamma_proj.bias, 4.0)  # gamma ~ 0.997 au départ
            nn.init.constant_(self.ep_beta_proj.bias, 0.0)  # beta ~ 1.0 au départ
            # Calibration variance prédictive Kalman : c_kal = 1 / (1 + softplus(var_scale) * v_kal)
            self.ep_var_scale = nn.Parameter(torch.tensor(-2.5))  # softplus(-2.5) ~ 0.079
            self.ep_out_proj = nn.Linear(d_h, d_r, bias=False)
            nn.init.normal_(self.ep_out_proj.weight, std=0.02)

    def _bilinear_bind(
        self,
        seq: Tensor,
        lag_w: Tensor,
        prev_buf: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Liaison bilinéaire causale sur fenêtre `w_conv` en fp32 avec tampon de streaming exact."""
        bsz, n_h, seq_len, d_h = seq.shape
        w = self.cfg.w_conv
        sf = seq.float()
        if w <= 1:
            proj0 = torch.einsum("bhtd,hde->bhte", sf, lag_w[0].float())
            return _l2_norm_fp32(proj0), sf.new_zeros(bsz, n_h, 0, d_h)

        prefix = sf.new_zeros(bsz, n_h, w - 1, d_h) if prev_buf is None else prev_buf.float()
        ext = torch.cat((prefix, sf), dim=2)
        next_buf = ext[:, :, -(w - 1) :, :].detach()

        lags: list[Tensor] = []
        for j in range(w):
            sl = ext[:, :, w - 1 - j : w - 1 - j + seq_len, :]
            proj = torch.einsum("bhtd,hde->bhte", sl, lag_w[j].float())
            lags.append(proj)
        acc = lags[0]
        for i in range(w):
            for j in range(i + 1, w):
                acc = acc + lags[i] * lags[j]
        return _l2_norm_fp32(acc), next_buf

    def _route_topk(self, vec: Tensor, bank_keys: Tensor, scale: Tensor) -> Tensor:
        """Routage Top-k strictement sur vecteur clé/requête `Sym(256)`-invariant."""
        r_logits = torch.matmul(vec, bank_keys.T) * scale.clamp(0.5, 16.0)
        k_sel = min(self.cfg.ep_top_k, self.cfg.n_ep_banks)
        top_v, top_i = torch.topk(r_logits, k=k_sel, dim=-1)
        top_w = F.softmax(top_v, dim=-1)
        return torch.zeros_like(r_logits).scatter_(-1, top_i, top_w)

    def forward(
        self,
        h_rel: Tensor,
        h_sem: Tensor,
        u_seq: Tensor,
        state: D4BlockState | None = None,
        *,
        use_chunk_wy: bool = True,
    ) -> tuple[Tensor, Tensor, D4BlockState, Tensor | None, Tensor | None]:
        bsz, seq_len, _ = h_rel.shape
        cfg = self.cfg
        nr = self.norm1_rel(h_rel)
        ns = self.norm1_sem(h_sem)

        qr, qs = self.q_proj(nr, ns)
        kr, ks = self.k_proj(nr, ns)
        vr, vs = self.v_proj(nr, ns)
        gr, gs = self.gamma_proj(nr, ns)
        br, bs = self.beta_proj(nr, ns)

        q_all = torch.cat(
            (
                qr.view(bsz, seq_len, cfg.h_rel, cfg.d_head),
                qs.view(bsz, seq_len, cfg.h_sem, cfg.d_head),
            ),
            dim=2,
        ).transpose(1, 2)
        k_all = torch.cat(
            (
                kr.view(bsz, seq_len, cfg.h_rel, cfg.d_head),
                ks.view(bsz, seq_len, cfg.h_sem, cfg.d_head),
            ),
            dim=2,
        ).transpose(1, 2)
        v_all = torch.cat(
            (
                vr.view(bsz, seq_len, cfg.h_rel, cfg.d_head),
                vs.view(bsz, seq_len, cfg.h_sem, cfg.d_head),
            ),
            dim=2,
        ).transpose(1, 2)

        q_hat, next_q_buf = self._bilinear_bind(
            q_all, self.q_lag, prev_buf=None if state is None else state.q_buf
        )
        k_hat, next_k_buf = self._bilinear_bind(
            k_all, self.k_lag, prev_buf=None if state is None else state.k_buf
        )
        gamma = torch.cat((gr, gs), dim=-1).transpose(1, 2).sigmoid()
        beta = 2.0 * torch.cat((br, bs), dim=-1).transpose(1, 2).sigmoid()

        s_prev = None if state is None else state.s_dense
        if use_chunk_wy:
            o_all, s_next = delta_rule_chunk_wy(
                q_hat, k_hat, v_all, gamma, beta, s0=s_prev, chunk_size=cfg.chunk_size
            )
        else:
            o_all, s_next = delta_rule_recurrent(q_hat, k_hat, v_all, gamma, beta, s0=s_prev)

        o_all = o_all.to(h_rel.dtype).transpose(1, 2)
        o_r = o_all[:, :, : cfg.h_rel, :].reshape(bsz, seq_len, cfg.d_rel)
        o_s = o_all[:, :, cfg.h_rel :, :].reshape(bsz, seq_len, cfg.d_sem)
        dr, ds = self.o_proj(o_r, o_s)

        # Voie épisodique PathSig Chen-2 + Kalman-RLS Top-k (100 % sur rel -> Sym(256) exact).
        ep_next_state: EpisodicKalmanState | None = None
        ep_direct_o: Tensor | None = None
        ep_v_kal: Tensor | None = None

        if self.is_episodic:
            assert (
                self.ep_logit_rho is not None
                and self.ep_p1 is not None
                and self.ep_p2 is not None
                and self.ep_p3 is not None
                and self.ep_p4 is not None
                and self.ep_sig_alpha is not None
                and self.ep_x_delta is not None
                and self.ep_v_delta is not None
                and self.ep_q_delta is not None
                and self.ep_bank_keys is not None
                and self.ep_router_scale is not None
                and self.ep_gamma_proj is not None
                and self.ep_beta_proj is not None
                and self.ep_var_scale is not None
                and self.ep_out_proj is not None
            )
            prev_ep = None if state is None else state.ep
            x_sig = u_seq.float() + self.ep_x_delta(nr).float()
            v_ep_in = u_seq.float() + self.ep_v_delta(nr).float()
            rho = 0.10 + 0.85 * torch.sigmoid(self.ep_logit_rho)
            k_seq, z_last, sig_last = pathsig_chen2_chunk(
                x_sig,
                rho,
                self.ep_p1,
                self.ep_p2,
                self.ep_p3,
                self.ep_p4,
                self.ep_sig_alpha,
                z_prev=None if prev_ep is None else prev_ep.z_last,
                sig_prev=None if prev_ep is None else prev_ep.sig_last,
                chunk_size=cfg.chunk_size,
            )  # [B, T, d_k]

            q_seq = _l2_norm_fp32(k_seq + self.ep_q_delta(k_seq))  # [B, T, d_k]
            if prev_ep is None:
                k_prefix = k_seq.new_zeros(bsz, 1, cfg.d_ep_key)
                has_prev_t0 = False
            else:
                k_prefix = prev_ep.prev_k.float().unsqueeze(1)
                has_prev_t0 = True
            k_write = torch.cat((k_prefix, k_seq[:, :-1, :]), dim=1)  # k_{t-1}

            bank_keys = _l2_norm_fp32(self.ep_bank_keys)  # [E, d_k]
            om_w = self._route_topk(k_write, bank_keys, self.ep_router_scale)  # [B, T, E]
            if not has_prev_t0:
                # Aucune écriture au pas t=0 d'une nouvelle séquence (pas de k_{-1})
                mask_t0 = torch.ones(1, seq_len, 1, device=k_seq.device, dtype=k_seq.dtype)
                mask_t0[:, 0, :] = 0.0
                om_w = om_w * mask_t0
            om_r = self._route_topk(q_seq, bank_keys, self.ep_router_scale)  # [B, T, E]
            om_w_h = om_w.transpose(1, 2)  # [B, E, T]
            om_r_h = om_r.transpose(1, 2)  # [B, E, T]

            g_base = (0.85 + 0.15 * torch.sigmoid(self.ep_gamma_proj(nr).float())).squeeze(
                -1
            ).unsqueeze(1)
            b_base = (2.0 * torch.sigmoid(self.ep_beta_proj(nr).float())).squeeze(-1).unsqueeze(1)
            # Gel exact des banques inactives : om_w == 0 => gamma == 1.0 et beta == 0.0 !
            gamma_ep = 1.0 - om_w_h * (1.0 - g_base)
            beta_ep = b_base * om_w_h

            q_ep = q_seq.unsqueeze(1).expand(-1, cfg.n_ep_banks, -1, -1)
            kw_ep = k_write.unsqueeze(1).expand(-1, cfg.n_ep_banks, -1, -1)
            v_ep = v_ep_in.unsqueeze(1).expand(-1, cfg.n_ep_banks, -1, -1)
            p_prev = None if prev_ep is None else prev_ep.p_ep
            w_prev = None if prev_ep is None else prev_ep.w_ep

            if use_chunk_wy:
                o_ep_all, v_kal_all, p_next, w_next = kalman_rls_chunk_cholesky(
                    q_ep,
                    kw_ep,
                    v_ep,
                    gamma_ep,
                    beta_ep,
                    lam=cfg.ep_rls_lam,
                    p0=p_prev,
                    w0=w_prev,
                    chunk_size=cfg.chunk_size,
                )
            else:
                o_ep_all, v_kal_all, p_next, w_next = kalman_rls_recurrent_joseph(
                    q_ep,
                    kw_ep,
                    v_ep,
                    gamma_ep,
                    beta_ep,
                    lam=cfg.ep_rls_lam,
                    p0=p_prev,
                    w0=w_prev,
                )

            o_ep = (om_r_h.unsqueeze(-1) * o_ep_all).sum(dim=1)  # [B, T, d_h]
            ep_v_kal = (om_r_h * v_kal_all).sum(dim=1)  # [B, T]
            c_kal = 1.0 / (1.0 + F.softplus(self.ep_var_scale) * ep_v_kal.clamp_min(0.0))
            ep_direct_o = c_kal.unsqueeze(-1) * o_ep  # [B, T, d_h]
            dr = dr + self.ep_out_proj(ep_direct_o.to(h_rel.dtype))

            ep_next_state = EpisodicKalmanState(
                z_last=z_last,
                sig_last=sig_last,
                prev_k=k_seq[:, -1, :].detach(),
                p_ep=p_next.detach(),
                w_ep=w_next.detach(),
            )

        h_rel = h_rel + dr
        h_sem = h_sem + ds

        # FFN SwiGLU bloc-triangulaire.
        u_r, u_s = self.ff_up(self.norm2_rel(h_rel), self.norm2_sem(h_sem))
        g_r, g_s = self.ff_gate(self.norm2_rel(h_rel), self.norm2_sem(h_sem))
        fr, fs = self.ff_down(F.silu(g_r) * u_r, F.silu(g_s) * u_s)
        next_state = D4BlockState(
            s_dense=s_next.detach(),
            q_buf=next_q_buf,
            k_buf=next_k_buf,
            ep=ep_next_state,
        )
        return h_rel + fr, h_sem + fs, next_state, ep_direct_o, ep_v_kal


class D4Model(nn.Module):
    """Architecture unifiée homogène D4-v2A : Sym(256) exact sur rel + PathSig/Kalman-RLS + Fixed-Share."""

    def __init__(self, cfg: D4Config) -> None:
        super().__init__()
        self.cfg = cfg
        gen = torch.Generator().manual_seed(1337)
        q_mat, _ = torch.linalg.qr(torch.randn(cfg.d_head, cfg.d_head, generator=gen))
        rest = torch.randn(cfg.d_head, BYTE_VOCAB - cfg.d_head, generator=gen)
        rest = rest / rest.norm(dim=0, keepdim=True).clamp_min(1e-8)
        u_frame = torch.cat((q_mat, rest), dim=1)
        u_frame_pad = torch.cat((torch.zeros(cfg.d_head, 1), u_frame), dim=1)
        self.register_buffer("u_frame", u_frame)
        self.register_buffer("u_frame_pad", u_frame_pad)

        self.in_rel = nn.Linear(cfg.d_head + 12, cfg.d_rel, bias=True)
        self.e_lex = nn.Embedding(BYTE_VOCAB, cfg.d_sem)
        nn.init.zeros_(self.e_lex.weight)

        ep_set = set(cfg.ep_layers)
        self.blocks = nn.ModuleList(
            [D4Block(cfg, is_episodic=(idx in ep_set)) for idx in range(cfg.n_layers)]
        )
        self.out_rel_norm = nn.RMSNorm(cfg.d_rel)
        self.out_rel_proj = nn.Linear(cfg.d_rel, cfg.d_head, bias=False)
        self.ep_readout_gain = nn.Parameter(torch.tensor(0.5413))  # softplus ~ 1.0
        self.log_tau = nn.Parameter(torch.tensor(2.0))

        self.out_sem_norm = nn.RMSNorm(cfg.d_sem)
        self.out_sem_head = nn.Linear(cfg.d_sem, BYTE_VOCAB, bias=False)

        # Têtes VoI et P6 sur vecteur Sym(256)-invariant xi_t in R^6 (inclut log1p(v_kal)).
        self.w_voi = nn.Linear(6, 1)
        self.w_abs = nn.Linear(6, 1)

    def _build_dynamic_frame_and_stats(
        self,
        x: Tensor,
        prev_frame: FrameState | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, FrameState]:
        """Trame dynamique `Sym(256)` vectorisée sans boucle Python."""
        bsz, seq_len = x.shape
        device = x.device
        u_frame_pad = self.get_buffer("u_frame_pad")

        if prev_frame is None:
            kappa_prev = torch.zeros(bsz, BYTE_VOCAB, device=device, dtype=torch.long)
            counts_prev = torch.zeros(bsz, BYTE_VOCAB, device=device, dtype=torch.long)
            last_t_prev = torch.full((bsz, BYTE_VOCAB), -1, device=device, dtype=torch.long)
            n_seen_prev = torch.zeros(bsz, device=device, dtype=torch.long)
            tail_bytes = torch.full((bsz, 8), -1, device=device, dtype=torch.long)
            t_offset = 0
        else:
            kappa_prev = prev_frame.kappa.to(device=device)
            counts_prev = prev_frame.counts.to(device=device)
            last_t_prev = prev_frame.last_t.to(device=device)
            n_seen_prev = prev_frame.n_seen.to(device=device)
            tail_bytes = prev_frame.tail_bytes.to(device=device)
            t_offset = prev_frame.t_offset

        x_long = x.to(dtype=torch.long)
        oh = F.one_hot(x_long, BYTE_VOCAB).to(dtype=torch.long)
        cum_counts = counts_prev.unsqueeze(1) + oh.cumsum(dim=1)
        prev_counts = cum_counts - oh

        prev_cnt_x = prev_counts.gather(-1, x_long.unsqueeze(-1)).squeeze(-1)
        max_cnt_prev = prev_counts.amax(dim=-1).clamp_min(2)
        seen_before = prev_counts > 0
        seen_flag = (prev_cnt_x > 0).float()
        n_seen_before = seen_before.sum(dim=-1).float()

        is_first = (oh == 1) & (~seen_before)
        is_new_t = is_first.any(dim=-1).to(dtype=torch.long)
        assigned_rank = n_seen_prev.unsqueeze(1) + is_new_t.cumsum(dim=1)
        kappa_updates = is_first.to(dtype=torch.long) * assigned_rank.unsqueeze(-1)
        kappa_seq = torch.maximum(kappa_prev.unsqueeze(1), kappa_updates.cummax(dim=1).values)

        t_abs = t_offset + torch.arange(seq_len, device=device, dtype=torch.long).view(
            1, seq_len, 1
        )
        pos_if_occ = torch.where(oh == 1, t_abs, torch.full_like(oh, -1))
        last_t_incl = torch.maximum(last_t_prev.unsqueeze(1), pos_if_occ.cummax(dim=1).values)
        last_t_before = torch.cat((last_t_prev.unsqueeze(1), last_t_incl[:, :-1, :]), dim=1)
        last_t_x = last_t_before.gather(-1, x_long.unsqueeze(-1)).squeeze(-1)
        t_abs_2d = t_offset + torch.arange(seq_len, device=device, dtype=torch.long).view(
            1, seq_len
        )
        lag = torch.where(
            last_t_x >= 0,
            torch.log1p((t_abs_2d - last_t_x).clamp_min(0).float()),
            torch.zeros_like(seen_flag),
        )

        x_ext = torch.cat((tail_bytes, x_long), dim=1)
        eq_cols = [(x_ext[:, 8 - j : 8 - j + seq_len] == x_long).float() for j in range(1, 9)]
        stats = torch.stack(
            (
                prev_cnt_x.float() / max_cnt_prev.float(),
                lag,
                seen_flag,
                n_seen_before / float(BYTE_VOCAB),
                *eq_cols,
            ),
            dim=-1,
        )

        kappa_x = kappa_seq.gather(-1, x_long.unsqueeze(-1)).squeeze(-1)
        u_seq = F.embedding(kappa_x, u_frame_pad.T)

        next_frame = FrameState(
            kappa=kappa_seq[:, -1, :].detach(),
            counts=cum_counts[:, -1, :].detach(),
            last_t=last_t_incl[:, -1, :].detach(),
            n_seen=(n_seen_prev + is_new_t.sum(dim=1)).detach(),
            tail_bytes=x_ext[:, -8:].detach(),
            t_offset=t_offset + seq_len,
        )
        return u_seq, stats, kappa_seq, next_frame

    def forward(
        self,
        x: Tensor,
        state: D4State | None = None,
        *,
        use_chunk_wy: bool = True,
    ) -> dict[str, Tensor | D4State]:
        """Passe avant complète : retourne p_mix, p_mem, p_sem, h_rel, v_kal, voi, risk, state."""
        u_seq, stats, kappa_seq, next_frame = self._build_dynamic_frame_and_stats(
            x, prev_frame=None if state is None else state.frame
        )
        h_rel = self.in_rel(torch.cat((u_seq, stats), dim=-1))
        h_sem = self.e_lex(x)

        next_blocks: list[D4BlockState] = []
        ep_o_acc: Tensor | None = None
        ep_v_acc: Tensor | None = None
        n_ep_seen = 0
        for idx, blk in enumerate(self.blocks):
            assert isinstance(blk, D4Block)
            b_in = None if state is None else state.blocks[idx]
            h_rel, h_sem, b_out, ep_o, ep_v = blk(
                h_rel, h_sem, u_seq, state=b_in, use_chunk_wy=use_chunk_wy
            )
            next_blocks.append(b_out)
            if ep_o is not None and ep_v is not None:
                ep_o_acc = ep_o if ep_o_acc is None else ep_o_acc + ep_o
                ep_v_acc = ep_v if ep_v_acc is None else ep_v_acc + ep_v
                n_ep_seen += 1

        # Readout Sym(256)-équivariant sur M_t + contribution directe calibrée par variance Kalman.
        o_rel = self.out_rel_proj(self.out_rel_norm(h_rel)).float()
        if ep_o_acc is not None:
            o_rel = o_rel + F.softplus(self.ep_readout_gain) * (ep_o_acc / float(n_ep_seen))
        v_kal_mean = (
            torch.zeros(x.shape, device=x.device, dtype=torch.float32)
            if ep_v_acc is None
            else (ep_v_acc / float(n_ep_seen))
        )

        tau = self.log_tau.clamp(-2.0, 5.0).exp()
        u_frame_pad = self.get_buffer("u_frame_pad").float()
        o_scores = tau * torch.matmul(o_rel, u_frame_pad)
        logits_mem = o_scores.gather(-1, kappa_seq)
        p_mem = F.softmax(logits_mem, dim=-1)

        logits_sem = self.out_sem_head(self.out_sem_norm(h_sem)).float()
        p_sem = F.softmax(logits_sem, dim=-1)

        # Mélange bayésien en ligne Fixed-Share canonique (eps = 1/64, Kraft = 1 exact).
        bsz, seq_len = x.shape
        if state is None:
            w_sem = p_mem.new_full((bsz,), 0.5)
            w_mem = p_mem.new_full((bsz,), 0.5)
            prev_ps: Tensor | None = None
            prev_pm: Tensor | None = None
        else:
            w_sem = state.w_sem.to(device=p_mem.device, dtype=p_mem.dtype)
            w_mem = state.w_mem.to(device=p_mem.device, dtype=p_mem.dtype)
            prev_ps = (
                None
                if state.last_p_sem is None
                else state.last_p_sem.to(device=p_mem.device, dtype=p_mem.dtype)
            )
            prev_pm = (
                None
                if state.last_p_mem is None
                else state.last_p_mem.to(device=p_mem.device, dtype=p_mem.dtype)
            )

        p_mix_list: list[Tensor] = []
        w_mem_list: list[Tensor] = []
        x_long = x.to(dtype=torch.long)
        for t in range(seq_len):
            if t == 0 and prev_ps is not None and prev_pm is not None:
                xt = x_long[:, 0]
                ps_prev = prev_ps.gather(-1, xt.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
                pm_prev = prev_pm.gather(-1, xt.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
                num_s = w_sem * ps_prev
                num_m = w_mem * pm_prev
                denom = (num_s + num_m).clamp_min(1e-20)
                w_sem = (1.0 - FIXED_SHARE_EPS) * (num_s / denom) + 0.5 * FIXED_SHARE_EPS
                w_mem = (1.0 - FIXED_SHARE_EPS) * (num_m / denom) + 0.5 * FIXED_SHARE_EPS
            elif t > 0:
                xt = x_long[:, t]
                ps_prev = p_sem[:, t - 1].gather(-1, xt.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
                pm_prev = p_mem[:, t - 1].gather(-1, xt.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
                num_s = w_sem * ps_prev
                num_m = w_mem * pm_prev
                denom = (num_s + num_m).clamp_min(1e-20)
                w_sem = (1.0 - FIXED_SHARE_EPS) * (num_s / denom) + 0.5 * FIXED_SHARE_EPS
                w_mem = (1.0 - FIXED_SHARE_EPS) * (num_m / denom) + 0.5 * FIXED_SHARE_EPS
            w_mem_list.append(w_mem)
            p_t = w_sem.view(bsz, 1) * p_sem[:, t] + w_mem.view(bsz, 1) * p_mem[:, t]
            p_mix_list.append(p_t)
        p_mix = torch.stack(p_mix_list, dim=1)
        w_mem_seq = torch.stack(w_mem_list, dim=1)

        # Vecteur d'incertitude Sym(256)-invariant xi_t in R^6 -> VoI & P6 (100 % causal).
        h_ent = -(p_mix * p_mix.clamp_min(1e-12).log()).sum(dim=-1)
        m_conf = o_rel.norm(dim=-1)
        p_avg = 0.5 * (p_sem + p_mem)
        jsd = 0.5 * (
            (p_sem * (p_sem.clamp_min(1e-12).log() - p_avg.clamp_min(1e-12).log())).sum(dim=-1)
            + (p_mem * (p_mem.clamp_min(1e-12).log() - p_avg.clamp_min(1e-12).log())).sum(dim=-1)
        )
        xi = torch.stack(
            (
                h_ent,
                m_conf,
                w_mem_seq,
                jsd,
                torch.log1p(v_kal_mean.clamp_min(0.0)),
                torch.ones_like(h_ent),
            ),
            dim=-1,
        )
        voi = F.softplus(self.w_voi(xi)).squeeze(-1)
        risk = torch.sigmoid(self.w_abs(xi)).squeeze(-1)
        next_state = D4State(
            frame=next_frame,
            blocks=tuple(next_blocks),
            w_sem=w_sem.detach(),
            w_mem=w_mem.detach(),
            last_p_sem=p_sem[:, -1].detach(),
            last_p_mem=p_mem[:, -1].detach(),
        )
        return {
            "p_mix": p_mix,
            "p_mem": p_mem,
            "p_sem": p_sem,
            "h_rel": h_rel,
            "v_kal": v_kal_mean,
            "voi": voi,
            "risk": risk,
            "state": next_state,
        }

    def forward_logprobs(
        self,
        x: Tensor,
        state: D4State | None = None,
        *,
        use_chunk_wy: bool = True,
    ) -> tuple[Tensor, D4State]:
        """Retourne `(log p_mix [B, T, 256], next_state)` normalisé `Kraft = 1`."""
        out = self.forward(x, state=state, use_chunk_wy=use_chunk_wy)
        p_mix = out["p_mix"]
        next_state = out["state"]
        assert isinstance(p_mix, Tensor) and isinstance(next_state, D4State)
        return p_mix.clamp_min(1e-12).log(), next_state


def run_all_n0() -> dict[str, object]:
    """Exécute les 9 vérifications bloquantes N0-1..N0-9 de D4-v2A."""
    t0 = time.perf_counter()
    torch.manual_seed(42)
    cfg = D4Config()
    model = D4Model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    e1_params = sum(p.numel() for p in D4Model(D4Config.e1()).parameters())

    # --- N0-1 : Équivalence exacte Récurrent vs Parallèle Flash-WY (C=64, T=192) avant + gradients ---
    bsz, n_h, t_len, d_h = 2, 4, 192, 8
    q1 = _l2_norm_fp32(torch.randn(bsz, n_h, t_len, d_h)).detach().requires_grad_(True)
    k1 = _l2_norm_fp32(torch.randn(bsz, n_h, t_len, d_h)).detach().requires_grad_(True)
    v1 = torch.randn(bsz, n_h, t_len, d_h, requires_grad=True)
    g1 = torch.empty(bsz, n_h, t_len).uniform_(0.85, 0.999).requires_grad_(True)
    b1 = torch.empty(bsz, n_h, t_len).uniform_(0.05, 1.85).requires_grad_(True)

    q2, k2, v2, g2, b2 = [t.detach().clone().requires_grad_(True) for t in (q1, k1, v1, g1, b1)]
    o_rec, s_rec = delta_rule_recurrent(q1, k1, v1, g1, b1)
    o_wy, s_wy = delta_rule_chunk_wy(q2, k2, v2, g2, b2, chunk_size=64)
    n0_1_fwd = float((o_rec - o_wy).abs().max().item())
    n0_1_state = float((s_rec - s_wy).abs().max().item())
    grad_w = torch.randn_like(o_rec)
    torch.autograd.backward((o_rec * grad_w).sum())
    torch.autograd.backward((o_wy * grad_w).sum())
    n0_1_bwd = max(
        float((a.grad - b.grad).abs().max().item())
        for a, b in ((q1, q2), (k1, k2), (v1, v2), (g1, g2), (b1, b2))
        if a.grad is not None and b.grad is not None
    )
    assert n0_1_fwd < 1e-4 and n0_1_state < 1e-4 and n0_1_bwd < 1e-4

    # --- N0-2 : Invariance de jauge Sym(256) sur p_mem APRÈS 100 pas avec E_lex != 0 + fuite sem->rel == 0 ---
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    x_train = torch.randint(0, 64, (2, 48))
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        out_tr = model(x_train)
        p_mix_tr = out_tr["p_mix"]
        assert isinstance(p_mix_tr, Tensor)
        loss = (
            -p_mix_tr[:, :-1]
            .gather(-1, x_train[:, 1:].unsqueeze(-1))
            .squeeze(-1)
            .clamp_min(1e-12)
            .log()
            .mean()
        )
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    assert float(model.e_lex.weight.abs().max().item()) > 1e-4
    ep_blk = model.blocks[cfg.ep_layers[0]]
    assert isinstance(ep_blk, D4Block) and ep_blk.ep_q_delta is not None
    assert float(ep_blk.ep_q_delta.weight.abs().max().item()) > 1e-5

    model.zero_grad(set_to_none=True)
    x_test = torch.randint(0, BYTE_VOCAB, (1, 40))
    out1 = model(x_test)
    h_rel1 = out1["h_rel"]
    p_mem1 = out1["p_mem"]
    assert isinstance(h_rel1, Tensor) and isinstance(p_mem1, Tensor)
    torch.autograd.backward(h_rel1.sum() + p_mem1.sum())
    sem_to_rel_leak = (
        0.0
        if model.e_lex.weight.grad is None
        else float(model.e_lex.weight.grad.abs().max().item())
    )

    perm_list = list(range(BYTE_VOCAB))
    random.Random(2026).shuffle(perm_list)
    perm_t = torch.tensor(perm_list, dtype=torch.long)
    x_perm = perm_t[x_test]
    with torch.no_grad():
        out2 = model(x_perm)
        p_mem2 = out2["p_mem"]
        assert isinstance(p_mem2, Tensor)
        p_mem1_perm = torch.zeros_like(p_mem1)
        p_mem1_perm[:, :, perm_t] = p_mem1
        sym256_err = float((p_mem1_perm - p_mem2).abs().max().item())
    assert sem_to_rel_leak == 0.0 and sym256_err < 1e-5, (sem_to_rel_leak, sym256_err)

    # --- N0-3 : Stabilité Householder bf16/fp32 sur stress-test quasi-colinéaire (beta=1.99, C=64) ---
    d_st, c_st = 32, 64
    base_k = _l2_norm_fp32(torch.randn(1, 1, 1, d_st))
    k_col = _l2_norm_fp32(base_k + 0.05 * torch.randn(1, 1, c_st * 4, d_st))
    q_col = _l2_norm_fp32(torch.randn(1, 1, c_st * 4, d_st))
    v_col = _l2_norm_fp32(torch.randn(1, 1, c_st * 4, d_st))
    g_col = torch.full((1, 1, c_st * 4), 0.999)
    b_col = torch.full((1, 1, c_st * 4), 1.99)
    with torch.no_grad():
        o_fp64, _ = delta_rule_recurrent(
            q_col.double(), k_col.double(), v_col.double(), g_col.double(), b_col.double()
        )
        o_mixed, s_mixed = delta_rule_chunk_wy(
            _l2_norm_fp32(q_col.bfloat16()),
            _l2_norm_fp32(k_col.bfloat16()),
            v_col.bfloat16(),
            g_col,
            b_col,
            chunk_size=c_st,
        )
        n0_3_mixed_rel = float(
            (o_mixed - o_fp64.float()).norm().item() / o_fp64.float().norm().clamp_min(1e-8).item()
        )
        n0_3_state_finite = bool(torch.isfinite(s_mixed).all().item())
    assert n0_3_state_finite and n0_3_mixed_rel < 0.05

    # --- N0-4 : Conservation Kraft = 1 (< 1e-6) et causalité stricte (0.0 fuite future) ---
    with torch.no_grad():
        x_a = torch.randint(0, BYTE_VOCAB, (1, 64))
        x_b = x_a.clone()
        x_b[:, 32:] = (x_b[:, 32:] + 13) % BYTE_VOCAB
        oa = model(x_a)
        ob = model(x_b)
        pa, pb = oa["p_mix"], ob["p_mix"]
        va, vb = oa["voi"], ob["voi"]
        vka, vkb = oa["v_kal"], ob["v_kal"]
        assert (
            isinstance(pa, Tensor)
            and isinstance(pb, Tensor)
            and isinstance(va, Tensor)
            and isinstance(vb, Tensor)
            and isinstance(vka, Tensor)
            and isinstance(vkb, Tensor)
        )
        kraft_err = float((pa.sum(dim=-1) - 1.0).abs().max().item())
        causal_p_leak = float((pa[:, :32] - pb[:, :32]).abs().max().item())
        causal_voi_leak = float((va[:, :32] - vb[:, :32]).abs().max().item())
        causal_vkal_leak = float((vka[:, :32] - vkb[:, :32]).abs().max().item())
    assert kraft_err < 1e-6 and causal_p_leak == 0.0 and causal_voi_leak == 0.0 and causal_vkal_leak == 0.0

    # --- N0-5 : État inférence O(1) constant entre T=128 et T=1024 ---
    with torch.no_grad():
        st_128 = model(torch.randint(0, BYTE_VOCAB, (1, 128)))["state"]
        st_1024 = model(torch.randint(0, BYTE_VOCAB, (1, 1024)))["state"]
        assert isinstance(st_128, D4State) and isinstance(st_1024, D4State)
        bytes_128 = st_128.nbytes()
        bytes_1024 = st_1024.nbytes()
    assert bytes_128 == bytes_1024

    # --- N0-6 : Parité streaming exacte ([A] + [B] + [C] vs [A + B + C]) ---
    with torch.no_grad():
        x_full = torch.randint(0, BYTE_VOCAB, (2, 100))
        out_full = model(x_full)
        o_p1 = model(x_full[:, :37])
        st_1 = o_p1["state"]
        assert isinstance(st_1, D4State)
        o_p2 = model(x_full[:, 37:71], state=st_1)
        st_2 = o_p2["state"]
        assert isinstance(st_2, D4State)
        o_p3 = model(x_full[:, 71:], state=st_2)

        stream_diffs: dict[str, float] = {}
        for key in ("p_mix", "p_mem", "p_sem", "v_kal", "voi", "risk"):
            t_full = out_full[key]
            t_cat = torch.cat((o_p1[key], o_p2[key], o_p3[key]), dim=1)  # type: ignore[arg-type]
            assert isinstance(t_full, Tensor)
            stream_diffs[key] = float((t_full - t_cat).abs().max().item())
        max_stream_err = max(stream_diffs.values())
    assert max_stream_err < 1e-4, stream_diffs

    # --- N0-7 : Gel exact des banques épisodiques inactives (omega == 0 => ΔW == 0.0 et ΔP == 0.0) ---
    with torch.no_grad():
        x_one = torch.randint(0, BYTE_VOCAB, (1, 1))
        o_init = model(torch.randint(0, BYTE_VOCAB, (1, 20)))
        st_init = o_init["state"]
        assert isinstance(st_init, D4State)
        ep_before = st_init.blocks[cfg.ep_layers[0]].ep
        assert ep_before is not None
        o_step = model(x_one, state=st_init)
        st_after = o_step["state"]
        assert isinstance(st_after, D4State)
        ep_after = st_after.blocks[cfg.ep_layers[0]].ep
        assert ep_after is not None
        dw = (ep_after.w_ep - ep_before.w_ep).abs().amax(dim=(0, 2, 3))
        dp = (ep_after.p_ep - ep_before.p_ep).abs().amax(dim=(0, 2, 3))
        bank_deltas = torch.maximum(dw, dp)
        n_changed = int((bank_deltas > 0.0).sum().item())
        n_frozen = int((bank_deltas == 0.0).sum().item())
    assert n_changed <= cfg.ep_top_k and n_frozen >= cfg.n_ep_banks - cfg.ep_top_k

    # --- N0-8 : Parité exacte Flash-Cholesky-Woodbury vs Joseph-Woodbury (fp64 + fp32 + SPD) ---
    n0_8_res: dict[str, object] = {}
    for label, dt in (("fp64", torch.float64), ("fp32", torch.float32)):
        torch.manual_seed(7)
        b8, e8, t8, dk8, dh8 = 2, 4, 96, 16, 8
        q8 = F.normalize(torch.randn(b8, e8, t8, dk8, dtype=dt), dim=-1).detach().requires_grad_(True)
        k8 = F.normalize(torch.randn(b8, e8, t8, dk8, dtype=dt), dim=-1).detach().requires_grad_(True)
        v8 = torch.randn(b8, e8, t8, dh8, dtype=dt, requires_grad=True)
        msk = (torch.rand(b8, e8, t8) > 0.65).to(dt)
        g8 = (1.0 - msk * torch.empty(b8, e8, t8, dtype=dt).uniform_(0.0, 0.1)).detach().requires_grad_(True)
        bt8 = (msk * torch.empty(b8, e8, t8, dtype=dt).uniform_(0.1, 1.5)).detach().requires_grad_(True)
        q8b, k8b, v8b, g8b, bt8b = [t.detach().clone().requires_grad_(True) for t in (q8, k8, v8, g8, bt8)]
        o_j, vj, pj, wj = kalman_rls_recurrent_joseph(q8, k8, v8, g8, bt8, lam=1e-2)
        o_c, vc, pc, wc = kalman_rls_chunk_cholesky(q8b, k8b, v8b, g8b, bt8b, lam=1e-2, chunk_size=32)
        gw8 = torch.randn_like(o_j)
        torch.autograd.backward((o_j * gw8).sum() + 0.1 * vj.sum())
        torch.autograd.backward((o_c * gw8).sum() + 0.1 * vc.sum())
        g_err = max(
            float((a.grad - b.grad).abs().max().item())
            for a, b in ((q8, q8b), (k8, k8b), (v8, v8b), (g8, g8b), (bt8, bt8b))
            if a.grad is not None and b.grad is not None
        )
        min_eig = float(torch.linalg.eigvalsh(pc).min().item())
        o_err = float((o_j - o_c).abs().max().item())
        p_err = float((pj - pc).abs().max().item())
        n0_8_res[label] = {
            "fwd_o_err": o_err,
            "state_p_err": p_err,
            "grad_max_err": g_err,
            "min_eig_P": min_eig,
        }
        assert math.isfinite(g_err) and min_eig > 0.0
        if dt == torch.float64:
            assert o_err < 1e-10 and p_err < 1e-10 and g_err < 1e-9
        else:
            assert o_err < 1e-3 and p_err < 5e-3 and g_err < 1e-2

    # --- N0-9 : Réécriture locale Kalman-RLS sans oubli d'une clé intacte orthogonale (B7) ---
    with torch.no_grad():
        dk9, dh9 = 16, 8
        k_corr = F.one_hot(torch.tensor(0), dk9).float()
        k_intact = F.one_hot(torch.tensor(1), dk9).float()
        v_old = torch.ones(dh9)
        v_new = -torch.ones(dh9)
        v_int = torch.arange(1, dh9 + 1, dtype=torch.float32) / float(dh9)
        # Étape 0 : écrit (k_corr, v_old) ; Étape 1 : écrit (k_intact, v_int) ;
        # Étape 2 : corrige (k_corr, v_new) avec gamma=0.1, beta=1.0 ; Étapes 3-4 : relit k_corr et k_intact.
        kw9 = torch.stack((k_corr, k_intact, k_corr, k_corr, k_intact), dim=0).view(1, 1, 5, dk9)
        q9 = torch.stack((k_corr, k_intact, k_corr, k_corr, k_intact), dim=0).view(1, 1, 5, dk9)
        v9 = torch.stack((v_old, v_int, v_new, v_new, v_int), dim=0).view(1, 1, 5, dh9)
        g9 = torch.tensor([[[1.0, 1.0, 0.1, 1.0, 1.0]]])
        b9 = torch.tensor([[[1.0, 1.0, 1.0, 0.0, 0.0]]])
        o9, _, _, _ = kalman_rls_chunk_cholesky(q9, kw9, v9, g9, b9, lam=1e-2, chunk_size=5)
        intact_before = o9[0, 0, 1]
        intact_after = o9[0, 0, 4]
        corr_after = o9[0, 0, 3]
        intact_drift = float((intact_after - intact_before).abs().max().item())
        corr_cos = float(F.cosine_similarity(corr_after.unsqueeze(0), v_new.unsqueeze(0)).item())
    assert intact_drift < 1e-5 and corr_cos > 0.99

    report: dict[str, object] = {
        "experiment_id": "D4_V2A_UNIFIED_N0",
        "params_e0": n_params,
        "params_e1": e1_params,
        "N0_1_wy_vs_rec": {
            "fwd_max_err": n0_1_fwd,
            "state_max_err": n0_1_state,
            "bwd_max_err": n0_1_bwd,
            "pass": True,
        },
        "N0_2_sym256_gauge": {
            "after_100_steps_e_lex_max": round(float(model.e_lex.weight.abs().max().item()), 5),
            "sem_to_rel_grad_leak": sem_to_rel_leak,
            "sym256_p_mem_err": sym256_err,
            "pass": True,
        },
        "N0_3_bf16_fp32_householder": {
            "mixed_rel_err_vs_fp64": round(n0_3_mixed_rel, 6),
            "finite": n0_3_state_finite,
            "pass": True,
        },
        "N0_4_kraft_causality": {
            "kraft_err": kraft_err,
            "causal_p_leak": causal_p_leak,
            "causal_voi_leak": causal_voi_leak,
            "causal_vkal_leak": causal_vkal_leak,
            "pass": True,
        },
        "N0_5_state_O1": {
            "state_bytes_T128": bytes_128,
            "state_bytes_T1024": bytes_1024,
            "delta_bytes": bytes_1024 - bytes_128,
            "pass": True,
        },
        "N0_6_streaming_parity": {
            "max_err": max_stream_err,
            "per_output": stream_diffs,
            "pass": True,
        },
        "N0_7_episodic_freeze": {
            "n_banks": cfg.n_ep_banks,
            "top_k": cfg.ep_top_k,
            "n_changed_1step": n_changed,
            "n_frozen_exact_zero": n_frozen,
            "pass": True,
        },
        "N0_8_kalman_cholesky_vs_joseph": {**n0_8_res, "pass": True},
        "N0_9_local_overwrite_intact_preserved": {
            "intact_drift": intact_drift,
            "corrected_cosine": round(corr_cos, 6),
            "pass": True,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "all_n0_pass": True,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"D4-v2A UNIFIED N0-1..N0-9 PASS: {json.dumps(report)}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n0-only", action="store_true")
    _ = parser.parse_args()
    run_all_n0()


if __name__ == "__main__":
    main()
