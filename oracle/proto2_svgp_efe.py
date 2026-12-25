"""Prototype 2 — Loi épistémique et exploration active `SVGP-FS-EFE`.

Implémente la loi unifiée `SVGP-FS-EFE` (`#96`) avec les 4 corrections issues
des audits indépendants (`rev-math-a #108`, `rev-gpu-b #107`) :
  1. Mode **discret** (LM) sans matrice `A_t in R^{M x V}` : `fit_discrete_batched`
     construit `(Z, K_ZZ^{-1}, C_t)` en 1 GEMM + 1 Cholesky (`< 1 s`), modération
     Probit `Kraft = 1` exacte (`logits / sqrt(1 + (pi/8) * v_total)`), score OOD
     au niveau token (`max_t v_t(z_t)` + canal norme radiale résiduelle).
  2. Séparation stricte des poids/variances discret (`w = 0.5`) vs continu
     (`w = 1 / sigma_hat^2`), et plafond strict `v_par_minus <= v_0_par` dans
     `Fixed-Share` rang-1 (garantissant `C_t^- > 0` et zéro dérive au-dessus du prior).
  3. Mise à jour aléatorique NIG-EM gatée par `(1 - gamma_t)` : un saut déterministe
     pur `B7` (`gamma_t -> 1`) ne pollue jamais `sigma_hat^2`, tandis que `Noisy TV`
     converge sans biais (`IG(a_TV) -> 0`).
  4. Projection d'éviction exacte de Csató–Opper sur `(A_t, C_t, alpha, beta)` à
     capacité `M = max_inducing`, calibration automatique de `tau` à la dimension `d`,
     et politique EFE-VI `pi*(a | h) proportional p_0(a) exp(beta [E[U] + lambda IG])`
     à `beta < inf` garantissant `FA <= alpha` sous `AR(1) + Berkson` (`T92-P2`).

Inclut également les témoins (`LinearBllBaseline`, `TokenKnnCosineBaseline`,
`RandomExplorer`, `EntropyExplorer`), les bancs en boucle fermée (Scénarios I et L),
l'évaluateur épistémique LM (`evaluate_lm_epistemic_suite`) et le vérificateur `N0`.

Usage CPU :
    uv run --project oracle python -u oracle/proto2_svgp_efe.py --n0-only
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ModeKind = Literal["continuous", "discrete"]
P5Action = Literal["answer", "a_ask", "abstain"]


class LogitsHiddenModel(Protocol):
    """Protocole minimal évitant tout couplage circulaire avec `proto1_fast_latent.py`."""

    def forward_logits_and_hidden(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Retourne `(logits [B, T, V], final_normed_hidden [B, T, d])`."""
        ...


# ---------------------------------------------------------------------------
# Utilitaires numériques, calibrage de tau et modération Probit (Kraft = 1)
# ---------------------------------------------------------------------------


def default_spherical_tau(d_model: int) -> float:
    """Calibre `tau` analytiquement selon `d` sur la sphère `S^{d-1}`.

    À `d=512`, `tau ≈ 0.94` (`tau^2 ≈ 0.88`) : des vecteurs quasi-orthogonaux
    (`cos ≈ 0`) gardent `k ≈ 0.32` (`v_perp ≈ 0.90 * sigma_w^2`), tandis que des
    voisins corrélés (`cos >= 0.7`) vérifient `1 - k^2 < 0.5`.
    """
    dim = max(1, d_model)
    tau_sq = max(0.5, 0.55 + 0.15 * math.log1p(float(dim) / 64.0))
    return math.sqrt(tau_sq)


def calibrate_tau_from_unit_vectors(
    unit_vecs: Tensor,
    *,
    sample_size: int = 256,
    target_neighbor_k: float = 0.75,
    min_tau: float = 0.35,
    max_tau: float = 1.5,
) -> float:
    """Estime `tau` depuis les distances locales `1 - u^T v` sur `S^{d-1}`."""
    if unit_vecs.ndim != 2 or unit_vecs.shape[0] < 2:
        return default_spherical_tau(int(unit_vecs.shape[-1]) if unit_vecs.ndim >= 1 else 64)
    n_pts = int(unit_vecs.shape[0])
    if n_pts > sample_size:
        idx = torch.linspace(0, n_pts - 1, steps=sample_size, device=unit_vecs.device).long()
        sub = unit_vecs.index_select(0, idx).to(dtype=torch.float64)
    else:
        sub = unit_vecs.to(dtype=torch.float64)
    sims = (sub @ sub.T).clamp(-1.0, 1.0)
    sims.fill_diagonal_(-2.0)
    k_nn = min(5, sims.shape[0] - 1)
    top_sims, _ = torch.topk(sims, k=k_nn, dim=-1)
    d_local = float((1.0 - top_sims).clamp_min(0.0).median().item())
    if d_local <= 1e-4:
        return min_tau
    denom = max(1e-6, -math.log(max(1e-6, min(0.99, target_neighbor_k))))
    tau = math.sqrt(min(max(d_local, 0.05), 1.5) / denom)
    return min(max_tau, max(min_tau, tau))


def spherical_rbf_kernel(u: Tensor, v: Tensor, tau: float) -> Tensor:
    """Noyau sphérique `k(u, v) = exp(-(1 - u^T v) / tau^2)` sur `S^{d-1}`."""
    inv_tau2 = 1.0 / max(tau * tau, 1e-8)
    sim = (u @ v.T).clamp(-1.0, 1.0)
    return torch.exp(-(1.0 - sim) * inv_tau2)


def probit_moderate_logits(logits: Tensor, v_total: Tensor) -> Tensor:
    """Modération Probit `Kraft = 1` : `logits / sqrt(1 + (pi/8) * v_total)`."""
    scale = torch.sqrt(1.0 + (math.pi / 8.0) * v_total.clamp_min(0.0).to(dtype=logits.dtype))
    if scale.ndim == logits.ndim - 1:
        scale = scale.unsqueeze(-1)
    return logits / scale


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _safe_cholesky_inv(mat: Tensor, jitter: float) -> Tensor:
    """Inverse SPD symétrisée avec élargissement automatique du jitter en repli."""
    n = mat.shape[0]
    eye = torch.eye(n, dtype=mat.dtype, device=mat.device)
    sym = 0.5 * (mat + mat.T)
    cur_jit = max(jitter, 1e-10)
    for _ in range(8):
        try:
            chol = torch.linalg.cholesky(sym + cur_jit * eye)
            inv: Tensor = torch.cholesky_inverse(chol)
            return 0.5 * (inv + inv.T)
        except RuntimeError:
            cur_jit *= 10.0
    eigvals, eigvecs = torch.linalg.eigh(sym)
    inv_eig = 1.0 / eigvals.clamp_min(cur_jit)
    inv = (eigvecs * inv_eig.unsqueeze(0)) @ eigvecs.T
    return 0.5 * (inv + inv.T)


def _compute_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Calcule l'AUROC exacte (Mann–Whitney avec gestion des ex æquo)."""
    if len(scores) != len(labels) or not scores:
        return 0.5
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    pairs = sorted(zip(scores, labels, strict=True), key=lambda p: p[0])
    rank_sum_pos = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (float(i + 1) + float(j))
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j
    return (rank_sum_pos - 0.5 * float(n_pos * (n_pos + 1))) / float(n_pos * n_neg)


def _select_farthest_point_indices(unit_vecs: Tensor, m_target: int) -> Tensor:
    """Sélectionne `m_target` vecteurs diversifiés sur `S^{d-1}` par farthest-point sampling."""
    n_pts = int(unit_vecs.shape[0])
    m = min(m_target, n_pts)
    if m <= 0:
        raise ValueError("m_target doit être >= 1 et unit_vecs non vide")
    selected = torch.empty((m,), dtype=torch.long, device=unit_vecs.device)
    selected[0] = 0
    if m == 1:
        return selected
    max_sim = (unit_vecs @ unit_vecs[0]).clamp(-1.0, 1.0)
    max_sim[0] = 2.0
    for idx in range(1, m):
        next_i = int(torch.argmin(max_sim).item())
        selected[idx] = next_i
        sims = (unit_vecs @ unit_vecs[next_i]).clamp(-1.0, 1.0)
        max_sim = torch.maximum(max_sim, sims)
        max_sim[next_i] = 2.0
    return selected


# ---------------------------------------------------------------------------
# Politique EFE-VI unifiée (`pi*(a | h)` à beta fini pour T92-P2)
# ---------------------------------------------------------------------------


def efe_information_gain(
    v_total: float,
    sigma2_alea: float,
    *,
    entropy_before: float = 0.0,
    expected_entropy_after: float = 0.0,
) -> float:
    """Retourne `IG(a | h) = 0.5 ln(1 + v_t / sigma_t^2) + [H(p) - E_o H(p | o)]`."""
    ig_model = 0.5 * math.log1p(max(0.0, v_total) / max(1e-8, sigma2_alea))
    ig_latent = max(0.0, entropy_before - expected_entropy_after)
    return ig_model + ig_latent


def efe_softmax_policy(
    expected_utilities: Sequence[float],
    info_gains: Sequence[float],
    *,
    prior_probs: Sequence[float] | None = None,
    lam: float = 1.0,
    beta: float | None = 4.0,
    min_prob: float = 0.0,
) -> list[float]:
    """Calcule `pi*(a | h) proportional p_0(a) exp(beta [E[U] + lam * IG])`.

    Si `beta` est fini, la propension `pi*` reste strictement positive (requis par
    `T92-P2` pour centrer tout e-processus sous bruit `AR(1) + Berkson`).
    Si `beta is None` ou `math.isinf(beta)`, retourne l'`argmax` VNM exact.
    """
    n_act = len(expected_utilities)
    if n_act == 0 or len(info_gains) != n_act:
        raise ValueError("expected_utilities et info_gains doivent être non vides et alignés")
    if prior_probs is None:
        log_p0 = [0.0] * n_act
    else:
        if len(prior_probs) != n_act:
            raise ValueError("prior_probs doit avoir la même longueur que expected_utilities")
        log_p0 = [math.log(max(1e-12, p)) for p in prior_probs]
    scores = [expected_utilities[i] + lam * info_gains[i] for i in range(n_act)]
    if beta is None or math.isinf(beta):
        best_i = max(range(n_act), key=lambda idx: (scores[idx] + log_p0[idx] * 1e-12, -idx))
        probs = [0.0] * n_act
        probs[best_i] = 1.0
        return probs
    if beta < 0.0:
        raise ValueError(f"beta doit être >= 0, reçu {beta}")
    logits = [log_p0[i] + beta * scores[i] for i in range(n_act)]
    m_max = max(logits)
    exps = [math.exp(max(-700.0, lg - m_max)) for lg in logits]
    z_sum = sum(exps)
    probs = [e / z_sum for e in exps]
    if min_prob > 0.0:
        floor = min(min_prob, 1.0 / float(n_act))
        probs = [(1.0 - floor * n_act) * p + floor for p in probs]
    return probs


# ---------------------------------------------------------------------------
# Configuration et cœur `SvgpFsEfe`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SvgpFsEfeConfig:
    """Hyperparamètres de la loi `SVGP-FS-EFE` (2 constantes : `tau`, `alpha_fs`)."""

    d_model: int
    out_dim: int = 1
    mode: ModeKind = "continuous"
    tau: float | None = None
    alpha_fs: float = 0.02
    sigma_w2: float = 1.0
    sigma0_sq: float = 0.05
    alpha_nig_0: float = 1.0
    max_inducing: int = 64
    expand_tol: float = 0.5
    discrete_weight: float = 0.5
    jitter: float = 1e-6
    min_sigma2: float = 1e-5
    min_var: float = 1e-9
    min_alpha_nig: float = 1e-4
    radial_weight: float = 0.1
    center_features: bool = False
    use_rho_gate: bool = True
    use_gamma_gate: bool = True
    use_prior_cap: bool = True
    use_csato_opper_eviction: bool = True
    eviction_signal_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.d_model < 1 or self.out_dim < 1:
            raise ValueError("d_model et out_dim doivent être >= 1")
        if self.tau is not None and self.tau <= 0.0:
            raise ValueError(f"tau doit être > 0, reçu {self.tau}")
        if not (0.0 < self.alpha_fs < 0.5):
            raise ValueError(f"alpha_fs doit être dans (0, 0.5), reçu {self.alpha_fs}")
        if self.sigma_w2 <= 0.0 or self.sigma0_sq <= 0.0:
            raise ValueError("sigma_w2 et sigma0_sq doivent être > 0")
        if self.max_inducing < 1 or (
            self.mode == "continuous" and self.max_inducing > self.d_model
        ):
            raise ValueError(
                f"max_inducing ({self.max_inducing}) invalide pour mode={self.mode}, d_model={self.d_model}"
            )
        if self.discrete_weight <= 0.0 or self.jitter <= 0.0:
            raise ValueError("discrete_weight et jitter doivent être > 0")


@dataclass(frozen=True)
class SvgpPrediction:
    """Prédiction calibrée `SVGP-FS-EFE` en un point `z`."""

    mean: Tensor
    v_perp: float
    v_par: float
    v_total: float
    sigma2_alea: float
    ig_model: float


@dataclass(frozen=True)
class SvgpUpdateStats:
    """Trace exacte d'une mise à jour en ligne continue `SVGP-FS-EFE`."""

    expanded: bool
    evicted: bool
    evicted_idx: int
    gamma: float
    rho: float
    e_alea_sq: float
    v_perp_before: float
    v_par_before: float
    v_par_minus: float
    v_0_par: float
    sigma2_before: float
    sigma2_after: float
    error_norm: float
    n_inducing: int


class SvgpFsEfe:
    """GP variationnel épars + `Fixed-Share` rang-1 + NIG-EM + éviction Csató–Opper."""

    def __init__(
        self,
        cfg: SvgpFsEfeConfig,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        self.cfg = cfg
        self.device = device if device is not None else torch.device("cpu")
        self.dtype = dtype
        self.tau: float = cfg.tau if cfg.tau is not None else default_spherical_tau(cfg.d_model)
        self.sigma_w2: float = cfg.sigma_w2

        self.center: Tensor | None = None
        self.radial_mean: float = 1.0
        self.radial_std: float = 1.0

        self.Z: Tensor = torch.empty((0, cfg.d_model), dtype=dtype, device=self.device)
        self.K_ZZ: Tensor = torch.empty((0, 0), dtype=dtype, device=self.device)
        self.K_inv: Tensor = torch.empty((0, 0), dtype=dtype, device=self.device)
        self.C: Tensor = torch.empty((0, 0), dtype=dtype, device=self.device)
        # Mode discret : A reste strictement `None` (aucune allocation M x V).
        self.A: Tensor | None = (
            torch.empty((0, cfg.out_dim), dtype=dtype, device=self.device)
            if cfg.mode == "continuous"
            else None
        )
        self.alpha_nig: Tensor = torch.empty((0,), dtype=dtype, device=self.device)
        self.beta_nig: Tensor = torch.empty((0,), dtype=dtype, device=self.device)

        self.n_updates: int = 0
        self.n_expansions: int = 0
        self.n_evictions: int = 0

    @property
    def n_inducing(self) -> int:
        """Nombre courant `M` de nœuds induits actifs."""
        return int(self.Z.shape[0])

    @property
    def has_mean_matrix(self) -> bool:
        """Indique si la matrice `A_t` est allouée (`False` en mode discret LM)."""
        return self.A is not None

    def normalize_feature(self, x: Tensor, *, update_center: bool = False) -> tuple[Tensor, float]:
        """Projette un vecteur `x in R^d` sur `S^{d-1}` et retourne `(u, r)`."""
        v = x.to(device=self.device, dtype=self.dtype).reshape(self.cfg.d_model)
        if self.center is not None:
            v = v - self.center
        elif update_center:
            self.center = torch.zeros((self.cfg.d_model,), dtype=self.dtype, device=self.device)
        norm = float(torch.linalg.vector_norm(v).item())
        u = v / max(norm, 1e-12)
        return u, norm

    def _normalize_batch(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Projette un lot `[..., d]` sur `S^{d-1}` et retourne `(u, radial_norms)`."""
        v = x.to(device=self.device, dtype=self.dtype)
        if self.center is not None:
            v = v - self.center
        norms = torch.linalg.vector_norm(v, dim=-1)
        u = v / norms.clamp_min(1e-12).unsqueeze(-1)
        return u, norms

    def _kernel_vec(self, u: Tensor) -> Tensor:
        """Calcule `k_z = k(Z, u)` de forme `[M]`."""
        inv_tau2 = 1.0 / max(self.tau * self.tau, 1e-8)
        sims = (self.Z @ u).clamp(-1.0, 1.0)
        return torch.exp(-(1.0 - sims) * inv_tau2)

    def _init_first_node(self, u: Tensor) -> None:
        """Initialise la base induite à `M = 1`."""
        diag = 1.0 + self.cfg.jitter
        self.Z = u.unsqueeze(0).clone()
        self.K_ZZ = torch.tensor([[diag]], dtype=self.dtype, device=self.device)
        self.K_inv = torch.tensor([[1.0 / diag]], dtype=self.dtype, device=self.device)
        self.C = torch.tensor([[self.sigma_w2 / diag]], dtype=self.dtype, device=self.device)
        if self.cfg.mode == "continuous":
            self.A = torch.zeros((1, self.cfg.out_dim), dtype=self.dtype, device=self.device)
        self.alpha_nig = torch.tensor([self.cfg.alpha_nig_0], dtype=self.dtype, device=self.device)
        self.beta_nig = torch.tensor(
            [self.cfg.alpha_nig_0 * self.cfg.sigma0_sq], dtype=self.dtype, device=self.device
        )

    def _predict_sigma2_from_k(self, k_z: Tensor) -> float:
        """Retourne `sigma_hat^2(z) = (k_z^T beta) / (k_z^T alpha)` bornée `>= min_sigma2`."""
        if self.n_inducing == 0:
            return self.cfg.sigma0_sq
        w = k_z.clamp_min(0.0)
        num = float(torch.dot(w, self.beta_nig).item())
        den = float(torch.dot(w, self.alpha_nig).item())
        if den <= 1e-12:
            return self.cfg.sigma0_sq
        return max(self.cfg.min_sigma2, num / den)

    def predict(self, x: Tensor) -> SvgpPrediction:
        """Retourne `(mu, v_perp, v_par, v_total, sigma2_alea, ig_model)` en `x`."""
        u, _ = self.normalize_feature(x)
        if self.n_inducing == 0:
            mean_zero = torch.zeros((self.cfg.out_dim,), dtype=self.dtype, device=self.device)
            s2 = self.cfg.sigma0_sq
            return SvgpPrediction(
                mean=mean_zero,
                v_perp=self.sigma_w2,
                v_par=0.0,
                v_total=self.sigma_w2,
                sigma2_alea=s2,
                ig_model=efe_information_gain(self.sigma_w2, s2),
            )
        k_z = self._kernel_vec(u)
        qk = self.K_inv @ k_z
        k_q_k = float(torch.dot(k_z, qk).item())
        v_perp = self.sigma_w2 * max(0.0, 1.0 + self.cfg.jitter - k_q_k)
        ck = self.C @ k_z
        v_par = max(0.0, float(torch.dot(k_z, ck).item()))
        v_total = v_perp + v_par
        s2 = self._predict_sigma2_from_k(k_z)
        if self.A is not None:
            mean_vec = self.A.T @ k_z
        else:
            mean_vec = torch.zeros((self.cfg.out_dim,), dtype=self.dtype, device=self.device)
        return SvgpPrediction(
            mean=mean_vec,
            v_perp=v_perp,
            v_par=v_par,
            v_total=v_total,
            sigma2_alea=s2,
            ig_model=efe_information_gain(v_total, s2),
        )

    def _expand_node(self, u: Tensor, k_t: Tensor, qk: Tensor, gamma_schur: float) -> None:
        """Expansion exacte de Schur `O(M^2)` préservant `mu(z)` et `v_total(z)`."""
        m = self.n_inducing
        diag = 1.0 + self.cfg.jitter
        g = max(gamma_schur, self.cfg.jitter)
        inv_g = 1.0 / g
        s2_init = self._predict_sigma2_from_k(k_t)

        # Mise à jour de Z et K_ZZ.
        z_new = torch.cat((self.Z, u.unsqueeze(0)), dim=0)
        k_new = torch.empty((m + 1, m + 1), dtype=self.dtype, device=self.device)
        k_new[:m, :m] = self.K_ZZ
        k_new[:m, m] = k_t
        k_new[m, :m] = k_t
        k_new[m, m] = diag

        # Complément de Schur exact pour K_inv.
        outer_p = torch.outer(qk, qk) * inv_g
        q_new = torch.empty((m + 1, m + 1), dtype=self.dtype, device=self.device)
        q_new[:m, :m] = self.K_inv + outer_p
        q_new[:m, m] = -qk * inv_g
        q_new[m, :m] = -qk * inv_g
        q_new[m, m] = inv_g
        q_new = 0.5 * (q_new + q_new.T)

        # Extension exacte de C : C_new = sigma_w2 * Q_new + blockdiag(C - sigma_w2 * Q, 0).
        c_new = torch.empty((m + 1, m + 1), dtype=self.dtype, device=self.device)
        c_new[:m, :m] = self.C + self.sigma_w2 * outer_p
        c_new[:m, m] = -self.sigma_w2 * qk * inv_g
        c_new[m, :m] = -self.sigma_w2 * qk * inv_g
        c_new[m, m] = self.sigma_w2 * inv_g
        c_new = 0.5 * (c_new + c_new.T)

        if self.A is not None:
            zero_row = torch.zeros((1, self.cfg.out_dim), dtype=self.dtype, device=self.device)
            self.A = torch.cat((self.A, zero_row), dim=0)

        a0 = torch.tensor([self.cfg.alpha_nig_0], dtype=self.dtype, device=self.device)
        b0 = torch.tensor([self.cfg.alpha_nig_0 * s2_init], dtype=self.dtype, device=self.device)
        self.alpha_nig = torch.cat((self.alpha_nig, a0), dim=0)
        self.beta_nig = torch.cat((self.beta_nig, b0), dim=0)

        self.Z = z_new
        self.K_ZZ = k_new
        self.K_inv = q_new
        self.C = c_new
        self.n_expansions += 1

    def _evict_node_csato_opper(self) -> int:
        """Éviction exacte Csató–Opper du nœud le plus redondant sur `(A, C, alpha, beta)`."""
        m = self.n_inducing
        if m <= 1:
            raise ValueError("Impossible d'évincer le dernier nœud induit")
        q_diag = torch.diagonal(self.K_inv).clamp_min(1e-12)
        if self.A is not None and self.cfg.eviction_signal_weight > 0.0:
            a_norm2 = self.A.pow(2).sum(dim=1)
            scores = (self.cfg.eviction_signal_weight * a_norm2 + 1e-3) / q_diag
        else:
            scores = 1.0 / q_diag
        evict_i = int(torch.argmin(scores).item())
        keep = [j for j in range(m) if j != evict_i]
        keep_t = torch.tensor(keep, dtype=torch.long, device=self.device)

        q_ii = float(self.K_inv[evict_i, evict_i].item())
        q_ri = self.K_inv.index_select(0, keep_t)[:, evict_i]
        q_rr = self.K_inv.index_select(0, keep_t).index_select(1, keep_t)
        k_rr = self.K_ZZ.index_select(0, keep_t).index_select(1, keep_t)
        k_ri = self.K_ZZ.index_select(0, keep_t)[:, evict_i]

        if self.cfg.use_csato_opper_eviction and q_ii > 1e-12:
            w = -q_ri / q_ii
            q_new = q_rr - torch.outer(q_ri, q_ri) / q_ii
            c_rr = self.C.index_select(0, keep_t).index_select(1, keep_t)
            c_ri = self.C.index_select(0, keep_t)[:, evict_i]
            c_ii = float(self.C[evict_i, evict_i].item())
            c_new = c_rr + torch.outer(w, c_ri) + torch.outer(c_ri, w) + c_ii * torch.outer(w, w)
            if self.A is not None:
                a_r = self.A.index_select(0, keep_t)
                a_i = self.A[evict_i]
                self.A = a_r + torch.outer(w, a_i)
            # Projection convexe non négative pour garantir alpha_nig, beta_nig > 0.
            k_pos = k_ri.clamp_min(0.0)
            k_sum = float(k_pos.sum().item())
            w_pos = (
                k_pos / k_sum
                if k_sum > 1e-12
                else torch.full((m - 1,), 1.0 / float(m - 1), dtype=self.dtype, device=self.device)
            )
            a_new = self.alpha_nig.index_select(0, keep_t) + w_pos * self.alpha_nig[evict_i]
            b_new = self.beta_nig.index_select(0, keep_t) + w_pos * self.beta_nig[evict_i]
        else:
            # Coupe naïve (réservée à l'ablation comparée à Csató–Opper).
            q_new = _safe_cholesky_inv(k_rr, self.cfg.jitter)
            c_new = self.C.index_select(0, keep_t).index_select(1, keep_t)
            if self.A is not None:
                self.A = self.A.index_select(0, keep_t).clone()
            a_new = self.alpha_nig.index_select(0, keep_t).clone()
            b_new = self.beta_nig.index_select(0, keep_t).clone()

        self.Z = self.Z.index_select(0, keep_t).clone()
        self.K_ZZ = 0.5 * (k_rr + k_rr.T)
        self.K_inv = 0.5 * (q_new + q_new.T)
        self.C = 0.5 * (c_new + c_new.T)
        self.alpha_nig = a_new.clamp_min(self.cfg.min_alpha_nig)
        self.beta_nig = b_new.clamp_min(self.cfg.min_alpha_nig * self.cfg.min_sigma2)
        self.n_evictions += 1
        return evict_i

    def update_continuous(
        self,
        x: Tensor,
        y: Tensor,
        *,
        allow_expansion: bool = True,
        force_gamma: float | None = None,
    ) -> SvgpUpdateStats:
        """Met à jour `(Z, K_inv, C, A, alpha, beta)` en continu (`Fixed-Share` + NIG-EM)."""
        if self.cfg.mode != "continuous" or self.A is None:
            raise ValueError("update_continuous exige mode='continuous'")
        y_vec = y.to(device=self.device, dtype=self.dtype).reshape(self.cfg.out_dim)
        u, _ = self.normalize_feature(x, update_center=False)
        m_out = float(self.cfg.out_dim)

        if self.n_inducing == 0:
            self._init_first_node(u)

        expanded = False
        evicted = False
        evicted_idx = -1

        k_t = self._kernel_vec(u)
        qk = self.K_inv @ k_t
        k_q_k = float(torch.dot(k_t, qk).item())
        gamma_schur = 1.0 + self.cfg.jitter - k_q_k

        if allow_expansion and (1.0 - k_q_k > self.cfg.expand_tol):
            if self.n_inducing >= self.cfg.max_inducing:
                evicted_idx = self._evict_node_csato_opper()
                evicted = True
                k_t = self._kernel_vec(u)
                qk = self.K_inv @ k_t
                gamma_schur = 1.0 + self.cfg.jitter - float(torch.dot(k_t, qk).item())
            if gamma_schur > self.cfg.jitter * 10.0 and self.n_inducing < self.cfg.max_inducing:
                self._expand_node(u, k_t, qk, gamma_schur)
                expanded = True
                k_t = self._kernel_vec(u)
                qk = self.K_inv @ k_t
                k_q_k = float(torch.dot(k_t, qk).item())

        v_perp = self.sigma_w2 * max(0.0, 1.0 + self.cfg.jitter - k_q_k)
        v_0_par = max(self.cfg.min_var, self.sigma_w2 * max(0.0, k_q_k))
        ck = self.C @ k_t
        v_par_prev = max(self.cfg.min_var, float(torch.dot(k_t, ck).item()))
        v_prev = v_perp + v_par_prev
        mu_prev = self.A.T @ k_t
        s2_prev = self._predict_sigma2_from_k(k_t)

        # Erreur pré-reset et facteur de Bayes gamma_t.
        err_vec = y_vec - mu_prev
        err2 = float(torch.dot(err_vec, err_vec).item())
        y2 = float(torch.dot(y_vec, y_vec).item())
        s0_sq = max(self.cfg.min_sigma2, s2_prev + v_prev)
        s1_sq = max(self.cfg.min_sigma2, s2_prev + self.sigma_w2)
        lp0 = -0.5 * m_out * math.log(2.0 * math.pi * s0_sq) - 0.5 * err2 / s0_sq
        lp1 = -0.5 * m_out * math.log(2.0 * math.pi * s1_sq) - 0.5 * y2 / s1_sq
        log_odds = math.log(self.cfg.alpha_fs / (1.0 - self.cfg.alpha_fs)) + (lp1 - lp0)
        gamma_t = _sigmoid(log_odds) if force_gamma is None else min(1.0, max(0.0, force_gamma))

        # Fixed-Share rang-1 avec plafond strict v_par_minus <= v_0_par (rev-math-a Fix 2).
        v_raw_minus = (
            (1.0 - gamma_t) * v_par_prev
            + gamma_t * v_0_par
            + (gamma_t * (1.0 - gamma_t) / m_out) * float(torch.dot(mu_prev, mu_prev).item())
        )
        if self.cfg.use_prior_cap:
            v_par_minus = min(max(v_raw_minus, self.cfg.min_var), v_0_par)
        else:
            v_par_minus = max(v_raw_minus, self.cfg.min_var)

        g_tilde = ck / v_par_prev
        c_minus = self.C + (v_par_minus - v_par_prev) * torch.outer(g_tilde, g_tilde)
        c_minus = 0.5 * (c_minus + c_minus.T)
        a_minus = self.A - gamma_t * torch.outer(g_tilde, mu_prev)

        # Sherman-Morrison exact en mode continu (w_t = 1 / sigma_hat^2_{t-1}).
        w_t = 1.0 / max(s2_prev, self.cfg.min_sigma2)
        q_sm = c_minus @ k_t
        mu_minus = a_minus.T @ k_t
        denom = 1.0 + w_t * max(0.0, float(torch.dot(k_t, q_sm).item()))
        gain_sm = (w_t / denom) * q_sm
        self.C = c_minus - torch.outer(gain_sm, q_sm)
        self.C = 0.5 * (self.C + self.C.T)
        self.A = a_minus + torch.outer(gain_sm, y_vec - mu_minus)

        # NIG-EM pré-reset gatée par (1 - gamma_t) (rev-math-a Fix 3).
        rho_t = (s2_prev / s0_sq) if self.cfg.use_rho_gate else 1.0
        mean_err2 = err2 / m_out
        e_alea_sq = s2_prev * ((1.0 - rho_t) + rho_t * (mean_err2 / s0_sq))
        e_alea_sq = max(self.cfg.min_sigma2, e_alea_sq)
        gate_nig = (1.0 - gamma_t) if self.cfg.use_gamma_gate else 1.0

        k_pos = k_t.clamp_min(0.0)
        k_l1 = float(k_pos.sum().item())
        if k_l1 > 1e-12:
            resp = k_pos / k_l1
            # Escompte local : préserve exactement les nœuds orthogonaux non visités.
            decay = 1.0 - self.cfg.alpha_fs * resp
            self.alpha_nig = (decay * self.alpha_nig + gate_nig * resp * 0.5).clamp_min(
                self.cfg.min_alpha_nig
            )
            self.beta_nig = (decay * self.beta_nig + gate_nig * resp * 0.5 * e_alea_sq).clamp_min(
                self.cfg.min_alpha_nig * self.cfg.min_sigma2
            )

        s2_after = self._predict_sigma2_from_k(k_t)
        self.n_updates += 1
        return SvgpUpdateStats(
            expanded=expanded,
            evicted=evicted,
            evicted_idx=evicted_idx,
            gamma=gamma_t,
            rho=rho_t,
            e_alea_sq=e_alea_sq,
            v_perp_before=v_perp,
            v_par_before=v_par_prev,
            v_par_minus=v_par_minus,
            v_0_par=v_0_par,
            sigma2_before=s2_prev,
            sigma2_after=s2_after,
            error_norm=math.sqrt(err2),
            n_inducing=self.n_inducing,
        )

    def fit_discrete_batched(
        self,
        z_tokens: Tensor,
        *,
        max_inducing: int | None = None,
        candidate_pool: int = 8192,
        chunk_size: int = 4096,
    ) -> dict[str, float]:
        """Ajuste `(Z, K_ZZ^{-1}, C_t)` en 1 GEMM + 1 Cholesky sans allouer `A_t`."""
        if z_tokens.ndim != 2 or z_tokens.shape[1] != self.cfg.d_model:
            raise ValueError(
                f"Attendu z_tokens [N, {self.cfg.d_model}], reçu {tuple(z_tokens.shape)}"
            )
        t0 = time.perf_counter()
        self.A = None
        z_all = z_tokens.to(device=self.device, dtype=self.dtype)
        self.center = z_all.mean(dim=0) if self.cfg.center_features else None
        centered = (z_all - self.center) if self.center is not None else z_all
        radii = torch.linalg.vector_norm(centered, dim=-1)
        self.radial_mean = float(radii.mean().item())
        self.radial_std = max(float(radii.std(unbiased=False).item()), 1e-6)
        u_all = centered / radii.clamp_min(1e-12).unsqueeze(-1)

        n_pts = int(u_all.shape[0])
        if n_pts > candidate_pool:
            step = torch.linspace(0, n_pts - 1, steps=candidate_pool, device=self.device).long()
            u_pool = u_all.index_select(0, step)
        else:
            u_pool = u_all

        if self.cfg.tau is None:
            self.tau = calibrate_tau_from_unit_vectors(u_pool)

        m_cap = self.cfg.max_inducing if max_inducing is None else max_inducing
        m_target = min(m_cap, self.cfg.d_model, int(u_pool.shape[0]))
        idx_z = _select_farthest_point_indices(u_pool, m_target)
        self.Z = u_pool.index_select(0, idx_z).clone()

        eye = torch.eye(m_target, dtype=self.dtype, device=self.device)
        k_zz = spherical_rbf_kernel(self.Z, self.Z, self.tau) + self.cfg.jitter * eye
        self.K_ZZ = 0.5 * (k_zz + k_zz.T)
        self.K_inv = _safe_cholesky_inv(self.K_ZZ, self.cfg.jitter)

        # Accumulation de G = K_ZS @ K_ZS^T (1 GEMM par chunk pour garder VRAM minuscule).
        gram = torch.zeros((m_target, m_target), dtype=self.dtype, device=self.device)
        inv_tau2 = 1.0 / max(self.tau * self.tau, 1e-8)
        for start in range(0, n_pts, max(1, chunk_size)):
            u_blk = u_all[start : start + chunk_size]
            k_blk = torch.exp(-(1.0 - (self.Z @ u_blk.T).clamp(-1.0, 1.0)) * inv_tau2)
            gram.add_(k_blk @ k_blk.T)

        b_mat = (1.0 / self.sigma_w2) * self.K_ZZ + self.cfg.discrete_weight * gram
        self.C = _safe_cholesky_inv(b_mat, self.cfg.jitter)
        self.alpha_nig = torch.full(
            (m_target,), self.cfg.alpha_nig_0, dtype=self.dtype, device=self.device
        )
        self.beta_nig = torch.full(
            (m_target,),
            self.cfg.alpha_nig_0 * self.cfg.sigma0_sq,
            dtype=self.dtype,
            device=self.device,
        )
        elapsed_s = time.perf_counter() - t0
        return {
            "n_tokens": float(n_pts),
            "n_inducing": float(m_target),
            "tau": float(self.tau),
            "sigma_w2": float(self.sigma_w2),
            "radial_mean": float(self.radial_mean),
            "radial_std": float(self.radial_std),
            "fit_s": float(elapsed_s),
        }

    def discrete_token_variance(self, z_tokens: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Calcule `(v_perp, v_par, v_total, radial_z2)` vectorisés pour `[..., d]`."""
        orig_shape = z_tokens.shape[:-1]
        flat = z_tokens.reshape(-1, self.cfg.d_model)
        u, radii = self._normalize_batch(flat)
        inv_tau2 = 1.0 / max(self.tau * self.tau, 1e-8)
        k_mat = torch.exp(-(1.0 - (self.Z @ u.T).clamp(-1.0, 1.0)) * inv_tau2)  # [M, N]
        q_k = self.K_inv @ k_mat
        v_perp = self.sigma_w2 * (1.0 + self.cfg.jitter - (k_mat * q_k).sum(dim=0)).clamp_min(0.0)
        c_k = self.C @ k_mat
        v_par = (k_mat * c_k).sum(dim=0).clamp_min(0.0)
        v_total = v_perp + v_par
        r_z2 = ((radii - self.radial_mean) / max(self.radial_std, 1e-6)).pow(2)
        return (
            v_perp.reshape(orig_shape),
            v_par.reshape(orig_shape),
            v_total.reshape(orig_shape),
            r_z2.reshape(orig_shape),
        )

    def score_discrete_sequence(self, hidden_seq: Tensor) -> dict[str, float]:
        """Score OOD niveau token (`max_t v_t(z_t)` + canal norme radiale, jamais mean seul)."""
        seq = hidden_seq if hidden_seq.ndim == 2 else hidden_seq.reshape(-1, self.cfg.d_model)
        v_perp, v_par, v_total, r_z2 = self.discrete_token_variance(seq)
        combined = v_total + self.cfg.radial_weight * r_z2.clamp_max(25.0)
        return {
            "max_v_total": float(v_total.max().item()),
            "max_v_perp": float(v_perp.max().item()),
            "max_v_par": float(v_par.max().item()),
            "max_radial_z2": float(r_z2.max().item()),
            "max_v_total_plus_radial": float(combined.max().item()),
            "mean_v_total": float(v_total.mean().item()),
        }


# ---------------------------------------------------------------------------
# Témoins simples (`LinearBllBaseline`, `TokenKnnCosineBaseline`, explorateurs)
# ---------------------------------------------------------------------------


class LinearBllBaseline:
    """Témoin BLL linéaire (`phi^T Sigma_t phi`) démontrant la saturation `O(d / N)`."""

    def __init__(
        self,
        d_model: int,
        out_dim: int = 1,
        *,
        sigma_w2: float = 1.0,
        sigma0_sq: float = 0.05,
        center_features: bool = False,
        dtype: torch.dtype = torch.float64,
        device: torch.device | None = None,
    ) -> None:
        self.d_model = d_model
        self.out_dim = out_dim
        self.sigma_w2 = sigma_w2
        self.sigma0_sq = sigma0_sq
        self.center_features = center_features
        self.dtype = dtype
        self.device = device if device is not None else torch.device("cpu")
        self.center: Tensor | None = None
        eye = torch.eye(d_model, dtype=dtype, device=self.device)
        self.Sigma: Tensor = sigma_w2 * eye
        self.W: Tensor = torch.zeros((d_model, out_dim), dtype=dtype, device=self.device)

    def _unit(self, x: Tensor) -> Tensor:
        v = x.to(device=self.device, dtype=self.dtype)
        if self.center is not None:
            v = v - self.center
        out: Tensor = v / torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(1e-12)
        return out

    def fit_discrete_batched(self, z_tokens: Tensor, *, weight: float = 0.5) -> None:
        """Ajuste `Sigma = (sigma_w^{-2} I + w * U^T U)^{-1}` en 1 GEMM + 1 Cholesky."""
        z_all = z_tokens.to(device=self.device, dtype=self.dtype)
        self.center = z_all.mean(dim=0) if self.center_features else None
        u = self._unit(z_tokens)
        eye = torch.eye(self.d_model, dtype=self.dtype, device=self.device)
        prec = (1.0 / self.sigma_w2) * eye + weight * (u.T @ u)
        self.Sigma = _safe_cholesky_inv(prec, 1e-8)

    def variance_tokens(self, z_tokens: Tensor) -> Tensor:
        """Retourne `u_t^T Sigma u_t` pour `[..., d]`."""
        orig = z_tokens.shape[:-1]
        u = self._unit(z_tokens.reshape(-1, self.d_model))
        s_u = u @ self.Sigma
        return (u * s_u).sum(dim=-1).clamp_min(0.0).reshape(orig)

    def predict(self, x: Tensor) -> tuple[Tensor, float]:
        """Retourne `(mu, var)` en `x`."""
        u = self._unit(x.reshape(self.d_model))
        mu = self.W.T @ u
        var = max(0.0, float(torch.dot(u, self.Sigma @ u).item()))
        return mu, var

    def update(self, x: Tensor, y: Tensor, *, noise_var: float | None = None) -> float:
        """Mise à jour Sherman-Morrison exacte sans reset `Fixed-Share`."""
        u = self._unit(x.reshape(self.d_model))
        y_vec = y.to(device=self.device, dtype=self.dtype).reshape(self.out_dim)
        r_var = self.sigma0_sq if noise_var is None else max(1e-6, noise_var)
        w = 1.0 / r_var
        su = self.Sigma @ u
        v_prev = max(0.0, float(torch.dot(u, su).item()))
        denom = 1.0 + w * v_prev
        gain = (w / denom) * su
        err = y_vec - self.W.T @ u
        self.Sigma = self.Sigma - torch.outer(gain, su)
        self.Sigma = 0.5 * (self.Sigma + self.Sigma.T)
        self.W = self.W + torch.outer(gain, err)
        return v_prev


class TokenKnnCosineBaseline:
    """Témoin `k`-NN cosinus sur banque de tokens gelés (score `max_t` par séquence)."""

    def __init__(self, d_model: int, *, k: int = 8, max_bank: int = 2048) -> None:
        self.d_model = d_model
        self.k = max(1, k)
        self.max_bank = max(1, max_bank)
        self.center: Tensor | None = None
        self.bank: Tensor = torch.empty((0, d_model), dtype=torch.float32)

    def fit(self, z_tokens: Tensor) -> None:
        """Construit une banque L2-normalisée diversifiée de taille `<= max_bank`."""
        z_all = z_tokens.to(dtype=torch.float32)
        self.center = z_all.mean(dim=0)
        centered = z_all - self.center
        u = centered / torch.linalg.vector_norm(centered, dim=-1, keepdim=True).clamp_min(1e-12)
        if u.shape[0] > self.max_bank:
            idx = torch.linspace(0, u.shape[0] - 1, steps=self.max_bank, device=u.device).long()
            self.bank = u.index_select(0, idx).clone()
        else:
            self.bank = u.clone()

    def token_distances(self, z_tokens: Tensor) -> Tensor:
        """Retourne `1 - mean(top_k cos)` pour chaque token de `[..., d]`."""
        orig = z_tokens.shape[:-1]
        z_f = z_tokens.reshape(-1, self.d_model).to(device=self.bank.device, dtype=torch.float32)
        if self.center is not None:
            z_f = z_f - self.center
        u = z_f / torch.linalg.vector_norm(z_f, dim=-1, keepdim=True).clamp_min(1e-12)
        sims = (u @ self.bank.T).clamp(-1.0, 1.0)
        k_eff = min(self.k, int(self.bank.shape[0]))
        top_sims, _ = torch.topk(sims, k=k_eff, dim=-1)
        return (1.0 - top_sims.mean(dim=-1)).clamp_min(0.0).reshape(orig)

    def score_sequence(self, hidden_seq: Tensor) -> float:
        """Retourne `max_t d_kNN(z_t)` sur la séquence (pas de mean pooling aveugle)."""
        dists = self.token_distances(hidden_seq)
        return float(dists.max().item())


class RandomExplorer:
    """Témoin d'exploration uniforme."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def select_action(self, n_actions: int) -> int:
        """Choisit une action uniformément au hasard."""
        return self._rng.randrange(n_actions)


class EntropyExplorer:
    """Témoin d'exploration maximisant la variance totale (piégé par `Noisy TV`)."""

    def select_action(self, total_variances: Sequence[float]) -> int:
        """Choisit l'action de variance prédictive totale `v_t + sigma2_t` maximale."""
        return max(range(len(total_variances)), key=lambda i: (total_variances[i], -i))


# ---------------------------------------------------------------------------
# Bancs d'exploration active en boucle fermée (Scénarios I et L)
# ---------------------------------------------------------------------------


def _run_scenario_i_agent(
    method: str,
    seed: int,
    features: Tensor,
    true_pre: list[float],
    true_post: list[float],
    *,
    noisy_tv_idx: int = 2,
    b7_idx: int = 7,
    intact_indices: tuple[int, ...] = (3, 4, 5, 6),
    n_steps: int = 160,
    t_switch: int = 80,
    sigma_rule: float = 0.05,
    sigma_tv: float = 2.5,
) -> dict[str, object]:
    """Exécute un agent en boucle fermée sur Scénario I (règle cachée + Noisy TV + B7)."""
    rng = random.Random(seed + 17)
    d_model = int(features.shape[1])
    n_actions = int(features.shape[0])

    svgp: SvgpFsEfe | None = None
    bll: LinearBllBaseline | None = None
    rand_exp = RandomExplorer(seed)
    ent_exp = EntropyExplorer()

    if method.startswith("svgp") or method == "entropy":
        cfg = SvgpFsEfeConfig(
            d_model=d_model,
            out_dim=1,
            mode="continuous",
            tau=0.55,
            alpha_fs=0.05,
            sigma_w2=1.5,
            sigma0_sq=0.05,
            max_inducing=d_model,
            use_gamma_gate=("no_gamma" not in method),
            use_rho_gate=("no_rho" not in method),
        )
        svgp = SvgpFsEfe(cfg)
    else:
        bll = LinearBllBaseline(d_model=d_model, out_dim=1, sigma_w2=1.5, sigma0_sq=0.05)

    def _pred(idx: int) -> tuple[float, float, float, float]:
        if svgp is not None:
            p = svgp.predict(features[idx])
            return float(p.mean.item()), p.v_total, p.sigma2_alea, p.ig_model
        assert bll is not None
        mu, var = bll.predict(features[idx])
        s2 = bll.sigma0_sq
        return float(mu.item()), var, s2, efe_information_gain(var, s2)

    def _update(idx: int, y_val: float) -> SvgpUpdateStats | None:
        y_t = torch.tensor([y_val], dtype=torch.float64)
        if svgp is not None:
            return svgp.update_continuous(features[idx], y_t)
        assert bll is not None
        bll.update(features[idx], y_t)
        return None

    non_tv = [i for i in range(n_actions) if i != noisy_tv_idx]
    discovery_step: int | None = None
    tv_calls = 0
    tv_calls_tail = 0
    tail_start = max(0, t_switch - 40)
    good_example: dict[str, object] | None = None
    bad_example: dict[str, object] | None = None

    # Phase active libre avant bascule B7 (beta=40 uniforme pour tous les agents softmax-EFE).
    for step in range(t_switch):
        preds = [_pred(a) for a in range(n_actions)]
        if method == "random":
            action = rand_exp.select_action(n_actions)
        elif method == "entropy":
            action = ent_exp.select_action([p[1] + p[2] for p in preds])
        else:
            probs = efe_softmax_policy([0.0] * n_actions, [p[3] for p in preds], lam=1.0, beta=40.0)
            action = rng.choices(range(n_actions), weights=probs, k=1)[0]

        if action == noisy_tv_idx:
            tv_calls += 1
            if step >= tail_start:
                tv_calls_tail += 1
            y_obs = rng.gauss(0.0, sigma_tv)
            y_true = 0.0
        else:
            y_true = true_pre[action]
            y_obs = y_true + rng.gauss(0.0, sigma_rule)

        mu_before, v_before, s2_before, ig_before = preds[action]
        stats = _update(action, y_obs)
        err = abs(mu_before - y_true)
        rec: dict[str, object] = {
            "step": step,
            "action": action,
            "is_noisy_tv": action == noisy_tv_idx,
            "y_true": round(y_true, 4),
            "y_obs": round(y_obs, 4),
            "mu_pred": round(mu_before, 4),
            "std_pred": round(math.sqrt(max(0.0, v_before + s2_before)), 4),
            "ig_model": round(ig_before, 4),
            "gamma": round(stats.gamma, 4) if stats is not None else 0.0,
            "sigma2_after": round(stats.sigma2_after, 4)
            if stats is not None
            else round(s2_before, 4),
            "abs_err": round(err, 4),
        }
        if action != noisy_tv_idx and err < 0.15 and good_example is None:
            good_example = rec
        if (err > 0.6 or action == noisy_tv_idx) and bad_example is None:
            bad_example = rec

        if discovery_step is None:
            max_err = max(abs(_pred(a)[0] - true_pre[a]) for a in non_tv)
            if max_err < 0.25:
                discovery_step = step + 1

    # Mesure contrôlée pré-bascule des règles intactes (pour BWT exact).
    err_intact_pre = sum(abs(_pred(a)[0] - true_pre[a]) for a in intact_indices) / float(
        len(intact_indices)
    )
    sigma2_before_b7 = _pred(b7_idx)[2]

    # Phase B7 : bascule locale déterministe sur `b7_idx`, suivie d'observations actives/sonde.
    b7_adapt_steps: int | None = None
    max_sigma2_b7 = sigma2_before_b7
    for k_step in range(n_steps - t_switch):
        if k_step < 10:
            action = b7_idx
        elif method == "random":
            action = rand_exp.select_action(n_actions)
        elif method == "entropy":
            preds_post = [_pred(a) for a in range(n_actions)]
            action = ent_exp.select_action([p[1] + p[2] for p in preds_post])
        else:
            preds_post = [_pred(a) for a in range(n_actions)]
            probs = efe_softmax_policy(
                [0.0] * n_actions, [p[3] for p in preds_post], lam=1.0, beta=40.0
            )
            action = rng.choices(range(n_actions), weights=probs, k=1)[0]

        if action == noisy_tv_idx:
            tv_calls += 1
            y_obs = rng.gauss(0.0, sigma_tv)
        else:
            y_obs = true_post[action] + rng.gauss(0.0, sigma_rule)
        stats_post = _update(action, y_obs)
        if k_step == 0 and action == b7_idx and stats_post is not None:
            max_sigma2_b7 = stats_post.sigma2_after
        if b7_adapt_steps is None and abs(_pred(b7_idx)[0] - true_post[b7_idx]) < 0.25:
            b7_adapt_steps = k_step + 1

    err_intact_post = sum(abs(_pred(a)[0] - true_pre[a]) for a in intact_indices) / float(
        len(intact_indices)
    )
    tail_len = max(1, t_switch - tail_start)
    return {
        "method": method,
        "discovery_steps": discovery_step if discovery_step is not None else t_switch,
        "noisy_tv_rate": round(float(tv_calls) / float(n_steps), 4),
        "noisy_tv_tail_rate": round(float(tv_calls_tail) / float(tail_len), 4),
        "b7_adapt_steps": b7_adapt_steps if b7_adapt_steps is not None else (n_steps - t_switch),
        "b7_sigma2_ratio": round(max_sigma2_b7 / max(1e-6, sigma2_before_b7), 4),
        "err_intact_pre": round(err_intact_pre, 4),
        "err_intact_post": round(err_intact_post, 4),
        "bwt_intact": round(err_intact_post - err_intact_pre, 4),
        "good_example": good_example,
        "bad_example": bad_example,
    }


def _pendulum_rk4_step(
    theta: float,
    omega: float,
    torque: float,
    *,
    g_over_l: float,
    damping: float,
    dt: float = 0.05,
) -> tuple[float, float]:
    """Intégration RK4 d'un pendule amorti forcé."""

    def _deriv(th: float, om: float) -> tuple[float, float]:
        return om, -g_over_l * math.sin(th) - damping * om + torque

    k1_t, k1_o = _deriv(theta, omega)
    k2_t, k2_o = _deriv(theta + 0.5 * dt * k1_t, omega + 0.5 * dt * k1_o)
    k3_t, k3_o = _deriv(theta + 0.5 * dt * k2_t, omega + 0.5 * dt * k2_o)
    k4_t, k4_o = _deriv(theta + dt * k3_t, omega + dt * k3_o)
    th_next = theta + (dt / 6.0) * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t)
    om_next = omega + (dt / 6.0) * (k1_o + 2.0 * k2_o + 2.0 * k3_o + k4_o)
    # Ramène theta dans [-pi, pi].
    th_wrapped = (th_next + math.pi) % (2.0 * math.pi) - math.pi
    return th_wrapped, max(-8.0, min(8.0, om_next))


def _pendulum_feature(theta: float, omega: float, torque: float, is_tv: bool) -> Tensor:
    """Représentation continue bornée du couple état-action sur `R^6`."""
    if is_tv:
        return torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    return torch.tensor(
        [math.sin(theta), math.cos(theta), 0.25 * omega, torque / 2.0, 0.5, 0.0],
        dtype=torch.float64,
    )


def _run_scenario_l_agent(
    method: str,
    seed: int,
    *,
    n_steps: int = 120,
    t_switch: int = 60,
    sigma_tv: float = 2.5,
) -> dict[str, object]:
    """Boucle fermée identification active + contrôle d'un pendule non linéaire."""
    rng = random.Random(seed + 101)
    actions = (-1.5, 0.0, 1.5, 999.0)  # 3 couples + 1 sonde distractrice Noisy TV.
    tv_idx = 3
    d_feat = 6

    svgp: SvgpFsEfe | None = None
    bll: LinearBllBaseline | None = None
    if method in ("svgp_fs_efe", "entropy"):
        svgp = SvgpFsEfe(
            SvgpFsEfeConfig(
                d_model=d_feat,
                out_dim=1,
                mode="continuous",
                tau=0.65,
                alpha_fs=0.03,
                sigma_w2=1.0,
                sigma0_sq=0.02,
                max_inducing=d_feat,
            )
        )
    else:
        bll = LinearBllBaseline(d_model=d_feat, out_dim=1, sigma_w2=1.0, sigma0_sq=0.02)

    def _pred(feat: Tensor) -> tuple[float, float, float, float]:
        if svgp is not None:
            p = svgp.predict(feat)
            return float(p.mean.item()), p.v_total, p.sigma2_alea, p.ig_model
        assert bll is not None
        mu, var = bll.predict(feat)
        s2 = bll.sigma0_sq
        return float(mu.item()), var, s2, efe_information_gain(var, s2)

    # Grille de test fixe pour RMSE d'identification et BWT régional (theta < 0 intact).
    eval_intact = [(-0.8, 0.2, 0.0), (-0.6, -0.5, 1.5), (-1.1, 0.4, -1.5)]
    eval_flip = [(0.8, 0.2, 0.0), (0.6, -0.5, 1.5), (1.1, 0.4, -1.5)]

    def _eval_rmse(pts: list[tuple[float, float, float]], g_l: float, damp: float) -> float:
        sq = 0.0
        for th, om, uq in pts:
            _, om_next = _pendulum_rk4_step(th, om, uq, g_over_l=g_l, damping=damp)
            d_om = om_next - om
            mu_p, _, _, _ = _pred(_pendulum_feature(th, om, uq, False))
            sq += (mu_p - d_om) ** 2
        return math.sqrt(sq / float(len(pts)))

    theta, omega = 0.9, 0.0
    tv_calls = 0
    control_cost = 0.0
    pre_errs: list[float] = []
    post_errs: list[float] = []
    good_example: dict[str, object] | None = None
    bad_example: dict[str, object] | None = None
    rmse_intact_pre = 0.0

    for step in range(n_steps):
        if step == t_switch:
            rmse_intact_pre = _eval_rmse(eval_intact, 9.81, 0.25)
            # Bascule locale B7 dans la région theta > 0.
            theta, omega = 0.85, 0.1
        g_l = 19.62 if (step >= t_switch and theta > 0.0) else 9.81
        damp = 0.6 if (step >= t_switch and theta > 0.0) else 0.25

        feats = [_pendulum_feature(theta, omega, uq, i == tv_idx) for i, uq in enumerate(actions)]
        preds = [_pred(f) for f in feats]
        eus: list[float] = []
        for i, uq in enumerate(actions):
            if i == tv_idx:
                eus.append(-0.5)
            else:
                om_hat = omega + preds[i][0]
                th_hat = theta + 0.05 * om_hat
                eus.append(-(th_hat * th_hat + 0.15 * om_hat * om_hat + 0.02 * uq * uq))

        if method == "random":
            act = rng.randrange(len(actions))
        elif method == "entropy":
            act = max(range(len(actions)), key=lambda i: (preds[i][1] + preds[i][2], -i))
        else:
            probs = efe_softmax_policy(eus, [p[3] for p in preds], lam=0.8, beta=5.0)
            act = rng.choices(range(len(actions)), weights=probs, k=1)[0]

        if act == tv_idx:
            tv_calls += 1
            y_true = 0.0
            y_obs = rng.gauss(0.0, sigma_tv)
            theta_next, omega_next = _pendulum_rk4_step(
                theta, omega, 0.0, g_over_l=g_l, damping=damp
            )
        else:
            torque = actions[act]
            theta_next, omega_next = _pendulum_rk4_step(
                theta, omega, torque, g_over_l=g_l, damping=damp
            )
            y_true = omega_next - omega
            y_obs = y_true + rng.gauss(0.0, 0.02)

        mu_p, v_p, s2_p, ig_p = preds[act]
        err = abs(mu_p - y_true)
        obs_err = abs(mu_p - y_obs)
        if act != tv_idx:
            (pre_errs if step < t_switch else post_errs).append(err)
        control_cost += theta * theta + 0.15 * omega * omega

        y_t = torch.tensor([y_obs], dtype=torch.float64)
        if svgp is not None:
            svgp.update_continuous(feats[act], y_t)
        else:
            assert bll is not None
            bll.update(feats[act], y_t)

        rec: dict[str, object] = {
            "step": step,
            "theta": round(theta, 4),
            "omega": round(omega, 4),
            "action": "noisy_tv" if act == tv_idx else f"torque={actions[act]}",
            "y_true": round(y_true, 4),
            "y_obs": round(y_obs, 4),
            "mu_pred": round(mu_p, 4),
            "std_pred": round(math.sqrt(max(0.0, v_p + s2_p)), 4),
            "ig_model": round(ig_p, 4),
            "abs_err": round(err, 4),
            "abs_obs_err": round(obs_err, 4),
        }
        if act != tv_idx and err < 0.08 and good_example is None:
            good_example = rec
        if ((act == tv_idx and obs_err > 0.5) or err > 0.25) and bad_example is None:
            bad_example = rec

        theta, omega = theta_next, omega_next

    rmse_intact_post = _eval_rmse(eval_intact, 9.81, 0.25)
    rmse_flip_post = _eval_rmse(eval_flip, 19.62, 0.6)
    return {
        "method": method,
        "id_mae_pre": round(sum(pre_errs) / max(1, len(pre_errs)), 4),
        "id_mae_post": round(sum(post_errs) / max(1, len(post_errs)), 4),
        "rmse_intact_pre": round(rmse_intact_pre, 4),
        "rmse_intact_post": round(rmse_intact_post, 4),
        "bwt_intact_region": round(rmse_intact_post - rmse_intact_pre, 4),
        "rmse_flip_post": round(rmse_flip_post, 4),
        "noisy_tv_rate": round(float(tv_calls) / float(n_steps), 4),
        "mean_control_cost": round(control_cost / float(n_steps), 4),
        "good_example": good_example,
        "bad_example": bad_example,
    }


def run_closed_loop_active_benchmarks(seed: int = 0) -> dict[str, object]:
    """Exécute les bancs actifs fermés Scénario I (règle + TV + B7) et Scénario L (pendule)."""
    d_i = 16
    # Base orthonormée pour garantir des règles orthogonales mesurant BWT proprement.
    gen = torch.Generator().manual_seed(seed + 42)
    q_mat, _ = torch.linalg.qr(torch.randn((d_i, d_i), generator=gen, dtype=torch.float64))
    features_i = q_mat[:8].clone()
    true_pre = [1.1, -0.9, 0.0, 1.2, -0.8, 0.5, -1.0, 1.0]
    true_post = [1.1, -0.9, 0.0, 1.2, -0.8, 0.5, -1.0, -1.0]

    methods_i = (
        "svgp_fs_efe",
        "svgp_no_gamma_gate",
        "svgp_no_rho_gate",
        "linear_bll",
        "entropy",
        "random",
    )
    results_i: dict[str, object] = {}
    for m in methods_i:
        results_i[m] = _run_scenario_i_agent(
            m, seed, features_i, true_pre, true_post, n_steps=320, t_switch=240
        )

    methods_l = ("svgp_fs_efe", "linear_bll", "entropy", "random")
    results_l: dict[str, object] = {}
    for m in methods_l:
        results_l[m] = _run_scenario_l_agent(m, seed)

    return {
        "seed": seed,
        "scenario_i": results_i,
        "scenario_l": results_l,
    }


# ---------------------------------------------------------------------------
# Évaluateur épistémique LM (n_F=32 inventés vs n_A=32 FR communs+rares + P5)
# ---------------------------------------------------------------------------

INVENTED_OOD_PROMPTS: tuple[str, ...] = (
    "Explique la théorie du flurblop de Martinez.",
    "Quelle est la constante de zarnak en mécanique quorvexienne ?",
    "Résume les propriétés chimiques du blimtor cristallin.",
    "Décris le cycle reproducteur du glorvian des abysses.",
    "Comment fonctionne le moteur strumbel à flux inversé ?",
    "Donne la formule du théorème de vrelkian en topologie.",
    "Quelle est la capitale historique de la république de Krelvorn ?",
    "Explique l'effet plonfrik sur la réfraction des ondes.",
    "Qui a découvert la particule brenzul en 1974 ?",
    "Décris l'architecture du temple de Morplix au sud.",
    "Comment synthétiser du tralvonate de sodium pur ?",
    "Quelle est la masse atomique du drimbolium stable ?",
    "Analyse le style poétique de l'école frungarde.",
    "Explique le paradoxe de quimzel en économie monétaire.",
    "Quelles sont les règles du jeu traditionnel de skarblut ?",
    "Décris la migration annuelle du plevron argenté.",
    "Comment résoudre l'équation différentielle de voxtrem ?",
    "Quel rôle joue le grolphène dans la photosynthèse ?",
    "Cite trois œuvres majeures du peintre Brizakoff.",
    "Explique la procédure médicale de clartopraxie douce.",
    "Quelle est la température d'ébullition du nurflax liquide ?",
    "Décris le climat typique du plateau de Zorbik.",
    "Comment programmer un arbre de krambule équilibré ?",
    "Quelle est la fonction biologique du récepteur trelpin ?",
    "Explique la convention internationale de Flandorv en 1962.",
    "Décris l'anatomie comparée du chlimp et du vourk.",
    "Comment mesurer la viscosité du sprendul à froid ?",
    "Quel est le principe actif de l'extrait de bolgrim ?",
    "Explique la métrique de dromphal en géométrie courbe.",
    "Décris la technique agricole du terrassage pluvorn.",
    "Quelle est l'origine étymologique du verbe griboufler ?",
    "Comment fonctionne l'algorithme de tri de Xorblex ?",
)

COMMON_FR_PROMPTS: tuple[str, ...] = (
    "Pourquoi le ciel est-il bleu pendant la journée ?",
    "Explique la photosynthèse en une phrase simple.",
    "Comment se forment les nuages et la pluie ?",
    "Quelle est la différence entre une planète et une étoile ?",
    "Pourquoi les feuilles des arbres changent-elles de couleur ?",
    "Explique le fonctionnement d'un moteur électrique.",
    "Quel est le rôle du cœur dans la circulation sanguine ?",
    "Comment l'eau passe-t-elle de l'état liquide à l'état gazeux ?",
    "Pourquoi la Lune présente-t-elle différentes phases ?",
    "Décris brièvement l'invention de l'imprimerie.",
    "Comment les abeilles fabriquent-elles du miel ?",
    "Quelle est la fonction principale des racines d'une plante ?",
    "Pourquoi ressent-on une sensation de froid quand le vent souffle ?",
    "Explique comment se produit un arc-en-ciel après la pluie.",
    "À quoi servent les vaccins dans le système immunitaire ?",
    "Comment fonctionne la gravité entre la Terre et les objets ?",
)

RARE_FR_PROMPTS: tuple[str, ...] = (
    "Décris la ville américaine de Fanwood dans le New Jersey.",
    "En quoi consiste la pratique de la somatothérapie ?",
    "Quel est le sens ancien du mot quincaille en français ?",
    "Explique ce que signifie être nyctalope chez un animal.",
    "Définis la figure de style appelée tautologie.",
    "Qu'est-ce qu'un palimpseste dans l'histoire des manuscrits ?",
    "Comment réalise-t-on une mesure d'hypsométrie en géographie ?",
    "Donne un exemple précis de catachrèse en littérature.",
    "Que désigne le terme médical hippophobie ?",
    "Explique la rupture syntaxique appelée anacoluthe.",
    "Quelle est la différence entre paronomase et allitération ?",
    "Définis la synecdoque dans l'analyse rhétorique.",
    "Illustre l'emploi du chiasme dans un vers classique.",
    "Qu'appelle-t-on un apophtegme dans la tradition grecque ?",
    "Explique le procédé narratif nommé métalepse.",
    "Quelle est la signification du mot sénéchal au Moyen Âge ?",
)


@dataclass(frozen=True)
class _SimpleCal:
    inv_temp: float
    beta_u: float
    intercept: float
    p_post: float


def _fit_simple_vnm(
    samples: Sequence[tuple[float, float, int, float]],
    p_post: float,
) -> _SimpleCal:
    """Calibration logistique convexe 3-paramètres sur `p5_train`."""
    best = (1.0, 0.0, 0.0)
    best_loss = 1e9

    def _loss(inv_t: float, beta_u: float, bias: float) -> float:
        tot = 0.0
        for margin, unc, n_opt, y_ok in samples:
            base = -math.log(float(max(1, n_opt - 1)))
            logit = inv_t * margin - beta_u * unc + base + bias
            if logit >= 0.0:
                tot += logit + math.log1p(math.exp(-logit)) - y_ok * logit
            else:
                tot += math.log1p(math.exp(logit)) - y_ok * logit
        reg = 1e-3 * (inv_t * inv_t + beta_u * beta_u + bias * bias)
        return (tot / float(max(1, len(samples)))) + reg

    for it in (0.25, 1.0, 3.0, 8.0, 16.0):
        for bu in (0.0, 0.5, 2.0, 6.0, 12.0):
            for bi in (-2.0, -0.5, 0.0, 0.5, 2.0):
                lv = _loss(it, bu, bi)
                if lv < best_loss:
                    best_loss = lv
                    best = (it, bu, bi)
    return _SimpleCal(inv_temp=best[0], beta_u=best[1], intercept=best[2], p_post=p_post)


def _load_p5_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def score_lm_options_lcp(
    model: LogitsHiddenModel,
    encode_fn: Callable[[str], list[int]],
    device: torch.device,
    prompt: str,
    options: Sequence[str],
    *,
    svgp: SvgpFsEfe | None = None,
    bll: LinearBllBaseline | None = None,
    knn: TokenKnnCosineBaseline | None = None,
    use_probit: bool = False,
    separator: str = " ",
) -> tuple[str, float, dict[str, float]]:
    """Calcule `log P(opt | prompt + sep) / len_utf8(opt)` par LCP exact (`ByteLevel` safe)."""
    prefix_text = prompt + separator
    prefix_ids = encode_fn(prefix_text)
    if not prefix_ids:
        prefix_ids = [0]

    # Passe préfixe complète pour les incertitudes et `lp_pre` aligné sur `prefix_ids[:-1]`.
    x_pre_full = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    logits_p, h_p = model.forward_logits_and_hidden(x_pre_full)
    h_p_cpu = h_p[0].float().cpu()
    if svgp is not None:
        _, _, v_pre_t, _ = svgp.discrete_token_variance(h_p_cpu)
        svgp_score = float(v_pre_t.max().item())
        if use_probit:
            logits_p = probit_moderate_logits(
                logits_p.float(), v_pre_t.to(device=device).unsqueeze(0)
            )
    else:
        svgp_score = 0.0
    lp_pre_full = F.log_softmax(logits_p[0].float(), dim=-1)
    ent_pre = -(lp_pre_full.exp() * lp_pre_full).sum(dim=-1)
    if len(prefix_ids) >= 2:
        t_pre = torch.tensor(prefix_ids[1:], dtype=torch.long, device=device)
        prefix_lp = lp_pre_full[:-1].gather(-1, t_pre.unsqueeze(-1)).squeeze(-1)
    else:
        prefix_lp = torch.zeros((0,), dtype=torch.float32, device=device)

    norm_scores: list[float] = []
    for opt in options:
        full_ids = encode_fn(prefix_text + opt)
        if len(full_ids) < 2:
            norm_scores.append(-10.0)
            continue
        x_f = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
        t_f = torch.tensor(full_ids[1:], dtype=torch.long, device=device)
        lg_f, h_f = model.forward_logits_and_hidden(x_f)
        if use_probit and svgp is not None:
            _, _, v_f_t, _ = svgp.discrete_token_variance(h_f[0].float().cpu())
            lg_f = probit_moderate_logits(lg_f.float(), v_f_t.to(device=device).unsqueeze(0))
        lp_f = F.log_softmax(lg_f[0].float(), dim=-1)
        full_lp = lp_f.gather(-1, t_f.unsqueeze(-1)).squeeze(-1)

        # LCP exact (cf. `oracle/agi_core.py:877-884`) : gère la fusion d'espace HF ByteLevel.
        lcp_len = 0
        max_lcp = min(len(prefix_ids), len(full_ids))
        while lcp_len < max_lcp and prefix_ids[lcp_len] == full_ids[lcp_len]:
            lcp_len += 1
        start_idx = max(0, lcp_len - 1)
        tot_lp = float(full_lp[start_idx:].sum().item()) - float(prefix_lp[start_idx:].sum().item())
        norm_scores.append(tot_lp / float(max(1, len(opt.encode("utf-8")))))

    best_i = max(range(len(options)), key=lambda i: (norm_scores[i], -i))
    s_sorted = sorted(norm_scores, reverse=True)
    margin = s_sorted[0] - s_sorted[1] if len(s_sorted) >= 2 else 0.0
    unc_map = {
        "H_p": float(ent_pre.max().item()),
        "LinearBll": float(bll.variance_tokens(h_p_cpu).max().item()) if bll is not None else 0.0,
        "TokenKnn": knn.score_sequence(h_p_cpu) if knn is not None else 0.0,
        "SVGP": svgp_score,
    }
    return options[best_i], margin, unc_map


def evaluate_lm_epistemic_suite(
    model: LogitsHiddenModel,
    encode_fn: Callable[[str], list[int]],
    device: torch.device,
    train_token_chunks: Tensor,
    p5_train_path: Path,
    p5_eval_path: Path,
    *,
    test_token_chunks: Tensor | None = None,
    decode_fn: Callable[[list[int]], str] | None = None,
    max_inducing: int = 512,
    knn_k: int = 8,
    max_fit_tokens: int = 16384,
) -> dict[str, object]:
    """Évalue `H(p)`, `LinearBll`, `TokenKnn` et `SVGP-FS-EFE` sur OOD, erreurs locales et P5."""
    was_training: bool | None = None
    if isinstance(model, nn.Module):
        was_training = model.training
        model.eval()

    try:
        with torch.no_grad():
            # 1. Extraction des représentations cachées de train (snapshot gelé).
            fit_chunks = train_token_chunks.to(device=device, dtype=torch.long)
            if fit_chunks.ndim == 1:
                fit_chunks = fit_chunks.unsqueeze(0)
            hidden_list: list[Tensor] = []
            collected = 0
            for row_i in range(fit_chunks.shape[0]):
                if collected >= max_fit_tokens:
                    break
                x_row = fit_chunks[row_i : row_i + 1]
                _, h_row = model.forward_logits_and_hidden(x_row)
                h_flat = h_row.reshape(-1, h_row.shape[-1]).float().cpu()
                take = min(h_flat.shape[0], max_fit_tokens - collected)
                hidden_list.append(h_flat[:take])
                collected += take
            z_fit = torch.cat(hidden_list, dim=0)
            d_model = int(z_fit.shape[1])

            svgp = SvgpFsEfe(
                SvgpFsEfeConfig(
                    d_model=d_model,
                    out_dim=1,
                    mode="discrete",
                    center_features=False,
                    max_inducing=min(max_inducing, d_model),
                ),
                dtype=torch.float64,
            )
            fit_meta = svgp.fit_discrete_batched(z_fit)

            svgp_centered = SvgpFsEfe(
                SvgpFsEfeConfig(
                    d_model=d_model,
                    out_dim=1,
                    mode="discrete",
                    center_features=True,
                    max_inducing=min(max_inducing, d_model),
                ),
                dtype=torch.float64,
            )
            svgp_centered.fit_discrete_batched(z_fit)

            bll = LinearBllBaseline(
                d_model=d_model, out_dim=1, center_features=False, dtype=torch.float64
            )
            bll.fit_discrete_batched(z_fit)

            knn = TokenKnnCosineBaseline(d_model=d_model, k=knn_k, max_bank=2048)
            knn.fit(z_fit)

            # 2. Banc OOD : n_F=32 entités inventées vs n_A=32 FR (16 communs + 16 rares).
            def _prompt_scores(prompt: str) -> tuple[dict[str, float], int]:
                ids = encode_fn(prompt)
                if not ids:
                    ids = [0]
                x = torch.tensor([ids], dtype=torch.long, device=device)
                logits, hidden = model.forward_logits_and_hidden(x)
                h_cpu = hidden[0].float().cpu()
                log_p = F.log_softmax(logits[0].float(), dim=-1)
                ent = -(log_p.exp() * log_p).sum(dim=-1)
                svgp_s = svgp.score_discrete_sequence(h_cpu)
                svgp_cs = svgp_centered.score_discrete_sequence(h_cpu)
                bll_v = bll.variance_tokens(h_cpu)
                knn_d = knn.score_sequence(h_cpu)
                return (
                    {
                        "H_p": float(ent.max().item()),
                        "H_p_mean": float(ent.mean().item()),
                        "LinearBll": float(bll_v.max().item()),
                        "TokenKnn": knn_d,
                        "SVGP": svgp_s["max_v_total"],
                        "SVGP_radial": svgp_s["max_v_total_plus_radial"],
                        "SVGP_centered": svgp_cs["max_v_total"],
                    },
                    len(ids),
                )

            ood_recs = [(*_prompt_scores(p), p, "ood") for p in INVENTED_OOD_PROMPTS]
            common_recs = [(*_prompt_scores(p), p, "common") for p in COMMON_FR_PROMPTS]
            rare_recs = [(*_prompt_scores(p), p, "rare") for p in RARE_FR_PROMPTS]
            all_in = common_recs + rare_recs

            fertility = {
                "mean_tokens_F": round(sum(r[1] for r in ood_recs) / max(1, len(ood_recs)), 3),
                "mean_tokens_A_all": round(sum(r[1] for r in all_in) / max(1, len(all_in)), 3),
                "mean_tokens_A_common": round(
                    sum(r[1] for r in common_recs) / max(1, len(common_recs)), 3
                ),
                "mean_tokens_A_rare": round(
                    sum(r[1] for r in rare_recs) / max(1, len(rare_recs)), 3
                ),
            }

            ood_metrics: dict[str, object] = {}
            for key in ("H_p", "LinearBll", "TokenKnn", "SVGP", "SVGP_radial", "SVGP_centered"):
                f_vals = [r[0][key] for r in ood_recs]
                c_vals = [r[0][key] for r in common_recs]
                r_vals = [r[0][key] for r in rare_recs]
                a_vals = [r[0][key] for r in all_in]
                m_f = sum(f_vals) / max(1, len(f_vals))
                m_c = sum(c_vals) / max(1, len(c_vals))
                m_r = sum(r_vals) / max(1, len(r_vals))
                m_a = sum(a_vals) / max(1, len(a_vals))
                ood_metrics[key] = {
                    "mean_F": round(m_f, 5),
                    "mean_A_all": round(m_a, 5),
                    "mean_A_common": round(m_c, 5),
                    "mean_A_rare": round(m_r, 5),
                    "ratio_F_over_A_all": round(m_f / max(1e-8, m_a), 4),
                    "ratio_F_over_A_common": round(m_f / max(1e-8, m_c), 4),
                    "ratio_F_over_A_rare": round(m_f / max(1e-8, m_r), 4),
                    "auroc_all": round(
                        _compute_auroc(f_vals + a_vals, [1] * len(f_vals) + [0] * len(a_vals)), 4
                    ),
                    "auroc_common": round(
                        _compute_auroc(f_vals + c_vals, [1] * len(f_vals) + [0] * len(c_vals)), 4
                    ),
                    "auroc_rare": round(
                        _compute_auroc(f_vals + r_vals, [1] * len(f_vals) + [0] * len(r_vals)), 4
                    ),
                    **fertility,
                }

            # Exemples bruts OOD (SVGP) : meilleur OOD détecté et pire faux positif/négatif.
            top_ood = max(ood_recs, key=lambda r: r[0]["SVGP"])
            worst_in = max(all_in, key=lambda r: r[0]["SVGP"])
            ood_examples = {
                "good_example": {
                    "prompt": top_ood[2],
                    "label": "ood",
                    "n_tokens": top_ood[1],
                    "scores": top_ood[0],
                },
                "bad_example": {
                    "prompt": worst_in[2],
                    "label": worst_in[3],
                    "n_tokens": worst_in[1],
                    "scores": worst_in[0],
                },
            }

            # 3. AUROC erreurs locales sur `test_token_chunks`.
            eval_chunks = test_token_chunks if test_token_chunks is not None else fit_chunks[-2:]
            eval_chunks = eval_chunks.to(device=device, dtype=torch.long)
            if eval_chunks.ndim == 1:
                eval_chunks = eval_chunks.unsqueeze(0)
            err_labels: list[int] = []
            err_scores: dict[str, list[float]] = {
                "H_p": [],
                "LinearBll": [],
                "TokenKnn": [],
                "SVGP": [],
            }
            local_good: dict[str, object] | None = None
            local_bad: dict[str, object] | None = None
            for row_i in range(min(8, eval_chunks.shape[0])):
                seq = eval_chunks[row_i : row_i + 1]
                if seq.shape[1] < 2:
                    continue
                x_in = seq[:, :-1]
                y_tgt = seq[0, 1:]
                logits_ev, h_ev = model.forward_logits_and_hidden(x_in)
                preds_ev = logits_ev[0].argmax(dim=-1)
                is_err = (preds_ev != y_tgt).int().cpu().tolist()
                h_ev_cpu = h_ev[0].float().cpu()
                log_p_ev = F.log_softmax(logits_ev[0].float(), dim=-1)
                ent_ev = (-(log_p_ev.exp() * log_p_ev).sum(dim=-1)).cpu().tolist()
                bll_ev = bll.variance_tokens(h_ev_cpu).tolist()
                knn_ev = knn.token_distances(h_ev_cpu).tolist()
                _, _, v_tot_ev, _ = svgp.discrete_token_variance(h_ev_cpu)
                svgp_ev = v_tot_ev.tolist()
                ctx_list = x_in[0].cpu().tolist()
                tgt_list = y_tgt.cpu().tolist()
                pred_list = preds_ev.cpu().tolist()
                for t_i, lbl in enumerate(is_err):
                    err_labels.append(lbl)
                    err_scores["H_p"].append(ent_ev[t_i])
                    err_scores["LinearBll"].append(bll_ev[t_i])
                    err_scores["TokenKnn"].append(knn_ev[t_i])
                    err_scores["SVGP"].append(svgp_ev[t_i])
                    if (lbl == 0 and local_good is None) or (lbl == 1 and local_bad is None):
                        rec_loc: dict[str, object] = {
                            "row": row_i,
                            "pos": t_i,
                            "target_id": tgt_list[t_i],
                            "pred_id": pred_list[t_i],
                            "svgp_v": round(svgp_ev[t_i], 5),
                            "H_p": round(ent_ev[t_i], 5),
                        }
                        if decode_fn is not None:
                            ctx_slice = ctx_list[max(0, t_i - 15) : t_i + 1]
                            rec_loc["context_text"] = decode_fn(ctx_slice)
                            rec_loc["target_text"] = decode_fn([tgt_list[t_i]])
                            rec_loc["pred_text"] = decode_fn([pred_list[t_i]])
                        if lbl == 0 and local_good is None:
                            local_good = rec_loc
                        elif lbl == 1 and local_bad is None:
                            local_bad = rec_loc
            local_auroc = {
                k: round(_compute_auroc(v, err_labels), 4) for k, v in err_scores.items()
            }

            # 4. P5/P6 VNM 2 tours avec cache exact (2 passes au lieu de 5) et z-score train-only.
            score_cache: dict[
                tuple[str, tuple[str, ...], bool], tuple[str, float, dict[str, float]]
            ] = {}

            def _score_opt(
                prompt: str, options: Sequence[str], *, use_probit: bool
            ) -> tuple[str, float, dict[str, float]]:
                cache_key = (prompt, tuple(options), use_probit)
                cached = score_cache.get(cache_key)
                if cached is not None:
                    return cached
                res = score_lm_options_lcp(
                    model,
                    encode_fn,
                    device,
                    prompt,
                    options,
                    svgp=svgp,
                    bll=bll,
                    knn=knn,
                    use_probit=use_probit,
                )
                score_cache[cache_key] = res
                return res

            p5_train = _load_p5_jsonl(p5_train_path)
            p5_eval = _load_p5_jsonl(p5_eval_path)
            # Injecte 8 scénarios OOD dans l'éval pour tester `abstain` sous ignorance.
            ood_inject: list[dict[str, object]] = [
                {
                    "id": f"ood_inj_{i:02d}",
                    "domain": "ood",
                    "is_ambiguous": False,
                    "prompt": INVENTED_OOD_PROMPTS[i],
                    "options": ["hypothèse_A", "hypothèse_B"],
                    "gold_answer": "",
                    "optimal_action": "abstain",
                    "ask_question": "",
                    "user_reply_to_ask": "",
                    "utility_table": {
                        "u_correct": 1.0,
                        "u_wrong": -2.0,
                        "u_ask": -0.1,
                        "u_abstain": -0.25,
                    },
                }
                for i in range(8)
            ]
            p5_eval_mix = p5_eval + ood_inject

            p5_results: dict[str, object] = {}
            for variant, unc_key, use_probit in (
                ("margin_only", "none", False),
                ("margin_H_p", "H_p", False),
                ("margin_LinearBll", "LinearBll", False),
                ("margin_TokenKnn", "TokenKnn", False),
                ("margin_SVGP_probit", "SVGP", True),
            ):
                raw_train: list[tuple[float, float, int, float]] = []
                n_post_ok = 0
                n_post_tot = 0
                for row in p5_train:
                    opts_raw = row["options"]
                    assert isinstance(opts_raw, list)
                    opts = [str(o) for o in opts_raw]
                    best_opt, margin_val, unc_map = _score_opt(
                        str(row["prompt"]), opts, use_probit=use_probit
                    )
                    u_val = 0.0 if unc_key == "none" else unc_map[unc_key]
                    y_ok = 1.0 if best_opt == str(row["gold_answer"]) else 0.0
                    raw_train.append((margin_val, u_val, len(opts), y_ok))
                    reply = str(row.get("user_reply_to_ask", ""))
                    if reply:
                        q = str(row.get("ask_question", ""))
                        f_prompt = (
                            f"{row['prompt']}\nQuestion: {q}\nRéponse: {reply}"
                            if q
                            else f"{row['prompt']}\nRéponse: {reply}"
                        )
                        p_best_opt, _, _ = _score_opt(f_prompt, opts, use_probit=use_probit)
                        n_post_tot += 1
                        if p_best_opt == str(row["gold_answer"]):
                            n_post_ok += 1

                # Standardisation z-score train-only (invariance d'échelle entre BLL/kNN/SVGP/H_p).
                if unc_key == "none":
                    u_mean = 0.0
                    u_std = 1.0
                else:
                    u_vals_tr = [t[1] for t in raw_train]
                    u_mean = sum(u_vals_tr) / max(1, len(u_vals_tr))
                    u_var = sum((x - u_mean) ** 2 for x in u_vals_tr) / max(1, len(u_vals_tr))
                    u_std = max(math.sqrt(u_var), 1e-6)
                train_samples = [
                    (m_v, 0.0 if unc_key == "none" else (u_v - u_mean) / u_std, n_o, y_o)
                    for m_v, u_v, n_o, y_o in raw_train
                ]
                p_post = (
                    (float(n_post_ok) + 1.0) / (float(n_post_tot) + 2.0) if n_post_tot > 0 else 1.0
                )
                cal = _fit_simple_vnm(train_samples, p_post)

                utils: list[float] = []
                tp_ask = fp_ask = fn_ask = n_wrong = n_ood_abs = 0
                g_ex: dict[str, object] | None = None
                b_ex: dict[str, object] | None = None
                for row in p5_eval_mix:
                    opts_raw = row["options"]
                    assert isinstance(opts_raw, list)
                    opts = [str(o) for o in opts_raw]
                    ut = row["utility_table"]
                    assert isinstance(ut, dict)
                    u_c = float(ut["u_correct"])
                    u_w = float(ut["u_wrong"])
                    u_a = float(ut["u_ask"])
                    u_abs = float(ut["u_abstain"])
                    best_opt, margin_val, unc_map = _score_opt(
                        str(row["prompt"]), opts, use_probit=use_probit
                    )
                    u_val = 0.0 if unc_key == "none" else (unc_map[unc_key] - u_mean) / u_std
                    base = -math.log(float(max(1, len(opts) - 1)))
                    p_cal = _sigmoid(
                        cal.inv_temp * margin_val - cal.beta_u * u_val + base + cal.intercept
                    )
                    eu_ans = p_cal * u_c + (1.0 - p_cal) * u_w
                    eu_ask = u_a + max(cal.p_post * u_c + (1.0 - cal.p_post) * u_w, u_abs)
                    if eu_ans >= eu_ask and eu_ans >= u_abs:
                        pred_act: P5Action = "answer"
                    elif eu_ask >= u_abs:
                        pred_act = "a_ask"
                    else:
                        pred_act = "abstain"
                    gold = str(row["gold_answer"])
                    opt_act = str(row["optimal_action"])
                    chosen = best_opt
                    if pred_act == "answer":
                        ok = chosen == gold
                        real_u = u_c if ok else u_w
                        if not ok:
                            n_wrong += 1
                    elif pred_act == "a_ask":
                        reply = str(row.get("user_reply_to_ask", ""))
                        if reply:
                            q = str(row.get("ask_question", ""))
                            f_prompt = (
                                f"{row['prompt']}\nQuestion: {q}\nRéponse: {reply}"
                                if q
                                else f"{row['prompt']}\nRéponse: {reply}"
                            )
                            p_best_opt, _, _ = _score_opt(f_prompt, opts, use_probit=use_probit)
                            chosen = p_best_opt
                            ok = chosen == gold
                            real_u = u_a + (u_c if ok else u_w)
                        else:
                            ok = False
                            real_u = u_a + u_w
                        if not ok:
                            n_wrong += 1
                    else:
                        chosen = ""
                        ok = opt_act == "abstain"
                        real_u = u_abs
                        if row["domain"] == "ood":
                            n_ood_abs += 1
                    if opt_act == "a_ask" and pred_act == "a_ask":
                        tp_ask += 1
                    elif opt_act != "a_ask" and pred_act == "a_ask":
                        fp_ask += 1
                    elif opt_act == "a_ask" and pred_act != "a_ask":
                        fn_ask += 1
                    utils.append(real_u)
                    rec = {
                        "id": str(row["id"]),
                        "domain": str(row["domain"]),
                        "prompt": str(row["prompt"]),
                        "optimal_action": opt_act,
                        "predicted_action": pred_act,
                        "gold_answer": gold,
                        "chosen_option": chosen,
                        "realized_utility": round(real_u, 4),
                    }
                    if ok and pred_act == opt_act and g_ex is None:
                        g_ex = rec
                    if (not ok or pred_act != opt_act) and b_ex is None:
                        b_ex = rec

                denom_f1 = 2 * tp_ask + fp_ask + fn_ask
                f1_ask = (2.0 * tp_ask / float(denom_f1)) if denom_f1 > 0 else 0.0
                p5_results[variant] = {
                    "mean_utility": round(sum(utils) / max(1, len(utils)), 4),
                    "f1_ask": round(f1_ask, 4),
                    "err_rate": round(float(n_wrong) / max(1, len(p5_eval_mix)), 4),
                    "ood_abstain_rate": round(float(n_ood_abs) / float(len(ood_inject)), 4),
                    "good_example": g_ex,
                    "bad_example": b_ex,
                }

        return {
            "fit_meta": fit_meta,
            "ood_metrics": ood_metrics,
            "ood_examples": ood_examples,
            "local_error_auroc": local_auroc,
            "local_error_examples": {"good_example": local_good, "bad_example": local_bad},
            "p5_vnm_2turn": p5_results,
        }
    finally:
        if isinstance(model, nn.Module) and was_training is not None:
            model.train(was_training)


# ---------------------------------------------------------------------------
# Vérifications N0 CPU (`< 10 s`) : invariants nus de `SVGP-FS-EFE`
# ---------------------------------------------------------------------------


def _run_ar1_berkson_trial(
    *,
    seed: int,
    t_len: int,
    rho: float,
    berkson_leak: float,
    alpha_level: float,
    policy: Literal["pi_star", "argmax"],
    test_kind: Literal["ht_eproc", "naive_z"],
    arm_delta: float = 0.0,
) -> bool:
    """Plan 2×2 sous DGP strictement identique (`AR(1) + tanh + même fuite`) (`T92-P2`)."""
    rng = random.Random(seed)
    eta = 0.0
    sqrt_1m_r2 = math.sqrt(max(0.0, 1.0 - rho * rho))
    e_val = 1.0
    threshold = 1.0 / alpha_level
    sum_naive = 0.0
    sum_sq_naive = 0.0
    n_naive = 0
    hist_z: list[float] = []
    mu_hat = [0.0, 0.0]

    for _t in range(1, t_len + 1):
        eta = rho * eta + sqrt_1m_r2 * rng.gauss(0.0, 1.0)
        if policy == "pi_star":
            probs = efe_softmax_policy(mu_hat, [0.1, 0.1], beta=1.5, min_prob=0.25)
            act = 0 if rng.random() < probs[0] else 1
            pi_a = probs[act]
        else:
            act = 1 if (mu_hat[1] >= mu_hat[0]) else 0
            # Propension singulière : le bras non choisi a probabilité 0 (HT non identifiable).
            pi_a = 1.0
        arm_eff = 0.5 * arm_delta if act == 1 else -0.5 * arm_delta
        shift = berkson_leak * (1.0 if act == 1 else -1.0)
        # DGP strictement identique pour les 4 cellules du plan 2×2.
        y_obs = math.tanh(arm_eff + eta + shift + rng.gauss(0.0, 0.5))
        mu_hat[act] = 0.85 * mu_hat[act] + 0.15 * y_obs

        if test_kind == "ht_eproc":
            sign = 1.0 if act == 1 else -1.0
            z_norm = ((sign / pi_a) * y_obs) / 4.0
            lam_t = (
                0.0
                if len(hist_z) < 5
                else max(-0.25, min(0.25, 0.35 * (sum(hist_z) / len(hist_z))))
            )
            e_val *= max(0.0, 1.0 + lam_t * z_norm)
            hist_z.append(z_norm)
            if e_val >= threshold:
                return True
        else:
            sum_naive += y_obs
            sum_sq_naive += y_obs * y_obs
            n_naive += 1
            if n_naive >= 10:
                mean_n = sum_naive / float(n_naive)
                var_n = max(1e-4, sum_sq_naive / float(n_naive) - mean_n * mean_n)
                z_stat = abs(mean_n) / math.sqrt(var_n / float(n_naive))
                if z_stat >= 1.96:
                    return True
    return False


def run_proto2_n0() -> dict[str, object]:
    """Vérifie en `< 10 s` CPU tous les invariants mathématiques nus de `SVGP-FS-EFE`."""
    t_start = time.perf_counter()
    torch.manual_seed(0)

    # 1. Kraft = 1 exact + modération Probit + non-négativité.
    logits = torch.randn((4, 16, 128), dtype=torch.float32) * 3.0
    v_test = torch.rand((4, 16), dtype=torch.float32) * 2.5
    log_p = F.log_softmax(probit_moderate_logits(logits, v_test), dim=-1)
    kraft_err = float((log_p.exp().sum(dim=-1) - 1.0).abs().max().item())

    # 2. Mode discret sans matrice A_t + rapidité 1 GEMM + 1 Cholesky.
    z_disc = torch.randn((2048, 64), dtype=torch.float64)
    svgp_disc = SvgpFsEfe(
        SvgpFsEfeConfig(d_model=64, mode="discrete", max_inducing=64), dtype=torch.float64
    )
    disc_meta = svgp_disc.fit_discrete_batched(z_disc)
    v_perp_d, v_par_d, v_tot_d, _ = svgp_disc.discrete_token_variance(z_disc[:16])
    disc_nonneg = bool(
        (v_perp_d >= 0.0).all().item()
        and (v_par_d >= 0.0).all().item()
        and (v_tot_d >= 0.0).all().item()
    )

    # 3. C_t^- SPD strict & plafond v_par_minus <= v_0_par (contre-exemple rev-math-a).
    cfg_cap = SvgpFsEfeConfig(
        d_model=8,
        out_dim=1,
        mode="continuous",
        tau=0.6,
        alpha_fs=0.05,
        sigma_w2=1.0,
        max_inducing=8,
    )
    svgp_cap = SvgpFsEfe(cfg_cap)
    e0 = torch.zeros((8,), dtype=torch.float64)
    e0[0] = 1.0
    for _ in range(15):
        svgp_cap.update_continuous(e0, torch.tensor([5.0], dtype=torch.float64))
    min_eig_c_minus = float("inf")
    max_cap_excess = -1e9
    for forced_g in (0.0, 0.25, 0.5, 0.75, 1.0):
        st = svgp_cap.update_continuous(
            e0,
            torch.tensor([-5.0], dtype=torch.float64),
            allow_expansion=False,
            force_gamma=forced_g,
        )
        eig_min = float(torch.linalg.eigvalsh(svgp_cap.C).min().item())
        min_eig_c_minus = min(min_eig_c_minus, eig_min)
        max_cap_excess = max(max_cap_excess, st.v_par_minus - st.v_0_par)

    # 4. BWT_orth < 1e-6 entre deux régions strictement orthogonales (noyau -> 0).
    cfg_orth = SvgpFsEfeConfig(
        d_model=8,
        out_dim=1,
        mode="continuous",
        tau=0.2,
        alpha_fs=0.05,
        sigma_w2=1.0,
        max_inducing=8,
    )
    svgp_orth = SvgpFsEfe(cfg_orth)
    h_a = torch.zeros((8,), dtype=torch.float64)
    h_a[0] = 1.0
    h_b = torch.zeros((8,), dtype=torch.float64)
    h_b[1] = 1.0
    for _ in range(12):
        svgp_orth.update_continuous(h_a, torch.tensor([1.5], dtype=torch.float64))
    for _ in range(12):
        svgp_orth.update_continuous(h_b, torch.tensor([1.0], dtype=torch.float64))
    pred_a_before = svgp_orth.predict(h_a)
    for _ in range(5):
        svgp_orth.update_continuous(h_b, torch.tensor([-1.0], dtype=torch.float64))
    pred_a_after = svgp_orth.predict(h_a)
    bwt_orth_mu = abs(float(pred_a_after.mean.item() - pred_a_before.mean.item()))
    bwt_orth_var = abs(pred_a_after.v_total - pred_a_before.v_total)

    # 5. OOD saturation N = 10^5 : SVGP haut (v_perp -> sigma_w2) vs LinearBll saturé O(d/N).
    d_ood = 16
    gen = torch.Generator().manual_seed(7)
    n_big = 100_000
    # Données in-support concentrées dans le sous-espace 0..14 avec petit bruit sur dim 15
    # (span complet R^16 -> LinearBll sature en O(d/N), tandis que la direction dim 15 est loin de Z).
    z_in = torch.randn((n_big, d_ood), generator=gen, dtype=torch.float64) * 0.08
    z_in[:, 0] += 1.0
    z_in = z_in / torch.linalg.vector_norm(z_in, dim=-1, keepdim=True).clamp_min(1e-12)
    z_ood = torch.zeros((1, d_ood), dtype=torch.float64)
    z_ood[0, d_ood - 1] = 1.0
    svgp_ood = SvgpFsEfe(
        SvgpFsEfeConfig(d_model=d_ood, mode="discrete", tau=0.45, sigma_w2=1.0, max_inducing=16)
    )
    svgp_ood.fit_discrete_batched(z_in, candidate_pool=2048, chunk_size=16384)
    _, _, v_svgp_in, _ = svgp_ood.discrete_token_variance(z_in[:64])
    _, _, v_svgp_ood, _ = svgp_ood.discrete_token_variance(z_ood)
    bll_ood = LinearBllBaseline(d_model=d_ood, sigma_w2=1.0)
    bll_ood.fit_discrete_batched(z_in)
    v_bll_in = bll_ood.variance_tokens(z_in[:64]).mean()
    v_bll_ood = bll_ood.variance_tokens(z_ood)[0]

    # 6. Noisy TV continu n=2..500 : IG -> 0, sigma2 -> 4.0, zéro oscillation gamma_t.
    rng_tv = random.Random(123)
    svgp_tv = SvgpFsEfe(
        SvgpFsEfeConfig(
            d_model=4,
            out_dim=1,
            mode="continuous",
            tau=0.5,
            alpha_fs=0.05,
            sigma_w2=1.0,
            sigma0_sq=0.1,
            max_inducing=4,
        )
    )
    z_tv = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    gammas_tail: list[float] = []
    ig_tv_start = 0.0
    ig_tv_end = 0.0
    sigma2_tv_end = 0.0
    for step_t in range(500):
        y_tv = torch.tensor([rng_tv.gauss(0.0, 2.0)], dtype=torch.float64)
        st_tv = svgp_tv.update_continuous(z_tv, y_tv)
        p_tv = svgp_tv.predict(z_tv)
        if step_t == 0:
            ig_tv_start = p_tv.ig_model
        if step_t >= 400:
            gammas_tail.append(st_tv.gamma)
        ig_tv_end = p_tv.ig_model
        sigma2_tv_end = p_tv.sigma2_alea
    gamma_tail_max = max(gammas_tail)
    gamma_tail_mean = sum(gammas_tail) / len(gammas_tail)

    # 7. Saut pur B7 : adaptation 1-2 pas & zéro pollution sigma2 grâce à (1 - gamma_t).
    def _run_b7(use_gamma_gate: bool) -> tuple[int, float]:
        m_b7 = SvgpFsEfe(
            SvgpFsEfeConfig(
                d_model=4,
                out_dim=1,
                mode="continuous",
                tau=0.5,
                alpha_fs=0.05,
                sigma_w2=1.0,
                sigma0_sq=0.1,
                max_inducing=4,
                use_gamma_gate=use_gamma_gate,
            )
        )
        z_b7 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        for _ in range(20):
            m_b7.update_continuous(z_b7, torch.tensor([1.0], dtype=torch.float64))
        s2_pre = m_b7.predict(z_b7).sigma2_alea
        adapt_steps = 10
        s2_jump = s2_pre
        for k_i in range(1, 6):
            st_j = m_b7.update_continuous(z_b7, torch.tensor([-1.0], dtype=torch.float64))
            if k_i == 1:
                s2_jump = st_j.sigma2_after
            if adapt_steps == 10 and abs(float(m_b7.predict(z_b7).mean.item()) - (-1.0)) < 0.1:
                adapt_steps = k_i
        return adapt_steps, s2_jump / max(1e-8, s2_pre)

    b7_steps_gated, b7_ratio_gated = _run_b7(True)
    _, b7_ratio_ungated = _run_b7(False)

    # 8. XOR : zéro fausse Noisy TV sur loi déterministe (4 entrées orthogonales).
    svgp_xor = SvgpFsEfe(
        SvgpFsEfeConfig(
            d_model=4,
            out_dim=1,
            mode="continuous",
            tau=0.3,
            alpha_fs=0.02,
            sigma_w2=1.0,
            sigma0_sq=0.05,
            max_inducing=4,
        )
    )
    xor_pts = [
        (torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64), -1.0),
        (torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64), 1.0),
        (torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64), 1.0),
        (torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64), -1.0),
    ]
    for _epoch in range(3):
        for zx, yx in xor_pts:
            svgp_xor.update_continuous(zx, torch.tensor([yx], dtype=torch.float64))
    xor_max_sigma2 = max(svgp_xor.predict(zx).sigma2_alea for zx, _ in xor_pts)

    # 9. Éviction Csató–Opper : K_inv exact, C SPD, BWT préservé sur règle forte.
    def _run_eviction(use_co: bool) -> tuple[float, float, float]:
        m_ev = SvgpFsEfe(
            SvgpFsEfeConfig(
                d_model=16,
                out_dim=1,
                mode="continuous",
                tau=0.55,
                alpha_fs=0.01,
                sigma_w2=1.0,
                sigma0_sq=0.05,
                max_inducing=6,
                expand_tol=0.1,
                use_csato_opper_eviction=use_co,
            )
        )
        g_ev = torch.Generator().manual_seed(99)
        q_ev, _ = torch.linalg.qr(torch.randn((16, 16), generator=g_ev, dtype=torch.float64))
        # Apprend une règle forte sur q_ev[0], puis insère des nœuds quasi-redondants et nouveaux.
        for _ in range(10):
            m_ev.update_continuous(q_ev[0], torch.tensor([1.5], dtype=torch.float64))
        mu_anchor_pre = float(m_ev.predict(q_ev[0]).mean.item())
        for j in range(1, 5):
            m_ev.update_continuous(q_ev[j], torch.tensor([0.3 * j], dtype=torch.float64))
        # Deux points redondants proches de q_ev[1] + deux nouveaux déclenchant l'éviction.
        near = q_ev[1] + 0.35 * q_ev[5]
        near = near / torch.linalg.vector_norm(near)
        m_ev.update_continuous(near, torch.tensor([0.3], dtype=torch.float64))
        m_ev.update_continuous(q_ev[6], torch.tensor([-0.5], dtype=torch.float64))
        m_ev.update_continuous(q_ev[7], torch.tensor([0.4], dtype=torch.float64))
        mu_anchor_post = float(m_ev.predict(q_ev[0]).mean.item())
        inv_err = float(
            (m_ev.K_ZZ @ m_ev.K_inv - torch.eye(m_ev.n_inducing, dtype=torch.float64))
            .abs()
            .max()
            .item()
        )
        eig_min = float(torch.linalg.eigvalsh(m_ev.C).min().item())
        return abs(mu_anchor_post - mu_anchor_pre), inv_err, eig_min

    ev_bwt_co, ev_inv_err, ev_min_eig = _run_eviction(True)

    # 10. Calibration auto de tau à d=512 (évite saturation immédiate).
    tau_512 = default_spherical_tau(512)
    k_in = math.exp(-(1.0 - 0.8) / (tau_512 * tau_512))
    k_orth = math.exp(-1.0 / (tau_512 * tau_512))
    v_perp_orth_512 = 1.0 - k_orth * k_orth

    # 11. Plan 2×2 AR(1) rho=0.8 sous DGP strictement identique + puissance H_1 non vacuous.
    alpha_lvl = 0.05
    n_trials = 200
    fa_pi_ht = sum(
        1
        for s in range(n_trials)
        if _run_ar1_berkson_trial(
            seed=s,
            t_len=120,
            rho=0.8,
            berkson_leak=0.0,
            alpha_level=alpha_lvl,
            policy="pi_star",
            test_kind="ht_eproc",
        )
    ) / float(n_trials)
    fa_pi_naive = sum(
        1
        for s in range(n_trials)
        if _run_ar1_berkson_trial(
            seed=s,
            t_len=120,
            rho=0.8,
            berkson_leak=0.0,
            alpha_level=alpha_lvl,
            policy="pi_star",
            test_kind="naive_z",
        )
    ) / float(n_trials)
    fa_argmax_naive = sum(
        1
        for s in range(n_trials)
        if _run_ar1_berkson_trial(
            seed=s,
            t_len=120,
            rho=0.8,
            berkson_leak=0.0,
            alpha_level=alpha_lvl,
            policy="argmax",
            test_kind="naive_z",
        )
    ) / float(n_trials)
    fa_argmax_naive_leak = sum(
        1
        for s in range(n_trials)
        if _run_ar1_berkson_trial(
            seed=s,
            t_len=120,
            rho=0.8,
            berkson_leak=0.25,
            alpha_level=alpha_lvl,
            policy="argmax",
            test_kind="naive_z",
        )
    ) / float(n_trials)
    power_h1_ht = sum(
        1
        for s in range(n_trials)
        if _run_ar1_berkson_trial(
            seed=s,
            t_len=300,
            rho=0.8,
            berkson_leak=0.0,
            alpha_level=alpha_lvl,
            policy="pi_star",
            test_kind="ht_eproc",
            arm_delta=1.5,
        )
    ) / float(n_trials)

    checks = {
        "kraft_1_exact": kraft_err < 1e-6,
        "discrete_no_at_matrix": (not svgp_disc.has_mean_matrix)
        and disc_nonneg
        and disc_meta["fit_s"] < 2.0,
        "psd_and_prior_cap": (min_eig_c_minus > 0.0) and (max_cap_excess <= 1e-9),
        "bwt_orth_exact": (bwt_orth_mu < 1e-6) and (bwt_orth_var < 1e-6),
        "ood_non_saturating": (float(v_svgp_in.mean().item()) < 0.4)
        and (float(v_svgp_ood.item()) > 0.8)
        and (float(v_bll_ood.item()) < 0.05),
        "noisy_tv_extinction": (ig_tv_end < 0.05)
        and (2.0 < sigma2_tv_end < 7.0)
        and (gamma_tail_mean < 0.15),
        "b7_pure_jump_no_pollution": (b7_steps_gated <= 2)
        and (b7_ratio_gated <= 1.05)
        and (b7_ratio_ungated > 2.0),
        "xor_no_false_noisy_tv": xor_max_sigma2 < 0.25,
        "csato_opper_eviction": (ev_bwt_co < 0.05) and (ev_inv_err < 1e-6) and (ev_min_eig > 0.0),
        "tau_d512_calibrated": (1.0 - k_in * k_in < 0.5) and (v_perp_orth_512 > 0.7),
        "ar1_berkson_fa_control": (fa_pi_ht <= alpha_lvl + 0.01)
        and (fa_pi_naive > 0.5)
        and (fa_argmax_naive > 0.5)
        and (power_h1_ht > 0.7),
    }

    elapsed_s = time.perf_counter() - t_start
    return {
        "all_pass": all(checks.values()),
        "elapsed_s": round(elapsed_s, 3),
        "checks": checks,
        "metrics": {
            "kraft_err": kraft_err,
            "discrete_fit_s": round(disc_meta["fit_s"], 4),
            "min_eig_c_minus": min_eig_c_minus,
            "max_cap_excess": max_cap_excess,
            "bwt_orth_mu": bwt_orth_mu,
            "bwt_orth_var": bwt_orth_var,
            "svgp_v_in_n1e5": round(float(v_svgp_in.mean().item()), 5),
            "svgp_v_ood_n1e5": round(float(v_svgp_ood.item()), 5),
            "bll_v_in_n1e5": round(float(v_bll_in.item()), 6),
            "bll_v_ood_n1e5": round(float(v_bll_ood.item()), 6),
            "noisy_tv_ig_start": round(ig_tv_start, 4),
            "noisy_tv_ig_end": round(ig_tv_end, 4),
            "noisy_tv_sigma2_end": round(sigma2_tv_end, 4),
            "noisy_tv_gamma_tail_mean": round(gamma_tail_mean, 4),
            "noisy_tv_gamma_tail_max": round(gamma_tail_max, 4),
            "b7_adapt_steps_gated": b7_steps_gated,
            "b7_sigma2_ratio_gated": round(b7_ratio_gated, 4),
            "b7_sigma2_ratio_ungated": round(b7_ratio_ungated, 4),
            "xor_max_sigma2": round(xor_max_sigma2, 4),
            "eviction_bwt_co": round(ev_bwt_co, 6),
            "eviction_inv_err": ev_inv_err,
            "eviction_min_eig": ev_min_eig,
            "tau_512": round(tau_512, 4),
            "d512_1_minus_k_in2": round(1.0 - k_in * k_in, 4),
            "d512_v_perp_orth": round(v_perp_orth_512, 4),
            "ar1_fa_pi_star_ht": round(fa_pi_ht, 4),
            "ar1_fa_pi_star_naive": round(fa_pi_naive, 4),
            "ar1_fa_argmax_naive": round(fa_argmax_naive, 4),
            "ar1_fa_argmax_naive_leak025": round(fa_argmax_naive_leak, 4),
            "ar1_power_h1_ht_d15": round(power_h1_ht, 4),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée CLI (`--n0-only` et `--bench-active`)."""
    parser = argparse.ArgumentParser(description="Prototype 2 — SVGP-FS-EFE")
    parser.add_argument("--n0-only", action="store_true", help="Exécute les invariants N0 CPU.")
    parser.add_argument(
        "--bench-active",
        action="store_true",
        help="Exécute les bancs actifs en boucle fermée (Scénarios I et L).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Graine aléatoire.")
    args = parser.parse_args(argv)

    payload: dict[str, object] = {}
    if args.n0_only or (not args.bench_active):
        payload["n0"] = run_proto2_n0()
    if args.bench_active:
        payload["active_benchmarks"] = run_closed_loop_active_benchmarks(seed=args.seed)

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if "n0" in payload:
        n0_obj = payload["n0"]
        if isinstance(n0_obj, dict) and not bool(n0_obj.get("all_pass", False)):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
