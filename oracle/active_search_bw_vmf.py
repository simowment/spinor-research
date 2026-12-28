"""Recherche active unifiée sur `BW-vMF-CRP` (Éq. 1–3 de l'audit Dual-Neon, Partie C).

Unifie en une seule loi économique (Bellman-EVOI sur `J` forks `O(1)` sur la variété) :
  - Éq. 1 : mise à jour bayésienne non-stationnaire Fixed-Share (`alpha_fs`) tempérée par
    SafeBayes (`eta_a` calibrée en ligne au taux `gamma_sb` contre la sur-dispersion / `Noisy TV`).
  - Éq. 2 : valeur d'action Bellman-EVOI exacte à horizon `H >= 2` sur support commun
    `O_cand(a)` (zéro CRN, zéro biais de Jensen, zéro forward supplémentaire pour tests read-only).
  - Éq. 3 : arbitrage unifié `term` (`answer` / `abstain`), `ext` (`tool` / `ask`) et `think`
    borné par `EVPI_intra * (delta_k / pi) * eta_traj` (zéro `U_max`, zéro `tau_geo`, arrêt garanti
    en temps fini sur tout cycle limite).

Constantes sans dimension : `<= 2` (`alpha_fs`, `gamma_sb`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import torch
from oracle.bw_vmf_chunk import BWVMFChunkLM, BWVMFChunkState
from torch import Tensor

_LOG_EPS = 1e-30
_TRAJ_EPS = 1e-8
_WEIGHT_SUM_TOL = 1e-4
_PROB_SUM_TOL = 1e-4
_TIE_TOL = 1e-12


@dataclass(frozen=True)
class ActiveSearchConfig:
    """Hyperparamètres de la recherche active (`<= 2` constantes sans dimension : `alpha_fs`, `gamma_sb`)."""

    alpha_fs: float = 0.02
    gamma_sb: float = 2.0
    horizon: int = 2
    min_eta: float = 0.0
    max_eta: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.alpha_fs) or not (0.0 <= self.alpha_fs < 1.0):
            raise ValueError(f"alpha_fs doit être dans [0, 1) (reçu {self.alpha_fs})")
        if not math.isfinite(self.gamma_sb) or self.gamma_sb <= 0.0:
            raise ValueError(f"gamma_sb doit être fini et > 0 (reçu {self.gamma_sb})")
        if isinstance(self.horizon, bool) or self.horizon < 1:
            raise ValueError(f"horizon doit être un entier >= 1 (reçu {self.horizon})")
        if (
            not math.isfinite(self.min_eta)
            or not math.isfinite(self.max_eta)
            or not (0.0 <= self.min_eta <= self.max_eta <= 1.0)
        ):
            raise ValueError(
                f"Bornes eta invalides : min_eta={self.min_eta}, max_eta={self.max_eta}"
            )


@dataclass(frozen=True)
class SafeBayesToolState:
    """État R-SafeBayes exact (0 grille) : postérieur `w^{(1)}` indépendant et risques `(R_0, R_1)`."""

    w_full: Tensor  # [J] FP64 (postérieur Fixed-Share à eta=1 indépendant)
    risk_0: float  # risque cumulé de la base (eta=0)
    risk_1: float  # risque attendu cumulé de Bayes plein (eta=1)


@dataclass(frozen=True)
class BeliefState:
    """Croyance normalisée sur `J` forks et état de calibration R-SafeBayes par outil."""

    weights: Tensor  # [J], >= 0, somme == 1
    tool_etas: dict[str, float] = field(default_factory=dict)
    tool_obs_counts: dict[str, int] = field(default_factory=dict)
    tool_cum_gain: dict[str, float] = field(default_factory=dict)
    tool_sb_states: dict[str, SafeBayesToolState] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _ = _normalize_weights(self.weights)
        for name, eta in self.tool_etas.items():
            if not math.isfinite(eta) or not (0.0 <= eta <= 1.0):
                raise ValueError(f"eta invalide pour l'outil '{name}' : {eta}")


@dataclass(frozen=True)
class UtilityMatrix:
    """Utilité factorisée `u_table [A_term, Y]` garantissant `P6` en 0-shot sur tout `C_err`."""

    u_table: Tensor  # [A_term, Y]
    abstain_idx: int = -1

    def __post_init__(self) -> None:
        if self.u_table.ndim != 2:
            raise ValueError(f"u_table doit être 2D [A_term, Y] (reçu {tuple(self.u_table.shape)})")
        a_term, n_y = int(self.u_table.shape[0]), int(self.u_table.shape[1])
        if a_term < 1 or n_y < 1:
            raise ValueError(f"u_table non vide requise (reçu {a_term}x{n_y})")
        if not torch.isfinite(self.u_table).all():
            raise ValueError("u_table contient des valeurs non finies")
        resolved = a_term + self.abstain_idx if self.abstain_idx < 0 else self.abstain_idx
        if not (0 <= resolved < a_term):
            raise ValueError(
                f"abstain_idx hors bornes pour A_term={a_term} (reçu {self.abstain_idx})"
            )
        object.__setattr__(self, "abstain_idx", resolved)


@dataclass(frozen=True)
class UnifiedDecision:
    """Résultat de la loi de décision unifiée (Éq. 3)."""

    action_kind: Literal["term", "ext", "think"]
    action_name: str
    q_value: float
    v_term: float
    term_action_idx: int
    evpi_tot: float
    evpi_intra: float
    evpi_inter: float
    q_ext: dict[str, float]
    q_think: float | None


def _normalize_weights(weights: Tensor) -> Tensor:
    """Valide et convertit un vecteur de poids `[J]` sur le simplexe en `float64`."""
    if weights.ndim != 1 or weights.shape[0] < 1:
        raise ValueError(f"weights doit être 1D non vide [J] (reçu {tuple(weights.shape)})")
    w = weights.detach().to(dtype=torch.float64)
    if not torch.isfinite(w).all():
        raise ValueError("weights contient des valeurs non finies")
    if float(w.min().item()) < -1e-12:
        raise ValueError(f"weights contient une valeur négative : {float(w.min().item())}")
    w = w.clamp_min(0.0)
    total = float(w.sum().item())
    if total <= 0.0 or abs(total - 1.0) > _WEIGHT_SUM_TOL:
        raise ValueError(f"weights doit sommer à 1 (reçu {total})")
    return w / total


def _validate_outcome_probs(outcome_probs: Tensor, j_forks: int | None = None) -> Tensor:
    """Valide une matrice de distributions `P(y | S^{(j)})` de forme `[J, Y]` en `float64`."""
    if outcome_probs.ndim != 2 or outcome_probs.shape[0] < 1 or outcome_probs.shape[1] < 1:
        raise ValueError(
            f"outcome_probs doit être 2D non vide [J, Y] (reçu {tuple(outcome_probs.shape)})"
        )
    if j_forks is not None and outcome_probs.shape[0] != j_forks:
        raise ValueError(f"Incohérence J : attendu {j_forks}, reçu {int(outcome_probs.shape[0])}")
    p_y = outcome_probs.detach().to(dtype=torch.float64)
    if not torch.isfinite(p_y).all():
        raise ValueError("outcome_probs contient des valeurs non finies")
    if float(p_y.min().item()) < -1e-12:
        raise ValueError(f"outcome_probs négatif détecté : {float(p_y.min().item())}")
    p_y = p_y.clamp_min(0.0)
    row_sums = p_y.sum(dim=-1)
    if (row_sums <= 0.0).any() or float((row_sums - 1.0).abs().max().item()) > _PROB_SUM_TOL:
        raise ValueError(
            f"Chaque ligne de outcome_probs doit sommer à 1 (sommes={row_sums.tolist()})"
        )
    return p_y / row_sums.unsqueeze(-1)


def init_belief_state(
    j_forks: int,
    tool_names: Sequence[str] = (),
    *,
    weights: Tensor | None = None,
    dtype: torch.dtype = torch.float64,
) -> BeliefState:
    """Construit un `BeliefState` initial uniforme (ou selon `weights`) avec `eta_a = 1.0`."""
    if j_forks < 1:
        raise ValueError(f"j_forks doit être >= 1 (reçu {j_forks})")
    if weights is None:
        w = torch.full((j_forks,), 1.0 / float(j_forks), dtype=dtype)
    else:
        w = _normalize_weights(weights).to(dtype=dtype)
        if w.shape[0] != j_forks:
            raise ValueError(f"weights de taille {int(w.shape[0])} != j_forks={j_forks}")
    return BeliefState(
        weights=w,
        tool_etas={name: 1.0 for name in tool_names},
        tool_obs_counts={name: 0 for name in tool_names},
        tool_cum_gain={name: 0.0 for name in tool_names},
    )


def expected_terminal_utilities(outcome_probs: Tensor, u_table: Tensor) -> Tensor:
    """Calcule `U_hat(a | S^{(j)}) = sum_y P(y | S^{(j)}) u(a, y)` de forme `[J, A_term]`."""
    p_y = _validate_outcome_probs(outcome_probs)
    if u_table.ndim != 2 or u_table.shape[0] < 1 or u_table.shape[1] != p_y.shape[1]:
        raise ValueError(
            f"Formes incompatibles : outcome_probs={tuple(p_y.shape)}, u_table={tuple(u_table.shape)}"
        )
    u_f = u_table.detach().to(device=p_y.device, dtype=torch.float64)
    if not torch.isfinite(u_f).all():
        raise ValueError("u_table contient des valeurs non finies")
    return torch.matmul(p_y, u_f.transpose(0, 1))


def terminal_value_and_action(weights: Tensor, u_hat: Tensor) -> tuple[float, int]:
    """Calcule `V_term(b) = max_a sum_j w_j U_hat(a | S^{(j)})` et l'indice d'action optimal."""
    w = _normalize_weights(weights)
    if u_hat.ndim != 2 or u_hat.shape[0] != w.shape[0] or u_hat.shape[1] < 1:
        raise ValueError(
            f"Formes incompatibles : weights={tuple(w.shape)}, u_hat={tuple(u_hat.shape)}"
        )
    uh = u_hat.detach().to(device=w.device, dtype=torch.float64)
    if not torch.isfinite(uh).all():
        raise ValueError("u_hat contient des valeurs non finies")
    q_term = torch.matmul(w, uh)
    best_idx = int(torch.argmax(q_term).item())
    return float(q_term[best_idx].item()), best_idx


def decompose_evpi(
    weights: Tensor, outcome_probs: Tensor, u_table: Tensor
) -> tuple[float, float, float]:
    """Retourne `(evpi_tot, evpi_intra, evpi_inter)` avec `evpi_tot == evpi_intra + evpi_inter >= 0`."""
    w = _normalize_weights(weights)
    p_y = _validate_outcome_probs(outcome_probs, j_forks=int(w.shape[0])).to(device=w.device)
    u_hat = expected_terminal_utilities(p_y, u_table)
    u_f = u_table.detach().to(device=w.device, dtype=torch.float64)

    v_term_b, _ = terminal_value_and_action(w, u_hat)
    v_term_j = u_hat.max(dim=-1).values
    v_oracle_j = torch.matmul(p_y, u_f.max(dim=0).values)
    v_oracle_b = float((w * v_oracle_j).sum().item())
    ev_term_j = float((w * v_term_j).sum().item())

    evpi_intra = max(0.0, v_oracle_b - ev_term_j)
    evpi_inter = max(0.0, ev_term_j - v_term_b)
    evpi_tot = max(0.0, v_oracle_b - v_term_b)
    return evpi_tot, evpi_intra, evpi_inter


def bayes_fixed_share_update(
    weights: Tensor, log_liks: Tensor, alpha_fs: float, eta_a: float = 1.0
) -> Tensor:
    """Éq. 1 exacte : mélange Fixed-Share puis mise à jour bayésienne tempérée en log-softmax stable."""
    if not math.isfinite(alpha_fs) or not (0.0 <= alpha_fs < 1.0):
        raise ValueError(f"alpha_fs doit être dans [0, 1) (reçu {alpha_fs})")
    if not math.isfinite(eta_a) or not (0.0 <= eta_a <= 1.0):
        raise ValueError(f"eta_a doit être dans [0, 1] (reçu {eta_a})")
    w = _normalize_weights(weights)
    ll = log_liks.detach().to(device=w.device, dtype=torch.float64)
    if ll.ndim != 1 or ll.shape[0] != w.shape[0]:
        raise ValueError(
            f"Formes incompatibles : weights={tuple(w.shape)}, log_liks={tuple(ll.shape)}"
        )
    if not torch.isfinite(ll).all():
        raise ValueError("log_liks contient des valeurs non finies")

    j_forks = int(w.shape[0])
    w_tilde = (1.0 - float(alpha_fs)) * w + (float(alpha_fs) / float(j_forks))
    if eta_a == 0.0:
        return w_tilde
    log_post = torch.log(w_tilde.clamp_min(_LOG_EPS)) + float(eta_a) * ll
    return torch.softmax(log_post, dim=0)


def _step_rsafebayes(
    sb_state: SafeBayesToolState | None,
    weights_prior: Tensor,
    log_liks: Tensor,
    *,
    alpha_fs: float,
    gamma_sb: float,
    baseline_log_lik: float | None,
    min_eta: float,
    max_eta: float,
) -> tuple[float, SafeBayesToolState, float, float]:
    """Un pas exact R-SafeBayes en 1 équation (`eta = sigmoid(gamma_sb * (R_0 - R_1))`, 0 grille).

    Maintient un postérieur Fixed-Share `w_full` à `eta=1` indépendant du `eta_a` courant (zéro
    gel auto-renforçant sur rupture `B7` ou prior faible `w_true=0.01`), compare le risque attendu
    hors-échantillon `-E_{w_full}[ll]` au risque de base `-ell_ref` avec oubli `alpha_fs`, et
    projette la différence par sigmoïde lisse dans `[min_eta, max_eta]` (atteint `1.0` sans plafond
    sur les outils exacts et `0.0` sur les `Noisy TV`).
    """
    w = _normalize_weights(weights_prior)
    ll = log_liks.detach().to(device=w.device, dtype=torch.float64)
    if ll.ndim != 1 or ll.shape[0] != w.shape[0]:
        raise ValueError(
            f"Formes incompatibles : weights={tuple(w.shape)}, log_liks={tuple(ll.shape)}"
        )
    if not torch.isfinite(ll).all():
        raise ValueError("log_liks contient des valeurs non finies")
    if not math.isfinite(gamma_sb) or gamma_sb <= 0.0:
        raise ValueError(f"gamma_sb doit être fini et > 0 (reçu {gamma_sb})")
    if not (0.0 <= min_eta <= max_eta <= 1.0):
        raise ValueError(f"Bornes eta invalides : min_eta={min_eta}, max_eta={max_eta}")

    j_forks = int(w.shape[0])
    shift = float(ll.max().item())
    ll_s = ll - shift
    ell_marg = float(torch.logsumexp(torch.log(w.clamp_min(_LOG_EPS)) + ll_s, dim=0).item()) + shift
    if baseline_log_lik is None:
        ell_ref = float(torch.logsumexp(ll_s, dim=0).item()) + shift - math.log(float(j_forks))
    else:
        if not math.isfinite(baseline_log_lik):
            raise ValueError(f"baseline_log_lik doit être fini (reçu {baseline_log_lik})")
        ell_ref = float(baseline_log_lik)

    if sb_state is None:
        w_full = w.clone()
        r0_prev, r1_prev = 0.0, 0.0
    else:
        w_full = sb_state.w_full.detach().to(device=w.device, dtype=torch.float64).clone()
        r0_prev, r1_prev = float(sb_state.risk_0), float(sb_state.risk_1)

    wt_full = (1.0 - float(alpha_fs)) * w_full + (float(alpha_fs) / float(j_forks))
    floor_gap = math.log(max(float(alpha_fs) / float(j_forks), 1e-6))
    ll_fs = ll.clamp_min(shift + floor_gap)

    step_r0 = -ell_ref
    step_r1 = -float((wt_full * ll_fs).sum().item())
    new_r0 = (1.0 - float(alpha_fs)) * r0_prev + step_r0
    new_r1 = (1.0 - float(alpha_fs)) * r1_prev + step_r1

    logit_eta = max(-60.0, min(60.0, float(gamma_sb) * (new_r0 - new_r1)))
    sig_eta = 1.0 / (1.0 + math.exp(-logit_eta))
    new_eta = float(min_eta + (max_eta - min_eta) * sig_eta)
    new_w_full = bayes_fixed_share_update(w_full, ll, alpha_fs, eta_a=1.0)
    next_sb = SafeBayesToolState(w_full=new_w_full, risk_0=new_r0, risk_1=new_r1)
    return new_eta, next_sb, ell_marg, ell_ref


def update_safebayes_eta(
    eta_a: float,
    weights_prior: Tensor,
    log_liks: Tensor,
    gamma_sb: float,
    baseline_log_lik: float | None = None,
    *,
    alpha_fs: float = 0.02,
    min_eta: float = 0.0,
    max_eta: float = 1.0,
) -> float:
    """Évalue un pas sans état de la sélection R-SafeBayes (pour appels unitaires simples)."""
    del eta_a
    new_eta, _, _, _ = _step_rsafebayes(
        None,
        weights_prior,
        log_liks,
        alpha_fs=alpha_fs,
        gamma_sb=gamma_sb,
        baseline_log_lik=baseline_log_lik,
        min_eta=min_eta,
        max_eta=max_eta,
    )
    return new_eta


def observe_tool_outcome(
    belief: BeliefState,
    tool_name: str,
    log_liks: Tensor,
    config: ActiveSearchConfig,
    *,
    baseline_log_lik: float | None = None,
) -> BeliefState:
    """Enchaîne calibration R-SafeBayes (grille indépendante) et mise à jour Fixed-Share."""
    w = _normalize_weights(belief.weights)
    prev_sb = belief.tool_sb_states.get(tool_name)
    new_eta, next_sb, ell_marg, ell_ref = _step_rsafebayes(
        prev_sb,
        w,
        log_liks,
        alpha_fs=config.alpha_fs,
        gamma_sb=config.gamma_sb,
        baseline_log_lik=baseline_log_lik,
        min_eta=config.min_eta,
        max_eta=config.max_eta,
    )
    new_weights = bayes_fixed_share_update(w, log_liks, config.alpha_fs, eta_a=new_eta)
    new_etas = dict(belief.tool_etas)
    new_etas[tool_name] = new_eta
    new_counts = dict(belief.tool_obs_counts)
    new_counts[tool_name] = new_counts.get(tool_name, 0) + 1
    new_gains = dict(belief.tool_cum_gain)
    new_gains[tool_name] = new_gains.get(tool_name, 0.0) + (ell_marg - ell_ref)
    new_sb_states = dict(belief.tool_sb_states)
    new_sb_states[tool_name] = next_sb
    return BeliefState(
        weights=new_weights.to(dtype=belief.weights.dtype),
        tool_etas=new_etas,
        tool_obs_counts=new_counts,
        tool_cum_gain=new_gains,
        tool_sb_states=new_sb_states,
    )


def _temper_obs_likelihood_matrix(raw_lik: Tensor, j_forks: int, eta_a: float) -> Tensor:
    """Normalise et tempère `L_{o,j} \\propto P(o | S^{(j)}, a)^{eta_a}` sur le support commun `o`."""
    if raw_lik.ndim != 2 or raw_lik.shape[0] < 1 or raw_lik.shape[1] != j_forks:
        raise ValueError(f"obs_liks doit être 2D [K_o, J={j_forks}] (reçu {tuple(raw_lik.shape)})")
    if not math.isfinite(eta_a) or not (0.0 <= eta_a <= 1.0):
        raise ValueError(f"eta_a doit être dans [0, 1] (reçu {eta_a})")
    mat = raw_lik.detach().to(dtype=torch.float64)
    if not torch.isfinite(mat).all():
        raise ValueError("obs_liks contient des valeurs non finies")
    if float(mat.min().item()) < -1e-12:
        raise ValueError(f"obs_liks contient une valeur négative : {float(mat.min().item())}")
    mat = mat.clamp_min(0.0)
    col_sums = mat.sum(dim=0, keepdim=True)
    if (col_sums <= 0.0).any():
        raise ValueError("Une colonne de obs_liks est identiquement nulle")
    k_o = int(mat.shape[0])
    if eta_a == 0.0:
        return torch.full_like(mat, 1.0 / float(k_o))
    p_norm = mat / col_sums
    if eta_a == 1.0:
        return p_norm
    log_p = torch.where(p_norm > 0.0, torch.log(p_norm.clamp_min(_LOG_EPS)) * eta_a, -math.inf)
    return torch.softmax(log_p, dim=0)


def bellman_evoi_q_values(
    weights: Tensor,
    u_hat: Tensor,
    obs_liks: dict[str, Tensor],
    action_costs: dict[str, float],
    tool_etas: dict[str, float],
    horizon: int = 2,
    imm_rewards: dict[str, float] | None = None,
) -> dict[str, float]:
    """Éq. 2 exacte : récursion Bellman-EVOI à horizon `H` sur support commun `O_cand(a)` (zéro CRN)."""
    if isinstance(horizon, bool) or horizon < 1:
        raise ValueError(f"horizon doit être >= 1 (reçu {horizon})")
    w0 = _normalize_weights(weights)
    j_forks = int(w0.shape[0])
    uh = u_hat.detach().to(device=w0.device, dtype=torch.float64)
    if uh.ndim != 2 or uh.shape[0] != j_forks or uh.shape[1] < 1:
        raise ValueError(
            f"Formes incompatibles : weights={tuple(w0.shape)}, u_hat={tuple(uh.shape)}"
        )
    if not torch.isfinite(uh).all():
        raise ValueError("u_hat contient des valeurs non finies")

    action_names = list(obs_liks.keys())
    if not action_names:
        return {}

    tempered_liks: dict[str, Tensor] = {}
    costs: dict[str, float] = {}
    rewards: dict[str, float] = {}
    for name in action_names:
        if name not in action_costs:
            raise ValueError(f"Coût manquant pour l'action '{name}'")
        c_val = float(action_costs[name])
        if not math.isfinite(c_val):
            raise ValueError(f"Coût non fini pour l'action '{name}' : {c_val}")
        r_val = 0.0 if imm_rewards is None else float(imm_rewards.get(name, 0.0))
        if not math.isfinite(r_val):
            raise ValueError(f"Récompense immédiate non finie pour '{name}' : {r_val}")
        eta_a = float(tool_etas.get(name, 1.0))
        tempered_liks[name] = _temper_obs_likelihood_matrix(obs_liks[name], j_forks, eta_a).to(
            device=w0.device
        )
        costs[name] = c_val
        rewards[name] = r_val

    def _v_term(w: Tensor) -> float:
        return float(torch.matmul(w, uh).max().item())

    def _q_action(w: Tensor, name: str, h_rem: int) -> float:
        lik = tempered_liks[name]  # [K_o, J]
        p_o = torch.matmul(lik, w)  # [K_o]
        expected_v = 0.0
        for o_idx in range(int(lik.shape[0])):
            prob_o = float(p_o[o_idx].item())
            if prob_o <= 1e-15:
                continue
            w_post = (w * lik[o_idx]) / prob_o
            v_next = _v_term(w_post) if h_rem == 1 else _v_state(w_post, h_rem - 1)
            expected_v += prob_o * v_next
        return expected_v + rewards[name] - costs[name]

    def _v_state(w: Tensor, h_rem: int) -> float:
        best = _v_term(w)
        if h_rem > 0:
            for name in action_names:
                q_val = _q_action(w, name, h_rem)
                best = max(best, q_val)
        return best

    return {name: _q_action(w0, name, horizon) for name in action_names}


def think_q_value(
    v_term: float,
    evpi_intra: float,
    delta_k: float,
    path_dist_from_0: float,
    cum_path_len: float,
    c_think: float,
) -> float:
    """Éq. 3 interne exacte : `V_term + EVPI_intra * (delta_k / pi) * eta_traj - c_think`."""
    for label, val in (
        ("v_term", v_term),
        ("evpi_intra", evpi_intra),
        ("delta_k", delta_k),
        ("path_dist_from_0", path_dist_from_0),
        ("cum_path_len", cum_path_len),
        ("c_think", c_think),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{label} doit être fini (reçu {val})")
    if delta_k < 0.0 or path_dist_from_0 < 0.0 or cum_path_len < 0.0 or c_think < 0.0:
        raise ValueError("delta_k, path_dist_from_0, cum_path_len et c_think doivent être >= 0")
    step_frac = min(1.0, float(delta_k) / math.pi)
    eta_traj = min(1.0, float(path_dist_from_0) / (float(cum_path_len) + _TRAJ_EPS))
    return float(v_term) + max(0.0, float(evpi_intra)) * step_frac * eta_traj - float(c_think)


def select_unified_action(
    belief: BeliefState,
    outcome_probs: Tensor,
    utility: UtilityMatrix,
    obs_liks: dict[str, Tensor],
    action_costs: dict[str, float],
    *,
    config: ActiveSearchConfig | None = None,
    imm_rewards: dict[str, float] | None = None,
    c_think: float | None = None,
    delta_k: float = 0.0,
    path_dist_from_0: float = 0.0,
    cum_path_len: float = 0.0,
) -> UnifiedDecision:
    """Éq. 3 complète : arbitre `term` (`answer` / `abstain`), `ext` (`tool` / `ask`) et `think`."""
    cfg = ActiveSearchConfig() if config is None else config
    w = _normalize_weights(belief.weights)
    p_y = _validate_outcome_probs(outcome_probs, j_forks=int(w.shape[0])).to(device=w.device)
    u_hat = expected_terminal_utilities(p_y, utility.u_table)
    v_term, term_idx = terminal_value_and_action(w, u_hat)
    evpi_tot, evpi_intra, evpi_inter = decompose_evpi(w, p_y, utility.u_table)
    q_ext = bellman_evoi_q_values(
        w,
        u_hat,
        obs_liks,
        action_costs,
        belief.tool_etas,
        horizon=cfg.horizon,
        imm_rewards=imm_rewards,
    )
    q_think: float | None = None
    if c_think is not None:
        q_think = think_q_value(
            v_term, evpi_intra, delta_k, path_dist_from_0, cum_path_len, c_think
        )

    best_kind: Literal["term", "ext", "think"] = "term"
    best_name = f"abstain:{term_idx}" if term_idx == utility.abstain_idx else f"answer:{term_idx}"
    best_q = v_term

    for name, q_val in q_ext.items():
        if q_val > best_q + _TIE_TOL:
            best_kind = "ext"
            best_name = name
            best_q = q_val

    if q_think is not None and q_think > best_q + _TIE_TOL:
        best_kind = "think"
        best_name = "think"
        best_q = q_think

    return UnifiedDecision(
        action_kind=best_kind,
        action_name=best_name,
        q_value=best_q,
        v_term=v_term,
        term_action_idx=term_idx,
        evpi_tot=evpi_tot,
        evpi_intra=evpi_intra,
        evpi_inter=evpi_inter,
        q_ext=q_ext,
        q_think=q_think,
    )


def _clone_layer_state(state: BWVMFChunkState) -> BWVMFChunkState:
    """Clone profondément un `BWVMFChunkState` sans partager de stockage mutable."""
    return BWVMFChunkState(
        keys=state.keys.clone(),
        values=state.values.clone(),
        sigma=state.sigma.clone(),
        whitener=state.whitener.clone(),
        counts=state.counts.clone(),
        loc_k=None if state.loc_k is None else state.loc_k.clone(),
        loc_v=None if state.loc_v is None else state.loc_v.clone(),
        loc_g=None if state.loc_g is None else state.loc_g.clone(),
        loc_geff=None if state.loc_geff is None else state.loc_geff.clone(),
        loc_alpha=None if state.loc_alpha is None else state.loc_alpha.clone(),
        loc_len=state.loc_len,
    )


def fork_bw_vmf_states(
    base_states: list[BWVMFChunkState], j_forks: int
) -> list[list[BWVMFChunkState]]:
    """Crée `j_forks` copies indépendantes (non mutantes) d'un état `BWVMFChunkLM` (`B = 1`)."""
    if j_forks < 1:
        raise ValueError(f"j_forks doit être >= 1 (reçu {j_forks})")
    if not base_states:
        raise ValueError("base_states ne doit pas être vide")
    for layer_idx, st in enumerate(base_states):
        if int(st.keys.shape[0]) != 1:
            raise ValueError(
                f"fork_bw_vmf_states exige batch_size=1 à la couche {layer_idx} "
                f"(reçu {int(st.keys.shape[0])})"
            )
    return [[_clone_layer_state(st) for st in base_states] for _ in range(j_forks)]


@torch.no_grad()
def step_manifold_forks(
    model: BWVMFChunkLM,
    base_states: list[BWVMFChunkState],
    hyp_tokens: Tensor,
) -> tuple[list[list[BWVMFChunkState]], Tensor]:
    """Conditionne `J` forks `O(1)` sur la variété par `J` tokens d'hypothèse sans muter `base_states`."""
    if hyp_tokens.ndim != 1 or hyp_tokens.shape[0] < 1:
        raise ValueError(f"hyp_tokens doit être 1D non vide [J] (reçu {tuple(hyp_tokens.shape)})")
    if hyp_tokens.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        raise ValueError(f"hyp_tokens doit être entier (reçu {hyp_tokens.dtype})")
    min_tok = int(hyp_tokens.min().item())
    max_tok = int(hyp_tokens.max().item())
    if min_tok < 0 or max_tok >= model.cfg.vocab_size:
        raise ValueError(
            f"hyp_tokens hors vocabulaire [0, {model.cfg.vocab_size}) : [{min_tok}, {max_tok}]"
        )
    if len(base_states) != len(model.blocks):
        raise ValueError(
            f"Nombre de couches incohérent : len(base_states)={len(base_states)} "
            f"!= {len(model.blocks)}"
        )

    j_forks = int(hyp_tokens.shape[0])
    device = base_states[0].keys.device
    toks = hyp_tokens.to(device=device, dtype=torch.long)
    fork_in = fork_bw_vmf_states(base_states, j_forks)
    fork_out: list[list[BWVMFChunkState]] = []
    logits_list: list[Tensor] = []
    for j in range(j_forks):
        logits_j, _, next_states_j = model.step_decode(toks[j : j + 1], fork_in[j])
        fork_out.append(next_states_j)
        logits_list.append(logits_j[0])
    return fork_out, torch.stack(logits_list, dim=0)
