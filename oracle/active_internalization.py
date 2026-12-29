"""Boucle unifiée Action → Vérifieur Réel → Internalisation (`Meta-Klein-GDN` & `ModdedNanoGPT`).

Implémente strictement §B et §C.3.2 de `reviews/active_internalization_neon_audit.md`
et les correctifs des revues pré-GPU (`reviews/active_internalization_pre_gpu_*.md`) :
  - Constantes sans dimension uniques : `LAMBDA_C = 0.04`, `GAMMA = 5.0`.
  - `SphericalVMFSupport` : vMF-EM doux + Banerjee MLE + log-facteur de Bayes exact
    contre la mesure de Haar (`log_bessel_i_nu`, `bessel_ratio_a_d`).
  - `OpenWorldEVOI` : simplexe monde-ouvert (Éq. 3–6), correction `"trace"` (sans branche
    `UNSAT`, `EVOI=0` si le candidat passe déjà l'entrée visible).
  - `AnytimeLoopWrapper` : énergie libre anytime sans REINFORCE sur `Loop` (Éq. 7) avec
    rétropropagation bicanal propre vers le routeur `p_t` / `baseline_head` et précision FP32.
  - `InternalizationConsolidator` : Fisher empirique exacte sans biais `1/B` + fusion
    pondérée, `m_step` sous `autocast(bf16)` avec recuit `tau` et alignement complet après
    `expand_if_stagnating` (+1 époque post-expansion).
  - `ModdedNanoGPTBaseline` : témoin Transformer iso-paramètres pour `T5`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn.functional as F
from oracle.klein_gdn import (
    KleinGDNBlock,
    exp_sphere,
    normalize_spheres,
)
from oracle.meta_klein_gdn import (
    MacroKleinGDNBlock,
    MacroKleinGDNLayer,
    MetaKleinGDNConfig,
    MetaKleinGDNLM,
    MetaRouterAux,
)
from oracle.pysynth_env import (
    RHO_LOOP,
    SafeASTExecutor,
)
from oracle.unified_od_lm import (
    ModdedNanoGPTConfig,
    ModdedNanoGPTCore,
    match_nanogpt_dff,
)
from torch import Tensor, nn

# Strictement 2 constantes sans dimension
LAMBDA_C: float = 0.04
GAMMA: float = 5.0


# ============================================================================
# 1. Fonctions spéciales Bessel modifiées (sans SciPy, stables sur [1e-3, 1e4])
# ============================================================================
def log_bessel_i_nu(nu: float, kappa: Tensor) -> Tensor:
    """Calcule `ln I_nu(kappa)` en float64 sans overflow pour `kappa in [1e-12, 1e6]`."""
    k = kappa.to(torch.float64).clamp_min(1e-12)
    nu_f = float(nu)

    k_small = k.clamp_max(150.0)
    x = 0.25 * k_small * k_small
    s = torch.ones_like(k_small)
    term = torch.ones_like(k_small)
    for m in range(1, 225):
        term = term * (x / (float(m) * (nu_f + float(m))))
        s = s + term
    log_series = nu_f * torch.log(0.5 * k_small) - math.lgamma(nu_f + 1.0) + torch.log(s)

    nu_eff = max(nu_f, 1e-6)
    z = k / nu_eff
    sq = torch.sqrt(1.0 + z * z)
    eta = sq + torch.log(z / (1.0 + sq))
    t = 1.0 / sq
    t2 = t * t
    t3 = t2 * t
    u1 = (3.0 * t - 5.0 * t3) / 24.0
    u2 = (81.0 * t2 - 462.0 * t2 * t2 + 385.0 * t3 * t3) / 1152.0
    u3 = (
        30375.0 * t3 - 369603.0 * t3 * t2 + 765765.0 * t3 * t2 * t2 - 425425.0 * t3 * t3 * t3
    ) / 414720.0
    poly = (1.0 + u1 / nu_eff + u2 / (nu_eff * nu_eff) + u3 / (nu_eff**3)).clamp_min(1e-12)
    log_debye = nu_eff * eta - 0.5 * torch.log(2.0 * math.pi * nu_eff * sq) + torch.log(poly)

    return torch.where(k <= 150.0, log_series, log_debye)


def bessel_ratio_a_d(d_s: int, kappa: Tensor) -> Tensor:
    """Calcule `A_{d_s}(kappa) = I_{d_s/2}(kappa) / I_{d_s/2 - 1}(kappa)` avec précision machine."""
    nu = 0.5 * float(d_s) - 1.0
    k = kappa.to(torch.float64).clamp_min(1e-12)

    k_small = k.clamp_max(150.0)
    tail = torch.zeros_like(k_small)
    for m in range(220, 0, -1):
        tail = 1.0 / (2.0 * (nu + float(m)) / k_small + tail)

    ratio_large = torch.exp(log_bessel_i_nu(nu + 1.0, k) - log_bessel_i_nu(nu, k)).clamp(0.0, 1.0)
    return torch.where(k <= 150.0, tail, ratio_large)


# ============================================================================
# 2. Détection OOD Sphérique Non-Saturante (`SphericalVMFSupport`)
# ============================================================================
class SphericalVMFSupport(nn.Module):
    """Mélange vMF-EM doux & facteur de Bayes exact contre la mesure de Haar (`Éq. 1–2`)."""

    fitted: Tensor
    n_clusters: Tensor
    log_pi: Tensor
    mu: Tensor
    kappa: Tensor
    log_c_ratio: Tensor
    kappa_a_bar: Tensor

    def __init__(
        self,
        num_heads: int = 8,
        head_dim: int = 48,
        max_clusters: int = 64,
        *,
        kappa_min: float = 1e-3,
        kappa_max: float = 1e4,
    ) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.max_clusters = int(max_clusters)
        self.kappa_min = float(kappa_min)
        self.kappa_max = float(kappa_max)

        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("n_clusters", torch.tensor(0, dtype=torch.long))
        self.register_buffer("log_pi", torch.zeros((max_clusters,), dtype=torch.float64))
        self.register_buffer(
            "mu", torch.zeros((max_clusters, num_heads, head_dim), dtype=torch.float64)
        )
        self.register_buffer("kappa", torch.ones((max_clusters, num_heads), dtype=torch.float64))
        self.register_buffer(
            "log_c_ratio", torch.zeros((max_clusters, num_heads), dtype=torch.float64)
        )
        self.register_buffer("kappa_a_bar", torch.ones((num_heads,), dtype=torch.float64))

    def _compute_log_c_ratio(self, kappa_mat: Tensor) -> Tensor:
        """Calcule `ln(C_{d_s}(kappa) / C_{d_s}(0))` exactement selon Éq. (1)."""
        nu = 0.5 * float(self.head_dim) - 1.0
        lg_half_d = math.lgamma(0.5 * float(self.head_dim))
        return nu * torch.log(0.5 * kappa_mat) - lg_half_d - log_bessel_i_nu(nu, kappa_mat)

    def _init_centers_farthest(self, z_f: Tensor, k_num: int) -> Tensor:
        """Initialisation déterministe par couverture sphérique maximale."""
        n_pts = int(z_f.shape[0])
        if n_pts == 0:
            raise ValueError("z_ver vide")
        centers = torch.empty(
            (k_num, self.num_heads, self.head_dim), device=z_f.device, dtype=torch.float64
        )
        centers[0].copy_(z_f[0])
        best_sim = torch.einsum("nhd,hd->nh", z_f, centers[0]).mean(dim=-1)
        for k in range(1, k_num):
            nxt_idx = int(torch.argmin(best_sim).item())
            centers[k].copy_(z_f[nxt_idx])
            sim_k = torch.einsum("nhd,hd->nh", z_f, centers[k]).mean(dim=-1)
            best_sim = torch.maximum(best_sim, sim_k)
        return centers

    @torch.no_grad()
    def fit(self, z_ver: Tensor, n_iters: int = 25) -> None:
        """Ajuste le mélange vMF-EM doux + estimateur MLE de Banerjee sur `Z_ver [N, H, d_s]`."""
        if (
            z_ver.ndim != 3
            or int(z_ver.shape[1]) != self.num_heads
            or int(z_ver.shape[2]) != self.head_dim
        ):
            raise ValueError(
                f"Forme attendue [N, {self.num_heads}, {self.head_dim}], reçu {tuple(z_ver.shape)}"
            )
        n_pts = int(z_ver.shape[0])
        if n_pts < 1:
            raise ValueError("SphericalVMFSupport.fit exige N >= 1")

        z_f = F.normalize(z_ver.detach().to(torch.float64), p=2.0, dim=-1, eps=1e-12)
        k_num = min(self.max_clusters, max(8, math.floor(math.sqrt(float(n_pts)))), n_pts)

        mu_k = self._init_centers_farthest(z_f, k_num)
        kappa_k = torch.full(
            (k_num, self.num_heads), float(self.head_dim), device=z_f.device, dtype=torch.float64
        )
        pi_k = torch.full((k_num,), 1.0 / float(k_num), device=z_f.device, dtype=torch.float64)
        log_c_k = self._compute_log_c_ratio(kappa_k)
        d_s = float(self.head_dim)

        for _ in range(max(1, int(n_iters))):
            dots = torch.einsum("nhd,khd->nkh", z_f, mu_k)
            ell = kappa_k.unsqueeze(0) * dots + log_c_k.unsqueeze(0)
            log_resp_unnorm = torch.log(pi_k.clamp_min(1e-12)).unsqueeze(0) + ell.sum(dim=-1)
            gamma_ik = torch.softmax(log_resp_unnorm, dim=-1)

            n_k = gamma_ik.sum(dim=0)
            pi_k = (n_k + 1e-6) / (float(n_pts) + float(k_num) * 1e-6)
            r_sum = torch.einsum("nk,nhd->khd", gamma_ik, z_f)
            r_norm = r_sum.norm(p=2.0, dim=-1)
            valid_k = n_k > 1e-6

            mu_new = F.normalize(r_sum, p=2.0, dim=-1, eps=1e-12)
            mu_k = torch.where(
                (r_norm > 1e-12).unsqueeze(-1) & valid_k.view(k_num, 1, 1),
                mu_new,
                mu_k,
            )

            r_bar = (r_norm / n_k.clamp_min(1e-12).unsqueeze(-1)).clamp(1e-6, 0.9999)
            kappa_banerjee = (r_bar * (d_s - r_bar * r_bar)) / (1.0 - r_bar * r_bar)
            kappa_new = kappa_banerjee.clamp(self.kappa_min, self.kappa_max)
            kappa_k = torch.where(valid_k.unsqueeze(-1), kappa_new, kappa_k)
            log_c_k = self._compute_log_c_ratio(kappa_k)

        self.n_clusters.fill_(k_num)
        self.log_pi.zero_()
        self.log_pi[:k_num].copy_(torch.log(pi_k.clamp_min(1e-12)))
        self.mu.zero_()
        self.mu[:k_num].copy_(mu_k)
        self.kappa.fill_(1.0)
        self.kappa[:k_num].copy_(kappa_k)
        self.log_c_ratio.zero_()
        self.log_c_ratio[:k_num].copy_(log_c_k)

        kappa_bar_h = (pi_k.unsqueeze(-1) * kappa_k).sum(dim=0)
        a_d_h = bessel_ratio_a_d(self.head_dim, kappa_bar_h)
        self.kappa_a_bar.copy_(kappa_bar_h * a_d_h)
        self.fitted.fill_(True)

    @torch.no_grad()
    def support_details(self, z: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Retourne `(w_id, w_joint, w_marg)` selon Éq. (1–2) pour `z [B, H, d_s]`."""
        bsz = int(z.shape[0])
        if not bool(self.fitted.item()) or int(self.n_clusters.item()) == 0:
            zeros = torch.zeros((bsz,), device=z.device, dtype=z.dtype)
            return zeros, zeros, zeros

        k_act = int(self.n_clusters.item())
        z_f = F.normalize(z.detach().to(torch.float64), p=2.0, dim=-1, eps=1e-12)
        mu_act = self.mu[:k_act].to(z_f.device)
        kap_act = self.kappa[:k_act].to(z_f.device)
        lcr_act = self.log_c_ratio[:k_act].to(z_f.device)
        lpi_act = self.log_pi[:k_act].to(z_f.device)

        dots = torch.einsum("bhd,khd->bkh", z_f, mu_act)
        ell = kap_act.unsqueeze(0) * dots + lcr_act.unsqueeze(0)

        log_joint = torch.logsumexp(lpi_act.unsqueeze(0) + ell.sum(dim=-1), dim=-1)
        w_joint = torch.sigmoid(log_joint)

        log_marg_h = torch.logsumexp(lpi_act.view(1, k_act, 1) + ell, dim=1)
        w_marg = torch.sigmoid(log_marg_h).prod(dim=-1)

        w_id = w_joint * w_marg
        return w_id.to(z.dtype), w_joint.to(z.dtype), w_marg.to(z.dtype)

    @torch.no_grad()
    def support_weight(self, z: Tensor) -> Tensor:
        """Retourne `w_id(z) = w_joint(z) * w_marg(z) in (0, 1)`."""
        return self.support_details(z)[0]


# ============================================================================
# 3. Simplexe Monde-Ouvert & EVOI Analytique Exact (`OpenWorldEVOI`)
# ============================================================================
ProbeSig = tuple[tuple[bool, int | tuple[int, ...] | None, str | None], ...]


@dataclass(frozen=True)
class HypothesisClass:
    """Classe d'équivalence comportementale `C_m` issue du regroupement du beam."""

    rep_code: str
    prob_id: float
    signature: ProbeSig


@dataclass(frozen=True)
class OpenBelief:
    """Croyance calibrée sur le simplexe monde-ouvert `(C_1..C_{M'}, bot, y_other)`."""

    classes: tuple[HypothesisClass, ...]
    q_classes: tuple[float, ...]
    q_bot: float
    q_other: float
    w_id: float
    pi_bot: float
    queried_oracle_inputs: frozenset[tuple[int, ...]] = field(default_factory=frozenset)
    observed_traces: frozenset[tuple[str, tuple[int, ...]]] = field(default_factory=frozenset)
    visible_passing_traces: frozenset[tuple[str, tuple[int, ...]]] = field(
        default_factory=frozenset
    )


@dataclass(frozen=True)
class ActionCandidate:
    """Action externe candidate (`oracle`, `trace`, ou `tv`)."""

    kind: Literal["oracle", "trace", "tv"]
    cost: float
    inp: tuple[int, ...] = ()
    target_code: str = ""
    target_class_idx: int = 0
    candidate_outputs: tuple[object, ...] = ()
    target_already_passes: bool = False


@dataclass(frozen=True)
class Decision:
    """Décision optimale retournée par `OpenWorldEVOI.select_decision`."""

    kind: Literal["Ans", "Abst", "Act"]
    code: str | None = None
    action: ActionCandidate | None = None
    r_stop: float = 0.0
    best_evoi: float = 0.0
    best_net_gain: float = 0.0


def _freeze_sig_val(val: int | list[int] | None) -> int | tuple[int, ...] | None:
    if isinstance(val, list):
        return tuple(val)
    return val


class OpenWorldEVOI:
    """Arbitrage décisionnel monde-ouvert exact (Éq. 3–6) avec 2 constantes `(lambda_c, gamma)`."""

    def __init__(self, lambda_c: float = LAMBDA_C, gamma: float = GAMMA) -> None:
        self.lambda_c = float(lambda_c)
        self.gamma = float(gamma)

    def build_belief(
        self,
        w_id: float,
        beam_codes: list[str],
        verifier_probs: list[float],
        p_bot_id: float,
        pi_bot: float,
        probe_inputs: list[list[int]] | None = None,
        executor: SafeASTExecutor | None = None,
        *,
        queried_oracle_inputs: frozenset[tuple[int, ...]] = frozenset(),
        observed_traces: frozenset[tuple[str, tuple[int, ...]]] = frozenset(),
        visible_passing_traces: frozenset[tuple[str, tuple[int, ...]]] = frozenset(),
        n_extra_oracle_passed: int = 0,
    ) -> OpenBelief:
        """Regroupe les candidats du beam par comportement et construit le simplexe (Éq. 3)."""
        if len(beam_codes) != len(verifier_probs):
            raise ValueError("beam_codes et verifier_probs doivent avoir la même longueur")

        w_clamped = min(1.0, max(0.0, float(w_id)))
        p_bot = min(1.0, max(0.0, float(p_bot_id)))
        pi_b = min(1.0, max(0.0, float(pi_bot)))

        classes: list[HypothesisClass] = []
        if beam_codes:
            grouped: dict[ProbeSig, list[tuple[str, float]]] = {}
            ex = executor or SafeASTExecutor(fuel_limit=256)
            probes = probe_inputs or []
            for code, prob in zip(beam_codes, verifier_probs, strict=True):
                if probes:
                    sig: ProbeSig = tuple(
                        (r.ok, _freeze_sig_val(r.value), r.error_type)
                        for r in (ex.run(code, inp) for inp in probes)
                    )
                else:
                    sig = ((True, None, code.strip()),)
                grouped.setdefault(sig, []).append((code, min(1.0, max(0.0, float(prob)))))

            extra_k = max(0, int(n_extra_oracle_passed))
            likelihood_decay = 0.25**extra_k if extra_k > 0 else 1.0
            for sig, members in grouped.items():
                best_code, _ = max(members, key=lambda item: item[1])
                c_cls = min(1.0, sum(p for _, p in members))
                if extra_k > 0:
                    c_cls = min(1.0, max(0.0, 1.0 - (1.0 - c_cls) * likelihood_decay))
                classes.append(HypothesisClass(rep_code=best_code, prob_id=c_cls, signature=sig))

        sum_c = sum(cls.prob_id for cls in classes)
        denom = max(1.0, sum_c)
        q_list = [w_clamped * (1.0 - p_bot) * (cls.prob_id / denom) for cls in classes]
        q_bot = w_clamped * p_bot + (1.0 - w_clamped) * pi_b
        q_other = max(0.0, 1.0 - q_bot - sum(q_list))

        tot = sum(q_list) + q_bot + q_other
        if tot > 0.0 and abs(tot - 1.0) > 1e-12:
            q_list = [q / tot for q in q_list]
            q_bot /= tot
            q_other /= tot

        return OpenBelief(
            classes=tuple(classes),
            q_classes=tuple(q_list),
            q_bot=q_bot,
            q_other=q_other,
            w_id=w_clamped,
            pi_bot=pi_b,
            queried_oracle_inputs=queried_oracle_inputs,
            observed_traces=observed_traces,
            visible_passing_traces=visible_passing_traces,
        )

    def _risk_from_probs(self, q_classes: tuple[float, ...], q_bot: float, h0: float) -> float:
        q_max = max(q_classes) if q_classes else 0.0
        return float(h0) * min(self.gamma * (1.0 - q_max), 1.0 - q_bot)

    def _repaired_q_max(
        self, q_post_c: tuple[float, ...], q_post_other: float, r_a: float
    ) -> float:
        del r_a
        return max(max(q_post_c, default=0.0), q_post_other)

    def _ans_risk(self, q_max: float, h0: float) -> float:
        return float(h0) * self.gamma * (1.0 - q_max)

    def _abst_risk(self, q_bot: float, h0: float) -> float:
        return float(h0) * (1.0 - q_bot)

    def terminal_risk(self, belief: OpenBelief, h0: float) -> float:
        """Calcule $\\mathcal{R}_{\\text{stop}}(q)$ exactement selon Éq. (4)."""
        return self._risk_from_probs(belief.q_classes, belief.q_bot, h0)

    def compute_evoi(
        self,
        action: ActionCandidate,
        belief: OpenBelief,
        h0: float,
        repair_rate_t: float,
        executor: SafeASTExecutor | None = None,
    ) -> float:
        """Calcule l'EVOI analytique monde-ouvert exact selon Éq. (5–6)."""
        r_stop_prior = self.terminal_risk(belief, h0)
        if r_stop_prior <= 0.0:
            return 0.0

        r_a = min(1.0, max(0.0, float(repair_rate_t)))
        m_prime = len(belief.q_classes)

        if action.kind == "tv":
            obs_probs = (0.5, 0.5)
            expected_post = 0.0
            for p_o in obs_probs:
                eta_o = 1.0 - min(1.0, p_o / p_o)
                r_post = (1.0 - r_a * eta_o) * r_stop_prior
                expected_post += p_o * r_post
            return max(0.0, r_stop_prior - expected_post)

        if action.kind == "oracle":
            if action.inp in belief.queried_oracle_inputs:
                return 0.0
            if action.candidate_outputs and len(action.candidate_outputs) == m_prime:
                cls_outs = list(action.candidate_outputs)
            else:
                ex = executor or SafeASTExecutor(fuel_limit=256)
                inp_list = list(action.inp)
                cls_outs = []
                for cls in belief.classes:
                    res = ex.run(cls.rep_code, inp_list)
                    cls_outs.append(
                        ("OK", _freeze_sig_val(res.value)) if res.ok else ("ERR", res.error_type)
                    )

            unique_obs: list[object] = []
            for out in cls_outs:
                if out not in unique_obs:
                    unique_obs.append(out)
            obs_unsat = ("__UNSAT__",)
            obs_new = ("__V_NEW__",)
            outcomes: list[object] = [*unique_obs, obs_unsat, obs_new]

            expected_post = 0.0
            sum_q_beam = sum(belief.q_classes)
            for o in outcomes:
                p_o_c = [1.0 if cls_outs[m] == o else 0.0 for m in range(m_prime)]
                p_o_bot = 1.0 if o == obs_unsat else 0.0
                p_o_other = 1.0 if o == obs_new else 0.0

                p_o = (
                    sum(belief.q_classes[m] * p_o_c[m] for m in range(m_prime))
                    + belief.q_bot * p_o_bot
                    + belief.q_other * p_o_other
                )
                if p_o <= 1e-15:
                    continue

                q_post_c = tuple(belief.q_classes[m] * p_o_c[m] / p_o for m in range(m_prime))
                q_post_bot = belief.q_bot * p_o_bot / p_o
                q_post_other = belief.q_other * p_o_other / p_o

                if sum_q_beam > 0.0:
                    p_beam = (
                        sum(belief.q_classes[m] * p_o_c[m] for m in range(m_prime)) / sum_q_beam
                    )
                elif m_prime > 0:
                    p_beam = sum(p_o_c) / float(m_prime)
                else:
                    p_beam = 0.0

                eta_o = 0.0 if p_o_other <= 0.0 else max(0.0, 1.0 - min(1.0, p_beam / p_o_other))
                r_stop_post = self._risk_from_probs(q_post_c, q_post_bot, h0)
                q_max_post = self._repaired_q_max(q_post_c, q_post_other, r_a)
                r_repaired = self._risk_from_probs((q_max_post,), q_post_bot, h0)
                r_post_o = (1.0 - r_a * eta_o) * r_stop_post + (r_a * eta_o) * r_repaired
                expected_post += p_o * r_post_o
            return max(0.0, r_stop_prior - expected_post)

        # action.kind == "trace" : ne détecte jamais UNSAT (seules issues PASS / FAIL)
        if m_prime == 0:
            return 0.0
        if (action.target_code, action.inp) in belief.observed_traces:
            return 0.0
        already_passes = (
            action.target_already_passes
            or (action.target_code, action.inp) in belief.visible_passing_traces
        )
        if already_passes:
            return 0.0

        sum_q_beam = sum(belief.q_classes)
        expected_post = 0.0
        tgt_idx = int(action.target_class_idx)
        for o in ("PASS", "FAIL"):
            if o == "PASS":
                p_o_c = [1.0 if m == tgt_idx else 0.0 for m in range(m_prime)]
                p_o_bot = 0.0
                p_o_other = 0.0
            else:
                p_o_c = [0.0 if m == tgt_idx else 1.0 for m in range(m_prime)]
                p_o_bot = 1.0
                p_o_other = 1.0

            p_o = (
                sum(belief.q_classes[m] * p_o_c[m] for m in range(m_prime))
                + belief.q_bot * p_o_bot
                + belief.q_other * p_o_other
            )
            if p_o <= 1e-15:
                continue

            q_post_c = tuple(belief.q_classes[m] * p_o_c[m] / p_o for m in range(m_prime))
            q_post_bot = belief.q_bot * p_o_bot / p_o
            q_post_other = belief.q_other * p_o_other / p_o

            if sum_q_beam > 0.0:
                p_beam = sum(belief.q_classes[m] * p_o_c[m] for m in range(m_prime)) / sum_q_beam
            elif m_prime > 0:
                p_beam = sum(p_o_c) / float(m_prime)
            else:
                p_beam = 0.0

            eta_o = 0.0 if p_o_other <= 0.0 else max(0.0, 1.0 - min(1.0, p_beam / p_o_other))
            r_stop_post = self._risk_from_probs(q_post_c, q_post_bot, h0)
            q_max_post = self._repaired_q_max(q_post_c, q_post_other, r_a)
            r_repaired = self._risk_from_probs((q_max_post,), q_post_bot, h0)
            r_post_o = (1.0 - r_a * eta_o) * r_stop_post + (r_a * eta_o) * r_repaired
            expected_post += p_o * r_post_o

        return max(0.0, r_stop_prior - expected_post)

    def select_decision(
        self,
        belief: OpenBelief,
        candidate_actions: list[ActionCandidate],
        h0: float,
        repair_rates: dict[str, float],
        executor: SafeASTExecutor | None = None,
    ) -> Decision:
        """Choisit `Ans`, `Abst`, ou `Act(a*)` maximisant utilité espérée moins coût physique."""
        r_stop = self.terminal_risk(belief, h0)
        q_max = max(belief.q_classes) if belief.q_classes else 0.0
        best_cls_idx = (
            max(range(len(belief.q_classes)), key=lambda i: belief.q_classes[i])
            if belief.q_classes
            else -1
        )
        ans_risk = self._ans_risk(q_max, h0)
        abst_risk = self._abst_risk(belief.q_bot, h0)

        best_action: ActionCandidate | None = None
        best_evoi = 0.0
        best_net = 0.0
        for act in candidate_actions:
            rate = float(repair_rates.get(act.kind, 0.5))
            evoi = self.compute_evoi(act, belief, h0, rate, executor=executor)
            net = evoi - self.lambda_c * float(act.cost)
            if net > best_net:
                best_net = net
                best_evoi = evoi
                best_action = act

        if best_action is not None and best_net > 0.0:
            return Decision(
                kind="Act",
                code=None,
                action=best_action,
                r_stop=r_stop,
                best_evoi=best_evoi,
                best_net_gain=best_net,
            )

        if best_cls_idx >= 0 and ans_risk <= abst_risk:
            return Decision(
                kind="Ans",
                code=belief.classes[best_cls_idx].rep_code,
                action=None,
                r_stop=r_stop,
                best_evoi=best_evoi,
                best_net_gain=best_net,
            )
        return Decision(
            kind="Abst",
            code=None,
            action=None,
            r_stop=r_stop,
            best_evoi=best_evoi,
            best_net_gain=best_net,
        )


# ============================================================================
# 4. Boucle Anytime sans REINFORCE (`AnytimeLoopWrapper`)
# ============================================================================
@dataclass(frozen=True)
class AnytimeInferResult:
    """Résultat de `AnytimeLoopWrapper.infer_equilibrium`."""

    z_star: Tensor  # [B, H, d_s]
    logits_star: Tensor  # [B, T, V]
    k_used: int
    risks: tuple[float, ...]
    belief: OpenBelief


def _gather_query_spheres(st_dec: Tensor, query_pos: Tensor | int | None) -> Tensor:
    """Extrait l'état sphérique `[B, H, d_s]` à la position de décision en FP32."""
    st_f = st_dec.float()
    if query_pos is None:
        return st_f[:, -1]
    if isinstance(query_pos, int):
        return st_f[:, query_pos]
    bsz = int(st_f.shape[0])
    idx = torch.arange(bsz, device=st_f.device, dtype=torch.long)
    return st_f[idx, query_pos.to(device=st_f.device, dtype=torch.long)]


class AnytimeLoopWrapper(nn.Module):
    """Enveloppe déterministe `k = 0..K_max` sans second routeur REINFORCE (Éq. 7)."""

    def __init__(
        self,
        backbone: MetaKleinGDNLM,
        *,
        rho_loop: float = RHO_LOOP,
        k_max: int = 3,
        lambda_c: float = LAMBDA_C,
    ) -> None:
        super().__init__()
        if k_max < 0:
            raise ValueError(f"k_max doit être >= 0 (reçu {k_max})")
        self.backbone = backbone
        self.rho_loop = float(rho_loop)
        self.k_max = int(k_max)
        self.lambda_c = float(lambda_c)

    def _run_k_states(
        self,
        input_ids: Tensor,
        *,
        max_k: int | None = None,
        force_z: Tensor | None = None,
    ) -> tuple[list[Tensor], list[Tensor], MetaRouterAux]:
        """Exécute `k = 0..max_k` sur `MetaKleinGDNLM` et retourne `(st_decs, logits_list, aux)`."""
        k_top = self.k_max if max_k is None else int(max_k)
        x0 = self.backbone._resolve_init(input_ids, None)
        st_enc = self.backbone._run_enc(x0)

        st_dec_0 = self.backbone._run_dec(st_enc, x0)
        st_decs: list[Tensor] = [st_dec_0]
        logits_list: list[Tensor] = [self.backbone._readout_logits(st_dec_0)]

        aux = self.backbone.router(st_enc, force_z=force_z)
        if k_top >= 1:
            pack = self.backbone._run_macro_varlen(
                st_enc, aux.z_t, aux.log_p, output_final_state=True
            )
            assert pack.s_macro is not None
            st_cur = pack.st_macro_real
            for k in range(1, k_top + 1):
                if k >= 2:
                    st_cur = self.backbone._run_macro_read_only(
                        st_cur,
                        pack.u_k,
                        pack.s_macro,
                        pack.pos_real,
                        pack.batch_idx,
                        pack.k_max,
                    )
                delta_table = self.backbone._build_delta_table(st_cur, pack.u_k)
                st_dec_in = self.backbone._zoh_broadcast(st_enc, aux.z_t, delta_table)
                st_dec_k = self.backbone._run_dec(st_dec_in, x0)
                st_decs.append(st_dec_k)
                logits_list.append(self.backbone._readout_logits(st_dec_k))

        return st_decs, logits_list, aux

    def train_free_energy_with_state(
        self,
        x: Tensor,
        y: Tensor,
        tau: float = 1.0,
        *,
        query_pos: Tensor | int | None = None,
        force_z: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, float]]:
        """Calcule l'énergie libre softmin (Éq. 7) + terme bicanal routeur + `z_agg` FP32."""
        if tau <= 0.0:
            raise ValueError(f"tau doit être > 0 (reçu {tau})")
        st_decs, logits_list, aux = self._run_k_states(x, max_k=self.k_max, force_z=force_z)
        p_t = aux.p_t.float()
        log_p = aux.log_p.float()
        log_1mp = aux.log_1mp.float()
        z_t = aux.z_t.float()
        b_hat = aux.b_hat.float()
        p_sum = p_t.sum(dim=1)

        valid = y != -100
        n_valid = valid.sum().clamp_min(1)

        f_per_k: list[Tensor] = []
        nll_per_k: list[Tensor] = []
        ell_bt_list: list[Tensor] = []
        for k, logits_k in enumerate(logits_list):
            ell_bt = F.cross_entropy(
                logits_k.float().reshape(-1, int(logits_k.shape[-1])),
                y.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape_as(y)
            ell_bt_list.append(ell_bt)
            nll_b = ell_bt.sum(dim=1)
            cost_b = (
                torch.zeros_like(nll_b)
                if k == 0
                else self.lambda_c * (p_sum + float(k) * self.rho_loop)
            )
            f_per_k.append(nll_b + cost_b)
            nll_per_k.append(nll_b)

        f_stack = torch.stack(f_per_k, dim=0)
        f_int_b = -float(tau) * torch.logsumexp(-f_stack / float(tau), dim=0)
        weights_k = torch.softmax(-f_stack / float(tau), dim=0)

        # Terme bicanal pour propager gradient NLL -> p_t et baseline_head (sans REINFORCE sur Loop)
        router_loss = torch.zeros((), device=x.device, dtype=torch.float32)
        if len(ell_bt_list) > 1 and force_z is None:
            ell_macro = ell_bt_list[1]
            loss_base = (((b_hat - ell_macro.detach()) ** 2) * valid).sum() / n_valid
            r_tok = torch.where(valid, (ell_macro - b_hat).detach(), 0.0)
            p_cum = torch.cumsum(r_tok, dim=1)
            p_prev = F.pad(p_cum[:, :-1], (1, 0), value=0.0)
            seg_id = torch.cumsum(z_t.long(), dim=1)
            is_seg_end = F.pad(z_t[:, 1:].bool(), (0, 1), value=True)
            end_b, end_t = is_seg_end.nonzero(as_tuple=True)
            p_end = torch.zeros((int(x.shape[0]), int(x.shape[1]) + 1), device=x.device)
            p_end[end_b, seg_id[end_b, end_t]] = p_cum[end_b, end_t]
            r_seg = p_end.gather(1, seg_id) - p_prev
            loss_sf = (r_seg * (z_t * log_p + (1.0 - z_t) * log_1mp)).sum() / n_valid
            h_p = -(p_t * log_p + (1.0 - p_t) * log_1mp)
            router_loss = loss_base + loss_sf - self.backbone.cfg.tau * h_p.mean()

        z_stack = torch.stack(
            [_gather_query_spheres(st_k, query_pos).float() for st_k in st_decs], dim=0
        )
        z_agg = F.normalize(
            (weights_k.unsqueeze(-1).unsqueeze(-1) * z_stack).sum(dim=0),
            p=2.0,
            dim=-1,
            eps=1e-12,
        )

        k_indices = torch.arange(len(f_per_k), device=x.device, dtype=torch.float32).unsqueeze(1)
        expected_k = float((weights_k * k_indices).sum(dim=0).mean().item())
        metrics = {
            "free_energy": float(f_int_b.detach().mean().item()),
            "nll_k0": float(nll_per_k[0].detach().mean().item()),
            "expected_k": expected_k,
            "p_macro_mean": float(p_t.detach().mean().item()),
        }
        return f_int_b.mean() + router_loss, z_agg, metrics

    def train_free_energy(
        self,
        x: Tensor,
        y: Tensor,
        tau: float = 1.0,
        *,
        query_pos: Tensor | int | None = None,
        force_z: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Calcule la perte énergie libre anytime déterministe (Éq. 7) sans REINFORCE."""
        loss, _, metrics = self.train_free_energy_with_state(
            x, y, tau=tau, query_pos=query_pos, force_z=force_z
        )
        return loss, metrics

    @torch.no_grad()
    def infer_equilibrium(
        self,
        x: Tensor,
        h0: float,
        support_model: SphericalVMFSupport,
        verifier_head: nn.Module,
        bot_head: nn.Module,
        *,
        pi_bot: float = 0.15,
        evoi_policy: OpenWorldEVOI | None = None,
        query_pos: Tensor | int | None = None,
        force_z: Tensor | None = None,
        beam_codes_per_k: list[list[str]] | None = None,
    ) -> AnytimeInferResult:
        """Boucle déterministe avec sortie `k=0` si `R_0 <= lambda_c*rho_loop` et arrêt `Delta R <= lambda_c*rho_loop`."""
        policy = evoi_policy or OpenWorldEVOI(lambda_c=self.lambda_c, gamma=GAMMA)
        step_cost = self.lambda_c * self.rho_loop

        x0 = self.backbone._resolve_init(x, None)
        st_enc = self.backbone._run_enc(x0)

        def eval_step(st_dec: Tensor, k_idx: int) -> tuple[Tensor, float, OpenBelief]:
            z_k = _gather_query_spheres(st_dec, query_pos)
            w_id_t = support_model.support_weight(z_k)
            z_flat = z_k.reshape(int(z_k.shape[0]), -1).float()
            c_val = float(torch.sigmoid(verifier_head(z_flat)).mean().item())
            p_bot = float(torch.sigmoid(bot_head(z_flat)).mean().item())
            w_val = float(w_id_t.mean().item())
            codes = (
                beam_codes_per_k[k_idx]
                if (beam_codes_per_k is not None and k_idx < len(beam_codes_per_k))
                else ["def f(xs):\n    return xs"]
            )
            belief = policy.build_belief(
                w_id=w_val,
                beam_codes=codes,
                verifier_probs=[c_val for _ in codes],
                p_bot_id=p_bot,
                pi_bot=pi_bot,
            )
            return z_k, policy.terminal_risk(belief, h0), belief

        st_dec_0 = self.backbone._run_dec(st_enc, x0)
        logits_0 = self.backbone._readout_logits(st_dec_0)
        z_0, r_0, bel_0 = eval_step(st_dec_0, 0)

        z_hist = [z_0]
        logits_hist = [logits_0]
        risk_hist = [r_0]
        bel_hist = [bel_0]

        if r_0 <= step_cost or self.k_max == 0:
            return AnytimeInferResult(
                z_star=z_0,
                logits_star=logits_0,
                k_used=0,
                risks=tuple(risk_hist),
                belief=bel_0,
            )

        aux = self.backbone.router(st_enc, force_z=force_z)
        pack = self.backbone._run_macro_varlen(st_enc, aux.z_t, aux.log_p, output_final_state=True)
        assert pack.s_macro is not None
        st_cur = pack.st_macro_real

        for k in range(self.k_max):
            if k >= 1:
                st_cur = self.backbone._run_macro_read_only(
                    st_cur,
                    pack.u_k,
                    pack.s_macro,
                    pack.pos_real,
                    pack.batch_idx,
                    pack.k_max,
                )
            delta_table = self.backbone._build_delta_table(st_cur, pack.u_k)
            st_dec_in = self.backbone._zoh_broadcast(st_enc, aux.z_t, delta_table)
            st_dec_nxt = self.backbone._run_dec(st_dec_in, x0)
            logits_nxt = self.backbone._readout_logits(st_dec_nxt)
            z_nxt, r_nxt, bel_nxt = eval_step(st_dec_nxt, k + 1)

            z_hist.append(z_nxt)
            logits_hist.append(logits_nxt)
            risk_hist.append(r_nxt)
            bel_hist.append(bel_nxt)

            if (risk_hist[k] - r_nxt) <= step_cost:
                break

        best_j = min(
            range(len(risk_hist)),
            key=lambda j: risk_hist[j] + float(j) * step_cost,
        )
        return AnytimeInferResult(
            z_star=z_hist[best_j],
            logits_star=logits_hist[best_j],
            k_used=best_j,
            risks=tuple(risk_hist),
            belief=bel_hist[best_j],
        )


# ============================================================================
# 5. Expansion zéro-choc `expand_meta_klein_heads` & Utilitaires Fisher/Consolidation
# ============================================================================
def _copy_linear_expand(
    old_lin: nn.Linear,
    new_lin: nn.Linear,
    old_d: int,
    *,
    zero_new_out: bool,
    init_new_std: float,
) -> None:
    """Copie `old_lin` dans `new_lin` avec isolation stricte des nouveaux canaux (`Δlogits = 0`)."""
    with torch.no_grad():
        new_lin.weight[:old_d, :old_d].copy_(old_lin.weight)
        if int(new_lin.weight.shape[1]) > old_d:
            new_lin.weight[:old_d, old_d:].zero_()
        if int(new_lin.weight.shape[0]) > old_d:
            if zero_new_out:
                new_lin.weight[old_d:, :].zero_()
            else:
                nn.init.normal_(new_lin.weight[old_d:, :], std=init_new_std)


def _copy_klein_block_expand(
    old_blk: KleinGDNBlock,
    new_blk: KleinGDNBlock,
    old_h: int,
    new_h: int,
    old_d: int,
    new_d: int,
) -> None:
    """Copie un bloc Micro/Macro `KleinGDNBlock` en préservant exactement les anciennes têtes."""
    with torch.no_grad():
        if old_blk.lam_0 is not None and new_blk.lam_0 is not None:
            new_blk.lam_0.copy_(old_blk.lam_0)

        om, nm = old_blk.mem, new_blk.mem
        qkv_std = 0.5 / math.sqrt(float(new_d))
        for o_lin, n_lin in ((om.w_q, nm.w_q), (om.w_k, nm.w_k), (om.w_v, nm.w_v)):
            _copy_linear_expand(o_lin, n_lin, old_d, zero_new_out=False, init_new_std=qkv_std)
        _copy_linear_expand(om.w_o, nm.w_o, old_d, zero_new_out=True, init_new_std=0.0)

        for g_idx in range(3):
            o_off = g_idx * old_h
            n_off = g_idx * new_h
            nm.w_gates.weight[n_off : n_off + old_h, :old_d].copy_(
                om.w_gates.weight[o_off : o_off + old_h, :old_d]
            )
            nm.w_gates.bias[n_off : n_off + old_h].copy_(om.w_gates.bias[o_off : o_off + old_h])
            if new_h > old_h:
                nm.w_gates.weight[n_off : n_off + old_h, old_d:].zero_()
                nn.init.normal_(nm.w_gates.weight[n_off + old_h : n_off + new_h, :], std=0.02)

        nm.p_rkhs[:old_h].copy_(om.p_rkhs)
        nm.raw_tau[:old_h].copy_(om.raw_tau)
        nm.raw_omega[:old_h].copy_(om.raw_omega)
        if isinstance(om, MacroKleinGDNLayer) and isinstance(nm, MacroKleinGDNLayer):
            nm.omega_mask[:old_h].copy_(om.omega_mask)

        for o_lin, n_lin in ((old_blk.ff_gate, new_blk.ff_gate), (old_blk.ff_up, new_blk.ff_up)):
            n_lin.weight[:, :old_d].copy_(o_lin.weight)
            if new_d > old_d:
                n_lin.weight[:, old_d:].zero_()

        new_blk.ff_down.weight[:old_d, :].copy_(old_blk.ff_down.weight)
        if new_d > old_d:
            new_blk.ff_down.weight[old_d:, :].zero_()


def expand_meta_klein_heads(model: MetaKleinGDNLM, delta_heads: int) -> MetaKleinGDNLM:
    """Expansion zéro-choc de `MetaKleinGDNLM` ajoutant `delta_heads` têtes orthogonales (`max |Δlogits| < 1e-6`)."""
    if delta_heads <= 0:
        raise ValueError(f"delta_heads doit être > 0 (reçu {delta_heads})")
    old_cfg = model.cfg
    if old_cfg.tie_weights:
        raise ValueError("expand_meta_klein_heads exige tie_weights=False")

    old_h = old_cfg.n_heads
    new_h = old_h + int(delta_heads)
    hd = old_cfg.head_dim
    old_d = old_cfg.d_model
    new_d = new_h * hd

    new_cfg = MetaKleinGDNConfig(
        vocab_size=old_cfg.vocab_size,
        tie_weights=old_cfg.tie_weights,
        d_model=new_d,
        n_heads=new_h,
        l_enc=old_cfg.l_enc,
        l_macro=old_cfg.l_macro,
        l_dec=old_cfg.l_dec,
        d_key_micro=old_cfg.d_key_micro,
        d_key_macro=old_cfg.d_key_macro,
        d_ff_micro=old_cfg.d_ff_micro,
        d_ff_macro=old_cfg.d_ff_macro,
        g_ff=old_cfg.g_ff,
        rot_frac=old_cfg.rot_frac,
        tau_init=old_cfg.tau_init,
        lam_0_init=old_cfg.lam_0_init,
        use_x0_skip=old_cfg.use_x0_skip,
        use_fla=old_cfg.use_fla,
        chunk_size=old_cfg.chunk_size,
        lambda_c=old_cfg.lambda_c,
        tau=old_cfg.tau,
        lambda_warmup_frac=old_cfg.lambda_warmup_frac,
        buckets=old_cfg.buckets,
    )
    ref_p = model.emb.weight
    expanded = MetaKleinGDNLM(new_cfg).to(device=ref_p.device, dtype=ref_p.dtype)

    with torch.no_grad():
        expanded.emb.weight[:, :old_d].copy_(model.emb.weight)
        nn.init.normal_(expanded.emb.weight[:, old_d:], std=0.02)

        expanded.head.weight[:, :old_d].copy_(model.head.weight)
        expanded.head.weight[:, old_d:].zero_()

        expanded.raw_tau_out[:old_h].copy_(model.raw_tau_out)
        expanded.gamma_macro[:old_h].copy_(model.gamma_macro)
        expanded.gamma_macro[old_h:].zero_()

        for r_old, r_new in (
            (model.router.w_cur, expanded.router.w_cur),
            (model.router.w_diff, expanded.router.w_diff),
            (model.router.baseline_head, expanded.router.baseline_head),
        ):
            r_new.weight[:, :old_d].copy_(r_old.weight)
            r_new.weight[:, old_d:].zero_()
        expanded.router.baseline_head.bias.copy_(model.router.baseline_head.bias)
        expanded.router.b_gate.copy_(model.router.b_gate)

        for o_blk, n_blk in zip(model.enc_blocks, expanded.enc_blocks, strict=True):
            assert isinstance(o_blk, KleinGDNBlock) and isinstance(n_blk, KleinGDNBlock)
            _copy_klein_block_expand(o_blk, n_blk, old_h, new_h, old_d, new_d)

        for o_blk, n_blk in zip(model.macro_blocks, expanded.macro_blocks, strict=True):
            assert isinstance(o_blk, MacroKleinGDNBlock) and isinstance(n_blk, MacroKleinGDNBlock)
            _copy_klein_block_expand(o_blk, n_blk, old_h, new_h, old_d, new_d)

        for o_blk, n_blk in zip(model.dec_blocks, expanded.dec_blocks, strict=True):
            assert isinstance(o_blk, KleinGDNBlock) and isinstance(n_blk, KleinGDNBlock)
            _copy_klein_block_expand(o_blk, n_blk, old_h, new_h, old_d, new_d)

    return expanded


@dataclass(frozen=True)
class ConsolidationSample:
    """Échantillon vérifié ($V(x,y^*)=1$ ou $V_\\bot(x)=1$) pour le M-step (Éq. 8)."""

    zero_ids: Tensor  # [T]
    zero_targets: Tensor  # [T] (-100 hors cible)
    prompt_pos: int
    z_post_star: Tensor  # [H, d_s]


@dataclass(frozen=True)
class CalibrationRecord:
    """Observation réelle pour calibrer `(c_m, p_bot_id)`."""

    z_state: Tensor  # [H, d_s]
    passed: float  # 1.0 si PASS, 0.0 sinon
    is_unsat: float  # 1.0 si Type III prouvé, 0.0 sinon


def _pad_stack_samples(
    chunk: list[ConsolidationSample], device: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Empile des `ConsolidationSample` de longueurs variables avec padding `(0, -100)`."""
    max_len = max(int(s.zero_ids.shape[0]) for s in chunk)
    bsz = len(chunk)
    z_ids = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    z_tgts = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)
    p_pos = torch.zeros((bsz,), dtype=torch.long, device=device)
    for b, s in enumerate(chunk):
        t_len = int(s.zero_ids.shape[0])
        z_ids[b, :t_len] = s.zero_ids.to(device)
        z_tgts[b, :t_len] = s.zero_targets.to(device)
        p_pos[b] = s.prompt_pos
    z_post = torch.stack([s.z_post_star.float() for s in chunk], dim=0).to(device)
    return z_ids, z_tgts, p_pos, z_post


class ModdedNanoGPTBaseline(nn.Module):
    """Enveloppe `ModdedNanoGPTCore` pour le témoin `T5` (projette `h` sur `(S^{d_s-1})^H`)."""

    def __init__(
        self,
        *,
        vocab_size: int = 384,
        d_model: int = 384,
        n_heads: int = 6,
        n_layers: int = 6,
        d_ff: int | None = None,
        target_params: int | None = None,
        max_seq_len: int = 256,
    ) -> None:
        super().__init__()
        if d_ff is None:
            if target_params is not None:
                d_ff = match_nanogpt_dff(target_params, vocab_size, d_model, n_layers, n_heads)
            else:
                d_ff = 1344
        self.cfg = ModdedNanoGPTConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            max_seq_len=max_seq_len,
            tie_weights=False,
        )
        self.core = ModdedNanoGPTCore(self.cfg)
        self.n_spheres = n_heads
        self.d_sphere = d_model // n_heads

    def num_parameters(self) -> int:
        return self.core.num_parameters()

    def forward_logits_and_spheres(
        self, token_ids: Tensor, query_pos: Tensor | int | None = None
    ) -> tuple[Tensor, Tensor]:
        """Retourne `(logits [B, T, V], z_spheres [B, H, d_s])` en FP32."""
        h = self.core(token_ids, return_hidden=True)
        logits = self.core.apply_softcap(self.core.head(h))
        z_seq = normalize_spheres(h.float(), self.n_spheres, self.d_sphere)
        z_q = _gather_query_spheres(z_seq, query_pos)
        return logits, z_q

    def forward(self, token_ids: Tensor) -> Tensor:
        out: Tensor = self.core(token_ids, return_hidden=False)
        return out


@torch.no_grad()
def extract_model_sphere_states(
    model: MetaKleinGDNLM | ModdedNanoGPTBaseline,
    samples: list[ConsolidationSample],
    *,
    batch_size: int = 32,
    use_bf16: bool = False,
) -> Tensor:
    """Extrait l'état sphérique unifié (`k=1` avec Macro pour `MetaKlein`, ou `h/||h||` pour `T5`)."""
    if not samples:
        return torch.empty((0, model.n_spheres, model.d_sphere), dtype=torch.float32)
    dev = (
        model.emb.weight.device
        if isinstance(model, MetaKleinGDNLM)
        else model.core.emb.weight.device
    )
    was_training = model.training
    model.eval()
    z_all: list[Tensor] = []
    try:
        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            z_ids, _, p_pos, _ = _pad_stack_samples(chunk, dev)
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")
            ):
                if isinstance(model, MetaKleinGDNLM):
                    st_dec, _, _ = model._forward_trunk(z_ids)
                    z_b = _gather_query_spheres(st_dec, p_pos)
                else:
                    _, z_b = model.forward_logits_and_spheres(z_ids, query_pos=p_pos)
            z_all.append(z_b.float())
    finally:
        if was_training:
            model.train()
    return torch.cat(z_all, dim=0)


def compute_model_fisher_diagonal(
    model: MetaKleinGDNLM | ModdedNanoGPTBaseline,
    samples: list[ConsolidationSample],
    *,
    max_samples: int = 256,
    use_bf16: bool = False,
) -> dict[str, Tensor]:
    """Calcule la diagonale de Fisher empirique exacte par exemple (`(1/N) sum_i g_i^2`, sans biais `1/B`)."""
    fisher: dict[str, Tensor] = {
        name: torch.zeros_like(p, dtype=torch.float32) for name, p in model.named_parameters()
    }
    if not samples:
        return fisher

    sub = samples[:max_samples] if len(samples) > max_samples else samples
    dev = (
        model.emb.weight.device
        if isinstance(model, MetaKleinGDNLM)
        else model.core.emb.weight.device
    )
    was_training = model.training
    model.eval()
    n_eval = float(len(sub))
    try:
        for s in sub:
            z_id = s.zero_ids.unsqueeze(0).to(dev)
            z_tgt = s.zero_targets.unsqueeze(0).to(dev)
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")
            ):
                logits = model(z_id)
                loss = (
                    F.cross_entropy(
                        logits.float().reshape(-1, int(logits.shape[-1])),
                        z_tgt.reshape(-1),
                        ignore_index=-100,
                        reduction="none",
                    )
                    .reshape_as(z_tgt)
                    .sum()
                )
            torch.autograd.backward(loss)
            for name, p in model.named_parameters():
                if p.grad is not None:
                    fisher[name].add_(p.grad.detach().float().pow(2) / n_eval)
    finally:
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()
    return fisher


def merge_fisher_diagonals(
    f_prev: dict[str, Tensor] | None,
    n_prev: int,
    f_new: dict[str, Tensor],
    n_new: int,
) -> dict[str, Tensor]:
    """Fusionne pondérément deux diagonales de Fisher : `(n_prev*F_prev + n_new*F_new)/(n_prev+n_new)`."""
    if f_prev is None or n_prev <= 0:
        return {k: v.detach().clone() for k, v in f_new.items()}
    tot = float(max(1, n_prev + n_new))
    w_p = float(n_prev) / tot
    w_n = float(n_new) / tot
    merged: dict[str, Tensor] = {}
    for name, val_n in f_new.items():
        if name in f_prev and f_prev[name].shape == val_n.shape:
            merged[name] = (
                w_p * f_prev[name].detach().to(val_n.device).float() + w_n * val_n.detach().float()
            )
        else:
            merged[name] = w_n * val_n.detach().float()
    return merged


def calibrate_logistic_heads(
    verifier_head: nn.Linear,
    bot_head: nn.Linear,
    records: list[CalibrationRecord],
    *,
    steps: int = 80,
    pi_bot_empirical: float | None = None,
) -> float:
    """Recalibre `(verifier_head, bot_head)` à fréquence empirique réelle (sans biais 50/50)."""
    if not records:
        return 0.15 if pi_bot_empirical is None else float(pi_bot_empirical)
    dev = verifier_head.weight.device
    z_all = torch.stack([r.z_state.float() for r in records], dim=0).detach().to(dev)
    x_flat = z_all.reshape(len(records), -1)
    y_pass = torch.tensor([[r.passed] for r in records], device=dev, dtype=torch.float32)
    y_unsat = torch.tensor([[r.is_unsat] for r in records], device=dev, dtype=torch.float32)

    sol_idxs = [i for i, r in enumerate(records) if r.is_unsat < 0.5]
    x_sol = x_flat[sol_idxs] if sol_idxs else x_flat
    y_sol = y_pass[sol_idxs] if sol_idxs else y_pass

    pi_train = float(y_unsat.mean().item())
    pi_target = pi_train if pi_bot_empirical is None else float(pi_bot_empirical)

    opt_v = torch.optim.AdamW(verifier_head.parameters(), lr=5e-2, weight_decay=1e-3)
    opt_b = torch.optim.AdamW(bot_head.parameters(), lr=5e-2, weight_decay=1e-3)
    for _ in range(steps):
        opt_v.zero_grad(set_to_none=True)
        loss_v = F.binary_cross_entropy_with_logits(verifier_head(x_sol), y_sol)
        torch.autograd.backward(loss_v)
        opt_v.step()

        opt_b.zero_grad(set_to_none=True)
        loss_b = F.binary_cross_entropy_with_logits(bot_head(x_flat), y_unsat)
        torch.autograd.backward(loss_b)
        opt_b.step()

    if (
        pi_bot_empirical is not None
        and 1e-4 < pi_train < 1.0 - 1e-4
        and 1e-4 < pi_target < 1.0 - 1e-4
    ):
        delta_logit = math.log(pi_target / (1.0 - pi_target)) - math.log(
            pi_train / (1.0 - pi_train)
        )
        with torch.no_grad():
            bot_head.bias.add_(delta_logit)
    return pi_target


class InternalizationConsolidator(nn.Module):
    """Consolidateur hors-ligne : M-step exact (Éq. 8), recalibration, vMF refit et expansion."""

    def __init__(
        self,
        model: MetaKleinGDNLM,
        support_model: SphericalVMFSupport,
        *,
        lambda_c: float = LAMBDA_C,
        gamma: float = GAMMA,
        rho_loop: float = RHO_LOOP,
        k_max: int = 3,
    ) -> None:
        super().__init__()
        self.model = model
        self.support_model = support_model
        self.lambda_c = float(lambda_c)
        self.gamma = float(gamma)
        self.loop = AnytimeLoopWrapper(
            model, rho_loop=rho_loop, k_max=k_max, lambda_c=self.lambda_c
        )
        d_flat = model.n_spheres * model.d_sphere
        dev = model.emb.weight.device
        self.verifier_head = nn.Linear(d_flat, 1, bias=True).to(dev)
        self.bot_head = nn.Linear(d_flat, 1, bias=True).to(dev)
        nn.init.zeros_(self.verifier_head.weight)
        nn.init.zeros_(self.verifier_head.bias)
        nn.init.zeros_(self.bot_head.weight)
        nn.init.constant_(self.bot_head.bias, -2.0)
        self.pi_bot: float = 0.15

    def snapshot_params(self) -> dict[str, Tensor]:
        """Capture $\\theta_{\\text{prev}}$ détaché pour le prior Fisher-Rao."""
        return {name: p.detach().clone() for name, p in self.model.named_parameters()}

    def compute_fisher_diagonal(
        self,
        samples: list[ConsolidationSample],
        *,
        batch_size: int = 1,
        max_samples: int = 256,
        use_bf16: bool = False,
    ) -> dict[str, Tensor]:
        """Estime la diagonale de Fisher empirique exacte sans biais `1/B`."""
        del batch_size
        return compute_model_fisher_diagonal(
            self.model, samples, max_samples=max_samples, use_bf16=use_bf16
        )

    def compute_m_step_batch_loss(
        self,
        zero_ids: Tensor,
        zero_targets: Tensor,
        prompt_pos: Tensor | int,
        z_post_star: Tensor,
        fisher_diag: dict[str, Tensor] | None,
        theta_prev: dict[str, Tensor] | None,
        *,
        n_prev: int,
        n_total: int,
        tau: float = 0.2,
    ) -> tuple[Tensor, dict[str, float]]:
        """Calcule la perte mini-batch Éq. (8) en FP32 exact en nats."""
        f_zero, z_zero, loop_m = self.loop.train_free_energy_with_state(
            zero_ids, zero_targets, tau=tau, query_pos=prompt_pos
        )
        # KL vMF exacte en FP32 (kappa_a bornée à 4 * d_s contre clusters dégénérés)
        kappa_raw = self.support_model.kappa_a_bar.detach().to(
            device=z_zero.device, dtype=torch.float32
        )
        kappa_a = kappa_raw.clamp_max(4.0 * float(self.model.d_sphere))
        z_z = F.normalize(z_zero.float(), p=2.0, dim=-1, eps=1e-12)
        z_p = F.normalize(
            z_post_star.detach().to(device=z_zero.device, dtype=torch.float32),
            p=2.0,
            dim=-1,
            eps=1e-12,
        )
        cos_sim = (z_z * z_p).sum(dim=-1)
        kl_vmf = (kappa_a.unsqueeze(0) * (1.0 - cos_sim)).mean(dim=-1).mean()

        fr_pen = torch.zeros((), device=z_zero.device, dtype=torch.float32)
        if fisher_diag is not None and theta_prev is not None and n_prev > 0 and n_total > 0:
            scale = float(n_prev) / (2.0 * float(n_total))
            acc_fr = torch.zeros((), device=z_zero.device, dtype=torch.float32)
            for name, p in self.model.named_parameters():
                if name in fisher_diag and name in theta_prev:
                    diff = p.float() - theta_prev[name].detach().to(p.device).float()
                    acc_fr = (
                        acc_fr
                        + (fisher_diag[name].detach().to(p.device).float() * diff * diff).sum()
                    )
            fr_pen = scale * acc_fr

        total = f_zero.float() + kl_vmf + fr_pen
        metrics = {
            **loop_m,
            "f_zero": float(f_zero.detach().item()),
            "kl_vmf": float(kl_vmf.detach().item()),
            "fisher_rao": float(fr_pen.detach().item()),
            "m_step_loss": float(total.detach().item()),
        }
        return total, metrics

    def calibrate_heads(
        self,
        records: list[CalibrationRecord],
        *,
        steps: int = 80,
        pi_bot_empirical: float | None = None,
    ) -> None:
        """Recalibre `(c_m, p_bot_id)` par régression logistique sur labels réels."""
        self.pi_bot = calibrate_logistic_heads(
            self.verifier_head,
            self.bot_head,
            records,
            steps=steps,
            pi_bot_empirical=pi_bot_empirical,
        )

    def expand_if_stagnating(
        self,
        fisher_diag: dict[str, Tensor],
        delta_heads: int = 2,
        *,
        samples: list[ConsolidationSample] | None = None,
        calibration_records: list[CalibrationRecord] | None = None,
        use_bf16: bool = False,
    ) -> MetaKleinGDNLM:
        """Exécute `expand_meta_klein_heads` et aligne têtes, vMF, Fisher, `samples` et `records`."""
        old_h = self.model.n_spheres
        new_model = expand_meta_klein_heads(self.model, delta_heads)
        new_h = new_model.n_spheres
        hd = new_model.d_sphere
        dev = new_model.emb.weight.device

        new_support = SphericalVMFSupport(
            num_heads=new_h,
            head_dim=hd,
            max_clusters=self.support_model.max_clusters,
        ).to(dev)
        old_vh, old_bh = self.verifier_head, self.bot_head
        new_vh = nn.Linear(new_h * hd, 1, bias=True).to(dev)
        new_bh = nn.Linear(new_h * hd, 1, bias=True).to(dev)
        with torch.no_grad():
            new_vh.weight[:, : old_h * hd].copy_(old_vh.weight)
            new_vh.weight[:, old_h * hd :].zero_()
            new_vh.bias.copy_(old_vh.bias)
            new_bh.weight[:, : old_h * hd].copy_(old_bh.weight)
            new_bh.weight[:, old_h * hd :].zero_()
            new_bh.bias.copy_(old_bh.bias)

        self.model = new_model
        self.support_model = new_support
        self.verifier_head = new_vh
        self.bot_head = new_bh
        self.loop = AnytimeLoopWrapper(
            new_model,
            rho_loop=self.loop.rho_loop,
            k_max=self.loop.k_max,
            lambda_c=self.lambda_c,
        )
        for name, p in new_model.named_parameters():
            if name in fisher_diag:
                old_f = fisher_diag[name]
                if old_f.shape != p.shape:
                    new_f = torch.zeros_like(p, dtype=torch.float32)
                    slices = tuple(slice(0, s) for s in old_f.shape)
                    new_f[slices].copy_(old_f)
                    fisher_diag[name] = new_f
            else:
                fisher_diag[name] = torch.zeros_like(p, dtype=torch.float32)

        # Réaligner les formes [H, d_s] -> [H + delta, d_s] dans samples et calibration_records
        if samples:
            z_re = extract_model_sphere_states(new_model, samples, use_bf16=use_bf16).cpu()
            for idx, s in enumerate(samples):
                samples[idx] = ConsolidationSample(
                    zero_ids=s.zero_ids,
                    zero_targets=s.zero_targets,
                    prompt_pos=s.prompt_pos,
                    z_post_star=z_re[idx],
                )
        if calibration_records:
            for idx, rec in enumerate(calibration_records):
                if int(rec.z_state.shape[0]) != new_h:
                    pad_z = torch.zeros((new_h, hd), dtype=torch.float32)
                    pad_z[:old_h].copy_(rec.z_state.float().cpu()[:old_h])
                    calibration_records[idx] = CalibrationRecord(
                        z_state=pad_z,
                        passed=rec.passed,
                        is_unsat=rec.is_unsat,
                    )
        return new_model

    def m_step(
        self,
        verified_buffer: list[ConsolidationSample],
        replay_buffer: list[ConsolidationSample],
        fisher_diag: dict[str, Tensor] | None,
        n_prev: int,
        *,
        calibration_records: list[CalibrationRecord] | None = None,
        epochs: int = 2,
        batch_size: int = 16,
        lr: float = 4e-4,
        tau: float | None = None,
        tau_start: float = 1.0,
        tau_end: float = 0.05,
        allow_expand: bool = False,
        use_bf16: bool = False,
        pi_bot_empirical: float | None = None,
    ) -> dict[str, float]:
        """Exécute un cycle complet de consolidation (Éq. 8) + recalibration + refit vMF."""
        combined = [*verified_buffer, *replay_buffer]
        n_total = len(combined)
        if n_total == 0:
            return {"m_step_loss": 0.0, "expanded": 0.0}

        theta_prev = self.snapshot_params()
        dev = self.model.emb.weight.device
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-2)
        self.model.train()
        n_ep = max(1, epochs)
        epoch_losses: list[float] = []
        last_orth_grad_ratio = 1.0
        last_met: dict[str, float] = {}

        def _run_one_epoch(ep_idx: int, cur_opt: torch.optim.Optimizer, check_orth: bool) -> float:
            nonlocal last_orth_grad_ratio, last_met
            tau_cur = (
                float(tau)
                if tau is not None
                else (
                    tau_end
                    if n_ep == 1
                    else tau_start + (tau_end - tau_start) * float(ep_idx) / float(n_ep - 1)
                )
            )
            perm = torch.randperm(n_total).tolist()
            ep_loss_sum = 0.0
            ep_steps = 0
            n_batches = (n_total + batch_size - 1) // batch_size
            for b_idx, start in enumerate(range(0, n_total, batch_size)):
                idxs = perm[start : start + batch_size]
                z_ids, z_tgts, p_pos, z_post = _pad_stack_samples([combined[i] for i in idxs], dev)

                cur_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")
                ):
                    loss, met = self.compute_m_step_batch_loss(
                        z_ids,
                        z_tgts,
                        p_pos,
                        z_post,
                        fisher_diag,
                        theta_prev,
                        n_prev=n_prev,
                        n_total=n_total,
                        tau=tau_cur,
                    )
                torch.autograd.backward(loss)
                if check_orth and b_idx == n_batches - 1 and fisher_diag is not None:
                    tot_g2 = torch.zeros((), device=dev, dtype=torch.float32)
                    orth_g2 = torch.zeros((), device=dev, dtype=torch.float32)
                    for name, p in self.model.named_parameters():
                        if p.grad is not None:
                            g2 = p.grad.detach().float().pow(2)
                            tot_g2 = tot_g2 + g2.sum()
                            f_val = fisher_diag.get(name)
                            if f_val is not None:
                                inv_f = 1.0 / (1.0 + f_val.detach().to(dev).float())
                                orth_g2 = orth_g2 + (g2 * inv_f).sum()
                            else:
                                orth_g2 = orth_g2 + g2.sum()
                    last_orth_grad_ratio = float(
                        torch.sqrt(orth_g2 / tot_g2.clamp_min(1e-12)).item()
                    )
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                cur_opt.step()
                ep_loss_sum += met["m_step_loss"]
                ep_steps += 1
                last_met = met
            return ep_loss_sum / float(max(1, ep_steps))

        for ep in range(n_ep):
            check_orth = allow_expand and (ep == n_ep - 1)
            epoch_losses.append(_run_one_epoch(ep, opt, check_orth))

        expanded_flag = 0.0
        gain_floor = self.lambda_c * self.loop.rho_loop
        if (
            allow_expand
            and fisher_diag is not None
            and len(epoch_losses) >= 1
            and (epoch_losses[0] - epoch_losses[-1]) <= gain_floor
            and last_orth_grad_ratio <= self.lambda_c
            and epoch_losses[-1] > gain_floor
        ):
            self.expand_if_stagnating(
                fisher_diag,
                delta_heads=2,
                samples=combined,
                calibration_records=calibration_records,
                use_bf16=use_bf16,
            )
            # Propager les nouvelles dimensions vers les listes d'origine
            n_ver = len(verified_buffer)
            verified_buffer[:] = combined[:n_ver]
            replay_buffer[:] = combined[n_ver:]
            theta_prev = self.snapshot_params()
            post_opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-2)
            self.model.train()
            epoch_losses.append(_run_one_epoch(n_ep - 1, post_opt, False))
            expanded_flag = 1.0

        # Refit vMF sur états sphériques unifiés (k=1 avec Macro)
        z_ver_tensor = extract_model_sphere_states(
            self.model, combined, batch_size=batch_size, use_bf16=use_bf16
        )
        self.support_model.fit(z_ver_tensor)

        if calibration_records:
            self.calibrate_heads(calibration_records, pi_bot_empirical=pi_bot_empirical)

        return {
            **last_met,
            "m_step_loss": epoch_losses[-1],
            "expanded": expanded_flag,
        }


# ============================================================================
# 6. Consolidation & EVOI v3 (`ConcaveDecisionEVOI` & `VariationalMStepConsolidator`)
# ============================================================================
class ConcaveDecisionEVOI(OpenWorldEVOI):
    """EVOI décisionnel bayésien concave (Blackwell-monotone & invariant à `h0`/`L`, Tour 2 §2.2.7)."""

    def _repaired_q_max(
        self, q_post_c: tuple[float, ...], q_post_other: float, r_a: float
    ) -> float:
        """Borne l'optimisme sur `y_other` par le taux de réparation empirique `r_a` (`EVOI >= 0`)."""
        return max(max(q_post_c, default=0.0), r_a * q_post_other)

    def _risk_from_probs(self, q_classes: tuple[float, ...], q_bot: float, h0: float) -> float:
        del h0
        q_max = max(q_classes) if q_classes else 0.0
        return 2.0 * self.gamma * (1.0 - max(q_max, float(q_bot)))

    def _ans_risk(self, q_max: float, h0: float) -> float:
        del h0
        return 2.0 * self.gamma * (1.0 - float(q_max))

    def _abst_risk(self, q_bot: float, h0: float) -> float:
        del h0
        return 2.0 * self.gamma * (1.0 - float(q_bot))

    def evoi_from_posterior(
        self,
        q_1: float,
        p_bot: float,
        outcomes: Sequence[tuple[float, float, float]],
    ) -> float:
        """Calcule `2*gamma*(E_o[max(q_1', p_bot')] - max(q_1, p_bot))` sur une loi `(p_o, q_1', p_bot')`."""
        prior_best = max(float(q_1), float(p_bot))
        exp_post = sum(float(p_o) * max(float(q_o), float(pb_o)) for p_o, q_o, pb_o in outcomes)
        val = 2.0 * self.gamma * (exp_post - prior_best)
        return 0.0 if -1e-12 < val < 0.0 else val

    def decide_from_posterior(
        self,
        q_1: float,
        p_bot: float,
        actions: Sequence[tuple[str, float, Sequence[tuple[float, float, float]]]],
    ) -> tuple[str, float]:
        """Politique exacte : `Act(a*)` si `max_a (EVOI(a) - C_act(a)) > 0`, sinon `Ans`/`Abst`."""
        best_name = ""
        best_net = 0.0
        for name, cost, outcomes in actions:
            evoi = self.evoi_from_posterior(q_1, p_bot, outcomes)
            net = evoi - self.lambda_c * float(cost)
            if net > best_net:
                best_net = net
                best_name = name
        if best_name and best_net > 0.0:
            return best_name, best_net
        return ("Ans" if float(q_1) >= float(p_bot) else "Abst"), best_net


def _clone_frozen_ref_model(
    model: MetaKleinGDNLM | ModdedNanoGPTBaseline,
    dev: torch.device,
) -> nn.Module:
    """Clone un modèle de référence gelé via `state_dict` (compatible `torch.compile`)."""
    orig = getattr(model, "_orig_mod", None)
    src = orig if isinstance(orig, (MetaKleinGDNLM, ModdedNanoGPTBaseline)) else model
    if isinstance(src, MetaKleinGDNLM):
        ref: nn.Module = MetaKleinGDNLM(src.cfg).to(device=dev, dtype=src.emb.weight.dtype)
    else:
        ref = ModdedNanoGPTBaseline(
            vocab_size=src.cfg.vocab_size,
            d_model=src.cfg.d_model,
            n_heads=src.cfg.n_heads,
            n_layers=src.cfg.n_layers,
            d_ff=src.cfg.d_ff,
            max_seq_len=src.cfg.max_seq_len,
        ).to(device=dev, dtype=src.core.emb.weight.dtype)
    ref.load_state_dict(src.state_dict())
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


class VariationalMStepConsolidator(nn.Module):
    """Consolidateur variationnel KL-ancré v3 (Tour 2 §2.2.6) sans Fisher-Rao ni AnytimeLoop."""

    def __init__(
        self,
        model: MetaKleinGDNLM | ModdedNanoGPTBaseline,
        support_model: SphericalVMFSupport,
        *,
        omega: float = 0.5,
        freeze_micro_dec: bool = False,
        use_sam_omega: bool = True,
        lambda_c: float = LAMBDA_C,
        gamma: float = GAMMA,
    ) -> None:
        super().__init__()
        self.model = model
        self.support_model = support_model
        self.omega = float(omega)
        self.freeze_micro_dec = bool(freeze_micro_dec)
        self.use_sam_omega = bool(use_sam_omega)
        self.lambda_c = float(lambda_c)
        self.gamma = float(gamma)

        d_flat = model.n_spheres * model.d_sphere
        dev = (
            model.emb.weight.device
            if isinstance(model, MetaKleinGDNLM)
            else model.core.emb.weight.device
        )
        self.verifier_head = nn.Linear(d_flat, 1, bias=True).to(dev)
        self.bot_head = nn.Linear(d_flat, 1, bias=True).to(dev)
        nn.init.zeros_(self.verifier_head.weight)
        nn.init.zeros_(self.verifier_head.bias)
        nn.init.zeros_(self.bot_head.weight)
        nn.init.constant_(self.bot_head.bias, -2.0)
        self.pi_bot: float = 0.15

    def calibrate_heads(
        self,
        records: list[CalibrationRecord],
        *,
        steps: int = 80,
        pi_bot_empirical: float | None = None,
    ) -> None:
        """Recalibre `(verifier_head, bot_head)` à fréquence empirique réelle."""
        self.pi_bot = calibrate_logistic_heads(
            self.verifier_head,
            self.bot_head,
            records,
            steps=steps,
            pi_bot_empirical=pi_bot_empirical,
        )

    def compute_m_step_batch_loss(
        self,
        input_ids: Tensor,
        targets: Tensor,
        ref_logits: Tensor,
    ) -> tuple[Tensor, dict[str, float]]:
        """Calcule `J_M = mean_bt(ell_omega + sg(p_ref(y*)) * D_KL(sg(p_ref) || p_theta)) + loss_jepa`."""
        valid = targets != -100
        n_valid = valid.sum().clamp_min(1)
        safe_targets = torch.where(valid, targets, 0)

        if isinstance(self.model, MetaKleinGDNLM):
            with torch.no_grad():
                x0 = self.model._resolve_init(input_ids, None)
                st_enc = self.model._run_enc(x0)
                aux = self.model.router(st_enc)
            delta_bc = self.model._run_macro_to_delta_bc(st_enc, aux.z_t, aux.log_p)
            st_dec_in = exp_sphere(st_enc, delta_bc)
            st_dec = self.model._run_dec(st_dec_in, x0)
            logits = self.model._readout_logits(st_dec)
            if self.model.cfg.use_macro_jepa:
                loss_jepa, jepa_m = self.model.compute_macro_jepa_loss(
                    st_enc, aux.z_t, aux.log_p, non_pad_mask=(input_ids != 0)
                )
            else:
                loss_jepa = torch.zeros((), device=logits.device, dtype=torch.float32)
                jepa_m = {}
        else:
            logits = self.model(input_ids)
            loss_jepa = torch.zeros((), device=logits.device, dtype=torch.float32)
            jepa_m = {}
        vocab_sz = int(logits.shape[-1])

        log_probs_theta = F.log_softmax(logits.float(), dim=-1)
        log_p_target = log_probs_theta.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)

        if self.use_sam_omega:
            from oracle.exact_copy_sam import decoupled_omega_loss, exact_sam_batch_q

            q_target = exact_sam_batch_q(input_ids, safe_targets, vocab_sz).to(
                device=logits.device, dtype=torch.float32
            )
            log_q_target = torch.log(q_target.clamp_min(1e-12))
            loss_tok, omega_m = decoupled_omega_loss(
                log_p_target, log_q_target, omega=self.omega, mask=valid
            )
        else:
            loss_tok = (-log_p_target * valid.float()).sum() / n_valid
            omega_m = {}

        log_p_ref = F.log_softmax(ref_logits.detach().float(), dim=-1)
        p_ref = log_p_ref.exp()
        p_ref_target = p_ref.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
        d_kl = (p_ref * (log_p_ref - log_probs_theta)).sum(dim=-1)
        loss_kl = ((p_ref_target * d_kl) * valid.float()).sum() / n_valid

        total = loss_tok.float() + loss_kl + loss_jepa.float()
        metrics: dict[str, float] = {
            "loss_tok": float(loss_tok.detach().item()),
            "loss_kl_anchor": float(loss_kl.detach().item()),
            "loss_jepa": float(loss_jepa.detach().item()),
            "m_step_loss": float(total.detach().item()),
        }
        valid_f = valid.float()
        n_valid_f = valid_f.sum().clamp_min(1.0)
        for k, v in omega_m.items():
            metrics[f"omega_{k}_mean"] = float(
                ((v.detach().float() * valid_f).sum() / n_valid_f).item()
            )
        for k, fv in jepa_m.items():
            metrics[f"jepa_{k}"] = float(fv)
        return total, metrics

    def m_step(
        self,
        verified_buffer: list[ConsolidationSample],
        replay_buffer: list[ConsolidationSample],
        *,
        calibration_records: list[CalibrationRecord] | None = None,
        epochs: int = 2,
        batch_size: int = 16,
        lr: float = 4e-4,
        use_bf16: bool = False,
        pi_bot_empirical: float | None = None,
        refit_support: bool = True,
    ) -> dict[str, float]:
        """Exécute le `M-step` variationnel en gelant `Micro_enc` + routeur (et `Micro_dec` si demandé)."""
        combined = [*verified_buffer, *replay_buffer]
        n_total = len(combined)
        if n_total == 0:
            return {"m_step_loss": 0.0}

        dev = (
            self.model.emb.weight.device
            if isinstance(self.model, MetaKleinGDNLM)
            else self.model.core.emb.weight.device
        )
        ref_model = _clone_frozen_ref_model(self.model, dev)

        orig_req_grad = {name: p.requires_grad for name, p in self.model.named_parameters()}
        was_training = self.model.training
        was_router_training = (
            self.model.router.training if isinstance(self.model, MetaKleinGDNLM) else False
        )
        was_enc_training = (
            [b.training for b in self.model.enc_blocks]
            if isinstance(self.model, MetaKleinGDNLM)
            else []
        )
        was_dec_training = (
            [b.training for b in self.model.dec_blocks]
            if isinstance(self.model, MetaKleinGDNLM)
            else []
        )

        last_loss = 0.0
        last_met: dict[str, float] = {}
        try:
            if isinstance(self.model, MetaKleinGDNLM):
                for p in self.model.emb.parameters():
                    p.requires_grad_(False)
                for p in self.model.enc_blocks.parameters():
                    p.requires_grad_(False)
                for p in self.model.router.parameters():
                    p.requires_grad_(False)
                if self.freeze_micro_dec:
                    for p in self.model.dec_blocks.parameters():
                        p.requires_grad_(False)
                    for p in self.model.head.parameters():
                        p.requires_grad_(False)
                    self.model.raw_tau_out.requires_grad_(False)

            trainable = [p for p in self.model.parameters() if p.requires_grad]
            if trainable:
                opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
                self.model.train()
                if isinstance(self.model, MetaKleinGDNLM):
                    self.model.enc_blocks.eval()
                    self.model.router.eval()
                    if self.freeze_micro_dec:
                        self.model.dec_blocks.eval()

                n_ep = max(1, int(epochs))
                for _ in range(n_ep):
                    perm = torch.randperm(n_total).tolist()
                    ep_sum = 0.0
                    ep_cnt = 0
                    for start in range(0, n_total, batch_size):
                        idxs = perm[start : start + batch_size]
                        z_ids, z_tgts, _, _ = _pad_stack_samples([combined[i] for i in idxs], dev)
                        with (
                            torch.no_grad(),
                            torch.amp.autocast(
                                "cuda",
                                dtype=torch.bfloat16,
                                enabled=(use_bf16 and dev.type == "cuda"),
                            ),
                        ):
                            ref_logits = ref_model(z_ids)

                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast(
                            "cuda",
                            dtype=torch.bfloat16,
                            enabled=(use_bf16 and dev.type == "cuda"),
                        ):
                            loss, met = self.compute_m_step_batch_loss(z_ids, z_tgts, ref_logits)
                        if loss.requires_grad:
                            torch.autograd.backward(loss)
                            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                            opt.step()
                        ep_sum += met["m_step_loss"]
                        ep_cnt += 1
                        last_met = met
                    last_loss = ep_sum / float(max(1, ep_cnt))
        finally:
            for name, p in self.model.named_parameters():
                p.requires_grad_(orig_req_grad[name])
            self.model.train(was_training)
            if isinstance(self.model, MetaKleinGDNLM):
                self.model.router.train(was_router_training)
                for blk, flag in zip(self.model.enc_blocks, was_enc_training, strict=True):
                    blk.train(flag)
                for blk, flag in zip(self.model.dec_blocks, was_dec_training, strict=True):
                    blk.train(flag)
            del ref_model

        if refit_support:
            z_ver_tensor = extract_model_sphere_states(
                self.model, combined, batch_size=batch_size, use_bf16=use_bf16
            )
            self.support_model.fit(z_ver_tensor)
        if calibration_records:
            self.calibrate_heads(calibration_records, pi_bot_empirical=pi_bot_empirical)

        return {**last_met, "m_step_loss": last_loss}
