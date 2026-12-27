"""Champ géodésique actif `ActiveGeodesicField` (RKHS sphérique + `UnifiedODLM` `O(1)`).

Unifie en un seul objet mathématique sans table `(ctx, act)` ni seuil `if/else` :
  - généralisation continue via RFF sphériques bi-Lipschitziens `[h_t, α·x0_t]`,
  - tête bayésienne Softmax Laplace-Newton calibrée (`Kraft = 1`, immunité `Noisy TV`),
  - rupture locale `B7` continue *Fixed-Share* bornée et pondérée par confiance/netteté,
  - gain épistémique réductible `L_theta - L_ref` couplé à la diversité sphérique normalisée,
  - décision pure `MODEL_SPEC.md` §3 (`argmax [E[U] + λ·EVOI]`) et recherche `O(1)` multi-pas.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from oracle.active_od_agent import DecodeStates, clone_decode_states, repeat_decode_states
from oracle.unified_od_lm import UnifiedODConfig, UnifiedODLM
from torch import Tensor, nn

PredictionTuple = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]


@dataclass(frozen=True)
class GeodesicConfig:
    """Hyperparamètres du champ géodésique actif (`UnifiedODLM` + RKHS sphérique)."""

    vocab_size: int = 32
    out_vocab_size: int = 8
    d_model: int = 32
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 64
    d_sphere: int = 16
    chunk_size: int = 16
    use_conv: bool = False
    rff_dim: int = 256
    ell: float = 0.75
    alpha_x0: float = 1.0
    lam_0: float = 0.50
    n_probes: int = 16
    eta_laplace: float = 1.0
    alpha_fs: float = 0.05
    r_obs: float | None = None
    q_shift: float = 10.0


@dataclass(frozen=True)
class MultiStepForecast:
    """Prédiction vectorisée multi-pas `H >= 1` sur clones d'état `O(1)`."""

    p_bar: Tensor
    probs_k: Tensor
    ig_bald: Tensor
    evoi: Tensor
    sigma2: Tensor
    expected_utilities: Tensor
    scores: Tensor
    next_states: DecodeStates


@dataclass(frozen=True)
class TreeSearchResult:
    """Résultat d'une recherche arborescente `O(1)` à budget borné."""

    best_seq: tuple[int, ...]
    best_first_action: int
    best_score: float
    best_eu: float
    best_evoi: float
    expansions_used: int
    state_bytes_per_node: int
    frontier_peak: int


def _antithetic_probes(k: int, v: int, seed: int) -> Tensor:
    """Construit `Z [K, V]` déterministe (moyenne 0, variance 1 par classe)."""
    gen = torch.Generator().manual_seed(seed)
    if k >= 2 and k % 2 == 0:
        half = torch.randn((k // 2, v), generator=gen, dtype=torch.float32)
        z = torch.cat((half, -half), dim=0)
    else:
        z = torch.randn((k, v), generator=gen, dtype=torch.float32)
        z = z - z.mean(dim=0, keepdim=True)
    return z / z.pow(2).mean(dim=0, keepdim=True).sqrt().clamp_min(1e-8)


def _state_nbytes(states: DecodeStates) -> int:
    """Retourne la taille mémoire exacte en octets d'un état `O(1)`."""
    return sum(
        int(t.numel() * t.element_size())
        for st in states
        for t in (st.s_mat, st.conv_q, st.conv_k, st.conv_v)
        if t is not None
    )


def _slice_state(states: DecodeStates, i: int) -> DecodeStates:
    """Extrait l'état `O(1)` contigu `B=1` à l'indice `i` d'un lot."""

    def _sl(t: Tensor | None) -> Tensor | None:
        return None if t is None else t[i : i + 1].clone().contiguous()

    return [
        type(s)(
            s.s_mat[i : i + 1].clone().contiguous(), _sl(s.conv_q), _sl(s.conv_k), _sl(s.conv_v)
        )
        for s in states
    ]


class GeodesicLaplaceHead(nn.Module):
    """Tête bayésienne RFF sphérique FP32 (Laplace-Newton softmax + Joseph + *Fixed-Share* borné)."""

    W_rff: Tensor
    b_rff: Tensor
    probes_z: Tensor
    Sigma: Tensor
    W_mean: Tensor

    def __init__(
        self,
        d_in: int,
        out_vocab_size: int,
        *,
        rff_dim: int = 256,
        ell: float = 0.75,
        lam_0: float = 0.50,
        n_probes: int = 16,
        eta_laplace: float = 1.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if d_in < 2 or out_vocab_size < 2 or rff_dim < 2 or ell <= 0.0 or lam_0 <= 0.0:
            raise ValueError("Paramètres GeodesicLaplaceHead invalides")
        if n_probes < 2 or eta_laplace <= 0.0:
            raise ValueError(
                f"n_probes >= 2 et eta_laplace > 0 requis, reçu {n_probes}, {eta_laplace}"
            )
        self.d_in, self.v_out, self.rff_dim = int(d_in), int(out_vocab_size), int(rff_dim)
        self.ell, self.lam_0, self.n_probes = float(ell), float(lam_0), int(n_probes)
        self.eta_laplace = float(eta_laplace)
        self._rff_scale = math.sqrt(2.0 / float(rff_dim))
        gen = torch.Generator().manual_seed(seed + 1009)
        w = torch.randn((self.d_in, self.rff_dim), generator=gen, dtype=torch.float32) / self.ell
        b = torch.rand((self.rff_dim,), generator=gen, dtype=torch.float32) * (2.0 * math.pi)
        self.register_buffer("W_rff", w)
        self.register_buffer("b_rff", b)
        self.register_buffer("probes_z", _antithetic_probes(self.n_probes, self.v_out, seed + 2017))
        self.register_buffer("Sigma", torch.eye(self.rff_dim, dtype=torch.float32) / self.lam_0)
        self.register_buffer("W_mean", torch.zeros((self.v_out, self.rff_dim), dtype=torch.float32))

    def spherical_features(self, h_t: Tensor, x0_t: Tensor, alpha_x0: float = 1.0) -> Tensor:
        """Construit `u = normalize([h_t, alpha_x0 * x0_t])` (canal résiduel bi-Lipschitz)."""
        cat = torch.cat((h_t.float(), float(alpha_x0) * x0_t.float()), dim=-1)
        return F.normalize(cat, p=2.0, dim=-1, eps=1e-8)

    def feature_map(self, u: Tensor) -> Tensor:
        """Projette `u` via `φ(u) = sqrt(2/M) cos(u W_rff + b_rff)`."""
        return self._rff_scale * torch.cos(u.float() @ self.W_rff + self.b_rff)

    @torch.no_grad()
    def reset_posterior(self) -> None:
        """Réinitialise `(Sigma, W_mean)` au prior isotrope exact."""
        eye = torch.eye(self.rff_dim, device=self.Sigma.device, dtype=torch.float32)
        self.Sigma.copy_(eye / self.lam_0)
        self.W_mean.zero_()

    def predict(self, u: Tensor) -> PredictionTuple:
        """Retourne `(probs_k, p_bar, h_tot, h_alea, ig_bald, sigma2, mu)` (`Kraft = 1`)."""
        phi = self.feature_map(u)
        mu = phi @ self.W_mean.T
        sigma2 = ((phi @ self.Sigma) * phi).sum(dim=-1).clamp_min(1e-9)
        std = sigma2.sqrt().unsqueeze(-1).unsqueeze(-1)
        probs_k = F.softmax(mu.unsqueeze(-2) + std * self.probes_z, dim=-1)
        p_bar = probs_k.mean(dim=-2)
        h_tot = -(p_bar * p_bar.clamp_min(1e-12).log()).sum(dim=-1)
        h_alea = (-(probs_k * probs_k.clamp_min(1e-12).log()).sum(dim=-1)).mean(dim=-1)
        return probs_k, p_bar, h_tot, h_alea, (h_tot - h_alea).clamp_min(0.0), sigma2, mu

    @staticmethod
    def compute_evoi(probs_k: Tensor, p_bar: Tensor, utility_matrix: Tensor) -> Tensor:
        """Calcule `EVOI = E_k[max_d E[U]] - max_d E_pbar[U] >= 0` (Jensen exact)."""
        um = utility_matrix.to(device=probs_k.device, dtype=probs_k.dtype)
        e_k = (probs_k @ um.T).max(dim=-1).values.mean(dim=-1)
        e_b = (p_bar @ um.T).max(dim=-1).values
        return (e_k - e_b).clamp_min(0.0)

    @torch.no_grad()
    def update_online(
        self,
        u: Tensor,
        y_target: int,
        *,
        alpha_fs: float = 0.05,
        r_obs: float | None = None,
        q_shift: float = 10.0,
        eta_laplace: float | None = None,
    ) -> tuple[float, float]:
        """Met à jour `(W_mean, Sigma)` par Softmax Laplace-Newton rang 1 + *Fixed-Share* borné.

        Quand `r_obs` vaut `None`, la courbure isotrope de Fisher exacte
        `c_t = η·(1 - ||p_post||^2)/(V - 1)` est utilisée. Quand `r_obs` est fourni,
        la mise à jour Joseph de `Sigma` suit exactement la variance homoscédastique `r_obs`.
        """
        if not (0 <= y_target < self.v_out):
            raise ValueError(f"y_target hors bornes : {y_target} (V={self.v_out})")
        eta = self.eta_laplace if eta_laplace is None else float(eta_laplace)
        if eta <= 0.0:
            raise ValueError(f"eta_laplace doit être > 0, reçu {eta}")
        if r_obs is not None and r_obs <= 0.0:
            raise ValueError(f"r_obs doit être > 0, reçu {r_obs}")

        u_1 = u.float().reshape(-1)
        phi = self.feature_map(u_1)
        _, p_bar, h_tot, _, _, sigma2, mu = self.predict(u_1)

        # Détecteur B7 continu : surprise Fixed-Share pondérée par confiance postérieure et netteté.
        p_stat = max(float(p_bar[y_target].item()), 1e-12)
        p_0 = 1.0 / float(self.v_out)
        gamma_raw = (alpha_fs * p_0) / (alpha_fs * p_0 + (1.0 - alpha_fs) * p_stat)
        d_raw = max(0.0, (gamma_raw - alpha_fs) / (1.0 - alpha_fs))
        sig_prior = float(phi.pow(2).sum().item() / self.lam_0)
        prec_conf = 1.0 / (1.0 + float(sigma2.item()) / max(sig_prior, 1e-9))
        log_v = math.log(float(self.v_out))
        sharp = max(0.0, 1.0 - float(h_tot.item()) / log_v) ** 2
        delta = d_raw * prec_conf * sharp
        gamma_eff = alpha_fs + (1.0 - alpha_fs) * delta

        if delta > 0.0 and q_shift > 0.0:
            phi_hat = phi / phi.norm().clamp_min(1e-12)
            s_hat = float(torch.dot(phi_hat, self.Sigma @ phi_hat).item())
            gap = max(0.0, (1.0 / self.lam_0) - s_hat)
            self.Sigma.add_(torch.outer(phi_hat, phi_hat), alpha=min(1.0, q_shift * delta) * gap)

        # Pas exact Softmax Laplace-Newton de rang 1 dans l'espace des traits φ.
        y_oh = torch.zeros((self.v_out,), device=phi.device, dtype=torch.float32)
        y_oh[y_target] = 1.0
        v = self.Sigma @ phi
        s = float(torch.dot(phi, v).item())
        p_cur = F.softmax(mu, dim=-1)
        h_mu = torch.diag(p_cur) - torch.outer(p_cur, p_cur)
        eye_v = torch.eye(self.v_out, device=phi.device, dtype=torch.float32)
        a_vec = torch.linalg.solve(eye_v + eta * s * h_mu, eta * (y_oh - p_cur))
        self.W_mean.add_(torch.outer(a_vec, v))

        if r_obs is None:
            p_post = F.softmax(mu + s * a_vec, dim=-1)
            c_t = eta * (1.0 - float(p_post.pow(2).sum().item())) / max(self.v_out - 1, 1)
            r_eff = 1.0 / max(c_t, 1e-6)
        else:
            r_eff = float(r_obs)

        k = v / (r_eff + s)
        eye = torch.eye(self.rff_dim, device=self.Sigma.device, dtype=torch.float32)
        ik = eye - torch.outer(k, phi)
        s_new = ik @ self.Sigma @ ik.T + r_eff * torch.outer(k, k)
        self.Sigma.copy_(0.5 * (s_new + s_new.T))
        return delta, gamma_eff


class ActiveGeodesicField(nn.Module):
    """Agent unifié `UnifiedODLM` `O(1)` + `GeodesicLaplaceHead` sans table de hachage."""

    def __init__(self, cfg: GeodesicConfig, *, seed: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 17)
            u_cfg = UnifiedODConfig(
                cfg.vocab_size,
                cfg.d_model,
                cfg.n_layers,
                1,
                cfg.n_heads,
                cfg.d_ff,
                cfg.d_sphere,
                chunk_size=cfg.chunk_size,
                use_triton=False,
                use_conv=cfg.use_conv,
            )
            self.backbone = UnifiedODLM(u_cfg)
        self.geodesic = GeodesicLaplaceHead(
            2 * cfg.d_model,
            cfg.out_vocab_size,
            rff_dim=cfg.rff_dim,
            ell=cfg.ell,
            lam_0=cfg.lam_0,
            n_probes=cfg.n_probes,
            eta_laplace=cfg.eta_laplace,
            seed=seed,
        )

    def init_states(self, batch_size: int = 1, device: torch.device | None = None) -> DecodeStates:
        """Alloue un état `O(1)` vierge de `UnifiedODLM`."""
        dev = device if device is not None else next(self.parameters()).device
        return self.backbone.init_decode_states(batch_size, dev, torch.float32)

    def _x0_flat(self, token_ids: Tensor) -> Tensor:
        x0 = self.backbone._init_state(self.backbone.emb(token_ids))
        return (self.backbone.scale_rms * x0).reshape(*token_ids.shape, self.cfg.d_model)

    def encode_step(self, token_ids: Tensor, states: DecodeStates) -> tuple[Tensor, DecodeStates]:
        """Avance d'un pas `O(1)` et retourne `(u_sphere [B, 2D], next_states)` sans mutation."""
        ids = token_ids.to(dtype=torch.long, device=states[0].s_mat.device)
        _, h_t, nxt = self.backbone.step_decode(ids, clone_decode_states(states))
        return self.geodesic.spherical_features(h_t, self._x0_flat(ids), self.cfg.alpha_x0), nxt

    def encode_sequence(self, token_ids: Tensor) -> Tensor:
        """Encode un lot de séquences `[B, T]` en traits sphériques `[B, T, 2D]`."""
        h = self.backbone(token_ids, return_hidden=True)
        return self.geodesic.spherical_features(h, self._x0_flat(token_ids), self.cfg.alpha_x0)

    def encode_sequence_mean(self, token_ids: Tensor) -> Tensor:
        """Encode `[B, T]` en moyenne sphérique strictement renormalisée `[B, 2D]` (`||u||=1`)."""
        return F.normalize(self.encode_sequence(token_ids).mean(dim=1), p=2.0, dim=-1, eps=1e-8)

    @staticmethod
    def compute_reducible_ig(
        loss_model_per_seq: Tensor,
        loss_ref_per_seq: Tensor,
        sigma2_per_seq: Tensor | None = None,
    ) -> Tensor:
        """Calcule le gain épistémique réductible `max(0, L_theta - L_ref)` pondéré par `sigma2`."""
        reducible = (loss_model_per_seq.float() - loss_ref_per_seq.float()).clamp_min(0.0)
        if sigma2_per_seq is None:
            return reducible
        return reducible * sigma2_per_seq.float().clamp_min(0.0)

    @torch.no_grad()
    def score_reducible_ig(
        self,
        token_windows: Tensor,
        loss_model_per_seq: Tensor,
        loss_ref_per_seq: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Retourne `(scores, sigma2, u_mean)` avec `u_mean` normalisé sur la sphère unité."""
        u_mean = self.encode_sequence_mean(token_windows)
        sigma2 = self.geodesic.predict(u_mean)[5]
        scores = self.compute_reducible_ig(loss_model_per_seq, loss_ref_per_seq, sigma2)
        return scores, sigma2, u_mean

    @torch.no_grad()
    def fork_rollout_multi(
        self,
        states: DecodeStates,
        action_seqs: Tensor,
        utility_matrix: Tensor,
        lam_evoi: float = 1.0,
    ) -> MultiStepForecast:
        """Clone l'état `O(1)` et déroule `M` séquences d'horizon `H >= 1` en parallèle."""
        dev = states[0].s_mat.device
        seqs = action_seqs.to(dtype=torch.long, device=dev)
        seqs = seqs.unsqueeze(1) if seqs.ndim == 1 else seqs
        m_br, horizon = int(seqs.shape[0]), int(seqs.shape[1])
        is_one = int(states[0].s_mat.shape[0]) == 1
        cur = repeat_decode_states(states, m_br) if is_one else clone_decode_states(states)
        u_last = torch.empty(0, device=dev)
        for t in range(horizon):
            ids = seqs[:, t]
            _, h_t, cur = self.backbone.step_decode(ids, cur)
            u_last = self.geodesic.spherical_features(h_t, self._x0_flat(ids), self.cfg.alpha_x0)
        probs_k, p_bar, _, _, ig_bald, sigma2, _ = self.geodesic.predict(u_last)
        evoi = self.geodesic.compute_evoi(probs_k, p_bar, utility_matrix)
        um = utility_matrix.to(device=dev, dtype=p_bar.dtype)
        eu = (p_bar @ um.T).max(dim=-1).values
        return MultiStepForecast(
            p_bar, probs_k, ig_bald, evoi, sigma2, eu, eu + lam_evoi * evoi, cur
        )

    @torch.no_grad()
    def select_action(
        self,
        probs_k: Tensor,
        p_bar: Tensor,
        utility_matrix: Tensor,
        lam_evoi: float = 1.0,
        *,
        evoi_bonus: Tensor | None = None,
    ) -> tuple[int, Tensor, Tensor, Tensor]:
        """Applique `argmax_d [E[U(d, y)] + λ·EVOI(d)]` (zéro `if/else`)."""
        um = utility_matrix.to(device=p_bar.device, dtype=p_bar.dtype)
        eu = p_bar @ um.T
        base = self.geodesic.compute_evoi(probs_k, p_bar, um).expand(int(eu.shape[-1]))
        ev = base if evoi_bonus is None else evoi_bonus.to(device=eu.device, dtype=eu.dtype)
        scores = eu + float(lam_evoi) * ev
        return int(torch.argmax(scores).item()), eu, ev, scores

    @torch.no_grad()
    def tree_search_o1(
        self,
        states: DecodeStates,
        candidate_action_tokens: Tensor,
        depth: int,
        budget_expansions: int,
        utility_matrix: Tensor,
        lam_evoi: float = 1.0,
    ) -> TreeSearchResult:
        """Recherche best-first à état `O(1)` guidée par `E[U] + λ·EVOI` sous budget borné."""
        acts = candidate_action_tokens.to(dtype=torch.long, device=states[0].s_mat.device).reshape(
            -1
        )
        if depth < 1 or int(acts.shape[0]) < 1 or budget_expansions < 1:
            raise ValueError("Paramètres tree_search_o1 invalides")
        root = clone_decode_states(states)
        s_bytes = _state_nbytes(root)
        pq: list[tuple[float, int, tuple[int, ...], float, float, DecodeStates]] = [
            (0.0, 0, (), 0.0, 0.0, root)
        ]
        ctr, exp, peak = 0, 0, 1
        best: tuple[float, tuple[int, ...], float, float] | None = None
        fb: tuple[float, tuple[int, ...], float, float] | None = None
        while pq and exp < budget_expansions:
            _, _, seq, _, _, node = heapq.heappop(pq)
            if len(seq) >= depth:
                continue
            step_acts = acts[: min(int(acts.shape[0]), budget_expansions - exp)]
            fc = self.fork_rollout_multi(node, step_acts, utility_matrix, lam_evoi=lam_evoi)
            n_eval = int(step_acts.shape[0])
            exp += n_eval
            for i in range(n_eval):
                sc, cseq = float(fc.scores[i]), (*seq, int(step_acts[i]))
                cand = (sc, cseq, float(fc.expected_utilities[i]), float(fc.evoi[i]))
                if fb is None or sc > fb[0]:
                    fb = cand
                if len(cseq) == depth:
                    if best is None or sc > best[0]:
                        best = cand
                else:
                    ctr += 1
                    heapq.heappush(
                        pq, (-sc, ctr, cseq, cand[2], cand[3], _slice_state(fc.next_states, i))
                    )
                    peak = max(peak, len(pq))
        sc_f, seq_f, eu_f, ev_f = best or fb or (0.0, (int(acts[0]),), 0.0, 0.0)
        return TreeSearchResult(seq_f, seq_f[0], sc_f, eu_f, ev_f, exp, s_bytes, peak)

    @torch.no_grad()
    def score_batch_bald(self, token_windows: Tensor) -> Tensor:
        """Score un lot de fenêtres `[B, T]` par leur gain épistémique `BALD` moyen."""
        return self.geodesic.predict(self.encode_sequence(token_windows))[4].mean(dim=-1)
