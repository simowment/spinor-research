"""Agent actif `UnifiedODLM` conforme à `MODEL_SPEC.md` §3 (`argmax [E[U] + λ·IG]`)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from oracle.householder_wy import LayerDecodeState
from oracle.unified_od_lm import UnifiedODConfig, UnifiedODLM
from torch import Tensor, nn

DecodeStates = list[LayerDecodeState]
UtilityFn = Callable[[Tensor, int], float]


@dataclass(frozen=True)
class RolloutForecast:
    """Prédictions calibrées et incertitudes exactes issues de `fork_rollout`."""

    probs_k: Tensor
    p_bar: Tensor
    h_total: Tensor
    h_alea: Tensor
    ig_jsd: Tensor
    hidden: Tensor
    next_states: DecodeStates


@dataclass(frozen=True)
class ActionDecision:
    """Trace d'une décision VNM + IG (§3, zéro seuil câblé)."""

    chosen_idx: int
    chosen_action: int
    expected_utilities: Tensor
    info_gains: Tensor
    scores: Tensor
    forecast: RolloutForecast


@dataclass(frozen=True)
class ActiveODConfig:
    """Hyperparamètres de l'agent actif `UnifiedODLM` (`D4`/`B7`)."""

    vocab_size: int = 24
    out_vocab_size: int = 8
    d_model: int = 32
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 64
    d_sphere: int = 16
    chunk_size: int = 16
    use_conv: bool = False
    k_heads: int = 4
    prior_scale: float = 0.6
    alpha_0: float = 0.15
    alpha_fs: float = 0.05
    mem_shrinkage: float = 0.4
    bootstrap_p: float = 0.75
    lr: float = 5e-3


def _map_layer(s: LayerDecodeState, fn: Callable[[Tensor], Tensor]) -> LayerDecodeState:
    opt = lambda x: None if x is None else fn(x)
    return LayerDecodeState(fn(s.s_mat), opt(s.conv_q), opt(s.conv_k), opt(s.conv_v))


def clone_decode_states(states: DecodeStates) -> DecodeStates:
    """Clone profondément une liste d'états `O(1)` sans muter l'original."""
    return [_map_layer(s, lambda t: t.clone()) for s in states]


def repeat_decode_states(states: DecodeStates, n: int) -> DecodeStates:
    """Duplique un état `O(1)` (`B = 1`) en lot contigu `B = n` sans partage."""
    if n < 1 or any(int(s.s_mat.shape[0]) != 1 for s in states):
        raise ValueError(f"repeat_decode_states exige n>=1 et B=1, reçu n={n}")
    return [
        _map_layer(s, lambda t: t.repeat(n, *((1,) * (t.ndim - 1))).contiguous()) for s in states
    ]


def compute_epistemic_jsd(probs_k: Tensor, eps: float = 1e-12) -> tuple[Tensor, ...]:
    """Décompose l'incertitude : `(p_bar, H(p_bar), mean_k H(p^{(k)}), JSD >= 0)`."""
    p_bar = probs_k.mean(dim=-2)
    h_tot = -(p_bar * p_bar.clamp_min(eps).log()).sum(dim=-1)
    h_alea = (-(probs_k * probs_k.clamp_min(eps).log()).sum(dim=-1)).mean(dim=-1)
    return p_bar, h_tot, h_alea, (h_tot - h_alea).clamp_min(0.0)


@dataclass
class _FsSlot:
    alpha: Tensor
    chal: Tensor
    log_bf: float


class FixedShareDirichletMemory:
    """Mémoire épisodique `Bayes_2L` Dirichlet–*Fixed-Share* (`B7`, `Kraft = 1`)."""

    def __init__(
        self,
        out_vocab_size: int,
        *,
        alpha_0: float = 0.15,
        alpha_fs: float = 0.05,
        shrinkage: float = 0.4,
    ) -> None:
        if out_vocab_size < 2 or alpha_0 <= 0.0 or not (0.0 < alpha_fs < 0.5):
            raise ValueError("Paramètres FixedShareDirichletMemory invalides")
        self.v_out, self.alpha_0 = out_vocab_size, float(alpha_0)
        self.log_prior_odds = math.log(float(alpha_fs) / (1.0 - float(alpha_fs)))
        self.shrinkage, self.max_h = float(shrinkage), math.log(float(out_vocab_size))
        self._table: dict[tuple[int, int], _FsSlot] = {}

    def _prior(self) -> Tensor:
        return torch.full((self.v_out,), self.alpha_0, dtype=torch.float32)

    def predict(self, key: tuple[int, int]) -> tuple[Tensor, float, float]:
        """Retourne `(p_fs [V_out], ig_eff >= 0, weight in (0, 1))` (prior exact à `n=0`)."""
        slot = self._table.get(key)
        alpha = self._prior() if slot is None else slot.alpha
        a_sum = float(alpha.sum().item())
        probs = alpha / a_sum
        h_mean = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
        e_h = float(
            torch.special.digamma(torch.tensor(a_sum + 1.0)).item()
            - (probs * torch.special.digamma(alpha + 1.0)).sum().item()
        )
        ig_eff = max(0.0, h_mean - e_h) * max(0.0, 1.0 - e_h / max(self.max_h, 1e-6))
        return probs, ig_eff, a_sum / (a_sum + self.shrinkage)

    def update(self, key: tuple[int, int], outcome: int) -> float:
        """Met à jour `key` par test bayésien 2-niveaux (`B7`) et retourne `gamma_t`."""
        if not (0 <= outcome < self.v_out):
            raise ValueError(f"outcome hors bornes: {outcome}")
        slot = self._table.get(key)
        if slot is None:
            alpha = self._prior()
            alpha[outcome] += 1.0
            self._table[key] = _FsSlot(alpha, self._prior(), self.log_prior_odds)
            return 0.0
        p_stat = float(slot.alpha[outcome].item()) / float(slot.alpha.sum().item())
        p_chal = float(slot.chal[outcome].item()) / float(slot.chal.sum().item())
        delta = math.log(max(p_chal, 1e-12) / max(p_stat, 1e-12))
        slot.log_bf = max(self.log_prior_odds, min(12.0, slot.log_bf + delta))
        gamma_t = 1.0 / (1.0 + math.exp(-slot.log_bf))
        if slot.log_bf > self.log_prior_odds + 1e-6:
            slot.chal[outcome] += 1.0
        else:
            slot.chal = self._prior()
        slot.alpha[outcome] += 1.0
        if gamma_t >= 0.85:
            slot.alpha, slot.chal, slot.log_bf = (
                slot.chal.clone(),
                self._prior(),
                self.log_prior_odds,
            )
        return gamma_t

    def predictive_pair_jsd(self, key_a: tuple[int, int], key_b: tuple[int, int]) -> float:
        """Gain d'information exact `JSD(p(.|a), p(.|b))` pour lever l'ambiguïté sur `g`."""
        p_a, _, _ = self.predict(key_a)
        p_b, _, _ = self.predict(key_b)
        return float(compute_epistemic_jsd(torch.stack((p_a, p_b), 0).unsqueeze(0))[3].item())


class ActiveUnifiedODAgent(nn.Module):
    """Agent actif unifié : `UnifiedODLM` `O(1)` + `K` têtes épistémiques + `Bayes_2L`."""

    def __init__(self, cfg: ActiveODConfig, *, seed: int = 0) -> None:
        super().__init__()
        self.cfg, gen = cfg, torch.Generator().manual_seed(seed + 101)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 17)
            self.backbone = UnifiedODLM(
                UnifiedODConfig(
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
            )
        mk = lambda: nn.ModuleList(
            [nn.Linear(cfg.d_model, cfg.out_vocab_size, bias=False) for _ in range(cfg.k_heads)]
        )
        self.epistemic_heads, self.prior_heads = mk(), mk()
        for h, p in zip(self.epistemic_heads, self.prior_heads, strict=True):
            assert isinstance(h, nn.Linear) and isinstance(p, nn.Linear)
            nn.init.normal_(h.weight, 0.0, 0.05, generator=gen)
            nn.init.normal_(p.weight, 0.0, 0.45, generator=gen)
            p.weight.requires_grad_(False)
        self.episodic_mem = FixedShareDirichletMemory(
            cfg.out_vocab_size,
            alpha_0=cfg.alpha_0,
            alpha_fs=cfg.alpha_fs,
            shrinkage=cfg.mem_shrinkage,
        )
        self._opt = torch.optim.Adam([p for p in self.parameters() if p.requires_grad], lr=cfg.lr)
        self._mask_gen = torch.Generator().manual_seed(seed + 997)

    def init_states(self, batch_size: int = 1, device: torch.device | None = None) -> DecodeStates:
        """Alloue un état `O(1)` initial vierge."""
        dev = device if device is not None else next(self.parameters()).device
        return self.backbone.init_decode_states(batch_size, dev, torch.float32)

    def _heads_probs(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        pairs = zip(self.epistemic_heads, self.prior_heads, strict=True)
        lg = torch.stack([h(hidden) + self.cfg.prior_scale * p(hidden) for h, p in pairs], -2)
        return lg, F.softmax(lg, dim=-1)

    @torch.no_grad()
    def fork_rollout(
        self,
        states: DecodeStates,
        candidate_actions: Tensor,
        *,
        context_key: int | None = None,
        use_episodic_mem: bool = True,
    ) -> RolloutForecast:
        """Clone l'état `O(1)` sur `M` actions et exécute un unique `step_decode` vectorisé."""
        acts = candidate_actions.to(dtype=torch.long, device=states[0].s_mat.device).reshape(-1)
        _, hidden, next_states = self.backbone.step_decode(
            acts, repeat_decode_states(states, int(acts.shape[0]))
        )
        _, probs_k = self._heads_probs(hidden)
        mem_stats: list[tuple[float, float]] = []
        if use_episodic_mem and context_key is not None:
            fused: list[Tensor] = []
            for idx in range(int(acts.shape[0])):
                p_fs, ig_fs, w_fs = self.episodic_mem.predict((context_key, int(acts[idx].item())))
                mem_stats.append((ig_fs, w_fs))
                fk = (1.0 - w_fs) * probs_k[idx] + w_fs * p_fs.to(probs_k).unsqueeze(0)
                fused.append(fk / fk.sum(dim=-1, keepdim=True).clamp_min(1e-12))
            probs_k = torch.stack(fused, dim=0)
        p_bar, h_tot, h_alea, ig_jsd = compute_epistemic_jsd(probs_k)
        if mem_stats:
            blended = [(1.0 - w) * float(ig_jsd[i]) + w * ig for i, (ig, w) in enumerate(mem_stats)]
            ig_jsd = torch.tensor(blended, dtype=probs_k.dtype, device=probs_k.device)
        return RolloutForecast(probs_k, p_bar, h_tot, h_alea, ig_jsd, hidden, next_states)

    def select_action(
        self,
        states: DecodeStates,
        candidate_actions: Tensor,
        utility_fn: UtilityFn,
        lam_ig: float,
        *,
        context_key: int | None = None,
        use_episodic_mem: bool = True,
        info_gain_override: Tensor | None = None,
        forecast_override: RolloutForecast | None = None,
    ) -> ActionDecision:
        """Applique strictement `MODEL_SPEC.md` §3 : `argmax [E_{p_bar}[U] + lam_ig * IG]`."""
        fc = forecast_override or self.fork_rollout(
            states, candidate_actions, context_key=context_key, use_episodic_mem=use_episodic_mem
        )
        acts = candidate_actions.reshape(-1)
        eu = [float(utility_fn(fc.p_bar[i], int(acts[i]))) for i in range(int(acts.shape[0]))]
        expected_u = torch.tensor(eu, dtype=torch.float32, device=fc.p_bar.device)
        info_g = fc.ig_jsd if info_gain_override is None else info_gain_override.float()
        scores = expected_u + float(lam_ig) * info_g
        best_i = int(torch.argmax(scores).item())
        return ActionDecision(best_i, int(acts[best_i].item()), expected_u, info_g, scores, fc)

    def observe_and_update(
        self,
        states: DecodeStates,
        action_token: int,
        outcome: int,
        *,
        context_key: int | None = None,
        use_episodic_mem: bool = True,
        train_neural: bool = True,
    ) -> tuple[DecodeStates, float, float]:
        """Avance l'état `O(1)`, met à jour `Bayes_2L` et entraîne par gradient bootstrap."""
        dev = states[0].s_mat.device
        act_t = torch.tensor([action_token], dtype=torch.long, device=dev)
        target_t = torch.tensor([outcome], dtype=torch.long, device=dev)
        gamma_fs = (
            self.episodic_mem.update((context_key, action_token), outcome)
            if (use_episodic_mem and context_key is not None)
            else 0.0
        )
        if not train_neural:
            with torch.no_grad():
                _, _, nxt = self.backbone.step_decode(act_t, states)
            return nxt, gamma_fs, 0.0
        _, hidden, nxt = self.backbone.step_decode(act_t, clone_decode_states(states))
        logits_k, probs_k = self._heads_probs(hidden)
        with torch.no_grad():
            h_alea = compute_epistemic_jsd(probs_k.detach())[2]
            purity = float(
                1.0 - h_alea.item() / max(math.log(float(self.cfg.out_vocab_size)), 1e-6)
            )
            gw = max(0.0, min(1.0, purity + gamma_fs))
            mask = torch.bernoulli(
                torch.full((self.cfg.k_heads,), self.cfg.bootstrap_p), generator=self._mask_gen
            ).to(dev)
            if float(mask.sum().item()) == 0.0:
                mask[0] = 1.0
        ce = [F.cross_entropy(logits_k[:, k, :], target_t) for k in range(self.cfg.k_heads)]
        loss = gw * (torch.stack(ce) * mask).sum() / mask.sum()
        self._opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 2.0)
        self._opt.step()
        return [_map_layer(s, lambda t: t.detach()) for s in nxt], gamma_fs, gw
