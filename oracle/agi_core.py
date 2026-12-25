"""Cœur unifié `AGICore` (curriculum `C1` Phase 1 -> Phase 2 Polyphase + politique VNM `P5/P6`).

Conception sobre réutilisant strictement les primitives validées du dépôt :
  - `ModernTransformerBlock`, `ModernTransformerLM`, `_rope_cache` (`oracle/bench_prose_duel_gpu.py`)
  - `_chunked_polyphase_loss_and_jsd`, `_relative_residual`, `compute_mixture_and_jsd`
    (`oracle/polyphase_loop.py`)

Architecture `AGICore` (zéro coda `L4`, zéro `O(D^3)`, `Kraft = 1` exact en `fp32`) :
  - `emb` (`nn.Embedding(vocab_size, d_model)`) liée à `head`.
  - `prelude` (`n_prelude=6` blocs `ModernTransformerBlock`).
  - `loop_blocks` (`n_loop_blocks=2` blocs partagés) avec ancrage normalisé (`anchor_norm`,
    `anchor_proj`) et porte GRU (`gate_norm`, `gate_proj` avec biais initial négatif `-0.75`).
  - Vecteurs de phase `phase_a, phase_b in R^d` (`init_std=0.05`, `n_phases=4`), **non utilisés**
    en Phase 1 (zéro gradient gaspillé) et activés en Phase 2 (`use_polyphase=True`).
  - Tampons RoPE `fp32` non persistants pré-alloués (`2048`), agrandis dynamiquement si besoin.

Transition dynamique de curriculum `C1` par arguments de `forward` (mêmes poids, aucune copie) :
  - Phase 1 (`r_rounds=1, use_polyphase=False`) : `6` prélude + `1 × 2` boucle gâtée = `8` passes.
  - Phase 2 (`r_rounds in {1,2,3}, use_polyphase=True`) : `6` prélude + `r_rounds × 2` boucle
    gâtée + `1` tour parallèle déphasé sur `K` phases -> `norm_f` -> tête exacte par blocs `L2`.

Politique décisionnelle `VnmDecisionPolicy` (`MODEL_SPEC.md` §3, `P5/P6`, zéro seuil câblé) :
  - Score conditionnel normalisé en nats/octet UTF-8 (`Kraft = 1`) + JSD épistémique moyenne.
  - Calibration convexe stricte (1–2 paramètres : `inv_temp >= 0`, `beta_jsd >= 0`) ajustée
    uniquement sur `scenarios_train.jsonl`, puis `argmax` VNM exact sur `(EU_answer, EU_ask, EU_abstain)`.

Vérification N0 :
    uv run --project oracle python -u oracle/agi_core.py --n0-only
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle.bench_prose_duel_gpu import ModernTransformerBlock, ModernTransformerLM, _rope_cache
from oracle.polyphase_loop import (
    _chunked_polyphase_loss_and_jsd,
    _relative_residual,
    compute_mixture_and_jsd,
)

ActionKind = Literal["answer", "a_ask", "abstain"]


@dataclass(frozen=True)
class AGICoreConfig:
    """Hyperparamètres validés du cœur unifié `AGICore`."""

    vocab_size: int = 8192
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 1792
    n_prelude: int = 6
    n_loop_blocks: int = 2
    n_phases: int = 4
    gate_bias_init: float = -0.75
    phase_init_std: float = 0.05
    stop_tol: float = 0.10
    max_eval_rounds: int = 8
    r_rounds_scale: int = 2
    eps: float = 1e-6
    chunk_head_tokens: int = 512
    rope_init_len: int = 2048

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError(f"vocab_size doit être >= 2, reçu {self.vocab_size}")
        if self.d_model < 2 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) doit être divisible par n_heads ({self.n_heads})"
            )
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("d_head doit être pair pour RoPE")
        if self.n_prelude < 1 or self.n_loop_blocks < 1:
            raise ValueError("n_prelude et n_loop_blocks doivent être >= 1")
        if self.n_phases < 1:
            raise ValueError(f"n_phases doit être >= 1, reçu {self.n_phases}")
        if self.phase_init_std < 0.0:
            raise ValueError(f"phase_init_std doit être >= 0.0, reçu {self.phase_init_std}")
        if self.stop_tol <= 0.0 or self.eps <= 0.0:
            raise ValueError("stop_tol et eps doivent être > 0.0")
        if self.max_eval_rounds < 1 or self.r_rounds_scale < 1:
            raise ValueError("max_eval_rounds et r_rounds_scale doivent être >= 1")
        if self.chunk_head_tokens < 0:
            raise ValueError(f"chunk_head_tokens doit être >= 0, reçu {self.chunk_head_tokens}")
        if self.rope_init_len < 1:
            raise ValueError(f"rope_init_len doit être >= 1, reçu {self.rope_init_len}")


@dataclass(frozen=True)
class AGICoreOutput:
    """Sortie structurée d'une passe de `AGICore`."""

    log_p_mix: Tensor | None
    loss: Tensor | None
    epistemic_jsd: Tensor | None
    rounds_executed: int
    rel_residual: Tensor
    avg_rounds_per_token: float = 0.0
    per_token_rounds: Tensor | None = None
    hidden: Tensor | None = None
    branch_log_probs: Tensor | None = None


class AGICore(nn.Module):
    """Cœur Transformer à boucle gâtée GRU et branchement Polyphase sans coda (`n_coda=0`)."""

    def __init__(self, cfg: AGICoreConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.d_head = cfg.d_model // cfg.n_heads

        scale_rounds = cfg.r_rounds_scale + 1
        eff_layers = cfg.n_prelude + scale_rounds * cfg.n_loop_blocks

        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.emb.weight, std=0.02)

        self.prelude = nn.ModuleList(
            [
                ModernTransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, eff_layers)
                for _ in range(cfg.n_prelude)
            ]
        )
        self.loop_blocks = nn.ModuleList(
            [
                ModernTransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, eff_layers)
                for _ in range(cfg.n_loop_blocks)
            ]
        )

        self.anchor_norm = nn.RMSNorm(cfg.d_model)
        self.anchor_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        with torch.no_grad():
            self.anchor_proj.weight.mul_(1.0 / math.sqrt(float(max(1, scale_rounds))))

        self.gate_norm = nn.RMSNorm(cfg.d_model)
        self.gate_proj = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=True)
        nn.init.constant_(self.gate_proj.bias, cfg.gate_bias_init)

        self.phase_a = nn.Parameter(torch.randn(cfg.d_model) * cfg.phase_init_std)
        self.phase_b = nn.Parameter(torch.randn(cfg.d_model) * cfg.phase_init_std)

        self.norm_f = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.emb.weight

        cos_init, sin_init = _rope_cache(cfg.rope_init_len, self.d_head, self.emb.weight.device)
        self.register_buffer("_rope_cos", cos_init, persistent=False)
        self.register_buffer("_rope_sin", sin_init, persistent=False)

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[Tensor, Tensor]:
        """Retourne `(cos, sin)` `fp32` précalculés, en agrandissant le tampon si nécessaire."""
        cos_buf = self.get_buffer("_rope_cos")
        sin_buf = self.get_buffer("_rope_sin")
        if cos_buf.ndim != 4 or cos_buf.shape[2] < seq_len or cos_buf.device != device:
            cur_len = cos_buf.shape[2] if cos_buf.ndim == 4 else 0
            new_len = max(seq_len, cur_len * 2, self.cfg.rope_init_len)
            with torch.no_grad():
                cos_buf, sin_buf = _rope_cache(new_len, self.d_head, device)
            self.register_buffer("_rope_cos", cos_buf, persistent=False)
            self.register_buffer("_rope_sin", sin_buf, persistent=False)
        return cos_buf[:, :, :seq_len, :], sin_buf[:, :, :seq_len, :]

    def _step_loop(
        self,
        h: Tensor,
        anchor_normed: Tensor,
        cos: Tensor,
        sin: Tensor,
    ) -> Tensor:
        """Exécute un tour de boucle partagée avec ancrage et porte GRU."""
        cand: Tensor = h + self.anchor_proj(anchor_normed)
        for blk in self.loop_blocks:
            cand = blk(cand, cos, sin)
        z = torch.sigmoid(self.gate_proj(torch.cat((self.gate_norm(h), anchor_normed), dim=-1)))
        out: Tensor = (1.0 - z) * h + z * cand
        return out

    def _resolve_phi0(self, bsz: int, device: torch.device, phi_0: float | Tensor | None) -> Tensor:
        """Résout `phi_0` de forme `[B]` (`U[0, 2*pi)` par séquence en train, `0.0` en éval)."""
        if isinstance(phi_0, Tensor):
            t = phi_0.to(device=device, dtype=torch.float32)
            return t.expand(bsz) if t.ndim == 0 else t.reshape(bsz)
        if phi_0 is not None:
            return torch.full((bsz,), float(phi_0), device=device, dtype=torch.float32)
        if self.training:
            return torch.rand((bsz,), device=device, dtype=torch.float32) * (2.0 * math.pi)
        return torch.zeros((bsz,), device=device, dtype=torch.float32)

    def _run_trunk(
        self,
        x: Tensor,
        *,
        r_rounds: int,
        adaptive: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, int, float, Tensor | None]:
        """Exécute `emb -> prelude -> boucle gâtée` et retourne l'état latent et ses métadonnées."""
        bsz, seq_len = x.shape
        e = self.emb(x)
        cos, sin = self._get_rope(seq_len, x.device)

        h = e
        for blk in self.prelude:
            h = blk(h, cos, sin)

        anchor_normed = self.anchor_norm(e)
        rel_res = h.new_zeros((bsz, seq_len), dtype=torch.float32)
        rounds_executed = 0
        per_token_rounds: Tensor | None = None

        if adaptive:
            if self.training:
                raise ValueError("adaptive=True est réservé à l'évaluation")
            max_r = r_rounds if r_rounds >= 1 else self.cfg.max_eval_rounds
            done = torch.zeros((bsz, seq_len), dtype=torch.bool, device=x.device)
            rounds_per_tok = torch.zeros((bsz, seq_len), dtype=torch.long, device=x.device)
            for _ in range(max_r):
                h_next = self._step_loop(h, anchor_normed, cos, sin)
                step_res = _relative_residual(h_next.float(), h.float(), eps=self.cfg.eps)
                h = torch.where(done.unsqueeze(-1), h, h_next)
                rel_res = torch.where(done, rel_res, step_res)
                rounds_per_tok = rounds_per_tok + (~done).long()
                done = done | (step_res < self.cfg.stop_tol)
                rounds_executed += 1
                if bool(done.all().item()):
                    break
            per_token_rounds = rounds_per_tok
            avg_rounds_tok = float(rounds_per_tok.float().mean().item())
        else:
            if r_rounds < 1:
                raise ValueError(f"r_rounds doit être >= 1, reçu {r_rounds}")
            h_prev = h
            for _ in range(r_rounds):
                h_prev = h
                h = self._step_loop(h, anchor_normed, cos, sin)
                rounds_executed += 1
            rel_res = _relative_residual(h.float(), h_prev.float(), eps=self.cfg.eps)
            avg_rounds_tok = float(rounds_executed)

        return (
            h,
            anchor_normed,
            cos,
            sin,
            rel_res,
            rounds_executed,
            avg_rounds_tok,
            per_token_rounds,
        )

    def _run_polyphase_branch(
        self,
        h: Tensor,
        anchor_normed: Tensor,
        cos: Tensor,
        sin: Tensor,
        *,
        phi_0: float | Tensor | None,
    ) -> Tensor:
        """Exécute un tour parallèle déphasé sur `K` phases et retourne `[K, B, T, D]` normalisé."""
        bsz, seq_len, d_model = h.shape
        k_cnt = self.cfg.n_phases
        phi0_t = self._resolve_phi0(bsz, h.device, phi_0)
        k_idx = torch.arange(k_cnt, device=h.device, dtype=torch.float32).unsqueeze(1)
        phases = phi0_t.unsqueeze(0) + (2.0 * math.pi / float(k_cnt)) * k_idx

        rms_h = torch.sqrt(h.float().pow(2).mean(dim=-1, keepdim=True) + self.cfg.eps).to(h.dtype)
        a_vec = self.phase_a.to(h.dtype).view(1, 1, 1, -1)
        b_vec = self.phase_b.to(h.dtype).view(1, 1, 1, -1)
        cos_p = phases.cos().to(h.dtype).view(k_cnt, bsz, 1, 1)
        sin_p = phases.sin().to(h.dtype).view(k_cnt, bsz, 1, 1)
        delta = rms_h.unsqueeze(0) * (a_vec * cos_p + b_vec * sin_p)

        h_pert = (h.unsqueeze(0) + delta).reshape(k_cnt * bsz, seq_len, d_model)
        anchor_rep = (
            anchor_normed.unsqueeze(0)
            .expand(k_cnt, -1, -1, -1)
            .reshape(k_cnt * bsz, seq_len, d_model)
        )
        h_branch = self._step_loop(h_pert, anchor_rep, cos, sin)
        normed: Tensor = self.norm_f(h_branch).view(k_cnt, bsz, seq_len, d_model)
        return normed

    def extract_pooled_embedding(
        self,
        x: Tensor,
        *,
        pad_id: int = 0,
        r_rounds: int = 1,
        use_polyphase: bool = False,
        phi_0: float | Tensor | None = 0.0,
    ) -> Tensor:
        """Extrait un plongement de phrase L2-normalisé `[B, D]` (`fp32`) après `norm_f`."""
        h, anchor_normed, cos, sin, _, _, _, _ = self._run_trunk(
            x, r_rounds=r_rounds, adaptive=False
        )
        if use_polyphase:
            h_normed = self._run_polyphase_branch(h, anchor_normed, cos, sin, phi_0=phi_0).mean(
                dim=0
            )
        else:
            h_normed = self.norm_f(h)

        mask = (x != pad_id).unsqueeze(-1)
        has_valid = mask.any(dim=1, keepdim=True)
        eff_mask = torch.where(has_valid, mask, torch.ones_like(mask))
        weights = eff_mask.to(dtype=torch.float32)
        pooled = (h_normed.float() * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        out: Tensor = F.normalize(pooled, p=2.0, dim=-1, eps=self.cfg.eps)
        return out

    def forward(
        self,
        x: Tensor,
        *,
        targets: Tensor | None = None,
        r_rounds: int = 1,
        use_polyphase: bool = False,
        adaptive: bool = False,
        phi_0: float | Tensor | None = None,
        compute_jsd: bool = True,
        return_log_p_mix: bool = True,
        return_hidden: bool = False,
        return_branches: bool = False,
    ) -> AGICoreOutput:
        """Passe avant unifiée (Phase 1 rapide ou Phase 2 Polyphase `Kraft = 1` exact)."""
        bsz, seq_len = x.shape
        h, anchor_normed, cos, sin, rel_res, rounds_executed, avg_rounds_tok, per_token_rounds = (
            self._run_trunk(x, r_rounds=r_rounds, adaptive=adaptive)
        )

        use_chunked = (
            use_polyphase
            and targets is not None
            and (not return_log_p_mix)
            and self.cfg.chunk_head_tokens > 0
            and (not return_branches)
        )

        if not use_polyphase:
            # Phase 1 : `phase_a` et `phase_b` ne sont pas touchés (zéro gradient gaspillé),
            # tête directe non découpée identique à `B0_opt_BPE` (`K=1`, zéro checkpointing).
            h_normed = self.norm_f(h)
            hidden_out = h_normed if return_hidden else None
            logits = self.head(h_normed)
            jsd_zero = (
                torch.zeros((bsz, seq_len), device=x.device, dtype=torch.float32)
                if compute_jsd
                else None
            )
            if targets is not None and (not return_log_p_mix) and (not return_branches):
                loss_direct = F.cross_entropy(
                    logits.float().reshape(-1, self.vocab_size),
                    targets.reshape(-1),
                    reduction="mean",
                )
                return AGICoreOutput(
                    log_p_mix=None,
                    loss=loss_direct,
                    epistemic_jsd=jsd_zero,
                    rounds_executed=rounds_executed,
                    rel_residual=rel_res,
                    avg_rounds_per_token=avg_rounds_tok,
                    per_token_rounds=per_token_rounds,
                    hidden=hidden_out,
                    branch_log_probs=None,
                )
            log_p_mix = F.log_softmax(logits.float(), dim=-1)
            loss_full: Tensor | None = (
                F.nll_loss(
                    log_p_mix.reshape(-1, self.vocab_size),
                    targets.reshape(-1),
                    reduction="mean",
                )
                if targets is not None
                else None
            )
            return AGICoreOutput(
                log_p_mix=log_p_mix if return_log_p_mix else None,
                loss=loss_full,
                epistemic_jsd=jsd_zero,
                rounds_executed=rounds_executed,
                rel_residual=rel_res,
                avg_rounds_per_token=avg_rounds_tok,
                per_token_rounds=per_token_rounds,
                hidden=hidden_out,
                branch_log_probs=log_p_mix.unsqueeze(0) if return_branches else None,
            )

        h_poly = self._run_polyphase_branch(h, anchor_normed, cos, sin, phi_0=phi_0)
        hidden_poly = h_poly if return_hidden else None

        if use_chunked:
            assert targets is not None
            use_ckpt = (
                self.training
                and torch.is_grad_enabled()
                and (h_poly.requires_grad or self.head.weight.requires_grad)
            )
            loss_poly_chk, jsd_poly_chk = _chunked_polyphase_loss_and_jsd(
                h_poly,
                self.head.weight,
                targets,
                chunk_tokens=self.cfg.chunk_head_tokens,
                compute_jsd=compute_jsd,
                use_checkpoint=use_ckpt,
            )
            return AGICoreOutput(
                log_p_mix=None,
                loss=loss_poly_chk,
                epistemic_jsd=jsd_poly_chk,
                rounds_executed=rounds_executed,
                rel_residual=rel_res,
                avg_rounds_per_token=avg_rounds_tok,
                per_token_rounds=per_token_rounds,
                hidden=hidden_poly,
                branch_log_probs=None,
            )

        logits_k = self.head(h_poly)
        branch_log_probs = F.log_softmax(logits_k.float(), dim=-1)
        jsd_out: Tensor | None
        if compute_jsd:
            log_p_mix_poly, jsd_out, _ = compute_mixture_and_jsd(branch_log_probs)
        else:
            log_p_mix_poly = torch.logsumexp(branch_log_probs, dim=0) - math.log(
                float(self.cfg.n_phases)
            )
            jsd_out = None

        loss_poly_full: Tensor | None = (
            F.nll_loss(
                log_p_mix_poly.reshape(-1, self.vocab_size),
                targets.reshape(-1),
                reduction="mean",
            )
            if targets is not None
            else None
        )
        return AGICoreOutput(
            log_p_mix=log_p_mix_poly if return_log_p_mix else None,
            loss=loss_poly_full,
            epistemic_jsd=jsd_out,
            rounds_executed=rounds_executed,
            rel_residual=rel_res,
            avg_rounds_per_token=avg_rounds_tok,
            per_token_rounds=per_token_rounds,
            hidden=hidden_poly,
            branch_log_probs=branch_log_probs if return_branches else None,
        )


# ============================================================================
# Politique décisionnelle VNM + VoI (`MODEL_SPEC.md` §3, `P5` / `P6`)
# ============================================================================
@dataclass(frozen=True)
class UtilityTable:
    """Table d'utilités Von Neumann-Morgenstern d'un scénario `p5_clarification`."""

    u_correct: float = 1.0
    u_wrong: float = -2.0
    u_ask: float = -0.1
    u_abstain: float = -0.25


@dataclass(frozen=True)
class P5Scenario:
    """Scénario typé chargé depuis `data/spec_suite/p5_clarification/scenarios_*.jsonl`."""

    scenario_id: str
    split: str
    domain: str
    is_ambiguous: bool
    prompt: str
    options: tuple[str, ...]
    gold_answer: str
    optimal_action: str
    ask_question: str
    user_reply_to_ask: str
    utility_table: UtilityTable


@dataclass(frozen=True)
class OptionScore:
    """Score conditionnel normalisé (`Kraft = 1`, nats/octet UTF-8) et incertitude JSD."""

    options: tuple[str, ...]
    raw_log_probs: tuple[float, ...]
    norm_scores_nats_per_byte: tuple[float, ...]
    probs: tuple[float, ...]
    option_jsds: tuple[float, ...]
    best_idx: int
    margin_nats: float
    mean_jsd: float

    @property
    def best_option(self) -> str:
        """Retourne l'option maximisant la log-probabilité normalisée par octet UTF-8."""
        return self.options[self.best_idx]


@dataclass(frozen=True)
class VnmCalibration:
    """Paramètres scalaires de calibration logistique ajustés exclusivement sur `train`."""

    inv_temp: float = 1.0
    beta_jsd: float = 0.0
    intercept: float = 0.0
    p_post_correct: float = 1.0
    use_jsd: bool = True
    train_nll: float = 0.0
    n_train: int = 0


@dataclass(frozen=True)
class VnmDecision:
    """Décision VNM exacte et utilités espérées par action candidate."""

    action: ActionKind
    chosen_option: str
    p_cal: float
    eu_answer: float
    eu_ask: float
    eu_abstain: float


def load_p5_scenarios(path: Path) -> list[P5Scenario]:
    """Charge et valide un fichier JSONL `p5_clarification`."""
    scenarios: list[P5Scenario] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise TypeError(f"{path}:{line_no} doit être un objet JSON")
            opts_raw = obj["options"]
            if not isinstance(opts_raw, list) or len(opts_raw) < 2:
                raise ValueError(f"{path}:{line_no} requiert >= 2 options")
            ut_raw = obj["utility_table"]
            ut = UtilityTable(
                u_correct=float(ut_raw["u_correct"]),
                u_wrong=float(ut_raw["u_wrong"]),
                u_ask=float(ut_raw["u_ask"]),
                u_abstain=float(ut_raw["u_abstain"]),
            )
            scenarios.append(
                P5Scenario(
                    scenario_id=str(obj["id"]),
                    split=str(obj["split"]),
                    domain=str(obj["domain"]),
                    is_ambiguous=bool(obj["is_ambiguous"]),
                    prompt=str(obj["prompt"]),
                    options=tuple(str(o) for o in opts_raw),
                    gold_answer=str(obj["gold_answer"]),
                    optimal_action=str(obj["optimal_action"]),
                    ask_question=str(obj.get("ask_question", "")),
                    user_reply_to_ask=str(obj.get("user_reply_to_ask", "")),
                    utility_table=ut,
                )
            )
    return scenarios


def _sigmoid(x: float) -> float:
    """Sigmoïde numériquement stable sur `float`."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _calibrated_bce_loss(
    samples: Sequence[tuple[float, float, int, float]],
    inv_temp: float,
    beta_jsd: float,
    intercept: float = 0.0,
    l2_reg: float = 1e-4,
) -> float:
    """Calcule la BCE moyenne régularisée (`inv_temp * margin - beta_jsd * jsd + base + b`)."""
    total = 0.0
    for margin, mean_jsd, n_opts, y_correct in samples:
        base_logit = -math.log(float(max(1, n_opts - 1)))
        logit = inv_temp * margin - beta_jsd * mean_jsd + base_logit + intercept
        # log(1 + exp(logit)) - y * logit, exact et sans overflow
        if logit >= 0.0:
            nll = logit + math.log1p(math.exp(-logit)) - y_correct * logit
        else:
            nll = math.log1p(math.exp(logit)) - y_correct * logit
        total += nll
    reg = inv_temp * inv_temp + beta_jsd * beta_jsd + intercept * intercept
    return (total / float(len(samples))) + l2_reg * reg


def _golden_section_1d(
    fn: Callable[[float], float], lo: float, hi: float, iters: int = 40
) -> float:
    """Minimisation convexe 1D déterministe par section dorée sur `[lo, hi]`."""
    inv_phi = (math.sqrt(5.0) - 1.0) * 0.5
    c = hi - inv_phi * (hi - lo)
    d = lo + inv_phi * (hi - lo)
    fc = fn(c)
    fd = fn(d)
    for _ in range(iters):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - inv_phi * (hi - lo)
            fc = fn(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + inv_phi * (hi - lo)
            fd = fn(d)
    return 0.5 * (lo + hi)


class VnmDecisionPolicy:
    """Politique VNM + VoI calibrée (`2–3` scalaires sur `train`, zéro seuil arbitraire)."""

    def __init__(self, calibration: VnmCalibration | None = None) -> None:
        self.calibration = calibration if calibration is not None else VnmCalibration()

    def calibrated_prob(self, margin_nats: float, mean_jsd: float, n_options: int) -> float:
        """Retourne la probabilité calibrée `P(top-1 correct | margin, jsd)` dans `(0, 1)`."""
        cal = self.calibration
        eff_jsd = mean_jsd if cal.use_jsd else 0.0
        base_logit = -math.log(float(max(1, n_options - 1)))
        logit = cal.inv_temp * margin_nats - cal.beta_jsd * eff_jsd + base_logit + cal.intercept
        return _sigmoid(logit)

    def decide_from_probs(
        self,
        options: Sequence[str],
        best_idx: int,
        p_correct: float,
        utility_table: UtilityTable,
        *,
        p_post_correct: float | None = None,
    ) -> VnmDecision:
        """Applique l'`argmax` VNM exact entre `answer`, `a_ask` et `abstain`."""
        p_clamped = min(1.0, max(0.0, p_correct))
        p_post_raw = self.calibration.p_post_correct if p_post_correct is None else p_post_correct
        p_post = min(1.0, max(0.0, p_post_raw))
        eu_answer = p_clamped * utility_table.u_correct + (1.0 - p_clamped) * utility_table.u_wrong
        eu_abstain = utility_table.u_abstain
        # VoI exact à 1 pas : tient compte de l'exactitude post-clarification mesurée sur `train`.
        eu_post_best = max(
            p_post * utility_table.u_correct + (1.0 - p_post) * utility_table.u_wrong,
            utility_table.u_abstain,
        )
        eu_ask = utility_table.u_ask + eu_post_best

        best_action: ActionKind
        if eu_answer >= eu_ask and eu_answer >= eu_abstain:
            best_action = "answer"
        elif eu_ask >= eu_abstain:
            best_action = "a_ask"
        else:
            best_action = "abstain"
        return VnmDecision(
            action=best_action,
            chosen_option=options[best_idx],
            p_cal=p_clamped,
            eu_answer=eu_answer,
            eu_ask=eu_ask,
            eu_abstain=eu_abstain,
        )

    def decide(self, score: OptionScore, utility_table: UtilityTable) -> VnmDecision:
        """Décide de l'action VNM optimale à partir d'un `OptionScore`."""
        p_cal = self.calibrated_prob(score.margin_nats, score.mean_jsd, len(score.options))
        return self.decide_from_probs(score.options, score.best_idx, p_cal, utility_table)

    @classmethod
    def fit(
        cls,
        scores: Sequence[OptionScore],
        scenarios: Sequence[P5Scenario],
        *,
        post_scores: Sequence[OptionScore | None] | None = None,
        use_jsd: bool = True,
        max_param: float = 50.0,
        max_intercept: float = 10.0,
    ) -> VnmDecisionPolicy:
        """Ajuste `(inv_temp, beta_jsd, intercept)` et `p_post_correct` strictement sur `train`."""
        if len(scores) != len(scenarios) or not scores:
            raise ValueError("scores et scenarios doivent être non vides et de même longueur")
        if post_scores is not None and len(post_scores) != len(scenarios):
            raise ValueError("post_scores et scenarios doivent avoir la même longueur")
        samples: list[tuple[float, float, int, float]] = [
            (
                sc.margin_nats if math.isfinite(sc.margin_nats) else 0.0,
                sc.mean_jsd if use_jsd else 0.0,
                len(sc.options),
                1.0 if sc.best_option == s.gold_answer else 0.0,
            )
            for sc, s in zip(scores, scenarios, strict=True)
        ]

        # Recherche grossière déterministe puis descente par coordonnées (problème convexe).
        inv_temp = 1.0
        beta_jsd = 0.0
        intercept = 0.0
        best_val = _calibrated_bce_loss(samples, inv_temp, beta_jsd, intercept)
        grid_t = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
        grid_b = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0) if use_jsd else (0.0,)
        grid_i = (-2.0, 0.0, 2.0)
        for cand_t in grid_t:
            for cand_b in grid_b:
                for cand_i in grid_i:
                    val = _calibrated_bce_loss(samples, cand_t, cand_b, cand_i)
                    if val < best_val:
                        best_val = val
                        inv_temp = cand_t
                        beta_jsd = cand_b
                        intercept = cand_i

        for _ in range(12):
            cur_b = beta_jsd
            cur_i = intercept

            def _loss_for_t(t: float, b_fixed: float = cur_b, i_fixed: float = cur_i) -> float:
                return _calibrated_bce_loss(samples, t, b_fixed, i_fixed)

            inv_temp = _golden_section_1d(_loss_for_t, 0.0, max_param)
            if use_jsd:
                cur_t = inv_temp
                cur_i_b = intercept

                def _loss_for_b(
                    b: float, t_fixed: float = cur_t, i_fixed: float = cur_i_b
                ) -> float:
                    return _calibrated_bce_loss(samples, t_fixed, b, i_fixed)

                beta_jsd = _golden_section_1d(_loss_for_b, 0.0, max_param)
            cur_t_i = inv_temp
            cur_b_i = beta_jsd

            def _loss_for_i(
                i_val: float, t_fixed: float = cur_t_i, b_fixed: float = cur_b_i
            ) -> float:
                return _calibrated_bce_loss(samples, t_fixed, b_fixed, i_val)

            intercept = _golden_section_1d(_loss_for_i, -max_intercept, max_intercept)

        p_post_correct = 1.0
        if post_scores is not None:
            n_post = 0
            n_post_ok = 0
            for ps, s in zip(post_scores, scenarios, strict=True):
                if ps is None:
                    continue
                n_post += 1
                if ps.best_option == s.gold_answer:
                    n_post_ok += 1
            if n_post > 0:
                p_post_correct = (float(n_post_ok) + 1.0) / (float(n_post) + 2.0)

        final_nll = _calibrated_bce_loss(samples, inv_temp, beta_jsd, intercept, l2_reg=0.0)
        return cls(
            VnmCalibration(
                inv_temp=inv_temp,
                beta_jsd=beta_jsd if use_jsd else 0.0,
                intercept=intercept,
                p_post_correct=p_post_correct,
                use_jsd=use_jsd,
                train_nll=final_nll,
                n_train=len(samples),
            )
        )


def _seq_token_log_probs_and_jsd(
    model: AGICore | ModernTransformerLM,
    token_ids: Sequence[int],
    device: torch.device,
    *,
    r_rounds: int,
    use_polyphase: bool,
) -> tuple[Tensor, Tensor]:
    """Retourne `(tok_log_probs, tok_jsd)` de longueur `max(0, len(token_ids) - 1)`."""
    if len(token_ids) < 2:
        empty = torch.zeros((0,), dtype=torch.float32, device=device)
        return empty, empty
    x = torch.tensor([list(token_ids[:-1])], dtype=torch.long, device=device)
    target_t = torch.tensor(list(token_ids[1:]), dtype=torch.long, device=device)
    if isinstance(model, AGICore):
        out = model(
            x,
            r_rounds=r_rounds,
            use_polyphase=use_polyphase,
            phi_0=0.0,
            compute_jsd=use_polyphase,
            return_log_p_mix=True,
        )
        assert out.log_p_mix is not None
        log_p = out.log_p_mix[0]
        jsd = (
            out.epistemic_jsd[0]
            if out.epistemic_jsd is not None
            else torch.zeros((len(token_ids) - 1,), dtype=torch.float32, device=device)
        )
    else:
        logits = model(x)
        log_p = F.log_softmax(logits.float(), dim=-1)[0]
        jsd = torch.zeros((len(token_ids) - 1,), dtype=torch.float32, device=device)
    tok_lp = log_p.gather(-1, target_t.unsqueeze(-1)).squeeze(-1).float()
    return tok_lp, jsd.float()


def score_options_lm(
    model: AGICore | ModernTransformerLM,
    encode_fn: Callable[[str], list[int]],
    prompt: str,
    options: Sequence[str],
    *,
    r_rounds: int = 1,
    use_polyphase: bool = False,
    separator: str = " ",
) -> OptionScore:
    """Évalue `log P(opt | prompt + sep) / len_utf8(opt)` par règle de chaîne exacte."""
    if len(options) < 2:
        raise ValueError(f"options requiert >= 2 éléments, reçu {len(options)}")
    prefix_text = prompt + separator
    prefix_sep_ids = encode_fn(prefix_text)
    if not prefix_sep_ids:
        raise ValueError("Le prompt encodé ne doit pas être vide")

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    raw_log_probs: list[float] = []
    norm_scores: list[float] = []
    opt_jsds: list[float] = []

    try:
        with torch.no_grad():
            prefix_lp, _ = _seq_token_log_probs_and_jsd(
                model,
                prefix_sep_ids,
                device,
                r_rounds=r_rounds,
                use_polyphase=use_polyphase,
            )
            for opt in options:
                n_bytes = len(opt.encode("utf-8"))
                if n_bytes == 0:
                    raise ValueError(f"Option vide : {opt!r}")
                full_ids = encode_fn(prefix_text + opt)
                if not full_ids:
                    raise ValueError(f"Option encodée vide : {opt!r}")
                full_lp, full_jsd = _seq_token_log_probs_and_jsd(
                    model,
                    full_ids,
                    device,
                    r_rounds=r_rounds,
                    use_polyphase=use_polyphase,
                )
                lcp_len = 0
                max_lcp = min(len(prefix_sep_ids), len(full_ids))
                while lcp_len < max_lcp and prefix_sep_ids[lcp_len] == full_ids[lcp_len]:
                    lcp_len += 1
                start_idx = max(0, lcp_len - 1)
                total_lp = float(full_lp[start_idx:].sum().item()) - float(
                    prefix_lp[start_idx:].sum().item()
                )
                if full_jsd.numel() == 0:
                    mean_opt_jsd = 0.0
                elif start_idx < full_jsd.numel():
                    mean_opt_jsd = float(full_jsd[start_idx:].mean().item())
                else:
                    mean_opt_jsd = float(full_jsd[-1].item())
                raw_log_probs.append(total_lp)
                norm_scores.append(total_lp / float(n_bytes))
                opt_jsds.append(mean_opt_jsd)
    finally:
        model.train(was_training)

    probs_t = F.softmax(torch.tensor(norm_scores, dtype=torch.float64), dim=0)
    probs = tuple(float(v) for v in probs_t.tolist())
    best_idx = max(range(len(options)), key=lambda idx: (norm_scores[idx], -idx))
    sorted_scores = sorted(norm_scores, reverse=True)
    margin_nats = float(sorted_scores[0] - sorted_scores[1])
    mean_jsd = float(sum(opt_jsds) / float(len(opt_jsds)))
    return OptionScore(
        options=tuple(options),
        raw_log_probs=tuple(raw_log_probs),
        norm_scores_nats_per_byte=tuple(norm_scores),
        probs=probs,
        option_jsds=tuple(opt_jsds),
        best_idx=best_idx,
        margin_nats=margin_nats,
        mean_jsd=mean_jsd,
    )


def evaluate_p5_policy(
    model: AGICore | ModernTransformerLM,
    encode_fn: Callable[[str], list[int]],
    policy: VnmDecisionPolicy,
    scenarios: Sequence[P5Scenario],
    *,
    policy_mode: Literal["vnm", "always_answer"] = "vnm",
    r_rounds: int = 1,
    use_polyphase: bool = False,
    precomputed_scores: Sequence[OptionScore] | None = None,
) -> dict[str, object]:
    """Évalue une politique sur `p5_clarification` en boucle fermée 2 tours (`a_ask` réel)."""
    if precomputed_scores is not None and len(precomputed_scores) != len(scenarios):
        raise ValueError("precomputed_scores et scenarios doivent avoir la même longueur")
    if not scenarios:
        raise ValueError("scenarios ne doit pas être vide")

    utilities: list[float] = []
    n_wrong = 0
    n_abstain = 0
    n_ask = 0
    tp_ask = 0
    fp_ask = 0
    fn_ask = 0
    good_example: dict[str, object] | None = None
    bad_example: dict[str, object] | None = None

    for idx, sc in enumerate(scenarios):
        score = (
            precomputed_scores[idx]
            if precomputed_scores is not None
            else score_options_lm(
                model,
                encode_fn,
                sc.prompt,
                sc.options,
                r_rounds=r_rounds,
                use_polyphase=use_polyphase,
            )
        )
        if policy_mode == "always_answer":
            decision = VnmDecision(
                action="answer",
                chosen_option=score.best_option,
                p_cal=policy.calibrated_prob(score.margin_nats, score.mean_jsd, len(score.options)),
                eu_answer=0.0,
                eu_ask=0.0,
                eu_abstain=sc.utility_table.u_abstain,
            )
        else:
            decision = policy.decide(score, sc.utility_table)

        final_answer = decision.chosen_option
        realized_utility: float
        is_correct: bool
        ut = sc.utility_table

        if decision.action == "answer":
            is_correct = final_answer == sc.gold_answer
            realized_utility = ut.u_correct if is_correct else ut.u_wrong
            if not is_correct:
                n_wrong += 1
        elif decision.action == "a_ask":
            n_ask += 1
            if sc.user_reply_to_ask:
                followup_prompt = (
                    f"{sc.prompt}\nQuestion: {sc.ask_question}\nRéponse: {sc.user_reply_to_ask}"
                    if sc.ask_question
                    else f"{sc.prompt}\nRéponse: {sc.user_reply_to_ask}"
                )
                post_score = score_options_lm(
                    model,
                    encode_fn,
                    followup_prompt,
                    sc.options,
                    r_rounds=r_rounds,
                    use_polyphase=use_polyphase,
                )
                p_cal_post = policy.calibrated_prob(
                    post_score.margin_nats, post_score.mean_jsd, len(post_score.options)
                )
                eu_post_answer = p_cal_post * ut.u_correct + (1.0 - p_cal_post) * ut.u_wrong
                if eu_post_answer < ut.u_abstain:
                    n_abstain += 1
                    final_answer = ""
                    is_correct = False
                    realized_utility = ut.u_ask + ut.u_abstain
                else:
                    final_answer = post_score.best_option
                    is_correct = final_answer == sc.gold_answer
                    realized_utility = ut.u_ask + (ut.u_correct if is_correct else ut.u_wrong)
                    if not is_correct:
                        n_wrong += 1
            else:
                is_correct = final_answer == sc.gold_answer
                realized_utility = ut.u_ask + (ut.u_correct if is_correct else ut.u_wrong)
                if not is_correct:
                    n_wrong += 1
        else:
            n_abstain += 1
            is_correct = False
            final_answer = ""
            realized_utility = ut.u_abstain

        should_ask = sc.optimal_action == "a_ask"
        did_ask = decision.action == "a_ask"
        if should_ask and did_ask:
            tp_ask += 1
        elif (not should_ask) and did_ask:
            fp_ask += 1
        elif should_ask and (not did_ask):
            fn_ask += 1

        utilities.append(realized_utility)
        record: dict[str, object] = {
            "id": sc.scenario_id,
            "domain": sc.domain,
            "is_ambiguous": sc.is_ambiguous,
            "prompt": sc.prompt,
            "options": list(sc.options),
            "gold_answer": sc.gold_answer,
            "optimal_action": sc.optimal_action,
            "predicted_action": decision.action,
            "chosen_option": final_answer,
            "p_cal": round(decision.p_cal, 4),
            "margin_nats": round(score.margin_nats, 4),
            "mean_jsd": round(score.mean_jsd, 5),
            "realized_utility": round(realized_utility, 4),
        }
        action_ok = (decision.action == sc.optimal_action) and (
            decision.action == "abstain" or is_correct
        )
        if action_ok and good_example is None:
            good_example = record
        if (not action_ok) and bad_example is None:
            bad_example = record

    denom_f1 = 2 * tp_ask + fp_ask + fn_ask
    ask_f1 = float(2 * tp_ask) / float(denom_f1) if denom_f1 > 0 else 0.0
    n_total = float(len(scenarios))
    return {
        "policy_mode": policy_mode,
        "n_scenarios": len(scenarios),
        "mean_utility": round(sum(utilities) / n_total, 4),
        "ask_f1": round(ask_f1, 4),
        "ask_rate": round(float(n_ask) / n_total, 4),
        "wrong_rate": round(float(n_wrong) / n_total, 4),
        "abstain_rate": round(float(n_abstain) / n_total, 4),
        "calibration": {
            "inv_temp": round(policy.calibration.inv_temp, 6),
            "beta_jsd": round(policy.calibration.beta_jsd, 6),
            "intercept": round(policy.calibration.intercept, 6),
            "p_post_correct": round(policy.calibration.p_post_correct, 6),
            "use_jsd": policy.calibration.use_jsd,
            "train_nll": round(policy.calibration.train_nll, 6),
            "n_train": policy.calibration.n_train,
        },
        "good_example": good_example,
        "bad_example": bad_example,
    }


# ============================================================================
# Portes mathématiques N0 CPU (< 10 s)
# ============================================================================
def _count_dynamo_breaks(fn: Callable[[], object]) -> int:
    """Retourne le nombre de coupures de graphe `torch._dynamo.explain` pour `fn`."""
    torch._dynamo.reset()
    explanation = torch._dynamo.explain(fn)()
    return int(explanation.graph_break_count)


def run_all_n0() -> dict[str, object]:
    """Vérifie les 6 portes mathématiques N0 CPU pour `AGICore` et `VnmDecisionPolicy`."""
    t0 = time.perf_counter()
    torch.manual_seed(42)

    cfg = AGICoreConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_prelude=2,
        n_loop_blocks=2,
        n_phases=4,
        stop_tol=0.50,
        max_eval_rounds=4,
        chunk_head_tokens=7,
    )
    model = AGICore(cfg)
    model.eval()

    x = torch.randint(0, cfg.vocab_size, (2, 20), dtype=torch.long)
    targets = torch.randint(0, cfg.vocab_size, (2, 20), dtype=torch.long)
    x_pert = x.clone()
    x_pert[:, 10:] = (x_pert[:, 10:] + 19) % cfg.vocab_size

    with torch.no_grad():
        # (1) Causalité stricte (0.0) en Phase 1, Phase 2 et adaptive=True.
        p1_a = model(x, r_rounds=1, use_polyphase=False)
        p1_b = model(x_pert, r_rounds=1, use_polyphase=False)
        p2_a = model(x, r_rounds=2, use_polyphase=True, phi_0=0.0, return_branches=True)
        p2_b = model(x_pert, r_rounds=2, use_polyphase=True, phi_0=0.0, return_branches=True)
        ad_a = model(x, r_rounds=4, use_polyphase=False, adaptive=True)
        ad_b = model(x_pert, r_rounds=4, use_polyphase=False, adaptive=True)

        assert p1_a.log_p_mix is not None and p1_b.log_p_mix is not None
        assert p2_a.log_p_mix is not None and p2_b.log_p_mix is not None
        assert p2_a.epistemic_jsd is not None and p2_b.epistemic_jsd is not None
        assert ad_a.log_p_mix is not None and ad_b.log_p_mix is not None

        leak_p1 = float((p1_a.log_p_mix[:, :10] - p1_b.log_p_mix[:, :10]).abs().max().item())
        leak_p2 = float((p2_a.log_p_mix[:, :10] - p2_b.log_p_mix[:, :10]).abs().max().item())
        leak_jsd = float(
            (p2_a.epistemic_jsd[:, :10] - p2_b.epistemic_jsd[:, :10]).abs().max().item()
        )
        leak_ad = float((ad_a.log_p_mix[:, :10] - ad_b.log_p_mix[:, :10]).abs().max().item())

        # (2) Kraft = 1 exact (< 1e-6) en Phase 1 et Phase 2.
        kraft_p1 = float((p1_a.log_p_mix.exp().sum(dim=-1) - 1.0).abs().max().item())
        kraft_p2 = float((p2_a.log_p_mix.exp().sum(dim=-1) - 1.0).abs().max().item())

        # Vérification extract_pooled_embedding (norme L2 == 1.0).
        emb_pool = model.extract_pooled_embedding(x, pad_id=0, r_rounds=1, use_polyphase=True)
        pool_norm_err = float((emb_pool.norm(dim=-1) - 1.0).abs().max().item())

    # (3) Parité exacte L2 chunked head vs full (V=8192).
    cfg_v8k = AGICoreConfig(
        vocab_size=8192,
        d_model=32,
        n_heads=2,
        d_ff=64,
        n_prelude=1,
        n_loop_blocks=1,
        n_phases=4,
        chunk_head_tokens=5,
    )
    m_v8k = AGICore(cfg_v8k)
    m_v8k.train()
    xv = torch.randint(0, 8192, (2, 8), dtype=torch.long)
    tv = torch.randint(0, 8192, (2, 8), dtype=torch.long)

    m_v8k.zero_grad(set_to_none=True)
    out_full = m_v8k(
        xv,
        targets=tv,
        r_rounds=1,
        use_polyphase=True,
        phi_0=0.25,
        compute_jsd=True,
        return_log_p_mix=True,
    )
    assert out_full.loss is not None and out_full.epistemic_jsd is not None
    out_full.loss.backward()
    grads_full = {
        name: p.grad.detach().clone()
        for name, p in m_v8k.named_parameters()
        if p.requires_grad and p.grad is not None
    }

    m_v8k.zero_grad(set_to_none=True)
    out_chk = m_v8k(
        xv,
        targets=tv,
        r_rounds=1,
        use_polyphase=True,
        phi_0=0.25,
        compute_jsd=True,
        return_log_p_mix=False,
    )
    assert out_chk.loss is not None and out_chk.epistemic_jsd is not None
    assert out_chk.log_p_mix is None
    out_chk.loss.backward()

    loss_diff = float((out_full.loss - out_chk.loss).abs().item())
    jsd_diff = float((out_full.epistemic_jsd - out_chk.epistemic_jsd).abs().max().item())
    max_grad_diff = 0.0
    for name, p in m_v8k.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None and name in grads_full
        max_grad_diff = max(max_grad_diff, float((p.grad - grads_full[name]).abs().max().item()))

    # (4) Transition Phase 1 -> Phase 2 (mêmes poids, phase_a/b inutilisés en P1, tous actifs P2).
    model.train()
    model.zero_grad(set_to_none=True)
    tr_p1 = model(x, targets=targets, r_rounds=1, use_polyphase=False, return_log_p_mix=False)
    assert tr_p1.loss is not None
    tr_p1.loss.backward()
    p1_phase_unused = model.phase_a.grad is None and model.phase_b.grad is None
    p1_trunk_grads_ok = all(
        p.grad is not None
        and bool(torch.isfinite(p.grad).all().item())
        and float(p.grad.abs().max().item()) > 0.0
        for name, p in model.named_parameters()
        if p.requires_grad and name not in ("phase_a", "phase_b")
    )

    state_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.zero_grad(set_to_none=True)
    tr_p2 = model(x, targets=targets, r_rounds=2, use_polyphase=True, return_log_p_mix=False)
    assert tr_p2.loss is not None
    tr_p2.loss.backward()
    same_state_keys = set(state_before.keys()) == set(model.state_dict().keys())
    p2_all_grads_ok = all(
        p.grad is not None
        and bool(torch.isfinite(p.grad).all().item())
        and float(p.grad.abs().max().item()) > 0.0
        for p in model.parameters()
        if p.requires_grad
    )

    # (5) torch._dynamo.explain : 0 graph breaks en Phase 1 et Phase 2.
    model.eval()
    xd = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
    td = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
    model.train()
    breaks_p1 = _count_dynamo_breaks(
        lambda: model(xd, targets=td, r_rounds=1, use_polyphase=False, return_log_p_mix=False)
    )
    breaks_p2 = _count_dynamo_breaks(
        lambda: model(xd, targets=td, r_rounds=2, use_polyphase=True, return_log_p_mix=False)
    )

    # (6) Monotonie VNM (answer quand p->1, a_ask quand incertain et pas cher, abstain si cher).
    vnm = VnmDecisionPolicy()
    ut_cheap = UtilityTable(u_correct=1.0, u_wrong=-2.0, u_ask=-0.1, u_abstain=-0.25)
    ut_exp = UtilityTable(u_correct=1.0, u_wrong=-2.0, u_ask=-2.0, u_abstain=-0.25)
    d_answer = vnm.decide_from_probs(("a", "b"), 0, 0.99, ut_cheap)
    d_ask = vnm.decide_from_probs(("a", "b"), 0, 0.50, ut_cheap)
    d_abstain = vnm.decide_from_probs(("a", "b"), 0, 0.50, ut_exp)
    vnm_ok = (
        d_answer.action == "answer" and d_ask.action == "a_ask" and d_abstain.action == "abstain"
    )

    n0_1 = {
        "leak_p1": leak_p1,
        "leak_p2": leak_p2,
        "leak_jsd": leak_jsd,
        "leak_adaptive": leak_ad,
        "pass": leak_p1 == 0.0 and leak_p2 == 0.0 and leak_jsd == 0.0 and leak_ad == 0.0,
    }
    n0_2 = {
        "kraft_p1": kraft_p1,
        "kraft_p2": kraft_p2,
        "pool_norm_err": pool_norm_err,
        "pass": kraft_p1 < 1e-6 and kraft_p2 < 1e-6 and pool_norm_err < 1e-5,
    }
    n0_3 = {
        "loss_diff": loss_diff,
        "jsd_diff": jsd_diff,
        "max_grad_diff": max_grad_diff,
        "pass": loss_diff < 1e-5 and jsd_diff < 1e-5 and max_grad_diff < 1e-4,
    }
    n0_4 = {
        "p1_phase_unused": p1_phase_unused,
        "p1_trunk_grads_ok": p1_trunk_grads_ok,
        "same_state_keys": same_state_keys,
        "p2_all_grads_ok": p2_all_grads_ok,
        "pass": p1_phase_unused and p1_trunk_grads_ok and same_state_keys and p2_all_grads_ok,
    }
    n0_5 = {
        "dynamo_breaks_p1": breaks_p1,
        "dynamo_breaks_p2": breaks_p2,
        "pass": breaks_p1 == 0 and breaks_p2 == 0,
    }
    n0_6 = {
        "answer_at_099": d_answer.action,
        "ask_at_050_cheap": d_ask.action,
        "abstain_at_050_expensive": d_abstain.action,
        "pass": vnm_ok,
    }

    cfg_full = AGICoreConfig()
    # Comptage exact des paramètres sans instancier inutilement 34M poids sur CPU
    emb_p = cfg_full.vocab_size * cfg_full.d_model
    d, df = cfg_full.d_model, cfg_full.d_ff
    d_head = d // cfg_full.n_heads
    blk_p = 2 * d + 2 * d_head + 4 * d * d + 3 * d * df
    n_blk = cfg_full.n_prelude + cfg_full.n_loop_blocks
    est_params = emb_p + n_blk * blk_p + (d + d * d) + (d + 2 * d * d + d) + 2 * d + d

    all_pass = bool(
        n0_1["pass"]
        and n0_2["pass"]
        and n0_3["pass"]
        and n0_4["pass"]
        and n0_5["pass"]
        and n0_6["pass"]
    )
    return {
        "experiment_id": "AGI_CORE_N0",
        "default_cfg_param_count": est_params,
        "N0_1_causality": n0_1,
        "N0_2_kraft_and_pool": n0_2,
        "N0_3_chunked_head_parity": n0_3,
        "N0_4_phase_switch_and_grads": n0_4,
        "N0_5_dynamo_graph_breaks": n0_5,
        "N0_6_vnm_monotonicity": n0_6,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "all_n0_pass": all_pass,
    }


def main() -> None:
    """Point d'entrée CLI pour la vérification N0 de `AGICore`."""
    parser = argparse.ArgumentParser(description="Vérification N0 de AGICore")
    parser.add_argument("--n0-only", action="store_true", help="Exécuter les portes N0 CPU")
    parser.parse_args()
    report = run_all_n0()
    status = "PASS" if report["all_n0_pass"] else "FAIL"
    print(f"AGI_CORE N0 {status}: {json.dumps(report)}")
    if not report["all_n0_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
