"""Modèle de langage bouclé Polyphase (Wang et al., arXiv:2612.39608) pour `oracle/`.

Architecture sobre (<= 3 équations, 2 vecteurs de phase appris `a, b in R^d`, zéro `O(D^3)`,
`Kraft = 1` exact) :
  1. Prélude (`n_prelude=2` blocs `ModernTransformerBlock`) puis boucle partagée `F` (`n_loop_blocks=2`
     blocs, porte GRU `GatedFixedPoint` ou résiduel pur, `R` tours) :
         h^{(r)} = (1 - z_r) * h^{(r-1)} + z_r * F_blocks(h^{(r-1)} + W_e norm(e))
  2. Branchement Polyphase (`K` phases équidistantes `phi_k = phi_0 + 2*pi*k/K`, `phi_0 ~ U[0, 2*pi)`
     en entraînement et `phi_0 = 0` en évaluation) :
         d(phi_k) = rms(h^{(R)}) * (a cos(phi_k) + b sin(phi_k))
         h_k = F(h^{(R)} + d(phi_k), e)    [1 tour parallèle batché sur K]
  3. Coda (`n_coda=2` blocs) + tête liée (`V=256`), mélange normalisé exact en fp32 :
         p(y | x) = (1 / K) sum_k p(y | h_k, x),    L = -log((1 / K) sum_k p(y | h_k, x))
     et incertitude épistémique JSD sans surcoût :
         JSD = H(p_mix) - (1 / K) sum_k H(p_k).

Exécution des vérifications N0 :
    uv run --project oracle python -u oracle/polyphase_loop.py --n0-only
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle.acol_fast_prose import BYTE_VOCAB
from oracle.bench_prose_duel_gpu import ModernTransformerBlock, _rope_cache


@dataclass(frozen=True)
class PolyphaseConfig:
    """Hyperparamètres du modèle bouclé Polyphase avec validation stricte aux bornes."""

    vocab_size: int = BYTE_VOCAB
    d_model: int = 192
    n_heads: int = 6
    d_ff: int = 736
    n_prelude: int = 2
    n_loop_blocks: int = 2
    n_coda: int = 2
    r_rounds: int = 3
    n_phases: int = 4
    use_polyphase: bool = True
    use_gated_loop: bool = True
    gate_bias_init: float = -0.75
    phase_init_std: float = 0.05
    stop_tol: float = 1e-2
    max_eval_rounds: int = 12
    eps: float = 1e-6
    chunk_head_tokens: int = 1024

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
        if self.n_coda < 0:
            raise ValueError(f"n_coda doit être >= 0, reçu {self.n_coda}")
        if self.r_rounds < 1:
            raise ValueError(f"r_rounds doit être >= 1, reçu {self.r_rounds}")
        if self.n_phases < 1:
            raise ValueError(f"n_phases doit être >= 1, reçu {self.n_phases}")
        if self.phase_init_std < 0.0:
            raise ValueError(f"phase_init_std doit être >= 0.0, reçu {self.phase_init_std}")
        if self.stop_tol <= 0.0 or self.eps <= 0.0:
            raise ValueError("stop_tol et eps doivent être > 0.0")
        if self.max_eval_rounds < 1:
            raise ValueError(f"max_eval_rounds doit être >= 1, reçu {self.max_eval_rounds}")
        if self.chunk_head_tokens < 0:
            raise ValueError(f"chunk_head_tokens doit être >= 0, reçu {self.chunk_head_tokens}")


@dataclass(frozen=True)
class PolyphaseOutput:
    """Sortie structurée d'une passe de `PolyphaseLoopedLM`."""

    log_p_mix: Tensor | None
    loss: Tensor | None
    epistemic_jsd: Tensor | None
    branch_log_probs: Tensor | None
    rounds_executed: int
    rel_residual: Tensor
    avg_rounds_per_token: float = 0.0
    per_token_rounds: Tensor | None = None


def _relative_residual(h_next: Tensor, h_prev: Tensor, eps: float = 1e-6) -> Tensor:
    """Calcule le résidu relatif `||h_next - h_prev||_2 / (||h_prev||_2 + eps)`."""
    delta = torch.linalg.vector_norm(h_next - h_prev, dim=-1)
    base = torch.linalg.vector_norm(h_prev, dim=-1)
    res: Tensor = delta / (base + eps)
    return res


def _entropy_from_log_probs(log_p: Tensor) -> Tensor:
    """Calcule l'entropie de Shannon `-sum(p * log_p)` en fp32 sans `0 * -inf`."""
    p = log_p.exp()
    terms = torch.where(p > 0.0, p * log_p, torch.zeros_like(p))
    return -terms.sum(dim=-1)


def compute_mixture_and_jsd(
    branch_log_probs: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Calcule `log_p_mix`, `jsd_clamped` et `jsd_raw` exacts en fp32 depuis `[K, B, T, V]`."""
    k_count = branch_log_probs.shape[0]
    log_p_f = branch_log_probs.float()
    log_p_mix = torch.logsumexp(log_p_f, dim=0) - math.log(float(k_count))
    h_mix = _entropy_from_log_probs(log_p_mix)
    h_branches = _entropy_from_log_probs(log_p_f).mean(dim=0)
    jsd_raw = h_mix - h_branches
    return log_p_mix, jsd_raw.clamp_min(0.0), jsd_raw


def _polyphase_chunk_nll_only(h_chunk: Tensor, weight: Tensor, targets_chunk: Tensor) -> Tensor:
    """Calcule la somme exacte de NLL du mélange fp32 sur un bloc `[K, M, D]`."""
    log_k = math.log(float(h_chunk.shape[0]))
    logits_c = F.linear(h_chunk, weight)
    log_p_k = F.log_softmax(logits_c.float(), dim=-1)
    log_p_mix = torch.logsumexp(log_p_k, dim=0) - log_k
    return F.nll_loss(log_p_mix, targets_chunk, reduction="sum")


def _polyphase_chunk_nll_and_jsd(
    h_chunk: Tensor, weight: Tensor, targets_chunk: Tensor
) -> tuple[Tensor, Tensor]:
    """Calcule la somme exacte de NLL et la JSD épistémique fp32 sur un bloc `[K, M, D]`."""
    log_k = math.log(float(h_chunk.shape[0]))
    logits_c = F.linear(h_chunk, weight)
    log_p_k = F.log_softmax(logits_c.float(), dim=-1)
    log_p_mix = torch.logsumexp(log_p_k, dim=0) - log_k
    nll_sum = F.nll_loss(log_p_mix, targets_chunk, reduction="sum")
    h_mix = _entropy_from_log_probs(log_p_mix)
    h_branches = _entropy_from_log_probs(log_p_k).mean(dim=0)
    jsd_c = (h_mix - h_branches).clamp_min(0.0)
    return nll_sum, jsd_c


def _chunked_polyphase_loss_and_jsd(
    h_normed: Tensor,
    weight: Tensor,
    targets: Tensor,
    *,
    chunk_tokens: int,
    compute_jsd: bool,
    use_checkpoint: bool,
) -> tuple[Tensor, Tensor | None]:
    """Calcule la NLL moyenne et la JSD exactes par blocs sans matérialiser `[K, B, T, V]`."""
    k_cnt, bsz, seq_len, d_model = h_normed.shape
    n_tok = bsz * seq_len
    h_flat = h_normed.reshape(k_cnt, n_tok, d_model)
    t_flat = targets.reshape(n_tok)

    nll_total = h_flat.new_zeros((), dtype=torch.float32)
    jsd_chunks: list[Tensor] = []

    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        h_c = h_flat[:, start:end, :]
        t_c = t_flat[start:end]
        if compute_jsd:
            if use_checkpoint:
                ckpt_pair = checkpoint(
                    _polyphase_chunk_nll_and_jsd, h_c, weight, t_c, use_reentrant=False
                )
                assert isinstance(ckpt_pair, tuple) and len(ckpt_pair) == 2
                nll_c, jsd_c = ckpt_pair[0], ckpt_pair[1]
            else:
                nll_c, jsd_c = _polyphase_chunk_nll_and_jsd(h_c, weight, t_c)
            jsd_chunks.append(jsd_c)
        else:
            if use_checkpoint:
                ckpt_nll = checkpoint(
                    _polyphase_chunk_nll_only, h_c, weight, t_c, use_reentrant=False
                )
                assert isinstance(ckpt_nll, Tensor)
                nll_c = ckpt_nll
            else:
                nll_c = _polyphase_chunk_nll_only(h_c, weight, t_c)
        nll_total = nll_total + nll_c

    loss = nll_total / float(n_tok)
    jsd_out: Tensor | None = (
        torch.cat(jsd_chunks, dim=0).view(bsz, seq_len) if compute_jsd else None
    )
    return loss, jsd_out


class PolyphaseLoopedLM(nn.Module):
    """Modèle de langage bouclé avec branchement Polyphase et porte `GatedFixedPoint`."""

    def __init__(self, cfg: PolyphaseConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.d_head = cfg.d_model // cfg.n_heads

        total_rounds = cfg.r_rounds + (1 if cfg.use_polyphase else 0)
        eff_layers = cfg.n_prelude + total_rounds * cfg.n_loop_blocks + cfg.n_coda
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
        self.coda = nn.ModuleList(
            [
                ModernTransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, eff_layers)
                for _ in range(cfg.n_coda)
            ]
        )

        self.anchor_norm = nn.RMSNorm(cfg.d_model)
        self.anchor_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        with torch.no_grad():
            self.anchor_proj.weight.mul_(1.0 / math.sqrt(float(max(1, total_rounds))))

        if cfg.use_gated_loop:
            self.gate_norm: nn.RMSNorm | None = nn.RMSNorm(cfg.d_model)
            self.gate_proj: nn.Linear | None = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=True)
            nn.init.constant_(self.gate_proj.bias, cfg.gate_bias_init)
        else:
            self.gate_norm = None
            self.gate_proj = None

        if cfg.use_polyphase:
            self.phase_a: nn.Parameter | None = nn.Parameter(
                torch.randn(cfg.d_model) * cfg.phase_init_std
            )
            self.phase_b: nn.Parameter | None = nn.Parameter(
                torch.randn(cfg.d_model) * cfg.phase_init_std
            )
        else:
            self.phase_a = None
            self.phase_b = None

        self.norm_f = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.emb.weight

        cos_init, sin_init = _rope_cache(2048, self.d_head, self.emb.weight.device)
        self.register_buffer("_rope_cos", cos_init, persistent=False)
        self.register_buffer("_rope_sin", sin_init, persistent=False)

    def _get_rope(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[Tensor, Tensor]:
        """Retourne `(cos, sin)` précalculés pour `(seq_len, device, dtype)` sans recalcul par pas."""
        cos_buf = self.get_buffer("_rope_cos")
        sin_buf = self.get_buffer("_rope_sin")
        if (
            cos_buf.ndim != 4
            or cos_buf.shape[2] < seq_len
            or cos_buf.device != device
            or cos_buf.dtype != dtype
        ):
            cur_len = cos_buf.shape[2] if cos_buf.ndim == 4 else 0
            new_len = max(seq_len, cur_len * 2, 2048)
            with torch.no_grad():
                cos_new, sin_new = _rope_cache(new_len, self.d_head, device)
                cos_buf = cos_new.to(dtype=dtype)
                sin_buf = sin_new.to(dtype=dtype)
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
        """Exécute un tour de la boucle partagée `F(h, e)` (gâtée GRU ou résiduelle)."""
        cand: Tensor = h + self.anchor_proj(anchor_normed)
        for blk in self.loop_blocks:
            assert isinstance(blk, ModernTransformerBlock)
            cand = blk(cand, cos, sin)
        if self.cfg.use_gated_loop:
            assert self.gate_norm is not None and self.gate_proj is not None
            z = torch.sigmoid(self.gate_proj(torch.cat((self.gate_norm(h), anchor_normed), dim=-1)))
            res: Tensor = (1.0 - z) * h + z * cand
            return res
        cand_out: Tensor = cand
        return cand_out

    def _resolve_phi0(self, bsz: int, device: torch.device, phi_0: float | Tensor | None) -> Tensor:
        """Résout `phi_0` de forme `[B]` (aléatoire par séquence en train, `0` en éval)."""
        if isinstance(phi_0, Tensor):
            t = phi_0.to(device=device, dtype=torch.float32)
            if t.ndim == 0:
                return t.expand(bsz)
            return t.reshape(bsz)
        if phi_0 is not None:
            return torch.full((bsz,), float(phi_0), device=device, dtype=torch.float32)
        if self.training:
            return torch.rand((bsz,), device=device, dtype=torch.float32) * (2.0 * math.pi)
        return torch.zeros((bsz,), device=device, dtype=torch.float32)

    def forward(
        self,
        x: Tensor,
        *,
        targets: Tensor | None = None,
        r_rounds: int | None = None,
        adaptive: bool = False,
        phi_0: float | Tensor | None = None,
        compute_jsd: bool = True,
        return_branches: bool = False,
        return_log_p_mix: bool = True,
    ) -> PolyphaseOutput:
        """Passe avant complète et calcul exact de la NLL du mélange en fp32 (`Kraft = 1`)."""
        bsz, seq_len = x.shape
        e = self.emb(x)
        cos, sin = self._get_rope(seq_len, x.device, e.dtype)

        h = e
        for blk in self.prelude:
            assert isinstance(blk, ModernTransformerBlock)
            h = blk(h, cos, sin)

        anchor_normed = self.anchor_norm(e)
        rel_res = h.new_zeros((bsz, seq_len), dtype=torch.float32)
        rounds_executed = 0
        per_token_rounds: Tensor | None = None

        if adaptive:
            if self.training:
                raise ValueError("adaptive=True est réservé à l'évaluation")
            max_r = self.cfg.max_eval_rounds if r_rounds is None else r_rounds
            if max_r < 1:
                raise ValueError(f"r_rounds doit être >= 1, reçu {max_r}")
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
            n_r = self.cfg.r_rounds if r_rounds is None else r_rounds
            if n_r < 1:
                raise ValueError(f"r_rounds doit être >= 1, reçu {n_r}")
            for _ in range(n_r):
                h_prev = h
                h = self._step_loop(h, anchor_normed, cos, sin)
                rounds_executed += 1
            rel_res = _relative_residual(h.float(), h_prev.float(), eps=self.cfg.eps)
            avg_rounds_tok = float(rounds_executed)

        if not self.cfg.use_polyphase:
            h_out = h
            for blk in self.coda:
                assert isinstance(blk, ModernTransformerBlock)
                h_out = blk(h_out, cos, sin)
            h_normed = self.norm_f(h_out)
            use_chunked = (
                targets is not None
                and (not return_log_p_mix)
                and self.cfg.chunk_head_tokens > 0
                and (not return_branches)
            )
            if use_chunked:
                assert targets is not None
                use_ckpt = (
                    self.training
                    and torch.is_grad_enabled()
                    and (h_normed.requires_grad or self.head.weight.requires_grad)
                )
                loss, _ = _chunked_polyphase_loss_and_jsd(
                    h_normed.unsqueeze(0),
                    self.head.weight,
                    targets,
                    chunk_tokens=self.cfg.chunk_head_tokens,
                    compute_jsd=False,
                    use_checkpoint=use_ckpt,
                )
                jsd = torch.zeros((bsz, seq_len), device=x.device, dtype=torch.float32)
                return PolyphaseOutput(
                    log_p_mix=None,
                    loss=loss,
                    epistemic_jsd=jsd if compute_jsd else None,
                    branch_log_probs=None,
                    rounds_executed=rounds_executed,
                    rel_residual=rel_res,
                    avg_rounds_per_token=avg_rounds_tok,
                    per_token_rounds=per_token_rounds,
                )
            logits = self.head(h_normed)
            log_p_mix = F.log_softmax(logits.float(), dim=-1)
            loss_base_full: Tensor | None = (
                F.nll_loss(
                    log_p_mix.reshape(-1, self.vocab_size),
                    targets.reshape(-1),
                    reduction="mean",
                )
                if targets is not None
                else None
            )
            jsd = torch.zeros((bsz, seq_len), device=x.device, dtype=torch.float32)
            return PolyphaseOutput(
                log_p_mix=log_p_mix if return_log_p_mix else None,
                loss=loss_base_full,
                epistemic_jsd=jsd if compute_jsd else None,
                branch_log_probs=log_p_mix.unsqueeze(0) if return_branches else None,
                rounds_executed=rounds_executed,
                rel_residual=rel_res,
                avg_rounds_per_token=avg_rounds_tok,
                per_token_rounds=per_token_rounds,
            )

        assert self.phase_a is not None and self.phase_b is not None
        k_cnt = self.cfg.n_phases
        phi0_t = self._resolve_phi0(bsz, x.device, phi_0)
        k_idx = torch.arange(k_cnt, device=x.device, dtype=torch.float32).unsqueeze(1)
        phases = phi0_t.unsqueeze(0) + (2.0 * math.pi / float(k_cnt)) * k_idx  # [K, B]

        rms_h = torch.sqrt(h.float().pow(2).mean(dim=-1, keepdim=True) + self.cfg.eps).to(h.dtype)
        a_vec = self.phase_a.to(h.dtype).view(1, 1, 1, -1)
        b_vec = self.phase_b.to(h.dtype).view(1, 1, 1, -1)
        cos_p = phases.cos().to(h.dtype).view(k_cnt, bsz, 1, 1)
        sin_p = phases.sin().to(h.dtype).view(k_cnt, bsz, 1, 1)
        delta = rms_h.unsqueeze(0) * (a_vec * cos_p + b_vec * sin_p)

        h_pert = (h.unsqueeze(0) + delta).reshape(k_cnt * bsz, seq_len, self.cfg.d_model)
        anchor_rep = (
            anchor_normed.unsqueeze(0)
            .expand(k_cnt, -1, -1, -1)
            .reshape(k_cnt * bsz, seq_len, self.cfg.d_model)
        )
        h_branch = self._step_loop(h_pert, anchor_rep, cos, sin)
        for blk in self.coda:
            assert isinstance(blk, ModernTransformerBlock)
            h_branch = blk(h_branch, cos, sin)

        h_normed = self.norm_f(h_branch).view(k_cnt, bsz, seq_len, self.cfg.d_model)
        use_chunked_poly = (
            targets is not None
            and (not return_log_p_mix)
            and self.cfg.chunk_head_tokens > 0
            and (not return_branches)
        )
        if use_chunked_poly:
            assert targets is not None
            use_ckpt = (
                self.training
                and torch.is_grad_enabled()
                and (h_normed.requires_grad or self.head.weight.requires_grad)
            )
            loss, jsd_out = _chunked_polyphase_loss_and_jsd(
                h_normed,
                self.head.weight,
                targets,
                chunk_tokens=self.cfg.chunk_head_tokens,
                compute_jsd=compute_jsd,
                use_checkpoint=use_ckpt,
            )
            return PolyphaseOutput(
                log_p_mix=None,
                loss=loss,
                epistemic_jsd=jsd_out,
                branch_log_probs=None,
                rounds_executed=rounds_executed,
                rel_residual=rel_res,
                avg_rounds_per_token=avg_rounds_tok,
                per_token_rounds=per_token_rounds,
            )

        logits_k = self.head(h_normed)
        branch_log_probs = F.log_softmax(logits_k.float(), dim=-1)

        jsd_out_full: Tensor | None
        if compute_jsd:
            log_p_mix, jsd_out_full, _ = compute_mixture_and_jsd(branch_log_probs)
        else:
            log_p_mix = torch.logsumexp(branch_log_probs, dim=0) - math.log(float(k_cnt))
            jsd_out_full = None

        loss_full: Tensor | None = (
            F.nll_loss(
                log_p_mix.reshape(-1, self.vocab_size),
                targets.reshape(-1),
                reduction="mean",
            )
            if targets is not None
            else None
        )
        return PolyphaseOutput(
            log_p_mix=log_p_mix if return_log_p_mix else None,
            loss=loss_full,
            epistemic_jsd=jsd_out_full,
            branch_log_probs=branch_log_probs if return_branches else None,
            rounds_executed=rounds_executed,
            rel_residual=rel_res,
            avg_rounds_per_token=avg_rounds_tok,
            per_token_rounds=per_token_rounds,
        )


def run_all_n0() -> dict[str, object]:
    """Vérifie les 5 portes mathématiques N0 CPU (< 10 s) pour `PolyphaseLoopedLM`."""
    t0 = time.perf_counter()
    torch.manual_seed(42)
    cfg = PolyphaseConfig(
        d_model=64,
        n_heads=2,
        d_ff=128,
        r_rounds=2,
        n_phases=4,
        use_polyphase=True,
        use_gated_loop=True,
    )
    model = PolyphaseLoopedLM(cfg)
    model.eval()

    x = torch.randint(0, BYTE_VOCAB, (2, 24), dtype=torch.long)
    targets = torch.randint(0, BYTE_VOCAB, (2, 24), dtype=torch.long)
    x_pert = x.clone()
    x_pert[:, 12:] = (x_pert[:, 12:] + 19) % BYTE_VOCAB

    with torch.no_grad():
        out_a = model(x, targets=targets, phi_0=0.0, return_branches=True)
        out_b = model(x_pert, targets=targets, phi_0=0.0, return_branches=True)
        assert out_a.log_p_mix is not None and out_b.log_p_mix is not None

        # (a) Causalité stricte : 0.0 fuite future sur log_p_mix et epistemic_jsd.
        causal_leak = float((out_a.log_p_mix[:, :12] - out_b.log_p_mix[:, :12]).abs().max().item())
        assert out_a.epistemic_jsd is not None and out_b.epistemic_jsd is not None
        causal_jsd_leak = float(
            (out_a.epistemic_jsd[:, :12] - out_b.epistemic_jsd[:, :12]).abs().max().item()
        )

        # (b) Kraft = 1 exact (< 1e-6).
        p_mix = out_a.log_p_mix.exp()
        kraft_err = float((p_mix.sum(dim=-1) - 1.0).abs().max().item())

        # (c) Écart de Jensen strict : mixture_nll <= mean_branch_ce (strict quand branches diffèrent).
        assert out_a.loss is not None and out_a.branch_log_probs is not None
        mixture_nll = float(out_a.loss.item())
        branch_ce_mean = float(
            (
                -out_a.branch_log_probs.gather(
                    -1,
                    targets.unsqueeze(0).unsqueeze(-1).expand(cfg.n_phases, -1, -1, -1),
                ).squeeze(-1)
            )
            .mean()
            .item()
        )
        jensen_gap = branch_ce_mean - mixture_nll

        # (d) JSD épistémique >= 0 fini (brut et clampé).
        _, _, jsd_raw = compute_mixture_and_jsd(out_a.branch_log_probs)
        jsd_min_raw = float(jsd_raw.min().item())
        jsd_mean = float(out_a.epistemic_jsd.mean().item())
        jsd_finite = bool(torch.isfinite(out_a.epistemic_jsd).all().item())

        # (e1) Équivariance de phase : décalage phi_0 -> phi_0 + 2*pi/K et rotation (a, b).
        shift = 2.0 * math.pi / float(cfg.n_phases)
        out_shift = model(x, phi_0=shift, return_branches=True)
        assert out_shift.log_p_mix is not None
        shift_inv_err = float((out_a.log_p_mix - out_shift.log_p_mix).abs().max().item())

        theta = 0.73
        assert model.phase_a is not None and model.phase_b is not None
        old_a = model.phase_a.data.clone()
        old_b = model.phase_b.data.clone()
        out_theta = model(x, phi_0=theta)
        model.phase_a.data.copy_(old_a * math.cos(theta) + old_b * math.sin(theta))
        model.phase_b.data.copy_(-old_a * math.sin(theta) + old_b * math.cos(theta))
        out_rot = model(x, phi_0=0.0)
        assert out_theta.log_p_mix is not None and out_rot.log_p_mix is not None
        rot_equiv_err = float((out_theta.log_p_mix - out_rot.log_p_mix).abs().max().item())
        model.phase_a.data.copy_(old_a)
        model.phase_b.data.copy_(old_b)

    # (e2) Gradients non nuls et finis sur a, b et tous les poids en entraînement.
    model.train()
    model.zero_grad(set_to_none=True)
    out_tr = model(x, targets=targets)
    assert out_tr.loss is not None
    out_tr.loss.backward()
    grad_a_norm = float(model.phase_a.grad.norm().item()) if model.phase_a.grad is not None else 0.0
    grad_b_norm = float(model.phase_b.grad.norm().item()) if model.phase_b.grad is not None else 0.0
    all_grads_ok = all(
        p.grad is not None
        and bool(torch.isfinite(p.grad).all().item())
        and float(p.grad.abs().max().item()) > 0.0
        for p in model.parameters()
        if p.requires_grad
    )

    # (f) Parité exacte L2 chunked head vs full à V=8192 (perte, JSD et tous les gradients).
    cfg_v8k = PolyphaseConfig(
        vocab_size=8192,
        d_model=32,
        n_heads=2,
        d_ff=64,
        n_prelude=1,
        n_loop_blocks=1,
        n_coda=1,
        r_rounds=1,
        n_phases=4,
        use_polyphase=True,
        use_gated_loop=True,
        chunk_head_tokens=5,
    )
    m_v8k = PolyphaseLoopedLM(cfg_v8k)
    m_v8k.train()
    x_v8k = torch.randint(0, 8192, (2, 8), dtype=torch.long)
    t_v8k = torch.randint(0, 8192, (2, 8), dtype=torch.long)

    m_v8k.zero_grad(set_to_none=True)
    out_full_v8k = m_v8k(x_v8k, targets=t_v8k, phi_0=0.25, compute_jsd=True, return_log_p_mix=True)
    assert out_full_v8k.loss is not None and out_full_v8k.epistemic_jsd is not None
    out_full_v8k.loss.backward()
    grads_full_v8k = {
        name: p.grad.detach().clone()
        for name, p in m_v8k.named_parameters()
        if p.requires_grad and p.grad is not None
    }

    m_v8k.zero_grad(set_to_none=True)
    out_chk_v8k = m_v8k(x_v8k, targets=t_v8k, phi_0=0.25, compute_jsd=True, return_log_p_mix=False)
    assert out_chk_v8k.loss is not None and out_chk_v8k.epistemic_jsd is not None
    assert out_chk_v8k.log_p_mix is None
    out_chk_v8k.loss.backward()

    loss_diff_v8k = float((out_full_v8k.loss - out_chk_v8k.loss).abs().item())
    jsd_diff_v8k = float(
        (out_full_v8k.epistemic_jsd - out_chk_v8k.epistemic_jsd).abs().max().item()
    )
    max_grad_diff_v8k = 0.0
    for name, p in m_v8k.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None and name in grads_full_v8k
        diff = float((p.grad - grads_full_v8k[name]).abs().max().item())
        max_grad_diff_v8k = max(max_grad_diff_v8k, diff)

    n0_a = {
        "causal_leak": causal_leak,
        "causal_jsd_leak": causal_jsd_leak,
        "pass": causal_leak == 0.0 and causal_jsd_leak == 0.0,
    }
    n0_b = {"kraft_err": kraft_err, "pass": kraft_err < 1e-6}
    n0_c = {
        "mixture_nll": round(mixture_nll, 6),
        "mean_branch_ce": round(branch_ce_mean, 6),
        "jensen_gap": jensen_gap,
        "pass": jensen_gap > 1e-6,
    }
    n0_d = {
        "jsd_min_raw": jsd_min_raw,
        "jsd_mean": jsd_mean,
        "jsd_finite": jsd_finite,
        "pass": jsd_finite and jsd_min_raw >= -1e-6 and jsd_mean > 0.0,
    }
    n0_e = {
        "shift_inv_err": shift_inv_err,
        "rot_equiv_err": rot_equiv_err,
        "grad_a_norm": grad_a_norm,
        "grad_b_norm": grad_b_norm,
        "all_grads_nonzero_finite": all_grads_ok,
        "pass": (
            shift_inv_err < 1e-5
            and rot_equiv_err < 1e-5
            and grad_a_norm > 0.0
            and grad_b_norm > 0.0
            and all_grads_ok
        ),
    }
    n0_f = {
        "vocab_size": 8192,
        "chunk_head_tokens": 5,
        "loss_diff": loss_diff_v8k,
        "jsd_diff": jsd_diff_v8k,
        "max_grad_diff": max_grad_diff_v8k,
        "pass": loss_diff_v8k < 1e-5 and jsd_diff_v8k < 1e-5 and max_grad_diff_v8k < 1e-4,
    }
    all_pass = bool(
        n0_a["pass"]
        and n0_b["pass"]
        and n0_c["pass"]
        and n0_d["pass"]
        and n0_e["pass"]
        and n0_f["pass"]
    )
    return {
        "experiment_id": "POLYPHASE_LOOP_N0",
        "N0_a_causality": n0_a,
        "N0_b_kraft": n0_b,
        "N0_c_jensen_gap": n0_c,
        "N0_d_epistemic_jsd": n0_d,
        "N0_e_phase_equivariance_and_grads": n0_e,
        "N0_f_chunked_head_parity": n0_f,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "all_n0_pass": all_pass,
    }


def main() -> None:
    """Point d'entrée CLI pour la vérification N0 de `PolyphaseLoopedLM`."""
    parser = argparse.ArgumentParser(description="Vérification N0 de PolyphaseLoopedLM")
    parser.add_argument("--n0-only", action="store_true", help="Exécuter les portes N0 CPU")
    parser.parse_args()
    report = run_all_n0()
    status = "PASS" if report["all_n0_pass"] else "FAIL"
    print(f"POLYPHASE_LOOP N0 {status}: {json.dumps(report)}")
    if not report["all_n0_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
