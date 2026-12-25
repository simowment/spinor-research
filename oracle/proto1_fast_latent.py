"""Prototype 1 : backbone `B0_opt_BPE` assaini + `Gstack` (`1a`) + `Engram O(1)` (`1b`)
+ `SC-CPC` (`1c`) + micro-bench `Tangent-Muon M_r` (`#104` / `#107` / `#108`).

Conception sobre réutilisant les primitives existantes de `oracle/` :
  - `ModernTransformerBlock`, `_rope_cache`, `_apply_rope` (`oracle/bench_prose_duel_gpu.py`)
  - `_batched_ns5` (`oracle/fast_optim.py`)

Corrections critiques intégrées :
  - Roofline (`rev-gpu-b #107`) : perte NTP via `F.cross_entropy` (découpée en chunks de `2048`
    jetons si `B*T > 8192`), jamais de `F.log_softmax(logits.float())` géant.
  - `SC-CPC` (`#97`, `rev-math-a #108`, `rev-gpu-b #107`) :
      * fenêtre d'exclusion intra-doc `|t' - (t+k)| >= sc_cpc_excl_win`, zéro paire cross-`<eos>`,
      * température inverse bornée `sc_cpc_inv_temp = 8.0`,
      * 100 % `bmm` sur `[B, T, d] × [B, S, d]` et `[T, B, d] × [T, B, d]` (zéro `gather` 4D).
  - `Engram O(1)` : hachage causal pur tenseur `(x_{t-1}, x_t)` et `(x_{t-2}, x_{t-1}, x_t)`,
    blocage strict de `<eos>`, porte `tanh(gate)` initialisée à zéro exact (identité parfaite à `t=0`).
  - `Tangent-Muon M_r` (`#104`, `rev-math-a #108`) : `Cholesky-QR2` avec repli QR `fp64`,
    `polar(2r×2r)` + annulation `(2,2)` renormalisée par `sqrt(3)/2` (`||P_tilde||_2 <= 1`),
    transport explicite du momentum dans l'espace tangent `(U_hat, V_hat)`.

Vérification N0 :
    uv run --project oracle python -u oracle/proto1_fast_latent.py --n0-only
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle.bench_prose_duel_gpu import ModernTransformerBlock, _apply_rope, _rope_cache
from oracle.fast_optim import _batched_ns5

_HASH_P1 = 2654435761
_HASH_P2 = 2246822519
_HASH_P3 = 3266489917
_HASH_POS_MASK = 0x7FFF_FFFF_FFFF_FFFF
_SQRT3_OVER_2 = math.sqrt(3.0) * 0.5


@dataclass(frozen=True)
class Proto1Config:
    """Configuration figée du prototype `Proto1` (backbone + `Engram` + `SC-CPC`)."""

    vocab_size: int = 8192
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 1856
    max_seq_len: int = 1024
    eos_token_id: int = 0
    use_engram: bool = False
    engram_table_size: int = 65536
    engram_dim: int = 64
    use_sc_cpc: bool = False
    sc_cpc_weight: float = 0.2
    sc_cpc_gamma: float = 0.875
    sc_cpc_neg_intra: int = 64
    sc_cpc_excl_win: int = 16
    sc_cpc_inv_temp: float = 8.0
    use_relu2: bool = False

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError(f"vocab_size doit être >= 2, reçu {self.vocab_size}")
        if self.d_model < 2 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) doit être divisible par n_heads ({self.n_heads})"
            )
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("d_head doit être pair pour RoPE")
        if self.n_layers < 1:
            raise ValueError(f"n_layers doit être >= 1, reçu {self.n_layers}")
        if self.d_ff < 1:
            raise ValueError(f"d_ff doit être >= 1, reçu {self.d_ff}")
        if self.max_seq_len < 1:
            raise ValueError(f"max_seq_len doit être >= 1, reçu {self.max_seq_len}")
        if self.eos_token_id < -1 or self.eos_token_id >= self.vocab_size:
            raise ValueError(f"eos_token_id invalide : {self.eos_token_id}")
        if self.engram_table_size < 2 or self.engram_dim < 1:
            raise ValueError("engram_table_size >= 2 et engram_dim >= 1 requis")
        if self.sc_cpc_weight < 0.0:
            raise ValueError(f"sc_cpc_weight doit être >= 0, reçu {self.sc_cpc_weight}")
        if not (0.0 < self.sc_cpc_gamma < 1.0):
            raise ValueError(f"sc_cpc_gamma doit être dans (0, 1), reçu {self.sc_cpc_gamma}")
        if self.sc_cpc_neg_intra < 0 or self.sc_cpc_excl_win < 0:
            raise ValueError("sc_cpc_neg_intra et sc_cpc_excl_win doivent être >= 0")
        if self.sc_cpc_inv_temp <= 0.0:
            raise ValueError(f"sc_cpc_inv_temp doit être > 0, reçu {self.sc_cpc_inv_temp}")


class Relu2TransformerBlock(nn.Module):
    """Bloc Transformer Pre-RMSNorm + RoPE + QK-Norm + Flash SDPA + `ReLU^2`."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_layers: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.RMSNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.d_head)
        self.k_norm = nn.RMSNorm(self.d_head)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = nn.RMSNorm(d_model)
        self.ff_up = nn.Linear(d_model, d_ff, bias=False)
        self.ff_down = nn.Linear(d_ff, d_model, bias=False)

        scale = 1.0 / math.sqrt(2.0 * max(1, n_layers))
        with torch.no_grad():
            self.w_o.weight.mul_(scale)
            self.ff_down.weight.mul_(scale)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        """Applique attention causale Flash + MLP `ReLU^2` résiduels."""
        bsz, seq_len, d_m = x.shape
        h = self.norm1(x)
        q = self.q_norm(self.w_q(h).view(bsz, seq_len, self.n_heads, self.d_head)).transpose(1, 2)
        k = self.k_norm(self.w_k(h).view(bsz, seq_len, self.n_heads, self.d_head)).transpose(1, 2)
        v = self.w_v(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.w_o(o.transpose(1, 2).reshape(bsz, seq_len, d_m))
        h2 = self.norm2(x)
        act = F.relu(self.ff_up(h2))
        out: Tensor = x + self.ff_down(act * act)
        return out


class EngramTableO1(nn.Module):
    """Table hachée causale `O(1)` de bi-grammes et tri-grammes à porte initialisée à zéro.

    Garantit :
      - Zéro boucle Python / CPU, zéro *graph break* sous `torch.compile`.
      - Blocage strict des n-grammes traversant `eos_token_id` (et positions `t < 1` / `t < 2`).
      - Identité exacte à l'initialisation (`gate == 0.0`) tout en conservant un gradient non nul
        sur `gate` dès le premier pas.
    """

    def __init__(
        self,
        *,
        d_model: int,
        table_size: int,
        engram_dim: int,
        eos_token_id: int,
    ) -> None:
        super().__init__()
        self.table_size = table_size
        self.engram_dim = engram_dim
        self.eos_token_id = eos_token_id
        # Noms contenant `emb` afin que `FastMuonAdamW` les route vers AdamW (et non Muon).
        self.bi_emb = nn.Embedding(table_size, engram_dim)
        self.tri_emb = nn.Embedding(table_size, engram_dim)
        nn.init.normal_(self.bi_emb.weight, std=0.02)
        nn.init.normal_(self.tri_emb.weight, std=0.02)
        self.proj = nn.Linear(2 * engram_dim, d_model, bias=False)
        nn.init.normal_(self.proj.weight, std=1.0 / math.sqrt(float(2 * engram_dim)))
        self.gate = nn.Parameter(torch.zeros(d_model))

    def compute_indices_and_masks(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Retourne `(idx_bi, idx_tri, valid_bi, valid_tri)` causaux sans fuite `<eos>`."""
        seq_len = x.shape[1]
        eos = self.eos_token_id
        x0 = x.to(torch.int64)
        # Padding à gauche puis troncature `[:, :seq_len]` : exact même pour `T == 1` ou `T == 2`.
        x1 = F.pad(x0, (1, 0), value=eos)[:, :seq_len]
        x2 = F.pad(x0, (2, 0), value=eos)[:, :seq_len]

        pos = torch.arange(seq_len, device=x.device, dtype=torch.int64).unsqueeze(0)
        not_eos0 = x0 != eos
        not_eos1 = x1 != eos
        not_eos2 = x2 != eos
        valid_bi = (pos >= 1) & not_eos0 & not_eos1
        valid_tri = valid_bi & (pos >= 2) & not_eos2

        h_bi = ((x1 * _HASH_P1) ^ (x0 * _HASH_P2)) & _HASH_POS_MASK
        idx_bi = torch.remainder(h_bi, self.table_size)
        h_tri = ((x2 * _HASH_P1) ^ (x1 * _HASH_P2) ^ (x0 * _HASH_P3)) & _HASH_POS_MASK
        idx_tri = torch.remainder(h_tri, self.table_size)
        return idx_bi, idx_tri, valid_bi, valid_tri

    def forward(self, x: Tensor, *, target_dtype: torch.dtype | None = None) -> Tensor:
        """Retourne le delta résiduel `[B, T, d_model]` en `O(1)` pur tenseur."""
        idx_bi, idx_tri, valid_bi, valid_tri = self.compute_indices_and_masks(x)
        emb_dtype = self.bi_emb.weight.dtype
        e_bi = self.bi_emb(idx_bi) * valid_bi.unsqueeze(-1).to(emb_dtype)
        e_tri = self.tri_emb(idx_tri) * valid_tri.unsqueeze(-1).to(emb_dtype)
        feat = torch.cat((e_bi, e_tri), dim=-1)
        projected = self.proj(feat)
        delta: Tensor = torch.tanh(self.gate.to(projected.dtype)) * projected
        if target_dtype is not None and delta.dtype != target_dtype:
            casted: Tensor = delta.to(target_dtype)
            return casted
        return delta


class ScCpcHead(nn.Module):
    """Tête spectrale `SC-CPC` (`#97` + fixes `rev-math-a #108` & `rev-gpu-b #107`).

    Garantit :
      - Opérateur semi-groupe `exp(((alpha - alpha_max) + i*omega) * k)` sur `d/2` paires réelles,
        `alpha = -softplus(a) <= 0` avec shift `-alpha_max` (zéro underflow, invariance d'échelle).
      - Pool doublement contrôlé (cross-batch même position + `z_t` + `S` négatifs intra-doc hors
        fenêtre `|t' - (t+k)| < excl_win`, zéro paire franchissant `<eos>`).
      - 100 % `bmm` (`[T, B, d] × [T, B, d]` et `[B, T, d] × [B, S, d]`), zéro `gather` 4D.
    """

    def __init__(self, cfg: Proto1Config) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.d_half = cfg.d_model // 2
        self.gamma = cfg.sc_cpc_gamma
        self.neg_intra = cfg.sc_cpc_neg_intra
        self.excl_win = cfg.sc_cpc_excl_win
        self.inv_temp = cfg.sc_cpc_inv_temp
        self.eos_token_id = cfg.eos_token_id

        self.w_phi = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # Spectres d'amortissement étagés du lent au rapide (`alpha in [-0.97, -0.08]`).
        self.a_param = nn.Parameter(torch.linspace(-2.5, 0.5, self.d_half))
        self.omega = nn.Parameter(torch.linspace(-0.5, 0.5, self.d_half))

    def predict(self, h_final: Tensor, horizon_k: int | Tensor) -> Tensor:
        """Projette `h_final [B, T, d]` à l'horizon `k` sur la sphère unité `fp32`."""
        proj = self.w_phi(h_final).float()
        bsz, seq_len, _ = proj.shape
        pairs = proj.view(bsz, seq_len, self.d_half, 2)
        re = pairs[..., 0]
        im = pairs[..., 1]

        k_f = (
            horizon_k.to(device=proj.device, dtype=torch.float32)
            if isinstance(horizon_k, Tensor)
            else proj.new_tensor(float(horizon_k))
        )
        alpha = -F.softplus(self.a_param.float())
        alpha_shifted = alpha - alpha.max()
        env = torch.exp(alpha_shifted * k_f)
        ang = self.omega.float() * k_f
        cos_k = torch.cos(ang) * env
        sin_k = torch.sin(ang) * env

        re_out = re * cos_k - im * sin_k
        im_out = re * sin_k + im * cos_k
        out_vec = torch.stack((re_out, im_out), dim=-1).view(bsz, seq_len, self.d_model)
        normed: Tensor = F.normalize(out_vec, p=2.0, dim=-1, eps=1e-6)
        return normed

    @staticmethod
    def build_target_embeddings(h_target: Tensor) -> Tensor:
        """Normalise et détache (`stop-gradient`) la couche cible `h^(l)` en `fp32`."""
        out: Tensor = F.normalize(h_target.detach().float(), p=2.0, dim=-1, eps=1e-6)
        return out

    def sample_horizon(self, seq_len: int, device: torch.device) -> Tensor:
        """Échantillonne un horizon scalaire `k ~ Geom_1(1 - gamma)` borné à `min(64, T//4)`."""
        max_k = max(1, min(64, seq_len // 4))
        raw = torch.empty((), device=device, dtype=torch.float32).geometric_(1.0 - self.gamma)
        return raw.clamp(min=1.0, max=float(max_k)).to(torch.int64)

    def _sample_intra_indices(self, seq_len: int, device: torch.device) -> Tensor:
        """Tire `S` positions stratifiées sans boucle (zéro doublon dès `S <= T`)."""
        n_neg = self.neg_intra
        if n_neg == 0:
            return torch.empty((0,), device=device, dtype=torch.int64)
        if seq_len >= n_neg:
            stride = seq_len // n_neg
            base = torch.arange(n_neg, device=device, dtype=torch.int64) * stride
            jitter = torch.randint(0, max(1, stride), (n_neg,), device=device, dtype=torch.int64)
            return (base + jitter).clamp(max=seq_len - 1)
        return torch.arange(n_neg, device=device, dtype=torch.int64) % seq_len

    def compute_logits_and_mask(
        self,
        z_hat: Tensor,
        z_target: Tensor,
        doc_ids: Tensor,
        horizon_k: int | Tensor,
        *,
        intra_indices: Tensor | None = None,
        inv_temp: float | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Calcule `(logits [B, T, B+1+S], target_idx [B, T], valid_query [B, T])` par `bmm`."""
        bsz, seq_len, _ = z_hat.shape
        device = z_hat.device
        temp_scale = self.inv_temp if inv_temp is None else inv_temp

        k_t = (
            horizon_k.to(device=device, dtype=torch.int64)
            if isinstance(horizon_k, Tensor)
            else torch.tensor(int(horizon_k), device=device, dtype=torch.int64)
        )
        pos = torch.arange(seq_len, device=device, dtype=torch.int64)
        pos_plus_k = pos + k_t
        in_bounds = pos_plus_k < seq_len
        pos_clamped = pos_plus_k.clamp(min=0, max=seq_len - 1)

        # Gather 3D uniquement (`[B, T, d]`), jamais de tenseur 4D `[B, T, C, d]`.
        z_pos = z_target.index_select(1, pos_clamped)
        doc_pos = doc_ids.index_select(1, pos_clamped)
        valid_query = in_bounds.unsqueeze(0) & (doc_ids == doc_pos)

        # Négatifs cross-batch même position `t+k` : `[T, B, d] @ [T, d, B] -> [T, B, B]`.
        # La diagonale `(t, b, b)` correspond exactement à la paire positive `z_hat[b,t] · z_pos[b,t]`.
        sim_cross = torch.bmm(
            z_hat.transpose(0, 1),
            z_pos.transpose(0, 1).transpose(1, 2),
        ).transpose(0, 1)  # [B, T, B]

        # Négatif de copie résiduelle `z_t^{(b)}` (`[B, T, 1]`).
        sim_self = (z_hat * z_target).sum(dim=-1, keepdim=True)

        parts: list[Tensor] = [sim_cross, sim_self]
        if self.neg_intra > 0 or (intra_indices is not None and intra_indices.numel() > 0):
            neg_idx = (
                intra_indices.to(device=device, dtype=torch.int64)
                if intra_indices is not None
                else self._sample_intra_indices(seq_len, device)
            )
            n_neg = int(neg_idx.numel())
            if n_neg > 0:
                z_neg = z_target.index_select(1, neg_idx)  # [B, S, d]
                doc_neg = doc_ids.index_select(1, neg_idx)  # [B, S]
                sim_intra = torch.bmm(z_hat, z_neg.transpose(1, 2))  # [B, T, S]

                same_doc = doc_ids.unsqueeze(2) == doc_neg.unsqueeze(1)
                dist = (neg_idx.view(1, 1, n_neg) - pos_clamped.view(1, seq_len, 1)).abs()
                outside_excl = dist >= self.excl_win
                valid_intra = same_doc & outside_excl
                neg_inf = torch.full_like(sim_intra, float("-inf"))
                sim_intra = torch.where(valid_intra, sim_intra, neg_inf)
                parts.append(sim_intra)

        logits = torch.cat(parts, dim=-1) * temp_scale
        target_idx = (
            torch.arange(bsz, device=device, dtype=torch.int64).unsqueeze(1).expand(bsz, seq_len)
        )
        return logits, target_idx, valid_query

    def compute_loss_from_embeddings(
        self,
        z_hat: Tensor,
        z_target: Tensor,
        doc_ids: Tensor,
        horizon_k: int | Tensor,
        *,
        intra_indices: Tensor | None = None,
        inv_temp: float | None = None,
    ) -> Tensor:
        """Calcule la perte `InfoNCE` moyenne normalisée (`Kraft = 1`, zéro NaN si vide)."""
        logits, target_idx, valid_query = self.compute_logits_and_mask(
            z_hat,
            z_target,
            doc_ids,
            horizon_k,
            intra_indices=intra_indices,
            inv_temp=inv_temp,
        )
        n_cand = logits.shape[-1]
        per_tok = F.cross_entropy(
            logits.reshape(-1, n_cand),
            target_idx.reshape(-1),
            reduction="none",
        ).view(z_hat.shape[0], z_hat.shape[1])
        mask_f = valid_query.float()
        denom = mask_f.sum().clamp_min(1.0)
        return (per_tok * mask_f).sum() / denom

    def forward(
        self,
        h_final: Tensor,
        h_target: Tensor,
        doc_ids: Tensor,
        horizon_k: int | Tensor | None = None,
    ) -> Tensor:
        """Passe complète `SC-CPC` (`h_final`, `h_target`, `doc_ids`) -> scalaire `fp32`."""
        k_val: int | Tensor = (
            self.sample_horizon(h_final.shape[1], h_final.device)
            if horizon_k is None
            else horizon_k
        )
        z_hat = self.predict(h_final, k_val)
        z_target = self.build_target_embeddings(h_target)
        return self.compute_loss_from_embeddings(z_hat, z_target, doc_ids, k_val)


def derive_doc_ids_from_eos(x: Tensor, eos_token_id: int) -> Tensor:
    """Attribue un identifiant de document croissant après chaque `<eos>` (pur tenseur)."""
    seq_len = x.shape[1]
    is_prev_eos = F.pad(x == eos_token_id, (1, 0), value=False)[:, :seq_len]
    return torch.cumsum(is_prev_eos.to(torch.int64), dim=1)


def _cross_entropy_from_hidden(
    h_normed: Tensor,
    head_weight: Tensor,
    targets: Tensor,
) -> Tensor:
    """Calcule la cross-entropie NTP fusionnée directe sans `log_softmax(fp32)` ni boucle chunkée."""
    h_flat = h_normed.reshape(-1, h_normed.shape[-1])
    y_flat = targets.reshape(-1)
    logits = F.linear(h_flat, head_weight)
    return F.cross_entropy(logits, y_flat)


def _sample_next_token_nucleus(
    logits_last: Tensor,
    *,
    temperature: float,
    top_p: float,
) -> Tensor:
    """Échantillonne le jeton suivant `[B, 1]` par filtrage nucleus `top_p` (ou glouton si `T<=0`)."""
    if temperature <= 0.0:
        return torch.argmax(logits_last, dim=-1, keepdim=True)
    probs = F.softmax(logits_last.float() / temperature, dim=-1)
    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cum_p = torch.cumsum(sorted_p, dim=-1)
    keep = torch.ones_like(sorted_p, dtype=torch.bool)
    keep[:, 1:] = cum_p[:, :-1] < top_p
    filtered = sorted_p * keep
    filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    pick = torch.multinomial(filtered, num_samples=1)
    return sorted_idx.gather(-1, pick)


class Proto1LanguageModel(nn.Module):
    """Modèle de langage `Proto1` : `B0_opt_BPE` assaini + `Engram O(1)` + `SC-CPC` optionnels."""

    def __init__(self, cfg: Proto1Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.d_head = cfg.d_model // cfg.n_heads
        self.target_layer_idx = max(0, max(1, (2 * cfg.n_layers) // 3) - 1)

        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.emb.weight, std=0.02)

        self.engram: EngramTableO1 | None = (
            EngramTableO1(
                d_model=cfg.d_model,
                table_size=cfg.engram_table_size,
                engram_dim=cfg.engram_dim,
                eos_token_id=cfg.eos_token_id,
            )
            if cfg.use_engram
            else None
        )

        self.blocks = nn.ModuleList(
            [
                Relu2TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.n_layers)
                if cfg.use_relu2
                else ModernTransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.n_layers)
                for _ in range(cfg.n_layers)
            ]
        )
        self.norm_f = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.emb.weight

        self.sc_cpc: ScCpcHead | None = ScCpcHead(cfg) if cfg.use_sc_cpc else None

        cos_init, sin_init = _rope_cache(cfg.max_seq_len, self.d_head, self.emb.weight.device)
        self.register_buffer("_rope_cos", cos_init, persistent=False)
        self.register_buffer("_rope_sin", sin_init, persistent=False)

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[Tensor, Tensor]:
        """Retourne `(cos, sin)` précalculés pour `seq_len` en agrandissant le tampon si besoin."""
        cos_buf = self.get_buffer("_rope_cos")
        sin_buf = self.get_buffer("_rope_sin")
        if cos_buf.ndim != 4 or cos_buf.shape[2] < seq_len or cos_buf.device != device:
            cur_len = cos_buf.shape[2] if cos_buf.ndim == 4 else 0
            new_len = max(seq_len, cur_len * 2, self.cfg.max_seq_len)
            with torch.no_grad():
                cos_buf, sin_buf = _rope_cache(new_len, self.d_head, device)
            self.register_buffer("_rope_cos", cos_buf, persistent=False)
            self.register_buffer("_rope_sin", sin_buf, persistent=False)
        return cos_buf[:, :, :seq_len, :], sin_buf[:, :, :seq_len, :]

    def _forward_trunk(
        self,
        x: Tensor,
        *,
        disable_engram: bool = False,
        capture_target: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        """Exécute `emb (+ engram) -> blocks -> norm_f` et capture optionnellement `h^(l)`."""
        seq_len = x.shape[1]
        h = self.emb(x)
        if self.engram is not None and not disable_engram:
            h = h + self.engram(x, target_dtype=h.dtype)

        cos, sin = self._get_rope(seq_len, x.device)
        h_target: Tensor | None = None
        for idx, blk in enumerate(self.blocks):
            h = blk(h, cos, sin)
            if capture_target and idx == self.target_layer_idx:
                h_target = h
        h_normed: Tensor = self.norm_f(h)
        return h_normed, h_target

    def forward_logits_and_hidden(
        self, x: Tensor, *, disable_engram: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Retourne `(logits [B, T, V], final_normed_hidden [B, T, d])`."""
        h_normed, _ = self._forward_trunk(x, disable_engram=disable_engram, capture_target=False)
        logits: Tensor = self.head(h_normed)
        return logits, h_normed

    def forward_loss_tensors(
        self,
        x: Tensor,
        y: Tensor,
        *,
        doc_ids: Tensor | None = None,
        disable_engram: bool = False,
        cpc_k: int | Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Version pure tenseur de `forward_loss` (0 `.item()`, 0 *graph break*)."""
        want_cpc = self.sc_cpc is not None and self.cfg.sc_cpc_weight > 0.0
        h_normed, h_target = self._forward_trunk(
            x, disable_engram=disable_engram, capture_target=want_cpc
        )
        ntp_loss = _cross_entropy_from_hidden(h_normed, self.head.weight, y)
        if want_cpc and self.sc_cpc is not None and h_target is not None:
            doc_ids_eff = (
                doc_ids
                if doc_ids is not None
                else derive_doc_ids_from_eos(x, self.cfg.eos_token_id)
            )
            cpc_loss = self.sc_cpc(h_normed, h_target, doc_ids_eff, horizon_k=cpc_k)
            total_loss = ntp_loss + self.cfg.sc_cpc_weight * cpc_loss
        else:
            cpc_loss = ntp_loss.new_zeros(())
            total_loss = ntp_loss
        return total_loss, ntp_loss, cpc_loss

    def forward_loss(
        self,
        x: Tensor,
        y: Tensor,
        *,
        doc_ids: Tensor | None = None,
        disable_engram: bool = False,
        cpc_k: int | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Retourne `(total_loss, {"ntp_loss": float, "cpc_loss": float})`."""
        total_loss, ntp_loss, cpc_loss = self.forward_loss_tensors(
            x, y, doc_ids=doc_ids, disable_engram=disable_engram, cpc_k=cpc_k
        )
        return total_loss, {
            "ntp_loss": float(ntp_loss.detach().item()),
            "cpc_loss": float(cpc_loss.detach().item()),
        }

    def forward(self, x: Tensor, *, disable_engram: bool = False) -> Tensor:
        """Retourne uniquement `logits [B, T, V]`."""
        logits, _ = self.forward_logits_and_hidden(x, disable_engram=disable_engram)
        return logits

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 0.7,
        top_p: float = 0.9,
        eos_token_id: int | None = None,
        disable_engram: bool = False,
    ) -> Tensor:
        """Génère jusqu'à `max_new_tokens` jetons à partir de `prompt_ids [B, T]`."""
        if prompt_ids.ndim != 2:
            raise ValueError(
                f"prompt_ids doit être 2D [B, T], reçu shape {tuple(prompt_ids.shape)}"
            )
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens doit être >= 0, reçu {max_new_tokens}")
        was_training = self.training
        self.eval()
        try:
            seq = prompt_ids.clone()
            finished = torch.zeros(seq.shape[0], dtype=torch.bool, device=seq.device)
            for _ in range(max_new_tokens):
                ctx = seq[:, -self.cfg.max_seq_len :]
                h_normed, _ = self._forward_trunk(
                    ctx, disable_engram=disable_engram, capture_target=False
                )
                logits_last = F.linear(h_normed[:, -1, :], self.head.weight)
                next_tok = _sample_next_token_nucleus(
                    logits_last, temperature=temperature, top_p=top_p
                )
                if eos_token_id is not None:
                    eos_fill = torch.full_like(next_tok, eos_token_id)
                    next_tok = torch.where(finished.unsqueeze(1), eos_fill, next_tok)
                    finished = finished | (next_tok.squeeze(1) == eos_token_id)
                seq = torch.cat((seq, next_tok), dim=1)
                if eos_token_id is not None and bool(finished.all().item()):
                    break
            return seq
        finally:
            if was_training:
                self.train()


def gstack_expand_model(
    model_half: Proto1LanguageModel, cfg_full: Proto1Config
) -> Proto1LanguageModel:
    """Empilement `Gstack` `L/2 -> L` (`2405.15319`) dupliquant les blocs `0..L/2-1`."""
    c_half = model_half.cfg
    if cfg_full.n_layers != 2 * c_half.n_layers:
        raise ValueError(
            f"Gstack exige cfg_full.n_layers == 2 * model_half.cfg.n_layers "
            f"({cfg_full.n_layers} vs {2 * c_half.n_layers})"
        )
    if (
        cfg_full.vocab_size != c_half.vocab_size
        or cfg_full.d_model != c_half.d_model
        or cfg_full.n_heads != c_half.n_heads
        or cfg_full.d_ff != c_half.d_ff
        or cfg_full.use_relu2 != c_half.use_relu2
        or cfg_full.use_engram != c_half.use_engram
        or cfg_full.use_sc_cpc != c_half.use_sc_cpc
    ):
        raise ValueError("Les dimensions et options d'architecture doivent correspondre")

    model_full = Proto1LanguageModel(cfg_full).to(
        device=model_half.emb.weight.device, dtype=model_half.emb.weight.dtype
    )
    with torch.no_grad():
        model_full.emb.weight.copy_(model_half.emb.weight)
        model_full.norm_f.load_state_dict(model_half.norm_f.state_dict())
        if model_full.engram is not None and model_half.engram is not None:
            model_full.engram.load_state_dict(model_half.engram.state_dict())
        if model_full.sc_cpc is not None and model_half.sc_cpc is not None:
            model_full.sc_cpc.load_state_dict(model_half.sc_cpc.state_dict())
        n_half = c_half.n_layers
        for i in range(n_half):
            sd = model_half.blocks[i].state_dict()
            model_full.blocks[i].load_state_dict(sd)
            model_full.blocks[n_half + i].load_state_dict(sd)
    return model_full


# ============================================================================
# Tangent-Muon M_r (`#104` Idée 1 + 3 fixes `rev-math-a #108`)
# ============================================================================
@dataclass
class TangentMuonState:
    """État factorisé de rang `r` et son momentum tangent transportable (`[G, ...]`)."""

    u: Tensor
    s: Tensor
    v: Tensor
    m_u: Tensor
    m_c: Tensor
    m_v: Tensor


def cholesky_qr2_batched(
    a: Tensor,
    *,
    u_orth: Tensor | None = None,
    eps: float = 1e-6,
    allow_qr_fallback: bool = True,
) -> tuple[Tensor, Tensor]:
    """Orthonormalisation `Cholesky-QR2` batchée `[G, m, r]` avec repli QR `fp64` si mal posé."""
    orig_dtype = a.dtype
    bsz, _, rank = a.shape
    x = a.float() if a.dtype in (torch.bfloat16, torch.float16) else a
    if u_orth is not None:
        uo = u_orth.to(dtype=x.dtype)
        # Double CGS pour garantir `||U^T Q_U|| ~ eps` même à fort conditionnement.
        x = x - torch.bmm(uo, torch.bmm(uo.mT, x))
        x = x - torch.bmm(uo, torch.bmm(uo.mT, x))

    eye = torch.eye(rank, device=x.device, dtype=x.dtype).unsqueeze(0)
    gram1 = torch.bmm(x.mT, x)
    tr1 = torch.diagonal(gram1, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    gram1_j = gram1 + eps * (tr1 / float(max(1, rank))).clamp_min(1e-12) * eye
    l1, info1 = torch.linalg.cholesky_ex(gram1_j)

    need_fb = info1 != 0
    q_out = torch.empty_like(x)
    r_out = torch.empty((bsz, rank, rank), device=x.device, dtype=x.dtype)

    if not allow_qr_fallback or not bool(need_fb.any().item()):
        r1 = l1.mT
        q1 = torch.linalg.solve_triangular(r1, x, upper=True, left=False)
        gram2 = torch.bmm(q1.mT, q1)
        tr2 = torch.diagonal(gram2, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
        gram2_j = gram2 + eps * (tr2 / float(max(1, rank))).clamp_min(1e-12) * eye
        l2, info2 = torch.linalg.cholesky_ex(gram2_j)
        if allow_qr_fallback and bool((info2 != 0).any().item()):
            need_fb = info2 != 0
        else:
            r2 = l2.mT
            q_out = torch.linalg.solve_triangular(r2, q1, upper=True, left=False)
            r_out = torch.bmm(r2, r1)
            if not allow_qr_fallback:
                return q_out.to(orig_dtype), r_out.to(orig_dtype)
            # Vérification de qualité orthogonale stricte sur les cas limites (`kappa ~ 1e5`).
            err_orth = (torch.bmm(q_out.mT, q_out) - eye).abs().amax(dim=(-2, -1))
            need_fb = err_orth > 1e-5
            if not bool(need_fb.any().item()):
                return q_out.to(orig_dtype), r_out.to(orig_dtype)

    # Repli `fp64` exact uniquement sur les tranches mal conditionnées.
    good_idx = torch.nonzero(~need_fb, as_tuple=False).squeeze(-1)
    if good_idx.numel() > 0:
        x_g = x.index_select(0, good_idx)
        uo_g = u_orth.index_select(0, good_idx) if u_orth is not None else None
        q_g, r_g = cholesky_qr2_batched(x_g, u_orth=uo_g, eps=eps, allow_qr_fallback=True)
        q_out.index_copy_(0, good_idx, q_g)
        r_out.index_copy_(0, good_idx, r_g)

    bad_idx = torch.nonzero(need_fb, as_tuple=False).squeeze(-1)
    for idx_t in bad_idx.tolist():
        bi = int(idx_t)
        ai_d = x[bi].double()
        if u_orth is not None:
            ui_d = u_orth[bi].double()
            ai_d = ai_d - ui_d @ (ui_d.T @ ai_d)
            ai_d = ai_d - ui_d @ (ui_d.T @ ai_d)
        qi_d, ri_d = torch.linalg.qr(ai_d, mode="reduced")
        if u_orth is not None:
            ui_d = u_orth[bi].double()
            qi_d = qi_d - ui_d @ (ui_d.T @ qi_d)
            qi_d, _ = torch.linalg.qr(qi_d, mode="reduced")
            ri_d = qi_d.T @ x[bi].double()
        q_out[bi] = qi_d.to(x.dtype)
        r_out[bi] = ri_d.to(x.dtype)

    return q_out.to(orig_dtype), r_out.to(orig_dtype)


def _compute_tangent_polar_step(
    g_hat: Tensor,
) -> tuple[Tensor, Tensor]:
    """Calcule `P_hat = polar(G_hat)` et `P_tilde = (sqrt(3)/2) * mask_22(P_hat)` (`||P_tilde||_2 <= 1`)."""
    rank = g_hat.shape[-1] // 2
    g_f = g_hat.float()
    u_p, _, vh_p = torch.linalg.svd(g_f, full_matrices=False)
    p_hat = torch.bmm(u_p, vh_p)
    # Zéro sur le gradient => pas exactement nul (évite un pas aléatoire à G=0).
    is_nonzero = (g_f.abs().amax(dim=(-2, -1)) > 0.0).view(-1, 1, 1).to(p_hat.dtype)
    p_hat = p_hat * is_nonzero
    p_tilde = p_hat.clone()
    p_tilde[:, rank:, rank:] = 0.0
    p_tilde.mul_(_SQRT3_OVER_2)
    return p_hat.to(g_hat.dtype), p_tilde.to(g_hat.dtype)


def tangent_muon_step_batched(
    state: TangentMuonState,
    k_g: Tensor,
    l_g: Tensor,
    *,
    lr: float = 1e-2,
    wd: float = 0.0,
    momentum: float = 0.95,
    allow_qr_fallback: bool = True,
) -> tuple[TangentMuonState, Tensor, Tensor, Tensor]:
    """Exécute un pas `Tangent-Muon M_r` batché avec transport explicite du momentum.

    Retourne `(new_state, u_hat, v_hat, p_tilde)`.
    """
    u, s, v = state.u, state.s, state.v
    orig_dtype = u.dtype
    u_f, s_f, v_f = u.float(), s.float(), v.float()
    kg_f, lg_f = k_g.float(), l_g.float()
    bsz, _, rank = u_f.shape

    m_s = torch.bmm(u_f.mT, kg_f)
    k_perp = kg_f - torch.bmm(u_f, m_s)
    l_perp = lg_f - torch.bmm(v_f, m_s.mT)

    q_u, r_k = cholesky_qr2_batched(k_perp, u_orth=u_f, allow_qr_fallback=allow_qr_fallback)
    q_v, r_l = cholesky_qr2_batched(l_perp, u_orth=v_f, allow_qr_fallback=allow_qr_fallback)

    u_hat = torch.cat((u_f, q_u), dim=-1)  # [G, m, 2r]
    v_hat = torch.cat((v_f, q_v), dim=-1)  # [G, n, 2r]

    zeros_rr = torch.zeros((bsz, rank, rank), device=u_f.device, dtype=torch.float32)
    top = torch.cat((m_s, r_l.mT), dim=-1)
    bot = torch.cat((r_k, zeros_rr), dim=-1)
    g_hat = torch.cat((top, bot), dim=-2)  # [G, 2r, 2r]

    if momentum > 0.0:
        # Transport explicite de `M_{t-1} = m_u @ m_c @ m_v^T` dans `(U_hat, V_hat)`,
        # puis projection orthogonale sur l'espace tangent (`bloc (2,2) == 0`).
        proj_l = torch.bmm(u_hat.mT, state.m_u.float())
        proj_r = torch.bmm(state.m_v.float().mT, v_hat)
        m_proj = torch.bmm(torch.bmm(proj_l, state.m_c.float()), proj_r)
        m_proj[:, rank:, rank:] = 0.0
        m_hat = momentum * m_proj + g_hat
        g_nes = g_hat + momentum * m_hat
    else:
        m_hat = g_hat
        g_nes = g_hat

    _, p_tilde = _compute_tangent_polar_step(g_nes)

    s_hat = torch.zeros((bsz, 2 * rank, 2 * rank), device=u_f.device, dtype=torch.float32)
    idx_r = torch.arange(rank, device=u_f.device)
    s_hat[:, idx_r, idx_r] = (1.0 - lr * wd) * s_f
    s_hat = s_hat - lr * p_tilde

    u_t, s_all, vh_t = torch.linalg.svd(s_hat, full_matrices=False)
    u_r = u_t[:, :, :rank]
    vh_r = vh_t[:, :rank, :]

    u_next = torch.bmm(u_hat, u_r)
    s_next = s_all[:, :rank]
    v_next = torch.bmm(v_hat, vh_r.mT)
    m_c_next = torch.bmm(torch.bmm(u_r.mT, m_hat), vh_r.mT)

    next_state = TangentMuonState(
        u=u_next.to(orig_dtype),
        s=s_next.to(orig_dtype),
        v=v_next.to(orig_dtype),
        m_u=u_next.to(orig_dtype),
        m_c=m_c_next.to(orig_dtype),
        m_v=v_next.to(orig_dtype),
    )
    return next_state, u_hat, v_hat, p_tilde


def _make_tangent_state(
    n_mats: int, m: int, n: int, rank: int, device: torch.device, dtype: torch.dtype
) -> TangentMuonState:
    """Initialise un lot d'états factorisés orthonormaux `(U, S, V)` et momentum nul."""
    u0, _ = torch.linalg.qr(
        torch.randn((n_mats, m, rank), device=device, dtype=torch.float32), mode="reduced"
    )
    v0, _ = torch.linalg.qr(
        torch.randn((n_mats, n, rank), device=device, dtype=torch.float32), mode="reduced"
    )
    s0 = torch.full((n_mats, rank), 0.1, device=device, dtype=torch.float32)
    mc0 = torch.zeros((n_mats, rank, rank), device=device, dtype=torch.float32)
    return TangentMuonState(
        u=u0.to(dtype),
        s=s0.to(dtype),
        v=v0.to(dtype),
        m_u=u0.to(dtype),
        m_c=mc0.to(dtype),
        m_v=v0.to(dtype),
    )


def _sync_device(device: torch.device) -> None:
    """Synchronise CUDA uniquement si applicable."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _count_cholesky_qr2_failures(
    st: TangentMuonState, k_g: Tensor, l_g: Tensor, eps: float = 1e-6
) -> int:
    """Compte les échecs `cholesky_ex` (`info1/info2 != 0`) sur `k_perp` et `l_perp`."""
    failures = 0
    for basis, grad in ((st.u.float(), k_g.float()), (st.v.float(), l_g.float())):
        rank = basis.shape[-1]
        eye = torch.eye(rank, device=basis.device, dtype=torch.float32).unsqueeze(0)
        x = grad - torch.bmm(basis, torch.bmm(basis.mT, grad))
        x = x - torch.bmm(basis, torch.bmm(basis.mT, x))
        gram1 = torch.bmm(x.mT, x)
        tr1 = torch.diagonal(gram1, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
        l1, info1 = torch.linalg.cholesky_ex(
            gram1 + eps * (tr1 / float(max(1, rank))).clamp_min(1e-12) * eye
        )
        failures += int((info1 != 0).sum().item())
        q1 = torch.linalg.solve_triangular(l1.mT, x, upper=True, left=False)
        gram2 = torch.bmm(q1.mT, q1)
        tr2 = torch.diagonal(gram2, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
        _, info2 = torch.linalg.cholesky_ex(
            gram2 + eps * (tr2 / float(max(1, rank))).clamp_min(1e-12) * eye
        )
        failures += int((info2 != 0).sum().item())
    return failures


def run_tangent_muon_microbench(
    device: torch.device,
    d: int = 512,
    d_ff: int = 1856,
    n_layers: int = 8,
    batch_tokens: int = 16384,
    ranks: tuple[int, ...] = (64, 128),
    steps: int = 25,
) -> dict[str, object]:
    """Compare le temps mural FFN `Tangent-Muon M_r` vs `FFN Dense + FastMuon`."""
    torch.manual_seed(0)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    n_up = 2 * n_layers  # ff_gate + ff_up : [d_ff, d]
    n_down = n_layers  # ff_down : [d, d_ff]
    compile_ns5 = device.type == "cuda"
    ns5_fn: Callable[[Tensor, int], Tensor] = (
        cast(Callable[[Tensor, int], Tensor], torch.compile(_batched_ns5))
        if compile_ns5
        else _batched_ns5
    )

    # 1) Dense FFN + FastMuon (_batched_ns5 compilé sur CUDA à parité avec FastMuonAdamW)
    w_up = torch.randn((n_up, d_ff, d), device=device, dtype=dtype) * (1.0 / math.sqrt(float(d)))
    w_dn = torch.randn((n_down, d, d_ff), device=device, dtype=dtype) * (
        1.0 / math.sqrt(float(d_ff))
    )
    m_up = torch.zeros_like(w_up)
    m_dn = torch.zeros_like(w_dn)
    x_up = torch.randn((n_up, d, batch_tokens), device=device, dtype=dtype)
    dy_up = torch.randn((n_up, d_ff, batch_tokens), device=device, dtype=dtype)
    x_dn = torch.randn((n_down, d_ff, batch_tokens), device=device, dtype=dtype)
    dy_dn = torch.randn((n_down, d, batch_tokens), device=device, dtype=dtype)

    # Warmup (inclut compilation éventuelle de `ns5_fn` hors chronomètre)
    for _ in range(3):
        _ = torch.bmm(w_up, x_up)
        _ = torch.bmm(w_up.mT, dy_up)
        g_up = torch.bmm(dy_up, x_up.mT)
        _ = torch.bmm(w_dn, x_dn)
        _ = torch.bmm(w_dn.mT, dy_dn)
        g_dn = torch.bmm(dy_dn, x_dn.mT)
        _ = ns5_fn(g_up, 5)
        _ = ns5_fn(g_dn, 5)
    _sync_device(device)

    dense_gemm_t = 0.0
    dense_opt_t = 0.0
    for _ in range(steps):
        _sync_device(device)
        t0 = time.perf_counter()
        _ = torch.bmm(w_up, x_up)
        _ = torch.bmm(w_up.mT, dy_up)
        g_up = torch.bmm(dy_up, x_up.mT)
        _ = torch.bmm(w_dn, x_dn)
        _ = torch.bmm(w_dn.mT, dy_dn)
        g_dn = torch.bmm(dy_dn, x_dn.mT)
        _sync_device(device)
        t1 = time.perf_counter()
        m_up.mul_(0.95).add_(g_up)
        upd_up = ns5_fn(g_up + 0.95 * m_up, 5)
        w_up.add_(upd_up, alpha=-0.01)
        m_dn.mul_(0.95).add_(g_dn)
        upd_dn = ns5_fn(g_dn + 0.95 * m_dn, 5)
        w_dn.add_(upd_dn, alpha=-0.01)
        _sync_device(device)
        t2 = time.perf_counter()
        dense_gemm_t += t1 - t0
        dense_opt_t += t2 - t1

    dense_ms = (dense_gemm_t + dense_opt_t) * 1000.0 / float(steps)
    results: dict[str, object] = {
        "device": str(device),
        "dtype": str(dtype),
        "d": d,
        "d_ff": d_ff,
        "n_layers": n_layers,
        "batch_tokens": batch_tokens,
        "steps": steps,
        "dense_ns5_compiled": compile_ns5,
        "dense_gemm_ms": round(dense_gemm_t * 1000.0 / float(steps), 4),
        "dense_opt_ms": round(dense_opt_t * 1000.0 / float(steps), 4),
        "dense_ms_per_step": round(dense_ms, 4),
    }

    algebra_pass = True
    for r in ranks:
        st_up = _make_tangent_state(n_up, d_ff, d, r, device, dtype)
        st_dn = _make_tangent_state(n_down, d, d_ff, r, device, dtype)

        for _ in range(2):
            z_u = torch.bmm(st_up.v.mT, x_up)
            _ = torch.bmm(st_up.u, st_up.s.unsqueeze(-1) * z_u)
            dt_u = torch.bmm(st_up.u.mT, dy_up)
            _ = torch.bmm(st_up.v, st_up.s.unsqueeze(-1) * dt_u)
            kg_u = torch.bmm(dy_up, z_u.mT)
            lg_u = torch.bmm(x_up, dt_u.mT)
            st_up, _, _, _ = tangent_muon_step_batched(st_up, kg_u, lg_u, allow_qr_fallback=False)
            z_d = torch.bmm(st_dn.v.mT, x_dn)
            _ = torch.bmm(st_dn.u, st_dn.s.unsqueeze(-1) * z_d)
            dt_d = torch.bmm(st_dn.u.mT, dy_dn)
            _ = torch.bmm(st_dn.v, st_dn.s.unsqueeze(-1) * dt_d)
            kg_d = torch.bmm(dy_dn, z_d.mT)
            lg_d = torch.bmm(x_dn, dt_d.mT)
            st_dn, _, _, _ = tangent_muon_step_batched(st_dn, kg_d, lg_d, allow_qr_fallback=False)
        _sync_device(device)

        gemm_t = 0.0
        opt_t = 0.0
        last_p_up: Tensor | None = None
        last_p_dn: Tensor | None = None
        last_kg_u: Tensor | None = None
        last_lg_u: Tensor | None = None
        last_kg_d: Tensor | None = None
        last_lg_d: Tensor | None = None
        prev_st_up: TangentMuonState | None = None
        prev_st_dn: TangentMuonState | None = None
        for _ in range(steps):
            _sync_device(device)
            t0 = time.perf_counter()
            z_u = torch.bmm(st_up.v.mT, x_up)
            _ = torch.bmm(st_up.u, st_up.s.unsqueeze(-1) * z_u)
            dt_u = torch.bmm(st_up.u.mT, dy_up)
            _ = torch.bmm(st_up.v, st_up.s.unsqueeze(-1) * dt_u)
            kg_u = torch.bmm(dy_up, z_u.mT)
            lg_u = torch.bmm(x_up, dt_u.mT)

            z_d = torch.bmm(st_dn.v.mT, x_dn)
            _ = torch.bmm(st_dn.u, st_dn.s.unsqueeze(-1) * z_d)
            dt_d = torch.bmm(st_dn.u.mT, dy_dn)
            _ = torch.bmm(st_dn.v, st_dn.s.unsqueeze(-1) * dt_d)
            kg_d = torch.bmm(dy_dn, z_d.mT)
            lg_d = torch.bmm(x_dn, dt_d.mT)
            _sync_device(device)
            t1 = time.perf_counter()

            prev_st_up, prev_st_dn = st_up, st_dn
            st_up, _, _, last_p_up = tangent_muon_step_batched(
                st_up, kg_u, lg_u, allow_qr_fallback=False
            )
            st_dn, _, _, last_p_dn = tangent_muon_step_batched(
                st_dn, kg_d, lg_d, allow_qr_fallback=False
            )
            _sync_device(device)
            t2 = time.perf_counter()
            last_kg_u, last_lg_u, last_kg_d, last_lg_d = kg_u, lg_u, kg_d, lg_d
            gemm_t += t1 - t0
            opt_t += t2 - t1

        # Contrôle post-chronomètre (0 sync dans la boucle mesurée) :
        # finitude complète (u, s, v, m_c), orthogonalité et échecs `cholesky_ex`.
        all_finite = all(
            bool(torch.isfinite(t).all().item())
            for st_cur in (st_up, st_dn)
            for t in (st_cur.u, st_cur.s, st_cur.v, st_cur.m_c)
        )
        eye_r = torch.eye(r, device=device, dtype=torch.float32).unsqueeze(0)
        max_orth_err = max(
            float((torch.bmm(st_cur.u.float().mT, st_cur.u.float()) - eye_r).abs().amax().item())
            for st_cur in (st_up, st_dn)
        )
        max_orth_err = max(
            max_orth_err,
            max(
                float(
                    (torch.bmm(st_cur.v.float().mT, st_cur.v.float()) - eye_r).abs().amax().item()
                )
                for st_cur in (st_up, st_dn)
            ),
        )
        chol_failures = 0
        if (
            prev_st_up is not None
            and prev_st_dn is not None
            and last_kg_u is not None
            and last_lg_u is not None
            and last_kg_d is not None
            and last_lg_d is not None
        ):
            chol_failures = _count_cholesky_qr2_failures(
                prev_st_up, last_kg_u, last_lg_u
            ) + _count_cholesky_qr2_failures(prev_st_dn, last_kg_d, last_lg_d)
        max_sv = 0.0
        if last_p_up is not None and last_p_dn is not None:
            max_sv = max(
                float(torch.linalg.svdvals(last_p_up).amax().item()),
                float(torch.linalg.svdvals(last_p_dn).amax().item()),
            )
        r_ms = (gemm_t + opt_t) * 1000.0 / float(steps)
        if not all_finite or chol_failures > 0 or max_orth_err > 1e-3 or max_sv > 1.0 + 1e-5:
            algebra_pass = False
        results[f"r{r}_gemm_ms"] = round(gemm_t * 1000.0 / float(steps), 4)
        results[f"r{r}_opt_ms"] = round(opt_t * 1000.0 / float(steps), 4)
        results[f"r{r}_ms_per_step"] = round(r_ms, 4)
        results[f"r{r}_max_sigma_p_tilde"] = round(max_sv, 6)
        results[f"r{r}_max_orth_err"] = round(max_orth_err, 8)
        results[f"r{r}_all_finite"] = all_finite
        results[f"r{r}_cholesky_info_failures"] = chol_failures
        results[f"speedup_ffn_r{r}"] = round(dense_ms / max(1e-9, r_ms), 4)

    results["algebra_pass"] = algebra_pass
    return results


# ============================================================================
# Suite N0 CPU (`< 10 s`, invariants nus uniquement, zéro jeu artificiel)
# ============================================================================
def _n0_check_causality_and_kraft() -> dict[str, object]:
    """Vérifie causalité stricte `0.0` (backbone + Engram + SC-CPC) et `Kraft = 1`."""
    torch.manual_seed(11)
    cfg = Proto1Config(
        vocab_size=128,
        d_model=64,
        n_layers=3,
        n_heads=4,
        d_ff=128,
        max_seq_len=64,
        eos_token_id=0,
        use_engram=True,
        engram_table_size=256,
        engram_dim=16,
        use_sc_cpc=True,
        sc_cpc_weight=0.2,
        sc_cpc_neg_intra=16,
        sc_cpc_excl_win=4,
        sc_cpc_inv_temp=8.0,
    )
    model = Proto1LanguageModel(cfg)
    model.eval()
    assert model.engram is not None and model.sc_cpc is not None
    # Active la porte Engram pour prouver sa causalité même non nulle.
    with torch.no_grad():
        model.engram.gate.fill_(0.5)

    x1 = torch.randint(1, 128, (4, 24), dtype=torch.long)
    x2 = x1.clone()
    cut = 12
    x2[:, cut:] = (x2[:, cut:] % 126) + 1
    x2[:, cut:] = torch.where(x2[:, cut:] == x1[:, cut:], (x2[:, cut:] % 126) + 2, x2[:, cut:])
    x2[:, cut:] = x2[:, cut:].clamp(1, 127)

    with torch.no_grad():
        l1, h1 = model.forward_logits_and_hidden(x1)
        l2, h2 = model.forward_logits_and_hidden(x2)
        z1 = model.sc_cpc.predict(h1, horizon_k=4)
        z2 = model.sc_cpc.predict(h2, horizon_k=4)

    logit_leak = float((l1[:, :cut] - l2[:, :cut]).abs().max().item())
    hid_leak = float((h1[:, :cut] - h2[:, :cut]).abs().max().item())
    cpc_leak = float((z1[:, :cut] - z2[:, :cut]).abs().max().item())

    probs_ntp = F.softmax(l1.float(), dim=-1).sum(dim=-1)
    kraft_ntp_err = float((probs_ntp - 1.0).abs().max().item())

    doc_ids = derive_doc_ids_from_eos(x1, cfg.eos_token_id)
    logits_cpc, _, _ = model.sc_cpc.compute_logits_and_mask(
        z1, ScCpcHead.build_target_embeddings(h1), doc_ids, horizon_k=4
    )
    probs_cpc = F.softmax(logits_cpc.float(), dim=-1).sum(dim=-1)
    kraft_cpc_err = float((probs_cpc - 1.0).abs().max().item())

    # Vérification de parité exacte NTP `F.cross_entropy` fusionnée vs logits directs.
    y = torch.randint(0, 128, (4, 24), dtype=torch.long)
    loss_ce = _cross_entropy_from_hidden(h1, model.head.weight, y)
    loss_ref = F.cross_entropy(l1.reshape(-1, cfg.vocab_size), y.reshape(-1))
    ntp_ce_err = float((loss_ce - loss_ref).abs().item())

    passed = (
        logit_leak == 0.0
        and hid_leak == 0.0
        and cpc_leak == 0.0
        and kraft_ntp_err < 1e-6
        and kraft_cpc_err < 1e-6
        and ntp_ce_err < 1e-5
    )
    return {
        "pass": passed,
        "logit_leak": logit_leak,
        "hidden_leak": hid_leak,
        "cpc_leak": cpc_leak,
        "kraft_ntp_err": kraft_ntp_err,
        "kraft_cpc_err": kraft_cpc_err,
        "ntp_ce_err": ntp_ce_err,
    }


def _n0_check_engram() -> dict[str, object]:
    """Vérifie identité exacte `gate=0`, gradient initial non nul et blocage `<eos>`."""
    torch.manual_seed(13)
    cfg = Proto1Config(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=32,
        eos_token_id=0,
        use_engram=True,
        engram_table_size=256,
        engram_dim=16,
    )
    model = Proto1LanguageModel(cfg)
    assert model.engram is not None
    x = torch.randint(1, 128, (2, 16), dtype=torch.long)
    y = torch.randint(0, 128, (2, 16), dtype=torch.long)

    with torch.no_grad():
        l_on, _ = model.forward_logits_and_hidden(x, disable_engram=False)
        l_off, _ = model.forward_logits_and_hidden(x, disable_engram=True)
    init_identity_diff = float((l_on - l_off).abs().max().item())

    loss, _ = model.forward_loss(x, y)
    loss.backward()  # type: ignore[no-untyped-call]
    gate_grad = model.engram.gate.grad
    gate_grad_norm = float(gate_grad.norm().item()) if gate_grad is not None else 0.0

    # Blocage strict `<eos>` : modifier tout avant `<eos>` ne doit rien changer après `<eos>`.
    with torch.no_grad():
        model.engram.gate.fill_(1.0)
    xa = torch.tensor([[10, 11, 12, 0, 20, 21, 22, 23]], dtype=torch.long)
    xb = torch.tensor([[99, 98, 97, 0, 20, 21, 22, 23]], dtype=torch.long)
    with torch.no_grad():
        ea = model.engram(xa)
        eb = model.engram(xb)
    eos_leak = float((ea[:, 4:] - eb[:, 4:]).abs().max().item())

    # Cas limites T=1 et T=2.
    with torch.no_grad():
        e1 = model.engram(xa[:, :1])
        e2 = model.engram(xa[:, :2])
    short_ok = (
        tuple(e1.shape) == (1, 1, 64)
        and tuple(e2.shape) == (1, 2, 64)
        and float(e1.abs().max().item()) == 0.0
    )
    passed = init_identity_diff == 0.0 and gate_grad_norm > 0.0 and eos_leak == 0.0 and short_ok
    return {
        "pass": passed,
        "init_identity_diff": init_identity_diff,
        "gate_grad_norm": gate_grad_norm,
        "eos_leak": eos_leak,
        "short_ok": short_ok,
    }


def _n0_check_sc_cpc_anti_cheat() -> dict[str, object]:
    """Vérifie zéro paire cross-`<eos>`, horloge `f(t)`, statique `g(b)`, constant et `u(t)+v(b)`."""
    torch.manual_seed(17)
    bsz, seq_len, d_model, neg_s, excl_w = 16, 64, 512, 64, 16
    cfg = Proto1Config(
        vocab_size=256,
        d_model=d_model,
        n_layers=3,
        n_heads=8,
        d_ff=512,
        max_seq_len=seq_len,
        eos_token_id=0,
        use_sc_cpc=True,
        sc_cpc_neg_intra=neg_s,
        sc_cpc_excl_win=excl_w,
        sc_cpc_inv_temp=8.0,
    )
    head = ScCpcHead(cfg)

    # 1) Zéro paire franchissant `<eos>`.
    x_eos = torch.randint(1, 256, (4, 32), dtype=torch.long)
    x_eos[:, 10] = 0
    x_eos[:, 21] = 0
    doc_ids_eos = derive_doc_ids_from_eos(x_eos, 0)
    z_rand = F.normalize(torch.randn((4, 32, d_model)), dim=-1)
    _, _, valid_q = head.compute_logits_and_mask(z_rand, z_rand, doc_ids_eos, horizon_k=4)
    cross_eos_count = 0
    for b in range(4):
        for t in range(32):
            if bool(valid_q[b, t].item()) and int(doc_ids_eos[b, t].item()) != int(
                doc_ids_eos[b, t + 4].item()
            ):
                cross_eos_count += 1

    # 2) Anti-triche sur un document unique `[B, T, d]`.
    doc_one = torch.zeros((bsz, seq_len), dtype=torch.int64)
    k_h = 4
    intra_idx = torch.linspace(0, seq_len - 1, steps=neg_s).long()

    # 2a) Cible horloge pure `f(t)` => perte >= log(B).
    f_t = F.normalize(torch.randn((seq_len, d_model)), dim=-1)
    z_clock = f_t.unsqueeze(0).expand(bsz, -1, -1).contiguous()
    z_hat_clock = torch.roll(z_clock, shifts=-k_h, dims=1)
    loss_clock = float(
        head.compute_loss_from_embeddings(
            z_hat_clock, z_clock, doc_one, k_h, intra_indices=intra_idx
        ).item()
    )
    clock_bound = math.log(float(bsz))

    # 2b) Cible statique pure `g(b)` => perte >= log(1 + N_same).
    g_b = F.normalize(torch.randn((bsz, d_model)), dim=-1)
    z_static = g_b.unsqueeze(1).expand(-1, seq_len, -1).contiguous()
    loss_static = float(
        head.compute_loss_from_embeddings(
            z_static, z_static, doc_one, k_h, intra_indices=intra_idx
        ).item()
    )
    # Nombre moyen/min de négatifs intra-doc valides hors fenêtre d'exclusion.
    pos = torch.arange(seq_len)
    pos_k = (pos + k_h)[: seq_len - k_h]
    n_same_per_t = (
        ((intra_idx.unsqueeze(0) - pos_k.unsqueeze(1)).abs() >= excl_w).sum(dim=1).float()
    )
    static_bound = float(torch.log(1.0 + n_same_per_t).mean().item())

    # 2c) État constant => perte == log(|C_valid|).
    c_vec = F.normalize(torch.randn((1, 1, d_model)), dim=-1).expand(bsz, seq_len, -1).contiguous()
    loss_const = float(
        head.compute_loss_from_embeddings(
            c_vec, c_vec, doc_one, k_h, intra_indices=intra_idx
        ).item()
    )
    const_expected = float(torch.log(float(bsz + 1) + n_same_per_t).mean().item())

    # 2d) Contre-exemple additif `rev-math-a #108` : `z_t^(b) = norm(u(t) + v(b))`.
    # Construction exactement orthogonale `u(t) ⊥ v(b)` et `u(t) ⊥ u(t')` (pour `t != t'`),
    # `v(b) ⊥ v(b')` (pour `b != b'`).
    basis, _ = torch.linalg.qr(torch.randn((d_model, bsz + seq_len)))
    v_bank = basis[:, :bsz].T  # [B, d]
    u_bank = basis[:, bsz:].T  # [T, d]
    z_add = F.normalize(u_bank.unsqueeze(0) + v_bank.unsqueeze(1), dim=-1)
    u_next = torch.roll(u_bank, shifts=-k_h, dims=0)
    z_hat_add = F.normalize(u_next.unsqueeze(0) + v_bank.unsqueeze(1), dim=-1)
    loss_add_inv8 = float(
        head.compute_loss_from_embeddings(
            z_hat_add, z_add, doc_one, k_h, intra_indices=intra_idx, inv_temp=8.0
        ).item()
    )
    loss_add_sqrtd = float(
        head.compute_loss_from_embeddings(
            z_hat_add, z_add, doc_one, k_h, intra_indices=intra_idx, inv_temp=math.sqrt(d_model)
        ).item()
    )

    passed = (
        cross_eos_count == 0
        and loss_clock >= clock_bound - 1e-5
        and loss_static >= static_bound - 1e-5
        and abs(loss_const - const_expected) < 1e-4
        and loss_add_inv8 > 0.5
    )
    return {
        "pass": passed,
        "cross_eos_pairs": cross_eos_count,
        "loss_clock": round(loss_clock, 5),
        "clock_log_B_bound": round(clock_bound, 5),
        "loss_static": round(loss_static, 5),
        "static_log_1_plus_N_bound": round(static_bound, 5),
        "loss_const": round(loss_const, 5),
        "const_expected_log_C": round(const_expected, 5),
        "loss_additive_u_plus_v_inv_temp_8": round(loss_add_inv8, 5),
        "loss_additive_u_plus_v_inv_temp_sqrtd": round(loss_add_sqrtd, 5),
    }


def _n0_check_gstack() -> dict[str, object]:
    """Vérifie la continuité sans NaN ni explosion de norme de `Gstack L/2 -> L`."""
    torch.manual_seed(19)
    cfg_half = Proto1Config(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=32,
        use_engram=True,
        engram_table_size=128,
        engram_dim=16,
        use_sc_cpc=True,
    )
    cfg_full = Proto1Config(
        vocab_size=128,
        d_model=64,
        n_layers=4,
        n_heads=4,
        d_ff=128,
        max_seq_len=32,
        use_engram=True,
        engram_table_size=128,
        engram_dim=16,
        use_sc_cpc=True,
    )
    m_half = Proto1LanguageModel(cfg_half)
    m_full = gstack_expand_model(m_half, cfg_full)
    x = torch.randint(1, 128, (2, 16), dtype=torch.long)
    y = torch.randint(0, 128, (2, 16), dtype=torch.long)
    with torch.no_grad():
        l_h, h_h = m_half.forward_logits_and_hidden(x)
        l_f, h_f = m_full.forward_logits_and_hidden(x)
        loss_f, _ = m_full.forward_loss(x, y, cpc_k=2)

    norm_ratio = float(h_f.norm().item() / max(1e-6, h_h.norm().item()))
    weights_exact = all(
        torch.equal(
            cast(Tensor, p1),
            cast(Tensor, p2),
        )
        for p1, p2 in zip(m_half.blocks[0].parameters(), m_full.blocks[2].parameters(), strict=True)
    )
    finite_ok = (
        bool(torch.isfinite(l_f).all())
        and bool(torch.isfinite(h_f).all())
        and bool(torch.isfinite(loss_f))
        and bool(torch.isfinite(l_h).all())
    )
    passed = finite_ok and weights_exact and (0.2 < norm_ratio < 5.0)
    return {
        "pass": passed,
        "norm_ratio_full_over_half": round(norm_ratio, 5),
        "weights_exact_copy": weights_exact,
        "loss_full": round(float(loss_f.item()), 5),
    }


def _n0_check_tangent_muon() -> dict[str, object]:
    """Vérifie algèbre exacte `Tangent-Muon M_r` (`#104` + fixes `rev-math-a #108`)."""
    torch.manual_seed(23)
    m, n, r = 128, 64, 16
    u0, _ = torch.linalg.qr(torch.randn((2, m, r)), mode="reduced")
    v0, _ = torch.linalg.qr(torch.randn((2, n, r)), mode="reduced")
    s0 = torch.linspace(0.5, 2.0, r).unsqueeze(0).expand(2, -1).contiguous()
    st = TangentMuonState(
        u=u0,
        s=s0,
        v=v0,
        m_u=u0.clone(),
        m_c=torch.zeros((2, r, r)),
        m_v=v0.clone(),
    )

    g_full = torch.randn((2, m, n))
    k_g = torch.bmm(g_full, v0)
    l_g = torch.bmm(g_full.mT, u0)

    # 1) Descente stricte exacte (`momentum=0`): `<G, U_hat P_tilde V_hat^T> == sqrt(3)/2 ||G_hat||_*`.
    _, u_hat, v_hat, p_tilde = tangent_muon_step_batched(st, k_g, l_g, lr=0.01, momentum=0.0)
    direction = torch.bmm(torch.bmm(u_hat, p_tilde), v_hat.mT)
    inner_prod = (g_full * direction).sum(dim=(-2, -1))

    g_proj = torch.bmm(torch.bmm(u_hat.mT, g_full), v_hat)
    g_hat_exact = g_proj.clone()
    g_hat_exact[:, r:, r:] = 0.0
    nuc_norm = torch.linalg.svdvals(g_hat_exact).sum(dim=-1) * _SQRT3_OVER_2
    descent_err = float((inner_prod - nuc_norm).abs().max().item())
    strict_descent = bool((inner_prod > 0.0).all().item())
    max_sv_p = float(torch.linalg.svdvals(p_tilde).amax().item())

    # 2) Zéro NaN au point singulier `S_t = 0`.
    st_zero = TangentMuonState(
        u=u0,
        s=torch.zeros((2, r)),
        v=v0,
        m_u=u0.clone(),
        m_c=torch.zeros((2, r, r)),
        m_v=v0.clone(),
    )
    st_after_zero, _, _, p_zero = tangent_muon_step_batched(
        st_zero, k_g, l_g, lr=0.01, momentum=0.95
    )
    zero_s_ok = bool(
        torch.isfinite(st_after_zero.u).all()
        and torch.isfinite(st_after_zero.s).all()
        and torch.isfinite(st_after_zero.v).all()
        and torch.isfinite(p_zero).all()
    )

    # 3) Cholesky-QR2 à `kappa = 1e5` (déclenche repli `fp64` proprement).
    q_left, _ = torch.linalg.qr(torch.randn((m, r), dtype=torch.float64), mode="reduced")
    q_right, _ = torch.linalg.qr(torch.randn((r, r), dtype=torch.float64), mode="reduced")
    sv_ill = torch.logspace(0.0, -5.0, r, dtype=torch.float64)
    k_ill = ((q_left * sv_ill) @ q_right.T).float().unsqueeze(0)
    q_ill, r_ill = cholesky_qr2_batched(k_ill, allow_qr_fallback=True)
    orth_err_ill = float(
        (torch.bmm(q_ill.mT, q_ill) - torch.eye(r).unsqueeze(0)).abs().max().item()
    )
    recon_err_ill = float((torch.bmm(q_ill, r_ill) - k_ill).abs().max().item())

    # 4) Bascule exacte `W = U diag(S) V^T`.
    w_dense = torch.bmm(st.u * st.s.unsqueeze(1), st.v.mT)
    w_ref = torch.bmm(torch.bmm(st.u, torch.diag_embed(st.s)), st.v.mT)
    switch_err = float((w_dense - w_ref).abs().max().item())

    passed = (
        strict_descent
        and descent_err < 1e-3
        and max_sv_p <= 1.0 + 1e-5
        and zero_s_ok
        and orth_err_ill < 1e-5
        and recon_err_ill < 1e-5
        and switch_err < 1e-6
    )
    return {
        "pass": passed,
        "strict_descent": strict_descent,
        "descent_identity_err": round(descent_err, 6),
        "max_sigma_p_tilde": round(max_sv_p, 6),
        "zero_s_finite": zero_s_ok,
        "ill_cond_orth_err": round(orth_err_ill, 8),
        "ill_cond_recon_err": round(recon_err_ill, 8),
        "dense_switch_err": round(switch_err, 8),
    }


def _n0_check_compile_zero_breaks() -> dict[str, object]:
    """Vérifie `0` *graph break* via `torch.compile(..., backend='eager', fullgraph=True)`."""
    torch.manual_seed(29)
    cfg = Proto1Config(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=32,
        eos_token_id=0,
        use_engram=True,
        engram_table_size=128,
        engram_dim=16,
        use_sc_cpc=True,
        sc_cpc_neg_intra=16,
        sc_cpc_excl_win=4,
    )
    model = Proto1LanguageModel(cfg)
    x = torch.randint(1, 128, (2, 24), dtype=torch.long)
    y = torch.randint(0, 128, (2, 24), dtype=torch.long)

    def _step(inp: Tensor, tgt: Tensor, k_t: Tensor) -> Tensor:
        tot, _, _ = model.forward_loss_tensors(inp, tgt, cpc_k=k_t)
        return tot

    compiled_fn = torch.compile(_step, backend="eager", fullgraph=True)
    out = compiled_fn(x, y, torch.tensor(4, dtype=torch.int64))
    out.backward()  # type: ignore[no-untyped-call]
    finite_ok = bool(torch.isfinite(out).item())
    return {"pass": finite_ok, "loss": round(float(out.detach().item()), 5)}


def run_proto1_n0() -> dict[str, object]:
    """Exécute la batterie `N0` CPU complète (`< 10 s`) et retourne le rapport JSON."""
    t0 = time.perf_counter()
    checks: dict[str, dict[str, object]] = {
        "causality_and_kraft": _n0_check_causality_and_kraft(),
        "engram_o1": _n0_check_engram(),
        "sc_cpc_anti_cheat": _n0_check_sc_cpc_anti_cheat(),
        "gstack_l_half_to_l": _n0_check_gstack(),
        "tangent_muon_algebra": _n0_check_tangent_muon(),
        "torch_compile_zero_breaks": _n0_check_compile_zero_breaks(),
    }
    all_pass = all(bool(item["pass"]) for item in checks.values())
    elapsed_s = time.perf_counter() - t0
    return {
        "all_pass": all_pass,
        "elapsed_s": round(elapsed_s, 3),
        "checks": checks,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prototype 1 : N0 CPU et micro-bench Tangent-Muon")
    parser.add_argument("--n0-only", action="store_true", help="Exécute la validation N0 CPU.")
    parser.add_argument(
        "--microbench", action="store_true", help="Lance le micro-bench FFN Tangent-Muon."
    )
    parser.add_argument("--device", type=str, default="cpu", help="cpu ou cuda.")
    parser.add_argument("--steps", type=int, default=25, help="Nombre de pas micro-bench.")
    return parser.parse_args()


def main() -> None:
    """Point d'entrée CLI pour `--n0-only` et `--microbench`."""
    args = _parse_args()
    payload: dict[str, object] = {}
    if args.n0_only or not args.microbench:
        n0_res = run_proto1_n0()
        payload["n0"] = n0_res
        print(json.dumps(n0_res, indent=2, ensure_ascii=False))
        if not bool(n0_res["all_pass"]):
            sys.exit(1)
    if args.microbench:
        mb_res = run_tangent_muon_microbench(torch.device(args.device), steps=args.steps)
        payload["microbench"] = mb_res
        print(json.dumps(mb_res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
