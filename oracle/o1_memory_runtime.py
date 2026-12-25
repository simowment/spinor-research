"""Runtime d'inférence O(1) drop-in (`Ring-KV + Bayes_2L + TTT-FK + OpenCode`).

Réutilise strictement les primitives validées du dépôt sans duplication :
  - `BayesProbationMemory2L` (`oracle/bench_n2_unified.py`)
  - `Proto1LanguageModel`, `Proto1Config`, `Relu2TransformerBlock` (`oracle/proto1_fast_latent.py`)
  - `ModernTransformerBlock`, `_apply_rope`, `_rope_cache` (`oracle/bench_prose_duel_gpu.py`)
  - `OpenCodeToolRuntime`, `PersistentOpenCodeAgent`, `create_opencode_openai_server`
    (`oracle/opencode_harness.py`)

Composants :
  - `RingKvCache` : cache KV en anneau à mémoire strictement constante O(1) par couche
    (conserve `n_sinks` premiers tokens + `window_size` derniers tokens), compatible HF.
  - `TttFkAdapter` : adaptation préquentielle 1-passe `TTT-FK` (`reviews/shannon_aistudio_swarm.md`
    §4.2, zéro decay sur `M`, oubli `gamma_n` sur `Sigma` seul, `Fixed-Share` découplé `Kraft = 1`).
  - `forward_step_with_ring_kv` : passe incrémentale `O(1)` pour `Proto1LanguageModel`
    (sans recalculer le préfixe à chaque token).
  - `O1AgentRuntime` : unifie `RingKvCache` + `BayesProbationMemory2L` + `TttFkAdapter` +
    interface `generate_turn(context: str) -> str` branchable sur OpenCode.

Vérification N0 :
    uv run --project oracle python -u oracle/o1_memory_runtime.py --n0-only
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle.bench_n2_unified import BayesProbationMemory2L
from oracle.bench_prose_duel_gpu import ModernTransformerBlock, _apply_rope
from oracle.opencode_harness import OpenCodeToolRuntime, PersistentOpenCodeAgent
from oracle.proto1_fast_latent import (
    Proto1Config,
    Proto1LanguageModel,
    Relu2TransformerBlock,
    _sample_next_token_nucleus,
)


# ============================================================================
# 1. Cache KV anneau O(1) (attention sinks + fenêtre glissante)
# ============================================================================
@dataclass
class _LayerRingBuffer:
    """Tampon anneau pré-alloué pour une couche `(k_sinks, v_sinks, k_win, v_win)`."""

    k_sinks: Tensor
    v_sinks: Tensor
    k_win: Tensor
    v_win: Tensor
    sink_len: int = 0
    win_len: int = 0
    win_pos: int = 0
    seen_tokens: int = 0


class RingKvCache:
    """Cache KV anneau à mémoire strictement constante `O(1)` par couche.

    Conserve toujours les `n_sinks` premiers tokens (attention sinks) suivis des
    `window_size` derniers tokens dans l'ordre chronologique exact. La mémoire
    allouée est bornée par `[B, H, n_sinks + window_size, d_h]` par couche, même
    pour `T = 1_000_000`.
    """

    def __init__(self, n_sinks: int = 4, window_size: int = 256) -> None:
        if n_sinks < 0:
            raise ValueError(f"n_sinks doit être >= 0, reçu {n_sinks}")
        if window_size < 1:
            raise ValueError(f"window_size doit être >= 1, reçu {window_size}")
        self.n_sinks = n_sinks
        self.window_size = window_size
        self._layers: dict[int, _LayerRingBuffer] = {}

    @property
    def total_seen_tokens(self) -> int:
        """Nombre maximal de tokens observés par couche depuis la création ou le reset."""
        if not self._layers:
            return 0
        return max(buf.seen_tokens for buf in self._layers.values())

    def layer_seen_tokens(self, layer_idx: int) -> int:
        """Retourne le nombre de tokens observés par la couche `layer_idx`."""
        buf = self._layers.get(layer_idx)
        return 0 if buf is None else buf.seen_tokens

    def reset(self) -> None:
        """Réinitialise intégralement le cache KV."""
        self._layers.clear()

    def _allocate_layer(self, layer_idx: int, k_new: Tensor, v_new: Tensor) -> _LayerRingBuffer:
        bsz, n_heads, _, d_head = k_new.shape
        device, dtype = k_new.device, k_new.dtype
        buf = _LayerRingBuffer(
            k_sinks=torch.empty((bsz, n_heads, self.n_sinks, d_head), device=device, dtype=dtype),
            v_sinks=torch.empty(
                (bsz, n_heads, self.n_sinks, d_head), device=device, dtype=v_new.dtype
            ),
            k_win=torch.empty((bsz, n_heads, self.window_size, d_head), device=device, dtype=dtype),
            v_win=torch.empty(
                (bsz, n_heads, self.window_size, d_head), device=device, dtype=v_new.dtype
            ),
        )
        self._layers[layer_idx] = buf
        return buf

    def _materialize_layer(self, buf: _LayerRingBuffer) -> tuple[Tensor, Tensor]:
        parts_k: list[Tensor] = []
        parts_v: list[Tensor] = []
        if buf.sink_len > 0:
            parts_k.append(buf.k_sinks[:, :, : buf.sink_len, :])
            parts_v.append(buf.v_sinks[:, :, : buf.sink_len, :])
        if buf.win_len > 0:
            if buf.win_len < self.window_size or buf.win_pos == 0:
                parts_k.append(buf.k_win[:, :, : buf.win_len, :])
                parts_v.append(buf.v_win[:, :, : buf.win_len, :])
            else:
                parts_k.append(buf.k_win[:, :, buf.win_pos :, :])
                parts_k.append(buf.k_win[:, :, : buf.win_pos, :])
                parts_v.append(buf.v_win[:, :, buf.win_pos :, :])
                parts_v.append(buf.v_win[:, :, : buf.win_pos, :])
        k_out = parts_k[0] if len(parts_k) == 1 else torch.cat(parts_k, dim=2)
        v_out = parts_v[0] if len(parts_v) == 1 else torch.cat(parts_v, dim=2)
        return k_out, v_out

    def update(self, layer_idx: int, k_new: Tensor, v_new: Tensor) -> tuple[Tensor, Tensor]:
        """Insère `(k_new, v_new)` `[B, H, L, d_h]` et retourne la vue chronologique `O(1)`."""
        if layer_idx < 0:
            raise ValueError(f"layer_idx doit être >= 0, reçu {layer_idx}")
        if k_new.ndim != 4 or v_new.ndim != 4:
            raise ValueError(
                f"k_new et v_new doivent être 4D [B, H, L, d_h], reçu {tuple(k_new.shape)} et {tuple(v_new.shape)}"
            )
        if k_new.shape != v_new.shape:
            raise ValueError(
                f"Formes incompatibles entre k_new {tuple(k_new.shape)} et v_new {tuple(v_new.shape)}"
            )

        buf = self._layers.get(layer_idx)
        if buf is None:
            buf = self._allocate_layer(layer_idx, k_new, v_new)
        else:
            expected_b, expected_h, _, expected_d = buf.k_win.shape
            if (k_new.shape[0], k_new.shape[1], k_new.shape[3]) != (
                expected_b,
                expected_h,
                expected_d,
            ):
                raise ValueError(
                    f"Forme (B, H, d_h) incompatible pour la couche {layer_idx} : "
                    f"{(k_new.shape[0], k_new.shape[1], k_new.shape[3])} != "
                    f"{(expected_b, expected_h, expected_d)}"
                )

        seq_len = int(k_new.shape[2])
        if seq_len == 0:
            return self._materialize_layer(buf)

        buf.seen_tokens += seq_len
        cursor = 0

        # 1. Remplit les attention sinks jusqu'à `n_sinks`.
        if buf.sink_len < self.n_sinks:
            take = min(self.n_sinks - buf.sink_len, seq_len)
            end_s = buf.sink_len + take
            buf.k_sinks[:, :, buf.sink_len : end_s, :].copy_(k_new[:, :, :take, :])
            buf.v_sinks[:, :, buf.sink_len : end_s, :].copy_(v_new[:, :, :take, :])
            buf.sink_len = end_s
            cursor = take

        # 2. Écrit le reste dans l'anneau circulaire de capacité `window_size`.
        rem_len = seq_len - cursor
        if rem_len > 0:
            if rem_len >= self.window_size:
                k_tail = k_new[:, :, -self.window_size :, :]
                v_tail = v_new[:, :, -self.window_size :, :]
                buf.k_win.copy_(k_tail)
                buf.v_win.copy_(v_tail)
                buf.win_len = self.window_size
                buf.win_pos = 0
            else:
                k_rem = k_new[:, :, cursor:, :]
                v_rem = v_new[:, :, cursor:, :]
                first = min(self.window_size - buf.win_pos, rem_len)
                buf.k_win[:, :, buf.win_pos : buf.win_pos + first, :].copy_(k_rem[:, :, :first, :])
                buf.v_win[:, :, buf.win_pos : buf.win_pos + first, :].copy_(v_rem[:, :, :first, :])
                second = rem_len - first
                if second > 0:
                    buf.k_win[:, :, :second, :].copy_(k_rem[:, :, first:, :])
                    buf.v_win[:, :, :second, :].copy_(v_rem[:, :, first:, :])
                buf.win_pos = (buf.win_pos + rem_len) % self.window_size
                buf.win_len = min(self.window_size, buf.win_len + rem_len)

        return self._materialize_layer(buf)

    def memory_bytes(self) -> int:
        """Retourne l'empreinte mémoire exacte en octets de tous les tampons anneaux alloués."""
        total = 0
        for buf in self._layers.values():
            total += buf.k_sinks.numel() * buf.k_sinks.element_size()
            total += buf.v_sinks.numel() * buf.v_sinks.element_size()
            total += buf.k_win.numel() * buf.k_win.element_size()
            total += buf.v_win.numel() * buf.v_win.element_size()
        return total

    def to_hf_cache_tuples(self) -> tuple[tuple[Tensor, Tensor], ...]:
        """Exporte le cache au format HuggingFace `past_key_values` (`tuple[(K, V), ...]`)."""
        return tuple(
            self._materialize_layer(self._layers[idx]) for idx in sorted(self._layers.keys())
        )

    @classmethod
    def from_hf_cache_tuples(
        cls,
        past_key_values: Sequence[tuple[Tensor, Tensor]],
        *,
        n_sinks: int = 4,
        window_size: int = 256,
    ) -> RingKvCache:
        """Reconstruit un `RingKvCache` borné depuis des tuples HuggingFace `past_key_values`."""
        cache = cls(n_sinks=n_sinks, window_size=window_size)
        for layer_idx, (k_t, v_t) in enumerate(past_key_values):
            cache.update(layer_idx, k_t, v_t)
        return cache


# ============================================================================
# 2. Adaptateur préquentiel 1-passe TTT-FK (reviews/shannon_aistudio_swarm.md §4.2)
# ============================================================================
class TttFkAdapter:
    """Adaptateur préquentiel `TTT-FK` d'échelle `L = 1` à état `O(1)` (`Kraft = 1` exact).

    Garantit (`reviews/shannon_aistudio_swarm.md` §4.2) :
      - Zéro oubli / decay sur la mémoire associative `M` (`[V, D]`).
      - Oubli `gamma_n` appliqué exclusivement à la covariance `Sigma` (`[D, D]`).
      - Mélange `Fixed-Share` découplé `gamma_fs` (`Kraft = 1`, taxe stationnaire
        `<= -log2(1 - gamma_fs/2) = 0.0036` bit/tok lorsque `pi` est bas).
      - Mise à jour causale normalisée par multiplicité (`m_caus`, `m_tot`).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        *,
        alpha: float = 0.20,
        gamma_n: float = 0.02,
        gamma_fs: float = 0.005,
        pi_init: float | None = None,
        eps: float = 1e-8,
        device: torch.device | str = "cpu",
    ) -> None:
        if vocab_size < 2:
            raise ValueError(f"vocab_size doit être >= 2, reçu {vocab_size}")
        if d_model < 1:
            raise ValueError(f"d_model doit être >= 1, reçu {d_model}")
        if alpha <= 0.0:
            raise ValueError(f"alpha doit être > 0, reçu {alpha}")
        if not (0.0 <= gamma_n < 1.0):
            raise ValueError(f"gamma_n doit être dans [0, 1), reçu {gamma_n}")
        if not (0.0 < gamma_fs < 1.0):
            raise ValueError(f"gamma_fs doit être dans (0, 1), reçu {gamma_fs}")
        if eps <= 0.0:
            raise ValueError(f"eps doit être > 0, reçu {eps}")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.alpha = float(alpha)
        self.gamma_n = float(gamma_n)
        self.gamma_fs = float(gamma_fs)
        self.eps = float(eps)
        self.pi_init = float(gamma_fs * 0.5 if pi_init is None else pi_init)
        if not (0.0 < self.pi_init < 1.0):
            raise ValueError(f"pi_init doit être dans (0, 1), reçu {self.pi_init}")

        self.device = torch.device(device)
        self.m = torch.zeros((vocab_size, d_model), dtype=torch.float32, device=self.device)
        self.sigma = torch.zeros((d_model, d_model), dtype=torch.float32, device=self.device)
        self.pi: float = self.pi_init

    def reset_doc(self, *, reset_sigma: bool = True, reset_pi: bool = True) -> None:
        """Réinitialise explicitement `M` (et optionnellement `Sigma` / `pi`) entre documents."""
        self.m.zero_()
        if reset_sigma:
            self.sigma.zero_()
        if reset_pi:
            self.pi = self.pi_init

    def _normalize_phi(self, phi: Tensor) -> Tensor:
        phi_f = phi.to(device=self.device, dtype=torch.float32)
        return F.normalize(phi_f, p=2.0, dim=-1, eps=self.eps)

    def _compute_n_exc(self, phi_norm: Tensor, m_caus: Tensor) -> Tensor:
        # phi_i^T Sigma phi_i - tr(Sigma)/D, tronqué à >= 0, puis + m_caus_i.
        sigma_phi = phi_norm @ self.sigma
        diag_term = (sigma_phi * phi_norm).sum(dim=-1)
        tr_over_d = torch.trace(self.sigma) / float(self.d_model)
        return torch.clamp(diag_term - tr_over_d, min=0.0) + m_caus

    def _update_pi_scalar(self, p_slow_x: float, p_fast_x: float) -> float:
        p_mix_x = (1.0 - self.pi) * p_slow_x + self.pi * p_fast_x
        denom = max(p_mix_x, self.eps)
        self.pi = (1.0 - self.gamma_fs) * (self.pi * p_fast_x / denom) + 0.5 * self.gamma_fs
        self.pi = min(1.0 - self.eps, max(self.eps, self.pi))
        return self.pi

    @torch.no_grad()
    def predict_and_update_chunk(
        self,
        z_slow: Tensor,
        phi: Tensor,
        targets: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Prédit un chunk causal `C <= 32` (`Kraft = 1`) et met à jour `(M, Sigma, pi)`.

        Accepte `z_slow` de forme `[C, V]` et `phi` de forme `[C, D]`. Si `targets` (`[C]`)
        est fourni, exécute la correction intra-chunk causale normalisée par multiplicité
        (`m_caus`, `m_tot`), la mise à jour `Fixed-Share` séquentielle de `pi`, puis met à
        jour `M` (zéro decay) et `Sigma` (oubli `gamma_n`).
        """
        if z_slow.ndim != 2 or phi.ndim != 2:
            raise ValueError(
                f"z_slow [C, V] et phi [C, D] doivent être 2D, reçu {tuple(z_slow.shape)} et {tuple(phi.shape)}"
            )
        c_len, v_sz = int(z_slow.shape[0]), int(z_slow.shape[1])
        if (
            v_sz != self.vocab_size
            or int(phi.shape[0]) != c_len
            or int(phi.shape[1]) != self.d_model
        ):
            raise ValueError(
                f"Dimensions incompatibles : attendu C×{self.vocab_size} et C×{self.d_model}, "
                f"reçu {tuple(z_slow.shape)} et {tuple(phi.shape)}"
            )
        if c_len == 0:
            empty = torch.empty((0, self.vocab_size), dtype=torch.float32, device=self.device)
            return empty, {"pi_end": self.pi, "mean_nll_bits": 0.0, "kraft_err": 0.0}

        z_s = z_slow.to(device=self.device, dtype=torch.float32)
        phi_n = self._normalize_phi(phi)
        p_slow = F.softmax(z_s, dim=-1)

        gram = phi_n @ phi_n.T
        g_caus = torch.tril(gram, diagonal=-1)
        m_caus = g_caus.pow(2).sum(dim=1)
        m_tot = gram.pow(2).sum(dim=1).clamp_min(1.0)
        n_exc = self._compute_n_exc(phi_n, m_caus)

        z0 = z_s + phi_n @ self.m.T
        p0 = F.softmax(z0, dim=-1)

        if targets is None:
            p_mix = (1.0 - self.pi) * p_slow + self.pi * p0
            kraft_err = float((p_mix.sum(dim=-1) - 1.0).abs().max().item())
            return p_mix, {
                "pi_end": self.pi,
                "mean_nll_bits": 0.0,
                "kraft_err": kraft_err,
            }

        tgt = targets.to(device=self.device, dtype=torch.long).reshape(-1)
        if tgt.numel() != c_len:
            raise ValueError(f"targets doit contenir {c_len} éléments, reçu {tgt.numel()}")

        one_hot = F.one_hot(tgt, num_classes=self.vocab_size).to(dtype=torch.float32)
        denom0 = (n_exc.unsqueeze(-1) * p0 + self.alpha * m_tot.unsqueeze(-1)).clamp_min(self.eps)
        delta0 = (one_hot - p0) / denom0

        z1 = z0 + g_caus @ delta0
        p1 = F.softmax(z1, dim=-1)

        # Mélange Fixed-Share strictement causal token par token sur le chunk.
        p_mix_rows: list[Tensor] = []
        nll_bits_sum = 0.0
        for i in range(c_len):
            p_mix_i = (1.0 - self.pi) * p_slow[i] + self.pi * p1[i]
            p_mix_rows.append(p_mix_i)
            x_i = int(tgt[i].item())
            p_slow_x = float(p_slow[i, x_i].item())
            p_fast_x = float(p1[i, x_i].item())
            p_mix_x = max(float(p_mix_i[x_i].item()), self.eps)
            nll_bits_sum += -math.log2(p_mix_x)
            self._update_pi_scalar(p_slow_x, p_fast_x)

        p_mix = torch.stack(p_mix_rows, dim=0)

        # Mise à jour sans biais sur M (zéro decay sur M) et oubli gamma_n sur Sigma seul.
        denom1 = (n_exc.unsqueeze(-1) * p1 + self.alpha * m_tot.unsqueeze(-1)).clamp_min(self.eps)
        delta1 = (one_hot - p1) / denom1
        self.m.add_(delta1.T @ phi_n)
        self.sigma.mul_((1.0 - self.gamma_n) ** c_len).add_(phi_n.T @ phi_n)

        kraft_err = float((p_mix.sum(dim=-1) - 1.0).abs().max().item())
        return p_mix, {
            "pi_end": self.pi,
            "mean_nll_bits": nll_bits_sum / float(c_len),
            "kraft_err": kraft_err,
        }

    @torch.no_grad()
    def predict_next_probs(self, z_slow_1: Tensor, phi_1: Tensor) -> Tensor:
        """Retourne la distribution calibrée `Kraft = 1` pour le prochain token (mode stream)."""
        squeeze = z_slow_1.ndim == 1
        z_s = z_slow_1.to(device=self.device, dtype=torch.float32)
        phi_n = self._normalize_phi(phi_1)
        if squeeze:
            z_s = z_s.unsqueeze(0)
            phi_n = phi_n.unsqueeze(0)
        p_slow = F.softmax(z_s, dim=-1)
        z_fast = z_s + phi_n @ self.m.T
        p_fast = F.softmax(z_fast, dim=-1)
        p_mix = (1.0 - self.pi) * p_slow + self.pi * p_fast
        return p_mix.squeeze(0) if squeeze else p_mix

    @torch.no_grad()
    def observe_token(
        self,
        phi_1: Tensor,
        token_id: int,
        p_slow_1: Tensor,
        p_fast_1: Tensor,
    ) -> None:
        """Met à jour `(M, Sigma, pi)` en ligne après observation d'un seul token."""
        if not (0 <= token_id < self.vocab_size):
            raise ValueError(f"token_id hors bornes [0, {self.vocab_size}) : {token_id}")
        phi_n = self._normalize_phi(phi_1).reshape(1, self.d_model)
        p_slow_v = p_slow_1.to(device=self.device, dtype=torch.float32).reshape(self.vocab_size)
        p_fast_v = p_fast_1.to(device=self.device, dtype=torch.float32).reshape(self.vocab_size)

        p_slow_x = float(p_slow_v[token_id].item())
        p_fast_x = float(p_fast_v[token_id].item())

        n_exc = float(self._compute_n_exc(phi_n, phi_n.new_zeros((1,))).item())
        self._update_pi_scalar(p_slow_x, p_fast_x)

        delta1 = -p_fast_v.clone()
        delta1[token_id] += 1.0
        denom1 = (n_exc * p_fast_v + self.alpha).clamp_min(self.eps)
        delta1 = delta1 / denom1

        self.m.add_(torch.outer(delta1, phi_n.squeeze(0)))
        self.sigma.mul_(1.0 - self.gamma_n).add_(phi_n.T @ phi_n)


# ============================================================================
# 3. Passe incrémentale O(1) avec RingKvCache pour Proto1LanguageModel
# ============================================================================
def _causal_ring_mask(
    q_len: int,
    kv_len: int,
    *,
    device: torch.device,
) -> Tensor:
    """Construit le masque booléen causal pour `q_len` nouveaux tokens face à `kv_len` clés."""
    prefix_len = kv_len - q_len
    q_idx = torch.arange(q_len, device=device).unsqueeze(1)
    k_idx = torch.arange(kv_len, device=device).unsqueeze(0)
    return k_idx <= (prefix_len + q_idx)


def _block_step_with_ring_kv(
    block: ModernTransformerBlock | Relu2TransformerBlock,
    layer_idx: int,
    x: Tensor,
    cos_q: Tensor,
    sin_q: Tensor,
    ring_kv: RingKvCache,
) -> Tensor:
    """Exécute un bloc Transformer de `Proto1LanguageModel` en utilisant `RingKvCache`."""
    bsz, q_len, d_m = x.shape
    h = block.norm1(x)
    q = block.q_norm(block.w_q(h).view(bsz, q_len, block.n_heads, block.d_head)).transpose(1, 2)
    k = block.k_norm(block.w_k(h).view(bsz, q_len, block.n_heads, block.d_head)).transpose(1, 2)
    v = block.w_v(h).view(bsz, q_len, block.n_heads, block.d_head).transpose(1, 2)
    # RoPE appliqué avant stockage afin que chaque clé conserve sa rotation absolue.
    q = _apply_rope(q, cos_q, sin_q)
    k = _apply_rope(k, cos_q, sin_q)

    k_all, v_all = ring_kv.update(layer_idx, k, v)
    kv_len = int(k_all.shape[2])

    if q_len == 1:
        attn_out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
    elif kv_len == q_len:
        attn_out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
    else:
        mask = _causal_ring_mask(q_len, kv_len, device=x.device)
        attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)

    x = x + block.w_o(attn_out.transpose(1, 2).reshape(bsz, q_len, d_m))
    h2 = block.norm2(x)
    if isinstance(block, ModernTransformerBlock):
        out: Tensor = x + block.ff_down(F.silu(block.ff_gate(h2)) * block.ff_up(h2))
        return out
    act = F.relu(block.ff_up(h2))
    out_r: Tensor = x + block.ff_down(act * act)
    return out_r


def forward_step_with_ring_kv(
    model: Proto1LanguageModel,
    token_ids: Tensor,
    ring_kv: RingKvCache,
    pos_offset: int,
    *,
    disable_engram: bool = False,
) -> tuple[Tensor, Tensor]:
    """Passe avant incrémentale `O(1)` pour `Proto1LanguageModel` avec `RingKvCache`.

    Retourne `(logits [B, L, V], hidden_normed [B, L, D])`. Lorsque `pos_offset + L`
    ne dépasse pas `n_sinks + window_size` (et sans table `Engram` coupée), les sorties
    coïncident exactement avec la passe dense `model.forward_logits_and_hidden`.
    """
    if token_ids.ndim != 2:
        raise ValueError(f"token_ids doit être 2D [B, L], reçu shape {tuple(token_ids.shape)}")
    q_len = int(token_ids.shape[1])
    total_len = pos_offset + q_len
    h = model.emb(token_ids)
    if model.engram is not None and not disable_engram:
        h = h + model.engram(token_ids, target_dtype=h.dtype)

    cos_full, sin_full = model._get_rope(max(1, total_len), token_ids.device)
    cos_q = cos_full[:, :, pos_offset:total_len, :]
    sin_q = sin_full[:, :, pos_offset:total_len, :]

    for idx, blk in enumerate(model.blocks):
        assert isinstance(blk, (ModernTransformerBlock, Relu2TransformerBlock))
        h = _block_step_with_ring_kv(blk, idx, h, cos_q, sin_q, ring_kv)

    h_normed: Tensor = model.norm_f(h)
    logits: Tensor = model.head(h_normed)
    return logits, h_normed


# ============================================================================
# 4. Runtime unifié O1AgentRuntime (Ring-KV + Bayes_2L + TTT-FK + OpenCode)
# ============================================================================
def _default_byte_encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def _default_byte_decode(ids: Sequence[int]) -> str:
    return bytes(int(i) & 0xFF for i in ids).decode("utf-8", errors="replace")


class O1AgentRuntime:
    """Runtime d'agent `O(1)` combinant `RingKvCache`, `BayesProbationMemory2L` et `TttFkAdapter`.

    Directement branchable sur `create_opencode_openai_server(runtime.generate_turn)` et
    `PersistentOpenCodeAgent(tool_runtime).run(goal, runtime.generate_turn)`.
    """

    def __init__(
        self,
        model: Proto1LanguageModel,
        *,
        encode_fn: Callable[[str], list[int]] | None = None,
        decode_fn: Callable[[Sequence[int]], str] | None = None,
        n_sinks: int = 4,
        window_size: int = 256,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 0.9,
        ttt_alpha: float = 0.20,
        ttt_gamma_n: float = 0.02,
        ttt_gamma_fs: float = 0.005,
        memory_probation_cap: int = 128,
        memory_sim_threshold: float = 0.65,
        memory_promote_log_bf: float = 1.0,
        memory_n_classes: int = 256,
        use_ttt: bool = True,
    ) -> None:
        self.model = model
        self.device = next(model.parameters()).device
        self.encode_fn = encode_fn if encode_fn is not None else _default_byte_encode
        self.decode_fn = decode_fn if decode_fn is not None else _default_byte_decode
        self.max_new_tokens = max(0, max_new_tokens)
        self.temperature = temperature
        self.top_p = top_p
        self.use_ttt = use_ttt

        self.ring_kv = RingKvCache(n_sinks=n_sinks, window_size=window_size)
        self.ttt = TttFkAdapter(
            vocab_size=model.vocab_size,
            d_model=model.cfg.d_model,
            alpha=ttt_alpha,
            gamma_n=ttt_gamma_n,
            gamma_fs=ttt_gamma_fs,
            device=self.device,
        )
        self.memory = BayesProbationMemory2L(
            probation_cap=memory_probation_cap,
            sim_threshold=memory_sim_threshold,
            promote_log_bf=memory_promote_log_bf,
            n_classes=memory_n_classes,
            two_level=True,
        )

    def reset_session(self) -> None:
        """Réinitialise le cache KV anneau et la mémoire rapide `TTT-FK` de session."""
        self.ring_kv.reset()
        self.ttt.reset_doc(reset_sigma=True, reset_pi=True)

    def remember_fact(self, key: np.ndarray, val: int, *, one_shot: bool = True) -> None:
        """Écrit un fait dans `BayesProbationMemory2L` (1-shot confirmé ou flux probabiliste)."""
        self.memory.observe(key, val)
        if one_shot:
            # Une confirmation immédiate promeut le fait sans modifier la probation `Noisy TV`.
            self.memory.observe(key, val)

    def recall_fact(self, key: np.ndarray) -> tuple[int | None, float]:
        """Rappelle la valeur associée la plus proche depuis la mémoire promue `Bayes_2L`."""
        return self.memory.query(key)

    @torch.no_grad()
    def generate_turn(self, context: str) -> str:
        """Génère un tour OpenCode en `O(1)` KV avec adaptation en ligne `TTT-FK`."""
        was_training = self.model.training
        self.model.eval()
        try:
            prompt_ids = self.encode_fn(context)
            if not prompt_ids:
                prompt_ids = [0]
            prompt_ids = [max(0, min(self.model.vocab_size - 1, int(t))) for t in prompt_ids]

            # Réinitialise le KV pour traiter ce tour proprement tout en gardant `memory`.
            self.ring_kv.reset()
            self.ttt.reset_doc(reset_sigma=True, reset_pi=True)

            inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            logits_p, hidden_p = forward_step_with_ring_kv(
                self.model, inp, self.ring_kv, pos_offset=0
            )
            pos = len(prompt_ids)

            if self.use_ttt and len(prompt_ids) >= 2:
                # Adaptation préquentielle causale sur le contexte (par chunks <= 32).
                z_ctx = logits_p[0, :-1, :]
                phi_ctx = hidden_p[0, :-1, :]
                tgt_ctx = inp[0, 1:]
                for start in range(0, int(z_ctx.shape[0]), 32):
                    end = min(start + 32, int(z_ctx.shape[0]))
                    self.ttt.predict_and_update_chunk(
                        z_ctx[start:end], phi_ctx[start:end], tgt_ctx[start:end]
                    )

            z_last = logits_p[0, -1, :]
            phi_last = hidden_p[0, -1, :]
            generated: list[int] = []

            for _ in range(self.max_new_tokens):
                if self.use_ttt:
                    p_mix = self.ttt.predict_next_probs(z_last, phi_last)
                    eff_logits = torch.log(p_mix.clamp_min(1e-12)).unsqueeze(0)
                else:
                    eff_logits = z_last.unsqueeze(0)

                next_tok_t = _sample_next_token_nucleus(
                    eff_logits, temperature=self.temperature, top_p=self.top_p
                )
                next_tok = int(next_tok_t.item())
                generated.append(next_tok)

                if self.use_ttt:
                    p_slow_1 = F.softmax(z_last.float(), dim=-1)
                    phi_n = F.normalize(phi_last.float(), p=2.0, dim=-1, eps=1e-8)
                    p_fast_1 = F.softmax(z_last.float() + phi_n @ self.ttt.m.T, dim=-1)
                    self.ttt.observe_token(phi_last, next_tok, p_slow_1, p_fast_1)

                logits_step, hidden_step = forward_step_with_ring_kv(
                    self.model,
                    next_tok_t,
                    self.ring_kv,
                    pos_offset=pos,
                )
                pos += 1
                z_last = logits_step[0, -1, :]
                phi_last = hidden_step[0, -1, :]

            return self.decode_fn(generated)
        finally:
            if was_training:
                self.model.train()


# ============================================================================
# 5. Vérification N0 CPU (< 10 s, zéro GPU, zéro mock)
# ============================================================================
def run_o1_runtime_n0() -> dict[str, object]:
    """Exécute les 3 portes `N0` CPU du runtime `O(1)` (`RingKvCache`, `TTT-FK`, `Bayes_2L + OpenCode`)."""
    t0 = time.perf_counter()
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # Test 1 : RingKvCache O(1) (0 croissance, sinks+fenêtre exacts, HF round-trip)
    # ------------------------------------------------------------------
    n_sinks, win_sz = 4, 256
    bsz, n_heads, d_head = 1, 2, 16
    cache = RingKvCache(n_sinks=n_sinks, window_size=win_sz)
    k_all = torch.randn(bsz, n_heads, 4096, d_head)
    v_all = torch.randn(bsz, n_heads, 4096, d_head)

    k_260, v_260 = cache.update(0, k_all[:, :, :260, :], v_all[:, :, :260, :])
    mem_260 = cache.memory_bytes()
    seen_260 = cache.total_seen_tokens

    k_4096, v_4096 = cache.update(0, k_all[:, :, 260:, :], v_all[:, :, 260:, :])
    mem_4096 = cache.memory_bytes()
    seen_4096 = cache.total_seen_tokens

    expected_k_260 = k_all[:, :, :260, :]
    expected_v_260 = v_all[:, :, :260, :]
    expected_k_4096 = torch.cat((k_all[:, :, :n_sinks, :], k_all[:, :, -win_sz:, :]), dim=2)
    expected_v_4096 = torch.cat((v_all[:, :, :n_sinks, :], v_all[:, :, -win_sz:, :]), dim=2)

    diff_260 = float(
        max(
            (k_260 - expected_k_260).abs().max().item(), (v_260 - expected_v_260).abs().max().item()
        )
    )
    diff_4096 = float(
        max(
            (k_4096 - expected_k_4096).abs().max().item(),
            (v_4096 - expected_v_4096).abs().max().item(),
        )
    )

    hf_tuples = cache.to_hf_cache_tuples()
    cache_rt = RingKvCache.from_hf_cache_tuples(hf_tuples, n_sinks=n_sinks, window_size=win_sz)
    k_rt, v_rt = cache_rt.to_hf_cache_tuples()[0]
    hf_diff = float(max((k_rt - k_4096).abs().max().item(), (v_rt - v_4096).abs().max().item()))

    test1_ok = (
        mem_260 == mem_4096
        and seen_260 == 260
        and seen_4096 == 4096
        and diff_260 == 0.0
        and diff_4096 == 0.0
        and hf_diff == 0.0
        and int(k_4096.shape[2]) == n_sinks + win_sz
    )
    test1: dict[str, object] = {
        "mem_bytes_260": mem_260,
        "mem_bytes_4096": mem_4096,
        "seen_260": seen_260,
        "seen_4096": seen_4096,
        "diff_260": diff_260,
        "diff_4096": diff_4096,
        "hf_roundtrip_diff": hf_diff,
        "pass": test1_ok,
    }

    # ------------------------------------------------------------------
    # Test 2 : TTT-FK exact (Kraft=1, causalité=0.0, rare NLL drop > 5 bits, taxe < 0.02, reset_doc)
    # ------------------------------------------------------------------
    vocab_ttt, dim_ttt = 128, 32
    rare_tok = 7
    ttt = TttFkAdapter(
        vocab_size=vocab_ttt, d_model=dim_ttt, alpha=0.20, gamma_n=0.02, gamma_fs=0.005
    )
    z_base = torch.zeros((16, vocab_ttt), dtype=torch.float32)
    z_base[:, rare_tok] = -10.4  # p_slow(rare) ~ 2^-15 (~15 bits)
    phi_chunk = F.normalize(torch.randn((16, dim_ttt)), p=2.0, dim=-1)
    tgt_a = torch.randint(0, vocab_ttt, (16,), dtype=torch.long)
    tgt_b = tgt_a.clone()
    tgt_b[8:] = (tgt_b[8:] + 13) % vocab_ttt

    p_a, stats_a = ttt.predict_and_update_chunk(z_base, phi_chunk, tgt_a)
    ttt.reset_doc()
    p_b, _ = ttt.predict_and_update_chunk(z_base, phi_chunk, tgt_b)
    causal_leak = float((p_a[:8] - p_b[:8]).abs().max().item())
    kraft_err = float(stats_a["kraft_err"])

    # Chute NLL sur token rare (p_slow exact = 2^-15 = 15.0 bits) avec la même clé phi_rare.
    ttt.reset_doc()
    phi_rare = F.normalize(torch.randn((1, dim_ttt)), p=2.0, dim=-1)
    z_rare = torch.zeros((1, vocab_ttt), dtype=torch.float32)
    z_rare[0, rare_tok] = math.log(float(vocab_ttt - 1)) - 15.0 * math.log(2.0)
    p_slow_r = F.softmax(z_rare[0], dim=-1)

    p_occ1 = ttt.predict_next_probs(z_rare[0], phi_rare[0])
    nll_occ1 = -math.log2(max(float(p_occ1[rare_tok].item()), 1e-12))
    p_fast_1 = F.softmax(z_rare[0] + phi_rare[0] @ ttt.m.T, dim=-1)
    ttt.observe_token(phi_rare[0], rare_tok, p_slow_r, p_fast_1)

    # 2e occurrence : p_fast chute immédiatement > 5 bits et propulse Fixed-Share pi.
    p_fast_2 = F.softmax(z_rare[0] + phi_rare[0] @ ttt.m.T, dim=-1)
    nll_fast_occ2 = -math.log2(max(float(p_fast_2[rare_tok].item()), 1e-12))
    rare_pfast_drop_occ2 = nll_occ1 - nll_fast_occ2
    ttt.observe_token(phi_rare[0], rare_tok, p_slow_r, p_fast_2)
    pi_after_occ2 = ttt.pi

    # 3e occurrence : p_mix bénéficie à la fois de M et de pi -> chute > 10 bits.
    p_occ3 = ttt.predict_next_probs(z_rare[0], phi_rare[0])
    nll_occ3 = -math.log2(max(float(p_occ3[rare_tok].item()), 1e-12))
    rare_nll_drop = nll_occ1 - nll_occ3

    # Taxe stationnaire sur un flux parfaitement prédit par z_slow après reset_doc.
    ttt.reset_doc()
    tax_vals: list[float] = []
    # Distribution stationnaire biaisée (token 0 à p ~ 0.90) mais sans signal de clé phi.
    z_stat = torch.full((16, vocab_ttt), -2.5, dtype=torch.float32)
    z_stat[:, 0] = 4.5
    p_stat_slow = F.softmax(z_stat, dim=-1)
    for _ in range(4):
        phi_noise = F.normalize(torch.randn((16, dim_ttt)), p=2.0, dim=-1)
        tgt_stat = torch.multinomial(p_stat_slow, num_samples=1).squeeze(-1)
        p_mix_s, _ = ttt.predict_and_update_chunk(z_stat, phi_noise, tgt_stat)
        for i in range(16):
            yi = int(tgt_stat[i].item())
            nll_m = -math.log2(max(float(p_mix_s[i, yi].item()), 1e-12))
            nll_s = -math.log2(max(float(p_stat_slow[i, yi].item()), 1e-12))
            tax_vals.append(nll_m - nll_s)
    stationary_tax = float(sum(tax_vals) / float(len(tax_vals)))

    ttt.reset_doc()
    reset_m_norm = float(ttt.m.abs().max().item())

    test2_ok = (
        kraft_err < 1e-6
        and causal_leak == 0.0
        and rare_pfast_drop_occ2 > 5.0
        and rare_nll_drop > 10.0
        and stationary_tax < 0.02
        and reset_m_norm == 0.0
    )
    test2: dict[str, object] = {
        "kraft_err": kraft_err,
        "causal_leak": causal_leak,
        "rare_nll_occ1_bits": round(nll_occ1, 4),
        "rare_pfast_occ2_bits": round(nll_fast_occ2, 4),
        "rare_pfast_drop_occ2_bits": round(rare_pfast_drop_occ2, 4),
        "pi_after_occ2": round(pi_after_occ2, 4),
        "rare_nll_occ3_bits": round(nll_occ3, 4),
        "rare_nll_drop_bits": round(rare_nll_drop, 4),
        "stationary_tax_bits": round(stationary_tax, 5),
        "reset_m_max_abs": reset_m_norm,
        "pass": test2_ok,
    }

    # ------------------------------------------------------------------
    # Test 3 : Bayes_2L (50 faits > 6-18, 100 Noisy TV, révision B7) + OpenCode turn
    # ------------------------------------------------------------------
    cfg_mini = Proto1Config(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=128,
        use_engram=False,
        use_sc_cpc=False,
    )
    model_mini = Proto1LanguageModel(cfg_mini).eval()

    # Parité exacte de forward_step_with_ring_kv vs passe dense (avant dépassement fenêtre).
    x_par = torch.randint(0, 256, (1, 20), dtype=torch.long)
    with torch.no_grad():
        logits_dense, _ = model_mini.forward_logits_and_hidden(x_par)
        kv_par = RingKvCache(n_sinks=4, window_size=64)
        logits_pre, _ = forward_step_with_ring_kv(model_mini, x_par[:, :12], kv_par, pos_offset=0)
        step_list: list[Tensor] = [logits_pre]
        for pos_i in range(12, 20):
            l_s, _ = forward_step_with_ring_kv(
                model_mini, x_par[:, pos_i : pos_i + 1], kv_par, pos_offset=pos_i
            )
            step_list.append(l_s)
        logits_ring = torch.cat(step_list, dim=1)
        ring_kv_parity_diff = float((logits_dense - logits_ring).abs().max().item())

    rt = O1AgentRuntime(
        model_mini,
        n_sinks=4,
        window_size=64,
        max_new_tokens=16,
        temperature=0.0,
        memory_probation_cap=64,
    )

    # Écriture 1-shot de 50 faits quasi-orthogonaux dans un espace R^128.
    n_facts = 50
    fact_dim = 128
    q_mat, _ = np.linalg.qr(rng.standard_normal((fact_dim, n_facts)).astype(np.float32))
    fact_keys = [q_mat[:, i] for i in range(n_facts)]
    fact_vals = [100 + i for i in range(n_facts)]
    for k_f, v_f in zip(fact_keys, fact_vals, strict=True):
        rt.remember_fact(k_f, v_f, one_shot=True)

    # 100 distracteurs Noisy TV jamais confirmés -> restent piégés en probation.
    for d_i in range(100):
        noisy_k = rng.standard_normal(fact_dim).astype(np.float32)
        rt.memory.observe(noisy_k, 5000 + d_i)

    recalled_after_noisy = sum(
        1 for k_f, v_f in zip(fact_keys, fact_vals, strict=True) if rt.recall_fact(k_f)[0] == v_f
    )

    # Révision B7 locale de 5 faits (sans oublier les 45 faits intacts).
    rev_indices = (0, 10, 20, 30, 40)
    for r_idx in rev_indices:
        new_val = 900 + r_idx
        for _ in range(10):
            rt.memory.observe(fact_keys[r_idx], new_val)

    revised_ok = sum(
        1 for r_idx in rev_indices if rt.recall_fact(fact_keys[r_idx])[0] == 900 + r_idx
    )
    intact_ok = sum(
        1
        for i in range(n_facts)
        if i not in rev_indices and rt.recall_fact(fact_keys[i])[0] == fact_vals[i]
    )

    # Exécution réelle d'un tour PersistentOpenCodeAgent avec O1AgentRuntime.
    with tempfile.TemporaryDirectory(prefix="o1_rt_n0_") as tmp_dir:
        tool_rt = OpenCodeToolRuntime(Path(tmp_dir))
        agent = PersistentOpenCodeAgent(tool_rt, max_turns=1)
        agent_res = agent.run("Test O1 runtime.", rt.generate_turn)
    agent_ran = len(agent_res.turns) == 1 and isinstance(agent_res.turns[0].model_output, str)

    test3_ok = (
        ring_kv_parity_diff < 1e-4
        and recalled_after_noisy == n_facts
        and revised_ok == len(rev_indices)
        and intact_ok == (n_facts - len(rev_indices))
        and agent_ran
    )
    test3: dict[str, object] = {
        "ring_kv_parity_diff": ring_kv_parity_diff,
        "n_facts": n_facts,
        "n_noisy_tv": 100,
        "recalled_after_noisy": recalled_after_noisy,
        "revised_b7_ok": revised_ok,
        "intact_after_b7": intact_ok,
        "opencode_turn_ran": agent_ran,
        "opencode_termination": agent_res.termination,
        "pass": test3_ok,
    }

    all_pass = bool(test1_ok and test2_ok and test3_ok)
    return {
        "experiment_id": "O1_MEMORY_RUNTIME_N0",
        "test1_ring_kv_o1": test1,
        "test2_ttt_fk_exact": test2,
        "test3_bayes_2l_and_opencode": test3,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "all_n0_pass": all_pass,
    }


def main() -> None:
    """Point d'entrée CLI pour la vérification N0 de `o1_memory_runtime.py`."""
    parser = argparse.ArgumentParser(description="Vérification N0 de O1AgentRuntime")
    parser.add_argument("--n0-only", action="store_true", help="Exécuter les 3 tests N0 CPU")
    parser.parse_args()
    report = run_o1_runtime_n0()
    status = "PASS" if report["all_n0_pass"] else "FAIL"
    print(f"O1_MEMORY_RUNTIME N0 {status}: {json.dumps(report, ensure_ascii=False)}")
    if not report["all_n0_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
