"""C71 — Piste 1 (Tour 33) : 1 seule variable (architecture) à iso-budget D1 (`9,84 M` mots, `13,1 M` params).

Compare strictement à budget identique (`49,2 Mo ≈ 9,84 M` mots, `BoundaryRespectingTrie |V| = 16 384`,
`L = 3`, `d = 512`, `~13,13 M` params ± 0,2 %, `Kraft = 1` exact, 2 époques `seq_len = 256`) :
- **Bras A** : `CanonicalGRU` (`C69` existant, état `6 Ko`, portes positives) ;
- **Bras B** : `CanonicalTransformer` causal + RoPE (`h = 8`, `ffn = 512`, cache KV $O(T)$) ;
- **Bras C (ablation)** : `CanonicalGatedDeltaNet` `β_t ∈ (0, 1)` (spectre positif uniquement, état `384 Ko`) ;
- **Bras D (hypothèse)** : `CanonicalGatedDeltaNet` `β_t ∈ (0, 2)` (valeurs propres signées dans `(-1, 1)`,
  `arXiv:2412.06464` + `arXiv:2411.12537`, état `384 Ko` $O(1)$).

Mesures 100 % données réelles + sonde de contrôle pure :
- `M0` : exactitude algébrique `chunkwise (C=32)` vs `séquentiel` (`max_abs_diff < 1e-3` en fp32) ;
- `M1` : normalisation exacte `Kraft = 1` (`max_kraft_err <= 1e-9` sur `1 000` pas de `test_20k`) ;
- `M2` : `test_20k` bpc (brut + hybride `CompactKN5` calibré sur `valid.txt`) ;
- `M3` : accord local Étape A (`20` paires réelles `C67b`/`C69`) ;
- `M4` : accord relatives longues `B5` (`100` paires réelles `C66`/`C69`) ;
- `M5` : extrapolation de longueur `4×` sur `128 Ko` de `test.txt` disjoints de `test_20k` (`T = 256` vs `T = 1024`) ;
- `M6` : sonde de contrôle pure suivi d'état (`Parity` & `S_3`, `L_train = 16` → `L_test ∈ {16, 32, 64, 128}`, `3` graines).

Bruit et régime : le bras A est rejoué sur `2` graines supplémentaires (`seed_noise`), et chaque bras
rapporte `bpc_gap_valid_minus_train` (sous- ou sur-apprentissage). Un fichier de résultats existant
est complété, jamais écrasé.

Usage :
    uv run --project oracle python -u oracle/c71_d1_arch_state_tracking.py --selfcheck
    uv run --project oracle python -u oracle/c71_d1_arch_state_tracking.py --run-all
    uv run --project oracle python -u oracle/c71_d1_arch_state_tracking.py --arm D_gdn_signed
    uv run --project oracle python -u oracle/c71_d1_arch_state_tracking.py --arm A_gru_iso --seed 43
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT / "oracle"))

from experiments.research.c52_e0_ct_trie_kn5 import EOS_ID, TEST_PATH, TRAIN_PATH
from oracle.c66_e0_prose_xlstm_b5 import VALID_PATH, CompactKN5
from oracle.c67_e0_suspended_context import _context_at, build_extended_agreement_bench
from oracle.c67b_e0_clean_units_suspended import BoundaryRespectingTrie
from oracle.c69_fluent_r1_proposer import (
    CKPT_DIR,
    CKPT_TRIE,
    D_MODEL,
    N_LAYERS,
    CanonicalGRU,
    build_multiregister_corpus,
    load_boundary_trie_json,
)

OUT_JSON = ROOT / "experiments" / "research" / "results" / "c71_d1_arch_state_tracking.json"

ARMS: tuple[str, ...] = ("A_gru_iso", "B_transformer_rope", "C_gdn_pos", "D_gdn_signed")
MAIN_SEED = 42
# Graines supplémentaires du seul bras A : elles mesurent le bruit inter-graines auquel
# tout écart entre bras est comparé (aucun seuil du pré-enregistrement n'est lu sans lui).
NOISE_ARM = "A_gru_iso"
NOISE_REPLICA_SEEDS: tuple[int, ...] = (43, 44)
M6_SEEDS: tuple[int, ...] = (71, 72, 73)
GAP_SLICE_BYTES = 30_000
GAP_N_SLICES = 16


# =============================================================================
# 1. Socle commun de masquage canonique `D5` (`Kraft = 1` exact en fp32)
# =============================================================================


class CanonicalMaskMixin(nn.Module):
    """Applique le masque exact `A(v_{t-1})` sur `BoundaryRespectingTrie` (`Kraft = 1` exact)."""

    fb_of_tok: torch.Tensor
    forb_byte_table: torch.Tensor

    def _init_canonical_mask(
        self,
        v_size: int,
        fb_of_tok: list[int],
        forbidden_first_bytes: list[frozenset[int]],
    ) -> None:
        fb_t = torch.tensor([max(0, b) for b in fb_of_tok], dtype=torch.long)
        forb_b = torch.zeros((v_size, 256), dtype=torch.bool)
        for v_prev, fset in enumerate(forbidden_first_bytes):
            for b in fset:
                forb_b[v_prev, b] = True
        self.register_buffer("fb_of_tok", fb_t, persistent=False)
        self.register_buffer("forb_byte_table", forb_b, persistent=False)

    def forbidden_mask_for_prev(self, prev_ids: torch.Tensor) -> torch.Tensor:
        """Retourne le masque booléen exact `is_forb [..., V]` (`EOS_ID` toujours autorisé)."""
        forb_b = self.forb_byte_table[prev_ids]
        is_forb = forb_b[..., self.fb_of_tok]
        is_forb[..., EOS_ID] = False
        return is_forb

    def apply_canonical_mask_fp32(
        self, logits: torch.Tensor, prev_ids: torch.Tensor
    ) -> torch.Tensor:
        """Masque en fp32 les premiers octets interdits après `prev_ids` (`EOS_ID` toujours permis)."""
        logits_f32 = logits.float()
        return logits_f32.masked_fill(self.forbidden_mask_for_prev(prev_ids), -1e9)


# =============================================================================
# 2. Gated DeltaNet exact (`β ∈ (0, 1)` vs `β ∈ (0, 2)`) — WY chunkwise exact
# =============================================================================


def gated_deltanet_recurrent_exact(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    s_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Récurrence exacte pas à pas : `S_t = α_t (I - β_t k_t k_t^T) S_{t-1} + β_t k_t v_t^T`.

    Formes : `q, k: [B, H, T, Dk]`, `v: [B, H, T, Dv]`, `alpha, beta: [B, H, T]`.
    Retourne `(out [B, H, T, Dv], s_final [B, H, Dk, Dv])`.
    """
    b_sz, n_h, t_len, d_k = k.shape
    d_v = v.shape[-1]
    s = (
        torch.zeros((b_sz, n_h, d_k, d_v), device=k.device, dtype=torch.float32)
        if s_init is None
        else s_init.float().clone()
    )
    q_f, k_f, v_f = q.float(), k.float(), v.float()
    a_f, b_f = alpha.float(), beta.float()

    outs: list[torch.Tensor] = []
    for t in range(t_len):
        k_t = k_f[:, :, t, :]  # [B, H, Dk]
        v_t = v_f[:, :, t, :]  # [B, H, Dv]
        q_t = q_f[:, :, t, :]  # [B, H, Dk]
        a_t = a_f[:, :, t].unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
        b_t = b_f[:, :, t].unsqueeze(-1)  # [B, H, 1]

        s = a_t * s
        # k_t^T S : [B, H, Dv]
        ks = torch.einsum("bhk,bhkv->bhv", k_t, s)
        delta = b_t * (v_t - ks)  # [B, H, Dv]
        s = s + torch.einsum("bhk,bhv->bhkv", k_t, delta)
        o_t = torch.einsum("bhk,bhkv->bhv", q_t, s)
        outs.append(o_t)

    return torch.stack(outs, dim=2), s


def gated_deltanet_chunkwise_exact(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 32,
    s_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Représentation WY exacte par blocs de taille `C` (Yang et al., arXiv:2412.06464 §3.2).

    Algébriquement identique à `gated_deltanet_recurrent_exact` (à la précision fp32 près),
    tout en parallélisant les produits matriciels sur GPU en `ceil(T / C)` itérations.
    """
    b_sz, n_h, t_len, d_k = k.shape
    d_v = v.shape[-1]
    pad = (chunk_size - (t_len % chunk_size)) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        alpha = F.pad(alpha, (0, pad), value=1.0)
        beta = F.pad(beta, (0, pad), value=0.0)

    t_pad = q.shape[2]
    n_chunks = t_pad // chunk_size

    # Passage en fp32 pour la stabilité numérique de (I + M)^{-1} et exp(g_r - g_j)
    q_c = q.float().view(b_sz, n_h, n_chunks, chunk_size, d_k)
    k_c = k.float().view(b_sz, n_h, n_chunks, chunk_size, d_k)
    v_c = v.float().view(b_sz, n_h, n_chunks, chunk_size, d_v)
    log_a = torch.log(alpha.float().clamp(min=1e-6)).view(b_sz, n_h, n_chunks, chunk_size)
    b_c = beta.float().view(b_sz, n_h, n_chunks, chunk_size)

    # Cumsum des log-décroissances g_r = sum_{j=0..r} log(alpha_j)
    g = torch.cumsum(log_a, dim=-1)  # [B, H, N, C]
    g_diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # [B, H, N, C, C] : g_r - g_j

    tril_strict = torch.tril(
        torch.ones((chunk_size, chunk_size), device=k.device, dtype=torch.bool), diagonal=-1
    )
    tril_inc = torch.tril(
        torch.ones((chunk_size, chunk_size), device=k.device, dtype=torch.bool), diagonal=0
    )

    # M_{r,j} = 1_{r>j} * beta_r * exp(g_r - g_j) * (k_r^T k_j)
    kk = torch.matmul(k_c, k_c.transpose(-1, -2))  # [B, H, N, C, C]
    decay_strict = torch.exp(g_diff.masked_fill(~tril_strict, -1e9)) * tril_strict
    m_mat = b_c.unsqueeze(-1) * decay_strict * kk
    eye_c = torch.eye(chunk_size, device=k.device, dtype=torch.float32)
    l_mat = eye_c + m_mat  # triangulaire inférieure unitaire (det == 1 toujours)

    # Résout en parallèle sur tous les chunks : W = L^{-1} (diag(beta*exp(g)) K), U0 = L^{-1} (diag(beta) V)
    exp_g = torch.exp(g)  # [B, H, N, C]
    k_tilde = (b_c * exp_g).unsqueeze(-1) * k_c  # [B, H, N, C, Dk]
    v_tilde = b_c.unsqueeze(-1) * v_c  # [B, H, N, C, Dv]
    w_all = torch.linalg.solve_triangular(l_mat, k_tilde, upper=False, unitriangular=True)
    u0_all = torch.linalg.solve_triangular(l_mat, v_tilde, upper=False, unitriangular=True)

    # Attention intra-bloc : A_intra_{r,j} = 1_{r>=j} * exp(g_r - g_j) * (q_r^T k_j)
    qk = torch.matmul(q_c, k_c.transpose(-1, -2))
    decay_inc = torch.exp(g_diff.masked_fill(~tril_inc, -1e9)) * tril_inc
    a_intra = decay_inc * qk  # [B, H, N, C, C]

    # Décroissances inter-blocs
    g_last = g[..., -1]  # [B, H, N]
    exp_g_last = torch.exp(g_last)  # [B, H, N]
    exp_g_to_end = torch.exp(g_last.unsqueeze(-1) - g)  # [B, H, N, C]

    s = (
        torch.zeros((b_sz, n_h, d_k, d_v), device=k.device, dtype=torch.float32)
        if s_init is None
        else s_init.float().clone()
    )
    out_chunks: list[torch.Tensor] = []
    for c_idx in range(n_chunks):
        w_i = w_all[:, :, c_idx]  # [B, H, C, Dk]
        u0_i = u0_all[:, :, c_idx]  # [B, H, C, Dv]
        u_i = u0_i - torch.matmul(w_i, s)  # [B, H, C, Dv]

        q_i = q_c[:, :, c_idx] * exp_g[:, :, c_idx].unsqueeze(-1)
        o_i = torch.matmul(q_i, s) + torch.matmul(a_intra[:, :, c_idx], u_i)
        out_chunks.append(o_i)

        k_scaled = k_c[:, :, c_idx] * exp_g_to_end[:, :, c_idx].unsqueeze(-1)
        s = exp_g_last[:, :, c_idx].unsqueeze(-1).unsqueeze(-1) * s + torch.matmul(
            k_scaled.transpose(-1, -2), u_i
        )

    out = torch.cat(out_chunks, dim=2)
    if pad > 0:
        # Si pad > 0, s_final correspond à t_pad (tous alpha=1, beta=0 sur le pad donc s inchangé!)
        out = out[:, :, :t_len, :]
    return out, s


class GatedDeltaNetLayer(nn.Module):
    """Couche `GatedDeltaNet` (`d_model=512, h=8, d_k=d_v=64`) + MLP pré-normé."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = 8,
        signed_beta: bool = True,
        ffn_dim: int = 512,
        chunk_size: int = 32,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.signed_beta = signed_beta
        self.chunk_size = chunk_size

        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        # Biais initial alpha ≈ 0.88 pour mémoire longue, beta modéré
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, 0.0)

        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, ffn_dim, bias=False),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model, bias=False),
        )

    def forward(
        self,
        x: torch.Tensor,
        s_in: torch.Tensor | None = None,
        use_recurrent: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_sz, t_len, _ = x.shape
        h_in = self.ln1(x)
        q = self.q_proj(h_in).view(b_sz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h_in).view(b_sz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h_in).view(b_sz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        # Normalisation L2 exacte sur k (condition ‖k_t‖_2 = 1 de stabilité spectrale) et q
        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)

        alpha = torch.sigmoid(self.alpha_proj(h_in).float()).transpose(1, 2)  # (0, 1)
        beta_raw = torch.sigmoid(self.beta_proj(h_in).float()).transpose(1, 2)
        beta = (2.0 * beta_raw) if self.signed_beta else beta_raw  # (0, 2) vs (0, 1)

        if use_recurrent or t_len <= 4:
            y, s_out = gated_deltanet_recurrent_exact(q, k, v, alpha, beta, s_init=s_in)
        else:
            y, s_out = gated_deltanet_chunkwise_exact(
                q, k, v, alpha, beta, chunk_size=self.chunk_size, s_init=s_in
            )

        y = y.to(x.dtype).transpose(1, 2).contiguous().view(b_sz, t_len, self.d_model)
        x = x + self.o_proj(y)
        x = x + self.mlp(self.ln2(x))
        return x, s_out


class CanonicalGatedDeltaNet(CanonicalMaskMixin):
    """Modèle de langue `GatedDeltaNet` (`L=3, d=512, ~13,14 M` params, état `384 Ko`, `Kraft=1`)."""

    def __init__(
        self,
        v_size: int,
        fb_of_tok: list[int],
        forbidden_first_bytes: list[frozenset[int]],
        d_model: int = D_MODEL,
        n_layers: int = N_LAYERS,
        n_heads: int = 8,
        signed_beta: bool = True,
        ffn_dim: int = 512,
    ) -> None:
        super().__init__()
        self.v_size = v_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.signed_beta = signed_beta
        self.emb = nn.Embedding(v_size, d_model)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList(
            [
                GatedDeltaNetLayer(
                    d_model=d_model, n_heads=n_heads, signed_beta=signed_beta, ffn_dim=ffn_dim
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.out_bias = nn.Parameter(torch.zeros(v_size))
        self._init_canonical_mask(v_size, fb_of_tok, forbidden_first_bytes)

    def forward(
        self,
        x_ids: torch.Tensor,
        states: list[torch.Tensor] | None = None,
        use_recurrent: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.emb(x_ids)
        new_states: list[torch.Tensor] = []
        for idx, layer in enumerate(self.layers):
            s_in = states[idx] if states is not None else None
            x, s_out = layer(x, s_in=s_in, use_recurrent=use_recurrent)
            new_states.append(s_out)
        logits = F.linear(self.ln_f(x), self.emb.weight, self.out_bias)
        return self.apply_canonical_mask_fp32(logits, x_ids), new_states


# =============================================================================
# 3. Baseline B : `CanonicalTransformer` causal + RoPE (`L=3, d=512, ~13,11 M`)
# =============================================================================


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Applique RoPE exact (Su et al. 2021) sur `x: [B, H, T, D]`."""
    t_len = x.shape[2]
    d = x.shape[3]
    half = d // 2
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half)
    )
    pos = torch.arange(t_len, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, half]
    cos = freqs.cos().to(x.dtype)[None, None, :, :]
    sin = freqs.sin().to(x.dtype)[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class TransformerBlockRoPE(nn.Module):
    """Bloc Transformer causal standard + RoPE mis en cache à iso-paramètres (`ffn_dim=512`)."""

    def __init__(self, d_model: int = D_MODEL, n_heads: int = 8, ffn_dim: int = 512) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, ffn_dim, bias=False),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model, bias=False),
        )
        half = self.head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / half))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._rope_cache: (
            tuple[int, torch.device, torch.dtype, torch.Tensor, torch.Tensor] | None
        ) = None

    def _apply_rope_cached(self, x: torch.Tensor) -> torch.Tensor:
        t_len = x.shape[2]
        if (
            self._rope_cache is None
            or self._rope_cache[0] < t_len
            or self._rope_cache[1] != x.device
            or self._rope_cache[2] != x.dtype
        ):
            pos = torch.arange(t_len, device=x.device, dtype=torch.float32)
            freqs = torch.outer(pos, self.inv_freq)
            cos = freqs.cos().to(x.dtype)[None, None, :, :]
            sin = freqs.sin().to(x.dtype)[None, None, :, :]
            self._rope_cache = (t_len, x.device, x.dtype, cos, sin)
        cos = self._rope_cache[3][:, :, :t_len, :]
        sin = self._rope_cache[4][:, :, :t_len, :]
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b_sz, t_len, d_model = x.shape
        h = self.ln1(x)
        q = self._apply_rope_cached(
            self.q_proj(h).view(b_sz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        )
        k = self._apply_rope_cached(
            self.k_proj(h).view(b_sz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        )
        v = self.v_proj(h).view(b_sz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(b_sz, t_len, d_model)
        x = x + self.o_proj(y)
        x = x + self.mlp(self.ln2(x))
        return x


class CanonicalTransformer(CanonicalMaskMixin):
    """Transformer causal RoPE à iso-budget (`L=3, d=512, ~13,11 M` params, `Kraft=1`)."""

    def __init__(
        self,
        v_size: int,
        fb_of_tok: list[int],
        forbidden_first_bytes: list[frozenset[int]],
        d_model: int = D_MODEL,
        n_layers: int = N_LAYERS,
        n_heads: int = 8,
        ffn_dim: int = 512,
    ) -> None:
        super().__init__()
        self.v_size = v_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.emb = nn.Embedding(v_size, d_model)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList(
            [
                TransformerBlockRoPE(d_model=d_model, n_heads=n_heads, ffn_dim=ffn_dim)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.out_bias = nn.Parameter(torch.zeros(v_size))
        self._init_canonical_mask(v_size, fb_of_tok, forbidden_first_bytes)

    def forward(self, x_ids: torch.Tensor) -> tuple[torch.Tensor, None]:
        x = self.emb(x_ids)
        for layer in self.layers:
            x = layer(x)
        logits = F.linear(self.ln_f(x), self.emb.weight, self.out_bias)
        return self.apply_canonical_mask_fp32(logits, x_ids), None


# =============================================================================
# 4. Vérification mathématique locale `M0` (chunkwise == séquentiel exact)
# =============================================================================


def verify_m0_chunkwise_exactness() -> dict[str, object]:
    """Vérifie `M0` : égalité forward ET backward `chunkwise (C=32)` == `récurrent`, `s_init != None`, régimes extrêmes."""
    torch.manual_seed(71)
    results: dict[str, float] = {}
    for tag, alpha_lo, alpha_hi, beta_hi in (
        ("pos_0_1", 0.5, 0.99, 1.0),
        ("signed_extreme_1_999", 0.05, 0.99, 1.999),
    ):
        b_sz, n_h, t_len, d_k, d_v = 2, 4, 73, 16, 16
        q0 = F.normalize(torch.randn(b_sz, n_h, t_len, d_k), p=2, dim=-1)
        k0 = F.normalize(torch.randn(b_sz, n_h, t_len, d_k), p=2, dim=-1)
        v0 = torch.randn(b_sz, n_h, t_len, d_v)
        a0 = alpha_lo + (alpha_hi - alpha_lo) * torch.rand(b_sz, n_h, t_len)
        b0 = beta_hi * torch.rand(b_sz, n_h, t_len)
        s0 = torch.randn(b_sz, n_h, d_k, d_v) * 0.5

        q1, k1, v1, a1, b1, s1 = [
            t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, a0, b0, s0)
        ]
        q2, k2, v2, a2, b2, s2 = [
            t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, a0, b0, s0)
        ]

        y_rec, sf_rec = gated_deltanet_recurrent_exact(q1, k1, v1, a1, b1, s_init=s1)
        y_chk, sf_chk = gated_deltanet_chunkwise_exact(q2, k2, v2, a2, b2, chunk_size=32, s_init=s2)

        results[f"fwd_y_{tag}"] = float((y_rec - y_chk).abs().max().item())
        results[f"fwd_s_{tag}"] = float((sf_rec - sf_chk).abs().max().item())

        w_y = torch.randn_like(y_rec)
        w_s = torch.randn_like(sf_rec)
        ((y_rec * w_y).sum() + (sf_rec * w_s).sum()).backward()
        ((y_chk * w_y).sum() + (sf_chk * w_s).sum()).backward()

        grad_diffs = [
            float((g1 - g2).abs().max().item())
            for g1, g2 in zip(
                (q1.grad, k1.grad, v1.grad, a1.grad, b1.grad, s1.grad),
                (q2.grad, k2.grad, v2.grad, a2.grad, b2.grad, s2.grad),
                strict=True,
            )
            if g1 is not None and g2 is not None
        ]
        results[f"bwd_max_{tag}"] = max(grad_diffs)

    passed = all(v < 1e-3 for v in results.values())
    return {"passed": passed, **results}


# =============================================================================
# 5. Sonde `M6` : suivi d'état pur (`Parity` Z_2 & `S_3` non-abélien, 8× extrap.)
# =============================================================================

# Table de multiplication exacte du groupe symétrique S_3 (6 éléments, non-abélien)
_S3_PERMS: list[tuple[int, int, int]] = [
    (0, 1, 2),
    (1, 0, 2),
    (0, 2, 1),
    (2, 1, 0),
    (1, 2, 0),
    (2, 0, 1),
]
_S3_IDX = {p: i for i, p in enumerate(_S3_PERMS)}
_S3_MUL = [
    [_S3_IDX[tuple(_S3_PERMS[a][x] for x in _S3_PERMS[b])] for b in range(6)] for a in range(6)
]


def _make_state_tracking_batch(
    task: str, batch_size: int, seq_len: int, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Génère un lot exact pour `parity` (Z_2) ou `s3` (S_3 non-abélien)."""
    if task == "parity":
        x = rng.integers(0, 2, size=(batch_size, seq_len), dtype=np.int64)
        y = np.cumsum(x, axis=1) % 2
        return torch.from_numpy(x), torch.from_numpy(y)
    x = rng.integers(0, 6, size=(batch_size, seq_len), dtype=np.int64)
    y = np.zeros_like(x)
    for b in range(batch_size):
        st = 0
        for t in range(seq_len):
            st = _S3_MUL[int(x[b, t])][st]
            y[b, t] = st
    return torch.from_numpy(x), torch.from_numpy(y)


class GRUBlockResidual(nn.Module):
    """Bloc GRU pré-normé + résiduel + MLP (même enveloppe que Transformer et GatedDeltaNet pour M6)."""

    def __init__(self, d_model: int = 64, ffn_dim: int = 128) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, ffn_dim, bias=False),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.gru(self.ln1(x))
        x = x + y
        return x + self.mlp(self.ln2(x))


class TinyStateTracker(nn.Module):
    """Micro-modèle 1 couche (`d=64, h=4`, même bloc résiduel+MLP) isolant la loi de transition sur `M6`."""

    def __init__(self, arch: str, n_syms: int, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.arch = arch
        self.emb = nn.Embedding(n_syms, d_model)
        if arch == "gru":
            self.core: nn.Module = GRUBlockResidual(d_model=d_model, ffn_dim=128)
        elif arch == "transformer":
            self.core = TransformerBlockRoPE(d_model=d_model, n_heads=n_heads, ffn_dim=128)
        elif arch == "gdn_pos":
            self.core = GatedDeltaNetLayer(
                d_model=d_model, n_heads=n_heads, signed_beta=False, ffn_dim=128, chunk_size=8
            )
        elif arch == "gdn_signed":
            self.core = GatedDeltaNetLayer(
                d_model=d_model, n_heads=n_heads, signed_beta=True, ffn_dim=128, chunk_size=8
            )
        else:
            raise ValueError(f"Unknown arch {arch}")
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_syms)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        if isinstance(self.core, (GRUBlockResidual, TransformerBlockRoPE)):
            h = self.core(h)
        else:
            h, _ = self.core(h)
        return self.head(self.ln(h))


def run_m6_state_tracking_probe(
    device: torch.device,
    train_len: int = 16,
    test_lens: tuple[int, ...] = (16, 32, 64, 128),
    n_steps: int = 1000,
    seeds: tuple[int, ...] = M6_SEEDS,
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Exécute `M6` (`Parity` & `S_3`, `L_train=16` → `L_test` jusqu'à `8×`) pour les 4 architectures.

    Retourne `report[tâche][architecture]` avec une entrée `seed_<s>` par graine, plus `mean` et
    `min` sur les graines : le verdict se lit sur `mean`, `min` signale une graine qui échoue.
    """
    report: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for task, n_syms in (("parity", 2), ("s3", 6)):
        report[task] = {}
        for arch in ("gru", "transformer", "gdn_pos", "gdn_signed"):
            by_seed: dict[str, dict[str, float]] = {}
            for seed in seeds:
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                model = TinyStateTracker(arch=arch, n_syms=n_syms).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
                model.train()
                for _step in range(n_steps):
                    # Longueurs variables 4..train_len : pas de surapprentissage à une position fixe
                    l_cur = int(rng.integers(4, train_len + 1))
                    xb, yb = _make_state_tracking_batch(task, 64, l_cur, rng)
                    xb, yb = xb.to(device), yb.to(device)
                    logits = model(xb)
                    loss = F.cross_entropy(logits.reshape(-1, n_syms), yb.reshape(-1))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                model.eval()
                acc_by_len: dict[str, float] = {}
                with torch.no_grad():
                    for l_t in test_lens:
                        rng_t = np.random.default_rng(seed + 1000 + l_t)
                        xb, yb = _make_state_tracking_batch(task, 256, l_t, rng_t)
                        xb, yb = xb.to(device), yb.to(device)
                        pred = model(xb).argmax(dim=-1)
                        # Précision au dernier pas : suivi d'état cumulé sur toute la longueur
                        last_acc = float((pred[:, -1] == yb[:, -1]).float().mean().item())
                        acc_by_len[f"L{l_t}"] = round(last_acc, 4)
                by_seed[f"seed_{seed}"] = acc_by_len
                print(f"[M6 {task} | {arch:11s} | seed {seed}] {acc_by_len}", flush=True)

            len_keys = [f"L{l_t}" for l_t in test_lens]
            report[task][arch] = {
                **by_seed,
                "mean": {
                    key: round(float(np.mean([acc[key] for acc in by_seed.values()])), 4)
                    for key in len_keys
                },
                "min": {key: min(acc[key] for acc in by_seed.values()) for key in len_keys},
            }
            print(f"[M6 {task} | {arch:11s} | mean  ] {report[task][arch]['mean']}", flush=True)
    return report


# =============================================================================
# 6. Entraînement iso-budget et évaluation complète (M1..M5) sur données réelles
# =============================================================================


def train_lm_iso_budget(
    model: nn.Module,
    train_ids: list[int],
    n_epochs: int = 2,
    batch_size: int = 32,
    seq_len: int = 256,
    lr_max: float = 1e-3,
    seed: int = 42,
    label: str = "",
) -> dict[str, float]:
    """Entraîne un bras `C71` à budget strictement identique (2 époques, `seq_len=256`, AdamW cosinus)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    arr = np.asarray(train_ids, dtype=np.int64)
    n_blocks = (len(arr) - 1) // seq_len
    steps_per_epoch = max(1, n_blocks // batch_size)
    total_steps = n_epochs * steps_per_epoch

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=0.01)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    step = 0
    last_loss = 0.0
    model.train()

    for ep in range(n_epochs):
        perm = rng.permutation(n_blocks)
        for bi in range(steps_per_epoch):
            starts = perm[bi * batch_size : (bi + 1) * batch_size] * seq_len
            x_np = np.empty((batch_size, seq_len), dtype=np.int64)
            y_np = np.empty((batch_size, seq_len), dtype=np.int64)
            for row, st in enumerate(starts):
                x_np[row, 0] = arr[st - 1] if st > 0 else EOS_ID
                x_np[row, 1:] = arr[st : st + seq_len - 1]
                y_np[row, :] = arr[st : st + seq_len]

            xb = torch.from_numpy(x_np).to(device, non_blocking=True)
            yb = torch.from_numpy(y_np).to(device, non_blocking=True)

            # Warmup 5 % + décroissance cosinus
            warm = max(1, int(0.05 * total_steps))
            if step < warm:
                lr = lr_max * (step + 1) / warm
            else:
                prog = (step - warm) / max(1, total_steps - warm)
                lr = lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, _ = model(xb)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            last_loss = float(loss.item())
            step += 1
            if step % max(1, steps_per_epoch // 4) == 0 or step == total_steps:
                el = time.time() - t0
                tps = (step * batch_size * seq_len) / max(1e-6, el)
                print(
                    f"[C71 {label}] ep={ep + 1}/{n_epochs} step={step}/{total_steps} "
                    f"loss={last_loss:.4f} lr={lr:.2e} tok/s={tps:,.0f} ({el:.1f}s)",
                    flush=True,
                )

    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.time() - t0
    total_tokens = float(total_steps * batch_size * seq_len)
    return {
        "train_sec": round(train_sec, 2),
        "tokens_per_sec": round(total_tokens / max(1e-6, train_sec), 1),
        "final_loss": round(last_loss, 4),
        "total_tokens_seen": total_tokens,
    }


@torch.no_grad()
def sample_prose_continuations(
    model: nn.Module,
    trie: BoundaryRespectingTrie,
    prompts: list[str],
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_p: float = 0.9,
    seed: int = 1234,
) -> list[dict[str, str]]:
    """Génère des continuations libres (sonde passive de lisibilité, masque canonique exact)."""
    model.eval()
    device = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    samples: list[dict[str, str]] = []
    for prompt in prompts:
        ids = [EOS_ID, *trie.encode(prompt.encode("utf-8"))]
        generated: list[int] = []
        for _ in range(max_new_tokens):
            ctx = ids[-256:]
            x_t = torch.tensor([ctx], dtype=torch.long, device=device)
            logits, _ = model(x_t)
            next_logits = logits[0, -1].float() / max(1e-5, temperature)
            probs = F.softmax(next_logits, dim=-1).cpu()
            sorted_p, sorted_i = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_p, dim=-1)
            keep = cdf <= top_p
            keep[0] = True
            filtered_p = sorted_p * keep
            filtered_p = filtered_p / filtered_p.sum()
            pick = int(sorted_i[int(torch.multinomial(filtered_p, 1, generator=gen).item())].item())
            if pick == EOS_ID:
                break
            ids.append(pick)
            generated.append(pick)
        text = b"".join(trie.id2bytes[i] for i in generated).decode("utf-8", errors="replace")
        samples.append({"prompt": prompt, "continuation": text})
    return samples


@torch.no_grad()
def eval_seq_probs(
    model: nn.Module,
    ids: list[int],
    window: int = 256,
    check_kraft_steps: int = 0,
    carry_state: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Calcule `P_model(ids[t] | ids[:t])` + vérification non tautologique `Kraft = 1` et masse interdite."""
    model.eval()
    device = next(model.parameters()).device
    n = len(ids)
    probs = np.empty(n, dtype=np.float64)
    max_k_err = 0.0
    max_forb_mass = 0.0
    k_done = 0
    state: object = None

    for start in range(0, n, window):
        end = min(n, start + window)
        x_seq = [EOS_ID if start == 0 else ids[start - 1], *ids[start : end - 1]]
        x_t = torch.tensor([x_seq], dtype=torch.long, device=device)
        y_t = torch.tensor(ids[start:end], dtype=torch.long, device=device)
        if carry_state and isinstance(model, (CanonicalGRU, CanonicalGatedDeltaNet)):
            logits, state = model(x_t, state)  # type: ignore[arg-type]
        else:
            logits, _ = model(x_t)
        p_full = F.softmax(logits[0].double(), dim=-1)
        if k_done < check_kraft_steps:
            take = min(end - start, check_kraft_steps - k_done)
            # Vérification non tautologique : somme sur autorisés == 1 ET masse sur interdits == 0
            if isinstance(model, CanonicalMaskMixin):
                is_forb = model.forbidden_mask_for_prev(x_t[0, :take])
            else:
                forb_b = model.forb_byte_table[x_t[0, :take]]  # type: ignore[index]
                is_forb = forb_b[..., model.fb_of_tok]  # type: ignore[index]
                is_forb[..., EOS_ID] = False
            forb_m = float((p_full[:take] * is_forb).sum(dim=-1).max().item())
            allow_s = (p_full[:take] * (~is_forb)).sum(dim=-1)
            max_forb_mass = max(max_forb_mass, forb_m)
            max_k_err = max(max_k_err, float((allow_s - 1.0).abs().max().item()))
            k_done += take
        p_tok = p_full[torch.arange(end - start, device=device), y_t]
        probs[start:end] = p_tok.cpu().numpy()

    return probs, max_k_err, max_forb_mass


@torch.no_grad()
def eval_arm_all_probes(
    model: nn.Module,
    trie: BoundaryRespectingTrie,
    kn5: CompactKN5,
    val_ids: list[int],
    test_20k_ids: list[int],
    test_20k_bytes: int,
    test_256k_ids: list[int],
    test_256k_bytes: int,
    train_gap_slices: list[tuple[list[int], int]],
    valid_gap_slices: list[tuple[list[int], int]],
) -> dict[str, object]:
    """Évalue un bras sur `M1` (Kraft), `M2` (20k bpc), `M3` (Stage A), `M4` (B5), `M5` (4× extrap.).

    Mesure aussi l'écart de généralisation `bpc_gap_valid_minus_train` sur des tranches
    `(ids, n_octets)` de même registre (`train.txt` vu à l'entraînement contre `valid.txt`
    disjoint) : proche de 0, le bras sous-apprend ; nettement positif, il sur-apprend.
    Les tranches n'ont pas toutes la même difficulté : `bpc_gap_stderr` (erreur standard
    entre tranches, des deux côtés) borne ce que l'écart permet de conclure.
    """

    def _bpc_slices(slices: list[tuple[list[int], int]]) -> tuple[float, float]:
        """Retourne `(moyenne, erreur standard)` du bpc par tranche."""
        per_slice: list[float] = []
        for slice_ids, n_bytes in slices:
            p_slice, _, _ = eval_seq_probs(model, slice_ids, window=256)
            per_slice.append(float(-np.sum(np.log2(np.maximum(1e-15, p_slice)))) / n_bytes)
        return float(np.mean(per_slice)), float(np.std(per_slice, ddof=1) / math.sqrt(len(slices)))

    bpc_train_slices, se_train_slices = _bpc_slices(train_gap_slices)
    bpc_valid_slices, se_valid_slices = _bpc_slices(valid_gap_slices)

    # Précalcule KN5 une fois sur val et test_20k
    def _kn5_seq(ids: list[int]) -> np.ndarray:
        out = np.empty(len(ids), dtype=np.float64)
        for t in range(len(ids)):
            h4, h3, h2, h1 = _context_at(ids, t - 1)
            out[t] = kn5.prob_canonical(ids[t], h4, h3, h2, h1)
        return out

    p_val_m, _, _ = eval_seq_probs(model, val_ids, window=256)
    p_val_k = _kn5_seq(val_ids)
    best_pi = 0.80
    best_bits = float("inf")
    for pi in np.linspace(0.0, 1.0, 21):
        bits = float(-np.sum(np.log2(np.maximum(1e-15, pi * p_val_m + (1.0 - pi) * p_val_k))))
        if bits < best_bits:
            best_bits = bits
            best_pi = float(pi)

    p_20k_m, max_kraft, max_forb_m = eval_seq_probs(
        model, test_20k_ids, window=256, check_kraft_steps=1000
    )
    p_20k_k = _kn5_seq(test_20k_ids)
    p_20k_mix = best_pi * p_20k_m + (1.0 - best_pi) * p_20k_k
    bpc_raw = float(-np.sum(np.log2(np.maximum(1e-15, p_20k_m))) / test_20k_bytes)
    bpc_hyb = float(-np.sum(np.log2(np.maximum(1e-15, p_20k_mix))) / test_20k_bytes)

    # M5 : Extrapolation de longueur 4× sur split disjoint 128 Ko (T=256 vs T=1024 + streaming continu)
    p_ex_w256, _, _ = eval_seq_probs(model, test_256k_ids, window=256, carry_state=False)
    p_ex_w1024, _, _ = eval_seq_probs(model, test_256k_ids, window=1024, carry_state=False)
    bpc_ex_w256 = float(-np.sum(np.log2(np.maximum(1e-15, p_ex_w256))) / test_256k_bytes)
    bpc_ex_w1024 = float(-np.sum(np.log2(np.maximum(1e-15, p_ex_w1024))) / test_256k_bytes)
    bpc_ex_stream: float | None = None
    if isinstance(model, (CanonicalGRU, CanonicalGatedDeltaNet)):
        p_ex_st, _, _ = eval_seq_probs(model, test_256k_ids, window=256, carry_state=True)
        bpc_ex_stream = round(
            float(-np.sum(np.log2(np.maximum(1e-15, p_ex_st))) / test_256k_bytes), 4
        )

    # M3 (Stage A) & M4 (B5 relatives longues) — modèle brut seul (isole l'architecture) + hybride
    def _eval_pairs(
        pairs: list[tuple[str, str, str, str, str]],
        use_stripped: bool,
        use_hybrid: bool,
    ) -> dict[str, float]:
        ok_all = ok_sg = ok_pl = n_sg = n_pl = 0
        deltas: list[float] = []
        for full_p, strip_p, gv, bv, tag in pairs:
            base_p = (strip_p if use_stripped else full_p).rstrip(" ")
            p_ids = trie.encode(base_p.encode("utf-8"))
            g_ids = trie.encode((base_p + " " + gv + " le lieu.").encode("utf-8"))
            b_ids = trie.encode((base_p + " " + bv + " le lieu.").encode("utf-8"))
            p_len = len(p_ids)
            assert g_ids[:p_len] == p_ids and b_ids[:p_len] == p_ids, (
                f"Trie boundary merge on {base_p!r}"
            )

            def _bits(seq: list[int], start: int = p_len) -> float:
                pm, _, _ = eval_seq_probs(model, seq, window=256)
                if use_hybrid:
                    pk = _kn5_seq(seq)
                    p = best_pi * pm[start:] + (1.0 - best_pi) * pk[start:]
                else:
                    p = pm[start:]
                return float(-np.sum(np.log2(np.maximum(1e-15, p))))

            delta = _bits(b_ids) - _bits(g_ids)
            deltas.append(delta)
            hit = 1 if delta > 0.0 else 0
            ok_all += hit
            if tag == "sg":
                n_sg += 1
                ok_sg += hit
            else:
                n_pl += 1
                ok_pl += hit
        return {
            "accuracy": round(ok_all / max(1, len(pairs)), 4),
            "acc_sg": round(ok_sg / max(1, n_sg), 4),
            "acc_pl": round(ok_pl / max(1, n_pl), 4),
            "delta_mean_bits": round(float(np.mean(deltas)), 4),
        }

    orig_20, ext_opp_100, _ = build_extended_agreement_bench()

    return {
        "n_params": sum(p.numel() for p in model.parameters()),
        "max_kraft_err": max_kraft,
        "max_forbidden_mass": max_forb_m,
        "pi_calibrated": round(best_pi, 3),
        "bpc_20k_raw": round(bpc_raw, 4),
        "bpc_20k_hybrid": round(bpc_hyb, 4),
        "bpc_train_slices_raw": round(bpc_train_slices, 4),
        "bpc_valid_slices_raw": round(bpc_valid_slices, 4),
        "bpc_gap_valid_minus_train": round(bpc_valid_slices - bpc_train_slices, 4),
        "bpc_gap_stderr": round(math.hypot(se_train_slices, se_valid_slices), 4),
        "bpc_extrap_128k_w256_raw": round(bpc_ex_w256, 4),
        "bpc_extrap_128k_w1024_raw": round(bpc_ex_w1024, 4),
        "bpc_extrap_128k_stream_raw": bpc_ex_stream,
        "delta_bpc_4x_extrap": round(bpc_ex_w1024 - bpc_ex_w256, 4),
        "stage_a_20_raw": _eval_pairs(orig_20, use_stripped=True, use_hybrid=False),
        "stage_a_20_hybrid": _eval_pairs(orig_20, use_stripped=True, use_hybrid=True),
        "b5_20_raw": _eval_pairs(orig_20, use_stripped=False, use_hybrid=False),
        "b5_ext100_raw": _eval_pairs(ext_opp_100, use_stripped=False, use_hybrid=False),
        "b5_ext100_hybrid": _eval_pairs(ext_opp_100, use_stripped=False, use_hybrid=True),
    }


def _build_arm_model(arm: str, trie: BoundaryRespectingTrie) -> nn.Module:
    v_sz = len(trie.id2bytes)
    if arm == "A_gru_iso":
        return CanonicalGRU(v_sz, trie.first_byte, trie.forbidden_first_bytes, D_MODEL, N_LAYERS)
    if arm == "B_transformer_rope":
        return CanonicalTransformer(
            v_sz, trie.first_byte, trie.forbidden_first_bytes, D_MODEL, N_LAYERS
        )
    if arm == "C_gdn_pos":
        return CanonicalGatedDeltaNet(
            v_sz, trie.first_byte, trie.forbidden_first_bytes, D_MODEL, N_LAYERS, signed_beta=False
        )
    if arm == "D_gdn_signed":
        return CanonicalGatedDeltaNet(
            v_sz, trie.first_byte, trie.forbidden_first_bytes, D_MODEL, N_LAYERS, signed_beta=True
        )
    raise ValueError(f"Unknown arm: {arm}")


def _even_slices(raw: bytes, n_slices: int, slice_bytes: int) -> list[bytes]:
    """Découpe `n_slices` tranches de `slice_bytes` octets régulièrement espacées dans `raw`."""
    last_start = max(0, len(raw) - slice_bytes)
    return [raw[(i * last_start) // (n_slices - 1) :][:slice_bytes] for i in range(n_slices)]


def _summarize_seed_noise(arms_results: dict[str, dict[str, object]]) -> dict[str, object]:
    """Écart-type inter-graines (`ddof=1`) du bras `NOISE_ARM` sur les métriques du verdict."""
    runs = [
        arms_results[key]
        for key in (NOISE_ARM, *(f"{NOISE_ARM}_seed{s}" for s in NOISE_REPLICA_SEEDS))
        if key in arms_results
    ]
    if len(runs) < 2:
        return {"n_seeds": len(runs)}
    summary: dict[str, object] = {"n_seeds": len(runs)}
    for name in ("bpc_20k_raw", "bpc_20k_hybrid", "bpc_gap_valid_minus_train"):
        vals = [float(r[name]) for r in runs]  # type: ignore[arg-type]
        summary[name] = {
            "values": vals,
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)), 4),
        }
    for name in ("stage_a_20_raw", "b5_ext100_raw"):
        vals = [float(r[name]["accuracy"]) for r in runs]  # type: ignore[index]
        summary[f"{name}_accuracy"] = {
            "values": vals,
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)), 4),
        }
    return summary


def main() -> None:
    cli = argparse.ArgumentParser(description="C71 — Piste 1 : architecture à iso-budget D1 & B5")
    cli.add_argument(
        "--selfcheck", action="store_true", help="Vérifie M0 + params + Kraft localement"
    )
    cli.add_argument(
        "--run-all",
        action="store_true",
        help="Exécute M0, M6, les 4 bras A/B/C/D puis les graines de bruit du bras A (défaut)",
    )
    cli.add_argument("--arm", type=str, default="", choices=("", *ARMS), help="Un seul bras")
    cli.add_argument("--seed", type=int, default=MAIN_SEED, help="Graine du bras de `--arm`")
    cli.add_argument("--epochs", type=int, default=2)
    cli.add_argument("--m6-steps", type=int, default=1000, help="Pas d'entraînement de M6")
    cli.add_argument(
        "--max-train-bytes",
        type=int,
        default=0,
        help="Tronque le corpus (essai de fumée CPU uniquement ; 0 = corpus D1 complet)",
    )
    cli.add_argument("--out", type=Path, default=OUT_JSON)
    args = cli.parse_args()

    m0 = verify_m0_chunkwise_exactness()
    print("M0_CHUNKWISE_EXACTNESS:", json.dumps(m0), flush=True)
    assert m0["passed"], f"M0 FAILED: {m0}"

    if args.selfcheck:
        trie = load_boundary_trie_json(CKPT_TRIE)
        counts: dict[str, int] = {}
        krafts: dict[str, dict[str, float]] = {}
        sample_ids = trie.encode(TEST_PATH.read_bytes()[:1024])
        for arm in ARMS:
            m = _build_arm_model(arm, trie)
            counts[arm] = sum(p.numel() for p in m.parameters())
            _, k_err, f_mass = eval_seq_probs(m, sample_ids, window=64, check_kraft_steps=100)
            krafts[arm] = {"allow_sum_err": k_err, "forbidden_mass": f_mass}
        print("PARAM_COUNTS:", json.dumps(counts), flush=True)
        print("KRAFT_SELFCHECK:", json.dumps(krafts), flush=True)
        assert all(
            v["allow_sum_err"] <= 1e-9 and v["forbidden_mass"] <= 1e-12 for v in krafts.values()
        ), f"Kraft selfcheck failed: {krafts}"
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[C71] Device={device}", flush=True)

    # Reprise : un fichier de résultats C71 existant est complété, jamais écrasé (une session
    # Colab interrompue se relance bras par bras avec `--arm`).
    arms_results: dict[str, dict[str, object]] = {}
    m6_report: object = None
    if args.out.exists():
        previous = json.loads(args.out.read_text(encoding="utf-8"))
        if not isinstance(previous, dict) or previous.get("experiment_id") != "C71":
            raise ValueError(f"{args.out} n'est pas un fichier de résultats C71")
        if previous.get("max_train_bytes", 0) != args.max_train_bytes:
            raise ValueError(f"{args.out} a été produit avec un autre `--max-train-bytes`")
        arms_results = dict(previous.get("arms", {}))
        m6_report = previous.get("m6_state_tracking_8x")
        print(f"[C71] Reprise de {args.out} : bras déjà mesurés {sorted(arms_results)}", flush=True)

    # 1. Sonde pure M6 (suivi d'état Parity & S_3, 8× extrapolation, 3 graines)
    if m6_report is None:
        m6_report = run_m6_state_tracking_probe(device=device, n_steps=args.m6_steps)

    # 2. Charge trie, corpus D1 exact (9,84 M mots), KN5 et splits réels STRICTEMENT DISJOINTS
    trie = load_boundary_trie_json(CKPT_TRIE)
    corpus_b = build_multiregister_corpus()
    if args.max_train_bytes > 0:
        corpus_b = corpus_b[: args.max_train_bytes]
    train_ids = trie.encode(corpus_b)

    def _write_report() -> None:
        report: dict[str, object] = {
            "experiment_id": "C71",
            "corpus_bytes": len(corpus_b),
            "max_train_bytes": args.max_train_bytes,
            "train_tokens": len(train_ids),
            "vocab_size": len(trie.id2bytes),
            "m0_chunkwise_exactness": m0,
            "m6_state_tracking_8x": m6_report,
            "arms": arms_results,
            "seed_noise": _summarize_seed_noise(arms_results),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    _write_report()

    raw_fr_15m = TRAIN_PATH.read_bytes()[:15_000_000]
    kn5 = CompactKN5(trie, discount=0.75)
    kn5.fit(trie.encode(raw_fr_15m), min_ctx_c4=2, min_ctx_c5=2)

    val_ids = trie.encode(VALID_PATH.read_bytes()[:30_000])
    t20_b = TEST_PATH.read_bytes()[:20_000]
    t20_ids = trie.encode(t20_b)
    t128_b = TEST_PATH.read_bytes()[20_000:148_000]  # 128 Ko strictement disjoints de test_20k
    t128_ids = trie.encode(t128_b)

    # Tranches de même registre pour l'écart de généralisation : la tête du corpus est
    # `train.txt[:28 Mo]` (vu à l'entraînement), `valid.txt` en est strictement disjoint.
    seen_fr_b = corpus_b[: min(len(corpus_b), 28_000_000)]
    train_gap_slices = [
        (trie.encode(b), len(b)) for b in _even_slices(seen_fr_b, GAP_N_SLICES, GAP_SLICE_BYTES)
    ]
    valid_gap_slices = [
        (trie.encode(b), len(b))
        for b in _even_slices(VALID_PATH.read_bytes(), GAP_N_SLICES, GAP_SLICE_BYTES)
    ]

    runs_to_do: list[tuple[str, int]] = (
        [(args.arm, args.seed)]
        if args.arm
        else [
            *((arm, MAIN_SEED) for arm in ARMS),
            *((NOISE_ARM, seed) for seed in NOISE_REPLICA_SEEDS),
        ]
    )

    valid_raw_lines = [
        line.strip()
        for line in VALID_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
        if len(line.strip()) >= 80
    ]
    prose_prompts = [
        " ".join(line.split()[:8])
        for line in valid_raw_lines[:: max(1, len(valid_raw_lines) // 6)][:6]
    ]

    # Entraîne TOUS les bras (y compris A_gru_iso) sous le même schedule strict iso-budget
    for arm, seed in runs_to_do:
        run_key = arm if seed == MAIN_SEED else f"{arm}_seed{seed}"
        if run_key in arms_results:
            print(f"[C71] {run_key} déjà mesuré dans {args.out} : ignoré", flush=True)
            continue
        print(f"\n=== C71 ARM: {run_key} ===", flush=True)
        # La graine fixe aussi l'initialisation des poids, indépendamment de l'ordre des bras
        torch.manual_seed(seed)
        model = _build_arm_model(arm, trie)
        train_meta = train_lm_iso_budget(
            model,
            train_ids,
            n_epochs=args.epochs,
            batch_size=32,
            seq_len=256,
            lr_max=1.5e-3,
            seed=seed,
            label=run_key,
        )
        if args.max_train_bytes == 0:
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "arm": arm,
                    "seed": seed,
                    "state_dict": {
                        k: (v.cpu().half() if v.is_floating_point() else v.cpu())
                        for k, v in model.state_dict().items()
                    },
                },
                CKPT_DIR / f"c71_{run_key}.pt",
            )

        metrics = eval_arm_all_probes(
            model,
            trie,
            kn5,
            val_ids,
            t20_ids,
            len(t20_b),
            t128_ids,
            len(t128_b),
            train_gap_slices,
            valid_gap_slices,
        )
        prose_samples = sample_prose_continuations(model, trie, prose_prompts)
        arms_results[run_key] = {
            "seed": seed,
            "train": train_meta,
            **metrics,
            "prose_samples": prose_samples,
        }
        print(f"[C71 RESULT {run_key}] {json.dumps(arms_results[run_key])}", flush=True)
        _write_report()

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("SEED_NOISE:", json.dumps(_summarize_seed_noise(arms_results)), flush=True)
    print("\n=== C71 DONE ===", flush=True)


if __name__ == "__main__":
    main()
