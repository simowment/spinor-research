r"""C193 — Arène GPU unifiée en octets UTF-8 bruts (`UCLM_C193` vs `DeepSeekMini` vs `Qwen4Mini` vs `MSGDN_iso`).

Compare loyalement 4 architectures à iso-paramètres actifs (`< 2 %` sur `S ∈ {64, 144, 256, 512}`,
paramètres totaux MoE journalisés explicitement), en octets UTF-8 bruts (`|V| = 256`, 0 tokenizer,
`0 if modality`), toutes en `bf16` + `torch.compile` (`graph_count = 1, breaks = 0`) + `MTP (k=4)`
+ `Muon2D / AdamW` sur le même flux multi-domaines (`data/train_multidomain/` ou fallback `train.txt`)
et évaluées sans fuite sur les benchmarks modernes locaux (`data/benchmarks/`) + mécanique interne :

  1. **`UCLM_C193`** : tronc `MS-GDN` + cœur autonome bouclé `R = 1 -> 4/8` (`_run_core_step_3tok`)
     + mémoire vivante `Ark-vMF` à `BWT = 0` exact (porte d'écrasement par excès de facteur de Bayes
     `r = -expm1(-ReLU(log_bf))`, plancher hypersphérique `kappa_read >= sqrt(S ln S)`, adresse
     résiduelle rotative sans dérive `g_addr`, fusion bayésienne tronc–mémoire `1 - g_trunk * p_hit`)
     + persistance disque atomique `save_memory` / `load_memory` (`weights_only=True`) pour
     `(M_t, PY5, L_MDL)` + bibliothèque de lemmes MDL en octets bruts (`MDL_theta` exact en bits).
  2. **`DeepSeekMini`** : architecture frontière miniature **`MLA`** (*Multi-Head Latent Attention*
     compressée bas rang avec cache KV compressé) + **`DeepSeekMoE`** (`1` expert partagé + `8`
     experts routés `top-k = 2` en `ModuleList` de `nn.Linear` 2D routés dans `Muon2D`, équilibrage
     par biais dynamique *auxiliary-loss-free* mis à jour hors graphe compilé) + `MTP (k=4)`.
  3. **`Qwen4Mini`** : hybride frontière **`3× MS-GDN + 1× Causal Attention (RoPE + SDPA)`** + `MTP`.
  4. **`MSGDN_iso`** : témoin récurrent pur **`MS-GDN`** + `MTP (k=4)`.

Commandes :
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c193_frontier_arena.py --n0-only
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c193_frontier_arena.py --dry-run --s-width 256 --steps 4000
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c193_frontier_arena.py --smoke-cpu
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import sympy
import torch
import torch._dynamo as dynamo
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT))

from oracle.c73_gdn_muon_prose import Muon2D
from oracle.c185_msshkda import MSSHKDALayer, resolve_head_geometry
from oracle.c189_lang_bench import (
    BOS_BYTE,
    BYTE_VOCAB_SIZE,
    TOTAL_BYTE_TOKENS,
    TRAIN_CORPUS_PATH,
    VAL_BYTE_CUTOFF,
    VALID_CORPUS_PATH,
    WINDOW_LEN,
    LangForwardOutput,
    LangMemoryEpisode,
    LangMemProtocol,
    LangP6Episode,
    bytes_to_tensor,
    evaluate_suite_a_compression,
    evaluate_suite_b_p8_b7,
    evaluate_suite_d_p6_vnm,
    generate_lang_memory_episodes,
    generate_lang_p6_episodes,
)
from oracle.c189_uclm_lang import build_gauss_legendre_quadrature, log_z_vmf
from oracle.c191_uclm_gpu_scale import (
    CompactLODOPitmanYor,
    MTPForwardOutput,
    _CSROrderTable,
    _DynamicTrainEpisodeSampler,
    _run_core_step_3tok,
    compute_mtp_loss_tensors,
    resolve_default_enc_layers,
    resolve_loop_curriculum,
)
from oracle.c191_uclm_gpu_scale import (
    _run_msshkda_layer_causal as _run_msshkda_layer_causal_base,
)

D_NUM: int = 4
_EPS: float = 1e-6
_LOG_MASK_FLOOR: float = -1e9
RESULTS_OUT_PATH: Path = ROOT / "experiments" / "research" / "results" / "c193_frontier_arena.json"
BENCHMARKS_ROOT: Path = ROOT / "data" / "benchmarks"
TRAIN_MULTIDOMAIN_DIR: Path = ROOT / "data" / "train_multidomain"
WIKITEXT_TEST_PATH: Path = BENCHMARKS_ROOT / "wikitext103" / "test.txt"


# =============================================================================
# 0. Hook optionnel `fla-core==0.6.1` (`#189` / `#231`, 0 surcoût par défaut)
# =============================================================================


def _load_fla_chunk_gdn() -> Callable[..., tuple[Tensor, Tensor]] | None:
    """Charge `fla.ops.gated_delta_rule.chunk_gated_delta_rule` une seule fois à l'import."""
    try:
        mod = importlib.import_module("fla.ops.gated_delta_rule")
        fn = getattr(mod, "chunk_gated_delta_rule", None)
        return fn if callable(fn) else None
    except ImportError:
        return None


_FLA_CHUNK_GDN_FN: Callable[..., tuple[Tensor, Tensor]] | None = _load_fla_chunk_gdn()
_USE_FLA: bool = False


def is_fla_available() -> bool:
    """Indique si `fla-core` (`chunk_gated_delta_rule`) est importable."""
    return _FLA_CHUNK_GDN_FN is not None


def is_fla_enabled() -> bool:
    """Indique si le chemin `fla` est actuellement activé."""
    return _USE_FLA and (_FLA_CHUNK_GDN_FN is not None)


def set_fla_enabled(enabled: bool) -> bool:
    """Active/désactive le hook `fla` ; retourne `True` ssi actif et importable."""
    global _USE_FLA
    _USE_FLA = bool(enabled) and (_FLA_CHUNK_GDN_FN is not None)
    return _USE_FLA


def _call_fla_chunk_gdn_raw(
    q_bt: Tensor,
    k_bt: Tensor,
    v_bt: Tensor,
    g_bt: Tensor,
    beta_bt: Tensor,
    s_init: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Appelle `fla` avec le mapping exact `#189` (`[B, T, H, K]`, `g=log(alpha)`, `scale=1.0`)."""
    assert _FLA_CHUNK_GDN_FN is not None
    out, final_state = _FLA_CHUNK_GDN_FN(
        q_bt,
        k_bt,
        v_bt,
        g=g_bt,
        beta=beta_bt,
        scale=1.0,
        initial_state=s_init,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
    )
    return out, final_state


@torch.library.custom_op("c193::fla_chunk_gdn", mutates_args=())
def _fla_chunk_gdn_op(
    q_bt: Tensor,
    k_bt: Tensor,
    v_bt: Tensor,
    g_bt: Tensor,
    beta_bt: Tensor,
    s_init: Tensor,
    has_init: bool,
) -> tuple[Tensor, Tensor]:
    """Opération personnalisée `torch.compile`-sûre encapsulant `chunk_gated_delta_rule`."""
    init_arg: Tensor | None = s_init if has_init else None
    y_bt, st_out = _call_fla_chunk_gdn_raw(q_bt, k_bt, v_bt, g_bt, beta_bt, init_arg)
    return y_bt, st_out


@_fla_chunk_gdn_op.register_fake
def _fla_chunk_gdn_fake(
    q_bt: Tensor,
    k_bt: Tensor,
    v_bt: Tensor,
    g_bt: Tensor,
    beta_bt: Tensor,
    s_init: Tensor,
    has_init: bool,
) -> tuple[Tensor, Tensor]:
    del g_bt, beta_bt, has_init
    bsz, _, n_h, k_dim = q_bt.shape
    v_dim = v_bt.shape[-1]
    y_fake = torch.empty_like(v_bt)
    st_fake = torch.empty((bsz, n_h, k_dim, v_dim), dtype=s_init.dtype, device=k_bt.device)
    return y_fake, st_fake


def _fla_chunk_gdn_setup_ctx(
    ctx: torch.autograd.function.FunctionCtx,
    inputs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, bool],
    output: tuple[Tensor, Tensor],
) -> None:
    del output
    q_bt, k_bt, v_bt, g_bt, beta_bt, s_init, has_init = inputs
    ctx.save_for_backward(q_bt, k_bt, v_bt, g_bt, beta_bt, s_init)
    ctx.has_init = has_init  # type: ignore[attr-defined]


def _fla_chunk_gdn_backward(
    ctx: torch.autograd.function.FunctionCtx,
    grad_y: Tensor,
    grad_st: Tensor,
) -> tuple[
    Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, None
]:
    saved: tuple[Tensor, ...] = ctx.saved_tensors  # type: ignore[attr-defined]
    q_bt, k_bt, v_bt, g_bt, beta_bt, s_init = saved
    has_init: bool = bool(ctx.has_init)  # type: ignore[attr-defined]
    q_d = q_bt.detach().requires_grad_(True)
    k_d = k_bt.detach().requires_grad_(True)
    v_d = v_bt.detach().requires_grad_(True)
    g_d = g_bt.detach().requires_grad_(True)
    b_d = beta_bt.detach().requires_grad_(True)
    s_d = s_init.detach().requires_grad_(True)
    with torch.enable_grad():
        y_o, st_o = _call_fla_chunk_gdn_raw(q_d, k_d, v_d, g_d, b_d, s_d if has_init else None)
        grads = torch.autograd.grad(
            outputs=(y_o, st_o),
            inputs=(q_d, k_d, v_d, g_d, b_d, s_d) if has_init else (q_d, k_d, v_d, g_d, b_d),
            grad_outputs=(grad_y, grad_st),
            allow_unused=True,
        )
    if has_init:
        return grads[0], grads[1], grads[2], grads[3], grads[4], grads[5], None
    return grads[0], grads[1], grads[2], grads[3], grads[4], None, None


_fla_chunk_gdn_op.register_autograd(_fla_chunk_gdn_backward, setup_context=_fla_chunk_gdn_setup_ctx)


def _run_msshkda_layer_causal(
    layer: MSSHKDALayer,
    x: Tensor,
    state: Tensor | None = None,
    chunk_size: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Dépêche `MSSHKDALayer` vers `fla` (`CUDA` & `d_k>=16` & `--use-fla`) ou le noyau exact `C191`."""
    if not _USE_FLA or _FLA_CHUNK_GDN_FN is None or x.device.type != "cuda" or layer.head_dim < 16:
        return _run_msshkda_layer_causal_base(layer, x, state=state, chunk_size=chunk_size)

    assert not layer.use_spherical and layer.use_delta and layer.sign_proj is None
    bsz, t_len, _ = x.shape
    dev = x.device
    h_in = layer.ln1(x)
    q_lin = layer.q_proj(h_in).view(bsz, t_len, layer.n_heads, layer.head_dim)
    k_lin = layer.k_proj(h_in).view(bsz, t_len, layer.n_heads, layer.head_dim)
    v_lin = layer.v_proj(h_in).view(bsz, t_len, layer.n_heads, layer.head_dim)
    z_a = layer.alpha_proj(h_in)
    z_b = layer.beta_proj(h_in)

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        q_bt = F.normalize(q_lin.float(), dim=-1).contiguous()
        k_bt = F.normalize(k_lin.float(), dim=-1).contiguous()
        v_bt = v_lin.float().contiguous()
        exps = layer.decay_exps.float().view(1, 1, layer.n_heads)
        alpha_bt = torch.exp(-exps * F.softplus(-z_a.float())).clamp(min=1e-5)
        g_bt = torch.log(alpha_bt.clamp(min=1e-6)).contiguous()
        beta_bt = (2.0 * torch.sigmoid(z_b.float())).contiguous()
        has_init = state is not None
        s_in = (
            state.float().contiguous()
            if state is not None
            else torch.zeros(
                (bsz, layer.n_heads, layer.head_dim, layer.head_dim),
                dtype=torch.float32,
                device=dev,
            )
        )
        y_bt, new_state = _fla_chunk_gdn_op(q_bt, k_bt, v_bt, g_bt, beta_bt, s_in, has_init)

    y = y_bt.to(dtype=x.dtype).reshape(bsz, t_len, layer.proj_dim)
    x_mid = x + layer.o_proj(y)
    h2 = layer.ln2(x_mid)
    x_out = x_mid + layer.w_down(F.silu(layer.w_gate(h2)) * layer.w_up(h2))
    return x_out, new_state


# =============================================================================
# 1. Contrats canoniques (`C193` spec §5) & briques frontières réutilisables
# =============================================================================


@dataclass(frozen=True)
class UnifiedByteBatch:
    """Lot homogène multimodal `D3/D4` : octets bruts `0..256` + canal numérique continu `D_NUM=4`."""

    byte_tokens: Tensor  # LongTensor [B, T] dans [0, 256]
    num_feats: Tensor  # FloatTensor [B, T, 4] (zéros exacts sur texte pur)
    valid_mask: Tensor  # BoolTensor [B, T]
    bench_meta: str = "unified"  # Diagnostic éval seul — jamais lu par un modèle


@dataclass(frozen=True)
class VerifierResult:
    """Résultat déterministe d'un vérificateur exécutable externe (`Python`, `SymPy`, `ARC`)."""

    passed: bool
    partial_score: float
    feedback_bytes: bytes
    falsified_lemmas: tuple[str, ...] = ()


class ExecutableVerifier(Protocol):
    """Contrat externe de vérification déterministe (jamais intégré dans les poids d'un modèle)."""

    def verify(self, task_id: str, candidate_bytes: bytes, lib_bytes: bytes) -> VerifierResult:
        """Exécute la vérification déterministe de `candidate_bytes` avec bibliothèque `lib_bytes`."""
        ...


def resolve_qwen4_ffn_dim(s_width: int) -> int:
    """Calibre uniformément la largeur SwiGLU des couches Attention de `Qwen4Mini` (`D4`)."""
    return max(32, round((2.03 * float(s_width)) / 8.0) * 8)


def resolve_deepseek_expert_dim(s_width: int) -> int:
    """Calibre uniformément la largeur d'expert `DeepSeekMoE` à iso-paramètres actifs (`D4`)."""
    return max(16, round((0.83 * float(s_width)) / 4.0) * 4)


def _apply_rope_fp32(x: Tensor, pos_offset: int) -> Tensor:
    """Applique un plongement rotatif `RoPE` exact en `fp32` sur `[B, H, T, D_rot]` (`D_rot` pair).

    Calcule les fréquences à la volée pour toute position `pos_offset .. pos_offset + T - 1`
    (aucune table de longueur maximale figée, 0 graph break sous `torch.compile`).
    """
    t_len = int(x.shape[2])
    d_rot = int(x.shape[3])
    half = d_rot // 2
    dev = x.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        x_f = x.float()
        pos = torch.arange(pos_offset, pos_offset + t_len, device=dev, dtype=torch.float32)
        idx = torch.arange(0, half, device=dev, dtype=torch.float32)
        inv_freq = torch.pow(10000.0, -(2.0 * idx) / float(d_rot))
        ang = pos.unsqueeze(1) * inv_freq.unsqueeze(0)  # [T, half]
        cos_t = torch.cos(ang).view(1, 1, t_len, half)
        sin_t = torch.sin(ang).view(1, 1, t_len, half)
        x_even = x_f[..., 0::2]
        x_odd = x_f[..., 1::2]
        y_even = x_even * cos_t - x_odd * sin_t
        y_odd = x_even * sin_t + x_odd * cos_t
        out = torch.stack([y_even, y_odd], dim=-1).reshape(x.shape)
    return out.to(dtype=x.dtype)


def _causal_sdpa_with_past(
    q: Tensor,
    k_full: Tensor,
    v_full: Tensor,
    past_len: int,
) -> Tensor:
    """Exécute `F.scaled_dot_product_attention` causal exact avec ou sans cache KV préalable."""
    t_q = int(q.shape[2])
    t_kv = int(k_full.shape[2])
    if past_len == 0 and t_q == t_kv:
        return F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)
    dev = q.device
    q_pos = torch.arange(past_len, past_len + t_q, device=dev).unsqueeze(1)
    kv_pos = torch.arange(0, t_kv, device=dev).unsqueeze(0)
    attn_mask = kv_pos <= q_pos  # BoolTensor [T_q, T_kv]
    return F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask)


class SwiGLUExpert(nn.Module):
    """Expert FFN `SwiGLU` à 3 matrices linéaires 2D pures (`Muon2D`-natif, 0 tenseur 3D)."""

    def __init__(self, s_width: int, d_hidden: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(s_width, d_hidden, bias=False)
        self.w_up = nn.Linear(s_width, d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, s_width, bias=False)
        nn.init.normal_(self.w_gate.weight, std=0.02)
        nn.init.normal_(self.w_up.weight, std=0.02)
        nn.init.normal_(self.w_down.weight, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        """Calcule `W_down(SiLU(W_gate x) * W_up x)`."""
        out: Tensor = self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        return out


class CausalRoPEAttentionLayer(nn.Module):
    """Couche Attention causale `RoPE + SDPA` + `SwiGLU` avec cache KV exact (`Qwen4Mini`)."""

    def __init__(self, s_width: int, d_ff: int) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_heads, self.head_dim = resolve_head_geometry(s_width)
        self.ln1 = nn.LayerNorm(s_width)
        self.q_proj = nn.Linear(s_width, s_width, bias=False)
        self.k_proj = nn.Linear(s_width, s_width, bias=False)
        self.v_proj = nn.Linear(s_width, s_width, bias=False)
        self.o_proj = nn.Linear(s_width, s_width, bias=False)
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            nn.init.normal_(proj.weight, std=0.02)
        self.ln2 = nn.LayerNorm(s_width)
        self.ffn = SwiGLUExpert(s_width, d_ff)

    def forward_train(self, x: Tensor) -> Tensor:
        """Passe d'entraînement sans cache KV (100 % statique `torch.compile`, 0 graph break)."""
        bsz, t_len, _ = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope_fp32(q, pos_offset=0)
        k = _apply_rope_fp32(k, pos_offset=0)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y_flat = y.transpose(1, 2).contiguous().view(bsz, t_len, self.s_width)
        x = x + self.o_proj(y_flat)
        out: Tensor = x + self.ffn(self.ln2(x))
        return out

    def forward_cached(
        self,
        x: Tensor,
        kv_state: tuple[Tensor, Tensor] | None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Passe incrémentale causale exacte avec cache `(K, V)` (`fp32` sur le cache)."""
        bsz, t_len, _ = x.shape
        past_len = 0 if kv_state is None else int(kv_state[0].shape[2])
        h = self.ln1(x)
        q = self.q_proj(h).view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope_fp32(q, pos_offset=past_len)
        k = _apply_rope_fp32(k, pos_offset=past_len)
        if kv_state is not None:
            k_full = torch.cat([kv_state[0].to(dtype=k.dtype), k], dim=2)
            v_full = torch.cat([kv_state[1].to(dtype=v.dtype), v], dim=2)
        else:
            k_full = k
            v_full = v
        y = _causal_sdpa_with_past(q, k_full, v_full, past_len=past_len)
        y_flat = y.transpose(1, 2).contiguous().view(bsz, t_len, self.s_width)
        x = x + self.o_proj(y_flat)
        x = x + self.ffn(self.ln2(x))
        return x, (k_full.float(), v_full.float())


class MLAAttentionLayer(nn.Module):
    """*Multi-Head Latent Attention* (`DeepSeek-V2/V3`) avec compression bas rang Q/KV & RoPE découplé."""

    def __init__(self, s_width: int) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_heads, self.head_dim = resolve_head_geometry(s_width)
        self.d_c = max(16, s_width // 4)
        self.d_q = max(32, s_width // 2)
        self.d_rope = max(4, (self.head_dim // 2) & ~1)
        self.d_nope = self.head_dim - self.d_rope
        assert self.d_rope >= 2 and self.d_nope >= 2 and self.d_rope % 2 == 0

        self.ln1 = nn.LayerNorm(s_width)
        self.w_dq = nn.Linear(s_width, self.d_q, bias=False)
        self.ln_q = nn.LayerNorm(self.d_q)
        self.w_uq = nn.Linear(self.d_q, self.n_heads * self.d_nope, bias=False)
        self.w_qr = nn.Linear(self.d_q, self.n_heads * self.d_rope, bias=False)

        self.w_dkv = nn.Linear(s_width, self.d_c, bias=False)
        self.ln_kv = nn.LayerNorm(self.d_c)
        self.w_uk = nn.Linear(self.d_c, self.n_heads * self.d_nope, bias=False)
        self.w_uv = nn.Linear(self.d_c, self.s_width, bias=False)
        self.w_kr = nn.Linear(s_width, self.d_rope, bias=False)
        self.o_proj = nn.Linear(s_width, s_width, bias=False)
        for proj in (
            self.w_dq,
            self.w_uq,
            self.w_qr,
            self.w_dkv,
            self.w_uk,
            self.w_uv,
            self.w_kr,
            self.o_proj,
        ):
            nn.init.normal_(proj.weight, std=0.02)

    def _project_kv_from_latent(self, c_kv: Tensor, k_rope: Tensor) -> tuple[Tensor, Tensor]:
        """Reconstruit `(K, V)` multi-têtes depuis le cache compressé `(c_kv, k_rope)`."""
        bsz, t_kv, _ = c_kv.shape
        k_nope = self.w_uk(c_kv).view(bsz, t_kv, self.n_heads, self.d_nope).transpose(1, 2)
        k_r_exp = k_rope.unsqueeze(1).expand(bsz, self.n_heads, t_kv, self.d_rope)
        k_full = torch.cat([k_nope, k_r_exp], dim=-1)
        v_full = self.w_uv(c_kv).view(bsz, t_kv, self.n_heads, self.head_dim).transpose(1, 2)
        return k_full, v_full

    def forward_train(self, x: Tensor) -> Tensor:
        """Passe MLA d'entraînement sans cache (statique `torch.compile`, 0 graph break)."""
        bsz, t_len, _ = x.shape
        h = self.ln1(x)
        c_q = self.ln_q(self.w_dq(h))
        q_nope = self.w_uq(c_q).view(bsz, t_len, self.n_heads, self.d_nope).transpose(1, 2)
        q_rope = _apply_rope_fp32(
            self.w_qr(c_q).view(bsz, t_len, self.n_heads, self.d_rope).transpose(1, 2),
            pos_offset=0,
        )
        q = torch.cat([q_nope, q_rope], dim=-1)

        c_kv = self.ln_kv(self.w_dkv(h))
        k_rope = _apply_rope_fp32(
            self.w_kr(h).view(bsz, t_len, 1, self.d_rope).transpose(1, 2),
            pos_offset=0,
        ).squeeze(1)
        k_full, v_full = self._project_kv_from_latent(c_kv, k_rope)
        y = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)
        y_flat = y.transpose(1, 2).contiguous().view(bsz, t_len, self.s_width)
        out: Tensor = x + self.o_proj(y_flat)
        return out

    def forward_cached(
        self,
        x: Tensor,
        latent_cache: tuple[Tensor, Tensor] | None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Passe MLA incrémentale avec cache KV compressé `(c_kv [B,T,d_c], k_rope [B,T,d_rope])`."""
        bsz, t_len, _ = x.shape
        past_len = 0 if latent_cache is None else int(latent_cache[0].shape[1])
        h = self.ln1(x)
        c_q = self.ln_q(self.w_dq(h))
        q_nope = self.w_uq(c_q).view(bsz, t_len, self.n_heads, self.d_nope).transpose(1, 2)
        q_rope = _apply_rope_fp32(
            self.w_qr(c_q).view(bsz, t_len, self.n_heads, self.d_rope).transpose(1, 2),
            pos_offset=past_len,
        )
        q = torch.cat([q_nope, q_rope], dim=-1)

        c_kv_cur = self.ln_kv(self.w_dkv(h))
        k_rope_cur = _apply_rope_fp32(
            self.w_kr(h).view(bsz, t_len, 1, self.d_rope).transpose(1, 2),
            pos_offset=past_len,
        ).squeeze(1)
        if latent_cache is not None:
            c_kv_all = torch.cat([latent_cache[0].to(dtype=c_kv_cur.dtype), c_kv_cur], dim=1)
            k_rope_all = torch.cat([latent_cache[1].to(dtype=k_rope_cur.dtype), k_rope_cur], dim=1)
        else:
            c_kv_all = c_kv_cur
            k_rope_all = k_rope_cur
        k_full, v_full = self._project_kv_from_latent(c_kv_all, k_rope_all)
        y = _causal_sdpa_with_past(q, k_full, v_full, past_len=past_len)
        y_flat = y.transpose(1, 2).contiguous().view(bsz, t_len, self.s_width)
        out: Tensor = x + self.o_proj(y_flat)
        return out, (c_kv_all.float(), k_rope_all.float())


class DeepSeekMoELayer(nn.Module):
    """Couche `DeepSeekMoE` (`1` expert partagé + `E` experts routés `top-k` + biais sans perte aux.).

    Conception stricte (`#145` pt. 1) :
      - Chaque expert est stocké comme `SwiGLUExpert` (`nn.Linear` 2D) dans `nn.ModuleList`,
        garantissant que 100 % des poids experts entrent dans `Muon2D`.
      - Le dispatch top-k est 100 % statique (zéro `bincount`, zéro mutation de `expert_bias`
        dans `forward`) pour garantir `torch._dynamo.explain` `(graph_count=1, breaks=0)`.
      - La charge moyenne `mean_load` (`[E]` fp32) est retournée sans effet de bord pour mise à
        jour post-pas *auxiliary-loss-free* `expert_bias += u * sign(top_k/E - load)`.
    """

    expert_bias: Tensor

    def __init__(
        self,
        s_width: int,
        d_expert: int,
        n_routed: int = 8,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.d_expert = d_expert
        self.n_routed = n_routed
        self.top_k = top_k
        self.ln2 = nn.LayerNorm(s_width)
        self.router = nn.Linear(s_width, n_routed, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.register_buffer("expert_bias", torch.zeros(n_routed, dtype=torch.float32))
        self.shared_expert = SwiGLUExpert(s_width, d_expert)
        self.routed_experts = nn.ModuleList(
            [SwiGLUExpert(s_width, d_expert) for _ in range(n_routed)]
        )

    def active_and_total_params(self) -> tuple[int, int]:
        """Retourne `(params_actifs_par_jeton, params_totaux)` de la couche MoE."""
        shared_p = sum(p.numel() for p in self.shared_expert.parameters() if p.requires_grad)
        one_routed_p = sum(
            p.numel() for p in self.routed_experts[0].parameters() if p.requires_grad
        )
        other_p = sum(p.numel() for p in self.ln2.parameters() if p.requires_grad) + sum(
            p.numel() for p in self.router.parameters() if p.requires_grad
        )
        active = other_p + shared_p + self.top_k * one_routed_p
        total = other_p + shared_p + self.n_routed * one_routed_p
        return active, total

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Exécute `shared + sum_{e in top_k} g_e * expert_e(ln2(x))` et retourne `(y, load_e)`."""
        h = self.ln2(x)
        dev = h.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            scores = torch.sigmoid(F.linear(h.float(), self.router.weight.float()))  # [B, T, E]
            sel_scores = scores + self.expert_bias.view(1, 1, self.n_routed)
            _, topk_idx = torch.topk(sel_scores, k=self.top_k, dim=-1)
            raw_w = scores.gather(-1, topk_idx)
            gate_w = raw_w / raw_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            route_w = torch.zeros_like(scores).scatter(-1, topk_idx, gate_w)
            active_mask = torch.zeros_like(scores).scatter(-1, topk_idx, torch.ones_like(gate_w))
            mean_load = active_mask.mean(dim=(0, 1))  # [E] fp32

        out = self.shared_expert(h)
        route_w_cast = route_w.to(dtype=out.dtype)
        for idx, expert in enumerate(self.routed_experts):
            assert isinstance(expert, SwiGLUExpert)
            out = out + route_w_cast[..., idx : idx + 1] * expert(h)
        return x + out, mean_load


# =============================================================================
# 2. Les 4 modèles de l'arène (`UCLM_C193`, `DeepSeekMini`, `Qwen4Mini`, `MSGDN_iso`)
# =============================================================================


@dataclass(frozen=True)
class UCLMC193MemoryState:
    """État récurrent $O(1)$ + mémoire vivante `Ark-vMF` persistante + registre de lemmes `L_MDL`."""

    rot_state: Tensor | None
    enc_states: tuple[Tensor | None, ...]
    last_byte: Tensor  # LongTensor [B, 1]
    last_h: Tensor | None  # FloatTensor [B, S] (état d'adressage `h_addr` du dernier octet ingéré)
    tail_bytes: tuple[bytes, ...]
    keys_1: Tensor  # FloatTensor [B, N, S]
    keys_2: Tensor  # FloatTensor [B, N, S]
    vals: Tensor  # FloatTensor [B, N, S]
    log_weights: Tensor  # FloatTensor [B, N]
    lemma_entries: tuple[tuple[str, bytes, int, int], ...] = ()

    def lemma_prefix_bytes(self) -> bytes:
        """Concatène exactement les octets UTF-8 des lemmes actifs (pour parité de contexte)."""
        return b"".join(entry[1] for entry in self.lemma_entries)


def falsify_lemma_in_memory(
    memory_state: UCLMC193MemoryState, lemma_id: str
) -> UCLMC193MemoryState:
    """Falsifie en `O(1)` un lemme réfuté par un vérificateur (`log_weights[:, start:end] = -inf`).

    Garantit `BWT = 0.0` exact sur tous les autres slots et retire `lemma_id` du registre actif.
    """
    lw = memory_state.log_weights.clone()
    remaining: list[tuple[str, bytes, int, int]] = []
    for lid, lbytes, start, end in memory_state.lemma_entries:
        if lid == lemma_id:
            if 0 <= start < end <= int(lw.shape[1]):
                lw[:, start:end] = float("-inf")
        else:
            remaining.append((lid, lbytes, start, end))
    return UCLMC193MemoryState(
        rot_state=memory_state.rot_state,
        enc_states=memory_state.enc_states,
        last_byte=memory_state.last_byte,
        last_h=memory_state.last_h,
        tail_bytes=memory_state.tail_bytes,
        keys_1=memory_state.keys_1,
        keys_2=memory_state.keys_2,
        vals=memory_state.vals,
        log_weights=lw,
        lemma_entries=tuple(remaining),
    )


def reset_session_states(memory_state: UCLMC193MemoryState) -> UCLMC193MemoryState:
    """Réinitialise le flux rapide (`enc_states`, `rot_state`, `last_h`) entre sessions.

    Préserve intégralement `M_t = (keys_1, keys_2, vals, log_weights)` et `lemma_entries`
    sans `.detach()`, tout en réarmant `last_byte = BOS_BYTE` et `tail_bytes = b""`.
    """
    bsz = int(memory_state.last_byte.shape[0])
    return UCLMC193MemoryState(
        rot_state=None,
        enc_states=tuple(None for _ in memory_state.enc_states),
        last_byte=torch.full_like(memory_state.last_byte, BOS_BYTE),
        last_h=None,
        tail_bytes=tuple(b"" for _ in range(bsz)),
        keys_1=memory_state.keys_1,
        keys_2=memory_state.keys_2,
        vals=memory_state.vals,
        log_weights=memory_state.log_weights,
        lemma_entries=memory_state.lemma_entries,
    )


def save_memory(
    path: Path,
    memory_state: UCLMC193MemoryState,
    py5_memory: CompactLODOPitmanYor | None = None,
) -> None:
    """Sauvegarde atomiquement `(M_t, PY5, L_MDL)` en un fichier `.pt` pur `weights_only=True`.

    Garantit zéro pickle arbitraire : les métadonnées (`tail_bytes`, `lemma_entries`, en-tête `PY5`)
    sont sérialisées en UTF-8 JSON dans un tenseur `torch.uint8`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, Tensor] = {
        "last_byte": memory_state.last_byte.detach().cpu(),
        "keys_1": memory_state.keys_1.detach().cpu().float(),
        "keys_2": memory_state.keys_2.detach().cpu().float(),
        "vals": memory_state.vals.detach().cpu().float(),
        "log_weights": memory_state.log_weights.detach().cpu().float(),
    }
    if memory_state.rot_state is not None:
        tensors["rot_state"] = memory_state.rot_state.detach().cpu().float()
    if memory_state.last_h is not None:
        tensors["last_h"] = memory_state.last_h.detach().cpu().float()

    enc_present: list[bool] = []
    for idx, st in enumerate(memory_state.enc_states):
        if st is not None:
            enc_present.append(True)
            tensors[f"enc_state_{idx}"] = st.detach().cpu().float()
        else:
            enc_present.append(False)

    py5_meta: dict[str, object] | None = None
    if py5_memory is not None:
        py5_meta = {
            "max_order": py5_memory.max_order,
            "discount": py5_memory.discount,
            "train_sha256": py5_memory.train_sha256,
            "train_nbytes": py5_memory.train_nbytes,
            "build_sec": py5_memory.build_sec,
        }
        for order_i, tbl in enumerate(py5_memory.tables):
            tensors[f"py5_o{order_i}_ctx_keys"] = torch.from_numpy(
                tbl.ctx_keys.view(np.int64).copy()
            )
            tensors[f"py5_o{order_i}_ctx_ptr"] = torch.from_numpy(tbl.ctx_ptr.copy())
            tensors[f"py5_o{order_i}_ctx_tot"] = torch.from_numpy(tbl.ctx_tot.copy())
            tensors[f"py5_o{order_i}_ctx_uniq"] = torch.from_numpy(tbl.ctx_uniq.copy())
            tensors[f"py5_o{order_i}_tok_ids"] = torch.from_numpy(tbl.tok_ids.copy())
            tensors[f"py5_o{order_i}_tok_cnts"] = torch.from_numpy(tbl.tok_cnts.copy())

    meta_obj: dict[str, object] = {
        "version": 1,
        "enc_present": enc_present,
        "tail_bytes_hex": [tb.hex() for tb in memory_state.tail_bytes],
        "lemma_entries": [
            {"id": lid, "bytes_hex": lbytes.hex(), "start": start, "end": end}
            for lid, lbytes, start, end in memory_state.lemma_entries
        ],
        "py5_meta": py5_meta,
    }
    meta_raw = json.dumps(meta_obj, ensure_ascii=True).encode("utf-8")
    tensors["meta_json_u8"] = torch.tensor(list(meta_raw), dtype=torch.uint8)

    tmp = path.with_suffix(".pt.tmp")
    torch.save(tensors, tmp)
    os.replace(tmp, path)


def load_memory(
    path: Path,
    device: torch.device,
) -> tuple[UCLMC193MemoryState, CompactLODOPitmanYor | None]:
    """Recharge `(M_t, PY5, L_MDL)` depuis `path` en mode strict `weights_only=True`."""
    blob_raw = torch.load(path, map_location="cpu", weights_only=True)
    assert isinstance(blob_raw, dict)
    tensors: dict[str, Tensor] = {str(k): v for k, v in blob_raw.items() if isinstance(v, Tensor)}
    meta_bytes = bytes(int(x) for x in tensors["meta_json_u8"].tolist())
    meta_obj = json.loads(meta_bytes.decode("utf-8"))
    assert isinstance(meta_obj, dict)

    enc_present_raw = meta_obj["enc_present"]
    assert isinstance(enc_present_raw, list)
    enc_states: list[Tensor | None] = []
    for idx, has_st in enumerate(enc_present_raw):
        if bool(has_st):
            enc_states.append(tensors[f"enc_state_{idx}"].to(device=device, dtype=torch.float32))
        else:
            enc_states.append(None)

    tail_hex_raw = meta_obj["tail_bytes_hex"]
    assert isinstance(tail_hex_raw, list)
    tail_bytes = tuple(bytes.fromhex(str(h)) for h in tail_hex_raw)

    lemmas_raw = meta_obj["lemma_entries"]
    assert isinstance(lemmas_raw, list)
    lemma_entries: list[tuple[str, bytes, int, int]] = []
    for item in lemmas_raw:
        assert isinstance(item, dict)
        lemma_entries.append(
            (
                str(item["id"]),
                bytes.fromhex(str(item["bytes_hex"])),
                int(item["start"]),
                int(item["end"]),
            )
        )

    mem_state = UCLMC193MemoryState(
        rot_state=(
            tensors["rot_state"].to(device=device, dtype=torch.float32)
            if "rot_state" in tensors
            else None
        ),
        enc_states=tuple(enc_states),
        last_byte=tensors["last_byte"].to(device=device, dtype=torch.long),
        last_h=(
            tensors["last_h"].to(device=device, dtype=torch.float32)
            if "last_h" in tensors
            else None
        ),
        tail_bytes=tail_bytes,
        keys_1=tensors["keys_1"].to(device=device, dtype=torch.float32),
        keys_2=tensors["keys_2"].to(device=device, dtype=torch.float32),
        vals=tensors["vals"].to(device=device, dtype=torch.float32),
        log_weights=tensors["log_weights"].to(device=device, dtype=torch.float32),
        lemma_entries=tuple(lemma_entries),
    )

    py5_loaded: CompactLODOPitmanYor | None = None
    py5_meta = meta_obj.get("py5_meta")
    if isinstance(py5_meta, dict):
        max_o = int(py5_meta["max_order"])
        csr_tables: list[_CSROrderTable] = []
        for order_i in range(max_o + 1):
            csr_tables.append(
                _CSROrderTable(
                    ctx_keys=tensors[f"py5_o{order_i}_ctx_keys"].numpy().view(np.uint64).copy(),
                    ctx_ptr=tensors[f"py5_o{order_i}_ctx_ptr"].numpy().astype(np.int32, copy=True),
                    ctx_tot=tensors[f"py5_o{order_i}_ctx_tot"].numpy().astype(np.int32, copy=True),
                    ctx_uniq=tensors[f"py5_o{order_i}_ctx_uniq"]
                    .numpy()
                    .astype(np.int32, copy=True),
                    tok_ids=tensors[f"py5_o{order_i}_tok_ids"].numpy().astype(np.uint8, copy=True),
                    tok_cnts=tensors[f"py5_o{order_i}_tok_cnts"]
                    .numpy()
                    .astype(np.int32, copy=True),
                )
            )
        py5_loaded = CompactLODOPitmanYor(
            tables=tuple(csr_tables),
            max_order=max_o,
            discount=float(py5_meta["discount"]),
            train_sha256=str(py5_meta["train_sha256"]),
            train_nbytes=int(py5_meta["train_nbytes"]),
            build_sec=float(py5_meta["build_sec"]),
        )
    return mem_state, py5_loaded


class UCLMC193Model(nn.Module):
    """Architecture unifiée `UCLM_C193` (octets bruts + `x_num`, `BWT = 0` exact, persistance `M_t`)."""

    rot_gammas: Tensor
    rot_omegas: Tensor
    rot_sig: Tensor
    rot_k_re: Tensor
    rot_k_im: Tensor
    rot_pf0_re: Tensor
    rot_pf0_im: Tensor
    gl_nodes: Tensor
    gl_weights: Tensor

    def __init__(
        self,
        s_width: int = 256,
        n_enc_layers: int | None = None,
        py5_memory: CompactLODOPitmanYor | None = None,
        use_living_mem: bool = True,
        use_py5: bool = True,
        mtp_k: int = 4,
        gl_points: int = 128,
        chunk_size: int = 64,
        py5_dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_heads, self.head_dim = resolve_head_geometry(s_width)
        self.n_enc_layers = (
            resolve_default_enc_layers(s_width) if n_enc_layers is None else n_enc_layers
        )
        self.use_living_mem = use_living_mem
        self.use_py5 = use_py5
        self.mtp_k = max(1, mtp_k)
        self.chunk_size = chunk_size
        self.py5_dropout = py5_dropout
        self.py5_memory: CompactLODOPitmanYor | None = py5_memory if use_py5 else None
        self.py5_max_order = 5 if self.py5_memory is None else self.py5_memory.max_order

        # Plongement homogène multimodal `D4` (0 if modality ; `w_num(asinh(0)) === 0` exact)
        self.emb = nn.Embedding(TOTAL_BYTE_TOKENS, s_width)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.w_num = nn.Linear(D_NUM, s_width, bias=False)
        nn.init.normal_(self.w_num.weight, std=0.02)

        # Filtre causal rotatif multi-échelles (`O(1)` état, 0 dérive fast-weight)
        self.n_rot_pairs = self.head_dim // 2
        gammas = torch.exp(
            torch.linspace(math.log(0.25), math.log(0.985), self.n_heads, dtype=torch.float32)
        )
        omegas = torch.exp(
            torch.linspace(math.log(0.05), math.log(1.6), self.n_rot_pairs, dtype=torch.float32)
        )
        sig = torch.sqrt(1.0 - gammas.pow(2))
        self.register_buffer("rot_gammas", gammas)
        self.register_buffer("rot_omegas", omegas)
        self.register_buffer("rot_sig", sig)

        idx = torch.arange(chunk_size, dtype=torch.float32)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        causal_tril = (diff >= 0).float()
        pow_diff = torch.where(diff >= 0, diff, torch.zeros_like(diff))
        g_hp = gammas.view(self.n_heads, 1, 1, 1)
        w_hp = omegas.view(1, self.n_rot_pairs, 1, 1)
        mag = torch.pow(g_hp, pow_diff.view(1, 1, chunk_size, chunk_size)) * causal_tril.view(
            1, 1, chunk_size, chunk_size
        )
        ang = w_hp * pow_diff.view(1, 1, chunk_size, chunk_size)
        self.register_buffer("rot_k_re", mag * torch.cos(ang))
        self.register_buffer("rot_k_im", mag * torch.sin(ang))

        step_pow = (idx + 1.0).view(1, 1, chunk_size)
        p0_mag = torch.pow(gammas.view(self.n_heads, 1, 1), step_pow)
        p0_ang = omegas.view(1, self.n_rot_pairs, 1) * step_pow
        self.register_buffer("rot_pf0_re", p0_mag * torch.cos(p0_ang))
        self.register_buffer("rot_pf0_im", p0_mag * torch.sin(p0_ang))
        self.g_ms = nn.Parameter(torch.full((s_width,), 0.25))

        # Tronc encodeur profond `MS-GDN` + cœur autonome bouclé partagé (`R` sans indice `r`)
        self.enc_layers = nn.ModuleList(
            [
                MSSHKDALayer(
                    s_width=s_width,
                    chunk_size=chunk_size,
                    use_multiscale=True,
                    use_spherical=False,
                    use_delta=True,
                )
                for _ in range(self.n_enc_layers)
            ]
        )
        self.core_layer = MSSHKDALayer(
            s_width=s_width,
            chunk_size=chunk_size,
            use_multiscale=True,
            use_spherical=False,
            use_delta=True,
        )

        # Injection mémoire analytique de surface `LODO-PY5`
        self.mem_ln: nn.LayerNorm | None
        self.mem_q: nn.Linear | None
        self.mem_k: nn.Linear | None
        self.mem_v: nn.Linear | None
        self.mem_meta_gate: nn.Linear | None
        self.tilt_gate: nn.Linear | None
        if use_py5:
            self.mem_ln = nn.LayerNorm(s_width)
            self.mem_q = nn.Linear(s_width, s_width, bias=False)
            self.mem_k = nn.Linear(s_width, s_width, bias=False)
            self.mem_v = nn.Linear(s_width, s_width, bias=False)
            self.mem_meta_gate = nn.Linear(2, s_width)
            nn.init.orthogonal_(self.mem_v.weight, gain=0.1)
            nn.init.constant_(self.mem_meta_gate.bias, -2.0)
            self.tilt_gate = nn.Linear(s_width + 5, 1)
            nn.init.zeros_(self.tilt_gate.weight)
            nn.init.constant_(self.tilt_gate.bias, 0.0)
        else:
            self.mem_ln = None
            self.mem_q = None
            self.mem_k = None
            self.mem_v = None
            self.mem_meta_gate = None
            self.tilt_gate = None

        # Boucle autonome convexe `F_theta^{(R)}` + fusion bayésienne tronc–mémoire (`BWT`)
        self.w_upd = nn.Linear(s_width, s_width, bias=False)
        self.w_out = nn.Linear(s_width, s_width, bias=False)
        nn.init.eye_(self.w_upd.weight)
        nn.init.eye_(self.w_out.weight)
        self.g_upd = nn.Parameter(torch.full((s_width,), 0.25))
        self.g_out = nn.Parameter(torch.full((s_width,), 0.25))
        # Porte de skip d'adressage rotatif sans dérive & porte de priorité mémoire sur le tronc
        self.g_addr = nn.Parameter(torch.full((s_width,), 0.10))
        self.g_trunk_ov = nn.Parameter(torch.zeros(s_width))
        self.halt_z = nn.Linear(s_width, 1, bias=False)
        self.halt_delta = nn.Parameter(torch.zeros(1))
        self.halt_bias = nn.Parameter(torch.zeros(1))

        # Mémoire vivante `Ark-vMF` : loi d'échelle hypersphérique `D4` & quadrature exacte `fp64`
        eff_gl_points = max(gl_points, s_width // 2)
        nodes, weights = build_gauss_legendre_quadrature(eff_gl_points)
        self.register_buffer("gl_nodes", nodes)
        self.register_buffer("gl_weights", weights)
        self._kappa_floor = math.sqrt(0.5 * float(s_width) * math.log(float(s_width)))
        self._kappa_max = 4.0 * float(s_width)
        self._log_kappa_max = math.log(self._kappa_max)

        self.w_k1: nn.Linear | None
        self.w_k2: nn.Linear | None
        self.w_v: nn.Linear | None
        self.w_q1: nn.Linear | None
        self.w_q2: nn.Linear | None
        self.g_v: nn.Parameter | None
        self.write_gate: nn.Linear | None
        self.overwrite_gate: nn.Linear | None
        self.glrt_in_proj: nn.Linear | None
        self.glrt_out_proj: nn.Linear | None
        self.halt_v: nn.Linear | None
        self.theta_kappa_read: nn.Parameter | None
        self.theta_kappa_ov_delta: nn.Parameter | None
        self.log_kappa_conf: nn.Parameter | None
        self.log_kappa_out: nn.Parameter | None

        if use_living_mem:
            self.w_k1 = nn.Linear(s_width, s_width, bias=False)
            self.w_k2 = nn.Linear(s_width, s_width, bias=False)
            self.w_v = nn.Linear(s_width, s_width, bias=False)
            self.w_q1 = nn.Linear(s_width, s_width, bias=False)
            self.w_q2 = nn.Linear(s_width, s_width, bias=False)
            for proj in (self.w_k1, self.w_k2, self.w_v):
                nn.init.orthogonal_(proj.weight)
            with torch.no_grad():
                self.w_q1.weight.copy_(self.w_k1.weight)
                self.w_q2.weight.copy_(self.w_k2.weight)
            self.g_v = nn.Parameter(torch.full((s_width,), 0.25))
            self.write_gate = nn.Linear(s_width + 1, 1)
            self.overwrite_gate = nn.Linear(s_width, 1)
            nn.init.zeros_(self.write_gate.weight)
            with torch.no_grad():
                self.write_gate.weight[0, -1] = 2.0
            nn.init.constant_(self.write_gate.bias, -2.5)
            nn.init.constant_(self.overwrite_gate.bias, 0.0)
            self.glrt_in_proj = nn.Linear(3, s_width, bias=False)
            self.glrt_out_proj = nn.Linear(3, s_width, bias=False)
            self.halt_v = nn.Linear(s_width, 1, bias=False)

            # Plancher hypersphérique `kappa_read >= sqrt(0.5 * S ln S)` (empêche la dérive 53->22)
            # Init `kappa_read_0 = sqrt(S ln S)` (spec C193 §1, lecture vivante à S=64..512)
            # et `kappa_ov_0 = 2 * S` (c* ≈ 0.546 invariant en S -> u_end_retention = 1.0000)
            kappa_read_0 = math.sqrt(float(s_width) * math.log(float(s_width)))
            delta_read_0 = max(1e-2, kappa_read_0 - self._kappa_floor)
            delta_ov_0 = max(1e-2, 2.0 * float(s_width) - kappa_read_0)

            def _inv_softplus(y: float) -> float:
                return y if y > 20.0 else math.log(math.expm1(y))

            self.theta_kappa_read = nn.Parameter(torch.tensor(_inv_softplus(delta_read_0)))
            self.theta_kappa_ov_delta = nn.Parameter(torch.tensor(_inv_softplus(delta_ov_0)))
            self.log_kappa_conf = nn.Parameter(torch.tensor(0.0))
            self.log_kappa_out = nn.Parameter(torch.tensor(math.log(kappa_read_0)))
        else:
            self.w_k1 = None
            self.w_k2 = None
            self.w_v = None
            self.w_q1 = None
            self.w_q2 = None
            self.g_v = None
            self.write_gate = None
            self.overwrite_gate = None
            self.glrt_in_proj = None
            self.glrt_out_proj = None
            self.halt_v = None
            self.theta_kappa_read = None
            self.theta_kappa_ov_delta = None
            self.log_kappa_conf = None
            self.log_kappa_out = None

        self.ln_f = nn.LayerNorm(s_width)
        self.head_bias = nn.Parameter(torch.zeros(BYTE_VOCAB_SIZE))
        self.mtp_projs = nn.ModuleList(
            [nn.Linear(s_width, s_width, bias=False) for _ in range(max(0, self.mtp_k - 1))]
        )
        self.mtp_lns = nn.ModuleList([nn.LayerNorm(s_width) for _ in range(max(0, self.mtp_k - 1))])
        for mp in self.mtp_projs:
            assert isinstance(mp, nn.Linear)
            nn.init.orthogonal_(mp.weight, gain=0.2)

    def _kappa_read(self) -> Tensor:
        """Concentration vMF de lecture $\\kappa_{\\mathrm{read}} \\in [\\sqrt{S\\ln S}, 4 S]$ (`fp32`)."""
        assert self.theta_kappa_read is not None
        return (self._kappa_floor + F.softplus(self.theta_kappa_read.float())).clamp(
            max=self._kappa_max
        )

    def _kappa_ov(self) -> Tensor:
        """Concentration vMF d'écrasement `B7` $\\kappa_{\\mathrm{ov}} \\in [\\kappa_{\\mathrm{read}}, 4 S]$."""
        assert self.theta_kappa_ov_delta is not None
        return (self._kappa_read() + F.softplus(self.theta_kappa_ov_delta.float())).clamp(
            max=self._kappa_max
        )

    def _kappa_conf(self) -> Tensor:
        """Concentration d'accord de valeur $\\kappa_{\\mathrm{conf}} \\in [e^{-4}, 4 S]$."""
        assert self.log_kappa_conf is not None
        return torch.exp(self.log_kappa_conf.float().clamp(min=-4.0, max=self._log_kappa_max))

    def _kappa_out(self) -> Tensor:
        """Concentration du décodeur sphérique $\\kappa_{\\mathrm{out}} \\in [e^{-4}, 4 S]$."""
        assert self.log_kappa_out is not None
        return torch.exp(self.log_kappa_out.float().clamp(min=-4.0, max=self._log_kappa_max))

    def attach_py5(self, py5_memory: CompactLODOPitmanYor | None) -> None:
        """Associe une table CSR `CompactLODOPitmanYor` immuable."""
        self.py5_memory = py5_memory if self.use_py5 else None
        self.py5_max_order = 5 if self.py5_memory is None else self.py5_memory.max_order

    def init_memory(self, batch_size: int, device: torch.device) -> UCLMC193MemoryState:
        """Initialise un état mémoire vierge `M_0`."""
        empty_k = torch.zeros((batch_size, 0, self.s_width), dtype=torch.float32, device=device)
        empty_lw = torch.zeros((batch_size, 0), dtype=torch.float32, device=device)
        return UCLMC193MemoryState(
            rot_state=None,
            enc_states=tuple(None for _ in range(self.n_enc_layers)),
            last_byte=torch.full((batch_size, 1), BOS_BYTE, dtype=torch.long, device=device),
            last_h=None,
            tail_bytes=tuple(b"" for _ in range(batch_size)),
            keys_1=empty_k,
            keys_2=empty_k,
            vals=empty_k,
            log_weights=empty_lw,
            lemma_entries=(),
        )

    def _multiscale_rotary_filter(
        self, e_raw: Tensor, rot_state: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        """Filtre causal rotatif multi-échelles exact en `fp32` hors `autocast`."""
        dev = e_raw.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            e_f = e_raw.float()
            bsz, t_len, _ = e_f.shape
            u_unit = F.normalize(e_f, dim=-1, eps=_EPS)
            u_hp = u_unit.view(bsz, t_len, self.n_heads, self.n_rot_pairs, 2)
            sig = self.rot_sig.float().view(1, 1, self.n_heads, 1)
            u_re = u_hp[..., 0] * sig
            u_im = u_hp[..., 1] * sig

            if rot_state is None:
                st_re = torch.zeros(
                    (bsz, self.n_heads, self.n_rot_pairs), dtype=torch.float32, device=dev
                )
                st_im = torch.zeros(
                    (bsz, self.n_heads, self.n_rot_pairs), dtype=torch.float32, device=dev
                )
            else:
                st_re = rot_state[..., 0].float()
                st_im = rot_state[..., 1].float()

            out_re_chunks: list[Tensor] = []
            out_im_chunks: list[Tensor] = []
            c_sz = self.chunk_size
            for start in range(0, t_len, c_sz):
                end = min(t_len, start + c_sz)
                ck = end - start
                ur = u_re[:, start:end]
                ui = u_im[:, start:end]
                kr = self.rot_k_re[:, :, :ck, :ck].float()
                ki = self.rot_k_im[:, :, :ck, :ck].float()
                p0r = self.rot_pf0_re[:, :, :ck].float().permute(2, 0, 1).unsqueeze(0)
                p0i = self.rot_pf0_im[:, :, :ck].float().permute(2, 0, 1).unsqueeze(0)

                zr = (
                    st_re.unsqueeze(1) * p0r
                    - st_im.unsqueeze(1) * p0i
                    + torch.einsum("hpij,bjhp->bihp", kr, ur)
                    - torch.einsum("hpij,bjhp->bihp", ki, ui)
                )
                zi = (
                    st_re.unsqueeze(1) * p0i
                    + st_im.unsqueeze(1) * p0r
                    + torch.einsum("hpij,bjhp->bihp", kr, ui)
                    + torch.einsum("hpij,bjhp->bihp", ki, ur)
                )
                st_re = zr[:, -1]
                st_im = zi[:, -1]
                out_re_chunks.append(zr)
                out_im_chunks.append(zi)

            z_re = torch.cat(out_re_chunks, dim=1)
            z_im = torch.cat(out_im_chunks, dim=1)
            s_real = torch.stack([z_re, z_im], dim=-1).reshape(bsz, t_len, self.s_width)
            next_rot = torch.stack([st_re, st_im], dim=-1)
        return s_real.to(dtype=e_raw.dtype), next_rot

    def _embed_with_engram(
        self,
        prev_in: Tensor,
        num_feats: Tensor | None,
        rot_state: Tensor | None,
        prior_probs: Tensor | None,
        prior_meta: Tensor | None,
        py5_keep_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Plonge `(prev_in, num_feats)`, filtre rotatif (`s_real`) et injection `LODO-PY5`."""
        dev = prev_in.device
        e_raw: Tensor = self.emb(prev_in)
        if num_feats is not None:
            e_raw = e_raw + self.w_num(torch.asinh(num_feats.to(dtype=e_raw.dtype)))
        if torch.is_autocast_enabled(dev.type):
            e_raw = e_raw.to(dtype=torch.get_autocast_dtype(dev.type))
        s_real, next_rot = self._multiscale_rotary_filter(e_raw, rot_state)
        g_ms = torch.tanh(self.g_ms).to(dtype=e_raw.dtype).view(1, 1, self.s_width)
        h: Tensor = e_raw + g_ms * s_real

        if (
            self.use_py5
            and self.mem_ln is not None
            and self.mem_q is not None
            and self.mem_k is not None
            and self.mem_v is not None
            and self.mem_meta_gate is not None
            and prior_probs is not None
            and prior_meta is not None
        ):
            e_tok = self.emb.weight[:BYTE_VOCAB_SIZE].to(dtype=h.dtype)
            e_mem = torch.matmul(prior_probs.to(dtype=h.dtype), e_tok)
            e_mem_n = self.mem_ln(e_mem)
            align = (self.mem_q(h) * self.mem_k(e_mem_n)).sum(dim=-1, keepdim=True) / math.sqrt(
                float(self.s_width)
            )
            gate = torch.sigmoid(align + self.mem_meta_gate(prior_meta.to(dtype=h.dtype)))
            if py5_keep_mask is not None:
                gate = gate * py5_keep_mask.to(dtype=h.dtype)
            h = h + gate * self.mem_v(e_mem_n)
        return h, s_real, next_rot

    def _build_address_state(self, h_enc: Tensor, s_rot: Tensor) -> Tensor:
        """Construit l'état d'adressage `h_addr` couplant contexte profond et filtre rotatif sans dérive."""
        dev = h_enc.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            h_u = F.normalize(h_enc.float(), dim=-1, eps=_EPS)
            s_u = F.normalize(s_rot.float(), dim=-1, eps=_EPS)
            g_a = torch.tanh(self.g_addr.float()).view(1, 1, self.s_width)
            addr = F.normalize(h_u + g_a * s_u, dim=-1, eps=_EPS)
        return addr

    def _encode_sequence(
        self,
        byte_seq: Tensor,
        memory_state: UCLMC193MemoryState,
        num_feats: Tensor | None = None,
        prior_probs: Tensor | None = None,
        prior_meta: Tensor | None = None,
        py5_keep_mask: Tensor | None = None,
        update_tails: bool = True,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        tuple[Tensor, ...],
        Tensor | None,
        Tensor | None,
        tuple[bytes, ...],
    ]:
        """Exécute le tronc causal `MS-GDN` et renvoie `(h_enc, h_addr, prev_in, rot, states, ...)`."""
        if (
            self.use_py5
            and self.py5_memory is not None
            and (prior_probs is None or prior_meta is None)
        ):
            prior_probs, prior_meta = self.py5_memory.predict_batch_readonly(
                byte_seq, memory_state.tail_bytes, lodo_subtract=False
            )
        prev_in = torch.cat([memory_state.last_byte, byte_seq[:, :-1].long()], dim=1)
        h, s_rot, next_rot = self._embed_with_engram(
            prev_in,
            num_feats,
            memory_state.rot_state,
            prior_probs,
            prior_meta,
            py5_keep_mask=py5_keep_mask,
        )
        next_states: list[Tensor] = []
        for idx, layer in enumerate(self.enc_layers):
            assert isinstance(layer, MSSHKDALayer)
            h, st_out = _run_msshkda_layer_causal(layer, h, state=memory_state.enc_states[idx])
            next_states.append(st_out)

        h_addr = self._build_address_state(h, s_rot)
        if update_tails:
            arr = byte_seq.detach().cpu().numpy().astype(np.uint8)
            new_tails = tuple(
                (memory_state.tail_bytes[b] + arr[b].tobytes())[-self.py5_max_order :]
                for b in range(int(arr.shape[0]))
            )
        else:
            new_tails = memory_state.tail_bytes
        return h, h_addr, prev_in, next_rot, tuple(next_states), prior_probs, prior_meta, new_tails

    def _causal_memory_update_vectorized(
        self,
        h_enc: Tensor,
        h_addr: Tensor,
        prev_in: Tensor,
        memory_state: UCLMC193MemoryState | None,
        collect_snapshots: bool,
        slot_mask: Tensor | None = None,
        prior_mem_tensors: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        """Met à jour $\\mathcal{M}_t$ en `O(1)` itérations Python avec porte d'excès Bayes exact (`BWT=0`).

        Loi associative exacte (`c193_unified_bench_spec.md` Éq. 2) :
          `r_{m, i} = -expm1(-ReLU(log_bf_{m, i}))`  (`0.0` exact pour tout `BF <= 1`)
          `d_{m, i} = log1p(-u_m * r_{m, i}) <= 0`
          `log w_i^{(m)} = log w_i^{init} + sum_{m' <= m, N_old + m' > i} d_{m', i}`
        """
        bsz, t_len, _ = h_enc.shape
        dev = h_enc.device
        if (
            not self.use_living_mem
            or self.w_k1 is None
            or self.w_k2 is None
            or self.w_v is None
            or self.g_v is None
            or self.write_gate is None
            or self.overwrite_gate is None
            or self.theta_kappa_read is None
            or self.theta_kappa_ov_delta is None
        ):
            if memory_state is None:
                if prior_mem_tensors is not None:
                    return (
                        prior_mem_tensors[0],
                        prior_mem_tensors[1],
                        prior_mem_tensors[2],
                        prior_mem_tensors[3],
                        None,
                    )
                empty_k = torch.zeros((bsz, 0, self.s_width), dtype=torch.float32, device=dev)
                empty_lw = torch.zeros((bsz, 0), dtype=torch.float32, device=dev)
                return empty_k, empty_k, empty_k, empty_lw, None
            return (
                memory_state.keys_1,
                memory_state.keys_2,
                memory_state.vals,
                memory_state.log_weights,
                None,
            )

        has_prev0 = memory_state is not None and memory_state.last_h is not None
        if has_prev0:
            assert memory_state is not None and memory_state.last_h is not None
            addr_prev = torch.cat(
                [memory_state.last_h.to(dtype=h_addr.dtype).unsqueeze(1), h_addr[:, :-1, :]], dim=1
            )
            h_cur = h_enc
            obs_tok = prev_in
        else:
            if t_len <= 1:
                if memory_state is None:
                    empty_k = torch.zeros((bsz, 0, self.s_width), dtype=torch.float32, device=dev)
                    empty_lw = torch.zeros((bsz, 0), dtype=torch.float32, device=dev)
                    lw_snap = (
                        empty_lw.unsqueeze(1).expand(bsz, t_len, -1) if collect_snapshots else None
                    )
                    return empty_k, empty_k, empty_k, empty_lw, lw_snap
                lw_snap = (
                    memory_state.log_weights.unsqueeze(1).expand(bsz, t_len, -1)
                    if collect_snapshots
                    else None
                )
                return (
                    memory_state.keys_1,
                    memory_state.keys_2,
                    memory_state.vals,
                    memory_state.log_weights,
                    lw_snap,
                )
            addr_prev = h_addr[:, :-1, :]
            h_cur = h_enc[:, 1:, :]
            obs_tok = prev_in[:, 1:]

        k1_raw = self.w_k1(addr_prev.to(dtype=h_enc.dtype))
        k2_raw = self.w_k2(addr_prev.to(dtype=h_enc.dtype))
        v_proj = self.w_v(h_cur)
        e_obs_raw = self.emb(obs_tok)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            with torch.no_grad():
                base_logits = F.linear(
                    self.ln_f(addr_prev.float()),
                    self.emb.weight[:BYTE_VOCAB_SIZE].float(),
                    self.head_bias.float(),
                )
                log_p_base = F.log_softmax(base_logits, dim=-1)
                nll_obs = -log_p_base.gather(-1, obs_tok.unsqueeze(-1)).squeeze(-1)
                surp_norm = (nll_obs / math.log(float(BYTE_VOCAB_SIZE))).clamp(min=0.0, max=2.0)

            h_cur_f = h_cur.float()
            w_in = torch.cat([h_cur_f, surp_norm.unsqueeze(-1)], dim=-1)
            g_logit = F.linear(
                w_in, self.write_gate.weight.float(), self.write_gate.bias.float()
            ).squeeze(-1)
            eta_logit = F.linear(
                h_cur_f, self.overwrite_gate.weight.float(), self.overwrite_gate.bias.float()
            ).squeeze(-1)
            g_val = torch.sigmoid(g_logit)
            eta_val = torch.sigmoid(eta_logit)
            log_g = -F.softplus(-g_logit)
            u_ov = (g_val * eta_val).clamp(min=0.0, max=1.0 - 1e-6)
            if slot_mask is not None:
                sm_b = slot_mask.to(device=dev, dtype=torch.bool)
                u_ov = torch.where(sm_b, u_ov, torch.zeros_like(u_ov))
                log_g = torch.where(sm_b, log_g, torch.full_like(log_g, float("-inf")))

            k1_new = F.normalize(k1_raw.float(), dim=-1, eps=_EPS)
            k2_new = F.normalize(k2_raw.float(), dim=-1, eps=_EPS)
            e_obs = F.normalize(e_obs_raw.float(), dim=-1, eps=_EPS)
            g_v_f = torch.tanh(self.g_v.float()).view(1, 1, self.s_width)
            v_new = F.normalize(e_obs + g_v_f * v_proj.float(), dim=-1, eps=_EPS)

            if memory_state is not None:
                n_old = int(memory_state.keys_1.shape[1])
                prev_k1: Tensor | None = memory_state.keys_1.float()
                prev_k2: Tensor | None = memory_state.keys_2.float()
                prev_v: Tensor | None = memory_state.vals.float()
                prev_lw: Tensor | None = memory_state.log_weights.float()
            elif prior_mem_tensors is not None:
                n_old = int(prior_mem_tensors[0].shape[1])
                prev_k1 = prior_mem_tensors[0].float()
                prev_k2 = prior_mem_tensors[1].float()
                prev_v = prior_mem_tensors[2].float()
                prev_lw = prior_mem_tensors[3].float()
            else:
                n_old = 0
                prev_k1 = None
                prev_k2 = None
                prev_v = None
                prev_lw = None

            m_slots = int(k1_new.shape[1])
            n_all = n_old + m_slots
            lw_old: Tensor | None = None
            if (
                n_old == 0
                or prev_k1 is None
                or prev_k2 is None
                or prev_v is None
                or prev_lw is None
            ):
                k1_all = k1_new
                k2_all = k2_new
                v_all = v_new
                lw_init = log_g
            else:
                k1_all = torch.cat([prev_k1, k1_new], dim=1)
                k2_all = torch.cat([prev_k2, k2_new], dim=1)
                v_all = torch.cat([prev_v, v_new], dim=1)
                lw_old = prev_lw
                lw_init = torch.cat([lw_old, log_g], dim=1)

            kappa_ov = self._kappa_ov()
            lz = log_z_vmf(self.s_width, kappa_ov, self.gl_nodes, self.gl_weights)
            sim_all = torch.einsum("bms,bns->bmn", k1_new, k1_all) * torch.einsum(
                "bms,bns->bmn", k2_new, k2_all
            )
            log_bf = kappa_ov * sim_all - lz

            # Excès exact de facteur de Bayes : r = ReLU(1 - exp(-log_bf)) == 0.0 si BF <= 1
            r_excess = -torch.expm1(-F.relu(log_bf))
            d_raw = torch.log1p(-(u_ov.unsqueeze(-1) * r_excess))

            zeros_bf = torch.zeros_like(d_raw)
            m_idx = torch.arange(m_slots, device=dev).unsqueeze(1)
            n_idx = torch.arange(n_all, device=dev).unsqueeze(0)
            affect_mask = n_idx < (n_old + m_idx)
            d_causal = torch.where(affect_mask.unsqueeze(0), d_raw, zeros_bf)

            if not collect_snapshots:
                lw_final = lw_init + d_causal.sum(dim=1)
                return k1_all, k2_all, v_all, lw_final, None

            cum_decay = torch.cumsum(d_causal, dim=1)
            lw_after_m = lw_init.unsqueeze(1) + cum_decay
            exist_mask = n_idx <= (n_old + m_idx)
            neg_inf = torch.full_like(lw_after_m, float("-inf"))
            lw_snaps = torch.where(exist_mask.unsqueeze(0), lw_after_m, neg_inf)

            if not has_prev0:
                if n_old > 0 and lw_old is not None:
                    pad_m = torch.full(
                        (bsz, m_slots), float("-inf"), dtype=torch.float32, device=dev
                    )
                    snap0 = torch.cat([lw_old, pad_m], dim=1).unsqueeze(1)
                else:
                    snap0 = torch.full(
                        (bsz, 1, n_all), float("-inf"), dtype=torch.float32, device=dev
                    )
                lw_causal = torch.cat([snap0, lw_snaps], dim=1)
            else:
                lw_causal = lw_snaps

            lw_final = lw_after_m[:, -1, :]
            return k1_all, k2_all, v_all, lw_final, lw_causal

    def _query_memory_vectorized(
        self,
        q1: Tensor,
        q2: Tensor,
        k1_all: Tensor,
        k2_all: Tensor,
        v_all: Tensor,
        lw_causal: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Interroge $\\mathcal{M}_{<t}$ en `fp32/fp64` hors `autocast` (`Kraft = 1`, `bf16`-sûr)."""
        bsz, t_len, _ = q1.shape
        dev = q1.device
        n_all = int(k1_all.shape[1])
        if n_all == 0 or self.theta_kappa_read is None or self.log_kappa_conf is None:
            zeros_v = torch.zeros((bsz, t_len, self.s_width), dtype=torch.float32, device=dev)
            zeros_m = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
            ones_m = torch.ones((bsz, t_len), dtype=torch.float32, device=dev)
            return zeros_v, ones_m, zeros_m, zeros_m

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            q1_f = q1.float()
            q2_f = q2.float()
            k1_f = k1_all.float()
            k2_f = k2_all.float()
            v_f = v_all.float()
            lw_f = lw_causal.float()

            kappa = self._kappa_read()
            kappa_conf = self._kappa_conf()
            lz = log_z_vmf(self.s_width, kappa, self.gl_nodes, self.gl_weights)

            sim = torch.einsum("bts,bns->btn", q1_f, k1_f) * torch.einsum(
                "bts,bns->btn", q2_f, k2_f
            )
            log_bf = kappa * sim - lz

            active = torch.isfinite(lw_f)
            has_any = active.any(dim=-1)
            lw_safe = torch.where(active, lw_f, torch.full_like(lw_f, _LOG_MASK_FLOOR))
            ell = torch.where(active, lw_safe + log_bf, torch.full_like(log_bf, _LOG_MASK_FLOOR))

            log_a = torch.logsumexp(lw_safe, dim=-1)
            log_denom = torch.logaddexp(torch.zeros_like(log_a), log_a)
            ell_sum = torch.logsumexp(ell, dim=-1)

            p0 = torch.where(has_any, torch.sigmoid(log_denom - ell_sum), torch.ones_like(log_a))
            p_tilde = torch.where(
                has_any.unsqueeze(-1), F.softmax(ell, dim=-1), torch.zeros_like(ell)
            )
            v_bar = torch.einsum("btn,bns->bts", p_tilde, v_f)
            v_norm = torch.sqrt((v_bar * v_bar).sum(dim=-1) + 1e-12).clamp(max=1.0)
            d_v = (1.0 - v_norm).clamp(min=0.0)
            agree = torch.exp(-kappa_conf * d_v)

            m_miss = p0
            m_hit = (1.0 - p0) * agree
            m_conf = (1.0 - p0) * (1.0 - agree)
            return v_bar, m_miss, m_hit, m_conf

    def _run_autonomous_loop(
        self,
        h_enc: Tensor,
        h_addr: Tensor,
        k1_all: Tensor,
        k2_all: Tensor,
        v_all: Tensor,
        lw_causal: Tensor | None,
        n_loops: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Exécute la boucle autonome convexe (`R = 1..8`) + fusion bayésienne tronc–mémoire."""
        bsz, t_len, _ = h_enc.shape
        dev = h_enc.device
        dtype = h_enc.dtype
        r_steps = max(1, int(n_loops))

        x0 = h_addr.to(dtype=dtype)
        z = x0
        p_alive = torch.ones((bsz, t_len), dtype=torch.float32, device=dev)
        p_miss_acc = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
        p_conf_acc = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
        z_acc = torch.zeros((bsz, t_len, self.s_width), dtype=torch.float32, device=dev)

        g_upd = torch.tanh(self.g_upd.float()).view(1, 1, self.s_width)
        use_mem = (
            self.use_living_mem
            and lw_causal is not None
            and self.w_q1 is not None
            and self.w_q2 is not None
            and self.glrt_in_proj is not None
            and self.glrt_out_proj is not None
            and self.halt_v is not None
        )

        for _ in range(r_steps):
            if use_mem:
                assert (
                    lw_causal is not None
                    and self.w_q1 is not None
                    and self.w_q2 is not None
                    and self.glrt_in_proj is not None
                    and self.halt_v is not None
                )
                q1 = F.normalize(self.w_q1(z).float(), dim=-1, eps=_EPS)
                q2 = F.normalize(self.w_q2(z).float(), dim=-1, eps=_EPS)
                v_bar, m_miss, m_hit, m_conf = self._query_memory_vectorized(
                    q1, q2, k1_all, k2_all, v_all, lw_causal
                )
                glrt_vec = torch.stack([m_hit, m_miss, m_conf], dim=-1).to(dtype=dtype)
                m_read = (m_hit.unsqueeze(-1) * v_bar).to(dtype=dtype) + self.glrt_in_proj(glrt_vec)
            else:
                v_bar = torch.zeros((bsz, t_len, self.s_width), dtype=torch.float32, device=dev)
                m_miss = torch.ones((bsz, t_len), dtype=torch.float32, device=dev)
                m_hit = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
                m_conf = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
                m_read = torch.zeros((bsz, t_len, self.s_width), dtype=dtype, device=dev)

            u_r = _run_core_step_3tok(self.core_layer, x0, z, m_read)
            v_upd = self.w_upd(v_bar.to(dtype=dtype)).float()
            z_prev_f = z.float()
            z_next_f = F.normalize(
                (1.0 - m_hit).unsqueeze(-1) * z_prev_f
                + m_hit.unsqueeze(-1) * v_upd
                + g_upd * u_r.float(),
                dim=-1,
                eps=_EPS,
            )

            with torch.amp.autocast(device_type=dev.type, enabled=False):
                delta_r = 0.5 * (z_next_f - z_prev_f).pow(2).sum(dim=-1)
                h_logit = (
                    F.linear(z_next_f, self.halt_z.weight.float()).squeeze(-1)
                    + self.halt_delta.float() * delta_r
                    + self.halt_bias.float()
                )
                if use_mem and self.halt_v is not None:
                    h_logit = h_logit + F.linear(v_bar, self.halt_v.weight.float()).squeeze(-1)
                h_term = torch.sigmoid(h_logit)
                q_stop = p_alive * h_term
                z_acc = z_acc + q_stop.unsqueeze(-1) * z_next_f
                p_miss_acc = p_miss_acc + q_stop * m_miss
                p_conf_acc = p_conf_acc + q_stop * m_conf
                p_alive = p_alive * (1.0 - h_term)
            z = z_next_f.to(dtype=dtype)

        z_final = (z_acc + p_alive.unsqueeze(-1) * z.float()).to(dtype=dtype)
        p_miss_final = p_miss_acc + p_alive * m_miss
        p_conf_final = p_conf_acc + p_alive * m_conf
        p_hit_final = (1.0 - p_miss_final - p_conf_final).clamp(min=0.0, max=1.0)

        z_proj = self.w_out(z_final)
        g_out = torch.tanh(self.g_out.float()).view(1, 1, self.s_width).to(dtype=dtype)
        g_trunk = torch.sigmoid(self.g_trunk_ov.float()).view(1, 1, self.s_width)
        trunk_keep = (1.0 - g_trunk * p_hit_final.unsqueeze(-1)).to(dtype=dtype)
        h_out = trunk_keep * h_enc + g_out * (math.sqrt(float(self.s_width)) * z_proj)
        if use_mem and self.glrt_out_proj is not None:
            glrt_final = torch.stack([p_miss_final, p_conf_final, p_alive], dim=-1).to(dtype=dtype)
            h_out = h_out + self.glrt_out_proj(glrt_final)
        return h_out, z_proj.float(), p_miss_final, p_conf_final, p_alive

    def _compute_logits_from_loop(
        self,
        hf: Tensor,
        z_proj_f: Tensor,
        p_miss: Tensor,
        p_conf: Tensor,
        p_alive: Tensor,
        prior_probs: Tensor | None,
        prior_meta: Tensor | None,
        py5_keep_mask: Tensor | None,
    ) -> Tensor:
        """Calcule les logits octets exacts (`fp32`, `Kraft = 1`) avec décodeur sphérique & `PY5`."""
        dev = hf.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            hf_f = hf.float()
            e_vocab_f = self.emb.weight[:BYTE_VOCAB_SIZE].float()
            bias_f = self.head_bias.float()
            logits = F.linear(hf_f, e_vocab_f, bias_f)

            p_hit_final = (1.0 - p_miss - p_conf).clamp(min=0.0, max=1.0)
            if self.use_living_mem and self.log_kappa_out is not None:
                kappa_out = self._kappa_out()
                z_unit = F.normalize(z_proj_f, dim=-1, eps=_EPS)
                e_unit = F.normalize(e_vocab_f, dim=-1, eps=_EPS)
                cos_vocab = F.linear(z_unit, e_unit)
                logits = logits + (p_hit_final * kappa_out).unsqueeze(-1) * cos_vocab

            if (
                self.use_py5
                and self.tilt_gate is not None
                and prior_probs is not None
                and prior_meta is not None
            ):
                gate_in = torch.cat(
                    [
                        hf_f,
                        prior_meta.float(),
                        p_miss.unsqueeze(-1),
                        p_conf.unsqueeze(-1),
                        (1.0 - p_alive).unsqueeze(-1),
                    ],
                    dim=-1,
                )
                override_factor = (
                    (1.0 - p_hit_final).unsqueeze(-1)
                    if self.use_living_mem
                    else torch.ones_like(p_hit_final).unsqueeze(-1)
                )
                tilt_raw = F.linear(
                    gate_in, self.tilt_gate.weight.float(), self.tilt_gate.bias.float()
                )
                gamma = override_factor * torch.sigmoid(tilt_raw)
                if py5_keep_mask is not None:
                    gamma = gamma * py5_keep_mask
                log_prior = torch.log(prior_probs.float().clamp(min=1e-7))
                logits = gamma * log_prior + logits
        return logits

    def _compute_mtp_logits(self, hf: Tensor) -> tuple[Tensor, ...]:
        """Calcule les `k-1` têtes causales `MTP` en `fp32` depuis `hf` seul (0 fuite future)."""
        dev = hf.device
        mtp_list: list[Tensor] = []
        for mp, mln in zip(self.mtp_projs, self.mtp_lns, strict=True):
            assert isinstance(mp, nn.Linear) and isinstance(mln, nn.LayerNorm)
            h_j = mln(hf + mp(F.silu(hf)))
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                mtp_list.append(
                    F.linear(
                        h_j.float(),
                        self.emb.weight[:BYTE_VOCAB_SIZE].float(),
                        self.head_bias.float(),
                    )
                )
        return tuple(mtp_list)

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: UCLMC193MemoryState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
        lemma_id: str | None = None,
    ) -> UCLMC193MemoryState:
        """Ingère `byte_seq` dans `(M_t, enc_states, rot_state)` et enregistre optionnellement `lemma_id`."""
        _ = n_loops
        if int(byte_seq.shape[1]) == 0:
            return memory_state
        n_old_slots = int(memory_state.keys_1.shape[1])
        h_enc, h_addr, prev_in, next_rot, next_states, _, _, new_tails = self._encode_sequence(
            byte_seq, memory_state, num_feats=num_feats, update_tails=True
        )
        k1_all, k2_all, v_all, lw_final, _ = self._causal_memory_update_vectorized(
            h_enc, h_addr, prev_in, memory_state, collect_snapshots=False
        )
        next_lemmas = memory_state.lemma_entries
        if lemma_id is not None:
            raw_b = byte_seq[0].detach().cpu().numpy().astype(np.uint8).tobytes()
            next_lemmas = next_lemmas + ((lemma_id, raw_b, n_old_slots, int(k1_all.shape[1])),)
        return UCLMC193MemoryState(
            rot_state=next_rot,
            enc_states=next_states,
            last_byte=byte_seq[:, -1:].long(),
            last_h=h_addr[:, -1, :].float(),
            tail_bytes=new_tails,
            keys_1=k1_all,
            keys_2=k2_all,
            vals=v_all,
            log_weights=lw_final,
            lemma_entries=next_lemmas,
        )

    def _forward_prose_train(
        self,
        byte_seq: Tensor,
        prior_probs: Tensor | None,
        prior_meta: Tensor | None,
        n_loops: int,
        num_feats: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Passe d'entraînement 100 % tenseurs (`torch.compile`, `graph_count = 1, breaks = 0`)."""
        bsz = int(byte_seq.shape[0])
        dev = byte_seq.device
        py5_keep_mask: Tensor | None = None
        if self.training and self.use_py5 and self.py5_dropout > 0.0:
            py5_keep_mask = (torch.rand((bsz, 1, 1), device=dev) >= self.py5_dropout).float()
        bos = torch.full((bsz, 1), BOS_BYTE, dtype=torch.long, device=dev)
        prev_in = torch.cat([bos, byte_seq[:, :-1].long()], dim=1)
        h, s_rot, _ = self._embed_with_engram(
            prev_in, num_feats, None, prior_probs, prior_meta, py5_keep_mask=py5_keep_mask
        )
        for layer in self.enc_layers:
            assert isinstance(layer, MSSHKDALayer)
            h, _ = _run_msshkda_layer_causal(layer, h, state=None)
        h_addr = self._build_address_state(h, s_rot)
        k1_all, k2_all, v_all, _, lw_causal = self._causal_memory_update_vectorized(
            h, h_addr, prev_in, None, collect_snapshots=True
        )
        h_out, z_proj_f, p_miss, p_conf, p_alive = self._run_autonomous_loop(
            h, h_addr, k1_all, k2_all, v_all, lw_causal, n_loops=n_loops
        )
        hf = self.ln_f(h_out)
        logits = self._compute_logits_from_loop(
            hf, z_proj_f, p_miss, p_conf, p_alive, prior_probs, prior_meta, py5_keep_mask
        )
        return logits, self._compute_mtp_logits(hf)

    def _forward_ep_train(
        self,
        byte_seq: Tensor,
        prior_probs: Tensor | None,
        prior_meta: Tensor | None,
        ans_pos: Tensor,
        n_loops: int,
    ) -> tuple[Tensor, Tensor]:
        """Passe épisodique groupée 100 % tenseurs (`torch.compile`, 0 graph break)."""
        bsz = int(byte_seq.shape[0])
        ans_max = int(ans_pos.shape[1])
        dev = byte_seq.device
        py5_keep_mask: Tensor | None = None
        if self.training and self.use_py5 and self.py5_dropout > 0.0:
            py5_keep_mask = (torch.rand((bsz, 1, 1), device=dev) >= self.py5_dropout).float()
        bos = torch.full((bsz, 1), BOS_BYTE, dtype=torch.long, device=dev)
        prev_in = torch.cat([bos, byte_seq[:, :-1].long()], dim=1)
        h, s_rot, _ = self._embed_with_engram(
            prev_in, None, None, prior_probs, prior_meta, py5_keep_mask=py5_keep_mask
        )
        for layer in self.enc_layers:
            assert isinstance(layer, MSSHKDALayer)
            h, _ = _run_msshkda_layer_causal(layer, h, state=None)
        h_addr = self._build_address_state(h, s_rot)
        k1_all, k2_all, v_all, _, lw_causal = self._causal_memory_update_vectorized(
            h, h_addr, prev_in, None, collect_snapshots=True
        )
        pos_s = ans_pos.unsqueeze(-1).expand(bsz, ans_max, self.s_width)
        h_ans = h.gather(1, pos_s)
        addr_ans = h_addr.gather(1, pos_s)
        lw_ans = (
            None
            if lw_causal is None
            else lw_causal.gather(
                1, ans_pos.unsqueeze(-1).expand(bsz, ans_max, int(lw_causal.shape[-1]))
            )
        )
        h_out_ans, z_proj_f, p_miss, p_conf, p_alive = self._run_autonomous_loop(
            h_ans, addr_ans, k1_all, k2_all, v_all, lw_ans, n_loops=n_loops
        )
        hf_ans = self.ln_f(h_out_ans)
        p_ans = (
            None
            if prior_probs is None
            else prior_probs.gather(1, ans_pos.unsqueeze(-1).expand(bsz, ans_max, BYTE_VOCAB_SIZE))
        )
        m_ans = (
            None
            if prior_meta is None
            else prior_meta.gather(1, ans_pos.unsqueeze(-1).expand(bsz, ans_max, 2))
        )
        logits = self._compute_logits_from_loop(
            hf_ans, z_proj_f, p_miss, p_conf, p_alive, p_ans, m_ans, py5_keep_mask
        )
        return logits, h

    def _forward_ep_multisession_train(
        self,
        ctx_seq: Tensor,
        ctx_valid: Tensor,
        ctx_prior_probs: Tensor | None,
        ctx_prior_meta: Tensor | None,
        qa_seq: Tensor,
        qa_valid: Tensor,
        qa_prior_probs: Tensor | None,
        qa_prior_meta: Tensor | None,
        qa_ans_pos: Tensor,
        n_loops: int,
    ) -> tuple[Tensor, Tensor]:
        """Passe épisodique multi-sessions différentiable (`enc_states=None`, 100 % gradient sur `M_t`)."""
        bsz = int(ctx_seq.shape[0])
        ans_max = int(qa_ans_pos.shape[1])
        dev = ctx_seq.device
        py5_keep_mask: Tensor | None = None
        if self.training and self.use_py5 and self.py5_dropout > 0.0:
            py5_keep_mask = (torch.rand((bsz, 1, 1), device=dev) >= self.py5_dropout).float()

        bos = torch.full((bsz, 1), BOS_BYTE, dtype=torch.long, device=dev)

        # Session 1 : ingestion du contexte dans M_t uniquement (flux rapide jeté en fin de session)
        prev_ctx = torch.cat([bos, ctx_seq[:, :-1].long()], dim=1)
        h_ctx, s_rot_ctx, _ = self._embed_with_engram(
            prev_ctx,
            None,
            None,
            ctx_prior_probs,
            ctx_prior_meta,
            py5_keep_mask=py5_keep_mask,
        )
        for layer in self.enc_layers:
            assert isinstance(layer, MSSHKDALayer)
            h_ctx, _ = _run_msshkda_layer_causal(layer, h_ctx, state=None)
        h_addr_ctx = self._build_address_state(h_ctx, s_rot_ctx)
        k1_ctx, k2_ctx, v_ctx, lw_ctx, _ = self._causal_memory_update_vectorized(
            h_ctx,
            h_addr_ctx,
            prev_ctx,
            None,
            collect_snapshots=False,
            slot_mask=ctx_valid[:, 1:],
        )

        # Session 2 : réinitialisation froide (`enc_states=None`, `rot_state=None`), `M_t` intact & attaché
        prev_qa = torch.cat([bos, qa_seq[:, :-1].long()], dim=1)
        h_qa, s_rot_qa, _ = self._embed_with_engram(
            prev_qa,
            None,
            None,
            qa_prior_probs,
            qa_prior_meta,
            py5_keep_mask=py5_keep_mask,
        )
        for layer in self.enc_layers:
            assert isinstance(layer, MSSHKDALayer)
            h_qa, _ = _run_msshkda_layer_causal(layer, h_qa, state=None)
        h_addr_qa = self._build_address_state(h_qa, s_rot_qa)
        k1_all, k2_all, v_all, _, lw_causal = self._causal_memory_update_vectorized(
            h_qa,
            h_addr_qa,
            prev_qa,
            None,
            collect_snapshots=True,
            slot_mask=qa_valid[:, 1:],
            prior_mem_tensors=(k1_ctx, k2_ctx, v_ctx, lw_ctx),
        )

        pos_s = qa_ans_pos.unsqueeze(-1).expand(bsz, ans_max, self.s_width)
        h_ans = h_qa.gather(1, pos_s)
        addr_ans = h_addr_qa.gather(1, pos_s)
        lw_ans = (
            None
            if lw_causal is None
            else lw_causal.gather(
                1, qa_ans_pos.unsqueeze(-1).expand(bsz, ans_max, int(lw_causal.shape[-1]))
            )
        )
        h_out_ans, z_proj_f, p_miss, p_conf, p_alive = self._run_autonomous_loop(
            h_ans, addr_ans, k1_all, k2_all, v_all, lw_ans, n_loops=n_loops
        )
        hf_ans = self.ln_f(h_out_ans)
        p_ans = (
            None
            if qa_prior_probs is None
            else qa_prior_probs.gather(
                1, qa_ans_pos.unsqueeze(-1).expand(bsz, ans_max, BYTE_VOCAB_SIZE)
            )
        )
        m_ans = (
            None
            if qa_prior_meta is None
            else qa_prior_meta.gather(1, qa_ans_pos.unsqueeze(-1).expand(bsz, ans_max, 2))
        )
        logits = self._compute_logits_from_loop(
            hf_ans, z_proj_f, p_miss, p_conf, p_alive, p_ans, m_ans, py5_keep_mask
        )
        return logits, h_ctx

    def forward_with_mtp(
        self,
        byte_seq: Tensor,
        memory_state: UCLMC193MemoryState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
        prior_probs: Tensor | None = None,
        prior_meta: Tensor | None = None,
        compute_mtp: bool = True,
    ) -> MTPForwardOutput[UCLMC193MemoryState]:
        """Passe causale complète retournant `step1` (`Kraft = 1`) et les têtes `MTP`."""
        dev = byte_seq.device
        py5_keep_mask: Tensor | None = None
        if self.training and self.use_py5 and self.py5_dropout > 0.0:
            py5_keep_mask = (
                torch.rand((int(byte_seq.shape[0]), 1, 1), device=dev) >= self.py5_dropout
            ).float()
        h_enc, h_addr, prev_in, _, _, p_probs, p_meta, _ = self._encode_sequence(
            byte_seq,
            memory_state,
            num_feats=num_feats,
            prior_probs=prior_probs,
            prior_meta=prior_meta,
            py5_keep_mask=py5_keep_mask,
            update_tails=False,
        )
        k1_all, k2_all, v_all, _, lw_causal = self._causal_memory_update_vectorized(
            h_enc, h_addr, prev_in, memory_state, collect_snapshots=True
        )
        h_out, z_proj_f, p_miss, p_conf, p_alive = self._run_autonomous_loop(
            h_enc, h_addr, k1_all, k2_all, v_all, lw_causal, n_loops=n_loops
        )
        hf = self.ln_f(h_out)
        logits = self._compute_logits_from_loop(
            hf, z_proj_f, p_miss, p_conf, p_alive, p_probs, p_meta, py5_keep_mask
        )
        probs = F.softmax(logits, dim=-1)
        mtp_logits = self._compute_mtp_logits(hf) if compute_mtp else ()
        step1 = LangForwardOutput(logits=logits, probs=probs, memory_state=memory_state)
        return MTPForwardOutput(step1=step1, mtp_logits=mtp_logits)

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: UCLMC193MemoryState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
    ) -> LangForwardOutput[UCLMC193MemoryState]:
        """Interface canonique `LangMemProtocol.score_bytes` (`Kraft = 1`, sans muter `M_t`)."""
        return self.forward_with_mtp(
            byte_seq, memory_state, n_loops=n_loops, num_feats=num_feats, compute_mtp=False
        ).step1


@dataclass(frozen=True)
class DeepSeekMiniState:
    """Cache compressé `MLA` `(c_kv, k_rope)` par couche + `last_byte`."""

    latent_caches: tuple[tuple[Tensor, Tensor] | None, ...]
    last_byte: Tensor


class DeepSeekMiniModel(nn.Module):
    """Architecture frontière miniature **`MLA + DeepSeekMoE (aux-loss-free) + MTP`** iso-actifs."""

    def __init__(
        self,
        s_width: int = 256,
        n_layers: int | None = None,
        n_routed: int = 8,
        top_k: int = 2,
        mtp_k: int = 4,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_layers = (resolve_default_enc_layers(s_width) + 2) if n_layers is None else n_layers
        self.n_routed = n_routed
        self.top_k = top_k
        self.mtp_k = max(1, mtp_k)
        self.d_expert = resolve_deepseek_expert_dim(s_width)

        self.emb = nn.Embedding(TOTAL_BYTE_TOKENS, s_width)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.w_num = nn.Linear(D_NUM, s_width, bias=False)
        nn.init.normal_(self.w_num.weight, std=0.02)

        self.mla_layers = nn.ModuleList([MLAAttentionLayer(s_width) for _ in range(self.n_layers)])
        self.moe_layers = nn.ModuleList(
            [
                DeepSeekMoELayer(s_width, self.d_expert, n_routed=n_routed, top_k=top_k)
                for _ in range(self.n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(s_width)
        self.head_bias = nn.Parameter(torch.zeros(BYTE_VOCAB_SIZE))
        self.mtp_projs = nn.ModuleList(
            [nn.Linear(s_width, s_width, bias=False) for _ in range(max(0, self.mtp_k - 1))]
        )
        self.mtp_lns = nn.ModuleList([nn.LayerNorm(s_width) for _ in range(max(0, self.mtp_k - 1))])
        for mp in self.mtp_projs:
            assert isinstance(mp, nn.Linear)
            nn.init.orthogonal_(mp.weight, gain=0.2)

    @torch.no_grad()
    def update_moe_biases(self, expert_loads: Tensor, bias_lr: float = 1e-3) -> None:
        """Met à jour les biais d'équilibrage *auxiliary-loss-free* hors graphe compilé."""
        target = float(self.top_k) / float(self.n_routed)
        loads_f = expert_loads.detach().float()
        for idx, moe in enumerate(self.moe_layers):
            assert isinstance(moe, DeepSeekMoELayer)
            delta = bias_lr * torch.sign(target - loads_f[idx])
            moe.expert_bias.add_(delta.to(device=moe.expert_bias.device)).clamp_(min=-4.0, max=4.0)

    def init_memory(self, batch_size: int, device: torch.device) -> DeepSeekMiniState:
        """Initialise un cache compressé `MLA` vide."""
        return DeepSeekMiniState(
            latent_caches=tuple(None for _ in range(self.n_layers)),
            last_byte=torch.full((batch_size, 1), BOS_BYTE, dtype=torch.long, device=device),
        )

    def _embed_input(self, prev_in: Tensor, num_feats: Tensor | None) -> Tensor:
        dev = prev_in.device
        h: Tensor = self.emb(prev_in)
        if num_feats is not None:
            h = h + self.w_num(torch.asinh(num_feats.to(dtype=h.dtype)))
        if torch.is_autocast_enabled(dev.type):
            h = h.to(dtype=torch.get_autocast_dtype(dev.type))
        return h

    def _compute_heads(self, hf: Tensor, compute_mtp: bool) -> tuple[Tensor, tuple[Tensor, ...]]:
        dev = hf.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            e_f = self.emb.weight[:BYTE_VOCAB_SIZE].float()
            b_f = self.head_bias.float()
            logits = F.linear(hf.float(), e_f, b_f)
        if not compute_mtp:
            return logits, ()
        mtp_list: list[Tensor] = []
        for mp, mln in zip(self.mtp_projs, self.mtp_lns, strict=True):
            assert isinstance(mp, nn.Linear) and isinstance(mln, nn.LayerNorm)
            h_j = mln(hf + mp(F.silu(hf)))
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                mtp_list.append(F.linear(h_j.float(), e_f, b_f))
        return logits, tuple(mtp_list)

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: DeepSeekMiniState,
        n_loops: int = 1,
        num_feats: Tensor | None = None,
    ) -> DeepSeekMiniState:
        """Ingère `byte_seq` dans les caches compressés `MLA`."""
        _ = n_loops
        if int(byte_seq.shape[1]) == 0:
            return memory_state
        prev_in = torch.cat([memory_state.last_byte, byte_seq[:, :-1].long()], dim=1)
        h = self._embed_input(prev_in, num_feats)
        next_caches: list[tuple[Tensor, Tensor]] = []
        for idx, (mla, moe) in enumerate(zip(self.mla_layers, self.moe_layers, strict=True)):
            assert isinstance(mla, MLAAttentionLayer) and isinstance(moe, DeepSeekMoELayer)
            h, cache_out = mla.forward_cached(h, memory_state.latent_caches[idx])
            h, _ = moe(h)
            next_caches.append(cache_out)
        return DeepSeekMiniState(
            latent_caches=tuple(next_caches),
            last_byte=byte_seq[:, -1:].long(),
        )

    def _forward_prose_train(
        self,
        byte_seq: Tensor,
        num_feats: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...], Tensor]:
        """Passe d'entraînement `MLA + DeepSeekMoE` (`torch.compile`, `graph_count = 1, breaks = 0`)."""
        bsz = int(byte_seq.shape[0])
        dev = byte_seq.device
        bos = torch.full((bsz, 1), BOS_BYTE, dtype=torch.long, device=dev)
        prev_in = torch.cat([bos, byte_seq[:, :-1].long()], dim=1)
        h = self._embed_input(prev_in, num_feats)
        loads: list[Tensor] = []
        for mla, moe in zip(self.mla_layers, self.moe_layers, strict=True):
            assert isinstance(mla, MLAAttentionLayer) and isinstance(moe, DeepSeekMoELayer)
            h = mla.forward_train(h)
            h, load_l = moe(h)
            loads.append(load_l)
        hf = self.ln_f(h)
        logits, mtp_logits = self._compute_heads(hf, compute_mtp=True)
        return logits, mtp_logits, torch.stack(loads, dim=0)

    def _forward_ep_train(self, byte_seq: Tensor, ans_pos: Tensor) -> tuple[Tensor, Tensor]:
        """Passe épisodique groupée (`torch.compile`, 0 graph break)."""
        bsz = int(byte_seq.shape[0])
        ans_max = int(ans_pos.shape[1])
        dev = byte_seq.device
        bos = torch.full((bsz, 1), BOS_BYTE, dtype=torch.long, device=dev)
        prev_in = torch.cat([bos, byte_seq[:, :-1].long()], dim=1)
        h = self._embed_input(prev_in, None)
        for mla, moe in zip(self.mla_layers, self.moe_layers, strict=True):
            assert isinstance(mla, MLAAttentionLayer) and isinstance(moe, DeepSeekMoELayer)
            h = mla.forward_train(h)
            h, _ = moe(h)
        pos_s = ans_pos.unsqueeze(-1).expand(bsz, ans_max, self.s_width)
        hf_ans = self.ln_f(h.gather(1, pos_s))
        logits, _ = self._compute_heads(hf_ans, compute_mtp=False)
        return logits, h

    def forward_with_mtp(
        self,
        byte_seq: Tensor,
        memory_state: DeepSeekMiniState,
        n_loops: int = 1,
        num_feats: Tensor | None = None,
        compute_mtp: bool = True,
    ) -> MTPForwardOutput[DeepSeekMiniState]:
        """Passe causale complète avec cache `MLA` (`Kraft = 1`, sans muter `memory_state`)."""
        _ = n_loops
        prev_in = torch.cat([memory_state.last_byte, byte_seq[:, :-1].long()], dim=1)
        h = self._embed_input(prev_in, num_feats)
        for idx, (mla, moe) in enumerate(zip(self.mla_layers, self.moe_layers, strict=True)):
            assert isinstance(mla, MLAAttentionLayer) and isinstance(moe, DeepSeekMoELayer)
            h, _ = mla.forward_cached(h, memory_state.latent_caches[idx])
            h, _ = moe(h)
        hf = self.ln_f(h)
        logits, mtp_logits = self._compute_heads(hf, compute_mtp=compute_mtp)
        probs = F.softmax(logits, dim=-1)
        step1 = LangForwardOutput(logits=logits, probs=probs, memory_state=memory_state)
        return MTPForwardOutput(step1=step1, mtp_logits=mtp_logits)

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: DeepSeekMiniState,
        n_loops: int = 1,
        num_feats: Tensor | None = None,
    ) -> LangForwardOutput[DeepSeekMiniState]:
        """Interface canonique `LangMemProtocol.score_bytes`."""
        return self.forward_with_mtp(
            byte_seq, memory_state, n_loops=n_loops, num_feats=num_feats, compute_mtp=False
        ).step1


@dataclass(frozen=True)
class Qwen4MiniState:
    """État hybride `Qwen4Mini` : matrice récurrente `MS-GDN` ou cache `(K, V)` par couche."""

    gdn_states: tuple[Tensor | None, ...]
    kv_caches: tuple[tuple[Tensor, Tensor] | None, ...]
    last_byte: Tensor


class Qwen4MiniModel(nn.Module):
    """Hybride frontière **`3× MS-GDN + 1× Causal Attention (RoPE + SDPA)`** + `MTP` iso-paramètres."""

    def __init__(
        self,
        s_width: int = 256,
        n_layers: int | None = None,
        mtp_k: int = 4,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_layers = (resolve_default_enc_layers(s_width) + 2) if n_layers is None else n_layers
        self.mtp_k = max(1, mtp_k)
        self.d_ff = resolve_qwen4_ffn_dim(s_width)

        self.emb = nn.Embedding(TOTAL_BYTE_TOKENS, s_width)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.w_num = nn.Linear(D_NUM, s_width, bias=False)
        nn.init.normal_(self.w_num.weight, std=0.02)

        layers: list[nn.Module] = []
        is_attn_flags: list[bool] = []
        for idx in range(self.n_layers):
            if (idx + 1) % 4 == 0:
                layers.append(CausalRoPEAttentionLayer(s_width, self.d_ff))
                is_attn_flags.append(True)
            else:
                layers.append(
                    MSSHKDALayer(
                        s_width=s_width,
                        chunk_size=chunk_size,
                        use_multiscale=True,
                        use_spherical=False,
                        use_delta=True,
                    )
                )
                is_attn_flags.append(False)
        self.layers = nn.ModuleList(layers)
        self.is_attn_flags: tuple[bool, ...] = tuple(is_attn_flags)

        self.ln_f = nn.LayerNorm(s_width)
        self.head_bias = nn.Parameter(torch.zeros(BYTE_VOCAB_SIZE))
        self.mtp_projs = nn.ModuleList(
            [nn.Linear(s_width, s_width, bias=False) for _ in range(max(0, self.mtp_k - 1))]
        )
        self.mtp_lns = nn.ModuleList([nn.LayerNorm(s_width) for _ in range(max(0, self.mtp_k - 1))])
        for mp in self.mtp_projs:
            assert isinstance(mp, nn.Linear)
            nn.init.orthogonal_(mp.weight, gain=0.2)

    def init_memory(self, batch_size: int, device: torch.device) -> Qwen4MiniState:
        """Initialise l'état hybride vide (`MS-GDN` + cache `RoPE`)."""
        return Qwen4MiniState(
            gdn_states=tuple(None for _ in range(self.n_layers)),
            kv_caches=tuple(None for _ in range(self.n_layers)),
            last_byte=torch.full((batch_size, 1), BOS_BYTE, dtype=torch.long, device=device),
        )

    def _embed_input(self, prev_in: Tensor, num_feats: Tensor | None) -> Tensor:
        dev = prev_in.device
        h: Tensor = self.emb(prev_in)
        if num_feats is not None:
            h = h + self.w_num(torch.asinh(num_feats.to(dtype=h.dtype)))
        if torch.is_autocast_enabled(dev.type):
            h = h.to(dtype=torch.get_autocast_dtype(dev.type))
        return h

    def _compute_heads(self, hf: Tensor, compute_mtp: bool) -> tuple[Tensor, tuple[Tensor, ...]]:
        dev = hf.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            e_f = self.emb.weight[:BYTE_VOCAB_SIZE].float()
            b_f = self.head_bias.float()
            logits = F.linear(hf.float(), e_f, b_f)
        if not compute_mtp:
            return logits, ()
        mtp_list: list[Tensor] = []
        for mp, mln in zip(self.mtp_projs, self.mtp_lns, strict=True):
            assert isinstance(mp, nn.Linear) and isinstance(mln, nn.LayerNorm)
            h_j = mln(hf + mp(F.silu(hf)))
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                mtp_list.append(F.linear(h_j.float(), e_f, b_f))
        return logits, tuple(mtp_list)

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: Qwen4MiniState,
        n_loops: int = 1,
        num_feats: Tensor | None = None,
    ) -> Qwen4MiniState:
        """Ingère `byte_seq` dans l'état hybride `3×MS-GDN + 1×RoPE`."""
        _ = n_loops
        if int(byte_seq.shape[1]) == 0:
            return memory_state
        prev_in = torch.cat([memory_state.last_byte, byte_seq[:, :-1].long()], dim=1)
        h = self._embed_input(prev_in, num_feats)
        next_gdn: list[Tensor | None] = []
        next_kv: list[tuple[Tensor, Tensor] | None] = []
        for idx, (layer, is_attn) in enumerate(zip(self.layers, self.is_attn_flags, strict=True)):
            if is_attn:
                assert isinstance(layer, CausalRoPEAttentionLayer)
                h, kv_out = layer.forward_cached(h, memory_state.kv_caches[idx])
                next_gdn.append(None)
                next_kv.append(kv_out)
            else:
                assert isinstance(layer, MSSHKDALayer)
                h, st_out = _run_msshkda_layer_causal(layer, h, state=memory_state.gdn_states[idx])
                next_gdn.append(st_out)
                next_kv.append(None)
        return Qwen4MiniState(
            gdn_states=tuple(next_gdn),
            kv_caches=tuple(next_kv),
            last_byte=byte_seq[:, -1:].long(),
        )

    def _forward_prose_train(
        self,
        byte_seq: Tensor,
        num_feats: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Passe d'entraînement hybride (`torch.compile`, `graph_count = 1, breaks = 0`)."""
        bsz = int(byte_seq.shape[0])
        dev = byte_seq.device
        bos = torch.full((bsz, 1), BOS_BYTE, dtype=torch.long, device=dev)
        prev_in = torch.cat([bos, byte_seq[:, :-1].long()], dim=1)
        h = self._embed_input(prev_in, num_feats)
        for layer, is_attn in zip(self.layers, self.is_attn_flags, strict=True):
            if is_attn:
                assert isinstance(layer, CausalRoPEAttentionLayer)
                h = layer.forward_train(h)
            else:
                assert isinstance(layer, MSSHKDALayer)
                h, _ = _run_msshkda_layer_causal(layer, h, state=None)
        hf = self.ln_f(h)
        return self._compute_heads(hf, compute_mtp=True)

    def _forward_ep_train(self, byte_seq: Tensor, ans_pos: Tensor) -> tuple[Tensor, Tensor]:
        """Passe épisodique groupée (`torch.compile`, 0 graph break)."""
        bsz = int(byte_seq.shape[0])
        ans_max = int(ans_pos.shape[1])
        dev = byte_seq.device
        bos = torch.full((bsz, 1), BOS_BYTE, dtype=torch.long, device=dev)
        prev_in = torch.cat([bos, byte_seq[:, :-1].long()], dim=1)
        h = self._embed_input(prev_in, None)
        for layer, is_attn in zip(self.layers, self.is_attn_flags, strict=True):
            if is_attn:
                assert isinstance(layer, CausalRoPEAttentionLayer)
                h = layer.forward_train(h)
            else:
                assert isinstance(layer, MSSHKDALayer)
                h, _ = _run_msshkda_layer_causal(layer, h, state=None)
        pos_s = ans_pos.unsqueeze(-1).expand(bsz, ans_max, self.s_width)
        hf_ans = self.ln_f(h.gather(1, pos_s))
        logits, _ = self._compute_heads(hf_ans, compute_mtp=False)
        return logits, h

    def forward_with_mtp(
        self,
        byte_seq: Tensor,
        memory_state: Qwen4MiniState,
        n_loops: int = 1,
        num_feats: Tensor | None = None,
        compute_mtp: bool = True,
    ) -> MTPForwardOutput[Qwen4MiniState]:
        """Passe causale hybride complète (`Kraft = 1`, sans muter `memory_state`)."""
        _ = n_loops
        prev_in = torch.cat([memory_state.last_byte, byte_seq[:, :-1].long()], dim=1)
        h = self._embed_input(prev_in, num_feats)
        for idx, (layer, is_attn) in enumerate(zip(self.layers, self.is_attn_flags, strict=True)):
            if is_attn:
                assert isinstance(layer, CausalRoPEAttentionLayer)
                h, _ = layer.forward_cached(h, memory_state.kv_caches[idx])
            else:
                assert isinstance(layer, MSSHKDALayer)
                h, _ = _run_msshkda_layer_causal(layer, h, state=memory_state.gdn_states[idx])
        hf = self.ln_f(h)
        logits, mtp_logits = self._compute_heads(hf, compute_mtp=compute_mtp)
        probs = F.softmax(logits, dim=-1)
        step1 = LangForwardOutput(logits=logits, probs=probs, memory_state=memory_state)
        return MTPForwardOutput(step1=step1, mtp_logits=mtp_logits)

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: Qwen4MiniState,
        n_loops: int = 1,
        num_feats: Tensor | None = None,
    ) -> LangForwardOutput[Qwen4MiniState]:
        """Interface canonique `LangMemProtocol.score_bytes`."""
        return self.forward_with_mtp(
            byte_seq, memory_state, n_loops=n_loops, num_feats=num_feats, compute_mtp=False
        ).step1


@dataclass(frozen=True)
class MSGDNIsoState:
    """État récurrent $O(1)$ du témoin pur `MSGDNIsoModel`."""

    layer_states: tuple[Tensor | None, ...]
    last_byte: Tensor


class MSGDNIsoModel(nn.Module):
    """Témoin récurrent pur `MS-GDN` + `w_num` (`D4`) + `MTP (k=4)` iso-paramètres."""

    def __init__(
        self,
        s_width: int = 256,
        n_layers: int | None = None,
        mtp_k: int = 4,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_layers = (resolve_default_enc_layers(s_width) + 2) if n_layers is None else n_layers
        self.mtp_k = max(1, mtp_k)
        self.emb = nn.Embedding(TOTAL_BYTE_TOKENS, s_width)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.w_num = nn.Linear(D_NUM, s_width, bias=False)
        nn.init.normal_(self.w_num.weight, std=0.02)
        self.layers = nn.ModuleList(
            [
                MSSHKDALayer(
                    s_width=s_width,
                    chunk_size=chunk_size,
                    use_multiscale=True,
                    use_spherical=False,
                    use_delta=True,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(s_width)
        self.head_bias = nn.Parameter(torch.zeros(BYTE_VOCAB_SIZE))
        self.mtp_projs = nn.ModuleList(
            [nn.Linear(s_width, s_width, bias=False) for _ in range(max(0, self.mtp_k - 1))]
        )
        self.mtp_lns = nn.ModuleList([nn.LayerNorm(s_width) for _ in range(max(0, self.mtp_k - 1))])
        for mp in self.mtp_projs:
            assert isinstance(mp, nn.Linear)
            nn.init.orthogonal_(mp.weight, gain=0.2)

    def init_memory(self, batch_size: int, device: torch.device) -> MSGDNIsoState:
        """Initialise un état récurrent $O(1)$ vierge."""
        return MSGDNIsoState(
            layer_states=tuple(None for _ in range(self.n_layers)),
            last_byte=torch.full((batch_size, 1), BOS_BYTE, dtype=torch.long, device=device),
        )

    def _embed_input(self, prev_in: Tensor, num_feats: Tensor | None) -> Tensor:
        dev = prev_in.device
        h: Tensor = self.emb(prev_in)
        if num_feats is not None:
            h = h + self.w_num(torch.asinh(num_feats.to(dtype=h.dtype)))
        if torch.is_autocast_enabled(dev.type):
            h = h.to(dtype=torch.get_autocast_dtype(dev.type))
        return h

    def _compute_heads(self, hf: Tensor, compute_mtp: bool) -> tuple[Tensor, tuple[Tensor, ...]]:
        dev = hf.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            e_f = self.emb.weight[:BYTE_VOCAB_SIZE].float()
            b_f = self.head_bias.float()
            logits = F.linear(hf.float(), e_f, b_f)
        if not compute_mtp:
            return logits, ()
        mtp_list: list[Tensor] = []
        for mp, mln in zip(self.mtp_projs, self.mtp_lns, strict=True):
            assert isinstance(mp, nn.Linear) and isinstance(mln, nn.LayerNorm)
            h_j = mln(hf + mp(F.silu(hf)))
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                mtp_list.append(F.linear(h_j.float(), e_f, b_f))
        return logits, tuple(mtp_list)

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: MSGDNIsoState,
        n_loops: int = 1,
        num_feats: Tensor | None = None,
    ) -> MSGDNIsoState:
        """Ingère `byte_seq` dans l'état récurrent `MS-GDN`."""
        _ = n_loops
        if int(byte_seq.shape[1]) == 0:
            return memory_state
        prev_in = torch.cat([memory_state.last_byte, byte_seq[:, :-1].long()], dim=1)
        h = self._embed_input(prev_in, num_feats)
        next_states: list[Tensor] = []
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, MSSHKDALayer)
            h, st_out = _run_msshkda_layer_causal(layer, h, state=memory_state.layer_states[idx])
            next_states.append(st_out)
        return MSGDNIsoState(
            layer_states=tuple(next_states),
            last_byte=byte_seq[:, -1:].long(),
        )

    def _forward_prose_train(
        self,
        byte_seq: Tensor,
        num_feats: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Passe d'entraînement `MS-GDN` (`torch.compile`, `graph_count = 1, breaks = 0`)."""
        bsz = int(byte_seq.shape[0])
        dev = byte_seq.device
        bos = torch.full((bsz, 1), BOS_BYTE, dtype=torch.long, device=dev)
        prev_in = torch.cat([bos, byte_seq[:, :-1].long()], dim=1)
        h = self._embed_input(prev_in, num_feats)
        for layer in self.layers:
            assert isinstance(layer, MSSHKDALayer)
            h, _ = _run_msshkda_layer_causal(layer, h, state=None)
        return self._compute_heads(self.ln_f(h), compute_mtp=True)

    def _forward_ep_train(self, byte_seq: Tensor, ans_pos: Tensor) -> tuple[Tensor, Tensor]:
        """Passe épisodique groupée (`torch.compile`, 0 graph break)."""
        bsz = int(byte_seq.shape[0])
        ans_max = int(ans_pos.shape[1])
        dev = byte_seq.device
        bos = torch.full((bsz, 1), BOS_BYTE, dtype=torch.long, device=dev)
        prev_in = torch.cat([bos, byte_seq[:, :-1].long()], dim=1)
        h = self._embed_input(prev_in, None)
        for layer in self.layers:
            assert isinstance(layer, MSSHKDALayer)
            h, _ = _run_msshkda_layer_causal(layer, h, state=None)
        pos_s = ans_pos.unsqueeze(-1).expand(bsz, ans_max, self.s_width)
        hf_ans = self.ln_f(h.gather(1, pos_s))
        logits, _ = self._compute_heads(hf_ans, compute_mtp=False)
        return logits, h

    def forward_with_mtp(
        self,
        byte_seq: Tensor,
        memory_state: MSGDNIsoState,
        n_loops: int = 1,
        num_feats: Tensor | None = None,
        compute_mtp: bool = True,
    ) -> MTPForwardOutput[MSGDNIsoState]:
        """Passe causale complète (`Kraft = 1`, sans muter `memory_state`)."""
        _ = n_loops
        prev_in = torch.cat([memory_state.last_byte, byte_seq[:, :-1].long()], dim=1)
        h = self._embed_input(prev_in, num_feats)
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, MSSHKDALayer)
            h, _ = _run_msshkda_layer_causal(layer, h, state=memory_state.layer_states[idx])
        hf = self.ln_f(h)
        logits, mtp_logits = self._compute_heads(hf, compute_mtp=compute_mtp)
        probs = F.softmax(logits, dim=-1)
        step1 = LangForwardOutput(logits=logits, probs=probs, memory_state=memory_state)
        return MTPForwardOutput(step1=step1, mtp_logits=mtp_logits)

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: MSGDNIsoState,
        n_loops: int = 1,
        num_feats: Tensor | None = None,
    ) -> LangForwardOutput[MSGDNIsoState]:
        """Interface canonique `LangMemProtocol.score_bytes`."""
        return self.forward_with_mtp(
            byte_seq, memory_state, n_loops=n_loops, num_feats=num_feats, compute_mtp=False
        ).step1


ArenaModel = UCLMC193Model | DeepSeekMiniModel | Qwen4MiniModel | MSGDNIsoModel


def count_active_and_total_params(model: nn.Module) -> tuple[int, int]:
    """Retourne `(active_params, total_params)` en distinguant exactement les experts MoE inactifs."""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not isinstance(model, DeepSeekMiniModel):
        return total, total
    inactive = 0
    for moe in model.moe_layers:
        assert isinstance(moe, DeepSeekMoELayer)
        act_m, tot_m = moe.active_and_total_params()
        inactive += tot_m - act_m
    return total - inactive, total


def build_c193_param_groups(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.01,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[dict[str, object]], list[str], list[str]]:
    """Partitionne proprement `Muon2D` (toutes matrices 2D cachées + experts MoE) vs `AdamW`.

    Garantit (`#145` pt. 1) :
      - Tous les poids 2D d'experts `DeepSeekMoE` (`shared_expert` & `routed_experts`) et `MLA`
        entrent dans `Muon2D` au même titre que `UCLM`, `Qwen4Mini` et `MSGDN_iso`.
      - `emb`, `w_num`, `head_bias`, `router`, `LayerNorm`, biais et scalaires `theta_kappa*` /
        `log_kappa*` / `g_*` / `halt_*` restent dans `AdamW` (`weight_decay = 0.0` sur scalaires,
        normes et biais).
    """
    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_no_decay: list[nn.Parameter] = []
    muon_names: list[str] = []
    adam_names: list[str] = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_excluded = (
            name.startswith(("emb", "head", "w_num", "ln_", "log_kappa", "theta_kappa"))
            or ".ln" in name
            or ".router." in name
            or "bias" in name
            or "log_kappa" in name
            or "theta_kappa" in name
        )
        if p.ndim == 2 and min(int(p.shape[0]), int(p.shape[1])) >= 4 and not is_excluded:
            muon_params.append(p)
            muon_names.append(name)
        else:
            adam_names.append(name)
            no_decay = (
                p.ndim < 2
                or "log_kappa" in name
                or "theta_kappa" in name
                or "bias" in name
                or name.startswith(("ln_", "g_", "halt_", "w_num"))
                or ".ln" in name
            )
            if no_decay:
                adam_no_decay.append(p)
            else:
                adam_decay.append(p)

    adam_all = adam_decay + adam_no_decay
    adam_groups: list[dict[str, object]] = []
    if adam_decay:
        adam_groups.append({"params": adam_decay, "lr": lr, "weight_decay": weight_decay})
    if adam_no_decay:
        adam_groups.append({"params": adam_no_decay, "lr": lr, "weight_decay": 0.0})
    return muon_params, adam_all, adam_groups, muon_names, adam_names


# =============================================================================
# 3. Vérificateurs exécutables (`Python`, `SymPy`, `ARC`) & Bibliothèque `MDL` octets bruts
# =============================================================================


class PythonSandboxVerifier:
    """Vérificateur Python réel en sous-processus isolé (`ulimit` CPU/RAM, timeout, 0 réseau/FS)."""

    def __init__(self, timeout_s: float = 2.0, mem_limit_mb: int = 256) -> None:
        self.timeout_s = timeout_s
        self.mem_limit_mb = mem_limit_mb

    def verify(self, task_id: str, candidate_bytes: bytes, lib_bytes: bytes) -> VerifierResult:
        """Exécute `lib_bytes + candidate_bytes` (+ harnais de test inclus) en sandbox isolé."""
        _ = task_id
        try:
            code_str = (lib_bytes + b"\n" + candidate_bytes).decode("utf-8")
        except UnicodeDecodeError as exc:
            return VerifierResult(False, 0.0, f"UnicodeDecodeError: {exc}\n".encode())

        # Garde-fou statique minimal contre imports réseau / processus avant exécution sandboxée
        if re.search(
            r"\b(subprocess|socket|urllib|http\.client|ctypes|shutil|os\.system|os\.popen)\b",
            code_str,
        ):
            return VerifierResult(False, 0.0, b"SecurityError: blocked module/call\n")

        cpu_lim = max(1, math.ceil(self.timeout_s))
        runner = (
            "import builtins, resource, sys\n"
            f"resource.setrlimit(resource.RLIMIT_CPU, ({cpu_lim}, {cpu_lim}))\n"
            f"mem_b = {self.mem_limit_mb * 1024 * 1024}\n"
            "try:\n"
            "    resource.setrlimit(resource.RLIMIT_AS, (mem_b, mem_b))\n"
            "except (ValueError, OSError):\n"
            "    pass\n"
            "def _blocked_open(*a, **kw):\n"
            "    raise PermissionError('fs_blocked')\n"
            "builtins.open = _blocked_open\n"
            "ns = {}\n"
            "exec(sys.stdin.read(), ns, ns)\n"
        )
        with tempfile.TemporaryDirectory() as tmp_cwd:
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", runner],
                    input=code_str.encode("utf-8"),
                    capture_output=True,
                    timeout=self.timeout_s,
                    cwd=tmp_cwd,
                    env={"PATH": "", "PYTHONNOUSERSITE": "1"},
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return VerifierResult(False, 0.0, b"TimeoutError: exceeded sandbox limit\n")

        if proc.returncode == 0:
            return VerifierResult(True, 1.0, b"OK\n")
        err_msg = (proc.stderr or proc.stdout or b"RuntimeError\n")[-512:]
        return VerifierResult(False, 0.0, err_msg)


class SymPyMathVerifier:
    """Vérificateur mathématique exact par `SymPy` (`sympy.simplify(pred - gold) == 0`)."""

    @staticmethod
    def _clean_expr(raw: str) -> str:
        s = raw.strip()
        if "####" in s:
            s = s.split("####")[-1].strip()
        s = s.replace("\\$", "").replace("$", "").replace(",", "")
        s = re.sub(r"\\boxed\{([^}]*)\}", r"\1", s)
        s = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"((\1)/(\2))", s)
        s = s.replace("\\left", "").replace("\\right", "").replace("\\pi", "pi")
        return s.strip().rstrip(".")

    def check_equivalent(self, pred_str: str, gold_str: str) -> bool:
        """Certifie l'équivalence algébrique exacte entre `pred_str` et `gold_str`."""
        p_clean = self._clean_expr(pred_str)
        g_clean = self._clean_expr(gold_str)
        if not p_clean or not g_clean:
            return False
        if p_clean == g_clean:
            return True
        try:
            p_expr = sympy.sympify(p_clean)
            g_expr = sympy.sympify(g_clean)
            diff = sympy.simplify(p_expr - g_expr)
            if diff == 0:
                return True
            if bool(getattr(diff, "is_number", False)):
                return abs(complex(diff.evalf())) < 1e-9
            return False
        except (sympy.SympifyError, TypeError, ValueError, ZeroDivisionError):
            return False

    def verify(self, task_id: str, candidate_bytes: bytes, lib_bytes: bytes) -> VerifierResult:
        """Compare `candidate_bytes` à la cible encodée dans `task_id` (`gold=<expr>`)."""
        _ = lib_bytes
        gold = task_id.removeprefix("gold=")
        pred = candidate_bytes.decode("utf-8", errors="replace").strip()
        if self.check_equivalent(pred, gold):
            return VerifierResult(True, 1.0, b"SymPy: OK\n")
        return VerifierResult(False, 0.0, f"SymPy mismatch: got {pred!r}\n".encode())


def serialize_arc_grid_bytes_and_coords(
    grid: Sequence[Sequence[int]],
) -> tuple[bytes, list[tuple[float, float, float, float]]]:
    """Sérialise une grille 2D `ARC` en octets UTF-8 bruts + coordonnées `(r/H, c/W, dr, dc)`."""
    h = max(1, len(grid))
    w = max(1, len(grid[0]) if grid else 1)
    out_bytes = bytearray()
    coords: list[tuple[float, float, float, float]] = []
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            ch = str(int(cell) % 10).encode("ascii")
            out_bytes.extend(ch)
            coords.append(
                (
                    float(r) / float(h),
                    float(c) / float(w),
                    1.0 / float(h),
                    1.0 / float(w),
                )
            )
        out_bytes.extend(b"\n")
        coords.append((float(r) / float(h), 1.0, 0.0, 0.0))
    return bytes(out_bytes), coords


def serialize_arc_task_bytes_and_coords(
    task: dict[str, object],
) -> tuple[bytes, bytes, NDArray[np.float32]]:
    """Sérialise un problème `ARC-AGI-1` en `(prefix_bytes, target_bytes, num_feats [T, 4])`."""
    prefix = bytearray()
    coords: list[tuple[float, float, float, float]] = []

    def _append_plain(raw: bytes) -> None:
        prefix.extend(raw)
        coords.extend([(0.0, 0.0, 0.0, 0.0)] * len(raw))

    train_pairs = task["train"]
    test_pairs = task["test"]
    assert isinstance(train_pairs, list) and isinstance(test_pairs, list)
    for idx, pair in enumerate(train_pairs):
        assert isinstance(pair, dict)
        _append_plain(f"Ex{idx} in:\n".encode())
        b_in, c_in = serialize_arc_grid_bytes_and_coords(pair["input"])
        prefix.extend(b_in)
        coords.extend(c_in)
        _append_plain(b"out:\n")
        b_out, c_out = serialize_arc_grid_bytes_and_coords(pair["output"])
        prefix.extend(b_out)
        coords.extend(c_out)

    t0 = test_pairs[0]
    assert isinstance(t0, dict)
    _append_plain(b"Test in:\n")
    b_tin, c_tin = serialize_arc_grid_bytes_and_coords(t0["input"])
    prefix.extend(b_tin)
    coords.extend(c_tin)
    _append_plain(b"out:\n")

    target_bytes, c_tgt = serialize_arc_grid_bytes_and_coords(t0["output"])
    all_coords = np.array(coords + c_tgt, dtype=np.float32)
    return bytes(prefix), target_bytes, all_coords


class ARCGridVerifier:
    """Vérificateur déterministe exact sur grilles 2D `ARC-AGI-1`."""

    @staticmethod
    def parse_grid_bytes(raw: bytes) -> list[list[int]] | None:
        """Parse une grille sérialisée en lignes de chiffres `0..9` (retourne `None` si malformée)."""
        lines = [
            ln.strip() for ln in raw.decode("utf-8", errors="ignore").splitlines() if ln.strip()
        ]
        if not lines:
            return None
        width = len(lines[0])
        if width == 0:
            return None
        grid: list[list[int]] = []
        for ln in lines:
            if len(ln) != width or not all("0" <= ch <= "9" for ch in ln):
                return None
            grid.append([int(ch) for ch in ln])
        return grid

    def verify(self, task_id: str, candidate_bytes: bytes, lib_bytes: bytes) -> VerifierResult:
        """Vérifie l'égalité exacte pixel-par-pixel contre la grille cible JSON de `task_id`."""
        _ = lib_bytes
        gold_grid = json.loads(task_id)
        pred_grid = self.parse_grid_bytes(candidate_bytes)
        if pred_grid is None:
            return VerifierResult(False, 0.0, b"ARC parse error: invalid grid\n")
        if pred_grid == gold_grid:
            return VerifierResult(True, 1.0, b"ARC exact match\n")
        if len(pred_grid) == len(gold_grid) and len(pred_grid[0]) == len(gold_grid[0]):
            total = len(gold_grid) * len(gold_grid[0])
            correct = sum(
                1
                for r in range(len(gold_grid))
                for c in range(len(gold_grid[0]))
                if pred_grid[r][c] == gold_grid[r][c]
            )
            return VerifierResult(
                False,
                float(correct) / float(max(1, total)),
                f"ARC cell match {correct}/{total}\n".encode(),
            )
        return VerifierResult(False, 0.0, b"ARC shape mismatch\n")


class UnifiedMDLLemmaLibrary:
    """Bibliothèque `MDL` unifiée en octets UTF-8 bruts gouvernée par `MDL_theta(L; P_ver)` exact.

    Implémente `c193_unified_bench_spec.md` §2 Éq. 4 (zéro seuil arbitraire) :
      `MDL_theta(L; P_ver) = sum_{l in L} L_theta(l | M_0) + sum_{p in P_ver} L_theta(p | M_t(L))`
    Un lemme vérifié non tautologique et non doublon n'est admis que si `delta_mdl < 0.0` strict.
    """

    def __init__(self, model: UCLMC193Model, device: torch.device, n_loops: int = 2) -> None:
        self.model = model
        self.device = device
        self.n_loops = n_loops
        self.lemmas: list[tuple[str, bytes]] = []
        self._semantic_sigs: set[str] = set()

    @torch.no_grad()
    def _code_length_bits(self, raw_bytes: bytes, mem_state: UCLMC193MemoryState) -> float:
        """Longueur de code préquentielle exacte en bits (`Kraft = 1`, `-sum log2 P_theta`)."""
        if not raw_bytes:
            return 0.0
        seq_t = bytes_to_tensor(raw_bytes, self.device)
        out = self.model.score_bytes(seq_t, mem_state, n_loops=self.n_loops)
        tgt = seq_t[0]
        p_true = out.probs[0, torch.arange(len(raw_bytes), device=self.device), tgt].clamp(
            min=1e-12
        )
        return float((-torch.log2(p_true)).sum().item())

    @torch.no_grad()
    def build_memory_state(
        self, lemma_subset: Sequence[tuple[str, bytes]] | None = None
    ) -> UCLMC193MemoryState:
        """Ingère la bibliothèque `lemma_subset` (ou active) dans une mémoire fraîche `M_0`."""
        items = self.lemmas if lemma_subset is None else list(lemma_subset)
        mem = self.model.init_memory(1, self.device)
        for lid, lbytes in items:
            mem = self.model.ingest_context(
                bytes_to_tensor(lbytes, self.device), mem, n_loops=self.n_loops, lemma_id=lid
            )
        return mem

    @torch.no_grad()
    def compute_mdl_bits(
        self,
        verified_programs: Sequence[bytes],
        lemma_subset: Sequence[tuple[str, bytes]] | None = None,
    ) -> float:
        """Calcule exactement `MDL_theta(L; P_ver)` en bits Kraft-valides."""
        items = self.lemmas if lemma_subset is None else list(lemma_subset)
        m0 = self.model.init_memory(1, self.device)
        lib_bits = sum(self._code_length_bits(lbytes, m0) for _, lbytes in items)
        mem_lib = self.build_memory_state(items)
        prog_bits = sum(self._code_length_bits(p, mem_lib) for p in verified_programs)
        return lib_bits + prog_bits

    @staticmethod
    def _is_trivial_or_tautology(lemma_bytes: bytes) -> bool:
        """Rejette les candidats vides ou tautologies triviales (`def f(x): return x`, `pass`)."""
        txt = lemma_bytes.decode("utf-8", errors="ignore").strip()
        if len(txt) < 8:
            return True
        norm = re.sub(r"\s+", " ", txt)
        if re.fullmatch(r"def [a-zA-Z_]\w*\((\w+)\): return \1", norm):
            return True
        return bool(re.fullmatch(r"def [a-zA-Z_]\w*\([^)]*\): pass", norm))

    def try_admit(
        self,
        lemma_id: str,
        lemma_bytes: bytes,
        verified_programs: Sequence[bytes],
        semantic_sig: str | None = None,
    ) -> tuple[bool, float]:
        """Admet `lemma_bytes` ssi non tautologique, non doublon et `delta_mdl < 0.0` strict."""
        if self._is_trivial_or_tautology(lemma_bytes):
            return False, 0.0
        sig = (
            semantic_sig
            if semantic_sig is not None
            else hashlib.sha256(re.sub(rb"\s+", b" ", lemma_bytes.strip())).hexdigest()[:16]
        )
        if sig in self._semantic_sigs:
            return False, 0.0
        mdl_before = self.compute_mdl_bits(verified_programs, self.lemmas)
        mdl_after = self.compute_mdl_bits(
            verified_programs, [*self.lemmas, (lemma_id, lemma_bytes)]
        )
        delta = mdl_after - mdl_before
        if delta < 0.0:
            self.lemmas.append((lemma_id, lemma_bytes))
            self._semantic_sigs.add(sig)
            return True, delta
        return False, delta

    def prune_mdl(self, verified_programs: Sequence[bytes]) -> list[str]:
        """Élague tout lemme dont le retrait vérifie `delta_mdl <= 0.0`."""
        pruned: list[str] = []
        idx = 0
        while idx < len(self.lemmas):
            mdl_cur = self.compute_mdl_bits(verified_programs, self.lemmas)
            without = self.lemmas[:idx] + self.lemmas[idx + 1 :]
            mdl_wo = self.compute_mdl_bits(verified_programs, without)
            if (mdl_wo - mdl_cur) <= 0.0:
                lid, lbytes = self.lemmas.pop(idx)
                sig = hashlib.sha256(re.sub(rb"\s+", b" ", lbytes.strip())).hexdigest()[:16]
                self._semantic_sigs.discard(sig)
                pruned.append(lid)
            else:
                idx += 1
        return pruned

    def lemma_prefix_bytes(self) -> bytes:
        """Retourne les octets exacts de la bibliothèque active (pour parité de contexte)."""
        return b"".join(lbytes for _, lbytes in self.lemmas)


# =============================================================================
# 4. Chargeur multi-domaines (`np.memmap`) & `LODO-PY5` borné (`<= 100 Mo`)
# =============================================================================


@dataclass(frozen=True)
class MultiDomainCorpusSpec:
    """Description des shards chargés (`data/train_multidomain/` ou fallback `train.txt`)."""

    data_source: str
    shard_names: tuple[str, ...]
    shard_paths: tuple[Path, ...]
    shard_sizes: tuple[int, ...]


class MultiDomainShardSampler:
    """Échantillonneur multi-domaines équilibré sans copie RAM (`np.memmap` `uint8`).

    Charge les shards présents dans `data/train_multidomain/` (`general_en.txt`, `general_fr.txt`,
    `code_python.txt`, `math_think.txt`) et bascule proprement sur `data/derived/oracle/train.txt`
    si le dossier multi-domaines n'est pas encore présent (ex. `--smoke-cpu`).
    """

    def __init__(
        self,
        data_dir: Path = TRAIN_MULTIDOMAIN_DIR,
        fallback_path: Path = TRAIN_CORPUS_PATH,
        max_bytes_per_shard: int = 0,
    ) -> None:
        preferred = ("general_en.txt", "general_fr.txt", "code_python.txt", "math_think.txt")
        found_paths: list[Path] = []
        if data_dir.exists() and data_dir.is_dir():
            for fname in preferred:
                cand = data_dir / fname
                if cand.exists() and cand.stat().st_size > 4096:
                    found_paths.append(cand)
            if not found_paths:
                for cand in sorted(data_dir.glob("*.txt")):
                    if cand.stat().st_size > 4096:
                        found_paths.append(cand)

        if found_paths:
            data_source = "train_multidomain"
            paths = tuple(found_paths)
        else:
            assert fallback_path.exists(), f"Corpus absent : {fallback_path}"
            data_source = "fallback_train_txt"
            paths = (fallback_path,)

        arrays: list[NDArray[np.uint8]] = []
        sizes: list[int] = []
        names: list[str] = []
        for p in paths:
            file_sz = int(p.stat().st_size)
            eff_sz = file_sz if max_bytes_per_shard <= 0 else min(file_sz, max_bytes_per_shard)
            mm: NDArray[np.uint8] = np.memmap(p, dtype=np.uint8, mode="r", shape=(eff_sz,))
            arrays.append(mm)
            sizes.append(eff_sz)
            names.append(p.stem)

        self.spec = MultiDomainCorpusSpec(
            data_source=data_source,
            shard_names=tuple(names),
            shard_paths=paths,
            shard_sizes=tuple(sizes),
        )
        self.arrays: tuple[NDArray[np.uint8], ...] = tuple(arrays)
        self.n_shards = len(self.arrays)

    def sample_batch(
        self,
        rng: np.random.Generator,
        batch_size: int,
        seq_len: int,
    ) -> tuple[NDArray[np.uint8], tuple[int, ...], tuple[int, ...]]:
        """Tire `batch_size` fenêtres équilibrées entre shards (`(batch_u8, shard_ids, starts)`)."""
        rows: list[NDArray[np.uint8]] = []
        shard_ids: list[int] = []
        starts: list[int] = []
        for idx in range(batch_size):
            sh = idx % self.n_shards
            arr = self.arrays[sh]
            n_b = int(arr.shape[0])
            assert n_b > seq_len + 1
            st = int(rng.integers(0, n_b - seq_len))
            rows.append(np.array(arr[st : st + seq_len], dtype=np.uint8, copy=True))
            shard_ids.append(sh)
            starts.append(st)
        return np.stack(rows, axis=0), tuple(shard_ids), tuple(starts)

    def extract_bounded_prefix_bytes(self, max_total_bytes: int) -> tuple[bytes, tuple[int, ...]]:
        """Extrait un préfixe équilibré borné (`<= max_total_bytes`) et renvoie `(raw, covered)`."""
        per_shard = max(4096, max_total_bytes // max(1, self.n_shards))
        parts: list[bytes] = []
        covered: list[int] = []
        for arr in self.arrays:
            take = min(int(arr.shape[0]), per_shard)
            parts.append(bytes(arr[:take]))
            covered.append(take)
        return b"".join(parts), tuple(covered)


class BoundedLODOPitmanYor:
    """Enveloppe `CompactLODOPitmanYor` bornée (`<= 100 Mo`) avec `LODO` strict par fenêtre (`#145`).

    Garantit qu'une fenêtre issue d'un offset `>= covered_bytes[shard]` (jamais vu par `PY5`) est
    évaluée avec `lodo_subtract=False`, tandis qu'une fenêtre vue par `PY5` subit le `LODO` exact.
    """

    def __init__(
        self,
        py5: CompactLODOPitmanYor,
        covered_bytes: tuple[int, ...],
    ) -> None:
        self.py5 = py5
        self.covered_bytes = covered_bytes

    @classmethod
    def fit_bounded(
        cls,
        sampler: MultiDomainShardSampler,
        max_bytes: int = 64_000_000,
        max_order: int = 5,
        discount: float = 0.72,
        cache_path: Path | None = None,
    ) -> BoundedLODOPitmanYor:
        """Construit (ou recharge du cache `.pt`) un `PY5` borné à `<= 100 Mo` sur `sampler`."""
        capped = min(max_bytes, 100_000_000)
        raw_sub, covered = sampler.extract_bounded_prefix_bytes(capped)
        expected_sha = hashlib.sha256(raw_sub).hexdigest()[:16]
        if cache_path is not None and cache_path.exists():
            py5 = CompactLODOPitmanYor.load_cache(cache_path)
            if py5.train_sha256 == expected_sha:
                return cls(py5=py5, covered_bytes=covered)
        py5 = CompactLODOPitmanYor.from_bytes(raw_sub, max_order=max_order, discount=discount)
        if cache_path is not None:
            py5.save_cache(cache_path)
        return cls(py5=py5, covered_bytes=covered)

    def predict_prose_batch_np(
        self,
        x_u8: NDArray[np.uint8],
        shard_ids: Sequence[int],
        starts: Sequence[int],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Calcule `(probs, meta)` avec `LODO` exact par position (zéro fuite sur fenêtres à cheval)."""
        bsz, seq_len = int(x_u8.shape[0]), int(x_u8.shape[1])
        seen_idx: list[int] = []
        unseen_idx: list[int] = []
        straddle_items: list[tuple[int, int]] = []  # (row_idx, split_k)
        for i in range(bsz):
            sh = int(shard_ids[i])
            cov = self.covered_bytes[sh] if sh < len(self.covered_bytes) else 0
            st = int(starts[i])
            if st + seq_len <= cov:
                seen_idx.append(i)
            elif st >= cov:
                unseen_idx.append(i)
            else:
                straddle_items.append((i, cov - st))

        if len(unseen_idx) == 0 and len(straddle_items) == 0:
            return self.py5.predict_batch_np(
                x_u8, tuple(b"" for _ in range(bsz)), lodo_subtract=True
            )
        if len(seen_idx) == 0 and len(straddle_items) == 0:
            return self.py5.predict_batch_np(
                x_u8, tuple(b"" for _ in range(bsz)), lodo_subtract=False
            )

        probs = np.empty((bsz, seq_len, BYTE_VOCAB_SIZE), dtype=np.float32)
        meta = np.empty((bsz, seq_len, 2), dtype=np.float32)
        if seen_idx:
            p_s, m_s = self.py5.predict_batch_np(
                x_u8[seen_idx], tuple(b"" for _ in seen_idx), lodo_subtract=True
            )
            probs[seen_idx] = p_s
            meta[seen_idx] = m_s
        if unseen_idx:
            p_u, m_u = self.py5.predict_batch_np(
                x_u8[unseen_idx], tuple(b"" for _ in unseen_idx), lodo_subtract=False
            )
            probs[unseen_idx] = p_u
            meta[unseen_idx] = m_u
        for row_i, k_split in straddle_items:
            p_pre, m_pre = self.py5.predict_batch_np(
                x_u8[row_i : row_i + 1, :k_split], (b"",), lodo_subtract=True
            )
            tail_start = max(0, k_split - self.py5.max_order)
            tail_ctx = bytes(x_u8[row_i, tail_start:k_split].tolist())
            p_suf, m_suf = self.py5.predict_batch_np(
                x_u8[row_i : row_i + 1, k_split:], (tail_ctx,), lodo_subtract=False
            )
            probs[row_i, :k_split] = p_pre[0]
            meta[row_i, :k_split] = m_pre[0]
            probs[row_i, k_split:] = p_suf[0]
            meta[row_i, k_split:] = m_suf[0]
        return probs, meta


# =============================================================================
# 5. Évaluateurs benchmarks modernes (`data/benchmarks/`) & mécanique interne
# =============================================================================


@torch.no_grad()
def _score_continuation_nll_per_byte[StateT](
    model: LangMemProtocol[StateT],
    prefix_state: StateT,
    option_bytes: bytes,
    n_loops: int,
    device: torch.device,
) -> tuple[float, float]:
    """Calcule `(mean_nll_per_byte, kraft_err)` de `option_bytes` conditionné par `prefix_state`."""
    if not option_bytes:
        return 8.0 * math.log(2.0), 0.0
    opt_t = bytes_to_tensor(option_bytes, device)
    out = model.score_bytes(opt_t, prefix_state, n_loops=n_loops)
    kraft_err = float((out.probs.sum(dim=-1) - 1.0).abs().max().item())
    tgt = opt_t[0]
    p_true = out.probs[0, torch.arange(len(option_bytes), device=device), tgt].clamp(min=1e-12)
    mean_nll = float((-torch.log(p_true)).mean().item())
    return mean_nll, kraft_err


@torch.no_grad()
def evaluate_mcq_benchmark[StateT](
    model: LangMemProtocol[StateT],
    items: Sequence[tuple[bytes, Sequence[bytes], int]],
    n_loops: int,
    device: torch.device,
    max_prompt_bytes: int = 1024,
) -> dict[str, float]:
    """Évalue une suite QCM par log-vraisemblance normalisée par octet (`Kraft = 1`, 0 biais longueur)."""
    if not items:
        return {"acc": 0.0, "n_items": 0.0, "kraft_max_err": 0.0}
    correct = 0
    max_k_err = 0.0
    for prompt_b, options_b, gold_idx in items:
        prompt_trim = prompt_b[-max_prompt_bytes:]
        m0 = model.init_memory(1, device)
        m_ctx = model.ingest_context(bytes_to_tensor(prompt_trim, device), m0, n_loops=n_loops)
        best_idx = 0
        best_nll = float("inf")
        for opt_idx, opt_b in enumerate(options_b):
            nll_pb, k_err = _score_continuation_nll_per_byte(
                model, m_ctx, opt_b, n_loops=n_loops, device=device
            )
            max_k_err = max(max_k_err, k_err)
            if nll_pb < best_nll:
                best_nll = nll_pb
                best_idx = opt_idx
        if best_idx == gold_idx:
            correct += 1
    return {
        "acc": round(float(correct) / float(len(items)), 4),
        "n_items": float(len(items)),
        "kraft_max_err": round(max_k_err, 6),
    }


def _load_mcq_items(name: str, limit: int) -> list[tuple[bytes, list[bytes], int]]:
    """Charge `limit` exemples réels d'un benchmark QCM de `data/benchmarks/`."""
    items: list[tuple[bytes, list[bytes], int]] = []
    if name == "mmlu_pro":
        path = BENCHMARKS_ROOT / "mmlu_pro" / "test.jsonl"
        if not path.exists():
            return items
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(items) >= limit:
                    break
                obj = json.loads(line)
                opts = [f" {o!s}\n".encode() for o in obj["options"]]
                gold = int(obj["answer_index"])
                if 0 <= gold < len(opts):
                    items.append((f"Question: {obj['question']}\nAnswer:".encode(), opts, gold))
    elif name == "global_mmlu_fr":
        path = BENCHMARKS_ROOT / "global_mmlu_fr" / "test.jsonl"
        if not path.exists():
            return items
        letter_to_idx = {"A": 0, "B": 1, "C": 2, "D": 3}
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(items) >= limit:
                    break
                obj = json.loads(line)
                gold = letter_to_idx.get(str(obj["answer"]).strip().upper(), -1)
                if gold < 0:
                    continue
                opts = [
                    f" {obj['option_a']}\n".encode(),
                    f" {obj['option_b']}\n".encode(),
                    f" {obj['option_c']}\n".encode(),
                    f" {obj['option_d']}\n".encode(),
                ]
                items.append((f"Question : {obj['question']}\nRéponse :".encode(), opts, gold))
    elif name == "arc_challenge":
        path = BENCHMARKS_ROOT / "arc_challenge" / "test.jsonl"
        if not path.exists():
            return items
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(items) >= limit:
                    break
                obj = json.loads(line)
                choices = obj["choices"]
                labels: list[str] = list(choices["label"])
                texts: list[str] = list(choices["text"])
                ans_key = str(obj["answerKey"])
                if ans_key not in labels:
                    continue
                gold = labels.index(ans_key)
                opts = [f" {t}\n".encode() for t in texts]
                items.append((f"Question: {obj['question']}\nAnswer:".encode(), opts, gold))
    elif name == "hellaswag":
        path = BENCHMARKS_ROOT / "hellaswag" / "validation.jsonl"
        if not path.exists():
            return items
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(items) >= limit:
                    break
                obj = json.loads(line)
                gold = int(obj["label"])
                opts = [f" {e}\n".encode() for e in obj["endings"]]
                if 0 <= gold < len(opts):
                    items.append((str(obj["ctx"]).encode("utf-8"), opts, gold))
    elif name == "paws_x_fr":
        path = BENCHMARKS_ROOT / "paws_x_fr" / "test.jsonl"
        if not path.exists():
            return items
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(items) >= limit:
                    break
                obj = json.loads(line)
                gold = int(obj["label"])
                prompt = (
                    f"Phrase 1 : {obj['sentence1']}\nPhrase 2 : {obj['sentence2']}\nParaphrase :"
                ).encode()
                items.append((prompt, [b" Non.\n", b" Oui.\n"], gold))
    return items


@torch.no_grad()
def evaluate_babilong_qa1[StateT](
    model: LangMemProtocol[StateT],
    lengths: Sequence[str],
    limit_per_len: int,
    n_loops: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Évalue le rappel long-contexte `BABILong qa1` (`0k`, `1k`, ...) en `bpc` cible & exactitude."""
    out: dict[str, dict[str, float]] = {}
    for length_tag in lengths:
        path = BENCHMARKS_ROOT / "babilong" / "qa1" / f"{length_tag}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(rows, list)
        sub = rows[:limit_per_len]
        unique_targets = sorted({str(r["target"]).strip() for r in rows[:100]})
        bpc_vals: list[float] = []
        correct = 0
        max_k_err = 0.0
        tag_salt = sum(ord(ch) for ch in length_tag)
        for row_idx, row in enumerate(sub):
            ctx_b = (str(row["input"]) + "\n" + str(row["question"])).encode("utf-8")
            gold_str = str(row["target"]).strip()
            rng_item = np.random.default_rng(193_000 + 1_009 * tag_salt + row_idx)
            distractors = [t for t in unique_targets if t != gold_str]
            if len(distractors) > 5:
                pick_idx = rng_item.choice(len(distractors), size=5, replace=False)
                picked_dist = [distractors[int(i)] for i in pick_idx]
            else:
                picked_dist = distractors
            raw_cands = [gold_str, *picked_dist]
            perm = [int(i) for i in rng_item.permutation(len(raw_cands))]
            cands = [raw_cands[i] for i in perm]
            gold_pos = perm.index(0)
            m0 = model.init_memory(1, device)
            m_ctx = model.ingest_context(bytes_to_tensor(ctx_b, device), m0, n_loops=n_loops)
            scores: list[float] = []
            for cand in cands:
                nll_pb, k_err = _score_continuation_nll_per_byte(
                    model, m_ctx, f" {cand}\n".encode(), n_loops=n_loops, device=device
                )
                max_k_err = max(max_k_err, k_err)
                scores.append(nll_pb)
            bpc_vals.append(scores[gold_pos] / math.log(2.0))
            if int(np.argmin(scores)) == gold_pos:
                correct += 1
        out[f"qa1_{length_tag}"] = {
            "target_bpc": round(float(np.mean(bpc_vals)) if bpc_vals else 8.0, 4),
            "acc": round(float(correct) / float(max(1, len(sub))), 4),
            "n_items": float(len(sub)),
            "kraft_max_err": round(max_k_err, 6),
        }
    return out


@torch.no_grad()
def evaluate_reference_bpc_benchmark[StateT](
    model: LangMemProtocol[StateT],
    pairs: Sequence[tuple[bytes, bytes]],
    n_loops: int,
    device: torch.device,
    max_prefix_bytes: int = 1024,
    max_target_bytes: int = 512,
    prefix_override: bytes = b"",
) -> dict[str, float]:
    """Mesure le `bpc` exact sur solutions de référence (`GSM8K`, `MATH-500`, `HumanEval+`, `MBPP+`)."""
    if not pairs:
        return {"bpc": 8.0, "n_items": 0.0, "kraft_max_err": 0.0}
    total_bits = 0.0
    total_bytes = 0
    max_k = 0.0
    for pref_b, tgt_b in pairs:
        full_pref = (prefix_override + pref_b)[-max_prefix_bytes:]
        tgt_trim = tgt_b[:max_target_bytes]
        if not tgt_trim:
            continue
        m0 = model.init_memory(1, device)
        m_ctx = model.ingest_context(bytes_to_tensor(full_pref, device), m0, n_loops=n_loops)
        nll_pb, k_err = _score_continuation_nll_per_byte(
            model, m_ctx, tgt_trim, n_loops=n_loops, device=device
        )
        max_k = max(max_k, k_err)
        total_bits += (nll_pb / math.log(2.0)) * float(len(tgt_trim))
        total_bytes += len(tgt_trim)
    return {
        "bpc": round(total_bits / float(max(1, total_bytes)), 4),
        "n_items": float(len(pairs)),
        "kraft_max_err": round(max_k, 6),
    }


def _load_reference_pairs(name: str, limit: int) -> list[tuple[bytes, bytes]]:
    """Charge `(prompt_bytes, reference_solution_bytes)` pour `gsm8k`, `math500`, `humaneval+`, `mbpp+`."""
    pairs: list[tuple[bytes, bytes]] = []
    if name == "gsm8k":
        path = BENCHMARKS_ROOT / "agi_human_suite" / "gsm8k_test.jsonl"
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if len(pairs) >= limit:
                        break
                    obj = json.loads(line)
                    pairs.append(
                        (
                            f"Question: {obj['question']}\nSolution:\n".encode(),
                            f"{obj['answer']}\n".encode(),
                        )
                    )
    elif name == "math500":
        path = BENCHMARKS_ROOT / "math500" / "test.jsonl"
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if len(pairs) >= limit:
                        break
                    obj = json.loads(line)
                    pairs.append(
                        (
                            f"Problem: {obj['problem']}\nSolution:\n".encode(),
                            f"{obj['solution']}\nAnswer: {obj['answer']}\n".encode(),
                        )
                    )
    elif name == "humanevalplus":
        path = BENCHMARKS_ROOT / "evalplus" / "humanevalplus_test.jsonl"
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if len(pairs) >= limit:
                        break
                    obj = json.loads(line)
                    pairs.append(
                        (
                            str(obj["prompt"]).encode("utf-8"),
                            str(obj["canonical_solution"]).encode("utf-8"),
                        )
                    )
    elif name == "mbppplus":
        path = BENCHMARKS_ROOT / "evalplus" / "mbppplus_test.jsonl"
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if len(pairs) >= limit:
                        break
                    obj = json.loads(line)
                    pairs.append(
                        (
                            f"# {obj['prompt']}\n".encode(),
                            f"{obj['code']}\n".encode(),
                        )
                    )
    return pairs


class _ArenaEvalProto[StateT](LangMemProtocol[StateT], Protocol):
    """Protocole générique strictement typé pour l'évaluation uniforme des 4 modèles de l'arène."""

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: StateT,
        n_loops: int = 1,
        num_feats: Tensor | None = None,
    ) -> LangForwardOutput[StateT]: ...

    def forward_with_mtp(
        self,
        byte_seq: Tensor,
        memory_state: StateT,
        n_loops: int = 1,
        num_feats: Tensor | None = None,
        *,
        compute_mtp: bool = True,
    ) -> MTPForwardOutput[StateT]: ...


@torch.no_grad()
def _evaluate_arc_agi_1_generic[StateT](
    model: _ArenaEvalProto[StateT],
    limit: int,
    n_loops: int,
    device: torch.device,
    use_num_coords: bool = True,
) -> dict[str, float]:
    """Implémentation générique typée d'`evaluate_arc_agi_1_bpc` (`StateT` résolu par modèle)."""
    arc_dir = BENCHMARKS_ROOT / "arc_agi_1" / "evaluation"
    if not arc_dir.exists():
        return {"bpc_raw": 8.0, "bpc_with_xnum": 8.0, "n_items": 0.0}
    files = sorted(arc_dir.glob("*.json"))[:limit]
    bits_raw = 0.0
    bits_num = 0.0
    tot_b = 0
    for fpath in files:
        task = json.loads(fpath.read_text(encoding="utf-8"))
        pref_b, tgt_b, coords = serialize_arc_task_bytes_and_coords(task)
        if not tgt_b or len(pref_b) + len(tgt_b) > 2048:
            continue
        full_b = pref_b + tgt_b
        seq_t = bytes_to_tensor(full_b, device)
        t_pref = len(pref_b)
        t_tgt = len(tgt_b)

        out_raw = model.score_bytes(seq_t, model.init_memory(1, device), n_loops=n_loops)
        tgt_ids = seq_t[0, t_pref:]
        p_raw = out_raw.probs[0, t_pref : t_pref + t_tgt][
            torch.arange(t_tgt, device=device), tgt_ids
        ].clamp(min=1e-12)
        bits_raw += float((-torch.log2(p_raw)).sum().item())

        if use_num_coords:
            # Alignement strict : prev_in[t] porte les coordonnées de l'octet précédent (0 en t=0)
            num_prev = np.zeros_like(coords)
            num_prev[1:] = coords[:-1]
            num_t = torch.from_numpy(num_prev).unsqueeze(0).to(device)
            out_num = model.score_bytes(
                seq_t, model.init_memory(1, device), n_loops=n_loops, num_feats=num_t
            )
            p_num = out_num.probs[0, t_pref : t_pref + t_tgt][
                torch.arange(t_tgt, device=device), tgt_ids
            ].clamp(min=1e-12)
            bits_num += float((-torch.log2(p_num)).sum().item())
        tot_b += t_tgt

    return {
        "bpc_raw": round(bits_raw / float(max(1, tot_b)), 4),
        "bpc_with_xnum": round(
            (bits_num if use_num_coords else bits_raw) / float(max(1, tot_b)), 4
        ),
        "n_items": float(len(files)),
    }


@torch.no_grad()
def evaluate_arc_agi_1_bpc(
    model: ArenaModel,
    limit: int,
    n_loops: int,
    device: torch.device,
    use_num_coords: bool = True,
) -> dict[str, float]:
    """Évalue `ARC-AGI-1` (`evaluation/*.json`) en `bpc` cible pur octets et avec coordonnées `x_num`."""
    if isinstance(model, UCLMC193Model):
        return _evaluate_arc_agi_1_generic(model, limit, n_loops, device, use_num_coords)
    if isinstance(model, DeepSeekMiniModel):
        return _evaluate_arc_agi_1_generic(model, limit, n_loops, device, use_num_coords)
    if isinstance(model, Qwen4MiniModel):
        return _evaluate_arc_agi_1_generic(model, limit, n_loops, device, use_num_coords)
    return _evaluate_arc_agi_1_generic(model, limit, n_loops, device, use_num_coords)


@torch.no_grad()
def evaluate_persistent_memory_1shot(
    model: UCLMC193Model,
    episodes: Sequence[LangMemoryEpisode],
    n_loops: int,
    device: torch.device,
) -> dict[str, float]:
    """Vérifie la persistance 1-shot sur disque (chaud déplacé ET session froide `reset_session_states`)."""
    if not episodes:
        return {
            "post_b7_persisted_acc": 0.0,
            "untouched_persisted_acc": 0.0,
            "inject_persisted_acc": 0.0,
            "cold_post_b7_persisted_acc": 0.0,
            "cold_untouched_persisted_acc": 0.0,
            "cold_inject_persisted_acc": 0.0,
            "max_reload_drift": 0.0,
        }
    counts: dict[str, int] = {
        "warm_post_b7": 0,
        "warm_untouched": 0,
        "warm_inject": 0,
        "cold_post_b7": 0,
        "cold_untouched": 0,
        "cold_inject": 0,
    }
    max_drift = 0.0
    with tempfile.TemporaryDirectory() as tmp_dir:
        mem_file = Path(tmp_dir) / "persisted_mem.pt"
        for ep in episodes:
            m0 = model.init_memory(1, device)
            m1 = model.ingest_context(bytes_to_tensor(ep.base_passage, device), m0, n_loops=n_loops)
            m2 = model.ingest_context(
                bytes_to_tensor(ep.revision_passage, device), m1, n_loops=n_loops
            )
            m3 = model.ingest_context(
                bytes_to_tensor(ep.inject_passage, device), m2, n_loops=n_loops
            )
            save_memory(mem_file, m3, py5_memory=None)
            m3_rel, _ = load_memory(mem_file, device)
            m3_cold = reset_session_states(m3_rel)

            queries = (
                ("post_b7", ep.query_2hop_prefix, ep.post_b7_target_idx),
                ("untouched", ep.untouched_query_prefix, ep.untouched_target_idx),
                ("inject", ep.inject_query_prefix, ep.inject_target_idx),
            )
            for tag, mem_cur in (("warm", m3_rel), ("cold", m3_cold)):
                for q_name, q_pref, target_idx in queries:
                    q_t = bytes_to_tensor(q_pref, device)
                    m_cur = model.ingest_context(q_t, mem_cur, n_loops=n_loops)
                    m_dir = (
                        model.ingest_context(q_t, m3, n_loops=n_loops) if tag == "warm" else None
                    )
                    best_idx = 0
                    best_nll = float("inf")
                    for ci, cand_b in enumerate(ep.candidates):
                        c_t = bytes_to_tensor(cand_b, device)
                        o_rel = model.score_bytes(c_t, m_cur, n_loops=n_loops)
                        if m_dir is not None:
                            o_dir = model.score_bytes(c_t, m_dir, n_loops=n_loops)
                            drift = float((o_dir.probs - o_rel.probs).abs().max().item())
                            max_drift = max(max_drift, drift)
                        p_t = o_rel.probs[
                            0, torch.arange(len(cand_b), device=device), c_t[0]
                        ].clamp(min=1e-12)
                        nll = float((-torch.log(p_t)).mean().item())
                        if nll < best_nll:
                            best_nll = nll
                            best_idx = ci
                    if best_idx == target_idx:
                        counts[f"{tag}_{q_name}"] += 1

    n_ep = float(len(episodes))
    return {
        "post_b7_persisted_acc": round(float(counts["warm_post_b7"]) / n_ep, 4),
        "untouched_persisted_acc": round(float(counts["warm_untouched"]) / n_ep, 4),
        "inject_persisted_acc": round(float(counts["warm_inject"]) / n_ep, 4),
        "cold_post_b7_persisted_acc": round(float(counts["cold_post_b7"]) / n_ep, 4),
        "cold_untouched_persisted_acc": round(float(counts["cold_untouched"]) / n_ep, 4),
        "cold_inject_persisted_acc": round(float(counts["cold_inject"]) / n_ep, 4),
        "max_reload_drift": round(max_drift, 8),
    }


@torch.no_grad()
def _eval_ref_bpc_arena(
    mdl: ArenaModel,
    pairs: Sequence[tuple[bytes, bytes]],
    n_loops: int,
    device: torch.device,
    prefix_override: bytes = b"",
) -> dict[str, float]:
    """Dépêche typée `evaluate_reference_bpc_benchmark` sur `ArenaModel`."""
    if isinstance(mdl, UCLMC193Model):
        return evaluate_reference_bpc_benchmark(
            mdl, pairs, n_loops=n_loops, device=device, prefix_override=prefix_override
        )
    if isinstance(mdl, DeepSeekMiniModel):
        return evaluate_reference_bpc_benchmark(
            mdl, pairs, n_loops=n_loops, device=device, prefix_override=prefix_override
        )
    if isinstance(mdl, Qwen4MiniModel):
        return evaluate_reference_bpc_benchmark(
            mdl, pairs, n_loops=n_loops, device=device, prefix_override=prefix_override
        )
    return evaluate_reference_bpc_benchmark(
        mdl, pairs, n_loops=n_loops, device=device, prefix_override=prefix_override
    )


@torch.no_grad()
def evaluate_with_mdl_context_parity(
    models: dict[str, ArenaModel],
    lemma_bytes_prefix: bytes,
    pairs: Sequence[tuple[bytes, bytes]],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Évalue tous les modèles avec parité stricte de contexte (`sans L_MDL` vs `avec L_MDL`)."""
    report: dict[str, dict[str, float]] = {}
    for name, mdl in models.items():
        n_l = 2 if isinstance(mdl, UCLMC193Model) else 1
        res_no = _eval_ref_bpc_arena(mdl, pairs, n_loops=n_l, device=device, prefix_override=b"")
        res_with = _eval_ref_bpc_arena(
            mdl, pairs, n_loops=n_l, device=device, prefix_override=lemma_bytes_prefix
        )
        report[name] = {
            "bpc_no_mdl": res_no["bpc"],
            "bpc_with_mdl_parity": res_with["bpc"],
            "delta_bpc": round(res_with["bpc"] - res_no["bpc"], 4),
        }
    return report


def _load_windows_from_bytes(raw: bytes, n_max: int) -> Tensor:
    nw = min(n_max, len(raw) // WINDOW_LEN)
    assert nw > 0
    arr = np.frombuffer(raw[: nw * WINDOW_LEN], dtype=np.uint8).astype(np.int64)
    return torch.from_numpy(arr.reshape(nw, WINDOW_LEN).copy())


@torch.no_grad()
def _eval_suite_a_arena(
    model: ArenaModel,
    windows: Tensor,
    n_loops: int,
    device: torch.device,
) -> dict[str, float]:
    """Dépêche typée `evaluate_suite_a_compression` sur `ArenaModel`."""
    if isinstance(model, UCLMC193Model):
        return evaluate_suite_a_compression(model, windows, n_loops=n_loops, device=device)
    if isinstance(model, DeepSeekMiniModel):
        return evaluate_suite_a_compression(model, windows, n_loops=n_loops, device=device)
    if isinstance(model, Qwen4MiniModel):
        return evaluate_suite_a_compression(model, windows, n_loops=n_loops, device=device)
    return evaluate_suite_a_compression(model, windows, n_loops=n_loops, device=device)


@torch.no_grad()
def _evaluate_arena_model_generic[StateT](
    name: str,
    model: _ArenaEvalProto[StateT],
    module_ref: nn.Module,
    uclm_ref: UCLMC193Model | None,
    fr_test_win: Tensor,
    en_test_win: Tensor | None,
    eps_b_test: Sequence[LangMemoryEpisode],
    eps_d_test: Sequence[LangP6Episode],
    eval_bench_limit: int,
    device: torch.device,
) -> dict[str, object]:
    """Implémentation générique typée d'`evaluate_arena_model` (`StateT` résolu par modèle)."""
    module_ref.eval()
    n_loops = 4 if uclm_ref is not None else 1

    suite_a_fr = evaluate_suite_a_compression(model, fr_test_win, n_loops=n_loops, device=device)
    suite_a_en = (
        evaluate_suite_a_compression(model, en_test_win, n_loops=n_loops, device=device)
        if en_test_win is not None
        else {"bpc": 0.0, "ctx_sens": 0.0, "kraft_max_err": 0.0}
    )
    suite_b = evaluate_suite_b_p8_b7(model, eps_b_test, n_loops=n_loops, device=device)
    suite_d = evaluate_suite_d_p6_vnm(model, eps_d_test, n_loops=n_loops, device=device)

    internal: dict[str, object] = {
        "suite_a_fr": {k: round(v, 4) for k, v in suite_a_fr.items()},
        "suite_a_wikitext103_en": {k: round(v, 4) for k, v in suite_a_en.items()},
        "suite_b_p8_b7": {k: round(v, 4) for k, v in suite_b.items()},
        "suite_d_p6_vnm": {k: round(v, 4) for k, v in suite_d.items()},
    }
    if uclm_ref is not None:
        scaling_r: dict[str, dict[str, float]] = {}
        for r_val in (1, 2, 4):
            sa_r = evaluate_suite_a_compression(uclm_ref, fr_test_win, n_loops=r_val, device=device)
            sd_r = evaluate_suite_d_p6_vnm(uclm_ref, eps_d_test, n_loops=r_val, device=device)
            scaling_r[f"R{r_val}"] = {
                "bpc_fr": round(sa_r["bpc"], 4),
                "ctx_sens_fr": round(sa_r["ctx_sens"], 4),
                "p6_vnm": round(sd_r["vnm_utility_mean"], 4),
                "p6_ece": round(sd_r["ece"], 4),
            }
        internal["frozen_scaling_R"] = scaling_r
        internal["persistent_1shot_disk"] = evaluate_persistent_memory_1shot(
            uclm_ref, eps_b_test[: min(8, len(eps_b_test))], n_loops=n_loops, device=device
        )
        internal["scalars_post_train"] = {
            "kappa_read": round(float(uclm_ref._kappa_read().item()), 4)
            if uclm_ref.theta_kappa_read is not None
            else 0.0,
            "kappa_ov": round(float(uclm_ref._kappa_ov().item()), 4)
            if uclm_ref.theta_kappa_ov_delta is not None
            else 0.0,
            "kappa_conf": round(float(uclm_ref._kappa_conf().item()), 4)
            if uclm_ref.log_kappa_conf is not None
            else 0.0,
            "kappa_out": round(float(uclm_ref._kappa_out().item()), 4)
            if uclm_ref.log_kappa_out is not None
            else 0.0,
        }

    # Benchmarks modernes réels depuis `data/benchmarks/`
    modern: dict[str, object] = {}
    if eval_bench_limit > 0:
        for mcq_name in ("mmlu_pro", "global_mmlu_fr", "arc_challenge", "hellaswag", "paws_x_fr"):
            mcq_items = _load_mcq_items(mcq_name, limit=eval_bench_limit)
            if mcq_items:
                modern[mcq_name] = evaluate_mcq_benchmark(
                    model, mcq_items, n_loops=n_loops, device=device
                )
        modern["babilong"] = evaluate_babilong_qa1(
            model,
            lengths=("0k", "1k"),
            limit_per_len=max(1, min(eval_bench_limit, 16)),
            n_loops=n_loops,
            device=device,
        )
        for ref_name in ("gsm8k", "math500", "humanevalplus", "mbppplus"):
            pairs = _load_reference_pairs(ref_name, limit=eval_bench_limit)
            if pairs:
                modern[f"{ref_name}_bpc"] = evaluate_reference_bpc_benchmark(
                    model, pairs, n_loops=n_loops, device=device
                )
        modern["arc_agi_1"] = _evaluate_arc_agi_1_generic(
            model, limit=max(1, min(eval_bench_limit, 16)), n_loops=n_loops, device=device
        )

    act_p, tot_p = count_active_and_total_params(module_ref)
    return {
        "model": name,
        "active_params": act_p,
        "total_params": tot_p,
        "internal_mechanics": internal,
        "modern_benchmarks": modern,
    }


@torch.no_grad()
def evaluate_arena_model(
    name: str,
    model: ArenaModel,
    fr_test_win: Tensor,
    en_test_win: Tensor | None,
    eps_b_test: Sequence[LangMemoryEpisode],
    eps_d_test: Sequence[LangP6Episode],
    eval_bench_limit: int,
    device: torch.device,
) -> dict[str, object]:
    """Exécute la batterie complète d'évaluation (mécanique interne + benchmarks modernes réels)."""
    if isinstance(model, UCLMC193Model):
        return _evaluate_arena_model_generic(
            name,
            model,
            model,
            model,
            fr_test_win,
            en_test_win,
            eps_b_test,
            eps_d_test,
            eval_bench_limit,
            device,
        )
    if isinstance(model, DeepSeekMiniModel):
        return _evaluate_arena_model_generic(
            name,
            model,
            model,
            None,
            fr_test_win,
            en_test_win,
            eps_b_test,
            eps_d_test,
            eval_bench_limit,
            device,
        )
    if isinstance(model, Qwen4MiniModel):
        return _evaluate_arena_model_generic(
            name,
            model,
            model,
            None,
            fr_test_win,
            en_test_win,
            eps_b_test,
            eps_d_test,
            eval_bench_limit,
            device,
        )
    return _evaluate_arena_model_generic(
        name,
        model,
        model,
        None,
        fr_test_win,
        en_test_win,
        eps_b_test,
        eps_d_test,
        eval_bench_limit,
        device,
    )


# =============================================================================
# 6. Entraînement arène, `estimate_gpu_resources`, `N0` bloquant, `--smoke-cpu` & CLI
# =============================================================================


@dataclass(frozen=True)
class _ArenaEpStepBatch:
    """Lot épisodique double vue (concaténée + multi-sessions à formes statiques)."""

    seq_all: Tensor
    pos_all: Tensor
    mask_all: Tensor
    p_all: Tensor | None
    m_all: Tensor | None
    ctx_seq: Tensor
    ctx_valid: Tensor
    ctx_p: Tensor | None
    ctx_m: Tensor | None
    qa_seq: Tensor
    qa_valid: Tensor
    qa_pos: Tensor
    qa_p: Tensor | None
    qa_m: Tensor | None
    nb: int
    nd: int


def resolve_ep_loop_curriculum(step: int, total_steps: int, fixed_loops: int | None = None) -> int:
    """Curriculum bouclé épisodique `R ∈ {2, 4}` (zéro `R=1` sur les branches 2-sauts, <= 2 graphes)."""
    if fixed_loops is not None:
        return max(1, int(fixed_loops))
    return 2 if step < (max(1, int(total_steps)) // 2) else 4


class _ArenaDynamicEpisodeSampler:
    """Générateur épisodique dynamique avec distracteurs neutres post-révision à formes statiques.

    Enveloppe `_DynamicTrainEpisodeSampler` sans aucune constante dédiée ni fuite `val`/`test_hidden`.
    """

    def __init__(
        self,
        base_sampler: _DynamicTrainEpisodeSampler,
        t_ctx_fixed: int = 640,
        t_qa_fixed: int = 80,
        ans_max: int = 16,
    ) -> None:
        self.base_sampler = base_sampler
        self.t_ctx_fixed = max(64, int(t_ctx_fixed))
        self.t_qa_fixed = max(32, int(t_qa_fixed))
        self.t_ep_fixed = self.t_ctx_fixed + self.t_qa_fixed
        self.ans_max = max(8, int(ans_max))
        self._base_seed = int(base_sampler.base_seed)

    def sample_b_episode(self, ep_idx: int) -> LangMemoryEpisode:
        """Délègue l'échantillonnage d'un épisode `Suite B` de base."""
        return self.base_sampler.sample_b_episode(ep_idx)

    def sample_d_episode(self, ep_idx: int) -> LangP6Episode:
        """Délègue l'échantillonnage d'un épisode `Suite D` de base."""
        return self.base_sampler.sample_d_episode(ep_idx)

    def _sample_neutral_distractors(
        self,
        rng: np.random.Generator,
        n_facts: int,
        existing_bytes: bytes,
        max_extra_bytes: int,
    ) -> bytes:
        """Génère `0..n_facts` faits neutres disjoints sur le plan lexical et bornés en octets."""
        if n_facts <= 0 or max_extra_bytes <= 24:
            return b""
        existing_low = existing_bytes.decode("utf-8", errors="ignore").lower()
        candidates = self.base_sampler._sample_fresh_words(rng, 2 * n_facts + 12)
        fresh = [w for w in candidates if w.lower() not in existing_low]
        templates = (
            "Observation: {a} implique {b}.\n",
            "Archive: {a} renvoie vers {b}.\n",
            "Dans ce dossier, {a} relie {b}.\n",
        )
        parts: list[bytes] = []
        used_bytes = 0
        idx = 0
        while len(parts) < n_facts and (idx + 1) < len(fresh):
            w_a = fresh[idx]
            w_b = fresh[idx + 1]
            idx += 2
            tmpl = templates[int(rng.integers(0, len(templates)))]
            line = tmpl.format(a=w_a, b=w_b).encode("utf-8")
            if used_bytes + len(line) > max_extra_bytes:
                break
            parts.append(line)
            used_bytes += len(line)
        return b"".join(parts)

    def build_step_batch(
        self,
        step: int,
        b_ep: int,
        d_ep: int,
        py5_csr: CompactLODOPitmanYor | None = None,
    ) -> _ArenaEpStepBatch:
        """Construit un lot épisodique double vue à formes 100 % statiques (`0` recompilation)."""
        rng = np.random.default_rng(self._base_seed * 1_000_003 + int(step) * 7919 + 17)
        nb = max(0, int(b_ep))
        nd = max(0, int(d_ep))
        rows_data: list[tuple[bytes, bytes, bytes]] = []

        for i in range(nb):
            ep_b = self.base_sampler.sample_b_episode(int(step) * max(1, nb) + i)
            base_all = ep_b.base_passage + ep_b.revision_passage + ep_b.inject_passage

            ctx0 = ep_b.base_passage
            d0 = self._sample_neutral_distractors(
                rng, int(rng.integers(0, 3)), base_all, self.t_ctx_fixed - len(ctx0)
            )
            rows_data.append(
                (ctx0 + d0, ep_b.query_2hop_prefix, ep_b.candidates[ep_b.pre_b7_target_idx])
            )

            mid_inj = ep_b.inject_passage if float(rng.random()) < 0.5 else b""
            ctx1 = ep_b.base_passage + ep_b.revision_passage + mid_inj
            d1 = self._sample_neutral_distractors(
                rng, int(rng.integers(1, 4)), base_all, self.t_ctx_fixed - len(ctx1)
            )
            rows_data.append(
                (ctx1 + d1, ep_b.query_2hop_prefix, ep_b.candidates[ep_b.post_b7_target_idx])
            )

            ctx2 = ep_b.base_passage + ep_b.revision_passage
            d2 = self._sample_neutral_distractors(
                rng, int(rng.integers(1, 4)), base_all, self.t_ctx_fixed - len(ctx2)
            )
            rows_data.append(
                (
                    ctx2 + d2,
                    ep_b.untouched_query_prefix,
                    ep_b.candidates[ep_b.untouched_target_idx],
                )
            )

            ctx3 = ep_b.base_passage + ep_b.revision_passage + ep_b.inject_passage
            d3 = self._sample_neutral_distractors(
                rng, int(rng.integers(1, 4)), base_all, self.t_ctx_fixed - len(ctx3)
            )
            rows_data.append(
                (ctx3 + d3, ep_b.inject_query_prefix, ep_b.candidates[ep_b.inject_target_idx])
            )

        for j in range(nd):
            ep_d = self.base_sampler.sample_d_episode(int(step) * max(1, nd) + j)
            d_d = self._sample_neutral_distractors(
                rng,
                int(rng.integers(0, 3)),
                ep_d.passage + ep_d.query_prefix,
                self.t_ctx_fixed - len(ep_d.passage),
            )
            rows_data.append(
                (ep_d.passage + d_d, ep_d.query_prefix, ep_d.candidates[ep_d.target_idx])
            )

        n_rows = len(rows_data)
        ctx_np = np.full((n_rows, self.t_ctx_fixed), 32, dtype=np.int64)
        ctx_val_np = np.zeros((n_rows, self.t_ctx_fixed), dtype=np.bool_)
        qa_np = np.full((n_rows, self.t_qa_fixed), 32, dtype=np.int64)
        qa_val_np = np.zeros((n_rows, self.t_qa_fixed), dtype=np.bool_)
        qa_pos_np = np.zeros((n_rows, self.ans_max), dtype=np.int64)
        seq_all_np = np.full((n_rows, self.t_ep_fixed), 32, dtype=np.int64)
        pos_all_np = np.zeros((n_rows, self.ans_max), dtype=np.int64)
        mask_np = np.zeros((n_rows, self.ans_max), dtype=np.float32)

        for r, (ctx_b, q_pref, cand_b) in enumerate(rows_data):
            l_ctx = min(len(ctx_b), self.t_ctx_fixed)
            l_q = min(len(q_pref), max(1, self.t_qa_fixed - 1))
            l_c = min(len(cand_b), min(self.ans_max, self.t_qa_fixed - l_q))
            l_qa = l_q + l_c

            ctx_arr = np.frombuffer(ctx_b[:l_ctx], dtype=np.uint8).astype(np.int64)
            qa_arr = np.frombuffer(q_pref[:l_q] + cand_b[:l_c], dtype=np.uint8).astype(np.int64)
            ctx_np[r, :l_ctx] = ctx_arr
            ctx_val_np[r, :l_ctx] = True
            qa_np[r, :l_qa] = qa_arr
            qa_val_np[r, :l_qa] = True
            seq_all_np[r, :l_ctx] = ctx_arr
            seq_all_np[r, l_ctx : l_ctx + l_qa] = qa_arr

            last_qa_p = max(0, l_qa - 1)
            qa_pos_np[r, :] = last_qa_p
            if l_c > 0:
                qa_pos_np[r, :l_c] = np.arange(l_q, l_q + l_c, dtype=np.int64)
                mask_np[r, :l_c] = 1.0
            pos_all_np[r, :] = l_ctx + qa_pos_np[r, :]

        seq_all = torch.from_numpy(seq_all_np)
        pos_all = torch.from_numpy(pos_all_np)
        mask_all = torch.from_numpy(mask_np)
        ctx_seq = torch.from_numpy(ctx_np)
        ctx_valid = torch.from_numpy(ctx_val_np)
        qa_seq = torch.from_numpy(qa_np)
        qa_valid = torch.from_numpy(qa_val_np)
        qa_pos = torch.from_numpy(qa_pos_np)

        if py5_csr is not None and n_rows > 0:
            empty_tails = tuple(b"" for _ in range(n_rows))
            p_all: Tensor | None
            m_all: Tensor | None
            ctx_p: Tensor | None
            ctx_m: Tensor | None
            qa_p: Tensor | None
            qa_m: Tensor | None
            p_all, m_all = py5_csr.predict_batch_readonly(seq_all, empty_tails, lodo_subtract=False)
            ctx_p, ctx_m = py5_csr.predict_batch_readonly(ctx_seq, empty_tails, lodo_subtract=False)
            qa_p, qa_m = py5_csr.predict_batch_readonly(qa_seq, empty_tails, lodo_subtract=False)
        else:
            p_all = m_all = ctx_p = ctx_m = qa_p = qa_m = None

        return _ArenaEpStepBatch(
            seq_all=seq_all,
            pos_all=pos_all,
            mask_all=mask_all,
            p_all=p_all,
            m_all=m_all,
            ctx_seq=ctx_seq,
            ctx_valid=ctx_valid,
            ctx_p=ctx_p,
            ctx_m=ctx_m,
            qa_seq=qa_seq,
            qa_valid=qa_valid,
            qa_pos=qa_pos,
            qa_p=qa_p,
            qa_m=qa_m,
            nb=nb,
            nd=nd,
        )


def _compute_arena_episode_loss(
    model: ArenaModel,
    batch_cpu: _ArenaEpStepBatch,
    n_loops: int,
    device: torch.device,
    compiled_ep_uclm: Callable[
        [Tensor, Tensor | None, Tensor | None, Tensor, int], tuple[Tensor, Tensor]
    ]
    | None = None,
    compiled_ep_cold: Callable[
        [
            Tensor,
            Tensor,
            Tensor | None,
            Tensor | None,
            Tensor,
            Tensor,
            Tensor | None,
            Tensor | None,
            Tensor,
            int,
        ],
        tuple[Tensor, Tensor],
    ]
    | None = None,
    compiled_ep_base: Callable[[Tensor, Tensor], tuple[Tensor, Tensor]] | None = None,
    use_multisession: bool = False,
) -> Tensor:
    """Calcule la perte épisodique équilibrée `50/50` (`Suite B` / `Suite D P6`) en mode chaud ou multi-sessions."""

    def _move(t_cpu: Tensor) -> Tensor:
        if device.type == "cuda":
            return t_cpu.pin_memory().to(device, non_blocking=True)
        return t_cpu.to(device)

    mask_all = _move(batch_cpu.mask_all)
    ctx_valid = _move(batch_cpu.ctx_valid)

    if isinstance(model, UCLMC193Model) and use_multisession:
        ctx_seq = _move(batch_cpu.ctx_seq)
        ctx_p = None if batch_cpu.ctx_p is None else _move(batch_cpu.ctx_p)
        ctx_m = None if batch_cpu.ctx_m is None else _move(batch_cpu.ctx_m)
        qa_seq = _move(batch_cpu.qa_seq)
        qa_valid = _move(batch_cpu.qa_valid)
        qa_pos = _move(batch_cpu.qa_pos)
        qa_p = None if batch_cpu.qa_p is None else _move(batch_cpu.qa_p)
        qa_m = None if batch_cpu.qa_m is None else _move(batch_cpu.qa_m)
        tgt_ans = qa_seq.gather(1, qa_pos)
        fn_cold = (
            model._forward_ep_multisession_train if compiled_ep_cold is None else compiled_ep_cold
        )
        ans_logits, h_trunk = fn_cold(
            ctx_seq,
            ctx_valid,
            ctx_p,
            ctx_m,
            qa_seq,
            qa_valid,
            qa_p,
            qa_m,
            qa_pos,
            n_loops,
        )
        ctx_seq_for_d = ctx_seq
        ctx_h_slice = h_trunk
    else:
        seq_all = _move(batch_cpu.seq_all)
        pos_all = _move(batch_cpu.pos_all)
        tgt_ans = seq_all.gather(1, pos_all)
        p_all = None if batch_cpu.p_all is None else _move(batch_cpu.p_all)
        m_all = None if batch_cpu.m_all is None else _move(batch_cpu.m_all)
        if isinstance(model, UCLMC193Model):
            fn_u = model._forward_ep_train if compiled_ep_uclm is None else compiled_ep_uclm
            ans_logits, h_trunk = fn_u(seq_all, p_all, m_all, pos_all, n_loops)
        else:
            fn_b = model._forward_ep_train if compiled_ep_base is None else compiled_ep_base
            ans_logits, h_trunk = fn_b(seq_all, pos_all)
        t_ctx = int(ctx_valid.shape[1])
        ctx_seq_for_d = seq_all[:, :t_ctx]
        ctx_h_slice = h_trunk[:, :t_ctx]

    ce_tok = F.cross_entropy(
        ans_logits.float().reshape(-1, BYTE_VOCAB_SIZE), tgt_ans.reshape(-1), reduction="none"
    ).view(ans_logits.shape[0], ans_logits.shape[1])
    row_loss = (ce_tok * mask_all).sum(dim=1) / mask_all.sum(dim=1).clamp(min=1.0)

    suite_losses: list[Tensor] = []
    n_b_rows = batch_cpu.nb * 4
    if batch_cpu.nb > 0:
        suite_losses.append(row_loss[:n_b_rows].mean())
    if batch_cpu.nd > 0:
        ans_d = row_loss[n_b_rows:].mean()
        d_mask = ctx_valid[n_b_rows:].float()
        if int(ctx_valid.shape[1]) > 0:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                hf_ctx = model.ln_f(ctx_h_slice[n_b_rows:].float())
                ctx_lg = F.linear(
                    hf_ctx,
                    model.emb.weight[:BYTE_VOCAB_SIZE].float(),
                    model.head_bias.float(),
                )
                ctx_ce = F.cross_entropy(
                    ctx_lg.reshape(-1, BYTE_VOCAB_SIZE),
                    ctx_seq_for_d[n_b_rows:].reshape(-1),
                    reduction="none",
                ).view_as(d_mask)
                ctx_d = (ctx_ce * d_mask).sum() / d_mask.sum().clamp(min=1.0)
            suite_losses.append(ans_d + 0.15 * ctx_d)
        else:
            suite_losses.append(ans_d)
    return torch.stack(suite_losses).mean()


def _save_arena_ckpt_atomic(
    path: Path,
    model: nn.Module,
    opt_muon: Muon2D,
    opt_adam: torch.optim.AdamW,
    rng: np.random.Generator,
    device: torch.device,
    step: int,
    config: dict[str, object],
) -> None:
    """Sauvegarde atomiquement un checkpoint d'entraînement complet (poids + opt + RNG)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "opt_muon": opt_muon.state_dict(),
            "opt_adam": opt_adam.state_dict(),
            "np_rng_state": rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "config": config,
        },
        tmp,
    )
    os.replace(tmp, path)


def train_arena_model(
    name: str,
    model: ArenaModel,
    sampler: MultiDomainShardSampler,
    bounded_py5: BoundedLODOPitmanYor | None,
    ep_sampler: _ArenaDynamicEpisodeSampler | _DynamicTrainEpisodeSampler | None,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr_muon: float,
    lr_adam: float,
    ep_weight: float,
    use_bf16: bool,
    use_compile: bool,
    fixed_loops: int | None,
    seed: int,
    device: torch.device,
    save_ckpt: Path | None = None,
    resume_ckpt: Path | None = None,
    save_every: int = 500,
    ep_batch_size: int = 2,
    ep_every: int = 1,
) -> dict[str, float]:
    """Entraîne n'importe lequel des 4 modèles de l'arène dans des conditions strictement symétriques."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    model.train()

    muon_p, adam_p, adam_groups, _, _ = build_c193_param_groups(
        model, lr=lr_adam, weight_decay=0.01
    )
    opt_muon = Muon2D(muon_p, lr=lr_muon, momentum=0.95, weight_decay=0.01)
    opt_adam = torch.optim.AdamW(adam_groups)

    start_step = 0
    if resume_ckpt is not None and resume_ckpt.exists():
        blob = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(blob["model"])
        opt_muon.load_state_dict(blob["opt_muon"])
        opt_adam.load_state_dict(blob["opt_adam"])
        if blob.get("np_rng_state") is not None:
            rng.bit_generator.state = blob["np_rng_state"]
        if isinstance(blob.get("torch_rng_state"), Tensor):
            torch.set_rng_state(blob["torch_rng_state"].cpu())
        if device.type == "cuda" and isinstance(blob.get("cuda_rng_state"), list):
            torch.cuda.set_rng_state_all(
                [t.cpu() for t in blob["cuda_rng_state"] if isinstance(t, Tensor)]
            )
        start_step = int(blob["step"])

    arena_ep_sampler: _ArenaDynamicEpisodeSampler | None
    if ep_sampler is None:
        arena_ep_sampler = None
    elif isinstance(ep_sampler, _ArenaDynamicEpisodeSampler):
        arena_ep_sampler = ep_sampler
    else:
        arena_ep_sampler = _ArenaDynamicEpisodeSampler(ep_sampler)

    use_ep = arena_ep_sampler is not None and ep_weight > 0.0
    b_ep = max(1, int(ep_batch_size))
    d_ep = max(4, ((b_ep + 3) // 4) * 4)
    ep_step_every = max(1, int(ep_every))

    use_py5_train = isinstance(model, UCLMC193Model) and model.use_py5 and bounded_py5 is not None
    ep_py5_csr = bounded_py5.py5 if (use_py5_train and bounded_py5 is not None) else None

    compiled_prose_uclm = (
        torch.compile(model._forward_prose_train)
        if (use_compile and device.type == "cuda" and isinstance(model, UCLMC193Model))
        else None
    )
    compiled_prose_ds = (
        torch.compile(model._forward_prose_train)
        if (use_compile and device.type == "cuda" and isinstance(model, DeepSeekMiniModel))
        else None
    )
    compiled_prose_std = (
        torch.compile(model._forward_prose_train)
        if (
            use_compile
            and device.type == "cuda"
            and isinstance(model, (Qwen4MiniModel, MSGDNIsoModel))
        )
        else None
    )
    compiled_ep_uclm = (
        torch.compile(model._forward_ep_train)
        if (use_compile and device.type == "cuda" and isinstance(model, UCLMC193Model) and use_ep)
        else None
    )
    compiled_ep_cold = (
        torch.compile(model._forward_ep_multisession_train)
        if (use_compile and device.type == "cuda" and isinstance(model, UCLMC193Model) and use_ep)
        else None
    )
    compiled_ep_base = (
        torch.compile(model._forward_ep_train)
        if (
            use_compile
            and device.type == "cuda"
            and not isinstance(model, UCLMC193Model)
            and use_ep
        )
        else None
    )

    use_amp = use_bf16 and (device.type == "cuda" or device.type == "cpu")
    warm_steps = max(1, int(0.05 * steps))
    log_every = max(1, steps // 10)
    t0 = time.perf_counter()
    first_bpc = 0.0
    last_bpc = 8.0
    last_ep_bpc = 8.0
    tokens_done = 0

    def _prep_prose(
        draw: tuple[NDArray[np.uint8], tuple[int, ...], tuple[int, ...]],
    ) -> tuple[NDArray[np.uint8], NDArray[np.float32] | None, NDArray[np.float32] | None]:
        x_u8_loc, sh_ids, sts = draw
        if use_py5_train and bounded_py5 is not None:
            p_np, m_np = bounded_py5.predict_prose_batch_np(x_u8_loc, sh_ids, sts)
            return x_u8_loc, p_np, m_np
        return x_u8_loc, None, None

    def _prep_ep(step_idx: int) -> _ArenaEpStepBatch | None:
        if not use_ep or arena_ep_sampler is None or (step_idx % ep_step_every != 0):
            return None
        return arena_ep_sampler.build_step_batch(step_idx, b_ep=b_ep, d_ep=d_ep, py5_csr=ep_py5_csr)

    def _to_dev(t_cpu: Tensor) -> Tensor:
        if device.type == "cuda":
            return t_cpu.pin_memory().to(device, non_blocking=True)
        return t_cpu.to(device)

    prefetch_exec = (
        ThreadPoolExecutor(max_workers=2)
        if (device.type == "cuda" and (use_py5_train or use_ep))
        else None
    )
    next_prose_fut: (
        Future[tuple[NDArray[np.uint8], NDArray[np.float32] | None, NDArray[np.float32] | None]]
        | None
    ) = None
    next_ep_fut: Future[_ArenaEpStepBatch | None] | None = None

    try:
        for step in range(start_step, steps):
            r_cur = (
                resolve_loop_curriculum(step, steps, fixed_loops=fixed_loops)
                if isinstance(model, UCLMC193Model)
                else 1
            )
            r_ep = (
                resolve_ep_loop_curriculum(step, steps, fixed_loops=fixed_loops)
                if isinstance(model, UCLMC193Model)
                else 1
            )
            ep_call_idx = step // ep_step_every
            ep_use_cold = isinstance(model, UCLMC193Model) and ((ep_call_idx % 3) != 0)
            if step < warm_steps:
                mult = float(step + 1) / float(warm_steps)
            else:
                prog = float(step - warm_steps) / float(max(1, steps - warm_steps))
                mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt_muon.param_groups:
                pg["lr"] = lr_muon * mult
            for pg in opt_adam.param_groups:
                pg["lr"] = lr_adam * mult

            if next_prose_fut is not None:
                x_u8, p_np_cur, m_np_cur = next_prose_fut.result()
                next_prose_fut = None
            else:
                x_u8, p_np_cur, m_np_cur = _prep_prose(
                    sampler.sample_batch(rng, batch_size, seq_len)
                )

            if next_ep_fut is not None:
                ep_batch_cur = next_ep_fut.result()
                next_ep_fut = None
            else:
                ep_batch_cur = _prep_ep(step)

            is_log = step == start_step or (step + 1) % log_every == 0 or step == steps - 1
            is_ckpt = (
                save_ckpt is not None
                and save_every > 0
                and ((step + 1) % save_every == 0 or step == steps - 1)
            )
            if prefetch_exec is not None and not is_ckpt and (step + 1) < steps:
                next_prose_fut = prefetch_exec.submit(
                    _prep_prose, sampler.sample_batch(rng, batch_size, seq_len)
                )
                next_ep_fut = prefetch_exec.submit(_prep_ep, step + 1)

            xb = _to_dev(torch.from_numpy(x_u8.astype(np.int64)))
            p_lodo = None if p_np_cur is None else _to_dev(torch.from_numpy(p_np_cur))
            m_lodo = None if m_np_cur is None else _to_dev(torch.from_numpy(m_np_cur))

            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)

            moe_loads_det: Tensor | None = None
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                if isinstance(model, UCLMC193Model):
                    fn_u = (
                        model._forward_prose_train
                        if compiled_prose_uclm is None
                        else compiled_prose_uclm
                    )
                    lg_u, mtp_u = fn_u(xb, p_lodo, m_lodo, r_cur)
                    prose_loss, prose_step1 = compute_mtp_loss_tensors(lg_u, mtp_u, xb)
                elif isinstance(model, DeepSeekMiniModel):
                    fn_d = (
                        model._forward_prose_train
                        if compiled_prose_ds is None
                        else compiled_prose_ds
                    )
                    lg_d, mtp_d, loads_d = fn_d(xb)
                    moe_loads_det = loads_d.detach()
                    prose_loss, prose_step1 = compute_mtp_loss_tensors(lg_d, mtp_d, xb)
                else:
                    fn_s = (
                        model._forward_prose_train
                        if compiled_prose_std is None
                        else compiled_prose_std
                    )
                    lg_s, mtp_s = fn_s(xb)
                    prose_loss, prose_step1 = compute_mtp_loss_tensors(lg_s, mtp_s, xb)
            torch.autograd.backward(prose_loss)

            ep_loss_det: Tensor | None = None
            if ep_batch_cur is not None:
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
                ):
                    ep_loss = _compute_arena_episode_loss(
                        model,
                        ep_batch_cur,
                        n_loops=r_ep,
                        device=device,
                        compiled_ep_uclm=compiled_ep_uclm,
                        compiled_ep_cold=compiled_ep_cold,
                        compiled_ep_base=compiled_ep_base,
                        use_multisession=ep_use_cold,
                    )
                torch.autograd.backward(ep_weight * ep_loss)
                ep_loss_det = ep_loss.detach()

            if adam_p:
                torch.nn.utils.clip_grad_norm_(adam_p, 1.0)
            if muon_p:
                torch.nn.utils.clip_grad_norm_(muon_p, 1.0)
            opt_muon.step()
            opt_adam.step()
            # Équilibrage *auxiliary-loss-free* post-pas hors graphe compilé (`#145` pt. 1)
            if isinstance(model, DeepSeekMiniModel) and moe_loads_det is not None:
                model.update_moe_biases(moe_loads_det)
            tokens_done += batch_size * seq_len

            if is_log or is_ckpt:
                cur_bpc = float(prose_step1.detach().item()) / math.log(2.0)
                if step == start_step:
                    first_bpc = cur_bpc
                last_bpc = cur_bpc
                if ep_loss_det is not None:
                    last_ep_bpc = float(ep_loss_det.item()) / math.log(2.0)
            if is_log:
                el = time.perf_counter() - t0
                tps = float(tokens_done) / max(1e-6, el)
                r_tag = f"{r_cur}/{r_ep}" if isinstance(model, UCLMC193Model) else f"{r_cur}"
                print(
                    f"  [{name:14s}] step={step + 1:5d}/{steps} R={r_tag} "
                    f"prose_bpc={last_bpc:.4f} ep_bpc={last_ep_bpc:.4f} "
                    f"tok/s={tps:,.0f} ({el:.1f}s)",
                    flush=True,
                )
            if is_ckpt and save_ckpt is not None:
                _save_arena_ckpt_atomic(
                    save_ckpt,
                    model,
                    opt_muon,
                    opt_adam,
                    rng,
                    device,
                    step=step + 1,
                    config={"name": name, "s_width": model.s_width, "steps": steps},
                )
    finally:
        if prefetch_exec is not None:
            prefetch_exec.shutdown(wait=True)

    model.eval()
    el_tot = time.perf_counter() - t0
    return {
        "steps_executed": float(steps - start_step),
        "train_time_s": round(el_tot, 2),
        "tokens_per_sec": round(float(tokens_done) / max(1e-6, el_tot), 1),
        "first_prose_bpc": round(first_bpc, 4),
        "final_prose_bpc": round(last_bpc, 4),
        "final_ep_bpc": round(last_ep_bpc, 4),
    }


def build_arena_models(
    s_width: int,
    n_enc_layers: int | None = None,
    py5_memory: CompactLODOPitmanYor | None = None,
    mtp_k: int = 4,
    only_models: Sequence[str] | None = None,
) -> dict[str, ArenaModel]:
    """Instancie les 4 modèles de l'arène à iso-paramètres actifs (`< 2 %`)."""
    n_enc = resolve_default_enc_layers(s_width) if n_enc_layers is None else n_enc_layers
    wanted = (
        {"UCLM_C193", "DeepSeekMini", "Qwen4Mini", "MSGDN_iso"}
        if only_models is None
        else set(only_models)
    )
    models: dict[str, ArenaModel] = {}
    if "UCLM_C193" in wanted:
        models["UCLM_C193"] = UCLMC193Model(
            s_width=s_width,
            n_enc_layers=n_enc,
            py5_memory=py5_memory,
            use_living_mem=True,
            use_py5=True,
            mtp_k=mtp_k,
        )
    if "DeepSeekMini" in wanted:
        models["DeepSeekMini"] = DeepSeekMiniModel(
            s_width=s_width, n_layers=n_enc + 2, n_routed=8, top_k=2, mtp_k=mtp_k
        )
    if "Qwen4Mini" in wanted:
        models["Qwen4Mini"] = Qwen4MiniModel(s_width=s_width, n_layers=n_enc + 2, mtp_k=mtp_k)
    if "MSGDN_iso" in wanted:
        models["MSGDN_iso"] = MSGDNIsoModel(s_width=s_width, n_layers=n_enc + 2, mtp_k=mtp_k)
    return models


def estimate_c193_gpu_resources(
    s_width: int,
    n_enc_layers: int | None,
    batch_size: int,
    seq_len: int,
    total_steps: int,
    mtp_k: int = 4,
    use_bf16: bool = True,
    ep_batch_size: int = 2,
    ep_every: int = 1,
    ep_weight: float = 0.25,
) -> dict[str, object]:
    """Estime paramètres actifs/totaux, écart iso (`< 2 %`), VRAM pic réelle et durée GPU."""
    models = build_arena_models(s_width=s_width, n_enc_layers=n_enc_layers, mtp_k=mtp_k)
    act_uclm, _ = count_active_and_total_params(models["UCLM_C193"])
    model_rows: dict[str, dict[str, object]] = {}
    max_spread = 0.0
    act_elem = 2 if use_bf16 else 4
    n_enc = resolve_default_enc_layers(s_width) if n_enc_layers is None else n_enc_layers
    n_lay = n_enc + 2
    b_ep = max(1, int(ep_batch_size))
    d_ep = max(4, ((b_ep + 3) // 4) * 4)
    ep_rows = 4 * b_ep + d_ep
    ep_step_every = max(1, int(ep_every))
    use_ep = ep_weight > 0.0

    for m_name, mdl in models.items():
        act_p, tot_p = count_active_and_total_params(mdl)
        spread = 100.0 * abs(act_p - act_uclm) / float(min(act_p, act_uclm))
        max_spread = max(max_spread, spread)
        muon_p, adam_p, _, _, _ = build_c193_param_groups(mdl, lr=1e-3)
        n_muon = sum(p.numel() for p in muon_p)
        n_adam = sum(p.numel() for p in adam_p)
        static_b = (tot_p * 8) + (n_muon * 4) + (n_adam * 8)
        mtp_act = mtp_k * batch_size * seq_len * BYTE_VOCAB_SIZE * 4

        if isinstance(mdl, UCLMC193Model):
            enc_act = n_enc * 22 * batch_size * seq_len * s_width * act_elem
            core_act = 4 * 14 * batch_size * seq_len * s_width * act_elem
            vmf_act = 10 * batch_size * seq_len * seq_len * 4
            moe_dense_act = 0
            prose_act = enc_act + core_act + vmf_act + mtp_act
            if use_ep:
                ep_enc = n_enc * 22 * ep_rows * 640 * s_width * act_elem
                ep_core = 4 * 14 * ep_rows * 16 * s_width * act_elem
                ep_vmf = (10 * ep_rows * 640 * 640 + 12 * ep_rows * 80 * 720) * 4
                ep_act_bytes = (
                    ep_enc + ep_core + ep_vmf + mtp_k * ep_rows * 16 * BYTE_VOCAB_SIZE * 4
                )
            else:
                ep_act_bytes = 0
        else:
            enc_act = n_lay * 22 * batch_size * seq_len * s_width * act_elem
            core_act = 0
            moe_dense_act = (
                n_lay * (1 + mdl.n_routed) * 3 * batch_size * seq_len * mdl.d_expert * act_elem
                if isinstance(mdl, DeepSeekMiniModel)
                else 0
            )
            vmf_act = (
                4 * batch_size * seq_len * seq_len * act_elem
                if isinstance(mdl, (DeepSeekMiniModel, Qwen4MiniModel))
                else 0
            )
            prose_act = enc_act + moe_dense_act + vmf_act + mtp_act
            if use_ep:
                ep_enc = n_lay * 22 * ep_rows * 720 * s_width * act_elem
                ep_moe = (
                    n_lay * (1 + mdl.n_routed) * 3 * ep_rows * 720 * mdl.d_expert * act_elem
                    if isinstance(mdl, DeepSeekMiniModel)
                    else 0
                )
                ep_attn = (
                    4 * ep_rows * 720 * 720 * act_elem
                    if isinstance(mdl, (DeepSeekMiniModel, Qwen4MiniModel))
                    else 0
                )
                ep_act_bytes = (
                    ep_enc + ep_moe + ep_attn + mtp_k * ep_rows * 16 * BYTE_VOCAB_SIZE * 4
                )
            else:
                ep_act_bytes = 0

        act_b = max(prose_act, ep_act_bytes)
        vram_gb = (static_b + act_b) * 1.45 / (1024.0**3)
        # DeepSeekMoELayer exécute tous les `1 + n_routed` experts en dense -> FLOPs sur `tot_p`
        eff_flop_params = tot_p if isinstance(mdl, DeepSeekMiniModel) else act_p
        ep_amort = (
            1.0 + float(ep_rows * 720) / float(max(1, batch_size * seq_len * ep_step_every))
            if use_ep
            else 1.0
        )
        flops_step = (
            6.0
            * float(eff_flop_params)
            * float(batch_size * seq_len)
            * (2.4 if m_name == "UCLM_C193" else 1.2)
            * ep_amort
        )
        l4_min = (flops_step * float(total_steps)) / (18e12 * 60.0)
        a100_min = (flops_step * float(total_steps)) / (55e12 * 60.0)
        h100_min = (flops_step * float(total_steps)) / (110e12 * 60.0)
        model_rows[m_name] = {
            "active_params": act_p,
            "total_params": tot_p,
            "effective_dense_flops_params": eff_flop_params,
            "iso_active_spread_pct": round(spread, 3),
            "muon_2d_params": n_muon,
            "adamw_params": n_adam,
            "est_prose_act_gb": round(float(prose_act) / (1024.0**3), 3),
            "est_ep_act_gb": round(float(ep_act_bytes) / (1024.0**3), 3),
            "est_peak_vram_gb": round(vram_gb, 3),
            "est_min_L4": round(l4_min, 2),
            "est_min_A100": round(a100_min, 2),
            "est_min_H100": round(h100_min, 2),
        }

    return {
        "s_width": s_width,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "total_steps": total_steps,
        "ep_batch_size": b_ep,
        "ep_every": ep_step_every,
        "max_iso_active_spread_pct": round(max_spread, 3),
        "models": model_rows,
    }


def _permute_bytes(raw: bytes, perm: Sequence[int]) -> bytes:
    return bytes(perm[b] for b in raw)


def verify_c193_n0_invariants(device: torch.device | None = None) -> dict[str, object]:
    """Vérifie tous les invariants bloquants `N0` de `C193` (`#144`, `#145`, spec §5, 0 mock)."""
    t0 = time.perf_counter()
    dev = torch.device("cpu") if device is None else device
    torch.manual_seed(193)

    # 1) Iso-paramètres actifs (< 2 %) sur les 4 modèles × 4 largeurs S ∈ {64, 144, 256, 512}
    iso_table: dict[str, dict[str, object]] = {}
    for s_val in (64, 144, 256, 512):
        ms = build_arena_models(s_width=s_val, mtp_k=4)
        u_act, _ = count_active_and_total_params(ms["UCLM_C193"])
        row: dict[str, object] = {}
        for m_name, mdl in ms.items():
            act_p, tot_p = count_active_and_total_params(mdl)
            sp = 100.0 * abs(act_p - u_act) / float(min(act_p, u_act))
            assert sp < 2.0, f"Écart iso-actifs >= 2 % pour {m_name} à S={s_val} : {sp:.2f}%"
            row[m_name] = {"active": act_p, "total": tot_p, "spread_pct": round(sp, 3)}
        iso_table[f"S{s_val}"] = row

    # 2) Construction des 4 modèles à S=64 (n_enc=2) + vérification Muon2D (y compris DeepSeekMoE!)
    sample_train = (
        TRAIN_CORPUS_PATH.read_bytes()[:65_536]
        if TRAIN_CORPUS_PATH.exists()
        else (b"Dans ce dossier, alpha renvoie vers beta.\n" * 800)
    )
    py5_csr = CompactLODOPitmanYor.from_bytes(sample_train, max_order=5, discount=0.72)
    models = build_arena_models(s_width=64, n_enc_layers=2, py5_memory=py5_csr, mtp_k=4)
    for mdl in models.values():
        mdl.to(dev)
        mdl.eval()

    # Vérification stricte Muon2D : 100 % des experts DeepSeekMoE dans Muon2D, 0 scalaire kappa decay
    muon_audit: dict[str, dict[str, int]] = {}
    for m_name, mdl in models.items():
        _, _, a_groups, m_names, a_names = build_c193_param_groups(mdl, lr=1e-3, weight_decay=0.01)
        assert len(m_names) > 0 and len(a_names) > 0
        assert all(not n.startswith(("emb", "head", "w_num")) and ".ln" not in n for n in m_names)
        no_decay_ids = {
            id(p)
            for grp in a_groups
            if grp["weight_decay"] == 0.0 and isinstance(grp["params"], list)
            for p in grp["params"]
        }
        assert id(mdl.w_num.weight) in no_decay_ids, f"{m_name}: w_num doit avoir weight_decay=0.0"
        if isinstance(mdl, DeepSeekMiniModel):
            expert_w = [
                n
                for n, _ in mdl.named_parameters()
                if ("shared_expert." in n or "routed_experts." in n)
            ]
            assert len(expert_w) == mdl.n_layers * (1 + mdl.n_routed) * 3
            assert all(n in m_names for n in expert_w), (
                "Des poids d'experts DeepSeekMoE ne sont pas routés dans Muon2D !"
            )
            assert all(n in a_names for n, _ in mdl.named_parameters() if ".router." in n)
        if isinstance(mdl, UCLMC193Model):
            for kp in (
                mdl.theta_kappa_read,
                mdl.theta_kappa_ov_delta,
                mdl.log_kappa_conf,
                mdl.log_kappa_out,
                mdl.g_addr,
                mdl.g_trunk_ov,
            ):
                assert kp is not None and id(kp) in no_decay_ids
        muon_audit[m_name] = {"muon_tensors": len(m_names), "adamw_tensors": len(a_names)}

    # 3) Bijection-256, causal_split, Kraft=1, MTP zero-leak, bench_meta=0 & num_feats=0 sur les 4 modèles
    rng = np.random.default_rng(193)
    perm = [int(x) for x in rng.permutation(BYTE_VOCAB_SIZE)]
    inv_perm = [0] * BYTE_VOCAB_SIZE
    for old_b, new_b in enumerate(perm):
        inv_perm[new_b] = old_b
    perm_t = torch.tensor(perm, dtype=torch.long, device=dev)
    inv_t = torch.tensor(inv_perm, dtype=torch.long, device=dev)
    py5_perm = CompactLODOPitmanYor.from_bytes(_permute_bytes(sample_train, perm), max_order=5)

    ctx_raw = b"Dans ce dossier, bakooov renvoie vers demeeek.\n"
    qry_raw = b"Question : vers quoi renvoie bakooov ? "
    seq_all = bytes_to_tensor(ctx_raw + qry_raw, dev)
    ctx_t = bytes_to_tensor(ctx_raw, dev)
    qry_t = bytes_to_tensor(qry_raw, dev)
    ctx_p = bytes_to_tensor(_permute_bytes(ctx_raw, perm), dev)
    qry_p = bytes_to_tensor(_permute_bytes(qry_raw, perm), dev)
    split_k = len(ctx_raw)

    per_model_invariants: dict[str, dict[str, float]] = {}

    def _verify_one_model[StateT](
        m_name: str,
        mdl: _ArenaEvalProto[StateT],
        m_p: _ArenaEvalProto[StateT],
        n_l: int,
    ) -> dict[str, float]:
        m0 = mdl.init_memory(1, dev)
        out_full = mdl.score_bytes(seq_all, m0, n_loops=n_l)
        mk = mdl.ingest_context(seq_all[:, :split_k], m0, n_loops=n_l)
        out_sp = mdl.score_bytes(seq_all[:, split_k:], mk, n_loops=n_l)
        c_err = float((out_full.probs[:, split_k:] - out_sp.probs).abs().max().item())
        k_err = float((out_full.probs.sum(dim=-1) - 1.0).abs().max().item())
        assert c_err < 1e-4, f"{m_name} causal_split={c_err:.2e}"
        assert k_err < 1e-5, f"{m_name} kraft={k_err:.2e}"

        t_cut = 20
        seq_pert = seq_all.clone()
        seq_pert[:, t_cut:] = (seq_pert[:, t_cut:] + 7) % BYTE_VOCAB_SIZE
        o_orig = mdl.forward_with_mtp(seq_all, m0, n_loops=n_l, compute_mtp=True)
        o_pert = mdl.forward_with_mtp(seq_pert, m0, n_loops=n_l, compute_mtp=True)
        mtp_leak = max(
            float((o_orig.step1.logits[:, :t_cut] - o_pert.step1.logits[:, :t_cut]).abs().max()),
            *[
                float((a[:, :t_cut] - b[:, :t_cut]).abs().max())
                for a, b in zip(o_orig.mtp_logits, o_pert.mtp_logits, strict=True)
            ],
        )
        assert mtp_leak == 0.0, f"{m_name} mtp_leak={mtp_leak}"

        zeros_num = torch.zeros((1, int(qry_t.shape[1]), D_NUM), dtype=torch.float32, device=dev)
        b_a = UnifiedByteBatch(qry_t, zeros_num, torch.ones_like(qry_t, dtype=torch.bool), "meta_A")
        b_b = UnifiedByteBatch(qry_t, zeros_num, torch.ones_like(qry_t, dtype=torch.bool), "meta_B")
        o_none = mdl.score_bytes(b_a.byte_tokens, m0, n_loops=n_l, num_feats=None)
        o_zero = mdl.score_bytes(b_b.byte_tokens, m0, n_loops=n_l, num_feats=b_b.num_feats)
        num_zero_err = float((o_none.probs - o_zero.probs).abs().max().item())
        assert num_zero_err == 0.0, f"{m_name} num_zero_err={num_zero_err}"

        ma = mdl.ingest_context(ctx_t, mdl.init_memory(1, dev), n_loops=n_l)
        mb = m_p.ingest_context(ctx_p, m_p.init_memory(1, dev), n_loops=n_l)
        oa = mdl.forward_with_mtp(qry_t, ma, n_loops=n_l, compute_mtp=True)
        ob = m_p.forward_with_mtp(qry_p, mb, n_loops=n_l, compute_mtp=True)
        bij_err = float((oa.step1.probs - ob.step1.probs.index_select(-1, perm_t)).abs().max())
        assert bij_err < 1e-5, f"{m_name} bijection_256={bij_err:.2e}"
        return {
            "causal_split_err": round(c_err, 8),
            "kraft_err": round(k_err, 8),
            "mtp_leak": mtp_leak,
            "num_zero_err": num_zero_err,
            "bijection_256_err": round(bij_err, 8),
        }

    with torch.no_grad():
        for m_name, mdl in models.items():
            if isinstance(mdl, UCLMC193Model):
                mp_u = UCLMC193Model(s_width=64, n_enc_layers=2, py5_memory=py5_perm, mtp_k=4).to(
                    dev
                )
                mp_u.load_state_dict(mdl.state_dict())
                mp_u.emb.weight[:BYTE_VOCAB_SIZE].copy_(mdl.emb.weight[:BYTE_VOCAB_SIZE][inv_t])
                mp_u.head_bias.copy_(mdl.head_bias[inv_t])
                mp_u.eval()
                per_model_invariants[m_name] = _verify_one_model(m_name, mdl, mp_u, n_l=2)
            elif isinstance(mdl, DeepSeekMiniModel):
                mp_d = DeepSeekMiniModel(s_width=64, n_layers=4, n_routed=8, top_k=2, mtp_k=4).to(
                    dev
                )
                mp_d.load_state_dict(mdl.state_dict())
                mp_d.emb.weight[:BYTE_VOCAB_SIZE].copy_(mdl.emb.weight[:BYTE_VOCAB_SIZE][inv_t])
                mp_d.head_bias.copy_(mdl.head_bias[inv_t])
                mp_d.eval()
                per_model_invariants[m_name] = _verify_one_model(m_name, mdl, mp_d, n_l=1)
            elif isinstance(mdl, Qwen4MiniModel):
                mp_q = Qwen4MiniModel(s_width=64, n_layers=4, mtp_k=4).to(dev)
                mp_q.load_state_dict(mdl.state_dict())
                mp_q.emb.weight[:BYTE_VOCAB_SIZE].copy_(mdl.emb.weight[:BYTE_VOCAB_SIZE][inv_t])
                mp_q.head_bias.copy_(mdl.head_bias[inv_t])
                mp_q.eval()
                per_model_invariants[m_name] = _verify_one_model(m_name, mdl, mp_q, n_l=1)
            else:
                mp_g = MSGDNIsoModel(s_width=64, n_layers=4, mtp_k=4).to(dev)
                mp_g.load_state_dict(mdl.state_dict())
                mp_g.emb.weight[:BYTE_VOCAB_SIZE].copy_(mdl.emb.weight[:BYTE_VOCAB_SIZE][inv_t])
                mp_g.head_bias.copy_(mdl.head_bias[inv_t])
                mp_g.eval()
                per_model_invariants[m_name] = _verify_one_model(m_name, mdl, mp_g, n_l=1)

        # 4) Persistance disque `save_memory` / `load_memory` (`weights_only=True`, `#145` pt. 2)
        u_mod = models["UCLM_C193"]
        assert isinstance(u_mod, UCLMC193Model)
        with tempfile.TemporaryDirectory() as tmp_dir:
            mem_p = Path(tmp_dir) / "c193_mem.pt"
            lem1 = b"def helper_a(x): return x * 2 + 1\n"
            lem2 = b"def helper_b(x): return x - 3\n"
            m_mem = u_mod.ingest_context(
                bytes_to_tensor(lem1, dev), u_mod.init_memory(1, dev), n_loops=2, lemma_id="lem_a"
            )
            m_mem = u_mod.ingest_context(
                bytes_to_tensor(lem2, dev), m_mem, n_loops=2, lemma_id="lem_b"
            )
            save_memory(mem_p, m_mem, py5_memory=py5_csr)
            m_rel, py5_rel = load_memory(mem_p, dev)
            assert py5_rel is not None and m_rel.lemma_prefix_bytes() == (lem1 + lem2)

            out_mem_dir = u_mod.score_bytes(qry_t, m_mem, n_loops=2)
            out_mem_rel = u_mod.score_bytes(qry_t, m_rel, n_loops=2)
            out_concat = u_mod.score_bytes(
                bytes_to_tensor(lem1 + lem2 + qry_raw, dev), u_mod.init_memory(1, dev), n_loops=2
            )
            save_reload_exact_err = float(
                (out_mem_dir.probs - out_mem_rel.probs).abs().max().item()
            )
            save_vs_concat_err = float(
                (out_mem_rel.probs - out_concat.probs[:, len(lem1) + len(lem2) :])
                .abs()
                .max()
                .item()
            )
            assert save_reload_exact_err == 0.0, f"save/load exact err={save_reload_exact_err}"
            assert save_vs_concat_err < 1e-5, f"save/load vs concat err={save_vs_concat_err}"

            # Falsification O(1) d'un lemme : log_w = -inf sur lem_a et 0.0 changement sur lem_b
            s_a, e_a = m_rel.lemma_entries[0][2], m_rel.lemma_entries[0][3]
            s_b, e_b = m_rel.lemma_entries[1][2], m_rel.lemma_entries[1][3]
            m_fals = falsify_lemma_in_memory(m_rel, "lem_a")
            assert bool(torch.isneginf(m_fals.log_weights[:, s_a:e_a]).all().item())
            bwt_fals_err = float(
                (m_fals.log_weights[:, s_b:e_b] - m_rel.log_weights[:, s_b:e_b]).abs().max().item()
            )
            assert bwt_fals_err == 0.0 and len(m_fals.lemma_entries) == 1

        # 5) BWT non-interférence & discrimination `u0 vs e0` aux échelles `S ∈ {64, 256, 512}` (`#145` pt. 3)
        ep_probe = generate_lang_memory_episodes(
            "train", n_episodes=1, n_facts=8, base_seed=1930, forbidden_train_lower=b""
        )[0]
        u_end_raw = ep_probe.candidates[ep_probe.untouched_target_idx][:-2]
        u_pos = ep_probe.base_passage.index(u_end_raw)
        b_t = bytes_to_tensor(ep_probe.base_passage, dev)
        r_t = bytes_to_tensor(ep_probe.revision_passage, dev)
        qu_t = bytes_to_tensor(ep_probe.untouched_query_prefix, dev)
        qe_t = bytes_to_tensor(ep_probe.query_2hop_prefix, dev)

        bwt_scale_report: dict[str, dict[str, float]] = {}
        for s_sc in (64, 256, 512):
            m_sc = UCLMC193Model(
                s_width=s_sc,
                n_enc_layers=None,
                py5_memory=None,
                use_living_mem=True,
                use_py5=False,
            ).to(dev)
            m_sc.eval()
            k_rd = m_sc._kappa_read()
            k_ov = m_sc._kappa_ov()
            lz_ov = log_z_vmf(s_sc, k_ov, m_sc.gl_nodes, m_sc.gl_weights)
            q_mat, _ = torch.linalg.qr(torch.randn(s_sc, 4, device=dev))
            k_old = q_mat[:, :2].T.unsqueeze(0)
            k_rev = q_mat[:, 0:1].T.unsqueeze(0)
            lbf_o = k_ov * torch.einsum("bms,bns->bmn", k_rev, k_old).pow(2) - lz_ov
            r_ex_o = -torch.expm1(-F.relu(lbf_o))
            w_after = torch.exp(torch.log1p(-0.9999 * r_ex_o[0, 0]))
            rev_w = float(w_after[0].item())
            orth_err = abs(1.0 - float(w_after[1].item()))
            assert rev_w < 1e-3 and orth_err == 0.0, (
                f"B7 échoué S={s_sc} : rev_w={rev_w:.2e}, orth_err={orth_err:.2e}"
            )

            m1_sc = m_sc.ingest_context(b_t, m_sc.init_memory(1, dev), n_loops=1)
            n_base = int(m1_sc.log_weights.shape[1])
            lw_bef = m1_sc.log_weights[0, :n_base].clone()
            m2_sc = m_sc.ingest_context(r_t, m1_sc, n_loops=1)
            ret_vec = torch.exp(m2_sc.log_weights[0, :n_base] - lw_bef)
            u_ret = float(ret_vec[u_pos - 1 : u_pos - 1 + len(u_end_raw)].mean().item())
            assert u_ret >= 0.99, f"Rétention u_end < 0.99 à S={s_sc} : {u_ret:.4f}"

            # Lecture vivante dès l'init + discrimination `q(untouched_query_prefix)` u0 vs e0
            _, addr_qu, _, _, _, _, _, _ = m_sc._encode_sequence(qu_t, m2_sc, update_tails=False)
            _, addr_qe, _, _, _, _, _, _ = m_sc._encode_sequence(qe_t, m2_sc, update_tails=False)
            assert m_sc.w_q1 is not None and m_sc.w_q2 is not None
            q1_u = F.normalize(m_sc.w_q1(addr_qu).float(), dim=-1, eps=_EPS)
            q2_u = F.normalize(m_sc.w_q2(addr_qu).float(), dim=-1, eps=_EPS)
            q1_e = F.normalize(m_sc.w_q1(addr_qe).float(), dim=-1, eps=_EPS)
            q_dist_u0_e0 = float((q1_u[0, -1] - q1_e[0, -1]).norm().item())
            sim_q = torch.einsum("bts,bns->btn", q1_u, m2_sc.keys_1) * torch.einsum(
                "bts,bns->btn", q2_u, m2_sc.keys_2
            )
            lz_rd = log_z_vmf(s_sc, k_rd, m_sc.gl_nodes, m_sc.gl_weights)
            max_rd_lbf = float((k_rd * sim_q - lz_rd).max().item())
            assert max_rd_lbf > 0.0 and q_dist_u0_e0 > 0.2, (
                f"Lecture morte ou requête myope S={s_sc}: max_lbf={max_rd_lbf:.2f}, dist={q_dist_u0_e0:.3f}"
            )
            bwt_scale_report[f"S{s_sc}"] = {
                "kappa_read": round(float(k_rd.item()), 2),
                "kappa_ov": round(float(k_ov.item()), 2),
                "u_end_retention": round(u_ret, 5),
                "orth_bwt_err": orth_err,
                "max_read_log_bf": round(max_rd_lbf, 2),
                "q_dist_u0_e0": round(q_dist_u0_e0, 4),
            }

    # 6) `torch._dynamo.explain` (`graph_count=1, breaks=0`) + `bf16` backward (`0 NaN`) sur les 4 modèles
    tr_low_s = sample_train.decode("utf-8", errors="ignore").lower().encode("utf-8")
    ep_sampler_n0 = _ArenaDynamicEpisodeSampler(
        _DynamicTrainEpisodeSampler(tr_low_s, base_seed=193, n_facts_b=8, n_facts_d=6)
    )
    ep_batch_n0 = ep_sampler_n0.build_step_batch(0, b_ep=2, d_ep=4, py5_csr=py5_csr)
    xb_n0 = torch.randint(0, BYTE_VOCAB_SIZE, (4, 64), dtype=torch.long, device=dev)
    p_lodo_n0, m_lodo_n0 = py5_csr.predict_batch_readonly(
        xb_n0, tuple(b"" for _ in range(4)), lodo_subtract=True
    )

    dynamo_report: dict[str, dict[str, tuple[int, int]]] = {}
    bf16_report: dict[str, dict[str, float]] = {}
    for m_name, mdl in models.items():
        mdl.train()
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=True):
            # Parité bf16 du flux résiduel dès le plongement sur les 4 modèles (`#148` pt. 1)
            if isinstance(mdl, UCLMC193Model):
                h_emb_chk, _, _ = mdl._embed_with_engram(xb_n0, None, None, None, None)
            else:
                h_emb_chk = mdl._embed_input(xb_n0, None)
            assert h_emb_chk.dtype == torch.bfloat16, (
                f"{m_name}: flux résiduel en {h_emb_chk.dtype} au lieu de bf16 sous autocast !"
            )
            if isinstance(mdl, UCLMC193Model):
                ex_p = dynamo.explain(mdl._forward_prose_train)(xb_n0, p_lodo_n0, m_lodo_n0, 2)
                ex_e = dynamo.explain(mdl._forward_ep_train)(
                    ep_batch_n0.seq_all,
                    ep_batch_n0.p_all,
                    ep_batch_n0.m_all,
                    ep_batch_n0.pos_all,
                    2,
                )
                ex_c = dynamo.explain(mdl._forward_ep_multisession_train)(
                    ep_batch_n0.ctx_seq,
                    ep_batch_n0.ctx_valid,
                    ep_batch_n0.ctx_p,
                    ep_batch_n0.ctx_m,
                    ep_batch_n0.qa_seq,
                    ep_batch_n0.qa_valid,
                    ep_batch_n0.qa_p,
                    ep_batch_n0.qa_m,
                    ep_batch_n0.qa_pos,
                    2,
                )
                assert ex_c.graph_count == 1 and ex_c.graph_break_count == 0, (
                    f"{m_name} ep_cold dynamo breaks={ex_c.graph_break_count}"
                )
                dyn_extra: dict[str, tuple[int, int]] = {
                    "ep_cold": (ex_c.graph_count, ex_c.graph_break_count)
                }
            else:
                ex_p = dynamo.explain(mdl._forward_prose_train)(xb_n0)
                ex_e = dynamo.explain(mdl._forward_ep_train)(
                    ep_batch_n0.seq_all, ep_batch_n0.pos_all
                )
                dyn_extra = {}
        assert ex_p.graph_count == 1 and ex_p.graph_break_count == 0, (
            f"{m_name} prose dynamo breaks={ex_p.graph_break_count}"
        )
        assert ex_e.graph_count == 1 and ex_e.graph_break_count == 0, (
            f"{m_name} ep dynamo breaks={ex_e.graph_break_count}"
        )
        dynamo_report[m_name] = {
            "prose": (ex_p.graph_count, ex_p.graph_break_count),
            "ep": (ex_e.graph_count, ex_e.graph_break_count),
            **dyn_extra,
        }

        # Vrai backward bf16 + step Muon2D/AdamW + test gradient w_num non nul
        muon_p, adam_p, adam_g, _, _ = build_c193_param_groups(mdl, lr=1e-3, weight_decay=0.01)
        opt_m = Muon2D(muon_p, lr=1e-2, momentum=0.95, weight_decay=0.01)
        opt_a = torch.optim.AdamW(adam_g)
        opt_m.zero_grad(set_to_none=True)
        opt_a.zero_grad(set_to_none=True)
        num_probe = torch.randn((4, 64, D_NUM), dtype=torch.float32, device=dev) * 0.5
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=True):
            if isinstance(mdl, UCLMC193Model):
                lg, mtp = mdl._forward_prose_train(
                    xb_n0, p_lodo_n0, m_lodo_n0, 2, num_feats=num_probe
                )
                l_p, _ = compute_mtp_loss_tensors(lg, mtp, xb_n0)
                loads_out: Tensor | None = None
            elif isinstance(mdl, DeepSeekMiniModel):
                lg, mtp, loads_out = mdl._forward_prose_train(xb_n0, num_feats=num_probe)
                l_p, _ = compute_mtp_loss_tensors(lg, mtp, xb_n0)
            else:
                lg, mtp = mdl._forward_prose_train(xb_n0, num_feats=num_probe)
                l_p, _ = compute_mtp_loss_tensors(lg, mtp, xb_n0)
                loads_out = None
            l_e = _compute_arena_episode_loss(
                mdl, ep_batch_n0, n_loops=(2 if isinstance(mdl, UCLMC193Model) else 1), device=dev
            )
            loss_tot = l_p + 0.25 * l_e
        assert bool(torch.isfinite(loss_tot).all().item())
        torch.autograd.backward(loss_tot)

        sq_g = 0.0
        n_g = 0
        for p_n, p in mdl.named_parameters():
            if p.requires_grad and p.grad is not None:
                assert bool(torch.isfinite(p.grad).all().item()), f"{m_name} NaN grad dans {p_n}"
                sq_g += float(p.grad.float().pow(2).sum().item())
                n_g += 1
        assert mdl.w_num.weight.grad is not None and float(mdl.w_num.weight.grad.abs().sum()) > 0.0
        gnorm = math.sqrt(sq_g)
        assert 0.0 < gnorm < 100.0, f"{m_name} coldstart_grad_norm={gnorm:.2f}"
        torch.nn.utils.clip_grad_norm_(adam_p, 1.0)
        torch.nn.utils.clip_grad_norm_(muon_p, 1.0)
        opt_m.step()
        opt_a.step()
        if isinstance(mdl, DeepSeekMiniModel) and loads_out is not None:
            mdl.update_moe_biases(loads_out)
        for p_n, p in mdl.named_parameters():
            assert bool(torch.isfinite(p).all().item()), f"{m_name} NaN weight dans {p_n}"
        bf16_report[m_name] = {
            "loss_tot": round(float(loss_tot.item()), 4),
            "grad_norm": round(gnorm, 4),
            "params_with_grad": float(n_g),
        }
        mdl.eval()

    # 6b) Vérification du hook `--use-fla` (parité si CUDA+fla+d_k>=16, sinon fallback exact CPU)
    uclm_probe = models["UCLM_C193"]
    assert isinstance(uclm_probe, UCLMC193Model)
    fla_prev = is_fla_enabled()
    try:
        set_fla_enabled(False)
        with torch.no_grad():
            lg_base, _ = uclm_probe._forward_prose_train(xb_n0, p_lodo_n0, m_lodo_n0, 2)
        fla_requested_active = set_fla_enabled(True)
        with torch.no_grad():
            lg_fla, _ = uclm_probe._forward_prose_train(xb_n0, p_lodo_n0, m_lodo_n0, 2)
        fla_parity_err = float((lg_base - lg_fla).abs().max().item())
        assert fla_parity_err < (1e-2 if (fla_requested_active and dev.type == "cuda") else 1e-6), (
            f"Écart parité fla vs PyTorch : {fla_parity_err}"
        )
    finally:
        set_fla_enabled(fla_prev)

    # 7) Vérificateurs exécutables réels (`Python`, `SymPy`, `ARC`) & Bibliothèque MDL octets bruts
    py_ver = PythonSandboxVerifier(timeout_s=1.5)
    v_ok = py_ver.verify("t1", b"assert add2(3) == 5\n", b"def add2(x): return x + 2\n")
    v_to = py_ver.verify("t2", b"while True: pass\n", b"")
    v_sec = py_ver.verify("t3", b"import socket\n", b"")
    assert v_ok.passed and (not v_to.passed) and (not v_sec.passed)

    sym_ver = SymPyMathVerifier()
    assert sym_ver.verify("gold=\\frac{3}{2}", b"1.5", b"").passed
    assert sym_ver.verify("gold=x**2 - 1", b"(x - 1)*(x + 1)", b"").passed
    assert not sym_ver.verify("gold=42", b"41", b"").passed

    arc_ver = ARCGridVerifier()
    assert arc_ver.verify("[[1, 2], [3, 4]]", b"12\n34\n", b"").passed
    assert not arc_ver.verify("[[1, 2], [3, 4]]", b"12\n30\n", b"").passed

    u_mdl_test = models["UCLM_C193"]
    assert isinstance(u_mdl_test, UCLMC193Model)
    mdl_lib = UnifiedMDLLemmaLibrary(u_mdl_test, dev, n_loops=2)
    admitted_taut, _ = mdl_lib.try_admit("taut", b"def f(x): return x\n", [b"print(1)\n"])
    admitted_one, delta_one = mdl_lib.try_admit(
        "noise1",
        b"def unused_random_helper_xyz(a, b): return (a * 17) ^ (b + 99)\n",
        [b"res = 1 + 2\n"],
    )
    assert not admitted_taut, "Tautologie admise à tort par MDL !"
    assert not admitted_one, f"Bruit 1-usage admis à tort par MDL (delta={delta_one:.2f}) !"

    # 8) Vérification LODO strict sur fenêtre à cheval `starts < cov < starts + seq_len` (`#148` pt. 2)
    cov_test = 16_384
    py5_cov = CompactLODOPitmanYor.from_bytes(sample_train[:cov_test], max_order=5, discount=0.72)
    bpy5_chk = BoundedLODOPitmanYor(py5=py5_cov, covered_bytes=(cov_test,))
    st_strad = cov_test - 20
    win_strad = np.frombuffer(sample_train[st_strad : st_strad + 64], dtype=np.uint8).reshape(1, 64)
    p_strad, _ = bpy5_chk.predict_prose_batch_np(win_strad, (0,), (st_strad,))
    p_pre_ref, _ = py5_cov.predict_batch_np(win_strad[:, :20], (b"",), lodo_subtract=True)
    tail_ref = bytes(win_strad[0, 15:20].tolist())
    p_suf_ref, _ = py5_cov.predict_batch_np(win_strad[:, 20:], (tail_ref,), lodo_subtract=False)
    lodo_straddle_err = max(
        float(np.abs(p_strad[0, :20] - p_pre_ref[0]).max()),
        float(np.abs(p_strad[0, 20:] - p_suf_ref[0]).max()),
    )
    assert lodo_straddle_err == 0.0, f"Fuite LODO straddle : {lodo_straddle_err}"

    # 9) Contrats `C194` : formes statiques, parité multi-sessions froide et gradient `M_t` en `bf16`
    ctx_shapes: set[tuple[int, ...]] = set()
    qa_shapes: set[tuple[int, ...]] = set()
    all_shapes: set[tuple[int, ...]] = set()
    ctx_lens_seen: set[int] = set()
    for st_ep in range(20):
        eb = ep_sampler_n0.build_step_batch(st_ep, b_ep=2, d_ep=4, py5_csr=None)
        ctx_shapes.add(tuple(eb.ctx_seq.shape))
        qa_shapes.add(tuple(eb.qa_seq.shape))
        all_shapes.add(tuple(eb.seq_all.shape))
        assert int(eb.ctx_valid.sum(dim=1).max().item()) <= ep_sampler_n0.t_ctx_fixed
        assert float(eb.mask_all.sum(dim=1).min().item()) >= 1.0
        for row_len in eb.ctx_valid[:4].sum(dim=1).tolist():
            ctx_lens_seen.add(int(row_len))
    assert len(ctx_shapes) == 1 and len(qa_shapes) == 1 and len(all_shapes) == 1, (
        f"Formes épisodiques instables sur 20 pas : {ctx_shapes} / {qa_shapes} / {all_shapes}"
    )
    assert len(ctx_lens_seen) >= 4, f"Longueurs distracteurs non variables : {ctx_lens_seen}"
    te_chk = generate_lang_memory_episodes(
        "test_hidden", n_episodes=8, n_facts=8, base_seed=193, forbidden_train_lower=tr_low_s
    )
    te_pseudo: set[str] = set()
    for ep_te in te_chk:
        for c_b in ep_te.candidates:
            te_pseudo.add(c_b.decode("utf-8", errors="ignore").strip(".\n").lower())
    for st_chk in range(10):
        rng_chk = np.random.default_rng(ep_sampler_n0._base_seed * 1_000_003 + st_chk * 7919 + 17)
        dist_raw = ep_sampler_n0._sample_neutral_distractors(rng_chk, 3, b"", 300).decode(
            "utf-8", errors="ignore"
        )
        for tok in dist_raw.replace(".", " ").replace(":", " ").replace(",", " ").lower().split():
            assert tok not in te_pseudo, f"Collision pseudomots distracteur/test : {tok}"

    # 9b) Parité algébrique exacte multi-sessions froide (batch droit-paddé vs séquentiel non paddé)
    u_mdl_test.eval()
    raw_c0 = b"Dans ce dossier, alfa relie beta.\nNote: beta implique gamma.\n"
    raw_c1 = b"Observation: delta code epsil.\nArchive: epsil pointe vers zeta.\n"
    raw_q0 = b"Question: lien de alfa ? beta.\n"
    raw_q1 = b"Question: code de delta ? epsil.\n"
    t_c_chk, t_q_chk, a_chk = 72, 40, 8
    c_seq_p = torch.full((2, t_c_chk), 32, dtype=torch.long, device=dev)
    c_val_p = torch.zeros((2, t_c_chk), dtype=torch.bool, device=dev)
    q_seq_p = torch.full((2, t_q_chk), 32, dtype=torch.long, device=dev)
    q_val_p = torch.zeros((2, t_q_chk), dtype=torch.bool, device=dev)
    q_pos_p = torch.zeros((2, a_chk), dtype=torch.long, device=dev)
    for r_i, (rc, rq) in enumerate(((raw_c0, raw_q0), (raw_c1, raw_q1))):
        c_seq_p[r_i, : len(rc)] = bytes_to_tensor(rc, dev)[0]
        c_val_p[r_i, : len(rc)] = True
        q_seq_p[r_i, : len(rq)] = bytes_to_tensor(rq, dev)[0]
        q_val_p[r_i, : len(rq)] = True
        st_a = len(rq) - a_chk
        q_pos_p[r_i] = torch.arange(st_a, st_a + a_chk, dtype=torch.long, device=dev)

    with torch.no_grad():
        c_p_p, c_m_p = py5_csr.predict_batch_readonly(c_seq_p, (b"", b""), lodo_subtract=False)
        q_p_p, q_m_p = py5_csr.predict_batch_readonly(q_seq_p, (b"", b""), lodo_subtract=False)
        lg_batch_cold, _ = u_mdl_test._forward_ep_multisession_train(
            c_seq_p, c_val_p, c_p_p, c_m_p, q_seq_p, q_val_p, q_p_p, q_m_p, q_pos_p, n_loops=2
        )
        cold_ms_parity_err = 0.0
        lw_pad_parity_err = 0.0
        bos_pad = torch.full((2, 1), BOS_BYTE, dtype=torch.long, device=dev)
        prev_pad = torch.cat([bos_pad, c_seq_p[:, :-1]], dim=1)
        h_pad, sr_pad, _ = u_mdl_test._embed_with_engram(prev_pad, None, None, c_p_p, c_m_p)
        for lay in u_mdl_test.enc_layers:
            assert isinstance(lay, MSSHKDALayer)
            h_pad, _ = _run_msshkda_layer_causal(lay, h_pad, state=None)
        ha_pad = u_mdl_test._build_address_state(h_pad, sr_pad)
        _, _, _, lw_pad_final, _ = u_mdl_test._causal_memory_update_vectorized(
            h_pad, ha_pad, prev_pad, None, collect_snapshots=False, slot_mask=c_val_p[:, 1:]
        )
        for r_i, (rc, rq) in enumerate(((raw_c0, raw_q0), (raw_c1, raw_q1))):
            m_ing = u_mdl_test.ingest_context(
                bytes_to_tensor(rc, dev), u_mdl_test.init_memory(1, dev), n_loops=2
            )
            lw_diff = float(
                (lw_pad_final[r_i, : len(rc) - 1] - m_ing.log_weights[0]).abs().max().item()
            )
            lw_pad_parity_err = max(lw_pad_parity_err, lw_diff)
            assert bool(torch.isneginf(lw_pad_final[r_i, len(rc) - 1 :]).all().item()), (
                "Slot de padding non masqué à -inf !"
            )
            m_cold = reset_session_states(m_ing)
            out_seq = u_mdl_test.score_bytes(bytes_to_tensor(rq, dev), m_cold, n_loops=2)
            lg_seq_ans = out_seq.logits[0, len(rq) - a_chk : len(rq)]
            cold_ms_parity_err = max(
                cold_ms_parity_err, float((lg_batch_cold[r_i] - lg_seq_ans).abs().max().item())
            )
    assert cold_ms_parity_err < 1e-4, f"Dérive multi-sessions froide : {cold_ms_parity_err}"
    assert lw_pad_parity_err < 1e-5, f"Dérive padding sur log_weights : {lw_pad_parity_err}"

    # 9c) Flux gradient bf16 non nul et fini à travers les portes M_t en multi-sessions froid (`0 .detach()`)
    u_mdl_test.train()
    u_mdl_test.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=True):
        l_cold = _compute_arena_episode_loss(
            u_mdl_test,
            ep_batch_n0,
            n_loops=2,
            device=dev,
            use_multisession=True,
        )
    assert bool(torch.isfinite(l_cold).all().item())
    torch.autograd.backward(l_cold)
    cold_mt_grads: dict[str, float] = {}
    assert (
        u_mdl_test.w_k1 is not None and u_mdl_test.w_k2 is not None and u_mdl_test.w_v is not None
    )
    assert u_mdl_test.w_q1 is not None and u_mdl_test.w_q2 is not None
    assert u_mdl_test.write_gate is not None and u_mdl_test.overwrite_gate is not None
    assert u_mdl_test.theta_kappa_read is not None and u_mdl_test.theta_kappa_ov_delta is not None
    gate_checks: tuple[tuple[str, Tensor], ...] = (
        ("w_k1", u_mdl_test.w_k1.weight),
        ("w_k2", u_mdl_test.w_k2.weight),
        ("w_v", u_mdl_test.w_v.weight),
        ("w_q1", u_mdl_test.w_q1.weight),
        ("w_q2", u_mdl_test.w_q2.weight),
        ("write_gate", u_mdl_test.write_gate.weight),
        ("overwrite_gate", u_mdl_test.overwrite_gate.weight),
        ("theta_kappa_read", u_mdl_test.theta_kappa_read),
        ("theta_kappa_ov_delta", u_mdl_test.theta_kappa_ov_delta),
        ("g_trunk_ov", u_mdl_test.g_trunk_ov),
    )
    for g_name, g_param in gate_checks:
        assert g_param.grad is not None, f"Gradient absent sur {g_name} en multi-sessions !"
        assert bool(torch.isfinite(g_param.grad).all().item()), f"Gradient NaN/Inf sur {g_name} !"
        g_abs = float(g_param.grad.float().abs().sum().item())
        assert g_abs > 0.0, f"Gradient nul sur {g_name} en multi-sessions (`M_t` détachée ?)"
        cold_mt_grads[g_name] = round(g_abs, 6)
    u_mdl_test.zero_grad(set_to_none=True)
    u_mdl_test.eval()

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "iso_active_table_lt_2pct": iso_table,
        "muon_audit": muon_audit,
        "per_model_invariants": per_model_invariants,
        "save_load_exact_err": save_reload_exact_err,
        "save_load_vs_concat_err": round(save_vs_concat_err, 8),
        "falsify_lemma_bwt_err": bwt_fals_err,
        "bwt_scale_report": bwt_scale_report,
        "dynamo_explain_4models": dynamo_report,
        "bf16_backward_4models": bf16_report,
        "lodo_straddle_err": lodo_straddle_err,
        "c194_multisession_n0": {
            "static_shapes": True,
            "unique_ctx_lengths": len(ctx_lens_seen),
            "cold_ms_parity_err": round(cold_ms_parity_err, 8),
            "lw_pad_parity_err": round(lw_pad_parity_err, 8),
            "cold_mt_grad_l1": cold_mt_grads,
        },
        "verifiers_and_mdl_ok": True,
    }


def run_c193_smoke_cpu(seed: int = 193) -> dict[str, object]:
    """Smoke CPU complet réel : les 4 modèles à `S=64`, entraînement + persistance + benchmarks réels."""
    t0 = time.perf_counter()
    dev = torch.device("cpu")
    sampler = MultiDomainShardSampler(max_bytes_per_shard=262_144)
    bounded_py5 = BoundedLODOPitmanYor.fit_bounded(sampler, max_bytes=131_072, max_order=5)

    va_full = VALID_CORPUS_PATH.read_bytes()
    va_win = _load_windows_from_bytes(va_full[:VAL_BYTE_CUTOFF], n_max=4)
    te_win = _load_windows_from_bytes(va_full[VAL_BYTE_CUTOFF:], n_max=4)
    en_win = (
        _load_windows_from_bytes(WIKITEXT_TEST_PATH.read_bytes(), n_max=4)
        if WIKITEXT_TEST_PATH.exists()
        else None
    )

    tr_sample_raw, _ = sampler.extract_bounded_prefix_bytes(131_072)
    tr_low = tr_sample_raw.decode("utf-8", errors="ignore").lower().encode("utf-8")
    ep_sampler = _ArenaDynamicEpisodeSampler(
        _DynamicTrainEpisodeSampler(tr_low, base_seed=seed, n_facts_b=6, n_facts_d=6)
    )
    eps_b_te = generate_lang_memory_episodes(
        "test_hidden", n_episodes=2, n_facts=6, base_seed=seed, forbidden_train_lower=tr_low
    )
    eps_d_te = generate_lang_p6_episodes(
        "test_hidden", n_episodes=4, n_facts=6, base_seed=seed, forbidden_train_lower=tr_low
    )

    models = build_arena_models(s_width=64, n_enc_layers=2, py5_memory=bounded_py5.py5, mtp_k=4)
    smoke_out: dict[str, object] = {}
    for m_name, mdl in models.items():
        mdl.to(dev)
        mdl.eval()
        n_l = 2 if isinstance(mdl, UCLMC193Model) else 1
        bpc_before = _eval_suite_a_arena(mdl, va_win, n_loops=n_l, device=dev)["bpc"]
        tr_stats = train_arena_model(
            m_name,
            mdl,
            sampler,
            bounded_py5 if isinstance(mdl, UCLMC193Model) else None,
            ep_sampler,
            steps=6,
            batch_size=4,
            seq_len=128,
            lr_muon=0.015,
            lr_adam=3e-3,
            ep_weight=0.25,
            use_bf16=False,
            use_compile=False,
            fixed_loops=None,
            seed=seed,
            device=dev,
        )
        bpc_after = _eval_suite_a_arena(mdl, va_win, n_loops=n_l, device=dev)["bpc"]
        assert bpc_after < bpc_before, (
            f"{m_name} val_bpc n'a pas baissé : {bpc_before} -> {bpc_after}"
        )
        ev = evaluate_arena_model(
            m_name,
            mdl,
            fr_test_win=te_win,
            en_test_win=en_win,
            eps_b_test=eps_b_te,
            eps_d_test=eps_d_te,
            eval_bench_limit=2,
            device=dev,
        )
        smoke_out[m_name] = {
            "val_bpc_before": round(bpc_before, 4),
            "val_bpc_after": round(bpc_after, 4),
            "train": tr_stats,
            "eval": ev,
        }

    # Test de parité de contexte L_MDL sur 2 tâches réelles `humanevalplus`
    he_pairs = _load_reference_pairs("humanevalplus", limit=2)
    mdl_parity = (
        evaluate_with_mdl_context_parity(
            models,
            b"# Helper: sort and compare adjacent floats\n",
            he_pairs,
            device=dev,
        )
        if he_pairs
        else {}
    )

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "data_source": sampler.spec.data_source,
        "shards": dict(zip(sampler.spec.shard_names, sampler.spec.shard_sizes, strict=True)),
        "models": smoke_out,
        "mdl_context_parity_probe": mdl_parity,
    }


def run_c193_arena_experiment(args: argparse.Namespace) -> dict[str, object]:
    """Exécute la campagne complète `C193` (4 architectures frontières en octets UTF-8 bruts)."""
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_bf16 = (args.dtype == "bf16") and (
        (dev.type == "cuda" and torch.cuda.is_bf16_supported()) or dev.type == "cpu"
    )
    fla_active = set_fla_enabled(bool(getattr(args, "use_fla", False)))
    fla_status = (
        "ON (CUDA d_k>=16)"
        if (fla_active and dev.type == "cuda")
        else (
            "fallback PyTorch (fla absent)"
            if (getattr(args, "use_fla", False) and not is_fla_available())
            else ("fallback PyTorch (CPU)" if fla_active else "OFF")
        )
    )
    print(
        f"=== C193 Frontier Arena | device={dev} | dtype={'bf16' if use_bf16 else 'fp32'} | "
        f"fla={fla_status} | S={args.s_width} | steps={args.steps} | B={args.batch_size} | T={args.seq_len} ===",
        flush=True,
    )

    n0 = verify_c193_n0_invariants(device=torch.device("cpu"))
    print(f"  N0 PASS ({n0['elapsed_s']}s)", flush=True)

    sampler = MultiDomainShardSampler(
        data_dir=args.data_dir,
        max_bytes_per_shard=args.max_shard_bytes,
    )
    print(
        f"  Source train : {sampler.spec.data_source} | shards="
        f"{ {k: round(v / 1e6, 2) for k, v in zip(sampler.spec.shard_names, sampler.spec.shard_sizes, strict=True)} } Mo",
        flush=True,
    )

    bounded_py5 = BoundedLODOPitmanYor.fit_bounded(
        sampler,
        max_bytes=args.py5_max_bytes,
        max_order=5,
        discount=0.72,
        cache_path=args.py5_cache,
    )
    print(
        f"  BoundedLODOPitmanYor prêt : {bounded_py5.py5.ram_bytes / 1e6:.2f} Mo RAM "
        f"({bounded_py5.py5.build_sec:.2f}s, covered={sum(bounded_py5.covered_bytes) / 1e6:.2f} Mo)",
        flush=True,
    )

    va_full = VALID_CORPUS_PATH.read_bytes()
    te_win = _load_windows_from_bytes(va_full[VAL_BYTE_CUTOFF:], n_max=args.eval_windows)
    en_win = (
        _load_windows_from_bytes(WIKITEXT_TEST_PATH.read_bytes(), n_max=args.eval_windows)
        if WIKITEXT_TEST_PATH.exists()
        else None
    )

    tr_sub_raw, _ = sampler.extract_bounded_prefix_bytes(min(args.py5_max_bytes, 64_000_000))
    tr_low = tr_sub_raw.decode("utf-8", errors="ignore").lower().encode("utf-8")
    ep_sampler = _ArenaDynamicEpisodeSampler(
        _DynamicTrainEpisodeSampler(tr_low, base_seed=args.seed, n_facts_b=8, n_facts_d=6)
    )
    eps_b_te = generate_lang_memory_episodes(
        "test_hidden",
        n_episodes=args.eval_episodes,
        n_facts=8,
        base_seed=args.seed,
        forbidden_train_lower=tr_low,
    )
    eps_d_te = generate_lang_p6_episodes(
        "test_hidden",
        n_episodes=args.eval_episodes,
        n_facts=6,
        base_seed=args.seed,
        forbidden_train_lower=tr_low,
    )

    only_list = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    models = build_arena_models(
        s_width=args.s_width,
        n_enc_layers=args.n_layers,
        py5_memory=bounded_py5.py5,
        mtp_k=args.mtp_k,
        only_models=only_list,
    )

    results_models: dict[str, object] = {}
    for m_name, mdl in models.items():
        ckpt_p = (
            args.ckpt_dir / f"c193_{m_name}_S{args.s_width}.pt"
            if args.ckpt_dir is not None
            else None
        )
        tr_stats = train_arena_model(
            m_name,
            mdl,
            sampler,
            bounded_py5 if isinstance(mdl, UCLMC193Model) else None,
            ep_sampler,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            lr_muon=args.lr_muon,
            lr_adam=args.lr_adam,
            ep_weight=args.ep_weight,
            use_bf16=use_bf16,
            use_compile=args.compile,
            fixed_loops=args.fixed_loops,
            seed=args.seed,
            device=dev,
            save_ckpt=ckpt_p,
            resume_ckpt=ckpt_p if args.resume else None,
            save_every=args.save_every,
            ep_batch_size=args.ep_batch_size,
            ep_every=args.ep_every,
        )
        ev_stats = evaluate_arena_model(
            m_name,
            mdl,
            fr_test_win=te_win,
            en_test_win=en_win,
            eps_b_test=eps_b_te,
            eps_d_test=eps_d_te,
            eval_bench_limit=args.eval_bench_limit,
            device=dev,
        )
        model_entry: dict[str, object] = {"train": tr_stats, "eval": ev_stats}
        if args.ckpt_dir is not None and ckpt_p is not None:
            artifacts: dict[str, str] = {"ckpt_path": str(ckpt_p)}
            if isinstance(mdl, UCLMC193Model):
                mem_ckpt_p = args.ckpt_dir / f"c193_{m_name}_S{args.s_width}_mem.pt"
                mdl.eval()
                with torch.no_grad():
                    seed_bytes = tr_sub_raw[: min(512, len(tr_sub_raw))] or b"Memoire initiale.\n"
                    m_save = mdl.ingest_context(
                        bytes_to_tensor(seed_bytes, dev), mdl.init_memory(1, dev), n_loops=4
                    )
                save_memory(mem_ckpt_p, m_save, py5_memory=bounded_py5.py5)
                load_memory(mem_ckpt_p, dev)
                artifacts["memory_path"] = str(mem_ckpt_p)
            model_entry["artifacts"] = artifacts
        results_models[m_name] = model_entry

    payload: dict[str, object] = {
        "experiment_id": "C193_FRONTIER_ARENA",
        "device": str(dev),
        "dtype": "bf16" if use_bf16 else "fp32",
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "data_source": sampler.spec.data_source,
        "shards_bytes": dict(zip(sampler.spec.shard_names, sampler.spec.shard_sizes, strict=True)),
        "py5_ram_mb": round(bounded_py5.py5.ram_bytes / 1e6, 2),
        "n0_invariants": n0,
        "models": results_models,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\nRésultats C193 enregistrés dans {args.out} ({payload['total_elapsed_s']}s)", flush=True
    )
    return payload


def main() -> None:
    """Point d'entrée CLI pour `N0`, `--dry-run`, `--smoke-cpu` et l'arène GPU `C193`."""
    parser = argparse.ArgumentParser(
        description="C193 — Arène frontière octets UTF-8 bruts (UCLM vs DeepSeekMini vs Qwen4Mini vs MSGDN)"
    )
    parser.add_argument("--n0-only", action="store_true", help="Vérifie uniquement `N0` bloquant")
    parser.add_argument(
        "--dry-run", action="store_true", help="Estime iso-actifs, VRAM et durée GPU"
    )
    parser.add_argument("--smoke-cpu", action="store_true", help="Smoke CPU réel sur les 4 modèles")
    parser.add_argument("--s-width", type=int, default=256, help="Largeur S (défaut: 256)")
    parser.add_argument(
        "--n-layers", type=int, default=None, help="Couches encodeur (défaut: auto)"
    )
    parser.add_argument("--steps", type=int, default=4000, help="Nombre de pas (défaut: 4000)")
    parser.add_argument("--batch-size", type=int, default=16, help="Taille de lot (défaut: 16)")
    parser.add_argument("--seq-len", type=int, default=256, help="Longueur fenêtre (défaut: 256)")
    parser.add_argument("--mtp-k", type=int, default=4, help="Horizons MTP (défaut: 4)")
    parser.add_argument("--lr-muon", type=float, default=0.015, help="LR Muon2D (défaut: 0.015)")
    parser.add_argument("--lr-adam", type=float, default=2e-3, help="LR AdamW (défaut: 2e-3)")
    parser.add_argument("--ep-weight", type=float, default=0.25, help="Poids épisodique B/D")
    parser.add_argument(
        "--ep-batch-size", type=int, default=2, help="Épisodes B par pas (+ quatuor P6)"
    )
    parser.add_argument("--ep-every", type=int, default=1, help="Cadence épisodique (pas)")
    parser.add_argument("--data-dir", type=Path, default=TRAIN_MULTIDOMAIN_DIR, help="Shards train")
    parser.add_argument(
        "--max-shard-bytes", type=int, default=0, help="Limite octets/shard (0=tout)"
    )
    parser.add_argument(
        "--py5-max-bytes", type=int, default=64_000_000, help="Budget octets PY5 borné (<= 100 Mo)"
    )
    parser.add_argument("--py5-cache", type=Path, default=None, help="Cache `.pt` PY5 CSR")
    parser.add_argument("--eval-windows", type=int, default=32, help="Fenêtres cachées Suite A")
    parser.add_argument("--eval-episodes", type=int, default=16, help="Épisodes cachés Suites B/D")
    parser.add_argument(
        "--eval-bench-limit", type=int, default=32, help="Exemples/benchmark moderne"
    )
    parser.add_argument("--models", type=str, default="", help="Sous-ensemble CSV (défaut: tous 4)")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16", help="Précision")
    parser.add_argument("--compile", action="store_true", help="Active `torch.compile` sur GPU")
    parser.add_argument(
        "--use-fla",
        action="store_true",
        help="Active `fla-core` `chunk_gated_delta_rule` (CUDA & d_k>=16, fallback PyTorch sinon)",
    )
    parser.add_argument("--cpu", action="store_true", help="Force l'exécution sur CPU")
    parser.add_argument("--fixed-loops", type=int, default=None, help="Fixe R (défaut: 1->2->4)")
    parser.add_argument("--ckpt-dir", type=Path, default=None, help="Dossier checkpoints atomiques")
    parser.add_argument(
        "--resume", action="store_true", help="Reprend depuis `--ckpt-dir` si présent"
    )
    parser.add_argument("--save-every", type=int, default=500, help="Fréquence checkpoint (pas)")
    parser.add_argument("--seed", type=int, default=193, help="Graine (défaut: 193)")
    parser.add_argument("--out", type=Path, default=RESULTS_OUT_PATH, help="JSON de sortie")
    args = parser.parse_args()

    if args.n0_only:
        rep = verify_c193_n0_invariants()
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
        return
    if args.dry_run:
        est = estimate_c193_gpu_resources(
            s_width=args.s_width,
            n_enc_layers=args.n_layers,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            total_steps=args.steps,
            mtp_k=args.mtp_k,
            use_bf16=(args.dtype == "bf16"),
            ep_batch_size=args.ep_batch_size,
            ep_every=args.ep_every,
            ep_weight=args.ep_weight,
        )
        print(json.dumps(est, indent=2, ensure_ascii=False), flush=True)
        return
    if args.smoke_cpu:
        rep_s = run_c193_smoke_cpu(seed=args.seed)
        print(json.dumps(rep_s, indent=2, ensure_ascii=False), flush=True)
        return

    run_c193_arena_experiment(args)


if __name__ == "__main__":
    main()
