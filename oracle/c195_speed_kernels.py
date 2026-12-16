r"""C195 — Noyaux rapides GDN, patching adaptatif causal d'octets et MoD causal par patch.

Évalue 1 variable à la fois face à `UCLM_C193` (`|V| = 256` octets UTF-8 bruts, `0` tokenizer,
`Kraft = 1.0`, `bijection_256`, `causal_split = 0.0`, `torch.compile` `[1, 0]` en `bf16`) :
  - `S1` : noyau GDN sans `torch.linalg.solve_triangular` `fp32` via inversion exacte par
    compléments de Schur récursifs (`bf16`/`fp32` matmuls purs, `0` divergence même à `beta = 2.0`),
    avec hook optionnel `fla` (`chunk_gated_delta_rule` quand CUDA + `fla-core` disponibles).
  - `S2` : patching adaptatif causal d'octets (`1` couche octet -> frontières causales par z-score
    normalisé de surprise/cosine -> cœur `UCLM` + boucle `R` + mémoire $\mathcal{M}_t$ au niveau
    patch packé à `P_max` fixe via `scatter_add` -> `1` couche décodeur octet, `0` fuite future).
  - `S3` : *Mixture-of-Depths* (`MoD`) causal sur les patchs (z-score causal sans `topk` global,
    route top-50 % des patchs difficiles dans le cœur profond + boucle `R`, forme statique).

Commandes :
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c195_speed_kernels.py --n0-only
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c195_speed_kernels.py
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import torch
import torch._dynamo as dynamo
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT))

from oracle.c71_d1_arch_state_tracking import (
    gated_deltanet_chunkwise_exact,
    gated_deltanet_recurrent_exact,
)
from oracle.c73_gdn_muon_prose import Muon2D
from oracle.c185_msshkda import MSSHKDALayer
from oracle.c189_lang_bench import (
    BOS_BYTE,
    BYTE_VOCAB_SIZE,
    VAL_BYTE_CUTOFF,
    VALID_CORPUS_PATH,
    LangForwardOutput,
    bytes_to_tensor,
    evaluate_suite_a_compression,
)
from oracle.c191_uclm_gpu_scale import (
    CompactLODOPitmanYor,
    MTPForwardOutput,
    compute_mtp_loss_tensors,
    resolve_loop_curriculum,
)
from oracle.c193_frontier_arena import (
    D_NUM,
    WIKITEXT_TEST_PATH,
    BoundedLODOPitmanYor,
    MultiDomainShardSampler,
    UCLMC193MemoryState,
    UCLMC193Model,
    _load_windows_from_bytes,
    build_c193_param_groups,
    count_active_and_total_params,
)

RESULTS_OUT_PATH: Path = (
    ROOT / "experiments" / "research" / "results" / "c195_ablation_speed_cpu.json"
)


# =============================================================================
# 1. S1 — Inversion triangulaire exacte par compléments de Schur (matmuls purs) + hook `fla`
# =============================================================================


@runtime_checkable
class _FlaChunkGdnProto(Protocol):
    """Contrat vérifié de `fla.ops.gated_delta_rule.chunk_gated_delta_rule` (`#189`)."""

    def __call__(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        scale: float | None = None,
        initial_state: Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
    ) -> tuple[Tensor, Tensor | None]: ...


def _resolve_fla_chunk_gdn() -> _FlaChunkGdnProto | None:
    """Charge `fla.ops.gated_delta_rule.chunk_gated_delta_rule` si installé, sinon `None`."""
    try:
        mod = importlib.import_module("fla.ops.gated_delta_rule")
        fn = getattr(mod, "chunk_gated_delta_rule", None)
        if isinstance(fn, _FlaChunkGdnProto):
            return fn
    except (ImportError, AttributeError):
        return None
    return None


def schur_invert_unit_tril(l_mat: Tensor) -> Tensor:
    """Inverse exactement une matrice triangulaire inférieure unitaire `[..., C, C]` par blocs Schur.

    Exige `C` puissance de 2 (`C >= 2`). N'emploie que des soustractions et `torch.matmul`
    (zéro `torch.linalg.solve_triangular`, zéro approximation type série de Neumann : exact
    y compris pour `beta -> 2.0`).
    """
    c_sz = int(l_mat.shape[-1])
    assert c_sz >= 2 and (c_sz & (c_sz - 1)) == 0, f"C={c_sz} doit être une puissance de 2 >= 2."
    prefix = l_mat.shape[:-2]
    eye2 = torch.eye(2, device=l_mat.device, dtype=l_mat.dtype)

    n_pairs_init = c_sz // 2
    l2 = l_mat.reshape(*prefix, n_pairs_init, 2, n_pairs_init, 2)
    # diag(..., dim1=-4, dim2=-2) place n_pairs_init à la fin : [..., 2, 2, n_pairs_init]
    diag2 = torch.diagonal(l2, dim1=-4, dim2=-2).movedim(-1, -3)
    inv_b = (2.0 * eye2).expand_as(diag2) - diag2  # Exact pour [[1, 0], [a, 1]] : [[1, 0], [-a, 1]]

    sz = 2
    while sz < c_sz:
        n_pairs = c_sz // (2 * sz)
        inv_pairs = inv_b.reshape(*prefix, n_pairs, 2, sz, sz)
        a_inv = inv_pairs[..., 0, :, :]
        d_inv = inv_pairs[..., 1, :, :]

        l_blocks = l_mat.reshape(*prefix, n_pairs, 2, sz, n_pairs, 2, sz)
        sub_2x2 = torch.diagonal(l_blocks, dim1=-6, dim2=-3).movedim(-1, -5)
        b_off = sub_2x2[..., 1, :, 0, :]  # L_{10} [..., n_pairs, sz, sz]
        c_off = -torch.matmul(d_inv, torch.matmul(b_off, a_inv))

        zeros_b = torch.zeros_like(a_inv)
        top = torch.cat([a_inv, zeros_b], dim=-1)
        bot = torch.cat([c_off, d_inv], dim=-1)
        inv_b = torch.cat([top, bot], dim=-2)
        sz *= 2

    return inv_b.squeeze(-3)


def gated_deltanet_chunkwise_schur(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
    chunk_size: int = 32,
    s_init: Tensor | None = None,
    matmul_dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor]:
    """Noyau `GDN` WY exact par blocs de taille `C` via `schur_invert_unit_tril` (zéro `solve_triangular`).

    Les exponentielles cumulées et l'état récurrent `s` restent en `fp32` (`< 1e-6`), tandis que
    les produits matriciels intra-bloc utilisent `matmul_dtype` (`bf16` Tensor Cores sur CUDA).
    """
    b_sz, n_h, t_len, d_k = k.shape
    d_v = int(v.shape[-1])
    c_sz = int(chunk_size)
    assert c_sz >= 2 and (c_sz & (c_sz - 1)) == 0, f"chunk_size={c_sz} doit être 2^m."

    pad = (c_sz - (t_len % c_sz)) % c_sz
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        alpha = F.pad(alpha, (0, pad), value=1.0)
        beta = F.pad(beta, (0, pad), value=0.0)

    t_pad = int(q.shape[2])
    n_chunks = t_pad // c_sz
    mm_dt = q.dtype if matmul_dtype is None else matmul_dtype

    dev = k.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        q_f = q.float().view(b_sz, n_h, n_chunks, c_sz, d_k)
        k_f = k.float().view(b_sz, n_h, n_chunks, c_sz, d_k)
        v_f = v.float().view(b_sz, n_h, n_chunks, c_sz, d_v)
        log_a = torch.log(alpha.float().clamp(min=1e-6)).view(b_sz, n_h, n_chunks, c_sz)
        b_f = beta.float().view(b_sz, n_h, n_chunks, c_sz)

        g = torch.cumsum(log_a, dim=-1)
        g_diff = g.unsqueeze(-1) - g.unsqueeze(-2)

        tril_strict = torch.tril(
            torch.ones((c_sz, c_sz), device=dev, dtype=torch.bool), diagonal=-1
        )
        tril_inc = torch.tril(torch.ones((c_sz, c_sz), device=dev, dtype=torch.bool), diagonal=0)
        decay_strict = torch.exp(g_diff.masked_fill(~tril_strict, -1e9)) * tril_strict
        decay_inc = torch.exp(g_diff.masked_fill(~tril_inc, -1e9)) * tril_inc

        exp_g = torch.exp(g)
        g_last = g[..., -1]
        exp_g_last = torch.exp(g_last)
        exp_g_to_end = torch.exp(g_last.unsqueeze(-1) - g)

        k_m = k_f.to(dtype=mm_dt)
        q_m = q_f.to(dtype=mm_dt)
        kk = torch.matmul(k_m, k_m.transpose(-1, -2))
        qk = torch.matmul(q_m, k_m.transpose(-1, -2))

        eye_m = torch.eye(c_sz, device=dev, dtype=mm_dt)
        l_mat = eye_m + (b_f.unsqueeze(-1) * decay_strict).to(dtype=mm_dt) * kk
        l_inv = schur_invert_unit_tril(l_mat)

        k_tilde = ((b_f * exp_g).unsqueeze(-1) * k_f).to(dtype=mm_dt)
        v_tilde = (b_f.unsqueeze(-1) * v_f).to(dtype=mm_dt)
        wu0 = torch.matmul(l_inv, torch.cat([k_tilde, v_tilde], dim=-1))
        w_all = wu0[..., :d_k].float()
        u0_all = wu0[..., d_k:].float()
        a_intra = decay_inc.to(dtype=mm_dt) * qk

        s = (
            torch.zeros((b_sz, n_h, d_k, d_v), device=dev, dtype=torch.float32)
            if s_init is None
            else s_init.float().clone()
        )
        out_chunks: list[Tensor] = []
        for c_idx in range(n_chunks):
            w_i = w_all[:, :, c_idx]
            u0_i = u0_all[:, :, c_idx]
            u_i = u0_i - torch.matmul(w_i, s)

            q_i = q_f[:, :, c_idx] * exp_g[:, :, c_idx].unsqueeze(-1)
            intra_i = torch.matmul(a_intra[:, :, c_idx], u_i.to(dtype=mm_dt)).float()
            out_chunks.append(torch.matmul(q_i, s) + intra_i)

            k_scaled = k_f[:, :, c_idx] * exp_g_to_end[:, :, c_idx].unsqueeze(-1)
            s = exp_g_last[:, :, c_idx].unsqueeze(-1).unsqueeze(-1) * s + torch.matmul(
                k_scaled.transpose(-1, -2), u_i
            )

        out = torch.cat(out_chunks, dim=2)
        if pad > 0:
            out = out[:, :, :t_len, :]
        return out, s


def gated_deltanet_chunkwise_fla(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
    chunk_size: int = 32,
    s_init: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Hook `fla` (`chunk_gated_delta_rule`) vérifié avec fallback exact vers `Schur` si indisponible."""
    fn_fla = _resolve_fla_chunk_gdn()
    if fn_fla is None or (not q.is_cuda) or int(k.shape[-1]) < 16:
        return gated_deltanet_chunkwise_schur(
            q, k, v, alpha, beta, chunk_size=chunk_size, s_init=s_init, matmul_dtype=q.dtype
        )
    q_t = q.transpose(1, 2).contiguous()
    k_t = k.transpose(1, 2).contiguous()
    v_t = v.transpose(1, 2).contiguous()
    g_t = torch.log(alpha.float().clamp(min=1e-6)).transpose(1, 2).contiguous()
    b_t = beta.transpose(1, 2).contiguous()
    out_t, final_st = fn_fla(
        q_t,
        k_t,
        v_t,
        g_t,
        b_t,
        scale=1.0,
        initial_state=s_init,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
    )
    assert final_st is not None
    return out_t.transpose(1, 2).float(), final_st.float()


def _run_msshkda_layer_fast_s1(
    layer: MSSHKDALayer,
    x: Tensor,
    state: Tensor | None = None,
    chunk_size: int | None = None,
    use_fla: bool = False,
) -> tuple[Tensor, Tensor]:
    """Exécute `MSSHKDALayer` via noyau `S1` sans `solve_triangular` (`Schur` ou `fla`)."""
    assert not layer.use_spherical and layer.use_delta and layer.sign_proj is None
    bsz, t_len, _ = x.shape
    dev = x.device
    h_in = layer.ln1(x)
    q_lin = layer.q_proj(h_in).view(bsz, t_len, layer.n_heads, layer.head_dim)
    k_lin = layer.k_proj(h_in).view(bsz, t_len, layer.n_heads, layer.head_dim)
    v_lin = layer.v_proj(h_in).view(bsz, t_len, layer.n_heads, layer.head_dim)
    z_a = layer.alpha_proj(h_in)
    z_b = layer.beta_proj(h_in)

    c_sz = layer.chunk_size if chunk_size is None else chunk_size
    mm_dt = x.dtype
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        q = F.normalize(q_lin.float(), dim=-1).transpose(1, 2)
        k = F.normalize(k_lin.float(), dim=-1).transpose(1, 2)
        v = v_lin.float().transpose(1, 2)
        exps = layer.decay_exps.float().view(1, layer.n_heads, 1)
        alpha = torch.exp(-exps * F.softplus(-z_a.float().transpose(1, 2))).clamp(min=1e-5)
        beta = 2.0 * torch.sigmoid(z_b.float().transpose(1, 2))
        if use_fla:
            y_h, new_state = gated_deltanet_chunkwise_fla(
                q, k, v, alpha, beta, chunk_size=c_sz, s_init=state
            )
        else:
            y_h, new_state = gated_deltanet_chunkwise_schur(
                q, k, v, alpha, beta, chunk_size=c_sz, s_init=state, matmul_dtype=mm_dt
            )

    y = y_h.to(dtype=x.dtype).transpose(1, 2).reshape(bsz, t_len, layer.proj_dim)
    x_mid = x + layer.o_proj(y)
    h2 = layer.ln2(x_mid)
    x_out = x_mid + layer.w_down(F.silu(layer.w_gate(h2)) * layer.w_up(h2))
    return x_out, new_state


class FastGDNUCLMModel(UCLMC193Model):
    """Variante 1-variable `S1` de `UCLMC193Model` : remplace uniquement `solve_triangular` par `Schur`."""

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
        """Exécute le tronc causal via `_run_msshkda_layer_fast_s1` (zéro `solve_triangular`)."""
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
            h, st_out = _run_msshkda_layer_fast_s1(layer, h, state=memory_state.enc_states[idx])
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

    def _forward_prose_train(
        self,
        byte_seq: Tensor,
        prior_probs: Tensor | None,
        prior_meta: Tensor | None,
        n_loops: int,
        num_feats: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Passe d'entraînement `100 %` tenseurs avec noyau `S1` (`dynamo.explain [1, 0]`)."""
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
            h, _ = _run_msshkda_layer_fast_s1(layer, h, state=None)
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


# =============================================================================
# 2. S2 & S3 — Patching adaptatif causal d'octets (`BLT`/`H-Net`) + `MoD` causal par patch
# =============================================================================


@dataclass(frozen=True)
class PatchUCLMState:
    """État récurrent streaming $O(1)$ de `PatchUCLMModel` (octets + patchs + `M_t`)."""

    byte_enc_state: Tensor | None
    byte_dec_state: Tensor | None
    byte_rot_state: Tensor | None
    prev_loc_last: Tensor | None
    last_patch_ctx: Tensor | None
    last_z_proj: Tensor | None
    last_p_miss: Tensor | None
    last_p_conf: Tensor | None
    last_p_alive: Tensor | None
    patch_mem: UCLMC193MemoryState
    total_bytes_seen: int
    b_cnt: Tensor
    b_sum: Tensor
    b_sq: Tensor
    mod_cnt: Tensor
    mod_sum: Tensor
    tail_bytes: tuple[bytes, ...]


class PatchUCLMModel(nn.Module):
    """Architecture `UCLM` à patching adaptatif causal d'octets (`S2`) et `MoD` causal optionnel (`S3`).

    Garantit strictement `D3` (octets bruts `|V|=256`), `Kraft = 1.0`, `bijection_256`,
    `0` fuite future (`causal_split = 0.0`) et `0` graph break (`scatter_add` à `P_max` fixe).
    """

    def __init__(
        self,
        s_width: int = 96,
        n_enc_layers: int = 4,
        py5_memory: BoundedLODOPitmanYor | None = None,
        mtp_k: int = 4,
        use_mod: bool = False,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_total_layers = max(3, int(n_enc_layers))
        self.n_patch_layers = max(1, self.n_total_layers - 2)
        self.use_mod = bool(use_mod)

        py5_csr = None if py5_memory is None else py5_memory.py5
        self.uclm = FastGDNUCLMModel(
            s_width=s_width,
            n_enc_layers=self.n_patch_layers,
            py5_memory=py5_csr,
            use_living_mem=True,
            use_py5=True,
            mtp_k=mtp_k,
        )
        self.local_enc = MSSHKDALayer(
            s_width=s_width, chunk_size=32, use_multiscale=True, use_spherical=False, use_delta=True
        )
        self.local_dec = MSSHKDALayer(
            s_width=s_width, chunk_size=32, use_multiscale=True, use_spherical=False, use_delta=True
        )

        # Détecteur de frontière causal : représentation locale + saut cosinus + meta PY5 [surp, ent]
        self.boundary_proj = nn.Linear(s_width + 3, 1)
        nn.init.normal_(self.boundary_proj.weight, std=0.02)
        with torch.no_grad():
            self.boundary_proj.weight[0, -3] = 1.2
            self.boundary_proj.weight[0, -2] = 0.6
            self.boundary_proj.weight[0, -1] = 0.6
            self.boundary_proj.bias.zero_()
        self.boundary_bias = nn.Parameter(torch.zeros(1))

        self.patch_ctx_proj = nn.Linear(s_width, s_width, bias=False)
        nn.init.orthogonal_(self.patch_ctx_proj.weight, gain=0.5)
        self.g_patch_fuse = nn.Parameter(torch.zeros(s_width))

        self.mod_router: nn.Linear | None
        self.mod_bias: nn.Parameter | None
        if self.use_mod:
            self.mod_router = nn.Linear(s_width, 1)
            nn.init.normal_(self.mod_router.weight, std=0.02)
            nn.init.zeros_(self.mod_router.bias)
            self.mod_bias = nn.Parameter(torch.zeros(1))
        else:
            self.mod_router = None
            self.mod_bias = None

        self._last_patch_rate: float = 0.25
        self._last_mod_rate: float = 0.50

    @property
    def w_num(self) -> nn.Linear:
        """Expose `w_num` de `uclm` pour les vérifications d'invariants uniformes."""
        return self.uclm.w_num

    @property
    def emb(self) -> nn.Embedding:
        """Expose `emb` de `uclm`."""
        return self.uclm.emb

    @property
    def ln_f(self) -> nn.LayerNorm:
        """Expose `ln_f` de `uclm`."""
        return self.uclm.ln_f

    @property
    def head_bias(self) -> nn.Parameter:
        """Expose `head_bias` de `uclm`."""
        return self.uclm.head_bias

    def init_memory(self, batch_size: int, device: torch.device) -> PatchUCLMState:
        """Initialise l'état streaming vierge (`byte + patch + M_t`)."""
        return PatchUCLMState(
            byte_enc_state=None,
            byte_dec_state=None,
            byte_rot_state=None,
            prev_loc_last=None,
            last_patch_ctx=None,
            last_z_proj=None,
            last_p_miss=None,
            last_p_conf=None,
            last_p_alive=None,
            patch_mem=self.uclm.init_memory(batch_size, device),
            total_bytes_seen=0,
            b_cnt=torch.zeros((batch_size,), dtype=torch.float32, device=device),
            b_sum=torch.zeros((batch_size,), dtype=torch.float32, device=device),
            b_sq=torch.zeros((batch_size,), dtype=torch.float32, device=device),
            mod_cnt=torch.zeros((batch_size,), dtype=torch.float32, device=device),
            mod_sum=torch.zeros((batch_size,), dtype=torch.float32, device=device),
            tail_bytes=tuple(b"" for _ in range(batch_size)),
        )

    def _run_patch_stack_fixed(
        self,
        h_patch_in: Tensor,
        s_rot_patch: Tensor,
        p_obs_tok: Tensor,
        patch_valid: Tensor,
        n_loops: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        """Exécute le cœur lourd + `M_t` + boucle `R` (+ `MoD` causal `S3`) à forme 100 % statique."""
        bsz, p_cap, s_w = h_patch_in.shape
        dev = h_patch_in.device
        dtype = h_patch_in.dtype

        if self.use_mod and self.mod_router is not None and self.mod_bias is not None:
            k_mod = max(4, (p_cap + 1) // 2)
            r_raw = self.mod_router(h_patch_in).squeeze(-1).float()
            pv_f = patch_valid.float()
            p_cnt = torch.cumsum(pv_f, dim=1).clamp(min=1.0)
            p_mean = torch.cumsum(r_raw * pv_f, dim=1) / p_cnt
            r_prob = torch.sigmoid(r_raw - p_mean + self.mod_bias.float())
            sel_raw = (r_prob >= 0.5) & patch_valid
            sel_cum = torch.cumsum(sel_raw.long(), dim=1)
            sel_eff = sel_raw & (sel_cum <= k_mod)

            slot_mod = torch.where(sel_eff, (sel_cum - 1).clamp(min=0, max=k_mod - 1), k_mod)
            slot_exp = slot_mod.unsqueeze(-1).expand(bsz, p_cap, s_w)

            zeros_p = torch.zeros((bsz, k_mod + 1, s_w), dtype=dtype, device=dev)
            h_mod = zeros_p.scatter_add(1, slot_exp, h_patch_in)[:, :k_mod, :]
            sr_mod = torch.zeros(
                (bsz, k_mod + 1, s_w), dtype=s_rot_patch.dtype, device=dev
            ).scatter_add(1, slot_exp, s_rot_patch)[:, :k_mod, :]
            tok_mod = torch.zeros((bsz, k_mod + 1), dtype=torch.long, device=dev).scatter_add(
                1, slot_mod, torch.where(sel_eff, p_obs_tok, 0)
            )[:, :k_mod]
            valid_mod = (
                torch.zeros((bsz, k_mod + 1), dtype=torch.long, device=dev).scatter_add(
                    1, slot_mod, sel_eff.long()
                )[:, :k_mod]
                > 0
            )

            h_deep = h_mod
            for layer in self.uclm.enc_layers:
                assert isinstance(layer, MSSHKDALayer)
                h_deep, _ = _run_msshkda_layer_fast_s1(layer, h_deep, state=None)
            h_addr = self.uclm._build_address_state(h_deep, sr_mod)
            k1_all, k2_all, v_all, _, lw_causal = self.uclm._causal_memory_update_vectorized(
                h_deep,
                h_addr,
                tok_mod,
                None,
                collect_snapshots=True,
                slot_mask=valid_mod[:, 1:],
            )
            h_out_m, z_m, p_miss_m, p_conf_m, p_alive_m = self.uclm._run_autonomous_loop(
                h_deep, h_addr, k1_all, k2_all, v_all, lw_causal, n_loops=n_loops
            )

            # Rassemble de [B, k_mod, ...] -> [B, P_max, ...] sans branchement dynamique
            z_zero = torch.zeros((bsz, 1, s_w), dtype=dtype, device=dev)
            z_zero_f = torch.zeros((bsz, 1, s_w), dtype=torch.float32, device=dev)
            s_one_f = torch.ones((bsz, 1), dtype=torch.float32, device=dev)
            s_zero_f = torch.zeros((bsz, 1), dtype=torch.float32, device=dev)

            h_routed = torch.cat([h_out_m, z_zero], dim=1).gather(1, slot_exp)
            z_routed = torch.cat([z_m, z_zero_f], dim=1).gather(1, slot_exp)
            miss_r = torch.cat([p_miss_m, s_one_f], dim=1).gather(1, slot_mod)
            conf_r = torch.cat([p_conf_m, s_zero_f], dim=1).gather(1, slot_mod)
            alive_r = torch.cat([p_alive_m, s_zero_f], dim=1).gather(1, slot_mod)

            r_w = r_prob.to(dtype=dtype).unsqueeze(-1)
            h_patch_out = self.patch_ctx_proj(h_patch_in + r_w * h_routed)
            sel_ste = sel_raw.float() + (r_prob - r_prob.detach())
            mod_rate_ste = (sel_ste * pv_f).sum() / pv_f.sum().clamp(min=1.0)
            mod_bal_loss = (mod_rate_ste - 0.50).pow(2) * 0.05
            return h_patch_out, z_routed, miss_r, conf_r, alive_r, mod_bal_loss

        h_deep = h_patch_in
        for layer in self.uclm.enc_layers:
            assert isinstance(layer, MSSHKDALayer)
            h_deep, _ = _run_msshkda_layer_fast_s1(layer, h_deep, state=None)
        h_addr = self.uclm._build_address_state(h_deep, s_rot_patch)
        k1_all, k2_all, v_all, _, lw_causal = self.uclm._causal_memory_update_vectorized(
            h_deep,
            h_addr,
            p_obs_tok,
            None,
            collect_snapshots=True,
            slot_mask=patch_valid[:, 1:],
        )
        h_out_p, z_p, p_miss_p, p_conf_p, p_alive_p = self.uclm._run_autonomous_loop(
            h_deep, h_addr, k1_all, k2_all, v_all, lw_causal, n_loops=n_loops
        )
        return self.patch_ctx_proj(h_patch_in + h_out_p), z_p, p_miss_p, p_conf_p, p_alive_p, None

    def _compute_boundary_signals(
        self,
        h_loc: Tensor,
        prior_meta: Tensor | None,
        prev_loc_last: Tensor | None,
        b_cnt: Tensor,
        b_sum: Tensor,
        b_sq: Tensor,
        total_bytes_seen: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Calcule les probabilités causales de frontière de patch (`0` fuite future)."""
        bsz, t_len, _ = h_loc.shape
        dev = h_loc.device
        prev_ref = (
            torch.zeros((bsz, 1, self.s_width), dtype=h_loc.dtype, device=dev)
            if prev_loc_last is None
            else prev_loc_last.to(dtype=h_loc.dtype).unsqueeze(1)
        )
        h_prev = torch.cat([prev_ref, h_loc[:, :-1, :]], dim=1)
        cos_jump = 0.5 * (1.0 - F.cosine_similarity(h_loc.float(), h_prev.float(), dim=-1)).clamp(
            0.0, 1.0
        )
        meta_f = (
            torch.zeros((bsz, t_len, 2), dtype=h_loc.dtype, device=dev)
            if prior_meta is None
            else prior_meta.to(dtype=h_loc.dtype)
        )
        b_in = torch.cat([h_loc, cos_jump.to(dtype=h_loc.dtype).unsqueeze(-1), meta_f], dim=-1)
        raw_b = self.boundary_proj(b_in).squeeze(-1).float()

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            pos_1 = torch.arange(1, t_len + 1, device=dev, dtype=torch.float32).unsqueeze(0)
            b_cnt_v = b_cnt.unsqueeze(1) + pos_1
            b_sum_v = b_sum.unsqueeze(1) + torch.cumsum(raw_b, dim=1)
            b_sq_v = b_sq.unsqueeze(1) + torch.cumsum(raw_b * raw_b, dim=1)
            b_mean = b_sum_v / b_cnt_v
            b_var = (b_sq_v / b_cnt_v - b_mean * b_mean).clamp(min=1e-4)
            z_b = (raw_b - b_mean) * torch.rsqrt(b_var)
            p_b = torch.sigmoid(z_b - 0.6745 + self.boundary_bias.float())

        if total_bytes_seen == 0:
            can_close = torch.arange(t_len, device=dev).unsqueeze(0) > 0
        else:
            can_close = torch.ones((1, t_len), dtype=torch.bool, device=dev)
        return p_b, can_close, b_cnt_v[:, -1], b_sum_v[:, -1], b_sq_v[:, -1]

    def _forward_prose_train_core(
        self,
        byte_seq: Tensor,
        prior_probs: Tensor | None,
        prior_meta: Tensor | None,
        n_loops: int,
        num_feats: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...], Tensor]:
        """Passe d'entraînement `100 %` tenseurs (`0` graph break) + régularisation débit patch."""
        bsz, t_len = int(byte_seq.shape[0]), int(byte_seq.shape[1])
        dev = byte_seq.device
        py5_keep_mask: Tensor | None = None
        if self.training and self.uclm.use_py5 and self.uclm.py5_dropout > 0.0:
            py5_keep_mask = (torch.rand((bsz, 1, 1), device=dev) >= self.uclm.py5_dropout).float()

        bos = torch.full((bsz, 1), BOS_BYTE, dtype=torch.long, device=dev)
        prev_in = torch.cat([bos, byte_seq[:, :-1].long()], dim=1)
        h_emb, s_rot_byte, _ = self.uclm._embed_with_engram(
            prev_in, num_feats, None, prior_probs, prior_meta, py5_keep_mask=py5_keep_mask
        )
        h_loc, _ = _run_msshkda_layer_fast_s1(self.local_enc, h_emb, state=None)

        zeros_b = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        p_b, can_close, _, _, _ = self._compute_boundary_signals(
            h_loc, prior_meta, None, zeros_b, zeros_b, zeros_b, total_bytes_seen=0
        )

        p_cap = max(8, (t_len * 3) // 8)
        b_hard = (p_b > 0.5) & can_close
        c_raw = torch.cumsum(b_hard.long(), dim=1)
        b_eff = b_hard & (c_raw <= p_cap)
        c_inc = torch.cumsum(b_eff.long(), dim=1)

        dtype = h_loc.dtype
        b_w = b_eff.to(dtype=dtype) + (p_b - p_b.detach()).to(dtype=dtype)
        write_slot = torch.where(b_eff, (c_inc - 1).clamp(min=0, max=p_cap - 1), p_cap)
        slot_exp = write_slot.unsqueeze(-1).expand(bsz, t_len, self.s_width)

        h_patch_in = torch.zeros(
            (bsz, p_cap + 1, self.s_width), dtype=dtype, device=dev
        ).scatter_add(1, slot_exp, h_loc * b_w.unsqueeze(-1))[:, :p_cap, :]
        sr_patch = torch.zeros(
            (bsz, p_cap + 1, self.s_width), dtype=s_rot_byte.dtype, device=dev
        ).scatter_add(1, slot_exp, s_rot_byte)[:, :p_cap, :]
        p_obs_tok = torch.zeros((bsz, p_cap + 1), dtype=torch.long, device=dev).scatter_add(
            1, write_slot, torch.where(b_eff, prev_in, 0)
        )[:, :p_cap]
        patch_valid = (
            torch.zeros((bsz, p_cap + 1), dtype=torch.long, device=dev).scatter_add(
                1, write_slot, b_eff.long()
            )[:, :p_cap]
            > 0
        )

        h_patch_out, z_p, p_miss_p, p_conf_p, p_alive_p, mod_bal_loss = self._run_patch_stack_fixed(
            h_patch_in, sr_patch, p_obs_tok, patch_valid, n_loops=n_loops
        )

        has_patch = c_inc > 0
        read_slot = torch.where(has_patch, (c_inc - 1).clamp(min=0, max=p_cap - 1), p_cap)
        read_exp = read_slot.unsqueeze(-1).expand(bsz, t_len, self.s_width)

        z_zero = torch.zeros((bsz, 1, self.s_width), dtype=dtype, device=dev)
        z_zero_f = torch.zeros((bsz, 1, self.s_width), dtype=torch.float32, device=dev)
        s_one_f = torch.ones((bsz, 1), dtype=torch.float32, device=dev)
        s_zero_f = torch.zeros((bsz, 1), dtype=torch.float32, device=dev)

        h_patch_ctx = torch.cat([h_patch_out, z_zero], dim=1).gather(1, read_exp)
        z_byte = torch.cat([z_p, z_zero_f], dim=1).gather(1, read_exp)
        p_miss_b = torch.cat([p_miss_p, s_one_f], dim=1).gather(1, read_slot)
        p_conf_b = torch.cat([p_conf_p, s_zero_f], dim=1).gather(1, read_slot)
        p_alive_b = torch.cat([p_alive_p, s_zero_f], dim=1).gather(1, read_slot)

        g_pf = torch.sigmoid(self.g_patch_fuse.float()).view(1, 1, self.s_width).to(dtype=dtype)
        h_dec_in = h_loc + g_pf * h_patch_ctx
        h_dec, _ = _run_msshkda_layer_fast_s1(self.local_dec, h_dec_in, state=None)
        hf = self.uclm.ln_f(h_dec)
        logits = self.uclm._compute_logits_from_loop(
            hf, z_byte, p_miss_b, p_conf_b, p_alive_b, prior_probs, prior_meta, py5_keep_mask
        )
        mtp = self.uclm._compute_mtp_logits(hf)
        b_rate_ste = (b_eff.float() + (p_b - p_b.detach()))[:, 1:].mean()
        aux_loss = (b_rate_ste - 0.25).pow(2) * 0.05
        if mod_bal_loss is not None:
            aux_loss = aux_loss + mod_bal_loss
        return logits, mtp, aux_loss

    def _forward_prose_train(
        self,
        byte_seq: Tensor,
        prior_probs: Tensor | None,
        prior_meta: Tensor | None,
        n_loops: int,
        num_feats: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Interface compilable identique à `UCLMC193Model._forward_prose_train` (`graph_count=1`)."""
        logits, mtp, _ = self._forward_prose_train_core(
            byte_seq, prior_probs, prior_meta, n_loops, num_feats=num_feats
        )
        return logits, mtp

    def _step_streaming(
        self,
        byte_seq: Tensor,
        state: PatchUCLMState,
        n_loops: int,
        num_feats: Tensor | None,
        compute_logits: bool,
        compute_mtp: bool,
    ) -> tuple[Tensor | None, tuple[Tensor, ...], PatchUCLMState]:
        """Passe streaming exacte `ingest_context` / `score_bytes` (`0` padding parasite sur patchs)."""
        bsz, t_len = int(byte_seq.shape[0]), int(byte_seq.shape[1])
        dev = byte_seq.device
        if t_len == 0:
            return None, (), state

        prior_probs: Tensor | None = None
        prior_meta: Tensor | None = None
        if self.uclm.use_py5 and self.uclm.py5_memory is not None:
            prior_probs, prior_meta = self.uclm.py5_memory.predict_batch_readonly(
                byte_seq, state.tail_bytes, lodo_subtract=False
            )

        prev_in = torch.cat([state.patch_mem.last_byte, byte_seq[:, :-1].long()], dim=1)
        h_emb, s_rot_byte, next_rot_byte = self.uclm._embed_with_engram(
            prev_in, num_feats, state.byte_rot_state, prior_probs, prior_meta, py5_keep_mask=None
        )
        h_loc, next_enc_st = _run_msshkda_layer_fast_s1(
            self.local_enc, h_emb, state=state.byte_enc_state
        )
        dtype = h_loc.dtype

        p_b, can_close, nb_cnt, nb_sum, nb_sq = self._compute_boundary_signals(
            h_loc,
            prior_meta,
            state.prev_loc_last,
            state.b_cnt,
            state.b_sum,
            state.b_sq,
            total_bytes_seen=state.total_bytes_seen,
        )
        b_eff = (p_b > 0.5) & can_close
        c_inc = torch.cumsum(b_eff.long(), dim=1)
        n_closed_max = int(c_inc[:, -1].max().item())
        self._last_patch_rate = float(c_inc[:, -1].float().mean().item()) / float(max(1, t_len))

        next_patch_mem = state.patch_mem
        next_mod_cnt = state.mod_cnt
        next_mod_sum = state.mod_sum

        if n_closed_max > 0:
            write_slot = torch.where(
                b_eff, (c_inc - 1).clamp(min=0, max=n_closed_max - 1), n_closed_max
            )
            slot_exp = write_slot.unsqueeze(-1).expand(bsz, t_len, self.s_width)
            h_patch_in = torch.zeros(
                (bsz, n_closed_max + 1, self.s_width), dtype=dtype, device=dev
            ).scatter_add(1, slot_exp, h_loc * b_eff.to(dtype=dtype).unsqueeze(-1))[
                :, :n_closed_max, :
            ]
            sr_patch = torch.zeros(
                (bsz, n_closed_max + 1, self.s_width), dtype=s_rot_byte.dtype, device=dev
            ).scatter_add(1, slot_exp, s_rot_byte)[:, :n_closed_max, :]
            p_obs_tok = torch.zeros(
                (bsz, n_closed_max + 1), dtype=torch.long, device=dev
            ).scatter_add(1, write_slot, torch.where(b_eff, prev_in, 0))[:, :n_closed_max]
            patch_valid = (
                torch.zeros((bsz, n_closed_max + 1), dtype=torch.long, device=dev).scatter_add(
                    1, write_slot, b_eff.long()
                )[:, :n_closed_max]
                > 0
            )
            sm_patch = patch_valid if state.patch_mem.last_h is not None else patch_valid[:, 1:]

            if self.use_mod and self.mod_router is not None and self.mod_bias is not None:
                r_raw = self.mod_router(h_patch_in).squeeze(-1).float()
                pv_f = patch_valid.float()
                p_cnt = state.mod_cnt.unsqueeze(1) + torch.cumsum(pv_f, dim=1)
                p_sum = state.mod_sum.unsqueeze(1) + torch.cumsum(r_raw * pv_f, dim=1)
                p_mean = p_sum / p_cnt.clamp(min=1.0)
                r_prob = torch.sigmoid(r_raw - p_mean + self.mod_bias.float())
                sel_eff = (r_prob >= 0.5) & patch_valid
                next_mod_cnt = p_cnt[:, -1]
                next_mod_sum = p_sum[:, -1]
                n_mod = int(sel_eff.long().sum(dim=1).max().item())
                self._last_mod_rate = float(
                    sel_eff.float().sum().item() / max(1.0, pv_f.sum().item())
                )

                if n_mod > 0:
                    sel_cum = torch.cumsum(sel_eff.long(), dim=1)
                    slot_mod = torch.where(
                        sel_eff, (sel_cum - 1).clamp(min=0, max=n_mod - 1), n_mod
                    )
                    mod_exp = slot_mod.unsqueeze(-1).expand(bsz, n_closed_max, self.s_width)
                    h_mod = torch.zeros(
                        (bsz, n_mod + 1, self.s_width), dtype=dtype, device=dev
                    ).scatter_add(1, mod_exp, h_patch_in)[:, :n_mod, :]
                    sr_mod = torch.zeros(
                        (bsz, n_mod + 1, self.s_width), dtype=s_rot_byte.dtype, device=dev
                    ).scatter_add(1, mod_exp, sr_patch)[:, :n_mod, :]
                    tok_mod = torch.zeros(
                        (bsz, n_mod + 1), dtype=torch.long, device=dev
                    ).scatter_add(1, slot_mod, torch.where(sel_eff, p_obs_tok, 0))[:, :n_mod]
                    val_mod = (
                        torch.zeros((bsz, n_mod + 1), dtype=torch.long, device=dev).scatter_add(
                            1, slot_mod, sel_eff.long()
                        )[:, :n_mod]
                        > 0
                    )
                    sm_mod = val_mod if state.patch_mem.last_h is not None else val_mod[:, 1:]

                    h_deep = h_mod
                    next_p_states: list[Tensor] = []
                    for idx, layer in enumerate(self.uclm.enc_layers):
                        assert isinstance(layer, MSSHKDALayer)
                        h_deep, st_p = _run_msshkda_layer_fast_s1(
                            layer, h_deep, state=state.patch_mem.enc_states[idx]
                        )
                        next_p_states.append(st_p)
                    h_addr_m = self.uclm._build_address_state(h_deep, sr_mod)
                    k1_a, k2_a, v_a, lw_f, lw_c = self.uclm._causal_memory_update_vectorized(
                        h_deep,
                        h_addr_m,
                        tok_mod,
                        state.patch_mem,
                        collect_snapshots=True,
                        slot_mask=sm_mod,
                    )
                    next_patch_mem = UCLMC193MemoryState(
                        rot_state=None,
                        enc_states=tuple(next_p_states),
                        last_byte=byte_seq[:, -1:].long(),
                        last_h=h_addr_m[:, -1, :].float(),
                        tail_bytes=(),
                        keys_1=k1_a,
                        keys_2=k2_a,
                        vals=v_a,
                        log_weights=lw_f,
                        lemma_entries=state.patch_mem.lemma_entries,
                    )
                    h_out_m, z_m, miss_m, conf_m, alive_m = self.uclm._run_autonomous_loop(
                        h_deep, h_addr_m, k1_a, k2_a, v_a, lw_c, n_loops=n_loops
                    )
                    h_routed = torch.cat(
                        [h_out_m, torch.zeros((bsz, 1, self.s_width), dtype=dtype, device=dev)],
                        dim=1,
                    ).gather(1, mod_exp)
                    z_p = torch.cat(
                        [
                            z_m,
                            torch.zeros((bsz, 1, self.s_width), dtype=torch.float32, device=dev),
                        ],
                        dim=1,
                    ).gather(1, mod_exp)
                    miss_p = torch.cat(
                        [miss_m, torch.ones((bsz, 1), dtype=torch.float32, device=dev)], dim=1
                    ).gather(1, slot_mod)
                    conf_p = torch.cat(
                        [conf_m, torch.zeros((bsz, 1), dtype=torch.float32, device=dev)], dim=1
                    ).gather(1, slot_mod)
                    alive_p = torch.cat(
                        [alive_m, torch.zeros((bsz, 1), dtype=torch.float32, device=dev)], dim=1
                    ).gather(1, slot_mod)
                else:
                    h_routed = torch.zeros_like(h_patch_in)
                    z_p = torch.zeros(
                        (bsz, n_closed_max, self.s_width), dtype=torch.float32, device=dev
                    )
                    miss_p = torch.ones((bsz, n_closed_max), dtype=torch.float32, device=dev)
                    conf_p = torch.zeros((bsz, n_closed_max), dtype=torch.float32, device=dev)
                    alive_p = torch.zeros((bsz, n_closed_max), dtype=torch.float32, device=dev)
                h_patch_out = self.patch_ctx_proj(
                    h_patch_in + r_prob.to(dtype=dtype).unsqueeze(-1) * h_routed
                )
            else:
                h_deep = h_patch_in
                next_p_states = []
                for idx, layer in enumerate(self.uclm.enc_layers):
                    assert isinstance(layer, MSSHKDALayer)
                    h_deep, st_p = _run_msshkda_layer_fast_s1(
                        layer, h_deep, state=state.patch_mem.enc_states[idx]
                    )
                    next_p_states.append(st_p)
                h_addr_p = self.uclm._build_address_state(h_deep, sr_patch)
                k1_a, k2_a, v_a, lw_f, lw_c = self.uclm._causal_memory_update_vectorized(
                    h_deep,
                    h_addr_p,
                    p_obs_tok,
                    state.patch_mem,
                    collect_snapshots=True,
                    slot_mask=sm_patch,
                )
                next_patch_mem = UCLMC193MemoryState(
                    rot_state=None,
                    enc_states=tuple(next_p_states),
                    last_byte=byte_seq[:, -1:].long(),
                    last_h=h_addr_p[:, -1, :].float(),
                    tail_bytes=(),
                    keys_1=k1_a,
                    keys_2=k2_a,
                    vals=v_a,
                    log_weights=lw_f,
                    lemma_entries=state.patch_mem.lemma_entries,
                )
                h_out_p, z_p, miss_p, conf_p, alive_p = self.uclm._run_autonomous_loop(
                    h_deep, h_addr_p, k1_a, k2_a, v_a, lw_c, n_loops=n_loops
                )
                h_patch_out = self.patch_ctx_proj(h_patch_in + h_out_p)
        else:
            h_patch_out = torch.zeros((bsz, 0, self.s_width), dtype=dtype, device=dev)
            z_p = torch.zeros((bsz, 0, self.s_width), dtype=torch.float32, device=dev)
            miss_p = torch.ones((bsz, 0), dtype=torch.float32, device=dev)
            conf_p = torch.zeros((bsz, 0), dtype=torch.float32, device=dev)
            alive_p = torch.zeros((bsz, 0), dtype=torch.float32, device=dev)

        fb_h = (
            torch.zeros((bsz, 1, self.s_width), dtype=dtype, device=dev)
            if state.last_patch_ctx is None
            else state.last_patch_ctx.to(dtype=dtype).unsqueeze(1)
        )
        fb_z = (
            torch.zeros((bsz, 1, self.s_width), dtype=torch.float32, device=dev)
            if state.last_z_proj is None
            else state.last_z_proj.unsqueeze(1)
        )
        fb_m = (
            torch.ones((bsz, 1), dtype=torch.float32, device=dev)
            if state.last_p_miss is None
            else state.last_p_miss.unsqueeze(1)
        )
        fb_c = (
            torch.zeros((bsz, 1), dtype=torch.float32, device=dev)
            if state.last_p_conf is None
            else state.last_p_conf.unsqueeze(1)
        )
        fb_a = (
            torch.zeros((bsz, 1), dtype=torch.float32, device=dev)
            if state.last_p_alive is None
            else state.last_p_alive.unsqueeze(1)
        )

        # Décalage 0 -> fallback du bloc précédent ; >=1 -> index (c_inc - 1) dans h_patch_out
        idx_gather = c_inc.clamp(min=0, max=n_closed_max)
        idx_exp = idx_gather.unsqueeze(-1).expand(bsz, t_len, self.s_width)

        h_patch_ctx = torch.cat([fb_h, h_patch_out], dim=1).gather(1, idx_exp)
        z_byte = torch.cat([fb_z, z_p], dim=1).gather(1, idx_exp)
        p_miss_b = torch.cat([fb_m, miss_p], dim=1).gather(1, idx_gather)
        p_conf_b = torch.cat([fb_c, conf_p], dim=1).gather(1, idx_gather)
        p_alive_b = torch.cat([fb_a, alive_p], dim=1).gather(1, idx_gather)

        g_pf = torch.sigmoid(self.g_patch_fuse.float()).view(1, 1, self.s_width).to(dtype=dtype)
        h_dec_in = h_loc + g_pf * h_patch_ctx
        h_dec, next_dec_st = _run_msshkda_layer_fast_s1(
            self.local_dec, h_dec_in, state=state.byte_dec_state
        )

        logits: Tensor | None = None
        mtp: tuple[Tensor, ...] = ()
        if compute_logits:
            hf = self.uclm.ln_f(h_dec)
            logits = self.uclm._compute_logits_from_loop(
                hf, z_byte, p_miss_b, p_conf_b, p_alive_b, prior_probs, prior_meta, None
            )
            if compute_mtp:
                mtp = self.uclm._compute_mtp_logits(hf)

        last_byte_only = byte_seq[:, -1:].long()
        if n_closed_max == 0:
            next_patch_mem = UCLMC193MemoryState(
                rot_state=next_patch_mem.rot_state,
                enc_states=next_patch_mem.enc_states,
                last_byte=last_byte_only,
                last_h=next_patch_mem.last_h,
                tail_bytes=(),
                keys_1=next_patch_mem.keys_1,
                keys_2=next_patch_mem.keys_2,
                vals=next_patch_mem.vals,
                log_weights=next_patch_mem.log_weights,
                lemma_entries=next_patch_mem.lemma_entries,
            )

        arr = byte_seq.detach().cpu().numpy().astype(np.uint8)
        new_tails = tuple(
            (state.tail_bytes[b] + arr[b].tobytes())[-self.uclm.py5_max_order :] for b in range(bsz)
        )
        next_state = PatchUCLMState(
            byte_enc_state=next_enc_st,
            byte_dec_state=next_dec_st,
            byte_rot_state=next_rot_byte,
            prev_loc_last=h_loc[:, -1, :].float(),
            last_patch_ctx=h_patch_ctx[:, -1, :].float(),
            last_z_proj=z_byte[:, -1, :].float(),
            last_p_miss=p_miss_b[:, -1].float(),
            last_p_conf=p_conf_b[:, -1].float(),
            last_p_alive=p_alive_b[:, -1].float(),
            patch_mem=next_patch_mem,
            total_bytes_seen=state.total_bytes_seen + t_len,
            b_cnt=nb_cnt,
            b_sum=nb_sum,
            b_sq=nb_sq,
            mod_cnt=next_mod_cnt,
            mod_sum=next_mod_sum,
            tail_bytes=new_tails,
        )
        return logits, mtp, next_state

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: PatchUCLMState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
    ) -> PatchUCLMState:
        """Ingère `byte_seq` en streaming dans l'état octet + patch + `M_t`."""
        _, _, next_state = self._step_streaming(
            byte_seq,
            memory_state,
            n_loops=n_loops,
            num_feats=num_feats,
            compute_logits=False,
            compute_mtp=False,
        )
        return next_state

    def forward_with_mtp(
        self,
        byte_seq: Tensor,
        memory_state: PatchUCLMState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
        compute_mtp: bool = True,
    ) -> MTPForwardOutput[PatchUCLMState]:
        """Passe causale complète retournant `step1` (`Kraft = 1`) et les têtes `MTP`."""
        logits, mtp, _ = self._step_streaming(
            byte_seq,
            memory_state,
            n_loops=n_loops,
            num_feats=num_feats,
            compute_logits=True,
            compute_mtp=compute_mtp,
        )
        assert logits is not None
        probs = F.softmax(logits, dim=-1)
        return MTPForwardOutput(
            step1=LangForwardOutput(logits=logits, probs=probs, memory_state=memory_state),
            mtp_logits=mtp,
        )

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: PatchUCLMState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
    ) -> LangForwardOutput[PatchUCLMState]:
        """Interface canonique `LangMemProtocol.score_bytes` (`Kraft = 1`, sans muter l'état)."""
        return self.forward_with_mtp(
            byte_seq, memory_state, n_loops=n_loops, num_feats=num_feats, compute_mtp=False
        ).step1


# =============================================================================
# 3. `N0` bloquant + microbenchmark `S1` + benchmark iso-temps CPU `B0/S1/S2/S3`
# =============================================================================


def _permute_bytes(raw: bytes, perm: Sequence[int]) -> bytes:
    return bytes(perm[b] for b in raw)


def _time_s1_kernel(
    mode: str,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
    repeats: int,
) -> float:
    """Chronomètre forward + backward d'un noyau `S1` sans capture de boucle."""

    def _step() -> None:
        if mode == "exact":
            o, _ = gated_deltanet_chunkwise_exact(q, k, v, alpha, beta, chunk_size=32)
        elif mode == "schur_fp32":
            o, _ = gated_deltanet_chunkwise_schur(
                q, k, v, alpha, beta, chunk_size=32, matmul_dtype=torch.float32
            )
        else:
            o, _ = gated_deltanet_chunkwise_schur(
                q, k, v, alpha, beta, chunk_size=32, matmul_dtype=torch.bfloat16
            )
        torch.autograd.backward(o.square().mean())

    _step()
    t0 = time.perf_counter()
    for _ in range(repeats):
        _step()
    return 1000.0 * (time.perf_counter() - t0) / float(repeats)


def benchmark_s1_micro_kernels(
    s_widths: Sequence[int] = (256, 512),
    batch_size: int = 4,
    seq_len: int = 256,
    repeats: int = 8,
    device: torch.device | None = None,
) -> dict[str, dict[str, float | int | bool]]:
    """Compare exactement `gated_deltanet_chunkwise_exact` vs `Schur` à `S=256` et `S=512`."""
    dev = torch.device("cpu") if device is None else device
    out: dict[str, dict[str, float | int | bool]] = {}
    fla_avail = _resolve_fla_chunk_gdn() is not None
    torch.manual_seed(195)

    for s_val in s_widths:
        h_cnt = math.isqrt(s_val)
        while s_val % h_cnt != 0 and h_cnt > 1:
            h_cnt -= 1
        d_k = s_val // h_cnt
        q = F.normalize(torch.randn((batch_size, h_cnt, seq_len, d_k), device=dev), dim=-1)
        k = F.normalize(torch.randn((batch_size, h_cnt, seq_len, d_k), device=dev), dim=-1)
        v = torch.randn((batch_size, h_cnt, seq_len, d_k), device=dev)
        alpha = torch.sigmoid(torch.randn((batch_size, h_cnt, seq_len), device=dev) + 1.5).clamp(
            min=1e-4
        )
        beta = 2.0 * torch.sigmoid(torch.randn((batch_size, h_cnt, seq_len), device=dev))

        with torch.no_grad():
            o_ref, s_ref = gated_deltanet_chunkwise_exact(q, k, v, alpha, beta, chunk_size=32)
            o_fp32, s_fp32 = gated_deltanet_chunkwise_schur(
                q, k, v, alpha, beta, chunk_size=32, matmul_dtype=torch.float32
            )
            o_bf16, s_bf16 = gated_deltanet_chunkwise_schur(
                q, k, v, alpha, beta, chunk_size=32, matmul_dtype=torch.bfloat16
            )

        err_fp32 = max(
            float((o_ref - o_fp32).abs().max().item()),
            float((s_ref - s_fp32).abs().max().item()),
        )
        err_bf16 = max(
            float((o_ref - o_bf16).abs().max().item()),
            float((s_ref - s_bf16).abs().max().item()),
        )

        # Timing forward + backward (exact vs Schur fp32 & bf16)
        q_g = q.clone().requires_grad_(True)
        k_g = k.clone().requires_grad_(True)
        v_g = v.clone().requires_grad_(True)

        ms_exact = _time_s1_kernel("exact", q_g, k_g, v_g, alpha, beta, repeats)
        ms_schur_fp32 = _time_s1_kernel("schur_fp32", q_g, k_g, v_g, alpha, beta, repeats)
        ms_schur_bf16 = _time_s1_kernel("schur_bf16", q_g, k_g, v_g, alpha, beta, repeats)

        out[f"S{s_val}"] = {
            "n_heads": h_cnt,
            "head_dim": d_k,
            "fla_installed": fla_avail,
            "parity_fp32_max_err": round(err_fp32, 7),
            "parity_bf16_max_err": round(err_bf16, 6),
            "ms_exact_fp32_trsm": round(ms_exact, 3),
            "ms_schur_fp32_matmul": round(ms_schur_fp32, 3),
            "ms_schur_bf16_matmul": round(ms_schur_bf16, 3),
            "speedup_schur_fp32": round(ms_exact / max(1e-6, ms_schur_fp32), 3),
            "speedup_schur_bf16": round(ms_exact / max(1e-6, ms_schur_bf16), 3),
        }
    return out


def verify_c195_n0_invariants(
    s_width: int = 64,
    n_enc_layers: int = 4,
    device: torch.device | None = None,
) -> dict[str, object]:
    """Vérifie tous les invariants bloquants `N0` sur `S1`, `S2`, `S3` (`0` mock, `0` fuite)."""
    t0 = time.perf_counter()
    dev = torch.device("cpu") if device is None else device
    torch.manual_seed(195)

    # 1) Exactitude mathématique Schur `S1` (nominal + régime hostile `beta -> 2.0`, `C=32`)
    q_t = F.normalize(torch.randn((2, 4, 64, 16), device=dev), dim=-1)
    k_t = F.normalize(torch.randn((2, 4, 64, 16), device=dev), dim=-1)
    v_t = torch.randn((2, 4, 64, 16), device=dev)
    a_t = torch.sigmoid(torch.randn((2, 4, 64), device=dev) + 1.0).clamp(min=1e-4)
    b_t = 2.0 * torch.sigmoid(torch.randn((2, 4, 64), device=dev))
    with torch.no_grad():
        o_ex, s_ex = gated_deltanet_chunkwise_exact(q_t, k_t, v_t, a_t, b_t, chunk_size=32)
        o_sc, s_sc = gated_deltanet_chunkwise_schur(
            q_t, k_t, v_t, a_t, b_t, chunk_size=32, matmul_dtype=torch.float32
        )
        o_sc_bf, _ = gated_deltanet_chunkwise_schur(
            q_t, k_t, v_t, a_t, b_t, chunk_size=32, matmul_dtype=torch.bfloat16
        )
    s1_fp32_err = max(float((o_ex - o_sc).abs().max()), float((s_ex - s_sc).abs().max()))
    s1_bf16_err = float((o_ex - o_sc_bf).abs().max())
    assert s1_fp32_err < 1e-4, f"S1 fp32 parity err={s1_fp32_err}"
    assert s1_bf16_err < 0.05, f"S1 bf16 parity err={s1_bf16_err}"

    # Test hostile beta == 2.0 avec clés colinéaires (où série de Neumann diverge !)
    k_col = F.normalize(torch.ones((1, 2, 64, 8), device=dev), dim=-1)
    q_col = k_col.clone()
    v_col = torch.randn((1, 2, 64, 8), device=dev)
    a_col = torch.full((1, 2, 64), 0.99, device=dev)
    b_col = torch.full((1, 2, 64), 2.0, device=dev)
    with torch.no_grad():
        o_rec, s_rec = gated_deltanet_recurrent_exact(q_col, k_col, v_col, a_col, b_col)
        o_sch_b2, s_sch_b2 = gated_deltanet_chunkwise_schur(
            q_col, k_col, v_col, a_col, b_col, chunk_size=32, matmul_dtype=torch.float32
        )
    s1_beta2_err = max(float((o_rec - o_sch_b2).abs().max()), float((s_rec - s_sch_b2).abs().max()))
    assert s1_beta2_err < 5e-4, f"S1 beta=2.0 hostile err={s1_beta2_err}"

    # Vérif fallback/interface `fla`
    with torch.no_grad():
        o_fla, _ = gated_deltanet_chunkwise_fla(q_t, k_t, v_t, a_t, b_t, chunk_size=32)
    assert float((o_ex - o_fla).abs().max()) < 1e-4

    # 2) Construction des 4 modèles (`B0`, `S1`, `S2`, `S3`) + audit iso-actifs (< 2 %)
    sampler_n0 = MultiDomainShardSampler(max_bytes_per_shard=262_144)
    sample_train, _ = sampler_n0.extract_bounded_prefix_bytes(65_536)
    bounded_py5 = BoundedLODOPitmanYor(
        py5=CompactLODOPitmanYor.from_bytes(sample_train, max_order=5),
        covered_bytes=(len(sample_train),),
    )

    models: dict[str, UCLMC193Model | FastGDNUCLMModel | PatchUCLMModel] = {
        "B0_UCLM": UCLMC193Model(
            s_width=s_width,
            n_enc_layers=n_enc_layers,
            py5_memory=bounded_py5.py5,
            use_living_mem=True,
            use_py5=True,
            mtp_k=4,
        ),
        "S1_FastGDN": FastGDNUCLMModel(
            s_width=s_width,
            n_enc_layers=n_enc_layers,
            py5_memory=bounded_py5.py5,
            use_living_mem=True,
            use_py5=True,
            mtp_k=4,
        ),
        "S2_PatchUCLM": PatchUCLMModel(
            s_width=s_width,
            n_enc_layers=n_enc_layers,
            py5_memory=bounded_py5,
            mtp_k=4,
            use_mod=False,
        ),
        "S3_MoDPatch": PatchUCLMModel(
            s_width=s_width,
            n_enc_layers=n_enc_layers,
            py5_memory=bounded_py5,
            mtp_k=4,
            use_mod=True,
        ),
    }
    act_b0, _ = count_active_and_total_params(models["B0_UCLM"])
    iso_table: dict[str, dict[str, object]] = {}
    for m_name, mdl in models.items():
        mdl.to(dev)
        mdl.eval()
        act_p, tot_p = count_active_and_total_params(mdl)
        sp = 100.0 * abs(act_p - act_b0) / float(min(act_p, act_b0))
        assert sp < 2.0, f"{m_name} spread={sp:.2f}% >= 2%"
        iso_table[m_name] = {"active": act_p, "total": tot_p, "spread_pct": round(sp, 3)}

    # 3) Parité exacte modèle complet `B0` vs `S1` (poids copiés)
    mdl_b0_ref = models["B0_UCLM"]
    mdl_s1_ref = models["S1_FastGDN"]
    assert isinstance(mdl_b0_ref, UCLMC193Model) and isinstance(mdl_s1_ref, FastGDNUCLMModel)
    mdl_s1_ref.load_state_dict(mdl_b0_ref.state_dict())
    ctx_raw = b"Dans ce dossier, bakooov renvoie vers demeeek. Archive: demeeek code kirot.\n"
    qry_raw = b"Question : vers quoi renvoie bakooov ? "
    seq_all = bytes_to_tensor(ctx_raw + qry_raw, dev)
    with torch.no_grad():
        o_b0 = mdl_b0_ref.score_bytes(seq_all, mdl_b0_ref.init_memory(1, dev), 2)
        o_s1 = mdl_s1_ref.score_bytes(seq_all, mdl_s1_ref.init_memory(1, dev), 2)
    b0_vs_s1_err = float((o_b0.logits - o_s1.logits).abs().max().item())
    assert b0_vs_s1_err < 1e-4, f"B0 vs S1 model err={b0_vs_s1_err}"

    # 4) Invariants stricts par modèle (`Kraft=1`, `causal_split`, future-leak `_forward_prose_train`, `bijection_256`)
    rng = np.random.default_rng(195)
    perm = [int(x) for x in rng.permutation(BYTE_VOCAB_SIZE)]
    inv_perm = [0] * BYTE_VOCAB_SIZE
    for old_b, new_b in enumerate(perm):
        inv_perm[new_b] = old_b
    perm_t = torch.tensor(perm, dtype=torch.long, device=dev)
    inv_t = torch.tensor(inv_perm, dtype=torch.long, device=dev)
    py5_perm = BoundedLODOPitmanYor(
        py5=CompactLODOPitmanYor.from_bytes(_permute_bytes(sample_train, perm), max_order=5),
        covered_bytes=bounded_py5.covered_bytes,
    )
    seq_p = bytes_to_tensor(_permute_bytes(ctx_raw + qry_raw, perm), dev)
    split_k = len(ctx_raw)

    per_model: dict[str, dict[str, float]] = {}
    xb_chk = torch.randint(0, BYTE_VOCAB_SIZE, (2, 128), dtype=torch.long, device=dev)
    p_chk_t, m_chk_t = bounded_py5.py5.predict_batch_readonly(
        xb_chk, (b"", b""), lodo_subtract=False
    )

    t_cut = 53
    xb_pert = xb_chk.clone()
    xb_pert[:, t_cut:] = (xb_pert[:, t_cut:] + 11) % BYTE_VOCAB_SIZE
    p_pert_t, m_pert_t = bounded_py5.py5.predict_batch_readonly(
        xb_pert, (b"", b""), lodo_subtract=False
    )

    for m_name, mdl in models.items():
        if isinstance(mdl, PatchUCLMModel):
            m_perm = PatchUCLMModel(
                s_width=s_width,
                n_enc_layers=n_enc_layers,
                py5_memory=py5_perm,
                mtp_k=4,
                use_mod=mdl.use_mod,
            ).to(dev)
            m_perm.load_state_dict(mdl.state_dict())
            with torch.no_grad():
                emb_orig = m_perm.uclm.emb.weight[:BYTE_VOCAB_SIZE].clone()
                bias_orig = m_perm.uclm.head_bias.clone()
                m_perm.uclm.emb.weight[:BYTE_VOCAB_SIZE].copy_(emb_orig[inv_t])
                m_perm.uclm.head_bias.copy_(bias_orig[inv_t])
            m_perm.eval()

            m0_u = mdl.init_memory(1, dev)
            out_full = mdl.score_bytes(seq_all, m0_u, n_loops=2)
            mk_u = mdl.ingest_context(seq_all[:, :split_k], m0_u, n_loops=2)
            out_sp = mdl.score_bytes(seq_all[:, split_k:], mk_u, n_loops=2)
            c_err = float((out_full.probs[:, split_k:] - out_sp.probs).abs().max().item())
            k_err = float((out_full.probs.sum(dim=-1) - 1.0).abs().max().item())

            out_p = m_perm.score_bytes(seq_p, m_perm.init_memory(1, dev), n_loops=2)
            bij_err = float((out_full.probs - out_p.probs[..., perm_t]).abs().max().item())

            zeros_num = torch.zeros(
                (1, int(seq_all.shape[1]), D_NUM), dtype=torch.float32, device=dev
            )
            o_num0 = mdl.score_bytes(seq_all, m0_u, n_loops=2, num_feats=zeros_num)
            num_zero_err = float((out_full.probs - o_num0.probs).abs().max().item())

            with torch.no_grad():
                lg_a, mtp_a = mdl._forward_prose_train(xb_chk, p_chk_t, m_chk_t, 2)
                lg_b, mtp_b = mdl._forward_prose_train(xb_pert, p_pert_t, m_pert_t, 2)
            train_leak = max(
                float((lg_a[:, :t_cut] - lg_b[:, :t_cut]).abs().max().item()),
                *[
                    float((a[:, :t_cut] - b[:, :t_cut]).abs().max().item())
                    for a, b in zip(mtp_a, mtp_b, strict=True)
                ],
            )
            patch_rate = mdl._last_patch_rate
            mod_rate = mdl._last_mod_rate
        else:
            m_perm_u = (
                FastGDNUCLMModel(
                    s_width=s_width,
                    n_enc_layers=n_enc_layers,
                    py5_memory=py5_perm.py5,
                    use_living_mem=True,
                    use_py5=True,
                    mtp_k=4,
                )
                if isinstance(mdl, FastGDNUCLMModel)
                else UCLMC193Model(
                    s_width=s_width,
                    n_enc_layers=n_enc_layers,
                    py5_memory=py5_perm.py5,
                    use_living_mem=True,
                    use_py5=True,
                    mtp_k=4,
                )
            ).to(dev)
            m_perm_u.load_state_dict(mdl.state_dict())
            with torch.no_grad():
                emb_orig = m_perm_u.emb.weight[:BYTE_VOCAB_SIZE].clone()
                bias_orig = m_perm_u.head_bias.clone()
                m_perm_u.emb.weight[:BYTE_VOCAB_SIZE].copy_(emb_orig[inv_t])
                m_perm_u.head_bias.copy_(bias_orig[inv_t])
            m_perm_u.eval()

            m0 = mdl.init_memory(1, dev)
            out_full_u = mdl.score_bytes(seq_all, m0, n_loops=2)
            mk = mdl.ingest_context(seq_all[:, :split_k], m0, n_loops=2)
            out_sp_u = mdl.score_bytes(seq_all[:, split_k:], mk, n_loops=2)
            c_err = float((out_full_u.probs[:, split_k:] - out_sp_u.probs).abs().max().item())
            k_err = float((out_full_u.probs.sum(dim=-1) - 1.0).abs().max().item())

            out_p_u = m_perm_u.score_bytes(seq_p, m_perm_u.init_memory(1, dev), n_loops=2)
            bij_err = float((out_full_u.probs - out_p_u.probs[..., perm_t]).abs().max().item())

            zeros_num = torch.zeros(
                (1, int(seq_all.shape[1]), D_NUM), dtype=torch.float32, device=dev
            )
            o_num0_u = mdl.score_bytes(seq_all, m0, n_loops=2, num_feats=zeros_num)
            num_zero_err = float((out_full_u.probs - o_num0_u.probs).abs().max().item())

            with torch.no_grad():
                lg_a, mtp_a = mdl._forward_prose_train(xb_chk, p_chk_t, m_chk_t, 2)
                lg_b, mtp_b = mdl._forward_prose_train(xb_pert, p_pert_t, m_pert_t, 2)
            train_leak = max(
                float((lg_a[:, :t_cut] - lg_b[:, :t_cut]).abs().max().item()),
                *[
                    float((a[:, :t_cut] - b[:, :t_cut]).abs().max().item())
                    for a, b in zip(mtp_a, mtp_b, strict=True)
                ],
            )
            patch_rate = 1.0
            mod_rate = 1.0

        assert c_err < 1e-4, f"{m_name} causal_split={c_err}"
        assert k_err < 1e-5, f"{m_name} kraft={k_err}"
        assert bij_err < 1e-5, f"{m_name} bijection_256={bij_err}"
        assert num_zero_err == 0.0, f"{m_name} num_zero_err={num_zero_err}"
        assert train_leak < 1e-4, f"{m_name} train_future_leak={train_leak}"
        per_model[m_name] = {
            "causal_split_err": round(c_err, 8),
            "kraft_err": round(k_err, 8),
            "bijection_256_err": round(bij_err, 8),
            "train_future_leak": round(train_leak, 8),
            "patch_rate": round(patch_rate, 4),
            "mod_rate": round(mod_rate, 4),
        }

    # 5) `torch._dynamo.explain` `[1, 0]` et `bf16` backward (`0 NaN`, gradient non nul partout)
    dynamo_rep: dict[str, tuple[int, int]] = {}
    bf16_rep: dict[str, dict[str, float]] = {}
    for m_name, mdl in models.items():
        mdl.train()
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=True):
            ex = dynamo.explain(mdl._forward_prose_train)(xb_chk, p_chk_t, m_chk_t, 2)
        assert ex.graph_count == 1 and ex.graph_break_count == 0, (
            f"{m_name} dynamo graph_count={ex.graph_count}, breaks={ex.graph_break_count}"
        )
        dynamo_rep[m_name] = (ex.graph_count, ex.graph_break_count)

        muon_p, adam_p, adam_g, _, _ = build_c193_param_groups(mdl, lr=1e-3, weight_decay=0.01)
        opt_m = Muon2D(muon_p, lr=1e-2, momentum=0.95, weight_decay=0.01)
        opt_a = torch.optim.AdamW(adam_g)
        opt_m.zero_grad(set_to_none=True)
        opt_a.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=True):
            if isinstance(mdl, PatchUCLMModel):
                lg, mtp, aux = mdl._forward_prose_train_core(xb_chk, p_chk_t, m_chk_t, 2)
                loss, _ = compute_mtp_loss_tensors(lg, mtp, xb_chk)
                loss = loss + aux
            else:
                lg, mtp = mdl._forward_prose_train(xb_chk, p_chk_t, m_chk_t, 2)
                loss, _ = compute_mtp_loss_tensors(lg, mtp, xb_chk)
        assert bool(torch.isfinite(loss).all().item())
        torch.autograd.backward(loss)

        sq_g = 0.0
        n_grad = 0
        for p_n, p in mdl.named_parameters():
            if p.requires_grad and p.grad is not None:
                assert bool(torch.isfinite(p.grad).all().item()), f"{m_name} NaN grad dans {p_n}"
                sq_g += float(p.grad.float().pow(2).sum().item())
                n_grad += 1
        if isinstance(mdl, PatchUCLMModel):
            assert (
                mdl.boundary_proj.weight.grad is not None
                and float(mdl.boundary_proj.weight.grad.abs().sum()) > 0.0
            )
            assert mdl.uclm.w_k1 is not None and mdl.uclm.w_k1.weight.grad is not None
            assert float(mdl.uclm.w_k1.weight.grad.abs().sum()) > 0.0
            if mdl.use_mod and mdl.mod_router is not None:
                assert (
                    mdl.mod_router.weight.grad is not None
                    and float(mdl.mod_router.weight.grad.abs().sum()) > 0.0
                )

        torch.nn.utils.clip_grad_norm_(adam_p, 1.0)
        torch.nn.utils.clip_grad_norm_(muon_p, 1.0)
        opt_m.step()
        opt_a.step()
        mdl.eval()
        bf16_rep[m_name] = {
            "loss": round(float(loss.item()), 4),
            "grad_norm": round(math.sqrt(sq_g), 4),
            "params_with_grad": float(n_grad),
        }

    n0_b0_s1_err = float(b0_vs_s1_err)
    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "s1_fp32_err": round(s1_fp32_err, 8),
        "s1_bf16_err": round(s1_bf16_err, 6),
        "s1_beta2_hostile_err": round(s1_beta2_err, 8),
        "b0_vs_s1_model_err": round(n0_b0_s1_err, 8),
        "iso_active_lt_2pct": iso_table,
        "per_model_invariants": per_model,
        "dynamo_explain_prose": dynamo_rep,
        "bf16_backward": bf16_rep,
    }


@torch.no_grad()
def _eval_patch_suite_a(
    mdl: UCLMC193Model | FastGDNUCLMModel | PatchUCLMModel,
    windows: Tensor,
    n_loops: int,
    device: torch.device,
) -> dict[str, float]:
    """Évalue la vraie compression `bpc` (`Kraft=1`) sur des fenêtres cachées."""
    if isinstance(mdl, PatchUCLMModel):
        return evaluate_suite_a_compression(mdl, windows, n_loops=n_loops, device=device)
    return evaluate_suite_a_compression(mdl, windows, n_loops=n_loops, device=device)


def run_iso_time_ablation(
    s_width: int = 64,
    n_enc_layers: int = 4,
    time_budget_s: float = 35.0,
    batch_size: int = 8,
    seq_len: int = 256,
    use_bf16: bool = False,
    seed: int = 195,
) -> dict[str, object]:
    """Exécute l'ablation 1-variable à la fois à iso-temps CPU strict (`B0 -> S1 -> S2 -> S3`)."""
    t0_all = time.perf_counter()
    dev = torch.device("cpu")
    print(
        f"=== C195 Ablations Vitesse/Architecture | S={s_width} L={n_enc_layers} "
        f"budget={time_budget_s:.1f}s/modèle B={batch_size} T={seq_len} ===",
        flush=True,
    )

    n0 = verify_c195_n0_invariants(s_width=s_width, n_enc_layers=n_enc_layers, device=dev)
    print(f"  N0 PASS ({n0['elapsed_s']}s)", flush=True)

    s1_micro = benchmark_s1_micro_kernels(s_widths=(256, 512), batch_size=2, seq_len=256, repeats=6)
    print(
        f"  S1 micro S=256 speedup fp32={s1_micro['S256']['speedup_schur_fp32']}x "
        f"bf16={s1_micro['S256']['speedup_schur_bf16']}x | "
        f"S=512 fp32={s1_micro['S512']['speedup_schur_fp32']}x "
        f"bf16={s1_micro['S512']['speedup_schur_bf16']}x",
        flush=True,
    )

    sampler = MultiDomainShardSampler(max_bytes_per_shard=2_000_000)
    bounded_py5 = BoundedLODOPitmanYor.fit_bounded(sampler, max_bytes=2_000_000, max_order=5)

    va_full = VALID_CORPUS_PATH.read_bytes()
    fr_val_win = _load_windows_from_bytes(va_full[:VAL_BYTE_CUTOFF], n_max=8)
    fr_test_win = _load_windows_from_bytes(va_full[VAL_BYTE_CUTOFF:], n_max=8)
    en_test_win = (
        _load_windows_from_bytes(WIKITEXT_TEST_PATH.read_bytes(), n_max=8)
        if WIKITEXT_TEST_PATH.exists()
        else None
    )

    # Initialisation cohérente : mêmes poids initiaux pour B0 et S1, S2/S3 avec patch/MoD
    torch.manual_seed(seed)
    m_b0 = UCLMC193Model(
        s_width=s_width,
        n_enc_layers=n_enc_layers,
        py5_memory=bounded_py5.py5,
        use_living_mem=True,
        use_py5=True,
        mtp_k=4,
    )
    m_s1 = FastGDNUCLMModel(
        s_width=s_width,
        n_enc_layers=n_enc_layers,
        py5_memory=bounded_py5.py5,
        use_living_mem=True,
        use_py5=True,
        mtp_k=4,
    )
    m_s1.load_state_dict(m_b0.state_dict())

    torch.manual_seed(seed)
    m_s2 = PatchUCLMModel(
        s_width=s_width, n_enc_layers=n_enc_layers, py5_memory=bounded_py5, mtp_k=4, use_mod=False
    )
    torch.manual_seed(seed)
    m_s3 = PatchUCLMModel(
        s_width=s_width, n_enc_layers=n_enc_layers, py5_memory=bounded_py5, mtp_k=4, use_mod=True
    )

    arena: dict[str, UCLMC193Model | FastGDNUCLMModel | PatchUCLMModel] = {
        "B0_UCLM": m_b0,
        "S1_FastGDN": m_s1,
        "S2_PatchUCLM": m_s2,
        "S3_MoDPatch": m_s3,
    }

    use_amp = use_bf16
    results: dict[str, dict[str, float]] = {}
    for m_name, mdl in arena.items():
        mdl.to(dev)
        mdl.eval()
        fr_before = _eval_patch_suite_a(mdl, fr_val_win, n_loops=2, device=dev)["bpc"]
        act_p, tot_p = count_active_and_total_params(mdl)

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        muon_p, adam_p, adam_g, _, _ = build_c193_param_groups(mdl, lr=3e-3, weight_decay=0.01)
        opt_m = Muon2D(muon_p, lr=0.015, momentum=0.95, weight_decay=0.01)
        opt_a = torch.optim.AdamW(adam_g)

        mdl.train()
        t_start = time.perf_counter()
        step = 0
        bytes_seen = 0
        last_step1_bpc = 8.0
        est_tot_steps = max(20, int(time_budget_s / 0.35))

        while (time.perf_counter() - t_start) < time_budget_s or step < 4:
            r_cur = resolve_loop_curriculum(step, max(step + 1, est_tot_steps))
            x_u8, sh_ids, sts = sampler.sample_batch(rng, batch_size, seq_len)
            p_np, m_np = bounded_py5.predict_prose_batch_np(x_u8, sh_ids, sts)
            xb = torch.from_numpy(x_u8.astype(np.int64)).to(dev)
            p_t = torch.from_numpy(p_np).to(dev)
            m_t = torch.from_numpy(m_np).to(dev)

            opt_m.zero_grad(set_to_none=True)
            opt_a.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                if isinstance(mdl, PatchUCLMModel):
                    lg, mtp, aux = mdl._forward_prose_train_core(xb, p_t, m_t, r_cur)
                    loss, step1 = compute_mtp_loss_tensors(lg, mtp, xb)
                    loss = loss + aux
                else:
                    lg, mtp = mdl._forward_prose_train(xb, p_t, m_t, r_cur)
                    loss, step1 = compute_mtp_loss_tensors(lg, mtp, xb)
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(adam_p, 1.0)
            torch.nn.utils.clip_grad_norm_(muon_p, 1.0)
            opt_m.step()
            opt_a.step()

            step += 1
            bytes_seen += batch_size * seq_len
            last_step1_bpc = float(step1.detach().item()) / math.log(2.0)

        elapsed = time.perf_counter() - t_start
        ms_per_step = 1000.0 * elapsed / float(step)
        bytes_per_s = float(bytes_seen) / max(1e-6, elapsed)

        mdl.eval()
        fr_val_after = _eval_patch_suite_a(mdl, fr_val_win, n_loops=2, device=dev)
        fr_test_after = _eval_patch_suite_a(mdl, fr_test_win, n_loops=2, device=dev)
        en_test_after = (
            _eval_patch_suite_a(mdl, en_test_win, n_loops=2, device=dev)
            if en_test_win is not None
            else {"bpc": 0.0, "ctx_sens": 0.0, "kraft_max_err": 0.0}
        )

        extra_rates: dict[str, float] = {}
        if isinstance(mdl, PatchUCLMModel):
            extra_rates = {
                "mean_patch_rate": round(mdl._last_patch_rate, 4),
                "mean_bytes_per_patch": round(1.0 / max(1e-4, mdl._last_patch_rate), 2),
                "mt_compute_ratio": round(mdl._last_patch_rate**2, 4),
                "mod_route_rate": round(mdl._last_mod_rate, 4),
            }

        row: dict[str, float] = {
            "active_params": float(act_p),
            "total_params": float(tot_p),
            "steps_in_budget": float(step),
            "bytes_seen": float(bytes_seen),
            "elapsed_s": round(elapsed, 2),
            "ms_per_step": round(ms_per_step, 2),
            "bytes_per_sec": round(bytes_per_s, 1),
            "final_train_bpc": round(last_step1_bpc, 4),
            "fr_val_bpc_before": round(fr_before, 4),
            "fr_val_bpc_after": round(fr_val_after["bpc"], 4),
            "fr_test_bpc": round(fr_test_after["bpc"], 4),
            "fr_test_ctx_sens": round(fr_test_after["ctx_sens"], 4),
            "en_wt103_test_bpc": round(en_test_after["bpc"], 4),
            "kraft_max_err": max(fr_test_after["kraft_max_err"], en_test_after["kraft_max_err"]),
            **extra_rates,
        }
        results[m_name] = row
        print(
            f"  [{m_name:13s}] steps={step:4d} ms/step={ms_per_step:6.1f} tok/s={bytes_per_s:7.1f} "
            f"val_fr={fr_val_after['bpc']:.4f} test_fr={fr_test_after['bpc']:.4f} "
            f"wt103={en_test_after['bpc']:.4f} {extra_rates}",
            flush=True,
        )

    # Verdicts objectifs KEEP / DROP (zéro complaisance)
    b0_row = results["B0_UCLM"]
    s1_row = results["S1_FastGDN"]
    s2_row = results["S2_PatchUCLM"]
    s3_row = results["S3_MoDPatch"]

    s1_bf16_speedup = float(s1_micro["S512"]["speedup_schur_bf16"])
    s1_cpu_gain = float(b0_row["bytes_per_sec"]) < float(s1_row["bytes_per_sec"])
    n0_b0_s1 = (
        float(n0["b0_vs_s1_model_err"])
        if isinstance(n0["b0_vs_s1_model_err"], (int, float))
        else 1.0
    )
    s1_verdict = "KEEP" if (s1_bf16_speedup > 1.0 or s1_cpu_gain) and n0_b0_s1 < 1e-4 else "DROP"
    s2_better_bpc = s2_row["fr_test_bpc"] <= s1_row["fr_test_bpc"]
    s2_faster = s2_row["bytes_per_sec"] > s1_row["bytes_per_sec"] * 1.1
    s2_verdict = "KEEP" if (s2_better_bpc and s2_faster) else "DROP"

    s3_beats_s2 = (
        s3_row["fr_test_bpc"] <= s2_row["fr_test_bpc"]
        and s3_row["bytes_per_sec"] > s2_row["bytes_per_sec"] * 1.05
    )
    s3_beats_b0 = (
        s3_row["fr_test_bpc"] <= b0_row["fr_test_bpc"]
        and s3_row["bytes_per_sec"] > b0_row["bytes_per_sec"] * 1.1
    )
    s3_verdict = "KEEP" if (s3_beats_s2 and s3_beats_b0) else "DROP"

    verdicts = {
        "S1_FastGDN": {
            "decision": s1_verdict,
            "reason": (
                f"Parite exacte ({n0_b0_s1:.2e}), 0 solve_triangular, "
                f"bf16 S=512 micro={s1_micro['S512']['speedup_schur_bf16']}x, "
                f"CPU full tok/s {s1_row['bytes_per_sec']} vs {b0_row['bytes_per_sec']}"
            ),
        },
        "S2_PatchUCLM": {
            "decision": s2_verdict,
            "reason": (
                f"iso-temps tok/s {s2_row['bytes_per_sec']} vs {s1_row['bytes_per_sec']}, "
                f"FR test bpc {s2_row['fr_test_bpc']} vs S1 {s1_row['fr_test_bpc']} / B0 {b0_row['fr_test_bpc']}, "
                f"WT103 {s2_row['en_wt103_test_bpc']} vs B0 {b0_row['en_wt103_test_bpc']}, "
                f"ctx_sens {s2_row['fr_test_ctx_sens']} vs B0 {b0_row['fr_test_ctx_sens']}"
            ),
        },
        "S3_MoDPatch": {
            "decision": s3_verdict,
            "reason": (
                f"iso-temps tok/s {s3_row['bytes_per_sec']} vs S2 {s2_row['bytes_per_sec']} / B0 {b0_row['bytes_per_sec']}, "
                f"FR test bpc {s3_row['fr_test_bpc']} vs S2 {s2_row['fr_test_bpc']} / B0 {b0_row['fr_test_bpc']}, "
                f"WT103 {s3_row['en_wt103_test_bpc']} vs S2 {s2_row['en_wt103_test_bpc']} / B0 {b0_row['en_wt103_test_bpc']}, "
                f"ctx_sens {s3_row['fr_test_ctx_sens']} vs B0 {b0_row['fr_test_ctx_sens']}, "
                f"mod_rate={s3_row['mod_route_rate']}"
            ),
        },
    }

    payload: dict[str, object] = {
        "experiment_id": "C195_ABLATION_SPEED_CPU",
        "elapsed_total_s": round(time.perf_counter() - t0_all, 2),
        "config": {
            "s_width": s_width,
            "n_enc_layers": n_enc_layers,
            "time_budget_s": time_budget_s,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "use_bf16": use_bf16,
            "seed": seed,
        },
        "n0_invariants": n0,
        "s1_micro_kernels": s1_micro,
        "iso_time_models": results,
        "verdicts": verdicts,
    }
    RESULTS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Résultats sauvegardés dans {RESULTS_OUT_PATH}", flush=True)
    print(json.dumps(verdicts, indent=2, ensure_ascii=False), flush=True)
    return payload


def main() -> None:
    """Point d'entrée CLI pour `C195` (`--n0-only` et ablations iso-temps CPU)."""
    parser = argparse.ArgumentParser(description="C195 — Lab d'ablations débit/architecture CPU")
    parser.add_argument("--n0-only", action="store_true", help="Vérifie uniquement `N0`")
    parser.add_argument("--s-width", type=int, default=64, help="Largeur S (défaut: 64)")
    parser.add_argument("--n-layers", type=int, default=4, help="Couches totales (défaut: 4)")
    parser.add_argument("--time-budget-s", type=float, default=35.0, help="Budget CPU/modèle (s)")
    parser.add_argument("--batch-size", type=int, default=8, help="Taille de lot (défaut: 8)")
    parser.add_argument("--seq-len", type=int, default=256, help="Longueur fenêtre (défaut: 256)")
    parser.add_argument("--bf16", action="store_true", help="Active autocast bf16")
    parser.add_argument("--seed", type=int, default=195, help="Graine (défaut: 195)")
    args = parser.parse_args()

    if args.n0_only:
        rep = verify_c195_n0_invariants(s_width=args.s_width, n_enc_layers=args.n_layers)
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
        return

    run_iso_time_ablation(
        s_width=args.s_width,
        n_enc_layers=args.n_layers,
        time_budget_s=args.time_budget_s,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        use_bf16=args.bf16,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
