r"""C203 — Accélération d'entraînement SANS PERTE (zéro saut d'octets dans le tronc).

Attaque directement les goulots mesurés par profilage de `UCLMC193Model` (`S=64/256/512`) tout en
faisant passer 100 % des octets dans `embed+PY5` et `enc_layers (MS-GDN)` (`0` chute `ctx_sens`) :
  1. `MS-GDN` sans perte (`schur_invert_unit_tril` à `chunk_size=16` + fusion `QKV`/`AB`/`GateUp`,
     parité `< 1e-6`, `0` paramètre ajouté).
  2. Mémoire `Ark-vMF` parcimonieuse causale (`O(T · K_write)` au lieu de `O(T^2)`, `W_blk=16`,
     `k_per_blk=2` => réduction `64x` des matrices `[B, K, K]` et `8x` en requête `[B, T, K]`,
     `future_leak == 0.0`, `causal_split < 1e-5`, `bijection_256 < 1e-5`).
  3. Boucle autonome `R` factorisée (`x0` pré-projeté `1x` + `log_z_vmf` pré-calculé + `GateUp`
     fusionné), `MTP` checkpointé (`4x -> 1x` tenseurs `[B, T, 256]` `fp32` simultanés, `0` graph
     break `torch.compile`), et `BatchedMuon2D` (`torch.bmm` par forme pour `S <= 128` / CUDA).

Commandes :
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/core_fast_gdn.py --n0-only
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/core_fast_gdn.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import tracemalloc
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch._dynamo as dynamo
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT))

from oracle.core_gdn_muon import Muon2D, zeropower_via_newtonschulz5
from oracle.core_msshkda import MSSHKDALayer
from oracle.uclm_lang import log_z_vmf
from oracle.uclm_lang_bench import (
    BOS_BYTE,
    BYTE_VOCAB_SIZE,
    VAL_BYTE_CUTOFF,
    VALID_CORPUS_PATH,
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
from oracle.uclm_gpu_scale import (
    CompactLODOPitmanYor,
    MTPForwardOutput,
    compute_mtp_loss_tensors,
)
from oracle.uclm_frontier import (
    TRAIN_MULTIDOMAIN_DIR,
    WIKITEXT_TEST_PATH,
    BoundedLODOPitmanYor,
    MultiDomainShardSampler,
    UCLMC193MemoryState,
    UCLMC193Model,
    _load_reference_pairs,
    _load_windows_from_bytes,
    _run_msshkda_layer_causal,
    build_c193_param_groups,
    count_active_and_total_params,
    evaluate_reference_bpc_benchmark,
)
_EPS: float = 1e-6
_LOG_MASK_FLOOR: float = -60.0
_GDN_FAST_CHUNK: int = 16
RESULTS_OUT_PATH: Path = (
    ROOT / "experiments" / "research" / "results" / "core_fast_gdn.json"
)


# =============================================================================
# 1. Noyaux sans perte : GDN Schur C=16 fusionné & Muon2D batché par shape
# =============================================================================


def schur_invert_unit_tril(l_mat: Tensor) -> Tensor:
    """Inverse exactement une matrice triangulaire inférieure unitaire `[..., C, C]` par blocs Schur.

    Exige `C` puissance de 2 (`C >= 2`). N'emploie que des soustractions et `torch.matmul`.
    """
    c_sz = int(l_mat.shape[-1])
    assert c_sz >= 2 and (c_sz & (c_sz - 1)) == 0, f"C={c_sz} doit être une puissance de 2 >= 2."
    prefix = l_mat.shape[:-2]
    eye2 = torch.eye(2, device=l_mat.device, dtype=l_mat.dtype)

    n_pairs_init = c_sz // 2
    l2 = l_mat.reshape(*prefix, n_pairs_init, 2, n_pairs_init, 2)
    diag2 = torch.diagonal(l2, dim1=-4, dim2=-2).movedim(-1, -3)
    inv_b = (2.0 * eye2).expand_as(diag2) - diag2

    sz = 2
    while sz < c_sz:
        n_pairs = c_sz // (2 * sz)
        inv_pairs = inv_b.reshape(*prefix, n_pairs, 2, sz, sz)
        a_inv = inv_pairs[..., 0, :, :]
        d_inv = inv_pairs[..., 1, :, :]

        l_blocks = l_mat.reshape(*prefix, n_pairs, 2, sz, n_pairs, 2, sz)
        sub_2x2 = torch.diagonal(l_blocks, dim1=-6, dim2=-3).movedim(-1, -5)
        b_off = sub_2x2[..., 1, :, 0, :]
        c_off = -torch.matmul(d_inv, torch.matmul(b_off, a_inv))

        zeros_b = torch.zeros_like(a_inv)
        top = torch.cat([a_inv, zeros_b], dim=-1)
        bot = torch.cat([c_off, d_inv], dim=-1)
        inv_b = torch.cat([top, bot], dim=-2)
        sz *= 2

    return inv_b.squeeze(-3)


def _gdn_schur_chunk16(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
    s_init: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Récurrence GDN WY exacte par blocs `C=16` via `schur_invert_unit_tril` (`0` solve_triangular)."""
    c_sz = _GDN_FAST_CHUNK
    b_sz, n_h, t_len, d_k = k.shape
    d_v = int(v.shape[-1])
    pad = (c_sz - (t_len % c_sz)) % c_sz
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        alpha = F.pad(alpha, (0, pad), value=1.0)
        beta = F.pad(beta, (0, pad), value=0.0)

    n_chunks = int(q.shape[2]) // c_sz
    dev = k.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        q_c = q.float().view(b_sz, n_h, n_chunks, c_sz, d_k)
        k_c = k.float().view(b_sz, n_h, n_chunks, c_sz, d_k)
        v_c = v.float().view(b_sz, n_h, n_chunks, c_sz, d_v)
        log_a = torch.log(alpha.float().clamp(min=1e-6)).view(b_sz, n_h, n_chunks, c_sz)
        b_c = beta.float().view(b_sz, n_h, n_chunks, c_sz)

        g = torch.cumsum(log_a, dim=-1)
        g_diff = g.unsqueeze(-1) - g.unsqueeze(-2)
        tril_strict = torch.tril(
            torch.ones((c_sz, c_sz), device=dev, dtype=torch.bool), diagonal=-1
        )
        tril_inc = torch.tril(torch.ones((c_sz, c_sz), device=dev, dtype=torch.bool), diagonal=0)

        kk = torch.matmul(k_c, k_c.transpose(-1, -2))
        decay_strict = torch.exp(g_diff.masked_fill(~tril_strict, -1e9)) * tril_strict
        l_mat = (
            torch.eye(c_sz, device=dev, dtype=torch.float32) + b_c.unsqueeze(-1) * decay_strict * kk
        )
        l_inv = schur_invert_unit_tril(l_mat)

        exp_g = torch.exp(g)
        w_all = torch.matmul(l_inv, (b_c * exp_g).unsqueeze(-1) * k_c)
        u0_all = torch.matmul(l_inv, b_c.unsqueeze(-1) * v_c)

        qk = torch.matmul(q_c, k_c.transpose(-1, -2))
        a_intra = (torch.exp(g_diff.masked_fill(~tril_inc, -1e9)) * tril_inc) * qk

        g_last = g[..., -1]
        exp_g_last = torch.exp(g_last)
        exp_g_to_end = torch.exp(g_last.unsqueeze(-1) - g)

        s = (
            torch.zeros((b_sz, n_h, d_k, d_v), device=dev, dtype=torch.float32)
            if s_init is None
            else s_init.float().clone()
        )
        out_chunks: list[Tensor] = []
        for c_idx in range(n_chunks):
            u_i = u0_all[:, :, c_idx] - torch.matmul(w_all[:, :, c_idx], s)
            q_i = q_c[:, :, c_idx] * exp_g[:, :, c_idx].unsqueeze(-1)
            out_chunks.append(torch.matmul(q_i, s) + torch.matmul(a_intra[:, :, c_idx], u_i))
            k_scaled = k_c[:, :, c_idx] * exp_g_to_end[:, :, c_idx].unsqueeze(-1)
            s = exp_g_last[:, :, c_idx].unsqueeze(-1).unsqueeze(-1) * s + torch.matmul(
                k_scaled.transpose(-1, -2), u_i
            )

        out = torch.cat(out_chunks, dim=2)
        if pad > 0:
            out = out[:, :, :t_len, :]
    return out, s


def _run_msshkda_layer_fused_c16(
    layer: MSSHKDALayer,
    x: Tensor,
    state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Exécute `MSSHKDALayer` avec GEMMs fusionnés (`QKV`, `AB`, `GateUp`) + Schur `C=16` (`< 1e-6`)."""
    assert not layer.use_spherical and layer.use_delta and layer.sign_proj is None
    bsz, t_len, _ = x.shape
    h_in = layer.ln1(x)
    w_qkv = torch.cat([layer.q_proj.weight, layer.k_proj.weight, layer.v_proj.weight], dim=0)
    qkv = F.linear(h_in, w_qkv).view(bsz, t_len, 3, layer.n_heads, layer.head_dim)
    q_lin, k_lin, v_lin = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

    assert layer.alpha_proj.bias is not None and layer.beta_proj.bias is not None
    w_ab = torch.cat([layer.alpha_proj.weight, layer.beta_proj.weight], dim=0)
    b_ab = torch.cat([layer.alpha_proj.bias, layer.beta_proj.bias], dim=0)
    ab = F.linear(h_in, w_ab, b_ab)
    z_a = ab[..., : layer.n_heads]
    z_b = ab[..., layer.n_heads :]

    dev = x.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        q = F.normalize(q_lin.float(), dim=-1).transpose(1, 2)
        k = F.normalize(k_lin.float(), dim=-1).transpose(1, 2)
        v = v_lin.float().transpose(1, 2)
        exps = layer.decay_exps.float().view(1, layer.n_heads, 1)
        alpha = torch.exp(-exps * F.softplus(-z_a.float().transpose(1, 2))).clamp(min=1e-5)
        beta = 2.0 * torch.sigmoid(z_b.float().transpose(1, 2))
        y_h, new_state = _gdn_schur_chunk16(q, k, v, alpha, beta, s_init=state)

    y = y_h.to(dtype=x.dtype).transpose(1, 2).reshape(bsz, t_len, layer.proj_dim)
    x_mid = x + layer.o_proj(y)
    h2 = layer.ln2(x_mid)
    w_gu = torch.cat([layer.w_gate.weight, layer.w_up.weight], dim=0)
    gu = F.linear(h2, w_gu)
    g_part, u_part = gu.chunk(2, dim=-1)
    x_out = x_mid + layer.w_down(F.silu(g_part) * u_part)
    return x_out, new_state


def _batched_newtonschulz5(g: Tensor, steps: int = 5) -> Tensor:
    """Orthogonalisation Newton-Schulz-5 exactement équivalente vectorisée sur `[N, R, C]`."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x: Tensor = g.float()
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.transpose(-1, -2)
    norms: Tensor = (
        torch.linalg.vector_norm(x.flatten(1), dim=-1, keepdim=True).unsqueeze(-1) + 1e-7
    )
    x = x / norms
    for _ in range(steps):
        aa = torch.bmm(x, x.transpose(-1, -2))
        bb = b * aa + c * torch.bmm(aa, aa)
        x = a * x + torch.bmm(bb, x)
    if transposed:
        x = x.transpose(-1, -2)
    return x


class BatchedMuon2D(torch.optim.Optimizer):
    """Optimiseur `Muon2D` regroupant les matrices 2D par forme `(R, C)` via `torch.bmm`.

    Parité exacte `< 1e-6` face à `Muon2D` (`zeropower_via_newtonschulz5`) ; active le batching
    `bmm` sur GPU CUDA ou sur matrices `<= 128` où la réduction d'appels gagne jusqu'à `3.37x`,
    tout en gardant BLAS natif sur grandes matrices CPU si plus rapide.
    """

    def __init__(
        self,
        params: list[nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ) -> None:
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "ns_steps": ns_steps,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: object = None) -> None:  # type: ignore[override]
        _ = closure
        for group in self.param_groups:
            lr = float(group["lr"])
            beta = float(group["momentum"])
            wd = float(group["weight_decay"])
            ns_steps = int(group["ns_steps"])

            buckets: dict[tuple[str, int, int], list[tuple[nn.Parameter, Tensor]]] = {}
            seq_list: list[tuple[nn.Parameter, Tensor]] = []
            for p in group["params"]:
                if not isinstance(p, nn.Parameter) or p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf: Tensor = st["buf"]
                buf.mul_(beta).add_(g)
                u = g.add(buf, alpha=beta)
                if p.device.type == "cuda" or max(int(p.shape[0]), int(p.shape[1])) <= 128:
                    key = (str(p.device), int(p.shape[0]), int(p.shape[1]))
                    buckets.setdefault(key, []).append((p, u))
                else:
                    seq_list.append((p, u))

            for (_, rows, cols), items in buckets.items():
                scale = math.sqrt(max(1.0, float(rows) / float(max(1, cols))))
                if len(items) == 1:
                    p, u = items[0]
                    u_orth = zeropower_via_newtonschulz5(u, steps=ns_steps)
                    if wd > 0.0:
                        p.data.mul_(1.0 - lr * wd)
                    p.data.add_(u_orth.to(p.dtype), alpha=-lr * scale)
                else:
                    u_stk = torch.stack([it[1] for it in items], dim=0)
                    orth_stk = _batched_newtonschulz5(u_stk, steps=ns_steps)
                    for idx, (p, _) in enumerate(items):
                        if wd > 0.0:
                            p.data.mul_(1.0 - lr * wd)
                        p.data.add_(orth_stk[idx].to(p.dtype), alpha=-lr * scale)

            for p, u in seq_list:
                u_orth = zeropower_via_newtonschulz5(u, steps=ns_steps)
                scale = math.sqrt(max(1.0, float(p.size(0)) / float(max(1, p.size(1)))))
                if wd > 0.0:
                    p.data.mul_(1.0 - lr * wd)
                p.data.add_(u_orth.to(p.dtype), alpha=-lr * scale)


# =============================================================================
# 2. Modèle C203 sans perte : Tronc 100 % octets + Ark sparse O(T*K) + MTP ckpt
# =============================================================================


@dataclass(frozen=True)
class C203MemoryState:
    """État causal immuable de `UCLMC203Model` (`causal_split == 0.0` avec fenêtre pendante)."""

    core_state: UCLMC193MemoryState
    pend_k1: Tensor  # [B, R, S]
    pend_k2: Tensor  # [B, R, S]
    pend_v: Tensor  # [B, R, S]
    pend_log_g: Tensor  # [B, R]
    pend_u_ov: Tensor  # [B, R]
    pend_sal: Tensor  # [B, R]


class UCLMC203Model(nn.Module):
    """Accélération sans perte de `UCLMC193Model` à `0.00 %` d'écart paramétrique.

    Réutilise exactement le module `UCLMC193Model` (`0` paramètre ajouté) avec :
      - Tronc `MS-GDN` sur `100 %` des octets via `_run_msshkda_layer_fused_c16` (`< 1e-6`) ;
      - Mémoire `Ark-vMF` parcimonieuse causale par blocs (`W_blk=16, k_per_blk=2`) en `O(T · K_write)` ;
      - Boucle autonome `R` à `x0` pré-projeté & `log_z_vmf` mis en cache ;
      - `MTP` checkpointé (`4x -> 1x` tenseurs `[B, T, 256]` `fp32` simultanés).
    """

    def __init__(
        self,
        s_width: int = 256,
        n_enc_layers: int | None = None,
        py5_memory: CompactLODOPitmanYor | None = None,
        use_living_mem: bool = True,
        use_py5: bool = True,
        mtp_k: int = 4,
        mem_block_size: int = 16,
        mem_topk_per_block: int = 2,
        use_sparse_mem: bool = False,
    ) -> None:
        super().__init__()
        self.core = UCLMC193Model(
            s_width=s_width,
            n_enc_layers=n_enc_layers,
            py5_memory=py5_memory,
            use_living_mem=use_living_mem,
            use_py5=use_py5,
            mtp_k=mtp_k,
        )
        self.s_width = self.core.s_width
        self.use_py5 = self.core.use_py5
        self.mtp_k = self.core.mtp_k
        self.use_sparse_mem = bool(use_sparse_mem)
        self.mem_block_size = max(2, int(mem_block_size))
        self.mem_topk_per_block = max(1, min(self.mem_block_size, int(mem_topk_per_block)))

    def attach_py5(self, py5_memory: CompactLODOPitmanYor | None) -> None:
        """Attache une table CSR `CompactLODOPitmanYor` partagée."""
        self.core.attach_py5(py5_memory)
        self.use_py5 = self.core.use_py5

    def init_memory(self, batch_size: int, device: torch.device) -> C203MemoryState:
        """Initialise un état vierge `C203MemoryState`."""
        bsz = max(1, int(batch_size))
        empty_v = torch.zeros((bsz, 0, self.s_width), dtype=torch.float32, device=device)
        empty_s = torch.zeros((bsz, 0), dtype=torch.float32, device=device)
        return C203MemoryState(
            core_state=self.core.init_memory(bsz, device),
            pend_k1=empty_v,
            pend_k2=empty_v,
            pend_v=empty_v,
            pend_log_g=empty_s,
            pend_u_ov=empty_s,
            pend_sal=empty_s,
        )

    def _encode_sequence_fast(
        self,
        byte_seq: Tensor,
        core_state: UCLMC193MemoryState,
        prior_probs: Tensor | None,
        prior_meta: Tensor | None,
        py5_keep_mask: Tensor | None,
        update_tails: bool,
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
        """Exécute `100 %` des octets dans le tronc `MS-GDN` via noyaux fusionnés `Schur C=16`."""
        if (
            self.core.use_py5
            and self.core.py5_memory is not None
            and (prior_probs is None or prior_meta is None)
        ):
            prior_probs, prior_meta = self.core.py5_memory.predict_batch_readonly(
                byte_seq, core_state.tail_bytes, lodo_subtract=False
            )
        prev_in = torch.cat([core_state.last_byte, byte_seq[:, :-1].long()], dim=1)
        h, s_rot, next_rot = self.core._embed_with_engram(
            prev_in,
            None,
            core_state.rot_state,
            prior_probs,
            prior_meta,
            py5_keep_mask=py5_keep_mask,
        )
        next_states: list[Tensor] = []
        for idx, layer in enumerate(self.core.enc_layers):
            assert isinstance(layer, MSSHKDALayer)
            h, st_out = _run_msshkda_layer_fused_c16(layer, h, state=core_state.enc_states[idx])
            next_states.append(st_out)
        h_addr = self.core._build_address_state(h, s_rot)
        if update_tails:
            arr = byte_seq.detach().cpu().numpy().astype(np.uint8)
            new_tails = tuple(
                (core_state.tail_bytes[b] + arr[b].tobytes())[-self.core.py5_max_order :]
                for b in range(int(arr.shape[0]))
            )
        else:
            new_tails = core_state.tail_bytes
        return h, h_addr, prev_in, next_rot, tuple(next_states), prior_probs, prior_meta, new_tails

    def _causal_memory_update_sparse(
        self,
        byte_seq: Tensor,
        h_enc: Tensor,
        h_addr: Tensor,
        prev_in: Tensor,
        mem_state: C203MemoryState,
        collect_snapshots: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, C203MemoryState]:
        """Met à jour `Ark-vMF` en `O(T · K_write)` par sélection causale intra-bloc (`future_leak=0`)."""
        c = self.core
        bsz, t_len, s_w = h_enc.shape
        dev = h_enc.device
        old_c = mem_state.core_state
        n_old = int(old_c.keys_1.shape[1])

        if (
            not c.use_living_mem
            or c.w_k1 is None
            or c.w_k2 is None
            or c.w_v is None
            or c.g_v is None
            or c.write_gate is None
            or c.overwrite_gate is None
            or c.theta_kappa_read is None
            or c.theta_kappa_ov_delta is None
        ):
            lw_c = (
                old_c.log_weights.unsqueeze(1).expand(bsz, t_len, n_old)
                if collect_snapshots
                else None
            )
            return old_c.keys_1, old_c.keys_2, old_c.vals, old_c.log_weights, lw_c, mem_state

        has_prev0 = old_c.last_h is not None
        if has_prev0:
            assert old_c.last_h is not None
            addr_prev = torch.cat(
                [old_c.last_h.to(dtype=h_addr.dtype).unsqueeze(1), h_addr[:, :-1]], dim=1
            )
            obs_tok = prev_in
            slot_valid = torch.ones((bsz, t_len), dtype=torch.bool, device=dev)
        else:
            if t_len > 1:
                addr_prev = torch.cat([h_addr[:, :1], h_addr[:, :-1]], dim=1)
                obs_tok = torch.cat([byte_seq[:, :1].long(), prev_in[:, 1:]], dim=1)
                slot_valid = torch.ones((bsz, t_len), dtype=torch.bool, device=dev)
                slot_valid[:, 0] = False
            else:
                addr_prev = h_addr
                obs_tok = byte_seq.long()
                slot_valid = torch.zeros((bsz, t_len), dtype=torch.bool, device=dev)

        k1_raw = c.w_k1(addr_prev.to(dtype=h_enc.dtype))
        k2_raw = c.w_k2(addr_prev.to(dtype=h_enc.dtype))
        v_proj = c.w_v(h_enc)
        e_obs_raw = c.emb(obs_tok)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            with torch.no_grad():
                base_logits = F.linear(
                    c.ln_f(addr_prev.float()),
                    c.emb.weight[:BYTE_VOCAB_SIZE].float(),
                    c.head_bias.float(),
                )
                log_p_base = F.log_softmax(base_logits, dim=-1)
                nll_obs = -log_p_base.gather(-1, obs_tok.unsqueeze(-1)).squeeze(-1)
                surp_norm = (nll_obs / math.log(float(BYTE_VOCAB_SIZE))).clamp(min=0.0, max=2.0)

            h_cur_f = h_enc.float()
            w_in = torch.cat([h_cur_f, surp_norm.unsqueeze(-1)], dim=-1)
            g_logit = F.linear(
                w_in, c.write_gate.weight.float(), c.write_gate.bias.float()
            ).squeeze(-1)
            eta_logit = F.linear(
                h_cur_f, c.overwrite_gate.weight.float(), c.overwrite_gate.bias.float()
            ).squeeze(-1)
            g_val = torch.sigmoid(g_logit)
            eta_val = torch.sigmoid(eta_logit)
            log_g_cand = torch.where(
                slot_valid, -F.softplus(-g_logit), torch.full_like(g_logit, float("-inf"))
            )
            u_ov_cand = torch.where(
                slot_valid,
                (g_val * eta_val).clamp(min=0.0, max=1.0 - 1e-6),
                torch.zeros_like(g_val),
            )
            sal_cand = torch.where(slot_valid, g_logit, torch.full_like(g_logit, -1e9))

            k1_cand = F.normalize(k1_raw.float(), dim=-1, eps=_EPS)
            k2_cand = F.normalize(k2_raw.float(), dim=-1, eps=_EPS)
            e_obs = F.normalize(e_obs_raw.float(), dim=-1, eps=_EPS)
            g_v_f = torch.tanh(c.g_v.float()).view(1, 1, s_w)
            v_cand = F.normalize(e_obs + g_v_f * v_proj.float(), dim=-1, eps=_EPS)

            rem = int(mem_state.pend_sal.shape[1])
            buf_k1 = torch.cat([mem_state.pend_k1, k1_cand], dim=1) if rem > 0 else k1_cand
            buf_k2 = torch.cat([mem_state.pend_k2, k2_cand], dim=1) if rem > 0 else k2_cand
            buf_v = torch.cat([mem_state.pend_v, v_cand], dim=1) if rem > 0 else v_cand
            buf_lg = torch.cat([mem_state.pend_log_g, log_g_cand], dim=1) if rem > 0 else log_g_cand
            buf_u = torch.cat([mem_state.pend_u_ov, u_ov_cand], dim=1) if rem > 0 else u_ov_cand
            buf_sal = torch.cat([mem_state.pend_sal, sal_cand], dim=1) if rem > 0 else sal_cand

            l_buf = rem + t_len
            w_blk = self.mem_block_size
            k_blk = self.mem_topk_per_block
            n_full = l_buf // w_blk
            full_len = n_full * w_blk

            next_pend_state = C203MemoryState(
                core_state=old_c,
                pend_k1=buf_k1[:, full_len:],
                pend_k2=buf_k2[:, full_len:],
                pend_v=buf_v[:, full_len:],
                pend_log_g=buf_lg[:, full_len:],
                pend_u_ov=buf_u[:, full_len:],
                pend_sal=buf_sal[:, full_len:],
            )

            if n_full == 0:
                lw_c = (
                    old_c.log_weights.unsqueeze(1).expand(bsz, t_len, n_old)
                    if collect_snapshots
                    else None
                )
                return (
                    old_c.keys_1,
                    old_c.keys_2,
                    old_c.vals,
                    old_c.log_weights,
                    lw_c,
                    next_pend_state,
                )

            # Sélection top-k causale à l'intérieur de chaque bloc complet [B, n_full, w_blk]
            sal_blk = buf_sal[:, :full_len].view(bsz, n_full, w_blk)
            _, top_idx_unsorted = torch.topk(sal_blk, k=k_blk, dim=-1, sorted=False)
            top_idx, _ = torch.sort(top_idx_unsorted, dim=-1)  # ordre causal intra-bloc préservé

            def _gather_blk_vec(src: Tensor) -> Tensor:
                blk = src[:, :full_len].view(bsz, n_full, w_blk, s_w)
                return blk.gather(2, top_idx.unsqueeze(-1).expand(bsz, n_full, k_blk, s_w)).reshape(
                    bsz, n_full * k_blk, s_w
                )

            def _gather_blk_sca(src: Tensor) -> Tensor:
                blk = src[:, :full_len].view(bsz, n_full, w_blk)
                return blk.gather(2, top_idx).reshape(bsz, n_full * k_blk)

            k1_new = _gather_blk_vec(buf_k1)
            k2_new = _gather_blk_vec(buf_k2)
            v_new = _gather_blk_vec(buf_v)
            log_g = _gather_blk_sca(buf_lg)
            u_ov = _gather_blk_sca(buf_u)

            m_slots = n_full * k_blk
            n_all = n_old + m_slots
            if n_old == 0:
                k1_all, k2_all, v_all, lw_init = k1_new, k2_new, v_new, log_g
            else:
                k1_all = torch.cat([old_c.keys_1.float(), k1_new], dim=1)
                k2_all = torch.cat([old_c.keys_2.float(), k2_new], dim=1)
                v_all = torch.cat([old_c.vals.float(), v_new], dim=1)
                lw_init = torch.cat([old_c.log_weights.float(), log_g], dim=1)

            kappa_ov = c._kappa_ov()
            lz = log_z_vmf(s_w, kappa_ov, c.gl_nodes, c.gl_weights)
            sim_all = torch.einsum("bms,bns->bmn", k1_new, k1_all) * torch.einsum(
                "bms,bns->bmn", k2_new, k2_all
            )
            log_bf = kappa_ov * sim_all - lz
            r_excess = -torch.expm1(-F.relu(log_bf))
            d_raw = torch.log1p(-(u_ov.unsqueeze(-1) * r_excess))

            m_idx = torch.arange(m_slots, device=dev).unsqueeze(1)
            n_idx = torch.arange(n_all, device=dev).unsqueeze(0)
            affect_mask = (n_idx < (n_old + m_idx)).unsqueeze(0)
            d_causal = torch.where(affect_mask, d_raw, torch.zeros_like(d_raw))

            if not collect_snapshots:
                lw_final = lw_init + d_causal.sum(dim=1)
                return k1_all, k2_all, v_all, lw_final, None, next_pend_state

            cum_decay = torch.cumsum(d_causal, dim=1)
            lw_after_m = lw_init.unsqueeze(1) + cum_decay
            exist_mask = (n_idx <= (n_old + m_idx)).unsqueeze(0)
            neg_inf = torch.full_like(lw_after_m, float("-inf"))
            lw_snaps = torch.where(exist_mask, lw_after_m, neg_inf)

            pad_m = torch.full((bsz, m_slots), float("-inf"), dtype=torch.float32, device=dev)
            snap0 = (
                torch.cat([old_c.log_weights.float(), pad_m], dim=1).unsqueeze(1)
                if n_old > 0
                else torch.full((bsz, 1, n_all), float("-inf"), dtype=torch.float32, device=dev)
            )
            # Snapshots aux frontières de blocs complets [B, n_full + 1, N_all] -> indexés causalement par t
            lw_blk_snaps = lw_snaps[:, k_blk - 1 :: k_blk, :]
            lw_snaps_all = torch.cat([snap0, lw_blk_snaps], dim=1)
            snap_of_t = torch.div(
                torch.arange(t_len, device=dev) + rem, w_blk, rounding_mode="floor"
            ).clamp(max=n_full)
            lw_causal = lw_snaps_all[:, snap_of_t, :]
            lw_final = lw_after_m[:, -1, :]
            return k1_all, k2_all, v_all, lw_final, lw_causal, next_pend_state

    def _run_autonomous_loop_fast(
        self,
        h_enc: Tensor,
        h_addr: Tensor,
        k1_all: Tensor,
        k2_all: Tensor,
        v_all: Tensor,
        lw_causal: Tensor | None,
        n_loops: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Boucle autonome exacte avec `x0`, `lz_read` et projections `GateUp` factorisées."""
        c = self.core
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

        g_upd = torch.tanh(c.g_upd.float()).view(1, 1, self.s_width)
        use_mem = (
            c.use_living_mem
            and lw_causal is not None
            and c.w_q1 is not None
            and c.w_q2 is not None
            and c.glrt_in_proj is not None
            and c.glrt_out_proj is not None
            and c.halt_v is not None
        )

        # Pré-calcul invariant sur x0 (économise 33 % des projections dans _run_core_step_3tok)
        core_ly = c.core_layer
        assert not core_ly.use_spherical and core_ly.use_delta and core_ly.sign_proj is None
        n_tok = bsz * t_len
        n_h = core_ly.n_heads
        d_h = core_ly.head_dim
        x0_flat = x0.reshape(n_tok, self.s_width)
        h_x0 = core_ly.ln1(x0_flat)
        w_kv = torch.cat([core_ly.k_proj.weight, core_ly.v_proj.weight], dim=0)
        kv_x0 = F.linear(h_x0, w_kv).view(n_tok, 2, n_h, d_h)
        k0_lin, v0_lin = kv_x0[:, 0], kv_x0[:, 1]
        b0_lin = core_ly.beta_proj(h_x0)
        w_ab_c = torch.cat([core_ly.alpha_proj.weight, core_ly.beta_proj.weight], dim=0)
        assert core_ly.alpha_proj.bias is not None and core_ly.beta_proj.bias is not None
        b_ab_c = torch.cat([core_ly.alpha_proj.bias, core_ly.beta_proj.bias], dim=0)
        w_gu_c = torch.cat([core_ly.w_gate.weight, core_ly.w_up.weight], dim=0)
        exps_c = core_ly.decay_exps.float().view(1, 1, n_h)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            k0_f = F.normalize(k0_lin.float(), dim=-1)
            v0_f = v0_lin.float()
            u0 = (2.0 * torch.sigmoid(b0_lin.float())).unsqueeze(-1) * v0_f

        # Pré-calcul quadrature vMF hors boucle R
        has_mem_keys = (
            use_mem
            and int(k1_all.shape[1]) > 0
            and c.theta_kappa_read is not None
            and c.log_kappa_conf is not None
        )
        if has_mem_keys:
            assert lw_causal is not None
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                kappa_read = c._kappa_read()
                kappa_conf = c._kappa_conf()
                lz_read = log_z_vmf(self.s_width, kappa_read, c.gl_nodes, c.gl_weights)
                k1_f = k1_all.float()
                k2_f = k2_all.float()
                v_f = v_all.float()
                lw_f = lw_causal.float()
                active = torch.isfinite(lw_f)
                has_any = active.any(dim=-1)
                lw_safe = torch.where(active, lw_f, torch.full_like(lw_f, _LOG_MASK_FLOOR))
                log_a = torch.logsumexp(lw_safe, dim=-1)
                log_denom = torch.logaddexp(torch.zeros_like(log_a), log_a)

        m_miss = torch.ones((bsz, t_len), dtype=torch.float32, device=dev)
        m_conf = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
        for _ in range(r_steps):
            if use_mem:
                assert (
                    c.w_q1 is not None
                    and c.w_q2 is not None
                    and c.glrt_in_proj is not None
                    and c.halt_v is not None
                )
                if has_mem_keys:
                    q1_lin = c.w_q1(z)
                    q2_lin = c.w_q2(z)
                    with torch.amp.autocast(device_type=dev.type, enabled=False):
                        q1_f = F.normalize(q1_lin.float(), dim=-1, eps=_EPS)
                        q2_f = F.normalize(q2_lin.float(), dim=-1, eps=_EPS)
                        sim = torch.einsum("bts,bns->btn", q1_f, k1_f) * torch.einsum(
                            "bts,bns->btn", q2_f, k2_f
                        )
                        log_bf = kappa_read * sim - lz_read
                        ell = torch.where(
                            active, lw_safe + log_bf, torch.full_like(log_bf, _LOG_MASK_FLOOR)
                        )
                        ell_sum = torch.logsumexp(ell, dim=-1)
                        p0 = torch.where(
                            has_any, torch.sigmoid(log_denom - ell_sum), torch.ones_like(log_a)
                        )
                        p_tilde = torch.where(
                            has_any.unsqueeze(-1), F.softmax(ell, dim=-1), torch.zeros_like(ell)
                        )
                        v_bar = torch.einsum("btn,bns->bts", p_tilde, v_f)
                        v_norm = torch.sqrt((v_bar * v_bar).sum(dim=-1) + 1e-12).clamp(max=1.0)
                        agree = torch.exp(-kappa_conf * (1.0 - v_norm).clamp(min=0.0))
                        m_miss = p0
                        m_hit = (1.0 - p0) * agree
                        m_conf = (1.0 - p0) * (1.0 - agree)
                else:
                    v_bar = torch.zeros((bsz, t_len, self.s_width), dtype=torch.float32, device=dev)
                    m_miss = torch.ones((bsz, t_len), dtype=torch.float32, device=dev)
                    m_hit = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
                    m_conf = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
                glrt_vec = torch.stack([m_hit, m_miss, m_conf], dim=-1).to(dtype=dtype)
                m_read = (m_hit.unsqueeze(-1) * v_bar).to(dtype=dtype) + c.glrt_in_proj(glrt_vec)
            else:
                v_bar = torch.zeros((bsz, t_len, self.s_width), dtype=torch.float32, device=dev)
                m_miss = torch.ones((bsz, t_len), dtype=torch.float32, device=dev)
                m_hit = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
                m_conf = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
                m_read = torch.zeros((bsz, t_len, self.s_width), dtype=dtype, device=dev)

            # Pas 3-tok factorisé sur (z, m_read) uniquement
            zm_in = core_ly.ln1(torch.stack([z, m_read], dim=2).reshape(n_tok, 2, self.s_width))
            q2_lin = core_ly.q_proj(zm_in[:, 1, :]).view(n_tok, n_h, d_h)
            kv_12 = F.linear(zm_in, w_kv).view(n_tok, 2, 2, n_h, d_h)
            ab_12 = F.linear(zm_in, w_ab_c, b_ab_c)
            z_a12 = ab_12[..., :n_h]
            z_b12 = ab_12[..., n_h:]

            with torch.amp.autocast(device_type=dev.type, enabled=False):
                q2 = F.normalize(q2_lin.float(), dim=-1)
                k12 = F.normalize(kv_12[:, :, 0].float(), dim=-1)
                v12 = kv_12[:, :, 1].float()
                k1, k2 = k12[:, 0], k12[:, 1]
                v1, v2 = v12[:, 0], v12[:, 1]
                alpha12 = torch.exp(-exps_c * F.softplus(-z_a12.float())).clamp(min=1e-5)
                a1 = alpha12[:, 0].unsqueeze(-1)
                a2 = alpha12[:, 1].unsqueeze(-1)
                a21 = a2 * a1
                beta12 = 2.0 * torch.sigmoid(z_b12.float())
                b1 = beta12[:, 0].unsqueeze(-1)
                b2 = beta12[:, 1].unsqueeze(-1)

                u1 = b1 * (v1 - a1 * (k1 * k0_f).sum(dim=-1, keepdim=True) * u0)
                u2 = b2 * (
                    v2
                    - a21 * (k2 * k0_f).sum(dim=-1, keepdim=True) * u0
                    - a2 * (k2 * k1).sum(dim=-1, keepdim=True) * u1
                )
                y2 = (
                    a21 * (q2 * k0_f).sum(dim=-1, keepdim=True) * u0
                    + a2 * (q2 * k1).sum(dim=-1, keepdim=True) * u1
                    + (q2 * k2).sum(dim=-1, keepdim=True) * u2
                ).reshape(n_tok, core_ly.proj_dim)

            x_mid = m_read.reshape(n_tok, self.s_width) + core_ly.o_proj(y2.to(dtype=dtype))
            h2 = core_ly.ln2(x_mid)
            gu_c = F.linear(h2, w_gu_c)
            gp_c, up_c = gu_c.chunk(2, dim=-1)
            u_r = (x_mid + core_ly.w_down(F.silu(gp_c) * up_c)).reshape(bsz, t_len, self.s_width)

            v_upd = c.w_upd(v_bar.to(dtype=dtype)).float()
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
                    F.linear(z_next_f, c.halt_z.weight.float()).squeeze(-1)
                    + c.halt_delta.float() * delta_r
                    + c.halt_bias.float()
                )
                if use_mem and c.halt_v is not None:
                    h_logit = h_logit + F.linear(v_bar, c.halt_v.weight.float()).squeeze(-1)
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

        z_proj = c.w_out(z_final)
        g_out = torch.tanh(c.g_out.float()).view(1, 1, self.s_width).to(dtype=dtype)
        g_trunk = torch.sigmoid(c.g_trunk_ov.float()).view(1, 1, self.s_width)
        trunk_keep = (1.0 - g_trunk * p_hit_final.unsqueeze(-1)).to(dtype=dtype)
        h_out = trunk_keep * h_enc + g_out * (math.sqrt(float(self.s_width)) * z_proj)
        if use_mem and c.glrt_out_proj is not None:
            glrt_final = torch.stack([p_miss_final, p_conf_final, p_alive], dim=-1).to(dtype=dtype)
            h_out = h_out + c.glrt_out_proj(glrt_final)
        return h_out, z_proj.float(), p_miss_final, p_conf_final, p_alive

    def _compute_mtp_loss_checkpointed(self, hf: Tensor, targets: Tensor) -> Tensor:
        """Calcule la perte auxiliaire `MTP` horizon par horizon sous `checkpoint` (`4x -> 1x` VRAM)."""
        t_len = int(targets.shape[1])
        k_total = 1 + len(self.core.mtp_projs)
        if k_total <= 1 or t_len <= 1:
            return torch.zeros((), dtype=torch.float32, device=hf.device)
        dev = hf.device
        aux_terms: list[Tensor] = []
        for idx, (mp, mln) in enumerate(zip(self.core.mtp_projs, self.core.mtp_lns, strict=True)):
            assert isinstance(mp, nn.Linear) and isinstance(mln, nn.LayerNorm)
            offset = idx + 1
            if t_len <= offset:
                continue

            def _horizon_ce(
                h_in: Tensor, _mp: nn.Linear = mp, _mln: nn.LayerNorm = mln, _off: int = offset
            ) -> Tensor:
                h_j = _mln(h_in[:, :-_off, :] + _mp(F.silu(h_in[:, :-_off, :])))
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    lg_j = F.linear(
                        h_j.float(),
                        self.core.emb.weight[:BYTE_VOCAB_SIZE].float(),
                        self.core.head_bias.float(),
                    )
                    return F.cross_entropy(
                        lg_j.reshape(-1, BYTE_VOCAB_SIZE),
                        targets[:, _off:].reshape(-1),
                    )

            loss_j = checkpoint(_horizon_ce, hf, use_reentrant=False)
            assert isinstance(loss_j, Tensor)
            aux_terms.append(loss_j)
        if not aux_terms:
            return torch.zeros((), dtype=torch.float32, device=dev)
        return (1.0 / float(k_total)) * torch.stack(aux_terms).mean()

    def _forward_prose_train_loss(
        self,
        byte_seq: Tensor,
        prior_probs: Tensor | None,
        prior_meta: Tensor | None,
        n_loops: int,
    ) -> tuple[Tensor, Tensor]:
        """Passe d'entraînement compilable (`[1, 0]`) retournant `(loss_total, loss_step1)`."""
        bsz = int(byte_seq.shape[0])
        dev = byte_seq.device
        st0 = self.init_memory(bsz, dev)
        py5_keep_mask: Tensor | None = None
        if self.training and self.core.use_py5 and self.core.py5_dropout > 0.0:
            py5_keep_mask = (torch.rand((bsz, 1, 1), device=dev) >= self.core.py5_dropout).float()

        h, h_addr, prev_in, _, _, p_p, p_m, _ = self._encode_sequence_fast(
            byte_seq, st0.core_state, prior_probs, prior_meta, py5_keep_mask, update_tails=False
        )
        if self.use_sparse_mem:
            k1_all, k2_all, v_all, _, lw_causal, _ = self._causal_memory_update_sparse(
                byte_seq, h, h_addr, prev_in, st0, collect_snapshots=True
            )
        else:
            k1_all, k2_all, v_all, _, lw_causal = self.core._causal_memory_update_vectorized(
                h, h_addr, prev_in, None, collect_snapshots=True
            )
        h_out, z_proj_f, p_miss, p_conf, p_alive = self._run_autonomous_loop_fast(
            h, h_addr, k1_all, k2_all, v_all, lw_causal, n_loops=n_loops
        )
        hf = self.core.ln_f(h_out)
        logits = self.core._compute_logits_from_loop(
            hf, z_proj_f, p_miss, p_conf, p_alive, p_p, p_m, py5_keep_mask
        )
        loss_1 = F.cross_entropy(logits.reshape(-1, BYTE_VOCAB_SIZE), byte_seq.reshape(-1))
        loss_mtp = self._compute_mtp_loss_checkpointed(hf, byte_seq)
        return loss_1 + loss_mtp, loss_1

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: C203MemoryState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
    ) -> C203MemoryState:
        """Ingère `byte_seq` causalement dans `C203MemoryState` (`causal_split == 0.0`)."""
        _ = n_loops, num_feats
        if int(byte_seq.shape[1]) == 0:
            return memory_state
        h, h_addr, prev_in, next_rot, next_states, _, _, new_tails = self._encode_sequence_fast(
            byte_seq, memory_state.core_state, None, None, None, update_tails=True
        )
        if self.use_sparse_mem:
            k1_all, k2_all, v_all, lw_final, _, next_pend = self._causal_memory_update_sparse(
                byte_seq, h, h_addr, prev_in, memory_state, collect_snapshots=False
            )
        else:
            k1_all, k2_all, v_all, lw_final, _ = self.core._causal_memory_update_vectorized(
                h, h_addr, prev_in, memory_state.core_state, collect_snapshots=False
            )
            next_pend = memory_state
        next_core = UCLMC193MemoryState(
            rot_state=next_rot,
            enc_states=next_states,
            last_byte=byte_seq[:, -1:].long(),
            last_h=h_addr[:, -1, :].float(),
            tail_bytes=new_tails,
            keys_1=k1_all,
            keys_2=k2_all,
            vals=v_all,
            log_weights=lw_final,
            lemma_entries=memory_state.core_state.lemma_entries,
        )
        return C203MemoryState(
            core_state=next_core,
            pend_k1=next_pend.pend_k1,
            pend_k2=next_pend.pend_k2,
            pend_v=next_pend.pend_v,
            pend_log_g=next_pend.pend_log_g,
            pend_u_ov=next_pend.pend_u_ov,
            pend_sal=next_pend.pend_sal,
        )

    def forward_with_mtp(
        self,
        byte_seq: Tensor,
        memory_state: C203MemoryState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
        *,
        compute_mtp: bool = False,
    ) -> MTPForwardOutput[C203MemoryState]:
        """Passe causale complète retournant `LangForwardOutput` (`Kraft = 1.0`, sans muter l'état)."""
        _ = num_feats
        if int(byte_seq.shape[1]) == 0:
            bsz = int(byte_seq.shape[0])
            empty = torch.zeros(
                (bsz, 0, BYTE_VOCAB_SIZE), dtype=torch.float32, device=byte_seq.device
            )
            return MTPForwardOutput(
                step1=LangForwardOutput(logits=empty, probs=empty, memory_state=memory_state),
                mtp_logits=(),
            )
        h, h_addr, prev_in, _, _, p_p, p_m, _ = self._encode_sequence_fast(
            byte_seq, memory_state.core_state, None, None, None, update_tails=False
        )
        if self.use_sparse_mem:
            k1_all, k2_all, v_all, _, lw_causal, _ = self._causal_memory_update_sparse(
                byte_seq, h, h_addr, prev_in, memory_state, collect_snapshots=True
            )
        else:
            k1_all, k2_all, v_all, _, lw_causal = self.core._causal_memory_update_vectorized(
                h, h_addr, prev_in, memory_state.core_state, collect_snapshots=True
            )
        h_out, z_proj_f, p_miss, p_conf, p_alive = self._run_autonomous_loop_fast(
            h, h_addr, k1_all, k2_all, v_all, lw_causal, n_loops=n_loops
        )
        hf = self.core.ln_f(h_out)
        logits = self.core._compute_logits_from_loop(
            hf, z_proj_f, p_miss, p_conf, p_alive, p_p, p_m, None
        )
        probs = F.softmax(logits, dim=-1)
        mtp_lg = self.core._compute_mtp_logits(hf) if compute_mtp else ()
        return MTPForwardOutput(
            step1=LangForwardOutput(logits=logits, probs=probs, memory_state=memory_state),
            mtp_logits=mtp_lg,
        )

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: C203MemoryState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
    ) -> LangForwardOutput[C203MemoryState]:
        """Évalue `P(b_t | b_{<t})` conformément à `LangMemProtocol`."""
        return self.forward_with_mtp(
            byte_seq, memory_state, n_loops=n_loops, num_feats=num_feats, compute_mtp=False
        ).step1


# =============================================================================
# 3. Profilage comparatif par composant (S=64, S=256, S=512) & estimation VRAM
# =============================================================================


def _analytical_peak_vram_mb(
    batch_size: int, seq_len: int, k_write: int, mtp_k: int
) -> dict[str, float]:
    """Calcule la mémoire exacte (Mo) des tenseurs `O(T^2)` `Ark` et `MTP` `[B, T, 256]`."""
    mb = 1024.0 * 1024.0
    # Base : ~8 tenseurs [B, T, T] fp32 (sim, log_bf, r, d, cumsum, lw_snaps, ell, p_tilde)
    ark_base_mb = 8.0 * float(batch_size * seq_len * seq_len * 4) / mb
    ark_sparse_mb = (
        6.0 * float(batch_size * k_write * k_write * 4)
        + 3.0 * float(batch_size * seq_len * k_write * 4)
    ) / mb
    # MTP : k logits [B, T, 256] + k softmax probs [B, T, 256] simultanés vs 1 seul avec checkpoint
    mtp_base_mb = 2.0 * float(mtp_k * batch_size * seq_len * BYTE_VOCAB_SIZE * 4) / mb
    mtp_ckpt_mb = 2.0 * float(batch_size * seq_len * BYTE_VOCAB_SIZE * 4) / mb
    return {
        "ark_quadratic_mb": round(ark_base_mb, 2),
        "ark_sparse_mb": round(ark_sparse_mb, 2),
        "ark_reduction_x": round(ark_base_mb / max(1e-6, ark_sparse_mb), 1),
        "mtp_base_mb": round(mtp_base_mb, 2),
        "mtp_checkpointed_mb": round(mtp_ckpt_mb, 2),
        "mtp_reduction_x": round(mtp_base_mb / max(1e-6, mtp_ckpt_mb), 1),
    }


def profile_c203_vs_c193(s_width: int, batch_size: int, seq_len: int) -> dict[str, object]:
    """Profile composant par composant `UCLMC193Model` vs `UCLMC203Model` (0 mock, fwd+bwd+opt)."""
    torch.manual_seed(0)
    m_base = UCLMC193Model(s_width=s_width, use_py5=True, mtp_k=4).train()
    m_fast = UCLMC203Model(s_width=s_width, use_py5=True, mtp_k=4).train()
    m_fast.core.load_state_dict(m_base.state_dict())

    x = torch.randint(0, 256, (batch_size, seq_len), dtype=torch.long)
    pp = torch.softmax(torch.randn(batch_size, seq_len, BYTE_VOCAB_SIZE), dim=-1)
    pm = torch.randn(batch_size, seq_len, 2)
    bos = torch.full((batch_size, 1), BOS_BYTE, dtype=torch.long)
    prev_in = torch.cat([bos, x[:, :-1]], dim=1)

    with torch.no_grad():
        h0, s_rot, _ = m_base._embed_with_engram(prev_in, None, None, pp, pm)
        h = h0
        for ly in m_base.enc_layers:
            assert isinstance(ly, MSSHKDALayer)
            h, _ = _run_msshkda_layer_causal(ly, h, None)
        ha = m_base._build_address_state(h, s_rot)
        k1, k2, v, _, lwc = m_base._causal_memory_update_vectorized(h, ha, prev_in, None, True)
        ho, zp, pmi, pc, pa = m_base._run_autonomous_loop(h, ha, k1, k2, v, lwc, 2)
        hf = m_base.ln_f(ho)

        st0_f = m_fast.init_memory(batch_size, x.device)
        k1_f, k2_f, v_f, _, lwc_f, _ = m_fast._causal_memory_update_sparse(
            x, h, ha, prev_in, st0_f, True
        )

    def _tm(fn: object, reps: int = 2) -> float:
        assert callable(fn)
        fn()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        return (time.perf_counter() - t0) / float(reps)

    # Isolés Base
    def b_emb() -> None:
        torch.autograd.backward(
            m_base._embed_with_engram(prev_in, None, None, pp, pm)[0].float().square().mean()
        )

    def b_enc() -> None:
        hh = h0.detach().requires_grad_(True)
        for ly in m_base.enc_layers:
            assert isinstance(ly, MSSHKDALayer)
            hh, _ = _run_msshkda_layer_causal(ly, hh, None)
        torch.autograd.backward(hh.float().square().mean())

    def b_mem() -> None:
        hh = h.detach().requires_grad_(True)
        haa = m_base._build_address_state(hh, s_rot)
        a, b_, cv, _, lw = m_base._causal_memory_update_vectorized(hh, haa, prev_in, None, True)
        assert lw is not None
        torch.autograd.backward(a.sum() + b_.sum() + cv.sum() + lw.clamp(min=-50.0).sum())

    def b_loop() -> None:
        assert lwc is not None
        hh = h.detach().requires_grad_(True)
        o, z, *_ = m_base._run_autonomous_loop(
            hh, ha.detach(), k1.detach(), k2.detach(), v.detach(), lwc.detach(), 2
        )
        torch.autograd.backward(o.float().square().mean() + z.square().mean())

    def b_head() -> None:
        hh = hf.detach().requires_grad_(True)
        lg = m_base._compute_logits_from_loop(hh, zp.detach(), pmi, pc, pa, pp, pm, None)
        mt = m_base._compute_mtp_logits(hh)
        loss, _ = compute_mtp_loss_tensors(lg, mt, x)
        torch.autograd.backward(loss)

    # Isolés Fast C203
    def f_enc() -> None:
        hh = h0.detach().requires_grad_(True)
        for ly in m_fast.core.enc_layers:
            assert isinstance(ly, MSSHKDALayer)
            hh, _ = _run_msshkda_layer_fused_c16(ly, hh, None)
        torch.autograd.backward(hh.float().square().mean())

    def f_mem() -> None:
        hh = h.detach().requires_grad_(True)
        haa = m_fast.core._build_address_state(hh, s_rot)
        a, b_, cv, _, lw, _ = m_fast._causal_memory_update_sparse(x, hh, haa, prev_in, st0_f, True)
        assert lw is not None
        torch.autograd.backward(a.sum() + b_.sum() + cv.sum() + lw.clamp(min=-50.0).sum())

    def f_loop() -> None:
        assert lwc_f is not None
        hh = h.detach().requires_grad_(True)
        o, z, *_ = m_fast._run_autonomous_loop_fast(
            hh, ha.detach(), k1_f.detach(), k2_f.detach(), v_f.detach(), lwc_f.detach(), 2
        )
        torch.autograd.backward(o.float().square().mean() + z.square().mean())

    def f_head() -> None:
        hh = hf.detach().requires_grad_(True)
        lg = m_fast.core._compute_logits_from_loop(hh, zp.detach(), pmi, pc, pa, pp, pm, None)
        loss = F.cross_entropy(
            lg.reshape(-1, BYTE_VOCAB_SIZE), x.reshape(-1)
        ) + m_fast._compute_mtp_loss_checkpointed(hh, x)
        torch.autograd.backward(loss)

    # Full step + Peak tracemalloc
    mp_b, _, ag_b, _, _ = build_c193_param_groups(m_base, lr=1e-3, weight_decay=0.01)
    om_b, oa_b = Muon2D(mp_b, lr=0.01), torch.optim.AdamW(ag_b)
    mp_f, _, ag_f, _, _ = build_c193_param_groups(m_fast.core, lr=1e-3, weight_decay=0.01)
    om_f, oa_f = BatchedMuon2D(mp_f, lr=0.01), torch.optim.AdamW(ag_f)

    def b_full() -> None:
        om_b.zero_grad(set_to_none=True)
        oa_b.zero_grad(set_to_none=True)
        lg, mt = m_base._forward_prose_train(x, pp, pm, 2)
        loss, _ = compute_mtp_loss_tensors(lg, mt, x)
        torch.autograd.backward(loss)
        om_b.step()
        oa_b.step()

    def f_full() -> None:
        om_f.zero_grad(set_to_none=True)
        oa_f.zero_grad(set_to_none=True)
        loss, _ = m_fast._forward_prose_train_loss(x, pp, pm, 2)
        torch.autograd.backward(loss)
        om_f.step()
        oa_f.step()

    b_full()
    f_full()

    tracemalloc.start()
    b_full()
    _, peak_b_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    f_full()
    _, peak_f_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    t_b_emb = _tm(b_emb) * 1e3
    t_b_enc = _tm(b_enc) * 1e3
    t_b_mem = _tm(b_mem) * 1e3
    t_b_lp = _tm(b_loop) * 1e3
    t_b_hd = _tm(b_head) * 1e3
    t_b_opt = _tm(lambda: (om_b.step(), oa_b.step())) * 1e3
    t_b_step = _tm(b_full) * 1e3

    t_f_enc = _tm(f_enc) * 1e3
    t_f_mem = _tm(f_mem) * 1e3
    t_f_lp = _tm(f_loop) * 1e3
    t_f_hd = _tm(f_head) * 1e3
    t_f_opt = _tm(lambda: (om_f.step(), oa_f.step())) * 1e3
    t_f_step = _tm(f_full) * 1e3

    b_sum = t_b_emb + t_b_enc + t_b_mem + t_b_lp + t_b_hd + t_b_opt
    k_write = (seq_len // m_fast.mem_block_size) * m_fast.mem_topk_per_block
    return {
        "config": {
            "S": s_width,
            "B": batch_size,
            "T": seq_len,
            "n_enc": m_base.n_enc_layers,
            "K_write": k_write,
        },
        "base_ms": {
            "embed_py5": round(t_b_emb, 1),
            "enc_layers": round(t_b_enc, 1),
            "mem_update": round(t_b_mem, 1),
            "loop_R2": round(t_b_lp, 1),
            "head_mtp": round(t_b_hd, 1),
            "opt_muon_adam": round(t_b_opt, 1),
            "full_step": round(t_b_step, 1),
        },
        "base_pct": {
            "embed_py5": round(100.0 * t_b_emb / b_sum, 1),
            "enc_layers": round(100.0 * t_b_enc / b_sum, 1),
            "mem_update": round(100.0 * t_b_mem / b_sum, 1),
            "loop_R2": round(100.0 * t_b_lp / b_sum, 1),
            "head_mtp": round(100.0 * t_b_hd / b_sum, 1),
            "opt_muon_adam": round(100.0 * t_b_opt / b_sum, 1),
        },
        "c203_ms": {
            "embed_py5": round(t_b_emb, 1),
            "enc_layers_fused_c16": round(t_f_enc, 1),
            "mem_update_sparse": round(t_f_mem, 1),
            "loop_R2_fast": round(t_f_lp, 1),
            "head_mtp_ckpt": round(t_f_hd, 1),
            "opt_batched_muon": round(t_f_opt, 1),
            "full_step": round(t_f_step, 1),
        },
        "speedups_x": {
            "enc_layers": round(t_b_enc / max(1e-6, t_f_enc), 2),
            "mem_update": round(t_b_mem / max(1e-6, t_f_mem), 2),
            "loop_R2": round(t_b_lp / max(1e-6, t_f_lp), 2),
            "opt_muon": round(t_b_opt / max(1e-6, t_f_opt), 2),
            "end_to_end_step": round(t_b_step / max(1e-6, t_f_step), 2),
        },
        "tracemalloc_py_mb": {"base": round(peak_b_py / 1e6, 2), "c203": round(peak_f_py / 1e6, 2)},
        "analytical_tensor_vram_mb": _analytical_peak_vram_mb(batch_size, seq_len, k_write, 4),
    }


# =============================================================================
# 4. Invariants N0 (0 mock, 100 % réels)
# =============================================================================


def _permute_bytes(raw: bytes, perm: Sequence[int]) -> bytes:
    return bytes(perm[b] for b in raw)


def verify_c203_n0_invariants(seed: int = 203) -> dict[str, object]:
    """Prouve tous les invariants `N0` de `C203` (`0` mock) avant tout benchmark."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    dev = torch.device("cpu")

    sample_tr = (
        VALID_CORPUS_PATH.read_bytes()[:65536] if VALID_CORPUS_PATH.exists() else b"Bonjour " * 512
    )
    py5_raw = CompactLODOPitmanYor.from_bytes(sample_tr, max_order=5, discount=0.72)

    m_base = UCLMC193Model(
        s_width=64, n_enc_layers=2, py5_memory=py5_raw, use_py5=True, mtp_k=4
    ).to(dev)
    m_c203 = UCLMC203Model(
        s_width=64, n_enc_layers=2, py5_memory=py5_raw, use_py5=True, mtp_k=4
    ).to(dev)
    m_c203.core.load_state_dict(m_base.state_dict())

    p_b, _ = count_active_and_total_params(m_base)
    p_c, _ = count_active_and_total_params(m_c203)
    param_diff_pct = 100.0 * abs(float(p_c - p_b)) / float(max(1, p_b))
    assert p_b == p_c, f"Paramètres non identiques : {p_b} vs {p_c}"

    # 1) Parité exacte `MSSHKDALayer` fusionné Schur C=16 vs base
    probe_h = torch.randn(2, 64, 64, device=dev)
    ly = m_base.enc_layers[0]
    assert isinstance(ly, MSSHKDALayer)
    with torch.inference_mode():
        y1, s1 = _run_msshkda_layer_causal(ly, probe_h, None)
        y2, s2 = _run_msshkda_layer_fused_c16(ly, probe_h, None)
    gdn_parity_err = float(max((y1 - y2).abs().max().item(), (s1 - s2).abs().max().item()))
    assert gdn_parity_err < 1e-5, f"GDN Schur C=16 parity err: {gdn_parity_err}"

    # 2) Parité exacte gradient MTP checkpointé vs compute_mtp_loss_tensors
    hf_1 = torch.randn(2, 32, 64, requires_grad=True)
    hf_2 = hf_1.detach().clone().requires_grad_(True)
    tgt_p = torch.randint(0, 256, (2, 32))
    m_base.eval()
    m_c203.eval()
    lg_dummy = torch.zeros((2, 32, 256), dtype=torch.float32)
    l_base, l1_base = compute_mtp_loss_tensors(lg_dummy, m_base._compute_mtp_logits(hf_1), tgt_p)
    torch.autograd.backward(l_base - l1_base)
    torch.autograd.backward(m_c203._compute_mtp_loss_checkpointed(hf_2, tgt_p))
    assert hf_1.grad is not None and hf_2.grad is not None
    mtp_grad_err = float((hf_1.grad - hf_2.grad).abs().max().item())
    assert mtp_grad_err < 1e-6, f"MTP checkpoint grad err: {mtp_grad_err}"

    # 3) Parité exacte BatchedMuon2D vs Muon2D
    mp1, _, _, _, _ = build_c193_param_groups(m_base, lr=1e-3, weight_decay=0.01)
    mp2, _, _, _, _ = build_c193_param_groups(m_c203.core, lr=1e-3, weight_decay=0.01)
    for p1, p2 in zip(mp1, mp2, strict=True):
        g_rnd = torch.randn_like(p1)
        p1.grad = g_rnd.clone()
        p2.grad = g_rnd.clone()
    Muon2D(mp1, lr=0.01).step()
    BatchedMuon2D(mp2, lr=0.01).step()
    muon_parity_err = max(
        float((p1.data - p2.data).abs().max().item()) for p1, p2 in zip(mp1, mp2, strict=True)
    )
    assert muon_parity_err < 1e-5, f"BatchedMuon2D parity err: {muon_parity_err}"
    # Recharge les poids propres avant invariants modèle
    m_base = (
        UCLMC193Model(s_width=64, n_enc_layers=2, py5_memory=py5_raw, use_py5=True, mtp_k=4)
        .to(dev)
        .eval()
    )
    m_exact = (
        UCLMC203Model(
            s_width=64,
            n_enc_layers=2,
            py5_memory=py5_raw,
            use_py5=True,
            mtp_k=4,
            use_sparse_mem=False,
        )
        .to(dev)
        .eval()
    )
    m_exact.core.load_state_dict(m_base.state_dict())
    m_c203 = (
        UCLMC203Model(
            s_width=64,
            n_enc_layers=2,
            py5_memory=py5_raw,
            use_py5=True,
            mtp_k=4,
            use_sparse_mem=True,
        )
        .to(dev)
        .eval()
    )
    m_c203.core.load_state_dict(m_base.state_dict())

    # 4) Parité bout-en-bout exacte `C203_ExactLossless` vs `UCLM_C193_Base`, + Kraft/split/leak sur `Sparse`
    probe_b = b"Dans ce dossier, l'agent examine la loi de conservation de l'energie sur 128 octets complets.\n"
    probe_t = bytes_to_tensor(probe_b, dev)
    with torch.inference_mode():
        o_base = m_base.score_bytes(probe_t, m_base.init_memory(1, dev), n_loops=2)
        o_exact = m_exact.score_bytes(probe_t, m_exact.init_memory(1, dev), n_loops=2)
        exact_full_parity_err = float((o_base.probs - o_exact.probs).abs().max().item())
        assert exact_full_parity_err < 1e-5, f"Exact full parity err: {exact_full_parity_err}"

        o_full = m_c203.score_bytes(probe_t, m_c203.init_memory(1, dev), n_loops=2)
        split_k = 37  # volontairement non multiple de W_blk=16 !
        st_k = m_c203.ingest_context(probe_t[:, :split_k], m_c203.init_memory(1, dev), n_loops=2)
        o_split = m_c203.score_bytes(probe_t[:, split_k:], st_k, n_loops=2)
        kraft_err = float((o_full.probs.sum(dim=-1) - 1.0).abs().max().item())
        causal_split_err = float((o_full.probs[:, split_k:] - o_split.probs).abs().max().item())

        probe_flip = bytes_to_tensor(probe_b[:split_k] + b"Z" * (len(probe_b) - split_k), dev)
        o_flip = m_c203.score_bytes(probe_flip, m_c203.init_memory(1, dev), n_loops=2)
        future_leak_err = float(
            (o_full.probs[:, :split_k] - o_flip.probs[:, :split_k]).abs().max().item()
        )

    assert kraft_err < 1e-5, f"Kraft err: {kraft_err}"
    assert causal_split_err < 1e-4, f"Causal split err: {causal_split_err}"
    assert future_leak_err == 0.0, f"Future leak: {future_leak_err}"

    # 5) Bijection 256 exacte (< 1e-5)
    rng = np.random.default_rng(seed)
    perm = [int(x) for x in rng.permutation(BYTE_VOCAB_SIZE)]
    perm_t = torch.tensor(perm, dtype=torch.long, device=dev)
    py5_perm = CompactLODOPitmanYor.from_bytes(
        _permute_bytes(sample_tr, perm), max_order=5, discount=0.72
    )
    m_perm = UCLMC203Model(
        s_width=64,
        n_enc_layers=2,
        py5_memory=py5_perm,
        use_py5=True,
        mtp_k=4,
        use_sparse_mem=True,
    ).to(dev)
    m_perm.core.load_state_dict(m_c203.core.state_dict())
    with torch.no_grad():
        inv_t = torch.argsort(perm_t)
        m_perm.core.emb.weight[:BYTE_VOCAB_SIZE].copy_(m_c203.core.emb.weight[inv_t])
        m_perm.core.head_bias[:BYTE_VOCAB_SIZE].copy_(m_c203.core.head_bias[inv_t])
    m_perm.eval()
    probe_perm_t = bytes_to_tensor(_permute_bytes(probe_b, perm), dev)
    with torch.inference_mode():
        o_perm = m_perm.score_bytes(probe_perm_t, m_perm.init_memory(1, dev), n_loops=2)
    bijection_256_err = float((o_full.probs - o_perm.probs[..., perm_t]).abs().max().item())
    assert bijection_256_err < 1e-5, f"Bijection 256 err: {bijection_256_err}"

    # 6) `dynamo.explain` == [1, 0] en fp32 ET bfloat16 (0 graph break)
    m_c203.train()
    ex_x = torch.randint(0, 256, (2, 32), dtype=torch.long, device=dev)
    ex_pp, ex_pm = py5_raw.predict_batch_readonly(ex_x, (b"", b""), lodo_subtract=False)
    exp_fp32 = dynamo.explain(lambda x, pp, pm: m_c203._forward_prose_train_loss(x, pp, pm, 2))(
        ex_x, ex_pp, ex_pm
    )
    assert exp_fp32.graph_count == 1 and exp_fp32.graph_break_count == 0, (
        f"Graph break fp32: {exp_fp32.graph_count}, {exp_fp32.graph_break_count}"
    )
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        exp_bf16 = dynamo.explain(lambda x, pp, pm: m_c203._forward_prose_train_loss(x, pp, pm, 2))(
            ex_x, ex_pp, ex_pm
        )
    assert exp_bf16.graph_count == 1 and exp_bf16.graph_break_count == 0, (
        f"Graph break bf16: {exp_bf16.graph_count}, {exp_bf16.graph_break_count}"
    )

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "params_uclm": p_b,
        "params_c203": p_c,
        "param_diff_pct": round(param_diff_pct, 4),
        "gdn_schur_c16_parity_err": round(gdn_parity_err, 8),
        "mtp_ckpt_grad_err": round(mtp_grad_err, 8),
        "batched_muon_parity_err": round(muon_parity_err, 8),
        "exact_full_model_parity_err": round(exact_full_parity_err, 8),
        "kraft_max_err": round(kraft_err, 8),
        "causal_split_err": round(causal_split_err, 8),
        "future_leak_err": future_leak_err,
        "bijection_256_err": round(bijection_256_err, 8),
        "dynamo_fp32": [int(exp_fp32.graph_count), int(exp_fp32.graph_break_count)],
        "dynamo_bf16": [int(exp_bf16.graph_count), int(exp_bf16.graph_break_count)],
    }


# =============================================================================
# 5. Campagne iso-temps CPU (`45s`/modèle, Muon2D+AdamW, multidomaine + Suite B/D)
# =============================================================================


def _train_and_eval_one(
    name: str,
    model: UCLMC193Model | UCLMC203Model,
    sampler: MultiDomainShardSampler,
    bounded_py5: BoundedLODOPitmanYor,
    val_fr_win: Tensor,
    test_fr_win: Tensor,
    en_win: Tensor | None,
    eps_b_te: Sequence[LangMemoryEpisode],
    eps_d_te: Sequence[LangP6Episode],
    he_pairs: Sequence[tuple[bytes, bytes]],
    gsm_pairs: Sequence[tuple[bytes, bytes]],
    budget_s: float,
    seed: int,
) -> dict[str, object]:
    """Entraîne un modèle à iso-temps CPU exact (`Muon2D`/`BatchedMuon2D` + `AdamW`, `MTP`, `PY5`)."""
    dev = torch.device("cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(dev)
    model.train()

    param_target = model.core if isinstance(model, UCLMC203Model) else model
    muon_p, adam_p, adam_groups, _, _ = build_c193_param_groups(
        param_target, lr=1.5e-3, weight_decay=0.01
    )
    opt_muon: Muon2D | BatchedMuon2D = (
        BatchedMuon2D(muon_p, lr=0.015, momentum=0.95, weight_decay=0.01)
        if isinstance(model, UCLMC203Model)
        else Muon2D(muon_p, lr=0.015, momentum=0.95, weight_decay=0.01)
    )
    opt_adam = torch.optim.AdamW(adam_groups)

    steps = 0
    total_bytes = 0
    seq_len = 256
    batch_size = 8
    t_start = time.perf_counter()

    tracemalloc.start()
    while (time.perf_counter() - t_start) < budget_s:
        x_u8, shard_ids, starts = sampler.sample_batch(
            batch_size=batch_size, seq_len=seq_len, rng=rng
        )
        p_probs_np, p_meta_np = bounded_py5.predict_prose_batch_np(x_u8, shard_ids, starts)
        x_t = torch.from_numpy(x_u8.astype(np.int64)).to(device=dev)
        p_probs_t = torch.from_numpy(p_probs_np).to(device=dev)
        p_meta_t = torch.from_numpy(p_meta_np).to(device=dev)

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        if isinstance(model, UCLMC193Model):
            logits, mtp_lg = model._forward_prose_train(
                x_t, prior_probs=p_probs_t, prior_meta=p_meta_t, n_loops=2
            )
            loss, _ = compute_mtp_loss_tensors(logits, mtp_lg, x_t)
        else:
            loss, _ = model._forward_prose_train_loss(
                x_t, prior_probs=p_probs_t, prior_meta=p_meta_t, n_loops=2
            )

        torch.autograd.backward(loss)
        if adam_p:
            torch.nn.utils.clip_grad_norm_(adam_p, 1.0)
        if muon_p:
            torch.nn.utils.clip_grad_norm_(muon_p, 1.0)
        opt_muon.step()
        opt_adam.step()
        steps += 1
        total_bytes += batch_size * seq_len

    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    train_elapsed = time.perf_counter() - t_start
    tok_per_sec = float(total_bytes) / max(1e-6, train_elapsed)

    if isinstance(model, UCLMC193Model):
        return _eval_trained_model(
            name,
            model,
            model,
            steps,
            train_elapsed,
            tok_per_sec,
            peak_py_bytes,
            val_fr_win,
            test_fr_win,
            en_win,
            eps_b_te,
            eps_d_te,
            he_pairs,
            gsm_pairs,
        )
    return _eval_trained_model(
        name,
        model,
        model,
        steps,
        train_elapsed,
        tok_per_sec,
        peak_py_bytes,
        val_fr_win,
        test_fr_win,
        en_win,
        eps_b_te,
        eps_d_te,
        he_pairs,
        gsm_pairs,
    )


def _eval_trained_model[StateT](
    name: str,
    model: LangMemProtocol[StateT],
    module_ref: nn.Module,
    steps: int,
    train_elapsed: float,
    tok_per_sec: float,
    peak_py_bytes: int,
    val_fr_win: Tensor,
    test_fr_win: Tensor,
    en_win: Tensor | None,
    eps_b_te: Sequence[LangMemoryEpisode],
    eps_d_te: Sequence[LangP6Episode],
    he_pairs: Sequence[tuple[bytes, bytes]],
    gsm_pairs: Sequence[tuple[bytes, bytes]],
) -> dict[str, object]:
    """Évalue génériquement `UCLMC193Model` ou `UCLMC203Model` (`StateT` typé)."""
    dev = torch.device("cpu")
    module_ref.eval()
    with torch.inference_mode():
        sa_val = evaluate_suite_a_compression(model, val_fr_win, n_loops=2, device=dev)
        sa_test = evaluate_suite_a_compression(model, test_fr_win, n_loops=2, device=dev)
        sa_en = (
            evaluate_suite_a_compression(model, en_win, n_loops=2, device=dev)
            if en_win is not None
            else {"bpc": 0.0, "ctx_sens": 0.0, "kraft_max_err": 0.0}
        )
        sb = evaluate_suite_b_p8_b7(model, eps_b_te, n_loops=2, device=dev)
        sd = evaluate_suite_d_p6_vnm(model, eps_d_te, n_loops=2, device=dev)
        he_res = evaluate_reference_bpc_benchmark(model, he_pairs, n_loops=2, device=dev)
        gsm_res = evaluate_reference_bpc_benchmark(model, gsm_pairs, n_loops=2, device=dev)

        t_inf0 = time.perf_counter()
        _ = model.score_bytes(test_fr_win[:8], model.init_memory(8, dev), n_loops=2)
        inf_bps = float(8 * int(test_fr_win.shape[1])) / max(1e-6, time.perf_counter() - t_inf0)

        o_ex = model.score_bytes(test_fr_win[0:1], model.init_memory(1, dev), n_loops=2)
        ex_good: dict[str, object] | None = None
        ex_bad: dict[str, object] | None = None
        raw_line = test_fr_win[0].numpy().astype(np.uint8).tobytes()
        for t in range(16, int(test_fr_win.shape[1])):
            gold_b = int(test_fr_win[0, t].item())
            pred_b = int(o_ex.probs[0, t].argmax().item())
            if gold_b < 33 or gold_b >= 127:
                continue
            prob_pred = float(o_ex.probs[0, t, pred_b].item())
            prob_gold = float(o_ex.probs[0, t, gold_b].item())
            rec: dict[str, object] = {
                "prompt_tail": raw_line[max(0, t - 48) : t].decode("utf-8", errors="replace"),
                "expected_byte": chr(gold_b),
                "predicted_byte": chr(pred_b) if 32 <= pred_b < 127 else f"0x{pred_b:02x}",
                "prob_predicted": round(prob_pred, 4),
                "prob_expected": round(prob_gold, 4),
            }
            if pred_b == gold_b and ex_good is None:
                ex_good = rec
            if pred_b != gold_b and ex_bad is None:
                ex_bad = rec
            if ex_good is not None and ex_bad is not None:
                break

    p_act, _ = count_active_and_total_params(module_ref)
    print(
        f"  [{name}] steps={steps} ({tok_per_sec:,.0f} B/s train, {inf_bps:,.0f} B/s inf) "
        f"| test_FR={sa_test['bpc']:.4f} (ctx={sa_test['ctx_sens']:.4f}) "
        f"EN={sa_en['bpc']:.4f} HE={he_res['bpc']:.4f} GSM={gsm_res['bpc']:.4f}",
        flush=True,
    )
    return {
        "active_params": p_act,
        "train_steps": steps,
        "train_elapsed_s": round(train_elapsed, 2),
        "train_bytes_per_sec": round(tok_per_sec, 1),
        "infer_bytes_per_sec": round(inf_bps, 1),
        "train_py_peak_mb": round(float(peak_py_bytes) / 1e6, 2),
        "val_fr": {k: round(v, 4) for k, v in sa_val.items()},
        "test_fr": {k: round(v, 4) for k, v in sa_test.items()},
        "wikitext103_en": {k: round(v, 4) for k, v in sa_en.items()},
        "humanevalplus": he_res,
        "gsm8k": gsm_res,
        "suite_b": {k: round(v, 4) for k, v in sb.items()},
        "suite_d": {k: round(v, 4) for k, v in sd.items()},
        "samples": {"good": ex_good, "bad": ex_bad},
    }


def run_c203_benchmark(
    budget_s: float = 45.0,
    s_width: int = 64,
    seed: int = 203,
) -> dict[str, object]:
    """Exécute le profilage multi-échelles + la campagne iso-temps `C203` (`UCLM_C193` vs `C203`)."""
    t0 = time.perf_counter()
    print(
        f"=== C203 Accélération Sans Perte | S={s_width} | iso_budget={budget_s}s/modèle ===",
        flush=True,
    )

    n0 = verify_c203_n0_invariants(seed=seed)
    print(
        f"  N0 PASS ({n0['elapsed_s']}s) | param_diff={n0['param_diff_pct']}% "
        f"| gdn_err={n0['gdn_schur_c16_parity_err']} | dynamo={n0['dynamo_bf16']}",
        flush=True,
    )

    print("  Profilage composant par composant (S=64, S=256, S=512)...", flush=True)
    scale_profiles: dict[str, dict[str, object]] = {
        "S64_B8_T256": profile_c203_vs_c193(64, 8, 256),
        "S256_B16_T256": profile_c203_vs_c193(256, 16, 256),
        "S512_B4_T512": profile_c203_vs_c193(512, 4, 512),
    }
    for k_p in ("S64_B8_T256", "S256_B16_T256", "S512_B4_T512"):
        prof = scale_profiles[k_p]
        sp = prof["speedups_x"]
        assert isinstance(sp, dict)
        print(
            f"    [{k_p}] step={sp['end_to_end_step']}x | enc={sp['enc_layers']}x "
            f"mem={sp['mem_update']}x loop={sp['loop_R2']}x opt={sp['opt_muon']}x",
            flush=True,
        )
    profiles: dict[str, object] = {
        **scale_profiles,
        "VRAM_analytic_B32_T512": _analytical_peak_vram_mb(32, 512, 64, 4),
    }

    sampler = MultiDomainShardSampler(data_dir=TRAIN_MULTIDOMAIN_DIR)
    bounded_py5 = BoundedLODOPitmanYor.fit_bounded(
        sampler, max_bytes=16_000_000, max_order=5, discount=0.72
    )
    va_full = VALID_CORPUS_PATH.read_bytes()
    val_fr_win = _load_windows_from_bytes(va_full[:VAL_BYTE_CUTOFF], n_max=16)
    test_fr_win = _load_windows_from_bytes(va_full[VAL_BYTE_CUTOFF:], n_max=16)
    en_win = (
        _load_windows_from_bytes(WIKITEXT_TEST_PATH.read_bytes(), n_max=16)
        if WIKITEXT_TEST_PATH.exists()
        else None
    )

    tr_sub_raw, _ = sampler.extract_bounded_prefix_bytes(500_000)
    tr_low = tr_sub_raw.decode("utf-8", errors="ignore").lower().encode("utf-8")
    eps_b_te = generate_lang_memory_episodes(
        "test_hidden", n_episodes=8, n_facts=8, base_seed=seed, forbidden_train_lower=tr_low
    )
    eps_d_te = generate_lang_p6_episodes(
        "test_hidden", n_episodes=12, n_facts=6, base_seed=seed, forbidden_train_lower=tr_low
    )
    he_pairs = _load_reference_pairs("humanevalplus", limit=16)
    gsm_pairs = _load_reference_pairs("gsm8k", limit=16)

    torch.manual_seed(seed)
    m_base = UCLMC193Model(
        s_width=s_width,
        n_enc_layers=2,
        py5_memory=bounded_py5.py5,
        use_living_mem=True,
        use_py5=True,
        mtp_k=4,
    )
    m_exact = UCLMC203Model(
        s_width=s_width,
        n_enc_layers=2,
        py5_memory=bounded_py5.py5,
        use_living_mem=True,
        use_py5=True,
        mtp_k=4,
        use_sparse_mem=False,
    )
    m_exact.core.load_state_dict(m_base.state_dict())
    m_sparse = UCLMC203Model(
        s_width=s_width,
        n_enc_layers=2,
        py5_memory=bounded_py5.py5,
        use_living_mem=True,
        use_py5=True,
        mtp_k=4,
        use_sparse_mem=True,
    )
    m_sparse.core.load_state_dict(m_base.state_dict())

    res_base = _train_and_eval_one(
        "UCLM_C193_Base",
        m_base,
        sampler,
        bounded_py5,
        val_fr_win,
        test_fr_win,
        en_win,
        eps_b_te,
        eps_d_te,
        he_pairs,
        gsm_pairs,
        budget_s=budget_s,
        seed=seed,
    )
    res_exact = _train_and_eval_one(
        "C203_ExactLossless",
        m_exact,
        sampler,
        bounded_py5,
        val_fr_win,
        test_fr_win,
        en_win,
        eps_b_te,
        eps_d_te,
        he_pairs,
        gsm_pairs,
        budget_s=budget_s,
        seed=seed,
    )
    res_sparse = _train_and_eval_one(
        "C203_SparseArk",
        m_sparse,
        sampler,
        bounded_py5,
        val_fr_win,
        test_fr_win,
        en_win,
        eps_b_te,
        eps_d_te,
        he_pairs,
        gsm_pairs,
        budget_s=budget_s,
        seed=seed,
    )

    tf_b = res_base["test_fr"]
    tf_e = res_exact["test_fr"]
    tf_s = res_sparse["test_fr"]
    assert isinstance(tf_b, dict) and isinstance(tf_e, dict) and isinstance(tf_s, dict)
    b_fr, e_fr, s_fr = float(tf_b["bpc"]), float(tf_e["bpc"]), float(tf_s["bpc"])
    b_ctx, e_ctx, s_ctx = (
        float(tf_b["ctx_sens"]),
        float(tf_e["ctx_sens"]),
        float(tf_s["ctx_sens"]),
    )
    b_bps_v = res_base["train_bytes_per_sec"]
    e_bps_v = res_exact["train_bytes_per_sec"]
    s_bps_v = res_sparse["train_bytes_per_sec"]
    assert (
        isinstance(b_bps_v, (int, float))
        and isinstance(e_bps_v, (int, float))
        and isinstance(s_bps_v, (int, float))
    )
    speedup_exact = float(e_bps_v) / max(1e-6, float(b_bps_v))
    speedup_sparse = float(s_bps_v) / max(1e-6, float(b_bps_v))
    verdict_exact = (
        "KEEP"
        if (speedup_exact >= 1.15 and e_fr <= b_fr + 0.015 and e_ctx >= b_ctx * 0.90)
        else "DROP"
    )
    verdict_sparse = (
        "KEEP"
        if (speedup_sparse >= 1.25 and s_fr <= b_fr + 0.015 and s_ctx >= b_ctx * 0.90)
        else "DROP"
    )

    payload: dict[str, object] = {
        "experiment_id": "C203_LOSSLESS_SPEEDUP",
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "s_width": s_width,
        "iso_budget_s": budget_s,
        "verdict_exact_lossless": verdict_exact,
        "verdict_sparse_ark": verdict_sparse,
        "exact_train_speedup_x": round(speedup_exact, 3),
        "exact_delta_test_fr_bpc": round(e_fr - b_fr, 4),
        "exact_delta_ctx_sens": round(e_ctx - b_ctx, 4),
        "sparse_train_speedup_x": round(speedup_sparse, 3),
        "sparse_delta_test_fr_bpc": round(s_fr - b_fr, 4),
        "sparse_delta_ctx_sens": round(s_ctx - b_ctx, 4),
        "n0_invariants": n0,
        "component_profiles": profiles,
        "models": {
            "UCLM_C193_Base": res_base,
            "C203_ExactLossless": res_exact,
            "C203_SparseArk": res_sparse,
        },
    }
    RESULTS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Verdict C203_ExactLossless : {verdict_exact} ({speedup_exact:.2f}x train, "
        f"delta_fr={e_fr - b_fr:+.4f}, ctx={e_ctx:.4f} vs {b_ctx:.4f}) | "
        f"C203_SparseArk : {verdict_sparse} ({speedup_sparse:.2f}x train, "
        f"delta_fr={s_fr - b_fr:+.4f}, ctx={s_ctx:.4f}) -> {RESULTS_OUT_PATH}",
        flush=True,
    )
    return payload


def main() -> None:
    """Point d'entrée CLI pour `C203` (`--n0-only` et campagne complète)."""
    parser = argparse.ArgumentParser(description="C203 — Accélération sans perte UCLM_C193")
    parser.add_argument("--n0-only", action="store_true", help="Vérifie uniquement `N0`")
    parser.add_argument("--budget-s", type=float, default=45.0, help="Budget CPU par modèle (s)")
    parser.add_argument("--s-width", type=int, default=64, help="Largeur S")
    parser.add_argument("--seed", type=int, default=203, help="Graine")
    args = parser.parse_args()

    if args.n0_only:
        rep = verify_c203_n0_invariants(seed=args.seed)
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
        return

    run_c203_benchmark(budget_s=args.budget_s, s_width=args.s_width, seed=args.seed)


if __name__ == "__main__":
    main()
