r"""C206-1 — Inférence spéculative 100 % sans perte sur `UCLM` (`ReplaySSM` + Cascade `SAM/SA/PY5/MTP`).

Implémente le décodage spéculatif exact sans ré-entraînement sur `UCLMC193Model` (`|V| = 256`,
`Kraft = 1.0`, `P6` intact, `TV(p_spec, p) == 0.0`) :
  1. **Vérification mono-passe `T = K + 1` & rollback exact $O(1)$ (`ReplaySSM`, `arXiv:2610.13778`)** :
     - Cache uniquement les vecteurs/scalaires `(k, v, alpha, beta)` des couches `MS-GDN` et rejoue
       exactement les `m + 1` mises à jour rang-1 acceptées (`rollback_err <= 1e-5`) ;
     - Correctifs exacts `Ark-vMF` (`#333`) :
       * `has_prev0 == True` : tranche `[:N_0 + m + 1]` et `lw_causal[:, m, :N_0 + m + 1]` (`0` fuite
         du brouillon rejeté `d_m`, cas `m = K` = `lw_final`) ;
       * `has_prev0 == False` : tranche `[:N_0 + m]` et `lw_causal[:, m, :N_0 + m]` ;
     - État rotatif `rot_state` extrait directement en `O(1)` depuis `s_rot[:, m, :]`.
  2. **Cascade de brouilleurs sans ré-entraînement** :
     `SAM` (automate de suffixes sur le prompt) → `C196_SA` (`ShardedMemmapCorpusIndex` `1 Go`
     si présent) → `PY5` (`CompactLODOPitmanYor`) → `MTP k=4` (têtes natives déjà entraînées,
     uniquement quand `hf` vient d'être évalué sur un préfixe accepté) + échantillonnage par rejet
     exact de Leviathan (`TV_err <= 1e-12`).
  3. **Banc réel** sur `outputs/checkpoints/c199_UCLM_S512_agent.pt` (`35,43 M`) sur prompts réels
     (FR inédit, Python, Maths, Répétition/Contexte long), avec 1 exemple rapide + 1 lent.

Commandes :
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c206_speculative_inference.py --n0-only
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c206_speculative_inference.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT))

from oracle.c71_d1_arch_state_tracking import gated_deltanet_chunkwise_exact
from oracle.c185_msshkda import MSSHKDALayer
from oracle.c189_lang_bench import (
    BYTE_VOCAB_SIZE,
    DEFAULT_LANG_VNM_UTILITY,
    VAL_BYTE_CUTOFF,
    VALID_CORPUS_PATH,
    bytes_to_tensor,
    generate_lang_p6_episodes,
    lang_vnm_decide,
)
from oracle.c191_uclm_gpu_scale import CompactLODOPitmanYor
from oracle.c193_frontier_arena import (
    UCLMC193MemoryState,
    UCLMC193Model,
    _load_reference_pairs,
    build_arena_models,
    load_memory,
)
from oracle.c197_hybrid_uclm_npm import CACHE_1GB_DIR, ShardedMemmapCorpusIndex

DEFAULT_CKPT_PATH: Path = ROOT / "outputs" / "checkpoints" / "c199_UCLM_S512_agent.pt"
DEFAULT_MEM_PATH: Path = ROOT / "outputs" / "checkpoints" / "c199_UCLM_S512_agent_mem.pt"
RESULTS_OUT_PATH: Path = (
    ROOT / "experiments" / "research" / "results" / "c206_speculative_inference.json"
)


# =============================================================================
# 1. ReplaySSM O(1) + Vérification mono-passe T = K + 1 & Rollback Ark-vMF exact
# =============================================================================


@dataclass(frozen=True)
class _LayerReplayTrace:
    """Entrées causales cachées d'une couche `MS-GDN` pour rollback rang-1 exact $O(1)$."""

    k: Tensor  # [B, H, T, d]
    v: Tensor  # [B, H, T, d]
    alpha: Tensor  # [B, H, T]
    beta: Tensor  # [B, H, T]


@dataclass(frozen=True)
class _VerificationTrace:
    """Sortie complète d'une passe de vérification `T = K + 1` prête pour rollback à `m`."""

    probs: Tensor  # [1, K+1, 256]
    mtp_logits: tuple[Tensor, ...]  # (k-1) tenseurs [1, K+1, 256]
    s_rot: Tensor  # [1, K+1, S]
    h_addr: Tensor  # [1, K+1, S]
    layer_traces: tuple[_LayerReplayTrace, ...]
    k1_all: Tensor  # [1, N_all, S]
    k2_all: Tensor  # [1, N_all, S]
    vals_all: Tensor  # [1, N_all, S]
    lw_causal: Tensor | None  # [1, K+1, N_all]
    lw_final: Tensor  # [1, N_final]
    n_old: int
    has_prev0: bool


def _run_msshkda_with_replay_trace(
    layer: MSSHKDALayer,
    x: Tensor,
    state: Tensor | None,
) -> tuple[Tensor, _LayerReplayTrace]:
    """Exécute `MSSHKDALayer` et capture uniquement `(k, v, alpha, beta)` (`O(T*S)`)."""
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
        q = F.normalize(q_lin.float(), dim=-1).transpose(1, 2)
        k = F.normalize(k_lin.float(), dim=-1).transpose(1, 2)
        v = v_lin.float().transpose(1, 2)
        exps = layer.decay_exps.float().view(1, layer.n_heads, 1)
        alpha = torch.exp(-exps * F.softplus(-z_a.float().transpose(1, 2))).clamp(min=1e-5)
        beta = 2.0 * torch.sigmoid(z_b.float().transpose(1, 2))
        y_h, _ = gated_deltanet_chunkwise_exact(
            q, k, v, alpha, beta, chunk_size=layer.chunk_size, s_init=state
        )

    y = y_h.to(dtype=x.dtype).transpose(1, 2).reshape(bsz, t_len, layer.proj_dim)
    x_mid = x + layer.o_proj(y)
    h2 = layer.ln2(x_mid)
    x_out = x_mid + layer.w_down(F.silu(layer.w_gate(h2)) * layer.w_up(h2))
    return x_out, _LayerReplayTrace(k=k, v=v, alpha=alpha, beta=beta)


@torch.inference_mode()
def _replay_gdn_state_prefix(
    layer: MSSHKDALayer,
    s_init: Tensor | None,
    trace: _LayerReplayTrace,
    n_steps: int,
) -> Tensor:
    """Rejoue exactement `n_steps = m + 1` mises à jour rang-1 DeltaNet depuis `s_init` (`0` matmul FFN)."""
    bsz = int(trace.k.shape[0])
    dev = trace.k.device
    s = (
        torch.zeros(
            (bsz, layer.n_heads, layer.head_dim, layer.head_dim), dtype=torch.float32, device=dev
        )
        if s_init is None
        else s_init.float().clone()
    )
    k_f, v_f, a_f, b_f = trace.k, trace.v, trace.alpha, trace.beta
    for t in range(n_steps):
        k_t = k_f[:, :, t, :]
        v_t = v_f[:, :, t, :]
        a_t = a_f[:, :, t].unsqueeze(-1).unsqueeze(-1)
        b_t = b_f[:, :, t].unsqueeze(-1)
        s = a_t * s
        ks = torch.einsum("bhk,bhkv->bhv", k_t, s)
        delta = b_t * (v_t - ks)
        s = s + torch.einsum("bhk,bhv->bhkv", k_t, delta)
    return s


@torch.inference_mode()
def _verify_candidates_with_trace(
    model: UCLMC193Model,
    cand_ext: Tensor,
    state: UCLMC193MemoryState,
    n_loops: int,
) -> _VerificationTrace:
    """Passe causale unique sur `cand_ext [1, K+1]` retournant probabilités + traces `ReplaySSM`."""
    bsz, t_len = cand_ext.shape
    assert bsz == 1 and t_len >= 1
    prior_probs: Tensor | None = None
    prior_meta: Tensor | None = None
    if model.use_py5 and model.py5_memory is not None:
        prior_probs, prior_meta = model.py5_memory.predict_batch_readonly(
            cand_ext, state.tail_bytes, lodo_subtract=False
        )
    prev_in = torch.cat([state.last_byte, cand_ext[:, :-1].long()], dim=1)
    h, s_rot, _ = model._embed_with_engram(
        prev_in, None, state.rot_state, prior_probs, prior_meta, py5_keep_mask=None
    )

    traces: list[_LayerReplayTrace] = []
    for idx, layer in enumerate(model.enc_layers):
        assert isinstance(layer, MSSHKDALayer)
        h, tr = _run_msshkda_with_replay_trace(layer, h, state.enc_states[idx])
        traces.append(tr)

    h_addr = model._build_address_state(h, s_rot)
    n_old = int(state.keys_1.shape[1])
    has_prev0 = state.last_h is not None
    k1_all, k2_all, v_all, lw_final, lw_causal = model._causal_memory_update_vectorized(
        h, h_addr, prev_in, state, collect_snapshots=True
    )
    h_out, z_proj_f, p_miss, p_conf, p_alive = model._run_autonomous_loop(
        h, h_addr, k1_all, k2_all, v_all, lw_causal, n_loops=n_loops
    )
    hf = model.ln_f(h_out)
    logits = model._compute_logits_from_loop(
        hf, z_proj_f, p_miss, p_conf, p_alive, prior_probs, prior_meta, None
    )
    probs = F.softmax(logits, dim=-1)
    mtp_lg = model._compute_mtp_logits(hf)
    return _VerificationTrace(
        probs=probs,
        mtp_logits=mtp_lg,
        s_rot=s_rot,
        h_addr=h_addr,
        layer_traces=tuple(traces),
        k1_all=k1_all,
        k2_all=k2_all,
        vals_all=v_all,
        lw_causal=lw_causal,
        lw_final=lw_final,
        n_old=n_old,
        has_prev0=has_prev0,
    )


@torch.inference_mode()
def _rollback_state_after_accept(
    model: UCLMC193Model,
    state: UCLMC193MemoryState,
    tr: _VerificationTrace,
    m_accepted: int,
    emitted_bytes: Sequence[int],
) -> UCLMC193MemoryState:
    """Construit l'état exact après `m_accepted + 1` octets émis (`ReplaySSM` + fix `Ark-vMF` `#333`)."""
    assert len(emitted_bytes) == m_accepted + 1
    bsz = 1
    dev = tr.s_rot.device
    next_rot = tr.s_rot[:, m_accepted, :].float().view(bsz, model.n_heads, model.n_rot_pairs, 2)
    next_enc = tuple(
        _replay_gdn_state_prefix(layer, state.enc_states[idx], tr.layer_traces[idx], m_accepted + 1)
        for idx, layer in enumerate(model.enc_layers)
        if isinstance(layer, MSSHKDALayer)
    )

    # Fix exact Ark-vMF (`#333`) :
    # - has_prev0 == True  -> tranche `[:n_old + m + 1]` et `lw_causal[:, m, :n_old + m + 1]`
    # - has_prev0 == False -> tranche `[:n_old + m]` et `lw_causal[:, m, :n_old + m]`
    keep_len = (tr.n_old + m_accepted + 1) if tr.has_prev0 else (tr.n_old + m_accepted)
    k1_rb = tr.k1_all[:, :keep_len, :]
    k2_rb = tr.k2_all[:, :keep_len, :]
    v_rb = tr.vals_all[:, :keep_len, :]
    if tr.lw_causal is not None:
        lw_rb = tr.lw_causal[:, m_accepted, :keep_len].clone()
    else:
        lw_rb = tr.lw_final[:, :keep_len].clone()

    emitted_raw = bytes(emitted_bytes)
    new_tails = tuple(
        (state.tail_bytes[b] + emitted_raw)[-model.py5_max_order :] for b in range(bsz)
    )
    return UCLMC193MemoryState(
        rot_state=next_rot,
        enc_states=next_enc,
        last_byte=torch.tensor([[emitted_bytes[-1]]], dtype=torch.long, device=dev),
        last_h=tr.h_addr[:, m_accepted, :].float(),
        tail_bytes=new_tails,
        keys_1=k1_rb,
        keys_2=k2_rb,
        vals=v_rb,
        log_weights=lw_rb,
        lemma_entries=state.lemma_entries,
    )


# =============================================================================
# 2. Cascade de brouilleurs sans ré-entraînement (`SAM`, `C196_SA`, `PY5`, `MTP`)
# =============================================================================


def _sam_match_draft(history: bytearray, k_len: int, min_ctx: int = 3) -> list[int]:
    """Extrait jusqu'à `k_len` octets depuis le plus long suffixe répété du prompt (`SAM` $O(1)$)."""
    n = len(history)
    if n <= min_ctx:
        return []
    win = bytes(history[-min(512, n) :])
    wn = len(win)
    max_pat = min(24, wn - 1)
    for plen in range(max_pat, min_ctx - 1, -1):
        pat = win[wn - plen :]
        pos = win.rfind(pat, 0, wn - 1)
        if pos >= 0:
            start = pos + plen
            avail = min(k_len, wn - start)
            if avail > 0:
                return [int(win[start + i]) for i in range(avail)]
    return []


def _c196_sa_draft(
    corpus_idx: ShardedMemmapCorpusIndex | None,
    tail: bytes,
    k_len: int,
    min_k_hit: int = 5,
) -> list[int]:
    """Propose une continuation greedy depuis l'index `1 Go` `C196` si match long (`k_hit >= 5`)."""
    if corpus_idx is None or len(tail) < min_k_hit:
        return []
    cur = bytearray(tail[-corpus_idx.max_ctx :])
    out: list[int] = []
    dummy_u8 = np.zeros((1,), dtype=np.uint8)
    for _ in range(k_len):
        # Requête causalement pour la position suivant `cur` via une sonde factice
        probs_np, k_np = corpus_idx.predict_seq_np(dummy_u8, bytes(cur[-corpus_idx.max_ctx :]))
        if int(k_np[0]) < min_k_hit:
            break
        nxt = int(np.argmax(probs_np[0]))
        out.append(nxt)
        cur.append(nxt)
    return out


def _py5_draft(
    py5: CompactLODOPitmanYor | None,
    tail: bytes,
    k_len: int,
    greedy: bool = True,
    rng: np.random.Generator | None = None,
) -> tuple[list[int], list[Tensor]]:
    """Propose `k_len` octets autorégressivement via `PY5` (avec lois exactes `q_j` pour Leviathan)."""
    if py5 is None:
        return [], []
    cur = tail[-py5.max_order :]
    draft_ids: list[int] = []
    q_list: list[Tensor] = []
    dummy = torch.zeros((1, 1), dtype=torch.long)
    for _ in range(k_len):
        p_t, _ = py5.predict_batch_readonly(dummy, (cur,), lodo_subtract=False)
        q_vec = p_t[0, 0].clamp(min=1e-9)
        q_vec = q_vec / q_vec.sum()
        if greedy or rng is None:
            b_id = int(q_vec.argmax().item())
        else:
            b_id = int(rng.choice(BYTE_VOCAB_SIZE, p=q_vec.numpy()))
        draft_ids.append(b_id)
        q_list.append(q_vec)
        cur = (cur + bytes([b_id]))[-py5.max_order :]
    return draft_ids, q_list


def _build_draft_cascade(
    mode: str,
    k_draft: int,
    history: bytearray,
    py5: CompactLODOPitmanYor | None,
    corpus_idx: ShardedMemmapCorpusIndex | None,
    last_mtp: tuple[Tensor, ...] | None,
    greedy: bool = True,
    rng: np.random.Generator | None = None,
) -> tuple[list[int], list[Tensor]]:
    """Construit `(draft_ids, q_dists)` selon le mode (`mtp`, `py5`, `cascade`, `cascade_sa`)."""
    assert mode in ("mtp", "py5", "cascade", "cascade_sa")

    def _one_hot_q(b_id: int) -> Tensor:
        v = torch.zeros((BYTE_VOCAB_SIZE,), dtype=torch.float32)
        v[b_id] = 1.0
        return v

    if mode == "mtp":
        if last_mtp is not None and len(last_mtp) > 0:
            ids: list[int] = []
            qs: list[Tensor] = []
            for lg in last_mtp[:k_draft]:
                q_vec = F.softmax(lg.float(), dim=-1)
                b_id = (
                    int(q_vec.argmax().item())
                    if (greedy or rng is None)
                    else int(rng.choice(BYTE_VOCAB_SIZE, p=q_vec.numpy()))
                )
                ids.append(b_id)
                qs.append(q_vec)
            return ids, qs
        return [0], [_one_hot_q(0)]

    if mode == "py5":
        ids, qs = _py5_draft(py5, bytes(history[-8:]), k_draft, greedy=greedy, rng=rng)
        return (ids, qs) if ids else ([0], [_one_hot_q(0)])

    # Modes cascade : SAM -> (C196_SA) -> PY5 / MTP (si last_mtp valide après acceptation totale)
    sam_ids = _sam_match_draft(history, k_draft)
    if len(sam_ids) >= min(3, k_draft):
        ids_out = sam_ids[:k_draft]
        qs_out = [_one_hot_q(b) for b in ids_out]
        if len(ids_out) < k_draft and py5 is not None:
            tail_ext = (bytes(history[-8:]) + bytes(ids_out))[-8:]
            p_ids, p_qs = _py5_draft(py5, tail_ext, k_draft - len(ids_out), greedy=greedy, rng=rng)
            ids_out.extend(p_ids)
            qs_out.extend(p_qs)
        return ids_out, qs_out

    if mode == "cascade_sa" and corpus_idx is not None:
        sa_ids = _c196_sa_draft(corpus_idx, bytes(history[-64:]), k_draft)
        if len(sa_ids) >= 2:
            ids_out = sa_ids[:k_draft]
            qs_out = [_one_hot_q(b) for b in ids_out]
            if len(ids_out) < k_draft and py5 is not None:
                tail_ext = (bytes(history[-8:]) + bytes(ids_out))[-8:]
                p_ids, p_qs = _py5_draft(
                    py5, tail_ext, k_draft - len(ids_out), greedy=greedy, rng=rng
                )
                ids_out.extend(p_ids)
                qs_out.extend(p_qs)
            return ids_out, qs_out

    # Sinon : combine MTP (jusqu'à 3 pas si disponible et aligné) ou PY5 jusqu'à k_draft
    if last_mtp is not None and len(last_mtp) > 0:
        ids_m: list[int] = []
        qs_m: list[Tensor] = []
        for lg in last_mtp[: min(k_draft, len(last_mtp))]:
            q_vec = F.softmax(lg.float(), dim=-1)
            b_id = (
                int(q_vec.argmax().item())
                if (greedy or rng is None)
                else int(rng.choice(BYTE_VOCAB_SIZE, p=q_vec.numpy()))
            )
            ids_m.append(b_id)
            qs_m.append(q_vec)
        if len(ids_m) < k_draft and py5 is not None:
            tail_ext = (bytes(history[-8:]) + bytes(ids_m))[-8:]
            p_ids, p_qs = _py5_draft(py5, tail_ext, k_draft - len(ids_m), greedy=greedy, rng=rng)
            ids_m.extend(p_ids)
            qs_m.extend(p_qs)
        return ids_m, qs_m

    ids_p, qs_p = _py5_draft(py5, bytes(history[-8:]), k_draft, greedy=greedy, rng=rng)
    return (ids_p, qs_p) if ids_p else ([0], [_one_hot_q(0)])


def _leviathan_accept_step(
    p_vec: Tensor,
    q_vec: Tensor,
    draft_id: int,
    rng: np.random.Generator,
) -> tuple[bool, int]:
    """Rejet exact de Leviathan (`TV(p_spec, p) === 0.0`, `arXiv:2211.17192`)."""
    p_np = p_vec.detach().cpu().numpy().astype(np.float64)
    q_np = q_vec.detach().cpu().numpy().astype(np.float64)
    p_d = float(p_np[draft_id])
    q_d = float(q_np[draft_id])
    acc_prob = 1.0 if q_d <= 0.0 else min(1.0, p_d / q_d)
    if float(rng.random()) < acc_prob:
        return True, draft_id
    diff = np.maximum(0.0, p_np - q_np)
    s = float(diff.sum())
    if s <= 1e-15:
        probs_r = p_np / max(1e-15, float(p_np.sum()))
    else:
        probs_r = diff / s
    return False, int(rng.choice(BYTE_VOCAB_SIZE, p=probs_r))


@torch.inference_mode()
def generate_ar_baseline(
    model: UCLMC193Model,
    prompt_bytes: bytes,
    n_gen: int,
    n_loops: int,
    device: torch.device,
) -> tuple[bytes, UCLMC193MemoryState, float]:
    """Génération greedy autorégressive canonique `T=1` (référence exacte bit-à-bit)."""
    model.eval()
    st = model.init_memory(1, device)
    if prompt_bytes:
        st = model.ingest_context(bytes_to_tensor(prompt_bytes, device), st, n_loops=n_loops)

    out_bytes: list[int] = []
    probe = torch.zeros((1, 1), dtype=torch.long, device=device)
    t0 = time.perf_counter()
    for _ in range(n_gen):
        out = model.score_bytes(probe, st, n_loops=n_loops)
        b_id = int(out.probs[0, 0].argmax().item())
        out_bytes.append(b_id)
        st = model.ingest_context(
            torch.tensor([[b_id]], dtype=torch.long, device=device), st, n_loops=n_loops
        )
    el = time.perf_counter() - t0
    return bytes(out_bytes), st, el


@torch.inference_mode()
def generate_ar_1pass_baseline(
    model: UCLMC193Model,
    prompt_bytes: bytes,
    n_gen: int,
    n_loops: int,
    device: torch.device,
) -> tuple[bytes, UCLMC193MemoryState, float]:
    """Génération greedy autorégressive 1-passe (`T=1`, référence équitable sans double forward)."""
    model.eval()
    st = model.init_memory(1, device)
    if prompt_bytes:
        st = model.ingest_context(bytes_to_tensor(prompt_bytes, device), st, n_loops=n_loops)

    out_bytes: list[int] = []
    probe = torch.zeros((1, 1), dtype=torch.long, device=device)
    t0 = time.perf_counter()
    for _ in range(n_gen):
        tr = _verify_candidates_with_trace(model, probe, st, n_loops=n_loops)
        b_id = int(tr.probs[0, 0].argmax().item())
        out_bytes.append(b_id)
        st = _rollback_state_after_accept(model, st, tr, 0, [b_id])
    el = time.perf_counter() - t0
    return bytes(out_bytes), st, el


@dataclass(frozen=True)
class _SpecGenResult:
    """Résultat typé d'une génération spéculative exacte."""

    generated_bytes: bytes
    final_state: UCLMC193MemoryState
    n_verifies: int
    bytes_per_verify: float
    elapsed_s: float
    draft_s: float
    verify_s: float
    rollback_s: float
    bytes_per_sec: float


@dataclass(frozen=True)
class _ArRef:
    """Référence autorégressive `T=1` (1-passe équitable et 2-passes héritée) par domaine."""

    out_bytes: bytes
    elapsed_1pass_s: float
    bytes_per_sec_1pass: float
    elapsed_2pass_s: float
    bytes_per_sec_2pass: float


@torch.inference_mode()
def generate_speculative_exact(
    model: UCLMC193Model,
    prompt_bytes: bytes,
    n_gen: int,
    mode: str,
    k_draft: int,
    n_loops: int,
    device: torch.device,
    corpus_idx: ShardedMemmapCorpusIndex | None = None,
    greedy: bool = True,
    seed: int = 206,
) -> _SpecGenResult:
    """Génère `n_gen` octets exactement sans perte (`exact_bits=True`, `ReplaySSM` $O(1)$)."""
    model.eval()
    st = model.init_memory(1, device)
    if prompt_bytes:
        st = model.ingest_context(bytes_to_tensor(prompt_bytes, device), st, n_loops=n_loops)

    history = bytearray(prompt_bytes)
    out_bytes: list[int] = []
    n_verifies = 0
    draft_time_s = 0.0
    verify_time_s = 0.0
    rollback_time_s = 0.0
    last_mtp: tuple[Tensor, ...] | None = None
    rng = np.random.default_rng(seed)

    t_all0 = time.perf_counter()
    while len(out_bytes) < n_gen:
        rem = n_gen - len(out_bytes)
        k_cur = min(k_draft, rem)

        td0 = time.perf_counter()
        draft_ids, q_dists = _build_draft_cascade(
            mode, k_cur, history, model.py5_memory, corpus_idx, last_mtp, greedy=greedy, rng=rng
        )
        draft_ids = draft_ids[:k_cur]
        q_dists = q_dists[:k_cur]
        k_eff = len(draft_ids)
        draft_time_s += time.perf_counter() - td0

        cand_ext = torch.tensor([draft_ids + [0]], dtype=torch.long, device=device)
        tv0 = time.perf_counter()
        tr = _verify_candidates_with_trace(model, cand_ext, st, n_loops=n_loops)
        verify_time_s += time.perf_counter() - tv0
        n_verifies += 1

        accepted = 0
        emitted: list[int] = []
        for j in range(k_eff):
            p_j = tr.probs[0, j]
            if greedy:
                b_true = int(p_j.argmax().item())
                ok = b_true == draft_ids[j]
            else:
                ok, b_true = _leviathan_accept_step(p_j, q_dists[j], draft_ids[j], rng)
            emitted.append(b_true)
            if not ok:
                break
            accepted += 1

        # Si tous les `k_eff` brouillons sont acceptés et qu'il reste >=1 octet, émettre le bonus `p[k_eff]`
        if accepted == k_eff and (len(out_bytes) + len(emitted)) < n_gen:
            p_bonus = tr.probs[0, k_eff]
            b_bonus = (
                int(p_bonus.argmax().item())
                if greedy
                else int(
                    rng.choice(BYTE_VOCAB_SIZE, p=p_bonus.detach().cpu().numpy().astype(np.float64))
                )
            )
            emitted.append(b_bonus)
            m_rb = k_eff
        else:
            m_rb = accepted if accepted < k_eff else (k_eff - 1)
            # `emitted` a longueur `m_rb + 1` exactement
            emitted = emitted[: m_rb + 1]

        trb0 = time.perf_counter()
        st = _rollback_state_after_accept(model, st, tr, m_rb, emitted)
        rollback_time_s += time.perf_counter() - trb0

        # `MTP` n'est conditionné sur l'état accepté `m_rb` que s'il a évalué le bon préfixe
        # Après rejet `b_m != d_m` (`m_rb < k_eff`), `hf(b_m)` n'a pas encore été calculé (`#333`).
        if m_rb == k_eff and tr.mtp_logits:
            last_mtp = tuple(lg[0, m_rb] for lg in tr.mtp_logits)
        else:
            last_mtp = None

        out_bytes.extend(emitted)
        history.extend(emitted)

    total_el = time.perf_counter() - t_all0
    return _SpecGenResult(
        generated_bytes=bytes(out_bytes[:n_gen]),
        final_state=st,
        n_verifies=n_verifies,
        bytes_per_verify=round(float(n_gen) / float(max(1, n_verifies)), 3),
        elapsed_s=total_el,
        draft_s=draft_time_s,
        verify_s=verify_time_s,
        rollback_s=rollback_time_s,
        bytes_per_sec=round(float(n_gen) / max(1e-6, total_el), 2),
    )


# =============================================================================
# 3. Invariants N0 (`--n0-only`, 0 mock) : parité greedy, B7 rollback, Leviathan TV=0, P6
# =============================================================================


def verify_c206_n0_invariants(seed: int = 206) -> dict[str, object]:
    """Vérifie tous les invariants `N0` de `C206-1` (`has_prev0=True/False`, `B7` `r_excess>0`, `TV=0`, `P6`)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    dev = torch.device("cpu")

    sample_tr = (
        VALID_CORPUS_PATH.read_bytes()[:65536] if VALID_CORPUS_PATH.exists() else b"Bonjour " * 512
    )
    py5_raw = CompactLODOPitmanYor.from_bytes(sample_tr, max_order=5, discount=0.72)
    mdl = build_arena_models(s_width=64, py5_memory=py5_raw, only_models=("UCLM_C193",))[
        "UCLM_C193"
    ]
    assert isinstance(mdl, UCLMC193Model)
    mdl.to(dev).eval()

    # 1) Égalité bit-à-bit `has_prev0=True` (prompt non vide) ET `has_prev0=False` (prompt vide)
    prompt_nonempty = b"Dans ce dossier, l'agent examine la loi "
    max_state_err = 0.0
    max_probs_err = 0.0
    for tag, prm in (("has_prev0_True", prompt_nonempty), ("has_prev0_False", b"")):
        ar_bytes, ar_st, _ = generate_ar_baseline(mdl, prm, n_gen=18, n_loops=2, device=dev)
        for mode in ("mtp", "py5", "cascade"):
            sp_res = generate_speculative_exact(
                mdl,
                prm,
                n_gen=18,
                mode=mode,
                k_draft=4,
                n_loops=2,
                device=dev,
                greedy=True,
                seed=seed,
            )
            sp_bytes = sp_res.generated_bytes
            sp_st = sp_res.final_state
            assert sp_bytes == ar_bytes, (
                f"Mismatch greedy {tag}/{mode}: {sp_bytes!r} vs {ar_bytes!r}"
            )
            # Vérifie parité exacte des tenseurs d'état finaux + probabilités suivantes
            for idx in range(len(ar_st.enc_states)):
                s_a, s_b = ar_st.enc_states[idx], sp_st.enc_states[idx]
                assert s_a is not None and s_b is not None
                max_state_err = max(max_state_err, float((s_a - s_b).abs().max().item()))
            assert int(ar_st.keys_1.shape[1]) == int(sp_st.keys_1.shape[1]), (
                f"Ark len mismatch {tag}"
            )
            max_state_err = max(
                max_state_err, float((ar_st.log_weights - sp_st.log_weights).abs().max().item())
            )
            probe = torch.zeros((1, 1), dtype=torch.long, device=dev)
            with torch.inference_mode():
                p_ar = mdl.score_bytes(probe, ar_st, n_loops=2).probs
                p_sp = mdl.score_bytes(probe, sp_st, n_loops=2).probs
            max_probs_err = max(max_probs_err, float((p_ar - p_sp).abs().max().item()))

    assert max_state_err < 1e-5, f"State rollback err: {max_state_err}"
    assert max_probs_err < 1e-5, f"Next probs rollback err: {max_probs_err}"

    # 2) Test explicite `B7` (`r_excess > 0`) : force write_gate ouvert pour garantir réécriture M_t !
    mdl_b7 = build_arena_models(s_width=64, py5_memory=py5_raw, only_models=("UCLM_C193",))[
        "UCLM_C193"
    ]
    assert isinstance(mdl_b7, UCLMC193Model)
    mdl_b7.load_state_dict(mdl.state_dict())
    with torch.no_grad():
        assert mdl_b7.write_gate is not None and mdl_b7.overwrite_gate is not None
        mdl_b7.write_gate.bias.fill_(2.5)
        mdl_b7.overwrite_gate.bias.fill_(3.0)
    mdl_b7.to(dev).eval()
    phrase_b7 = b"Alpha beta gamma delta "
    st_b7_init = mdl_b7.ingest_context(
        bytes_to_tensor(phrase_b7 * 2, dev), mdl_b7.init_memory(1, dev), n_loops=2
    )
    cand_b7 = bytes_to_tensor(phrase_b7 + b"\x00", dev)
    tr_b7 = _verify_candidates_with_trace(mdl_b7, cand_b7, st_b7_init, n_loops=2)
    # Vérifie que `r_excess > 0` a réellement atténué les anciens poids (sur la passe complète)
    lw_att_diff = float(
        (tr_b7.lw_final[:, : tr_b7.n_old] - st_b7_init.log_weights).abs().max().item()
    )
    assert lw_att_diff > 1e-2, f"Attenuation B7 insuffisante: {lw_att_diff}"
    emitted_b7 = list(phrase_b7[:8]) + [ord("X")]
    st_rb = _rollback_state_after_accept(
        mdl_b7, st_b7_init, tr_b7, m_accepted=8, emitted_bytes=emitted_b7
    )
    st_ref = mdl_b7.ingest_context(bytes_to_tensor(bytes(emitted_b7), dev), st_b7_init, n_loops=2)
    b7_lw_err = float((st_rb.log_weights - st_ref.log_weights).abs().max().item())
    b7_k_err = float((st_rb.keys_1 - st_ref.keys_1).abs().max().item())
    assert b7_lw_err < 1e-5 and b7_k_err < 1e-5, f"B7 rollback err: lw={b7_lw_err}, k={b7_k_err}"

    # 3) Exactitude analytique Leviathan (`TV(p_spec, p) === 0`) + Kraft = 1.0
    rng_tv = np.random.default_rng(seed)
    p_true = torch.softmax(torch.randn(BYTE_VOCAB_SIZE, dtype=torch.float64), dim=-1)
    q_cand = torch.softmax(torch.randn(BYTE_VOCAB_SIZE, dtype=torch.float64), dim=-1)
    # Calcule analytiquement la loi marginale exacte P_spec(x) = sum_d q(d) * P(emit x | draft=d)
    p_np = p_true.numpy()
    q_np = q_cand.numpy()
    alpha_vec = np.minimum(1.0, np.divide(p_np, q_np, out=np.ones_like(p_np), where=q_np > 0))
    rej_prob = float(np.sum(q_np * (1.0 - alpha_vec)))
    diff_pos = np.maximum(0.0, p_np - q_np)
    res_dist = diff_pos / float(diff_pos.sum())
    p_spec_exact = q_np * alpha_vec + rej_prob * res_dist
    tv_err = float(0.5 * np.abs(p_spec_exact - p_np).sum())
    kraft_err = float(abs(float(p_spec_exact.sum()) - 1.0))
    assert tv_err <= 1e-12 and kraft_err <= 1e-12, f"Leviathan TV={tv_err}, Kraft={kraft_err}"
    # Aussi vérif Dirac SAM (q = e_{d_0})
    d0 = int(rng_tv.integers(0, BYTE_VOCAB_SIZE))
    q_dirac = np.zeros(BYTE_VOCAB_SIZE, dtype=np.float64)
    q_dirac[d0] = 1.0
    diff_d = np.maximum(0.0, p_np - q_dirac)
    p_spec_dirac = q_dirac * p_np[d0] + (1.0 - p_np[d0]) * (diff_d / float(diff_d.sum()))
    tv_dirac_err = float(0.5 * np.abs(p_spec_dirac - p_np).sum())
    assert tv_dirac_err <= 1e-12, f"Leviathan Dirac TV={tv_dirac_err}"

    # 4) Invariance P6 VNM : génération greedy spéculative ne change jamais les log-probs Suite D
    eps_d = generate_lang_p6_episodes("test_hidden", n_episodes=4, n_facts=6, base_seed=seed)
    p6_diffs = 0
    with torch.inference_mode():
        for ep in eps_d:
            mem_ar = mdl.ingest_context(
                bytes_to_tensor(ep.passage + ep.query_prefix, dev),
                mdl.init_memory(1, dev),
                n_loops=2,
            )
            # Simule `verify_candidates` sur le préfixe + rollback exact
            st0 = mdl.init_memory(1, dev)
            full_p = ep.passage + ep.query_prefix
            tr_p = _verify_candidates_with_trace(
                mdl, bytes_to_tensor(full_p + b"\x00", dev), st0, n_loops=2
            )
            mem_sp = _rollback_state_after_accept(mdl, st0, tr_p, len(full_p) - 1, list(full_p))
            probe = torch.zeros((1, 1), dtype=torch.long, device=dev)
            pr_ar = mdl.score_bytes(probe, mem_ar, n_loops=2).probs[0, 0]
            pr_sp = mdl.score_bytes(probe, mem_sp, n_loops=2).probs[0, 0]
            v_ar = torch.tensor([float(pr_ar[c[0]].item()) for c in ep.candidates]).clamp(min=1e-8)
            v_sp = torch.tensor([float(pr_sp[c[0]].item()) for c in ep.candidates]).clamp(min=1e-8)
            act_a, ans_a, _ = lang_vnm_decide(
                (v_ar / v_ar.sum()).unsqueeze(0), DEFAULT_LANG_VNM_UTILITY
            )
            act_s, ans_s, _ = lang_vnm_decide(
                (v_sp / v_sp.sum()).unsqueeze(0), DEFAULT_LANG_VNM_UTILITY
            )
            if int(act_a[0].item()) != int(act_s[0].item()) or int(ans_a[0].item()) != int(
                ans_s[0].item()
            ):
                p6_diffs += 1
    assert p6_diffs == 0, f"P6 VNM mismatch: {p6_diffs}"

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "exact_greedy_match": True,
        "max_state_rollback_err": round(max_state_err, 8),
        "max_next_probs_err": round(max_probs_err, 8),
        "b7_r_excess_lw_rollback_err": round(b7_lw_err, 8),
        "b7_r_excess_key_rollback_err": round(b7_k_err, 8),
        "leviathan_tv_err": tv_err,
        "leviathan_dirac_tv_err": tv_dirac_err,
        "kraft_max_err": kraft_err,
        "p6_vnm_mismatches": p6_diffs,
    }


# =============================================================================
# 4. Banc réel sur `c199_UCLM_S512_agent.pt` (`35,43 M`) & Projection GPU L4
# =============================================================================


def _build_real_prompts() -> dict[str, bytes]:
    """Construit 4 prompts réels sur domaines distincts (`FR inédit`, `Python`, `Maths`, `Répétition`)."""
    fr_full = VALID_CORPUS_PATH.read_bytes()[VAL_BYTE_CUTOFF:]
    p_fr = fr_full[:160]

    he_pairs = _load_reference_pairs("humanevalplus", limit=2)
    p_code = he_pairs[0][0][:180] if he_pairs else b"def sort_numbers(numbers: str) -> str:\n    "

    gsm_pairs = _load_reference_pairs("gsm8k", limit=2)
    p_math = (
        gsm_pairs[0][0][:180]
        if gsm_pairs
        else b"Question: If a train travels 60 km/h for 2 hours, distance = "
    )

    base_fact = (
        b"Journal agentique:\n"
        b"- Module: c199_agent | Etat: verifie | Score: 0.9254\n"
        b"- Action: verifier_tests -> resultat: 38 passed in 9.94s\n"
    )
    p_rep = (
        base_fact
        + b"Resume exact:\n- Module: c199_agent | Etat: verifie | Score: 0.9254\n- Action: verifier_tests -> "
    )

    return {
        "fr_inedit": p_fr,
        "python_code": p_code,
        "maths_gsm8k": p_math,
        "repetition_contexte": p_rep,
    }


def _gpu_l4_projection(bytes_per_verify: float, k_draft: int) -> dict[str, float]:
    """Projection Roofline sur `NVIDIA L4` (`300 Go/s`, `74 Mo` lus -> `batch=1` memory-bound)."""
    # Sur L4 (300 Go/s), 1 passe T=1 lit ~74 Mo (~0.25 ms pur HBM + ~0.6 ms overhead noyau ≈ 0.85 ms).
    # En T=K+1, la bande passante poids/Ark est identique (~1.04x à K=8, ~1.08x à K=16).
    c_draft = 0.04  # ~0.04 ms pour SAM/PY5/MTP
    verif_overhead = 1.0 + 0.005 * float(k_draft)
    speedup_l4 = bytes_per_verify / (verif_overhead + c_draft)
    return {
        "estimated_l4_speedup_x": round(speedup_l4, 2),
        "estimated_l4_bytes_per_sec": round(speedup_l4 * 1150.0, 1),
    }


def _run_c194_diagnostic(
    ckpt_path: Path,
    mem_path: Path,
    prompts: dict[str, bytes],
    corpus_idx: ShardedMemmapCorpusIndex | None,
    n_gen: int,
    n_loops: int,
    device: torch.device,
    seed: int,
) -> dict[str, object]:
    """Mesure de contrôle sur `c194_UCLM_C193_S512_slice1.pt` (avant perturbation `LOO-ROLL` `c199`)."""
    print(f"  [Diagnostic pré-LOO-ROLL] Chargement {ckpt_path.name}...", flush=True)
    py5_c194 = load_memory(mem_path, device)[1] if mem_path.exists() else None
    mdl = build_arena_models(s_width=512, py5_memory=py5_c194, only_models=("UCLM_C193",))[
        "UCLM_C193"
    ]
    assert isinstance(mdl, UCLMC193Model)
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    mdl.load_state_dict(sd, strict=True)
    mdl.to(device).eval()

    refs: dict[str, _ArRef] = {}
    for dom, p_bytes in prompts.items():
        gen_1p, _, el_1p = generate_ar_1pass_baseline(
            mdl, p_bytes, n_gen=n_gen, n_loops=n_loops, device=device
        )
        bps_1p = round(float(n_gen) / max(1e-6, el_1p), 2)
        refs[dom] = _ArRef(
            out_bytes=gen_1p,
            elapsed_1pass_s=el_1p,
            bytes_per_sec_1pass=bps_1p,
            elapsed_2pass_s=el_1p,
            bytes_per_sec_2pass=bps_1p,
        )

    diag_cfgs: list[tuple[str, str, int, ShardedMemmapCorpusIndex | None]] = [
        ("Cascade_SAM_PY5_MTP_K8", "cascade", 8, None),
    ]
    if corpus_idx is not None:
        diag_cfgs.append(("Cascade_SA1GB_K8", "cascade_sa", 8, corpus_idx))

    cfgs_out: dict[str, object] = {}
    for cfg_name, mode, k_d, c_idx in diag_cfgs:
        taus: list[float] = []
        bps_l: list[float] = []
        sp_l: list[float] = []
        dom_out: dict[str, object] = {}
        exact_all = True
        for dom, p_bytes in prompts.items():
            res = generate_speculative_exact(
                mdl,
                p_bytes,
                n_gen=n_gen,
                mode=mode,
                k_draft=k_d,
                n_loops=n_loops,
                device=device,
                corpus_idx=c_idx,
                greedy=True,
                seed=seed,
            )
            ok = res.generated_bytes == refs[dom].out_bytes
            assert ok, f"Exact match violé sur c194_slice1/{cfg_name}/{dom}!"
            exact_all = exact_all and ok
            sp = res.bytes_per_sec / max(1e-6, refs[dom].bytes_per_sec_1pass)
            taus.append(res.bytes_per_verify)
            bps_l.append(res.bytes_per_sec)
            sp_l.append(sp)
            dom_out[dom] = {
                "bytes_per_verify": res.bytes_per_verify,
                "speedup_cpu_1pass_x": round(sp, 2),
                "generated_text": res.generated_bytes.decode("utf-8", errors="replace"),
                "exact_greedy_match": ok,
            }
        mean_tau = sum(taus) / float(len(taus))
        mean_bps = sum(bps_l) / float(len(bps_l))
        mean_sp = sum(sp_l) / float(len(sp_l))
        proj = _gpu_l4_projection(mean_tau, k_d)
        cfgs_out[cfg_name] = {
            "exact_greedy_match": exact_all,
            "mean_bytes_per_verify": round(mean_tau, 3),
            "mean_bytes_per_sec_cpu": round(mean_bps, 2),
            "mean_speedup_cpu_1pass_x": round(mean_sp, 2),
            "gpu_l4_projection": proj,
            "domains": dom_out,
        }
        print(
            f"  [c194_slice1 {cfg_name:22s}] tau={mean_tau:5.2f} B/verif | "
            f"CPU={mean_bps:6.1f} B/s (1p={mean_sp:.2f}x) | L4_proj={proj['estimated_l4_speedup_x']:.2f}x",
            flush=True,
        )
    return {
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "ar_1pass_bytes_per_sec": {dom: v.bytes_per_sec_1pass for dom, v in refs.items()},
        "configs": cfgs_out,
    }


def run_c206_benchmark(n_gen: int = 24, n_loops: int = 2, seed: int = 206) -> dict[str, object]:
    """Exécute `N0` + banc réel `C206-1` sur `outputs/checkpoints/c199_UCLM_S512_agent.pt`."""
    t0 = time.perf_counter()
    print(
        "=== C206-1 Inférence Spéculative 100 % Sans Perte sur c199_UCLM_S512_agent ===", flush=True
    )

    n0 = verify_c206_n0_invariants(seed=seed)
    print(
        f"  N0 PASS ({n0['elapsed_s']}s) | exact_match={n0['exact_greedy_match']} "
        f"| state_err={n0['max_state_rollback_err']} | b7_lw_err={n0['b7_r_excess_lw_rollback_err']} "
        f"| TV_err={n0['leviathan_tv_err']}",
        flush=True,
    )

    assert DEFAULT_CKPT_PATH.exists(), f"Checkpoint manquant: {DEFAULT_CKPT_PATH}"
    dev = torch.device("cpu")
    py5_loaded = None
    if DEFAULT_MEM_PATH.exists():
        _, py5_loaded = load_memory(DEFAULT_MEM_PATH, dev)
    mdl = build_arena_models(s_width=512, py5_memory=py5_loaded, only_models=("UCLM_C193",))[
        "UCLM_C193"
    ]
    assert isinstance(mdl, UCLMC193Model)
    blob = torch.load(DEFAULT_CKPT_PATH, map_location=dev, weights_only=False)
    sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    mdl.load_state_dict(sd, strict=True)
    mdl.to(dev).eval()

    corpus_idx: ShardedMemmapCorpusIndex | None = None
    if (CACHE_1GB_DIR / "general_fr" / "sa.i32").exists():
        corpus_idx, _ = ShardedMemmapCorpusIndex.build_or_load_1gb(cache_dir=CACHE_1GB_DIR)
        print(f"  [C196 SA 1Go chargé] {corpus_idx.n_bytes / 1e9:.2f} Go en memmap OS", flush=True)

    prompts = _build_real_prompts()
    ar_refs: dict[str, _ArRef] = {}
    for dom, p_bytes in prompts.items():
        gen_b, _, el_2p = generate_ar_baseline(
            mdl, p_bytes, n_gen=n_gen, n_loops=n_loops, device=dev
        )
        gen_1p, _, el_1p = generate_ar_1pass_baseline(
            mdl, p_bytes, n_gen=n_gen, n_loops=n_loops, device=dev
        )
        assert gen_1p == gen_b, f"Divergence AR 1-passe vs 2-passes sur {dom}!"
        bps_1p = round(float(n_gen) / max(1e-6, el_1p), 2)
        bps_2p = round(float(n_gen) / max(1e-6, el_2p), 2)
        ar_refs[dom] = _ArRef(
            out_bytes=gen_b,
            elapsed_1pass_s=el_1p,
            bytes_per_sec_1pass=bps_1p,
            elapsed_2pass_s=el_2p,
            bytes_per_sec_2pass=bps_2p,
        )
        print(
            f"  [AR T=1 {dom:20s}] 1p={el_1p:.3f}s ({bps_1p} B/s) | "
            f"2p={el_2p:.3f}s ({bps_2p} B/s) | out={gen_b[:24]!r}",
            flush=True,
        )

    configs: list[tuple[str, str, int, ShardedMemmapCorpusIndex | None]] = [
        ("MTP_k4_only_K3", "mtp", 3, None),
        ("PY5_only_K8", "py5", 8, None),
        ("Cascade_SAM_PY5_MTP_K4", "cascade", 4, None),
        ("Cascade_SAM_PY5_MTP_K8", "cascade", 8, None),
        ("Cascade_SAM_PY5_MTP_K16", "cascade", 16, None),
    ]
    if corpus_idx is not None:
        configs.extend(
            [
                ("Cascade_SA1GB_K4", "cascade_sa", 4, corpus_idx),
                ("Cascade_SA1GB_K8", "cascade_sa", 8, corpus_idx),
                ("Cascade_SA1GB_K16", "cascade_sa", 16, corpus_idx),
            ]
        )

    bench_results: dict[str, object] = {}
    all_samples: list[tuple[float, dict[str, object]]] = []
    for cfg_name, mode, k_d, c_idx in configs:
        per_dom: dict[str, object] = {}
        tau_list: list[float] = []
        bps_list: list[float] = []
        sp_1p_list: list[float] = []
        sp_2p_list: list[float] = []
        exact_all = True
        for dom, p_bytes in prompts.items():
            res = generate_speculative_exact(
                mdl,
                p_bytes,
                n_gen=n_gen,
                mode=mode,
                k_draft=k_d,
                n_loops=n_loops,
                device=dev,
                corpus_idx=c_idx,
                greedy=True,
                seed=seed,
            )
            gen_b = res.generated_bytes
            ref_b = ar_refs[dom].out_bytes
            ok_match = gen_b == ref_b
            assert ok_match, f"Exact match violé sur {cfg_name}/{dom}!"
            exact_all = exact_all and ok_match

            tau_v = res.bytes_per_verify
            bps_v = res.bytes_per_sec
            sp_1p = bps_v / max(1e-6, ar_refs[dom].bytes_per_sec_1pass)
            sp_2p = bps_v / max(1e-6, ar_refs[dom].bytes_per_sec_2pass)
            tau_list.append(tau_v)
            bps_list.append(bps_v)
            sp_1p_list.append(sp_1p)
            sp_2p_list.append(sp_2p)
            per_dom[dom] = {
                "bytes_per_verify": tau_v,
                "n_verifies": res.n_verifies,
                "bytes_per_sec_cpu": bps_v,
                "speedup_cpu_1pass_x": round(sp_1p, 2),
                "speedup_cpu_2pass_x": round(sp_2p, 2),
                "exact_greedy_match": ok_match,
            }
            all_samples.append(
                (
                    tau_v,
                    {
                        "config": cfg_name,
                        "domain": dom,
                        "bytes_per_verify": tau_v,
                        "speedup_cpu_1pass_x": round(sp_1p, 2),
                        "speedup_cpu_2pass_x": round(sp_2p, 2),
                        "prompt_tail": p_bytes[-64:].decode("utf-8", errors="replace"),
                        "generated_text": gen_b.decode("utf-8", errors="replace"),
                    },
                )
            )

        mean_tau = sum(tau_list) / float(len(tau_list))
        mean_bps = sum(bps_list) / float(len(bps_list))
        mean_sp_1p = sum(sp_1p_list) / float(len(sp_1p_list))
        mean_sp_2p = sum(sp_2p_list) / float(len(sp_2p_list))
        proj = _gpu_l4_projection(mean_tau, k_d)
        bench_results[cfg_name] = {
            "exact_greedy_match": exact_all,
            "mean_bytes_per_verify": round(mean_tau, 3),
            "mean_bytes_per_sec_cpu": round(mean_bps, 2),
            "mean_speedup_cpu_1pass_x": round(mean_sp_1p, 2),
            "mean_speedup_cpu_2pass_x": round(mean_sp_2p, 2),
            "gpu_l4_projection": proj,
            "domains": per_dom,
        }
        print(
            f"  [{cfg_name:24s}] tau={mean_tau:5.2f} B/verif | CPU={mean_bps:6.1f} B/s "
            f"(1p={mean_sp_1p:.2f}x, 2p={mean_sp_2p:.2f}x) "
            f"| L4_proj={proj['estimated_l4_speedup_x']:.2f}x | exact={exact_all}",
            flush=True,
        )

    fastest_sample = max(all_samples, key=lambda r: r[0])[1]
    slowest_sample = min(all_samples, key=lambda r: r[0])[1]

    c194_diag: dict[str, object] | None = None
    c194_ckpt = ROOT / "outputs" / "checkpoints" / "c194_UCLM_C193_S512_slice1.pt"
    c194_mem = ROOT / "outputs" / "checkpoints" / "c194_UCLM_C193_S512_slice1_mem.pt"
    if c194_ckpt.exists():
        c194_diag = _run_c194_diagnostic(
            c194_ckpt,
            c194_mem,
            prompts,
            corpus_idx,
            n_gen=n_gen,
            n_loops=n_loops,
            device=dev,
            seed=seed,
        )

    payload: dict[str, object] = {
        "experiment_id": "C206_SPECULATIVE_INFERENCE",
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "checkpoint": str(DEFAULT_CKPT_PATH.relative_to(ROOT)),
        "c196_1gb_loaded": corpus_idx is not None,
        "n_gen_per_prompt": n_gen,
        "n_loops": n_loops,
        "n0_invariants": n0,
        "ar_baseline": {
            dom: {
                "bytes_per_sec_1pass_cpu": v.bytes_per_sec_1pass,
                "elapsed_1pass_s": round(v.elapsed_1pass_s, 3),
                "bytes_per_sec_2pass_cpu": v.bytes_per_sec_2pass,
                "elapsed_2pass_s": round(v.elapsed_2pass_s, 3),
            }
            for dom, v in ar_refs.items()
        },
        "configs": bench_results,
        "samples": {"fast_high_accept": fastest_sample, "slow_low_accept": slowest_sample},
        "c194_slice1_diagnostic": c194_diag,
    }
    RESULTS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Résultats C206 -> {RESULTS_OUT_PATH}", flush=True)
    return payload


def main() -> None:
    """Point d'entrée CLI pour `C206-1` (`--n0-only` et banc réel `c199_agent`)."""
    parser = argparse.ArgumentParser(description="C206-1 — Inférence spéculative exacte ReplaySSM")
    parser.add_argument("--n0-only", action="store_true", help="Vérifie uniquement `N0`")
    parser.add_argument("--n-gen", type=int, default=24, help="Octets générés par domaine")
    parser.add_argument("--seed", type=int, default=206, help="Graine")
    args = parser.parse_args()

    if args.n0_only:
        rep = verify_c206_n0_invariants(seed=args.seed)
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
        return

    run_c206_benchmark(n_gen=args.n_gen, seed=args.seed)


if __name__ == "__main__":
    main()
