"""Lab d'ablations algorithmiques C195 (`A0`..`A4`, règle 1 variable / 1 métrique / 1 baseline).

Exécute et évalue cinq expériences contrôlées sur `UCLMC193Model` (`oracle/c193_frontier_arena.py`)
sans modifier aucun fichier figé (`c193_frontier_arena.py`, `c195_speed_kernels.py`, `data/`) :
  - `A0` : Baseline réelle (`UCLMC193Model` non pondéré, BPTT complet).
  - `A1` : `PY5`-guided `Rho-1` Surprise-Weighted Backprop (LODO strict, poids normalisés à moyenne 1,
           évalué en `val_bpc` NON pondérée à iso-pas ET iso-temps).
  - `A2` : 1-Step Jacobian-Free Loop Backprop (`TRM`/`DEQ`, boucles `0..R-2` sous `no_grad`) vs BPTT
           complet pour `R=4` et `R=8` (`ms/step`, pic d'activations sauvegardées, `val_bpc`, rappel 2-sauts).
  - `A3` : `μP` + croissance progressive préservant la fonction `S=64 -> S=128` à 50 % du budget FLOPs
           (`6 · act_p · tokens`) comparée à budget FLOPs total égal contre `S=128` *from scratch*.
  - `A4` : Correctif cécité 2-sauts `BWT` (`#181`) via ≥ 2 chaînes parallèles révisées + 1 chaîne intacte
           symétrisées dans les épisodes `train` (strictement disjoints de `test_hidden`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from oracle.c73_gdn_muon_prose import Muon2D
from oracle.c185_msshkda import MSSHKDALayer
from oracle.c189_lang_bench import (
    BYTE_VOCAB_SIZE,
    VAL_BYTE_CUTOFF,
    VALID_CORPUS_PATH,
    LangMemoryEpisode,
    LangP6Episode,
    evaluate_suite_b_p8_b7,
    evaluate_suite_d_p6_vnm,
    generate_lang_memory_episodes,
    generate_lang_p6_episodes,
)
from oracle.c191_uclm_gpu_scale import (
    CompactLODOPitmanYor,
    _DynamicTrainEpisodeSampler,
    _run_core_step_3tok,
    compute_mtp_loss_tensors,
)
from oracle.c193_frontier_arena import (
    TRAIN_MULTIDOMAIN_DIR,
    WIKITEXT_TEST_PATH,
    BoundedLODOPitmanYor,
    MultiDomainShardSampler,
    UCLMC193Model,
    _ArenaDynamicEpisodeSampler,
    _ArenaEpStepBatch,
    _compute_arena_episode_loss,
    _eval_suite_a_arena,
    _load_reference_pairs,
    _load_windows_from_bytes,
    build_c193_param_groups,
    count_active_and_total_params,
    evaluate_arena_model,
    evaluate_persistent_memory_1shot,
    evaluate_reference_bpc_benchmark,
)

DEFAULT_OUT_PATH = _ROOT / "experiments" / "research" / "results" / "c195_ablation_algo.json"
_EPS = 1e-6


class A1ProseMetrics(TypedDict):
    """Métriques d'évaluation non pondérées pour `A0` / `A1`."""

    steps_done: int
    elapsed_s: float
    ms_per_step: float
    suite_a_fr_val_bpc: float
    suite_a_fr_test_bpc: float
    wikitext_en_bpc: float
    humaneval_bpc: float
    gsm8k_bpc: float


class A2LoopArmMetrics(TypedDict):
    """Métriques d'un bras `A0` vs `A2` (`R=4` ou `R=8`)."""

    r_loops: int
    jfb: bool
    steps_done: int
    train_elapsed_s: float
    prose_ms_per_step: float
    ep_ms_per_step: float
    prose_peak_act_mb: float
    ep_peak_act_mb: float
    suite_a_fr_val_bpc: float
    suite_a_fr_test_bpc: float
    suite_b_pre_b7: float
    suite_b_post_b7: float
    suite_b_untouched_after: float
    suite_b_cold_post_b7: float
    suite_b_cold_untouched: float


class A3GrowthMetrics(TypedDict):
    """Métriques de comparaison `S=128` *from scratch* vs croissance `S=64 -> S=128`."""

    act_params_64: int
    act_params_128: int
    steps_phase1_64: int
    steps_phase2_128: int
    steps_scratch_128: int
    flops_64_phase1: float
    flops_128_total: float
    flops_scratch_total: float
    elapsed_s: float
    val_bpc_before_grow_64: float | None
    val_bpc_after_grow_128: float | None
    suite_a_fr_val_bpc: float
    suite_a_fr_test_bpc: float
    wikitext_en_bpc: float
    humaneval_bpc: float
    gsm8k_bpc: float


def _set_deterministic_seed(seed: int) -> None:
    """Fixe toutes les graines RNG pour comparaison stricte `1 variable / 1 baseline`."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _cosine_lr_multiplier(step: int, total_steps: int) -> float:
    """Échelle LR warmup linéaire (`10 %`) + cosinus vers `0.15` identique entre variantes."""
    warmup = max(2, total_steps // 10)
    if step < warmup:
        return float(step + 1) / float(warmup)
    denom = max(1, total_steps - warmup)
    progress = min(1.0, float(step - warmup) / float(denom))
    return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * progress))


def _make_optimizers(
    model: UCLMC193Model,
    lr_muon: float,
    lr_adam: float,
    weight_decay: float = 0.01,
) -> tuple[Muon2D | None, torch.optim.AdamW]:
    """Construit `(Muon2D, AdamW)` selon le partitionnement canonique `C193`."""
    muon_p, _, adam_groups, _, _ = build_c193_param_groups(
        model, lr=lr_adam, weight_decay=weight_decay
    )
    opt_muon = (
        Muon2D(muon_p, lr=lr_muon, momentum=0.95, weight_decay=weight_decay) if muon_p else None
    )
    opt_adam = torch.optim.AdamW(adam_groups, betas=(0.9, 0.98), eps=1e-8)
    return opt_muon, opt_adam


def _backward_scalar(loss: Tensor) -> None:
    """Lance la rétropropagation sur une perte scalaire typée."""
    loss.backward()  # type: ignore[no-untyped-call]


def _step_optimizers(
    model: UCLMC193Model,
    opt_muon: Muon2D | None,
    opt_adam: torch.optim.AdamW,
    lr_muon_base: float,
    lr_adam_base: float,
    lr_mult: float,
) -> None:
    """Applique le clip gradient `1.0` et met à jour `Muon2D` + `AdamW`."""
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if opt_muon is not None:
        for pg in opt_muon.param_groups:
            pg["lr"] = lr_muon_base * lr_mult
        opt_muon.step()
    for pg in opt_adam.param_groups:
        pg["lr"] = lr_adam_base * lr_mult
    opt_adam.step()
    model.zero_grad(set_to_none=True)


# ---------------------------------------------------------------------------
# A1 : PY5-guided Rho-1 Surprise-Weighted Backprop
# ---------------------------------------------------------------------------


def compute_rho1_weighted_mtp_loss(
    logits_step1: Tensor,
    mtp_logits: tuple[Tensor, ...],
    targets: Tensor,
    prior_probs: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Calcule la perte `Rho-1` pondérée par l'excès de surprise sur `PY5` (moyenne `= 1.0`).

    Garantit par construction :
      - `w_1 = sigmoid(loss_1.detach() - nll_py5)` normalisé par `w_1.mean()` (`mean == 1.0`)
        pour préserver le pas d'apprentissage effectif (`#188` pt. 1).
      - Retourne `(loss_weighted_total, loss_unweighted_step1, w_1)` pour suivi exact.
    """
    bsz, t_len = targets.shape
    loss_1_tok = F.cross_entropy(
        logits_step1.reshape(-1, BYTE_VOCAB_SIZE),
        targets.reshape(-1),
        reduction="none",
    ).view(bsz, t_len)
    with torch.no_grad():
        p_true = prior_probs.float().gather(-1, targets.unsqueeze(-1)).squeeze(-1).clamp(min=1e-7)
        py5_nll = -torch.log(p_true)
        delta_1 = loss_1_tok.detach() - py5_nll
        w_raw_1 = torch.sigmoid(delta_1)
        w_1 = w_raw_1 / w_raw_1.mean().clamp(min=1e-6)
    loss_1_w = (w_1 * loss_1_tok).mean()
    loss_1_unweighted = loss_1_tok.mean().detach()

    k_total = 1 + len(mtp_logits)
    if k_total <= 1 or t_len <= 1:
        return loss_1_w, loss_1_unweighted, w_1

    aux_terms: list[Tensor] = []
    for idx, lg_j in enumerate(mtp_logits):
        offset = idx + 1
        if t_len <= offset:
            continue
        tok_j = F.cross_entropy(
            lg_j[:, :-offset, :].reshape(-1, BYTE_VOCAB_SIZE),
            targets[:, offset:].reshape(-1),
            reduction="none",
        ).view(bsz, t_len - offset)
        with torch.no_grad():
            delta_j = tok_j.detach() - py5_nll[:, offset:]
            w_raw_j = torch.sigmoid(delta_j)
            w_j = w_raw_j / w_raw_j.mean().clamp(min=1e-6)
        aux_terms.append((w_j * tok_j).mean())

    if not aux_terms:
        return loss_1_w, loss_1_unweighted, w_1
    total = loss_1_w + (1.0 / float(k_total)) * torch.stack(aux_terms).mean()
    return total, loss_1_unweighted, w_1


# ---------------------------------------------------------------------------
# A2 : 1-Step Jacobian-Free Loop Backprop (style TRM / DEQ)
# ---------------------------------------------------------------------------


def run_autonomous_loop_with_jfb(
    model: UCLMC193Model,
    h_enc: Tensor,
    h_addr: Tensor,
    k1_all: Tensor,
    k2_all: Tensor,
    v_all: Tensor,
    lw_causal: Tensor | None,
    n_loops: int,
    jfb: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Exécute la boucle autonome `R` itérations avec option JFB 1-pas (`no_grad` sur `0..R-2`).

    Si `jfb=False`, produit exactement les mêmes sorties et gradients que `_run_autonomous_loop`.
    Si `jfb=True` et `r_steps > 1`, les `R-1` premières boucles s'exécutent sous `torch.no_grad()`,
    puis seule la dernière itération `r = r_steps - 1` construit un graphe autograd sur
    `(h_enc, h_addr, k1_all, k2_all, v_all, lw_causal)` et les poids de `core_layer`/`w_out`.
    """
    bsz, t_len, _ = h_enc.shape
    dev = h_enc.device
    dtype = h_enc.dtype
    r_steps = max(1, int(n_loops))

    x0 = h_addr.to(dtype=dtype)
    z = x0
    p_alive = torch.ones((bsz, t_len), dtype=torch.float32, device=dev)
    p_miss_acc = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
    p_conf_acc = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
    z_acc = torch.zeros((bsz, t_len, model.s_width), dtype=torch.float32, device=dev)

    g_upd = torch.tanh(model.g_upd.float()).view(1, 1, model.s_width)
    use_mem = (
        model.use_living_mem
        and lw_causal is not None
        and model.w_q1 is not None
        and model.w_q2 is not None
        and model.glrt_in_proj is not None
        and model.glrt_out_proj is not None
        and model.halt_v is not None
    )
    m_miss = torch.ones((bsz, t_len), dtype=torch.float32, device=dev)
    m_conf = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)

    for r_idx in range(r_steps):
        cut_grad = jfb and model.training and (r_idx < r_steps - 1)
        if not cut_grad and jfb and model.training and r_steps > 1:
            z = z.detach()
            p_alive = p_alive.detach()
            p_miss_acc = p_miss_acc.detach()
            p_conf_acc = p_conf_acc.detach()
            z_acc = z_acc.detach()

        with torch.set_grad_enabled(not cut_grad and torch.is_grad_enabled()):
            if use_mem:
                assert (
                    lw_causal is not None
                    and model.w_q1 is not None
                    and model.w_q2 is not None
                    and model.glrt_in_proj is not None
                    and model.halt_v is not None
                )
                q1 = F.normalize(model.w_q1(z).float(), dim=-1, eps=_EPS)
                q2 = F.normalize(model.w_q2(z).float(), dim=-1, eps=_EPS)
                v_bar, m_miss, m_hit, m_conf = model._query_memory_vectorized(
                    q1, q2, k1_all, k2_all, v_all, lw_causal
                )
                glrt_in = torch.stack([m_hit, m_miss, m_conf], dim=-1).to(dtype=dtype)
                m_read = m_hit.unsqueeze(-1).to(dtype=dtype) * v_bar.to(
                    dtype=dtype
                ) + model.glrt_in_proj(glrt_in)
            else:
                v_bar = torch.zeros((bsz, t_len, model.s_width), dtype=torch.float32, device=dev)
                m_miss = torch.ones((bsz, t_len), dtype=torch.float32, device=dev)
                m_hit = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
                m_conf = torch.zeros((bsz, t_len), dtype=torch.float32, device=dev)
                m_read = torch.zeros((bsz, t_len, model.s_width), dtype=dtype, device=dev)

            u_r = _run_core_step_3tok(model.core_layer, x0, z, m_read)
            v_upd = model.w_upd(v_bar.to(dtype=dtype)).float()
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
                    F.linear(z_next_f, model.halt_z.weight.float()).squeeze(-1)
                    + model.halt_delta.float() * delta_r
                    + model.halt_bias.float()
                )
                if use_mem and model.halt_v is not None:
                    h_logit = h_logit + F.linear(v_bar, model.halt_v.weight.float()).squeeze(-1)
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

    z_proj = model.w_out(z_final)
    g_out = torch.tanh(model.g_out.float()).view(1, 1, model.s_width).to(dtype=dtype)
    g_trunk = torch.sigmoid(model.g_trunk_ov.float()).view(1, 1, model.s_width)
    trunk_keep = (1.0 - g_trunk * p_hit_final.unsqueeze(-1)).to(dtype=dtype)
    h_out = trunk_keep * h_enc + g_out * (math.sqrt(float(model.s_width)) * z_proj)
    if use_mem and model.glrt_out_proj is not None:
        glrt_final = torch.stack([p_miss_final, p_conf_final, p_alive], dim=-1).to(dtype=dtype)
        h_out = h_out + model.glrt_out_proj(glrt_final)
    return h_out, z_proj.float(), p_miss_final, p_conf_final, p_alive


@contextmanager
def install_jfb_loop_hook(model: UCLMC193Model, jfb: bool) -> Generator[None]:
    """Remplace temporairement `_run_autonomous_loop` sur `model` sans altérer `c193`."""
    if not jfb:
        yield
        return
    orig_loop = model._run_autonomous_loop

    def _patched_loop(
        h_enc: Tensor,
        h_addr: Tensor,
        k1_all: Tensor,
        k2_all: Tensor,
        v_all: Tensor,
        lw_causal: Tensor | None,
        n_loops: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        return run_autonomous_loop_with_jfb(
            model, h_enc, h_addr, k1_all, k2_all, v_all, lw_causal, n_loops, jfb=True
        )

    model._run_autonomous_loop = _patched_loop  # type: ignore[method-assign]
    try:
        yield
    finally:
        model._run_autonomous_loop = orig_loop  # type: ignore[method-assign]


def measure_saved_activations_mb(fn: Callable[[], Tensor]) -> float:
    """Mesure exactement en Mo les tenseurs conservés pour `backward()` via `saved_tensors_hooks`."""
    seen_ptrs: set[int] = set()
    total_bytes = 0

    def _pack(t: Tensor) -> Tensor:
        nonlocal total_bytes
        ptr = int(t.data_ptr())
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            total_bytes += int(t.numel()) * int(t.element_size())
        return t

    def _unpack(t: Tensor) -> Tensor:
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        loss = fn()
        _backward_scalar(loss)
    return float(total_bytes) / (1024.0 * 1024.0)


# ---------------------------------------------------------------------------
# A3 : μP + croissance progressive préservant la fonction (S=64 -> S=128)
# ---------------------------------------------------------------------------


def _clone_heads_vec(t: Tensor, n_h0: int = 8, d_h: int = 8) -> Tensor:
    """Clone chaque tête `d_h` en paire adjacente `(h, h)`: `[..., 64] -> [..., 128]`."""
    lead = t.shape[:-1]
    return t.view(*lead, n_h0, d_h).repeat_interleave(2, dim=-2).reshape(*lead, 2 * n_h0 * d_h)


def _split_cols_matrix(
    w_old: Tensor,
    n_h_in: int = 8,
    d_in: int = 8,
    noise_std: float = 1e-4,
    gen: torch.Generator | None = None,
) -> Tensor:
    """Étend `[out, 64] -> [out, 128]` via `(0.5*W + E, 0.5*W - E)` (exact sur clones)."""
    out_dim, in_dim = w_old.shape
    assert in_dim == n_h_in * d_in
    w_blocks = w_old.view(out_dim, n_h_in, d_in)
    eps = (
        torch.randn((out_dim, n_h_in, d_in), dtype=w_old.dtype, device=w_old.device, generator=gen)
        * noise_std
    )
    w_even = 0.5 * w_blocks + eps
    w_odd = 0.5 * w_blocks - eps
    return torch.stack([w_even, w_odd], dim=2).reshape(out_dim, 2 * in_dim)


def _clone_rows_and_split_cols(
    w_old: Tensor,
    n_h_out: int = 8,
    d_out: int = 8,
    n_h_in: int = 8,
    d_in: int = 8,
    noise_std: float = 1e-4,
    gen: torch.Generator | None = None,
) -> Tensor:
    """Étend `[64, 64] -> [128, 128]` avec brisure de symétrie exacte sur les paires de têtes."""
    w_h = w_old.view(n_h_out, d_out, n_h_in, d_in)
    e0 = (
        torch.randn(
            (n_h_out, d_out, n_h_in, d_in), dtype=w_old.dtype, device=w_old.device, generator=gen
        )
        * noise_std
    )
    e1 = (
        torch.randn(
            (n_h_out, d_out, n_h_in, d_in), dtype=w_old.dtype, device=w_old.device, generator=gen
        )
        * noise_std
    )
    row0 = torch.stack([0.5 * w_h + e0, 0.5 * w_h - e0], dim=3).reshape(
        n_h_out, d_out, 2 * n_h_in * d_in
    )
    row1 = torch.stack([0.5 * w_h + e1, 0.5 * w_h - e1], dim=3).reshape(
        n_h_out, d_out, 2 * n_h_in * d_in
    )
    return torch.stack([row0, row1], dim=1).reshape(2 * n_h_out * d_out, 2 * n_h_in * d_in)


def _inv_softplus_scalar(val: float) -> float:
    return val if val > 20.0 else math.log(math.expm1(max(1e-6, val)))


def grow_uclm_64_to_128(
    mdl64: UCLMC193Model,
    noise_std: float = 1e-4,
    seed: int = 195,
) -> UCLMC193Model:
    """Construit `UCLMC193Model(S=128)` depuis `S=64` en préservant le tronc sans symétrie morte."""
    assert mdl64.s_width == 64
    dev = next(mdl64.parameters()).device
    mdl128 = UCLMC193Model(
        s_width=128,
        n_enc_layers=mdl64.n_enc_layers,
        py5_memory=mdl64.py5_memory,
        use_living_mem=mdl64.use_living_mem,
        use_py5=mdl64.use_py5,
        mtp_k=mdl64.mtp_k,
        gl_points=int(mdl64.gl_nodes.shape[0]),
        chunk_size=mdl64.chunk_size,
        py5_dropout=mdl64.py5_dropout,
    ).to(dev)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    with torch.no_grad():
        mdl128.emb.weight.copy_(_clone_heads_vec(mdl64.emb.weight))
        mdl128.w_num.weight.copy_(_clone_heads_vec(mdl64.w_num.weight.t()).t())
        mdl128.head_bias.copy_(mdl64.head_bias)

        mdl128.rot_gammas.copy_(mdl64.rot_gammas.repeat_interleave(2))
        mdl128.rot_omegas.copy_(mdl64.rot_omegas)
        mdl128.rot_sig.copy_(mdl64.rot_sig.repeat_interleave(2))
        mdl128.rot_k_re.copy_(mdl64.rot_k_re.repeat_interleave(2, dim=0))
        mdl128.rot_k_im.copy_(mdl64.rot_k_im.repeat_interleave(2, dim=0))
        mdl128.rot_pf0_re.copy_(mdl64.rot_pf0_re.repeat_interleave(2, dim=0))
        mdl128.rot_pf0_im.copy_(mdl64.rot_pf0_im.repeat_interleave(2, dim=0))
        target_gms = (math.sqrt(2.0) * torch.tanh(mdl64.g_ms)).clamp(min=-0.9999, max=0.9999)
        mdl128.g_ms.copy_(_clone_heads_vec(torch.atanh(target_gms)))

        if mdl64.use_py5 and mdl128.use_py5:
            assert mdl64.mem_ln is not None and mdl128.mem_ln is not None
            assert mdl64.mem_q is not None and mdl128.mem_q is not None
            assert mdl64.mem_k is not None and mdl128.mem_k is not None
            assert mdl64.mem_v is not None and mdl128.mem_v is not None
            assert mdl64.mem_meta_gate is not None and mdl128.mem_meta_gate is not None
            assert mdl64.tilt_gate is not None and mdl128.tilt_gate is not None
            mdl128.mem_ln.weight.copy_(_clone_heads_vec(mdl64.mem_ln.weight))
            mdl128.mem_ln.bias.copy_(_clone_heads_vec(mdl64.mem_ln.bias))
            scale_qk = 2.0 ** (-0.25)
            mdl128.mem_q.weight.copy_(
                scale_qk
                * _clone_rows_and_split_cols(mdl64.mem_q.weight, noise_std=noise_std, gen=gen)
            )
            mdl128.mem_k.weight.copy_(
                scale_qk
                * _clone_rows_and_split_cols(mdl64.mem_k.weight, noise_std=noise_std, gen=gen)
            )
            mdl128.mem_v.weight.copy_(
                _clone_rows_and_split_cols(mdl64.mem_v.weight, noise_std=noise_std, gen=gen)
            )
            mdl128.mem_meta_gate.weight.copy_(_clone_heads_vec(mdl64.mem_meta_gate.weight.t()).t())
            mdl128.mem_meta_gate.bias.copy_(_clone_heads_vec(mdl64.mem_meta_gate.bias))
            tg_w = mdl64.tilt_gate.weight
            tg_hf_new = _clone_heads_vec(tg_w[:, :64])
            mdl128.tilt_gate.weight.copy_(torch.cat([tg_hf_new, tg_w[:, 64:]], dim=1))
            mdl128.tilt_gate.bias.copy_(mdl64.tilt_gate.bias)

        layers_64: list[MSSHKDALayer] = [*mdl64.enc_layers, mdl64.core_layer]
        layers_128: list[MSSHKDALayer] = [*mdl128.enc_layers, mdl128.core_layer]
        for layer_idx, (l64, l128) in enumerate(zip(layers_64, layers_128, strict=True)):
            l128.decay_exps.copy_(l64.decay_exps.repeat_interleave(2))
            l128.w1_heads.copy_(l64.w1_heads.repeat_interleave(2))
            l128.ln1.weight.copy_(_clone_heads_vec(l64.ln1.weight))
            l128.ln1.bias.copy_(_clone_heads_vec(l64.ln1.bias))
            l128.ln2.weight.copy_(_clone_heads_vec(l64.ln2.weight))
            l128.ln2.bias.copy_(_clone_heads_vec(l64.ln2.bias))
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                m64_l: nn.Linear = getattr(l64, attr)
                m128_l: nn.Linear = getattr(l128, attr)
                m128_l.weight.copy_(
                    _clone_rows_and_split_cols(m64_l.weight, noise_std=noise_std, gen=gen)
                )
            for attr in ("alpha_proj", "beta_proj"):
                m64_s: nn.Linear = getattr(l64, attr)
                m128_s: nn.Linear = getattr(l128, attr)
                w_r = _split_cols_matrix(m64_s.weight, noise_std=noise_std, gen=gen).view(
                    8, 8, 2, 8
                )
                e_a = (
                    torch.randn((8, 8, 8), dtype=w_r.dtype, device=w_r.device, generator=gen)
                    * noise_std
                )
                w_p0 = w_r.clone()
                w_p1 = w_r.clone()
                w_p0[:, :, 0, :] += e_a
                w_p0[:, :, 1, :] -= e_a
                w_p1[:, :, 0, :] -= e_a
                w_p1[:, :, 1, :] += e_a
                m128_s.weight.copy_(
                    torch.stack([w_p0.reshape(8, 128), w_p1.reshape(8, 128)], dim=1).reshape(
                        16, 128
                    )
                )
                assert m64_s.bias is not None and m128_s.bias is not None
                m128_s.bias.copy_(m64_s.bias.repeat_interleave(2))

            mdl_n_g = int(l64.w_gate.weight.shape[0]) // 8
            l128.w_gate.weight.copy_(
                _clone_rows_and_split_cols(
                    l64.w_gate.weight,
                    n_h_out=mdl_n_g,
                    d_out=8,
                    n_h_in=8,
                    d_in=8,
                    noise_std=noise_std,
                    gen=gen,
                )
            )
            l128.w_up.weight.copy_(
                _clone_rows_and_split_cols(
                    l64.w_up.weight,
                    n_h_out=mdl_n_g,
                    d_out=8,
                    n_h_in=8,
                    d_in=8,
                    noise_std=noise_std,
                    gen=gen,
                )
            )
            l128.w_down.weight.copy_(
                _clone_rows_and_split_cols(
                    l64.w_down.weight,
                    n_h_out=8,
                    d_out=8,
                    n_h_in=mdl_n_g,
                    d_in=8,
                    noise_std=noise_std,
                    gen=gen,
                )
            )
            # Le cœur reçoit `(x0, z, m_read)` à l'échelle `1/sqrt(2)` ; mise à l'échelle de `o_proj` & `w_down`.
            if layer_idx == len(layers_64) - 1:
                l128.o_proj.weight.mul_(1.0 / math.sqrt(2.0))
                l128.w_down.weight.mul_(1.0 / math.sqrt(2.0))

        mdl128.g_addr.copy_(_clone_heads_vec(mdl64.g_addr))
        mdl128.g_upd.copy_(_clone_heads_vec(mdl64.g_upd))
        mdl128.g_out.copy_(_clone_heads_vec(mdl64.g_out))
        mdl128.g_trunk_ov.copy_(_clone_heads_vec(mdl64.g_trunk_ov))
        mdl128.w_upd.weight.copy_(
            _clone_rows_and_split_cols(mdl64.w_upd.weight, noise_std=noise_std, gen=gen)
        )
        mdl128.w_out.weight.copy_(
            _clone_rows_and_split_cols(mdl64.w_out.weight, noise_std=noise_std, gen=gen)
        )
        mdl128.halt_z.weight.copy_(
            math.sqrt(2.0) * _split_cols_matrix(mdl64.halt_z.weight, noise_std=noise_std, gen=gen)
        )
        mdl128.halt_delta.copy_(mdl64.halt_delta)
        mdl128.halt_bias.copy_(mdl64.halt_bias)

        if mdl64.use_living_mem and mdl128.use_living_mem:
            for attr in ("w_k1", "w_k2", "w_q1", "w_q2"):
                p64: nn.Linear = getattr(mdl64, attr)
                p128: nn.Linear = getattr(mdl128, attr)
                p128.weight.copy_(
                    _clone_rows_and_split_cols(p64.weight, noise_std=noise_std, gen=gen)
                )
            assert mdl64.w_v is not None and mdl128.w_v is not None
            mdl128.w_v.weight.copy_(
                (1.0 / math.sqrt(2.0))
                * _clone_rows_and_split_cols(mdl64.w_v.weight, noise_std=noise_std, gen=gen)
            )
            assert mdl64.g_v is not None and mdl128.g_v is not None
            mdl128.g_v.copy_(_clone_heads_vec(mdl64.g_v))
            assert mdl64.write_gate is not None and mdl128.write_gate is not None
            wg_w64 = mdl64.write_gate.weight
            mdl128.write_gate.weight.copy_(
                torch.cat(
                    [
                        _split_cols_matrix(wg_w64[:, :64], noise_std=noise_std, gen=gen),
                        wg_w64[:, 64:],
                    ],
                    dim=1,
                )
            )
            assert mdl64.write_gate.bias is not None and mdl128.write_gate.bias is not None
            mdl128.write_gate.bias.copy_(mdl64.write_gate.bias)
            assert mdl64.overwrite_gate is not None and mdl128.overwrite_gate is not None
            mdl128.overwrite_gate.weight.copy_(
                _split_cols_matrix(mdl64.overwrite_gate.weight, noise_std=noise_std, gen=gen)
            )
            assert mdl64.overwrite_gate.bias is not None and mdl128.overwrite_gate.bias is not None
            mdl128.overwrite_gate.bias.copy_(mdl64.overwrite_gate.bias)
            assert mdl64.glrt_in_proj is not None and mdl128.glrt_in_proj is not None
            assert mdl64.glrt_out_proj is not None and mdl128.glrt_out_proj is not None
            assert mdl64.halt_v is not None and mdl128.halt_v is not None
            mdl128.glrt_in_proj.weight.copy_(
                (1.0 / math.sqrt(2.0)) * _clone_heads_vec(mdl64.glrt_in_proj.weight.t()).t()
            )
            mdl128.glrt_out_proj.weight.copy_(_clone_heads_vec(mdl64.glrt_out_proj.weight.t()).t())
            mdl128.halt_v.weight.copy_(
                math.sqrt(2.0)
                * _split_cols_matrix(mdl64.halt_v.weight, noise_std=noise_std, gen=gen)
            )
            assert mdl64.theta_kappa_read is not None and mdl128.theta_kappa_read is not None
            assert (
                mdl64.theta_kappa_ov_delta is not None and mdl128.theta_kappa_ov_delta is not None
            )
            assert mdl64.log_kappa_conf is not None and mdl128.log_kappa_conf is not None
            assert mdl64.log_kappa_out is not None and mdl128.log_kappa_out is not None
            kr_64 = float(mdl64._kappa_read().item())
            kov_64 = float(mdl64._kappa_ov().item())
            kr_t = max(mdl128._kappa_floor + 1e-4, kr_64)
            kov_t = max(kr_t + 1e-4, kov_64)
            mdl128.theta_kappa_read.copy_(
                torch.tensor(_inv_softplus_scalar(kr_t - mdl128._kappa_floor))
            )
            mdl128.theta_kappa_ov_delta.copy_(torch.tensor(_inv_softplus_scalar(kov_t - kr_t)))
            mdl128.log_kappa_conf.copy_(mdl64.log_kappa_conf)
            mdl128.log_kappa_out.copy_(mdl64.log_kappa_out)

        mdl128.ln_f.weight.copy_(0.5 * _clone_heads_vec(mdl64.ln_f.weight))
        mdl128.ln_f.bias.copy_(0.5 * _clone_heads_vec(mdl64.ln_f.bias))
        for mp64, mp128, mln64, mln128 in zip(
            mdl64.mtp_projs, mdl128.mtp_projs, mdl64.mtp_lns, mdl128.mtp_lns, strict=True
        ):
            assert isinstance(mp64, nn.Linear) and isinstance(mp128, nn.Linear)
            assert isinstance(mln64, nn.LayerNorm) and isinstance(mln128, nn.LayerNorm)
            mp128.weight.copy_(
                _clone_rows_and_split_cols(mp64.weight, noise_std=noise_std, gen=gen)
            )
            mln128.weight.copy_(0.5 * _clone_heads_vec(mln64.weight))
            mln128.bias.copy_(0.5 * _clone_heads_vec(mln64.bias))

    return mdl128


# ---------------------------------------------------------------------------
# A4 : Symétrisation multi-chaînes 2-sauts BWT (#181)
# ---------------------------------------------------------------------------


class SymmetrizedArenaEpisodeSampler(_ArenaDynamicEpisodeSampler):
    """Échantillonneur `train` `A4` symétrisant 2 chaînes révisées + 1 chaîne intacte (`#181`).

    Garde exactement 4 lignes par épisode `Suite B` (iso-batch et iso-FLOPs vs `C193`), mais
    écrit deux chaînes révisées parallèles `(a0->a1->a_new, b0->b1->b_new)` en ordre aléatoire
    dans `revision_passage` plus une chaîne intacte `(c0->c1->c_end)`, en équilibrant les
    requêtes sur `a0`, `b0`, `c0` et `f0` pour interdire l'ignorance de `<X>` (`BWT` 2-sauts).
    """

    def build_step_batch(
        self,
        step: int,
        b_ep: int,
        d_ep: int,
        py5_csr: CompactLODOPitmanYor | None = None,
    ) -> _ArenaEpStepBatch:
        rng = np.random.default_rng(self._base_seed * 1_000_003 + int(step) * 7919 + 31)
        nb = max(0, int(b_ep))
        nd = max(0, int(d_ep))
        rows_data: list[tuple[bytes, bytes, bytes]] = []

        for i in range(nb):
            ep_idx = int(step) * max(1, nb) + i
            names = self.base_sampler._sample_fresh_words(rng, self.base_sampler.n_facts_b + 10)
            a0, a1, a_old, a_new = names[0], names[1], names[2], names[3]
            b0, b1, b_old, b_new = names[4], names[5], names[6], names[7]
            c0, c1, c_end = names[8], names[9], names[10]
            f0, f1 = names[11], names[12]

            fact_lines: list[str] = [
                f"Dans ce dossier, {a0} renvoie vers {a1}.\n",
                f"Dans ce dossier, {a1} renvoie vers {a_old}.\n",
                f"Dans ce dossier, {b0} renvoie vers {b1}.\n",
                f"Dans ce dossier, {b1} renvoie vers {b_old}.\n",
                f"Dans ce dossier, {c0} renvoie vers {c1}.\n",
                f"Dans ce dossier, {c1} renvoie vers {c_end}.\n",
            ]
            d_pool = names[13:]
            di = 0
            while len(fact_lines) < self.base_sampler.n_facts_b + 2 and len(d_pool) >= 2:
                src = d_pool[di % len(d_pool)]
                dst = d_pool[(di + 1) % len(d_pool)]
                if src != dst:
                    fact_lines.append(f"Dans ce dossier, {src} renvoie vers {dst}.\n")
                di += 1

            perm = rng.permutation(len(fact_lines))
            base_passage = "".join(fact_lines[int(j)] for j in perm).encode("utf-8")

            rev_lines = [
                f"Dans ce dossier, {a1} renvoie vers {a_new}.\n",
                f"Dans ce dossier, {b1} renvoie vers {b_new}.\n",
            ]
            if float(rng.random()) < 0.5:
                rev_lines.reverse()
            revision_passage = "".join(rev_lines).encode("utf-8")
            inject_passage = f"Dans ce dossier, {f0} renvoie vers {f1}.\n".encode()
            base_all = base_passage + revision_passage + inject_passage

            use_a = ((ep_idx + int(rng.integers(0, 2))) % 2) == 0
            r_pre_ent, r_pre_ans = (a0, a_old) if use_a else (b0, b_old)
            use_a_post = (ep_idx % 2) == 0
            r_post_ent, r_post_ans = (a0, a_new) if use_a_post else (b0, b_new)

            # 0) Pré-révision (sur a0 ou b0)
            d0 = self._sample_neutral_distractors(
                rng, int(rng.integers(0, 2)), base_all, self.t_ctx_fixed - len(base_passage)
            )
            rows_data.append(
                (
                    base_passage + d0,
                    f"Depuis {r_pre_ent} en deux étapes, on atteint ".encode(),
                    f"{r_pre_ans}.\n".encode(),
                )
            )

            # 1) Post-révision symétrisée (a0 ou b0 avec les DEUX révisions écrites en ordre aléatoire)
            mid_inj = inject_passage if float(rng.random()) < 0.5 else b""
            ctx1 = base_passage + revision_passage + mid_inj
            d1 = self._sample_neutral_distractors(
                rng, int(rng.integers(0, 3)), base_all, self.t_ctx_fixed - len(ctx1)
            )
            rows_data.append(
                (
                    ctx1 + d1,
                    f"Depuis {r_post_ent} en deux étapes, on atteint ".encode(),
                    f"{r_post_ans}.\n".encode(),
                )
            )

            # 2) Chaîne intacte c0 (exige que le modèle lise `<X>` après révision)
            ctx2 = base_passage + revision_passage
            d2 = self._sample_neutral_distractors(
                rng, int(rng.integers(0, 3)), base_all, self.t_ctx_fixed - len(ctx2)
            )
            rows_data.append(
                (
                    ctx2 + d2,
                    f"Depuis {c0} en deux étapes, on atteint ".encode(),
                    f"{c_end}.\n".encode(),
                )
            )

            # 3) Injection 1-saut f0 -> f1
            ctx3 = base_passage + revision_passage + inject_passage
            d3 = self._sample_neutral_distractors(
                rng, int(rng.integers(0, 3)), base_all, self.t_ctx_fixed - len(ctx3)
            )
            rows_data.append(
                (
                    ctx3 + d3,
                    f"Question : vers quoi renvoie {f0} ? Réponse : ".encode(),
                    f"{f1}.\n".encode(),
                )
            )

        for j in range(nd):
            ep_d = self.base_sampler.sample_d_episode(int(step) * max(1, nd) + j)
            d_extra = self._sample_neutral_distractors(
                rng, int(rng.integers(0, 3)), ep_d.passage, self.t_ctx_fixed - len(ep_d.passage)
            )
            rows_data.append(
                (ep_d.passage + d_extra, ep_d.query_prefix, ep_d.candidates[ep_d.target_idx])
            )

        return self._pack_rows_static(rows_data, nb=nb, nd=nd, py5_csr=py5_csr)

    def _pack_rows_static(
        self,
        rows_data: list[tuple[bytes, bytes, bytes]],
        nb: int,
        nd: int,
        py5_csr: CompactLODOPitmanYor | None,
    ) -> _ArenaEpStepBatch:
        n_rows = len(rows_data)
        seq_all_np = np.full((n_rows, self.t_ctx_fixed + self.t_qa_fixed), 32, dtype=np.int64)
        pos_all_np = np.zeros((n_rows, self.ans_max), dtype=np.int64)
        mask_np = np.zeros((n_rows, self.ans_max), dtype=np.float32)
        ctx_np = np.full((n_rows, self.t_ctx_fixed), 32, dtype=np.int64)
        ctx_val_np = np.zeros((n_rows, self.t_ctx_fixed), dtype=np.bool_)
        qa_np = np.full((n_rows, self.t_qa_fixed), 32, dtype=np.int64)
        qa_val_np = np.zeros((n_rows, self.t_qa_fixed), dtype=np.bool_)
        qa_pos_np = np.zeros((n_rows, self.ans_max), dtype=np.int64)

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

        p_all: Tensor | None = None
        m_all: Tensor | None = None
        ctx_p: Tensor | None = None
        ctx_m: Tensor | None = None
        qa_p: Tensor | None = None
        qa_m: Tensor | None = None
        if py5_csr is not None and n_rows > 0:
            empty_tails = tuple(b"" for _ in range(n_rows))
            p_all, m_all = py5_csr.predict_batch_readonly(seq_all, empty_tails, lodo_subtract=False)
            ctx_p, ctx_m = py5_csr.predict_batch_readonly(ctx_seq, empty_tails, lodo_subtract=False)
            qa_p, qa_m = py5_csr.predict_batch_readonly(qa_seq, empty_tails, lodo_subtract=False)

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


# ---------------------------------------------------------------------------
# Vérifications micro-preuves N0 (invariant checks déterministes)
# ---------------------------------------------------------------------------


def run_n0_checks(
    sampler: MultiDomainShardSampler,
    bounded_py5: BoundedLODOPitmanYor,
    tr_low: bytes,
    eps_b_test: list[LangMemoryEpisode],
    eps_d_test: list[LangP6Episode],
) -> dict[str, object]:
    """Exécute les micro-preuves `N0` (< 10s) avant tout entraînement."""
    t0 = time.perf_counter()

    # 1) N0_A1 : LODO strict sur tranche couverte + moyenne exacte 1.0 des poids Rho-1
    rng_n0 = np.random.default_rng(195)
    xb_u8, sh_ids, starts = sampler.sample_batch(rng_n0, batch_size=4, seq_len=64)
    # Force la fenêtre 0 sur les premiers octets couverts du shard 0 pour prouver delta LODO
    cov0 = max(128, min(4096, bounded_py5.covered_bytes[0]))
    seen_u8 = sampler.arrays[0][:64][None, :].copy()
    p_lodo, _ = bounded_py5.predict_prose_batch_np(seen_u8, (0,), (0,))
    p_raw, _ = bounded_py5.py5.predict_batch_np(seen_u8, (b"",), lodo_subtract=False)
    lodo_max_delta = float(np.max(np.abs(p_raw - p_lodo)))
    assert cov0 >= 64 and lodo_max_delta > 1e-4, f"LODO PY5 non actif : delta={lodo_max_delta}"

    lg_dummy = torch.randn(4, 64, BYTE_VOCAB_SIZE, requires_grad=True)
    mtp_dummy = tuple(torch.randn(4, 64, BYTE_VOCAB_SIZE, requires_grad=True) for _ in range(4))
    pp_t = torch.from_numpy(bounded_py5.predict_prose_batch_np(xb_u8, sh_ids, starts)[0])
    _, _, w1 = compute_rho1_weighted_mtp_loss(
        lg_dummy, mtp_dummy, torch.from_numpy(xb_u8.astype(np.int64)), pp_t
    )
    w1_mean = float(w1.mean().item())
    assert abs(w1_mean - 1.0) < 1e-5, f"Moyenne poids Rho-1 != 1.0 : {w1_mean}"

    # 2) N0_A2 : parité forward exacte JFB vs BPTT et mesure d'économie mémoire d'activations
    torch.manual_seed(195)
    m_a2 = UCLMC193Model(
        s_width=64,
        n_enc_layers=2,
        py5_memory=bounded_py5.py5,
        use_living_mem=True,
        use_py5=True,
        mtp_k=4,
    )
    m_a2.eval()
    xb_t = torch.from_numpy(xb_u8.astype(np.int64))
    with torch.no_grad():
        lg_bptt, _ = m_a2._forward_prose_train(xb_t, None, None, n_loops=4)
        with install_jfb_loop_hook(m_a2, jfb=True):
            lg_jfb_eval, _ = m_a2._forward_prose_train(xb_t, None, None, n_loops=4)
    a2_eval_diff = float((lg_bptt - lg_jfb_eval).abs().max().item())
    assert a2_eval_diff < 1e-6, f"A2 eval parité cassée : {a2_eval_diff}"

    m_a2.train()
    m_a2.zero_grad(set_to_none=True)
    act_bptt_r8 = measure_saved_activations_mb(
        lambda: compute_mtp_loss_tensors(*m_a2._forward_prose_train(xb_t, None, None, 8), xb_t)[0]
    )
    m_a2.zero_grad(set_to_none=True)

    def _run_jfb_r8() -> Tensor:
        with install_jfb_loop_hook(m_a2, jfb=True):
            lg, mtp = m_a2._forward_prose_train(xb_t, None, None, 8)
            return compute_mtp_loss_tensors(lg, mtp, xb_t)[0]

    act_jfb_r8 = measure_saved_activations_mb(_run_jfb_r8)
    m_a2.zero_grad(set_to_none=True)
    assert act_jfb_r8 < act_bptt_r8, (
        f"JFB R=8 n'économise pas d'activations : {act_jfb_r8} >= {act_bptt_r8}"
    )

    # 3) N0_A3 : préservation exacte S=64 -> S=128 + brisure de symétrie (0 canal mort)
    torch.manual_seed(42)
    m64_nm = UCLMC193Model(s_width=64, n_enc_layers=4, use_living_mem=False, use_py5=False, mtp_k=4)
    m64_nm.eval()
    m128_nm = grow_uclm_64_to_128(m64_nm, noise_std=1e-4, seed=195)
    m128_nm.eval()
    x_n0 = torch.randint(0, BYTE_VOCAB_SIZE, (2, 32))
    with torch.no_grad():
        l64_nm, _ = m64_nm._forward_prose_train(x_n0, None, None, 2)
        l128_nm, _ = m128_nm._forward_prose_train(x_n0, None, None, 2)
    a3_nomem_diff = float((l128_nm - l64_nm).abs().max().item())
    assert a3_nomem_diff < 1e-4, f"A3 NoMem diff >= 1e-4 : {a3_nomem_diff}"

    m64_mem = UCLMC193Model(s_width=64, n_enc_layers=4, use_living_mem=True, use_py5=False, mtp_k=4)
    m64_mem.eval()
    m128_mem = grow_uclm_64_to_128(m64_mem, noise_std=1e-4, seed=195)
    m128_mem.eval()
    # Mesure avec `log_z_vmf` brut S=128 vs S=64 (documenté honnêtement) ET gradient asymétrique
    with torch.no_grad():
        l64_mem, _ = m64_mem._forward_prose_train(x_n0, None, None, 2)
        l128_mem_raw, _ = m128_mem._forward_prose_train(x_n0, None, None, 2)
    a3_withmem_raw_diff = float((l128_mem_raw - l64_mem).abs().max().item())

    m128_mem.train()
    m128_mem.zero_grad(set_to_none=True)
    lg_g, _ = m128_mem._forward_prose_train(x_n0, None, None, 2)
    _backward_scalar(F.cross_entropy(lg_g.view(-1, BYTE_VOCAB_SIZE), x_n0.view(-1)))
    enc0 = m128_mem.enc_layers[0]
    assert isinstance(enc0, MSSHKDALayer)
    q_w = enc0.q_proj.weight.grad
    assert q_w is not None
    head0_vs_1_grad_diff = float((q_w[0:8] - q_w[8:16]).abs().max().item())
    assert head0_vs_1_grad_diff > 1e-4, (
        f"Symétrie morte entre têtes clonées : {head0_vs_1_grad_diff}"
    )

    # 4) N0_A4 : 0 fuite lexicale entre SymmetrizedArenaEpisodeSampler (train) et test_hidden
    sym_sampler = SymmetrizedArenaEpisodeSampler(
        _DynamicTrainEpisodeSampler(tr_low, base_seed=195, n_facts_b=6, n_facts_d=6)
    )
    template_words = {"dossier", "renvoie", "archive", "atteint", "inconnu", "réponse"}
    test_words: set[str] = set()
    for ep_b in eps_b_test:
        for tok in (
            (ep_b.base_passage + ep_b.revision_passage + ep_b.inject_passage)
            .decode("utf-8")
            .split()
        ):
            w = tok.strip(".,:?;\n").lower()
            if len(w) == 7 and w.isalpha() and w not in template_words:
                test_words.add(w)
    for ep_d in eps_d_test:
        for tok in ep_d.passage.decode("utf-8").split():
            w = tok.strip(".,:?;\n").lower()
            if len(w) == 7 and w.isalpha() and w not in template_words:
                test_words.add(w)
    train_words: set[str] = set()
    for st in range(16):
        b_ep = sym_sampler.build_step_batch(st, b_ep=1, d_ep=1, py5_csr=None)
        txt = (
            bytes(v for v in b_ep.seq_all.reshape(-1).tolist() if 0 <= int(v) < BYTE_VOCAB_SIZE)
            .decode("utf-8", errors="ignore")
            .lower()
        )
        for tok in txt.split():
            w = tok.strip(".,:?;\n")
            if len(w) == 7 and w.isalpha() and w not in template_words:
                train_words.add(w)
    overlap = len(train_words & test_words)
    assert overlap == 0, f"Fuite lexicale train/test_hidden A4 : {overlap} mots"
    ep_n0 = sym_sampler.build_step_batch(0, b_ep=1, d_ep=0, py5_csr=bounded_py5.py5)
    loss_ep_n0 = _compute_arena_episode_loss(m_a2, ep_n0, n_loops=2, device=torch.device("cpu"))
    assert torch.isfinite(loss_ep_n0).item()
    m_a2.zero_grad(set_to_none=True)
    m_a2.eval()
    sb_w_n0 = evaluate_suite_b_p8_b7(m_a2, eps_b_test[:1], n_loops=2, device=torch.device("cpu"))
    sb_c_n0 = evaluate_persistent_memory_1shot(
        m_a2, eps_b_test[:1], n_loops=2, device=torch.device("cpu")
    )
    sd_n0 = evaluate_suite_d_p6_vnm(m_a2, eps_d_test[:1], n_loops=2, device=torch.device("cpu"))
    assert "pre_b7_2hop_acc" in sb_w_n0 and "untouched_acc_after" in sb_w_n0
    assert "cold_untouched_persisted_acc" in sb_c_n0
    assert "vnm_utility_mean" in sd_n0 and "soluble_acc" in sd_n0

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n0_a1_lodo_max_delta": round(lodo_max_delta, 6),
        "n0_a1_weight_mean": round(w1_mean, 6),
        "n0_a2_eval_parity_diff": round(a2_eval_diff, 8),
        "n0_a2_r8_bptt_act_mb": round(act_bptt_r8, 3),
        "n0_a2_r8_jfb_act_mb": round(act_jfb_r8, 3),
        "n0_a3_nomem_logits_diff": round(a3_nomem_diff, 8),
        "n0_a3_withmem_raw_vmf_diff": round(a3_withmem_raw_diff, 4),
        "n0_a3_head_pair_grad_diff": round(head0_vs_1_grad_diff, 6),
        "n0_a4_train_test_word_overlap": overlap,
    }


# ---------------------------------------------------------------------------
# Évaluateurs rapides et homogènes
# ---------------------------------------------------------------------------


def _eval_prose_benchmarks(
    model: UCLMC193Model,
    va_win: Tensor,
    te_win: Tensor,
    en_win: Tensor,
    he_pairs: list[tuple[bytes, bytes]],
    gs_pairs: list[tuple[bytes, bytes]],
    n_loops: int,
    device: torch.device,
) -> tuple[float, float, float, float, float]:
    """Évalue `Suite A val/test`, `WikiText-103`, `HumanEval+` et `GSM8K` en BPC non pondéré."""
    model.eval()
    val_bpc = float(_eval_suite_a_arena(model, va_win, n_loops=n_loops, device=device)["bpc"])
    test_bpc = float(_eval_suite_a_arena(model, te_win, n_loops=n_loops, device=device)["bpc"])
    wt_bpc = float(_eval_suite_a_arena(model, en_win, n_loops=n_loops, device=device)["bpc"])
    he_bpc = float(
        evaluate_reference_bpc_benchmark(model, he_pairs, n_loops=n_loops, device=device)["bpc"]
    )
    gs_bpc = float(
        evaluate_reference_bpc_benchmark(model, gs_pairs, n_loops=n_loops, device=device)["bpc"]
    )
    return val_bpc, test_bpc, wt_bpc, he_bpc, gs_bpc


def _train_prose_loop(
    model: UCLMC193Model,
    sampler: MultiDomainShardSampler,
    bounded_py5: BoundedLODOPitmanYor,
    steps: int,
    batch_size: int,
    seq_len: int,
    n_loops: int,
    lr_muon: float,
    lr_adam: float,
    use_rho1: bool,
    seed: int,
    device: torch.device,
    time_limit_s: float | None = None,
    opt_muon: Muon2D | None = None,
    opt_adam: torch.optim.AdamW | None = None,
) -> tuple[int, float, Muon2D | None, torch.optim.AdamW]:
    """Boucle d'entraînement prose contrôlée (iso-pas ou iso-temps)."""
    if opt_adam is None:
        opt_muon, opt_adam = _make_optimizers(model, lr_muon=lr_muon, lr_adam=lr_adam)
    rng = np.random.default_rng(seed)
    model.train()
    t0 = time.perf_counter()
    done = 0
    for step in range(steps):
        if time_limit_s is not None and done > 0 and (time.perf_counter() - t0) >= time_limit_s:
            break
        xb_u8, sh_ids, starts = sampler.sample_batch(rng, batch_size, seq_len)
        pp_np, pm_np = bounded_py5.predict_prose_batch_np(xb_u8, sh_ids, starts)
        xb_t = torch.from_numpy(xb_u8.astype(np.int64)).to(device)
        pp_t = torch.from_numpy(pp_np).to(device)
        pm_t = torch.from_numpy(pm_np).to(device)

        logits, mtp = model._forward_prose_train(xb_t, pp_t, pm_t, n_loops=n_loops)
        if use_rho1:
            loss, _, _ = compute_rho1_weighted_mtp_loss(logits, mtp, xb_t, pp_t)
        else:
            loss, _ = compute_mtp_loss_tensors(logits, mtp, xb_t)
        _backward_scalar(loss)
        _step_optimizers(
            model,
            opt_muon,
            opt_adam,
            lr_muon,
            lr_adam,
            _cosine_lr_multiplier(step, steps),
        )
        done += 1
    elapsed = time.perf_counter() - t0
    return done, elapsed, opt_muon, opt_adam


# ---------------------------------------------------------------------------
# Expériences A1, A2, A3, A4
# ---------------------------------------------------------------------------


def run_exp_a1_rho1(
    sampler: MultiDomainShardSampler,
    bounded_py5: BoundedLODOPitmanYor,
    va_win: Tensor,
    te_win: Tensor,
    en_win: Tensor,
    he_pairs: list[tuple[bytes, bytes]],
    gs_pairs: list[tuple[bytes, bytes]],
    steps: int,
    seed: int,
    device: torch.device,
) -> dict[str, object]:
    """Compare `A0` (non pondéré) vs `A1` (`PY5`-guided `Rho-1`) à iso-pas ET iso-temps."""
    results: dict[str, A1ProseMetrics] = {}

    def _run_arm(use_rho1: bool, max_time_s: float | None) -> A1ProseMetrics:
        _set_deterministic_seed(seed)
        mdl = UCLMC193Model(
            s_width=128,
            n_enc_layers=4,
            py5_memory=bounded_py5.py5,
            use_living_mem=True,
            use_py5=True,
            mtp_k=4,
        ).to(device)
        done, elapsed, _, _ = _train_prose_loop(
            mdl,
            sampler,
            bounded_py5,
            steps=steps,
            batch_size=8,
            seq_len=128,
            n_loops=2,
            lr_muon=0.012,
            lr_adam=2.5e-3,
            use_rho1=use_rho1,
            seed=seed,
            device=device,
            time_limit_s=max_time_s,
        )
        vb, tb, wt, he, gs = _eval_prose_benchmarks(
            mdl, va_win, te_win, en_win, he_pairs, gs_pairs, n_loops=2, device=device
        )
        return A1ProseMetrics(
            steps_done=done,
            elapsed_s=round(elapsed, 2),
            ms_per_step=round(1000.0 * elapsed / max(1, done), 2),
            suite_a_fr_val_bpc=round(vb, 4),
            suite_a_fr_test_bpc=round(tb, 4),
            wikitext_en_bpc=round(wt, 4),
            humaneval_bpc=round(he, 4),
            gsm8k_bpc=round(gs, 4),
        )

    a0 = _run_arm(use_rho1=False, max_time_s=None)
    a1_iso_steps = _run_arm(use_rho1=True, max_time_s=None)
    a1_iso_time = _run_arm(use_rho1=True, max_time_s=a0["elapsed_s"])
    results["A0_baseline"] = a0
    results["A1_rho1_iso_steps"] = a1_iso_steps
    results["A1_rho1_iso_time"] = a1_iso_time

    gain_steps = a0["suite_a_fr_val_bpc"] - a1_iso_steps["suite_a_fr_val_bpc"]
    gain_time = a0["suite_a_fr_val_bpc"] - a1_iso_time["suite_a_fr_val_bpc"]
    mean_bench_gain = (
        (a0["wikitext_en_bpc"] - a1_iso_steps["wikitext_en_bpc"])
        + (a0["humaneval_bpc"] - a1_iso_steps["humaneval_bpc"])
        + (a0["gsm8k_bpc"] - a1_iso_steps["gsm8k_bpc"])
    ) / 3.0
    keep = gain_steps >= 0.005 and gain_time >= 0.005 and mean_bench_gain >= -0.01
    verdict = "KEEP" if keep else "DROP"
    return {
        "arms": results,
        "delta_val_bpc_iso_steps": round(gain_steps, 4),
        "delta_val_bpc_iso_time": round(gain_time, 4),
        "mean_ood_bench_gain_bpc": round(mean_bench_gain, 4),
        "verdict": verdict,
        "reason": (
            f"Rho-1 gain val_bpc iso-pas={gain_steps:+.4f}, iso-temps={gain_time:+.4f}, "
            f"OOD={mean_bench_gain:+.4f}"
        ),
    }


def run_exp_a2_jfb(
    sampler: MultiDomainShardSampler,
    bounded_py5: BoundedLODOPitmanYor,
    sym_ep_sampler: SymmetrizedArenaEpisodeSampler,
    va_win: Tensor,
    te_win: Tensor,
    eps_b_test: list[LangMemoryEpisode],
    steps: int,
    seed: int,
    device: torch.device,
) -> dict[str, object]:
    """Compare BPTT complet (`A0`) vs 1-step JFB (`A2`) à `R=4` et `R=8` (prose + 2-sauts)."""
    arms: dict[str, A2LoopArmMetrics] = {}

    def _run_arm(r_loops: int, jfb: bool) -> A2LoopArmMetrics:
        _set_deterministic_seed(seed)
        mdl = UCLMC193Model(
            s_width=128,
            n_enc_layers=4,
            py5_memory=bounded_py5.py5,
            use_living_mem=True,
            use_py5=True,
            mtp_k=4,
        ).to(device)
        opt_muon, opt_adam = _make_optimizers(mdl, lr_muon=0.012, lr_adam=2.5e-3)
        rng = np.random.default_rng(seed)

        # Mesure isolée ms/step & mémoire activations sauvegardées (prose & épisode)
        xb_u8_p, sh_p, st_p = sampler.sample_batch(np.random.default_rng(seed + 1), 8, 128)
        pp_p, pm_p = bounded_py5.predict_prose_batch_np(xb_u8_p, sh_p, st_p)
        xb_pt = torch.from_numpy(xb_u8_p.astype(np.int64)).to(device)
        pp_pt = torch.from_numpy(pp_p).to(device)
        pm_pt = torch.from_numpy(pm_p).to(device)
        ep_probe = sym_ep_sampler.build_step_batch(0, b_ep=1, d_ep=0, py5_csr=bounded_py5.py5)

        mdl.train()
        mdl.zero_grad(set_to_none=True)

        def _prose_probe_loss() -> Tensor:
            with install_jfb_loop_hook(mdl, jfb=jfb):
                lg, mtp = mdl._forward_prose_train(xb_pt, pp_pt, pm_pt, n_loops=r_loops)
                return compute_mtp_loss_tensors(lg, mtp, xb_pt)[0]

        t_p0 = time.perf_counter()
        prose_act_mb = measure_saved_activations_mb(_prose_probe_loss)
        prose_ms = 1000.0 * (time.perf_counter() - t_p0)
        mdl.zero_grad(set_to_none=True)

        def _ep_probe_loss() -> Tensor:
            with install_jfb_loop_hook(mdl, jfb=jfb):
                return _compute_arena_episode_loss(mdl, ep_probe, n_loops=r_loops, device=device)

        t_e0 = time.perf_counter()
        ep_act_mb = measure_saved_activations_mb(_ep_probe_loss)
        ep_ms = 1000.0 * (time.perf_counter() - t_e0)
        mdl.zero_grad(set_to_none=True)

        t_train0 = time.perf_counter()
        for step in range(steps):
            xb_u8, sh_ids, starts = sampler.sample_batch(rng, 8, 128)
            pp_np, pm_np = bounded_py5.predict_prose_batch_np(xb_u8, sh_ids, starts)
            xb_t = torch.from_numpy(xb_u8.astype(np.int64)).to(device)
            pp_t = torch.from_numpy(pp_np).to(device)
            pm_t = torch.from_numpy(pm_np).to(device)

            with install_jfb_loop_hook(mdl, jfb=jfb):
                lg, mtp = mdl._forward_prose_train(xb_t, pp_t, pm_t, n_loops=r_loops)
                loss_prose, _ = compute_mtp_loss_tensors(lg, mtp, xb_t)
                if step % 2 == 0:
                    ep_b = sym_ep_sampler.build_step_batch(
                        step, b_ep=1, d_ep=0, py5_csr=bounded_py5.py5
                    )
                    loss_ep = _compute_arena_episode_loss(mdl, ep_b, n_loops=r_loops, device=device)
                    loss_total = loss_prose + 0.35 * loss_ep
                else:
                    loss_total = loss_prose
            _backward_scalar(loss_total)
            _step_optimizers(
                mdl, opt_muon, opt_adam, 0.012, 2.5e-3, _cosine_lr_multiplier(step, steps)
            )
        train_elapsed = time.perf_counter() - t_train0

        mdl.eval()
        val_bpc = float(_eval_suite_a_arena(mdl, va_win, n_loops=r_loops, device=device)["bpc"])
        test_bpc = float(_eval_suite_a_arena(mdl, te_win, n_loops=r_loops, device=device)["bpc"])
        sb_warm = evaluate_suite_b_p8_b7(mdl, eps_b_test, n_loops=r_loops, device=device)
        sb_cold = evaluate_persistent_memory_1shot(mdl, eps_b_test, n_loops=r_loops, device=device)
        return A2LoopArmMetrics(
            r_loops=r_loops,
            jfb=jfb,
            steps_done=steps,
            train_elapsed_s=round(train_elapsed, 2),
            prose_ms_per_step=round(prose_ms, 2),
            ep_ms_per_step=round(ep_ms, 2),
            prose_peak_act_mb=round(prose_act_mb, 3),
            ep_peak_act_mb=round(ep_act_mb, 3),
            suite_a_fr_val_bpc=round(val_bpc, 4),
            suite_a_fr_test_bpc=round(test_bpc, 4),
            suite_b_pre_b7=round(float(sb_warm["pre_b7_2hop_acc"]), 4),
            suite_b_post_b7=round(float(sb_warm["post_b7_2hop_acc"]), 4),
            suite_b_untouched_after=round(float(sb_warm["untouched_acc_after"]), 4),
            suite_b_cold_post_b7=round(float(sb_cold["cold_post_b7_persisted_acc"]), 4),
            suite_b_cold_untouched=round(float(sb_cold["cold_untouched_persisted_acc"]), 4),
        )

    arms["A0_R4_bptt"] = _run_arm(r_loops=4, jfb=False)
    arms["A2_R4_jfb"] = _run_arm(r_loops=4, jfb=True)
    arms["A0_R8_bptt"] = _run_arm(r_loops=8, jfb=False)
    arms["A2_R8_jfb"] = _run_arm(r_loops=8, jfb=True)

    r4_bpc_ok = (
        arms["A2_R4_jfb"]["suite_a_fr_val_bpc"] - arms["A0_R4_bptt"]["suite_a_fr_val_bpc"]
    ) <= 0.015
    r8_bpc_ok = (
        arms["A2_R8_jfb"]["suite_a_fr_val_bpc"] - arms["A0_R8_bptt"]["suite_a_fr_val_bpc"]
    ) <= 0.015
    r4_2hop_ok = (
        arms["A2_R4_jfb"]["suite_b_post_b7"] - arms["A0_R4_bptt"]["suite_b_post_b7"]
    ) >= -0.08
    r8_2hop_ok = (
        arms["A2_R8_jfb"]["suite_b_post_b7"] - arms["A0_R8_bptt"]["suite_b_post_b7"]
    ) >= -0.08
    mem_saving_r8 = 1.0 - (
        arms["A2_R8_jfb"]["prose_peak_act_mb"] / max(1e-6, arms["A0_R8_bptt"]["prose_peak_act_mb"])
    )
    keep = r4_bpc_ok and r8_bpc_ok and r4_2hop_ok and r8_2hop_ok and mem_saving_r8 >= 0.15
    verdict = "KEEP" if keep else "DROP"
    return {
        "arms": arms,
        "r8_act_mem_saving_frac": round(mem_saving_r8, 4),
        "r4_bpc_delta": round(
            arms["A2_R4_jfb"]["suite_a_fr_val_bpc"] - arms["A0_R4_bptt"]["suite_a_fr_val_bpc"], 4
        ),
        "r8_bpc_delta": round(
            arms["A2_R8_jfb"]["suite_a_fr_val_bpc"] - arms["A0_R8_bptt"]["suite_a_fr_val_bpc"], 4
        ),
        "verdict": verdict,
        "reason": (
            f"Économie act R=8={100 * mem_saving_r8:.1f}%, delta val_bpc R4="
            f"{arms['A2_R4_jfb']['suite_a_fr_val_bpc'] - arms['A0_R4_bptt']['suite_a_fr_val_bpc']:+.4f}, "
            f"R8={arms['A2_R8_jfb']['suite_a_fr_val_bpc'] - arms['A0_R8_bptt']['suite_a_fr_val_bpc']:+.4f}, "
            f"post_b7 R4={arms['A0_R4_bptt']['suite_b_post_b7']:.2f}->{arms['A2_R4_jfb']['suite_b_post_b7']:.2f}, "
            f"R8={arms['A0_R8_bptt']['suite_b_post_b7']:.2f}->{arms['A2_R8_jfb']['suite_b_post_b7']:.2f}"
        ),
    }


def run_exp_a3_growth(
    sampler: MultiDomainShardSampler,
    bounded_py5: BoundedLODOPitmanYor,
    va_win: Tensor,
    te_win: Tensor,
    en_win: Tensor,
    he_pairs: list[tuple[bytes, bytes]],
    gs_pairs: list[tuple[bytes, bytes]],
    steps_128: int,
    seed: int,
    device: torch.device,
) -> dict[str, object]:
    """Compare `S=128` *from scratch* vs croissance `S=64 -> S=128` (`μP`, égalité FLOPs `6·act_p·tok`)."""
    tokens_per_step = 8 * 128

    _set_deterministic_seed(seed)
    mdl_128_scratch = UCLMC193Model(
        s_width=128,
        n_enc_layers=4,
        py5_memory=bounded_py5.py5,
        use_living_mem=True,
        use_py5=True,
        mtp_k=4,
    ).to(device)
    act_p128, _ = count_active_and_total_params(mdl_128_scratch)

    _set_deterministic_seed(seed)
    mdl_64 = UCLMC193Model(
        s_width=64,
        n_enc_layers=4,
        py5_memory=bounded_py5.py5,
        use_living_mem=True,
        use_py5=True,
        mtp_k=4,
    ).to(device)
    act_p64, _ = count_active_and_total_params(mdl_64)

    flops_scratch = float(steps_128) * 6.0 * float(act_p128) * float(tokens_per_step)
    steps_phase2_128 = steps_128 // 2
    target_flops_phase1 = 0.5 * flops_scratch
    steps_phase1_64 = max(
        1, round(target_flops_phase1 / (6.0 * float(act_p64) * float(tokens_per_step)))
    )
    flops_phase1 = float(steps_phase1_64) * 6.0 * float(act_p64) * float(tokens_per_step)
    flops_grow_total = flops_phase1 + float(steps_phase2_128) * 6.0 * float(act_p128) * float(
        tokens_per_step
    )

    # 1) Bras Scratch S=128
    done_s, elapsed_s, _, _ = _train_prose_loop(
        mdl_128_scratch,
        sampler,
        bounded_py5,
        steps=steps_128,
        batch_size=8,
        seq_len=128,
        n_loops=2,
        lr_muon=0.012,
        lr_adam=2.5e-3,
        use_rho1=False,
        seed=seed,
        device=device,
    )
    vb_s, tb_s, wt_s, he_s, gs_s = _eval_prose_benchmarks(
        mdl_128_scratch, va_win, te_win, en_win, he_pairs, gs_pairs, n_loops=2, device=device
    )
    scratch_metrics = A3GrowthMetrics(
        act_params_64=act_p64,
        act_params_128=act_p128,
        steps_phase1_64=0,
        steps_phase2_128=done_s,
        steps_scratch_128=done_s,
        flops_64_phase1=0.0,
        flops_128_total=flops_scratch,
        flops_scratch_total=flops_scratch,
        elapsed_s=round(elapsed_s, 2),
        val_bpc_before_grow_64=None,
        val_bpc_after_grow_128=None,
        suite_a_fr_val_bpc=round(vb_s, 4),
        suite_a_fr_test_bpc=round(tb_s, 4),
        wikitext_en_bpc=round(wt_s, 4),
        humaneval_bpc=round(he_s, 4),
        gsm8k_bpc=round(gs_s, 4),
    )

    # 2) Bras Croissance μP S=64 (50% FLOPs, LR_muon x2 car 1/width) -> S=128 (50% FLOPs)
    _, elapsed_64, _, _ = _train_prose_loop(
        mdl_64,
        sampler,
        bounded_py5,
        steps=steps_phase1_64,
        batch_size=8,
        seq_len=128,
        n_loops=2,
        lr_muon=0.024,
        lr_adam=2.5e-3,
        use_rho1=False,
        seed=seed,
        device=device,
    )
    mdl_64.eval()
    vb_before_grow = float(_eval_suite_a_arena(mdl_64, va_win, n_loops=2, device=device)["bpc"])
    mdl_128_grown = grow_uclm_64_to_128(mdl_64, noise_std=1e-4, seed=seed)
    mdl_128_grown.eval()
    vb_after_grow = float(
        _eval_suite_a_arena(mdl_128_grown, va_win, n_loops=2, device=device)["bpc"]
    )

    _, elapsed_128_p2, _, _ = _train_prose_loop(
        mdl_128_grown,
        sampler,
        bounded_py5,
        steps=steps_phase2_128,
        batch_size=8,
        seq_len=128,
        n_loops=2,
        lr_muon=0.012,
        lr_adam=2.5e-3,
        use_rho1=False,
        seed=seed + 1000,
        device=device,
    )
    vb_g, tb_g, wt_g, he_g, gs_g = _eval_prose_benchmarks(
        mdl_128_grown, va_win, te_win, en_win, he_pairs, gs_pairs, n_loops=2, device=device
    )
    grow_metrics = A3GrowthMetrics(
        act_params_64=act_p64,
        act_params_128=act_p128,
        steps_phase1_64=steps_phase1_64,
        steps_phase2_128=steps_phase2_128,
        steps_scratch_128=done_s,
        flops_64_phase1=flops_phase1,
        flops_128_total=flops_grow_total,
        flops_scratch_total=flops_scratch,
        elapsed_s=round(elapsed_64 + elapsed_128_p2, 2),
        val_bpc_before_grow_64=round(vb_before_grow, 4),
        val_bpc_after_grow_128=round(vb_after_grow, 4),
        suite_a_fr_val_bpc=round(vb_g, 4),
        suite_a_fr_test_bpc=round(tb_g, 4),
        wikitext_en_bpc=round(wt_g, 4),
        humaneval_bpc=round(he_g, 4),
        gsm8k_bpc=round(gs_g, 4),
    )

    delta_bpc = vb_s - vb_g
    verdict = "KEEP" if delta_bpc >= -0.005 else "DROP"
    return {
        "A3_scratch_128": scratch_metrics,
        "A3_grow_64_to_128": grow_metrics,
        "flops_ratio_grow_vs_scratch": round(flops_grow_total / max(1.0, flops_scratch), 4),
        "delta_val_bpc_equal_flops": round(delta_bpc, 4),
        "transition_jump_bpc": round(vb_after_grow - vb_before_grow, 4),
        "verdict": verdict,
        "reason": (
            f"À FLOPs égaux (ratio={flops_grow_total / max(1.0, flops_scratch):.3f}), "
            f"S128 scratch={vb_s:.4f} vs grown={vb_g:.4f} (delta={delta_bpc:+.4f}, "
            f"saut transition 64->128={vb_after_grow - vb_before_grow:+.4f})"
        ),
    }


def run_exp_a4_bwt_sym(
    sampler: MultiDomainShardSampler,
    bounded_py5: BoundedLODOPitmanYor,
    base_ep_sampler: _DynamicTrainEpisodeSampler,
    te_win: Tensor,
    en_win: Tensor,
    eps_b_test: list[LangMemoryEpisode],
    eps_d_test: list[LangP6Episode],
    steps: int,
    seed: int,
    device: torch.device,
) -> dict[str, object]:
    """Compare épisodes `C193` standards (`A0_ep`) vs chaînes parallèles symétrisées (`A4_ep`)."""

    def _run_ep_arm(symmetrized: bool) -> tuple[dict[str, float], dict[str, float], float]:
        _set_deterministic_seed(seed)
        mdl = UCLMC193Model(
            s_width=128,
            n_enc_layers=4,
            py5_memory=bounded_py5.py5,
            use_living_mem=True,
            use_py5=True,
            mtp_k=4,
        ).to(device)
        ep_sampler: _ArenaDynamicEpisodeSampler = (
            SymmetrizedArenaEpisodeSampler(base_ep_sampler)
            if symmetrized
            else _ArenaDynamicEpisodeSampler(base_ep_sampler)
        )
        opt_muon, opt_adam = _make_optimizers(mdl, lr_muon=0.012, lr_adam=2.5e-3)
        rng = np.random.default_rng(seed)

        t0 = time.perf_counter()
        mdl.train()
        for step in range(steps):
            xb_u8, sh_ids, starts = sampler.sample_batch(rng, 8, 128)
            pp_np, pm_np = bounded_py5.predict_prose_batch_np(xb_u8, sh_ids, starts)
            xb_t = torch.from_numpy(xb_u8.astype(np.int64)).to(device)
            pp_t = torch.from_numpy(pp_np).to(device)
            pm_t = torch.from_numpy(pm_np).to(device)
            lg, mtp = mdl._forward_prose_train(xb_t, pp_t, pm_t, n_loops=4)
            loss_prose, _ = compute_mtp_loss_tensors(lg, mtp, xb_t)

            ep_b = ep_sampler.build_step_batch(step, b_ep=1, d_ep=1, py5_csr=bounded_py5.py5)
            loss_ep = _compute_arena_episode_loss(mdl, ep_b, n_loops=4, device=device)
            _backward_scalar(loss_prose + 0.35 * loss_ep)
            _step_optimizers(
                mdl, opt_muon, opt_adam, 0.012, 2.5e-3, _cosine_lr_multiplier(step, steps)
            )
        elapsed = time.perf_counter() - t0
        mdl.eval()
        ev = evaluate_arena_model(
            "uclm_a4" if symmetrized else "uclm_a0_ep",
            mdl,
            fr_test_win=te_win,
            en_test_win=en_win,
            eps_b_test=eps_b_test,
            eps_d_test=eps_d_test,
            eval_bench_limit=20,
            device=device,
        )
        sb_warm = evaluate_suite_b_p8_b7(mdl, eps_b_test, n_loops=4, device=device)
        sb_cold = evaluate_persistent_memory_1shot(mdl, eps_b_test, n_loops=4, device=device)
        sd_p6 = evaluate_suite_d_p6_vnm(mdl, eps_d_test, n_loops=4, device=device)
        b_all = {k: round(float(v), 4) for k, v in {**sb_warm, **sb_cold}.items()}
        d_all = {k: round(float(v), 4) for k, v in sd_p6.items()}
        arm_reports["uclm_a4" if symmetrized else "uclm_a0_ep"] = {
            "train_elapsed_s": round(elapsed, 2),
            "suite_b_warm": {k: round(float(v), 4) for k, v in sb_warm.items()},
            "suite_b_cold": {k: round(float(v), 4) for k, v in sb_cold.items()},
            "suite_d_p6": d_all,
            "arena_eval": ev,
        }
        return b_all, d_all, elapsed

    arm_reports: dict[str, object] = {}
    a0_b, a0_d, _ = _run_ep_arm(symmetrized=False)
    a4_b, a4_d, _ = _run_ep_arm(symmetrized=True)

    lift_warm = a4_b["untouched_acc_after"] - a0_b["untouched_acc_after"]
    lift_cold = a4_b["cold_untouched_persisted_acc"] - a0_b["cold_untouched_persisted_acc"]
    post_delta = a4_b["post_b7_2hop_acc"] - a0_b["post_b7_2hop_acc"]
    p6_vnm_delta = a4_d["vnm_utility_mean"] - a0_d["vnm_utility_mean"]

    keep = (
        a4_b["untouched_acc_after"] >= 0.45
        and a4_b["cold_untouched_persisted_acc"] >= 0.45
        and lift_warm >= 0.25
        and post_delta >= -0.08
        and p6_vnm_delta >= -0.15
    )
    verdict = "KEEP" if keep else "DROP"
    return {
        "A0_standard_ep": arm_reports["uclm_a0_ep"],
        "A4_symmetrized_ep": arm_reports["uclm_a4"],
        "lift_untouched_after": round(lift_warm, 4),
        "lift_cold_untouched_persisted": round(lift_cold, 4),
        "delta_post_b7": round(post_delta, 4),
        "delta_p6_vnm_utility": round(p6_vnm_delta, 4),
        "verdict": verdict,
        "reason": (
            f"untouched_after {a0_b['untouched_acc_after']:.3f}->{a4_b['untouched_acc_after']:.3f}, "
            f"cold_untouched {a0_b['cold_untouched_persisted_acc']:.3f}->"
            f"{a4_b['cold_untouched_persisted_acc']:.3f}, "
            f"post_b7 delta={post_delta:+.3f}, P6_VNM delta={p6_vnm_delta:+.3f}"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab d'ablations algorithmiques C195.")
    parser.add_argument("--n0-only", action="store_true", help="Exécute uniquement N0 (<15s).")
    parser.add_argument("--prose-steps", type=int, default=120, help="Pas d'entraînement A0/A1.")
    parser.add_argument("--a2-steps", type=int, default=50, help="Pas d'entraînement par bras A2.")
    parser.add_argument("--a3-steps", type=int, default=100, help="Pas S=128 scratch A3.")
    parser.add_argument("--a4-steps", type=int, default=70, help="Pas conjoints prose+ep A4.")
    parser.add_argument("--seed", type=int, default=195)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    t_all = time.perf_counter()
    dev = torch.device("cpu")
    sampler = MultiDomainShardSampler(TRAIN_MULTIDOMAIN_DIR, max_bytes_per_shard=4_000_000)
    bounded_py5 = BoundedLODOPitmanYor.fit_bounded(sampler, max_bytes=4_000_000, max_order=5)

    tr_sample_raw, _ = sampler.extract_bounded_prefix_bytes(1_000_000)
    tr_low = tr_sample_raw.decode("utf-8", errors="ignore").lower().encode("utf-8")
    base_ep_sampler = _DynamicTrainEpisodeSampler(
        tr_low, base_seed=args.seed, n_facts_b=6, n_facts_d=6
    )

    va_full = VALID_CORPUS_PATH.read_bytes()
    va_win = _load_windows_from_bytes(va_full[:VAL_BYTE_CUTOFF], n_max=20)
    te_win = _load_windows_from_bytes(va_full[VAL_BYTE_CUTOFF:], n_max=20)
    en_win = _load_windows_from_bytes(WIKITEXT_TEST_PATH.read_bytes(), n_max=20)
    he_pairs = _load_reference_pairs("humanevalplus", limit=20)
    gs_pairs = _load_reference_pairs("gsm8k", limit=20)
    eps_b_test = generate_lang_memory_episodes(
        "test_hidden", n_episodes=8, n_facts=6, base_seed=args.seed, forbidden_train_lower=tr_low
    )
    eps_d_test = generate_lang_p6_episodes(
        "test_hidden", n_episodes=8, n_facts=6, base_seed=args.seed, forbidden_train_lower=tr_low
    )

    print("=== [C195] Micro-preuves N0 ===", flush=True)
    n0_res = run_n0_checks(sampler, bounded_py5, tr_low, eps_b_test, eps_d_test)
    print(json.dumps(n0_res, indent=2, ensure_ascii=False), flush=True)

    if args.n0_only:
        return

    print("\n=== [C195] Exp A1 : PY5-guided Rho-1 ===", flush=True)
    a1_res = run_exp_a1_rho1(
        sampler,
        bounded_py5,
        va_win,
        te_win,
        en_win,
        he_pairs,
        gs_pairs,
        args.prose_steps,
        args.seed,
        dev,
    )
    print(f"[A1] {a1_res['verdict']} -> {a1_res['reason']}", flush=True)

    print("\n=== [C195] Exp A2 : 1-Step JFB R=4 & R=8 ===", flush=True)
    sym_ep = SymmetrizedArenaEpisodeSampler(base_ep_sampler)
    a2_res = run_exp_a2_jfb(
        sampler, bounded_py5, sym_ep, va_win, te_win, eps_b_test, args.a2_steps, args.seed, dev
    )
    print(f"[A2] {a2_res['verdict']} -> {a2_res['reason']}", flush=True)

    print("\n=== [C195] Exp A3 : μP + Growth S=64 -> S=128 ===", flush=True)
    a3_res = run_exp_a3_growth(
        sampler,
        bounded_py5,
        va_win,
        te_win,
        en_win,
        he_pairs,
        gs_pairs,
        args.a3_steps,
        args.seed,
        dev,
    )
    print(f"[A3] {a3_res['verdict']} -> {a3_res['reason']}", flush=True)

    print("\n=== [C195] Exp A4 : Symmetrized 2-hop BWT ===", flush=True)
    a4_res = run_exp_a4_bwt_sym(
        sampler,
        bounded_py5,
        base_ep_sampler,
        te_win,
        en_win,
        eps_b_test,
        eps_d_test,
        args.a4_steps,
        args.seed,
        dev,
    )
    print(f"[A4] {a4_res['verdict']} -> {a4_res['reason']}", flush=True)

    verdicts = {
        "A1_rho1_surprise_backprop": a1_res["verdict"],
        "A2_jfb_1step_loop": a2_res["verdict"],
        "A3_mup_growth_64_to_128": a3_res["verdict"],
        "A4_bwt_2hop_symmetrized": a4_res["verdict"],
    }
    report: dict[str, object] = {
        "experiment": "C195_ablation_algo",
        "device": str(dev),
        "seed": args.seed,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "n0_checks": n0_res,
        "A1_rho1": a1_res,
        "A2_jfb": a2_res,
        "A3_growth": a3_res,
        "A4_bwt": a4_res,
        "verdicts": verdicts,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\n=== [C195] Terminé en {report['total_elapsed_s']}s | Verdicts: {verdicts} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
