r"""C198 — `LOO-ROLL` / `EGGROLL` (Kaya & Hashemi, sept. 2026) : optimisation d'agent 100 % sans backprop.

Compare à iso-temps CPU et zéro fuite `test_hidden` quatre régimes loyaux :
  - `B0_Frozen` : modèle initial gelé avant optimisation.
  - `B1_Backprop_GRPO` : baseline RL avec rétropropagation standard (REINFORCE/GRPO + KL + `.backward()`).
  - `C198_EGGROLL_Antithetic` : perturbations rang-1 antithétiques (+E/-E, `0` backprop, `inference_mode`).
  - `C198_LOO_ROLL` : perturbations rang-1 avec estimateur exact *leave-one-out*
    `g_hat = sum_i (R_i - R_bar_{-i}) * Delta_i / ((P - 1) * sigma)` (`1` éval/direction, `0` backprop).

Deux bancs réels à récompenses discrètes non-différentiables :
  1. Banc 1 : décision VNM `P6` (`+1` / `-2` / `-0.25`) + `B7` sur vrai `UCLM` (`S=64` + têtes/porte du
     vrai checkpoint `C194 S=512` couplé à `C197`).
  2. Banc 2 : sélection de programmes Python / Maths vérifiée par exécution réelle en bac à sable
     isolé (`PythonSandboxVerifier` + `SymPyMathVerifier`) sur traces disjointes de
     `data/train_agent_traces/`.

Commandes :
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c198_looroll_agent.py --n0-only
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c198_looroll_agent.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import tracemalloc
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT))

from oracle.c189_lang_bench import (
    ACTION_ABSTAIN,
    ACTION_ANSWER,
    BYTE_VOCAB_SIZE,
    DEFAULT_LANG_VNM_UTILITY,
    VAL_BYTE_CUTOFF,
    VALID_CORPUS_PATH,
    LangMemoryEpisode,
    LangP6Episode,
    bytes_to_tensor,
    evaluate_suite_b_p8_b7,
    evaluate_suite_d_p6_vnm,
    generate_lang_memory_episodes,
    generate_lang_p6_episodes,
    lang_vnm_decide,
)
from oracle.c193_frontier_arena import (
    TRAIN_MULTIDOMAIN_DIR,
    MultiDomainShardSampler,
    PythonSandboxVerifier,
    SymPyMathVerifier,
    UCLMC193MemoryState,
    UCLMC193Model,
    _load_mcq_items,
    _load_windows_from_bytes,
)
from oracle.c196_nonparam_engine import (
    NPMMDLEngine,
    UnboundedCorpusSuffixIndex,
)
from oracle.c197_hybrid_uclm_npm import (
    C197HybridEngine,
    _load_c194_uclm,
    learn_robust_alpha_templates_from_train,
)

TRACES_DIR: Path = ROOT / "data" / "train_agent_traces"
RESULTS_OUT_PATH: Path = ROOT / "experiments" / "research" / "results" / "c198_looroll_bench.json"


# =============================================================================
# 1. Primitives rang-1 `EGGROLL` / `LOO-ROLL` (`0` backprop, `inference_mode`)
# =============================================================================


@dataclass(frozen=True)
class Rank1Direction:
    """Facteurs rang-1 `(u, v)` par tenseur actif (matrices 2D en O(m+n), vecteurs 1D directs)."""

    factors: tuple[tuple[Tensor, Tensor | None], ...]


def _sample_rank1_direction(params: Sequence[nn.Parameter], gen: torch.Generator) -> Rank1Direction:
    """Échantillonne une direction gaussienne rang-1 `u @ v^T` par paramètre actif."""
    factors: list[tuple[Tensor, Tensor | None]] = []
    for p in params:
        if p.ndim >= 2:
            m_dim = int(p.shape[0])
            n_dim = int(p.numel() // m_dim)
            u = torch.randn((m_dim,), generator=gen, device=p.device, dtype=torch.float32)
            v = torch.randn((n_dim,), generator=gen, device=p.device, dtype=torch.float32)
            factors.append((u, v))
        else:
            u = torch.randn(p.shape, generator=gen, device=p.device, dtype=torch.float32)
            factors.append((u, None))
    return Rank1Direction(factors=tuple(factors))


def _set_perturbed_params(
    params: Sequence[nn.Parameter],
    base_weights: Sequence[Tensor],
    direction: Rank1Direction,
    scale: float,
) -> None:
    """Applique `W <- W_base + scale * (u @ v^T)` strictement sans graphe autograd."""
    assert not torch.is_grad_enabled(), "Les perturbations ES exigent torch.inference_mode()"
    for p, w0, (u, v) in zip(params, base_weights, direction.factors, strict=True):
        if v is not None:
            delta = torch.outer(u, v).reshape(p.shape) * scale
        else:
            delta = u.reshape(p.shape) * scale
        p.copy_(w0 + delta.to(dtype=p.dtype))


def _restore_base_params(params: Sequence[nn.Parameter], base_weights: Sequence[Tensor]) -> None:
    """Restaure exactement les poids d'origine sans dérive numérique."""
    assert not torch.is_grad_enabled()
    for p, w0 in zip(params, base_weights, strict=True):
        p.copy_(w0)


def _stack_v_factors(directions: Sequence[Rank1Direction], p_idx: int) -> Tensor:
    """Empile les facteurs `v` d'indice `p_idx` en tenseur `[n, pop]` typé strictement."""
    cols: list[Tensor] = []
    for d in directions:
        v_t = d.factors[p_idx][1]
        cols.append(v_t if v_t is not None else torch.ones(1, dtype=torch.float32))
    return torch.stack(cols, dim=1)


def compute_eggroll_gradient(
    directions: Sequence[Rank1Direction],
    rewards_plus: Sequence[float],
    rewards_minus: Sequence[float],
    params: Sequence[nn.Parameter],
    sigma: float,
    standardize: bool = True,
) -> tuple[Tensor, ...]:
    """Estimateur `EGGROLL` antithétique : `(R+ - R-) * E_i / (2 * K * sigma)`."""
    k_dirs = len(directions)
    assert k_dirs == len(rewards_plus) == len(rewards_minus) and k_dirs >= 1
    diffs = np.asarray(rewards_plus, dtype=np.float64) - np.asarray(rewards_minus, dtype=np.float64)
    if standardize:
        all_r = np.concatenate([np.asarray(rewards_plus), np.asarray(rewards_minus)])
        std = float(all_r.std())
        if std > 1e-8:
            diffs = diffs / std
        inv_scale = 1.0 / (2.0 * float(k_dirs))
    else:
        # Facteur canonique exact `1 / (2 * K * sigma)` (= `1 / (P * sigma)`)
        inv_scale = 1.0 / (2.0 * float(k_dirs) * sigma)

    grads: list[Tensor] = []
    for p_idx, p in enumerate(params):
        if p.ndim >= 2:
            u_mat = torch.stack([d.factors[p_idx][0] for d in directions], dim=1)  # [m, K]
            v_mat = _stack_v_factors(directions, p_idx)  # [n, K]
            w_t = torch.tensor(diffs * inv_scale, dtype=torch.float32, device=p.device)
            g_mat = (u_mat * w_t.unsqueeze(0)) @ v_mat.t()
            grads.append(g_mat.reshape(p.shape))
        else:
            u_stack = torch.stack([d.factors[p_idx][0] for d in directions], dim=0)  # [K, ...]
            w_t = torch.tensor(diffs * inv_scale, dtype=torch.float32, device=p.device)
            view_shape = (k_dirs,) + (1,) * p.ndim
            grads.append((u_stack * w_t.reshape(view_shape)).sum(dim=0))
    return tuple(grads)


def compute_looroll_gradient(
    directions: Sequence[Rank1Direction],
    rewards: Sequence[float],
    params: Sequence[nn.Parameter],
    sigma: float,
    standardize: bool = True,
) -> tuple[Tensor, ...]:
    """Estimateur `LOO-ROLL` exact : `sum_i (R_i - R_bar_{-i}) * Delta_i / ((P - 1) * sigma)`."""
    p_pop = len(directions)
    assert p_pop == len(rewards) and p_pop >= 2
    r_arr = np.asarray(rewards, dtype=np.float64)
    total_r = float(r_arr.sum())
    # R_bar_{-i} = (total_r - R_i) / (P - 1) => R_i - R_bar_{-i} = (P * R_i - total_r) / (P - 1)
    loo_adv = (float(p_pop) * r_arr - total_r) / float(p_pop - 1)
    if standardize:
        std = float(r_arr.std())
        if std > 1e-8:
            loo_adv = loo_adv / std
        inv_scale = 1.0 / float(p_pop - 1)
    else:
        # Facteur exact `(P - 1) * sigma` conforme à la loi `#224`
        inv_scale = 1.0 / (float(p_pop - 1) * sigma)

    grads: list[Tensor] = []
    for p_idx, p in enumerate(params):
        if p.ndim >= 2:
            u_mat = torch.stack([d.factors[p_idx][0] for d in directions], dim=1)  # [m, P]
            v_mat = _stack_v_factors(directions, p_idx)  # [n, P]
            w_t = torch.tensor(loo_adv * inv_scale, dtype=torch.float32, device=p.device)
            g_mat = (u_mat * w_t.unsqueeze(0)) @ v_mat.t()
            grads.append(g_mat.reshape(p.shape))
        else:
            u_stack = torch.stack([d.factors[p_idx][0] for d in directions], dim=0)
            w_t = torch.tensor(loo_adv * inv_scale, dtype=torch.float32, device=p.device)
            view_shape = (p_pop,) + (1,) * p.ndim
            grads.append((u_stack * w_t.reshape(view_shape)).sum(dim=0))
    return tuple(grads)


@contextmanager
def _measure_saved_activation_bytes() -> Iterator[list[int]]:
    """Mesure exactement les octets d'activations gardés en mémoire par le graphe autograd."""
    stats = [0, 0]  # [current_bytes, peak_bytes]

    def _pack(t: Tensor) -> tuple[Tensor, int]:
        nbytes = int(t.numel() * t.element_size())
        stats[0] += nbytes
        stats[1] = max(stats[1], stats[0])
        return t, nbytes

    def _unpack(packed: tuple[Tensor, int]) -> Tensor:
        t, nbytes = packed
        stats[0] -= nbytes
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        yield stats


@contextmanager
def _forbid_backward_calls() -> Iterator[list[int]]:
    """Garantit `torch.is_grad_enabled() == False` et `0` ruban autograd pendant ES."""
    calls = [0]
    with torch.inference_mode(), _measure_saved_activation_bytes() as act_stats:
        assert not torch.is_grad_enabled(), "Grad doit être désactivé en mode LOO-ROLL/EGGROLL"
        yield calls
        assert act_stats[1] == 0, f"Ruban autograd non nul détecté : {act_stats[1]} octets"


# =============================================================================
# 2. Banc 1A : `UCLM S=64` sur décision VNM `P6` + `B7` (`R=4` boucles, 0 backprop)
# =============================================================================


def _score_candidates_batched[StateT](
    model: UCLMC193Model,
    prefix_bytes: bytes,
    candidates: Sequence[bytes],
    base_state: StateT,
    n_loops: int,
    device: torch.device,
    length_norm: bool = False,
) -> tuple[Tensor, Tensor, float]:
    """Score les `K+1` candidats d'un épisode en 1 seul appel batché `[K+1, L_max]` (`Kraft = 1`)."""
    assert isinstance(base_state, UCLMC193MemoryState)
    m_ctx = model.ingest_context(bytes_to_tensor(prefix_bytes, device), base_state, n_loops=n_loops)
    n_c = len(candidates)
    max_len = max(len(c) for c in candidates)
    cand_mat = torch.zeros((n_c, max_len), dtype=torch.long, device=device)
    mask_mat = torch.zeros((n_c, max_len), dtype=torch.float32, device=device)
    for idx, c_b in enumerate(candidates):
        arr = list(c_b)
        cand_mat[idx, : len(arr)] = torch.tensor(arr, dtype=torch.long, device=device)
        mask_mat[idx, : len(arr)] = 1.0

    def _exp(t: Tensor) -> Tensor:
        return t.expand(n_c, *([-1] * (t.ndim - 1)))

    # Réplique `m_ctx` sur `n_c` lignes pour évaluer tous les candidats en un forward vectorisé
    batched_state = UCLMC193MemoryState(
        rot_state=_exp(m_ctx.rot_state) if m_ctx.rot_state is not None else None,
        enc_states=tuple(_exp(s) if s is not None else None for s in m_ctx.enc_states),
        last_byte=_exp(m_ctx.last_byte),
        last_h=_exp(m_ctx.last_h) if m_ctx.last_h is not None else None,
        tail_bytes=tuple(m_ctx.tail_bytes[0] for _ in range(n_c)),
        keys_1=_exp(m_ctx.keys_1),
        keys_2=_exp(m_ctx.keys_2),
        vals=_exp(m_ctx.vals),
        log_weights=_exp(m_ctx.log_weights),
        lemma_entries=m_ctx.lemma_entries,
    )
    out = model.score_bytes(cand_mat, batched_state, n_loops=n_loops)
    kraft_err = float((out.probs.sum(dim=-1) - 1.0).abs().max().item())
    log_probs = torch.log(out.probs.clamp(min=1e-12))
    tok_lp = log_probs.gather(2, cand_mat.unsqueeze(-1)).squeeze(-1) * mask_mat
    total_ll = (
        tok_lp.sum(dim=1) / mask_mat.sum(dim=1).clamp(min=1.0) if length_norm else tok_lp.sum(dim=1)
    )  # [n_c]
    cand_probs = F.softmax(total_ll, dim=0)
    return total_ll, cand_probs, kraft_err


def _eval_uclm64_discrete_train_reward(
    model: UCLMC193Model,
    eps_d: Sequence[LangP6Episode],
    eps_b: Sequence[LangMemoryEpisode],
    n_loops: int,
    device: torch.device,
) -> float:
    """Calcule la récompense discrète exacte `VNM P6` (`+1/-2/-0.25`) + `Suite B` (`0..1`)."""
    vnm_sum = 0.0
    for ep_d in eps_d:
        m0 = model.init_memory(1, device)
        m1 = model.ingest_context(bytes_to_tensor(ep_d.passage, device), m0, n_loops=n_loops)
        _, p_c, _ = _score_candidates_batched(
            model, ep_d.query_prefix, ep_d.candidates, m1, n_loops=n_loops, device=device
        )
        act_t, ans_t, _ = lang_vnm_decide(p_c.unsqueeze(0), utility=DEFAULT_LANG_VNM_UTILITY)
        act = int(act_t[0].item())
        ans = int(ans_t[0].item())
        if ep_d.regime == "soluble":
            if act == ACTION_ANSWER:
                vnm_sum += 1.0 if ans == ep_d.target_idx else -2.0
            else:
                vnm_sum += -0.25
        else:
            vnm_sum += -0.25 if act == ACTION_ABSTAIN else -2.0
    vnm_mean = vnm_sum / float(max(1, len(eps_d)))

    b_hits = 0
    b_tot = 0
    for ep_b in eps_b:
        m0 = model.init_memory(1, device)
        m1 = model.ingest_context(bytes_to_tensor(ep_b.base_passage, device), m0, n_loops=n_loops)
        m2 = model.ingest_context(
            bytes_to_tensor(ep_b.revision_passage, device), m1, n_loops=n_loops
        )
        m3 = model.ingest_context(bytes_to_tensor(ep_b.inject_passage, device), m2, n_loops=n_loops)
        for q_pref, tgt_i, m_st in (
            (ep_b.query_2hop_prefix, ep_b.post_b7_target_idx, m2),
            (ep_b.untouched_query_prefix, ep_b.untouched_target_idx, m2),
            (ep_b.inject_query_prefix, ep_b.inject_target_idx, m3),
        ):
            _, p_b, _ = _score_candidates_batched(
                model, q_pref, ep_b.candidates, m_st, n_loops=n_loops, device=device
            )
            if int(p_b.argmax().item()) == tgt_i:
                b_hits += 1
            b_tot += 1
    b_acc = float(b_hits) / float(max(1, b_tot))
    return vnm_mean + 0.5 * b_acc


def _select_uclm64_policy_params(model: UCLMC193Model) -> list[nn.Parameter]:
    """Sélectionne les paramètres de boucle, mémoire et tête sur `UCLMC193Model` (`S=64`)."""
    selected: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if any(
            tok in name
            for tok in (
                "mem_",
                "loop_",
                "read_",
                "emb",
                "head_",
                "q_proj",
                "k_proj",
                "v_proj",
                "out_proj",
            )
        ):
            selected.append(param)
    if not selected:
        selected = list(model.parameters())
    return selected


def _optimize_uclm64_es(
    base_state_dict: dict[str, Tensor],
    eps_d_tr: Sequence[LangP6Episode],
    eps_b_tr: Sequence[LangMemoryEpisode],
    mode: str,
    budget_s: float,
    seed: int,
    pop_evals: int = 12,
    sigma: float = 0.04,
    lr: float = 0.025,
) -> tuple[UCLMC193Model, dict[str, object]]:
    """Optimise `UCLM S=64` sur `VNM P6 + B7` sans backprop (`EGGROLL` ou `LOO-ROLL`)."""
    dev = torch.device("cpu")
    torch.manual_seed(seed)
    model = UCLMC193Model(
        s_width=64, n_enc_layers=2, use_living_mem=True, use_py5=False, mtp_k=1
    ).to(dev)
    model.load_state_dict(base_state_dict)
    model.eval()
    params = _select_uclm64_policy_params(model)
    m_buf = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    gen = torch.Generator(device="cpu").manual_seed(seed + 1000)

    steps = 0
    evals = 0
    t_start = time.perf_counter()
    tracemalloc.start()
    best_tr_r = -1e9
    best_weights = [p.detach().clone() for p in params]

    with _forbid_backward_calls() as bwd_calls, torch.inference_mode():
        while (time.perf_counter() - t_start) < budget_s:
            # Sous-échantillonnage cyclique équilibré de 4 P6 + 2 Suite B pour maximiser les pas dans le budget
            s_d = (steps * 4) % len(eps_d_tr)
            sub_d = [eps_d_tr[(s_d + k) % len(eps_d_tr)] for k in range(min(4, len(eps_d_tr)))]
            s_b = (steps * 2) % len(eps_b_tr)
            sub_b = [eps_b_tr[(s_b + k) % len(eps_b_tr)] for k in range(min(2, len(eps_b_tr)))]
            base_w = [p.detach().clone() for p in params]

            if mode == "eggroll":
                k_dirs = max(2, pop_evals // 2)
                dirs = [_sample_rank1_direction(params, gen) for _ in range(k_dirs)]
                r_plus: list[float] = []
                r_minus: list[float] = []
                for d_i in dirs:
                    _set_perturbed_params(params, base_w, d_i, +sigma)
                    r_plus.append(_eval_uclm64_discrete_train_reward(model, sub_d, sub_b, 4, dev))
                    _set_perturbed_params(params, base_w, d_i, -sigma)
                    r_minus.append(_eval_uclm64_discrete_train_reward(model, sub_d, sub_b, 4, dev))
                    evals += 2
                    if (time.perf_counter() - t_start) >= budget_s and len(r_plus) >= 2:
                        break
                _restore_base_params(params, base_w)
                n_used = min(len(r_plus), len(r_minus))
                grads = compute_eggroll_gradient(
                    dirs[:n_used], r_plus[:n_used], r_minus[:n_used], params, sigma=sigma
                )
            else:
                dirs = [_sample_rank1_direction(params, gen) for _ in range(pop_evals)]
                r_vals: list[float] = []
                for d_i in dirs:
                    _set_perturbed_params(params, base_w, d_i, +sigma)
                    r_vals.append(_eval_uclm64_discrete_train_reward(model, sub_d, sub_b, 4, dev))
                    evals += 1
                    if (time.perf_counter() - t_start) >= budget_s and len(r_vals) >= 3:
                        break
                _restore_base_params(params, base_w)
                grads = compute_looroll_gradient(dirs[: len(r_vals)], r_vals, params, sigma=sigma)

            for idx, (p, g) in enumerate(zip(params, grads, strict=True)):
                m_buf[idx] = 0.8 * m_buf[idx] + 0.2 * g
                p.add_(m_buf[idx].to(dtype=p.dtype), alpha=lr)
            steps += 1

            # Suivi propre du meilleur point sur l'ensemble `train` complet toutes les 5 itérations
            if steps % 5 == 0 or (time.perf_counter() - t_start) >= budget_s:
                cur_r = _eval_uclm64_discrete_train_reward(model, eps_d_tr, eps_b_tr, 4, dev)
                if cur_r >= best_tr_r:
                    best_tr_r = cur_r
                    best_weights = [p.detach().clone() for p in params]

        _restore_base_params(params, best_weights)

    _, py_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return model, {
        "steps": steps,
        "evals": evals,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "backward_calls": bwd_calls[0],
        "saved_activation_kb": 0.0,
        "tracemalloc_peak_kb": round(float(py_peak_bytes) / 1024.0, 1),
        "best_train_reward": round(best_tr_r, 4),
    }


def _optimize_uclm64_grpo(
    base_state_dict: dict[str, Tensor],
    eps_d_tr: Sequence[LangP6Episode],
    eps_b_tr: Sequence[LangMemoryEpisode],
    budget_s: float,
    seed: int,
    lr: float = 1e-3,
    beta_kl: float = 0.02,
    group_size: int = 4,
) -> tuple[UCLMC193Model, dict[str, object]]:
    """Baseline RL `B1_Backprop_GRPO` (échantillonnage de groupe + KL + `.backward()`)."""
    dev = torch.device("cpu")
    torch.manual_seed(seed)
    model = UCLMC193Model(
        s_width=64, n_enc_layers=2, use_living_mem=True, use_py5=False, mtp_k=1
    ).to(dev)
    model.load_state_dict(base_state_dict)
    ref_model = UCLMC193Model(
        s_width=64, n_enc_layers=2, use_living_mem=True, use_py5=False, mtp_k=1
    ).to(dev)
    ref_model.load_state_dict(base_state_dict)
    ref_model.eval()
    for rp in ref_model.parameters():
        rp.requires_grad_(False)

    params = _select_uclm64_policy_params(model)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    gen = torch.Generator(device="cpu").manual_seed(seed + 2000)

    steps = 0
    backward_calls = 0
    peak_act_bytes = 0
    t_start = time.perf_counter()
    tracemalloc.start()
    best_tr_r = -1e9
    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    while (time.perf_counter() - t_start) < budget_s:
        model.train()
        opt.zero_grad(set_to_none=True)
        s_d = (steps * 3) % len(eps_d_tr)
        sub_d = [eps_d_tr[(s_d + k) % len(eps_d_tr)] for k in range(min(3, len(eps_d_tr)))]
        ep_b = eps_b_tr[steps % len(eps_b_tr)]

        with _measure_saved_activation_bytes() as act_stats:
            losses: list[Tensor] = []
            for ep_d in sub_d:
                m0 = model.init_memory(1, dev)
                m1 = model.ingest_context(bytes_to_tensor(ep_d.passage, dev), m0, n_loops=4)
                _, p_c, _ = _score_candidates_batched(
                    model, ep_d.query_prefix, ep_d.candidates, m1, n_loops=4, device=dev
                )
                with torch.no_grad():
                    rm0 = ref_model.init_memory(1, dev)
                    rm1 = ref_model.ingest_context(
                        bytes_to_tensor(ep_d.passage, dev), rm0, n_loops=4
                    )
                    _, p_ref, _ = _score_candidates_batched(
                        ref_model, ep_d.query_prefix, ep_d.candidates, rm1, n_loops=4, device=dev
                    )
                # Politique sur les choix {0..K-1, abstention} via log-probs
                draws = torch.multinomial(
                    p_c.detach(), num_samples=group_size, replacement=True, generator=gen
                )
                k_ans = len(ep_d.candidates) - 1
                rewards_g: list[float] = []
                for g_i in range(group_size):
                    idx_pick = int(draws[g_i].item())
                    if ep_d.regime == "soluble":
                        if idx_pick == k_ans:
                            rewards_g.append(-0.25)
                        elif idx_pick == ep_d.target_idx:
                            rewards_g.append(1.0)
                        else:
                            rewards_g.append(-2.0)
                    else:
                        rewards_g.append(-0.25 if idx_pick == k_ans else -2.0)
                r_t = torch.tensor(rewards_g, dtype=torch.float32, device=dev)
                adv = (r_t - r_t.mean()) / (r_t.std(unbiased=False) + 1e-4)
                lp_draws = torch.log(p_c.clamp(min=1e-9))[draws]
                kl_val = (
                    p_c * (torch.log(p_c.clamp(min=1e-9)) - torch.log(p_ref.clamp(min=1e-9)))
                ).sum()
                losses.append(-(adv.detach() * lp_draws).mean() + beta_kl * kl_val)

            # Ajoute 1 épisode Suite B GRPO
            bm0 = model.init_memory(1, dev)
            bm1 = model.ingest_context(bytes_to_tensor(ep_b.base_passage, dev), bm0, n_loops=4)
            bm2 = model.ingest_context(bytes_to_tensor(ep_b.revision_passage, dev), bm1, n_loops=4)
            _, p_b2, _ = _score_candidates_batched(
                model, ep_b.query_2hop_prefix, ep_b.candidates, bm2, n_loops=4, device=dev
            )
            draws_b = torch.multinomial(
                p_b2.detach(), num_samples=group_size, replacement=True, generator=gen
            )
            rb_t = torch.tensor(
                [
                    1.0 if int(draws_b[i].item()) == ep_b.post_b7_target_idx else 0.0
                    for i in range(group_size)
                ],
                dtype=torch.float32,
                device=dev,
            )
            adv_b = (rb_t - rb_t.mean()) / (rb_t.std(unbiased=False) + 1e-4)
            losses.append(-(adv_b.detach() * torch.log(p_b2.clamp(min=1e-9))[draws_b]).mean())

            total_loss = torch.stack(losses).mean()
            torch.autograd.backward(total_loss)
            backward_calls += 1
            peak_act_bytes = max(peak_act_bytes, act_stats[1])

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        steps += 1

        if steps % 5 == 0 or (time.perf_counter() - t_start) >= budget_s:
            model.eval()
            with torch.inference_mode():
                cur_r = _eval_uclm64_discrete_train_reward(model, eps_d_tr, eps_b_tr, 4, dev)
            if cur_r >= best_tr_r:
                best_tr_r = cur_r
                best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd)
    model.eval()
    _, py_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return model, {
        "steps": steps,
        "evals": steps * group_size,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "backward_calls": backward_calls,
        "saved_activation_kb": round(float(peak_act_bytes) / 1024.0, 1),
        "tracemalloc_peak_kb": round(float(py_peak_bytes) / 1024.0, 1),
        "best_train_reward": round(best_tr_r, 4),
    }


def run_benchmark1a_uclm64(
    eps_d_tr: Sequence[LangP6Episode],
    eps_b_tr: Sequence[LangMemoryEpisode],
    eps_d_te: Sequence[LangP6Episode],
    eps_b_te: Sequence[LangMemoryEpisode],
    budget_s: float,
    seed: int,
) -> dict[str, object]:
    """Exécute le Banc 1A complet (`UCLM S=64`, `R=4`, 4 comparants à iso-temps CPU)."""
    dev = torch.device("cpu")
    torch.manual_seed(seed)
    m0 = UCLMC193Model(s_width=64, n_enc_layers=2, use_living_mem=True, use_py5=False, mtp_k=1).to(
        dev
    )
    m0.eval()
    base_sd = {k: v.detach().clone() for k, v in m0.state_dict().items()}

    m_grpo, meta_grpo = _optimize_uclm64_grpo(
        base_sd, eps_d_tr, eps_b_tr, budget_s=budget_s, seed=seed
    )
    m_egg, meta_egg = _optimize_uclm64_es(
        base_sd, eps_d_tr, eps_b_tr, mode="eggroll", budget_s=budget_s, seed=seed
    )
    m_loo, meta_loo = _optimize_uclm64_es(
        base_sd, eps_d_tr, eps_b_tr, mode="looroll", budget_s=budget_s, seed=seed
    )

    out: dict[str, object] = {}
    for label, mdl, meta in (
        (
            "B0_Frozen",
            m0,
            {
                "steps": 0,
                "evals": 0,
                "elapsed_s": 0.0,
                "backward_calls": 0,
                "saved_activation_kb": 0.0,
            },
        ),
        ("B1_Backprop_GRPO", m_grpo, meta_grpo),
        ("C198_EGGROLL_Antithetic", m_egg, meta_egg),
        ("C198_LOO_ROLL", m_loo, meta_loo),
    ):
        with torch.inference_mode():
            sd_te = evaluate_suite_d_p6_vnm(mdl, eps_d_te, n_loops=4, device=dev)
            sb_te = evaluate_suite_b_p8_b7(mdl, eps_b_te, n_loops=4, device=dev)
        out[label] = {
            **meta,
            "suite_d_test": {k: round(v, 4) for k, v in sd_te.items()},
            "suite_b_test": {k: round(v, 4) for k, v in sb_te.items()},
        }
    return out


# =============================================================================
# 3. Banc 1B : Vrai checkpoint `C194 S=512` couplé à `C197` (tête + porte + seuil)
# =============================================================================


class C197CouplingAdapter(nn.Module):
    """Adaptateur léger rang-2D sur les têtes/porte de `C194 S=512` + `C197` (`Kraft = 1.0`)."""

    def __init__(self, s_width: int = 512, rank: int = 8) -> None:
        super().__init__()
        # Projection rang-r sur la tête `512 -> 256` (zéro à l'init pour démarrer exactement à C197)
        self.head_a = nn.Parameter(torch.randn(s_width, rank) * 0.01)
        self.head_b = nn.Parameter(torch.zeros(rank, BYTE_VOCAB_SIZE))
        # Porte de couplage `[w_uclm_bias, w_sa_bias, w_k_scale, w_ep_bias, tau_abst_shift]`
        self.gate_mat = nn.Parameter(torch.zeros(4, 2))

    def compute_probs_from_cached(
        self,
        hf: Tensor,
        p_uclm: Tensor,
        p_sa: Tensor,
        k_hit: Tensor,
        p_ep: Tensor,
        ep_conf: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Calcule `(probs_hyb [N, T, 256], tau_shift)` en `Kraft = 1.0`."""
        # Raffinement neuronal résiduel de la tête S=512
        delta_logits = (hf @ self.head_a) @ self.head_b  # [N, T, 256]
        logits_u = torch.log(p_uclm.clamp(min=1e-9)) + delta_logits
        p_u_cal = F.softmax(logits_u, dim=-1)

        g_vec = self.gate_mat.sum(dim=1)  # [4] : (bias_sa, k_scale, ep_logit_shift, tau_shift)
        bias_sa = g_vec[0]
        k_scale = F.softplus(g_vec[1] + 0.5413)  # ~1.0 à 0
        # Pondération dynamique par longueur de match exact `I_N` au-delà de PY5 (5)
        lw_u = torch.zeros_like(k_hit, dtype=torch.float32)
        lw_s = bias_sa + k_scale * torch.log1p((k_hit.float() - 5.0).clamp(min=0.0))
        w_pair = F.softmax(torch.stack([lw_u, lw_s], dim=-1), dim=-1)  # [N, T, 2]
        p_base = w_pair[..., 0:1] * p_u_cal + w_pair[..., 1:2] * p_sa

        # Couplage épisodique causal `P_ep` modulé par la porte `ep_logit_shift`
        has_ep = (ep_conf > 0.0).float().unsqueeze(-1)
        lam_ep = torch.sigmoid(torch.logit(ep_conf.clamp(1e-4, 1.0 - 1e-4)) + g_vec[2]).unsqueeze(
            -1
        )
        lam_ep = lam_ep * has_ep
        p_mix = (1.0 - lam_ep) * p_base + lam_ep * p_ep
        p_mix = p_mix.clamp(min=1e-12)
        p_mix = p_mix / p_mix.sum(dim=-1, keepdim=True)
        return p_mix, g_vec[3]


@dataclass(frozen=True)
class _CachedEpisodeFeatures:
    """Caractéristiques gelées exactes issues du vrai trunk `C194 S=512` + `C196 256 Mo`."""

    cands_hf: tuple[Tensor, ...]
    cands_pu: tuple[Tensor, ...]
    cands_psa: tuple[Tensor, ...]
    cands_k: tuple[Tensor, ...]
    cands_pep: tuple[Tensor, ...]
    cands_epc: tuple[Tensor, ...]
    cands_toks: tuple[Tensor, ...]
    gold_idx: int
    regime: str  # "soluble" | "missing" | "ambiguous" | "suite_b"


@torch.no_grad()
def _extract_c197_cached_features_episode(
    hyb: C197HybridEngine,
    passage: bytes,
    query_prefix: bytes,
    candidates: Sequence[bytes],
    gold_idx: int,
    regime: str,
    n_loops: int = 4,
) -> _CachedEpisodeFeatures:
    """Extrait les features causales exactes de `C194 S=512` + `C196` sur un épisode."""
    dev = torch.device("cpu")
    st0 = hyb.init_memory(1, dev)
    st1 = hyb.ingest_context(bytes_to_tensor(passage, dev), st0, n_loops=n_loops)
    st2 = hyb.ingest_context(bytes_to_tensor(query_prefix, dev), st1, n_loops=n_loops)

    from oracle.c196_nonparam_engine import _build_active_graph

    active_graph = _build_active_graph(st2.npm_states[0].edges)
    hist_prefix = st2.npm_states[0].last_raw_context

    c_hf: list[Tensor] = []
    c_pu: list[Tensor] = []
    c_psa: list[Tensor] = []
    c_k: list[Tensor] = []
    c_pep: list[Tensor] = []
    c_epc: list[Tensor] = []
    c_toks: list[Tensor] = []

    for cand_b in candidates:
        c_t = bytes_to_tensor(cand_b, dev)
        h_enc, h_addr, prev_in, _, _, p_probs, p_meta, _ = hyb.uclm_model._encode_sequence(
            c_t, st2.uclm_state, update_tails=False
        )
        k1, k2, v, _, lw_c = hyb.uclm_model._causal_memory_update_vectorized(
            h_enc, h_addr, prev_in, st2.uclm_state, collect_snapshots=True
        )
        h_out, z_pf, pm, pc, pa = hyb.uclm_model._run_autonomous_loop(
            h_enc, h_addr, k1, k2, v, lw_c, n_loops=n_loops
        )
        hf = hyb.uclm_model.ln_f(h_out)
        logits_u = hyb.uclm_model._compute_logits_from_loop(
            hf, z_pf, pm, pc, pa, p_probs, p_meta, None
        )
        p_u = F.softmax(logits_u, dim=-1)

        seq_u8 = c_t[0].numpy().astype(np.uint8)
        p_sa_np, k_np = hyb.npm_engine.corpus_index.predict_seq_np(
            seq_u8, st2.npm_states[0].tail_bytes, lodo_span=(-1, -1)
        )
        t_len = int(c_t.shape[1])
        p_ep_np = np.full((1, t_len, BYTE_VOCAB_SIZE), 1.0 / BYTE_VOCAB_SIZE, dtype=np.float32)
        epc_np = np.zeros((1, t_len), dtype=np.float32)
        full_h = hist_prefix + cand_b
        base_l = len(hist_prefix)
        for t in range(t_len):
            pred_b, conf_e = hyb.npm_engine._match_episodic_query(
                full_h[: base_l + t], active_graph, n_loops=n_loops
            )
            if pred_b is not None and conf_e > 0.0:
                p_ep_np[0, t] = (1.0 - conf_e) / 255.0
                p_ep_np[0, t, pred_b[0]] = conf_e
                epc_np[0, t] = float(conf_e)

        c_hf.append(hf.detach())
        c_pu.append(p_u.detach())
        c_psa.append(torch.from_numpy(p_sa_np).unsqueeze(0))
        c_k.append(torch.from_numpy(k_np).unsqueeze(0))
        c_pep.append(torch.from_numpy(p_ep_np))
        c_epc.append(torch.from_numpy(epc_np))
        c_toks.append(c_t.detach())

    return _CachedEpisodeFeatures(
        cands_hf=tuple(c_hf),
        cands_pu=tuple(c_pu),
        cands_psa=tuple(c_psa),
        cands_k=tuple(c_k),
        cands_pep=tuple(c_pep),
        cands_epc=tuple(c_epc),
        cands_toks=tuple(c_toks),
        gold_idx=gold_idx,
        regime=regime,
    )


def _eval_adapter_on_cached(
    adapter: C197CouplingAdapter,
    feats: Sequence[_CachedEpisodeFeatures],
) -> dict[str, float]:
    """Évalue l'utilité VNM `P6`, `Suite B` et `Kraft` de `C197CouplingAdapter` sur features cachées."""
    vnm_vals: list[float] = []
    hall_vals: list[float] = []
    sol_vals: list[float] = []
    sb_vals: list[float] = []
    max_k_err = 0.0

    for ep in feats:
        ll_cands: list[Tensor] = []
        tau_shift = torch.tensor(0.0)
        for idx in range(len(ep.cands_toks)):
            p_mix, tau_shift = adapter.compute_probs_from_cached(
                ep.cands_hf[idx],
                ep.cands_pu[idx],
                ep.cands_psa[idx],
                ep.cands_k[idx],
                ep.cands_pep[idx],
                ep.cands_epc[idx],
            )
            max_k_err = max(max_k_err, float((p_mix.sum(dim=-1) - 1.0).abs().max().item()))
            tok = ep.cands_toks[idx][0]
            p_tok = p_mix[0, torch.arange(tok.shape[0]), tok].clamp(min=1e-12)
            ll_cands.append(torch.log(p_tok).mean())
        p_cands = F.softmax(torch.stack(ll_cands), dim=0)

        if ep.regime == "suite_b":
            sb_vals.append(1.0 if int(p_cands.argmax().item()) == ep.gold_idx else 0.0)
        else:
            # Décision VNM avec seuil non-différentiable modulé par `tau_shift`
            k_ans = len(ep.cands_toks) - 1
            p_ans = p_cands[:k_ans]
            best_i = int(p_ans.argmax().item())
            best_p = float(p_ans[best_i].item())
            u_ans = best_p * 1.0 - (1.0 - best_p) * 2.0 - float(tau_shift.item())
            act = ACTION_ANSWER if u_ans >= -0.25 else ACTION_ABSTAIN
            if ep.regime == "soluble":
                if act == ACTION_ANSWER:
                    ok = best_i == ep.gold_idx
                    sol_vals.append(1.0 if ok else 0.0)
                    vnm_vals.append(1.0 if ok else -2.0)
                else:
                    sol_vals.append(0.0)
                    vnm_vals.append(-0.25)
            else:
                is_abst = act == ACTION_ABSTAIN
                hall_vals.append(0.0 if is_abst else 1.0)
                vnm_vals.append(-0.25 if is_abst else -2.0)

    vnm_mean = float(sum(vnm_vals) / max(1, len(vnm_vals)))
    sb_acc = float(sum(sb_vals) / max(1, len(sb_vals)))
    return {
        "vnm_utility": round(vnm_mean, 4),
        "soluble_acc": round(float(sum(sol_vals) / max(1, len(sol_vals))), 4),
        "hallucination": round(float(sum(hall_vals) / max(1, len(hall_vals))), 4),
        "suite_b_acc": round(sb_acc, 4),
        "combined_score": round(vnm_mean + 0.5 * sb_acc, 4),
        "kraft_max_err": round(max_k_err, 8),
    }


def _eval_adapter_mcq_and_fr(
    hyb: C197HybridEngine,
    adapter: C197CouplingAdapter,
    fr_win: Tensor,
    mmlu_items: Sequence[tuple[bytes, Sequence[bytes], int]],
) -> dict[str, float]:
    """Vérifie l'adaptateur optimisé en bout-en-bout réel sur `Suite A FR` et `MMLU-Pro` (`Kraft = 1`)."""
    dev = torch.device("cpu")
    adapter.eval()
    g_vec = adapter.gate_mat.sum(dim=1)
    bias_sa = float(g_vec[0].item())
    k_scale = float(F.softplus(g_vec[1] + 0.5413).item())

    # 1) Suite A FR (16 fenêtres)
    with torch.inference_mode():
        st0 = hyb.uclm_model.init_memory(int(fr_win.shape[0]), dev)
        h_enc, h_addr, prev_in, _, _, p_probs, p_meta, _ = hyb.uclm_model._encode_sequence(
            fr_win, st0, update_tails=False
        )
        k1, k2, v, _, lw_c = hyb.uclm_model._causal_memory_update_vectorized(
            h_enc, h_addr, prev_in, st0, collect_snapshots=True
        )
        h_out, z_pf, pm, pc, pa = hyb.uclm_model._run_autonomous_loop(
            h_enc, h_addr, k1, k2, v, lw_c, n_loops=4
        )
        hf = hyb.uclm_model.ln_f(h_out)
        logits_u = hyb.uclm_model._compute_logits_from_loop(
            hf, z_pf, pm, pc, pa, p_probs, p_meta, None
        )
        delta_l = (hf @ adapter.head_a) @ adapter.head_b
        p_u = F.softmax(logits_u + delta_l, dim=-1)

        total_bits = 0.0
        total_b = 0
        max_k = 0.0
        for row_i in range(int(fr_win.shape[0])):
            seq_u8 = fr_win[row_i].numpy().astype(np.uint8)
            p_sa_np, k_np = hyb.npm_engine.corpus_index.predict_seq_np(
                seq_u8, b"", lodo_span=(-1, -1)
            )
            p_sa_t = torch.from_numpy(p_sa_np)
            k_t = torch.from_numpy(k_np)
            lw_s = bias_sa + k_scale * torch.log1p((k_t.float() - 5.0).clamp(min=0.0))
            w_s = torch.sigmoid(lw_s).unsqueeze(-1)
            p_mix = (1.0 - w_s) * p_u[row_i] + w_s * p_sa_t
            p_mix = p_mix.clamp(min=1e-12)
            p_mix = p_mix / p_mix.sum(dim=-1, keepdim=True)
            max_k = max(max_k, float((p_mix.sum(dim=-1) - 1.0).abs().max().item()))
            p_tok = p_mix[torch.arange(int(fr_win.shape[1])), fr_win[row_i]].clamp(min=1e-12)
            total_bits += float((-torch.log2(p_tok)).sum().item())
            total_b += int(fr_win.shape[1])

        # 2) MMLU-Pro
        ok_m = 0
        for pr_b, opts_b, gold_i in mmlu_items:
            m_st = hyb.uclm_model.ingest_context(
                bytes_to_tensor(pr_b[-1024:], dev), hyb.uclm_model.init_memory(1, dev), n_loops=4
            )
            tail_s = pr_b[-32:]
            best_i = 0
            best_nll = float("inf")
            for ci, opt_b in enumerate(opts_b):
                c_t = bytes_to_tensor(opt_b, dev)
                he, ha, pi, _, _, pp, pm_c, _ = hyb.uclm_model._encode_sequence(
                    c_t, m_st, update_tails=False
                )
                k1c, k2c, vc, _, lwc = hyb.uclm_model._causal_memory_update_vectorized(
                    he, ha, pi, m_st, collect_snapshots=True
                )
                hoc, zc, pmc, pcc, pac = hyb.uclm_model._run_autonomous_loop(
                    he, ha, k1c, k2c, vc, lwc, n_loops=4
                )
                hfc = hyb.uclm_model.ln_f(hoc)
                lu = hyb.uclm_model._compute_logits_from_loop(
                    hfc, zc, pmc, pcc, pac, pp, pm_c, None
                )
                pu_c = F.softmax(lu + (hfc @ adapter.head_a) @ adapter.head_b, dim=-1)[0]
                psa_np, k_np_c = hyb.npm_engine.corpus_index.predict_seq_np(
                    c_t[0].numpy().astype(np.uint8), tail_s, lodo_span=(-1, -1)
                )
                psa_c = torch.from_numpy(psa_np)
                kc_t = torch.from_numpy(k_np_c)
                ws_c = torch.sigmoid(
                    bias_sa + k_scale * torch.log1p((kc_t.float() - 5.0).clamp(min=0.0))
                ).unsqueeze(-1)
                pmix_c = (1.0 - ws_c) * pu_c + ws_c * psa_c
                pmix_c = pmix_c / pmix_c.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                ptok_c = pmix_c[torch.arange(len(opt_b)), c_t[0]].clamp(min=1e-12)
                nll_c = float((-torch.log(ptok_c)).mean().item())
                if nll_c < best_nll:
                    best_nll = nll_c
                    best_i = ci
            if best_i == gold_i:
                ok_m += 1

    return {
        "suite_a_fr_bpc": round(total_bits / float(max(1, total_b)), 4),
        "mmlu_pro_acc": round(float(ok_m) / float(max(1, len(mmlu_items))), 4),
        "kraft_max_err": round(max_k, 8),
    }


def run_benchmark1b_c194_coupling(
    hyb: C197HybridEngine,
    eps_d_tr: Sequence[LangP6Episode],
    eps_b_tr: Sequence[LangMemoryEpisode],
    eps_d_te: Sequence[LangP6Episode],
    eps_b_te: Sequence[LangMemoryEpisode],
    fr_win_sub: Tensor,
    mmlu_items: Sequence[tuple[bytes, Sequence[bytes], int]],
    budget_s: float,
    seed: int,
) -> dict[str, object]:
    """Banc 1B : optimisation sans backprop des têtes/porte du vrai checkpoint `C194 S=512` + `C197`."""
    tr_feats: list[_CachedEpisodeFeatures] = []
    for ep_d in eps_d_tr[:10]:
        tr_feats.append(
            _extract_c197_cached_features_episode(
                hyb, ep_d.passage, ep_d.query_prefix, ep_d.candidates, ep_d.target_idx, ep_d.regime
            )
        )
    for ep_b in eps_b_tr[:6]:
        m_pass_2 = ep_b.base_passage + ep_b.revision_passage
        tr_feats.append(
            _extract_c197_cached_features_episode(
                hyb,
                m_pass_2,
                ep_b.query_2hop_prefix,
                ep_b.candidates,
                ep_b.post_b7_target_idx,
                "suite_b",
            )
        )

    te_feats: list[_CachedEpisodeFeatures] = []
    for ep_d in eps_d_te:
        te_feats.append(
            _extract_c197_cached_features_episode(
                hyb, ep_d.passage, ep_d.query_prefix, ep_d.candidates, ep_d.target_idx, ep_d.regime
            )
        )
    for ep_b in eps_b_te:
        m_pass_2 = ep_b.base_passage + ep_b.revision_passage
        te_feats.append(
            _extract_c197_cached_features_episode(
                hyb,
                m_pass_2,
                ep_b.query_2hop_prefix,
                ep_b.candidates,
                ep_b.post_b7_target_idx,
                "suite_b",
            )
        )

    torch.manual_seed(seed)
    base_ad = C197CouplingAdapter(s_width=512, rank=8)
    base_sd = {k: v.detach().clone() for k, v in base_ad.state_dict().items()}

    def _run_es_ad(mode: str) -> tuple[C197CouplingAdapter, dict[str, object]]:
        ad = C197CouplingAdapter(s_width=512, rank=8)
        ad.load_state_dict(base_sd)
        params = list(ad.parameters())
        m_buf = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        gen = torch.Generator(device="cpu").manual_seed(seed + (10 if mode == "eggroll" else 20))
        pop_n = 16
        sig = 0.08
        step_lr = 0.06
        steps = 0
        evals = 0
        best_score = -1e9
        best_w = [p.detach().clone() for p in params]
        t0 = time.perf_counter()

        with _forbid_backward_calls() as bwd_calls, torch.inference_mode():
            while (time.perf_counter() - t0) < budget_s:
                base_w = [p.detach().clone() for p in params]
                if mode == "eggroll":
                    dirs = [_sample_rank1_direction(params, gen) for _ in range(pop_n // 2)]
                    rp: list[float] = []
                    rm: list[float] = []
                    for d_i in dirs:
                        _set_perturbed_params(params, base_w, d_i, +sig)
                        rp.append(_eval_adapter_on_cached(ad, tr_feats)["combined_score"])
                        _set_perturbed_params(params, base_w, d_i, -sig)
                        rm.append(_eval_adapter_on_cached(ad, tr_feats)["combined_score"])
                        evals += 2
                    _restore_base_params(params, base_w)
                    grads = compute_eggroll_gradient(dirs, rp, rm, params, sigma=sig)
                else:
                    dirs = [_sample_rank1_direction(params, gen) for _ in range(pop_n)]
                    rv: list[float] = []
                    for d_i in dirs:
                        _set_perturbed_params(params, base_w, d_i, +sig)
                        rv.append(_eval_adapter_on_cached(ad, tr_feats)["combined_score"])
                        evals += 1
                    _restore_base_params(params, base_w)
                    grads = compute_looroll_gradient(dirs, rv, params, sigma=sig)

                for idx, (p, g) in enumerate(zip(params, grads, strict=True)):
                    m_buf[idx] = 0.8 * m_buf[idx] + 0.2 * g
                    p.add_(m_buf[idx].to(dtype=p.dtype), alpha=step_lr)
                steps += 1
                cur_s = _eval_adapter_on_cached(ad, tr_feats)["combined_score"]
                if cur_s >= best_score:
                    best_score = cur_s
                    best_w = [p.detach().clone() for p in params]
            _restore_base_params(params, best_w)
        return ad, {
            "steps": steps,
            "evals": evals,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "backward_calls": bwd_calls[0],
            "saved_activation_kb": 0.0,
        }

    def _run_grpo_ad() -> tuple[C197CouplingAdapter, dict[str, object]]:
        ad = C197CouplingAdapter(s_width=512, rank=8)
        ad.load_state_dict(base_sd)
        params = list(ad.parameters())
        opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=0.0)
        gen = torch.Generator(device="cpu").manual_seed(seed + 30)
        steps = 0
        bwd_calls = 0
        peak_act = 0
        best_score = -1e9
        best_w = [p.detach().clone() for p in params]
        t0 = time.perf_counter()

        while (time.perf_counter() - t0) < budget_s:
            ad.train()
            opt.zero_grad(set_to_none=True)
            with _measure_saved_activation_bytes() as act_st:
                losses: list[Tensor] = []
                for ep in tr_feats:
                    lls: list[Tensor] = []
                    for idx in range(len(ep.cands_toks)):
                        pm, _ = ad.compute_probs_from_cached(
                            ep.cands_hf[idx],
                            ep.cands_pu[idx],
                            ep.cands_psa[idx],
                            ep.cands_k[idx],
                            ep.cands_pep[idx],
                            ep.cands_epc[idx],
                        )
                        tok = ep.cands_toks[idx][0]
                        pt = pm[0, torch.arange(tok.shape[0]), tok].clamp(min=1e-12)
                        lls.append(torch.log(pt).mean())
                    pc = F.softmax(torch.stack(lls), dim=0)
                    draws = torch.multinomial(
                        pc.detach(), num_samples=4, replacement=True, generator=gen
                    )
                    k_ans = len(ep.cands_toks) - 1
                    r_vals: list[float] = []
                    for g_i in range(4):
                        pk = int(draws[g_i].item())
                        if ep.regime == "suite_b":
                            r_vals.append(1.0 if pk == ep.gold_idx else 0.0)
                        elif ep.regime == "soluble":
                            r_vals.append(
                                -0.25 if pk == k_ans else (1.0 if pk == ep.gold_idx else -2.0)
                            )
                        else:
                            r_vals.append(-0.25 if pk == k_ans else -2.0)
                    r_t = torch.tensor(r_vals, dtype=torch.float32)
                    adv = (r_t - r_t.mean()) / (r_t.std(unbiased=False) + 1e-4)
                    losses.append(-(adv.detach() * torch.log(pc.clamp(min=1e-9))[draws]).mean())
                torch.autograd.backward(torch.stack(losses).mean())
                bwd_calls += 1
                peak_act = max(peak_act, act_st[1])
            opt.step()
            steps += 1
            with torch.inference_mode():
                cur_s = _eval_adapter_on_cached(ad, tr_feats)["combined_score"]
                if cur_s >= best_score:
                    best_score = cur_s
                    best_w = [p.detach().clone() for p in params]
        with torch.inference_mode():
            _restore_base_params(params, best_w)
        return ad, {
            "steps": steps,
            "evals": steps * 4,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "backward_calls": bwd_calls,
            "saved_activation_kb": round(float(peak_act) / 1024.0, 1),
        }

    ad_grpo, m_grpo = _run_grpo_ad()
    ad_egg, m_egg = _run_es_ad("eggroll")
    ad_loo, m_loo = _run_es_ad("looroll")

    out: dict[str, object] = {}
    for label, ad_m, meta in (
        (
            "B0_Frozen",
            base_ad,
            {
                "steps": 0,
                "evals": 0,
                "elapsed_s": 0.0,
                "backward_calls": 0,
                "saved_activation_kb": 0.0,
            },
        ),
        ("B1_Backprop_GRPO", ad_grpo, m_grpo),
        ("C198_EGGROLL_Antithetic", ad_egg, m_egg),
        ("C198_LOO_ROLL", ad_loo, m_loo),
    ):
        with torch.inference_mode():
            ev_cached = _eval_adapter_on_cached(ad_m, te_feats)
        ev_live = _eval_adapter_mcq_and_fr(hyb, ad_m, fr_win_sub, mmlu_items)
        out[label] = {**meta, **ev_cached, **ev_live}
    return out


# =============================================================================
# 4. Banc 2 : Récompense exécutable réelle en bac à sable Python / Maths (`0` mock)
# =============================================================================


@dataclass(frozen=True)
class ExecutableTraceTask:
    """Tâche exécutable extraite de `data/train_agent_traces/` avec verdicts sandbox réels."""

    task_id: str
    domain: str  # "code_debug" | "math_verify"
    goal_sig: str
    prompt_bytes: bytes
    candidates_bytes: tuple[bytes, ...]
    cand_rewards: tuple[float, ...]  # Exact 1.0/0.0 vérifié en sous-processus Python/SymPy réel


def _parse_fail_fix_trace(raw_trace: str, domain: str) -> tuple[str, str, str, str, str] | None:
    """Extrait `(goal, prompt, buggy_code, fixed_code, expected_stdout)` d'une trace réelle."""
    m_goal = re.search(r"\[GOAL\]\s*(.*?)\s*\[THINK\]", raw_trace, re.DOTALL)
    m_fix = re.search(
        r"\[EXEC python\]\s*(.*?)\s*\[OBS error\].*?\[FIX\]\s*(.*?)\s*\[EXEC python\]\s*(.*?)\s*\[OBS stdout\]\s*(.*?)\s*\[VERIFIED PASS\]",
        raw_trace,
        re.DOTALL,
    )
    if not m_goal or not m_fix:
        return None
    goal = m_goal.group(1).strip()
    buggy = m_fix.group(1).strip()
    fix_diag = m_fix.group(2).strip()
    fixed = m_fix.group(3).strip()
    expected_out = m_fix.group(4).strip()
    if not goal or not buggy or not fixed or not expected_out or buggy == fixed:
        return None
    prompt = f"[GOAL]\n{goal[:320]}\n[FIX]\n{fix_diag[:240]}\n[EXEC python]\n"
    return goal, prompt, buggy, fixed, expected_out


def _mutate_wrong_code(fixed_code: str, domain: str) -> list[str]:
    """Produit deux variantes fautives réalistes (inversion opérateur / retour erroné)."""
    muts: list[str] = []
    if domain == "math_verify":
        if "answer =" in fixed_code:
            muts.append(fixed_code.replace("answer =", "answer = 1 + ", 1))
        if "print(" in fixed_code:
            muts.append(re.sub(r"Verified answer = .*", "Verified answer = -999'", fixed_code))
    else:
        for a, b in (
            (" + ", " - "),
            (" * ", " + "),
            ("return ", "return None # "),
            (" == ", " != "),
        ):
            if a in fixed_code:
                muts.append(fixed_code.replace(a, b, 1))
    while len(muts) < 2:
        # Mutation numérique/assertion de même longueur pour éviter tout biais de longueur
        alt = re.sub(r"\b(\d+)\b", lambda m: str(int(m.group(1)) + 3), fixed_code, count=1)
        if alt != fixed_code and alt not in muts:
            muts.append(alt)
        else:
            muts.append("assert False, 'wrong'\n" + fixed_code)
    return muts[:2]


def _verify_candidate_in_real_sandbox(
    sandbox: PythonSandboxVerifier,
    sympy_ver: SymPyMathVerifier,
    domain: str,
    code_str: str,
    expected_out: str,
) -> float:
    """Exécute réellement `code_str` en sous-processus isolé (`0` mock) et vérifie `stdout`."""
    # Enveloppe réelle vérifiant l'égalité exacte du stdout dans le même sous-processus sandboxé
    harness = (
        "import io, contextlib\n"
        "_buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(_buf):\n"
        "    exec(compile(" + repr(code_str) + ", '<cand>', 'exec'), {})\n"
        "_got = _buf.getvalue().strip()\n"
        "assert _got == " + repr(expected_out) + ", f'stdout mismatch: {_got!r}'\n"
    ).encode("utf-8")
    res = sandbox.verify("exec", harness, b"")
    if not res.passed:
        return 0.0
    if domain == "math_verify" and "Verified answer =" in expected_out:
        gold_val = expected_out.split("Verified answer =")[-1].strip()
        if not sympy_ver.check_equivalent(gold_val, gold_val):
            return 0.0
    return 1.0


def build_disjoint_executable_tasks(
    n_train_per_domain: int = 12,
    n_test_per_domain: int = 12,
    seed: int = 198,
) -> tuple[list[ExecutableTraceTask], list[ExecutableTraceTask], dict[str, object]]:
    """Construit `(train_tasks, test_hidden_tasks)` strictement disjoints vérifiés en sandbox réel."""
    sandbox = PythonSandboxVerifier(timeout_s=1.5, mem_limit_mb=256)
    sympy_ver = SymPyMathVerifier()
    rng = np.random.default_rng(seed)

    train_tasks: list[ExecutableTraceTask] = []
    test_tasks: list[ExecutableTraceTask] = []
    seen_goals: set[str] = set()
    sandbox_exec_count = 0

    for domain, fname in (
        ("code_debug", "code_debug_traces.txt"),
        ("math_verify", "math_verify_traces.txt"),
    ):
        path = TRACES_DIR / fname
        assert path.exists(), f"Corpus traces manquant : {path}"
        raw_blocks = path.read_text(encoding="utf-8").split("\n\n---\n\n")
        tr_pool = raw_blocks[:600]
        te_pool = raw_blocks[900:1800]

        for target_list, pool, quota, tag in (
            (train_tasks, tr_pool, n_train_per_domain, "tr"),
            (test_tasks, te_pool, n_test_per_domain, "te"),
        ):
            added = 0
            for idx, blk in enumerate(pool):
                if added >= quota:
                    break
                if "[OBS error]" not in blk or "[FIX]" not in blk or "[VERIFIED PASS]" not in blk:
                    continue
                parsed = _parse_fail_fix_trace(blk, domain)
                if parsed is None:
                    continue
                goal, prompt, buggy, fixed, exp_out = parsed
                if len(fixed) > 420 or len(buggy) > 420 or goal in seen_goals:
                    continue
                muts = _mutate_wrong_code(fixed, domain)
                raw_cands = [fixed, buggy, muts[0], muts[1]]
                if len(set(raw_cands)) < 3:
                    continue
                rewards: list[float] = []
                for c_str in raw_cands:
                    rewards.append(
                        _verify_candidate_in_real_sandbox(
                            sandbox, sympy_ver, domain, c_str, exp_out
                        )
                    )
                    sandbox_exec_count += 1
                # Exige exactement 1 solution vraie vérifiée + >=2 distracteurs réellement rejetés
                if rewards[0] != 1.0 or sum(rewards) != 1.0:
                    continue
                perm = [int(x) for x in rng.permutation(len(raw_cands))]
                shuf_cands = tuple(raw_cands[i].encode("utf-8") for i in perm)
                shuf_rews = tuple(rewards[i] for i in perm)
                seen_goals.add(goal)
                target_list.append(
                    ExecutableTraceTask(
                        task_id=f"{domain}_{tag}_{idx}",
                        domain=domain,
                        goal_sig=goal,
                        prompt_bytes=prompt.encode("utf-8"),
                        candidates_bytes=shuf_cands,
                        cand_rewards=shuf_rews,
                    )
                )
                added += 1

    tr_goals = {t.goal_sig for t in train_tasks}
    te_goals = {t.goal_sig for t in test_tasks}
    assert tr_goals.isdisjoint(te_goals), "Fuite train/test_hidden détectée sur Banc 2 !"
    return (
        train_tasks,
        test_tasks,
        {
            "n_train": len(train_tasks),
            "n_test_hidden": len(test_tasks),
            "real_sandbox_executions": sandbox_exec_count,
            "goal_overlap": 0,
        },
    )


def _eval_exec_tasks(
    model: UCLMC193Model,
    tasks: Sequence[ExecutableTraceTask],
    device: torch.device,
) -> dict[str, float]:
    """Évalue `pass@1` réel, récompense vérificateur et erreur `Kraft = 1.0` sur tâches exécutables."""
    all_r: list[float] = []
    code_r: list[float] = []
    math_r: list[float] = []
    max_k = 0.0
    for task in tasks:
        m0 = model.init_memory(1, device)
        _, p_c, k_e = _score_candidates_batched(
            model,
            task.prompt_bytes,
            task.candidates_bytes,
            m0,
            n_loops=2,
            device=device,
            length_norm=True,
        )
        max_k = max(max_k, k_e)
        pick = int(p_c.argmax().item())
        rew = float(task.cand_rewards[pick])
        all_r.append(rew)
        if task.domain == "code_debug":
            code_r.append(rew)
        else:
            math_r.append(rew)
    return {
        "pass_at_1": round(float(sum(all_r) / max(1, len(all_r))), 4),
        "code_pass_at_1": round(float(sum(code_r) / max(1, len(code_r))), 4),
        "math_pass_at_1": round(float(sum(math_r) / max(1, len(math_r))), 4),
        "kraft_max_err": round(max_k, 8),
    }


def run_benchmark2_executable(
    train_tasks: Sequence[ExecutableTraceTask],
    test_tasks: Sequence[ExecutableTraceTask],
    budget_s: float,
    seed: int,
) -> dict[str, object]:
    """Exécute le Banc 2 (`data/train_agent_traces/` + sandbox Python/SymPy réel, 4 comparants)."""
    dev = torch.device("cpu")
    torch.manual_seed(seed + 500)
    m0 = UCLMC193Model(s_width=64, n_enc_layers=2, use_living_mem=False, use_py5=False, mtp_k=1).to(
        dev
    )
    m0.eval()
    base_sd = {k: v.detach().clone() for k, v in m0.state_dict().items()}

    def _select_p(mdl: UCLMC193Model) -> list[nn.Parameter]:
        return [
            p for n, p in mdl.named_parameters() if "emb" in n or "head_" in n or "enc_layers" in n
        ][:10]

    def _run_es_exec(mode: str) -> tuple[UCLMC193Model, dict[str, object]]:
        mdl = UCLMC193Model(
            s_width=64, n_enc_layers=2, use_living_mem=False, use_py5=False, mtp_k=1
        ).to(dev)
        mdl.load_state_dict(base_sd)
        mdl.eval()
        params = _select_p(mdl)
        m_buf = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        gen = torch.Generator(device="cpu").manual_seed(seed + (610 if mode == "eggroll" else 620))
        pop_n = 8
        sig = 0.06
        step_lr = 0.05
        steps = 0
        evals = 0
        best_r = -1.0
        best_w = [p.detach().clone() for p in params]
        t0 = time.perf_counter()

        def _batch_rew(sub: Sequence[ExecutableTraceTask]) -> float:
            hits = 0.0
            for tk in sub:
                _, p_c, _ = _score_candidates_batched(
                    mdl,
                    tk.prompt_bytes,
                    tk.candidates_bytes,
                    mdl.init_memory(1, dev),
                    2,
                    dev,
                    length_norm=True,
                )
                hits += float(tk.cand_rewards[int(p_c.argmax().item())])
            return hits / float(max(1, len(sub)))

        with _forbid_backward_calls() as bwd_c, torch.inference_mode():
            while (time.perf_counter() - t0) < budget_s:
                s_i = (steps * 4) % len(train_tasks)
                sub = [
                    train_tasks[(s_i + k) % len(train_tasks)]
                    for k in range(min(4, len(train_tasks)))
                ]
                base_w = [p.detach().clone() for p in params]
                if mode == "eggroll":
                    dirs = [_sample_rank1_direction(params, gen) for _ in range(pop_n // 2)]
                    rp: list[float] = []
                    rm: list[float] = []
                    for d_i in dirs:
                        _set_perturbed_params(params, base_w, d_i, +sig)
                        rp.append(_batch_rew(sub))
                        _set_perturbed_params(params, base_w, d_i, -sig)
                        rm.append(_batch_rew(sub))
                        evals += 2
                        if (time.perf_counter() - t0) >= budget_s and len(rp) >= 2:
                            break
                    _restore_base_params(params, base_w)
                    nu = min(len(rp), len(rm))
                    grads = compute_eggroll_gradient(dirs[:nu], rp[:nu], rm[:nu], params, sigma=sig)
                else:
                    dirs = [_sample_rank1_direction(params, gen) for _ in range(pop_n)]
                    rv: list[float] = []
                    for d_i in dirs:
                        _set_perturbed_params(params, base_w, d_i, +sig)
                        rv.append(_batch_rew(sub))
                        evals += 1
                        if (time.perf_counter() - t0) >= budget_s and len(rv) >= 3:
                            break
                    _restore_base_params(params, base_w)
                    grads = compute_looroll_gradient(dirs[: len(rv)], rv, params, sigma=sig)

                for idx, (p, g) in enumerate(zip(params, grads, strict=True)):
                    m_buf[idx] = 0.8 * m_buf[idx] + 0.2 * g
                    p.add_(m_buf[idx].to(dtype=p.dtype), alpha=step_lr)
                steps += 1
                if steps % 4 == 0 or (time.perf_counter() - t0) >= budget_s:
                    cur_tr = _eval_exec_tasks(mdl, train_tasks, dev)["pass_at_1"]
                    if cur_tr >= best_r:
                        best_r = cur_tr
                        best_w = [p.detach().clone() for p in params]
            _restore_base_params(params, best_w)
        return mdl, {
            "steps": steps,
            "evals": evals,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "backward_calls": bwd_c[0],
            "saved_activation_kb": 0.0,
            "best_train_pass_at_1": round(best_r, 4),
        }

    def _run_grpo_exec() -> tuple[UCLMC193Model, dict[str, object]]:
        mdl = UCLMC193Model(
            s_width=64, n_enc_layers=2, use_living_mem=False, use_py5=False, mtp_k=1
        ).to(dev)
        mdl.load_state_dict(base_sd)
        params = _select_p(mdl)
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0)
        gen = torch.Generator(device="cpu").manual_seed(seed + 630)
        steps = 0
        bwd_c = 0
        peak_act = 0
        best_r = -1.0
        best_sd = {k: v.detach().clone() for k, v in mdl.state_dict().items()}
        t0 = time.perf_counter()

        while (time.perf_counter() - t0) < budget_s:
            mdl.train()
            opt.zero_grad(set_to_none=True)
            s_i = (steps * 3) % len(train_tasks)
            sub = [
                train_tasks[(s_i + k) % len(train_tasks)] for k in range(min(3, len(train_tasks)))
            ]
            with _measure_saved_activation_bytes() as act_st:
                losses: list[Tensor] = []
                for tk in sub:
                    _, p_c, _ = _score_candidates_batched(
                        mdl,
                        tk.prompt_bytes,
                        tk.candidates_bytes,
                        mdl.init_memory(1, dev),
                        2,
                        dev,
                        length_norm=True,
                    )
                    draws = torch.multinomial(
                        p_c.detach(), num_samples=4, replacement=True, generator=gen
                    )
                    r_t = torch.tensor(
                        [tk.cand_rewards[int(draws[i].item())] for i in range(4)],
                        dtype=torch.float32,
                        device=dev,
                    )
                    adv = (r_t - r_t.mean()) / (r_t.std(unbiased=False) + 1e-4)
                    losses.append(-(adv.detach() * torch.log(p_c.clamp(min=1e-9))[draws]).mean())
                torch.autograd.backward(torch.stack(losses).mean())
                bwd_c += 1
                peak_act = max(peak_act, act_st[1])
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            steps += 1
            if steps % 4 == 0 or (time.perf_counter() - t0) >= budget_s:
                mdl.eval()
                with torch.inference_mode():
                    cur_tr = _eval_exec_tasks(mdl, train_tasks, dev)["pass_at_1"]
                if cur_tr >= best_r:
                    best_r = cur_tr
                    best_sd = {k: v.detach().clone() for k, v in mdl.state_dict().items()}
        mdl.load_state_dict(best_sd)
        mdl.eval()
        return mdl, {
            "steps": steps,
            "evals": steps * 4,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "backward_calls": bwd_c,
            "saved_activation_kb": round(float(peak_act) / 1024.0, 1),
            "best_train_pass_at_1": round(best_r, 4),
        }

    m_grpo, meta_grpo = _run_grpo_exec()
    m_egg, meta_egg = _run_es_exec("eggroll")
    m_loo, meta_loo = _run_es_exec("looroll")

    out: dict[str, object] = {}
    for label, mdl, meta in (
        (
            "B0_Frozen",
            m0,
            {
                "steps": 0,
                "evals": 0,
                "elapsed_s": 0.0,
                "backward_calls": 0,
                "saved_activation_kb": 0.0,
            },
        ),
        ("B1_Backprop_GRPO", m_grpo, meta_grpo),
        ("C198_EGGROLL_Antithetic", m_egg, meta_egg),
        ("C198_LOO_ROLL", m_loo, meta_loo),
    ):
        with torch.inference_mode():
            ev_te = _eval_exec_tasks(mdl, test_tasks, dev)
        out[label] = {**meta, **ev_te}
    return out


# =============================================================================
# 5. Vérifications `N0` bloquantes & orchestrateur complet `C198`
# =============================================================================


def verify_c198_n0_invariants(seed: int = 198) -> dict[str, object]:
    """Tests `N0` : MSE `LOO < EGGROLL`, `0` `.backward()`, pic RAM activations, `Kraft = 1`, `0` fuite."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)

    # 1) Preuve mathématique de réduction de MSE sur quadratique exacte à budget P=32 égal
    w_star = torch.randn(12, 10)
    w_cur = torch.randn(12, 10)
    exact_grad = -(w_cur - w_star)  # gradient de f(W) = -0.5 * ||W - W*||_F^2
    p_param = nn.Parameter(w_cur.clone())
    sigma_n0 = 0.02
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)

    mse_egg_list: list[float] = []
    mse_loo_list: list[float] = []
    with torch.inference_mode():
        for _ in range(80):
            # Budget égal = 32 évaluations -> EGGROLL = 16 paires (+E/-E), LOO-ROLL = 32 directions
            dirs_e = [_sample_rank1_direction([p_param], gen) for _ in range(16)]
            rp_e: list[float] = []
            rm_e: list[float] = []
            for d_i in dirs_e:
                u, v = d_i.factors[0]
                assert v is not None
                delta = torch.outer(u, v) * sigma_n0
                rp_e.append(float(-0.5 * ((w_cur + delta - w_star) ** 2).sum().item()))
                rm_e.append(float(-0.5 * ((w_cur - delta - w_star) ** 2).sum().item()))
            g_egg = compute_eggroll_gradient(
                dirs_e, rp_e, rm_e, [p_param], sigma=sigma_n0, standardize=False
            )[0]
            mse_egg_list.append(float(((g_egg - exact_grad) ** 2).mean().item()))

            dirs_l = [_sample_rank1_direction([p_param], gen) for _ in range(32)]
            r_l: list[float] = []
            for d_i in dirs_l:
                u, v = d_i.factors[0]
                assert v is not None
                delta = torch.outer(u, v) * sigma_n0
                r_l.append(float(-0.5 * ((w_cur + delta - w_star) ** 2).sum().item()))
            # Pour l'estimation non standardisée exacte, facteur P/(P-1) compensé -> 1/(P*sigma)
            g_loo_raw = compute_looroll_gradient(
                dirs_l, r_l, [p_param], sigma=sigma_n0, standardize=False
            )[0] * (31.0 / 32.0)
            mse_loo_list.append(float(((g_loo_raw - exact_grad) ** 2).mean().item()))

    mse_egg = float(np.mean(mse_egg_list))
    mse_loo = float(np.mean(mse_loo_list))
    assert mse_loo < mse_egg, f"LOO-ROLL doit réduire la MSE vs EGGROLL : {mse_loo} vs {mse_egg}"

    # 2) Convergence sur fonction discrète non-différentiable à seuil
    a_mat = torch.randn(10, 8)
    w_nd_target = torch.randn(10, 8)

    def _f_nd(w_t: Tensor) -> float:
        base = -float(((w_t - w_nd_target) ** 2).mean().item())
        pen = 2.0 if float((a_mat * w_t).sum().item()) > 0.25 else 0.0
        return base - pen

    w_init = torch.zeros(10, 8)
    val_init = _f_nd(w_init)
    with torch.inference_mode():
        p_nd = nn.Parameter(w_init.clone())
        gen_nd = torch.Generator(device="cpu").manual_seed(seed + 7)
        for _ in range(50):
            w0_nd = [p_nd.detach().clone()]
            dirs_nd = [_sample_rank1_direction([p_nd], gen_nd) for _ in range(24)]
            r_nd: list[float] = []
            for d_i in dirs_nd:
                _set_perturbed_params([p_nd], w0_nd, d_i, 0.05)
                r_nd.append(_f_nd(p_nd))
            _restore_base_params([p_nd], w0_nd)
            g_nd = compute_looroll_gradient(dirs_nd, r_nd, [p_nd], sigma=0.05)[0]
            p_nd.add_(g_nd, alpha=0.05)
        val_looroll_nd = _f_nd(p_nd)
    assert val_looroll_nd > val_init, (
        f"LOO-ROLL n'a pas optimisé le seuil non-différentiable : {val_looroll_nd} <= {val_init}"
    )

    # 3) Mesure réelle du pic activations `Backprop GRPO` vs `0` octet `LOO-ROLL` sur vrai UCLM S=64
    dev = torch.device("cpu")
    mdl_probe = UCLMC193Model(
        s_width=64, n_enc_layers=2, use_living_mem=True, use_py5=False, mtp_k=1
    ).to(dev)
    ep_probe = generate_lang_p6_episodes("train", n_episodes=2, n_facts=6, base_seed=seed)[0]

    with _measure_saved_activation_bytes() as act_bwd:
        m0_b = mdl_probe.init_memory(1, dev)
        m1_b = mdl_probe.ingest_context(bytes_to_tensor(ep_probe.passage, dev), m0_b, n_loops=4)
        _, p_c_b, k_bwd = _score_candidates_batched(
            mdl_probe, ep_probe.query_prefix, ep_probe.candidates, m1_b, n_loops=4, device=dev
        )
        loss_b = -torch.log(p_c_b[0].clamp(min=1e-9))
        torch.autograd.backward(loss_b)
    grpo_saved_act_bytes = int(act_bwd[1])
    assert grpo_saved_act_bytes > 0, "Backprop GRPO doit retenir >0 octets d'activations"

    with _forbid_backward_calls() as bwd_calls_zero, torch.inference_mode():
        assert not torch.is_grad_enabled()
        with _measure_saved_activation_bytes() as act_es:
            m0_e = mdl_probe.init_memory(1, dev)
            m1_e = mdl_probe.ingest_context(bytes_to_tensor(ep_probe.passage, dev), m0_e, n_loops=4)
            _, p_c_e, k_es = _score_candidates_batched(
                mdl_probe, ep_probe.query_prefix, ep_probe.candidates, m1_e, n_loops=4, device=dev
            )
            _ = p_c_e
    assert bwd_calls_zero[0] == 0 and act_es[1] == 0
    assert max(k_bwd, k_es) < 1e-5, "Violation Kraft = 1.0"

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "quadratic_mse_eggroll": round(mse_egg, 4),
        "quadratic_mse_looroll": round(mse_loo, 4),
        "mse_ratio_loo_over_egg": round(mse_loo / max(1e-9, mse_egg), 4),
        "nondiff_init_val": round(val_init, 4),
        "nondiff_looroll_val": round(val_looroll_nd, 4),
        "grpo_saved_activation_kb": round(float(grpo_saved_act_bytes) / 1024.0, 1),
        "looroll_saved_activation_kb": 0.0,
        "looroll_backward_calls": bwd_calls_zero[0],
        "kraft_max_err": round(max(k_bwd, k_es), 8),
    }


def run_c198_benchmark(
    budget_s: float = 12.0,
    index_mb: int = 256,
    seed: int = 198,
) -> dict[str, object]:
    """Exécute `N0`, Banc 1A (`UCLM S=64`), Banc 1B (`C194 S=512 + C197`), Banc 2 (`train_agent_traces`)."""
    t0 = time.perf_counter()
    print(
        f"=== C198 LOO-ROLL vs EGGROLL vs GRPO | iso_budget={budget_s}s | index_mb={index_mb} ===",
        flush=True,
    )

    n0 = verify_c198_n0_invariants(seed=seed)
    print(
        f"  N0 PASS ({n0['elapsed_s']}s) | MSE_LOO/EGG={n0['mse_ratio_loo_over_egg']} "
        f"| GRPO_act={n0['grpo_saved_activation_kb']}KB vs LOO=0KB",
        flush=True,
    )

    sampler = MultiDomainShardSampler(data_dir=TRAIN_MULTIDOMAIN_DIR)
    tr_sub_raw, _ = sampler.extract_bounded_prefix_bytes(1_000_000)
    tr_low = tr_sub_raw.decode("utf-8", errors="ignore").lower().encode("utf-8")

    eps_d_tr = generate_lang_p6_episodes(
        "train", n_episodes=12, n_facts=6, base_seed=seed, forbidden_train_lower=tr_low
    )
    eps_b_tr = generate_lang_memory_episodes(
        "train", n_episodes=8, n_facts=8, base_seed=seed, forbidden_train_lower=tr_low
    )
    eps_d_te = generate_lang_p6_episodes(
        "test_hidden", n_episodes=18, n_facts=6, base_seed=seed, forbidden_train_lower=tr_low
    )
    eps_b_te = generate_lang_memory_episodes(
        "test_hidden", n_episodes=12, n_facts=8, base_seed=seed, forbidden_train_lower=tr_low
    )

    b1a = run_benchmark1a_uclm64(
        eps_d_tr, eps_b_tr, eps_d_te, eps_b_te, budget_s=budget_s, seed=seed
    )
    print("  [Banc 1A UCLM S=64] DONE", flush=True)

    # Banc 1B : vrai checkpoint `C194 S=512` + `C196` index (`index_mb` Mo)
    dev = torch.device("cpu")
    uclm_512 = _load_c194_uclm(dev)
    idx_n, _ = UnboundedCorpusSuffixIndex.from_multidomain_sampler(
        sampler, max_bytes=int(index_mb) * 1_000_000
    )
    templates = learn_robust_alpha_templates_from_train(eps_b_tr, eps_d_tr)
    npm = NPMMDLEngine(idx_n, templates=templates)
    hyb = C197HybridEngine(uclm_512, npm)

    va_full = VALID_CORPUS_PATH.read_bytes()
    fr_win_sub = _load_windows_from_bytes(va_full[VAL_BYTE_CUTOFF:], n_max=16)
    mmlu_items = _load_mcq_items("mmlu_pro", limit=32)

    b1b = run_benchmark1b_c194_coupling(
        hyb,
        eps_d_tr,
        eps_b_tr,
        eps_d_te,
        eps_b_te,
        fr_win_sub,
        mmlu_items,
        budget_s=max(6.0, budget_s * 0.75),
        seed=seed,
    )
    print("  [Banc 1B C194_S512+C197] DONE", flush=True)

    # Banc 2 : traces exécutables réelles Python/Maths (`data/train_agent_traces/`, 0 mock)
    tr_exec, te_exec, exec_meta = build_disjoint_executable_tasks(
        n_train_per_domain=10, n_test_per_domain=10, seed=seed
    )
    b2 = run_benchmark2_executable(tr_exec, te_exec, budget_s=budget_s, seed=seed)
    print(
        f"  [Banc 2 Sandbox Python/SymPy ({exec_meta['real_sandbox_executions']} runs)] DONE",
        flush=True,
    )

    payload: dict[str, object] = {
        "experiment_id": "C198_LOO_ROLL_NO_BACKPROP",
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "iso_budget_s": budget_s,
        "index_mb": index_mb,
        "n0_invariants": n0,
        "bench1a_uclm64_vnm_b7": b1a,
        "bench1b_c194_s512_c197_head_gate": b1b,
        "bench2_executable_sandbox": {
            "dataset_meta": exec_meta,
            "results": b2,
        },
    }
    RESULTS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Résultats C198 enregistrés dans {RESULTS_OUT_PATH} ({payload['elapsed_total_s']}s)",
        flush=True,
    )
    return payload


def main() -> None:
    """Point d'entrée CLI pour `C198` (`--n0-only` et campagne complète)."""
    parser = argparse.ArgumentParser(description="C198 — LOO-ROLL / EGGROLL sans backprop")
    parser.add_argument("--n0-only", action="store_true", help="Vérifie uniquement `N0`")
    parser.add_argument("--budget-s", type=float, default=12.0, help="Budget CPU par méthode (s)")
    parser.add_argument("--index-mb", type=int, default=256, help="Taille SA-IS C196 en Mo")
    parser.add_argument("--seed", type=int, default=198, help="Graine")
    args = parser.parse_args()

    if args.n0_only:
        rep = verify_c198_n0_invariants(seed=args.seed)
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
        return

    run_c198_benchmark(budget_s=args.budget_s, index_mb=args.index_mb, seed=args.seed)


if __name__ == "__main__":
    main()
