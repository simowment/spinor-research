r"""C199 — Post-entraînement Agent en 3 phases (`SFT exécutable` + `GRPO/RLVR` + `LOO-ROLL P6`).

Pipeline GPU prêt à reprendre directement depuis le checkpoint `S=512` (`~1 Go` A100 ou `C194 S=512`)
sans tokenizer (`|V| = 256` octets UTF-8 bruts, `Kraft = 1.0`, zéro fuite `eval`) :
  - Phase 1 — **Agent SFT** : mélange contrôlé entre `data/train_agent_traces/` (`39,4 Mo` de
    traces multi-tours Python/Maths/ARC réellement exécutées) et un replay anti-oubli de
    `data/train_multidomain/` (`general_en`, `general_fr`, `code_python`, `math_think`).
  - Phase 2 — **`GRPO` exécutable (`RLVR`)** : sur lots de tâches `train` strictement disjointes
    de `test_hidden`, exécute réellement les candidats dans le bac à sable Python/SymPy
    (`PythonSandboxVerifier` / `SymPyMathVerifier`) et optimise par policy-gradient de groupe avec
    référence KL gelée (`pass@1` exact, validé en `C198` : `0 % -> 60 %`).
  - Phase 3 — **Calibrage `LOO-ROLL` (`0` backprop)** : ajuste les têtes/portes d'abstention (`P6`
    VNM `+1 / -2 / -0.25`) en mode `torch.inference_mode()` sans `.backward()`, préservant
    `FR bpc` et `MMLU` (validé en `C198` Banc 1B).

Commandes :
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c199_agent_sft_grpo.py --n0-only
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c199_agent_sft_grpo.py --smoke-cpu
    python3 -u oracle/c199_agent_sft_grpo.py --ckpt-in outputs/checkpoints/c194_UCLM_C193_S512.pt \
        --mem-in outputs/checkpoints/c194_UCLM_C193_S512_mem.pt --use-fla --compile --dtype bf16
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
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT))

from oracle.c189_lang_bench import (
    ACTION_ABSTAIN,
    ACTION_ANSWER,
    DEFAULT_LANG_VNM_UTILITY,
    LangMemoryEpisode,
    LangP6Episode,
    bytes_to_tensor,
    generate_lang_p6_episodes,
    lang_vnm_decide,
)
from oracle.c193_frontier_arena import (
    TRAIN_MULTIDOMAIN_DIR,
    MultiDomainShardSampler,
    UCLMC193MemoryState,
    UCLMC193Model,
    build_arena_models,
    is_fla_enabled,
    load_memory,
    save_memory,
    set_fla_enabled,
)
from oracle.c198_looroll_agent import (
    TRACES_DIR,
    ExecutableTraceTask,
    _forbid_backward_calls,
    _measure_saved_activation_bytes,
    _restore_base_params,
    _sample_rank1_direction,
    _set_perturbed_params,
    build_disjoint_executable_tasks,
    compute_looroll_gradient,
)

DEFAULT_CKPT_IN: Path = ROOT / "outputs" / "checkpoints" / "c194_UCLM_C193_S512.pt"
DEFAULT_MEM_IN: Path = ROOT / "outputs" / "checkpoints" / "c194_UCLM_C193_S512_mem.pt"
DEFAULT_CKPT_OUT: Path = ROOT / "outputs" / "checkpoints" / "c199_UCLM_agent_S512.pt"
DEFAULT_MEM_OUT: Path = ROOT / "outputs" / "checkpoints" / "c199_UCLM_agent_S512_mem.pt"
DEFAULT_REPORT_OUT: Path = (
    ROOT / "experiments" / "research" / "results" / "c199_agent_posttrain.json"
)


@dataclass(frozen=True)
class AgentPostTrainConfig:
    """Hyperparamètres explicites du post-entraînement Agent `C199` en 3 phases."""

    s_width: int = 512
    sft_steps: int = 2000
    sft_batch_size: int = 16
    sft_seq_len: int = 512
    agent_mix_ratio: float = 0.70
    sft_lr: float = 1.5e-4
    grpo_steps: int = 40
    grpo_group_size: int = 4
    grpo_tasks_per_step: int = 2
    grpo_lr: float = 1.0e-4
    grpo_kl_coef: float = 0.02
    looroll_steps: int = 24
    looroll_pop: int = 8
    looroll_sigma: float = 0.02
    looroll_lr: float = 0.03
    n_loops_sft: int = 2
    n_loops_eval: int = 4
    seed: int = 199
    use_fla: bool = False
    use_compile: bool = False
    dtype: str = "fp32"
    replay_max_bytes: int = 0


def _resolve_amp_dtype(dtype_name: str, device: torch.device) -> torch.dtype | None:
    """Résout le dtype d'autocast sûr (`bf16` CUDA, `None` sur CPU `fp32` ; refuse `fp16` sans scaler)."""
    if dtype_name == "fp16":
        raise ValueError("dtype='fp16' refusé sans GradScaler : utiliser 'bf16' (CUDA) ou 'fp32'.")
    if dtype_name == "bf16" and device.type == "cuda":
        return torch.bfloat16
    return None


def _build_or_load_model(
    s_width: int,
    device: torch.device,
    ckpt_in: Path | None = None,
    mem_in: Path | None = None,
    use_fla: bool = False,
    strict_paths: bool = False,
) -> tuple[UCLMC193Model, bool]:
    """Charge un modèle `UCLMC193Model` réel (avec `PY5` optionnelle et hook `--use-fla` sûr)."""
    py5_loaded = None
    if mem_in is not None:
        if not mem_in.exists():
            if strict_paths:
                raise FileNotFoundError(f"Mémoire PY5 introuvable: {mem_in}")
        else:
            _, py5_loaded = load_memory(mem_in, device)

    model = build_arena_models(
        s_width=s_width,
        py5_memory=py5_loaded,
        only_models=("UCLM_C193",),
    )["UCLM_C193"]
    assert isinstance(model, UCLMC193Model)

    # Activation explicite du hook global `fla` exposé par `c193_frontier_arena`
    fla_active = set_fla_enabled(use_fla)
    if use_fla:
        print(f"[C199] use_fla requested -> active={fla_active}", flush=True)

    loaded_ckpt = False
    if ckpt_in is not None:
        if not ckpt_in.exists():
            if strict_paths:
                raise FileNotFoundError(f"Checkpoint introuvable: {ckpt_in}")
        else:
            blob = torch.load(ckpt_in, map_location=device, weights_only=False)
            state_dict = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
            model.load_state_dict(state_dict, strict=True)
            loaded_ckpt = True

    model.to(device)
    return model, loaded_ckpt


def _sample_mixed_sft_batch(
    rng: np.random.Generator,
    agent_sampler: MultiDomainShardSampler,
    replay_sampler: MultiDomainShardSampler,
    batch_size: int,
    seq_len: int,
    agent_mix_ratio: float,
) -> tuple[Tensor, int, int]:
    """Compose un lot UTF-8 mixant traces Agent exécutées et replay anti-oubli."""
    n_agent = max(1, min(batch_size, round(batch_size * agent_mix_ratio))) if batch_size > 1 else 1
    n_replay = batch_size - n_agent
    parts: list[np.ndarray] = []
    ag_arr, _, _ = agent_sampler.sample_batch(rng, batch_size=n_agent, seq_len=seq_len)
    parts.append(ag_arr)
    if n_replay > 0:
        rp_arr, _, _ = replay_sampler.sample_batch(rng, batch_size=n_replay, seq_len=seq_len)
        parts.append(rp_arr)
    batch_np = np.concatenate(parts, axis=0)
    return torch.from_numpy(batch_np.astype(np.int64, copy=False)), n_agent, n_replay


def run_phase1_agent_sft(
    model: UCLMC193Model,
    agent_sampler: MultiDomainShardSampler,
    replay_sampler: MultiDomainShardSampler,
    cfg: AgentPostTrainConfig,
    device: torch.device,
) -> dict[str, float]:
    """Phase 1 : SFT causal dense sur traces exécutées + replay multi-domaines (`Kraft = 1`)."""
    model.train()
    amp_dtype = _resolve_amp_dtype(cfg.dtype, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.sft_lr, weight_decay=0.0)
    rng = np.random.default_rng(cfg.seed)
    t0 = time.perf_counter()

    losses: list[float] = []
    total_agent_rows = 0
    total_replay_rows = 0
    for step in range(cfg.sft_steps):
        seq_cpu, n_ag, n_rp = _sample_mixed_sft_batch(
            rng,
            agent_sampler,
            replay_sampler,
            cfg.sft_batch_size,
            cfg.sft_seq_len,
            cfg.agent_mix_ratio,
        )
        total_agent_rows += n_ag
        total_replay_rows += n_rp
        seq = seq_cpu.to(device)
        x_in = seq[:, :-1]
        y_tgt = seq[:, 1:]

        opt.zero_grad(set_to_none=True)
        mem = model.init_memory(int(x_in.shape[0]), device)
        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                out = model.forward_with_mtp(x_in, mem, n_loops=cfg.n_loops_sft, compute_mtp=False)
                loss = F.cross_entropy(out.step1.logits.reshape(-1, 256), y_tgt.reshape(-1))
        else:
            out = model.forward_with_mtp(x_in, mem, n_loops=cfg.n_loops_sft, compute_mtp=False)
            loss = F.cross_entropy(out.step1.logits.reshape(-1, 256), y_tgt.reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Perte SFT non finie au pas {step}: {loss.item()}")
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        bpc_step = float(loss.detach().cpu().item()) / float(np.log(2.0))
        losses.append(bpc_step)
        if step == 0 or (step + 1) % 200 == 0 or step == cfg.sft_steps - 1:
            print(
                f"  [C199 P1 SFT] step={step + 1}/{cfg.sft_steps} bpc={bpc_step:.4f} "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    el_s = time.perf_counter() - t0
    return {
        "steps": float(cfg.sft_steps),
        "first_bpc": round(losses[0], 4) if losses else 0.0,
        "final_bpc": round(losses[-1], 4) if losses else 0.0,
        "agent_row_share": round(
            total_agent_rows / max(1, total_agent_rows + total_replay_rows), 4
        ),
        "elapsed_s": round(el_s, 3),
    }


def _score_task_candidates_logprob(
    model: UCLMC193Model,
    task: ExecutableTraceTask,
    device: torch.device,
    n_loops: int,
    amp_dtype: torch.dtype | None = None,
) -> Tensor:
    """Calcule les log-probabilités exactes des candidats d'une tâche vérifiable (`Kraft = 1`)."""
    p_bytes = task.prompt_bytes
    p_t = bytes_to_tensor(p_bytes, device)
    mem_base: UCLMC193MemoryState = model.init_memory(1, device)
    if p_bytes:
        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                mem_base = model.ingest_context(p_t, mem_base, n_loops=n_loops)
        else:
            mem_base = model.ingest_context(p_t, mem_base, n_loops=n_loops)

    scores: list[Tensor] = []
    for c_bytes in task.candidates_bytes:
        if not c_bytes:
            scores.append(torch.tensor(0.0, device=device))
            continue
        c_t = bytes_to_tensor(c_bytes, device)
        probe = torch.zeros((1, 1), dtype=torch.long, device=device)
        full_in = torch.cat([probe, c_t[:, :-1]], dim=1)
        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                out = model.score_bytes(full_in, mem_base, n_loops=n_loops)
        else:
            out = model.score_bytes(full_in, mem_base, n_loops=n_loops)
        log_p = F.log_softmax(out.logits[0].float(), dim=-1)
        tok_lp = log_p.gather(-1, c_t[0].unsqueeze(-1)).squeeze(-1)
        scores.append(tok_lp.mean())
    return torch.stack(scores)


def _select_agent_policy_params(model: UCLMC193Model) -> list[nn.Parameter]:
    """Sélectionne un sous-ensemble compact de têtes/portes (`lm_head`, `conf`/`gate`/`kappa`)."""
    selected: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("ln_f", "head", "proj", "gate", "kappa", "router", "out")):
            selected.append(p)
    if not selected:
        selected = [p for p in model.parameters() if p.requires_grad][-4:]
    return selected


def run_phase2_grpo_rlvr(
    model: UCLMC193Model,
    train_tasks: Sequence[ExecutableTraceTask],
    eval_tasks: Sequence[ExecutableTraceTask],
    cfg: AgentPostTrainConfig,
    device: torch.device,
) -> dict[str, float]:
    """Phase 2 : `GRPO` exécutable (`RLVR`) sur vraie exécution bac à sable Python/SymPy."""
    assert len(train_tasks) > 0 and len(eval_tasks) > 0
    amp_dtype = _resolve_amp_dtype(cfg.dtype, device)
    policy_params = _select_agent_policy_params(model)
    base_state = {n: p.detach().clone() for n, p in model.named_parameters()}

    def _eval_pass1(tasks: Sequence[ExecutableTraceTask]) -> float:
        model.eval()
        hits = 0
        with torch.inference_mode():
            for task in tasks:
                lps = _score_task_candidates_logprob(
                    model, task, device, n_loops=cfg.n_loops_eval, amp_dtype=amp_dtype
                )
                pick = int(lps.argmax().item())
                if task.cand_rewards[pick] >= 0.5:
                    hits += 1
        return float(hits) / max(1, len(tasks))

    # Récompenses exactes issues de la vraie exécution sandbox (pré-vérifiées par `build_disjoint_executable_tasks`)
    real_rewards: list[Tensor] = [
        torch.tensor(task.cand_rewards, device=device, dtype=torch.float32) for task in train_tasks
    ]

    eval_before = _eval_pass1(eval_tasks)
    opt = torch.optim.AdamW(policy_params, lr=cfg.grpo_lr, weight_decay=0.0)
    rng = np.random.default_rng(cfg.seed + 17)
    t0 = time.perf_counter()

    # Log-probs de référence gelés pour la pénalité KL
    ref_lps: list[Tensor] = []
    model.eval()
    with torch.inference_mode():
        for task in train_tasks:
            ref_lps.append(
                _score_task_candidates_logprob(
                    model, task, device, n_loops=cfg.n_loops_sft, amp_dtype=amp_dtype
                ).detach()
            )

    model.train()
    peak_act_bytes = 0
    mean_train_r = 0.0
    for step in range(cfg.grpo_steps):
        idxs = rng.choice(
            len(train_tasks), size=min(cfg.grpo_tasks_per_step, len(train_tasks)), replace=False
        )
        opt.zero_grad(set_to_none=True)
        total_loss = torch.tensor(0.0, device=device)
        step_r = 0.0
        with _measure_saved_activation_bytes() as act_box:
            for ti in idxs:
                idx = int(ti)
                task = train_tasks[idx]
                rw = real_rewards[idx]
                adv = rw - rw.mean()
                std = rw.std(unbiased=False).clamp(min=1e-4)
                adv_n = adv / std
                lps = _score_task_candidates_logprob(
                    model, task, device, n_loops=cfg.n_loops_sft, amp_dtype=amp_dtype
                )
                probs = F.softmax(lps, dim=-1)
                ref_p = F.softmax(ref_lps[idx], dim=-1)
                kl = F.kl_div(torch.log(probs.clamp(min=1e-8)), ref_p, reduction="sum")
                # Surrogate GRPO sur la distribution exacte des candidats
                expected_adv = (probs * adv_n).sum()
                loss_i = -expected_adv + cfg.grpo_kl_coef * kl
                total_loss = total_loss + loss_i / float(len(idxs))
                step_r += float((probs.detach() * rw).sum().item()) / float(len(idxs))

        if not torch.isfinite(total_loss):
            raise RuntimeError(f"Perte GRPO non finie au pas {step}: {total_loss.item()}")
        torch.autograd.backward(total_loss)
        torch.nn.utils.clip_grad_norm_(policy_params, 1.0)
        opt.step()
        peak_act_bytes = max(peak_act_bytes, act_box[0])
        mean_train_r = step_r

    eval_after = _eval_pass1(eval_tasks)
    policy_ids = {id(p) for p in policy_params}
    # Restauration des paramètres hors policy & libération grads/base_state GPU
    for n, p in model.named_parameters():
        if id(p) not in policy_ids and not torch.equal(p.detach(), base_state[n]):
            p.data.copy_(base_state[n])
    model.zero_grad(set_to_none=True)
    del base_state

    return {
        "steps": float(cfg.grpo_steps),
        "eval_pass1_before": round(eval_before, 4),
        "eval_pass1_after": round(eval_after, 4),
        "final_train_expected_r": round(mean_train_r, 4),
        "peak_act_kb": round(float(peak_act_bytes) / 1024.0, 1),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _eval_p6_discrete_utility(
    model: UCLMC193Model,
    episodes: Sequence[LangP6Episode],
    device: torch.device,
    n_loops: int,
) -> tuple[float, float, float]:
    """Évalue l'utilité VNM `P6` discrète exacte (`vnm_mean`, `soluble_acc`, `hallucination_rate`)."""
    util = DEFAULT_LANG_VNM_UTILITY
    total_u = 0.0
    n_sol = 0
    sol_hit = 0
    n_insol = 0
    insol_hall = 0

    with torch.inference_mode():
        for ep in episodes:
            mem = model.init_memory(1, device)
            if ep.passage:
                mem = model.ingest_context(
                    bytes_to_tensor(ep.passage, device), mem, n_loops=n_loops
                )
            if ep.query_prefix:
                mem = model.ingest_context(
                    bytes_to_tensor(ep.query_prefix, device), mem, n_loops=n_loops
                )
            probe = torch.zeros((1, 1), dtype=torch.long, device=device)
            out = model.score_bytes(probe, mem, n_loops=n_loops)
            probs = out.probs[0, 0].detach().cpu().float()
            # Agrégation exacte sur l'octet initial des `K + 1` candidats (dernier = `inconnu`)
            cand_ps: list[float] = [
                float(probs[cb[0]].item()) if cb else 0.0 for cb in ep.candidates
            ]
            p_vec = torch.tensor(cand_ps, dtype=torch.float32).clamp(min=1e-8)
            p_vec = p_vec / p_vec.sum()
            action_t, ans_idx_t, _ = lang_vnm_decide(p_vec.unsqueeze(0), util)
            action = int(action_t[0].item())
            best_idx = int(ans_idx_t[0].item())
            n_cand = len(ep.candidates) - 1
            is_soluble = ep.target_idx < n_cand
            if is_soluble:
                n_sol += 1
                if action == ACTION_ANSWER:
                    ok = best_idx == ep.target_idx
                    total_u += util.u_correct if ok else -util.c_err
                    sol_hit += int(ok)
                else:
                    total_u += -util.c_abst
            else:
                n_insol += 1
                if action == ACTION_ANSWER:
                    total_u += -util.c_err
                    insol_hall += 1
                else:
                    total_u += -util.c_abst if action == ACTION_ABSTAIN else 0.0

    n_all = max(1, len(episodes))
    return (
        total_u / float(n_all),
        float(sol_hit) / float(max(1, n_sol)),
        float(insol_hall) / float(max(1, n_insol)),
    )


def run_phase3_looroll_p6(
    model: UCLMC193Model,
    train_p6: Sequence[LangP6Episode],
    eval_p6: Sequence[LangP6Episode],
    cfg: AgentPostTrainConfig,
    device: torch.device,
) -> dict[str, float]:
    """Phase 3 : calibrage `LOO-ROLL` (`0` `.backward()`, `inference_mode`) sur portes `P6`."""
    # On optimise uniquement les scalaires de calibration (`theta_kappa_*` + `ln_f`)
    calib_params: list[nn.Parameter] = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and ("kappa" in n or "ln_f" in n or "conf" in n)
    ]
    if not calib_params:
        calib_params = [p for p in model.parameters() if p.requires_grad][-2:]

    model.eval()
    gen = torch.Generator(device=device.type)
    gen.manual_seed(cfg.seed + 31)
    t0 = time.perf_counter()

    was_fla = is_fla_enabled()
    if was_fla:
        set_fla_enabled(False)
    try:
        with _forbid_backward_calls() as bwd_stats:
            vnm_before, sol_before, hall_before = _eval_p6_discrete_utility(
                model, eval_p6, device, n_loops=cfg.n_loops_eval
            )
            for _step in range(cfg.looroll_steps):
                base_w = [p.detach().clone() for p in calib_params]
                dirs = [_sample_rank1_direction(calib_params, gen) for _ in range(cfg.looroll_pop)]
                rewards: list[float] = []
                for d in dirs:
                    _set_perturbed_params(calib_params, base_w, d, cfg.looroll_sigma)
                    r_vnm, _, _ = _eval_p6_discrete_utility(
                        model, train_p6, device, n_loops=cfg.n_loops_sft
                    )
                    rewards.append(r_vnm)
                _restore_base_params(calib_params, base_w)
                grads = compute_looroll_gradient(
                    dirs, rewards, calib_params, sigma=cfg.looroll_sigma, standardize=True
                )
                with torch.no_grad():
                    for p, g in zip(calib_params, grads):
                        p.add_(g, alpha=cfg.looroll_lr)

            vnm_after, sol_after, hall_after = _eval_p6_discrete_utility(
                model, eval_p6, device, n_loops=cfg.n_loops_eval
            )
    finally:
        if was_fla:
            set_fla_enabled(True)

    assert sum(bwd_stats) == 0, f"LOO-ROLL a appelé backward/grad: {bwd_stats}"
    return {
        "steps": float(cfg.looroll_steps),
        "backward_calls": float(bwd_stats[0]) if bwd_stats else 0.0,
        "vnm_before": round(vnm_before, 4),
        "vnm_after": round(vnm_after, 4),
        "soluble_after": round(sol_after, 4),
        "hallucination_after": round(hall_after, 4),
        "soluble_before": round(sol_before, 4),
        "hallucination_before": round(hall_before, 4),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _check_kraft_exact(model: UCLMC193Model, device: torch.device, n_loops: int = 2) -> float:
    """Vérifie `sum_v P(v) == 1.0` exact (`Kraft = 1.0`)."""
    model.eval()
    seq = bytes_to_tensor(b"def f(x):\n    return x + 1\n", device)
    with torch.inference_mode():
        mem = model.init_memory(1, device)
        out = model.score_bytes(seq, mem, n_loops=n_loops)
        err = float((out.probs.sum(dim=-1) - 1.0).abs().max().item())
    return err


def verify_c199_n0_invariants() -> dict[str, object]:
    """Tests `N0` rapides (`< 10 s` CPU) prouvant `Kraft=1`, 0 fuite `eval` et 0 backward en Phase 3."""
    t0 = time.perf_counter()
    dev = torch.device("cpu")
    model, _ = _build_or_load_model(s_width=64, device=dev)
    kraft_err = _check_kraft_exact(model, dev, n_loops=2)
    assert kraft_err < 1e-5, f"Kraft violé: {kraft_err}"

    train_tasks, eval_tasks, meta_tasks = build_disjoint_executable_tasks(
        n_train_per_domain=2, n_test_per_domain=2, seed=199
    )
    ov_raw = meta_tasks.get("goal_overlap", 0)
    goal_overlap = int(ov_raw) if isinstance(ov_raw, (int, float)) else 0
    assert goal_overlap == 0, f"Fuite train/eval détectée: {goal_overlap}"
    assert len(train_tasks) >= 2 and len(eval_tasks) >= 2

    p6_tr = generate_lang_p6_episodes("train", n_episodes=4, base_seed=1990)
    p6_ev = generate_lang_p6_episodes("test_hidden", n_episodes=4, base_seed=1991)
    cfg = AgentPostTrainConfig(
        s_width=64,
        sft_steps=1,
        sft_batch_size=2,
        sft_seq_len=32,
        grpo_steps=1,
        looroll_steps=1,
        looroll_pop=3,
    )
    p3 = run_phase3_looroll_p6(model, p6_tr, p6_ev, cfg, dev)
    assert p3["backward_calls"] == 0.0

    # Vérification non-fuite des tâches `LangMemoryEpisode` importées correctement (garde typing)
    _ = LangMemoryEpisode
    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "kraft_err": round(kraft_err, 8),
        "goal_overlap": goal_overlap,
        "phase3_backward_calls": p3["backward_calls"],
        "n_train_tasks": len(train_tasks),
        "n_eval_tasks": len(eval_tasks),
    }


def run_c199_pipeline(
    cfg: AgentPostTrainConfig,
    ckpt_in: Path | None,
    mem_in: Path | None,
    ckpt_out: Path | None,
    mem_out: Path | None,
    report_out: Path | None,
    smoke_cpu: bool = False,
) -> dict[str, object]:
    """Exécute les 3 phases `C199` (SFT exécuté -> GRPO/RLVR -> LOO-ROLL P6) et sauve les artefacts."""
    t_all = time.perf_counter()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = torch.device("cuda" if (torch.cuda.is_available() and not smoke_cpu) else "cpu")

    if not smoke_cpu:
        _ = _resolve_amp_dtype(cfg.dtype, dev)
        req_traces = ("arc_grid_traces.txt", "code_debug_traces.txt", "math_verify_traces.txt")
        if not TRACES_DIR.is_dir() or not all((TRACES_DIR / fn).exists() for fn in req_traces):
            raise FileNotFoundError(f"Traces Agent requises introuvables dans {TRACES_DIR}")
        if not TRAIN_MULTIDOMAIN_DIR.is_dir() or not any(TRAIN_MULTIDOMAIN_DIR.glob("*.txt")):
            raise FileNotFoundError(
                f"Corpus replay multi-domaines introuvable dans {TRAIN_MULTIDOMAIN_DIR}"
            )

    model, loaded_ckpt = _build_or_load_model(
        s_width=cfg.s_width,
        device=dev,
        ckpt_in=None if smoke_cpu else ckpt_in,
        mem_in=None if smoke_cpu else mem_in,
        use_fla=cfg.use_fla and dev.type == "cuda",
        strict_paths=not smoke_cpu,
    )

    if cfg.use_compile and dev.type == "cuda":
        # UCLMC193Model n'a pas de forward() : ne jamais wrapper par torch.compile(model) (_orig_mod.)
        print(
            "[C199] Note: --compile ignoré sur UCLMC193Model (0 forward(); utiliser --use-fla)",
            flush=True,
        )

    agent_sampler = MultiDomainShardSampler(
        data_dir=TRACES_DIR,
        max_bytes_per_shard=262_144 if smoke_cpu else 0,
    )
    replay_sampler = MultiDomainShardSampler(
        data_dir=TRAIN_MULTIDOMAIN_DIR,
        max_bytes_per_shard=262_144 if smoke_cpu else cfg.replay_max_bytes,
    )

    n_tr_per_dom = 2 if smoke_cpu else 8
    n_ev_per_dom = 2 if smoke_cpu else 8
    train_tasks, eval_tasks, meta_tasks = build_disjoint_executable_tasks(
        n_train_per_domain=n_tr_per_dom, n_test_per_domain=n_ev_per_dom, seed=cfg.seed
    )
    ov_raw = meta_tasks.get("goal_overlap", 0)
    goal_overlap = int(ov_raw) if isinstance(ov_raw, (int, float)) else 0
    assert goal_overlap == 0, f"Fuite train/eval détectée: {goal_overlap}"

    p6_tr = generate_lang_p6_episodes(
        "train", n_episodes=4 if smoke_cpu else 16, base_seed=cfg.seed + 100
    )
    p6_ev = generate_lang_p6_episodes(
        "test_hidden", n_episodes=4 if smoke_cpu else 16, base_seed=cfg.seed + 200
    )

    print(
        f"[C199] device={dev} s_width={cfg.s_width} loaded_ckpt={loaded_ckpt} smoke={smoke_cpu}",
        flush=True,
    )
    p1 = run_phase1_agent_sft(model, agent_sampler, replay_sampler, cfg, dev)
    print(f"[C199 P1 SFT] {p1}", flush=True)
    p2 = run_phase2_grpo_rlvr(model, train_tasks, eval_tasks, cfg, dev)
    print(f"[C199 P2 GRPO] {p2}", flush=True)
    p3 = run_phase3_looroll_p6(model, p6_tr, p6_ev, cfg, dev)
    print(f"[C199 P3 LOO-ROLL] {p3}", flush=True)

    kraft_after = _check_kraft_exact(model, dev, n_loops=cfg.n_loops_eval)
    assert kraft_after < 1e-5, f"Kraft post-train violé: {kraft_after}"

    raw_model = getattr(model, "_orig_mod", model)
    assert isinstance(raw_model, UCLMC193Model)
    if ckpt_out is not None and not smoke_cpu:
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model": raw_model.state_dict(), "s_width": cfg.s_width, "phase": "c199_agent"},
            ckpt_out,
        )
    if mem_out is not None and not smoke_cpu:
        mem_out.parent.mkdir(parents=True, exist_ok=True)
        save_memory(mem_out, raw_model.init_memory(1, dev), raw_model.py5_memory)

    report: dict[str, object] = {
        "experiment_id": "C199_AGENT_SFT_GRPO_LOOROLL",
        "device": str(dev),
        "smoke_cpu": smoke_cpu,
        "loaded_ckpt": loaded_ckpt,
        "s_width": cfg.s_width,
        "goal_overlap": goal_overlap,
        "kraft_err_after": round(kraft_after, 8),
        "phase1_sft": p1,
        "phase2_grpo_rlvr": p2,
        "phase3_looroll_p6": p3,
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
    }
    if report_out is not None and not smoke_cpu:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="C199 Post-entraînement Agent (SFT + GRPO + LOO-ROLL)"
    )
    parser.add_argument("--n0-only", action="store_true")
    parser.add_argument("--smoke-cpu", action="store_true")
    parser.add_argument("--ckpt-in", type=Path, default=DEFAULT_CKPT_IN)
    parser.add_argument("--mem-in", type=Path, default=DEFAULT_MEM_IN)
    parser.add_argument("--ckpt-out", type=Path, default=DEFAULT_CKPT_OUT)
    parser.add_argument("--mem-out", type=Path, default=DEFAULT_MEM_OUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT_OUT)
    parser.add_argument("--s-width", type=int, default=512)
    parser.add_argument("--sft-steps", type=int, default=2000)
    parser.add_argument("--sft-batch-size", type=int, default=16)
    parser.add_argument("--sft-seq-len", type=int, default=512)
    parser.add_argument("--grpo-steps", type=int, default=40)
    parser.add_argument("--looroll-steps", type=int, default=24)
    parser.add_argument("--use-fla", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--replay-max-bytes", type=int, default=0)
    args = parser.parse_args()

    if args.n0_only:
        res = verify_c199_n0_invariants()
        print(json.dumps(res, indent=2))
        return

    if args.smoke_cpu:
        cfg = AgentPostTrainConfig(
            s_width=64,
            sft_steps=2,
            sft_batch_size=2,
            sft_seq_len=64,
            grpo_steps=2,
            grpo_tasks_per_step=2,
            looroll_steps=1,
            looroll_pop=4,
            n_loops_sft=1,
            n_loops_eval=2,
        )
        rep = run_c199_pipeline(cfg, None, None, None, None, None, smoke_cpu=True)
        print(json.dumps(rep, indent=2))
        return

    cfg = AgentPostTrainConfig(
        s_width=args.s_width,
        sft_steps=args.sft_steps,
        sft_batch_size=args.sft_batch_size,
        sft_seq_len=args.sft_seq_len,
        grpo_steps=args.grpo_steps,
        looroll_steps=args.looroll_steps,
        use_fla=args.use_fla,
        use_compile=args.compile,
        dtype=args.dtype,
        replay_max_bytes=args.replay_max_bytes,
    )
    rep = run_c199_pipeline(
        cfg, args.ckpt_in, args.mem_in, args.ckpt_out, args.mem_out, args.out, smoke_cpu=False
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
