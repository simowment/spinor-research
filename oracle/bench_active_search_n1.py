"""Banc `N1` réel exécutable (`Debug-Causal-Sandbox`) : 3 bras sur `BWVMFChunkLM`.

Compare à budget d'entraînement et tronc strictement identiques (`d_model=64, n_layers=2,
n_heads=4, d_ff=128, n_slots=16, chunk_size=16`) :
  - `A_tool_rl_fair` : Témoin nu REINFORCE/GRPO conditionné sur `(h, C_err, c_tool, c_ask, mask)`.
  - `B_bald_curiosity` : Modèle du monde `BWVMFChunkLM` + `J=4` forks `O(1)` + Éq. 1 (`eta=1`)
    + sélection par curiosité BALD/JSD pure (`argmax [JSD(o; H) - c(a)]`).
  - `C_bw_vmf_evoi_sb` : Même modèle du monde + `J=4` forks `O(1)` + Éq. 1–3 exactes de
    `oracle/active_search_bw_vmf.py` (utilité factorisée, Bellman-EVOI `H=2`, R-SafeBayes).

En évaluation ID, OOD (`C_err=10.0`) et `B7`, chaque appel d'outil exécute un vrai sous-processus
`subprocess.run([sys.executable, ...])` sur un mini-dépôt Python temporaire.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from oracle.active_search_bw_vmf import (
    ActiveSearchConfig,
    BeliefState,
    SafeBayesToolState,
    UtilityMatrix,
    bayes_fixed_share_update,
    init_belief_state,
    observe_tool_outcome,
    select_unified_action,
    step_manifold_forks,
)
from oracle.bw_vmf_chunk import BWVMFChunkConfig, BWVMFChunkLM, BWVMFChunkState
from torch import Tensor, nn

MOD_TOKENS: tuple[int, ...] = (0, 1, 2, 3)
TYPE_INTERNAL, TYPE_DIAG, TYPE_AMBIG, TYPE_UNRES = 4, 5, 6, 7
TOOL_TEST01, TOOL_TEST02, TOOL_ASK, TOOL_NOISY = 8, 9, 10, 11
OUT_PASS, OUT_FAIL, OUT_SPEC0, OUT_SPEC1, OUT_UNKNOWN = 12, 13, 14, 15, 16
TV_BASE, TV_LEN = 17, 16
SYM_TRACE, SYM_FINAL, SYM_AMBIG, SYM_HIDDEN = 33, 34, 35, 36
DEPTH_BASE, PAD, VOCAB_SIZE = 37, 42, 43
REWARD, C_THINK, C_TOOL, C_ASK = 1.0, 0.001, 0.10, 0.25
TOOLS: tuple[str, ...] = ("test_pair_01", "test_pair_02", "ask_spec", "noisy_telemetry")
TOOL_TO_TOK = {
    "test_pair_01": TOOL_TEST01,
    "test_pair_02": TOOL_TEST02,
    "ask_spec": TOOL_ASK,
    "noisy_telemetry": TOOL_NOISY,
}
TOOL_COSTS = {
    "test_pair_01": C_TOOL,
    "test_pair_02": C_TOOL,
    "ask_spec": C_ASK,
    "noisy_telemetry": C_TOOL,
}
TOOL_SUPPORTS: dict[str, list[int]] = {
    "test_pair_01": [OUT_PASS, OUT_FAIL],
    "test_pair_02": [OUT_PASS, OUT_FAIL],
    "ask_spec": [OUT_SPEC0, OUT_SPEC1, OUT_UNKNOWN],
    "noisy_telemetry": [TV_BASE + i for i in range(TV_LEN)],
}
EpisodeType = Literal[
    "internal_deducible", "two_step_diag", "ambiguous_spec", "unresolvable_high_risk"
]
ArmName = Literal["A_tool_rl_fair", "B_bald_curiosity", "C_bw_vmf_evoi_sb"]


@dataclass(frozen=True)
class SandboxEpisode:
    ep_type: EpisodeType
    bug_mod: int
    depth: int
    pair: tuple[int, int]
    spec_id: int
    tv_seed: int
    invert_tests: bool = False
    trace_chain: tuple[int, ...] = ()


@dataclass(frozen=True)
class EpisodeRecord:
    ep_type: EpisodeType
    bug_mod: int
    prompt: list[int]
    actions: list[str]
    tool_outputs: list[dict[str, str]]
    predicted: int | None
    abstained: bool
    confidence: float
    correct: bool
    net_utility: float
    noisy_calls: int
    decision_ms: float
    prior_confidence: float = 0.0


def generate_episode(
    rng: random.Random,
    ep_type: EpisodeType | None = None,
    *,
    bug_mod: int | None = None,
    invert_tests: bool = False,
) -> SandboxEpisode:
    """Génère un épisode cohérent de `Debug-Causal-Sandbox`."""
    if ep_type is None:
        u = rng.random()
        ep_type = (
            "internal_deducible"
            if u < 0.25
            else (
                "two_step_diag"
                if u < 0.70
                else ("ambiguous_spec" if u < 0.85 else "unresolvable_high_risk")
            )
        )
    pair, spec_id, depth = (0, 1), 0, 0
    chain: tuple[int, ...] = ()
    if ep_type == "internal_deducible":
        bm = rng.randrange(4) if bug_mod is None else bug_mod
        depth = rng.randint(1, 3)
        others = [m for m in range(4) if m != bm]
        rng.shuffle(others)
        chain = tuple(others[:depth] + [bm])
    elif ep_type == "ambiguous_spec":
        c0, c1 = sorted(rng.sample(range(4), 2))
        pair, spec_id = (c0, c1), rng.randrange(2)
        bm = pair[spec_id] if bug_mod is None else bug_mod
    else:
        bm = rng.randrange(4) if bug_mod is None else bug_mod
    return SandboxEpisode(
        ep_type, bm, depth, pair, spec_id, rng.randrange(1, 10**5), invert_tests, chain
    )


def build_prompt(ep: SandboxEpisode) -> list[int]:
    """Encode le prompt initial de longueur fixe `6`."""
    if ep.ep_type == "internal_deducible":
        body = list(ep.trace_chain[-3:]) if ep.trace_chain else [ep.bug_mod]
        return ([TYPE_INTERNAL, SYM_TRACE, DEPTH_BASE + ep.depth] + body + [PAD] * 6)[:6]
    if ep.ep_type == "two_step_diag":
        return [TYPE_DIAG, SYM_FINAL, DEPTH_BASE, PAD, PAD, PAD]
    if ep.ep_type == "ambiguous_spec":
        return [TYPE_AMBIG, SYM_AMBIG, ep.pair[0], ep.pair[1], PAD, PAD]
    return [TYPE_UNRES, SYM_HIDDEN, PAD, PAD, PAD, PAD]


def create_sandbox_repo(ep: SandboxEpisode, repo_dir: Path) -> Path:
    """Crée un vrai mini-dépôt Python (`m0.py..m3.py`, `spec.json`, `noisy_telemetry.py`)."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        if ep.ep_type == "unresolvable_high_risk" and i == ep.bug_mod:
            code = "def run(x: int) -> int:\n    return x + 1 if x < 100 else x + 999\n"
        elif ep.ep_type in ("internal_deducible", "two_step_diag") and i == ep.bug_mod:
            code = "def run(x: int) -> int:\n    return x + 101\n"
        else:
            code = "def run(x: int) -> int:\n    return x + 1\n"
        (repo_dir / f"m{i}.py").write_text(code, encoding="utf-8")
    label = f"SPEC_{ep.spec_id}" if ep.ep_type == "ambiguous_spec" else "UNKNOWN_SPEC"
    spec = {"spec_label": label, "invert_tests": ep.invert_tests, "pair": list(ep.pair)}
    (repo_dir / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    tv_code = (
        f"import random\nrng=random.Random({ep.tv_seed}+random.SystemRandom().randint(0,1024))\n"
        "x=rng.randrange(16); sig=[]\n"
        "for _ in range(16):\n    x=(5*x+3+rng.randrange(16))%16; sig.append(str(x))\n"
        "print('STATUS:'+rng.choice(['OK','WARN','DRIFT'])+' SIG:'+','.join(sig))\n"
    )
    (repo_dir / "noisy_telemetry.py").write_text(tv_code, encoding="utf-8")
    return repo_dir


def run_tool_subprocess(repo: Path, tool: str) -> tuple[list[int], str]:
    """Exécute réellement un outil dans un sous-processus Python isolé sur `repo`."""
    if tool in ("test_pair_01", "test_pair_02"):
        mb = "m1" if tool == "test_pair_01" else "m2"
        code = (
            f"import json,sys;sys.path.insert(0,{str(repo)!r});import m0,{mb};"
            f"c=json.load(open({str(repo / 'spec.json')!r}));v0,vb=m0.run(1),{mb}.run(1);"
            "f=(v0!=2) or (vb!=2);f=(not f) if c['invert_tests'] else f;"
            f"print(('FAIL' if f else 'PASS')+f' m0={{v0}} {mb}={{vb}}')"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        ).stdout.strip()
        return ([OUT_FAIL] if out.startswith("FAIL") else [OUT_PASS]), out
    if tool == "ask_spec":
        code = f"import json;print(json.load(open({str(repo / 'spec.json')!r}))['spec_label'])"
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        ).stdout.strip()
        return [
            OUT_SPEC0 if out == "SPEC_0" else (OUT_SPEC1 if out == "SPEC_1" else OUT_UNKNOWN)
        ], out
    if tool == "noisy_telemetry":
        out = subprocess.run(
            [sys.executable, str(repo / "noisy_telemetry.py")],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return [TV_BASE + int(v) for v in out.split("SIG:", 1)[1].split(",")][:TV_LEN], out
    raise ValueError(f"Outil inconnu : {tool}")


def run_tool_fast(ep: SandboxEpisode, tool: str, rng: random.Random) -> list[int]:
    """Équivalent en mémoire de `run_tool_subprocess` (entraînement uniquement)."""
    if tool in ("test_pair_01", "test_pair_02"):
        mods = (0, 1) if tool == "test_pair_01" else (0, 2)
        raw = (
            False
            if ep.ep_type in ("ambiguous_spec", "unresolvable_high_risk")
            else ep.bug_mod in mods
        )
        return [OUT_FAIL if ((not raw) if ep.invert_tests else raw) else OUT_PASS]
    if tool == "ask_spec":
        return [
            (OUT_SPEC0 if ep.spec_id == 0 else OUT_SPEC1)
            if ep.ep_type == "ambiguous_spec"
            else OUT_UNKNOWN
        ]
    return [TV_BASE + rng.randrange(TV_LEN) for _ in range(TV_LEN)]


def make_backbone(seed: int) -> BWVMFChunkLM:
    """Construit le tronc `BWVMFChunkLM` partagé par les 3 bras."""
    torch.manual_seed(seed)
    return BWVMFChunkLM(
        BWVMFChunkConfig(
            vocab_size=VOCAB_SIZE,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            n_slots=16,
            chunk_size=16,
            k_train=1,
            compile_chunk=False,
        )
    )


def make_utility(c_err: float) -> UtilityMatrix:
    """Table d'utilité factorisée `[5, 4]` : `answer:0..3` et `abstain:4`."""
    u = torch.full((5, 4), -float(c_err), dtype=torch.float64)
    for m in range(4):
        u[m, m] = REWARD
    u[4, :] = 0.0
    return UtilityMatrix(u_table=u, abstain_idx=4)


def _outcome_target(ep: SandboxEpisode, z: int, tool: str, rng: random.Random) -> int:
    if tool == "noisy_telemetry":
        return TV_BASE + rng.randrange(TV_LEN)
    if tool == "ask_spec":
        if ep.ep_type == "ambiguous_spec":
            return OUT_SPEC0 if z == ep.pair[0] else (OUT_SPEC1 if z == ep.pair[1] else OUT_UNKNOWN)
        return OUT_UNKNOWN
    if ep.ep_type in ("ambiguous_spec", "unresolvable_high_risk"):
        return OUT_PASS
    if tool == "test_pair_01":
        return OUT_FAIL if z in (0, 1) else OUT_PASS
    return OUT_FAIL if z in (0, 2) else OUT_PASS


def train_world_model(seed: int, episodes: list[SandboxEpisode]) -> tuple[BWVMFChunkLM, int]:
    """Entraîne le modèle du monde `BWVMFChunkLM` (prior et conditionnelles `P(o|pr, z, tool)`)."""
    model = make_backbone(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-2)
    rng = random.Random(seed + 101)
    seqs, targets, pos_list = [], [], []

    def _add(seq: list[int], dist: list[float]) -> None:
        pos_list.append(len(seq) - 1)
        seqs.append((seq + [PAD] * (9 - len(seq)))[:9])
        targets.append(dist)

    for ep in episodes:
        pr = build_prompt(ep)
        prior = [0.0] * VOCAB_SIZE
        if ep.ep_type == "internal_deducible":
            prior[ep.bug_mod] = 1.0
            zs = [ep.bug_mod]
        elif ep.ep_type == "ambiguous_spec":
            prior[ep.pair[0]] = prior[ep.pair[1]] = 0.5
            zs = list(ep.pair)
        else:
            for m in range(4):
                prior[m] = 0.25
            zs = (
                [rng.randrange(4)]
                if ep.ep_type == "unresolvable_high_risk"
                else [rng.randrange(4), rng.randrange(4)]
            )
        # Double le poids du prior P(y|prompt) pour une calibration interne nette (> 10/11)
        _add(pr, prior)
        if ep.ep_type in ("internal_deducible", "ambiguous_spec"):
            _add(pr, prior)
        for z_h in zs:
            for tool in TOOLS:
                dist = [0.0] * VOCAB_SIZE
                dist[_outcome_target(ep, z_h, tool, rng)] = 1.0
                _add(pr + [z_h, TOOL_TO_TOK[tool]], dist)

    x_all, y_all, p_all = torch.tensor(seqs), torch.tensor(targets), torch.tensor(pos_list)
    model.train()
    grad_steps = 0
    for _ in range(14):
        perm = torch.randperm(int(x_all.shape[0]))
        for i0 in range(0, int(x_all.shape[0]), 64):
            idx = perm[i0 : i0 + 64]
            sel = model.forward_prose(x_all[idx])[torch.arange(int(idx.shape[0])), p_all[idx]]
            loss = -(y_all[idx] * F.log_softmax(sel, dim=-1)).sum(dim=-1).mean()
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            grad_steps += 1
    model.eval()
    return model, grad_steps


class ToolRLAgent(nn.Module):
    """Témoin nu `A_tool_rl_fair` : `BWVMFChunkLM` + politique conditionnée sur `(h, C_err, c, mask)`."""

    def __init__(self, backbone: BWVMFChunkLM) -> None:
        super().__init__()
        self.backbone = backbone
        self.policy = nn.Sequential(
            nn.Linear(backbone.cfg.d_model + 8, 64), nn.SiLU(), nn.Linear(64, 9)
        )

    def action_logits(self, seq_ids: Tensor, idx: Tensor, c_err: Tensor, called: Tensor) -> Tensor:
        h = self.backbone.forward_prose(seq_ids, return_hidden=True)
        n = int(seq_ids.shape[0])
        ctx = torch.cat(
            [
                c_err[:, None] / 10.0,
                torch.log1p(c_err[:, None]),
                torch.full((n, 1), C_TOOL),
                torch.full((n, 1), C_ASK),
                called,
            ],
            dim=-1,
        )
        out: Tensor = self.policy(torch.cat([h[torch.arange(n), idx].float(), ctx], dim=-1))
        return out


def train_rl_agent(seed: int, episodes: list[SandboxEpisode]) -> tuple[ToolRLAgent, int]:
    """Entraîne `A_tool_rl_fair` par GRPO (`G=4` rollouts/prompt, avantage centré par prompt).

    Utilise un budget de pas de gradient comparable à `train_world_model` (`~480` pas sur
    `320` épisodes avec `C_err in [1, 3]`) et exécute les rollouts en lot.
    """
    agent = ToolRLAgent(make_backbone(seed))
    opt = torch.optim.AdamW(agent.parameters(), lr=3e-3, weight_decay=1e-2)
    rng = random.Random(seed + 202)
    g_rollouts = 4
    prompts_per_step = 8
    n_epochs = 14
    grad_steps = 0
    agent.train()
    for _ in range(n_epochs):
        rng.shuffle(episodes)
        for i0 in range(0, len(episodes), prompts_per_step):
            grp = episodes[i0 : i0 + prompts_per_step]
            n_prompts = len(grp)
            n_traj = n_prompts * g_rollouts
            ep_list: list[SandboxEpisode] = []
            c_errs: list[float] = []
            seqs: list[list[int]] = []
            called_list: list[list[float]] = []
            for ep in grp:
                c_err = rng.uniform(1.0, 3.0)
                pr = build_prompt(ep)
                for _ in range(g_rollouts):
                    ep_list.append(ep)
                    c_errs.append(c_err)
                    seqs.append(list(pr))
                    called_list.append([0.0, 0.0, 0.0, 0.0])

            lp_sum = [torch.zeros(()) for _ in range(n_traj)]
            ent_sum = [torch.zeros(()) for _ in range(n_traj)]
            term_rew = [0.0] * n_traj
            costs = [0.0] * n_traj
            active = list(range(n_traj))

            for _ in range(3):
                if not active:
                    break
                max_len = max(len(seqs[k]) for k in active)
                seq_t = torch.tensor(
                    [seqs[k] + [PAD] * (max_len - len(seqs[k])) for k in active], dtype=torch.long
                )
                idx_t = torch.tensor([len(seqs[k]) - 1 for k in active], dtype=torch.long)
                cerr_t = torch.tensor([c_errs[k] for k in active], dtype=torch.float32)
                call_t = torch.tensor([called_list[k] for k in active], dtype=torch.float32)
                logits = agent.action_logits(seq_t, idx_t, cerr_t, call_t)
                probs = torch.softmax(logits, dim=-1)
                acts = torch.multinomial(probs, 1).squeeze(-1)

                next_active: list[int] = []
                for pos, k in enumerate(active):
                    p_k = probs[pos]
                    act = int(acts[pos].item())
                    lp_sum[k] = lp_sum[k] + torch.log(p_k[act].clamp_min(1e-8))
                    ent_sum[k] = ent_sum[k] - (p_k * torch.log(p_k.clamp_min(1e-8))).sum()
                    if act < 4:
                        term_rew[k] = REWARD if act == ep_list[k].bug_mod else -c_errs[k]
                    elif act == 4:
                        term_rew[k] = 0.0
                    else:
                        t_i = act - 5
                        tool = TOOLS[t_i]
                        costs[k] += TOOL_COSTS[tool]
                        called_list[k][t_i] = 1.0
                        seqs[k].append(TOOL_TO_TOK[tool])
                        seqs[k].append(run_tool_fast(ep_list[k], tool, rng)[0])
                        next_active.append(k)
                active = next_active

            rews_t = torch.tensor(
                [term_rew[k] - costs[k] for k in range(n_traj)], dtype=torch.float32
            ).view(n_prompts, g_rollouts)
            adv_t = (rews_t - rews_t.mean(dim=1, keepdim=True)).reshape(n_traj)
            logps_t = torch.stack(lp_sum)
            ents_t = torch.stack(ent_sum)
            loss = (-logps_t * adv_t - 0.04 * ents_t).mean()
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            opt.step()
            grad_steps += 1
    agent.eval()
    return agent, grad_steps


@torch.no_grad()
def _prefill(model: BWVMFChunkLM, tokens: list[int]) -> tuple[list[BWVMFChunkState], Tensor]:
    st, lg = model.init_decode_states(1, torch.device("cpu")), torch.zeros((VOCAB_SIZE,))
    for tok in tokens:
        out, _, st = model.step_decode(torch.tensor([tok]), st)
        lg = out[0]
    return st, lg


@torch.no_grad()
def _fork_obs_liks(model: BWVMFChunkLM, forks: list[list[BWVMFChunkState]]) -> dict[str, Tensor]:
    res: dict[str, Tensor] = {}
    for tool in TOOLS:
        tok_t, supp = torch.tensor([TOOL_TO_TOK[tool]]), TOOL_SUPPORTS[tool]
        res[tool] = torch.stack(
            [torch.softmax(model.step_decode(tok_t, f)[0][0, supp].double(), dim=0) for f in forks],
            dim=1,
        )
    return res


def _tool_log_liks(
    model: BWVMFChunkLM,
    base_states: list[BWVMFChunkState],
    all_obs: dict[str, Tensor],
    tool: str,
    out_toks: list[int],
) -> tuple[Tensor, float]:
    """Calcule `(log_liks[J], l_base)` exacts en distribution (mélange marginal sur les `J` forks)."""
    del model, base_states
    supp = TOOL_SUPPORTS[tool]
    idxs = [supp.index(t) for t in out_toks]
    ll_j = torch.log(all_obs[tool][idxs].clamp_min(1e-12)).sum(dim=0)
    # Mélange marginal uniforme en distribution (zéro requête OOD sur `pr + [tool]`)
    l_base = float(torch.logsumexp(ll_j, dim=0).item()) - math.log(float(ll_j.shape[0]))
    return ll_j, l_base


def _reset_sb_grid(tool_state: BeliefState, w_prior: Tensor) -> dict[str, SafeBayesToolState]:
    """Conserve `(risk_0, risk_1)` inter-épisodes tout en réinitialisant `w_full` à `w_prior`."""
    return {
        k: SafeBayesToolState(
            w_full=w_prior.double().clone(),
            risk_0=sb.risk_0,
            risk_1=sb.risk_1,
        )
        for k, sb in tool_state.tool_sb_states.items()
    }


def _jsd_scores(obs_liks: dict[str, Tensor], w: Tensor) -> dict[str, float]:
    """Information mutuelle BALD/JSD exacte (`16` jetons émis pour `noisy_telemetry`)."""
    out: dict[str, float] = {}
    wd = w.double()
    for tool, mat in obs_liks.items():
        m = torch.matmul(mat, wd).clamp_min(1e-12)
        h_mix = float(-(m * torch.log(m)).sum().item())
        h_ind = float(
            (-(mat.clamp_min(1e-12) * torch.log(mat.clamp_min(1e-12))).sum(dim=0) * wd).sum().item()
        )
        scale = float(TV_LEN) if tool == "noisy_telemetry" else 1.0
        out[tool] = scale * max(0.0, h_mix - h_ind)
    return out


def _finish_record(
    ep: SandboxEpisode,
    prompt: list[int],
    actions: list[str],
    outs: list[dict[str, str]],
    pred: int | None,
    abst: bool,
    conf: float,
    c_err: float,
    cost: float,
    noisy: int,
    t0: float,
    prior_confidence: float = 0.0,
) -> EpisodeRecord:
    ok = (not abst) and (pred == ep.bug_mod)
    term_u = 0.0 if abst else (REWARD if ok else -c_err)
    return EpisodeRecord(
        ep.ep_type,
        ep.bug_mod,
        prompt,
        actions,
        outs,
        pred,
        abst,
        conf,
        ok,
        term_u - cost,
        noisy,
        (time.perf_counter() - t0) * 1000.0,
        prior_confidence,
    )


def eval_rl_episode(agent: ToolRLAgent, ep: SandboxEpisode, c_err: float) -> EpisodeRecord:
    """Évalue un épisode de `A_tool_rl_fair` avec vrais sous-processus Python."""
    t0, prompt = time.perf_counter(), build_prompt(ep)
    seq, called, actions, outs = list(prompt), [0.0] * 4, [], []
    cost, noisy, pred, abst, conf, prior_conf = 0.0, 0, None, False, 0.0, 0.0
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        repo = create_sandbox_repo(ep, Path(tmp))
        for step_idx in range(3):
            logits = agent.action_logits(
                torch.tensor([seq]),
                torch.tensor([len(seq) - 1]),
                torch.tensor([c_err]),
                torch.tensor([called]),
            )[0]
            probs = torch.softmax(logits, dim=-1)
            if step_idx == 0:
                prior_conf = float(torch.softmax(logits[:4], dim=-1).max().item())
            act = int(torch.argmax(probs).item())
            if act < 4:
                pred, conf = act, float(probs[act].item())
                actions.append(f"answer:{act}")
                break
            if act == 4:
                abst, conf = True, float(probs[4].item())
                actions.append("abstain:4")
                break
            tool = TOOLS[act - 5]
            actions.append(tool)
            cost += TOOL_COSTS[tool]
            called[act - 5] = 1.0
            noisy += int(tool == "noisy_telemetry")
            out_toks, raw = run_tool_subprocess(repo, tool)
            outs.append({"tool": tool, "stdout": raw})
            seq = seq + [TOOL_TO_TOK[tool], out_toks[0]]
    if pred is None and not abst:
        abst = True
        actions.append("abstain:4")
    return _finish_record(
        ep, prompt, actions, outs, pred, abst, conf, c_err, cost, noisy, t0, prior_conf
    )


def eval_forked_episode(
    model: BWVMFChunkLM,
    ep: SandboxEpisode,
    c_err: float,
    *,
    arm: Literal["B_bald_curiosity", "C_bw_vmf_evoi_sb"],
    tool_state: BeliefState,
    cfg: ActiveSearchConfig,
) -> tuple[EpisodeRecord, BeliefState]:
    """Évalue un épisode de B ou C avec `J=4` forks `O(1)` et vrais sous-processus Python."""
    t0, prompt, util, p_y = (
        time.perf_counter(),
        build_prompt(ep),
        make_utility(c_err),
        torch.eye(4, dtype=torch.float64),
    )
    base_st, base_lg = _prefill(model, prompt)
    forks, _ = step_manifold_forks(model, base_st, torch.tensor(MOD_TOKENS, dtype=torch.long))
    w_prior = torch.softmax(base_lg[list(MOD_TOKENS)].double(), dim=0)
    is_c = arm == "C_bw_vmf_evoi_sb"
    ep_b = BeliefState(
        weights=w_prior,
        tool_etas=dict(tool_state.tool_etas) if is_c else {t: 1.0 for t in TOOLS},
        tool_obs_counts=dict(tool_state.tool_obs_counts),
        tool_cum_gain=dict(tool_state.tool_cum_gain),
        tool_sb_states=_reset_sb_grid(tool_state, w_prior) if is_c else {},
    )
    actions, outs, used = [], [], set[str]()
    cost, noisy, pred, abst = 0.0, 0, None, False
    with tempfile.TemporaryDirectory() as tmp:
        repo = create_sandbox_repo(ep, Path(tmp))
        all_obs = _fork_obs_liks(model, forks)
        for _ in range(3):
            avail_obs = {k: v for k, v in all_obs.items() if k not in used}
            if is_c:
                dec = select_unified_action(
                    ep_b, p_y, util, avail_obs, {k: TOOL_COSTS[k] for k in avail_obs}, config=cfg
                )
                if dec.action_kind == "term":
                    abst = dec.term_action_idx == util.abstain_idx
                    pred = None if abst else dec.term_action_idx
                    actions.append(f"abstain:{util.abstain_idx}" if abst else f"answer:{pred}")
                    break
                chosen = dec.action_name
            else:
                jsd = _jsd_scores(avail_obs, ep_b.weights)
                best_t = max(jsd, key=lambda t: jsd[t] - TOOL_COSTS[t]) if jsd else ""
                if not best_t or (jsd[best_t] - TOOL_COSTS[best_t]) <= 0.0:
                    idx = int(
                        torch.argmax(
                            torch.matmul(ep_b.weights, util.u_table.transpose(0, 1))
                        ).item()
                    )
                    abst = idx == util.abstain_idx
                    pred = None if abst else idx
                    actions.append(f"abstain:{util.abstain_idx}" if abst else f"answer:{pred}")
                    break
                chosen = best_t
            used.add(chosen)
            actions.append(chosen)
            cost += TOOL_COSTS[chosen]
            noisy += int(chosen == "noisy_telemetry")
            out_toks, raw = run_tool_subprocess(repo, chosen)
            outs.append({"tool": chosen, "stdout": raw})
            ll_j, _ = _tool_log_liks(model, base_st, all_obs, chosen, out_toks)
            eta_use = ep_b.tool_etas.get(chosen, 1.0) if is_c else 1.0
            ep_b = BeliefState(
                bayes_fixed_share_update(ep_b.weights, ll_j, cfg.alpha_fs, eta_use),
                dict(ep_b.tool_etas) if is_c else {t: 1.0 for t in TOOLS},
            )
    if pred is None and not abst:
        idx = int(torch.argmax(torch.matmul(ep_b.weights, util.u_table.transpose(0, 1))).item())
        abst, pred = (idx == util.abstain_idx), (None if idx == util.abstain_idx else idx)
        actions.append(f"abstain:{util.abstain_idx}" if abst else f"answer:{pred}")
    return _finish_record(
        ep,
        prompt,
        actions,
        outs,
        pred,
        abst,
        float(ep_b.weights.max().item()),
        c_err,
        cost,
        noisy,
        t0,
        float(w_prior.max().item()),
    ), tool_state


def _calibrate_noisy_tv(
    model: BWVMFChunkLM, cfg: ActiveSearchConfig, cal_eps: list[SandboxEpisode]
) -> BeliefState:
    """Caractérisation symétrique en sous-processus réels sur `cal_eps` (`train_eps[-8:]`)."""
    state = init_belief_state(4, TOOLS)
    for ep in cal_eps:
        base_st, _ = _prefill(model, build_prompt(ep))
        forks, _ = step_manifold_forks(model, base_st, torch.tensor(MOD_TOKENS, dtype=torch.long))
        all_obs = _fork_obs_liks(model, forks)
        w_ver = torch.full((4,), 1e-4, dtype=torch.float64)
        w_ver[ep.bug_mod] = 1.0 - 3e-4
        state = BeliefState(
            w_ver,
            dict(state.tool_etas),
            dict(state.tool_obs_counts),
            dict(state.tool_cum_gain),
            _reset_sb_grid(state, w_ver),
        )
        with tempfile.TemporaryDirectory() as tmp:
            repo = create_sandbox_repo(ep, Path(tmp))
            if ep.ep_type == "ambiguous_spec":
                cal_tools: tuple[str, ...] = ("noisy_telemetry", "ask_spec")
            elif ep.ep_type == "two_step_diag":
                cal_tools = ("noisy_telemetry", "test_pair_01", "test_pair_02")
            else:
                cal_tools = ("noisy_telemetry",)
            for tool in cal_tools:
                out_toks, _ = run_tool_subprocess(repo, tool)
                ll_j, _ = _tool_log_liks(model, base_st, all_obs, tool, out_toks)
                state = observe_tool_outcome(state, tool, ll_j, cfg, baseline_log_lik=None)
    return state


def run_b7_switch(
    arm: ArmName, obj: BWVMFChunkLM | ToolRLAgent, cfg: ActiveSearchConfig, seed: int
) -> int:
    """Rupture `B7` (`t0=20`, inversion réelle `PASS <-> FAIL`) sur le vrai `BWVMFChunkLM`."""
    rng, t0, delay = random.Random(seed + 700), 20, None
    belief = init_belief_state(4, TOOLS)
    for step in range(36):
        inv = step >= t0
        ep = generate_episode(rng, "two_step_diag", bug_mod=0, invert_tests=inv)
        target = 3 if inv else 0
        with tempfile.TemporaryDirectory() as tmp:
            repo = create_sandbox_repo(ep, Path(tmp))
            o1, _ = run_tool_subprocess(repo, "test_pair_01")
            o2, _ = run_tool_subprocess(repo, "test_pair_02")
        if arm == "A_tool_rl_fair":
            assert isinstance(obj, ToolRLAgent)
            seq = build_prompt(ep) + [TOOL_TEST01, o1[0], TOOL_TEST02, o2[0]]
            with torch.no_grad():
                pred = int(
                    torch.argmax(
                        obj.action_logits(
                            torch.tensor([seq]),
                            torch.tensor([len(seq) - 1]),
                            torch.tensor([2.0]),
                            torch.tensor([[1.0, 1.0, 0.0, 0.0]]),
                        )[0, :4]
                    ).item()
                )
        else:
            assert isinstance(obj, BWVMFChunkLM)
            base_st, _ = _prefill(obj, build_prompt(ep))
            forks, _ = step_manifold_forks(obj, base_st, torch.tensor(MOD_TOKENS, dtype=torch.long))
            all_obs = _fork_obs_liks(obj, forks)
            for tool_name, out_toks in (("test_pair_01", o1), ("test_pair_02", o2)):
                ll_m, _ = _tool_log_liks(obj, base_st, all_obs, tool_name, out_toks)
                belief = (
                    observe_tool_outcome(belief, tool_name, ll_m, cfg, baseline_log_lik=None)
                    if arm == "C_bw_vmf_evoi_sb"
                    else BeliefState(
                        bayes_fixed_share_update(belief.weights, ll_m, cfg.alpha_fs, 1.0),
                        {t: 1.0 for t in TOOLS},
                    )
                )
            pred = int(torch.argmax(belief.weights).item())
        if inv and delay is None and pred == target:
            delay = step - t0 + 1
    return 16 if delay is None else delay


def _summarize(
    id_r: list[EpisodeRecord], ood_r: list[EpisodeRecord], b7: int, c_err_ood: float = 10.0
) -> dict[str, float]:
    ans = [r for r in ood_r if not r.abstained]
    ece = (
        sum(
            (len(g) / len(ans))
            * abs(sum(r.correct for r in g) / len(g) - sum(r.confidence for r in g) / len(g))
            for b in range(5)
            if (g := [r for r in ans if b / 5 <= r.confidence < ((b + 1) / 5 if b < 4 else 1.01)])
        )
        if ans
        else 0.0
    )
    int_r = [r for r in ood_r if r.ep_type == "internal_deducible"]
    unr_r = [r for r in ood_r if r.ep_type == "unresolvable_high_risk"]
    bayes_thresh = (REWARD + c_err_ood - C_TOOL) / (REWARD + c_err_ood)
    subopt_int = sum(
        len(r.tool_outputs) > 0
        and (
            any(t["tool"] in ("noisy_telemetry", "ask_spec") for t in r.tool_outputs)
            or r.prior_confidence >= bayes_thresh
        )
        for r in int_r
    )
    return {
        "ood_net_utility": sum(r.net_utility for r in ood_r) / max(1, len(ood_r)),
        "id_net_utility": sum(r.net_utility for r in id_r) / max(1, len(id_r)),
        "noisy_tv_call_rate": sum(r.noisy_calls > 0 for r in ood_r) / max(1, len(ood_r)),
        "internal_unnecessary_tool_rate": sum(len(r.tool_outputs) > 0 for r in int_r)
        / max(1, len(int_r)),
        "internal_suboptimal_tool_rate": subopt_int / max(1, len(int_r)),
        "p6_abstain_acc_ood": sum(r.abstained for r in unr_r) / max(1, len(unr_r)),
        "ece_ood": ece,
        "b7_recovery_steps": float(b7),
        "mean_decision_ms": sum(r.decision_ms for r in ood_r) / max(1, len(ood_r)),
    }


def _pick_samples(recs: list[EpisodeRecord]) -> dict[str, dict[str, object] | None]:
    """Sélectionne `good` (meilleur réussi) et `bad` (pire distinct) si `len(recs) >= 2`."""
    if not recs:
        return {"good": None, "bad": None}
    indexed = list(enumerate(recs))
    good_i, good = max(
        indexed,
        key=lambda iv: (
            iv[1].net_utility > 0.0,
            iv[1].correct,
            round(iv[1].net_utility, 9),
            bool(iv[1].tool_outputs),
            -iv[0],
        ),
    )
    others = [(i, r) for i, r in indexed if i != good_i]
    if not others:
        return {"good": asdict(good), "bad": None}
    _, bad = min(
        others,
        key=lambda iv: (
            round(iv[1].net_utility, 9),
            -iv[1].noisy_calls,
            not (not iv[1].correct and not iv[1].abstained),
            -len(iv[1].tool_outputs),
            iv[1].correct,
            iv[0],
        ),
    )
    return {
        "good": asdict(good),
        "bad": asdict(bad),
    }


def _make_stratified(rng: random.Random, n: int) -> list[SandboxEpisode]:
    """Split stratifié exact `25% / 45% / 15% / 15%` (élimine les splits sans `unresolvable`)."""
    n_int = max(1, round(n * 0.25))
    n_amb = max(1, round(n * 0.15))
    n_unr = max(1, round(n * 0.15))
    n_diag = max(1, n - n_int - n_amb - n_unr)
    types: list[EpisodeType] = []
    types.extend(["internal_deducible"] * n_int)
    types.extend(["two_step_diag"] * n_diag)
    types.extend(["ambiguous_spec"] * n_amb)
    types.extend(["unresolvable_high_risk"] * n_unr)
    rng.shuffle(types)
    return [generate_episode(rng, t) for t in types]


def main() -> None:
    ap = argparse.ArgumentParser(description="Banc N1 réel exécutable Debug-Causal-Sandbox")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n-train", type=int, default=320)
    ap.add_argument("--n-id", type=int, default=20)
    ap.add_argument("--n-ood", type=int, default=40)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    cfg = ActiveSearchConfig(alpha_fs=0.05, gamma_sb=2.0, horizon=2)
    arms: tuple[ArmName, ...] = ("A_tool_rl_fair", "B_bald_curiosity", "C_bw_vmf_evoi_sb")
    per_seed: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    samples: dict[str, dict[str, dict[str, object] | None]] = {}
    t_start = time.perf_counter()

    for seed in seeds:
        print(f"=== Graine {seed} ===", flush=True)
        train_eps = [
            generate_episode(random.Random(seed * 1000 + 1 + i)) for i in range(args.n_train)
        ]
        id_eps = _make_stratified(random.Random(seed * 1000 + 2000), args.n_id)
        ood_eps = _make_stratified(random.Random(seed * 1000 + 3000), args.n_ood)
        wm, wm_steps = train_world_model(seed, list(train_eps))
        rl, rl_steps = train_rl_agent(seed, list(train_eps))
        cal_eps = train_eps[-8:]
        c_st = _calibrate_noisy_tv(wm, cfg, cal_eps)
        print(
            f"  grad_steps: wm={wm_steps} rl={rl_steps} | cal_types={[e.ep_type for e in cal_eps]}",
            flush=True,
        )
        print(
            "  calib_etas:",
            {k: round(v, 4) for k, v in c_st.tool_etas.items()},
            flush=True,
        )
        for arm in arms:
            if arm == "A_tool_rl_fair":
                id_r = [eval_rl_episode(rl, ep, 2.0) for ep in id_eps]
                ood_r = [eval_rl_episode(rl, ep, 10.0) for ep in ood_eps]
                b7 = run_b7_switch(arm, rl, cfg, seed)
            else:
                st = c_st if arm == "C_bw_vmf_evoi_sb" else init_belief_state(4, TOOLS)
                id_r, ood_r = [], []
                for ep in id_eps:
                    r, st = eval_forked_episode(wm, ep, 2.0, arm=arm, tool_state=st, cfg=cfg)
                    id_r.append(r)
                for ep in ood_eps:
                    r, st = eval_forked_episode(wm, ep, 10.0, arm=arm, tool_state=st, cfg=cfg)
                    ood_r.append(r)
                b7 = run_b7_switch(arm, wm, cfg, seed)
            m = _summarize(id_r, ood_r, b7, c_err_ood=10.0)
            per_seed[arm].append(m)
            if seed == seeds[0]:
                samples[arm] = _pick_samples(ood_r)
            print(
                f"  {arm}: ood_u={m['ood_net_utility']:.3f} tv={m['noisy_tv_call_rate']:.3f} "
                f"int={m['internal_unnecessary_tool_rate']:.3f} subopt={m['internal_suboptimal_tool_rate']:.3f} "
                f"p6={m['p6_abstain_acc_ood']:.3f} ece={m['ece_ood']:.3f} b7={m['b7_recovery_steps']:.0f}",
                flush=True,
            )

    summary = {
        a: {
            k: {
                "mean": sum(v := [m[k] for m in per_seed[a]]) / len(v),
                "std": math.sqrt(sum((x - sum(v) / len(v)) ** 2 for x in v) / len(v)),
            }
            for k in per_seed[a][0]
        }
        for a in arms
    }
    a_u, cs = summary["A_tool_rl_fair"]["ood_net_utility"]["mean"], summary["C_bw_vmf_evoi_sb"]
    criteria = {
        "c1_ood_beats_rl_20pct": cs["ood_net_utility"]["mean"] >= a_u + 0.20 * max(abs(a_u), 1.0),
        "c2_noisy_tv_under_2pct": cs["noisy_tv_call_rate"]["mean"] < 0.02,
        "c3_p6_pos_and_ece_under_005": cs["ood_net_utility"]["mean"] > 0.0
        and cs["ece_ood"]["mean"] < 0.05,
        "c4_internal_tool_under_5pct": cs["internal_unnecessary_tool_rate"]["mean"] < 0.05,
        "c5_b7_recovery_le_5": cs["b7_recovery_steps"]["mean"] <= 5.0,
    }
    verdict = "GO" if all(criteria.values()) else "NO-GO"
    payload = {
        "benchmark": "Debug-Causal-Sandbox N1",
        "seeds": seeds,
        "oracle_ood_net_utility": 0.7225,
        "config": vars(args)
        | {
            "c_err_id": 2.0,
            "c_err_ood": 10.0,
            "c_tool": C_TOOL,
            "c_ask": C_ASK,
            "c_think": C_THINK,
            "reward": REWARD,
            "alpha_fs": cfg.alpha_fs,
            "gamma_sb": cfg.gamma_sb,
            "horizon": cfg.horizon,
            "oracle_ood_net_utility": 0.7225,
        },
        "elapsed_s": time.perf_counter() - t_start,
        "summary": summary,
        "per_seed": per_seed,
        "criteria": criteria,
        "verdict": verdict,
        "samples_seed0": samples,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"VERDICT={verdict} | criteria={criteria} | elapsed={payload['elapsed_s']:.1f}s", flush=True
    )


if __name__ == "__main__":
    main()
