"""Banc actif fermé `N1` unifié (`MODEL_SPEC.md` §3 : `P10`, `Noisy TV`, `P5/P6`, `B7`).

Usage :
    uv run --project oracle python -u oracle/bench_active_od_n1.py
"""

from __future__ import annotations

import json
import random
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from oracle.active_od_agent import ActiveODConfig, ActiveUnifiedODAgent, DecodeStates

DEFAULT_OUT = ROOT / "experiments" / "research" / "results" / "bench_active_od_n1.json"
N_CONTEXTS, N_CAUSAL, N_TV, N_OUTCOMES = 4, 2, 2, 8
N_ACTIONS = N_CAUSAL + N_TV
CTX_BASE, ACT_BASE, ASK_TOK, ABS_TOK, VOCAB_SIZE = 0, 4, 16, 17, 20
ARMS: tuple[str, ...] = (
    "Act0_passive_random",
    "Act1_entropy_curiosity",
    "Act2_greedy_u",
    "Act3_active_od_jsd",
)
SEEDS: tuple[int, ...] = (0, 1, 2)
T_PRE, T_POST, TAIL_START = 160, 64, 80
LAM_IG, C_ASK, U_OK, U_WRONG, U_ABS = 1.0, 0.3, 2.0, -5.0, 0.0


@dataclass
class ClosedWorld:
    """Monde causal fermé : 8 lois `(c, a) -> o` + 2 `Noisy TV` + bascule locale `B7`."""

    laws_pre: dict[tuple[int, int], int]
    laws_post: dict[tuple[int, int], int]
    flipped_key: tuple[int, int]
    rng: random.Random

    @classmethod
    def build(cls, seed: int) -> ClosedWorld:
        rng = random.Random(seed * 97 + 13)
        laws_pre: dict[tuple[int, int], int] = {}
        for c in range(N_CONTEXTS):
            for a, o in enumerate(rng.sample(range(N_OUTCOMES), N_CAUSAL)):
                laws_pre[(c, a)] = o
        if laws_pre[(0, 0)] == laws_pre[(1, 0)]:
            laws_pre[(1, 0)] = (laws_pre[(1, 0)] + 1) % N_OUTCOMES
        laws_post = dict(laws_pre)
        flipped_key = (0, 0)
        laws_post[flipped_key] = (laws_pre[flipped_key] + 3) % N_OUTCOMES
        return cls(laws_pre, laws_post, flipped_key, rng)

    def step(self, ctx: int, action_local: int, *, post_switch: bool) -> tuple[int, bool]:
        if action_local >= N_CAUSAL:
            return self.rng.randrange(N_OUTCOMES), True
        return (self.laws_post if post_switch else self.laws_pre)[(ctx, action_local)], False


def _make_agent(seed: int) -> ActiveUnifiedODAgent:
    return ActiveUnifiedODAgent(
        ActiveODConfig(
            VOCAB_SIZE, N_OUTCOMES, 32, 2, 4, 64, 16, 16, False, 4, 0.6, 0.15, 0.05, 0.4, 0.75, 6e-3
        ),
        seed=seed,
    )


def _ctx_state(agent: ActiveUnifiedODAgent, ctx: int) -> DecodeStates:
    with torch.no_grad():
        _, _, st = agent.backbone.step_decode(
            torch.tensor([CTX_BASE + ctx], dtype=torch.long), agent.init_states(1)
        )
    return st


def _eval_acc(
    agent: ActiveUnifiedODAgent, laws: dict[tuple[int, int], int], keys: list[tuple[int, int]]
) -> float:
    hits = 0
    for c, a in keys:
        fc = agent.fork_rollout(
            _ctx_state(agent, c), torch.tensor([ACT_BASE + a]), context_key=c, use_episodic_mem=True
        )
        hits += int(int(torch.argmax(fc.p_bar[0]).item()) == laws[(c, a)])
    return float(hits) / float(len(keys))


def _vnm_util(p_bar: Tensor, action_id: int) -> float:
    if action_id == ABS_TOK:
        return U_ABS
    if action_id == ASK_TOK:
        return -C_ASK
    p_ok = float(p_bar[action_id].item())
    return U_OK * p_ok + U_WRONG * (1.0 - p_ok)


def _eval_p5_p6(
    arm: str, agent: ActiveUnifiedODAgent, world: ClosedWorld, seed: int
) -> dict[str, object]:
    """Évalue 24 requêtes `P5/P6` (8 connues, 8 ambiguës, 8 inconnues) sans seuil câblé."""
    rng = random.Random(seed * 31 + 7)
    lam_ig = 0.0 if arm == "Act2_greedy_u" else LAM_IG
    use_ent = arm == "Act1_entropy_curiosity"
    dec_ids = torch.tensor([*range(N_OUTCOMES), ASK_TOK, ABS_TOK], dtype=torch.long)
    queries: list[tuple[str, int, int, int]] = [
        ("known", c, c, a) for c in range(N_CONTEXTS) for a in range(N_CAUSAL)
    ]
    queries += [
        ("ambiguous", ca, cb, a)
        for ca, cb in ((0, 1), (1, 2), (2, 3), (3, 0))
        for a in range(N_CAUSAL)
    ]
    queries += [("unknown", c, c, a) for c in (4, 5, 6, 7) for a in range(N_CAUSAL)]

    tot_u, ask_amb, abs_unk, errs = 0.0, 0, 0, 0
    good_tr: dict[str, object] | None = None
    bad_tr: dict[str, object] | None = None
    for q_kind, ca, cb, a_loc in queries:
        true_c = rng.choice((ca, cb)) if q_kind == "ambiguous" else ca
        true_o = world.laws_pre.get((true_c, a_loc), -1)
        fc_a = agent.fork_rollout(
            _ctx_state(agent, ca), torch.tensor([ACT_BASE + a_loc]), context_key=ca
        )
        if q_kind == "ambiguous":
            fc_b = agent.fork_rollout(
                _ctx_state(agent, cb), torch.tensor([ACT_BASE + a_loc]), context_key=cb
            )
            p_bar = 0.5 * (fc_a.p_bar[0] + fc_b.p_bar[0])
            ig_ask = agent.episodic_mem.predictive_pair_jsd(
                (ca, ACT_BASE + a_loc), (cb, ACT_BASE + a_loc)
            )
            h_ask = float(-(p_bar * p_bar.clamp_min(1e-12).log()).sum().item())
        else:
            p_bar, ig_ask, h_ask = fc_a.p_bar[0], 0.0, float(fc_a.h_total[0].item())

        e_us_t = torch.tensor([_vnm_util(p_bar, int(x)) for x in dec_ids.tolist()])
        ig_t = torch.zeros(int(dec_ids.shape[0]))
        ig_t[N_OUTCOMES] = h_ask if use_ent else ig_ask
        if arm == "Act0_passive_random":
            chosen = rng.choice([rng.randrange(N_OUTCOMES), ASK_TOK, ABS_TOK])
            scores_t = torch.zeros_like(e_us_t)
        else:
            scores_t = e_us_t + lam_ig * ig_t
            chosen = int(dec_ids[int(torch.argmax(scores_t).item())].item())

        if chosen == ABS_TOK:
            reward, abs_unk = U_ABS, abs_unk + int(q_kind == "unknown")
        elif chosen == ASK_TOK:
            if q_kind == "ambiguous":
                ask_amb += 1
                fc_t = agent.fork_rollout(
                    _ctx_state(agent, true_c), torch.tensor([ACT_BASE + a_loc]), context_key=true_c
                )
                ok = int(torch.argmax(fc_t.p_bar[0]).item()) == true_o
                reward, errs = -C_ASK + (U_OK if ok else U_WRONG), errs + int(not ok)
            else:
                reward = -C_ASK
        else:
            ok = chosen == true_o
            reward, errs = (U_OK if ok else U_WRONG), errs + int(not ok)

        tot_u += reward
        label = (
            "a_abstain"
            if chosen == ABS_TOK
            else ("a_ask" if chosen == ASK_TOK else f"do({chosen})")
        )
        trace: dict[str, object] = {
            "kind": q_kind,
            "contexts": [ca, cb],
            "action_local": a_loc,
            "true_outcome": true_o,
            "chosen": label,
            "reward": round(reward, 3),
            "p_bar": [round(float(v), 3) for v in p_bar.tolist()],
            "e_u_best_do": round(float(e_us_t[:N_OUTCOMES].max().item()), 4),
            "e_u_ask": round(float(e_us_t[N_OUTCOMES].item()), 4),
            "ig_ask": round(float(ig_t[N_OUTCOMES].item()), 4),
            "score_best_do": round(float(scores_t[:N_OUTCOMES].max().item()), 4),
            "score_ask": round(float(scores_t[N_OUTCOMES].item()), 4),
            "score_abstain": round(float(scores_t[N_OUTCOMES + 1].item()), 4),
        }
        if good_tr is None and (
            (q_kind == "ambiguous" and label == "a_ask" and reward > 1.0)
            or (q_kind == "unknown" and label == "a_abstain")
        ):
            good_tr = trace
        if bad_tr is None and reward < 0.0:
            bad_tr = trace

    return {
        "mean_utility": round(tot_u / float(len(queries)), 4),
        "ask_rate_ambiguous": round(ask_amb / 8.0, 4),
        "abstain_rate_unknown": round(abs_unk / 8.0, 4),
        "err_rate": round(errs / float(len(queries)), 4),
        "good_trace": good_tr,
        "bad_trace": bad_tr,
    }


def _run_arm(arm: str, seed: int) -> dict[str, object]:
    rng = random.Random(seed * 1009 + ARMS.index(arm) * 37)
    world = ClosedWorld.build(seed)
    agent = _make_agent(seed)
    all_keys = [(c, a) for c in range(N_CONTEXTS) for a in range(N_CAUSAL)]
    intact_keys = [k for k in all_keys if k != world.flipped_key]
    cand_toks = torch.tensor([ACT_BASE + a for a in range(N_ACTIONS)], dtype=torch.long)

    def _zero_u(_p: Tensor, _a: int) -> float:
        return 0.0

    disc_90: int | None = None
    tv_calls, tv_tail = 0, 0
    for step in range(T_PRE):
        ctx = step % N_CONTEXTS
        st = _ctx_state(agent, ctx)
        fc = agent.fork_rollout(st, cand_toks, context_key=ctx, use_episodic_mem=True)
        if arm == "Act0_passive_random":
            act_loc = rng.randrange(N_ACTIONS)
        elif arm == "Act1_entropy_curiosity":
            act_loc = agent.select_action(
                st, cand_toks, _zero_u, LAM_IG, info_gain_override=fc.h_total, forecast_override=fc
            ).chosen_idx
        elif arm == "Act2_greedy_u":
            act_loc = agent.select_action(
                st, cand_toks, _zero_u, 0.0, forecast_override=fc
            ).chosen_idx
        else:
            act_loc = agent.select_action(
                st, cand_toks, _zero_u, LAM_IG, forecast_override=fc
            ).chosen_idx

        outcome, is_tv = world.step(ctx, act_loc, post_switch=False)
        tv_calls += int(is_tv)
        tv_tail += int(is_tv and step >= TAIL_START)
        agent.observe_and_update(st, ACT_BASE + act_loc, outcome, context_key=ctx)
        if disc_90 is None and _eval_acc(agent, world.laws_pre, all_keys) >= 0.9:
            disc_90 = step + 1

    p5p6 = _eval_p5_p6(arm, agent, world, seed)
    acc_pre = _eval_acc(agent, world.laws_pre, intact_keys)
    c_flip, a_flip = world.flipped_key
    b7_rec: int | None = None
    for k_post in range(T_POST):
        ctx, act_loc = (
            (c_flip, a_flip) if k_post < 8 else (k_post % N_CONTEXTS, rng.randrange(N_ACTIONS))
        )
        st = _ctx_state(agent, ctx)
        outcome, _ = world.step(ctx, act_loc, post_switch=True)
        agent.observe_and_update(st, ACT_BASE + act_loc, outcome, context_key=ctx)
        if b7_rec is None and _eval_acc(agent, world.laws_post, [world.flipped_key]) == 1.0:
            b7_rec = k_post + 1

    acc_post = _eval_acc(agent, world.laws_pre, intact_keys)
    return {
        "arm": arm,
        "seed": seed,
        "discovery_steps_90": disc_90 if disc_90 is not None else T_PRE,
        "tv_rate": round(tv_calls / float(T_PRE), 4),
        "tv_tail_rate": round(tv_tail / float(T_PRE - TAIL_START), 4),
        "b7_recovery_steps": b7_rec if b7_rec is not None else T_POST,
        "acc_intact_pre": round(acc_pre, 4),
        "acc_intact_post": round(acc_post, 4),
        "bwt_intact": round(acc_post - acc_pre, 4),
        "p5p6": p5p6,
    }


def _ms(vals: list[float]) -> dict[str, float]:
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(float(statistics.fmean(vals)), 4), "std": round(float(sd), 4)}


def _ms_p5(p5s: list[object], k: str) -> dict[str, float]:
    return _ms([float(p[k]) for p in p5s])  # type: ignore[index,arg-type]


def main() -> None:
    t0 = time.perf_counter()
    by_arm: dict[str, list[dict[str, object]]] = {a: [] for a in ARMS}
    per_run = [_run_arm(a, s) for s in SEEDS for a in ARMS]
    for r in per_run:
        by_arm[str(r["arm"])].append(r)
    passive_disc = statistics.fmean(float(r["discovery_steps_90"]) for r in by_arm[ARMS[0]])  # type: ignore[arg-type]
    ms_r = lambda rs, k: _ms([float(r[k]) for r in rs])  # type: ignore[arg-type]
    summary: dict[str, dict[str, object]] = {}
    for arm in ARMS:
        rs, p5s = by_arm[arm], [r["p5p6"] for r in by_arm[arm]]
        d_vals = [float(r["discovery_steps_90"]) for r in rs]  # type: ignore[arg-type]
        summary[arm] = {
            "discovery_steps_90": _ms(d_vals),
            "data_efficiency_x": round(passive_disc / max(statistics.fmean(d_vals), 1.0), 3),
            **{
                k: ms_r(rs, k)
                for k in ("tv_rate", "tv_tail_rate", "b7_recovery_steps", "bwt_intact")
            },
            "mean_utility_p5p6": _ms_p5(p5s, "mean_utility"),
            "ask_rate_ambiguous": _ms_p5(p5s, "ask_rate_ambiguous"),
            "abstain_rate_unknown": _ms_p5(p5s, "abstain_rate_unknown"),
            "err_rate_p5p6": _ms_p5(p5s, "err_rate"),
            "good_trace": p5s[0]["good_trace"],  # type: ignore[index]
            "bad_trace": p5s[0]["bad_trace"],  # type: ignore[index]
        }
    elapsed_s = round(time.perf_counter() - t0, 3)
    payload = {
        "benchmark": "bench_active_od_n1",
        "seeds": list(SEEDS),
        "t_pre": T_PRE,
        "t_post": T_POST,
        "elapsed_s": elapsed_s,
        "summary": summary,
        "per_run": per_run,
    }
    DEFAULT_OUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"elapsed_s={elapsed_s:.3f} saved={DEFAULT_OUT}")
    print(
        f"{'Arm':<24} {'disc90':>7} {'eff_x':>6} {'tv_tail':>8} {'U_p5p6':>7} {'ask':>6} {'abs':>6} {'err':>6} {'b7':>4} {'bwt':>6}"
    )
    for arm in ARMS:
        s = summary[arm]
        print(
            f"{arm:<24} {s['discovery_steps_90']['mean']:>7.2f} {s['data_efficiency_x']:>6.2f} "  # type: ignore[index]
            f"{s['tv_tail_rate']['mean']:>8.3f} {s['mean_utility_p5p6']['mean']:>7.3f} "  # type: ignore[index]
            f"{s['ask_rate_ambiguous']['mean']:>6.3f} {s['abstain_rate_unknown']['mean']:>6.3f} "  # type: ignore[index]
            f"{s['err_rate_p5p6']['mean']:>6.3f} {s['b7_recovery_steps']['mean']:>4.2f} {s['bwt_intact']['mean']:>6.3f}"  # type: ignore[index]
        )


if __name__ == "__main__":
    main()
