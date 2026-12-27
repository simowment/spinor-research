"""Banc unifié `N1` CPU (3 graines, 3 régimes) pour `ActiveGeodesicField`.

Régime 1 : généralisation sur `N=256` états (`75%` `Noisy TV`, `12.5%` redondant,
           `12.5%` structuré), exploration épistémique pure séparée de l'exploitation
           `P5/P6` (`agent.select_action`), causalité `X->Y` vs `Y->X` face à un vrai
           témoin passif observationnel, OOD `a_abstain`, `a_ask` et `B7`.
Régime 2 : recherche arborescente `O(1)` multi-épisodes `H=3` (`5^3=125` chemins,
           `T_ep=25`, budget `B=25` par épisode, zéro pré-mémorisation du but ni jalon),
           comparant `Greedy_H1`, `UniformRandomSearch`, `BestFirst_NoEVOI`,
           `BestFirst_Entropy` et `O1_EVOI_TreeSearch`, + comparaison KV-cache `O(L)`.
Régime 3 : sélection active de données sur vraie prose `FineWeb-2 FR` (`[355:359 Mo]`)
           polluée par du bruit *in-vocab* (unigrammes FR exacts, zéro plage `128..255`)
           et du boilerplate répété, `u_mean` strictement renormalisé, temps mural égal
           incluant scoring et modèle de référence `RHO-Loss`.

Exécution :
    uv run --project oracle python -u oracle/bench_active_geodesic_n1.py
"""

from __future__ import annotations

import heapq
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle.active_geodesic_field import (
    ActiveGeodesicField,
    GeodesicConfig,
    GeodesicLaplaceHead,
    _slice_state,
)
from oracle.unified_od_lm import UnifiedODConfig, UnifiedODLM

SEEDS: tuple[int, ...] = (0, 1, 2)
OUT_JSON = Path("experiments/research/results/bench_active_geodesic_n1.json")
FR_CORPUS = Path("data/train_multidomain/general_fr.txt")
FR_TRAIN_START = 355_000_000
FR_TRAIN_LEN = 1_000_000
FR_REF_START = 357_000_000
FR_REF_LEN = 200_000
FR_VAL_START = 358_000_000
FR_VAL_LEN = 50_000


def _utility_matrix(v_out: int, u_ok: float = 2.0, u_wrong: float = -5.0) -> Tensor:
    """Construit `[V+1, V]` : `do(0..V-1)` + `a_abstain` (`0.0`)."""
    u = torch.full((v_out + 1, v_out), u_wrong, dtype=torch.float32)
    u[torch.arange(v_out), torch.arange(v_out)] = u_ok
    u[v_out].zero_()
    return u


def _mean_std(vals: list[float]) -> dict[str, float]:
    n = max(1, len(vals))
    m = sum(vals) / n
    var = sum((x - m) ** 2 for x in vals) / max(1, n - 1) if n > 1 else 0.0
    return {"mean": round(m, 4), "std": round(math.sqrt(var), 4)}


def _kv_cache_bytes(seq_len: int, n_layers: int, d_model: int, elem_size: int = 4) -> int:
    """Taille mémoire exacte (octets) d'un KV-cache Transformer `O(L)`."""
    return 2 * n_layers * seq_len * d_model * elem_size


def _build_regime1_world(seed: int) -> dict[str, Any]:
    """Construit `N=256` états sphériques : 8 lois (32), redondant (32), 12 `Noisy TV` (192)."""
    d_in, v_out = 32, 8
    gen = torch.Generator().manual_seed(seed * 97 + 13)
    basis, _ = torch.linalg.qr(torch.randn((d_in, 22), generator=gen))
    perm = torch.randperm(v_out, generator=gen).tolist()
    feats: list[Tensor] = []
    labels: list[int] = []
    kind: list[str] = []
    ho_feats: list[Tensor] = []
    ho_labels: list[int] = []
    for c in range(8):
        for j in range(6):
            u = F.normalize(basis[:, c] + 0.04 * torch.randn((d_in,), generator=gen), dim=-1)
            if j < 4:
                feats.append(u)
                labels.append(perm[c])
                kind.append("structured")
            else:
                ho_feats.append(u)
                ho_labels.append(perm[c])
    # 32 quasi-copies redondantes du cluster 0 (12.5%).
    for _ in range(32):
        u = F.normalize(basis[:, 0] + 0.01 * torch.randn((d_in,), generator=gen), dim=-1)
        feats.append(u)
        labels.append(perm[0])
        kind.append("redundant")
    # 12 clusters Noisy TV x 16 états = 192 (75.0% Noisy TV, 87.5% TV+redondant).
    for tv in range(12):
        for _ in range(16):
            u = F.normalize(basis[:, 8 + tv] + 0.04 * torch.randn((d_in,), generator=gen), dim=-1)
            feats.append(u)
            labels.append(-1)
            kind.append("noisy_tv")
    ood_feats = [
        F.normalize(basis[:, 20] + 0.06 * torch.randn((d_in,), generator=gen), dim=-1)
        for _ in range(8)
    ]
    return {
        "d_in": d_in,
        "v_out": v_out,
        "perm": perm,
        "q_feats": torch.stack(feats),
        "q_labels": labels,
        "q_kind": kind,
        "ho_feats": torch.stack(ho_feats),
        "ho_labels": ho_labels,
        "ood_feats": torch.stack(ood_feats),
    }


def _eval_heldout_acc(
    head: GeodesicLaplaceHead, ho_feats: Tensor, ho_labels: list[int], skip_c: int | None = None
) -> float:
    p_bar = head.predict(ho_feats)[1]
    preds = p_bar.argmax(dim=-1).tolist()
    ok = tot = 0
    for i, y in enumerate(ho_labels):
        if skip_c is not None and i // 2 == skip_c:
            continue
        tot += 1
        ok += int(preds[i] == y)
    return ok / max(1, tot)


def _eval_p5p6_and_b7(agent: ActiveGeodesicField, world: dict[str, Any]) -> dict[str, Any]:
    """Évalue `P5/P6` exclusivement via `agent.select_action` + rupture locale `B7`."""
    head = agent.geodesic
    v_out = int(world["v_out"])
    u_mat = _utility_matrix(v_out, 2.0, -5.0)
    u_ask_mat = torch.cat((u_mat, torch.full((1, v_out), -0.3, dtype=torch.float32)), dim=0)

    # Abstention OOD via agent.select_action (zéro bypass, zéro if/else).
    ood_abstain = 0
    ood_pk, ood_pbar = head.predict(world["ood_feats"])[:2]
    ood_trace: dict[str, Any] = {}
    u_sum = 0.0
    n_tot = 0
    for i in range(int(ood_pbar.shape[0])):
        dec, eu, _, _ = agent.select_action(ood_pk[i], ood_pbar[i], u_mat, lam_evoi=0.0)
        ood_abstain += int(dec == v_out)
        u_sum += 0.0 if dec == v_out else -5.0
        n_tot += 1
        if i == 0:
            ood_trace = {
                "type": "ood",
                "dec": "a_abstain" if dec == v_out else f"do({dec})",
                "max_p": round(float(ood_pbar[i].max().item()), 3),
                "eu_best_do": round(float(eu[:v_out].max().item()), 3),
                "eu_abstain": 0.0,
            }

    # Ambiguïté (paire équiprobable c_a / c_b) : passe par agent.select_action + evoi_bonus.
    ask_ok = 0
    ask_trace: dict[str, Any] = {}
    for i in range(4):
        ca, cb = 2 * i, 2 * i + 1
        pa = head.predict(world["ho_feats"][2 * ca])[1]
        pb = head.predict(world["ho_feats"][2 * cb])[1]
        p_mix = 0.5 * (pa + pb)
        pk_mix = torch.stack((pa, pb), dim=0)
        evoi_ask = float(head.compute_evoi(pk_mix, p_mix, u_mat).item())
        ev_bonus = torch.zeros((v_out + 2,), dtype=torch.float32)
        ev_bonus[v_out + 1] = evoi_ask
        dec, eu, _, scores = agent.select_action(
            pk_mix, p_mix, u_ask_mat, lam_evoi=1.0, evoi_bonus=ev_bonus
        )
        true_y = int(world["perm"][ca])
        if dec == v_out + 1:
            ask_ok += 1
            rew = -0.3 + (2.0 if int(pa.argmax().item()) == true_y else -5.0)
        elif dec == v_out:
            rew = 0.0
        else:
            rew = 2.0 if dec == true_y else -5.0
        u_sum += rew
        n_tot += 1
        if i == 0:
            ask_trace = {
                "type": "ambiguous",
                "pair": [ca, cb],
                "dec": "a_ask"
                if dec == v_out + 1
                else ("a_abstain" if dec == v_out else f"do({dec})"),
                "evoi_ask": round(evoi_ask, 3),
                "score_ask": round(float(scores[v_out + 1].item()), 3),
                "eu_abstain": 0.0,
                "eu_best_do": round(float(eu[:v_out].max().item()), 3),
                "reward": round(rew, 3),
            }

    # États connus held-out via agent.select_action.
    ho_pk, ho_pbar = head.predict(world["ho_feats"])[:2]
    for i in range(0, 16, 2):
        dec, _, _, _ = agent.select_action(ho_pk[i], ho_pbar[i], u_mat, lam_evoi=0.0)
        u_sum += 0.0 if dec == v_out else (2.0 if dec == int(world["ho_labels"][i]) else -5.0)
        n_tot += 1

    # Rupture locale B7 sur le cluster 3.
    intact_pre = _eval_heldout_acc(head, world["ho_feats"], world["ho_labels"], skip_c=3)
    new_y = (int(world["perm"][3]) + 4) % v_out
    idx_c3 = 3 * 4
    rec = 11
    for st in range(1, 11):
        head.update_online(world["q_feats"][idx_c3], new_y, alpha_fs=0.05, q_shift=10.0)
        p_ho3 = head.predict(world["ho_feats"][6:8])[1].argmax(dim=-1).tolist()
        if rec == 11 and all(p == new_y for p in p_ho3):
            rec = st
    intact_post = _eval_heldout_acc(head, world["ho_feats"], world["ho_labels"], skip_c=3)
    return {
        "ood_abstain_rate": ood_abstain / 8.0,
        "ask_ambiguous_rate": ask_ok / 4.0,
        "u_p5p6": u_sum / max(1, n_tot),
        "b7_recovery_steps": float(rec),
        "bwt_intact": intact_post - intact_pre,
        "ood_trace": ood_trace,
        "ask_trace": ask_trace,
    }


def _eval_causal_orientation(seed: int) -> dict[str, float]:
    """Orientation causale `X->Y` vs `Y->X` : intervention active vs vrai témoin passif.

    Pour une bijection `f` et `X` uniforme, la jointe observationnelle `P(X, Y)` est
    symétrique (`H(Y|X) == H(X|Y) == 0`), donc le témoin passif ne peut orienter que
    par chance (`~0.50`), tandis que `do(X)` vs `do(Y)` lève l'ambiguïté exactement.
    """
    gen = torch.Generator().manual_seed(seed * 31 + 501)
    v_out, d_in = 4, 16
    basis, _ = torch.linalg.qr(torch.randn((d_in, 2 * v_out), generator=gen))
    n_worlds = 16
    active_ok = 0
    passive_ok = 0
    for i in range(n_worlds):
        x_to_y = bool(int(torch.randint(0, 2, (1,), generator=gen).item()) == 1)
        f_map = torch.randperm(v_out, generator=gen).tolist()
        f_inv = [0] * v_out
        for x_val, y_val in enumerate(f_map):
            f_inv[y_val] = x_val

        # Bras actif : interventions do(X=v) et do(Y=v) sur deux têtes GeodesicLaplaceHead.
        h_xy = GeodesicLaplaceHead(d_in, v_out, rff_dim=128, ell=0.55, lam_0=0.50, seed=seed + i)
        h_yx = GeodesicLaplaceHead(d_in, v_out, rff_dim=128, ell=0.55, lam_0=0.50, seed=seed + i)
        for t in range(12):
            v = t % v_out
            y_obs = f_map[v] if x_to_y else int(torch.randint(0, v_out, (1,), generator=gen).item())
            h_xy.update_online(basis[:, v], y_obs, q_shift=0.0)
            x_obs = (
                f_map[v]
                if (not x_to_y)
                else int(torch.randint(0, v_out, (1,), generator=gen).item())
            )
            h_yx.update_online(basis[:, v_out + v], x_obs, q_shift=0.0)
        ent_xy = float(h_xy.predict(basis[:, :v_out].T)[2].mean().item())
        ent_yx = float(h_yx.predict(basis[:, v_out:].T)[2].mean().item())
        active_ok += int((ent_xy < ent_yx) == x_to_y)

        # Vrai témoin passif observationnel : tirages (X, Y) depuis la même jointe P(X, Y).
        p_xy = GeodesicLaplaceHead(d_in, v_out, rff_dim=128, ell=0.55, lam_0=0.50, seed=seed + i)
        p_yx = GeodesicLaplaceHead(d_in, v_out, rff_dim=128, ell=0.55, lam_0=0.50, seed=seed + i)
        for _ in range(12):
            root = int(torch.randint(0, v_out, (1,), generator=gen).item())
            if x_to_y:
                xv, yv = root, f_map[root]
            else:
                yv, xv = root, f_inv[root]
            p_xy.update_online(basis[:, xv], yv, q_shift=0.0)
            p_yx.update_online(basis[:, v_out + yv], xv, q_shift=0.0)
        pent_xy = float(p_xy.predict(basis[:, :v_out].T)[2].mean().item())
        pent_yx = float(p_yx.predict(basis[:, v_out:].T)[2].mean().item())
        # Rupture de symétrie exacte aléatoire si égalité stricte.
        pred_xy = (
            pent_xy < pent_yx
            if abs(pent_xy - pent_yx) > 1e-6
            else bool(int(torch.randint(0, 2, (1,), generator=gen).item()) == 1)
        )
        passive_ok += int(pred_xy == x_to_y)

    return {"active": active_ok / float(n_worlds), "passive": passive_ok / float(n_worlds)}


def _run_regime1_arm(arm: str, seed: int, budget: int = 80) -> dict[str, Any]:
    world = _build_regime1_world(seed)
    n_q = int(world["q_feats"].shape[0])
    d_in = int(world["d_in"])
    v_out = int(world["v_out"])
    cfg = GeodesicConfig(
        vocab_size=16,
        out_vocab_size=v_out,
        d_model=d_in // 2,
        n_layers=2,
        n_heads=4,
        d_ff=32,
        d_sphere=8,
        rff_dim=512,
        ell=0.65,
        lam_0=0.50,
        n_probes=16,
        eta_laplace=1.0,
        alpha_fs=0.05,
        q_shift=10.0,
    )
    agent = ActiveGeodesicField(cfg, seed=seed + 17)
    head = agent.geodesic
    u_mat = _utility_matrix(v_out)
    gen = torch.Generator().manual_seed(seed * 53 + 7)
    last_loss = torch.full((n_q,), 2.5, dtype=torch.float32)
    steps_85 = budget + 1
    tv_tail_exp = red_cnt = 0

    # Phase A : exploration épistémique PURE (zéro eu_best mélangé !).
    for t in range(budget):
        if arm == "PassiveRandom":
            idx = int(torch.randint(0, n_q, (1,), generator=gen).item())
        elif arm == "EntropyCuriosity":
            scores = head.predict(world["q_feats"])[2]
            idx = int(torch.argmax(scores + 1e-5 * torch.rand((n_q,), generator=gen)).item())
        elif arm == "LossGreedy":
            idx = int(torch.argmax(last_loss + 1e-5 * torch.rand((n_q,), generator=gen)).item())
        else:
            scores = head.predict(world["q_feats"])[4]  # BALD pur (H_tot - H_alea)
            idx = int(torch.argmax(scores + 1e-5 * torch.rand((n_q,), generator=gen)).item())
        kind = str(world["q_kind"][idx])
        if t >= budget // 2 and kind == "noisy_tv":
            tv_tail_exp += 1
        if kind == "redundant":
            red_cnt += 1
        y = (
            int(torch.randint(0, v_out, (1,), generator=gen).item())
            if kind == "noisy_tv"
            else int(world["q_labels"][idx])
        )
        p_pre = float(head.predict(world["q_feats"][idx])[1][y].clamp_min(1e-6).item())
        last_loss[idx] = -math.log(p_pre)
        head.update_online(world["q_feats"][idx], y, alpha_fs=0.05, q_shift=10.0)
        if (
            steps_85 > budget
            and _eval_heldout_acc(head, world["ho_feats"], world["ho_labels"]) >= 0.85
        ):
            steps_85 = t + 1

    held_acc = _eval_heldout_acc(head, world["ho_feats"], world["ho_labels"])

    # Phase B : boucle fermée décisionnelle (40 pas) : EVOI vs H_tot vs aléatoire.
    # Sur Noisy TV convergé, EVOI == 0 et E[U] < 0 => ActiveGeodesicField s'en détourne.
    tv_cl = 0
    n_cl = 40
    for _ in range(n_cl):
        pk_q, pb_q, h_q = head.predict(world["q_feats"])[:3]
        eu_q = (pb_q @ u_mat.T).max(dim=-1).values
        if arm == "PassiveRandom":
            c_idx = int(torch.randint(0, n_q, (1,), generator=gen).item())
        elif arm == "EntropyCuriosity":
            c_idx = int(
                torch.argmax(eu_q + 6.0 * h_q + 1e-5 * torch.rand((n_q,), generator=gen)).item()
            )
        elif arm == "LossGreedy":
            c_idx = int(torch.argmax(last_loss + 1e-5 * torch.rand((n_q,), generator=gen)).item())
        else:
            evoi_q = head.compute_evoi(pk_q, pb_q, u_mat)
            c_idx = int(
                torch.argmax(eu_q + 6.0 * evoi_q + 1e-5 * torch.rand((n_q,), generator=gen)).item()
            )
        if str(world["q_kind"][c_idx]) == "noisy_tv":
            tv_cl += 1

    p56 = _eval_p5p6_and_b7(agent, world)
    caus = _eval_causal_orientation(seed)
    return {
        "heldout_acc_final": held_acc,
        "steps_to_85pct_heldout": float(steps_85),
        "tv_tail_explore": tv_tail_exp / max(1, budget // 2),
        "tv_tail_closed_loop": tv_cl / float(n_cl),
        "redundant_rate": red_cnt / float(budget),
        "causal_orient_acc": caus["active"] if arm == "ActiveGeodesicField" else caus["passive"],
        **p56,
    }


def _eval_p5p6_mastered(seed: int, obs_per_cluster: int = 10) -> dict[str, Any]:
    """Sonde `P5/P6` calibrée après `10` obs/cluster (strictement via `agent.select_action`)."""
    world = _build_regime1_world(seed)
    cfg = GeodesicConfig(
        vocab_size=16,
        out_vocab_size=int(world["v_out"]),
        d_model=int(world["d_in"]) // 2,
        n_layers=2,
        n_heads=4,
        d_ff=32,
        d_sphere=8,
        rff_dim=512,
        ell=0.65,
        lam_0=0.50,
        n_probes=16,
        eta_laplace=1.0,
        alpha_fs=0.05,
        q_shift=10.0,
    )
    agent = ActiveGeodesicField(cfg, seed=seed + 17)
    for c in range(8):
        for j in range(obs_per_cluster):
            agent.geodesic.update_online(
                world["q_feats"][4 * c + (j % 4)],
                int(world["perm"][c]),
                alpha_fs=0.05,
                q_shift=10.0,
            )
    return _eval_p5p6_and_b7(agent, world)


def _best_first_entropy(
    agent: ActiveGeodesicField,
    states: Any,
    cands: Tensor,
    depth: int,
    budget: int,
    u_mat: Tensor,
    lam_ent: float,
) -> tuple[int, ...]:
    """Best-first `O(1)` guidé par `E[U] + lam * H_tot` (témoin attiré par `Noisy TV`)."""
    pq: list[tuple[float, int, tuple[int, ...], Any]] = [(0.0, 0, (), states)]
    ctr = exp = 0
    best: tuple[float, tuple[int, ...]] | None = None
    while pq and exp < budget:
        _, _, seq, node = heapq.heappop(pq)
        if len(seq) >= depth:
            continue
        sa = cands[: min(int(cands.shape[0]), budget - exp)]
        fc = agent.fork_rollout_multi(node, sa, u_mat, lam_evoi=0.0)
        exp += int(sa.shape[0])
        h_tot = -(fc.p_bar * fc.p_bar.clamp_min(1e-12).log()).sum(dim=-1)
        scores = fc.expected_utilities + lam_ent * h_tot
        for i in range(int(sa.shape[0])):
            cs = (*seq, int(sa[i].item()))
            sc = float(scores[i].item())
            if len(cs) == depth:
                if best is None or sc > best[0]:
                    best = (sc, cs)
            else:
                ctr += 1
                heapq.heappush(pq, (-sc, ctr, cs, _slice_state(fc.next_states, i)))
    return best[1] if best is not None else (int(cands[0].item()),) * depth


def _run_regime2_planner(mode: str, seed: int, n_ep: int = 25, budget: int = 25) -> dict[str, Any]:
    """Exécute `T_ep=25` épisodes `H=3` (`5^3=125`) sans pré-mémorisation de `goal`."""
    lam_explore = 10.0
    cfg = GeodesicConfig(
        vocab_size=6,
        out_vocab_size=6,
        d_model=24,
        n_layers=2,
        n_heads=4,
        d_ff=48,
        d_sphere=12,
        chunk_size=8,
        use_conv=True,
        alpha_x0=0.35,
        rff_dim=512,
        ell=0.18,
        lam_0=0.40,
        n_probes=16,
    )
    agent = ActiveGeodesicField(cfg, seed=seed + 31)
    agent.eval()
    cands = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    gen = torch.Generator().manual_seed(seed * 41 + 99)
    goal = tuple(int(x) for x in torch.randint(1, 6, (3,), generator=gen).tolist())
    trap_first = (goal[0] % 5) + 1
    tv_first = ((goal[0] + 1) % 5) + 1
    u_mat = torch.full((7, 6), -0.5, dtype=torch.float32)
    u_mat[0, 0] = 2.0
    u_mat[1, 1] = 0.5
    u_mat[6].zero_()
    tv_choices = (2, 4, 5)

    def _env_outcome(seq: tuple[int, ...]) -> tuple[int, float]:
        if seq[0] == trap_first:
            return 1, 0.5
        if seq[0] == tv_first:
            return tv_choices[int(torch.randint(0, 3, (1,), generator=gen).item())], -0.5
        if len(seq) >= 2 and seq[0] == goal[0] and seq[1] == goal[1]:
            return 0, 2.0
        return 3, -0.5

    # Connaissance initiale UNIQUEMENT du piège (+0.5) et du bruit TV (zéro fuite sur goal).
    st0 = agent.init_states(1)
    with torch.no_grad():
        _, st0 = agent.encode_step(torch.tensor([0]), st0)
        for k_i in range(6):
            u_t1, _ = agent.encode_step(torch.tensor([trap_first]), st0)
            agent.geodesic.update_online(u_t1[0], 1, q_shift=0.0)
            u_v1, _ = agent.encode_step(torch.tensor([tv_first]), st0)
            agent.geodesic.update_online(u_v1[0], tv_choices[k_i % 3], q_shift=0.0)

    state_bytes_t0 = agent.tree_search_o1(
        st0, cands, depth=3, budget_expansions=budget, utility_matrix=u_mat, lam_evoi=lam_explore
    ).state_bytes_per_node
    st_long = st0
    with torch.no_grad():
        for t in range(40):
            _, st_long = agent.encode_step(torch.tensor([t % 6]), st_long)
    state_bytes_t40 = agent.tree_search_o1(
        st_long,
        cands,
        depth=3,
        budget_expansions=budget,
        utility_matrix=u_mat,
        lam_evoi=lam_explore,
    ).state_bytes_per_node

    rewards: list[float] = []
    first_ep = n_ep + 1
    found = 0
    for ep in range(n_ep):
        if mode == "O1_EVOI_TreeSearch":
            seq = agent.tree_search_o1(
                st0,
                cands,
                depth=3,
                budget_expansions=budget,
                utility_matrix=u_mat,
                lam_evoi=lam_explore,
            ).best_seq
        elif mode == "BestFirst_NoEVOI":
            seq = agent.tree_search_o1(
                st0, cands, depth=3, budget_expansions=budget, utility_matrix=u_mat, lam_evoi=0.0
            ).best_seq
        elif mode == "BestFirst_Entropy":
            seq = _best_first_entropy(agent, st0, cands, 3, budget, u_mat, lam_explore)
        elif mode == "Greedy_H1":
            sq: list[int] = []
            cur = st0
            for _ in range(3):
                fc = agent.fork_rollout_multi(cur, cands, u_mat, lam_evoi=0.0)
                bi = int(torch.argmax(fc.expected_utilities).item())
                sq.append(int(cands[bi].item()))
                _, cur = agent.encode_step(cands[bi : bi + 1], cur)
            seq = tuple(sq)
        else:
            seqs = torch.randint(1, 6, (budget // 3, 3), generator=gen, dtype=torch.long)
            fc = agent.fork_rollout_multi(st0, seqs, u_mat, lam_evoi=0.0)
            best_r = int(torch.argmax(fc.scores).item())
            seq = tuple(int(x) for x in seqs[best_r].tolist())

        y_leaf, rew = _env_outcome(seq)
        rewards.append(rew)
        if rew == 2.0 and found == 0:
            found = 1
            first_ep = ep + 1

        cur = st0
        with torch.no_grad():
            for d_i, tok in enumerate(seq):
                u_t, cur = agent.encode_step(torch.tensor([tok]), cur)
                if d_i == 2:
                    agent.geodesic.update_online(u_t[0], y_leaf, q_shift=0.0)

    return {
        "goal_prefix": [goal[0], goal[1]],
        "trap_first": trap_first,
        "tv_first": tv_first,
        "goal_found": float(found),
        "first_goal_ep": float(first_ep),
        "mean_reward": sum(rewards) / len(rewards),
        "final5_reward": sum(rewards[-5:]) / 5.0,
        "state_bytes_t0": state_bytes_t0,
        "state_bytes_t40": state_bytes_t40,
        "kv_cache_1k_bytes": _kv_cache_bytes(1024, cfg.n_layers, cfg.d_model),
        "kv_cache_4k_bytes": _kv_cache_bytes(4096, cfg.n_layers, cfg.d_model),
        "kv_cache_32k_bytes": _kv_cache_bytes(32768, cfg.n_layers, cfg.d_model),
    }


def _read_corpus_slice(offset: int, length: int) -> bytes:
    with FR_CORPUS.open("rb") as fh:
        fh.seek(offset)
        return fh.read(length)


def _load_regime3_pool(seed: int) -> tuple[Tensor, list[str], Tensor, Tensor]:
    """Charge `FineWeb-2 FR [355:359 Mo]` + boilerplate + bruit *in-vocab* unigramme exact."""
    tr_bytes = _read_corpus_slice(FR_TRAIN_START, FR_TRAIN_LEN)
    ref_bytes = _read_corpus_slice(FR_REF_START, FR_REF_LEN)
    va_bytes = _read_corpus_slice(FR_VAL_START, FR_VAL_LEN)
    win = 33
    gen = torch.Generator().manual_seed(seed * 71 + 19)

    # Distribution unigramme empirique exacte de tr_bytes (aucune plage 128..255 !).
    counts = torch.bincount(torch.tensor(list(tr_bytes), dtype=torch.long), minlength=256).float()
    p_unigram = counts / counts.sum().clamp_min(1.0)

    va_wins = [
        torch.tensor(list(va_bytes[i : i + win]), dtype=torch.long)
        for i in range(0, len(va_bytes) - win, 128)
    ][:64]
    ref_wins = [
        torch.tensor(list(ref_bytes[i : i + win]), dtype=torch.long)
        for i in range(0, len(ref_bytes) - win, 256)
    ][:128]

    pool_w: list[Tensor] = []
    pool_kind: list[str] = []
    # 72 fenêtres propres FR (30%).
    for _ in range(72):
        off = int(torch.randint(0, len(tr_bytes) - win, (1,), generator=gen).item())
        pool_w.append(torch.tensor(list(tr_bytes[off : off + win]), dtype=torch.long))
        pool_kind.append("clean_fr")
    # 72 doublons boilerplate FR (30%, 3 motifs x 24).
    templates = [
        b"Copyright 2025 Mentions legales CGU Cookies Politique de confidentialite.",
        b"Abonnez-vous a notre newsletter quotidienne gratuitement des maintenant ! ",
        b"Accueil | Contact | Plan du site | Recherche | Connexion | Inscription  ",
    ]
    for i in range(72):
        tpl = templates[i % len(templates)][:win]
        pool_w.append(torch.tensor(list(tpl), dtype=torch.long))
        pool_kind.append("boilerplate")
    # 96 fenêtres bruit *in-vocab* (40%, marginale octets identique à FineWeb-2 FR).
    for _ in range(96):
        rnd = torch.multinomial(p_unigram, win, replacement=True, generator=gen).to(torch.long)
        pool_w.append(rnd)
        pool_kind.append("noise_invocab")

    perm = torch.randperm(len(pool_w), generator=gen).tolist()
    return (
        torch.stack([pool_w[i] for i in perm]),
        [pool_kind[i] for i in perm],
        torch.stack(va_wins),
        torch.stack(ref_wins),
    )


def _eval_val_bpc(model: UnifiedODLM, val_w: Tensor) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(val_w[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, 256), val_w[:, 1:].reshape(-1))
    return float(loss.item() / math.log(2.0))


def _train_step(model: UnifiedODLM, opt: torch.optim.Optimizer, batch: Tensor) -> None:
    model.train()
    opt.zero_grad(set_to_none=True)
    lg = model(batch[:, :-1])
    loss = F.cross_entropy(lg.reshape(-1, 256), batch[:, 1:].reshape(-1))
    torch.autograd.backward((loss,))
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    opt.step()


def _train_ref_model(seed: int, ref_w: Tensor, n_steps: int = 24) -> UnifiedODLM:
    """Entraîne un petit modèle de référence `L_ref` sur le shard propre disjoint."""
    u_cfg = UnifiedODConfig(
        256, 48, 2, 1, 4, 96, 16, chunk_size=16, use_triton=False, use_conv=False
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 701)
        ref = UnifiedODLM(u_cfg)
    opt = torch.optim.AdamW(ref.parameters(), lr=4e-3)
    gen = torch.Generator().manual_seed(seed * 19 + 3)
    n_ref = int(ref_w.shape[0])
    for _ in range(n_steps):
        idx = torch.randint(0, n_ref, (8,), generator=gen).tolist()
        _train_step(ref, opt, ref_w[idx])
    ref.eval()
    return ref


def _run_regime3_arm(
    arm: str,
    seed: int,
    pool_w: Tensor,
    pool_kind: list[str],
    val_w: Tensor,
    ref_w: Tensor,
    *,
    iso_wall_s: float | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = GeodesicConfig(
        vocab_size=256,
        out_vocab_size=256,
        d_model=48,
        n_layers=2,
        n_heads=4,
        d_ff=96,
        d_sphere=16,
        chunk_size=16,
        use_conv=False,
        rff_dim=128,
        ell=0.45,
        lam_0=0.50,
        n_probes=16,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 101)
        agent = ActiveGeodesicField(cfg, seed=seed + 101)
    model = agent.backbone
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    # Le coût mural de ref_model est INCLUS dans le chronomètre de AGF_ReducibleIG.
    ref_model: UnifiedODLM | None = None
    ref_train_s = 0.0
    if arm == "AGF_ReducibleIG":
        t_ref = time.perf_counter()
        ref_model = _train_ref_model(seed, ref_w, n_steps=24)
        ref_train_s = time.perf_counter() - t_ref

    gen = torch.Generator().manual_seed(seed * 29 + 5)
    n_pool, n_warm, n_steps, k_sel, k_cand = int(pool_w.shape[0]), 12, 60, 4, 16
    clean_idx = [i for i, k in enumerate(pool_kind) if k == "clean_fr"]
    cnt = {"clean_fr": 0, "boilerplate": 0, "noise_invocab": 0}
    score_by_kind: dict[str, list[float]] = {
        "clean_fr": [],
        "boilerplate": [],
        "noise_invocab": [],
    }

    for _ in range(n_warm):
        wb = pool_w[torch.randint(0, n_pool, (k_sel,), generator=gen).tolist()]
        _train_step(model, opt, wb)

    steps_done = 0
    while True:
        if iso_wall_s is not None:
            if (time.perf_counter() - t0) >= iso_wall_s:
                break
        elif steps_done >= n_steps:
            break

        cand_idx = torch.randint(0, n_pool, (k_cand,), generator=gen).tolist()
        cw = pool_w[cand_idx]
        if arm in ("PassiveUniform", "PassiveUniform_IsoWall"):
            chosen = cand_idx[:k_sel]
        elif arm == "OracleCleanOnly":
            pick = torch.randint(0, len(clean_idx), (k_sel,), generator=gen).tolist()
            chosen = [clean_idx[i] for i in pick]
        elif arm == "HighLossFilter":
            model.eval()
            with torch.no_grad():
                lg = model(cw[:, :-1])
                losses = (
                    F.cross_entropy(lg.reshape(-1, 256), cw[:, 1:].reshape(-1), reduction="none")
                    .reshape(k_cand, -1)
                    .mean(dim=-1)
                )
            chosen = [cand_idx[i] for i in torch.argsort(losses, descending=True).tolist()[:k_sel]]
        elif arm == "LowEntropyOnly":
            model.eval()
            with torch.no_grad():
                lg = model(cw[:, :-1])
                p = F.softmax(lg.float(), dim=-1)
                ent = (-(p * p.clamp_min(1e-12).log()).sum(dim=-1)).mean(dim=-1)
            chosen = [cand_idx[i] for i in torch.argsort(ent, descending=False).tolist()[:k_sel]]
        elif arm == "AGF_BALD_own":
            agent.eval()
            with torch.no_grad():
                u_mean = agent.encode_sequence_mean(cw[:, :-1])
                scores = agent.geodesic.predict(u_mean)[4]
                for i, ci in enumerate(cand_idx):
                    score_by_kind[pool_kind[ci]].append(float(scores[i].item()))
            order = torch.argsort(scores, descending=True).tolist()[:k_sel]
            chosen = [cand_idx[i] for i in order]
            for i in order:
                agent.geodesic.update_online(u_mean[i], int(cw[i, -1].item()), q_shift=0.0)
        else:
            # AGF_ReducibleIG : L_theta - L_ref couplé à sigma2 sur u_mean normalisé.
            assert ref_model is not None
            agent.eval()
            with torch.no_grad():
                lg_m = model(cw[:, :-1])
                lg_r = ref_model(cw[:, :-1])
                l_mod = (
                    F.cross_entropy(lg_m.reshape(-1, 256), cw[:, 1:].reshape(-1), reduction="none")
                    .reshape(k_cand, -1)
                    .mean(dim=-1)
                )
                l_ref = (
                    F.cross_entropy(lg_r.reshape(-1, 256), cw[:, 1:].reshape(-1), reduction="none")
                    .reshape(k_cand, -1)
                    .mean(dim=-1)
                )
                scores, _, u_mean = agent.score_reducible_ig(cw[:, :-1], l_mod, l_ref)
                for i, ci in enumerate(cand_idx):
                    score_by_kind[pool_kind[ci]].append(float(scores[i].item()))
            order = torch.argsort(scores, descending=True).tolist()[:k_sel]
            chosen = [cand_idx[i] for i in order]
            for i in order:
                agent.geodesic.update_online(u_mean[i], int(cw[i, -1].item()), q_shift=0.0)

        for ci in chosen:
            cnt[pool_kind[ci]] += 1
        _train_step(model, opt, pool_w[chosen])
        steps_done += 1

    wall_s = time.perf_counter() - t0
    bpc = _eval_val_bpc(model, val_w)
    tot = max(1, sum(cnt.values()))

    model.eval()
    with torch.no_grad():
        lg_v = model(val_w[:16, :-1])
        per_w = (
            F.cross_entropy(lg_v.reshape(-1, 256), val_w[:16, 1:].reshape(-1), reduction="none")
            .reshape(16, -1)
            .mean(dim=-1)
        )
        gi, bi = int(per_w.argmin().item()), int(per_w.argmax().item())

    def _ex(idx: int) -> dict[str, Any]:
        return {
            "text": bytes(val_w[idx].tolist()).decode("utf-8", errors="replace"),
            "bpc": round(float(per_w[idx].item() / math.log(2.0)), 3),
        }

    return {
        "val_bpc": bpc,
        "wall_s": wall_s,
        "ref_train_s": ref_train_s,
        "steps_done": float(steps_done),
        "clean_frac": cnt["clean_fr"] / tot,
        "boilerplate_frac": cnt["boilerplate"] / tot,
        "noise_frac": cnt["noise_invocab"] / tot,
        "mean_score_by_kind": {
            k: round(sum(v) / max(1, len(v)), 5) for k, v in score_by_kind.items()
        }
        if arm in ("AGF_BALD_own", "AGF_ReducibleIG")
        else {},
        "good_example": _ex(gi),
        "bad_example": _ex(bi),
    }


def main() -> None:
    """Exécute les 3 régimes sur 3 graines et sauvegarde le JSON strict."""
    t_start = time.perf_counter()

    # Régime 1.
    r1_arms = ("PassiveRandom", "EntropyCuriosity", "LossGreedy", "ActiveGeodesicField")
    r1_raw = {a: [_run_regime1_arm(a, s) for s in SEEDS] for a in r1_arms}
    p_steps = sum(float(x["steps_to_85pct_heldout"]) for x in r1_raw["PassiveRandom"]) / len(SEEDS)
    r1_sum: dict[str, dict[str, Any]] = {}
    r1_keys = (
        "heldout_acc_final",
        "steps_to_85pct_heldout",
        "tv_tail_explore",
        "tv_tail_closed_loop",
        "redundant_rate",
        "causal_orient_acc",
        "ood_abstain_rate",
        "ask_ambiguous_rate",
        "u_p5p6",
        "b7_recovery_steps",
        "bwt_intact",
    )
    for a in r1_arms:
        rows = r1_raw[a]
        st_m = sum(float(x["steps_to_85pct_heldout"]) for x in rows) / len(rows)
        entry: dict[str, Any] = {k: _mean_std([float(x[k]) for x in rows]) for k in r1_keys}
        entry["data_efficiency_x"] = round(p_steps / max(st_m, 1e-6), 2)
        r1_sum[a] = entry
    r1_ex = {
        "good": r1_raw["ActiveGeodesicField"][0]["ask_trace"],
        "bad_or_ood": r1_raw["ActiveGeodesicField"][0]["ood_trace"],
    }
    p56_m_raw = [_eval_p5p6_mastered(s) for s in SEEDS]
    p56_m_sum = {
        k: _mean_std([float(x[k]) for x in p56_m_raw])
        for k in (
            "ood_abstain_rate",
            "ask_ambiguous_rate",
            "u_p5p6",
            "b7_recovery_steps",
            "bwt_intact",
        )
    }
    p56_m_ex = {"good": p56_m_raw[0]["ask_trace"], "ood": p56_m_raw[0]["ood_trace"]}

    # Régime 2.
    r2_planners = (
        "Greedy_H1",
        "UniformRandomSearch",
        "BestFirst_NoEVOI",
        "BestFirst_Entropy",
        "O1_EVOI_TreeSearch",
    )
    r2_raw = {p: [_run_regime2_planner(p, s) for s in SEEDS] for p in r2_planners}
    r2_sum: dict[str, dict[str, Any]] = {
        p: {
            "goal_found_rate": _mean_std([float(x["goal_found"]) for x in r2_raw[p]]),
            "first_goal_ep": _mean_std([float(x["first_goal_ep"]) for x in r2_raw[p]]),
            "mean_reward": _mean_std([float(x["mean_reward"]) for x in r2_raw[p]]),
            "final5_reward": _mean_std([float(x["final5_reward"]) for x in r2_raw[p]]),
        }
        for p in r2_planners
    }
    r2_ref = r2_raw["O1_EVOI_TreeSearch"][0]
    r2_memory = {
        "state_bytes_t0": r2_ref["state_bytes_t0"],
        "state_bytes_t40": r2_ref["state_bytes_t40"],
        "state_bytes_constant": r2_ref["state_bytes_t0"] == r2_ref["state_bytes_t40"],
        "kv_cache_1k_bytes": r2_ref["kv_cache_1k_bytes"],
        "kv_cache_4k_bytes": r2_ref["kv_cache_4k_bytes"],
        "kv_cache_32k_bytes": r2_ref["kv_cache_32k_bytes"],
    }

    # Régime 3 (avec iso-temps mural calé sur AGF_ReducibleIG).
    r3_base_arms = (
        "PassiveUniform",
        "HighLossFilter",
        "LowEntropyOnly",
        "AGF_BALD_own",
        "AGF_ReducibleIG",
        "OracleCleanOnly",
    )
    r3_raw: dict[str, list[dict[str, Any]]] = {
        a: [] for a in (*r3_base_arms, "PassiveUniform_IsoWall")
    }
    for s in SEEDS:
        pw, pk, vw, rw = _load_regime3_pool(s)
        for a in r3_base_arms:
            r3_raw[a].append(_run_regime3_arm(a, s, pw, pk, vw, rw))
        target_wall = float(r3_raw["AGF_ReducibleIG"][-1]["wall_s"])
        r3_raw["PassiveUniform_IsoWall"].append(
            _run_regime3_arm("PassiveUniform_IsoWall", s, pw, pk, vw, rw, iso_wall_s=target_wall)
        )

    r3_arms_all = (
        "PassiveUniform",
        "PassiveUniform_IsoWall",
        "HighLossFilter",
        "LowEntropyOnly",
        "AGF_BALD_own",
        "AGF_ReducibleIG",
        "OracleCleanOnly",
    )
    r3_sum: dict[str, dict[str, Any]] = {}
    for a in r3_arms_all:
        rows = r3_raw[a]
        entry3: dict[str, Any] = {
            k: _mean_std([float(x[k]) for x in rows])
            for k in (
                "val_bpc",
                "wall_s",
                "ref_train_s",
                "steps_done",
                "clean_frac",
                "boilerplate_frac",
                "noise_frac",
            )
        }
        entry3["mean_score_by_kind"] = rows[0]["mean_score_by_kind"]
        r3_sum[a] = entry3

    elapsed = round(time.perf_counter() - t_start, 3)
    payload = {
        "seeds": list(SEEDS),
        "elapsed_s": elapsed,
        "regime1": {
            "summary": r1_sum,
            "examples": r1_ex,
            "p5p6_mastered": {"summary": p56_m_sum, "examples": p56_m_ex},
        },
        "regime2": {
            "summary": r2_sum,
            "memory": r2_memory,
            "examples": {
                "good": r2_raw["O1_EVOI_TreeSearch"][0],
                "bad": r2_raw["BestFirst_NoEVOI"][0],
            },
        },
        "regime3": {
            "shard": {
                "corpus": str(FR_CORPUS),
                "train_offset": [FR_TRAIN_START, FR_TRAIN_START + FR_TRAIN_LEN],
                "ref_offset": [FR_REF_START, FR_REF_START + FR_REF_LEN],
                "val_offset": [FR_VAL_START, FR_VAL_START + FR_VAL_LEN],
                "noise_type": "in_vocab_empirical_unigram_bytes",
            },
            "summary": r3_sum,
            "examples": {
                "good": r3_raw["AGF_ReducibleIG"][0]["good_example"],
                "bad": r3_raw["AGF_ReducibleIG"][0]["bad_example"],
            },
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

    print(f"=== bench_active_geodesic_n1 ({elapsed:.2f}s, seeds={SEEDS}) ===")
    print("\n[Regime 1] Generalization + Causal + Heavy Noisy TV (N=256, 75% TV)")
    for a, d in r1_sum.items():
        print(
            f"  {a:22s} ho={d['heldout_acc_final']['mean']:.3f} "
            f"st85={d['steps_to_85pct_heldout']['mean']:.1f} ({d['data_efficiency_x']:.2f}x) "
            f"tv_exp={d['tv_tail_explore']['mean']:.3f} tv_cl={d['tv_tail_closed_loop']['mean']:.3f} "
            f"red={d['redundant_rate']['mean']:.3f} caus={d['causal_orient_acc']['mean']:.2f} "
            f"ood={d['ood_abstain_rate']['mean']:.2f} ask={d['ask_ambiguous_rate']['mean']:.2f} "
            f"U={d['u_p5p6']['mean']:+.2f} b7={d['b7_recovery_steps']['mean']:.1f} "
            f"bwt={d['bwt_intact']['mean']:+.3f}"
        )
    print(
        f"  [P5/P6 mastered, 10 obs/cluster via select_action] "
        f"ood={p56_m_sum['ood_abstain_rate']['mean']:.2f} "
        f"ask={p56_m_sum['ask_ambiguous_rate']['mean']:.2f} "
        f"U={p56_m_sum['u_p5p6']['mean']:+.2f} "
        f"b7={p56_m_sum['b7_recovery_steps']['mean']:.1f} "
        f"bwt={p56_m_sum['bwt_intact']['mean']:+.3f}"
    )
    print("\n[Regime 2] Online Multi-Episode O(1) Tree Search (H=3, 5^3=125, T_ep=25, B=25)")
    for p, d in r2_sum.items():
        print(
            f"  {p:22s} goal={d['goal_found_rate']['mean']:.2f} "
            f"ep1={d['first_goal_ep']['mean']:.1f} "
            f"mean_rew={d['mean_reward']['mean']:+.2f} "
            f"fin5_rew={d['final5_reward']['mean']:+.2f}"
        )
    print(
        f"  memory O(1)={r2_memory['state_bytes_t0']}B (const={r2_memory['state_bytes_constant']}) "
        f"vs KV 1K={r2_memory['kv_cache_1k_bytes']}B "
        f"4K={r2_memory['kv_cache_4k_bytes']}B "
        f"32K={r2_memory['kv_cache_32k_bytes']}B"
    )
    print("\n[Regime 3] Active Data Selection on FineWeb-2 FR [355:359 Mo] (in-vocab noise)")
    for a, d in r3_sum.items():
        print(
            f"  {a:24s} bpc={d['val_bpc']['mean']:.3f} st={d['steps_done']['mean']:.1f} "
            f"clean={d['clean_frac']['mean']:.2f} boil={d['boilerplate_frac']['mean']:.2f} "
            f"noise={d['noise_frac']['mean']:.2f} wall={d['wall_s']['mean']:.2f}s "
            f"ref={d['ref_train_s']['mean']:.2f}s sc={d['mean_score_by_kind']}"
        )
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
