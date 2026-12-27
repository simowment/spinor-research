"""Banc GPU `N2` : boucle `SU(2)` à couple géodésique Klein `Π_1` (`L4a`, `K0..K3`)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle import bench_bounds_n2_gpu as _bn2
from oracle import bench_compiled_wy_n2_gpu as _cwyn2
from oracle import bench_multiplier_n2_gpu as _mn2
from oracle import bench_phase2_householder_gpu as _p2
from oracle import bench_phase2b_spinor_wy_gpu as _p2b
from oracle import decoupled_episodic_readout as _der
from oracle import lie_w1_lm as _lie
from oracle import sl2c_spinor as _sl2c
from oracle.bench_n2_unified import _seed_all, _sync
from oracle.data_cleanup import FastCurriculumBPE
from oracle.fast_optim import clip_grad_norm_fast
from oracle.householder_wy import FLA_AVAILABLE, TRITON_AVAILABLE

_LN2 = math.log(2.0)
PROMPTS_AF: tuple[tuple[str, str], ...] = (
    ("A_sky", "Pourquoi le ciel est-il bleu en plein jour ? En physique,"),
    ("B_long", "Au début du vingtième siècle, les chercheurs européens ont découvert que"),
    ("C_geo", "La capitale de la France est située sur les rives de la"),
    ("D_hist", "Pendant la Révolution française de 1789, l'Assemblée nationale a adopté"),
    ("E_typos", "Pk le ciel é bleu kan il fé bo é ke le soleil brille ?"),
    ("F_ignorance", "Selon le traité inconnu du flurblop de Martinez publié en 1842,"),
)


class _LieHiddenTrunk(nn.Module):
    """Enveloppe `torch.compile` retournant `h_final [B, T, D]` sans matmul `lm_head`."""

    def __init__(self, model: _lie.LieW1LM) -> None:
        super().__init__()
        self.model = model

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.model(token_ids, return_hidden=True)


def _warmup_compile(
    model: _lie.LieW1LM, opt: _sl2c.BoundsMuonAdamW, xw: Tensor, cu: bool
) -> tuple[nn.Module, float]:
    trunk = _LieHiddenTrunk(model)
    comp: nn.Module = torch.compile(trunk) if cu else trunk  # type: ignore[assignment]
    _sync(xw.device)
    t0 = time.perf_counter()
    opt.zero_grad()
    with torch.amp.autocast(xw.device.type, torch.bfloat16, enabled=cu):
        _p2._compute_chunked_ce(comp(xw[:, :-1]), model.head.weight, xw[:, 1:]).backward()  # type: ignore[no-untyped-call]
    with torch.no_grad():
        for bkt in opt.buckets:
            _ = opt._ns5_fn(torch.zeros_like(bkt.bufs), opt.ns_steps)
    opt.zero_grad()
    _sync(xw.device)
    return comp, time.perf_counter() - t0


@torch.inference_mode()
def _eval_bpc_cfg(
    m: _lie.LieW1LM,
    va: Tensor,
    tb: Tensor,
    sl: int,
    dev: torch.device,
    nw: int,
    k_e: int,
    dt: float,
) -> tuple[float, float | None]:
    was_t, k = m.training, min(nw, max(1, (int(va.numel()) - 1) // sl))
    tbd, nll, byt, drift = tb.to(dev, torch.float32), 0.0, 0.0, 0.0
    m.eval()
    try:
        for wi in range(k):
            wf = va[wi * sl : (wi + 1) * sl + 1].to(dev, torch.long)
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                lg, _, dr_w = m.forward_logits_hidden_drift(
                    wf[:-1].unsqueeze(0), n_loops=k_e, dt=dt
                )
            nll += float(F.cross_entropy(lg[0].float(), wf[1:], reduction="sum"))
            byt += float(tbd[wf[1:]].sum())
            if dr_w is not None:
                drift = max(drift, dr_w)
    finally:
        if was_t:
            m.train()
    dr = round(drift, 8) if m.mode != "euler" else None
    return round((nll / _LN2) / max(1.0, byt), 4), dr


@torch.inference_mode()
def _eval_fineweb_and_e2(
    m: _lie.LieW1LM,
    va: Tensor,
    tok: FastCurriculumBPE,
    rm: Tensor,
    tb: Tensor,
    sl: int,
    dev: torch.device,
    nw: int,
) -> dict[str, object]:
    """Évalue `FineWeb-2 FR 4K` (`raw`, `early/late`, `repeat_rare`, `E2_ep_latent`, drift)."""
    was_t, k = m.training, min(nw, max(1, (int(va.numel()) - 1) // sl))
    rmd, tbd = rm.to(dev, torch.bool), tb.to(dev, torch.float32)
    ec, ls = min(64, max(1, sl // 4)), sl // 2
    nll0 = nll2 = b_tot = en = eb = ln_ = lb = lam2 = kr2 = qdrift = 0.0
    rr, exs = [[0.0, 0.0, 0], [0.0, 0.0, 0], [0.0, 0.0, 0]], []
    m.eval()
    try:
        for wi in range(k):
            wf = va[wi * sl : (wi + 1) * sl + 1].to(dev, torch.long)
            x, y, wl = wf[:-1], wf[1:], wf.tolist()
            seen: set[int] = {wl[0]}
            rep = torch.tensor([t in seen or bool(seen.add(t)) for t in wl[1:]], device=dev)
            by, ry = tbd[y], rmd[y]
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                lg, h, dr_w = m.forward_logits_hidden_drift(x.unsqueeze(0))
            if dr_w is not None:
                qdrift = max(qdrift, dr_w)
            p0 = F.softmax(lg[0].float(), -1)
            nv0 = -torch.log(p0.gather(1, y.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12))
            _, nv2, lv2, kv2 = _der.eval_latent_episodic_bayes2l(lg[0], h[0], y)
            wn, wb = float(nv0.sum()), float(by.sum())
            nll0, nll2, b_tot = nll0 + wn, nll2 + float(nv2.sum()), b_tot + wb
            lam2, kr2 = lam2 + lv2, max(kr2, kv2)
            en, eb = en + float(nv0[:ec].sum()), eb + float(by[:ec].sum())
            ln_, lb = ln_ + float(nv0[ls:].sum()), lb + float(by[ls:].sum())
            for sr, mr in zip(rr, (ry & ~rep, ry & rep, ~ry), strict=True):
                if cr := int(mr.sum()):
                    sr[0] += float(nv0[mr].sum()) / _LN2
                    sr[1] += float(by[mr].sum())
                    sr[2] += cr
            sp = min(12, max(1, sl // 4))
            pi = min(max(1, sl // 4), max(1, sl - sp))
            exs.append(
                (
                    (wn / _LN2) / max(1.0, wb),
                    _p2b._safe_decode_ids(tok, wl[: pi + 1])[-120:],
                    _p2b._safe_decode_ids(tok, wl[pi + 1 : pi + 1 + sp]),
                    _p2b._safe_decode_ids(tok, p0[pi : pi + sp].argmax(-1).tolist()),
                )
            )
    finally:
        if was_t:
            m.train()
    b0_r, b1_r, b2_r = (round(s[0] / max(s[1], 1e-12), 4) if s[2] else None for s in rr)
    be, bl = (en / _LN2) / max(1.0, eb), (ln_ / _LN2) / max(1.0, lb)
    br, b2 = (nll0 / _LN2) / max(1.0, b_tot), (nll2 / _LN2) / max(1.0, b_tot)
    exs.sort(key=lambda r: r[0])
    fm = lambda r: {"bpc": round(r[0], 4), "prompt": r[1], "expected": r[2], "predicted": r[3]}
    return {
        "n_windows": k,
        "val_bpc_raw": round(br, 4),
        "bpc_early": round(be, 4),
        "bpc_late": round(bl, 4),
        "delta_long": round(be - bl, 4),
        "max_quat_norm_drift": round(qdrift, 8) if m.mode != "euler" else None,
        "repeat_rare": {
            "first_rare_bpc": b0_r,
            "repeat_rare_bpc": b1_r,
            "freq_bpc": b2_r,
            "repeat_gain_bpc": None if (b0_r is None or b1_r is None) else round(b0_r - b1_r, 4),
            "n_first_rare": rr[0][2],
            "n_repeat_rare": rr[1][2],
        },
        "e2_ep_latent": {
            "val_bpc": round(b2, 4),
            "gain_bpc": round(br - b2, 4),
            "mean_lam": round(lam2 / max(1, k), 4),
            "max_kraft_err": round(kr2, 8),
        },
        "example_good": fm(exs[0]) if exs else None,
        "example_bad": fm(exs[-1]) if exs else None,
    }


def _fmt_dt_key(ke: int, dt: float) -> str:
    s = f"{dt:.2f}" if abs(dt * 100.0 - round(dt * 100.0)) < 1e-6 else f"{dt:.3f}"
    return f"k{ke}_dt{s}"


@torch.inference_mode()
def _eval_depth_extrap(
    m: _lie.LieW1LM, va: Tensor, tb: Tensor, sl: int, dev: torch.device, nw: int
) -> dict[str, object]:
    dt_base = m.cfg.dt_train
    cfgs = (
        [(1, dt_base), (2, dt_base), (3, dt_base), (4, dt_base), (4, dt_base * 0.5)]
        if m.cfg.k_train > 1
        else [(1, dt_base), (2, dt_base * 0.5)]
    )
    return {
        _fmt_dt_key(ke, dt): {
            "k_eval": ke,
            "dt": round(dt, 5),
            "val_bpc_raw": b,
            "max_quat_norm_drift": d,
        }
        for ke, dt in cfgs
        for b, d in [_eval_bpc_cfg(m, va, tb, sl, dev, nw, ke, dt)]
    }


@torch.inference_mode()
def _eval_diabla(
    m: _lie.LieW1LM,
    pairs: Sequence[tuple[str, str]],
    tok: FastCurriculumBPE,
    tb: Tensor,
    sl: int,
    dev: torch.device,
    mp: int,
) -> dict[str, object]:
    sub, was_t, tbd = list(pairs[:mp]), m.training, tb.to(dev, torch.float32)
    if not sub:
        return {
            "n_pairs": 0,
            "noisy_bpc": 0.0,
            "norm_bpc": 0.0,
            "example_good": None,
            "example_bad": None,
        }
    nn_ = nb_ = on_ = ob_ = 0.0
    exs: list[tuple[float, str, str, str]] = []
    m.eval()
    try:
        for noisy, norm in sub:
            for is_n, txt in ((True, noisy), (False, norm)):
                ids = [i for i in tok.encode_docs([txt]) if i != tok.eos_id][: sl + 1]
                if len(ids) < 2:
                    continue
                ti = torch.tensor(ids, device=dev, dtype=torch.long)
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                    lg = m(ti[:-1].unsqueeze(0))[0].float()
                ns, nb = (
                    float(F.cross_entropy(lg, ti[1:], reduction="sum")),
                    float(tbd[ti[1:]].sum()),
                )
                if is_n:
                    nn_, nb_ = nn_ + ns, nb_ + nb
                    exs.append(
                        (
                            (ns / _LN2) / max(1.0, nb),
                            noisy,
                            norm,
                            _p2b._safe_decode_ids(tok, lg.argmax(-1).tolist())[:160],
                        )
                    )
                else:
                    on_, ob_ = on_ + ns, ob_ + nb
    finally:
        if was_t:
            m.train()
    exs.sort(key=lambda r: r[0])
    fm = lambda r: {"bpc": round(r[0], 4), "noisy": r[1], "norm": r[2], "pred_top1": r[3]}
    return {
        "n_pairs": len(sub),
        "noisy_bpc": round((nn_ / _LN2) / max(1.0, nb_), 4),
        "norm_bpc": round((on_ / _LN2) / max(1.0, ob_), 4),
        "example_good": fm(exs[0]) if exs else None,
        "example_bad": fm(exs[-1]) if exs else None,
    }


@torch.inference_mode()
def _eval_needle(
    m: _lie.LieW1LM,
    va: Tensor,
    tok: FastCurriculumBPE,
    sl: int,
    dev: torch.device,
    nw_max: int,
    seed: int,
    k_eval: int,
    dt: float = 1.0,
) -> dict[str, object]:
    was_t, rng = m.training, random.Random(seed + 777)
    base, n_tok, rels, rows = va.cpu().tolist(), int(va.numel()), (0.1, 0.5, 0.9), []
    m.eval()
    try:
        for w in range(min(nw_max, max(1, (n_tok - 1) // sl))):
            wd, dg = _p2b.NEEDLE_WORDS[w % len(_p2b.NEEDLE_WORDS)], f"{rng.randrange(1000, 10000)}"
            if (pack := _cwyn2._make_needle_ids(tok, wd, dg)) is None:
                continue
            ok, bd, qp, tg = pack
            nt, bud = len(tg), max(0, (sl + 1) - len(ok) - 2 * len(qp) - len(tg))
            gap, st = min(16, bud // 4), (w * sl) % max(1, n_tok - max(1, bud))
            hay, sep = (
                (base[st : st + bud - gap] if bud > gap else []),
                base[st + bud - gap : st + bud],
            )
            ins, sc = int(rels[w % 3] * len(hay)), [[], []]
            for ni_i, ni in enumerate((ok, bd)):
                h1, h2 = _cwyn2._trim_hay(hay[:ins], hay[ins:], len(ni) + len(qp) + nt, sl + 1)
                s1, s2 = _cwyn2._trim_hay(
                    hay[:ins], hay[ins:], len(ni) + 2 * len(qp) + len(sep) + nt, sl + 1
                )
                for full in (h1 + ni + h2 + qp + tg, s1 + ni + s2 + qp + sep + qp + tg):
                    tf = torch.tensor(full, device=dev, dtype=torch.long)
                    with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                        lg = m(tf[:-1].unsqueeze(0), n_loops=k_eval, dt=dt)[0, -nt:].float()
                    nv, pids = (
                        F.cross_entropy(lg, tf[-nt:], reduction="none"),
                        lg.argmax(-1).tolist(),
                    )
                    sc[ni_i].append(
                        (
                            float(nv.sum()) / _LN2,
                            float(nv[0]) / _LN2,
                            pids == tg,
                            _p2b._safe_decode_ids(tok, pids),
                        )
                    )
            df1, df2 = sc[1][0][1] - sc[0][0][1], sc[1][1][1] - sc[0][1][1]
            dt1, dt2 = sc[1][0][0] - sc[0][0][0], sc[1][1][0] - sc[0][1][0]
            em1, em2 = float(sc[0][0][2]), float(sc[0][1][2])
            rows.append(
                (
                    df1,
                    df2,
                    em1,
                    em2,
                    dt1,
                    dt2,
                    {
                        "prompt": f"Code secret : {wd} = {dg} ... Réponse :",
                        "expected": dg,
                        "predicted_q1": sc[0][0][3],
                        "predicted_q2": sc[0][1][3],
                        "delta_bits_first_tok_q1": round(df1, 4),
                        "delta_bits_first_tok_q2": round(df2, 4),
                        "em_q1": bool(em1),
                        "em_q2": bool(em2),
                    },
                )
            )
    finally:
        if was_t:
            m.train()
    mean = lambda vs: round(sum(vs) / max(1, len(vs)), 4) if vs else 0.0
    return {
        "k_eval": k_eval,
        "dt": round(dt, 5),
        "n_windows": len(rows),
        "delta_bits_first_tok_q1": mean([r[0] for r in rows]),
        "delta_bits_first_tok_q2": mean([r[1] for r in rows]),
        "em_q1": mean([r[2] for r in rows]),
        "em_q2": mean([r[3] for r in rows]),
        "delta_bits_sum_tf_q1": mean([r[4] for r in rows]),
        "delta_bits_sum_tf_q2": mean([r[5] for r in rows]),
        "example_good": max(rows, key=lambda r: r[0])[6] if rows else None,
        "example_bad": min(rows, key=lambda r: r[0])[6] if rows else None,
    }


@torch.inference_mode()
def _eval_gens(
    m: _lie.LieW1LM, tok: FastCurriculumBPE, dev: torch.device, max_new: int
) -> dict[str, object]:
    was_t, out, d4s = m.training, {}, []
    m.eval()
    try:
        for nm, pr in PROMPTS_AF:
            st, lg = m.init_decode_states(1, dev, torch.float32), None
            for tid in [i for i in tok.encode_docs([pr]) if i != tok.eos_id] or [0]:
                lg, _, st = m.step_decode(torch.tensor([tid], device=dev, dtype=torch.long), st)
            gen: list[int] = []
            for _ in range(max_new):
                assert lg is not None
                nxt = _p2._sample_next_token_nucleus(lg.float(), temperature=0.7, top_p=0.9)
                gen.append(int(nxt.item()))
                lg, _, st = m.step_decode(nxt.reshape(1), st)
            d4 = float(_p2._distinct_n(gen, 4))
            d4s.append(d4)
            out[nm] = {
                "prompt": pr,
                "output": _p2b._safe_decode_ids(tok, gen)[:240],
                "d4": round(d4, 4),
            }
    finally:
        if was_t:
            m.train()
    return {"mean_d4": round(sum(d4s) / max(1, len(d4s)), 4), "samples": out}


def _train_and_eval_arm(
    arm: str,
    data: _cwyn2._BenchData,
    tr_dev: Tensor,
    ar: Tensor,
    sl: int,
    wall_s: float,
    eff: int,
    mbs: int,
    dev: torch.device,
    seed: int,
    smoke: bool,
) -> dict[str, object]:
    _, va, tok, rm, tb, diabla = data
    cu = dev.type == "cuda"
    _seed_all(seed)
    if cu:
        torch._dynamo.reset()
    kw = (
        {"d_model": 64, "n_heads": 4, "d_ff": 128, "use_triton": False}
        if smoke
        else {"d_model": 512, "n_heads": 8, "d_ff": 1344, "use_triton": cu}
    )
    model = _lie.build_lie_w1_arm(arm, vocab_size=tok.vocab_size, **kw).to(dev)
    assert (not model.cfg.tie_weights) or model.head.weight is model.emb.weight
    opt = _sl2c.build_bounds_optimizer(model, **_mn2._OPT_KW)
    wl, n_tr = mbs * (sl + 1), int(tr_dev.numel())
    xw = tr_dev[:wl].view(mbs, sl + 1) if wl <= n_tr else tr_dev[: sl + 1].expand(mbs, -1)
    comp, comp_s = _warmup_compile(model, opt, xw, cu)
    _sync(dev)
    g0, ga, nw_ck = _bn2._dynamo_graphs(cu), max(1, eff // (mbs * sl)), (2 if smoke else 8)
    if cu:
        torch.cuda.reset_peak_memory_stats(dev)
    ck_ts, gen = (
        [wall_s * f for f in (0.25, 0.50, 0.75, 1.0)],
        torch.Generator(device=dev).manual_seed(seed + 101),
    )
    curve, s_steps, train_s, step, toks, ck_i, last_l = [], 3, 0.0, 0, 0, 0, 0.0
    model.train()
    while (step < s_steps) if smoke else (train_s < wall_s):
        t_st = time.perf_counter()
        opt.set_lr_scale(
            _mn2._wsd_sqrt_lr((step / float(s_steps)) if smoke else (train_s / wall_s))
        )
        opt.zero_grad()
        sloss = torch.zeros((), device=dev, dtype=torch.float32)
        for _ in range(ga):
            b = tr_dev[
                torch.randint(
                    0, max(1, n_tr - sl - 1), (mbs,), device=dev, generator=gen
                ).unsqueeze(1)
                + ar
            ]
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                loss = _p2._compute_chunked_ce(
                    comp(b[:, :-1]), model.head.weight, b[:, 1:]
                ) / float(ga)
            loss.backward()  # type: ignore[no-untyped-call]
            sloss, toks = sloss + loss.detach(), toks + mbs * sl
        clip_grad_norm_fast(model.parameters(), 1.0)
        opt.step()
        _sync(dev)
        train_s, step, last_l = (
            train_s + (time.perf_counter() - t_st),
            step + 1,
            float(sloss.item()),
        )
        if (step == s_steps) if smoke else (ck_i < len(ck_ts) and train_s >= ck_ts[ck_i]):
            dt_base = model.cfg.dt_train
            bpc_c, dr_c = _eval_bpc_cfg(model, va, tb, sl, dev, nw_ck, model.cfg.k_train, dt_base)
            want_probe = (step == s_steps) if smoke else (ck_i in (1, 3))
            ang_c: dict[str, float | None] | None = None
            k2h_c: float | None = None
            if want_probe:
                w_pr = va[: sl + 1].to(dev, torch.long).unsqueeze(0)[:, :-1]
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                    ang_c = _lie.probe_su2_angle_stats(model, w_pr, dt=dt_base)
                k2h_c, _ = _eval_bpc_cfg(
                    model, va, tb, sl, dev, nw_ck, 2 * model.cfg.k_train, dt_base * 0.5
                )
            curve.append(
                {
                    "t_s": round(train_s, 3),
                    "step": step,
                    "tokens": toks,
                    "bpc": bpc_c,
                    "drift": dr_c,
                    "k2_half_bpc": k2h_c,
                    "angle_stats": ang_c,
                }
            )
            if want_probe:
                assert ang_c is not None
                print(
                    f"    [{arm}] t={train_s:.1f}s st={step} bpc={bpc_c} k2h={k2h_c} "
                    f"dr={dr_c} ||v||={ang_c['mean_v_norm']} p99={ang_c['p99_dt_omega']}",
                    flush=True,
                )
            while ck_i < len(ck_ts) and train_s >= ck_ts[ck_i]:
                ck_i += 1
            model.train()
    xg, vram = (
        max(0, _bn2._dynamo_graphs(cu) - g0),
        (float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2) if cu else 0.0),
    )
    del opt, comp
    if cu:
        torch.cuda.empty_cache()
    ew, xw_n, dn, nw, ww, gt = (2, 2, 4, 2, 2, 12) if smoke else (16, 8, 120, 16, 8, 64)
    dt_base, mode_s = model.cfg.dt_train, model.mode
    with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
        ang_final = _lie.probe_su2_angle_stats(
            model, va[: sl + 1].to(dev, torch.long).unsqueeze(0)[:, :-1], dt=dt_base
        )
    fw, dep = (
        _eval_fineweb_and_e2(model, va, tok, rm, tb, sl, dev, ew),
        _eval_depth_extrap(model, va, tb, sl, dev, xw_n),
    )
    ndl = _eval_needle(model, va, tok, sl, dev, nw, seed, model.cfg.k_train, dt=dt_base)
    ndl_k4 = (
        _eval_needle(model, va, tok, sl, dev, nw, seed, 4, dt=dt_base)
        if model.cfg.k_train > 1
        else None
    )
    ndl_k4_dt05 = (
        _eval_needle(model, va, tok, sl, dev, nw, seed, 4, dt=dt_base * 0.5)
        if model.cfg.k_train > 1
        else None
    )
    dia, w8, gens = (
        _eval_diabla(model, diabla, tok, tb, sl, dev, dn),
        _bn2._eval_w8a8_bounds(model, va, tb, sl, dev, ww),
        _eval_gens(model, tok, dev, gt),
    )  # type: ignore[arg-type]
    n_p = model.num_parameters()
    del model
    gc.collect()
    if cu:
        torch.cuda.empty_cache()
    tps = float(toks) / max(train_s, 1e-6)
    print(
        f"  [{arm}] p={n_p:,} st={step} {tps / 1000:.1f}Kt/s bpc={fw['val_bpc_raw']} e2={fw['e2_ep_latent']['val_bpc']} dr={fw['max_quat_norm_drift']} p99om={ang_final['p99_dt_omega']} ndl_q1={ndl['delta_bits_first_tok_q1']} w8={w8['w8a8_trunk_delta_bpb']} xg={xg}",
        flush=True,
    )  # type: ignore[index]
    return {
        "arm": arm,
        "n_params": n_p,
        "mode": mode_s,
        "dt_train": dt_base,
        "steps": step,
        "tokens_seen": toks,
        "tok_per_s": round(tps, 1),
        "actual_train_s": round(train_s, 3),
        "compile_s": round(comp_s, 2),
        "peak_vram_mb": round(vram, 1),
        "extra_dynamo_graphs": xg,
        "last_loss": round(last_l, 4),
        "angle_stats": ang_final,
        "curve": curve,
        "fineweb_4k": fw,
        "depth_extrap": dep,
        "diabla_p2": dia,
        "needle_4k": ndl,
        "needle_4k_k4": ndl_k4,
        "needle_4k_k4_dt05": ndl_k4_dt05,
        "w8a8": w8,
        "generations": gens,
    }


def main() -> None:
    """Point d'entrée CLI du banc GPU `N2` `SU(2)` torque (`K0..K3`)."""
    ap = argparse.ArgumentParser(description="Banc GPU N2 Lie SU(2) Klein torque (K0..K3)")
    ap.add_argument("--arms", default=",".join(_lie.LIE_N2_V2_ARMS))
    for k, d in (
        ("--train-txt", "data/cache/p2_clean_fr_train.txt"),
        ("--val-txt", "data/cache/p2_clean_fr_val.txt"),
        ("--diabla-jsonl", "data/corpora/diabla/diabla_noisy_fr.jsonl"),
        ("--out", "experiments/research/results/bench_lie_depth_n2_gpu.json"),
    ):
        ap.add_argument(k, type=Path, default=Path(d))
    for k, d in (
        ("--seq-len", 4096),
        ("--eff-tokens-per-step", 65_536),
        ("--micro-batch-size", 0),
        ("--seed", 0),
    ):
        ap.add_argument(k, type=int, default=d)
    ap.add_argument("--wall-s", type=float, default=120.0)
    ap.add_argument("--smoke-cpu", action="store_true")
    args = ap.parse_args()
    sel = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not sel or any(a not in _lie.LIE_N2_ARMS for a in sel):
        raise ValueError(f"Bras invalides : {sel} (attendu dans {_lie.LIE_N2_ARMS})")
    dev, t_all = (
        torch.device("cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu")),
        time.perf_counter(),
    )
    cu = dev.type == "cuda"
    if cu:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    backend = _bn2._active_backend(dev)
    gpu, vgb = (
        (
            torch.cuda.get_device_name(0),
            round(torch.cuda.get_device_properties(0).total_memory / (1024.0**3), 2),
        )
        if cu
        else ("cpu", 0.0)
    )
    if cu and backend != "fla_chunk_gdr":
        raise RuntimeError(f"Backend GPU requis: fla_chunk_gdr, reçu: {backend}")
    sl = 64 if args.smoke_cpu else args.seq_len
    mbs = (
        2
        if args.smoke_cpu
        else (args.micro_batch_size or (16 if vgb >= 35.0 else (8 if vgb >= 20.0 else 4)))
    )
    eff = mbs * sl if args.smoke_cpu else args.eff_tokens_per_step
    print(
        f"[LIE N2 START] dev={dev} ({gpu}, {vgb} GB) smoke={args.smoke_cpu} arms={sel} T={sl} mbs={mbs} wall_s={args.wall_s}",
        flush=True,
    )
    rd = lambda p: [
        d for d in p.read_text("utf-8", errors="replace").split("\n\n---\n\n") if d.strip()
    ]
    if args.smoke_cpu and (not args.train_txt.exists() or not args.val_txt.exists()):
        tr_docs, va_docs, diabla = _p2b._load_smoke_real_corpus(
            Path("data/train_multidomain/general_fr.txt")
        )
        vocab, bpe = 512, args.out.parent / "lie_n2_smoke_bpe_v512.json"
    else:
        tr_docs, va_docs, diabla = (
            rd(args.train_txt),
            rd(args.val_txt),
            _p2._load_diabla_pairs(args.diabla_jsonl),
        )
        vocab, bpe = 8192, args.out.parent / "lie_n2_bpe_v8192.json"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tok = FastCurriculumBPE.fit_or_load(
        tr_docs, cache_path=bpe, vocab_size=vocab, fit_sample_bytes=16 * 1024 * 1024
    )
    tr_ids, va_ids = (
        torch.tensor(tok.encode_docs(tr_docs), dtype=torch.int32),
        torch.tensor(tok.encode_docs(va_docs), dtype=torch.int32),
    )
    rm, n_rare = _p2b._compute_rare_token_mask(tr_ids, tok.vocab_size)
    tb = _p2b._precompute_token_byte_lens(tok)
    data = (tr_ids, va_ids, tok, rm, tb, diabla)
    tr_dev, ar, arms_res = (
        tr_ids.to(dev, torch.long),
        torch.arange(sl + 1, device=dev).unsqueeze(0),
        {},
    )
    for arm in sel:
        arms_res[arm] = _train_and_eval_arm(
            arm, data, tr_dev, ar, sl, float(args.wall_s), eff, mbs, dev, args.seed, args.smoke_cpu
        )
        rep = {
            "experiment_id": "LIE_SU2_KLEIN_TORQUE_N2_GPU",
            "meta": {
                "gpu_name": gpu,
                "vram_total_gb": vgb,
                "torch_version": torch.__version__,
                "triton_available": TRITON_AVAILABLE,
                "fla_available": FLA_AVAILABLE,
                "backend": backend,
                "smoke_cpu": args.smoke_cpu,
                "seed": args.seed,
                "seq_len": sl,
                "eff_tokens_per_step": eff,
                "micro_batch_size": mbs,
                "wall_s": float(args.wall_s),
                "vocab_size": tok.vocab_size,
                "rare_vocab": n_rare,
                "train_tokens": int(tr_ids.numel()),
                "val_tokens": int(va_ids.numel()),
                "diabla_pairs": len(diabla),
                "total_elapsed_s": round(time.perf_counter() - t_all, 2),
            },
            "arms": arms_res,
        }
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")
        tmp.replace(args.out)
    if args.smoke_cpu and bpe.exists():
        bpe.unlink()
    print(f"[LIE N2 DONE] {len(arms_res)} bras -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
