"""Banc GPU `N2` Verrou 3 : primitives `Householder-WY` compilées sur `W1_klein` (iso-steps)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle import bench_phase2_householder_gpu as _p2
from oracle import bench_phase2b_spinor_wy_gpu as _p2b
from oracle import compiled_wy_primitives as _cwy
from oracle import sl2c_spinor as _sl2c
from oracle.bench_bounds_n2_gpu import _active_backend, _dynamo_graphs, _eval_w8a8_bounds
from oracle.bench_n2_unified import _cosine_lr, _seed_all, _sync
from oracle.data_cleanup import FastCurriculumBPE
from oracle.fast_optim import clip_grad_norm_fast
from oracle.gauge_clock_wy import eval_repeat_rare_bpc
from oracle.householder_wy import FLA_AVAILABLE, TRITON_AVAILABLE

COMPILED_N2_ARMS = ("V0_klein", "V1_gate_prior", "V2_compiled_free", "V3_compiled_routed")
_BenchData = tuple[Tensor, Tensor, FastCurriculumBPE, Tensor, Tensor, Sequence[tuple[str, str]]]
_WRONG_OFFS = (4321, 5173, 3197, 7211, 2819, 6437, 1983, 8117)


def _enc(tok: FastCurriculumBPE, text: str) -> list[int]:
    return [i for i in tok.encode_docs([text]) if i != tok.eos_id]


def _make_needle_ids(tok: FastCurriculumBPE, wd: str, dg: str) -> tuple[list[int], list[int], list[int], list[int]] | None:  # fmt: skip
    """Encode `(ok, bd, qp, tg)` (compatible `python_fallback` ET `ByteLevel` Colab)."""
    q_base = f" Quel est le code secret de {wd} ? Réponse :"
    q_no, q_sp, f_ok = _enc(tok, q_base), _enc(tok, f"{q_base} "), _enc(tok, f"{q_base} {dg}")
    qp = q_sp if q_sp and f_ok[: len(q_sp)] == q_sp else q_no
    if not qp or f_ok[: len(qp)] != qp or len(f_ok) == len(qp):
        return None
    tg, ok = f_ok[len(qp) :], _enc(tok, f" Code secret : {wd} = {dg} . ")
    for off in _WRONG_OFFS if ok else ():
        wdg = f"{((int(dg) + off) % 9000) + 1000}"
        bd, f_bd = _enc(tok, f" Code secret : {wd} = {wdg} . "), _enc(tok, f"{q_base} {wdg}")
        if len(bd) == len(ok) and f_bd[: len(qp)] == qp and len(f_bd) - len(qp) == len(tg):
            return ok, bd, qp, tg
    return None


def _trim_hay(h1: list[int], h2: list[int], extra: int, lim: int) -> tuple[list[int], list[int]]:
    over = max(0, len(h1) + len(h2) + extra - lim)
    c1 = min(len(h1), over)
    return h1[: len(h1) - c1], h2[: max(0, len(h2) - (over - c1))]


@torch.inference_mode()
def _eval_needle_4k_repeat(
    model: _sl2c.KleinBoundedWYLM, va: Tensor, tok: FastCurriculumBPE, sl: int, dev: torch.device, n_win: int, seed: int
) -> dict[str, object]:  # fmt: skip
    """Teste Q1 (`full1`) et Q2 (`full2` sans `tg` après Q1 — zéro fuite locale)."""
    was_t, rng, ln2 = model.training, random.Random(seed + 777), math.log(2.0)
    model.eval()
    base, n_tok, rels, rows = va.cpu().tolist(), int(va.numel()), (0.1, 0.5, 0.9), []
    try:
        for w in range(min(n_win, max(1, (n_tok - 1) // sl))):
            wd, dg = _p2b.NEEDLE_WORDS[w % len(_p2b.NEEDLE_WORDS)], f"{rng.randrange(1000, 10000)}"
            if (pack := _make_needle_ids(tok, wd, dg)) is None:
                continue
            ok, bd, qp, tg = pack
            bud = max(0, (sl + 1) - len(ok) - 2 * len(qp) - len(tg))
            gap, st = min(16, bud // 4), (w * sl) % max(1, n_tok - max(1, bud))
            hl = bud - gap
            hay, sep = (base[st : st + hl] if hl > 0 else []), base[st + hl : st + hl + gap]
            ins, nt, t_tg, sc = int(rels[w % 3] * len(hay)), len(tg), torch.tensor(tg, device=dev), []  # fmt: skip
            for ni in (ok, bd):
                h1, h2 = _trim_hay(hay[:ins], hay[ins:], len(ni) + len(qp) + nt, sl + 1)
                s1, s2 = _trim_hay(hay[:ins], hay[ins:], len(ni) + 2 * len(qp) + len(sep) + nt, sl + 1)  # fmt: skip
                res = []
                for full in (h1 + ni + h2 + qp + tg, s1 + ni + s2 + qp + sep + qp + tg):
                    assert len(full) <= max(sl + 1, len(ni) + 2 * len(qp) + nt)
                    with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                        lg = model(torch.tensor([full[:-1]], device=dev, dtype=torch.long))[0, -nt:].float()  # fmt: skip
                    res.append((float(F.cross_entropy(lg, t_tg, reduction="sum")) / ln2, lg.argmax(-1).tolist() == tg))  # fmt: skip
                sc.append(res)
            rows.append((sc[1][0][0] - sc[0][0][0], sc[1][1][0] - sc[0][1][0], float(sc[0][0][1]), float(sc[0][1][1])))  # fmt: skip
    finally:
        if was_t:
            model.train()
    nw = max(1, len(rows))
    return {"n_windows": len(rows), "delta_nll_bits_q1": round(sum(r[0] for r in rows) / nw, 4) if rows else 0.0, "delta_nll_bits_q2": round(sum(r[1] for r in rows) / nw, 4) if rows else 0.0, "em_q1": round(sum(r[2] for r in rows) / nw, 4) if rows else 0.0, "em_q2": round(sum(r[3] for r in rows) / nw, 4) if rows else 0.0}  # fmt: skip


def _build_needle_gate_batch(va_ids: Tensor, tok: FastCurriculumBPE, sl: int, n_win: int, seed: int) -> tuple[Tensor, Tensor]:  # fmt: skip
    """Construit `(token_ids, write_mask)` Needle (`ok[d0:d1] == tg` aligné `ByteLevel`)."""
    base, n_tok, rng = va_ids.cpu().tolist(), int(va_ids.numel()), random.Random(seed + 777)
    rels, seqs, masks = (0.1, 0.5, 0.9), [], []
    for w in range(min(n_win, max(1, (n_tok - 1) // sl))):
        wd, dg = _p2b.NEEDLE_WORDS[w % len(_p2b.NEEDLE_WORDS)], f"{rng.randrange(1000, 10000)}"
        if (pack := _make_needle_ids(tok, wd, dg)) is None:
            continue
        ok, _, qp, tg = pack
        bud = sl - len(ok) - len(qp) - len(tg)
        if bud < 0:
            continue
        hay = base[(w * sl) % max(1, n_tok - max(1, bud)) :][:bud] if bud > 0 else []
        ins = int(rels[w % 3] * len(hay))
        d0 = next((i for i in range(len(ok) - len(tg) + 1) if ok[i : i + len(tg)] == tg), None)
        if d0 is not None:
            d1 = d0 + len(tg)
        else:
            pre, pdg = _enc(tok, f" Code secret : {wd} ="), _enc(tok, f" Code secret : {wd} = {dg}")  # fmt: skip
            d0, d1 = min(len(pre), len(ok) - 1), max(min(len(pre), len(ok) - 1) + 1, min(len(ok), len(pdg)))  # fmt: skip
        full, off = hay[:ins] + ok + hay[ins:] + qp + tg, len(hay[:ins])
        assert len(full) <= sl + 1
        wm = [off + d0 <= j < min(off + d1, len(full)) for j in range(len(full))]
        seqs.append(full)
        masks.append(wm)
    if not seqs:
        raise RuntimeError(f"Aucune fenêtre Needle pour gate_stats (seq_len={sl})")
    return torch.tensor(seqs, dtype=torch.long), torch.tensor(masks, dtype=torch.bool)


@torch.inference_mode()
def _eval_val_and_repeat_batched(
    model: _sl2c.KleinBoundedWYLM, va: Tensor, rm: Tensor, tb: Tensor, sl: int, dev: torch.device, nw: int
) -> tuple[float, float]:  # fmt: skip
    """Calcule `(val_bpc, repeat_rare_bpc)` en une seule passe batchée `B=k`."""
    k = min(nw, max(1, (int(va.numel()) - 1) // sl))
    ws = torch.stack([va[w * sl : (w + 1) * sl + 1] for w in range(k)])
    x, y, rep_rows = ws[:, :-1].to(dev, torch.long), ws[:, 1:].to(dev, torch.long), []
    for wi in range(k):
        wl = ws[wi].tolist()
        seen: set[int] = {wl[0]}
        rep_rows.append([t in seen or bool(seen.add(t)) for t in wl[1:]])
    with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        lg = model(x).float()
    nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="none").reshape(k, sl)  # fmt: skip
    by, mr, ln2 = tb.to(dev)[y], rm.to(dev)[y] & torch.tensor(rep_rows, device=dev), math.log(2.0)
    vb = (float(nll.sum()) / ln2) / max(1.0, float(by.sum()))
    return vb, (float(nll[mr].sum()) / ln2) / max(1.0, float(by[mr].sum())) if bool(mr.any()) else 0.0  # fmt: skip


def _eval_ablation(
    model: _sl2c.KleinBoundedWYLM, hdl: _cwy.CompiledHeadHandle, data: _BenchData, sl: int, dev: torch.device, nw: int, seed: int
) -> dict[str, object]:  # fmt: skip
    """Ablation causale jointe puis par tête (`w_o[:, sl] = 0`, passe batchée `val+repeat`)."""
    _, va, tok, rm, tb, _ = data

    def _p() -> dict[str, float]:
        vb, rb = _eval_val_and_repeat_batched(model, va, rm, tb, sl, dev, nw)
        nd = _p2b._eval_needle_4k(model, va, tok, seq_len=sl, device=dev, n_windows=nw, seed=seed)
        return {"val_bpc": round(vb, 4), "repeat_rare_bpc": round(rb, 4), "needle_4k_delta_nll_bits": round(float(nd["needle_4k_delta_nll_bits"]), 4), "needle_em": round(float(nd["exact_match_rate"]), 4)}  # fmt: skip

    _d = lambda a, b: {**a, "delta_val_bpc": round(a["val_bpc"] - b["val_bpc"], 4), "delta_repeat_rare_bpc": round(a["repeat_rare_bpc"] - b["repeat_rare_bpc"], 4), "delta_needle_4k_bits": round(a["needle_4k_delta_nll_bits"] - b["needle_4k_delta_nll_bits"], 4), "delta_needle_em": round(a["needle_em"] - b["needle_em"], 4)}  # fmt: skip
    base = _p()
    with hdl.ablate_compiled_heads_context():
        joint = _d(_p(), base)
    per_head: dict[str, object] = {}
    for s in hdl.specs:
        with hdl.ablate_single_head_context(s.layer_idx, s.head_idx):
            per_head[f"L{s.layer_idx}_H{s.head_idx}_{s.kind}"] = _d(_p(), base)
    return {"n_windows": nw, "base": base, "joint": joint, "per_head": per_head}


def _train_and_eval_arm(
    arm: str, model: _sl2c.KleinBoundedWYLM, comp: nn.Module, base_sd: dict[str, Tensor], data: _BenchData,
    tr_dev: Tensor, ar: Tensor, args: argparse.Namespace, sl: int, steps: int, eff: int, mbs: int, dev: torch.device, comp_s: float
) -> dict[str, object]:  # fmt: skip
    """Réinitialise `model` via `base_sd` (zéro recompile), entraîne puis évalue non compilé."""
    _, va, tok, rm, tb, diabla = data
    seed, smoke, cu = args.seed, args.smoke_cpu, dev.type == "cuda"
    _seed_all(seed)
    model.load_state_dict(base_sd, strict=True)
    assert (not model.cfg.tie_weights) or (model.head.weight is model.emb.weight)
    n_params, sbytes = model.num_parameters(), _sl2c.compute_model_state_bytes(model, batch_size=1)
    freeze, hdl = arm == "V3_compiled_routed", None
    specs = _cwy.default_n2_compiled_specs(model.cfg.n_layers, model.cfg.n_heads, freeze_core=freeze)  # fmt: skip
    if arm == "V1_gate_prior":
        _cwy.apply_gate_priors_only(model, specs)
    elif arm in ("V2_compiled_free", "V3_compiled_routed"):
        hdl = _cwy.compile_wy_primitives(model, specs, seed=seed)
    opt = _sl2c.build_bounds_optimizer(model, lr_muon=0.02, lr_adam=3e-3, wd_muon=0.01, wd_adam=0.01)  # fmt: skip
    with torch.no_grad():
        for bkt in opt.buckets:
            _ = opt._ns5_fn(torch.zeros_like(bkt.bufs), opt.ns_steps)
    opt.zero_grad()
    _sync(dev)
    g0 = _dynamo_graphs(cu)
    if cu:
        torch.cuda.reset_peak_memory_stats(dev)

    t0, gen, n_tr = time.perf_counter(), torch.Generator(device=dev).manual_seed(seed + 101), int(tr_dev.numel())  # fmt: skip
    ga, warmup, toks, last_l = max(1, eff // (mbs * sl)), max(1, steps // 25), 0, 0.0
    model.train()
    for step in range(steps):
        opt.set_lr_scale(_cosine_lr(step, steps, warmup))
        opt.zero_grad()
        sloss_t = torch.zeros((), device=dev, dtype=torch.float32)
        for _ in range(ga):
            idx = torch.randint(0, max(1, n_tr - sl - 1), (mbs,), device=dev, generator=gen)
            b = tr_dev[idx.unsqueeze(1) + ar]
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                loss = _p2._compute_chunked_ce(comp(b[:, :-1]), model.head.weight, b[:, 1:]) / float(ga)  # fmt: skip
            loss.backward()  # type: ignore[no-untyped-call]
            sloss_t = sloss_t + loss.detach()
            toks += mbs * sl
        if freeze and hdl is not None:
            hdl.zero_frozen_grads()
        clip_grad_norm_fast(model.parameters(), 1.0)
        opt.step()
        if freeze and hdl is not None:
            hdl.restore_frozen_cores()
        if step == steps - 1:
            last_l = float(sloss_t.item())
    _sync(dev)
    wall, xg = time.perf_counter() - t0, max(0, _dynamo_graphs(cu) - g0)
    vram = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2) if cu else 0.0
    drift = hdl.max_frozen_drift() if hdl is not None else 0.0
    if freeze and drift != 0.0:
        raise RuntimeError(f"Dérive des cœurs gelés sur {arm}: {drift}")
    del opt
    if cu:
        torch.cuda.empty_cache()

    ew, tw, dn, nw, ww, gt = (2, 2, 6, 2, 2, 16) if smoke else (16, 6, 120, 16, 8, 64)
    rw, aw, bi = min(4, nw), min(2 if smoke else 4, nw), 16 if smoke else 64
    er, _, _ = _p2b._eval_val_rich(model, va, tok, rm, tb, seq_len=sl, device=dev, max_windows=ew, burn_in=bi)  # fmt: skip
    rr = eval_repeat_rare_bpc(model, va, rm, tb, seq_len=sl, device=dev, max_windows=ew)
    tr = _p2._eval_ttt_fk_on_model(model, va, tok, seq_len=sl, device=dev, n_windows=tw)
    dr = _p2b._eval_diabla_p2_rich(model, diabla, tok, tb, va, seq_len=sl, device=dev, max_pairs=dn)
    nr = _p2b._eval_needle_4k(model, va, tok, seq_len=sl, device=dev, n_windows=nw, seed=seed)
    nrr = _eval_needle_4k_repeat(model, va, tok, sl, dev, rw, seed)
    g_ids, g_msk = _build_needle_gate_batch(va, tok, sl, rw, seed)
    gs = _cwy.measure_head_gate_stats(model, specs, g_ids.to(dev), g_msk.to(dev))
    ab = _eval_ablation(model, hdl, data, sl, dev, aw, seed) if hdl is not None else None
    wr, gr = _eval_w8a8_bounds(model, va, tb, sl, dev, ww), _p2b._generate_samples_uncompiled(model, tok, device=dev, max_new_tokens=gt)  # fmt: skip
    gc.collect()
    if cu:
        torch.cuda.empty_cache()

    ms, tps = 1000.0 * wall / float(max(1, steps)), float(toks) / max(wall, 1e-6)
    print(f"  [{arm}] p={n_params:,} st={steps} {ms:.1f}ms {tps / 1000:.1f}Kt/s VRAM={vram:.1f} drift={drift} xg={xg} bpc={er['val_bpc_raw']} rep_g={rr['repeat_gain_bpc']} ndl={nr['needle_4k_delta_nll_bits']} q12=({nrr['delta_nll_bits_q1']},{nrr['delta_nll_bits_q2']}) br={gs['ratio']:.2f}", flush=True)  # fmt: skip
    return {
        "arm": arm, "freeze_core": freeze, "seq_len": sl, "smoke_cpu": smoke, "n_params": n_params,
        "steps": steps, "wall_s_excl_compile": round(wall, 2), "compile_s": round(comp_s, 2),
        "extra_dynamo_graphs": xg, "max_frozen_drift": drift, "ms_per_step": round(ms, 2),
        "tok_per_s": round(tps, 1), "tokens_seen": toks, "peak_vram_mb": round(vram, 1),
        "state_bytes_o1": sbytes, "last_loss": round(last_l, 4),
        "specs": [{"layer": s.layer_idx, "head": s.head_idx, "kind": s.kind, "freeze": s.freeze_core} for s in specs],
        "eval_raw": er, "repeat_rare": rr, "ttt_fk": tr, "diabla_p2": dr, "needle_4k": nr,
        "needle_4k_repeat": nrr, "gate_stats_needle": gs, "ablation": ab, "w8a8": wr, "generations": gr,
    }  # fmt: skip


def main() -> None:
    """Point d'entrée CLI du banc GPU `N2` Verrou 3 (Primitives `Householder-WY` compilées)."""
    ap = argparse.ArgumentParser(description="Banc GPU N2 Verrou 3 : primitives WY compilées")
    for k, d in (("--arms", ",".join(COMPILED_N2_ARMS)), ("--train-txt", "data/cache/p2_clean_fr_train.txt"), ("--val-txt", "data/cache/p2_clean_fr_val.txt"), ("--diabla-jsonl", "data/corpora/diabla/diabla_noisy_fr.jsonl"), ("--out", "experiments/research/results/bench_compiled_wy_n2_gpu.json")):  # fmt: skip
        ap.add_argument(k, type=(str if k == "--arms" else Path), default=(d if k == "--arms" else Path(d)))  # fmt: skip
    for k, d in (("--fixed-steps", 600), ("--seq-len", 4096), ("--eff-tokens-per-step", 65_536), ("--micro-batch-size", 0), ("--seed", 0)):  # fmt: skip
        ap.add_argument(k, type=int, default=d)
    ap.add_argument("--smoke-cpu", action="store_true")
    args = ap.parse_args()
    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not selected or any(a not in COMPILED_N2_ARMS for a in selected) or args.fixed_steps < 1:
        raise ValueError(f"Arguments invalides : arms={selected}, fixed_steps={args.fixed_steps}")
    dev = torch.device("cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))  # fmt: skip
    cu = dev.type == "cuda"
    if cu:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    backend = _active_backend(dev)
    if cu and backend != "fla_chunk_gdr":
        raise RuntimeError(f"Backend GPU requis: fla_chunk_gdr, reçu: {backend}")
    gpu = torch.cuda.get_device_name(0) if cu else "cpu"
    vgb = round(torch.cuda.get_device_properties(0).total_memory / (1024.0**3), 2) if cu else 0.0
    auto_mbs = 16 if vgb >= 35.0 else (8 if vgb >= 20.0 else 4)
    sl, mbs = (64, 2) if args.smoke_cpu else (args.seq_len, args.micro_batch_size or auto_mbs)
    eff = mbs * sl if args.smoke_cpu else args.eff_tokens_per_step
    steps, t_all = (3 if args.smoke_cpu else args.fixed_steps), time.perf_counter()
    print(f"[COMPILED WY N2 START] dev={dev} ({gpu}, {vgb} GB) backend={backend} smoke={args.smoke_cpu} arms={selected} T={sl} mbs={mbs} ga={max(1, eff // (mbs * sl))} steps={steps}", flush=True)  # fmt: skip

    _rd = lambda p: [d for d in p.read_text("utf-8", errors="replace").split("\n\n---\n\n") if d.strip()]  # fmt: skip
    if args.smoke_cpu and (not args.train_txt.exists() or not args.val_txt.exists()):
        tr_docs, va_docs, diabla = _p2b._load_smoke_real_corpus(Path("data/train_multidomain/general_fr.txt"))  # fmt: skip
        vocab, bpe = 512, args.out.parent / "compiled_wy_n2_smoke_bpe_v512.json"
    else:
        tr_docs, va_docs, diabla = _rd(args.train_txt), _rd(args.val_txt), _p2._load_diabla_pairs(args.diabla_jsonl)  # fmt: skip
        vocab, bpe = 8192, args.out.parent / "compiled_wy_n2_bpe_v8192.json"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tok = FastCurriculumBPE.fit_or_load(tr_docs, cache_path=bpe, vocab_size=vocab, fit_sample_bytes=16 * 1024 * 1024)  # fmt: skip
    tr_ids, va_ids = torch.tensor(tok.encode_docs(tr_docs), dtype=torch.int32), torch.tensor(tok.encode_docs(va_docs), dtype=torch.int32)  # fmt: skip
    if not args.smoke_cpu and int(va_ids.numel()) < 16 * sl + 1:
        raise RuntimeError(f"va_ids trop court : {va_ids.numel()} < {16 * sl + 1}")
    rm, n_rare_20 = _p2b._compute_rare_token_mask(tr_ids, tok.vocab_size)
    tb = _p2b._precompute_token_byte_lens(tok)
    tr_dev, ar = tr_ids.to(dev, dtype=torch.long), torch.arange(sl + 1, device=dev).unsqueeze(0)
    data: _BenchData = (tr_ids, va_ids, tok, rm, tb, diabla)
    _seed_all(args.seed)
    if cu:
        torch._dynamo.reset()
    kw = {"d_model": 64, "n_layers": 2, "n_heads_wy": 2, "d_ff": 128, "use_triton": False} if args.smoke_cpu else {"d_model": 512, "n_layers": 8, "n_heads_wy": 8, "use_triton": cu}  # fmt: skip
    model = _sl2c.build_bounds_arm("W1_klein", vocab_size=tok.vocab_size, **kw).to(dev)  # type: ignore[arg-type]
    assert isinstance(model, _sl2c.KleinBoundedWYLM)
    if not args.smoke_cpu and tok.vocab_size == 8192 and model.num_parameters() != _sl2c.EXPECTED_31M_PARAMS["W1_klein"]:  # fmt: skip
        raise RuntimeError(f"n_params={model.num_parameters()} != {_sl2c.EXPECTED_31M_PARAMS['W1_klein']}")  # fmt: skip
    base_sd = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
    comp: nn.Module = torch.compile(_p2._HiddenTrunk(model)) if cu else _p2._HiddenTrunk(model)  # type: ignore[assignment]
    wl, n_tr = mbs * (sl + 1), int(tr_dev.numel())
    xw = tr_dev[:wl].view(mbs, sl + 1) if wl <= n_tr else tr_dev[: sl + 1].expand(mbs, -1)
    _sync(dev)
    tc0 = time.perf_counter()
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
        _p2._compute_chunked_ce(comp(xw[:, :-1]), model.head.weight, xw[:, 1:]).backward()  # type: ignore[no-untyped-call]
    model.zero_grad(set_to_none=True)
    _sync(dev)
    base_comp_s, arms_res = time.perf_counter() - tc0, {}
    for i, arm in enumerate(selected):
        cs = base_comp_s if i == 0 else 0.0
        arms_res[arm] = _train_and_eval_arm(arm, model, comp, base_sd, data, tr_dev, ar, args, sl, steps, eff, mbs, dev, cs)  # fmt: skip
        meta: dict[str, object] = {
            "gpu_name": gpu, "vram_total_gb": vgb, "torch_version": torch.__version__,
            "triton_available": TRITON_AVAILABLE, "fla_available": FLA_AVAILABLE,
            "backend": backend, "tf32": cu, "smoke_cpu": args.smoke_cpu, "seed": args.seed,
            "seq_len": sl, "fixed_steps": steps, "eff_tokens_per_step": eff,
            "micro_batch_size": mbs, "grad_accum": max(1, eff // (mbs * sl)),
            "base_compile_s": round(base_comp_s, 2), "vocab_size": tok.vocab_size,
            "rare_vocab_20pct": n_rare_20, "train_tokens": int(tr_ids.numel()),
            "val_tokens": int(va_ids.numel()), "diabla_pairs": len(diabla),
            "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        }  # fmt: skip
        args.out.write_text(json.dumps({"experiment_id": "COMPILED_WY_N2_KLEIN_GPU", "meta": meta, "arms": arms_res}, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")  # fmt: skip
    if args.smoke_cpu and bpe.exists():
        bpe.unlink()
    print(f"[COMPILED WY N2 DONE] {len(arms_res)} bras -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
