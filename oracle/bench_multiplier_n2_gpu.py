"""Banc GPU `N2` Stage 2B : multiplicateur temps mural sur `FineWeb-2 FR` (`M0..M3`)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle import bench_bounds_n2_gpu as _bn2
from oracle import bench_compiled_wy_n2_gpu as _cwyn2
from oracle import bench_phase2_householder_gpu as _p2
from oracle import bench_phase2b_spinor_wy_gpu as _p2b
from oracle import compiled_wy_primitives as _cwy
from oracle import sl2c_spinor as _sl2c
from oracle.bench_n2_unified import _seed_all, _sync
from oracle.data_cleanup import FastCurriculumBPE
from oracle.fast_optim import clip_grad_norm_fast
from oracle.gauge_clock_wy import eval_repeat_rare_bpc
from oracle.householder_wy import FLA_AVAILABLE, TRITON_AVAILABLE
from oracle.radial_readout_p6 import KleinRadialNorm, RadialKleinWYLM, forward_pre_post_logits

MULT_N2_ARMS = ("M0_base", "M1_compiled_wsd", "M2_gstack_stack", "M3_embryo_stack")
_OPT_KW = {"lr_muon": 0.02, "lr_adam": 3e-3, "wd_muon": 0.01, "wd_adam": 0.01}
_SPECS_4L: tuple[tuple[int, int, _cwy.PrimitiveKind, float, float], ...] = (
    (0, 0, "induct_1", 0.0, 1e-4), (1, 1, "induct_2", -2.5, 1e-5),
    (2, 2, "induct_1", -2.5, 1e-5), (3, 3, "induct_2", -2.5, 1e-5),
)  # fmt: skip


def _wsd_sqrt_lr(frac: float, warmup: float = 0.05, quench: float = 0.20) -> float:
    """Schedule WSD (`warmup` linéaire, plateau `1.0`, quench `1 - sqrt(q)`, floor `0.01`)."""
    f, se = min(1.0, max(0.0, frac)), 1.0 - quench
    return max(0.02, f / max(warmup, 1e-6)) if f < warmup else (1.0 if f < se else max(0.01, 1.0 - math.sqrt(min(1.0, (f - se) / max(quench, 1e-6)))))  # fmt: skip


def _build_model(arm: str, vocab: int, nl: int, smoke: bool, cu: bool) -> _sl2c.KleinBoundedWYLM:
    kw = {"d_model": 64, "n_layers": nl, "n_heads_wy": 2, "d_ff": 128, "use_triton": False} if smoke else {"d_model": 512, "n_layers": nl, "n_heads_wy": 8, "use_triton": cu}  # fmt: skip
    base = _sl2c.build_bounds_arm("W1_klein", vocab_size=vocab, **kw)  # type: ignore[arg-type]
    assert isinstance(base, _sl2c.KleinBoundedWYLM)
    return base if arm == "M0_base" else RadialKleinWYLM(base.cfg, subtract_emb=False, cubic=False)


@torch.no_grad()
def _grow_radial_gstack(dst: RadialKleinWYLM, src: RadialKleinWYLM) -> None:
    """Copie Gstack exacte (`L0..L_{n-1} -> L0..L_{N-1}` + `KleinRadialNorm`)."""
    n_s, n_b = len(src.blocks), len(dst.blocks)
    if n_b % n_s != 0:
        raise ValueError(f"Gstack exige n_big ({n_b}) multiple de n_small ({n_s})")
    dst.emb.weight.copy_(src.emb.weight)
    dst.norm_f.load_state_dict(src.norm_f.state_dict())
    if not dst.cfg.tie_weights:
        dst.head.weight.copy_(src.head.weight)
    for i in range(n_b):
        dst.blocks[i].load_state_dict(src.blocks[i % n_s].state_dict())


@torch.no_grad()
def _migrate_gstack_optimizer(dst_opt: _sl2c.BoundsMuonAdamW, src_opt: _sl2c.BoundsMuonAdamW, dst_m: nn.Module, src_m: nn.Module) -> None:  # fmt: skip
    """Migre les états `AdamW` (`emb`, `norm_f`, `L0..3`) et buffers `Muon` (`L0..3`) sans choc."""
    s_nm, d_map = {id(p): n for n, p in src_m.named_parameters()}, dict(dst_m.named_parameters())
    dst_opt.adam.state.update({d_map[nm]: {k: (v.detach().clone() if isinstance(v, Tensor) else v) for k, v in st.items()} for sp, st in src_opt.adam.state.items() if st and (nm := s_nm.get(id(sp))) in d_map})  # fmt: skip
    d_nm, s_buf = {id(p): n for n, p in dst_m.named_parameters()}, {s_nm[id(p)]: b.bufs[i] for b in src_opt.buckets for i, p in enumerate(b.params) if id(p) in s_nm}  # fmt: skip
    [b.bufs[i].copy_(s_buf[nm]) for b in dst_opt.buckets for i, p in enumerate(b.params) if (nm := d_nm.get(id(p))) in s_buf]  # fmt: skip


def _rebind_frozen_handle(dst: RadialKleinWYLM, src: RadialKleinWYLM, hdl: _cwy.CompiledHeadHandle) -> _cwy.CompiledHeadHandle:  # fmt: skip
    """Transfère les tranches gelées `L0..L3` et leurs snapshots originaux vers `dst` (`8L`)."""
    im, dm = {id(p): n for n, p in src.named_parameters()}, dict(dst.named_parameters())
    frz = tuple(_cwy._FrozenSlice(dm[im[id(f.param)]], f.sl, f.snapshot) for f in hdl._frozen_slices)  # fmt: skip
    outs = tuple(_cwy._CompiledOutputSlice(_cwy._unwrap_linear(_cwy._get_wy_layer(dst, s.layer_idx).w_o).weight, o.sl) for s, o in zip(hdl.specs, hdl._output_slices, strict=True))  # fmt: skip
    return _cwy.CompiledHeadHandle(hdl.specs, frz, outs)


def _sample_procedural_binding_batch(tr_dev: Tensor, sep_pool: Tensor, vocab_size: int, eos_id: int, sl: int, mbs: int, dev: torch.device, gen: torch.Generator) -> tuple[Tensor, Tensor]:  # fmt: skip
    """Génère `(batch [mbs, sl+1], wts [mbs, sl])` : bruit=0.0, répétitions=8.0, prose=1.0."""
    idx = torch.randint(0, max(1, int(tr_dev.numel()) - sl - 1), (mbs,), device=dev, generator=gen)
    batch, kp, half = tr_dev[idx.unsqueeze(1) + torch.arange(sl + 1, device=dev).unsqueeze(0)].clone(), min(8, max(1, sl // 16)), (sl + 1) // 2  # fmt: skip
    wts, stride = torch.ones((mbs, sl), device=dev, dtype=torch.float32), half // kp
    if stride < 6:
        return batch, wts
    has_e = 0 <= eos_id < vocab_size
    span, bases = max(1, stride - 5), torch.arange(kp, device=dev).unsqueeze(0) * stride
    o1, o2 = bases + torch.randint(0, span, (mbs, kp), device=dev, generator=gen), half + bases + torch.randint(0, span, (mbs, kp), device=dev, generator=gen)  # fmt: skip
    raw = torch.randint(0, max(1, vocab_size - int(has_e)), (mbs, kp, 5), device=dev, generator=gen)  # fmt: skip
    kv = raw + (raw >= eos_id).long() if has_e else raw
    sp = sep_pool[torch.randint(0, int(sep_pool.numel()), (mbs, kp), device=dev, generator=gen)].unsqueeze(-1)  # fmt: skip
    pairs, offs = torch.cat((kv[..., :2], sp, kv[..., 2:]), dim=-1), torch.arange(6, device=dev).view(1, 1, 6)  # fmt: skip
    bi = torch.arange(mbs, device=dev).view(mbs, 1, 1).expand(mbs, kp, 6)
    batch[bi, o1.unsqueeze(-1) + offs] = batch[bi, o2.unsqueeze(-1) + offs] = pairs
    for p_t, val in ((o1.unsqueeze(-1) + torch.arange(-1, 5, device=dev).view(1, 1, 6), 0.0), (o2.unsqueeze(-1) + torch.arange(-1, 2, device=dev).view(1, 1, 3), 0.0), (o2.unsqueeze(-1) + torch.arange(2, 5, device=dev).view(1, 1, 3), 8.0)):  # fmt: skip
        ok = (p_t >= 0) & (p_t < sl)
        wts[bi[..., : p_t.shape[-1]][ok], p_t[ok]] = val
    return batch, wts


def _compute_chunked_ce_weighted(h: Tensor, hw: Tensor, tgt: Tensor, wts: Tensor, ch: int = 2048) -> Tensor:  # fmt: skip
    fh, ft, fw = h.reshape(-1, h.shape[-1]), tgt.reshape(-1), wts.reshape(-1).float()
    acc = fh.new_zeros((), dtype=torch.float32)
    for st in range(0, int(ft.numel()), ch):
        en = min(st + ch, int(ft.numel()))
        acc = acc + (F.cross_entropy(F.linear(fh[st:en], hw).float(), ft[st:en], reduction="none") * fw[st:en]).sum()  # fmt: skip
    return acc / fw.sum().clamp_min(1.0)


@torch.inference_mode()
def _eval_p6_prompt_entropy(model: _sl2c.KleinBoundedWYLM, tok: FastCurriculumBPE, dev: torch.device) -> dict[str, object]:  # fmt: skip
    """Mesure entropie moyenne et norme pré/post readout sur `A_sky` vs `F_ignorance` (`P6`)."""
    was_t, out = model.training, {}
    model.eval()
    try:
        for name, prompt in (p for p in _p2.PROSE_PROMPTS if p[0] in ("A_sky", "F_ignorance")):
            ids = [i for i in tok.encode_docs([prompt]) if i != tok.eos_id] or [0]
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                lg, pre, post = forward_pre_post_logits(model, torch.tensor([ids], device=dev, dtype=torch.long))  # fmt: skip
            pr = F.softmax(lg[0, -1].float(), dim=-1)
            out[name] = {"entropy": round(float(-(pr * pr.clamp_min(1e-12).log()).sum().item()), 4), "max_prob": round(float(pr.max().item()), 4), "pre_norm": round(float(pre[0, -1].float().norm().item()), 4), "post_norm": round(float(post[0, -1].float().norm().item()), 4)}  # fmt: skip
        res: dict[str, object] = {"prompts": out, "delta_entropy_f_minus_a": round(float(out["F_ignorance"]["entropy"]) - float(out["A_sky"]["entropy"]), 4)}  # fmt: skip
        return (res | {"final_kappa": round(float(model.norm_f.kappa().item()), 4), "final_scale": round(float(model.norm_f.scale().item()), 4)}) if isinstance(model.norm_f, KleinRadialNorm) else res  # fmt: skip
    finally:
        if was_t:
            model.train()


def _warmup_compile(model: _sl2c.KleinBoundedWYLM, opt: _sl2c.BoundsMuonAdamW, xw: Tensor, cu: bool) -> tuple[nn.Module, float]:  # fmt: skip
    comp: nn.Module = torch.compile(_p2._HiddenTrunk(model)) if cu else _p2._HiddenTrunk(model)  # type: ignore[assignment]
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


def _compute_wall_multipliers(arms_res: dict[str, dict[str, object]]) -> dict[str, object] | None:
    """Calcule `t(M0) / t_to_m0_bpc_s` par interpolation linéaire sur les courbes réelles."""
    m0 = arms_res.get("M0_base")
    if m0 is None or not isinstance(m0.get("curve"), list) or not m0["curve"]:
        return None
    mc, per = m0["curve"], {}
    m0_t, m0_bpc = float(mc[-1][0]), float(mc[-1][3])
    for arm, rec in arms_res.items():
        cv = rec.get("curve")
        if not isinstance(cv, list) or not cv:
            continue
        t_r = next((float(pt[0]) if (i == 0 or float(cv[i - 1][3]) <= m0_bpc) else float(cv[i - 1][0]) + ((float(cv[i - 1][3]) - m0_bpc) / max(float(cv[i - 1][3]) - float(pt[3]), 1e-12)) * (float(pt[0]) - float(cv[i - 1][0])) for i, pt in enumerate(cv) if float(pt[3]) <= m0_bpc), None)  # fmt: skip
        per[arm] = {"final_bpc_4w": round(float(cv[-1][3]), 4), "t_to_m0_bpc_s": None if t_r is None else round(t_r, 3), "wall_clock_multiplier": None if t_r is None else round(m0_t / max(t_r, 1e-6), 4)}  # fmt: skip
    return {"m0_final_t_s": round(m0_t, 3), "m0_final_bpc_4w": round(m0_bpc, 4), "arms": per}


def _train_and_eval_arm(arm: str, data: _cwyn2._BenchData, tr_dev: Tensor, sep_pool: Tensor, ar: Tensor, args: argparse.Namespace, sl: int, eff: int, mbs: int, dev: torch.device) -> dict[str, object]:  # fmt: skip
    """Entraîne `arm` à temps mural égal (`wall_s`, `switch_s` inclus) puis évalue eager."""
    _, va, tok, rm, tb, diabla = data
    seed, smoke, cu, wb = args.seed, args.smoke_cpu, dev.type == "cuda", float(args.wall_s)
    n_big, n_sm, is_gs, emb_dur_s = (4 if smoke else 8), (2 if smoke else 4), arm in ("M2_gstack_stack", "M3_embryo_stack"), (min(30.0, 0.45 * wb) if arm == "M3_embryo_stack" else 0.0)  # fmt: skip
    _seed_all(seed)
    if cu:
        torch._dynamo.reset()
    m_big = _build_model(arm, tok.vocab_size, n_big, smoke, cu).to(dev)
    assert (not m_big.cfg.tie_weights) or (m_big.head.weight is m_big.emb.weight)
    exp_p = _sl2c.EXPECTED_31M_PARAMS["W1_klein"] - (0 if arm == "M0_base" else 510)
    if not smoke and tok.vocab_size == 8192 and m_big.num_parameters() != exp_p:
        raise RuntimeError(f"{arm} n_params={m_big.num_parameters()} != {exp_p}")
    n_params, sbytes, wl, n_tr = m_big.num_parameters(), _sl2c.compute_model_state_bytes(m_big, batch_size=1), mbs * (sl + 1), int(tr_dev.numel())  # fmt: skip
    xw, hdl, m_sm, opt_big = (tr_dev[:wl].view(mbs, sl + 1) if wl <= n_tr else tr_dev[: sl + 1].expand(mbs, -1)), None, None, None  # fmt: skip
    if is_gs:
        assert isinstance(m_big, RadialKleinWYLM)
        opt_big = _sl2c.build_bounds_optimizer(m_big, **_OPT_KW)
        comp_big, comp_s = _warmup_compile(m_big, opt_big, xw, cu)
        _seed_all(seed)
        m_sm = _build_model(arm, tok.vocab_size, n_sm, smoke, cu).to(dev)  # type: ignore[assignment]
        assert isinstance(m_sm, RadialKleinWYLM)
        specs = tuple(_cwy.CompiledHeadSpec(l, h, k, True, bb, dt) for l, h, k, bb, dt in _SPECS_4L if l < n_sm and h < m_sm.cfg.n_heads)  # fmt: skip
        hdl = _cwy.compile_wy_primitives(m_sm, specs, seed=seed)
        opt = _sl2c.build_bounds_optimizer(m_sm, **_OPT_KW)
        comp_cur, c_s = _warmup_compile(m_sm, opt, xw, cu)
        comp_s, model = comp_s + c_s, m_sm
    else:
        specs = tuple(_cwy.CompiledHeadSpec(l, h, k, True, bb, dt) for l, h, k, bb, dt in _SPECS_4L if l < n_big and h < m_big.cfg.n_heads) if arm == "M1_compiled_wsd" else ()  # fmt: skip
        hdl = _cwy.compile_wy_primitives(m_big, specs, seed=seed) if specs else None
        opt = _sl2c.build_bounds_optimizer(m_big, **_OPT_KW)
        comp_big, comp_s = _warmup_compile(m_big, opt, xw, cu)
        comp_cur, model = comp_big, m_big

    _sync(dev)
    g0, ga, nw_ck = _bn2._dynamo_graphs(cu), max(1, eff // (mbs * sl)), (2 if smoke else 16)
    if cu:
        torch.cuda.reset_peak_memory_stats(dev)
    ck_ts, gen = [wb * f for f in (1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 11 / 12, 1.0)], torch.Generator(device=dev).manual_seed(seed + 101)  # fmt: skip
    curve, s_steps, switched, train_s, switch_s, last_l, sw_t = [], 6, (not is_gs), 0.0, 0.0, 0.0, 0.0  # fmt: skip
    step = toks = emb_st = ck_i = sw_step = 0
    model.train()
    while (step < s_steps) if smoke else ((train_s + switch_s) < wb):
        tot_t = train_s + switch_s
        frac = (step / float(s_steps)) if smoke else (tot_t / wb)
        use_emb = (arm == "M3_embryo_stack") and ((step == 0) if smoke else (tot_t < emb_dur_s))
        if (not switched) and ((step >= 3) if smoke else (tot_t >= 0.45 * wb)):
            _sync(dev)
            ts0 = time.perf_counter()
            assert m_sm is not None and isinstance(m_big, RadialKleinWYLM) and hdl is not None and opt_big is not None  # fmt: skip
            _grow_radial_gstack(m_big, m_sm)
            hdl = _rebind_frozen_handle(m_big, m_sm, hdl)
            _migrate_gstack_optimizer(opt_big, opt, m_big, m_sm)
            del opt, m_sm
            m_sm, opt, model, comp_cur, switched, sw_step, opt_big = None, opt_big, m_big, comp_big, True, step, None  # fmt: skip
            model.train()
            if cu:
                torch.cuda.empty_cache()
            _sync(dev)
            switch_s += time.perf_counter() - ts0
            sw_t = tot_t = train_s + switch_s
        rw = (0.15 + 0.85 * min(1.0, ((step - sw_step) / 1.0) if smoke else ((tot_t - sw_t) / max(0.05 * wb, 1e-6)))) if (is_gs and switched) else 1.0  # fmt: skip
        t_st = time.perf_counter()
        opt.set_lr_scale(_wsd_sqrt_lr(frac) * rw)
        opt.zero_grad()
        sloss_t = torch.zeros((), device=dev, dtype=torch.float32)
        for _ in range(ga):
            if use_emb:
                b, wts = _sample_procedural_binding_batch(tr_dev, sep_pool, tok.vocab_size, tok.eos_id, sl, mbs, dev, gen)  # fmt: skip
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                    loss = _compute_chunked_ce_weighted(comp_cur(b[:, :-1]), model.head.weight, b[:, 1:], wts) / float(ga)  # fmt: skip
            else:
                b = tr_dev[torch.randint(0, max(1, n_tr - sl - 1), (mbs,), device=dev, generator=gen).unsqueeze(1) + ar]  # fmt: skip
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                    loss = _p2._compute_chunked_ce(comp_cur(b[:, :-1]), model.head.weight, b[:, 1:]) / float(ga)  # fmt: skip
            loss.backward()  # type: ignore[no-untyped-call]
            sloss_t, toks = sloss_t + loss.detach(), toks + mbs * sl
        if hdl is not None:
            hdl.zero_frozen_grads()
        clip_grad_norm_fast(model.parameters(), 1.0)
        opt.step()
        if hdl is not None:
            hdl.restore_frozen_cores()
        _sync(dev)
        train_s, step, emb_st = train_s + (time.perf_counter() - t_st), step + 1, emb_st + int(use_emb)  # fmt: skip
        tot_t = train_s + switch_s
        last_l = float(sloss_t.item()) if ((smoke and step == s_steps) or (not smoke and tot_t >= wb)) else last_l  # fmt: skip
        if (step in (3, s_steps)) if smoke else (ck_i < len(ck_ts) and tot_t >= ck_ts[ck_i]):
            curve.append([round(tot_t, 3), step, toks, round(_cwyn2._eval_val_and_repeat_batched(model, va, rm, tb, sl, dev, nw_ck)[0], 4)])  # fmt: skip
            while ck_i < len(ck_ts) and tot_t >= ck_ts[ck_i]:
                ck_i += 1
            model.train()

    tot_t = train_s + switch_s
    if (not curve) or int(curve[-1][1]) != step:
        curve.append([round(tot_t, 3), step, toks, round(_cwyn2._eval_val_and_repeat_batched(model, va, rm, tb, sl, dev, nw_ck)[0], 4)])  # fmt: skip
    xg, vram = max(0, _bn2._dynamo_graphs(cu) - g0), (float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2) if cu else 0.0)  # fmt: skip
    drift = hdl.max_frozen_drift() if hdl is not None else 0.0
    if hdl is not None and drift != 0.0:
        raise RuntimeError(f"Dérive des cœurs gelés sur {arm}: {drift}")
    del opt, comp_big, comp_cur
    if cu:
        torch.cuda.empty_cache()

    ew, tw, dn, nw, ww, gt = (2, 2, 6, 2, 2, 16) if smoke else (16, 6, 120, 16, 8, 64)
    rw_n, bi = min(4, nw), 16 if smoke else 64
    er, _, _ = _p2b._eval_val_rich(model, va, tok, rm, tb, seq_len=sl, device=dev, max_windows=ew, burn_in=bi)  # fmt: skip
    rr, tr = eval_repeat_rare_bpc(model, va, rm, tb, seq_len=sl, device=dev, max_windows=ew), _p2._eval_ttt_fk_on_model(model, va, tok, seq_len=sl, device=dev, n_windows=tw)  # fmt: skip
    dr, nr = _p2b._eval_diabla_p2_rich(model, diabla, tok, tb, va, seq_len=sl, device=dev, max_pairs=dn), _p2b._eval_needle_4k(model, va, tok, seq_len=sl, device=dev, n_windows=nw, seed=seed)  # fmt: skip
    nrr = _cwyn2._eval_needle_4k_repeat(model, va, tok, sl, dev, rw_n, seed)
    gs = _cwy.measure_head_gate_stats(model, specs, *(t.to(dev) for t in _cwyn2._build_needle_gate_batch(va, tok, sl, rw_n, seed))) if specs else None  # fmt: skip
    wr, gr = _bn2._eval_w8a8_bounds(model, va, tb, sl, dev, ww), _p2b._generate_samples_uncompiled(model, tok, device=dev, max_new_tokens=gt)  # fmt: skip
    gr["prompt_entropy_p6"] = _eval_p6_prompt_entropy(model, tok, dev)
    del model
    gc.collect()
    if cu:
        torch.cuda.empty_cache()
    tps = float(toks) / max(tot_t, 1e-6)
    print(f"  [{arm}] p={n_params:,} st={step} emb_st={emb_st} {tps / 1000:.1f}Kt/s sw={switch_s:.2f}s drift={drift} bpc={er['val_bpc_raw']} rep_g={rr['repeat_gain_bpc']} ndl={nr['needle_4k_delta_nll_bits']} q12=({nrr['delta_nll_bits_q1']},{nrr['delta_nll_bits_q2']})", flush=True)  # fmt: skip
    return {
        "arm": arm, "n_params": n_params, "steps": step, "embryo_steps": emb_st, "wall_s_excl_compile": round(train_s, 3),
        "switch_s": round(switch_s, 3), "wall_incl_switch_s": round(tot_t, 3), "compile_s": round(comp_s, 2),
        "extra_dynamo_graphs": xg, "max_frozen_drift": drift, "tok_per_s": round(tps, 1), "tokens_seen": toks,
        "peak_vram_mb": round(vram, 1), "state_bytes_o1": sbytes, "last_loss": round(last_l, 4), "curve": curve,
        "specs": [{"layer": s.layer_idx, "head": s.head_idx, "kind": s.kind, "freeze": s.freeze_core} for s in specs],
        "eval_raw": er, "repeat_rare": rr, "ttt_fk": tr, "diabla_p2": dr, "needle_4k": nr,
        "needle_4k_repeat": nrr, "gate_stats_needle": gs, "w8a8": wr, "generations": gr,
    }  # fmt: skip


def main() -> None:
    """Point d'entrée CLI du banc GPU `N2` Stage 2B (Multiplicateur temps mural)."""
    ap = argparse.ArgumentParser(description="Banc GPU N2 Stage 2B : multiplicateur temps mural")
    for k, d in (("--arms", ",".join(MULT_N2_ARMS)), ("--train-txt", "data/cache/p2_clean_fr_train.txt"), ("--val-txt", "data/cache/p2_clean_fr_val.txt"), ("--diabla-jsonl", "data/corpora/diabla/diabla_noisy_fr.jsonl"), ("--out", "experiments/research/results/bench_multiplier_n2_gpu.json")):  # fmt: skip
        ap.add_argument(k, type=(str if k == "--arms" else Path), default=(d if k == "--arms" else Path(d)))  # fmt: skip
    for k, d in (("--seq-len", 4096), ("--eff-tokens-per-step", 65_536), ("--micro-batch-size", 0), ("--seed", 0)):  # fmt: skip
        ap.add_argument(k, type=int, default=d)
    ap.add_argument("--wall-s", type=float, default=180.0)
    ap.add_argument("--smoke-cpu", action="store_true")
    args = ap.parse_args()
    sel, dev = [a.strip() for a in args.arms.split(",") if a.strip()], torch.device("cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))  # fmt: skip
    if not sel or any(a not in MULT_N2_ARMS for a in sel) or args.wall_s <= 0.0:
        raise ValueError(f"Arguments invalides : arms={sel}, wall_s={args.wall_s}")
    cu = dev.type == "cuda"
    if cu:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    backend, (gpu, vgb) = _bn2._active_backend(dev), ((torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / (1024.0**3), 2)) if cu else ("cpu", 0.0))  # fmt: skip
    if cu and backend != "fla_chunk_gdr":
        raise RuntimeError(f"Backend GPU requis: fla_chunk_gdr, reçu: {backend}")
    sl, mbs = (64, 2) if args.smoke_cpu else (args.seq_len, args.micro_batch_size or (16 if vgb >= 35.0 else (8 if vgb >= 20.0 else 4)))  # fmt: skip
    eff, t_all = (mbs * sl if args.smoke_cpu else args.eff_tokens_per_step), time.perf_counter()
    print(f"[MULT N2 START] dev={dev} ({gpu}, {vgb} GB) backend={backend} smoke={args.smoke_cpu} arms={sel} T={sl} mbs={mbs} ga={max(1, eff // (mbs * sl))} wall_s={args.wall_s}", flush=True)  # fmt: skip
    _rd = lambda p: [d for d in p.read_text("utf-8", errors="replace").split("\n\n---\n\n") if d.strip()]  # fmt: skip
    if args.smoke_cpu and (not args.train_txt.exists() or not args.val_txt.exists()):
        tr_docs, va_docs, diabla = _p2b._load_smoke_real_corpus(Path("data/train_multidomain/general_fr.txt"))  # fmt: skip
        vocab, bpe = 512, args.out.parent / "mult_n2_smoke_bpe_v512.json"
    else:
        tr_docs, va_docs, diabla = _rd(args.train_txt), _rd(args.val_txt), _p2._load_diabla_pairs(args.diabla_jsonl)  # fmt: skip
        vocab, bpe = 8192, args.out.parent / "mult_n2_bpe_v8192.json"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tok = FastCurriculumBPE.fit_or_load(tr_docs, cache_path=bpe, vocab_size=vocab, fit_sample_bytes=16 * 1024 * 1024)  # fmt: skip
    tr_ids, va_ids = torch.tensor(tok.encode_docs(tr_docs), dtype=torch.int32), torch.tensor(tok.encode_docs(va_docs), dtype=torch.int32)  # fmt: skip
    if not args.smoke_cpu and int(va_ids.numel()) < 16 * sl + 1:
        raise RuntimeError(f"va_ids trop court : {va_ids.numel()} < {16 * sl + 1}")
    rm, n_rare = _p2b._compute_rare_token_mask(tr_ids, tok.vocab_size)
    tb, tr_dev, cnt = _p2b._precompute_token_byte_lens(tok), tr_ids.to(dev, dtype=torch.long), torch.bincount(tr_ids.to(torch.long).reshape(-1), minlength=tok.vocab_size)  # fmt: skip
    if 0 <= tok.eos_id < tok.vocab_size:
        cnt[tok.eos_id] = -1
    sep_pool, ar, data, arms_res = torch.topk(cnt, k=min(64, max(1, tok.vocab_size - 1))).indices.to(dev, torch.long), torch.arange(sl + 1, device=dev).unsqueeze(0), (tr_ids, va_ids, tok, rm, tb, diabla), {}  # fmt: skip
    for arm in sel:
        arms_res[arm] = _train_and_eval_arm(arm, data, tr_dev, sep_pool, ar, args, sl, eff, mbs, dev)  # fmt: skip
        meta: dict[str, object] = {
            "gpu_name": gpu, "vram_total_gb": vgb, "torch_version": torch.__version__, "triton_available": TRITON_AVAILABLE,
            "fla_available": FLA_AVAILABLE, "backend": backend, "tf32": cu, "smoke_cpu": args.smoke_cpu, "seed": args.seed,
            "seq_len": sl, "wall_s": args.wall_s, "eff_tokens_per_step": eff, "micro_batch_size": mbs,
            "grad_accum": max(1, eff // (mbs * sl)), "vocab_size": tok.vocab_size, "rare_vocab_20pct": n_rare,
            "train_tokens": int(tr_ids.numel()), "val_tokens": int(va_ids.numel()), "diabla_pairs": len(diabla),
            "wall_multipliers": _compute_wall_multipliers(arms_res), "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        }  # fmt: skip
        tmp_out = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp_out.write_text(json.dumps({"experiment_id": "MULTIPLIER_N2_STAGE2B_GPU", "meta": meta, "arms": arms_res}, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")  # fmt: skip
        tmp_out.replace(args.out)
    if args.smoke_cpu and bpe.exists():
        bpe.unlink()
    print(f"[MULT N2 DONE] {len(arms_res)} bras -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
