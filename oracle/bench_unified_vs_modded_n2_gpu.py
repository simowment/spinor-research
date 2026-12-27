"""Banc GPU `N2` loyal : `UnifiedODLM` (`Gnomonic-Klein`) vs `ModdedNanoGPTCore` SOTA."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle import bench_bounds_n2_gpu as _bn2
from oracle import bench_compiled_wy_n2_gpu as _cwyn2
from oracle import bench_lie_depth_n2_gpu as _ld
from oracle import bench_multiplier_n2_gpu as _mn2
from oracle import bench_phase2_householder_gpu as _p2
from oracle import bench_phase2b_spinor_wy_gpu as _p2b
from oracle import sl2c_spinor as _sl2c
from oracle import unified_od_lm as _uod
from oracle.bench_n2_unified import _seed_all, _sync
from oracle.data_cleanup import FastCurriculumBPE
from oracle.fast_optim import clip_grad_norm_fast
from oracle.householder_wy import FLA_AVAILABLE, TRITON_AVAILABLE
from oracle.looped_spinor_wy import (
    compute_sqnr_db,
    quantize_act_a8_symmetric,
    quantize_weight_w8_per_channel,
)

_LN2 = 0.6931471805599453


@dataclass(frozen=True)
class _CompatCfg:
    k_train: int
    dt_train: float


class _DuelEvalAdapter(nn.Module):
    """Adapte les 3 familles `A0..A3` aux évaluateurs réutilisés de `bench_lie_depth_n2_gpu`."""

    def __init__(self, m: _uod.AnyDuelModel) -> None:
        super().__init__()
        self.m, self.is_gpt = m, isinstance(m, _uod.ModdedNanoGPTCore)
        self.is_gk = isinstance(m, _uod.UnifiedODLM)
        self.mode = "gk" if self.is_gk else "euler"
        dt = 1.0 if self.is_gpt else (m.cfg.eff_dt if self.is_gk else m.cfg.dt_train)  # type: ignore[union-attr]
        self.cfg = _CompatCfg(1 if self.is_gpt else m.cfg.k_train, dt)  # type: ignore[union-attr]

    def forward(self, x: Tensor, *, n_loops: int | None = None, dt: float | None = None) -> Tensor:
        return self.m(x) if self.is_gpt else self.m(x, n_loops=n_loops, dt=dt)  # type: ignore[operator, no-any-return]

    def forward_logits_hidden_drift(
        self, x: Tensor, *, n_loops: int | None = None, dt: float | None = None
    ) -> tuple[Tensor, Tensor, float | None]:
        if isinstance(self.m, _uod.ModdedNanoGPTCore):
            h = self.m(x, return_hidden=True)
            return self.m.apply_softcap(self.m.head(h)), h, None
        return self.m.forward_logits_hidden_drift(x, n_loops=n_loops, dt=dt)

    def init_decode_states(self, bsz: int, dev: torch.device, dtype: torch.dtype) -> object:
        return self.m.init_decode_states(bsz, dev, dtype)

    def step_decode(self, tok: Tensor, st: object) -> tuple[Tensor, Tensor, object]:
        return self.m.step_decode(tok, st)  # type: ignore[arg-type, return-value]


class _TrunkHidden(nn.Module):
    def __init__(self, m: _uod.AnyDuelModel) -> None:
        super().__init__()
        self.m = m

    def forward(self, ids: Tensor) -> Tensor:
        return self.m(ids, return_hidden=True)


def _chunked_ce(h: Tensor, hw: Tensor, tgt: Tensor, sc: float | None, ck: int = 2048) -> Tensor:
    fh, ft = h.reshape(-1, h.shape[-1]), tgt.reshape(-1)
    n, tot = int(ft.numel()), fh.new_zeros((), dtype=torch.float32)
    for s in range(0, n, ck):
        lg = F.linear(fh[s : s + ck], hw)
        lg = lg if sc is None else float(sc) * torch.tanh(lg / float(sc))
        tot = tot + F.cross_entropy(lg.float(), ft[s : s + ck], reduction="sum")
    return tot / float(max(1, n))


@torch.inference_mode()
def _eval_w8a8(
    m: _uod.AnyDuelModel, va: Tensor, tb: Tensor, sl: int, dev: torch.device, nw_max: int
) -> dict[str, object]:
    """Quantifie toutes les `nn.Linear` du tronc (hors `head`) et vérifie la restauration exacte."""
    nw = min(nw_max, max(1, (int(va.numel()) - 1) // sl))
    tg = [(n, md) for n, md in m.named_modules() if isinstance(md, nn.Linear) and n != "head"]
    op = {n: md.weight for n, md in tg}
    w0 = {n: p.detach().clone() for n, p in op.items()}
    w8 = {n: nn.Parameter(quantize_weight_w8_per_channel(p), False) for n, p in w0.items()}
    nb = nq = npk = 0.0
    tbt, sqs, wt = 0, [], m.training
    m.eval()
    try:
        for w in range(nw):
            ch = va[w * sl : (w + 1) * sl + 1].to(dev, torch.long)
            x, y = ch[:-1].unsqueeze(0), ch[1:]
            tbt += _p2b._seq_byte_len(tb, y.tolist())
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                nb += float(F.cross_entropy(m(x)[0].float(), y, reduction="sum"))
                for is_pt in (False, True):
                    hs, sw, mode = [], [], ("per_token" if is_pt else "per_tensor")
                    for n, md in tg:
                        md.weight = w8[n]

                        def _hk(_m: nn.Module, a: tuple[Tensor, ...], d: str = mode, r: bool = not is_pt, o: list[float] = sw) -> Tensor:  # fmt: skip
                            q = quantize_act_a8_symmetric(a[0], mode=d)
                            if r:
                                o.append(compute_sqnr_db(a[0].detach().float(), q.detach().float()))  # fmt: skip
                            return q

                        hs.append(md.register_forward_pre_hook(_hk))
                    try:
                        val = float(F.cross_entropy(m(x)[0].float(), y, reduction="sum"))
                        if is_pt:
                            npk += val
                        else:
                            nq, sqs = nq + val, sqs + sw
                    finally:
                        [h.remove() for h in hs]
                        for n, md in tg:
                            md.weight = op[n]
    finally:
        for n, md in tg:
            md.weight = op[n]
        if wt:
            m.train()
    rd = max(float((md.weight.detach() - w0[n]).abs().max()) for n, md in tg)
    b0, bq, bk = ((v / _LN2) / max(1, tbt) for v in (nb, nq, npk))
    return {"n_windows": nw, "n_quant_layers": len(tg), "bpb_base": round(b0, 4), "w8a8_delta_bpb": round(bq - b0, 4), "w8a8_ptok_delta_bpb": round(bk - b0, 4), "min_sqnr_per_tensor_db": round(min(sqs), 3) if sqs else None, "mean_sqnr_per_tensor_db": round(sum(sqs) / len(sqs), 3) if sqs else None, "weights_restored_ok": rd == 0.0}  # fmt: skip


@torch.inference_mode()
def _probe_inference(
    m: _uod.AnyDuelModel, va: Tensor, dev: torch.device, ctxs: tuple[int, ...], ng: int
) -> dict[str, object]:
    """Mesure VRAM & `ms/tok` réels (`B=1`) : cache KV `O(T)` vs état fixe `O(1)`."""
    cu, wt, out = dev.type == "cuda", m.training, {}
    dt_s = torch.bfloat16 if cu else torch.float32
    m.eval()
    try:
        for tl in ctxs:
            if cu:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            pf, st = va[:tl].to(dev, torch.long).unsqueeze(0), m.init_decode_states(1, dev, dt_s)
            if isinstance(m, _uod.ModdedNanoGPTCore):
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                    _, _, st = m.prefill_kv(pf, st)  # type: ignore[arg-type]
                pmode, sb = (
                    "real_kv_prefill",
                    sum(
                        int(k.numel() * k.element_size() + v.numel() * v.element_size())
                        for k, v in st
                    ),
                )  # type: ignore[union-attr]
            else:
                for i in range(min(tl, 8)):
                    with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                        _, _, st = m.step_decode(pf[:, i], st)  # type: ignore[arg-type]
                pmode = "o1_fixed_state"
                sb = sum(
                    int(t.numel() * t.element_size())
                    for s in st
                    for t in (s.s_mat, s.conv_q, s.conv_k, s.conv_v)
                    if t is not None
                )  # type: ignore[union-attr]
            tok1 = pf[:, -1]
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                _, _, _ = m.step_decode(tok1, st)  # type: ignore[arg-type]
            if cu:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            _sync(dev)
            t0 = time.perf_counter()
            for _ in range(ng):
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                    _, _, st = m.step_decode(tok1, st)  # type: ignore[arg-type]
            _sync(dev)
            ms = 1000.0 * (time.perf_counter() - t0) / max(1, ng)
            vr = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2) if cu else 0.0
            out[f"T{tl}"] = {"ctx_len": tl, "mode": pmode, "state_mb": round(sb / (1024.0**2), 3), "ms_per_tok": round(ms, 3), "peak_vram_mb": round(vr, 1)}  # fmt: skip
            del st
    finally:
        if wt:
            m.train()
    return out


def _train_and_eval_arm(
    arm: str, data: _cwyn2._BenchData, tr_dev: Tensor, ar: Tensor, sl: int,
    wall_s: float, eff: int, mbs: int, dev: torch.device, seed: int, smoke: bool, ds: int,
) -> dict[str, object]:  # fmt: skip
    _, va, tok, rm, tb, diabla = data
    cu = dev.type == "cuda"
    _seed_all(seed)
    if cu:
        torch._dynamo.reset()
    kw = {"d_model": 64, "n_heads": 4, "d_ff": 128, "d_sphere": min(ds, 64), "use_triton": False} if smoke else {"d_model": 512, "n_heads": 8, "d_ff": 1344, "d_sphere": ds, "use_triton": cu}  # fmt: skip
    m = _uod.build_duel_arm(arm, vocab_size=tok.vocab_size, tie_weights=False, **kw).to(dev)  # type: ignore[arg-type]
    assert m.head.weight is not m.emb.weight
    adp, sc = _DuelEvalAdapter(m), (m.cfg.logit_softcap if isinstance(m, _uod.ModdedNanoGPTCore) else None)  # fmt: skip
    opt = _sl2c.build_bounds_optimizer(m, **_mn2._OPT_KW)
    comp: nn.Module = torch.compile(_TrunkHidden(m)) if cu else _TrunkHidden(m)  # type: ignore[assignment]
    wl, n_tr = mbs * (sl + 1), int(tr_dev.numel())
    xw = tr_dev[:wl].view(mbs, sl + 1) if wl <= n_tr else tr_dev[: sl + 1].expand(mbs, -1)
    _sync(dev)
    t0 = time.perf_counter()
    opt.zero_grad()
    with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
        _chunked_ce(comp(xw[:, :-1]), m.head.weight, xw[:, 1:], sc).backward()
    with torch.no_grad():
        for bkt in opt.buckets:
            _ = opt._ns5_fn(torch.zeros_like(bkt.bufs), opt.ns_steps)
    opt.zero_grad()
    _sync(dev)
    comp_s, g0, ga = time.perf_counter() - t0, _bn2._dynamo_graphs(cu), max(1, eff // (mbs * sl))
    if cu:
        torch.cuda.reset_peak_memory_stats(dev)
    ck_ts, gen = [wall_s * f for f in (0.25, 0.50, 0.75, 1.0)], torch.Generator(device=dev).manual_seed(seed + 101)  # fmt: skip
    curve, s_st, train_s, step, toks, ck_i, last_l = [], 3, 0.0, 0, 0, 0, 0.0
    m.train()
    while (step < s_st) if smoke else (train_s < wall_s):
        t_st = time.perf_counter()
        opt.set_lr_scale(_mn2._wsd_sqrt_lr((step / float(s_st)) if smoke else (train_s / wall_s)))
        opt.zero_grad()
        sloss = torch.zeros((), device=dev, dtype=torch.float32)
        for _ in range(ga):
            idx = torch.randint(0, max(1, n_tr - sl - 1), (mbs,), device=dev, generator=gen)
            b = tr_dev[idx.unsqueeze(1) + ar]
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                loss = _chunked_ce(comp(b[:, :-1]), m.head.weight, b[:, 1:], sc) / float(ga)
            loss.backward()
            sloss, toks = sloss + loss.detach(), toks + mbs * sl
        clip_grad_norm_fast(m.parameters(), 1.0)
        opt.step()
        _sync(dev)
        train_s, step, last_l = train_s + (time.perf_counter() - t_st), step + 1, float(sloss.item())  # fmt: skip
        if (step == s_st) if smoke else (ck_i < len(ck_ts) and train_s >= ck_ts[ck_i]):
            bc, dc = _ld._eval_bpc_cfg(
                adp, va, tb, sl, dev, 2 if smoke else 8, adp.cfg.k_train, adp.cfg.dt_train
            )  # type: ignore[arg-type]
            curve.append({"t_s": round(train_s, 3), "step": step, "tokens": toks, "bpc": bc, "drift": dc})  # fmt: skip
            while ck_i < len(ck_ts) and train_s >= ck_ts[ck_i]:
                ck_i += 1
            m.train()
    xg, vr = max(0, _bn2._dynamo_graphs(cu) - g0), (float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2) if cu else 0.0)  # fmt: skip
    del opt, comp
    if cu:
        torch.cuda.empty_cache()
    ew, xn, dn, nw, ww, gt, ctxs, ng = (2, 2, 4, 2, 2, 12, (64, 128), 4) if smoke else (16, 8, 120, 16, 8, 64, (4096, 8192), 16)  # fmt: skip
    ang = None
    if isinstance(m, _uod.UnifiedODLM):
        with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
            ang = _uod.probe_so_angle_stats(m, va[: sl + 1].to(dev, torch.long).unsqueeze(0)[:, :-1], dt=adp.cfg.dt_train)  # fmt: skip
    fw = _ld._eval_fineweb_and_e2(adp, va, tok, rm, tb, sl, dev, ew)  # type: ignore[arg-type]
    fw["max_sphere_norm_drift"] = fw.pop("max_quat_norm_drift")
    dep = {} if adp.is_gpt else _ld._eval_depth_extrap(adp, va, tb, sl, dev, xn)  # type: ignore[arg-type]
    ndl = _ld._eval_needle(adp, va, tok, sl, dev, nw, seed, adp.cfg.k_train, dt=adp.cfg.dt_train)  # type: ignore[arg-type]
    ndl_k4 = (
        _ld._eval_needle(adp, va, tok, sl, dev, nw, seed, 4, dt=adp.cfg.dt_train)
        if adp.cfg.k_train > 1
        else None
    )  # type: ignore[arg-type]
    ndl_k4h = (
        _ld._eval_needle(adp, va, tok, sl, dev, nw, seed, 4, dt=0.5 * adp.cfg.dt_train)
        if adp.cfg.k_train > 1
        else None
    )  # type: ignore[arg-type]
    dia, w8 = (
        _ld._eval_diabla(adp, diabla, tok, tb, sl, dev, dn),
        _eval_w8a8(m, va, tb, sl, dev, ww),
    )  # type: ignore[arg-type]
    inf, gens, n_p = (
        _probe_inference(m, va, dev, ctxs, ng),
        _ld._eval_gens(adp, tok, dev, gt),
        m.num_parameters(),
    )  # type: ignore[arg-type]
    dt_rep = None if adp.is_gpt else round(adp.cfg.dt_train, 5)
    del m, adp
    gc.collect()
    if cu:
        torch.cuda.empty_cache()
    tps = float(toks) / max(train_s, 1e-6)
    print(
        f"  [{arm}] p={n_p:,} st={step} {tps / 1000:.1f}Kt/s bpc={fw['val_bpc_raw']} e2={fw['e2_ep_latent']['val_bpc']} dr={fw['max_sphere_norm_drift']} ndl_q1={ndl['delta_bits_first_tok_q1']} w8={w8['w8a8_delta_bpb']} xg={xg}",
        flush=True,
    )  # type: ignore[index]
    return {"arm": arm, "n_params": n_p, "d_sphere": ds if "gk" in arm else None, "dt_train": dt_rep, "steps": step, "tokens_seen": toks, "tok_per_s": round(tps, 1), "actual_train_s": round(train_s, 3), "compile_s": round(comp_s, 2), "peak_vram_mb": round(vr, 1), "extra_dynamo_graphs": xg, "last_loss": round(last_l, 4), "angle_stats": ang, "curve": curve, "fineweb_4k": fw, "depth_extrap": dep, "diabla_p2": dia, "needle_4k": ndl, "needle_4k_k4": ndl_k4, "needle_4k_k4_dt05": ndl_k4h, "w8a8": w8, "inference_probe": inf, "generations": gens}  # fmt: skip


def main() -> None:
    """Point d'entrée CLI du duel loyal `A0..A5` (`UnifiedODLM` vs `ModdedNanoGPTCore`)."""
    ap = argparse.ArgumentParser(description="Duel GPU N2 UnifiedODLM (GK) vs ModdedNanoGPTCore")
    ap.add_argument("--arms", default=",".join(_uod.DUEL_ARMS))
    for k, d in (("--train-txt", "data/cache/p2_clean_fr_train.txt"), ("--val-txt", "data/cache/p2_clean_fr_val.txt"), ("--diabla-jsonl", "data/corpora/diabla/diabla_noisy_fr.jsonl"), ("--out", "experiments/research/results/bench_unified_vs_modded_n2_gpu.json")):  # fmt: skip
        ap.add_argument(k, type=Path, default=Path(d))
    for k, d in (("--seq-len", 4096), ("--eff-tokens-per-step", 65_536), ("--micro-batch-size", 16), ("--seed", 0), ("--d-sphere", 0)):  # fmt: skip
        ap.add_argument(k, type=int, default=d)
    ap.add_argument("--wall-s", type=float, default=120.0)
    ap.add_argument("--smoke-cpu", action="store_true")
    args = ap.parse_args()
    sel = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not sel or any(a not in _uod.ALL_DUEL_ARMS for a in sel):
        raise ValueError(f"Bras invalides : {sel} (attendu dans {_uod.ALL_DUEL_ARMS})")
    ds, t_all = args.d_sphere or _uod.DEFAULT_DUEL_D_SPHERE, time.perf_counter()
    dev = torch.device("cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))  # fmt: skip
    cu = dev.type == "cuda"
    if cu:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    backend = _bn2._active_backend(dev)
    gpu, vgb = (torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / (1024.0**3), 2)) if cu else ("cpu", 0.0)  # fmt: skip
    if cu and backend != "fla_chunk_gdr":
        raise RuntimeError(f"Backend GPU requis: fla_chunk_gdr, reçu: {backend}")
    sl, mbs = (64 if args.smoke_cpu else args.seq_len), (2 if args.smoke_cpu else args.micro_batch_size)  # fmt: skip
    eff = mbs * sl if args.smoke_cpu else args.eff_tokens_per_step
    print(f"[DUEL N2 START] dev={dev} ({gpu}, {vgb} GB) ds={ds} arms={sel} T={sl} mbs={mbs} wall_s={args.wall_s}", flush=True)  # fmt: skip
    rd = lambda p: [d for d in p.read_text("utf-8", errors="replace").split("\n\n---\n\n") if d.strip()]  # fmt: skip
    if args.smoke_cpu and (not args.train_txt.exists() or not args.val_txt.exists()):
        tr_docs, va_docs, diabla = _p2b._load_smoke_real_corpus(Path("data/train_multidomain/general_fr.txt"))  # fmt: skip
        vocab, bpe = 512, args.out.parent / "duel_n2_smoke_bpe_v512.json"
    else:
        tr_docs, va_docs, diabla = rd(args.train_txt), rd(args.val_txt), _p2._load_diabla_pairs(args.diabla_jsonl)  # fmt: skip
        vocab, bpe = 8192, args.out.parent / "duel_n2_bpe_v8192.json"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tok = FastCurriculumBPE.fit_or_load(tr_docs, cache_path=bpe, vocab_size=vocab, fit_sample_bytes=16 * 1024 * 1024)  # fmt: skip
    tr_ids, va_ids = torch.tensor(tok.encode_docs(tr_docs), dtype=torch.int32), torch.tensor(tok.encode_docs(va_docs), dtype=torch.int32)  # fmt: skip
    rm, n_rare = _p2b._compute_rare_token_mask(tr_ids, tok.vocab_size)
    tb = _p2b._precompute_token_byte_lens(tok)
    data, tr_dev, ar, res = (tr_ids, va_ids, tok, rm, tb, diabla), tr_ids.to(dev, torch.long), torch.arange(sl + 1, device=dev).unsqueeze(0), {}  # fmt: skip
    for arm in sel:
        res[arm] = _train_and_eval_arm(arm, data, tr_dev, ar, sl, float(args.wall_s), eff, mbs, dev, args.seed, args.smoke_cpu, ds)  # fmt: skip
        rep = {"experiment_id": "UNIFIED_GK_VS_MODDED_NANOGPT_N2_GPU", "meta": {"gpu_name": gpu, "vram_total_gb": vgb, "torch_version": torch.__version__, "triton_available": TRITON_AVAILABLE, "fla_available": FLA_AVAILABLE, "backend": backend, "smoke_cpu": args.smoke_cpu, "seed": args.seed, "d_sphere": ds, "seq_len": sl, "eff_tokens_per_step": eff, "micro_batch_size": mbs, "wall_s": float(args.wall_s), "vocab_size": tok.vocab_size, "rare_vocab": n_rare, "train_tokens": int(tr_ids.numel()), "val_tokens": int(va_ids.numel()), "diabla_pairs": len(diabla), "total_elapsed_s": round(time.perf_counter() - t_all, 2)}, "arms": res}  # fmt: skip
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")
        tmp.replace(args.out)
    if args.smoke_cpu and bpe.exists():
        bpe.unlink()
    print(f"[DUEL N2 DONE] {len(res)} bras -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
