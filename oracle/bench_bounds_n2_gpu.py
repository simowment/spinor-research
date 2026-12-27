"""Banc GPU A100 `N2` : carré factoriel `("W1", "W1_klein", "W2", "W2_klein")` (`n_h∈{1,2} × {std, Π_1}`)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle.bench_n2_unified import _cosine_lr, _seed_all, _sync
from oracle.bench_phase2_householder_gpu import (
    _compute_chunked_ce,
    _eval_ttt_fk_on_model,
    _HiddenTrunk,
    _load_diabla_pairs,
)
from oracle.bench_phase2b_spinor_wy_gpu import (
    _compute_rare_token_mask,
    _eval_diabla_p2_rich,
    _eval_needle_4k,
    _eval_val_rich,
    _generate_samples_uncompiled,
    _load_smoke_real_corpus,
    _precompute_token_byte_lens,
    _seq_byte_len,
)
from oracle.data_cleanup import FastCurriculumBPE
from oracle.fast_optim import clip_grad_norm_fast
from oracle.householder_wy import FLA_AVAILABLE, TRITON_AVAILABLE, HouseholderWYLM, householder_wy
from oracle.looped_spinor_wy import quantize_act_a8_symmetric, quantize_weight_w8_per_channel
from oracle.sl2c_spinor import (
    _act_group,
    build_bounds_arm,
    build_bounds_optimizer,
    capture_activation_metrics,
    compute_model_state_bytes,
)

BOUNDS_N2_ARMS: tuple[str, ...] = ("W1", "W1_klein", "W2", "W2_klein")


def _active_backend(dev: torch.device) -> str:
    """Retourne le noyau GPU effectif de `householder_wy`."""
    if dev.type != "cuda":
        return "pytorch_rewy"
    return (
        "fla_chunk_gdr"
        if FLA_AVAILABLE
        else ("triton_2plus2" if TRITON_AVAILABLE else "pytorch_rewy")
    )


def _probe_nh2_gpu_parity(dev: torch.device) -> dict[str, object]:
    """Vérifie la parité fwd+bwd `n_h=2` (`T'=128, s0!=None` & `T'=6, s0=None`) sur `fla` GPU."""
    backend = _active_backend(dev)
    if dev.type != "cuda":
        return {"backend": backend, "checked": False}
    if backend != "fla_chunk_gdr":
        raise RuntimeError(f"Backend GPU requis: fla_chunk_gdr, reçu: {backend}")
    torch.manual_seed(123)
    bsz, nh, dh = 1, 2, 64
    _n = lambda sh: F.normalize(torch.randn(sh, device=dev), dim=-1).to(torch.bfloat16)
    cases: dict[str, object] = {}
    for sl, use_s0 in ((64, True), (3, False)):
        te = 2 * sl
        qb = torch.zeros((bsz, nh, sl, 2, dh), device=dev, dtype=torch.bfloat16)
        qb[:, :, :, 1, :] = _n((bsz, nh, sl, dh))
        qf, kf = qb.reshape(bsz, nh, te, dh), _n((bsz, nh, te, dh))
        vf = torch.randn((bsz, nh, te, dh), device=dev, dtype=torch.bfloat16)
        bf = 2.0 * torch.rand((bsz, nh, te), device=dev)
        gb = torch.zeros((bsz, nh, sl, 2), device=dev)
        gb[:, :, :, 0] = -0.05 * torch.rand((bsz, nh, sl), device=dev)
        gf = gb.reshape(bsz, nh, te)
        s0 = torch.randn((bsz, nh, dh, dh), device=dev) * 0.1 if use_s0 else None
        base = (qf, kf, vf, bf, gf) if s0 is None else (qf, kf, vf, bf, gf, s0)
        res = []
        for tri in (False, True):
            ins = tuple(t.detach().clone().requires_grad_(True) for t in base)
            y, sf = householder_wy(*ins[:5], s0=ins[5] if use_s0 else None, use_triton=tri)
            gs = torch.autograd.grad(y.float().pow(2).sum() + sf.float().pow(2).sum(), ins)
            res.append(
                (y.detach().float(), sf.detach().float(), tuple(g.detach().float() for g in gs))
            )
        (yr, sr, gr), (yg, sg, gg) = res
        ye, se = float((yg - yr).abs().max()), float((sg - sr).abs().max())
        gn = ("dQ", "dK", "dV", "dbeta", "dg") + (("dS0",) if use_s0 else ())
        ge = {
            nm: round(float((gt - r).abs().max() / max(float(r.abs().max()), 1e-4)), 6)
            for nm, r, gt in zip(gn, gr, gg, strict=True)
        }
        ok = math.isfinite(ye + se) and ye < 5e-2 and se < 5e-2 and max(ge.values()) < 8e-2
        cases[f"sl{sl}_s0{int(use_s0)}"] = {
            "t_ext": te,
            "y_err": round(ye, 6),
            "sf_err": round(se, 6),
            "g_rel": ge,
            "pass": ok,
        }
        if not ok:
            raise RuntimeError(f"Parité GPU n_h=2 ÉCHEC ({sl=}, {use_s0=}): {cases}")
    return {"backend": backend, "checked": True, "pass": True, "cases": cases}


@torch.no_grad()
def _forward_w8a8_ptok(model: nn.Module, x: Tensor) -> Tensor:
    """Passe W8A8 `per_token` (hors `head`, `_KleinLinear` inclus) sans muter les poids."""
    groups, backup, hs = ("w_o", "ff_down", "manifold"), {}, []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and _act_group(name) in groups and name != "head":
            backup[name] = (mod, mod.weight)
            mod.weight = nn.Parameter(
                quantize_weight_w8_per_channel(mod.weight), requires_grad=False
            )
            hs.append(
                mod.register_forward_pre_hook(
                    lambda _m, a: quantize_act_a8_symmetric(a[0], mode="per_token")
                )
            )
    was_t = model.training
    model.eval()
    try:
        out: Tensor = model(x)
        return out
    finally:
        for h in hs:
            h.remove()
        for mod, orig in backup.values():
            mod.weight = orig
        if was_t:
            model.train()


@torch.inference_mode()
def _eval_w8a8_bounds(
    model: HouseholderWYLM, va: Tensor, tb_len: Tensor, sl: int, dev: torch.device, n_win: int
) -> dict[str, object]:
    """Mesure `ΔW8A8 bpb` (`per_tensor` & `per_token`) et stats `w_o`/`ff_down` post-`Π_1`."""
    nw, ln2, groups = (
        min(n_win, max(1, (int(va.numel()) - 1) // sl)),
        math.log(2.0),
        ("w_o", "ff_down", "manifold"),
    )
    w0 = {
        n: m.weight.detach().clone()
        for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and _act_group(n) in groups and n != "head"
    }
    nb = np_ = nk = 0.0
    tb, agg = 0, {}
    for w in range(nw):
        ch = va[w * sl : (w + 1) * sl + 1].to(dev, torch.long)
        x, y = ch[:-1].unsqueeze(0), ch[1:]
        tb += _seq_byte_len(tb_len, y.tolist())
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            rb = capture_activation_metrics(model, x, quantize_w8a8=False)
            rp = capture_activation_metrics(model, x, quantize_w8a8=True)
            lk = _forward_w8a8_ptok(model, x)
        lb, lp = rb["logits"], rp["logits"]
        assert isinstance(lb, Tensor) and isinstance(lp, Tensor) and isinstance(rb["summary"], dict)
        nb += float(F.cross_entropy(lb[0].float(), y, reduction="sum"))
        np_ += float(F.cross_entropy(lp[0].float(), y, reduction="sum"))
        nk += float(F.cross_entropy(lk[0].float(), y, reduction="sum"))
        for g, dg in rb["summary"].items():
            if not isinstance(dg, dict) or dg.get("count", 0.0) <= 0.0:
                continue
            p = agg.setdefault(g, {k: float(v) for k, v in dg.items()})
            p["max_abs"] = max(p["max_abs"], float(dg["max_abs"]))
            for sk in ("min_sqnr_per_tensor_db", "min_sqnr_per_token_db"):
                p[sk] = min(p[sk], float(dg[sk]))
    rd = max(
        float((m.weight.detach() - w0[n]).abs().max())
        for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and n in w0
    )
    tied_ok = (not model.cfg.tie_weights) or (model.head.weight is model.emb.weight)
    b0, bp, bk = ((v / ln2) / float(max(1, tb)) for v in (nb, np_, nk))
    grps = {g: {k: round(v, 4) for k, v in d.items()} for g, d in agg.items()}
    return {
        "n_windows": nw,
        "bpb_base": round(b0, 4),
        "w8a8_trunk_delta_bpb": round(bp - b0, 4),
        "w8a8_trunk_ptok_delta_bpb": round(bk - b0, 4),
        "weights_restored_ok": (rd == 0.0) and tied_ok,
        "groups": grps,
    }


def _dynamo_graphs(cu: bool) -> int:
    return int(torch._dynamo.utils.counters["stats"].get("unique_graphs", 0)) if cu else 0


def _train_and_eval_arm(
    arm: str,
    data: tuple[Tensor, Tensor, FastCurriculumBPE, Tensor, Tensor, Sequence[tuple[str, str]]],
    sl: int,
    wall_s: float,
    eff: int,
    mbs: int,
    dev: torch.device,
    seed: int,
    smoke: bool,
) -> dict[str, object]:
    """Entraîne un bras à temps mural égal puis évalue toutes les métriques sans `torch.compile`."""
    tr_ids, va_ids, tok, rare_mask, tok_bytes, diabla = data
    _seed_all(seed)
    cu = dev.type == "cuda"
    if cu:
        torch._dynamo.reset()
    kw = (
        {"d_model": 64, "n_layers": 2, "n_heads_wy": 2, "d_ff": 128, "use_triton": False}
        if smoke
        else {"d_model": 512, "n_layers": 8, "n_heads_wy": 8, "use_triton": cu}
    )
    model = build_bounds_arm(arm, vocab_size=tok.vocab_size, **kw)  # type: ignore[arg-type]
    assert isinstance(model, HouseholderWYLM)
    model = model.to(dev)
    n_params, sbytes = model.num_parameters(), compute_model_state_bytes(model, batch_size=1)
    trunk = _HiddenTrunk(model)
    comp: nn.Module = torch.compile(trunk) if cu else trunk  # type: ignore[assignment]
    opt = build_bounds_optimizer(model, lr_muon=0.02, lr_adam=3e-3, wd_muon=0.01, wd_adam=0.01)

    n_tr, wl = int(tr_ids.numel()), mbs * (sl + 1)
    xw = (tr_ids[:wl].view(mbs, sl + 1) if wl <= n_tr else tr_ids[: sl + 1].expand(mbs, -1)).to(
        dev, torch.long
    )
    _sync(dev)
    tc0 = time.perf_counter()
    opt.zero_grad()
    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=cu):
        _compute_chunked_ce(comp(xw[:, :-1]), model.head.weight, xw[:, 1:]).backward()  # type: ignore[no-untyped-call]
    with torch.no_grad():
        for bkt in opt.buckets:
            _ = opt._ns5_fn(torch.zeros_like(bkt.bufs), opt.ns_steps)
    opt.zero_grad()
    _sync(dev)
    comp_s, g0 = time.perf_counter() - tc0, _dynamo_graphs(cu)
    if cu:
        torch.cuda.reset_peak_memory_stats(dev)

    t0, gen, step, toks, last_l = (
        time.perf_counter(),
        torch.Generator().manual_seed(seed + 101),
        0,
        0,
        0.0,
    )
    max_steps, ga = (3 if smoke else 10**9), max(1, eff // (mbs * sl))
    model.train()
    while step < max_steps:
        el = time.perf_counter() - t0
        if not smoke and el >= wall_s:
            break
        opt.set_lr_scale(_cosine_lr(int(min(1.0, el / max(wall_s, 1e-6)) * 1000), 1000, 40))
        opt.zero_grad()
        sloss = 0.0
        for _ in range(ga):
            idx = torch.randint(0, max(1, n_tr - sl - 1), (mbs,), generator=gen)
            b = torch.stack([tr_ids[int(i) : int(i) + sl + 1] for i in idx]).to(dev, torch.long)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=cu):
                loss = _compute_chunked_ce(comp(b[:, :-1]), model.head.weight, b[:, 1:]) / float(ga)
            loss.backward()  # type: ignore[no-untyped-call]
            sloss += float(loss.item())
            toks += mbs * sl
        clip_grad_norm_fast(model.parameters(), 1.0)
        opt.step()
        last_l, step = sloss, step + 1

    _sync(dev)
    wall, xg = time.perf_counter() - t0, max(0, _dynamo_graphs(cu) - g0)
    vram = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2) if cu else 0.0
    del comp, trunk, opt
    if cu:
        torch._dynamo.reset()
        torch.cuda.empty_cache()

    ew, tw, dn, nw, ww, gt = (2, 2, 6, 2, 2, 16) if smoke else (16, 6, 120, 16, 8, 64)
    er, _, _ = _eval_val_rich(
        model,
        va_ids,
        tok,
        rare_mask,
        tok_bytes,
        seq_len=sl,
        device=dev,
        max_windows=ew,
        burn_in=16 if smoke else 64,
    )
    tr = _eval_ttt_fk_on_model(model, va_ids, tok, seq_len=sl, device=dev, n_windows=tw)
    dr = _eval_diabla_p2_rich(
        model, diabla, tok, tok_bytes, va_ids, seq_len=sl, device=dev, max_pairs=dn
    )
    nr = _eval_needle_4k(model, va_ids, tok, seq_len=sl, device=dev, n_windows=nw, seed=seed)
    wr = _eval_w8a8_bounds(model, va_ids, tok_bytes, sl, dev, ww)
    gr = _generate_samples_uncompiled(model, tok, device=dev, max_new_tokens=gt)
    del model
    gc.collect()
    if cu:
        torch.cuda.empty_cache()

    ms, tps = 1000.0 * wall / float(max(1, step)), float(toks) / max(wall, 1e-6)
    print(
        f"  [{arm}] p={n_params:,} st={step} {ms:.1f}ms {tps / 1000:.1f}Kt/s VRAM={vram:.1f} bpc={er['val_bpc_raw']} ttt={tr['bpc_after_ttt']} P2={dr['noisy_bpc']} ndl={nr['needle_4k_delta_nll_bits']} w8={wr['w8a8_trunk_delta_bpb']}",
        flush=True,
    )
    return {
        "arm": arm,
        "seq_len": sl,
        "smoke_cpu": smoke,
        "n_params": n_params,
        "steps": step,
        "wall_s_excl_compile": round(wall, 2),
        "compile_s": round(comp_s, 2),
        "extra_dynamo_graphs": xg,
        "ms_per_step": round(ms, 2),
        "tok_per_s": round(tps, 1),
        "tokens_seen": toks,
        "peak_vram_mb": round(vram, 1),
        "state_bytes_o1": sbytes,
        "last_loss": round(last_l, 4),
        "eval_raw": er,
        "ttt_fk": tr,
        "diabla_p2": dr,
        "needle_4k": nr,
        "w8a8": wr,
        "generations": gr,
    }


def main() -> None:
    """Point d'entrée CLI du banc GPU A100 `N2` (`{W1, W1_klein, W2, W2_klein}`)."""
    ap = argparse.ArgumentParser(description="Banc GPU A100 N2 : W1/W1_klein/W2/W2_klein")
    ap.add_argument("--arms", default=",".join(BOUNDS_N2_ARMS))
    ap.add_argument("--train-txt", type=Path, default=Path("data/cache/p2_clean_fr_train.txt"))
    ap.add_argument("--val-txt", type=Path, default=Path("data/cache/p2_clean_fr_val.txt"))
    ap.add_argument(
        "--diabla-jsonl", type=Path, default=Path("data/corpora/diabla/diabla_noisy_fr.jsonl")
    )
    ap.add_argument("--wall-s", type=float, default=120.0)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--eff-tokens-per-step", type=int, default=65_536)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke-cpu", action="store_true")
    ap.add_argument(
        "--out", type=Path, default=Path("experiments/research/results/bench_bounds_n2_gpu.json")
    )
    args = ap.parse_args()

    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    if any(a not in BOUNDS_N2_ARMS for a in selected):
        raise ValueError(f"Bras invalides : {selected} (attendu dans {BOUNDS_N2_ARMS})")
    dev = torch.device(
        "cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    sl = 64 if args.smoke_cpu else args.seq_len
    mbs = 2 if args.smoke_cpu else args.micro_batch_size
    eff = mbs * sl if args.smoke_cpu else args.eff_tokens_per_step
    t_all = time.perf_counter()
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    vgb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024.0**3), 2)
        if dev.type == "cuda"
        else 0.0
    )
    par = _probe_nh2_gpu_parity(dev)
    print(
        f"[BOUNDS N2 START] dev={dev} ({gpu}, {vgb} GB) backend={par['backend']} smoke={args.smoke_cpu} arms={selected} T={sl}",
        flush=True,
    )

    if args.smoke_cpu and (not args.train_txt.exists() or not args.val_txt.exists()):
        tr_docs, va_docs, diabla = _load_smoke_real_corpus(
            Path("data/train_multidomain/general_fr.txt")
        )
        vocab, bpe = 512, args.out.parent / "bounds_n2_smoke_bpe_v512.json"
    else:
        tr_docs = [
            d
            for d in args.train_txt.read_text("utf-8", errors="replace").split("\n\n---\n\n")
            if d.strip()
        ]
        va_docs = [
            d
            for d in args.val_txt.read_text("utf-8", errors="replace").split("\n\n---\n\n")
            if d.strip()
        ]
        diabla = _load_diabla_pairs(args.diabla_jsonl)
        vocab, bpe = 8192, args.out.parent / "bounds_n2_bpe_v8192.json"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tok = FastCurriculumBPE.fit_or_load(
        tr_docs, cache_path=bpe, vocab_size=vocab, fit_sample_bytes=16 * 1024 * 1024
    )
    tr_ids = torch.tensor(tok.encode_docs(tr_docs), dtype=torch.int32)
    va_ids = torch.tensor(tok.encode_docs(va_docs), dtype=torch.int32)
    if not args.smoke_cpu and int(va_ids.numel()) < 16 * sl + 1:
        raise RuntimeError(f"va_ids trop court : {va_ids.numel()} < {16 * sl + 1}")
    rare_mask, n_rare = _compute_rare_token_mask(tr_ids, tok.vocab_size)
    tok_bytes = _precompute_token_byte_lens(tok)
    data = (tr_ids, va_ids, tok, rare_mask, tok_bytes, diabla)

    arms_res: dict[str, object] = {}
    for arm in selected:
        arms_res[arm] = _train_and_eval_arm(
            arm, data, sl, args.wall_s, eff, mbs, dev, args.seed, args.smoke_cpu
        )
        meta = {
            "gpu_name": gpu,
            "vram_total_gb": vgb,
            "torch_version": torch.__version__,
            "triton_available": TRITON_AVAILABLE,
            "fla_available": FLA_AVAILABLE,
            "backend": par["backend"],
            "nh2_gpu_parity": par,
            "y_norm_eps": 1e-5,
            "smoke_cpu": args.smoke_cpu,
            "seed": args.seed,
            "seq_len": sl,
            "wall_s": args.wall_s,
            "eff_tokens_per_step": eff,
            "micro_batch_size": mbs,
            "vocab_size": tok.vocab_size,
            "rare_vocab": n_rare,
            "train_tokens": int(tr_ids.numel()),
            "val_tokens": int(va_ids.numel()),
            "diabla_pairs": len(diabla),
            "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        }
        rep = {"experiment_id": "BOUNDS_N2_HOUSEHOLDER_KLEIN_GPU", "meta": meta, "arms": arms_res}
        args.out.write_text(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")
    if args.smoke_cpu and bpe.exists():
        bpe.unlink()
    print(f"[BOUNDS N2 DONE] {len(arms_res)} bras -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
