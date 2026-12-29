"""Profileur CUDA événement-par-événement pour `MetaKleinV4LM` (`B=4, T=4096`)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
import torch.nn.functional as F
from oracle.meta_klein_v4 import (
    _EPS_NORM,
    _SLOT_Z_THRESH,
    MetaKleinV4Config,
    MetaKleinV4LM,
    SphericalVMFMonoidBlock,
    _tc_matmul,
    monoid_scan,
)
from oracle.unified_od_lm import ModdedNanoGPTConfig, ModdedNanoGPTCore
from oracle.vmf_monoid_flash_triton import flash_vmf_monoid_read, fused_vmf_chunk_write_prep


def _time_cuda(fn: object, *, warmup: int = 3, iters: int = 10) -> float:
    assert callable(fn)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
    ev1 = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return float(ev0.elapsed_time(ev1)) / float(iters)


def _bench_m4_ctx(sl: int, bsz: int, dev: torch.device) -> dict[str, object]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    try:
        cfg_base = MetaKleinV4Config.prose_35m(vocab_size=8192)
        cfg_m4 = MetaKleinV4Config(
            **{**cfg_base.__dict__, "grad_checkpoint": True, "use_triton": True}
        )
        m4 = MetaKleinV4LM(cfg_m4).to(dev)
        m4.train()
        m4.enable_compiled_blocks()
        ids = torch.randint(0, 8192, (bsz, sl), device=dev)
        tgt = torch.randint(0, 8192, (bsz, sl), device=dev)

        def _step_m4() -> None:
            m4.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", torch.bfloat16):
                h, lj, lb = m4.forward_hidden(ids, r_steps=1)
                xf = (h.float().reshape(-1, cfg_m4.d_model) / math.sqrt(float(cfg_m4.n_heads))).to(
                    torch.bfloat16
                )
                hw = (
                    (F.softplus(m4.raw_kappa_out.float()) + 1e-2)
                    * F.normalize(m4.head.weight.float(), dim=-1, eps=1e-6)
                ).to(torch.bfloat16)
                lg = F.linear(xf, hw)
                loss = F.cross_entropy(lg.float(), tgt.reshape(-1)) + 0.02 * lj + 0.01 * lb
            torch.autograd.backward(loss)

        ms_m4 = _time_cuda(_step_m4, warmup=2, iters=5)
        vram_m4 = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 1)
        st0 = m4.init_decode_states(1, dev, torch.float32, r_steps=1)
        state_mb_m4 = round(m4.state_nbytes(st0) / (1024**2), 3)
        return {
            "n_params": m4.num_parameters(),
            "fwdbwd_ms": round(ms_m4, 3),
            "kt_s": round((bsz * sl) / ms_m4, 2),
            "peak_vram_mb": vram_m4,
            "decode_state_mb": state_mb_m4,
            "oom": False,
        }
    except torch.cuda.OutOfMemoryError:
        return {"oom": True}
    finally:
        torch.cuda.empty_cache()


def _bench_gpt_ctx(sl: int, bsz: int, dev: torch.device) -> dict[str, object]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    kv_mb = round((2 * 8 * sl * 512 * 2) / (1024**2), 3)
    try:
        cfg_g = ModdedNanoGPTConfig(
            vocab_size=8192,
            d_model=512,
            n_layers=8,
            n_heads=8,
            d_ff=1344,
            max_seq_len=max(4096, sl),
            tie_weights=False,
        )
        gpt = ModdedNanoGPTCore(cfg_g).to(dev)
        gpt.train()
        gpt_c = torch.compile(gpt, dynamic=False)
        ids_g = torch.randint(0, 8192, (bsz, sl), device=dev)
        tgt_g = torch.randint(0, 8192, (bsz, sl), device=dev)

        def _step_gpt() -> None:
            gpt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", torch.bfloat16):
                lg = gpt_c(ids_g)
                loss = F.cross_entropy(lg.float().reshape(-1, 8192), tgt_g.reshape(-1))
            torch.autograd.backward(loss)

        ms_g = _time_cuda(_step_gpt, warmup=2, iters=5)
        vram_g = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 1)
        return {
            "n_params": gpt.num_parameters(),
            "fwdbwd_ms": round(ms_g, 3),
            "kt_s": round((bsz * sl) / ms_g, 2),
            "peak_vram_mb": vram_g,
            "decode_state_mb": kv_mb,
            "oom": False,
        }
    except torch.cuda.OutOfMemoryError:
        return {"oom": True, "decode_state_mb": kv_mb}
    finally:
        torch.cuda.empty_cache()


def _run_context_sweep(
    seq_lens: list[int],
    *,
    dev: torch.device,
    out_path: Path,
) -> None:
    """Mesure le croisement réel `Kt/s`, VRAM et état `O(1)` vs KV-cache sur `T = 4K..32K`."""
    results: dict[str, object] = {
        "gpu_name": torch.cuda.get_device_name(0),
        "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
        "seq_lens": seq_lens,
        "points": {},
    }
    pts: dict[str, object] = {}
    for sl in seq_lens:
        bsz = max(1, 16384 // sl)
        m4_d = _bench_m4_ctx(sl, bsz, dev)
        g_d = _bench_gpt_ctx(sl, bsz, dev)
        row: dict[str, object] = {
            "seq_len": sl,
            "bsz": bsz,
            "tokens_per_iter": bsz * sl,
            "M4_v4": m4_d,
            "A0_gpt": g_d,
        }
        if not m4_d.get("oom") and not g_d.get("oom"):
            m4_kt = m4_d["kt_s"]
            g_kt = g_d["kt_s"]
            m4_st = m4_d["decode_state_mb"]
            g_st = g_d["decode_state_mb"]
            assert isinstance(m4_kt, (int, float)) and isinstance(g_kt, (int, float))
            assert isinstance(m4_st, (int, float)) and isinstance(g_st, (int, float))
            row["m4_over_gpt_speed"] = round(float(m4_kt) / float(g_kt), 3)
            row["gpt_over_m4_state_ratio"] = round(float(g_st) / max(1e-6, float(m4_st)), 2)
        pts[f"T{sl}"] = row
        print(f"[CTX T={sl}] {json.dumps(row)}", flush=True)

    results["points"] = pts
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), "utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bsz", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--context-sweep", type=str, default="")
    ap.add_argument("--out", type=Path, default=Path("/content/remote_result.json"))
    args = ap.parse_args()

    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    if args.context_sweep.strip():
        seq_lens = [int(x.strip()) for x in args.context_sweep.split(",") if x.strip()]
        _run_context_sweep(seq_lens, dev=dev, out_path=args.out)
        return

    cfg = MetaKleinV4Config.prose_35m(vocab_size=8192)
    m = MetaKleinV4LM(cfg).to(dev)
    m.train()
    ids = torch.randint(0, 8192, (args.bsz, args.seq_len), device=dev)
    tgt = torch.randint(0, 8192, (args.bsz, args.seq_len), device=dev)
    blk = m.enc_blocks[0]
    assert isinstance(blk, SphericalVMFMonoidBlock)
    attn = blk.attn
    x = F.normalize(
        torch.randn((args.bsz, args.seq_len, cfg.n_heads, cfg.d_sphere), device=dev), dim=-1
    ).requires_grad_(True)
    x0 = x.detach().clone()

    # Prépare les entrées intermédiaires d'une couche Enc (T=4096)
    with torch.amp.autocast("cuda", torch.bfloat16):
        x_prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        q, k, v, beta = attn._project_qkv_beta(x, x_prev)
    phi = attn.phi.float()
    gamma, kappa_route, kappa_attn, b0 = attn._effective_scalars(torch.float32)

    timings: dict[str, float] = {}

    def _proj() -> None:
        with torch.amp.autocast("cuda", torch.bfloat16):
            xp = torch.cat([x[:, :1], x[:, :-1]], dim=1)
            attn._project_qkv_beta(x, xp)

    timings["enc_1layer_proj_qkv_fwd_ms"] = round(_time_cuda(_proj), 3)

    bsz, sl, nh, ds = q.shape
    c_sz, m_s = cfg.chunk_size, cfg.n_slots
    n_c = sl // c_sz

    def _route() -> tuple[torch.Tensor, torch.Tensor]:
        dot_r = _tc_matmul(k.permute(0, 2, 1, 3), phi.transpose(-1, -2).unsqueeze(0), True).permute(
            0, 2, 1, 3
        )
        r_r = F.softmax(kappa_route[None, None, :, None] * dot_r, dim=-1)
        w_w = beta.unsqueeze(-1) * r_r
        la = -gamma[None, None, :, None] + torch.log1p(-w_w)
        return w_w, la

    w_write, log_a = _route()
    timings["enc_1layer_route_write_fwd_ms"] = round(_time_cuda(_route), 3)

    q_blk = q.view(bsz, n_c, c_sz, nh, ds).permute(0, 3, 1, 2, 4).contiguous()
    k_blk = k.view(bsz, n_c, c_sz, nh, ds).permute(0, 3, 1, 2, 4).contiguous()
    v_blk = v.view(bsz, n_c, c_sz, nh, ds).permute(0, 3, 1, 2, 4).contiguous()
    w_blk = w_write.view(bsz, n_c, c_sz, nh, m_s).permute(0, 3, 1, 2, 4).contiguous()
    la_blk = log_a.view(bsz, n_c, c_sz, nh, m_s).permute(0, 3, 1, 2, 4).contiguous()

    timings["enc_1layer_write_prep_triton_fwd_ms"] = round(
        _time_cuda(lambda: fused_vmf_chunk_write_prep(la_blk, w_blk, use_triton=True)), 3
    )
    l_pref, a_tot, w_decayed_t = fused_vmf_chunk_write_prep(la_blk, w_blk, use_triton=True)

    def _b_state() -> torch.Tensor:
        kv_blk = torch.cat([k_blk, v_blk], dim=-1)
        b_kv = _tc_matmul(w_decayed_t, kv_blk, True)
        b_z = w_decayed_t.sum(dim=-1, keepdim=True)
        return torch.cat([b_kv, b_z], dim=-1)

    b_state = _b_state()
    timings["enc_1layer_b_state_gemm_fwd_ms"] = round(_time_cuda(_b_state), 3)
    timings["enc_1layer_monoid_scan_triton_fwd_ms"] = round(
        _time_cuda(lambda: monoid_scan(a_tot, b_state, use_triton=True)), 3
    )
    s_scan = monoid_scan(a_tot, b_state, use_triton=True)
    s_b2 = s_scan[:, :, :-2]
    k_s, v_s, z_s = s_b2[..., :ds], s_b2[..., ds : 2 * ds], s_b2[..., 2 * ds]
    k_norm_sq = (k_s * k_s).sum(dim=-1) + (_EPS_NORM * _EPS_NORM)
    mu_m = (k_s / torch.sqrt(k_norm_sq).unsqueeze(-1)).contiguous()
    v_bar_m = (v_s / (z_s.unsqueeze(-1) + _EPS_NORM)).contiguous()
    log_kn = (0.5 * torch.log(k_norm_sq)).contiguous()
    valid = (z_s > _SLOT_Z_THRESH).contiguous()

    timings["enc_1layer_flash_read_triton_fwd_ms"] = round(
        _time_cuda(
            lambda: flash_vmf_monoid_read(
                q_blk,
                k_blk,
                v_blk,
                mu_m,
                v_bar_m,
                log_kn,
                valid,
                l_pref,
                gamma,
                kappa_attn,
                b0,
                use_triton=True,
                use_bf16_dot=True,
            )
        ),
        3,
    )

    mu_d = mu_m.detach().requires_grad_(True)
    vb_d = v_bar_m.detach().requires_grad_(True)
    lkn_d = log_kn.detach().requires_grad_(True)
    lp_d = l_pref.detach().requires_grad_(True)
    gm_d = gamma.detach().requires_grad_(True)
    ka_d = kappa_attn.detach().requires_grad_(True)
    b0_d = b0.detach().requires_grad_(True)

    def _flash_fwd_bwd() -> None:
        qb = q_blk.detach().requires_grad_(True)
        kb = k_blk.detach().requires_grad_(True)
        vb = v_blk.detach().requires_grad_(True)
        y = flash_vmf_monoid_read(
            qb,
            kb,
            vb,
            mu_d,
            vb_d,
            lkn_d,
            valid,
            lp_d,
            gm_d,
            ka_d,
            b0_d,
            use_triton=True,
            use_bf16_dot=True,
        )
        torch.autograd.backward(y.sum())

    timings["enc_1layer_flash_read_triton_fwdbwd_ms"] = round(_time_cuda(_flash_fwd_bwd), 3)

    def _wprep_fwd_bwd() -> None:
        la_g = la_blk.detach().requires_grad_(True)
        w_g = w_blk.detach().requires_grad_(True)
        lp, at, wd = fused_vmf_chunk_write_prep(la_g, w_g, use_triton=True)
        torch.autograd.backward(lp.sum() + at.sum() + wd.sum())

    timings["enc_1layer_write_prep_triton_fwdbwd_ms"] = round(_time_cuda(_wprep_fwd_bwd), 3)

    def _scan_fwd_bwd() -> None:
        ag = a_tot.detach().requires_grad_(True)
        bg = b_state.detach().requires_grad_(True)
        s = monoid_scan(ag, bg, use_triton=True)
        torch.autograd.backward(s.sum())

    timings["enc_1layer_monoid_scan_triton_fwdbwd_ms"] = round(_time_cuda(_scan_fwd_bwd), 3)

    def _full_block_fwdbwd() -> None:
        xb = x.detach().requires_grad_(True)
        with torch.amp.autocast("cuda", torch.bfloat16):
            o, lb, _, _ = blk(xb, x0=x0)
        torch.autograd.backward(o.float().sum() + lb)

    timings["enc_1layer_full_block_fwdbwd_ms"] = round(_time_cuda(_full_block_fwdbwd), 3)

    # Full model r=1 et r=2 (eager vs compiled_blocks)
    def _full_model(r_st: int) -> None:
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", torch.bfloat16):
            h, lj, lb = m.forward_hidden(ids, r_steps=r_st)
            xf = (h.float().reshape(-1, cfg.d_model) / math.sqrt(float(cfg.n_heads))).to(
                torch.bfloat16
            )
            hw = (
                (F.softplus(m.raw_kappa_out.float()) + 1e-2)
                * F.normalize(m.head.weight.float(), dim=-1, eps=1e-6)
            ).to(torch.bfloat16)
            lg = F.linear(xf, hw)
            loss = F.cross_entropy(lg.float(), tgt.reshape(-1)) + 0.02 * lj + 0.01 * lb
        torch.autograd.backward(loss)

    timings["full_model_r1_eager_fwdbwd_ms"] = round(_time_cuda(lambda: _full_model(1), iters=5), 3)
    timings["full_model_r2_eager_fwdbwd_ms"] = round(_time_cuda(lambda: _full_model(2), iters=5), 3)
    m.enable_compiled_blocks()
    timings["full_model_r1_compffn_fwdbwd_ms"] = round(
        _time_cuda(lambda: _full_model(1), warmup=2, iters=5), 3
    )
    timings["full_model_r2_compffn_fwdbwd_ms"] = round(
        _time_cuda(lambda: _full_model(2), warmup=2, iters=5), 3
    )
    timings["r1_kt_s_implied"] = round(
        (args.bsz * args.seq_len) / timings["full_model_r1_compffn_fwdbwd_ms"], 2
    )
    timings["r2_kt_s_implied"] = round(
        (args.bsz * args.seq_len) / timings["full_model_r2_compffn_fwdbwd_ms"], 2
    )

    print(json.dumps(timings, indent=2), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(timings, indent=2), "utf-8")


if __name__ == "__main__":
    main()
