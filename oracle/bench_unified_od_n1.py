"""Banc `N0/N1` CPU (`< 75 s`, 3 graines) : `UnifiedODLM` (`SO(d_s)`) vs `ModdedNanoGPTCore`.

Usage :
    uv run --project oracle python -u oracle/bench_unified_od_n1.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle.bench_lie_depth_n1 import _build_s4_table, _sample_cycle, _sample_s4
from oracle.bench_lie_v2_n1 import _load_real_fr_corpus, _mean_std, _safe_dec
from oracle.data_cleanup import FastCurriculumBPE
from oracle.lie_depth_loop import LieDepthLoopConfig, LieDepthLoopModel, count_parameters
from oracle.lie_hyperbolic_cayley import cayley_su2_step
from oracle.lie_w1_lm import LieW1Config, LieW1LM, cayley_su2_step_bf16, su2_klein_torque_step_fast
from oracle.sl2c_spinor import BoundsMuonAdamW
from oracle.unified_od_lm import (
    ModdedNanoGPTConfig,
    ModdedNanoGPTCore,
    UnifiedODConfig,
    UnifiedODLM,
    gnomonic_klein_step,
    match_nanogpt_dff,
    normalize_spheres,
    probe_so_angle_stats,
)

OUT_PATH = Path("experiments/research/results/bench_unified_od_n1.json")
SEEDS: tuple[int, ...] = (0, 1, 2)
_LN2 = math.log(2.0)


def _summarize(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    return {k: {"mean": m, "std": s} for k in runs[0] for m, s in [_mean_std([r[k] for r in runs])]}


def run_t0() -> dict[str, object]:
    """`T0` : dérive de norme `K=256` et latence CPU sur `16×128×512`."""
    print("[T0] Dérive K=256 + latence CPU (16x128x512)", flush=True)
    gen = torch.Generator().manual_seed(0)
    out: dict[str, object] = {}
    specs = [
        ("gnomonic_klein_d4", 4, "gk"),
        ("gnomonic_klein_d16", 16, "gk"),
        ("gnomonic_klein_d64", 64, "gk"),
        ("cayley_su2_bf16_fn", 4, "su2_bf16"),
        ("su2_klein_torque", 4, "su2_old"),
    ]
    for name, ds, kind in specs:
        x0 = F.normalize(torch.randn(16, 128, 512 // ds, ds, generator=gen), dim=-1)
        v0 = torch.randn(16, 128, 512 // ds, ds, generator=gen) * 1.2
        fn = (
            gnomonic_klein_step
            if kind == "gk"
            else (cayley_su2_step_bf16 if kind == "su2_bf16" else su2_klein_torque_step_fast)
        )
        # Warmup + latence sur 20 appels FP32.
        _ = fn(v0, x0, 0.5)
        t0 = time.perf_counter()
        for _ in range(20):
            _ = fn(v0, x0, 0.5)
        ms = 1000.0 * (time.perf_counter() - t0) / 20.0
        # Dérive K=256 (FP32 et BF16 pour les noyaux BF16-natifs).
        xf = x0.clone()
        for _ in range(256):
            xf = fn(v0, xf, 0.5)
        d_f32 = float((xf.float().norm(dim=-1) - 1.0).abs().max().item())
        d_bf16: float | None = None
        if kind != "su2_old":
            xb, vb = x0.bfloat16(), v0.bfloat16()
            for _ in range(256):
                xb = fn(vb, xb, 0.5)
            d_bf16 = float((xb.float().norm(dim=-1) - 1.0).abs().max().item())
        out[name] = {
            "d_sphere": ds,
            "cpu_ms": round(ms, 3),
            "drift_k256_fp32": round(d_f32, 8),
            "drift_k256_bf16": None if d_bf16 is None else round(d_bf16, 6),
        }
        print(f"  [{name:19s}] {ms:6.3f}ms drift_f32={d_f32:.2e} drift_bf16={d_bf16}", flush=True)
    return out


class _SphModel(LieDepthLoopModel):
    """Réutilise `LieDepthLoopModel` (`L4a`), en ne changeant que le pas `SO(d_s)` / `Cayley-SU(2)`."""

    def __init__(self, arm: str, cfg: LieDepthLoopConfig) -> None:
        super().__init__("L4a_klein_torque_euler", cfg)
        self.so_arm = arm
        self.d_s = 4 if arm == "B2_su2_cayley" else int(arm.split("_d")[1])
        self.n_s = cfg.d_model // self.d_s
        self.s_rms = math.sqrt(float(self.d_s))

    def _norm(self, x: Tensor) -> Tensor:
        return normalize_spheres(x, self.n_s, self.d_s).reshape(x.shape)

    def _step_fn(self, v_flat: Tensor, h: Tensor, dt: float) -> Tensor:
        v, x = (
            v_flat.reshape(*h.shape[:-1], self.n_s, self.d_s),
            h.reshape(*h.shape[:-1], self.n_s, self.d_s),
        )
        out = (
            cayley_su2_step(v, x, dt)
            if self.so_arm == "B2_su2_cayley"
            else gnomonic_klein_step(v, x, dt)
        )
        return out.reshape(h.shape)

    def readout(self, h: Tensor) -> Tensor:
        return self.head(self.s_rms * h)  # type: ignore[no-any-return]

    def encode_inputs(self, token_ids: Tensor) -> Tensor:
        return self._norm(super().encode_inputs(token_ids))

    def step(
        self, h: Tensor, dt: float, mem: Tensor | None = None, *, pin_ctrl: bool = False
    ) -> Tensor:
        m_in = None if mem is None else self.s_rms * mem
        h_next = self._step_fn(self.field(self.s_rms * h, m_in), h, dt)
        return torch.cat((h[:, :1], h_next[:, 1:]), dim=1) if pin_ctrl else h_next

    def forward_trajectory(
        self, token_ids: Tensor, n_steps: int, dt: float = 1.0, *, step_tokens: Tensor | None = None
    ) -> list[Tensor]:
        h, states = self.encode_inputs(token_ids), []
        for k in range(n_steps):
            if step_tokens is not None:
                ctrl = self._norm(self.emb(step_tokens[:, k : k + 1]))
                h = torch.cat(
                    (ctrl, self.step(torch.cat((ctrl, h[:, 1:]), 1), dt, pin_ctrl=True)[:, 1:]), 1
                )
            else:
                h = self.step(h, dt)
            states.append(h)
        return states

    def forward_memory_trajectory(
        self, edge_u: Tensor, edge_v: Tensor, q0: Tensor, n_steps: int, dt: float = 1.0
    ) -> list[Tensor]:
        mem = self._norm(self.emb(edge_u) + self.stem_proj(self.emb(edge_v)))
        h, states = self._norm(self.emb(q0).unsqueeze(1)), []
        for _ in range(n_steps):
            h = self.step(h, dt, mem=mem)
            states.append(h)
        return states


def run_t1(m_nodes: int = 13, steps: int = 280) -> dict[str, object]:
    """`T1` : pointer chasing `M=13` (`H_train=1..4 -> H4, H8, H12`, 3 graines)."""
    print(f"[T1] Pointer chasing M={m_nodes} steps={steps} (3 seeds)", flush=True)
    cfg = LieDepthLoopConfig(vocab_size=m_nodes, d_model=64, n_heads=4, base_d_ff=128)
    eg = torch.Generator().manual_seed(9001)
    eval_sets = {h: _sample_cycle(256, m_nodes, h, eg) for h in (4, 8, 12)}
    arms = ("L0b_euler_preln", "B2_su2_cayley", "GK_d4", "GK_d16", "GK_d64")
    out: dict[str, object] = {}
    for arm in arms:
        runs, n_p = [], 0
        for seed in SEEDS:
            torch.manual_seed(seed)
            m: LieDepthLoopModel = (
                LieDepthLoopModel(arm, cfg) if arm == "L0b_euler_preln" else _SphModel(arm, cfg)
            )
            n_p = count_parameters(m)
            gen, opt = (
                torch.Generator().manual_seed(1000 + seed * 97),
                torch.optim.AdamW(m.parameters(), lr=4e-3),
            )
            m.train()
            for s in range(steps):
                h = int(
                    torch.randint(
                        1, min(4, 1 + s // max(1, steps // 4)) + 1, (1,), generator=gen
                    ).item()
                )
                u, v, q0, _, ch = _sample_cycle(64, m_nodes, h, gen)
                loss = F.cross_entropy(
                    m.readout(m.forward_memory_trajectory(u, v, q0, h, 1.0)[-1].squeeze(1)),
                    ch[:, h],
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            with torch.no_grad():
                runs.append(
                    {
                        f"acc_H{h}": round(
                            float(
                                (
                                    m.readout(
                                        m.forward_memory_trajectory(u, v, q0, h, 1.0)[-1].squeeze(1)
                                    ).argmax(-1)
                                    == ch[:, h]
                                )
                                .float()
                                .mean()
                            ),
                            4,
                        )
                        for h, (u, v, q0, _, ch) in eval_sets.items()
                    }
                )
        sm = _summarize(runs)
        out[arm] = {"params": n_p, "per_seed": runs, "summary": sm}
        print(
            f"  [{arm:16s}] p={n_p:,} H4={sm['acc_H4']['mean']:.4f} H8={sm['acc_H8']['mean']:.4f} H12={sm['acc_H12']['mean']:.4f}±{sm['acc_H12']['std']:.4f}",
            flush=True,
        )
    return out


def run_t2(steps: int = 240) -> dict[str, object]:
    """`T2` : composition `S_4` en profondeur (`K=1..4 -> K4, K8, K12`, 3 graines)."""
    print(f"[T2] S_4 depth composition steps={steps} (3 seeds)", flush=True)
    _, mul = _build_s4_table()
    cfg = LieDepthLoopConfig(
        vocab_size=24, d_model=64, n_heads=4, base_d_ff=128, causal=False, conv_kernel=1
    )
    eg = torch.Generator().manual_seed(9002)
    eval_sets = {k: _sample_s4(256, k, mul, eg) for k in (4, 8, 12)}
    arms = ("L0a_euler_postln", "GK_d4", "GK_d16", "GK_d64")
    out: dict[str, object] = {}
    for arm in arms:
        runs, n_p = [], 0
        for seed in SEEDS:
            torch.manual_seed(seed)
            m: LieDepthLoopModel = (
                LieDepthLoopModel(arm, cfg) if arm == "L0a_euler_postln" else _SphModel(arm, cfg)
            )
            n_p = count_parameters(m)
            gen, opt = (
                torch.Generator().manual_seed(2000 + seed * 97),
                torch.optim.AdamW(m.parameters(), lr=3.5e-3),
            )
            m.train()
            for s in range(steps):
                k = int(
                    torch.randint(
                        1, min(4, 1 + s // max(1, steps // 4)) + 1, (1,), generator=gen
                    ).item()
                )
                toks, sg, ch = _sample_s4(64, k, mul, gen)
                loss = F.cross_entropy(m(toks, k, 1.0, step_tokens=sg)[:, 1, :], ch[:, k])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            with torch.no_grad():
                runs.append(
                    {
                        f"acc_K{k}": round(
                            float(
                                (m(toks, k, 1.0, step_tokens=sg)[:, 1, :].argmax(-1) == ch[:, k])
                                .float()
                                .mean()
                            ),
                            4,
                        )
                        for k, (toks, sg, ch) in eval_sets.items()
                    }
                )
        sm = _summarize(runs)
        out[arm] = {"params": n_p, "per_seed": runs, "summary": sm}
        print(
            f"  [{arm:16s}] p={n_p:,} K4={sm['acc_K4']['mean']:.4f} K8={sm['acc_K8']['mean']:.4f} K12={sm['acc_K12']['mean']:.4f}±{sm['acc_K12']['std']:.4f}",
            flush=True,
        )
    return out


@torch.no_grad()
def _eval_t3(
    model: nn.Module,
    va_ids: Tensor,
    tb: Tensor,
    tok: FastCurriculumBPE,
    seq_len: int,
    n_eval: int,
    n_loops: int = 1,
    dt: float | None = None,
    want_ex: bool = False,
) -> dict[str, object]:
    model.eval()
    k = min(n_eval, max(1, (int(va_ids.numel()) - 1) // seq_len))
    nll = byt = 0.0
    exs: list[tuple[float, str, str, str]] = []
    for wi in range(k):
        wf = va_ids[wi * seq_len : (wi + 1) * seq_len + 1]
        x, y = wf[:-1].unsqueeze(0), wf[1:]
        lg = (
            model(x) if isinstance(model, ModdedNanoGPTCore) else model(x, n_loops=n_loops, dt=dt)
        )[0].float()
        wn, wb = float(F.cross_entropy(lg, y, reduction="sum").item()), float(tb[y].sum().item())
        nll, byt = nll + wn, byt + wb
        if want_ex:
            exs.append(
                (
                    (wn / _LN2) / max(1.0, wb),
                    _safe_dec(tok, wf[:24].tolist()),
                    _safe_dec(tok, wf[24:40].tolist()),
                    _safe_dec(tok, lg.argmax(-1).tolist()[23:39]),
                )
            )
    res: dict[str, object] = {"bpc": round((nll / _LN2) / max(1.0, byt), 4)}
    if want_ex and exs:
        exs.sort(key=lambda r: r[0])
        for key, row in (("good", exs[0]), ("bad", exs[-1])):
            res[key] = {
                "bpc": round(row[0], 4),
                "prompt": row[1],
                "expected": row[2],
                "predicted": row[3],
            }
    return res


def run_t3(
    tr_ids: Tensor,
    va_ids: Tensor,
    tok: FastCurriculumBPE,
    tb: Tensor,
    steps: int = 240,
    arms: tuple[str, ...] | None = None,
) -> dict[str, object]:
    """`T3` : prose FR `240` pas `BoundsMuonAdamW + WSD`, iso-params, `3` graines."""
    d, nl, nh, d_ff_wy, seq_len, bsz = 128, 4, 2, 336, 128, 4
    d_ff_par = max(8, ((3 * d_ff_wy) // 2 // 8) * 8)
    print(
        f"[T3] Prose general_fr.txt d={d} L={nl} H={nh} T={seq_len} bsz={bsz} st={steps} (3 seeds)",
        flush=True,
    )
    ref_p = UnifiedODLM(
        UnifiedODConfig(
            tok.vocab_size, d, nl, 1, nh, d_ff_wy, 64, use_triton=False, tie_weights=False
        )
    ).num_parameters()
    dff_gpt = match_nanogpt_dff(ref_p, tok.vocab_size, d, nl, nh)
    sel_arms = arms or (
        "ModdedNanoGPTCore",
        "W1_euler",
        "Unified_GK_d4",
        "Unified_GK_d16",
        "Unified_GK_d64",
        "Unified_GK_d64_nogamma",
    )
    probe_x = va_ids[: seq_len * 4].view(4, seq_len)
    out: dict[str, object] = {}
    for arm in sel_arms:
        runs, best_bpc, best_ex, n_p = [], 1e9, None, 0
        for seed in SEEDS:
            torch.manual_seed(seed)
            if arm == "ModdedNanoGPTCore":
                m: nn.Module = ModdedNanoGPTCore(
                    ModdedNanoGPTConfig(
                        tok.vocab_size, d, nl, nh, dff_gpt, max_seq_len=seq_len, tie_weights=False
                    )
                )
                base_dt: float | None = None
            elif arm == "W1_euler":
                m = LieW1LM(
                    LieW1Config(
                        tok.vocab_size,
                        d,
                        nl,
                        1,
                        nh,
                        d_ff_wy,
                        "euler",
                        1.0,
                        64,
                        False,
                        True,
                        2.0,
                        False,
                    )
                )
                base_dt = 1.0
            elif arm == "Parallel_GK_d64_relu2_x0":
                c = UnifiedODConfig(
                    tok.vocab_size,
                    d,
                    nl,
                    1,
                    nh,
                    d_ff_par,
                    64,
                    None,
                    True,
                    True,
                    64,
                    False,
                    True,
                    2.0,
                    False,
                    "relu2",
                    True,
                )
                m = UnifiedODLM(c)
                base_dt = c.eff_dt
            else:
                ds = 4 if "d4" in arm else (16 if "d16" in arm else 64)
                c = UnifiedODConfig(
                    tok.vocab_size,
                    d,
                    nl,
                    1,
                    nh,
                    d_ff_wy,
                    ds,
                    None,
                    False,
                    "nogamma" not in arm,
                    64,
                    False,
                    True,
                    2.0,
                    False,
                )
                m = UnifiedODLM(c)
                base_dt = c.eff_dt
            n_p = sum(p.numel() for p in m.parameters())
            opt = BoundsMuonAdamW(m, lr_muon=0.02, lr_adam=3e-3, wd_muon=0.01, wd_adam=0.01)
            gen, ar, n_tr = (
                torch.Generator().manual_seed(700 + seed * 31),
                torch.arange(seq_len + 1).unsqueeze(0),
                int(tr_ids.numel()),
            )
            wu, qs = max(1, steps // 10), int(0.75 * steps)
            m.train()
            t0 = time.perf_counter()
            for s in range(steps):
                sc = (
                    (s + 1) / wu
                    if s < wu
                    else (1.0 if s < qs else 1.0 - 0.9 * (s - qs) / max(1, steps - qs))
                )
                opt.set_lr_scale(sc)
                starts = torch.randint(0, max(1, n_tr - seq_len - 1), (bsz,), generator=gen)
                b = tr_ids[starts.unsqueeze(1) + ar]
                loss = F.cross_entropy(
                    m(b[:, :-1]).reshape(-1, tok.vocab_size), b[:, 1:].reshape(-1)
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            ms = 1000.0 * (time.perf_counter() - t0) / steps
            ev = _eval_t3(m, va_ids, tb, tok, seq_len, 12, 1, base_dt, want_ex=True)
            bpc = float(ev["bpc"])  # type: ignore[arg-type]
            met: dict[str, float] = {"val_bpc": bpc, "ms_per_step": round(ms, 2)}
            if base_dt is not None:
                ev2 = _eval_t3(m, va_ids, tb, tok, seq_len, 12, 2, 0.5 * base_dt)
                met["k2_dt_half"] = round(float(ev2["bpc"]) - bpc, 4)  # type: ignore[arg-type]
            if isinstance(m, UnifiedODLM):
                st = probe_so_angle_stats(m, probe_x)
                met["p99_dt_omega"] = st["p99_dt_omega"]
                met["mean_v_norm"] = st["mean_v_norm"]
                with torch.no_grad():
                    met["drift"] = round(m.forward_logits_hidden_drift(probe_x)[2], 7)
            runs.append(met)
            if bpc < best_bpc:
                best_bpc, best_ex = (
                    bpc,
                    {"seed": seed, "good": ev.get("good"), "bad": ev.get("bad")},
                )
        sm = _summarize(runs)
        out[arm] = {"params": n_p, "per_seed": runs, "summary": sm, "examples": best_ex}
        k2 = f"{sm['k2_dt_half']['mean']:+.4f}" if "k2_dt_half" in sm else "   n/a"
        om = f"{sm['p99_dt_omega']['mean']:.3f}" if "p99_dt_omega" in sm else "  n/a"
        print(
            f"  [{arm:24s}] p={n_p:,} {sm['ms_per_step']['mean']:5.1f}ms bpc={sm['val_bpc']['mean']:.4f}±{sm['val_bpc']['std']:.4f} k2={k2} p99={om}",
            flush=True,
        )
    return out


def main() -> None:
    only_parallel = "--only-parallel-probe" in sys.argv[1:]
    torch.set_num_threads(4)
    t_all = time.perf_counter()
    tr_ids, va_ids, tok, tb = _load_real_fr_corpus(vocab_size=512, max_bytes=400_000)
    print(
        f"[DATA] train={int(tr_ids.numel()):,} val={int(va_ids.numel()):,} V={tok.vocab_size}",
        flush=True,
    )
    if only_parallel:
        t3 = run_t3(
            tr_ids,
            va_ids,
            tok,
            tb,
            240,
            arms=("ModdedNanoGPTCore", "Unified_GK_d64", "Parallel_GK_d64_relu2_x0"),
        )
        print(f"[PARALLEL PROBE DONE] {round(time.perf_counter() - t_all, 2)}s", flush=True)
        _ = t3
        return
    payload: dict[str, object] = {
        "wall_time_s": 0.0,
        "seeds": list(SEEDS),
        "T0_kernel": run_t0(),
        "T1_pointer_chasing": run_t1(13, 280),
        "T2_s4_depth": run_t2(240),
        "T3_prose_wsd_240": run_t3(tr_ids, va_ids, tok, tb, 240),
    }
    payload["wall_time_s"] = round(time.perf_counter() - t_all, 2)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"[DONE] {payload['wall_time_s']}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
