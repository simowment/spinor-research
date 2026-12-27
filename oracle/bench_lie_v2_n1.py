"""Banc causal `N1` CPU : `B0..B4` sur prose réelle `FineWeb-2 FR` + pointer chasing `T1`.

Usage :
    uv run --project oracle python -u oracle/bench_lie_v2_n1.py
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

from oracle import bench_phase2b_spinor_wy_gpu as _p2b
from oracle.bench_lie_depth_n1 import _sample_cycle
from oracle.data_cleanup import FastCurriculumBPE
from oracle.lie_depth_loop import LieDepthLoopConfig, LieDepthLoopModel, count_parameters
from oracle.lie_hyperbolic_cayley import (
    V2_ARMS,
    LieV2Config,
    LieV2W1LM,
    cayley_su2_step,
    hyperbolic_cayley_spinor_step,
    init_hyperbolic_from_emb,
    mobius_klein_step,
)

OUT_PATH = Path("experiments/research/results/bench_lie_v2_n1.json")
CORPUS_PATH = Path("data/train_multidomain/general_fr.txt")
SEEDS: tuple[int, ...] = (0, 1, 2)
_LN2 = math.log(2.0)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    mu = sum(vals) / len(vals)
    return round(mu, 4), round(math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)), 4)


def _load_real_fr_corpus(
    vocab_size: int = 512, max_bytes: int = 400_000
) -> tuple[Tensor, Tensor, FastCurriculumBPE, Tensor]:
    """Charge un vrai extrait `general_fr.txt` (`FineWeb-2 FR` / multi-domaine)."""
    with CORPUS_PATH.open("r", encoding="utf-8", errors="replace") as f:
        raw = f.read(max_bytes)
    docs = [d.strip() for d in raw.split("\n\n---\n\n") if d.strip()]
    if len(docs) < 4:
        docs = [p.strip() for p in raw.split("\n\n") if len(p.strip()) > 60]
    cut = max(2, int(0.85 * len(docs)))
    tr_docs, va_docs = docs[:cut], docs[cut:]
    cache = OUT_PATH.parent / f"lie_v2_n1_bpe_v{vocab_size}.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    tok = FastCurriculumBPE.fit_or_load(
        tr_docs, cache_path=cache, vocab_size=vocab_size, fit_sample_bytes=min(max_bytes, 300_000)
    )
    tr_ids = torch.tensor(tok.encode_docs(tr_docs), dtype=torch.long)
    va_ids = torch.tensor(tok.encode_docs(va_docs), dtype=torch.long)
    tb = _p2b._precompute_token_byte_lens(tok)
    return tr_ids, va_ids, tok, tb


def _safe_dec(tok: FastCurriculumBPE, ids: list[int]) -> str:
    return _p2b._safe_decode_ids(tok, ids).replace("\n", "\\n")[:120]


@torch.no_grad()
def _eval_lm(
    model: LieV2W1LM,
    va_ids: Tensor,
    tb: Tensor,
    tok: FastCurriculumBPE,
    seq_len: int,
    n_eval: int,
    n_loops: int,
    dt: float,
    want_examples: bool = False,
) -> dict[str, object]:
    model.eval()
    k = min(n_eval, max(1, (int(va_ids.numel()) - 1) // seq_len))
    nll = byt = max_abs = 0.0
    exs: list[tuple[float, str, str, str]] = []
    for wi in range(k):
        wf = va_ids[wi * seq_len : (wi + 1) * seq_len + 1]
        x, y = wf[:-1].unsqueeze(0), wf[1:]
        h = model(x, n_loops=n_loops, dt=dt, return_hidden=True)
        lg = model.head(h)[0].float()
        wn, wb = float(F.cross_entropy(lg, y, reduction="sum").item()), float(tb[y].sum().item())
        nll, byt = nll + wn, byt + wb
        max_abs = max(max_abs, float(h.detach().abs().max().item()))
        if want_examples:
            exs.append((
                (wn / _LN2) / max(1.0, wb),
                _safe_dec(tok, wf[:24].tolist()),
                _safe_dec(tok, wf[24:40].tolist()),
                _safe_dec(tok, lg.argmax(-1).tolist()[23:39]),
            ))  # fmt: skip
    out: dict[str, object] = {
        "bpc": round((nll / _LN2) / max(1.0, byt), 4),
        "max_abs": round(max_abs, 4),
    }
    if want_examples and exs:
        exs.sort(key=lambda r: r[0])
        for key, row in (("example_good", exs[0]), ("example_bad", exs[-1])):
            out[key] = {
                "bpc": round(row[0], 4),
                "prompt": row[1],
                "expected": row[2],
                "predicted": row[3],
            }
    return out


def _run_prose_regime(
    regime: str,
    n_layers: int,
    k_train: int,
    tr_ids: Tensor,
    va_ids: Tensor,
    tok: FastCurriculumBPE,
    tb: Tensor,
    *,
    d_model: int = 192,
    n_heads: int = 4,
    d_ff: int = 512,
    seq_len: int = 256,
    bsz: int = 4,
    steps: int = 80,
) -> dict[str, object]:
    """Expérience 1 : micro-LM `FineWeb-2 FR` (`4L k=1` ou `2L×2 k=2`), `3` graines."""
    print(
        f"[EXP1:{regime}] L={n_layers} k={k_train} d={d_model} T={seq_len} st={steps}", flush=True
    )
    eval_cfgs = [(2, 1.0), (3, 1.0), (4, 1.0), (2, 0.50)] if k_train > 1 else [(1, 1.0), (2, 0.50)]
    arms_out: dict[str, object] = {}
    for arm in V2_ARMS:
        per_seed: list[dict[str, float]] = []
        best_ex: dict[str, object] | None = None
        best_bpc, n_params = 1e9, 0
        for seed in SEEDS:
            torch.manual_seed(seed)
            cfg = LieV2Config(
                vocab_size=tok.vocab_size, d_model=d_model, n_layers=n_layers, k_train=k_train,
                n_heads=n_heads, d_ff=d_ff, arm=arm, chunk_size=64, use_triton=False,
            )  # fmt: skip
            model = LieV2W1LM(cfg)
            n_params = model.num_parameters()
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
            gen = torch.Generator().manual_seed(500 + seed * 31)
            n_tr, ar = int(tr_ids.numel()), torch.arange(seq_len + 1).unsqueeze(0)
            model.train()
            t0 = time.perf_counter()
            for _ in range(steps):
                starts = torch.randint(0, max(1, n_tr - seq_len - 1), (bsz,), generator=gen)
                batch = tr_ids[starts.unsqueeze(1) + ar]
                logits = model(batch[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, tok.vocab_size), batch[:, 1:].reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            met: dict[str, float] = {
                "ms_per_step": round(1000.0 * (time.perf_counter() - t0) / float(steps), 2)
            }
            for ke, dt in eval_cfgs:
                want = ke == k_train and dt == 1.0
                ev = _eval_lm(model, va_ids, tb, tok, seq_len, 8, ke, dt, want_examples=want)
                key = f"bpc_k{ke}_dt{dt:.2f}"
                met[key] = float(ev["bpc"])  # type: ignore[arg-type]
                if want:
                    met["max_abs"] = float(ev["max_abs"])  # type: ignore[arg-type]
                    if met[key] < best_bpc:
                        best_bpc, best_ex = (
                            met[key],
                            {
                                "seed": seed,
                                "good": ev.get("example_good"),
                                "bad": ev.get("example_bad"),
                            },
                        )
            per_seed.append(met)
        summary = {
            k: {"mean": m, "std": s}
            for k in per_seed[0]
            for m, s in [_mean_std([r[k] for r in per_seed])]
        }
        arms_out[arm] = {
            "params": n_params,
            "per_seed": per_seed,
            "summary": summary,
            "examples": best_ex,
        }
        bk = f"bpc_k{k_train}_dt1.00"
        print(
            f"  [{arm:21s}] p={n_params:,} {summary['ms_per_step']['mean']:5.1f}ms "
            f"{bk}={summary[bk]['mean']:.4f}±{summary[bk]['std']:.4f} "
            f"max_abs={summary['max_abs']['mean']:.2f}",
            flush=True,
        )
    return {"n_layers": n_layers, "k_train": k_train, "eval_cfgs": eval_cfgs, "arms": arms_out}


class _T1V2Model(LieDepthLoopModel):
    """Réutilise exactement `LieDepthLoopModel` (`L4a`), en changeant le seul pas `step()`."""

    def __init__(self, v2_mode: str, cfg: LieDepthLoopConfig) -> None:
        super().__init__("L4a_klein_torque_euler", cfg)
        self.v2_mode = v2_mode

    def forward_memory_trajectory(
        self, edge_u: Tensor, edge_v: Tensor, q0: Tensor, n_steps: int, dt: float = 1.0
    ) -> list[Tensor]:
        mem_raw = self.emb(edge_u) + self.stem_proj(self.emb(edge_v))
        h_raw = self.emb(q0).unsqueeze(1)
        states: list[Tensor] = []
        if self.v2_mode == "B2_su2_cayley":
            mem = F.normalize(
                mem_raw.reshape(*mem_raw.shape[:-1], self.n_blocks, 4), dim=-1
            ).reshape(mem_raw.shape)
            q = F.normalize(h_raw.reshape(*h_raw.shape[:-1], self.n_blocks, 4), dim=-1)
            for _ in range(n_steps):
                v = self.field(2.0 * q.reshape(h_raw.shape), 2.0 * mem).reshape(*q.shape)
                q = cayley_su2_step(v, q, dt)
                states.append(q.reshape(h_raw.shape))
            return states
        mem_b = mem_raw.reshape(*mem_raw.shape[:-1], self.n_blocks, 4)
        if self.v2_mode == "B3_hyperbolic_cayley":
            x, rho, q_hat = init_hyperbolic_from_emb(
                h_raw.reshape(*h_raw.shape[:-1], self.n_blocks, 4)
            )
            for _ in range(n_steps):
                v = self.field(x.reshape(h_raw.shape), mem_b.reshape(mem_raw.shape)).reshape(
                    *x.shape
                )
                x, rho, q_hat = hyperbolic_cayley_spinor_step(v, rho, q_hat, dt)
                states.append(x.reshape(h_raw.shape))
            return states
        x = h_raw.reshape(*h_raw.shape[:-1], self.n_blocks, 4)
        for _ in range(n_steps):
            v = self.field(x.reshape(h_raw.shape), mem_b.reshape(mem_raw.shape)).reshape(*x.shape)
            x = mobius_klein_step(v, x, dt)
            states.append(x.reshape(h_raw.shape))
        return states


def _run_t1_check(m_nodes: int = 13, steps: int = 360) -> dict[str, object]:
    """Expérience 2 : pointer chasing `T1` (`M=13`, `H=1..4 -> 4, 8, 12`, `1` graine)."""
    print(f"[EXP2:T1] M={m_nodes} steps={steps} H_train=1..4 -> H4, H8, H12", flush=True)
    cfg = LieDepthLoopConfig(vocab_size=m_nodes, d_model=64, n_heads=4, base_d_ff=128)
    eg = torch.Generator().manual_seed(9001)
    eval_sets = {h: _sample_cycle(256, m_nodes, h, eg) for h in (4, 8, 12)}
    t1_arms = (
        "L0b_euler_preln", "L4a_klein_torque_euler", "B2_su2_cayley",
        "B3_hyperbolic_cayley", "B4_mobius_klein",
    )  # fmt: skip
    out: dict[str, object] = {}
    for arm in t1_arms:
        torch.manual_seed(0)
        m: nn.Module = LieDepthLoopModel(arm, cfg) if arm.startswith("L") else _T1V2Model(arm, cfg)  # type: ignore[arg-type]
        assert isinstance(m, LieDepthLoopModel)
        n_p, gen, opt = (
            count_parameters(m),
            torch.Generator().manual_seed(1000),
            torch.optim.AdamW(m.parameters(), lr=4e-3),
        )
        m.train()
        t0 = time.perf_counter()
        for s in range(steps):
            h = int(torch.randint(1, min(4, 1 + s // (steps // 4)) + 1, (1,), generator=gen).item())
            u, v, q0, _, ch = _sample_cycle(64, m_nodes, h, gen)
            loss = F.cross_entropy(
                m.readout(m.forward_memory_trajectory(u, v, q0, h, 1.0)[-1].squeeze(1)), ch[:, h]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        m.eval()
        met: dict[str, float] = {"wall_s": round(time.perf_counter() - t0, 2)}
        ex_good = ex_bad = None
        with torch.no_grad():
            for h, (u, v, q0, _, ch) in eval_sets.items():
                preds = m.readout(
                    m.forward_memory_trajectory(u, v, q0, h, 1.0)[-1].squeeze(1)
                ).argmax(-1)
                met[f"acc_H{h}"] = round(float((preds == ch[:, h]).float().mean().item()), 4)
                if h == 12:
                    ok = (preds == ch[:, 12]).nonzero(as_tuple=False).flatten()
                    bd = (preds != ch[:, 12]).nonzero(as_tuple=False).flatten()
                    ig, ib = (int(ok[0]) if ok.numel() else 0), (int(bd[0]) if bd.numel() else 0)
                    ex_good = {
                        "q0": int(ch[ig, 0]),
                        "expected_H12": int(ch[ig, 12]),
                        "pred_H12": int(preds[ig]),
                    }
                    ex_bad = {
                        "q0": int(ch[ib, 0]),
                        "expected_H12": int(ch[ib, 12]),
                        "pred_H12": int(preds[ib]),
                    }
        out[arm] = {"params": n_p, "metrics": met, "examples_H12": {"good": ex_good, "bad": ex_bad}}
        print(
            f"  [{arm:22s}] p={n_p:,} {met['wall_s']:4.1f}s H4={met['acc_H4']:.4f} H8={met['acc_H8']:.4f} H12={met['acc_H12']:.4f}",
            flush=True,
        )
    return {"m_nodes": m_nodes, "steps": steps, "arms": out}


def main() -> None:
    torch.set_num_threads(4)
    t_all = time.perf_counter()
    tr_ids, va_ids, tok, tb = _load_real_fr_corpus(vocab_size=512, max_bytes=400_000)
    print(
        f"[DATA] train={int(tr_ids.numel()):,} val={int(va_ids.numel()):,} V={tok.vocab_size}",
        flush=True,
    )
    payload: dict[str, object] = {
        "wall_time_s": 0.0,
        "seeds": list(SEEDS),
        "exp1_prose_4L_k1": _run_prose_regime("4L_k1", 4, 1, tr_ids, va_ids, tok, tb),
        "exp1_prose_2Lx2_k2": _run_prose_regime("2Lx2_k2", 2, 2, tr_ids, va_ids, tok, tb),
        "exp2_t1_pointer_chasing": _run_t1_check(m_nodes=13, steps=360),
    }
    payload["wall_time_s"] = round(time.perf_counter() - t_all, 2)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"[DONE] {payload['wall_time_s']}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
