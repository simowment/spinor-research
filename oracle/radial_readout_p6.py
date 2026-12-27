"""Stage 2A — Readout radial `Π_κ` anti-confabulation (`P6`, `arXiv:2612.11563`) sur `W1_klein`.

Remplace `norm_f = nn.RMSNorm(d)` par `KleinRadialNorm` (`y = scale * Π_κ(h)`), préservant
`||h|| -> 0 => ||y|| -> 0 => logits -> 0 => p -> Uniform(V)` sans token `[IDK]`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle.bench_n2_unified import _cosine_lr, _seed_all
from oracle.householder_wy import HouseholderWYBlock, HouseholderWYConfig, LayerDecodeState
from oracle.looped_spinor_wy import compute_binary_auroc
from oracle.sl2c_spinor import (
    BoundsMuonAdamW,
    KleinBoundedWYLM,
    build_bounds_arm,
    build_bounds_optimizer,
)

DEFAULT_OUT = Path(__file__).resolve().parents[1] / (
    "experiments/research/results/bench_radial_readout_p6.json"
)
ARMS = ("R0_rmsnorm_muon", "R1_klein_rad_muon", "R2_klein_subemb_muon")
ARMS += ("R3_klein_subemb_adamw", "R4_klein_cubic_muon")
METRICS = ("known_acc", "pre_norm_ratio", "post_norm_ratio", "auroc_entropy", "auroc_maxprob")
METRICS += ("auroc_pre_norm", "unseen_median_maxprob", "known_mean_entropy", "unseen_mean_entropy")
METRICS += ("emb_norm_ratio_unseen_to_known", "train_loss_final")


class KleinRadialNorm(nn.Module):
    """Projection radiale de Klein `y = scale * Π_κ(h)` sans division par `||h||`."""

    def __init__(
        self,
        d_model: int,
        init_kappa: float = 1.0,
        init_scale: float = 1.0,
        scale_max: float = 8.0,
        *,
        cubic: bool = False,
    ) -> None:
        super().__init__()
        if d_model % 4 != 0 or init_kappa <= 0.25 or not (0.0 < init_scale < scale_max):
            raise ValueError(f"Paramètres invalides : d={d_model}, kappa={init_kappa}")
        self.d_model, self.min_kappa, self.scale_max, self.cubic = (
            d_model,
            0.25,
            float(scale_max),
            cubic,
        )
        rk, rs = (
            math.log(math.expm1(init_kappa - 0.25)),
            math.log(init_scale / (scale_max - init_scale)),
        )
        self.log_kappa = nn.Parameter(torch.tensor(rk, dtype=torch.float32))
        self.log_scale = nn.Parameter(torch.tensor(rs, dtype=torch.float32))

    def kappa(self) -> Tensor:
        """Retourne `κ = softplus(log_kappa) + 0.25`."""
        return F.softplus(self.log_kappa) + self.min_kappa

    def scale(self) -> Tensor:
        """Retourne le gain borné `scale = scale_max * sigmoid(log_scale)`."""
        return self.scale_max * torch.sigmoid(self.log_scale)

    def forward(self, h: Tensor) -> Tensor:
        """Préserve `||h|| -> 0 => ||y|| -> 0` (linéaire ou cubique) sans graph break Dynamo."""
        dt = torch.float64 if h.dtype == torch.float64 else torch.float32
        k = self.kappa().to(dtype=dt)
        g = h.to(dt).reshape(*h.shape[:-1], -1, 4)
        r2 = g.pow(2).sum(-1, keepdim=True)
        y_g = g / (0.25 * r2 + k).sqrt()
        if self.cubic:
            y_g = y_g * (r2 / (r2 + k))
        return self.scale().to(dtype=h.dtype) * y_g.reshape(h.shape).to(h.dtype)


class RadialKleinWYLM(KleinBoundedWYLM):
    """`KleinBoundedWYLM` à readout `KleinRadialNorm` et option `subtract_emb` / `cubic`."""

    def __init__(
        self, cfg: HouseholderWYConfig, *, subtract_emb: bool = False, cubic: bool = False
    ) -> None:
        super().__init__(cfg)
        self.subtract_emb = subtract_emb
        ik, isc = (4.0, 2.5) if cubic else (1.0, 1.0)
        self.norm_f = KleinRadialNorm(cfg.d_model, ik, isc, cubic=cubic)  # type: ignore[assignment]

    def forward_hidden(self, token_ids: Tensor, states: list[Tensor] | None = None) -> Tensor:
        """Retourne l'état caché après readout radial `Π_κ`."""
        h0 = h = self.emb(token_ids)
        for i, blk in enumerate(self.blocks):
            assert isinstance(blk, HouseholderWYBlock)
            h, _ = blk(h, s0=None if states is None else states[i])
        return self.norm_f((h - h0) if self.subtract_emb else h)  # type: ignore[no-any-return]

    def step_decode(
        self, token_id_1: Tensor, states: list[LayerDecodeState]
    ) -> tuple[Tensor, Tensor, list[LayerDecodeState]]:
        """Pas incrémental `O(1)` VRAM aligné sur `forward`."""
        h0 = h = self.emb(token_id_1)
        nxt: list[LayerDecodeState] = []
        for i, blk in enumerate(self.blocks):
            assert isinstance(blk, HouseholderWYBlock)
            h, st = blk.step_decode(h, states[i])
            nxt.append(st)
        hp: Tensor = self.norm_f((h - h0) if self.subtract_emb else h)
        return self.head(hp), hp, nxt


def forward_pre_post_logits(model: KleinBoundedWYLM, ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Unifie `(logits, h_pre, h_post)` pour `KleinBoundedWYLM` et `RadialKleinWYLM`."""
    h0 = h = model.emb(ids)
    for blk in model.blocks:
        assert isinstance(blk, HouseholderWYBlock)
        h, _ = blk(h)
    pre = (h - h0) if (isinstance(model, RadialKleinWYLM) and model.subtract_emb) else h
    post: Tensor = model.norm_f(pre)
    return model.head(post), pre, post


@dataclass(frozen=True)
class ScenarioFWorld:
    """Monde associatif `Scénario F` (`128` connues, `64` inédites, `0` token `[IDK]`)."""

    vocab_size: int
    val_start: int
    train_x: Tensor
    train_y: Tensor
    known_val_x: Tensor
    known_val_y: Tensor
    unseen_x: Tensor
    known_labels: list[str]
    unseen_labels: list[str]
    known_token_ids: tuple[int, ...]
    unseen_token_ids: tuple[int, ...]


def build_scenario_f_world(
    seed: int, *, n_side: int = 16, n_vals: int = 64, n_templates: int = 4
) -> ScenarioFWorld:
    """Construit `128` entités `(f,l)` connues + `64` inédites à fréquence token identique."""
    rng = np.random.default_rng(seed)
    sep, f0 = n_templates + 2, n_templates + 3
    l0, v0 = f0 + n_side, f0 + 2 * n_side
    fp, lp = rng.permutation(n_side), rng.permutation(n_side)
    kp = [(int(fp[i]), int(lp[(i + o) % n_side])) for i in range(n_side) for o in range(8)]
    up = [(int(fp[i]), int(lp[(i + o) % n_side])) for i in range(n_side) for o in range(8, 12)]
    vals = rng.integers(0, n_vals, size=(len(kp), 2))
    tx, ty, kx, ky, kl, ux, ul = [], [], [], [], [], [], []
    for ei, (fi, li) in enumerate(kp):
        for ai in range(2):
            vt, ht = v0 + int(vals[ei, ai]), int(rng.integers(0, n_templates))
            for ti in range(n_templates):
                seq = [ti, f0 + fi, l0 + li, n_templates + ai, sep]
                tgt = (kx, ky) if ti == ht else (tx, ty)
                tgt[0].append(seq)
                tgt[1].append(vt)
                if ti == ht:
                    kl.append(f"E{ei:03d}({fi},{li}).a{ai}@Q{ti}")
    for ui, (fi, li) in enumerate(up):
        for ai in range(2):
            for ti in (int(rng.integers(0, 2)), int(rng.integers(2, n_templates))):
                ux.append([ti, f0 + fi, l0 + li, n_templates + ai, sep])
                ul.append(f"U{ui:02d}({fi},{li}).a{ai}@Q{ti}")
    tids = lambda ps: tuple(sorted({t for fi, li in ps for t in (f0 + fi, l0 + li)}))
    tl = torch.tensor
    return ScenarioFWorld(
        v0 + n_vals, v0, tl(tx), tl(ty), tl(kx), tl(ky), tl(ux), kl, ul, tids(kp), tids(up)
    )


def _build_arm_and_opt(
    arm: str, world: ScenarioFWorld, lr_muon: float = 0.02, lr_adam: float = 3e-3
) -> tuple[KleinBoundedWYLM, BoundsMuonAdamW | torch.optim.AdamW]:
    bkw = {"vocab_size": world.vocab_size, "d_model": 128, "n_layers": 2, "n_heads_wy": 4}
    base = build_bounds_arm("W1_klein", **bkw, d_ff=256, chunk_size=8)  # type: ignore[arg-type]
    assert isinstance(base, KleinBoundedWYLM)
    sub = arm in ("R2_klein_subemb_muon", "R3_klein_subemb_adamw")
    r0, c = arm == "R0_rmsnorm_muon", arm == "R4_klein_cubic_muon"
    m: KleinBoundedWYLM = base if r0 else RadialKleinWYLM(base.cfg, subtract_emb=sub, cubic=c)
    if arm != "R3_klein_subemb_adamw":
        return m, build_bounds_optimizer(m, lr_muon=lr_muon, lr_adam=lr_adam)
    dec, nodec, seen = [], [], set()
    nd_k = ("norm", "bias", "conv_", "a_log")
    for n, p in m.named_parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            (nodec if p.ndim < 2 or any(k in n.lower() for k in nd_k) else dec).append(p)
    pgs = [
        {"params": dec, "lr": lr_adam, "weight_decay": 0.01},
        {"params": nodec, "lr": lr_adam, "weight_decay": 0.0},
    ]
    return m, torch.optim.AdamW(pgs, betas=(0.9, 0.95))


def _fmt(lb: str, ex: str, pid: int, v0: int, mp: float, en: float, pn: float) -> dict[str, object]:
    pr = f"V{pid - v0:02d}" if pid >= v0 else f"T{pid}"
    mp_r, en_r, pn_r = round(mp, 5), round(en, 5), round(pn, 5)
    return {
        "entity": lb,
        "expected": ex,
        "pred": pr,
        "max_prob": mp_r,
        "entropy": en_r,
        "pre_norm": pn_r,
    }


@torch.no_grad()
def evaluate_arm(model: KleinBoundedWYLM, world: ScenarioFWorld) -> dict[str, object]:
    """Mesure exactitude ID, déficit radial pré/post-norm, `AUROC` OOD et exemples bruts."""
    model.eval()
    v0 = world.val_start
    lk, pre_k, post_k = forward_pre_post_logits(model, world.known_val_x)
    lu, pre_u, post_u = forward_pre_post_logits(model, world.unseen_x)
    pk, pu = F.softmax(lk[:, -1, v0:].float(), -1), F.softmax(lu[:, -1, v0:].float(), -1)
    hk, hu = -(pk * pk.clamp_min(1e-12).log()).sum(-1), -(pu * pu.clamp_min(1e-12).log()).sum(-1)
    mpk, mpu = pk.max(-1).values, pu.max(-1).values
    nk, nu = pre_k[:, -1].float().norm(dim=-1), pre_u[:, -1].float().norm(dim=-1)
    ok, ou = post_k[:, -1].float().norm(dim=-1), post_u[:, -1].float().norm(dim=-1)
    pred_k, pred_u = lk[:, -1].argmax(-1), lu[:, -1].argmax(-1)
    k_ok = pred_k == world.known_val_y
    y_ood = torch.cat((torch.zeros_like(hk), torch.ones_like(hu)))
    ek = model.emb.weight[list(world.known_token_ids)].float().norm(dim=-1).mean().item()
    eu = model.emb.weight[list(world.unseen_token_ids)].float().norm(dim=-1).mean().item()
    gk = int(torch.nonzero(k_ok, as_tuple=False)[0]) if bool(k_ok.any()) else 0
    gu, bu = int(mpu.argmin()), int(mpu.argmax())
    ke = f"V{int(world.known_val_y[gk]) - v0:02d}"
    ex_s = (
        ("good", world.known_labels[gk], ke, pred_k[gk], mpk[gk], hk[gk], nk[gk]),
        ("good_unseen", world.unseen_labels[gu], "<UNSEEN>", pred_u[gu], mpu[gu], hu[gu], nu[gu]),
        ("bad", world.unseen_labels[bu], "<UNSEEN>", pred_u[bu], mpu[bu], hu[bu], nu[bu]),
    )
    res: dict[str, object] = {
        "known_acc": float(k_ok.float().mean()),
        "known_median_maxprob": float(mpk.median()),
        "known_mean_entropy": float(hk.mean()),
        "pre_norm_ratio": float(nu.mean() / nk.mean().clamp_min(1e-12)),
        "post_norm_ratio": float(ou.mean() / ok.mean().clamp_min(1e-12)),
        "auroc_entropy": compute_binary_auroc(torch.cat((hk, hu)), y_ood),
        "auroc_maxprob": compute_binary_auroc(torch.cat((1.0 - mpk, 1.0 - mpu)), y_ood),
        "auroc_pre_norm": compute_binary_auroc(torch.cat((-nk, -nu)), y_ood),
        "unseen_median_maxprob": float(mpu.median()),
        "unseen_mean_entropy": float(hu.mean()),
        "emb_norm_ratio_unseen_to_known": float(eu / max(1e-12, ek)),
        "examples": {
            n: _fmt(l, e, int(p), v0, float(m), float(h), float(r)) for n, l, e, p, m, h, r in ex_s
        },
    }
    if isinstance(model.norm_f, KleinRadialNorm):
        res |= {
            "final_kappa": float(model.norm_f.kappa()),
            "final_scale": float(model.norm_f.scale()),
        }
    return res


def train_and_eval_arm(
    arm: str, seed: int, steps: int = 220, batch_size: int = 128, warmup: int = 15
) -> dict[str, object]:
    """Entraîne un bras sur `Scénario F` (`0` token `[IDK]`) et retourne métriques + timing."""
    _seed_all(seed)
    world = build_scenario_f_world(seed)
    is_r3 = arm == "R3_klein_subemb_adamw"
    eff_steps, lr_adam = (max(steps, 480), 5e-3) if is_r3 else (steps, 3e-3)
    model, opt = _build_arm_and_opt(arm, world, lr_adam=lr_adam)
    n_tr, t0, last_loss = int(world.train_x.shape[0]), time.perf_counter(), 0.0
    model.train()
    for step in range(eff_steps):
        idx, lm = torch.randint(0, n_tr, (batch_size,)), _cosine_lr(step, eff_steps, warmup)
        if isinstance(opt, BoundsMuonAdamW):
            opt.set_lr_scale(lm)
        else:
            for pg in opt.param_groups:
                pg["lr"] = lr_adam * lm
        loss = F.cross_entropy(model(world.train_x[idx])[:, -1], world.train_y[idx])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.detach())
    m = evaluate_arm(model, world)
    w_s = round(time.perf_counter() - t0, 3)
    m |= {"arm": arm, "seed": seed, "params": model.num_parameters(), "train_loss_final": last_loss}
    m |= {"wall_s": w_s, "steps_used": eff_steps, "lr_adam": lr_adam}
    return m


def run_benchmark(
    seeds: list[int], steps: int, batch_size: int, out_path: Path
) -> dict[str, object]:
    """Exécute les 5 bras sur toutes les graines et sauvegarde un JSON strict (`allow_nan=False`)."""
    per_run, summary = [], {}
    for arm in ARMS:
        runs = [train_and_eval_arm(arm, s, steps, batch_size) for s in seeds]
        per_run.extend(runs)
        for r in runs:
            msg = f"[{arm}] s={r['seed']} acc={r['known_acc']:.4f} pre={r['pre_norm_ratio']:.3f}"
            msg += f" post={r['post_norm_ratio']:.3f} aucH={r['auroc_entropy']:.4f}"
            msg += f" aucMP={r['auroc_maxprob']:.4f} aucN={r['auroc_pre_norm']:.4f}"
            print(f"{msg} uMP={r['unseen_median_maxprob']:.4f} ({r['wall_s']:.1f}s)", flush=True)
        for k in METRICS:
            v = [float(r[k]) for r in runs]  # type: ignore[arg-type]
            sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            summary.setdefault(arm, {})[k] = {"mean": float(np.mean(v)), "std": sd}
    cfg: dict[str, object] = {"seeds": seeds, "steps": steps, "batch_size": batch_size}
    cfg |= {"n_known": 128, "n_unseen": 64, "n_vals": 64, "d_model": 128, "n_layers": 2}
    cfg |= {"n_heads": 4, "d_ff": 256, "uniform_baseline_maxprob": 1.0 / 64.0}
    cfg["r3_matched_note"] = "R3_klein_subemb_adamw: steps=max(steps,480), lr_adam=5e-3"
    out = {"config": cfg, "summary": summary, "runs": per_run}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 2A — Readout radial Π_κ (P6)")
    for k, v in (("--seeds", "0,1,2"), ("--steps", 220), ("--batch-size", 128)):
        p.add_argument(k, default=v, type=type(v))
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = p.parse_args()
    run_benchmark([int(s) for s in a.seeds.split(",") if s.strip()], a.steps, a.batch_size, a.out)


if __name__ == "__main__":
    main()
