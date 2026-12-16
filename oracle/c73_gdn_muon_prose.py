"""C73 — Test de suivi sur le gagnant de C71 (`C_gdn_pos`, 13,15 M params) : optimiseur Muon (2D) + AdamW (1D/emb).

Variable unique par rapport à `C_gdn_pos` de C71 (`0,8432` bpc brut, `0,8086` hybride, `62 %` B5,
`95 %` Stage A, `701,7 s` T4) : remplacer `AdamW` sur les matrices de poids 2D internes par
`Muon` (orthogonalisation Newton-Schulz à 5 itérations en fp32), en gardant `AdamW` sur les
embeddings liés (`emb`/`head`) et tous les paramètres 1D (normes, biais).

Usage :
    uv run --project oracle python -u oracle/c73_gdn_muon_prose.py --selfcheck
    uv run --project oracle python -u oracle/c73_gdn_muon_prose.py --epochs 2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT / "oracle"))

from experiments.research.c52_e0_ct_trie_kn5 import EOS_ID, TEST_PATH, TRAIN_PATH
from oracle.c66_e0_prose_xlstm_b5 import VALID_PATH, CompactKN5
from oracle.c69_fluent_r1_proposer import (
    CKPT_DIR,
    CKPT_TRIE,
    build_multiregister_corpus,
    load_boundary_trie_json,
)
from oracle.c71_d1_arch_state_tracking import (
    GAP_N_SLICES,
    GAP_SLICE_BYTES,
    MAIN_SEED,
    _build_arm_model,
    _even_slices,
    eval_arm_all_probes,
    sample_prose_continuations,
)

OUT_JSON = ROOT / "experiments" / "research" / "results" / "c73_gdn_muon_prose.json"


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalisation polaire Newton-Schulz (Jordan et al., Muon) en fp32 pour stabilité T4."""
    assert g.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        aa = x @ x.T
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.T
    return x


class Muon2D(torch.optim.Optimizer):
    """Optimiseur Muon minimal pour matrices 2D internes uniquement (momentum Nesterov + NS-5)."""

    def __init__(
        self,
        params: list[nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ) -> None:
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "ns_steps": ns_steps,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: object = None) -> None:  # type: ignore[override]
        for group in self.param_groups:
            lr = float(group["lr"])
            beta = float(group["momentum"])
            wd = float(group["weight_decay"])
            ns_steps = int(group["ns_steps"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf: torch.Tensor = st["buf"]
                buf.mul_(beta).add_(g)
                # Nesterov lookahead
                u = g.add(buf, alpha=beta)
                u_orth = zeropower_via_newtonschulz5(u, steps=ns_steps)
                # Mise à l'échelle RMS standard Muon : sqrt(max(1, rows / cols))
                scale = math.sqrt(max(1.0, p.size(0) / max(1, p.size(1))))
                if wd > 0.0:
                    p.data.mul_(1.0 - lr * wd)
                p.data.add_(u_orth.to(p.dtype), alpha=-lr * scale)


def split_muon_adamw_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Sépare matrices 2D internes (Muon) vs embeddings/tête LM/vecteurs 1D (AdamW)."""
    muon_params: list[nn.Parameter] = []
    adam_params: list[nn.Parameter] = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_emb_or_head = name.startswith(("emb", "lm_head", "head"))
        if p.ndim == 2 and min(p.shape) > 1 and not is_emb_or_head:
            muon_params.append(p)
        else:
            adam_params.append(p)
    return muon_params, adam_params


def train_gdn_muon(
    model: nn.Module,
    train_ids: list[int],
    n_epochs: int = 2,
    batch_size: int = 32,
    seq_len: int = 256,
    lr_muon: float = 0.02,
    lr_adam: float = 1.5e-3,
    seed: int = MAIN_SEED,
    label: str = "C73_gdn_pos_muon",
) -> dict[str, float]:
    """Entraîne `C_gdn_pos` sous le même schedule que C71 mais avec Muon (2D) + AdamW (1D/emb)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    arr = np.asarray(train_ids, dtype=np.int64)
    n_blocks = (len(arr) - 1) // seq_len
    steps_per_epoch = max(1, n_blocks // batch_size)
    total_steps = n_epochs * steps_per_epoch

    muon_p, adam_p = split_muon_adamw_params(model)
    opt_muon = Muon2D(muon_p, lr=lr_muon, momentum=0.95, weight_decay=0.01)
    opt_adam = torch.optim.AdamW(adam_p, lr=lr_adam, weight_decay=0.01)
    print(
        f"[{label}] params: muon_2d={sum(p.numel() for p in muon_p):,} "
        f"adam_1d_emb={sum(p.numel() for p in adam_p):,}",
        flush=True,
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    step = 0
    last_loss = 0.0
    model.train()

    for ep in range(n_epochs):
        perm = rng.permutation(n_blocks)
        for bi in range(steps_per_epoch):
            starts = perm[bi * batch_size : (bi + 1) * batch_size] * seq_len
            x_np = np.empty((batch_size, seq_len), dtype=np.int64)
            y_np = np.empty((batch_size, seq_len), dtype=np.int64)
            for row, st in enumerate(starts):
                x_np[row, 0] = arr[st - 1] if st > 0 else EOS_ID
                x_np[row, 1:] = arr[st : st + seq_len - 1]
                y_np[row, :] = arr[st : st + seq_len]

            xb = torch.from_numpy(x_np).to(device, non_blocking=True)
            yb = torch.from_numpy(y_np).to(device, non_blocking=True)

            warm = max(1, int(0.05 * total_steps))
            if step < warm:
                mult = (step + 1) / warm
            else:
                prog = (step - warm) / max(1, total_steps - warm)
                mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt_muon.param_groups:
                pg["lr"] = lr_muon * mult
            for pg in opt_adam.param_groups:
                pg["lr"] = lr_adam * mult

            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, _ = model(xb)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt_muon)
            scaler.unscale_(opt_adam)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt_muon)
            scaler.step(opt_adam)
            scaler.update()

            last_loss = float(loss.item())
            step += 1
            if step % max(1, steps_per_epoch // 4) == 0 or step == total_steps:
                el = time.time() - t0
                tps = (step * batch_size * seq_len) / max(1e-6, el)
                print(
                    f"[{label}] ep={ep + 1}/{n_epochs} step={step}/{total_steps} "
                    f"loss={last_loss:.4f} mult={mult:.3f} tok/s={tps:,.0f} ({el:.1f}s)",
                    flush=True,
                )

    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.time() - t0
    total_tokens = float(total_steps * batch_size * seq_len)
    return {
        "train_sec": round(train_sec, 2),
        "tokens_per_sec": round(total_tokens / max(1e-6, train_sec), 1),
        "final_loss": round(last_loss, 4),
        "total_tokens_seen": total_tokens,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description="C73 — Muon (2D) + AdamW (1D/emb) sur C_gdn_pos")
    cli.add_argument("--selfcheck", action="store_true")
    cli.add_argument("--epochs", type=int, default=2)
    cli.add_argument("--lr-muon", type=float, default=0.02)
    cli.add_argument("--seed", type=int, default=MAIN_SEED)
    cli.add_argument("--out", type=Path, default=OUT_JSON)
    args = cli.parse_args()

    trie = load_boundary_trie_json(CKPT_TRIE)
    if args.selfcheck:
        torch.manual_seed(args.seed)
        m = _build_arm_model("C_gdn_pos", trie)
        muon_p, adam_p = split_muon_adamw_params(m)
        g = torch.randn(64, 128)
        orth = zeropower_via_newtonschulz5(g)
        err = float((orth @ orth.T - torch.eye(64)).abs().max().item())
        print(
            json.dumps(
                {
                    "muon_2d_params": sum(p.numel() for p in muon_p),
                    "adam_1d_emb_params": sum(p.numel() for p in adam_p),
                    "total_params": sum(p.numel() for p in m.parameters()),
                    "ns5_orth_max_err": round(err, 4),
                }
            )
        )
        assert err < 0.5, f"NS5 error too high: {err}"
        return

    corpus_b = build_multiregister_corpus()
    train_ids = trie.encode(corpus_b)

    raw_fr_15m = TRAIN_PATH.read_bytes()[:15_000_000]
    kn5 = CompactKN5(trie, discount=0.75)
    kn5.fit(trie.encode(raw_fr_15m), min_ctx_c4=2, min_ctx_c5=2)

    val_ids = trie.encode(VALID_PATH.read_bytes()[:30_000])
    t20_b = TEST_PATH.read_bytes()[:20_000]
    t20_ids = trie.encode(t20_b)
    t128_b = TEST_PATH.read_bytes()[20_000:148_000]
    t128_ids = trie.encode(t128_b)

    seen_fr_b = corpus_b[: min(len(corpus_b), 28_000_000)]
    train_gap_slices = [
        (trie.encode(b), len(b)) for b in _even_slices(seen_fr_b, GAP_N_SLICES, GAP_SLICE_BYTES)
    ]
    valid_gap_slices = [
        (trie.encode(b), len(b))
        for b in _even_slices(VALID_PATH.read_bytes(), GAP_N_SLICES, GAP_SLICE_BYTES)
    ]
    valid_raw_lines = [
        line.strip()
        for line in VALID_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
        if len(line.strip()) >= 80
    ]
    prose_prompts = [
        " ".join(line.split()[:8])
        for line in valid_raw_lines[:: max(1, len(valid_raw_lines) // 6)][:6]
    ]

    torch.manual_seed(args.seed)
    model = _build_arm_model("C_gdn_pos", trie)
    label = f"C73_gdn_pos_muon_ep{args.epochs}_seed{args.seed}"
    train_meta = train_gdn_muon(
        model,
        train_ids,
        n_epochs=args.epochs,
        batch_size=32,
        seq_len=256,
        lr_muon=args.lr_muon,
        lr_adam=1.5e-3,
        seed=args.seed,
        label=label,
    )
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arm": label,
            "seed": args.seed,
            "state_dict": {
                k: (v.cpu().half() if v.is_floating_point() else v.cpu())
                for k, v in model.state_dict().items()
            },
        },
        CKPT_DIR / f"{label}.pt",
    )
    metrics = eval_arm_all_probes(
        model,
        trie,
        kn5,
        val_ids,
        t20_ids,
        len(t20_b),
        t128_ids,
        len(t128_b),
        train_gap_slices,
        valid_gap_slices,
    )
    prose_samples = sample_prose_continuations(model, trie, prose_prompts)
    report = {
        "experiment_id": "C73",
        "arm": label,
        "epochs": args.epochs,
        "lr_muon": args.lr_muon,
        "seed": args.seed,
        "train": train_meta,
        **metrics,
        "prose_samples": prose_samples,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[C73 DONE] {json.dumps({k: v for k, v in report.items() if k != 'prose_samples'})}",
        flush=True,
    )


if __name__ == "__main__":
    main()
