r"""CLI Agent local utilisable sur CPU (`UCLM` + mémoire épisodique `BWT=0` + bac à sable Python + `P6`).

Usage :
    # Requête unique (non-interactif)
    uv run --project oracle python oracle/uclm_agent_cli.py \
        --ckpt outputs/checkpoints/c194_UCLM_C193_S512.pt \
        --mem outputs/checkpoints/c194_UCLM_C193_S512_mem.pt \
        --prompt "En physique, la gravité est " --max-bytes 96

    # Session interactive avec mémoire persistante `BWT=0`
    uv run --project oracle python oracle/uclm_agent_cli.py \
        --ckpt outputs/checkpoints/c194_UCLM_C193_S512.pt \
        --mem outputs/checkpoints/c194_UCLM_C193_S512_mem.pt
    Commandes : /remember <fait> | /revise <fait> | /facts | /quit
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT))

from oracle.c189_lang_bench import bytes_to_tensor
from oracle.c193_frontier_arena import (
    PythonSandboxVerifier,
    UCLMC193Model,
    build_arena_models,
    load_memory,
)

DEFAULT_CKPT: Path = ROOT / "outputs" / "checkpoints" / "c194_UCLM_C193_S512.pt"
DEFAULT_MEM: Path = ROOT / "outputs" / "checkpoints" / "c194_UCLM_C193_S512_mem.pt"
DEFAULT_FACTS_STORE: Path = ROOT / "outputs" / "agent_cli_facts.json"

_EXEC_BLOCK_RE = re.compile(r"\[EXEC python\]\s*(.*?)\s*\[/EXEC\]", re.DOTALL)


class EpisodicFactStore:
    """Stock persistant append-only versionné sur disque (`BWT = 0` sur les faits non révisés)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.facts: list[dict[str, str]] = []
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    self.facts = [x for x in raw if isinstance(x, dict) and "text" in x]
            except (OSError, json.JSONDecodeError):
                self.facts = []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.facts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def remember(self, text: str) -> None:
        """Ajoute un fait 1-shot versionné sans écraser les autres faits."""
        clean = text.strip()
        if not clean:
            return
        self.facts.append({"kind": "fact", "text": clean})
        self._save()

    def revise(self, text: str) -> None:
        """Ajoute une révision `B7` horodatée en queue (prioritaire en lecture)."""
        clean = text.strip()
        if not clean:
            return
        self.facts.append({"kind": "revision", "text": clean})
        self._save()

    def format_context(self) -> str:
        """Sérialise les faits actifs en contexte causal compact."""
        if not self.facts:
            return ""
        lines = [
            f"[MEM {item.get('kind', 'fact').upper()}] {item['text']}" for item in self.facts[-24:]
        ]
        return "\n".join(lines) + "\n"


def _load_uclm_checkpoint(
    ckpt_path: Path, mem_path: Path, s_width: int, device: torch.device
) -> UCLMC193Model:
    """Charge le checkpoint `UCLMC193Model` réel et sa table `PY5`."""
    assert ckpt_path.exists(), f"Checkpoint introuvable : {ckpt_path}"
    py5_loaded = None
    if mem_path.exists():
        _, py5_loaded = load_memory(mem_path, device)
    model = build_arena_models(
        s_width=s_width,
        py5_memory=py5_loaded,
        only_models=("UCLM_C193",),
    )["UCLM_C193"]
    assert isinstance(model, UCLMC193Model)
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def generate_with_confidence(
    model: UCLMC193Model,
    prompt_bytes: bytes,
    max_new_bytes: int = 128,
    n_loops: int = 4,
    temperature: float = 0.55,
    top_p: float = 0.85,
    rep_penalty: float = 1.12,
    abstain_threshold: float = 0.14,
    seed: int = 42,
) -> tuple[str, float, bool, float]:
    """Génère avec `top-p`, température, anti-répétition et alerte `P6` sous seuil de confiance."""
    dev = next(model.parameters()).device
    t0 = time.perf_counter()
    state = model.init_memory(1, dev)
    if prompt_bytes:
        state = model.ingest_context(bytes_to_tensor(prompt_bytes, dev), state, n_loops=n_loops)

    probe = torch.zeros((1, 1), dtype=torch.long, device=dev)
    gen = torch.Generator(device=dev.type)
    gen.manual_seed(seed)
    out_bytes: list[int] = []
    max_ps: list[float] = []

    with torch.inference_mode():
        for _ in range(max_new_bytes):
            out = model.score_bytes(probe, state, n_loops=n_loops)
            probs = out.probs[0, 0].detach().float()
            max_ps.append(float(probs.max().item()))
            if temperature <= 1e-4:
                nxt_b = int(probs.argmax().item())
            else:
                p_adj = probs.clone()
                if rep_penalty > 1.0 and out_bytes:
                    for b_prev in out_bytes[-32:]:
                        p_adj[b_prev] = p_adj[b_prev] / rep_penalty
                scaled = torch.log(p_adj.clamp(min=1e-12)) / max(1e-3, temperature)
                p_temp = F.softmax(scaled, dim=-1)
                sorted_p, sorted_idx = torch.sort(p_temp, descending=True)
                cdf = torch.cumsum(sorted_p, dim=-1)
                keep = cdf <= top_p
                keep[0] = True
                if int(keep.sum().item()) < int(sorted_p.shape[0]):
                    keep[int(keep.sum().item())] = True
                filt = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
                filt = filt / filt.sum().clamp(min=1e-12)
                pick = int(torch.multinomial(filt, num_samples=1, generator=gen).item())
                nxt_b = int(sorted_idx[pick].item())

            out_bytes.append(nxt_b)
            state = model.ingest_context(
                torch.tensor([[nxt_b]], dtype=torch.long, device=dev),
                state,
                n_loops=n_loops,
            )
            if nxt_b == 10 and len(out_bytes) >= 8:
                break

    text = bytes(out_bytes).decode("utf-8", errors="replace")
    mean_conf = sum(max_ps) / max(1, len(max_ps))
    is_low_conf = mean_conf < abstain_threshold
    el_ms = 1000.0 * (time.perf_counter() - t0)
    return text, mean_conf, is_low_conf, el_ms


def run_agent_turn(
    model: UCLMC193Model,
    store: EpisodicFactStore,
    user_prompt: str,
    max_new_bytes: int,
    n_loops: int,
    temperature: float,
    top_p: float,
    rep_penalty: float,
    abstain_threshold: float,
    seed: int,
) -> dict[str, object]:
    """Exécute un tour complet : mémoire persistante -> génération -> exec sandbox -> `[OBS]`."""
    ctx_prefix = store.format_context()
    full_prompt = ctx_prefix + user_prompt
    text, mean_conf, low_conf, el_ms = generate_with_confidence(
        model,
        full_prompt.encode("utf-8"),
        max_new_bytes=max_new_bytes,
        n_loops=n_loops,
        temperature=temperature,
        top_p=top_p,
        rep_penalty=rep_penalty,
        abstain_threshold=abstain_threshold,
        seed=seed,
    )

    obs_result: str | None = None
    match = _EXEC_BLOCK_RE.search(text)
    if match is not None:
        code = match.group(1).strip()
        verifier = PythonSandboxVerifier(timeout_s=1.5, mem_limit_mb=256)
        v_res = verifier.verify("exec", code.encode("utf-8"), b"")
        fb = v_res.feedback_bytes.decode("utf-8", errors="replace").strip()
        obs_result = f"[OBS {'PASS' if v_res.passed else 'ERROR'}] {fb}"

    return {
        "prompt": user_prompt,
        "output": text,
        "mean_max_prob": round(mean_conf, 4),
        "p6_abstain_alert": low_conf,
        "obs": obs_result,
        "elapsed_ms": round(el_ms, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CLI Agent local UCLM + mémoire BWT=0 + bac à sable Python"
    )
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--mem", type=Path, default=DEFAULT_MEM)
    parser.add_argument("--facts", type=Path, default=DEFAULT_FACTS_STORE)
    parser.add_argument("--s-width", type=int, default=512)
    parser.add_argument(
        "--prompt", type=str, default=None, help="Exécute une requête unique et quitte"
    )
    parser.add_argument("--max-bytes", type=int, default=96)
    parser.add_argument("--n-loops", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.55)
    parser.add_argument("--top-p", type=float, default=0.85)
    parser.add_argument("--rep-penalty", type=float, default=1.12)
    parser.add_argument("--abstain-threshold", type=float, default=0.14)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    dev = torch.device("cpu")
    model = _load_uclm_checkpoint(args.ckpt, args.mem, args.s_width, dev)
    store = EpisodicFactStore(args.facts)

    if args.prompt is not None:
        res = run_agent_turn(
            model,
            store,
            args.prompt,
            max_new_bytes=args.max_bytes,
            n_loops=args.n_loops,
            temperature=args.temperature,
            top_p=args.top_p,
            rep_penalty=args.rep_penalty,
            abstain_threshold=args.abstain_threshold,
            seed=args.seed,
        )
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(f"{res['output']}")
            if res["p6_abstain_alert"]:
                print(
                    f"[P6 ALERTE] Confiance faible ({res['mean_max_prob']} < {args.abstain_threshold}) : abstention recommandée."
                )
            if res["obs"] is not None:
                print(res["obs"])
            print(f"[meta] conf={res['mean_max_prob']} | {res['elapsed_ms']} ms")
        return

    print("UCLM Agent CLI prêt (/remember <fait> | /revise <fait> | /facts | /quit)")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in {"/quit", "/exit"}:
            break
        if line.startswith("/remember "):
            store.remember(line[len("/remember ") :])
            print(f"[MEM OK] Fait enregistré ({len(store.facts)} entrées actives).")
            continue
        if line.startswith("/revise "):
            store.revise(line[len("/revise ") :])
            print(f"[B7 OK] Révision enregistrée ({len(store.facts)} entrées actives).")
            continue
        if line == "/facts":
            print(store.format_context() or "(aucun fait enregistré)")
            continue
        res = run_agent_turn(
            model,
            store,
            line,
            max_new_bytes=args.max_bytes,
            n_loops=args.n_loops,
            temperature=args.temperature,
            top_p=args.top_p,
            rep_penalty=args.rep_penalty,
            abstain_threshold=args.abstain_threshold,
            seed=args.seed,
        )
        print(res["output"])
        if res["p6_abstain_alert"]:
            print(
                f"[P6 ALERTE] Confiance faible ({res['mean_max_prob']}) : abstention recommandée."
            )
        if res["obs"] is not None:
            print(res["obs"])


if __name__ == "__main__":
    main()
