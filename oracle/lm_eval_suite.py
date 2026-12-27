"""Suite réutilisable d'évaluation de LM causaux (`BPC`, `W8A8`, `distinct-4`, `O(1)`)."""

from __future__ import annotations

import contextlib
import dataclasses
import math
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Protocol, runtime_checkable

import torch
import torch.nn.functional as F
from oracle.looped_spinor_wy import (
    compute_sqnr_db,
    quantize_act_a8_symmetric,
    quantize_weight_w8_per_channel,
)
from torch import Tensor, nn

_LN2: float = math.log(2.0)

DEFAULT_FR_PROMPTS: tuple[tuple[str, str], ...] = (
    ("A_sky", "Pourquoi le ciel est-il bleu en plein jour ? En physique,"),
    ("B_long", "Au début du vingtième siècle, les chercheurs européens ont découvert que"),
    ("C_geo", "La capitale de la France est située sur les rives de la"),
    ("D_hist", "Pendant la Révolution française de 1789, l'Assemblée nationale a adopté"),
    ("E_typos", "Pk le ciel é bleu kan il fé bo é ke le soleil brille ?"),
    ("F_ignorance", "Selon le traité inconnu du flurblop de Martinez publié en 1842,"),
)


class EvalModelProtocol(Protocol):
    """Contrat minimal d'un LM causal évalué par cette suite."""

    vocab_size: int

    def forward(self, token_ids: Tensor) -> Tensor: ...


@runtime_checkable
class _DecodeCapableProtocol(Protocol):
    def init_decode_states(self, bsz: int, dev: torch.device, dtype: torch.dtype) -> object: ...
    def step_decode(self, token_id: Tensor, state: object) -> tuple[Tensor, Tensor, object]: ...


@runtime_checkable
class _PrefillKVProtocol(Protocol):
    def prefill_kv(self, token_ids: Tensor, state: object) -> tuple[Tensor, Tensor, object]: ...


@contextlib.contextmanager
def _eval_mode(model: object) -> Iterator[None]:
    was_train = isinstance(model, nn.Module) and model.training
    if isinstance(model, nn.Module):
        model.eval()
    try:
        yield
    finally:
        if isinstance(model, nn.Module) and was_train:
            model.train()


def _seq_byte_len(tok_bytes_cpu: Tensor, ids: Sequence[int]) -> int:
    limit = int(tok_bytes_cpu.numel())
    return sum(int(tok_bytes_cpu[t].item()) for t in ids if 0 <= t < limit)


def _distinct_n(ids: Sequence[int], n: int = 4) -> float:
    if len(ids) < n or n <= 0:
        return 1.0
    return len({tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)}) / (len(ids) - n + 1)


def _state_nbytes(obj: object) -> int:
    if isinstance(obj, Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, (list, tuple)):
        return sum(_state_nbytes(x) for x in obj)
    if isinstance(obj, dict):
        return sum(_state_nbytes(v) for v in obj.values())
    nb = getattr(obj, "nbytes", None)
    if callable(nb):
        val = nb()
        return int(val) if isinstance(val, int) else 0
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return sum(_state_nbytes(getattr(obj, f.name)) for f in dataclasses.fields(obj))
    return 0


def _window_count(val_tokens: Tensor, seq_len: int, n_windows: int) -> int:
    if seq_len <= 0 or n_windows <= 0:
        raise ValueError(f"seq_len et n_windows doivent être > 0 (reçu {seq_len}, {n_windows})")
    n_win = min(n_windows, (int(val_tokens.numel()) - 1) // seq_len)
    if n_win < 1:
        raise ValueError(f"val_tokens trop court ({int(val_tokens.numel())}) pour {seq_len=}")
    return n_win


@torch.inference_mode()
def eval_val_bpc_with_examples(
    model: EvalModelProtocol, val_tokens: Tensor, tok_bytes: Tensor,
    decode_fn: Callable[[Sequence[int]], str], *, seq_len: int, n_windows: int, device: torch.device,
) -> dict[str, object]:  # fmt: skip
    """Mesure `val_bpc`, `bpc_early`, `bpc_late`, `delta_long` et 1 bon / 1 mauvais exemple."""
    n_win = _window_count(val_tokens, seq_len, n_windows)
    tb_cpu = tok_bytes.detach().cpu()
    early_cut, late_start = max(1, seq_len // 4), seq_len - max(1, seq_len // 4)
    span = min(12, early_cut)
    probe_i = min(early_cut, max(1, seq_len - span))
    tot_nll = early_nll = late_nll = 0.0
    tot_b = early_b = late_b = 0
    examples: list[tuple[float, dict[str, object]]] = []
    with _eval_mode(model):
        for w in range(n_win):
            ch = val_tokens[w * seq_len : (w + 1) * seq_len + 1].to(device, dtype=torch.long)
            with torch.amp.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                logits = model.forward(ch[:-1].unsqueeze(0))[0].float()
            per_tok = F.cross_entropy(logits, ch[1:], reduction="none")
            ids = [int(t) for t in ch.tolist()]
            n_bw = _seq_byte_len(tb_cpu, ids[1:])
            w_nll = float(per_tok.sum().item())
            tot_nll, tot_b = tot_nll + w_nll, tot_b + n_bw
            early_nll += float(per_tok[:early_cut].sum().item())
            early_b += _seq_byte_len(tb_cpu, ids[1 : early_cut + 1])
            late_nll += float(per_tok[late_start:].sum().item())
            late_b += _seq_byte_len(tb_cpu, ids[late_start + 1 :])
            win_bpc = (w_nll / _LN2) / float(max(1, n_bw))
            pred_ids = [int(t) for t in logits[probe_i : probe_i + span].argmax(dim=-1).tolist()]
            examples.append((win_bpc, {
                "bpc": round(win_bpc, 4), "prompt": decode_fn(ids[: probe_i + 1])[-140:],
                "expected": decode_fn(ids[probe_i + 1 : probe_i + 1 + span]),
                "predicted": decode_fn(pred_ids),
            }))  # fmt: skip
    examples.sort(key=lambda item: item[0])
    val_bpc = (tot_nll / _LN2) / float(max(1, tot_b))
    bpc_early = (early_nll / _LN2) / float(max(1, early_b))
    bpc_late = (late_nll / _LN2) / float(max(1, late_b))
    return {
        "n_windows": n_win, "seq_len": seq_len, "val_bpc": round(val_bpc, 4),
        "bpc_early": round(bpc_early, 4), "bpc_late": round(bpc_late, 4),
        "delta_long": round(bpc_early - bpc_late, 4),
        "example_good": examples[0][1], "example_bad": examples[-1][1],
    }  # fmt: skip


@torch.inference_mode()
def eval_w8a8_sqnr(
    model: EvalModelProtocol, val_tokens: Tensor, tok_bytes: Tensor, *,
    seq_len: int, n_windows: int, device: torch.device,
    exclude_names: tuple[str, ...] = ("head", "lm_head"),
) -> dict[str, object]:  # fmt: skip
    """Quantifie temporairement les `nn.Linear` en `W8A8` et vérifie la restauration exacte."""
    if not isinstance(model, nn.Module):
        raise TypeError("eval_w8a8_sqnr exige une instance de torch.nn.Module")
    n_win, excl = _window_count(val_tokens, seq_len, n_windows), set(exclude_names)
    targets = [
        (n, m)
        for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and n not in excl and n.split(".")[-1] not in excl
    ]
    orig_p = {n: m.weight for n, m in targets}
    clones = {n: p.detach().clone() for n, p in orig_p.items()}
    q_p = {n: nn.Parameter(quantize_weight_w8_per_channel(w), False) for n, w in clones.items()}
    tb_cpu, sqnrs, tot_b = tok_bytes.detach().cpu(), list[float](), 0
    nll_b = nll_t = nll_k = 0.0
    try:
        with _eval_mode(model):
            for w in range(n_win):
                ch = val_tokens[w * seq_len : (w + 1) * seq_len + 1].to(device, dtype=torch.long)
                x, y = ch[:-1].unsqueeze(0), ch[1:]
                tot_b += _seq_byte_len(tb_cpu, [int(t) for t in y.tolist()])
                with torch.amp.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                    nll_b += float(F.cross_entropy(model.forward(x)[0].float(), y, reduction="sum"))
                    for is_ptok in (False, True):
                        mode = "per_token" if is_ptok else "per_tensor"
                        handles: list[torch.utils.hooks.RemovableHandle] = []
                        for n, m in targets:
                            m.weight = q_p[n]

                            def _hk(_m: nn.Module, a: tuple[Tensor, ...], qm: str = mode, rec: bool = not is_ptok) -> Tensor:  # fmt: skip
                                qa = quantize_act_a8_symmetric(a[0], mode=qm)
                                if rec:
                                    sqnrs.append(compute_sqnr_db(a[0], qa))
                                return qa

                            handles.append(m.register_forward_pre_hook(_hk))
                        try:
                            loss = float(F.cross_entropy(model.forward(x)[0].float(), y, reduction="sum"))  # fmt: skip
                            nll_k, nll_t = (nll_k + loss, nll_t) if is_ptok else (nll_k, nll_t + loss)  # fmt: skip
                        finally:
                            for h in handles:
                                h.remove()
                            for n, m in targets:
                                m.weight = orig_p[n]
    finally:
        for n, m in targets:
            m.weight = orig_p[n]
    restored = all(torch.equal(m.weight.detach(), clones[n]) for n, m in targets)
    bb, bt, bk = (v / _LN2 / float(max(1, tot_b)) for v in (nll_b, nll_t, nll_k))
    return {
        "n_windows": n_win, "n_quant_layers": len(targets), "bpb_base": round(bb, 4),
        "w8a8_delta_bpb": round(bt - bb, 4), "w8a8_ptok_delta_bpb": round(bk - bb, 4),
        "min_sqnr_per_tensor_db": round(min(sqnrs), 3) if sqnrs else None,
        "mean_sqnr_per_tensor_db": round(sum(sqnrs) / len(sqnrs), 3) if sqnrs else None,
        "weights_restored_ok": restored,
    }  # fmt: skip


@torch.inference_mode()
def eval_generations_d4(
    model: EvalModelProtocol, prompts: Sequence[tuple[str, str]] | None,
    encode_fn: Callable[[str], Sequence[int]], decode_fn: Callable[[Sequence[int]], str],
    *, max_new_tokens: int = 64, device: torch.device,
) -> dict[str, object]:  # fmt: skip
    """Génère en glouton sur `prompts` et mesure `distinct-4` par prompt et en moyenne."""
    samples: dict[str, dict[str, object]] = {}
    d4s: list[float] = []
    with _eval_mode(model):
        for name, prompt in DEFAULT_FR_PROMPTS if prompts is None else prompts:
            seq = torch.tensor([[int(t) for t in encode_fn(prompt)] or [0]], device=device)
            gen: list[int] = []
            for _ in range(max_new_tokens):
                with torch.amp.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                    nxt = int(model.forward(seq)[0, -1].float().argmax(dim=-1).item())
                gen.append(nxt)
                seq = torch.cat((seq, torch.tensor([[nxt]], device=device)), dim=1)
            d4 = _distinct_n(gen, 4)
            d4s.append(d4)
            samples[name] = {"prompt": prompt, "output": decode_fn(gen)[:240], "d4": round(d4, 4)}
    return {"mean_d4": round(sum(d4s) / max(1, len(d4s)), 4) if d4s else 0.0, "samples": samples}


@torch.inference_mode()
def eval_decode_memory_probe(
    model: EvalModelProtocol, *, ctx_lens: tuple[int, ...] = (4096, 8192),
    device: torch.device, n_gen_tokens: int = 8,
) -> dict[str, object]:  # fmt: skip
    """Mesure `state_mb` et `ms_per_tok` après warmup via `init_decode_states`/`step_decode`."""
    if not isinstance(model, _DecodeCapableProtocol):
        return {"supported": False, "reason": "missing init_decode_states/step_decode"}
    is_cuda = device.type == "cuda"
    state_dt, results = (torch.bfloat16 if is_cuda else torch.float32), dict[str, object](supported=True)  # fmt: skip
    with _eval_mode(model):
        for ctx in ctx_lens:
            if ctx <= 0:
                raise ValueError(f"ctx_len doit être > 0, reçu {ctx}")
            if is_cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            p_ids = torch.arange(ctx, device=device, dtype=torch.long) % model.vocab_size
            st = model.init_decode_states(1, device, state_dt)
            with torch.amp.autocast(device.type, torch.bfloat16, enabled=is_cuda):
                if isinstance(model, _PrefillKVProtocol):
                    _, _, st = model.prefill_kv(p_ids.unsqueeze(0), st)
                    pf_n, mode = ctx, "kv_prefill"
                else:
                    pf_n, mode = min(ctx, 8), "step_decode_state"
                    for i in range(pf_n):
                        _, _, st = model.step_decode(p_ids[i : i + 1], st)
                tok1, sb = p_ids[-1:], _state_nbytes(st)
                _, _, _ = model.step_decode(tok1, st)
                if is_cuda:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(n_gen_tokens):
                    _, _, st = model.step_decode(tok1, st)
                if is_cuda:
                    torch.cuda.synchronize(device)
            ms = 1000.0 * (time.perf_counter() - t0) / float(max(1, n_gen_tokens))
            vr = float(torch.cuda.max_memory_allocated(device)) / (1024.0**2) if is_cuda else 0.0
            results[f"T{ctx}"] = {
                "ctx_len": ctx, "prefill_tokens": pf_n, "mode": mode, "state_bytes": sb,
                "state_mb": round(sb / (1024.0**2), 6), "ms_per_tok": round(ms, 3),
                "peak_vram_mb": round(vr, 1),
            }  # fmt: skip
    return results
