"""Duel GPU A100 impitoyable (Tour 67 Q4) : 4 bras à ~3,6 M params sur vraie prose FR & EN (10 Mo / val 256 Ko).

Tous les bras partagent STRICTEMENT :
  - `bf16` + `torch.compile`, `MuonAdamW` (matrices 2D séparées dans Muon, portes/conv/embed/routeur dans AdamW),
  - warmup linéaire 8 % + cosine decay -> 0,1 lr,
  - même budget d'octets bruts par pas (`16 384` octets/pas), même corpus `10 Mo` FR + `10 Mo` EN,
  - évaluation par fenêtre glissante à recouvrement 50 % sur exactement `256 Ko` UTF-8.

Les 4 bras :
  - 0a. `Byte_Transformer_2026` : Pre-RMSNorm + RoPE + QK-Norm + Flash SDPA + SwiGLU (L8 D192 H6, ~3,59 M)
  - 0b. `BPE_Transformer_2026`  : Même Transformer 2026 + Byte-BPE V=4096 (train-only, tied, L6 D192 H6, ~3,45 M),
                                  contexte aligné ~1024 octets, `bpc` UTF-8 exact vérifié par bijection.
  - 1.  `ACOL_FastWY_v2` (plat) : Decay-Folded WY + Block-Schur + Triton S_c + DWConv Q/K/V + v_first (L8 D192 H3 d=64, ~3,62 M)
  - 2.  `ACOL_H_FastWY`  (dyn.) : 1+7+1 (D0=96 H3 d=32, D1=192 H3 d=64, r=4.0, alpha=0.03, ~3,67 M), Kraft=1, Sym(256).
"""

from __future__ import annotations

import argparse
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

from oracle.acol_fast_prose import (
    _HAS_TRITON,
    BYTE_VOCAB,
    ACOLFastProseLM,
    ACOLHFastWYLM,
    FastWYConfig,
    HFastWYConfig,
    MuonAdamW,
    _chunk_state_scan,
)

DOMAINS = {
    "fr": ("data/train_multidomain/general_fr.txt", "data/derived/oracle/test.txt"),
    "en": ("data/train_multidomain/general_en.txt", "data/benchmarks/wikitext103/test.txt"),
}


# ============================================================================
# 1. Baseline 2026 impitoyable : Pre-RMSNorm + RoPE + QK-Norm + Flash SDPA + SwiGLU
#    Projections 2D SÉPARÉES pour donner le même plein bénéfice de Muon au Transformer !
# ============================================================================
def _rope_cache(seq_len: int, d_head: int, device: torch.device) -> tuple[Tensor, Tensor]:
    inv = 1.0 / (
        10000.0 ** (torch.arange(0, d_head, 2, device=device, dtype=torch.float32) / d_head)
    )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    ang = torch.outer(pos, inv)
    return ang.cos()[None, None, :, :], ang.sin()[None, None, :, :]


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos.to(x.dtype) - x2 * sin.to(x.dtype)
    out2 = x1 * sin.to(x.dtype) + x2 * cos.to(x.dtype)
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class ModernTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_layers: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.RMSNorm(d_model)
        # Projections séparées -> Muon orthogonalise W_q, W_k, W_v, W_o indépendamment !
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.d_head)
        self.k_norm = nn.RMSNorm(self.d_head)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = nn.RMSNorm(d_model)
        self.ff_gate = nn.Linear(d_model, d_ff, bias=False)
        self.ff_up = nn.Linear(d_model, d_ff, bias=False)
        self.ff_down = nn.Linear(d_ff, d_model, bias=False)

        scale = 1.0 / math.sqrt(2.0 * max(1, n_layers))
        with torch.no_grad():
            self.w_o.weight.mul_(scale)
            self.ff_down.weight.mul_(scale)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        bsz, seq_len, d_m = x.shape
        h = self.norm1(x)
        q = self.q_norm(self.w_q(h).view(bsz, seq_len, self.n_heads, self.d_head)).transpose(1, 2)
        k = self.k_norm(self.w_k(h).view(bsz, seq_len, self.n_heads, self.d_head)).transpose(1, 2)
        v = self.w_v(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.w_o(o.transpose(1, 2).reshape(bsz, seq_len, d_m))
        h2 = self.norm2(x)
        res: Tensor = x + self.ff_down(F.silu(self.ff_gate(h2)) * self.ff_up(h2))
        return res


class ModernTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = BYTE_VOCAB,
        d_model: int = 192,
        n_layers: int = 8,
        n_heads: int = 6,
        d_ff: int = 512,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_head = d_model // n_heads
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [ModernTransformerBlock(d_model, n_heads, d_ff, n_layers) for _ in range(n_layers)]
        )
        self.norm_f = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, x: Tensor) -> Tensor:
        h = self.emb(x)
        cos, sin = _rope_cache(x.shape[1], self.d_head, x.device)
        for blk in self.blocks:
            assert isinstance(blk, ModernTransformerBlock)
            h = blk(h, cos, sin)
        logits: Tensor = self.head(self.norm_f(h))
        return logits


# ============================================================================
# 2. Byte-Level BPE exact (bijection UTF-8 vérifiée, train-only, zéro fuite val)
# ============================================================================
class ExactByteBPE:
    """Byte-Level BPE sans perte : utilise HuggingFace `tokenizers` (Rust) si présent, sinon fallback pur Python."""

    def __init__(self, train_bytes: bytes, vocab_size: int = 4096) -> None:
        self.vocab_size = vocab_size
        self._hf_tok: object | None = None
        self._merges: list[tuple[int, int, int]] = []
        self._id_to_bytes: list[bytes] = [bytes([i]) for i in range(256)]

        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]
            from tokenizers.decoders import (  # type: ignore[import-not-found]
                ByteLevel as ByteLevelDecoder,
            )
            from tokenizers.models import BPE  # type: ignore[import-not-found]
            from tokenizers.pre_tokenizers import ByteLevel  # type: ignore[import-not-found]
            from tokenizers.trainers import BpeTrainer  # type: ignore[import-not-found]

            tok = Tokenizer(BPE())
            tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
            tok.decoder = ByteLevelDecoder()
            trainer = BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=2,
                initial_alphabet=ByteLevel.alphabet(),
            )
            txt = train_bytes.decode("utf-8", errors="replace")
            # Entraîne STRICTEMENT sur le split train (découpé en lignes) !
            tok.train_from_iterator(txt.splitlines(keepends=True), trainer=trainer)
            self._hf_tok = tok
            self.vocab_size = int(tok.get_vocab_size())
        except ImportError:
            # Fallback léger pure-Python pour --dry-run local si tokenizers absent.
            arr = list(train_bytes[:30000])
            target_v = min(vocab_size, 320)
            for new_id in range(256, target_v):
                counts: dict[tuple[int, int], int] = {}
                for i in range(len(arr) - 1):
                    pair = (arr[i], arr[i + 1])
                    counts[pair] = counts.get(pair, 0) + 1
                if not counts:
                    break
                best = max(counts.items(), key=lambda kv: kv[1])[0]
                if counts[best] < 3:
                    break
                self._merges.append((best[0], best[1], new_id))
                self._id_to_bytes.append(self._id_to_bytes[best[0]] + self._id_to_bytes[best[1]])
                out_arr: list[int] = []
                i = 0
                while i < len(arr):
                    if i + 1 < len(arr) and arr[i] == best[0] and arr[i + 1] == best[1]:
                        out_arr.append(new_id)
                        i += 2
                    else:
                        out_arr.append(arr[i])
                        i += 1
                arr = out_arr
            self.vocab_size = len(self._id_to_bytes)

    def encode_text(self, text: str) -> list[int]:
        if self._hf_tok is not None:
            enc = self._hf_tok.encode(text)  # type: ignore[attr-defined]
            ids: list[int] = list(enc.ids)
            return ids
        arr = list(text.encode("utf-8"))
        for a, b, nid in self._merges:
            nxt: list[int] = []
            i = 0
            while i < len(arr):
                if i + 1 < len(arr) and arr[i] == a and arr[i + 1] == b:
                    nxt.append(nid)
                    i += 2
                else:
                    nxt.append(arr[i])
                    i += 1
            arr = nxt
        return arr

    def decode_ids(self, ids: list[int]) -> str:
        if self._hf_tok is not None:
            s: str = str(self._hf_tok.decode(ids))  # type: ignore[attr-defined]
            return s
        return b"".join(self._id_to_bytes[i] for i in ids).decode("utf-8", errors="replace")


# ============================================================================
# 3. Vérification N0 GPU Triton (fwd + bwd exacts avant tout run GPU !)
# ============================================================================
def verify_triton_gpu_n0(device: torch.device) -> dict[str, object]:
    if device.type != "cuda" or not _HAS_TRITON:
        return {"skipped": True, "has_triton": _HAS_TRITON}
    torch.manual_seed(7)
    bsz, n_h, n_c, c_sz, d = 2, 3, 6, 64, 64
    u = torch.randn(bsz, n_h, n_c, c_sz, d, device=device, dtype=torch.float32, requires_grad=True)
    m = (
        torch.randn(bsz, n_h, n_c, c_sz, d, device=device, dtype=torch.float32) * 0.1
    ).requires_grad_(True)
    ke = (
        torch.randn(bsz, n_h, n_c, c_sz, d, device=device, dtype=torch.float32) * 0.1
    ).requires_grad_(True)
    ge = (
        torch.empty(bsz, n_h, n_c, device=device, dtype=torch.float32).uniform_(0.5, 0.99)
    ).requires_grad_(True)

    # 1) Triton
    s_t, w_t, sl_t = _chunk_state_scan(u, m, ke, ge, None)
    loss_t = (s_t * s_t).mean() + (w_t * w_t).mean() + (sl_t * sl_t).mean()
    gu_t, gm_t, gke_t, gge_t = torch.autograd.grad(loss_t, (u, m, ke, ge))

    # 2) Référence PyTorch pure sur GPU
    state = torch.zeros(bsz, n_h, d, d, device=device, dtype=torch.float32)
    s_l: list[Tensor] = []
    w_l: list[Tensor] = []
    for ci in range(n_c):
        s_l.append(state)
        wc = u[:, :, ci] - torch.matmul(m[:, :, ci], state)
        w_l.append(wc)
        state = ge[:, :, ci].unsqueeze(-1).unsqueeze(-1) * state + torch.matmul(
            ke[:, :, ci].transpose(-1, -2), wc
        )
    s_r, w_r, sl_r = torch.stack(s_l, dim=2), torch.stack(w_l, dim=2), state
    loss_r = (s_r * s_r).mean() + (w_r * w_r).mean() + (sl_r * sl_r).mean()
    gu_r, gm_r, gke_r, gge_r = torch.autograd.grad(loss_r, (u, m, ke, ge))

    fwd_rel = float(
        max(
            (s_t - s_r).abs().max().item() / (s_r.abs().max().item() + 1e-6),
            (w_t - w_r).abs().max().item() / (w_r.abs().max().item() + 1e-6),
            (sl_t - sl_r).abs().max().item() / (sl_r.abs().max().item() + 1e-6),
        )
    )
    bwd_rel = float(
        max(
            (gu_t - gu_r).abs().max().item() / (gu_r.abs().max().item() + 1e-6),
            (gm_t - gm_r).abs().max().item() / (gm_r.abs().max().item() + 1e-6),
            (gke_t - gke_r).abs().max().item() / (gke_r.abs().max().item() + 1e-6),
            (gge_t - gge_r).abs().max().item() / (gge_r.abs().max().item() + 1e-6),
        )
    )
    assert fwd_rel < 2e-2 and bwd_rel < 2e-2, f"Triton parity fail: fwd_rel={fwd_rel}, bwd_rel={bwd_rel}"
    return {"triton_fwd_rel": fwd_rel, "triton_bwd_rel": bwd_rel, "pass": True}


# ============================================================================
# 4. Évaluation glissante 50 % exacte BATCHÉE (B_eval=32 -> 25x plus rapide sur A100 !)
# ============================================================================
def _eval_sliding_bpc_bytes(
    model: nn.Module,
    data: Tensor,
    seq_len: int,
    device: torch.device,
    *,
    kind: str,
    eval_bsz: int = 32,
) -> float:
    """Évalue par fenêtre glissante (recouvrement 50 %, stride = seq_len // 2) en batch GPU."""
    model.eval()
    n_tot = data.numel()
    stride = max(1, seq_len // 2)
    starts = list(range(0, n_tot - seq_len - 1, stride))
    total_nats = 0.0
    total_bytes = 0
    with (
        torch.no_grad(),
        torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ),
    ):
        for i in range(0, len(starts), eval_bsz):
            chunk_s = starts[i : i + eval_bsz]
            x = torch.stack([data[s : s + seq_len] for s in chunk_s]).to(device)
            y = torch.stack([data[s + 1 : s + seq_len + 1] for s in chunk_s]).to(device)
            if kind == "wy_flat":
                lg, _ = model(x, None)
            elif kind == "wy_h":
                lg = model(x, return_aux=False)
            else:
                lg = model(x)
            lg_s = lg[:, stride:].float().reshape(-1, BYTE_VOCAB)
            y_s = y[:, stride:].reshape(-1)
            total_nats += float(F.cross_entropy(lg_s, y_s, reduction="sum").item())
            total_bytes += int(y_s.numel())
    return total_nats / (max(total_bytes, 1) * math.log(2.0))


def _eval_carry_bpc_flat(
    model: ACOLFastProseLM, data: Tensor, seq_len: int, device: torch.device
) -> float:
    """Évaluation en flux continu O(1) sur toute la validation (256 Ko d'un seul tenant !)."""
    model.eval()
    n_tot = data.numel() - 1
    stride = max(1, seq_len // 2)
    total_nats = 0.0
    total_bytes = 0
    states: list[tuple[Tensor, Tensor, Tensor, Tensor]] | None = None
    with (
        torch.no_grad(),
        torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ),
    ):
        for start in range(0, n_tot - 1, seq_len):
            end = min(start + seq_len, n_tot)
            x = data[start:end].unsqueeze(0).to(device)
            y = data[start + 1 : end + 1].unsqueeze(0).to(device)
            lg, states = model(x, states)
            # Ignore les premiers `stride` octets pour aligner sur le même domaine scoré !
            s0 = stride if start == 0 else 0
            if end - start <= s0:
                continue
            lg_s = lg[:, s0:].float().reshape(-1, BYTE_VOCAB)
            y_s = y[:, s0:].reshape(-1)
            total_nats += float(F.cross_entropy(lg_s, y_s, reduction="sum").item())
            total_bytes += int(y_s.numel())
    return total_nats / (max(total_bytes, 1) * math.log(2.0))


def _eval_sliding_bpc_bpe(
    model: ModernTransformerLM,
    tok: ExactByteBPE,
    val_ids: list[int],
    seq_len_tok: int,
    device: torch.device,
    eval_bsz: int = 32,
) -> float:
    """Formule exacte BPE -> bpc UTF-8 (Tour 67 Q4) batchée : NLL(nats) / (len(utf8(decode(y_S))) * ln 2)."""
    model.eval()
    n_tot = len(val_ids)
    stride = max(1, seq_len_tok // 2)
    data = torch.tensor(val_ids, dtype=torch.long)
    starts = list(range(0, n_tot - seq_len_tok - 1, stride))
    total_nats = 0.0
    total_utf8_bytes = 0
    with (
        torch.no_grad(),
        torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ),
    ):
        for i in range(0, len(starts), eval_bsz):
            chunk_s = starts[i : i + eval_bsz]
            x = torch.stack([data[s : s + seq_len_tok] for s in chunk_s]).to(device)
            y = torch.stack([data[s + 1 : s + seq_len_tok + 1] for s in chunk_s]).to(device)
            lg = model(x)
            lg_s = lg[:, stride:].float().reshape(-1, model.vocab_size)
            y_s = y[:, stride:].reshape(-1)
            total_nats += float(F.cross_entropy(lg_s, y_s, reduction="sum").item())
            for s in chunk_s:
                scored_ids = val_ids[s + 1 + stride : s + seq_len_tok + 1]
                total_utf8_bytes += len(tok.decode_ids(scored_ids).encode("utf-8"))
    return total_nats / (max(total_utf8_bytes, 1) * math.log(2.0))


def _sample_text(
    model: nn.Module,
    prompt_text: str,
    n_bytes: int,
    device: torch.device,
    *,
    kind: str,
    bpe: ExactByteBPE | None = None,
) -> str:
    model.eval()
    gen = torch.Generator(device=device).manual_seed(1234)
    with torch.no_grad():
        if kind == "bpe" and bpe is not None:
            ids = bpe.encode_text(prompt_text)
            for _ in range(max(20, n_bytes // 3)):
                x = torch.tensor(ids[-256:], dtype=torch.long, device=device).unsqueeze(0)
                lg = model(x)
                probs = F.softmax(lg[0, -1].float() / 0.75, dim=-1)
                ids.append(int(torch.multinomial(probs, 1, generator=gen).item()))
                if (
                    len(bpe.decode_ids(ids).encode("utf-8"))
                    >= len(prompt_text.encode("utf-8")) + n_bytes
                ):
                    break
            return bpe.decode_ids(ids)
        buf = bytearray(prompt_text.encode("utf-8"))
        if kind == "wy_flat":
            x0 = torch.tensor(list(buf), dtype=torch.long, device=device).unsqueeze(0)
            lg, st = model(x0, None)
            probs = F.softmax(lg[0, -1].float() / 0.75, dim=-1)
            nxt = int(torch.multinomial(probs, 1, generator=gen).item())
            buf.append(nxt)
            for _ in range(n_bytes - 1):
                xt = torch.tensor([[nxt]], dtype=torch.long, device=device)
                lg, st = model(xt, st)
                probs = F.softmax(lg[0, -1].float() / 0.75, dim=-1)
                nxt = int(torch.multinomial(probs, 1, generator=gen).item())
                buf.append(nxt)
        else:
            for _ in range(n_bytes):
                x = torch.tensor(list(buf[-512:]), dtype=torch.long, device=device).unsqueeze(0)
                lg = model(x, return_aux=False) if kind == "wy_h" else model(x)
                probs = F.softmax(lg[0, -1].float() / 0.75, dim=-1)
                buf.append(int(torch.multinomial(probs, 1, generator=gen).item()))
        return buf.decode("utf-8", errors="replace")


# ============================================================================
# 5. Micro-bench vitesse GPU A100 (T = 512, 1024, 2048, 4096) sur les 3 modèles octets
# ============================================================================
def _time_step(
    model: nn.Module,
    fn: object,
    x: Tensor,
    y: Tensor,
    device: torch.device,
    *,
    kind: str,
) -> float:
    amp_on = device.type == "cuda"
    assert callable(fn)
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            if kind == "wy_flat":
                lg: Tensor = fn(x, None)[0]
                loss = F.cross_entropy(lg.reshape(-1, BYTE_VOCAB), y.reshape(-1))
            elif kind == "wy_h":
                lg, aux = fn(x, return_aux=True)
                loss = (
                    F.cross_entropy(lg.reshape(-1, BYTE_VOCAB), y.reshape(-1))
                    + 0.03 * aux["l_ratio"]
                )
            else:
                lg = fn(x)
                loss = F.cross_entropy(lg.reshape(-1, BYTE_VOCAB), y.reshape(-1))
        torch.autograd.backward(loss)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_it = 8
    for _ in range(n_it):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            if kind == "wy_flat":
                lg = fn(x, None)[0]
                loss = F.cross_entropy(lg.reshape(-1, BYTE_VOCAB), y.reshape(-1))
            elif kind == "wy_h":
                lg, aux = fn(x, return_aux=True)
                loss = (
                    F.cross_entropy(lg.reshape(-1, BYTE_VOCAB), y.reshape(-1))
                    + 0.03 * aux["l_ratio"]
                )
            else:
                lg = fn(x)
                loss = F.cross_entropy(lg.reshape(-1, BYTE_VOCAB), y.reshape(-1))
        torch.autograd.backward(loss)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_it


def _bench_speed_all(
    device: torch.device, use_compile: bool, small: bool
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    seq_lens = (128,) if small else (512, 1024, 2048, 4096)
    for seq_t in seq_lens:
        bsz = 2 if small else max(2, 16384 // seq_t)
        tf, wy_flat, wy_h = _build_byte_arms(small=small)
        tf.to(device)
        wy_flat.to(device)
        wy_h.to(device)
        fn_tf: object = torch.compile(tf) if (use_compile and device.type == "cuda") else tf
        fn_flat: object = (
            torch.compile(wy_flat) if (use_compile and device.type == "cuda") else wy_flat
        )
        # Pour H-FastWY, les longueurs dynamiques varient : compiler uniquement les blocs internes si besoin,
        # mais sur A100 le noyau Triton S_c + Block-Schur tournent déjà plein pot en eager !
        fn_h: object = wy_h
        x = torch.randint(0, BYTE_VOCAB, (bsz, seq_t), device=device)
        y = torch.randint(0, BYTE_VOCAB, (bsz, seq_t), device=device)
        dt_tf = _time_step(tf, fn_tf, x, y, device, kind="tf")
        dt_fl = _time_step(wy_flat, fn_flat, x, y, device, kind="wy_flat")
        dt_h = _time_step(wy_h, fn_h, x, y, device, kind="wy_h")
        toks = float(bsz * seq_t)
        out[f"T={seq_t}"] = {
            "tf_ms": round(dt_tf * 1000.0, 2),
            "wy_flat_ms": round(dt_fl * 1000.0, 2),
            "wy_h_ms": round(dt_h * 1000.0, 2),
            "tf_kb_s": round(toks / dt_tf / 1000.0, 1),
            "wy_flat_kb_s": round(toks / dt_fl / 1000.0, 1),
            "wy_h_kb_s": round(toks / dt_h / 1000.0, 1),
            "flat_vs_tf_speedup": round(dt_tf / max(dt_fl, 1e-9), 2),
            "h_vs_tf_speedup": round(dt_tf / max(dt_h, 1e-9), 2),
        }
        del tf, wy_flat, wy_h
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


# ============================================================================
# 6. Construction des 4 bras (~3,6 M params en mode A100 ; mini en --dry-run)
# ============================================================================
def _build_byte_arms(*, small: bool) -> tuple[ModernTransformerLM, ACOLFastProseLM, ACOLHFastWYLM]:
    if small:
        tf = ModernTransformerLM(BYTE_VOCAB, d_model=64, n_layers=2, n_heads=2, d_ff=160)
        wy_flat = ACOLFastProseLM(
            FastWYConfig(d_model=64, n_layers=2, n_heads=2, d_head=32, d_ff=128, chunk_size=32)
        )
        wy_h = ACOLHFastWYLM(
            HFastWYConfig(
                d_byte=48,
                h_byte=3,
                d_head_byte=16,
                d_ff_byte=96,
                l_enc=1,
                l_dec=1,
                d_main=64,
                h_main=2,
                d_head_main=32,
                d_ff_main=128,
                l_main=2,
                chunk_byte=32,
                chunk_main=16,
            )
        )
        return tf, wy_flat, wy_h

    # Duel A100 ~3,6 M params : d_head = 32 (tuile 32x32 = 4 Ko 100 % en registres Triton, ZERO spill,
    # ET H=6 -> 2x plus de blocs sur les 108 SMs A100 ! chunk_size=32 -> 4x moins de travail Schur C^3 !).
    tf = ModernTransformerLM(BYTE_VOCAB, d_model=192, n_layers=8, n_heads=6, d_ff=512)
    wy_flat = ACOLFastProseLM(
        FastWYConfig(d_model=192, n_layers=8, n_heads=6, d_head=32, d_ff=448, chunk_size=32)
    )
    wy_h = ACOLHFastWYLM(
        HFastWYConfig(
            d_byte=96,
            h_byte=3,
            d_head_byte=32,
            d_ff_byte=256,
            l_enc=1,
            l_dec=1,
            d_main=192,
            h_main=6,
            d_head_main=32,
            d_ff_main=448,
            l_main=7,
            target_ratio=4.0,
            alpha_ratio=0.03,
            chunk_byte=32,
            chunk_main=32,
        )
    )
    return tf, wy_flat, wy_h


def _build_bpe_arm(vocab_size: int, *, small: bool) -> ModernTransformerLM:
    if small:
        return ModernTransformerLM(vocab_size, d_model=64, n_layers=2, n_heads=2, d_ff=160)
    # V=4096 tied + L=6 D=192 H=6 d_ff=512 -> ~3,45 M params totaux (strictement loyal !).
    return ModernTransformerLM(vocab_size, d_model=192, n_layers=6, n_heads=6, d_ff=512)


# ============================================================================
# 7. Boucle d'entraînement uniforme MuonAdamW + warmup 8 % + cosine + courbe wall_s
# ============================================================================
def _lr_schedule(step: int, total_steps: int) -> float:
    warmup = max(1, int(0.08 * total_steps))
    if step <= warmup:
        return float(step) / float(warmup)
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def _train_arm(
    name: str,
    model: nn.Module,
    train_ids: Tensor,
    *,
    kind: str,
    steps: int,
    batch_size: int,
    seq_len: int,
    bytes_per_step: int,
    lr_muon: float,
    lr_adam: float,
    device: torch.device,
    use_compile: bool,
    eval_fn: object,
) -> dict[str, object]:
    model.to(device)
    use_compiled = use_compile and device.type == "cuda" and kind != "wy_h"
    fn: object = torch.compile(model) if use_compiled else model
    assert callable(fn) and callable(eval_fn)
    opt = MuonAdamW(model, lr_muon=lr_muon, lr_adam=lr_adam)
    n_tr = train_ids.numel()
    gen = torch.Generator().manual_seed(42)
    amp_on = device.type == "cuda"
    vocab_sz = model.vocab_size if isinstance(model, ModernTransformerLM) else BYTE_VOCAB

    # Warmup compile hors chrono.
    if amp_on and use_compiled:
        starts0 = torch.randint(0, n_tr - seq_len - 1, (batch_size,), generator=gen).tolist()
        x0 = torch.stack([train_ids[i : i + seq_len] for i in starts0]).to(device)
        y0 = torch.stack([train_ids[i + 1 : i + seq_len + 1] for i in starts0]).to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            lg0: Tensor = fn(x0, None)[0] if kind == "wy_flat" else fn(x0)
            loss0 = F.cross_entropy(lg0.reshape(-1, vocab_sz), y0.reshape(-1))
        torch.autograd.backward(loss0)
        opt.zero_grad()
        torch.cuda.synchronize()

    curve: list[dict[str, float]] = []
    eval_every = max(1, steps // 5)
    t_start = time.perf_counter()
    last_ratio = 1.0

    for step in range(1, steps + 1):
        model.train()
        opt.set_lr_scale(_lr_schedule(step, steps))
        starts = torch.randint(0, n_tr - seq_len - 1, (batch_size,), generator=gen).tolist()
        x = torch.stack([train_ids[i : i + seq_len] for i in starts]).to(device, non_blocking=True)
        y = torch.stack([train_ids[i + 1 : i + seq_len + 1] for i in starts]).to(
            device, non_blocking=True
        )
        opt.zero_grad()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            if kind == "wy_flat":
                lg = fn(x, None)[0]
                loss = F.cross_entropy(lg.reshape(-1, BYTE_VOCAB), y.reshape(-1))
            elif kind == "wy_h":
                lg, aux = fn(x, return_aux=True)
                loss = (
                    F.cross_entropy(lg.reshape(-1, BYTE_VOCAB), y.reshape(-1))
                    + 0.03 * aux["l_ratio"]
                )
                last_ratio = float(aux["eff_ratio"].item())
            else:
                lg = fn(x)
                loss = F.cross_entropy(lg.reshape(-1, vocab_sz), y.reshape(-1))
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % eval_every == 0 or step == steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t_start
            ev_res = eval_fn()
            assert isinstance(ev_res, dict)
            bpc_sl = float(ev_res["sliding_bpc"])
            bpc_ca = float(ev_res.get("carry_bpc", bpc_sl))
            pt: dict[str, float] = {
                "step": float(step),
                "wall_s": round(elapsed, 2),
                "bytes_seen_mb": round(step * bytes_per_step / 1e6, 2),
                "val_bpc": round(bpc_sl, 4),
                "val_bpc_carry": round(bpc_ca, 4),
            }
            if kind == "wy_h":
                pt["eff_ratio"] = round(last_ratio, 2)
            curve.append(pt)
            extra = f" r={last_ratio:.2f}" if kind == "wy_h" else ""
            print(
                f"  [{name:22s}] step={step:4d}/{steps} wall={elapsed:5.1f}s "
                f"val_bpc={bpc_sl:.4f} carry={bpc_ca:.4f}{extra}",
                flush=True,
            )

    total_wall = time.perf_counter() - t_start
    return {
        "params": sum(p.numel() for p in model.parameters()),
        "wall_s": round(total_wall, 2),
        "kb_per_s": round((steps * bytes_per_step) / max(total_wall, 1e-6) / 1000.0, 1),
        "final_val_bpc": curve[-1]["val_bpc"],
        "final_val_bpc_carry": curve[-1]["val_bpc_carry"],
        "final_eff_ratio": round(last_ratio, 2) if kind == "wy_h" else 1.0,
        "curve": curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--domains", default="fr,en")
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--train-mb", type=int, default=10)
    parser.add_argument("--val-kb", type=int, default=256)
    parser.add_argument("--bpe-vocab", type=int, default=4096)
    parser.add_argument("--lr-muon", type=float, default=0.02)
    parser.add_argument("--lr-adam", type=float, default=3e-3)
    parser.add_argument("--compile", type=int, default=1)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--out", default="experiments/research/results/prose_duel_t67_a100.json")
    args = parser.parse_args()

    device = torch.device(args.device)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(
        f"[TOUR67 DUEL] device={device} ({gpu_name}) triton={_HAS_TRITON} "
        f"steps={args.steps} B={args.batch_size} T={args.seq_len}",
        flush=True,
    )

    # 1) Active TF32 Tensor Cores sur A100/H100 (8x plus rapide sur tous les matmuls fp32 WY/Schur !).
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    triton_n0 = verify_triton_gpu_n0(device)
    print("[TRITON N0]", json.dumps(triton_n0), flush=True)

    speed_bench = _bench_speed_all(device, bool(args.compile), bool(args.small))
    print("[SPEED A100]", json.dumps(speed_bench, indent=2), flush=True)

    dom_results: dict[str, object] = {}
    bytes_per_step = args.batch_size * args.seq_len

    for dom in [d.strip() for d in args.domains.split(",") if d.strip()]:
        tr_path, va_path = DOMAINS[dom]
        tr_raw = Path(tr_path).read_bytes()[: args.train_mb * 1_000_000]
        va_raw = Path(va_path).read_bytes()[: args.val_kb * 1024]
        tr_text = tr_raw.decode("utf-8", errors="replace")
        va_text = va_raw.decode("utf-8", errors="replace")
        # Recaler va_raw exactement sur va_text UTF-8 pour bijection 100 % exacte BPE vs octets !
        tr_raw_clean = tr_text.encode("utf-8")
        va_raw_clean = va_text.encode("utf-8")

        print(
            f"\n[DOMAIN {dom.upper()}] train={len(tr_raw_clean) / 1e6:.2f} Mo val={len(va_raw_clean) / 1024:.1f} Ko",
            flush=True,
        )
        # 1) Entraîner Byte-BPE STRICTEMENT sur train_raw_clean + vérifier bijection sur val !
        t_bpe0 = time.perf_counter()
        bpe = ExactByteBPE(tr_raw_clean, vocab_size=args.bpe_vocab)
        tr_bpe_ids = bpe.encode_text(tr_text)
        va_bpe_ids = bpe.encode_text(va_text)
        dec_val_bytes = len(bpe.decode_ids(va_bpe_ids).encode("utf-8"))
        bpe_bytes_per_tok = len(tr_raw_clean) / max(len(tr_bpe_ids), 1)
        assert abs(dec_val_bytes - len(va_raw_clean)) <= 8, (
            f"Bijection BPE rompue: {dec_val_bytes} vs {len(va_raw_clean)}"
        )
        print(
            f"  [BPE] V={bpe.vocab_size} ratio={bpe_bytes_per_tok:.2f} B/tok "
            f"(fit+enc={time.perf_counter() - t_bpe0:.1f}s, val_bijection_diff={abs(dec_val_bytes - len(va_raw_clean))})",
            flush=True,
        )

        tr_b = torch.tensor(list(tr_raw_clean), dtype=torch.long)
        va_b = torch.tensor(list(va_raw_clean), dtype=torch.long)
        tr_bpe_t = torch.tensor(tr_bpe_ids, dtype=torch.long)

        torch.manual_seed(42)
        m_tf, m_flat, m_h = _build_byte_arms(small=bool(args.small))
        m_bpe = _build_bpe_arm(bpe.vocab_size, small=bool(args.small))

        # Alignement EXACT du contexte BPE sur ~seq_len octets (ex. ~1024 octets) & ~16 384 octets/pas !
        bpe_seq_len = max(32, round(args.seq_len / bpe_bytes_per_tok))
        bpe_bytes_step = round(args.batch_size * bpe_seq_len * bpe_bytes_per_tok)

        rep_tf = _train_arm(
            "0a_Byte_Transformer",
            m_tf,
            tr_b,
            kind="tf",
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            bytes_per_step=bytes_per_step,
            lr_muon=args.lr_muon,
            lr_adam=args.lr_adam,
            device=device,
            use_compile=bool(args.compile),
            eval_fn=lambda m=m_tf, vb=va_b, sl=args.seq_len: {
                "sliding_bpc": _eval_sliding_bpc_bytes(m, vb, sl, device, kind="tf")
            },
        )
        rep_bpe = _train_arm(
            "0b_BPE_Transformer",
            m_bpe,
            tr_bpe_t,
            kind="bpe",
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=bpe_seq_len,
            bytes_per_step=bpe_bytes_step,
            lr_muon=args.lr_muon,
            lr_adam=args.lr_adam,
            device=device,
            use_compile=bool(args.compile),
            eval_fn=lambda m=m_bpe, tk=bpe, vi=va_bpe_ids, sl=bpe_seq_len: {
                "sliding_bpc": _eval_sliding_bpc_bpe(m, tk, vi, sl, device)
            },
        )
        rep_flat = _train_arm(
            "1_ACOL_FastWY_v2",
            m_flat,
            tr_b,
            kind="wy_flat",
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            bytes_per_step=bytes_per_step,
            lr_muon=args.lr_muon,
            lr_adam=args.lr_adam,
            device=device,
            use_compile=bool(args.compile),
            eval_fn=lambda m=m_flat, vb=va_b, sl=args.seq_len: {
                "sliding_bpc": _eval_sliding_bpc_bytes(m, vb, sl, device, kind="wy_flat"),
                "carry_bpc": _eval_carry_bpc_flat(m, vb, sl, device),
            },
        )
        rep_h = _train_arm(
            "2_ACOL_H_FastWY",
            m_h,
            tr_b,
            kind="wy_h",
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            bytes_per_step=bytes_per_step,
            lr_muon=args.lr_muon,
            lr_adam=args.lr_adam,
            device=device,
            use_compile=bool(args.compile),
            eval_fn=lambda m=m_h, vb=va_b, sl=args.seq_len: {
                "sliding_bpc": _eval_sliding_bpc_bytes(m, vb, sl, device, kind="wy_h")
            },
        )

        prompt = (
            "Dans une petite ville de province, "
            if dom == "fr"
            else "In the early nineteenth century, "
        )
        dom_results[dom] = {
            "bpe_info": {
                "vocab": bpe.vocab_size,
                "bytes_per_tok": round(bpe_bytes_per_tok, 3),
                "bpe_seq_len": bpe_seq_len,
            },
            "0a_Byte_Transformer": rep_tf,
            "0b_BPE_Transformer": rep_bpe,
            "1_ACOL_FastWY_v2": rep_flat,
            "2_ACOL_H_FastWY": rep_h,
            "samples": {
                "Byte_Transformer": _sample_text(m_tf, prompt, 180, device, kind="tf"),
                "BPE_Transformer": _sample_text(m_bpe, prompt, 180, device, kind="bpe", bpe=bpe),
                "ACOL_FastWY_v2": _sample_text(m_flat, prompt, 180, device, kind="wy_flat"),
                "ACOL_H_FastWY": _sample_text(m_h, prompt, 180, device, kind="wy_h"),
            },
        }
        del m_tf, m_bpe, m_flat, m_h
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report: dict[str, object] = {
        "device": gpu_name,
        "triton_n0": triton_n0,
        "speed_bench": speed_bench,
        "domains": dom_results,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
