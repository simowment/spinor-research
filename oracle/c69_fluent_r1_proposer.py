"""C69 — Étape 1 de `ROADMAP.md` §5 : Proposeur récurrent fluide minimal `R1` + boucle fermée `C68b`.

Lève la borne `R1` prouvée par `C67b` (`12/20`, `30 %` au pluriel en 0-BP pur) tout en respectant
`D1` (`≤ 10 M` mots), `D2` (`~8-10 min` sur 1 GPU Colab T4 + inférence CPU `6 Ko` d'état), `D3`
(zéro règle linguistique, `BoundaryRespectingTrie` `b*=32`), `D5` (`Kraft = 1` exact par masque
canonique `A(v_{t-1})`), et `R1` (1 seul petit noyau récurrent `CanonicalGRU` `d=512, L=3`,
`14,1 M` params, état constant `O(1)` = `6 Ko`).

Modes d'exécution :
1. `--build-corpus` (local) : assemble `data/derived/c69_multiregister_corpus.txt` (`~50 Mo`, `< 10 M` mots).
2. `--train-gpu` (Colab T4 ou GPU/CPU) : construit `BoundaryRespectingTrie (|V|=16 384)`, entraîne
   `CanonicalGRU (d=512, L=3)` lié en poids sur 2 époques (AMP fp16, logits/masque en fp32 pour
   stabilité exacte), évalue `G1` (Étape A + `B5`), `G2` (`test_20k` + `Kraft = 1` sur `1 000` pas)
   et `G4` (`D3`), puis sauvegarde `oracle/checkpoints/c69_gru_d512.pt` + `c69_trie.json`.
3. `--eval-voie2` (local CPU avec le checkpoint téléchargé) : branche `C69` dans la boucle fermée
   Voie 2 (`C68b` §3) sur `10` scénarios réels OS+CSV inédits (graines `600..609`), mesure `G3` et
   écrit le rapport complet dans `experiments/research/results/c69_fluent_r1_proposer.json`.

Usage :
    uv run --project oracle python -u oracle/c69_fluent_r1_proposer.py --build-corpus
    python3 -u oracle/c69_fluent_r1_proposer.py --train-gpu --epochs 2 --batch-size 64 --seq-len 256
    uv run --project oracle python -u oracle/c69_fluent_r1_proposer.py --eval-voie2
"""

from __future__ import annotations

import argparse
import ast
import base64
import gzip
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
from oracle.c67_e0_suspended_context import _context_at, build_extended_agreement_bench
from oracle.c67b_e0_clean_units_suspended import (
    BoundaryRespectingTrie,
    verify_d3_byte_bijection,
)

CKPT_DIR = ROOT / "oracle" / "checkpoints"
CKPT_PT = CKPT_DIR / "c69_gru_d512.pt"
CKPT_TRIE = CKPT_DIR / "c69_trie.json"
CORPUS_PATH = ROOT / "data" / "derived" / "c69_multiregister_corpus.txt"
OUT_PATH = ROOT / "experiments" / "research" / "results" / "c69_fluent_r1_proposer.json"

VOCAB_SIZE = 16_384
D_MODEL = 512
N_LAYERS = 3


# =============================================================================
# 1. Corpus multi-registres D1 (~50 Mo <= 10 M mots) depuis nos données locales
# =============================================================================


def _extract_oasst_messages(gz_path: Path, max_bytes: int) -> bytes:
    """Extrait les dialogues réels FR et EN des arbres OASST (`oasst1`/`oasst2`)."""
    if not gz_path.exists():
        return b""
    chunks: list[str] = []
    tot = 0

    def walk(node: dict[str, object]) -> None:
        nonlocal tot
        if tot >= max_bytes:
            return
        lang = str(node.get("lang", ""))
        txt = str(node.get("text", "")).strip()
        if lang in ("fr", "en") and txt and not node.get("deleted", False):
            line = txt + "\n"
            chunks.append(line)
            tot += len(line.encode("utf-8"))
        replies = node.get("replies", [])
        if isinstance(replies, list):
            for r in replies:
                if isinstance(r, dict):
                    walk(r)

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if tot >= max_bytes:
                break
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            prompt = obj.get("prompt")
            if isinstance(prompt, dict):
                walk(prompt)
    return "".join(chunks).encode("utf-8")[:max_bytes]


def build_multiregister_corpus(force: bool = False) -> bytes:
    """Assemble `data/derived/c69_multiregister_corpus.txt` (~50 Mo, strict D1 <= 10 M mots)."""
    if CORPUS_PATH.exists() and not force:
        return CORPUS_PATH.read_bytes()

    parts: list[bytes] = []
    # 1. 28 Mo de français propre (train.txt, strictement disjoint de valid/test)
    if TRAIN_PATH.exists():
        parts.append(TRAIN_PATH.read_bytes()[:28_000_000])

    # 2. 10 Mo de dialogues réels FR + EN (OASST2 + OASST1)
    parts.append(
        _extract_oasst_messages(
            ROOT / "data" / "corpora" / "instructions" / "oasst2.jsonl.gz", 6_000_000
        )
    )
    parts.append(
        _extract_oasst_messages(
            ROOT / "data" / "corpora" / "instructions" / "oasst1.jsonl.gz", 4_000_000
        )
    )

    # 3. 4 Mo de français informel / SMS réel (88milsms)
    sms_path = ROOT / "data" / "corpora" / "paired" / "88milsms" / "sms_88522.tsv"
    if sms_path.exists():
        sms_lines: list[str] = []
        tot_s = 0
        with sms_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                cols = line.rstrip("\n").split("\t", 1)
                if len(cols) == 2 and cols[1].strip():
                    txt = cols[1].strip() + "\n"
                    sms_lines.append(txt)
                    tot_s += len(txt.encode("utf-8"))
                    if tot_s >= 4_000_000:
                        break
        parts.append("".join(sms_lines).encode("utf-8"))

    # 4. 4 Mo de phrases réelles FR + EN (Tatoeba)
    tat_fr = ROOT / "data" / "corpora" / "paired" / "tatoeba_fr_en" / "Tatoeba.en-fr.fr"
    tat_en = ROOT / "data" / "corpora" / "paired" / "tatoeba_fr_en" / "Tatoeba.en-fr.en"
    if tat_fr.exists():
        parts.append(tat_fr.read_bytes()[:2_000_000])
    if tat_en.exists():
        parts.append(tat_en.read_bytes()[:2_000_000])

    # 5. 3 Mo de français soutenu réel (Europarl FR)
    euro_dir = ROOT / "data" / "corpora" / "paired" / "europarl_fr_en"
    if euro_dir.exists():
        for cand in sorted(euro_dir.glob("*.fr")):
            parts.append(cand.read_bytes()[:3_000_000])
            break

    # 6. 1 Mo de code Python réel (MBPP train split uniquement : 800 premiers)
    mbpp_path = ROOT / "data" / "benchmarks" / "mbpp.jsonl"
    if mbpp_path.exists():
        py_chunks: list[str] = []
        with mbpp_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if idx >= 800:
                    break
                obj = json.loads(line)
                py_chunks.append(
                    f"# {obj.get('text', '').strip()}\n{obj.get('code', '').strip()}\n\n"
                )
        parts.append("".join(py_chunks).encode("utf-8")[:1_000_000])

    corpus = b"\n".join(p for p in parts if p)
    CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CORPUS_PATH.write_bytes(corpus)
    return corpus


# =============================================================================
# 2. Sérialisation exacte de `BoundaryRespectingTrie`
# =============================================================================


def save_boundary_trie_json(trie: BoundaryRespectingTrie, path: Path) -> None:
    """Sauvegarde `BoundaryRespectingTrie` en JSON exact (bijection UTF-8 sans perte)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "target_vocab_size": trie.target_vocab_size,
        "boundary_byte": trie.boundary_byte,
        "tokens_b64": [base64.b64encode(b).decode("ascii") for b in trie.id2bytes],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def load_boundary_trie_json(path: Path) -> BoundaryRespectingTrie:
    """Reconstruit exactement `BoundaryRespectingTrie` depuis JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    trie = BoundaryRespectingTrie(target_vocab_size=int(data["target_vocab_size"]))
    trie.boundary_byte = int(data["boundary_byte"])
    tokens = [base64.b64decode(s) for s in data["tokens_b64"]]
    trie.id2bytes = tokens
    trie.bytes2id = {b: i for i, b in enumerate(tokens) if i > 0}
    trie.first_byte = [-1] + [b[0] for b in tokens[1:]]
    trie.children = [{} for _ in range(len(tokens))]
    for vid in range(1, len(tokens)):
        b = tokens[vid]
        if len(b) == 1:
            trie.children[0][b[0]] = vid
        else:
            pid = trie.bytes2id[b[:-1]]
            trie.children[pid][b[-1]] = vid
    trie.forbidden_first_bytes = [frozenset(ch.keys()) for ch in trie.children]
    trie.forbidden_first_bytes[0] = frozenset()
    return trie


# =============================================================================
# 3. Noyau récurrent minimal R1 (`CanonicalGRU`, état O(1) 6 Ko, Kraft = 1 exact)
# =============================================================================


class CanonicalGRU(nn.Module):
    """GRU compact lié en poids (`d=512, L=3`, état `O(1)` `6 Ko`) à masque canonique `Kraft=1`."""

    def __init__(
        self,
        v_size: int,
        fb_of_tok: list[int],
        forbidden_first_bytes: list[frozenset[int]],
        d_model: int = D_MODEL,
        n_layers: int = N_LAYERS,
    ) -> None:
        super().__init__()
        self.v_size = v_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.emb = nn.Embedding(v_size, d_model)
        # Initialisation N(0, 0.02) indispensable avec poids liés + LayerNorm (évite std=√d≈22.6)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        self.gru = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True)
        self.ln = nn.LayerNorm(d_model)
        self.out_bias = nn.Parameter(torch.zeros(v_size))

        fb_t = torch.tensor([max(0, b) for b in fb_of_tok], dtype=torch.long)
        forb_b = torch.zeros((v_size, 256), dtype=torch.bool)
        for v_prev, fset in enumerate(forbidden_first_bytes):
            for b in fset:
                forb_b[v_prev, b] = True
        self.register_buffer("fb_of_tok", fb_t, persistent=False)
        self.register_buffer("forb_byte_table", forb_b, persistent=False)

    def _apply_canonical_mask_fp32(
        self, logits: torch.Tensor, prev_ids: torch.Tensor
    ) -> torch.Tensor:
        """Applique en fp32 le masque canonique exact `A(v_{t-1})` (`Kraft = 1`, 0 overflow fp16)."""
        logits_f32 = logits.float()
        forb_b = self.forb_byte_table[prev_ids]  # (..., 256)
        is_forb = forb_b[..., self.fb_of_tok]  # (..., V)
        is_forb[..., EOS_ID] = False
        return logits_f32.masked_fill(is_forb, -1e9)

    def forward(
        self,
        x_ids: torch.Tensor,
        h_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retourne `(logits_fp32_masqués [B, T, V], h_out [L, B, D])`."""
        e = self.emb(x_ids)
        h_seq, h_out = self.gru(e, h_in)
        logits = F.linear(self.ln(h_seq), self.emb.weight, self.out_bias)
        logits = self._apply_canonical_mask_fp32(logits, x_ids)
        return logits, h_out

    @torch.no_grad()
    def step_probs(self, tok_id: int, h_in: torch.Tensor | None) -> tuple[np.ndarray, torch.Tensor]:
        """Un seul pas incrémental `O(1)` (`6 Ko` d'état) -> `(probs_fp64 [V], h_out)`."""
        dev = self.emb.weight.device
        x = torch.tensor([[tok_id]], dtype=torch.long, device=dev)
        logits, h_out = self.forward(x, h_in)
        probs = F.softmax(logits[0, 0].double(), dim=-1).cpu().numpy()
        return probs, h_out

    @torch.no_grad()
    def next_probs_from_ids(self, prefix_ids: list[int]) -> np.ndarray:
        """Retourne la loi canonique exacte `P_GRU(· | prefix_ids)` (`sum == 1.0`, `Kraft = 1`)."""
        dev = self.emb.weight.device
        seq = [EOS_ID, *prefix_ids[-127:]]
        x = torch.tensor([seq], dtype=torch.long, device=dev)
        logits, _ = self.forward(x)
        probs = F.softmax(logits[0, -1].double(), dim=-1).cpu().numpy()
        return probs


def train_canonical_gru(
    model: CanonicalGRU,
    train_ids: list[int],
    n_epochs: int = 2,
    batch_size: int = 64,
    seq_len: int = 256,
    lr_max: float = 2.5e-3,
    seed: int = 42,
) -> dict[str, float]:
    """Entraîne `CanonicalGRU` sur GPU (AMP fp16) ou CPU par blocs mélangés sur `n_epochs`."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(12)
    model.to(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    arr = np.asarray(train_ids, dtype=np.int64)
    stride = seq_len
    n_blocks = (len(arr) - 1) // stride
    steps_per_epoch = max(1, n_blocks // batch_size)
    total_steps = n_epochs * steps_per_epoch

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=0.01)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.time()
    losses: list[float] = []
    global_step = 0
    model.train()
    print(
        f"[C69 Train] device={device} | blocks={n_blocks:,} | steps/ep={steps_per_epoch:,} "
        f"| total_steps={total_steps:,} | params={sum(p.numel() for p in model.parameters()):,}",
        flush=True,
    )

    for ep in range(1, n_epochs + 1):
        order = rng.permutation(n_blocks)
        for bi in range(steps_per_epoch):
            global_step += 1
            warmup = min(80, max(10, total_steps // 15))
            if global_step <= warmup:
                lr = lr_max * (global_step / warmup)
            else:
                prog = (global_step - warmup) / max(1, total_steps - warmup)
                lr = lr_max * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            b_idx = order[bi * batch_size : (bi + 1) * batch_size]
            batch_np = np.stack(
                [arr[idx * stride : idx * stride + seq_len + 1] for idx in b_idx], axis=0
            )
            x = torch.from_numpy(batch_np[:, :-1]).to(device, non_blocking=True)
            y = torch.from_numpy(batch_np[:, 1:]).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits, _ = model(x)
                loss = F.cross_entropy(logits.reshape(-1, model.v_size), y.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            lv = float(loss.item())
            losses.append(lv)
            if global_step == 1 or global_step % 150 == 0 or global_step == total_steps:
                el = time.time() - t0
                tok_s = (global_step * batch_size * seq_len) / max(1e-3, el)
                print(
                    f"[C69 Train] ep {ep}/{n_epochs} step {global_step:4d}/{total_steps} "
                    f"| loss={lv:.4f} | lr={lr:.5f} | {tok_s:,.0f} tok/s | {el:.1f}s",
                    flush=True,
                )

    model.eval()
    return {
        "device": 1.0 if device.type == "cuda" else 0.0,
        "train_sec": round(time.time() - t0, 1),
        "tokens_seen": float(total_steps * batch_size * seq_len),
        "loss_start": round(losses[0], 4),
        "loss_end": round(float(np.mean(losses[-30:])), 4),
        "n_params": float(sum(p.numel() for p in model.parameters())),
    }


# =============================================================================
# 4. Mélange convexe exact `P_C69 = π * P_GRU + (1 - π) * P_KN5` (Kraft = 1)
# =============================================================================


class FluentR1Proposer:
    """Proposeur hybride exact `P_C69 = π * P_GRU + (1 - π) * P_KN5` (`Kraft = 1` exact)."""

    def __init__(
        self,
        trie: BoundaryRespectingTrie,
        gru: CanonicalGRU,
        kn5: CompactKN5,
        pi_gru: float = 0.80,
    ) -> None:
        self.trie = trie
        self.gru = gru
        self.kn5 = kn5
        self.pi_gru = pi_gru
        self._p_cont_arr = np.asarray(kn5.p_cont, dtype=np.float64)
        self._fb_arr = np.asarray(trie.first_byte, dtype=np.int64)
        self._forb_mask_cache: dict[frozenset[int], np.ndarray] = {}

    def seq_bits_breakdown(self, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Retourne `(p_gru[t], p_kn5[t])` exacts pour `t = 0..len(ids)-1`."""
        n = len(ids)
        dev = self.gru.emb.weight.device
        p_gru = np.empty(n, dtype=np.float64)
        chunk = 512
        with torch.no_grad():
            h: torch.Tensor | None = None
            prev = EOS_ID
            for s in range(0, n, chunk):
                e = min(n, s + chunk)
                sub = ids[s:e]
                x = torch.tensor([[prev, *sub[:-1]]], dtype=torch.long, device=dev)
                logits, h = self.gru(x, h)
                probs = F.softmax(logits[0].double(), dim=-1)
                idx_y = torch.tensor(sub, dtype=torch.long, device=dev)
                p_gru[s:e] = probs[torch.arange(len(sub), device=dev), idx_y].cpu().numpy()
                prev = sub[-1]

        p_kn5 = np.empty(n, dtype=np.float64)
        for t in range(n):
            h4, h3, h2, h1 = _context_at(ids, t - 1)
            p_kn5[t] = self.kn5.prob_canonical(ids[t], h4, h3, h2, h1)
        return p_gru, p_kn5

    def calibrate_pi(self, val_ids: list[int]) -> float:
        """Calibre le seul scalaire `π ∈ [0, 1]` sur `valid.txt` disjoint."""
        p_g, p_k = self.seq_bits_breakdown(val_ids)
        best_pi = 0.80
        best_bits = float("inf")
        for pi in np.linspace(0.0, 1.0, 21):
            p_m = pi * p_g + (1.0 - pi) * p_k
            bits = float(-np.sum(np.log2(np.maximum(1e-15, p_m))))
            if bits < best_bits:
                best_bits = bits
                best_pi = float(pi)
        self.pi_gru = best_pi
        return best_pi

    def _kn5_probs_vec(self, prefix_ids: list[int]) -> np.ndarray:
        """Vecteur exact `P_KN5(· | prefix_ids)` vectorisé (`Kraft = 1`, `O(1)` avec cache masque)."""
        h4, h3, h2, h1 = _context_at(prefix_ids, len(prefix_ids) - 1)
        forb = self.trie.forbidden_first_bytes[h1]
        fb = self.trie.first_byte
        sp_kn, _lam, _ = self.kn5.sparse_and_lambda(h4, h3, h2, h1)
        forb_mass = sum(self.kn5.z_cont_by_byte[b] for b in forb)
        z_all = max(1e-12, 1.0 - forb_mass)
        s_sp = sum(w for u, w in sp_kn.items() if u == EOS_ID or fb[u] not in forb)
        lam_eff = max(1e-12, 1.0 - s_sp)

        p_k = self._p_cont_arr * (lam_eff / z_all)
        if forb:
            mask = self._forb_mask_cache.get(forb)
            if mask is None:
                mask = np.isin(self._fb_arr, list(forb))
                mask[EOS_ID] = False
                self._forb_mask_cache[forb] = mask
            p_k[mask] = 0.0
        for u, w in sp_kn.items():
            if u == EOS_ID or fb[u] not in forb:
                p_k[u] += w
        return p_k

    def next_probs(self, prefix_ids: list[int]) -> np.ndarray:
        """Retourne le vecteur complet `P_C69(· | prefix_ids)` (`sum == 1.0`, `Kraft = 1`)."""
        p_g = self.gru.next_probs_from_ids(prefix_ids)
        p_k = self._kn5_probs_vec(prefix_ids)
        return self.pi_gru * p_g + (1.0 - self.pi_gru) * p_k

    def next_probs_incremental(
        self, prefix_ids: list[int], h_in: torch.Tensor | None
    ) -> tuple[np.ndarray, torch.Tensor]:
        """Pas incrémental `O(1)` (`6 Ko` d'état) retournant `(P_C69, h_out)`."""
        last_tok = prefix_ids[-1] if prefix_ids else EOS_ID
        p_g, h_out = self.gru.step_probs(last_tok, h_in)
        p_k = self._kn5_probs_vec(prefix_ids)
        return self.pi_gru * p_g + (1.0 - self.pi_gru) * p_k, h_out

    def score_agreement_pairs(
        self,
        pairs: list[tuple[str, str, str, str, str]],
        use_stripped: bool,
        use_gru_only: bool = False,
    ) -> tuple[dict[str, float], int]:
        """Évalue Étape A (`use_stripped=True`) ou `B5` complet (`use_stripped=False`)."""
        ok_all = ok_sg = ok_pl = n_sg = n_pl = 0
        deltas: list[float] = []
        merges = 0
        pi = 1.0 if use_gru_only else self.pi_gru
        for full_p, strip_p, gv, bv, tag in pairs:
            base_p = (strip_p if use_stripped else full_p).rstrip(" ")
            p_ids = self.trie.encode(base_p.encode("utf-8"))
            g_ids = self.trie.encode((base_p + " " + gv + " le lieu.").encode("utf-8"))
            b_ids = self.trie.encode((base_p + " " + bv + " le lieu.").encode("utf-8"))
            p_len = len(p_ids)
            if g_ids[:p_len] != p_ids or b_ids[:p_len] != p_ids:
                merges += 1

            def _bits(seq: list[int], start: int = p_len) -> float:
                pg, pk = self.seq_bits_breakdown(seq)
                pm = pi * pg[start:] + (1.0 - pi) * pk[start:]
                return float(-np.sum(np.log2(np.maximum(1e-15, pm))))

            delta = _bits(b_ids) - _bits(g_ids)
            deltas.append(delta)
            hit = 1 if delta > 0.0 else 0
            ok_all += hit
            if tag == "sg":
                n_sg += 1
                ok_sg += hit
            else:
                n_pl += 1
                ok_pl += hit
        return {
            "accuracy": round(ok_all / max(1, len(pairs)), 4),
            "ok_count": float(ok_all),
            "n_total": float(len(pairs)),
            "acc_sg": round(ok_sg / max(1, n_sg), 4),
            "acc_pl": round(ok_pl / max(1, n_pl), 4),
            "delta_mean_bits": round(float(np.mean(deltas)), 4),
        }, merges


def audit_ast_zero_french_model(filepath: Path) -> int:
    """Vérifie par AST qu'aucun littéral français n'apparaît dans `CanonicalGRU` ou `FluentR1Proposer`."""
    tree = ast.parse(filepath.read_text(encoding="utf-8"))
    forbidden = {"le", "la", "les", "est", "pas", "ne", "qui", "que", "prince", "budget", "kawaii"}
    leaks = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name in {"CanonicalGRU", "FluentR1Proposer"}:
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Constant)
                    and isinstance(sub.value, str)
                    and sub.value.strip().lower() in forbidden
                ):
                    leaks += 1
    return leaks


# =============================================================================
# 5. Voie 2 (`C68b` §3) pilotée par `C69` (évaluée localement via `--eval-voie2`)
# =============================================================================


def run_voie2_evaluation(
    proposer: FluentR1Proposer,
    raw_fr_15m: bytes,
    kn5_ids: list[int],
) -> dict[str, object]:
    """Branche `C69` dans la boucle fermée Voie 2 (`C68b` §3) sur `10` scénarios OS+CSV inédits."""
    from experiments.research.c48_nl_guide_ast_dialogue import (
        GUIDE_MARKDOWN,
        NaturalLanguageASTPrior,
        build_ast_spaces,
        ingest_markdown_guide,
    )
    from oracle.c68_e0_speech_as_action import (
        C_ACT,
        C_BIT,
        C_ERR,
        MAX_CLAUSE_TOKENS,
        Q_ABSTAIN,
        R_SUCC,
        DirectedFactVerifier,
        DiscoveredD3LexicalStats,
        TypedFact,
        build_calibration_data,
        discover_d3_stats,
        generate_real_os_csv_scenario,
    )

    trie = proposer.trie
    raw_stats = discover_d3_stats(raw_fr_15m, trie, kn5_ids)
    # Filtre les chiffres isolés (listes Alpaca) hors de U_0
    clean_u0_words = frozenset(w for w in raw_stats.u0_words if not any(ch.isdigit() for ch in w))
    clean_u0_toks = frozenset(
        tid for tid in raw_stats.u0_token_ids if not any(48 <= b <= 57 for b in trie.id2bytes[tid])
    )
    stats = DiscoveredD3LexicalStats(
        boundary_byte=raw_stats.boundary_byte,
        closing_bytes=raw_stats.closing_bytes,
        sentence_end_byte=raw_stats.sentence_end_byte,
        u0_words=clean_u0_words,
        u0_token_ids=clean_u0_toks,
    )
    calib_fr, tr_ents, tr_vals = build_calibration_data(opaque_map=None)
    verifier = DirectedFactVerifier(stats)
    verifier.fit(calib_fr, tr_ents, tr_vals)

    sep_b = bytes([stats.boundary_byte])
    eos_tok_id = trie.bytes2id[bytes([stats.sentence_end_byte])]

    def propose_clause(
        fact: TypedFact, prefix_ids: list[int], rng: np.random.Generator, temperature: float = 0.55
    ) -> tuple[list[int], str]:
        atoms_str = verifier.required_atoms_for_fact(fact)
        atom_bare: list[list[int]] = []
        atom_sep: list[list[int]] = []
        atom_ids: set[int] = set()
        for a in atoms_str:
            b = a.encode("utf-8")
            b_ids = trie.encode(b)
            s_ids = trie.encode(sep_b + b)
            atom_bare.append(b_ids)
            atom_sep.append(s_ids)
            atom_ids.update(b_ids)
            atom_ids.update(s_ids)

        lic_arr = np.asarray(sorted(stats.u0_token_ids | atom_ids | {eos_tok_id}), dtype=np.int64)
        gen_ids: list[int] = []
        pending_idx = list(range(len(atoms_str)))
        active_rem: list[int] = []

        for step in range(MAX_CLAUSE_TOKENS):
            full_seq = prefix_ids + gen_ids
            p_full = proposer.next_probs(full_seq)
            p_lic = p_full[lic_arr].copy()
            s_lic = float(p_lic.sum())
            if s_lic <= 1e-15:
                p_lic[:] = 1.0 / len(lic_arr)
            else:
                p_lic /= s_lic

            if active_rem:
                pos = np.where(lic_arr == active_rem[0])[0]
                if len(pos) > 0:
                    p_lic *= 0.01
                    p_lic[pos[0]] += 0.99
            elif pending_idx:
                seq_n = (
                    atom_bare[pending_idx[0]]
                    if (step == 0 and not prefix_ids)
                    else atom_sep[pending_idx[0]]
                )
                if seq_n:
                    pos = np.where(lic_arr == seq_n[0])[0]
                    if len(pos) > 0:
                        p_lic *= 0.72
                        p_lic[pos[0]] += 0.28
            else:
                pos = np.where(lic_arr == eos_tok_id)[0]
                if len(pos) > 0:
                    p_lic *= 0.35
                    p_lic[pos[0]] += 0.65

            lp = np.log(np.maximum(1e-15, p_lic)) / temperature
            lp -= float(np.max(lp))
            w = np.exp(lp)
            w /= float(w.sum())
            v = int(lic_arr[int(rng.choice(len(lic_arr), p=w))])
            gen_ids.append(v)

            if active_rem and v == active_rem[0]:
                active_rem.pop(0)
            else:
                active_rem = []
                for pos_p, idx_a in enumerate(pending_idx):
                    seq_a = atom_bare[idx_a] if (step == 0 and not prefix_ids) else atom_sep[idx_a]
                    if seq_a and v == seq_a[0]:
                        pending_idx.pop(pos_p)
                        active_rem = list(seq_a[1:])
                        break
            if v == eos_tok_id and not pending_idx and not active_rem and step >= 2:
                break

        return gen_ids, trie.decode(gen_ids).decode("utf-8", "replace").strip()

    primitives = ingest_markdown_guide(GUIDE_MARKDOWN)
    list_progs = build_ast_spaces(primitives)["list_pipe"]
    ast_prior = NaturalLanguageASTPrior(primitives, p2=None)
    scenarios = [
        generate_real_os_csv_scenario(
            600 + i, ("projet", "cahier", "journal"), list_progs, ast_prior
        )  # type: ignore[arg-type]
        for i in range(10)
    ]

    runs: list[dict[str, object]] = []
    for i, z_ord in enumerate(scenarios):
        rng = np.random.default_rng(6000 + i)
        z_target = set(z_ord)
        z_common: set[TypedFact] = set()
        prefix_ids: list[int] = []
        clauses: list[str] = []
        bpcs: list[float] = []
        tot_con = tot_unl = 0
        clean_stop = False

        for _ in range(len(z_ord) + 2):
            rem = [f for f in z_ord if f not in z_common]
            target_f = rem[0] if rem else z_ord[0]
            best_q = Q_ABSTAIN
            best_c: tuple[list[int], str, set[TypedFact], int, int, float] | None = None
            for _k in range(16):
                tids, txt = propose_clause(target_f, prefix_ids, rng)
                new_ver, n_con, n_unl, _ = verifier.verify_clause(txt, z_target, z_common)
                raw_b = trie.decode(tids)
                seq = prefix_ids + tids
                pg, pk = proposer.seq_bits_breakdown(seq)
                pm = (
                    proposer.pi_gru * pg[len(prefix_ids) :]
                    + (1.0 - proposer.pi_gru) * pk[len(prefix_ids) :]
                )
                bpc = float(-np.sum(np.log2(np.maximum(1e-15, pm))) / max(1, len(raw_b)))
                q = (
                    R_SUCC * len(new_ver)
                    - C_ERR * (n_unl + 2 * n_con)
                    - C_BIT * bpc
                    - C_ACT * len(tids)
                )
                if q > best_q:
                    best_q = q
                    best_c = (tids, txt, new_ver, n_con, n_unl, bpc)
            if best_c is None:
                clean_stop = not rem
                break
            tids, txt, new_ver, n_con, n_unl, bpc = best_c
            z_common.update(new_ver)
            prefix_ids.extend(tids)
            clauses.append(txt)
            bpcs.append(bpc)
            tot_con += n_con
            tot_unl += n_unl

        runs.append(
            {
                "text": verifier.sep_char.join(clauses),
                "fact_recall": len(z_common & z_target) / max(1, len(z_target)),
                "contradictions": tot_con,
                "unlicensed": tot_unl,
                "clean_stop": clean_stop,
                "mean_bpc": float(np.mean(bpcs)) if bpcs else 10.0,
            }
        )

    return {
        "fact_recall": round(float(np.mean([float(r["fact_recall"]) for r in runs])), 4),  # type: ignore[arg-type]
        "contradictions": round(float(np.mean([int(r["contradictions"]) for r in runs])), 4),  # type: ignore[arg-type]
        "unlicensed_salient": round(float(np.mean([int(r["unlicensed"]) for r in runs])), 4),  # type: ignore[arg-type]
        "clean_stop_rate": round(
            float(np.mean([1.0 if r["clean_stop"] else 0.0 for r in runs])), 4
        ),
        "mean_bpc": round(float(np.mean([float(r["mean_bpc"]) for r in runs])), 4),  # type: ignore[arg-type]
        "sample_0_z": [f"{f.entity}.{f.predicate}={f.value}" for f in scenarios[0]],
        "sample_0_text": runs[0]["text"],
        "sample_1_z": [f"{f.entity}.{f.predicate}={f.value}" for f in scenarios[1]],
        "sample_1_text": runs[1]["text"],
    }


# =============================================================================
# 6. CLI principale
# =============================================================================


def main() -> None:
    cli = argparse.ArgumentParser(description="C69 — Proposeur récurrent fluide minimal R1")
    cli.add_argument("--build-corpus", action="store_true")
    cli.add_argument("--train-gpu", action="store_true")
    cli.add_argument("--eval-voie2", action="store_true")
    cli.add_argument("--epochs", type=int, default=2)
    cli.add_argument("--batch-size", type=int, default=64)
    cli.add_argument("--seq-len", type=int, default=256)
    cli.add_argument("--out", type=Path, default=OUT_PATH)
    args = cli.parse_args()

    t0 = time.time()
    if args.build_corpus:
        corpus = build_multiregister_corpus(force=True)
        print(
            f"[C69] Corpus multi-registres construit : {CORPUS_PATH} "
            f"({len(corpus):,} octets ≈ {len(corpus) // 5:,} mots)",
            flush=True,
        )
        return

    if args.train_gpu:
        corpus = CORPUS_PATH.read_bytes() if CORPUS_PATH.exists() else build_multiregister_corpus()
        d3_byte_bij = verify_d3_byte_bijection(corpus[:1_000_000])
        trie = BoundaryRespectingTrie(target_vocab_size=VOCAB_SIZE)
        # Échantillon stratifié sur 12 tranches couvrant FR + EN + SMS + Europarl + Python
        n_c = len(corpus)
        step_c = max(1, n_c // 12)
        trie_sample = b"".join(corpus[i * step_c : i * step_c + 500_000] for i in range(12))
        trie.fit_mdl_boundary(trie_sample, max_len=20)
        save_boundary_trie_json(trie, CKPT_TRIE)
        train_ids = trie.encode(corpus)
        print(
            f"[C69] Encodage corpus : {len(corpus):,} octets -> {len(train_ids):,} jetons "
            f"({len(corpus) / len(train_ids):.2f} oct/jeton)",
            flush=True,
        )
        gru = CanonicalGRU(
            len(trie.id2bytes), trie.first_byte, trie.forbidden_first_bytes, D_MODEL, N_LAYERS
        )
        train_stats = train_canonical_gru(
            gru, train_ids, n_epochs=args.epochs, batch_size=args.batch_size, seq_len=args.seq_len
        )
        del train_ids

        # CompactKN5 sur 15 Mo de train.txt pour le mélange hybride exact
        raw_fr_15m = TRAIN_PATH.read_bytes()[:15_000_000]
        kn5 = CompactKN5(trie, discount=0.75)
        kn5.fit(trie.encode(raw_fr_15m), min_ctx_c4=2, min_ctx_c5=2)
        del raw_fr_15m

        proposer = FluentR1Proposer(trie, gru, kn5, pi_gru=0.80)
        val_ids = trie.encode(VALID_PATH.read_bytes()[:60_000])
        pi_opt = proposer.calibrate_pi(val_ids)

        test_20k = TEST_PATH.read_bytes()[:20_000]
        test_20k_ids = trie.encode(test_20k)
        pg, pk = proposer.seq_bits_breakdown(test_20k_ids)
        bpc_kn5 = float(-np.sum(np.log2(np.maximum(1e-15, pk))) / len(test_20k))
        bpc_gru = float(-np.sum(np.log2(np.maximum(1e-15, pg))) / len(test_20k))
        bpc_mix = float(
            -np.sum(np.log2(np.maximum(1e-15, pi_opt * pg + (1.0 - pi_opt) * pk))) / len(test_20k)
        )

        # Vérification Kraft = 1 exhaustive sur 1 000 pas aléatoires
        rng_k = np.random.default_rng(77)
        k_steps = rng_k.choice(
            len(test_20k_ids), size=min(1000, len(test_20k_ids)), replace=False
        ).tolist()
        max_kraft_err = 0.0
        for t in k_steps:
            p_v = proposer.next_probs(test_20k_ids[:t])
            max_kraft_err = max(max_kraft_err, abs(float(p_v.sum()) - 1.0))

        # Accord morphosyntaxique Étape A + B5
        orig_20, ext_opp_100, _ = build_extended_agreement_bench()
        stage_a_gru, merges_20 = proposer.score_agreement_pairs(
            orig_20, use_stripped=True, use_gru_only=True
        )
        stage_a_mix, _ = proposer.score_agreement_pairs(
            orig_20, use_stripped=True, use_gru_only=False
        )
        b5_gru, _ = proposer.score_agreement_pairs(orig_20, use_stripped=False, use_gru_only=True)
        b5_mix, _ = proposer.score_agreement_pairs(orig_20, use_stripped=False, use_gru_only=False)
        b5_ext100, _ = proposer.score_agreement_pairs(
            ext_opp_100, use_stripped=False, use_gru_only=True
        )
        ast_leaks = audit_ast_zero_french_model(Path(__file__).resolve())

        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": {
                    "v_size": len(trie.id2bytes),
                    "d_model": D_MODEL,
                    "n_layers": N_LAYERS,
                    "pi_gru": pi_opt,
                },
                "train_stats": train_stats,
                "state_dict": {k: v.cpu().half() for k, v in gru.state_dict().items()},
            },
            CKPT_PT,
        )

        report: dict[str, object] = {
            "experiment_id": "C69",
            "stage": "train_gpu",
            "elapsed_sec": round(time.time() - t0, 1),
            "train_stats": train_stats,
            "pi_gru_calibrated": round(pi_opt, 3),
            "test_20k_bpc": {
                "kn5_only": round(bpc_kn5, 4),
                "gru_only": round(bpc_gru, 4),
                "hybrid_c69": round(bpc_mix, 4),
                "max_kraft_err": max_kraft_err,
                "n_kraft_steps": len(k_steps),
            },
            "morphosyntax_agreement": {
                "stage_a_gru_20": stage_a_gru,
                "stage_a_mix_20": stage_a_mix,
                "b5_relative_gru_20": b5_gru,
                "b5_relative_mix_20": b5_mix,
                "b5_relative_gru_ext100": b5_ext100,
                "boundary_merges_20": merges_20,
            },
            "d3_audit": {
                "d3_byte_bijection_ok": d3_byte_bij,
                "boundary_byte": trie.boundary_byte,
                "ast_fr_literals_model": ast_leaks,
            },
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        return

    if args.eval_voie2:
        if not CKPT_PT.exists() or not CKPT_TRIE.exists():
            raise FileNotFoundError(f"Checkpoints manquants : {CKPT_PT} / {CKPT_TRIE}")
        trie = load_boundary_trie_json(CKPT_TRIE)
        ckpt = torch.load(CKPT_PT, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        gru = CanonicalGRU(
            int(cfg["v_size"]),
            trie.first_byte,
            trie.forbidden_first_bytes,
            int(cfg["d_model"]),
            int(cfg["n_layers"]),
        )
        gru.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
        gru.eval()
        raw_fr_15m = TRAIN_PATH.read_bytes()[:15_000_000]
        kn5_ids = trie.encode(raw_fr_15m)
        kn5 = CompactKN5(trie, discount=0.75)
        kn5.fit(kn5_ids, min_ctx_c4=2, min_ctx_c5=2)
        proposer = FluentR1Proposer(trie, gru, kn5, pi_gru=float(cfg.get("pi_gru", 0.80)))
        v2_res = run_voie2_evaluation(proposer, raw_fr_15m, kn5_ids)

        existing = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
        existing["voie2_closed_loop_c69_10_scenarios"] = v2_res

        # Calcule le verdict global G1..G4 si les résultats GPU sont présents
        if "morphosyntax_agreement" in existing and "test_20k_bpc" in existing:
            ma = existing["morphosyntax_agreement"]
            tb = existing["test_20k_bpc"]
            d3a = existing["d3_audit"]
            g1 = (
                max(ma["stage_a_gru_20"]["accuracy"], ma["stage_a_mix_20"]["accuracy"]) >= 0.85
                and max(ma["stage_a_gru_20"]["acc_pl"], ma["stage_a_mix_20"]["acc_pl"]) >= 0.75
                and max(ma["b5_relative_gru_20"]["accuracy"], ma["b5_relative_mix_20"]["accuracy"])
                >= 0.65
            )
            g2 = tb["hybrid_c69"] <= 1.05 and tb["max_kraft_err"] <= 1e-9
            g3 = (
                v2_res["fact_recall"] >= 0.95  # type: ignore[operator]
                and v2_res["contradictions"] == 0.0
                and v2_res["unlicensed_salient"] == 0.0
                and v2_res["clean_stop_rate"] >= 1.0  # type: ignore[operator]
                and v2_res["mean_bpc"] <= 1.65  # type: ignore[operator]
            )
            g4 = (
                d3a["d3_byte_bijection_ok"]
                and ma["boundary_merges_20"] == 0
                and d3a["ast_fr_literals_model"] == 0
            )
            existing["criteria_pass"] = {
                "G1_morphosyntax_breaks_c67b": g1,
                "G2_compression_and_kraft": g2,
                "G3_voie2_closed_loop_upgrade": g3,
                "G4_d3_integrity": g4,
            }
            existing["verdict_E0"] = "VALIDEE" if (g1 and g2 and g3 and g4) else "FALSIFIEE"
        args.out.write_text(
            json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(existing, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
