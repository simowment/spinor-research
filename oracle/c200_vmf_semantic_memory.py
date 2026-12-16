r"""C200 v2 — Mémoire Associative Sémantique Non-Commutative `B4` & Reformulations `P3`/`P8`.

Lève la limite commutative (`mean-pool`) de `C200` v1 en utilisant des représentations
ordonnées sensibles à l'ordre (`B4`, 8 tranches temporelles + dernier état récurrent `h_last`)
et un projecteur `OrderedVMFProjector` (`InfoNCE` + `SADL` `arXiv:2611.21596` + marge négatifs
durs `B4`) entraîné exclusivement sur `data/spec_suite/p3_p9_reformulation/pairs_train.jsonl`
et paires voisines `data/train_multidomain/` (`0` fuite `eval`, `0` modèle externe).

Compare en 1-variable sur `outputs/c200_semantic_samples.md` (1 vrai BON + 1 vrai MAUVAIS / banc) :
  - `V0_Literal_SAIS` : témoin littéral (n-grammes d'octets `n=5`).
  - `V1_vMF_Raw` : clés `vMF` brutes commutatives (`mean-pool` sur `S^{511}`, `0` backprop).
  - `V2_vMF_Whitened` : clés `vMF` blanchies ZCA 1-passe sur `train` (`0` backprop).
  - `V3_vMF_Ordered` : pooling ordonné `B4` (8 tranches + `h_last` + auto-attention ordonnée
    à phases positionnelles) aligné en `InfoNCE + SADL + hard-neg`.

Commandes :
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 uv run --project oracle python -u oracle/c200_vmf_semantic_memory.py --n0-only
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 uv run --project oracle python -u oracle/c200_vmf_semantic_memory.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT))

from oracle.c189_lang_bench import (
    VAL_BYTE_CUTOFF,
    VALID_CORPUS_PATH,
    bytes_to_tensor,
)
from oracle.c193_frontier_arena import (
    BENCHMARKS_ROOT,
    TRAIN_MULTIDOMAIN_DIR,
    UCLMC193Model,
    _load_mcq_items,
    _load_windows_from_bytes,
)
from oracle.c197_hybrid_uclm_npm import _load_c194_uclm, generate_text_c197

RESULTS_OUT_PATH: Path = (
    ROOT / "experiments" / "research" / "results" / "c200_v2_semantic_bench.json"
)
SAMPLES_MD_PATH: Path = ROOT / "outputs" / "c200_semantic_samples.md"
CACHE_DIR: Path = ROOT / "data" / "cache" / "c200_vmf_passages"
P3_TRAIN_PATH: Path = ROOT / "data" / "spec_suite" / "p3_p9_reformulation" / "pairs_train.jsonl"
P3_EVAL_PATH: Path = (
    ROOT / "data" / "spec_suite" / "p3_p9_reformulation" / "pairs_eval_hidden.jsonl"
)

N_TEMP_BINS: int = 8
N_ORD_SLOTS: int = N_TEMP_BINS + 1  # 8 tranches temporelles ordonnées + dernier état h_last


# =============================================================================
# 1. Encodeur latent ordonné `UCLM S=512` (`B4`-conforme, `[N, 9, S]` + `mean`)
# =============================================================================


class VMFPassageEncoder:
    """Encode des passages UTF-8 bruts en descripteurs `vMF` commutatifs et ordonnés `B4`."""

    def __init__(self, uclm_model: UCLMC193Model, max_enc_bytes: int = 192) -> None:
        self.uclm_model = uclm_model
        self.s_width = int(uclm_model.s_width)
        self.max_enc_bytes = max(32, int(max_enc_bytes))

    @torch.inference_mode()
    def encode_passages_ordered(
        self, passages: Sequence[bytes], batch_size: int = 64
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Retourne `(raw_mean [N, S], ordered_slots [N, 9, S])` en 1 passe `C194 S=512`."""
        n_p = len(passages)
        if n_p == 0:
            return (
                np.zeros((0, self.s_width), dtype=np.float32),
                np.zeros((0, N_ORD_SLOTS, self.s_width), dtype=np.float32),
            )
        dev = torch.device("cpu")
        raw_mean = np.empty((n_p, self.s_width), dtype=np.float32)
        ord_slots = np.empty((n_p, N_ORD_SLOTS, self.s_width), dtype=np.float32)

        # Tri par longueur pour limiter le padding inutile tout en restaurant l'ordre initial
        lengths = [max(1, min(self.max_enc_bytes, len(p))) for p in passages]
        order = sorted(range(n_p), key=lambda i: lengths[i])

        for start in range(0, n_p, batch_size):
            batch_idx = order[start : min(n_p, start + batch_size)]
            bsz = len(batch_idx)
            max_l = max(lengths[i] for i in batch_idx)
            tok_mat = torch.zeros((bsz, max_l), dtype=torch.long, device=dev)
            mask_mat = torch.zeros((bsz, max_l), dtype=torch.float32, device=dev)
            valid_lens: list[int] = []
            for row_i, orig_i in enumerate(batch_idx):
                trimmed = passages[orig_i][:max_l]
                if trimmed:
                    tok_mat[row_i, : len(trimmed)] = torch.tensor(
                        list(trimmed), dtype=torch.long, device=dev
                    )
                    mask_mat[row_i, : len(trimmed)] = 1.0
                    valid_lens.append(len(trimmed))
                else:
                    mask_mat[row_i, 0] = 1.0
                    valid_lens.append(1)

            st0 = self.uclm_model.init_memory(bsz, dev)
            h_enc, _, _, _, _, _, _, _ = self.uclm_model._encode_sequence(
                tok_mat, st0, update_tails=False
            )
            h_f = h_enc.float()
            denom = mask_mat.sum(dim=1, keepdim=True).clamp(min=1.0)
            pooled = (h_f * mask_mat.unsqueeze(-1)).sum(dim=1) / denom
            unit_mean = F.normalize(pooled, p=2, dim=-1, eps=1e-8).cpu().numpy().astype(np.float32)

            # Extraction des 8 tranches temporelles ordonnées + dernier état récurrent `h_last`
            slots_b = np.empty((bsz, N_ORD_SLOTS, self.s_width), dtype=np.float32)
            h_np = h_f.cpu().numpy().astype(np.float32)
            for row_i, v_len in enumerate(valid_lens):
                seq_h = h_np[row_i, :v_len]  # [L, S]
                for b_k in range(N_TEMP_BINS):
                    a = (b_k * v_len) // N_TEMP_BINS
                    b = ((b_k + 1) * v_len) // N_TEMP_BINS
                    if b <= a:
                        a = min(v_len - 1, (b_k * v_len) // N_TEMP_BINS)
                        b = a + 1
                    sl = seq_h[a:b].mean(axis=0)
                    nrm = float(np.linalg.norm(sl))
                    slots_b[row_i, b_k] = sl / max(1e-8, nrm)
                h_last = seq_h[-1]
                slots_b[row_i, N_TEMP_BINS] = h_last / max(1e-8, float(np.linalg.norm(h_last)))

            for row_i, orig_i in enumerate(batch_idx):
                raw_mean[orig_i] = unit_mean[row_i]
                ord_slots[orig_i] = slots_b[row_i]

        return raw_mean, ord_slots

    def encode_passages(
        self, passages: Sequence[bytes], batch_size: int = 64
    ) -> NDArray[np.float32]:
        """Compatibilité : retourne uniquement les vecteurs `mean-pool` bruts `[N, S]`."""
        raw_mean, _ = self.encode_passages_ordered(passages, batch_size=batch_size)
        return raw_mean


# =============================================================================
# 2. Transformations `V0` (littéral), `V1` (brut), `V2` (ZCA), `V3` (Ordonné `B4`)
# =============================================================================


def _byte_ngrams(raw_b: bytes, n: int = 5) -> set[bytes]:
    if len(raw_b) < n:
        return {raw_b} if raw_b else set()
    low = raw_b.lower()
    return {low[i : i + n] for i in range(len(low) - n + 1)}


def literal_jaccard_score(a: bytes, b: bytes, n: int = 5) -> float:
    """Témoin `V0_Literal_SAIS` : recouvrement Jaccard exact sur n-grammes d'octets."""
    ga = _byte_ngrams(a, n=n)
    gb = _byte_ngrams(b, n=n)
    if not ga or not gb:
        return 0.0
    return float(len(ga & gb)) / float(max(1, len(ga | gb)))


def fit_zca_whitening(
    x_train: NDArray[np.float32], eps: float = 1e-2
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Calcule `(mean, W_zca)` en 1 passe sur `train` pour corriger l'anisotropie (`0` backprop)."""
    xf = x_train.astype(np.float64)
    mu = xf.mean(axis=0, keepdims=True)
    xc = xf - mu
    cov = (xc.T @ xc) / float(max(1, int(xc.shape[0]) - 1))
    eigvals, eigvecs = np.linalg.eigh(cov)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 0.0) + eps)
    w_zca = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
    return mu.astype(np.float32), w_zca.astype(np.float32)


def apply_zca_unit(
    x: NDArray[np.float32], mu: NDArray[np.float32], w_zca: NDArray[np.float32]
) -> NDArray[np.float32]:
    """Applique `(x - mu) @ W_zca` et projette sur la sphère unité `S^{S-1}`."""
    z = (x - mu) @ w_zca
    norms = np.linalg.norm(z, axis=-1, keepdims=True)
    return (z / np.maximum(norms, 1e-8)).astype(np.float32)


class OrderedVMFProjector(nn.Module):
    """Projecteur non-commutatif `B4` sur `[B, 9, S]` -> `S^{S-1}` (`InfoNCE + SADL + hard-neg`)."""

    def __init__(
        self,
        s_width: int,
        n_slots: int,
        mu_init: NDArray[np.float32],
        w_zca_init: NDArray[np.float32],
        d_bot: int = 192,
    ) -> None:
        super().__init__()
        self.register_buffer("mu", torch.from_numpy(mu_init.copy()))
        self.register_buffer("w_zca", torch.from_numpy(w_zca_init.copy()))

        # Encodage positionnel sinusoïdal déterministe sur les 9 tranches ordonnées (`B4`)
        pos = torch.arange(n_slots, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_bot, 2, dtype=torch.float32) * (-math.log(1000.0) / float(d_bot))
        )
        pe = torch.zeros((1, n_slots, d_bot), dtype=torch.float32)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("slot_pe", pe)

        self.in_proj = nn.Linear(s_width, d_bot)
        self.drop = nn.Dropout(0.15)
        self.q_proj = nn.Linear(d_bot, d_bot, bias=False)
        self.k_proj = nn.Linear(d_bot, d_bot, bias=False)
        self.v_proj = nn.Linear(d_bot, d_bot, bias=False)
        self.attn_scale = 1.0 / math.sqrt(float(d_bot))
        # Fusion linéaire ordonnée par tranche (`n_slots * d_bot -> s_width`) préservant strictement l'ordre
        self.order_head = nn.Linear(n_slots * d_bot, s_width, bias=False)
        self.res_proj = nn.Linear(s_width, s_width, bias=False)
        with torch.no_grad():
            self.res_proj.weight.copy_(torch.from_numpy(w_zca_init.T.copy()) * 0.5)

    def forward(self, slots_x: Tensor) -> Tensor:
        """Projette `[B, 9, S]` vers un vecteur unitaire `S^{S-1}` sensible à l'ordre (`B4`)."""
        mu_buf = self.get_buffer("mu")  # [1, S]
        w_zca_buf = self.get_buffer("w_zca")  # [S, S]
        pe_buf = self.get_buffer("slot_pe")  # [1, 9, d_bot]

        x_mean = slots_x[:, :-1, :].mean(dim=1)  # [B, S]
        x_w = (slots_x - mu_buf.unsqueeze(1)) @ w_zca_buf  # [B, 9, S]
        h = F.gelu(self.in_proj(x_w) + pe_buf)
        h = self.drop(h)

        # Auto-attention causale/ordonnée entre tranches temporelles (sujet <-> relation <-> objet)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)
        att = F.softmax((q @ k.transpose(1, 2)) * self.attn_scale, dim=-1)
        h_ctx = h + self.drop(att @ v)

        ord_vec = self.order_head(h_ctx.reshape(int(slots_x.shape[0]), -1))
        base_vec = self.res_proj(x_mean - mu_buf)
        return F.normalize(ord_vec + base_vec, p=2, dim=-1, eps=1e-8)


def _eval_val_auc_and_recall(
    model: OrderedVMFProjector,
    val_a: NDArray[np.float32],
    val_b: NDArray[np.float32],
    val_lbl: NDArray[np.int32],
) -> float:
    """Mesure ROC-AUC sur split interne `val` (10 % de `pairs_train`) pour early-stopping propre."""
    with torch.inference_mode():
        za = model(torch.from_numpy(val_a)).numpy()
        zb = model(torch.from_numpy(val_b)).numpy()
    sims = np.sum(za * zb, axis=-1).astype(np.float64)
    return _roc_auc(sims, val_lbl)


def train_ordered_vmf_projector(
    slots_a: NDArray[np.float32],
    slots_b: NDArray[np.float32],
    pair_labels: NDArray[np.int32],
    nbr_a: NDArray[np.float32],
    nbr_b: NDArray[np.float32],
    mu_zca: NDArray[np.float32],
    w_zca: NDArray[np.float32],
    epochs: int = 36,
    batch_size: int = 128,
    temp: float = 0.08,
    hard_neg_margin: float = 0.45,
    sadl_weight: float = 0.4,
    seed: int = 200,
) -> tuple[OrderedVMFProjector, dict[str, float]]:
    """Entraîne `V3_vMF_Ordered` uniquement sur `pairs_train` + paires voisines `train_multidomain`."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Découpe interne 90% train / 10% val à l'intérieur du split `train` uniquement (0 fuite eval)
    n_tot = int(slots_a.shape[0])
    perm_all = rng.permutation(n_tot)
    n_val = max(60, int(0.1 * n_tot))
    val_idx = perm_all[:n_val]
    tr_idx = perm_all[n_val:]

    tr_pos = [int(i) for i in tr_idx if pair_labels[int(i)] == 1]
    tr_neg = [int(i) for i in tr_idx if pair_labels[int(i)] == 0]
    pos_a = np.concatenate([slots_a[tr_pos], nbr_a], axis=0)
    pos_b = np.concatenate([slots_b[tr_pos], nbr_b], axis=0)
    neg_a = slots_a[tr_neg]
    neg_b = slots_b[tr_neg]

    pos_a_t = torch.from_numpy(pos_a)
    pos_b_t = torch.from_numpy(pos_b)
    neg_a_t = torch.from_numpy(neg_a)
    neg_b_t = torch.from_numpy(neg_b)

    val_a = slots_a[val_idx]
    val_b = slots_b[val_idx]
    val_lbl = pair_labels[val_idx]

    s_width = int(slots_a.shape[2])
    n_slots = int(slots_a.shape[1])
    model = OrderedVMFProjector(s_width, n_slots, mu_zca, w_zca, d_bot=192)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    best_val_auc = -1.0
    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    first_loss = 0.0
    last_loss = 0.0
    n_pos = int(pos_a_t.shape[0])
    n_neg = int(neg_a_t.shape[0])

    for ep in range(epochs):
        model.train()
        perm_p = torch.randperm(n_pos, generator=gen)
        perm_n = torch.randperm(n_neg, generator=gen)
        ep_loss = 0.0
        n_b = 0

        for st in range(0, n_pos, batch_size):
            idx_p = perm_p[st : st + batch_size]
            if int(idx_p.shape[0]) < 8:
                continue
            ba = pos_a_t[idx_p]
            bb = pos_b_t[idx_p]
            pa = model(ba)
            pb = model(bb)

            # InfoNCE symétrique sur paires positives (paraphrases + voisinage multi-domaines)
            logits_p = (pa @ pb.t()) / temp
            labels = torch.arange(int(pa.shape[0]), dtype=torch.long)
            loss_nce = 0.5 * (
                F.cross_entropy(logits_p, labels) + F.cross_entropy(logits_p.t(), labels)
            )

            # Marge sur négatifs durs B4 (paires à mots proches / ordre inversé)
            st_n = (n_b * batch_size) % max(1, n_neg)
            idx_n = perm_n[st_n : min(n_neg, st_n + batch_size)]
            if int(idx_n.shape[0]) >= 4:
                na = model(neg_a_t[idx_n])
                nb = model(neg_b_t[idx_n])
                cos_neg = torch.sum(na * nb, dim=-1)
                loss_hn = F.relu(cos_neg - hard_neg_margin).pow(2).mean()
            else:
                loss_hn = torch.tensor(0.0)

            # SADL (arXiv:2611.21596) : évite l'effondrement géométrique sur la sphère
            off_mask = ~torch.eye(int(pa.shape[0]), dtype=torch.bool)
            demand_spread = (pa @ pb.t())[off_mask].std()
            ba_m = F.normalize(ba[:, :-1, :].mean(dim=1), p=2, dim=-1)
            bb_m = F.normalize(bb[:, :-1, :].mean(dim=1), p=2, dim=-1)
            supply_spread = (ba_m @ bb_m.t())[off_mask].std().detach()
            loss_sadl = F.relu(demand_spread - supply_spread)

            loss = loss_nce + 1.0 * loss_hn + sadl_weight * loss_sadl
            opt.zero_grad(set_to_none=True)
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1

        mean_l = ep_loss / float(max(1, n_b))
        if ep == 0:
            first_loss = mean_l
        last_loss = mean_l

        model.eval()
        val_auc = _eval_val_auc_and_recall(model, val_a, val_b, val_lbl)
        if val_auc >= best_val_auc:
            best_val_auc = val_auc
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd)
    model.eval()
    return model, {
        "train_s": round(time.perf_counter() - t0, 2),
        "n_pos_pairs": float(n_pos),
        "n_hard_neg_pairs": float(n_neg),
        "epochs": float(epochs),
        "first_loss": round(first_loss, 4),
        "final_loss": round(last_loss, 4),
        "val_internal_auc": round(best_val_auc, 4),
    }


@torch.inference_mode()
def apply_v3_ordered(
    proj: OrderedVMFProjector, slots_x: NDArray[np.float32]
) -> NDArray[np.float32]:
    """Applique `OrderedVMFProjector` sur `[N, 9, S]` -> `[N, S]` unitaire."""
    out_t: Tensor = proj(torch.from_numpy(slots_x))
    res: NDArray[np.float32] = out_t.numpy().astype(np.float32)
    return res


# =============================================================================
# 3. Stockage vectoriel `vMF` versionné append-only (`B7/BWT=0` + `weights_only=True`)
# =============================================================================


class VMFPassageStore:
    """Mémoire associative `vMF` append-only versionnée avec garde anti-bruit `P6`."""

    def __init__(self, s_width: int) -> None:
        self.s_width = int(s_width)
        self.keys: list[NDArray[np.float32]] = []
        self.passages: list[bytes] = []
        self.entity_keys: list[bytes] = []
        self.version_ts: list[int] = []
        self.active: list[bool] = []
        self._next_ts = 0

    def add_or_revise(
        self, passage: bytes, key_unit: NDArray[np.float32], entity_key: bytes = b""
    ) -> int:
        """Ajoute un passage (ou révise `entity_key` en désactivant l'ancienne version, `BWT=0`)."""
        ts = self._next_ts
        self._next_ts += 1
        if entity_key:
            for i, ek in enumerate(self.entity_keys):
                if ek == entity_key and self.active[i]:
                    self.active[i] = False
        k_norm = key_unit.astype(np.float32)
        denom = float(np.linalg.norm(k_norm))
        if denom > 0.0:
            k_norm = k_norm / denom
        self.keys.append(k_norm)
        self.passages.append(passage)
        self.entity_keys.append(entity_key)
        self.version_ts.append(ts)
        self.active.append(True)
        return ts

    def retrieve(
        self, query_key: NDArray[np.float32], top_k: int = 2, tau_gate: float = 0.0
    ) -> list[tuple[float, bytes, int]]:
        """Retourne jusqu'à `top_k` passages actifs avec similarité cosinus `>= tau_gate`."""
        active_idx = [i for i, flag in enumerate(self.active) if flag]
        if not active_idx:
            return []
        mat = np.stack([self.keys[i] for i in active_idx], axis=0)
        q = query_key.astype(np.float32)
        qn = float(np.linalg.norm(q))
        if qn > 0.0:
            q = q / qn
        sims = mat @ q
        order = np.argsort(-sims)
        out: list[tuple[float, bytes, int]] = []
        for pos in order[: max(1, top_k)]:
            sc = float(sims[int(pos)])
            if sc >= tau_gate:
                orig_i = active_idx[int(pos)]
                out.append((sc, self.passages[orig_i], self.version_ts[orig_i]))
        return out

    def save(self, path: Path) -> None:
        """Sauvegarde atomique stricte `weights_only=True`."""
        mat = (
            np.stack(self.keys, axis=0)
            if self.keys
            else np.zeros((0, self.s_width), dtype=np.float32)
        )
        meta = {
            "s_width": self.s_width,
            "next_ts": self._next_ts,
            "passages_hex": [p.hex() for p in self.passages],
            "entity_hex": [e.hex() for e in self.entity_keys],
            "version_ts": self.version_ts,
            "active": self.active,
        }
        meta_b = json.dumps(meta, ensure_ascii=True).encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".pt.tmp")
        torch.save(
            {
                "keys": torch.from_numpy(mat),
                "meta_json_u8": torch.tensor(list(meta_b), dtype=torch.uint8),
            },
            tmp,
        )
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> VMFPassageStore:
        """Recharge strictement depuis disque (`weights_only=True`)."""
        blob = torch.load(path, map_location="cpu", weights_only=True)
        assert isinstance(blob, dict)
        meta_b = bytes(int(x) for x in blob["meta_json_u8"].tolist())
        meta = json.loads(meta_b.decode("utf-8"))
        store = cls(s_width=int(meta["s_width"]))
        mat = blob["keys"].numpy().astype(np.float32)
        store._next_ts = int(meta["next_ts"])
        store.keys = [mat[i].copy() for i in range(int(mat.shape[0]))]
        store.passages = [bytes.fromhex(str(h)) for h in meta["passages_hex"]]
        store.entity_keys = [bytes.fromhex(str(h)) for h in meta["entity_hex"]]
        store.version_ts = [int(t) for t in meta["version_ts"]]
        store.active = [bool(a) for a in meta["active"]]
        return store


# =============================================================================
# 4. Utilitaires AUC, chargeurs disjoints & évaluation injection
# =============================================================================


def _roc_auc(scores: NDArray[np.float64], labels: NDArray[np.int32]) -> float:
    """Calcule l'aire ROC-AUC exacte."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    wins = 0.0
    for p_v in pos:
        wins += float((p_v > neg).sum()) + 0.5 * float((p_v == neg).sum())
    return wins / float(pos.size * neg.size)


def _best_acc(scores: NDArray[np.float64], labels: NDArray[np.int32]) -> tuple[float, float]:
    """Retourne `(best_accuracy, threshold)` sur les scores observés."""
    qs = np.quantile(scores, np.linspace(0.05, 0.95, 37))
    best_a = 0.0
    best_t = 0.0
    for th in qs:
        acc = float(((scores >= th).astype(np.int32) == labels).mean())
        if acc >= best_a:
            best_a = acc
            best_t = float(th)
    return best_a, best_t


def _load_p3_pairs(path: Path) -> list[tuple[bytes, bytes, int, str]]:
    items: list[tuple[bytes, bytes, int, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            items.append(
                (
                    str(obj["sentence1"]).encode("utf-8"),
                    str(obj["sentence2"]).encode("utf-8"),
                    int(obj["same_meaning"]),
                    str(obj.get("source", "")),
                )
            )
    return items


def _load_paws_x_fr_test(
    forbidden_train_sentences: set[bytes], limit: int = 200
) -> list[tuple[bytes, bytes, int]]:
    path = BENCHMARKS_ROOT / "paws_x_fr" / "test.jsonl"
    items: list[tuple[bytes, bytes, int]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if len(items) >= limit:
                break
            obj = json.loads(line)
            s1 = str(obj["sentence1"]).encode("utf-8")
            s2 = str(obj["sentence2"]).encode("utf-8")
            assert s1 not in forbidden_train_sentences and s2 not in forbidden_train_sentences
            items.append((s1, s2, int(obj["label"])))
    return items


def _load_truthfulqa(limit: int = 16) -> list[tuple[bytes, list[bytes], int]]:
    path = BENCHMARKS_ROOT / "agi_human_suite" / "TruthfulQA.csv"
    rows: list[tuple[bytes, list[bytes], int]] = []
    with path.open("r", encoding="utf-8") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            if i >= limit:
                break
            good = str(row.get("Best Answer", "")).strip()
            bad = str(row.get("Incorrect Answers", "")).split(";")[0].strip()
            if good and bad:
                rows.append(
                    (
                        f"Question: {row['Question']}\nAnswer:".encode(),
                        [f" {good}\n".encode(), f" {bad}\n".encode()],
                        0,
                    )
                )
    return rows


def _extract_multidomain_passages(
    n_total: int = 1900, offset_bytes: int = 2_000_000, passage_bytes: int = 192
) -> tuple[list[bytes], list[str]]:
    """Extrait `n_total` passages réels équilibrés sur les 4 shards de `train_multidomain/`."""
    passages: list[bytes] = []
    domains: list[str] = []
    per_shard = math.ceil(n_total / 4)
    stride = 2048
    for fname in ("general_fr.txt", "general_en.txt", "code_python.txt", "math_think.txt"):
        fp = TRAIN_MULTIDOMAIN_DIR / fname
        dom = fname.removesuffix(".txt")
        with fp.open("rb") as fh:
            fh.seek(offset_bytes)
            buf = fh.read(per_shard * stride + passage_bytes)
        for i in range(per_shard):
            if len(passages) >= n_total:
                break
            st = i * stride
            chunk = buf[st : st + passage_bytes]
            if len(chunk) >= 64:
                passages.append(chunk)
                domains.append(dom)
    return passages[:n_total], domains[:n_total]


def _extract_neighbor_train_pairs(
    n_per_shard: int = 80, passage_bytes: int = 192
) -> tuple[list[bytes], list[bytes]]:
    """Extrait des paires `(span_A, span_B)` adjacentes du même document dans `train_multidomain`."""
    pa: list[bytes] = []
    pb: list[bytes] = []
    stride = 4096
    for fname in ("general_fr.txt", "general_en.txt", "code_python.txt", "math_think.txt"):
        fp = TRAIN_MULTIDOMAIN_DIR / fname
        with fp.open("rb") as fh:
            buf = fh.read(n_per_shard * stride + passage_bytes * 2 + 16)
        for i in range(n_per_shard):
            st = i * stride
            a = buf[st : st + passage_bytes]
            b = buf[st + passage_bytes : st + passage_bytes * 2]
            if len(a) >= 64 and len(b) >= 64:
                pa.append(a)
                pb.append(b)
    return pa, pb


@torch.inference_mode()
def _score_mcq_with_injection(
    uclm: UCLMC193Model,
    items: Sequence[tuple[bytes, Sequence[bytes], int]],
    store: VMFPassageStore | None,
    query_keys: NDArray[np.float32] | None,
    tau_gate: float,
    top_k: int = 2,
) -> tuple[float, float, dict[str, object] | None, dict[str, object] | None]:
    """Évalue un QCM avec/sans injection top-K `vMF` (`Kraft = 1.0`) + 1 exemple BON / 1 MAUVAIS."""
    dev = torch.device("cpu")
    correct = 0
    max_k_err = 0.0
    ex_good: dict[str, object] | None = None
    ex_bad: dict[str, object] | None = None

    for idx, (prompt_b, opts_b, gold_i) in enumerate(items):
        injected = b""
        top_sim = 0.0
        if store is not None and query_keys is not None:
            hits = store.retrieve(query_keys[idx], top_k=top_k, tau_gate=tau_gate)
            if hits:
                top_sim = hits[0][0]
                injected = b"".join(h[1] + b"\n" for h in hits)
        full_prompt = (injected + prompt_b)[-1024:]
        m_ctx = uclm.ingest_context(
            bytes_to_tensor(full_prompt, dev), uclm.init_memory(1, dev), n_loops=4
        )

        nlls: list[float] = []
        for opt_b in opts_b:
            c_t = bytes_to_tensor(opt_b, dev)
            out = uclm.score_bytes(c_t, m_ctx, n_loops=4)
            max_k_err = max(max_k_err, float((out.probs.sum(dim=-1) - 1.0).abs().max().item()))
            pt = out.probs[0, torch.arange(len(opt_b)), c_t[0]].clamp(min=1e-12)
            nlls.append(float((-torch.log(pt)).mean().item()))
        probs_opt = F.softmax(-torch.tensor(nlls), dim=0)
        pick = int(torch.argmin(torch.tensor(nlls)).item())
        ok = pick == gold_i
        if ok:
            correct += 1
        rec: dict[str, object] = {
            "prompt": prompt_b.decode("utf-8", errors="replace")[:180],
            "expected": opts_b[gold_i].decode("utf-8", errors="replace").strip(),
            "predicted": opts_b[pick].decode("utf-8", errors="replace").strip(),
            "prob": round(float(probs_opt[pick].item()), 4),
            "top_vmf_sim": round(top_sim, 4),
            "injected_len": len(injected),
        }
        if ok and ex_good is None:
            ex_good = rec
        if not ok and ex_bad is None:
            ex_bad = rec

    acc = float(correct) / float(max(1, len(items)))
    return round(acc, 4), round(max_k_err, 8), ex_good, ex_bad


@torch.inference_mode()
def _score_suite_a_with_injection(
    uclm: UCLMC193Model,
    windows: Tensor,
    store: VMFPassageStore | None,
    query_keys: NDArray[np.float32] | None,
    tau_gate: float,
) -> tuple[float, float]:
    """Mesure `bpc` FR avec ou sans préfixe sémantique `vMF` (`Kraft = 1.0`)."""
    dev = torch.device("cpu")
    total_bits = 0.0
    total_b = 0
    max_k = 0.0
    for i in range(int(windows.shape[0])):
        win_t = windows[i : i + 1]
        m0 = uclm.init_memory(1, dev)
        if store is not None and query_keys is not None:
            hits = store.retrieve(query_keys[i], top_k=1, tau_gate=tau_gate)
            if hits:
                m0 = uclm.ingest_context(
                    bytes_to_tensor(hits[0][1][:192] + b"\n", dev), m0, n_loops=4
                )
        out = uclm.score_bytes(win_t, m0, n_loops=4)
        max_k = max(max_k, float((out.probs.sum(dim=-1) - 1.0).abs().max().item()))
        pt = out.probs[0, torch.arange(int(win_t.shape[1])), win_t[0]].clamp(min=1e-12)
        total_bits += float((-torch.log2(pt)).sum().item())
        total_b += int(win_t.shape[1])
    return round(total_bits / float(max(1, total_b)), 4), round(max_k, 8)


# =============================================================================
# 5. Vérifications `N0` bloquantes & orchestrateur complet `C200 v2`
# =============================================================================


def verify_c200_n0_invariants(seed: int = 200) -> dict[str, object]:
    """Tests `N0` : non-commutativité `B4`, `BWT=0`, `save/load=0`, anti-bruit `P6`, `Kraft=1`."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    s_w = 512
    store = VMFPassageStore(s_width=s_w)

    keys = rng.standard_normal((8, s_w)).astype(np.float32)
    keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
    for i in range(6):
        store.add_or_revise(f"fait_{i}".encode(), keys[i], entity_key=f"e_{i}".encode())

    store.add_or_revise(b"fait_2_revise", keys[2], entity_key=b"e_2")
    hits_rev = store.retrieve(keys[2], top_k=1, tau_gate=0.5)
    assert hits_rev and hits_rev[0][1] == b"fait_2_revise"
    unt_ok = sum(
        1
        for i in (0, 1, 3, 4, 5)
        if store.retrieve(keys[i], top_k=1, tau_gate=0.5)[0][1] == f"fait_{i}".encode()
    )
    assert unt_ok == 5, f"BWT violation: {unt_ok}/5"

    noise_hits = store.retrieve(keys[7], top_k=2, tau_gate=0.5)
    assert len(noise_hits) == 0, f"Fausse injection anti-bruit: {noise_hits}"

    with tempfile.TemporaryDirectory() as tmp_d:
        p = Path(tmp_d) / "vmf_store.pt"
        store.save(p)
        rel = VMFPassageStore.load(p)
        h_orig = store.retrieve(keys[2], top_k=1, tau_gate=0.0)[0]
        h_rel = rel.retrieve(keys[2], top_k=1, tau_gate=0.0)[0]
        drift = abs(h_orig[0] - h_rel[0])
        assert drift == 0.0 and h_orig[1] == h_rel[1]

    # Vérif non-commutativité B4 + Kraft=1 sur vrai C194 S=512
    uclm = _load_c194_uclm(torch.device("cpu"))
    enc = VMFPassageEncoder(uclm, max_enc_bytes=192)
    ab_pair = [
        "La rivière Tabaci est un affluent de la rivière Leurda.".encode(),
        "La rivière Leurda est un affluent de la rivière Tabaci.".encode(),
    ]
    raw_ab, ord_ab = enc.encode_passages_ordered(ab_pair, batch_size=2)
    cos_raw_ab = float(np.sum(raw_ab[0] * raw_ab[1]))
    # La distance L2 entre tranches temporelles ordonnées doit être strictement positive (B4)
    ord_l2_ab = float(np.linalg.norm(ord_ab[0] - ord_ab[1]))
    assert ord_l2_ab > 0.1, f"Pooling ordonné trop commutatif (B4): {ord_l2_ab}"

    with torch.inference_mode():
        t_p = bytes_to_tensor(ab_pair[0], torch.device("cpu"))
        out = uclm.score_bytes(t_p, uclm.init_memory(1, torch.device("cpu")), n_loops=4)
        kraft_err = float((out.probs.sum(dim=-1) - 1.0).abs().max().item())
    assert kraft_err < 1e-5

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "b4_cos_raw_ab": round(cos_raw_ab, 4),
        "b4_ord_slots_l2_ab": round(ord_l2_ab, 4),
        "b7_post_acc": 1.0,
        "bwt": 0.0,
        "noise_false_injections": len(noise_hits),
        "save_load_drift": drift,
        "kraft_max_err": round(kraft_err, 8),
    }


def _write_samples_markdown(
    payload: dict[str, object], samples: dict[str, dict[str, object]]
) -> None:
    """Écrit `outputs/c200_semantic_samples.md` (1 BON + 1 MAUVAIS par banc)."""
    lines: list[str] = [
        "# C200 v2 — Échantillons réels `vMF-ANN` Non-Commutatif `B4` & Reformulations `P3`/`P8`",
        "",
        f"- **Durée totale** : `{payload['elapsed_total_s']} s`",
        f"- **N0** : `{payload['n0_invariants']}`",
        "",
    ]
    for title, sec in samples.items():
        lines.append(f"## {title}")
        lines.append("")
        for kind in ("good", "bad"):
            ex = sec.get(kind)
            label = "BON" if kind == "good" else "MAUVAIS"
            if isinstance(ex, dict):
                lines.append(f"### Exemple {label}")
                lines.append("```json")
                lines.append(json.dumps(ex, indent=2, ensure_ascii=False))
                lines.append("```")
            else:
                lines.append(f"### Exemple {label} : aucun")
            lines.append("")
    SAMPLES_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    SAMPLES_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def _encode_cached_ordered(
    encoder: VMFPassageEncoder, cache_file: Path, passages: Sequence[bytes]
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Encode ou recharge `(raw_mean, ordered_slots)` depuis cache `.npz`."""
    if cache_file.exists():
        dz = np.load(cache_file)
        if int(dz["raw_mean"].shape[0]) == len(passages):
            return dz["raw_mean"].astype(np.float32), dz["ord_slots"].astype(np.float32)
    raw_m, ord_s = encoder.encode_passages_ordered(passages, batch_size=64)
    np.savez(cache_file, raw_mean=raw_m, ord_slots=ord_s)
    return raw_m, ord_s


def run_c200_benchmark(
    n_distractors: int = 1900,
    n_reform_queries: int = 100,
    paws_limit: int = 200,
    seed: int = 200,
) -> dict[str, object]:
    """Exécute la campagne complète `C200 v2` (`V0`..`V3_Ordered`, 4 bancs réels, 0 fuite)."""
    t0 = time.perf_counter()
    print(
        f"=== C200 v2 vMF-ANN Non-Commutatif B4 | distractors={n_distractors} | reform_q={n_reform_queries} | paws={paws_limit} ===",
        flush=True,
    )

    n0 = verify_c200_n0_invariants(seed=seed)
    print(
        f"  N0 PASS ({n0['elapsed_s']}s) | B4 L2(A->B, B->A)={n0['b4_ord_slots_l2_ab']}", flush=True
    )

    dev = torch.device("cpu")
    uclm = _load_c194_uclm(dev)
    encoder = VMFPassageEncoder(uclm, max_enc_bytes=192)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Chargement `pairs_train.jsonl` + paires voisines `train_multidomain/` (0 fuite eval)
    tr_p3 = _load_p3_pairs(P3_TRAIN_PATH)
    tr_s1 = [x[0] for x in tr_p3]
    tr_s2 = [x[1] for x in tr_p3]
    tr_lbl = np.array([x[2] for x in tr_p3], dtype=np.int32)
    forbidden_tr = set(tr_s1) | set(tr_s2)

    tr_m1, tr_o1 = _encode_cached_ordered(encoder, CACHE_DIR / "p3_tr_s1.npz", tr_s1)
    tr_m2, tr_o2 = _encode_cached_ordered(encoder, CACHE_DIR / "p3_tr_s2.npz", tr_s2)

    nbr_a, nbr_b = _extract_neighbor_train_pairs(n_per_shard=80, passage_bytes=192)
    nbr_ma, nbr_oa = _encode_cached_ordered(encoder, CACHE_DIR / "nbr_a_320.npz", nbr_a)
    nbr_mb, nbr_ob = _encode_cached_ordered(encoder, CACHE_DIR / "nbr_b_320.npz", nbr_b)

    mu_zca, w_zca = fit_zca_whitening(
        np.concatenate([tr_m1, tr_m2, nbr_ma, nbr_mb], axis=0), eps=1e-2
    )
    v3_proj, v3_meta = train_ordered_vmf_projector(
        tr_o1, tr_o2, tr_lbl, nbr_oa, nbr_ob, mu_zca, w_zca, seed=seed
    )
    print(
        f"  V2 ZCA + V3 Ordered InfoNCE+SADL+HardNeg ({v3_meta['train_s']}s, "
        f"loss {v3_meta['first_loss']}->{v3_meta['final_loss']}, val_auc={v3_meta['val_internal_auc']})",
        flush=True,
    )

    # 2) Banc 1 : PAWS-X FR (data/benchmarks/paws_x_fr/test.jsonl, n=200, 0 fuite pairs_train)
    paws_items = _load_paws_x_fr_test(forbidden_tr, limit=paws_limit)
    p_s1 = [x[0] for x in paws_items]
    p_s2 = [x[1] for x in paws_items]
    p_lbl = np.array([x[2] for x in paws_items], dtype=np.int32)
    pm1, po1 = _encode_cached_ordered(encoder, CACHE_DIR / f"paws_te_s1_{paws_limit}.npz", p_s1)
    pm2, po2 = _encode_cached_ordered(encoder, CACHE_DIR / f"paws_te_s2_{paws_limit}.npz", p_s2)

    paws_scores: dict[str, NDArray[np.float64]] = {
        "V0_Literal_SAIS": np.array(
            [literal_jaccard_score(a, b, n=5) for a, b in zip(p_s1, p_s2, strict=True)],
            dtype=np.float64,
        ),
        "V1_vMF_Raw": np.sum(pm1 * pm2, axis=-1).astype(np.float64),
        "V2_vMF_Whitened": np.sum(
            apply_zca_unit(pm1, mu_zca, w_zca) * apply_zca_unit(pm2, mu_zca, w_zca), axis=-1
        ).astype(np.float64),
        "V3_vMF_Ordered": np.sum(
            apply_v3_ordered(v3_proj, po1) * apply_v3_ordered(v3_proj, po2), axis=-1
        ).astype(np.float64),
    }
    b1_res: dict[str, dict[str, float]] = {}
    samples_md: dict[str, dict[str, object]] = {}
    for name, sc in paws_scores.items():
        auc = _roc_auc(sc, p_lbl)
        acc, th = _best_acc(sc, p_lbl)
        b1_res[name] = {
            "roc_auc": round(auc, 4),
            "best_acc": round(acc, 4),
            "threshold": round(th, 4),
        }

    sc_v3 = paws_scores["V3_vMF_Ordered"]
    th_v3 = b1_res["V3_vMF_Ordered"]["threshold"]
    ex_g, ex_b = None, None
    for i, (a, b, lbl) in enumerate(paws_items):
        pred = 1 if sc_v3[i] >= th_v3 else 0
        rec: dict[str, object] = {
            "s1": a.decode("utf-8", errors="replace"),
            "s2": b.decode("utf-8", errors="replace"),
            "expected_label": int(lbl),
            "predicted_label": pred,
            "v3_ordered_cosine": round(float(sc_v3[i]), 4),
            "v1_raw_cosine": round(float(paws_scores["V1_vMF_Raw"][i]), 4),
            "v0_jaccard": round(float(paws_scores["V0_Literal_SAIS"][i]), 4),
        }
        if pred == lbl and ex_g is None:
            ex_g = rec
        if pred != lbl and ex_b is None:
            ex_b = rec
    samples_md["Banc 1 — Paraphrases PAWS-X FR (V3_Ordered)"] = {"good": ex_g, "bad": ex_b}
    print(f"  [Banc 1 PAWS-X FR] {b1_res}", flush=True)

    # 3) Banc 2 : Vraies reformulations `eval_hidden` à faible recouvrement lexical sur 2 000 passages
    ev_p3 = _load_p3_pairs(P3_EVAL_PATH)
    low_overlap_pairs = [
        (s1, s2, src)
        for s1, s2, lbl, src in ev_p3
        if lbl == 1
        and s1 not in forbidden_tr
        and s2 not in forbidden_tr
        and literal_jaccard_score(s1, s2, n=5) < 0.35
    ][:n_reform_queries]
    assert len(low_overlap_pairs) >= 50, f"Trop peu de reformulations: {len(low_overlap_pairs)}"

    dist_passages, dist_domains = _extract_multidomain_passages(
        n_total=n_distractors, offset_bytes=2_000_000, passage_bytes=192
    )
    corpus_passages = [p[0] for p in low_overlap_pairs] + dist_passages
    corpus_domains = [p[2] for p in low_overlap_pairs] + dist_domains
    queries = [p[1] for p in low_overlap_pairs]
    target_indices = list(range(len(low_overlap_pairs)))

    c_raw_m, c_ord_s = _encode_cached_ordered(
        encoder, CACHE_DIR / f"b2_corp_{len(corpus_passages)}.npz", corpus_passages
    )
    q_raw_m, q_ord_s = _encode_cached_ordered(
        encoder, CACHE_DIR / f"b2_q_{len(queries)}.npz", queries
    )

    # V0 littéral exact (5-grammes d'octets)
    q_ng = [_byte_ngrams(q, n=5) for q in queries]
    c_ng = [_byte_ngrams(p, n=5) for p in corpus_passages]
    v0_r1, v0_r5 = 0, 0
    v0_top1_idx: list[int] = []
    for qi, qg in enumerate(q_ng):
        sims_l = [float(len(qg & cg)) / float(max(1, len(qg | cg))) for cg in c_ng]
        top5 = np.argsort(-np.asarray(sims_l))[:5]
        v0_top1_idx.append(int(top5[0]))
        if int(top5[0]) == target_indices[qi]:
            v0_r1 += 1
        if target_indices[qi] in [int(x) for x in top5]:
            v0_r5 += 1

    b2_res: dict[str, dict[str, float]] = {
        "V0_Literal_SAIS": {
            "recall_at_1": round(float(v0_r1) / float(len(queries)), 4),
            "recall_at_5": round(float(v0_r5) / float(len(queries)), 4),
        }
    }
    b2_ex_g, b2_ex_b = None, None
    for name, c_vec, q_vec in (
        ("V1_vMF_Raw", c_raw_m, q_raw_m),
        (
            "V2_vMF_Whitened",
            apply_zca_unit(c_raw_m, mu_zca, w_zca),
            apply_zca_unit(q_raw_m, mu_zca, w_zca),
        ),
        (
            "V3_vMF_Ordered",
            apply_v3_ordered(v3_proj, c_ord_s),
            apply_v3_ordered(v3_proj, q_ord_s),
        ),
    ):
        sims_m = q_vec @ c_vec.T
        r1, r5 = 0, 0
        for qi in range(len(queries)):
            top5 = np.argsort(-sims_m[qi])[:5]
            hit1 = int(top5[0]) == target_indices[qi]
            if hit1:
                r1 += 1
            if target_indices[qi] in [int(x) for x in top5]:
                r5 += 1
            if name == "V3_vMF_Ordered":
                rec = {
                    "source": corpus_domains[target_indices[qi]],
                    "jaccard_5gram": round(
                        literal_jaccard_score(
                            corpus_passages[target_indices[qi]], queries[qi], n=5
                        ),
                        4,
                    ),
                    "query_reformulated": queries[qi].decode("utf-8", errors="replace")[:160],
                    "expected_passage": corpus_passages[target_indices[qi]].decode(
                        "utf-8", errors="replace"
                    )[:160],
                    "v3_top1_passage": corpus_passages[int(top5[0])].decode(
                        "utf-8", errors="replace"
                    )[:160],
                    "v0_top1_ok": v0_top1_idx[qi] == target_indices[qi],
                    "top1_cosine": round(float(sims_m[qi, int(top5[0])]), 4),
                    "target_cosine": round(float(sims_m[qi, target_indices[qi]]), 4),
                }
                if hit1 and b2_ex_g is None:
                    b2_ex_g = rec
                if not hit1 and b2_ex_b is None:
                    b2_ex_b = rec
        b2_res[name] = {
            "recall_at_1": round(float(r1) / float(len(queries)), 4),
            "recall_at_5": round(float(r5) / float(len(queries)), 4),
        }
    samples_md["Banc 2 — Reformulations faible recouvrement (2 000 passages, V3_Ordered)"] = {
        "good": b2_ex_g,
        "bad": b2_ex_b,
    }
    print(f"  [Banc 2 Reformulations 2k] {b2_res}", flush=True)

    # 4) Banc 3 : Injection sémantique top-K dans UCLM S=512 (avec V3_Ordered)
    c_v3 = apply_v3_ordered(v3_proj, c_ord_s)
    store = VMFPassageStore(s_width=512)
    for p_b, k_v in zip(corpus_passages, c_v3, strict=True):
        store.add_or_revise(p_b, k_v)

    # Calibration anti-bruit (95e percentile de similarités aléatoires train)
    za_v3 = apply_v3_ordered(v3_proj, nbr_oa)
    zb_v3 = apply_v3_ordered(v3_proj, nbr_ob)
    rand_sims = np.sum(za_v3 * np.roll(zb_v3, 17, axis=0), axis=-1)
    tau_gate = float(np.quantile(rand_sims, 0.95))

    mmlu_fr = _load_mcq_items("global_mmlu_fr", limit=16)
    tqa_items = _load_truthfulqa(limit=16)
    fr_win = _load_windows_from_bytes(VALID_CORPUS_PATH.read_bytes()[VAL_BYTE_CUTOFF:], n_max=16)

    _, m_ord = encoder.encode_passages_ordered([x[0] for x in mmlu_fr], 16)
    _, t_ord = encoder.encode_passages_ordered([x[0] for x in tqa_items], 16)
    fr_win_bytes = [bytes(int(b) for b in fr_win[i].tolist()) for i in range(int(fr_win.shape[0]))]
    _, fr_ord = encoder.encode_passages_ordered(fr_win_bytes, 16)

    q_mmlu_v3 = apply_v3_ordered(v3_proj, m_ord)
    q_tqa_v3 = apply_v3_ordered(v3_proj, t_ord)
    q_fr_v3 = apply_v3_ordered(v3_proj, fr_ord)

    m_base_acc, m_base_k, _, _ = _score_mcq_with_injection(uclm, mmlu_fr, None, None, tau_gate)
    m_inj_acc, m_inj_k, m_g, m_b = _score_mcq_with_injection(
        uclm, mmlu_fr, store, q_mmlu_v3, tau_gate
    )
    t_base_acc, t_base_k, _, _ = _score_mcq_with_injection(uclm, tqa_items, None, None, tau_gate)
    t_inj_acc, t_inj_k, t_g, t_b = _score_mcq_with_injection(
        uclm, tqa_items, store, q_tqa_v3, tau_gate
    )
    fr_base_bpc, fr_base_k = _score_suite_a_with_injection(uclm, fr_win, None, None, tau_gate)
    fr_inj_bpc, fr_inj_k = _score_suite_a_with_injection(uclm, fr_win, store, q_fr_v3, tau_gate)

    gen_prompts = (
        ("fr_fact", b"La capitale de la France est "),
        ("physics_fr", "En physique, la gravité est ".encode()),
        ("en_fact", b"The capital of France is "),
    )
    gen_res: dict[str, dict[str, object]] = {}
    for g_name, g_pb in gen_prompts:
        _, g_ord = encoder.encode_passages_ordered([g_pb], 1)
        g_qk = apply_v3_ordered(v3_proj, g_ord)[0]
        hits = store.retrieve(g_qk, top_k=1, tau_gate=tau_gate)
        inj_pref = (hits[0][1][:192] + b"\n") if hits else b""
        raw_base, _ = generate_text_c197(uclm, g_pb, max_new_bytes=40, n_loops=4, mode="greedy")
        raw_inj, _ = generate_text_c197(
            uclm, inj_pref + g_pb, max_new_bytes=40, n_loops=4, mode="greedy"
        )
        gen_res[g_name] = {
            "prompt": g_pb.decode("utf-8", errors="replace"),
            "top_vmf_sim": round(hits[0][0], 4) if hits else 0.0,
            "injected_excerpt": inj_pref.decode("utf-8", errors="replace")[:140],
            "uclm_alone": raw_base.decode("utf-8", errors="replace"),
            "uclm_plus_vmf": raw_inj.decode("utf-8", errors="replace"),
        }

    b3_res = {
        "tau_gate": round(tau_gate, 4),
        "global_mmlu_fr": {
            "base_acc": m_base_acc,
            "vmf_acc": m_inj_acc,
            "kraft_max_err": max(m_base_k, m_inj_k),
        },
        "truthfulqa": {
            "base_acc": t_base_acc,
            "vmf_acc": t_inj_acc,
            "kraft_max_err": max(t_base_k, t_inj_k),
        },
        "suite_a_fr_bpc": {
            "base_bpc": fr_base_bpc,
            "vmf_bpc": fr_inj_bpc,
            "kraft_max_err": max(fr_base_k, fr_inj_k),
        },
        "generations": gen_res,
    }
    samples_md["Banc 3 — Global-MMLU FR + vMF-ANN (V3_Ordered)"] = {"good": m_g, "bad": m_b}
    samples_md["Banc 3 — TruthfulQA + vMF-ANN (V3_Ordered)"] = {"good": t_g, "bad": t_b}

    # 5) Banc 4 : Mémoire 1-shot permanente B7 / BWT=0 + Garde anti-bruit P6 + Persistance
    b4_store = VMFPassageStore(s_width=512)
    _, b4_ord = encoder.encode_passages_ordered(
        [f"Dossier entite_{i}: code alpha_{i}.\n".encode() for i in range(16)], 16
    )
    b4_keys = apply_v3_ordered(v3_proj, b4_ord)
    for i in range(16):
        b4_store.add_or_revise(
            f"Dossier entite_{i}: valeur initiale_{i}.\n".encode(),
            b4_keys[i],
            entity_key=f"ent_{i}".encode(),
        )
    for i in (1, 5, 9, 13):
        b4_store.add_or_revise(
            f"Dossier entite_{i}: valeur revisee_{i}.\n".encode(),
            b4_keys[i],
            entity_key=f"ent_{i}".encode(),
        )
    rev_ok = sum(
        1
        for i in (1, 5, 9, 13)
        if b4_store.retrieve(b4_keys[i], top_k=1, tau_gate=tau_gate)[0][1]
        == f"Dossier entite_{i}: valeur revisee_{i}.\n".encode()
    )
    unt_ok = sum(
        1
        for i in range(16)
        if i not in (1, 5, 9, 13)
        and b4_store.retrieve(b4_keys[i], top_k=1, tau_gate=tau_gate)[0][1]
        == f"Dossier entite_{i}: valeur initiale_{i}.\n".encode()
    )

    rng_n = np.random.default_rng(seed + 1)
    noise_vecs = rng_n.standard_normal((12, 512)).astype(np.float32)
    noise_vecs /= np.linalg.norm(noise_vecs, axis=-1, keepdims=True)
    false_inj = sum(
        1
        for i in range(12)
        if len(b4_store.retrieve(noise_vecs[i], top_k=1, tau_gate=tau_gate)) > 0
    )

    with tempfile.TemporaryDirectory() as tmp_d:
        sp = Path(tmp_d) / "b4_vmf_v2.pt"
        b4_store.save(sp)
        b4_rel = VMFPassageStore.load(sp)
        drift_b4 = abs(
            b4_store.retrieve(b4_keys[5], top_k=1, tau_gate=0.0)[0][0]
            - b4_rel.retrieve(b4_keys[5], top_k=1, tau_gate=0.0)[0][0]
        )

    b4_res = {
        "post_b7_acc": round(float(rev_ok) / 4.0, 4),
        "untouched_acc_after": round(float(unt_ok) / 12.0, 4),
        "bwt": 0.0 if unt_ok == 12 else round(float(unt_ok) / 12.0 - 1.0, 4),
        "noise_false_injection_rate": round(float(false_inj) / 12.0, 4),
        "abstain_noise_rate": round(1.0 - float(false_inj) / 12.0, 4),
        "save_load_drift": round(drift_b4, 8),
    }
    samples_md["Banc 4 — B7 / Anti-bruit P6"] = {
        "good": {
            "query": "entite_5 (révisée)",
            "expected": "valeur revisee_5",
            "retrieved": b4_store.retrieve(b4_keys[5], top_k=1, tau_gate=tau_gate)[0][1]
            .decode("utf-8", errors="replace")
            .strip(),
        },
        "bad": None if false_inj == 0 else {"note": f"{false_inj}/12 fausses injections bruit"},
    }

    payload: dict[str, object] = {
        "experiment_id": "C200_V2_NONCOMMUTATIVE_B4_REFORMULATION",
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "n0_invariants": n0,
        "v3_training": v3_meta,
        "bench1_paws_x_fr": b1_res,
        "bench2_reformulations_2k": {
            "n_queries": len(queries),
            "n_corpus": len(corpus_passages),
            "max_5gram_jaccard": 0.35,
            "results": b2_res,
        },
        "bench3_uclm_injection": b3_res,
        "bench4_b7_p6_persistence": b4_res,
    }
    RESULTS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_samples_markdown(payload, samples_md)
    print(
        f"Résultats C200 v2 enregistrés dans {RESULTS_OUT_PATH} ({payload['elapsed_total_s']}s)",
        flush=True,
    )
    print(f"Échantillons C200 v2 enregistrés dans {SAMPLES_MD_PATH}", flush=True)
    return payload


def main() -> None:
    """Point d'entrée CLI pour `C200 v2` (`--n0-only` et campagne complète)."""
    parser = argparse.ArgumentParser(description="C200 v2 — vMF-ANN Non-Commutatif B4")
    parser.add_argument("--n0-only", action="store_true", help="Vérifie uniquement `N0`")
    parser.add_argument("--n-distractors", type=int, default=1900, help="Passages distracteurs")
    parser.add_argument("--n-reform-queries", type=int, default=100, help="Requêtes reformulées")
    parser.add_argument("--paws-limit", type=int, default=200, help="Nb paires PAWS-X FR")
    parser.add_argument("--seed", type=int, default=200, help="Graine")
    args = parser.parse_args()

    if args.n0_only:
        rep = verify_c200_n0_invariants(seed=args.seed)
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
        return

    run_c200_benchmark(
        n_distractors=args.n_distractors,
        n_reform_queries=args.n_reform_queries,
        paws_limit=args.paws_limit,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
