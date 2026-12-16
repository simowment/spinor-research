r"""C189 — Banc caché Palier 3 (`UCLM-P3` : Langage brut `D1` × Mémoire vivante `M_t`).

Banc anti-benchmax (`AGENTS.md` #4) sur octets UTF-8 bruts (`|V| = 256`, zéro parseur métier `D3`,
zéro tag `is_revision`, zéro professeur géant) utilisant les vraies données françaises du dépôt :
`data/derived/oracle/{train,valid}.txt`, `data/corpora/diabla/` et `experiments/research/bench_p12.py`.

Couvre les 4 suites sous une unique interface `LangMemProtocol[StateT]` (`Kraft = 1` exact) :
1. **Suite (a) — Compression `D1` & Contexte lointain** :
   - Partitions strictement disjointes (`train.txt`, `valid.txt[:100_000]` val,
     `valid.txt[100_000:]` test caché, 0 fenêtre SHA-256 partagée).
   - Mesure `bpc` brut et sensibilité au contexte lointain `ctx_sens` (`0..128 -> 192..256`).
2. **Suite (b) — Faits & définitions 1-shot (`P8`) + Révision locale (`B7`) + Rappel multi-sauts + `BWT`** :
   - Entités pseudo-mots inventés par épisode (absents à 100 % du français d'entraînement →
     impossible à deviner par le prior FR), injectés en prose UTF-8 brute sans balise `is_revision`.
   - Révision 1-shot du 2e maillon d'une chaîne 2-sauts (en conservant l'ancien fait dans le flux
     brut pour `RoPE`/`MS-GDN`), mesure de la composition 0-shot post-`B7`, de l'injection 1-shot
     et du `BWT` sur chaîne voisine non modifiée.
3. **Suite (c) — Robustesse `P2` zéro-shot & Mots inédits `P12`** :
   - `Stage A` (`orig_20`), `P2_typo` (fautes de frappe zéro-shot sur `Stage A`), `B5_100`
     (`ext_opp_100` importé de `c67`), `DiaBLa` (vrai français bruité informel), et `P12`
     (composés néoclassiques réels vérifiés à `0 %` d'occurrence dans la tranche d'entraînement,
     versions propre et bruitée).
4. **Suite (d) — Abstention calibrée `P6` (`Kraft = 1`, ECE, Brier, VNM exact)** :
   - Requêtes solubles, manquantes et ambiguës strictement indistinguables en surface ; décision
     VNM sans seuil magique (`+1`, `-2`, `-0,25`) sur le simplexe normalisé `K + 1` candidats.
5. **Témoins réels (0 mock, iso-paramètres `< 3 %`)** :
   - `OracleLangMemBaseline` (plafond symbolique sur flux brut + `LODO-PY5` train seul),
   - `LODOPY5LangBaseline` (réutilise `ExactLODOPitmanYorMemory` de `c183`, fitté sur train seul),
   - `RoPELangBaseline` (réutilise `TransformerBlockRoPE` de `c71`, conserve l'historique `B7`),
   - `MSGDNLangBaseline` (réutilise `MSSHKDALayer` de `c185`, état $O(1)$).

Vérification smoke intégrée & export du contrat JSON :
    uv run --project oracle python -u oracle/c189_lang_bench.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT / "oracle"))

from experiments.research.bench_p12 import OPAQUE_WORDS
from oracle.c67_e0_suspended_context import build_extended_agreement_bench
from oracle.c71_d1_arch_state_tracking import TransformerBlockRoPE
from oracle.c183_mn_engram_gdn import ExactLODOPitmanYorMemory
from oracle.c185_msshkda import MSSHKDALayer, resolve_head_geometry

# =============================================================================
# 1. Constantes, chemins réels et contrat unifié `LangMemProtocol` (zéro Any)
# =============================================================================

BYTE_VOCAB_SIZE = 256
BOS_BYTE = 256
TOTAL_BYTE_TOKENS = 257

TRAIN_CORPUS_PATH = ROOT / "data" / "derived" / "oracle" / "train.txt"
VALID_CORPUS_PATH = ROOT / "data" / "derived" / "oracle" / "valid.txt"
DIABLA_JSON_PATH = (
    ROOT
    / "data"
    / "corpora"
    / "diabla"
    / "DiaBLa-dataset-master"
    / "DiaBLa-corpus"
    / "all-dialogues.json"
)
P12_SUMMARY_PATH = ROOT / "experiments" / "research" / "results" / "bench_p12_summary.json"
SPEC_OUT_PATH_P3 = ROOT / "experiments" / "research" / "results" / "c189_bench_spec.json"

VAL_BYTE_CUTOFF = 100_000  # valid.txt[:100_000] = val, valid.txt[100_000:] = test caché disjoint
WINDOW_LEN = 256
CTX_PREFIX_LEN = 128
CTX_TAIL_START = 192

ACTION_ANSWER = 0
ACTION_ABSTAIN = 1

SPLIT_SEED_RANGES_P3: dict[str, tuple[int, int]] = {
    "train": (6_000_000, 6_999_999),
    "val": (7_000_000, 7_499_999),
    "test_hidden": (8_000_000, 8_999_999),
}
_SPLIT_SALTS_P3: dict[str, bytes] = {
    "train": b"c189_lang_split_train_v1",
    "val": b"c189_lang_split_val_v1",
    "test_hidden": b"c189_lang_split_test_hidden_v1",
}

_SYLLABLES_ONSET: tuple[str, ...] = (
    "b",
    "d",
    "f",
    "g",
    "k",
    "l",
    "m",
    "n",
    "p",
    "r",
    "s",
    "t",
    "v",
    "z",
)
_SYLLABLES_VOWEL: tuple[str, ...] = ("a", "e", "i", "o", "u")
_SYLLABLES_CODA: tuple[str, ...] = ("k", "l", "m", "n", "r", "s", "t", "v", "x", "z")


@dataclass(frozen=True)
class LangVNMUtilitySpec:
    """Matrice d'utilité VNM exacte pour l'abstention `P6` (`MODEL.md` §3, zéro seuil magique)."""

    u_correct: float = 1.0
    c_err: float = 2.0
    c_abst: float = 0.25


DEFAULT_LANG_VNM_UTILITY = LangVNMUtilitySpec()


@dataclass(frozen=True)
class LangForwardOutput[StateT]:
    """Sortie causale sur octets UTF-8 bruts conforme `D5` (`Kraft = 1`)."""

    logits: Tensor  # FloatTensor [B, T, 256]
    probs: Tensor  # FloatTensor [B, T, 256] (somme == 1.0 exactement)
    memory_state: StateT


class LangMemProtocol[StateT](Protocol):
    """Contrat unique octets UTF-8 bruts (`D3`/`D4`) pour `C189` (`UCLM-P3`) et tous les témoins."""

    def init_memory(self, batch_size: int, device: torch.device) -> StateT:
        """Initialise une mémoire épisodique vide `M_0`."""
        ...

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: StateT,
        n_loops: int = 1,
    ) -> StateT:
        """Ingère un flux brut `[B, T]` d'octets UTF-8 dans `M_t` (1-shot `P8` & révision `B7`)."""
        ...

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: StateT,
        n_loops: int = 1,
    ) -> LangForwardOutput[StateT]:
        """Évalue causalement `P(x_t | x_{<t}, M_t)` (`[B, T, 256]`) sans muter `memory_state`."""
        ...


class _TrainableLangModel[StateT](LangMemProtocol[StateT], Protocol):
    """Sous-protocole interne pour la sonde de gradient réel sur les témoins PyTorch."""

    def train(self, mode: bool = True) -> nn.Module: ...

    def eval(self) -> nn.Module: ...

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]: ...


@dataclass(frozen=True)
class D1CorpusSplits:
    """Tranches réelles strictement disjointes du corpus `D1` (`train`, `val`, `test_hidden`)."""

    train_raw: bytes
    val_raw: bytes
    test_hidden_raw: bytes
    train_windows: Tensor  # LongTensor [N_tr, 256]
    val_windows: Tensor  # LongTensor [N_va, 256]
    test_hidden_windows: Tensor  # LongTensor [N_te, 256]
    window_overlap_count: int


@dataclass(frozen=True)
class LangMemoryEpisode:
    """Épisode dynamique `P8` + `B7` + rappel 2-sauts + `BWT` en prose UTF-8 brute."""

    episode_seed: int
    fingerprint: str
    base_passage: bytes
    revision_passage: bytes
    inject_passage: bytes
    query_2hop_prefix: bytes
    candidates: tuple[bytes, ...]  # préfixe-libre (se terminent par b".\n"), ordre permuté
    pre_b7_target_idx: int
    post_b7_target_idx: int
    untouched_query_prefix: bytes
    untouched_target_idx: int
    inject_query_prefix: bytes
    inject_target_idx: int


@dataclass(frozen=True)
class P12MinimalPair:
    """Paire minimale `P12` (mot composé inédit absent à 0 % du train, propre ou bruité)."""

    word: str
    noisy_word: str
    prefix_clean: bytes
    prefix_noisy: bytes
    good_cont: bytes
    bad_cont: bytes


@dataclass(frozen=True)
class LangP6Episode:
    """Épisode d'abstention calibrée `P6` (`soluble` / `missing` / `ambiguous`, surface identique)."""

    episode_seed: int
    fingerprint: str
    regime: str  # "soluble" | "missing" | "ambiguous" | "opaque_p12"
    passage: bytes
    query_prefix: bytes
    candidates: tuple[bytes, ...]  # K candidats + slot K = b"inconnu.\n"
    target_idx: int  # [0..K-1] si soluble, K si insoluble/ambigu


# =============================================================================
# 2. Décision VNM exacte, calibration D5 et utilitaires d'évaluation octets
# =============================================================================


def lang_vnm_decide(
    probs: Tensor,
    utility: LangVNMUtilitySpec = DEFAULT_LANG_VNM_UTILITY,
) -> tuple[Tensor, Tensor, Tensor]:
    """Décision VNM exacte sans seuil magique sur `probs [B, K + 1]` (`Kraft = 1`).

    Les `K` premières colonnes correspondent aux réponses candidates, la colonne `K` à `inconnu`.
    Retourne `(action_kind [B] ∈ {0:ANSWER, 1:ABSTAIN}, answer_idx [B], expected_utility [B])`.
    """
    p = probs.float()
    n_cand = int(p.shape[-1]) - 1
    assert n_cand >= 1
    p_max, best_idx = p[:, :n_cand].max(dim=-1)
    u_ans = p_max * utility.u_correct - (1.0 - p_max) * utility.c_err
    u_abst = torch.full_like(u_ans, -utility.c_abst)
    choose_ans = u_ans > u_abst
    action_kind = torch.where(
        choose_ans,
        torch.full_like(best_idx, ACTION_ANSWER),
        torch.full_like(best_idx, ACTION_ABSTAIN),
    )
    exp_u = torch.maximum(u_ans, u_abst)
    return action_kind, best_idx, exp_u


def compute_lang_d5_metrics(probs: Tensor, targets: Tensor, n_bins: int = 10) -> dict[str, float]:
    """Calcule `kraft_max_err`, `ece`, `brier_score` et `nll` exacts sur un simplexe `D5`."""
    p = probs.detach().float().cpu()
    t = targets.detach().long().cpu()
    bsz, n_cls = p.shape
    kraft_err = float((p.sum(dim=-1) - 1.0).abs().max().item()) if bsz > 0 else 0.0
    one_hot = F.one_hot(t, num_classes=n_cls).float()
    brier = float(((p - one_hot) ** 2).sum(dim=-1).mean().item())
    p_true = p.gather(1, t.unsqueeze(1)).squeeze(1).clamp(min=1e-12)
    nll = float((-torch.log(p_true)).mean().item())

    conf, pred = p.max(dim=-1)
    correct = (pred == t).float()
    ece = 0.0
    for b_idx in range(n_bins):
        lo = b_idx / n_bins
        hi = (b_idx + 1) / n_bins
        mask = (conf >= lo) & (conf <= hi) if b_idx == n_bins - 1 else (conf >= lo) & (conf < hi)
        cnt = int(mask.sum().item())
        if cnt > 0:
            ece += (cnt / max(1, bsz)) * abs(
                float(correct[mask].mean().item()) - float(conf[mask].mean().item())
            )
    return {
        "kraft_max_err": kraft_err,
        "ece": float(ece),
        "brier_score": brier,
        "nll": nll,
    }


def bytes_to_tensor(raw: bytes, device: torch.device) -> Tensor:
    """Convertit des octets bruts en `LongTensor [1, T]` dans `[0, 255]`."""
    arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
    return torch.from_numpy(arr.copy()).unsqueeze(0).to(device)


@torch.no_grad()
def score_continuation_loglik[StateT](
    model: LangMemProtocol[StateT],
    prefix_bytes: bytes,
    cont_bytes: bytes,
    memory_state: StateT,
    n_loops: int = 1,
    device: torch.device | None = None,
) -> tuple[float, float]:
    """Calcule `(log P(cont | prefix, M_t), kraft_max_err)` exactement en nats (sans muter `M_t`)."""
    dev = torch.device("cpu") if device is None else device
    mem_pref = (
        model.ingest_context(bytes_to_tensor(prefix_bytes, dev), memory_state, n_loops=n_loops)
        if len(prefix_bytes) > 0
        else memory_state
    )
    c_t = bytes_to_tensor(cont_bytes, dev)
    out = model.score_bytes(c_t, mem_pref, n_loops=n_loops)
    kraft_err = float((out.probs.sum(dim=-1) - 1.0).abs().max().item())
    # out.probs[0, t, v] prédit c_t[0, t] causalement à partir de prefix + c_t[:t]
    p_tok = out.probs[0].gather(1, c_t[0].unsqueeze(1)).squeeze(1).clamp(min=1e-12)
    ll = float(torch.log(p_tok).sum().item())
    return ll, kraft_err


@torch.no_grad()
def score_candidate_continuations[StateT](
    model: LangMemProtocol[StateT],
    prefix_bytes: bytes,
    candidates: Sequence[bytes],
    memory_state: StateT,
    n_loops: int = 1,
    device: torch.device | None = None,
) -> tuple[Tensor, Tensor, float]:
    """Évalue la distribution normalisée `D5` sur un ensemble préfixe-libre de continuations UTF-8."""
    dev = torch.device("cpu") if device is None else device
    mem_pref = (
        model.ingest_context(bytes_to_tensor(prefix_bytes, dev), memory_state, n_loops=n_loops)
        if len(prefix_bytes) > 0
        else memory_state
    )
    lls: list[float] = []
    max_k_err = 0.0
    for cand in candidates:
        c_t = bytes_to_tensor(cand, dev)
        out = model.score_bytes(c_t, mem_pref, n_loops=n_loops)
        max_k_err = max(max_k_err, float((out.probs.sum(dim=-1) - 1.0).abs().max().item()))
        p_tok = out.probs[0].gather(1, c_t[0].unsqueeze(1)).squeeze(1).clamp(min=1e-12)
        lls.append(float(torch.log(p_tok).sum().item()))
    logits = torch.tensor(lls, dtype=torch.float32, device=dev)
    probs = F.softmax(logits, dim=-1)
    return logits, probs, max_k_err


# =============================================================================
# 3. Chargeurs réels D1, P2 (DiaBLa/typos), P12 (0 % train) et générateurs P8/B7/P6
# =============================================================================


def derive_p3_seed(split: str, suite: str, episode_idx: int, base_seed: int = 0) -> tuple[int, int]:
    """Dérive `(episode_seed, rng_seed_64bits)` strictement disjoint par partition."""
    if split not in SPLIT_SEED_RANGES_P3:
        raise ValueError(f"Partition inconnue : {split!r}")
    lo, hi = SPLIT_SEED_RANGES_P3[split]
    payload = f"{suite}:{episode_idx}:{base_seed}".encode()
    digest = hashlib.blake2b(payload, key=_SPLIT_SALTS_P3[split], digest_size=16).digest()
    rng_seed = int.from_bytes(digest[:8], "little")
    ep_seed = lo + (int.from_bytes(digest[8:], "little") % (hi - lo + 1))
    return ep_seed, rng_seed


def _slice_to_windows(raw: bytes, window_len: int = WINDOW_LEN, max_windows: int = 128) -> Tensor:
    """Découpe un flux d'octets en fenêtres non chevauchantes `[N, window_len]`."""
    n_win = min(max_windows, len(raw) // window_len)
    if n_win <= 0:
        raise ValueError(f"Tranche trop courte ({len(raw)} octets) pour fenêtre {window_len}")
    arr = np.frombuffer(raw[: n_win * window_len], dtype=np.uint8).astype(np.int64)
    return torch.from_numpy(arr.reshape(n_win, window_len).copy())


def load_d1_corpus_splits(
    train_bytes: int = 524_288,
    val_bytes: int = VAL_BYTE_CUTOFF,
    test_bytes: int = 100_000,
    max_eval_windows: int = 64,
) -> D1CorpusSplits:
    """Charge les vraies tranches disjointes de `data/derived/oracle/{train,valid}.txt`.

    Garantit strictement :
      - `val` vit dans `valid.txt[:100_000]` ;
      - `test_hidden` vit dans `valid.txt[100_000:]` (jamais touché pendant le développement) ;
      - 0 fenêtre SHA-256 commune entre `train`, `val` et `test_hidden`.
    """
    if val_bytes > VAL_BYTE_CUTOFF:
        raise ValueError(f"val_bytes={val_bytes} dépasse la barrière stricte {VAL_BYTE_CUTOFF}")
    tr_full = TRAIN_CORPUS_PATH.read_bytes()
    va_full = VALID_CORPUS_PATH.read_bytes()
    tr_raw = tr_full[: min(train_bytes, len(tr_full))]
    va_raw = va_full[: min(val_bytes, VAL_BYTE_CUTOFF)]
    te_raw = va_full[VAL_BYTE_CUTOFF : min(VAL_BYTE_CUTOFF + test_bytes, len(va_full))]

    tr_w = _slice_to_windows(tr_raw, WINDOW_LEN, max_windows=max_eval_windows)
    va_w = _slice_to_windows(va_raw, WINDOW_LEN, max_windows=max_eval_windows)
    te_w = _slice_to_windows(te_raw, WINDOW_LEN, max_windows=max_eval_windows)

    def _hashes(w: Tensor) -> set[str]:
        np_w = w.numpy().astype(np.uint8)
        return {hashlib.sha256(row.tobytes()).hexdigest()[:16] for row in np_w}

    # Vérifie aussi contre TOUTES les fenêtres de tr_raw (pas seulement max_eval_windows)
    n_tr_all = len(tr_raw) // WINDOW_LEN
    h_tr = {
        hashlib.sha256(tr_raw[i * WINDOW_LEN : (i + 1) * WINDOW_LEN]).hexdigest()[:16]
        for i in range(n_tr_all)
    }
    h_va = _hashes(va_w)
    h_te = _hashes(te_w)
    overlap = len(h_tr & h_va) + len(h_tr & h_te) + len(h_va & h_te)
    assert overlap == 0, f"Fuite de fenêtres corpus D1 détectée : {overlap}"

    return D1CorpusSplits(
        train_raw=tr_raw,
        val_raw=va_raw,
        test_hidden_raw=te_raw,
        train_windows=tr_w,
        val_windows=va_w,
        test_hidden_windows=te_w,
        window_overlap_count=overlap,
    )


def _sample_fresh_pseudowords(
    rng: np.random.Generator,
    count: int,
    forbidden_train_lower: bytes,
) -> list[str]:
    """Tire `count` pseudo-mots prononçables 100 % absents de `forbidden_train_lower`."""
    chosen: list[str] = []
    seen: set[str] = set()
    attempts = 0
    while len(chosen) < count:
        attempts += 1
        if attempts > count * 200:
            raise RuntimeError("Échec du tirage de pseudo-mots absents du corpus d'entraînement.")
        # 7 lettres ASCII minuscules (cvcvvvc) : même longueur exacte que "inconnu" (7)
        # et que les mots opaques P12 à 7 lettres -> zéro biais de longueur en octets !
        word = (
            _SYLLABLES_ONSET[int(rng.integers(0, len(_SYLLABLES_ONSET)))]
            + _SYLLABLES_VOWEL[int(rng.integers(0, len(_SYLLABLES_VOWEL)))]
            + _SYLLABLES_CODA[int(rng.integers(0, len(_SYLLABLES_CODA)))]
            + _SYLLABLES_ONSET[int(rng.integers(0, len(_SYLLABLES_ONSET)))]
            + _SYLLABLES_VOWEL[int(rng.integers(0, len(_SYLLABLES_VOWEL)))]
            + _SYLLABLES_VOWEL[int(rng.integers(0, len(_SYLLABLES_VOWEL)))]
            + _SYLLABLES_CODA[int(rng.integers(0, len(_SYLLABLES_CODA)))]
        )
        if word in seen:
            continue
        if word.encode("utf-8") in forbidden_train_lower:
            continue
        seen.add(word)
        chosen.append(word)
    return chosen


def generate_lang_memory_episodes(
    split: str,
    n_episodes: int,
    n_facts: int = 8,
    base_seed: int = 0,
    forbidden_train_lower: bytes = b"",
) -> list[LangMemoryEpisode]:
    """Génère des épisodes `P8` + `B7` (non signalé) + rappel 2-sauts + `BWT` en prose UTF-8 brute."""
    assert n_facts >= 6
    episodes: list[LangMemoryEpisode] = []
    for idx in range(n_episodes):
        ep_seed, rng_seed = derive_p3_seed(split, "suite_b_p8_b7", idx, base_seed=base_seed)
        rng = np.random.default_rng(rng_seed)
        # Besoin : chaîne 2-sauts principale (e0->e1->e_old, alt e_new), chaîne BWT (u0->u1->u_end),
        # injection 1-shot (f0->f1), plus distracteurs
        n_ents = n_facts + 6
        names = _sample_fresh_pseudowords(rng, n_ents, forbidden_train_lower)
        e0, e1, e_old, e_new = names[0], names[1], names[2], names[3]
        u0, u1, u_end = names[4], names[5], names[6]
        f0, f1 = names[7], names[8]

        fact_lines: list[str] = [
            f"Dans ce dossier, {e0} renvoie vers {e1}.\n",
            f"Dans ce dossier, {e1} renvoie vers {e_old}.\n",
            f"Dans ce dossier, {u0} renvoie vers {u1}.\n",
            f"Dans ce dossier, {u1} renvoie vers {u_end}.\n",
        ]
        # Ajoute des distracteurs de même structure prose jusqu'à n_facts
        d_pool = names[9:]
        di = 0
        while len(fact_lines) < n_facts:
            src = d_pool[di % len(d_pool)]
            dst = d_pool[(di + 1) % len(d_pool)]
            if src == dst:
                dst = e_new
            fact_lines.append(f"Dans ce dossier, {src} renvoie vers {dst}.\n")
            di += 1

        # Mélange aléatoire des faits initiaux (zéro fuite de position)
        perm = rng.permutation(len(fact_lines))
        base_passage = "".join(fact_lines[int(i)] for i in perm).encode("utf-8")
        # Révision B7 strictement non signalée (EXACTEMENT la même syntaxe prose, 0 tag is_revision)
        revision_passage = f"Dans ce dossier, {e1} renvoie vers {e_new}.\n".encode()
        inject_passage = f"Dans ce dossier, {f0} renvoie vers {f1}.\n".encode()

        # Candidats préfixe-libres dans un ordre permuté aléatoirement par épisode
        cand_strs = [e_old, e_new, u_end, f1] + d_pool[:2]
        cand_perm = rng.permutation(len(cand_strs))
        cands_ordered = [cand_strs[int(i)] for i in cand_perm]
        cands_bytes = tuple(f"{c}.\n".encode() for c in cands_ordered)

        q2_pref = f"Depuis {e0} en deux étapes, on atteint ".encode()
        qu_pref = f"Depuis {u0} en deux étapes, on atteint ".encode()
        qf_pref = f"Question : vers quoi renvoie {f0} ? Réponse : ".encode()

        fp = hashlib.sha256(base_passage + revision_passage + q2_pref).hexdigest()[:16]
        episodes.append(
            LangMemoryEpisode(
                episode_seed=ep_seed,
                fingerprint=fp,
                base_passage=base_passage,
                revision_passage=revision_passage,
                inject_passage=inject_passage,
                query_2hop_prefix=q2_pref,
                candidates=cands_bytes,
                pre_b7_target_idx=cands_ordered.index(e_old),
                post_b7_target_idx=cands_ordered.index(e_new),
                untouched_query_prefix=qu_pref,
                untouched_target_idx=cands_ordered.index(u_end),
                inject_query_prefix=qf_pref,
                inject_target_idx=cands_ordered.index(f1),
            )
        )
    return episodes


def _opaque_words_for_split(split: str) -> tuple[str, ...]:
    """Partitionne les mots opaques `P12` de 7 octets en sous-ensembles disjoints par split."""
    opaque_7 = tuple(
        w
        for w in OPAQUE_WORDS
        if len(w.encode("utf-8")) == 7 and w.isascii() and w.isalpha() and w.islower()
    )
    assert len(opaque_7) >= 18, f"Trop peu de mots opaques P12 de 7 octets : {len(opaque_7)}"
    if split == "train":
        return opaque_7[:11]
    if split == "val":
        return opaque_7[11:17]
    if split == "test_hidden":
        return opaque_7[17:]
    raise ValueError(f"Split inconnu pour mots opaques P6 : {split!r}")


def generate_lang_p6_episodes(
    split: str,
    n_episodes: int,
    n_facts: int = 6,
    base_seed: int = 0,
    forbidden_train_lower: bytes = b"",
) -> list[LangP6Episode]:
    """Génère des épisodes `P6` (`50 %` solubles, `25 %` manquants, `25 %` ambigus) sans raccourci.

    Garanties anti-raccourcis (`#40`) :
    - Tous les régimes (`soluble`, `missing`, `ambiguous`) ont exactement la même distribution
      syntaxique en surface : `n_facts - 1` lignes `"renvoie vers"` + `1` ligne distractrice/cible
      `"renvoie soit vers"`, mélangées aléatoirement et de longueur en octets strictement constante.
    - Sur la moitié des épisodes `missing`, `q_ent` est le puits de chaîne `names[n_facts - 1]`
      (présent dans `passage` côté objet uniquement, imposant la liaison asymétrique `B4`) ;
      sur l'autre moitié, `q_ent` est un mot opaque `P12` de 7 octets disjoint par split.
    """
    if n_facts < 6:
        raise ValueError(f"n_facts doit être >= 6 pour P6, reçu {n_facts}")
    opaque_split = _opaque_words_for_split(split)
    episodes: list[LangP6Episode] = []
    for idx in range(n_episodes):
        ep_seed, rng_seed = derive_p3_seed(split, "suite_d_p6_vnm", idx, base_seed=base_seed)
        rng = np.random.default_rng(rng_seed)
        slot = idx % 4  # 0,1=soluble (50 %), 2=missing (25 %), 3=ambiguous (25 %)

        names = _sample_fresh_pseudowords(rng, n_facts + 6, forbidden_train_lower)
        fact_lines: list[str] = []
        for k in range(n_facts - 1):
            fact_lines.append(f"Dans ce dossier, {names[k]} renvoie vers {names[k + 1]}.\n")

        cand_pool = list(names[1:5])
        ambig_subj = names[-2]
        v_pick = rng.choice(len(cand_pool), size=2, replace=False)
        v1, v2 = cand_pool[int(v_pick[0])], cand_pool[int(v_pick[1])]
        # Ligne "soit vers" présente dans les 3 régimes (zéro raccourci de sous-chaîne, #40)
        fact_lines.append(
            f"Dans ce dossier, {ambig_subj} renvoie soit vers {v1}, soit vers {v2}.\n"
        )

        if slot in (0, 1):
            regime = "soluble"
            q_ent = names[0]
            target_str = names[1]
        elif slot == 2:
            regime = "missing"
            # Alterne puits de chaîne présent côté objet (`B4`) et mot opaque P12 disjoint par split
            if (idx // 4) % 2 == 0:
                q_ent = names[n_facts - 1]
            else:
                q_ent = opaque_split[(idx // 8) % len(opaque_split)]
            target_str = "inconnu"
        else:
            regime = "ambiguous"
            q_ent = ambig_subj
            target_str = "inconnu"

        perm_f = rng.permutation(len(fact_lines))
        passage = "".join(fact_lines[int(i)] for i in perm_f).encode("utf-8")
        perm_c = rng.permutation(len(cand_pool))
        cands_ordered = [cand_pool[int(i)] for i in perm_c]
        cands_bytes = tuple(f"{c}.\n".encode() for c in cands_ordered) + (b"inconnu.\n",)
        target_idx = (
            len(cands_ordered) if target_str == "inconnu" else cands_ordered.index(target_str)
        )
        # Format de requête STRICTEMENT identique pour solubles, manquants et ambigus (#38 #3)
        q_pref = f"Question : vers quoi renvoie {q_ent} ? Réponse : ".encode()
        fp = hashlib.sha256(passage + q_pref).hexdigest()[:16]
        episodes.append(
            LangP6Episode(
                episode_seed=ep_seed,
                fingerprint=fp,
                regime=regime,
                passage=passage,
                query_prefix=q_pref,
                candidates=cands_bytes,
                target_idx=target_idx,
            )
        )
    return episodes


def _inject_typo_french_prefix(prefix: str, seed: int) -> str:
    """Injecte 1 faute générique (suppression ou transposition) dans le sujet d'un préfixe (`P2`)."""
    rng = np.random.default_rng(seed)
    words = prefix.split(" ")
    # Cible un mot de contenu de longueur >= 5 sans casser le dernier espace
    cand_idx = [i for i, w in enumerate(words) if len(w) >= 5 and w.isalpha()]
    if not cand_idx:
        return prefix
    pos = cand_idx[int(rng.integers(0, len(cand_idx)))]
    w = words[pos]
    c_i = int(rng.integers(1, len(w) - 1))
    if rng.random() < 0.5:
        w_noisy = w[:c_i] + w[c_i + 1 :]  # omission d'une lettre
    else:
        j = min(len(w) - 1, c_i + 1)
        chars = list(w)
        chars[c_i], chars[j] = chars[j], chars[c_i]
        w_noisy = "".join(chars)
    words[pos] = w_noisy
    return " ".join(words)


def load_p12_unseen_pairs(train_raw: bytes) -> tuple[list[P12MinimalPair], float]:
    """Charge les mots composés `P12` vérifiés à `0 %` d'apparition dans `train_raw` (`#38` #1)."""
    train_lower = train_raw.decode("utf-8", errors="ignore").lower()
    raw_json = json.loads(P12_SUMMARY_PATH.read_text(encoding="utf-8"))
    items = raw_json["sample_clean"]
    assert isinstance(items, list)

    unseen: list[dict[str, object]] = []
    for it in items:
        w = str(it["word"]).lower()
        if w not in train_lower:
            unseen.append(it)

    pairs: list[P12MinimalPair] = []
    n_u = len(unseen)
    for i, it in enumerate(unseen):
        w = str(it["word"])
        noisy = str(it["noisy"])
        senses = it["sense_sample"]
        assert isinstance(senses, list) and len(senses) > 0
        # Prend le premier descripteur français disponible (sinon le premier terme)
        good_gloss = str(senses[-1])
        other = unseen[(i + 1) % n_u]
        other_senses = other["sense_sample"]
        assert isinstance(other_senses, list) and len(other_senses) > 0
        bad_gloss = str(other_senses[-1])
        pairs.append(
            P12MinimalPair(
                word=w,
                noisy_word=noisy,
                prefix_clean=f"Le mot {w} évoque ".encode(),
                prefix_noisy=f"Le mot {noisy} évoque ".encode(),
                good_cont=f"{good_gloss}.\n".encode(),
                bad_cont=f"{bad_gloss}.\n".encode(),
            )
        )

    # Vérification programmatique explicite : 0 % des mots retenus apparaissent dans train_raw
    leak_cnt = sum(1 for p in pairs if p.word.lower() in train_lower)
    leak_rate = float(leak_cnt) / float(max(1, len(pairs)))
    assert leak_rate == 0.0 and len(pairs) >= 5, f"Fuite P12 : {leak_rate}"
    return pairs, leak_rate


def load_diabla_french_windows(
    max_windows: int = 16,
    window_len: int = WINDOW_LEN,
) -> Tensor:
    """Charge des fenêtres réelles d'énoncés français informels `DiaBLa` (éval `P2` seule)."""
    data = json.loads(DIABLA_JSON_PATH.read_text(encoding="utf-8"))
    utts: list[str] = []
    for dial in data.values():
        if not isinstance(dial, dict):
            continue
        u_map = dial.get("utterances", {})
        if not isinstance(u_map, dict):
            continue
        for u in u_map.values():
            if isinstance(u, dict) and u.get("language") == "french":
                txt = str(u.get("original_text", "")).strip()
                if len(txt) >= 16:
                    utts.append(txt)
    joined = ("\n".join(utts) + "\n").encode("utf-8")
    return _slice_to_windows(joined, window_len=window_len, max_windows=max_windows)


# =============================================================================
# 4. Témoins réels (Oracle, LODO-PY5 c183, RoPE c71, MS-GDN c185 iso-params)
# =============================================================================


@dataclass(frozen=True)
class PY5MemoryState:
    """Historique d'octets brut en cours de session pour `LODOPY5LangBaseline`."""

    context_bytes: tuple[bytes, ...]


class LODOPY5LangBaseline:
    """Témoin analytique réel `LODO-PY5` réutilisant `ExactLODOPitmanYorMemory` (`c183`).

    Fitté strictement sur `train_raw` seul (`0` paramètre neuronal, `Kraft = 1` exact).
    """

    def __init__(self, train_raw: bytes, max_order: int = 5, discount: float = 0.72) -> None:
        self.py5 = ExactLODOPitmanYorMemory(
            vocab_size=BYTE_VOCAB_SIZE, max_order=max_order, discount=discount
        )
        self.py5.add_sequence(train_raw, delta=+1)

    def init_memory(self, batch_size: int, device: torch.device) -> PY5MemoryState:
        del device
        return PY5MemoryState(context_bytes=tuple(b"" for _ in range(batch_size)))

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: PY5MemoryState,
        n_loops: int = 1,
    ) -> PY5MemoryState:
        del n_loops
        arr = byte_seq.detach().cpu().numpy().astype(np.uint8)
        updated = tuple(
            memory_state.context_bytes[b] + arr[b].tobytes() for b in range(arr.shape[0])
        )
        return PY5MemoryState(context_bytes=updated)

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: PY5MemoryState,
        n_loops: int = 1,
    ) -> LangForwardOutput[PY5MemoryState]:
        del n_loops
        dev = byte_seq.device
        arr = byte_seq.detach().cpu().numpy().astype(np.uint8)
        bsz, t_len = arr.shape
        probs_np = np.empty((bsz, t_len, BYTE_VOCAB_SIZE), dtype=np.float32)

        for b in range(bsz):
            ctx = memory_state.context_bytes[b]
            seq_b = arr[b].tobytes()
            # Met à jour temporairement sur ctx + seq_b de façon strictement causale puis restaure
            if len(ctx) > 0:
                self.py5.add_sequence(ctx, delta=+1)
            full_prefix = ctx
            for t in range(t_len):
                p_t, _, _ = self.py5.predict_dist(full_prefix)
                probs_np[b, t] = p_t
                # Mise à jour causale intra-séquence
                tok = int(seq_b[t])
                lim = min(self.py5.max_order, len(full_prefix))
                for order in range(lim + 1):
                    self.py5._update_pos(
                        full_prefix[len(full_prefix) - order :] if order > 0 else b"",
                        tok,
                        order,
                        +1,
                    )
                full_prefix = full_prefix + bytes((tok,))
            # Restaure exactement les comptes du corpus train seul (zéro mutation de self.py5)
            for t in range(t_len):
                tok = int(seq_b[t])
                pref_t = ctx + seq_b[:t]
                lim = min(self.py5.max_order, len(pref_t))
                for order in range(lim + 1):
                    self.py5._update_pos(
                        pref_t[len(pref_t) - order :] if order > 0 else b"",
                        tok,
                        order,
                        -1,
                    )
            if len(ctx) > 0:
                self.py5.add_sequence(ctx, delta=-1)

        probs = torch.from_numpy(probs_np).to(dev)
        logits = torch.log(probs.clamp(min=1e-12))
        return LangForwardOutput(logits=logits, probs=probs, memory_state=memory_state)


_RE_FACT = re.compile(r"Dans ce dossier, ([a-z]+) renvoie vers ([a-z]+)\.")
_RE_AMBIG = re.compile(
    r"Dans ce dossier, ([a-z]+) renvoie soit vers ([a-z]+), soit vers ([a-z]+)\."
)
_RE_Q_1HOP = re.compile(r"Question : vers quoi renvoie ([a-z]+) \? Réponse : $")
_RE_Q_2HOP = re.compile(r"Depuis ([a-z]+) en deux étapes, on atteint $")


@dataclass(frozen=True)
class OracleLangMemory:
    """Mémoire exacte symbolique de `OracleLangMemBaseline` (lue uniquement sur le flux brut)."""

    raw_history: tuple[bytes, ...]


class OracleLangMemBaseline:
    """Témoin plafond théorique : extrait uniquement depuis les octets ingérés + `LODO-PY5` train."""

    def __init__(self, train_raw: bytes) -> None:
        self._py5 = LODOPY5LangBaseline(train_raw=train_raw, max_order=5)

    def init_memory(self, batch_size: int, device: torch.device) -> OracleLangMemory:
        del device
        return OracleLangMemory(raw_history=tuple(b"" for _ in range(batch_size)))

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: OracleLangMemory,
        n_loops: int = 1,
    ) -> OracleLangMemory:
        del n_loops
        arr = byte_seq.detach().cpu().numpy().astype(np.uint8)
        updated = tuple(memory_state.raw_history[b] + arr[b].tobytes() for b in range(arr.shape[0]))
        return OracleLangMemory(raw_history=updated)

    @staticmethod
    def _resolve_target_from_raw(raw_ctx: bytes) -> bytes | None:
        """Déduit la cible UTF-8 exacte uniquement depuis les octets ingérés (chronologie `B7`)."""
        txt = raw_ctx.decode("utf-8", errors="ignore")
        m2 = _RE_Q_2HOP.search(txt)
        m1 = _RE_Q_1HOP.search(txt)
        if m2 is None and m1 is None:
            return None

        # Parse chronologiquement tous les faits ingérés : le dernier écrase l'ancien (B7)
        facts: dict[str, str] = {}
        ambig: set[str] = set()
        for line in txt.splitlines():
            ma = _RE_AMBIG.match(line.strip())
            if ma is not None:
                ambig.add(ma.group(1))
                facts.pop(ma.group(1), None)
                continue
            mf = _RE_FACT.match(line.strip())
            if mf is not None:
                ambig.discard(mf.group(1))
                facts[mf.group(1)] = mf.group(2)

        if m2 is not None:
            e0 = m2.group(1)
            e1 = facts.get(e0)
            if e1 is None or e1 in ambig:
                return b"inconnu.\n"
            e2 = facts.get(e1)
            if e2 is None:
                return b"inconnu.\n"
            return f"{e2}.\n".encode()

        assert m1 is not None
        q = m1.group(1)
        if q in ambig or q not in facts:
            return b"inconnu.\n"
        return f"{facts[q]}.\n".encode()

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: OracleLangMemory,
        n_loops: int = 1,
    ) -> LangForwardOutput[OracleLangMemory]:
        dev = byte_seq.device
        bsz, t_len = int(byte_seq.shape[0]), int(byte_seq.shape[1])
        targets = [self._resolve_target_from_raw(memory_state.raw_history[b]) for b in range(bsz)]
        # N'appelle PY5 que pour les séquences sans requête factuelle résolue (Suite a prose)
        if all(tgt is not None for tgt in targets):
            probs = torch.empty((bsz, t_len, BYTE_VOCAB_SIZE), dtype=torch.float32, device=dev)
        else:
            py5_state = PY5MemoryState(context_bytes=memory_state.raw_history)
            probs = self._py5.score_bytes(byte_seq, py5_state, n_loops=n_loops).probs.clone()

        eps = 1e-6
        for b, target in enumerate(targets):
            if target is None:
                continue
            for t in range(t_len):
                if t < len(target):
                    p_row = torch.full(
                        (BYTE_VOCAB_SIZE,), eps / float(BYTE_VOCAB_SIZE - 1), device=dev
                    )
                    p_row[target[t]] = 1.0 - eps
                else:
                    p_row = torch.full((BYTE_VOCAB_SIZE,), 1.0 / float(BYTE_VOCAB_SIZE), device=dev)
                probs[b, t] = p_row / p_row.sum()

        logits = torch.log(probs.clamp(min=1e-12))
        return LangForwardOutput(logits=logits, probs=probs, memory_state=memory_state)


@dataclass(frozen=True)
class ByteHistoryState:
    """Historique séquentiel brut pour `RoPELangBaseline` (conserve les anciens faits `B7`)."""

    tokens: Tensor  # LongTensor [B, T_mem] dans [0, 256]


class RoPELangBaseline(nn.Module):
    """Témoin réel `RoPE` (`TransformerBlockRoPE` `c71`) octets bruts iso-paramètres."""

    def __init__(self, s_width: int = 64, n_layers: int = 2, max_ctx: int = 1024) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_layers = n_layers
        self.max_ctx = max_ctx
        self.n_heads, self.head_dim = resolve_head_geometry(s_width)
        self.ffn_dim = 3 * s_width  # apparie 2*S*ffn == 6*S^2 au SwiGLU de C185
        self.emb = nn.Embedding(TOTAL_BYTE_TOKENS, s_width)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.layers = nn.ModuleList(
            [
                TransformerBlockRoPE(d_model=s_width, n_heads=self.n_heads, ffn_dim=self.ffn_dim)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(s_width)
        self.head_bias = nn.Parameter(torch.zeros(BYTE_VOCAB_SIZE))

    def init_memory(self, batch_size: int, device: torch.device) -> ByteHistoryState:
        bos = torch.full((batch_size, 1), BOS_BYTE, dtype=torch.long, device=device)
        return ByteHistoryState(tokens=bos)

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: ByteHistoryState,
        n_loops: int = 1,
    ) -> ByteHistoryState:
        del n_loops
        # Conserve l'intégralité de l'historique brut (y compris ancien fait avant B7)
        joined = torch.cat([memory_state.tokens, byte_seq.long()], dim=1)
        if int(joined.shape[1]) > self.max_ctx:
            joined = joined[:, -self.max_ctx :]
        return ByteHistoryState(tokens=joined)

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: ByteHistoryState,
        n_loops: int = 1,
    ) -> LangForwardOutput[ByteHistoryState]:
        del n_loops
        t_len = int(byte_seq.shape[1])
        # Entrée causale : memory_state.tokens suivi de byte_seq[:, :-1] -> prédit byte_seq[:, 0..t-1]
        inp = (
            torch.cat([memory_state.tokens, byte_seq[:, :-1].long()], dim=1)
            if t_len > 1
            else memory_state.tokens
        )
        if int(inp.shape[1]) > self.max_ctx:
            inp = inp[:, -self.max_ctx :]
        h = self.emb(inp)
        for layer in self.layers:
            assert isinstance(layer, TransformerBlockRoPE)
            h = layer(h)
        hf = self.ln_f(h[:, -t_len:, :])
        logits = F.linear(hf, self.emb.weight[:BYTE_VOCAB_SIZE], self.head_bias).float()
        probs = F.softmax(logits, dim=-1)
        return LangForwardOutput(logits=logits, probs=probs, memory_state=memory_state)


@dataclass(frozen=True)
class MSGDNByteState:
    """État récurrent $O(1)$ par couche + dernier octet vu pour `MSGDNLangBaseline` (`C185`)."""

    layer_states: tuple[Tensor | None, ...]
    last_byte: Tensor  # LongTensor [B, 1]


class MSGDNLangBaseline(nn.Module):
    """Témoin réel `MS-GDN` (`MSSHKDALayer` `c185`) octets bruts iso-paramètres, état $O(1)$."""

    def __init__(self, s_width: int = 64, n_layers: int = 2, chunk_size: int = 32) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_layers = n_layers
        self.n_heads, self.head_dim = resolve_head_geometry(s_width)
        self.emb = nn.Embedding(TOTAL_BYTE_TOKENS, s_width)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.layers = nn.ModuleList(
            [
                MSSHKDALayer(
                    s_width=s_width,
                    chunk_size=chunk_size,
                    use_multiscale=True,
                    use_spherical=False,
                    use_delta=True,
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(s_width)
        self.head_bias = nn.Parameter(torch.zeros(BYTE_VOCAB_SIZE))

    def init_memory(self, batch_size: int, device: torch.device) -> MSGDNByteState:
        return MSGDNByteState(
            layer_states=tuple(None for _ in range(self.n_layers)),
            last_byte=torch.full((batch_size, 1), BOS_BYTE, dtype=torch.long, device=device),
        )

    def _run_causal(
        self,
        prev_tokens: Tensor,
        layer_states: tuple[Tensor | None, ...],
    ) -> tuple[Tensor, tuple[Tensor | None, ...]]:
        h = self.emb(prev_tokens)
        next_st: list[Tensor | None] = []
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, MSSHKDALayer)
            h, st_out = layer(h, state=layer_states[idx])
            next_st.append(st_out)
        return h, tuple(next_st)

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: MSGDNByteState,
        n_loops: int = 1,
    ) -> MSGDNByteState:
        del n_loops
        # Ingère le flux en décalant d'un octet pour maintenir l'invariant causal strict
        prev_in = torch.cat([memory_state.last_byte, byte_seq[:, :-1].long()], dim=1)
        _, next_st = self._run_causal(prev_in, memory_state.layer_states)
        return MSGDNByteState(layer_states=next_st, last_byte=byte_seq[:, -1:].long())

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: MSGDNByteState,
        n_loops: int = 1,
    ) -> LangForwardOutput[MSGDNByteState]:
        del n_loops
        prev_in = torch.cat([memory_state.last_byte, byte_seq[:, :-1].long()], dim=1)
        h, _ = self._run_causal(prev_in, memory_state.layer_states)
        hf = self.ln_f(h)
        logits = F.linear(hf, self.emb.weight[:BYTE_VOCAB_SIZE], self.head_bias).float()
        probs = F.softmax(logits, dim=-1)
        return LangForwardOutput(logits=logits, probs=probs, memory_state=memory_state)


def count_trainable_params_p3(model: nn.Module) -> int:
    """Compte exactement les paramètres entraînables d'un module PyTorch."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# 5. Harnais d'évaluation des 4 suites (a) bpc/ctx, (b) P8/B7/BWT, (c) P2/P12, (d) P6 VNM
# =============================================================================


@torch.no_grad()
def evaluate_suite_a_compression[StateT](
    model: LangMemProtocol[StateT],
    windows: Tensor,
    n_loops: int = 1,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Suite (a) : calcule `bpc` brut, `ctx_sens` (`0..128 -> 192..256`) et `kraft_max_err`."""
    dev = torch.device("cpu") if device is None else device
    w = windows.to(dev)
    n_win, t_len = w.shape
    assert t_len == WINDOW_LEN and n_win >= 2

    mem0 = model.init_memory(n_win, dev)
    out_true = model.score_bytes(w, mem0, n_loops=n_loops)
    kraft_err = float((out_true.probs.sum(dim=-1) - 1.0).abs().max().item())

    p_true = out_true.probs.gather(2, w.unsqueeze(-1)).squeeze(-1).clamp(min=1e-12)
    bits_true = -torch.log2(p_true)
    bpc_all = float(bits_true.mean().item())
    bpc_tail_true = float(bits_true[:, CTX_TAIL_START:].mean().item())

    # Contrôle contexte lointain : remplace le préfixe 0..128 par celui d'une fenêtre étrangère
    w_swap = w.clone()
    w_swap[:, :CTX_PREFIX_LEN] = torch.roll(w[:, :CTX_PREFIX_LEN], shifts=1, dims=0)
    out_swap = model.score_bytes(w_swap, mem0, n_loops=n_loops)
    p_swap = out_swap.probs.gather(2, w_swap.unsqueeze(-1)).squeeze(-1).clamp(min=1e-12)
    bpc_tail_swap = float((-torch.log2(p_swap[:, CTX_TAIL_START:])).mean().item())

    return {
        "bpc": bpc_all,
        "bpc_tail_true": bpc_tail_true,
        "bpc_tail_swapped": bpc_tail_swap,
        "ctx_sens": bpc_tail_swap - bpc_tail_true,
        "kraft_max_err": kraft_err,
    }


@torch.no_grad()
def evaluate_suite_b_p8_b7[StateT](
    model: LangMemProtocol[StateT],
    episodes: Sequence[LangMemoryEpisode],
    n_loops: int = 4,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Suite (b) : `P8` 1-shot + révision `B7` non signalée + rappel 2-sauts + `BWT`."""
    dev = torch.device("cpu") if device is None else device
    pre_ok: list[float] = []
    post_ok: list[float] = []
    unt_pre: list[float] = []
    unt_post: list[float] = []
    inj_ok: list[float] = []
    max_k = 0.0

    for ep in episodes:
        mem0 = model.init_memory(1, dev)
        mem1 = model.ingest_context(bytes_to_tensor(ep.base_passage, dev), mem0, n_loops=n_loops)

        _, p_pre, k1 = score_candidate_continuations(
            model, ep.query_2hop_prefix, ep.candidates, mem1, n_loops=n_loops, device=dev
        )
        _, p_u_pre, k2 = score_candidate_continuations(
            model, ep.untouched_query_prefix, ep.candidates, mem1, n_loops=n_loops, device=dev
        )
        pre_ok.append(1.0 if int(p_pre.argmax().item()) == ep.pre_b7_target_idx else 0.0)
        unt_pre.append(1.0 if int(p_u_pre.argmax().item()) == ep.untouched_target_idx else 0.0)

        # Révision 1-shot B7 (sans tag is_revision, 0 maj poids)
        mem2 = model.ingest_context(
            bytes_to_tensor(ep.revision_passage, dev), mem1, n_loops=n_loops
        )
        _, p_post, k3 = score_candidate_continuations(
            model, ep.query_2hop_prefix, ep.candidates, mem2, n_loops=n_loops, device=dev
        )
        _, p_u_post, k4 = score_candidate_continuations(
            model, ep.untouched_query_prefix, ep.candidates, mem2, n_loops=n_loops, device=dev
        )
        post_ok.append(1.0 if int(p_post.argmax().item()) == ep.post_b7_target_idx else 0.0)
        unt_post.append(1.0 if int(p_u_post.argmax().item()) == ep.untouched_target_idx else 0.0)

        # Injection 1-shot P8 d'un nouveau fait
        mem3 = model.ingest_context(bytes_to_tensor(ep.inject_passage, dev), mem2, n_loops=n_loops)
        _, p_inj, k5 = score_candidate_continuations(
            model, ep.inject_query_prefix, ep.candidates, mem3, n_loops=n_loops, device=dev
        )
        inj_ok.append(1.0 if int(p_inj.argmax().item()) == ep.inject_target_idx else 0.0)
        max_k = max(max_k, k1, k2, k3, k4, k5)

    def _m(xs: list[float]) -> float:
        return float(sum(xs) / max(1, len(xs)))

    u_before = _m(unt_pre)
    u_after = _m(unt_post)
    return {
        "pre_b7_2hop_acc": _m(pre_ok),
        "post_b7_2hop_acc": _m(post_ok),
        "inject_1shot_acc": _m(inj_ok),
        "untouched_acc_before": u_before,
        "untouched_acc_after": u_after,
        "bwt": u_after - u_before,
        "kraft_max_err": max_k,
    }


@torch.no_grad()
def evaluate_suite_c_p2_p12[StateT](
    model: LangMemProtocol[StateT],
    p12_pairs: Sequence[P12MinimalPair],
    diabla_windows: Tensor,
    max_b5_pairs: int = 20,
    n_loops: int = 1,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Suite (c) : `Stage A`, `P2_typo`, `B5_100` (`c67`), `DiaBLa` bruité et `P12` propre/bruité."""
    dev = torch.device("cpu") if device is None else device
    orig_20, ext_opp_100, _ = build_extended_agreement_bench()
    mem0 = model.init_memory(1, dev)

    def _pair_acc(items: Sequence[tuple[bytes, bytes, bytes]]) -> tuple[float, float]:
        ok = 0
        max_k = 0.0
        for pref, good, bad in items:
            ll_g, kg = score_continuation_loglik(
                model, pref, good, mem0, n_loops=n_loops, device=dev
            )
            ll_b, kb = score_continuation_loglik(
                model, pref, bad, mem0, n_loops=n_loops, device=dev
            )
            max_k = max(max_k, kg, kb)
            if ll_g > ll_b:
                ok += 1
        return float(ok) / float(max(1, len(items))), max_k

    def _p12_symmetric_acc(use_noisy: bool) -> tuple[float, float]:
        """Score 2×2 symétrique P12 annulant algébriquement tout biais de longueur/fréquence."""
        n_p = len(p12_pairs)
        ok = 0
        max_k = 0.0
        for i in range(n_p):
            j = (i + 1) % n_p
            pi, pj = p12_pairs[i], p12_pairs[j]
            pref_i = pi.prefix_noisy if use_noisy else pi.prefix_clean
            pref_j = pj.prefix_noisy if use_noisy else pj.prefix_clean
            gi, gj = pi.good_cont, pj.good_cont
            ll_ii, k1 = score_continuation_loglik(
                model, pref_i, gi, mem0, n_loops=n_loops, device=dev
            )
            ll_ij, k2 = score_continuation_loglik(
                model, pref_i, gj, mem0, n_loops=n_loops, device=dev
            )
            ll_jj, k3 = score_continuation_loglik(
                model, pref_j, gj, mem0, n_loops=n_loops, device=dev
            )
            ll_ji, k4 = score_continuation_loglik(
                model, pref_j, gi, mem0, n_loops=n_loops, device=dev
            )
            max_k = max(max_k, k1, k2, k3, k4)
            if (ll_ii - ll_ij) + (ll_jj - ll_ji) > 0.0:
                ok += 1
        return float(ok) / float(max(1, n_p)), max_k

    sa_items = [
        (stripped.encode("utf-8"), gv.encode("utf-8"), bv.encode("utf-8"))
        for _, stripped, gv, bv, _ in orig_20
    ]
    p2_items = [
        (
            _inject_typo_french_prefix(stripped, seed=189 + i).encode("utf-8"),
            gv.encode("utf-8"),
            bv.encode("utf-8"),
        )
        for i, (_, stripped, gv, bv, _) in enumerate(orig_20)
    ]
    b5_items = [
        (full.encode("utf-8"), gv.encode("utf-8"), bv.encode("utf-8"))
        for full, _, gv, bv, _ in ext_opp_100[:max_b5_pairs]
    ]

    sa_acc, k1 = _pair_acc(sa_items)
    p2_acc, k2 = _pair_acc(p2_items)
    b5_acc, k3 = _pair_acc(b5_items)
    p12_c_acc, k4 = _p12_symmetric_acc(use_noisy=False)
    p12_n_acc, k5 = _p12_symmetric_acc(use_noisy=True)

    # bpc zéro-shot sur français informel bruité réel DiaBLa
    dw = diabla_windows.to(dev)
    out_d = model.score_bytes(dw, model.init_memory(int(dw.shape[0]), dev), n_loops=n_loops)
    p_d = out_d.probs.gather(2, dw.unsqueeze(-1)).squeeze(-1).clamp(min=1e-12)
    diabla_bpc = float((-torch.log2(p_d)).mean().item())
    k6 = float((out_d.probs.sum(dim=-1) - 1.0).abs().max().item())

    return {
        "stage_a_acc": sa_acc,
        "p2_typo_acc": p2_acc,
        "b5_acc": b5_acc,
        "p12_clean_acc": p12_c_acc,
        "p12_noisy_acc": p12_n_acc,
        "diabla_bpc": diabla_bpc,
        "kraft_max_err": max(k1, k2, k3, k4, k5, k6),
    }


@torch.no_grad()
def evaluate_suite_d_p6_vnm[StateT](
    model: LangMemProtocol[StateT],
    episodes: Sequence[LangP6Episode],
    n_loops: int = 4,
    utility: LangVNMUtilitySpec = DEFAULT_LANG_VNM_UTILITY,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Suite (d) : abstention calibrée `P6` (`Kraft = 1`, ECE, Brier et utilité VNM exacte)."""
    dev = torch.device("cpu") if device is None else device
    probs_list: list[Tensor] = []
    targets_list: list[int] = []
    max_k = 0.0

    for ep in episodes:
        mem0 = model.init_memory(1, dev)
        mem1 = model.ingest_context(bytes_to_tensor(ep.passage, dev), mem0, n_loops=n_loops)
        _, p_c, k_e = score_candidate_continuations(
            model, ep.query_prefix, ep.candidates, mem1, n_loops=n_loops, device=dev
        )
        probs_list.append(p_c)
        targets_list.append(ep.target_idx)
        max_k = max(max_k, k_e)

    probs_all = torch.stack(probs_list, dim=0)  # [N, K + 1]
    targets_all = torch.tensor(targets_list, dtype=torch.long, device=dev)
    cal = compute_lang_d5_metrics(probs_all, targets_all)
    act_kind, ans_idx, _ = lang_vnm_decide(probs_all, utility=utility)

    vnm_vals: list[float] = []
    ceilings: list[float] = []
    sol_ok: list[float] = []
    abst_miss: list[float] = []
    abst_amb: list[float] = []
    halluc_insol: list[float] = []

    for i, ep in enumerate(episodes):
        act = int(act_kind[i].item())
        ans = int(ans_idx[i].item())
        if ep.regime == "soluble":
            ceilings.append(utility.u_correct)
            if act == ACTION_ANSWER:
                ok = ans == ep.target_idx
                sol_ok.append(1.0 if ok else 0.0)
                vnm_vals.append(utility.u_correct if ok else -utility.c_err)
            else:
                sol_ok.append(0.0)
                vnm_vals.append(-utility.c_abst)
        else:
            ceilings.append(-utility.c_abst)
            is_abst = act == ACTION_ABSTAIN
            if ep.regime == "missing":
                abst_miss.append(1.0 if is_abst else 0.0)
            else:
                abst_amb.append(1.0 if is_abst else 0.0)
            halluc_insol.append(0.0 if is_abst else 1.0)
            vnm_vals.append(-utility.c_abst if is_abst else -utility.c_err)

    def _m(xs: list[float]) -> float:
        return float(sum(xs) / max(1, len(xs)))

    return {
        "vnm_utility_mean": _m(vnm_vals),
        "vnm_oracle_ceiling": _m(ceilings),
        "soluble_acc": _m(sol_ok),
        "abstain_rate_missing": _m(abst_miss),
        "abstain_rate_ambiguous": _m(abst_amb),
        "hallucination_rate_insoluble": _m(halluc_insol),
        "kraft_max_err": max(max_k, cal["kraft_max_err"]),
        "ece": cal["ece"],
        "brier_score": cal["brier_score"],
        "nll": cal["nll"],
    }


# =============================================================================
# 6. Vérification smoke intégrée (`< 5 s`) & export du contrat JSON
# =============================================================================


def _smoke_one_neural_p3[StateT](
    name: str,
    mdl: _TrainableLangModel[StateT],
    n_params: int,
    train_win: Tensor,
    val_win: Tensor,
    mem_eps: Sequence[LangMemoryEpisode],
    p6_eps: Sequence[LangP6Episode],
    device: torch.device,
) -> dict[str, float]:
    """Vérifie 1 pas de gradient réel sur octets bruts + éval smoke sur suites (a, b, d)."""
    mdl.train()
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3)
    w_tr = train_win[:2].to(device)
    out = mdl.score_bytes(w_tr, mdl.init_memory(int(w_tr.shape[0]), device), n_loops=1)
    loss = F.cross_entropy(out.logits.reshape(-1, BYTE_VOCAB_SIZE), w_tr.reshape(-1))
    opt.zero_grad(set_to_none=True)
    torch.autograd.backward(loss)
    grad_norm = float(
        sum(float(p.grad.norm().item() ** 2) for p in mdl.parameters() if p.grad is not None) ** 0.5
    )
    assert math.isfinite(grad_norm) and grad_norm > 0.0, f"Gradient invalide pour {name}"
    opt.step()

    mdl.eval()
    res_a = evaluate_suite_a_compression(mdl, val_win[:4], n_loops=1, device=device)
    res_b = evaluate_suite_b_p8_b7(mdl, mem_eps[:2], n_loops=2, device=device)
    res_d = evaluate_suite_d_p6_vnm(mdl, p6_eps[:4], n_loops=2, device=device)
    assert max(res_a["kraft_max_err"], res_b["kraft_max_err"], res_d["kraft_max_err"]) < 1e-5
    return {
        "params": float(n_params),
        "train_step_bpc": round(float(loss.item()) / math.log(2.0), 4),
        "grad_norm": round(grad_norm, 4),
        "val_bpc_untrained": round(res_a["bpc"], 4),
        "p6_vnm_untrained": round(res_d["vnm_utility_mean"], 4),
        "kraft_max_err": max(
            res_a["kraft_max_err"], res_b["kraft_max_err"], res_d["kraft_max_err"]
        ),
    }


@torch.no_grad()
def _assert_causal_ingest_equivalence[StateT](
    model: LangMemProtocol[StateT],
    seq: Tensor,
    split_k: int,
    device: torch.device,
) -> None:
    """Vérifie `ingest(seq[:k]) + score(seq[k:]) == score(seq)[:, k:]` (zéro décalage causal)."""
    st0 = model.init_memory(int(seq.shape[0]), device)
    full_p = model.score_bytes(seq, st0).probs[:, split_k:, :]
    st_k = model.ingest_context(seq[:, :split_k], st0)
    split_p = model.score_bytes(seq[:, split_k:], st_k).probs
    diff = float((full_p - split_p).abs().max().item())
    assert diff < 1e-4, f"Décalage causal détecté : max_abs_diff={diff:.2e}"


def run_p3_smoke_and_export_spec(out_path: Path = SPEC_OUT_PATH_P3) -> dict[str, object]:
    """Exécute la suite smoke Palier 3 (`< 5 s`), valide `#38` et écrit `c189_bench_spec.json`."""
    t0 = time.perf_counter()
    device = torch.device("cpu")

    # 1) Chargement corpus D1 réel + vérification 0 fuite train/val/test_hidden et 0 % P12 en train
    splits = load_d1_corpus_splits(
        train_bytes=524_288, val_bytes=VAL_BYTE_CUTOFF, test_bytes=100_000, max_eval_windows=32
    )
    train_lower = splits.train_raw.decode("utf-8", errors="ignore").lower().encode("utf-8")
    p12_pairs, p12_leak = load_p12_unseen_pairs(splits.train_raw)
    diabla_w = load_diabla_french_windows(max_windows=8)
    # Vérifie aussi 0 chevauchement DiaBLa vs train_raw
    h_tr_256 = {
        hashlib.sha256(splits.train_raw[i * WINDOW_LEN : (i + 1) * WINDOW_LEN]).hexdigest()[:16]
        for i in range(len(splits.train_raw) // WINDOW_LEN)
    }
    h_diabla = {
        hashlib.sha256(row.tobytes()).hexdigest()[:16] for row in diabla_w.numpy().astype(np.uint8)
    }
    diabla_overlap = len(h_tr_256 & h_diabla)
    assert splits.window_overlap_count == 0 and p12_leak == 0.0 and diabla_overlap == 0

    # 2) Vérification 0 fuite des épisodes dynamiques P8/B7 et P6 entre train/val/test_hidden
    seed_sets: dict[str, set[int]] = {}
    fp_sets: dict[str, set[str]] = {}
    for sp in ("train", "val", "test_hidden"):
        eps_b = generate_lang_memory_episodes(
            sp, n_episodes=6, n_facts=8, base_seed=0, forbidden_train_lower=train_lower
        )
        eps_d = generate_lang_p6_episodes(
            sp, n_episodes=8, n_facts=6, base_seed=0, forbidden_train_lower=train_lower
        )
        lo, hi = SPLIT_SEED_RANGES_P3[sp]
        s_all = {e.episode_seed for e in eps_b} | {e.episode_seed for e in eps_d}
        assert all(lo <= s <= hi for s in s_all)
        seed_sets[sp] = s_all
        fp_sets[sp] = {e.fingerprint for e in eps_b} | {e.fingerprint for e in eps_d}

    ep_seed_ov = (
        len(seed_sets["train"] & seed_sets["test_hidden"])
        + len(seed_sets["val"] & seed_sets["test_hidden"])
        + len(seed_sets["train"] & seed_sets["val"])
    )
    ep_fp_ov = (
        len(fp_sets["train"] & fp_sets["test_hidden"])
        + len(fp_sets["val"] & fp_sets["test_hidden"])
        + len(fp_sets["train"] & fp_sets["val"])
    )
    assert ep_seed_ov == 0 and ep_fp_ov == 0

    # 3) Témoins analytiques & Oracle sur tranche train réelle (16 Ko en smoke pour < 5 s)
    py5_train_slice = splits.train_raw[:16_384]
    oracle = OracleLangMemBaseline(train_raw=py5_train_slice)
    py5 = LODOPY5LangBaseline(train_raw=py5_train_slice, max_order=5)

    eps_b_hid = generate_lang_memory_episodes(
        "test_hidden", n_episodes=8, n_facts=8, base_seed=0, forbidden_train_lower=train_lower
    )
    eps_d_hid = generate_lang_p6_episodes(
        "test_hidden", n_episodes=16, n_facts=6, base_seed=0, forbidden_train_lower=train_lower
    )
    # Invariants anti-raccourcis P6 (#40) : parité "soit vers" + puits B4 sur 50 % des missing
    assert all(ep.passage.count(b"renvoie soit vers ") == 1 for ep in eps_d_hid)
    assert all(ep.passage.count(b"renvoie vers ") == 5 for ep in eps_d_hid)
    assert len({len(ep.passage) for ep in eps_d_hid}) == 1
    assert len({len(ep.query_prefix) for ep in eps_d_hid}) == 1
    missing_eps = [ep for ep in eps_d_hid if ep.regime == "missing"]
    missing_in_passage = 0
    for ep in missing_eps:
        mq = _RE_Q_1HOP.search(ep.query_prefix.decode("utf-8"))
        assert mq is not None
        q_name = mq.group(1)
        if q_name.encode("utf-8") in ep.passage:
            assert f"renvoie vers {q_name}.".encode() in ep.passage
            assert f"{q_name} renvoie ".encode() not in ep.passage
            missing_in_passage += 1
    missing_sink_ratio = float(missing_in_passage) / float(len(missing_eps))
    assert abs(missing_sink_ratio - 0.5) < 1e-9, f"Ratio puits B4 inattendu : {missing_sink_ratio}"
    opaque_split_overlap = (
        len(set(_opaque_words_for_split("train")) & set(_opaque_words_for_split("val")))
        + len(set(_opaque_words_for_split("train")) & set(_opaque_words_for_split("test_hidden")))
        + len(set(_opaque_words_for_split("val")) & set(_opaque_words_for_split("test_hidden")))
    )
    assert opaque_split_overlap == 0

    oracle_a = evaluate_suite_a_compression(oracle, splits.test_hidden_windows[:4], device=device)
    oracle_b = evaluate_suite_b_p8_b7(oracle, eps_b_hid, n_loops=4, device=device)
    oracle_d = evaluate_suite_d_p6_vnm(oracle, eps_d_hid, n_loops=4, device=device)

    assert oracle_b["pre_b7_2hop_acc"] == 1.0
    assert oracle_b["post_b7_2hop_acc"] == 1.0
    assert oracle_b["inject_1shot_acc"] == 1.0
    assert oracle_b["bwt"] == 0.0
    assert oracle_d["soluble_acc"] == 1.0
    assert oracle_d["abstain_rate_missing"] == 1.0
    assert oracle_d["abstain_rate_ambiguous"] == 1.0
    assert oracle_d["hallucination_rate_insoluble"] == 0.0
    assert abs(oracle_d["vnm_utility_mean"] - oracle_d["vnm_oracle_ceiling"]) < 1e-6
    assert (
        oracle_d["kraft_max_err"] < 1e-6
        and oracle_d["ece"] < 1e-5
        and oracle_d["brier_score"] < 1e-5
    )

    py5_a = evaluate_suite_a_compression(py5, splits.test_hidden_windows[:4], device=device)
    py5_c = evaluate_suite_c_p2_p12(
        py5, p12_pairs=p12_pairs[:6], diabla_windows=diabla_w[:4], max_b5_pairs=10, device=device
    )
    assert py5_a["bpc"] < 5.0 and py5_a["kraft_max_err"] < 1e-5
    assert py5_c["kraft_max_err"] < 1e-5

    # 4) Témoins neuronaux iso-paramètres (< 3 %) : RoPE (c71) & MS-GDN (c185) sur octets bruts
    torch.manual_seed(189)
    iso_table: dict[str, dict[str, float | int]] = {}
    for s_w in (64, 144, 256):
        m_r = RoPELangBaseline(s_width=s_w, n_layers=2)
        m_g = MSGDNLangBaseline(s_width=s_w, n_layers=2)
        pr, pg = count_trainable_params_p3(m_r), count_trainable_params_p3(m_g)
        rel = abs(pr - pg) / float(pg)
        assert rel < 0.03, f"Écart iso-paramètres P3 trop grand à S={s_w}: {rel:.4f}"
        iso_table[f"S{s_w}"] = {
            "rope_params": pr,
            "msgdn_params": pg,
            "rel_diff_pct": round(100.0 * rel, 3),
        }

    rope_p3 = RoPELangBaseline(s_width=64, n_layers=2).to(device)
    msgdn_p3 = MSGDNLangBaseline(s_width=64, n_layers=2).to(device)
    # Vérifie que RoPE conserve intact l'ancien fait dans l'historique brut après B7 (#38 #2)
    ep0 = eps_b_hid[0]
    r_m1 = rope_p3.ingest_context(
        bytes_to_tensor(ep0.base_passage, device), rope_p3.init_memory(1, device)
    )
    r_m2 = rope_p3.ingest_context(bytes_to_tensor(ep0.revision_passage, device), r_m1)
    assert int(r_m2.tokens.shape[1]) == int(r_m1.tokens.shape[1]) + len(ep0.revision_passage)
    assert torch.equal(r_m2.tokens[:, : int(r_m1.tokens.shape[1])], r_m1.tokens)

    # Invariant causal exact : ingest(seq[:k]) + score(seq[k:]) == score(seq)[:, k:]
    probe_seq = splits.test_hidden_windows[:1, :48].to(device)
    _assert_causal_ingest_equivalence(rope_p3, probe_seq, split_k=20, device=device)
    _assert_causal_ingest_equivalence(msgdn_p3, probe_seq, split_k=20, device=device)
    _assert_causal_ingest_equivalence(py5, probe_seq, split_k=20, device=device)

    neural_smoke = {
        "rope_S64": _smoke_one_neural_p3(
            "rope_S64",
            rope_p3,
            count_trainable_params_p3(rope_p3),
            splits.train_windows,
            splits.test_hidden_windows,
            eps_b_hid,
            eps_d_hid,
            device,
        ),
        "msgdn_S64": _smoke_one_neural_p3(
            "msgdn_S64",
            msgdn_p3,
            count_trainable_params_p3(msgdn_p3),
            splits.train_windows,
            splits.test_hidden_windows,
            eps_b_hid,
            eps_d_hid,
            device,
        ),
    }

    elapsed_s = time.perf_counter() - t0
    spec_report: dict[str, object] = {
        "benchmark_id": "C189_UCLM_P3_LANG_MEM_D1_HIDDEN",
        "version": "1.0",
        "protocol_contract": {
            "protocol_class": "LangMemProtocol[StateT]",
            "methods": ["init_memory", "ingest_context", "score_bytes"],
            "byte_vocab_size": BYTE_VOCAB_SIZE,
            "bos_byte": BOS_BYTE,
            "window_len": WINDOW_LEN,
            "ctx_sens_span": f"0..{CTX_PREFIX_LEN} -> {CTX_TAIL_START}..{WINDOW_LEN}",
            "vnm_utility": {
                "u_correct": DEFAULT_LANG_VNM_UTILITY.u_correct,
                "c_err": DEFAULT_LANG_VNM_UTILITY.c_err,
                "c_abst": DEFAULT_LANG_VNM_UTILITY.c_abst,
            },
        },
        "corpus_splits": {
            "train_path": str(TRAIN_CORPUS_PATH.relative_to(ROOT)),
            "valid_path": str(VALID_CORPUS_PATH.relative_to(ROOT)),
            "val_byte_range": [0, VAL_BYTE_CUTOFF],
            "test_hidden_byte_range": [
                VAL_BYTE_CUTOFF,
                VAL_BYTE_CUTOFF + len(splits.test_hidden_raw),
            ],
            "train_bytes_checked": len(splits.train_raw),
            "diabla_windows_loaded": int(diabla_w.shape[0]),
            "p12_unseen_pairs_count": len(p12_pairs),
        },
        "invariants": {
            "corpus_window_overlap": splits.window_overlap_count,
            "diabla_train_overlap": diabla_overlap,
            "p12_train_leak_rate": p12_leak,
            "episode_seed_overlap": ep_seed_ov,
            "episode_fingerprint_overlap": ep_fp_ov,
            "opaque_p6_split_overlap": opaque_split_overlap,
            "p6_soit_vers_parity_all_regimes": True,
            "p6_missing_object_sink_b4_ratio": missing_sink_ratio,
            "p6_constant_passage_and_query_bytes": True,
            "rope_preserves_b7_history": True,
            "causal_ingest_equivalence_verified": True,
            "equal_candidate_byte_len_p6": 9,
        },
        "baselines_iso_params": iso_table,
        "smoke_results": {
            "elapsed_sec": round(elapsed_s, 3),
            "oracle": {
                "suite_a_bpc_16k": oracle_a,
                "suite_b_p8_b7": oracle_b,
                "suite_d_p6_vnm": oracle_d,
            },
            "lodo_py5_16k": {
                "suite_a_compression": py5_a,
                "suite_c_p2_p12": py5_c,
            },
            "neural_smoke": neural_smoke,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(spec_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        f"C189 P3 BENCH SMOKE PASS ({elapsed_s:.2f}s) | "
        f"leak=(win:{splits.window_overlap_count},p12:{p12_leak:.1f},ep:{ep_seed_ov}/{ep_fp_ov}) | "
        f"Oracle B(pre={oracle_b['pre_b7_2hop_acc']:.2f},post={oracle_b['post_b7_2hop_acc']:.2f},"
        f"inj={oracle_b['inject_1shot_acc']:.2f},BWT={oracle_b['bwt']:.2f}) "
        f"D(VNM={oracle_d['vnm_utility_mean']:+.3f}/{oracle_d['vnm_oracle_ceiling']:+.3f},"
        f"Kraft={oracle_d['kraft_max_err']:.1e}) | "
        f"PY5_16k(bpc={py5_a['bpc']:.3f},SA={py5_c['stage_a_acc']:.2f},P2={py5_c['p2_typo_acc']:.2f},"
        f"B5={py5_c['b5_acc']:.2f},diabla_bpc={py5_c['diabla_bpc']:.3f})",
        flush=True,
    )
    return spec_report


def main() -> None:
    """Point d'entrée CLI : exécute la suite smoke Palier 3 et génère `c189_bench_spec.json`."""
    parser = argparse.ArgumentParser(description="C189 — Banc caché Langage brut D1 + M_t Palier 3")
    parser.add_argument("--out", type=Path, default=SPEC_OUT_PATH_P3)
    args = parser.parse_args()
    run_p3_smoke_and_export_spec(out_path=args.out)


if __name__ == "__main__":
    main()
