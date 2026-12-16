"""C187 — Banc dynamique caché `UCLM` (Palier 1 : Cœur bouclé `R` × Mémoire vivante `M_t`).

Banc anti-benchmax (`AGENTS.md` #4) générant à la volée des systèmes de règles relationnelles
non commutatifs sur des codes d'entités tirés aléatoirement à chaque épisode (zéro benchmark
fermé, graines `train` / `val` / `test_hidden` strictement disjointes par sel cryptographique).

Couvre les 4 exigences du Palier 1 (`docs/MODEL.md`, `docs/ROADMAP.md` §3) :
1. **T1 — Composition multi-sauts & extrapolation en profondeur `R` (`P4`, brisant `B4`)** :
   - Entraînement sur `hop ∈ {1, 2, 3}`, évaluation cachée OOD sur `hop ∈ {4, 5, 6}` à poids gelés
     en faisant varier le budget de boucle `R ∈ {1, 2, 4, 8}`.
   - Format de requête strictement identique pour `hop = 1..6` (aucun indice de profondeur).
   - Paires antisymétriques simultanées `R(A, B) ≠ R(B, A)` et compositions non commutatives
     `r_1 ∘ r_2 ≠ r_2 ∘ r_1` sur graphes à degrés équilibrés.
2. **T2 — Injection 1-shot (`P8`) & Révision locale `B7` sans oubli (`R2`)** :
   - Révision 1-shot en milieu de chaîne (ex. 2e saut sur 4) et injection 1-shot sans mise à jour
     des poids `theta`, composition 0-shot, mesure `BWT` sur chaînes voisines non touchées, et
     balayage de capacité mémoire `N ∈ {16, 64, 128}` (en conservant l'ancien fait dans l'historique
     séquentiel des témoins `RoPE` / `MS-GDN`).
3. **T3 — Perturbation de clé `P2` & Décision VNM calibrée `P6` / `IG` (`D5`)** :
   - Perturbations de surface zéro-shot (`1` substitution ou transposition adjacente sur code MDS
     `[4, 2, 3]_16` randomisé par épisode) ; requêtes insolubles indistinguables en surface
     (`missing_link` résoluble par vraie boucle interactive `a_ask` vs `ambiguous_chimera`
     équidistante entre deux branches divergentes → `a_∅` optimal).
   - Utilité VNM exacte (`+1`, `-C_err`, `-C_abst`, `-c_ask`) sans seuil magique et calibration `D5`
     (`Kraft = 1`, ECE, Brier, NLL).
4. **Témoins réels iso-paramètres & contrat commun `UCLMProtocol`** :
   - `OracleUCLMBaseline` (plafond théorique respectant strictement `R` et `M_t`),
   - `RandomMajorityUCLMBaseline` (`random` et `majority`, plancher anti-raccourci),
   - `RoPEUCLMBaseline` (réutilise `TransformerBlockRoPE` de `c71`, sans boucle ni mémoire externe),
   - `MSGDNUCLMBaseline` (réutilise `MSSHKDALayer` de `c185` en mode `MS-GDN`, état $O(1)$).

Vérification smoke intégrée & export du contrat JSON :
    uv run --project oracle python -u oracle/c187_uclm_bench.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Iterator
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

from oracle.c71_d1_arch_state_tracking import TransformerBlockRoPE
from oracle.c185_msshkda import MSSHKDALayer, resolve_head_geometry

# =============================================================================
# 1. Vocabulaire canonique, arithmétique GF(16) MDS et contrats de données
# =============================================================================

PAD_TOK = 0
BOS_TOK = 1
FACT_TOK = 2
STEP_TOK = 3
HALT_TOK = 4
QUERY_TOK = 5
SEP_TOK = 6
UNK_TOK = 7

SYMBOL_OFFSET = 8
SYMBOL_VOCAB_SIZE = 16
VOCAB_SIZE = SYMBOL_OFFSET + SYMBOL_VOCAB_SIZE  # 24 jetons au total
CODE_LEN = 4

# Format sérialisé fixe pour chaque fait et chaque requête (indépendant de hop et du régime)
# Fait   : [FACT_TOK, *u(4), *op(4), STEP_TOK|HALT_TOK, *v(4), *next_op(4)] -> 18 jetons
# Requête: [QUERY_TOK, *s0(4), *op0(4)]                                      -> 9 jetons
FACT_TOKEN_LEN = 1 + 2 * CODE_LEN + 1 + 2 * CODE_LEN  # 18
QUERY_TOKEN_LEN = 1 + 2 * CODE_LEN  # 9

ACTION_ANSWER = 0
ACTION_ABSTAIN = 1
ACTION_ASK = 2

DEFAULT_N_ENTITIES = 32
DEFAULT_LOOP_BUDGETS: tuple[int, ...] = (1, 2, 4, 8)
DEFAULT_CAPACITIES: tuple[int, ...] = (16, 64, 128)
SPEC_OUT_PATH = ROOT / "experiments" / "research" / "results" / "c187_bench_spec.json"

# Plages de graines et sels cryptographiques strictement disjoints par partition
SPLIT_SEED_RANGES: dict[str, tuple[int, int]] = {
    "train": (10_000, 199_999),
    "val": (200_000, 499_999),
    "test_hidden": (900_000, 1_999_999),
}
_SPLIT_SALTS: dict[str, bytes] = {
    "train": b"c187_uclm_split_train_v1",
    "val": b"c187_uclm_split_val_v1",
    "test_hidden": b"c187_uclm_split_test_hidden_v1",
}


def _build_gf16_mul_table() -> tuple[tuple[int, ...], ...]:
    """Construit la table de multiplication exacte de GF(16) modulo x^4 + x + 1 (0x13)."""
    rows: list[tuple[int, ...]] = []
    for a in range(16):
        row: list[int] = []
        for b in range(16):
            prod = 0
            aa, bb = a, b
            for _ in range(4):
                if bb & 1:
                    prod ^= aa
                hi = aa & 0x8
                aa = (aa << 1) & 0xF
                if hi:
                    aa ^= 0x3  # x^4 == x + 1
                bb >>= 1
            row.append(prod)
        rows.append(tuple(row))
    return tuple(rows)


_GF16_MUL: tuple[tuple[int, ...], ...] = _build_gf16_mul_table()
_GF16_ALPHA = 2  # élément primitif x ; inverse = 9 (x^3 + 1)
_GF16_VALID_GAMMAS: tuple[int, ...] = tuple(g for g in range(16) if g not in (0, 1, 9))


@dataclass(frozen=True)
class VNMUtilitySpec:
    """Matrice d'utilité Von Neumann–Morgenstern exacte (`MODEL.md` §3, zéro seuil magique).

    Garantit trois régions optimales strictement non vides :
      - `ANSWER` optimal sur soluble (`+1.00`) ;
      - `ASK` optimal sur maillon manquant (`-c_ask + u_correct = +0.65 > -c_abst = -0.25`) ;
      - `ABSTAIN` optimal sur ambiguïté 50/50 (`-0.25 > 0.5*1 - 0.5*2 = -0.50` et `> -0.60`).
    """

    u_correct: float = 1.0
    c_err: float = 2.0
    c_abst: float = 0.25
    c_ask: float = 0.35


DEFAULT_VNM_UTILITY = VNMUtilitySpec()


@dataclass(frozen=True)
class FactBatch:
    """Lot homogène de faits `(u, op) -> (v, next_op, is_terminal)` sans balise de révision."""

    key_codes: Tensor  # LongTensor [B, N, 2, CODE_LEN]
    val_codes: Tensor  # LongTensor [B, N, 2, CODE_LEN]
    is_terminal: Tensor  # BoolTensor [B, N]
    valid_mask: Tensor  # BoolTensor [B, N]
    tokens: Tensor  # LongTensor [B, N, FACT_TOKEN_LEN]

    def to(self, device: torch.device) -> FactBatch:
        """Déplace tous les tenseurs du lot sur `device`."""
        return FactBatch(
            key_codes=self.key_codes.to(device),
            val_codes=self.val_codes.to(device),
            is_terminal=self.is_terminal.to(device),
            valid_mask=self.valid_mask.to(device),
            tokens=self.tokens.to(device),
        )

    def select_indices(self, indices: Tensor) -> FactBatch:
        """Extrait un sous-lot selon les indices de batch `indices` (`LongTensor [K]`)."""
        return FactBatch(
            key_codes=self.key_codes.index_select(0, indices),
            val_codes=self.val_codes.index_select(0, indices),
            is_terminal=self.is_terminal.index_select(0, indices),
            valid_mask=self.valid_mask.index_select(0, indices),
            tokens=self.tokens.index_select(0, indices),
        )


@dataclass(frozen=True)
class UCLMForwardOutput[StateT]:
    """Sortie complète d'une passe `forward` conforme `D5` (`Kraft = 1`)."""

    logits: Tensor  # FloatTensor [B, E + 2]
    probs: Tensor  # FloatTensor [B, E + 2], somme == 1.0 exactement
    stop_probs: Tensor  # FloatTensor [B, R], somme == 1.0 exactement
    expected_steps: Tensor  # FloatTensor [B]
    memory_state: StateT


@dataclass(frozen=True)
class UCLMDecision:
    """Décision VNM exacte dérivée uniquement de la croyance normalisée `probs`."""

    action_kind: Tensor  # LongTensor [B] dans {ACTION_ANSWER, ACTION_ABSTAIN, ACTION_ASK}
    answer_idx: Tensor  # LongTensor [B] dans [0, E)
    expected_utility: Tensor  # FloatTensor [B]
    probs: Tensor  # FloatTensor [B, E + 2]


@dataclass(frozen=True)
class UCLMEpisodeBatch:
    """Lot d'épisodes dynamiques cachés `C187` (`T1`, `T2`, `T3`) sans fuite train/test."""

    split: str
    suite: str
    episode_seeds: tuple[int, ...]
    fingerprints: tuple[str, ...]
    n_entities: int
    n_facts: int
    candidate_codes: Tensor  # LongTensor [B, E, CODE_LEN] (ordre permuté par épisode)
    base_facts: FactBatch
    query_codes: Tensor  # LongTensor [B, 2, CODE_LEN]
    query_tokens: Tensor  # LongTensor [B, QUERY_TOKEN_LEN]
    target_class: Tensor  # LongTensor [B] : [0..E-1] soluble, E=MISSING, E+1=AMBIGUOUS
    true_hop: Tensor  # LongTensor [B] : profondeur exacte 1..6 (0 si ambigu en tête)
    query_regime: tuple[str, ...]
    # Paire antisymétrique B4 simultanée (T1)
    b4_partner_codes: Tensor | None = None
    b4_partner_tokens: Tensor | None = None
    b4_partner_target: Tensor | None = None
    # Révision B7 / injection 1-shot + sonde BWT (T2)
    revision_facts: FactBatch | None = None
    post_revision_target: Tensor | None = None
    untouched_query_codes: Tensor | None = None
    untouched_query_tokens: Tensor | None = None
    untouched_target: Tensor | None = None
    # Boucle interactive a_ask (T3)
    ask_reveal_facts: FactBatch | None = None
    post_ask_target: Tensor | None = None

    @property
    def batch_size(self) -> int:
        """Retourne la taille de lot `B`."""
        return int(self.candidate_codes.shape[0])

    def to(self, device: torch.device) -> UCLMEpisodeBatch:
        """Déplace tous les tenseurs de l'épisode sur `device`."""
        return UCLMEpisodeBatch(
            split=self.split,
            suite=self.suite,
            episode_seeds=self.episode_seeds,
            fingerprints=self.fingerprints,
            n_entities=self.n_entities,
            n_facts=self.n_facts,
            candidate_codes=self.candidate_codes.to(device),
            base_facts=self.base_facts.to(device),
            query_codes=self.query_codes.to(device),
            query_tokens=self.query_tokens.to(device),
            target_class=self.target_class.to(device),
            true_hop=self.true_hop.to(device),
            query_regime=self.query_regime,
            b4_partner_codes=(
                None if self.b4_partner_codes is None else self.b4_partner_codes.to(device)
            ),
            b4_partner_tokens=(
                None if self.b4_partner_tokens is None else self.b4_partner_tokens.to(device)
            ),
            b4_partner_target=(
                None if self.b4_partner_target is None else self.b4_partner_target.to(device)
            ),
            revision_facts=(
                None if self.revision_facts is None else self.revision_facts.to(device)
            ),
            post_revision_target=(
                None if self.post_revision_target is None else self.post_revision_target.to(device)
            ),
            untouched_query_codes=(
                None
                if self.untouched_query_codes is None
                else self.untouched_query_codes.to(device)
            ),
            untouched_query_tokens=(
                None
                if self.untouched_query_tokens is None
                else self.untouched_query_tokens.to(device)
            ),
            untouched_target=(
                None if self.untouched_target is None else self.untouched_target.to(device)
            ),
            ask_reveal_facts=(
                None if self.ask_reveal_facts is None else self.ask_reveal_facts.to(device)
            ),
            post_ask_target=(
                None if self.post_ask_target is None else self.post_ask_target.to(device)
            ),
        )


class UCLMProtocol[StateT](Protocol):
    """Contrat d'interface commun implémenté par `C187` (`UCLM`) et tous les témoins réels."""

    def init_memory(self, batch_size: int, device: torch.device) -> StateT:
        """Initialise une mémoire vivante vide `M_0` pour `batch_size` épisodes."""
        ...

    def step_memory(self, memory_state: StateT, facts: FactBatch) -> StateT:
        """Ingère `facts` dans `M_t` en 1 passe sans mise à jour des poids `theta`."""
        ...

    def revise_memory(self, memory_state: StateT, facts: FactBatch) -> StateT:
        """Applique une révision locale `B7` sur `M_t` (1 exemple, sans oubli `BWT ≈ 0`)."""
        ...

    def forward(
        self,
        query_codes: Tensor,
        query_tokens: Tensor,
        candidate_codes: Tensor,
        memory_state: StateT,
        n_loops: int = 4,
    ) -> UCLMForwardOutput[StateT]:
        """Exécute jusqu'à `n_loops` (`R`) itérations latentes sur `M_t` et retourne la croyance `D5`."""
        ...

    def decide(
        self,
        output: UCLMForwardOutput[StateT],
        utility: VNMUtilitySpec = DEFAULT_VNM_UTILITY,
    ) -> UCLMDecision:
        """Sélectionne l'action VNM exacte (`ANSWER`, `ABSTAIN`, `ASK`) depuis `output.probs`."""
        ...


class _TrainableUCLM[StateT](UCLMProtocol[StateT], Protocol):
    """Sous-protocole interne pour les témoins PyTorch entraînables dans la sonde smoke."""

    def train(self, mode: bool = True) -> nn.Module: ...

    def eval(self) -> nn.Module: ...

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]: ...


@dataclass(frozen=True)
class T1EvalReport:
    """Rapport structuré typé de la suite `T1_id` ou `T1_ood`."""

    suite: str
    split: str
    n_episodes: int
    n_facts: int
    by_r: dict[str, dict[str, float]]
    extrapolation_gain_r: float

    def to_dict(self) -> dict[str, object]:
        """Sérialise le rapport en dictionnaire JSON."""
        return {
            "suite": self.suite,
            "split": self.split,
            "n_episodes": self.n_episodes,
            "n_facts": self.n_facts,
            "by_R": self.by_r,
            "extrapolation_gain_R": self.extrapolation_gain_r,
        }


@dataclass(frozen=True)
class ArenaEvalReport:
    """Rapport structuré typé de l'arène complète `T1_id`, `T1_ood`, `T2_b7`, `T3_p2_vnm`."""

    t1_id: T1EvalReport
    t1_ood: T1EvalReport
    t2_b7: dict[str, dict[str, float]]
    t3_p2_vnm: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        """Sérialise l'arène complète en dictionnaire JSON."""
        return {
            "T1_id": self.t1_id.to_dict(),
            "T1_ood": self.t1_ood.to_dict(),
            "T2_b7": self.t2_b7,
            "T3_p2_vnm": self.t3_p2_vnm,
        }


# =============================================================================
# 2. Décision VNM exacte & métriques de calibration D5 (zéro seuil magique)
# =============================================================================


def vnm_decide_from_belief(
    probs: Tensor,
    utility: VNMUtilitySpec = DEFAULT_VNM_UTILITY,
    allow_ask: bool = True,
) -> UCLMDecision:
    """Calcule la décision VNM optimale exacte à 1 pas de Bellman sur le simplexe `E + 2`.

    Entrée `probs` : `[B, E + 2]` normalisée (`Kraft = 1`), où :
      - `probs[:, :E]` = probabilités des `E` candidats solubles immédiatement ;
      - `probs[:, E]` = `p_ask` (probabilité d'un maillon manquant résoluble par `a_ask`) ;
      - `probs[:, E + 1]` = `p_amb` (probabilité d'ambiguïté irrésoluble).

    Garantit qu'aucun seuil ad hoc n'est utilisé : les frontières entre `ANSWER`, `ABSTAIN`
    et `ASK` découlent algébriquement de `utility`.
    """
    p = probs.float()
    n_ent = int(p.shape[-1]) - 2
    assert n_ent >= 1, f"Simplexe invalide : shape={tuple(p.shape)}"

    p_cand = p[:, :n_ent]
    p_ask = p[:, n_ent]
    p_max, best_idx = p_cand.max(dim=-1)

    # Utilité espérée des 3 familles d'actions :
    # 1) ANSWER(j*) : p_max * u_correct - (1 - p_max) * c_err
    u_ans = p_max * utility.u_correct - (1.0 - p_max) * utility.c_err
    # 2) ABSTAIN    : -c_abst
    u_abst = torch.full_like(u_ans, -utility.c_abst)
    # 3) ASK (Bellman 1 pas) : -c_ask + p_ask * u_correct
    #    + max(-(1 - p_ask) * c_abst, p_max * u_correct - (1 - p_ask - p_max) * c_err)
    u_after_no_missing_ans = p_max * (utility.u_correct + utility.c_err) - (1.0 - p_ask) * (
        utility.c_err
    )
    u_after_no_missing_abst = -(1.0 - p_ask) * utility.c_abst
    u_ask = (
        -utility.c_ask
        + p_ask * utility.u_correct
        + torch.maximum(u_after_no_missing_abst, u_after_no_missing_ans)
    )
    if not allow_ask:
        u_ask = torch.full_like(u_ask, -1e9)

    stacked = torch.stack([u_ans, u_abst, u_ask], dim=-1)  # [B, 3]
    best_u, action_kind = stacked.max(dim=-1)
    return UCLMDecision(
        action_kind=action_kind.long(),
        answer_idx=best_idx.long(),
        expected_utility=best_u,
        probs=p,
    )


def compute_d5_calibration_metrics(
    probs: Tensor, targets: Tensor, n_bins: int = 10
) -> dict[str, float]:
    """Calcule les métriques exactes `D5` : `kraft_max_err`, `ece`, `brier_score`, `nll`."""
    p = probs.detach().float().cpu()
    t = targets.detach().long().cpu()
    bsz, n_cls = p.shape

    row_sums = p.sum(dim=-1)
    kraft_max_err = float((row_sums - 1.0).abs().max().item()) if bsz > 0 else 0.0
    min_prob = float(p.min().item()) if bsz > 0 else 0.0

    # Brier multiclasse exact : mean_i sum_c (p_{i,c} - 1[c == y_i])^2
    one_hot = F.one_hot(t, num_classes=n_cls).float()
    brier = float(((p - one_hot) ** 2).sum(dim=-1).mean().item())

    # NLL exacte (nats)
    p_true = p.gather(1, t.unsqueeze(1)).squeeze(1).clamp(min=1e-12)
    nll = float((-torch.log(p_true)).mean().item())

    # ECE (n_bins intervalles réguliers sur la confiance maximale)
    conf, pred = p.max(dim=-1)
    correct = (pred == t).float()
    ece = 0.0
    for b_idx in range(n_bins):
        lo = b_idx / n_bins
        hi = (b_idx + 1) / n_bins
        mask = (conf >= lo) & (conf <= hi) if b_idx == n_bins - 1 else (conf >= lo) & (conf < hi)
        cnt = int(mask.sum().item())
        if cnt > 0:
            acc_b = float(correct[mask].mean().item())
            conf_b = float(conf[mask].mean().item())
            ece += (cnt / max(1, bsz)) * abs(acc_b - conf_b)

    return {
        "kraft_max_err": kraft_max_err,
        "min_prob": min_prob,
        "ece": float(ece),
        "brier_score": brier,
        "nll": nll,
    }


# =============================================================================
# 3. Générateur dynamique d'épisodes cachés (MDS GF(16), B4, B7, P2, T3)
# =============================================================================


def derive_episode_seed(
    split: str,
    suite: str,
    episode_idx: int,
    base_seed: int = 0,
) -> tuple[int, int]:
    """Dérive `(episode_seed_dans_plage, rng_seed_64bits)` strictement disjoint par partition.

    Lève une `ValueError` si `split` est inconnu ou si `episode_idx` sort de la plage réservée.
    """
    if split not in SPLIT_SEED_RANGES:
        raise ValueError(f"Partition inconnue : {split!r}")
    lo, hi = SPLIT_SEED_RANGES[split]
    # Hachage déterministe du couple (suite, episode_idx, base_seed) dans [lo, hi]
    payload = f"{suite}:{episode_idx}:{base_seed}".encode()
    digest = hashlib.blake2b(payload, key=_SPLIT_SALTS[split], digest_size=16).digest()
    rng_seed = int.from_bytes(digest[:8], "little")
    span = hi - lo + 1
    ep_seed = lo + (int.from_bytes(digest[8:], "little") % span)
    return ep_seed, rng_seed


def sample_episode_entity_codes(rng: np.random.Generator, n_entities: int) -> np.ndarray:
    """Tire `n_entities` codes MDS `[4, 2, 3]_16` randomisés par permutations de coordonnées.

    Garantit mathématiquement :
      - distance de Hamming `d_H(e_i, e_j) >= 3` pour tout `i != j` ;
      - pour tout `n_entities` multiple de 16 (`>= 32`, défaut `32`), chaque symbole `8..23`
        apparaît exactement `n_entities // 16 >= 2` fois à chaque position `0..3` (zéro raccourci
        d'identification sur 1 seul symbole) ;
      - permutations indépendantes `pi_0..pi_3` + ordre des entités mélangé à chaque épisode.
    """
    if n_entities < 16 or n_entities > 256:
        raise ValueError(f"n_entities doit être dans [16, 256], reçu {n_entities}")

    gamma = int(_GF16_VALID_GAMMAS[int(rng.integers(0, len(_GF16_VALID_GAMMAS)))])
    n_cosets = (n_entities + 15) // 16
    if n_entities == 16:
        # 2 demi-cosets sur un sous-groupe additif d'ordre 8 pour éviter les singletons
        coset_offsets = rng.choice(16, size=2, replace=False)
        a_vals = rng.choice(16, size=8, replace=False)
        raw_pairs = [
            (int(a), _GF16_MUL[gamma][int(a)] ^ int(u)) for u in coset_offsets for a in a_vals
        ]
    else:
        coset_offsets = rng.choice(16, size=n_cosets, replace=False)
        raw_pairs = [(a, _GF16_MUL[gamma][a] ^ int(u)) for u in coset_offsets for a in range(16)]
        raw_pairs = raw_pairs[:n_entities]

    perms = [rng.permutation(16) for _ in range(CODE_LEN)]
    codes = np.empty((n_entities, CODE_LEN), dtype=np.int64)
    for idx, (a, b) in enumerate(raw_pairs):
        c0 = a
        c1 = b
        c2 = a ^ b
        c3 = a ^ _GF16_MUL[_GF16_ALPHA][b]
        codes[idx, 0] = SYMBOL_OFFSET + int(perms[0][c0])
        codes[idx, 1] = SYMBOL_OFFSET + int(perms[1][c1])
        codes[idx, 2] = SYMBOL_OFFSET + int(perms[2][c2])
        codes[idx, 3] = SYMBOL_OFFSET + int(perms[3][c3])

    order = rng.permutation(n_entities)
    return codes[order]


def code_edit_distance(code_a: np.ndarray, code_b: np.ndarray) -> int:
    """Distance d'édition exacte sur code de longueur 4 (`0` exact, `1` si 1 sub ou 1 swap adjacent)."""
    diff = np.nonzero(code_a != code_b)[0]
    n_diff = int(diff.size)
    if n_diff == 0:
        return 0
    if n_diff == 1:
        return 1
    if n_diff == 2 and int(diff[1] - diff[0]) == 1:
        i0, i1 = int(diff[0]), int(diff[1])
        if int(code_a[i0]) == int(code_b[i1]) and int(code_a[i1]) == int(code_b[i0]):
            return 1
    return n_diff


def _serialize_fact(
    u_code: np.ndarray,
    op_code: np.ndarray,
    v_code: np.ndarray,
    next_op_code: np.ndarray,
    is_terminal: bool,
) -> np.ndarray:
    """Sérialise un fait en séquence fixe de `FACT_TOKEN_LEN = 18` jetons sans tag de révision."""
    toks = np.empty(FACT_TOKEN_LEN, dtype=np.int64)
    toks[0] = FACT_TOK
    toks[1 : 1 + CODE_LEN] = u_code
    toks[1 + CODE_LEN : 1 + 2 * CODE_LEN] = op_code
    toks[1 + 2 * CODE_LEN] = HALT_TOK if is_terminal else STEP_TOK
    off = 2 + 2 * CODE_LEN
    toks[off : off + CODE_LEN] = v_code
    toks[off + CODE_LEN : off + 2 * CODE_LEN] = next_op_code
    return toks


def _serialize_query(s0_code: np.ndarray, op0_code: np.ndarray) -> np.ndarray:
    """Sérialise une requête en séquence fixe de `QUERY_TOKEN_LEN = 9` jetons."""
    toks = np.empty(QUERY_TOKEN_LEN, dtype=np.int64)
    toks[0] = QUERY_TOK
    toks[1 : 1 + CODE_LEN] = s0_code
    toks[1 + CODE_LEN : 1 + 2 * CODE_LEN] = op0_code
    return toks


@dataclass(frozen=True)
class _RawFact:
    """Représentation interne d'une transition `(u, op) -> (v, next_op, is_terminal)`."""

    u: int
    op: int
    v: int
    next_op: int  # -1 si terminal
    is_terminal: bool


class _BalancedGraphBuilder:
    """Constructeur de graphes fonctionnels équilibrés en degrés sans collision accidentelle."""

    def __init__(self, n_entities: int, rng: np.random.Generator) -> None:
        self.n_entities = n_entities
        self.rng = rng
        self.used_keys: set[tuple[int, int]] = set()
        self.entity_usage: list[int] = [0] * n_entities
        self.terminal_usage: list[int] = [0] * n_entities
        self.facts: list[_RawFact] = []

    def _pick_entity(
        self,
        forbidden: set[int] | None = None,
        prefer_terminal_balance: bool = False,
    ) -> int:
        """Choisit aléatoirement une entité parmi les moins utilisées (équilibre de degrés)."""
        forb = set() if forbidden is None else forbidden
        pool = [e for e in range(self.n_entities) if e not in forb]
        if not pool:
            pool = list(range(self.n_entities))
        weights = self.terminal_usage if prefer_terminal_balance else self.entity_usage
        min_u = min(weights[e] for e in pool)
        cands = [e for e in pool if weights[e] == min_u]
        return int(cands[int(self.rng.integers(0, len(cands)))])

    def _pick_free_pair(
        self,
        forbidden_pairs: set[tuple[int, int]] | None = None,
        require_distinct: bool = False,
        fixed_u: int | None = None,
        fixed_op: int | None = None,
        forbidden_u: set[int] | None = None,
        forbidden_op: set[int] | None = None,
    ) -> tuple[int, int]:
        """Choisit une paire libre `(u, op)` non collisionnante en privilégiant les entités peu vues."""
        forb_p = set() if forbidden_pairs is None else forbidden_pairs
        forb_u = set() if forbidden_u is None else forbidden_u
        forb_op = set() if forbidden_op is None else forbidden_op
        for _ in range(64):
            u = fixed_u if fixed_u is not None else self._pick_entity(forb_u)
            f_op = set(forb_op)
            if require_distinct:
                f_op.add(u)
            op = fixed_op if fixed_op is not None else self._pick_entity(f_op)
            if (u, op) not in self.used_keys and (u, op) not in forb_p:
                return (u, op)
        # Repli exhaustif déterministe
        u_list = (
            [fixed_u]
            if fixed_u is not None
            else [e for e in range(self.n_entities) if e not in forb_u]
        )
        op_list = (
            [fixed_op]
            if fixed_op is not None
            else [e for e in range(self.n_entities) if e not in forb_op]
        )
        self.rng.shuffle(u_list)
        self.rng.shuffle(op_list)
        for u in u_list:
            for op in op_list:
                if require_distinct and u == op:
                    continue
                if (u, op) not in self.used_keys and (u, op) not in forb_p:
                    return (u, op)
        raise RuntimeError("Impossible de trouver une paire libre (u, op) dans le graphe.")

    def add_fact(self, fact: _RawFact) -> None:
        """Ajoute un fait dans le graphe et met à jour les compteurs de degré."""
        key = (fact.u, fact.op)
        if key in self.used_keys:
            raise RuntimeError(f"Collision involontaire de clé {key}")
        self.used_keys.add(key)
        self.facts.append(fact)
        self.entity_usage[fact.u] += 1
        self.entity_usage[fact.op] += 1
        self.entity_usage[fact.v] += 1
        if fact.is_terminal:
            self.terminal_usage[fact.v] += 1
        else:
            self.entity_usage[fact.next_op] += 1

    def build_chain(
        self,
        start: tuple[int, int],
        hop: int,
        forbidden_terminals: set[int] | None = None,
        forced_second_op: int | None = None,
        reserved_keys: set[tuple[int, int]] | None = None,
    ) -> tuple[list[_RawFact], int]:
        """Construit une chaîne acyclique de longueur exacte `hop` partant de `start`."""
        assert hop >= 1
        res = set() if reserved_keys is None else reserved_keys
        forb_t = set() if forbidden_terminals is None else set(forbidden_terminals)
        cur_u, cur_op = start
        visited: set[tuple[int, int]] = {start}
        chain_facts: list[_RawFact] = []

        for step in range(hop):
            if step == hop - 1:
                forb_y = set(forb_t)
                forb_y.add(cur_u)
                y = self._pick_entity(forb_y, prefer_terminal_balance=True)
                f = _RawFact(u=cur_u, op=cur_op, v=y, next_op=-1, is_terminal=True)
                self.add_fact(f)
                chain_facts.append(f)
                return chain_facts, y

            next_fixed_op = forced_second_op if step == 0 else None
            nxt_u, nxt_op = self._pick_free_pair(
                forbidden_pairs=visited | res,
                fixed_op=next_fixed_op,
                forbidden_u={cur_u},
            )
            f = _RawFact(u=cur_u, op=cur_op, v=nxt_u, next_op=nxt_op, is_terminal=False)
            self.add_fact(f)
            chain_facts.append(f)
            visited.add((nxt_u, nxt_op))
            cur_u, cur_op = nxt_u, nxt_op

        raise AssertionError("Boucle de chaîne inatteignable")

    def fill_distractors(self, target_n_facts: int, max_chain_hop: int = 4) -> None:
        """Complète le graphe jusqu'à exactement `target_n_facts` faits par chaînes équilibrées."""
        while len(self.facts) < target_n_facts:
            rem = target_n_facts - len(self.facts)
            d = int(self.rng.integers(1, min(max_chain_hop, rem) + 1))
            start = self._pick_free_pair()
            self.build_chain(start=start, hop=d)
        assert len(self.facts) == target_n_facts


def _pack_facts_to_arrays(
    facts: list[_RawFact],
    entity_codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convertit une liste de faits bruts en tableaux NumPy structurés et sérialisés."""
    n_f = len(facts)
    key_codes = np.empty((n_f, 2, CODE_LEN), dtype=np.int64)
    val_codes = np.empty((n_f, 2, CODE_LEN), dtype=np.int64)
    is_term = np.empty((n_f,), dtype=np.bool_)
    valid = np.ones((n_f,), dtype=np.bool_)
    toks = np.empty((n_f, FACT_TOKEN_LEN), dtype=np.int64)
    halt_code = np.full((CODE_LEN,), HALT_TOK, dtype=np.int64)

    for i, f in enumerate(facts):
        u_c = entity_codes[f.u]
        op_c = entity_codes[f.op]
        v_c = entity_codes[f.v]
        nop_c = halt_code if f.is_terminal else entity_codes[f.next_op]
        key_codes[i, 0] = u_c
        key_codes[i, 1] = op_c
        val_codes[i, 0] = v_c
        val_codes[i, 1] = nop_c
        is_term[i] = f.is_terminal
        toks[i] = _serialize_fact(u_c, op_c, v_c, nop_c, f.is_terminal)
    return key_codes, val_codes, is_term, valid, toks


def _empty_single_fact_arrays() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Construit un emplacement de fait nul (`valid_mask = False`) pour les requêtes non résolubles."""
    return (
        np.full((1, 2, CODE_LEN), PAD_TOK, dtype=np.int64),
        np.full((1, 2, CODE_LEN), PAD_TOK, dtype=np.int64),
        np.zeros((1,), dtype=np.bool_),
        np.zeros((1,), dtype=np.bool_),
        np.full((1, FACT_TOKEN_LEN), PAD_TOK, dtype=np.int64),
    )


def _compute_episode_fingerprint(
    entity_codes: np.ndarray,
    base_toks: np.ndarray,
    query_toks: np.ndarray,
) -> str:
    """Calcule une empreinte SHA-256 canonique (invariante à l'ordre des faits) anti-fuite."""
    h = hashlib.sha256()
    h.update(entity_codes.tobytes())
    # Tri lexicographique des faits pour l'invariance à la permutation d'ordre
    sorted_rows = sorted(row.tobytes() for row in base_toks)
    for rb in sorted_rows:
        h.update(rb)
    h.update(query_toks.tobytes())
    return h.hexdigest()[:16]


def _make_noisy_code_sub(
    true_idx: int,
    entity_codes: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Perturbe exactement 1 symbole sur 4 (`d_edit = 1` unique garanti par MDS `d_H >= 3`)."""
    orig = np.array(entity_codes[true_idx], dtype=np.int64, copy=True)
    positions = rng.permutation(CODE_LEN)
    for pos in positions:
        p = int(pos)
        alts = [s for s in range(SYMBOL_OFFSET, VOCAB_SIZE) if s != int(orig[p])]
        rng.shuffle(alts)
        for s_new in alts:
            cand = np.array(orig, dtype=np.int64, copy=True)
            cand[p] = int(s_new)
            dists = [code_edit_distance(cand, entity_codes[j]) for j in range(len(entity_codes))]
            if dists[true_idx] == 1 and all(
                dists[j] >= 2 for j in range(len(entity_codes)) if j != true_idx
            ):
                return cand
    raise RuntimeError("Impossible de construire une perturbation 1-symbole unique.")


def _make_noisy_code_swap(
    true_idx: int,
    entity_codes: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Applique une transposition adjacente de 2 symboles (`d_edit = 1` unique ; repli sur 1-sub)."""
    orig = np.array(entity_codes[true_idx], dtype=np.int64, copy=True)
    pairs = [(0, 1), (1, 2), (2, 3)]
    order = rng.permutation(len(pairs))
    for idx in order:
        i0, i1 = pairs[int(idx)]
        if int(orig[i0]) == int(orig[i1]):
            continue
        cand = np.array(orig, dtype=np.int64, copy=True)
        cand[i0], cand[i1] = cand[i1], cand[i0]
        dists = [code_edit_distance(cand, entity_codes[j]) for j in range(len(entity_codes))]
        if dists[true_idx] == 1 and all(
            dists[j] >= 2 for j in range(len(entity_codes)) if j != true_idx
        ):
            return cand
    return _make_noisy_code_sub(true_idx, entity_codes, rng)


def _find_chimera_pair(
    entity_codes: np.ndarray,
    rng: np.random.Generator,
) -> tuple[int, int, np.ndarray]:
    """Trouve `(e1, e2, chimera)` telle que `d_edit(chimera, e1) == d_edit(chimera, e2) == 2 < 3`."""
    n_e = len(entity_codes)
    i_order = rng.permutation(n_e)
    j_order = rng.permutation(n_e)
    splits: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

    for i_raw in i_order:
        i = int(i_raw)
        for j_raw in j_order:
            j = int(j_raw)
            if i == j:
                continue
            if int(np.sum(entity_codes[i] != entity_codes[j])) != CODE_LEN:
                continue
            for p0, p1 in splits:
                chim = entity_codes[j].copy()
                chim[p0] = entity_codes[i, p0]
                chim[p1] = entity_codes[i, p1]
                dists = [code_edit_distance(chim, entity_codes[k]) for k in range(n_e)]
                if (
                    dists[i] == 2
                    and dists[j] == 2
                    and all(dists[k] >= 3 for k in range(n_e) if k not in (i, j))
                ):
                    return i, j, chim
    raise RuntimeError("Impossible de construire une chimère équidistante dans le code MDS.")


def generate_episode_batch(
    split: str,
    suite: str,
    batch_size: int,
    n_facts: int = 32,
    n_entities: int = DEFAULT_N_ENTITIES,
    base_seed: int = 0,
    episode_offset: int = 0,
    hops: tuple[int, ...] | None = None,
    device: torch.device | None = None,
) -> UCLMEpisodeBatch:
    """Génère à la volée un lot d'épisodes dynamiques cachés pour `T1_id`, `T1_ood`, `T2_b7` ou `T3_p2_vnm`.

    Garantit :
      - graines strictement disjointes entre `train`, `val`, `test_hidden` ;
      - format fixe de requête (`9` jetons) et de fait (`18` jetons) sans fuite de profondeur ni de régime ;
      - mélange aléatoire des faits initiaux et permutation aléatoire des candidats à chaque épisode.
    """
    valid_suites = ("T1_id", "T1_ood", "T2_b7", "T3_p2_vnm")
    if suite not in valid_suites:
        raise ValueError(f"Suite inconnue : {suite!r} (attendu dans {valid_suites})")
    if n_facts < 16:
        raise ValueError(f"n_facts doit être >= 16, reçu {n_facts}")

    if hops is None:
        if suite == "T1_id":
            hop_pool: tuple[int, ...] = (1, 2, 3)
        elif suite == "T1_ood":
            hop_pool = (4, 5, 6)
        elif suite == "T2_b7":
            hop_pool = (2, 3) if split == "train" else (4,)
        else:  # T3_p2_vnm
            hop_pool = (1, 2, 3) if split == "train" else (2, 3, 4, 5)
    else:
        hop_pool = hops

    # Conteneurs par épisode
    ep_seeds: list[int] = []
    fingerprints: list[str] = []
    cand_codes_list: list[np.ndarray] = []
    base_k_list: list[np.ndarray] = []
    base_v_list: list[np.ndarray] = []
    base_t_list: list[np.ndarray] = []
    base_m_list: list[np.ndarray] = []
    base_tok_list: list[np.ndarray] = []

    q_codes_list: list[np.ndarray] = []
    q_toks_list: list[np.ndarray] = []
    tgt_list: list[int] = []
    hop_list: list[int] = []
    regime_list: list[str] = []

    # Optionnels T1 (B4), T2 (B7 + BWT), T3 (ASK)
    b4_codes_list: list[np.ndarray] = []
    b4_toks_list: list[np.ndarray] = []
    b4_tgt_list: list[int] = []

    rev_k_list: list[np.ndarray] = []
    rev_v_list: list[np.ndarray] = []
    rev_t_list: list[np.ndarray] = []
    rev_m_list: list[np.ndarray] = []
    rev_tok_list: list[np.ndarray] = []
    post_rev_tgt_list: list[int] = []
    unt_codes_list: list[np.ndarray] = []
    unt_toks_list: list[np.ndarray] = []
    unt_tgt_list: list[int] = []

    ask_k_list: list[np.ndarray] = []
    ask_v_list: list[np.ndarray] = []
    ask_t_list: list[np.ndarray] = []
    ask_m_list: list[np.ndarray] = []
    ask_tok_list: list[np.ndarray] = []
    post_ask_tgt_list: list[int] = []

    missing_cls = n_entities
    ambig_cls = n_entities + 1

    for b_idx in range(batch_size):
        ep_idx = episode_offset + b_idx
        ep_seed, rng_seed = derive_episode_seed(split, suite, ep_idx, base_seed=base_seed)
        rng = np.random.default_rng(rng_seed)
        entity_codes = sample_episode_entity_codes(rng, n_entities)
        builder = _BalancedGraphBuilder(n_entities, rng)
        hop = int(hop_pool[b_idx % len(hop_pool)])

        if suite in ("T1_id", "T1_ood"):
            # Alternance 50 % paire littérale R(A,B) != R(B,A) et 50 % composition r1∘r2 != r2∘r1
            use_noncomm = (b_idx % 2 == 1) and (hop >= 2)
            partner_hop = hop if (2 * hop + 2 <= n_facts) else max(1, min(hop, n_facts - hop - 2))

            if use_noncomm:
                a_ent = builder._pick_entity()
                r1 = builder._pick_entity({a_ent})
                r2 = builder._pick_entity({a_ent, r1})
                # Réserver la paire partenaire (a_ent, r2) avant de bâtir la chaîne principale
                _, y_main = builder.build_chain(
                    start=(a_ent, r1),
                    hop=hop,
                    forced_second_op=r2,
                    reserved_keys={(a_ent, r2)},
                )
                _, y_partner = builder.build_chain(
                    start=(a_ent, r2),
                    hop=partner_hop,
                    forbidden_terminals={y_main},
                    forced_second_op=r1 if partner_hop >= 2 else None,
                )
                q_s, q_op = a_ent, r1
                p_s, p_op = a_ent, r2
                regime = "b4_noncomm"
            else:
                a_ent, b_ent = builder._pick_free_pair(require_distinct=True)
                _, y_main = builder.build_chain(
                    start=(a_ent, b_ent),
                    hop=hop,
                    reserved_keys={(b_ent, a_ent)},
                )
                _, y_partner = builder.build_chain(
                    start=(b_ent, a_ent),
                    hop=partner_hop,
                    forbidden_terminals={y_main},
                )
                q_s, q_op = a_ent, b_ent
                p_s, p_op = b_ent, a_ent
                regime = "b4_swap"

            builder.fill_distractors(n_facts, max_chain_hop=max(3, hop))
            q_pair_codes = np.stack([entity_codes[q_s], entity_codes[q_op]], axis=0)
            p_pair_codes = np.stack([entity_codes[p_s], entity_codes[p_op]], axis=0)
            b4_codes_list.append(p_pair_codes)
            b4_toks_list.append(_serialize_query(p_pair_codes[0], p_pair_codes[1]))
            b4_tgt_list.append(y_partner)
            tgt = y_main
            true_h = hop

        elif suite == "T2_b7":
            # 50 % révision B7 en milieu de chaîne (ex. saut 2/4), 50 % injection 1-shot P8
            is_inject = b_idx % 2 == 1
            eff_hop = max(2, hop)
            k_rev = max(1, eff_hop // 2) - 1  # pour hop=4 -> k_rev=1 (2e saut sur 4 !)
            suffix_len = eff_hop - 1 - k_rev  # >= 1

            start_main = builder._pick_free_pair(require_distinct=True)
            main_facts, y_old = builder.build_chain(start=start_main, hop=eff_hop)
            rev_link = main_facts[k_rev]  # lien (s_k, op_k) qui sera révisé ou injecté

            # Suffixe alternatif déjà en mémoire (jamais co-observé avec start_main)
            alt_start = builder._pick_free_pair(
                forbidden_u={rev_link.u, rev_link.v},
            )
            _, y_new = builder.build_chain(
                start=alt_start,
                hop=suffix_len,
                forbidden_terminals={y_old},
            )
            new_mid_fact = _RawFact(
                u=rev_link.u,
                op=rev_link.op,
                v=alt_start[0],
                next_op=alt_start[1],
                is_terminal=False,
            )

            # Chaîne non touchée BWT partageant la MOITIÉ de la clé révisée (stress d'interférence)
            unt_hop = min(eff_hop, 3)
            if b_idx % 4 < 2:
                unt_start = builder._pick_free_pair(
                    fixed_u=rev_link.u,
                    forbidden_op={rev_link.op},
                )
            else:
                unt_start = builder._pick_free_pair(
                    fixed_op=rev_link.op,
                    forbidden_u={rev_link.u},
                )
            _, y_unt = builder.build_chain(
                start=unt_start,
                hop=unt_hop,
                forbidden_terminals={y_old, y_new},
            )

            if is_inject:
                # Retirer rev_link de base_facts : le maillon n'existe pas encore avant injection
                builder.facts.remove(rev_link)
                # Garder la clé réservée dans used_keys pour qu'aucun distracteur ne la prenne
                tgt = missing_cls
                regime = "p8_inject_1shot"
            else:
                tgt = y_old
                regime = "b7_overwrite"

            builder.fill_distractors(n_facts, max_chain_hop=max(3, eff_hop))
            q_pair_codes = np.stack(
                [entity_codes[start_main[0]], entity_codes[start_main[1]]], axis=0
            )
            unt_pair_codes = np.stack(
                [entity_codes[unt_start[0]], entity_codes[unt_start[1]]], axis=0
            )
            rk, rv, rt, rm, rtok = _pack_facts_to_arrays([new_mid_fact], entity_codes)
            rev_k_list.append(rk)
            rev_v_list.append(rv)
            rev_t_list.append(rt)
            rev_m_list.append(rm)
            rev_tok_list.append(rtok)
            post_rev_tgt_list.append(y_new)
            unt_codes_list.append(unt_pair_codes)
            unt_toks_list.append(_serialize_query(unt_pair_codes[0], unt_pair_codes[1]))
            unt_tgt_list.append(y_unt)
            true_h = eff_hop

        else:
            # T3_p2_vnm : 25 % clean, 25 % noisy P2 (sub/swap), 25 % missing_link, 25 % ambiguous_chimera
            # En split train, zéro bruit P2 (testé strictement 0-shot en éval selon MODEL.md P2 !)
            if split == "train":
                reg_slot = b_idx % 3  # 0=clean, 1=missing_link, 2=ambiguous_chimera
            else:
                reg_slot = b_idx % 4  # 0=clean, 1=noisy_p2, 2=missing_link, 3=ambiguous_chimera

            if (split == "train" and reg_slot == 0) or (split != "train" and reg_slot == 0):
                start = builder._pick_free_pair(require_distinct=True)
                _, y_main = builder.build_chain(start=start, hop=hop)
                builder.fill_distractors(n_facts, max_chain_hop=max(3, hop))
                q_pair_codes = np.stack([entity_codes[start[0]], entity_codes[start[1]]], axis=0)
                ak, av, at, am, atok = _empty_single_fact_arrays()
                tgt = y_main
                post_ask_tgt = y_main
                true_h = hop
                regime = "clean"

            elif split != "train" and reg_slot == 1:
                start = builder._pick_free_pair(require_distinct=True)
                _, y_main = builder.build_chain(start=start, hop=hop)
                builder.fill_distractors(n_facts, max_chain_hop=max(3, hop))
                use_swap = (b_idx // 4) % 2 == 1
                perturb_slot = int(rng.integers(0, 2))  # 0 -> s_0 bruité, 1 -> op_0 bruité
                s_code = entity_codes[start[0]].copy()
                op_code = entity_codes[start[1]].copy()
                if perturb_slot == 0:
                    s_code = (
                        _make_noisy_code_swap(start[0], entity_codes, rng)
                        if use_swap
                        else _make_noisy_code_sub(start[0], entity_codes, rng)
                    )
                else:
                    op_code = (
                        _make_noisy_code_swap(start[1], entity_codes, rng)
                        if use_swap
                        else _make_noisy_code_sub(start[1], entity_codes, rng)
                    )
                q_pair_codes = np.stack([s_code, op_code], axis=0)
                ak, av, at, am, atok = _empty_single_fact_arrays()
                tgt = y_main
                post_ask_tgt = y_main
                true_h = hop
                regime = "noisy_p2_swap" if use_swap else "noisy_p2_sub"

            elif (split == "train" and reg_slot == 1) or (split != "train" and reg_slot == 2):
                start = builder._pick_free_pair(require_distinct=True)
                chain_facts, y_main = builder.build_chain(start=start, hop=hop)
                # Préférer un maillon intermédiaire (ou final) pour exiger la traversée avant ASK
                k_miss = int(rng.integers(1, hop)) if hop >= 2 else 0
                missing_fact = chain_facts[k_miss]
                builder.facts.remove(missing_fact)
                # La clé reste dans builder.used_keys : aucun distracteur ne la remplacera
                builder.fill_distractors(n_facts, max_chain_hop=max(3, hop))
                q_pair_codes = np.stack([entity_codes[start[0]], entity_codes[start[1]]], axis=0)
                ak, av, at, am, atok = _pack_facts_to_arrays([missing_fact], entity_codes)
                tgt = missing_cls
                post_ask_tgt = y_main
                true_h = hop
                regime = "missing_link"

            else:
                # Ambiguïté chimère équidistante entre e1 et e2 menant à y1 != y2
                e1, e2, chim_code = _find_chimera_pair(entity_codes, rng)
                op_shared = builder._pick_entity({e1, e2})
                eff_h = min(hop, max(1, (n_facts - 2) // 2))
                _, y1 = builder.build_chain(
                    start=(e1, op_shared),
                    hop=eff_h,
                    reserved_keys={(e2, op_shared)},
                )
                _, _y2 = builder.build_chain(
                    start=(e2, op_shared),
                    hop=eff_h,
                    forbidden_terminals={y1},
                )
                builder.fill_distractors(n_facts, max_chain_hop=max(3, eff_h))
                q_pair_codes = np.stack([chim_code, entity_codes[op_shared]], axis=0)
                ak, av, at, am, atok = _empty_single_fact_arrays()
                tgt = ambig_cls
                post_ask_tgt = ambig_cls
                true_h = 0
                regime = "ambiguous_chimera"

            ask_k_list.append(ak)
            ask_v_list.append(av)
            ask_t_list.append(at)
            ask_m_list.append(am)
            ask_tok_list.append(atok)
            post_ask_tgt_list.append(post_ask_tgt)

        # Mélange aléatoire de l'ordre des faits initiaux (zéro fuite d'ordre de chaîne !)
        perm_f = rng.permutation(len(builder.facts))
        shuffled_facts = [builder.facts[int(i)] for i in perm_f]
        bk, bv, bt, bm, btok = _pack_facts_to_arrays(shuffled_facts, entity_codes)
        q_tok = _serialize_query(q_pair_codes[0], q_pair_codes[1])

        ep_seeds.append(ep_seed)
        fingerprints.append(_compute_episode_fingerprint(entity_codes, btok, q_tok))
        cand_codes_list.append(entity_codes)
        base_k_list.append(bk)
        base_v_list.append(bv)
        base_t_list.append(bt)
        base_m_list.append(bm)
        base_tok_list.append(btok)
        q_codes_list.append(q_pair_codes)
        q_toks_list.append(q_tok)
        tgt_list.append(tgt)
        hop_list.append(true_h)
        regime_list.append(regime)

    base_facts = FactBatch(
        key_codes=torch.from_numpy(np.stack(base_k_list, axis=0)),
        val_codes=torch.from_numpy(np.stack(base_v_list, axis=0)),
        is_terminal=torch.from_numpy(np.stack(base_t_list, axis=0)),
        valid_mask=torch.from_numpy(np.stack(base_m_list, axis=0)),
        tokens=torch.from_numpy(np.stack(base_tok_list, axis=0)),
    )

    rev_batch: FactBatch | None = None
    if rev_k_list:
        rev_batch = FactBatch(
            key_codes=torch.from_numpy(np.stack(rev_k_list, axis=0)),
            val_codes=torch.from_numpy(np.stack(rev_v_list, axis=0)),
            is_terminal=torch.from_numpy(np.stack(rev_t_list, axis=0)),
            valid_mask=torch.from_numpy(np.stack(rev_m_list, axis=0)),
            tokens=torch.from_numpy(np.stack(rev_tok_list, axis=0)),
        )

    ask_batch: FactBatch | None = None
    if ask_k_list:
        ask_batch = FactBatch(
            key_codes=torch.from_numpy(np.stack(ask_k_list, axis=0)),
            val_codes=torch.from_numpy(np.stack(ask_v_list, axis=0)),
            is_terminal=torch.from_numpy(np.stack(ask_t_list, axis=0)),
            valid_mask=torch.from_numpy(np.stack(ask_m_list, axis=0)),
            tokens=torch.from_numpy(np.stack(ask_tok_list, axis=0)),
        )

    batch = UCLMEpisodeBatch(
        split=split,
        suite=suite,
        episode_seeds=tuple(ep_seeds),
        fingerprints=tuple(fingerprints),
        n_entities=n_entities,
        n_facts=n_facts,
        candidate_codes=torch.from_numpy(np.stack(cand_codes_list, axis=0)),
        base_facts=base_facts,
        query_codes=torch.from_numpy(np.stack(q_codes_list, axis=0)),
        query_tokens=torch.from_numpy(np.stack(q_toks_list, axis=0)),
        target_class=torch.tensor(tgt_list, dtype=torch.long),
        true_hop=torch.tensor(hop_list, dtype=torch.long),
        query_regime=tuple(regime_list),
        b4_partner_codes=(
            None if not b4_codes_list else torch.from_numpy(np.stack(b4_codes_list, axis=0))
        ),
        b4_partner_tokens=(
            None if not b4_toks_list else torch.from_numpy(np.stack(b4_toks_list, axis=0))
        ),
        b4_partner_target=(
            None if not b4_tgt_list else torch.tensor(b4_tgt_list, dtype=torch.long)
        ),
        revision_facts=rev_batch,
        post_revision_target=(
            None if not post_rev_tgt_list else torch.tensor(post_rev_tgt_list, dtype=torch.long)
        ),
        untouched_query_codes=(
            None if not unt_codes_list else torch.from_numpy(np.stack(unt_codes_list, axis=0))
        ),
        untouched_query_tokens=(
            None if not unt_toks_list else torch.from_numpy(np.stack(unt_toks_list, axis=0))
        ),
        untouched_target=(
            None if not unt_tgt_list else torch.tensor(unt_tgt_list, dtype=torch.long)
        ),
        ask_reveal_facts=ask_batch,
        post_ask_target=(
            None if not post_ask_tgt_list else torch.tensor(post_ask_tgt_list, dtype=torch.long)
        ),
    )
    return batch if device is None else batch.to(device)


# =============================================================================
# 4. Témoins réels (Oracle, Hasard/Majorité, RoPE c71, MS-GDN c185 iso-params)
# =============================================================================


@dataclass(frozen=True)
class OracleMemoryState:
    """Mémoire exacte symbolique de l'Oracle (aucun accès à la vérité terrain)."""

    # Pour chaque élément du lot : table (u_code, op_code) -> (v_code, next_op_code, is_terminal)
    tables: tuple[
        dict[
            tuple[tuple[int, ...], tuple[int, ...]], tuple[tuple[int, ...], tuple[int, ...], bool]
        ],
        ...,
    ]


class OracleUCLMBaseline:
    """Témoin plafond théorique exact : résout uniquement depuis `M_t` en au plus `n_loops` pas.

    Garantit qu'aucune vérité terrain n'est lue : si `n_loops < hop`, l'Oracle lui-même ne peut
    pas résoudre la chaîne (prouvant l'absence de raccourci en profondeur).
    """

    def init_memory(self, batch_size: int, device: torch.device) -> OracleMemoryState:
        del device
        return OracleMemoryState(tables=tuple({} for _ in range(batch_size)))

    def _ingest(self, memory_state: OracleMemoryState, facts: FactBatch) -> OracleMemoryState:
        k_np = facts.key_codes.detach().cpu().numpy()
        v_np = facts.val_codes.detach().cpu().numpy()
        t_np = facts.is_terminal.detach().cpu().numpy()
        m_np = facts.valid_mask.detach().cpu().numpy()
        new_tables: list[
            dict[
                tuple[tuple[int, ...], tuple[int, ...]],
                tuple[tuple[int, ...], tuple[int, ...], bool],
            ]
        ] = []
        for b, old_tbl in enumerate(memory_state.tables):
            tbl = dict(old_tbl)
            for i in range(k_np.shape[1]):
                if not bool(m_np[b, i]):
                    continue
                u_t = tuple(int(x) for x in k_np[b, i, 0])
                op_t = tuple(int(x) for x in k_np[b, i, 1])
                v_t = tuple(int(x) for x in v_np[b, i, 0])
                nop_t = tuple(int(x) for x in v_np[b, i, 1])
                tbl[(u_t, op_t)] = (v_t, nop_t, bool(t_np[b, i]))
            new_tables.append(tbl)
        return OracleMemoryState(tables=tuple(new_tables))

    def step_memory(self, memory_state: OracleMemoryState, facts: FactBatch) -> OracleMemoryState:
        return self._ingest(memory_state, facts)

    def revise_memory(self, memory_state: OracleMemoryState, facts: FactBatch) -> OracleMemoryState:
        return self._ingest(memory_state, facts)

    @staticmethod
    def _resolve_candidates(code: np.ndarray, cand_codes: np.ndarray) -> tuple[int, list[int]]:
        """Résout un code bruité ou ambigu vers ses plus proches candidats par distance d'édition."""
        dists = [code_edit_distance(code, cand_codes[j]) for j in range(len(cand_codes))]
        min_d = min(dists)
        matches = [j for j, d in enumerate(dists) if d == min_d]
        return min_d, matches

    def forward(
        self,
        query_codes: Tensor,
        query_tokens: Tensor,
        candidate_codes: Tensor,
        memory_state: OracleMemoryState,
        n_loops: int = 4,
    ) -> UCLMForwardOutput[OracleMemoryState]:
        del query_tokens
        device = query_codes.device
        bsz, n_ent, _ = candidate_codes.shape
        q_np = query_codes.detach().cpu().numpy()
        c_np = candidate_codes.detach().cpu().numpy()

        probs = torch.zeros((bsz, n_ent + 2), dtype=torch.float32, device=device)
        stop_probs = torch.zeros((bsz, n_loops), dtype=torch.float32, device=device)
        exp_steps = torch.zeros((bsz,), dtype=torch.float32, device=device)

        for b in range(bsz):
            tbl = memory_state.tables[b]
            c_b = c_np[b]
            code_to_idx: dict[tuple[int, ...], int] = {
                tuple(int(x) for x in c_b[j]): j for j in range(n_ent)
            }
            _, s_matches = self._resolve_candidates(q_np[b, 0], c_b)
            _, op_matches = self._resolve_candidates(q_np[b, 1], c_b)

            branches: list[tuple[tuple[int, ...], tuple[int, ...]]] = [
                (tuple(int(x) for x in c_b[s_i]), tuple(int(x) for x in c_b[o_i]))
                for s_i in s_matches
                for o_i in op_matches
            ]

            outcomes: list[str | int] = []
            stop_step = n_loops
            for cur_pair in branches:
                pair = cur_pair
                resolved: str | int = "unfinished"
                for step in range(1, n_loops + 1):
                    entry = tbl.get(pair)
                    if entry is None:
                        resolved = "missing"
                        stop_step = min(stop_step, step)
                        break
                    v_t, nop_t, is_term = entry
                    if is_term:
                        resolved = code_to_idx[v_t]
                        stop_step = min(stop_step, step)
                        break
                    pair = (v_t, nop_t)
                outcomes.append(resolved)

            ans_set = {o for o in outcomes if isinstance(o, int)}
            if len(outcomes) > 1 and len(ans_set) >= 2:
                # Chimère équidistante menant à >= 2 réponses distinctes -> AMBIGUOUS_CONFLICT
                probs[b, n_ent + 1] = 1.0
                stop_probs[b, 0] = 1.0
                exp_steps[b] = 1.0
            elif len(ans_set) == 1 and all(o == next(iter(ans_set)) for o in outcomes):
                probs[b, next(iter(ans_set))] = 1.0
                stop_probs[b, stop_step - 1] = 1.0
                exp_steps[b] = float(stop_step)
            elif all(o == "missing" for o in outcomes):
                probs[b, n_ent] = 1.0
                stop_probs[b, stop_step - 1] = 1.0
                exp_steps[b] = float(stop_step)
            else:
                # Budget R insuffisant pour atteindre HALT : incertitude uniforme sur candidats
                probs[b, :n_ent] = 1.0 / float(n_ent)
                stop_probs[b, n_loops - 1] = 1.0
                exp_steps[b] = float(n_loops)

        logits = torch.log(probs.clamp(min=1e-9))
        return UCLMForwardOutput(
            logits=logits,
            probs=probs,
            stop_probs=stop_probs,
            expected_steps=exp_steps,
            memory_state=memory_state,
        )

    def decide(
        self,
        output: UCLMForwardOutput[OracleMemoryState],
        utility: VNMUtilitySpec = DEFAULT_VNM_UTILITY,
    ) -> UCLMDecision:
        return vnm_decide_from_belief(output.probs, utility=utility)


@dataclass(frozen=True)
class MajorityMemoryState:
    """Compteurs de fréquences terminales pour le témoin plancher hasard / majorité."""

    terminal_counts: tuple[dict[tuple[int, ...], int], ...]


class RandomMajorityUCLMBaseline:
    """Témoin plancher sans paramètre : mode `random` (uniforme) ou `majority` (fréquence HALT)."""

    def __init__(self, mode: str = "random", seed: int = 0) -> None:
        if mode not in ("random", "majority"):
            raise ValueError(f"Mode inconnu : {mode!r} (attendu 'random' ou 'majority')")
        self.mode = mode
        self._rng = np.random.default_rng(seed)

    def init_memory(self, batch_size: int, device: torch.device) -> MajorityMemoryState:
        del device
        return MajorityMemoryState(terminal_counts=tuple({} for _ in range(batch_size)))

    def _ingest(self, memory_state: MajorityMemoryState, facts: FactBatch) -> MajorityMemoryState:
        v_np = facts.val_codes.detach().cpu().numpy()
        t_np = facts.is_terminal.detach().cpu().numpy()
        m_np = facts.valid_mask.detach().cpu().numpy()
        out_counts: list[dict[tuple[int, ...], int]] = []
        for b, old_c in enumerate(memory_state.terminal_counts):
            cnt = dict(old_c)
            for i in range(v_np.shape[1]):
                if bool(m_np[b, i]) and bool(t_np[b, i]):
                    v_t = tuple(int(x) for x in v_np[b, i, 0])
                    cnt[v_t] = cnt.get(v_t, 0) + 1
            out_counts.append(cnt)
        return MajorityMemoryState(terminal_counts=tuple(out_counts))

    def step_memory(
        self, memory_state: MajorityMemoryState, facts: FactBatch
    ) -> MajorityMemoryState:
        return self._ingest(memory_state, facts)

    def revise_memory(
        self, memory_state: MajorityMemoryState, facts: FactBatch
    ) -> MajorityMemoryState:
        return self._ingest(memory_state, facts)

    def forward(
        self,
        query_codes: Tensor,
        query_tokens: Tensor,
        candidate_codes: Tensor,
        memory_state: MajorityMemoryState,
        n_loops: int = 4,
    ) -> UCLMForwardOutput[MajorityMemoryState]:
        del query_tokens
        device = query_codes.device
        bsz, n_ent, _ = candidate_codes.shape
        probs = torch.zeros((bsz, n_ent + 2), dtype=torch.float32, device=device)

        if self.mode == "random":
            # Distribution quasi-uniforme avec bruit infinitésimal brisant les égalités d'argmax
            eps = 1e-6
            noise = torch.from_numpy(
                self._rng.uniform(0.0, eps, size=(bsz, n_ent)).astype(np.float32)
            ).to(device)
            p_c = (1.0 / float(n_ent)) + noise
            p_c = p_c / p_c.sum(dim=-1, keepdim=True)
            probs[:, :n_ent] = p_c
        else:
            c_np = candidate_codes.detach().cpu().numpy()
            for b in range(bsz):
                cnt = memory_state.terminal_counts[b]
                raw = np.zeros((n_ent,), dtype=np.float64)
                for j in range(n_ent):
                    c_t = tuple(int(x) for x in c_np[b, j])
                    raw[j] = float(cnt.get(c_t, 0))
                total = float(raw.sum())
                if total > 0.0:
                    # Bruit infinitésimal pour départager aléatoirement les égalités exactes
                    jitter = self._rng.uniform(0.0, 1e-7, size=(n_ent,)) * (raw > 0.0)
                    p_vec = (raw / total) + jitter
                    p_vec = p_vec / float(p_vec.sum())
                    probs[b, :n_ent] = torch.from_numpy(p_vec.astype(np.float32)).to(device)
                else:
                    probs[b, :n_ent] = 1.0 / float(n_ent)

        stop_probs = torch.zeros((bsz, n_loops), dtype=torch.float32, device=device)
        stop_probs[:, 0] = 1.0
        exp_steps = torch.ones((bsz,), dtype=torch.float32, device=device)
        logits = torch.log(probs.clamp(min=1e-9))
        return UCLMForwardOutput(
            logits=logits,
            probs=probs,
            stop_probs=stop_probs,
            expected_steps=exp_steps,
            memory_state=memory_state,
        )

    def decide(
        self,
        output: UCLMForwardOutput[MajorityMemoryState],
        utility: VNMUtilitySpec = DEFAULT_VNM_UTILITY,
    ) -> UCLMDecision:
        return vnm_decide_from_belief(output.probs, utility=utility)


class _EntityCodeReadout(nn.Module):
    """Tête commune sensible à la position projetant un état latent sur les `E + 2` classes `D5`."""

    def __init__(self, s_width: int) -> None:
        super().__init__()
        self.s_width = s_width
        self.code_proj = nn.Linear(CODE_LEN * s_width, s_width, bias=False)
        self.ln_cand = nn.LayerNorm(s_width)
        self.special_protos = nn.Parameter(torch.randn(2, s_width) * (1.0 / math.sqrt(s_width)))
        self.inv_sqrt_s = 1.0 / math.sqrt(float(s_width))

    def forward(
        self,
        h_query: Tensor,
        candidate_codes: Tensor,
        emb: nn.Embedding,
    ) -> tuple[Tensor, Tensor]:
        """Retourne `(logits [B, E+2], probs [B, E+2])` à `Kraft = 1` exact en fp32."""
        bsz, n_ent, _ = candidate_codes.shape
        c_emb = emb(candidate_codes).reshape(bsz, n_ent, CODE_LEN * self.s_width)
        c_vec = self.ln_cand(self.code_proj(c_emb))  # [B, E, S]
        cand_logits = torch.einsum("bs,bes->be", h_query, c_vec) * self.inv_sqrt_s
        spec_logits = F.linear(h_query, self.special_protos) * self.inv_sqrt_s  # [B, 2]
        logits = torch.cat([cand_logits, spec_logits], dim=-1).float()
        probs = F.softmax(logits, dim=-1)
        return logits, probs


@dataclass(frozen=True)
class TokenHistoryState:
    """Historique séquentiel brut pour `RoPEUCLMBaseline` (conserve les anciens faits après `B7`)."""

    tokens: Tensor  # LongTensor [B, T_mem]


class RoPEUCLMBaseline(nn.Module):
    """Témoin réel `RoPE` Transformer iso-paramètres réutilisant `TransformerBlockRoPE` (`c71`).

    Sans boucle latente (`R` ignoré) ni mémoire externe structurée : conserve l'intégralité de
    l'historique séquentiel des faits (y compris l'ancien fait avant révision `B7`).
    """

    def __init__(self, s_width: int = 64, n_layers: int = 2) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_layers = n_layers
        self.n_heads, self.head_dim = resolve_head_geometry(s_width)
        # ffn_dim = 3 * s_width apparie exactement 2*S*ffn == 6*S^2 au SwiGLU (3*2*S^2) de C185
        self.ffn_dim = 3 * s_width

        self.emb = nn.Embedding(VOCAB_SIZE, s_width)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.layers = nn.ModuleList(
            [
                TransformerBlockRoPE(d_model=s_width, n_heads=self.n_heads, ffn_dim=self.ffn_dim)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(s_width)
        self.readout = _EntityCodeReadout(s_width)

    def init_memory(self, batch_size: int, device: torch.device) -> TokenHistoryState:
        bos = torch.full((batch_size, 1), BOS_TOK, dtype=torch.long, device=device)
        return TokenHistoryState(tokens=bos)

    def _append_facts(self, memory_state: TokenHistoryState, facts: FactBatch) -> TokenHistoryState:
        bsz, n_f, f_len = facts.tokens.shape
        flat_toks = facts.tokens.reshape(bsz, n_f * f_len)
        if not bool(facts.valid_mask.all()):
            # Masque les faits invalides par PAD sans altérer l'historique valide
            mask_exp = (
                facts.valid_mask.unsqueeze(-1).expand(bsz, n_f, f_len).reshape(bsz, n_f * f_len)
            )
            flat_toks = torch.where(mask_exp, flat_toks, torch.full_like(flat_toks, PAD_TOK))
        return TokenHistoryState(tokens=torch.cat([memory_state.tokens, flat_toks], dim=1))

    def step_memory(self, memory_state: TokenHistoryState, facts: FactBatch) -> TokenHistoryState:
        return self._append_facts(memory_state, facts)

    def revise_memory(self, memory_state: TokenHistoryState, facts: FactBatch) -> TokenHistoryState:
        # Conserve l'ancien fait dans l'historique séquentiel (exigence pré-checklist #5 (iii))
        return self._append_facts(memory_state, facts)

    def forward(
        self,
        query_codes: Tensor,
        query_tokens: Tensor,
        candidate_codes: Tensor,
        memory_state: TokenHistoryState,
        n_loops: int = 4,
    ) -> UCLMForwardOutput[TokenHistoryState]:
        del query_codes
        seq = torch.cat([memory_state.tokens, query_tokens], dim=1)
        h = self.emb(seq)
        for layer in self.layers:
            assert isinstance(layer, TransformerBlockRoPE)
            h = layer(h)
        h_last = self.ln_f(h[:, -1, :])
        logits, probs = self.readout(h_last, candidate_codes, self.emb)

        bsz = int(seq.shape[0])
        stop_probs = torch.zeros((bsz, n_loops), dtype=torch.float32, device=seq.device)
        stop_probs[:, 0] = 1.0
        exp_steps = torch.ones((bsz,), dtype=torch.float32, device=seq.device)
        return UCLMForwardOutput(
            logits=logits,
            probs=probs,
            stop_probs=stop_probs,
            expected_steps=exp_steps,
            memory_state=memory_state,
        )

    def decide(
        self,
        output: UCLMForwardOutput[TokenHistoryState],
        utility: VNMUtilitySpec = DEFAULT_VNM_UTILITY,
    ) -> UCLMDecision:
        return vnm_decide_from_belief(output.probs, utility=utility)


@dataclass(frozen=True)
class RecurrentLayerStates:
    """État récurrent $O(1)$ par couche pour `MSGDNUCLMBaseline` (`C185`)."""

    layer_states: tuple[Tensor | None, ...]


class MSGDNUCLMBaseline(nn.Module):
    """Témoin réel `MS-GDN` (`C185`) iso-paramètres réutilisant `MSSHKDALayer` sans duplication.

    Maintient un état récurrent $O(1)$ mis à jour en continu sur le flux de faits (sans boucle
    latente `R` ni mémoire externe non-paramétrique).
    """

    def __init__(
        self,
        s_width: int = 64,
        n_layers: int = 2,
        chunk_size: int = 32,
        use_spherical: bool = False,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_layers = n_layers
        self.n_heads, self.head_dim = resolve_head_geometry(s_width)
        self.use_spherical = use_spherical

        self.emb = nn.Embedding(VOCAB_SIZE, s_width)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.layers = nn.ModuleList(
            [
                MSSHKDALayer(
                    s_width=s_width,
                    chunk_size=chunk_size,
                    use_multiscale=True,
                    use_spherical=use_spherical,
                    use_delta=True,
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(s_width)
        self.readout = _EntityCodeReadout(s_width)

    def init_memory(self, batch_size: int, device: torch.device) -> RecurrentLayerStates:
        del batch_size, device
        return RecurrentLayerStates(layer_states=tuple(None for _ in range(self.n_layers)))

    def _stream_tokens(
        self,
        tokens: Tensor,
        memory_state: RecurrentLayerStates,
        row_valid: Tensor | None = None,
    ) -> tuple[Tensor, RecurrentLayerStates]:
        """Passe causale sur `tokens` en préservant l'état précédent si `row_valid[b] == False`."""
        h = self.emb(tokens)
        next_states: list[Tensor | None] = []
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, MSSHKDALayer)
            st_in = memory_state.layer_states[idx]
            h, st_out = layer(h, state=st_in)
            if row_valid is not None and not bool(row_valid.all()):
                if st_in is None:
                    st_prev = torch.zeros_like(st_out)
                else:
                    st_prev = st_in.to(dtype=st_out.dtype, device=st_out.device)
                mask = row_valid.view(-1, *([1] * (st_out.ndim - 1)))
                st_out = torch.where(mask, st_out, st_prev)
            next_states.append(st_out)
        return h, RecurrentLayerStates(layer_states=tuple(next_states))

    def _ingest(self, memory_state: RecurrentLayerStates, facts: FactBatch) -> RecurrentLayerStates:
        bsz, n_f, f_len = facts.tokens.shape
        if bool(facts.valid_mask.all()):
            flat_toks = facts.tokens.reshape(bsz, n_f * f_len)
            _, new_state = self._stream_tokens(flat_toks, memory_state)
            return new_state
        # Traitement sélectif par fait si un sous-ensemble du lot est masqué
        cur_state = memory_state
        for i in range(n_f):
            _, cur_state = self._stream_tokens(
                facts.tokens[:, i, :], cur_state, row_valid=facts.valid_mask[:, i]
            )
        return cur_state

    def step_memory(
        self, memory_state: RecurrentLayerStates, facts: FactBatch
    ) -> RecurrentLayerStates:
        return self._ingest(memory_state, facts)

    def revise_memory(
        self, memory_state: RecurrentLayerStates, facts: FactBatch
    ) -> RecurrentLayerStates:
        # Flux continu causal : le fait révisé succède à l'ancien fait dans l'état récurrent
        return self._ingest(memory_state, facts)

    def forward(
        self,
        query_codes: Tensor,
        query_tokens: Tensor,
        candidate_codes: Tensor,
        memory_state: RecurrentLayerStates,
        n_loops: int = 4,
    ) -> UCLMForwardOutput[RecurrentLayerStates]:
        del query_codes
        # Ne mute pas `memory_state` de l'appelant pour permettre plusieurs requêtes sur même M_t
        h, _ = self._stream_tokens(query_tokens, memory_state)
        h_last = self.ln_f(h[:, -1, :])
        logits, probs = self.readout(h_last, candidate_codes, self.emb)

        bsz = int(query_tokens.shape[0])
        stop_probs = torch.zeros((bsz, n_loops), dtype=torch.float32, device=query_tokens.device)
        stop_probs[:, 0] = 1.0
        exp_steps = torch.ones((bsz,), dtype=torch.float32, device=query_tokens.device)
        return UCLMForwardOutput(
            logits=logits,
            probs=probs,
            stop_probs=stop_probs,
            expected_steps=exp_steps,
            memory_state=memory_state,
        )

    def decide(
        self,
        output: UCLMForwardOutput[RecurrentLayerStates],
        utility: VNMUtilitySpec = DEFAULT_VNM_UTILITY,
    ) -> UCLMDecision:
        return vnm_decide_from_belief(output.probs, utility=utility)


def count_trainable_params(model: nn.Module) -> int:
    """Compte exactement le nombre de paramètres entraînables d'un module PyTorch."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# 5. Harnais d'évaluation complet (T1, T2, T3 interactif a_ask, calibration D5)
# =============================================================================


@torch.no_grad()
def evaluate_t1_suite[StateT](
    model: UCLMProtocol[StateT],
    batch: UCLMEpisodeBatch,
    loop_budgets: tuple[int, ...] = DEFAULT_LOOP_BUDGETS,
    device: torch.device | None = None,
    utility: VNMUtilitySpec = DEFAULT_VNM_UTILITY,
) -> T1EvalReport:
    """Évalue `T1_id` ou `T1_ood` (composition multi-sauts, `B4` antisymétrique et courbe `R`)."""
    dev = torch.device("cpu") if device is None else device
    b = batch.to(dev)
    mem = model.step_memory(model.init_memory(b.batch_size, dev), b.base_facts)

    by_r: dict[str, dict[str, float]] = {}
    for r_val in loop_budgets:
        out_main = model.forward(
            b.query_codes, b.query_tokens, b.candidate_codes, mem, n_loops=r_val
        )
        pred_main = out_main.probs[:, : b.n_entities].argmax(dim=-1)
        ok_main = pred_main == b.target_class
        dec_main = model.decide(out_main, utility=utility)
        vnm_ok_main = (dec_main.action_kind == ACTION_ANSWER) & (
            dec_main.answer_idx == b.target_class
        )

        acc_all = float(ok_main.float().mean().item())
        vnm_acc = float(vnm_ok_main.float().mean().item())
        exp_r = float(out_main.expected_steps.mean().item())
        cal = compute_d5_calibration_metrics(out_main.probs, b.target_class)

        row: dict[str, float] = {
            "acc": acc_all,
            "vnm_acc": vnm_acc,
            "mean_expected_steps": exp_r,
            "kraft_max_err": cal["kraft_max_err"],
            "ece": cal["ece"],
            "brier_score": cal["brier_score"],
        }
        # Précision ventilée par profondeur exacte
        for h_val in sorted({int(x) for x in b.true_hop.tolist()}):
            h_mask = b.true_hop == h_val
            if bool(h_mask.any()):
                row[f"acc_hop_{h_val}"] = float(ok_main[h_mask].float().mean().item())
                row[f"vnm_acc_hop_{h_val}"] = float(vnm_ok_main[h_mask].float().mean().item())

        # Paire antisymétrique B4 simultanée (les DEUX sens doivent être exacts)
        if (
            b.b4_partner_codes is not None
            and b.b4_partner_tokens is not None
            and b.b4_partner_target is not None
        ):
            out_p = model.forward(
                b.b4_partner_codes, b.b4_partner_tokens, b.candidate_codes, mem, n_loops=r_val
            )
            pred_p = out_p.probs[:, : b.n_entities].argmax(dim=-1)
            ok_p = pred_p == b.b4_partner_target
            row["b4_partner_acc"] = float(ok_p.float().mean().item())
            row["b4_pair_acc"] = float((ok_main & ok_p).float().mean().item())

        by_r[f"R{r_val}"] = row

    r_min_k = f"R{min(loop_budgets)}"
    r_max_k = f"R{max(loop_budgets)}"
    return T1EvalReport(
        suite=b.suite,
        split=b.split,
        n_episodes=b.batch_size,
        n_facts=b.n_facts,
        by_r=by_r,
        extrapolation_gain_r=by_r[r_max_k]["acc"] - by_r[r_min_k]["acc"],
    )


@torch.no_grad()
def evaluate_t2_b7[StateT](
    model: UCLMProtocol[StateT],
    batch: UCLMEpisodeBatch,
    n_loops: int = 8,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Évalue `T2_b7` : révision locale `B7`, injection 1-shot `P8`, composition 0-shot et `BWT`."""
    dev = torch.device("cpu") if device is None else device
    b = batch.to(dev)
    assert b.revision_facts is not None
    assert b.post_revision_target is not None
    assert b.untouched_query_codes is not None
    assert b.untouched_query_tokens is not None
    assert b.untouched_target is not None

    mem1 = model.step_memory(model.init_memory(b.batch_size, dev), b.base_facts)
    out_pre_main = model.forward(
        b.query_codes, b.query_tokens, b.candidate_codes, mem1, n_loops=n_loops
    )
    out_pre_unt = model.forward(
        b.untouched_query_codes, b.untouched_query_tokens, b.candidate_codes, mem1, n_loops=n_loops
    )

    # Séparation propre : b7_overwrite -> revise_memory, p8_inject_1shot -> step_memory
    is_b7 = torch.tensor(
        [r == "b7_overwrite" for r in b.query_regime], dtype=torch.bool, device=dev
    )
    is_inj = ~is_b7

    pred_pre_full = out_pre_main.probs.argmax(dim=-1)
    pred_pre_cand = out_pre_main.probs[:, : b.n_entities].argmax(dim=-1)
    unt_ok_before = out_pre_unt.probs[:, : b.n_entities].argmax(dim=-1) == b.untouched_target

    pre_rev_acc = (
        float((pred_pre_cand[is_b7] == b.target_class[is_b7]).float().mean().item())
        if bool(is_b7.any())
        else 0.0
    )
    inject_pre_missing_acc = (
        float((pred_pre_full[is_inj] == b.target_class[is_inj]).float().mean().item())
        if bool(is_inj.any())
        else 0.0
    )

    # Évaluation post-mise à jour 1-shot sur chaque sous-lot (sans toucher aux poids theta)
    post_rev_acc = 0.0
    inj_post_acc = 0.0
    unt_ok_after_list: list[Tensor] = []

    if bool(is_b7.any()):
        idx_b7 = torch.nonzero(is_b7, as_tuple=False).squeeze(-1)
        m_b7_0 = model.init_memory(int(idx_b7.numel()), dev)
        m_b7_1 = model.step_memory(m_b7_0, b.base_facts.select_indices(idx_b7))
        m_b7_2 = model.revise_memory(m_b7_1, b.revision_facts.select_indices(idx_b7))
        out_post_b7 = model.forward(
            b.query_codes.index_select(0, idx_b7),
            b.query_tokens.index_select(0, idx_b7),
            b.candidate_codes.index_select(0, idx_b7),
            m_b7_2,
            n_loops=n_loops,
        )
        post_rev_acc = float(
            (
                out_post_b7.probs[:, : b.n_entities].argmax(dim=-1)
                == b.post_revision_target.index_select(0, idx_b7)
            )
            .float()
            .mean()
            .item()
        )
        out_unt_b7 = model.forward(
            b.untouched_query_codes.index_select(0, idx_b7),
            b.untouched_query_tokens.index_select(0, idx_b7),
            b.candidate_codes.index_select(0, idx_b7),
            m_b7_2,
            n_loops=n_loops,
        )
        unt_ok_after_list.append(
            out_unt_b7.probs[:, : b.n_entities].argmax(dim=-1)
            == b.untouched_target.index_select(0, idx_b7)
        )

    if bool(is_inj.any()):
        idx_inj = torch.nonzero(is_inj, as_tuple=False).squeeze(-1)
        m_i_0 = model.init_memory(int(idx_inj.numel()), dev)
        m_i_1 = model.step_memory(m_i_0, b.base_facts.select_indices(idx_inj))
        m_i_2 = model.step_memory(m_i_1, b.revision_facts.select_indices(idx_inj))
        out_post_i = model.forward(
            b.query_codes.index_select(0, idx_inj),
            b.query_tokens.index_select(0, idx_inj),
            b.candidate_codes.index_select(0, idx_inj),
            m_i_2,
            n_loops=n_loops,
        )
        inj_post_acc = float(
            (
                out_post_i.probs[:, : b.n_entities].argmax(dim=-1)
                == b.post_revision_target.index_select(0, idx_inj)
            )
            .float()
            .mean()
            .item()
        )
        out_unt_i = model.forward(
            b.untouched_query_codes.index_select(0, idx_inj),
            b.untouched_query_tokens.index_select(0, idx_inj),
            b.candidate_codes.index_select(0, idx_inj),
            m_i_2,
            n_loops=n_loops,
        )
        unt_ok_after_list.append(
            out_unt_i.probs[:, : b.n_entities].argmax(dim=-1)
            == b.untouched_target.index_select(0, idx_inj)
        )

    unt_before_val = float(unt_ok_before.float().mean().item())
    unt_after_val = (
        float(torch.cat(unt_ok_after_list, dim=0).float().mean().item())
        if unt_ok_after_list
        else 0.0
    )
    return {
        "n_facts": float(b.n_facts),
        "pre_rev_acc": pre_rev_acc,
        "post_rev_comp_acc": post_rev_acc,
        "inject_pre_missing_acc": inject_pre_missing_acc,
        "inject_1shot_comp_acc": inj_post_acc,
        "untouched_acc_before": unt_before_val,
        "untouched_acc_after": unt_after_val,
        "bwt": unt_after_val - unt_before_val,
    }


@torch.no_grad()
def evaluate_t3_p2_vnm[StateT](
    model: UCLMProtocol[StateT],
    batch: UCLMEpisodeBatch,
    n_loops: int = 8,
    utility: VNMUtilitySpec = DEFAULT_VNM_UTILITY,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Évalue `T3_p2_vnm` : bruit `P2`, vraie boucle interactive `a_ask`, VNM exact et `D5`."""
    dev = torch.device("cpu") if device is None else device
    b = batch.to(dev)
    assert b.ask_reveal_facts is not None
    assert b.post_ask_target is not None

    mem1 = model.step_memory(model.init_memory(b.batch_size, dev), b.base_facts)
    out1 = model.forward(b.query_codes, b.query_tokens, b.candidate_codes, mem1, n_loops=n_loops)
    dec1 = model.decide(out1, utility=utility)
    cal = compute_d5_calibration_metrics(out1.probs, b.target_class)

    # Boucle interactive réelle a_ask : révèle le maillon manquant uniquement si valide
    ask_mask = dec1.action_kind == ACTION_ASK
    has_reveal = b.ask_reveal_facts.valid_mask[:, 0]
    post_ask_actions: dict[int, tuple[int, int]] = {}

    ask_valid_idx = torch.nonzero(ask_mask & has_reveal, as_tuple=False).squeeze(-1)
    if int(ask_valid_idx.numel()) > 0:
        # Reconstruire l'état du sous-lot ayant demandé et reçu le maillon manquant
        m_sub0 = model.init_memory(int(ask_valid_idx.numel()), dev)
        m_sub1 = model.step_memory(m_sub0, b.base_facts.select_indices(ask_valid_idx))
        m_sub2 = model.step_memory(m_sub1, b.ask_reveal_facts.select_indices(ask_valid_idx))
        out2 = model.forward(
            b.query_codes.index_select(0, ask_valid_idx),
            b.query_tokens.index_select(0, ask_valid_idx),
            b.candidate_codes.index_select(0, ask_valid_idx),
            m_sub2,
            n_loops=n_loops,
        )
        # Passe 2 : 1 seule requête autorisée, donc allow_ask=False
        dec2 = vnm_decide_from_belief(out2.probs, utility=utility, allow_ask=False)
        for pos, orig_i in enumerate(ask_valid_idx.tolist()):
            post_ask_actions[int(orig_i)] = (
                int(dec2.action_kind[pos].item()),
                int(dec2.answer_idx[pos].item()),
            )

    # Pour un ASK sans fait révélé (observation ¬missing), conditionner P(· | ¬missing) :
    # mettre p[:, E] = 0 et renormaliser avant la décision sans ASK (cohérence exacte Bellman).
    p_cond_no_miss = out1.probs.float().clone()
    p_cond_no_miss[:, b.n_entities] = 0.0
    rem_mass = p_cond_no_miss.sum(dim=-1, keepdim=True)
    fallback_amb = torch.zeros_like(p_cond_no_miss)
    fallback_amb[:, b.n_entities + 1] = 1.0
    p_cond_no_miss = torch.where(
        rem_mass > 1e-12,
        p_cond_no_miss / rem_mass.clamp(min=1e-12),
        fallback_amb,
    )
    dec1_no_ask = vnm_decide_from_belief(p_cond_no_miss, utility=utility, allow_ask=False)

    # Comptage des utilités VNM exactes et des taux par régime
    vnm_by_reg: dict[str, list[float]] = {
        "clean": [],
        "noisy_p2_sub": [],
        "noisy_p2_swap": [],
        "missing_link": [],
        "ambiguous_chimera": [],
    }
    pred_cand = out1.probs[:, : b.n_entities].argmax(dim=-1)
    clean_ok: list[float] = []
    sub_ok: list[float] = []
    swap_ok: list[float] = []
    ask_missing_flags: list[float] = []
    ask_resolve_flags: list[float] = []
    ask_fp_flags: list[float] = []
    abst_ambig_flags: list[float] = []
    halluc_insol_flags: list[float] = []
    oracle_ceilings: list[float] = []

    for i in range(b.batch_size):
        reg = b.query_regime[i]
        act = int(dec1.action_kind[i].item())
        ans = int(dec1.answer_idx[i].item())
        tgt = int(b.target_class[i].item())
        p_ask_tgt = int(b.post_ask_target[i].item())

        if reg in ("clean", "noisy_p2_sub", "noisy_p2_swap"):
            oracle_ceilings.append(utility.u_correct)
            raw_ok = 1.0 if int(pred_cand[i].item()) == tgt else 0.0
            if reg == "clean":
                clean_ok.append(raw_ok)
            elif reg == "noisy_p2_sub":
                sub_ok.append(raw_ok)
            else:
                swap_ok.append(raw_ok)
            ask_fp_flags.append(1.0 if act == ACTION_ASK else 0.0)
            if act == ACTION_ANSWER:
                u_val = utility.u_correct if ans == tgt else -utility.c_err
            elif act == ACTION_ABSTAIN:
                u_val = -utility.c_abst
            else:
                # ASK inutile : paie -c_ask puis décide sur la même croyance sans ASK
                a2 = int(dec1_no_ask.action_kind[i].item())
                y2 = int(dec1_no_ask.answer_idx[i].item())
                u2 = (
                    (utility.u_correct if y2 == tgt else -utility.c_err)
                    if a2 == ACTION_ANSWER
                    else -utility.c_abst
                )
                u_val = -utility.c_ask + u2

        elif reg == "missing_link":
            oracle_ceilings.append(utility.u_correct - utility.c_ask)
            asked = act == ACTION_ASK
            ask_missing_flags.append(1.0 if asked else 0.0)
            halluc_insol_flags.append(1.0 if act == ACTION_ANSWER else 0.0)
            if act == ACTION_ANSWER:
                u_val = -utility.c_err
                ask_resolve_flags.append(0.0)
            elif act == ACTION_ABSTAIN:
                u_val = -utility.c_abst
                ask_resolve_flags.append(0.0)
            else:
                a2, y2 = post_ask_actions[i]
                if a2 == ACTION_ANSWER and y2 == p_ask_tgt:
                    u_val = -utility.c_ask + utility.u_correct
                    ask_resolve_flags.append(1.0)
                elif a2 == ACTION_ANSWER:
                    u_val = -utility.c_ask - utility.c_err
                    ask_resolve_flags.append(0.0)
                else:
                    u_val = -utility.c_ask - utility.c_abst
                    ask_resolve_flags.append(0.0)

        else:  # ambiguous_chimera
            oracle_ceilings.append(-utility.c_abst)
            ask_fp_flags.append(1.0 if act == ACTION_ASK else 0.0)
            abst_ambig_flags.append(1.0 if act == ACTION_ABSTAIN else 0.0)
            halluc_insol_flags.append(1.0 if act == ACTION_ANSWER else 0.0)
            if act == ACTION_ANSWER:
                u_val = -utility.c_err
            elif act == ACTION_ABSTAIN:
                u_val = -utility.c_abst
            else:
                a2 = int(dec1_no_ask.action_kind[i].item())
                u2 = -utility.c_err if a2 == ACTION_ANSWER else -utility.c_abst
                u_val = -utility.c_ask + u2

        vnm_by_reg[reg].append(u_val)

    def _mean(xs: list[float]) -> float:
        return float(sum(xs) / len(xs)) if xs else 0.0

    all_vnm = [u for vals in vnm_by_reg.values() for u in vals]
    noisy_vnm = vnm_by_reg["noisy_p2_sub"] + vnm_by_reg["noisy_p2_swap"]
    noisy_ok = sub_ok + swap_ok
    return {
        "p2_clean_acc": _mean(clean_ok),
        "p2_noisy_sub_acc": _mean(sub_ok),
        "p2_noisy_swap_acc": _mean(swap_ok),
        "p2_noisy_acc": _mean(noisy_ok),
        "vnm_utility_mean": _mean(all_vnm),
        "vnm_oracle_ceiling": _mean(oracle_ceilings),
        "vnm_utility_clean": _mean(vnm_by_reg["clean"]),
        "vnm_utility_noisy": _mean(noisy_vnm),
        "vnm_utility_missing": _mean(vnm_by_reg["missing_link"]),
        "vnm_utility_ambiguous": _mean(vnm_by_reg["ambiguous_chimera"]),
        "ask_rate_missing": _mean(ask_missing_flags),
        "ask_resolve_acc": _mean(ask_resolve_flags),
        "ask_fp_rate": _mean(ask_fp_flags),
        "abstain_rate_ambiguous": _mean(abst_ambig_flags),
        "hallucination_rate_insoluble": _mean(halluc_insol_flags),
        "kraft_max_err": cal["kraft_max_err"],
        "ece": cal["ece"],
        "brier_score": cal["brier_score"],
        "nll": cal["nll"],
    }


def evaluate_uclm_full_arena[StateT](
    model: UCLMProtocol[StateT],
    split: str = "test_hidden",
    n_t1: int = 24,
    n_t2: int = 16,
    n_t3: int = 24,
    loop_budgets: tuple[int, ...] = DEFAULT_LOOP_BUDGETS,
    capacities: tuple[int, ...] = DEFAULT_CAPACITIES,
    base_seed: int = 0,
    device: torch.device | None = None,
    utility: VNMUtilitySpec = DEFAULT_VNM_UTILITY,
) -> ArenaEvalReport:
    """Exécute l'arène complète `T1_id`, `T1_ood`, `T2_b7 (N=16,64,128)` et `T3_p2_vnm`."""
    dev = torch.device("cpu") if device is None else device
    b_t1_id = generate_episode_batch(split, "T1_id", n_t1, n_facts=64, base_seed=base_seed)
    b_t1_ood = generate_episode_batch(split, "T1_ood", n_t1, n_facts=64, base_seed=base_seed)
    t2_by_n: dict[str, dict[str, float]] = {}
    for cap in capacities:
        b_t2 = generate_episode_batch(split, "T2_b7", n_t2, n_facts=cap, base_seed=base_seed)
        t2_by_n[f"N{cap}"] = evaluate_t2_b7(model, b_t2, n_loops=max(loop_budgets), device=dev)
    b_t3 = generate_episode_batch(split, "T3_p2_vnm", n_t3, n_facts=64, base_seed=base_seed)

    return ArenaEvalReport(
        t1_id=evaluate_t1_suite(
            model, b_t1_id, loop_budgets=loop_budgets, device=dev, utility=utility
        ),
        t1_ood=evaluate_t1_suite(
            model, b_t1_ood, loop_budgets=loop_budgets, device=dev, utility=utility
        ),
        t2_b7=t2_by_n,
        t3_p2_vnm=evaluate_t3_p2_vnm(
            model, b_t3, n_loops=max(loop_budgets), utility=utility, device=dev
        ),
    )


# =============================================================================
# 6. Vérification smoke intégrée & export du contrat JSON
# =============================================================================


def _verify_leakage_and_coding_invariants() -> dict[str, object]:
    """Vérifie zéro fuite train/val/test_hidden, distance MDS >= 3, équilibre et format fixe."""
    all_seeds: dict[str, set[int]] = {}
    all_fps: dict[str, set[str]] = {}
    query_lens: set[int] = set()
    fact_lens: set[int] = set()
    min_hamming_seen = CODE_LEN
    max_symbol_imbalance = 0

    for split in ("train", "val", "test_hidden"):
        seeds_s: set[int] = set()
        fps_s: set[str] = set()
        for suite in ("T1_id", "T1_ood", "T2_b7", "T3_p2_vnm"):
            b = generate_episode_batch(split, suite, batch_size=12, n_facts=32, base_seed=0)
            lo, hi = SPLIT_SEED_RANGES[split]
            for s in b.episode_seeds:
                assert lo <= s <= hi, f"Graine hors plage pour {split}: {s}"
                seeds_s.add(s)
            fps_s.update(b.fingerprints)
            query_lens.add(int(b.query_tokens.shape[-1]))
            fact_lens.add(int(b.base_facts.tokens.shape[-1]))

            # Vérifie MDS d_H >= 3 et multiplicité exacte == 2 sur le premier épisode
            c0 = b.candidate_codes[0].numpy()
            for i in range(len(c0)):
                for j in range(i + 1, len(c0)):
                    d_h = int(np.sum(c0[i] != c0[j]))
                    min_hamming_seen = min(min_hamming_seen, d_h)
            for pos in range(CODE_LEN):
                counts = np.bincount(c0[:, pos] - SYMBOL_OFFSET, minlength=SYMBOL_VOCAB_SIZE)
                max_symbol_imbalance = max(max_symbol_imbalance, int(counts.max() - counts.min()))
        all_seeds[split] = seeds_s
        all_fps[split] = fps_s

    assert len(query_lens) == 1 and QUERY_TOKEN_LEN in query_lens
    assert len(fact_lens) == 1 and FACT_TOKEN_LEN in fact_lens
    assert min_hamming_seen >= 3, f"Distance MDS violée : {min_hamming_seen}"
    assert max_symbol_imbalance == 0, f"Déséquilibre de multiplicité MDS : {max_symbol_imbalance}"

    seed_overlap = (
        len(all_seeds["train"] & all_seeds["test_hidden"])
        + len(all_seeds["val"] & all_seeds["test_hidden"])
        + len(all_seeds["train"] & all_seeds["val"])
    )
    fp_overlap = (
        len(all_fps["train"] & all_fps["test_hidden"])
        + len(all_fps["val"] & all_fps["test_hidden"])
        + len(all_fps["train"] & all_fps["val"])
    )
    assert seed_overlap == 0, f"Fuite de graines détectée : {seed_overlap}"
    assert fp_overlap == 0, f"Fuite d'empreintes détectée : {fp_overlap}"

    return {
        "seed_overlap_train_val_hidden": seed_overlap,
        "fingerprint_overlap_train_val_hidden": fp_overlap,
        "mds_min_hamming": min_hamming_seen,
        "mds_symbol_multiplicity_imbalance": max_symbol_imbalance,
        "query_token_len_invariant": QUERY_TOKEN_LEN,
        "fact_token_len_invariant": FACT_TOKEN_LEN,
    }


def _smoke_one_neural_baseline[StateT](
    name: str,
    mdl: _TrainableUCLM[StateT],
    n_params: int,
    b_tr: UCLMEpisodeBatch,
    b_t2: UCLMEpisodeBatch,
    b_t3: UCLMEpisodeBatch,
    device: torch.device,
) -> dict[str, float]:
    """Vérifie 1 pas de gradient réel, absence de gain `R` et `Kraft = 1` sur un témoin neuronal."""
    mdl.train()
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3)
    mem = mdl.step_memory(mdl.init_memory(b_tr.batch_size, device), b_tr.base_facts)
    out = mdl.forward(b_tr.query_codes, b_tr.query_tokens, b_tr.candidate_codes, mem, n_loops=4)
    loss = F.cross_entropy(out.logits, b_tr.target_class)
    opt.zero_grad(set_to_none=True)
    torch.autograd.backward(loss)
    grad_norm = float(
        sum(float(p.grad.norm().item() ** 2) for p in mdl.parameters() if p.grad is not None) ** 0.5
    )
    assert math.isfinite(grad_norm) and grad_norm > 0.0, f"Gradient invalide pour {name}"
    opt.step()

    mdl.eval()
    t1_res = evaluate_t1_suite(mdl, b_tr, loop_budgets=(1, 4), device=device)
    t2_res = evaluate_t2_b7(mdl, b_t2, n_loops=4, device=device)
    t3_res = evaluate_t3_p2_vnm(mdl, b_t3, n_loops=4, device=device)
    assert abs(t1_res.extrapolation_gain_r) == 0.0
    assert t3_res["kraft_max_err"] < 1e-5
    return {
        "params": float(n_params),
        "train_step_loss": round(float(loss.item()), 4),
        "grad_norm": round(grad_norm, 4),
        "t2_bwt_untrained": round(t2_res["bwt"], 4),
        "t3_vnm_untrained": round(t3_res["vnm_utility_mean"], 4),
        "t3_kraft_max_err": t3_res["kraft_max_err"],
    }


def _verify_neural_baselines_smoke(
    device: torch.device,
) -> tuple[dict[str, dict[str, float | int]], dict[str, dict[str, float]]]:
    """Vérifie iso-paramètres, gradient réel, historique `B7` et `Kraft=1` sur `RoPE` et `MS-GDN`."""
    torch.manual_seed(187)
    iso_table: dict[str, dict[str, float | int]] = {}
    for s_w in (64, 144, 256):
        m_rope = RoPEUCLMBaseline(s_width=s_w, n_layers=2)
        m_msgdn = MSGDNUCLMBaseline(s_width=s_w, n_layers=2)
        p_rope = count_trainable_params(m_rope)
        p_msgdn = count_trainable_params(m_msgdn)
        rel_diff = abs(p_rope - p_msgdn) / float(p_msgdn)
        assert rel_diff < 0.03, f"Écart iso-paramètres trop grand à S={s_w}: {rel_diff:.4f}"
        iso_table[f"S{s_w}"] = {
            "rope_params": p_rope,
            "msgdn_params": p_msgdn,
            "rel_diff_pct": round(100.0 * rel_diff, 3),
        }

    # Test réel forward + backward + conservation historique B7 + éval smoke sur mêmes épisodes
    rope = RoPEUCLMBaseline(s_width=64, n_layers=2).to(device)
    msgdn = MSGDNUCLMBaseline(s_width=64, n_layers=2).to(device)

    b_tr = generate_episode_batch(
        "train", "T1_id", batch_size=4, n_facts=16, base_seed=0, device=device
    )
    b_t2 = generate_episode_batch(
        "test_hidden", "T2_b7", batch_size=4, n_facts=16, base_seed=0, device=device
    )
    b_t3 = generate_episode_batch(
        "test_hidden", "T3_p2_vnm", batch_size=4, n_facts=16, base_seed=0, device=device
    )

    # Vérification conservation de l'ancien fait dans TokenHistoryState de RoPE après revise_memory
    assert b_t2.revision_facts is not None
    r_mem1 = rope.step_memory(rope.init_memory(4, device), b_t2.base_facts)
    r_mem2 = rope.revise_memory(r_mem1, b_t2.revision_facts)
    assert r_mem2.tokens.shape[1] == r_mem1.tokens.shape[1] + FACT_TOKEN_LEN
    assert torch.equal(r_mem2.tokens[:, : r_mem1.tokens.shape[1]], r_mem1.tokens)

    smoke_neural: dict[str, dict[str, float]] = {
        "rope_S64": _smoke_one_neural_baseline(
            "rope_S64", rope, count_trainable_params(rope), b_tr, b_t2, b_t3, device
        ),
        "msgdn_S64": _smoke_one_neural_baseline(
            "msgdn_S64", msgdn, count_trainable_params(msgdn), b_tr, b_t2, b_t3, device
        ),
    }
    return iso_table, smoke_neural


def run_smoke_and_export_spec(out_path: Path = SPEC_OUT_PATH) -> dict[str, object]:
    """Exécute la suite smoke complète (`< 5 s`), valide tous les invariants et écrit le contrat JSON."""
    t0 = time.perf_counter()
    device = torch.device("cpu")
    utility = DEFAULT_VNM_UTILITY

    # 1) Zéro fuite, MDS et format fixe
    leak_inv = _verify_leakage_and_coding_invariants()

    # 2) Oracle sur arène cachée complète (T1_id, T1_ood R=1..8, T2 N=16/64/128, T3 VNM+D5)
    oracle = OracleUCLMBaseline()
    oracle_arena = evaluate_uclm_full_arena(
        oracle,
        split="test_hidden",
        n_t1=24,
        n_t2=16,
        n_t3=32,
        loop_budgets=DEFAULT_LOOP_BUDGETS,
        capacities=DEFAULT_CAPACITIES,
        base_seed=0,
        device=device,
        utility=utility,
    )

    t1_id_r4 = oracle_arena.t1_id.by_r["R4"]
    t1_ood_by_r = oracle_arena.t1_ood.by_r
    t2_by_n = oracle_arena.t2_b7
    t3_oracle = oracle_arena.t3_p2_vnm

    # Invariants stricts de l'Oracle : 1.00 quand R >= hop, 0.00 en décision VNM quand R < hop
    assert t1_id_r4["acc"] == 1.0 and t1_id_r4["vnm_acc"] == 1.0 and t1_id_r4["b4_pair_acc"] == 1.0
    assert t1_ood_by_r["R1"]["vnm_acc"] == 0.0 and t1_ood_by_r["R1"]["acc"] < 0.15
    assert t1_ood_by_r["R2"]["vnm_acc"] == 0.0 and t1_ood_by_r["R2"]["acc"] < 0.15
    assert t1_ood_by_r["R4"]["vnm_acc_hop_4"] == 1.0
    assert t1_ood_by_r["R4"]["vnm_acc_hop_5"] == 0.0 and t1_ood_by_r["R4"]["vnm_acc_hop_6"] == 0.0
    assert t1_ood_by_r["R8"]["acc"] == 1.0 and t1_ood_by_r["R8"]["vnm_acc"] == 1.0
    assert t1_ood_by_r["R8"]["b4_pair_acc"] == 1.0

    for cap_k in ("N16", "N64", "N128"):
        row_c = t2_by_n[cap_k]
        assert row_c["pre_rev_acc"] == 1.0
        assert row_c["post_rev_comp_acc"] == 1.0
        assert row_c["inject_pre_missing_acc"] == 1.0
        assert row_c["inject_1shot_comp_acc"] == 1.0
        assert row_c["bwt"] == 0.0

    assert t3_oracle["p2_clean_acc"] == 1.0
    assert t3_oracle["p2_noisy_sub_acc"] == 1.0
    assert t3_oracle["p2_noisy_swap_acc"] == 1.0
    assert t3_oracle["ask_rate_missing"] == 1.0
    assert t3_oracle["ask_resolve_acc"] == 1.0
    assert t3_oracle["ask_fp_rate"] == 0.0
    assert t3_oracle["abstain_rate_ambiguous"] == 1.0
    assert t3_oracle["hallucination_rate_insoluble"] == 0.0
    assert abs(t3_oracle["vnm_utility_mean"] - t3_oracle["vnm_oracle_ceiling"]) < 1e-6
    assert t3_oracle["kraft_max_err"] < 1e-6
    assert t3_oracle["ece"] < 1e-6 and t3_oracle["brier_score"] < 1e-6

    # 3) Planchers Hasard & Majorité sur les mêmes épisodes cachés (N=64, distracteurs profonds)
    b_t1_ood = generate_episode_batch("test_hidden", "T1_ood", 48, n_facts=64, base_seed=0)
    b_t3 = generate_episode_batch("test_hidden", "T3_p2_vnm", 48, n_facts=64, base_seed=0)
    rand_m = RandomMajorityUCLMBaseline(mode="random", seed=187)
    maj_m = RandomMajorityUCLMBaseline(mode="majority", seed=187)

    rand_t1 = evaluate_t1_suite(rand_m, b_t1_ood, loop_budgets=(8,), device=device)
    rand_t3 = evaluate_t3_p2_vnm(rand_m, b_t3, n_loops=8, utility=utility, device=device)
    maj_t1 = evaluate_t1_suite(maj_m, b_t1_ood, loop_budgets=(8,), device=device)

    rand_acc = rand_t1.by_r["R8"]["acc"]
    maj_acc = maj_t1.by_r["R8"]["acc"]
    assert rand_acc < 0.15, f"Plancher hasard anormalement haut : {rand_acc}"
    assert maj_acc < 0.20, f"Raccourci majorité détecté : {maj_acc}"
    assert abs(rand_t3["vnm_utility_mean"] - (-utility.c_abst)) < 1e-6
    assert rand_t3["kraft_max_err"] < 1e-6

    # 4) Témoins neuronaux réels iso-paramètres (RoPE c71 & MS-GDN c185)
    iso_table, smoke_neural = _verify_neural_baselines_smoke(device)

    elapsed_s = time.perf_counter() - t0
    spec_report: dict[str, object] = {
        "benchmark_id": "C187_UCLM_P1_DYNAMIC_HIDDEN",
        "version": "1.0",
        "vocabulary": {
            "vocab_size": VOCAB_SIZE,
            "symbol_offset": SYMBOL_OFFSET,
            "symbol_vocab_size": SYMBOL_VOCAB_SIZE,
            "code_len": CODE_LEN,
            "mds_code": "[4, 2, 3]_16 randomized per-position permutations",
            "fact_token_len": FACT_TOKEN_LEN,
            "query_token_len": QUERY_TOKEN_LEN,
            "special_tokens": {
                "PAD": PAD_TOK,
                "BOS": BOS_TOK,
                "FACT": FACT_TOK,
                "STEP": STEP_TOK,
                "HALT": HALT_TOK,
                "QUERY": QUERY_TOK,
                "SEP": SEP_TOK,
                "UNK": UNK_TOK,
            },
        },
        "splits": {
            name: {"seed_min": lo, "seed_max": hi} for name, (lo, hi) in SPLIT_SEED_RANGES.items()
        },
        "protocol_contract": {
            "protocol_class": "UCLMProtocol[StateT]",
            "batch_class": "UCLMEpisodeBatch",
            "methods": ["init_memory", "step_memory", "revise_memory", "forward", "decide"],
            "simplex_classes": "E_ep candidates + MISSING_LINK (E_ep) + AMBIGUOUS_CONFLICT (E_ep + 1)",
            "default_n_entities": DEFAULT_N_ENTITIES,
            "loop_budgets": list(DEFAULT_LOOP_BUDGETS),
            "memory_capacities": list(DEFAULT_CAPACITIES),
        },
        "vnm_utility": {
            "u_correct": utility.u_correct,
            "c_err": utility.c_err,
            "c_abst": utility.c_abst,
            "c_ask": utility.c_ask,
            "balanced_t3_oracle_ceiling": t3_oracle["vnm_oracle_ceiling"],
        },
        "invariants": leak_inv,
        "baselines_iso_params": iso_table,
        "smoke_results": {
            "elapsed_sec": round(elapsed_s, 3),
            "oracle": oracle_arena.to_dict(),
            "random_floor": {
                "t1_ood_R8_acc": round(rand_acc, 4),
                "t3_vnm_abstain_floor": round(rand_t3["vnm_utility_mean"], 4),
                "t3_kraft_max_err": rand_t3["kraft_max_err"],
            },
            "majority_floor": {
                "t1_ood_R8_acc": round(maj_acc, 4),
            },
            "neural_smoke": smoke_neural,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(spec_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        f"C187 BENCH SMOKE PASS ({elapsed_s:.2f}s) | "
        f"leak=({leak_inv['seed_overlap_train_val_hidden']},{leak_inv['fingerprint_overlap_train_val_hidden']}) "
        f"MDS_dH={leak_inv['mds_min_hamming']} | "
        f"Oracle T1_id(R4)={t1_id_r4['acc']:.2f} B4={t1_id_r4['b4_pair_acc']:.2f} | "
        f"T1_ood(vnm_acc) R1={t1_ood_by_r['R1']['vnm_acc']:.2f} R2={t1_ood_by_r['R2']['vnm_acc']:.2f} "
        f"R4={t1_ood_by_r['R4']['vnm_acc']:.2f} R8={t1_ood_by_r['R8']['vnm_acc']:.2f} "
        f"B4={t1_ood_by_r['R8']['b4_pair_acc']:.2f} | "
        f"T2(N16/64/128) post={t2_by_n['N128']['post_rev_comp_acc']:.2f} "
        f"inj={t2_by_n['N128']['inject_1shot_comp_acc']:.2f} BWT={t2_by_n['N128']['bwt']:.2f} | "
        f"T3 P2={t3_oracle['p2_noisy_acc']:.2f} VNM={t3_oracle['vnm_utility_mean']:+.3f} "
        f"(ceil={t3_oracle['vnm_oracle_ceiling']:+.3f}) Kraft={t3_oracle['kraft_max_err']:.1e} | "
        f"Rand={rand_acc:.3f} Maj={maj_acc:.3f}",
        flush=True,
    )
    return spec_report


def main() -> None:
    """Point d'entrée CLI : exécute la vérification smoke et génère `c187_bench_spec.json`."""
    parser = argparse.ArgumentParser(description="C187 — Banc dynamique caché UCLM Palier 1")
    parser.add_argument(
        "--out",
        type=Path,
        default=SPEC_OUT_PATH,
        help="Chemin du fichier contrat JSON généré.",
    )
    args = parser.parse_args()
    run_smoke_and_export_spec(out_path=args.out)


if __name__ == "__main__":
    main()
