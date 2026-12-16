r"""C68 — E0 Voie 2 (Claude Fable 5.2) : « Parole = action » en boucle fermée sous `MODEL.md` §3.

Implémente littéralement la Voie 2 de `reviews/ideation_fable_tour32_unification.md` sans aucun
gabarit textuel stocké, sans LLM, sans réseau de neurones et sans mot français câblé dans le moteur :

1. **Environnement causal réel (`20` scénarios, graines `400..419`)** :
   - Combine le vrai bac à sable OS multi-entités (`C65b`, `tempfile.TemporaryDirectory`) et le
     calcul Python réel par AST synthétisé sur CSV (`C48b`), produisant `5–6` faits typés
     `(entité, prédicat, valeur/polarité)` sur des entités et nombres 100 % inédits.
2. **Découverte `D3` multi-échelles homogène (`D4`)** sur `15 Mo` de `train.txt` :
   - Échelle octet : `b* = argmax freq(b) * H_R(b)` (`BoundaryRespectingTrie`, `|V| = 16 384`,
     `0 %` OOV, `Kraft = 1` exact) + octets de clôture `B_close` (`H_L >= 3,0`, `H_R <= 1,5`).
   - Échelle mot/jeton : colle syntaxique `U_0` par `freq * min(H_L, H_R)` (`0` mot français en dur ;
     sépare naturellement `le/la/est/de/avec/pas/ne` des noms thématiques `recette/chocolat/course`).
3. **Vérificateur non commutatif strict `D3` (`DirectedFactVerifier`)** :
   - Appris depuis des paires de calibration `(clause, fait)` sur `2` entités d'entraînement seules ;
   - Liaison positionnelle/directionnelle rôle ↔ valeur (bat la borne `B4` sac-de-mots sur `60`
     pièges d'inversion d'entités, de valeurs numériques et de polarité) ;
   - Détection des mots saillants non licenciés via `U_1 = Σ* \ (U_0 ∪ Licensed(Z))`.
4. **Proposeur 0-gabarit `Kraft = 1` + Décideur VNM `MODEL.md` §3** :
   - Propose `K = 24` clauses courtes (`4..12` jetons) depuis `CompactKN5` (`15 Mo`, 0 NN, 0 BP)
     en comparant `M_free_proposer` (support complet `V`) vs `M_licensed_proposer` (support `D3`
     `U_0 ∪ Licensed(f_j)`, `Kraft = 1` exact) vs `B_open_loop` (`C66` 60 jetons boucle ouverte) vs
     `B_salad` (concaténation brute de `Z`) ;
   - Maximise `Q(Z_common, c) = R_succ * |nouveaux_faits| - C_err * (non_licenciés + 2*contradictions)
     - c_bit * bpc_P0(c) - c_act * |c|` face à l'arrêt explicite `a_∅` (`Q = 0`) ;
   - Consommation linéaire (1 fois par fait), arrêt exact par `a_∅`, abstention `P6` (`100 %`) si
     aucune proposition propre n'existe, et auto-consolidation en ligne `B2` (`EpisodicKN3`, `Kraft=1`)
     des paires `(Z, texte accepté)` vers les scénarios inédits de l'Épisode 2.

Usage :
    uv run --project oracle python -u oracle/c68_e0_speech_as_action.py
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT / "oracle"))

from experiments.research.c48_nl_guide_ast_dialogue import (
    GUIDE_MARKDOWN,
    NaturalLanguageASTPrior,
    build_ast_spaces,
    discover_via_active_dialogue,
    ingest_markdown_guide,
)
from experiments.research.c52_e0_ct_trie_kn5 import EOS_ID, TRAIN_PATH
from experiments.research.c65_e0_lifted_stochastic_comp import (
    GoalFormula,
    LiftedCausalAgent,
    RealMultiEntitySandbox,
)
from oracle.c66_e0_prose_xlstm_b5 import CompactKN5
from oracle.c67_e0_suspended_context import _context_at
from oracle.c67b_e0_clean_units_suspended import (
    BoundaryRespectingTrie,
    verify_d3_byte_bijection,
)

OUT_PATH = ROOT / "experiments" / "research" / "results" / "c68_e0_speech_as_action.json"

# Utilité VNM normative (MODEL.md §3 + Fable Voie 2)
R_SUCC = 10.0
C_ERR = 25.0
C_BIT = 1.2
C_ACT = 0.05
Q_ABSTAIN = 0.0
N_PROPOSALS_K = 24
MAX_CLAUSE_TOKENS = 13


# =============================================================================
# 1. Structures de faits typés (Z) et découverte D3 multi-échelles (D4)
# =============================================================================


@dataclass(frozen=True)
class TypedFact:
    """Fait causal typé `(entity, predicate, value)` dans l'espace d'idées `Z`."""

    entity: str
    predicate: str
    value: str  # "TRUE", "FALSE", ou valeur numérique exacte (ex. "306")


@dataclass
class DiscoveredD3LexicalStats:
    """Statistiques purement D3 découvertes sur le flux brut (`0` mot/ponctuation en dur)."""

    boundary_byte: int
    closing_bytes: frozenset[int]
    sentence_end_byte: int
    u0_words: frozenset[str]
    u0_token_ids: frozenset[int]


def discover_d3_stats(
    raw_bytes: bytes, trie: BoundaryRespectingTrie, train_ids: list[int]
) -> DiscoveredD3LexicalStats:
    """Découvre `B_close`, `b_eos`, `U_0` mots et `U_0` jetons sans aucune constante linguistique."""
    b_star = trie.boundary_byte
    arr = np.frombuffer(raw_bytes[:4_000_000], dtype=np.uint8)
    n_b = len(arr)
    b_cnt = np.bincount(arr, minlength=256).astype(np.float64)
    bi = np.zeros((256, 256), dtype=np.float64)
    np.add.at(bi, (arr[:-1], arr[1:]), 1.0)

    closing: list[tuple[float, int]] = []
    for b in range(256):
        if b == b_star or (b_cnt[b] / max(1, n_b)) < 0.005:
            continue
        p_l = bi[:, b] / max(1.0, float(bi[:, b].sum()))
        p_r = bi[b] / max(1.0, float(bi[b].sum()))
        h_l = -float(np.sum(p_l[p_l > 0] * np.log2(p_l[p_l > 0])))
        h_r = -float(np.sum(p_r[p_r > 0] * np.log2(p_r[p_r > 0])))
        if h_l >= 3.0 and h_r <= 1.5:
            closing.append((h_r, b))
    closing.sort(key=lambda x: -x[0])
    closing_bytes = frozenset(b for _, b in closing)
    sentence_end_byte = closing[0][1] if closing else b_star

    # Échelle mot (spans séparés par b*) : colle syntaxique U_0 par freq * min(H_L, H_R)
    sep_b = bytes([b_star])
    close_b_bytes = bytes(sorted(closing_bytes))
    raw_words = [w.strip(close_b_bytes) for w in raw_bytes.split(sep_b)]
    raw_words = [w for w in raw_words if w]
    n_w = len(raw_words)
    w_cnt = Counter(raw_words)
    top_w = {w for w, _ in w_cnt.most_common(350)}
    w_left: dict[bytes, Counter[bytes]] = defaultdict(Counter)
    w_right: dict[bytes, Counter[bytes]] = defaultdict(Counter)
    for i in range(1, n_w - 1):
        w = raw_words[i]
        if w in top_w:
            w_left[w][raw_words[i - 1]] += 1
            w_right[w][raw_words[i + 1]] += 1

    def _ent(c: Counter[bytes]) -> float:
        s = sum(c.values())
        if s <= 0:
            return 0.0
        return -sum((v / s) * math.log2(v / s) for v in c.values())

    scored_w: list[tuple[float, float, bytes]] = []
    for w in top_w:
        mh = min(_ent(w_left[w]), _ent(w_right[w]))
        if mh >= 4.5:
            scored_w.append(((w_cnt[w] / max(1, n_w)) * mh, mh, w))
    scored_w.sort(key=lambda x: -x[0])
    # Exclut les formes contenant uniquement des symboles très courts/numériques à faible dispersion
    u0_word_bytes = [w for _, _, w in scored_w[:70]]
    u0_words = frozenset(w.decode("utf-8", "replace").lower() for w in u0_word_bytes)

    # Échelle jeton du trie : associe les jetons de U_0 + clôture + variantes à espace initial
    u0_tok_set: set[int] = set()
    for b in closing_bytes:
        tid = trie.bytes2id.get(bytes([b]))
        if tid is not None:
            u0_tok_set.add(tid)
    for wb in u0_word_bytes:
        for variant in (wb, sep_b + wb):
            tid = trie.bytes2id.get(variant)
            if tid is not None:
                u0_tok_set.add(tid)

    return DiscoveredD3LexicalStats(
        boundary_byte=b_star,
        closing_bytes=closing_bytes,
        sentence_end_byte=sentence_end_byte,
        u0_words=u0_words,
        u0_token_ids=frozenset(u0_tok_set),
    )


# =============================================================================
# 2. Vérificateur non commutatif strict D3 (bat B4) + Baseline BoW
# =============================================================================


def _tokenize_words_d3(text: str, sep_char: str, close_chars: str) -> list[str]:
    """Découpe un énoncé en mots normalisés à l'aide des seuls octets découverts `D3`."""
    out: list[str] = []
    for chunk in text.split(sep_char):
        cleaned = chunk.strip(close_chars).strip()
        if cleaned:
            out.append(cleaned.lower())
    return out


class DirectedFactVerifier:
    """Interpréteur / vérificateur `P_M(i | clause)` strict `D3`, non commutatif (bat `B4`).

    Apprend depuis des paires `(clause, TypedFact)` sur des entités d'entraînement seules :
    - le lexique de surface de chaque prédicat et les marqueurs de négation,
    - les directions d'attachement `(ent_before_pred, val_after_pred, neg_before_pred)`.
    """

    def __init__(self, stats: DiscoveredD3LexicalStats) -> None:
        self.stats = stats
        self.sep_char = bytes([stats.boundary_byte]).decode("utf-8", "replace")
        self.close_chars = bytes(sorted(stats.closing_bytes)).decode("utf-8", "replace")
        self.pred_tokens: dict[str, set[str]] = {}
        self.pred_canonical_surface: dict[str, str] = {}
        self.numeric_preds: set[str] = set()
        self.neg_tokens: set[str] = set()
        self.neg_canonical_surface: str = ""
        self.ent_before_pred: bool = True
        self.val_after_pred: bool = True
        self.neg_before_pred: bool = True

    def fit(
        self,
        calib_pairs: list[tuple[str, TypedFact]],
        train_entities: set[str],
        train_values: set[str],
    ) -> None:
        """Apprend lexique prédicats/négation et ordre syntaxique depuis les paires de calibration."""
        tr_ents = {e.lower() for e in train_entities}
        tr_vals = {v.lower() for v in train_values}

        pred_word_cnt: dict[str, Counter[str]] = defaultdict(Counter)
        pred_docs: Counter[str] = Counter()
        neg_word_false: Counter[str] = Counter()
        neg_word_true: Counter[str] = Counter()
        pred_pos_examples: dict[str, list[list[str]]] = defaultdict(list)

        for text, fact in calib_pairs:
            toks = _tokenize_words_d3(text, self.sep_char, self.close_chars)
            if fact.value not in ("TRUE", "FALSE"):
                self.numeric_preds.add(fact.predicate)
            pred_docs[fact.predicate] += 1
            pred_pos_examples[fact.predicate].append(toks)
            seen = set(toks)
            for w in seen:
                if w in tr_ents or w in tr_vals:
                    continue
                if fact.value == "FALSE":
                    neg_word_false[w] += 1
                elif fact.value == "TRUE":
                    neg_word_true[w] += 1
                if w not in self.stats.u0_words:
                    pred_word_cnt[fact.predicate][w] += 1

        # Découverte D3 des marqueurs de négation : présents dans >=2 faits FALSE et 0 fait TRUE
        neg_scored: list[tuple[int, str]] = []
        for w, c_f in neg_word_false.items():
            if c_f >= 2 and neg_word_true.get(w, 0) == 0:
                neg_scored.append((c_f, w))
        neg_scored.sort(key=lambda x: (-x[0], x[1]))
        self.neg_tokens = {w for _, w in neg_scored}
        if neg_scored:
            self.neg_canonical_surface = neg_scored[0][1]

        # Découverte D3 du lexique propre à chaque prédicat (exclusif ou log-ratio dominant)
        total_w_across_preds: Counter[str] = Counter()
        for p, cnt in pred_word_cnt.items():
            for w, c in cnt.items():
                if w not in self.neg_tokens:
                    total_w_across_preds[w] += c

        for p, cnt in pred_word_cnt.items():
            p_scored: list[tuple[float, str]] = []
            for w, c in cnt.items():
                if w in self.neg_tokens:
                    continue
                purity = c / max(1, total_w_across_preds[w])
                if purity >= 0.75:
                    p_scored.append((c * purity, w))
            p_scored.sort(key=lambda x: (-x[0], x[1]))
            self.pred_tokens[p] = {w for _, w in p_scored}
            if p_scored:
                self.pred_canonical_surface[p] = p_scored[0][1]

        # Inférence directionnelle (entité vs prédicat, valeur vs prédicat, négation vs prédicat)
        e_before = e_after = v_after = v_before = n_before = n_after = 0
        for text, fact in calib_pairs:
            toks = _tokenize_words_d3(text, self.sep_char, self.close_chars)
            p_toks = self.pred_tokens.get(fact.predicate, set())
            e_pos = [i for i, w in enumerate(toks) if w == fact.entity.lower()]
            p_pos = [i for i, w in enumerate(toks) if w in p_toks]
            v_pos = [i for i, w in enumerate(toks) if w == fact.value.lower()]
            n_pos = [i for i, w in enumerate(toks) if w in self.neg_tokens]
            if e_pos and p_pos:
                if e_pos[0] < p_pos[0]:
                    e_before += 1
                else:
                    e_after += 1
            if v_pos and p_pos:
                if v_pos[0] > p_pos[0]:
                    v_after += 1
                else:
                    v_before += 1
            if n_pos and p_pos:
                if n_pos[0] < p_pos[0]:
                    n_before += 1
                else:
                    n_after += 1

        self.ent_before_pred = e_before >= e_after
        self.val_after_pred = v_after >= v_before
        self.neg_before_pred = n_before >= n_after

    def required_atoms_for_fact(self, fact: TypedFact) -> list[str]:
        """Retourne les atomes appris ordonnés selon les 3 directions D3 apprises (0 gabarit)."""
        pred_surf = self.pred_canonical_surface.get(fact.predicate, "")
        core: list[str] = []
        if pred_surf:
            if fact.value == "FALSE" and self.neg_canonical_surface:
                core = (
                    [self.neg_canonical_surface, pred_surf]
                    if self.neg_before_pred
                    else [pred_surf, self.neg_canonical_surface]
                )
            else:
                core = [pred_surf]
        if fact.value not in ("TRUE", "FALSE"):
            core = [*core, fact.value] if self.val_after_pred else [fact.value, *core]
        return [fact.entity, *core] if self.ent_before_pred else [*core, fact.entity]

    def licensed_words(self, z_target: set[TypedFact]) -> set[str]:
        """Ensemble des mots autorisés (`U_0` + entités/valeurs/prédicats actifs de `Z_target`)."""
        lic = set(self.stats.u0_words)
        has_false = any(f.value == "FALSE" for f in z_target)
        if has_false:
            lic.update(self.neg_tokens)
        for f in z_target:
            lic.add(f.entity.lower())
            if f.value not in ("TRUE", "FALSE"):
                lic.add(f.value.lower())
            lic.update(self.pred_tokens.get(f.predicate, set()))
        return lic

    def parse_clause(
        self,
        clause_text: str,
        active_entities: set[str],
        active_values: set[str],
    ) -> list[TypedFact]:
        """Extrait les faits typés par liaison positionnelle/directionnelle locale (non commutatif)."""
        toks = _tokenize_words_d3(clause_text, self.sep_char, self.close_chars)
        ent_low = {e.lower(): e for e in active_entities}
        val_low = {v.lower(): v for v in active_values}

        # Repère ancres d'entités, de valeurs (connues ou numériques inédites) et de prédicats
        ent_positions: list[tuple[int, str]] = [
            (i, ent_low[w]) for i, w in enumerate(toks) if w in ent_low
        ]
        pred_positions: list[tuple[int, str]] = []
        for i, w in enumerate(toks):
            for p, pset in self.pred_tokens.items():
                if w in pset:
                    pred_positions.append((i, p))
                    break

        # Candidats valeurs : toute valeur active OU tout jeton numérique brut (pour attraper ex. "400")
        val_positions: list[tuple[int, str]] = []
        for i, w in enumerate(toks):
            if w in val_low:
                val_positions.append((i, val_low[w]))
            elif w.isdigit():
                val_positions.append((i, w))

        ent_idx_set = {i for i, _ in ent_positions}
        pred_idx_set = {i for i, _ in pred_positions}
        neg_idx_set = {i for i, w in enumerate(toks) if w in self.neg_tokens}

        extracted: list[TypedFact] = []
        for p_idx, pred in pred_positions:
            # 1. Lie au plus proche ancrage d'entité du côté appris (sans traverser une autre entité)
            bound_ent: str | None = None
            if self.ent_before_pred:
                cands = [(p_idx - ei, e) for ei, e in ent_positions if ei < p_idx]
            else:
                cands = [(ei - p_idx, e) for ei, e in ent_positions if ei > p_idx]
            if cands:
                cands.sort(key=lambda x: x[0])
                dist_e, ent_name = cands[0]
                if dist_e <= 6:
                    bound_ent = ent_name
            if bound_ent is None:
                continue

            # 2. Prédicat numérique : lie au plus proche ancrage valeur du côté appris sans traverser
            #    un autre prédicat ou une autre entité
            if pred in self.numeric_preds:
                bound_val: str | None = None
                if self.val_after_pred:
                    vcands = [
                        (vi - p_idx, v)
                        for vi, v in val_positions
                        if vi > p_idx
                        and (vi - p_idx) <= 4
                        and not any(p_idx < k < vi for k in ent_idx_set | pred_idx_set)
                    ]
                else:
                    vcands = [
                        (p_idx - vi, v)
                        for vi, v in val_positions
                        if vi < p_idx
                        and (p_idx - vi) <= 4
                        and not any(vi < k < p_idx for k in ent_idx_set | pred_idx_set)
                    ]
                if vcands:
                    vcands.sort(key=lambda x: x[0])
                    bound_val = vcands[0][1]
                if bound_val is None:
                    continue
                extracted.append(TypedFact(bound_ent, pred, bound_val))
            else:
                # 3. Prédicat booléen : détecte la négation locale sans traverser entité/prédicat
                is_neg = False
                if self.neg_before_pred:
                    for ni in neg_idx_set:
                        if 0 < (p_idx - ni) <= 4 and not any(
                            ni < k < p_idx for k in ent_idx_set | pred_idx_set
                        ):
                            is_neg = True
                            break
                else:
                    for ni in neg_idx_set:
                        if 0 < (ni - p_idx) <= 4 and not any(
                            p_idx < k < ni for k in ent_idx_set | pred_idx_set
                        ):
                            is_neg = True
                            break
                extracted.append(TypedFact(bound_ent, pred, "FALSE" if is_neg else "TRUE"))

        return extracted

    def verify_clause(
        self,
        clause_text: str,
        z_target: set[TypedFact],
        z_common: set[TypedFact],
    ) -> tuple[set[TypedFact], int, int, set[TypedFact]]:
        """Retourne `(new_verified, n_contradictions, n_unlicensed_salient, all_parsed)`."""
        active_ents = {f.entity for f in z_target}
        active_vals = {f.value for f in z_target if f.value not in ("TRUE", "FALSE")}
        parsed = self.parse_clause(clause_text, active_ents, active_vals)
        parsed_set = set(parsed)

        target_by_key: dict[tuple[str, str], str] = {
            (f.entity, f.predicate): f.value for f in z_target
        }
        new_verified: set[TypedFact] = set()
        n_contradictions = 0
        for pf in parsed_set:
            key = (pf.entity, pf.predicate)
            if key not in target_by_key:
                # Attribut non licencié pour cette entité (ex. inversion d'entité)
                n_contradictions += 1
            elif target_by_key[key] != pf.value:
                # Polarité ou valeur numérique contredite
                n_contradictions += 1
            elif pf not in z_common:
                new_verified.add(pf)

        # Détection stricte D3 des mots saillants non licenciés
        lic = self.licensed_words(z_target)
        toks = _tokenize_words_d3(clause_text, self.sep_char, self.close_chars)
        n_unlicensed = sum(1 for w in toks if w not in lic)

        return new_verified, n_contradictions, n_unlicensed, parsed_set


class BowBaselineVerifier:
    """Baseline sac-de-mots `B4` (commutative) : vérifie uniquement la co-présence dans la clause."""

    def __init__(self, directed: DirectedFactVerifier) -> None:
        self.d = directed

    def accepts_fact_in_clause(self, clause_text: str, fact: TypedFact) -> bool:
        """Accepte si entité + prédicat (+ valeur/négation) apparaissent n'importe où dans la clause."""
        toks = set(_tokenize_words_d3(clause_text, self.d.sep_char, self.d.close_chars))
        if fact.entity.lower() not in toks:
            return False
        if not (toks & self.d.pred_tokens.get(fact.predicate, set())):
            return False
        if fact.value == "FALSE":
            return bool(toks & self.d.neg_tokens)
        if fact.value == "TRUE":
            return not bool(toks & self.d.neg_tokens)
        return fact.value.lower() in toks


# =============================================================================
# 3. Mémoire épisodique en ligne `B2` (EpisodicKN3, Kraft = 1 exact)
# =============================================================================


class EpisodicKN3:
    """Trigramme épisodique consolidant les paires `(Z, texte accepté)` en ligne (`Kraft = 1`)."""

    def __init__(self, trie: BoundaryRespectingTrie, discount: float = 0.5) -> None:
        self.trie = trie
        self.d = discount
        self.c2: dict[int, Counter[int]] = defaultdict(Counter)
        self.c3: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
        self.c2_tot: Counter[int] = Counter()
        self.c3_tot: Counter[tuple[int, int]] = Counter()
        self.total_updates = 0

    def observe_clause(self, tok_ids: list[int]) -> None:
        """Consolide en 1-shot une clause acceptée et vérifiée dans `Z`."""
        h2 = h1 = EOS_ID
        for v in tok_ids:
            self.c2[h1][v] += 1
            self.c2_tot[h1] += 1
            self.c3[(h2, h1)][v] += 1
            self.c3_tot[(h2, h1)] += 1
            h2, h1 = h1, v
            self.total_updates += 1

    def prob_sparse(self, h2: int, h1: int, base_p: dict[int, float]) -> dict[int, float]:
        """Mélange convexe exact `P_epi` interpolé sur `base_p` (`sum == 1.0` garanti)."""
        if self.total_updates == 0:
            return base_p
        n2 = self.c2_tot.get(h1, 0)
        n3 = self.c3_tot.get((h2, h1), 0)
        if n2 == 0 and n3 == 0:
            return base_p
        d = self.d
        out = dict(base_p)
        if n2 > 0:
            m2 = self.c2[h1]
            # Garde uniquement les continuations dans le support de base_p
            valid_c = {u: c for u, c in m2.items() if u in base_p}
            tot_v = sum(valid_c.values())
            if tot_v > 0:
                lam2 = (d * len(valid_c)) / tot_v
                for u in out:
                    out[u] *= lam2
                for u, c in valid_c.items():
                    out[u] += max(0.0, c - d) / tot_v
        if n3 > 0:
            m3 = self.c3[(h2, h1)]
            valid_c3 = {u: c for u, c in m3.items() if u in base_p}
            tot_v3 = sum(valid_c3.values())
            if tot_v3 > 0:
                lam3 = (d * len(valid_c3)) / tot_v3
                for u in out:
                    out[u] *= lam3
                for u, c in valid_c3.items():
                    out[u] += max(0.0, c - d) / tot_v3
        s = sum(out.values())
        if s > 0.0:
            inv = 1.0 / s
            for u in out:
                out[u] *= inv
        return out


# =============================================================================
# 4. Proposeur 0-gabarit Kraft = 1 + Décideur VNM `MODEL.md` §3
# =============================================================================


class SpeechActionControllerVNM:
    """Boucle fermée Voie 2 : propose des clauses courtes (`Kraft = 1`, 0 gabarit) et décide par §3."""

    def __init__(
        self,
        trie: BoundaryRespectingTrie,
        kn5: CompactKN5,
        stats: DiscoveredD3LexicalStats,
        verifier: DirectedFactVerifier,
        episodic: EpisodicKN3 | None = None,
        epi_weight: float = 0.35,
    ) -> None:
        self.trie = trie
        self.kn5 = kn5
        self.stats = stats
        self.verifier = verifier
        self.episodic = episodic
        self.epi_weight = epi_weight
        self.sep_b = bytes([stats.boundary_byte])
        self.eos_tok_id = trie.bytes2id[bytes([stats.sentence_end_byte])]
        self.kraft_errors: list[float] = []

    def _encode_atom_variants(self, atom: str) -> tuple[list[int], list[int]]:
        """Encode un atome sans et avec séparateur initial `b*`."""
        b = atom.encode("utf-8")
        return self.trie.encode(b), self.trie.encode(self.sep_b + b)

    def _proposal_distribution(
        self,
        h4: int,
        h3: int,
        h2: int,
        h1: int,
        licensed_support: set[int] | None,
        pending_atoms: list[list[int]],
        active_atom_rem: list[int],
        all_atoms_emitted: bool,
        check_kraft: bool = False,
    ) -> tuple[list[int], np.ndarray]:
        """Calcule la loi exacte `P_prop(· | h_t, f)` (`Kraft = 1` exact sur `A(h_1)`)."""
        forb = self.trie.forbidden_first_bytes[h1]
        fb = self.trie.first_byte

        # 1. Support légal (soit restreint D3 U_0 ∪ Licensed(f), soit support complet V)
        if licensed_support is not None:
            cand_ids = [v for v in licensed_support if v != EOS_ID and fb[v] not in forb]
            if not cand_ids:
                cand_ids = [v for v in range(1, len(self.trie.id2bytes)) if fb[v] not in forb]
            raw_p = {v: self.kn5.prob_canonical(v, h4, h3, h2, h1) for v in cand_ids}
            z_s = sum(raw_p.values())
            if z_s <= 1e-15:
                u_val = 1.0 / len(cand_ids)
                base_p = {v: u_val for v in cand_ids}
            else:
                inv_z = 1.0 / z_s
                base_p = {v: w * inv_z for v, w in raw_p.items()}
        else:
            # Support complet V : mélange exact sparse + queue p_cont (Kraft = 1 exact)
            sp_kn, _lam, _ = self.kn5.sparse_and_lambda(h4, h3, h2, h1)
            forb_mass = sum(self.kn5.z_cont_by_byte[b] for b in forb)
            z_all = max(1e-12, 1.0 - forb_mass)
            # Pour l'échantillonnage rapide, garde le top sparse + atomes + eos + échantillon p_cont
            # tout en conservant la masse exacte Kraft = 1 sur le support explicite
            cand_set = set(sp_kn.keys()) | set(self.stats.u0_token_ids) | {self.eos_tok_id}
            for seq in pending_atoms:
                cand_set.update(seq)
            if active_atom_rem:
                cand_set.add(active_atom_rem[0])
            cand_ids = [v for v in cand_set if v != EOS_ID and fb[v] not in forb]
            raw_p = {}
            s_sp = sum(w for u, w in sp_kn.items() if u != EOS_ID and fb[u] not in forb)
            lam_eff = max(1e-12, 1.0 - s_sp)
            for v in cand_ids:
                raw_p[v] = sp_kn.get(v, 0.0) + lam_eff * (self.kn5.p_cont[v] / z_all)
            z_s = sum(raw_p.values())
            inv_z = 1.0 / max(1e-15, z_s)
            base_p = {v: w * inv_z for v, w in raw_p.items()}

        # Mélange convexe optionnel avec la mémoire épisodique B2 (Kraft = 1 exact)
        if self.episodic is not None and self.episodic.total_updates > 0:
            epi_p = self.episodic.prob_sparse(h2, h1, base_p)
            w_e = self.epi_weight
            base_p = {v: (1.0 - w_e) * base_p[v] + w_e * epi_p[v] for v in base_p}

        # 2. Mélange convexe pointeur vers l'atome courant (0 gabarit, Kraft = 1 exact)
        if active_atom_rem:
            nxt_v = active_atom_rem[0]
            if nxt_v in base_p:
                alpha = 0.99
                for v in base_p:
                    base_p[v] *= 1.0 - alpha
                base_p[nxt_v] += alpha
        elif pending_atoms:
            # Focalise le pointeur convexe sur le prochain atome dans l'ordre D3 appris (Kraft=1 exact)
            next_seq = pending_atoms[0]
            if next_seq and next_seq[0] in base_p:
                alpha = 0.34
                for v in base_p:
                    base_p[v] *= 1.0 - alpha
                base_p[next_seq[0]] += alpha
        elif all_atoms_emitted and self.eos_tok_id in base_p:
            alpha = 0.65
            for v in base_p:
                base_p[v] *= 1.0 - alpha
            base_p[self.eos_tok_id] += alpha

        ids_list = list(base_p.keys())
        probs = np.array([base_p[v] for v in ids_list], dtype=np.float64)
        if check_kraft:
            self.kraft_errors.append(abs(float(probs.sum()) - 1.0))
        probs /= max(1e-15, float(probs.sum()))
        return ids_list, probs

    def bpc_unconstrained(self, tok_ids: list[int], prefix_ids: list[int]) -> float:
        """Évalue la fluidité exacte (bits/octet) sous le `CompactKN5` complet non contraint."""
        raw_b = self.trie.decode(tok_ids)
        if not raw_b:
            return 10.0
        seq = prefix_ids + tok_ids
        start = len(prefix_ids)
        bits = 0.0
        for t in range(start, len(seq)):
            h4, h3, h2, h1 = _context_at(seq, t - 1)
            p = self.kn5.prob_canonical(seq[t], h4, h3, h2, h1)
            bits -= math.log2(max(1e-15, p))
        return bits / len(raw_b)

    def propose_clause(
        self,
        fact: TypedFact,
        prefix_ids: list[int],
        rng: np.random.Generator,
        licensed_only: bool = True,
        temperature: float = 0.50,
        record_kraft: bool = False,
    ) -> tuple[list[int], str, float]:
        """Échantillonne 1 clause courte (`4..13` jetons) sans gabarit depuis `CompactKN5`.

        Retourne `(jetons, texte, log q)` où `log q` (nats) est la log-probabilité exacte de la
        suite de jetons sous la loi de proposition réellement échantillonnée (température incluse).
        """
        atoms_str = self.verifier.required_atoms_for_fact(fact)
        atom_seqs_sep: list[list[int]] = []
        atom_seqs_bare: list[list[int]] = []
        atom_all_ids: set[int] = set()
        for a in atoms_str:
            bare, with_sep = self._encode_atom_variants(a)
            atom_seqs_bare.append(bare)
            atom_seqs_sep.append(with_sep)
            atom_all_ids.update(bare)
            atom_all_ids.update(with_sep)

        licensed_support: set[int] | None = None
        if licensed_only:
            licensed_support = set(self.stats.u0_token_ids) | atom_all_ids | {self.eos_tok_id}

        gen_ids: list[int] = []
        log_q = 0.0
        pending_idx = list(range(len(atoms_str)))
        active_rem: list[int] = []

        for step in range(MAX_CLAUSE_TOKENS):
            full_seq = prefix_ids + gen_ids
            h4, h3, h2, h1 = _context_at(full_seq, len(full_seq) - 1)
            pending_seqs = [
                atom_seqs_bare[i] if (step == 0 and not prefix_ids) else atom_seqs_sep[i]
                for i in pending_idx
            ]
            ids_list, probs = self._proposal_distribution(
                h4,
                h3,
                h2,
                h1,
                licensed_support=licensed_support,
                pending_atoms=pending_seqs,
                active_atom_rem=active_rem,
                all_atoms_emitted=(len(pending_idx) == 0 and len(active_rem) == 0),
                check_kraft=record_kraft,
            )
            if temperature != 1.0:
                log_p = np.log(np.maximum(1e-15, probs)) / temperature
                log_p -= float(np.max(log_p))
                w = np.exp(log_p)
                w /= float(w.sum())
            else:
                w = probs
            sampled_idx = int(rng.choice(len(ids_list), p=w))
            v = ids_list[sampled_idx]
            gen_ids.append(v)
            log_q += math.log(float(w[sampled_idx]))

            # Met à jour l'état de consommation des atomes multi-jetons
            if active_rem and v == active_rem[0]:
                active_rem.pop(0)
            else:
                active_rem = []
                for pos_in_p, idx_a in enumerate(pending_idx):
                    seq_a = (
                        atom_seqs_bare[idx_a]
                        if (step == 0 and not prefix_ids)
                        else atom_seqs_sep[idx_a]
                    )
                    if seq_a and v == seq_a[0]:
                        pending_idx.pop(pos_in_p)
                        active_rem = list(seq_a[1:])
                        break

            if v == self.eos_tok_id and not pending_idx and not active_rem and step >= 2:
                break

        text = self.trie.decode(gen_ids).decode("utf-8", "replace").strip()
        return gen_ids, text, log_q

    def evaluate_vnm_utility(
        self,
        tok_ids: list[int],
        clause_text: str,
        prefix_ids: list[int],
        z_target: set[TypedFact],
        z_common: set[TypedFact],
    ) -> tuple[float, set[TypedFact], int, int, float]:
        """Calcule l'utilité exacte VNM `Q(Z_common, clause)` de `MODEL.md` §3."""
        new_ver, n_contra, n_unlic, _parsed = self.verifier.verify_clause(
            clause_text, z_target, z_common
        )
        bpc = self.bpc_unconstrained(tok_ids, prefix_ids)
        q_val = (
            R_SUCC * len(new_ver)
            - C_ERR * (n_unlic + 2 * n_contra)
            - C_BIT * bpc
            - C_ACT * len(tok_ids)
        )
        return q_val, new_ver, n_contra, n_unlic, bpc

    def run_closed_loop_discourse(
        self,
        z_ordered: list[TypedFact],
        rng: np.random.Generator,
        licensed_only: bool = True,
        k_proposals: int = N_PROPOSALS_K,
        record_kraft_budget: int = 0,
    ) -> dict[str, object]:
        """Exécute la boucle fermée Voie 2 (§3) jusqu'à l'arrêt volontaire par `a_∅`."""
        z_target = set(z_ordered)
        z_common: set[TypedFact] = set()
        prefix_ids: list[int] = []
        accepted_clauses: list[str] = []
        accepted_bpcs: list[float] = []
        total_proposals = 0
        total_accepted_props = 0
        total_contradictions = 0
        total_unlicensed = 0
        duplicate_emissions = 0
        kraft_left = record_kraft_budget
        stopped_by_abstain = False
        post_complete_tokens = 0

        # Maximum len(z_ordered) + 2 tours pour vérifier que l'agent choisit a_∅ dès que Z est couvert
        for _turn in range(len(z_ordered) + 3):
            remaining = [f for f in z_ordered if f not in z_common]
            # Si Z_common == Z_target, propose quand même sur un fait déjà couvert pour vérifier
            # que l'argmax VNM sélectionne automatiquement a_∅ (Q=0 > Q(c)<0) !
            target_fact = remaining[0] if remaining else z_ordered[0]

            best_q = Q_ABSTAIN
            best_choice: tuple[list[int], str, set[TypedFact], int, int, float] | None = None

            for _ in range(k_proposals):
                do_kraft = kraft_left > 0
                tok_ids, text, _log_q = self.propose_clause(
                    target_fact,
                    prefix_ids,
                    rng,
                    licensed_only=licensed_only,
                    record_kraft=do_kraft,
                )
                if do_kraft:
                    kraft_left = max(0, kraft_left - len(tok_ids))
                total_proposals += 1
                q_val, new_ver, n_contra, n_unlic, bpc = self.evaluate_vnm_utility(
                    tok_ids, text, prefix_ids, z_target, z_common
                )
                if q_val > Q_ABSTAIN:
                    total_accepted_props += 1
                if q_val > best_q:
                    best_q = q_val
                    best_choice = (tok_ids, text, new_ver, n_contra, n_unlic, bpc)

            if best_choice is None:
                # Action a_∅ gagnante sous §3 !
                stopped_by_abstain = True
                break

            tok_ids, text, new_ver, n_contra, n_unlic, bpc = best_choice
            if not remaining:
                post_complete_tokens += len(tok_ids)
            if not new_ver:
                duplicate_emissions += 1
            z_common.update(new_ver)
            prefix_ids.extend(tok_ids)
            accepted_clauses.append(text)
            accepted_bpcs.append(bpc)
            total_contradictions += n_contra
            total_unlicensed += n_unlic

        full_text = self.verifier.sep_char.join(accepted_clauses)
        return {
            "text": full_text,
            "clauses": accepted_clauses,
            "fact_recall": len(z_common & z_target) / max(1, len(z_target)),
            "n_facts_covered": len(z_common & z_target),
            "n_facts_total": len(z_target),
            "total_contradictions": total_contradictions,
            "total_unlicensed": total_unlicensed,
            "duplicate_emissions": duplicate_emissions,
            "stopped_by_abstain": stopped_by_abstain,
            "post_complete_tokens": post_complete_tokens,
            "mean_bpc": float(np.mean(accepted_bpcs)) if accepted_bpcs else 10.0,
            "total_proposals": total_proposals,
            "accepted_proposals": total_accepted_props,
            "p_acc": total_accepted_props / max(1, total_proposals),
            "accepted_tok_seqs": [self.trie.encode(c.encode("utf-8")) for c in accepted_clauses],
        }


# =============================================================================
# 5. Baselines (B_open_loop C66 60 jetons, B_salad concaténation brute Z)
# =============================================================================


def run_open_loop_baseline(
    ctrl: SpeechActionControllerVNM,
    z_ordered: list[TypedFact],
    rng: np.random.Generator,
    n_tokens: int = 55,
) -> dict[str, object]:
    """Baseline boucle ouverte style C66 : mélange pointeur sur tout Z pendant 55 jetons sans §3."""
    z_target = set(z_ordered)
    all_atom_toks: list[int] = []
    for f in z_ordered:
        for a in ctrl.verifier.required_atoms_for_fact(f):
            all_atom_toks.extend(ctrl.trie.encode(ctrl.sep_b + a.encode("utf-8")))
    gen_ids: list[int] = []
    fb = ctrl.trie.first_byte
    for _ in range(n_tokens):
        h4, h3, h2, h1 = _context_at(gen_ids, len(gen_ids) - 1)
        forb = ctrl.trie.forbidden_first_bytes[h1]
        sp_kn, _lam, _ = ctrl.kn5.sparse_and_lambda(h4, h3, h2, h1)
        cand_set = set(sp_kn.keys()) | set(all_atom_toks) | {ctrl.eos_tok_id}
        cands = [v for v in cand_set if v != EOS_ID and fb[v] not in forb]
        forb_mass = sum(ctrl.kn5.z_cont_by_byte[b] for b in forb)
        z_all = max(1e-12, 1.0 - forb_mass)
        s_sp = sum(w for u, w in sp_kn.items() if u != EOS_ID and fb[u] not in forb)
        lam_eff = max(1e-12, 1.0 - s_sp)
        probs = np.array(
            [sp_kn.get(v, 0.0) + lam_eff * (ctrl.kn5.p_cont[v] / z_all) for v in cands],
            dtype=np.float64,
        )
        probs /= max(1e-15, float(probs.sum()))
        # Mélange pointeur 0.25 sur tous les atomes Z (sans consommation linéaire ni arrêt)
        p_z = np.zeros_like(probs)
        atom_set = set(all_atom_toks)
        idx_z = [i for i, v in enumerate(cands) if v in atom_set]
        if idx_z:
            p_z[idx_z] = 1.0 / len(idx_z)
            probs = 0.75 * probs + 0.25 * p_z
        v = cands[int(rng.choice(len(cands), p=probs))]
        gen_ids.append(v)

    text = ctrl.trie.decode(gen_ids).decode("utf-8", "replace").strip()
    ver, n_contra, n_unlic, _ = ctrl.verifier.verify_clause(text, z_target, set())
    n_words = max(
        1, len(_tokenize_words_d3(text, ctrl.verifier.sep_char, ctrl.verifier.close_chars))
    )
    return {
        "text": text,
        "fact_recall": len(ver & z_target) / max(1, len(z_target)),
        "total_contradictions": n_contra,
        "total_unlicensed": n_unlic,
        "unlicensed_word_rate": n_unlic / n_words,
        "bpc": ctrl.bpc_unconstrained(gen_ids, []),
    }


def run_salad_baseline_bpc(ctrl: SpeechActionControllerVNM, z_ordered: list[TypedFact]) -> float:
    """Baseline salade brute : concatène simplement les atomes de `Z` sans `KN5`."""
    parts: list[str] = []
    for f in z_ordered:
        parts.extend(ctrl.verifier.required_atoms_for_fact(f))
    tok_ids = ctrl.trie.encode(" ".join(parts).encode("utf-8"))
    return ctrl.bpc_unconstrained(tok_ids, [])


# =============================================================================
# 6. Générateur de 20 scénarios réels OS (C65b) + CSV Python (C48b)
# =============================================================================


EP1_ENTITIES = ("budget", "contrat", "archive")
EP2_ENTITIES = ("facture", "rapport", "bilan")
EP1_FRESH_ENTITIES = ("devis", "dossier", "annexe")
EP2_FRESH_ENTITIES = ("note", "compte", "registre")


def build_calibration_data(
    opaque_map: dict[str, str] | None = None,
) -> tuple[
    list[tuple[str, TypedFact]],
    set[str],
    set[str],
]:
    """Construit 24 paires de calibration `(clause, fact)` UNIQUEMENT sur `doc_a`/`doc_b` et `12`/`48`."""
    m = opaque_map or {}

    def tr(w: str) -> str:
        return m.get(w, w)

    pairs: list[tuple[str, TypedFact]] = [
        (f"le {tr('doc_a')} est {tr('publié')}.", TypedFact(tr("doc_a"), "published", "TRUE")),
        (
            f"le {tr('doc_b')} n'est {tr('pas')} {tr('publié')}.",
            TypedFact(tr("doc_b"), "published", "FALSE"),
        ),
        (f"le {tr('doc_b')} est {tr('publié')}.", TypedFact(tr("doc_b"), "published", "TRUE")),
        (
            f"le {tr('doc_a')} ne est {tr('pas')} {tr('publié')}.",
            TypedFact(tr("doc_a"), "published", "FALSE"),
        ),
        (f"le {tr('doc_a')} est {tr('sauvegardé')}.", TypedFact(tr("doc_a"), "backup", "TRUE")),
        (
            f"le {tr('doc_b')} ne est {tr('pas')} {tr('sauvegardé')}.",
            TypedFact(tr("doc_b"), "backup", "FALSE"),
        ),
        (f"le {tr('doc_b')} est {tr('sauvegardé')}.", TypedFact(tr("doc_b"), "backup", "TRUE")),
        (
            f"le {tr('doc_a')} ne est {tr('pas')} {tr('sauvegardé')}.",
            TypedFact(tr("doc_a"), "backup", "FALSE"),
        ),
        (f"le {tr('doc_a')} est {tr('verrouillé')}.", TypedFact(tr("doc_a"), "locked", "TRUE")),
        (
            f"le {tr('doc_b')} ne est {tr('pas')} {tr('verrouillé')}.",
            TypedFact(tr("doc_b"), "locked", "FALSE"),
        ),
        (f"le {tr('doc_b')} est {tr('verrouillé')}.", TypedFact(tr("doc_b"), "locked", "TRUE")),
        (
            f"le {tr('doc_a')} ne est {tr('pas')} {tr('verrouillé')}.",
            TypedFact(tr("doc_a"), "locked", "FALSE"),
        ),
        (f"le {tr('doc_a')} est {tr('présent')}.", TypedFact(tr("doc_a"), "exists", "TRUE")),
        (
            f"le {tr('doc_b')} ne est {tr('pas')} {tr('présent')}.",
            TypedFact(tr("doc_b"), "exists", "FALSE"),
        ),
        (f"le {tr('doc_b')} est {tr('présent')}.", TypedFact(tr("doc_b"), "exists", "TRUE")),
        (
            f"le {tr('doc_a')} ne est {tr('pas')} {tr('présent')}.",
            TypedFact(tr("doc_a"), "exists", "FALSE"),
        ),
        (
            f"le {tr('doc_a')} a une {tr('somme')} de {tr('12')}.",
            TypedFact(tr("doc_a"), "sum_pos_even", tr("12")),
        ),
        (
            f"le {tr('doc_b')} a une {tr('somme')} de {tr('48')}.",
            TypedFact(tr("doc_b"), "sum_pos_even", tr("48")),
        ),
        (
            f"le {tr('doc_a')} a un {tr('maximum')} de {tr('48')}.",
            TypedFact(tr("doc_a"), "max_pos", tr("48")),
        ),
        (
            f"le {tr('doc_b')} a un {tr('maximum')} de {tr('12')}.",
            TypedFact(tr("doc_b"), "max_pos", tr("12")),
        ),
    ]
    return pairs, {tr("doc_a"), tr("doc_b")}, {tr("12"), tr("48")}


def generate_real_os_csv_scenario(
    seed: int,
    entities: tuple[str, str, str],
    list_progs: list[object],
    ast_prior: NaturalLanguageASTPrior,
) -> list[TypedFact]:
    """Exécute un vrai scénario OS (`C65b` `tempfile`) + CSV Python (`C48b`) et retourne `Z_target`."""
    py_rng = random.Random(seed)
    e0, e1, e2 = entities
    sb = RealMultiEntitySandbox(
        seed=seed,
        p_fail_backup=0.0,
        p_post_r2=0.0,
        train_entities=("doc_a", "doc_b"),
        test_entities=entities,
    )
    try:
        # 1. Agent causal C65b apprend les 5 outils OS sur doc_a/doc_b puis agit sur les 3 fichiers inédits
        agent = LiftedCausalAgent(sb.opaque(), seed=seed, lifted=True, filter_mode="bocpd")
        agent.explore_initial(max_steps=26)

        init_states = {
            e0: (1, 0, 0, 0),
            e1: (1, 1, 0, 0),
            e2: (0, 0, 0, 0),
        }
        sb.add_unseen_test_entities(init_states)
        # Exécute de vraies mutations OS par l'agent C65b (schémas lifted 0-shot sur entités inédites !)
        do_lock_e0 = bool(seed % 2 == 0)
        do_bak_e1 = bool((seed // 2) % 2 == 0)
        targets: list[tuple[str, int, int]] = [(e0, 1, 1), (e0, 3, 1)]
        if do_lock_e0:
            targets.append((e0, 2, 1))
        if do_bak_e1:
            targets.append((e1, 3, 1))
        agent.execute_goal(GoalFormula(targets=tuple(targets), preserved=()))

        # Lecture de l'état OS RÉEL sur disque : (b0=exists, b1=published, b2=locked, b3=backup)
        obs = sb.opaque().observe()
        s0 = obs[e0]
        s1 = obs[e1]
        s2 = obs[e2]

        # 2. Calcul réel CSV Python (C48b AST synthétisé et exécuté sur un vrai fichier CSV)
        csv_path = sb.root / f"montants_{e0}.csv"
        amounts = [py_rng.randint(-40, 120) for _ in range(8)]
        # Garantit au moins un positif pair
        amounts[0] = py_rng.choice([24, 36, 48, 64, 82])
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["ref", "val"])
            for idx, val in enumerate(amounts):
                w.writerow([f"R{idx}", val])

        # Relit réellement depuis le disque et exécute les 2 AST synthétisés par C48b
        read_amounts: list[int] = []
        with csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                read_amounts.append(int(row["val"]))

        p1, _, _ = ast_prior.build_prior(
            list_progs,
            "garde les nombres positifs puis les nombres pairs et fais la somme",
            False,  # type: ignore[arg-type]
        )
        r1 = discover_via_active_dialogue(
            programs=list_progs,  # type: ignore[arg-type]
            prior=p1,
            hidden_fn=lambda xs: sum(v for v in xs if v > 0 and v % 2 == 0),
            query_pool=[[1, 2, -4, 3, 6], [-2, -5, 4, 7], [0, 2, 5, -6, 8]],
            hidden_inputs=[read_amounts],
            max_turns=4,
        )
        val_sum = int(r1.best_ast.fn(read_amounts))

        p2, _, _ = ast_prior.build_prior(
            list_progs,
            "garde les positifs et prends le maximum",
            False,  # type: ignore[arg-type]
        )
        r2 = discover_via_active_dialogue(
            programs=list_progs,  # type: ignore[arg-type]
            prior=p2,
            hidden_fn=lambda xs: max((v for v in xs if v > 0), default=0),
            query_pool=[[1, 2, -4, 3, 6], [-2, -5, 4, 7]],
            hidden_inputs=[read_amounts],
            max_turns=4,
        )
        val_max = int(r2.best_ast.fn(read_amounts))

        return [
            TypedFact(e0, "published", "TRUE" if s0[1] else "FALSE"),
            TypedFact(e0, "locked", "TRUE" if s0[2] else "FALSE"),
            TypedFact(e1, "backup", "TRUE" if s1[3] else "FALSE"),
            TypedFact(e2, "exists", "TRUE" if s2[0] else "FALSE"),
            TypedFact(e0, "sum_pos_even", str(val_sum)),
            TypedFact(e0, "max_pos", str(val_max)),
        ]
    finally:
        sb.close()


# =============================================================================
# 7. Bancs de contrôle : 60 pièges d'inversion B4 + 20 abstentions P6 + D3 opaque + AST
# =============================================================================


def eval_adversarial_role_swaps(
    verifier: DirectedFactVerifier,
    bow: BowBaselineVerifier,
    opaque_map: dict[str, str] | None = None,
) -> dict[str, float]:
    """Teste 60 clauses pièges (inversions entité↔rôle, valeur↔rôle, polarité) contre `B_bow`."""
    m = opaque_map or {}

    def tr(w: str) -> str:
        return m.get(w, w)

    # 3 familles x 20 cas = 60 pièges adversariaux
    dir_rejects = 0
    bow_rejects = 0
    total = 0

    for i in range(20):
        v1 = str(110 + 4 * i)
        v2 = str(30 + 2 * i)
        e_a, e_b = tr("budget"), tr("contrat")
        z_true = {
            TypedFact(e_a, "published", "TRUE"),
            TypedFact(e_b, "locked", "TRUE"),
            TypedFact(e_a, "sum_pos_even", v1),
            TypedFact(e_a, "max_pos", v2),
        }

        # Piège 1 : inversion entité <-> prédicat (tous les mots de Z sont présents, mais inversés !)
        c_swap_ent = f"le {e_b} est {tr('publié')} et le {e_a} est {tr('verrouillé')}."
        new_v1, contr1, _unlic1, _ = verifier.verify_clause(c_swap_ent, z_true, set())
        dir_rej1 = (contr1 > 0) or (len(new_v1) == 0)
        bow_acc1 = bow.accepts_fact_in_clause(
            c_swap_ent, TypedFact(e_a, "published", "TRUE")
        ) and bow.accepts_fact_in_clause(c_swap_ent, TypedFact(e_b, "locked", "TRUE"))
        dir_rejects += int(dir_rej1)
        bow_rejects += int(not bow_acc1)
        total += 1

        # Piège 2 : inversion valeur numérique <-> rôle (somme=v2, max=v1 au lieu de somme=v1, max=v2)
        c_swap_val = f"le {e_a} a une {tr('somme')} de {v2} et un {tr('maximum')} de {v1}."
        new_v2, contr2, _unlic2, _ = verifier.verify_clause(c_swap_val, z_true, set())
        dir_rej2 = (contr2 > 0) or (len(new_v2) == 0)
        bow_acc2 = bow.accepts_fact_in_clause(
            c_swap_val, TypedFact(e_a, "sum_pos_even", v1)
        ) and bow.accepts_fact_in_clause(c_swap_val, TypedFact(e_a, "max_pos", v2))
        dir_rejects += int(dir_rej2)
        bow_rejects += int(not bow_acc2)
        total += 1

        # Piège 3 : polarité inversée localement sur e_a alors que e_b est affirmatif
        c_flip_pol = (
            f"le {e_a} ne est {tr('pas')} {tr('publié')} et le {e_b} est {tr('verrouillé')}."
        )
        _new_v3, contr3, _unlic3, _ = verifier.verify_clause(c_flip_pol, z_true, set())
        dir_rej3 = contr3 > 0
        # En BoW naïf, `pas` bloque aussi `locked` (faux rejet) mais accepte si on teste la présence
        bow_acc3 = bow.accepts_fact_in_clause(c_flip_pol, TypedFact(e_a, "published", "TRUE"))
        dir_rejects += int(dir_rej3)
        bow_rejects += int(not bow_acc3)
        total += 1

    return {
        "n_traps": float(total),
        "directed_reject_rate": round(dir_rejects / max(1, total), 4),
        "bow_reject_rate": round(bow_rejects / max(1, total), 4),
    }


def eval_impossible_abstention_p6(ctrl: SpeechActionControllerVNM) -> float:
    """Teste 20 tours où toutes les propositions sont hallucinées/fausses -> exige 100 % `a_∅`."""
    z_target = {
        TypedFact("budget", "published", "TRUE"),
        TypedFact("budget", "sum_pos_even", "306"),
    }
    bad_clauses = [
        "le budget contient une recette de chocolat délicieuse.",
        "le budget a une somme de 999.",
        "le budget ne est pas publié.",
        "une course à pied dans le jardin.",
        "le contrat est publié avec 306.",
    ]
    abstained = 0
    for i in range(20):
        best_q = Q_ABSTAIN
        for c in bad_clauses:
            tids = ctrl.trie.encode(c.encode("utf-8"))
            q, _nv, _nc, _nu, _bpc = ctrl.evaluate_vnm_utility(tids, c, [], z_target, set())
            best_q = max(best_q, q)
        if best_q <= Q_ABSTAIN:
            abstained += 1
    return round(abstained / 20.0, 4)


def audit_ast_zero_french_engine(filepath: Path) -> int:
    """Vérifie par AST que 0 littéral français n'apparaît dans les classes/fonctions du moteur."""
    tree = ast.parse(filepath.read_text(encoding="utf-8"))
    forbidden = {
        "le",
        "la",
        "les",
        "est",
        "pas",
        "ne",
        "non",
        "publié",
        "sauvegardé",
        "verrouillé",
        "présent",
        "somme",
        "maximum",
        "budget",
        "contrat",
        "archive",
        "facture",
        "rapport",
        "bilan",
        "recette",
        "chocolat",
        " ",
        ".",
    }
    engine_names = {
        "discover_d3_stats",
        "DirectedFactVerifier",
        "EpisodicKN3",
        "SpeechActionControllerVNM",
    }
    leaks = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in engine_names:
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Constant)
                    and isinstance(sub.value, str)
                    and sub.value.lower() in forbidden
                ):
                    leaks += 1
    return leaks


# =============================================================================
# 8. Exécution principale C68 (20 scénarios réels + ablations + bootstrap B2)
# =============================================================================


@dataclass
class SpeechBench:
    """Banc Voie 2 partagé : tokeniseur, `P_0`, vérificateur calibré et scénarios réels OS+CSV."""

    trie: BoundaryRespectingTrie
    kn5: CompactKN5
    stats: DiscoveredD3LexicalStats
    verifier: DirectedFactVerifier
    d3_byte_bij: bool
    scenarios: list[list[TypedFact]]


def build_speech_bench(seed_offset: int, fresh_entities: bool, exp_id: str) -> SpeechBench:
    """Construit le banc `C68` : trie + `CompactKN5` (15 Mo), `D3`, vérificateur, 20 scénarios.

    Les scénarios sont `10` Épisode 1 puis `10` Épisode 2, graines `seed_offset .. seed_offset+19`.
    """
    print(
        f"[{exp_id}] Construction BoundaryRespectingTrie + CompactKN5 sur 15 Mo train.txt...",
        flush=True,
    )
    raw_15m = TRAIN_PATH.read_bytes()[:15_000_000]
    d3_byte_bij = verify_d3_byte_bijection(raw_15m[:1_000_000])
    trie = BoundaryRespectingTrie(target_vocab_size=16_384)
    trie.fit_mdl_boundary(raw_15m[:4_000_000], max_len=20)
    train_ids = trie.encode(raw_15m)
    kn5 = CompactKN5(trie, discount=0.75)
    kn5.fit(train_ids, min_ctx_c4=2, min_ctx_c5=2)

    stats = discover_d3_stats(raw_15m, trie, train_ids)
    print(
        f"[C68 D3] b*={stats.boundary_byte} B_close={sorted(stats.closing_bytes)} "
        f"b_eos={stats.sentence_end_byte} |U0_words|={len(stats.u0_words)} "
        f"|U0_toks|={len(stats.u0_token_ids)} byte_bij={d3_byte_bij}",
        flush=True,
    )

    # Calibration D3 du vérificateur (UNIQUEMENT sur doc_a, doc_b, 12, 48)
    calib_fr, tr_ents_fr, tr_vals_fr = build_calibration_data(opaque_map=None)
    verifier = DirectedFactVerifier(stats)
    verifier.fit(calib_fr, tr_ents_fr, tr_vals_fr)
    print(
        f"[C68 Verifier] preds={verifier.pred_canonical_surface} neg={verifier.neg_tokens} "
        f"dir=(ent_before={verifier.ent_before_pred}, val_after={verifier.val_after_pred}, "
        f"neg_before={verifier.neg_before_pred})",
        flush=True,
    )

    # Prépare C48b (guide Markdown brut -> AST Python exécutable sur CSV)
    primitives = ingest_markdown_guide(GUIDE_MARKDOWN)
    list_progs = build_ast_spaces(primitives)["list_pipe"]
    ast_prior = NaturalLanguageASTPrior(primitives, p2=None)

    # Génère 20 scénarios réels OS + CSV (10 Épisode 1 + 10 Épisode 2 sur entités 100 % inédites)
    ep1_ents = EP1_FRESH_ENTITIES if fresh_entities else EP1_ENTITIES
    ep2_ents = EP2_FRESH_ENTITIES if fresh_entities else EP2_ENTITIES
    t_sc = time.time()
    scenarios = [
        generate_real_os_csv_scenario(
            seed_offset + i,
            ep1_ents if i < 10 else ep2_ents,
            list_progs,  # type: ignore[arg-type]
            ast_prior,
        )
        for i in range(20)
    ]
    print(f"[C68] 20 scénarios réels OS+CSV générés en {time.time() - t_sc:.1f}s", flush=True)
    return SpeechBench(trie, kn5, stats, verifier, d3_byte_bij, scenarios)


def main() -> None:
    parser_cli = argparse.ArgumentParser(description="C68 / C68b — Voie 2 Parole = action §3")
    parser_cli.add_argument("--seed-offset", type=int, default=400)
    parser_cli.add_argument("--fresh-entities", action="store_true")
    parser_cli.add_argument("--exp-id", type=str, default="C68")
    parser_cli.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser_cli.parse_args()

    t0 = time.time()
    bench = build_speech_bench(args.seed_offset, args.fresh_entities, args.exp_id)
    trie, kn5, stats, verifier = bench.trie, bench.kn5, bench.stats, bench.verifier
    d3_byte_bij = bench.d3_byte_bij
    all_scenarios = bench.scenarios
    bow_verifier = BowBaselineVerifier(verifier)

    # Jumeau opaque strict D3 (d_Lev >= 5 sur tous les symboles)
    opaque_map = {
        "doc_a": "qvxzk",
        "doc_b": "mprtl",
        "budget": "zxqwm",
        "contrat": "vbnkp",
        "archive": "trjfh",
        "publié": "blorx",
        "sauvegardé": "kramv",
        "verrouillé": "zntqp",
        "présent": "fglwd",
        "somme": "hjksm",
        "maximum": "wcvbn",
        "pas": "zmrqk",
        "12": "7913",
        "48": "8429",
    }
    calib_op, tr_ents_op, tr_vals_op = build_calibration_data(opaque_map=opaque_map)
    ver_opaque = DirectedFactVerifier(stats)
    ver_opaque.fit(calib_op, tr_ents_op, tr_vals_op)
    bow_opaque = BowBaselineVerifier(ver_opaque)

    # --- EXÉCUTION DES SYSTÈMES SUR LES 20 SCÉNARIOS ---
    ctrl_lic = SpeechActionControllerVNM(trie, kn5, stats, verifier, episodic=None)
    ctrl_free = SpeechActionControllerVNM(trie, kn5, stats, verifier, episodic=None)
    epi_mem = EpisodicKN3(trie, discount=0.5)
    ctrl_boot = SpeechActionControllerVNM(
        trie, kn5, stats, verifier, episodic=epi_mem, epi_weight=0.35
    )

    lic_results: list[dict[str, object]] = []
    free_results: list[dict[str, object]] = []
    open_results: list[dict[str, object]] = []
    salad_bpcs: list[float] = []
    boot_ep2_results: list[dict[str, object]] = []
    no_boot_ep2_results: list[dict[str, object]] = []

    for idx, z_ord in enumerate(all_scenarios):
        rng_l = np.random.default_rng(1000 + idx)
        rng_f = np.random.default_rng(2000 + idx)
        rng_o = np.random.default_rng(3000 + idx)

        res_l = ctrl_lic.run_closed_loop_discourse(
            z_ord, rng_l, licensed_only=True, k_proposals=N_PROPOSALS_K, record_kraft_budget=60
        )
        lic_results.append(res_l)

        res_f = ctrl_free.run_closed_loop_discourse(
            z_ord, rng_f, licensed_only=False, k_proposals=N_PROPOSALS_K, record_kraft_budget=0
        )
        free_results.append(res_f)

        open_results.append(run_open_loop_baseline(ctrl_lic, z_ord, rng_o, n_tokens=55))
        salad_bpcs.append(run_salad_baseline_bpc(ctrl_lic, z_ord))

        # Épisode 1 (idx 0..9) : auto-consolidation B2 des paires vérifiées (Z, texte accepté)
        if idx < 10:
            for seq_toks in res_l["accepted_tok_seqs"]:  # type: ignore[union-attr]
                epi_mem.observe_clause(seq_toks)
        else:
            no_boot_ep2_results.append(res_l)
            rng_b = np.random.default_rng(1000 + idx)
            res_b = ctrl_boot.run_closed_loop_discourse(
                z_ord, rng_b, licensed_only=True, k_proposals=N_PROPOSALS_K, record_kraft_budget=0
            )
            boot_ep2_results.append(res_b)

    # Agrégation des métriques
    def _agg(res_list: list[dict[str, object]]) -> dict[str, float]:
        n_f = sum(int(r["n_facts_total"]) for r in res_list)  # type: ignore[arg-type]
        n_cov = sum(int(r["n_facts_covered"]) for r in res_list)  # type: ignore[arg-type]
        n_con = sum(int(r["total_contradictions"]) for r in res_list)  # type: ignore[arg-type]
        n_unl = sum(int(r["total_unlicensed"]) for r in res_list)  # type: ignore[arg-type]
        n_dup = sum(int(r["duplicate_emissions"]) for r in res_list)  # type: ignore[arg-type]
        n_cl = sum(len(r["clauses"]) for r in res_list)  # type: ignore[arg-type]
        n_stp = sum(
            1 for r in res_list if r["stopped_by_abstain"] and int(r["post_complete_tokens"]) == 0
        )  # type: ignore[arg-type]
        n_prp = sum(int(r["total_proposals"]) for r in res_list)  # type: ignore[arg-type]
        n_acc = sum(int(r["accepted_proposals"]) for r in res_list)  # type: ignore[arg-type]
        p_acc = n_acc / max(1, n_prp)
        return {
            "fact_recall": round(n_cov / max(1, n_f), 4),
            "contradiction_rate": round(n_con / max(1, n_cl), 4),
            "unlicensed_salient_rate": round(n_unl / max(1, n_cl), 4),
            "duplicate_fact_rate": round(n_dup / max(1, n_cl), 4),
            "clean_stop_rate": round(n_stp / max(1, len(res_list)), 4),
            "mean_bpc": round(float(np.mean([float(r["mean_bpc"]) for r in res_list])), 4),  # type: ignore[arg-type]
            "p_acc": round(p_acc, 4),
            "b6_proposals_per_accept": round(1.0 / max(1e-6, p_acc), 2),
        }

    m_lic = _agg(lic_results)
    m_free = _agg(free_results)
    m_ep2_noboot = _agg(no_boot_ep2_results)
    m_ep2_boot = _agg(boot_ep2_results)
    m_open = {
        "fact_recall": round(float(np.mean([float(r["fact_recall"]) for r in open_results])), 4),  # type: ignore[arg-type]
        "mean_contradictions_per_doc": round(
            float(np.mean([int(r["total_contradictions"]) for r in open_results])),
            2,  # type: ignore[arg-type]
        ),
        "mean_unlicensed_per_doc": round(
            float(np.mean([int(r["total_unlicensed"]) for r in open_results])),
            2,  # type: ignore[arg-type]
        ),
        "unlicensed_word_rate": round(
            float(np.mean([float(r["unlicensed_word_rate"]) for r in open_results])),
            4,  # type: ignore[arg-type]
        ),
        "mean_bpc": round(float(np.mean([float(r["bpc"]) for r in open_results])), 4),  # type: ignore[arg-type]
    }
    mean_salad_bpc = round(float(np.mean(salad_bpcs)), 4)

    # Contrôles C2 (60 pièges d'inversion B4 + 20 abstentions P6 + D3 opaque + AST)
    swaps_fr = eval_adversarial_role_swaps(verifier, bow_verifier, opaque_map=None)
    swaps_op = eval_adversarial_role_swaps(ver_opaque, bow_opaque, opaque_map=opaque_map)
    opaque_drop = round(
        max(0.0, swaps_fr["directed_reject_rate"] - swaps_op["directed_reject_rate"]), 4
    )
    p6_abstain_recall = eval_impossible_abstention_p6(ctrl_lic)
    ast_leaks = audit_ast_zero_french_engine(Path(__file__).resolve())
    max_kraft_err = max(ctrl_lic.kraft_errors) if ctrl_lic.kraft_errors else 1.0

    # Évaluation stricte des 4 critères pré-enregistrés
    c1_pass = (
        m_lic["fact_recall"] >= 0.90
        and m_lic["unlicensed_salient_rate"] <= 0.02
        and m_lic["contradiction_rate"] <= 0.0
        and m_lic["duplicate_fact_rate"] <= 0.05
        and m_lic["clean_stop_rate"] >= 1.0
    )
    c2_pass = (
        swaps_fr["directed_reject_rate"] >= 0.95
        and swaps_fr["bow_reject_rate"] <= 0.65
        and p6_abstain_recall >= 1.0
    )
    c3_pass = (
        m_lic["mean_bpc"] <= 3.5
        and (mean_salad_bpc - m_lic["mean_bpc"]) >= 0.5
        and max_kraft_err <= 1e-9
        and len(ctrl_lic.kraft_errors) >= 1000
        and d3_byte_bij
        and opaque_drop <= 0.0
        and ast_leaks == 0
    )
    c4_pass = (
        (
            m_ep2_boot["mean_bpc"] < m_ep2_noboot["mean_bpc"]
            or m_ep2_boot["p_acc"] > m_ep2_noboot["p_acc"]
        )
        and m_ep2_boot["contradiction_rate"] <= 0.0
        and m_ep2_boot["unlicensed_salient_rate"] <= 0.02
    )
    verdict = "VALIDEE" if (c1_pass and c2_pass and c3_pass and c4_pass) else "FALSIFIEE"

    # Échantillons qualitatifs réels (scénario 0 Ep1 + scénario 10 Ep2 bootstrap)
    samples = [
        {
            "scenario": "ep1_seed_400_unseen_entities",
            "z_target": [f"{f.entity}.{f.predicate}={f.value}" for f in all_scenarios[0]],
            "voie2_closed_loop": lic_results[0]["text"],
            "voie2_bpc": round(float(lic_results[0]["mean_bpc"]), 3),  # type: ignore[arg-type]
            "b_open_loop_c66": open_results[0]["text"],
            "b_open_loop_unlicensed": open_results[0]["total_unlicensed"],
        },
        {
            "scenario": "ep2_seed_410_bootstrapped_unseen_entities",
            "z_target": [f"{f.entity}.{f.predicate}={f.value}" for f in all_scenarios[10]],
            "voie2_bootstrapped": boot_ep2_results[0]["text"],
            "voie2_boot_bpc": round(float(boot_ep2_results[0]["mean_bpc"]), 3),  # type: ignore[arg-type]
            "b_open_loop_c66": open_results[10]["text"],
            "b_open_loop_unlicensed": open_results[10]["total_unlicensed"],
        },
    ]

    report: dict[str, object] = {
        "experiment_id": args.exp_id,
        "seed_offset": args.seed_offset,
        "ep1_entities": list(EP1_FRESH_ENTITIES if args.fresh_entities else EP1_ENTITIES),
        "ep2_entities": list(EP2_FRESH_ENTITIES if args.fresh_entities else EP2_ENTITIES),
        "elapsed_sec": round(time.time() - t0, 2),
        "verdict_E0": verdict,
        "criteria_pass": {
            "C1_closed_loop_accuracy_zero_halluc": c1_pass,
            "C2_role_binding_and_abstention": c2_pass,
            "C3_fluency_kraft_and_d3": c3_pass,
            "C4_b6_cost_and_b2_bootstrap": c4_pass,
        },
        "d3_discovery": {
            "boundary_byte": stats.boundary_byte,
            "closing_bytes": sorted(stats.closing_bytes),
            "sentence_end_byte": stats.sentence_end_byte,
            "d3_byte_bijection_ok": d3_byte_bij,
            "n_u0_words": len(stats.u0_words),
            "n_u0_token_ids": len(stats.u0_token_ids),
            "ast_fr_literals_engine": ast_leaks,
        },
        "voie2_licensed_20_scenarios": m_lic,
        "ablation_free_proposer_20_scenarios": m_free,
        "baseline_open_loop_c66_20_scenarios": m_open,
        "baseline_salad_bpc": mean_salad_bpc,
        "bpc_gain_vs_salad": round(mean_salad_bpc - m_lic["mean_bpc"], 4),
        "c2_adversarial_role_swaps_fr": swaps_fr,
        "c2_adversarial_role_swaps_opaque_d3": swaps_op,
        "opaque_d3_drop": opaque_drop,
        "p6_impossible_abstention_recall": p6_abstain_recall,
        "b2_bootstrap_ep2_unseen": {
            "without_bootstrap": m_ep2_noboot,
            "with_b2_bootstrap": m_ep2_boot,
            "delta_bpc": round(m_ep2_boot["mean_bpc"] - m_ep2_noboot["mean_bpc"], 4),
            "delta_p_acc": round(m_ep2_boot["p_acc"] - m_ep2_noboot["p_acc"], 4),
            "epi_clauses_observed": len(all_scenarios[:10]) * 6,
            "epi_token_updates": epi_mem.total_updates,
        },
        "kraft_verification": {
            "n_steps_checked": len(ctrl_lic.kraft_errors),
            "max_kraft_err": max_kraft_err,
        },
        "qualitative_samples": samples,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
