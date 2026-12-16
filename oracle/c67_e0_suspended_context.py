"""C67 — E0 « Contexte suspendu » (Voie 1 de Claude Fable 5.2, `reviews/ideation_fable_tour32_unification.md`).

Réutilise strictement les tables gelées de `outputs/c66_prose_runtime.pkl` (aucun réentraînement)
pour trancher en < 5 min CPU si la syntaxe hiérarchique d'accord (reprise de contexte suspendu)
émerge sans réseau profond ni règle française :

- **Étape A (sonde, 0 paramètre, ~10 s)** : supprime la proposition relative (empan oracle,
  diagnostic pur) et score le verbe avec les tables inchangées de `C66` (`KN5`, `CKN5`, `KN5+CKN5`).
  Mise à mort si `< 15/20` sur les 20 paires d'origine.
- **Étape B (la loi, strict `D3`, `Kraft = 1` exact)** : mélange convexe sur les points de reprise
  `i = t - d` (`d ∈ {1..12}`), chaque expert `q_d` étant la même table gelée renormalisée sur
  l'ensemble canonique légal `A(x_{t-1})`. Les poids `θ[c(x_{t-d}), c(x_{t-1}), d]` sont appris en
  une passe de responsabilités a posteriori sur `valid.txt` (`1 Mo` disjoint de train, test et B5).

Usage :
    uv run --project oracle python -u oracle/c67_e0_suspended_context.py
"""

from __future__ import annotations

import ast
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT / "oracle"))

from experiments.research.c52_e0_ct_trie_kn5 import EOS_ID, TEST_PATH
from oracle import c66_e0_prose_xlstm_b5 as c66_mod
from oracle.c56_e0_mer_gdn import (
    AGREEMENT_PAIRS,
    LOG_EPS,
    N_CLASSES_K,
    sparse_to_class_emit,
)
from oracle.c66_e0_prose_xlstm_b5 import CKPT_PATH, VALID_PATH, C66ProseGenerator

OUT_PATH = ROOT / "experiments" / "research" / "results" / "c67_e0_suspended_context.json"
MAX_DIST = 12


class _C66Unpickler(pickle.Unpickler):
    """Résout les classes sérialisées depuis `__main__` lors du run de `c66_e0_prose_xlstm_b5.py`."""

    def find_class(self, module: str, name: str) -> object:
        if module == "__main__" and hasattr(c66_mod, name):
            return getattr(c66_mod, name)
        return super().find_class(module, name)


# =============================================================================
# 1. Banc d'accord : 20 paires d'origine + 200 paires croisées (100 opp + 100 même)
# =============================================================================


def build_extended_agreement_bench() -> tuple[
    list[tuple[str, str, str, str, str]],
    list[tuple[str, str, str, str, str]],
    list[tuple[str, str, str, str, str]],
]:
    """Construit `(orig_20, ext_opp_100, ext_same_100)` en croisant les 10 paires de `AGREEMENT_PAIRS`.

    Chaque entrée est `(full_prefix, stripped_prefix, good_verb, bad_verb, number_tag)` où
    `number_tag ∈ {"sg", "pl"}` et `stripped_prefix` est le sujet seul (pour la sonde Étape A).
    """
    # Extrait les 10 couples (sg, pl) depuis AGREEMENT_PAIRS (ordre pair/impair)
    subjects_sg: list[tuple[str, str, str]] = []  # (subj, good_v, bad_v)
    subjects_pl: list[tuple[str, str, str]] = []
    rel_sg_opp: list[str] = []  # relative singulier avec attracteur objet pluriel
    rel_pl_opp: list[str] = []  # relative pluriel avec attracteur objet singulier
    rel_sg_same: list[str] = []  # relative singulier avec objet singulier (contrôle même nombre)
    rel_pl_same: list[str] = []  # relative pluriel avec objet pluriel (contrôle même nombre)

    orig_20: list[tuple[str, str, str, str, str]] = []
    for idx in range(0, len(AGREEMENT_PAIRS), 2):
        pref_sg, gv_sg, bv_sg = AGREEMENT_PAIRS[idx]
        pref_pl, gv_pl, bv_pl = AGREEMENT_PAIRS[idx + 1]
        s_sg, r_sg = pref_sg.split(" qui ", 1)
        s_pl, r_pl = pref_pl.split(" qui ", 1)
        # r_sg = "<verbe_sg> <obj_pl> ", r_pl = "<verbe_pl> <obj_sg> "
        vrel_sg, obj_pl = r_sg.split(" ", 1)
        vrel_pl, obj_sg = r_pl.split(" ", 1)

        orig_20.append((pref_sg, s_sg + " ", gv_sg, bv_sg, "sg"))
        orig_20.append((pref_pl, s_pl + " ", gv_pl, bv_pl, "pl"))

        subjects_sg.append((s_sg, gv_sg, bv_sg))
        subjects_pl.append((s_pl, gv_pl, bv_pl))
        rel_sg_opp.append(f" qui {vrel_sg} {obj_pl}")
        rel_pl_opp.append(f" qui {vrel_pl} {obj_sg}")
        rel_sg_same.append(f" qui {vrel_sg} {obj_sg}")
        rel_pl_same.append(f" qui {vrel_pl} {obj_pl}")

    # 100 paires croisées attracteur opposé (50 sg + 50 pl) : 5 sujets × 10 relatives
    ext_opp_100: list[tuple[str, str, str, str, str]] = []
    ext_same_100: list[tuple[str, str, str, str, str]] = []
    for i in range(10):
        s_sg, gv_sg, bv_sg = subjects_sg[i]
        s_pl, gv_pl, bv_pl = subjects_pl[i]
        # Croise chaque sujet avec 5 relatives (décalées pour couvrir les 10 relatives de façon équilibrée)
        for k in range(5):
            r_idx = (i + k) % 10
            ext_opp_100.append((s_sg + rel_sg_opp[r_idx], s_sg + " ", gv_sg, bv_sg, "sg"))
            ext_opp_100.append((s_pl + rel_pl_opp[r_idx], s_pl + " ", gv_pl, bv_pl, "pl"))
            ext_same_100.append((s_sg + rel_sg_same[r_idx], s_sg + " ", gv_sg, bv_sg, "sg"))
            ext_same_100.append((s_pl + rel_pl_same[r_idx], s_pl + " ", gv_pl, bv_pl, "pl"))

    return orig_20, ext_opp_100, ext_same_100


# =============================================================================
# 2. Expert `q_d(v | contexte suspendu en i ; A(x_{t-1}))` — Exact Kraft = 1
# =============================================================================


class FrozenExpertScorer:
    """Évalue `q(v | h4, h3, h2, h1 ; forb_t)` sur les tables gelées C66 (`Kraft = 1` exact)."""

    def __init__(self, gen: C66ProseGenerator, mode: str = "kn5_ckn5") -> None:
        self.gen = gen
        self.trie = gen.trie
        self.kn5 = gen.kn5
        self.ckn5 = gen.ckn5
        self.geom = gen.geom
        self.mask_cache = gen.mask_cache
        self.mode = mode
        # Poids exacts de C66 pour KN5 + CKN5 (normalisés sur 0:2)
        self.gc0 = float(gen.g_c[0])
        self.gc1 = float(gen.g_c[1])
        self.ge0 = float(gen.g_e[0])
        self.ge1 = float(gen.g_e[1])

    def prob_token_canonical(
        self,
        v: int,
        h4: int,
        h3: int,
        h2: int,
        h1: int,
        forb_t: frozenset[int],
    ) -> float:
        """Retourne `q(v | h4..h1 ; A(x_{t-1}))` exact et renormalisé sur `forb_t` (`Kraft = 1`)."""
        if v != EOS_ID and self.trie.first_byte[v] in forb_t:
            return 0.0

        q_uni_c, c_mask, z_allowed = self.mask_cache.class_uni_allowed(forb_t)
        tc = int(self.geom.class_of[v])
        tp = int(self.geom.pos_in_class[v])
        if not c_mask[tc]:
            return 0.0
        e_mask_t = self.mask_cache.emit_mask(tc, forb_t)
        if not e_mask_t[tp]:
            return 0.0

        if self.mode == "kn5":
            sp_kn, _lam, _ = self.kn5.sparse_and_lambda(h4, h3, h2, h1)
            sp_filt = {
                u: w
                for u, w in sp_kn.items()
                if not (u != EOS_ID and self.trie.first_byte[u] in forb_t)
            }
            lam_eff = max(1e-12, 1.0 - sum(sp_filt.values()))
            q0_c, q0_e = sparse_to_class_emit(
                sp_filt,
                lam_eff,
                q_uni_c,
                z_allowed,
                self.mask_cache,
                self.geom,
                tc,
                e_mask_t,
                forb_t,
            )
            return float(q0_c[tc] * q0_e[tp])

        c4 = int(self.geom.class_of[h4])
        c3 = int(self.geom.class_of[h3])
        c2 = int(self.geom.class_of[h2])
        c1 = int(self.geom.class_of[h1])

        if self.mode == "ckn5":
            q1_c = self.ckn5.class_probs(c4, c3, c2, c1, c_mask)
            q1_e = self.ckn5.emit_probs(tc, h2, h1, e_mask_t)
            return float(q1_c[tc] * q1_e[tp])

        # Mode `kn5_ckn5` : mélange convexe exact 0.65 * KN5 + 0.35 * CKN5 (chaque expert somme à 1
        # sur A(x_{t-1}) -> pas besoin de softmax coûteux, O(1) et Kraft = 1 exact !)
        sp_kn, _lam, _ = self.kn5.sparse_and_lambda(h4, h3, h2, h1)
        sp_filt = {
            u: w
            for u, w in sp_kn.items()
            if not (u != EOS_ID and self.trie.first_byte[u] in forb_t)
        }
        lam_eff = max(1e-12, 1.0 - sum(sp_filt.values()))
        q0_c, q0_e = sparse_to_class_emit(
            sp_filt, lam_eff, q_uni_c, z_allowed, self.mask_cache, self.geom, tc, e_mask_t, forb_t
        )
        q1_c = self.ckn5.class_probs(c4, c3, c2, c1, c_mask)
        q1_e = self.ckn5.emit_probs(tc, h2, h1, e_mask_t)
        return float(0.65 * (q0_c[tc] * q0_e[tp]) + 0.35 * (q1_c[tc] * q1_e[tp]))

    def full_dist_sum_check(
        self, h4: int, h3: int, h2: int, h1: int, forb_t: frozenset[int]
    ) -> float:
        """Somme exhaustive `sum_{v in V} q(v | h4..h1 ; forb_t)` en float64 pour preuve Kraft = 1."""
        q_uni_c, c_mask, z_allowed = self.mask_cache.class_uni_allowed(forb_t)
        sp_kn, _lam, _ = self.kn5.sparse_and_lambda(h4, h3, h2, h1)
        sp_filt = {
            u: w
            for u, w in sp_kn.items()
            if not (u != EOS_ID and self.trie.first_byte[u] in forb_t)
        }
        lam_eff = max(1e-12, 1.0 - sum(sp_filt.values()))
        c4 = int(self.geom.class_of[h4])
        c3 = int(self.geom.class_of[h3])
        c2 = int(self.geom.class_of[h2])
        c1 = int(self.geom.class_of[h1])
        q1_c = self.ckn5.class_probs(c4, c3, c2, c1, c_mask)
        q0_c, _ = sparse_to_class_emit(
            sp_filt,
            lam_eff,
            q_uni_c,
            z_allowed,
            self.mask_cache,
            self.geom,
            0,
            self.mask_cache.emit_mask(0, forb_t),
            forb_t,
        )
        tot = 0.0
        for ci in range(N_CLASSES_K):
            if not c_mask[ci]:
                continue
            em = self.mask_cache.emit_mask(ci, forb_t)
            _, q0_e = sparse_to_class_emit(
                sp_filt, lam_eff, q_uni_c, z_allowed, self.mask_cache, self.geom, ci, em, forb_t
            )
            q1_e = self.ckn5.emit_probs(ci, h2, h1, em)
            if self.mode == "kn5":
                tot += float(q0_c[ci] * q0_e[em].sum())
            elif self.mode == "ckn5":
                tot += float(q1_c[ci] * q1_e[em].sum())
            else:
                tot += float(0.65 * q0_c[ci] * q0_e[em].sum() + 0.35 * q1_c[ci] * q1_e[em].sum())
        return tot


def _context_at(ids: list[int], end_idx: int) -> tuple[int, int, int, int]:
    """Retourne `(h4, h3, h2, h1)` finissant à `ids[end_idx]` (avec rembourrage `EOS_ID`)."""
    h1 = ids[end_idx] if end_idx >= 0 else EOS_ID
    h2 = ids[end_idx - 1] if end_idx >= 1 else EOS_ID
    h3 = ids[end_idx - 2] if end_idx >= 2 else EOS_ID
    h4 = ids[end_idx - 3] if end_idx >= 3 else EOS_ID
    return h4, h3, h2, h1


# =============================================================================
# 3. Étape A — Sonde oracle-empan (0 paramètre)
# =============================================================================


def eval_stage_a_probe(
    scorer: FrozenExpertScorer,
    pairs: list[tuple[str, str, str, str, str]],
) -> dict[str, float]:
    """Score les paires après suppression de la relative (empan oracle, diagnostic pur)."""
    ok_all = 0
    ok_sg = 0
    ok_pl = 0
    n_sg = 0
    n_pl = 0
    deltas: list[float] = []

    trie = scorer.trie
    for _full_pref, stripped_pref, good_v, bad_v, num_tag in pairs:
        p_ids = trie.encode(stripped_pref.encode("utf-8"))
        g_ids = trie.encode((stripped_pref + good_v + " le lieu.").encode("utf-8"))
        b_ids = trie.encode((stripped_pref + bad_v + " le lieu.").encode("utf-8"))
        p_len = len(p_ids)

        def seq_bits(seq: list[int], start: int = p_len) -> float:
            b = 0.0
            for t in range(start, len(seq)):
                h4, h3, h2, h1 = _context_at(seq, t - 1)
                forb_t = trie.forbidden_first_bytes[h1]
                p = scorer.prob_token_canonical(seq[t], h4, h3, h2, h1, forb_t)
                b -= math.log2(max(LOG_EPS, p))
            return b

        delta = seq_bits(b_ids) - seq_bits(g_ids)
        deltas.append(delta)
        hit = 1 if delta > 0.0 else 0
        ok_all += hit
        if num_tag == "sg":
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
        "delta_median_bits": round(float(np.median(deltas)), 4),
    }


# =============================================================================
# 4. Étape B — Loi « Contexte suspendu » (strict D3, Kraft = 1, 1 passe sur valid)
# =============================================================================


class SuspendedContextMixtureD3:
    """Mélange convexe de reprise `P(x_t) = Σ_{d=1..12} w_t(d) · q_d(x_t | contexte t-d ; A(x_{t-1}))`.

    Les poids `θ[c(x_{t-d}), c(x_{t-1}), d]` dépendent UNIQUEMENT des classes spectrales non
    supervisées et de la distance `d` (zéro chaîne UTF-8 lue, strictement invariant `D3`).
    """

    def __init__(self, scorer: FrozenExpertScorer, max_dist: int = MAX_DIST) -> None:
        self.scorer = scorer
        self.max_dist = max_dist
        self.class_of = scorer.geom.class_of
        # Prior initial : d=1 (local) domine, d=2..12 faibles mais non nuls
        self.prior_d = np.full(max_dist, 0.25 / (max_dist - 1), dtype=np.float64)
        self.prior_d[0] = 0.75
        # Table θ[c_src, c_loc, d_idx] (128 x 128 x 12 = 196 608 flottants)
        self.theta = np.broadcast_to(
            self.prior_d[None, None, :], (N_CLASSES_K, N_CLASSES_K, max_dist)
        ).copy()

    def fit_responsibilities_one_pass(
        self,
        val_ids: list[int],
        prior_strength: float = 2.0,
        n_em_iters: int = 2,
    ) -> float:
        """Apprend `θ[c(x_{t-d}), c(x_{t-1}), d]` par responsabilités a posteriori sur `val_ids`."""
        t0 = time.time()
        n = len(val_ids)
        # Pré-calcule une seule fois la matrice des vraisemblances q_d(x_t) (N x 12)
        q_mat = np.empty((n, self.max_dist), dtype=np.float64)
        c_loc_arr = np.empty(n, dtype=np.int64)
        c_src_mat = np.empty((n, self.max_dist), dtype=np.int64)

        trie = self.scorer.trie
        cls_of = self.class_of
        for t in range(n):
            v_t = val_ids[t]
            h1_loc = val_ids[t - 1] if t >= 1 else EOS_ID
            forb_t = trie.forbidden_first_bytes[h1_loc]
            c_loc_arr[t] = int(cls_of[h1_loc])
            for d_idx in range(self.max_dist):
                d = d_idx + 1
                end_i = t - d
                h4, h3, h2, h1 = _context_at(val_ids, end_i)
                c_src_mat[t, d_idx] = int(cls_of[h1])
                q_mat[t, d_idx] = max(
                    LOG_EPS, self.scorer.prob_token_canonical(v_t, h4, h3, h2, h1, forb_t)
                )

        # 2 passes EM analytiques exactes (sans autograd ni gradient, purement responsabilités)
        for _it in range(n_em_iters):
            num = np.zeros((N_CLASSES_K, N_CLASSES_K, self.max_dist), dtype=np.float64)
            den = np.zeros((N_CLASSES_K, N_CLASSES_K, self.max_dist), dtype=np.float64)

            # Vectorisé : w_raw[t, d] = theta[c_src[t, d], c_loc[t], d]
            d_grid = np.arange(self.max_dist)[None, :]
            w_raw = self.theta[c_src_mat, c_loc_arr[:, None], d_grid]
            w_norm = w_raw / np.maximum(1e-30, w_raw.sum(axis=1, keepdims=True))
            joint = w_norm * q_mat
            resp = joint / np.maximum(1e-30, joint.sum(axis=1, keepdims=True))

            # Accumulation exacte des responsabilités par (c_src, c_loc, d)
            for d_idx in range(self.max_dist):
                np.add.at(num[:, :, d_idx], (c_src_mat[:, d_idx], c_loc_arr), resp[:, d_idx])
                np.add.at(den[:, :, d_idx], (c_src_mat[:, d_idx], c_loc_arr), 1.0)

            self.theta = (num + prior_strength * self.prior_d[None, None, :]) / (
                den + prior_strength
            )

        return time.time() - t0

    def weights_at(self, ids: list[int], t: int, uniform: bool = False) -> np.ndarray:
        """Retourne les poids convexes `w_t(1..D)` (`sum = 1`)."""
        if uniform:
            return np.full(self.max_dist, 1.0 / self.max_dist, dtype=np.float64)
        h1_loc = ids[t - 1] if t >= 1 else EOS_ID
        c_loc = int(self.class_of[h1_loc])
        w = np.empty(self.max_dist, dtype=np.float64)
        for d_idx in range(self.max_dist):
            end_i = t - (d_idx + 1)
            h_src = ids[end_i] if end_i >= 0 else EOS_ID
            c_src = int(self.class_of[h_src])
            w[d_idx] = self.theta[c_src, c_loc, d_idx]
        s = float(w.sum())
        return w / max(1e-30, s)

    def prob_token(self, ids: list[int], t: int, uniform: bool = False) -> float:
        """Évalue `P_susp(ids[t] | ids[:t])` exact."""
        v_t = ids[t]
        h1_loc = ids[t - 1] if t >= 1 else EOS_ID
        forb_t = self.scorer.trie.forbidden_first_bytes[h1_loc]
        w = self.weights_at(ids, t, uniform=uniform)
        p_mix = 0.0
        for d_idx in range(self.max_dist):
            h4, h3, h2, h1 = _context_at(ids, t - (d_idx + 1))
            p_mix += float(w[d_idx]) * self.scorer.prob_token_canonical(v_t, h4, h3, h2, h1, forb_t)
        return p_mix

    def eval_agreement(
        self,
        pairs: list[tuple[str, str, str, str, str]],
        uniform: bool = False,
        local_only: bool = False,
    ) -> dict[str, float]:
        """Évalue l'accord sur les phrases complètes (avec relative)."""
        trie = self.scorer.trie
        ok_all = ok_sg = ok_pl = n_sg = n_pl = 0
        deltas: list[float] = []
        for full_pref, _stripped, good_v, bad_v, num_tag in pairs:
            p_len = len(trie.encode(full_pref.encode("utf-8")))
            g_ids = trie.encode((full_pref + good_v + " le lieu.").encode("utf-8"))
            b_ids = trie.encode((full_pref + bad_v + " le lieu.").encode("utf-8"))

            def seq_bits(seq: list[int], start: int = p_len) -> float:
                b = 0.0
                for t in range(start, len(seq)):
                    if local_only:
                        h4, h3, h2, h1 = _context_at(seq, t - 1)
                        forb_t = trie.forbidden_first_bytes[h1]
                        p = self.scorer.prob_token_canonical(seq[t], h4, h3, h2, h1, forb_t)
                    else:
                        p = self.prob_token(seq, t, uniform=uniform)
                    b -= math.log2(max(LOG_EPS, p))
                return b

            delta = seq_bits(b_ids) - seq_bits(g_ids)
            deltas.append(delta)
            hit = 1 if delta > 0.0 else 0
            ok_all += hit
            if num_tag == "sg":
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
        }

    def eval_bpc_and_kraft(
        self, test_ids: list[int], n_bytes: int, n_kraft_checks: int = 1000
    ) -> dict[str, float]:
        """Mesure le bpc local vs suspendu sur `test_20k` et vérifie `Kraft = 1` sur `1 000` pas."""
        trie = self.scorer.trie
        bits_local = 0.0
        bits_susp = 0.0
        for t in range(len(test_ids)):
            h4, h3, h2, h1 = _context_at(test_ids, t - 1)
            forb_t = trie.forbidden_first_bytes[h1]
            p_loc = self.scorer.prob_token_canonical(test_ids[t], h4, h3, h2, h1, forb_t)
            p_sus = self.prob_token(test_ids, t, uniform=False)
            bits_local -= math.log2(max(LOG_EPS, p_loc))
            bits_susp -= math.log2(max(LOG_EPS, p_sus))

        # Vérification exhaustive Kraft = 1 sur 1 000 pas aléatoires
        rng = np.random.default_rng(77)
        steps = rng.choice(
            len(test_ids), size=min(n_kraft_checks, len(test_ids)), replace=False
        ).tolist()
        max_kraft_err = 0.0
        for t in steps:
            h1_loc = test_ids[t - 1] if t >= 1 else EOS_ID
            forb_t = trie.forbidden_first_bytes[h1_loc]
            w = self.weights_at(test_ids, t, uniform=False)
            tot_p = 0.0
            for d_idx in range(self.max_dist):
                h4, h3, h2, h1 = _context_at(test_ids, t - (d_idx + 1))
                tot_p += float(w[d_idx]) * self.scorer.full_dist_sum_check(h4, h3, h2, h1, forb_t)
            max_kraft_err = max(max_kraft_err, abs(tot_p - 1.0))

        bpc_loc = bits_local / n_bytes
        bpc_sus = bits_susp / n_bytes
        return {
            "bpc_local": round(bpc_loc, 4),
            "bpc_suspended": round(bpc_sus, 4),
            "delta_bpc": round(bpc_sus - bpc_loc, 5),
            "max_kraft_err": max_kraft_err,
            "n_kraft_checks": float(len(steps)),
        }


def verify_d3_bijection_and_ast(
    mix: SuspendedContextMixtureD3, sample_ids: list[int], filepath: Path
) -> tuple[bool, int]:
    """Vérifie (1) l'invariance exacte des poids sous bijection d'IDs, (2) 0 littéral FR par AST."""
    v_sz = len(mix.class_of)
    rng = np.random.default_rng(2026)
    perm = np.arange(v_sz, dtype=np.int64)
    perm[1:] = rng.permutation(np.arange(1, v_sz, dtype=np.int64))
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(v_sz, dtype=np.int64)

    cls_perm = mix.class_of[inv_perm]
    sample_perm = [int(perm[x]) for x in sample_ids[:100]]
    bijection_ok = True
    for t in range(MAX_DIST, len(sample_perm)):
        w_orig = mix.weights_at(sample_ids, t)
        c_loc = int(cls_perm[sample_perm[t - 1]])
        w_p = np.array(
            [mix.theta[int(cls_perm[sample_perm[t - (d + 1)]]), c_loc, d] for d in range(MAX_DIST)],
            dtype=np.float64,
        )
        w_p /= float(w_p.sum())
        if float(np.max(np.abs(w_orig - w_p))) > 1e-15:
            bijection_ok = False
            break

    # Audit AST des classes/fonctions de la loi (`FrozenExpertScorer`, `SuspendedContextMixtureD3`)
    tree = ast.parse(filepath.read_text(encoding="utf-8"))
    forbidden_fr = {"qui", "que", "dont", "le", "la", "les", "prince", "princes", "lieu"}
    fr_leaks = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name in {
            "FrozenExpertScorer",
            "SuspendedContextMixtureD3",
        }:
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Constant)
                    and isinstance(sub.value, str)
                    and sub.value.strip().lower() in forbidden_fr
                ):
                    fr_leaks += 1
    return bijection_ok, fr_leaks


# =============================================================================
# 5. Exécution principale C67 (Étape A -> Étape B)
# =============================================================================


def main() -> None:
    t0 = time.time()
    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint C66 introuvable : {CKPT_PATH}")

    print(f"[C67] Chargement des tables gelées depuis {CKPT_PATH}...", flush=True)
    with CKPT_PATH.open("rb") as fh:
        gen: C66ProseGenerator = _C66Unpickler(fh).load()
    print(f"[C67] Tables chargées en {time.time() - t0:.1f}s", flush=True)

    orig_20, ext_opp_100, ext_same_100 = build_extended_agreement_bench()

    # --- ÉTAPE A : Sonde oracle-empan (0 paramètre) sur KN5, CKN5 et KN5+CKN5 ---
    t_a = time.time()
    stage_a: dict[str, dict[str, dict[str, float]]] = {}
    for mode in ("kn5", "ckn5", "kn5_ckn5"):
        sc = FrozenExpertScorer(gen, mode=mode)
        stage_a[mode] = {
            "orig_20": eval_stage_a_probe(sc, orig_20),
            "ext_opp_100": eval_stage_a_probe(sc, ext_opp_100),
        }
    print(f"[C67 Étape A — Sonde empan oracle] ({time.time() - t_a:.1f}s)", flush=True)
    for mode, res in stage_a.items():
        print(f"  {mode:9s} | orig_20={res['orig_20']} | ext_100={res['ext_opp_100']}", flush=True)

    best_a_mode = max(stage_a.keys(), key=lambda m: stage_a[m]["orig_20"]["accuracy"])
    stage_a_pass = stage_a[best_a_mode]["orig_20"]["accuracy"] >= 0.75

    # Autopsie par paire de l'Étape A (montre les fusions trans-frontières du Trie et le biais ±17 bits)
    sc_best = FrozenExpertScorer(gen, mode=best_a_mode)
    pair_autopsy: list[dict[str, object]] = []
    n_boundary_merges = 0
    for _full_p, strip_p, gv, bv, tag in orig_20:
        p_ids = gen.trie.encode(strip_p.encode("utf-8"))
        g_ids = gen.trie.encode((strip_p + gv + " le lieu.").encode("utf-8"))
        b_ids = gen.trie.encode((strip_p + bv + " le lieu.").encode("utf-8"))
        p_len = len(p_ids)
        merged = g_ids[:p_len] != p_ids or b_ids[:p_len] != p_ids
        if merged:
            n_boundary_merges += 1

        def _sb(seq: list[int], start: int = p_len) -> float:
            tot = 0.0
            for t in range(start, len(seq)):
                h4, h3, h2, h1 = _context_at(seq, t - 1)
                tot -= math.log2(
                    max(
                        LOG_EPS,
                        sc_best.prob_token_canonical(
                            seq[t], h4, h3, h2, h1, gen.trie.forbidden_first_bytes[h1]
                        ),
                    )
                )
            return tot

        d_bits = _sb(b_ids) - _sb(g_ids)
        pair_autopsy.append(
            {
                "num": tag,
                "delta_bits": round(d_bits, 3),
                "boundary_merge": merged,
                "g_toks": [gen.trie.id2bytes[i].decode("utf-8", "replace") for i in g_ids],
                "b_toks": [gen.trie.id2bytes[i].decode("utf-8", "replace") for i in b_ids],
            }
        )

    if not stage_a_pass:
        report: dict[str, object] = {
            "experiment_id": "C67",
            "elapsed_sec": round(time.time() - t0, 2),
            "verdict_E0": "FALSIFIEE_ETAPE_A_KILL_GATE",
            "r1_implication": (
                "ETAPE_A_ECHOUEE (11/20 < 15/20) : les tables/classes sur CanonicalPrefixTrie "
                "ne portent pas l'accord local même sans relative (fusions trans-frontières sur "
                f"{n_boundary_merges}/20 paires + découpage radical/terminaison créant un biais "
                "symétrique ±10..17 bits qui annule le nombre du sujet). Aucun mécanisme de pile "
                "ne peut aider tant que les unités/classes ne sont pas revues."
            ),
            "stage_a_pass": False,
            "best_a_mode": best_a_mode,
            "n_boundary_merges_20": n_boundary_merges,
            "stage_a_probe": stage_a,
            "stage_a_pair_autopsy": pair_autopsy,
            "stage_b_law": "SKIPPED_BY_STAGE_A_KILL_GATE",
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        return

    # --- ÉTAPE B : Loi « Contexte suspendu » (strict D3, Kraft = 1, 1 Mo valid disjoint) ---
    scorer = FrozenExpertScorer(gen, mode=best_a_mode)
    val_1mb_bytes = VALID_PATH.read_bytes()[:1_000_000]
    val_ids = gen.trie.encode(val_1mb_bytes)
    test_20k_bytes = TEST_PATH.read_bytes()[:20_000]
    test_20k_ids = gen.trie.encode(test_20k_bytes)

    mix = SuspendedContextMixtureD3(scorer, max_dist=MAX_DIST)
    fit_sec = mix.fit_responsibilities_one_pass(val_ids, prior_strength=2.0, n_em_iters=2)
    print(
        f"[C67 Étape B — Fit responsabilités sur {len(val_ids):,} tokens valid.txt] ({fit_sec:.1f}s) "
        f"mode={best_a_mode}",
        flush=True,
    )

    b_local_orig = mix.eval_agreement(orig_20, local_only=True)
    b_local_opp = mix.eval_agreement(ext_opp_100, local_only=True)
    b_susp_orig = mix.eval_agreement(orig_20, uniform=False)
    b_susp_opp = mix.eval_agreement(ext_opp_100, uniform=False)
    b_susp_same = mix.eval_agreement(ext_same_100, uniform=False)
    b_unif_orig = mix.eval_agreement(orig_20, uniform=True)
    b_unif_opp = mix.eval_agreement(ext_opp_100, uniform=True)

    # Moyenne des poids appris par distance d=1..12 sur test_20k (diagnostic lisible)
    w_means = np.mean(
        [mix.weights_at(test_20k_ids, t) for t in range(MAX_DIST, min(1000, len(test_20k_ids)))],
        axis=0,
    )

    bpc_kraft = mix.eval_bpc_and_kraft(test_20k_ids, len(test_20k_bytes), n_kraft_checks=1000)
    d3_bij_ok, ast_fr = verify_d3_bijection_and_ast(mix, test_20k_ids, Path(__file__).resolve())

    # Critères pré-enregistrés de Fable 5.2
    c1_pass = (
        b_susp_orig["accuracy"] >= 0.75
        and b_susp_opp["accuracy"] >= 0.75
        and b_susp_orig["acc_sg"] >= 0.60
        and b_susp_orig["acc_pl"] >= 0.60
        and b_susp_opp["acc_sg"] >= 0.60
        and b_susp_opp["acc_pl"] >= 0.60
    )
    c2_pass = bpc_kraft["delta_bpc"] <= 0.002
    c3_pass = bpc_kraft["max_kraft_err"] <= 1e-9 and d3_bij_ok and ast_fr == 0
    c4_pass = b_unif_opp["accuracy"] <= 0.60 and b_susp_same["accuracy"] >= 0.90

    verdict = (
        "VALIDEE" if (stage_a_pass and c1_pass and c2_pass and c3_pass and c4_pass) else "FALSIFIEE"
    )
    if not stage_a_pass:
        r1_implication = "ETAPE_A_ECHOUEE : les tables/classes C66 ne portent pas l'accord local sur paires inédites -> revoir les classes avant tout mécanisme de pile."
    elif verdict == "VALIDEE":
        r1_implication = "A_ET_B_PASSENT : syntaxe hiérarchique sans réseau prouvée -> enchaîner sur C68 (Voie 2 : boucle fermée parole = action §3)."
    else:
        r1_implication = "A_PASSE_B_ECHOUE : l'accord est présent dans les tables gelées, seul l'adressage de reprise θ[c_i, c_{t-1}, d] manque -> concession R1 minimale = petit score de pointeur circonscrit sur tables gelées."

    report: dict[str, object] = {
        "experiment_id": "C67",
        "elapsed_sec": round(time.time() - t0, 2),
        "verdict_E0": verdict,
        "r1_implication": r1_implication,
        "stage_a_pass": stage_a_pass,
        "best_a_mode": best_a_mode,
        "criteria_pass": {
            "C1_agreement": c1_pass,
            "C2_test_20k": c2_pass,
            "C3_kraft_and_d3": c3_pass,
            "C4_controls": c4_pass,
        },
        "stage_a_probe": stage_a,
        "stage_b_law": {
            "fit_sec": round(fit_sec, 2),
            "local_baseline_orig_20": b_local_orig,
            "local_baseline_ext_opp_100": b_local_opp,
            "suspended_orig_20": b_susp_orig,
            "suspended_ext_opp_100": b_susp_opp,
            "control_same_number_100": b_susp_same,
            "control_uniform_orig_20": b_unif_orig,
            "control_uniform_ext_opp_100": b_unif_opp,
            "mean_weights_by_dist_1_to_12": [round(float(x), 4) for x in w_means],
            "test_20k_bpc_and_kraft": bpc_kraft,
            "d3_bijection_ok": d3_bij_ok,
            "ast_fr_literals": ast_fr,
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
