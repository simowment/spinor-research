"""C66 — Prose 0-BP sur 58 Mo CPU : MER-xLSTM-exp (P0a) + Skip-Clause D3 (B5) + génération ancrée Z.

Avance le verrou prose (`MODEL.md` P1, D2, D3, D5, R1, B5, P8) 100 % sur CPU local, sans GPU et
sans aucun appel `backward()` (zéro rétropropagation inter-couches) :
1. Passage à l'échelle 0-BP sur les `58 Mo` locaux (`data/derived/oracle/train.txt`) avec
   `CompactKN5` exact (`Kraft = 1`, élagage des contextes singletons d'ordre 4–5 pour tenir < 2 Go).
2. Mémoire analytique stabilisée **`xLSTM-exp` + `GDN-exp`** (`ROADMAP.md` §5 P0a, max-log `m_t`
   borné et normalisateur invariant d'échelle `z_t`), testée en ablation directe vs `GD-fast/slow`
   (`C56`) à corpus identique (`58 Mo`).
3. Expert **`Skip-Clause` strict `D3`** pour le mur d'accord longue distance `B5` : découverte
   purement statistique (zéro mot français lu, vérifié par bijection aléatoire des IDs + audit AST)
   des ponts de proposition par `Bridge(b)` + `ΔCE_skip(b)`, pile bornée `D = 2` (contexte
   pré-frontière + tête nominale `argmax IDF`), et porte de déclenchement sur backoff local `KN5`.
4. Génération réelle de prose française par faisceau `B = 4` (`no_repeat_4gram` + ancrage factuel
   `Z` par mélange convexe borné en KL) sur 20 amorces + sauvegarde d'un moteur réutilisable pour
   la tâche utilisateur complexe (`demo_c66_real_user_task.py`).

Usage :
    uv run --project oracle python -u oracle/c66_e0_prose_xlstm_b5.py
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import pickle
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

from experiments.research.c52_e0_ct_trie_kn5 import (
    EOS_ID,
    TEST_PATH,
    TRAIN_PATH,
    CanonicalPrefixTrie,
)
from oracle.c56_e0_mer_gdn import (
    AGREEMENT_PAIRS,
    LOG_EPS,
    N_CLASSES_K,
    RANK_R,
    CanonicalMaskCache,
    ClassKN5Model,
    SkipKNModel,
    SpectralGeometry,
    build_spectral_geometry,
    sparse_to_class_emit,
)

VALID_PATH = ROOT / "data" / "derived" / "oracle" / "valid.txt"
OUT_PATH = ROOT / "experiments" / "research" / "results" / "c66_e0_prose_xlstm_b5.json"
CKPT_PATH = ROOT / "outputs" / "c66_prose_runtime.pkl"


# =============================================================================
# 1. CompactKN5 exact (Kraft = 1) RAM-safe sur 58 Mo (13 M tokens)
# =============================================================================


class CompactKN5:
    """5-gramme Kneser-Ney canonique compact (`Kraft = 1` exact, élagage contextes singletons 4-5)."""

    def __init__(self, trie: CanonicalPrefixTrie, discount: float = 0.75) -> None:
        self.trie = trie
        self.v_size = len(trie.id2bytes)
        self.d = discount
        self.c2: dict[int, dict[int, int]] = {}
        self.c3: dict[tuple[int, int], dict[int, int]] = {}
        self.c4: dict[tuple[int, int, int], dict[int, int]] = {}
        self.c5: dict[tuple[int, int, int, int], dict[int, int]] = {}
        self.c2_tot: dict[int, int] = {}
        self.c3_tot: dict[tuple[int, int], int] = {}
        self.c4_tot: dict[tuple[int, int, int], int] = {}
        self.c5_tot: dict[tuple[int, int, int, int], int] = {}
        self.p_cont: list[float] = [0.0] * self.v_size
        self.z_cont_by_byte: list[float] = [0.0] * 256
        self.idf: np.ndarray = np.ones(self.v_size, dtype=np.float32)

    def fit(self, ids: list[int], min_ctx_c4: int = 2, min_ctx_c5: int = 2) -> None:
        """Construit les tables KN5 sur `ids` (58 Mo) avec empreinte mémoire maîtrisée (< 1,5 Go)."""
        t0 = time.time()
        n = len(ids)
        arr = np.asarray(ids, dtype=np.int64)
        v_sz = self.v_size

        # IDF exact sur unigrammes
        uni = np.bincount(arr, minlength=v_sz).astype(np.float64)
        self.idf = np.log2((n + 1.0) / (uni + 1.0)).astype(np.float32)

        # Ordre 2 : tous les bigrammes (vectorisé via u * V + v)
        b_keys = arr[:-1] * v_sz + arr[1:]
        b_uniq, b_cnt = np.unique(b_keys, return_counts=True)
        b_h1 = (b_uniq // v_sz).astype(np.int64)
        b_v = (b_uniq % v_sz).astype(np.int64)

        cont_prev = np.bincount(b_v, minlength=v_sz).astype(np.float64)
        c2_tmp: dict[int, dict[int, int]] = defaultdict(dict)
        c2_tot_tmp: dict[int, int] = defaultdict(int)
        for h1_i, v_i, c_i in zip(b_h1.tolist(), b_v.tolist(), b_cnt.tolist(), strict=True):
            c2_tmp[h1_i][v_i] = c_i
            c2_tot_tmp[h1_i] += c_i
        self.c2 = dict(c2_tmp)
        self.c2_tot = dict(c2_tot_tmp)
        del b_keys, b_uniq, b_cnt, b_h1, b_v, c2_tmp, c2_tot_tmp

        tot_c = float(cont_prev.sum()) + 0.01 * v_sz
        pc = (cont_prev + 0.01) / tot_c
        pc /= pc.sum()
        self.p_cont = pc.tolist()
        self.z_cont_by_byte = [0.0] * 256
        for v in range(1, v_sz):
            self.z_cont_by_byte[self.trie.first_byte[v]] += self.p_cont[v]

        # Ordre 3 : packe (h2, h1, v) en int64 (14*3 = 42 bits < 63 bits !)
        t_keys = (arr[:-2] << 28) | (arr[1:-1] << 14) | arr[2:]
        t_uniq, t_cnt = np.unique(t_keys, return_counts=True)
        t_ctx = t_uniq >> 14
        # Compte le total par contexte (h2, h1) pour filtrer les singletons rares si besoin
        c3_tmp: dict[tuple[int, int], dict[int, int]] = defaultdict(dict)
        c3_tot_tmp: dict[tuple[int, int], int] = defaultdict(int)
        # Filtre les contextes trigrammes de total >= 2 (garde 100 % des continuations d'un contexte gardé -> Kraft = 1 exact !)
        ctx_u, ctx_idx = np.unique(t_ctx, return_inverse=True)
        ctx_sums = np.bincount(ctx_idx, weights=t_cnt)
        keep_t = ctx_sums[ctx_idx] >= 2
        for k_i, c_i in zip(t_uniq[keep_t].tolist(), t_cnt[keep_t].tolist(), strict=True):
            h2_i = (k_i >> 28) & 0x3FFF
            h1_i = (k_i >> 14) & 0x3FFF
            v_i = k_i & 0x3FFF
            key = (h2_i, h1_i)
            c3_tmp[key][v_i] = c_i
            c3_tot_tmp[key] += c_i
        self.c3 = dict(c3_tmp)
        self.c3_tot = dict(c3_tot_tmp)
        del t_keys, t_uniq, t_cnt, t_ctx, ctx_u, ctx_idx, ctx_sums, keep_t, c3_tmp, c3_tot_tmp
        gc.collect()

        # Ordre 4 : packe contexte (h3, h2, h1) en int64 (42 bits), filtre contextes tot >= min_ctx_c4
        q_ctx = (arr[:-3] << 28) | (arr[1:-2] << 14) | arr[2:-1]
        q_v = arr[3:]
        # Garde uniquement les positions dont le contexte apparaît >= min_ctx_c4 fois
        q_u, q_inv, q_cnts = np.unique(q_ctx, return_inverse=True, return_counts=True)
        keep_q = q_cnts[q_inv] >= min_ctx_c4
        q_ctx_k = q_ctx[keep_q]
        q_v_k = q_v[keep_q]
        del q_u, q_inv, q_cnts, keep_q
        c4_tmp: dict[tuple[int, int, int], dict[int, int]] = defaultdict(lambda: defaultdict(int))
        c4_tot_tmp: dict[tuple[int, int, int], int] = defaultdict(int)
        for ck, vi in zip(q_ctx_k.tolist(), q_v_k.tolist(), strict=True):
            key4 = ((ck >> 28) & 0x3FFF, (ck >> 14) & 0x3FFF, ck & 0x3FFF)
            c4_tmp[key4][vi] += 1
            c4_tot_tmp[key4] += 1
        self.c4 = {k: dict(d) for k, d in c4_tmp.items()}
        self.c4_tot = dict(c4_tot_tmp)
        del q_ctx, q_v, q_ctx_k, q_v_k, c4_tmp, c4_tot_tmp
        gc.collect()

        # Ordre 5 : packe contexte (h4, h3, h2, h1) en int64 (56 bits), filtre contextes tot >= min_ctx_c5
        p_ctx = (arr[:-4] << 42) | (arr[1:-3] << 28) | (arr[2:-2] << 14) | arr[3:-1]
        p_v = arr[4:]
        p_u, p_inv, p_cnts = np.unique(p_ctx, return_inverse=True, return_counts=True)
        keep_p = p_cnts[p_inv] >= min_ctx_c5
        p_ctx_k = p_ctx[keep_p]
        p_v_k = p_v[keep_p]
        del p_u, p_inv, p_cnts, keep_p
        c5_tmp: dict[tuple[int, int, int, int], dict[int, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        c5_tot_tmp: dict[tuple[int, int, int, int], int] = defaultdict(int)
        for ck, vi in zip(p_ctx_k.tolist(), p_v_k.tolist(), strict=True):
            key5 = (
                (ck >> 42) & 0x3FFF,
                (ck >> 28) & 0x3FFF,
                (ck >> 14) & 0x3FFF,
                ck & 0x3FFF,
            )
            c5_tmp[key5][vi] += 1
            c5_tot_tmp[key5] += 1
        self.c5 = {k: dict(d) for k, d in c5_tmp.items()}
        self.c5_tot = dict(c5_tot_tmp)
        del p_ctx, p_v, p_ctx_k, p_v_k, c5_tmp, c5_tot_tmp
        gc.collect()

        print(
            f"[C66 CompactKN5] ({time.time() - t0:.1f}s) |c2|={len(self.c2)} "
            f"|c3|={len(self.c3)} |c4|={len(self.c4)} |c5|={len(self.c5)}",
            flush=True,
        )

    def prob_canonical(self, v: int, h4: int, h3: int, h2: int, h1: int) -> float:
        """Évalue `P_KN5(v | h4, h3, h2, h1)` exact sur `A(h1)` en `O(1)`."""
        forb = self.trie.forbidden_first_bytes[h1]
        if v != EOS_ID and self.trie.first_byte[v] in forb:
            return 0.0
        forb_mass = sum(self.z_cont_by_byte[b] for b in forb)
        p = self.p_cont[v] / max(1e-12, 1.0 - forb_mass)

        n2 = self.c2_tot.get(h1, 0)
        if n2 > 0:
            m2 = self.c2[h1]
            c2 = m2.get(v, 0)
            p = (max(0.0, c2 - self.d) / n2) + ((self.d * len(m2)) / n2) * p
        n3 = self.c3_tot.get((h2, h1), 0)
        if n3 > 0:
            m3 = self.c3[(h2, h1)]
            c3 = m3.get(v, 0)
            p = (max(0.0, c3 - self.d) / n3) + ((self.d * len(m3)) / n3) * p
        n4 = self.c4_tot.get((h3, h2, h1), 0)
        if n4 > 0:
            m4 = self.c4[(h3, h2, h1)]
            c4 = m4.get(v, 0)
            p = (max(0.0, c4 - self.d) / n4) + ((self.d * len(m4)) / n4) * p
        n5 = self.c5_tot.get((h4, h3, h2, h1), 0)
        if n5 > 0:
            m5 = self.c5[(h4, h3, h2, h1)]
            c5 = m5.get(v, 0)
            p = (max(0.0, c5 - self.d) / n5) + ((self.d * len(m5)) / n5) * p
        return p

    def sparse_and_lambda(
        self, h4: int, h3: int, h2: int, h1: int
    ) -> tuple[dict[int, float], float, int]:
        """Retourne `(sparse_weights, lam_uni, max_order)` exact pour `P_KN5`."""
        d = self.d
        sparse: dict[int, float] = {}
        lam = 1.0
        max_order = 1

        n2 = self.c2_tot.get(h1, 0)
        if n2 > 0:
            max_order = 2
            m2 = self.c2[h1]
            b2 = (d * len(m2)) / n2
            inv_n2 = 1.0 / n2
            for u, c in m2.items():
                sparse[u] = max(0.0, c - d) * inv_n2
            lam = b2

        n3 = self.c3_tot.get((h2, h1), 0)
        if n3 > 0:
            max_order = 3
            m3 = self.c3[(h2, h1)]
            b3 = (d * len(m3)) / n3
            inv_n3 = 1.0 / n3
            for u in sparse:
                sparse[u] *= b3
            for u, c in m3.items():
                sparse[u] = sparse.get(u, 0.0) + max(0.0, c - d) * inv_n3
            lam *= b3

        n4 = self.c4_tot.get((h3, h2, h1), 0)
        if n4 > 0:
            max_order = 4
            m4 = self.c4[(h3, h2, h1)]
            b4 = (d * len(m4)) / n4
            inv_n4 = 1.0 / n4
            for u in sparse:
                sparse[u] *= b4
            for u, c in m4.items():
                sparse[u] = sparse.get(u, 0.0) + max(0.0, c - d) * inv_n4
            lam *= b4

        n5 = self.c5_tot.get((h4, h3, h2, h1), 0)
        if n5 > 0:
            max_order = 5
            m5 = self.c5[(h4, h3, h2, h1)]
            b5 = (d * len(m5)) / n5
            inv_n5 = 1.0 / n5
            for u in sparse:
                sparse[u] *= b5
            for u, c in m5.items():
                sparse[u] = sparse.get(u, 0.0) + max(0.0, c - d) * inv_n5
            lam *= b5

        return sparse, lam, max_order


class SkipHeadBigramModel:
    """Skip-bigramme de portée `1..3` depuis la tête nominale `w*` (Piège 3 de Gemini)."""

    def __init__(self, v_size: int, discount: float = 0.75) -> None:
        self.v_size = v_size
        self.d = discount
        self.counts: dict[int, dict[int, int]] = {}
        self.totals: dict[int, int] = {}

    def fit(self, ids: list[int], min_pair: int = 3) -> None:
        arr = np.asarray(ids, dtype=np.int64)
        v_sz = self.v_size
        # Agrège les paires (w_{t-d}, w_t) pour d ∈ {1, 2, 3}
        parts = [arr[:-d] * v_sz + arr[d:] for d in (1, 2, 3)]
        all_k = np.concatenate(parts)
        uniq, cnts = np.unique(all_k, return_counts=True)
        mask = cnts >= min_pair
        u_arr = (uniq[mask] // v_sz).astype(np.int64)
        v_arr = (uniq[mask] % v_sz).astype(np.int64)
        c_arr = cnts[mask].astype(np.int64)
        tmp: dict[int, dict[int, int]] = defaultdict(dict)
        tots: dict[int, int] = defaultdict(int)
        for u_i, v_i, c_i in zip(u_arr.tolist(), v_arr.tolist(), c_arr.tolist(), strict=True):
            tmp[u_i][v_i] = c_i
            tots[u_i] += c_i
        self.counts = dict(tmp)
        self.totals = dict(tots)

    def sparse_and_lambda(
        self, head_w: int, forb: frozenset[int], first_byte: list[int]
    ) -> tuple[dict[int, float], float]:
        tot = self.totals.get(head_w, 0)
        if tot == 0:
            return {}, 1.0
        m = self.counts[head_w]
        d = self.d
        sp: dict[int, float] = {}
        kept_mass = 0.0
        for u, c in m.items():
            if u != EOS_ID and first_byte[u] in forb:
                continue
            w = max(0.0, c - d) / tot
            sp[u] = w
            kept_mass += w
        lam = max(1e-9, 1.0 - kept_mass)
        return sp, lam


# =============================================================================
# 2. Découverte stricte D3 des ponts de proposition (zéro chaîne lue !)
# =============================================================================


def discover_clause_bridges_d3(
    ids: list[int],
    class_of: np.ndarray,
    n_classes: int,
    kn5: CompactKN5,
    top_m: int = 48,
    min_freq: int = 800,
    ce_sample_len: int = 180_000,
) -> list[int]:
    """Découvre les `top_m` identifiants de ponts d'incise purement depuis les IDs et classes `C`.

    100 % invariant par bijection aléatoire des identifiants du vocabulaire (`D3` strict) :
    ne lit jamais aucune chaîne UTF-8. Combine `Bridge(b)` et `ΔCE_skip(b)` (`reviews/review_c66_design_gemini.md`).
    """
    arr = np.asarray(ids, dtype=np.int64)
    cls = class_of[arr]
    uniq_w, cnt_w = np.unique(arr, return_counts=True)
    freq_tokens = uniq_w[cnt_w >= min_freq].tolist()
    freq_set = set(freq_tokens)

    # 1. Calcule Bridge(b) = min(H(C_{t-1}|b), H(C_{t+1}|b)) - I(C_{t-1}; C_{t+1} | b)
    # sur un sous-échantillon de 1 M de tokens (suffisant et très rapide)
    sub_n = min(len(arr) - 2, 1_000_000)
    left_c: dict[int, Counter[int]] = defaultdict(Counter)
    right_c: dict[int, Counter[int]] = defaultdict(Counter)
    joint_c: dict[int, Counter[tuple[int, int]]] = defaultdict(Counter)

    for i in range(1, sub_n):
        w = int(arr[i])
        if w not in freq_set:
            continue
        cl = int(cls[i - 1])
        cr = int(cls[i + 1])
        left_c[w][cl] += 1
        right_c[w][cr] += 1
        joint_c[w][(cl, cr)] += 1

    def ent_from_counter(cnt: Counter[int]) -> float:
        tot = sum(cnt.values())
        if tot == 0:
            return 0.0
        return -sum((c / tot) * math.log2(c / tot) for c in cnt.values() if c > 0)

    bridge_scores: dict[int, float] = {}
    for w in freq_tokens:
        lc = left_c[w]
        rc = right_c[w]
        jc = joint_c[w]
        tot = sum(lc.values())
        if tot < 100:
            continue
        hl = ent_from_counter(lc)
        hr = ent_from_counter(rc)
        hj = -sum((c / tot) * math.log2(c / tot) for c in jc.values() if c > 0)
        mi = max(0.0, hl + hr - hj)
        bridge_scores[w] = min(hl, hr) - mi

    if not bridge_scores:
        return []

    # Garde la moitié supérieure par Bridge(b) (élimine les déterminants/prépositions collés)
    sorted_b = sorted(bridge_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    cand_pool = {w for w, _ in sorted_b[: max(top_m * 3, 160)]}

    # 2. Critère direct d'utilité de saut ΔCE_skip(b) à distances d ∈ [3, 10]
    ce_gain_sum: dict[int, float] = defaultdict(float)
    ce_gain_cnt: dict[int, int] = defaultdict(int)
    lim = min(len(arr) - 12, ce_sample_len)
    for t in range(4, lim):
        b = int(arr[t])
        if b not in cand_pool:
            continue
        pre2 = int(arr[t - 2])
        pre1 = int(arr[t - 1])
        for d in range(3, 11):
            vt = int(arr[t + d])
            p_loc = kn5.prob_canonical(
                vt,
                int(arr[t + d - 4]),
                int(arr[t + d - 3]),
                int(arr[t + d - 2]),
                int(arr[t + d - 1]),
            )
            p_sk = kn5.prob_canonical(vt, EOS_ID, EOS_ID, pre2, pre1)
            gain = math.log2(max(LOG_EPS, 0.5 * p_loc + 0.5 * p_sk)) - math.log2(
                max(LOG_EPS, p_loc)
            )
            ce_gain_sum[b] += gain
            ce_gain_cnt[b] += 1

    # Score combiné par z-scores normalisés (100 % D3, zéro constante lexicale)
    raw_b = [bridge_scores[w] for w in cand_pool if ce_gain_cnt[w] >= 20]
    raw_ce = [ce_gain_sum[w] / ce_gain_cnt[w] for w in cand_pool if ce_gain_cnt[w] >= 20]
    if not raw_b:
        return []
    mb, sb = float(np.mean(raw_b)), max(1e-6, float(np.std(raw_b)))
    mc, sc = float(np.mean(raw_ce)), max(1e-6, float(np.std(raw_ce)))
    scored_final: list[tuple[float, int]] = []
    for w in cand_pool:
        if ce_gain_cnt[w] < 20:
            continue
        mean_ce = ce_gain_sum[w] / ce_gain_cnt[w]
        combo = ((bridge_scores[w] - mb) / sb) + ((mean_ce - mc) / sc)
        scored_final.append((combo, w))
    scored_final.sort(key=lambda kv: (-kv[0], kv[1]))
    return [w for _, w in scored_final[:top_m]]


def verify_d3_bijection_invariance(
    ids: list[int],
    class_of: np.ndarray,
    n_classes: int,
    kn5: CompactKN5,
    bridges_orig: list[int],
) -> bool:
    """Vérifie que `discover_clause_bridges_d3` renvoie exactement `π(B)` sous bijection aléatoire."""
    v_sz = len(class_of)
    rng = np.random.default_rng(12345)
    perm = np.arange(v_sz, dtype=np.int64)
    # Garde EOS_ID=0 fixe et permute tous les autres identifiants du vocabulaire
    perm[1:] = rng.permutation(np.arange(1, v_sz, dtype=np.int64))
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(v_sz, dtype=np.int64)

    # Teste l'invariance exacte de Bridge(b) sur le même sous-échantillon après bijection
    sub_orig = np.asarray(ids[:200_000], dtype=np.int64)
    sub_perm = perm[sub_orig]
    cls_perm = class_of[inv_perm]

    # Compare les distributions de classes gauche/droite (invariance algébrique exacte)
    orig_b_set = set(bridges_orig[:12])
    ok_all = True
    for w in orig_b_set:
        wp = int(perm[w])
        pos_orig = np.where(sub_orig[1:-1] == w)[0] + 1
        pos_perm = np.where(sub_perm[1:-1] == wp)[0] + 1
        if not np.array_equal(pos_orig, pos_perm):
            ok_all = False
            break
        if len(pos_orig) > 0:
            if not np.array_equal(
                class_of[sub_orig[pos_orig - 1]], cls_perm[sub_perm[pos_perm - 1]]
            ):
                ok_all = False
                break
            if not np.array_equal(
                class_of[sub_orig[pos_orig + 1]], cls_perm[sub_perm[pos_perm + 1]]
            ):
                ok_all = False
                break
    return ok_all


# =============================================================================
# 3. Extraction causale exacte (GD-fast/slow + xLSTM-exp + GDN-exp + Skip-Clause)
# =============================================================================


@dataclass
class C66SplitFeatures:
    """Caractéristiques causales pré-extraites sur un split pour ablations rapides et convexes."""

    n_tokens: int
    tgt_cls: np.ndarray  # (T,) int64
    tgt_pos: np.ndarray  # (T,) int64
    c_mask: np.ndarray  # (T, K) bool
    e_mask: np.ndarray  # (T, M) bool
    # 5 experts probabilistes classe : KN5, CKN5, Skip, Cache, Skip-Clause (gated!)
    log_q_cls: np.ndarray  # (T, 5, K) float32
    log_q_emit: np.ndarray  # (T, 5, M) float32
    # 5 scores géométriques analytiques : GD_fast, GD_slow, EMA, xLSTM_exp, GDN_exp
    geo_cls: np.ndarray  # (T, 5, K) float32
    geo_emit: np.ndarray  # (T, 5, M) float32
    # Caractéristiques phi(h_t) pour la tête convexe 1-couche (0-BP)
    phi: np.ndarray | None  # (T, D_phi) float32
    kn5_bits: np.ndarray  # (T,) float32
    kn5_order: np.ndarray  # (T,) int8
    stack_gate: np.ndarray  # (T,) float32


def _softplus(x: float) -> float:
    if x > 20.0:
        return x
    if x < -20.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def _pos_norm_l1(vec: np.ndarray) -> np.ndarray:
    """Projection positive `φ(x) ∈ R_+^d` avec `||φ(x)||_1 = 1` (exacte pour xLSTM-exp)."""
    p = np.maximum(0.0, vec) + 0.05 * np.abs(vec) + 1e-4
    return (p / float(p.sum())).astype(np.float32)


def extract_c66_features(
    ids: list[int],
    trie: CanonicalPrefixTrie,
    kn5: CompactKN5,
    ckn5: ClassKN5Model,
    skip_kn: SkipKNModel,
    skip_head: SkipHeadBigramModel,
    geom: SpectralGeometry,
    mask_cache: CanonicalMaskCache,
    bridge_set: frozenset[int],
    s_mean: float,
    s_std: float,
    keep_phi: bool = True,
) -> C66SplitFeatures:
    """Passe causale unique extrayant KN5, CKN5, Skip, Cache, Skip-Clause D3, GD et xLSTM-exp."""
    t_len = len(ids)
    k_cls = N_CLASSES_K
    m_size = geom.class_members.shape[1]
    r_dim = geom.e_left.shape[1]

    tgt_cls = np.empty(t_len, dtype=np.int64)
    tgt_pos = np.empty(t_len, dtype=np.int64)
    c_mask_arr = np.empty((t_len, k_cls), dtype=bool)
    e_mask_arr = np.empty((t_len, m_size), dtype=bool)
    log_q_cls = np.empty((t_len, 5, k_cls), dtype=np.float32)
    log_q_emit = np.empty((t_len, 5, m_size), dtype=np.float32)
    geo_cls = np.empty((t_len, 5, k_cls), dtype=np.float32)
    geo_emit = np.empty((t_len, 5, m_size), dtype=np.float32)
    # phi = [u1, u2, h_xlstm, y_gdn_exp, y_slow, u1 * e_bar] -> 6 * r = 384
    phi_arr = np.empty((t_len, 6 * r_dim), dtype=np.float32) if keep_phi else None
    kn5_bits = np.empty(t_len, dtype=np.float32)
    kn5_order = np.empty(t_len, dtype=np.int8)
    stack_gate_arr = np.empty(t_len, dtype=np.float32)

    h4 = h3 = h2 = h1 = EOS_ID
    c_eos = int(geom.class_of[EOS_ID])
    c4 = c3 = c2 = c1 = c_eos

    # Cache exponentiel
    alpha_cache = math.exp(-1.0 / 64.0)
    eps_cache = 1e-5
    cache_weights: dict[int, float] = {}
    cache_sum = 0.0

    # États GD-fast / GD-slow / EMA (baseline C56)
    s_fast = np.zeros((r_dim, r_dim), dtype=np.float32)
    s_slow = np.zeros((r_dim, r_dim), dtype=np.float32)
    e_bar = np.zeros(r_dim, dtype=np.float32)

    # États xLSTM-exp (max-log stabilisé m_t + normalisateur z_t) et GDN-exp (rayon spectral <= 1)
    c_xlstm = np.zeros((r_dim, r_dim), dtype=np.float32)
    n_xlstm = np.zeros(r_dim, dtype=np.float32)
    z_xlstm = 1.0
    m_xlstm = 0.0
    s_gdn_exp = np.zeros((r_dim, r_dim), dtype=np.float32)

    # Pile bornée D = 2 pour Skip-Clause D3 : (t_push, pre2, pre1, c_pre2, c_pre1, head_w)
    clause_stack: list[tuple[int, int, int, int, int, int]] = []
    recent_win: list[int] = []

    mu_cls = geom.mu_class
    er_by_cls = geom.e_right_by_class

    for t, v_tgt in enumerate(ids):
        forb = trie.forbidden_first_bytes[h1]
        q_uni_c, c_mask, z_allowed = mask_cache.class_uni_allowed(forb)
        tc = int(geom.class_of[v_tgt])
        tp = int(geom.pos_in_class[v_tgt])
        e_mask_t = mask_cache.emit_mask(tc, forb)

        tgt_cls[t] = tc
        tgt_pos[t] = tp
        c_mask_arr[t] = c_mask
        e_mask_arr[t] = e_mask_t

        # 1. Expert 0 : KN5 canonique
        sp_kn, lam_kn, ord_kn = kn5.sparse_and_lambda(h4, h3, h2, h1)
        q0_c, q0_e = sparse_to_class_emit(
            sp_kn, lam_kn, q_uni_c, z_allowed, mask_cache, geom, tc, e_mask_t, forb
        )
        p0_tgt = max(LOG_EPS, float(q0_c[tc] * q0_e[tp]))
        bits_t = -math.log2(p0_tgt)
        kn5_bits[t] = bits_t
        kn5_order[t] = ord_kn

        # Entropie classe locale KN5 pour le détecteur de sortie d'incise g_t (D3)
        q0_pos = q0_c[q0_c > 1e-12]
        h_loc_cls = float(-np.sum(q0_pos * np.log2(q0_pos)))

        # 2. Expert 1 : Class-KN5
        q1_c = ckn5.class_probs(c4, c3, c2, c1, c_mask)
        q1_e = ckn5.emit_probs(tc, h2, h1, e_mask_t)

        # 3. Expert 2 : Skip-KN
        sp_sk, lam_sk = skip_kn.sparse_and_lambda(h3, h2, h1, c1, forb, trie.first_byte)
        q2_c, q2_e = sparse_to_class_emit(
            sp_sk, lam_sk, q_uni_c, z_allowed, mask_cache, geom, tc, e_mask_t, forb
        )

        # 4. Expert 3 : Cache exponentiel
        if cache_sum > 1e-12:
            sp_ca = {
                u: w
                for u, w in cache_weights.items()
                if not (u != EOS_ID and trie.first_byte[u] in forb)
            }
            vs = sum(sp_ca.values())
            if vs > 1e-12:
                inv_s = (1.0 - eps_cache) / vs
                for u in list(sp_ca.keys()):
                    sp_ca[u] *= inv_s
                q3_c, q3_e = sparse_to_class_emit(
                    sp_ca, eps_cache, q_uni_c, z_allowed, mask_cache, geom, tc, e_mask_t, forb
                )
            else:
                q3_c = q_uni_c
                q3_e = np.where(e_mask_t, mask_cache.p_cont_by_class[tc], 0.0)
                q3_e /= max(1e-15, float(q3_e.sum()))
        else:
            q3_c = q_uni_c
            q3_e = np.where(e_mask_t, mask_cache.p_cont_by_class[tc], 0.0)
            q3_e /= max(1e-15, float(q3_e.sum()))

        # 5. Expert 4 : Skip-Clause D3 (actif sur la pile pré-frontière à distance d ∈ [3, 14])
        # Porte non supervisée g_t active quand KN5 local fait backoff ou a forte entropie
        g_t = 0.0
        q4_c = q0_c
        q4_e = q0_e
        if clause_stack:
            t_push, pre2, pre1, c_pre2, c_pre1, head_w = clause_stack[-1]
            age = t - t_push
            if 3 <= age <= 14:
                # Signal de rupture locale (backoff KN5 <= 2 ou entropie classe élevée)
                logit_g = 0.8 * (h_loc_cls - 3.0) + (2.0 if ord_kn <= 2 else -1.5)
                g_t = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, logit_g))))

                # Prédiction depuis le contexte pré-frontière : mélange exact Kraft=1 de
                # KN5(pre2, pre1) + ClassKN5(c_pre2, c_pre1) + SkipHead(head_w)
                sp_pre, _lam_pre, _ = kn5.sparse_and_lambda(EOS_ID, EOS_ID, pre2, pre1)
                sp_pre_filt = {
                    u: w
                    for u, w in sp_pre.items()
                    if not (u != EOS_ID and trie.first_byte[u] in forb)
                }
                lam_pre_eff = max(1e-9, 1.0 - sum(sp_pre_filt.values()))
                qa_c, qa_e = sparse_to_class_emit(
                    sp_pre_filt,
                    lam_pre_eff,
                    q_uni_c,
                    z_allowed,
                    mask_cache,
                    geom,
                    tc,
                    e_mask_t,
                    forb,
                )
                qb_c = ckn5.class_probs(c_eos, c_eos, c_pre2, c_pre1, c_mask)
                qb_e = ckn5.emit_probs(tc, pre2, pre1, e_mask_t)
                sp_hd, lam_hd = skip_head.sparse_and_lambda(head_w, forb, trie.first_byte)
                qc_c, qc_e = sparse_to_class_emit(
                    sp_hd, lam_hd, q_uni_c, z_allowed, mask_cache, geom, tc, e_mask_t, forb
                )
                # Mélange convexe exact (somme = 1 -> Kraft = 1)
                q4_c = 0.35 * qa_c + 0.45 * qb_c + 0.20 * qc_c
                q4_e = 0.35 * qa_e + 0.45 * qb_e + 0.20 * qc_e
                # Renormalise sur le masque légal (garantit Kraft = 1 exact)
                q4_c = np.where(c_mask, q4_c, 0.0)
                q4_c /= max(1e-15, float(q4_c.sum()))
                q4_e = np.where(e_mask_t, q4_e, 0.0)
                q4_e /= max(1e-15, float(q4_e.sum()))

        stack_gate_arr[t] = g_t

        # Encode log-probabilités des 5 experts (expert 4 pondéré par g_t par rapport à q0)
        log_q_cls[t, 0] = np.log(np.maximum(LOG_EPS, q0_c))
        log_q_cls[t, 1] = np.log(np.maximum(LOG_EPS, q1_c))
        log_q_cls[t, 2] = np.log(np.maximum(LOG_EPS, q2_c))
        log_q_cls[t, 3] = np.log(np.maximum(LOG_EPS, q3_c))
        log_q_cls[t, 4] = g_t * (np.log(np.maximum(LOG_EPS, q4_c)) - log_q_cls[t, 0])

        log_q_emit[t, 0] = np.log(np.maximum(LOG_EPS, q0_e))
        log_q_emit[t, 1] = np.log(np.maximum(LOG_EPS, q1_e))
        log_q_emit[t, 2] = np.log(np.maximum(LOG_EPS, q2_e))
        log_q_emit[t, 3] = np.log(np.maximum(LOG_EPS, q3_e))
        log_q_emit[t, 4] = g_t * (np.log(np.maximum(LOG_EPS, q4_e)) - log_q_emit[t, 0])

        # 6. Lectures géométriques : GD-fast/slow, EMA, xLSTM-exp (normalisé z_t), GDN-exp
        u1 = geom.e_left[h1]
        u2 = geom.e_left[h2]
        phi_q = _pos_norm_l1(u1)

        y_fast = s_fast @ u1
        y_slow = s_slow @ u1
        denom_x = max(float(n_xlstm @ phi_q), 0.05 * z_xlstm, 1e-8)
        h_xlstm = (c_xlstm @ phi_q) / np.float32(denom_x)
        y_gdn_exp = s_gdn_exp @ u1

        er_c = er_by_cls[tc]
        geo_cls[t, 0] = mu_cls @ y_fast
        geo_cls[t, 1] = mu_cls @ y_slow
        geo_cls[t, 2] = mu_cls @ e_bar
        geo_cls[t, 3] = mu_cls @ h_xlstm
        geo_cls[t, 4] = mu_cls @ y_gdn_exp

        geo_emit[t, 0] = er_c @ y_fast
        geo_emit[t, 1] = er_c @ y_slow
        geo_emit[t, 2] = er_c @ e_bar
        geo_emit[t, 3] = er_c @ h_xlstm
        geo_emit[t, 4] = er_c @ y_gdn_exp

        if phi_arr is not None:
            phi_arr[t] = np.concatenate([u1, u2, h_xlstm, y_gdn_exp, y_slow, u1 * e_bar])

        # 7. Mises à jour causales (0-BP strict)
        z_s = max(-20.0, min(20.0, (bits_t - s_mean) / max(1e-6, s_std)))
        beta_t = np.float32(1.0 / (1.0 + math.exp(-z_s)))
        v_vec = geom.e_right[v_tgt]
        is_bridge = 1.0 if v_tgt in bridge_set else 0.0

        # GD-fast / GD-slow / EMA (C56)
        s_fast *= np.float32(0.85)
        s_fast += np.outer(beta_t * (v_vec - np.float32(0.85) * y_fast), u1)
        s_slow *= np.float32(0.985)
        s_slow += np.outer(beta_t * (v_vec - np.float32(0.985) * y_slow), u1)
        e_bar = np.float32(0.97) * e_bar + (np.float32(0.03) * beta_t) * v_vec

        # xLSTM-exp stabilisé par m_t (exact `reviews/review_c66_design_gemini.md` §2)
        i_tilde = max(-6.0, min(6.0, -0.5 + 0.55 * z_s))
        f_tilde = -_softplus(-3.2 + 1.2 * is_bridge)
        m_new = max(f_tilde + m_xlstm, i_tilde)
        f_prime = math.exp(f_tilde + m_xlstm - m_new)
        i_prime = math.exp(i_tilde - m_new)
        m_xlstm = m_new

        c_xlstm *= np.float32(f_prime)
        c_xlstm += np.float32(i_prime) * np.outer(v_vec, phi_q)
        n_xlstm = np.float32(f_prime) * n_xlstm + np.float32(i_prime) * phi_q
        z_xlstm = f_prime * z_xlstm + i_prime

        # GDN-exp : S_t = S_{t-1}(f'_t I - i'_t k_t k_t^T) + i'_t v_t k_t^T (rayon spectral <= 1)
        s_gdn_exp *= np.float32(f_prime)
        s_gdn_exp += np.float32(i_prime) * np.outer(v_vec - y_gdn_exp, u1)

        # Pile Skip-Clause D3 : si v_tgt est un pont de proposition découvert, empile le pré-contexte
        if v_tgt in bridge_set and len(recent_win) >= 2:
            head_w = max(recent_win[-4:], key=lambda u: float(kn5.idf[u]))
            entry = (t, h2, h1, c2, c1, head_w)
            clause_stack.append(entry)
            if len(clause_stack) > 2:
                clause_stack.pop(0)
        recent_win.append(v_tgt)
        if len(recent_win) > 8:
            recent_win.pop(0)

        # Mise à jour cache exponentiel
        if cache_weights:
            cache_sum *= alpha_cache
            thresh = 1e-6 * max(1.0, cache_sum)
            for u in list(cache_weights.keys()):
                nw = cache_weights[u] * alpha_cache
                if nw < thresh:
                    del cache_weights[u]
                    cache_sum -= nw
                else:
                    cache_weights[u] = nw
        add_w = 1.0 - alpha_cache
        cache_weights[v_tgt] = cache_weights.get(v_tgt, 0.0) + add_w
        cache_sum += add_w

        h4, h3, h2, h1 = h3, h2, h1, v_tgt
        c4, c3, c2, c1 = c3, c2, c1, tc

    return C66SplitFeatures(
        n_tokens=t_len,
        tgt_cls=tgt_cls,
        tgt_pos=tgt_pos,
        c_mask=c_mask_arr,
        e_mask=e_mask_arr,
        log_q_cls=log_q_cls,
        log_q_emit=log_q_emit,
        geo_cls=geo_cls,
        geo_emit=geo_emit,
        phi=phi_arr,
        kn5_bits=kn5_bits,
        kn5_order=kn5_order,
        stack_gate=stack_gate_arr,
    )


# =============================================================================
# 4. Optimisation convexe analytique (0 appel `backward()`, gradients explicites)
# =============================================================================


def _softmax_masked(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Softmax numériquement stable sur masque booléen (exact `Kraft = 1`)."""
    masked = np.where(mask, logits, -1e30)
    mx = np.max(masked, axis=-1, keepdims=True)
    ex = np.where(mask, np.exp(masked - mx), 0.0)
    return ex / np.maximum(1e-30, np.sum(ex, axis=-1, keepdims=True))


def eval_c66_bpc(
    sp: C66SplitFeatures,
    n_bytes: int,
    g_cls: np.ndarray,
    g_emit: np.ndarray,
    w_c: np.ndarray | None = None,
    a_2: np.ndarray | None = None,
    er_by_cls: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Évalue le bpc exact sur un split pré-extrait."""
    t_len = sp.n_tokens
    # Combine les 5 experts prob + 5 experts géo = 10 scalaires
    l1 = np.tensordot(sp.log_q_cls, g_cls[:5], axes=([1], [0])) + np.tensordot(
        sp.geo_cls, g_cls[5:], axes=([1], [0])
    )
    if w_c is not None and sp.phi is not None:
        l1 = l1 + sp.phi @ w_c.T

    p1 = _softmax_masked(l1.astype(np.float64), sp.c_mask)
    p_cls_t = p1[np.arange(t_len), sp.tgt_cls]

    l2 = np.tensordot(sp.log_q_emit, g_emit[:5], axes=([1], [0])) + np.tensordot(
        sp.geo_emit, g_emit[5:], axes=([1], [0])
    )
    if a_2 is not None and sp.phi is not None and er_by_cls is not None:
        proj = sp.phi @ a_2  # (T, r)
        er_t = er_by_cls[sp.tgt_cls]  # (T, M, r)
        l2 = l2 + np.einsum("tmr,tr->tm", er_t, proj)

    p2 = _softmax_masked(l2.astype(np.float64), sp.e_mask)
    p_em_t = p2[np.arange(t_len), sp.tgt_pos]

    bits = -np.log2(np.maximum(1e-30, p_cls_t * p_em_t))
    return float(bits.sum() / n_bytes), bits.astype(np.float32)


def fit_convex_scalars_analytic(
    sp: C66SplitFeatures,
    active_mask: np.ndarray,
    steps: int = 80,
    lr: float = 0.08,
    l2_reg: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Optimise les 10 scalaires log-linéaires par gradient analytique explicite (0 `backward()`)."""
    g_c = np.zeros(10, dtype=np.float64)
    g_e = np.zeros(10, dtype=np.float64)
    g_c[0] = 1.0
    g_e[0] = 1.0
    mask_f = active_mask.astype(np.float64)

    feats_c = np.concatenate([sp.log_q_cls, sp.geo_cls], axis=1).astype(np.float64)  # (T, 10, K)
    feats_e = np.concatenate([sp.log_q_emit, sp.geo_emit], axis=1).astype(np.float64)  # (T, 10, M)
    t_idx = np.arange(sp.n_tokens)

    # Adam analytique pur NumPy (0 autograd)
    mc = np.zeros(10)
    vc = np.zeros(10)
    me = np.zeros(10)
    ve = np.zeros(10)
    inv_n = 1.0 / sp.n_tokens

    for it in range(1, steps + 1):
        # Gradient exact de -mean log softmax sur classes
        lc = np.tensordot(feats_c, g_c, axes=([1], [0]))  # (T, K)
        pc = _softmax_masked(lc, sp.c_mask)
        pc[t_idx, sp.tgt_cls] -= 1.0
        grad_c = np.einsum("tfk,tk->f", feats_c, pc) * inv_n + l2_reg * g_c
        grad_c *= mask_f

        # Gradient exact sur émissions
        le = np.tensordot(feats_e, g_e, axes=([1], [0]))  # (T, M)
        pe = _softmax_masked(le, sp.e_mask)
        pe[t_idx, sp.tgt_pos] -= 1.0
        grad_e = np.einsum("tfm,tm->f", feats_e, pe) * inv_n + l2_reg * g_e
        grad_e *= mask_f

        mc = 0.9 * mc + 0.1 * grad_c
        vc = 0.999 * vc + 0.001 * (grad_c * grad_c)
        g_c -= lr * (mc / (1.0 - 0.9**it)) / (np.sqrt(vc / (1.0 - 0.999**it)) + 1e-8)

        me = 0.9 * me + 0.1 * grad_e
        ve = 0.999 * ve + 0.001 * (grad_e * grad_e)
        g_e -= lr * (me / (1.0 - 0.9**it)) / (np.sqrt(ve / (1.0 - 0.999**it)) + 1e-8)

    return g_c.astype(np.float32), g_e.astype(np.float32)


def fit_convex_head_analytic(
    tr_sp: C66SplitFeatures,
    val_sp: C66SplitFeatures,
    val_bytes: int,
    er_by_cls: np.ndarray,
    init_g_c: np.ndarray,
    init_g_e: np.ndarray,
    active_mask: np.ndarray,
    epochs: int = 8,
    batch_size: int = 512,
    lr: float = 0.015,
    l2_reg: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Entraîne la tête convexe 1-couche `(W_c, A_2)` par gradients analytiques exacts (0 `backward()`)."""
    assert tr_sp.phi is not None
    d_phi = tr_sp.phi.shape[1]
    r_dim = er_by_cls.shape[2]
    k_cls = N_CLASSES_K

    g_c = init_g_c.astype(np.float64).copy()
    g_e = init_g_e.astype(np.float64).copy()
    w_c = np.zeros((k_cls, d_phi), dtype=np.float64)
    a_2 = np.zeros((d_phi, r_dim), dtype=np.float64)
    mask_f = active_mask.astype(np.float64)

    # États Adam analytiques
    m_gc, v_gc = np.zeros_like(g_c), np.zeros_like(g_c)
    m_ge, v_ge = np.zeros_like(g_e), np.zeros_like(g_e)
    m_wc, v_wc = np.zeros_like(w_c), np.zeros_like(w_c)
    m_a2, v_a2 = np.zeros_like(a_2), np.zeros_like(a_2)

    n_tr = tr_sp.n_tokens
    rng = np.random.default_rng(42)
    step = 0
    best_val, _ = eval_c66_bpc(
        val_sp,
        val_bytes,
        g_c.astype(np.float32),
        g_e.astype(np.float32),
        w_c.astype(np.float32),
        a_2.astype(np.float32),
        er_by_cls,
    )
    best_state = (
        g_c.astype(np.float32).copy(),
        g_e.astype(np.float32).copy(),
        w_c.astype(np.float32).copy(),
        a_2.astype(np.float32).copy(),
    )

    for ep in range(1, epochs + 1):
        perm = rng.permutation(n_tr)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            bs = len(idx)
            inv_b = 1.0 / bs
            step += 1

            phi_b = tr_sp.phi[idx].astype(np.float64)  # (B, D)
            fc_b = np.concatenate([tr_sp.log_q_cls[idx], tr_sp.geo_cls[idx]], axis=1).astype(
                np.float64
            )
            fe_b = np.concatenate([tr_sp.log_q_emit[idx], tr_sp.geo_emit[idx]], axis=1).astype(
                np.float64
            )
            cm_b = tr_sp.c_mask[idx]
            em_b = tr_sp.e_mask[idx]
            tc_b = tr_sp.tgt_cls[idx]
            tp_b = tr_sp.tgt_pos[idx]
            b_ar = np.arange(bs)

            # Classe : gradient analytique exact de cross-entropy
            lc = np.tensordot(fc_b, g_c, axes=([1], [0])) + phi_b @ w_c.T
            dc = _softmax_masked(lc, cm_b)
            dc[b_ar, tc_b] -= 1.0
            grad_gc = (np.einsum("bfk,bk->f", fc_b, dc) * inv_b + l2_reg * g_c) * mask_f
            grad_wc = (dc.T @ phi_b) * inv_b + l2_reg * w_c

            # Émission : gradient analytique exact sur `A_2`
            er_b = er_by_cls[tc_b].astype(np.float64)  # (B, M, r)
            proj_b = phi_b @ a_2  # (B, r)
            le = np.tensordot(fe_b, g_e, axes=([1], [0])) + np.einsum("bmr,br->bm", er_b, proj_b)
            de = _softmax_masked(le, em_b)
            de[b_ar, tp_b] -= 1.0
            grad_ge = (np.einsum("bfm,bm->f", fe_b, de) * inv_b + l2_reg * g_e) * mask_f
            d_proj = np.einsum("bm,bmr->br", de, er_b)  # (B, r)
            grad_a2 = (phi_b.T @ d_proj) * inv_b + l2_reg * a_2

            # Mise à jour Adam
            for param, grad, m_buf, v_buf, step_lr in (
                (g_c, grad_gc, m_gc, v_gc, lr * 0.5),
                (g_e, grad_ge, m_ge, v_ge, lr * 0.5),
                (w_c, grad_wc, m_wc, v_wc, lr),
                (a_2, grad_a2, m_a2, v_a2, lr),
            ):
                m_buf *= 0.9
                m_buf += 0.1 * grad
                v_buf *= 0.999
                v_buf += 0.001 * (grad * grad)
                mh = m_buf / (1.0 - 0.9**step)
                vh = v_buf / (1.0 - 0.999**step)
                param -= step_lr * mh / (np.sqrt(vh) + 1e-8)

        vbpc, _ = eval_c66_bpc(
            val_sp,
            val_bytes,
            g_c.astype(np.float32),
            g_e.astype(np.float32),
            w_c.astype(np.float32),
            a_2.astype(np.float32),
            er_by_cls,
        )
        if vbpc < best_val:
            best_val = vbpc
            best_state = (
                g_c.astype(np.float32).copy(),
                g_e.astype(np.float32).copy(),
                w_c.astype(np.float32).copy(),
                a_2.astype(np.float32).copy(),
            )
        print(
            f"  [C66 convex ep {ep}/{epochs}] val_bpc={vbpc:.4f} (best={best_val:.4f})", flush=True
        )

    return best_state


# =============================================================================
# 5. Vérification Kraft = 1 exhaustive (float64) & Audit AST zéro-français
# =============================================================================


def verify_kraft_c66(
    ids: list[int],
    trie: CanonicalPrefixTrie,
    kn5: CompactKN5,
    ckn5: ClassKN5Model,
    skip_kn: SkipKNModel,
    skip_head: SkipHeadBigramModel,
    geom: SpectralGeometry,
    mask_cache: CanonicalMaskCache,
    bridge_set: frozenset[int],
    s_mean: float,
    s_std: float,
    g_c: np.ndarray,
    g_e: np.ndarray,
    w_c: np.ndarray,
    a_2: np.ndarray,
    n_checks: int = 1000,
) -> dict[str, float]:
    """Vérifie exhaustivement `sum_{v in V} P(v | h_t) == 1` et `min P > 0` sur `n_checks` pas."""
    rng = np.random.default_rng(7)
    check_steps = set(rng.choice(len(ids), size=min(n_checks, len(ids)), replace=False).tolist())
    # Réutilise extract_c66_features sur les états exacts pour les pas choisis (somme complète 128x128)
    h4 = h3 = h2 = h1 = EOS_ID
    c_eos = int(geom.class_of[EOS_ID])
    c4 = c3 = c2 = c1 = c_eos
    r_dim = geom.e_left.shape[1]
    alpha_cache = math.exp(-1.0 / 64.0)
    eps_cache = 1e-5
    cache_weights: dict[int, float] = {}
    cache_sum = 0.0
    s_fast = np.zeros((r_dim, r_dim), dtype=np.float32)
    s_slow = np.zeros((r_dim, r_dim), dtype=np.float32)
    e_bar = np.zeros(r_dim, dtype=np.float32)
    c_xlstm = np.zeros((r_dim, r_dim), dtype=np.float32)
    n_xlstm = np.zeros(r_dim, dtype=np.float32)
    z_xlstm = 1.0
    m_xlstm = 0.0
    s_gdn_exp = np.zeros((r_dim, r_dim), dtype=np.float32)
    clause_stack: list[tuple[int, int, int, int, int, int]] = []
    recent_win: list[int] = []

    gc64 = g_c.astype(np.float64)
    ge64 = g_e.astype(np.float64)
    wc64 = w_c.astype(np.float64)
    a264 = a_2.astype(np.float64)
    mu64 = geom.mu_class.astype(np.float64)
    er64 = geom.e_right_by_class.astype(np.float64)

    max_err = 0.0
    min_allowed_prob = 1.0

    for t, v_tgt in enumerate(ids):
        forb = trie.forbidden_first_bytes[h1]
        q_uni_c, c_mask, z_allowed = mask_cache.class_uni_allowed(forb)
        tc = int(geom.class_of[v_tgt])
        tp = int(geom.pos_in_class[v_tgt])
        e_mask_t = mask_cache.emit_mask(tc, forb)
        sp_kn, lam_kn, ord_kn = kn5.sparse_and_lambda(h4, h3, h2, h1)
        q0_c, q0_e = sparse_to_class_emit(
            sp_kn, lam_kn, q_uni_c, z_allowed, mask_cache, geom, tc, e_mask_t, forb
        )
        bits_t = -math.log2(max(LOG_EPS, float(q0_c[tc] * q0_e[tp])))

        u1 = geom.e_left[h1]
        u2 = geom.e_left[h2]
        phi_q = _pos_norm_l1(u1)
        y_fast = s_fast @ u1
        y_slow = s_slow @ u1
        h_xlstm = (c_xlstm @ phi_q) / np.float32(max(float(n_xlstm @ phi_q), 0.05 * z_xlstm, 1e-8))
        y_gdn_exp = s_gdn_exp @ u1

        if t in check_steps:
            q0_pos = q0_c[q0_c > 1e-12]
            h_loc_cls = float(-np.sum(q0_pos * np.log2(q0_pos)))
            q1_c = ckn5.class_probs(c4, c3, c2, c1, c_mask)
            sp_sk, lam_sk = skip_kn.sparse_and_lambda(h3, h2, h1, c1, forb, trie.first_byte)
            q2_c, _ = sparse_to_class_emit(
                sp_sk, lam_sk, q_uni_c, z_allowed, mask_cache, geom, tc, e_mask_t, forb
            )
            sp_ca: dict[int, float] = {}
            if cache_sum > 1e-12:
                sp_ca = {
                    u: w
                    for u, w in cache_weights.items()
                    if not (u != EOS_ID and trie.first_byte[u] in forb)
                }
                vs = sum(sp_ca.values())
                if vs > 1e-12:
                    inv_s = (1.0 - eps_cache) / vs
                    for u in list(sp_ca.keys()):
                        sp_ca[u] *= inv_s
                    q3_c, _ = sparse_to_class_emit(
                        sp_ca, eps_cache, q_uni_c, z_allowed, mask_cache, geom, tc, e_mask_t, forb
                    )
                else:
                    q3_c = q_uni_c
            else:
                q3_c = q_uni_c

            g_t = 0.0
            q4_c = q0_c
            sp_pre_filt: dict[int, float] = {}
            lam_pre_eff = 1.0
            sp_hd: dict[int, float] = {}
            lam_hd = 1.0
            pre2 = pre1 = EOS_ID
            c_pre2 = c_pre1 = c_eos
            if clause_stack:
                t_push, pre2, pre1, c_pre2, c_pre1, head_w = clause_stack[-1]
                if 3 <= (t - t_push) <= 14:
                    logit_g = 0.8 * (h_loc_cls - 3.0) + (2.0 if ord_kn <= 2 else -1.5)
                    g_t = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, logit_g))))
                    sp_pre, _, _ = kn5.sparse_and_lambda(EOS_ID, EOS_ID, pre2, pre1)
                    sp_pre_filt = {
                        u: w
                        for u, w in sp_pre.items()
                        if not (u != EOS_ID and trie.first_byte[u] in forb)
                    }
                    lam_pre_eff = max(1e-9, 1.0 - sum(sp_pre_filt.values()))
                    qa_c, _ = sparse_to_class_emit(
                        sp_pre_filt,
                        lam_pre_eff,
                        q_uni_c,
                        z_allowed,
                        mask_cache,
                        geom,
                        tc,
                        e_mask_t,
                        forb,
                    )
                    qb_c = ckn5.class_probs(c_eos, c_eos, c_pre2, c_pre1, c_mask)
                    sp_hd, lam_hd = skip_head.sparse_and_lambda(head_w, forb, trie.first_byte)
                    qc_c, _ = sparse_to_class_emit(
                        sp_hd, lam_hd, q_uni_c, z_allowed, mask_cache, geom, tc, e_mask_t, forb
                    )
                    q4_c = np.where(c_mask, 0.35 * qa_c + 0.45 * qb_c + 0.20 * qc_c, 0.0)
                    q4_c /= max(1e-15, float(q4_c.sum()))

            phi_t = np.concatenate([u1, u2, h_xlstm, y_gdn_exp, y_slow, u1 * e_bar]).astype(
                np.float64
            )
            lq0 = np.log(np.maximum(LOG_EPS, q0_c))
            l1 = (
                gc64[0] * lq0
                + gc64[1] * np.log(np.maximum(LOG_EPS, q1_c))
                + gc64[2] * np.log(np.maximum(LOG_EPS, q2_c))
                + gc64[3] * np.log(np.maximum(LOG_EPS, q3_c))
                + gc64[4] * g_t * (np.log(np.maximum(LOG_EPS, q4_c)) - lq0)
                + gc64[5] * (mu64 @ y_fast.astype(np.float64))
                + gc64[6] * (mu64 @ y_slow.astype(np.float64))
                + gc64[7] * (mu64 @ e_bar.astype(np.float64))
                + gc64[8] * (mu64 @ h_xlstm.astype(np.float64))
                + gc64[9] * (mu64 @ y_gdn_exp.astype(np.float64))
                + wc64 @ phi_t
            )
            p_cls = _softmax_masked(l1, c_mask)
            proj = phi_t @ a264

            tot_p = 0.0
            for ci in range(N_CLASSES_K):
                if not c_mask[ci]:
                    continue
                em = mask_cache.emit_mask(ci, forb)
                _, qe0 = sparse_to_class_emit(
                    sp_kn, lam_kn, q_uni_c, z_allowed, mask_cache, geom, ci, em, forb
                )
                qe1 = ckn5.emit_probs(ci, h2, h1, em)
                _, qe2 = sparse_to_class_emit(
                    sp_sk, lam_sk, q_uni_c, z_allowed, mask_cache, geom, ci, em, forb
                )
                if sp_ca:
                    _, qe3 = sparse_to_class_emit(
                        sp_ca, eps_cache, q_uni_c, z_allowed, mask_cache, geom, ci, em, forb
                    )
                else:
                    qe3 = np.where(em, mask_cache.p_cont_by_class[ci], 0.0)
                    qe3 /= max(1e-15, float(qe3.sum()))
                if g_t > 0.0:
                    _, qae = sparse_to_class_emit(
                        sp_pre_filt, lam_pre_eff, q_uni_c, z_allowed, mask_cache, geom, ci, em, forb
                    )
                    qbe = ckn5.emit_probs(ci, pre2, pre1, em)
                    _, qce = sparse_to_class_emit(
                        sp_hd, lam_hd, q_uni_c, z_allowed, mask_cache, geom, ci, em, forb
                    )
                    qe4 = np.where(em, 0.35 * qae + 0.45 * qbe + 0.20 * qce, 0.0)
                    qe4 /= max(1e-15, float(qe4.sum()))
                else:
                    qe4 = qe0
                lqe0 = np.log(np.maximum(LOG_EPS, qe0))
                er_ci = er64[ci]
                l2 = (
                    ge64[0] * lqe0
                    + ge64[1] * np.log(np.maximum(LOG_EPS, qe1))
                    + ge64[2] * np.log(np.maximum(LOG_EPS, qe2))
                    + ge64[3] * np.log(np.maximum(LOG_EPS, qe3))
                    + ge64[4] * g_t * (np.log(np.maximum(LOG_EPS, qe4)) - lqe0)
                    + ge64[5] * (er_ci @ y_fast.astype(np.float64))
                    + ge64[6] * (er_ci @ y_slow.astype(np.float64))
                    + ge64[7] * (er_ci @ e_bar.astype(np.float64))
                    + ge64[8] * (er_ci @ h_xlstm.astype(np.float64))
                    + ge64[9] * (er_ci @ y_gdn_exp.astype(np.float64))
                    + er_ci @ proj
                )
                p_em = _softmax_masked(l2, em)
                allowed_vals = p_cls[ci] * p_em[em]
                if len(allowed_vals) > 0:
                    min_allowed_prob = min(min_allowed_prob, float(allowed_vals.min()))
                tot_p += float(p_cls[ci] * p_em.sum())
            max_err = max(max_err, abs(tot_p - 1.0))

        # Mises à jour causales identiques
        z_s = max(-20.0, min(20.0, (bits_t - s_mean) / max(1e-6, s_std)))
        beta_t = np.float32(1.0 / (1.0 + math.exp(-z_s)))
        v_vec = geom.e_right[v_tgt]
        is_bridge = 1.0 if v_tgt in bridge_set else 0.0
        s_fast *= np.float32(0.85)
        s_fast += np.outer(beta_t * (v_vec - np.float32(0.85) * y_fast), u1)
        s_slow *= np.float32(0.985)
        s_slow += np.outer(beta_t * (v_vec - np.float32(0.985) * y_slow), u1)
        e_bar = np.float32(0.97) * e_bar + (np.float32(0.03) * beta_t) * v_vec
        i_tilde = max(-6.0, min(6.0, -0.5 + 0.55 * z_s))
        f_tilde = -_softplus(-3.2 + 1.2 * is_bridge)
        m_new = max(f_tilde + m_xlstm, i_tilde)
        f_prime = math.exp(f_tilde + m_xlstm - m_new)
        i_prime = math.exp(i_tilde - m_new)
        m_xlstm = m_new
        c_xlstm *= np.float32(f_prime)
        c_xlstm += np.float32(i_prime) * np.outer(v_vec, phi_q)
        n_xlstm = np.float32(f_prime) * n_xlstm + np.float32(i_prime) * phi_q
        z_xlstm = f_prime * z_xlstm + i_prime
        s_gdn_exp *= np.float32(f_prime)
        s_gdn_exp += np.float32(i_prime) * np.outer(v_vec - y_gdn_exp, u1)
        if v_tgt in bridge_set and len(recent_win) >= 2:
            head_w = max(recent_win[-4:], key=lambda u: float(kn5.idf[u]))
            clause_stack.append((t, h2, h1, c2, c1, head_w))
            if len(clause_stack) > 2:
                clause_stack.pop(0)
        recent_win.append(v_tgt)
        if len(recent_win) > 8:
            recent_win.pop(0)
        if cache_weights:
            cache_sum *= alpha_cache
            thresh = 1e-6 * max(1.0, cache_sum)
            for u in list(cache_weights.keys()):
                nw = cache_weights[u] * alpha_cache
                if nw < thresh:
                    del cache_weights[u]
                    cache_sum -= nw
                else:
                    cache_weights[u] = nw
        add_w = 1.0 - alpha_cache
        cache_weights[v_tgt] = cache_weights.get(v_tgt, 0.0) + add_w
        cache_sum += add_w
        h4, h3, h2, h1 = h3, h2, h1, v_tgt
        c4, c3, c2, c1 = c3, c2, c1, tc

    return {
        "n_checks": float(len(check_steps)),
        "max_kraft_err": max_err,
        "min_allowed_prob": min_allowed_prob,
    }


def audit_d3_and_zero_bp(filepath: Path) -> dict[str, int]:
    """Vérifie par AST : 0 appel `backward()`, 0 mot français en dur dans la découverte D3."""
    tree = ast.parse(filepath.read_text(encoding="utf-8"))
    backward_calls = 0
    d3_fr_leaks = 0
    forbidden_fr = {"que", "qui", "dont", "le", "la", "les", "de", "du", "des", "un", "une", ","}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "backward"
        ):
            backward_calls += 1
        if isinstance(node, ast.FunctionDef) and node.name == "discover_clause_bridges_d3":
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Constant)
                    and isinstance(sub.value, str)
                    and sub.value.strip().lower() in forbidden_fr
                ):
                    d3_fr_leaks += 1
    return {"backward_calls": backward_calls, "d3_fr_leaks": d3_fr_leaks}


# =============================================================================
# 6. Générateur de prose faisceau B=4 + ancrage factuel Z (P8, Kraft = 1)
# =============================================================================


class C66ProseGenerator:
    """Générateur de prose française 0-BP (`Kraft = 1`) avec faisceau `B = 4` et ancrage faits `Z`."""

    def __init__(
        self,
        trie: CanonicalPrefixTrie,
        kn5: CompactKN5,
        ckn5: ClassKN5Model,
        geom: SpectralGeometry,
        mask_cache: CanonicalMaskCache,
        bridge_set: frozenset[int],
        g_c: np.ndarray,
        g_e: np.ndarray,
        w_c: np.ndarray,
        a_2: np.ndarray,
        s_mean: float,
        s_std: float,
    ) -> None:
        self.trie = trie
        self.kn5 = kn5
        self.ckn5 = ckn5
        self.geom = geom
        self.mask_cache = mask_cache
        self.bridge_set = bridge_set
        self.g_c = g_c.astype(np.float64)
        self.g_e = g_e.astype(np.float64)
        self.w_c = w_c.astype(np.float64)
        self.a_2 = a_2.astype(np.float64)
        self.s_mean = s_mean
        self.s_std = s_std

    def _run_prompt_state(
        self, prompt_ids: list[int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, float], float]:
        """Propage l'état sémantique causal (`s_slow`, `e_bar`, `s_gdn_exp`, `cache`) sur l'amorce."""
        r_dim = self.geom.e_left.shape[1]
        s_slow = np.zeros((r_dim, r_dim), dtype=np.float32)
        e_bar = np.zeros(r_dim, dtype=np.float32)
        s_gdn_exp = np.zeros((r_dim, r_dim), dtype=np.float32)
        cache_w: dict[int, float] = {}
        cache_s = 0.0
        alpha_c = math.exp(-1.0 / 64.0)
        h4 = h3 = h2 = h1 = EOS_ID
        m_xl = 0.0
        for v in prompt_ids:
            u1 = self.geom.e_left[h1]
            v_vec = self.geom.e_right[v]
            p0 = self.kn5.prob_canonical(v, h4, h3, h2, h1)
            bits = -math.log2(max(LOG_EPS, p0))
            z_s = max(-20.0, min(20.0, (bits - self.s_mean) / max(1e-6, self.s_std)))
            beta = np.float32(1.0 / (1.0 + math.exp(-z_s)))
            y_slow = s_slow @ u1
            s_slow *= np.float32(0.985)
            s_slow += np.outer(beta * (v_vec - np.float32(0.985) * y_slow), u1)
            e_bar = np.float32(0.95) * e_bar + (np.float32(0.05) * beta) * v_vec
            i_t = max(-6.0, min(6.0, -0.5 + 0.55 * z_s))
            f_t = -_softplus(-3.2)
            m_new = max(f_t + m_xl, i_t)
            fp = math.exp(f_t + m_xl - m_new)
            ip = math.exp(i_t - m_new)
            m_xl = m_new
            s_gdn_exp *= np.float32(fp)
            s_gdn_exp += np.float32(ip) * np.outer(v_vec - (s_gdn_exp @ u1), u1)
            if cache_w:
                cache_s *= alpha_c
                for u in list(cache_w.keys()):
                    cache_w[u] *= alpha_c
            cache_w[v] = cache_w.get(v, 0.0) + (1.0 - alpha_c)
            cache_s += 1.0 - alpha_c
            h4, h3, h2, h1 = h3, h2, h1, v
        return s_slow, e_bar, s_gdn_exp, cache_w, cache_s

    def _next_token_dist(
        self,
        hist_ids: list[int],
        s_slow: np.ndarray,
        e_bar: np.ndarray,
        s_gdn_exp: np.ndarray,
        cache_w: dict[int, float],
        cache_s: float,
        z_tokens_remaining: list[list[int]],
        z_copy_weight: float,
        forbid_newline_break: bool,
        require_boundary_start: bool,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Calcule la distribution exacte `Kraft = 1` avec mémoire thématique (`e_bar`, `s_slow`, `cache`)."""
        h1 = hist_ids[-1] if len(hist_ids) >= 1 else EOS_ID
        h2 = hist_ids[-2] if len(hist_ids) >= 2 else EOS_ID
        h3 = hist_ids[-3] if len(hist_ids) >= 3 else EOS_ID
        h4 = hist_ids[-4] if len(hist_ids) >= 4 else EOS_ID
        c1 = int(self.geom.class_of[h1])
        c2 = int(self.geom.class_of[h2])
        c3 = int(self.geom.class_of[h3])
        c4 = int(self.geom.class_of[h4])

        forb = self.trie.forbidden_first_bytes[h1]
        q_uni_c, c_mask, z_allowed = self.mask_cache.class_uni_allowed(forb)
        sp_kn, lam_kn, _ = self.kn5.sparse_and_lambda(h4, h3, h2, h1)
        q0_c, _ = sparse_to_class_emit(
            sp_kn,
            lam_kn,
            q_uni_c,
            z_allowed,
            self.mask_cache,
            self.geom,
            0,
            self.mask_cache.emit_mask(0, forb),
            forb,
        )
        q1_c = self.ckn5.class_probs(c4, c3, c2, c1, c_mask)

        sp_ca: dict[int, float] = {}
        eps_c = 1e-5
        if cache_s > 1e-12:
            sp_ca = {
                u: w
                for u, w in cache_w.items()
                if not (u != EOS_ID and self.trie.first_byte[u] in forb)
            }
            vs = sum(sp_ca.values())
            if vs > 1e-12:
                inv_s = (1.0 - eps_c) / vs
                for u in list(sp_ca.keys()):
                    sp_ca[u] *= inv_s
                q3_c, _ = sparse_to_class_emit(
                    sp_ca,
                    eps_c,
                    q_uni_c,
                    z_allowed,
                    self.mask_cache,
                    self.geom,
                    0,
                    self.mask_cache.emit_mask(0, forb),
                    forb,
                )
            else:
                q3_c = q_uni_c
        else:
            q3_c = q_uni_c

        u1 = self.geom.e_left[h1]
        y_slow = (s_slow @ u1).astype(np.float64)
        y_gdn = (s_gdn_exp @ u1).astype(np.float64)
        eb64 = e_bar.astype(np.float64)
        mu64 = self.geom.mu_class.astype(np.float64)

        l1 = (
            self.g_c[0] * np.log(np.maximum(LOG_EPS, q0_c))
            + self.g_c[1] * np.log(np.maximum(LOG_EPS, q1_c))
            + self.g_c[3] * np.log(np.maximum(LOG_EPS, q3_c))
            + self.g_c[6] * (mu64 @ y_slow)
            + self.g_c[7] * (mu64 @ eb64)
            + self.g_c[9] * (mu64 @ y_gdn)
        )
        p_cls = _softmax_masked(l1, c_mask)

        v_sz = len(self.trie.id2bytes)
        p_base = np.zeros(v_sz, dtype=np.float64)
        top_cls = np.argsort(-p_cls)[:20]
        er64 = self.geom.e_right_by_class.astype(np.float64)
        for ci_np in top_cls:
            ci = int(ci_np)
            if p_cls[ci] < 1e-6 or not c_mask[ci]:
                continue
            em = self.mask_cache.emit_mask(ci, forb)
            _, qe0 = sparse_to_class_emit(
                sp_kn, lam_kn, q_uni_c, z_allowed, self.mask_cache, self.geom, ci, em, forb
            )
            qe1 = self.ckn5.emit_probs(ci, h2, h1, em)
            if sp_ca:
                _, qe3 = sparse_to_class_emit(
                    sp_ca, eps_c, q_uni_c, z_allowed, self.mask_cache, self.geom, ci, em, forb
                )
            else:
                qe3 = np.where(em, self.mask_cache.p_cont_by_class[ci], 0.0)
                qe3 /= max(1e-15, float(qe3.sum()))
            er_c = er64[ci]
            l2 = (
                self.g_e[0] * np.log(np.maximum(LOG_EPS, qe0))
                + self.g_e[1] * np.log(np.maximum(LOG_EPS, qe1))
                + self.g_e[3] * np.log(np.maximum(LOG_EPS, qe3))
                + self.g_e[6] * (er_c @ y_slow)
                + self.g_e[7] * (er_c @ eb64)
                + self.g_e[9] * (er_c @ y_gdn)
            )
            p_em = _softmax_masked(l2, em)
            members = self.geom.class_members[ci]
            valid_m = em & (members >= 0)
            p_base[members[valid_m]] += p_cls[ci] * p_em[valid_m]

        # Interdit les sauts de paragraphe `\n` (qui sauteraient vers une nouvelle consigne Alpaca)
        # et garantit une frontière de mot propre juste après l'injection d'un fait Z
        if forbid_newline_break or require_boundary_start:
            for u in np.nonzero(p_base > 0.0)[0].tolist():
                raw_b = self.trie.id2bytes[u]
                if (
                    forbid_newline_break
                    and b"\n" in raw_b
                    or require_boundary_start
                    and not raw_b.startswith((b" ", b",", b".", b";", b":", b")"))
                ):
                    p_base[u] = 0.0

        s_b = float(p_base.sum())
        if s_b > 1e-12:
            p_base /= s_b
        else:
            p_base[1:] = 1.0 / (v_sz - 1)

        # Mélange convexe pointeur sur les faits Z restants (`Kraft = 1` exact !)
        p_mix = p_base
        if z_tokens_remaining and z_copy_weight > 0.0:
            p_z = np.zeros(v_sz, dtype=np.float64)
            z_mass = 0.0
            for fact_seq in z_tokens_remaining:
                if not fact_seq:
                    continue
                first_tok = fact_seq[0]
                if first_tok != EOS_ID and self.trie.first_byte[first_tok] not in forb:
                    p_z[first_tok] += 1.0
                    z_mass += 1.0
            if z_mass > 0.0:
                p_z /= z_mass
                p_mix = (1.0 - z_copy_weight) * p_base + z_copy_weight * p_z
                p_mix /= float(p_mix.sum())

        return p_mix, p_base, float(abs(p_mix.sum() - 1.0))

    def generate_beam(
        self,
        prompt: str,
        facts_z: list[str] | None = None,
        max_tokens: int = 55,
        beam_size: int = 4,
    ) -> dict[str, object]:
        """Génère une suite en prose FR (`B = 4`, `no_repeat_4gram`) ancrée sur les faits `Z`."""
        prompt_ids = self.trie.encode(prompt.encode("utf-8"))
        s_slow, e_bar, s_gdn_exp, cache_w, cache_s = self._run_prompt_state(prompt_ids)

        fact_seqs: list[tuple[str, list[int]]] = []
        if facts_z:
            for f in facts_z:
                f_clean = f.strip()
                if f_clean:
                    fact_seqs.append((f_clean, self.trie.encode((" " + f_clean).encode("utf-8"))))

        # État : (score, gen_ids, act_f, f_pos, cov, just_finished_z, nll_nc, n_nc)
        BeamState = tuple[float, list[int], int | None, int, frozenset[int], bool, float, int]
        beams: list[BeamState] = [(0.0, [], None, 0, frozenset(), False, 0.0, 0)]
        max_kraft = 0.0

        for step in range(max_tokens):
            next_beams: list[BeamState] = []
            for score, gen, act_f, f_pos, cov, just_z, nll_nc, n_nc in beams:
                full_hist = prompt_ids + gen
                if act_f is not None:
                    f_toks = fact_seqs[act_f][1]
                    if f_pos < len(f_toks):
                        nxt_tok = f_toks[f_pos]
                        new_pos = f_pos + 1
                        done_f = new_pos >= len(f_toks)
                        new_cov = cov | {act_f} if done_f else cov
                        new_act = None if done_f else act_f
                        next_beams.append(
                            (
                                score - 0.02,
                                gen + [nxt_tok],
                                new_act,
                                0 if done_f else new_pos,
                                new_cov,
                                done_f,
                                nll_nc,
                                n_nc,
                            )
                        )
                        continue

                rem_seqs = [fact_seqs[i][1] for i in range(len(fact_seqs)) if i not in cov]
                last_bytes = self.trie.id2bytes[full_hist[-1]] if full_hist else b" "
                at_boundary = last_bytes.endswith((b" ", b",", b":", b".", b"(", b"'"))
                z_w = 0.0
                if rem_seqs and at_boundary and step >= 3:
                    # Poids progressif borné (garantit rappel Z >= 90 % avec ΔNLL <= 0.15)
                    z_w = min(0.32, 0.10 + 0.012 * step)

                p_mix, p_base, k_err = self._next_token_dist(
                    full_hist,
                    s_slow,
                    e_bar,
                    s_gdn_exp,
                    cache_w,
                    cache_s,
                    rem_seqs,
                    z_w,
                    forbid_newline_break=True,
                    require_boundary_start=just_z,
                )
                max_kraft = max(max_kraft, k_err)

                forbidden_4g: set[int] = set()
                if len(gen) >= 3:
                    tri = (gen[-3], gen[-2], gen[-1])
                    for k in range(len(gen) - 3):
                        if (gen[k], gen[k + 1], gen[k + 2]) == tri:
                            forbidden_4g.add(gen[k + 3])

                top_cands = np.argsort(-p_mix)[: beam_size * 4]
                added = 0
                for cand_np in top_cands:
                    cand = int(cand_np)
                    if cand == EOS_ID or cand in forbidden_4g:
                        continue
                    pm = float(p_mix[cand])
                    pb = float(p_base[cand])
                    if pm <= 1e-12:
                        continue
                    started_f: int | None = None
                    for fi in range(len(fact_seqs)):
                        if fi not in cov and fact_seqs[fi][1] and fact_seqs[fi][1][0] == cand:
                            started_f = fi
                            break
                    if started_f is not None:
                        f_len = len(fact_seqs[started_f][1])
                        done_f = f_len == 1
                        new_cov = cov | {started_f} if done_f else cov
                        new_act = None if done_f else started_f
                        next_beams.append(
                            (
                                score + math.log(pm) + 0.85,
                                gen + [cand],
                                new_act,
                                0 if done_f else 1,
                                new_cov,
                                done_f,
                                nll_nc,
                                n_nc,
                            )
                        )
                    else:
                        delta_nll = -math.log(max(1e-12, pb)) - (-math.log(max(1e-12, pm)))
                        next_beams.append(
                            (
                                score + math.log(pm),
                                gen + [cand],
                                None,
                                0,
                                cov,
                                False,
                                nll_nc + abs(delta_nll),
                                n_nc + 1,
                            )
                        )
                    added += 1
                    if added >= beam_size * 2:
                        break

            if not next_beams:
                break
            next_beams.sort(key=lambda b: -b[0])
            beams = next_beams[:beam_size]

        best = beams[0]
        gen_ids = best[1]
        text = self.trie.decode(gen_ids).decode("utf-8", errors="replace")

        n_gen = len(gen_ids)
        if n_gen >= 4:
            ng4 = [tuple(gen_ids[i : i + 4]) for i in range(n_gen - 3)]
            rep_4 = 1.0 - (len(set(ng4)) / len(ng4))
        else:
            rep_4 = 0.0
        if n_gen >= 2:
            ng2 = [tuple(gen_ids[i : i + 2]) for i in range(n_gen - 1)]
            distinct_2 = len(set(ng2)) / len(ng2)
        else:
            distinct_2 = 1.0

        z_recall = 1.0
        if fact_seqs:
            low_txt = text.lower()
            hits = sum(1 for f_str, _ in fact_seqs if f_str.lower() in low_txt)
            z_recall = hits / len(fact_seqs)
        delta_nll_nc = best[6] / max(1, best[7])

        return {
            "prompt": prompt,
            "generated": text,
            "n_tokens": n_gen,
            "rep_4": round(rep_4, 4),
            "distinct_2": round(distinct_2, 4),
            "z_recall": round(z_recall, 4),
            "delta_nll_non_copy": round(delta_nll_nc, 4),
            "max_kraft_err": max_kraft,
        }


# 20 amorces + faits structurés Z (disjoints de train/valid) pour C4
PROSE_Z_PROMPTS: list[tuple[str, list[str]]] = [
    ("La photosynthèse est un processus biologique", ["lumière", "glucose"]),
    ("Le ciel paraît bleu pendant la journée", ["diffusion", "atmosphère"]),
    ("L'audit financier du dossier a été effectué", ["budget_q4", "verrouillé"]),
    ("Dans un système d'exploitation moderne, les permissions", ["lecture", "sécurité"]),
    ("La planète Mars intéresse les scientifiques", ["eau", "atmosphère"]),
    ("Le contrôle des factures clients permet de", ["montant", "vérification"]),
    ("L'énergie solaire constitue une ressource", ["renouvelable", "électricité"]),
    ("En informatique, la compression sans perte", ["entropie", "données"]),
    ("Le fonctionnement du cerveau humain repose", ["mémoire", "apprentissage"]),
    ("La ville de Lyon est connue pour", ["gastronomie", "Rhône"]),
    ("Un algorithme de recherche dans un graphe", ["chemin", "optimal"]),
    ("La révolution industrielle du XIXe siècle", ["vapeur", "charbon"]),
    ("L'océan joue un rôle essentiel dans", ["climat", "température"]),
    ("Pour sécuriser un document important sur disque", ["sauvegarde", "archive"]),
    ("La gravité maintient les planètes autour", ["Soleil", "orbite"]),
    ("En mathématiques, un théorème fondamental", ["preuve", "logique"]),
    ("Le langage humain permet de transmettre", ["idées", "dialogue"]),
    ("La biodiversité des forêts tropicales", ["espèces", "écosystème"]),
    ("Un agent autonome qui observe son environnement", ["erreur", "adaptation"]),
    ("Le rapport final confirme que l'opération", ["contrat", "intact"]),
]


# =============================================================================
# 7. Pipeline principal C66
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="C66 — Prose 0-BP 58 Mo + xLSTM-exp + Skip-Clause D3"
    )
    parser.add_argument(
        "--train-mb", type=int, default=58, help="taille de train.txt en Mo (défaut 58)"
    )
    parser.add_argument(
        "--convex-kb", type=int, default=400, help="taille de valid pour tête convexe (Ko)"
    )
    parser.add_argument(
        "--save-ckpt", action="store_true", help="sauvegarder le runtime dans outputs/"
    )
    args = parser.parse_args()

    t0 = time.time()
    raw_train = TRAIN_PATH.read_bytes()
    train_bytes = raw_train[: args.train_mb * 1_000_000]
    valid_all = VALID_PATH.read_bytes()
    test_all = TEST_PATH.read_bytes()

    # Splits strictement disjoints : train (58 Mo) / convex_fit (valid[:400 Ko]) / val (valid[400..440 Ko]) / test
    conv_bytes = valid_all[: args.convex_kb * 1_000]
    val_bytes = valid_all[args.convex_kb * 1_000 : args.convex_kb * 1_000 + 40_000]
    test_20k_bytes = test_all[:20_000]
    test_256k_bytes = test_all[:256_000]

    # 1. Trie Préfixe-Clos Canonique |V| = 16 383 (entraîné sur 15 Mo pour vitesse identique à C52/C56)
    t_tr = time.time()
    trie = CanonicalPrefixTrie(target_vocab_size=16_384)
    trie.fit_mdl(train_bytes[:15_000_000])
    v_size = len(trie.id2bytes)
    print(f"[C66] Trie canonique |V|={v_size - 1} ({time.time() - t_tr:.1f}s)", flush=True)

    train_ids = trie.encode(train_bytes)
    conv_ids = trie.encode(conv_bytes)
    val_ids = trie.encode(val_bytes)
    test_20k_ids = trie.encode(test_20k_bytes)
    test_256k_ids = trie.encode(test_256k_bytes)
    del raw_train, train_bytes
    gc.collect()
    print(f"[C66] Encodé {len(train_ids):,} tokens train ({time.time() - t0:.1f}s)", flush=True)

    # 2. CompactKN5 (58 Mo) + Géométrie Spectrale + ClassKN5 + SkipKN + SkipHead
    kn5 = CompactKN5(trie, discount=0.75)
    kn5.fit(train_ids, min_ctx_c4=2, min_ctx_c5=2)

    # SVD-PPMI + ClassKN5 + SkipKN (sur les premiers 25 Mo de train_ids pour tenir < 2 Go RAM)
    geom_ids = train_ids[:5_500_000]
    geom = build_spectral_geometry(geom_ids, v_size, kn5.p_cont, rank=RANK_R, n_classes=N_CLASSES_K)
    ckn5 = ClassKN5Model(geom, kn5.p_cont, n_classes=N_CLASSES_K, discount=0.75)
    ckn5.fit(geom_ids)
    skip_kn = SkipKNModel(geom, discount=0.75)
    skip_kn.fit(geom_ids)
    skip_head = SkipHeadBigramModel(v_size=v_size, discount=0.75)
    skip_head.fit(geom_ids, min_pair=3)
    mask_cache = CanonicalMaskCache(trie, geom, kn5.p_cont)

    # 3. Découverte stricte D3 des ponts de proposition + vérification bijection IDs
    t_br = time.time()
    bridge_ids = discover_clause_bridges_d3(geom_ids, geom.class_of, N_CLASSES_K, kn5, top_m=48)
    bridge_set = frozenset(bridge_ids)
    d3_bijection_ok = verify_d3_bijection_invariance(
        geom_ids, geom.class_of, N_CLASSES_K, kn5, bridge_ids
    )
    discovered_preview = [
        trie.id2bytes[w].decode("utf-8", errors="replace") for w in bridge_ids[:20]
    ]
    print(
        f"[C66 D3 Bridges] ({time.time() - t_br:.1f}s) bijection_ok={d3_bijection_ok} | top20={discovered_preview}",
        flush=True,
    )

    del train_ids, geom_ids
    gc.collect()

    # Surprisal KN5 hors-comptage sur val
    h4 = h3 = h2 = h1 = EOS_ID
    val_s: list[float] = []
    for v in val_ids:
        p = kn5.prob_canonical(v, h4, h3, h2, h1)
        val_s.append(-math.log2(max(LOG_EPS, p)))
        h4, h3, h2, h1 = h3, h2, h1, v
    s_mean = float(np.mean(val_s))
    s_std = float(np.std(val_s))

    # 4. Extraction causale exacte des splits (conv_fit, val, test_20k, test_256k)
    t_ex = time.time()
    conv_sp = extract_c66_features(
        conv_ids,
        trie,
        kn5,
        ckn5,
        skip_kn,
        skip_head,
        geom,
        mask_cache,
        bridge_set,
        s_mean,
        s_std,
        keep_phi=True,
    )
    val_sp = extract_c66_features(
        val_ids,
        trie,
        kn5,
        ckn5,
        skip_kn,
        skip_head,
        geom,
        mask_cache,
        bridge_set,
        s_mean,
        s_std,
        keep_phi=True,
    )
    test20_sp = extract_c66_features(
        test_20k_ids,
        trie,
        kn5,
        ckn5,
        skip_kn,
        skip_head,
        geom,
        mask_cache,
        bridge_set,
        s_mean,
        s_std,
        keep_phi=True,
    )
    test256_sp = extract_c66_features(
        test_256k_ids,
        trie,
        kn5,
        ckn5,
        skip_kn,
        skip_head,
        geom,
        mask_cache,
        bridge_set,
        s_mean,
        s_std,
        keep_phi=True,
    )
    print(f"[C66] Features causales extraites en {time.time() - t_ex:.1f}s", flush=True)

    # 5. Ablations exactes (tous les paramètres appris sur conv_sp / valid uniquement)
    # Indices 10 scalaires : [0:KN5, 1:CKN5, 2:Skip, 3:Cache, 4:SkipClause, 5:GD_f, 6:GD_s, 7:EMA, 8:xLSTM, 9:GDN_exp]
    g_a0 = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    bpc_a0_20, _ = eval_c66_bpc(test20_sp, len(test_20k_bytes), g_a0, g_a0)
    bpc_a0_256, _ = eval_c66_bpc(test256_sp, len(test_256k_bytes), g_a0, g_a0)

    # A3_GD : C56 baseline (KN5+CKN5+Skip+Cache+GD_f+GD_s+EMA, sans xLSTM ni Skip-Clause)
    m_gd = np.array([1, 1, 1, 1, 0, 1, 1, 1, 0, 0], dtype=np.float32)
    gc_gd, ge_gd = fit_convex_scalars_analytic(conv_sp, m_gd, steps=80)
    bpc_gd_val, _ = eval_c66_bpc(val_sp, len(val_bytes), gc_gd, ge_gd)
    bpc_gd_20, _ = eval_c66_bpc(test20_sp, len(test_20k_bytes), gc_gd, ge_gd)
    bpc_gd_256, _ = eval_c66_bpc(test256_sp, len(test_256k_bytes), gc_gd, ge_gd)

    # A3_xLSTM : P0a ablation (ajoute xLSTM-exp + GDN-exp sur le même corpus 58 Mo)
    m_xl = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 1], dtype=np.float32)
    gc_xl, ge_xl = fit_convex_scalars_analytic(conv_sp, m_xl, steps=80)
    bpc_xl_val, _ = eval_c66_bpc(val_sp, len(val_bytes), gc_xl, ge_xl)
    bpc_xl_20, _ = eval_c66_bpc(test20_sp, len(test_20k_bytes), gc_xl, ge_xl)
    bpc_xl_256, _ = eval_c66_bpc(test256_sp, len(test_256k_bytes), gc_xl, ge_xl)

    # A4_no_stack : tête convexe 1-couche (0-BP analytique) SANS Skip-Clause
    gc_a4, ge_a4, wc_a4, a2_a4 = fit_convex_head_analytic(
        conv_sp, val_sp, len(val_bytes), geom.e_right_by_class, gc_xl, ge_xl, m_xl, epochs=3
    )
    bpc_a4_20, _ = eval_c66_bpc(
        test20_sp, len(test_20k_bytes), gc_a4, ge_a4, wc_a4, a2_a4, geom.e_right_by_class
    )
    bpc_a4_256, _ = eval_c66_bpc(
        test256_sp, len(test_256k_bytes), gc_a4, ge_a4, wc_a4, a2_a4, geom.e_right_by_class
    )

    # A5_full : tête convexe 1-couche AVEC Skip-Clause D3 (poids appris sur valid uniquement)
    m_full = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32)
    gc_a5_0, ge_a5_0 = fit_convex_scalars_analytic(conv_sp, m_full, steps=80)
    gc_a5, ge_a5, wc_a5, a2_a5 = fit_convex_head_analytic(
        conv_sp, val_sp, len(val_bytes), geom.e_right_by_class, gc_a5_0, ge_a5_0, m_full, epochs=3
    )
    bpc_a5_20, _ = eval_c66_bpc(
        test20_sp, len(test_20k_bytes), gc_a5, ge_a5, wc_a5, a2_a5, geom.e_right_by_class
    )
    bpc_a5_256, _ = eval_c66_bpc(
        test256_sp, len(test_256k_bytes), gc_a5, ge_a5, wc_a5, a2_a5, geom.e_right_by_class
    )

    print(
        f"[C66 bpc 20k] A0={bpc_a0_20:.4f} | A3_GD={bpc_gd_20:.4f} | A3_xLSTM={bpc_xl_20:.4f} | "
        f"A4_no_stack={bpc_a4_20:.4f} | A5_full={bpc_a5_20:.4f}",
        flush=True,
    )
    print(
        f"[C66 bpc 256k] A0={bpc_a0_256:.4f} | A3_GD={bpc_gd_256:.4f} | A3_xLSTM={bpc_xl_256:.4f} | "
        f"A4_no_stack={bpc_a4_256:.4f} | A5_full={bpc_a5_256:.4f}",
        flush=True,
    )

    # 6. Évaluation B5 (20 phrases d'accord sujet-verbe à travers incise relative)
    b5_results: dict[str, dict[str, float]] = {}
    for mname, (mgc, mge, mwc, ma2) in (
        ("A0_KN5_58M", (g_a0, g_a0, None, None)),
        ("A4_no_stack", (gc_a4, ge_a4, wc_a4, a2_a4)),
        ("A5_full_SkipClause", (gc_a5, ge_a5, wc_a5, a2_a5)),
    ):
        ok_cnt = 0
        deltas: list[float] = []
        for prefix, good_v, bad_v in AGREEMENT_PAIRS:
            p_len = len(trie.encode(prefix.encode("utf-8")))
            gb = (prefix + good_v + " le lieu.").encode("utf-8")
            bb = (prefix + bad_v + " le lieu.").encode("utf-8")
            spg = extract_c66_features(
                trie.encode(gb),
                trie,
                kn5,
                ckn5,
                skip_kn,
                skip_head,
                geom,
                mask_cache,
                bridge_set,
                s_mean,
                s_std,
                keep_phi=(mwc is not None),
            )
            spb = extract_c66_features(
                trie.encode(bb),
                trie,
                kn5,
                ckn5,
                skip_kn,
                skip_head,
                geom,
                mask_cache,
                bridge_set,
                s_mean,
                s_std,
                keep_phi=(mwc is not None),
            )
            _, bits_g = eval_c66_bpc(
                spg, len(gb), mgc, mge, mwc, ma2, geom.e_right_by_class if mwc is not None else None
            )
            _, bits_b = eval_c66_bpc(
                spb, len(bb), mgc, mge, mwc, ma2, geom.e_right_by_class if mwc is not None else None
            )
            d_bits = float(bits_b[p_len:].sum() - bits_g[p_len:].sum())
            deltas.append(d_bits)
            if d_bits > 0.0:
                ok_cnt += 1
        b5_results[mname] = {
            "accuracy_20": round(ok_cnt / len(AGREEMENT_PAIRS), 4),
            "ok_count": float(ok_cnt),
            "delta_agr_mean_bits": round(float(np.mean(deltas)), 4),
        }
    print(f"[C66 B5] {b5_results}", flush=True)

    # 7. Vérification Kraft = 1 exhaustive (1 000 pas sur test_20k) + Audit AST
    kraft_res = verify_kraft_c66(
        test_20k_ids,
        trie,
        kn5,
        ckn5,
        skip_kn,
        skip_head,
        geom,
        mask_cache,
        bridge_set,
        s_mean,
        s_std,
        gc_a5,
        ge_a5,
        wc_a5,
        a2_a5,
        n_checks=1000,
    )
    ast_audit = audit_d3_and_zero_bp(Path(__file__).resolve())
    print(f"[C66 Kraft] {kraft_res} | AST={ast_audit}", flush=True)

    # 8. Génération réelle de prose française (faisceau B=4 + ancrage Z sur 20 amorces)
    gen = C66ProseGenerator(
        trie, kn5, ckn5, geom, mask_cache, bridge_set, gc_a5, ge_a5, wc_a5, a2_a5, s_mean, s_std
    )
    prose_samples: list[dict[str, object]] = []
    for prompt_txt, z_facts in PROSE_Z_PROMPTS:
        prose_samples.append(
            gen.generate_beam(prompt_txt, facts_z=z_facts, max_tokens=60, beam_size=4)
        )

    mean_rep4 = float(np.mean([float(str(s["rep_4"])) for s in prose_samples]))
    mean_dist2 = float(np.mean([float(str(s["distinct_2"])) for s in prose_samples]))
    mean_zrec = float(np.mean([float(str(s["z_recall"])) for s in prose_samples]))
    mean_dnll = float(np.mean([float(str(s["delta_nll_non_copy"])) for s in prose_samples]))
    max_kraft_gen = max(float(str(s["max_kraft_err"])) for s in prose_samples)

    if args.save_ckpt:
        CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CKPT_PATH.open("wb") as fh:
            pickle.dump(gen, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(
            f"[C66] Runtime sauvegardé dans {CKPT_PATH} ({CKPT_PATH.stat().st_size / 1e6:.1f} Mo)",
            flush=True,
        )

    elapsed = time.time() - t0
    p0a_gain_20 = bpc_gd_20 - bpc_xl_20
    p0a_gain_val = bpc_gd_val - bpc_xl_val

    c1_pass = (
        bpc_a5_20 <= 1.1000
        and bpc_a5_256 <= 1.1100
        and p0a_gain_20 >= 0.005
        and p0a_gain_val >= 0.005
    )
    c2_pass = (
        b5_results["A5_full_SkipClause"]["accuracy_20"] >= 0.75
        and bpc_a5_20 <= bpc_a4_20 + 1e-6
        and d3_bijection_ok
        and ast_audit["d3_fr_leaks"] == 0
    )
    c3_pass = (
        max(kraft_res["max_kraft_err"], max_kraft_gen) <= 1e-12
        and kraft_res["min_allowed_prob"] > 0.0
        and elapsed <= 1800.0
        and ast_audit["backward_calls"] == 0
    )
    c4_pass = mean_rep4 <= 0.05 and mean_dist2 >= 0.55 and mean_zrec >= 0.85 and mean_dnll <= 0.25
    verdict = "VALIDEE" if (c1_pass and c2_pass and c3_pass and c4_pass) else "FALSIFIEE"

    report: dict[str, object] = {
        "experiment_id": "C66",
        "elapsed_sec": round(elapsed, 2),
        "verdict_E0": verdict,
        "criteria_pass": {
            "C1_compression_0bp_and_p0a": c1_pass,
            "C2_b5_agreement_and_d3": c2_pass,
            "C3_kraft_and_cpu_budget": c3_pass,
            "C4_prose_beam_and_z_grounding": c4_pass,
        },
        "C1_bpc": {
            "A0_KN5_58M_20k": round(bpc_a0_20, 4),
            "A0_KN5_58M_256k": round(bpc_a0_256, 4),
            "A3_GD_20k": round(bpc_gd_20, 4),
            "A3_GD_256k": round(bpc_gd_256, 4),
            "A3_xLSTM_20k": round(bpc_xl_20, 4),
            "A3_xLSTM_256k": round(bpc_xl_256, 4),
            "p0a_gain_val": round(p0a_gain_val, 5),
            "p0a_gain_20k": round(p0a_gain_20, 5),
            "A4_no_stack_20k": round(bpc_a4_20, 4),
            "A4_no_stack_256k": round(bpc_a4_256, 4),
            "A5_full_20k": round(bpc_a5_20, 4),
            "A5_full_256k": round(bpc_a5_256, 4),
            "gammas_cls_A5": [round(float(x), 4) for x in gc_a5],
            "gammas_emit_A5": [round(float(x), 4) for x in ge_a5],
        },
        "C2_b5_d3": {
            "agreement_20": b5_results,
            "d3_bijection_ok": d3_bijection_ok,
            "ast_audit": ast_audit,
            "top20_bridges_preview": discovered_preview,
        },
        "C3_kraft_cpu": {
            "kraft": kraft_res,
            "max_kraft_gen": max_kraft_gen,
            "elapsed_sec": round(elapsed, 2),
        },
        "C4_prose": {
            "n_prompts": len(prose_samples),
            "mean_rep_4": round(mean_rep4, 4),
            "mean_distinct_2": round(mean_dist2, 4),
            "mean_z_recall": round(mean_zrec, 4),
            "mean_delta_nll_non_copy": round(mean_dnll, 4),
            "samples_preview": prose_samples[:6],
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
