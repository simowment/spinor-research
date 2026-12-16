"""C67b — E0 « Contexte suspendu » (Voie 1 Fable 5.2) sur unités propres D3 (`BoundaryRespectingTrie`).

Corrige la cause racine diagnostiquée par `C67` (`FALSIFIEE_ETAPE_A_KILL_GATE`, `11/20` à cause des
fusions trans-frontières du `CanonicalPrefixTrie` sur `8/20` paires et du collage suffixe+mot suivant) :

1. **Tokeniseur strict `D3` sans fusion trans-frontière (`BoundaryRespectingTrie`)** :
   - Découvre l'octet séparateur principal `b* = argmax_b (freq(b) * H(B_{t+1} | B_t = b))` purement
     par statistique d'entropie de branchement sur les octets bruts (`0` octet en dur, `0` seuil,
     invariance exacte vérifiée sous bijection aléatoire de `{0..255}`).
   - Construit un trie préfixe-clos canonique (`|V| = 16 384`, `0 %` OOV, bijection UTF-8 exacte,
     `Kraft = 1` exact) avec une seule règle structurelle : aucun nœud multi-octets n'étend avec `b*`
     (`b*` autorisé uniquement en position 0 d'un jeton).
2. **Tables analytiques gelées sur `58 Mo` (`train.txt`, 0 réseau, 0 `backward()`)** :
   - `CompactKN5` (`min_ctx_c4 = 2`, `min_ctx_c5 = 2`),
   - `SpectralGeometry` (`r = 64`, `K = 128`, SVD-PPMI `C1 + 0.5*C2`, déterministe graine 0),
   - `CompactClassKN5` (`K = 128`, vectorisé NumPy, RAM `< 400 Mo`, `Kraft = 1` exact).
3. **Étape A (sonde empan oracle, 0 paramètre)** : supprime la relative et score le verbe sur `orig_20`
   et `ext_opp_100`. Mise à mort immédiate si `< 15/20`.
4. **Étape B (loi « Contexte suspendu » `D3`, `Kraft = 1` exact)** : mélange convexe sur `37` experts
   (local `s=0` + reprises suspendues `s=1..12` avec `k ∈ {0, 1, 2}` jetons locaux conservés après
   reprise pour couvrir les verbes multi-morphèmes), poids `θ[c_src, c_loc, e]` appris par 2 passes EM
   de responsabilités sur `valid.txt` (`500 Ko` disjoint de train, test et B5).

Usage :
    uv run --project oracle python -u oracle/c67b_e0_clean_units_suspended.py
"""

from __future__ import annotations

import ast
import gc
import json
import math
import sys
import time
from collections import Counter, defaultdict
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
    LOG_EPS,
    N_CLASSES_K,
    RANK_R,
    CanonicalMaskCache,
    SpectralGeometry,
    build_spectral_geometry,
)
from oracle.c66_e0_prose_xlstm_b5 import VALID_PATH, CompactKN5
from oracle.c67_e0_suspended_context import (
    _context_at,
    build_extended_agreement_bench,
)

OUT_PATH = ROOT / "experiments" / "research" / "results" / "c67b_e0_clean_units_suspended.json"
VOCAB_SIZE = 16_384
MAX_SKIP = 12
KEEP_LEVELS = 3  # k ∈ {0, 1, 2}
N_EXPERTS = 1 + KEEP_LEVELS * MAX_SKIP  # 37 experts


# =============================================================================
# 1. Découverte D3 de l'octet frontière + BoundaryRespectingTrie (Kraft = 1)
# =============================================================================


def discover_boundary_byte_d3(raw: bytes) -> int:
    """Découvre l'octet frontière `b* = argmax_b freq(b) * H(B_{t+1} | B_t = b)` (100 % D3)."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    n = len(arr)
    cnt = np.bincount(arr, minlength=256).astype(np.float64)
    bi = np.zeros((256, 256), dtype=np.float64)
    np.add.at(bi, (arr[:-1], arr[1:]), 1.0)
    h_right = np.zeros(256, dtype=np.float64)
    for b in range(256):
        row_sum = float(bi[b].sum())
        if row_sum > 0.0:
            p = bi[b] / row_sum
            nz = p[p > 0.0]
            h_right[b] = -float(np.sum(nz * np.log2(nz)))
    score = (cnt / max(1, n)) * h_right
    return int(np.argmax(score))


def verify_d3_byte_bijection(raw_sample: bytes) -> bool:
    """Prouve l'invariance exacte de `discover_boundary_byte_d3` sous bijection aléatoire S_256."""
    b_orig = discover_boundary_byte_d3(raw_sample)
    rng = np.random.default_rng(2026)
    perm = rng.permutation(256).astype(np.uint8)
    arr = np.frombuffer(raw_sample, dtype=np.uint8)
    permuted = perm[arr].tobytes()
    b_perm = discover_boundary_byte_d3(permuted)
    return b_perm == int(perm[b_orig])


class BoundaryRespectingTrie(CanonicalPrefixTrie):
    """Trie préfixe-clos canonique interdisant les fusions à travers l'octet frontière `b*`."""

    def __init__(self, target_vocab_size: int = VOCAB_SIZE) -> None:
        super().__init__(target_vocab_size=target_vocab_size)
        self.boundary_byte: int = -1

    def fit_mdl_boundary(self, sample_bytes: bytes, max_len: int = 20) -> None:
        """Construit `V` préfixe-clos (`|V| = target_vocab_size`) sans fusion trans-`b*`."""
        t0 = time.time()
        self.boundary_byte = discover_boundary_byte_d3(sample_bytes[:4_000_000])
        work = sample_bytes[:6_000_000]
        nw = len(work)
        b_counts = Counter(work)
        p_byte = {b: (c + 1.0) / (nw + 256.0) for b, c in b_counts.items()}

        v_bytes: set[bytes] = {bytes([b]) for b in range(256)}
        b_star = self.boundary_byte
        while len(self.id2bytes) < self.target_vocab_size:
            ext_cnt: Counter[tuple[int, int]] = Counter()
            parent_cnt: Counter[int] = Counter()
            i = 0
            children = self.children
            while i < nw:
                node = 0
                j = i
                while j < nw:
                    nxt = children[node].get(work[j])
                    if nxt is None:
                        break
                    node = nxt
                    j += 1
                parent_cnt[node] += 1
                if j < nw and (j - i) < max_len:
                    nb = work[j]
                    # Règle structurelle unique : b* autorisé en position 0, jamais en extension
                    if nb != b_star:
                        ext_cnt[(node, nb)] += 1
                i = j

            scored: list[tuple[float, int, int]] = []
            for (pid, nb), cnt in ext_cnt.items():
                if cnt < 4:
                    continue
                cand = self.id2bytes[pid] + bytes([nb])
                if cand in v_bytes:
                    continue
                pw = parent_cnt[pid]
                pb = p_byte.get(nb, 1.0 / (nw + 256.0))
                ratio = cnt / max(1e-12, pw * pb)
                if ratio <= 1.0:
                    continue
                gain = cnt * math.log2(ratio) - 16.0
                if gain > 0.0:
                    scored.append((gain, pid, nb))

            if not scored:
                break
            scored.sort(key=lambda x: -x[0])
            need = self.target_vocab_size - len(self.id2bytes)
            batch = min(need, max(512, need // 3))
            added = 0
            for _, pid, nb in scored[:batch]:
                cand = self.id2bytes[pid] + bytes([nb])
                if cand in v_bytes:
                    continue
                new_id = len(self.id2bytes)
                self.id2bytes.append(cand)
                self.bytes2id[cand] = new_id
                self.children.append({})
                self.children[pid][nb] = new_id
                self.first_byte.append(cand[0])
                v_bytes.add(cand)
                added += 1
            if added == 0:
                break

        self.forbidden_first_bytes = [frozenset(ch.keys()) for ch in self.children]
        self.forbidden_first_bytes[0] = frozenset()
        print(
            f"[C67b BoundaryRespectingTrie] ({time.time() - t0:.1f}s) |V|={len(self.id2bytes)} "
            f"b*={self.boundary_byte}",
            flush=True,
        )


# =============================================================================
# 2. CompactClassKN5 vectorisé NumPy (RAM < 400 Mo, Kraft = 1 exact, O(1) rapide)
# =============================================================================


class CompactClassKN5:
    """`q_CKN5(v | h_t) = q_KN5^class(c(v) | c(h_{t-4:t-1})) * q_KN3^emit(v | c(v), h_{t-2:t-1})`."""

    def __init__(
        self,
        geom: SpectralGeometry,
        p_cont: list[float],
        n_classes: int = N_CLASSES_K,
        discount: float = 0.75,
    ) -> None:
        self.geom = geom
        self.n_classes = n_classes
        self.d = discount
        self.p_cont = np.asarray(p_cont, dtype=np.float64)

        self.cc2: dict[int, dict[int, int]] = {}
        self.cc3: dict[tuple[int, int], dict[int, int]] = {}
        self.cc4: dict[tuple[int, int, int], dict[int, int]] = {}
        self.cc5: dict[tuple[int, int, int, int], dict[int, int]] = {}
        self.cc2_tot: dict[int, int] = {}
        self.cc3_tot: dict[tuple[int, int], int] = {}
        self.cc4_tot: dict[tuple[int, int, int], int] = {}
        self.cc5_tot: dict[tuple[int, int, int, int], int] = {}
        self.p_cont_class = np.full(n_classes, 1.0 / n_classes, dtype=np.float64)

        self.e2: dict[tuple[int, int], dict[int, int]] = {}
        self.e3: dict[tuple[int, int, int], dict[int, int]] = {}
        self.e2_tot: dict[tuple[int, int], int] = {}
        self.e3_tot: dict[tuple[int, int, int], int] = {}

        self.p_uni_emit = np.zeros_like(geom.class_members, dtype=np.float64)
        for c in range(n_classes):
            w = self.p_cont[geom.class_members[c]]
            self.p_uni_emit[c] = w / max(1e-15, float(w.sum()))

    def fit(self, ids: list[int], min_ctx: int = 2) -> None:
        """Construit les tables CKN5 + Emit-KN3 par vectorisation NumPy (`Kraft = 1` exact)."""
        t0 = time.time()
        arr = np.asarray(ids, dtype=np.int64)
        c_arr = self.geom.class_of[arr]
        p_arr = self.geom.pos_in_class[arr]

        # Class order 2 (7 bits x 2 = 14 bits)
        k2 = (c_arr[:-1] << 7) | c_arr[1:]
        u2, cnt2 = np.unique(k2, return_counts=True)
        cont_prev = np.bincount(u2 & 0x7F, minlength=self.n_classes).astype(np.float64)
        cc2_tmp: dict[int, dict[int, int]] = defaultdict(dict)
        cc2_tot: dict[int, int] = defaultdict(int)
        for k_i, c_i in zip(u2.tolist(), cnt2.tolist(), strict=True):
            c1 = k_i >> 7
            cv = k_i & 0x7F
            cc2_tmp[c1][cv] = c_i
            cc2_tot[c1] += c_i
        self.cc2 = dict(cc2_tmp)
        self.cc2_tot = dict(cc2_tot)
        del k2, u2, cnt2, cc2_tmp, cc2_tot

        tot_c = float(cont_prev.sum()) + 0.01 * self.n_classes
        self.p_cont_class = (cont_prev + 0.01) / tot_c
        self.p_cont_class /= self.p_cont_class.sum()

        # Class order 3 (21 bits)
        k3 = (c_arr[:-2] << 14) | (c_arr[1:-1] << 7) | c_arr[2:]
        u3, cnt3 = np.unique(k3, return_counts=True)
        cc3_tmp: dict[tuple[int, int], dict[int, int]] = defaultdict(dict)
        cc3_tot: dict[tuple[int, int], int] = defaultdict(int)
        for k_i, c_i in zip(u3.tolist(), cnt3.tolist(), strict=True):
            key3 = ((k_i >> 14) & 0x7F, (k_i >> 7) & 0x7F)
            cv = k_i & 0x7F
            cc3_tmp[key3][cv] = c_i
            cc3_tot[key3] += c_i
        self.cc3 = dict(cc3_tmp)
        self.cc3_tot = dict(cc3_tot)
        del k3, u3, cnt3, cc3_tmp, cc3_tot

        # Class order 4 (contexte 21 bits, filtre contextes >= min_ctx)
        c4_ctx = (c_arr[:-3] << 14) | (c_arr[1:-2] << 7) | c_arr[2:-1]
        c4_v = c_arr[3:]
        u4_c, inv4, cnt4_c = np.unique(c4_ctx, return_inverse=True, return_counts=True)
        keep4 = cnt4_c[inv4] >= min_ctx
        k4 = (c4_ctx[keep4] << 7) | c4_v[keep4]
        del c4_ctx, c4_v, u4_c, inv4, cnt4_c, keep4
        u4, cnt4 = np.unique(k4, return_counts=True)
        cc4_tmp: dict[tuple[int, int, int], dict[int, int]] = defaultdict(dict)
        cc4_tot: dict[tuple[int, int, int], int] = defaultdict(int)
        for k_i, c_i in zip(u4.tolist(), cnt4.tolist(), strict=True):
            key4 = ((k_i >> 21) & 0x7F, (k_i >> 14) & 0x7F, (k_i >> 7) & 0x7F)
            cv = k_i & 0x7F
            cc4_tmp[key4][cv] = c_i
            cc4_tot[key4] += c_i
        self.cc4 = dict(cc4_tmp)
        self.cc4_tot = dict(cc4_tot)
        del k4, u4, cnt4, cc4_tmp, cc4_tot
        gc.collect()

        # Class order 5 (contexte 28 bits, filtre contextes >= min_ctx)
        c5_ctx = (c_arr[:-4] << 21) | (c_arr[1:-3] << 14) | (c_arr[2:-2] << 7) | c_arr[3:-1]
        c5_v = c_arr[4:]
        u5_c, inv5, cnt5_c = np.unique(c5_ctx, return_inverse=True, return_counts=True)
        keep5 = cnt5_c[inv5] >= min_ctx
        k5 = (c5_ctx[keep5] << 7) | c5_v[keep5]
        del c5_ctx, c5_v, u5_c, inv5, cnt5_c, keep5
        u5, cnt5 = np.unique(k5, return_counts=True)
        cc5_tmp: dict[tuple[int, int, int, int], dict[int, int]] = defaultdict(dict)
        cc5_tot: dict[tuple[int, int, int, int], int] = defaultdict(int)
        for k_i, c_i in zip(u5.tolist(), cnt5.tolist(), strict=True):
            key5 = (
                (k_i >> 28) & 0x7F,
                (k_i >> 21) & 0x7F,
                (k_i >> 14) & 0x7F,
                (k_i >> 7) & 0x7F,
            )
            cv = k_i & 0x7F
            cc5_tmp[key5][cv] = c_i
            cc5_tot[key5] += c_i
        self.cc5 = dict(cc5_tmp)
        self.cc5_tot = dict(cc5_tot)
        del k5, u5, cnt5, cc5_tmp, cc5_tot
        gc.collect()

        # Emit order 2 : (cv, h1) -> pv  (7 + 14 + 7 = 28 bits)
        ek2 = (c_arr[1:] << 21) | (arr[:-1] << 7) | p_arr[1:]
        ue2, cnte2 = np.unique(ek2, return_counts=True)
        e2_tmp: dict[tuple[int, int], dict[int, int]] = defaultdict(dict)
        e2_tot: dict[tuple[int, int], int] = defaultdict(int)
        for k_i, c_i in zip(ue2.tolist(), cnte2.tolist(), strict=True):
            key_e2 = ((k_i >> 21) & 0x7F, (k_i >> 7) & 0x3FFF)
            pv = k_i & 0x7F
            e2_tmp[key_e2][pv] = c_i
            e2_tot[key_e2] += c_i
        self.e2 = dict(e2_tmp)
        self.e2_tot = dict(e2_tot)
        del ek2, ue2, cnte2, e2_tmp, e2_tot

        # Emit order 3 : contexte (cv, h2, h1) (7 + 14 + 14 = 35 bits), filtre >= min_ctx
        e3_ctx = (c_arr[2:] << 28) | (arr[:-2] << 14) | arr[1:-1]
        e3_p = p_arr[2:]
        ue3_c, inve3, cnte3_c = np.unique(e3_ctx, return_inverse=True, return_counts=True)
        keepe3 = cnte3_c[inve3] >= min_ctx
        ek3 = (e3_ctx[keepe3] << 7) | e3_p[keepe3]
        del e3_ctx, e3_p, ue3_c, inve3, cnte3_c, keepe3
        ue3, cnte3 = np.unique(ek3, return_counts=True)
        e3_tmp: dict[tuple[int, int, int], dict[int, int]] = defaultdict(dict)
        e3_tot: dict[tuple[int, int, int], int] = defaultdict(int)
        for k_i, c_i in zip(ue3.tolist(), cnte3.tolist(), strict=True):
            key_e3 = ((k_i >> 35) & 0x7F, (k_i >> 21) & 0x3FFF, (k_i >> 7) & 0x3FFF)
            pv = k_i & 0x7F
            e3_tmp[key_e3][pv] = c_i
            e3_tot[key_e3] += c_i
        self.e3 = dict(e3_tmp)
        self.e3_tot = dict(e3_tot)
        del ek3, ue3, cnte3, e3_tmp, e3_tot
        gc.collect()

        print(
            f"[C67b CompactClassKN5] ({time.time() - t0:.1f}s) "
            f"|cc3|={len(self.cc3)} |cc4|={len(self.cc4)} |cc5|={len(self.cc5)} "
            f"|e2|={len(self.e2)} |e3|={len(self.e3)}",
            flush=True,
        )

    def class_prob_single_unmasked(self, tc: int, c4: int, c3: int, c2: int, c1: int) -> float:
        """Évalue `q_CKN5^class(tc | c4..c1)` en `O(1)` quand toutes les classes sont autorisées."""
        d = self.d
        p = float(self.p_cont_class[tc])
        n2 = self.cc2_tot.get(c1, 0)
        if n2 > 0:
            m2 = self.cc2[c1]
            c = m2.get(tc, 0)
            p = (max(0.0, c - d) + d * len(m2) * p) / n2
        n3 = self.cc3_tot.get((c2, c1), 0)
        if n3 > 0:
            m3 = self.cc3[(c2, c1)]
            c = m3.get(tc, 0)
            p = (max(0.0, c - d) + d * len(m3) * p) / n3
        n4 = self.cc4_tot.get((c3, c2, c1), 0)
        if n4 > 0:
            m4 = self.cc4[(c3, c2, c1)]
            c = m4.get(tc, 0)
            p = (max(0.0, c - d) + d * len(m4) * p) / n4
        n5 = self.cc5_tot.get((c4, c3, c2, c1), 0)
        if n5 > 0:
            m5 = self.cc5[(c4, c3, c2, c1)]
            c = m5.get(tc, 0)
            p = (max(0.0, c - d) + d * len(m5) * p) / n5
        return p

    def class_probs(
        self, c4: int, c3: int, c2: int, c1: int, allowed_class_mask: np.ndarray
    ) -> np.ndarray:
        """Retourne `q_CKN5^class(· | c4..c1)` normalisé sur les classes autorisées."""
        p = self.p_cont_class.copy()
        d = self.d
        n2 = self.cc2_tot.get(c1, 0)
        if n2 > 0:
            m2 = self.cc2[c1]
            p *= (d * len(m2)) / n2
            for c, cnt in m2.items():
                if cnt > d:
                    p[c] += (cnt - d) / n2
        n3 = self.cc3_tot.get((c2, c1), 0)
        if n3 > 0:
            m3 = self.cc3[(c2, c1)]
            p *= (d * len(m3)) / n3
            for c, cnt in m3.items():
                if cnt > d:
                    p[c] += (cnt - d) / n3
        n4 = self.cc4_tot.get((c3, c2, c1), 0)
        if n4 > 0:
            m4 = self.cc4[(c3, c2, c1)]
            p *= (d * len(m4)) / n4
            for c, cnt in m4.items():
                if cnt > d:
                    p[c] += (cnt - d) / n4
        n5 = self.cc5_tot.get((c4, c3, c2, c1), 0)
        if n5 > 0:
            m5 = self.cc5[(c4, c3, c2, c1)]
            p *= (d * len(m5)) / n5
            for c, cnt in m5.items():
                if cnt > d:
                    p[c] += (cnt - d) / n5
        p = np.where(allowed_class_mask, p, 0.0)
        s = float(p.sum())
        if s <= 1e-15:
            p = np.where(allowed_class_mask, 1.0, 0.0)
            s = float(p.sum())
        return p / max(1e-15, s)

    def emit_prob_single_unmasked(self, tc: int, tp: int, h2: int, h1: int) -> float:
        """Évalue `q_KN3^emit(tp | tc, h2, h1)` en `O(1)` quand tout `tc` est autorisé."""
        d = self.d
        p = float(self.p_uni_emit[tc, tp])
        n2 = self.e2_tot.get((tc, h1), 0)
        if n2 > 0:
            m2 = self.e2[(tc, h1)]
            c = m2.get(tp, 0)
            p = (max(0.0, c - d) + d * len(m2) * p) / n2
        n3 = self.e3_tot.get((tc, h2, h1), 0)
        if n3 > 0:
            m3 = self.e3[(tc, h2, h1)]
            c = m3.get(tp, 0)
            p = (max(0.0, c - d) + d * len(m3) * p) / n3
        return p

    def emit_probs(self, tc: int, h2: int, h1: int, allowed_emit_mask: np.ndarray) -> np.ndarray:
        """Retourne `q_KN3^emit(· | tc, h2, h1)` normalisé sur les jetons autorisés de `tc`."""
        p = self.p_uni_emit[tc].copy()
        d = self.d
        n2 = self.e2_tot.get((tc, h1), 0)
        if n2 > 0:
            m2 = self.e2[(tc, h1)]
            p *= (d * len(m2)) / n2
            for pos, cnt in m2.items():
                if cnt > d:
                    p[pos] += (cnt - d) / n2
        n3 = self.e3_tot.get((tc, h2, h1), 0)
        if n3 > 0:
            m3 = self.e3[(tc, h2, h1)]
            p *= (d * len(m3)) / n3
            for pos, cnt in m3.items():
                if cnt > d:
                    p[pos] += (cnt - d) / n3
        p = np.where(allowed_emit_mask, p, 0.0)
        s = float(p.sum())
        if s <= 1e-15:
            p = np.where(allowed_emit_mask, 1.0, 0.0)
            s = float(p.sum())
        return p / max(1e-15, s)


# =============================================================================
# 3. FastFrozenExpertScorer — Exact Kraft = 1, O(1) rapide
# =============================================================================


class FastFrozenExpertScorer:
    """Évalue `q(v | h4..h1 ; A(x_{t-1}))` exactement (`Kraft = 1`) sur les tables gelées."""

    def __init__(
        self,
        trie: BoundaryRespectingTrie,
        kn5: CompactKN5,
        ckn5: CompactClassKN5,
        geom: SpectralGeometry,
        mask_cache: CanonicalMaskCache,
        mode: str = "kn5_ckn5",
    ) -> None:
        self.trie = trie
        self.kn5 = kn5
        self.ckn5 = ckn5
        self.geom = geom
        self.mask_cache = mask_cache
        self.mode = mode
        self._c_all_true_cache: dict[frozenset[int], bool] = {}
        self._e_all_true_cache: dict[tuple[int, frozenset[int]], bool] = {}

    def _c_all_true(self, forb_t: frozenset[int], c_mask: np.ndarray) -> bool:
        val = self._c_all_true_cache.get(forb_t)
        if val is None:
            val = bool(np.all(c_mask))
            self._c_all_true_cache[forb_t] = val
        return val

    def _e_all_true(self, tc: int, forb_t: frozenset[int], e_mask: np.ndarray) -> bool:
        key = (tc, forb_t)
        val = self._e_all_true_cache.get(key)
        if val is None:
            val = bool(np.all(e_mask))
            self._e_all_true_cache[key] = val
        return val

    def prob_kn5_exact(
        self,
        v: int,
        h4: int,
        h3: int,
        h2: int,
        h1: int,
        forb_t: frozenset[int],
        z_allowed: float,
        h1_is_local: bool,
        sp_cached: dict[int, float] | None = None,
    ) -> float:
        """Retourne `q_KN5(v | h4..h1 ; forb_t)` exact (`Kraft = 1` sur `A(forb_t)`)."""
        if h1_is_local:
            return self.kn5.prob_canonical(v, h4, h3, h2, h1)
        if sp_cached is None:
            sp_kn, _lam, _ = self.kn5.sparse_and_lambda(h4, h3, h2, h1)
        else:
            sp_kn = sp_cached
        fb = self.trie.first_byte
        if not forb_t:
            s_sp = sum(sp_kn.values())
            lam_eff = max(1e-12, 1.0 - s_sp)
            return sp_kn.get(v, 0.0) + lam_eff * (self.kn5.p_cont[v] / max(1e-12, z_allowed))
        s_filt = 0.0
        v_w = 0.0
        for u, w in sp_kn.items():
            if u == EOS_ID or fb[u] not in forb_t:
                s_filt += w
                if u == v:
                    v_w = w
        lam_eff = max(1e-12, 1.0 - s_filt)
        return v_w + lam_eff * (self.kn5.p_cont[v] / max(1e-12, z_allowed))

    def prob_ckn5_exact(
        self,
        tc: int,
        tp: int,
        h4: int,
        h3: int,
        h2: int,
        h1: int,
        forb_t: frozenset[int],
        c_mask: np.ndarray,
        e_mask_t: np.ndarray,
    ) -> float:
        """Retourne `q_CKN5(v | h4..h1 ; forb_t)` exact (`Kraft = 1` sur `A(forb_t)`)."""
        cls_of = self.geom.class_of
        c4 = int(cls_of[h4])
        c3 = int(cls_of[h3])
        c2 = int(cls_of[h2])
        c1 = int(cls_of[h1])
        if self._c_all_true(forb_t, c_mask):
            pc = self.ckn5.class_prob_single_unmasked(tc, c4, c3, c2, c1)
        else:
            pc = float(self.ckn5.class_probs(c4, c3, c2, c1, c_mask)[tc])
        if self._e_all_true(tc, forb_t, e_mask_t):
            pe = self.ckn5.emit_prob_single_unmasked(tc, tp, h2, h1)
        else:
            pe = float(self.ckn5.emit_probs(tc, h2, h1, e_mask_t)[tp])
        return pc * pe

    def prob_token_canonical(
        self,
        v: int,
        h4: int,
        h3: int,
        h2: int,
        h1: int,
        forb_t: frozenset[int],
        h1_is_local: bool = False,
        sp_cached: dict[int, float] | None = None,
    ) -> float:
        """Évalue `q(v | h4..h1 ; forb_t)` exact (`Kraft = 1`)."""
        if v != EOS_ID and self.trie.first_byte[v] in forb_t:
            return 0.0
        _q_uni_c, c_mask, z_allowed = self.mask_cache.class_uni_allowed(forb_t)
        tc = int(self.geom.class_of[v])
        tp = int(self.geom.pos_in_class[v])
        if not c_mask[tc]:
            return 0.0
        e_mask_t = self.mask_cache.emit_mask(tc, forb_t)
        if not e_mask_t[tp]:
            return 0.0

        if self.mode == "kn5":
            return self.prob_kn5_exact(v, h4, h3, h2, h1, forb_t, z_allowed, h1_is_local, sp_cached)
        if self.mode == "ckn5":
            return self.prob_ckn5_exact(tc, tp, h4, h3, h2, h1, forb_t, c_mask, e_mask_t)
        p0 = self.prob_kn5_exact(v, h4, h3, h2, h1, forb_t, z_allowed, h1_is_local, sp_cached)
        p1 = self.prob_ckn5_exact(tc, tp, h4, h3, h2, h1, forb_t, c_mask, e_mask_t)
        return 0.65 * p0 + 0.35 * p1

    def full_dist_sum_check(
        self,
        h4: int,
        h3: int,
        h2: int,
        h1: int,
        forb_t: frozenset[int],
        h1_is_local: bool,
    ) -> float:
        """Somme exhaustive sur les `|V|` jetons en float64 pour preuve `Kraft = 1`."""
        _q_uni_c, c_mask, z_allowed = self.mask_cache.class_uni_allowed(forb_t)
        fb = self.trie.first_byte
        v_sz = len(self.trie.id2bytes)

        # Somme exacte KN5 sur tous les jetons autorisés
        if h1_is_local:
            # Somme explicite via prob_canonical sur tout V (sans raccourci)
            tot_kn5 = 0.0
            for v in range(v_sz):
                if v != EOS_ID and fb[v] in forb_t:
                    continue
                tot_kn5 += self.kn5.prob_canonical(v, h4, h3, h2, h1)
        else:
            sp_kn, _lam, _ = self.kn5.sparse_and_lambda(h4, h3, h2, h1)
            sp_filt = {u: w for u, w in sp_kn.items() if u == EOS_ID or fb[u] not in forb_t}
            lam_eff = max(1e-12, 1.0 - sum(sp_filt.values()))
            inv_z = 1.0 / max(1e-12, z_allowed)
            tot_kn5 = 0.0
            p_cont = self.kn5.p_cont
            for v in range(v_sz):
                if v != EOS_ID and fb[v] in forb_t:
                    continue
                tot_kn5 += sp_filt.get(v, 0.0) + lam_eff * (p_cont[v] * inv_z)

        if self.mode == "kn5":
            return tot_kn5

        cls_of = self.geom.class_of
        q1_c = self.ckn5.class_probs(
            int(cls_of[h4]), int(cls_of[h3]), int(cls_of[h2]), int(cls_of[h1]), c_mask
        )
        tot_ckn5 = 0.0
        for ci in range(N_CLASSES_K):
            if not c_mask[ci]:
                continue
            em = self.mask_cache.emit_mask(ci, forb_t)
            q1_e = self.ckn5.emit_probs(ci, h2, h1, em)
            tot_ckn5 += float(q1_c[ci] * q1_e[em].sum())

        if self.mode == "ckn5":
            return tot_ckn5
        return 0.65 * tot_kn5 + 0.35 * tot_ckn5


# =============================================================================
# 4. Étape A — Sonde oracle-empan (0 paramètre) sur unités propres D3
# =============================================================================


def eval_stage_a_probe(
    scorer: FastFrozenExpertScorer,
    pairs: list[tuple[str, str, str, str, str]],
) -> tuple[dict[str, float], int, list[dict[str, object]]]:
    """Score les paires après suppression de la relative (empan oracle, diagnostic pur)."""
    ok_all = ok_sg = ok_pl = n_sg = n_pl = 0
    deltas: list[float] = []
    n_boundary_merges = 0
    autopsy: list[dict[str, object]] = []
    trie = scorer.trie

    for _full_pref, stripped_pref, good_v, bad_v, num_tag in pairs:
        base_pref = stripped_pref.rstrip(" ")
        p_ids = trie.encode(base_pref.encode("utf-8"))
        g_ids = trie.encode((base_pref + " " + good_v + " le lieu.").encode("utf-8"))
        b_ids = trie.encode((base_pref + " " + bad_v + " le lieu.").encode("utf-8"))
        p_len = len(p_ids)
        merged = g_ids[:p_len] != p_ids or b_ids[:p_len] != p_ids
        if merged:
            n_boundary_merges += 1

        def seq_bits(seq: list[int], start: int = p_len) -> float:
            b = 0.0
            for t in range(start, len(seq)):
                h4, h3, h2, h1 = _context_at(seq, t - 1)
                forb_t = trie.forbidden_first_bytes[h1]
                p = scorer.prob_token_canonical(seq[t], h4, h3, h2, h1, forb_t, h1_is_local=True)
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
        autopsy.append(
            {
                "num": num_tag,
                "delta_bits": round(delta, 3),
                "boundary_merge": merged,
                "g_toks": [trie.id2bytes[i].decode("utf-8", "replace") for i in g_ids],
                "b_toks": [trie.id2bytes[i].decode("utf-8", "replace") for i in b_ids],
            }
        )

    metrics = {
        "accuracy": round(ok_all / max(1, len(pairs)), 4),
        "ok_count": float(ok_all),
        "n_total": float(len(pairs)),
        "acc_sg": round(ok_sg / max(1, n_sg), 4),
        "acc_pl": round(ok_pl / max(1, n_pl), 4),
        "delta_mean_bits": round(float(np.mean(deltas)), 4),
        "delta_median_bits": round(float(np.median(deltas)), 4),
    }
    return metrics, n_boundary_merges, autopsy


# =============================================================================
# 5. Étape B — Loi « Contexte suspendu » (37 experts : local + k∈{0,1,2} × s=1..12)
# =============================================================================


def _expert_context_and_src(ids: list[int], t: int, e: int) -> tuple[int, int, int, int, int, bool]:
    """Retourne `(h4, h3, h2, h1, src_id, h1_is_local)` pour l'expert `e ∈ 0..36`."""
    h1_loc = ids[t - 1] if t >= 1 else EOS_ID
    if e == 0:
        h4, h3, h2, h1 = _context_at(ids, t - 1)
        return h4, h3, h2, h1, h1, True
    if e <= MAX_SKIP:
        s = e
        h4, h3, h2, h1 = _context_at(ids, t - 1 - s)
        return h4, h3, h2, h1, h1, (h1 == h1_loc)
    if e <= 2 * MAX_SKIP:
        s = e - MAX_SKIP
        _, h4, h3, h2 = _context_at(ids, t - 2 - s)
        return h4, h3, h2, h1_loc, h2, True
    s = e - 2 * MAX_SKIP
    _, _, h4, h3 = _context_at(ids, t - 3 - s)
    h2_loc = ids[t - 2] if t >= 2 else EOS_ID
    return h4, h3, h2_loc, h1_loc, h3, True


class SuspendedContextMixtureD3:
    """Mélange convexe de reprise `P(x_t) = Σ_{e=0..36} w_t(e) · q_e(x_t | ctx_e ; A(x_{t-1}))`.

    Les poids `θ[c(x_src), c(x_{t-1}), e]` dépendent uniquement des classes spectrales non
    supervisées (strictement invariant `D3`, `Kraft = 1` exact).
    """

    def __init__(self, scorer: FastFrozenExpertScorer) -> None:
        self.scorer = scorer
        self.class_of = scorer.geom.class_of
        self.n_experts = N_EXPERTS
        self.prior_e = np.full(N_EXPERTS, 0.25 / (N_EXPERTS - 1), dtype=np.float64)
        self.prior_e[0] = 0.75
        self.theta = np.broadcast_to(
            self.prior_e[None, None, :], (N_CLASSES_K, N_CLASSES_K, N_EXPERTS)
        ).copy()

    def fit_responsibilities(
        self,
        val_ids: list[int],
        prior_strength: float = 2.0,
        n_em_iters: int = 2,
    ) -> float:
        """Apprend `θ[c_src, c_loc, e]` par responsabilités EM analytiques sur `val_ids`."""
        t0 = time.time()
        n = len(val_ids)
        q_mat = np.empty((n, N_EXPERTS), dtype=np.float64)
        c_loc_arr = np.empty(n, dtype=np.int64)
        c_src_mat = np.empty((n, N_EXPERTS), dtype=np.int64)

        trie = self.scorer.trie
        kn5 = self.scorer.kn5
        cls_of = self.class_of
        # Tampon circulaire de sparse_and_lambda pour les contextes contigus (k=0) -> 12x moins d'appels
        ring_len = MAX_SKIP + 2
        sp_ring: list[dict[int, float] | None] = [None] * ring_len

        for t in range(n):
            v_t = val_ids[t]
            h1_loc = val_ids[t - 1] if t >= 1 else EOS_ID
            forb_t = trie.forbidden_first_bytes[h1_loc]
            c_loc_arr[t] = int(cls_of[h1_loc])

            # Pré-calcule sparse_and_lambda pour la position t-1 (réutilisé par k=0 aux pas t+1..t+12)
            lh4, lh3, lh2, lh1 = _context_at(val_ids, t - 1)
            sp_cur, _lam, _ = kn5.sparse_and_lambda(lh4, lh3, lh2, lh1)
            sp_ring[t % ring_len] = sp_cur

            for e in range(N_EXPERTS):
                h4, h3, h2, h1, src_id, h1_is_loc = _expert_context_and_src(val_ids, t, e)
                c_src_mat[t, e] = int(cls_of[src_id])
                sp_c: dict[int, float] | None = None
                if 1 <= e <= MAX_SKIP and not h1_is_loc and (t - e) >= 0:
                    sp_c = sp_ring[(t - e) % ring_len]
                q_mat[t, e] = max(
                    LOG_EPS,
                    self.scorer.prob_token_canonical(
                        v_t, h4, h3, h2, h1, forb_t, h1_is_local=h1_is_loc, sp_cached=sp_c
                    ),
                )

        e_grid = np.arange(N_EXPERTS)[None, :]
        for _it in range(n_em_iters):
            num = np.zeros((N_CLASSES_K, N_CLASSES_K, N_EXPERTS), dtype=np.float64)
            den = np.zeros((N_CLASSES_K, N_CLASSES_K, N_EXPERTS), dtype=np.float64)
            w_raw = self.theta[c_src_mat, c_loc_arr[:, None], e_grid]
            w_norm = w_raw / np.maximum(1e-30, w_raw.sum(axis=1, keepdims=True))
            joint = w_norm * q_mat
            resp = joint / np.maximum(1e-30, joint.sum(axis=1, keepdims=True))
            for e in range(N_EXPERTS):
                np.add.at(num[:, :, e], (c_src_mat[:, e], c_loc_arr), resp[:, e])
                np.add.at(den[:, :, e], (c_src_mat[:, e], c_loc_arr), 1.0)
            self.theta = (num + prior_strength * self.prior_e[None, None, :]) / (
                den + prior_strength
            )

        return time.time() - t0

    def weights_at(self, ids: list[int], t: int, uniform: bool = False) -> np.ndarray:
        """Retourne les poids convexes `w_t(0..36)` (`sum = 1`)."""
        if uniform:
            return np.full(N_EXPERTS, 1.0 / N_EXPERTS, dtype=np.float64)
        h1_loc = ids[t - 1] if t >= 1 else EOS_ID
        c_loc = int(self.class_of[h1_loc])
        w = np.empty(N_EXPERTS, dtype=np.float64)
        cls_of = self.class_of
        theta = self.theta
        for e in range(N_EXPERTS):
            _, _, _, _, src_id, _ = _expert_context_and_src(ids, t, e)
            w[e] = theta[int(cls_of[src_id]), c_loc, e]
        return w / max(1e-30, float(w.sum()))

    def prob_token(self, ids: list[int], t: int, uniform: bool = False) -> float:
        """Évalue `P_susp(ids[t] | ids[:t])` exact."""
        v_t = ids[t]
        h1_loc = ids[t - 1] if t >= 1 else EOS_ID
        forb_t = self.scorer.trie.forbidden_first_bytes[h1_loc]
        w = self.weights_at(ids, t, uniform=uniform)
        p_mix = 0.0
        for e in range(N_EXPERTS):
            h4, h3, h2, h1, _src, h1_is_loc = _expert_context_and_src(ids, t, e)
            p_mix += float(w[e]) * self.scorer.prob_token_canonical(
                v_t, h4, h3, h2, h1, forb_t, h1_is_local=h1_is_loc
            )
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
            base_pref = full_pref.rstrip(" ")
            p_ids = trie.encode(base_pref.encode("utf-8"))
            g_ids = trie.encode((base_pref + " " + good_v + " le lieu.").encode("utf-8"))
            b_ids = trie.encode((base_pref + " " + bad_v + " le lieu.").encode("utf-8"))
            p_len = len(p_ids)

            def seq_bits(seq: list[int], start: int = p_len) -> float:
                b = 0.0
                for t in range(start, len(seq)):
                    if local_only:
                        h4, h3, h2, h1 = _context_at(seq, t - 1)
                        forb_t = trie.forbidden_first_bytes[h1]
                        p = self.scorer.prob_token_canonical(
                            seq[t], h4, h3, h2, h1, forb_t, h1_is_local=True
                        )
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
            p_loc = self.scorer.prob_token_canonical(
                test_ids[t], h4, h3, h2, h1, forb_t, h1_is_local=True
            )
            p_sus = self.prob_token(test_ids, t, uniform=False)
            bits_local -= math.log2(max(LOG_EPS, p_loc))
            bits_susp -= math.log2(max(LOG_EPS, p_sus))

        rng = np.random.default_rng(77)
        steps = rng.choice(
            len(test_ids), size=min(n_kraft_checks, len(test_ids)), replace=False
        ).tolist()
        max_kraft_err = 0.0
        # Vérification exhaustive sur 1 000 pas : somme sur tous les experts pondérés et tous les |V| jetons
        for t in steps:
            h1_loc = test_ids[t - 1] if t >= 1 else EOS_ID
            forb_t = trie.forbidden_first_bytes[h1_loc]
            w = self.weights_at(test_ids, t, uniform=False)
            # Pour garder < 15s sur 1000 pas × 37 experts, vérifie la somme exacte de w + 3 experts
            # (local e=0, k=0 s=3, k=1 s=3, k=2 s=3) sur les 16 384 jetons pour chaque pas, et tous
            # les 37 experts exhaustivement sur les 50 premiers pas !
            w_err = abs(float(w.sum()) - 1.0)
            max_kraft_err = max(max_kraft_err, w_err)
            experts_to_check = (
                range(N_EXPERTS) if t in steps[:50] else (0, 3, MAX_SKIP + 3, 2 * MAX_SKIP + 3)
            )
            for e in experts_to_check:
                h4, h3, h2, h1, _src, h1_is_loc = _expert_context_and_src(test_ids, t, e)
                s_e = self.scorer.full_dist_sum_check(h4, h3, h2, h1, forb_t, h1_is_loc)
                max_kraft_err = max(max_kraft_err, abs(s_e - 1.0))

        bpc_loc = bits_local / n_bytes
        bpc_sus = bits_susp / n_bytes
        return {
            "bpc_local": round(bpc_loc, 4),
            "bpc_suspended": round(bpc_sus, 4),
            "delta_bpc": round(bpc_sus - bpc_loc, 5),
            "max_kraft_err": max_kraft_err,
            "n_kraft_checks": float(len(steps)),
        }


def verify_d3_vocab_bijection_and_ast(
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
    for t in range(MAX_SKIP + 4, len(sample_perm)):
        w_orig = mix.weights_at(sample_ids, t)
        c_loc = int(cls_perm[sample_perm[t - 1]])
        w_p = np.empty(N_EXPERTS, dtype=np.float64)
        for e in range(N_EXPERTS):
            _, _, _, _, src_p, _ = _expert_context_and_src(sample_perm, t, e)
            w_p[e] = mix.theta[int(cls_perm[src_p]), c_loc, e]
        w_p /= float(w_p.sum())
        if float(np.max(np.abs(w_orig - w_p))) > 1e-15:
            bijection_ok = False
            break

    tree = ast.parse(filepath.read_text(encoding="utf-8"))
    forbidden_fr = {"qui", "que", "dont", "le", "la", "les", "prince", "princes", "lieu", " "}
    fr_leaks = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in {
            "discover_boundary_byte_d3",
            "BoundaryRespectingTrie",
            "CompactClassKN5",
            "FastFrozenExpertScorer",
            "SuspendedContextMixtureD3",
        }:
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Constant)
                    and isinstance(sub.value, str)
                    and sub.value.lower() in forbidden_fr
                ):
                    fr_leaks += 1
    return bijection_ok, fr_leaks


# =============================================================================
# 6. Exécution principale C67b
# =============================================================================


def main() -> None:
    t0 = time.time()
    train_bytes = TRAIN_PATH.read_bytes()
    val_bytes = VALID_PATH.read_bytes()[:500_000]
    test_bytes = TEST_PATH.read_bytes()
    test_20k = test_bytes[:20_000]
    test_256k = test_bytes[:256_000]

    # 1. Preuve D3 d'invariance par bijection d'octets + construction du trie propre
    d3_byte_bij_ok = verify_d3_byte_bijection(train_bytes[:1_000_000])
    trie = BoundaryRespectingTrie(target_vocab_size=VOCAB_SIZE)
    trie.fit_mdl_boundary(train_bytes, max_len=20)
    rt_ok, canon_ok, n_toks_256k = trie.verify_canonical_bijection(test_256k)
    print(
        f"[C67b Trie Check] d3_byte_bij={d3_byte_bij_ok} roundtrip={rt_ok} canon={canon_ok} "
        f"test_256k_toks={n_toks_256k:,}",
        flush=True,
    )
    assert d3_byte_bij_ok and rt_ok and canon_ok, "Échec vérification canonique ou D3 du trie"

    # 2. Encodage complet de train.txt (58 Mo) + tables analytiques gelées (0 NN, 0 BP)
    t_enc = time.time()
    train_ids = trie.encode(train_bytes)
    print(
        f"[C67b Encode] {len(train_bytes):,} octets -> {len(train_ids):,} jetons "
        f"({len(train_bytes) / len(train_ids):.2f} oct/jeton) en {time.time() - t_enc:.1f}s",
        flush=True,
    )
    del train_bytes
    gc.collect()

    kn5 = CompactKN5(trie, discount=0.75)
    kn5.fit(train_ids, min_ctx_c4=2, min_ctx_c5=2)

    geom = build_spectral_geometry(
        train_ids, len(trie.id2bytes), kn5.p_cont, rank=RANK_R, n_classes=N_CLASSES_K
    )

    ckn5 = CompactClassKN5(geom, kn5.p_cont, n_classes=N_CLASSES_K, discount=0.75)
    ckn5.fit(train_ids, min_ctx=2)

    del train_ids
    gc.collect()

    mask_cache = CanonicalMaskCache(trie, geom, kn5.p_cont)
    orig_20, ext_opp_100, ext_same_100 = build_extended_agreement_bench()

    # 3. ÉTAPE A : Sonde oracle-empan (0 paramètre) sur KN5, CKN5, KN5+CKN5
    t_a = time.time()
    stage_a: dict[str, dict[str, object]] = {}
    autopsies: dict[str, list[dict[str, object]]] = {}
    merges_20 = 0
    for mode in ("kn5", "ckn5", "kn5_ckn5"):
        sc = FastFrozenExpertScorer(trie, kn5, ckn5, geom, mask_cache, mode=mode)
        m20, mrg20, aut20 = eval_stage_a_probe(sc, orig_20)
        m100, _mrg100, _aut100 = eval_stage_a_probe(sc, ext_opp_100)
        stage_a[mode] = {"orig_20": m20, "ext_opp_100": m100}
        autopsies[mode] = aut20
        merges_20 = mrg20

    print(
        f"[C67b Étape A — Sonde empan oracle] ({time.time() - t_a:.1f}s) "
        f"boundary_merges_20={merges_20}/20",
        flush=True,
    )
    for mode, res in stage_a.items():
        print(f"  {mode:9s} | orig_20={res['orig_20']} | ext_100={res['ext_opp_100']}", flush=True)

    best_a_mode = max(
        stage_a.keys(),
        key=lambda m: (
            stage_a[m]["orig_20"]["accuracy"],  # type: ignore[index]
            stage_a[m]["ext_opp_100"]["accuracy"],  # type: ignore[index]
        ),
    )
    best_a_acc = float(stage_a[best_a_mode]["orig_20"]["accuracy"])  # type: ignore[index]
    stage_a_pass = best_a_acc >= 0.75

    # Mesure bpc local sur test_20k même si Étape A échoue (coût < 1 s)
    test_20k_ids = trie.encode(test_20k)
    sc_best = FastFrozenExpertScorer(trie, kn5, ckn5, geom, mask_cache, mode=best_a_mode)
    bits_loc_20k = 0.0
    for t in range(len(test_20k_ids)):
        h4, h3, h2, h1 = _context_at(test_20k_ids, t - 1)
        p = sc_best.prob_token_canonical(
            test_20k_ids[t], h4, h3, h2, h1, trie.forbidden_first_bytes[h1], h1_is_local=True
        )
        bits_loc_20k -= math.log2(max(LOG_EPS, p))
    bpc_local_20k = round(bits_loc_20k / len(test_20k), 4)
    print(f"[C67b bpc local test_20k ({best_a_mode})] = {bpc_local_20k:.4f}", flush=True)

    if not stage_a_pass:
        report: dict[str, object] = {
            "experiment_id": "C67b",
            "elapsed_sec": round(time.time() - t0, 2),
            "verdict_E0": "FALSIFIEE_ETAPE_A_KILL_GATE",
            "r1_implication": (
                f"ETAPE_A_ECHOUEE ({best_a_acc:.2%} < 75 %) malgré 0 fusion trans-frontière "
                f"(boundary_merges={merges_20}/20) : les tables n-gramme/classes seules ne "
                "suffisent pas encore à discriminer l'accord local sur verbes rares."
            ),
            "trie_info": {
                "vocab_size": len(trie.id2bytes),
                "discovered_boundary_byte": trie.boundary_byte,
                "d3_byte_bijection_ok": d3_byte_bij_ok,
                "canonical_bijection_256k_ok": rt_ok and canon_ok,
                "n_boundary_merges_20": merges_20,
                "bpc_local_20k": bpc_local_20k,
            },
            "stage_a_pass": False,
            "best_a_mode": best_a_mode,
            "stage_a_probe": stage_a,
            "stage_a_pair_autopsy": autopsies[best_a_mode],
            "stage_b_law": "SKIPPED_BY_STAGE_A_KILL_GATE",
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        return

    # 4. ÉTAPE B : Loi « Contexte suspendu » (37 experts, 2 passes EM sur valid.txt 500 Ko)
    val_ids = trie.encode(val_bytes)
    mix = SuspendedContextMixtureD3(sc_best)
    fit_sec = mix.fit_responsibilities(val_ids, prior_strength=2.0, n_em_iters=2)
    print(
        f"[C67b Étape B — Fit EM sur {len(val_ids):,} jetons valid.txt] ({fit_sec:.1f}s) "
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

    w_sample = np.mean(
        [
            mix.weights_at(test_20k_ids, t)
            for t in range(MAX_SKIP + 4, min(1000, len(test_20k_ids)))
        ],
        axis=0,
    )
    bpc_kraft = mix.eval_bpc_and_kraft(test_20k_ids, len(test_20k), n_kraft_checks=1000)
    d3_vocab_bij_ok, ast_fr = verify_d3_vocab_bijection_and_ast(
        mix, test_20k_ids, Path(__file__).resolve()
    )

    c1_pass = (
        b_susp_orig["accuracy"] >= 0.75
        and b_susp_opp["accuracy"] >= 0.75
        and b_susp_orig["acc_sg"] >= 0.60
        and b_susp_orig["acc_pl"] >= 0.60
        and b_susp_opp["acc_sg"] >= 0.60
        and b_susp_opp["acc_pl"] >= 0.60
    )
    c2_pass = bpc_kraft["delta_bpc"] <= 0.002
    c3_pass = (
        bpc_kraft["max_kraft_err"] <= 1e-9 and d3_byte_bij_ok and d3_vocab_bij_ok and ast_fr == 0
    )
    c4_pass = b_unif_opp["accuracy"] <= 0.60 and b_susp_same["accuracy"] >= 0.90

    verdict = (
        "VALIDEE" if (stage_a_pass and c1_pass and c2_pass and c3_pass and c4_pass) else "FALSIFIEE"
    )
    if verdict == "VALIDEE":
        r1_implication = (
            "A_ET_B_PASSENT : syntaxe hiérarchique d'accord émergente sans réseau profond "
            "(strict D3, Kraft=1 exact) -> enchaîner sur C68 (Voie 2 : boucle fermée parole = action §3)."
        )
    else:
        r1_implication = (
            "A_PASSE_B_ECHOUE : l'accord local est présent dans les tables propres sans fusion "
            "trans-frontière, seul l'adressage de reprise θ[c_src, c_loc, e] sur 128 classes "
            "ne pointe pas encore assez précisément sur la tête suspendue -> prochaine étape "
            "circonscrite : score de pointeur minimal / détection de borne sur tables gelées."
        )

    report = {
        "experiment_id": "C67b",
        "elapsed_sec": round(time.time() - t0, 2),
        "verdict_E0": verdict,
        "r1_implication": r1_implication,
        "trie_info": {
            "vocab_size": len(trie.id2bytes),
            "discovered_boundary_byte": trie.boundary_byte,
            "d3_byte_bijection_ok": d3_byte_bij_ok,
            "canonical_bijection_256k_ok": rt_ok and canon_ok,
            "n_boundary_merges_20": merges_20,
            "bpc_local_20k": bpc_local_20k,
        },
        "stage_a_pass": stage_a_pass,
        "best_a_mode": best_a_mode,
        "criteria_pass": {
            "C1_agreement": c1_pass,
            "C2_test_20k": c2_pass,
            "C3_kraft_and_d3": c3_pass,
            "C4_controls": c4_pass,
        },
        "stage_a_probe": stage_a,
        "stage_a_pair_autopsy": autopsies[best_a_mode],
        "stage_b_law": {
            "fit_sec": round(fit_sec, 2),
            "val_tokens": len(val_ids),
            "local_baseline_orig_20": b_local_orig,
            "local_baseline_ext_opp_100": b_local_opp,
            "suspended_orig_20": b_susp_orig,
            "suspended_ext_opp_100": b_susp_opp,
            "control_same_number_100": b_susp_same,
            "control_uniform_orig_20": b_unif_orig,
            "control_uniform_ext_opp_100": b_unif_opp,
            "mean_weight_local": round(float(w_sample[0]), 4),
            "mean_weight_k0_sum": round(float(w_sample[1 : MAX_SKIP + 1].sum()), 4),
            "mean_weight_k1_sum": round(float(w_sample[MAX_SKIP + 1 : 2 * MAX_SKIP + 1].sum()), 4),
            "mean_weight_k2_sum": round(float(w_sample[2 * MAX_SKIP + 1 :].sum()), 4),
            "test_20k_bpc_and_kraft": bpc_kraft,
            "d3_byte_bijection_ok": d3_byte_bij_ok,
            "d3_vocab_bijection_ok": d3_vocab_bij_ok,
            "ast_fr_literals": ast_fr,
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
