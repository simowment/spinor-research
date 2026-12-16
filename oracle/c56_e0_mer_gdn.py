"""C56 — Tour 22 (Neon), Porte `E0` : Autopsie `E0.0` + `MER-GDN` (0-BP) sur Trie Canonique `T_V`.

Implémente littéralement `outputs/reponse_tour22_neon.md` (§2.1 & §4) sur le même Trie Préfixe-Clos
Canonique `T_V` (`|V| = 16 383`, 0 % OOV, bijection UTF-8 exacte) et le même `Engram KN5` que `C52` :
- `E0.0` : autopsie par 4 strates disjointes (`S_rep`, `S_backoff`, `S_hit`, `S_agree`) sur `test_20k`
  et `test_256k`.
- `A0` : Baseline `C52` (`Engram KN5` canonique seul, 0 param).
- `A1` : `A0` + `Cache` exponentiel (2 scalaires log-linéaires, 0-gradient).
- `A2` : `A1` + `Class-KN5` (partition spectrale déterministe `K = 128`) + `Skip-KN` (8 scalaires).
- `A3` : `A2` + `GD-fast/slow` + `EMA` analytiques pilotés par la surprisal `KN5` (14 scalaires,
  0-gradient pur).
- `A4` : `MER-GDN` complet (`A3` + tête convexe 1-couche `(W_C, A_2)` sur `phi(h_t) ∈ R^384`,
  `73 742` paramètres, optimum global unique, 0-BP).
- Contre-exemple minimal : 20 phrases d'accord sujet-verbe à travers une incise relative de nombre
  opposé (`Delta_agr = log P(bon) - log P(mauvais)`).
- Vérification `Kraft = 1` exacte (`max_err <= 1e-12`) sur 1 000 pas aléatoires de `test_20k`.

Usage :
    uv run --project oracle python -u oracle/c56_e0_mer_gdn.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.research.c52_e0_ct_trie_kn5 import (  # noqa: E402
    EOS_ID,
    TEST_PATH,
    TRAIN_PATH,
    CanonicalEngramKN5,
    CanonicalPrefixTrie,
)

OUT_PATH = ROOT / "experiments" / "research" / "results" / "c56_e0_mer_gdn.json"

RANK_R = 64
N_CLASSES_K = 128
LOG_EPS = 1e-15


# ---------------------------------------------------------------------------
# 1. Géométrie spectrale déterministe (SVD-PPMI + bissection récursive K=128)
# ---------------------------------------------------------------------------


@dataclass
class SpectralGeometry:
    """Plongements spectraux centrés sur la sphère unité et partition déterministe `K = 128`."""

    e_left: np.ndarray  # (V, r) float32
    e_right: np.ndarray  # (V, r) float32
    class_of: np.ndarray  # (V,) int64
    class_members: np.ndarray  # (K, M) int64
    pos_in_class: np.ndarray  # (V,) int64
    mu_class: np.ndarray  # (K, r) float32
    e_right_by_class: np.ndarray  # (K, M, r) float32


def build_spectral_geometry(
    train_ids: list[int],
    v_size: int,
    p_cont: list[float],
    rank: int = RANK_R,
    n_classes: int = N_CLASSES_K,
) -> SpectralGeometry:
    """Calcule la SVD-PPMI décalée (0-gradient, graine 0) et la bissection spectrale `K = 128`."""
    t0 = time.time()
    ids_arr = np.asarray(train_ids, dtype=np.int64)
    n = len(ids_arr)

    # Comptages creux C1(u, v) et C2(u, v) vectorisés via encodage 64 bits u * V + v
    def sparse_cooc(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        keys = u * v_size + v
        uniq, cnts = np.unique(keys, return_counts=True)
        mask = cnts >= 2
        uniq = uniq[mask]
        cnts = cnts[mask].astype(np.float64)
        return (uniq // v_size).astype(np.int64), (uniq % v_size).astype(np.int64), cnts

    u1, v1, c1 = sparse_cooc(ids_arr[:-1], ids_arr[1:])
    u2, v2, c2 = sparse_cooc(ids_arr[:-2], ids_arr[2:])

    # Marginaux exacts
    row1 = np.bincount(ids_arr[:-1], minlength=v_size).astype(np.float64)
    col1 = np.bincount(ids_arr[1:], minlength=v_size).astype(np.float64)
    row2 = np.bincount(ids_arr[:-2], minlength=v_size).astype(np.float64)
    col2 = np.bincount(ids_arr[2:], minlength=v_size).astype(np.float64)

    n1 = float(n - 1)
    n2 = float(n - 2)
    log2_shift = math.log(2.0)

    pmi1 = np.log((c1 * n1) / np.maximum(1.0, row1[u1] * col1[v1])) - log2_shift
    m1 = pmi1 > 0.0
    u1, v1, w1 = u1[m1], v1[m1], pmi1[m1]

    pmi2 = np.log((c2 * n2) / np.maximum(1.0, row2[u2] * col2[v2])) - log2_shift
    m2 = pmi2 > 0.0
    u2, v2, w2 = u2[m2], v2[m2], 0.5 * pmi2[m2]

    # Construction de M = PPMI_1 + 0.5 * PPMI_2 en tenseur creux PyTorch (CPU)
    rows = np.concatenate([u1, u2])
    cols = np.concatenate([v1, v2])
    vals = np.concatenate([w1, w2]).astype(np.float32)
    indices = torch.from_numpy(np.vstack([rows, cols]))
    values = torch.from_numpy(vals)
    m_sparse = torch.sparse_coo_tensor(indices, values, size=(v_size, v_size)).coalesce()
    m_sparse_t = m_sparse.transpose(0, 1).coalesce()

    # SVD randomisée déterministe (seed=0, 3 itérations de puissance, oversampling = 16)
    gen = torch.Generator().manual_seed(0)
    k_over = rank + 16
    omega = torch.randn((v_size, k_over), generator=gen, dtype=torch.float32)
    y = torch.sparse.mm(m_sparse, omega)
    q, _ = torch.linalg.qr(y)
    for _ in range(3):
        z = torch.sparse.mm(m_sparse_t, q)
        qz, _ = torch.linalg.qr(z)
        y = torch.sparse.mm(m_sparse, qz)
        q, _ = torch.linalg.qr(y)

    b_mat = torch.sparse.mm(m_sparse_t, q).T  # (k_over, V)
    u_b, s_vals, vh = torch.linalg.svd(b_mat, full_matrices=False)
    u_r = (q @ u_b)[:, :rank].numpy()
    s_r = np.maximum(1e-8, s_vals[:rank].numpy())
    v_r = vh[:rank, :].T.numpy()

    sqrt_s = np.sqrt(s_r)[None, :]
    e_l = u_r * sqrt_s
    e_r = v_r * sqrt_s

    # Centrage pondéré par q_uni (p_cont) puis normalisation L2 ligne par ligne
    w_uni = np.asarray(p_cont, dtype=np.float64)[:, None]
    e_l = e_l - (w_uni * e_l).sum(axis=0, keepdims=True)
    e_r = e_r - (w_uni * e_r).sum(axis=0, keepdims=True)

    def l2_norm_rows(mat: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        out = np.zeros_like(mat, dtype=np.float32)
        ok = norms[:, 0] > 1e-12
        out[ok] = (mat[ok] / norms[ok]).astype(np.float32)
        return out

    e_left = l2_norm_rows(e_l)
    e_right = l2_norm_rows(e_r)

    # Bissection spectrale déterministe récursive (K = 128, profondeur 7)
    joint = l2_norm_rows(np.concatenate([e_left, e_right], axis=1))
    groups: list[np.ndarray] = [np.arange(v_size, dtype=np.int64)]
    depth = int(round(math.log2(n_classes)))
    assert (1 << depth) == n_classes
    for _ in range(depth):
        next_groups: list[np.ndarray] = []
        for g in groups:
            sub = joint[g]
            centered = sub - sub.mean(axis=0, keepdims=True)
            # 1er vecteur singulier principal par itération de puissance déterministe (10 pas)
            cov = centered.T @ centered
            eigvals, eigvecs = np.linalg.eigh(cov)
            pc1 = eigvecs[:, -1]
            proj = centered @ pc1
            order = np.argsort(proj, kind="mergesort")
            mid = len(g) // 2
            next_groups.append(g[order[:mid]])
            next_groups.append(g[order[mid:]])
        groups = next_groups

    member_size = len(groups[0])
    assert all(len(g) == member_size for g in groups), "Partition déséquilibrée inattendue"
    class_of = np.empty(v_size, dtype=np.int64)
    class_members = np.empty((n_classes, member_size), dtype=np.int64)
    pos_in_class = np.empty(v_size, dtype=np.int64)
    mu_class = np.zeros((n_classes, rank), dtype=np.float32)
    p_uni_arr = np.asarray(p_cont, dtype=np.float64)

    for c_idx, g in enumerate(groups):
        class_members[c_idx] = g
        class_of[g] = c_idx
        pos_in_class[g] = np.arange(member_size, dtype=np.int64)
        wc = p_uni_arr[g]
        wc = wc / max(1e-15, float(wc.sum()))
        mu_class[c_idx] = (wc[:, None] * e_right[g]).sum(axis=0).astype(np.float32)

    e_right_by_class = e_right[class_members]  # (K, M, r)
    print(
        f"[C56] Géométrie spectrale r={rank}, K={n_classes} (|V_c|={member_size}) "
        f"construite en {time.time() - t0:.1f}s (nnz={m_sparse._nnz():,})",
        flush=True,
    )
    return SpectralGeometry(
        e_left=e_left,
        e_right=e_right,
        class_of=class_of,
        class_members=class_members,
        pos_in_class=pos_in_class,
        mu_class=mu_class,
        e_right_by_class=e_right_by_class,
    )


# ---------------------------------------------------------------------------
# 2. Opérateurs analytiques 0-gradient : CKN5, Skip-KN, Cache, GD-fast/slow
# ---------------------------------------------------------------------------


class ClassKN5Model:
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
        # KN5 sur classes
        self.cc2: dict[int, Counter[int]] = defaultdict(Counter)
        self.cc3: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
        self.cc4: dict[tuple[int, int, int], Counter[int]] = defaultdict(Counter)
        self.cc5: dict[tuple[int, int, int, int], Counter[int]] = defaultdict(Counter)
        self.cc2_tot: Counter[int] = Counter()
        self.cc3_tot: Counter[tuple[int, int]] = Counter()
        self.cc4_tot: Counter[tuple[int, int, int]] = Counter()
        self.cc5_tot: Counter[tuple[int, int, int, int]] = Counter()
        self.p_cont_class = np.full(n_classes, 1.0 / n_classes, dtype=np.float64)
        # KN3 d'émission dans la classe (c, h1) et (c, h2, h1)
        self.e2: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
        self.e3: dict[tuple[int, int, int], Counter[int]] = defaultdict(Counter)
        self.e2_tot: Counter[tuple[int, int]] = Counter()
        self.e3_tot: Counter[tuple[int, int, int]] = Counter()
        # Distribution unigramme intra-classe
        self.p_uni_emit = np.zeros_like(geom.class_members, dtype=np.float64)
        for c in range(n_classes):
            w = self.p_cont[geom.class_members[c]]
            self.p_uni_emit[c] = w / max(1e-15, float(w.sum()))

    def fit(self, ids: list[int]) -> None:
        """Apprend les comptages CKN5 + émission KN3 en une passe (0-gradient)."""
        t0 = time.time()
        class_of = self.geom.class_of
        pos_in_class = self.geom.pos_in_class
        c_eos = int(class_of[EOS_ID])
        c4 = c3 = c2 = c1 = c_eos
        h2 = h1 = EOS_ID
        cont_prev = np.zeros(self.n_classes, dtype=np.int64)
        seen_bi: set[tuple[int, int]] = set()

        for v in ids:
            cv = int(class_of[v])
            pv = int(pos_in_class[v])
            self.cc2[c1][cv] += 1
            self.cc2_tot[c1] += 1
            if (c1, cv) not in seen_bi:
                seen_bi.add((c1, cv))
                cont_prev[cv] += 1
            self.cc3[(c2, c1)][cv] += 1
            self.cc3_tot[(c2, c1)] += 1
            self.cc4[(c3, c2, c1)][cv] += 1
            self.cc4_tot[(c3, c2, c1)] += 1
            self.cc5[(c4, c3, c2, c1)][cv] += 1
            self.cc5_tot[(c4, c3, c2, c1)] += 1

            self.e2[(cv, h1)][pv] += 1
            self.e2_tot[(cv, h1)] += 1
            self.e3[(cv, h2, h1)][pv] += 1
            self.e3_tot[(cv, h2, h1)] += 1

            c4, c3, c2, c1 = c3, c2, c1, cv
            h2, h1 = h1, v

        tot_c = float(cont_prev.sum()) + 0.01 * self.n_classes
        self.p_cont_class = (cont_prev + 0.01) / tot_c
        self.p_cont_class /= self.p_cont_class.sum()
        print(f"[C56] Class-KN5 + Emit-KN3 appris en {time.time() - t0:.1f}s", flush=True)

    def class_probs(
        self, c4: int, c3: int, c2: int, c1: int, allowed_class_mask: np.ndarray
    ) -> np.ndarray:
        """Retourne `q_CKN5^class(c | c4..c1)` normalisé sur les classes autorisées."""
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
        if s > 0.0:
            p /= s
        else:
            p = np.where(allowed_class_mask, 1.0, 0.0)
            p /= float(p.sum())
        return p

    def emit_probs(self, c: int, h2: int, h1: int, allowed_emit_mask: np.ndarray) -> np.ndarray:
        """Retourne `q_CKN5^emit(v | c, h2, h1)` normalisé sur `V_c ∩ A(h1)`."""
        p = self.p_uni_emit[c].copy()
        p = np.where(allowed_emit_mask, p, 0.0)
        s0 = float(p.sum())
        if s0 > 0.0:
            p /= s0
        else:
            p = np.where(allowed_emit_mask, 1.0, 0.0)
            p /= float(p.sum())

        d = self.d
        n2 = self.e2_tot.get((c, h1), 0)
        if n2 > 0:
            m2 = self.e2[(c, h1)]
            p *= (d * len(m2)) / n2
            for pv, cnt in m2.items():
                if cnt > d and allowed_emit_mask[pv]:
                    p[pv] += (cnt - d) / n2
        n3 = self.e3_tot.get((c, h2, h1), 0)
        if n3 > 0:
            m3 = self.e3[(c, h2, h1)]
            p *= (d * len(m3)) / n3
            for pv, cnt in m3.items():
                if cnt > d and allowed_emit_mask[pv]:
                    p[pv] += (cnt - d) / n3

        p = np.where(allowed_emit_mask, p, 0.0)
        s = float(p.sum())
        if s > 0.0:
            p /= s
        return p


class SkipKNModel:
    """`q_Skip(v | h_t)` : moyenne exacte des skip-grammes `(h2, c(h1)) -> v` et `(h3, c(h1)) -> v`."""

    def __init__(self, geom: SpectralGeometry, discount: float = 0.75) -> None:
        self.geom = geom
        self.d = discount
        self.s2: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
        self.s2_tot: Counter[tuple[int, int]] = Counter()
        self.s3: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
        self.s3_tot: Counter[tuple[int, int]] = Counter()

    def fit(self, ids: list[int]) -> None:
        """Apprend les comptages skip en une passe (0-gradient)."""
        t0 = time.time()
        class_of = self.geom.class_of
        h3 = h2 = h1 = EOS_ID
        for v in ids:
            c1 = int(class_of[h1])
            self.s2[(h2, c1)][v] += 1
            self.s2_tot[(h2, c1)] += 1
            self.s3[(h3, c1)][v] += 1
            self.s3_tot[(h3, c1)] += 1
            h3, h2, h1 = h2, h1, v
        print(f"[C56] Skip-KN appris en {time.time() - t0:.1f}s", flush=True)

    def sparse_and_lambda(
        self, h3: int, h2: int, h1: int, c1: int, forb: frozenset[int], first_byte: list[int]
    ) -> tuple[dict[int, float], float]:
        """Retourne `(sparse_contrib, lam_base)` tel que `q_Skip(v) = sparse[v] + lam_base * p_uni_A(v)`."""
        sparse: dict[int, float] = {}
        lam_total = 0.0
        d = self.d

        for table, tot_table, key in (
            (self.s2, self.s2_tot, (h2, c1)),
            (self.s3, self.s3_tot, (h3, c1)),
        ):
            n = tot_table.get(key, 0)
            if n == 0:
                lam_total += 0.5
                continue
            m = table[key]
            # Filtre les tokens éventuellement interdits par A(h1) et renormalise exactement
            valid_mass = 0.0
            valid_items: list[tuple[int, float]] = []
            for v, cnt in m.items():
                if v != EOS_ID and first_byte[v] in forb:
                    continue
                if cnt > d:
                    val = (cnt - d) / n
                    valid_items.append((v, val))
                    valid_mass += val
            lam_part = max(0.0, 1.0 - valid_mass)
            lam_total += 0.5 * lam_part
            for v, val in valid_items:
                sparse[v] = sparse.get(v, 0.0) + 0.5 * val

        return sparse, lam_total


# ---------------------------------------------------------------------------
# 3. Extraction exacte des décompositions (class, emit) & dynamique Gated Delta
# ---------------------------------------------------------------------------


def kn5_sparse_and_lambda(
    kn5: CanonicalEngramKN5, h4: int, h3: int, h2: int, h1: int
) -> tuple[dict[int, float], float]:
    """Forme creuse exacte de `CanonicalEngramKN5` : `q_KN5(v) = sparse[v] + lam * p_uni_A(v)`."""
    d = kn5.d
    sparse: dict[int, float] = {}
    lam = 1.0

    # Ordre 2..5 (tous les tokens observés sur L(V) sont déjà dans A(h1)!)
    levels: list[tuple[int, Counter[int] | None]] = [
        (kn5.c2_tot.get(h1, 0), kn5.c2.get(h1)),
        (kn5.c3_tot.get((h2, h1), 0), kn5.c3.get((h2, h1))),
        (kn5.c4_tot.get((h3, h2, h1), 0), kn5.c4.get((h3, h2, h1))),
        (kn5.c5_tot.get((h4, h3, h2, h1), 0), kn5.c5.get((h4, h3, h2, h1))),
    ]
    for n_tot, counter in levels:
        if n_tot > 0 and counter is not None:
            factor = (d * len(counter)) / n_tot
            lam *= factor
            if sparse:
                for k in list(sparse.keys()):
                    sparse[k] *= factor
            for v, cnt in counter.items():
                if cnt > d:
                    sparse[v] = sparse.get(v, 0.0) + (cnt - d) / n_tot

    return sparse, lam


class CanonicalMaskCache:
    """Précalcule en `O(1)` les masses `p_cont` par classe et les masques d'émission sur `A(h1)`."""

    def __init__(
        self,
        trie: CanonicalPrefixTrie,
        geom: SpectralGeometry,
        p_cont: list[float],
    ) -> None:
        self.trie = trie
        self.geom = geom
        self.p_cont = np.asarray(p_cont, dtype=np.float64)
        self.first_byte_arr = np.asarray(trie.first_byte, dtype=np.int64)
        self.class_first_bytes = self.first_byte_arr[geom.class_members]  # (K, M)
        self.p_cont_by_class = self.p_cont[geom.class_members]  # (K, M)
        self.q_uni_class_full = self.p_cont_by_class.sum(axis=1)  # (K,)
        self.q_uni_class_by_byte = np.zeros((256, N_CLASSES_K), dtype=np.float64)
        for v in range(1, len(p_cont)):
            b = trie.first_byte[v]
            self.q_uni_class_by_byte[b, geom.class_of[v]] += p_cont[v]
        # Cache par frozenset[int] d'octets interdits (peu d'ensembles distincts!)
        self._cache: dict[frozenset[int], tuple[np.ndarray, np.ndarray, float]] = {}

    def class_uni_allowed(self, forb: frozenset[int]) -> tuple[np.ndarray, np.ndarray, float]:
        """Retourne `(q_uni_class_norm, allowed_class_mask, z_allowed)` pour un `forb` donné."""
        hit = self._cache.get(forb)
        if hit is not None:
            return hit
        if not forb:
            q_c = self.q_uni_class_full.copy()
            z = float(q_c.sum())
            res = (q_c / z, q_c > 0.0, z)
            self._cache[forb] = res
            return res
        q_c = self.q_uni_class_full.copy()
        for b in forb:
            q_c -= self.q_uni_class_by_byte[b]
        q_c = np.maximum(0.0, q_c)
        z = float(q_c.sum())
        res = (q_c / max(1e-15, z), q_c > 0.0, z)
        self._cache[forb] = res
        return res

    def emit_mask(self, c: int, forb: frozenset[int]) -> np.ndarray:
        """Masque booléen `(M,)` des membres de `V_c ∩ A(h1)`."""
        if not forb:
            return np.ones(self.geom.class_members.shape[1], dtype=bool)
        fb = self.class_first_bytes[c]
        mask = np.ones_like(fb, dtype=bool)
        for b in forb:
            mask &= fb != b
        return mask


@dataclass
class ExtractedSplit:
    """Features causales exactes extraites en une passe pour `A0..A4`."""

    log_q_class: np.ndarray  # (T, 4, K) float32
    gd_dot_class: np.ndarray  # (T, 3, K) float32
    class_mask: np.ndarray  # (T, K) bool
    target_class: np.ndarray  # (T,) int64

    log_q_emit: np.ndarray  # (T, 4, M) float32
    gd_dot_emit: np.ndarray  # (T, 3, M) float32
    emit_mask: np.ndarray  # (T, M) bool
    target_pos: np.ndarray  # (T,) int64

    phi: np.ndarray  # (T, 6*r) float32 (uniquement si keep_phi=True)
    kn5_bits: np.ndarray  # (T,) float64
    kn5_order: np.ndarray  # (T,) int8 (ordre effectif 1..5 utilisé)


def sparse_to_class_emit(
    sparse: dict[int, float],
    lam: float,
    q_uni_c_norm: np.ndarray,
    z_allowed: float,
    mask_cache: CanonicalMaskCache,
    geom: SpectralGeometry,
    target_c: int,
    emit_mask: np.ndarray,
    forb: frozenset[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Convertit exactement `(sparse, lam)` en `(q_class[K], q_emit[M])` sur `A(h1)`."""
    q_c = lam * q_uni_c_norm.copy()
    if sparse:
        class_of = geom.class_of
        for v, val in sparse.items():
            q_c[class_of[v]] += val
    # Émission dans la classe cible target_c
    q_e = (lam / max(1e-15, z_allowed)) * mask_cache.p_cont_by_class[target_c].copy()
    if sparse:
        pos_in_class = geom.pos_in_class
        class_of = geom.class_of
        for v, val in sparse.items():
            if class_of[v] == target_c:
                q_e[pos_in_class[v]] += val
    q_e = np.where(emit_mask, q_e, 0.0)
    s_e = float(q_e.sum())
    if s_e > 0.0:
        q_e /= s_e
    else:
        q_e = np.where(emit_mask, 1.0, 0.0)
        q_e /= float(q_e.sum())
    return q_c, q_e


def extract_split_features(
    ids: list[int],
    trie: CanonicalPrefixTrie,
    kn5: CanonicalEngramKN5,
    ckn5: ClassKN5Model,
    skip_kn: SkipKNModel,
    geom: SpectralGeometry,
    mask_cache: CanonicalMaskCache,
    s_mean: float,
    s_std: float,
    keep_phi: bool = True,
) -> ExtractedSplit:
    """Passe causale unique extrayant `KN5`, `CKN5`, `Skip-KN`, `Cache`, `GD-fast/slow`, `EMA`."""
    t_len = len(ids)
    k_cls = N_CLASSES_K
    m_mem = geom.class_members.shape[1]
    r_dim = geom.e_left.shape[1]

    log_q_class = np.full((t_len, 4, k_cls), -1e9, dtype=np.float32)
    gd_dot_class = np.zeros((t_len, 3, k_cls), dtype=np.float32)
    class_mask = np.zeros((t_len, k_cls), dtype=bool)
    target_class = np.empty(t_len, dtype=np.int64)

    log_q_emit = np.full((t_len, 4, m_mem), -1e9, dtype=np.float32)
    gd_dot_emit = np.zeros((t_len, 3, m_mem), dtype=np.float32)
    emit_mask = np.zeros((t_len, m_mem), dtype=bool)
    target_pos = np.empty(t_len, dtype=np.int64)

    phi = np.empty((t_len, 6 * r_dim), dtype=np.float32) if keep_phi else np.empty((0, 0), np.float32)
    kn5_bits = np.empty(t_len, dtype=np.float64)
    kn5_order = np.empty(t_len, dtype=np.int8)

    # États causaux
    h4 = h3 = h2 = h1 = EOS_ID
    c_eos = int(geom.class_of[EOS_ID])
    c4 = c3 = c2 = c1 = c_eos

    # Cache exponentiel (alpha_c = exp(-1/64), eps = 1e-5)
    alpha_cache = math.exp(-1.0 / 64.0)
    eps_cache = 1e-5
    cache_weights: dict[int, float] = {}
    cache_sum = 0.0

    # États Gated Delta analytiques + EMA thématique
    s_fast = np.zeros((r_dim, r_dim), dtype=np.float32)
    s_slow = np.zeros((r_dim, r_dim), dtype=np.float32)
    e_bar = np.zeros(r_dim, dtype=np.float32)
    alpha_fast = np.float32(0.85)
    alpha_slow = np.float32(0.985)
    alpha_top = np.float32(0.97)
    one_minus_top = np.float32(0.03)

    e_left = geom.e_left
    e_right = geom.e_right
    mu_class = geom.mu_class
    e_right_by_class = geom.e_right_by_class
    class_of = geom.class_of
    pos_in_class = geom.pos_in_class
    first_byte = trie.first_byte
    forbidden_first = trie.forbidden_first_bytes

    for t, v_tgt in enumerate(ids):
        forb = forbidden_first[h1]
        q_uni_c, c_mask, z_allowed = mask_cache.class_uni_allowed(forb)
        tc = int(class_of[v_tgt])
        tp = int(pos_in_class[v_tgt])
        e_mask = mask_cache.emit_mask(tc, forb)

        class_mask[t] = c_mask
        target_class[t] = tc
        emit_mask[t] = e_mask
        target_pos[t] = tp

        # 0. KN5 canonique exact
        sp_kn, lam_kn = kn5_sparse_and_lambda(kn5, h4, h3, h2, h1)
        q0_c, q0_e = sparse_to_class_emit(
            sp_kn, lam_kn, q_uni_c, z_allowed, mask_cache, geom, tc, e_mask, forb
        )
        p_kn_exact = float(q0_c[tc] * q0_e[tp])
        bits_t = -math.log2(max(LOG_EPS, p_kn_exact))
        kn5_bits[t] = bits_t

        # Ordre effectif KN5 pour l'autopsie E0.0
        if kn5.c5_tot.get((h4, h3, h2, h1), 0) > 0:
            kn5_order[t] = 5
        elif kn5.c4_tot.get((h3, h2, h1), 0) > 0:
            kn5_order[t] = 4
        elif kn5.c3_tot.get((h2, h1), 0) > 0:
            kn5_order[t] = 3
        elif kn5.c2_tot.get(h1, 0) > 0:
            kn5_order[t] = 2
        else:
            kn5_order[t] = 1

        # 1. Class-KN5 + Emit-KN3
        q1_c = ckn5.class_probs(c4, c3, c2, c1, c_mask)
        q1_e = ckn5.emit_probs(tc, h2, h1, e_mask)

        # 2. Skip-KN
        sp_sk, lam_sk = skip_kn.sparse_and_lambda(h3, h2, h1, c1, forb, first_byte)
        q2_c, q2_e = sparse_to_class_emit(
            sp_sk, lam_sk, q_uni_c, z_allowed, mask_cache, geom, tc, e_mask, forb
        )

        # 3. Cache exponentiel (filtré sur A(h1) avec plancher eps_cache * q_uni_A)
        if cache_sum > 1e-12:
            valid_c_sum = 0.0
            sp_ca: dict[int, float] = {}
            for u, w in cache_weights.items():
                if u != EOS_ID and first_byte[u] in forb:
                    continue
                valid_c_sum += w
                sp_ca[u] = w
            if valid_c_sum > 1e-12:
                inv_s = (1.0 - eps_cache) / valid_c_sum
                for u in list(sp_ca.keys()):
                    sp_ca[u] *= inv_s
                q3_c, q3_e = sparse_to_class_emit(
                    sp_ca, eps_cache, q_uni_c, z_allowed, mask_cache, geom, tc, e_mask, forb
                )
            else:
                q3_c, q3_e = q_uni_c, mask_cache.p_cont_by_class[tc].copy()
                q3_e = np.where(e_mask, q3_e, 0.0)
                q3_e /= max(1e-15, float(q3_e.sum()))
        else:
            q3_c = q_uni_c
            q3_e = np.where(e_mask, mask_cache.p_cont_by_class[tc], 0.0)
            q3_e /= max(1e-15, float(q3_e.sum()))

        # Stockage log-probabilités (avec -1e9 sur les entrées interdites)
        for idx_m, qc in enumerate((q0_c, q1_c, q2_c, q3_c)):
            log_q_class[t, idx_m] = np.where(c_mask, np.log(np.maximum(LOG_EPS, qc)), -1e9)
        for idx_m, qe in enumerate((q0_e, q1_e, q2_e, q3_e)):
            log_q_emit[t, idx_m] = np.where(e_mask, np.log(np.maximum(LOG_EPS, qe)), -1e9)

        # 4. Lecture Gated Delta (avant mise à jour)
        u1 = e_left[h1]
        u2 = e_left[h2]
        y_fast = s_fast @ u1
        y_slow = s_slow @ u1

        gd_dot_class[t, 0] = mu_class @ y_fast
        gd_dot_class[t, 1] = mu_class @ y_slow
        gd_dot_class[t, 2] = mu_class @ e_bar

        er_c = e_right_by_class[tc]  # (M, r)
        gd_dot_emit[t, 0] = er_c @ y_fast
        gd_dot_emit[t, 1] = er_c @ y_slow
        gd_dot_emit[t, 2] = er_c @ e_bar

        if keep_phi:
            phi[t, 0:r_dim] = u1
            phi[t, r_dim : 2 * r_dim] = u2
            phi[t, 2 * r_dim : 3 * r_dim] = y_fast
            phi[t, 3 * r_dim : 4 * r_dim] = y_slow
            phi[t, 4 * r_dim : 5 * r_dim] = u1 * u2
            phi[t, 5 * r_dim : 6 * r_dim] = u1 * e_bar

        # --- Mise à jour causale après observation de v_tgt ---
        # Porte surprisal KN5
        z_s = (bits_t - s_mean) / max(1e-6, s_std)
        z_s = max(-20.0, min(20.0, z_s))
        beta_t = np.float32(1.0 / (1.0 + math.exp(-z_s)))
        v_vec = e_right[v_tgt]
        # Forme exacte préservant ||I - beta q q^T||_2 <= 1 (§4)
        s_fast *= alpha_fast
        s_fast += np.outer(beta_t * (v_vec - alpha_fast * y_fast), u1)
        s_slow *= alpha_slow
        s_slow += np.outer(beta_t * (v_vec - alpha_slow * y_slow), u1)
        e_bar = alpha_top * e_bar + (one_minus_top * beta_t) * v_vec

        # Mise à jour Cache exponentiel (support élagué < 1e-6 * total)
        if cache_weights:
            cache_sum *= alpha_cache
            thresh = 1e-6 * max(1.0, cache_sum)
            to_del: list[int] = []
            for u in cache_weights:
                nw = cache_weights[u] * alpha_cache
                if nw < thresh:
                    to_del.append(u)
                    cache_sum -= nw
                else:
                    cache_weights[u] = nw
            for u in to_del:
                del cache_weights[u]
        add_w = 1.0 - alpha_cache
        cache_weights[v_tgt] = cache_weights.get(v_tgt, 0.0) + add_w
        cache_sum += add_w

        # Décalage historique
        h4, h3, h2, h1 = h3, h2, h1, v_tgt
        c4, c3, c2, c1 = c3, c2, c1, tc

    return ExtractedSplit(
        log_q_class=log_q_class,
        gd_dot_class=gd_dot_class,
        class_mask=class_mask,
        target_class=target_class,
        log_q_emit=log_q_emit,
        gd_dot_emit=gd_dot_emit,
        emit_mask=emit_mask,
        target_pos=target_pos,
        phi=phi,
        kn5_bits=kn5_bits,
        kn5_order=kn5_order,
    )


# ---------------------------------------------------------------------------
# 4. Optimisation convexe exacte (A1..A3 L-BFGS, A4 tête convexe 1-couche 0-BP)
# ---------------------------------------------------------------------------


def build_feature_tensors(split: ExtractedSplit) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatène `[log_q (4), gd_dot (3)]` en `(T, 7, K/M)` float32."""
    x_cls = torch.from_numpy(np.concatenate([split.log_q_class, split.gd_dot_class], axis=1))
    x_emt = torch.from_numpy(np.concatenate([split.log_q_emit, split.gd_dot_emit], axis=1))
    return x_cls, x_emt


def fit_scalar_gammas(
    val_split: ExtractedSplit,
    active_indices: list[int],
    l2: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Optimisation convexe exacte (L-BFGS) des scalaires `gamma^(1)` et `gamma^(2)` sur `val_20k`."""
    x_cls, x_emt = build_feature_tensors(val_split)
    c_mask = torch.from_numpy(val_split.class_mask)
    e_mask = torch.from_numpy(val_split.emit_mask)
    y_cls = torch.from_numpy(val_split.target_class)
    y_emt = torch.from_numpy(val_split.target_pos)

    def opt_one(x_all: torch.Tensor, mask: torch.Tensor, y: torch.Tensor) -> np.ndarray:
        x_sub = x_all[:, active_indices, :]  # (T, F, C)
        g = torch.zeros(len(active_indices), dtype=torch.float32)
        if 0 in active_indices:
            g[active_indices.index(0)] = 1.0
        g = g.clone().detach().requires_grad_(True)
        opt = torch.optim.LBFGS([g], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            opt.zero_grad()
            logits = torch.einsum("tfc,f->tc", x_sub, g)
            logits = logits.masked_fill(~mask, -1e9)
            loss = F.cross_entropy(logits, y) + l2 * (g * g).sum()
            loss.backward()
            return loss

        opt.step(closure)
        full = np.zeros(7, dtype=np.float32)
        g_np = g.detach().numpy()
        for i, idx in enumerate(active_indices):
            full[idx] = g_np[i]
        return full

    return opt_one(x_cls, c_mask, y_cls), opt_one(x_emt, e_mask, y_emt)


def eval_split_bpc(
    split: ExtractedSplit,
    n_bytes: int,
    g1: np.ndarray,
    g2: np.ndarray,
    w_c: np.ndarray | None = None,
    a_2: np.ndarray | None = None,
    e_right_by_class: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Évalue le bpc exact et retourne les bits par token sur un split."""
    t_len = len(split.target_class)
    g1_t = torch.from_numpy(g1.astype(np.float32))
    g2_t = torch.from_numpy(g2.astype(np.float32))
    w_c_t = torch.from_numpy(w_c.astype(np.float32)) if w_c is not None else None
    a_2_t = torch.from_numpy(a_2.astype(np.float32)) if a_2 is not None else None
    er_t = torch.from_numpy(e_right_by_class.astype(np.float32)) if e_right_by_class is not None else None

    bits_out = np.empty(t_len, dtype=np.float64)
    bs = 4096
    with torch.no_grad():
        for i in range(0, t_len, bs):
            j = min(t_len, i + bs)
            xc = torch.from_numpy(
                np.concatenate([split.log_q_class[i:j], split.gd_dot_class[i:j]], axis=1)
            )
            xe = torch.from_numpy(
                np.concatenate([split.log_q_emit[i:j], split.gd_dot_emit[i:j]], axis=1)
            )
            cm = torch.from_numpy(split.class_mask[i:j])
            em = torch.from_numpy(split.emit_mask[i:j])
            yc = torch.from_numpy(split.target_class[i:j])
            ye = torch.from_numpy(split.target_pos[i:j])

            l1 = torch.einsum("tfc,f->tc", xc, g1_t)
            l2 = torch.einsum("tfm,f->tm", xe, g2_t)
            if w_c_t is not None and a_2_t is not None and er_t is not None:
                ph = torch.from_numpy(split.phi[i:j])  # (B, D)
                l1 = l1 + ph @ w_c_t.T  # (B, K)
                proj = ph @ a_2_t  # (B, r)
                er_batch = er_t[yc]  # (B, M, r)
                l2 = l2 + torch.einsum("bmr,br->bm", er_batch, proj)

            l1 = l1.masked_fill(~cm, -1e9)
            l2 = l2.masked_fill(~em, -1e9)
            nll1 = F.cross_entropy(l1, yc, reduction="none")
            nll2 = F.cross_entropy(l2, ye, reduction="none")
            bits_out[i:j] = ((nll1 + nll2) / math.log(2.0)).numpy()

    return float(bits_out.sum() / n_bytes), bits_out


def fit_convex_a4(
    train_split: ExtractedSplit,
    val_split: ExtractedSplit,
    val_bytes: int,
    g1_init: np.ndarray,
    g2_init: np.ndarray,
    e_right_by_class: np.ndarray,
    l2_reg: float = 1e-4,
    epochs: int = 8,
    batch_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Optimisation convexe 1-couche (0-BP) de `(g1, g2, W_C, A_2)` avec sélection sur `val_20k`."""
    t0 = time.time()
    d_dim = train_split.phi.shape[1]
    r_dim = e_right_by_class.shape[2]

    g1 = torch.tensor(g1_init, dtype=torch.float32, requires_grad=True)
    g2 = torch.tensor(g2_init, dtype=torch.float32, requires_grad=True)
    w_c = torch.zeros((N_CLASSES_K, d_dim), dtype=torch.float32, requires_grad=True)
    a_2 = torch.zeros((d_dim, r_dim), dtype=torch.float32, requires_grad=True)

    er_t = torch.from_numpy(e_right_by_class.astype(np.float32))
    opt = torch.optim.AdamW([g1, g2, w_c, a_2], lr=3e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t_len = len(train_split.target_class)
    rng = np.random.default_rng(0)

    best_val, _ = eval_split_bpc(
        val_split, val_bytes, g1_init, g2_init, w_c.detach().numpy(), a_2.detach().numpy(), e_right_by_class
    )
    best_state = (
        g1.detach().numpy().copy(),
        g2.detach().numpy().copy(),
        w_c.detach().numpy().copy(),
        a_2.detach().numpy().copy(),
    )

    for ep in range(1, epochs + 1):
        perm = rng.permutation(t_len)
        for i in range(0, t_len, batch_size):
            idx = perm[i : i + batch_size]
            xc = torch.from_numpy(
                np.concatenate([train_split.log_q_class[idx], train_split.gd_dot_class[idx]], axis=1)
            )
            xe = torch.from_numpy(
                np.concatenate([train_split.log_q_emit[idx], train_split.gd_dot_emit[idx]], axis=1)
            )
            cm = torch.from_numpy(train_split.class_mask[idx])
            em = torch.from_numpy(train_split.emit_mask[idx])
            yc = torch.from_numpy(train_split.target_class[idx])
            ye = torch.from_numpy(train_split.target_pos[idx])
            ph = torch.from_numpy(train_split.phi[idx])

            opt.zero_grad()
            l1 = torch.einsum("tfc,f->tc", xc, g1) + ph @ w_c.T
            l1 = l1.masked_fill(~cm, -1e9)
            proj = ph @ a_2
            l2 = torch.einsum("tfm,f->tm", xe, g2) + torch.einsum("bmr,br->bm", er_t[yc], proj)
            l2 = l2.masked_fill(~em, -1e9)

            loss = (
                F.cross_entropy(l1, yc)
                + F.cross_entropy(l2, ye)
                + 0.5 * l2_reg * ((w_c * w_c).sum() + (a_2 * a_2).sum())
            )
            loss.backward()
            opt.step()
        sched.step()

        val_bpc, _ = eval_split_bpc(
            val_split,
            val_bytes,
            g1.detach().numpy(),
            g2.detach().numpy(),
            w_c.detach().numpy(),
            a_2.detach().numpy(),
            e_right_by_class,
        )
        if val_bpc < best_val:
            best_val = val_bpc
            best_state = (
                g1.detach().numpy().copy(),
                g2.detach().numpy().copy(),
                w_c.detach().numpy().copy(),
                a_2.detach().numpy().copy(),
            )
        print(f"  [A4 ep {ep}/{epochs}] val_20k={val_bpc:.4f} (best={best_val:.4f})", flush=True)

    print(f"[C56] Tête convexe A4 (73 742 params, 0-BP) entraînée en {time.time() - t0:.1f}s", flush=True)
    return best_state


# ---------------------------------------------------------------------------
# 5. Vérification Kraft = 1 exacte sur 1 000 pas aléatoires (float64)
# ---------------------------------------------------------------------------


def verify_kraft_mer_gdn(
    ids: list[int],
    trie: CanonicalPrefixTrie,
    kn5: CanonicalEngramKN5,
    ckn5: ClassKN5Model,
    skip_kn: SkipKNModel,
    geom: SpectralGeometry,
    mask_cache: CanonicalMaskCache,
    s_mean: float,
    s_std: float,
    g1: np.ndarray,
    g2: np.ndarray,
    w_c: np.ndarray,
    a_2: np.ndarray,
    n_checks: int = 1000,
) -> dict[str, float]:
    """Vérifie `max_t |sum_{v in V U {EOS}} P_theta(v | h_t) - 1|` en `float64` sur 1 000 pas."""
    rng = np.random.default_rng(42)
    check_steps = set(rng.choice(len(ids), size=min(n_checks, len(ids)), replace=False).tolist())

    h4 = h3 = h2 = h1 = EOS_ID
    c_eos = int(geom.class_of[EOS_ID])
    c4 = c3 = c2 = c1 = c_eos
    alpha_cache = math.exp(-1.0 / 64.0)
    eps_cache = 1e-5
    cache_weights: dict[int, float] = {}
    cache_sum = 0.0
    r_dim = geom.e_left.shape[1]
    s_fast = np.zeros((r_dim, r_dim), dtype=np.float32)
    s_slow = np.zeros((r_dim, r_dim), dtype=np.float32)
    e_bar = np.zeros(r_dim, dtype=np.float32)

    g1_64 = g1.astype(np.float64)
    g2_64 = g2.astype(np.float64)
    w_c_64 = w_c.astype(np.float64)
    a_2_64 = a_2.astype(np.float64)
    mu_64 = geom.mu_class.astype(np.float64)
    er_by_c_64 = geom.e_right_by_class.astype(np.float64)

    max_err = 0.0
    max_forb_mass = 0.0

    for t, v_tgt in enumerate(ids):
        forb = trie.forbidden_first_bytes[h1]
        q_uni_c, c_mask, z_allowed = mask_cache.class_uni_allowed(forb)
        u1 = geom.e_left[h1]
        u2 = geom.e_left[h2]
        y_fast = s_fast @ u1
        y_slow = s_slow @ u1

        sp_kn, lam_kn = kn5_sparse_and_lambda(kn5, h4, h3, h2, h1)
        tc = int(geom.class_of[v_tgt])
        tp = int(geom.pos_in_class[v_tgt])
        e_mask_t = mask_cache.emit_mask(tc, forb)
        q0_c, q0_e = sparse_to_class_emit(
            sp_kn, lam_kn, q_uni_c, z_allowed, mask_cache, geom, tc, e_mask_t, forb
        )
        bits_t = -math.log2(max(LOG_EPS, float(q0_c[tc] * q0_e[tp])))

        if t in check_steps:
            # Somme exhaustive sur les 128 classes x 128 tokens = 16 384 tokens!
            q1_c = ckn5.class_probs(c4, c3, c2, c1, c_mask)
            sp_sk, lam_sk = skip_kn.sparse_and_lambda(h3, h2, h1, c1, forb, trie.first_byte)
            q2_c, _ = sparse_to_class_emit(
                sp_sk, lam_sk, q_uni_c, z_allowed, mask_cache, geom, tc, e_mask_t, forb
            )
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

            phi_t = np.concatenate([u1, u2, y_fast, y_slow, u1 * u2, u1 * e_bar]).astype(np.float64)
            l1 = (
                g1_64[0] * np.log(np.maximum(LOG_EPS, q0_c))
                + g1_64[1] * np.log(np.maximum(LOG_EPS, q1_c))
                + g1_64[2] * np.log(np.maximum(LOG_EPS, q2_c))
                + g1_64[3] * np.log(np.maximum(LOG_EPS, q3_c))
                + g1_64[4] * (mu_64 @ y_fast.astype(np.float64))
                + g1_64[5] * (mu_64 @ y_slow.astype(np.float64))
                + g1_64[6] * (mu_64 @ e_bar.astype(np.float64))
                + w_c_64 @ phi_t
            )
            l1 = np.where(c_mask, l1, -1e30)
            l1 -= l1.max()
            p_cls = np.where(c_mask, np.exp(l1), 0.0)
            p_cls /= p_cls.sum()

            proj = phi_t @ a_2_64
            yf64 = y_fast.astype(np.float64)
            ys64 = y_slow.astype(np.float64)
            eb64 = e_bar.astype(np.float64)

            total_prob = 0.0
            for c_idx in range(N_CLASSES_K):
                if not c_mask[c_idx]:
                    continue
                em = mask_cache.emit_mask(c_idx, forb)
                _, qe0 = sparse_to_class_emit(
                    sp_kn, lam_kn, q_uni_c, z_allowed, mask_cache, geom, c_idx, em, forb
                )
                qe1 = ckn5.emit_probs(c_idx, h2, h1, em)
                _, qe2 = sparse_to_class_emit(
                    sp_sk, lam_sk, q_uni_c, z_allowed, mask_cache, geom, c_idx, em, forb
                )
                if cache_sum > 1e-12 and sp_ca:
                    _, qe3 = sparse_to_class_emit(
                        sp_ca, eps_cache, q_uni_c, z_allowed, mask_cache, geom, c_idx, em, forb
                    )
                else:
                    qe3 = np.where(em, mask_cache.p_cont_by_class[c_idx], 0.0)
                    qe3 /= max(1e-15, float(qe3.sum()))

                er_c = er_by_c_64[c_idx]
                l2 = (
                    g2_64[0] * np.log(np.maximum(LOG_EPS, qe0))
                    + g2_64[1] * np.log(np.maximum(LOG_EPS, qe1))
                    + g2_64[2] * np.log(np.maximum(LOG_EPS, qe2))
                    + g2_64[3] * np.log(np.maximum(LOG_EPS, qe3))
                    + g2_64[4] * (er_c @ yf64)
                    + g2_64[5] * (er_c @ ys64)
                    + g2_64[6] * (er_c @ eb64)
                    + er_c @ proj
                )
                l2 = np.where(em, l2, -1e30)
                l2 -= l2.max()
                p_em = np.where(em, np.exp(l2), 0.0)
                p_em /= p_em.sum()
                max_forb_mass = max(max_forb_mass, float(p_em[~em].sum()) if (~em).any() else 0.0)
                total_prob += float(p_cls[c_idx]) * float(p_em.sum())

            max_err = max(max_err, abs(total_prob - 1.0))

        # Mise à jour causale
        z_s = max(-20.0, min(20.0, (bits_t - s_mean) / max(1e-6, s_std)))
        beta_t = np.float32(1.0 / (1.0 + math.exp(-z_s)))
        v_vec = geom.e_right[v_tgt]
        s_fast *= np.float32(0.85)
        s_fast += np.outer(beta_t * (v_vec - np.float32(0.85) * y_fast), u1)
        s_slow *= np.float32(0.985)
        s_slow += np.outer(beta_t * (v_vec - np.float32(0.985) * y_slow), u1)
        e_bar = np.float32(0.97) * e_bar + (np.float32(0.03) * beta_t) * v_vec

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

    return {"n_checks": float(len(check_steps)), "max_kraft_err": max_err, "max_forb_mass": max_forb_mass}


# ---------------------------------------------------------------------------
# 6. E0.0 Autopsie par 4 strates & Contre-exemple minimal (20 phrases accord)
# ---------------------------------------------------------------------------


def compute_strata_autopsy(
    ids: list[int],
    n_bytes: int,
    trie: CanonicalPrefixTrie,
    token_freq: Counter[int],
    kn5_bits: np.ndarray,
    kn5_order: np.ndarray,
    model_bits: dict[str, np.ndarray],
) -> dict[str, object]:
    """Décompose les gains en bpc sur les 4 strates (`S_rep`, `S_backoff`, `S_hit`, `S_agree`)."""
    t_len = len(ids)
    low_forms = [trie.id2bytes[v].lower() for v in ids]
    s_rep = np.zeros(t_len, dtype=bool)
    for t in range(t_len):
        lo = max(0, t - 256)
        hi = max(0, t - 4)
        recent = set(low_forms[max(0, t - 4) : t])
        if low_forms[t] not in recent and low_forms[t] in low_forms[lo:hi]:
            s_rep[t] = True

    s_backoff = (~s_rep) & (kn5_order <= 2)
    s_hit = (~s_rep) & (kn5_order >= 3)
    freq_ok = np.array([token_freq[v] > 100 for v in ids], dtype=bool)
    s_agree = (~s_rep) & (kn5_bits > 6.0) & freq_ok

    out: dict[str, object] = {}
    for name, mask in (
        ("S_rep", s_rep),
        ("S_backoff", s_backoff),
        ("S_hit", s_hit),
        ("S_agree_sub", s_agree),
    ):
        row: dict[str, float] = {
            "n_tokens": float(mask.sum()),
            "part_tokens": round(float(mask.mean()), 4),
            "A0_bpc_contrib": round(float(kn5_bits[mask].sum() / n_bytes), 4),
        }
        for mname, mbits in model_bits.items():
            row[f"delta_{mname}_bpc"] = round(float((mbits[mask] - kn5_bits[mask]).sum() / n_bytes), 4)
        out[name] = row
    return out


AGREEMENT_PAIRS: list[tuple[str, str, str]] = [
    ("Le prince qui observe les planètes lointaines ", "quitte", "quittent"),
    ("Les princes qui observent la planète lointaine ", "quittent", "quitte"),
    ("Le chercheur qui analyse les résultats complexes ", "publie", "publient"),
    ("Les chercheurs qui analysent le résultat complexe ", "publient", "publie"),
    ("La femme qui regarde les enfants joyeux ", "sourit", "sourient"),
    ("Les femmes qui regardent l'enfant joyeux ", "sourient", "sourit"),
    ("Le chien qui poursuit les chats noirs ", "court", "courent"),
    ("Les chiens qui poursuivent le chat noir ", "courent", "court"),
    ("Le ministre qui défend les projets urgents ", "parle", "parlent"),
    ("Les ministres qui défendent le projet urgent ", "parlent", "parle"),
    ("L'auteur qui écrit les romans historiques ", "voyage", "voyagent"),
    ("Les auteurs qui écrivent le roman historique ", "voyagent", "voyage"),
    ("Le joueur qui évite les défenseurs rapides ", "marque", "marquent"),
    ("Les joueurs qui évitent le défenseur rapide ", "marquent", "marque"),
    ("La voiture qui dépasse les camions lourds ", "accélère", "accélèrent"),
    ("Les voitures qui dépassent le camion lourd ", "accélèrent", "accélère"),
    ("Le médecin qui soigne les patients âgés ", "travaille", "travaillent"),
    ("Les médecins qui soignent le patient âgé ", "travaillent", "travaille"),
    ("Le professeur qui corrige les copies difficiles ", "explique", "expliquent"),
    ("Les professeurs qui corrigent la copie difficile ", "expliquent", "explique"),
]


def eval_agreement_counterexample(
    trie: CanonicalPrefixTrie,
    kn5: CanonicalEngramKN5,
    ckn5: ClassKN5Model,
    skip_kn: SkipKNModel,
    geom: SpectralGeometry,
    mask_cache: CanonicalMaskCache,
    s_mean: float,
    s_std: float,
    models: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]],
) -> dict[str, dict[str, float]]:
    """Mesure `Delta_agr = log2 P(bon) - log2 P(mauvais)` et la précision sur les 20 phrases."""
    results: dict[str, dict[str, float]] = {}
    for name, (g1, g2, wc, a2) in models.items():
        deltas: list[float] = []
        ok = 0
        for prefix, good_verb, bad_verb in AGREEMENT_PAIRS:
            p_bytes = prefix.encode("utf-8")
            g_bytes = (prefix + good_verb + " le lieu.").encode("utf-8")
            b_bytes = (prefix + bad_verb + " le lieu.").encode("utf-8")
            p_len = len(trie.encode(p_bytes))

            sp_g = extract_split_features(
                trie.encode(g_bytes), trie, kn5, ckn5, skip_kn, geom, mask_cache, s_mean, s_std, keep_phi=(wc is not None)
            )
            sp_b = extract_split_features(
                trie.encode(b_bytes), trie, kn5, ckn5, skip_kn, geom, mask_cache, s_mean, s_std, keep_phi=(wc is not None)
            )
            _, bits_g = eval_split_bpc(sp_g, len(g_bytes), g1, g2, wc, a2, geom.e_right_by_class if wc is not None else None)
            _, bits_b = eval_split_bpc(sp_b, len(b_bytes), g1, g2, wc, a2, geom.e_right_by_class if wc is not None else None)
            # log2 P(bon) - log2 P(mauvais) sur la fin de phrase après le préfixe
            delta = float(bits_b[p_len:].sum() - bits_g[p_len:].sum())
            deltas.append(delta)
            if delta > 0.0:
                ok += 1
        results[name] = {
            "accuracy_20": round(ok / len(AGREEMENT_PAIRS), 4),
            "delta_agr_mean_bits": round(float(np.mean(deltas)), 4),
            "delta_agr_median_bits": round(float(np.median(deltas)), 4),
        }
    return results


# ---------------------------------------------------------------------------
# 7. Pipeline principal C56
# ---------------------------------------------------------------------------


def main() -> None:
    t0 = time.time()
    train_bytes = TRAIN_PATH.read_bytes()
    test_all = TEST_PATH.read_bytes()

    train_kn_bytes = train_bytes[:15_000_000]
    val_20k_bytes = train_bytes[15_000_000:15_020_000]
    train_a4_bytes = train_bytes[15_020_000:17_020_000]  # 2 Mo disjoint hors-comptage KN5
    test_20k_bytes = test_all[:20_000]
    test_256k_bytes = test_all[:256_000]

    # 1. Trie canonique + Engram KN5 identiques au bit près à C52
    t_tr = time.time()
    trie = CanonicalPrefixTrie(target_vocab_size=16_384)
    trie.fit_mdl(train_bytes)
    v_size = len(trie.id2bytes)
    print(f"[C56] Trie canonique |V|={v_size - 1} construit en {time.time() - t_tr:.1f}s", flush=True)

    train_ids = trie.encode(train_kn_bytes)
    val_ids = trie.encode(val_20k_bytes)
    train_a4_ids = trie.encode(train_a4_bytes)
    test_20k_ids = trie.encode(test_20k_bytes)
    test_256k_ids = trie.encode(test_256k_bytes)
    token_freq = Counter(train_ids)

    t_kn = time.time()
    kn5 = CanonicalEngramKN5(trie, discount=0.75)
    kn5.fit(train_ids)
    print(f"[C56] Engram KN5 appris en {time.time() - t_kn:.1f}s", flush=True)

    # 2. Géométrie spectrale déterministe (0-gradient) + CKN5 + Skip-KN
    geom = build_spectral_geometry(train_ids, v_size, kn5.p_cont, rank=RANK_R, n_classes=N_CLASSES_K)
    ckn5 = ClassKN5Model(geom, kn5.p_cont, n_classes=N_CLASSES_K, discount=0.75)
    ckn5.fit(train_ids)
    skip_kn = SkipKNModel(geom, discount=0.75)
    skip_kn.fit(train_ids)
    mask_cache = CanonicalMaskCache(trie, geom, kn5.p_cont)

    # Estimation de (s_mean, s_std) sur val_20k (hors-comptage KN5)
    h4 = h3 = h2 = h1 = EOS_ID
    val_s: list[float] = []
    for v in val_ids:
        p = kn5.prob_canonical(v, h4, h3, h2, h1)
        val_s.append(-math.log2(max(LOG_EPS, p)))
        h4, h3, h2, h1 = h3, h2, h1, v
    s_mean = float(np.mean(val_s))
    s_std = float(np.std(val_s))
    print(f"[C56] Surprisal KN5 hors-comptage (val_20k) : mean={s_mean:.3f}, std={s_std:.3f}", flush=True)

    # 3. Extraction causale exacte des splits
    t_ex = time.time()
    val_split = extract_split_features(
        val_ids, trie, kn5, ckn5, skip_kn, geom, mask_cache, s_mean, s_std, keep_phi=True
    )
    test20_split = extract_split_features(
        test_20k_ids, trie, kn5, ckn5, skip_kn, geom, mask_cache, s_mean, s_std, keep_phi=True
    )
    print(
        f"[C56] Extraction val_20k ({len(val_ids)}) + test_20k ({len(test_20k_ids)}) "
        f"en {time.time() - t_ex:.1f}s",
        flush=True,
    )

    # Vérification exactitude de A0 (doit matcher C52 = 1.2794 au bit près)
    g_a0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    bpc_a0_20k, bits_a0_20k = eval_split_bpc(test20_split, len(test_20k_bytes), g_a0, g_a0)
    print(f"[C56 A0] Baseline C52 KN5 (test_20k) = {bpc_a0_20k:.4f} bpc", flush=True)

    # 4. Ablations 0-gradient (A1, A2, A3) calibrées sur val_20k
    g1_a1, g2_a1 = fit_scalar_gammas(val_split, [0, 3])
    bpc_a1_20k, bits_a1_20k = eval_split_bpc(test20_split, len(test_20k_bytes), g1_a1, g2_a1)
    print(f"[C56 A1] KN5 + Cache (test_20k) = {bpc_a1_20k:.4f} bpc", flush=True)

    g1_a2, g2_a2 = fit_scalar_gammas(val_split, [0, 1, 2, 3])
    bpc_a2_20k, bits_a2_20k = eval_split_bpc(test20_split, len(test_20k_bytes), g1_a2, g2_a2)
    print(f"[C56 A2] A1 + CKN5 + Skip-KN (test_20k) = {bpc_a2_20k:.4f} bpc", flush=True)

    g1_a3, g2_a3 = fit_scalar_gammas(val_split, [0, 1, 2, 3, 4, 5, 6])
    bpc_a3_20k, bits_a3_20k = eval_split_bpc(test20_split, len(test_20k_bytes), g1_a3, g2_a3)
    print(f"[C56 A3] A2 + GD-fast/slow + EMA 0-grad (test_20k) = {bpc_a3_20k:.4f} bpc", flush=True)

    # 5. Entraînement convexe 1-couche 0-BP (A4) sur 2 Mo disjoints hors-comptage KN5
    t_a4 = time.time()
    train_a4_split = extract_split_features(
        train_a4_ids, trie, kn5, ckn5, skip_kn, geom, mask_cache, s_mean, s_std, keep_phi=True
    )
    print(
        f"[C56] Extraction train_A4 ({len(train_a4_ids):,} tokens) en {time.time() - t_a4:.1f}s",
        flush=True,
    )
    g1_a4, g2_a4, w_c_a4, a_2_a4 = fit_convex_a4(
        train_a4_split,
        val_split,
        len(val_20k_bytes),
        g1_a3,
        g2_a3,
        geom.e_right_by_class,
        l2_reg=1e-4,
        epochs=8,
        batch_size=2048,
    )
    del train_a4_split  # Libère la RAM avant test_256k

    bpc_a4_20k, bits_a4_20k = eval_split_bpc(
        test20_split, len(test_20k_bytes), g1_a4, g2_a4, w_c_a4, a_2_a4, geom.e_right_by_class
    )
    print(f"[C56 A4] MER-GDN complet convexe 0-BP (test_20k) = {bpc_a4_20k:.4f} bpc", flush=True)

    # 6. Évaluation complète sur test_256k
    t_256 = time.time()
    test256_split = extract_split_features(
        test_256k_ids, trie, kn5, ckn5, skip_kn, geom, mask_cache, s_mean, s_std, keep_phi=True
    )
    bpc_a0_256k, bits_a0_256k = eval_split_bpc(test256_split, len(test_256k_bytes), g_a0, g_a0)
    bpc_a1_256k, bits_a1_256k = eval_split_bpc(test256_split, len(test_256k_bytes), g1_a1, g2_a1)
    bpc_a2_256k, bits_a2_256k = eval_split_bpc(test256_split, len(test_256k_bytes), g1_a2, g2_a2)
    bpc_a3_256k, bits_a3_256k = eval_split_bpc(test256_split, len(test_256k_bytes), g1_a3, g2_a3)
    bpc_a4_256k, bits_a4_256k = eval_split_bpc(
        test256_split, len(test_256k_bytes), g1_a4, g2_a4, w_c_a4, a_2_a4, geom.e_right_by_class
    )
    print(
        f"[C56 256k] ({time.time() - t_256:.1f}s) A0={bpc_a0_256k:.4f} | A1={bpc_a1_256k:.4f} | "
        f"A2={bpc_a2_256k:.4f} | A3={bpc_a3_256k:.4f} | A4={bpc_a4_256k:.4f}",
        flush=True,
    )

    # 7. E0.0 Autopsie par strates
    autopsy_20k = compute_strata_autopsy(
        test_20k_ids,
        len(test_20k_bytes),
        trie,
        token_freq,
        bits_a0_20k,
        test20_split.kn5_order,
        {"A1": bits_a1_20k, "A2": bits_a2_20k, "A3": bits_a3_20k, "A4": bits_a4_20k},
    )
    autopsy_256k = compute_strata_autopsy(
        test_256k_ids,
        len(test_256k_bytes),
        trie,
        token_freq,
        bits_a0_256k,
        test256_split.kn5_order,
        {"A1": bits_a1_256k, "A2": bits_a2_256k, "A3": bits_a3_256k, "A4": bits_a4_256k},
    )

    # 8. Extrait réel Le Petit Prince (203 octets)
    excerpt = (
        "Résume le texte suivant en 50 mots.\n"
        "Le Petit Prince de Antoine de Saint-Exupéry est un conte philosophique qui raconte "
        "l'histoire d'un petit prince qui quitte sa planète pour explorer d'autres mondes."
    ).encode("utf-8")
    ex_split = extract_split_features(
        trie.encode(excerpt), trie, kn5, ckn5, skip_kn, geom, mask_cache, s_mean, s_std, keep_phi=True
    )
    ex_a0, _ = eval_split_bpc(ex_split, len(excerpt), g_a0, g_a0)
    ex_a3, _ = eval_split_bpc(ex_split, len(excerpt), g1_a3, g2_a3)
    ex_a4, _ = eval_split_bpc(ex_split, len(excerpt), g1_a4, g2_a4, w_c_a4, a_2_a4, geom.e_right_by_class)

    # 9. Contre-exemple minimal (20 phrases d'accord sujet-verbe)
    agr_res = eval_agreement_counterexample(
        trie,
        kn5,
        ckn5,
        skip_kn,
        geom,
        mask_cache,
        s_mean,
        s_std,
        {
            "A0": (g_a0, g_a0, None, None),
            "A3": (g1_a3, g2_a3, None, None),
            "A4": (g1_a4, g2_a4, w_c_a4, a_2_a4),
        },
    )

    # 10. Vérification Kraft = 1 exacte sur 1 000 pas aléatoires de test_20k
    t_kr = time.time()
    kraft_res = verify_kraft_mer_gdn(
        test_20k_ids,
        trie,
        kn5,
        ckn5,
        skip_kn,
        geom,
        mask_cache,
        s_mean,
        s_std,
        g1_a4,
        g2_a4,
        w_c_a4,
        a_2_a4,
        n_checks=1000,
    )
    print(
        f"[C56 Kraft] ({time.time() - t_kr:.1f}s) max_err={kraft_res['max_kraft_err']:.2e}, "
        f"max_forb={kraft_res['max_forb_mass']:.2e}",
        flush=True,
    )

    # 11. Critère binaire exact de validation E0 (§4)
    kraft_ok = kraft_res["max_kraft_err"] <= 1e-12
    seuil_20k_ok = min(bpc_a3_20k, bpc_a4_20k) <= 1.170
    seuil_256k_ok = min(bpc_a3_256k, bpc_a4_256k) <= 1.180
    monotonie_ok = bpc_a4_20k < bpc_a2_20k < bpc_a1_20k < bpc_a0_20k
    gd_gain_ok = bpc_a3_20k <= bpc_a2_20k - 0.010
    verdict = "VALIDEE" if (kraft_ok and seuil_20k_ok and seuil_256k_ok and monotonie_ok and gd_gain_ok) else "FALSIFIEE"

    report = {
        "id": "C56_E0_MER_GDN_0BP",
        "tour": 22,
        "secondes": round(time.time() - t0, 2),
        "verdict_E0": verdict,
        "criteres": {
            "kraft_ok": kraft_ok,
            "seuil_20k_le_1_170": seuil_20k_ok,
            "seuil_256k_le_1_180": seuil_256k_ok,
            "monotonie_A4_A2_A1_A0": monotonie_ok,
            "gain_GD_ge_0_010": gd_gain_ok,
        },
        "ablations_bpc": {
            "A0_C52_KN5": {"params": 0, "test_20k": round(bpc_a0_20k, 4), "test_256k": round(bpc_a0_256k, 4)},
            "A1_KN5_Cache": {"params": 2, "test_20k": round(bpc_a1_20k, 4), "test_256k": round(bpc_a1_256k, 4)},
            "A2_A1_CKN5_Skip": {"params": 8, "test_20k": round(bpc_a2_20k, 4), "test_256k": round(bpc_a2_256k, 4)},
            "A3_A2_GD_EMA_0grad": {"params": 14, "test_20k": round(bpc_a3_20k, 4), "test_256k": round(bpc_a3_256k, 4)},
            "A4_MER_GDN_convexe": {"params": 73742, "test_20k": round(bpc_a4_20k, 4), "test_256k": round(bpc_a4_256k, 4)},
        },
        "part_ecart_C52_C53_recuperee_20k": round((bpc_a0_20k - bpc_a4_20k) / (bpc_a0_20k - 1.0613), 4),
        "gammas_A3": {
            "g1_class": [round(float(x), 4) for x in g1_a3],
            "g2_emit": [round(float(x), 4) for x in g2_a3],
        },
        "gammas_A4": {
            "g1_class": [round(float(x), 4) for x in g1_a4],
            "g2_emit": [round(float(x), 4) for x in g2_a4],
        },
        "kraft": kraft_res,
        "autopsie_strates_20k": autopsy_20k,
        "autopsie_strates_256k": autopsy_256k,
        "extrait_petit_prince_203B": {
            "A0": round(ex_a0, 4),
            "A3": round(ex_a3, 4),
            "A4": round(ex_a4, 4),
            "gain_A4_vs_A0": round(ex_a4 - ex_a0, 4),
        },
        "contre_exemple_accord_20": agr_res,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
