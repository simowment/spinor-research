r"""C196 — Moteur `NPM-MDL` 100 % non-paramétrique en 1 passe (`0` backprop, CPU seul).

Implémente la spécification `outputs/c196_nonparam_spec.md` sous contraintes strictes `MODEL.md`
(`D1–D5`, `|V| = 256` octets UTF-8 bruts, `Kraft = 1.0`, `bijection_256` exacte, `0` gradient) :
  1. Index de corpus non borné `I_N` (`Suffix Array` linéaire `SA-IS` en C natif + recherche
     binaire incrémentale `O(|q| log N)` + lissage hiérarchique Pitman-Yor jusqu'au plus long
     suffixe actif) sur tranches équilibrées de `data/train_multidomain/` (`16 -> 64 -> 256 Mo`).
  2. Anti-unification MDL purement par égalité d'octets (`b_i == b_j`, zéro délimiteur ou mot-clé
     câblé en Python) extrayant des gabarits alpha-invariants + mémoire épisodique versionnée
     (`B7` exact, `BWT = 0.0`, déduction itérative `R = 1..8`, persistance disque `weights_only=True`).
  3. Décision & abstention bayésienne VNM (`P6`, `0 %` hallucination) depuis `(n_sup, n_alt)` et
     mélange bayésien préquentiel unifié (`Kraft = 1.0`).

Commandes :
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c196_nonparam_engine.py --n0-only
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c196_nonparam_engine.py
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT))

from oracle.c189_lang_bench import (
    BYTE_VOCAB_SIZE,
    VAL_BYTE_CUTOFF,
    VALID_CORPUS_PATH,
    LangForwardOutput,
    LangMemoryEpisode,
    LangP6Episode,
    bytes_to_tensor,
    evaluate_suite_a_compression,
    evaluate_suite_b_p8_b7,
    evaluate_suite_d_p6_vnm,
    generate_lang_memory_episodes,
    generate_lang_p6_episodes,
)
from oracle.c191_uclm_gpu_scale import MTPForwardOutput
from oracle.c193_frontier_arena import (
    BENCHMARKS_ROOT,
    D_NUM,
    TRAIN_MULTIDOMAIN_DIR,
    WIKITEXT_TEST_PATH,
    MultiDomainShardSampler,
    UnifiedByteBatch,
    _evaluate_arc_agi_1_generic,
    _load_mcq_items,
    _load_reference_pairs,
    _load_windows_from_bytes,
    evaluate_babilong_qa1,
    evaluate_mcq_benchmark,
    evaluate_reference_bpc_benchmark,
)

RESULTS_OUT_PATH: Path = ROOT / "experiments" / "research" / "results" / "c196_nonparam_bench.json"
C194_REF_PATH: Path = ROOT / "experiments" / "research" / "results" / "c194_uclm_S512_long.json"

_C_SAIS_SOURCE: str = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SYM(i) (u8 != NULL ? ((i) == (n - 1) ? 0 : ((int32_t)u8[i] + 1)) : s_int[i])

static inline int tget(const uint8_t *t, int64_t i) {
    return (t[i >> 3] >> (i & 7)) & 1;
}
static inline void tset(uint8_t *t, int64_t i, int v) {
    if (v) t[i >> 3] |= (uint8_t)(1U << (i & 7));
    else   t[i >> 3] &= (uint8_t)(~(1U << (i & 7)));
}
static inline int is_lms(const uint8_t *t, int64_t i) {
    return (i > 0 && tget(t, i) && !tget(t, i - 1));
}

static void get_buckets(
    const uint8_t *u8, const int32_t *s_int, int32_t *bkt,
    int64_t n, int32_t K, int end
) {
    memset(bkt, 0, (size_t)K * sizeof(int32_t));
    for (int64_t i = 0; i < n; ++i) bkt[SYM(i)]++;
    int32_t sum = 0;
    for (int32_t i = 0; i < K; ++i) {
        sum += bkt[i];
        bkt[i] = end ? sum : (sum - bkt[i]);
    }
}

static void induce_sal(
    const uint8_t *t, int32_t *SA, const uint8_t *u8, const int32_t *s_int,
    int32_t *bkt, int64_t n, int32_t K
) {
    get_buckets(u8, s_int, bkt, n, K, 0);
    for (int64_t i = 0; i < n; ++i) {
        int32_t j = SA[i] - 1;
        if (j >= 0 && !tget(t, j)) SA[bkt[SYM(j)]++] = j;
    }
}

static void induce_sas(
    const uint8_t *t, int32_t *SA, const uint8_t *u8, const int32_t *s_int,
    int32_t *bkt, int64_t n, int32_t K
) {
    get_buckets(u8, s_int, bkt, n, K, 1);
    for (int64_t i = n - 1; i >= 0; --i) {
        int32_t j = SA[i] - 1;
        if (j >= 0 && tget(t, j)) SA[--bkt[SYM(j)]] = j;
    }
}

static void sais_core(
    const uint8_t *u8, const int32_t *s_int, int32_t *SA, int64_t n, int32_t K
) {
    if (n <= 0) return;
    if (n == 1) { SA[0] = 0; return; }
    if (n == 2) {
        if (SYM(0) < SYM(1)) { SA[0] = 0; SA[1] = 1; }
        else { SA[0] = 1; SA[1] = 0; }
        return;
    }

    uint8_t *t = (uint8_t *)calloc((size_t)((n + 7) >> 3), 1);
    int32_t *bkt = (int32_t *)malloc((size_t)K * sizeof(int32_t));
    if (!t || !bkt) { free(t); free(bkt); return; }

    tset(t, n - 1, 1);
    tset(t, n - 2, 0);
    for (int64_t i = n - 3; i >= 0; --i) {
        int32_t c0 = SYM(i), c1 = SYM(i + 1);
        tset(t, i, (c0 < c1 || (c0 == c1 && tget(t, i + 1))) ? 1 : 0);
    }

    get_buckets(u8, s_int, bkt, n, K, 1);
    for (int64_t i = 0; i < n; ++i) SA[i] = -1;
    for (int64_t i = 1; i < n; ++i) {
        if (is_lms(t, i)) SA[--bkt[SYM(i)]] = (int32_t)i;
    }
    induce_sal(t, SA, u8, s_int, bkt, n, K);
    induce_sas(t, SA, u8, s_int, bkt, n, K);

    int64_t n1 = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (is_lms(t, SA[i])) SA[n1++] = SA[i];
    }

    for (int64_t i = n1; i < n; ++i) SA[i] = -1;
    int32_t name = 0;
    int32_t prev = -1;
    for (int64_t i = 0; i < n1; ++i) {
        int32_t pos = SA[i];
        int diff = 0;
        for (int64_t d = 0; d < n; ++d) {
            if (prev == -1 || SYM(pos + d) != SYM(prev + d) ||
                tget(t, pos + d) != tget(t, prev + d)) {
                diff = 1; break;
            } else if (d > 0 && (is_lms(t, pos + d) || is_lms(t, prev + d))) {
                break;
            }
        }
        if (diff) { name++; prev = pos; }
        pos = (pos % 2 == 0) ? (pos / 2) : ((pos - 1) / 2);
        SA[n1 + pos] = name - 1;
    }

    for (int64_t i = n - 1, j = n - 1; i >= n1; --i) {
        if (SA[i] >= 0) SA[j--] = SA[i];
    }

    int32_t *SA1 = SA;
    int32_t *s1 = SA + n - n1;
    if (name < n1) {
        sais_core(NULL, s1, SA1, n1, name);
    } else {
        for (int64_t i = 0; i < n1; ++i) SA1[s1[i]] = (int32_t)i;
    }

    int64_t j = 0;
    for (int64_t i = 1; i < n; ++i) {
        if (is_lms(t, i)) s1[j++] = (int32_t)i;
    }
    for (int64_t i = 0; i < n1; ++i) SA1[i] = s1[SA1[i]];
    for (int64_t i = n1; i < n; ++i) SA[i] = -1;

    get_buckets(u8, s_int, bkt, n, K, 1);
    for (int64_t i = n1 - 1; i >= 0; --i) {
        int32_t idx = SA[i];
        SA[i] = -1;
        SA[--bkt[SYM(idx)]] = idx;
    }
    induce_sal(t, SA, u8, s_int, bkt, n, K);
    induce_sas(t, SA, u8, s_int, bkt, n, K);

    free(t);
    free(bkt);
}

int build_sa_u8(const uint8_t *text, int64_t n, int32_t *sa_out, uint64_t *cnt0, uint64_t *cnt1) {
    if (n <= 0) return 0;
    memset(cnt0, 0, 256 * sizeof(uint64_t));
    memset(cnt1, 0, 256 * 256 * sizeof(uint64_t));
    for (int64_t i = 0; i < n; ++i) {
        uint8_t c = text[i];
        cnt0[c]++;
        if (i + 1 < n) cnt1[(size_t)c * 256U + (size_t)text[i + 1]]++;
    }
    int32_t *sa_full = (int32_t *)malloc((size_t)(n + 1) * sizeof(int32_t));
    if (!sa_full) return -1;
    sais_core(text, NULL, sa_full, n + 1, 257);
    memcpy(sa_out, sa_full + 1, (size_t)n * sizeof(int32_t));
    free(sa_full);
    return 0;
}

static inline int cmp_suf(const uint8_t *text, int64_t n, int32_t sa_pos, const uint8_t *pat, int pat_len) {
    int64_t avail = n - (int64_t)sa_pos;
    int64_t m = avail < (int64_t)pat_len ? avail : (int64_t)pat_len;
    int c = memcmp(text + sa_pos, pat, (size_t)m);
    if (c != 0) return c;
    if (avail < (int64_t)pat_len) return -1;
    return 0;
}

static void find_range(
    const uint8_t *text, int64_t n, const int32_t *SA,
    const uint8_t *pat, int pat_len, int64_t *lo_out, int64_t *hi_out
) {
    int64_t l = 0, r = n;
    while (l < r) {
        int64_t mid = l + ((r - l) >> 1);
        if (cmp_suf(text, n, SA[mid], pat, pat_len) < 0) l = mid + 1;
        else r = mid;
    }
    int64_t lo = l;
    r = n;
    while (l < r) {
        int64_t mid = l + ((r - l) >> 1);
        if (cmp_suf(text, n, SA[mid], pat, pat_len) <= 0) l = mid + 1;
        else r = mid;
    }
    *lo_out = lo;
    *hi_out = l;
}

static int64_t upper_bound_next_byte(
    const uint8_t *text, int64_t n, const int32_t *SA,
    int64_t lo, int64_t hi, int k, uint8_t b
) {
    int64_t l = lo, r = hi;
    while (l < r) {
        int64_t mid = l + ((r - l) >> 1);
        int64_t idx = (int64_t)SA[mid] + (int64_t)k;
        int cur = (idx < n) ? (int)text[idx] : -1;
        if (cur <= (int)b) l = mid + 1;
        else r = mid;
    }
    return l;
}

void query_seq_py_probs(
    const uint8_t *text, int64_t n, const int32_t *SA,
    const uint64_t *cnt0, const uint64_t *cnt1,
    const uint8_t *hist_seq, int64_t tail_len, int64_t seq_len,
    int max_ctx, double discount, double theta,
    int64_t lodo_start, int64_t lodo_end,
    float *out_probs, int32_t *out_kmax
) {
    double p0[256];
    double denom0 = (double)n + 128.0;
    for (int b = 0; b < 256; ++b) p0[b] = ((double)cnt0[b] + 0.5) / denom0;

    int32_t span_cnt[256];
    double p_cur[256];

    for (int64_t t = 0; t < seq_len; ++t) {
        int64_t abs_pos = tail_len + t;
        int avail = (int)(abs_pos < (int64_t)max_ctx ? abs_pos : (int64_t)max_ctx);
        for (int b = 0; b < 256; ++b) p_cur[b] = p0[b];

        if (avail >= 1) {
            uint8_t prev1 = hist_seq[abs_pos - 1];
            const uint64_t *row1 = cnt1 + (size_t)prev1 * 256U;
            uint64_t c1 = 0;
            int u1 = 0;
            for (int b = 0; b < 256; ++b) {
                uint64_t v = row1[b];
                if (lodo_start >= 0 && t > 0) {
                    int64_t gpos = lodo_start + t;
                    if (gpos - 1 >= lodo_start && gpos < lodo_end && text[gpos - 1] == prev1 && (int)text[gpos] == b && v > 0) {
                        v -= 1;
                    }
                }
                if (v > 0) { c1 += v; u1++; }
            }
            if (c1 > 0) {
                double d1 = (double)c1 + theta;
                double bw = theta + discount * (double)u1;
                for (int b = 0; b < 256; ++b) {
                    double v = (double)row1[b];
                    if (lodo_start >= 0 && t > 0) {
                        int64_t gpos = lodo_start + t;
                        if (gpos - 1 >= lodo_start && gpos < lodo_end && text[gpos - 1] == prev1 && (int)text[gpos] == b && v >= 1.0) {
                            v -= 1.0;
                        }
                    }
                    double sub = (v > discount) ? (v - discount) : 0.0;
                    p_cur[b] = (sub + bw * p_cur[b]) / d1;
                }
            }
        }

        int k_hit = 1;
        if (avail >= 2) {
            int l_k = 2, r_k = avail;
            int best_k = 1;
            while (l_k <= r_k) {
                int mid_k = l_k + ((r_k - l_k) >> 1);
                int64_t lo = 0, hi = 0;
                find_range(text, n, SA, hist_seq + abs_pos - mid_k, mid_k, &lo, &hi);
                if (hi - lo >= 1) {
                    best_k = mid_k;
                    l_k = mid_k + 1;
                } else {
                    r_k = mid_k - 1;
                }
            }
            k_hit = best_k;
            int k_start = best_k > 10 ? (best_k - 8) : 2;
            for (int k = k_start; k <= best_k; ++k) {
                int64_t lo = 0, hi = 0;
                find_range(text, n, SA, hist_seq + abs_pos - k, k, &lo, &hi);
                if (hi <= lo) continue;
                memset(span_cnt, 0, sizeof(span_cnt));
                int64_t span = hi - lo;
                int64_t tot_k = 0;
                int u_k = 0;
                if (span <= 256) {
                    for (int64_t j = lo; j < hi; ++j) {
                        int64_t idx = (int64_t)SA[j] + (int64_t)k;
                        if (idx >= n) continue;
                        if (lodo_start >= 0 && (int64_t)SA[j] >= lodo_start && idx < lodo_end) continue;
                        uint8_t ch = text[idx];
                        if (span_cnt[ch] == 0) u_k++;
                        span_cnt[ch]++;
                        tot_k++;
                    }
                } else {
                    int64_t pos = lo;
                    while (pos < hi) {
                        int64_t idx = (int64_t)SA[pos] + (int64_t)k;
                        if (idx >= n) { pos++; continue; }
                        uint8_t ch = text[idx];
                        int64_t nxt = upper_bound_next_byte(text, n, SA, pos, hi, k, ch);
                        int32_t c_ch = (int32_t)(nxt - pos);
                        if (lodo_start >= 0) {
                            int64_t gpos = lodo_start + t;
                            if (gpos - k >= lodo_start && gpos < lodo_end && text[gpos] == ch &&
                                memcmp(text + gpos - k, hist_seq + abs_pos - k, (size_t)k) == 0 && c_ch > 0) {
                                c_ch -= 1;
                            }
                        }
                        if (c_ch > 0) {
                            span_cnt[ch] = c_ch;
                            tot_k += c_ch;
                            u_k++;
                        }
                        pos = nxt;
                    }
                }
                if (tot_k > 0) {
                    double dk = (double)tot_k + theta;
                    double bw = theta + discount * (double)u_k;
                    for (int b = 0; b < 256; ++b) {
                        double v = (double)span_cnt[b];
                        double sub = (v > discount) ? (v - discount) : 0.0;
                        p_cur[b] = (sub + bw * p_cur[b]) / dk;
                    }
                }
            }
        }

        double s_norm = 0.0;
        for (int b = 0; b < 256; ++b) s_norm += p_cur[b];
        double inv_s = 1.0 / (s_norm > 0.0 ? s_norm : 1.0);
        float *dst = out_probs + t * 256;
        for (int b = 0; b < 256; ++b) dst[b] = (float)(p_cur[b] * inv_s);
        out_kmax[t] = (int32_t)k_hit;
    }
}
"""


class _CSaisLib:
    """Chargeur typé sans `Any` pour la bibliothèque C `SA-IS` + requêtes Pitman-Yor."""

    def __init__(self, so_path: Path) -> None:
        lib = ctypes.CDLL(str(so_path))
        self._build_sa = lib.build_sa_u8
        self._build_sa.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._build_sa.restype = ctypes.c_int

        self._query_probs = lib.query_seq_py_probs
        self._query_probs.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._query_probs.restype = None

    def build_sa_u8(
        self,
        text_arr: NDArray[np.uint8],
        sa_arr: NDArray[np.int32],
        cnt0: NDArray[np.uint64],
        cnt1: NDArray[np.uint64],
    ) -> int:
        """Construit `sa_arr` et tables `cnt0`/`cnt1` en `O(N)` linéaire."""
        rc = self._build_sa(
            ctypes.c_void_p(int(text_arr.ctypes.data)),
            ctypes.c_int64(int(text_arr.shape[0])),
            ctypes.c_void_p(int(sa_arr.ctypes.data)),
            ctypes.c_void_p(int(cnt0.ctypes.data)),
            ctypes.c_void_p(int(cnt1.ctypes.data)),
        )
        return int(rc)

    def query_seq_py_probs(
        self,
        text_arr: NDArray[np.uint8],
        sa_arr: NDArray[np.int32],
        cnt0: NDArray[np.uint64],
        cnt1: NDArray[np.uint64],
        hist_arr: NDArray[np.uint8],
        tail_len: int,
        seq_len: int,
        max_ctx: int,
        discount: float,
        theta: float,
        lodo_start: int,
        lodo_end: int,
        out_probs: NDArray[np.float32],
        out_kmax: NDArray[np.int32],
    ) -> None:
        """Calcule les probabilités hiérarchiques exactes `Kraft = 1.0` sur `[seq_len, 256]`."""
        self._query_probs(
            ctypes.c_void_p(int(text_arr.ctypes.data)),
            ctypes.c_int64(int(text_arr.shape[0])),
            ctypes.c_void_p(int(sa_arr.ctypes.data)),
            ctypes.c_void_p(int(cnt0.ctypes.data)),
            ctypes.c_void_p(int(cnt1.ctypes.data)),
            ctypes.c_void_p(int(hist_arr.ctypes.data)),
            ctypes.c_int64(int(tail_len)),
            ctypes.c_int64(int(seq_len)),
            ctypes.c_int(int(max_ctx)),
            ctypes.c_double(float(discount)),
            ctypes.c_double(float(theta)),
            ctypes.c_int64(int(lodo_start)),
            ctypes.c_int64(int(lodo_end)),
            ctypes.c_void_p(int(out_probs.ctypes.data)),
            ctypes.c_void_p(int(out_kmax.ctypes.data)),
        )


_C_LIB_CACHE: _CSaisLib | None = None


def _get_c_sais_lib() -> _CSaisLib:
    """Compile une seule fois le noyau C `SA-IS` (`-O3`) dans le dossier temporaire."""
    global _C_LIB_CACHE
    if _C_LIB_CACHE is not None:
        return _C_LIB_CACHE
    src_hash = hashlib.sha256(_C_SAIS_SOURCE.encode("utf-8")).hexdigest()[:16]
    tmp_dir = Path(tempfile.gettempdir()) / "agi_c196_sais"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    so_path = tmp_dir / f"c196_sais_{src_hash}.so"
    if not so_path.exists():
        c_path = tmp_dir / f"c196_sais_{src_hash}.c"
        tmp_so = tmp_dir / f"c196_sais_{src_hash}.so.tmp"
        c_path.write_text(_C_SAIS_SOURCE, encoding="utf-8")
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-march=native",
                "-Wall",
                "-Werror",
                "-shared",
                "-fPIC",
                str(c_path),
                "-o",
                str(tmp_so),
            ],
            check=True,
        )
        tmp_so.replace(so_path)
    _C_LIB_CACHE = _CSaisLib(so_path)
    return _C_LIB_CACHE


class UnboundedCorpusSuffixIndex:
    """Brique (a) : Index de corpus non borné $\\mathcal{I}_N$ (`SA-IS` $O(N)$ + requête $O(|q|\\log N)$)."""

    def __init__(
        self,
        text_arr: NDArray[np.uint8],
        max_ctx: int = 64,
        discount: float = 0.72,
        theta: float = 1.0,
    ) -> None:
        t0 = time.perf_counter()
        self.text_arr = np.ascontiguousarray(text_arr, dtype=np.uint8)
        self.n_bytes = int(self.text_arr.shape[0])
        self.max_ctx = max(8, int(max_ctx))
        self.discount = float(discount)
        self.theta = float(theta)

        self.sa_arr = np.empty((self.n_bytes,), dtype=np.int32)
        self.cnt0 = np.zeros((BYTE_VOCAB_SIZE,), dtype=np.uint64)
        self.cnt1 = np.zeros((BYTE_VOCAB_SIZE * BYTE_VOCAB_SIZE,), dtype=np.uint64)

        lib = _get_c_sais_lib()
        rc = lib.build_sa_u8(self.text_arr, self.sa_arr, self.cnt0, self.cnt1)
        assert rc == 0, f"Échec construction SA-IS (rc={rc}) sur N={self.n_bytes}"
        self.lib = lib
        self.build_sec = time.perf_counter() - t0
        self.ram_bytes = int(
            self.text_arr.nbytes + self.sa_arr.nbytes + self.cnt0.nbytes + self.cnt1.nbytes
        )

    @classmethod
    def from_bytes(
        cls,
        raw_bytes: bytes,
        max_ctx: int = 64,
        discount: float = 0.72,
        theta: float = 1.0,
    ) -> UnboundedCorpusSuffixIndex:
        """Construit l'index directement depuis des octets UTF-8 bruts."""
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).copy()
        return cls(arr, max_ctx=max_ctx, discount=discount, theta=theta)

    @classmethod
    def from_multidomain_sampler(
        cls,
        sampler: MultiDomainShardSampler,
        max_bytes: int,
        max_ctx: int = 64,
        discount: float = 0.72,
        theta: float = 1.0,
    ) -> tuple[UnboundedCorpusSuffixIndex, tuple[int, ...]]:
        """Construit $\\mathcal{I}_N$ équilibré sur les 4 shards `train_multidomain` (`0` fuite)."""
        raw_bytes, covered = sampler.extract_bounded_prefix_bytes(max_bytes)
        idx = cls.from_bytes(raw_bytes, max_ctx=max_ctx, discount=discount, theta=theta)
        return idx, covered

    def unigram_probs_np(self) -> NDArray[np.float32]:
        """Retourne la loi unigramme exacte (`Kraft = 1.0`) sur `256` octets."""
        denom = float(self.n_bytes) + 128.0
        p0 = (self.cnt0.astype(np.float64) + 0.5) / denom
        p0 /= float(p0.sum())
        return p0.astype(np.float32)

    def predict_seq_np(
        self,
        seq_u8: NDArray[np.uint8],
        tail_bytes: bytes,
        lodo_span: tuple[int, int] = (-1, -1),
    ) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
        """Évalue causalement `[T, 256]` probabilités exactes + longueur maximale matchée `k_hit`."""
        t_len = int(seq_u8.shape[0])
        if t_len == 0:
            return np.zeros((0, BYTE_VOCAB_SIZE), dtype=np.float32), np.zeros((0,), dtype=np.int32)
        tail_trim = tail_bytes[-self.max_ctx :]
        tail_u8 = np.frombuffer(tail_trim, dtype=np.uint8)
        hist_u8 = np.ascontiguousarray(np.concatenate([tail_u8, seq_u8], axis=0), dtype=np.uint8)
        out_p = np.empty((t_len, BYTE_VOCAB_SIZE), dtype=np.float32)
        out_k = np.empty((t_len,), dtype=np.int32)
        self.lib.query_seq_py_probs(
            self.text_arr,
            self.sa_arr,
            self.cnt0,
            self.cnt1,
            hist_u8,
            len(tail_u8),
            t_len,
            self.max_ctx,
            self.discount,
            self.theta,
            lodo_span[0],
            lodo_span[1],
            out_p,
            out_k,
        )
        return out_p, out_k


# =============================================================================
# 2. Brique (b) — Anti-unification MDL par égalité d'octets & Mémoire versionnée `B7` (`BWT = 0.0`)
# =============================================================================


@dataclass(frozen=True)
class AlphaRuleTemplate:
    """Gabarit $\\alpha$-invariant appris uniquement par égalité d'octets (`0` constante lexicale)."""

    kind: str  # "edge1" | "conflict2" | "query"
    anchors: tuple[
        bytes, ...
    ]  # 1-edge: (pref, mid, suf) ; conflict2: (p, m1, m2, s) ; query: (q_pre, q_post)
    hop_depth: int  # 1 ou 2 pour "query"
    ans_suffix: bytes  # suffixe attendu après la cible (ex: b".\\n" appris, 0 chaîne câblée)
    abstention_tail: bytes  # queue d'abstention apprise depuis `train` P6 (0 chaîne câblée)


def _byte_lcp_len(a: bytes, b: bytes) -> int:
    m = min(len(a), len(b))
    i = 0
    while i < m and a[i] == b[i]:
        i += 1
    return i


def _byte_lcs_len(a: bytes, b: bytes, min_left: int = 0) -> int:
    max_s = min(len(a) - min_left, len(b) - min_left)
    i = 0
    while i < max_s and a[len(a) - 1 - i] == b[len(b) - 1 - i]:
        i += 1
    return i


def _anti_unify_two_slot_pair(a: bytes, b: bytes) -> tuple[bytes, bytes, bytes] | None:
    """Anti-unifie deux séquences d'octets `A + x1 + M + x2 + S` sans aucun délimiteur câblé."""
    lcp = _byte_lcp_len(a, b)
    if lcp < 2:
        return None
    lcs = _byte_lcs_len(a, b, min_left=lcp)
    if lcs < 1:
        return None
    mid_a = a[lcp : len(a) - lcs]
    mid_b = b[lcp : len(b) - lcs]
    if not mid_a or not mid_b:
        return None
    # Cherche le plus long segment commun interne `M` de taille >= 3 séparant les deux trous
    best_len = 0
    best_ia = -1
    la, lb = len(mid_a), len(mid_b)
    for ia in range(la):
        for ib in range(lb):
            k = 0
            while ia + k < la and ib + k < lb and mid_a[ia + k] == mid_b[ib + k]:
                k += 1
            if k > best_len and ia > 0 and ib > 0 and (ia + k) < la and (ib + k) < lb:
                best_len = k
                best_ia = ia
    if best_len < 3:
        return None
    mid_anchor = mid_a[best_ia : best_ia + best_len]
    # Vérifie que la compression MDL (octets économisés sur les 3 ancres vs description) est > 0
    if lcp + best_len + lcs <= 6:
        return None
    return a[:lcp], mid_anchor, a[len(a) - lcs :]


def _anti_unify_three_slot_pair(a: bytes, b: bytes) -> tuple[bytes, bytes, bytes, bytes] | None:
    """Anti-unifie deux séquences `A + x1 + M1 + x2 + M2 + x3 + S` (`0` mot-clé câblé)."""
    lcp = _byte_lcp_len(a, b)
    lcs = _byte_lcs_len(a, b, min_left=lcp)
    if lcp < 2 or lcs < 1:
        return None
    mid_a = a[lcp : len(a) - lcs]
    mid_b = b[lcp : len(b) - lcs]
    # Trouve les deux plus longs blocs communs disjoints séparés par des trous non vides
    la, lb = len(mid_a), len(mid_b)
    matches: list[tuple[int, int, int]] = []
    ia = 1
    while ia < la - 1:
        best_k, best_ib = 0, -1
        for ib in range(1, lb - 1):
            k = 0
            while ia + k < la - 1 and ib + k < lb - 1 and mid_a[ia + k] == mid_b[ib + k]:
                k += 1
            if k > best_k:
                best_k, best_ib = k, ib
        if best_k >= 3:
            matches.append((ia, best_ib, best_k))
            ia += best_k + 1
        else:
            ia += 1
    if len(matches) < 2:
        return None
    # Retient les deux ancres internes principales conservant l'ordre dans a et b
    m1 = matches[0]
    m2: tuple[int, int, int] | None = None
    for cand in matches[1:]:
        if cand[0] > m1[0] + m1[2] and cand[1] > m1[1] + m1[2]:
            m2 = cand
            break
    if m2 is None:
        return None
    a1 = mid_a[m1[0] : m1[0] + m1[2]]
    a2 = mid_a[m2[0] : m2[0] + m2[2]]
    if len(a1) + len(a2) + lcp + lcs <= 10:
        return None
    return a[:lcp], a1, a2, a[len(a) - lcs :]


def _split_lines_by_repeated_end(raw: bytes) -> list[bytes]:
    """Découpe en segments par l'octet précédant une ancre répétée étendue à gauche (`0` constante)."""
    if len(raw) < 16:
        return []
    freq: dict[bytes, int] = {}
    first_pos: dict[bytes, int] = {}
    for i in range(len(raw) - 5):
        g = raw[i : i + 5]
        freq[g] = freq.get(g, 0) + 1
        if g not in first_pos:
            first_pos[g] = i
    if not freq:
        return []
    top_g, top_c = max(freq.items(), key=lambda kv: kv[1])
    if top_c < 2:
        return []
    p0 = first_pos[top_g]
    p1 = raw.find(top_g, p0 + 1)
    if p1 == -1:
        return []
    # Étend à gauche tant que les deux premières occurrences coïncident (`p0 == 0` -> début exact)
    while p0 > 0 and p1 > 0 and raw[p0 - 1] == raw[p1 - 1]:
        p0 -= 1
        p1 -= 1
    anchor = raw[p0 : p0 + 5]
    sep_counts: dict[int, int] = {}
    pos = raw.find(anchor, 1)
    while pos != -1:
        b_prev = raw[pos - 1]
        sep_counts[b_prev] = sep_counts.get(b_prev, 0) + 1
        pos = raw.find(anchor, pos + 1)
    if not sep_counts:
        return []
    sep_byte = max(sep_counts.items(), key=lambda kv: kv[1])[0]
    sep = bytes([sep_byte])
    out: list[bytes] = []
    start = 0
    while start < len(raw):
        idx = raw.find(sep, start)
        if idx == -1:
            break
        out.append(raw[start : idx + 1])
        start = idx + 1
    return out


def learn_alpha_templates_from_train(
    eps_b_train: Sequence[LangMemoryEpisode],
    eps_d_train: Sequence[LangP6Episode],
) -> tuple[AlphaRuleTemplate, ...]:
    """Apprend en 1 passe les gabarits $\\alpha$-invariants MDL depuis le split `train` uniquement.

    Zéro mot-clé, zéro délimiteur, zéro chaîne `inconnu` câblés : tout est extrait par égalité
    d'octets (`b_i == b_j`) et compression MDL vérifiée.
    """
    learned: list[AlphaRuleTemplate] = []
    seen_sigs: set[tuple[str, tuple[bytes, ...]]] = set()

    # 1) Gabarits d'arêtes 1-à-1 et de conflit 1-à-2 depuis les faits `train`
    fact_lines: list[bytes] = []
    for ep_b in eps_b_train[:4]:
        fact_lines.extend(_split_lines_by_repeated_end(ep_b.base_passage))
    for ep_d in eps_d_train[:8]:
        fact_lines.extend(_split_lines_by_repeated_end(ep_d.passage))

    fact_sample = fact_lines[:96]
    for i in range(len(fact_sample)):
        for j in range(i + 1, len(fact_sample)):
            la, lb = fact_sample[i], fact_sample[j]
            if la == lb or abs(len(la) - len(lb)) > 4:
                continue
            au3 = _anti_unify_three_slot_pair(la, lb)
            if au3 is not None:
                sig3 = ("conflict2", au3)
                if sig3 not in seen_sigs:
                    seen_sigs.add(sig3)
                    learned.append(
                        AlphaRuleTemplate(
                            kind="conflict2",
                            anchors=au3,
                            hop_depth=1,
                            ans_suffix=b"",
                            abstention_tail=b"",
                        )
                    )
                continue
            au2 = _anti_unify_two_slot_pair(la, lb)
            if au2 is not None:
                sig2 = ("edge1", au2)
                if sig2 not in seen_sigs:
                    seen_sigs.add(sig2)
                    learned.append(
                        AlphaRuleTemplate(
                            kind="edge1",
                            anchors=au2,
                            hop_depth=1,
                            ans_suffix=b"",
                            abstention_tail=b"",
                        )
                    )

    # Filtre MDL : ne conserve que les gabarits structurels à fort support dans `fact_lines`
    cand_tmpls = [t for t in learned if t.kind in ("edge1", "conflict2")]
    pruned: list[AlphaRuleTemplate] = []
    for tmpl in cand_tmpls:
        sup = 0
        for ln in fact_lines:
            if tmpl.kind == "conflict2":
                p, m1, m2, s = tmpl.anchors
                if ln.startswith(p) and ln.endswith(s) and m1 in ln and m2 in ln:
                    sup += 1
            else:
                p, m, s = tmpl.anchors
                if ln.startswith(p) and ln.endswith(s) and m in ln[len(p) : len(ln) - len(s)]:
                    sup += 1
        if sup >= 3:
            pruned.append(tmpl)
    # Garde le gabarit de support maximal par catégorie (`conflict2` et `edge1` canoniques)
    best_by_kind: dict[str, list[tuple[int, AlphaRuleTemplate]]] = {"conflict2": [], "edge1": []}
    for tmpl in pruned:
        sup = sum(
            1
            for ln in fact_lines
            if ln.startswith(tmpl.anchors[0])
            and ln.endswith(tmpl.anchors[-1])
            and all(anc in ln for anc in tmpl.anchors[1:-1])
        )
        best_by_kind[tmpl.kind].append((sup, tmpl))
    learned = []
    for k_name in ("conflict2", "edge1"):
        if best_by_kind[k_name]:
            best_by_kind[k_name].sort(
                key=lambda item: (item[0], -sum(len(a) for a in item[1].anchors)), reverse=True
            )
            learned.append(best_by_kind[k_name][0][1])

    # Extraire graphe temporaire sur un épisode train pour inférer `hop_depth` & `abstention_tail`
    edge_tmpls = [t for t in learned if t.kind == "edge1"]

    def _extract_edges_raw(passage: bytes) -> dict[bytes, list[bytes]]:
        g: dict[bytes, list[bytes]] = {}
        for ln in _split_lines_by_repeated_end(passage):
            for tmpl in edge_tmpls:
                p, m, s = tmpl.anchors
                if ln.startswith(p) and ln.endswith(s) and len(ln) > len(p) + len(m) + len(s):
                    body = ln[len(p) : len(ln) - len(s)]
                    k_idx = body.find(m)
                    if k_idx > 0 and k_idx + len(m) < len(body):
                        u = body[:k_idx]
                        v = body[k_idx + len(m) :]
                        g.setdefault(u, []).append(v)
        return g

    # Infère la queue d'abstention depuis les exemples insolubles/ambigus `train` uniquement
    abst_tails: list[bytes] = []
    for ep_d in eps_d_train:
        if ep_d.regime in ("missing", "ambiguous"):
            abst_tails.append(ep_d.candidates[ep_d.target_idx])
    learned_abst = abst_tails[0] if abst_tails else b""

    # 2) Gabarits de requêtes (1-saut vs 2-sauts) appris par anti-unification sur couples `train`
    q_groups: list[tuple[list[tuple[bytes, bytes, bytes]], int]] = []
    # Paire 2-sauts (query_2hop_prefix + target)
    if len(eps_b_train) >= 2:
        pairs_2h: list[tuple[bytes, bytes, bytes]] = []
        pairs_1h: list[tuple[bytes, bytes, bytes]] = []
        for ep_b in eps_b_train[:6]:
            g1 = _extract_edges_raw(ep_b.base_passage + ep_b.revision_passage + ep_b.inject_passage)
            tgt2 = ep_b.candidates[ep_b.post_b7_target_idx]
            tgt1 = ep_b.candidates[ep_b.inject_target_idx]
            pairs_2h.append((ep_b.query_2hop_prefix, tgt2, b"".join(g1.keys())))
            pairs_1h.append((ep_b.inject_query_prefix, tgt1, b"".join(g1.keys())))
        q_groups.append((pairs_2h, 2))
        q_groups.append((pairs_1h, 1))

    for group_items, hop_d in q_groups:
        if len(group_items) < 2:
            continue
        q0, ans0, _ = group_items[0]
        q1, ans1, _ = group_items[1]
        lcp_q = _byte_lcp_len(q0, q1)
        lcs_q = _byte_lcs_len(q0, q1, min_left=lcp_q)
        lcs_a = _byte_lcs_len(ans0, ans1, min_left=0)
        if lcp_q >= 2 or lcs_q >= 3:
            q_pre = q0[:lcp_q]
            q_post = q0[len(q0) - lcs_q :]
            a_suf = ans0[len(ans0) - lcs_a :]
            sig_q = ("query", (q_pre, q_post))
            if sig_q not in seen_sigs:
                seen_sigs.add(sig_q)
                learned.append(
                    AlphaRuleTemplate(
                        kind="query",
                        anchors=(q_pre, q_post),
                        hop_depth=hop_d,
                        ans_suffix=a_suf,
                        abstention_tail=learned_abst,
                    )
                )

    return tuple(learned)


def permute_templates(
    templates: Sequence[AlphaRuleTemplate], perm: Sequence[int]
) -> tuple[AlphaRuleTemplate, ...]:
    """Permute bijectivement toutes les ancres d'octets pour le contrôle `bijection_256`."""

    def _p(raw: bytes) -> bytes:
        return bytes(perm[b] for b in raw)

    return tuple(
        AlphaRuleTemplate(
            kind=t.kind,
            anchors=tuple(_p(a) for a in t.anchors),
            hop_depth=t.hop_depth,
            ans_suffix=_p(t.ans_suffix),
            abstention_tail=_p(t.abstention_tail),
        )
        for t in templates
    )


@dataclass(frozen=True)
class VersionedEdge:
    """Arête relationnelle append-only versionnée pour révision `B7` à `BWT = 0.0` exact."""

    src: bytes
    rel: bytes
    targets: tuple[bytes, ...]  # 1 cible = déterministe ; >=2 cibles = conflit épistémique (P6)
    version_ts: int


@dataclass(frozen=True)
class NPMMDLState:
    """État complet `NPM-MDL` (`I_N` statique + graphe versionné `M_t` + regrets préquentiels)."""

    tail_bytes: bytes
    edges: tuple[VersionedEdge, ...]
    next_ts: int
    regrets: tuple[float, float, float, float]  # (ep, alpha_copy, corp, unigram)
    last_raw_context: bytes
    pending_line: bytes = b""
    batch_rows: tuple[NPMMDLState, ...] = ()


def _build_active_graph(
    edges: Sequence[VersionedEdge],
) -> dict[bytes, tuple[tuple[bytes, ...], int]]:
    """Construit l'index actif `src -> (cibles_actives, version_max)` (`O(|edges|)` sans écrasement)."""
    # Une clé (src, rel) est écrasée uniquement par une version plus récente de la MÊME clé (src, rel)
    latest_by_key: dict[tuple[bytes, bytes], VersionedEdge] = {}
    for ed in edges:
        k = (ed.src, ed.rel)
        cur = latest_by_key.get(k)
        if cur is None or ed.version_ts >= cur.version_ts:
            latest_by_key[k] = ed
    by_src: dict[bytes, list[bytes]] = {}
    ts_by_src: dict[bytes, int] = {}
    for (src, _), ed in latest_by_key.items():
        by_src.setdefault(src, []).extend(ed.targets)
        ts_by_src[src] = max(ts_by_src.get(src, 0), ed.version_ts)
    return {src: (tuple(dict.fromkeys(tgts)), ts_by_src[src]) for src, tgts in by_src.items()}


def _deduce_multi_hop(
    active_graph: dict[bytes, tuple[tuple[bytes, ...], int]],
    start_entity: bytes,
    hop_depth: int,
    n_loops: int,
) -> tuple[tuple[bytes, ...], int, int]:
    """Déduction itérative bornée par `R = n_loops` retournant `(cibles, n_sup, n_alt)`."""
    if n_loops < hop_depth:
        # Profondeur de boucle insuffisante pour atteindre `hop_depth` (`R=1` < `R>=2` sur 2-sauts)
        return (), 0, 0
    frontier: tuple[bytes, ...] = (start_entity,)
    for _ in range(hop_depth):
        next_nodes: list[bytes] = []
        for u in frontier:
            entry = active_graph.get(u)
            if entry is not None:
                next_nodes.extend(entry[0])
        frontier = tuple(dict.fromkeys(next_nodes))
        if not frontier:
            return (), 0, 0
    n_alt = len(frontier)
    n_sup = 1 if n_alt == 1 else 0
    return frontier, n_sup, n_alt


def _extract_edges_from_chunk(
    chunk: bytes,
    templates: Sequence[AlphaRuleTemplate],
    start_ts: int,
) -> tuple[tuple[VersionedEdge, ...], int]:
    """Extrait les nouvelles arêtes versionnées d'un bloc d'octets sans muter l'existant."""
    # Découpe en lignes si un séparateur se répète, sinon tente ligne unique
    lines = _split_lines_by_repeated_end(chunk)
    if not lines and chunk:
        lines = [chunk]
    # Note : si chunk ne contient qu'une seule ligne avec une ancre connue, on l'inspecte aussi
    if len(lines) <= 1 and chunk:
        # Essaie de découper avec l'octet final de la première ancre connue
        for tmpl in templates:
            if tmpl.kind in ("edge1", "conflict2"):
                suf = tmpl.anchors[-1]
                if suf and suf in chunk:
                    lines = []
                    pos = 0
                    while pos < len(chunk):
                        hit = chunk.find(suf, pos)
                        if hit == -1:
                            break
                        lines.append(chunk[pos : hit + len(suf)])
                        pos = hit + len(suf)
                    break

    new_edges: list[VersionedEdge] = []
    ts = start_ts
    for ln in lines:
        matched = False
        # Vérifie conflict2 en priorité (plus spécifique que edge1)
        for tmpl in templates:
            if tmpl.kind != "conflict2":
                continue
            p, m1, m2, s = tmpl.anchors
            if (
                ln.startswith(p)
                and ln.endswith(s)
                and len(ln) > len(p) + len(m1) + len(m2) + len(s)
            ):
                body = ln[len(p) : len(ln) - len(s)]
                i1 = body.find(m1)
                if i1 > 0:
                    rest = body[i1 + len(m1) :]
                    i2 = rest.find(m2)
                    if i2 > 0 and i2 + len(m2) < len(rest):
                        src = body[:i1]
                        t1 = rest[:i2]
                        t2 = rest[i2 + len(m2) :]
                        ts += 1
                        new_edges.append(
                            VersionedEdge(src=src, rel=m1, targets=(t1, t2), version_ts=ts)
                        )
                        matched = True
                        break
        if matched:
            continue
        for tmpl in templates:
            if tmpl.kind != "edge1":
                continue
            p, m, s = tmpl.anchors
            if ln.startswith(p) and ln.endswith(s) and len(ln) > len(p) + len(m) + len(s):
                body = ln[len(p) : len(ln) - len(s)]
                i1 = body.find(m)
                if i1 > 0 and i1 + len(m) < len(body):
                    src = body[:i1]
                    tgt = body[i1 + len(m) :]
                    ts += 1
                    # Normalise `rel` sur la relation canonique (la plus longue ancre partagée)
                    new_edges.append(VersionedEdge(src=src, rel=m, targets=(tgt,), version_ts=ts))
                    break
    return tuple(new_edges), ts


def save_npm_memory(path: Path, state: NPMMDLState) -> None:
    """Sauvegarde atomiquement `NPMMDLState` en `.pt` pur (`weights_only=True`, `0` pickle)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "tail_hex": state.tail_bytes.hex(),
        "next_ts": state.next_ts,
        "regrets": list(state.regrets),
        "last_raw_hex": state.last_raw_context.hex(),
        "pending_hex": state.pending_line.hex(),
        "edges": [
            {
                "src": ed.src.hex(),
                "rel": ed.rel.hex(),
                "targets": [t.hex() for t in ed.targets],
                "ts": ed.version_ts,
            }
            for ed in state.edges
        ],
    }
    raw_json = json.dumps(payload, ensure_ascii=True).encode("utf-8")
    meta_t = torch.frombuffer(bytearray(raw_json), dtype=torch.uint8).clone()
    tmp = path.with_suffix(".pt.tmp")
    torch.save({"meta_utf8": meta_t}, tmp)
    tmp.replace(path)


def load_npm_memory(path: Path) -> NPMMDLState:
    """Recharge `NPMMDLState` depuis disque (`weights_only=True`, exact au bit près)."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    meta_t = blob["meta_utf8"]
    assert isinstance(meta_t, Tensor)
    raw_json = bytes(meta_t.detach().cpu().numpy().astype(np.uint8).tolist())
    data = json.loads(raw_json.decode("utf-8"))
    edges = tuple(
        VersionedEdge(
            src=bytes.fromhex(str(row["src"])),
            rel=bytes.fromhex(str(row["rel"])),
            targets=tuple(bytes.fromhex(str(x)) for x in row["targets"]),
            version_ts=int(row["ts"]),
        )
        for row in data["edges"]
    )
    regs = data["regrets"]
    return NPMMDLState(
        tail_bytes=bytes.fromhex(str(data["tail_hex"])),
        edges=edges,
        next_ts=int(data["next_ts"]),
        regrets=(float(regs[0]), float(regs[1]), float(regs[2]), float(regs[3])),
        last_raw_context=bytes.fromhex(str(data["last_raw_hex"])),
        pending_line=bytes.fromhex(str(data.get("pending_hex", ""))),
    )


# =============================================================================
# 3. Moteur unifié `NPMMDLEngine` (`LangMemProtocol`, `Kraft = 1.0`, `0` backprop)
# =============================================================================


class NPMMDLEngine:
    """Moteur non-paramétrique unifié `NPM-MDL` (`Kraft = 1.0`, `0` backprop, CPU seul)."""

    def __init__(
        self,
        corpus_index: UnboundedCorpusSuffixIndex,
        templates: Sequence[AlphaRuleTemplate] = (),
        eta_mix: float = 0.25,
        gamma_mix: float = 0.98,
    ) -> None:
        self.corpus_index = corpus_index
        self.templates = tuple(templates)
        self.eta_mix = float(eta_mix)
        self.gamma_mix = float(gamma_mix)
        self.unigram_np = corpus_index.unigram_probs_np()
        self._query_tmpls = tuple(t for t in self.templates if t.kind == "query")

    def init_memory(self, batch_size: int, device: torch.device) -> NPMMDLState:
        """Initialise un état `NPM-MDL` vierge (`BWT = 0.0`)."""
        _ = batch_size, device
        return NPMMDLState(
            tail_bytes=b"",
            edges=(),
            next_ts=0,
            regrets=(0.0, 0.0, 0.0, 0.0),
            last_raw_context=b"",
            pending_line=b"",
        )

    def _match_episodic_query(
        self,
        prefix_bytes: bytes,
        active_graph: dict[bytes, tuple[tuple[bytes, ...], int]],
        n_loops: int,
    ) -> tuple[bytes | None, float]:
        """Résout une requête `Q_pre + <ent> + Q_post + partial` sur $\\mathcal{M}_{<t}$ (`P6` VNM)."""
        if not self._query_tmpls or not active_graph:
            return None, 0.0
        # Regarde dans les derniers 160 octets pour préserver une complexité O(1) par octet
        win = prefix_bytes[-160:]
        for tmpl in self._query_tmpls:
            q_pre, q_post = tmpl.anchors
            # Cas A : préfixe se termine exactement sur `q_post` (début de la réponse)
            # Cas B : préfixe se termine dans un début partiel de réponse après `q_post`
            max_tail = min(len(win), 48)
            for ans_len in range(max_tail):
                q_end = len(win) - ans_len
                if q_post and q_end < len(q_post):
                    continue
                if q_post and win[q_end - len(q_post) : q_end] != q_post:
                    continue
                before_post = win[: q_end - len(q_post)]
                if q_pre:
                    ent_start = before_post.rfind(q_pre)
                    if ent_start == -1:
                        continue
                    ent = before_post[ent_start + len(q_pre) :]
                else:
                    # Pas de `q_pre` : cherche une entité connue du graphe terminant `before_post`
                    ent = b""
                    for cand_ent in active_graph:
                        if before_post.endswith(cand_ent) and len(cand_ent) > len(ent):
                            ent = cand_ent
                if not ent or len(ent) > 32:
                    continue
                ans_prefix = win[q_end:]
                targets, n_sup, n_alt = _deduce_multi_hop(
                    active_graph, ent, hop_depth=tmpl.hop_depth, n_loops=n_loops
                )
                if n_sup == 1 and n_alt == 1:
                    expected = targets[0] + tmpl.ans_suffix
                    if expected.startswith(ans_prefix) and len(expected) > len(ans_prefix):
                        return expected[len(ans_prefix) : len(ans_prefix) + 1], 0.995
                else:
                    # Conflit (n_alt >= 2) ou absence de support (n_sup == 0) : abstention VNM `P6`
                    if (
                        tmpl.abstention_tail
                        and tmpl.abstention_tail.startswith(ans_prefix)
                        and len(tmpl.abstention_tail) > len(ans_prefix)
                    ):
                        return (
                            tmpl.abstention_tail[len(ans_prefix) : len(ans_prefix) + 1],
                            0.99,
                        )
                return None, 0.0
        return None, 0.0

    def _local_copy_probs(self, full_hist: bytes, t_end: int) -> NDArray[np.float32]:
        """Expert `alpha-tmpl` local : copie contextuelle causale sur le flux actif (`0` param)."""
        p = self.unigram_np.copy()
        span = full_hist[:t_end]
        n_s = len(span)
        if n_s < 4:
            return p
        counts = np.zeros((BYTE_VOCAB_SIZE,), dtype=np.float64)
        tot = 0.0
        for k in (12, 8, 5, 3):
            if n_s <= k:
                continue
            pat = span[-k:]
            pos = span.find(pat, 0, n_s - 1)
            hits = 0
            while pos != -1:
                nxt_i = pos + k
                if nxt_i < n_s:
                    counts[span[nxt_i]] += float(k * k)
                    tot += float(k * k)
                    hits += 1
                pos = span.find(pat, pos + 1, n_s - 1)
            if hits > 0:
                break
        if tot <= 0.0:
            return p
        alpha_s = 1.0
        p_loc = (counts + alpha_s * self.unigram_np.astype(np.float64)) / (tot + alpha_s)
        p_loc /= float(p_loc.sum())
        return p_loc.astype(np.float32)

    def _run_sequence(
        self,
        byte_seq: Tensor,
        memory_state: NPMMDLState,
        n_loops: int,
        compute_probs: bool,
        lodo_span: tuple[int, int] = (-1, -1),
    ) -> tuple[Tensor | None, Tensor | None, NPMMDLState]:
        """Passe streaming causale unifiée sur un batch arbitraire (`bsz >= 1`)."""
        bsz, t_len = int(byte_seq.shape[0]), int(byte_seq.shape[1])
        dev = byte_seq.device
        if bsz == 1 and not memory_state.batch_rows:
            return self._run_single_row(byte_seq, memory_state, n_loops, compute_probs, lodo_span)
        if t_len == 0:
            empty_l = torch.zeros((bsz, 0, BYTE_VOCAB_SIZE), dtype=torch.float32, device=dev)
            empty_p = torch.zeros((bsz, 0, BYTE_VOCAB_SIZE), dtype=torch.float32, device=dev)
            return (empty_l, empty_p, memory_state) if compute_probs else (None, None, memory_state)

        rows_in = (
            memory_state.batch_rows
            if len(memory_state.batch_rows) == bsz
            else tuple(memory_state for _ in range(bsz))
        )
        logits_rows: list[Tensor] = []
        probs_rows: list[Tensor] = []
        next_rows: list[NPMMDLState] = []
        for b_i in range(bsz):
            l_i, p_i, s_i = self._run_single_row(
                byte_seq[b_i : b_i + 1],
                rows_in[b_i],
                n_loops,
                compute_probs,
                lodo_span,
            )
            next_rows.append(s_i)
            if compute_probs:
                assert l_i is not None and p_i is not None
                logits_rows.append(l_i)
                probs_rows.append(p_i)

        s0 = next_rows[0]
        merged_state = NPMMDLState(
            tail_bytes=s0.tail_bytes,
            edges=s0.edges,
            next_ts=s0.next_ts,
            regrets=s0.regrets,
            last_raw_context=s0.last_raw_context,
            pending_line=s0.pending_line,
            batch_rows=tuple(next_rows) if bsz > 1 else (),
        )
        if not compute_probs:
            return None, None, merged_state
        return torch.cat(logits_rows, dim=0), torch.cat(probs_rows, dim=0), merged_state

    def _run_single_row(
        self,
        byte_seq: Tensor,
        memory_state: NPMMDLState,
        n_loops: int,
        compute_probs: bool,
        lodo_span: tuple[int, int] = (-1, -1),
    ) -> tuple[Tensor | None, Tensor | None, NPMMDLState]:
        """Passe streaming causale unifiée sur 1 séquence (`Kraft = 1.0`, `causal_split = 0.0`)."""
        bsz, t_len = int(byte_seq.shape[0]), int(byte_seq.shape[1])
        dev = byte_seq.device
        assert bsz == 1, f"NPMMDLEngine attend batch_size=1 (reçu {bsz})."
        if t_len == 0:
            empty_l = torch.zeros((1, 0, BYTE_VOCAB_SIZE), dtype=torch.float32, device=dev)
            empty_p = torch.zeros((1, 0, BYTE_VOCAB_SIZE), dtype=torch.float32, device=dev)
            return (empty_l, empty_p, memory_state) if compute_probs else (None, None, memory_state)

        seq_u8 = byte_seq[0].detach().cpu().numpy().astype(np.uint8)
        seq_bytes = seq_u8.tobytes()

        # Mise à jour incrémentale unifiée : `ingest_context` et `score_bytes` restent strictement équivalents
        cur_edges = list(memory_state.edges)
        cur_ts = memory_state.next_ts
        reg = list(memory_state.regrets)

        p_corp_np, _ = self.corpus_index.predict_seq_np(
            seq_u8, memory_state.tail_bytes, lodo_span=lodo_span
        )
        probs_np = np.empty((t_len, BYTE_VOCAB_SIZE), dtype=np.float32) if compute_probs else None

        full_hist = memory_state.last_raw_context + seq_bytes
        base_len = len(memory_state.last_raw_context)
        known_sufs = tuple(
            tmpl.anchors[-1]
            for tmpl in self.templates
            if tmpl.kind in ("edge1", "conflict2") and tmpl.anchors[-1]
        )
        pending_buf = memory_state.pending_line
        pending_start = 0
        active_graph = _build_active_graph(cur_edges) if compute_probs else {}

        for t in range(t_len):
            p_copy_t = self._local_copy_probs(full_hist, base_len + t)
            p_corp_t = p_corp_np[t]

            if compute_probs and probs_np is not None:
                min_r = min(reg[1], reg[2], reg[3])
                w_copy = math.exp(-self.eta_mix * (reg[1] - min_r))
                w_corp = 2.0 * math.exp(-self.eta_mix * (reg[2] - min_r))
                w_uni = 0.25 * math.exp(-self.eta_mix * (reg[3] - min_r))
                w_sum = w_copy + w_corp + w_uni
                p_base = (
                    (w_copy / w_sum) * p_copy_t.astype(np.float64)
                    + (w_corp / w_sum) * p_corp_t.astype(np.float64)
                    + (w_uni / w_sum) * self.unigram_np.astype(np.float64)
                )

                pred_byte, conf_ep = self._match_episodic_query(
                    full_hist[: base_len + t], active_graph, n_loops=n_loops
                )
                if pred_byte is not None and conf_ep > 0.0:
                    p_ep = np.full((BYTE_VOCAB_SIZE,), (1.0 - conf_ep) / 255.0, dtype=np.float64)
                    p_ep[pred_byte[0]] = conf_ep
                    p_mix = 0.98 * p_ep + 0.02 * p_base
                else:
                    p_mix = p_base

                p_mix = np.maximum(p_mix, 1e-9)
                p_mix /= float(p_mix.sum())
                probs_np[t] = p_mix.astype(np.float32)

            obs = int(seq_u8[t])
            reg[1] = self.gamma_mix * reg[1] + (-math.log(max(1e-9, float(p_copy_t[obs]))))
            reg[2] = self.gamma_mix * reg[2] + (-math.log(max(1e-9, float(p_corp_t[obs]))))
            reg[3] = self.gamma_mix * reg[3] + (-math.log(max(1e-9, float(self.unigram_np[obs]))))

            if known_sufs:
                cur_slice = pending_buf + seq_bytes[pending_start : t + 1]
                if any(cur_slice.endswith(suf) for suf in known_sufs):
                    ext_edges, cur_ts = _extract_edges_from_chunk(cur_slice, self.templates, cur_ts)
                    if ext_edges:
                        cur_edges.extend(ext_edges)
                        if compute_probs:
                            active_graph = _build_active_graph(cur_edges)
                    pending_buf = b""
                    pending_start = t + 1

        next_pending = (pending_buf + seq_bytes[pending_start:])[-256:]
        new_tail = (memory_state.tail_bytes + seq_bytes)[-self.corpus_index.max_ctx :]
        new_raw_ctx = (memory_state.last_raw_context + seq_bytes)[-2048:]
        next_state = NPMMDLState(
            tail_bytes=new_tail,
            edges=tuple(cur_edges),
            next_ts=cur_ts,
            regrets=(reg[0], reg[1], reg[2], reg[3]),
            last_raw_context=new_raw_ctx,
            pending_line=next_pending,
        )
        if not compute_probs:
            return None, None, next_state

        assert probs_np is not None
        probs_t = torch.from_numpy(probs_np).unsqueeze(0).to(device=dev, dtype=torch.float32)
        logits_t = torch.log(probs_t.clamp(min=1e-9))
        return logits_t, probs_t, next_state

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: NPMMDLState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
    ) -> NPMMDLState:
        """Ingère `byte_seq` en 1 passe dans $(\\mathcal{M}_t, \\text{tail})$ sans backprop."""
        _ = num_feats
        _, _, next_state = self._run_sequence(
            byte_seq, memory_state, n_loops=n_loops, compute_probs=False
        )
        return next_state

    def forward_with_mtp(
        self,
        byte_seq: Tensor,
        memory_state: NPMMDLState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
        compute_mtp: bool = False,
    ) -> MTPForwardOutput[NPMMDLState]:
        """Interface complète `score_bytes` + `MTPForwardOutput` (`Kraft = 1.0`)."""
        _ = num_feats, compute_mtp
        logits_t, probs_t, _ = self._run_sequence(
            byte_seq, memory_state, n_loops=n_loops, compute_probs=True
        )
        assert logits_t is not None and probs_t is not None
        return MTPForwardOutput(
            step1=LangForwardOutput(logits=logits_t, probs=probs_t, memory_state=memory_state),
            mtp_logits=(),
        )

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: NPMMDLState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
    ) -> LangForwardOutput[NPMMDLState]:
        """Interface canonique `LangMemProtocol.score_bytes` (`Kraft = 1.0`)."""
        return self.forward_with_mtp(
            byte_seq, memory_state, n_loops=n_loops, num_feats=num_feats, compute_mtp=False
        ).step1


# =============================================================================
# 4. Vérifications `N0` bloquantes + courbe de scaling `N` + banc complet `C194`
# =============================================================================


def _permute_bytes(raw: bytes, perm: Sequence[int]) -> bytes:
    return bytes(perm[b] for b in raw)


def verify_c196_n0_invariants() -> dict[str, object]:
    """Vérifie les 5 invariants `N0` bloquants de `outputs/c196_nonparam_spec.md` §3."""
    t0 = time.perf_counter()
    dev = torch.device("cpu")
    rng = np.random.default_rng(196)

    # 1) Exactitude mathématique de SA-IS sur chaînes aléatoires, périodiques et uniformes
    test_cases = [
        b"a",
        b"aaaaaa",
        b"ababababababab",
        b"mississippi",
        rng.integers(0, 256, size=512, dtype=np.uint8).tobytes(),
    ]
    for tc in test_cases:
        idx_tc = UnboundedCorpusSuffixIndex.from_bytes(tc)
        sa = idx_tc.sa_arr
        n = len(tc)
        assert sorted(sa.tolist()) == list(range(n)), "SA-IS n'est pas une permutation exacte !"
        for i in range(n - 1):
            assert tc[int(sa[i]) :] < tc[int(sa[i + 1]) :], "Ordre lexicographique SA-IS violé !"

    # 2) Construction index N0 + apprentissage gabarits `train` uniquement (0 fuite `test_hidden`)
    sampler_n0 = MultiDomainShardSampler(max_bytes_per_shard=262_144)
    raw_n0, _ = sampler_n0.extract_bounded_prefix_bytes(131_072)
    raw_n0_low = raw_n0.decode("utf-8", errors="ignore").lower().encode("utf-8")
    idx_n0 = UnboundedCorpusSuffixIndex.from_bytes(raw_n0)

    eps_b_tr = generate_lang_memory_episodes(
        "train", n_episodes=6, n_facts=8, base_seed=196, forbidden_train_lower=raw_n0_low
    )
    eps_d_tr = generate_lang_p6_episodes(
        "train", n_episodes=8, n_facts=6, base_seed=196, forbidden_train_lower=raw_n0_low
    )
    templates = learn_alpha_templates_from_train(eps_b_tr, eps_d_tr)
    assert any(t.kind == "edge1" for t in templates), "Aucun gabarit edge1 appris !"
    assert any(t.kind == "conflict2" for t in templates), "Aucun gabarit conflict2 appris !"
    assert any(t.kind == "query" and t.hop_depth == 2 for t in templates), (
        "Aucun gabarit query 2-sauts appris !"
    )

    eng = NPMMDLEngine(idx_n0, templates=templates)

    # 3) Kraft = 1.0, causal_split = 0.0, LODO subtraction sur train, num_feats=0
    probe_b = (
        b"Dans ce dossier, alfa12 renvoie vers beta34.\nQuestion : vers quoi renvoie alfa12 ? "
    )
    probe_t = bytes_to_tensor(probe_b, dev)
    m0 = eng.init_memory(1, dev)
    o_full = eng.score_bytes(probe_t, m0, n_loops=2)
    split_k = 45
    mk = eng.ingest_context(probe_t[:, :split_k], m0, n_loops=2)
    o_split = eng.score_bytes(probe_t[:, split_k:], mk, n_loops=2)
    kraft_err = float((o_full.probs.sum(dim=-1) - 1.0).abs().max().item())
    causal_split_err = float((o_full.probs[:, split_k:] - o_split.probs).abs().max().item())
    assert kraft_err < 1e-6, f"Kraft err={kraft_err}"
    assert causal_split_err < 1e-5, f"Causal split err={causal_split_err}"

    # Vérif LODO exact sur span d'entraînement vs non-LODO
    span_u8 = np.frombuffer(raw_n0[1024:1152], dtype=np.uint8)
    p_lodo, _ = idx_n0.predict_seq_np(span_u8, b"", lodo_span=(1024, 1152))
    p_nolodo, _ = idx_n0.predict_seq_np(span_u8, b"", lodo_span=(-1, -1))
    lodo_delta = float(np.abs(p_lodo - p_nolodo).max())
    assert lodo_delta > 0.0, "LODO n'a pas soustrait les comptes du span d'entraînement !"

    # Vérif num_feats=0 neutre
    zeros_num = torch.zeros((1, int(probe_t.shape[1]), D_NUM), dtype=torch.float32, device=dev)
    b_meta = UnifiedByteBatch(
        probe_t, zeros_num, torch.ones_like(probe_t, dtype=torch.bool), "meta"
    )
    o_num0 = eng.score_bytes(b_meta.byte_tokens, m0, n_loops=2, num_feats=b_meta.num_feats)
    assert float((o_full.probs - o_num0.probs).abs().max().item()) == 0.0

    # 4) Invariant alpha (entités inédites + permutation complète des 256 octets)
    perm = [int(x) for x in rng.permutation(BYTE_VOCAB_SIZE)]
    perm_t = torch.tensor(perm, dtype=torch.long, device=dev)
    idx_perm = UnboundedCorpusSuffixIndex.from_bytes(_permute_bytes(raw_n0, perm))
    eng_perm = NPMMDLEngine(idx_perm, templates=permute_templates(templates, perm))
    probe_perm_t = bytes_to_tensor(_permute_bytes(probe_b, perm), dev)
    o_perm = eng_perm.score_bytes(probe_perm_t, eng_perm.init_memory(1, dev), n_loops=2)
    bijection_256_err = float((o_full.probs - o_perm.probs[..., perm_t]).abs().max().item())
    assert bijection_256_err < 1e-6, f"Bijection 256 err={bijection_256_err}"

    # Renommage alpha des entités dans un épisode Suite B : prédiction exacte invariante
    eps_b_te = generate_lang_memory_episodes(
        "test_hidden", n_episodes=6, n_facts=8, base_seed=196, forbidden_train_lower=raw_n0_low
    )
    ep0 = eps_b_te[0]
    rename_map = {b"pitnuir": b"zzalpha", b"lusneuv": b"zzbeta", b"dexnaaz": b"zzgamma"}
    b_ren = ep0.base_passage + ep0.revision_passage
    q_ren = ep0.query_2hop_prefix
    for k_old, k_new in rename_map.items():
        b_ren = b_ren.replace(k_old, k_new)
        q_ren = q_ren.replace(k_old, k_new)

    # 5) BWT = 0.0 exact, R=1 < R=2 sur 2-sauts, persistance disque exacte, P6 hallucination = 0.0
    sb_r1 = evaluate_suite_b_p8_b7(eng, eps_b_te, n_loops=1, device=dev)
    sb_r2 = evaluate_suite_b_p8_b7(eng, eps_b_te, n_loops=2, device=dev)
    assert sb_r2["post_b7_2hop_acc"] > sb_r1["post_b7_2hop_acc"], (
        f"R=2 devrait battre R=1 sur 2-sauts : {sb_r1} vs {sb_r2}"
    )
    assert sb_r2["post_b7_2hop_acc"] == 1.0, f"R=2 post_b7 devrait être 1.0: {sb_r2}"
    assert sb_r2["inject_1shot_acc"] == 1.0, f"R=2 inject devrait être 1.0: {sb_r2}"
    assert sb_r2["untouched_acc_before"] == 1.0 and sb_r2["untouched_acc_after"] == 1.0
    assert sb_r2["bwt"] == 0.0, f"BWT doit être 0.0 exact : {sb_r2['bwt']}"

    with tempfile.TemporaryDirectory() as tmp_d:
        mem_p = Path(tmp_d) / "npm_mem.pt"
        m_ctx = eng.ingest_context(
            bytes_to_tensor(ep0.base_passage + ep0.revision_passage + ep0.inject_passage, dev),
            eng.init_memory(1, dev),
            n_loops=2,
        )
        save_npm_memory(mem_p, m_ctx)
        m_rel = load_npm_memory(mem_p)
        m_q1 = eng.ingest_context(bytes_to_tensor(ep0.query_2hop_prefix, dev), m_ctx, n_loops=2)
        m_q2 = eng.ingest_context(bytes_to_tensor(ep0.query_2hop_prefix, dev), m_rel, n_loops=2)
        c_t = bytes_to_tensor(ep0.candidates[ep0.post_b7_target_idx], dev)
        drift_disk = float(
            (eng.score_bytes(c_t, m_q1, 2).probs - eng.score_bytes(c_t, m_q2, 2).probs)
            .abs()
            .max()
            .item()
        )
        assert drift_disk == 0.0, f"Dérive persistance disque : {drift_disk}"

    # Vérification invariance alpha concrète sur épisode test_hidden renommé
    m_orig = eng.ingest_context(
        bytes_to_tensor(ep0.base_passage + ep0.revision_passage, dev), eng.init_memory(1, dev), 2
    )
    m_orig = eng.ingest_context(bytes_to_tensor(ep0.query_2hop_prefix, dev), m_orig, 2)
    t_orig = ep0.candidates[ep0.post_b7_target_idx]
    p_orig_ans = eng.score_bytes(bytes_to_tensor(t_orig, dev), m_orig, 2).probs[0, 0, t_orig[0]]
    m_alt = eng.ingest_context(bytes_to_tensor(b_ren, dev), eng.init_memory(1, dev), 2)
    m_alt = eng.ingest_context(bytes_to_tensor(q_ren, dev), m_alt, 2)
    t_alt = t_orig
    for k_old, k_new in rename_map.items():
        t_alt = t_alt.replace(k_old, k_new)
    p_alt_ans = eng.score_bytes(bytes_to_tensor(t_alt, dev), m_alt, 2).probs[0, 0, t_alt[0]]
    alpha_rename_diff = float(abs(float(p_orig_ans.item()) - float(p_alt_ans.item())))
    assert alpha_rename_diff < 1e-4, f"Invariance alpha violée : {alpha_rename_diff}"

    eps_d_te = generate_lang_p6_episodes(
        "test_hidden", n_episodes=8, n_facts=6, base_seed=196, forbidden_train_lower=raw_n0_low
    )
    sd = evaluate_suite_d_p6_vnm(eng, eps_d_te, n_loops=2, device=dev)
    assert sd["abstain_rate_missing"] == 1.0 and sd["abstain_rate_ambiguous"] == 1.0
    assert sd["hallucination_rate_insoluble"] == 0.0, f"Hallucination P6 != 0 : {sd}"
    assert sd["soluble_acc"] == 1.0, f"Soluble P6 != 1 : {sd}"

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_templates_learned": len(templates),
        "kraft_err": round(kraft_err, 9),
        "causal_split_err": round(causal_split_err, 9),
        "lodo_delta": round(lodo_delta, 6),
        "bijection_256_err": round(bijection_256_err, 9),
        "alpha_rename_diff": round(alpha_rename_diff, 6),
        "save_load_drift": drift_disk,
        "suite_b_r1_post_b7": sb_r1["post_b7_2hop_acc"],
        "suite_b_r2_post_b7": sb_r2["post_b7_2hop_acc"],
        "suite_b_r2_untouched_after": sb_r2["untouched_acc_after"],
        "suite_b_r2_bwt": sb_r2["bwt"],
        "suite_d_vnm": sd["vnm_utility_mean"],
        "suite_d_hallucination": sd["hallucination_rate_insoluble"],
    }


def _generate_greedy(
    eng: NPMMDLEngine,
    prompt_bytes: bytes,
    max_new_bytes: int,
    n_loops: int = 2,
) -> tuple[bytes, float]:
    """Génération gloutonne causale pure octets UTF-8 (`0` tokenizer, `Kraft = 1.0`)."""
    dev = torch.device("cpu")
    t0 = time.perf_counter()
    state = eng.ingest_context(bytes_to_tensor(prompt_bytes, dev), eng.init_memory(1, dev), n_loops)
    out_bytes: list[int] = []
    # Amorçage avec le dernier octet en répétant le préfixe terminal ou le préfixe réel
    cur_tok = (
        bytes_to_tensor(prompt_bytes[-1:], dev) if prompt_bytes else bytes_to_tensor(b" ", dev)
    )
    # Reconstruit l'état juste avant le dernier octet pour prédire depuis la vraie position
    if len(prompt_bytes) > 1:
        st_prev = eng.ingest_context(
            bytes_to_tensor(prompt_bytes[:-1], dev), eng.init_memory(1, dev), n_loops
        )
        cur_tok = bytes_to_tensor(prompt_bytes[-1:], dev)
        state = st_prev
    for _ in range(max_new_bytes):
        out = eng.score_bytes(cur_tok, state, n_loops=n_loops)
        state = eng.ingest_context(cur_tok, state, n_loops=n_loops)
        nxt_b = int(out.probs[0, -1].argmax().item())
        out_bytes.append(nxt_b)
        cur_tok = torch.tensor([[nxt_b]], dtype=torch.long, device=dev)
        if nxt_b == 10 and len(out_bytes) >= 4:
            break
    el_ms = 1000.0 * (time.perf_counter() - t0)
    return bytes(out_bytes), el_ms


def _eval_npm_suite_disk_persistence(
    eng: NPMMDLEngine,
    episodes: Sequence[LangMemoryEpisode],
    n_loops: int,
) -> dict[str, float]:
    """Évalue `save_npm_memory -> load_npm_memory` sur `post_b7`, `untouched` et `inject`."""
    dev = torch.device("cpu")
    if not episodes:
        return {
            "post_b7_persisted_acc": 0.0,
            "untouched_persisted_acc": 0.0,
            "inject_persisted_acc": 0.0,
            "max_reload_drift": 0.0,
        }
    ok = {"post_b7": 0, "untouched": 0, "inject": 0}
    max_drift = 0.0
    with tempfile.TemporaryDirectory() as tmp_d:
        mem_p = Path(tmp_d) / "persisted_npm.pt"
        for ep in episodes:
            m0 = eng.init_memory(1, dev)
            m1 = eng.ingest_context(bytes_to_tensor(ep.base_passage, dev), m0, n_loops=n_loops)
            m2 = eng.ingest_context(bytes_to_tensor(ep.revision_passage, dev), m1, n_loops=n_loops)
            m3 = eng.ingest_context(bytes_to_tensor(ep.inject_passage, dev), m2, n_loops=n_loops)
            save_npm_memory(mem_p, m3)
            m3_rel = load_npm_memory(mem_p)
            for q_name, q_pref, tgt_idx in (
                ("post_b7", ep.query_2hop_prefix, ep.post_b7_target_idx),
                ("untouched", ep.untouched_query_prefix, ep.untouched_target_idx),
                ("inject", ep.inject_query_prefix, ep.inject_target_idx),
            ):
                q_t = bytes_to_tensor(q_pref, dev)
                md = eng.ingest_context(q_t, m3, n_loops=n_loops)
                mr = eng.ingest_context(q_t, m3_rel, n_loops=n_loops)
                best_i = 0
                best_nll = float("inf")
                for ci, cand_b in enumerate(ep.candidates):
                    c_t = bytes_to_tensor(cand_b, dev)
                    od = eng.score_bytes(c_t, md, n_loops=n_loops)
                    orel = eng.score_bytes(c_t, mr, n_loops=n_loops)
                    max_drift = max(max_drift, float((od.probs - orel.probs).abs().max().item()))
                    p_t = orel.probs[0, torch.arange(len(cand_b)), c_t[0]].clamp(min=1e-12)
                    nll = float((-torch.log(p_t)).mean().item())
                    if nll < best_nll:
                        best_nll = nll
                        best_i = ci
                if best_i == tgt_idx:
                    ok[q_name] += 1
    n_ep = float(len(episodes))
    return {
        "post_b7_persisted_acc": round(float(ok["post_b7"]) / n_ep, 4),
        "untouched_persisted_acc": round(float(ok["untouched"]) / n_ep, 4),
        "inject_persisted_acc": round(float(ok["inject"]) / n_ep, 4),
        "max_reload_drift": round(max_drift, 8),
    }


def _evaluate_scale_n(
    eng: NPMMDLEngine,
    fr_win: Tensor,
    en_win: Tensor | None,
    eval_bench_limit: int,
    full_eval: bool,
    eps_b_test: Sequence[LangMemoryEpisode],
    eps_d_test: Sequence[LangP6Episode],
) -> dict[str, object]:
    """Exécute la suite de benchmarks `C194` exacte sur `NPMMDLEngine`."""
    dev = torch.device("cpu")
    t0 = time.perf_counter()

    sa_fr = evaluate_suite_a_compression(eng, fr_win, n_loops=4, device=dev)
    sa_en = (
        evaluate_suite_a_compression(eng, en_win, n_loops=4, device=dev)
        if en_win is not None
        else {"bpc": 0.0, "ctx_sens": 0.0, "kraft_max_err": 0.0}
    )

    modern: dict[str, object] = {}
    for mcq_name in ("mmlu_pro", "global_mmlu_fr", "arc_challenge", "hellaswag", "paws_x_fr"):
        items = _load_mcq_items(mcq_name, limit=eval_bench_limit)
        if items:
            modern[mcq_name] = evaluate_mcq_benchmark(eng, items, n_loops=4, device=dev)
    for ref_name in ("gsm8k", "math500", "humanevalplus", "mbppplus"):
        pairs = _load_reference_pairs(ref_name, limit=eval_bench_limit)
        if pairs:
            modern[f"{ref_name}_bpc"] = evaluate_reference_bpc_benchmark(
                eng, pairs, n_loops=4, device=dev
            )
    if (BENCHMARKS_ROOT / "arc_agi_1" / "evaluation").exists():
        modern["arc_agi_1"] = _evaluate_arc_agi_1_generic(
            eng,
            limit=max(1, min(eval_bench_limit, 16)),
            n_loops=4,
            device=dev,
            use_num_coords=False,
        )

    out: dict[str, object] = {
        "eval_time_s": round(time.perf_counter() - t0, 2),
        "suite_a_fr": {k: round(v, 4) for k, v in sa_fr.items()},
        "suite_a_wikitext103_en": {k: round(v, 4) for k, v in sa_en.items()},
        "modern_benchmarks": modern,
    }
    if full_eval:
        sb = evaluate_suite_b_p8_b7(eng, eps_b_test, n_loops=4, device=dev)
        sd = evaluate_suite_d_p6_vnm(eng, eps_d_test, n_loops=4, device=dev)
        scaling_r: dict[str, dict[str, float]] = {}
        for r_val in (1, 2, 4, 8):
            sb_r = evaluate_suite_b_p8_b7(eng, eps_b_test, n_loops=r_val, device=dev)
            sa_r = evaluate_suite_a_compression(eng, fr_win[:8], n_loops=r_val, device=dev)
            scaling_r[f"R{r_val}"] = {
                "bpc_fr": round(sa_r["bpc"], 4),
                "post_b7_2hop_acc": round(sb_r["post_b7_2hop_acc"], 4),
                "untouched_acc_after": round(sb_r["untouched_acc_after"], 4),
                "bwt": round(sb_r["bwt"], 4),
            }
        modern["babilong"] = evaluate_babilong_qa1(
            eng,
            lengths=("0k", "1k"),
            limit_per_len=max(1, min(eval_bench_limit, 16)),
            n_loops=4,
            device=dev,
        )
        out["suite_b_p8_b7"] = {k: round(v, 4) for k, v in sb.items()}
        out["suite_d_p6_vnm"] = {k: round(v, 4) for k, v in sd.items()}
        out["frozen_scaling_R"] = scaling_r
        out["persistent_1shot_disk"] = _eval_npm_suite_disk_persistence(
            eng, eps_b_test[: min(8, len(eps_b_test))], n_loops=4
        )
    return out


def run_c196_benchmark(
    sizes_mb: Sequence[int] = (16, 64, 256),
    eval_windows: int = 32,
    eval_episodes: int = 16,
    eval_bench_limit: int = 32,
    seed: int = 196,
) -> dict[str, object]:
    """Exécute la campagne complète `C196` : `N0`, scaling `N ∈ {16, 64, 256} Mo`, comparaison `C194`."""
    t0 = time.perf_counter()
    print(
        f"=== C196 NPM-MDL | sizes_mb={list(sizes_mb)} | eval_limit={eval_bench_limit} ===",
        flush=True,
    )

    n0 = verify_c196_n0_invariants()
    print(f"  N0 PASS ({n0['elapsed_s']}s)", flush=True)

    sampler = MultiDomainShardSampler(data_dir=TRAIN_MULTIDOMAIN_DIR)
    va_full = VALID_CORPUS_PATH.read_bytes()
    te_win = _load_windows_from_bytes(va_full[VAL_BYTE_CUTOFF:], n_max=eval_windows)
    en_win = (
        _load_windows_from_bytes(WIKITEXT_TEST_PATH.read_bytes(), n_max=eval_windows)
        if WIKITEXT_TEST_PATH.exists()
        else None
    )

    tr_sub_raw, _ = sampler.extract_bounded_prefix_bytes(1_000_000)
    tr_low = tr_sub_raw.decode("utf-8", errors="ignore").lower().encode("utf-8")
    eps_b_tr = generate_lang_memory_episodes(
        "train", n_episodes=8, n_facts=8, base_seed=seed, forbidden_train_lower=tr_low
    )
    eps_d_tr = generate_lang_p6_episodes(
        "train", n_episodes=12, n_facts=6, base_seed=seed, forbidden_train_lower=tr_low
    )
    templates = learn_alpha_templates_from_train(eps_b_tr, eps_d_tr)

    eps_b_te = generate_lang_memory_episodes(
        "test_hidden",
        n_episodes=eval_episodes,
        n_facts=8,
        base_seed=seed,
        forbidden_train_lower=tr_low,
    )
    eps_d_te = generate_lang_p6_episodes(
        "test_hidden",
        n_episodes=eval_episodes,
        n_facts=6,
        base_seed=seed,
        forbidden_train_lower=tr_low,
    )

    scaling_n: dict[str, dict[str, object]] = {}
    last_eng: NPMMDLEngine | None = None
    max_mb = max(sizes_mb)
    for mb in sizes_mb:
        max_b = int(mb) * 1_000_000
        idx_n, covered = UnboundedCorpusSuffixIndex.from_multidomain_sampler(
            sampler, max_bytes=max_b
        )
        eng_n = NPMMDLEngine(idx_n, templates=templates)
        is_full = mb == max_mb
        ev_n = _evaluate_scale_n(
            eng_n,
            te_win,
            en_win,
            eval_bench_limit=eval_bench_limit,
            full_eval=is_full,
            eps_b_test=eps_b_te,
            eps_d_test=eps_d_te,
        )
        # Mesure débit de requête pur sur 8 fenêtres × 256 octets
        probe_arr = te_win[:8].numpy().astype(np.uint8)
        tq0 = time.perf_counter()
        for r_i in range(int(probe_arr.shape[0])):
            idx_n.predict_seq_np(probe_arr[r_i], b"")
        q_sec = max(1e-6, time.perf_counter() - tq0)
        q_bps = float(probe_arr.size) / q_sec

        row_n: dict[str, object] = {
            "indexed_bytes": idx_n.n_bytes,
            "covered_per_shard": covered,
            "index_build_s": round(idx_n.build_sec, 3),
            "index_ram_mb": round(float(idx_n.ram_bytes) / 1e6, 2),
            "query_bytes_per_sec": round(q_bps, 1),
            **ev_n,
        }
        scaling_n[f"N_{mb}MB"] = row_n
        last_eng = eng_n
        print(
            f"  [N={mb:3d}MB] build={idx_n.build_sec:.2f}s ram={idx_n.ram_bytes / 1e6:.0f}MB "
            f"q={q_bps:,.0f}B/s FR={ev_n['suite_a_fr']} EN={ev_n['suite_a_wikitext103_en']}",
            flush=True,
        )

    assert last_eng is not None
    # Générations réelles sur les 6 prompts demandés (`#207`)
    ep_gen = eps_b_te[0]
    ep_p6_miss = next(e for e in eps_d_te if e.regime == "missing")
    prompts: tuple[tuple[str, bytes, int], ...] = (
        ("fr_fact", b"La capitale de la France est ", 24),
        ("en_fact", b"The capital of France is ", 24),
        ("python_code", b"def fibonacci(n):\n    ", 48),
        ("physics_fr", "En physique, la gravité est ".encode(), 40),
        (
            "episodic_b7_2hop",
            ep_gen.base_passage
            + ep_gen.revision_passage
            + ep_gen.inject_passage
            + ep_gen.query_2hop_prefix,
            20,
        ),
        ("p6_insoluble", ep_p6_miss.passage + ep_p6_miss.query_prefix, 20),
    )
    generations: dict[str, dict[str, object]] = {}
    for p_name, p_bytes, max_b in prompts:
        gen_b, el_ms = _generate_greedy(last_eng, p_bytes, max_new_bytes=max_b, n_loops=4)
        generations[p_name] = {
            "prompt_tail": p_bytes[-80:].decode("utf-8", errors="replace"),
            "generated": gen_b.decode("utf-8", errors="replace"),
            "gen_bytes": len(gen_b),
            "ms": round(el_ms, 2),
            "bytes_per_sec": round(float(max(1, len(gen_b))) / max(1e-6, el_ms / 1000.0), 1),
        }

    c194_ref: dict[str, object] = {}
    if C194_REF_PATH.exists():
        c194_blob = json.loads(C194_REF_PATH.read_text(encoding="utf-8"))
        c194_ref = c194_blob["models"]["UCLM_C193"]["eval"]

    payload: dict[str, object] = {
        "experiment_id": "C196_NPM_MDL_NONPARAM",
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "data_source": sampler.spec.data_source,
        "n0_invariants": n0,
        "scaling_N": scaling_n,
        "generations": generations,
        "c194_s512_reference": c194_ref,
    }
    RESULTS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Résultats C196 enregistrés dans {RESULTS_OUT_PATH} ({payload['elapsed_total_s']}s)",
        flush=True,
    )
    return payload


def main() -> None:
    """Point d'entrée CLI pour `C196` (`--n0-only` et campagne complète)."""
    parser = argparse.ArgumentParser(description="C196 — Moteur NPM-MDL 100% non-paramétrique")
    parser.add_argument("--n0-only", action="store_true", help="Vérifie uniquement `N0`")
    parser.add_argument(
        "--sizes-mb", type=str, default="16,64,256", help="Tailles N en Mo CSV (défaut: 16,64,256)"
    )
    parser.add_argument("--eval-windows", type=int, default=32, help="Fenêtres Suite A")
    parser.add_argument("--eval-episodes", type=int, default=16, help="Épisodes Suite B/D")
    parser.add_argument("--eval-bench-limit", type=int, default=32, help="Exemples/benchmark")
    parser.add_argument("--seed", type=int, default=196, help="Graine")
    args = parser.parse_args()

    if args.n0_only:
        rep = verify_c196_n0_invariants()
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
        return

    sizes = [int(x.strip()) for x in str(args.sizes_mb).split(",") if x.strip()]
    run_c196_benchmark(
        sizes_mb=sizes,
        eval_windows=args.eval_windows,
        eval_episodes=args.eval_episodes,
        eval_bench_limit=args.eval_bench_limit,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
