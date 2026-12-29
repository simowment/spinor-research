"""Copie exacte sans paramètre (`ExactSAM`), Switch Bayésien Universel, perte `L_omega`,
anti-répétition Z-algo + projection KL et bibliothèque procédurale domaine-générale.

Implémente la spécification mathématique verrouillée `reviews/latent_idea_fm_neon_audit.md` (§2) :
  - Automate des suffixes `ExactSAM` en `O(T)` temps et `O(T + V)` mémoire (tableaux plats,
    arène d'arêtes intrusives, table de hachage ouverte `splitmix64`, zéro `last_pos`).
    Compilation directe autonome `g++`/`clang++ -O3 -std=c++17 -shared -fPIC -fopenmp`
    chargée via `ctypes.CDLL` (zéro `ninja`, zéro `<torch/extension.h>`, relâchement
    automatique du GIL) avec repli pur Python strictement équivalent.
  - Switch Bayésien Universel `Fixed-Share` (`eta_t = 1 / (t_1idx + 2)`) pour `E in {2, 3}`,
    supportant le masquage exact `mask` (gel de `(alpha_q, step_1idx)` sur padding/prompt),
    incluant un noyau Triton CUDA fusionné (compatible Triton 3.x) et référence exacte `fp64`.
  - Perte découplée anti-lazy-trunk (`omega = 0.5`) avec arrêt de gradient sur `alpha_q`.
  - Détection exacte des répétitions périodiques par algorithme Z de Gusfield (`W = 128`) et
    I-projection KL exacte de Csiszár (`Pi_F^KL`, masse `<= 0.5` sur les cycles).
  - Bibliothèque de sous-routines procédurales `ProceduralSubroutineLibrary` 100 % domaine-générale
    admise par gain MDL exact à codage de longueur Kraft-valide.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


# ============================================================================
# 1. Noyau C++ autonome (`g++ -shared -fPIC -fopenmp` + `ctypes.CDLL`, sans `ninja`)
# ============================================================================
_SAM_CPP_SRC = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t pack_key(int32_t u, int32_t c) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(u)) << 32)
         | static_cast<uint64_t>(static_cast<uint32_t>(c));
}

inline int64_t compute_h_cap(int64_t seq_len) {
    int64_t target = std::max<int64_t>(16, 6 * seq_len);
    int64_t cap = 16;
    while (cap < target) {
        cap <<= 1;
    }
    return cap;
}

inline int32_t ht_find(
    const std::vector<uint64_t>& ht_key,
    const std::vector<int32_t>& ht_val,
    uint64_t h_mask,
    int32_t u,
    int32_t c
) {
    uint64_t key = pack_key(u, c);
    uint64_t idx = splitmix64(key) & h_mask;
    while (true) {
        uint64_t k = ht_key[idx];
        if (k == key) {
            return ht_val[idx];
        }
        if (k == UINT64_MAX) {
            return -1;
        }
        idx = (idx + 1) & h_mask;
    }
}

inline void ht_insert(
    std::vector<uint64_t>& ht_key,
    std::vector<int32_t>& ht_val,
    uint64_t h_mask,
    int32_t u,
    int32_t c,
    int32_t edge_idx
) {
    uint64_t key = pack_key(u, c);
    uint64_t idx = splitmix64(key) & h_mask;
    while (ht_key[idx] != UINT64_MAX && ht_key[idx] != key) {
        idx = (idx + 1) & h_mask;
    }
    ht_key[idx] = key;
    ht_val[idx] = edge_idx;
}

struct SamWorkspace {
    std::vector<int32_t> len;
    std::vector<int32_t> link;
    std::vector<int32_t> deg;
    std::vector<int32_t> head;
    std::vector<int32_t> edge_sym;
    std::vector<int32_t> edge_to;
    std::vector<int32_t> edge_next;
    std::vector<uint64_t> ht_key;
    std::vector<int32_t> ht_val;
    std::vector<int32_t> c0;
    uint64_t h_mask;
    int32_t num_states;
    int32_t num_edges;
    int32_t last;
    int64_t n_obs;
    int32_t k0;

    void init_sizes(int64_t seq_len, int64_t vocab_size) {
        int64_t max_states = std::max<int64_t>(2, 2 * seq_len);
        int64_t max_edges = std::max<int64_t>(4, 3 * seq_len);
        int64_t h_cap = compute_h_cap(seq_len);
        len.resize(max_states);
        link.resize(max_states);
        deg.resize(max_states);
        head.resize(max_states);
        edge_sym.resize(max_edges);
        edge_to.resize(max_edges);
        edge_next.resize(max_edges);
        ht_key.resize(h_cap);
        ht_val.resize(h_cap);
        if (vocab_size > 0) {
            c0.resize(vocab_size);
        }
        h_mask = static_cast<uint64_t>(h_cap - 1);
    }

    void reset(bool reset_c0) {
        std::fill(ht_key.begin(), ht_key.end(), UINT64_MAX);
        if (reset_c0) {
            std::fill(c0.begin(), c0.end(), 0);
        }
        num_states = 1;
        num_edges = 0;
        last = 0;
        len[0] = 0;
        link[0] = -1;
        deg[0] = 0;
        head[0] = -1;
        n_obs = 0;
        k0 = 0;
    }

    inline void add_edge(int32_t u, int32_t sym, int32_t to_state) {
        int32_t e = num_edges++;
        edge_sym[e] = sym;
        edge_to[e] = to_state;
        edge_next[e] = head[u];
        head[u] = e;
        deg[u] += 1;
        ht_insert(ht_key, ht_val, h_mask, u, sym, e);
    }

    inline void extend_sam(int32_t c, bool update_c0) {
        if (update_c0) {
            if (c0[c] == 0) {
                k0 += 1;
            }
            c0[c] += 1;
            n_obs += 1;
        }
        int32_t cur = num_states++;
        len[cur] = len[last] + 1;
        link[cur] = 0;
        deg[cur] = 0;
        head[cur] = -1;

        int32_t p = last;
        while (p != -1) {
            int32_t e = ht_find(ht_key, ht_val, h_mask, p, c);
            if (e != -1) {
                int32_t q = edge_to[e];
                if (len[p] + 1 == len[q]) {
                    link[cur] = q;
                } else {
                    int32_t clone = num_states++;
                    len[clone] = len[p] + 1;
                    link[clone] = link[q];
                    deg[clone] = 0;
                    head[clone] = -1;
                    int32_t qe = head[q];
                    while (qe != -1) {
                        add_edge(clone, edge_sym[qe], edge_to[qe]);
                        qe = edge_next[qe];
                    }
                    while (p != -1) {
                        int32_t pe = ht_find(ht_key, ht_val, h_mask, p, c);
                        if (pe != -1 && edge_to[pe] == q) {
                            edge_to[pe] = clone;
                            p = link[p];
                        } else {
                            break;
                        }
                    }
                    link[q] = clone;
                    link[cur] = clone;
                }
                break;
            }
            add_edge(p, c, cur);
            p = link[p];
        }
        if (p == -1) {
            link[cur] = 0;
        }
        last = cur;
    }
};

}  // namespace

extern "C" {

int32_t exact_sam_batch_q_c(
    const int64_t* in_ptr,
    const int64_t* tg_ptr,
    float* out_ptr,
    int64_t bsz,
    int64_t seq_len,
    int64_t vocab_size
) {
    if (vocab_size <= 0) {
        return -2;
    }
    if (bsz <= 0 || seq_len <= 0) {
        return 0;
    }
    if (in_ptr == nullptr || tg_ptr == nullptr || out_ptr == nullptr) {
        return -3;
    }

    const int64_t total_tok = bsz * seq_len;
    for (int64_t i = 0; i < total_tok; ++i) {
        int64_t tok = in_ptr[i];
        if (tok < 0 || tok >= vocab_size) {
            return -1;
        }
    }

    const double inv_v = 1.0 / static_cast<double>(vocab_size);
    const float inv_v_f = static_cast<float>(inv_v);

    #pragma omp parallel if(bsz > 1)
    {
        SamWorkspace ws;
        ws.init_sizes(seq_len, vocab_size);
        #pragma omp for schedule(static)
        for (int64_t b = 0; b < bsz; ++b) {
            ws.reset(true);
            const int64_t row_off = b * seq_len;
            for (int64_t t = 0; t < seq_len; ++t) {
                int32_t tok = static_cast<int32_t>(in_ptr[row_off + t]);
                ws.extend_sam(tok, true);
                int64_t y = tg_ptr[row_off + t];
                if (y < 0 || y >= vocab_size) {
                    out_ptr[row_off + t] = inv_v_f;
                    continue;
                }
                double q0 = (static_cast<double>(ws.c0[y]) + static_cast<double>(ws.k0) * inv_v)
                          / static_cast<double>(ws.n_obs + ws.k0);
                int32_t u = ws.link[ws.last];
                if (u == 0) {
                    out_ptr[row_off + t] = static_cast<float>(q0);
                } else {
                    double lt = static_cast<double>(ws.len[u]);
                    double kt = static_cast<double>(ws.deg[u]);
                    double hit = (ht_find(ws.ht_key, ws.ht_val, ws.h_mask, u, static_cast<int32_t>(y)) != -1) ? 1.0 : 0.0;
                    double q = (lt / (lt + kt)) * (hit / kt) + (kt / (lt + kt)) * q0;
                    out_ptr[row_off + t] = static_cast<float>(q);
                }
            }
        }
    }
    return 0;
}

int32_t exact_sam_trace_batch_c(
    const int64_t* in_ptr,
    int64_t bsz,
    int64_t seq_len,
    int32_t* l_ptr,
    int32_t* k_ptr,
    int64_t* off_ptr,
    int32_t** out_syms_ptr,
    int64_t* out_total_syms,
    int64_t* out_max_states,
    int64_t* out_max_edges,
    double* out_max_ht_load
) {
    if (out_syms_ptr == nullptr || out_total_syms == nullptr || out_max_states == nullptr
        || out_max_edges == nullptr || out_max_ht_load == nullptr) {
        return -3;
    }
    *out_syms_ptr = nullptr;
    *out_total_syms = 0;
    *out_max_states = 1;
    *out_max_edges = 0;
    *out_max_ht_load = 0.0;

    if (bsz <= 0 || seq_len <= 0) {
        if (off_ptr != nullptr) {
            off_ptr[0] = 0;
        }
        return 0;
    }
    if (in_ptr == nullptr || l_ptr == nullptr || k_ptr == nullptr || off_ptr == nullptr) {
        return -3;
    }

    const int64_t total_tok = bsz * seq_len;
    for (int64_t i = 0; i < total_tok; ++i) {
        int64_t tok = in_ptr[i];
        if (tok < 0 || tok > 0x7fffffffLL) {
            return -1;
        }
    }

    const int64_t h_cap = compute_h_cap(seq_len);
    std::vector<std::vector<int32_t>> seq_syms(static_cast<size_t>(bsz));
    int64_t max_states = 1;
    int64_t max_edges = 0;

    #pragma omp parallel if(bsz > 1) reduction(max:max_states,max_edges)
    {
        SamWorkspace ws;
        ws.init_sizes(seq_len, 0);
        #pragma omp for schedule(static)
        for (int64_t b = 0; b < bsz; ++b) {
            ws.reset(false);
            auto& b_syms = seq_syms[static_cast<size_t>(b)];
            b_syms.reserve(static_cast<size_t>(std::min<int64_t>(seq_len * 4, seq_len * seq_len)));
            const int64_t row_off = b * seq_len;
            for (int64_t t = 0; t < seq_len; ++t) {
                int32_t tok = static_cast<int32_t>(in_ptr[row_off + t]);
                ws.extend_sam(tok, false);
                int32_t u = ws.link[ws.last];
                if (u > 0) {
                    l_ptr[row_off + t] = ws.len[u];
                    k_ptr[row_off + t] = ws.deg[u];
                    int32_t e = ws.head[u];
                    while (e != -1) {
                        b_syms.push_back(ws.edge_sym[e]);
                        e = ws.edge_next[e];
                    }
                } else {
                    l_ptr[row_off + t] = 0;
                    k_ptr[row_off + t] = 0;
                }
            }
            if (ws.num_states > max_states) {
                max_states = ws.num_states;
            }
            if (ws.num_edges > max_edges) {
                max_edges = ws.num_edges;
            }
        }
    }

    int64_t total_syms = 0;
    for (int64_t i = 0; i < total_tok; ++i) {
        off_ptr[i] = total_syms;
        total_syms += static_cast<int64_t>(k_ptr[i]);
    }
    off_ptr[total_tok] = total_syms;

    if (total_syms > 0) {
        int32_t* syms_buf = static_cast<int32_t*>(
            std::malloc(static_cast<size_t>(total_syms) * sizeof(int32_t))
        );
        if (syms_buf == nullptr) {
            return -4;
        }
        int64_t write_pos = 0;
        for (int64_t b = 0; b < bsz; ++b) {
            const auto& b_syms = seq_syms[static_cast<size_t>(b)];
            if (!b_syms.empty()) {
                std::memcpy(
                    syms_buf + write_pos,
                    b_syms.data(),
                    b_syms.size() * sizeof(int32_t)
                );
                write_pos += static_cast<int64_t>(b_syms.size());
            }
        }
        *out_syms_ptr = syms_buf;
    }

    *out_total_syms = total_syms;
    *out_max_states = max_states;
    *out_max_edges = max_edges;
    *out_max_ht_load = static_cast<double>(max_edges) / static_cast<double>(h_cap);
    return 0;
}

void exact_sam_free_c(void* ptr) {
    std::free(ptr);
}

}  // extern "C"
"""

_SAM_CDLL: ctypes.CDLL | None = None
_SAM_EXT_FAILED = False
_SAM_EXT_WARNED = False
_SAM_EXT_ERROR: str | None = None


def _get_sam_cache_dir() -> Path:
    """Retourne un dossier cache accessible en écriture pour la `.so` `ExactSAM`."""
    candidates = [
        Path.home() / ".cache" / "agi_exact_sam",
        Path(tempfile.gettempdir()) / "agi_exact_sam",
    ]
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            if os.access(cand, os.W_OK):
                return cand
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def _configure_sam_cdll(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Configure les signatures ctypes (`argtypes`/`restype`) de la bibliothèque `ExactSAM`."""
    c_int64_p = ctypes.POINTER(ctypes.c_int64)
    c_int32_p = ctypes.POINTER(ctypes.c_int32)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_double_p = ctypes.POINTER(ctypes.c_double)

    lib.exact_sam_batch_q_c.argtypes = [
        c_int64_p,
        c_int64_p,
        c_float_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.exact_sam_batch_q_c.restype = ctypes.c_int32

    lib.exact_sam_trace_batch_c.argtypes = [
        c_int64_p,
        ctypes.c_int64,
        ctypes.c_int64,
        c_int32_p,
        c_int32_p,
        c_int64_p,
        ctypes.POINTER(c_int32_p),
        c_int64_p,
        c_int64_p,
        c_int64_p,
        c_double_p,
    ]
    lib.exact_sam_trace_batch_c.restype = ctypes.c_int32

    lib.exact_sam_free_c.argtypes = [ctypes.c_void_p]
    lib.exact_sam_free_c.restype = None
    return lib


def _get_sam_cpp_lib() -> ctypes.CDLL | None:
    """Compile paresseusement via `g++`/`clang++` et charge via `ctypes.CDLL` (sans `ninja`)."""
    global _SAM_CDLL, _SAM_EXT_FAILED, _SAM_EXT_WARNED, _SAM_EXT_ERROR
    if _SAM_CDLL is not None:
        return _SAM_CDLL
    if _SAM_EXT_FAILED:
        return None
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        _SAM_EXT_FAILED = True
        _SAM_EXT_ERROR = "Aucun compilateur C++ (g++/clang++) détecté"
        return None
    try:
        cache_dir = _get_sam_cache_dir()
        src_hash = hashlib.sha256(_SAM_CPP_SRC.encode("utf-8")).hexdigest()[:16]
        so_path = cache_dir / f"exact_sam_{src_hash}.so"
        if not so_path.exists():
            pid = os.getpid()
            tmp_src = cache_dir / f"exact_sam_{src_hash}.{pid}.cpp"
            tmp_so = cache_dir / f"exact_sam_{src_hash}.{pid}.so"
            tmp_src.write_text(_SAM_CPP_SRC, encoding="utf-8")
            cmd = [
                cxx,
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-fopenmp",
                str(tmp_src),
                "-o",
                str(tmp_so),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                tmp_src.unlink(missing_ok=True)
                tmp_so.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Échec compilation C++ ExactSAM ({cxx}, rc={proc.returncode}): "
                    f"{proc.stderr.strip()}"
                )
            os.replace(tmp_so, so_path)
            tmp_src.unlink(missing_ok=True)

        lib = _configure_sam_cdll(ctypes.CDLL(str(so_path)))
        _SAM_CDLL = lib
        _SAM_EXT_ERROR = None
        return lib
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        _SAM_EXT_FAILED = True
        _SAM_EXT_ERROR = str(exc)
        if not _SAM_EXT_WARNED:
            _SAM_EXT_WARNED = True
            warnings.warn(f"Repli Python ExactSAM : {exc}", RuntimeWarning, 2)
        return None


def is_cpp_sam_loaded() -> bool:
    """Indique si la bibliothèque partagée C++ OpenMP `ExactSAM` (`ctypes`) est chargée."""
    return _get_sam_cpp_lib() is not None


def get_cpp_sam_error() -> str | None:
    """Retourne l'éventuel message d'échec de compilation C++ `ExactSAM`."""
    return _SAM_EXT_ERROR


# ============================================================================
# 2. `ExactSAMDecoder` (décodage / eval & repli Python strictement identique)
# ============================================================================
class ExactSAMDecoder:
    """Automate des suffixes exact `ExactSAM` incrémental en `O(1)` amorti par token.

    Ne stocke aucun champ `last_pos`. Maintient le compteur unigramme `c0[V]`, `k0`
    (nombre de symboles distincts observés) et `n` (nombre d'observations).
    """

    def __init__(self, vocab_size: int) -> None:
        if vocab_size <= 0:
            raise ValueError(f"vocab_size doit être > 0 (reçu {vocab_size})")
        self.vocab_size = int(vocab_size)
        self._len: list[int] = [0]
        self._link: list[int] = [-1]
        self._deg: list[int] = [0]
        self._trans: list[dict[int, int]] = [{}]
        self._last: int = 0
        self.c0: list[int] = [0] * self.vocab_size
        self.k0: int = 0
        self.n: int = 0

    @property
    def num_states(self) -> int:
        """Retourne le nombre courant d'états de l'automate (`<= 2T - 1` pour `T >= 2`)."""
        return len(self._len)

    @property
    def num_edges(self) -> int:
        """Retourne le nombre courant d'arêtes de l'automate (`<= 3T - 4` pour `T >= 3`)."""
        return sum(self._deg)

    def clone(self) -> ExactSAMDecoder:
        """Retourne une copie indépendante profonde de l'état `ExactSAMDecoder`."""
        cpy = ExactSAMDecoder.__new__(ExactSAMDecoder)
        cpy.vocab_size = self.vocab_size
        cpy._len = self._len.copy()
        cpy._link = self._link.copy()
        cpy._deg = self._deg.copy()
        cpy._trans = [d.copy() for d in self._trans]
        cpy._last = self._last
        cpy.c0 = self.c0.copy()
        cpy.k0 = self.k0
        cpy.n = self.n
        return cpy

    def extend(self, tok: int) -> None:
        """Étend l'automate des suffixes et les statistiques unigrammes avec `tok`."""
        c = int(tok)
        if c < 0 or c >= self.vocab_size:
            raise ValueError(f"Token hors vocabulaire : {c} (V={self.vocab_size})")
        if self.c0[c] == 0:
            self.k0 += 1
        self.c0[c] += 1
        self.n += 1

        cur = len(self._len)
        self._len.append(self._len[self._last] + 1)
        self._link.append(0)
        self._deg.append(0)
        self._trans.append({})

        p = self._last
        while p != -1:
            q = self._trans[p].get(c)
            if q is not None:
                if self._len[p] + 1 == self._len[q]:
                    self._link[cur] = q
                else:
                    clone = len(self._len)
                    self._len.append(self._len[p] + 1)
                    self._link.append(self._link[q])
                    q_trans = self._trans[q].copy()
                    self._trans.append(q_trans)
                    self._deg.append(len(q_trans))
                    while p != -1 and self._trans[p].get(c) == q:
                        self._trans[p][c] = clone
                        p = self._link[p]
                    self._link[q] = clone
                    self._link[cur] = clone
                break
            self._trans[p][c] = cur
            self._deg[p] += 1
            p = self._link[p]
        if p == -1:
            self._link[cur] = 0
        self._last = cur

    def current_context_info(self) -> tuple[int, int, int, dict[int, int]]:
        """Retourne `(u_t, l_t, k_t, transitions_u_t)` pour l'état courant."""
        u = self._link[self._last]
        if u <= 0:
            return 0, 0, 0, {}
        return u, self._len[u], self._deg[u], self._trans[u]

    def query_prob(self, tok: int) -> float:
        """Calcule la probabilité causale exacte `q_t(tok)` dans `(0, 1]`."""
        y = int(tok)
        inv_v = 1.0 / float(self.vocab_size)
        if y < 0 or y >= self.vocab_size or self.n == 0:
            return inv_v
        q0 = (float(self.c0[y]) + float(self.k0) * inv_v) / float(self.n + self.k0)
        u = self._link[self._last]
        if u == 0:
            return q0
        lt = float(self._len[u])
        kt = float(self._deg[u])
        hit = 1.0 if y in self._trans[u] else 0.0
        return (lt / (lt + kt)) * (hit / kt) + (kt / (lt + kt)) * q0

    def query_dist_tensor(self, device: torch.device, dtype: torch.dtype = torch.float32) -> Tensor:
        """Retourne la distribution normalisée complète `q_t [V]` sur `device` en `dtype`."""
        inv_v = 1.0 / float(self.vocab_size)
        if self.n == 0:
            return torch.full((self.vocab_size,), inv_v, device=device, dtype=dtype)
        c0_t = torch.tensor(self.c0, device=device, dtype=torch.float64)
        k0_f = float(self.k0)
        q0 = (c0_t + k0_f * inv_v) / float(self.n + self.k0)
        u = self._link[self._last]
        if u == 0:
            return q0.to(dtype)
        lt = float(self._len[u])
        kt = float(self._deg[u])
        dist = (kt / (lt + kt)) * q0
        if self._trans[u]:
            idxs = torch.tensor(list(self._trans[u].keys()), device=device, dtype=torch.long)
            dist[idxs] += (lt / (lt + kt)) / kt
        return dist.to(dtype)


def _exact_sam_batch_q_py(input_ids_cpu: Tensor, targets_cpu: Tensor, vocab_size: int) -> Tensor:
    """Repli pur Python bit-à-bit identique à `exact_sam_batch_q_cpp`."""
    bsz, seq_len = int(input_ids_cpu.shape[0]), int(input_ids_cpu.shape[1])
    out = torch.empty((bsz, seq_len), dtype=torch.float32)
    in_list: list[list[int]] = input_ids_cpu.tolist()
    tg_list: list[list[int]] = targets_cpu.tolist()
    for b in range(bsz):
        sam = ExactSAMDecoder(vocab_size)
        row_in = in_list[b]
        row_tg = tg_list[b]
        for t in range(seq_len):
            sam.extend(row_in[t])
            out[b, t] = sam.query_prob(row_tg[t])
    return out


def exact_sam_batch_q(
    input_ids: Tensor,
    targets: Tensor,
    vocab_size: int,
    *,
    use_cpp: bool = True,
) -> Tensor:
    """Calcule `q_t(targets[b, t])` causal exact `[B, T]` float32 dans `(0, 1]`."""
    if input_ids.ndim != 2 or targets.shape != input_ids.shape:
        raise ValueError(
            f"Formes [B, T] identiques requises (reçu {tuple(input_ids.shape)} vs {tuple(targets.shape)})"
        )
    if vocab_size <= 0:
        raise ValueError(f"vocab_size doit être > 0 (reçu {vocab_size})")
    dev = input_ids.device
    in_cpu = input_ids.detach().to(device="cpu", dtype=torch.int64).contiguous()
    tg_cpu = targets.detach().to(device="cpu", dtype=torch.int64).contiguous()
    bsz, seq_len = int(in_cpu.shape[0]), int(in_cpu.shape[1])
    lib = _get_sam_cpp_lib() if use_cpp else None
    if lib is not None:
        out_cpu = torch.empty((bsz, seq_len), dtype=torch.float32)
        if bsz > 0 and seq_len > 0:
            rc = int(
                lib.exact_sam_batch_q_c(
                    ctypes.cast(in_cpu.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
                    ctypes.cast(tg_cpu.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
                    ctypes.cast(out_cpu.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_int64(bsz),
                    ctypes.c_int64(seq_len),
                    ctypes.c_int64(int(vocab_size)),
                )
            )
            if rc == -1:
                raise ValueError("Token d'entrée hors vocabulaire dans exact_sam_batch_q")
            if rc != 0:
                raise RuntimeError(f"Erreur noyau C++ exact_sam_batch_q_c (rc={rc})")
    else:
        out_cpu = _exact_sam_batch_q_py(in_cpu, tg_cpu, int(vocab_size))
    return out_cpu.to(device=dev, dtype=torch.float32)


def exact_sam_trace_batch(
    input_ids: Tensor,
    vocab_size: int,
    *,
    use_cpp: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor, int, int, float]:
    """Trace les longueurs `l_t`, degrés `k_t`, transitions `S(u_t)` et bornes SAM sur `[B, T]`."""
    if input_ids.ndim != 2:
        raise ValueError(f"Forme [B, T] requise (reçu {tuple(input_ids.shape)})")
    in_cpu = input_ids.detach().to(device="cpu", dtype=torch.int64).contiguous()
    bsz, seq_len = int(in_cpu.shape[0]), int(in_cpu.shape[1])
    lib = _get_sam_cpp_lib() if use_cpp else None
    if lib is not None:
        l_arr = torch.zeros((bsz, seq_len), dtype=torch.int32)
        k_arr = torch.zeros((bsz, seq_len), dtype=torch.int32)
        offsets = torch.zeros((bsz * seq_len + 1,), dtype=torch.int64)
        syms_ptr = ctypes.POINTER(ctypes.c_int32)()
        total_syms_c = ctypes.c_int64(0)
        max_states_c = ctypes.c_int64(1)
        max_edges_c = ctypes.c_int64(0)
        max_ht_load_c = ctypes.c_double(0.0)
        try:
            rc = int(
                lib.exact_sam_trace_batch_c(
                    ctypes.cast(in_cpu.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
                    ctypes.c_int64(bsz),
                    ctypes.c_int64(seq_len),
                    ctypes.cast(l_arr.data_ptr(), ctypes.POINTER(ctypes.c_int32)),
                    ctypes.cast(k_arr.data_ptr(), ctypes.POINTER(ctypes.c_int32)),
                    ctypes.cast(offsets.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
                    ctypes.byref(syms_ptr),
                    ctypes.byref(total_syms_c),
                    ctypes.byref(max_states_c),
                    ctypes.byref(max_edges_c),
                    ctypes.byref(max_ht_load_c),
                )
            )
            if rc == -1:
                raise ValueError("Token négatif ou hors int32 interdit dans exact_sam_trace_batch")
            if rc != 0:
                raise RuntimeError(f"Erreur noyau C++ exact_sam_trace_batch_c (rc={rc})")
            total_syms = int(total_syms_c.value)
            syms_t = torch.empty((total_syms,), dtype=torch.int32)
            if total_syms > 0:
                ctypes.memmove(syms_t.data_ptr(), syms_ptr, total_syms * 4)
        finally:
            if syms_ptr:
                lib.exact_sam_free_c(ctypes.cast(syms_ptr, ctypes.c_void_p))
        return (
            l_arr,
            k_arr,
            offsets,
            syms_t,
            int(max_states_c.value),
            int(max_edges_c.value),
            float(max_ht_load_c.value),
        )

    bsz, seq_len = int(in_cpu.shape[0]), int(in_cpu.shape[1])
    l_arr = torch.zeros((bsz, seq_len), dtype=torch.int32)
    k_arr = torch.zeros((bsz, seq_len), dtype=torch.int32)
    offsets = torch.zeros((bsz * seq_len + 1,), dtype=torch.int64)
    syms_all: list[int] = []
    max_states = 1
    max_edges = 0
    in_list: list[list[int]] = in_cpu.tolist()
    for b in range(bsz):
        sam = ExactSAMDecoder(vocab_size)
        for t in range(seq_len):
            sam.extend(in_list[b][t])
            u, lt, kt, trans_u = sam.current_context_info()
            idx_bt = b * seq_len + t
            offsets[idx_bt] = len(syms_all)
            if u > 0:
                l_arr[b, t] = lt
                k_arr[b, t] = kt
                syms_all.extend(trans_u.keys())
        max_states = max(max_states, sam.num_states)
        max_edges = max(max_edges, sam.num_edges)
    offsets[bsz * seq_len] = len(syms_all)
    h_cap = 16
    target_cap = max(16, 6 * seq_len)
    while h_cap < target_cap:
        h_cap <<= 1
    syms_t = torch.tensor(syms_all, dtype=torch.int32)
    return l_arr, k_arr, offsets, syms_t, max_states, max_edges, float(max_edges) / float(h_cap)


@torch.no_grad()
def exact_sam_full_dists_batch(
    input_ids: Tensor,
    vocab_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    *,
    use_cpp: bool = True,
) -> Tensor:
    """Calcule les distributions complètes exactes `q_t [B, T, V]` sans exploser la VRAM."""
    if input_ids.ndim != 2:
        raise ValueError(f"Forme [B, T] requise (reçu {tuple(input_ids.shape)})")
    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if bsz == 0 or seq_len == 0:
        return torch.empty((bsz, seq_len, vocab_size), device=device, dtype=dtype)

    l_arr, k_arr, _, syms_t, _, _, _ = exact_sam_trace_batch(input_ids, vocab_size, use_cpp=use_cpp)
    in_dev = input_ids.to(device=device, dtype=torch.long)

    # Comptage cumulatif c0[b, t, v] + k0[b, t] exact par séquence (pour limiter le pic VRAM si B>1)
    q_chunks: list[Tensor] = []
    n_arr = torch.arange(1, seq_len + 1, device=device, dtype=torch.float32).view(seq_len, 1)
    inv_v = 1.0 / float(vocab_size)
    l_dev = l_arr.to(device=device, dtype=torch.float32)
    k_dev = k_arr.to(device=device, dtype=torch.float32)
    k_int = k_arr.to(device=device, dtype=torch.long)

    sym_offset = 0
    syms_dev = syms_t.to(device=device, dtype=torch.long)
    for b in range(bsz):
        c0_b = torch.zeros((seq_len, vocab_size), device=device, dtype=torch.float32)
        c0_b.scatter_add_(
            1,
            in_dev[b].unsqueeze(-1),
            torch.ones((seq_len, 1), device=device, dtype=torch.float32),
        )
        c0_b = c0_b.cumsum(dim=0)
        k0_b = (c0_b > 0).sum(dim=-1, keepdim=True).to(torch.float32)
        c0_b.add_(k0_b * inv_v).div_(n_arr + k0_b)

        lt_b = l_dev[b]
        kt_b = k_dev[b]
        mask_u = lt_b > 0.0
        w_unif = torch.where(mask_u, kt_b / (lt_b + kt_b).clamp_min(1.0), torch.ones_like(lt_b))
        c0_b.mul_(w_unif.unsqueeze(-1))

        k_b_cnt = k_int[b]
        n_syms_b = int(k_b_cnt.sum().item())
        if n_syms_b > 0:
            syms_b = syms_dev[sym_offset : sym_offset + n_syms_b]
            sym_offset += n_syms_b
            t_idx = torch.repeat_interleave(
                torch.arange(seq_len, device=device, dtype=torch.long), k_b_cnt
            )
            add_per_t = torch.where(
                mask_u,
                lt_b / ((lt_b + kt_b) * kt_b).clamp_min(1.0),
                torch.zeros_like(lt_b),
            )
            vals_b = torch.repeat_interleave(add_per_t, k_b_cnt)
            c0_b.index_put_((t_idx, syms_b), vals_b, accumulate=True)
        q_chunks.append(c0_b.to(dtype))

    return torch.stack(q_chunks, dim=0)


# ============================================================================
# 3. Switch Bayésien Universel (`Fixed-Share`, `E in {2, 3}`, Triton + Ref)
# ============================================================================
if TRITON_AVAILABLE:

    @triton.jit  # type: ignore[untyped-decorator]
    def _fixed_share_switch_2_kernel(  # type: ignore[no-untyped-def]
        lp_ptr,
        lq_ptr,
        mask_ptr,
        lr_ptr,
        aq_ptr,
        gn_ptr,
        seq_len,
        HAS_MASK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        base = pid * seq_len
        alpha_q = tl.full([], 0.5, tl.float32)
        step_f = tl.full([], 1.0, tl.float32)
        for t in range(seq_len):
            idx = base + t
            lp = tl.maximum(tl.load(lp_ptr + idx).to(tl.float32), -1e20)
            lq = tl.maximum(tl.load(lq_ptr + idx).to(tl.float32), -1e20)
            alpha_n = 1.0 - alpha_q
            log_num_n = tl.log(tl.maximum(alpha_n, 1e-30)) + lp
            log_num_q = tl.log(tl.maximum(alpha_q, 1e-30)) + lq
            m = tl.maximum(log_num_n, log_num_q)
            log_r = m + tl.log(tl.exp(log_num_n - m) + tl.exp(log_num_q - m))
            gamma_n = tl.exp(log_num_n - log_r)
            alpha_tilde_q = 1.0 - gamma_n

            tl.store(lr_ptr + idx, log_r)
            tl.store(aq_ptr + idx, alpha_q)
            tl.store(gn_ptr + idx, gamma_n)

            eta_t = 1.0 / (step_f + 2.0)
            next_alpha_q = eta_t + (1.0 - 2.0 * eta_t) * alpha_tilde_q
            if HAS_MASK:
                is_valid = tl.load(mask_ptr + idx) != 0
                alpha_q = tl.where(is_valid, next_alpha_q, alpha_q)
                step_f = tl.where(is_valid, step_f + 1.0, step_f)
            else:
                alpha_q = next_alpha_q
                step_f = step_f + 1.0


def _fixed_share_switch_2_ref(
    log_p_target: Tensor,
    log_q_target: Tensor,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Référence exacte PyTorch en `float64` du switch Bayésien `Fixed-Share` (`E = 2`)."""
    bsz, seq_len = int(log_p_target.shape[0]), int(log_p_target.shape[1])
    dev = log_p_target.device
    lp_f = log_p_target.detach().to(torch.float64).clamp_min(-1e20)
    lq_f = log_q_target.detach().to(torch.float64).clamp_min(-1e20)
    mask_b = mask.detach().to(device=dev).ne(0) if mask is not None else None

    log_r = torch.empty((bsz, seq_len), device=dev, dtype=torch.float64)
    alpha_q_out = torch.empty((bsz, seq_len), device=dev, dtype=torch.float64)
    gamma_n_out = torch.empty((bsz, seq_len), device=dev, dtype=torch.float64)

    alpha_q = torch.full((bsz,), 0.5, device=dev, dtype=torch.float64)
    step_f = torch.ones((bsz,), device=dev, dtype=torch.float64)
    for t in range(seq_len):
        alpha_n = (1.0 - alpha_q).clamp_min(1e-30)
        alpha_q_c = alpha_q.clamp_min(1e-30)
        log_num_n = torch.log(alpha_n) + lp_f[:, t]
        log_num_q = torch.log(alpha_q_c) + lq_f[:, t]
        lr_t = torch.logaddexp(log_num_n, log_num_q)
        gn_t = torch.exp(log_num_n - lr_t)
        alpha_tilde_q = 1.0 - gn_t

        log_r[:, t] = lr_t
        alpha_q_out[:, t] = alpha_q
        gamma_n_out[:, t] = gn_t

        eta_t = 1.0 / (step_f + 2.0)
        next_alpha_q = eta_t + (1.0 - 2.0 * eta_t) * alpha_tilde_q
        if mask_b is not None:
            m_t = mask_b[:, t]
            alpha_q = torch.where(m_t, next_alpha_q, alpha_q)
            step_f = torch.where(m_t, step_f + 1.0, step_f)
        else:
            alpha_q = next_alpha_q
            step_f = step_f + 1.0

    return log_r.float(), alpha_q_out.float(), gamma_n_out.float()


def fixed_share_switch_2(
    log_p_target: Tensor,
    log_q_target: Tensor,
    mask: Tensor | None = None,
    *,
    use_triton: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Switch Bayésien Universel (`eta_t = 1 / (t_1idx + 2)`) sur `[B, T]`.

    Si `mask` (`[B, T]`) est fourni, gèle `(alpha_q, step_1idx)` sur `mask == False`.
    Retourne `(log_r_target, alpha_q, gamma_neural)` en `float32`.
    """
    if log_p_target.ndim != 2 or log_q_target.shape != log_p_target.shape:
        raise ValueError(
            f"Formes [B, T] identiques requises (reçu {tuple(log_p_target.shape)} vs {tuple(log_q_target.shape)})"
        )
    if mask is not None and mask.shape != log_p_target.shape:
        raise ValueError(
            f"mask doit avoir la forme {tuple(log_p_target.shape)} (reçu {tuple(mask.shape)})"
        )
    bsz, seq_len = int(log_p_target.shape[0]), int(log_p_target.shape[1])
    if bsz == 0 or seq_len == 0:
        z = torch.empty((bsz, seq_len), device=log_p_target.device, dtype=torch.float32)
        return z, z.clone(), z.clone()

    if use_triton and TRITON_AVAILABLE and log_p_target.is_cuda and log_q_target.is_cuda:
        lp_c = log_p_target.detach().float().contiguous()
        lq_c = log_q_target.detach().float().contiguous()
        lr = torch.empty_like(lp_c)
        aq = torch.empty_like(lp_c)
        gn = torch.empty_like(lp_c)
        if mask is not None:
            mask_c = mask.detach().to(device=lp_c.device).ne(0).to(torch.uint8).contiguous()
            _fixed_share_switch_2_kernel[(bsz,)](
                lp_c, lq_c, mask_c, lr, aq, gn, seq_len, HAS_MASK=True, num_warps=1
            )
        else:
            _fixed_share_switch_2_kernel[(bsz,)](
                lp_c, lq_c, lp_c, lr, aq, gn, seq_len, HAS_MASK=False, num_warps=1
            )
        return lr, aq, gn

    return _fixed_share_switch_2_ref(log_p_target, log_q_target, mask=mask)


def fixed_share_switch_step(
    expert_probs: Sequence[Tensor],
    alpha_prev: Tensor,
    step_1idx: int,
) -> tuple[Tensor, Tensor]:
    """Calcule la distribution mélangée `r_t` (`E in {2, 3}`) et les poids normalisés `alpha_t`.

    Accepte `expert_probs` de forme `[B, V]` (ou `[V]`) et `alpha_prev` de forme `[B, E]` (ou `[E]`).
    `step_1idx` est l'indice 1-indexé du pas courant (`>= 1`).
    """
    del step_1idx
    n_exp = len(expert_probs)
    if n_exp not in (2, 3):
        raise ValueError(f"E doit appartenir à {{2, 3}} (reçu {n_exp})")
    ref = expert_probs[0]
    if ref.ndim not in (1, 2):
        raise ValueError(f"Forme [B, V] ou [V] attendue (reçu {tuple(ref.shape)})")
    is_1d = ref.ndim == 1
    probs = [
        (p.unsqueeze(0) if is_1d else p).to(device=ref.device, dtype=torch.float32)
        for p in expert_probs
    ]
    alpha_in = (alpha_prev.unsqueeze(0) if is_1d else alpha_prev).to(
        device=ref.device, dtype=torch.float32
    )
    if alpha_in.shape[-1] != n_exp:
        raise ValueError(f"alpha_prev doit avoir {n_exp} experts (reçu {tuple(alpha_in.shape)})")
    alpha_t = alpha_in.clamp_min(0.0)
    alpha_t = alpha_t / alpha_t.sum(dim=-1, keepdim=True).clamp_min(1e-30)

    r_t = torch.zeros_like(probs[0])
    for e_idx, p_e in enumerate(probs):
        r_t = r_t + alpha_t[:, e_idx : e_idx + 1] * p_e.clamp_min(0.0)
    r_t = r_t / r_t.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    if is_1d:
        return r_t[0], alpha_t[0]
    return r_t, alpha_t


def fixed_share_update_weights(
    expert_probs_at_y: Tensor,
    alpha_t: Tensor,
    step_1idx: int,
) -> Tensor:
    """Met à jour les poids Fixed-Share `alpha_{t+1}` après observation de `y_t` (`E in {2, 3}`)."""
    if step_1idx < 1:
        raise ValueError(f"step_1idx doit être >= 1 (reçu {step_1idx})")
    n_exp = int(alpha_t.shape[-1])
    if n_exp not in (2, 3):
        raise ValueError(f"E doit appartenir à {{2, 3}} (reçu {n_exp})")
    if expert_probs_at_y.shape != alpha_t.shape:
        raise ValueError(
            f"Formes incompatibles : {tuple(expert_probs_at_y.shape)} vs {tuple(alpha_t.shape)}"
        )
    a_f = alpha_t.to(dtype=torch.float64).clamp_min(0.0)
    a_f = a_f / a_f.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    p_y = expert_probs_at_y.to(device=alpha_t.device, dtype=torch.float64).clamp_min(0.0)
    num = a_f * p_y
    denom = num.sum(dim=-1, keepdim=True)
    alpha_tilde = torch.where(denom > 1e-30, num / denom.clamp_min(1e-30), a_f)
    eta_t = 1.0 / float(step_1idx + 2)
    alpha_next = (1.0 - eta_t) * alpha_tilde + (eta_t / float(n_exp - 1)) * (1.0 - alpha_tilde)
    return alpha_next.to(dtype=alpha_t.dtype)


# ============================================================================
# 4. Perte Découplée Anti-Lazy-Trunk (`L_omega`, `omega = 0.5`)
# ============================================================================
def decoupled_omega_loss(
    log_p_target: Tensor,
    log_q_target: Tensor,
    *,
    omega: float = 0.5,
    mask: Tensor | None = None,
    use_triton: bool = True,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Perte découplée `ell_omega = -(1-omega)*log p - omega*log r` à `alpha_q` détaché.

    Garantit `d ell_omega / d theta = -(1 - omega + omega * sg(gamma_t)) * d log p_t / d theta`.
    """
    if not (0.0 <= omega <= 1.0):
        raise ValueError(f"omega doit appartenir à [0, 1] (reçu {omega})")
    if log_p_target.shape != log_q_target.shape or log_p_target.ndim != 2:
        raise ValueError(
            f"Formes [B, T] identiques requises (reçu {tuple(log_p_target.shape)} vs {tuple(log_q_target.shape)})"
        )
    with torch.no_grad():
        _, alpha_q, gamma_neural = fixed_share_switch_2(
            log_p_target.detach(), log_q_target.detach(), mask=mask, use_triton=use_triton
        )
        log_alpha_n = torch.log((1.0 - alpha_q).clamp_min(1e-30))
        log_alpha_q = torch.log(alpha_q.clamp_min(1e-30))
        lq_det = log_q_target.detach().float()

    lp_f = log_p_target.float()
    log_r = torch.logaddexp(log_alpha_n + lp_f, log_alpha_q + lq_det)
    ell_omega = -(1.0 - float(omega)) * lp_f - float(omega) * log_r

    if mask is not None:
        m_f = mask.to(device=ell_omega.device, dtype=torch.float32)
        loss_scalar = (ell_omega * m_f).sum() / m_f.sum().clamp_min(1.0)
    else:
        loss_scalar = ell_omega.mean()

    aux = {
        "ell_omega": ell_omega,
        "log_r": log_r,
        "alpha_q": alpha_q,
        "gamma_neural": gamma_neural,
    }
    return loss_scalar, aux


# ============================================================================
# 5. Anti-Répétition Exacte Z-algo (`W = 128`) & I-Projection KL (`Pi_F^KL`)
# ============================================================================
def z_algo_cycle_tokens(history: Sequence[int], window: int = 128) -> set[int]:
    """Retourne `{x[d-1] : 1 <= d <= L//2, Z[d] >= d}` sur le suffixe inversé `x` (`W=128`)."""
    n_hist = len(history)
    if n_hist < 2 or window < 1:
        return set()
    length = min(n_hist, 2 * int(window))
    x = [int(history[-1 - i]) for i in range(length)]
    z = [0] * length
    z[0] = length
    l_box = 0
    r_box = 0
    for i in range(1, length):
        if i <= r_box:
            z[i] = min(r_box - i + 1, z[i - l_box])
        while i + z[i] < length and x[z[i]] == x[i + z[i]]:
            z[i] += 1
        if i + z[i] - 1 > r_box:
            l_box = i
            r_box = i + z[i] - 1
    return {x[d - 1] for d in range(1, (length // 2) + 1) if z[d] >= d}


def kl_project_anti_repeat(
    g_t: Tensor,
    forbidden: set[int] | Sequence[int],
) -> Tensor:
    """I-projection KL exacte de Csiszár sur `{h : h(forbidden) <= 0.5}` (1D `[V]` ou 2D `[B, V]`)."""
    if g_t.ndim not in (1, 2):
        raise ValueError(f"g_t doit être 1D [V] ou 2D [B, V] (reçu {tuple(g_t.shape)})")
    if not forbidden:
        return g_t
    vocab_size = int(g_t.shape[-1])
    unique_ids = sorted({int(i) for i in forbidden if 0 <= int(i) < vocab_size})
    n_forb = len(unique_ids)
    if n_forb == 0 or n_forb == vocab_size:
        return g_t

    mask = torch.zeros((vocab_size,), device=g_t.device, dtype=torch.bool)
    mask[torch.tensor(unique_ids, device=g_t.device, dtype=torch.long)] = True

    g_f = g_t.to(dtype=torch.float64)
    g_f = g_f / g_f.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    m_t = g_f[..., mask].sum(dim=-1, keepdim=True)

    n_comp = float(vocab_size - n_forb)
    comp_unif = torch.full_like(g_f, 0.5 / n_comp)
    g_forb = g_f / (2.0 * m_t.clamp_min(1e-30))
    g_comp = torch.where(
        (1.0 - m_t) > 1e-12,
        g_f / (2.0 * (1.0 - m_t).clamp_min(1e-30)),
        comp_unif,
    )
    mask_view = mask.unsqueeze(0) if g_f.ndim == 2 else mask
    proj = torch.where(mask_view, g_forb, g_comp)
    out = torch.where(m_t > 0.5, proj, g_f)
    return out.to(dtype=g_t.dtype)


def kl_project_anti_repeat_batch(
    g_t: Tensor,
    forb_mask: Tensor,
) -> Tensor:
    """I-projection KL vectorisée par ligne `[N, V]` sous masque booléen `[N, V]` (zéro sync D2H)."""
    if g_t.ndim != 2 or forb_mask.shape != g_t.shape:
        raise ValueError(
            f"Formes [N, V] identiques requises (reçu {tuple(g_t.shape)} vs {tuple(forb_mask.shape)})"
        )
    vocab_size = int(g_t.shape[-1])
    if int(g_t.shape[0]) == 0 or vocab_size == 0:
        return g_t
    mask = forb_mask.to(device=g_t.device, dtype=torch.bool)
    n_forb = mask.sum(dim=-1, keepdim=True)
    active = (n_forb > 0) & (n_forb < vocab_size)

    g_f = g_t.to(dtype=torch.float64)
    g_f = g_f / g_f.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    m_t = (g_f * mask.to(torch.float64)).sum(dim=-1, keepdim=True)

    n_comp = (vocab_size - n_forb).clamp_min(1).to(torch.float64)
    comp_unif = (0.5 / n_comp).expand_as(g_f)
    g_forb = g_f / (2.0 * m_t.clamp_min(1e-30))
    g_comp = torch.where(
        (1.0 - m_t) > 1e-12,
        g_f / (2.0 * (1.0 - m_t).clamp_min(1e-30)),
        comp_unif,
    )
    proj = torch.where(mask, g_forb, g_comp)
    out = torch.where(active & (m_t > 0.5), proj, torch.where(active, g_f, g_t.to(torch.float64)))
    return out.to(dtype=g_t.dtype)


# ============================================================================
# 6. Bibliothèque de Sous-Routines Procédurales 100 % Domaine-Générale
# ============================================================================
@dataclass(frozen=True)
class SubroutineEntry:
    """Entrée admise par gain MDL exact dans `ProceduralSubroutineLibrary`."""

    tokens: tuple[int, ...]
    key_sphere: Tensor  # [H, d_s] sur (S^{d_s-1})^H
    count: int
    mdl_gain: float


class ProceduralSubroutineLibrary:
    """Bibliothèque domaine-générale de sous-routines sur frontières `z_t = 1` et gain MDL exact."""

    def __init__(self) -> None:
        self.entries: list[SubroutineEntry] = []
        self._by_tokens: dict[tuple[int, ...], int] = {}
        self._stats: dict[tuple[int, ...], tuple[int, float, Tensor]] = {}

    def extract_and_admit(
        self,
        sequences: list[list[int]],
        boundaries: list[list[bool]],
        gamma_neural: list[list[float]],
        nll_neural: list[list[float]],
        sphere_states: list[Tensor],
        vocab_size: int,
    ) -> int:
        """Extrait les chunks (`z_t=1`, `|c| >= 2`, `mean(gamma_c) > 0.5`) et admet si `delta_mdl > 0`."""
        if vocab_size <= 1:
            raise ValueError(f"vocab_size doit être > 1 (reçu {vocab_size})")
        n_seqs = len(sequences)
        if not (
            len(boundaries) == n_seqs
            and len(gamma_neural) == n_seqs
            and len(nll_neural) == n_seqs
            and len(sphere_states) == n_seqs
        ):
            raise ValueError("Toutes les listes d'entrée doivent avoir la même longueur B")

        touched: set[tuple[int, ...]] = set()
        for b in range(n_seqs):
            seq = sequences[b]
            bnd = boundaries[b]
            gam = gamma_neural[b]
            nll = nll_neural[b]
            sph = sphere_states[b]
            t_len = len(seq)
            if not (len(bnd) == t_len and len(gam) == t_len and len(nll) == t_len):
                raise ValueError(f"Longueurs incohérentes pour la séquence {b}")
            if t_len < 2:
                continue
            if int(sph.shape[0]) != t_len:
                raise ValueError(
                    f"sphere_states[{b}] doit avoir T={t_len} (reçu {tuple(sph.shape)})"
                )

            sph_3d = sph.detach().float()
            if sph_3d.ndim == 2:
                sph_3d = sph_3d.unsqueeze(1)

            starts = [0] + [t for t in range(1, t_len) if bnd[t]]
            ends = starts[1:] + [t_len]
            for s_idx, e_idx in zip(starts, ends, strict=True):
                c_len = e_idx - s_idx
                if c_len < 2:
                    continue
                mean_gamma = sum(gam[s_idx:e_idx]) / float(c_len)
                if mean_gamma <= 0.5:
                    continue
                pi = tuple(int(tok) for tok in seq[s_idx:e_idx])
                chunk_nll = float(sum(nll[s_idx:e_idx]))
                key_c = F.normalize(sph_3d[s_idx:e_idx].mean(dim=0), p=2.0, dim=-1, eps=1e-6).cpu()
                prev = self._stats.get(pi)
                if prev is None:
                    self._stats[pi] = (1, chunk_nll, key_c)
                else:
                    cnt_p, nll_p, key_p = prev
                    self._stats[pi] = (cnt_p + 1, nll_p + chunk_nll, key_p + key_c)
                touched.add(pi)

        n_newly_admitted = 0
        ln_v = math.log(float(vocab_size))
        for pi in touched:
            cnt, sum_nll, sum_key = self._stats[pi]
            mean_nll = sum_nll / float(cnt)
            pi_len = len(pi)
            dict_cost = float(pi_len) * ln_v + math.log(float(pi_len * (pi_len + 1)))
            delta_mdl = float(cnt - 1) * mean_nll - dict_cost
            if delta_mdl > 0.0:
                key_sphere = F.normalize(sum_key, p=2.0, dim=-1, eps=1e-6)
                entry = SubroutineEntry(
                    tokens=pi,
                    key_sphere=key_sphere,
                    count=cnt,
                    mdl_gain=delta_mdl,
                )
                existing_idx = self._by_tokens.get(pi)
                if existing_idx is None:
                    self._by_tokens[pi] = len(self.entries)
                    self.entries.append(entry)
                    n_newly_admitted += 1
                else:
                    self.entries[existing_idx] = entry
        return n_newly_admitted

    def lookup(self, s_pred: Tensor) -> tuple[int, ...] | None:
        """Retourne les tokens de l'entrée maximisant `(1/H) sum_h sqrt(d_s) <s_pred_h, e_{m,h}>`."""
        if not self.entries:
            return None
        q = s_pred.detach().float()
        if q.ndim == 3:
            if int(q.shape[0]) != 1:
                raise ValueError(f"lookup attend [H, d_s] ou [1, H, d_s] (reçu {tuple(q.shape)})")
            q = q[0]
        elif q.ndim == 1:
            q = q.unsqueeze(0)
        elif q.ndim != 2:
            raise ValueError(f"Forme invalide pour s_pred : {tuple(q.shape)}")

        q_norm = F.normalize(q, p=2.0, dim=-1, eps=1e-6)
        n_heads, d_s = int(q_norm.shape[0]), int(q_norm.shape[1])
        keys = torch.stack([e.key_sphere for e in self.entries], dim=0).to(
            device=q_norm.device, dtype=torch.float32
        )
        scores = (math.sqrt(float(d_s)) / float(n_heads)) * torch.einsum("mhd,hd->m", keys, q_norm)
        best_idx = int(torch.argmax(scores).item())
        return self.entries[best_idx].tokens

    def build_ephemeral_sam(self, tokens: Sequence[int], vocab_size: int) -> ExactSAMDecoder:
        """Construit un `ExactSAMDecoder` éphémère peuplé par `tokens` (sans polluer le contexte)."""
        sam = ExactSAMDecoder(vocab_size)
        for tok in tokens:
            sam.extend(int(tok))
        return sam
