r"""C189 — `UCLM-P3` (*Universal Cognitive Looped Core with Living Memory*, Palier 3 Langage `D1`).

Implémentation complète, strictement typée (`mypy --strict`, zéro `Any`, zéro `# type: ignore`)
et conforme `docs/MODEL.md` (`D1–D5`, `P2/P4/P6/P8/P12`, `B4/B7`, `Kraft = 1`) couplant :

1. **Cœur homogène autonome bouclé `MS-GDN` (`C185`, $H = d = \sqrt{S}$)** :
   - Un même bloc `MSSHKDALayer` sert à la fois d'encodeur causal d'octets bruts (état $O(1)$)
     et d'opérateur de transition autonome $F_\theta^{(R)}$ itéré $R \ge 1$ fois dans l'espace
     latent sphérique $\mathbb{S}^{S-1}$ (zéro encodage de l'indice `r`, ré-injection constante
     de l'ancre $x_0$, arrêt absorbant de Markov 4-états `Kraft = 1`).
2. **Mémoire épisodique vivante $\mathcal{M}_t$ vMF–GLRT (`C187`) sur flux continu d'octets (`D3`)** :
   - Zéro parseur de mots, de lignes ou de délimiteurs (`b"\n"`, `b"."`, `b" "`, `"renvoie vers"`).
   - Écriture causale continue (retardée d'un pas sur `(h_{t-1}, h_t)`, strictement causale et
     exactement invariante à toute bijection $\pi \in S_{256}$ des 256 octets) avec porte
     d'écriture apprise $g_t \in (0, 1)$, porte d'écrasement $\eta_t \in (0, 1)$, noyau tensoriel
     non commutatif $K_\otimes$, quadrature Gauss–Legendre 128 pts en `float64` pour
     $\log Z_{\mathrm{vMF}}(S, \kappa)$ ($\kappa = \exp(\theta_\kappa), \kappa_0 = \sqrt{S}$,
     $\kappa_{\text{conf},0} = 1$), révision `B7` sans tag `is_revision` par postérieur
     individuel en log-poids (`BWT ≈ 0`) et partition GLRT 3-voies (`hit / miss / conflict`).
3. **Mémoire analytique de surface `LODO-PY5` (`C183`)** :
   - Fittée uniquement sur `train.txt` (`LODO` exact leave-one-document-out à l'entraînement,
     lecture seule sans mutation ni accumulation additive sur les passages `B7` à l'évaluation),
     injectée dès la couche 1 dans le flux résiduel (`Engram`) + basculement logit Csiszár
     contextuel modulé par l'état GLRT de $\mathcal{M}_t$.
4. **Invariants `N0` (`verify_c189_n0_invariants`) & Arène complète Palier 3 (`run_c189_arena`)** :
   - Équivalence causale exacte `ingest(seq[:k]) + score(seq[k:]) == score(seq)[:, k:]`,
     invariance exacte par bijection aléatoire des 256 octets, iso-paramètres `< 3 %` face à
     `RoPE`/`MS-GDN`, `Kraft = 1`, `BWT ≈ 0`, zéro fuite `LODO`, puis arène complète sur les
     4 suites cachées + ablations + courbe `D1` petit volume + scaling `R = 1 -> 2 -> 4` gelé.

Exécution :
    uv run --project oracle python -u oracle/c189_uclm_lang.py --n0-only
    uv run --project oracle python -u oracle/c189_uclm_lang.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT / "oracle"))

from oracle.c183_mn_engram_gdn import ExactLODOPitmanYorMemory
from oracle.c185_msshkda import MSSHKDALayer, resolve_head_geometry
from oracle.c189_lang_bench import (
    BOS_BYTE,
    BYTE_VOCAB_SIZE,
    TOTAL_BYTE_TOKENS,
    VAL_BYTE_CUTOFF,
    WINDOW_LEN,
    LangForwardOutput,
    LangMemoryEpisode,
    LangMemProtocol,
    LangP6Episode,
    LODOPY5LangBaseline,
    MSGDNLangBaseline,
    OracleLangMemBaseline,
    P12MinimalPair,
    RoPELangBaseline,
    bytes_to_tensor,
    count_trainable_params_p3,
    evaluate_suite_a_compression,
    evaluate_suite_b_p8_b7,
    evaluate_suite_c_p2_p12,
    evaluate_suite_d_p6_vnm,
    generate_lang_memory_episodes,
    generate_lang_p6_episodes,
    load_d1_corpus_splits,
    load_diabla_french_windows,
    load_p12_unseen_pairs,
)

_EPS = 1e-8
_LOG_MASK_FLOOR = -1e9
RESULTS_OUT_PATH_P3 = ROOT / "experiments" / "research" / "results" / "c189_uclm_lang.json"


# =============================================================================
# 1. Primitives géométriques exactes : Quadrature vMF GL128 & LODO-PY5 sans fuite
# =============================================================================


def build_gauss_legendre_quadrature(n_points: int = 128) -> tuple[Tensor, Tensor]:
    """Calcule les nœuds et poids de Gauss–Legendre sur `[-1, 1]` en `float64` (Golub–Welsch)."""
    idx = torch.arange(1, n_points, dtype=torch.float64)
    beta = idx / torch.sqrt(4.0 * idx * idx - 1.0)
    jacobi = torch.diag(beta, diagonal=1) + torch.diag(beta, diagonal=-1)
    nodes, eigvecs = torch.linalg.eigh(jacobi)
    weights = 2.0 * (eigvecs[0] ** 2)
    return nodes, weights


def log_z_vmf(
    s_width: int,
    kappa: Tensor,
    gl_nodes: Tensor,
    gl_weights: Tensor,
) -> Tensor:
    """Évalue $\\log Z_{\\mathrm{vMF}}(S, \\kappa)$ par quadrature GL128 en `float64` (autograd exact)."""
    k64 = kappa.to(dtype=torch.float64)
    nodes = gl_nodes.to(device=kappa.device, dtype=torch.float64)
    weights = gl_weights.to(device=kappa.device, dtype=torch.float64)
    half_nu = 0.5 * float(s_width - 3)
    log_w = torch.log(weights.clamp(min=1e-300))
    log_sin = half_nu * torch.log((1.0 - nodes * nodes).clamp(min=1e-30))
    base = log_w + log_sin
    log_norm = torch.logsumexp(base, dim=0)
    log_num = torch.logsumexp(base + k64 * nodes, dim=0)
    return (log_num - log_norm).to(dtype=kappa.dtype)


def build_py5_memory(
    train_raw: bytes,
    max_order: int = 5,
    discount: float = 0.72,
) -> ExactLODOPitmanYorMemory:
    """Construit la mémoire analytique de surface `PY5` exclusivement sur `train_raw`."""
    mem = ExactLODOPitmanYorMemory(
        vocab_size=BYTE_VOCAB_SIZE, max_order=max_order, discount=discount
    )
    mem.add_sequence(train_raw, delta=+1)
    return mem


def lookup_py5_readonly(
    py5: ExactLODOPitmanYorMemory,
    byte_seq: Tensor,
    tail_bytes: tuple[bytes, ...],
) -> tuple[Tensor, Tensor]:
    """Interroge `py5` en lecture seule stricte (zéro mutation, zéro accumulation `B7`).

    Retourne `(prior_probs [B, T, 256], prior_meta [B, T, 2])` sur le même `device` que `byte_seq`.
    Pour chaque position `t`, prédit `byte_seq[:, t]` à partir du préfixe `tail_bytes[b] + seq[:t]`.
    """
    dev = byte_seq.device
    arr = byte_seq.detach().cpu().numpy().astype(np.uint8)
    bsz, t_len = int(arr.shape[0]), int(arr.shape[1])
    probs_np = np.empty((bsz, t_len, BYTE_VOCAB_SIZE), dtype=np.float32)
    meta_np = np.empty((bsz, t_len, 2), dtype=np.float32)
    inv_log2_v = 1.0 / math.log2(float(BYTE_VOCAB_SIZE))
    max_ord = py5.max_order

    for b in range(bsz):
        hist = tail_bytes[b]
        seq_b = arr[b].tobytes()
        full = hist + seq_b
        base = len(hist)
        for t in range(t_len):
            end = base + t
            start = max(0, end - max_ord)
            p_t, ent_t, lcnt_t = py5.predict_dist(full[start:end])
            probs_np[b, t] = p_t
            meta_np[b, t, 0] = ent_t * inv_log2_v
            meta_np[b, t, 1] = lcnt_t / 10.0

    return torch.from_numpy(probs_np).to(dev), torch.from_numpy(meta_np).to(dev)


def precompute_lodo_train_priors(
    py5: ExactLODOPitmanYorMemory,
    windows: Tensor,
) -> tuple[Tensor, Tensor]:
    """Précalcule `(prior_probs [N, T, 256], prior_meta [N, T, 2])` en LODO strict sans fuite.

    Pour chaque fenêtre `doc`, retire exactement ses n-grammes (`delta=-1`), évalue la table
    `train \\ {doc}` en lecture seule (identique au comportement d'évaluation), puis restaure
    exactement `doc` (`delta=+1`). Garantit zéro fuite multi-époques et zéro mutation résiduelle.
    """
    arr = windows.detach().cpu().numpy().astype(np.uint8)
    n_win, t_len = int(arr.shape[0]), int(arr.shape[1])
    probs_np = np.empty((n_win, t_len, BYTE_VOCAB_SIZE), dtype=np.float32)
    meta_np = np.empty((n_win, t_len, 2), dtype=np.float32)
    inv_log2_v = 1.0 / math.log2(float(BYTE_VOCAB_SIZE))
    max_ord = py5.max_order

    for i in range(n_win):
        doc = arr[i].tobytes()
        py5.add_sequence(doc, delta=-1)
        try:
            for t in range(t_len):
                start = max(0, t - max_ord)
                p_t, ent_t, lcnt_t = py5.predict_dist(doc[start:t])
                probs_np[i, t] = p_t
                meta_np[i, t, 0] = ent_t * inv_log2_v
                meta_np[i, t, 1] = lcnt_t / 10.0
        finally:
            py5.add_sequence(doc, delta=+1)

    return torch.from_numpy(probs_np), torch.from_numpy(meta_np)


# =============================================================================
# 2. Modèle unifié `UCLMLangModel` (`C189` : MS-GDN bouclé × M_t vMF-GLRT × LODO-PY5)
# =============================================================================


@dataclass(frozen=True)
class UCLMLangMemoryState:
    """État épisodique immuable de `UCLMLangModel` (hors des poids `theta`).

    Garantit l'équivalence causale exacte `ingest(seq[:k]) + score(seq[k:]) == score(seq)[:, k:]` :
      - `rot_state`: état complexe $O(1)$ du filtre rotatif multi-échelles (`[B, H, d/2, 2]`) ;
      - `enc_state`: état récurrent $O(1)$ de la couche `MSSHKDALayer` ;
      - `last_byte`: dernier octet ingéré (`[B, 1]`, initialisé à `BOS_BYTE = 256`) ;
      - `last_h`: état caché `h` précédant `last_byte` (`[B, S] | None`) pour l'écriture causale ;
      - `tail_bytes`: fenêtre glissante d'au plus `max_order` octets pour `PY5` lecture seule ;
      - `keys_1`, `keys_2`, `vals`: slots sphériques de $\\mathcal{M}_t$ (`[B, N_t, S]`) ;
      - `log_weights`: log-poids vivants (`[B, N_t]` dans `(-inf, 0]`).
    """

    rot_state: Tensor | None
    enc_state: tuple[Tensor | None, Tensor | None]
    last_byte: Tensor
    last_h: Tensor | None
    tail_bytes: tuple[bytes, ...]
    keys_1: Tensor
    keys_2: Tensor
    vals: Tensor
    log_weights: Tensor


def _build_golden_rotary_buffers(
    n_heads: int,
    head_dim: int,
    chunk_size: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Construit les noyaux causaux exacts du filtre rotatif multi-échelles (0 paramètre appris).

    Pour chaque tête `h in 0..H-1` et paire `p in 0..d/2-1` :
      `rho_h = 1 - 2^{-h}`, `theta_{h,p} = (2*pi / phi) * (1 + h*(d/2) + p)`.
    Retourne `(k_re, k_im [H, P, C, C], pf0_re, pf0_im [H, P, C], sig [H, 1])` en `float32`.
    """
    n_pairs = head_dim // 2
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    h_idx = torch.arange(n_heads, dtype=torch.float64)
    rho = 1.0 - torch.pow(2.0, -h_idx)  # h=0 -> 0.0 (octet courant), h=1 -> 0.5, h=2 -> 0.75...
    sig = torch.sqrt((1.0 - rho * rho).clamp(min=0.0))  # [H]

    pair_global = torch.arange(n_heads * n_pairs, dtype=torch.float64).view(n_heads, n_pairs) + 1.0
    theta = (2.0 * math.pi / phi) * pair_global  # [H, P]
    lam_re = rho.unsqueeze(1) * torch.cos(theta)
    lam_im = rho.unsqueeze(1) * torch.sin(theta)
    lam = torch.complex(lam_re, lam_im)  # [H, P]

    c_idx = torch.arange(chunk_size, dtype=torch.long)
    diff = c_idx.unsqueeze(1) - c_idx.unsqueeze(0)  # [C, C]
    valid = diff >= 0
    lag = diff.clamp(min=0).to(dtype=torch.float64)  # [C, C]
    # lam^lag = rho^lag * exp(i * lag * theta) (gère proprement 0^0 = 1 pour h=0)
    rho_pow = torch.where(
        (rho.view(n_heads, 1, 1, 1) == 0.0) & (lag.view(1, 1, chunk_size, chunk_size) == 0.0),
        torch.ones((n_heads, n_pairs, chunk_size, chunk_size), dtype=torch.float64),
        torch.pow(rho.view(n_heads, 1, 1, 1), lag.view(1, 1, chunk_size, chunk_size)),
    )
    ang = theta.view(n_heads, n_pairs, 1, 1) * lag.view(1, 1, chunk_size, chunk_size)
    mask_f = valid.view(1, 1, chunk_size, chunk_size).to(dtype=torch.float64)
    k_re = (rho_pow * torch.cos(ang) * mask_f).float()
    k_im = (rho_pow * torch.sin(ang) * mask_f).float()

    steps = (c_idx + 1).to(dtype=torch.float64)  # 1..C
    pf0_mag = torch.pow(rho.view(n_heads, 1, 1), steps.view(1, 1, chunk_size))
    pf0_ang = theta.view(n_heads, n_pairs, 1) * steps.view(1, 1, chunk_size)
    pf0_re = (pf0_mag * torch.cos(pf0_ang)).float()
    pf0_im = (pf0_mag * torch.sin(pf0_ang)).float()
    del lam
    return k_re, k_im, pf0_re, pf0_im, sig.view(n_heads, 1).float()


class UCLMLangModel(nn.Module):
    """Cœur autonome bouclé `MS-GDN` × Mémoire vivante vMF–GLRT `M_t` × `LODO-PY5` (`C189`).

    Conforme strictement à `LangMemProtocol[UCLMLangMemoryState]` :
      - Zéro parseur de caractères/mots (`D3`), invariance exacte à toute bijection des 256 octets.
      - Iso-paramètres `< 3 %` face à `RoPELangBaseline` et `MSGDNLangBaseline` à `S ∈ {64, 144, 256}`.
      - Ablations intégrées : `use_living_mem=False` (`Loop+PY5 sans M_t`) et `use_py5=False`
        (`Loop+M_t sans PY5`).
    """

    def __init__(
        self,
        s_width: int = 64,
        py5_memory: ExactLODOPitmanYorMemory | None = None,
        use_living_mem: bool = True,
        use_py5: bool = True,
        chunk_size: int = 32,
        gl_points: int = 128,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_heads, self.head_dim = resolve_head_geometry(s_width)
        self.use_living_mem = use_living_mem
        self.use_py5 = use_py5
        self.py5_memory = py5_memory if use_py5 else None
        self.py5_max_order = 5 if self.py5_memory is None else self.py5_memory.max_order
        self.chunk_size = chunk_size

        # Plongement d'octets bruts (BOS = 256) partagé avec la tête de sortie (`Kraft = 1`)
        self.emb = nn.Embedding(TOTAL_BYTE_TOKENS, s_width)
        nn.init.normal_(self.emb.weight, std=0.02)

        # Filtre rotatif causal multi-échelles sans constante (0 poids matriciel, état O(1), B4/P2)
        self.n_rot_pairs = self.head_dim // 2
        self.g_ms = nn.Parameter(torch.full((s_width,), 0.2))
        k_re, k_im, pf0_re, pf0_im, rot_sig = _build_golden_rotary_buffers(
            self.n_heads, self.head_dim, chunk_size
        )
        self.rot_k_re: Tensor
        self.rot_k_im: Tensor
        self.rot_pf0_re: Tensor
        self.rot_pf0_im: Tensor
        self.rot_sig: Tensor
        self.register_buffer("rot_k_re", k_re)
        self.register_buffer("rot_k_im", k_im)
        self.register_buffer("rot_pf0_re", pf0_re)
        self.register_buffer("rot_pf0_im", pf0_im)
        self.register_buffer("rot_sig", rot_sig)

        # Cœur homogène unique `MS-GDN` (`C185`, H=d=sqrt(S)) : encodeur causal + transition bouclée
        self.core_layer = MSSHKDALayer(
            s_width=s_width,
            chunk_size=chunk_size,
            use_multiscale=True,
            use_spherical=False,
            use_delta=True,
        )

        # Injection mémoire analytique de surface `LODO-PY5` (`C183`) dans le flux résiduel + tilt
        self.mem_ln: nn.LayerNorm | None
        self.mem_q: nn.Linear | None
        self.mem_k: nn.Linear | None
        self.mem_v: nn.Linear | None
        self.mem_meta_gate: nn.Linear | None
        self.tilt_gate: nn.Linear | None
        if use_py5:
            self.mem_ln = nn.LayerNorm(s_width)
            self.mem_q = nn.Linear(s_width, s_width, bias=False)
            self.mem_k = nn.Linear(s_width, s_width, bias=False)
            self.mem_v = nn.Linear(s_width, s_width, bias=False)
            self.mem_meta_gate = nn.Linear(2, s_width)
            nn.init.zeros_(self.mem_v.weight)
            # Reçoit [ln_f(h_out) (S), prior_meta (2), P_miss, P_conf, 1 - P_alive]
            self.tilt_gate = nn.Linear(s_width + 5, 1)
            nn.init.zeros_(self.tilt_gate.weight)
            nn.init.constant_(self.tilt_gate.bias, 0.0)
        else:
            self.mem_ln = None
            self.mem_q = None
            self.mem_k = None
            self.mem_v = None
            self.mem_meta_gate = None
            self.tilt_gate = None

        # Projections de la boucle autonome F_theta^{(R)} (présentes dans full et ablations)
        self.w_upd = nn.Linear(s_width, s_width, bias=False)
        self.w_out = nn.Linear(s_width, s_width, bias=False)
        nn.init.eye_(self.w_upd.weight)
        nn.init.eye_(self.w_out.weight)
        self.g_upd = nn.Parameter(torch.full((s_width,), 0.25))
        self.g_out = nn.Parameter(torch.full((s_width,), 0.25))
        self.halt_z = nn.Linear(s_width, 1, bias=False)
        self.halt_delta = nn.Parameter(torch.zeros(1))
        self.halt_bias = nn.Parameter(torch.zeros(1))

        # Mémoire épisodique vivante vMF–GLRT M_t (C187, #44 pt 3)
        self.w_k1: nn.Linear | None
        self.w_k2: nn.Linear | None
        self.w_v: nn.Linear | None
        self.w_q1: nn.Linear | None
        self.w_q2: nn.Linear | None
        self.g_v: nn.Parameter | None
        self.write_gate: nn.Linear | None
        self.overwrite_gate: nn.Linear | None
        self.glrt_in_proj: nn.Linear | None
        self.glrt_out_proj: nn.Linear | None
        self.halt_v: nn.Linear | None
        self.log_kappa: nn.Parameter | None
        self.log_kappa_conf: nn.Parameter | None
        self.log_kappa_out: nn.Parameter | None
        self.gl_nodes: Tensor
        self.gl_weights: Tensor
        nodes, weights = build_gauss_legendre_quadrature(gl_points)
        self.register_buffer("gl_nodes", nodes)
        self.register_buffer("gl_weights", weights)

        if use_living_mem:
            self.w_k1 = nn.Linear(s_width, s_width, bias=False)
            self.w_k2 = nn.Linear(s_width, s_width, bias=False)
            self.w_v = nn.Linear(s_width, s_width, bias=False)
            self.w_q1 = nn.Linear(s_width, s_width, bias=False)
            self.w_q2 = nn.Linear(s_width, s_width, bias=False)
            for proj in (self.w_k1, self.w_k2, self.w_v):
                nn.init.orthogonal_(proj.weight)
            with torch.no_grad():
                # Alignement initial neutre k/q (poids libres et indépendants dès le pas 1)
                self.w_q1.weight.copy_(self.w_k1.weight)
                self.w_q2.weight.copy_(self.w_k2.weight)
            self.g_v = nn.Parameter(torch.full((s_width,), 0.25))
            # Porte d'écriture sélective type Ark (`arXiv:2612.06276`) sur [h_cur, surprise locale]
            self.write_gate = nn.Linear(s_width + 1, 1)
            self.overwrite_gate = nn.Linear(s_width, 1)
            nn.init.zeros_(self.write_gate.weight)
            with torch.no_grad():
                # Poids initial positif sur la surprise préquentielle locale (0 code ASCII câblé)
                self.write_gate.weight[0, -1] = 2.0
            nn.init.constant_(self.write_gate.bias, -2.5)
            nn.init.constant_(self.overwrite_gate.bias, 1.5)
            self.glrt_in_proj = nn.Linear(3, s_width, bias=False)
            self.glrt_out_proj = nn.Linear(3, s_width, bias=False)
            self.halt_v = nn.Linear(s_width, 1, bias=False)
            # Cold-start sain (#44 pt 3) : kappa_0 = sqrt(S), kappa_conf_0 = 1.0, kappa_out_0 = sqrt(S)
            self.log_kappa = nn.Parameter(torch.tensor(math.log(math.sqrt(float(s_width)))))
            self.log_kappa_conf = nn.Parameter(torch.tensor(0.0))
            self.log_kappa_out = nn.Parameter(torch.tensor(math.log(math.sqrt(float(s_width)))))
        else:
            self.w_k1 = None
            self.w_k2 = None
            self.w_v = None
            self.w_q1 = None
            self.w_q2 = None
            self.g_v = None
            self.write_gate = None
            self.overwrite_gate = None
            self.glrt_in_proj = None
            self.glrt_out_proj = None
            self.halt_v = None
            self.log_kappa = None
            self.log_kappa_conf = None
            self.log_kappa_out = None

        self.ln_f = nn.LayerNorm(s_width)
        self.head_bias = nn.Parameter(torch.zeros(BYTE_VOCAB_SIZE))

    def attach_py5(self, py5_memory: ExactLODOPitmanYorMemory | None) -> None:
        """Associe une table `PY5` fittée sur `train_raw` seul (aucune mutation des poids)."""
        self.py5_memory = py5_memory if self.use_py5 else None
        self.py5_max_order = 5 if self.py5_memory is None else self.py5_memory.max_order

    def init_memory(self, batch_size: int, device: torch.device) -> UCLMLangMemoryState:
        """Initialise un état épisodique vide `M_0`."""
        empty_k = torch.zeros((batch_size, 0, self.s_width), dtype=torch.float32, device=device)
        empty_lw = torch.zeros((batch_size, 0), dtype=torch.float32, device=device)
        return UCLMLangMemoryState(
            rot_state=None,
            enc_state=(None, None),
            last_byte=torch.full((batch_size, 1), BOS_BYTE, dtype=torch.long, device=device),
            last_h=None,
            tail_bytes=tuple(b"" for _ in range(batch_size)),
            keys_1=empty_k,
            keys_2=empty_k,
            vals=empty_k,
            log_weights=empty_lw,
        )

    def _multiscale_rotary_filter(
        self,
        e_raw: Tensor,
        rot_state: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Filtre causal rotatif multi-échelles exact en $O(B T S)$ (0 paramètre matriciel, état $O(1)$)."""
        bsz, t_len, _ = e_raw.shape
        dev = e_raw.device
        dtype = e_raw.dtype
        u_unit = F.normalize(e_raw, dim=-1, eps=_EPS)  # [B, T, S]
        u_hp = u_unit.view(bsz, t_len, self.n_heads, self.n_rot_pairs, 2)
        u_re = u_hp[..., 0] * self.rot_sig.view(1, 1, self.n_heads, 1)  # [B, T, H, P]
        u_im = u_hp[..., 1] * self.rot_sig.view(1, 1, self.n_heads, 1)

        if rot_state is None:
            st_re = torch.zeros((bsz, self.n_heads, self.n_rot_pairs), dtype=dtype, device=dev)
            st_im = torch.zeros((bsz, self.n_heads, self.n_rot_pairs), dtype=dtype, device=dev)
        else:
            st_re = rot_state[..., 0]
            st_im = rot_state[..., 1]

        out_re_chunks: list[Tensor] = []
        out_im_chunks: list[Tensor] = []
        c_sz = self.chunk_size
        for start in range(0, t_len, c_sz):
            end = min(t_len, start + c_sz)
            ck = end - start
            ur = u_re[:, start:end]  # [B, ck, H, P]
            ui = u_im[:, start:end]
            kr = self.rot_k_re[:, :, :ck, :ck]  # [H, P, ck, ck]
            ki = self.rot_k_im[:, :, :ck, :ck]
            p0r = self.rot_pf0_re[:, :, :ck].permute(2, 0, 1).unsqueeze(0)  # [1, ck, H, P]
            p0i = self.rot_pf0_im[:, :, :ck].permute(2, 0, 1).unsqueeze(0)

            zr = (
                st_re.unsqueeze(1) * p0r
                - st_im.unsqueeze(1) * p0i
                + torch.einsum("hpij,bjhp->bihp", kr, ur)
                - torch.einsum("hpij,bjhp->bihp", ki, ui)
            )
            zi = (
                st_re.unsqueeze(1) * p0i
                + st_im.unsqueeze(1) * p0r
                + torch.einsum("hpij,bjhp->bihp", kr, ui)
                + torch.einsum("hpij,bjhp->bihp", ki, ur)
            )
            st_re = zr[:, -1]
            st_im = zi[:, -1]
            out_re_chunks.append(zr)
            out_im_chunks.append(zi)

        z_re = torch.cat(out_re_chunks, dim=1)
        z_im = torch.cat(out_im_chunks, dim=1)
        s_real = torch.stack([z_re, z_im], dim=-1).reshape(bsz, t_len, self.s_width)
        next_rot = torch.stack([st_re, st_im], dim=-1)  # [B, H, P, 2]
        return s_real, next_rot

    def _embed_with_engram(
        self,
        prev_in: Tensor,
        rot_state: Tensor | None,
        prior_probs: Tensor | None,
        prior_meta: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Plonge `prev_in`, applique le filtre rotatif multi-échelles et injecte `LODO-PY5`."""
        e_raw: Tensor = self.emb(prev_in)
        s_real, next_rot = self._multiscale_rotary_filter(e_raw, rot_state)
        h: Tensor = e_raw + torch.tanh(self.g_ms).view(1, 1, self.s_width) * s_real
        if (
            self.use_py5
            and self.mem_ln is not None
            and self.mem_q is not None
            and self.mem_k is not None
            and self.mem_v is not None
            and self.mem_meta_gate is not None
            and prior_probs is not None
            and prior_meta is not None
        ):
            e_tok = self.emb.weight[:BYTE_VOCAB_SIZE]  # [256, S]
            e_mem = torch.matmul(prior_probs.to(dtype=e_tok.dtype), e_tok)  # [B, T, S]
            e_mem_n = self.mem_ln(e_mem)
            align = (self.mem_q(h) * self.mem_k(e_mem_n)).sum(dim=-1, keepdim=True) / math.sqrt(
                float(self.s_width)
            )
            gate = torch.sigmoid(align + self.mem_meta_gate(prior_meta.to(dtype=h.dtype)))
            if self.training:
                keep_e = (torch.rand((int(h.shape[0]), 1, 1), device=h.device) >= 0.35).to(
                    dtype=h.dtype
                )
                gate = gate * keep_e
            h = h + gate * self.mem_v(e_mem_n)
        return h, next_rot

    def _encode_sequence(
        self,
        byte_seq: Tensor,
        memory_state: UCLMLangMemoryState,
        prior_probs: Tensor | None = None,
        prior_meta: Tensor | None = None,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        tuple[Tensor, Tensor],
        Tensor | None,
        Tensor | None,
        tuple[bytes, ...],
    ]:
        """Exécute le tronc causal `MS-GDN` à profondeur 2 partagée (`0` poids en plus, exact)."""
        if (
            self.use_py5
            and self.py5_memory is not None
            and (prior_probs is None or prior_meta is None)
        ):
            prior_probs, prior_meta = lookup_py5_readonly(
                self.py5_memory, byte_seq, memory_state.tail_bytes
            )
        prev_in = torch.cat([memory_state.last_byte, byte_seq[:, :-1].long()], dim=1)
        x_in, next_rot = self._embed_with_engram(
            prev_in, memory_state.rot_state, prior_probs, prior_meta
        )
        # 2 passes causales du MÊME cœur partagé `core_layer` (profondeur 2, 0 paramètre ajouté)
        h1, st1 = self.core_layer(x_in, state=memory_state.enc_state[0])
        h2, st2 = self.core_layer(h1, state=memory_state.enc_state[1])

        arr = byte_seq.detach().cpu().numpy().astype(np.uint8)
        new_tails = tuple(
            (memory_state.tail_bytes[b] + arr[b].tobytes())[-self.py5_max_order :]
            for b in range(int(arr.shape[0]))
        )
        return h2, prev_in, next_rot, (st1, st2), prior_probs, prior_meta, new_tails

    def _causal_memory_update(
        self,
        h_seq: Tensor,
        prev_in: Tensor,
        memory_state: UCLMLangMemoryState,
        collect_snapshots: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        """Met à jour $\\mathcal{M}_t$ causalement (écriture retardée `(h_{t-1}, x_{t-1}, h_t)` + `B7`).

        Retourne `(k1_all, k2_all, v_all, lw_final, lw_causal_or_none)` où `lw_causal` (`[B, T, N_all]`)
        fournit la vue exacte de $\\mathcal{M}_{<t}$ à chaque octet `t` sans fuite future.
        """
        bsz, t_len, _ = h_seq.shape
        dev = h_seq.device
        dtype = h_seq.dtype
        if (
            not self.use_living_mem
            or self.w_k1 is None
            or self.w_k2 is None
            or self.w_v is None
            or self.g_v is None
            or self.write_gate is None
            or self.overwrite_gate is None
            or self.log_kappa is None
        ):
            return (
                memory_state.keys_1,
                memory_state.keys_2,
                memory_state.vals,
                memory_state.log_weights,
                None,
            )

        has_prev0 = memory_state.last_h is not None
        if has_prev0:
            assert memory_state.last_h is not None
            h_prev = torch.cat([memory_state.last_h.unsqueeze(1), h_seq[:, :-1, :]], dim=1)
            h_cur = h_seq
            obs_tok = prev_in
        else:
            if t_len <= 1:
                lw_snap = (
                    memory_state.log_weights.unsqueeze(1).expand(bsz, t_len, -1)
                    if collect_snapshots
                    else None
                )
                return (
                    memory_state.keys_1,
                    memory_state.keys_2,
                    memory_state.vals,
                    memory_state.log_weights,
                    lw_snap,
                )
            h_prev = h_seq[:, :-1, :]
            h_cur = h_seq[:, 1:, :]
            obs_tok = prev_in[:, 1:]

        m_slots = int(h_cur.shape[1])
        k1_new = F.normalize(self.w_k1(h_prev), dim=-1, eps=_EPS)
        k2_new = F.normalize(self.w_k2(h_prev), dim=-1, eps=_EPS)
        e_obs = F.normalize(self.emb(obs_tok), dim=-1, eps=_EPS)
        v_new = F.normalize(
            e_obs + torch.tanh(self.g_v).view(1, 1, self.s_width) * self.w_v(h_cur),
            dim=-1,
            eps=_EPS,
        )

        # Surprise préquentielle locale détachée (MODEL.md §3 / Ark, 100 % S_256-invariante)
        with torch.no_grad():
            base_logits = F.linear(
                self.ln_f(h_prev), self.emb.weight[:BYTE_VOCAB_SIZE], self.head_bias
            ).float()
            log_p_base = F.log_softmax(base_logits, dim=-1)
            nll_obs = -log_p_base.gather(-1, obs_tok.unsqueeze(-1)).squeeze(-1)
            surp_norm = (nll_obs / math.log(float(BYTE_VOCAB_SIZE))).clamp(min=0.0, max=2.0)

        w_in = torch.cat([h_cur, surp_norm.to(dtype=dtype).unsqueeze(-1)], dim=-1)
        g_logit = self.write_gate(w_in).squeeze(-1)  # [B, M]
        eta_logit = self.overwrite_gate(h_cur).squeeze(-1)  # [B, M]
        g_val = torch.sigmoid(g_logit)
        eta_val = torch.sigmoid(eta_logit)
        log_g = -F.softplus(-g_logit)  # log(sigmoid(g_logit)) exact en fp32
        u_ov = (g_val * eta_val).clamp(min=0.0, max=1.0 - 1e-6)
        log_1_minus_u = torch.log1p(-u_ov)  # [B, M]

        k1_all = torch.cat([memory_state.keys_1, k1_new], dim=1)  # [B, N_all, S]
        k2_all = torch.cat([memory_state.keys_2, k2_new], dim=1)
        v_all = torch.cat([memory_state.vals, v_new], dim=1)
        n_old = int(memory_state.keys_1.shape[1])
        n_all = n_old + m_slots

        # Précalcul vectorisé du facteur de Bayes vMF pour tous les couples (m, slot) en 2 BLAS
        kappa = torch.exp(self.log_kappa.clamp(min=-4.0, max=6.0))
        lz = log_z_vmf(self.s_width, kappa, self.gl_nodes, self.gl_weights)
        sim_all = torch.einsum("bms,bns->bmn", k1_new, k1_all) * torch.einsum(
            "bms,bns->bmn", k2_new, k2_all
        )  # [B, M, N_all]
        log_bf_all = kappa * sim_all - lz

        lw_cur = memory_state.log_weights  # [B, N_old]
        zero_col = torch.zeros((bsz, 1), dtype=dtype, device=dev)
        neg_inf_full = torch.full((bsz, n_all), float("-inf"), dtype=dtype, device=dev)
        snapshots: list[Tensor] = []

        if collect_snapshots and not has_prev0:
            # Position t=0 (BOS seul) : aucun slot écrit avant b_0
            if n_old > 0:
                snap0 = torch.cat([lw_cur, neg_inf_full[:, n_old:]], dim=1)
            else:
                snap0 = neg_inf_full
            snapshots.append(snap0)

        for m in range(m_slots):
            n_cur = n_old + m
            if n_cur > 0:
                # Tous les log-poids de lw_cur sont strictement finis (zéro padding)
                log_denom = torch.logaddexp(zero_col, torch.logsumexp(lw_cur, dim=-1, keepdim=True))
                slot_logit = log_bf_all[:, m, :n_cur] + lw_cur - log_denom
                # Identité exacte sans annulation fp32 : log(1 - u * sigmoid(x))
                l1mu = log_1_minus_u[:, m : m + 1]
                decay = torch.logaddexp(zero_col, l1mu + slot_logit) - F.softplus(slot_logit)
                lw_cur = lw_cur + decay
            lw_cur = torch.cat([lw_cur, log_g[:, m : m + 1]], dim=1)
            if collect_snapshots:
                if n_cur + 1 < n_all:
                    snapshots.append(torch.cat([lw_cur, neg_inf_full[:, n_cur + 1 :]], dim=1))
                else:
                    snapshots.append(lw_cur)

        lw_causal = torch.stack(snapshots, dim=1) if collect_snapshots else None
        return k1_all, k2_all, v_all, lw_cur, lw_causal

    def _query_memory_vectorized(
        self,
        q1: Tensor,
        q2: Tensor,
        k1_all: Tensor,
        k2_all: Tensor,
        v_all: Tensor,
        lw_causal: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Interroge $\\mathcal{M}_{<t}$ en parallèle sur `[B, T]` par vMF–GLRT exact (`Kraft = 1`)."""
        bsz, t_len, _ = q1.shape
        dev = q1.device
        dtype = q1.dtype
        n_all = int(k1_all.shape[1])
        if n_all == 0 or self.log_kappa is None or self.log_kappa_conf is None:
            zeros_v = torch.zeros((bsz, t_len, self.s_width), dtype=dtype, device=dev)
            zeros_m = torch.zeros((bsz, t_len), dtype=dtype, device=dev)
            ones_m = torch.ones((bsz, t_len), dtype=dtype, device=dev)
            return zeros_v, ones_m, zeros_m, zeros_m

        kappa = torch.exp(self.log_kappa.clamp(min=-4.0, max=6.0))
        kappa_conf = torch.exp(self.log_kappa_conf.clamp(min=-4.0, max=6.0))
        lz = log_z_vmf(self.s_width, kappa, self.gl_nodes, self.gl_weights)

        sim = torch.einsum("bts,bns->btn", q1, k1_all) * torch.einsum("bts,bns->btn", q2, k2_all)
        log_bf = kappa * sim - lz  # [B, T, N_all]

        active = torch.isfinite(lw_causal)  # [B, T, N_all]
        has_any = active.any(dim=-1)  # [B, T]
        lw_safe = torch.where(active, lw_causal, torch.full_like(lw_causal, _LOG_MASK_FLOOR))
        ell_raw = lw_safe + log_bf
        ell = torch.where(active, ell_raw, torch.full_like(ell_raw, _LOG_MASK_FLOOR))

        log_a = torch.logsumexp(lw_safe, dim=-1)  # [B, T]
        log_denom = torch.logaddexp(torch.zeros_like(log_a), log_a)
        ell_sum = torch.logsumexp(ell, dim=-1)  # [B, T]

        p0 = torch.where(has_any, torch.sigmoid(log_denom - ell_sum), torch.ones_like(log_a))
        p_tilde = torch.where(
            has_any.unsqueeze(-1),
            F.softmax(ell, dim=-1),
            torch.zeros_like(ell),
        )
        v_bar = torch.einsum("btn,bns->bts", p_tilde, v_all)  # [B, T, S]
        v_norm = torch.linalg.vector_norm(v_bar, dim=-1).clamp(max=1.0)
        d_v = (1.0 - v_norm).clamp(min=0.0)
        agree = torch.exp(-kappa_conf * d_v)

        m_miss = p0
        m_hit = (1.0 - p0) * agree
        m_conf = (1.0 - p0) * (1.0 - agree)
        return v_bar, m_miss, m_hit, m_conf

    def _run_autonomous_loop(
        self,
        h_seq: Tensor,
        k1_all: Tensor,
        k2_all: Tensor,
        v_all: Tensor,
        lw_causal: Tensor | None,
        n_loops: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Exécute la boucle latente autonome $F_\\theta^{(R)}$ (`C187` Éq. 4) sur chaque position `t`.

        Retourne `(h_out [B, T, S], p_miss [B, T], p_conf [B, T], p_alive [B, T])`.
        Strictement autonome (zéro encodage de l'indice `r`) et strictement causal en `t`.
        """
        bsz, t_len, _ = h_seq.shape
        dev = h_seq.device
        dtype = h_seq.dtype
        r_steps = max(1, int(n_loops))

        x0 = F.normalize(h_seq, dim=-1, eps=_EPS)
        z = x0
        p_alive = torch.ones((bsz, t_len), dtype=dtype, device=dev)
        p_miss_acc = torch.zeros((bsz, t_len), dtype=dtype, device=dev)
        p_conf_acc = torch.zeros((bsz, t_len), dtype=dtype, device=dev)
        z_acc = torch.zeros_like(x0)

        g_upd = torch.tanh(self.g_upd).view(1, 1, self.s_width)
        use_mem = (
            self.use_living_mem
            and lw_causal is not None
            and self.w_q1 is not None
            and self.w_q2 is not None
            and self.glrt_in_proj is not None
            and self.halt_v is not None
        )

        last_m_miss = torch.zeros((bsz, t_len), dtype=dtype, device=dev)
        last_m_conf = torch.zeros((bsz, t_len), dtype=dtype, device=dev)
        for _ in range(r_steps):
            if use_mem:
                assert (
                    lw_causal is not None
                    and self.w_q1 is not None
                    and self.w_q2 is not None
                    and self.glrt_in_proj is not None
                    and self.halt_v is not None
                )
                q1 = F.normalize(self.w_q1(z), dim=-1, eps=_EPS)
                q2 = F.normalize(self.w_q2(z), dim=-1, eps=_EPS)
                v_bar, m_miss, m_hit, m_conf = self._query_memory_vectorized(
                    q1, q2, k1_all, k2_all, v_all, lw_causal
                )
                glrt_feat = torch.stack([m_hit, m_miss, m_conf], dim=-1)  # [B, T, 3]
                m_read = m_hit.unsqueeze(-1) * v_bar + self.glrt_in_proj(glrt_feat)
            else:
                v_bar = torch.zeros_like(z)
                m_miss = torch.zeros((bsz, t_len), dtype=dtype, device=dev)
                m_hit = torch.ones((bsz, t_len), dtype=dtype, device=dev)
                m_conf = torch.zeros((bsz, t_len), dtype=dtype, device=dev)
                m_read = torch.zeros_like(z)

            # Transition autonome par le MÊME cœur `MS-GDN` sur le micro-espace [x0, z, m_read]
            micro = torch.stack([x0, z, m_read], dim=2).reshape(bsz * t_len, 3, self.s_width)
            u_seq, _ = self.core_layer(micro, state=None, chunk_size=3)
            u_step = u_seq[:, -1, :].reshape(bsz, t_len, self.s_width)
            if use_mem:
                mh = m_hit.unsqueeze(-1)
                z_next = F.normalize(
                    (1.0 - mh) * z + mh * self.w_upd(v_bar) + g_upd * u_step, dim=-1, eps=_EPS
                )
            else:
                z_next = F.normalize(z + g_upd * self.w_upd(u_step), dim=-1, eps=_EPS)

            # Innovation linéaire bornée [0, 2] et hasard d'arrêt autonome dissocié du miss (#51)
            delta = 0.5 * ((z_next - z) ** 2).sum(dim=-1)
            halt_logit = self.halt_z(z_next).squeeze(-1) + self.halt_delta * delta + self.halt_bias
            if use_mem and self.halt_v is not None:
                halt_logit = halt_logit + self.halt_v(v_bar).squeeze(-1)
            h_term = torch.sigmoid(halt_logit)

            q_stop = p_alive * h_term
            p_alive = p_alive * (1.0 - h_term)

            z_acc = z_acc + q_stop.unsqueeze(-1) * z_next
            p_miss_acc = p_miss_acc + q_stop * m_miss
            p_conf_acc = p_conf_acc + q_stop * m_conf
            last_m_miss = m_miss
            last_m_conf = m_conf
            z = z_next

        # Combinaison convexe exacte de somme 1.0 même sur miss + conservation p_hit+p_miss+p_conf=1
        z_final = z_acc + p_alive.unsqueeze(-1) * z
        p_miss_final = p_miss_acc + p_alive * last_m_miss
        p_conf_final = p_conf_acc + p_alive * last_m_conf
        g_out = torch.tanh(self.g_out).view(1, 1, self.s_width)
        z_proj = self.w_out(z_final)
        h_out = h_seq + g_out * (math.sqrt(float(self.s_width)) * z_proj)
        if self.use_living_mem and self.glrt_out_proj is not None:
            stat_vec = torch.stack([p_miss_final, p_conf_final, p_alive], dim=-1)
            h_out = h_out + self.glrt_out_proj(stat_vec)
        return h_out, z_proj, p_miss_final, p_conf_final, p_alive

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: UCLMLangMemoryState,
        n_loops: int = 1,
    ) -> UCLMLangMemoryState:
        """Ingère un flux brut `[B, T]` d'octets UTF-8 dans l'état récurrent et $\\mathcal{M}_t$."""
        del n_loops
        h_seq, prev_in, next_rot, next_enc_state, _, _, new_tails = self._encode_sequence(
            byte_seq, memory_state
        )
        k1_all, k2_all, v_all, lw_final, _ = self._causal_memory_update(
            h_seq, prev_in, memory_state, collect_snapshots=False
        )
        return UCLMLangMemoryState(
            rot_state=next_rot,
            enc_state=next_enc_state,
            last_byte=byte_seq[:, -1:].long(),
            last_h=h_seq[:, -1, :],
            tail_bytes=new_tails,
            keys_1=k1_all,
            keys_2=k2_all,
            vals=v_all,
            log_weights=lw_final,
        )

    def score_bytes_with_priors(
        self,
        byte_seq: Tensor,
        memory_state: UCLMLangMemoryState,
        n_loops: int = 2,
        prior_probs: Tensor | None = None,
        prior_meta: Tensor | None = None,
    ) -> LangForwardOutput[UCLMLangMemoryState]:
        """Évalue causalement `P(x_t | x_{<t}, M_{<t})` avec priors `LODO-PY5` optionnels."""
        h_seq, prev_in, _, _, p_probs, p_meta, _ = self._encode_sequence(
            byte_seq, memory_state, prior_probs=prior_probs, prior_meta=prior_meta
        )
        k1_all, k2_all, v_all, _, lw_causal = self._causal_memory_update(
            h_seq, prev_in, memory_state, collect_snapshots=True
        )
        h_out, z_proj, p_miss, p_conf, p_alive = self._run_autonomous_loop(
            h_seq, k1_all, k2_all, v_all, lw_causal, n_loops=n_loops
        )
        hf = self.ln_f(h_out)
        logits = F.linear(hf, self.emb.weight[:BYTE_VOCAB_SIZE], self.head_bias).float()

        # Décodeur sphérique exact `C187` Éq. 4 pondéré par p_hit = 1 - p_miss - p_conf (bijection-inv.)
        p_hit_final = (1.0 - p_miss - p_conf).clamp(min=0.0, max=1.0)
        if self.use_living_mem and self.log_kappa_out is not None:
            kappa_out = torch.exp(self.log_kappa_out.clamp(min=-4.0, max=6.0))
            z_unit = F.normalize(z_proj, dim=-1, eps=_EPS)
            e_unit = F.normalize(self.emb.weight[:BYTE_VOCAB_SIZE], dim=-1, eps=_EPS)
            cos_vocab = F.linear(z_unit, e_unit).float()
            logits = logits + (p_hit_final.float() * kappa_out.float()).unsqueeze(-1) * cos_vocab

        if (
            self.use_py5
            and self.tilt_gate is not None
            and p_probs is not None
            and p_meta is not None
        ):
            gate_in = torch.cat(
                [
                    hf,
                    p_meta.to(dtype=hf.dtype),
                    p_miss.unsqueeze(-1).to(dtype=hf.dtype),
                    p_conf.unsqueeze(-1).to(dtype=hf.dtype),
                    (1.0 - p_alive).unsqueeze(-1).to(dtype=hf.dtype),
                ],
                dim=-1,
            )
            # Surcharge M_t > PY5 (#54 pt 1) : (1 - p_hit) efface le prior de surface sur hit épisodique
            override_factor = (
                (1.0 - p_hit_final.float()).unsqueeze(-1) if self.use_living_mem else 1.0
            )
            gamma = override_factor * torch.sigmoid(self.tilt_gate(gate_in)).float()
            if self.training:
                # Dropout PY5 en entraînement seul (anti-paresse C183, #54 pt 1)
                keep_mask = (
                    torch.rand((int(logits.shape[0]), 1, 1), device=logits.device) >= 0.35
                ).float()
                gamma = gamma * keep_mask
            log_prior = torch.log(p_probs.float().clamp(min=1e-7))
            logits = gamma * log_prior + logits

        probs = F.softmax(logits, dim=-1)
        return LangForwardOutput(logits=logits, probs=probs, memory_state=memory_state)

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: UCLMLangMemoryState,
        n_loops: int = 2,
    ) -> LangForwardOutput[UCLMLangMemoryState]:
        """Interface canonique `LangMemProtocol.score_bytes` (sans muter `memory_state`)."""
        return self.score_bytes_with_priors(byte_seq, memory_state, n_loops=n_loops)


# =============================================================================
# 3. Batterie d'invariants `N0` (`verify_c189_n0_invariants`, < 10 s CPU)
# =============================================================================


def _permute_bytes(raw: bytes, perm: Sequence[int]) -> bytes:
    """Applique une bijection `perm` de `0..255` sur une chaîne d'octets."""
    return bytes(perm[b] for b in raw)


def _clone_permuted_model(
    model: UCLMLangModel,
    train_raw: bytes,
    perm: Sequence[int],
) -> UCLMLangModel:
    """Clone `model` et permute `emb[:256]`, `head_bias` et `PY5` par la bijection `perm`."""
    inv_perm = [0] * BYTE_VOCAB_SIZE
    for old_b, new_b in enumerate(perm):
        inv_perm[new_b] = old_b
    inv_t = torch.tensor(inv_perm, dtype=torch.long)

    py5_perm = build_py5_memory(_permute_bytes(train_raw, perm), max_order=model.py5_max_order)
    cloned = UCLMLangModel(
        s_width=model.s_width,
        py5_memory=py5_perm if model.use_py5 else None,
        use_living_mem=model.use_living_mem,
        use_py5=model.use_py5,
        chunk_size=model.chunk_size,
    )
    cloned.load_state_dict(model.state_dict())
    with torch.no_grad():
        cloned.emb.weight[:BYTE_VOCAB_SIZE].copy_(model.emb.weight[:BYTE_VOCAB_SIZE][inv_t])
        cloned.head_bias.copy_(model.head_bias[inv_t])
    cloned.eval()
    return cloned


def verify_c189_n0_invariants(device: torch.device | None = None) -> dict[str, float | bool | int]:
    """Prouve localement tous les invariants structurels `N0` (`#43` & `#44`, `< 10 s` CPU).

    Vérifie :
      1. Iso-paramètres `< 3 %` face à `RoPE` et `MS-GDN` pour `S ∈ {64, 144, 256}` ;
      2. Invariance exacte à une bijection aléatoire des 256 octets (`< 1e-5`, zéro code ASCII câblé) ;
      3. Équivalence causale exacte `ingest(seq[:k]) + score(seq[k:]) == score(seq)[:, k:]` (`< 1e-4`)
         pour `R ∈ {1, 2, 4}` sur `UCLMLang_full` et ablations ;
      4. Zéro fuite et zéro mutation `LODO-PY5` (`totals` identiques avant/après LODO et éval) ;
      5. `Kraft = 1`, stabilité sphérique jusqu'à `R = 8`, `B7` sélectif (`BWT ≈ 0`) et flux de
         gradient BPTT fini (zéro `NaN`) à travers `M_t`, `B7`, boucle `R` et `PY5`.
    """
    t0 = time.perf_counter()
    dev = torch.device("cpu") if device is None else device
    torch.manual_seed(1890)

    # 1) Iso-paramètres < 3 % sur S ∈ {64, 144, 256}
    iso_diffs: dict[str, float] = {}
    for s_w in (64, 144, 256):
        p_uclm = count_trainable_params_p3(
            UCLMLangModel(s_width=s_w, use_living_mem=True, use_py5=True)
        )
        p_msgdn = count_trainable_params_p3(MSGDNLangBaseline(s_width=s_w, n_layers=2))
        p_rope = count_trainable_params_p3(RoPELangBaseline(s_width=s_w, n_layers=2))
        diff_g = abs(p_uclm - p_msgdn) / float(p_msgdn)
        diff_r = abs(p_uclm - p_rope) / float(p_rope)
        assert diff_g < 0.03 and diff_r < 0.03, (
            f"Écart iso-paramètres P3 à S={s_w} : vs MS-GDN={diff_g:.4f}, vs RoPE={diff_r:.4f}"
        )
        iso_diffs[f"S{s_w}_vs_msgdn_pct"] = round(100.0 * diff_g, 3)
        iso_diffs[f"S{s_w}_vs_rope_pct"] = round(100.0 * diff_r, 3)

    # 2) Construction PY5 train synthétique propre + modèle S=64
    sample_train = b"Le chat dort sur le tapis vert. Le chien court dans le jardin calme.\n" * 40
    py5 = build_py5_memory(sample_train, max_order=5)
    totals_before = [dict(t_ord) for t_ord in py5.totals]

    model_full = UCLMLangModel(s_width=64, py5_memory=py5, use_living_mem=True, use_py5=True).to(
        dev
    )
    model_no_mem = UCLMLangModel(s_width=64, py5_memory=py5, use_living_mem=False, use_py5=True).to(
        dev
    )
    model_no_py5 = UCLMLangModel(
        s_width=64, py5_memory=None, use_living_mem=True, use_py5=False
    ).to(dev)
    model_full.eval()
    model_no_mem.eval()
    model_no_py5.eval()

    # 3) Invariance exacte à une bijection aléatoire des 256 octets (#44 pt 1)
    rng = np.random.default_rng(189)
    perm = [int(x) for x in rng.permutation(BYTE_VOCAB_SIZE)]
    perm_t = torch.tensor(perm, dtype=torch.long, device=dev)
    model_perm = _clone_permuted_model(model_full, sample_train, perm).to(dev)

    ctx_raw = b"Dans ce dossier, bakooov renvoie vers demeeek.\n"
    qry_raw = b"Question : vers quoi renvoie bakooov ? "
    ctx_t = bytes_to_tensor(ctx_raw, dev)
    qry_t = bytes_to_tensor(qry_raw, dev)
    ctx_p = bytes_to_tensor(_permute_bytes(ctx_raw, perm), dev)
    qry_p = bytes_to_tensor(_permute_bytes(qry_raw, perm), dev)

    with torch.no_grad():
        m_a = model_full.ingest_context(ctx_t, model_full.init_memory(1, dev), n_loops=2)
        out_a = model_full.score_bytes(qry_t, m_a, n_loops=2)
        m_b = model_perm.ingest_context(ctx_p, model_perm.init_memory(1, dev), n_loops=2)
        out_b = model_perm.score_bytes(qry_p, m_b, n_loops=2)
        # out_b.probs[..., perm[v]] doit égaler out_a.probs[..., v]
        out_b_unperm = out_b.probs.index_select(dim=-1, index=perm_t)
        bijection_max_err = float((out_a.probs - out_b_unperm).abs().max().item())
        assert bijection_max_err < 1e-5, f"Violation invariance bijection 256 : {bijection_max_err}"

    # 4) Équivalence causale exacte ingest(seq[:k]) + score(seq[k:]) == score(seq)[:, k:]
    seq_probe = bytes_to_tensor(ctx_raw + qry_raw, dev)
    split_k = len(ctx_raw)
    max_causal_err = 0.0
    max_kraft_err = 0.0
    with torch.no_grad():
        for mdl in (model_full, model_no_mem, model_no_py5):
            for r_step in (1, 2, 4):
                m0 = mdl.init_memory(1, dev)
                full_out = mdl.score_bytes(seq_probe, m0, n_loops=r_step)
                mk = mdl.ingest_context(seq_probe[:, :split_k], m0, n_loops=r_step)
                split_out = mdl.score_bytes(seq_probe[:, split_k:], mk, n_loops=r_step)
                err = float((full_out.probs[:, split_k:] - split_out.probs).abs().max().item())
                k_err = float((full_out.probs.sum(dim=-1) - 1.0).abs().max().item())
                max_causal_err = max(max_causal_err, err)
                max_kraft_err = max(max_kraft_err, k_err)
                assert err < 1e-4, f"Décalage causal R={r_step} : {err:.2e}"
                assert k_err < 1e-5, f"Violation Kraft=1 R={r_step} : {k_err:.2e}"

        # 2-splits consécutifs : ingest(ctx) -> ingest(qry[:k2]) -> score(qry[k2:]) == score(all)
        k2 = len(qry_raw) // 2
        m_2a = model_full.ingest_context(ctx_t, model_full.init_memory(1, dev), n_loops=2)
        m_2b = model_full.ingest_context(qry_t[:, :k2], m_2a, n_loops=2)
        out_2s = model_full.score_bytes(qry_t[:, k2:], m_2b, n_loops=2)
        out_full2 = model_full.score_bytes(seq_probe, model_full.init_memory(1, dev), n_loops=2)
        err_2split = float((out_full2.probs[:, split_k + k2 :] - out_2s.probs).abs().max().item())
        max_causal_err = max(max_causal_err, err_2split)
        assert err_2split < 1e-4, f"Décalage causal 2-splits : {err_2split:.2e}"

        # Stabilité à R = 8 + boucle vivante sur miss même à kappa = 20 (#51)
        out_r8 = model_full.score_bytes(qry_t, m_a, n_loops=8)
        assert bool(torch.isfinite(out_r8.probs).all().item())
        assert float((out_r8.probs.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5
        assert model_full.log_kappa is not None
        old_lk = float(model_full.log_kappa.item())
        model_full.log_kappa.fill_(math.log(20.0))
        out_k20_r1 = model_full.score_bytes(qry_t, model_full.init_memory(1, dev), n_loops=1)
        out_k20_r4 = model_full.score_bytes(qry_t, model_full.init_memory(1, dev), n_loops=4)
        loop_alive_k20_diff = float((out_k20_r4.probs - out_k20_r1.probs).abs().max().item())
        model_full.log_kappa.fill_(old_lk)
        assert loop_alive_k20_diff > 1e-4, (
            f"Boucle morte sur miss à kappa=20 (#51) : diff={loop_alive_k20_diff:.2e}"
        )

    # 5) Zéro fuite et zéro mutation PY5 en LODO et après évaluation
    probe_win = bytes_to_tensor(sample_train[:128], dev)
    p_lodo, m_lodo = precompute_lodo_train_priors(py5, probe_win)
    assert p_lodo.shape == (1, 128, BYTE_VOCAB_SIZE) and m_lodo.shape == (1, 128, 2)
    assert [dict(t_ord) for t_ord in py5.totals] == totals_before, "Mutation PY5 détectée !"

    # 6) B7 sélectif & BWT ≈ 0 sur clés orthogonales à haute concentration
    with torch.no_grad():
        s_w = 64
        kappa_hi = torch.tensor(float(s_w), device=dev)
        lz_hi = log_z_vmf(s_w, kappa_hi, model_full.gl_nodes, model_full.gl_weights)
        q_mat, _ = torch.linalg.qr(torch.randn(s_w, 4, device=dev))
        k_old = q_mat[:, :2].T.unsqueeze(0)  # [1, 2, S] (2 clés orthogonales)
        k_rev = q_mat[:, 0:1].T.unsqueeze(0)  # [1, 1, S] (révise uniquement slot 0)
        sim = torch.einsum("bms,bns->bmn", k_rev, k_old).pow(2)  # K_otimes(k, k) = <k,k>^2
        log_bf = kappa_hi * sim - lz_hi
        lw_old = torch.zeros((1, 2), device=dev)
        log_denom = torch.logaddexp(
            torch.zeros((1, 1), device=dev), torch.logsumexp(lw_old, -1, keepdim=True)
        )
        slot_logit = log_bf[:, 0, :] + lw_old - log_denom
        u_ov = torch.tensor([[0.9999]], device=dev)
        decay = torch.logaddexp(
            torch.zeros((1, 1), device=dev), torch.log1p(-u_ov) + slot_logit
        ) - F.softplus(slot_logit)
        w_after = torch.exp(lw_old + decay)[0]
        w_rev_after = float(w_after[0].item())
        w_untouched_after = float(w_after[1].item())
        bwt_n0 = abs(1.0 - w_untouched_after)
        assert w_rev_after < 1e-3 and bwt_n0 < 1e-5, (
            f"Échec B7 sélectif N0 : w_rev={w_rev_after:.2e}, bwt={bwt_n0:.2e}"
        )

    # 7) Flux de gradient BPTT complet sans NaN (ingest + score + boucle R=2 + B7)
    model_full.train()
    opt = torch.optim.AdamW(model_full.parameters(), lr=1e-3)
    opt.zero_grad()
    m_tr = model_full.ingest_context(ctx_t, model_full.init_memory(1, dev), n_loops=2)
    out_tr = model_full.score_bytes(qry_t, m_tr, n_loops=2)
    loss = F.cross_entropy(out_tr.logits.reshape(-1, BYTE_VOCAB_SIZE), qry_t.reshape(-1))
    torch.autograd.backward(loss)
    grad_sq = 0.0
    n_with_grad = 0
    for p in model_full.parameters():
        if p.requires_grad and p.grad is not None:
            assert bool(torch.isfinite(p.grad).all().item()), "Gradient NaN/Inf détecté !"
            grad_sq += float(p.grad.pow(2).sum().item())
            n_with_grad += 1
    assert grad_sq > 0.0 and n_with_grad > 10
    model_full.eval()

    elapsed = time.perf_counter() - t0
    return {
        "n0_pass": True,
        "elapsed_sec": round(elapsed, 3),
        "bijection_256_max_err": bijection_max_err,
        "causal_split_max_err": max_causal_err,
        "kraft_max_err": max_kraft_err,
        "b7_revised_weight_after": w_rev_after,
        "b7_untouched_bwt_err": bwt_n0,
        "bptt_grad_norm": round(math.sqrt(grad_sq), 4),
        "bptt_params_with_grad": n_with_grad,
        "loop_alive_k20_r1_r4_diff": round(loop_alive_k20_diff, 6),
        "py5_zero_mutation_verified": True,
        **iso_diffs,
    }


# =============================================================================
# 4. Entraînement équitable `D1` (prose LODO + épisodes `split="train"` B/D) & Arène
# =============================================================================


def _stack_bytes_batch(seqs: Sequence[bytes], device: torch.device) -> Tensor:
    """Empile des séquences d'octets de même longueur en `LongTensor [B, T]`."""
    t_len = len(seqs[0])
    assert all(len(s) == t_len for s in seqs), "Longueurs d'octets inégales dans le lot épisodique"
    arr = np.stack([np.frombuffer(s, dtype=np.uint8) for s in seqs], axis=0).astype(np.int64)
    return torch.from_numpy(arr.copy()).to(device)


def _episode_nll_loss_batch[StateT](
    model: LangMemProtocol[StateT],
    eps_b: Sequence[LangMemoryEpisode],
    eps_d: Sequence[LangP6Episode],
    n_loops: int,
    device: torch.device,
) -> Tensor:
    """Perte NLL générative vectorisée sur lots d'épisodes bruts (`split="train"` B et D).

    Exerce directement la même chaîne `ingest_context -> score_bytes` que l'évaluation cachée
    (y compris la révision incrémentale `B7`, l'injection 1-shot `P8` et l'abstention `P6`),
    avec `0` label auxiliaire et `4×` plus d'épisodes par pas de gradient à coût équivalent.
    """
    losses: list[Tensor] = []

    if len(eps_b) > 0:
        nb = len(eps_b)
        m0 = model.init_memory(nb, device)
        m1 = model.ingest_context(
            _stack_bytes_batch([e.base_passage for e in eps_b], device), m0, n_loops=n_loops
        )

        m1_q = model.ingest_context(
            _stack_bytes_batch([e.query_2hop_prefix for e in eps_b], device), m1, n_loops=n_loops
        )
        tgt_pre = _stack_bytes_batch([e.candidates[e.pre_b7_target_idx] for e in eps_b], device)
        out_pre = model.score_bytes(tgt_pre, m1_q, n_loops=n_loops)
        losses.append(
            F.cross_entropy(out_pre.logits.reshape(-1, BYTE_VOCAB_SIZE), tgt_pre.reshape(-1))
        )

        m2 = model.ingest_context(
            _stack_bytes_batch([e.revision_passage for e in eps_b], device), m1, n_loops=n_loops
        )
        m2_q = model.ingest_context(
            _stack_bytes_batch([e.query_2hop_prefix for e in eps_b], device), m2, n_loops=n_loops
        )
        tgt_post = _stack_bytes_batch([e.candidates[e.post_b7_target_idx] for e in eps_b], device)
        out_post = model.score_bytes(tgt_post, m2_q, n_loops=n_loops)
        losses.append(
            F.cross_entropy(out_post.logits.reshape(-1, BYTE_VOCAB_SIZE), tgt_post.reshape(-1))
        )

        m2_u = model.ingest_context(
            _stack_bytes_batch([e.untouched_query_prefix for e in eps_b], device),
            m2,
            n_loops=n_loops,
        )
        tgt_u = _stack_bytes_batch([e.candidates[e.untouched_target_idx] for e in eps_b], device)
        out_u = model.score_bytes(tgt_u, m2_u, n_loops=n_loops)
        losses.append(F.cross_entropy(out_u.logits.reshape(-1, BYTE_VOCAB_SIZE), tgt_u.reshape(-1)))

        m3 = model.ingest_context(
            _stack_bytes_batch([e.inject_passage for e in eps_b], device), m2, n_loops=n_loops
        )
        m3_q = model.ingest_context(
            _stack_bytes_batch([e.inject_query_prefix for e in eps_b], device), m3, n_loops=n_loops
        )
        tgt_inj = _stack_bytes_batch([e.candidates[e.inject_target_idx] for e in eps_b], device)
        out_inj = model.score_bytes(tgt_inj, m3_q, n_loops=n_loops)
        losses.append(
            F.cross_entropy(out_inj.logits.reshape(-1, BYTE_VOCAB_SIZE), tgt_inj.reshape(-1))
        )

    if len(eps_d) > 0:
        nd = len(eps_d)
        md0 = model.init_memory(nd, device)
        seq_d = _stack_bytes_batch(
            [e.passage + e.query_prefix + e.candidates[e.target_idx] for e in eps_d], device
        )
        t_ans = len(eps_d[0].candidates[0])
        out_d = model.score_bytes(seq_d, md0, n_loops=n_loops)
        ctx_loss = F.cross_entropy(
            out_d.logits[:, :-t_ans].reshape(-1, BYTE_VOCAB_SIZE), seq_d[:, :-t_ans].reshape(-1)
        )
        ans_loss = F.cross_entropy(
            out_d.logits[:, -t_ans:].reshape(-1, BYTE_VOCAB_SIZE), seq_d[:, -t_ans:].reshape(-1)
        )
        losses.append(ans_loss + 0.15 * ctx_loss)

    return torch.stack(losses).mean()


def train_model_p3[StateT](
    name: str,
    model: LangMemProtocol[StateT],
    nn_module: nn.Module,
    train_windows: Tensor,
    lodo_probs: Tensor | None,
    lodo_meta: Tensor | None,
    eps_b_train: Sequence[LangMemoryEpisode],
    eps_d_train: Sequence[LangP6Episode],
    steps: int,
    batch_size: int,
    lr: float,
    train_loops: int,
    ep_weight: float,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    """Entraîne un modèle sur le même flux `D1` (prose + `split="train"` B/D, zéro `P2`/`P12`)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    nn_module.train()
    opt = torch.optim.AdamW(nn_module.parameters(), lr=lr, weight_decay=0.01)
    n_win = int(train_windows.shape[0])
    n_eb = len(eps_b_train)
    n_ed = len(eps_d_train)

    last_prose_bpc = 8.0
    last_ep_bpc = 8.0

    for step in range(steps):
        # Décroissance cosinus propre
        prog = float(step) / float(max(1, steps - 1))
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad()
        idx_w = rng.integers(0, n_win, size=batch_size)
        idx_t = torch.from_numpy(idx_w).long()
        w_batch = train_windows[idx_t].to(device)

        if (
            isinstance(nn_module, UCLMLangModel)
            and nn_module.use_py5
            and lodo_probs is not None
            and lodo_meta is not None
        ):
            p_b = lodo_probs[idx_t].to(device)
            m_b = lodo_meta[idx_t].to(device)
            logits_w = nn_module.score_bytes_with_priors(
                w_batch,
                nn_module.init_memory(batch_size, device),
                n_loops=train_loops,
                prior_probs=p_b,
                prior_meta=m_b,
            ).logits
        else:
            logits_w = model.score_bytes(
                w_batch, model.init_memory(batch_size, device), n_loops=train_loops
            ).logits
        loss_prose = F.cross_entropy(logits_w.reshape(-1, BYTE_VOCAB_SIZE), w_batch.reshape(-1))

        total_loss = loss_prose
        if ep_weight > 0.0 and n_eb > 0 and n_ed > 0:
            # Lots équilibrés : 2 épisodes Suite B + 4 épisodes Suite D (1 par régime P6)
            b_idx = [(step * 2 + j) % n_eb for j in range(min(2, n_eb))]
            d_base = (step * 4) % max(4, (n_ed // 4) * 4)
            d_idx = [(d_base + j) % n_ed for j in range(min(4, n_ed))]
            loss_ep = _episode_nll_loss_batch(
                model,
                [eps_b_train[i] for i in b_idx],
                [eps_d_train[i] for i in d_idx],
                n_loops=train_loops,
                device=device,
            )
            total_loss = loss_prose + ep_weight * loss_ep
            last_ep_bpc = float(loss_ep.item()) / math.log(2.0)

        torch.autograd.backward(total_loss)
        torch.nn.utils.clip_grad_norm_(nn_module.parameters(), 1.0)
        opt.step()
        last_prose_bpc = float(loss_prose.item()) / math.log(2.0)

    nn_module.eval()
    elapsed = time.perf_counter() - t0
    print(
        f"  [train] {name:<18} | steps={steps} | prose_bpc={last_prose_bpc:.3f} | "
        f"ep_bpc={last_ep_bpc:.3f} | {elapsed:.1f}s",
        flush=True,
    )
    return {
        "train_steps": float(steps),
        "final_prose_bpc": round(last_prose_bpc, 4),
        "final_ep_bpc": round(last_ep_bpc, 4),
        "train_sec": round(elapsed, 2),
    }


def evaluate_all_four_suites[StateT](
    model: LangMemProtocol[StateT],
    test_windows: Tensor,
    eps_b_hidden: Sequence[LangMemoryEpisode],
    eps_d_hidden: Sequence[LangP6Episode],
    p12_pairs: Sequence[P12MinimalPair],
    diabla_windows: Tensor,
    n_loops_prose: int,
    n_loops_ep: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Évalue un modèle sur les 4 suites cachées officielles de `oracle/c189_lang_bench.py`."""
    sa = evaluate_suite_a_compression(model, test_windows, n_loops=n_loops_prose, device=device)
    sb = evaluate_suite_b_p8_b7(model, eps_b_hidden, n_loops=n_loops_ep, device=device)
    sc = evaluate_suite_c_p2_p12(
        model,
        p12_pairs=p12_pairs,
        diabla_windows=diabla_windows,
        max_b5_pairs=20,
        n_loops=n_loops_prose,
        device=device,
    )
    sd = evaluate_suite_d_p6_vnm(model, eps_d_hidden, n_loops=n_loops_ep, device=device)
    return {
        "suite_a_compression": sa,
        "suite_b_p8_b7": sb,
        "suite_c_p2_p12": sc,
        "suite_d_p6_vnm": sd,
    }


def run_d1_small_volume_curve(
    train_raw_full: bytes,
    test_windows: Tensor,
    s_width: int,
    steps_per_vol: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> list[dict[str, float | int]]:
    """Mesure la courbe d'efficacité `D1` à petit volume (`16 Ko -> 64 Ko -> 256 Ko -> 524 Ko`)."""
    volumes = (16_384, 65_536, 262_144, len(train_raw_full))
    curve: list[dict[str, float | int]] = []
    print("\n[D1] Courbe petit volume (valid.txt[100k:200k] caché) :", flush=True)
    for vol in volumes:
        raw_sub = train_raw_full[:vol]
        n_w = len(raw_sub) // WINDOW_LEN
        arr = np.frombuffer(raw_sub[: n_w * WINDOW_LEN], dtype=np.uint8).astype(np.int64)
        win_sub = torch.from_numpy(arr.copy()).view(n_w, WINDOW_LEN)
        py5_sub = build_py5_memory(raw_sub, max_order=5)
        py5_base = LODOPY5LangBaseline(train_raw=raw_sub, max_order=5)
        bpc_py5 = evaluate_suite_a_compression(py5_base, test_windows, n_loops=1, device=device)[
            "bpc"
        ]

        # Précalcule LODO sur au plus 256 fenêtres tirées uniformément de raw_sub pour le budget CPU
        n_lodo = min(n_w, 256)
        stride_idx = torch.linspace(0, n_w - 1, steps=n_lodo).long()
        win_lodo = win_sub[stride_idx]
        p_lodo, m_lodo = precompute_lodo_train_priors(py5_sub, win_lodo)

        msgdn_v = MSGDNLangBaseline(s_width=s_width, n_layers=2).to(device)
        train_model_p3(
            f"MSGDN_{vol // 1024}Ko",
            msgdn_v,
            msgdn_v,
            win_lodo,
            None,
            None,
            [],
            [],
            steps=steps_per_vol,
            batch_size=batch_size,
            lr=lr,
            train_loops=1,
            ep_weight=0.0,
            seed=189 + vol,
            device=device,
        )
        res_g = evaluate_suite_a_compression(msgdn_v, test_windows, n_loops=1, device=device)

        uclm_v = UCLMLangModel(
            s_width=s_width, py5_memory=py5_sub, use_living_mem=True, use_py5=True
        ).to(device)
        train_model_p3(
            f"UCLM_{vol // 1024}Ko",
            uclm_v,
            uclm_v,
            win_lodo,
            p_lodo,
            m_lodo,
            [],
            [],
            steps=steps_per_vol,
            batch_size=batch_size,
            lr=lr,
            train_loops=1,
            ep_weight=0.0,
            seed=189 + vol,
            device=device,
        )
        res_u = evaluate_suite_a_compression(uclm_v, test_windows, n_loops=1, device=device)

        entry: dict[str, float | int] = {
            "train_bytes": vol,
            "py5_bpc": round(bpc_py5, 4),
            "msgdn_bpc": round(res_g["bpc"], 4),
            "msgdn_ctx_sens": round(res_g["ctx_sens"], 4),
            "uclm_full_bpc": round(res_u["bpc"], 4),
            "uclm_full_ctx_sens": round(res_u["ctx_sens"], 4),
        }
        curve.append(entry)
        print(
            f"  vol={vol // 1024:>3} Ko | PY5={entry['py5_bpc']:.3f} | "
            f"MS-GDN={entry['msgdn_bpc']:.3f} (ctx={entry['msgdn_ctx_sens']:+.4f}) | "
            f"UCLM={entry['uclm_full_bpc']:.3f} (ctx={entry['uclm_full_ctx_sens']:+.4f})",
            flush=True,
        )
    return curve


@torch.no_grad()
def measure_write_gate_selectivity(
    model: UCLMLangModel,
    prose_windows: Tensor,
    eps_b: Sequence[LangMemoryEpisode],
    device: torch.device,
) -> dict[str, float]:
    """Mesure la sélectivité spontanée (type `Ark`) de la porte d'écriture $g_t$ (0 parseur)."""
    if not model.use_living_mem or model.write_gate is None:
        return {"mean_g_prose": 0.0, "mean_g_episode": 0.0, "selectivity_ratio": 1.0}

    def _mean_g(seq_t: Tensor) -> float:
        m0 = model.init_memory(int(seq_t.shape[0]), device)
        h_seq, prev_in, _, _, _, _, _ = model._encode_sequence(seq_t, m0)
        h_prev = h_seq[:, :-1, :]
        h_cur = h_seq[:, 1:, :]
        obs_tok = prev_in[:, 1:]
        base_logits = F.linear(
            model.ln_f(h_prev), model.emb.weight[:BYTE_VOCAB_SIZE], model.head_bias
        ).float()
        nll_obs = -F.log_softmax(base_logits, dim=-1).gather(-1, obs_tok.unsqueeze(-1)).squeeze(-1)
        surp = (nll_obs / math.log(float(BYTE_VOCAB_SIZE))).clamp(min=0.0, max=2.0)
        w_in = torch.cat([h_cur, surp.to(dtype=h_cur.dtype).unsqueeze(-1)], dim=-1)
        assert model.write_gate is not None
        g_val = torch.sigmoid(model.write_gate(w_in).squeeze(-1))
        return float(g_val.mean().item())

    g_prose = _mean_g(prose_windows[:4].to(device))
    ep_batch = _stack_bytes_batch([e.base_passage for e in eps_b[:4]], device)
    g_ep = _mean_g(ep_batch)
    return {
        "mean_g_prose": round(g_prose, 4),
        "mean_g_episode": round(g_ep, 4),
        "selectivity_ratio": round(g_ep / max(g_prose, 1e-6), 3),
    }


def run_c189_arena(
    s_width: int = 64,
    train_steps: int = 180,
    batch_size: int = 4,
    lr: float = 4e-3,
    n_train_lodo_windows: int = 512,
    n_eval_windows: int = 16,
    n_eval_eps_b: int = 12,
    n_eval_eps_d: int = 16,
    d1_steps: int = 60,
    out_path: Path = RESULTS_OUT_PATH_P3,
    device: torch.device | None = None,
) -> dict[str, object]:
    """Exécute la batterie `N0` + l'arène complète Palier 3 (`C189`) et exporte le JSON."""
    t0 = time.perf_counter()
    dev = torch.device("cpu") if device is None else device

    print("=== [1/5] Vérification des invariants N0 C189 ===", flush=True)
    n0_report = verify_c189_n0_invariants(device=dev)
    print(
        f"N0 PASS ({n0_report['elapsed_sec']}s) | bijection={n0_report['bijection_256_max_err']:.1e} | "
        f"causal={n0_report['causal_split_max_err']:.1e} | Kraft={n0_report['kraft_max_err']:.1e} | "
        f"B7_bwt={n0_report['b7_untouched_bwt_err']:.1e}",
        flush=True,
    )

    print(
        "=== [2/5] Chargement corpus réel D1 (524 Ko train, valid[100k:200k] caché) ===", flush=True
    )
    splits = load_d1_corpus_splits(
        train_bytes=524_288,
        val_bytes=VAL_BYTE_CUTOFF,
        test_bytes=100_000,
        max_eval_windows=max(n_eval_windows, 32),
    )
    train_lower = splits.train_raw.decode("utf-8", errors="ignore").lower().encode("utf-8")
    p12_pairs, p12_leak = load_p12_unseen_pairs(splits.train_raw)
    diabla_w = load_diabla_french_windows(max_windows=12)
    assert splits.window_overlap_count == 0 and p12_leak == 0.0

    # Épisodes train STRICTEMENT UNIQUES (0 répétition -> 0 mémorisation possible) et test_hidden
    n_ep_b_tr = max(256, train_steps * 2)
    n_ep_d_tr = max(512, train_steps * 4)
    eps_b_train = generate_lang_memory_episodes(
        "train", n_episodes=n_ep_b_tr, n_facts=8, base_seed=0, forbidden_train_lower=train_lower
    )
    eps_d_train = generate_lang_p6_episodes(
        "train", n_episodes=n_ep_d_tr, n_facts=6, base_seed=0, forbidden_train_lower=train_lower
    )
    eps_b_hid = generate_lang_memory_episodes(
        "test_hidden",
        n_episodes=n_eval_eps_b,
        n_facts=8,
        base_seed=0,
        forbidden_train_lower=train_lower,
    )
    eps_d_hid = generate_lang_p6_episodes(
        "test_hidden",
        n_episodes=n_eval_eps_d,
        n_facts=6,
        base_seed=0,
        forbidden_train_lower=train_lower,
    )
    test_win = splits.test_hidden_windows[:n_eval_windows]

    # Table analytique PY5 fittée sur 100 % de train.txt (524 Ko), zéro fuite valid
    py5_full = build_py5_memory(splits.train_raw, max_order=5)
    py5_totals_init = [dict(t_ord) for t_ord in py5_full.totals]
    # Découpe l'intégralité des 524 Ko de train_raw (2048 fenêtres) puis échantillonne uniformément
    n_w_all = len(splits.train_raw) // WINDOW_LEN
    tr_arr = np.frombuffer(splits.train_raw[: n_w_all * WINDOW_LEN], dtype=np.uint8).astype(
        np.int64
    )
    all_train_windows = torch.from_numpy(tr_arr.reshape(n_w_all, WINDOW_LEN).copy())
    stride_idx = torch.linspace(0, n_w_all - 1, steps=min(n_w_all, n_train_lodo_windows)).long()
    train_win_sub = all_train_windows[stride_idx]
    t_lodo0 = time.perf_counter()
    lodo_probs, lodo_meta = precompute_lodo_train_priors(py5_full, train_win_sub)
    print(
        f"  PY5(524 Ko) + LODO({int(train_win_sub.shape[0])}/{n_w_all} fenêtres) prêt en "
        f"{time.perf_counter() - t_lodo0:.2f}s",
        flush=True,
    )

    print("=== [3/5] Évaluation des témoins analytiques (Oracle & LODO-PY5 pur) ===", flush=True)
    oracle = OracleLangMemBaseline(train_raw=splits.train_raw)
    py5_pure = LODOPY5LangBaseline(train_raw=splits.train_raw, max_order=5)
    results_models: dict[str, dict[str, object]] = {}

    results_models["Oracle"] = {
        "params": 0,
        "eval": evaluate_all_four_suites(
            oracle,
            test_win,
            eps_b_hid,
            eps_d_hid,
            p12_pairs,
            diabla_w,
            n_loops_prose=1,
            n_loops_ep=2,
            device=dev,
        ),
    }
    results_models["LODO_PY5_pure"] = {
        "params": 0,
        "eval": evaluate_all_four_suites(
            py5_pure,
            test_win,
            eps_b_hid,
            eps_d_hid,
            p12_pairs,
            diabla_w,
            n_loops_prose=1,
            n_loops_ep=1,
            device=dev,
        ),
    }

    print(
        f"=== [4/5] Entraînement équitable iso-paramètres S={s_width} (steps={train_steps}) ===",
        flush=True,
    )
    rope = RoPELangBaseline(s_width=s_width, n_layers=2).to(dev)
    msgdn = MSGDNLangBaseline(s_width=s_width, n_layers=2).to(dev)
    uclm_full = UCLMLangModel(
        s_width=s_width, py5_memory=py5_full, use_living_mem=True, use_py5=True
    ).to(dev)
    uclm_no_mem = UCLMLangModel(
        s_width=s_width, py5_memory=py5_full, use_living_mem=False, use_py5=True
    ).to(dev)
    uclm_no_py5 = UCLMLangModel(
        s_width=s_width, py5_memory=None, use_living_mem=True, use_py5=False
    ).to(dev)

    def _run_one_neural[StateT](
        m_name: str,
        model: LangMemProtocol[StateT],
        nn_mod: nn.Module,
        t_loops: int,
        p_lodo: Tensor | None,
        m_lodo: Tensor | None,
    ) -> dict[str, object]:
        tr_info = train_model_p3(
            m_name,
            model,
            nn_mod,
            train_win_sub,
            p_lodo,
            m_lodo,
            eps_b_train,
            eps_d_train,
            steps=train_steps,
            batch_size=batch_size,
            lr=lr,
            train_loops=t_loops,
            ep_weight=0.75,
            seed=189,
            device=dev,
        )
        ev = evaluate_all_four_suites(
            model,
            test_win,
            eps_b_hid,
            eps_d_hid,
            p12_pairs,
            diabla_w,
            n_loops_prose=t_loops,
            n_loops_ep=t_loops,
            device=dev,
        )
        out_entry: dict[str, object] = {
            "params": count_trainable_params_p3(nn_mod),
            "train": tr_info,
            "eval": ev,
        }
        if (
            isinstance(nn_mod, UCLMLangModel)
            and nn_mod.log_kappa is not None
            and nn_mod.log_kappa_conf is not None
            and nn_mod.log_kappa_out is not None
        ):
            out_entry["learned_kappa"] = round(float(torch.exp(nn_mod.log_kappa).item()), 4)
            out_entry["learned_kappa_conf"] = round(
                float(torch.exp(nn_mod.log_kappa_conf).item()), 4
            )
            out_entry["learned_kappa_out"] = round(float(torch.exp(nn_mod.log_kappa_out).item()), 4)
            out_entry["write_gate_selectivity"] = measure_write_gate_selectivity(
                nn_mod, test_win, eps_b_hid, dev
            )
        return out_entry

    results_models["RoPE_iso"] = _run_one_neural("RoPE_iso", rope, rope, 1, None, None)
    results_models["MSGDN_iso"] = _run_one_neural("MSGDN_iso", msgdn, msgdn, 1, None, None)
    results_models["UCLMLang_full"] = _run_one_neural(
        "UCLMLang_full", uclm_full, uclm_full, 2, lodo_probs, lodo_meta
    )
    results_models["UCLMLang_no_mem"] = _run_one_neural(
        "UCLMLang_no_mem", uclm_no_mem, uclm_no_mem, 2, lodo_probs, lodo_meta
    )
    results_models["UCLMLang_no_py5"] = _run_one_neural(
        "UCLMLang_no_py5", uclm_no_py5, uclm_no_py5, 2, None, None
    )

    # Scaling R = 1 -> 2 -> 4 à poids gelés sur UCLMLang_full
    loop_scaling: dict[str, dict[str, dict[str, float]]] = {}
    for r_val in (1, 2, 4):
        loop_scaling[f"R{r_val}"] = {
            "suite_a_compression": evaluate_suite_a_compression(
                uclm_full, test_win, n_loops=r_val, device=dev
            ),
            "suite_b_p8_b7": evaluate_suite_b_p8_b7(
                uclm_full, eps_b_hid, n_loops=r_val, device=dev
            ),
            "suite_d_p6_vnm": evaluate_suite_d_p6_vnm(
                uclm_full, eps_d_hid, n_loops=r_val, device=dev
            ),
        }

    # Vérification finale : zéro mutation PY5 sur l'intégralité de l'arène
    assert [dict(t_ord) for t_ord in py5_full.totals] == py5_totals_init, "Mutation PY5 en arène !"
    print("=== [5/5] Courbe D1 petit volume & Export JSON ===", flush=True)
    d1_curve = run_d1_small_volume_curve(
        splits.train_raw,
        test_windows=test_win[:12],
        s_width=s_width,
        steps_per_vol=d1_steps,
        batch_size=batch_size,
        lr=lr,
        device=dev,
    )

    elapsed_total = time.perf_counter() - t0
    report: dict[str, object] = {
        "experiment_id": "C189_UCLM_P3_LANG_ARENA",
        "config": {
            "s_width": s_width,
            "train_steps": train_steps,
            "batch_size": batch_size,
            "lr": lr,
            "train_bytes": len(splits.train_raw),
            "train_lodo_windows": int(train_win_sub.shape[0]),
            "eval_windows": int(test_win.shape[0]),
            "eval_eps_b": len(eps_b_hid),
            "eval_eps_d": len(eps_d_hid),
            "p12_unseen_pairs": len(p12_pairs),
            "p12_train_leak_rate": p12_leak,
            "corpus_window_overlap": splits.window_overlap_count,
            "elapsed_sec": round(elapsed_total, 2),
        },
        "n0_invariants": n0_report,
        "models": results_models,
        "frozen_loop_scaling_uclm_full": loop_scaling,
        "d1_small_volume_curve": d1_curve,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Résumé synthétique en stdout
    print(f"\n=== RÉSUMÉ C189 P3 ({elapsed_total:.1f}s) ===", flush=True)
    for m_name, entry in results_models.items():
        ev_d = entry["eval"]
        assert isinstance(ev_d, dict)
        sa = ev_d["suite_a_compression"]
        sb = ev_d["suite_b_p8_b7"]
        sc = ev_d["suite_c_p2_p12"]
        sd = ev_d["suite_d_p6_vnm"]
        assert (
            isinstance(sa, dict)
            and isinstance(sb, dict)
            and isinstance(sc, dict)
            and isinstance(sd, dict)
        )
        print(
            f"  {m_name:<16} (P={entry['params']:>7}) | "
            f"A:bpc={sa['bpc']:.3f} ctx={sa['ctx_sens']:+.4f} | "
            f"B:pre={sb['pre_b7_2hop_acc']:.2f} post={sb['post_b7_2hop_acc']:.2f} "
            f"inj={sb['inject_1shot_acc']:.2f} BWT={sb['bwt']:+.2f} | "
            f"C:SA={sc['stage_a_acc']:.2f} P2={sc['p2_typo_acc']:.2f} "
            f"P12={sc['p12_clean_acc']:.2f}/{sc['p12_noisy_acc']:.2f} dia={sc['diabla_bpc']:.3f} | "
            f"D:VNM={sd['vnm_utility_mean']:+.3f} ECE={sd['ece']:.3f}",
            flush=True,
        )
    print("  Loop scaling gelé UCLMLang_full (R=1 -> R=2 -> R=4) :", flush=True)
    for rk, rv in loop_scaling.items():
        print(
            f"    {rk}: bpc={rv['suite_a_compression']['bpc']:.3f} | "
            f"B(pre={rv['suite_b_p8_b7']['pre_b7_2hop_acc']:.2f}, "
            f"post={rv['suite_b_p8_b7']['post_b7_2hop_acc']:.2f}, "
            f"inj={rv['suite_b_p8_b7']['inject_1shot_acc']:.2f}, "
            f"BWT={rv['suite_b_p8_b7']['bwt']:+.2f}) | "
            f"D(VNM={rv['suite_d_p6_vnm']['vnm_utility_mean']:+.3f}, "
            f"ECE={rv['suite_d_p6_vnm']['ece']:.3f})",
            flush=True,
        )
    return report


def main() -> None:
    """Point d'entrée CLI : `--n0-only` (< 10 s CPU) ou arène complète `C189`."""
    parser = argparse.ArgumentParser(description="C189 — UCLM Palier 3 Langage D1 × M_t × LODO-PY5")
    parser.add_argument(
        "--n0-only", action="store_true", help="Exécute uniquement les invariants N0"
    )
    parser.add_argument("--s-width", type=int, default=64)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--d1-steps", type=int, default=60)
    parser.add_argument("--out", type=Path, default=RESULTS_OUT_PATH_P3)
    args = parser.parse_args()

    if args.n0_only:
        rep = verify_c189_n0_invariants()
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
        return

    run_c189_arena(
        s_width=args.s_width,
        train_steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        d1_steps=args.d1_steps,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
