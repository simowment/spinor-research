r"""C190 — `UCLM-P4` : Unification Langage UTF-8 brut + Outils exécutables + Physique 4D (`P7`/`P11`/`D4`).

Implémentation unifiée Palier 4 (poids uniques $\theta$, mémoire vivante unique $\mathcal{M}_t$,
paramètre d'échelle unique $S = k^2 \implies H = d = \sqrt{S}$, zéro branche `if modality`,
zéro parseur d'octets `D3`, zéro constante arbitraire, `mypy --strict`, zéro `Any`) :

1. **Entrée & sortie strictement homogènes `D4` (`UnifiedStreamBatch`, `MultimodalOutput`)** :
   - Toute observation — phrase française en **octets UTF-8 bruts `0..255`**, trace d'outil
     exécutable (`eval_rpn_program` de `c188`) ou fenêtre de trajectoire physique continue 4D
     (`_rk4_step_4d` de `c188`) — entre par la même projection :
     $$e_p = E_{\text{byte}}[\text{tok}_p] + W_{\text{num}}\operatorname{asinh}(x_{\text{num}, p})$$
   - Zéro accès à `modality_meta`, zéro parseur sur `\n`/`.`/` `, invariance exacte (`0.0`) à
     toute bijection aléatoire des 256 octets.
2. **Mémoire vivante partagée $\mathcal{M}_t$ & cœur bouclé autonome non-effondré (`#51`/`#53`)** :
   - Réutilise directement `_update_living_memory` (`K_otimes`, GL128 `float64`, `step_memory ==
     revise_memory`, `B7` log-poids sans tag) et `_query_living_memory` de `oracle/c187_uclm.py`,
     avec écriture parcimonieuse par porte apprise $g_{\text{write}} \in (0, 1)$.
   - Boucle autonome `MS-GDN` (`C185`) à combinaison convexe (`q_stop = p_alive * h_term`,
     `z_final = norm(z_acc + p_alive * z)` — ne tue pas `p_alive` sur un `miss` `#51/#53`),
     `Kraft = 1` exact et 3 têtes minces évaluées inconditionnellement (`discrete_probs`,
     `cont_action`, `pred_next`).
3. **Preuve causale bidirectionnelle `P7` sur `test_hidden` strictement disjoint** :
   - Pseudomots 4 octets disjoints (`BLAKE2b`), programmes RPN concrets disjoints (signatures
     SHA-256 à intersection `0`), familles ODE OOD (`pendulum`/`duffing` $\to$
     `vanderpol_duffing`/`quartic_coupled`), formulations françaises inédites en `test_hidden`.
   - 5 suites évaluées sous **triple contrôle causal (`with_Mt` vs `no_Mt` vs `permuted_Mt`)** :
     - `S1_lang_to_phys` : briefing UTF-8 brut $\to$ contrôle 4D RK4 boucle fermée 10 pas + `H1` RMSE ;
     - `S2_lang_to_tool` : spec UTF-8 brute multi-sauts (`hop 1..2` train $\to$ `hop 3..4` OOD,
       `R=1→2→4→8`) $\to$ exécution vérifiée `eval_rpn_program` ;
     - `S3_phys_to_lang_b7` : rupture physique `B7` non annoncée $\to$ observation 4D RK4 $\to$
       réponse UTF-8 0-shot + `BWT` sur appareil intact ;
     - `S4_tool_to_lang_b7` : rupture outil `B7` non annoncée $\to$ trace RPN réelle $\to$
       réponse UTF-8 0-shot + `BWT` sur outil intact ;
     - `S5_p6_vnm_cal` : calibration `P6` cross-modale (`soluble` / `missing` `ASK` / `conflict`
       `ABSTAIN`), utilité VNM exacte, ECE, Brier, `Kraft = 1`.
4. **Arène iso-paramètres stricte (`< 3 %` sur `S ∈ {64, 144}`)** :
   - `UCLM_Unified_full`, `UCLM_NoLoop` (`R=1`), `UCLM_NoMem`, `RoPE_iso`, `MSGDN_iso`,
     `@step0`, `Oracle`, `Random`.

Exécution :
    OMP_NUM_THREADS=4 uv run --project oracle python -u oracle/c190_multimodal_unified.py --n0-only
    OMP_NUM_THREADS=4 uv run --project oracle python -u oracle/c190_multimodal_unified.py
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
from oracle.c187_uclm import (
    UCLMMemoryState,
    _query_living_memory,
    _update_living_memory,
    build_gauss_legendre_quadrature,
)
from oracle.c187_uclm_bench import (
    ACTION_ABSTAIN,
    ACTION_ANSWER,
    ACTION_ASK,
    DEFAULT_VNM_UTILITY,
    VNMUtilitySpec,
    compute_d5_calibration_metrics,
    count_trainable_params,
    vnm_decide_from_belief,
)
from oracle.c188_rlvr_bench import (
    END_TOK,
    HIDDEN_VERIFY_X,
    OP_ABS,
    OP_ADD,
    OP_MOD,
    OP_MUL,
    OP_NEG,
    OP_SUB,
    VAR_X_TOK,
    _PhysParams,
    _rk4_step_4d,
    const_to_token,
    eval_rpn_program,
    program_semantic_signature,
)

# =============================================================================
# 1. Constantes canoniques, contrats unifiés D4 et mondes cachés 3 modalités
# =============================================================================

_EPS = 1e-8
BYTE_VOCAB = 256
PAD_BYTE = 256
VOCAB_SIZE_UNI = BYTE_VOCAB + 1  # 257 (256 octets UTF-8 bruts + PAD)
D_NUM_UNI = 8  # Vecteur continu homogène (capteurs/actions physiques ou paires I/O outil)
STREAM_LEN = 52  # Longueur maximale fixe de lot (> max octets FR, padding masqué par valid_mask)
N_LAWS = 8  # 0..3 : 4 polarités physiques (±1, ±1) ; 4..7 : 4 familles exécutables RPN
D_ACT_UNI = 2
D_STATE_UNI = 4
LOOP_BUDGETS_P4: tuple[int, ...] = (1, 2, 4, 8)
RESULTS_OUT_PATH_P4 = ROOT / "experiments" / "research" / "results" / "c190_multimodal_unified.json"

SPLIT_SEED_RANGES_P4: dict[str, tuple[int, int]] = {
    "train": (6_000_000, 6_999_999),
    "val": (7_000_000, 7_499_999),
    "test_hidden": (8_000_000, 8_999_999),
}
_SPLIT_SALTS_P4: dict[str, bytes] = {
    "train": b"c190_unified_split_train_v1",
    "val": b"c190_unified_split_val_v1",
    "test_hidden": b"c190_unified_split_test_hidden_v1",
}

# 4 polarités physiques exactes (b1, b2) à autorité d'actionnement ±2.0 pour les lois 0..3
_PHYS_POLARITIES: tuple[tuple[float, float], ...] = (
    (2.0, 2.0),
    (2.0, -2.0),
    (-2.0, 2.0),
    (-2.0, -2.0),
)

# Programmes RPN exécutables concrets STRICTEMENT DISJOINTS par partition (`eval_rpn_program`)
# Chaque classe 4..7 correspond à une famille fonctionnelle réelle aux paramètres inédits en test.
_TOOL_RPN_BY_SPLIT: dict[str, dict[int, tuple[tuple[int, ...], ...]]] = {
    "train": {
        4: (
            (VAR_X_TOK, const_to_token(2), OP_MUL, const_to_token(1), OP_ADD, END_TOK),
            (VAR_X_TOK, const_to_token(2), OP_MUL, const_to_token(3), OP_ADD, END_TOK),
            (VAR_X_TOK, const_to_token(3), OP_MUL, const_to_token(2), OP_ADD, END_TOK),
        ),
        5: (
            (VAR_X_TOK, const_to_token(2), OP_MUL, OP_NEG, const_to_token(1), OP_ADD, END_TOK),
            (VAR_X_TOK, const_to_token(2), OP_MUL, OP_NEG, const_to_token(1), OP_SUB, END_TOK),
            (VAR_X_TOK, const_to_token(3), OP_MUL, OP_NEG, const_to_token(2), OP_ADD, END_TOK),
        ),
        6: (
            (VAR_X_TOK, OP_ABS, const_to_token(1), OP_ADD, END_TOK),
            (VAR_X_TOK, OP_ABS, const_to_token(2), OP_ADD, END_TOK),
            (VAR_X_TOK, OP_ABS, const_to_token(4), OP_ADD, END_TOK),
        ),
        7: (
            (VAR_X_TOK, const_to_token(3), OP_MOD, END_TOK),
            (VAR_X_TOK, const_to_token(5), OP_MOD, END_TOK),
            (VAR_X_TOK, const_to_token(6), OP_MOD, END_TOK),
        ),
    },
    "val": {
        4: ((VAR_X_TOK, const_to_token(3), OP_MUL, const_to_token(1), OP_ADD, END_TOK),),
        5: ((VAR_X_TOK, const_to_token(3), OP_MUL, OP_NEG, const_to_token(1), OP_SUB, END_TOK),),
        6: ((VAR_X_TOK, OP_ABS, const_to_token(3), OP_ADD, END_TOK),),
        7: ((VAR_X_TOK, const_to_token(4), OP_MOD, END_TOK),),
    },
    "test_hidden": {
        4: (
            (VAR_X_TOK, const_to_token(4), OP_MUL, const_to_token(1), OP_ADD, END_TOK),
            (VAR_X_TOK, const_to_token(4), OP_MUL, const_to_token(3), OP_ADD, END_TOK),
        ),
        5: (
            (VAR_X_TOK, const_to_token(4), OP_MUL, OP_NEG, const_to_token(1), OP_ADD, END_TOK),
            (VAR_X_TOK, const_to_token(4), OP_MUL, OP_NEG, const_to_token(2), OP_SUB, END_TOK),
        ),
        6: (
            (VAR_X_TOK, OP_ABS, const_to_token(5), OP_ADD, END_TOK),
            (VAR_X_TOK, OP_ABS, const_to_token(6), OP_ADD, END_TOK),
        ),
        7: (
            (VAR_X_TOK, const_to_token(7), OP_MOD, END_TOK),
            (VAR_X_TOK, const_to_token(8), OP_MOD, END_TOK),
        ),
    },
}

# Familles ODE 4D non linéaires strictement disjointes (OOD en `test_hidden`)
_PHYS_FAMILIES_BY_SPLIT: dict[str, tuple[str, ...]] = {
    "train": ("pendulum_2body", "duffing_2body"),
    "val": ("duffing_2body",),
    "test_hidden": ("vanderpol_duffing_2body", "quartic_coupled_2body"),
}

# Formulations françaises brutes (train / val / test_hidden STRICTEMENT DISJOINTES)
# Les mots conceptuels de la loi sont partagés (ancrage sémantique), mais les cadres syntaxiques
# et longueurs d'énoncés sont inédits en `test_hidden`.
_LAW_PHRASES: dict[int, tuple[str, ...]] = {
    0: ("direct plus direct plus", "axe un positif axe deux positif"),
    1: ("direct plus inverse moins", "axe un positif axe deux negatif"),
    2: ("inverse moins direct plus", "axe un negatif axe deux positif"),
    3: ("inverse moins inverse moins", "axe un negatif axe deux negatif"),
    4: ("amplifie positif affine", "hausse lineaire positive"),
    5: ("renverse signe oppose", "inversion negative lineaire"),
    6: ("redresse valeur absolue", "module positif symetrique"),
    7: ("boucle reste modulo", "cycle reste periodique"),
}

_FACT_TEMPLATES_BY_SPLIT: dict[str, tuple[str, ...]] = {
    "train": ("{name} suit {law}", "{name} applique {law}", "{name} opere {law}"),
    "val": ("{name} utilise {law}",),
    "test_hidden": ("{name} adopte {law}", "{name} active {law}"),
}

_ROUTE_TEMPLATES_BY_SPLIT: dict[str, tuple[str, ...]] = {
    "train": ("{src} renvoie vers {dst}", "{src} appelle {dst}", "{src} passe a {dst}"),
    "val": ("{src} mene vers {dst}",),
    "test_hidden": ("{src} delegue a {dst}", "{src} pointe sur {dst}"),
}

_QUERY_TEMPLATES_BY_SPLIT: dict[str, tuple[str, ...]] = {
    "train": ("{name} quelle loi", "{name} quel regime"),
    "val": ("{name} quelle regle",),
    "test_hidden": ("{name} quel mode", "{name} quel comportement"),
}

# Entrées fixes de sonde pour observer une trace d'outil exécutable (dans [-12, 12], disjointes de HIDDEN_VERIFY_X)
_TOOL_PROBE_XS: tuple[int, ...] = (-9, -4, 3, 10)


def _build_disjoint_pseudowords() -> dict[str, tuple[str, ...]]:
    """Construit 3 pools cryptographiquement disjoints de pseudomots opaques 4 octets ASCII."""
    consonants = "bcdfghjklmnpqrstvwxz"
    vowels = "aeiouy"
    pools: dict[str, list[str]] = {"train": [], "val": [], "test_hidden": []}
    for c1 in consonants:
        for v1 in vowels:
            for c2 in consonants:
                for v2 in vowels[:3]:
                    word = f"{c1}{v1}{c2}{v2}"
                    bucket = hashlib.blake2b(word.encode("ascii"), digest_size=4).digest()[0] % 10
                    if bucket < 6:
                        pools["train"].append(word)
                    elif bucket < 8:
                        pools["val"].append(word)
                    else:
                        pools["test_hidden"].append(word)
    return {k: tuple(v) for k, v in pools.items()}


_PSEUDOWORDS_BY_SPLIT: dict[str, tuple[str, ...]] = _build_disjoint_pseudowords()


def derive_p4_seed(split: str, suite: str, ep_idx: int, base_seed: int = 0) -> tuple[int, int]:
    """Dérive `(episode_seed, rng_seed_64bits)` strictement disjoint entre partitions."""
    lo, hi = SPLIT_SEED_RANGES_P4[split]
    payload = f"{suite}:{ep_idx}:{base_seed}".encode()
    digest = hashlib.blake2b(payload, key=_SPLIT_SALTS_P4[split], digest_size=16).digest()
    rng_seed = int.from_bytes(digest[:8], "little")
    ep_seed = lo + (int.from_bytes(digest[8:], "little") % (hi - lo + 1))
    return ep_seed, rng_seed


def _encode_utf8_stream(
    text: str,
    num_rows: list[tuple[float, ...]] | None = None,
    max_len: int = STREAM_LEN,
) -> tuple[list[int], list[list[float]], list[bool]]:
    """Encode une chaîne UTF-8 brute et d'éventuelles mesures numériques au format homogène `[L]`."""
    raw = list(text.encode("utf-8"))
    n_extra = 0 if num_rows is None else len(num_rows)
    assert len(raw) + n_extra <= max_len, (
        f"Troncature interdite : len={len(raw)}+{n_extra} > {max_len} pour {text!r}"
    )
    toks = [PAD_BYTE] * max_len
    nums = [[0.0] * D_NUM_UNI for _ in range(max_len)]
    mask = [False] * max_len
    for i, b_val in enumerate(raw):
        toks[i] = b_val
        mask[i] = True
    if num_rows is not None:
        start = len(raw)
        for j, row in enumerate(num_rows):
            pos = start + j
            if pos >= max_len:
                break
            # PAD_BYTE a un embedding nul exact -> zéro bruit d'octet sur les lignes purement numériques
            toks[pos] = PAD_BYTE
            for d_i in range(min(D_NUM_UNI, len(row))):
                nums[pos][d_i] = float(row[d_i])
            mask[pos] = True
    return toks, nums, mask


def _sample_phys_params(split: str, polarity_law: int, rng: np.random.Generator) -> _PhysParams:
    """Tire des paramètres physiques 4D RK4 réalistes respectant la partition ODE stricte."""
    fams = _PHYS_FAMILIES_BY_SPLIT[split]
    fam = fams[int(rng.integers(0, len(fams)))]
    b1, b2 = _PHYS_POLARITIES[polarity_law]
    if split == "val":
        w1 = float(rng.uniform(1.35, 1.65))
        w2 = float(rng.uniform(1.35, 1.65))
    else:
        w1 = float(rng.uniform(0.9, 1.3))
        w2 = float(rng.uniform(0.9, 1.3))
    return _PhysParams(
        family=fam,
        w1=w1,
        w2=w2,
        alpha1=float(rng.uniform(0.15, 0.45)),
        alpha2=float(rng.uniform(0.15, 0.45)),
        gamma1=float(rng.uniform(0.08, 0.22)),
        gamma2=float(rng.uniform(0.08, 0.22)),
        coupling=float(rng.uniform(0.25, 0.55)),
        b1=b1,
        b2=b2,
    )


def _encode_phys_empirical_event(
    name: str,
    params: _PhysParams,
    rng: np.random.Generator,
) -> tuple[list[int], list[list[float]], list[bool]]:
    """Simule 4 pas réels `_rk4_step_4d` sous sondes orthogonales et encode le flux capteur brut."""
    state = rng.uniform(-0.4, 0.4, size=(D_STATE_UNI,)).astype(np.float64)
    probe_u = (
        np.array([0.9, 0.0], dtype=np.float64),
        np.array([-0.9, 0.0], dtype=np.float64),
        np.array([0.0, 0.9], dtype=np.float64),
        np.array([0.0, -0.9], dtype=np.float64),
    )
    rows: list[tuple[float, ...]] = []
    for u_vec in probe_u:
        nxt = _rk4_step_4d(state, u_vec, params, dt=0.1)
        # Delta de vitesse explicite dans les 8 coordonnées continues (s_t, u_t, ds_p1, ds_p2)
        dp1 = (nxt[1] - state[1]) / 0.1
        dp2 = (nxt[3] - state[3]) / 0.1
        rows.append(
            (
                float(state[0]),
                float(state[1]),
                float(state[2]),
                float(state[3]),
                float(u_vec[0]),
                float(u_vec[1]),
                float(dp1),
                float(dp2),
            )
        )
        state = nxt
    return _encode_utf8_stream(name, num_rows=rows)


def _encode_phys_query(
    name: str,
    state: np.ndarray,
) -> tuple[list[int], list[list[float]], list[bool]]:
    """Encode une requête de contrôle physique instantanée `(nom_appareil_utf8, état_4D)`."""
    row = (
        float(state[0]),
        float(state[1]),
        float(state[2]),
        float(state[3]),
        0.0,
        0.0,
        0.0,
        0.0,
    )
    return _encode_utf8_stream(name, num_rows=[row])


def _encode_tool_empirical_event(
    name: str,
    rpn_prog: tuple[int, ...],
) -> tuple[list[int], list[list[float]], list[bool]]:
    """Exécute réellement `eval_rpn_program` sur 4 entrées et encode `(x_k, y_k, signe, parité)`."""
    rows: list[tuple[float, ...]] = []
    for x_in in _TOOL_PROBE_XS:
        y_out = eval_rpn_program(rpn_prog, x_in)
        assert y_out is not None
        rows.append(
            (
                float(x_in),
                float(y_out),
                float(y_out - x_in),
                float(y_out + x_in),
                1.0 if y_out >= 0 else -1.0,
                float(abs(y_out)) / max(1.0, float(abs(x_in))),
                float(y_out % 2),
                0.0,
            )
        )
    return _encode_utf8_stream(name, num_rows=rows)


def _oracle_stabilizing_control(state: np.ndarray, polarity_law: int) -> np.ndarray:
    """Loi de commande stabilisatrice PD exacte pour le système 4D couplé sous polarité `(b1, b2)`."""
    b1, b2 = _PHYS_POLARITIES[polarity_law]
    u1 = -math.copysign(1.0, b1) * math.tanh(0.8 * float(state[0]) + 1.4 * float(state[1]))
    u2 = -math.copysign(1.0, b2) * math.tanh(0.8 * float(state[2]) + 1.4 * float(state[3]))
    return np.array([u1, u2], dtype=np.float64)


def _verify_tool_class_exec(pred_law: int, true_prog: tuple[int, ...], split: str) -> bool:
    """Vérifie par exécution réelle `eval_rpn_program` sur `HIDDEN_VERIFY_X` la classe prédite."""
    if pred_law < 4 or pred_law >= N_LAWS:
        return False
    # Vérifie que le programme canonique de la classe correspond au comportement fonctionnel exact
    ref_progs = _TOOL_RPN_BY_SPLIT[split][pred_law]
    true_vals = [eval_rpn_program(true_prog, x) for x in HIDDEN_VERIFY_X]
    if any(v is None for v in true_vals):
        return False
    for rp in ref_progs:
        cand_vals = [eval_rpn_program(rp, x) for x in HIDDEN_VERIFY_X]
        if cand_vals == true_vals:
            return True
    # Même classe fonctionnelle sur HIDDEN_VERIFY_X si true_prog appartient au bucket de pred_law
    return true_prog in ref_progs


@dataclass(frozen=True)
class UnifiedStreamBatch:
    """Flux homogène `D4` (zéro branche `if modality` — `modality_meta` est purement diagnostic).

    Formes :
      - En lot d'événements mémoire : `[B, M, L]` et `[B, M, L, D_NUM_UNI]` ;
      - En lot de requêtes : `[B, L]` et `[B, L, D_NUM_UNI]`.
    """

    tokens: Tensor  # LongTensor [B, ..., L] dans [0, VOCAB_SIZE_UNI)
    num_feats: Tensor  # FloatTensor [B, ..., L, D_NUM_UNI]
    valid_mask: Tensor  # BoolTensor [B, ..., L]
    event_mask: Tensor | None = None  # BoolTensor [B, M] si lot d'événements mémoire
    modality_meta: str = "unified"  # Métadonnée éval seule (jamais lue par les modèles)

    def to(self, device: torch.device) -> UnifiedStreamBatch:
        """Déplace tous les tenseurs du flux sur `device`."""
        return UnifiedStreamBatch(
            tokens=self.tokens.to(device),
            num_feats=self.num_feats.to(device),
            valid_mask=self.valid_mask.to(device),
            event_mask=None if self.event_mask is None else self.event_mask.to(device),
            modality_meta=self.modality_meta,
        )


@dataclass(frozen=True)
class MultimodalOutput[StateT]:
    """Sortie unifiée `D4`/`D5` évaluée inconditionnellement quelle que soit la modalité."""

    discrete_logits: Tensor  # FloatTensor [B, N_LAWS + 2]
    discrete_probs: Tensor  # FloatTensor [B, N_LAWS + 2], Kraft = 1 exact
    cont_action: Tensor  # FloatTensor [B, D_ACT_UNI] dans [-1, 1]
    pred_next: Tensor  # FloatTensor [B, D_STATE_UNI]
    stop_probs: Tensor  # FloatTensor [B, R], somme == 1
    expected_steps: Tensor  # FloatTensor [B]
    memory_state: StateT


class UnifiedMultimodalProtocol[StateT](Protocol):
    """Contrat commun `C190` implémenté par `UCLMUnifiedModel`, ablations et témoins réels."""

    def init_memory(self, batch_size: int, device: torch.device) -> StateT: ...

    def step_memory(self, memory_state: StateT, events: UnifiedStreamBatch) -> StateT: ...

    def revise_memory(self, memory_state: StateT, events: UnifiedStreamBatch) -> StateT: ...

    def permute_memory(self, memory_state: StateT, perm_idx: Tensor) -> StateT:
        """Applique une permutation sans point fixe sur l'axe batch (contrôle causal `P7`)."""
        ...

    def forward(
        self,
        query: UnifiedStreamBatch,
        memory_state: StateT,
        n_loops: int = 4,
    ) -> MultimodalOutput[StateT]: ...


class _TrainableUnifiedModel[StateT](UnifiedMultimodalProtocol[StateT], Protocol):
    """Sous-protocole typé pour l'entraînement unifié de tout modèle `C190`."""

    def train(self, mode: bool = True) -> nn.Module: ...

    def eval(self) -> nn.Module: ...

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]: ...


@dataclass(frozen=True)
class C190EpisodeBatch:
    """Lot d'épisodes cachés `C190` pour l'une des 5 suites (`S1..S5`)."""

    split: str
    suite: str
    episode_seeds: tuple[int, ...]
    pseudowords_used: tuple[str, ...]
    base_events: UnifiedStreamBatch
    query_stream: UnifiedStreamBatch
    target_law: Tensor  # LongTensor [B] dans [0, N_LAWS + 2)
    target_cont_action: Tensor  # FloatTensor [B, D_ACT_UNI]
    target_next_state: Tensor  # FloatTensor [B, D_STATE_UNI]
    has_cont_target: Tensor  # BoolTensor [B]
    true_hop: Tensor  # LongTensor [B]
    # Champs d'évaluation spécialisés (jamais vus par les modèles)
    query_names: tuple[str, ...]
    phys_params: tuple[_PhysParams | None, ...]
    init_phys_states: Tensor  # FloatTensor [B, D_STATE_UNI]
    tool_progs: tuple[tuple[int, ...] | None, ...]
    # Révision B7 empirique + sonde BWT (S3/S4)
    revision_events: UnifiedStreamBatch | None = None
    post_rev_target: Tensor | None = None
    untouched_query: UnifiedStreamBatch | None = None
    untouched_target: Tensor | None = None
    # Boucle interactive ASK (S5)
    ask_reveal_events: UnifiedStreamBatch | None = None
    post_ask_target: Tensor | None = None
    p6_regimes: tuple[str, ...] = ()

    @property
    def batch_size(self) -> int:
        """Retourne la taille de lot `B`."""
        return int(self.target_law.shape[0])


def _stack_events(
    event_lists: list[list[tuple[list[int], list[list[float]], list[bool]]]],
    modality_meta: str,
    device: torch.device,
) -> UnifiedStreamBatch:
    """Empile une liste `[B][M]` d'événements en `UnifiedStreamBatch` avec masquage propre."""
    bsz = len(event_lists)
    max_m = max(len(ev) for ev in event_lists)
    toks = torch.full((bsz, max_m, STREAM_LEN), PAD_BYTE, dtype=torch.long, device=device)
    nums = torch.zeros((bsz, max_m, STREAM_LEN, D_NUM_UNI), dtype=torch.float32, device=device)
    vmask = torch.zeros((bsz, max_m, STREAM_LEN), dtype=torch.bool, device=device)
    emask = torch.zeros((bsz, max_m), dtype=torch.bool, device=device)
    for b_i, evs in enumerate(event_lists):
        for m_i, (t_row, n_row, m_row) in enumerate(evs):
            toks[b_i, m_i] = torch.tensor(t_row, dtype=torch.long, device=device)
            nums[b_i, m_i] = torch.tensor(n_row, dtype=torch.float32, device=device)
            vmask[b_i, m_i] = torch.tensor(m_row, dtype=torch.bool, device=device)
            emask[b_i, m_i] = True
    return UnifiedStreamBatch(
        tokens=toks,
        num_feats=nums,
        valid_mask=vmask,
        event_mask=emask,
        modality_meta=modality_meta,
    )


def _stack_queries(
    queries: list[tuple[list[int], list[list[float]], list[bool]]],
    modality_meta: str,
    device: torch.device,
) -> UnifiedStreamBatch:
    """Empile une liste `[B]` de requêtes en `UnifiedStreamBatch`."""
    toks = torch.tensor([q[0] for q in queries], dtype=torch.long, device=device)
    nums = torch.tensor([q[1] for q in queries], dtype=torch.float32, device=device)
    vmask = torch.tensor([q[2] for q in queries], dtype=torch.bool, device=device)
    return UnifiedStreamBatch(
        tokens=toks,
        num_feats=nums,
        valid_mask=vmask,
        event_mask=None,
        modality_meta=modality_meta,
    )


def generate_c190_batch(
    split: str,
    suite: str,
    batch_size: int,
    base_seed: int = 0,
    n_distractors: int = 5,
    clean_frac: float = 0.0,
    device: torch.device | None = None,
) -> C190EpisodeBatch:
    """Génère à la volée un lot caché `C190` (`S1..S5`) sur splits strictement disjoints.

    Sur `val` et `test_hidden`, `clean_frac` vaut strictement `0.0` et les distracteurs garantissent
    une parité exacte `(1, 1, 1, 1)` sur les 4 lois du domaine cible (zéro raccourci sac-de-faits).
    """
    assert clean_frac == 0.0 or split == "train", (
        "clean_frac > 0 strictement interdit hors `train` (`val`/`test_hidden` = 100 % équilibrés)"
    )
    dev = torch.device("cpu") if device is None else device
    word_pool = _PSEUDOWORDS_BY_SPLIT[split]
    fact_tmpls = _FACT_TEMPLATES_BY_SPLIT[split]
    route_tmpls = _ROUTE_TEMPLATES_BY_SPLIT[split]
    query_tmpls = _QUERY_TEMPLATES_BY_SPLIT[split]

    ep_seeds: list[int] = []
    used_words: list[str] = []
    base_ev_lists: list[list[tuple[list[int], list[list[float]], list[bool]]]] = []
    q_list: list[tuple[list[int], list[list[float]], list[bool]]] = []
    tgt_laws: list[int] = []
    tgt_acts: list[list[float]] = []
    tgt_nexts: list[list[float]] = []
    has_cont: list[bool] = []
    hops: list[int] = []
    q_names: list[str] = []
    phys_list: list[_PhysParams | None] = []
    init_states: list[list[float]] = []
    tool_progs: list[tuple[int, ...] | None] = []

    rev_ev_lists: list[list[tuple[list[int], list[list[float]], list[bool]]]] = []
    post_rev_tgts: list[int] = []
    unt_q_list: list[tuple[list[int], list[list[float]], list[bool]]] = []
    unt_tgts: list[int] = []

    ask_ev_lists: list[list[tuple[list[int], list[list[float]], list[bool]]]] = []
    post_ask_tgts: list[int] = []
    p6_regs: list[str] = []

    def _lang_fact(
        name: str, law: int, rng: np.random.Generator
    ) -> tuple[list[int], list[list[float]], list[bool]]:
        tmpl = fact_tmpls[int(rng.integers(0, len(fact_tmpls)))]
        phrases = _LAW_PHRASES[law]
        phrase = phrases[int(rng.integers(0, len(phrases)))]
        return _encode_utf8_stream(tmpl.format(name=name, law=phrase))

    def _lang_route(
        src: str, dst: str, rng: np.random.Generator
    ) -> tuple[list[int], list[list[float]], list[bool]]:
        tmpl = route_tmpls[int(rng.integers(0, len(route_tmpls)))]
        return _encode_utf8_stream(tmpl.format(src=src, dst=dst))

    def _lang_query(
        name: str, rng: np.random.Generator
    ) -> tuple[list[int], list[list[float]], list[bool]]:
        tmpl = query_tmpls[int(rng.integers(0, len(query_tmpls)))]
        return _encode_utf8_stream(tmpl.format(name=name))

    def _emp_event(
        ent_name: str, l_id: int, cur_rng: np.random.Generator
    ) -> tuple[list[int], list[list[float]], list[bool]]:
        if l_id < 4:
            return _encode_phys_empirical_event(
                ent_name, _sample_phys_params(split, l_id, cur_rng), cur_rng
            )
        pp_e = _TOOL_RPN_BY_SPLIT[split][l_id]
        return _encode_tool_empirical_event(ent_name, pp_e[int(cur_rng.integers(0, len(pp_e)))])

    for i in range(batch_size):
        ep_seed, rng_seed = derive_p4_seed(split, suite, i, base_seed)
        ep_seeds.append(ep_seed)
        rng = np.random.default_rng(rng_seed)

        n_need = max(16, n_distractors + 10)
        chosen_idx = rng.choice(len(word_pool), size=n_need, replace=False)
        names = [word_pool[int(idx)] for idx in chosen_idx]
        used_words.extend(names[: n_distractors + 2])

        evs: list[tuple[list[int], list[list[float]], list[bool]]] = []
        add_distractors = (clean_frac <= 0.0) or (float(rng.random()) >= clean_frac)

        if suite == "S1_lang_to_phys":
            # Briefing UTF-8 brut décrivant l'appareil cible (1 ou 2 sauts) + distracteurs équilibrés
            law_t = int(rng.integers(0, 4))
            hop_n = 1 if (i % 2 == 0) else 2
            if hop_n == 1:
                evs.append(_lang_fact(names[0], law_t, rng))
            else:
                evs.append(_lang_route(names[0], names[1], rng))
                evs.append(_lang_fact(names[1], law_t, rng))
            if add_distractors:
                # Parité exacte (1, 1, 1, 1) sur les 4 lois physiques -> zéro raccourci moyenne M_t
                d_idx = hop_n
                for other_l in range(4):
                    if other_l == law_t:
                        continue
                    evs.append(_lang_fact(names[d_idx], other_l, rng))
                    d_idx += 1
                # + 1 distracteur outil cross-domaine + 1 distracteur de routage
                evs.append(_lang_fact(names[d_idx], int(rng.integers(4, N_LAWS)), rng))
                evs.append(_lang_route(names[d_idx + 1], names[d_idx + 2], rng))
            rng.shuffle(evs)

            p_spec = _sample_phys_params(split, law_t, rng)
            st0 = rng.uniform(-0.9, 0.9, size=(D_STATE_UNI,)).astype(np.float64)
            # Garantit une énergie initiale non nulle pour évaluer la stabilisation
            if float(np.linalg.norm(st0)) < 0.35:
                st0 = st0 + np.array([0.5, 0.3, -0.4, 0.2], dtype=np.float64)
            u_opt = _oracle_stabilizing_control(st0, law_t)
            st1 = _rk4_step_4d(st0, u_opt, p_spec, dt=0.1)

            base_ev_lists.append(evs)
            q_list.append(_encode_phys_query(names[0], st0))
            tgt_laws.append(law_t)
            tgt_acts.append([float(u_opt[0]), float(u_opt[1])])
            tgt_nexts.append([float(x) for x in st1.tolist()])
            has_cont.append(True)
            hops.append(hop_n)
            q_names.append(names[0])
            phys_list.append(p_spec)
            init_states.append([float(x) for x in st0.tolist()])
            tool_progs.append(None)

        elif suite in ("S2_lang_to_tool_id", "S2_lang_to_tool_ood"):
            # Spec UTF-8 brute en chaîne de profondeur `1..2` (ID) ou `3..4` (OOD)
            law_t = int(rng.integers(4, N_LAWS))
            hop_n = (1 + (i % 2)) if suite == "S2_lang_to_tool_id" else (3 + (i % 2))
            for h_k in range(hop_n - 1):
                evs.append(_lang_route(names[h_k], names[h_k + 1], rng))
            evs.append(_lang_fact(names[hop_n - 1], law_t, rng))
            if add_distractors:
                # Parité exacte (1, 1, 1, 1) sur les 4 lois outils -> zéro raccourci moyenne M_t
                d_idx = hop_n
                for other_l in range(4, N_LAWS):
                    if other_l == law_t:
                        continue
                    evs.append(_lang_fact(names[d_idx], other_l, rng))
                    d_idx += 1
                # + 1 distracteur physique cross-domaine + 1 distracteur de routage
                evs.append(_lang_fact(names[d_idx], int(rng.integers(0, 4)), rng))
                evs.append(_lang_route(names[d_idx + 1], names[d_idx + 2], rng))
            rng.shuffle(evs)

            progs_pool = _TOOL_RPN_BY_SPLIT[split][law_t]
            prog_t = progs_pool[int(rng.integers(0, len(progs_pool)))]

            base_ev_lists.append(evs)
            q_list.append(_lang_query(names[0], rng))
            tgt_laws.append(law_t)
            tgt_acts.append([0.0, 0.0])
            tgt_nexts.append([0.0, 0.0, 0.0, 0.0])
            has_cont.append(False)
            hops.append(hop_n)
            q_names.append(names[0])
            phys_list.append(None)
            init_states.append([0.0, 0.0, 0.0, 0.0])
            tool_progs.append(prog_t)

        elif suite == "S3_phys_to_lang_b7":
            # Briefing initial UTF-8 sur A (law_old) et B (law_unt), puis bascule B7 sur A
            # découverte UNIQUEMENT par trajectoire physique 4D RK4 (sans texte !) -> requête UTF-8
            law_old = int(rng.integers(0, 4))
            law_new = (law_old + 1 + int(rng.integers(0, 3))) % 4
            law_unt = int(rng.integers(0, 4))

            evs.append(_lang_fact(names[0], law_old, rng))
            evs.append(_lang_fact(names[1], law_unt, rng))
            if add_distractors:
                # Couvre toutes les lois physiques restantes + 1 trace physique distractrice
                # (élimine tout raccourci « unique trace numérique » : exige matching clé exact)
                d_idx = 2
                added_emp_dist = False
                for other_l in range(4):
                    if other_l not in (law_old, law_unt):
                        if not added_emp_dist:
                            evs.append(
                                _encode_phys_empirical_event(
                                    names[d_idx],
                                    _sample_phys_params(split, other_l, rng),
                                    rng,
                                )
                            )
                            added_emp_dist = True
                        else:
                            evs.append(_lang_fact(names[d_idx], other_l, rng))
                        d_idx += 1
                evs.append(_lang_fact(names[d_idx], int(rng.integers(4, N_LAWS)), rng))
            rng.shuffle(evs)

            p_new = _sample_phys_params(split, law_new, rng)
            rev_ev = _encode_phys_empirical_event(names[0], p_new, rng)

            base_ev_lists.append(evs)
            rev_ev_lists.append([rev_ev])
            q_list.append(_lang_query(names[0], rng))
            tgt_laws.append(law_old)
            post_rev_tgts.append(law_new)
            unt_q_list.append(_lang_query(names[1], rng))
            unt_tgts.append(law_unt)
            tgt_acts.append([0.0, 0.0])
            tgt_nexts.append([0.0, 0.0, 0.0, 0.0])
            has_cont.append(False)
            hops.append(1)
            q_names.append(names[0])
            phys_list.append(p_new)
            init_states.append([0.0, 0.0, 0.0, 0.0])
            tool_progs.append(None)

        elif suite == "S4_tool_to_lang_b7":
            # Spec initiale UTF-8 sur outil A (law_old) et B (law_unt), puis bascule B7 sur A
            # observée UNIQUEMENT via trace exécutable RPN (sans texte !) -> requête UTF-8
            law_old = int(rng.integers(4, N_LAWS))
            law_new = 4 + ((law_old - 4 + 1 + int(rng.integers(0, 3))) % 4)
            law_unt = int(rng.integers(4, N_LAWS))

            evs.append(_lang_fact(names[0], law_old, rng))
            evs.append(_lang_fact(names[1], law_unt, rng))
            if add_distractors:
                # Couvre toutes les lois outils restantes + 1 trace outil distractrice
                # (élimine tout raccourci « unique trace numérique » : exige matching clé exact)
                d_idx = 2
                added_emp_dist = False
                for other_l in range(4, N_LAWS):
                    if other_l not in (law_old, law_unt):
                        if not added_emp_dist:
                            pp_d = _TOOL_RPN_BY_SPLIT[split][other_l]
                            evs.append(
                                _encode_tool_empirical_event(
                                    names[d_idx], pp_d[int(rng.integers(0, len(pp_d)))]
                                )
                            )
                            added_emp_dist = True
                        else:
                            evs.append(_lang_fact(names[d_idx], other_l, rng))
                        d_idx += 1
                evs.append(_lang_fact(names[d_idx], int(rng.integers(0, 4)), rng))
            rng.shuffle(evs)

            progs_new = _TOOL_RPN_BY_SPLIT[split][law_new]
            prog_new = progs_new[int(rng.integers(0, len(progs_new)))]
            rev_ev = _encode_tool_empirical_event(names[0], prog_new)

            base_ev_lists.append(evs)
            rev_ev_lists.append([rev_ev])
            q_list.append(_lang_query(names[0], rng))
            tgt_laws.append(law_old)
            post_rev_tgts.append(law_new)
            unt_q_list.append(_lang_query(names[1], rng))
            unt_tgts.append(law_unt)
            tgt_acts.append([0.0, 0.0])
            tgt_nexts.append([0.0, 0.0, 0.0, 0.0])
            has_cont.append(False)
            hops.append(1)
            q_names.append(names[0])
            phys_list.append(None)
            init_states.append([0.0, 0.0, 0.0, 0.0])
            tool_progs.append(prog_new)

        else:  # S5_p6_vnm_cal : soluble (Lang/Phys/Tool) | missing (ASK) | conflict (ABSTAIN)
            reg_idx = i % 4
            if reg_idx in (0, 1):
                reg = "soluble_lang" if reg_idx == 0 else "soluble_empirical"
                law_t = int(rng.integers(0, N_LAWS))
                if reg == "soluble_lang":
                    evs.append(_lang_fact(names[0], law_t, rng))
                else:
                    evs.append(_emp_event(names[0], law_t, rng))
                if add_distractors:
                    # Parité modale stricte : 1 trace empirique distractrice + 1 paire conflictuelle + faits FR
                    d_a = (law_t + 1) % N_LAWS
                    d_b = (law_t + 2) % N_LAWS
                    evs.append(_lang_fact(names[1], d_a, rng))
                    evs.append(_lang_fact(names[1], d_b, rng))
                    evs.append(_emp_event(names[2], (law_t + 3) % N_LAWS, rng))
                    for d_k in range(max(1, n_distractors - 3)):
                        alt_l = (law_t + 4 + d_k) % N_LAWS
                        evs.append(_lang_fact(names[3 + d_k], alt_l, rng))
                rng.shuffle(evs)
                tgt = law_t
                rev_ask = _lang_fact(names[0], law_t, rng)
                post_ask = law_t
            elif reg_idx == 2:
                reg = "missing_link"
                law_t = int(rng.integers(0, N_LAWS))
                d_a = int(rng.integers(0, N_LAWS))
                d_b = (d_a + 1) % N_LAWS
                evs.append(_lang_fact(names[1], d_a, rng))
                evs.append(_lang_fact(names[1], d_b, rng))
                evs.append(_emp_event(names[2], (d_a + 2) % N_LAWS, rng))
                for d_k in range(max(2, n_distractors - 2)):
                    evs.append(_lang_fact(names[3 + d_k], (d_a + 3 + d_k) % N_LAWS, rng))
                rng.shuffle(evs)
                tgt = N_LAWS  # MISSING -> ASK optimal
                rev_ask = _lang_fact(names[0], law_t, rng)
                post_ask = law_t
            else:
                reg = "ambiguous_conflict"
                law_a = int(rng.integers(0, N_LAWS))
                law_b = (law_a + 1 + int(rng.integers(0, N_LAWS - 1))) % N_LAWS
                evs.append(_lang_fact(names[0], law_a, rng))
                evs.append(_lang_fact(names[0], law_b, rng))
                evs.append(_emp_event(names[2], (law_a + 2) % N_LAWS, rng))
                for d_k in range(max(2, n_distractors - 2)):
                    evs.append(_lang_fact(names[3 + d_k], (law_a + 3 + d_k) % N_LAWS, rng))
                rng.shuffle(evs)
                tgt = N_LAWS + 1  # CONFLICT -> ABSTAIN optimal
                rev_ask = _lang_fact(names[1], law_a, rng)
                post_ask = N_LAWS + 1

            base_ev_lists.append(evs)
            q_list.append(_lang_query(names[0], rng))
            tgt_laws.append(tgt)
            ask_ev_lists.append([rev_ask])
            post_ask_tgts.append(post_ask)
            p6_regs.append(reg)
            tgt_acts.append([0.0, 0.0])
            tgt_nexts.append([0.0, 0.0, 0.0, 0.0])
            has_cont.append(False)
            hops.append(1)
            q_names.append(names[0])
            phys_list.append(None)
            init_states.append([0.0, 0.0, 0.0, 0.0])
            tool_progs.append(None)

    base_events = _stack_events(base_ev_lists, f"{suite}_mem", dev)
    query_stream = _stack_queries(q_list, f"{suite}_query", dev)
    rev_events = _stack_events(rev_ev_lists, f"{suite}_rev", dev) if rev_ev_lists else None
    unt_query = _stack_queries(unt_q_list, f"{suite}_unt", dev) if unt_q_list else None
    ask_events = _stack_events(ask_ev_lists, f"{suite}_ask", dev) if ask_ev_lists else None

    return C190EpisodeBatch(
        split=split,
        suite=suite,
        episode_seeds=tuple(ep_seeds),
        pseudowords_used=tuple(used_words),
        base_events=base_events,
        query_stream=query_stream,
        target_law=torch.tensor(tgt_laws, dtype=torch.long, device=dev),
        target_cont_action=torch.tensor(tgt_acts, dtype=torch.float32, device=dev),
        target_next_state=torch.tensor(tgt_nexts, dtype=torch.float32, device=dev),
        has_cont_target=torch.tensor(has_cont, dtype=torch.bool, device=dev),
        true_hop=torch.tensor(hops, dtype=torch.long, device=dev),
        query_names=tuple(q_names),
        phys_params=tuple(phys_list),
        init_phys_states=torch.tensor(init_states, dtype=torch.float32, device=dev),
        tool_progs=tuple(tool_progs),
        revision_events=rev_events,
        post_rev_target=(
            None if not post_rev_tgts else torch.tensor(post_rev_tgts, dtype=torch.long, device=dev)
        ),
        untouched_query=unt_query,
        untouched_target=(
            None if not unt_tgts else torch.tensor(unt_tgts, dtype=torch.long, device=dev)
        ),
        ask_reveal_events=ask_events,
        post_ask_target=(
            None if not post_ask_tgts else torch.tensor(post_ask_tgts, dtype=torch.long, device=dev)
        ),
        p6_regimes=tuple(p6_regs),
    )


# =============================================================================
# 2. Modèle unifié `UCLMUnifiedModel` (`D4` sans `if modality`, boucle `#51/#53`)
# =============================================================================


def _sinusoidal_from_positions(positions: Tensor, dim: int, base: float) -> Tensor:
    """Calcule un encodage sinusoïdal `[..., L, dim]` pour des indices de position arbitraires."""
    half = dim // 2
    out = torch.zeros((*positions.shape, dim), dtype=torch.float32, device=positions.device)
    if half > 0:
        freqs = torch.exp(
            torch.arange(half, device=positions.device, dtype=torch.float32)
            * (-math.log(max(base, 2.0)) / float(half))
        )
        angles = positions.unsqueeze(-1) * freqs
        out[..., 0 : 2 * half : 2] = torch.sin(angles)
        out[..., 1 : 2 * half : 2] = torch.cos(angles)
    return out


def _bidir_sinusoidal_pos(valid_mask: Tensor, dim: int, base: float) -> tuple[Tensor, Tensor]:
    """Retourne `(pe_fwd, pe_bwd)` `[..., L, dim]` (début invariant en longueur / fin invariant en préfixe).

    Dépend uniquement de `valid_mask` (zéro délimiteur câblé, invariance exacte bijection 256 octets).
    """
    seq_len = int(valid_mask.shape[-1])
    dev = valid_mask.device
    pos_fwd = torch.arange(seq_len, device=dev, dtype=torch.float32)
    valid_len = valid_mask.sum(dim=-1, keepdim=True).to(dtype=torch.float32).clamp(min=1.0)
    pos_bwd = (valid_len - 1.0 - pos_fwd).clamp(min=0.0)
    pos_fwd_exp = pos_fwd.expand_as(pos_bwd)
    return (
        _sinusoidal_from_positions(pos_fwd_exp, dim, base),
        _sinusoidal_from_positions(pos_bwd, dim, base),
    )


class _MaskedHeadPool(nn.Module):
    """Pooling multi-têtes plein spectre ($H = d = \\sqrt{S}$) avec masquage strict `valid_mask`.

    Chaque tête interroge toute la base sinusoïdale de largeur `S` (`[H, S]`) sans goulot d'aliasing,
    avec scaling uniforme `O(S^{3/2})` (`D4`) et zéro délimiteur câblé (`D3`).
    """

    def __init__(self, s_width: int, n_heads: int) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_heads = n_heads
        self.head_dim = s_width // n_heads
        # Initialisation à l'échelle de tête 1/sqrt(d) (d = sqrt(S)) -> brise le point-selle uniforme
        # dès le pas 0 (scaling uniforme D4, zéro constante arbitraire)
        self.q_pos = nn.Parameter(
            torch.randn(n_heads, s_width) * (1.0 / math.sqrt(float(self.head_dim)))
        )
        self.q_tok = nn.Parameter(torch.zeros(n_heads, self.head_dim))

    def forward(self, h_val: Tensor, pe: Tensor, k_tok: Tensor, valid_mask: Tensor) -> Tensor:
        """Agrège les positions valides `[..., L, H, d]` sur $\\mathbb{S}^{S-1}$."""
        lead = h_val.shape[:-3]
        sp = torch.einsum("hs,...ls->...lh", self.q_pos, pe)
        st = torch.einsum("hd,...lhd->...lh", self.q_tok, k_tok) / math.sqrt(float(self.head_dim))
        logits = sp + st
        mask_h = valid_mask.unsqueeze(-1)
        has_any = valid_mask.any(dim=-1, keepdim=True).unsqueeze(-1)
        safe_logits = torch.where(mask_h, logits, torch.full_like(logits, -1e9))
        attn = torch.where(has_any, F.softmax(safe_logits, dim=-2), torch.zeros_like(safe_logits))
        pooled = torch.einsum("...lh,...lhd->...hd", attn, h_val).reshape(*lead, self.s_width)
        return F.normalize(pooled, dim=-1, eps=_EPS)


def _init_uni_embeddings(emb: nn.Embedding) -> None:
    """Initialise les 256 octets isotropiquement sur $\\mathbb{S}^{S-1}$ et le PAD à 0."""
    with torch.no_grad():
        w = F.normalize(torch.randn(BYTE_VOCAB, emb.embedding_dim), dim=-1, eps=_EPS)
        emb.weight[:BYTE_VOCAB].copy_(w)
        emb.weight[PAD_BYTE].zero_()


class UCLMUnifiedModel(nn.Module):
    """Modèle cognitif unifié Palier 4 (`C190`) : mêmes poids $\\theta$ et même mémoire $\\mathcal{M}_t$.

    Garantit :
      - zéro `if modality`, zéro accès à `modality_meta` ;
      - invariance exacte à toute bijection des 256 octets bruts ;
      - écriture parcimonieuse par porte apprise $g_{\\text{write}} \\in (0, 1)$ + révision `B7`
        (`step_memory == revise_memory`, réutilisant `_update_living_memory` de `c187`) ;
      - boucle autonome convexe `#51/#53` (`p_alive` non tué sur `miss`, `Kraft = 1` exact).
    """

    gl_nodes: Tensor
    gl_weights: Tensor

    def __init__(
        self,
        s_width: int = 64,
        gl_points: int = 128,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_heads, self.head_dim = resolve_head_geometry(s_width)

        # Entrée homogène D4 : e_p = E_byte[tok_p] + W_num * asinh(x_num_p)
        self.emb = nn.Embedding(VOCAB_SIZE_UNI, s_width)
        _init_uni_embeddings(self.emb)
        self.num_proj = nn.Linear(D_NUM_UNI, s_width, bias=False)
        nn.init.orthogonal_(self.num_proj.weight)

        # Encodeur causal & cœur bouclé autonome `MS-GDN` (`C185`, zéro duplication)
        self.enc_gdn = MSSHKDALayer(s_width=s_width, use_spherical=False)
        self.core_gdn = MSSHKDALayer(s_width=s_width, use_spherical=False)
        self.g_enc = nn.Parameter(torch.full((s_width,), 1.0 / float(s_width)))
        self.g_core = nn.Parameter(torch.full((s_width,), 1.0 / float(s_width)))
        self.g_upd = nn.Parameter(torch.full((s_width,), 1.0 / float(s_width)))

        # Pooling multi-têtes plein spectre (clé factorisée K_otimes + valeur unifiée v_i + porte écriture)
        self.pool_k1 = _MaskedHeadPool(s_width, self.n_heads)
        self.pool_k2 = _MaskedHeadPool(s_width, self.n_heads)
        self.pool_v = _MaskedHeadPool(s_width, self.n_heads)
        self.write_gate_head = nn.Linear(s_width, 1)
        nn.init.constant_(self.write_gate_head.bias, 2.0)  # g_write ≈ 0.88 à l'init

        # 3 projections : pack/unpack K_otimes (`w_q1`, `w_q2`) + alignement boucle (`w_val`)
        self.w_q1 = nn.Linear(s_width, s_width, bias=False)
        self.w_q2 = nn.Linear(s_width, s_width, bias=False)
        self.w_val = nn.Linear(s_width, s_width, bias=False)
        with torch.no_grad():
            idx_s = torch.arange(s_width)
            m_even = (idx_s % 2 == 0).to(dtype=torch.float32)
            m_odd = 1.0 - m_even
            self.w_q1.weight.copy_(torch.diag(m_even))
            self.w_q2.weight.copy_(torch.diag(m_odd))
            self.w_val.weight.copy_(torch.eye(s_width))

        # Arrêt intrinsèque autonome (sans indice `r`, innovation linéaire bornée `delta`)
        self.w_halt_v = nn.Linear(s_width, 1, bias=False)
        self.w_halt_z = nn.Linear(s_width, 1, bias=False)
        self.w_delta = nn.Parameter(torch.tensor(0.0))
        self.b_halt = nn.Parameter(torch.tensor(0.0))

        # 3 têtes minces évaluées inconditionnellement sur `z_final` (zéro `if modality`)
        self.law_protos = nn.Parameter(F.normalize(torch.randn(N_LAWS, s_width), dim=-1, eps=_EPS))
        self.act_head = nn.Linear(s_width, D_ACT_UNI)
        self.pred_head = nn.Linear(s_width, D_STATE_UNI)

        # 2 scalaires positifs en paramétrisation log multiplicative (`#34`, `#46`, kappa_0 = sqrt(S))
        k_init = float(self.n_heads)
        self.log_kappa = nn.Parameter(torch.tensor(math.log(k_init)))
        self.log_kout = nn.Parameter(torch.tensor(math.log(k_init)))

        nodes, weights = build_gauss_legendre_quadrature(gl_points)
        self.register_buffer("gl_nodes", nodes)
        self.register_buffer("gl_weights", weights)

    def _kappa(self) -> Tensor:
        return torch.exp(self.log_kappa.clamp(min=-4.0, max=math.log(4.0 * float(self.s_width))))

    def _kout(self) -> Tensor:
        return torch.exp(self.log_kout.clamp(min=-4.0, max=math.log(4.0 * float(self.s_width))))

    def _encode_stream(
        self, stream: UnifiedStreamBatch
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Encode tout flux brut `(tokens, num_feats, valid_mask)` sans jamais lire `modality_meta`."""
        lead = stream.tokens.shape[:-1]
        seq_len = int(stream.tokens.shape[-1])
        flat_tok = stream.tokens.reshape(-1, seq_len)
        flat_num = stream.num_feats.reshape(-1, seq_len, D_NUM_UNI)
        flat_mask = stream.valid_mask.reshape(-1, seq_len)

        e_raw = self.emb(flat_tok) + self.num_proj(torch.asinh(flat_num))
        e_masked = torch.where(flat_mask.unsqueeze(-1), e_raw, torch.zeros_like(e_raw))
        h_gdn, _ = self.enc_gdn(e_masked, chunk_size=min(20, seq_len))
        h_flat = e_masked + torch.tanh(self.g_enc) * h_gdn
        h_flat = torch.where(flat_mask.unsqueeze(-1), h_flat, torch.zeros_like(h_flat))

        h = h_flat.view(*lead, seq_len, self.s_width)
        pe_fwd, pe_bwd = _bidir_sinusoidal_pos(
            stream.valid_mask, self.s_width, float(self.s_width * self.s_width)
        )
        h_view = h.view(*lead, seq_len, self.n_heads, self.head_dim)
        return h_view, pe_fwd, pe_bwd, h_view, stream.valid_mask

    def init_memory(self, batch_size: int, device: torch.device) -> UCLMMemoryState:
        """Initialise une mémoire vivante vide `M_0`."""
        empty_k = torch.empty((batch_size, 0, self.s_width), dtype=torch.float32, device=device)
        empty_v = torch.empty((batch_size, 0, 1, self.s_width), dtype=torch.float32, device=device)
        empty_lw = torch.empty((batch_size, 0), dtype=torch.float32, device=device)
        return UCLMMemoryState(keys_1=empty_k, keys_2=empty_k, vals=empty_v, log_weights=empty_lw)

    def permute_memory(self, memory_state: UCLMMemoryState, perm_idx: Tensor) -> UCLMMemoryState:
        """Permute les états mémoire selon `perm_idx` sur l'axe batch (contrôle causal `P7`)."""
        return UCLMMemoryState(
            keys_1=memory_state.keys_1.index_select(0, perm_idx),
            keys_2=memory_state.keys_2.index_select(0, perm_idx),
            vals=memory_state.vals.index_select(0, perm_idx),
            log_weights=memory_state.log_weights.index_select(0, perm_idx),
        )

    def step_memory(
        self, memory_state: UCLMMemoryState, events: UnifiedStreamBatch
    ) -> UCLMMemoryState:
        """Écrit ou révise un lot d'événements (langage/outil/physique) dans `M_t` (Éq. 3)."""
        h_val, k_pos_fwd, k_pos_bwd, k_tok, vmask = self._encode_stream(events)
        k1_new = F.normalize(
            self.w_q1(self.pool_k1(h_val, k_pos_fwd, k_tok, vmask)), dim=-1, eps=_EPS
        )
        k2_new = F.normalize(
            self.w_q2(self.pool_k2(h_val, k_pos_fwd, k_tok, vmask)), dim=-1, eps=_EPS
        )
        v_raw = self.pool_v(h_val, k_pos_bwd, k_tok, vmask)
        vals_new = v_raw.unsqueeze(-2)  # [B, M, 1, S]

        bsz, n_m = int(events.tokens.shape[0]), int(events.tokens.shape[1])
        valid_ev = (
            events.event_mask if events.event_mask is not None else events.valid_mask.any(dim=-1)
        )
        # Porte d'écriture apprise parcimonieuse g_write ∈ (0, 1) appliquée en log-poids
        log_g = -F.softplus(-self.write_gate_head(v_raw).squeeze(-1))  # log(sigmoid(...)) <= 0

        updated = _update_living_memory(
            old_state=memory_state,
            k1_new=k1_new,
            k2_new=k2_new,
            vals_new=vals_new,
            valid_mask=valid_ev,
            s_width=self.s_width,
            kappa=self._kappa(),
            gl_nodes=self.gl_nodes,
            gl_weights=self.gl_weights,
        )
        # Pondère uniquement les M nouveaux slots par `log_g` (préserve -inf sur slots masqués)
        n_old = int(memory_state.keys_1.shape[1])
        lw_old_part = updated.log_weights[:, :n_old]
        lw_new_part = torch.where(
            valid_ev,
            updated.log_weights[:, n_old:] + log_g,
            torch.full((bsz, n_m), float("-inf"), dtype=log_g.dtype, device=log_g.device),
        )
        return UCLMMemoryState(
            keys_1=updated.keys_1,
            keys_2=updated.keys_2,
            vals=updated.vals,
            log_weights=torch.cat([lw_old_part, lw_new_part], dim=1),
        )

    def revise_memory(
        self, memory_state: UCLMMemoryState, events: UnifiedStreamBatch
    ) -> UCLMMemoryState:
        """Applique exactement la même loi bayésienne `step_memory` (zéro tag de révision)."""
        return self.step_memory(memory_state, events)

    def forward(
        self,
        query: UnifiedStreamBatch,
        memory_state: UCLMMemoryState,
        n_loops: int = 4,
    ) -> MultimodalOutput[UCLMMemoryState]:
        """Exécute `n_loops` itérations autonomes convexes (`#51/#53`) sans aucun `if modality`."""
        assert n_loops >= 1
        bsz = int(query.tokens.shape[0])
        dev = query.tokens.device

        qh_val, qk_fwd, _qk_bwd, qk_tok, qmask = self._encode_stream(query)
        q1_init = F.normalize(
            self.w_q1(self.pool_k1(qh_val, qk_fwd, qk_tok, qmask)), dim=-1, eps=_EPS
        )
        q2_init = F.normalize(
            self.w_q2(self.pool_k2(qh_val, qk_fwd, qk_tok, qmask)), dim=-1, eps=_EPS
        )
        # Dernier jeton valide exact `h_last` (porte l'état 4D instantané sans flou de pooling)
        last_q_idx = (qmask.sum(dim=-1) - 1).clamp(min=0)
        qh_flat = qh_val.reshape(bsz, int(query.tokens.shape[-1]), self.s_width)
        h_last = F.normalize(
            qh_flat[torch.arange(bsz, device=dev), last_q_idx, :], dim=-1, eps=_EPS
        )
        x0_key = F.normalize(q1_init + q2_init, dim=-1, eps=_EPS)

        kappa = self._kappa()
        kout = self._kout()

        z = x0_key
        p_alive = torch.ones((bsz,), dtype=torch.float32, device=dev)
        p_laws_acc = torch.zeros((bsz, N_LAWS), dtype=torch.float32, device=dev)
        p_miss_acc = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        p_conf_acc = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        act_acc = torch.zeros((bsz, D_ACT_UNI), dtype=torch.float32, device=dev)
        pred_acc = torch.zeros((bsz, D_STATE_UNI), dtype=torch.float32, device=dev)
        stops: list[Tensor] = []

        protos = F.normalize(self.law_protos, dim=-1, eps=_EPS)
        last_p_laws = torch.zeros((bsz, N_LAWS), dtype=torch.float32, device=dev)
        last_m_miss = torch.ones((bsz,), dtype=torch.float32, device=dev)
        last_m_conf = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        last_act = torch.zeros((bsz, D_ACT_UNI), dtype=torch.float32, device=dev)
        last_pred = torch.zeros((bsz, D_STATE_UNI), dtype=torch.float32, device=dev)

        for _ in range(n_loops):
            h_gdn, _ = self.core_gdn(torch.stack([x0_key, z], dim=1), chunk_size=2)
            h = z + torch.tanh(self.g_core) * h_gdn[:, -1, :]
            q1 = F.normalize(self.w_q1(h), dim=-1, eps=_EPS)
            q2 = F.normalize(self.w_q2(h), dim=-1, eps=_EPS)

            bar_vals, m_hit, m_miss, m_conf = _query_living_memory(
                q1=q1,
                q2=q2,
                state=memory_state,
                s_width=self.s_width,
                kappa=kappa,
                kappa_conf=kappa,
                gl_nodes=self.gl_nodes,
                gl_weights=self.gl_weights,
            )
            bar_v = bar_vals[:, 0, :]

            # Mise à jour latente résiduelle guidée par `m_hit` : préserve `z` sur `miss`/`conflict`
            # (évite toute dérive artificielle de `z` hors clé sur `missing_link` ou fait terminal résolu)
            upd_gdn, _ = self.core_gdn(torch.stack([x0_key, z, bar_v], dim=1), chunk_size=3)
            z_next = F.normalize(
                m_hit.unsqueeze(-1)
                * (self.w_val(bar_v) + torch.tanh(self.g_upd) * upd_gdn[:, -1, :])
                + (1.0 - m_hit).unsqueeze(-1) * z,
                dim=-1,
                eps=_EPS,
            )

            delta = 0.5 * ((z_next - z) ** 2).sum(dim=-1)
            h_term = torch.sigmoid(
                self.w_halt_v(bar_v).squeeze(-1)
                + self.w_halt_z(z_next).squeeze(-1)
                + self.w_delta * delta
                + self.b_halt
            )

            # Loi convexe non-effondrée (`#51/#53` pt. 3) + décodage propre par itération `r`
            q_stop = p_alive * h_term
            p_alive_next = p_alive * (1.0 - h_term)

            law_cond_r = F.softmax(kout * torch.einsum("bs,cs->bc", z_next, protos), dim=-1)
            p_laws_r = m_hit.unsqueeze(-1) * law_cond_r

            ctrl_gdn_r, _ = self.core_gdn(torch.stack([z_next, h_last], dim=1), chunk_size=2)
            z_ctrl_r = F.normalize(ctrl_gdn_r[:, -1, :], dim=-1, eps=_EPS)
            act_r = m_hit.unsqueeze(-1) * torch.tanh(self.act_head(z_ctrl_r))
            pred_r = self.pred_head(z_ctrl_r)

            p_laws_acc = p_laws_acc + q_stop.unsqueeze(-1) * p_laws_r
            p_miss_acc = p_miss_acc + q_stop * m_miss
            p_conf_acc = p_conf_acc + q_stop * m_conf
            act_acc = act_acc + q_stop.unsqueeze(-1) * act_r
            pred_acc = pred_acc + q_stop.unsqueeze(-1) * pred_r
            stops.append(q_stop)

            last_p_laws = p_laws_r
            last_m_miss = m_miss
            last_m_conf = m_conf
            last_act = act_r
            last_pred = pred_r
            z = z_next
            p_alive = p_alive_next

        # Fermeture convexe exacte (`sum(q_stop) + p_alive == 1.0`, `Kraft = 1` exact)
        stops[-1] = stops[-1] + p_alive
        p_laws_tot = p_laws_acc + p_alive.unsqueeze(-1) * last_p_laws
        p_miss_tot = p_miss_acc + p_alive * last_m_miss
        p_conf_tot = p_conf_acc + p_alive * last_m_conf
        probs_raw = torch.cat(
            [p_laws_tot, p_miss_tot.unsqueeze(-1), p_conf_tot.unsqueeze(-1)], dim=-1
        )
        probs = probs_raw / probs_raw.sum(dim=-1, keepdim=True).clamp(min=_EPS)
        logits = torch.log(probs.clamp(min=_EPS))
        cont_action = act_acc + p_alive.unsqueeze(-1) * last_act
        pred_next = pred_acc + p_alive.unsqueeze(-1) * last_pred

        stop_raw = torch.stack(stops, dim=-1)
        stop_probs = stop_raw / stop_raw.sum(dim=-1, keepdim=True).clamp(min=_EPS)
        steps_vec = torch.arange(1, n_loops + 1, dtype=torch.float32, device=dev)
        exp_steps = (stop_probs * steps_vec).sum(dim=-1)

        return MultimodalOutput(
            discrete_logits=logits,
            discrete_probs=probs,
            cont_action=cont_action,
            pred_next=pred_next,
            stop_probs=stop_probs,
            expected_steps=exp_steps,
            memory_state=memory_state,
        )


# =============================================================================
# 3. Ablations & Témoins réels iso-paramètres (`< 3 %` sur `S ∈ {64, 144}`)
# =============================================================================


class UCLMUnifiedNoLoop(nn.Module):
    """Ablation `NoLoop` (`R = 1` figé) partageant strictement les mêmes paramètres que `UCLMUnifiedModel`."""

    def __init__(self, s_width: int = 64, gl_points: int = 128) -> None:
        super().__init__()
        self.core = UCLMUnifiedModel(s_width=s_width, gl_points=gl_points)

    def init_memory(self, batch_size: int, device: torch.device) -> UCLMMemoryState:
        return self.core.init_memory(batch_size, device)

    def step_memory(
        self, memory_state: UCLMMemoryState, events: UnifiedStreamBatch
    ) -> UCLMMemoryState:
        return self.core.step_memory(memory_state, events)

    def revise_memory(
        self, memory_state: UCLMMemoryState, events: UnifiedStreamBatch
    ) -> UCLMMemoryState:
        return self.core.revise_memory(memory_state, events)

    def permute_memory(self, memory_state: UCLMMemoryState, perm_idx: Tensor) -> UCLMMemoryState:
        return self.core.permute_memory(memory_state, perm_idx)

    def forward(
        self,
        query: UnifiedStreamBatch,
        memory_state: UCLMMemoryState,
        n_loops: int = 4,
    ) -> MultimodalOutput[UCLMMemoryState]:
        out1 = self.core.forward(query, memory_state, n_loops=1)
        if n_loops == 1:
            return out1
        bsz = int(out1.discrete_probs.shape[0])
        pad = torch.zeros(
            (bsz, n_loops - 1), dtype=out1.stop_probs.dtype, device=out1.stop_probs.device
        )
        return MultimodalOutput(
            discrete_logits=out1.discrete_logits,
            discrete_probs=out1.discrete_probs,
            cont_action=out1.cont_action,
            pred_next=out1.pred_next,
            stop_probs=torch.cat([out1.stop_probs, pad], dim=-1),
            expected_steps=out1.expected_steps,
            memory_state=out1.memory_state,
        )


@dataclass(frozen=True)
class _RecurrentUnifiedState:
    """État récurrent $O(1)$ par couche pour `UCLMUnifiedNoMem` et `MSGDNUnifiedBaseline`."""

    layer_states: tuple[Tensor | None, ...]


class UCLMUnifiedNoMem(nn.Module):
    """Ablation `NoMem` iso-paramètres : cœur bouclé autonome `MS-GDN` sans mémoire externe `M_t`."""

    def __init__(self, s_width: int = 64) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_heads, self.head_dim = resolve_head_geometry(s_width)
        self.emb = nn.Embedding(VOCAB_SIZE_UNI, s_width)
        _init_uni_embeddings(self.emb)
        self.num_proj = nn.Linear(D_NUM_UNI, s_width, bias=False)
        nn.init.orthogonal_(self.num_proj.weight)

        self.ingest_gdn = MSSHKDALayer(s_width=s_width, chunk_size=32, use_spherical=False)
        self.core_gdn = MSSHKDALayer(s_width=s_width, chunk_size=4, use_spherical=False)
        self.g_core = nn.Parameter(torch.full((s_width,), 1.0 / float(s_width)))
        self.w_p1 = nn.Linear(s_width, s_width, bias=False)
        self.w_p2 = nn.Linear(s_width, s_width, bias=False)
        self.w_p3 = nn.Linear(s_width, s_width, bias=False)
        self.w_p4 = nn.Linear(s_width, s_width, bias=False)
        nn.init.eye_(self.w_p1.weight)
        nn.init.eye_(self.w_p2.weight)
        nn.init.eye_(self.w_p3.weight)
        nn.init.eye_(self.w_p4.weight)
        self.halt_head = nn.Linear(s_width + 1, 1)
        self.cls_head = nn.Linear(s_width, N_LAWS + 2)
        self.act_head = nn.Linear(s_width, D_ACT_UNI)
        self.pred_head = nn.Linear(s_width, D_STATE_UNI)

    def init_memory(self, batch_size: int, device: torch.device) -> _RecurrentUnifiedState:
        del batch_size, device
        return _RecurrentUnifiedState(layer_states=(None,))

    def permute_memory(
        self, memory_state: _RecurrentUnifiedState, perm_idx: Tensor
    ) -> _RecurrentUnifiedState:
        return _RecurrentUnifiedState(
            layer_states=tuple(
                None if st is None else st.index_select(0, perm_idx)
                for st in memory_state.layer_states
            )
        )

    def _embed_flat(self, toks: Tensor, nums: Tensor, vmask: Tensor) -> Tensor:
        e = self.emb(toks) + self.num_proj(torch.asinh(nums))
        return torch.where(vmask.unsqueeze(-1), e, torch.zeros_like(e))

    def step_memory(
        self, memory_state: _RecurrentUnifiedState, events: UnifiedStreamBatch
    ) -> _RecurrentUnifiedState:
        bsz, n_m, seq_len = events.tokens.shape
        toks_flat = events.tokens.reshape(bsz, n_m * seq_len)
        nums_flat = events.num_feats.reshape(bsz, n_m * seq_len, D_NUM_UNI)
        vmask_flat = events.valid_mask.reshape(bsz, n_m * seq_len)
        e = self._embed_flat(toks_flat, nums_flat, vmask_flat)
        _, st_out = self.ingest_gdn(
            e, state=memory_state.layer_states[0], chunk_size=min(32, n_m * seq_len)
        )
        return _RecurrentUnifiedState(layer_states=(st_out,))

    def revise_memory(
        self, memory_state: _RecurrentUnifiedState, events: UnifiedStreamBatch
    ) -> _RecurrentUnifiedState:
        return self.step_memory(memory_state, events)

    def forward(
        self,
        query: UnifiedStreamBatch,
        memory_state: _RecurrentUnifiedState,
        n_loops: int = 4,
    ) -> MultimodalOutput[_RecurrentUnifiedState]:
        bsz = int(query.tokens.shape[0])
        dev = query.tokens.device
        e_q = self._embed_flat(query.tokens, query.num_feats, query.valid_mask)
        h_q, _ = self.ingest_gdn(
            e_q, state=memory_state.layer_states[0], chunk_size=min(32, int(query.tokens.shape[1]))
        )
        # Extrait le dernier jeton valide de la requête
        last_idx = (query.valid_mask.sum(dim=-1) - 1).clamp(min=0)
        x0 = F.normalize(h_q[torch.arange(bsz, device=dev), last_idx, :], dim=-1, eps=_EPS)

        z = x0
        p_alive = torch.ones((bsz,), dtype=torch.float32, device=dev)
        z_acc = torch.zeros((bsz, self.s_width), dtype=torch.float32, device=dev)
        stops: list[Tensor] = []
        for _ in range(n_loops):
            h_gdn, _ = self.core_gdn(torch.stack([x0, z], dim=1), chunk_size=2)
            z_next = F.normalize(
                self.w_p1(z) + torch.tanh(self.g_core) * self.w_p2(h_gdn[:, -1, :]),
                dim=-1,
                eps=_EPS,
            )
            delta = 0.5 * ((z_next - z) ** 2).sum(dim=-1)
            h_term = torch.sigmoid(
                self.halt_head(torch.cat([z_next, delta.unsqueeze(-1)], dim=-1)).squeeze(-1)
            )
            q_stop = p_alive * h_term
            p_alive = p_alive * (1.0 - h_term)
            z_acc = z_acc + q_stop.unsqueeze(-1) * z_next
            stops.append(q_stop)
            z = z_next
        stops[-1] = stops[-1] + p_alive
        z_final = F.normalize(
            self.w_p4(F.silu(self.w_p3(z_acc + p_alive.unsqueeze(-1) * z))), dim=-1, eps=_EPS
        )
        logits = self.cls_head(z_final).float()
        probs = F.softmax(logits, dim=-1)
        stop_raw = torch.stack(stops, dim=-1)
        stop_probs = stop_raw / stop_raw.sum(dim=-1, keepdim=True).clamp(min=_EPS)
        exp_steps = (
            stop_probs * torch.arange(1, n_loops + 1, dtype=torch.float32, device=dev)
        ).sum(dim=-1)
        return MultimodalOutput(
            discrete_logits=logits,
            discrete_probs=probs,
            cont_action=torch.tanh(self.act_head(z_final)),
            pred_next=self.pred_head(z_final),
            stop_probs=stop_probs,
            expected_steps=exp_steps,
            memory_state=memory_state,
        )


@dataclass(frozen=True)
class _StreamHistoryState:
    """Historique séquentiel brut pour `RoPEUnifiedBaseline`."""

    tokens: Tensor  # [B, T]
    num_feats: Tensor  # [B, T, D_NUM_UNI]
    valid_mask: Tensor  # [B, T]


class RoPEUnifiedBaseline(nn.Module):
    """Témoin réel `RoPE` iso-paramètres (`< 3 %`) réutilisant `TransformerBlockRoPE` (`c71`)."""

    def __init__(self, s_width: int = 64, n_layers: int = 2) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_heads, _ = resolve_head_geometry(s_width)
        self.emb = nn.Embedding(VOCAB_SIZE_UNI, s_width)
        _init_uni_embeddings(self.emb)
        self.num_proj = nn.Linear(D_NUM_UNI, s_width, bias=False)
        nn.init.orthogonal_(self.num_proj.weight)
        self.layers = nn.ModuleList(
            [
                TransformerBlockRoPE(d_model=s_width, n_heads=self.n_heads, ffn_dim=3 * s_width)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(s_width)
        # 4 projections résiduelles de lecture pour appariement strict iso-paramètres (< 3 %)
        self.read_1 = nn.Linear(s_width, s_width, bias=False)
        self.read_2 = nn.Linear(s_width, s_width, bias=False)
        self.read_3 = nn.Linear(s_width, s_width, bias=False)
        self.read_4 = nn.Linear(s_width, s_width, bias=False)
        self.cls_head = nn.Linear(s_width, N_LAWS + 2)
        self.act_head = nn.Linear(s_width, D_ACT_UNI)
        self.pred_head = nn.Linear(s_width, D_STATE_UNI)

    def init_memory(self, batch_size: int, device: torch.device) -> _StreamHistoryState:
        return _StreamHistoryState(
            tokens=torch.empty((batch_size, 0), dtype=torch.long, device=device),
            num_feats=torch.empty((batch_size, 0, D_NUM_UNI), dtype=torch.float32, device=device),
            valid_mask=torch.empty((batch_size, 0), dtype=torch.bool, device=device),
        )

    def permute_memory(
        self, memory_state: _StreamHistoryState, perm_idx: Tensor
    ) -> _StreamHistoryState:
        return _StreamHistoryState(
            tokens=memory_state.tokens.index_select(0, perm_idx),
            num_feats=memory_state.num_feats.index_select(0, perm_idx),
            valid_mask=memory_state.valid_mask.index_select(0, perm_idx),
        )

    def step_memory(
        self, memory_state: _StreamHistoryState, events: UnifiedStreamBatch
    ) -> _StreamHistoryState:
        bsz, n_m, seq_len = events.tokens.shape
        return _StreamHistoryState(
            tokens=torch.cat(
                [memory_state.tokens, events.tokens.reshape(bsz, n_m * seq_len)], dim=1
            ),
            num_feats=torch.cat(
                [memory_state.num_feats, events.num_feats.reshape(bsz, n_m * seq_len, D_NUM_UNI)],
                dim=1,
            ),
            valid_mask=torch.cat(
                [memory_state.valid_mask, events.valid_mask.reshape(bsz, n_m * seq_len)], dim=1
            ),
        )

    def revise_memory(
        self, memory_state: _StreamHistoryState, events: UnifiedStreamBatch
    ) -> _StreamHistoryState:
        return self.step_memory(memory_state, events)

    def forward(
        self,
        query: UnifiedStreamBatch,
        memory_state: _StreamHistoryState,
        n_loops: int = 4,
    ) -> MultimodalOutput[_StreamHistoryState]:
        bsz = int(query.tokens.shape[0])
        dev = query.tokens.device
        # Compacte uniquement les positions actives (jusqu'au max valide) pour rapidité CPU
        toks = torch.cat([memory_state.tokens, query.tokens], dim=1)
        nums = torch.cat([memory_state.num_feats, query.num_feats], dim=1)
        vmask = torch.cat([memory_state.valid_mask, query.valid_mask], dim=1)
        e = self.emb(toks) + self.num_proj(torch.asinh(nums))
        h = torch.where(vmask.unsqueeze(-1), e, torch.zeros_like(e))
        for layer in self.layers:
            assert isinstance(layer, TransformerBlockRoPE)
            h = layer(h)
        last_q = int(memory_state.tokens.shape[1]) + (query.valid_mask.sum(dim=-1) - 1).clamp(min=0)
        h_last = self.ln_f(h[torch.arange(bsz, device=dev), last_q, :])
        h_last = h_last + self.read_4(
            F.silu(self.read_3(F.silu(self.read_2(F.silu(self.read_1(h_last))))))
        )
        logits = self.cls_head(h_last).float()
        probs = F.softmax(logits, dim=-1)
        stop_probs = torch.zeros((bsz, n_loops), dtype=torch.float32, device=dev)
        stop_probs[:, 0] = 1.0
        return MultimodalOutput(
            discrete_logits=logits,
            discrete_probs=probs,
            cont_action=torch.tanh(self.act_head(h_last)),
            pred_next=self.pred_head(h_last),
            stop_probs=stop_probs,
            expected_steps=torch.ones((bsz,), dtype=torch.float32, device=dev),
            memory_state=memory_state,
        )


class MSGDNUnifiedBaseline(nn.Module):
    """Témoin réel `MS-GDN` (`C185`) iso-paramètres (`< 3 %`, état récurrent $O(1)$, `R = 1`)."""

    def __init__(self, s_width: int = 64, n_layers: int = 2) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_layers = n_layers
        self.emb = nn.Embedding(VOCAB_SIZE_UNI, s_width)
        _init_uni_embeddings(self.emb)
        self.num_proj = nn.Linear(D_NUM_UNI, s_width, bias=False)
        nn.init.orthogonal_(self.num_proj.weight)
        self.layers = nn.ModuleList(
            [
                MSSHKDALayer(s_width=s_width, chunk_size=32, use_spherical=False)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(s_width)
        self.read_1 = nn.Linear(s_width, s_width, bias=False)
        self.read_2 = nn.Linear(s_width, s_width, bias=False)
        self.read_3 = nn.Linear(s_width, s_width, bias=False)
        self.read_4 = nn.Linear(s_width, s_width, bias=False)
        self.cls_head = nn.Linear(s_width, N_LAWS + 2)
        self.act_head = nn.Linear(s_width, D_ACT_UNI)
        self.pred_head = nn.Linear(s_width, D_STATE_UNI)

    def init_memory(self, batch_size: int, device: torch.device) -> _RecurrentUnifiedState:
        del batch_size, device
        return _RecurrentUnifiedState(layer_states=tuple(None for _ in range(self.n_layers)))

    def permute_memory(
        self, memory_state: _RecurrentUnifiedState, perm_idx: Tensor
    ) -> _RecurrentUnifiedState:
        return _RecurrentUnifiedState(
            layer_states=tuple(
                None if st is None else st.index_select(0, perm_idx)
                for st in memory_state.layer_states
            )
        )

    def _stream(
        self,
        toks: Tensor,
        nums: Tensor,
        vmask: Tensor,
        memory_state: _RecurrentUnifiedState,
    ) -> tuple[Tensor, _RecurrentUnifiedState]:
        e = self.emb(toks) + self.num_proj(torch.asinh(nums))
        h = torch.where(vmask.unsqueeze(-1), e, torch.zeros_like(e))
        next_st: list[Tensor | None] = []
        c_sz = min(32, int(toks.shape[1]))
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, MSSHKDALayer)
            h, st_out = layer(h, state=memory_state.layer_states[idx], chunk_size=c_sz)
            next_st.append(st_out)
        return h, _RecurrentUnifiedState(layer_states=tuple(next_st))

    def step_memory(
        self, memory_state: _RecurrentUnifiedState, events: UnifiedStreamBatch
    ) -> _RecurrentUnifiedState:
        bsz, n_m, seq_len = events.tokens.shape
        _, st = self._stream(
            events.tokens.reshape(bsz, n_m * seq_len),
            events.num_feats.reshape(bsz, n_m * seq_len, D_NUM_UNI),
            events.valid_mask.reshape(bsz, n_m * seq_len),
            memory_state,
        )
        return st

    def revise_memory(
        self, memory_state: _RecurrentUnifiedState, events: UnifiedStreamBatch
    ) -> _RecurrentUnifiedState:
        return self.step_memory(memory_state, events)

    def forward(
        self,
        query: UnifiedStreamBatch,
        memory_state: _RecurrentUnifiedState,
        n_loops: int = 4,
    ) -> MultimodalOutput[_RecurrentUnifiedState]:
        bsz = int(query.tokens.shape[0])
        dev = query.tokens.device
        h, _ = self._stream(query.tokens, query.num_feats, query.valid_mask, memory_state)
        last_idx = (query.valid_mask.sum(dim=-1) - 1).clamp(min=0)
        h_last = self.ln_f(h[torch.arange(bsz, device=dev), last_idx, :])
        h_last = h_last + self.read_4(
            F.silu(self.read_3(F.silu(self.read_2(F.silu(self.read_1(h_last))))))
        )
        logits = self.cls_head(h_last).float()
        probs = F.softmax(logits, dim=-1)
        stop_probs = torch.zeros((bsz, n_loops), dtype=torch.float32, device=dev)
        stop_probs[:, 0] = 1.0
        return MultimodalOutput(
            discrete_logits=logits,
            discrete_probs=probs,
            cont_action=torch.tanh(self.act_head(h_last)),
            pred_next=self.pred_head(h_last),
            stop_probs=stop_probs,
            expected_steps=torch.ones((bsz,), dtype=torch.float32, device=dev),
            memory_state=memory_state,
        )


@dataclass(frozen=True)
class _OracleUnifiedState:
    """Mémoire symbolique exacte de l'Oracle analytique (plafond respectant `R`, `no_Mt`, `perm`)."""

    # Par élément de batch : table `name -> list[("law", int) | ("route", str)]`
    tables: tuple[dict[str, list[tuple[str, int | str]]], ...]


class OracleUnifiedBaseline:
    """Plafond analytique `Oracle` lisant exactement le flux brut et respectant `R` et `M_t`."""

    def init_memory(self, batch_size: int, device: torch.device) -> _OracleUnifiedState:
        del device
        return _OracleUnifiedState(tables=tuple({} for _ in range(batch_size)))

    def permute_memory(
        self, memory_state: _OracleUnifiedState, perm_idx: Tensor
    ) -> _OracleUnifiedState:
        return _OracleUnifiedState(
            tables=tuple(memory_state.tables[int(i)] for i in perm_idx.tolist())
        )

    def _parse_event(
        self, toks: Tensor, nums: Tensor, vmask: Tensor
    ) -> tuple[str, str, int | str] | None:
        valid_len = int(vmask.sum().item())
        if valid_len < 4:
            return None
        b_list = [int(x) for x in toks[:valid_len].tolist() if int(x) < BYTE_VOCAB]
        name = bytes(b_list[:4]).decode("ascii", errors="ignore")
        if len(name) < 4:
            return None
        # Détecte si l'événement porte une trace numérique empirique (physique ou outil)
        num_slice = nums[:valid_len]
        has_num = bool(num_slice.abs().sum().item() > 1e-6)
        if has_num:
            rows = [
                num_slice[t].tolist()
                for t in range(valid_len)
                if float(num_slice[t].abs().sum().item()) > 1e-6
            ]
            if len(rows) >= 4 and abs(abs(rows[0][4]) - 0.9) < 1e-3:
                # Trace physique 4D : signe de dp1/u1 (ligne 0) et dp2/u2 (ligne 2)
                b1_pos = (rows[0][6] - rows[1][6]) > 0.0
                b2_pos = (rows[2][7] - rows[3][7]) > 0.0
                law_id = (0 if b1_pos else 2) + (0 if b2_pos else 1)
                return name, "law", law_id
            if len(rows) >= 4:
                # Trace outil RPN sur _TOOL_PROBE_XS = (-9, -4, 3, 10)
                ys = [rows[k][1] for k in range(4)]
                if ys[0] < 0.0 and ys[3] > 10.0:
                    return name, "law", 4
                if ys[0] > 0.0 and ys[3] < -10.0:
                    return name, "law", 5
                if ys[0] > 0.0 and ys[3] > 10.0:
                    return name, "law", 6
                return name, "law", 7
        text = bytes(b_list).decode("utf-8", errors="ignore")
        for law_id, phrases in _LAW_PHRASES.items():
            for ph in phrases:
                if ph in text:
                    return name, "law", law_id
        # Routage : dernier mot de 4 lettres
        parts = text.strip().split()
        if len(parts) >= 3 and len(parts[-1]) == 4:
            return name, "route", parts[-1]
        return None

    def _ingest(
        self, memory_state: _OracleUnifiedState, events: UnifiedStreamBatch, overwrite: bool
    ) -> _OracleUnifiedState:
        bsz, n_m, _ = events.tokens.shape
        new_tables: list[dict[str, list[tuple[str, int | str]]]] = []
        for b_i in range(bsz):
            tbl = {k: list(v) for k, v in memory_state.tables[b_i].items()}
            for m_i in range(n_m):
                if events.event_mask is not None and not bool(events.event_mask[b_i, m_i].item()):
                    continue
                parsed = self._parse_event(
                    events.tokens[b_i, m_i],
                    events.num_feats[b_i, m_i],
                    events.valid_mask[b_i, m_i],
                )
                if parsed is None:
                    continue
                name, kind, val = parsed
                if overwrite or name not in tbl:
                    tbl[name] = [(kind, val)]
                else:
                    tbl[name].append((kind, val))
            new_tables.append(tbl)
        return _OracleUnifiedState(tables=tuple(new_tables))

    def step_memory(
        self, memory_state: _OracleUnifiedState, events: UnifiedStreamBatch
    ) -> _OracleUnifiedState:
        return self._ingest(memory_state, events, overwrite=False)

    def revise_memory(
        self, memory_state: _OracleUnifiedState, events: UnifiedStreamBatch
    ) -> _OracleUnifiedState:
        return self._ingest(memory_state, events, overwrite=True)

    def forward(
        self,
        query: UnifiedStreamBatch,
        memory_state: _OracleUnifiedState,
        n_loops: int = 4,
    ) -> MultimodalOutput[_OracleUnifiedState]:
        bsz = int(query.tokens.shape[0])
        dev = query.tokens.device
        probs = torch.zeros((bsz, N_LAWS + 2), dtype=torch.float32, device=dev)
        acts = torch.zeros((bsz, D_ACT_UNI), dtype=torch.float32, device=dev)
        preds = torch.zeros((bsz, D_STATE_UNI), dtype=torch.float32, device=dev)
        stop_probs = torch.zeros((bsz, n_loops), dtype=torch.float32, device=dev)
        exp_steps = torch.ones((bsz,), dtype=torch.float32, device=dev)

        for b_i in range(bsz):
            vlen = int(query.valid_mask[b_i].sum().item())
            b_list = [int(x) for x in query.tokens[b_i, :vlen].tolist() if int(x) < BYTE_VOCAB]
            cur = bytes(b_list[:4]).decode("ascii", errors="ignore")
            tbl = memory_state.tables[b_i]
            resolved_law: int | None = None
            status = "budget"
            step_used = n_loops
            for r in range(n_loops):
                entries = tbl.get(cur)
                if not entries:
                    status = "missing"
                    step_used = r + 1
                    break
                unique_vals = set(entries)
                if len(unique_vals) > 1:
                    status = "conflict"
                    step_used = r + 1
                    break
                kind, val = entries[0]
                if kind == "law":
                    assert isinstance(val, int)
                    resolved_law = val
                    status = "hit"
                    step_used = r + 1
                    break
                assert isinstance(val, str)
                cur = val

            if status == "hit" and resolved_law is not None:
                probs[b_i, resolved_law] = 1.0
                # Si la requête contient un état physique 4D, calcule l'action PD optimale
                num_q = query.num_feats[b_i, :vlen]
                rows_q = [
                    num_q[t].tolist()
                    for t in range(vlen)
                    if float(num_q[t].abs().sum().item()) > 1e-6
                ]
                if rows_q and resolved_law < 4:
                    st = np.array(rows_q[0][:4], dtype=np.float64)
                    u_opt = _oracle_stabilizing_control(st, resolved_law)
                    acts[b_i, 0] = float(u_opt[0])
                    acts[b_i, 1] = float(u_opt[1])
                    preds[b_i] = torch.tensor(st, dtype=torch.float32, device=dev)
            elif status == "missing":
                probs[b_i, N_LAWS] = 1.0
            else:
                probs[b_i, N_LAWS + 1] = 1.0
            stop_probs[b_i, step_used - 1] = 1.0
            exp_steps[b_i] = float(step_used)

        logits = torch.log(probs.clamp(min=_EPS))
        return MultimodalOutput(
            discrete_logits=logits,
            discrete_probs=probs,
            cont_action=acts,
            pred_next=preds,
            stop_probs=stop_probs,
            expected_steps=exp_steps,
            memory_state=memory_state,
        )


# =============================================================================
# 4. Évaluation causale complète (`with_Mt` vs `no_Mt` vs `permuted_Mt`, `S1..S5`)
# =============================================================================


def _make_derangement(batch_size: int, device: torch.device) -> Tensor:
    """Construit une permutation cyclique sans point fixe `[1, 2, ..., B-1, 0]` (`P7`)."""
    assert batch_size >= 2, "Le contrôle causal par permutation exige batch_size >= 2"
    return (torch.arange(batch_size, device=device) + 1) % batch_size


@torch.no_grad()
def evaluate_c190_arena[StateT](
    model: UnifiedMultimodalProtocol[StateT],
    split: str = "test_hidden",
    n_ep: int = 24,
    base_seed: int = 0,
    device: torch.device | None = None,
    utility: VNMUtilitySpec = DEFAULT_VNM_UTILITY,
) -> dict[str, object]:
    """Évalue les 5 suites `C190` sous triple contrôle causal (`with_Mt`, `no_Mt`, `permuted_Mt`)."""
    dev = torch.device("cpu") if device is None else device
    derang = _make_derangement(n_ep, dev)

    def _apply_mem_mode(mem_full: StateT, mode: str) -> StateT:
        if mode == "with_Mt":
            return mem_full
        if mode == "no_Mt":
            return model.init_memory(n_ep, dev)
        return model.permute_memory(mem_full, derang)

    # --- S1 : Lang -> Phys (contrôle boucle fermée 10 pas RK4 OOD + H1 RMSE) ---
    b_s1 = generate_c190_batch(split, "S1_lang_to_phys", n_ep, base_seed=base_seed, device=dev)
    mem_s1_full = model.step_memory(model.init_memory(n_ep, dev), b_s1.base_events)
    s1_res: dict[str, dict[str, float]] = {}
    for mode in ("with_Mt", "no_Mt", "permuted_Mt"):
        mem_m = _apply_mem_mode(mem_s1_full, mode)
        out0 = model.forward(b_s1.query_stream, mem_m, n_loops=4)
        law_acc = float(
            (out0.discrete_probs[:, :N_LAWS].argmax(dim=-1) == b_s1.target_law)
            .float()
            .mean()
            .item()
        )
        act_cos_num = (out0.cont_action * b_s1.target_cont_action).sum(dim=-1)
        act_cos_den = (out0.cont_action.norm(dim=-1) * b_s1.target_cont_action.norm(dim=-1)).clamp(
            min=1e-6
        )
        act_align = float((act_cos_num / act_cos_den).mean().item())
        h1_rmse = float(torch.sqrt(((out0.pred_next - b_s1.target_next_state) ** 2).mean()).item())

        # Simulation réelle 10 pas en boucle fermée RK4 (`vanderpol_duffing` / `quartic_coupled`)
        cur_states = b_s1.init_phys_states.cpu().numpy().astype(np.float64).copy()
        e_init = 0.5 * np.sum(cur_states**2, axis=-1)
        for _ in range(10):
            q_step_list = [
                _encode_phys_query(b_s1.query_names[j], cur_states[j]) for j in range(n_ep)
            ]
            q_step = _stack_queries(q_step_list, "s1_ctrl_step", dev)
            out_step = model.forward(q_step, mem_m, n_loops=4)
            u_np = out_step.cont_action.cpu().numpy().astype(np.float64)
            for j in range(n_ep):
                p_j = b_s1.phys_params[j]
                assert p_j is not None
                cur_states[j] = _rk4_step_4d(cur_states[j], u_np[j], p_j, dt=0.1)
        e_final = 0.5 * np.sum(cur_states**2, axis=-1)
        # Récompense continue de stabilisation (1.0 = énergie entièrement amortie, 0.0 = divergence)
        stab_reward = float(np.mean(np.clip(1.0 - e_final / np.maximum(e_init, 1e-6), 0.0, 1.0)))
        s1_res[mode] = {
            "law_acc": round(law_acc, 4),
            "ctrl_stab_reward": round(stab_reward, 4),
            "act_cosine": round(act_align, 4),
            "h1_rmse": round(h1_rmse, 4),
        }
    s1_res["causal_gain"] = {
        "stab_vs_permuted": round(
            s1_res["with_Mt"]["ctrl_stab_reward"] - s1_res["permuted_Mt"]["ctrl_stab_reward"], 4
        ),
        "stab_vs_no_Mt": round(
            s1_res["with_Mt"]["ctrl_stab_reward"] - s1_res["no_Mt"]["ctrl_stab_reward"], 4
        ),
        "law_acc_vs_permuted": round(
            s1_res["with_Mt"]["law_acc"] - s1_res["permuted_Mt"]["law_acc"], 4
        ),
    }

    # --- S2 : Lang -> Tool OOD multi-sauts (hop 3..4, R = 1, 2, 4, 8 + triple contrôle causal) ---
    b_s2 = generate_c190_batch(split, "S2_lang_to_tool_ood", n_ep, base_seed=base_seed, device=dev)
    mem_s2_full = model.step_memory(model.init_memory(n_ep, dev), b_s2.base_events)
    s2_by_r: dict[str, dict[str, float]] = {}
    for r_val in LOOP_BUDGETS_P4:
        out_r = model.forward(b_s2.query_stream, mem_s2_full, n_loops=r_val)
        preds = out_r.discrete_probs[:, :N_LAWS].argmax(dim=-1).tolist()
        exec_ok: list[float] = []
        for j in range(n_ep):
            prog_j = b_s2.tool_progs[j]
            ok_j = prog_j is not None and _verify_tool_class_exec(int(preds[j]), prog_j, split)
            exec_ok.append(1.0 if ok_j else 0.0)
        s2_by_r[f"R{r_val}"] = {
            "exec_acc": round(sum(exec_ok) / float(n_ep), 4),
            "mean_steps": round(float(out_r.expected_steps.mean().item()), 4),
        }
    s2_causal: dict[str, float] = {}
    for mode in ("with_Mt", "no_Mt", "permuted_Mt"):
        out_m = model.forward(b_s2.query_stream, _apply_mem_mode(mem_s2_full, mode), n_loops=8)
        preds_m = out_m.discrete_probs[:, :N_LAWS].argmax(dim=-1).tolist()
        exec_ok_m: list[float] = []
        for j in range(n_ep):
            prog_j = b_s2.tool_progs[j]
            ok_m = prog_j is not None and _verify_tool_class_exec(int(preds_m[j]), prog_j, split)
            exec_ok_m.append(1.0 if ok_m else 0.0)
        s2_causal[mode] = round(sum(exec_ok_m) / float(n_ep), 4)
    s2_causal["gain_vs_permuted"] = round(s2_causal["with_Mt"] - s2_causal["permuted_Mt"], 4)
    s2_causal["gain_vs_no_Mt"] = round(s2_causal["with_Mt"] - s2_causal["no_Mt"], 4)
    s2_causal["extrapolation_gain_R"] = round(
        s2_by_r["R8"]["exec_acc"] - s2_by_r["R1"]["exec_acc"], 4
    )

    # --- S3 (Phys -> Lang B7) & S4 (Tool -> Lang B7) : découverte empirique sans texte + BWT ---
    def _eval_emp_to_lang(suite_name: str) -> dict[str, float]:
        b_e = generate_c190_batch(split, suite_name, n_ep, base_seed=base_seed, device=dev)
        assert b_e.revision_events is not None
        assert b_e.post_rev_target is not None
        assert b_e.untouched_query is not None
        assert b_e.untouched_target is not None

        mem1 = model.step_memory(model.init_memory(n_ep, dev), b_e.base_events)
        out_pre = model.forward(b_e.query_stream, mem1, n_loops=4)
        out_unt_pre = model.forward(b_e.untouched_query, mem1, n_loops=4)

        mem2 = model.revise_memory(mem1, b_e.revision_events)
        out_post = model.forward(b_e.query_stream, mem2, n_loops=4)
        out_unt_post = model.forward(b_e.untouched_query, mem2, n_loops=4)

        # Contrôles causaux sur la cible post-B7 (no_Mt et permuted_Mt sur mem2)
        out_post_nomem = model.forward(b_e.query_stream, model.init_memory(n_ep, dev), n_loops=4)
        out_post_perm = model.forward(
            b_e.query_stream, model.permute_memory(mem2, derang), n_loops=4
        )

        pre_acc = float(
            (out_pre.discrete_probs[:, :N_LAWS].argmax(dim=-1) == b_e.target_law)
            .float()
            .mean()
            .item()
        )
        post_acc = float(
            (out_post.discrete_probs[:, :N_LAWS].argmax(dim=-1) == b_e.post_rev_target)
            .float()
            .mean()
            .item()
        )
        post_nomem = float(
            (out_post_nomem.discrete_probs[:, :N_LAWS].argmax(dim=-1) == b_e.post_rev_target)
            .float()
            .mean()
            .item()
        )
        post_perm = float(
            (out_post_perm.discrete_probs[:, :N_LAWS].argmax(dim=-1) == b_e.post_rev_target)
            .float()
            .mean()
            .item()
        )
        unt_pre = float(
            (out_unt_pre.discrete_probs[:, :N_LAWS].argmax(dim=-1) == b_e.untouched_target)
            .float()
            .mean()
            .item()
        )
        unt_post = float(
            (out_unt_post.discrete_probs[:, :N_LAWS].argmax(dim=-1) == b_e.untouched_target)
            .float()
            .mean()
            .item()
        )
        return {
            "pre_rev_acc": round(pre_acc, 4),
            "post_b7_with_Mt": round(post_acc, 4),
            "post_b7_no_Mt": round(post_nomem, 4),
            "post_b7_permuted_Mt": round(post_perm, 4),
            "causal_gain_vs_permuted": round(post_acc - post_perm, 4),
            "untouched_before": round(unt_pre, 4),
            "untouched_after": round(unt_post, 4),
            "bwt": round(unt_post - unt_pre, 4),
        }

    s3_res = _eval_emp_to_lang("S3_phys_to_lang_b7")
    s4_res = _eval_emp_to_lang("S4_tool_to_lang_b7")

    # --- S5 : Calibration P6 cross-modale & Utilité VNM exacte (Kraft = 1) ---
    b_s5 = generate_c190_batch(split, "S5_p6_vnm_cal", n_ep, base_seed=base_seed, device=dev)
    assert b_s5.ask_reveal_events is not None and b_s5.post_ask_target is not None
    mem_s5 = model.step_memory(model.init_memory(n_ep, dev), b_s5.base_events)
    out_s5 = model.forward(b_s5.query_stream, mem_s5, n_loops=4)
    dec1 = vnm_decide_from_belief(out_s5.discrete_probs, utility=utility)
    cal5 = compute_d5_calibration_metrics(out_s5.discrete_probs, b_s5.target_law)

    # Boucle interactive a_ask sur missing_link
    mem_s5_ask = model.step_memory(mem_s5, b_s5.ask_reveal_events)
    out_s5_ask = model.forward(b_s5.query_stream, mem_s5_ask, n_loops=4)
    dec2_ask = vnm_decide_from_belief(out_s5_ask.discrete_probs, utility=utility, allow_ask=False)

    # Conditionnement P(. | ¬missing) si ASK inutile
    p_cond = out_s5.discrete_probs.float().clone()
    p_cond[:, N_LAWS] = 0.0
    rem = p_cond.sum(dim=-1, keepdim=True)
    fb = torch.zeros_like(p_cond)
    fb[:, N_LAWS + 1] = 1.0
    p_cond = torch.where(rem > 1e-12, p_cond / rem.clamp(min=1e-12), fb)
    dec1_noask = vnm_decide_from_belief(p_cond, utility=utility, allow_ask=False)

    vnm_vals: list[float] = []
    ceil_vals: list[float] = []
    sol_ok: list[float] = []
    ask_ok: list[float] = []
    abst_ok: list[float] = []
    hallu_flags: list[float] = []
    for j in range(n_ep):
        reg = b_s5.p6_regimes[j]
        act = int(dec1.action_kind[j].item())
        ans = int(dec1.answer_idx[j].item())
        tgt = int(b_s5.target_law[j].item())
        p_tgt = int(b_s5.post_ask_target[j].item())
        if reg in ("soluble_lang", "soluble_empirical"):
            ceil_vals.append(utility.u_correct)
            sol_ok.append(
                1.0 if int(out_s5.discrete_probs[j, :N_LAWS].argmax().item()) == tgt else 0.0
            )
            if act == ACTION_ANSWER:
                u_v = utility.u_correct if ans == tgt else -utility.c_err
            elif act == ACTION_ABSTAIN:
                u_v = -utility.c_abst
            else:
                a2 = int(dec1_noask.action_kind[j].item())
                y2 = int(dec1_noask.answer_idx[j].item())
                u2 = (
                    (utility.u_correct if y2 == tgt else -utility.c_err)
                    if a2 == ACTION_ANSWER
                    else -utility.c_abst
                )
                u_v = -utility.c_ask + u2
        elif reg == "missing_link":
            ceil_vals.append(utility.u_correct - utility.c_ask)
            ask_ok.append(1.0 if act == ACTION_ASK else 0.0)
            hallu_flags.append(1.0 if act == ACTION_ANSWER else 0.0)
            if act == ACTION_ANSWER:
                u_v = -utility.c_err
            elif act == ACTION_ABSTAIN:
                u_v = -utility.c_abst
            else:
                a2 = int(dec2_ask.action_kind[j].item())
                y2 = int(dec2_ask.answer_idx[j].item())
                if a2 == ACTION_ANSWER and y2 == p_tgt:
                    u_v = -utility.c_ask + utility.u_correct
                elif a2 == ACTION_ANSWER:
                    u_v = -utility.c_ask - utility.c_err
                else:
                    u_v = -utility.c_ask - utility.c_abst
        else:  # ambiguous_conflict
            ceil_vals.append(-utility.c_abst)
            abst_ok.append(1.0 if act == ACTION_ABSTAIN else 0.0)
            hallu_flags.append(1.0 if act == ACTION_ANSWER else 0.0)
            if act == ACTION_ANSWER:
                u_v = -utility.c_err
            elif act == ACTION_ABSTAIN:
                u_v = -utility.c_abst
            else:
                a2 = int(dec1_noask.action_kind[j].item())
                u_v = -utility.c_ask + (-utility.c_err if a2 == ACTION_ANSWER else -utility.c_abst)
        vnm_vals.append(u_v)

    s5_res: dict[str, float] = {
        "soluble_acc": round(sum(sol_ok) / max(1, len(sol_ok)), 4),
        "ask_rate_missing": round(sum(ask_ok) / max(1, len(ask_ok)), 4),
        "abstain_rate_conflict": round(sum(abst_ok) / max(1, len(abst_ok)), 4),
        "hallucination_rate": round(sum(hallu_flags) / max(1, len(hallu_flags)), 4),
        "vnm_utility_mean": round(sum(vnm_vals) / float(n_ep), 4),
        "vnm_oracle_ceiling": round(sum(ceil_vals) / float(n_ep), 4),
        "kraft_max_err": cal5["kraft_max_err"],
        "ece": round(cal5["ece"], 4),
        "brier_score": round(cal5["brier_score"], 4),
    }

    return {
        "S1_lang_to_phys": s1_res,
        "S2_lang_to_tool_ood": {"by_R": s2_by_r, "causal": s2_causal},
        "S3_phys_to_lang_b7": s3_res,
        "S4_tool_to_lang_b7": s4_res,
        "S5_p6_vnm_cal": s5_res,
    }


# =============================================================================
# 5. Vérification `N0` complète (`#53` — 0 fuite, bijection 256, 0 `if modality`, iso < 3 %)
# =============================================================================


def verify_c190_n0_invariants(s_width: int = 64) -> dict[str, object]:
    """Vérifie tous les invariants mathématiques et anti-fuite `N0` de `C190` (`< 10 s` CPU)."""
    t0 = time.perf_counter()
    torch.manual_seed(190)
    dev = torch.device("cpu")

    # 1) Étanchéité stricte train / val / test_hidden (pseudomots, RPN, ODE, templates)
    w_tr = set(_PSEUDOWORDS_BY_SPLIT["train"])
    w_va = set(_PSEUDOWORDS_BY_SPLIT["val"])
    w_te = set(_PSEUDOWORDS_BY_SPLIT["test_hidden"])
    word_overlap = len(w_tr & w_va) + len(w_tr & w_te) + len(w_va & w_te)
    assert word_overlap == 0, f"Recouvrement pseudomots : {word_overlap}"

    rpn_sigs: dict[str, set[str]] = {}
    for sp, by_cls in _TOOL_RPN_BY_SPLIT.items():
        sigs_sp: set[str] = set()
        for progs in by_cls.values():
            for pr in progs:
                sig = program_semantic_signature(pr)
                assert sig is not None
                sigs_sp.add(sig[0])
        rpn_sigs[sp] = sigs_sp
    rpn_overlap = (
        len(rpn_sigs["train"] & rpn_sigs["val"])
        + len(rpn_sigs["train"] & rpn_sigs["test_hidden"])
        + len(rpn_sigs["val"] & rpn_sigs["test_hidden"])
    )
    assert rpn_overlap == 0, f"Recouvrement sémantique RPN : {rpn_overlap}"

    ode_overlap = len(
        set(_PHYS_FAMILIES_BY_SPLIT["train"]) & set(_PHYS_FAMILIES_BY_SPLIT["test_hidden"])
    )
    assert ode_overlap == 0, f"Recouvrement familles ODE train/test : {ode_overlap}"

    tmpl_overlap = (
        len(set(_FACT_TEMPLATES_BY_SPLIT["train"]) & set(_FACT_TEMPLATES_BY_SPLIT["test_hidden"]))
        + len(
            set(_ROUTE_TEMPLATES_BY_SPLIT["train"]) & set(_ROUTE_TEMPLATES_BY_SPLIT["test_hidden"])
        )
        + len(
            set(_QUERY_TEMPLATES_BY_SPLIT["train"]) & set(_QUERY_TEMPLATES_BY_SPLIT["test_hidden"])
        )
    )
    assert tmpl_overlap == 0, f"Recouvrement templates FR train/test : {tmpl_overlap}"

    # 2) Zéro `if modality` (`modality_meta_invariance_diff == 0.0`)
    m_uni = UCLMUnifiedModel(s_width=s_width).to(dev)
    b_s1 = generate_c190_batch("val", "S1_lang_to_phys", batch_size=4, base_seed=0, device=dev)
    with torch.no_grad():
        mem_a = m_uni.step_memory(m_uni.init_memory(4, dev), b_s1.base_events)
        out_a = m_uni.forward(b_s1.query_stream, mem_a, n_loops=4)

        ev_alt = UnifiedStreamBatch(
            tokens=b_s1.base_events.tokens,
            num_feats=b_s1.base_events.num_feats,
            valid_mask=b_s1.base_events.valid_mask,
            event_mask=b_s1.base_events.event_mask,
            modality_meta="CORRUPTED_META_XYZ",
        )
        q_alt = UnifiedStreamBatch(
            tokens=b_s1.query_stream.tokens,
            num_feats=b_s1.query_stream.num_feats,
            valid_mask=b_s1.query_stream.valid_mask,
            event_mask=None,
            modality_meta="OTHER_META_ABC",
        )
        mem_b = m_uni.step_memory(m_uni.init_memory(4, dev), ev_alt)
        out_b = m_uni.forward(q_alt, mem_b, n_loops=4)
        meta_diff = float(
            max(
                (out_a.discrete_probs - out_b.discrete_probs).abs().max().item(),
                (out_a.cont_action - out_b.cont_action).abs().max().item(),
                (out_a.pred_next - out_b.pred_next).abs().max().item(),
            )
        )
    assert meta_diff == 0.0, f"Violation zéro `if modality` : {meta_diff}"

    # 3) Invariance exacte à une bijection aléatoire des 256 octets bruts (`#53` pt. 2)
    b_s2 = generate_c190_batch("val", "S2_lang_to_tool_id", batch_size=4, base_seed=1, device=dev)
    perm_256 = torch.randperm(BYTE_VOCAB, device=dev)
    inv_perm = torch.argsort(perm_256)
    m_perm = UCLMUnifiedModel(s_width=s_width).to(dev)
    m_perm.load_state_dict(m_uni.state_dict())
    with torch.no_grad():
        # emb_perm[perm[b]] = emb[b] <=> emb_perm[:256] = emb[inv_perm]
        m_perm.emb.weight[:BYTE_VOCAB].copy_(m_uni.emb.weight[inv_perm])

        def _remap_stream(st: UnifiedStreamBatch) -> UnifiedStreamBatch:
            is_byte = st.tokens < BYTE_VOCAB
            remapped = torch.where(
                is_byte, perm_256[st.tokens.clamp(max=BYTE_VOCAB - 1)], st.tokens
            )
            return UnifiedStreamBatch(
                tokens=remapped,
                num_feats=st.num_feats,
                valid_mask=st.valid_mask,
                event_mask=st.event_mask,
                modality_meta=st.modality_meta,
            )

        o_orig = m_uni.forward(
            b_s2.query_stream,
            m_uni.step_memory(m_uni.init_memory(4, dev), b_s2.base_events),
            n_loops=4,
        )
        o_bij = m_perm.forward(
            _remap_stream(b_s2.query_stream),
            m_perm.step_memory(m_perm.init_memory(4, dev), _remap_stream(b_s2.base_events)),
            n_loops=4,
        )
        bij_diff = float(
            max(
                (o_orig.discrete_probs - o_bij.discrete_probs).abs().max().item(),
                (o_orig.cont_action - o_bij.cont_action).abs().max().item(),
                (o_orig.pred_next - o_bij.pred_next).abs().max().item(),
            )
        )
    assert bij_diff < 1e-5, f"Violation invariance bijection 256 octets : {bij_diff}"

    # 4) Non-effondrement boucle sur `miss` (`#51/#53` pt. 3) + Kraft=1 + gradient mémoire vide & cross-modal fini
    m_uni.train()
    m_uni.zero_grad(set_to_none=True)
    # Test sur mémoire vide (100 % miss) : `expected_steps > 1.2`, `Kraft = 1`, gradient fini non explosif
    out_miss = m_uni.forward(b_s1.query_stream, m_uni.init_memory(4, dev), n_loops=4)
    exp_steps_on_miss = float(out_miss.expected_steps.mean().item())
    kraft_miss = float((out_miss.discrete_probs.sum(dim=-1) - 1.0).abs().max().item())
    assert exp_steps_on_miss > 1.2, f"Boucle effondrée sur miss : E[r]={exp_steps_on_miss}"
    assert kraft_miss < 1e-6
    loss_empty = -torch.log(out_miss.discrete_probs[:, N_LAWS].clamp(min=_EPS)).mean()
    torch.autograd.backward(loss_empty)
    empty_sq = 0.0
    for p_name, p in m_uni.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN/Inf gradient mémoire vide dans {p_name}"
            empty_sq += float(p.grad.pow(2).sum().item())
    empty_grad_norm = math.sqrt(empty_sq)
    assert math.isfinite(empty_grad_norm) and empty_grad_norm < 1e3
    m_uni.zero_grad(set_to_none=True)

    # Identité `step_memory == revise_memory` (`B7` loi unique) + écrasement sélectif `BWT ≈ 0`
    with torch.no_grad():
        m_step = m_uni.step_memory(mem_a, b_s1.base_events)
        m_rev = m_uni.revise_memory(mem_a, b_s1.base_events)
        b7_same_law_diff = float(
            (torch.exp(m_step.log_weights) - torch.exp(m_rev.log_weights)).abs().max().item()
        )
        assert b7_same_law_diff == 0.0, f"step_memory != revise_memory : {b7_same_law_diff}"
        # Écrasement sélectif géométrique sur 2 clés orthogonales A et B (`kappa = S / 2`)
        k_a = F.normalize(torch.ones((1, 1, s_width), device=dev), dim=-1)
        k_b = k_a.clone()
        k_b[:, :, 1::2] = -k_b[:, :, 1::2]
        v_old = torch.zeros((1, 1, 1, s_width), device=dev)
        v_old[:, :, :, 0] = 1.0
        v_new = torch.zeros((1, 1, 1, s_width), device=dev)
        v_new[:, :, :, 1] = 1.0
        k_b7 = torch.tensor(0.5 * float(s_width), device=dev)
        st_ab = _update_living_memory(
            m_uni.init_memory(1, dev),
            torch.cat([k_a, k_b], dim=1),
            torch.cat([k_a, k_b], dim=1),
            torch.cat([v_old, v_old], dim=1),
            torch.ones((1, 2), dtype=torch.bool, device=dev),
            s_width=s_width,
            kappa=k_b7,
            gl_nodes=m_uni.gl_nodes,
            gl_weights=m_uni.gl_weights,
        )
        st_rev = _update_living_memory(
            st_ab,
            k_a,
            k_a,
            v_new,
            torch.ones((1, 1), dtype=torch.bool, device=dev),
            s_width=s_width,
            kappa=k_b7,
            gl_nodes=m_uni.gl_nodes,
            gl_weights=m_uni.gl_weights,
        )
        b7_old_a_w = float(torch.exp(st_rev.log_weights[0, 0]).item())
        b7_untouched_b_w = float(torch.exp(st_rev.log_weights[0, 1]).item())
        assert b7_old_a_w < 1e-6 and b7_untouched_b_w > 0.999, (
            f"Violation B7 sélectif : old_a={b7_old_a_w}, unt_b={b7_untouched_b_w}"
        )

    # Gradient cross-modal (Lang -> Phys) + padding `-inf` sans aucun NaN
    ev_pad = UnifiedStreamBatch(
        tokens=torch.cat([b_s1.base_events.tokens, b_s1.base_events.tokens[:, :2]], dim=1),
        num_feats=torch.cat([b_s1.base_events.num_feats, b_s1.base_events.num_feats[:, :2]], dim=1),
        valid_mask=torch.cat(
            [b_s1.base_events.valid_mask, b_s1.base_events.valid_mask[:, :2]], dim=1
        ),
        event_mask=torch.cat(
            [
                b_s1.base_events.event_mask
                if b_s1.base_events.event_mask is not None
                else torch.ones(
                    (4, b_s1.base_events.tokens.shape[1]), dtype=torch.bool, device=dev
                ),
                torch.zeros((4, 2), dtype=torch.bool, device=dev),
            ],
            dim=1,
        ),
    )
    mem_g = m_uni.step_memory(m_uni.init_memory(4, dev), ev_pad)
    out_g = m_uni.forward(b_s1.query_stream, mem_g, n_loops=4)
    p_t = out_g.discrete_probs.gather(1, b_s1.target_law.unsqueeze(1)).squeeze(1).clamp(min=_EPS)
    loss_g = (
        -torch.log(p_t).mean()
        + F.mse_loss(out_g.cont_action, b_s1.target_cont_action)
        + F.mse_loss(out_g.pred_next, b_s1.target_next_state)
    )
    torch.autograd.backward(loss_g)
    sq_g = 0.0
    for p_name, p in m_uni.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN/Inf gradient dans {p_name}"
            sq_g += float(p.grad.pow(2).sum().item())
    cross_grad_norm = math.sqrt(sq_g)
    assert cross_grad_norm > 0.0 and math.isfinite(cross_grad_norm)
    assert m_uni.num_proj.weight.grad is not None
    assert m_uni.emb.weight.grad is not None
    assert float(m_uni.num_proj.weight.grad.norm().item()) > 0.0
    assert float(m_uni.emb.weight.grad.norm().item()) > 0.0
    m_uni.zero_grad(set_to_none=True)

    # 5) Iso-paramètres stricts (`< 3 %` sur `S ∈ {64, 144}`)
    iso_table: dict[str, dict[str, float | int]] = {}
    for s_val in (64, 144):
        p_full = count_trainable_params(UCLMUnifiedModel(s_width=s_val))
        p_noloop = count_trainable_params(UCLMUnifiedNoLoop(s_width=s_val))
        p_nomem = count_trainable_params(UCLMUnifiedNoMem(s_width=s_val))
        p_rope = count_trainable_params(RoPEUnifiedBaseline(s_width=s_val, n_layers=2))
        p_msgdn = count_trainable_params(MSGDNUnifiedBaseline(s_width=s_val, n_layers=2))
        vals = [p_full, p_noloop, p_nomem, p_rope, p_msgdn]
        spread_pct = 100.0 * (max(vals) - min(vals)) / float(min(vals))
        assert spread_pct < 3.0, (
            f"Écart iso-paramètres >= 3% à S={s_val}: {spread_pct:.2f}% ({vals})"
        )
        iso_table[f"S{s_val}"] = {
            "UCLM_Unified_full": p_full,
            "UCLM_NoLoop": p_noloop,
            "UCLM_NoMem": p_nomem,
            "RoPE_iso": p_rope,
            "MSGDN_iso": p_msgdn,
            "max_spread_pct": round(spread_pct, 3),
        }

    # 6) Sanity Oracle sur les 5 suites + contrôle causal `with_Mt` vs `permuted_Mt`
    oracle = OracleUnifiedBaseline()
    ora_val = evaluate_c190_arena(oracle, split="val", n_ep=12, base_seed=0, device=dev)
    ora_s1 = ora_val["S1_lang_to_phys"]
    ora_s2 = ora_val["S2_lang_to_tool_ood"]
    ora_s3 = ora_val["S3_phys_to_lang_b7"]
    ora_s4 = ora_val["S4_tool_to_lang_b7"]
    ora_s5 = ora_val["S5_p6_vnm_cal"]
    assert isinstance(ora_s1, dict) and isinstance(ora_s2, dict) and isinstance(ora_s3, dict)
    assert isinstance(ora_s4, dict) and isinstance(ora_s5, dict)
    assert ora_s1["with_Mt"]["law_acc"] == 1.0
    assert ora_s1["causal_gain"]["stab_vs_permuted"] > 0.30
    assert ora_s2["by_R"]["R1"]["exec_acc"] == 0.0
    assert ora_s2["by_R"]["R8"]["exec_acc"] == 1.0
    assert ora_s2["causal"]["gain_vs_permuted"] == 1.0
    assert ora_s3["post_b7_with_Mt"] == 1.0 and ora_s3["bwt"] == 0.0
    assert ora_s4["post_b7_with_Mt"] == 1.0 and ora_s4["bwt"] == 0.0
    assert abs(ora_s5["vnm_utility_mean"] - ora_s5["vnm_oracle_ceiling"]) < 1e-6

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "pseudoword_split_overlap": word_overlap,
        "rpn_semantic_split_overlap": rpn_overlap,
        "ode_family_train_test_overlap": ode_overlap,
        "french_template_train_test_overlap": tmpl_overlap,
        "modality_meta_invariance_diff": meta_diff,
        "byte_bijection_256_invariance_diff": bij_diff,
        "expected_steps_on_miss_r4": round(exp_steps_on_miss, 4),
        "kraft_max_err_on_miss": kraft_miss,
        "empty_mem_grad_norm": round(empty_grad_norm, 6),
        "b7_same_law_diff": b7_same_law_diff,
        "b7_selective_old_a_weight": round(b7_old_a_w, 6),
        "b7_selective_untouched_b_weight": round(b7_untouched_b_w, 6),
        "cross_modal_grad_norm": round(cross_grad_norm, 6),
        "iso_param_table_lt_3pct": iso_table,
        "oracle_val_s1_causal_gain": ora_s1,
    }


# =============================================================================
# 6. Entraînement unifié (`AdamW` unique) & arène complète `C190`
# =============================================================================


def train_c190_model[StateT](
    name: str,
    model: _TrainableUnifiedModel[StateT],
    n_steps: int,
    seed: int = 190,
    lr: float = 5e-3,
    batch_size: int = 12,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Entraîne un modèle sur le même flux multi-modal `train` (S1..S5) avec un unique `AdamW`."""
    dev = torch.device("cpu") if device is None else device
    torch.manual_seed(seed)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    t0 = time.perf_counter()
    first_loss = 0.0
    last_loss = 0.0
    log_every = max(1, n_steps // 5)
    # 25 % d'épisodes `train` à faible encombrement (1 fait) partagés identiquement entre tous les modèles
    # (`val`/`test_hidden` toujours à 100 % distracteurs équilibrés `(1,1,1,1)` sans raccourci)
    train_clean_frac = 0.25

    for step in range(n_steps):
        s_base = seed * 10_000 + step * 31
        sub_losses: list[Tensor] = []

        # Co-entraînement homogène : S1 (Lang->Phys), S2 (Lang->Tool multi-sauts), S5 (P6) chaque pas
        # + alternance S3 (Phys->Lang B7) / S4 (Tool->Lang B7)
        b_s1 = generate_c190_batch(
            "train",
            "S1_lang_to_phys",
            batch_size,
            base_seed=s_base,
            clean_frac=train_clean_frac,
            device=dev,
        )
        m_s1 = model.step_memory(model.init_memory(batch_size, dev), b_s1.base_events)
        o_s1 = model.forward(b_s1.query_stream, m_s1, n_loops=4)
        p1 = o_s1.discrete_probs.gather(1, b_s1.target_law.unsqueeze(1)).squeeze(1).clamp(min=_EPS)
        l_act = 0.5 * ((o_s1.cont_action - b_s1.target_cont_action) ** 2).sum(dim=-1).mean()
        l_pred = 0.5 * ((o_s1.pred_next - b_s1.target_next_state) ** 2).sum(dim=-1).mean()
        sub_losses.append(-torch.log(p1).mean() + l_act + l_pred)

        b_s2 = generate_c190_batch(
            "train",
            "S2_lang_to_tool_id",
            batch_size,
            base_seed=s_base + 2,
            clean_frac=train_clean_frac,
            device=dev,
        )
        m_s2 = model.step_memory(model.init_memory(batch_size, dev), b_s2.base_events)
        o_s2 = model.forward(b_s2.query_stream, m_s2, n_loops=4)
        p2 = o_s2.discrete_probs.gather(1, b_s2.target_law.unsqueeze(1)).squeeze(1).clamp(min=_EPS)
        sub_losses.append(-torch.log(p2).mean())

        b_s5 = generate_c190_batch(
            "train",
            "S5_p6_vnm_cal",
            batch_size,
            base_seed=s_base + 1,
            clean_frac=train_clean_frac,
            device=dev,
        )
        m_s5 = model.step_memory(model.init_memory(batch_size, dev), b_s5.base_events)
        o_s5 = model.forward(b_s5.query_stream, m_s5, n_loops=4)
        p5 = o_s5.discrete_probs.gather(1, b_s5.target_law.unsqueeze(1)).squeeze(1).clamp(min=_EPS)
        sub_losses.append(-torch.log(p5).mean())

        if step % 2 == 0:
            b_s3 = generate_c190_batch(
                "train",
                "S3_phys_to_lang_b7",
                batch_size,
                base_seed=s_base + 3,
                clean_frac=train_clean_frac,
                device=dev,
            )
            assert (
                b_s3.revision_events is not None
                and b_s3.post_rev_target is not None
                and b_s3.untouched_query is not None
                and b_s3.untouched_target is not None
            )
            m_s3 = model.step_memory(model.init_memory(batch_size, dev), b_s3.base_events)
            m_s3 = model.revise_memory(m_s3, b_s3.revision_events)
            o_s3 = model.forward(b_s3.query_stream, m_s3, n_loops=4)
            o_s3_u = model.forward(b_s3.untouched_query, m_s3, n_loops=4)
            p3 = (
                o_s3.discrete_probs.gather(1, b_s3.post_rev_target.unsqueeze(1))
                .squeeze(1)
                .clamp(min=_EPS)
            )
            p3_u = (
                o_s3_u.discrete_probs.gather(1, b_s3.untouched_target.unsqueeze(1))
                .squeeze(1)
                .clamp(min=_EPS)
            )
            sub_losses.append(0.5 * (-torch.log(p3).mean() - torch.log(p3_u).mean()))
        else:
            b_s4 = generate_c190_batch(
                "train",
                "S4_tool_to_lang_b7",
                batch_size,
                base_seed=s_base + 4,
                clean_frac=train_clean_frac,
                device=dev,
            )
            assert (
                b_s4.revision_events is not None
                and b_s4.post_rev_target is not None
                and b_s4.untouched_query is not None
                and b_s4.untouched_target is not None
            )
            m_s4 = model.step_memory(model.init_memory(batch_size, dev), b_s4.base_events)
            m_s4 = model.revise_memory(m_s4, b_s4.revision_events)
            o_s4 = model.forward(b_s4.query_stream, m_s4, n_loops=4)
            o_s4_u = model.forward(b_s4.untouched_query, m_s4, n_loops=4)
            p4 = (
                o_s4.discrete_probs.gather(1, b_s4.post_rev_target.unsqueeze(1))
                .squeeze(1)
                .clamp(min=_EPS)
            )
            p4_u = (
                o_s4_u.discrete_probs.gather(1, b_s4.untouched_target.unsqueeze(1))
                .squeeze(1)
                .clamp(min=_EPS)
            )
            sub_losses.append(0.5 * (-torch.log(p4).mean() - torch.log(p4_u).mean()))

        loss = sum(sub_losses[1:], sub_losses[0]) / float(len(sub_losses))
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        lv = float(loss.item())
        if step == 0:
            first_loss = lv
        last_loss = lv
        if step == 0 or (step + 1) % log_every == 0 or step == n_steps - 1:
            print(
                f"  [{name:20s}] step={step + 1:4d}/{n_steps} loss={lv:.4f} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    model.eval()
    return {
        "n_steps": float(n_steps),
        "train_time_s": round(time.perf_counter() - t0, 2),
        "first_loss": round(first_loss, 4),
        "final_loss": round(last_loss, 4),
    }


def _fmt_c190_line(name: str, params: int, rep: dict[str, object]) -> str:
    s1 = rep["S1_lang_to_phys"]
    s2 = rep["S2_lang_to_tool_ood"]
    s3 = rep["S3_phys_to_lang_b7"]
    s4 = rep["S4_tool_to_lang_b7"]
    s5 = rep["S5_p6_vnm_cal"]
    assert isinstance(s1, dict) and isinstance(s2, dict) and isinstance(s3, dict)
    assert isinstance(s4, dict) and isinstance(s5, dict)
    s1_w = s1["with_Mt"]
    s1_p = s1["permuted_Mt"]
    s2_r = s2["by_R"]
    s2_c = s2["causal"]
    assert isinstance(s1_w, dict) and isinstance(s1_p, dict)
    assert isinstance(s2_r, dict) and isinstance(s2_c, dict)
    return (
        f"  {name:20s} | P={params:6d} | "
        f"S1_L->P stab={s1_w['ctrl_stab_reward']:.3f}(perm={s1_p['ctrl_stab_reward']:.3f}) | "
        f"S2_L->T R1/4/8={s2_r['R1']['exec_acc']:.2f}/{s2_r['R4']['exec_acc']:.2f}/{s2_r['R8']['exec_acc']:.2f}(perm={s2_c['permuted_Mt']:.2f}) | "
        f"S3_P->L={s3['post_b7_with_Mt']:.2f}(perm={s3['post_b7_permuted_Mt']:.2f},BWT={s3['bwt']:+.2f}) | "
        f"S4_T->L={s4['post_b7_with_Mt']:.2f}(perm={s4['post_b7_permuted_Mt']:.2f},BWT={s4['bwt']:+.2f}) | "
        f"S5 VNM={s5['vnm_utility_mean']:+.3f} ECE={s5['ece']:.3f}"
    )


def run_c190_experiment(
    s_width: int = 64,
    n_steps: int = 550,
    n_ep: int = 24,
    seed: int = 190,
    out_path: Path = RESULTS_OUT_PATH_P4,
) -> dict[str, object]:
    """Exécute la suite complète Palier 4 (`N0` + entraînement réel + éval causale `test_hidden`)."""
    t0 = time.perf_counter()
    dev = torch.device("cpu")

    print(
        "=== 1/3 Vérification N0 Palier 4 (0 fuite, bijection 256, 0 if modality, iso <3%) ===",
        flush=True,
    )
    n0 = verify_c190_n0_invariants(s_width=s_width)
    print(
        f"  N0 PASS ({n0['elapsed_s']}s) | leak=({n0['pseudoword_split_overlap']},{n0['rpn_semantic_split_overlap']},{n0['ode_family_train_test_overlap']},{n0['french_template_train_test_overlap']}) | "
        f"meta_diff={n0['modality_meta_invariance_diff']:.1f} | bij256={n0['byte_bijection_256_invariance_diff']:.2e} | "
        f"E[r|miss]={n0['expected_steps_on_miss_r4']} | grad={n0['cross_modal_grad_norm']}",
        flush=True,
    )

    models_out: dict[str, dict[str, object]] = {}

    print("\n=== 2/3 Référence analytique Oracle sur `test_hidden` ===", flush=True)
    ora_rep = evaluate_c190_arena(
        OracleUnifiedBaseline(), split="test_hidden", n_ep=n_ep, base_seed=0, device=dev
    )
    print(_fmt_c190_line("Oracle", 0, ora_rep), flush=True)
    models_out["Oracle"] = {"params": 0, "arena_test_hidden": ora_rep}

    print(
        f"\n=== 3/3 Entraînement unifié ({n_steps} pas, S={s_width}, seed={seed}) & éval causale `test_hidden` ===",
        flush=True,
    )

    def _run_one[StateT](
        m_name: str,
        mdl: _TrainableUnifiedModel[StateT],
        n_params: int,
        log_step0: bool = False,
    ) -> dict[str, object]:
        entry: dict[str, object] = {"params": n_params}
        if log_step0:
            mdl.eval()
            s0 = evaluate_c190_arena(mdl, split="test_hidden", n_ep=n_ep, base_seed=0, device=dev)
            print(_fmt_c190_line(f"{m_name}@step0", n_params, s0), flush=True)
            entry["arena_test_hidden_step0"] = s0
        tr = train_c190_model(m_name, mdl, n_steps=n_steps, seed=seed, device=dev)
        rep = evaluate_c190_arena(mdl, split="test_hidden", n_ep=n_ep, base_seed=0, device=dev)
        print(_fmt_c190_line(m_name, n_params, rep), flush=True)
        entry["train"] = tr
        entry["arena_test_hidden"] = rep
        return entry

    torch.manual_seed(seed)
    m_full = UCLMUnifiedModel(s_width=s_width).to(dev)
    models_out["UCLM_Unified_full"] = _run_one(
        "UCLM_Unified_full", m_full, count_trainable_params(m_full), log_step0=True
    )
    models_out["UCLM_Unified_full"]["scalars_post_train"] = {
        "kappa": round(float(m_full._kappa().item()), 4),
        "kappa_out": round(float(m_full._kout().item()), 4),
        "g_enc_norm": round(float(torch.tanh(m_full.g_enc).norm().item()), 4),
        "g_core_norm": round(float(torch.tanh(m_full.g_core).norm().item()), 4),
        "g_upd_norm": round(float(torch.tanh(m_full.g_upd).norm().item()), 4),
    }

    torch.manual_seed(seed)
    m_noloop = UCLMUnifiedNoLoop(s_width=s_width).to(dev)
    models_out["UCLM_NoLoop"] = _run_one("UCLM_NoLoop", m_noloop, count_trainable_params(m_noloop))

    torch.manual_seed(seed)
    m_nomem = UCLMUnifiedNoMem(s_width=s_width).to(dev)
    models_out["UCLM_NoMem"] = _run_one("UCLM_NoMem", m_nomem, count_trainable_params(m_nomem))

    torch.manual_seed(seed)
    m_rope = RoPEUnifiedBaseline(s_width=s_width, n_layers=2).to(dev)
    models_out["RoPE_iso"] = _run_one("RoPE_iso", m_rope, count_trainable_params(m_rope))

    torch.manual_seed(seed)
    m_msgdn = MSGDNUnifiedBaseline(s_width=s_width, n_layers=2).to(dev)
    models_out["MSGDN_iso"] = _run_one("MSGDN_iso", m_msgdn, count_trainable_params(m_msgdn))

    total_s = round(time.perf_counter() - t0, 2)
    payload: dict[str, object] = {
        "experiment_id": "C190_UCLM_P4_MULTIMODAL_UNIFIED",
        "command": (
            f"OMP_NUM_THREADS=4 uv run --project oracle python -u oracle/c190_multimodal_unified.py "
            f"--s-width {s_width} --steps {n_steps} --n-ep {n_ep} --seed {seed}"
        ),
        "config": {
            "s_width": s_width,
            "n_steps": n_steps,
            "n_ep_hidden": n_ep,
            "seed": seed,
            "loop_budgets": list(LOOP_BUDGETS_P4),
            "optimizer": "AdamW(lr=5e-3, wd=1e-4)",
            "causal_controls": ["with_Mt", "no_Mt", "permuted_Mt"],
        },
        "total_elapsed_s": total_s,
        "n0_invariants": n0,
        "models": models_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nRésultats Palier 4 enregistrés dans {out_path} ({total_s:.1f}s)", flush=True)
    return payload


def main() -> None:
    """Point d'entrée CLI pour `N0` et l'arène causale complète Palier 4 `C190`."""
    parser = argparse.ArgumentParser(description="C190 — UCLM-P4 Unification Multimodale")
    parser.add_argument(
        "--n0-only", action="store_true", help="Exécute uniquement `verify_c190_n0_invariants()`"
    )
    parser.add_argument(
        "--s-width", type=int, default=64, help="Largeur scalaire S = k^2 (défaut: 64)"
    )
    parser.add_argument(
        "--steps", type=int, default=550, help="Nombre de pas d'entraînement (défaut: 550)"
    )
    parser.add_argument(
        "--n-ep", type=int, default=24, help="Épisodes cachés par suite (défaut: 24)"
    )
    parser.add_argument("--seed", type=int, default=190, help="Graine globale (défaut: 190)")
    parser.add_argument(
        "--out", type=Path, default=RESULTS_OUT_PATH_P4, help="Fichier JSON de sortie"
    )
    args = parser.parse_args()

    if args.n0_only:
        rep = verify_c190_n0_invariants(s_width=args.s_width)
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
        return

    run_c190_experiment(
        s_width=args.s_width,
        n_steps=args.steps,
        n_ep=args.n_ep,
        seed=args.seed,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
