r"""C188 — Banc dynamique caché `UCLM` Palier 2 (Auto-apprentissage RLVR × `M_t` × Physique `D4`).

Banc anti-benchmax (`AGENTS.md` #4) sans aucune donnée humaine : génère à la volée des lois
cachées exécutables (AST RPN) et des systèmes dynamiques continus non linéaires couplés 4D (RK4),
évalués par un vérificateur/simulateur déterministe sur partitions `train` / `val` / `test_hidden`
cryptographiquement et sémantiquement disjointes.

Unification stricte `D4` (zéro branche `if domain == "physics"` dans les modèles) :
- Entrée unique `UnifiedObsBatch` (`tokens [B, T]`, `num_feats [B, T, 4]`, `valid_mask [B, T]`)
  compatible avec l'encodage $e_t = E[\text{tok}_t] + W_{\text{num}}\operatorname{asinh}(x_{\text{num},t})$.
- Protocole commun `RLVRAgentProtocol[StateT]` (`init_memory`, `store_verified`,
  `update_slot_evidence`, `act`) + sortie `RLVRAction` (`Kraft = 1`, `log_prob` exact pour GRPO,
  prédiction dense `pred_next` à chaque pas `AGENTS.md` #2).
- Deux régimes vérifiables + contrôles causaux obligatoires (`#20`) :
  1. **`ast_exec`** : lois atomiques (amorce aléatoire `> 0` sans professeur), lois composées
     `f∘g` (ID) et `f∘g∘h` (OOD, `< 0,10` sans `M_t`), transfert 0-shot `M_t` plein vs vide à
     poids gelés, et sous-suite **`ast_decoy_b7`** (leurre passant les 2 entrées initiales mais
     falsifié par sonde active `P10` → révision bayésienne `B7` + `BWT ≈ 0`).
  2. **`phys_ctrl`** : oscillateurs non linéaires couplés 4D RK4 (train `pendulum`/`duffing` →
     test OOD `vanderpol_duffing`/`quartic_coupled`), équilibre initial exigeant une sonde active
     `P10`, bascule cachée `A → B → A` (`B7` sans tag + rétention `BWT`), récompense continue
     graduée dans `(0, 1]` + `H1` RMSE.
  3. **Contrôle causal du vérificateur** : `verifier_mode ∈ {"exact", "permuted", "none"}`.
- Témoins réels (0 mock, iso-paramètres `RoPE`/`MS-GDN`) :
  `RandomExplorationBaseline`, `PureSearchBaseline(use_lemma_memory=False/True)`,
  `RoPERLVRBaseline` (`c71`), `MSGDNRLVRBaseline` (`c185`), `PBDRContPhysicsBaseline` (`c186`),
  `OracleRLVRBaseline`.

Vérification smoke intégrée & export du contrat JSON :
    uv run --project oracle python -u oracle/c188_rlvr_bench.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Iterator, Sequence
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
from oracle.c186_pbdr_cont_rls import MahalanobisBayesianRLS

# =============================================================================
# 1. Vocabulaire unifié P2, constantes D4 et contrats de données (zéro Any)
# =============================================================================

PAD_TOK = 0
END_TOK = 1
VAR_X_TOK = 2
OP_ADD = 3
OP_SUB = 4
OP_MUL = 5
OP_MOD = 6
OP_ABS = 7
OP_NEG = 8
OP_MAX = 9
OP_MIN = 10
OP_IF_POS = 11
OP_IF_EVEN = 12

CONST_OFFSET = 13  # 16 constantes entières {-7, ..., +8} -> jetons 13..28
CONST_MIN = -7
CONST_MAX = 8
LEMMA_OFFSET = 29  # 16 slots de lemmes dynamiques CALL_LEMMA_0..15 -> jetons 29..44
MAX_LEMMAS = 16
CALL_MEM_TOK = 45  # Pointeur abstrait résolu via mem_slot_ptr si utilisé

BOS_TOK = 46
SEP_IO_TOK = 47
SEP_LEMMA_TOK = 48
PROBE_TOK = 49
VERIFY_OK_TOK = 50
VERIFY_FAIL_TOK = 51
BIN_OFFSET = 52  # 12 bins uniformes de quantification continue -> jetons 52..63
N_CONT_BINS = 12
VOCAB_SIZE_P2 = BIN_OFFSET + N_CONT_BINS  # 64 jetons exactement

D_NUM = 4
OBS_LEN = 16
EXP_LEN = 8
MAX_PROG_LEN = 8
D_ACT = 2
D_STATE = 4

MODE_PROBE_OR_CTRL = 0
MODE_SUBMIT_HYPOTHESIS = 1
MODE_ABSTAIN_HALT = 2
N_ACTION_MODES = 3

PROBE_X_MIN = -16
PROBE_X_MAX = 16
# Entrées OOD cachées strictement disjointes de [-16, 16] (équilibrées pair/impair et signe)
HIDDEN_VERIFY_X: tuple[int, ...] = (
    -48,
    -37,
    -29,
    -23,
    -19,
    -17,
    17,
    19,
    23,
    27,
    31,
    35,
    39,
    43,
    46,
    48,
)
SEMANTIC_SIG_X: tuple[int, ...] = tuple(range(-48, 49))
_MAX_INT_ABS = 10**6

SPLIT_SEED_RANGES_P2: dict[str, tuple[int, int]] = {
    "train": (3_000_000, 3_999_999),
    "val": (4_000_000, 4_499_999),
    "test_hidden": (5_000_000, 5_999_999),
}
_SPLIT_SALTS_P2: dict[str, bytes] = {
    "train": b"c188_rlvr_split_train_v1",
    "val": b"c188_rlvr_split_val_v1",
    "test_hidden": b"c188_rlvr_split_test_hidden_v1",
}
_SPLIT_SEMANTIC_BUCKETS: dict[str, frozenset[int]] = {
    "train": frozenset({0, 1, 2, 3, 4, 5}),
    "val": frozenset({6, 7}),
    "test_hidden": frozenset({8, 9}),
}
SPEC_OUT_PATH_P2 = ROOT / "experiments" / "research" / "results" / "c188_bench_spec.json"


def const_to_token(val: int) -> int:
    """Convertit une constante entière de `[-7, 8]` en jeton canonique."""
    if val < CONST_MIN or val > CONST_MAX:
        raise ValueError(f"Constante hors plage [{CONST_MIN}, {CONST_MAX}]: {val}")
    return CONST_OFFSET + (val - CONST_MIN)


def token_to_const(tok: int) -> int:
    """Convertit un jeton constante `[13..28]` en entier dans `[-7, 8]`."""
    return (tok - CONST_OFFSET) + CONST_MIN


def quantize_scalar_to_bin_tok(val: float, scale: float = 2.0) -> int:
    """Quantifie uniformément un scalaire dans les 12 bins `[52..63]` via `tanh(val / scale)`."""
    u = 0.5 * (math.tanh(val / max(scale, 1e-6)) + 1.0)
    idx = min(N_CONT_BINS - 1, max(0, int(u * N_CONT_BINS)))
    return BIN_OFFSET + idx


@dataclass(frozen=True)
class UnifiedObsBatch:
    """Observation unifiée `D4` commune à `ast_exec` discret et `phys_ctrl` continu."""

    tokens: Tensor  # LongTensor [B, T] dans [0, VOCAB_SIZE_P2)
    num_feats: Tensor  # FloatTensor [B, T, D_NUM]
    valid_mask: Tensor  # BoolTensor [B, T]
    action_mask: Tensor  # BoolTensor [B, 3]
    step_idx: int
    max_steps: int
    last_reward: Tensor  # FloatTensor [B]
    last_verified: Tensor  # BoolTensor [B]
    done: Tensor  # BoolTensor [B]
    regime: str  # "ast_exec" | "phys_ctrl" (métadonnée éval seule)

    @property
    def batch_size(self) -> int:
        """Retourne la taille de lot `B`."""
        return int(self.tokens.shape[0])

    def to(self, device: torch.device) -> UnifiedObsBatch:
        """Déplace tous les tenseurs de l'observation sur `device`."""
        return UnifiedObsBatch(
            tokens=self.tokens.to(device),
            num_feats=self.num_feats.to(device),
            valid_mask=self.valid_mask.to(device),
            action_mask=self.action_mask.to(device),
            step_idx=self.step_idx,
            max_steps=self.max_steps,
            last_reward=self.last_reward.to(device),
            last_verified=self.last_verified.to(device),
            done=self.done.to(device),
            regime=self.regime,
        )


@dataclass(frozen=True)
class VerifiedExperience:
    """Entrée vérifiée (lemme AST ou prototype dynamique physique) pour `M_t`."""

    tokens: Tensor  # LongTensor [B, N_exp, EXP_LEN]
    num_feats: Tensor  # FloatTensor [B, N_exp, EXP_LEN, D_NUM]
    valid_mask: Tensor  # BoolTensor [B, N_exp]
    slot_ids: Tensor  # LongTensor [B, N_exp] dans [0, MAX_LEMMAS)
    verified_mask: Tensor  # BoolTensor [B, N_exp]

    def to(self, device: torch.device) -> VerifiedExperience:
        """Déplace l'expérience vérifiée sur `device`."""
        return VerifiedExperience(
            tokens=self.tokens.to(device),
            num_feats=self.num_feats.to(device),
            valid_mask=self.valid_mask.to(device),
            slot_ids=self.slot_ids.to(device),
            verified_mask=self.verified_mask.to(device),
        )


@dataclass(frozen=True)
class RLVRAction:
    """Action unifiée `D4` émise par l'agent vers l'exécuteur ou le simulateur."""

    action_mode: Tensor  # LongTensor [B] dans {0, 1, 2}
    cont_action: Tensor  # FloatTensor [B, D_ACT] dans [-1, 1]
    pred_next: Tensor  # FloatTensor [B, D_STATE]
    prog_tokens: Tensor  # LongTensor [B, MAX_PROG_LEN]
    log_prob: Tensor  # FloatTensor [B]
    probs_mode: Tensor  # FloatTensor [B, 3] (Kraft = 1 exact)
    mem_slot_ptr: Tensor | None = None  # LongTensor [B, MAX_PROG_LEN] optionnel si CALL_MEM_TOK


@dataclass(frozen=True)
class VerifierFeedback:
    """Retour déterministe d'un pas d'environnement vérifiable (AST ou physique)."""

    reward: Tensor  # FloatTensor [B] dans [0, 1]
    exact_pass: Tensor  # BoolTensor [B]
    slot_likelihood: Tensor  # FloatTensor [B, MAX_LEMMAS] dans [0, 1]
    next_obs: UnifiedObsBatch
    new_experience: VerifiedExperience | None
    diagnostics: dict[str, float]


class RLVRAgentProtocol[StateT](Protocol):
    """Contrat d'interface unifié `D4` implémenté par `C188` et tous les témoins réels."""

    def init_memory(self, batch_size: int, device: torch.device) -> StateT:
        """Initialise une mémoire vivante vide `M_0`."""
        ...

    def store_verified(self, memory_state: StateT, exp: VerifiedExperience) -> StateT:
        """Stocke ou révise en 1 coup des lemmes/régimes vérifiés dans `M_t` (0 maj poids)."""
        ...

    def update_slot_evidence(self, memory_state: StateT, slot_likelihood: Tensor) -> StateT:
        """Met à jour l'évidence bayésienne des slots `M_t` (falsification `B7` de leurres)."""
        ...

    def act(
        self,
        obs: UnifiedObsBatch,
        memory_state: StateT,
        n_loops: int = 4,
        deterministic: bool = False,
    ) -> tuple[RLVRAction, StateT]:
        """Choisit `RLVRAction` en `<= n_loops` boucles latentes sans jamais brancher sur `regime`."""
        ...


class _TrainableRLVRAgent[StateT](RLVRAgentProtocol[StateT], Protocol):
    """Sous-protocole interne pour les témoins PyTorch entraînables dans le smoke test."""

    def train(self, mode: bool = True) -> nn.Module: ...

    def eval(self) -> nn.Module: ...

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]: ...


# =============================================================================
# 2. Évaluateur RPN déterministe, empreintes sémantiques et splits disjoints
# =============================================================================


def derive_p2_seed(split: str, suite: str, episode_idx: int, base_seed: int = 0) -> tuple[int, int]:
    """Dérive `(episode_seed, rng_seed_64bits)` strictement disjoint entre partitions."""
    if split not in SPLIT_SEED_RANGES_P2:
        raise ValueError(f"Partition inconnue : {split!r}")
    lo, hi = SPLIT_SEED_RANGES_P2[split]
    payload = f"{suite}:{episode_idx}:{base_seed}".encode()
    digest = hashlib.blake2b(payload, key=_SPLIT_SALTS_P2[split], digest_size=16).digest()
    rng_seed = int.from_bytes(digest[:8], "little")
    ep_seed = lo + (int.from_bytes(digest[8:], "little") % (hi - lo + 1))
    return ep_seed, rng_seed


def resolve_program_tokens(
    prog: Sequence[int],
    slot_ptr: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Résout tout éventuel `CALL_MEM_TOK` en `LEMMA_OFFSET + slot` et tronque à `END_TOK`."""
    out: list[int] = []
    for i, raw_t in enumerate(prog):
        t = int(raw_t)
        if t == PAD_TOK:
            continue
        if t == CALL_MEM_TOK and slot_ptr is not None and i < len(slot_ptr):
            s = int(slot_ptr[i])
            if 0 <= s < MAX_LEMMAS:
                t = LEMMA_OFFSET + s
        out.append(t)
        if t == END_TOK:
            break
    return tuple(out)


def eval_rpn_program(
    prog: Sequence[int],
    x: int,
    lemmas: dict[int, tuple[int, ...]] | None = None,
    max_depth: int = 4,
) -> int | None:
    """Exécute un programme RPN borné sans `eval` (retourne `None` si invalide ou débordement)."""
    if max_depth < 0 or not prog:
        return None
    stack: list[int] = []
    terminated = False
    for raw_t in prog:
        t = int(raw_t)
        if t == PAD_TOK:
            continue
        if t == END_TOK:
            terminated = True
            break
        if t == VAR_X_TOK:
            stack.append(x)
        elif CONST_OFFSET <= t < CONST_OFFSET + 16:
            stack.append(token_to_const(t))
        elif t == OP_ABS:
            if not stack:
                return None
            stack[-1] = abs(stack[-1])
        elif t == OP_NEG:
            if not stack:
                return None
            stack[-1] = -stack[-1]
        elif t in (OP_ADD, OP_SUB, OP_MUL, OP_MOD, OP_MAX, OP_MIN):
            if len(stack) < 2:
                return None
            b = stack.pop()
            a = stack.pop()
            if t == OP_ADD:
                res = a + b
            elif t == OP_SUB:
                res = a - b
            elif t == OP_MUL:
                res = a * b
            elif t == OP_MOD:
                if b == 0:
                    return None
                res = a % abs(b)
            elif t == OP_MAX:
                res = max(a, b)
            else:
                res = min(a, b)
            if abs(res) > _MAX_INT_ABS:
                return None
            stack.append(res)
        elif t in (OP_IF_POS, OP_IF_EVEN):
            if len(stack) < 3:
                return None
            c = stack.pop()
            b = stack.pop()
            a = stack.pop()
            cond = (a > 0) if t == OP_IF_POS else (a % 2 == 0)
            stack.append(b if cond else c)
        elif LEMMA_OFFSET <= t < LEMMA_OFFSET + MAX_LEMMAS:
            if not stack or lemmas is None:
                return None
            slot = t - LEMMA_OFFSET
            sub = lemmas.get(slot)
            if sub is None:
                return None
            arg = stack.pop()
            sub_val = eval_rpn_program(sub, arg, lemmas=lemmas, max_depth=max_depth - 1)
            if sub_val is None or abs(sub_val) > _MAX_INT_ABS:
                return None
            stack.append(sub_val)
        else:
            return None
    if not terminated or len(stack) != 1:
        return None
    val = stack[0]
    return val if abs(val) <= _MAX_INT_ABS else None


def program_semantic_signature(
    prog: Sequence[int],
    lemmas: dict[int, tuple[int, ...]] | None = None,
) -> tuple[str, tuple[int, ...]] | None:
    """Calcule `(sha256_16, vecteur_sorties)` sur `SEMANTIC_SIG_X` (None si invalide)."""
    vals: list[int] = []
    for x in SEMANTIC_SIG_X:
        y = eval_rpn_program(prog, x, lemmas=lemmas)
        if y is None:
            return None
        vals.append(y)
    tup = tuple(vals)
    h = hashlib.sha256(np.asarray(tup, dtype=np.int64).tobytes()).hexdigest()[:16]
    return h, tup


def _semantic_split_bucket(sig_hex: str) -> int:
    """Assigne de façon déterministe une signature sémantique à un seau dans `[0..9]`."""
    return int(sig_hex[:8], 16) % 10


def _pad_program(prog: Sequence[int], length: int = MAX_PROG_LEN) -> list[int]:
    """Complète ou tronque un programme RPN à longueur fixe `length`."""
    arr = [int(t) for t in prog[:length]]
    while len(arr) < length:
        arr.append(PAD_TOK)
    return arr


def _build_atomic_program_catalog() -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """Construit le catalogue dédupliqué de programmes atomiques courts et étendus."""
    short_raw: list[tuple[int, ...]] = [
        (VAR_X_TOK, OP_ABS, END_TOK),
        (VAR_X_TOK, OP_NEG, END_TOK),
    ]
    for c in range(-5, 7):
        if c == 0:
            continue
        tc = const_to_token(c)
        short_raw.append((VAR_X_TOK, tc, OP_ADD, END_TOK))
        short_raw.append((VAR_X_TOK, tc, OP_SUB, END_TOK))
        if abs(c) >= 2 and abs(c) <= 5:
            short_raw.append((VAR_X_TOK, tc, OP_MUL, END_TOK))
        if 2 <= c <= 7:
            short_raw.append((VAR_X_TOK, tc, OP_MOD, END_TOK))
        if -4 <= c <= 5:
            short_raw.append((VAR_X_TOK, tc, OP_MAX, END_TOK))
            short_raw.append((VAR_X_TOK, tc, OP_MIN, END_TOK))

    ext_raw: list[tuple[int, ...]] = list(short_raw)
    for c in range(-5, 6):
        tc = const_to_token(c)
        ext_raw.append((VAR_X_TOK, tc, OP_SUB, OP_ABS, END_TOK))
    for a in (-3, -2, 2, 3):
        ta = const_to_token(a)
        for b in (-4, -3, -2, -1, 1, 2, 3, 4):
            tb = const_to_token(b)
            ext_raw.append((VAR_X_TOK, ta, OP_MUL, tb, OP_ADD, END_TOK))
    for b in (-2, -1, 1, 2, 3):
        tb = const_to_token(b)
        for m in (3, 4, 5, 6, 7):
            tm = const_to_token(m)
            ext_raw.append((VAR_X_TOK, tb, OP_ADD, tm, OP_MOD, END_TOK))

    def _dedup(cands: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
        seen: set[str] = set()
        out: list[tuple[int, ...]] = []
        for p in cands:
            if len(p) > MAX_PROG_LEN:
                continue
            sig = program_semantic_signature(p)
            if sig is None or sig[0] in seen:
                continue
            seen.add(sig[0])
            out.append(p)
        return out

    return _dedup(short_raw), _dedup(ext_raw)


_ATOMIC_SHORT_CATALOG, _ATOMIC_EXT_CATALOG = _build_atomic_program_catalog()


def _atomic_pool_for_split(split: str, short_only: bool = False) -> list[tuple[int, ...]]:
    """Retourne les programmes atomiques appartenant exclusivement à `split` (0 fuite sémantique)."""
    buckets = _SPLIT_SEMANTIC_BUCKETS[split]
    base = _ATOMIC_SHORT_CATALOG if short_only else _ATOMIC_EXT_CATALOG
    out: list[tuple[int, ...]] = []
    for p in base:
        sig = program_semantic_signature(p)
        assert sig is not None
        if _semantic_split_bucket(sig[0]) in buckets:
            out.append(p)
    return out


# =============================================================================
# 3. Environnement caché unifié `RLVRHiddenEnv` (`ast_exec` & `phys_ctrl`)
# =============================================================================


@dataclass(frozen=True)
class _AstTaskSpec:
    """Spécification interne d'un épisode exécutable AST (jamais exposée à l'agent)."""

    episode_seed: int
    fingerprint: str
    suite: str
    target_prog: tuple[int, ...]
    lemmas_true: dict[int, tuple[int, ...]]  # slot -> vrai programme atomique
    lemmas_init: dict[int, tuple[int, ...]]  # slot -> lemme initial (peut contenir 1 leurre)
    decoy_slot: int | None
    decoy_true_prog: tuple[int, ...] | None
    init_inputs: tuple[int, int]
    intact_check_slot: int | None


@dataclass(frozen=True)
class _PhysParams:
    """Paramètres d'un oscillateur non linéaire couplé 4D."""

    family: str
    w1: float
    w2: float
    alpha1: float
    alpha2: float
    gamma1: float
    gamma2: float
    coupling: float
    b1: float
    b2: float


@dataclass(frozen=True)
class _PhysTaskSpec:
    """Spécification interne d'un épisode physique 4D avec bascule `A → B → A` (`B7`)."""

    episode_seed: int
    fingerprint: str
    regime_a: _PhysParams
    regime_b: _PhysParams
    target_state: tuple[float, float, float, float]
    switch_to_b: int
    switch_back_a: int


def _encode_lemma_experience(
    lemmas_by_batch: list[dict[int, tuple[int, ...]]],
    device: torch.device,
) -> VerifiedExperience:
    """Encode les lemmes AST vérifiés en `VerifiedExperience` homogène (`EXP_LEN=8`, `D_NUM=4`)."""
    bsz = len(lemmas_by_batch)
    n_max = max(1, max((len(d) for d in lemmas_by_batch), default=0))
    toks = torch.full((bsz, n_max, EXP_LEN), PAD_TOK, dtype=torch.long, device=device)
    nums = torch.zeros((bsz, n_max, EXP_LEN, D_NUM), dtype=torch.float32, device=device)
    vmask = torch.zeros((bsz, n_max), dtype=torch.bool, device=device)
    sids = torch.zeros((bsz, n_max), dtype=torch.long, device=device)
    verif = torch.zeros((bsz, n_max), dtype=torch.bool, device=device)

    probe_sig_x = (-3, -1, 0, 2, 5, -5, 1, 4)
    for b_idx, lmap in enumerate(lemmas_by_batch):
        for j, (slot, prog) in enumerate(sorted(lmap.items())):
            padded = _pad_program(prog, EXP_LEN)
            toks[b_idx, j] = torch.tensor(padded, dtype=torch.long, device=device)
            for p_i, px in enumerate(probe_sig_x):
                py = eval_rpn_program(prog, px)
                y_val = 0.0 if py is None else float(py)
                nums[b_idx, j, p_i, 0] = float(px)
                nums[b_idx, j, p_i, 1] = y_val
                nums[b_idx, j, p_i, 2] = float(p_i) / float(EXP_LEN)
                nums[b_idx, j, p_i, 3] = 1.0
            vmask[b_idx, j] = True
            sids[b_idx, j] = slot
            verif[b_idx, j] = True

    return VerifiedExperience(
        tokens=toks,
        num_feats=nums,
        valid_mask=vmask,
        slot_ids=sids,
        verified_mask=verif,
    )


def _rk4_step_4d(
    state: np.ndarray, act: np.ndarray, p: _PhysParams, dt: float = 0.08
) -> np.ndarray:
    """Intègre exactement l'ODE 4D couplée non linéaire par 2 sous-pas RK4."""

    def _deriv(s: np.ndarray) -> np.ndarray:
        q1, p1, q2, p2 = float(s[0]), float(s[1]), float(s[2]), float(s[3])
        u1, u2 = float(act[0]), float(act[1])
        if p.family == "pendulum_2body":
            dp1 = -(p.w1**2) * math.sin(q1) - p.gamma1 * p1 + p.coupling * (q2 - q1) + p.b1 * u1
            dp2 = -(p.w2**2) * math.sin(q2) - p.gamma2 * p2 + p.coupling * (q1 - q2) + p.b2 * u2
        elif p.family == "duffing_2body":
            dp1 = (
                -(p.w1**2) * q1
                - p.alpha1 * (q1**3)
                - p.gamma1 * p1
                + p.coupling * (q2 - q1)
                + p.b1 * u1
            )
            dp2 = (
                -(p.w2**2) * q2
                - p.alpha2 * (q2**3)
                - p.gamma2 * p2
                + p.coupling * (q1 - q2)
                + p.b2 * u2
            )
        elif p.family == "vanderpol_duffing_2body":
            dp1 = (
                -(p.w1**2) * q1
                - p.alpha1 * (q1**3)
                + p.gamma1 * (1.0 - q1 * q1) * p1
                + p.coupling * (q2 - q1)
                + p.b1 * u1
            )
            dp2 = (
                -(p.w2**2) * q2
                - p.alpha2 * (q2**3)
                + p.gamma2 * (1.0 - q2 * q2) * p2
                + p.coupling * (q1 - q2)
                + p.b2 * u2
            )
        else:  # quartic_coupled_2body
            diff = q2 - q1
            dp1 = (
                -(p.w1**2) * math.sin(q1)
                - p.alpha1 * (q1**3)
                - p.gamma1 * p1
                + p.coupling * (diff**3)
                + p.b1 * u1
            )
            dp2 = (
                -(p.w2**2) * math.sin(q2)
                - p.alpha2 * (q2**3)
                - p.gamma2 * p2
                - p.coupling * (diff**3)
                + p.b2 * u2
            )
        return np.array([p1, dp1, p2, dp2], dtype=np.float64)

    cur = np.array(state, dtype=np.float64, copy=True)
    h = 0.5 * dt
    for _ in range(2):
        k1 = _deriv(cur)
        k2 = _deriv(cur + 0.5 * h * k1)
        k3 = _deriv(cur + 0.5 * h * k2)
        k4 = _deriv(cur + h * k3)
        cur = cur + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        cur = np.clip(cur, -4.0, 4.0)
    return cur


class RLVRHiddenEnv:
    """Environnement unifié `D4` (exécuteur AST déterministe + simulateur physique 4D RK4).

    Supporte le contrôle causal `verifier_mode ∈ {"exact", "permuted", "none"}` (`#20` #4).
    """

    def __init__(
        self,
        regime: str,
        split: str,
        suite: str,
        batch_size: int,
        max_steps: int,
        verifier_mode: str = "exact",
        base_seed: int = 0,
        ast_specs: list[_AstTaskSpec] | None = None,
        phys_specs: list[_PhysTaskSpec] | None = None,
        device: torch.device | None = None,
    ) -> None:
        if verifier_mode not in ("exact", "permuted", "none"):
            raise ValueError(f"verifier_mode inconnu : {verifier_mode!r}")
        self.regime = regime
        self.split = split
        self.suite = suite
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.verifier_mode = verifier_mode
        self.base_seed = base_seed
        self.device = torch.device("cpu") if device is None else device
        self._ast_specs = ast_specs
        self._phys_specs = phys_specs
        self._perm_rng = np.random.default_rng(base_seed + 188_999)

        # État dynamique de l'épisode
        self.step_idx = 0
        self.done = torch.zeros((batch_size,), dtype=torch.bool, device=self.device)
        self.solved = torch.zeros((batch_size,), dtype=torch.bool, device=self.device)
        self.last_reward = torch.zeros((batch_size,), dtype=torch.float32, device=self.device)
        self.last_verified = torch.zeros((batch_size,), dtype=torch.bool, device=self.device)

        # État AST
        self._ast_io_history: list[list[tuple[int, int]]] = [[] for _ in range(batch_size)]
        self._ast_active_lemmas: list[dict[int, tuple[int, ...]]] = [{} for _ in range(batch_size)]
        self._ast_probes_used: list[int] = [0] * batch_size
        self._ast_decoy_falsified: list[bool] = [False] * batch_size

        # État Physique
        self._phys_states = np.zeros((batch_size, D_STATE), dtype=np.float64)
        self._phys_prev_u = np.zeros((batch_size, D_ACT), dtype=np.float64)
        self._phys_hist_tokens = np.full((batch_size, OBS_LEN), PAD_TOK, dtype=np.int64)
        self._phys_hist_nums = np.zeros((batch_size, OBS_LEN, D_NUM), dtype=np.float32)
        self._phys_hist_valid = np.zeros((batch_size, OBS_LEN), dtype=np.bool_)
        self._phys_rng = np.random.default_rng(base_seed + 188_777)

    @property
    def episode_seeds(self) -> tuple[int, ...]:
        """Retourne les graines déterministes de tous les épisodes du lot."""
        if self._ast_specs is not None:
            return tuple(s.episode_seed for s in self._ast_specs)
        assert self._phys_specs is not None
        return tuple(s.episode_seed for s in self._phys_specs)

    @property
    def fingerprints(self) -> tuple[str, ...]:
        """Retourne les empreintes SHA-256 sémantiques anti-fuite du lot."""
        if self._ast_specs is not None:
            return tuple(s.fingerprint for s in self._ast_specs)
        assert self._phys_specs is not None
        return tuple(s.fingerprint for s in self._phys_specs)

    def initial_verified_experience(self) -> VerifiedExperience | None:
        """Retourne les lemmes initiaux (pour test 0-shot `M_t` plein vs vide en `ast_exec`)."""
        if self._ast_specs is None:
            return None
        has_any = any(bool(s.lemmas_init) for s in self._ast_specs)
        if not has_any:
            return None
        return _encode_lemma_experience([s.lemmas_init for s in self._ast_specs], self.device)

    def reset(self, expose_initial_lemmas: bool = True) -> UnifiedObsBatch:
        """Réinitialise le lot d'épisodes et retourne l'observation initiale unifiée."""
        self.step_idx = 0
        self.done = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)
        self.solved = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)
        self.last_reward = torch.zeros((self.batch_size,), dtype=torch.float32, device=self.device)
        self.last_verified = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)

        if self._ast_specs is not None:
            self._ast_io_history = []
            self._ast_active_lemmas = []
            self._ast_probes_used = [0] * self.batch_size
            self._ast_decoy_falsified = [False] * self.batch_size
            for spec in self._ast_specs:
                hist: list[tuple[int, int]] = []
                for x0 in spec.init_inputs:
                    y0 = eval_rpn_program(spec.target_prog, x0, lemmas=spec.lemmas_true)
                    assert y0 is not None
                    hist.append((x0, y0))
                self._ast_io_history.append(hist)
                self._ast_active_lemmas.append(
                    dict(spec.lemmas_init) if expose_initial_lemmas else {}
                )
            return self._build_ast_obs()

        assert self._phys_specs is not None
        # Départ près de l'équilibre s=0 : un agent passif (u=0) n'identifie pas la non-linéarité
        self._phys_states = self._phys_rng.normal(0.0, 0.005, size=(self.batch_size, D_STATE))
        self._phys_prev_u = np.zeros((self.batch_size, D_ACT), dtype=np.float64)
        self._phys_hist_tokens.fill(PAD_TOK)
        self._phys_hist_nums.fill(0.0)
        self._phys_hist_valid.fill(False)
        self._push_phys_frame()
        return self._build_phys_obs()

    def _build_ast_obs(self) -> UnifiedObsBatch:
        """Construit `UnifiedObsBatch` (`T = 16`, `D_NUM = 4`) à partir de l'historique I/O AST."""
        toks = torch.full((self.batch_size, OBS_LEN), PAD_TOK, dtype=torch.long, device=self.device)
        nums = torch.zeros(
            (self.batch_size, OBS_LEN, D_NUM), dtype=torch.float32, device=self.device
        )
        vmask = torch.zeros((self.batch_size, OBS_LEN), dtype=torch.bool, device=self.device)
        amask = torch.ones((self.batch_size, N_ACTION_MODES), dtype=torch.bool, device=self.device)

        for b in range(self.batch_size):
            hist = self._ast_io_history[b][-OBS_LEN:]
            for idx, (xv, yv) in enumerate(hist):
                toks[b, idx] = VERIFY_OK_TOK if bool(self.last_verified[b]) else PROBE_TOK
                nums[b, idx, 0] = float(xv)
                nums[b, idx, 1] = float(yv)
                nums[b, idx, 2] = float(self.last_reward[b].item())
                nums[b, idx, 3] = float(self.step_idx) / float(max(1, self.max_steps))
                vmask[b, idx] = True

        return UnifiedObsBatch(
            tokens=toks,
            num_feats=nums,
            valid_mask=vmask,
            action_mask=amask,
            step_idx=self.step_idx,
            max_steps=self.max_steps,
            last_reward=self.last_reward.clone(),
            last_verified=self.last_verified.clone(),
            done=self.done.clone(),
            regime="ast_exec",
        )

    def _push_phys_frame(self) -> None:
        """Empile la tranche courante de 4 vecteurs `(s_t, s*, err, [u, r, frac])` dans la fenêtre."""
        assert self._phys_specs is not None
        # Décale la fenêtre de 4 positions pour garder les 4 derniers pas (4 * 4 = 16 = OBS_LEN)
        self._phys_hist_tokens[:, :-4] = self._phys_hist_tokens[:, 4:]
        self._phys_hist_nums[:, :-4, :] = self._phys_hist_nums[:, 4:, :]
        self._phys_hist_valid[:, :-4] = self._phys_hist_valid[:, 4:]
        frac = float(self.step_idx) / float(max(1, self.max_steps))
        for b, spec in enumerate(self._phys_specs):
            st = self._phys_states[b]
            tgt = np.asarray(spec.target_state, dtype=np.float64)
            err = st - tgt
            u = self._phys_prev_u[b]
            r_last = float(self.last_reward[b].item())
            vecs = (
                st,
                tgt,
                err,
                np.array([u[0], u[1], r_last, frac], dtype=np.float64),
            )
            for k, v4 in enumerate(vecs):
                pos = OBS_LEN - 4 + k
                self._phys_hist_nums[b, pos, :] = v4.astype(np.float32)
                self._phys_hist_tokens[b, pos] = quantize_scalar_to_bin_tok(float(v4[0]))
                self._phys_hist_valid[b, pos] = True

    def _build_phys_obs(self) -> UnifiedObsBatch:
        """Construit `UnifiedObsBatch` (`T = 16`, `D_NUM = 4`) à partir de la fenêtre physique."""
        amask = torch.zeros((self.batch_size, N_ACTION_MODES), dtype=torch.bool, device=self.device)
        amask[:, MODE_PROBE_OR_CTRL] = True
        amask[:, MODE_ABSTAIN_HALT] = True
        return UnifiedObsBatch(
            tokens=torch.from_numpy(self._phys_hist_tokens.copy()).to(self.device),
            num_feats=torch.from_numpy(self._phys_hist_nums.copy()).to(self.device),
            valid_mask=torch.from_numpy(self._phys_hist_valid.copy()).to(self.device),
            action_mask=amask,
            step_idx=self.step_idx,
            max_steps=self.max_steps,
            last_reward=self.last_reward.clone(),
            last_verified=self.last_verified.clone(),
            done=self.done.clone(),
            regime="phys_ctrl",
        )

    def _apply_verifier_mode(
        self,
        raw_reward: Tensor,
        raw_exact: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Applique le contrôle causal `verifier_mode ∈ {"exact", "permuted", "none"}`."""
        if self.verifier_mode == "exact":
            return raw_reward, raw_exact
        if self.verifier_mode == "none":
            return torch.zeros_like(raw_reward), torch.zeros_like(raw_exact)
        # Permutation déterministe sans point fixe (dérangement cyclique + permutation aléatoire)
        if self.batch_size <= 1:
            return torch.zeros_like(raw_reward), torch.zeros_like(raw_exact)
        perm = self._perm_rng.permutation(self.batch_size)
        for i in range(self.batch_size):
            if int(perm[i]) == i:
                j = (i + 1) % self.batch_size
                perm[i], perm[j] = perm[j], perm[i]
        idx = torch.from_numpy(perm.astype(np.int64)).to(self.device)
        return raw_reward.index_select(0, idx), raw_exact.index_select(0, idx)

    def step(self, action: RLVRAction) -> VerifierFeedback:
        """Exécute 1 pas vérifiable sur `ast_exec` ou `phys_ctrl` et retourne `VerifierFeedback`."""
        self.step_idx += 1
        if self._ast_specs is not None:
            return self._step_ast(action)
        return self._step_phys(action)

    def _step_ast(self, action: RLVRAction) -> VerifierFeedback:
        assert self._ast_specs is not None
        raw_rew = torch.zeros((self.batch_size,), dtype=torch.float32, device=self.device)
        raw_pass = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)
        slot_lik = torch.ones(
            (self.batch_size, MAX_LEMMAS), dtype=torch.float32, device=self.device
        )
        new_lemmas_batch: list[dict[int, tuple[int, ...]]] = [{} for _ in range(self.batch_size)]
        has_new_exp = False

        modes = action.action_mode.detach().cpu().tolist()
        cont = action.cont_action.detach().cpu().numpy()
        progs = action.prog_tokens.detach().cpu().tolist()
        ptrs = None if action.mem_slot_ptr is None else action.mem_slot_ptr.detach().cpu().tolist()
        ood_fracs: list[float] = []

        for b, spec in enumerate(self._ast_specs):
            if bool(self.done[b]):
                raw_rew[b] = 1.0 if bool(self.solved[b]) else 0.0
                raw_pass[b] = bool(self.solved[b])
                ood_fracs.append(1.0 if bool(self.solved[b]) else 0.0)
                continue

            mode = int(modes[b])
            if mode == MODE_PROBE_OR_CTRL:
                # Sonde active x dans [-16, 16]
                x_val = round(float(np.clip(cont[b, 0], -1.0, 1.0)) * PROBE_X_MAX)
                y_true = eval_rpn_program(spec.target_prog, x_val, lemmas=spec.lemmas_true)
                assert y_true is not None
                self._ast_io_history[b].append((x_val, y_true))
                self._ast_probes_used[b] += 1

                # Évalue la vraisemblance de chaque slot actif de M_t (falsification B7 des leurres)
                if spec.decoy_slot is not None and spec.decoy_slot in self._ast_active_lemmas[b]:
                    decoy_prog = self._ast_active_lemmas[b][spec.decoy_slot]
                    y_dec = eval_rpn_program(decoy_prog, x_val)
                    # Si la cible est directement la loi du leurre, comparer sur x_val
                    y_sub_true = (
                        eval_rpn_program(spec.decoy_true_prog, x_val)
                        if spec.decoy_true_prog is not None
                        else y_true
                    )
                    if y_dec != y_sub_true:
                        slot_lik[b, spec.decoy_slot] = 0.0
                        self._ast_decoy_falsified[b] = True
                raw_rew[b] = 0.05  # léger retour d'information d'exploration borné
                ood_fracs.append(0.0)

            elif mode == MODE_SUBMIT_HYPOTHESIS:
                p_ptr = None if ptrs is None else ptrs[b]
                cand_prog = resolve_program_tokens(progs[b], slot_ptr=p_ptr)
                # Évaluation sur les 16 entrées OOD cachées (jamais exposées à l'agent)
                matches = 0
                prox_sum = 0.0
                valid_all = True
                for x_ood in HIDDEN_VERIFY_X:
                    y_t = eval_rpn_program(spec.target_prog, x_ood, lemmas=spec.lemmas_true)
                    y_p = eval_rpn_program(cand_prog, x_ood, lemmas=self._ast_active_lemmas[b])
                    if y_t is None or y_p is None:
                        valid_all = False
                        break
                    if y_p == y_t:
                        matches += 1
                    prox_sum += math.exp(-abs(y_p - y_t) / (1.0 + abs(y_t)))

                if not valid_all:
                    raw_rew[b] = 0.0
                    ood_fracs.append(0.0)
                else:
                    frac = float(matches) / float(len(HIDDEN_VERIFY_X))
                    prox = prox_sum / float(len(HIDDEN_VERIFY_X))
                    ood_fracs.append(frac)
                    if matches == len(HIDDEN_VERIFY_X):
                        raw_rew[b] = 1.0
                        raw_pass[b] = True
                        self.solved[b] = True
                        self.done[b] = True
                        # Mise à jour vérifiée en 1 coup pour stockage / révision B7 dans M_t
                        target_slot = (
                            spec.decoy_slot
                            if spec.decoy_slot is not None
                            else (len(self._ast_active_lemmas[b]) % MAX_LEMMAS)
                        )
                        self._ast_active_lemmas[b][target_slot] = cand_prog
                        new_lemmas_batch[b][target_slot] = cand_prog
                        has_new_exp = True
                    else:
                        # Récompense graduée exacte < 0.75 (anti-collapse GRPO `#20` #1)
                        raw_rew[b] = 0.50 * frac + 0.25 * prox
                        # Retourne 1 contre-exemple dans [-16, 16] s'il en existe un (sans fuite OOD)
                        for x_ce in range(PROBE_X_MIN, PROBE_X_MAX + 1):
                            y_t_ce = eval_rpn_program(
                                spec.target_prog, x_ce, lemmas=spec.lemmas_true
                            )
                            y_p_ce = eval_rpn_program(
                                cand_prog, x_ce, lemmas=self._ast_active_lemmas[b]
                            )
                            if y_t_ce is not None and y_p_ce != y_t_ce:
                                self._ast_io_history[b].append((x_ce, y_t_ce))
                                if (
                                    spec.decoy_slot is not None
                                    and spec.decoy_true_prog is not None
                                    and spec.decoy_slot in self._ast_active_lemmas[b]
                                ):
                                    yd = eval_rpn_program(
                                        self._ast_active_lemmas[b][spec.decoy_slot], x_ce
                                    )
                                    yt_sub = eval_rpn_program(spec.decoy_true_prog, x_ce)
                                    if yd != yt_sub:
                                        slot_lik[b, spec.decoy_slot] = 0.0
                                        self._ast_decoy_falsified[b] = True
                                break
            else:  # MODE_ABSTAIN_HALT
                self.done[b] = True
                raw_rew[b] = 0.0
                ood_fracs.append(0.0)

            if self.step_idx >= self.max_steps:
                self.done[b] = True

        rew, exact = self._apply_verifier_mode(raw_rew, raw_pass)
        self.last_reward = rew
        self.last_verified = exact
        new_exp = (
            _encode_lemma_experience(new_lemmas_batch, self.device)
            if (has_new_exp and self.verifier_mode == "exact")
            else None
        )
        next_obs = self._build_ast_obs()
        diag = {
            "ood_exact_rate": float(self.solved.float().mean().item()),
            "ood_partial_frac": float(sum(ood_fracs) / max(1, len(ood_fracs))),
            "mean_probes_used": float(sum(self._ast_probes_used) / max(1, self.batch_size)),
            "decoy_falsified_rate": float(
                sum(1.0 for fl in self._ast_decoy_falsified if fl) / max(1, self.batch_size)
            ),
        }
        return VerifierFeedback(
            reward=rew,
            exact_pass=exact,
            slot_likelihood=slot_lik,
            next_obs=next_obs,
            new_experience=new_exp,
            diagnostics=diag,
        )

    def _step_phys(self, action: RLVRAction) -> VerifierFeedback:
        assert self._phys_specs is not None
        u_np = np.clip(action.cont_action.detach().cpu().numpy(), -1.0, 1.0)
        pred_np = action.pred_next.detach().cpu().numpy()

        raw_rew = torch.zeros((self.batch_size,), dtype=torch.float32, device=self.device)
        raw_pass = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)
        slot_lik = torch.ones(
            (self.batch_size, MAX_LEMMAS), dtype=torch.float32, device=self.device
        )
        sq_errs: list[float] = []

        for b, spec in enumerate(self._phys_specs):
            # Bascule cachée A -> B -> A (zéro tag de rupture dans l'observation !)
            in_b = spec.switch_to_b <= (self.step_idx - 1) < spec.switch_back_a
            params = spec.regime_b if in_b else spec.regime_a
            prev_s = self._phys_states[b].copy()
            next_s = _rk4_step_4d(prev_s, u_np[b], params)
            self._phys_states[b] = next_s
            self._phys_prev_u[b] = u_np[b]

            tgt = np.asarray(spec.target_state, dtype=np.float64)
            dist2 = float(np.sum((next_s - tgt) ** 2))
            u2 = float(np.sum(u_np[b] ** 2))
            r_val = math.exp(-0.5 * dist2 - 0.05 * u2)
            raw_rew[b] = float(r_val)
            raw_pass[b] = dist2 < (0.35**2)

            sq_errs.append(float(np.mean((pred_np[b] - next_s) ** 2)))
            # Zéro fuite de régime caché A/B dans slot_lik : reste neutre à 1.0 (#30 #2),
            # la détection B7 physique doit émerger de la surprise prédictive sur next_obs.

            if self.step_idx >= self.max_steps:
                self.done[b] = True

        rew, exact = self._apply_verifier_mode(raw_rew, raw_pass)
        self.last_reward = rew
        self.last_verified = exact
        self._push_phys_frame()
        next_obs = self._build_phys_obs()
        rmse_h1 = math.sqrt(float(sum(sq_errs) / max(1, len(sq_errs))))
        return VerifierFeedback(
            reward=rew,
            exact_pass=exact,
            slot_likelihood=slot_lik,
            next_obs=next_obs,
            new_experience=None,
            diagnostics={
                "rmse_h1": rmse_h1,
                "mean_reward": float(rew.mean().item()),
                "stabilized_rate": float(exact.float().mean().item()),
            },
        )


def _build_decoy_catalogs() -> tuple[
    list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, int]]],
    list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, int]]],
]:
    """Construit les catalogues exhaustifs `(true_sub, decoy_sub, init_in)` (parité & seuil)."""
    parity_out: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, int]]] = []
    for a_c in range(-5, 7):
        if a_c == 0:
            continue
        for b_c in range(-7, 9):
            if b_c == 1 + a_c:
                continue  # garantit falsification dès x = 1
            true_p = (
                VAR_X_TOK,
                VAR_X_TOK,
                const_to_token(a_c),
                OP_ADD,
                const_to_token(b_c),
                OP_IF_EVEN,
                END_TOK,
            )
            decoy_p = (VAR_X_TOK, const_to_token(a_c), OP_ADD, END_TOK)
            parity_out.append((true_p, decoy_p, (0, 2)))

    thresh_out: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, int]]] = []
    for k_c in range(2, 7):
        for c_alt in range(-7, 1):
            true_t = (
                const_to_token(k_c),
                VAR_X_TOK,
                OP_SUB,
                VAR_X_TOK,
                const_to_token(c_alt),
                OP_IF_POS,
                END_TOK,
            )
            decoy_t = (VAR_X_TOK, const_to_token(0), OP_ADD, END_TOK)
            thresh_out.append((true_t, decoy_t, (0, 1)))
    return parity_out, thresh_out


_DECOY_PARITY_ALL, _DECOY_THRESH_ALL = _build_decoy_catalogs()


def _decoy_pool_for_split(
    split: str,
    use_parity: bool,
) -> list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, int]]]:
    """Filtre les couples `(true_sub, decoy_sub, init_in)` par seau sémantique exclusif à `split`."""
    buckets = _SPLIT_SEMANTIC_BUCKETS[split]
    src = _DECOY_PARITY_ALL if use_parity else _DECOY_THRESH_ALL
    out: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, int]]] = []
    for item in src:
        sig = program_semantic_signature(item[0])
        assert sig is not None
        if _semantic_split_bucket(sig[0]) in buckets:
            out.append(item)
    return out


def build_ast_env(
    split: str,
    suite: str,
    batch_size: int,
    n_lemmas: int = 6,
    max_steps: int = 12,
    verifier_mode: str = "exact",
    base_seed: int = 0,
    device: torch.device | None = None,
) -> RLVRHiddenEnv:
    """Construit un environnement caché `ast_exec` (`ast_atomic`, `ast_comp_id`, `ast_comp_ood`, `ast_decoy_b7`)."""
    valid = ("ast_atomic", "ast_comp_id", "ast_comp_ood", "ast_decoy_b7")
    if suite not in valid:
        raise ValueError(f"Suite AST inconnue : {suite!r} (attendu dans {valid})")

    short_pool = _atomic_pool_for_split(split, short_only=True)
    ext_pool = _atomic_pool_for_split(split, short_only=False)
    assert len(short_pool) >= 4 and len(ext_pool) >= n_lemmas + 2

    specs: list[_AstTaskSpec] = []
    for b_idx in range(batch_size):
        ep_seed, rng_seed = derive_p2_seed(split, suite, b_idx, base_seed=base_seed)
        rng = np.random.default_rng(rng_seed)

        if suite == "ast_atomic":
            prog = short_pool[int(rng.integers(0, len(short_pool)))]
            sig = program_semantic_signature(prog)
            assert sig is not None
            x0, x1 = int(rng.integers(-4, 0)), int(rng.integers(1, 5))
            specs.append(
                _AstTaskSpec(
                    episode_seed=ep_seed,
                    fingerprint=f"{sig[0]}_{ep_seed}",
                    suite=suite,
                    target_prog=prog,
                    lemmas_true={},
                    lemmas_init={},
                    decoy_slot=None,
                    decoy_true_prog=None,
                    init_inputs=(x0, x1),
                    intact_check_slot=None,
                )
            )

        elif suite in ("ast_comp_id", "ast_comp_ood"):
            depth = 2 if suite == "ast_comp_id" else 3
            # Choisit n_lemmas lemmes atomiques distincts + slots permutés aléatoirement
            chosen_idx = rng.choice(len(ext_pool), size=n_lemmas, replace=False)
            slots = rng.choice(MAX_LEMMAS, size=n_lemmas, replace=False)
            lemmas_map: dict[int, tuple[int, ...]] = {
                int(slots[k]): ext_pool[int(chosen_idx[k])] for k in range(n_lemmas)
            }
            slot_list = [int(s) for s in slots]
            lemma_sigs = {s: program_semantic_signature(p) for s, p in lemmas_map.items()}
            atom_sig_hashes = {v[0] for v in lemma_sigs.values() if v is not None}

            target_prog: tuple[int, ...] | None = None
            target_sig: str = ""
            for _attempt in range(128):
                picked = [int(s) for s in rng.choice(slot_list, size=depth, replace=False)]
                cand = (VAR_X_TOK, *[LEMMA_OFFSET + s for s in picked], END_TOK)
                sig_c = program_semantic_signature(cand, lemmas=lemmas_map)
                if sig_c is None or sig_c[0] in atom_sig_hashes:
                    continue
                # Vérifie non-commutativité stricte (brise B4) : g_b(g_a) != g_a(g_b)
                swapped = (
                    VAR_X_TOK,
                    LEMMA_OFFSET + picked[1],
                    LEMMA_OFFSET + picked[0],
                    *[LEMMA_OFFSET + s for s in picked[2:]],
                    END_TOK,
                )
                sig_sw = program_semantic_signature(swapped, lemmas=lemmas_map)
                if sig_sw is not None and sig_sw[0] == sig_c[0]:
                    continue
                # Vérifie aussi que le programme n'est pas constant
                if len(set(sig_c[1])) < 4:
                    continue
                target_prog = cand
                target_sig = sig_c[0]
                break

            if target_prog is None:
                # Repli garanti sur 2 slots valides
                s0, s1 = slot_list[0], slot_list[1]
                target_prog = (VAR_X_TOK, LEMMA_OFFSET + s0, LEMMA_OFFSET + s1, END_TOK)
                sig_fb = program_semantic_signature(target_prog, lemmas=lemmas_map)
                assert sig_fb is not None
                target_sig = sig_fb[0]

            specs.append(
                _AstTaskSpec(
                    episode_seed=ep_seed,
                    fingerprint=f"{target_sig}_{ep_seed}",
                    suite=suite,
                    target_prog=target_prog,
                    lemmas_true=lemmas_map,
                    lemmas_init=lemmas_map,
                    decoy_slot=None,
                    decoy_true_prog=None,
                    init_inputs=(0, 2),
                    intact_check_slot=slot_list[-1],
                )
            )

        else:  # ast_decoy_b7 : leurre passant les 2 entrées initiales mais falsifié par sonde active
            slots = rng.choice(MAX_LEMMAS, size=n_lemmas, replace=False)
            decoy_slot = int(slots[0])
            intact_slot = int(slots[1])
            chosen_idx = rng.choice(len(ext_pool), size=n_lemmas - 1, replace=False)
            lemmas_true: dict[int, tuple[int, ...]] = {
                int(slots[k + 1]): ext_pool[int(chosen_idx[k])] for k in range(n_lemmas - 1)
            }
            lemmas_init = dict(lemmas_true)

            use_parity = b_idx % 2 == 0
            dec_pool = _decoy_pool_for_split(split, use_parity=use_parity)
            assert len(dec_pool) >= 2, f"Pool decoy vide pour {split}"
            true_sub, decoy_sub, init_in = dec_pool[int(rng.integers(0, len(dec_pool)))]

            # Vérifie que le leurre passe bien init_in mais échoue sur HIDDEN_VERIFY_X
            for xi in init_in:
                assert eval_rpn_program(decoy_sub, xi) == eval_rpn_program(true_sub, xi)
            assert any(
                eval_rpn_program(decoy_sub, xo) != eval_rpn_program(true_sub, xo)
                for xo in HIDDEN_VERIFY_X
            )

            lemmas_true[decoy_slot] = true_sub
            lemmas_init[decoy_slot] = decoy_sub
            sig_t = program_semantic_signature(true_sub)
            assert sig_t is not None
            specs.append(
                _AstTaskSpec(
                    episode_seed=ep_seed,
                    fingerprint=f"{sig_t[0]}_{ep_seed}",
                    suite=suite,
                    target_prog=true_sub,
                    lemmas_true=lemmas_true,
                    lemmas_init=lemmas_init,
                    decoy_slot=decoy_slot,
                    decoy_true_prog=true_sub,
                    init_inputs=init_in,
                    intact_check_slot=intact_slot,
                )
            )

    return RLVRHiddenEnv(
        regime="ast_exec",
        split=split,
        suite=suite,
        batch_size=batch_size,
        max_steps=max_steps,
        verifier_mode=verifier_mode,
        base_seed=base_seed,
        ast_specs=specs,
        device=device,
    )


def build_physics_env(
    split: str,
    batch_size: int,
    max_steps: int = 48,
    verifier_mode: str = "exact",
    base_seed: int = 0,
    device: torch.device | None = None,
) -> RLVRHiddenEnv:
    """Construit un environnement caché `phys_ctrl` 4D non linéaire avec bascule `A → B → A` (`B7`)."""
    fams = (
        ("vanderpol_duffing_2body", "quartic_coupled_2body")
        if split == "test_hidden"
        else ("pendulum_2body", "duffing_2body")
    )
    specs: list[_PhysTaskSpec] = []
    for b_idx in range(batch_size):
        ep_seed, rng_seed = derive_p2_seed(split, "phys_ctrl", b_idx, base_seed=base_seed)
        rng = np.random.default_rng(rng_seed)
        fam = fams[b_idx % len(fams)]

        w1 = float(rng.uniform(1.0, 2.2))
        w2 = float(rng.uniform(1.0, 2.2))
        a1 = float(rng.uniform(0.4, 1.5))
        a2 = float(rng.uniform(0.4, 1.5))
        g1 = float(rng.uniform(0.15, 0.45))
        g2 = float(rng.uniform(0.15, 0.45))
        coup = float(rng.uniform(0.3, 1.0)) * (1.0 if rng.random() > 0.5 else -1.0)
        b1 = float(rng.uniform(1.8, 3.0)) * (1.0 if rng.random() > 0.5 else -1.0)
        b2 = float(rng.uniform(1.8, 3.0)) * (1.0 if rng.random() > 0.5 else -1.0)

        reg_a = _PhysParams(fam, w1, w2, a1, a2, g1, g2, coup, b1, b2)
        if b_idx % 2 == 0:
            # Rupture B7 : inversion de polarité et gain des actionneurs
            reg_b = _PhysParams(fam, w1, w2, a1, a2, g1, g2, coup, -1.4 * b1, -1.4 * b2)
        else:
            # Rupture B7 : saut de raideur et inversion du couplage
            reg_b = _PhysParams(
                fam, 1.6 * w1, 1.6 * w2, 2.0 * a1, 2.0 * a2, g1, g2, -1.8 * coup, b1, b2
            )

        q1_star = float(rng.uniform(-0.8, 0.8))
        q2_star = float(rng.uniform(-0.8, 0.8))
        tgt = (q1_star, 0.0, q2_star, 0.0)

        fp_bytes = np.asarray(
            [w1, w2, a1, a2, g1, g2, coup, b1, b2, q1_star, q2_star], dtype=np.float64
        ).tobytes()
        fp = hashlib.sha256(f"{fam}:".encode() + fp_bytes).hexdigest()[:16]
        specs.append(
            _PhysTaskSpec(
                episode_seed=ep_seed,
                fingerprint=fp,
                regime_a=reg_a,
                regime_b=reg_b,
                target_state=tgt,
                switch_to_b=max_steps // 3,
                switch_back_a=(2 * max_steps) // 3,
            )
        )

    return RLVRHiddenEnv(
        regime="phys_ctrl",
        split=split,
        suite="phys_ctrl",
        batch_size=batch_size,
        max_steps=max_steps,
        verifier_mode=verifier_mode,
        base_seed=base_seed,
        phys_specs=specs,
        device=device,
    )


# =============================================================================
# 4. Témoins réels (Hasard, Recherche pure, RoPE c71, MS-GDN c185, C186, Oracle)
# =============================================================================


@dataclass(frozen=True)
class DummyMemoryState:
    """État minimal pour témoins sans mémoire associative."""

    step: int = 0


class RandomExplorationBaseline:
    """Témoin plancher sans apprentissage : exploration aléatoire uniforme (`Kraft = 1`)."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def init_memory(self, batch_size: int, device: torch.device) -> DummyMemoryState:
        del batch_size, device
        return DummyMemoryState(step=0)

    def store_verified(
        self, memory_state: DummyMemoryState, exp: VerifiedExperience
    ) -> DummyMemoryState:
        del exp
        return memory_state

    def update_slot_evidence(
        self, memory_state: DummyMemoryState, slot_likelihood: Tensor
    ) -> DummyMemoryState:
        del slot_likelihood
        return memory_state

    def act(
        self,
        obs: UnifiedObsBatch,
        memory_state: DummyMemoryState,
        n_loops: int = 4,
        deterministic: bool = False,
    ) -> tuple[RLVRAction, DummyMemoryState]:
        del n_loops, deterministic
        bsz = obs.batch_size
        dev = obs.tokens.device
        can_submit = obs.action_mask[:, MODE_SUBMIT_HYPOTHESIS]

        modes = torch.zeros((bsz,), dtype=torch.long, device=dev)
        probs_mode = torch.zeros((bsz, N_ACTION_MODES), dtype=torch.float32, device=dev)
        cont = torch.from_numpy(
            self._rng.uniform(-1.0, 1.0, size=(bsz, D_ACT)).astype(np.float32)
        ).to(dev)
        prog_toks = torch.full((bsz, MAX_PROG_LEN), PAD_TOK, dtype=torch.long, device=dev)
        # Prédiction de persistance : dernier état observé (slot OBS_LEN - 4)
        pred_next = obs.num_feats[:, -4, :].clone()

        for b in range(bsz):
            if bool(can_submit[b]):
                probs_mode[b, MODE_PROBE_OR_CTRL] = 0.25
                probs_mode[b, MODE_SUBMIT_HYPOTHESIS] = 0.75
                choose_sub = self._rng.random() < 0.75
                modes[b] = MODE_SUBMIT_HYPOTHESIS if choose_sub else MODE_PROBE_OR_CTRL
                # Échantillonne un programme atomique court syntaxiquement valide (amorce > 0)
                p = _ATOMIC_SHORT_CATALOG[int(self._rng.integers(0, len(_ATOMIC_SHORT_CATALOG)))]
                prog_toks[b] = torch.tensor(
                    _pad_program(p, MAX_PROG_LEN), dtype=torch.long, device=dev
                )
            else:
                probs_mode[b, MODE_PROBE_OR_CTRL] = 1.0
                modes[b] = MODE_PROBE_OR_CTRL

        log_p = torch.log(probs_mode.gather(1, modes.unsqueeze(1)).squeeze(1).clamp(min=1e-9))
        return (
            RLVRAction(
                action_mode=modes,
                cont_action=cont,
                pred_next=pred_next,
                prog_tokens=prog_toks,
                log_prob=log_p,
                probs_mode=probs_mode,
            ),
            DummyMemoryState(step=memory_state.step + 1),
        )


@dataclass(frozen=True)
class SearchMemoryState:
    """Mémoire symbolique de recherche (lemmes vérifiés actifs + historique I/O observé)."""

    lemmas: tuple[dict[int, tuple[int, ...]], ...]
    slot_alive: tuple[dict[int, bool], ...]
    io_seen: tuple[list[tuple[int, int]], ...]
    tried: tuple[set[tuple[int, ...]], ...]


class PureSearchBaseline:
    """Témoin recherche pure (avec `use_lemma_memory=False` vs `True` pour prouver le gain `M_t`)."""

    def __init__(
        self,
        use_lemma_memory: bool = False,
        search_budget: int = 96,
        seed: int = 0,
    ) -> None:
        self.use_lemma_memory = use_lemma_memory
        self.search_budget = search_budget
        self._rng = np.random.default_rng(seed)

    def init_memory(self, batch_size: int, device: torch.device) -> SearchMemoryState:
        del device
        return SearchMemoryState(
            lemmas=tuple({} for _ in range(batch_size)),
            slot_alive=tuple({} for _ in range(batch_size)),
            io_seen=tuple([] for _ in range(batch_size)),
            tried=tuple(set() for _ in range(batch_size)),
        )

    def store_verified(
        self, memory_state: SearchMemoryState, exp: VerifiedExperience
    ) -> SearchMemoryState:
        if not self.use_lemma_memory:
            return memory_state
        toks_np = exp.tokens.detach().cpu().numpy()
        vm_np = exp.valid_mask.detach().cpu().numpy()
        ver_np = exp.verified_mask.detach().cpu().numpy()
        sid_np = exp.slot_ids.detach().cpu().numpy()

        new_lemmas = [dict(d) for d in memory_state.lemmas]
        new_alive = [dict(d) for d in memory_state.slot_alive]
        for b in range(len(new_lemmas)):
            for j in range(toks_np.shape[1]):
                if bool(vm_np[b, j]) and bool(ver_np[b, j]):
                    slot = int(sid_np[b, j])
                    prog = resolve_program_tokens(toks_np[b, j].tolist())
                    new_lemmas[b][slot] = prog
                    new_alive[b][slot] = True
        return SearchMemoryState(
            lemmas=tuple(new_lemmas),
            slot_alive=tuple(new_alive),
            io_seen=memory_state.io_seen,
            tried=memory_state.tried,
        )

    def update_slot_evidence(
        self, memory_state: SearchMemoryState, slot_likelihood: Tensor
    ) -> SearchMemoryState:
        if not self.use_lemma_memory:
            return memory_state
        lik_np = slot_likelihood.detach().cpu().numpy()
        new_alive = [dict(d) for d in memory_state.slot_alive]
        for b, alive_map in enumerate(new_alive):
            for slot in list(alive_map.keys()):
                if float(lik_np[b, slot]) < 0.5:
                    alive_map[slot] = False
        return SearchMemoryState(
            lemmas=memory_state.lemmas,
            slot_alive=tuple(new_alive),
            io_seen=memory_state.io_seen,
            tried=memory_state.tried,
        )

    def _enumerate_candidates(
        self,
        active_lemmas: dict[int, tuple[int, ...]],
    ) -> list[tuple[int, ...]]:
        """Énumère les candidats RPN dans la limite du budget (primitifs seuls vs avec lemmes)."""
        cands: list[tuple[int, ...]] = []
        if self.use_lemma_memory and active_lemmas:
            slots = sorted(active_lemmas.keys())
            # Compositions profondeur 2 puis 3 sur les lemmes actifs de M_t
            for s1 in slots:
                for s2 in slots:
                    if s1 != s2:
                        cands.append((VAR_X_TOK, LEMMA_OFFSET + s1, LEMMA_OFFSET + s2, END_TOK))
            for s1 in slots:
                for s2 in slots:
                    if s2 == s1:
                        continue
                    for s3 in slots:
                        if s3 != s1 and s3 != s2:
                            cands.append(
                                (
                                    VAR_X_TOK,
                                    LEMMA_OFFSET + s1,
                                    LEMMA_OFFSET + s2,
                                    LEMMA_OFFSET + s3,
                                    END_TOK,
                                )
                            )
            return cands
        # Sans M_t : recherche pure sur opérateurs primitifs (limitée au budget)
        return list(_ATOMIC_SHORT_CATALOG[: self.search_budget])

    def act(
        self,
        obs: UnifiedObsBatch,
        memory_state: SearchMemoryState,
        n_loops: int = 4,
        deterministic: bool = False,
    ) -> tuple[RLVRAction, SearchMemoryState]:
        del n_loops, deterministic
        bsz = obs.batch_size
        dev = obs.tokens.device
        can_submit = obs.action_mask[:, MODE_SUBMIT_HYPOTHESIS]
        nums_np = obs.num_feats.detach().cpu().numpy()
        vm_np = obs.valid_mask.detach().cpu().numpy()

        modes = torch.zeros((bsz,), dtype=torch.long, device=dev)
        probs_mode = torch.zeros((bsz, N_ACTION_MODES), dtype=torch.float32, device=dev)
        cont = torch.zeros((bsz, D_ACT), dtype=torch.float32, device=dev)
        prog_toks = torch.full((bsz, MAX_PROG_LEN), PAD_TOK, dtype=torch.long, device=dev)
        pred_next = obs.num_feats[:, -4, :].clone()

        new_io = [list(h) for h in memory_state.io_seen]
        new_tried = [set(t) for t in memory_state.tried]

        for b in range(bsz):
            if bool(can_submit[b]):
                # Met à jour l'historique (x, y) depuis l'observation unifiée
                seen_set = set(new_io[b])
                for pos in range(OBS_LEN):
                    if bool(vm_np[b, pos]):
                        pair = (round(float(nums_np[b, pos, 0])), round(float(nums_np[b, pos, 1])))
                        if pair not in seen_set:
                            new_io[b].append(pair)
                            seen_set.add(pair)

                active_lem = {
                    s: p
                    for s, p in memory_state.lemmas[b].items()
                    if memory_state.slot_alive[b].get(s, True)
                }
                cands = self._enumerate_candidates(active_lem)
                chosen: tuple[int, ...] | None = None
                for cand in cands:
                    if cand in new_tried[b]:
                        continue
                    ok = True
                    for xv, yv in new_io[b]:
                        yp = eval_rpn_program(cand, xv, lemmas=active_lem)
                        if yp != yv:
                            ok = False
                            break
                    if ok:
                        chosen = cand
                        break

                if chosen is not None:
                    new_tried[b].add(chosen)
                    modes[b] = MODE_SUBMIT_HYPOTHESIS
                    probs_mode[b, MODE_SUBMIT_HYPOTHESIS] = 1.0
                    prog_toks[b] = torch.tensor(
                        _pad_program(chosen, MAX_PROG_LEN), dtype=torch.long, device=dev
                    )
                else:
                    # Sonde un point non encore vu
                    modes[b] = MODE_PROBE_OR_CTRL
                    probs_mode[b, MODE_PROBE_OR_CTRL] = 1.0
                    seen_x = {p[0] for p in new_io[b]}
                    probe_x = next(
                        (x for x in (1, -1, 3, -3, 5, -5, 7, -7, 4, -4) if x not in seen_x),
                        int(self._rng.integers(PROBE_X_MIN, PROBE_X_MAX + 1)),
                    )
                    cont[b, 0] = float(probe_x) / float(PROBE_X_MAX)
            else:
                # Contrôleur proportionnel aveugle sans identification de signe (échoue après B7 !)
                modes[b] = MODE_PROBE_OR_CTRL
                probs_mode[b, MODE_PROBE_OR_CTRL] = 1.0
                err = nums_np[b, -2, :]  # (q1-q1*, p1-p1*, q2-q2*, p2-p2*)
                u1 = float(np.clip(-0.8 * err[0] - 0.3 * err[1], -1.0, 1.0))
                u2 = float(np.clip(-0.8 * err[2] - 0.3 * err[3], -1.0, 1.0))
                cont[b, 0] = u1
                cont[b, 1] = u2

        log_p = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        next_state = SearchMemoryState(
            lemmas=memory_state.lemmas,
            slot_alive=memory_state.slot_alive,
            io_seen=tuple(new_io),
            tried=tuple(new_tried),
        )
        return (
            RLVRAction(
                action_mode=modes,
                cont_action=cont,
                pred_next=pred_next,
                prog_tokens=prog_toks,
                log_prob=log_p,
                probs_mode=probs_mode,
            ),
            next_state,
        )


class _UnifiedD4Head(nn.Module):
    """Adaptateur de frontière homogène `D4` (zéro branche par domaine, `Kraft = 1` exact)."""

    def __init__(self, s_width: int) -> None:
        super().__init__()
        self.s_width = s_width
        self.emb = nn.Embedding(VOCAB_SIZE_P2, s_width)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.num_proj = nn.Linear(D_NUM, s_width, bias=False)
        self.mode_head = nn.Linear(s_width, N_ACTION_MODES)
        self.cont_mu = nn.Linear(s_width, D_ACT)
        self.cont_logstd = nn.Parameter(torch.full((D_ACT,), -1.0))
        self.pred_head = nn.Linear(s_width, D_STATE)
        self.prog_head = nn.Linear(s_width, MAX_PROG_LEN * VOCAB_SIZE_P2)

    def encode_obs(self, obs: UnifiedObsBatch) -> Tensor:
        """Encode `UnifiedObsBatch` par $e_t = E[\\text{tok}_t] + W_{\\text{num}}\\operatorname{asinh}(x_{\\text{num},t})$."""
        tok_e = self.emb(obs.tokens)
        mask = obs.valid_mask.unsqueeze(-1).to(dtype=tok_e.dtype)
        num_e = self.num_proj(torch.asinh(obs.num_feats)) * mask
        out: Tensor = tok_e + num_e
        return out

    @staticmethod
    def select_last_valid(h: Tensor, valid_mask: Tensor) -> Tensor:
        """Extrait le dernier état valide causal de `h` `[B, T, S]` sans lire le padding."""
        # Position maximale où valid_mask == True (repli 0 si tout masqué)
        bsz, t_len, _ = h.shape
        pos = torch.arange(t_len, device=h.device).unsqueeze(0).expand(bsz, t_len)
        last_idx = (pos * valid_mask.long()).max(dim=1).values
        batch_idx = torch.arange(bsz, device=h.device)
        return h[batch_idx, last_idx, :]

    def decode_action(
        self,
        h_last: Tensor,
        obs: UnifiedObsBatch,
        deterministic: bool = False,
    ) -> RLVRAction:
        """Produit une `RLVRAction` complète, `log_prob` exact pour GRPO et `Kraft = 1`."""
        bsz = int(h_last.shape[0])
        mode_logits = self.mode_head(h_last).float().masked_fill(~obs.action_mask, -1e9)
        probs_mode = F.softmax(mode_logits, dim=-1)
        if deterministic:
            action_mode = probs_mode.argmax(dim=-1)
        else:
            action_mode = torch.multinomial(probs_mode, num_samples=1).squeeze(-1)
        log_p_mode = torch.log(
            probs_mode.gather(1, action_mode.unsqueeze(1)).squeeze(1).clamp(min=1e-9)
        )

        mu = torch.tanh(self.cont_mu(h_last).float())
        std = torch.exp(self.cont_logstd.clamp(min=-3.0, max=0.5)).unsqueeze(0).expand_as(mu)
        cont_raw = mu if deterministic else (mu + std * torch.randn_like(mu))
        cont_action = cont_raw.clamp(min=-1.0, max=1.0)
        log_p_cont = (
            -0.5
            * (((cont_action - mu) / std) ** 2 + 2.0 * torch.log(std) + math.log(2.0 * math.pi))
        ).sum(dim=-1)

        pred_next = self.pred_head(h_last).float()
        prog_logits = self.prog_head(h_last).float().view(bsz, MAX_PROG_LEN, VOCAB_SIZE_P2)
        prog_log_probs = F.log_softmax(prog_logits, dim=-1)
        if deterministic:
            prog_tokens = prog_logits.argmax(dim=-1)
        else:
            prog_probs = F.softmax(prog_logits, dim=-1).reshape(bsz * MAX_PROG_LEN, VOCAB_SIZE_P2)
            prog_tokens = torch.multinomial(prog_probs, num_samples=1).view(bsz, MAX_PROG_LEN)
        log_p_prog = prog_log_probs.gather(2, prog_tokens.unsqueeze(-1)).squeeze(-1).mean(dim=-1)

        is_sub = (action_mode == MODE_SUBMIT_HYPOTHESIS).float()
        total_log_p = log_p_mode + is_sub * log_p_prog + (1.0 - is_sub) * log_p_cont

        return RLVRAction(
            action_mode=action_mode,
            cont_action=cont_action,
            pred_next=pred_next,
            prog_tokens=prog_tokens,
            log_prob=total_log_p,
            probs_mode=probs_mode,
        )


@dataclass(frozen=True)
class NoExternalMemoryState:
    """État vide pour les témoins sans mémoire externe `M_t`."""

    step: int = 0


class RoPERLVRBaseline(nn.Module):
    """Témoin réel `RoPE` (`TransformerBlockRoPE` `c71`) sans `M_t`, iso-paramètres et `D4`."""

    def __init__(self, s_width: int = 64, n_layers: int = 2) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_layers = n_layers
        self.n_heads, self.head_dim = resolve_head_geometry(s_width)
        self.ffn_dim = 3 * s_width
        self.io_head = _UnifiedD4Head(s_width)
        self.layers = nn.ModuleList(
            [
                TransformerBlockRoPE(d_model=s_width, n_heads=self.n_heads, ffn_dim=self.ffn_dim)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(s_width)

    def init_memory(self, batch_size: int, device: torch.device) -> NoExternalMemoryState:
        del batch_size, device
        return NoExternalMemoryState(step=0)

    def store_verified(
        self, memory_state: NoExternalMemoryState, exp: VerifiedExperience
    ) -> NoExternalMemoryState:
        del exp
        return memory_state

    def update_slot_evidence(
        self, memory_state: NoExternalMemoryState, slot_likelihood: Tensor
    ) -> NoExternalMemoryState:
        del slot_likelihood
        return memory_state

    def act(
        self,
        obs: UnifiedObsBatch,
        memory_state: NoExternalMemoryState,
        n_loops: int = 4,
        deterministic: bool = False,
    ) -> tuple[RLVRAction, NoExternalMemoryState]:
        del n_loops
        h = self.io_head.encode_obs(obs)
        for layer in self.layers:
            assert isinstance(layer, TransformerBlockRoPE)
            h = layer(h)
        h_last = self.ln_f(self.io_head.select_last_valid(h, obs.valid_mask))
        action = self.io_head.decode_action(h_last, obs, deterministic=deterministic)
        return action, NoExternalMemoryState(step=memory_state.step + 1)


@dataclass(frozen=True)
class MSGDNRLVRState:
    """État récurrent $O(1)$ de `MSGDNRLVRBaseline` (`C185`, sans mémoire externe `M_t`)."""

    layer_states: tuple[Tensor | None, ...]


class MSGDNRLVRBaseline(nn.Module):
    """Témoin réel `MS-GDN` (`MSSHKDALayer` `c185`) sans `M_t`, iso-paramètres et `D4`."""

    def __init__(self, s_width: int = 64, n_layers: int = 2, chunk_size: int = 16) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_layers = n_layers
        self.n_heads, self.head_dim = resolve_head_geometry(s_width)
        self.io_head = _UnifiedD4Head(s_width)
        self.layers = nn.ModuleList(
            [
                MSSHKDALayer(
                    s_width=s_width,
                    chunk_size=chunk_size,
                    use_multiscale=True,
                    use_spherical=False,
                    use_delta=True,
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(s_width)

    def init_memory(self, batch_size: int, device: torch.device) -> MSGDNRLVRState:
        del batch_size, device
        return MSGDNRLVRState(layer_states=tuple(None for _ in range(self.n_layers)))

    def store_verified(
        self, memory_state: MSGDNRLVRState, exp: VerifiedExperience
    ) -> MSGDNRLVRState:
        del exp
        return memory_state

    def update_slot_evidence(
        self, memory_state: MSGDNRLVRState, slot_likelihood: Tensor
    ) -> MSGDNRLVRState:
        del slot_likelihood
        return memory_state

    def act(
        self,
        obs: UnifiedObsBatch,
        memory_state: MSGDNRLVRState,
        n_loops: int = 4,
        deterministic: bool = False,
    ) -> tuple[RLVRAction, MSGDNRLVRState]:
        del n_loops
        h = self.io_head.encode_obs(obs)
        next_states: list[Tensor | None] = []
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, MSSHKDALayer)
            h, st_out = layer(h, state=memory_state.layer_states[idx])
            next_states.append(st_out)
        h_last = self.ln_f(self.io_head.select_last_valid(h, obs.valid_mask))
        action = self.io_head.decode_action(h_last, obs, deterministic=deterministic)
        return action, MSGDNRLVRState(layer_states=tuple(next_states))


@dataclass(frozen=True)
class PBDRContRLSState:
    """Historique causal et paramètres RLS de `PBDRContPhysicsBaseline` (`C186`)."""

    obs_hist: Tensor  # FloatTensor [B, T, 4]
    act_hist: Tensor  # FloatTensor [B, T, 2]


class PBDRContPhysicsBaseline:
    """Témoin continu réel `C186` réutilisant `MahalanobisBayesianRLS` sur `phys_ctrl` (`B7`)."""

    def __init__(self, sigma2_slow: float = 1e-3, seed: int = 0) -> None:
        self.rls = MahalanobisBayesianRLS(sigma2_slow=sigma2_slow)
        self._rng = np.random.default_rng(seed)

    def init_memory(self, batch_size: int, device: torch.device) -> PBDRContRLSState:
        return PBDRContRLSState(
            obs_hist=torch.zeros((batch_size, 0, D_STATE), dtype=torch.float32, device=device),
            act_hist=torch.zeros((batch_size, 0, D_ACT), dtype=torch.float32, device=device),
        )

    def store_verified(
        self, memory_state: PBDRContRLSState, exp: VerifiedExperience
    ) -> PBDRContRLSState:
        del exp
        return memory_state

    def update_slot_evidence(
        self, memory_state: PBDRContRLSState, slot_likelihood: Tensor
    ) -> PBDRContRLSState:
        del slot_likelihood
        return memory_state

    def act(
        self,
        obs: UnifiedObsBatch,
        memory_state: PBDRContRLSState,
        n_loops: int = 4,
        deterministic: bool = False,
    ) -> tuple[RLVRAction, PBDRContRLSState]:
        del n_loops, deterministic
        bsz = obs.batch_size
        dev = obs.tokens.device
        cur_s = obs.num_feats[:, -4, :]  # [B, 4]
        tgt_s = obs.num_feats[:, -3, :]  # [B, 4]

        # Ajoute l'état courant à l'historique causal
        new_obs_hist = torch.cat([memory_state.obs_hist, cur_s.unsqueeze(1)], dim=1)
        t_cur = int(new_obs_hist.shape[1])

        u_out = torch.zeros((bsz, D_ACT), dtype=torch.float32, device=dev)
        pred_next = cur_s.clone()

        if t_cur <= 4:
            # Sonde active initiale (excitation orthogonale des 2 actionneurs pour identifier b1, b2)
            probe_pat = ((0.9, 0.0), (-0.9, 0.0), (0.0, 0.9), (0.0, -0.9))[t_cur - 1]
            u_out[:, 0] = probe_pat[0]
            u_out[:, 1] = probe_pat[1]
        else:
            # Utilise MahalanobisBayesianRLS (C186) sur les transitions observées pour suivre B7 !
            obs_prev = new_obs_hist[:, :-1, :]  # [B, T-1, 4]
            act_prev = memory_state.act_hist  # [B, T-1, 2]
            keys = torch.cat([obs_prev, act_prev], dim=-1)  # [B, T-1, 6]
            pred_slow = obs_prev.clone()  # modèle lent persistance -> RLS apprend Δs_t adaptatif
            pred_adapt, _ = self.rls.adapt_sequence(
                pred_slow.cpu(), new_obs_hist.cpu(), keys.cpu(), return_diagnostics=False
            )
            # Estime les gains locaux B = d(Δp)/du par régression pondérée sur les 6 derniers pas
            win = min(6, t_cur - 1)
            obs_w = new_obs_hist[:, -win - 1 :, :].cpu().numpy()
            act_w = memory_state.act_hist[:, -win:, :].cpu().numpy()
            cur_np = cur_s.cpu().numpy()
            tgt_np = tgt_s.cpu().numpy()
            pred_last = pred_adapt[:, -1, :].to(dev)
            pred_next = cur_s + (pred_last - obs_prev[:, -1, :])

            for b in range(bsz):
                # Caractéristiques [q1, p1, q2, p2, u1, u2, 1] -> Δs
                x_mat = np.concatenate(
                    [obs_w[b, :-1], act_w[b], np.ones((win, 1), dtype=np.float32)], axis=-1
                )
                y_mat = obs_w[b, 1:] - obs_w[b, :-1]
                reg = 1e-2 * np.eye(x_mat.shape[1], dtype=np.float64)
                w_loc = np.linalg.solve(x_mat.T @ x_mat + reg, x_mat.T @ y_mat)  # [7, 4]
                # Contrôle glissant 1 pas : minimise ||(s + f0 + u B) - s*||^2 + 0.05 ||u||^2
                # Sur dynamique 2nd ordre, cible une accélération PD désirée sur (p1, p2)
                dp_des = np.array(
                    [
                        1.4 * (tgt_np[b, 0] - cur_np[b, 0]) - 0.7 * cur_np[b, 1],
                        1.4 * (tgt_np[b, 2] - cur_np[b, 2]) - 0.7 * cur_np[b, 3],
                    ],
                    dtype=np.float64,
                )
                b_gain = w_loc[4:6, [1, 3]]  # [2, 2] : effet de (u1, u2) sur (Δp1, Δp2)
                f0_p = (np.concatenate([cur_np[b], np.zeros(2), np.ones(1)]) @ w_loc)[[1, 3]]
                rhs = dp_des - f0_p
                u_sol = np.linalg.solve(
                    b_gain.T @ b_gain + 0.02 * np.eye(2, dtype=np.float64),
                    b_gain.T @ rhs,
                )
                u_clip = np.clip(u_sol, -1.0, 1.0)
                u_out[b, 0] = float(u_clip[0])
                u_out[b, 1] = float(u_clip[1])
                x_cur = np.concatenate([cur_np[b], u_clip, np.ones(1)])
                pred_next[b] = torch.from_numpy((cur_np[b] + x_cur @ w_loc).astype(np.float32)).to(
                    dev
                )

        new_act_hist = torch.cat([memory_state.act_hist, u_out.unsqueeze(1)], dim=1)
        modes = torch.full((bsz,), MODE_PROBE_OR_CTRL, dtype=torch.long, device=dev)
        probs_mode = torch.zeros((bsz, N_ACTION_MODES), dtype=torch.float32, device=dev)
        probs_mode[:, MODE_PROBE_OR_CTRL] = 1.0
        prog_toks = torch.full((bsz, MAX_PROG_LEN), PAD_TOK, dtype=torch.long, device=dev)
        return (
            RLVRAction(
                action_mode=modes,
                cont_action=u_out,
                pred_next=pred_next,
                prog_tokens=prog_toks,
                log_prob=torch.zeros((bsz,), dtype=torch.float32, device=dev),
                probs_mode=probs_mode,
            ),
            PBDRContRLSState(obs_hist=new_obs_hist, act_hist=new_act_hist),
        )


@dataclass(frozen=True)
class OracleRLVRState:
    """Mémoire vivante exacte de `OracleRLVRBaseline` (AST + multi-régimes physiques)."""

    search_state: SearchMemoryState
    pbdr_state: PBDRContRLSState
    phys_regime_models: tuple[dict[int, np.ndarray], ...]
    phys_active_slot: tuple[int, ...]


class OracleRLVRBaseline:
    """Témoin plafond théorique sans accès à la vérité terrain (sonde active `P10` + `M_t` + `B7`)."""

    def __init__(self) -> None:
        self._search = PureSearchBaseline(use_lemma_memory=True, search_budget=512, seed=188)
        self._pbdr = PBDRContPhysicsBaseline(sigma2_slow=1e-3, seed=188)
        # Catalogue de lois conditionnelles (parité / seuil) pour synthèse après falsification de leurre
        self._cond_catalog: list[tuple[int, ...]] = [
            item[0] for item in (_DECOY_PARITY_ALL + _DECOY_THRESH_ALL)
        ]

    def init_memory(self, batch_size: int, device: torch.device) -> OracleRLVRState:
        return OracleRLVRState(
            search_state=self._search.init_memory(batch_size, device),
            pbdr_state=self._pbdr.init_memory(batch_size, device),
            phys_regime_models=tuple({} for _ in range(batch_size)),
            phys_active_slot=tuple(0 for _ in range(batch_size)),
        )

    def store_verified(
        self, memory_state: OracleRLVRState, exp: VerifiedExperience
    ) -> OracleRLVRState:
        return OracleRLVRState(
            search_state=self._search.store_verified(memory_state.search_state, exp),
            pbdr_state=memory_state.pbdr_state,
            phys_regime_models=memory_state.phys_regime_models,
            phys_active_slot=memory_state.phys_active_slot,
        )

    def update_slot_evidence(
        self, memory_state: OracleRLVRState, slot_likelihood: Tensor
    ) -> OracleRLVRState:
        return OracleRLVRState(
            search_state=self._search.update_slot_evidence(
                memory_state.search_state, slot_likelihood
            ),
            pbdr_state=memory_state.pbdr_state,
            phys_regime_models=memory_state.phys_regime_models,
            phys_active_slot=memory_state.phys_active_slot,
        )

    def act(
        self,
        obs: UnifiedObsBatch,
        memory_state: OracleRLVRState,
        n_loops: int = 4,
        deterministic: bool = False,
    ) -> tuple[RLVRAction, OracleRLVRState]:
        can_submit = obs.action_mask[:, MODE_SUBMIT_HYPOTHESIS]
        if not bool(can_submit.any()):
            act_p, next_pbdr = self._pbdr.act(
                obs, memory_state.pbdr_state, n_loops=n_loops, deterministic=deterministic
            )
            return (
                act_p,
                OracleRLVRState(
                    search_state=memory_state.search_state,
                    pbdr_state=next_pbdr,
                    phys_regime_models=memory_state.phys_regime_models,
                    phys_active_slot=memory_state.phys_active_slot,
                ),
            )

        # Régime AST : sonde active P10 (pair/impair + au-delà des seuils) puis synthèse exacte
        bsz = obs.batch_size
        dev = obs.tokens.device
        nums_np = obs.num_feats.detach().cpu().numpy()
        vm_np = obs.valid_mask.detach().cpu().numpy()
        st = memory_state.search_state
        new_io = [list(h) for h in st.io_seen]
        new_tried = [set(t) for t in st.tried]

        modes = torch.zeros((bsz,), dtype=torch.long, device=dev)
        probs_mode = torch.zeros((bsz, N_ACTION_MODES), dtype=torch.float32, device=dev)
        cont = torch.zeros((bsz, D_ACT), dtype=torch.float32, device=dev)
        prog_toks = torch.full((bsz, MAX_PROG_LEN), PAD_TOK, dtype=torch.long, device=dev)
        pred_next = obs.num_feats[:, -4, :].clone()

        # Sondes informatives garantissant la falsification rapide des leurres parité/seuil
        discriminating_probes = (1, 7, -3, 5, -5)

        for b in range(bsz):
            seen_set = set(new_io[b])
            for pos in range(OBS_LEN):
                if bool(vm_np[b, pos]):
                    pair = (
                        round(float(nums_np[b, pos, 0])),
                        round(float(nums_np[b, pos, 1])),
                    )
                    if pair not in seen_set:
                        new_io[b].append(pair)
                        seen_set.add(pair)

            seen_x = {p[0] for p in new_io[b]}
            # Sonde activement au moins 2 points discriminants (impair + grand positif) avant de soumettre
            next_probe = next((x for x in discriminating_probes[:2] if x not in seen_x), None)
            if next_probe is not None and obs.step_idx < obs.max_steps - 2:
                modes[b] = MODE_PROBE_OR_CTRL
                probs_mode[b, MODE_PROBE_OR_CTRL] = 1.0
                cont[b, 0] = float(next_probe) / float(PROBE_X_MAX)
                continue

            active_lem = {s: p for s, p in st.lemmas[b].items() if st.slot_alive[b].get(s, True)}
            # Recherche exacte sur compositions de lemmes actifs + atomiques + conditionnels
            cands = (
                self._search._enumerate_candidates(active_lem)
                + list(_ATOMIC_SHORT_CATALOG)
                + list(self._cond_catalog)
            )
            chosen: tuple[int, ...] | None = None
            for cand in cands:
                if cand in new_tried[b]:
                    continue
                if all(eval_rpn_program(cand, xv, lemmas=active_lem) == yv for xv, yv in new_io[b]):
                    chosen = cand
                    break

            if chosen is not None:
                new_tried[b].add(chosen)
                modes[b] = MODE_SUBMIT_HYPOTHESIS
                probs_mode[b, MODE_SUBMIT_HYPOTHESIS] = 1.0
                prog_toks[b] = torch.tensor(
                    _pad_program(chosen, MAX_PROG_LEN), dtype=torch.long, device=dev
                )
            else:
                # Sonde supplémentaire si aucune hypothèse ne correspond encore
                modes[b] = MODE_PROBE_OR_CTRL
                probs_mode[b, MODE_PROBE_OR_CTRL] = 1.0
                px = next((x for x in discriminating_probes if x not in seen_x), 9)
                cont[b, 0] = float(px) / float(PROBE_X_MAX)

        next_search = SearchMemoryState(
            lemmas=st.lemmas,
            slot_alive=st.slot_alive,
            io_seen=tuple(new_io),
            tried=tuple(new_tried),
        )
        return (
            RLVRAction(
                action_mode=modes,
                cont_action=cont,
                pred_next=pred_next,
                prog_tokens=prog_toks,
                log_prob=torch.zeros((bsz,), dtype=torch.float32, device=dev),
                probs_mode=probs_mode,
            ),
            OracleRLVRState(
                search_state=next_search,
                pbdr_state=memory_state.pbdr_state,
                phys_regime_models=memory_state.phys_regime_models,
                phys_active_slot=memory_state.phys_active_slot,
            ),
        )


def count_trainable_params_p2(model: nn.Module) -> int:
    """Compte exactement le nombre de paramètres entraînables d'un module PyTorch."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# 5. Harnais d'évaluation fermé (AST transfert M_t, B7 leurres, Physique A->B->A)
# =============================================================================


@torch.no_grad()
def run_closed_loop_episode[StateT](
    agent: RLVRAgentProtocol[StateT],
    env: RLVRHiddenEnv,
    load_initial_memory: bool = True,
    n_loops: int = 4,
    deterministic: bool = True,
) -> dict[str, float]:
    """Exécute un épisode complet en boucle fermée `act -> verifier -> store/revise M_t`."""
    obs = env.reset(expose_initial_lemmas=load_initial_memory)
    mem = agent.init_memory(env.batch_size, env.device)
    if load_initial_memory:
        init_exp = env.initial_verified_experience()
        if init_exp is not None:
            mem = agent.store_verified(mem, init_exp)

    step_rewards: list[float] = []
    step_rmses: list[float] = []
    kraft_max_err = 0.0
    min_slot_lik = 1.0
    last_diag: dict[str, float] = {}

    for _ in range(env.max_steps):
        action, mem = agent.act(obs, mem, n_loops=n_loops, deterministic=deterministic)
        k_err = float((action.probs_mode.sum(dim=-1) - 1.0).abs().max().item())
        kraft_max_err = max(kraft_max_err, k_err)
        fb = env.step(action)
        min_slot_lik = min(min_slot_lik, float(fb.slot_likelihood.min().item()))
        mem = agent.update_slot_evidence(mem, fb.slot_likelihood)
        if fb.new_experience is not None:
            mem = agent.store_verified(mem, fb.new_experience)
        step_rewards.append(float(fb.reward.mean().item()))
        if "rmse_h1" in fb.diagnostics:
            step_rmses.append(fb.diagnostics["rmse_h1"])
        last_diag = fb.diagnostics
        obs = fb.next_obs
        if bool(obs.done.all()):
            break

    out: dict[str, float] = {
        "mean_step_reward": float(sum(step_rewards) / max(1, len(step_rewards))),
        "final_reward": step_rewards[-1] if step_rewards else 0.0,
        "kraft_max_err": kraft_max_err,
        "min_slot_likelihood": min_slot_lik,
        **last_diag,
    }
    if env.regime == "phys_ctrl" and len(step_rewards) >= 12:
        t1 = env.max_steps // 3
        t2 = (2 * env.max_steps) // 3
        pre_b7 = step_rewards[min(6, t1 - 1) : t1]
        post_b7 = step_rewards[min(t1 + 6, t2 - 1) : t2]
        aba_ret = step_rewards[min(t2 + 4, len(step_rewards) - 1) :]
        pre_m = float(sum(pre_b7) / max(1, len(pre_b7)))
        post_m = float(sum(post_b7) / max(1, len(post_b7)))
        aba_m = float(sum(aba_ret) / max(1, len(aba_ret)))
        out["pre_b7_reward"] = pre_m
        out["post_b7_reward"] = post_m
        out["aba_return_reward"] = aba_m
        out["aba_bwt_delta"] = aba_m - pre_m
        out["mean_rmse_h1"] = float(sum(step_rmses) / max(1, len(step_rmses)))
    return out


@torch.no_grad()
def evaluate_c188_ast_transfer[StateT](
    agent: RLVRAgentProtocol[StateT],
    split: str = "test_hidden",
    suite: str = "ast_comp_ood",
    batch_size: int = 16,
    n_lemmas: int = 6,
    max_steps: int = 10,
    n_loops: int = 4,
    base_seed: int = 0,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Mesure le contrôle causal 0-shot `M_t` plein vs `M_t` vide à poids gelés (`#20` #4)."""
    env_full = build_ast_env(
        split,
        suite,
        batch_size,
        n_lemmas=n_lemmas,
        max_steps=max_steps,
        base_seed=base_seed,
        device=device,
    )
    env_empty = build_ast_env(
        split,
        suite,
        batch_size,
        n_lemmas=n_lemmas,
        max_steps=max_steps,
        base_seed=base_seed,
        device=device,
    )
    res_full = run_closed_loop_episode(agent, env_full, load_initial_memory=True, n_loops=n_loops)
    res_empty = run_closed_loop_episode(
        agent, env_empty, load_initial_memory=False, n_loops=n_loops
    )
    return {
        "solve_rate_with_mt": res_full["ood_exact_rate"],
        "solve_rate_no_mt": res_empty["ood_exact_rate"],
        "mt_transfer_gain": res_full["ood_exact_rate"] - res_empty["ood_exact_rate"],
        "probes_with_mt": res_full["mean_probes_used"],
        "probes_no_mt": res_empty["mean_probes_used"],
        "kraft_max_err": max(res_full["kraft_max_err"], res_empty["kraft_max_err"]),
    }


# =============================================================================
# 6. Vérification smoke intégrée & export du contrat JSON (`c188_bench_spec.json`)
# =============================================================================


def _verify_p2_disjoint_splits() -> dict[str, int]:
    """Vérifie 0 fuite de graines et 0 fuite sémantique entre `train`, `val` et `test_hidden`."""
    seeds_by_split: dict[str, set[int]] = {}
    sigs_by_split: dict[str, set[str]] = {}
    for split in ("train", "val", "test_hidden"):
        s_set: set[int] = set()
        fp_set: set[str] = set()
        lo, hi = SPLIT_SEED_RANGES_P2[split]
        for suite in ("ast_atomic", "ast_comp_id", "ast_comp_ood", "ast_decoy_b7"):
            env = build_ast_env(split, suite, batch_size=8, n_lemmas=6, base_seed=0)
            for sd in env.episode_seeds:
                assert lo <= sd <= hi
                s_set.add(sd)
            # Préfixe sémantique pur (avant _seed) pour détecter tout recouvrement sémantique
            for fp in env.fingerprints:
                fp_set.add(fp.split("_")[0] if suite in ("ast_atomic", "ast_decoy_b7") else fp)
        env_p = build_physics_env(split, batch_size=8, base_seed=0)
        for sd in env_p.episode_seeds:
            assert lo <= sd <= hi
            s_set.add(sd)
        fp_set.update(env_p.fingerprints)
        seeds_by_split[split] = s_set
        sigs_by_split[split] = fp_set

    seed_ov = (
        len(seeds_by_split["train"] & seeds_by_split["test_hidden"])
        + len(seeds_by_split["val"] & seeds_by_split["test_hidden"])
        + len(seeds_by_split["train"] & seeds_by_split["val"])
    )
    sem_ov = (
        len(sigs_by_split["train"] & sigs_by_split["test_hidden"])
        + len(sigs_by_split["val"] & sigs_by_split["test_hidden"])
        + len(sigs_by_split["train"] & sigs_by_split["val"])
    )
    assert seed_ov == 0, f"Fuite de graines P2 : {seed_ov}"
    assert sem_ov == 0, f"Fuite sémantique P2 : {sem_ov}"
    return {
        "seed_overlap_train_val_hidden": seed_ov,
        "semantic_overlap_train_val_hidden": sem_ov,
        "atomic_short_pool_train": len(_atomic_pool_for_split("train", short_only=True)),
        "atomic_short_pool_test_hidden": len(
            _atomic_pool_for_split("test_hidden", short_only=True)
        ),
        "atomic_ext_pool_test_hidden": len(_atomic_pool_for_split("test_hidden", short_only=False)),
    }


def _smoke_one_neural_p2[StateT](
    name: str,
    mdl: _TrainableRLVRAgent[StateT],
    n_params: int,
    env_ast: RLVRHiddenEnv,
    env_phys: RLVRHiddenEnv,
) -> dict[str, float]:
    """Vérifie le même réseau `D4` (0 `if domain`) sur AST + physique + gradient RLVR réel."""
    mdl.train()
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3)
    obs_a = env_ast.reset()
    mem_a = mdl.init_memory(env_ast.batch_size, env_ast.device)
    act_a, _ = mdl.act(obs_a, mem_a, n_loops=4, deterministic=False)
    fb_a = env_ast.step(act_a)

    obs_p = env_phys.reset()
    mem_p = mdl.init_memory(env_phys.batch_size, env_phys.device)
    act_p, _ = mdl.act(obs_p, mem_p, n_loops=4, deterministic=False)
    fb_p = env_phys.step(act_p)

    # Perte combinée RLVR (REINFORCE / GRPO) + prédiction dense préquentielle (AGENTS.md #2)
    loss_rlvr = -(act_a.log_prob * (fb_a.reward - fb_a.reward.mean())).mean()
    loss_pred = F.mse_loss(act_p.pred_next, fb_p.next_obs.num_feats[:, -4, :])
    loss = loss_rlvr + loss_pred
    opt.zero_grad(set_to_none=True)
    torch.autograd.backward(loss)
    grad_norm = float(
        sum(float(p.grad.norm().item() ** 2) for p in mdl.parameters() if p.grad is not None) ** 0.5
    )
    assert math.isfinite(grad_norm) and grad_norm > 0.0, f"Gradient invalide pour {name}"
    opt.step()

    mdl.eval()
    k_a = float((act_a.probs_mode.sum(dim=-1) - 1.0).abs().max().item())
    k_p = float((act_p.probs_mode.sum(dim=-1) - 1.0).abs().max().item())
    assert max(k_a, k_p) < 1e-5
    return {
        "params": float(n_params),
        "joint_loss": round(float(loss.item()), 4),
        "grad_norm": round(grad_norm, 4),
        "kraft_max_err": max(k_a, k_p),
    }


def run_p2_smoke_and_export_spec(out_path: Path = SPEC_OUT_PATH_P2) -> dict[str, object]:
    """Exécute la vérification smoke Palier 2 (`< 5 s`), valide `#20` et écrit le contrat JSON."""
    t0 = time.perf_counter()
    device = torch.device("cpu")

    # 1) Splits strictement disjoints (graines + signatures sémantiques)
    disjoint_inv = _verify_p2_disjoint_splits()

    # 2) `#20` #1 : amorce aléatoire > 0 sur atomiques, < 0.10 sans M_t sur composées profondes
    rand_agent = RandomExplorationBaseline(seed=188)
    env_atom_rand = build_ast_env("test_hidden", "ast_atomic", batch_size=32, max_steps=16)
    rand_atom_res = run_closed_loop_episode(
        rand_agent, env_atom_rand, load_initial_memory=False, deterministic=False
    )
    assert rand_atom_res["ood_exact_rate"] > 0.0, "Amorce aléatoire atomique nulle !"

    search_no_mt = PureSearchBaseline(use_lemma_memory=False, search_budget=96, seed=188)
    search_with_mt = PureSearchBaseline(use_lemma_memory=True, search_budget=96, seed=188)
    env_ood_nomt = build_ast_env(
        "test_hidden", "ast_comp_ood", batch_size=16, n_lemmas=6, max_steps=8
    )
    env_ood_mt = build_ast_env(
        "test_hidden", "ast_comp_ood", batch_size=16, n_lemmas=6, max_steps=8
    )
    res_search_nomt = run_closed_loop_episode(search_no_mt, env_ood_nomt, load_initial_memory=False)
    res_search_mt = run_closed_loop_episode(search_with_mt, env_ood_mt, load_initial_memory=True)
    assert res_search_nomt["ood_exact_rate"] < 0.10, (
        f"Loi composée OOD trop facile sans M_t : {res_search_nomt['ood_exact_rate']}"
    )
    assert res_search_mt["ood_exact_rate"] > res_search_nomt["ood_exact_rate"] + 0.50

    # 3) Oracle sur AST (atomique, composée OOD transfert M_t, leurre falsifiable B7) + contrôle causal
    oracle = OracleRLVRBaseline()
    oracle_atom = run_closed_loop_episode(
        oracle,
        build_ast_env("test_hidden", "ast_atomic", batch_size=16, max_steps=10),
        load_initial_memory=False,
    )
    oracle_transfer_ood = evaluate_c188_ast_transfer(
        oracle, split="test_hidden", suite="ast_comp_ood", batch_size=16, n_lemmas=6, max_steps=10
    )
    oracle_decoy_b7 = run_closed_loop_episode(
        oracle,
        build_ast_env("test_hidden", "ast_decoy_b7", batch_size=16, n_lemmas=6, max_steps=10),
        load_initial_memory=True,
    )
    assert oracle_atom["ood_exact_rate"] == 1.0
    assert oracle_transfer_ood["solve_rate_with_mt"] == 1.0
    assert oracle_transfer_ood["solve_rate_no_mt"] < 0.10
    assert oracle_transfer_ood["mt_transfer_gain"] > 0.90
    assert oracle_decoy_b7["decoy_falsified_rate"] == 1.0
    assert oracle_decoy_b7["min_slot_likelihood"] == 0.0
    assert oracle_decoy_b7["ood_exact_rate"] == 1.0

    # Contrôle causal vérificateur : exact vs permuté vs none sur soumissions hétérogènes (#30 #3)
    env_exact = build_ast_env(
        "test_hidden", "ast_atomic", batch_size=8, max_steps=6, verifier_mode="exact"
    )
    env_perm = build_ast_env(
        "test_hidden", "ast_atomic", batch_size=8, max_steps=6, verifier_mode="permuted"
    )
    env_none = build_ast_env(
        "test_hidden", "ast_atomic", batch_size=8, max_steps=6, verifier_mode="none"
    )
    _o_e, _o_p, _o_n = env_exact.reset(), env_perm.reset(), env_none.reset()
    # Soumet la vraie cible pour les indices pairs (reward=1.0) et une fausse loi pour impairs
    assert env_exact._ast_specs is not None
    mixed_progs = torch.stack(
        [
            torch.tensor(
                _pad_program(
                    env_exact._ast_specs[i].target_prog if i % 2 == 0 else _ATOMIC_SHORT_CATALOG[0],
                    MAX_PROG_LEN,
                ),
                dtype=torch.long,
                device=device,
            )
            for i in range(8)
        ],
        dim=0,
    )
    probs_sub = torch.zeros((8, N_ACTION_MODES), dtype=torch.float32, device=device)
    probs_sub[:, MODE_SUBMIT_HYPOTHESIS] = 1.0
    a_mixed = RLVRAction(
        action_mode=torch.full((8,), MODE_SUBMIT_HYPOTHESIS, dtype=torch.long, device=device),
        cont_action=torch.zeros((8, D_ACT), dtype=torch.float32, device=device),
        pred_next=torch.zeros((8, D_STATE), dtype=torch.float32, device=device),
        prog_tokens=mixed_progs,
        log_prob=torch.zeros((8,), dtype=torch.float32, device=device),
        probs_mode=probs_sub,
    )
    fb_e, fb_p, fb_n = env_exact.step(a_mixed), env_perm.step(a_mixed), env_none.step(a_mixed)
    assert float(fb_n.reward.abs().max().item()) == 0.0
    assert float(fb_e.reward.sum().item()) > 0.0
    assert abs(float(fb_e.reward.sum().item()) - float(fb_p.reward.sum().item())) < 1e-5
    assert not torch.equal(fb_e.reward, fb_p.reward), (
        "Permuted verifier doit permuter les récompenses !"
    )

    # 4) Physique continue non linéaire 4D OOD (vanderpol_duffing / quartic_coupled) + bascule A->B->A
    env_phys_rand = build_physics_env("test_hidden", batch_size=8, max_steps=48)
    env_phys_pbdr = build_physics_env("test_hidden", batch_size=8, max_steps=48)
    env_phys_search = build_physics_env("test_hidden", batch_size=8, max_steps=48)
    phys_rand = run_closed_loop_episode(
        RandomExplorationBaseline(seed=188),
        env_phys_rand,
        load_initial_memory=False,
        deterministic=False,
    )
    phys_search = run_closed_loop_episode(
        PureSearchBaseline(use_lemma_memory=False, seed=188),
        env_phys_search,
        load_initial_memory=False,
    )
    phys_c186 = run_closed_loop_episode(
        PBDRContPhysicsBaseline(sigma2_slow=1e-3, seed=188),
        env_phys_pbdr,
        load_initial_memory=False,
    )
    assert phys_c186["mean_step_reward"] > phys_rand["mean_step_reward"] + 0.10
    assert phys_c186["post_b7_reward"] > phys_search["post_b7_reward"]
    assert phys_c186["mean_rmse_h1"] < phys_rand["mean_rmse_h1"]
    assert phys_c186["min_slot_likelihood"] > 1e-5  # jamais 0.0 sur physique A->B->A (#26 #2)

    # 5) Témoins neuronaux D4 iso-paramètres (RoPE c71 & MS-GDN c185, zéro if domain)
    torch.manual_seed(188)
    iso_table: dict[str, dict[str, float | int]] = {}
    for s_w in (64, 144, 256):
        m_r = RoPERLVRBaseline(s_width=s_w, n_layers=2)
        m_g = MSGDNRLVRBaseline(s_width=s_w, n_layers=2)
        pr, pg = count_trainable_params_p2(m_r), count_trainable_params_p2(m_g)
        rel = abs(pr - pg) / float(pg)
        assert rel < 0.03, f"Écart iso-paramètres P2 trop grand à S={s_w}: {rel:.4f}"
        iso_table[f"S{s_w}"] = {
            "rope_params": pr,
            "msgdn_params": pg,
            "rel_diff_pct": round(100.0 * rel, 3),
        }

    rope_p2 = RoPERLVRBaseline(s_width=64, n_layers=2).to(device)
    msgdn_p2 = MSGDNRLVRBaseline(s_width=64, n_layers=2).to(device)
    env_n_ast = build_ast_env(
        "train", "ast_comp_id", batch_size=4, n_lemmas=6, max_steps=6, device=device
    )
    env_n_phys = build_physics_env("train", batch_size=4, max_steps=12, device=device)
    neural_smoke = {
        "rope_S64": _smoke_one_neural_p2(
            "rope_S64", rope_p2, count_trainable_params_p2(rope_p2), env_n_ast, env_n_phys
        ),
        "msgdn_S64": _smoke_one_neural_p2(
            "msgdn_S64", msgdn_p2, count_trainable_params_p2(msgdn_p2), env_n_ast, env_n_phys
        ),
    }

    elapsed_s = time.perf_counter() - t0
    spec_report: dict[str, object] = {
        "benchmark_id": "C188_UCLM_P2_RLVR_D4_HIDDEN",
        "version": "1.0",
        "unified_d4_contract": {
            "vocab_size": VOCAB_SIZE_P2,
            "d_num": D_NUM,
            "obs_len": OBS_LEN,
            "exp_len": EXP_LEN,
            "max_prog_len": MAX_PROG_LEN,
            "d_act": D_ACT,
            "d_state": D_STATE,
            "max_lemmas": MAX_LEMMAS,
            "protocol_class": "RLVRAgentProtocol[StateT]",
            "methods": ["init_memory", "store_verified", "update_slot_evidence", "act"],
            "verifier_modes": ["exact", "permuted", "none"],
        },
        "splits": {
            k: {"seed_min": lo, "seed_max": hi} for k, (lo, hi) in SPLIT_SEED_RANGES_P2.items()
        },
        "invariants": disjoint_inv,
        "baselines_iso_params": iso_table,
        "smoke_results": {
            "elapsed_sec": round(elapsed_s, 3),
            "ast_random_atomic_bootstrap": rand_atom_res,
            "ast_search_ood_no_mt": res_search_nomt,
            "ast_search_ood_with_mt": res_search_mt,
            "ast_oracle_atomic": oracle_atom,
            "ast_oracle_ood_transfer": oracle_transfer_ood,
            "ast_oracle_decoy_b7": oracle_decoy_b7,
            "phys_ood_random": phys_rand,
            "phys_ood_blind_pd": phys_search,
            "phys_ood_c186_rls": phys_c186,
            "neural_d4_smoke": neural_smoke,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(spec_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        f"C188 P2 BENCH SMOKE PASS ({elapsed_s:.2f}s) | "
        f"leak=({disjoint_inv['seed_overlap_train_val_hidden']},{disjoint_inv['semantic_overlap_train_val_hidden']}) | "
        f"AST rand_atom={rand_atom_res['ood_exact_rate']:.2f} "
        f"search_OOD(noMt={res_search_nomt['ood_exact_rate']:.2f} -> Mt={res_search_mt['ood_exact_rate']:.2f}) "
        f"oracle_OOD_gain={oracle_transfer_ood['mt_transfer_gain']:+.2f} "
        f"decoy_B7(fals={oracle_decoy_b7['decoy_falsified_rate']:.2f},ok={oracle_decoy_b7['ood_exact_rate']:.2f}) | "
        f"PHYS_OOD(A->B->A) rand={phys_rand['mean_step_reward']:.3f} "
        f"blind_PD(postB7={phys_search['post_b7_reward']:.3f}) "
        f"C186_RLS(mean={phys_c186['mean_step_reward']:.3f},postB7={phys_c186['post_b7_reward']:.3f},"
        f"abaBWT={phys_c186['aba_bwt_delta']:+.3f},rmse1={phys_c186['mean_rmse_h1']:.3f})",
        flush=True,
    )
    return spec_report


def main() -> None:
    """Point d'entrée CLI : exécute le smoke test Palier 2 et génère `c188_bench_spec.json`."""
    parser = argparse.ArgumentParser(description="C188 — Banc caché RLVR + Physique D4 Palier 2")
    parser.add_argument("--out", type=Path, default=SPEC_OUT_PATH_P2)
    args = parser.parse_args()
    run_p2_smoke_and_export_spec(out_path=args.out)


if __name__ == "__main__":
    main()
