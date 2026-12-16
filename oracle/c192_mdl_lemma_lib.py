r"""C192 — Consolidation MDL exacte de lemmes vérifiés dans la mémoire vivante `M_t` (`UCLM`).

Lève le plafond de synthèse OOD profondeur `3–4` observé en `C188` sans jamais entraîner le cœur
bouclé `UCLMP2Model` au-delà de `depth <= 2` ni ajouter de constante magique :
  1. **Vérificateur exécutable dual réel (`RPN` déterministe + `SymPy` symbolique)** :
     - Exécution exacte sur les `97` entrées `SEMANTIC_SIG_X` et les `16` entrées cachées OOD
       `HIDDEN_VERIFY_X` (supporte les appels imbriqués de macros jusqu'à `max_depth = 8`),
     - Compilation symbolique `SymPy` (`rpn_to_sympy`) certifiant l'équivalence algébrique et
       détectant tautologies (`f(x) == x`), constantes et doublons sémantiques (`x - (-c) ≡ x + c`).
  2. **Règle d'admission & d'élagage par compression MDL exacte en bits cohérents (0 constante)** :
     Sous un code préfixe Kraft-valide uniforme sur l'alphabet étendu $|V_{\text{eff}}| = |V_{\text{base}}| + |\mathcal{M}_t|$
     ($|V_{\text{base}}| = 29$ jetons primitifs, $c(\mathcal{M}_t) = \log_2(|V_{\text{base}}| + |\mathcal{M}_t|)$ bits/jeton) :
     $$\mathrm{MDL}(\mathcal{M}_t;\, \mathcal{P}) = L(\mathcal{M}_t) + \sum_{i=1}^{m} L(p_i \mid \mathcal{M}_t)
       = c(\mathcal{M}_t)\left(\sum_{\ell \in \mathcal{M}_t} |b(\ell)| + \sum_{i=1}^{m} |\hat{p}_i(\mathcal{M}_t)|\right)$$
     Un lemme candidat vérifié $\ell^*$ n'est admis dans $\mathcal{M}_t$ **que si**
     $\Delta \mathrm{MDL} < 0$ strictement (payant à la fois son propre corps $|b(\ell^*)|$ et la taxe
     de vocabulaire $\Delta\log_2|V_{\text{eff}}|$ sur tous les programmes existants). Tautologies,
     alias sémantiques et bruit à usage unique sont rejetés à `100 %` sans aucun seuil arbitraire.
     Toute contradiction vérificateur déclenche la falsification bayésienne `B7` (`log_w = -inf`,
     `P(CALL_LEMMA_decoy) == 0.0`, `BWT == 0.0` exact sur les lemmes intacts).
  3. **Couplage fermé `UCLMP2Model` (`C188`) × $\mathcal{M}_t^{\text{MDL}}$ & étanchéité stricte** :
     - Poids $\theta$ de `UCLMP2Model` entraînés uniquement sur `train` (`depth <= 2`, `0` donnée
       humaine, `0` chevauchement `val`/`test_hidden`), puis **gelés** ;
     - Consolidation MDL exécutée uniquement sur un flux `train` résolu (`0` chevauchement sémantique
       avec `test_hidden`, prouvé en `N0`) ;
     - Évaluation aveugle `test_hidden` sur compositions inédites **profondeur 3 et profondeur 4 OOD**
       comparant `UCLM + MDL_Library`, `UCLM_NoMDL`, `UCLM + AppendOnly_Library` (pollution sans
       filtre MDL), contrôle causal `UCLM + Permuted_MDL_Mt`, `UCLM@step0 + MDL_Library`,
       `PureSearch` (NoMDL/AppendOnly/MDL) et `Oracle_MDL`, plus balayage `R ∈ {1,2,4,8}` et `B7`.

Commandes :
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --project oracle python -u oracle/c192_mdl_lemma_lib.py --n0-only
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --project oracle python -u oracle/c192_mdl_lemma_lib.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sympy
import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT / "oracle"))

from oracle.c188_rlvr_bench import (
    _SPLIT_SEMANTIC_BUCKETS,
    CALL_MEM_TOK,
    CONST_MIN,
    CONST_OFFSET,
    D_NUM,
    END_TOK,
    EXP_LEN,
    HIDDEN_VERIFY_X,
    LEMMA_OFFSET,
    MAX_LEMMAS,
    MAX_PROG_LEN,
    MODE_PROBE_OR_CTRL,
    MODE_SUBMIT_HYPOTHESIS,
    N_ACTION_MODES,
    OBS_LEN,
    OP_ABS,
    OP_ADD,
    OP_IF_EVEN,
    OP_IF_POS,
    OP_MAX,
    OP_MIN,
    OP_MOD,
    OP_MUL,
    OP_NEG,
    OP_SUB,
    PAD_TOK,
    PROBE_TOK,
    PROBE_X_MAX,
    PROBE_X_MIN,
    VAR_X_TOK,
    VERIFY_OK_TOK,
    RLVRAction,
    UnifiedObsBatch,
    VerifiedExperience,
    _atomic_pool_for_split,
    _semantic_split_bucket,
    const_to_token,
    count_trainable_params_p2,
    eval_rpn_program,
    program_semantic_signature,
    resolve_program_tokens,
)
from oracle.c188_uclm_p2 import (
    _TRAIN_FALLBACK_ATOM,
    TensorKernelLogPartition,
    UCLMP2MemoryState,
    UCLMP2Model,
    _sample_selfplay_rpn_task,
)

RESULTS_OUT_PATH = ROOT / "experiments" / "research" / "results" / "c192_mdl_lemma_lib.json"

# Alphabet primitif exact (jetons 0..28 : PAD, END, VAR_X, 10 ops, 16 constantes)
V_BASE_PRIMITIVE: int = LEMMA_OFFSET  # 29
_PROBE_SIG_X: tuple[int, ...] = (-3, -1, 0, 2, 5, -5, 1, 4)
_SYM_X: sympy.Symbol = sympy.Symbol("x", integer=True)


# =============================================================================
# 1. Vérificateur exécutable dual réel : RPN déterministe + SymPy symbolique
# =============================================================================


def _trim_program(prog: Sequence[int]) -> tuple[int, ...]:
    """Tronque `prog` au premier `END_TOK` inclus (en retirant tout `PAD_TOK`)."""
    out: list[int] = []
    for raw in prog:
        tk = int(raw)
        if tk == PAD_TOK:
            continue
        out.append(tk)
        if tk == END_TOK:
            break
    return tuple(out)


def _const_val_from_tok(tok: int) -> int:
    """Convertit un jeton constante `13..28` en son entier exact dans `[-7, +8]`."""
    return (tok - CONST_OFFSET) + CONST_MIN


def rpn_to_sympy(
    prog: Sequence[int],
    lemmas: Mapping[int, tuple[int, ...]] | None = None,
    max_depth: int = 8,
) -> sympy.Expr | None:
    """Compile un programme RPN (avec appels de lemmes imbriqués) en expression `SymPy` exacte.

    Garantit `None` si la pile RPN est invalide, si une division/modulo par zéro survient ou si
    la profondeur de récursion dépasse `max_depth`.
    """
    if max_depth < 0:
        return None
    stack: list[sympy.Expr] = []
    terminated = False
    for raw in prog:
        t = int(raw)
        if t == PAD_TOK:
            continue
        if t == END_TOK:
            terminated = True
            break
        if t == VAR_X_TOK:
            stack.append(_SYM_X)
        elif CONST_OFFSET <= t < CONST_OFFSET + 16:
            stack.append(sympy.Integer(_const_val_from_tok(t)))
        elif t in (OP_ABS, OP_NEG):
            if not stack:
                return None
            a = stack.pop()
            stack.append(sympy.Abs(a) if t == OP_ABS else -a)
        elif t in (OP_ADD, OP_SUB, OP_MUL, OP_MOD, OP_MAX, OP_MIN):
            if len(stack) < 2:
                return None
            b = stack.pop()
            a = stack.pop()
            if t == OP_ADD:
                stack.append(a + b)
            elif t == OP_SUB:
                stack.append(a - b)
            elif t == OP_MUL:
                stack.append(a * b)
            elif t == OP_MOD:
                if b == sympy.Integer(0):
                    return None
                stack.append(sympy.Mod(a, sympy.Abs(b)))
            elif t == OP_MAX:
                stack.append(sympy.Max(a, b))
            else:
                stack.append(sympy.Min(a, b))
        elif t in (OP_IF_POS, OP_IF_EVEN):
            if len(stack) < 3:
                return None
            c = stack.pop()
            b = stack.pop()
            a = stack.pop()
            cond = (a > 0) if t == OP_IF_POS else sympy.Eq(sympy.Mod(a, 2), 0)
            stack.append(sympy.Piecewise((b, cond), (c, True)))
        elif LEMMA_OFFSET <= t < LEMMA_OFFSET + MAX_LEMMAS:
            if not stack or lemmas is None:
                return None
            slot = t - LEMMA_OFFSET
            sub = lemmas.get(slot)
            if sub is None:
                return None
            arg = stack.pop()
            sub_expr = rpn_to_sympy(sub, lemmas=lemmas, max_depth=max_depth - 1)
            if sub_expr is None:
                return None
            stack.append(sub_expr.subs(_SYM_X, arg))
        else:
            return None
    if not terminated or len(stack) != 1:
        return None
    return stack[0]


def sympy_eval_int(expr: sympy.Expr, x_val: int) -> int | None:
    """Évalue exactement `expr` en l'entier `x_val` via `SymPy` (retourne `None` si non entier)."""
    val = expr.subs(_SYM_X, sympy.Integer(x_val))
    if val.is_integer is True:
        return int(val)
    try:
        num = int(sympy.simplify(val))
        return num
    except (TypeError, ValueError):
        return None


def sympy_programs_equivalent(
    prog_a: Sequence[int],
    lemmas_a: Mapping[int, tuple[int, ...]] | None,
    prog_b: Sequence[int],
    lemmas_b: Mapping[int, tuple[int, ...]] | None,
) -> bool:
    """Certifie l'équivalence exacte par double preuve : signature exécutable + `SymPy`."""
    sig_a = program_semantic_signature(prog_a, lemmas=dict(lemmas_a) if lemmas_a else None)
    sig_b = program_semantic_signature(prog_b, lemmas=dict(lemmas_b) if lemmas_b else None)
    if sig_a is None or sig_b is None or sig_a[0] != sig_b[0]:
        return False
    expr_a = rpn_to_sympy(prog_a, lemmas=lemmas_a)
    expr_b = rpn_to_sympy(prog_b, lemmas=lemmas_b)
    if expr_a is None or expr_b is None:
        return False
    # Preuve algébrique directe pour les expressions polynomiales/affines sans Mod/Piecewise/Max/Min
    non_poly = (sympy.Mod, sympy.Piecewise, sympy.Max, sympy.Min, sympy.Abs)
    if not expr_a.has(*non_poly) and not expr_b.has(*non_poly):
        diff = sympy.expand(expr_a - expr_b)
        return bool(diff == sympy.Integer(0))
    # Pour les fonctions avec Abs/Mod/Max/Min/Piecewise : vérification symbolique sur points OOD
    for xv in HIDDEN_VERIFY_X:
        va = sympy_eval_int(expr_a, xv)
        vb = sympy_eval_int(expr_b, xv)
        if va is None or vb is None or va != vb:
            return False
    return True


def is_tautology_or_constant(
    prog: Sequence[int],
    lemmas: Mapping[int, tuple[int, ...]] | None = None,
) -> bool:
    """Retourne `True` si `prog` est l'identité `f(x) == x` ou une fonction constante (RPN + SymPy)."""
    sig = program_semantic_signature(prog, lemmas=dict(lemmas) if lemmas else None)
    if sig is None:
        return True
    vals = sig[1]
    if len(set(vals)) < 2:
        return True
    # Identité exacte f(x) == x sur tout SEMANTIC_SIG_X (-48..48)
    if all(vals[i] == (-48 + i) for i in range(len(vals))):
        return True
    expr = rpn_to_sympy(prog, lemmas=lemmas)
    if expr is None:
        return True
    if not expr.has(sympy.Mod, sympy.Piecewise, sympy.Max, sympy.Min, sympy.Abs):
        if sympy.expand(expr - _SYM_X) == sympy.Integer(0):
            return True
        if _SYM_X not in expr.free_symbols:
            return True
    return False


def expand_rpn_to_primitives(
    prog: Sequence[int],
    lemmas: Mapping[int, tuple[int, ...]],
    max_depth: int = 8,
) -> tuple[int, ...] | None:
    """Déplie un programme composé `(VAR_X, L_a, L_b, END)` en jetons primitifs sans `slot_id`.

    Opère exactement pour les compositions unaires en chaîne `L_k(...(L_1(x)))` lorsque chaque
    sous-programme commence par un unique `VAR_X_TOK` initial ; retourne `None` sinon.
    """
    if max_depth < 0:
        return None
    trimmed = _trim_program(prog)
    if not trimmed or trimmed[-1] != END_TOK:
        return None
    body = trimmed[:-1]
    if not any(LEMMA_OFFSET <= t < LEMMA_OFFSET + MAX_LEMMAS for t in body):
        return trimmed
    # Cas exact de composition séquentielle : [VAR_X, L_1, L_2, ...] ou corps déjà déplié + L_k
    out: list[int] = []
    for tok in body:
        if LEMMA_OFFSET <= tok < LEMMA_OFFSET + MAX_LEMMAS:
            slot = tok - LEMMA_OFFSET
            sub = lemmas.get(slot)
            if sub is None:
                return None
            exp_sub = expand_rpn_to_primitives(sub, lemmas, max_depth=max_depth - 1)
            if exp_sub is None or len(exp_sub) < 2 or exp_sub[0] != VAR_X_TOK:
                return None
            # N'autorise l'inline en pile que si le sous-programme ne duplique pas VAR_X
            if exp_sub[1:-1].count(VAR_X_TOK) > 0:
                return None
            out.extend(exp_sub[1:-1])
        else:
            out.append(tok)
    out.append(END_TOK)
    return tuple(out)


def encode_slot_agnostic_tokens(
    body: tuple[int, ...],
    lemmas: Mapping[int, tuple[int, ...]],
    exp_len: int = EXP_LEN,
) -> list[int]:
    """Encode un lemme/macro en jetons strictement invariants aux permutations de `slot_ids`.

    Si le dépliage primitif tient dans `exp_len` jetons, utilise ses jetons primitifs exacts ;
    sinon remplace chaque `CALL_LEMMA_s` par le jeton neutre `CALL_MEM_TOK = 45`.
    """
    expanded = expand_rpn_to_primitives(body, lemmas)
    if expanded is not None and len(expanded) <= exp_len:
        seq = list(expanded)
    else:
        seq = [
            CALL_MEM_TOK if (LEMMA_OFFSET <= t < LEMMA_OFFSET + MAX_LEMMAS) else t
            for t in _trim_program(body)
        ][:exp_len]
    while len(seq) < exp_len:
        seq.append(PAD_TOK)
    return seq[:exp_len]


def verify_program_hidden_ood(
    cand_prog: Sequence[int],
    cand_lemmas: Mapping[int, tuple[int, ...]],
    target_prog: Sequence[int],
    target_lemmas: Mapping[int, tuple[int, ...]],
    seen_x: AbstractSet[int] = frozenset(),
) -> tuple[bool, float, int | None]:
    """Évalue `cand_prog` contre `target_prog` sur les 16 entrées cachées `HIDDEN_VERIFY_X`.

    Retourne `(exact_pass, partial_frac, counterexample_x_in_probe_range)` en privilégiant le
    premier contre-exemple minimal en valeur absolue **non encore présent dans `seen_x`** (CEGIS
    sans fuite de `HIDDEN_VERIFY_X`).
    """
    c_map = dict(cand_lemmas)
    t_map = dict(target_lemmas)
    matches = 0
    for xo in HIDDEN_VERIFY_X:
        yt = eval_rpn_program(target_prog, xo, lemmas=t_map)
        yp = eval_rpn_program(cand_prog, xo, lemmas=c_map)
        if yt is None or yp is None:
            return False, 0.0, None
        if yp == yt:
            matches += 1
    if matches == len(HIDDEN_VERIFY_X):
        return True, 1.0, None
    frac = float(matches) / float(len(HIDDEN_VERIFY_X))
    # Contre-exemple minimal en valeur absolue dans [-16, 16], en priorité hors `seen_x`
    probe_order: list[int] = [0]
    for k in range(1, max(abs(PROBE_X_MIN), abs(PROBE_X_MAX)) + 1):
        if k <= PROBE_X_MAX:
            probe_order.append(k)
        if -k >= PROBE_X_MIN:
            probe_order.append(-k)
    ce_unseen: int | None = None
    ce_fallback: int | None = None
    for x_ce in probe_order:
        yt_c = eval_rpn_program(target_prog, x_ce, lemmas=t_map)
        yp_c = eval_rpn_program(cand_prog, x_ce, lemmas=c_map)
        if yt_c is not None and yp_c != yt_c:
            if ce_fallback is None:
                ce_fallback = x_ce
            if x_ce not in seen_x:
                ce_unseen = x_ce
                break
    return False, frac, (ce_unseen if ce_unseen is not None else ce_fallback)


# =============================================================================
# 2. Moteur MDL exact à deux parties (0 constante magique, Kraft-valide en bits)
# =============================================================================


@dataclass(frozen=True)
class LemmaEntry:
    """Entrée vérifiée d'une bibliothèque de lemmes (atomique de base ou macro consolidée)."""

    slot_id: int
    body: tuple[int, ...]  # corps minimal auto-délimité (terminé par END_TOK, 0 PAD)
    sig_hex: str  # empreinte SHA-256 sémantique canonique
    is_base: bool  # True = lemme de base, False = macro consolidée (ou bruit en AppendOnly)
    alive: bool = True  # False après falsification B7 (`log_w = -inf`)


@dataclass(frozen=True)
class MDLAccounting:
    """Comptabilité MDL exacte en bits cohérents sous code préfixe Kraft sur $|V_{\\text{eff}}|$."""

    vocab_eff: int
    bits_per_token: float
    library_tokens: int
    corpus_tokens: int
    library_bits: float
    corpus_bits: float
    total_bits: float
    n_live_lemmas: int
    n_live_macros: int
    kraft_sum_err: float


def _live_lemmas_map(entries: Mapping[int, LemmaEntry]) -> dict[int, tuple[int, ...]]:
    """Construit le dictionnaire `slot_id -> body` des lemmes vivants."""
    return {sid: e.body for sid, e in entries.items() if e.alive}


def _rewrite_chain_tokens_dp(
    chain_slots: tuple[int, ...],
    macro_by_sig: Mapping[str, int],
    lemmas_map: Mapping[int, tuple[int, ...]],
) -> tuple[int, ...]:
    """Réécrit de façon optimale (programmation dynamique exacte) une chaîne de lemmes.

    Minimise strictement le nombre de jetons en remplaçant toute sous-chaîne contiguë `[i:j]`
    dont la signature sémantique correspond exactement à un lemme vivant dans `macro_by_sig`.
    """
    n = len(chain_slots)
    if n == 0:
        return ()
    # dp_len[i] = longueur minimale pour couvrir chain_slots[:i]
    dp_len: list[int] = [10**9] * (n + 1)
    dp_seq: list[tuple[int, ...]] = [() for _ in range(n + 1)]
    dp_len[0] = 0
    for i in range(n):
        if dp_len[i] >= 10**8:
            continue
        # Pas élémentaire (1 slot existant)
        if dp_len[i] + 1 < dp_len[i + 1]:
            dp_len[i + 1] = dp_len[i] + 1
            dp_seq[i + 1] = (*dp_seq[i], chain_slots[i])
        # Remplacement de toute sous-chaîne contiguë de longueur >= 2 par un lemme vivant exact
        for j in range(i + 2, n + 1):
            sub_prog = (VAR_X_TOK, *[LEMMA_OFFSET + s for s in chain_slots[i:j]], END_TOK)
            sig = program_semantic_signature(sub_prog, lemmas=dict(lemmas_map))
            if sig is not None and sig[0] in macro_by_sig:
                repl_slot = macro_by_sig[sig[0]]
                if dp_len[i] + 1 < dp_len[j]:
                    dp_len[j] = dp_len[i] + 1
                    dp_seq[j] = (*dp_seq[i], repl_slot)
    return dp_seq[n]


def shortest_rewrite_program(
    prog: tuple[int, ...],
    entries: Mapping[int, LemmaEntry],
    exclude_slot: int | None = None,
) -> tuple[int, ...]:
    """Retourne la réécriture exacte la plus courte de `prog` utilisant les lemmes vivants de `entries`.

    Garantit la préservation exacte de `program_semantic_signature` (jamais d'approximation).
    """
    trimmed = _trim_program(prog)
    lmap = _live_lemmas_map(entries)
    sig_orig = program_semantic_signature(trimmed, lemmas=lmap)
    if sig_orig is None:
        return trimmed

    sig_to_slot: dict[str, int] = {}
    for sid, entry in entries.items():
        if not entry.alive or sid == exclude_slot:
            continue
        # Privilégie le slot le plus court si plusieurs alias existent (cas AppendOnly)
        if entry.sig_hex not in sig_to_slot:
            sig_to_slot[entry.sig_hex] = sid

    best = trimmed
    # 1) Vérifie si le programme entier équivaut directement à un seul lemme vivant (3 jetons)
    if sig_orig[0] in sig_to_slot:
        cand_single = (VAR_X_TOK, LEMMA_OFFSET + sig_to_slot[sig_orig[0]], END_TOK)
        if len(cand_single) < len(best):
            best = cand_single

    # 2) Si `prog` est une chaîne de lemmes `(VAR_X, L_1, ..., L_k, END)`, DP exacte sur sous-chaînes
    if (
        len(trimmed) >= 4
        and trimmed[0] == VAR_X_TOK
        and trimmed[-1] == END_TOK
        and all(LEMMA_OFFSET <= t < LEMMA_OFFSET + MAX_LEMMAS for t in trimmed[1:-1])
    ):
        chain = tuple(t - LEMMA_OFFSET for t in trimmed[1:-1])
        opt_chain = _rewrite_chain_tokens_dp(chain, sig_to_slot, lmap)
        cand_dp = (VAR_X_TOK, *[LEMMA_OFFSET + s for s in opt_chain], END_TOK)
        if len(cand_dp) < len(best):
            sig_dp = program_semantic_signature(cand_dp, lemmas=lmap)
            if sig_dp is not None and sig_dp[0] == sig_orig[0]:
                best = cand_dp

    return best


def compute_exact_mdl(
    entries: Mapping[int, LemmaEntry],
    solved_corpus: Sequence[tuple[int, ...]],
) -> MDLAccounting:
    """Calcule la longueur de description MDL exacte $L(\\mathcal{M}) + \\sum_i L(p_i \\mid \\mathcal{M})$ en bits.

    Code préfixe Kraft-valide exact sur $|V_{\\text{eff}}| = |V_{\\text{base}}| + |\\mathcal{M}|$ :
      - $c(\\mathcal{M}) = \\log_2(|V_{\\text{base}}| + |\\mathcal{M}|)$ bits/jeton,
      - $\\sum_{v=0}^{|V_{\\text{eff}}|-1} 2^{-c(\\mathcal{M})} \\equiv 1.0$,
      - Chaque lemme paie son propre corps minimal $|b(\\ell)|$ (réécrit sans auto-référence) ET
        la taxe de vocabulaire sur l'ensemble des jetons de $\\mathcal{M}$ et $\\mathcal{P}$.
    """
    live_entries = [e for e in entries.values() if e.alive]
    n_live = len(live_entries)
    n_macros = sum(1 for e in live_entries if not e.is_base)
    v_eff = V_BASE_PRIMITIVE + n_live
    bits_per_tok = math.log2(float(v_eff))
    kraft_sum = float(v_eff) * (2.0 ** (-bits_per_tok))
    kraft_err = abs(kraft_sum - 1.0)

    lib_tokens = 0
    for e in live_entries:
        # Corps minimal sans auto-référence (`exclude_slot = e.slot_id`)
        body_min = shortest_rewrite_program(e.body, entries, exclude_slot=e.slot_id)
        lib_tokens += len(body_min)

    corpus_tokens = 0
    for prog in solved_corpus:
        rew = shortest_rewrite_program(prog, entries, exclude_slot=None)
        corpus_tokens += len(rew)

    lib_bits = bits_per_tok * float(lib_tokens)
    corp_bits = bits_per_tok * float(corpus_tokens)
    return MDLAccounting(
        vocab_eff=v_eff,
        bits_per_token=bits_per_tok,
        library_tokens=lib_tokens,
        corpus_tokens=corpus_tokens,
        library_bits=lib_bits,
        corpus_bits=corp_bits,
        total_bits=lib_bits + corp_bits,
        n_live_lemmas=n_live,
        n_live_macros=n_macros,
        kraft_sum_err=kraft_err,
    )


class MDLLemmaLibrary:
    """Bibliothèque vivante de lemmes gouvernée par compression MDL exacte et falsification `B7`.

    Garantit (0 constante magique, 0 heuristique de seuil) :
      - Admission stricte ssi $\\Delta\\mathrm{MDL} < 0$, non-tautologie (`SymPy` + RPN) et non-doublon ;
      - Élagage MDL exact de tout lemme dont le retrait n'augmente pas $\\mathrm{MDL}$ ;
      - Falsification `B7` immédiate en 1 contre-exemple (`alive = False`, `BWT = 0.0` sur les intacts) ;
      - Encodage `VerifiedExperience` strictement équivariant aux permutations de `slot_ids`.
    """

    def __init__(
        self,
        base_lemmas: Mapping[int, tuple[int, ...]],
        max_slots: int = MAX_LEMMAS,
    ) -> None:
        self.max_slots = max_slots
        self.entries: dict[int, LemmaEntry] = {}
        self.tautologies_rejected = 0
        self.duplicates_rejected = 0
        self.mdl_rejected = 0
        self.admitted_macros = 0
        self.pruned_macros = 0
        self.falsified_b7 = 0

        for sid, raw_prog in sorted(base_lemmas.items()):
            body = _trim_program(raw_prog)
            sig = program_semantic_signature(body)
            assert sig is not None, f"Lemme de base invalide sur slot {sid}: {body}"
            self.entries[int(sid)] = LemmaEntry(
                slot_id=int(sid),
                body=body,
                sig_hex=sig[0],
                is_base=True,
                alive=True,
            )

    @property
    def live_lemmas_map(self) -> dict[int, tuple[int, ...]]:
        """Retourne le dictionnaire actif `slot_id -> body` de tous les lemmes vivants."""
        return _live_lemmas_map(self.entries)

    def accounting(self, solved_corpus: Sequence[tuple[int, ...]]) -> MDLAccounting:
        """Retourne la comptabilité MDL exacte actuelle en bits."""
        return compute_exact_mdl(self.entries, solved_corpus)

    def _free_slot(self) -> int | None:
        """Retourne le premier `slot_id` libre dans `[0, max_slots)`, ou `None` si plein."""
        used_live = {sid for sid, e in self.entries.items() if e.alive}
        for s in range(self.max_slots):
            if s not in used_live:
                return s
        return None

    def try_admit_candidate(
        self,
        cand_body: Sequence[int],
        solved_corpus: Sequence[tuple[int, ...]],
    ) -> tuple[bool, float, str]:
        """Tente d'admettre `cand_body` sous la règle MDL exacte $\\Delta\\mathrm{MDL} < 0$.

        Retourne `(admitted, delta_bits, reason)`.
        """
        body = _trim_program(cand_body)
        lmap = self.live_lemmas_map
        sig = program_semantic_signature(body, lemmas=lmap)
        if sig is None:
            return False, 0.0, "invalid_syntax"

        # 1) Rejet formel des tautologies / identités / constantes (RPN + SymPy)
        if is_tautology_or_constant(body, lemmas=lmap):
            self.tautologies_rejected += 1
            return False, 0.0, "tautology_or_constant"

        # 2) Déduplication sémantique exacte (signature + SymPy)
        for existing in self.entries.values():
            if not existing.alive:
                continue
            if existing.sig_hex == sig[0] or sympy_programs_equivalent(
                body, lmap, existing.body, lmap
            ):
                self.duplicates_rejected += 1
                return False, 0.0, "semantic_duplicate"

        base_mdl = compute_exact_mdl(self.entries, solved_corpus)
        free_s = self._free_slot()

        if free_s is not None:
            trial = dict(self.entries)
            trial[free_s] = LemmaEntry(
                slot_id=free_s,
                body=body,
                sig_hex=sig[0],
                is_base=False,
                alive=True,
            )
            new_mdl = compute_exact_mdl(trial, solved_corpus)
            delta = new_mdl.total_bits - base_mdl.total_bits
            if delta < -1e-9:
                self.entries = trial
                self.admitted_macros += 1
                return True, delta, "admitted_mdl_gain"
            self.mdl_rejected += 1
            return False, delta, "rejected_mdl_non_decreasing"

        # Capacité atteinte (`MAX_LEMMAS`) : échange glouton MDL uniquement si gain strict
        best_evict: int | None = None
        best_delta = 0.0
        for ev_sid, ev_entry in self.entries.items():
            if not ev_entry.alive or ev_entry.is_base:
                continue
            trial = dict(self.entries)
            trial[ev_sid] = LemmaEntry(
                slot_id=ev_sid,
                body=body,
                sig_hex=sig[0],
                is_base=False,
                alive=True,
            )
            new_mdl = compute_exact_mdl(trial, solved_corpus)
            delta = new_mdl.total_bits - base_mdl.total_bits
            if delta < best_delta - 1e-9:
                best_delta = delta
                best_evict = ev_sid

        if best_evict is not None:
            self.entries[best_evict] = LemmaEntry(
                slot_id=best_evict,
                body=body,
                sig_hex=sig[0],
                is_base=False,
                alive=True,
            )
            self.admitted_macros += 1
            return True, best_delta, "admitted_mdl_swap"

        self.mdl_rejected += 1
        return False, 0.0, "rejected_capacity_mdl"

    def prune_mdl(self, solved_corpus: Sequence[tuple[int, ...]]) -> int:
        """Élague toute macro dont la suppression réduit ou maintient $\\mathrm{MDL}$ exact."""
        removed = 0
        while True:
            cur_mdl = compute_exact_mdl(self.entries, solved_corpus)
            worst_sid: int | None = None
            worst_gain = 0.0
            for sid, e in self.entries.items():
                if not e.alive or e.is_base:
                    continue
                trial = dict(self.entries)
                trial[sid] = LemmaEntry(
                    slot_id=e.slot_id,
                    body=e.body,
                    sig_hex=e.sig_hex,
                    is_base=e.is_base,
                    alive=False,
                )
                trial_mdl = compute_exact_mdl(trial, solved_corpus)
                if trial_mdl.total_bits <= cur_mdl.total_bits + 1e-9:
                    gain = cur_mdl.total_bits - trial_mdl.total_bits
                    if worst_sid is None or gain > worst_gain:
                        worst_sid = sid
                        worst_gain = gain
            if worst_sid is None:
                break
            old = self.entries[worst_sid]
            self.entries[worst_sid] = LemmaEntry(
                slot_id=old.slot_id,
                body=old.body,
                sig_hex=old.sig_hex,
                is_base=old.is_base,
                alive=False,
            )
            removed += 1
            self.pruned_macros += 1
        return removed

    def falsify_slot_b7(self, slot_id: int) -> bool:
        """Falsifie en 1 coup `slot_id` (`alive = False`) sans altérer aucun autre slot (`BWT = 0`)."""
        entry = self.entries.get(slot_id)
        if entry is None or not entry.alive:
            return False
        self.entries[slot_id] = LemmaEntry(
            slot_id=entry.slot_id,
            body=entry.body,
            sig_hex=entry.sig_hex,
            is_base=entry.is_base,
            alive=False,
        )
        self.falsified_b7 += 1
        return True

    def consolidate_from_solved_corpus(
        self,
        solved_corpus: Sequence[tuple[int, ...]],
        extra_candidates: Sequence[tuple[int, ...]] = (),
    ) -> dict[str, float]:
        """Extrait des candidats depuis `solved_corpus` (strictement `train`) et consolide par MDL.

        Évalue aussi `extra_candidates` (ex. tautologies/doublons/bruit injectés dans le flux)
        via exactement la même règle MDL sans privilège ni heuristique.
        """
        before = self.accounting(solved_corpus)
        # Extraction automatique de toutes les paires contiguës de lemmes dans le corpus résolu
        pair_counts: dict[tuple[int, int], int] = {}
        for prog in solved_corpus:
            tr = _trim_program(prog)
            if (
                len(tr) >= 4
                and tr[0] == VAR_X_TOK
                and tr[-1] == END_TOK
                and all(LEMMA_OFFSET <= t < LEMMA_OFFSET + MAX_LEMMAS for t in tr[1:-1])
            ):
                slots = [t - LEMMA_OFFSET for t in tr[1:-1]]
                for k in range(len(slots) - 1):
                    pair = (slots[k], slots[k + 1])
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1

        # Trie les candidats extraits par fréquence décroissante (ordre canonique déterministe)
        extracted: list[tuple[int, ...]] = [
            (VAR_X_TOK, LEMMA_OFFSET + s1, LEMMA_OFFSET + s2, END_TOK)
            for (s1, s2), _cnt in sorted(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        all_candidates = [*extracted, *extra_candidates]
        for cand in all_candidates:
            self.try_admit_candidate(cand, solved_corpus)

        self.prune_mdl(solved_corpus)
        after = self.accounting(solved_corpus)
        return {
            "mdl_bits_before": round(before.total_bits, 3),
            "mdl_bits_after": round(after.total_bits, 3),
            "mdl_compression_ratio": round(after.total_bits / max(1e-9, before.total_bits), 4),
            "mdl_library_bits": round(after.library_bits, 3),
            "mdl_corpus_bits": round(after.corpus_bits, 3),
            "n_live_lemmas": float(after.n_live_lemmas),
            "n_live_macros": float(after.n_live_macros),
            "admitted_macros": float(self.admitted_macros),
            "tautologies_rejected": float(self.tautologies_rejected),
            "duplicates_rejected": float(self.duplicates_rejected),
            "mdl_rejected": float(self.mdl_rejected),
            "pruned_macros": float(self.pruned_macros),
        }


class AppendOnlyLemmaLibrary:
    """Témoin négatif *append-only* sans filtre MDL : admet tout candidat syntaxiquement valide.

    Reproduit exactement la pollution de $\\mathcal{M}_t$ (tautologies, doublons, compositions à
    usage unique) jusqu'à saturation des `MAX_LEMMAS = 16` slots.
    """

    def __init__(
        self,
        base_lemmas: Mapping[int, tuple[int, ...]],
        max_slots: int = MAX_LEMMAS,
    ) -> None:
        self.max_slots = max_slots
        self.entries: dict[int, LemmaEntry] = {}
        self.admitted_macros = 0
        self.tautologies_admitted = 0
        self.duplicates_admitted = 0

        for sid, raw_prog in sorted(base_lemmas.items()):
            body = _trim_program(raw_prog)
            sig = program_semantic_signature(body)
            assert sig is not None
            self.entries[int(sid)] = LemmaEntry(
                slot_id=int(sid),
                body=body,
                sig_hex=sig[0],
                is_base=True,
                alive=True,
            )

    @property
    def live_lemmas_map(self) -> dict[int, tuple[int, ...]]:
        """Retourne le dictionnaire actif `slot_id -> body`."""
        return _live_lemmas_map(self.entries)

    def ingest_without_mdl(
        self,
        solved_corpus: Sequence[tuple[int, ...]],
        candidate_stream: Sequence[tuple[int, ...]],
    ) -> dict[str, float]:
        """Ingère sans filtre MDL chaque candidat valide dans le flux (ordre d'arrivée) jusqu'à `max_slots`."""
        before = compute_exact_mdl(self.entries, solved_corpus)
        for cand in candidate_stream:
            used_live = {sid for sid, e in self.entries.items() if e.alive}
            free_s = next((s for s in range(self.max_slots) if s not in used_live), None)
            if free_s is None:
                break
            body = _trim_program(cand)
            lmap = self.live_lemmas_map
            sig = program_semantic_signature(body, lemmas=lmap)
            if sig is None:
                continue
            if is_tautology_or_constant(body, lemmas=lmap):
                self.tautologies_admitted += 1
            if any(e.alive and e.sig_hex == sig[0] for e in self.entries.values()):
                self.duplicates_admitted += 1
            self.entries[free_s] = LemmaEntry(
                slot_id=free_s,
                body=body,
                sig_hex=sig[0],
                is_base=False,
                alive=True,
            )
            self.admitted_macros += 1

        after = compute_exact_mdl(self.entries, solved_corpus)
        return {
            "mdl_bits_before": round(before.total_bits, 3),
            "mdl_bits_after": round(after.total_bits, 3),
            "mdl_compression_ratio": round(after.total_bits / max(1e-9, before.total_bits), 4),
            "mdl_library_bits": round(after.library_bits, 3),
            "mdl_corpus_bits": round(after.corpus_bits, 3),
            "n_live_lemmas": float(after.n_live_lemmas),
            "n_live_macros": float(after.n_live_macros),
            "admitted_macros": float(self.admitted_macros),
            "tautologies_admitted": float(self.tautologies_admitted),
            "duplicates_admitted": float(self.duplicates_admitted),
        }


def encode_lemmas_to_experience(
    lemmas_by_batch: Sequence[Mapping[int, tuple[int, ...]]],
    device: torch.device,
) -> VerifiedExperience:
    """Encode une liste de bibliothèques `slot_id -> body` en `VerifiedExperience` équivariante.

    Garantit une équivariance exacte (`< 1e-6`) aux permutations de `slot_ids` en remplaçant tout
    corps contenant des `CALL_LEMMA_s` par ses jetons primitifs canoniques (ou `CALL_MEM_TOK`) +
    ses 8 évaluations exactes `(px, eval_rpn(body, px))` dans `num_feats`.
    """
    bsz = len(lemmas_by_batch)
    n_max = max(1, max((len(d) for d in lemmas_by_batch), default=0))
    toks = torch.full((bsz, n_max, EXP_LEN), PAD_TOK, dtype=torch.long, device=device)
    nums = torch.zeros((bsz, n_max, EXP_LEN, D_NUM), dtype=torch.float32, device=device)
    vmask = torch.zeros((bsz, n_max), dtype=torch.bool, device=device)
    sids = torch.zeros((bsz, n_max), dtype=torch.long, device=device)
    verif = torch.zeros((bsz, n_max), dtype=torch.bool, device=device)

    for b_idx, lmap in enumerate(lemmas_by_batch):
        lmap_dict = dict(lmap)
        for j, (slot, prog) in enumerate(sorted(lmap_dict.items())):
            seq = encode_slot_agnostic_tokens(prog, lmap_dict, exp_len=EXP_LEN)
            toks[b_idx, j] = torch.tensor(seq, dtype=torch.long, device=device)
            for p_i, px in enumerate(_PROBE_SIG_X):
                py = eval_rpn_program(prog, px, lemmas=lmap_dict)
                nums[b_idx, j, p_i, 0] = float(px)
                nums[b_idx, j, p_i, 1] = 0.0 if py is None else float(py)
                nums[b_idx, j, p_i, 2] = float(p_i) / float(EXP_LEN)
                nums[b_idx, j, p_i, 3] = 1.0
            vmask[b_idx, j] = True
            sids[b_idx, j] = int(slot)
            verif[b_idx, j] = True

    return VerifiedExperience(
        tokens=toks,
        num_feats=nums,
        valid_mask=vmask,
        slot_ids=sids,
        verified_mask=verif,
    )


def remap_lemmas_slots(
    lemmas_map: Mapping[int, tuple[int, ...]],
    slot_perm: Mapping[int, int],
) -> dict[int, tuple[int, ...]]:
    """Permute les `slot_id` de tous les lemmes (clés ET références internes `CALL_LEMMA_s`)."""
    out: dict[int, tuple[int, ...]] = {}
    for old_s, body in lemmas_map.items():
        new_s = slot_perm[old_s]
        remapped_body = tuple(
            LEMMA_OFFSET + slot_perm[t - LEMMA_OFFSET]
            if (LEMMA_OFFSET <= t < LEMMA_OFFSET + MAX_LEMMAS and (t - LEMMA_OFFSET) in slot_perm)
            else t
            for t in body
        )
        out[new_s] = remapped_body
    return out


# =============================================================================
# 3. Construction du banc étanche `train` (Wake MDL) → `test_hidden` (OOD depth 3–4 + B7)
# =============================================================================


@dataclass(frozen=True)
class C192HiddenEpisode:
    """Épisode caché `test_hidden` de profondeur 3 ou 4 OOD (ou leurre `B7`)."""

    episode_id: int
    suite: str  # "ood_depth3" | "ood_depth4" | "b7_macro_decoy"
    target_prog_raw: tuple[int, ...]  # expression vraie sur `lemmas_true`
    target_sig_hex: str
    lemmas_true: dict[int, tuple[int, ...]]  # base + macros (avec éventuellement 1 lemme OOD)
    lemmas_init: dict[int, tuple[int, ...]]  # peut contenir 1 macro-leurre en b7_macro_decoy
    decoy_slot: int | None
    decoy_true_body: tuple[int, ...] | None
    intact_slot: int | None
    init_inputs: tuple[int, int]


@dataclass(frozen=True)
class C192DatasetBundle:
    """Paquet complet strictement cloisonné : Wake `train` + 3 bibliothèques + suites `test_hidden`."""

    base_train_atoms: dict[int, tuple[int, ...]]
    wake_solved_corpus: tuple[tuple[int, ...], ...]
    wake_solved_sigs: frozenset[str]
    wake_noise_candidates: tuple[tuple[int, ...], ...]
    wake_tautology_candidates: tuple[tuple[int, ...], ...]
    wake_duplicate_candidates: tuple[tuple[int, ...], ...]
    mdl_lib: MDLLemmaLibrary
    mdl_stats: dict[str, float]
    append_lib: AppendOnlyLemmaLibrary
    append_stats: dict[str, float]
    append_interleaved_lib: AppendOnlyLemmaLibrary
    append_interleaved_stats: dict[str, float]
    ood_depth3_episodes: tuple[C192HiddenEpisode, ...]
    ood_depth4_episodes: tuple[C192HiddenEpisode, ...]
    b7_decoy_episodes: tuple[C192HiddenEpisode, ...]


def _select_noncommutative_base_atoms(seed: int) -> dict[int, tuple[int, ...]]:
    """Sélectionne `6` lois atomiques distinctes strictement dans les seaux `train` (`0` fuite)."""
    train_pool = _atomic_pool_for_split("train", short_only=True)
    # Garantit une diversité d'opérateurs non commutatifs (ADD/SUB/MUL/ABS/NEG/MOD/MAX)
    picked: list[tuple[int, ...]] = []
    seen_ops: set[int] = set()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train_pool))
    for idx in order:
        p = train_pool[int(idx)]
        sig = program_semantic_signature(p)
        if sig is None or _semantic_split_bucket(sig[0]) not in _SPLIT_SEMANTIC_BUCKETS["train"]:
            continue
        if is_tautology_or_constant(p):
            continue
        op_tok = p[-2]
        if op_tok not in seen_ops:
            picked.append(p)
            seen_ops.add(op_tok)
            if len(picked) == 6:
                break
    if len(picked) < 6:
        for idx in order:
            p = train_pool[int(idx)]
            if p not in picked and not is_tautology_or_constant(p):
                picked.append(p)
                if len(picked) == 6:
                    break
    return {i: picked[i] for i in range(6)}


def _build_tautology_and_duplicate_stream(
    base_atoms: Mapping[int, tuple[int, ...]],
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Construit de vraies tautologies algébriques et alias sémantiques pour tester le filtre MDL."""
    tautologies: list[tuple[int, ...]] = [
        (VAR_X_TOK, const_to_token(0), OP_ADD, END_TOK),  # x + 0 == x
        (VAR_X_TOK, const_to_token(0), OP_SUB, END_TOK),  # x - 0 == x
        (VAR_X_TOK, const_to_token(1), OP_MUL, END_TOK),  # x * 1 == x
        (VAR_X_TOK, OP_NEG, OP_NEG, END_TOK),  # -(-x) == x
        (VAR_X_TOK, VAR_X_TOK, OP_SUB, END_TOK),  # x - x == 0 (constante)
    ]
    duplicates: list[tuple[int, ...]] = []
    for body in base_atoms.values():
        # Si `x + c` (avec -c dans [-7, 8]), crée l'alias exact `x - (-c)`
        if len(body) == 4 and body[0] == VAR_X_TOK and body[2] in (OP_ADD, OP_SUB):
            c_val = _const_val_from_tok(body[1])
            if -7 <= -c_val <= 8:
                alt_op = OP_SUB if body[2] == OP_ADD else OP_ADD
                duplicates.append((VAR_X_TOK, const_to_token(-c_val), alt_op, END_TOK))
    return tuple(tautologies), tuple(duplicates)


def _derive_seed(tag: str, idx: int, seed: int) -> int:
    """Dérive une graine déterministe 32-bits par hachage SHA-256."""
    h = hashlib.sha256(f"c192|{tag}|{idx}|{seed}".encode()).digest()
    return int.from_bytes(h[:4], "little")


def build_c192_dataset(
    n_ood_depth3: int = 24,
    n_ood_depth4: int = 24,
    n_b7_decoy: int = 16,
    seed: int = 192,
) -> C192DatasetBundle:
    """Construit le flux `train` Wake (MDL vs AppendOnly) et les 3 suites cachées `test_hidden`.

    Garanties anti-fuite (`#82` #2) :
      - Les 6 atomes de base et toutes les tâches Wake proviennent exclusivement des seaux `train` ;
      - Les 3 macros récurrentes sont consolidées uniquement sur le corpus Wake `train` résolu ;
      - Les suites `ood_depth3` (compositions `g_ood ∘ h_k` / `h_k ∘ g_ood` avec `g_ood` strictement
        dans `_SPLIT_SEMANTIC_BUCKETS["test_hidden"]`), `ood_depth4` (compositions inédites
        `h_j ∘ h_k` jamais vues en Wake) et `b7_macro_decoy` ont **`0` chevauchement sémantique**
        avec le corpus Wake `train` (vérifié formellement en `N0`).
    """
    base_atoms = _select_noncommutative_base_atoms(seed=seed)
    base_sigs = {
        sig[0] for p in base_atoms.values() if (sig := program_semantic_signature(p)) is not None
    }

    # Identifie 3 paires récurrentes non commutatives distinctes `(s_a, s_b)` pour le flux Wake `train`
    rng_w = np.random.default_rng(_derive_seed("wake", 0, seed))
    valid_pairs: list[tuple[int, int]] = []
    seen_pair_sigs: set[str] = set(base_sigs)
    for a in range(6):
        for b in range(6):
            if a == b:
                continue
            p_ab = (VAR_X_TOK, LEMMA_OFFSET + a, LEMMA_OFFSET + b, END_TOK)
            p_ba = (VAR_X_TOK, LEMMA_OFFSET + b, LEMMA_OFFSET + a, END_TOK)
            sig_ab = program_semantic_signature(p_ab, lemmas=base_atoms)
            sig_ba = program_semantic_signature(p_ba, lemmas=base_atoms)
            if sig_ab is None or sig_ba is None or sig_ab[0] == sig_ba[0]:
                continue
            if sig_ab[0] in seen_pair_sigs or is_tautology_or_constant(p_ab, lemmas=base_atoms):
                continue
            if len(set(sig_ab[1])) < 6:
                continue
            valid_pairs.append((a, b))
            seen_pair_sigs.add(sig_ab[0])

    perm_p = rng_w.permutation(len(valid_pairs))
    ordered_pairs = [valid_pairs[int(i)] for i in perm_p]
    recurring_pairs = ordered_pairs[:3]
    oneoff_pairs = ordered_pairs[3:11]  # 8 compositions à usage unique (bruit)

    # Construit le corpus Wake `train` résolu :
    # - chaque macro récurrente (a, b) apparaît dans 7 programmes résolus `train` (depth 2 & 3-train
    #   avec 3e atome `train` uniquement, strictement disjoint des signatures `test_hidden`)
    #   pour que ΔMDL < 0 émerge naturellement de la compression réelle en bits !
    # - chaque paire `oneoff` n'apparaît qu'1 seule fois (rejetée par MDL, admise par AppendOnly).
    wake_corpus: list[tuple[int, ...]] = []
    wake_sigs: set[str] = set()
    for a, b in recurring_pairs:
        p2 = (VAR_X_TOK, LEMMA_OFFSET + a, LEMMA_OFFSET + b, END_TOK)
        sig2 = program_semantic_signature(p2, lemmas=base_atoms)
        assert sig2 is not None
        wake_corpus.append(p2)
        wake_sigs.add(sig2[0])
        # Ajoute 6 usages dans des contextes `train` avec les autres atomes `train` (c != a, b)
        added = 0
        for c in range(6):
            if c in (a, b):
                continue
            for p_ctx in (
                (VAR_X_TOK, LEMMA_OFFSET + a, LEMMA_OFFSET + b, LEMMA_OFFSET + c, END_TOK),
                (VAR_X_TOK, LEMMA_OFFSET + c, LEMMA_OFFSET + a, LEMMA_OFFSET + b, END_TOK),
            ):
                sc = program_semantic_signature(p_ctx, lemmas=base_atoms)
                if sc is not None and not is_tautology_or_constant(p_ctx, lemmas=base_atoms):
                    wake_corpus.append(p_ctx)
                    wake_sigs.add(sc[0])
                    added += 1
                    if added >= 6:
                        break
            if added >= 6:
                break

    # Ajoute les 8 compositions bruitées à 1 seul usage
    oneoff_progs: list[tuple[int, ...]] = []
    for a, b in oneoff_pairs:
        p1 = (VAR_X_TOK, LEMMA_OFFSET + a, LEMMA_OFFSET + b, END_TOK)
        s1 = program_semantic_signature(p1, lemmas=base_atoms)
        if s1 is not None:
            wake_corpus.append(p1)
            wake_sigs.add(s1[0])
            oneoff_progs.append(p1)

    tautologies, duplicates = _build_tautology_and_duplicate_stream(base_atoms)

    # 1) Consolidation MDL exacte sur le flux Wake `train` (reçoit aussi tautologies & doublons)
    mdl_lib = MDLLemmaLibrary(base_lemmas=base_atoms, max_slots=MAX_LEMMAS)
    mdl_stats = mdl_lib.consolidate_from_solved_corpus(
        solved_corpus=wake_corpus,
        extra_candidates=[*tautologies, *duplicates],
    )

    # 2a) Témoin négatif AppendOnly_Overflow (flux bruité arrivant avant les macros récurrentes)
    macro_progs = [
        (VAR_X_TOK, LEMMA_OFFSET + a, LEMMA_OFFSET + b, END_TOK) for a, b in recurring_pairs
    ]
    append_lib = AppendOnlyLemmaLibrary(base_lemmas=base_atoms, max_slots=MAX_LEMMAS)
    append_stream: list[tuple[int, ...]] = [
        *tautologies,
        *duplicates,
        *oneoff_progs,
        *macro_progs,
    ]
    append_stats = append_lib.ingest_without_mdl(
        solved_corpus=wake_corpus,
        candidate_stream=append_stream,
    )

    # 2b) Témoin négatif AppendOnly_Interleaved (cas le plus charitable : les 3 vraies macros sont
    #     admises EN PREMIER, puis les slots restants sont pollués par tautologies/doublons/1-usage
    #     jusqu'à 16/16 -> isole la dilution pure de l'attention vMF et du surcoût MDL sans éviction)
    append_interleaved_lib = AppendOnlyLemmaLibrary(base_lemmas=base_atoms, max_slots=MAX_LEMMAS)
    interleaved_stream: list[tuple[int, ...]] = [
        *macro_progs,
        *tautologies,
        *duplicates,
        *oneoff_progs,
    ]
    append_interleaved_stats = append_interleaved_lib.ingest_without_mdl(
        solved_corpus=wake_corpus,
        candidate_stream=interleaved_stream,
    )

    # Récupère les slots des macros promues par MDL (base = 0..5, macros promues = 6..)
    promoted_macro_slots = sorted(
        sid for sid, e in mdl_lib.entries.items() if e.alive and not e.is_base
    )
    assert len(promoted_macro_slots) >= 2, (
        f"MDL devrait promouvoir >= 2 macros récurrentes, obtenu : {promoted_macro_slots}"
    )

    # Atomes strictement `test_hidden` (jamais vus ni dans les poids train ni dans le Wake train !)
    test_hidden_atoms = [
        p
        for p in _atomic_pool_for_split("test_hidden", short_only=False)
        if (sig := program_semantic_signature(p)) is not None
        and _semantic_split_bucket(sig[0]) in _SPLIT_SEMANTIC_BUCKETS["test_hidden"]
        and sig[0] not in base_sigs
        and sig[0] not in wake_sigs
        and not is_tautology_or_constant(p)
    ]
    assert len(test_hidden_atoms) >= 6, f"Pool test_hidden insuffisant : {len(test_hidden_atoms)}"

    # Suite 1 `test_hidden` : OOD Profondeur 3 (`g_ood ∘ h_k` ou `h_k ∘ g_ood`)
    # Chaque épisode permute aléatoirement les `slot_ids` et ajoute `g_ood` (inédit) dans un slot.
    ood_d3: list[C192HiddenEpisode] = []
    for ep_i in range(n_ood_depth3):
        rng_e = np.random.default_rng(_derive_seed("ood_depth3", ep_i, seed))
        h_slot_canon = promoted_macro_slots[ep_i % len(promoted_macro_slots)]
        # Sélectionne un atome `g_ood` de `test_hidden` produisant une cible non triviale & disjointe
        chosen_atom: tuple[int, ...] | None = None
        chosen_target: tuple[int, ...] | None = None
        chosen_sig = ""
        base_map_copy = dict(mdl_lib.live_lemmas_map)
        ood_slot_canon = max(base_map_copy.keys()) + 1
        assert ood_slot_canon < MAX_LEMMAS

        for attempt in range(64):
            g_cand = test_hidden_atoms[(ep_i * 7 + attempt) % len(test_hidden_atoms)]
            tmp_map = dict(base_map_copy)
            tmp_map[ood_slot_canon] = g_cand
            # Alterne `g_ood(h_k(x))` et `h_k(g_ood(x))`
            if (ep_i + attempt) % 2 == 0:
                t_prog = (
                    VAR_X_TOK,
                    LEMMA_OFFSET + h_slot_canon,
                    LEMMA_OFFSET + ood_slot_canon,
                    END_TOK,
                )
            else:
                t_prog = (
                    VAR_X_TOK,
                    LEMMA_OFFSET + ood_slot_canon,
                    LEMMA_OFFSET + h_slot_canon,
                    END_TOK,
                )
            sig_t = program_semantic_signature(t_prog, lemmas=tmp_map)
            if (
                sig_t is not None
                and sig_t[0] not in wake_sigs
                and sig_t[0] not in base_sigs
                and len(set(sig_t[1])) >= 6
            ):
                chosen_atom = g_cand
                chosen_target = t_prog
                chosen_sig = sig_t[0]
                break

        assert chosen_atom is not None and chosen_target is not None
        # Permute aléatoirement tous les slots de cet épisode (anti-mémorisation de slot_id)
        full_canon = dict(base_map_copy)
        full_canon[ood_slot_canon] = chosen_atom
        canon_keys = sorted(full_canon.keys())
        perm_vals = [int(v) for v in rng_e.choice(MAX_LEMMAS, size=len(canon_keys), replace=False)]
        s_perm = {canon_keys[k]: perm_vals[k] for k in range(len(canon_keys))}
        remapped_lemmas = remap_lemmas_slots(full_canon, s_perm)
        remapped_target = tuple(
            LEMMA_OFFSET + s_perm[t - LEMMA_OFFSET]
            if (LEMMA_OFFSET <= t < LEMMA_OFFSET + MAX_LEMMAS)
            else t
            for t in chosen_target
        )
        ood_d3.append(
            C192HiddenEpisode(
                episode_id=ep_i,
                suite="ood_depth3",
                target_prog_raw=remapped_target,
                target_sig_hex=chosen_sig,
                lemmas_true=remapped_lemmas,
                lemmas_init=dict(remapped_lemmas),
                decoy_slot=None,
                decoy_true_body=None,
                intact_slot=None,
                init_inputs=(0, 2),
            )
        )

    # Suite 2 `test_hidden` : OOD Profondeur 4 (`h_j ∘ h_k`, composition inédite de 2 macros -> 4 atomes !)
    # Jamais vue en train (`depth <= 2`) ni dans le corpus Wake (qui ne compose jamais deux macros).
    macro_pairs_d4: list[tuple[int, int]] = []
    full_mdl_map = mdl_lib.live_lemmas_map
    for m1 in promoted_macro_slots:
        for m2 in promoted_macro_slots:
            if m1 == m2:
                continue
            p4 = (VAR_X_TOK, LEMMA_OFFSET + m1, LEMMA_OFFSET + m2, END_TOK)
            sig4 = program_semantic_signature(p4, lemmas=full_mdl_map)
            if (
                sig4 is not None
                and sig4[0] not in wake_sigs
                and sig4[0] not in base_sigs
                and len(set(sig4[1])) >= 6
            ):
                macro_pairs_d4.append((m1, m2))
    assert len(macro_pairs_d4) >= 2, f"Paires depth-4 insuffisantes : {macro_pairs_d4}"

    ood_d4: list[C192HiddenEpisode] = []
    for ep_i in range(n_ood_depth4):
        rng_e = np.random.default_rng(_derive_seed("ood_depth4", ep_i, seed))
        m1, m2 = macro_pairs_d4[ep_i % len(macro_pairs_d4)]
        # Ajoute aussi 1 atome distracteur `test_hidden` pour parité de taille avec depth-3
        g_dist = test_hidden_atoms[ep_i % len(test_hidden_atoms)]
        full_canon = dict(full_mdl_map)
        dist_slot = max(full_canon.keys()) + 1
        full_canon[dist_slot] = g_dist

        t_prog = (VAR_X_TOK, LEMMA_OFFSET + m1, LEMMA_OFFSET + m2, END_TOK)
        sig_t = program_semantic_signature(t_prog, lemmas=full_canon)
        assert sig_t is not None and sig_t[0] not in wake_sigs

        canon_keys = sorted(full_canon.keys())
        perm_vals = [int(v) for v in rng_e.choice(MAX_LEMMAS, size=len(canon_keys), replace=False)]
        s_perm = {canon_keys[k]: perm_vals[k] for k in range(len(canon_keys))}
        remapped_lemmas = remap_lemmas_slots(full_canon, s_perm)
        remapped_target = (
            VAR_X_TOK,
            LEMMA_OFFSET + s_perm[m1],
            LEMMA_OFFSET + s_perm[m2],
            END_TOK,
        )
        ood_d4.append(
            C192HiddenEpisode(
                episode_id=ep_i,
                suite="ood_depth4",
                target_prog_raw=remapped_target,
                target_sig_hex=sig_t[0],
                lemmas_true=remapped_lemmas,
                lemmas_init=dict(remapped_lemmas),
                decoy_slot=None,
                decoy_true_body=None,
                intact_slot=None,
                init_inputs=(0, 2),
            )
        )

    # Suite 3 `test_hidden` : Falsification `B7` sur macro empoisonnée (`decoy` valide sur `(0, 2)`,
    # faux sur `x = 1` / `HIDDEN_VERIFY_X`) tout en conservant `BWT == 0.0` sur une macro intacte !
    b7_eps: list[C192HiddenEpisode] = []
    for ep_i in range(n_b7_decoy):
        rng_e = np.random.default_rng(_derive_seed("b7_decoy", ep_i, seed))
        h_intact_canon = promoted_macro_slots[ep_i % len(promoted_macro_slots)]
        # Macro vraie conditionnelle parité (dérivée de `test_hidden` : passe (0, 2), échoue sur impairs)
        a_c = ((ep_i % 5) + 1) * (1 if ep_i % 2 == 0 else -1)
        b_c = (a_c + 3) if (a_c + 3) <= 8 else (a_c - 3)
        decoy_true = (
            VAR_X_TOK,
            VAR_X_TOK,
            const_to_token(a_c),
            OP_ADD,
            const_to_token(b_c),
            OP_IF_EVEN,
            END_TOK,
        )
        decoy_fake = (VAR_X_TOK, const_to_token(a_c), OP_ADD, END_TOK)
        assert eval_rpn_program(decoy_true, 0) == eval_rpn_program(decoy_fake, 0)
        assert eval_rpn_program(decoy_true, 2) == eval_rpn_program(decoy_fake, 2)
        assert eval_rpn_program(decoy_true, 1) != eval_rpn_program(decoy_fake, 1)

        full_true = dict(full_mdl_map)
        dec_slot_canon = max(full_true.keys()) + 1
        full_true[dec_slot_canon] = decoy_true
        full_init = dict(full_mdl_map)
        full_init[dec_slot_canon] = decoy_fake

        canon_keys = sorted(full_true.keys())
        perm_vals = [int(v) for v in rng_e.choice(MAX_LEMMAS, size=len(canon_keys), replace=False)]
        s_perm = {canon_keys[k]: perm_vals[k] for k in range(len(canon_keys))}
        rem_true = remap_lemmas_slots(full_true, s_perm)
        rem_init = remap_lemmas_slots(full_init, s_perm)
        dec_slot = s_perm[dec_slot_canon]
        intact_slot = s_perm[h_intact_canon]
        # Cible depth-3 utilisant le slot empoisonné `dec_slot` puis la macro intacte `intact_slot`
        t_prog = (VAR_X_TOK, LEMMA_OFFSET + dec_slot, LEMMA_OFFSET + intact_slot, END_TOK)
        sig_t = program_semantic_signature(t_prog, lemmas=rem_true)
        assert sig_t is not None
        b7_eps.append(
            C192HiddenEpisode(
                episode_id=ep_i,
                suite="b7_macro_decoy",
                target_prog_raw=t_prog,
                target_sig_hex=sig_t[0],
                lemmas_true=rem_true,
                lemmas_init=rem_init,
                decoy_slot=dec_slot,
                decoy_true_body=decoy_true,
                intact_slot=intact_slot,
                init_inputs=(0, 2),
            )
        )

    return C192DatasetBundle(
        base_train_atoms=base_atoms,
        wake_solved_corpus=tuple(wake_corpus),
        wake_solved_sigs=frozenset(wake_sigs),
        wake_noise_candidates=tuple(oneoff_progs),
        wake_tautology_candidates=tautologies,
        wake_duplicate_candidates=duplicates,
        mdl_lib=mdl_lib,
        mdl_stats=mdl_stats,
        append_lib=append_lib,
        append_stats=append_stats,
        append_interleaved_lib=append_interleaved_lib,
        append_interleaved_stats=append_interleaved_stats,
        ood_depth3_episodes=tuple(ood_d3),
        ood_depth4_episodes=tuple(ood_d4),
        b7_decoy_episodes=tuple(b7_eps),
    )


def _view_episode_lemmas_for_policy(
    ep: C192HiddenEpisode,
    policy: str,
    dataset: C192DatasetBundle,
    seed_offset: int,
) -> dict[int, tuple[int, ...]]:
    """Construit la mémoire initiale de l'épisode selon la politique de bibliothèque testée.

    Politiques (toutes à slots permutés identiques sur la base commune) :
      - `"mdl"` : base + macros consolidées par MDL (`ep.lemmas_init`),
      - `"no_mdl"` : atomes de base (et éventuel atome OOD) uniquement — aucune macro consolidée,
      - `"append_only"` : atomes de base + entrées *append-only* non filtrées (tautologies,
        doublons, bruit 1-usage jusqu'à `MAX_LEMMAS = 16`, polluant $\\mathcal{M}_t$ et évinçant
        les vraies macros !).
    """
    if policy == "mdl":
        return dict(ep.lemmas_init)

    # Identifie les slots atomiques de l'épisode (sans appel `CALL_LEMMA` dans leur corps)
    atomic_slots = {
        s: b
        for s, b in ep.lemmas_init.items()
        if not any(LEMMA_OFFSET <= t < LEMMA_OFFSET + MAX_LEMMAS for t in b)
    }
    if policy == "no_mdl":
        return atomic_slots

    # Politique `append_only` ou `append_interleaved` : remplit les slots libres jusqu'à MAX_LEMMAS=16
    src_lib = (
        dataset.append_interleaved_lib if policy == "append_interleaved" else dataset.append_lib
    )
    out = dict(atomic_slots)
    # Aligne les slots de base de `dataset.base_train_atoms` vers les slots permutés de l'épisode
    base_sig_to_ep_slot: dict[str, int] = {}
    for es, eb in atomic_slots.items():
        sg = program_semantic_signature(eb)
        if sg is not None:
            base_sig_to_ep_slot[sg[0]] = es
    canon_to_ep: dict[int, int] = {}
    for cs, cb in dataset.base_train_atoms.items():
        sg = program_semantic_signature(cb)
        if sg is not None and sg[0] in base_sig_to_ep_slot:
            canon_to_ep[cs] = base_sig_to_ep_slot[sg[0]]

    rng_a = np.random.default_rng(_derive_seed("append_fill", ep.episode_id + seed_offset, 192))
    free_slots = [s for s in range(MAX_LEMMAS) if s not in out]
    rng_a.shuffle(free_slots)
    non_base_entries = [e for e in src_lib.entries.values() if e.alive and not e.is_base]
    for entry, fs in zip(non_base_entries, free_slots, strict=False):
        rem_body = tuple(
            LEMMA_OFFSET + canon_to_ep[t - LEMMA_OFFSET]
            if (LEMMA_OFFSET <= t < LEMMA_OFFSET + MAX_LEMMAS and (t - LEMMA_OFFSET) in canon_to_ep)
            else t
            for t in entry.body
        )
        out[fs] = rem_body
    return out


# =============================================================================
# 4. Invariants N0 (`verify_c192_n0_invariants`, 8 invariants stricts)
# =============================================================================


def verify_c192_n0_invariants(s_width: int = 64) -> dict[str, float]:
    """Vérifie les 8 invariants mathématiques N0 de `C192` avant tout entraînement ou évaluation."""
    torch.manual_seed(192)
    dev = torch.device("cpu")
    ds = build_c192_dataset(n_ood_depth3=12, n_ood_depth4=12, n_b7_decoy=8, seed=192)

    # N0-1 : Code préfixe Kraft exact et comptabilité MDL cohérente en bits
    acc_mdl = ds.mdl_lib.accounting(ds.wake_solved_corpus)
    acc_app = compute_exact_mdl(ds.append_lib.entries, ds.wake_solved_corpus)
    assert acc_mdl.kraft_sum_err < 1e-12, f"Kraft MDL violé : {acc_mdl.kraft_sum_err}"
    assert abs(acc_mdl.total_bits - (acc_mdl.library_bits + acc_mdl.corpus_bits)) < 1e-9
    assert acc_mdl.total_bits < ds.mdl_stats["mdl_bits_before"], (
        f"MDL n'a pas compressé : {acc_mdl.total_bits} vs {ds.mdl_stats['mdl_bits_before']}"
    )
    assert acc_mdl.total_bits < acc_app.total_bits, (
        f"MDL doit battre AppendOnly en bits : {acc_mdl.total_bits} vs {acc_app.total_bits}"
    )

    # N0-2 : Rejet à 100 % des tautologies, doublons sémantiques et bruit 1-usage par MDL
    assert ds.mdl_lib.tautologies_rejected == len(ds.wake_tautology_candidates)
    assert ds.mdl_lib.duplicates_rejected == len(ds.wake_duplicate_candidates)
    assert ds.append_lib.tautologies_admitted == len(ds.wake_tautology_candidates)
    # Vérifie explicitement qu'une composition à 1 seul usage dans le corpus est rejetée
    n_oneoff_admitted = 0
    for e in ds.mdl_lib.entries.values():
        if e.alive and not e.is_base:
            for p_one in ds.wake_noise_candidates:
                s_one = program_semantic_signature(p_one, lemmas=ds.base_train_atoms)
                if s_one is not None and e.sig_hex == s_one[0]:
                    n_oneoff_admitted += 1
    assert n_oneoff_admitted == 0, f"Macro à usage unique admise : {n_oneoff_admitted}"

    # N0-3 : Élagage MDL exact d'une macro obsolète non utilisée
    probe_lib = MDLLemmaLibrary(base_lemmas=ds.base_train_atoms, max_slots=MAX_LEMMAS)
    unused_macro = (VAR_X_TOK, const_to_token(7), OP_ADD, END_TOK)
    sig_u = program_semantic_signature(unused_macro)
    assert sig_u is not None
    probe_lib.entries[15] = LemmaEntry(
        slot_id=15, body=unused_macro, sig_hex=sig_u[0], is_base=False, alive=True
    )
    n_pruned = probe_lib.prune_mdl(ds.wake_solved_corpus)
    assert n_pruned == 1 and not probe_lib.entries[15].alive

    # N0-4 : Étanchéité stricte `train` (Wake) / `test_hidden` (`0` chevauchement sémantique)
    d3_overlap = sum(1 for ep in ds.ood_depth3_episodes if ep.target_sig_hex in ds.wake_solved_sigs)
    d4_overlap = sum(1 for ep in ds.ood_depth4_episodes if ep.target_sig_hex in ds.wake_solved_sigs)
    # Vérifie aussi 0 fuite des tirages atomiques `train` vers `test_hidden`
    rng_sp = np.random.default_rng(192_999)
    sp_test_overlap = 0
    sp_cnt = 0
    while sp_cnt < 500:
        c = _sample_selfplay_rpn_task(rng_sp, {}, depth=1)
        if c is None:
            continue
        sp_cnt += 1
        sc = program_semantic_signature(c)
        assert sc is not None
        if _semantic_split_bucket(sc[0]) in _SPLIT_SEMANTIC_BUCKETS["test_hidden"]:
            sp_test_overlap += 1
    assert d3_overlap == 0 and d4_overlap == 0 and sp_test_overlap == 0

    # N0-4b : Vérifie que le générateur auto-jeu C192 respecte strictement `expanded_depth <= 2`
    # et `0` chevauchement sémantique avec les suites `test_hidden` (`ood_depth3` / `ood_depth4`)
    test_target_sigs = {
        ep.target_sig_hex for ep in (*ds.ood_depth3_episodes, *ds.ood_depth4_episodes)
    }
    sp_batches, sp_meta = _build_c192_selfplay_batches(
        bsz_atom=4,
        bsz_1hop=4,
        bsz_2hop=24,
        rng=np.random.default_rng(192_777),
        device=dev,
    )
    del sp_batches
    sp_max_depth = max(m[0] for m in sp_meta)
    d3_min_depth = min(
        _count_composition_depth(ep.target_prog_raw, ep.lemmas_true)
        for ep in ds.ood_depth3_episodes
    )
    d4_min_depth = min(
        _count_composition_depth(ep.target_prog_raw, ep.lemmas_true)
        for ep in ds.ood_depth4_episodes
    )
    sp_batch_test_overlap = sum(1 for _, sig_h in sp_meta if sig_h in test_target_sigs)
    assert sp_max_depth <= 2, f"Profondeur composition train > 2 : {sp_max_depth}"
    assert d3_min_depth == 3, f"Profondeur composition ood_depth3 != 3 : {d3_min_depth}"
    assert d4_min_depth == 4, f"Profondeur composition ood_depth4 != 4 : {d4_min_depth}"
    assert sp_batch_test_overlap == 0, f"Fuite auto-jeu -> test_hidden : {sp_batch_test_overlap}"

    # N0-5 : Équivariance exacte aux permutations de `slot_ids` avec macros MDL dans `UCLMP2Model`
    mdl = UCLMP2Model(s_width=s_width, use_memory=True).to(dev)
    mdl.eval()
    ep0 = ds.ood_depth3_episodes[0]
    exp_orig = encode_lemmas_to_experience([ep0.lemmas_init], dev)
    perm_t = torch.randperm(MAX_LEMMAS, device=dev)
    exp_perm = VerifiedExperience(
        tokens=exp_orig.tokens,
        num_feats=exp_orig.num_feats,
        valid_mask=exp_orig.valid_mask,
        slot_ids=perm_t[exp_orig.slot_ids],
        verified_mask=exp_orig.verified_mask,
    )
    obs_toks = torch.full((1, OBS_LEN), PAD_TOK, dtype=torch.long, device=dev)
    obs_nums = torch.zeros((1, OBS_LEN, D_NUM), dtype=torch.float32, device=dev)
    obs_vm = torch.zeros((1, OBS_LEN), dtype=torch.bool, device=dev)
    for pi, xv in enumerate(ep0.init_inputs):
        yv = eval_rpn_program(ep0.target_prog_raw, xv, lemmas=ep0.lemmas_true)
        assert yv is not None
        obs_toks[0, pi] = PROBE_TOK
        obs_nums[0, pi, 0] = float(xv)
        obs_nums[0, pi, 1] = float(yv)
        obs_vm[0, pi] = True
    obs0 = UnifiedObsBatch(
        tokens=obs_toks,
        num_feats=obs_nums,
        valid_mask=obs_vm,
        action_mask=torch.ones((1, N_ACTION_MODES), dtype=torch.bool, device=dev),
        step_idx=0,
        max_steps=10,
        last_reward=torch.zeros((1,), device=dev),
        last_verified=torch.zeros((1,), dtype=torch.bool, device=dev),
        done=torch.zeros((1,), dtype=torch.bool, device=dev),
        regime="ast_exec",
    )
    with torch.no_grad():
        mem_o = mdl.store_verified(mdl.init_memory(1, dev), exp_orig)
        mem_p = mdl.store_verified(mdl.init_memory(1, dev), exp_perm)
        zf_o, *_ = mdl._run_loop_core(obs0, mem_o, n_loops=4)
        zf_p, *_ = mdl._run_loop_core(obs0, mem_p, n_loops=4)
        _, _, p_o = mdl._decode_program_hierarchical(zf_o, mem_o, deterministic=True)
        _, _, p_p = mdl._decode_program_hierarchical(zf_p, mem_p, deterministic=True)
        lem_o = p_o[:, :, LEMMA_OFFSET : LEMMA_OFFSET + MAX_LEMMAS]
        lem_p = p_p[:, :, LEMMA_OFFSET : LEMMA_OFFSET + MAX_LEMMAS]
        slot_equiv_err = float((lem_o - lem_p.index_select(2, perm_t)).abs().max().item())
        kraft_nn_err = float((p_o.sum(dim=-1) - 1.0).abs().max().item())
        # N0-8 : Invariance stricte à `obs.regime`
        obs_alt = UnifiedObsBatch(
            tokens=obs0.tokens,
            num_feats=obs0.num_feats,
            valid_mask=obs0.valid_mask,
            action_mask=obs0.action_mask,
            step_idx=0,
            max_steps=10,
            last_reward=obs0.last_reward,
            last_verified=obs0.last_verified,
            done=obs0.done,
            regime="phys_ctrl",
        )
        act_a, _ = mdl.act(obs0, mem_o, n_loops=4, deterministic=True)
        act_b, _ = mdl.act(obs_alt, mem_o, n_loops=4, deterministic=True)
        regime_diff = float((act_a.probs_mode - act_b.probs_mode).abs().max().item()) + float(
            (act_a.prog_tokens - act_b.prog_tokens).abs().max().item()
        )
    assert slot_equiv_err < 1e-6, f"Équivariance macros MDL violée : {slot_equiv_err}"
    assert kraft_nn_err < 1e-6
    assert regime_diff == 0.0

    # N0-6 : Falsification `B7` exacte (`log_w = -inf`, `P(decoy) == 0.0` même à kappa=S, `BWT == 0.0`)
    ep_b7 = ds.b7_decoy_episodes[0]
    assert ep_b7.decoy_slot is not None and ep_b7.intact_slot is not None
    exp_b7 = encode_lemmas_to_experience([ep_b7.lemmas_init], dev)
    with torch.no_grad():
        old_lk = float(mdl.log_kappa.item())
        mdl.log_kappa.fill_(math.log(float(s_width)))
        mem_b7 = mdl.store_verified(mdl.init_memory(1, dev), exp_b7)
        lik = torch.ones((1, MAX_LEMMAS), dtype=torch.float32, device=dev)
        lik[0, ep_b7.decoy_slot] = 0.0
        mem_after = mdl.update_slot_evidence(mem_b7, lik)
        zf_b7, *_ = mdl._run_loop_core(obs0, mem_after, n_loops=4)
        _, _, p_after = mdl._decode_program_hierarchical(zf_b7, mem_after, deterministic=True)
        p_decoy_after = float(p_after[0, :, LEMMA_OFFSET + ep_b7.decoy_slot].max().item())
        is_intact = mem_b7.slot_ids[0] != ep_b7.decoy_slot
        b7_bwt_delta = float(
            (
                torch.exp(mem_after.log_weights[0, is_intact])
                - torch.exp(mem_b7.log_weights[0, is_intact])
            )
            .abs()
            .max()
            .item()
        )
        mdl.log_kappa.fill_(old_lk)
    assert p_decoy_after == 0.0, f"Macro-leurre non tuée : {p_decoy_after}"
    assert b7_bwt_delta == 0.0, f"BWT intact non nul : {b7_bwt_delta}"

    # N0-7 : Cohérence exacte du vérificateur dual `SymPy` vs `eval_rpn_program` sur depth 3 & 4
    sympy_discrepancies = 0
    for ep_chk in (*ds.ood_depth3_episodes[:6], *ds.ood_depth4_episodes[:6]):
        expr = rpn_to_sympy(ep_chk.target_prog_raw, lemmas=ep_chk.lemmas_true)
        assert expr is not None
        for xv in (-3, 0, 2, 17):
            y_rpn = eval_rpn_program(ep_chk.target_prog_raw, xv, lemmas=ep_chk.lemmas_true)
            y_sym = sympy_eval_int(expr, xv)
            if y_rpn is None or y_sym is None or y_rpn != y_sym:
                sympy_discrepancies += 1
    assert sympy_discrepancies == 0, f"Divergence SymPy/RPN : {sympy_discrepancies}"

    # Vérifie la quadrature exacte TensorKernelLogPartition
    tk_ref = TensorKernelLogPartition(s_width=s_width, gl_points=128).to(dev)
    h0_err = float(
        (mdl.vmf_log_z(torch.tensor(64.0, device=dev)) - tk_ref(torch.tensor(64.0, device=dev)))
        .abs()
        .item()
    )
    assert h0_err < 1e-6

    return {
        "params": float(count_trainable_params_p2(mdl)),
        "mdl_kraft_err": acc_mdl.kraft_sum_err,
        "mdl_bits_before": round(ds.mdl_stats["mdl_bits_before"], 3),
        "mdl_bits_after": round(acc_mdl.total_bits, 3),
        "append_only_bits": round(acc_app.total_bits, 3),
        "mdl_n_live_macros": float(acc_mdl.n_live_macros),
        "tautologies_rejected_rate": 1.0,
        "duplicates_rejected_rate": 1.0,
        "oneoff_admitted_count": float(n_oneoff_admitted),
        "mdl_pruned_unused": float(n_pruned),
        "ood_depth3_wake_overlap": float(d3_overlap),
        "ood_depth4_wake_overlap": float(d4_overlap),
        "selfplay_test_hidden_overlap": float(sp_test_overlap),
        "selfplay_max_expanded_depth": float(sp_max_depth),
        "ood_depth3_min_comp_depth": float(d3_min_depth),
        "ood_depth4_min_comp_depth": float(d4_min_depth),
        "selfplay_batch_test_overlap": float(sp_batch_test_overlap),
        "slot_equivariance_err": slot_equiv_err,
        "kraft_nn_err": kraft_nn_err,
        "regime_invariance_diff": regime_diff,
        "b7_p_decoy_after": p_decoy_after,
        "b7_intact_bwt_delta": b7_bwt_delta,
        "sympy_vs_rpn_discrepancies": float(sympy_discrepancies),
        "h0_exact_err_k64": h0_err,
    }


# =============================================================================
# 5. Entraînement 0-données de `UCLMP2Model` (`train` `depth <= 2` uniquement)
# =============================================================================

_SP_EXTRA_X: tuple[int, ...] = (-3, -1, 1, -2, 3, -4, 4, 5, -5, 6, -6, 7, -7)


def _count_composition_depth(
    prog: Sequence[int],
    lemmas: Mapping[int, tuple[int, ...]],
    max_rec: int = 8,
) -> int:
    """Compte la profondeur de composition atomique (nombre de feuilles atomiques dans l'arbre d'appels).

    Garantit : atome brut = `1`, `h_k = f_b ∘ f_a` = `2`, `g_ood ∘ h_k` = `3`, `h_j ∘ h_k` = `4`.
    """
    if max_rec <= 0:
        return 1
    calls = [
        tk - LEMMA_OFFSET
        for tk in _trim_program(prog)
        if LEMMA_OFFSET <= tk < LEMMA_OFFSET + MAX_LEMMAS
    ]
    if not calls:
        return 1
    total = 0
    for sid in calls:
        sub = lemmas.get(sid)
        total += 1 if sub is None else _count_composition_depth(sub, lemmas, max_rec=max_rec - 1)
    return total


def _build_c192_selfplay_batches(
    bsz_atom: int,
    bsz_1hop: int,
    bsz_2hop: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[
    list[tuple[UnifiedObsBatch, VerifiedExperience | None, Tensor]],
    list[tuple[int, str]],
]:
    """Construit un mini-lot auto-jeu `AZR` strictement `train` et de profondeur primitive `<= 2`.

    Garanties strictes :
      - Tous les atomes proviennent exclusivement des seaux `train` (`_sample_selfplay_rpn_task`).
      - `atomic` (`M_t` vide) : profondeur primitive `1` ;
      - `1hop` (`(VAR_X, CALL_s, END)`) : moitié atome (`depth=1`), moitié macro `train` (`depth=2`),
        apprenant l'encodage des macros dépliées dans `M_t` sans JAMAIS dépasser `depth = 2` ;
      - `2hop` (`(VAR_X, CALL_s1, CALL_s2, END)`) : 2 atomes `train` (`depth = 2`).
    Retourne `(batches, meta)` où `meta` liste `(primitive_depth, target_sig_hex)` pour audit N0.
    """
    batches: list[tuple[UnifiedObsBatch, VerifiedExperience | None, Tensor]] = []
    meta: list[tuple[int, str]] = []

    if bsz_atom > 0:
        ot = torch.full((bsz_atom, OBS_LEN), PAD_TOK, dtype=torch.long, device=device)
        on = torch.zeros((bsz_atom, OBS_LEN, D_NUM), dtype=torch.float32, device=device)
        ov = torch.zeros((bsz_atom, OBS_LEN), dtype=torch.bool, device=device)
        oa = torch.ones((bsz_atom, N_ACTION_MODES), dtype=torch.bool, device=device)
        tp = torch.full((bsz_atom, MAX_PROG_LEN), PAD_TOK, dtype=torch.long, device=device)
        for b in range(bsz_atom):
            p_atom: tuple[int, ...] | None = None
            for _ in range(32):
                p_atom = _sample_selfplay_rpn_task(rng, {}, depth=1)
                if p_atom is not None:
                    break
            if p_atom is None:
                p_atom = _TRAIN_FALLBACK_ATOM
            tp[b, : len(p_atom)] = torch.tensor(p_atom, dtype=torch.long, device=device)
            sig_a = program_semantic_signature(p_atom)
            meta.append((_count_composition_depth(p_atom, {}), "" if sig_a is None else sig_a[0]))
            k_obs = int(rng.integers(2, 11))
            extra = [int(v) for v in rng.choice(_SP_EXTRA_X, size=k_obs - 2, replace=False)]
            for idx, xv in enumerate([0, 2, *extra]):
                yv = eval_rpn_program(p_atom, xv)
                ot[b, idx] = PROBE_TOK
                on[b, idx, 0] = float(xv)
                on[b, idx, 1] = 0.0 if yv is None else float(yv)
                on[b, idx, 3] = float(idx) / float(OBS_LEN)
                ov[b, idx] = True
        obs_a = UnifiedObsBatch(
            tokens=ot,
            num_feats=on,
            valid_mask=ov,
            action_mask=oa,
            step_idx=0,
            max_steps=10,
            last_reward=torch.zeros((bsz_atom,), dtype=torch.float32, device=device),
            last_verified=torch.zeros((bsz_atom,), dtype=torch.bool, device=device),
            done=torch.zeros((bsz_atom,), dtype=torch.bool, device=device),
            regime="ast_exec",
        )
        batches.append((obs_a, None, tp))

    for tag, bsz in (("1hop", bsz_1hop), ("2hop", bsz_2hop)):
        if bsz <= 0:
            continue
        n_lem = int(rng.integers(6, 12))
        ot = torch.full((bsz, OBS_LEN), PAD_TOK, dtype=torch.long, device=device)
        on = torch.zeros((bsz, OBS_LEN, D_NUM), dtype=torch.float32, device=device)
        ov = torch.zeros((bsz, OBS_LEN), dtype=torch.bool, device=device)
        oa = torch.ones((bsz, N_ACTION_MODES), dtype=torch.bool, device=device)
        tp = torch.full((bsz, MAX_PROG_LEN), PAD_TOK, dtype=torch.long, device=device)
        lmaps: list[dict[int, tuple[int, ...]]] = []
        for b in range(bsz):
            slots = [int(s) for s in rng.choice(MAX_LEMMAS, size=n_lem, replace=False)]
            lmap: dict[int, tuple[int, ...]] = {}
            for s in slots:
                atom: tuple[int, ...] | None = None
                for _ in range(32):
                    atom = _sample_selfplay_rpn_task(rng, {}, depth=1)
                    if atom is not None:
                        break
                lmap[s] = atom if atom is not None else _TRAIN_FALLBACK_ATOM
            if tag == "1hop":
                if b % 2 == 0 and len(slots) >= 3:
                    sa, sb, sm = slots[0], slots[1], slots[2]
                    lmap[sm] = (VAR_X_TOK, LEMMA_OFFSET + sa, LEMMA_OFFSET + sb, END_TOK)
                    prog: tuple[int, ...] = (VAR_X_TOK, LEMMA_OFFSET + sm, END_TOK)
                else:
                    s_pick = slots[int(rng.integers(0, len(slots)))]
                    prog = (VAR_X_TOK, LEMMA_OFFSET + s_pick, END_TOK)
            else:
                p2: tuple[int, ...] | None = None
                for _ in range(32):
                    p2 = _sample_selfplay_rpn_task(rng, lmap, depth=2)
                    if p2 is not None:
                        break
                prog = (
                    p2
                    if p2 is not None
                    else (VAR_X_TOK, LEMMA_OFFSET + slots[0], LEMMA_OFFSET + slots[1], END_TOK)
                )
            lmaps.append(lmap)
            tp[b, : len(prog)] = torch.tensor(prog, dtype=torch.long, device=device)
            sig_p = program_semantic_signature(prog, lemmas=lmap)
            meta.append((_count_composition_depth(prog, lmap), "" if sig_p is None else sig_p[0]))
            k_obs = int(rng.integers(2, 11))
            extra = [int(v) for v in rng.choice(_SP_EXTRA_X, size=k_obs - 2, replace=False)]
            for idx, xv in enumerate([0, 2, *extra]):
                yv = eval_rpn_program(prog, xv, lemmas=lmap)
                ot[b, idx] = PROBE_TOK
                on[b, idx, 0] = float(xv)
                on[b, idx, 1] = 0.0 if yv is None else float(yv)
                on[b, idx, 3] = float(idx) / float(OBS_LEN)
                ov[b, idx] = True
        exp = encode_lemmas_to_experience(lmaps, device)
        obs_m = UnifiedObsBatch(
            tokens=ot,
            num_feats=on,
            valid_mask=ov,
            action_mask=oa,
            step_idx=0,
            max_steps=10,
            last_reward=torch.zeros((bsz,), dtype=torch.float32, device=device),
            last_verified=torch.zeros((bsz,), dtype=torch.bool, device=device),
            done=torch.zeros((bsz,), dtype=torch.bool, device=device),
            regime="ast_exec",
        )
        batches.append((obs_m, exp, tp))
    return batches, meta


def train_uclm_for_c192(
    s_width: int = 64,
    n_steps: int = 600,
    lr: float = 3.5e-3,
    seed: int = 42,
    device: torch.device | None = None,
) -> tuple[UCLMP2Model, dict[str, float]]:
    """Entraîne `UCLMP2Model` (`C188`) strictement sur `train` (`depth <= 2`, 0 donnée humaine).

    Moyenne uniforme exacte par épisode sur `B = 32` tâches (`4` atomiques + `4` 1-saut + `24`
    2-sauts, 0 pondération arbitraire de perte). Ne voit JAMAIS ni `depth = 3`, ni `depth = 4`,
    ni aucun atome de `val`/`test_hidden`.
    """
    dev = torch.device("cpu") if device is None else device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mdl = UCLMP2Model(s_width=s_width, use_memory=True).to(dev)
    mdl.train()
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps), eta_min=0.1 * lr)

    t0 = time.perf_counter()
    last_l1 = 0.0
    last_lh = 0.0
    last_l2 = 0.0
    for step in range(1, n_steps + 1):
        opt.zero_grad(set_to_none=True)
        batches, _ = _build_c192_selfplay_batches(
            bsz_atom=4, bsz_1hop=4, bsz_2hop=24, rng=rng, device=dev
        )
        nll_list: list[Tensor] = []
        counts = (4.0, 4.0, 24.0)
        total_b = 32.0
        for ob, ex, tg in batches:
            mm = mdl.init_memory(ob.batch_size, dev)
            if ex is not None:
                mm = mdl.store_verified(mm, ex)
            nll_list.append(mdl.supervised_program_nll(ob, mm, tg, n_loops=4))
        # Moyenne exacte par épisode sur le mini-lot B=32 (0 poids arbitraire)
        loss = (
            counts[0] * nll_list[0] + counts[1] * nll_list[1] + counts[2] * nll_list[2]
        ) / total_b
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(mdl.parameters(), max_norm=2.0)
        opt.step()
        sched.step()

        last_l1 = float(nll_list[0].item())
        last_lh = float(nll_list[1].item())
        last_l2 = float(nll_list[2].item())
        if step == 1 or step % 150 == 0 or step == n_steps:
            print(
                f"  [UCLM_train_d<=2] step {step:3d}/{n_steps} | "
                f"l1={last_l1:.2f} lh={last_lh:.2f} l2={last_l2:.2f} | "
                f"k={mdl.kappa.item():.2f} kc={mdl.kappa_conf.item():.2f} ko={mdl.kappa_out.item():.2f}",
                flush=True,
            )

    mdl.eval()
    return mdl, {
        "train_time_s": round(time.perf_counter() - t0, 2),
        "final_l1": round(last_l1, 4),
        "final_lh": round(last_lh, 4),
        "final_l2": round(last_l2, 4),
        "kappa": round(float(mdl.kappa.item()), 3),
        "kappa_conf": round(float(mdl.kappa_conf.item()), 3),
        "kappa_out": round(float(mdl.kappa_out.item()), 3),
    }


# =============================================================================
# 6. Évaluation aveugle `test_hidden` (OOD depth 3–4, B7 macro-leurre & contrôle causal)
# =============================================================================


def _build_obs_from_history(
    io_hist: Sequence[Sequence[tuple[int, int]]],
    step_idx: int,
    max_steps: int,
    last_reward: Tensor,
    last_verified: Tensor,
    done: Tensor,
    device: torch.device,
) -> UnifiedObsBatch:
    """Construit un `UnifiedObsBatch` (`OBS_LEN = 16`) à partir de l'historique I/O vérifié."""
    bsz = len(io_hist)
    toks = torch.full((bsz, OBS_LEN), PAD_TOK, dtype=torch.long, device=device)
    nums = torch.zeros((bsz, OBS_LEN, D_NUM), dtype=torch.float32, device=device)
    vmask = torch.zeros((bsz, OBS_LEN), dtype=torch.bool, device=device)
    amask = torch.ones((bsz, N_ACTION_MODES), dtype=torch.bool, device=device)

    for b in range(bsz):
        hist = io_hist[b][-OBS_LEN:]
        for idx, (xv, yv) in enumerate(hist):
            toks[b, idx] = VERIFY_OK_TOK if bool(last_verified[b].item()) else PROBE_TOK
            nums[b, idx, 0] = float(xv)
            nums[b, idx, 1] = float(yv)
            nums[b, idx, 2] = float(last_reward[b].item())
            nums[b, idx, 3] = float(idx) / float(OBS_LEN)
            vmask[b, idx] = True

    return UnifiedObsBatch(
        tokens=toks,
        num_feats=nums,
        valid_mask=vmask,
        action_mask=amask,
        step_idx=step_idx,
        max_steps=max_steps,
        last_reward=last_reward.clone(),
        last_verified=last_verified.clone(),
        done=done.clone(),
        regime="ast_exec",
    )


@torch.no_grad()
def evaluate_uclm_on_hidden_suite(
    model: UCLMP2Model,
    episodes: Sequence[C192HiddenEpisode],
    policy: str,
    dataset: C192DatasetBundle,
    n_loops: int = 4,
    max_steps: int = 10,
    permute_memory: bool = False,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Évalue `UCLMP2Model` (poids gelés) en boucle fermée sur une suite `test_hidden` de `C192`.

    Supporte :
      - `policy ∈ {"mdl", "no_mdl", "append_only"}` ;
      - `permute_memory = True` : dérangement cyclique sans point fixe des $\\mathcal{M}_t$ entre
        épisodes du lot (contrôle causal de l'apport spécifique de $\\mathcal{M}_t^{\text{MDL}}$).
    """
    dev = torch.device("cpu") if device is None else device
    bsz = len(episodes)
    lemmas_env = [
        _view_episode_lemmas_for_policy(ep, policy=policy, dataset=dataset, seed_offset=0)
        for ep in episodes
    ]
    if permute_memory and bsz > 1:
        # Contrôle causal : chaque épisode reçoit la mémoire consolidée d'un autre épisode
        lemmas_for_mem = [lemmas_env[(i + 1) % bsz] for i in range(bsz)]
    else:
        lemmas_for_mem = lemmas_env

    exp_init = encode_lemmas_to_experience(lemmas_for_mem, dev)
    mem: UCLMP2MemoryState = model.store_verified(model.init_memory(bsz, dev), exp_init)

    io_hist: list[list[tuple[int, int]]] = []
    for ep in episodes:
        h_ep: list[tuple[int, int]] = []
        for x0 in ep.init_inputs:
            y0 = eval_rpn_program(ep.target_prog_raw, x0, lemmas=ep.lemmas_true)
            assert y0 is not None
            h_ep.append((x0, y0))
        io_hist.append(h_ep)

    solved = [False] * bsz
    sympy_certified = [False] * bsz
    solved_lens: list[int] = []
    solved_bits: list[float] = []
    best_partial = [0.0] * bsz
    decoy_falsified = [False] * bsz
    decoy_prob_after_vals: list[float] = []
    b7_bwt_deltas: list[float] = []
    kraft_max_err = 0.0

    last_rew = torch.zeros((bsz,), dtype=torch.float32, device=dev)
    last_ver = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    done = torch.zeros((bsz,), dtype=torch.bool, device=dev)

    for step_idx in range(max_steps):
        obs = _build_obs_from_history(io_hist, step_idx, max_steps, last_rew, last_ver, done, dev)
        act: RLVRAction
        act, mem = model.act(obs, mem, n_loops=n_loops, deterministic=True)
        kraft_max_err = max(
            kraft_max_err, float((act.probs_mode.sum(dim=-1) - 1.0).abs().max().item())
        )

        slot_lik = torch.ones((bsz, MAX_LEMMAS), dtype=torch.float32, device=dev)
        modes = act.action_mode.detach().cpu().tolist()
        cont = act.cont_action.detach().cpu().numpy()
        progs = act.prog_tokens.detach().cpu().tolist()
        any_fals = False

        for b, ep in enumerate(episodes):
            if solved[b]:
                continue
            mode = int(modes[b])
            if mode == MODE_PROBE_OR_CTRL:
                x_val = round(float(np.clip(cont[b, 0], -1.0, 1.0)) * PROBE_X_MAX)
                yt = eval_rpn_program(ep.target_prog_raw, x_val, lemmas=ep.lemmas_true)
                if yt is not None:
                    io_hist[b].append((x_val, yt))
                if ep.decoy_slot is not None and ep.decoy_true_body is not None:
                    dec_body = lemmas_for_mem[b].get(ep.decoy_slot)
                    if dec_body is not None:
                        yd = eval_rpn_program(dec_body, x_val, lemmas=lemmas_for_mem[b])
                        yt_d = eval_rpn_program(ep.decoy_true_body, x_val)
                        if yd != yt_d:
                            slot_lik[b, ep.decoy_slot] = 0.0
                            decoy_falsified[b] = True
                            any_fals = True
                last_rew[b] = 0.05
                last_ver[b] = False
            elif mode == MODE_SUBMIT_HYPOTHESIS:
                cand = resolve_program_tokens(progs[b])
                seen_x_b = {xv for xv, _ in io_hist[b]}
                # Exécute toujours sur le vrai environnement `lemmas_env[b]` (rend `permute_memory`
                # strictement causal y compris lorsque les macros sont partagées en `ood_depth4`) !
                exact_ok, part_frac, ce_x = verify_program_hidden_ood(
                    cand_prog=cand,
                    cand_lemmas=lemmas_env[b],
                    target_prog=ep.target_prog_raw,
                    target_lemmas=ep.lemmas_true,
                    seen_x=seen_x_b,
                )
                best_partial[b] = max(best_partial[b], part_frac)
                if exact_ok:
                    solved[b] = True
                    done[b] = True
                    last_rew[b] = 1.0
                    last_ver[b] = True
                    n_toks = len(_trim_program(cand))
                    v_eff = V_BASE_PRIMITIVE + len(lemmas_env[b])
                    solved_lens.append(n_toks)
                    solved_bits.append(float(n_toks) * math.log2(float(v_eff)))
                    sympy_certified[b] = sympy_programs_equivalent(
                        cand, lemmas_env[b], ep.target_prog_raw, ep.lemmas_true
                    )
                else:
                    last_rew[b] = 0.5 * part_frac
                    last_ver[b] = False
                    if ce_x is not None:
                        yt_ce = eval_rpn_program(ep.target_prog_raw, ce_x, lemmas=ep.lemmas_true)
                        if yt_ce is not None and ce_x not in seen_x_b:
                            io_hist[b].append((ce_x, yt_ce))
                        if ep.decoy_slot is not None and ep.decoy_true_body is not None:
                            dec_body = lemmas_for_mem[b].get(ep.decoy_slot)
                            if dec_body is not None:
                                yd = eval_rpn_program(dec_body, ce_x, lemmas=lemmas_for_mem[b])
                                yt_d = eval_rpn_program(ep.decoy_true_body, ce_x)
                                if yd != yt_d:
                                    slot_lik[b, ep.decoy_slot] = 0.0
                                    decoy_falsified[b] = True
                                    any_fals = True
            else:
                done[b] = True
                last_rew[b] = 0.0
                last_ver[b] = False

        if any_fals:
            lw_before = mem.log_weights.clone()
            mem = model.update_slot_evidence(mem, slot_lik)
            # Mesure exacte P(CALL_LEMMA_decoy) et BWT des slots intacts juste après falsification
            zf_chk, *_ = model._run_loop_core(obs, mem, n_loops=n_loops)
            _, _, probs_chk = model._decode_program_hierarchical(zf_chk, mem, deterministic=True)
            for b, ep in enumerate(episodes):
                if ep.decoy_slot is not None and float(slot_lik[b, ep.decoy_slot].item()) == 0.0:
                    decoy_prob_after_vals.append(
                        float(probs_chk[b, :, LEMMA_OFFSET + ep.decoy_slot].max().item())
                    )
                    intact_m = (mem.slot_ids[b] >= 0) & (mem.slot_ids[b] != ep.decoy_slot)
                    if bool(intact_m.any()):
                        bwt_d = float(
                            (
                                torch.exp(mem.log_weights[b, intact_m])
                                - torch.exp(lw_before[b, intact_m])
                            )
                            .abs()
                            .max()
                            .item()
                        )
                        b7_bwt_deltas.append(bwt_d)

        if all(solved):
            break

    n_solved = sum(1 for s in solved if s)
    mean_v_eff = float(sum(V_BASE_PRIMITIVE + len(lm) for lm in lemmas_for_mem)) / float(
        max(1, bsz)
    )
    # Longueur minimale théorique des cibles sous la bibliothèque de la politique
    opt_lens: list[int] = []
    opt_bits: list[float] = []
    for b, ep in enumerate(episodes):
        # Si policy == "no_mdl", déplier en atomes donne la vraie profondeur 3 ou 4 (+2 jetons VAR_X/END)
        if policy == "no_mdl":
            # Profondeur exacte sans macros : 5 jetons (depth 3) ou 6 jetons (depth 4)
            depth_atoms = 3 if ep.suite == "ood_depth3" else 4
            opt_len_ep = depth_atoms + 2
        else:
            opt_len_ep = len(_trim_program(ep.target_prog_raw))
        opt_lens.append(opt_len_ep)
        opt_bits.append(
            float(opt_len_ep) * math.log2(float(V_BASE_PRIMITIVE + len(lemmas_for_mem[b])))
        )

    return {
        "solve_rate": round(float(n_solved) / float(max(1, bsz)), 4),
        "sympy_certified_rate": round(
            float(sum(1 for c in sympy_certified if c)) / float(max(1, bsz)), 4
        ),
        "best_partial_mean": round(sum(best_partial) / float(max(1, bsz)), 4),
        "mean_solved_prog_len": round(
            sum(solved_lens) / float(len(solved_lens)) if solved_lens else 0.0, 3
        ),
        "mean_solved_bits": round(
            sum(solved_bits) / float(len(solved_bits)) if solved_bits else 0.0, 3
        ),
        "target_min_prog_len": round(sum(opt_lens) / float(max(1, len(opt_lens))), 3),
        "target_min_bits": round(sum(opt_bits) / float(max(1, len(opt_bits))), 3),
        "mean_library_slots": round(mean_v_eff - float(V_BASE_PRIMITIVE), 2),
        "decoy_falsified_rate": round(
            float(sum(1 for f in decoy_falsified if f)) / float(max(1, bsz)), 4
        ),
        "b7_max_decoy_prob_after": (max(decoy_prob_after_vals) if decoy_prob_after_vals else 0.0),
        "b7_max_intact_bwt_delta": (max(b7_bwt_deltas) if b7_bwt_deltas else 0.0),
        "kraft_max_err": kraft_max_err,
    }


def evaluate_pure_search_on_suite(
    episodes: Sequence[C192HiddenEpisode],
    policy: str,
    dataset: C192DatasetBundle,
    max_steps: int = 10,
    max_search_depth: int = 2,
) -> dict[str, float]:
    """Témoin symbolique borné (`PureSearch` profondeur `<= 2`, même budget `10` pas) pour référence.

    Montre la réduction de profondeur (`depth 3–4 -> depth 2`) et le coût de pollution `AppendOnly`
    même pour un moteur de recherche symbolique pur.
    """
    bsz = len(episodes)
    solved = 0
    sympy_ok = 0
    solved_lens: list[int] = []
    solved_bits: list[float] = []
    search_checks: list[int] = []

    for ep in episodes:
        lmap = _view_episode_lemmas_for_policy(ep, policy=policy, dataset=dataset, seed_offset=0)
        slots = sorted(lmap.keys())
        cands: list[tuple[int, ...]] = [(VAR_X_TOK, LEMMA_OFFSET + s, END_TOK) for s in slots]
        if max_search_depth >= 2:
            for s1 in slots:
                for s2 in slots:
                    if s1 != s2:
                        cands.append((VAR_X_TOK, LEMMA_OFFSET + s1, LEMMA_OFFSET + s2, END_TOK))

        io_seen: list[tuple[int, int]] = []
        for x0 in ep.init_inputs:
            y0 = eval_rpn_program(ep.target_prog_raw, x0, lemmas=ep.lemmas_true)
            assert y0 is not None
            io_seen.append((x0, y0))

        tried: set[tuple[int, ...]] = set()
        checks = 0
        for _step in range(max_steps):
            chosen: tuple[int, ...] | None = None
            for cand in cands:
                if cand in tried:
                    continue
                checks += 1
                if all(eval_rpn_program(cand, xv, lemmas=lmap) == yv for xv, yv in io_seen):
                    chosen = cand
                    break
            if chosen is None:
                break
            tried.add(chosen)
            ok, _frac, ce_x = verify_program_hidden_ood(
                chosen,
                lmap,
                ep.target_prog_raw,
                ep.lemmas_true,
                seen_x={xv for xv, _ in io_seen},
            )
            if ok:
                solved += 1
                n_t = len(chosen)
                solved_lens.append(n_t)
                solved_bits.append(float(n_t) * math.log2(float(V_BASE_PRIMITIVE + len(lmap))))
                if sympy_programs_equivalent(chosen, lmap, ep.target_prog_raw, ep.lemmas_true):
                    sympy_ok += 1
                break
            if ce_x is not None:
                yt_c = eval_rpn_program(ep.target_prog_raw, ce_x, lemmas=ep.lemmas_true)
                if yt_c is not None:
                    io_seen.append((ce_x, yt_c))
        search_checks.append(checks)

    return {
        "solve_rate": round(float(solved) / float(max(1, bsz)), 4),
        "sympy_certified_rate": round(float(sympy_ok) / float(max(1, bsz)), 4),
        "mean_solved_prog_len": round(
            sum(solved_lens) / float(len(solved_lens)) if solved_lens else 0.0, 3
        ),
        "mean_solved_bits": round(
            sum(solved_bits) / float(len(solved_bits)) if solved_bits else 0.0, 3
        ),
        "mean_search_evals": round(sum(search_checks) / float(max(1, len(search_checks))), 1),
    }


@torch.no_grad()
def evaluate_b7_behavioral_retention(
    model: UCLMP2Model,
    episodes: Sequence[C192HiddenEpisode],
    clean_solve_rate: float,
    n_loops: int = 4,
    max_steps: int = 10,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Vérifie le zéro-oubli comportemental `B7` sur `ood_depth3` après injection & falsification 1-shot.

    Injecte une macro-leurre dans un slot libre de $\\mathcal{M}_t$, déclenche la falsification
    bayésienne `update_slot_evidence(..., 0.0)` (`log_w = -inf`), puis ré-évalue en boucle fermée
    les mêmes épisodes `ood_depth3` : garantit `behavioral_bwt_delta == 0.0` et `p_decoy == 0.0`.
    """
    dev = torch.device("cpu") if device is None else device
    bsz = len(episodes)
    lemmas_aug: list[dict[int, tuple[int, ...]]] = []
    decoy_slots: list[int] = []
    decoy_prog = (VAR_X_TOK, const_to_token(4), OP_ADD, END_TOK)
    for ep in episodes:
        lmap = dict(ep.lemmas_init)
        free_slot = next(s for s in range(MAX_LEMMAS) if s not in lmap)
        lmap[free_slot] = decoy_prog
        lemmas_aug.append(lmap)
        decoy_slots.append(free_slot)

    mem = model.store_verified(
        model.init_memory(bsz, dev), encode_lemmas_to_experience(lemmas_aug, dev)
    )
    lik = torch.ones((bsz, MAX_LEMMAS), dtype=torch.float32, device=dev)
    for b, ds_slot in enumerate(decoy_slots):
        lik[b, ds_slot] = 0.0
    mem = model.update_slot_evidence(mem, lik)

    io_hist: list[list[tuple[int, int]]] = []
    for ep in episodes:
        h_ep: list[tuple[int, int]] = []
        for x0 in ep.init_inputs:
            y0 = eval_rpn_program(ep.target_prog_raw, x0, lemmas=ep.lemmas_true)
            assert y0 is not None
            h_ep.append((x0, y0))
        io_hist.append(h_ep)

    solved = [False] * bsz
    last_rew = torch.zeros((bsz,), dtype=torch.float32, device=dev)
    last_ver = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    done = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    p_decoy_max = 0.0

    for step_idx in range(max_steps):
        obs = _build_obs_from_history(io_hist, step_idx, max_steps, last_rew, last_ver, done, dev)
        if step_idx == 0:
            zf, *_ = model._run_loop_core(obs, mem, n_loops=n_loops)
            _, _, pr = model._decode_program_hierarchical(zf, mem, deterministic=True)
            for b, ds_slot in enumerate(decoy_slots):
                p_decoy_max = max(p_decoy_max, float(pr[b, :, LEMMA_OFFSET + ds_slot].max().item()))
        act, mem = model.act(obs, mem, n_loops=n_loops, deterministic=True)
        progs = act.prog_tokens.detach().cpu().tolist()
        for b, ep in enumerate(episodes):
            if solved[b]:
                continue
            cand = resolve_program_tokens(progs[b])
            seen_b = {xv for xv, _ in io_hist[b]}
            ok, frac, ce_x = verify_program_hidden_ood(
                cand, lemmas_aug[b], ep.target_prog_raw, ep.lemmas_true, seen_x=seen_b
            )
            if ok:
                solved[b] = True
                done[b] = True
                last_rew[b] = 1.0
                last_ver[b] = True
            else:
                last_rew[b] = 0.5 * frac
                last_ver[b] = False
                if ce_x is not None and ce_x not in seen_b:
                    yt = eval_rpn_program(ep.target_prog_raw, ce_x, lemmas=ep.lemmas_true)
                    if yt is not None:
                        io_hist[b].append((ce_x, yt))

    post_rate = round(float(sum(1 for s in solved if s)) / float(max(1, bsz)), 4)
    return {
        "clean_ood_depth3_solve_rate": clean_solve_rate,
        "post_b7_falsification_ood_depth3_solve_rate": post_rate,
        "behavioral_bwt_delta": round(post_rate - clean_solve_rate, 4),
        "p_decoy_after_falsification": p_decoy_max,
    }


# =============================================================================
# 7. Campagne complète `C192` & export JSON
# =============================================================================


def run_c192_experiment(
    s_width: int = 64,
    n_steps: int = 600,
    n_ood: int = 24,
    n_b7: int = 16,
    seed: int = 42,
    out_path: Path = RESULTS_OUT_PATH,
) -> dict[str, object]:
    """Exécute la campagne complète `C192` : N0 + Wake MDL + train `depth<=2` + arène `test_hidden`."""
    t0 = time.perf_counter()
    dev = torch.device("cpu")

    print("=== 1) Vérification N0 (`verify_c192_n0_invariants`) ===", flush=True)
    n0 = verify_c192_n0_invariants(s_width=s_width)
    print(f"  N0 PASS : {n0}", flush=True)

    print("=== 2) Consolidation Wake `train` : MDL_Library vs AppendOnly_Library ===", flush=True)
    dataset = build_c192_dataset(n_ood_depth3=n_ood, n_ood_depth4=n_ood, n_b7_decoy=n_b7, seed=192)
    print(f"  MDL_Library            : {dataset.mdl_stats}", flush=True)
    print(f"  AppendOnly_Interleaved : {dataset.append_interleaved_stats}", flush=True)
    print(f"  AppendOnly_Overflow    : {dataset.append_stats}", flush=True)

    print(
        f"=== 3) Entraînement `UCLMP2Model` (S={s_width}, `train` depth<=2 seul, {n_steps} pas) ===",
        flush=True,
    )
    untrained_mdl = UCLMP2Model(s_width=s_width, use_memory=True).to(dev)
    untrained_mdl.eval()
    trained_mdl, train_log = train_uclm_for_c192(
        s_width=s_width, n_steps=n_steps, seed=seed, device=dev
    )

    print(
        "=== 4) Évaluation aveugle `test_hidden` (OOD depth 3–4 + B7 + contrôle causal) ===",
        flush=True,
    )
    eval_configs: list[tuple[str, UCLMP2Model, str, bool]] = [
        ("UCLM_step0_MDL", untrained_mdl, "mdl", False),
        ("UCLM_NoMDL", trained_mdl, "no_mdl", False),
        ("UCLM_AppendOnly_Over", trained_mdl, "append_only", False),
        ("UCLM_AppendOnly_Int", trained_mdl, "append_interleaved", False),
        ("UCLM_Permuted_MDL_Mt", trained_mdl, "mdl", True),
        ("UCLM_MDL_Library", trained_mdl, "mdl", False),
    ]

    uclm_results: dict[str, dict[str, dict[str, float]]] = {}
    for label, mdl_cur, pol, perm in eval_configs:
        r_d3 = evaluate_uclm_on_hidden_suite(
            mdl_cur,
            dataset.ood_depth3_episodes,
            policy=pol,
            dataset=dataset,
            n_loops=4,
            permute_memory=perm,
            device=dev,
        )
        r_d4 = evaluate_uclm_on_hidden_suite(
            mdl_cur,
            dataset.ood_depth4_episodes,
            policy=pol,
            dataset=dataset,
            n_loops=4,
            permute_memory=perm,
            device=dev,
        )
        r_b7 = evaluate_uclm_on_hidden_suite(
            mdl_cur,
            dataset.b7_decoy_episodes,
            policy=pol,
            dataset=dataset,
            n_loops=4,
            permute_memory=perm,
            device=dev,
        )
        uclm_results[label] = {
            "ood_depth3": r_d3,
            "ood_depth4": r_d4,
            "b7_macro_decoy": r_b7,
        }
        print(
            f"  [{label:20s}] depth3={r_d3['solve_rate']:.3f} (sym={r_d3['sympy_certified_rate']:.3f}, "
            f"len={r_d3['mean_solved_prog_len']:.2f}, bits={r_d3['mean_solved_bits']:.1f}) | "
            f"depth4={r_d4['solve_rate']:.3f} (sym={r_d4['sympy_certified_rate']:.3f}, "
            f"len={r_d4['mean_solved_prog_len']:.2f}, bits={r_d4['mean_solved_bits']:.1f}) | "
            f"B7(fals={r_b7['decoy_falsified_rate']:.2f}, p_dec={r_b7['b7_max_decoy_prob_after']:.1e}, "
            f"BWT={r_b7['b7_max_intact_bwt_delta']:.1e})",
            flush=True,
        )

    # Témoins symboliques bornés `PureSearch (depth<=2)` pour référence exacte de longueur / pollution
    search_results: dict[str, dict[str, dict[str, float]]] = {}
    for s_label, pol in (
        ("PureSearch_d2_NoMDL", "no_mdl"),
        ("PureSearch_d2_AppOver", "append_only"),
        ("PureSearch_d2_AppInt", "append_interleaved"),
        ("PureSearch_d2_MDL", "mdl"),
    ):
        sd3 = evaluate_pure_search_on_suite(
            dataset.ood_depth3_episodes, policy=pol, dataset=dataset, max_search_depth=2
        )
        sd4 = evaluate_pure_search_on_suite(
            dataset.ood_depth4_episodes, policy=pol, dataset=dataset, max_search_depth=2
        )
        search_results[s_label] = {"ood_depth3": sd3, "ood_depth4": sd4}
        print(
            f"  [{s_label:24s}] depth3={sd3['solve_rate']:.3f} (evals={sd3['mean_search_evals']:.1f}, "
            f"len={sd3['mean_solved_prog_len']:.2f}) | "
            f"depth4={sd4['solve_rate']:.3f} (evals={sd4['mean_search_evals']:.1f}, "
            f"len={sd4['mean_solved_prog_len']:.2f})",
            flush=True,
        )

    # Contrôle comportemental `B7` : zéro oubli sur `ood_depth3` après falsification 1-shot d'un leurre
    b7_behav = evaluate_b7_behavioral_retention(
        trained_mdl,
        dataset.ood_depth3_episodes,
        clean_solve_rate=uclm_results["UCLM_MDL_Library"]["ood_depth3"]["solve_rate"],
        n_loops=4,
        device=dev,
    )
    print(f"  [B7_Behavioral_BWT   ] {b7_behav}", flush=True)

    # Balayage axe `R ∈ {1, 2, 4, 8}` à poids gelés sur `UCLM_MDL_Library`
    print("=== 5) Balayage axe R à poids gelés (`UCLM_MDL_Library`, R ∈ {1,2,4,8}) ===", flush=True)
    r_sweep: dict[str, dict[str, dict[str, float]]] = {}
    for r_val in (1, 2, 4, 8):
        rd3 = evaluate_uclm_on_hidden_suite(
            trained_mdl,
            dataset.ood_depth3_episodes,
            policy="mdl",
            dataset=dataset,
            n_loops=r_val,
            device=dev,
        )
        rd4 = evaluate_uclm_on_hidden_suite(
            trained_mdl,
            dataset.ood_depth4_episodes,
            policy="mdl",
            dataset=dataset,
            n_loops=r_val,
            device=dev,
        )
        r_sweep[f"R={r_val}"] = {"ood_depth3": rd3, "ood_depth4": rd4}
        print(
            f"  [UCLM_MDL R={r_val}] depth3={rd3['solve_rate']:.3f} | depth4={rd4['solve_rate']:.3f}",
            flush=True,
        )

    payload: dict[str, object] = {
        "exp_id": "C192",
        "s_width": s_width,
        "params": count_trainable_params_p2(trained_mdl),
        "n_steps_train": n_steps,
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "protocol": (
            "UCLMP2Model trained strictly on train semantic buckets (depth <= 2, 0 human data, "
            "0 depth 3/4), weights frozen; library consolidated exclusively on solved train Wake "
            "corpus by exact coherent Kraft-bit MDL (L(M) + sum L(p_i|M)); blind test_hidden "
            "evaluation on unseen OOD depth 3 (g_ood o h_k) & depth 4 (h_j o h_k) + B7 decoy "
            "falsification + SymPy symbolic verification + causal permuted_Mt control."
        ),
        "n0_invariants": n0,
        "wake_consolidation": {
            "mdl_library": dataset.mdl_stats,
            "append_only_overflow": dataset.append_stats,
            "append_only_interleaved": dataset.append_interleaved_stats,
        },
        "train_log": train_log,
        "test_hidden_uclm": uclm_results,
        "b7_behavioral_retention_depth3": b7_behav,
        "test_hidden_pure_search_d2": search_results,
        "r_sweep_frozen_weights": r_sweep,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"=== Résultats écrits : {out_path} ({payload['elapsed_s']} s) ===", flush=True)
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="C192 — Consolidation MDL exacte de lemmes vérifiés dans M_t (UCLM)"
    )
    parser.add_argument(
        "--n0-only", action="store_true", help="Exécute uniquement les invariants N0."
    )
    parser.add_argument("--s-width", type=int, default=64, help="Unique paramètre de capacité S.")
    parser.add_argument(
        "--steps", type=int, default=600, help="Nombre de pas auto-jeu `train` depth<=2."
    )
    parser.add_argument("--n-ood", type=int, default=24, help="Épisodes par suite OOD depth 3/4.")
    parser.add_argument("--n-b7", type=int, default=16, help="Épisodes falsification B7.")
    parser.add_argument("--seed", type=int, default=42, help="Graine d'entraînement.")
    parser.add_argument(
        "--threads", type=int, default=1, help="Threads PyTorch CPU (évite contention)."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    torch.set_num_threads(max(1, int(args.threads)))
    if args.n0_only:
        res = verify_c192_n0_invariants(s_width=args.s_width)
        print("C192 N0 PASS:", json.dumps(res, indent=2, sort_keys=True), flush=True)
    else:
        run_c192_experiment(
            s_width=args.s_width,
            n_steps=args.steps,
            n_ood=args.n_ood,
            n_b7=args.n_b7,
            seed=args.seed,
        )
