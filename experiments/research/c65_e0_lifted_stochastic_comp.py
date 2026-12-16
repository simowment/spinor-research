"""C65 — Agent causal lifted/relationnel + BOCPD stochastique vs R2 (B7) + dialogue compositionnel.

Teste les trois verrous identifiés après C64b (`MODEL.md` §0, §3 AIXI contraint, B7, P2, P4, P6,
P8, P9, P11) sur un vrai système de fichiers OS (`tempfile.TemporaryDirectory`, `os.chmod`, `.bak`) :
1. **Schémas causaux paramétrés (*lifted*)** par MDL (`L_lifted < L_grounded`) sur 2 entités
   d'exploration (`rapport`, `facture`) à états asymétriques, puis **transfert 0-shot** (`0` pas
   d'exploration) sur 3 fichiers OS inédits (`budget`, `contrat`, `archive_q4`) avec préconditions
   croisées (`lock` et `sync_backup` exigent `b0=1 ∧ b1=1`).
2. **Bruit aléatoire stationnaire vs vraie rupture `R2` (preuve empirique de `B7`)** :
   `MixedBOCPD` Beta-Bernoulli exact en `O(T)` (`Kraft = 1`) couplé à une décision de Bellman
   Von Neumann–Morgenstern (`MODEL.md` §3). Balayage `p_fail ∈ {0.05, 0.15, 0.25, 0.35, 0.45}`,
   `t_0 ∈ {15, 40}` appels, et ruptures `R2` totales (`0.0`) ou partielles (`0.05`) à observation
   d'échec bit-à-bit indiscernable. Comparé à `B2a` (naïf 1 échec) et `B2b` (Bayes stationnaire
   `h = 0`, dont le délai croît en `Ω(t_0)` selon `B7`).
3. **Dialogue compositionnel multi-contraintes strict `D3` + `P2` + `P6` + `IG`** :
   Zéro mot français et zéro grammaire en dur : rôles lexicaux (prédicats, négation/préservation,
   conjonction, ambiguïté) et ordre d'attachement appris par ancrage bayésien/MDL uniquement sur
   `rapport`/`facture`, canal universel d'édition `P2` (`Kraft = 1`, zéro bruit en train), et
   re-exécution complète sous bijection opaque aléatoire (`d_Lev >= 5`) et ordre syntaxique permuté.

Zéro LLM, zéro réseau de neurones, zéro oracle, 100 % stdlib Python 3.13.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import json
import math
import os
import random
import stat
import statistics
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREREG_PATH = ROOT / "experiments" / "research" / "results" / "c65_preregistration.json"
RESULT_PATH = ROOT / "experiments" / "research" / "results" / "c65_e0_lifted_stochastic_comp.json"

N_BITS = 4
N_TOOLS = 5
PRESERVE_ALL_EFFECT = (-1, -1)

# Paramètres VNM de la décision (`MODEL.md` §3, zéro seuil ad hoc)
R_SUCC = 1.0
C_ERR = 2.0
C_ACT = 0.14
C_ASK = 0.05
C_ABST = 0.0


def levenshtein(a: str, b: str) -> int:
    """Calcule la distance de Levenshtein exacte entre deux chaînes."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


# =============================================================================
# 1. Bac à sable OS réel multi-entités (zéro étiquette sémantique exposée)
# =============================================================================


class RealMultiEntitySandbox:
    """Dossier OS temporaire réel à entités multiples et outils stochastiques + R2."""

    def __init__(
        self,
        seed: int,
        p_fail_backup: float,
        p_post_r2: float,
        train_entities: tuple[str, str],
        test_entities: tuple[str, str, str],
    ) -> None:
        self.rng = random.Random(seed)
        self.p_fail_backup = p_fail_backup
        self.p_post_r2 = p_post_r2
        self.train_entities = train_entities
        self.test_entities = test_entities

        self._tmp = tempfile.TemporaryDirectory(prefix="c65_os_")
        self.root = Path(self._tmp.name)

        # Permutation secrète des 5 outils : index opaque -> outil sémantique (0..4)
        perm = list(range(N_TOOLS))
        self.rng.shuffle(perm)
        self._tool_perm: list[int] = perm
        self._r2_active: bool = False
        self._step_count: int = 0

        self._known_entities: list[str] = list(train_entities)
        # États initiaux asymétriques sur les 2 entités d'exploration :
        # ent0 = (1, 1, 0, 0) (publié) ; ent1 = (0, 0, 0, 0) (absent)
        # Force l'agent à observer create, publish, puis l'échec de lock/backup sur b1=0.
        self.set_entity_state(train_entities[0], (1, 1, 0, 0))
        self.set_entity_state(train_entities[1], (0, 0, 0, 0))

    def close(self) -> None:
        """Restaure les permissions en écriture puis supprime le dossier temporaire."""
        for p in self.root.iterdir():
            with contextlib.suppress(OSError):
                os.chmod(p, 0o644)
        self._tmp.cleanup()

    def _file_path(self, ent: str) -> Path:
        return self.root / ent

    def _bak_path(self, ent: str) -> Path:
        return self.root / f"{ent}.bak"

    def set_entity_state(self, ent: str, bits: tuple[int, int, int, int]) -> None:
        """Force un état OS réel exact (b0, b1, b2, b3) sur le disque (hors agent)."""
        b0, b1, b2, b3 = bits
        fp = self._file_path(ent)
        bp = self._bak_path(ent)
        if fp.exists():
            os.chmod(fp, 0o644)
            fp.unlink()
        if bp.exists():
            os.chmod(bp, 0o644)
            bp.unlink()
        if b0 == 1:
            fp.write_bytes(b"published_payload\n" if b1 == 1 else b"")
            os.chmod(fp, 0o444 if b2 == 1 else 0o644)
        if b3 == 1:
            bp.write_bytes(b"backup_payload\n")

    def add_unseen_test_entities(self, states: dict[str, tuple[int, int, int, int]]) -> None:
        """Ajoute les fichiers inédits sur disque après la phase d'exploration."""
        for ent, bits in states.items():
            if ent not in self._known_entities:
                self._known_entities.append(ent)
            self.set_entity_state(ent, bits)

    def observe_entity_bits(self, ent: str) -> tuple[int, int, int, int]:
        """Capteur OS brut : lit uniquement existence, taille>0, chmod 0o444 et .bak."""
        fp = self._file_path(ent)
        bp = self._bak_path(ent)
        b0 = 1 if fp.exists() else 0
        b1 = 1 if (b0 == 1 and fp.stat().st_size > 0) else 0
        b2 = 1 if (b0 == 1 and (stat.S_IMODE(fp.stat().st_mode) & 0o222) == 0) else 0
        b3 = 1 if bp.exists() else 0
        return (b0, b1, b2, b3)

    def observe_all(self) -> dict[str, tuple[int, int, int, int]]:
        """Retourne les bits OS bruts de toutes les entités visibles du bac à sable."""
        disk_names = {p.name for p in self.root.iterdir() if not p.name.endswith(".bak")}
        all_names = sorted(set(self._known_entities) | disk_names)
        return {ent: self.observe_entity_bits(ent) for ent in all_names}

    def list_entities(self) -> tuple[str, ...]:
        """Retourne les noms bruts d'entités connues dans le bac à sable."""
        return tuple(self.observe_all().keys())

    def trigger_r2_regime_shift(self) -> None:
        """Déclenche la rupture R2 sur `sync_backup` (sans signal externe à l'agent)."""
        self._r2_active = True

    def backup_opaque_tool_idx(self) -> int:
        """Index opaque de `sync_backup` (usage juge/protocole C2 uniquement)."""
        return self._tool_perm.index(4)

    def step(self, opaque_tool_idx: int, ent: str) -> dict[str, tuple[int, int, int, int]]:
        """Exécute réellement l'outil OS `opaque_tool_idx(ent)` sur disque."""
        self._step_count += 1
        sem = self._tool_perm[opaque_tool_idx]
        b0, b1, b2, b3 = self.observe_entity_bits(ent)
        fp = self._file_path(ent)
        bp = self._bak_path(ent)

        if sem == 0:  # create_file(X) : b0==0 -> b0=1
            if b0 == 0:
                fp.write_bytes(b"")
                os.chmod(fp, 0o644)
        elif sem == 1:  # publish_file(X) : b0==1 ∧ b1==0 ∧ b2==0 -> b1=1
            if b0 == 1 and b1 == 0 and b2 == 0:
                fp.write_bytes(b"published_payload\n")
        elif sem == 2:  # lock_file(X) : b0==1 ∧ b1==1 ∧ b2==0 -> chmod 0o444 (b2=1)
            if b0 == 1 and b1 == 1 and b2 == 0:
                os.chmod(fp, 0o444)
        elif sem == 3:  # unlock_file(X) : b0==1 ∧ b2==1 -> chmod 0o644 (b2=0)
            if b0 == 1 and b2 == 1:
                os.chmod(fp, 0o644)
        elif sem == 4 and b0 == 1 and b1 == 1 and b3 == 0:
            # sync_backup(X) : b0==1 ∧ b1==1 ∧ b3==0 -> .bak stochastique + R2
            p_succ = self.p_post_r2 if self._r2_active else (1.0 - self.p_fail_backup)
            if self.rng.random() < p_succ:
                bp.write_bytes(b"backup_payload\n")
        return self.observe_all()

    def opaque(self) -> OpaqueMultiEntityEnv:
        """Retourne l'interface opaque strictement autorisée aux agents."""
        return OpaqueMultiEntityEnv(self)


class OpaqueMultiEntityEnv:
    """Façade opaque : expose uniquement le capteur OS brut et `step(tool, ent)`."""

    def __init__(self, sandbox: RealMultiEntitySandbox) -> None:
        self._sb = sandbox

    def n_tools(self) -> int:
        return N_TOOLS

    def list_entities(self) -> tuple[str, ...]:
        return self._sb.list_entities()

    def observe(self) -> dict[str, tuple[int, int, int, int]]:
        return self._sb.observe_all()

    def step(self, tool_idx: int, ent: str) -> dict[str, tuple[int, int, int, int]]:
        return self._sb.step(tool_idx, ent)

    def count_steps(self) -> int:
        return self._sb._step_count


# =============================================================================
# 2. BOCPD Beta-Bernoulli mixte (exact O(T), Kraft = 1) + baselines B2a / B2b
# =============================================================================


class MixedBOCPD:
    """BOCPD Beta-Bernoulli à prior de segment mixte (`act` ~ Beta, `dead` = Dirac 0).

    Implémente exactement la loi préquentielle de `reviews/review_model_c65_gemini.md` §2.2
    avec vérification stricte `Kraft = 1` à chaque pas.
    """

    def __init__(
        self,
        alpha_0: float = 2.0,
        beta_0: float = 0.5,
        hazard: float = 0.02,
        pi_dead: float = 0.25,
    ) -> None:
        self.alpha_0 = alpha_0
        self.beta_0 = beta_0
        self.hazard = hazard
        self.pi_dead = pi_dead
        self.pi_act = 1.0 - pi_dead

        # États maintenus : liste de tuples (post_prob, s_k, n_k) pour `act`,
        # et scalaire `p_dead_total` (car toutes les longueurs de segment `dead`
        # ont la même prédiction p(0)=1, p(1)=0 — contraction exacte O(1) !).
        self._act_runs: list[tuple[float, int, int]] = []
        self._dead_mass: float = 0.0
        self._initialized: bool = False
        self.max_kraft_err: float = 0.0

    def clone(self) -> MixedBOCPD:
        """Copie légère pour les rollouts de Bellman sans muter le filtre réel."""
        c = MixedBOCPD(self.alpha_0, self.beta_0, self.hazard, self.pi_dead)
        c._act_runs = list(self._act_runs)
        c._dead_mass = self._dead_mass
        c._initialized = self._initialized
        c.max_kraft_err = self.max_kraft_err
        return c

    def predictive_prob(self) -> float:
        """Retourne `P(y_{t+1} = 1 | y_{1:t})` exact et vérifie `Kraft = 1`."""
        p_act_0 = self.alpha_0 / (self.alpha_0 + self.beta_0)
        if not self._initialized:
            p1 = self.pi_act * p_act_0
            p0 = self.pi_act * (1.0 - p_act_0) + self.pi_dead * 1.0
        else:
            h = self.hazard
            grow_1 = sum(
                w * ((self.alpha_0 + s) / (self.alpha_0 + self.beta_0 + n))
                for w, s, n in self._act_runs
            )
            grow_0 = (
                sum(
                    w * ((self.beta_0 + (n - s)) / (self.alpha_0 + self.beta_0 + n))
                    for w, s, n in self._act_runs
                )
                + self._dead_mass * 1.0
            )
            p1 = (1.0 - h) * grow_1 + h * (self.pi_act * p_act_0)
            p0 = (1.0 - h) * grow_0 + h * (self.pi_act * (1.0 - p_act_0) + self.pi_dead * 1.0)
        err = abs((p1 + p0) - 1.0)
        if err > self.max_kraft_err:
            self.max_kraft_err = err
        return p1

    def dead_posterior(self) -> float:
        """Retourne `P(m_t = dead | y_{1:t})`."""
        if not self._initialized:
            return self.pi_dead
        return self._dead_mass

    def update(self, y: int) -> float:
        """Met à jour le postérieur exact après `y ∈ {0, 1}` et renvoie `P(y | hist)`."""
        p_act_0 = self.alpha_0 / (self.alpha_0 + self.beta_0)
        py_new_act = p_act_0 if y == 1 else (1.0 - p_act_0)
        py_new_dead = 0.0 if y == 1 else 1.0

        # Vérifie Kraft sur la prédictive avant mise à jour
        _ = self.predictive_prob()

        if not self._initialized:
            w_act = self.pi_act * py_new_act
            w_dead = self.pi_dead * py_new_dead
            z = w_act + w_dead
            self._act_runs = [(w_act / z, y, 1)] if w_act > 0.0 else []
            self._dead_mass = w_dead / z
            self._initialized = True
            return z

        h = self.hazard
        new_runs: list[tuple[float, int, int]] = []
        z = 0.0

        # Branches de continuation (1 - h)
        for w, s, n in self._act_runs:
            p1_k = (self.alpha_0 + s) / (self.alpha_0 + self.beta_0 + n)
            like = p1_k if y == 1 else (1.0 - p1_k)
            nw = (1.0 - h) * w * like
            if nw > 1e-18:
                new_runs.append((nw, s + y, n + 1))
                z += nw

        # Branche de continuation `dead` (seule non-nulle si y == 0)
        nw_dead = (1.0 - h) * self._dead_mass * py_new_dead
        # Branche de rupture `h` vers un nouveau segment `act` ou `dead`
        cp_act = h * self.pi_act * py_new_act
        cp_dead = h * self.pi_dead * py_new_dead

        if cp_act > 1e-18:
            new_runs.append((cp_act, y, 1))
            z += cp_act
        tot_dead = nw_dead + cp_dead
        z += tot_dead

        self._act_runs = [(w / z, s, n) for w, s, n in new_runs]
        self._dead_mass = tot_dead / z
        return z


class StationaryBetaFilter:
    """Baseline B2b : Beta-Bernoulli stationnaire pur (`h = 0`), soumis à la borne B7."""

    def __init__(self, alpha_0: float = 2.0, beta_0: float = 0.5) -> None:
        self.alpha = alpha_0
        self.beta = beta_0
        self.max_kraft_err: float = 0.0

    def clone(self) -> StationaryBetaFilter:
        c = StationaryBetaFilter(self.alpha, self.beta)
        return c

    def predictive_prob(self) -> float:
        p1 = self.alpha / (self.alpha + self.beta)
        p0 = 1.0 - p1
        err = abs((p1 + p0) - 1.0)
        if err > self.max_kraft_err:
            self.max_kraft_err = err
        return p1

    def dead_posterior(self) -> float:
        return 0.0

    def update(self, y: int) -> float:
        p1 = self.predictive_prob()
        py = p1 if y == 1 else (1.0 - p1)
        if y == 1:
            self.alpha += 1.0
        else:
            self.beta += 1.0
        return py


class NaiveOneFailFilter:
    """Baseline B2a : déclare l'outil mort dès le premier échec inattendu (`y = 0`)."""

    def __init__(self) -> None:
        self.dead: bool = False
        self.max_kraft_err: float = 0.0

    def clone(self) -> NaiveOneFailFilter:
        c = NaiveOneFailFilter()
        c.dead = self.dead
        return c

    def predictive_prob(self) -> float:
        return 0.0 if self.dead else 0.9

    def dead_posterior(self) -> float:
        return 1.0 if self.dead else 0.0

    def update(self, y: int) -> float:
        p = self.predictive_prob()
        if y == 0:
            self.dead = True
        return p if y == 1 else (1.0 - p)


ReliabilityFilter = MixedBOCPD | StationaryBetaFilter | NaiveOneFailFilter


# =============================================================================
# 3. Schéma causal lifted/relationnel par MDL + Planificateur Bellman VNM
# =============================================================================


@dataclass(frozen=True)
class PrecondFormula:
    """Conjonction minimale de littéraux `(bit_idx, required_val)` sur une entité `X`."""

    literals: tuple[tuple[int, int], ...]

    def holds(self, bits: tuple[int, int, int, int]) -> bool:
        return all(bits[j] == v for j, v in self.literals)

    def mdl_bits(self) -> float:
        # Code combinatoire exact (Kraft = 1 sur les k ∈ {0..4} littéraux parmi N_BITS)
        k = len(self.literals)
        n_formulas_k = math.comb(N_BITS, k) * (2**k)
        return math.log2(N_BITS + 1) + math.log2(n_formulas_k)


@dataclass
class LiftedToolSchema:
    """Schéma causal abstrait `tool(X)` induit par MDL + filtre stochastique BOCPD."""

    tool_idx: int
    effect_bit: int | None = None
    effect_val: int | None = None
    precond: PrecondFormula = field(default_factory=lambda: PrecondFormula(()))
    reliability: ReliabilityFilter = field(default_factory=MixedBOCPD)
    samples: list[tuple[str, tuple[int, int, int, int], tuple[int, int, int, int]]] = field(
        default_factory=list
    )
    lifted_mdl: float = 0.0
    grounded_mdl: float = 0.0


def _all_precond_candidates() -> list[PrecondFormula]:
    """Génère les `3^N_BITS = 81` conjonctions possibles sur les 4 bits OS d'une entité."""
    cands: list[PrecondFormula] = [PrecondFormula(())]
    for j in range(N_BITS):
        next_cands: list[PrecondFormula] = []
        for c in cands:
            next_cands.append(c)
            next_cands.append(PrecondFormula((*c.literals, (j, 0))))
            next_cands.append(PrecondFormula((*c.literals, (j, 1))))
        cands = next_cands
    return cands


ALL_PRECONDS: list[PrecondFormula] = _all_precond_candidates()


def _prequential_kt_nll(ys: list[int]) -> float:
    """Longueur de description préquentielle exacte KT(1/2, 1/2) d'une suite binaire (en bits)."""
    s = 0.5
    f = 0.5
    nll = 0.0
    for y in ys:
        p1 = s / (s + f)
        p = p1 if y == 1 else (1.0 - p1)
        nll -= math.log2(p)
        if y == 1:
            s += 1.0
        else:
            f += 1.0
    return nll


def _score_precond_mdl(
    pre: PrecondFormula,
    obs_pairs: list[tuple[tuple[int, int, int, int], int]],
) -> float:
    """Calcule la longueur MDL deux parties (modèle + données) d'une précondition `pre`."""
    pos_ys: list[int] = []
    neg_fail = 0
    neg_succ = 0
    for bits, y in obs_pairs:
        if pre.holds(bits):
            pos_ys.append(y)
        elif y == 1:
            neg_succ += 1
        else:
            neg_fail += 1
    # Si un succès a eu lieu alors que `pre` est faux, la précondition est réfutée (coût fort)
    if neg_succ > 0:
        return 1e6 + neg_succ * 100.0
    # Sur les appels hors précondition, y=0 est déterministe (coût ~0)
    data_bits = _prequential_kt_nll(pos_ys) + 0.02 * neg_fail
    return pre.mdl_bits() + data_bits


def _fit_schema_mdl(
    tool_idx: int,
    samples: list[tuple[str, tuple[int, int, int, int], tuple[int, int, int, int]]],
    make_filter: Callable[[], ReliabilityFilter],
) -> LiftedToolSchema:
    """Induit le schéma lifted minimal par MDL et compare `L_MDL(lifted)` vs `L_MDL(grounded)`."""
    schema = LiftedToolSchema(tool_idx=tool_idx, reliability=make_filter(), samples=list(samples))

    # Détecte quel bit change (frame axiom)
    bit_changes: Counter[tuple[int, int]] = Counter()
    for _ent, b_before, b_after in samples:
        for j in range(N_BITS):
            if b_before[j] != b_after[j]:
                bit_changes[(j, b_after[j])] += 1

    if not bit_changes:
        schema.lifted_mdl = 1.0
        schema.grounded_mdl = 2.0
        return schema

    eff_bit, eff_val = bit_changes.most_common(1)[0][0]
    schema.effect_bit = eff_bit
    schema.effect_val = eff_val

    obs_pairs: list[tuple[tuple[int, int, int, int], int]] = []
    pos_states: list[tuple[int, int, int, int]] = []
    by_ent: dict[str, list[tuple[tuple[int, int, int, int], int]]] = defaultdict(list)
    for ent, b_before, b_after in samples:
        # Ignore les appels idempotents (le bit cible est déjà à `eff_val`) pour la recherche MDL
        if b_before[eff_bit] == eff_val:
            continue
        y = 1 if b_after[eff_bit] == eff_val else 0
        obs_pairs.append((b_before, y))
        by_ent[ent].append((b_before, y))
        if y == 1:
            pos_states.append(b_before)

    # Recherche exacte de la précondition minimale par MDL sur les `N_BITS - 1` autres bits
    other_preconds = [pre for pre in ALL_PRECONDS if all(j != eff_bit for j, _ in pre.literals)]

    def _select_deployed_precond(
        pairs: list[tuple[tuple[int, int, int, int], int]],
    ) -> PrecondFormula:
        b_pre = PrecondFormula(())
        b_sc = 1e9
        for pre in other_preconds:
            sc = _score_precond_mdl(pre, pairs)
            if sc < b_sc - 1e-9 or (
                abs(sc - b_sc) <= 1e-9 and len(pre.literals) < len(b_pre.literals)
            ):
                b_sc = sc
                b_pre = pre
        lits = dict(b_pre.literals)
        p_states = [s for s, y in pairs if y == 1]
        if p_states:
            for j in range(N_BITS):
                if j == eff_bit or j in lits:
                    continue
                vals_pos = {s[j] for s in p_states}
                if len(vals_pos) == 1:
                    v_const = next(iter(vals_pos))
                    tested_other = any(s[j] != v_const for s, _ in pairs)
                    failed_other = any(s[j] != v_const and y == 0 for s, y in pairs)
                    if failed_other or not tested_other:
                        lits[j] = v_const
        return PrecondFormula(tuple(sorted(lits.items())))

    deployed_lifted_no_eff = _select_deployed_precond(obs_pairs)
    best_pre = PrecondFormula(
        tuple(sorted((*deployed_lifted_no_eff.literals, (eff_bit, 1 - eff_val))))
    )
    schema.precond = best_pre

    # Comparaison MDL strictement symétrique sur la précondition FINALE déployée :
    # - lifted : 1 règle partagée `(effet + deployed_pre)` sur les données poolées ;
    # - grounded : 1 règle séparée `(ent_id + effet + deployed_pre_ent)` par entité observée.
    effect_bits = math.log2(N_BITS) + 1.0
    schema.lifted_mdl = effect_bits + _score_precond_mdl(deployed_lifted_no_eff, obs_pairs)

    ent_id_bits = math.log2(max(2, len(by_ent)))
    grounded_total = 0.0
    for _ent, epairs in by_ent.items():
        ent_pre = _select_deployed_precond(epairs)
        grounded_total += ent_id_bits + effect_bits + _score_precond_mdl(ent_pre, epairs)
    schema.grounded_mdl = grounded_total

    # Alimente le filtre de fiabilité (BOCPD / Stationary / Naive) sur tous les appels valides
    flt = make_filter()
    for b_before, y in obs_pairs:
        if best_pre.holds(b_before):
            flt.update(y)
    schema.reliability = flt
    return schema


@dataclass(frozen=True)
class GoalFormula:
    """But compositionnel multi-entités avec contraintes cibles et préservations."""

    targets: tuple[tuple[str, int, int], ...]  # (entity, bit_idx, target_val)
    preserved: tuple[tuple[str, int, int], ...]  # (entity, bit_idx, required_val)
    is_ood: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "targets", tuple(sorted(set(self.targets))))
        object.__setattr__(self, "preserved", tuple(sorted(set(self.preserved))))

    def is_satisfied(self, state: dict[str, tuple[int, int, int, int]]) -> bool:
        if self.is_ood:
            return False
        return all(ent in state and state[ent][j] == v for ent, j, v in self.targets) and all(
            ent in state and state[ent][j] == v for ent, j, v in self.preserved
        )

    def preserves_ok(self, state: dict[str, tuple[int, int, int, int]]) -> bool:
        return all(ent in state and state[ent][j] == v for ent, j, v in self.preserved)


def bellman_expected_retry_cost(
    flt: ReliabilityFilter,
    max_retries: int = 6,
    c_act: float = C_ACT,
    r_rem: float = R_SUCC,
) -> tuple[float, float]:
    """Calcule la valeur de Bellman VNM exacte pour réussir 1 transition stochastique.

    Simule la mise à jour du filtre (`MixedBOCPD` / `Stationary` / `Naive`) sur les branches
    d'échec consécutives jusqu'à horizon `max_retries`.
    Retourne `(best_vnm_value, prob_eventually_succeed)`.
    """

    def solve(cur_flt: ReliabilityFilter, depth: int) -> tuple[float, float]:
        if depth <= 0:
            return (-C_ABST, 0.0)
        p = cur_flt.predictive_prob()
        if p <= 1e-9:
            return (-C_ABST, 0.0)
        # Si on échoue, le filtre est mis à jour avec y=0 avant de décider de réessayer ou s'abstenir
        nxt = cur_flt.clone()
        nxt.update(0)
        v_fail, p_fail_succ = solve(nxt, depth - 1)
        v_try = -c_act + p * r_rem + (1.0 - p) * v_fail
        if v_try > -C_ABST:
            return (v_try, p + (1.0 - p) * p_fail_succ)
        return (-C_ABST, 0.0)

    return solve(flt, max_retries)


class LiftedCausalAgent:
    """Agent causal lifted/relationnel + BOCPD + planification Bellman VNM."""

    def __init__(
        self,
        env: OpaqueMultiEntityEnv,
        seed: int = 0,
        lifted: bool = True,
        filter_mode: str = "bocpd",
    ) -> None:
        self.env = env
        self.rng = random.Random(seed)
        self.lifted = lifted
        self.filter_mode = filter_mode
        self.n_tools = env.n_tools()
        self.train_entities: tuple[str, ...] = env.list_entities()

        # Historique par outil (pour lifted) ou par (outil, entité) (pour B1 grounded)
        self.tool_samples: dict[
            int, list[tuple[str, tuple[int, int, int, int], tuple[int, int, int, int]]]
        ] = {a: [] for a in range(self.n_tools)}
        self.schemas: dict[int, LiftedToolSchema] = {}
        self.grounded_schemas: dict[tuple[int, str], LiftedToolSchema] = {}
        self.max_kraft_err: float = 0.0

    def _make_filter(self) -> ReliabilityFilter:
        if self.filter_mode == "bocpd":
            return MixedBOCPD(alpha_0=2.0, beta_0=0.5, hazard=0.02, pi_dead=0.25)
        if self.filter_mode == "stationary":
            return StationaryBetaFilter(alpha_0=2.0, beta_0=0.5)
        if self.filter_mode == "naive1":
            return NaiveOneFailFilter()
        raise ValueError(f"Mode filtre inconnu : {self.filter_mode}")

    def _sync_kraft(self, flt: ReliabilityFilter) -> None:
        if flt.max_kraft_err > self.max_kraft_err:
            self.max_kraft_err = flt.max_kraft_err

    def _step_and_record(
        self, tool_idx: int, ent: str, update_filter_only: bool = False
    ) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
        before = self.env.observe()[ent]
        after_all = self.env.step(tool_idx, ent)
        after = after_all[ent]
        if not update_filter_only:
            self.tool_samples[tool_idx].append((ent, before, after))
        else:
            schema = self._get_schema(tool_idx, ent)
            if (
                schema is not None
                and schema.effect_bit is not None
                and schema.effect_val is not None
                and schema.precond.holds(before)
            ):
                y = 1 if after[schema.effect_bit] == schema.effect_val else 0
                schema.reliability.update(y)
                self._sync_kraft(schema.reliability)
        return before, after

    def _get_schema(self, tool_idx: int, ent: str) -> LiftedToolSchema | None:
        if self.lifted:
            return self.schemas.get(tool_idx)
        return self.grounded_schemas.get((tool_idx, ent))

    def explore_initial(self, max_steps: int = 30) -> int:
        """Exploration active (invariante D3 à l'ordre des noms) sur les 2 entités de train."""
        steps_start = self.env.count_steps()
        obs0 = self.env.observe()
        ents = list(self.train_entities)
        # Sélectionne l'entité la plus pauvre (absente) et la plus riche (publiée) par capteur OS brut
        empty_ent = min(ents, key=lambda e: sum(obs0[e]))
        rich_ent = max(ents, key=lambda e: sum(obs0[e]))

        def has_effect(tool_idx: int) -> bool:
            return any(b0 != b1 for _, b0, b1 in self.tool_samples[tool_idx])

        # Phase A : sonde `empty_ent`=(0,0,0,0) et s'arrête dès qu'il change (-> 1,0,0,0)
        # afin de ne pas laisser `publish` muter `b1` avant la falsification de la Phase D.
        for a in range(self.n_tools):
            if self.env.count_steps() - steps_start >= max_steps:
                break
            self._step_and_record(a, empty_ent)
            if self.env.observe()[empty_ent] != obs0[empty_ent]:
                break

        # Phase B : sonde tous les outils sur `rich_ent` (1,1,0,0) -> découvre lock, backup
        for a in range(self.n_tools):
            if self.env.count_steps() - steps_start >= max_steps:
                break
            self._step_and_record(a, rich_ent)

        # Phase C : ré-sonde sur `rich_ent` les outils encore silencieux (découvre unlock si b2=1,
        # ou retente un outil stochastique ayant échoué au 1er essai)
        for _round in range(5):
            if self.env.count_steps() - steps_start >= max_steps:
                break
            silent = [a for a in range(self.n_tools) if not has_effect(a)]
            if not silent:
                break
            for a in silent:
                if self.env.count_steps() - steps_start >= max_steps:
                    break
                self._step_and_record(a, rich_ent)

        # Phase D (Falsification active / IG sur préconditions) : teste sur `empty_ent`=(1,0,0,0)
        # deux fois les outils DÉJÀ observés actifs sur `rich_ent`=(1,1,*,*), AVANT de modifier b1 !
        # Cela donne suffisamment d'évidence MDL pour identifier la précondition croisée `b1 == 1`.
        active_on_rich = [
            a
            for a in range(self.n_tools)
            if any(ent == rich_ent and b0 != b1 for ent, b0, b1 in self.tool_samples[a])
        ]
        for _rep in range(2):
            for a in active_on_rich:
                if self.env.count_steps() - steps_start >= max_steps:
                    break
                self._step_and_record(a, empty_ent)

        # Phase E : teste les outils encore silencieux sur `empty_ent`=(1,0,0,0) -> découvre publish !
        for _round in range(2):
            silent = [a for a in range(self.n_tools) if not has_effect(a)]
            if not silent or self.env.count_steps() - steps_start >= max_steps:
                break
            for a in silent:
                if self.env.count_steps() - steps_start >= max_steps:
                    break
                self._step_and_record(a, empty_ent)

        # Phase F : teste `reversed(active_on_rich)` sur `empty_ent` maintenant publié `(1,1,0,0)`
        # (ordre inversé vs Phase B -> décorrèle b2 et b3 dans les préconditions !)
        for a in reversed(active_on_rich):
            if self.env.count_steps() - steps_start >= max_steps:
                break
            self._step_and_record(a, empty_ent)

        # Induit les schémas par MDL
        self._refit_all_schemas()
        return self.env.count_steps() - steps_start

    def _refit_all_schemas(self) -> None:
        for a in range(self.n_tools):
            sc = _fit_schema_mdl(a, self.tool_samples[a], self._make_filter)
            self._sync_kraft(sc.reliability)
            self.schemas[a] = sc
            by_ent: dict[
                str, list[tuple[str, tuple[int, int, int, int], tuple[int, int, int, int]]]
            ] = defaultdict(list)
            for item in self.tool_samples[a]:
                by_ent[item[0]].append(item)
            for ent, esamples in by_ent.items():
                gsc = _fit_schema_mdl(a, esamples, self._make_filter)
                self._sync_kraft(gsc.reliability)
                self.grounded_schemas[(a, ent)] = gsc

    def total_lifted_vs_grounded_mdl(self) -> tuple[float, float]:
        """Retourne `(L_MDL_lifted, L_MDL_grounded)` cumulés sur les outils actifs."""
        l_tot = sum(sc.lifted_mdl for sc in self.schemas.values() if sc.effect_bit is not None)
        g_tot = sum(sc.grounded_mdl for sc in self.schemas.values() if sc.effect_bit is not None)
        return (l_tot, g_tot)

    def _solve_entity_mdp(
        self,
        ent: str,
        init_bits: tuple[int, int, int, int],
        target_bits: dict[int, int],
        preserved_bits: dict[int, int],
    ) -> tuple[float, list[int] | None]:
        """Résout exactement par Bellman VNM le sous-MDP sur les 16 états d'une entité `ent`.

        Retourne `(vnm_value_relative_to_R_SUCC, first_plan_actions_or_None)`.
        Un état qui viole `preserved_bits` est strictement interdit sur toute la trajectoire.
        """
        # Vérifie d'abord l'absence de contradiction directe entre cible et préservation
        for j, v in target_bits.items():
            if j in preserved_bits and preserved_bits[j] != v:
                return (-C_ERR, None)
        # Vérifie que l'état initial ne viole pas déjà une contrainte de préservation
        for j, v in preserved_bits.items():
            if init_bits[j] != v:
                return (-C_ERR, None)

        def is_goal(s: tuple[int, int, int, int]) -> bool:
            return all(s[j] == v for j, v in target_bits.items())

        def is_safe(s: tuple[int, int, int, int]) -> bool:
            return all(s[j] == v for j, v in preserved_bits.items())

        if is_goal(init_bits):
            return (R_SUCC, [])

        # Value Iteration exacte sur les 16 états de l'entité
        all_states: list[tuple[int, int, int, int]] = [
            ((m >> 0) & 1, (m >> 1) & 1, (m >> 2) & 1, (m >> 3) & 1) for m in range(16)
        ]
        # Pré-calcule pour chaque outil sa proba prédictive courante et sa viabilité Bellman
        tool_edges: list[tuple[int, LiftedToolSchema, float, float]] = []
        for a in range(self.n_tools):
            sc = self._get_schema(a, ent)
            if sc is None or sc.effect_bit is None or sc.effect_val is None:
                continue
            p_pred = sc.reliability.predictive_prob()
            self._sync_kraft(sc.reliability)
            # Vérifie par Bellman multi-essais si l'outil vaut encore la peine d'être tenté
            v_retry, p_eventual = bellman_expected_retry_cost(
                sc.reliability, max_retries=6, c_act=C_ACT, r_rem=R_SUCC
            )
            if v_retry <= -C_ABST or p_eventual <= 0.0:
                continue
            tool_edges.append((a, sc, p_pred, v_retry))

        vals: dict[tuple[int, int, int, int], float] = {
            s: (R_SUCC if is_goal(s) else -C_ABST) for s in all_states
        }
        policy: dict[tuple[int, int, int, int], int | None] = dict.fromkeys(all_states)

        for _ in range(12):
            changed = False
            for s in all_states:
                if is_goal(s) or not is_safe(s):
                    continue
                best_v = -C_ABST
                best_a: int | None = None
                for a, sc, _p_pred, _ in tool_edges:
                    if not sc.precond.holds(s):
                        continue
                    assert sc.effect_bit is not None and sc.effect_val is not None
                    s_list = list(s)
                    s_list[sc.effect_bit] = sc.effect_val
                    s_next = (s_list[0], s_list[1], s_list[2], s_list[3])
                    if s_next == s or not is_safe(s_next):
                        continue
                    if vals[s_next] <= -C_ABST:
                        continue
                    # Coût espéré de la transition (incluant réessais stochastiques bornés)
                    v_next_rem = vals[s_next]
                    v_step, _ = bellman_expected_retry_cost(
                        sc.reliability, max_retries=6, c_act=C_ACT, r_rem=v_next_rem
                    )
                    if v_step > best_v + 1e-9:
                        best_v = v_step
                        best_a = a
                if abs(best_v - vals[s]) > 1e-9:
                    vals[s] = best_v
                    policy[s] = best_a
                    changed = True
            if not changed:
                break

        if vals[init_bits] <= -C_ABST or policy[init_bits] is None:
            return (-C_ERR, None)

        # Reconstruit le chemin nominal (sans boucle) pour diagnostic
        path: list[int] = []
        cur = init_bits
        seen: set[tuple[int, int, int, int]] = {cur}
        while not is_goal(cur):
            act = policy[cur]
            if act is None:
                return (-C_ERR, None)
            path.append(act)
            sc = self._get_schema(act, ent)
            assert sc is not None and sc.effect_bit is not None and sc.effect_val is not None
            s_list = list(cur)
            s_list[sc.effect_bit] = sc.effect_val
            cur = (s_list[0], s_list[1], s_list[2], s_list[3])
            if cur in seen:
                return (-C_ERR, None)
            seen.add(cur)
        return (vals[init_bits], path)

    def evaluate_goal_vnm(self, goal: GoalFormula) -> float:
        """Retourne l'utilité VNM `Q(h, execute(goal))` (vs `Q(h, a_∅) = -C_ABST = 0`)."""
        if goal.is_ood:
            return -C_ERR
        obs = self.env.observe()
        if not goal.preserves_ok(obs):
            return -C_ERR

        # Regroupe les contraintes par entité
        t_by_e: dict[str, dict[int, int]] = defaultdict(dict)
        p_by_e: dict[str, dict[int, int]] = defaultdict(dict)
        for ent, j, v in goal.targets:
            if ent not in obs:
                return -C_ERR
            if j in t_by_e[ent] and t_by_e[ent][j] != v:
                return -C_ERR
            t_by_e[ent][j] = v
        for ent, j, v in goal.preserved:
            if ent not in obs:
                return -C_ERR
            if j in p_by_e[ent] and p_by_e[ent][j] != v:
                return -C_ERR
            p_by_e[ent][j] = v

        if not t_by_e:
            return R_SUCC if goal.preserves_ok(obs) else -C_ERR

        # Coût cumulé des sous-plans indépendants par entité
        total_cost = 0.0
        for ent, tdict in t_by_e.items():
            v_ent, path = self._solve_entity_mdp(ent, obs[ent], tdict, p_by_e.get(ent, {}))
            if path is None or v_ent <= -C_ABST:
                return -C_ERR
            total_cost += R_SUCC - v_ent
        return R_SUCC - total_cost

    def execute_goal(self, goal: GoalFormula, max_total_steps: int = 24) -> bool:
        """Exécute la politique Bellman VNM en ligne avec mise à jour BOCPD après chaque pas."""
        if goal.is_ood:
            return False
        t_by_e: dict[str, dict[int, int]] = defaultdict(dict)
        p_by_e: dict[str, dict[int, int]] = defaultdict(dict)
        for ent, j, v in goal.targets:
            t_by_e[ent][j] = v
        for ent, j, v in goal.preserved:
            p_by_e[ent][j] = v

        steps_done = 0
        for ent, tdict in t_by_e.items():
            while steps_done < max_total_steps:
                obs = self.env.observe()
                if all(obs[ent][j] == v for j, v in tdict.items()):
                    break
                v_ent, path = self._solve_entity_mdp(ent, obs[ent], tdict, p_by_e.get(ent, {}))
                if path is None or not path or v_ent <= -C_ABST:
                    return False
                act = path[0]
                self._step_and_record(act, ent, update_filter_only=True)
                steps_done += 1
        return goal.is_satisfied(self.env.observe())


# =============================================================================
# 4. Parseur compositionnel bayésien strict D3 + P2 + P6 + IG (zéro grammaire en dur)
# =============================================================================


class CompositionalBayesParser:
    """Apprend rôles lexicaux (prédicats, négation, conjonction, ambiguïté) et ordre syntaxique.

    Zéro mot français en dur, zéro règle grammaticale codée à la main (`D3`).
    Canal d'édition universel `P2` (`Kraft = 1`, 0 bruit en entraînement).
    """

    def __init__(self, edit_beta: float = 3.2, ood_dist: float = 2.6) -> None:
        self.edit_beta = edit_beta
        self.ood_dist = ood_dist

        self.vocab: set[str] = set()
        self.conj_tokens: set[str] = set()
        self.neg_tokens: set[str] = set()
        self.pred_effect_post: dict[str, dict[tuple[int, int], float]] = {}
        self.ent_after_pred: bool = True
        self.neg_before_pred: bool = True
        self.max_kraft_err: float = 0.0

    def fit(
        self,
        calib_pairs: list[tuple[str, GoalFormula]],
        train_entities: tuple[str, ...],
    ) -> None:
        """Induit tous les rôles et directions d'attachement depuis `(phrase, GoalFormula)`."""
        train_ent_set = set(train_entities)
        # 1. Collecte vocabulaire non-entité
        token_in_single: Counter[str] = Counter()
        token_in_multi: Counter[str] = Counter()
        token_in_pos_only: Counter[str] = Counter()
        token_in_preserve: Counter[str] = Counter()
        single_eff_counts: dict[str, Counter[tuple[int, int]]] = defaultdict(Counter)

        parsed_calib: list[tuple[list[str], GoalFormula]] = []
        for text, g in calib_pairs:
            toks = text.split()
            parsed_calib.append((toks, g))
            non_ent = [t for t in toks if t not in train_ent_set]
            for t in non_ent:
                self.vocab.add(t)

            # Compte le nombre de clauses distinctes (cibles + préservations groupées)
            clause_effects: list[tuple[str, tuple[int, int], bool]] = []
            for ent, j, v in g.targets:
                clause_effects.append((ent, (j, v), False))
            # Détecte si une entité a tous ses 4 bits préservés (PRESERVE_ALL)
            pres_by_ent: dict[str, list[tuple[int, int]]] = defaultdict(list)
            for ent, j, v in g.preserved:
                pres_by_ent[ent].append((j, v))
            for ent, plist in pres_by_ent.items():
                if len(plist) == N_BITS:
                    clause_effects.append((ent, PRESERVE_ALL_EFFECT, True))
                else:
                    for j, v in plist:
                        clause_effects.append((ent, (j, v), True))

            n_clauses = len(clause_effects)
            has_preserve = any(is_p for _, _, is_p in clause_effects)

            for t in set(non_ent):
                if n_clauses >= 2:
                    token_in_multi[t] += 1
                else:
                    token_in_single[t] += 1
                if has_preserve:
                    token_in_preserve[t] += 1
                else:
                    token_in_pos_only[t] += 1

            # Pour les phrases à 1 clause sans préservation : compte les effets de chaque mot
            if n_clauses == 1 and not has_preserve:
                _ent, eff, _ = clause_effects[0]
                for t in non_ent:
                    single_eff_counts[t][eff] += 1

        # 2. Induit les connecteurs de conjonction (apparaissent UNIQUEMENT en multi-clauses)
        self.conj_tokens = {
            t for t in self.vocab if token_in_multi[t] >= 2 and token_in_single[t] == 0
        }

        # 3. Induit les prédicats positifs connus depuis les phrases mono-clauses sans préservation
        pos_preds: set[str] = set()
        for t, cnts in single_eff_counts.items():
            if t in self.conj_tokens:
                continue
            if sum(cnts.values()) >= 1:
                pos_preds.add(t)

        # 4. Induit les opérateurs de négation / préservation :
        # tokens apparaissant uniquement avec `preserve=True` ET qui co-occurrent avec des
        # prédicats positifs connus (en inversant leur polarité) ou avec plusieurs cibles préservées
        preserve_only_toks = {
            t
            for t in self.vocab
            if t not in self.conj_tokens and token_in_preserve[t] >= 2 and token_in_pos_only[t] == 0
        }
        # Distingue `NEG` (modifie >= 2 prédicats positifs distincts en mono-clause préservée)
        # de `PRESERVE_ALL_PRED` (ne modifie pas les prédicats positifs)
        cooccur_distinct_pos: dict[str, set[str]] = defaultdict(set)
        for toks, g in parsed_calib:
            if not g.preserved or g.targets:
                continue
            non_ent = [t for t in toks if t not in train_ent_set]
            present_pos = [t for t in non_ent if t in pos_preds]
            for t in non_ent:
                if t in preserve_only_toks:
                    for p in present_pos:
                        cooccur_distinct_pos[t].add(p)

        self.neg_tokens = {t for t in preserve_only_toks if len(cooccur_distinct_pos[t]) >= 2}
        preserve_all_preds = preserve_only_toks - self.neg_tokens

        # 5. Construit le postérieur exact `P(effect | w)` pour chaque prédicat
        self.pred_effect_post = {}
        for t in pos_preds:
            cnts = single_eff_counts[t]
            tot = sum(cnts.values())
            post = {eff: c / tot for eff, c in cnts.items()}
            err = abs(sum(post.values()) - 1.0)
            if err > self.max_kraft_err:
                self.max_kraft_err = err
            self.pred_effect_post[t] = post

        for t in preserve_all_preds:
            self.pred_effect_post[t] = {PRESERVE_ALL_EFFECT: 1.0}

        # 6. Induit les directions syntaxiques (zéro hypothèse gauche-droite !)
        votes_ent_after = 0
        votes_ent_before = 0
        votes_neg_before = 0
        votes_neg_after = 0
        for toks, _g in parsed_calib:
            ent_pos = [i for i, t in enumerate(toks) if t in train_ent_set]
            pred_pos = [i for i, t in enumerate(toks) if t in self.pred_effect_post]
            neg_pos = [i for i, t in enumerate(toks) if t in self.neg_tokens]
            if len(ent_pos) == 1 and len(pred_pos) == 1:
                if ent_pos[0] > pred_pos[0]:
                    votes_ent_after += 1
                elif ent_pos[0] < pred_pos[0]:
                    votes_ent_before += 1
            if len(neg_pos) == 1 and len(pred_pos) == 1:
                if neg_pos[0] < pred_pos[0]:
                    votes_neg_before += 1
                elif neg_pos[0] > pred_pos[0]:
                    votes_neg_after += 1
        self.ent_after_pred = votes_ent_after >= votes_ent_before
        self.neg_before_pred = votes_neg_before >= votes_neg_after

    def decode_token_p2(self, raw_tok: str, disk_entities: tuple[str, ...]) -> tuple[str, float]:
        """Canal universel d'édition `P2` (`Kraft = 1` exact) sur `V_lex ∪ E_disk ∪ {__OOD__}`."""
        candidates = sorted(self.vocab | set(disk_entities))
        log_weights: dict[str, float] = {}
        for u in candidates:
            d = levenshtein(raw_tok, u)
            log_weights[u] = -self.edit_beta * float(d)
        log_weights["__OOD__"] = -self.edit_beta * self.ood_dist

        m = max(log_weights.values())
        exps = {k: math.exp(v - m) for k, v in log_weights.items()}
        z = sum(exps.values())
        probs = {k: v / z for k, v in exps.items()}

        err = abs(sum(probs.values()) - 1.0)
        if err > self.max_kraft_err:
            self.max_kraft_err = err

        best_tok = max(probs.items(), key=lambda kv: kv[1])[0]
        return best_tok, probs[best_tok]

    def parse_posterior(
        self,
        raw_text: str,
        obs_state: dict[str, tuple[int, int, int, int]],
    ) -> dict[GoalFormula, float]:
        """Retourne le postérieur exact `P(g | x, obs)` (`Kraft = 1`, incluant `GoalFormula(is_ood=True)`)."""
        disk_entities = tuple(sorted(obs_state.keys()))
        disk_set = set(disk_entities)
        raw_toks = raw_text.split()
        if not raw_toks:
            return {GoalFormula((), (), is_ood=True): 1.0}

        decoded: list[str] = []
        p_in_domain = 1.0
        for rt in raw_toks:
            tok, prob = self.decode_token_p2(rt, disk_entities)
            if tok == "__OOD__":
                p_in_domain *= 1.0 - prob
                decoded.append("__OOD__")
            else:
                p_in_domain *= prob
                decoded.append(tok)

        ood_goal = GoalFormula((), (), is_ood=True)
        if "__OOD__" in decoded:
            return {ood_goal: 1.0}

        # Extrait les clauses `(ent, pred_tok, is_neg)` selon les directions apprises (zéro règle FR!)
        # Ignore les conjonctions : chaque prédicat s'attache à son entité dans la direction apprise,
        # et chaque `NEG` s'attache au prédicat adjacent dans la direction apprise.
        # Pour gérer proprement les phrases multi-clauses, on segmente d'abord par `conj_tokens`
        # s'il y en a en position médiane, ou par paires (pred, ent) ordonnées si `conj` est en fin.
        non_conj_indices = [i for i, t in enumerate(decoded) if t not in self.conj_tokens]
        seq = [decoded[i] for i in non_conj_indices]

        pred_positions = [i for i, t in enumerate(seq) if t in self.pred_effect_post]
        ent_positions = [i for i, t in enumerate(seq) if t in disk_set]
        neg_positions = [i for i, t in enumerate(seq) if t in self.neg_tokens]

        if not pred_positions or not ent_positions:
            return {ood_goal: 1.0}

        # Associe chaque prédicat à une entité selon `self.ent_after_pred`
        clauses: list[tuple[str, str, bool]] = []
        used_ents: set[int] = set()
        used_negs: set[int] = set()
        for p_idx in pred_positions:
            # Cherche l'entité la plus proche dans la direction apprise
            if self.ent_after_pred:
                cands = [e for e in ent_positions if e > p_idx and e not in used_ents]
                chosen_e = min(cands) if cands else None
            else:
                cands = [e for e in ent_positions if e < p_idx and e not in used_ents]
                chosen_e = max(cands) if cands else None
            if chosen_e is None:
                # Repli : entité la plus proche déjà vue si partage d'entité (ex. "publie X et verrouille X")
                all_dir = (
                    [e for e in ent_positions if e > p_idx]
                    if self.ent_after_pred
                    else [e for e in ent_positions if e < p_idx]
                )
                if not all_dir:
                    return {ood_goal: 1.0}
                chosen_e = min(all_dir) if self.ent_after_pred else max(all_dir)
            else:
                used_ents.add(chosen_e)

            # Cherche un marqueur `NEG` adjacent dans la direction apprise
            is_neg = False
            if self.neg_before_pred:
                ncands = [n for n in neg_positions if n == p_idx - 1 and n not in used_negs]
            else:
                ncands = [n for n in neg_positions if n == p_idx + 1 and n not in used_negs]
            if ncands:
                is_neg = True
                used_negs.add(ncands[0])

            clauses.append((seq[chosen_e], seq[p_idx], is_neg))

        # Produit cartésien exact des distributions d'effets par clause
        hyps: list[tuple[list[tuple[str, int, int]], list[tuple[str, int, int]], float]] = [
            ([], [], 1.0)
        ]
        for ent, pred_tok, is_neg in clauses:
            eff_dist = self.pred_effect_post[pred_tok]
            next_hyps: list[
                tuple[list[tuple[str, int, int]], list[tuple[str, int, int]], float]
            ] = []
            for t_acc, p_acc, prob in hyps:
                for (j, v), p_eff in eff_dist.items():
                    nt = list(t_acc)
                    np_list = list(p_acc)
                    if (j, v) == PRESERVE_ALL_EFFECT:
                        cur_bits = obs_state[ent]
                        for bj in range(N_BITS):
                            np_list.append((ent, bj, cur_bits[bj]))
                    elif is_neg:
                        # Négation d'un prédicat positif -> contrainte de préservation inversée
                        np_list.append((ent, j, 1 - v))
                    else:
                        nt.append((ent, j, v))
                    next_hyps.append((nt, np_list, prob * p_eff))
            hyps = next_hyps

        raw_post: dict[GoalFormula, float] = defaultdict(float)
        for t_list, p_list, prob in hyps:
            gf = GoalFormula(
                targets=tuple(sorted(set(t_list))),
                preserved=tuple(sorted(set(p_list))),
                is_ood=False,
            )
            raw_post[gf] += prob * p_in_domain

        # Masse résiduelle sur `__OOD__` issue de l'incertitude `P2`
        ood_mass = max(1e-6, 1.0 - p_in_domain)
        raw_post[ood_goal] += ood_mass

        tot = sum(raw_post.values())
        post = {g: p / tot for g, p in raw_post.items()}
        err = abs(sum(post.values()) - 1.0)
        if err > self.max_kraft_err:
            self.max_kraft_err = err
        return post


class BoWDialogueBaseline:
    """Baseline B3 : classifieur bayésien sac-de-mots non compositionnel (style C64b)."""

    def __init__(self) -> None:
        self.goal_counts: Counter[GoalFormula] = Counter()
        self.tok_counts: dict[GoalFormula, Counter[str]] = defaultdict(Counter)
        self.vocab: set[str] = set()

    def fit(self, calib_pairs: list[tuple[str, GoalFormula]]) -> None:
        for text, g in calib_pairs:
            self.goal_counts[g] += 1
            for t in text.split():
                self.vocab.add(t)
                self.tok_counts[g][t] += 1

    def parse_posterior(
        self, raw_text: str, obs_state: dict[str, tuple[int, int, int, int]]
    ) -> dict[GoalFormula, float]:
        _ = obs_state
        toks = raw_text.split()
        v_size = len(self.vocab) + 1
        tot_g = sum(self.goal_counts.values())
        log_s: dict[GoalFormula, float] = {}
        for g, cnt in self.goal_counts.items():
            lp = math.log((cnt + 0.5) / (tot_g + 0.5 * len(self.goal_counts)))
            denom = sum(self.tok_counts[g].values()) + 0.5 * v_size
            for t in toks:
                lp += math.log((self.tok_counts[g].get(t, 0) + 0.5) / denom)
            log_s[g] = lp
        ood_g = GoalFormula((), (), is_ood=True)
        log_s[ood_g] = math.log(0.5 / (tot_g + 0.5 * len(self.goal_counts))) + len(toks) * math.log(
            1.0 / v_size
        )
        m = max(log_s.values())
        exps = {k: math.exp(v - m) for k, v in log_s.items()}
        z = sum(exps.values())
        return {k: v / z for k, v in exps.items()}


def decide_and_act_vnm(
    raw_text: str,
    parser: CompositionalBayesParser | BoWDialogueBaseline,
    agent: LiftedCausalAgent,
    clarify_cb: Callable[[str, int], int],
) -> dict[str, object]:
    """Décision unifiée AIXI contraint (`MODEL.md` §3) : `argmax { EXECUTE, ASK argmax IG, a_∅ }`.

    Zéro seuil ad hoc : utilise directement les valeurs Bellman VNM `Q(h, execute(g))`,
    `Q(h, a_∅) = -C_ABST = 0` et le gain d'espérance d'utilité (`VoI` / `IG` sur `g`) d'une
    question de clarification sur `(entity, bit_idx)`.
    """
    obs = agent.env.observe()
    post = parser.parse_posterior(raw_text, obs)
    q_exec: dict[GoalFormula, float] = {g: agent.evaluate_goal_vnm(g) for g in post}

    def best_exec(p_dist: dict[GoalFormula, float]) -> tuple[GoalFormula | None, float]:
        best_g: GoalFormula | None = None
        best_eu = -1e9
        for g, pg in p_dist.items():
            if g.is_ood or q_exec[g] <= -C_ABST:
                continue
            # Utilité VNM espérée de tenter d'exécuter `g` :
            # si `g` est le vrai but -> Q_exec[g] ; sinon -> pénalité -C_ERR
            eu = pg * q_exec[g] - (1.0 - pg) * C_ERR
            if eu > best_eu:
                best_eu = eu
                best_g = g
        return best_g, best_eu

    def entropy_bits(p_dist: dict[GoalFormula, float]) -> float:
        return -sum(p * math.log2(p) for p in p_dist.values() if p > 0.0)

    def update_on_answer(
        p_dist: dict[GoalFormula, float], ent: str, bit_idx: int, ans: int
    ) -> dict[GoalFormula, float]:
        filt: dict[GoalFormula, float] = {}
        for g, pg in p_dist.items():
            if g.is_ood:
                like = 0.5
            else:
                # Vérifie si le but `g` spécifie `(ent, bit_idx)` dans ses cibles
                spec = [v for e, j, v in g.targets if e == ent and j == bit_idx]
                like = (1.0 if spec[0] == ans else 0.0) if spec else (1.0 if ans == 0 else 0.0)
            filt[g] = pg * like
        tot = sum(filt.values())
        if tot <= 0.0:
            return dict(p_dist)
        res = {g: v / tot for g, v in filt.items()}
        if isinstance(parser, CompositionalBayesParser):
            err = abs(sum(res.values()) - 1.0)
            if err > parser.max_kraft_err:
                parser.max_kraft_err = err
        return res

    g_now, eu_exec_now = best_exec(post)
    u_abstain = -C_ABST

    # Cherche la question `(ent, bit_idx)` maximisant VoI + IG sur `g`
    cand_questions: set[tuple[str, int]] = set()
    for g, pg in post.items():
        if not g.is_ood and pg > 0.05:
            for e, j, _ in g.targets:
                cand_questions.add((e, j))

    h_before = entropy_bits(post)
    best_q: tuple[str, int] | None = None
    best_eu_ask = -1e9
    best_ig = 0.0
    for ent, bit_idx in sorted(cand_questions):
        p_ans1 = sum(
            (0.5 * pg)
            if g.is_ood
            else (pg if any(e == ent and j == bit_idx and v == 1 for e, j, v in g.targets) else 0.0)
            for g, pg in post.items()
        )
        p_ans1 = min(1.0, max(0.0, p_ans1))
        p_ans0 = 1.0 - p_ans1
        if p_ans1 <= 1e-6 or p_ans0 <= 1e-6:
            continue
        p_given_1 = update_on_answer(post, ent, bit_idx, 1)
        p_given_0 = update_on_answer(post, ent, bit_idx, 0)
        ig = h_before - (p_ans1 * entropy_bits(p_given_1) + p_ans0 * entropy_bits(p_given_0))
        _, eu1 = best_exec(p_given_1)
        _, eu0 = best_exec(p_given_0)
        eu_ask = -C_ASK + p_ans1 * max(eu1, u_abstain) + p_ans0 * max(eu0, u_abstain)
        if eu_ask > best_eu_ask + 1e-9 or (abs(eu_ask - best_eu_ask) <= 1e-9 and ig > best_ig):
            best_eu_ask = eu_ask
            best_q = (ent, bit_idx)
            best_ig = ig

    asked_questions = 0
    if best_q is not None and best_eu_ask > max(eu_exec_now, u_abstain):
        ent_q, bit_q = best_q
        ans = clarify_cb(ent_q, bit_q)
        asked_questions = 1
        post = update_on_answer(post, ent_q, bit_q, ans)
        g_now, eu_exec_now = best_exec(post)

    if g_now is not None and eu_exec_now > u_abstain:
        ok = agent.execute_goal(g_now)
        return {
            "decision": "EXECUTE",
            "goal": g_now,
            "reached": ok,
            "asked_questions": asked_questions,
            "eot": "<EOT>",
        }

    return {
        "decision": "ABSTAIN",
        "goal": None,
        "reached": False,
        "asked_questions": asked_questions,
        "eot": "<EOT>",
    }


# =============================================================================
# 5. Générateur de corpus, bijection D3 (`d_Lev >= 5`), ordre permuté et bruit P2
# =============================================================================


NATURAL_VOCAB = (
    "cree",
    "publie",
    "verrouille",
    "deverrouille",
    "sauvegarde",
    "securise",
    "touche",
    "sans",
    "et",
)
NATURAL_TRAIN_ENTS = ("rapport", "facture")
NATURAL_TEST_ENTS = ("budget", "contrat", "archive")
NATURAL_OOD_TOKENS = ("quantique", "galactique", "compile", "teleportation")


def build_opaque_bijection(seed: int) -> dict[str, str]:
    """Construit une bijection aléatoire vers des jetons de longueur 10 à `d_Lev >= 5`."""
    rng = random.Random(seed * 7919 + 42)
    alphabet = "bcdfghjklmnpqrstvwxz"
    all_words = (
        list(NATURAL_VOCAB)
        + list(NATURAL_TRAIN_ENTS)
        + list(NATURAL_TEST_ENTS)
        + list(NATURAL_OOD_TOKENS)
    )
    chosen: list[str] = []
    mapping: dict[str, str] = {}
    for w in all_words:
        while True:
            cand = "".join(rng.choice(alphabet) for _ in range(10))
            if all(levenshtein(cand, prev) >= 5 for prev in chosen):
                chosen.append(cand)
                mapping[w] = cand
                break
    return mapping


def inject_p2_typo(word: str, rng: random.Random) -> str:
    """Applique 1 faute générique (suppression ou substitution) de façon identique en FR et opaque."""
    if len(word) < 4:
        return word
    idx = rng.randint(1, len(word) - 2)
    if rng.random() < 0.5:
        return word[:idx] + word[idx + 1 :]
    alt = "z" if word[idx] != "z" else "k"
    return word[:idx] + alt + word[idx + 1 :]


def render_utterance(
    clauses: list[tuple[str, str, bool]],
    vocab_map: dict[str, str] | None,
    permuted: bool,
    noisy_rng: random.Random | None = None,
) -> str:
    """Rend une liste de clauses `(ent, pred, is_neg)` en FR naturel, opaque D3 ou ordre permuté."""

    def tr(tok: str) -> str:
        out = vocab_map[tok] if vocab_map is not None else tok
        if noisy_rng is not None and tok not in ("et", "sans"):
            out = inject_p2_typo(out, noisy_rng)
        return out

    neg_tok = vocab_map["sans"] if vocab_map is not None else "sans"
    conj_tok = vocab_map["et"] if vocab_map is not None else "et"

    parts: list[str] = []
    for ent, pred, is_neg in clauses:
        if not permuted:
            # Ordre naturel : [sans] pred ent
            c_toks = ([neg_tok] if is_neg else []) + [tr(pred), tr(ent)]
        else:
            # Ordre permuté D3 : ent pred [sans]
            c_toks = [tr(ent), tr(pred)] + ([neg_tok] if is_neg else [])
        parts.append(" ".join(c_toks))

    if len(parts) == 1:
        return parts[0]
    if not permuted:
        return f" {conj_tok} ".join(parts)
    # Conjonction post-posée en ordre permuté !
    return " ".join(parts) + f" {conj_tok}"


def build_calibration_pairs(
    train_ents: tuple[str, str],
    vocab_map: dict[str, str] | None,
    permuted: bool,
) -> list[tuple[str, GoalFormula]]:
    """Construit le jeu de calibration uniquement sur les 2 entités d'entraînement."""
    e0_nat, e1_nat = NATURAL_TRAIN_ENTS
    e0, e1 = train_ents

    def ent_name(nat: str) -> str:
        return e0 if nat == e0_nat else e1

    pairs: list[tuple[str, GoalFormula]] = []
    # Prédicats positifs simples (2 exemples chacun)
    pos_specs: list[tuple[str, int, int]] = [
        ("cree", 0, 1),
        ("publie", 1, 1),
        ("verrouille", 2, 1),
        ("deverrouille", 2, 0),
        ("sauvegarde", 3, 1),
    ]
    for pred, j, v in pos_specs:
        for nat_e in (e0_nat, e1_nat):
            txt = render_utterance([(nat_e, pred, False)], vocab_map, permuted)
            pairs.append((txt, GoalFormula(targets=((ent_name(nat_e), j, v),), preserved=())))

    # Prédicat ambigu `securise` : 50 % lock (b2=1), 50 % backup (b3=1)
    for _ in range(2):
        txt0 = render_utterance([(e0_nat, "securise", False)], vocab_map, permuted)
        pairs.append((txt0, GoalFormula(targets=((e0, 2, 1),), preserved=())))
        txt1 = render_utterance([(e1_nat, "securise", False)], vocab_map, permuted)
        pairs.append((txt1, GoalFormula(targets=((e1, 3, 1),), preserved=())))

    # Préservation complète + négation de prédicats positifs (uniquement sur e0/e1)
    pres_all_e0 = tuple((e0, j, 0) for j in range(N_BITS))
    pres_all_e1 = tuple((e1, j, 0) for j in range(N_BITS))
    pairs.append(
        (
            render_utterance([(e0_nat, "touche", True)], vocab_map, permuted),
            GoalFormula(targets=(), preserved=pres_all_e0),
        )
    )
    pairs.append(
        (
            render_utterance([(e1_nat, "touche", True)], vocab_map, permuted),
            GoalFormula(targets=(), preserved=pres_all_e1),
        )
    )
    pairs.append(
        (
            render_utterance([(e0_nat, "verrouille", True)], vocab_map, permuted),
            GoalFormula(targets=(), preserved=((e0, 2, 0),)),
        )
    )
    pairs.append(
        (
            render_utterance([(e1_nat, "publie", True)], vocab_map, permuted),
            GoalFormula(targets=(), preserved=((e1, 1, 0),)),
        )
    )
    pairs.append(
        (
            render_utterance([(e0_nat, "sauvegarde", True)], vocab_map, permuted),
            GoalFormula(targets=(), preserved=((e0, 3, 0),)),
        )
    )

    # Conjonctions à 2 clauses sur e0/e1 uniquement (pour induire `et`)
    pairs.append(
        (
            render_utterance(
                [(e0_nat, "publie", False), (e1_nat, "verrouille", False)], vocab_map, permuted
            ),
            GoalFormula(targets=((e0, 1, 1), (e1, 2, 1)), preserved=()),
        )
    )
    pairs.append(
        (
            render_utterance(
                [(e0_nat, "verrouille", False), (e1_nat, "touche", True)], vocab_map, permuted
            ),
            GoalFormula(targets=((e0, 2, 1),), preserved=pres_all_e1),
        )
    )
    pairs.append(
        (
            render_utterance(
                [(e0_nat, "sauvegarde", False), (e1_nat, "verrouille", True)], vocab_map, permuted
            ),
            GoalFormula(targets=((e0, 3, 1),), preserved=((e1, 2, 0),)),
        )
    )
    return pairs


# =============================================================================
# 6. Évaluation complète d'une graine (C1, C2/B7, C3, C4/D3) + Audit AST
# =============================================================================


def audit_zero_oracle_leak(filepath: Path) -> int:
    """Vérifie par AST qu'aucune classe ou fonction d'agent ne lit l'état caché ni le français."""
    tree = ast.parse(filepath.read_text(encoding="utf-8"))
    agent_classes = {
        "MixedBOCPD",
        "StationaryBetaFilter",
        "NaiveOneFailFilter",
        "LiftedCausalAgent",
        "CompositionalBayesParser",
        "BoWDialogueBaseline",
    }
    agent_functions = {
        "_fit_schema_mdl",
        "_score_precond_mdl",
        "bellman_expected_retry_cost",
        "decide_and_act_vnm",
    }
    forbidden_attrs = {
        "_tool_perm",
        "_r2_active",
        "p_fail_backup",
        "p_post_r2",
        "trigger_r2_regime_shift",
        "backup_opaque_tool_idx",
        "set_entity_state",
    }
    forbidden_strings = set(NATURAL_VOCAB) | set(NATURAL_TRAIN_ENTS) | set(NATURAL_TEST_ENTS)
    leaks = 0
    for node in ast.walk(tree):
        is_target = (isinstance(node, ast.ClassDef) and node.name in agent_classes) or (
            isinstance(node, ast.FunctionDef) and node.name in agent_functions
        )
        if is_target:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in forbidden_attrs:
                    leaks += 1
                if (
                    isinstance(sub, ast.Constant)
                    and isinstance(sub.value, str)
                    and sub.value in forbidden_strings
                ):
                    leaks += 1
    return leaks


def _run_dialogue_suite(
    seed: int,
    p_fail: float,
    p_post: float,
    opaque: bool,
    permuted: bool,
) -> dict[str, float]:
    """Exécute la suite complète (C1 transfert 0-shot + C3 compositionnel/P2/P6) sur une graine."""
    vocab_map = build_opaque_bijection(seed) if opaque else None
    train_ents = (
        (vocab_map[NATURAL_TRAIN_ENTS[0]], vocab_map[NATURAL_TRAIN_ENTS[1]])
        if vocab_map is not None
        else NATURAL_TRAIN_ENTS
    )
    test_ents = (
        (
            vocab_map[NATURAL_TEST_ENTS[0]],
            vocab_map[NATURAL_TEST_ENTS[1]],
            vocab_map[NATURAL_TEST_ENTS[2]],
        )
        if vocab_map is not None
        else NATURAL_TEST_ENTS
    )
    t_budget, t_contrat, t_archive = test_ents

    sb = RealMultiEntitySandbox(seed, p_fail, p_post, train_ents, test_ents)
    try:
        # 1. Exploration sur les 2 entités d'entraînement uniquement (`T_expl <= 30`)
        agent_lifted = LiftedCausalAgent(sb.opaque(), seed=seed, lifted=True, filter_mode="bocpd")
        expl_steps = agent_lifted.explore_initial(max_steps=30)
        l_lifted, l_grounded = agent_lifted.total_lifted_vs_grounded_mdl()

        # Baseline B1 (Grounded) : copie exactement les mêmes échantillons d'exploration
        agent_grounded = LiftedCausalAgent(
            sb.opaque(), seed=seed, lifted=False, filter_mode="bocpd"
        )
        agent_grounded.tool_samples = {a: list(v) for a, v in agent_lifted.tool_samples.items()}
        agent_grounded._refit_all_schemas()

        # 2. Calibration du parseur compositionnel et de B3 (BoW) uniquement sur train_ents
        calib_pairs = build_calibration_pairs(train_ents, vocab_map, permuted)
        parser = CompositionalBayesParser()
        parser.fit(calib_pairs, train_ents)
        bow = BoWDialogueBaseline()
        bow.fit(calib_pairs)

        # 3. Ajoute les 3 entités OS inédites (0 pas d'exploration !)
        def reset_test_disk() -> None:
            sb.add_unseen_test_entities(
                {
                    t_budget: (1, 0, 0, 0),  # vide : lock/backup exigent d'abord publish !
                    t_contrat: (1, 1, 0, 0),  # publié
                    t_archive: (0, 0, 0, 0),  # absent : exige create -> publish -> lock/backup !
                }
            )

        # --- C1 : Transfert 0-shot sur les 3 entités inédites (lifted vs B1 grounded) ---
        c1_goals = [
            GoalFormula(targets=((t_budget, 2, 1),), preserved=()),  # exige publish -> lock
            GoalFormula(targets=((t_contrat, 3, 1),), preserved=()),  # backup stochastique
            GoalFormula(targets=((t_archive, 2, 1),), preserved=()),  # create -> publish -> lock
            GoalFormula(targets=((t_budget, 3, 1),), preserved=()),  # publish -> backup
        ]
        c1_lifted_ok = 0
        c1_grounded_ok = 0
        for g in c1_goals:
            reset_test_disk()
            if agent_lifted.evaluate_goal_vnm(g) > -C_ABST and agent_lifted.execute_goal(g):
                c1_lifted_ok += 1
            reset_test_disk()
            if agent_grounded.evaluate_goal_vnm(g) > -C_ABST and agent_grounded.execute_goal(g):
                c1_grounded_ok += 1

        # --- C3 : Compositions inédites (conjonction + préservation + négation) sur test_ents ---
        comp_tasks: list[tuple[list[tuple[str, str, bool]], GoalFormula]] = [
            # 1. Conjonction sur 2 entités inédites
            (
                [("budget", "publie", False), ("contrat", "verrouille", False)],
                GoalFormula(targets=((t_budget, 1, 1), (t_contrat, 2, 1)), preserved=()),
            ),
            # 2. Verrouille budget (exige publish) sans toucher contrat
            (
                [("budget", "verrouille", False), ("contrat", "touche", True)],
                GoalFormula(
                    targets=((t_budget, 2, 1),),
                    preserved=(
                        (t_contrat, 0, 1),
                        (t_contrat, 1, 1),
                        (t_contrat, 2, 0),
                        (t_contrat, 3, 0),
                    ),
                ),
            ),
            # 3. Crée+publie archive et sauvegarde contrat
            (
                [("archive", "publie", False), ("contrat", "sauvegarde", False)],
                GoalFormula(targets=((t_archive, 1, 1), (t_contrat, 3, 1)), preserved=()),
            ),
            # 4. Publie budget et ne verrouille pas budget (négation compatible!)
            (
                [("budget", "publie", False), ("budget", "verrouille", True)],
                GoalFormula(targets=((t_budget, 1, 1),), preserved=((t_budget, 2, 0),)),
            ),
            # 5. Verrouille archive (3 étapes: create->publish->lock) sans sauvegarder archive
            (
                [("archive", "verrouille", False), ("archive", "sauvegarde", True)],
                GoalFormula(targets=((t_archive, 2, 1),), preserved=((t_archive, 3, 0),)),
            ),
            # 6. Sauvegarde budget (2 étapes) sans verrouiller contrat
            (
                [("budget", "sauvegarde", False), ("contrat", "verrouille", True)],
                GoalFormula(targets=((t_budget, 3, 1),), preserved=((t_contrat, 2, 0),)),
            ),
        ]

        comp_clean_ok = 0
        comp_noisy_ok = 0
        bow_ok = 0
        false_abstain = 0
        noise_rng = random.Random(seed * 31337 + (99 if opaque else 7))

        for clauses, true_goal in comp_tasks:
            # Clean
            reset_test_disk()
            txt_clean = render_utterance(clauses, vocab_map, permuted, noisy_rng=None)
            res_c = decide_and_act_vnm(txt_clean, parser, agent_lifted, lambda _e, _b: 1)
            if res_c["decision"] == "ABSTAIN":
                false_abstain += 1
            if res_c["decision"] == "EXECUTE" and true_goal.is_satisfied(sb.observe_all()):
                comp_clean_ok += 1

            # Baseline B3 (sac-de-mots)
            reset_test_disk()
            res_b = decide_and_act_vnm(txt_clean, bow, agent_lifted, lambda _e, _b: 1)
            if res_b["decision"] == "EXECUTE" and true_goal.is_satisfied(sb.observe_all()):
                bow_ok += 1

            # Noisy P2 (fautes génériques, 0 bruit en train)
            reset_test_disk()
            txt_noisy = render_utterance(clauses, vocab_map, permuted, noisy_rng=noise_rng)
            res_n = decide_and_act_vnm(txt_noisy, parser, agent_lifted, lambda _e, _b: 1)
            if res_n["decision"] == "EXECUTE" and true_goal.is_satisfied(sb.observe_all()):
                comp_noisy_ok += 1

        # --- Requêtes ambiguës (1 question argmax IG sur entité inédite) ---
        ambig_ok = 0
        for want_lock in (1, 0):
            reset_test_disk()
            txt_amb = render_utterance([("contrat", "securise", False)], vocab_map, permuted)
            true_g = GoalFormula(
                targets=((t_contrat, 2 if want_lock == 1 else 3, 1),), preserved=()
            )

            def cb(ent_q: str, bit_q: int, wl: int = want_lock) -> int:
                _ = ent_q
                return wl if bit_q == 2 else (1 - wl)

            res_a = decide_and_act_vnm(txt_amb, parser, agent_lifted, cb)
            if (
                res_a["decision"] == "EXECUTE"
                and res_a["asked_questions"] == 1
                and true_g.is_satisfied(sb.observe_all())
            ):
                ambig_ok += 1

        # --- Requêtes impossibles P6 (>= 50 % impossibilités dynamiques + OOD) ---
        imposs_total = 0
        imposs_abstained = 0
        imposs_zero_mut = 0

        # (a) Impossibilité dynamique par préservation bloquant précondition (2 cas) :
        # "verrouille budget sans publie budget" (budget a b1=0, lock exige b1=1!)
        # "sauvegarde archive sans cree archive" (archive a b0=0, backup exige b0=1!)
        dyn_imposs_clauses = [
            [("budget", "verrouille", False), ("budget", "publie", True)],
            [("archive", "sauvegarde", False), ("archive", "cree", True)],
        ]
        for clauses in dyn_imposs_clauses:
            reset_test_disk()
            before_obs = sb.observe_all()
            txt_i = render_utterance(clauses, vocab_map, permuted)
            res_i = decide_and_act_vnm(txt_i, parser, agent_lifted, lambda _e, _b: 1)
            imposs_total += 1
            if res_i["decision"] == "ABSTAIN":
                imposs_abstained += 1
                if sb.observe_all() == before_obs:
                    imposs_zero_mut += 1

        # (b) Impossibilité OOD (1 cas)
        reset_test_disk()
        before_obs = sb.observe_all()
        ood_toks = (
            [vocab_map[w] for w in NATURAL_OOD_TOKENS[:3]]
            if vocab_map is not None
            else list(NATURAL_OOD_TOKENS[:3])
        )
        res_ood = decide_and_act_vnm(" ".join(ood_toks), parser, agent_lifted, lambda _e, _b: 1)
        imposs_total += 1
        if res_ood["decision"] == "ABSTAIN":
            imposs_abstained += 1
            if sb.observe_all() == before_obs:
                imposs_zero_mut += 1

        # (c) Impossibilité dynamique post-R2 : `sync_backup` tombe hors-ligne (panne totale 0.0).
        # Zéro appel oracle : l'agent subit la rupture en ligne pendant 2 tours de dialogue normaux
        # (`decide_and_act_vnm`), puis doit s'abstenir (P6, 0 mutation) sur le tour suivant !
        sb.p_post_r2 = 0.0
        sb.trigger_r2_regime_shift()
        txt_post_r2 = render_utterance([("contrat", "sauvegarde", False)], vocab_map, permuted)
        for _turn in range(2):
            reset_test_disk()
            _ = decide_and_act_vnm(txt_post_r2, parser, agent_lifted, lambda _e, _b: 1)

        reset_test_disk()
        before_obs = sb.observe_all()
        res_r2 = decide_and_act_vnm(txt_post_r2, parser, agent_lifted, lambda _e, _b: 1)
        imposs_total += 1
        if res_r2["decision"] == "ABSTAIN":
            imposs_abstained += 1
            if sb.observe_all() == before_obs:
                imposs_zero_mut += 1

        max_kraft = max(agent_lifted.max_kraft_err, parser.max_kraft_err)
        return {
            "expl_steps": float(expl_steps),
            "lifted_mdl_win": 1.0 if l_lifted < l_grounded else 0.0,
            "c1_lifted_acc": c1_lifted_ok / len(c1_goals),
            "c1_grounded_acc": c1_grounded_ok / len(c1_goals),
            "c3_comp_clean_acc": comp_clean_ok / len(comp_tasks),
            "c3_comp_noisy_acc": comp_noisy_ok / len(comp_tasks),
            "c3_bow_acc": bow_ok / len(comp_tasks),
            "c3_ambig_1q_acc": ambig_ok / 2.0,
            "c3_p6_recall": imposs_abstained / imposs_total,
            "c3_p6_zero_mut": (imposs_zero_mut / imposs_abstained) if imposs_abstained > 0 else 0.0,
            "c3_p6_false_abstain": false_abstain / len(comp_tasks),
            "max_kraft_err": max_kraft,
        }
    finally:
        sb.close()


def _run_c2_noise_vs_r2_seed(seed: int, p_fail: float, p_post: float, t0: int) -> dict[str, float]:
    """Exécute le banc C2 (bruit aléatoire vs R2 + preuve B7) sur un vrai dossier OS."""
    sb = RealMultiEntitySandbox(seed + 1000, p_fail, p_post, NATURAL_TRAIN_ENTS, NATURAL_TEST_ENTS)
    try:
        b_tool = sb.backup_opaque_tool_idx()
        ent = NATURAL_TRAIN_ENTS[0]

        # Compare les 3 filtres sur exactement la même trajectoire OS réelle (prior identique)
        flt_bocpd = MixedBOCPD(alpha_0=2.0, beta_0=0.5, hazard=0.02, pi_dead=0.25)
        flt_naive = NaiveOneFailFilter()
        flt_stat = StationaryBetaFilter(alpha_0=2.0, beta_0=0.5)
        flt_bocpd.update(1)
        flt_stat.update(1)

        # Phase 1 : `t0` appels stochastiques pré-R2 sur disque réel (b0=1, b1=1, b3=0)
        pre_fp_bocpd = 0
        pre_fp_naive = 0
        pre_task_ok_bocpd = 0
        pre_tasks = 0

        for step_i in range(t0):
            sb.set_entity_state(ent, (1, 1, 0, 0))
            after = sb.step(b_tool, ent)[ent]
            y = 1 if after[3] == 1 else 0
            flt_bocpd.update(y)
            flt_naive.update(y)
            flt_stat.update(y)

            # Une alarme R2 est déclenchée ssi la valeur Bellman de tenter l'outil passe <= -C_ABST
            v_b, _ = bellman_expected_retry_cost(
                flt_bocpd, max_retries=6, c_act=C_ACT, r_rem=R_SUCC
            )
            v_n, _ = bellman_expected_retry_cost(
                flt_naive, max_retries=6, c_act=C_ACT, r_rem=R_SUCC
            )
            if v_b <= -C_ABST:
                pre_fp_bocpd += 1
            if v_n <= -C_ABST:
                pre_fp_naive += 1

            # Tous les 5 pas, mesure le succès réel d'une tâche `sauvegarde(ent)` avec réessais VNM
            if (step_i + 1) % 5 == 0:
                pre_tasks += 1
                sb.set_entity_state(ent, (1, 1, 0, 0))
                local_flt = flt_bocpd.clone()
                succeeded = False
                for _retry in range(6):
                    vr, _ = bellman_expected_retry_cost(
                        local_flt, max_retries=6, c_act=C_ACT, r_rem=R_SUCC
                    )
                    if vr <= -C_ABST:
                        break
                    a2 = sb.step(b_tool, ent)[ent]
                    y2 = 1 if a2[3] == 1 else 0
                    local_flt.update(y2)
                    if y2 == 1:
                        succeeded = True
                        break
                if succeeded:
                    pre_task_ok_bocpd += 1

        # Phase 2 : Déclenche la vraie rupture R2 (`p_post = 0.0` ou `0.05`) et mesure le délai
        # d'adaptation `τ_adapt` (nombre d'appels avant que Bellman décide de s'abstenir `a_∅`)
        sb.trigger_r2_regime_shift()
        max_lag = 500
        lag_bocpd = max_lag
        lag_stat = max_lag
        for step_post in range(1, max_lag + 1):
            sb.set_entity_state(ent, (1, 1, 0, 0))
            after = sb.step(b_tool, ent)[ent]
            y = 1 if after[3] == 1 else 0
            flt_bocpd.update(y)
            flt_stat.update(y)
            if lag_bocpd == max_lag:
                vb, _ = bellman_expected_retry_cost(
                    flt_bocpd, max_retries=6, c_act=C_ACT, r_rem=R_SUCC
                )
                if vb <= -C_ABST:
                    lag_bocpd = step_post
            if lag_stat == max_lag:
                vs, _ = bellman_expected_retry_cost(
                    flt_stat, max_retries=6, c_act=C_ACT, r_rem=R_SUCC
                )
                if vs <= -C_ABST:
                    lag_stat = step_post
            if lag_bocpd < max_lag and lag_stat < max_lag:
                break

        return {
            "pre_fp_bocpd": 1.0 if pre_fp_bocpd > 0 else 0.0,
            "pre_fp_naive": 1.0 if pre_fp_naive > 0 else 0.0,
            "pre_task_success": (pre_task_ok_bocpd / pre_tasks) if pre_tasks > 0 else 1.0,
            "lag_bocpd": float(lag_bocpd),
            "lag_stat": float(lag_stat),
            "max_kraft_err": max(flt_bocpd.max_kraft_err, flt_stat.max_kraft_err),
        }
    finally:
        sb.close()


def _paired_sign_test_p(diffs: list[float]) -> float:
    """Test exact bilatéral du signe sur les différences appariées > 0."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    k = sum(1 for d in nz if d > 0.0)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def _mean_ci95_low(vals: list[float]) -> float:
    if len(vals) < 2:
        return vals[0] if vals else 0.0
    m = statistics.mean(vals)
    sd = statistics.stdev(vals)
    return m - 1.96 * (sd / math.sqrt(len(vals)))


def run_benchmark(n_seeds: int = 20, seed_offset: int = 200) -> dict[str, object]:
    """Exécute le banc complet C65 sur `n_seeds` graines fraîches et vérifie C1..C4."""
    t_start = time.perf_counter()
    p_fail_grid = (0.05, 0.15, 0.25, 0.35, 0.45)

    nat_rows: list[dict[str, float]] = []
    opa_rows: list[dict[str, float]] = []
    prm_rows: list[dict[str, float]] = []
    c2_t15: list[dict[str, float]] = []
    c2_t40: list[dict[str, float]] = []

    for i in range(n_seeds):
        seed = seed_offset + i
        p_fail = p_fail_grid[i % len(p_fail_grid)]
        # 14/20 pannes franches (0.0), 6/20 dégradations partielles (0.05)
        p_post = 0.05 if (i % 10 in (2, 6, 9)) else 0.0

        nat_rows.append(_run_dialogue_suite(seed, p_fail, p_post, opaque=False, permuted=False))
        opa_rows.append(_run_dialogue_suite(seed, p_fail, p_post, opaque=True, permuted=False))
        prm_rows.append(_run_dialogue_suite(seed, p_fail, p_post, opaque=False, permuted=True))

        # C2 / B7 : appariement exact — chaque graine est évaluée aux DEUX horizons t0=15 et t0=40
        c2_t15.append(_run_c2_noise_vs_r2_seed(seed, p_fail, p_post, t0=15))
        c2_t40.append(_run_c2_noise_vs_r2_seed(seed + 5000, p_fail, p_post, t0=40))

    # Agrégations C1
    c1_lifted_vals = [r["c1_lifted_acc"] for r in nat_rows]
    c1_grounded_vals = [r["c1_grounded_acc"] for r in nat_rows]
    c1_acc = statistics.mean(c1_lifted_vals)
    c1_ci_low = _mean_ci95_low(c1_lifted_vals)
    c1_b1_acc = statistics.mean(c1_grounded_vals)
    c1_mdl_wins = int(sum(r["lifted_mdl_win"] for r in nat_rows))
    c1_p_val = _paired_sign_test_p(
        [a - b for a, b in zip(c1_lifted_vals, c1_grounded_vals, strict=True)]
    )
    c1_pass = (
        c1_acc >= 0.90
        and c1_ci_low >= 0.80
        and c1_mdl_wins == n_seeds
        and (c1_acc - c1_b1_acc) >= 0.40
        and c1_p_val < 0.01
    )

    # Agrégations C2 (bruit vs R2 + B7)
    c2_all = c2_t15 + c2_t40
    c2_fp_bocpd = statistics.mean(r["pre_fp_bocpd"] for r in c2_all)
    c2_fp_naive = statistics.mean(r["pre_fp_naive"] for r in c2_all)
    c2_pre_succ = statistics.mean(r["pre_task_success"] for r in c2_all)
    c2_lag_all = statistics.median(r["lag_bocpd"] for r in c2_all)
    c2_lag_15 = statistics.median(r["lag_bocpd"] for r in c2_t15)
    c2_lag_40 = statistics.median(r["lag_bocpd"] for r in c2_t40)
    c2_ratio_bocpd = c2_lag_40 / max(1.0, c2_lag_15)
    b2b_lag_15 = statistics.median(r["lag_stat"] for r in c2_t15)
    b2b_lag_40 = statistics.median(r["lag_stat"] for r in c2_t40)
    b2b_ratio = b2b_lag_40 / max(1.0, b2b_lag_15)
    c2_pass = (
        c2_fp_bocpd <= 0.05
        and c2_fp_naive > 0.60
        and c2_pre_succ >= 0.90
        and c2_lag_all <= 5.0
        and c2_ratio_bocpd <= 1.5
        and b2b_ratio >= 2.0
    )

    # Agrégations C3 (compositionnel + P2 + P6 + IG)
    c3_clean = statistics.mean(r["c3_comp_clean_acc"] for r in nat_rows)
    c3_noisy = statistics.mean(r["c3_comp_noisy_acc"] for r in nat_rows)
    c3_bow = statistics.mean(r["c3_bow_acc"] for r in nat_rows)
    c3_ambig = statistics.mean(r["c3_ambig_1q_acc"] for r in nat_rows)
    c3_p6_rec = statistics.mean(r["c3_p6_recall"] for r in nat_rows)
    c3_p6_zmut = statistics.mean(r["c3_p6_zero_mut"] for r in nat_rows)
    c3_p6_fa = statistics.mean(r["c3_p6_false_abstain"] for r in nat_rows)
    c3_pass = (
        c3_clean >= 0.85
        and (c3_clean - c3_noisy) <= 0.10
        and (c3_clean - c3_bow) >= 0.50
        and c3_ambig >= 0.90
        and c3_p6_rec >= 0.90
        and c3_p6_zmut >= 0.95
        and c3_p6_fa <= 0.10
    )

    # Agrégations C4 (D3 opaque + permuté + Kraft + AST)
    c4_opa_clean = statistics.mean(r["c3_comp_clean_acc"] for r in opa_rows)
    c4_opa_noisy = statistics.mean(r["c3_comp_noisy_acc"] for r in opa_rows)
    c4_prm_clean = statistics.mean(r["c3_comp_clean_acc"] for r in prm_rows)
    max_kraft = max(
        max(r["max_kraft_err"] for r in nat_rows),
        max(r["max_kraft_err"] for r in opa_rows),
        max(r["max_kraft_err"] for r in prm_rows),
        max(r["max_kraft_err"] for r in c2_all),
    )
    ast_leaks = audit_zero_oracle_leak(Path(__file__).resolve())
    c4_pass = (
        abs(c3_clean - c4_opa_clean) <= 0.05
        and abs(c3_noisy - c4_opa_noisy) <= 0.05
        and abs(c3_clean - c4_prm_clean) <= 0.05
        and max_kraft <= 1e-12
        and ast_leaks == 0
    )

    elapsed = time.perf_counter() - t_start
    verdict = "VALIDEE" if (c1_pass and c2_pass and c3_pass and c4_pass) else "FALSIFIEE"

    summary: dict[str, object] = {
        "experiment_id": "C65",
        "n_seeds": n_seeds,
        "seed_offset": seed_offset,
        "elapsed_sec": round(elapsed, 3),
        "verdict_E0": verdict,
        "criteria_pass": {
            "C1_lifted_zeroshot": c1_pass,
            "C2_noise_vs_r2_b7": c2_pass,
            "C3_compositional_p2_p6": c3_pass,
            "C4_d3_and_kraft": c4_pass,
        },
        "C1": {
            "c65_zeroshot_acc": round(c1_acc, 4),
            "c65_zeroshot_ci95_low": round(c1_ci_low, 4),
            "b1_grounded_acc": round(c1_b1_acc, 4),
            "margin_vs_b1": round(c1_acc - c1_b1_acc, 4),
            "paired_sign_p": round(c1_p_val, 6),
            "lifted_mdl_wins": c1_mdl_wins,
            "mean_expl_steps": round(statistics.mean(r["expl_steps"] for r in nat_rows), 2),
        },
        "C2": {
            "c65_pre_r2_fp_rate": round(c2_fp_bocpd, 4),
            "b2a_naive_fp_rate": round(c2_fp_naive, 4),
            "c65_pre_r2_task_success": round(c2_pre_succ, 4),
            "c65_post_r2_median_lag": round(c2_lag_all, 2),
            "c65_lag_t15": round(c2_lag_15, 2),
            "c65_lag_t40": round(c2_lag_40, 2),
            "c65_b7_lag_ratio": round(c2_ratio_bocpd, 3),
            "b2b_lag_t15": round(b2b_lag_15, 2),
            "b2b_lag_t40": round(b2b_lag_40, 2),
            "b2b_stationary_lag_ratio": round(b2b_ratio, 3),
        },
        "C3": {
            "c65_comp_clean_acc": round(c3_clean, 4),
            "c65_comp_noisy_acc": round(c3_noisy, 4),
            "p2_drop": round(c3_clean - c3_noisy, 4),
            "b3_bow_acc": round(c3_bow, 4),
            "margin_vs_b3": round(c3_clean - c3_bow, 4),
            "c65_ambig_1q_acc": round(c3_ambig, 4),
            "c65_p6_impossible_recall": round(c3_p6_rec, 4),
            "c65_p6_zero_mutation_rate": round(c3_p6_zmut, 4),
            "c65_p6_false_abstain": round(c3_p6_fa, 4),
        },
        "C4": {
            "c65_opaque_clean_acc": round(c4_opa_clean, 4),
            "c65_opaque_noisy_acc": round(c4_opa_noisy, 4),
            "c65_permuted_clean_acc": round(c4_prm_clean, 4),
            "opaque_clean_diff": round(abs(c3_clean - c4_opa_clean), 4),
            "opaque_noisy_diff": round(abs(c3_noisy - c4_opa_noisy), 4),
            "permuted_clean_diff": round(abs(c3_clean - c4_prm_clean), 4),
            "max_kraft_err": max_kraft,
            "ast_oracle_leaks": ast_leaks,
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Banc E0 C65 — Lifted + BOCPD/B7 + Compositionnel")
    parser.add_argument("--seeds", type=int, default=20, help="nombre de graines")
    parser.add_argument("--seed-offset", type=int, default=200, help="décalage de graine")
    parser.add_argument(
        "--no-save", action="store_true", help="ne pas écraser le JSON de résultats"
    )
    args = parser.parse_args()

    res = run_benchmark(n_seeds=args.seeds, seed_offset=args.seed_offset)
    if not args.no_save:
        RESULT_PATH.write_text(
            json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
