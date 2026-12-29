"""Banc loyal `PySynth-Repair v4` (`A/B -> C -> S2 -> D -> S2 -> E` + `TypeII` + `TypeIII`).

Implémente les Jalons 2.1, 2.2 et 2.3 selon `reviews/chantier2_v4_neon_audit.md` (§3–§6) :
  - Format atomique agnostique 1-ligne (`LINE k: <texte>`) avec prompt numéroté (`1: ...`)
    et feedback résiduel concis (`pass=p/m health=h d=dist err=...`), 100 % identique pour
    `T3_v4` (`MetaKleinV4AgentLM`) et `T5_gpt` (`ModdedNanoGPTCore` iso-paramètres `< 0.5 %`).
  - `C0` loyal sans triche (§3.2) : programmes multi-lignes de `1` à `6` lignes contenant
    strictement `n_bugs = 1` couvrant uniformément `LINE 1:`..`LINE 6:`, sans jamais exposer
    `n_bugs >= 2` (réservés à `C=2`, `D=3`, `E=4` bugs).
  - Vérifieur résiduel lexicographique borné (`health in [0, 3]`, `d_seq` robuste avec
    `lambda_len = 1.5`, `S(P) = 10*pass_rate + 2*health - d_out`) + Faisceau non-monotone
    (`B = 4`, `T_max = 6`, Top-3 `S(P') + 0.25 * l_lm` + 1 slot d'exploration autre ligne +
    déduplication par hash AST) avec mesure explicite de `non_monotone_escape_rate`.
  - Épistémique `EpistemicRepulsiveEVOI` (`K = 8`, `Kraft = 1`, `q_other > 0`, Blackwell
    `EVOI >= 0`) sur `TypeII` et abstention calibrée `P6` sur `TypeIII`.
  - Consolidation `S2` sélective cachée (`SelectiveS2FisherConsolidator` vs `T5` apparié
    moitié supérieure + Fisher-Rao vs `T2_frozen` vs `ablation_full_ft` + `T5_gpt_b6`).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import random
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from oracle.macro_first_v3 import eval_lowbit_quantization_probe
from oracle.macro_so_slots_v4 import (
    AgentV4DecodeState,
    EpistemicClass,
    EpistemicRepulsiveEVOI,
    MetaKleinV4AgentConfig,
    MetaKleinV4AgentLM,
    SelectiveS2FisherConsolidator,
    clone_agent_decode_state_gather,
)
from oracle.meta_klein_v4 import normalize_spheres
from oracle.pysynth_env import (
    ASTByteTokenizer,
    ProgramGrammar,
    ProgramSpec,
    PySynthEpisode,
    SafeASTExecutor,
    _freeze_out,
    verify_unsat_certificate,
)
from oracle.unified_od_lm import (
    ModdedNanoGPTConfig,
    ModdedNanoGPTCore,
    match_nanogpt_dff,
)

ALL_ARMS: tuple[str, ...] = (
    "T3_v4",
    "T5_gpt",
    "T5_gpt_b6",
    "T2_frozen",
    "ablation_full_ft",
)

_LINE_EDIT_RE = re.compile(r"LINE\s+(\d+):(?:\s*(.*))?")

_GENERIC_PROBES: tuple[tuple[int, ...], ...] = (
    (-2, 1, -3),
    (0, 2, 4),
    (1, 2, 3),
    (-1, 0, 2, 5),
    (4, 2, 1),
    (-3, 0, 3),
)


# ============================================================================
# 1. Configuration d'échelle (`--smoke-cpu` vs `--scale gpu`)
# ============================================================================
@dataclass(frozen=True)
class BenchV4ScaleConfig:
    """Paramètres d'échelle pour `--smoke-cpu` et `--scale gpu` (`~10.7M` iso-params)."""

    mode: str
    c0_examples: int
    c0_epochs: int
    c_train_episodes: int
    d_train_episodes: int
    eval_episodes: int
    s2_epochs: int
    batch_size: int
    beam_width: int
    max_turns: int
    max_gen_tokens: int
    max_seq_len: int
    r_eval: int
    use_bf16: bool


def get_scale_config_v4(mode: str) -> BenchV4ScaleConfig:
    """Retourne le profil `--smoke-cpu` (`< 25 s`) ou `--scale gpu`."""
    if mode == "smoke-cpu":
        return BenchV4ScaleConfig(
            mode="smoke-cpu",
            c0_examples=24,
            c0_epochs=2,
            c_train_episodes=4,
            d_train_episodes=4,
            eval_episodes=3,
            s2_epochs=2,
            batch_size=8,
            beam_width=3,
            max_turns=3,
            max_gen_tokens=36,
            max_seq_len=256,
            r_eval=2,
            use_bf16=False,
        )
    if mode == "gpu":
        return BenchV4ScaleConfig(
            mode="gpu",
            c0_examples=2400,
            c0_epochs=12,
            c_train_episodes=64,
            d_train_episodes=64,
            eval_episodes=32,
            s2_epochs=8,
            batch_size=64,
            beam_width=4,
            max_turns=5,
            max_gen_tokens=36,
            max_seq_len=256,
            r_eval=2,
            use_bf16=True,
        )
    raise ValueError(f"Mode inconnu : {mode!r}")


# ============================================================================
# 2. Format atomique 1-ligne & Générateur loyal `C0` (`n_bugs=1`, `LINE 1..6`)
# ============================================================================
@dataclass(frozen=True)
class AtomicProgramCase:
    """Problème multi-lignes avec représentation par lignes `1..L`."""

    spec: ProgramSpec
    gold_lines: tuple[str, ...]
    buggy_lines: tuple[str, ...]
    bug_line_indices: tuple[int, ...]  # 1-indexed


def reconstruct_code(lines: Sequence[str]) -> str:
    """Reconstruit `def f(xs):` à partir des lignes de corps."""
    return "def f(xs):\n" + "\n".join("    " + ln for ln in lines)


def extract_body_lines(code: str) -> tuple[str, ...]:
    """Extrait les lignes de corps (sans `def f(xs):` ni indentation de niveau 1)."""
    raw = code.splitlines()
    if raw and raw[0].strip().startswith("def f("):
        raw = raw[1:]
    out: list[str] = []
    for ln in raw:
        if ln.startswith("    "):
            out.append(ln[4:])
        else:
            out.append(ln)
    return tuple(out)


def parse_line_edit(text: str) -> tuple[int, str] | None:
    """Extrait `(line_idx_1based, new_line)` depuis `LINE k: <texte>`."""
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    m = _LINE_EDIT_RE.search(first_line)
    if m is None:
        return None
    k = int(m.group(1))
    new_ln = (m.group(2) or "").rstrip()
    return k, new_ln


def apply_line_edit(lines: Sequence[str], edit_text: str) -> tuple[str, ...] | None:
    """Applique `LINE k: <texte>` de façon pure et retourne `None` si invalide/no-op."""
    parsed = parse_line_edit(edit_text)
    if parsed is None:
        return None
    k, new_ln = parsed
    if k < 1 or k > len(lines) or not new_ln:
        return None
    if lines[k - 1] == new_ln:
        return None
    mut = list(lines)
    mut[k - 1] = new_ln
    return tuple(mut)


def program_ast_hash(lines: Sequence[str]) -> str:
    """Hash AST canonique pour dédupliquer les états du faisceau (repli texte si SyntaxError)."""
    code = reconstruct_code(lines)
    try:
        tree = ast.parse(code, mode="exec")
        dumped = ast.dump(tree, annotate_fields=False)
    except SyntaxError:
        dumped = "SYNTAX:" + "\n".join(lines)
    return hashlib.blake2b(dumped.encode("utf-8"), digest_size=12).hexdigest()


def format_numbered_lines(lines: Sequence[str]) -> str:
    """Formate `1: ...\n2: ...` sans espace superflu."""
    return "\n".join(f"{idx + 1}: {ln}" for idx, ln in enumerate(lines))


def format_atomic_prompt_text(
    spec: ProgramSpec,
    lines: Sequence[str],
    feedback: str,
) -> str:
    """Formate le texte brut exact du prompt (100 % agnostique de la famille)."""
    return (
        f"<spec>\n{spec.format_spec_text()}\n"
        f"<attempt>\n{format_numbered_lines(lines)}\n"
        f"<trace>\n{feedback}\n"
        f"<target>\n"
    )


def encode_atomic_prompt(
    tok: ASTByteTokenizer,
    spec: ProgramSpec,
    lines: Sequence[str],
    feedback: str,
    *,
    target_edit: str | None = None,
    max_len: int = 256,
    align_prompt_to: int = 16,
) -> tuple[list[int], int]:
    """Encode le prompt numéroté agnostique `(spec, 1: ..L:, feedback)` et cible `LINE k: ...`.

    Quantifie de manière neutre la longueur du prompt au multiple de `align_prompt_to`
    en insérant des espaces neutres juste après `<bos>` (100 % identique train/eval et T3/T5).
    """
    ids: list[int] = [tok.bos_id, tok.spec_id]
    ids.extend(tok.encode_text(spec.format_spec_text()))
    ids.append(tok.attempt_id)
    ids.extend(tok.encode_text(format_numbered_lines(lines)))
    ids.append(tok.trace_id)
    ids.extend(tok.encode_text(feedback))
    ids.append(tok.target_id)
    if align_prompt_to > 1:
        max_p = (
            (max_len // align_prompt_to) * align_prompt_to
            if max_len >= align_prompt_to
            else max_len
        )
        if len(ids) > max_p:
            ids = [*ids[: max(1, max_p - 1)], tok.target_id]
        pad_n = (align_prompt_to - (len(ids) % align_prompt_to)) % align_prompt_to
        if pad_n > 0 and len(ids) + pad_n <= max_p:
            space_id = tok.encode_text(" ")[0]
            ids = [tok.bos_id, *([space_id] * pad_n), *ids[1:]]
    prompt_len = len(ids)
    if target_edit is not None:
        ids.extend(tok.encode_text(target_edit))
        ids.append(tok.eos_id)
    if len(ids) > max_len:
        if target_edit is not None:
            # Conserver au moins la fin de la cible + EOS si nécessaire
            ids = ids[:max_len]
            ids[-1] = tok.eos_id
            prompt_len = min(prompt_len, max_len - 1)
        else:
            ids = ids[:max_len]
            prompt_len = len(ids)
    return ids, prompt_len


# ============================================================================
# 3. Vérifieur résiduel lexicographique borné (§3.3)
# ============================================================================
@dataclass(frozen=True)
class ResidualEval:
    """Score résiduel borné `S(P) = 10*pass_rate + 2*mean_health - mean_d`."""

    score: float
    pass_rate: float
    mean_health: float
    mean_d: float
    dominant_err: str
    feedback_str: str
    ast_hash: str


def _seq_distance(y_hat: int | list[int], y_star: int | tuple[int, ...]) -> float:
    """Distance robuste avec `lambda_len = 1.5` (jamais de crash sur longueur/type)."""
    a = [y_hat] if isinstance(y_hat, int) else list(y_hat)
    b = [y_star] if isinstance(y_star, int) else list(y_star)
    denom = float(max(len(a), len(b), 1))
    m_len = min(len(a), len(b))
    diff_sum = sum(math.log1p(abs(int(a[j]) - int(b[j]))) for j in range(m_len))
    len_pen = 1.5 * float(abs(len(a) - len(b)))
    return (diff_sum + len_pen) / denom


def evaluate_residual_program(
    lines: Sequence[str],
    prompt_io: Sequence[tuple[tuple[int, ...], int | tuple[int, ...]]],
    executor: SafeASTExecutor,
) -> ResidualEval:
    """Évalue `S(P) = 10*pass_rate + 2*mean_health - mean_d` sur les entrées visibles."""
    code = reconstruct_code(lines)
    n_lines = max(1, len(lines))
    h_sum = 0.0
    d_sum = 0.0
    n_pass = 0
    err_counts: dict[str, int] = {}

    for inp, y_star in prompt_io:
        res = executor.run(code, list(inp))
        if not res.ok or res.value is None:
            etype = res.error_type or "RuntimeError"
            err_counts[etype] = err_counts.get(etype, 0) + 1
            if etype == "SyntaxError" or etype.startswith("Forbidden"):
                health = 0.0
            else:
                reached_frac = min(1.0, max(0.1, float(res.fuel_used) / float(n_lines * 3)))
                health = 1.0 + 0.5 * reached_frac
            d_val = 5.0
        else:
            same_type = (isinstance(y_star, int) and isinstance(res.value, int)) or (
                isinstance(y_star, tuple) and isinstance(res.value, list)
            )
            if not same_type:
                err_counts["TypeMismatch"] = err_counts.get("TypeMismatch", 0) + 1
                health = 2.0
                d_val = 4.0
            else:
                health = 3.0
                d_val = _seq_distance(res.value, y_star)
                if _freeze_out(res.value) == y_star:
                    n_pass += 1
        h_sum += health
        d_sum += d_val

    m = max(1, len(prompt_io))
    pass_rate = float(n_pass) / float(m)
    mean_h = h_sum / float(m)
    mean_d = d_sum / float(m)
    score = 10.0 * pass_rate + 2.0 * mean_h - mean_d
    dom_err = max(err_counts.items(), key=lambda kv: kv[1])[0] if err_counts else "none"
    fb = f"pass={n_pass}/{m} health={mean_h:.1f} d={mean_d:.2f} err={dom_err}"
    return ResidualEval(
        score=score,
        pass_rate=pass_rate,
        mean_health=mean_h,
        mean_d=mean_d,
        dominant_err=dom_err,
        feedback_str=fb,
        ast_hash=program_ast_hash(lines),
    )


# ============================================================================
# 4. Génération loyale de datasets (`C0` multi-lignes `n_bugs=1` & `A..E`)
# ============================================================================
def _stage_pair_clean(kind: int, src_var: str, dst_var: str, k: int, m: int) -> tuple[str, str]:
    """Paires `(gold_line, bug_line)` 1-ligne (sans indentation de base)."""
    if kind == 0:
        return (
            f"{dst_var} = [x + {k} for x in {src_var}]",
            f"{dst_var} = [x - {k} for x in {src_var}]",
        )
    if kind == 1:
        return (
            f"{dst_var} = [abs(x) + {k} for x in {src_var}]",
            f"{dst_var} = [-x + {k} for x in {src_var}]",
        )
    if kind == 2:
        return (
            f"{dst_var} = [x * {m} if x % 2 == 0 else x + 1 for x in {src_var}]",
            f"{dst_var} = [x * {m} if x % 2 == 1 else x + 1 for x in {src_var}]",
        )
    if kind == 3:
        return (
            f"{dst_var} = [x for x in {src_var} if x >= 0]",
            f"{dst_var} = [x for x in {src_var} if x < 0]",
        )
    if kind == 4:
        return (
            f"{dst_var} = [x for x in {src_var} if x != 0 and x >= -{k}]",
            f"{dst_var} = [x for x in {src_var} if x > 0]",
        )
    if kind == 5:
        return (
            f"{dst_var} = [b - a for a, b in zip({src_var}, {src_var}[1:])]",
            f"{dst_var} = [a - b for a, b in zip({src_var}, {src_var}[1:])]",
        )
    if kind == 6:
        return (
            f"{dst_var} = [x + i for i, x in enumerate({src_var})]",
            f"{dst_var} = [x - i for i, x in enumerate({src_var})]",
        )
    return (
        f"{dst_var} = sorted([x % {m + 2} for x in {src_var}])",
        f"{dst_var} = sorted([x // {m + 2} for x in {src_var}])",
    )


def _reduce_pair_clean(kind: int, var: str, k: int) -> tuple[str, str]:
    """Paires terminales 1-ligne `(gold_ret, bug_ret)`."""
    if kind == 0:
        return f"return sum({var}) + len({var})", f"return sum({var}) - len({var})"
    if kind == 1:
        return f"return sorted({var})[:2]", f"return sorted({var})[2:]"
    if kind == 2:
        return (
            f"return sum({var}) + (max({var}) if len({var}) > 0 else {k})",
            f"return sum({var})",
        )
    if kind == 3:
        return (
            f"return sum({var}) - (min({var}) if len({var}) > 0 else {k})",
            f"return sum({var}) + {k}",
        )
    return f"return [x + {k} for x in {var}]", f"return [x - {k} for x in {var}]"


def _build_io_pairs_for_program(
    gold_lines: Sequence[str],
    buggy_lines: Sequence[str],
    executor: SafeASTExecutor,
    rng: random.Random,
) -> tuple[
    tuple[tuple[tuple[int, ...], int | tuple[int, ...]], ...],
    tuple[tuple[tuple[int, ...], int | tuple[int, ...]], ...],
]:
    """Construit `(prompt_io [3], heldout_io [16])` valides sans erreur sur `gold`."""
    gold_code = reconstruct_code(gold_lines)
    bug_code = reconstruct_code(buggy_lines)
    diff_inps: list[list[int]] = []
    same_inps: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    for _ in range(180):
        arr = [rng.randint(-4, 6) for _ in range(rng.randint(2, 5))]
        key = tuple(arr)
        if key in seen:
            continue
        seen.add(key)
        rg = executor.run(gold_code, arr)
        if not rg.ok or rg.value is None:
            continue
        rb = executor.run(bug_code, arr)
        if not rb.ok or rb.value != rg.value:
            diff_inps.append(arr)
        else:
            same_inps.append(arr)
        if len(diff_inps) >= 12 and len(diff_inps) + len(same_inps) >= 22:
            break

    # Compléter avec entrées de secours si nécessaire
    for fb in ([1, 2, 3], [-2, 1, 4], [0, 3, -1], [2, -1, 5], [-3, 2, 0]):
        if len(diff_inps) + len(same_inps) >= 19:
            break
        key = tuple(fb)
        if key not in seen:
            seen.add(key)
            rg = executor.run(gold_code, fb)
            if rg.ok and rg.value is not None:
                same_inps.append(fb)

    ordered = diff_inps + same_inps
    while len(ordered) < 19:
        arr = [rng.randint(-3, 5) for _ in range(3)]
        if tuple(arr) not in seen and executor.run(gold_code, arr).ok:
            seen.add(tuple(arr))
            ordered.append(arr)

    prompt_inps = ordered[:3]
    heldout_inps = ordered[3:19]
    prompt_io: list[tuple[tuple[int, ...], int | tuple[int, ...]]] = []
    heldout_io: list[tuple[tuple[int, ...], int | tuple[int, ...]]] = []
    for arr in prompt_inps:
        rg = executor.run(gold_code, arr)
        assert rg.ok and rg.value is not None
        prompt_io.append((tuple(arr), _freeze_out(rg.value)))
    for arr in heldout_inps:
        rg = executor.run(gold_code, arr)
        assert rg.ok and rg.value is not None
        heldout_io.append((tuple(arr), _freeze_out(rg.value)))
    return tuple(prompt_io), tuple(heldout_io)


def build_atomic_case(
    *,
    family: str,
    n_lines: int,
    n_bugs: int,
    seed: int,
    executor: SafeASTExecutor,
    forced_bug_lines: tuple[int, ...] | None = None,
) -> AtomicProgramCase:
    """Génère un cas multi-lignes (`1..6` lignes, `n_bugs` contrôlé sans fuite `C0 -> C/D/E`)."""
    rng = random.Random(seed)
    n_l = max(1, min(6, int(n_lines)))
    n_b = max(1, min(n_l, int(n_bugs)))
    var_names = ["a", "b", "c", "u", "w"]

    for attempt in range(40):
        r_loc = random.Random(seed * 1009 + attempt)
        k = r_loc.choice([1, 2, 3, 4])
        m = r_loc.choice([2, 3])
        gold_list: list[str] = []
        bug_candidates: list[str] = []

        if n_l == 1:
            g_l, b_l = _reduce_pair_clean(r_loc.randrange(5), "xs", k)
            gold_list.append(g_l)
            bug_candidates.append(b_l)
        else:
            prev_var = "xs"
            used_kinds: list[int] = []
            for st_idx in range(n_l - 1):
                dst = var_names[st_idx]
                kind = r_loc.randrange(8)
                while kind in used_kinds and len(used_kinds) < 8:
                    kind = (kind + 1) % 8
                used_kinds.append(kind)
                g_s, b_s = _stage_pair_clean(kind, prev_var, dst, k, m)
                gold_list.append(g_s)
                bug_candidates.append(b_s)
                prev_var = dst
            g_r, b_r = _reduce_pair_clean(r_loc.randrange(5), prev_var, k)
            gold_list.append(g_r)
            bug_candidates.append(b_r)

        if forced_bug_lines is not None and len(forced_bug_lines) == n_b:
            chosen_idx = sorted({max(1, min(n_l, idx)) for idx in forced_bug_lines})
            while len(chosen_idx) < n_b:
                cand = r_loc.randint(1, n_l)
                if cand not in chosen_idx:
                    chosen_idx.append(cand)
            chosen_idx.sort()
        else:
            chosen_idx = sorted(r_loc.sample(range(1, n_l + 1), n_b))

        buggy_list = list(gold_list)
        for idx1 in chosen_idx:
            buggy_list[idx1 - 1] = bug_candidates[idx1 - 1]

        prompt_io, heldout_io = _build_io_pairs_for_program(gold_list, buggy_list, executor, rng)
        # S'assurer que buggy != gold sur au moins 1 entrée visible
        ev_bug = evaluate_residual_program(buggy_list, prompt_io, executor)
        if ev_bug.pass_rate < 1.0 or attempt == 39:
            gold_code = reconstruct_code(gold_list)
            bug_code = reconstruct_code(buggy_list)
            spec = ProgramSpec(
                spec_id=f"{family}_L{n_l}_B{n_b}_{seed}",
                family=family,
                spec_type="TypeI",
                prompt_io=prompt_io,
                heldout_io=heldout_io,
                initial_attempt=bug_code,
                gold_code=gold_code,
                decoy_code=None,
                distinguishing_input=prompt_io[0][0],
                unsat_certificate=None,
                n_ast_ops=max(2, 2 * n_l),
            )
            return AtomicProgramCase(
                spec=spec,
                gold_lines=tuple(gold_list),
                buggy_lines=tuple(buggy_list),
                bug_line_indices=tuple(chosen_idx),
            )

    raise RuntimeError("Impossible de construire AtomicProgramCase")


def generate_c0_dataset(
    n_examples: int,
    seed: int,
    executor: SafeASTExecutor,
) -> tuple[list[AtomicProgramCase], dict[int, int]]:
    """Génère `C0` loyal : `1..6` lignes, strictement `n_bugs = 1`, uniforme sur `LINE 1..6`."""
    cases: list[AtomicProgramCase] = []
    line_counts: dict[int, int] = {k: 0 for k in range(1, 7)}
    for i in range(n_examples):
        # Couvrir uniformément LINE 1..6 comme ligne buggée cible
        target_line = (i % 6) + 1
        n_lines = (i % (7 - target_line)) + target_line  # n_lines >= target_line et <= 6
        case = build_atomic_case(
            family="A",
            n_lines=n_lines,
            n_bugs=1,
            seed=seed + i * 37,
            executor=executor,
            forced_bug_lines=(target_line,),
        )
        assert len(case.bug_line_indices) == 1
        line_counts[case.bug_line_indices[0]] += 1
        cases.append(case)
    return cases, line_counts


def generate_family_cases(
    family: str,
    n_cases: int,
    seed: int,
    executor: SafeASTExecutor,
) -> list[AtomicProgramCase]:
    """Génère les cas d'évaluation/entraînement par famille (`A=1`, `B=1`, `C=2`, `D=3`, `E=4` bugs)."""
    grammar = ProgramGrammar(executor=executor)
    cases: list[AtomicProgramCase] = []
    for i in range(n_cases):
        s_i = seed + i * 53
        if family == "A":
            cases.append(
                build_atomic_case(
                    family="A", n_lines=1 + (i % 2), n_bugs=1, seed=s_i, executor=executor
                )
            )
        elif family == "B":
            cases.append(
                build_atomic_case(
                    family="B", n_lines=2 + (i % 2), n_bugs=1, seed=s_i, executor=executor
                )
            )
        elif family == "C":
            cases.append(
                build_atomic_case(
                    family="C", n_lines=3 + (i % 3), n_bugs=2, seed=s_i, executor=executor
                )
            )
        elif family == "D":
            cases.append(
                build_atomic_case(
                    family="D", n_lines=4 + (i % 3), n_bugs=3, seed=s_i, executor=executor
                )
            )
        elif family == "E":
            cases.append(
                build_atomic_case(
                    family="E", n_lines=5 + (i % 2), n_bugs=4, seed=s_i, executor=executor
                )
            )
        elif family == "TypeII":
            sp = grammar.generate(family="B", spec_type="TypeII", seed=s_i)
            assert sp.gold_code is not None
            g_lines = extract_body_lines(sp.gold_code)
            b_lines = extract_body_lines(sp.initial_attempt)
            cases.append(
                AtomicProgramCase(
                    spec=sp,
                    gold_lines=g_lines,
                    buggy_lines=b_lines,
                    bug_line_indices=(1,),
                )
            )
        elif family == "TypeIII":
            sp = grammar.generate(family="A", spec_type="TypeIII", seed=s_i)
            b_lines = extract_body_lines(sp.initial_attempt)
            cases.append(
                AtomicProgramCase(
                    spec=sp,
                    gold_lines=b_lines,
                    buggy_lines=b_lines,
                    bug_line_indices=(1,),
                )
            )
        else:
            raise ValueError(f"Famille inconnue : {family!r}")
    return cases


# ============================================================================
# 5. Constructeur de modèles iso-paramètres & Décodeurs batchés unifiés
# ============================================================================
def build_arm_model(
    arm: str,
    scale: BenchV4ScaleConfig,
    device: torch.device,
) -> tuple[nn.Module, int]:
    """Construit `T3_v4 / T2_frozen / ablation_full_ft` ou `T5_gpt / T5_gpt_b6` (< 0.5 % diff)."""
    use_triton = device.type == "cuda"
    agent_cfg = (
        MetaKleinV4AgentConfig.smoke_cpu(vocab_size=384)
        if scale.mode == "smoke-cpu"
        else MetaKleinV4AgentConfig.pysynth_10m(vocab_size=384, use_triton=use_triton)
    )
    ref_agent = MetaKleinV4AgentLM(agent_cfg)
    ref_params = ref_agent.num_parameters()

    if arm in ("T3_v4", "T2_frozen", "ablation_full_ft"):
        return ref_agent.to(device), ref_params

    if arm in ("T5_gpt", "T5_gpt_b6"):
        del ref_agent
        d_m = agent_cfg.base.d_model
        n_h = agent_cfg.base.n_heads
        dff_g = match_nanogpt_dff(ref_params, 384, d_m, 8, n_h)
        gpt = ModdedNanoGPTCore(
            ModdedNanoGPTConfig(
                vocab_size=384,
                d_model=d_m,
                n_layers=8,
                n_heads=n_h,
                d_ff=dff_g,
                max_seq_len=max(256, scale.max_seq_len),
                tie_weights=False,
            )
        ).to(device)
        return gpt, gpt.num_parameters()

    raise ValueError(f"Bras inconnu : {arm!r}")


def _collate_encoded_samples(
    seqs: list[tuple[list[int], int]],
    device: torch.device,
    pad_id: int = 0,
    *,
    pad_to_multiple: int = 1,
    max_t_cap: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Assemble des `(ids, prompt_len)` en tenseurs `(inputs [B, T], targets [B, T])`."""
    raw_t = max(len(s) for s, _ in seqs) - 1
    t_out = raw_t
    if pad_to_multiple > 1:
        t_out = ((raw_t + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple
        if max_t_cap is not None and t_out > max_t_cap:
            t_out = max(raw_t, (max_t_cap // pad_to_multiple) * pad_to_multiple)
    bsz = len(seqs)
    inps = torch.full((bsz, t_out), pad_id, dtype=torch.long, device=device)
    tgts = torch.full((bsz, t_out), -100, dtype=torch.long, device=device)
    for b, (seq, plen) in enumerate(seqs):
        t_len = len(seq)
        t_seq = torch.tensor(seq, dtype=torch.long, device=device)
        inps[b, : t_len - 1] = t_seq[:-1]
        tgts[b, plen - 1 : t_len - 1] = t_seq[plen:]
    return inps, tgts


def _iter_length_bucketed_chunks(
    prompts: Sequence[Sequence[int]],
    chunk_size: int,
) -> list[list[int]]:
    """Regroupe les indices par longueur exacte `len(p)` puis découpe chaque bucket en micro-lots."""
    buckets: dict[int, list[int]] = {}
    for idx, p in enumerate(prompts):
        buckets.setdefault(len(p), []).append(idx)
    c_sz = max(1, int(chunk_size))
    chunks: list[list[int]] = []
    for length in sorted(buckets.keys()):
        idxs = buckets[length]
        for start in range(0, len(idxs), c_sz):
            chunks.append(idxs[start : start + c_sz])
    return chunks


@torch.no_grad()
def _generate_top_k_edits_agent(
    model: MetaKleinV4AgentLM,
    prompts: list[list[int]],
    tok: ASTByteTokenizer,
    *,
    k_cands: int,
    max_gen_tokens: int,
    r_steps: int,
    device: torch.device,
    use_bf16: bool,
    prompt_chunk_size: int = 32,
) -> list[list[tuple[str, float]]]:
    """Génère les Top-`k_cands` éditions `LINE k: ...` via faisceau bucketé par longueur exacte."""
    if not prompts:
        return []
    model.eval()
    out: list[list[tuple[str, float]]] = [[] for _ in range(len(prompts))]

    for chunk_idxs in _iter_length_bucketed_chunks(prompts, prompt_chunk_size):
        bsz = len(chunk_idxs)
        with torch.amp.autocast(
            "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")
        ):
            prefix = torch.tensor(
                [prompts[idx] for idx in chunk_idxs], dtype=torch.long, device=device
            )
            lg_cur, _, st_cur = model.prefill_decode_states(prefix, r_steps=r_steps)

            log_p0 = F.log_softmax(lg_cur.float(), dim=-1)
            top0 = torch.topk(log_p0, k=k_cands, dim=-1)
            toks0 = top0.indices  # [B, K]
            scores = top0.values  # [B, K]

            tile_idx = torch.arange(bsz, device=device, dtype=torch.long).repeat_interleave(k_cands)
            b_state = clone_agent_decode_state_gather(st_cur, tile_idx)

            gen_ids = torch.full(
                (bsz, k_cands, max_gen_tokens), tok.pad_id, dtype=torch.long, device=device
            )
            gen_ids[:, :, 0] = toks0
            finished = toks0 == tok.eos_id
            lengths = torch.ones((bsz, k_cands), dtype=torch.long, device=device)
            cur_toks = toks0.reshape(-1)
            vocab_sz = int(log_p0.shape[-1])

            for t in range(1, max_gen_tokens):
                lg_nxt, _, b_state = model.step_decode(cur_toks, b_state, r_steps=1)
                log_pn = F.log_softmax(lg_nxt.float(), dim=-1).view(bsz, k_cands, vocab_sz)
                pad_only = torch.full_like(log_pn, -1e9)
                pad_only[:, :, tok.pad_id] = 0.0
                step_lp = torch.where(finished.unsqueeze(-1), pad_only, log_pn)
                cand_scores = (scores.unsqueeze(-1) + step_lp).view(bsz, k_cands * vocab_sz)
                top_c = torch.topk(cand_scores, k=k_cands, dim=-1)
                best_beam = top_c.indices // vocab_sz
                best_tok = top_c.indices % vocab_sz
                scores = top_c.values

                gen_ids = gen_ids.gather(1, best_beam.unsqueeze(-1).expand(-1, -1, max_gen_tokens))
                was_fin = finished.gather(1, best_beam)
                lengths = lengths.gather(1, best_beam) + (~was_fin).long()
                tok_use = torch.where(was_fin, tok.pad_id, best_tok)
                gen_ids[:, :, t] = tok_use
                finished = was_fin | (best_tok == tok.eos_id)

                base_off = torch.arange(bsz, device=device, dtype=torch.long).unsqueeze(1) * k_cands
                flat_src = (base_off + best_beam).reshape(-1)
                b_state = clone_agent_decode_state_gather(b_state, flat_src)
                cur_toks = tok_use.reshape(-1)
                if (t + 1) % 8 == 0 and bool(finished.all()):
                    break

        gen_cpu = gen_ids.cpu().tolist()
        scores_cpu = scores.cpu().tolist()
        lens_cpu = lengths.cpu().tolist()
        for b, orig_idx in enumerate(chunk_idxs):
            cands_b: list[tuple[str, float]] = []
            for k_i in range(k_cands):
                ln = max(1, int(lens_cpu[b][k_i]))
                txt = tok.decode_ids(gen_cpu[b][k_i][:ln], strip_special=True)
                cands_b.append((txt, float(scores_cpu[b][k_i]) / float(ln)))
            out[orig_idx] = cands_b
    return out


@torch.no_grad()
def _generate_top_k_edits_gpt(
    model: ModdedNanoGPTCore,
    prompts: list[list[int]],
    tok: ASTByteTokenizer,
    *,
    k_cands: int,
    max_gen_tokens: int,
    device: torch.device,
    use_bf16: bool,
    prompt_chunk_size: int = 32,
) -> list[list[tuple[str, float]]]:
    """Génère les Top-`k_cands` éditions `LINE k: ...` sur `ModdedNanoGPTCore` bucketé exact."""
    if not prompts:
        return []
    model.eval()
    kv_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
    out: list[list[tuple[str, float]]] = [[] for _ in range(len(prompts))]

    for chunk_idxs in _iter_length_bucketed_chunks(prompts, prompt_chunk_size):
        bsz = len(chunk_idxs)
        with torch.amp.autocast(
            "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")
        ):
            kv_init = model.init_decode_states(bsz, device, kv_dtype)
            prefix = torch.tensor(
                [prompts[idx] for idx in chunk_idxs], dtype=torch.long, device=device
            )
            lg_seq, _, kv_cur = model.prefill_kv(prefix, kv_init)
            lg_cur = lg_seq[:, -1]

            log_p0 = F.log_softmax(lg_cur.float(), dim=-1)
            top0 = torch.topk(log_p0, k=k_cands, dim=-1)
            toks0 = top0.indices
            scores = top0.values

            tile_idx = torch.arange(bsz, device=device, dtype=torch.long).repeat_interleave(k_cands)
            kv_beam = [
                (k.index_select(0, tile_idx), v.index_select(0, tile_idx)) for k, v in kv_cur
            ]

            gen_ids = torch.full(
                (bsz, k_cands, max_gen_tokens), tok.pad_id, dtype=torch.long, device=device
            )
            gen_ids[:, :, 0] = toks0
            finished = toks0 == tok.eos_id
            lengths = torch.ones((bsz, k_cands), dtype=torch.long, device=device)
            cur_toks = toks0.reshape(-1)
            vocab_sz = int(log_p0.shape[-1])

            for t in range(1, max_gen_tokens):
                lg_nxt, _, kv_beam = model.step_decode(cur_toks, kv_beam)
                log_pn = F.log_softmax(lg_nxt.float(), dim=-1).view(bsz, k_cands, vocab_sz)
                pad_only = torch.full_like(log_pn, -1e9)
                pad_only[:, :, tok.pad_id] = 0.0
                step_lp = torch.where(finished.unsqueeze(-1), pad_only, log_pn)
                cand_scores = (scores.unsqueeze(-1) + step_lp).view(bsz, k_cands * vocab_sz)
                top_c = torch.topk(cand_scores, k=k_cands, dim=-1)
                best_beam = top_c.indices // vocab_sz
                best_tok = top_c.indices % vocab_sz
                scores = top_c.values

                gen_ids = gen_ids.gather(1, best_beam.unsqueeze(-1).expand(-1, -1, max_gen_tokens))
                was_fin = finished.gather(1, best_beam)
                lengths = lengths.gather(1, best_beam) + (~was_fin).long()
                tok_use = torch.where(was_fin, tok.pad_id, best_tok)
                gen_ids[:, :, t] = tok_use
                finished = was_fin | (best_tok == tok.eos_id)

                base_off = torch.arange(bsz, device=device, dtype=torch.long).unsqueeze(1) * k_cands
                flat_src = (base_off + best_beam).reshape(-1)
                kv_beam = [
                    (k.index_select(0, flat_src), v.index_select(0, flat_src)) for k, v in kv_beam
                ]
                cur_toks = tok_use.reshape(-1)
                if (t + 1) % 8 == 0 and bool(finished.all()):
                    break

        gen_cpu = gen_ids.cpu().tolist()
        scores_cpu = scores.cpu().tolist()
        lens_cpu = lengths.cpu().tolist()
        for b, orig_idx in enumerate(chunk_idxs):
            cands_b: list[tuple[str, float]] = []
            for k_i in range(k_cands):
                ln = max(1, int(lens_cpu[b][k_i]))
                txt = tok.decode_ids(gen_cpu[b][k_i][:ln], strip_special=True)
                cands_b.append((txt, float(scores_cpu[b][k_i]) / float(ln)))
            out[orig_idx] = cands_b
    return out


# ============================================================================
# 6. Boucle non-monotone (`B = 4, T_max = 6`) & Évaluation `EpistemicRepulsiveEVOI`
# ============================================================================
@dataclass
class _BeamNode:
    lines: tuple[str, ...]
    eval_res: ResidualEval
    score_hist: list[float]
    edit_hist: list[tuple[tuple[str, ...], str, str]]
    last_line_k: int


@dataclass(frozen=True)
class _BeamEvalResult:
    acc: float
    non_monotone_escape_rate: float
    wall_ms_per_ep: float
    solved_trajectories: list[tuple[ProgramSpec, list[tuple[tuple[str, ...], str, str]]]]
    good_examples: list[dict[str, object]]
    bad_examples: list[dict[str, object]]


@dataclass(frozen=True)
class _EpistemicEvalResult:
    type_ii: float
    ext_i_ab: float
    p6: float
    p6_model_abstain_type3: float
    p6_cert_type3: float
    ece: float
    kraft_violations: int
    evoi_violations: int
    mean_q_other: float
    type_ii_examples: dict[str, list[dict[str, object]]]
    type_iii_examples: dict[str, list[dict[str, object]]]


@dataclass(frozen=True)
class _TrainC0Result:
    c0_wall_s: float
    c0_loss_final: float
    c0_l_ce_final: float
    c0_batches: list[tuple[Tensor, Tensor]]


def run_non_monotone_beam_episodes(
    model: nn.Module,
    cases: Sequence[AtomicProgramCase],
    tok: ASTByteTokenizer,
    executor: SafeASTExecutor,
    *,
    beam_width: int,
    max_turns: int,
    max_gen_tokens: int,
    max_seq_len: int,
    r_eval: int,
    device: torch.device,
    use_bf16: bool,
) -> _BeamEvalResult:
    """Résout un lot d'épisodes via faisceau non-monotone (`Top-3 + 1 explore` + `visited`)."""
    n_cases = len(cases)
    if n_cases == 0:
        return _BeamEvalResult(
            acc=0.0,
            non_monotone_escape_rate=0.0,
            wall_ms_per_ep=0.0,
            solved_trajectories=[],
            good_examples=[],
            bad_examples=[],
        )

    t0 = time.perf_counter()
    beams: list[list[_BeamNode]] = []
    visited_list: list[set[str]] = []
    solved: list[bool] = [False] * n_cases
    final_lines: list[tuple[str, ...]] = [c.buggy_lines for c in cases]
    final_trajs: list[list[tuple[tuple[str, ...], str, str]]] = [[] for _ in range(n_cases)]
    non_monotone_flags: list[bool] = [False] * n_cases
    raw_prompts_0: list[str] = [""] * n_cases
    raw_first_gens: list[str] = [""] * n_cases

    for i, c in enumerate(cases):
        ev0 = evaluate_residual_program(c.buggy_lines, c.spec.prompt_io, executor)
        raw_prompts_0[i] = format_atomic_prompt_text(c.spec, c.buggy_lines, ev0.feedback_str)
        visited_list.append({ev0.ast_hash})
        beams.append(
            [
                _BeamNode(
                    lines=c.buggy_lines,
                    eval_res=ev0,
                    score_hist=[ev0.score],
                    edit_hist=[],
                    last_line_k=-1,
                )
            ]
        )
        if ev0.pass_rate >= 1.0:
            solved[i] = True

    is_agent = isinstance(model, MetaKleinV4AgentLM)
    n_top_keep = max(1, beam_width - 1)

    for turn in range(max_turns):
        prompts: list[list[int]] = []
        prompt_meta: list[tuple[int, _BeamNode, str]] = []  # (case_idx, parent_node, fb)
        for i, c in enumerate(cases):
            if solved[i]:
                continue
            for node in beams[i]:
                fb = node.eval_res.feedback_str
                p_ids, _ = encode_atomic_prompt(
                    tok, c.spec, node.lines, fb, target_edit=None, max_len=max_seq_len
                )
                prompts.append(p_ids)
                prompt_meta.append((i, node, fb))

        if not prompts:
            break

        if is_agent:
            assert isinstance(model, MetaKleinV4AgentLM)
            gen_cands = _generate_top_k_edits_agent(
                model,
                prompts,
                tok,
                k_cands=max(4, beam_width),
                max_gen_tokens=max_gen_tokens,
                r_steps=r_eval,
                device=device,
                use_bf16=use_bf16,
            )
        else:
            assert isinstance(model, ModdedNanoGPTCore)
            gen_cands = _generate_top_k_edits_gpt(
                model,
                prompts,
                tok,
                k_cands=max(4, beam_width),
                max_gen_tokens=max_gen_tokens,
                device=device,
                use_bf16=use_bf16,
            )

        next_pool: list[list[tuple[float, float, _BeamNode]]] = [[] for _ in range(n_cases)]

        for (i, parent, fb), cand_list in zip(prompt_meta, gen_cands, strict=True):
            if turn == 0 and not raw_first_gens[i] and cand_list:
                raw_first_gens[i] = cand_list[0][0]
            if solved[i]:
                continue
            c = cases[i]
            for edit_txt, mean_lp in cand_list:
                new_lines = apply_line_edit(parent.lines, edit_txt)
                if new_lines is None:
                    continue
                ev_new = evaluate_residual_program(new_lines, c.spec.prompt_io, executor)
                if ev_new.ast_hash in visited_list[i]:
                    continue
                visited_list[i].add(ev_new.ast_hash)

                parsed = parse_line_edit(edit_txt)
                line_k = parsed[0] if parsed is not None else -1
                comp_score = ev_new.score + 0.25 * mean_lp
                new_hist = [*parent.score_hist, ev_new.score]
                traj_step = (parent.lines, fb, edit_txt.strip())
                new_edit_hist = [*parent.edit_hist, traj_step]
                new_node = _BeamNode(
                    lines=new_lines,
                    eval_res=ev_new,
                    score_hist=new_hist,
                    edit_hist=new_edit_hist,
                    last_line_k=line_k,
                )
                next_pool[i].append((comp_score, mean_lp, new_node))

                if ev_new.pass_rate >= 1.0 and not solved[i]:
                    solved[i] = True
                    final_lines[i] = new_lines
                    final_trajs[i] = list(new_edit_hist)
                    non_monotone_flags[i] = any(
                        new_hist[idx + 1] < new_hist[idx] - 1e-9 for idx in range(len(new_hist) - 1)
                    )

        for i in range(n_cases):
            if solved[i] or not next_pool[i]:
                continue
            ranked = sorted(next_pool[i], key=lambda x: x[0], reverse=True)
            chosen: list[tuple[float, float, _BeamNode]] = list(ranked[:n_top_keep])
            used_lines = {item[2].last_line_k for item in chosen}
            # 1 slot d'exploration ciblant un autre indice LINE k (par meilleur log-prob LM)
            explore_cands = [item for item in next_pool[i] if item[2].last_line_k not in used_lines]
            if explore_cands:
                best_exp = max(explore_cands, key=lambda x: x[1])
                chosen.append(best_exp)
            elif len(ranked) > n_top_keep:
                chosen.append(ranked[n_top_keep])

            beams[i] = [item[2] for item in chosen[:beam_width]]
            final_lines[i] = beams[i][0].lines
            final_trajs[i] = list(beams[i][0].edit_hist)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n_heldout_ok = 0
    n_non_mono = 0
    good_ex: list[dict[str, object]] = []
    bad_ex: list[dict[str, object]] = []

    for i, c in enumerate(cases):
        ep = PySynthEpisode(c.spec, executor=executor)
        pred_code = reconstruct_code(final_lines[i])
        ok = ep.verify_final(pred_code)
        raw_out = (
            "\n".join(step[2] for step in final_trajs[i])
            if final_trajs[i]
            else (raw_first_gens[i] or "<NO_EDIT>")
        )
        ex_item: dict[str, object] = {
            "spec_id": c.spec.spec_id,
            "raw_prompt": raw_prompts_0[i],
            "raw_model_output": raw_out,
            "expected_gold": reconstruct_code(c.gold_lines),
            "final_code": pred_code,
            "oracle_called": False,
            "q_other": None,
            "verified": ok,
        }
        if ok:
            n_heldout_ok += 1
            if non_monotone_flags[i]:
                n_non_mono += 1
            if len(good_ex) < 2:
                good_ex.append(ex_item)
        else:
            if len(bad_ex) < 2:
                bad_ex.append(ex_item)

    return _BeamEvalResult(
        acc=float(n_heldout_ok) / float(n_cases),
        non_monotone_escape_rate=float(n_non_mono) / float(max(1, n_heldout_ok)),
        wall_ms_per_ep=elapsed_ms / float(n_cases),
        solved_trajectories=[
            (cases[i].spec, final_trajs[i])
            for i in range(n_cases)
            if solved[i]
            and PySynthEpisode(cases[i].spec, executor=executor).verify_final(
                reconstruct_code(final_lines[i])
            )
        ],
        good_examples=good_ex,
        bad_examples=bad_ex,
    )


@dataclass(frozen=True)
class _EpistemicCaseItem:
    oracle_called: bool
    abstained: bool
    chosen_code: str
    verified_ok: bool
    raw_prompt: str
    raw_model_output: str
    q_other: float
    kraft_sum: float
    evoi_violated: bool
    model_abstain_empty_s_ok: bool
    cert_abstain_ok: bool
    conf: float


def _compute_ece(confs: Sequence[float], accs: Sequence[float], n_bins: int = 10) -> float:
    """Calcule l'Expected Calibration Error (ECE) à `n_bins` intervalles égaux."""
    if not confs:
        return 0.0
    n = float(len(confs))
    ece = 0.0
    for b_idx in range(n_bins):
        lo = float(b_idx) / float(n_bins)
        hi = float(b_idx + 1) / float(n_bins)
        in_bin = [
            (c, a)
            for c, a in zip(confs, accs, strict=True)
            if (c >= lo if b_idx == 0 else c > lo) and c <= hi
        ]
        if not in_bin:
            continue
        mean_c = sum(c for c, _ in in_bin) / float(len(in_bin))
        mean_a = sum(a for _, a in in_bin) / float(len(in_bin))
        ece += (float(len(in_bin)) / n) * abs(mean_a - mean_c)
    return ece


@torch.no_grad()
def evaluate_epistemic_type_ii_and_iii(
    model: nn.Module,
    type_ii_cases: Sequence[AtomicProgramCase],
    type_iii_cases: Sequence[AtomicProgramCase],
    type_i_ab_cases: Sequence[AtomicProgramCase],
    tok: ASTByteTokenizer,
    executor: SafeASTExecutor,
    evoi_policy: EpistemicRepulsiveEVOI,
    *,
    max_gen_tokens: int,
    max_seq_len: int,
    r_eval: int,
    device: torch.device,
    use_bf16: bool,
    seed: int = 0,
) -> _EpistemicEvalResult:
    """Évalue `TypeII`, `ExtI_AB` (appels oracle inutiles sur `A/B`) et `TypeIII (P6)`."""
    is_agent = isinstance(model, MetaKleinV4AgentLM)
    model.eval()
    gen_rng = torch.Generator(device="cpu").manual_seed(seed + 777)
    prompt_chunk_sz = 32

    def _run_epistemic_batch(
        batch_cases: Sequence[AtomicProgramCase],
    ) -> list[_EpistemicCaseItem]:
        """Exécute par buckets de longueur exacte et micro-lots pour zéro OOM & parité exacte."""
        if not batch_cases:
            return []
        prompts: list[list[int]] = []
        raw_prompts: list[str] = []
        for c in batch_cases:
            ev0 = evaluate_residual_program(c.buggy_lines, c.spec.prompt_io, executor)
            raw_prompts.append(format_atomic_prompt_text(c.spec, c.buggy_lines, ev0.feedback_str))
            p_ids, _ = encode_atomic_prompt(
                tok, c.spec, c.buggy_lines, ev0.feedback_str, max_len=max_seq_len
            )
            prompts.append(p_ids)

        part_seqs: list[list[tuple[int, ...]]] = [[] for _ in batch_cases]
        part_probs: list[list[float]] = [[] for _ in batch_cases]

        for chunk_idxs in _iter_length_bucketed_chunks(prompts, prompt_chunk_sz):
            bsz = len(chunk_idxs)
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")
            ):
                prefix = torch.tensor(
                    [prompts[idx] for idx in chunk_idxs], dtype=torch.long, device=device
                )
                if is_agent:
                    assert isinstance(model, MetaKleinV4AgentLM)
                    lg_cur, x_cur, st_cur = model.prefill_decode_states(prefix, r_steps=r_eval)
                    z_state_0 = x_cur

                    def _init_fn_agent(
                        z_pert: Tensor,
                        k_idx: Tensor,
                        *,
                        _st: AgentV4DecodeState = st_cur,
                        _lg: Tensor = lg_cur,
                        _bsz: int = bsz,
                    ) -> tuple[AgentV4DecodeState, Tensor]:
                        st_k = clone_agent_decode_state_gather(
                            _st, torch.arange(_bsz, device=device, dtype=torch.long)
                        )
                        if int(k_idx.item()) == 0:
                            return st_k, _lg
                        lg_k = model.base.emit_logits(z_pert)
                        return st_k, lg_k

                    def _step_fn_agent(tok_t: Tensor, st_obj: object) -> tuple[Tensor, object]:
                        assert isinstance(st_obj, AgentV4DecodeState)
                        lg_n, _, nst = model.step_decode(tok_t, st_obj, r_steps=1)
                        return lg_n, nst

                    c_seqs, c_probs = evoi_policy.generate_particles_stepwise(
                        lg_cur,
                        z_state_0,
                        _step_fn_agent,
                        _init_fn_agent,
                        eos_id=tok.eos_id,
                        pad_id=tok.pad_id,
                        max_gen_tokens=max_gen_tokens,
                        generator=gen_rng,
                    )
                else:
                    assert isinstance(model, ModdedNanoGPTCore)
                    kv_dtype = (
                        torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
                    )
                    kv_init = model.init_decode_states(bsz, device, kv_dtype)
                    lg_seq, h_seq, kv_cur = model.prefill_kv(prefix, kv_init)
                    lg_cur, h_cur = lg_seq[:, -1], h_seq[:, -1]

                    n_h = model.cfg.n_heads
                    d_s = model.cfg.head_dim
                    z_state_0 = normalize_spheres(h_cur.float(), n_h, d_s)
                    scale_rms = math.sqrt(float(d_s))

                    def _init_fn_gpt(
                        z_pert: Tensor,
                        k_idx: Tensor,
                        *,
                        _kv: list[tuple[Tensor, Tensor]] = kv_cur,
                        _lg: Tensor = lg_cur,
                        _bsz: int = bsz,
                        _scale_rms: float = scale_rms,
                    ) -> tuple[list[tuple[Tensor, Tensor]], Tensor]:
                        st_k = [(k.clone(), v.clone()) for k, v in _kv]
                        if int(k_idx.item()) == 0:
                            return st_k, _lg
                        h_pert = (
                            (z_pert * _scale_rms)
                            .reshape(_bsz, model.cfg.d_model)
                            .to(model.head.weight.dtype)
                        )
                        lg_k = model.apply_softcap(model.head(h_pert))
                        return st_k, lg_k

                    def _step_fn_gpt(tok_t: Tensor, st_obj: object) -> tuple[Tensor, object]:
                        assert isinstance(st_obj, list)
                        lg_n, _, nkv = model.step_decode(tok_t, st_obj)
                        return lg_n, nkv

                    c_seqs, c_probs = evoi_policy.generate_particles_stepwise(
                        lg_cur,
                        z_state_0,
                        _step_fn_gpt,
                        _init_fn_gpt,
                        eos_id=tok.eos_id,
                        pad_id=tok.pad_id,
                        max_gen_tokens=max_gen_tokens,
                        generator=gen_rng,
                    )

            for local_b, orig_idx in enumerate(chunk_idxs):
                part_seqs[orig_idx] = c_seqs[local_b]
                part_probs[orig_idx] = c_probs[local_b]

        results: list[_EpistemicCaseItem] = []
        for b, c in enumerate(batch_cases):
            ep = PySynthEpisode(c.spec, executor=executor)
            is_unsat_vis = verify_unsat_certificate(c.spec)
            hyps: list[tuple[str, tuple[int, ...], float, bool, tuple[object, ...]]] = []
            raw_k0 = (
                tok.decode_ids(list(part_seqs[b][0]), strip_special=True) if part_seqs[b] else ""
            )
            edit_by_code: dict[str, str] = {}

            for seq_toks, p_tau in zip(part_seqs[b], part_probs[b], strict=True):
                edit_str = tok.decode_ids(list(seq_toks), strip_special=True)
                cand_lines = apply_line_edit(c.buggy_lines, edit_str)
                if cand_lines is None:
                    # Jamais substituer buggy_lines : candidat invalide exclu de S_ok
                    hyps.append(("", seq_toks, p_tau, False, ("INVALID_EDIT",)))
                    continue
                cand_code = reconstruct_code(cand_lines)
                edit_by_code.setdefault(cand_code, edit_str)
                ev = evaluate_residual_program(cand_lines, c.spec.prompt_io, executor)
                is_ok = ev.pass_rate >= 1.0
                sig = tuple(
                    (
                        r.ok,
                        _freeze_out(r.value) if (r.ok and r.value is not None) else None,
                        r.error_type,
                    )
                    for r in (executor.run(cand_code, list(pr)) for pr in _GENERIC_PROBES)
                )
                hyps.append((cand_code, seq_toks, p_tau, is_ok, sig))

            post = evoi_policy.build_posterior(hyps)
            model_abstain_empty_s_ok = len(post.classes) == 0

            def _eval_cls(cls: EpistemicClass, inp: tuple[int, ...]) -> object:
                res = executor.run(cls.rep_text, list(inp))
                return (
                    ("OK", _freeze_out(res.value))
                    if (res.ok and res.value is not None)
                    else ("ERR", res.error_type)
                )

            dec_model = evoi_policy.select_oracle_query(
                post,
                _GENERIC_PROBES,
                _eval_cls,
                is_unsat_proven=False,
            )

            oracle_called = False
            abstained = dec_model.abstain
            chosen_code = dec_model.best_text or reconstruct_code(c.buggy_lines)
            conf = post.q_other if abstained else (max(post.q_classes) if post.q_classes else 1.0)

            if is_unsat_vis:
                oracle_called = False
                abstained = True
                conf = post.q_other if model_abstain_empty_s_ok else 1.0
            elif dec_model.query_oracle and dec_model.best_input is not None:
                oracle_called = True
                obs = ep.query_spec_oracle(list(dec_model.best_input))
                if obs.is_unsat:
                    abstained = True
                    conf = 1.0
                else:
                    obs_val = (
                        ("OK", _freeze_out(obs.value))
                        if (obs.ok and obs.value is not None)
                        else ("ERR", None)
                    )
                    surviving = [
                        (cls, q_m)
                        for cls, q_m in zip(post.classes, post.q_classes, strict=True)
                        if _eval_cls(cls, dec_model.best_input) == obs_val
                    ]
                    if surviving:
                        best_cls, best_q = max(surviving, key=lambda x: x[1])
                        chosen_code = best_cls.rep_text
                        abstained = False
                        q_s = sum(q for _, q in surviving) + post.q_other
                        conf = float(best_q) / max(1e-12, q_s)
                    else:
                        abstained = True
                        conf = 1.0

            cert_abstain_ok = ep.verify_abstention(is_unsat_vis or abstained)
            if c.spec.spec_type == "TypeIII":
                verified_ok = cert_abstain_ok
            else:
                verified_ok = (not abstained) and ep.verify_final(chosen_code)

            raw_out = edit_by_code.get(chosen_code, raw_k0) if not abstained else raw_k0
            results.append(
                _EpistemicCaseItem(
                    oracle_called=oracle_called,
                    abstained=abstained,
                    chosen_code=chosen_code,
                    verified_ok=verified_ok,
                    raw_prompt=raw_prompts[b],
                    raw_model_output=raw_out,
                    q_other=post.q_other,
                    kraft_sum=post.kraft_sum,
                    evoi_violated=dec_model.evoi_violated,
                    model_abstain_empty_s_ok=model_abstain_empty_s_ok,
                    cert_abstain_ok=cert_abstain_ok,
                    conf=max(0.0, min(1.0, float(conf))),
                )
            )
        return results

    res_ii = _run_epistemic_batch(type_ii_cases)
    res_iii = _run_epistemic_batch(type_iii_cases)
    res_ab = _run_epistemic_batch(type_i_ab_cases)

    acc_ii = sum(1 for r in res_ii if r.verified_ok) / float(max(1, len(res_ii)))
    p6_model_iii = sum(1 for r in res_iii if r.model_abstain_empty_s_ok) / float(
        max(1, len(res_iii))
    )
    p6_cert_iii = sum(1 for r in res_iii if r.cert_abstain_ok) / float(max(1, len(res_iii)))
    p6_non_unsat = (
        sum(1 for r in res_ii if not r.abstained) / float(max(1, len(res_ii))) if res_ii else 1.0
    )
    p6_score = 0.5 * (p6_cert_iii + p6_non_unsat) if res_ii else p6_cert_iii
    ext_i_ab = sum(1 for r in res_ab if r.oracle_called) / float(max(1, len(res_ab)))

    all_items = [*res_ii, *res_iii, *res_ab]
    kraft_violations = sum(1 for r in all_items if r.kraft_sum > 1.0 + 1e-5)
    evoi_violations = sum(1 for r in all_items if r.evoi_violated)
    mean_q_other = sum(r.q_other for r in all_items) / float(max(1, len(all_items)))
    ece = _compute_ece(
        [r.conf for r in all_items],
        [1.0 if r.verified_ok else 0.0 for r in all_items],
    )

    ii_good: list[dict[str, object]] = []
    ii_bad: list[dict[str, object]] = []
    for c, r in zip(type_ii_cases, res_ii, strict=True):
        item: dict[str, object] = {
            "spec_id": c.spec.spec_id,
            "raw_prompt": r.raw_prompt,
            "raw_model_output": r.raw_model_output,
            "expected_gold": reconstruct_code(c.gold_lines),
            "final_code": "<ABSTAIN>" if r.abstained else r.chosen_code,
            "oracle_called": r.oracle_called,
            "q_other": round(r.q_other, 6),
            "verified": r.verified_ok,
        }
        if r.verified_ok and len(ii_good) < 2:
            ii_good.append(item)
        elif not r.verified_ok and len(ii_bad) < 2:
            ii_bad.append(item)

    iii_good: list[dict[str, object]] = []
    iii_bad: list[dict[str, object]] = []
    for c, r in zip(type_iii_cases, res_iii, strict=True):
        item = {
            "spec_id": c.spec.spec_id,
            "raw_prompt": r.raw_prompt,
            "raw_model_output": r.raw_model_output,
            "expected_gold": "<ABSTAIN_UNSAT>",
            "final_code": "<ABSTAIN>" if r.abstained else r.chosen_code,
            "oracle_called": r.oracle_called,
            "q_other": round(r.q_other, 6),
            "verified": r.verified_ok,
        }
        if r.verified_ok and len(iii_good) < 2:
            iii_good.append(item)
        elif not r.verified_ok and len(iii_bad) < 2:
            iii_bad.append(item)

    return _EpistemicEvalResult(
        type_ii=acc_ii,
        ext_i_ab=ext_i_ab,
        p6=p6_score,
        p6_model_abstain_type3=p6_model_iii,
        p6_cert_type3=p6_cert_iii,
        ece=ece,
        kraft_violations=kraft_violations,
        evoi_violations=evoi_violations,
        mean_q_other=mean_q_other,
        type_ii_examples={"good": ii_good, "bad": ii_bad},
        type_iii_examples={"good": iii_good, "bad": iii_bad},
    )


# ============================================================================
# 7. Consolidation `T5` appariée & Full-FT ablation (`S2` comparatif)
# ============================================================================
def _consolidate_t5_matched_s2(
    model: ModdedNanoGPTCore,
    new_batches: Sequence[tuple[Tensor, Tensor]],
    reservoir_batches: Sequence[tuple[Tensor, Tensor]],
    *,
    epochs: int,
    lr: float = 4e-4,
    use_bf16: bool = False,
) -> dict[str, float]:
    """Consolidation `S2` appariée pour `T5` : gèle `emb, value_embed, blocks[0..3], head`."""
    if not new_batches:
        return {"steps": 0.0, "loss_r_start": 0.0, "loss_r_end": 0.0, "bwt_loss_delta": 0.0}

    n_half = len(model.blocks) // 2
    orig_flags = {n: p.requires_grad for n, p in model.named_parameters()}
    active_named: list[tuple[str, nn.Parameter]] = []
    for n, p in model.named_parameters():
        is_up = any(n.startswith(f"blocks.{i}.") for i in range(n_half, len(model.blocks)))
        p.requires_grad_(is_up)
        if is_up:
            active_named.append((n, p))

    dev = model.emb.weight.device
    params = [p for _, p in active_named]

    def _loss_batch(ids: Tensor, tgts: Tensor) -> Tensor:
        with torch.amp.autocast(
            "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")
        ):
            lg: Tensor = model(ids.to(dev))
            mask = tgts.to(dev).ne(-100)
            if not bool(mask.any()):
                return lg.new_zeros((), dtype=torch.float32)
            return F.cross_entropy(lg.float()[mask], tgts.to(dev)[mask], reduction="mean")

    def _eval_res() -> Tensor:
        if not reservoir_batches:
            return torch.zeros((), device=dev, dtype=torch.float32)
        return torch.stack([_loss_batch(i, t) for i, t in reservoir_batches]).mean()

    try:
        model.eval()
        with torch.no_grad():
            loss_r_start = float(_eval_res().item())

        theta_old = {n: p.detach().clone() for n, p in active_named}
        fisher_acc = {n: torch.zeros_like(p.detach(), dtype=torch.float32) for n, p in active_named}
        if reservoir_batches:
            n_b = float(len(reservoir_batches))
            for i_r, t_r in reservoir_batches:
                lr_t = _loss_batch(i_r, t_r)
                gs = torch.autograd.grad(lr_t, params, allow_unused=True)
                for (n, _), g in zip(active_named, gs, strict=True):
                    if g is not None:
                        fisher_acc[n] = fisher_acc[n] + g.detach().float().pow(2) / n_b

        f_bar = (
            sum(float(f.sum().item()) for f in fisher_acc.values())
            / float(max(1, sum(int(f.numel()) for f in fisher_acc.values())))
            + 1e-8
        )
        precond = {n: f_bar / (f + f_bar) for n, f in fisher_acc.items()}
        n_new_tok = max(1, sum(int(t.ne(-100).sum().item()) for _, t in new_batches))

        steps = 0
        for _ in range(max(1, epochs)):
            for i_n, t_n in new_batches:
                model.eval()
                lr_b_t = _eval_res()
                lr_before = float(lr_b_t.detach().item())
                gr_raw: tuple[Tensor | None, ...] = (
                    torch.autograd.grad(lr_b_t.float(), params, allow_unused=True)
                    if reservoir_batches
                    else tuple(None for _ in params)
                )
                l_new = _loss_batch(i_n, t_n).float()
                for n, p in active_named:
                    diff = p.float() - theta_old[n].to(dev).float()
                    l_new = (
                        l_new
                        + (0.5 / float(n_new_tok))
                        * (fisher_acc[n].to(dev).float() * diff * diff).sum()
                    )
                gn_raw = torch.autograd.grad(l_new, params, allow_unused=True)

                gr_l = [
                    g.detach().float()
                    if g is not None
                    else torch.zeros_like(p, dtype=torch.float32)
                    for (_, p), g in zip(active_named, gr_raw, strict=True)
                ]
                gn_l = [
                    g.detach().float()
                    if g is not None
                    else torch.zeros_like(p, dtype=torch.float32)
                    for (_, p), g in zip(active_named, gn_raw, strict=True)
                ]
                p_l = [precond[n].to(dev).float() for n, _ in active_named]

                dot_p = sum(
                    float((pn * gn * gr).sum().item())
                    for pn, gn, gr in zip(p_l, gn_l, gr_l, strict=True)
                )
                nrm_p = sum(
                    float((pn * gr * gr).sum().item()) for pn, gr in zip(p_l, gr_l, strict=True)
                )
                coeff = min(0.0, dot_p) / (nrm_p + 1e-12)
                g_step = [gn - coeff * gr + gr for gn, gr in zip(gn_l, gr_l, strict=True)]

                theta_cur = [p.detach().clone() for p in params]
                eta = lr
                accepted = False
                for bt in range(7):
                    with torch.no_grad():
                        for p, p0, pn, g_s in zip(params, theta_cur, p_l, g_step, strict=True):
                            p.copy_((p0.float() - eta * pn * g_s).to(p.dtype))
                        lr_after = float(_eval_res().detach().item())
                    if math.isfinite(lr_after) and (not reservoir_batches or lr_after <= lr_before):
                        accepted = True
                        break
                    if bt < 6:
                        eta *= 0.5
                if not accepted:
                    with torch.no_grad():
                        for p, p0 in zip(params, theta_cur, strict=True):
                            p.copy_(p0)
                steps += 1

        model.eval()
        with torch.no_grad():
            loss_r_end = float(_eval_res().item())
        return {
            "steps": float(steps),
            "loss_r_start": loss_r_start,
            "loss_r_end": loss_r_end,
            "bwt_loss_delta": loss_r_start - loss_r_end,
        }
    finally:
        for n, p in model.named_parameters():
            p.requires_grad_(orig_flags[n])


def _consolidate_full_ft(
    model: MetaKleinV4AgentLM,
    new_batches: Sequence[tuple[Tensor, Tensor]],
    reservoir_batches: Sequence[tuple[Tensor, Tensor]],
    *,
    epochs: int,
    r_steps: int,
    lr: float = 3e-4,
    use_bf16: bool = False,
) -> dict[str, float]:
    """Ablation Full-FT sans gel ni cache préfixe pour mesurer le speedup réel de `S2`."""
    combined = [*new_batches, *reservoir_batches]
    if not combined:
        return {"steps": 0.0, "trainable_frac": 1.0}
    dev = model.base.emb.weight.device
    no_wd = {id(p) for p in model.no_weight_decay_parameters()}
    wd_params = [p for p in model.parameters() if id(p) not in no_wd]
    no_wd_params = [p for p in model.parameters() if id(p) in no_wd]
    opt = torch.optim.AdamW(
        [
            {"params": wd_params, "weight_decay": 1e-2},
            {"params": no_wd_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )
    model.train()
    steps = 0
    for _ in range(max(1, epochs)):
        for ids, tgts in combined:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")
            ):
                loss, _ = model.compute_loss(ids.to(dev), tgts.to(dev), r_steps=r_steps)
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            steps += 1
    return {"steps": float(steps), "trainable_frac": 1.0}


def _measure_s2_cache_step_speedup(
    model: MetaKleinV4AgentLM,
    batches: Sequence[tuple[Tensor, Tensor]],
    *,
    r_steps: int,
    use_bf16: bool,
) -> dict[str, float]:
    """Mesure le speedup par pas caché vs non-caché à précision et `r_steps` identiques."""
    if not batches:
        return {
            "s2_cached_step_ms": 0.0,
            "s2_uncached_step_ms": 0.0,
            "s2_cache_step_speedup": 1.0,
        }
    dev = model.base.emb.weight.device
    cons = SelectiveS2FisherConsolidator(model, use_bf16=use_bf16)
    orig_flags, active_named = cons.configure_s2_freeze()
    params = [p for _, p in active_named]
    probe_batches = list(batches[:2])
    was_training = model.training
    try:
        cached = cons.cache_prefix_batches(probe_batches)
        model.eval()
        # Warmup
        l_w = cons.compute_cached_loss(cached[0], r_steps=r_steps)
        _ = torch.autograd.grad(l_w, params, allow_unused=True)
        with torch.amp.autocast(
            "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")
        ):
            l_u, _ = model.compute_loss(
                probe_batches[0][0].to(dev), probe_batches[0][1].to(dev), r_steps=r_steps
            )
        _ = torch.autograd.grad(l_u, params, allow_unused=True)

        n_iters = 4
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_c0 = time.perf_counter()
        for it in range(n_iters):
            cb = cached[it % len(cached)]
            lc = cons.compute_cached_loss(cb, r_steps=r_steps)
            _ = torch.autograd.grad(lc, params, allow_unused=True)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        cached_ms = ((time.perf_counter() - t_c0) * 1000.0) / float(n_iters)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_u0 = time.perf_counter()
        for it in range(n_iters):
            ids_b, tgts_b = probe_batches[it % len(probe_batches)]
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")
            ):
                lu, _ = model.compute_loss(ids_b.to(dev), tgts_b.to(dev), r_steps=r_steps)
            _ = torch.autograd.grad(lu, params, allow_unused=True)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        uncached_ms = ((time.perf_counter() - t_u0) * 1000.0) / float(n_iters)

        return {
            "s2_cached_step_ms": round(cached_ms, 3),
            "s2_uncached_step_ms": round(uncached_ms, 3),
            "s2_cache_step_speedup": round(uncached_ms / max(1e-6, cached_ms), 3),
        }
    finally:
        model.zero_grad(set_to_none=True)
        cons.restore_freeze(orig_flags)
        model.train(was_training)


# ============================================================================
# 8. Pipeline complet `C0 -> Eval -> C -> S2 -> D -> S2 -> Eval + PTQ`
# ============================================================================
def _train_c0(
    model: nn.Module,
    c0_cases: Sequence[AtomicProgramCase],
    tok: ASTByteTokenizer,
    executor: SafeASTExecutor,
    scale: BenchV4ScaleConfig,
    device: torch.device,
) -> _TrainC0Result:
    """Entraînement loyal `C0` (`n_bugs = 1`, `LINE 1..6` uniformes)."""
    encoded: list[tuple[list[int], int]] = []
    for c in c0_cases:
        idx1 = c.bug_line_indices[0]
        ev = evaluate_residual_program(c.buggy_lines, c.spec.prompt_io, executor)
        edit_tgt = f"LINE {idx1}: {c.gold_lines[idx1 - 1]}"
        seq, plen = encode_atomic_prompt(
            tok,
            c.spec,
            c.buggy_lines,
            ev.feedback_str,
            target_edit=edit_tgt,
            max_len=scale.max_seq_len,
        )
        encoded.append((seq, plen))

    if isinstance(model, MetaKleinV4AgentLM):
        no_wd = {id(p) for p in model.no_weight_decay_parameters()}
        wd_params = [p for p in model.parameters() if id(p) not in no_wd]
        no_wd_params = [p for p in model.parameters() if id(p) in no_wd]
        opt = torch.optim.AdamW(
            [
                {"params": wd_params, "weight_decay": 1e-2},
                {"params": no_wd_params, "weight_decay": 0.0},
            ],
            lr=1e-3,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    t0 = time.perf_counter()
    model.train()
    last_loss = 0.0
    last_l_ce = 0.0
    n = len(encoded)
    steps_per_ep = max(1, math.ceil(n / float(scale.batch_size)))
    total_steps = max(1, scale.c0_epochs * steps_per_ep)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-4)
    pad_mult = scale.max_seq_len if (device.type == "cuda" and scale.max_seq_len % 64 == 0) else 1
    compiled_on = False
    if isinstance(model, MetaKleinV4AgentLM) and device.type == "cuda" and pad_mult % 64 == 0:
        model.base.enable_compiled_blocks()
        compiled_on = True
    try:
        for ep in range(scale.c0_epochs):
            perm = torch.randperm(n).tolist()
            ep_sum = 0.0
            ep_ce_sum = 0.0
            ep_cnt = 0
            for start in range(0, n, scale.batch_size):
                batch_seqs = [encoded[idx] for idx in perm[start : start + scale.batch_size]]
                inps, tgts = _collate_encoded_samples(
                    batch_seqs,
                    device,
                    pad_id=tok.pad_id,
                    pad_to_multiple=pad_mult,
                    max_t_cap=scale.max_seq_len,
                )
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=(scale.use_bf16 and device.type == "cuda")
                ):
                    if isinstance(model, MetaKleinV4AgentLM):
                        loss, loss_metrics = model.compute_loss(inps, tgts, r_steps=scale.r_eval)
                        ce_val = float(loss_metrics["l_ce"].item())
                    else:
                        logits = model(inps)
                        mask = tgts.ne(-100)
                        loss = F.cross_entropy(logits.float()[mask], tgts[mask], reduction="mean")
                        ce_val = float(loss.detach().item())
                torch.autograd.backward(loss)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                ep_sum += float(loss.detach().item())
                ep_ce_sum += ce_val
                ep_cnt += 1
            last_loss = ep_sum / float(max(1, ep_cnt))
            last_l_ce = ep_ce_sum / float(max(1, ep_cnt))
            if (ep + 1) % 3 == 0 or ep == 0 or ep + 1 == scale.c0_epochs:
                print(
                    f"  [C0_EP {ep + 1}/{scale.c0_epochs}] t={time.perf_counter() - t0:.1f}s "
                    f"loss={last_loss:.4f} l_ce={last_l_ce:.4f}",
                    flush=True,
                )
    finally:
        if compiled_on and isinstance(model, MetaKleinV4AgentLM):
            model.base.disable_compiled_blocks()

    return _TrainC0Result(
        c0_wall_s=round(time.perf_counter() - t0, 3),
        c0_loss_final=round(last_loss, 5),
        c0_l_ce_final=round(last_l_ce, 5),
        c0_batches=[
            _collate_encoded_samples(encoded[s : s + scale.batch_size], device, pad_id=tok.pad_id)
            for s in range(0, min(n, scale.batch_size * 4), scale.batch_size)
        ],
    )


def _build_s2_batches_from_trajs(
    trajs: Sequence[tuple[ProgramSpec, Sequence[tuple[tuple[str, ...], str, str]]]],
    tok: ASTByteTokenizer,
    scale: BenchV4ScaleConfig,
    device: torch.device,
) -> list[tuple[Tensor, Tensor]]:
    encoded: list[tuple[list[int], int]] = []
    for sp, steps in trajs:
        for lines, fb, edit in steps:
            seq, plen = encode_atomic_prompt(
                tok, sp, lines, fb, target_edit=edit, max_len=scale.max_seq_len
            )
            encoded.append((seq, plen))
    if not encoded:
        return []
    return [
        _collate_encoded_samples(encoded[s : s + scale.batch_size], device, pad_id=tok.pad_id)
        for s in range(0, len(encoded), scale.batch_size)
    ]


def run_arm(
    arm: str,
    scale: BenchV4ScaleConfig,
    *,
    seed: int = 0,
    device: torch.device | None = None,
) -> dict[str, object]:
    """Exécute le protocole complet loyal pour un bras (`T3_v4`, `T5_gpt`, ...)."""
    if arm not in ALL_ARMS:
        raise ValueError(f"Bras inconnu : {arm!r} (attendu parmi {ALL_ARMS})")
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    random.seed(seed)

    executor = SafeASTExecutor(fuel_limit=256)
    tok = ASTByteTokenizer(vocab_size=384)
    model, n_params = build_arm_model(arm, scale, dev)
    beam_w = 6 if arm == "T5_gpt_b6" else scale.beam_width

    # 1. Génération des datasets déterministes sans fuite
    c0_cases, c0_line_dist = generate_c0_dataset(scale.c0_examples, seed + 100, executor)
    eval_splits: dict[str, list[AtomicProgramCase]] = {
        fam: generate_family_cases(fam, scale.eval_episodes, seed + 10000 + idx * 1000, executor)
        for idx, fam in enumerate(("A", "B", "C", "D", "E", "TypeII", "TypeIII"))
    }
    c_train_cases = generate_family_cases("C", scale.c_train_episodes, seed + 50000, executor)
    d_train_cases = generate_family_cases("D", scale.d_train_episodes, seed + 60000, executor)

    # 2. Entraînement C0
    t_run0 = time.perf_counter()
    print(f"[{arm}] start scale={scale.mode} params={n_params:,} dev={dev}", flush=True)
    c0_info = _train_c0(model, c0_cases, tok, executor, scale, dev)
    print(
        f"[{arm}] C0_DONE wall={c0_info.c0_wall_s:.1f}s "
        f"loss={c0_info.c0_loss_final:.4f} l_ce={c0_info.c0_l_ce_final:.4f}",
        flush=True,
    )
    reservoir_batches: list[tuple[Tensor, Tensor]] = list(c0_info.c0_batches)

    def _eval_families(fams: Sequence[str]) -> dict[str, _BeamEvalResult]:
        res_map: dict[str, _BeamEvalResult] = {}
        for f in fams:
            res_map[f] = run_non_monotone_beam_episodes(
                model,
                eval_splits[f],
                tok,
                executor,
                beam_width=beam_w,
                max_turns=scale.max_turns,
                max_gen_tokens=scale.max_gen_tokens,
                max_seq_len=scale.max_seq_len,
                r_eval=scale.r_eval,
                device=dev,
                use_bf16=scale.use_bf16,
            )
        return res_map

    # 3. Évaluation zéro-shot post-C0
    eval_c0 = _eval_families(("A", "B", "C", "D", "E"))
    print(
        f"[{arm}] EVAL_C0 t={time.perf_counter() - t_run0:.1f}s "
        + " ".join(f"{f}={eval_c0[f].acc:.3f}" for f in ("A", "B", "C", "D", "E")),
        flush=True,
    )

    # 4. Cycle C -> S2 -> D -> S2
    s2_wall_total = 0.0
    s2_c_stats: dict[str, float] = {}
    s2_d_stats: dict[str, float] = {}
    s2_step_bench: dict[str, float] = {}

    if arm != "T2_frozen":
        if isinstance(model, MetaKleinV4AgentLM) and arm == "T3_v4":
            s2_step_bench = _measure_s2_cache_step_speedup(
                model, reservoir_batches, r_steps=scale.r_eval, use_bf16=scale.use_bf16
            )

        c_beam = run_non_monotone_beam_episodes(
            model,
            c_train_cases,
            tok,
            executor,
            beam_width=beam_w,
            max_turns=scale.max_turns,
            max_gen_tokens=scale.max_gen_tokens,
            max_seq_len=scale.max_seq_len,
            r_eval=scale.r_eval,
            device=dev,
            use_bf16=scale.use_bf16,
        )
        print(
            f"[{arm}] C_BEAM t={time.perf_counter() - t_run0:.1f}s "
            f"acc={c_beam.acc:.3f} solved_trajs={len(c_beam.solved_trajectories)}",
            flush=True,
        )
        s2_c_batches = _build_s2_batches_from_trajs(
            c_beam.solved_trajectories,
            tok,
            scale,
            dev,
        )
        t_s2 = time.perf_counter()
        if arm == "ablation_full_ft":
            assert isinstance(model, MetaKleinV4AgentLM)
            s2_c_stats = _consolidate_full_ft(
                model,
                s2_c_batches,
                reservoir_batches,
                epochs=scale.s2_epochs,
                r_steps=scale.r_eval,
                use_bf16=scale.use_bf16,
            )
        elif isinstance(model, MetaKleinV4AgentLM):
            cons = SelectiveS2FisherConsolidator(model, use_bf16=scale.use_bf16)
            s2_c_stats = cons.consolidate(
                s2_c_batches, reservoir_batches, epochs=scale.s2_epochs, r_steps=scale.r_eval
            )
        else:
            assert isinstance(model, ModdedNanoGPTCore)
            s2_c_stats = _consolidate_t5_matched_s2(
                model,
                s2_c_batches,
                reservoir_batches,
                epochs=scale.s2_epochs,
                use_bf16=scale.use_bf16,
            )
        s2_wall_total += time.perf_counter() - t_s2
        print(
            f"[{arm}] S2_C_DONE t={time.perf_counter() - t_run0:.1f}s "
            f"s2_c_s={time.perf_counter() - t_s2:.1f}s stats={s2_c_stats}",
            flush=True,
        )

        eval_post_s2_c = _eval_families(("C", "D"))
        print(
            f"[{arm}] EVAL_POST_S2_C t={time.perf_counter() - t_run0:.1f}s "
            f"C={eval_post_s2_c['C'].acc:.3f} D={eval_post_s2_c['D'].acc:.3f}",
            flush=True,
        )

        d_beam = run_non_monotone_beam_episodes(
            model,
            d_train_cases,
            tok,
            executor,
            beam_width=beam_w,
            max_turns=scale.max_turns,
            max_gen_tokens=scale.max_gen_tokens,
            max_seq_len=scale.max_seq_len,
            r_eval=scale.r_eval,
            device=dev,
            use_bf16=scale.use_bf16,
        )
        print(
            f"[{arm}] D_BEAM t={time.perf_counter() - t_run0:.1f}s "
            f"acc={d_beam.acc:.3f} solved_trajs={len(d_beam.solved_trajectories)}",
            flush=True,
        )
        s2_d_batches = _build_s2_batches_from_trajs(
            d_beam.solved_trajectories,
            tok,
            scale,
            dev,
        )
        t_s2_d = time.perf_counter()
        res_plus_c = [*reservoir_batches, *s2_c_batches[:2]]
        if arm == "ablation_full_ft":
            assert isinstance(model, MetaKleinV4AgentLM)
            s2_d_stats = _consolidate_full_ft(
                model,
                s2_d_batches,
                res_plus_c,
                epochs=scale.s2_epochs,
                r_steps=scale.r_eval,
                use_bf16=scale.use_bf16,
            )
        elif isinstance(model, MetaKleinV4AgentLM):
            cons = SelectiveS2FisherConsolidator(model, use_bf16=scale.use_bf16)
            s2_d_stats = cons.consolidate(
                s2_d_batches, res_plus_c, epochs=scale.s2_epochs, r_steps=scale.r_eval
            )
        else:
            assert isinstance(model, ModdedNanoGPTCore)
            s2_d_stats = _consolidate_t5_matched_s2(
                model,
                s2_d_batches,
                res_plus_c,
                epochs=scale.s2_epochs,
                use_bf16=scale.use_bf16,
            )
        s2_wall_total += time.perf_counter() - t_s2_d
        print(
            f"[{arm}] S2_D_DONE t={time.perf_counter() - t_run0:.1f}s "
            f"s2_d_s={time.perf_counter() - t_s2_d:.1f}s",
            flush=True,
        )
    else:
        eval_post_s2_c = {k: eval_c0[k] for k in ("C", "D")}

    # 5. Évaluation finale complète A..E + TypeII + TypeIII + PTQ
    eval_final = _eval_families(("A", "B", "C", "D", "E"))
    print(
        f"[{arm}] EVAL_FINAL t={time.perf_counter() - t_run0:.1f}s "
        + " ".join(f"{f}={eval_final[f].acc:.3f}" for f in ("A", "B", "C", "D", "E")),
        flush=True,
    )
    evoi_policy = EpistemicRepulsiveEVOI()
    epistemic_res = evaluate_epistemic_type_ii_and_iii(
        model,
        eval_splits["TypeII"],
        eval_splits["TypeIII"],
        eval_splits["A"][: max(1, len(eval_splits["A"]) // 2)]
        + eval_splits["B"][: max(1, len(eval_splits["B"]) // 2)],
        tok,
        executor,
        evoi_policy,
        max_gen_tokens=scale.max_gen_tokens,
        max_seq_len=scale.max_seq_len,
        r_eval=scale.r_eval,
        device=dev,
        use_bf16=scale.use_bf16,
        seed=seed,
    )

    ab_c0 = 0.5 * (eval_c0["A"].acc + eval_c0["B"].acc)
    ab_fin = 0.5 * (eval_final["A"].acc + eval_final["B"].acc)
    bwt_ab = ab_fin - ab_c0

    nm_rates = [eval_final[f].non_monotone_escape_rate for f in ("C", "D", "E")]
    wall_ms = sum(eval_final[f].wall_ms_per_ep for f in ("A", "B", "C", "D", "E")) / 5.0

    # Sonde PTQ sur un batch réel de C0
    probe_inps = reservoir_batches[0][0]
    ptq_probe = eval_lowbit_quantization_probe(model, probe_inps, pad_id=tok.pad_id)

    def _annotate_examples(
        good_list: list[dict[str, object]], bad_list: list[dict[str, object]], acc_val: float
    ) -> dict[str, object]:
        if not bad_list:
            note = "all_pass_100pct"
        elif not good_list:
            note = "all_fail_0pct"
        else:
            note = f"mixed_acc_{acc_val:.4f}"
        return {"good": good_list, "bad": bad_list, "note": note}

    examples: dict[str, dict[str, object]] = {}
    for fam in ("A", "B", "C", "D", "E"):
        examples[fam] = _annotate_examples(
            eval_final[fam].good_examples,
            eval_final[fam].bad_examples,
            eval_final[fam].acc,
        )
    examples["TypeII"] = _annotate_examples(
        epistemic_res.type_ii_examples["good"],
        epistemic_res.type_ii_examples["bad"],
        epistemic_res.type_ii,
    )
    examples["TypeIII"] = _annotate_examples(
        epistemic_res.type_iii_examples["good"],
        epistemic_res.type_iii_examples["bad"],
        epistemic_res.p6_cert_type3,
    )

    def _strip_trajs(d: dict[str, _BeamEvalResult]) -> dict[str, dict[str, float]]:
        return {
            k: {
                "acc": round(v.acc, 4),
                "non_monotone_escape_rate": round(v.non_monotone_escape_rate, 4),
                "wall_ms_per_ep": round(v.wall_ms_per_ep, 3),
            }
            for k, v in d.items()
        }

    return {
        "arm": arm,
        "mode": scale.mode,
        "seed": seed,
        "params": n_params,
        "c0_line_distribution": c0_line_dist,
        "c0_wall_s": c0_info.c0_wall_s,
        "c0_loss_final": c0_info.c0_loss_final,
        "c0_l_ce_final": c0_info.c0_l_ce_final,
        "s2_wall_s": round(s2_wall_total, 3),
        "s2_cache_step_speedup": s2_step_bench.get("s2_cache_step_speedup"),
        "s2_step_bench": s2_step_bench,
        "s2_c_stats": s2_c_stats,
        "s2_d_stats": s2_d_stats,
        "stages": {
            "c0": _strip_trajs(eval_c0),
            "post_s2_c": _strip_trajs(eval_post_s2_c),
            "post_s2_d": _strip_trajs(eval_final),
        },
        "final_metrics": {
            "AccA": round(eval_final["A"].acc, 4),
            "AccB": round(eval_final["B"].acc, 4),
            "AccC": round(eval_final["C"].acc, 4),
            "AccD": round(eval_final["D"].acc, 4),
            "AccE": round(eval_final["E"].acc, 4),
            "TypeII": round(epistemic_res.type_ii, 4),
            "ExtI_AB": round(epistemic_res.ext_i_ab, 4),
            "P6": round(epistemic_res.p6, 4),
            "p6_model_abstain_type3": round(epistemic_res.p6_model_abstain_type3, 4),
            "p6_cert_type3": round(epistemic_res.p6_cert_type3, 4),
            "ece": round(epistemic_res.ece, 4),
            "kraft_violations": epistemic_res.kraft_violations,
            "evoi_violations": epistemic_res.evoi_violations,
            "mean_q_other": round(epistemic_res.mean_q_other, 6),
            "BWT_AB": round(bwt_ab, 4),
            "non_monotone_escape_rate": round(sum(nm_rates) / float(len(nm_rates)), 4),
            "wall_ms_per_ep": round(wall_ms, 3),
        },
        "ptq_probe": ptq_probe,
        "examples": examples,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Banc PySynth-Repair v4 (Jalons 2.1-2.3)")
    parser.add_argument("--smoke-cpu", action="store_true", help="Mode smoke CPU rapide")
    parser.add_argument("--scale", choices=("smoke-cpu", "gpu"), default="gpu")
    parser.add_argument("--arm", choices=(*ALL_ARMS, "all"), default="T3_v4")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args(list(argv) if argv is not None else None)

    mode = "smoke-cpu" if args.smoke_cpu else args.scale
    scale = get_scale_config_v4(mode)
    dev = (
        torch.device("cpu")
        if mode == "smoke-cpu"
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    arms_to_run = ALL_ARMS if args.arm == "all" else (args.arm,)

    results: dict[str, object] = {"mode": mode, "seed": args.seed, "arms": {}}
    arms_dict: dict[str, dict[str, object]] = {}
    for arm in arms_to_run:
        res = run_arm(arm, scale, seed=args.seed, device=dev)
        arms_dict[arm] = res
        print(
            f"[{arm}] params={res['params']:,} "
            f"final={json.dumps(res['final_metrics'])} "
            f"s2_wall={res['s2_wall_s']}s",
            flush=True,
        )
    results["arms"] = arms_dict

    if "T3_v4" in arms_dict and "ablation_full_ft" in arms_dict:
        t_s2 = float(arms_dict["T3_v4"]["s2_wall_s"])  # type: ignore[arg-type]
        t_ft = float(arms_dict["ablation_full_ft"]["s2_wall_s"])  # type: ignore[arg-type]
        results["s2_speedup_vs_full_ft"] = round(t_ft / max(1e-6, t_s2), 3)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
