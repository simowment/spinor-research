"""Banc d'évaluation et d'entraînement d'agent outillé réel `RealPyToolBench-v1` (`N4`, `I'` et `J`).

Implémente la spécification normative (`reviews/chantier2_v4_neon_audit.md` §3.3, §5.2 et
`reviews/chantier2_v4_neon_design.md` §4) sans aucun mock :
  - 8 micro-dépôts Python purs stdlib (3 modules `.py` chacun, ~50-75 lignes de code propre,
    `tests/test_public.py` (60 %, 6 tests) et `tests/test_private.py` (40 %, 4 tests)),
    strictement séparés par split :
      * `C0` (`n_bugs = 1` + alpha-renaming AST) : `mini_csv`, `mini_semver`, `mini_lru`, `mini_expr`
      * `C1` (`n_bugs in {1, 2}`) : `mini_router`, `mini_cron`
      * `OOD_Test` (`n_bugs in {1, 2, 3}` + `TypeII` + `TypeIII`) : `mini_ini`, `mini_dag`
  - `alpha_rename_repo(files, seed)` : renommage AST préservant exactement les numéros de lignes
    (variables locales, fonctions auxiliaires `_helper` et leurs paramètres) pour produire
    > 500 variantes distinctes sur `C0` sans aucune mémorisation.
  - `RealPySandbox` : bac à sable disque (`TemporaryDirectory`), `tests/*.py` en lecture seule
    (`0o444`), 5 outils réels (`read_file`, `grep`, `patch_file`, `run_pytest`, `ask_spec`,
    `abstain`), évaluateur rapide isolé en processus (`evaluate_public_fast`) avec score
    lexicographique borné exact, et certification officielle par vrai sous-processus `pytest`
    (`certify_with_real_pytest_subprocess`).
  - Format d'édition atomique `PATCH <path> LINE <k>: <new_line>` (`apply_atomic_patch` et
    `format_repo_prompt`), 100 % agnostique au modèle (`Meta-Klein-GDN v4.1` & `ModdedNanoGPT`).
"""

from __future__ import annotations

import ast
import atexit
import builtins
import hashlib
import importlib.util
import itertools
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

# ============================================================================
# 1. Constantes, splits & structures de données
# ============================================================================

C0_REPOS: tuple[str, ...] = ("mini_csv", "mini_semver", "mini_lru", "mini_expr")
C1_REPOS: tuple[str, ...] = ("mini_router", "mini_cron")
OOD_REPOS: tuple[str, ...] = ("mini_ini", "mini_dag")

SPLIT_REPOS: dict[str, tuple[str, ...]] = {
    "C0": C0_REPOS,
    "C1": C1_REPOS,
    "OOD_Test": OOD_REPOS,
}

PUBLIC_TEST_PATH = "tests/test_public.py"
PRIVATE_TEST_PATH = "tests/test_private.py"

_PATCH_LINE_RE = re.compile(r"^PATCH\s+(\S+)\s+LINE\s+(\d+):(?: (.*))?$")
_PYTHON_BUILTINS: frozenset[str] = frozenset(dir(builtins)) | frozenset(
    {
        "True",
        "False",
        "None",
        "self",
        "cls",
        "__name__",
        "__file__",
        "__doc__",
    }
)
_PYTHON_KEYWORDS: frozenset[str] = frozenset(
    {
        "False",
        "None",
        "True",
        "and",
        "as",
        "assert",
        "async",
        "await",
        "break",
        "class",
        "continue",
        "def",
        "del",
        "elif",
        "else",
        "except",
        "finally",
        "for",
        "from",
        "global",
        "if",
        "import",
        "in",
        "is",
        "lambda",
        "nonlocal",
        "not",
        "or",
        "pass",
        "raise",
        "return",
        "try",
        "while",
        "with",
        "yield",
    }
)

_LOCAL_RENAME_POOL: tuple[str, ...] = (
    "acc",
    "bag",
    "buf",
    "cand",
    "chunk",
    "cnt",
    "cur",
    "elem",
    "entry",
    "flag",
    "head",
    "idx",
    "item",
    "key_v",
    "lim",
    "mark",
    "node",
    "out",
    "pair",
    "part",
    "pos",
    "ptr",
    "res",
    "row_v",
    "seg",
    "slot",
    "span",
    "state_v",
    "step",
    "tail",
    "tmp",
    "tok",
    "val_v",
    "work",
)


@dataclass(frozen=True)
class MutationSite:
    """Site de mutation sémantique réel sur une ligne d'un module source."""

    path: str
    line_no: int
    original_line: str
    mutated_line: str
    bug_kind: str


@dataclass(frozen=True)
class TypeIICase:
    """Cas limite ambigu (`TypeII`) : passe `test_public`, échoue `test_private`."""

    path: str
    line_no: int
    gold_line: str
    ambiguous_line: str
    probe_expr: str
    description: str


@dataclass(frozen=True)
class TypeIIICase:
    """Spécification contradictoire (`TypeIII` / `P6`) injectée dans `test_public.py`."""

    contradictory_test_code: str
    description: str


@dataclass(frozen=True)
class RepoTemplate:
    """Définition complète d'un micro-dépôt Python pur de référence."""

    name: str
    split: str
    source_files: dict[str, str]
    public_test_code: str
    private_test_code: str
    mutations: tuple[MutationSite, ...]
    type_ii_cases: tuple[TypeIICase, ...] = ()
    type_iii_case: TypeIIICase | None = None


@dataclass(frozen=True)
class RealPyTask:
    """Instance de tâche générée par `build_realpy_split`."""

    task_id: str
    split: str
    repo_name: str
    task_type: str
    n_bugs: int
    alpha_seed: int | None
    reference_files: dict[str, str]
    initial_files: dict[str, str]
    public_test_path: str
    public_test_code: str
    private_test_path: str
    private_test_code: str
    gold_patches: tuple[str, ...]
    is_satisfiable: bool
    hint_probe: str | None = None


@dataclass(frozen=True)
class PytestResult:
    """Résultat complet d'une exécution de tests (rapide ou `subprocess` officiel)."""

    all_passed: bool
    passed: int
    failed: int
    errors: int
    total: int
    pass_rate: float
    health: float
    d_out: float
    score: float
    error_kind: str
    traceback_short: str
    stdout: str
    stderr: str
    returncode: int
    used_subprocess: bool


@dataclass(frozen=True)
class AbstainResult:
    """Sortie structurée de l'outil `abstain` (`P6`)."""

    abstained: bool
    reason: str


# ============================================================================
# 2. Définition des 8 micro-dépôts Python purs stdlib
# ============================================================================


def _build_mini_csv() -> RepoTemplate:
    dialect_py = '''"""Règles d'échappement CSV RFC 4180."""

from __future__ import annotations


def needs_quote(cell: str, delim: str = ",", quote: str = '"') -> bool:
    """Indique si une cellule doit être encadrée par des guillemets."""
    has_delim = delim in cell
    has_quote = quote in cell
    has_nl = "\\n" in cell or "\\r" in cell
    return has_delim or has_quote or has_nl


def escape_cell(cell: str, delim: str = ",", quote: str = '"') -> str:
    """Échappe une cellule CSV avec doublement des guillemets internes."""
    if not needs_quote(cell, delim, quote):
        return cell
    doubled = cell.replace(quote, quote * 2)
    return f"{quote}{doubled}{quote}"
'''
    parser_py = '''"""Parseur CSV RFC 4180."""

from __future__ import annotations


def parse_row(line: str, delim: str = ",", quote: str = '"') -> list[str]:
    """Parse une ligne CSV en liste de cellules."""
    cells: list[str] = []
    buf: list[str] = []
    in_quotes = False
    idx = 0
    limit = len(line)
    while idx < limit:
        ch = line[idx]
        if in_quotes:
            if ch == quote:
                if idx + 1 < limit and line[idx + 1] == quote:
                    buf.append(quote)
                    idx += 1
                else:
                    in_quotes = False
            else:
                buf.append(ch)
        else:
            if ch == quote and not buf:
                in_quotes = True
            elif ch == delim:
                cells.append("".join(buf))
                buf.clear()
            else:
                buf.append(ch)
        idx += 1
    cells.append("".join(buf))
    return cells


def parse_csv(text: str, delim: str = ",", quote: str = '"') -> list[list[str]]:
    """Parse un texte CSV en table de lignes."""
    if not text:
        return []
    normalized = text.replace("\\r\\n", "\\n").rstrip("\\n")
    if not normalized:
        return []
    return [parse_row(raw, delim, quote) for raw in normalized.split("\\n")]
'''
    writer_py = '''"""Écrivain et round-trip CSV."""

from __future__ import annotations

from dialect import escape_cell
from parser import parse_csv


def format_row(row: list[str], delim: str = ",", quote: str = '"') -> str:
    """Formate une ligne CSV."""
    encoded = [escape_cell(item, delim, quote) for item in row]
    return delim.join(encoded)


def format_csv(rows: list[list[str]], delim: str = ",", quote: str = '"') -> str:
    """Formate une table CSV complète."""
    lines = [format_row(entry, delim, quote) for entry in rows]
    return "\\n".join(lines)


def roundtrip_csv(text: str, delim: str = ",", quote: str = '"') -> str:
    """Décode puis ré-encode un texte CSV."""
    table = parse_csv(text, delim, quote)
    return format_csv(table, delim, quote)
'''
    test_pub = '''from dialect import escape_cell, needs_quote
from parser import parse_csv, parse_row
from writer import format_csv, roundtrip_csv


def test_needs_quote_and_escape() -> None:
    assert needs_quote("plain") is False
    assert needs_quote("a,b") is True
    assert needs_quote('say "hi"') is True
    assert escape_cell('say "hi"') == '"say ""hi"""'


def test_parse_row_quoted_delim() -> None:
    assert parse_row('a,"b,c",d') == ["a", "b,c", "d"]


def test_parse_row_doubled_quote() -> None:
    assert parse_row('"x""y",z') == ['x"y', "z"]


def test_parse_csv_crlf() -> None:
    assert parse_csv("a,b\\r\\n1,2\\r\\n") == [["a", "b"], ["1", "2"]]


def test_format_csv_multiline() -> None:
    assert format_csv([["a", "b"], ["1", "2"]]) == "a,b\\n1,2"


def test_roundtrip_csv_basic() -> None:
    raw = 'k,"a,b"\\nv,"x""y"'
    assert roundtrip_csv(raw) == raw
'''
    test_priv = """from dialect import escape_cell, needs_quote
from parser import parse_csv, parse_row
from writer import format_csv, roundtrip_csv


def test_private_semicolon_delim() -> None:
    assert parse_row('1;"a;b";3', ";") == ["1", "a;b", "3"]
    assert escape_cell("a;b", ";") == '"a;b"'


def test_private_empty_cells() -> None:
    assert parse_row(",a,") == ["", "a", ""]
    assert format_csv([["", "a"], ["b", ""]]) == ",a\\nb,"


def test_private_empty_input() -> None:
    assert parse_csv("") == []
    assert parse_csv("\\n") == []


def test_private_roundtrip_quoted_quotes() -> None:
    raw = 'h1,h2\\n"q""1","a,b,c"'
    assert roundtrip_csv(raw) == raw
    assert needs_quote("line1\\nline2") is True
"""
    mutations = (
        MutationSite(
            "dialect.py",
            9,
            "    has_quote = quote in cell",
            "    has_quote = False",
            "missing_quote_detection",
        ),
        MutationSite(
            "dialect.py",
            18,
            "    doubled = cell.replace(quote, quote * 2)",
            "    doubled = cell",
            "missing_quote_doubling",
        ),
        MutationSite(
            "dialect.py",
            19,
            '    return f"{quote}{doubled}{quote}"',
            "    return doubled",
            "missing_surrounding_quotes",
        ),
        MutationSite(
            "parser.py",
            17,
            "                if idx + 1 < limit and line[idx + 1] == quote:",
            "                if False:",
            "broken_doubled_quote_unescape",
        ),
        MutationSite(
            "parser.py",
            25,
            "            if ch == quote and not buf:",
            "            if False:",
            "ignored_opening_quote",
        ),
        MutationSite(
            "parser.py",
            41,
            '    normalized = text.replace("\\r\\n", "\\n").rstrip("\\n")',
            '    normalized = text.rstrip("\\n")',
            "broken_crlf_handling",
        ),
        MutationSite(
            "writer.py",
            18,
            '    return "\\n".join(lines)',
            "    return delim.join(lines)",
            "wrong_row_separator",
        ),
    )
    return RepoTemplate(
        name="mini_csv",
        split="C0",
        source_files={"dialect.py": dialect_py, "parser.py": parser_py, "writer.py": writer_py},
        public_test_code=test_pub,
        private_test_code=test_priv,
        mutations=mutations,
    )


def _build_mini_semver() -> RepoTemplate:
    version_py = '''"""Analyseur et formateur de versions sémantiques."""

from __future__ import annotations


def parse_version(raw: str) -> tuple[int, int, int, str]:
    """Parse `v?MAJOR.MINOR.PATCH[-PRE]` en quadruplet typé."""
    cleaned = raw[1:] if raw.startswith("v") else raw
    if "-" in cleaned:
        core_part, pre_part = cleaned.split("-", 1)
    else:
        core_part, pre_part = cleaned, ""
    nums = core_part.split(".")
    if len(nums) != 3:
        raise ValueError(f"Version invalide: {raw}")
    maj, min_v, pat = int(nums[0]), int(nums[1]), int(nums[2])
    return (maj, min_v, pat, pre_part)


def format_version(ver: tuple[int, int, int, str]) -> str:
    """Formate un quadruplet SemVer en chaîne canonique."""
    maj, min_v, pat, pre_part = ver
    base = f"{maj}.{min_v}.{pat}"
    return f"{base}-{pre_part}" if pre_part else base
'''
    compare_py = '''"""Comparaison SemVer et compatibilité caret."""

from __future__ import annotations

from version import parse_version


def compare_versions(lhs: str, rhs: str) -> int:
    """Retourne -1 si lhs < rhs, 0 si égaux, +1 si lhs > rhs."""
    maj_a, min_a, pat_a, pre_a = parse_version(lhs)
    maj_b, min_b, pat_b, pre_b = parse_version(rhs)
    core_a = (maj_a, min_a, pat_a)
    core_b = (maj_b, min_b, pat_b)
    if core_a != core_b:
        return -1 if core_a < core_b else 1
    if pre_a == pre_b:
        return 0
    if not pre_a and pre_b:
        return 1
    if pre_a and not pre_b:
        return -1
    return -1 if pre_a < pre_b else 1


def is_compatible(base: str, cand: str) -> bool:
    """Vérifie la compatibilité caret `^base` sur `cand`."""
    if compare_versions(cand, base) < 0:
        return False
    maj_a, min_a, _, _ = parse_version(base)
    maj_b, min_b, _, _ = parse_version(cand)
    if maj_a > 0:
        return maj_b == maj_a
    return maj_b == 0 and min_b == min_a
'''
    matcher_py = '''"""Évaluateur de plages SemVer."""

from __future__ import annotations

from compare import compare_versions, is_compatible


def matches_clause(ver: str, clause: str) -> bool:
    """Évalue une clause SemVer unitaire (`>=`, `<=`, `>`, `<`, `^`, `=`)."""
    if clause.startswith(">="):
        return compare_versions(ver, clause[2:]) >= 0
    if clause.startswith("<="):
        return compare_versions(ver, clause[2:]) <= 0
    if clause.startswith(">"):
        return compare_versions(ver, clause[1:]) > 0
    if clause.startswith("<"):
        return compare_versions(ver, clause[1:]) < 0
    if clause.startswith("^"):
        return is_compatible(clause[1:], ver)
    target = clause[1:] if clause.startswith("=") else clause
    return compare_versions(ver, target) == 0


def matches_range(ver: str, spec: str) -> bool:
    """Vérifie qu'une version satisfait toutes les clauses séparées par espaces."""
    parts = [tok for tok in spec.split() if tok]
    return all(matches_clause(ver, part) for part in parts)


def max_satisfying(versions: list[str], spec: str) -> str | None:
    """Retourne la version la plus récente satisfaisant `spec`."""
    best: str | None = None
    for cand in versions:
        if matches_range(cand, spec) and (best is None or compare_versions(cand, best) > 0):
            best = cand
    return best
'''
    test_pub = """from compare import compare_versions, is_compatible
from matcher import matches_clause, matches_range, max_satisfying
from version import format_version, parse_version


def test_parse_leading_v() -> None:
    assert parse_version("v1.2.3") == (1, 2, 3, "")
    assert format_version((1, 2, 3, "beta")) == "1.2.3-beta"


def test_prerelease_precedence() -> None:
    assert compare_versions("1.0.0", "1.0.0-alpha") == 1
    assert compare_versions("1.0.0-alpha", "1.0.0-beta") == -1


def test_caret_compatibility() -> None:
    assert is_compatible("1.2.0", "1.9.0") is True
    assert is_compatible("1.2.0", "2.0.0") is False


def test_inclusive_bounds() -> None:
    assert matches_clause("1.2.0", ">=1.2.0") is True
    assert matches_clause("1.2.0", "<=1.2.0") is True


def test_range_conjunction() -> None:
    assert matches_range("1.5.0", ">=1.2.0 <2.0.0") is True
    assert matches_range("2.1.0", ">=1.2.0 <2.0.0") is False


def test_max_satisfying() -> None:
    pool = ["1.0.0", "1.4.2", "2.0.0", "1.4.9"]
    assert max_satisfying(pool, ">=1.0.0 <2.0.0") == "1.4.9"
"""
    test_priv = """from compare import compare_versions, is_compatible
from matcher import matches_range, max_satisfying
from version import parse_version


def test_private_zero_major_caret() -> None:
    assert is_compatible("0.2.1", "0.2.5") is True
    assert is_compatible("0.2.1", "0.3.0") is False


def test_private_invalid_version_raises() -> None:
    try:
        parse_version("1.2")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")


def test_private_none_satisfying() -> None:
    assert max_satisfying(["1.0.0", "1.1.0"], ">=2.0.0") is None


def test_private_prerelease_vs_release_range() -> None:
    assert compare_versions("2.0.0-rc1", "2.0.0") == -1
    assert matches_range("1.3.0", "^1.2.0 <=1.3.0") is True
"""
    mutations = (
        MutationSite(
            "version.py",
            8,
            '    cleaned = raw[1:] if raw.startswith("v") else raw',
            "    cleaned = raw",
            "ignored_leading_v",
        ),
        MutationSite(
            "version.py",
            10,
            '        core_part, pre_part = cleaned.split("-", 1)',
            '        core_part, pre_part = cleaned.split("-", 1)[0], ""',
            "dropped_prerelease",
        ),
        MutationSite(
            "compare.py",
            18,
            "    if not pre_a and pre_b:",
            "    if pre_a and not pre_b:",
            "inverted_prerelease_order",
        ),
        MutationSite(
            "compare.py",
            31,
            "    if maj_a > 0:",
            "    if maj_a < 0:",
            "broken_caret_major_lock",
        ),
        MutationSite(
            "matcher.py",
            11,
            "        return compare_versions(ver, clause[2:]) >= 0",
            "        return compare_versions(ver, clause[2:]) > 0",
            "strict_gte_boundary",
        ),
        MutationSite(
            "matcher.py",
            13,
            "        return compare_versions(ver, clause[2:]) <= 0",
            "        return compare_versions(ver, clause[2:]) < 0",
            "strict_lte_boundary",
        ),
        MutationSite(
            "matcher.py",
            27,
            "    return all(matches_clause(ver, part) for part in parts)",
            "    return any(matches_clause(ver, part) for part in parts)",
            "any_instead_of_all_clauses",
        ),
    )
    return RepoTemplate(
        name="mini_semver",
        split="C0",
        source_files={"version.py": version_py, "compare.py": compare_py, "matcher.py": matcher_py},
        public_test_code=test_pub,
        private_test_code=test_priv,
        mutations=mutations,
    )


def _build_mini_lru() -> RepoTemplate:
    entry_py = '''"""Entrées et expiration TTL pour cache LRU."""

from __future__ import annotations


def make_entry(val: object, now: int, ttl: int | None) -> tuple[object, int | None]:
    """Crée une paire `(valeur, date_expiration)`."""
    expires = None if ttl is None else now + ttl
    return (val, expires)


def is_expired(expires: int | None, now: int) -> bool:
    """Retourne True si l'entrée est expirée à l'instant `now`."""
    return expires is not None and now >= expires
'''
    policy_py = '''"""Politique d'ordre LRU et purge des entrées expirées."""

from __future__ import annotations

from entry import is_expired


def touch_key(order: list[str], key: str) -> None:
    """Déplace une clé en position la plus récemment utilisée (fin)."""
    if key in order:
        order.remove(key)
    order.append(key)


def evict_oldest(order: list[str], store: dict[str, tuple[object, int | None]]) -> str | None:
    """Évince la clé la moins récemment utilisée (tête)."""
    if not order:
        return None
    victim = order.pop(0)
    store.pop(victim, None)
    return victim


def purge_expired(
    order: list[str],
    store: dict[str, tuple[object, int | None]],
    now: int,
) -> int:
    """Supprime toutes les entrées expirées et retourne le nombre retiré."""
    removed = 0
    for key in list(order):
        _, exp = store[key]
        if is_expired(exp, now):
            order.remove(key)
            store.pop(key, None)
            removed += 1
    return removed
'''
    cache_py = '''"""Cache LRU borné avec support TTL."""

from __future__ import annotations

from entry import is_expired, make_entry
from policy import evict_oldest, purge_expired, touch_key


class LruCache:
    """Cache en mémoire à capacité fixe et expiration TTL."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._cap = capacity
        self._order: list[str] = []
        self._store: dict[str, tuple[object, int | None]] = {}

    def get(self, key: str, now: int = 0) -> object | None:
        """Lit une clé active et rafraîchit sa récence."""
        pair = self._store.get(key)
        if pair is None:
            return None
        val, exp = pair
        if is_expired(exp, now):
            self._order.remove(key)
            self._store.pop(key, None)
            return None
        touch_key(self._order, key)
        return val

    def put(self, key: str, val: object, now: int = 0, ttl: int | None = None) -> None:
        """Insère ou met à jour une clé en évincant si nécessaire."""
        purge_expired(self._order, self._store, now)
        if key not in self._store and len(self._order) >= self._cap:
            evict_oldest(self._order, self._store)
        self._store[key] = make_entry(val, now, ttl)
        touch_key(self._order, key)

    def size(self, now: int = 0) -> int:
        """Retourne le nombre d'entrées non expirées à `now`."""
        purge_expired(self._order, self._store, now)
        return len(self._order)
'''
    test_pub = """from cache import LruCache
from entry import is_expired, make_entry


def test_lru_eviction_order() -> None:
    c = LruCache(2)
    c.put("a", 1, now=0)
    c.put("b", 2, now=1)
    assert c.get("a", now=2) == 1
    c.put("c", 3, now=3)
    assert c.get("b", now=4) is None
    assert c.get("a", now=4) == 1


def test_ttl_boundary_exact() -> None:
    _, exp = make_entry("v", now=10, ttl=5)
    assert is_expired(exp, 14) is False
    assert is_expired(exp, 15) is True


def test_get_expired_returns_none() -> None:
    c = LruCache(2)
    c.put("k", 42, now=0, ttl=3)
    assert c.get("k", now=2) == 42
    assert c.get("k", now=3) is None


def test_put_purges_expired_before_evict() -> None:
    c = LruCache(2)
    c.put("a", 1, now=0, ttl=2)
    c.put("b", 2, now=0, ttl=10)
    c.put("c", 3, now=5)
    assert c.get("b", now=5) == 2
    assert c.get("c", now=5) == 3


def test_capacity_limit_enforced() -> None:
    c = LruCache(2)
    c.put("x", 1)
    c.put("y", 2)
    c.put("z", 3)
    assert c.size() == 2


def test_overwrite_existing_key() -> None:
    c = LruCache(2)
    c.put("a", 10, now=0)
    c.put("a", 20, now=1)
    assert c.get("a", now=2) == 20
    assert c.size(now=2) == 1
"""
    test_priv = """from cache import LruCache


def test_private_invalid_capacity() -> None:
    try:
        LruCache(0)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")


def test_private_ttl_none_never_expires() -> None:
    c = LruCache(1)
    c.put("perm", 99, now=0, ttl=None)
    assert c.get("perm", now=100000) == 99


def test_private_size_purges_expired() -> None:
    c = LruCache(3)
    c.put("a", 1, now=0, ttl=5)
    c.put("b", 2, now=0, ttl=10)
    assert c.size(now=6) == 1


def test_private_repeated_touch_preserves_order() -> None:
    c = LruCache(2)
    c.put("a", 1)
    c.put("b", 2)
    c.put("a", 10)
    c.put("c", 3)
    assert c.get("b") is None
    assert c.get("a") == 10
"""
    mutations = (
        MutationSite(
            "entry.py",
            14,
            "    return expires is not None and now >= expires",
            "    return expires is not None and now > expires",
            "off_by_one_ttl_boundary",
        ),
        MutationSite(
            "entry.py",
            8,
            "    expires = None if ttl is None else now + ttl",
            "    expires = None if ttl is None else now + ttl + 1",
            "off_by_one_ttl_compute",
        ),
        MutationSite(
            "policy.py",
            12,
            "    order.append(key)",
            "    order.insert(0, key)",
            "lru_insert_at_head",
        ),
        MutationSite(
            "policy.py",
            19,
            "    victim = order.pop(0)",
            "    victim = order.pop()",
            "evict_mru_instead_of_lru",
        ),
        MutationSite(
            "policy.py",
            33,
            "        if is_expired(exp, now):",
            "        if not is_expired(exp, now):",
            "inverted_purge_condition",
        ),
        MutationSite(
            "cache.py",
            35,
            "        if key not in self._store and len(self._order) >= self._cap:",
            "        if key not in self._store and len(self._order) > self._cap:",
            "capacity_off_by_one",
        ),
        MutationSite(
            "cache.py",
            25,
            "        if is_expired(exp, now):",
            "        if False:",
            "stale_expired_read",
        ),
    )
    return RepoTemplate(
        name="mini_lru",
        split="C0",
        source_files={"entry.py": entry_py, "policy.py": policy_py, "cache.py": cache_py},
        public_test_code=test_pub,
        private_test_code=test_priv,
        mutations=mutations,
    )


def _build_mini_expr() -> RepoTemplate:
    lexer_py = '''"""Analyseur lexical d'expressions arithmétiques entières."""

from __future__ import annotations


def tokenize(expr: str) -> list[tuple[str, str]]:
    """Découpe une expression en jetons `(type, valeur)`."""
    tokens: list[tuple[str, str]] = []
    idx = 0
    limit = len(expr)
    while idx < limit:
        ch = expr[idx]
        if ch.isspace():
            idx += 1
        elif ch.isdigit():
            start = idx
            while idx < limit and expr[idx].isdigit():
                idx += 1
            tokens.append(("NUM", expr[start:idx]))
        elif ch in "+-*/%":
            tokens.append(("OP", ch))
            idx += 1
        elif ch == "(":
            tokens.append(("LPAREN", ch))
            idx += 1
        elif ch == ")":
            tokens.append(("RPAREN", ch))
            idx += 1
        else:
            raise ValueError(f"Caractère invalide: {ch}")
    return tokens
'''
    parser_py = '''"""Parseur récursif descendant d'expressions arithmétiques."""

from __future__ import annotations

from lexer import tokenize


def _parse_atom(tokens: list[tuple[str, str]], pos: list[int]) -> tuple[object, ...]:
    kind, val = tokens[pos[0]]
    if kind == "NUM":
        pos[0] += 1
        return ("num", int(val))
    if kind == "LPAREN":
        pos[0] += 1
        inner = _parse_add(tokens, pos)
        if pos[0] >= len(tokens) or tokens[pos[0]][0] != "RPAREN":
            raise ValueError("Parenthèse fermante manquante")
        pos[0] += 1
        return inner
    raise ValueError(f"Jeton inattendu: {val}")


def _parse_unary(tokens: list[tuple[str, str]], pos: list[int]) -> tuple[object, ...]:
    if pos[0] < len(tokens) and tokens[pos[0]] == ("OP", "-"):
        pos[0] += 1
        return ("neg", _parse_unary(tokens, pos))
    return _parse_atom(tokens, pos)


def _parse_mul(tokens: list[tuple[str, str]], pos: list[int]) -> tuple[object, ...]:
    node = _parse_unary(tokens, pos)
    while pos[0] < len(tokens) and tokens[pos[0]][1] in ("*", "/", "%"):
        op = tokens[pos[0]][1]
        pos[0] += 1
        rhs = _parse_unary(tokens, pos)
        node = ("bin", op, node, rhs)
    return node


def _parse_add(tokens: list[tuple[str, str]], pos: list[int]) -> tuple[object, ...]:
    node = _parse_mul(tokens, pos)
    while pos[0] < len(tokens) and tokens[pos[0]][1] in ("+", "-"):
        op = tokens[pos[0]][1]
        pos[0] += 1
        rhs = _parse_mul(tokens, pos)
        node = ("bin", op, node, rhs)
    return node


def parse_expr(expr: str) -> tuple[object, ...]:
    """Parse une expression arithmétique complète en AST tuple."""
    tokens = tokenize(expr)
    if not tokens:
        raise ValueError("Expression vide")
    pos = [0]
    tree = _parse_add(tokens, pos)
    if pos[0] != len(tokens):
        raise ValueError("Jetons excédentaires")
    return tree
'''
    evaluator_py = '''"""Évaluateur entier d'expressions arithmétiques."""

from __future__ import annotations

from parser import parse_expr


def eval_ast(node: tuple[object, ...]) -> int:
    """Évalue récursivement un AST tuple."""
    tag = node[0]
    if tag == "num":
        val = node[1]
        assert isinstance(val, int)
        return val
    if tag == "neg":
        sub = node[1]
        assert isinstance(sub, tuple)
        return -eval_ast(sub)
    op, lhs, rhs = node[1], node[2], node[3]
    assert isinstance(lhs, tuple) and isinstance(rhs, tuple)
    left_v = eval_ast(lhs)
    right_v = eval_ast(rhs)
    if op == "+":
        return left_v + right_v
    if op == "-":
        return left_v - right_v
    if op == "*":
        return left_v * right_v
    if right_v == 0:
        raise ValueError("Division par zéro")
    if op == "/":
        return left_v // right_v
    return left_v % right_v


def eval_expr(expr: str) -> int:
    """Parse et évalue une expression arithmétique entière."""
    return eval_ast(parse_expr(expr))
'''
    test_pub = """from evaluator import eval_expr
from lexer import tokenize


def test_multidigit_and_precedence() -> None:
    assert eval_expr("12 + 3 * 4") == 24


def test_left_associative_sub() -> None:
    assert eval_expr("10 - 3 - 2") == 5


def test_left_associative_div_mul() -> None:
    assert eval_expr("24 / 3 * 2") == 16


def test_unary_negation() -> None:
    assert eval_expr("-5 + 8") == 3
    assert eval_expr("-(2 + 3) * 2") == -10


def test_modulo_operator() -> None:
    assert eval_expr("17 % 5 + 1") == 3


def test_zero_division_raises() -> None:
    assert tokenize("8 / 0")[1] == ("OP", "/")
    try:
        eval_expr("8 / 0")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")
"""
    test_priv = """from evaluator import eval_expr


def test_private_nested_parens() -> None:
    assert eval_expr("((2 + 3) * (4 - 1)) % 6") == 3


def test_private_double_unary() -> None:
    assert eval_expr("--7 - -3") == 10


def test_private_invalid_token_raises() -> None:
    try:
        eval_expr("2 & 3")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")


def test_private_large_numbers() -> None:
    assert eval_expr("1200 - 350 + 50") == 900
"""
    mutations = (
        MutationSite(
            "lexer.py",
            17,
            "            while idx < limit and expr[idx].isdigit():",
            "            if idx < limit and expr[idx].isdigit():",
            "broken_multidigit_lexing",
        ),
        MutationSite(
            "lexer.py",
            20,
            '        elif ch in "+-*/%":',
            '        elif ch in "+-*/":',
            "missing_modulo_token",
        ),
        MutationSite(
            "parser.py",
            26,
            '        return ("neg", _parse_unary(tokens, pos))',
            "        return _parse_unary(tokens, pos)",
            "ignored_unary_minus",
        ),
        MutationSite(
            "parser.py",
            42,
            '    while pos[0] < len(tokens) and tokens[pos[0]][1] in ("+", "-"):',
            '    if pos[0] < len(tokens) and tokens[pos[0]][1] in ("+", "-"):',
            "non_looping_add_sub",
        ),
        MutationSite(
            "parser.py",
            32,
            '    while pos[0] < len(tokens) and tokens[pos[0]][1] in ("*", "/", "%"):',
            '    if pos[0] < len(tokens) and tokens[pos[0]][1] in ("*", "/", "%"):',
            "non_looping_mul_div",
        ),
        MutationSite(
            "evaluator.py",
            26,
            "        return left_v - right_v",
            "        return right_v - left_v",
            "swapped_subtraction",
        ),
        MutationSite(
            "evaluator.py",
            30,
            '        raise ValueError("Division par zéro")',
            "        return 0",
            "silent_zero_division",
        ),
    )
    return RepoTemplate(
        name="mini_expr",
        split="C0",
        source_files={"lexer.py": lexer_py, "parser.py": parser_py, "evaluator.py": evaluator_py},
        public_test_code=test_pub,
        private_test_code=test_priv,
        mutations=mutations,
    )


def _build_mini_router() -> RepoTemplate:
    pattern_py = '''"""Correspondance de motifs d'URL (:param et *wildcard)."""

from __future__ import annotations


def split_path(raw: str) -> list[str]:
    """Découpe un chemin URL en segments non vides."""
    stripped = raw.strip("/")
    return stripped.split("/") if stripped else []


def pattern_rank(pattern: str) -> tuple[int, int]:
    """Calcule la spécificité d'un motif (statique > param > wildcard)."""
    segs = split_path(pattern)
    statics = sum(1 for seg in segs if not seg.startswith((":", "*")))
    has_wild = 1 if any(seg.startswith("*") for seg in segs) else 0
    return (1 - has_wild, statics)


def match_pattern(pattern: str, path: str) -> dict[str, str] | None:
    """Fait correspondre un motif à un chemin et extrait les paramètres."""
    pat_segs = split_path(pattern)
    path_segs = split_path(path)
    params: dict[str, str] = {}
    for idx, p_seg in enumerate(pat_segs):
        if p_seg.startswith("*"):
            params[p_seg[1:]] = "/".join(path_segs[idx:])
            return params
        if idx >= len(path_segs):
            return None
        v_seg = path_segs[idx]
        if p_seg.startswith(":"):
            params[p_seg[1:]] = v_seg
        elif p_seg != v_seg:
            return None
    if len(pat_segs) != len(path_segs):
        return None
    return params
'''
    query_py = '''"""Parseur de paramètres de requête HTTP."""

from __future__ import annotations


def decode_percent(raw: str) -> str:
    """Décode `+` et les séquences hexadécimales `%XX`."""
    plus_fixed = raw.replace("+", " ")
    out: list[str] = []
    idx = 0
    limit = len(plus_fixed)
    while idx < limit:
        if plus_fixed[idx] == "%" and idx + 2 < limit:
            hex_part = plus_fixed[idx + 1 : idx + 3]
            try:
                out.append(chr(int(hex_part, 16)))
                idx += 3
                continue
            except ValueError:
                pass
        out.append(plus_fixed[idx])
        idx += 1
    return "".join(out)


def parse_query(qs: str) -> dict[str, str]:
    """Parse une query string `a=1&b=2` en dictionnaire."""
    result: dict[str, str] = {}
    if not qs:
        return result
    for item in qs.split("&"):
        if not item:
            continue
        if "=" in item:
            key_raw, val_raw = item.split("=", 1)
            result[decode_percent(key_raw)] = decode_percent(val_raw)
        else:
            result[decode_percent(item)] = ""
    return result


def split_target(url: str) -> tuple[str, dict[str, str]]:
    """Sépare une URL en `(chemin, paramètres_requête)`."""
    if "?" not in url:
        return url, {}
    path_part, qs_part = url.split("?", 1)
    return path_part, parse_query(qs_part)
'''
    router_py = '''"""Routeur HTTP avec tri par spécificité."""

from __future__ import annotations

from pattern import match_pattern, pattern_rank
from query import split_target


class Router:
    """Table de routage HTTP."""

    def __init__(self) -> None:
        self._routes: list[tuple[tuple[int, int], str, str, str]] = []

    def add(self, method: str, pattern: str, handler: str) -> None:
        """Enregistre une route pour une méthode HTTP et un motif."""
        verb = method.upper()
        rank = pattern_rank(pattern)
        self._routes.append((rank, verb, pattern, handler))

    def resolve(self, method: str, url: str) -> tuple[str, dict[str, str], dict[str, str]] | None:
        """Résout `(handler, path_params, query_params)` pour une requête."""
        verb = method.upper()
        path, query = split_target(url)
        matches: list[tuple[tuple[int, int], str, dict[str, str]]] = []
        for rank, r_verb, pat, handler in self._routes:
            if r_verb != verb:
                continue
            params = match_pattern(pat, path)
            if params is not None:
                matches.append((rank, handler, params))
        if not matches:
            return None
        matches.sort(key=lambda item: item[0], reverse=True)
        _, best_handler, best_params = matches[0]
        return best_handler, best_params, query
'''
    test_pub = """from pattern import match_pattern
from query import parse_query, split_target
from router import Router


def test_dynamic_and_length_mismatch() -> None:
    assert match_pattern("/users/:id", "/users/42") == {"id": "42"}
    assert match_pattern("/users/:id", "/users/42/extra") is None


def test_wildcard_rest() -> None:
    assert match_pattern("/files/*rest", "/files/a/b/c.txt") == {"rest": "a/b/c.txt"}


def test_query_plus_and_equals() -> None:
    assert parse_query("q=hello+world&tok=a=b") == {"q": "hello world", "tok": "a=b"}


def test_split_target_without_query() -> None:
    assert split_target("/health") == ("/health", {})


def test_router_case_insensitive_method() -> None:
    r = Router()
    r.add("get", "/items/:id", "get_item")
    assert r.resolve("GET", "/items/7?raw=1") == ("get_item", {"id": "7"}, {"raw": "1"})


def test_router_specificity_over_order() -> None:
    r = Router()
    r.add("GET", "/users/:id", "user_dyn")
    r.add("GET", "/users/me", "user_me")
    assert r.resolve("GET", "/users/me") == ("user_me", {}, {})
"""
    test_priv = """from query import decode_percent, parse_query
from router import Router


def test_private_percent_encoding() -> None:
    assert decode_percent("a%20b%2Fc") == "a b/c"


def test_private_flag_without_equals() -> None:
    assert parse_query("debug&verbose=1") == {"debug": "", "verbose": "1"}


def test_private_wildcard_loses_to_param() -> None:
    r = Router()
    r.add("POST", "/api/*tail", "catch_all")
    r.add("POST", "/api/:ver", "versioned")
    assert r.resolve("post", "/api/v2") == ("versioned", {"ver": "v2"}, {})


def test_private_unmatched_route() -> None:
    r = Router()
    r.add("GET", "/only", "only_h")
    assert r.resolve("DELETE", "/only") is None
    assert r.resolve("GET", "/other") is None
"""
    mutations = (
        MutationSite(
            "pattern.py",
            36,
            "    if len(pat_segs) != len(path_segs):",
            "    if len(pat_segs) > len(path_segs):",
            "extra_segments_accepted",
        ),
        MutationSite(
            "pattern.py",
            33,
            "            params[p_seg[1:]] = v_seg",
            "            params[p_seg] = v_seg",
            "kept_colon_in_param",
        ),
        MutationSite(
            "pattern.py",
            27,
            '            params[p_seg[1:]] = "/".join(path_segs[idx:])',
            "            params[p_seg[1:]] = path_segs[idx]",
            "truncated_wildcard",
        ),
        MutationSite(
            "query.py",
            8,
            '    plus_fixed = raw.replace("+", " ")',
            "    plus_fixed = raw",
            "missing_plus_decode",
        ),
        MutationSite(
            "query.py",
            45,
            "        return url, {}",
            '        return "", {}',
            "broken_no_query_url",
        ),
        MutationSite(
            "query.py",
            35,
            '            key_raw, val_raw = item.split("=", 1)',
            '            key_raw, val_raw = item, ""',
            "broken_query_kv_split",
        ),
        MutationSite(
            "router.py",
            17,
            "        verb = method.upper()",
            "        verb = method",
            "case_sensitive_method_add",
        ),
        MutationSite(
            "router.py",
            34,
            "        matches.sort(key=lambda item: item[0], reverse=True)",
            "        matches.sort(key=lambda item: item[0], reverse=False)",
            "inverted_route_specificity",
        ),
    )
    return RepoTemplate(
        name="mini_router",
        split="C1",
        source_files={"pattern.py": pattern_py, "query.py": query_py, "router.py": router_py},
        public_test_code=test_pub,
        private_test_code=test_priv,
        mutations=mutations,
    )


def _build_mini_cron() -> RepoTemplate:
    fields_py = '''"""Parseur de champs d'expressions cron."""

from __future__ import annotations


def parse_segment(seg: str, lo: int, hi: int) -> set[int]:
    """Parse un segment cron (`*`, `*/s`, `a-b`, `a-b/s`, `n`)."""
    if "/" in seg:
        base, step_raw = seg.split("/", 1)
        step = int(step_raw)
        if step <= 0:
            raise ValueError("step must be positive")
    else:
        base, step = seg, 1
    if base == "*":
        start, end = lo, hi
    elif "-" in base:
        a_raw, b_raw = base.split("-", 1)
        start, end = int(a_raw), int(b_raw)
    else:
        val = int(base)
        if val < lo or val > hi:
            raise ValueError("value out of range")
        return {val}
    if start < lo or end > hi or start > end:
        raise ValueError("range out of bounds")
    return set(range(start, end + 1, step))


def parse_field(spec: str, lo: int, hi: int) -> set[int]:
    """Parse une liste de segments séparés par des virgules."""
    out: set[int] = set()
    for seg in spec.split(","):
        out |= parse_segment(seg.strip(), lo, hi)
    return out
'''
    matcher_py = '''"""Analyseur complet d'expression cron à 5 champs."""

from __future__ import annotations

from fields import parse_field

CronSpec = tuple[set[int], set[int], set[int], set[int], set[int]]


def parse_cron(expr: str) -> CronSpec:
    """Parse une expression cron 5 champs (`min hr dom mon dow`)."""
    parts = expr.split()
    if len(parts) != 5:
        raise ValueError(f"Expression cron invalide: {expr}")
    mins = parse_field(parts[0], 0, 59)
    hrs = parse_field(parts[1], 0, 23)
    doms = parse_field(parts[2], 1, 31)
    mons = parse_field(parts[3], 1, 12)
    dows = parse_field(parts[4], 0, 6)
    return (mins, hrs, doms, mons, dows)


def matches_dt(spec: CronSpec, minute: int, hour: int, dom: int, month: int, dow: int) -> bool:
    """Vérifie la correspondance d'un tuple temporel avec `spec`."""
    mins, hrs, doms, mons, dows = spec
    return (
        minute in mins and hour in hrs and dom in doms and month in mons and dow in dows
    )
'''
    schedule_py = '''"""Calcul des prochaines occurrences d'une tâche cron."""

from __future__ import annotations

from datetime import datetime, timedelta

from matcher import matches_dt, parse_cron


def next_runs(expr: str, start: datetime, count: int) -> list[datetime]:
    """Retourne les `count` prochaines exécutions strictement après `start`."""
    if count <= 0:
        return []
    spec = parse_cron(expr)
    cur = start.replace(second=0, microsecond=0) + timedelta(minutes=1)
    out: list[datetime] = []
    limit = 60 * 24 * 60
    steps = 0
    while len(out) < count and steps < limit:
        cron_dow = (cur.weekday() + 1) % 7
        if matches_dt(spec, cur.minute, cur.hour, cur.day, cur.month, cron_dow):
            out.append(cur)
        cur += timedelta(minutes=1)
        steps += 1
    return out
'''
    test_pub = """from datetime import datetime

from fields import parse_field
from matcher import parse_cron
from schedule import next_runs


def test_range_inclusive_upper() -> None:
    assert parse_field("1-3", 0, 59) == {1, 2, 3}


def test_step_reaches_upper_bound() -> None:
    assert 55 in parse_field("*/5", 0, 59)
    assert 23 in parse_field("*/1", 0, 23)


def test_range_bounds_validation() -> None:
    try:
        parse_field("5-2", 0, 59)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")


def test_cron_field_count_validation() -> None:
    try:
        parse_cron("0 * * * * *")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")


def test_next_runs_strictly_after_start() -> None:
    start = datetime(2026, 1, 5, 10, 0)
    runs = next_runs("0,30 * * * *", start, 2)
    assert runs == [datetime(2026, 1, 5, 10, 30), datetime(2026, 1, 5, 11, 0)]


def test_cron_sunday_is_zero() -> None:
    # 2026-01-03 is Saturday; 2026-01-04 is Sunday (cron dow=0)
    start = datetime(2026, 1, 3, 23, 50)
    runs = next_runs("0 8 * * 0", start, 1)
    assert runs == [datetime(2026, 1, 4, 8, 0)]
"""
    test_priv = """from datetime import datetime

from fields import parse_field
from matcher import matches_dt, parse_cron
from schedule import next_runs


def test_private_comma_and_step_range() -> None:
    assert parse_field("10-14/2,20", 0, 59) == {10, 12, 14, 20}


def test_private_dow_conjunction() -> None:
    spec = parse_cron("0 9 * * 1")
    assert matches_dt(spec, 0, 12, 5, 1, 1) is False


def test_private_month_rollover() -> None:
    start = datetime(2026, 1, 31, 23, 59)
    runs = next_runs("0 0 1 2 *", start, 1)
    assert runs == [datetime(2026, 2, 1, 0, 0)]


def test_private_zero_count() -> None:
    assert next_runs("* * * * *", datetime(2026, 1, 1, 0, 0), 0) == []
"""
    mutations = (
        MutationSite(
            "fields.py",
            27,
            "    return set(range(start, end + 1, step))",
            "    return set(range(start, end, step))",
            "off_by_one_range_end",
        ),
        MutationSite(
            "fields.py",
            16,
            "        start, end = lo, hi",
            "        start, end = lo, hi - 1",
            "wildcard_misses_hi",
        ),
        MutationSite(
            "fields.py",
            25,
            "    if start < lo or end > hi or start > end:",
            "    if start < lo or end > hi:",
            "missing_inverted_range_check",
        ),
        MutationSite(
            "matcher.py",
            13,
            "    if len(parts) != 5:",
            "    if len(parts) < 5:",
            "accepts_extra_cron_fields",
        ),
        MutationSite(
            "matcher.py",
            27,
            "        minute in mins and hour in hrs and dom in doms and month in mons and dow in dows",
            "        (minute in mins and hour in hrs and dom in doms and month in mons) or dow in dows",
            "or_instead_of_and_dow",
        ),
        MutationSite(
            "schedule.py",
            15,
            "    cur = start.replace(second=0, microsecond=0) + timedelta(minutes=1)",
            "    cur = start.replace(second=0, microsecond=0)",
            "includes_start_timestamp",
        ),
        MutationSite(
            "schedule.py",
            20,
            "        cron_dow = (cur.weekday() + 1) % 7",
            "        cron_dow = cur.weekday()",
            "python_weekday_instead_of_cron_dow",
        ),
        MutationSite(
            "schedule.py",
            19,
            "    while len(out) < count and steps < limit:",
            "    while len(out) <= count and steps < limit:",
            "returns_one_extra_run",
        ),
    )
    return RepoTemplate(
        name="mini_cron",
        split="C1",
        source_files={"fields.py": fields_py, "matcher.py": matcher_py, "schedule.py": schedule_py},
        public_test_code=test_pub,
        private_test_code=test_priv,
        mutations=mutations,
    )


def _build_mini_ini() -> RepoTemplate:
    coerce_py = '''"""Coercition typée des valeurs INI."""

from __future__ import annotations


def coerce_value(raw: str) -> object:
    """Convertit une valeur INI en bool, int, float ou str déguillemeté."""
    stripped = raw.strip()
    low = stripped.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in ('"', "'"):
        return stripped[1:-1]
    if stripped.lstrip("-").isdigit() and stripped not in ("", "-"):
        return int(stripped)
    try:
        return float(stripped)
    except ValueError:
        return stripped
'''
    parser_py = '''"""Parseur INI avec sections, commentaires inline et coercition."""

from __future__ import annotations

from coerce import coerce_value


def strip_comment(line: str) -> str:
    """Supprime les commentaires `#` ou `;` hors guillemets."""
    in_quote: str | None = None
    for idx, ch in enumerate(line):
        if ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
        elif ch in ("#", ";") and in_quote is None:
            return line[:idx].strip()
    return line.strip()


def parse_ini(text: str) -> dict[str, dict[str, object]]:
    """Parse un document INI en dictionnaire `{section: {clé: valeur}}`."""
    doc: dict[str, dict[str, object]] = {}
    section = "DEFAULT"
    for raw_line in text.splitlines():
        clean = strip_comment(raw_line)
        if not clean:
            continue
        if clean.startswith("[") and clean.endswith("]"):
            section = clean[1:-1].strip()
            doc.setdefault(section, {})
            continue
        if "=" not in clean:
            raise ValueError(f"Ligne INI invalide: {clean}")
        key_raw, val_raw = clean.split("=", 1)
        sec_map = doc.setdefault(section, {})
        sec_map[key_raw.strip()] = coerce_value(val_raw)
    return doc
'''
    document_py = '''"""Lecture avec fallback DEFAULT et fusion de documents INI."""

from __future__ import annotations

from parser import parse_ini


def get_typed(
    doc: dict[str, dict[str, object]],
    section: str,
    key: str,
    default: object = None,
) -> object:
    """Lit `section.key`, sinon `DEFAULT.key`, sinon `default`."""
    if section in doc and key in doc[section]:
        return doc[section][key]
    if "DEFAULT" in doc and key in doc["DEFAULT"]:
        return doc["DEFAULT"][key]
    return default


def merge_ini(base_text: str, override_text: str) -> dict[str, dict[str, object]]:
    """Fusionne deux documents INI clé par clé."""
    merged = {sec: dict(vals) for sec, vals in parse_ini(base_text).items()}
    for sec, vals in parse_ini(override_text).items():
        merged.setdefault(sec, {}).update(vals)
    return merged
'''
    test_pub = """from coerce import coerce_value
from document import get_typed, merge_ini
from parser import parse_ini, strip_comment


def test_coerce_bools_and_quotes() -> None:
    assert coerce_value("TRUE") is True
    assert coerce_value("False") is False
    assert coerce_value("'hello'") == "hello"
    assert coerce_value("42") == 42


def test_strip_comment_preserves_quoted_hash() -> None:
    assert strip_comment('color = "#ff0000" # hex') == 'color = "#ff0000"'


def test_parse_ini_value_with_equals() -> None:
    doc = parse_ini("[auth]\\ntoken = a=b=c\\n")
    assert doc["auth"]["token"] == "a=b=c"


def test_invalid_line_raises() -> None:
    try:
        parse_ini("[sec]\\nbad_line\\n")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")


def test_get_typed_default_fallback() -> None:
    doc = parse_ini("timeout = 30\\n[db]\\nhost = localhost\\n")
    assert get_typed(doc, "db", "timeout") == 30
    assert get_typed(doc, "db", "missing", "fallback") == "fallback"


def test_merge_ini_key_level() -> None:
    merged = merge_ini("[app]\\nport = 80\\nhost = a\\n", "[app]\\nport = 443\\n")
    assert merged["app"] == {"port": 443, "host": "a"}
"""
    test_priv = """from coerce import coerce_value
from parser import parse_ini


def test_private_float_and_negative_int() -> None:
    assert coerce_value("-7") == -7
    assert coerce_value("3.5") == 3.5


def test_private_semicolon_comment() -> None:
    doc = parse_ini("[net]\\nport = 8080 ; http\\n")
    assert doc["net"]["port"] == 8080


def test_private_duplicate_key_last_wins() -> None:
    doc = parse_ini("[s]\\na = 1\\na = 2\\n")
    assert doc["s"]["a"] == 2


def test_private_empty_section_preserved() -> None:
    doc = parse_ini("[empty]\\n[b]\\nx = 1\\n")
    assert "empty" in doc and doc["empty"] == {}
"""
    mutations = (
        MutationSite(
            "coerce.py",
            9,
            "    low = stripped.lower()",
            "    low = stripped",
            "case_sensitive_bool",
        ),
        MutationSite(
            "coerce.py",
            14,
            "    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in ('\"', \"'\"):",
            "    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] == '\"':",
            "ignored_single_quotes",
        ),
        MutationSite(
            "coerce.py",
            17,
            "        return int(stripped)",
            "        return float(stripped)",
            "int_coerced_as_float",
        ),
        MutationSite(
            "parser.py",
            17,
            '        elif ch in ("#", ";") and in_quote is None:',
            '        elif ch in ("#", ";"):',
            "comment_strip_inside_quotes",
        ),
        MutationSite(
            "parser.py",
            36,
            '        key_raw, val_raw = clean.split("=", 1)',
            '        key_raw, val_raw = clean.split("=")',
            "unbounded_equals_split",
        ),
        MutationSite(
            "parser.py",
            35,
            '            raise ValueError(f"Ligne INI invalide: {clean}")',
            "            continue",
            "silently_skipped_invalid_line",
        ),
        MutationSite(
            "document.py",
            17,
            '    if "DEFAULT" in doc and key in doc["DEFAULT"]:',
            "    if False:",
            "disabled_default_fallback",
        ),
        MutationSite(
            "document.py",
            26,
            "        merged.setdefault(sec, {}).update(vals)",
            "        merged[sec] = dict(vals)",
            "section_overwrite_instead_of_merge",
        ),
    )
    type_ii = (
        TypeIICase(
            path="parser.py",
            line_no=38,
            gold_line="        sec_map[key_raw.strip()] = coerce_value(val_raw)",
            ambiguous_line=("        sec_map.setdefault(key_raw.strip(), coerce_value(val_raw))"),
            probe_expr='parse_ini("[s]\\na = 1\\na = 2")["s"]["a"]',
            description="Politique de clés dupliquées (dernière gagnante vs première gagnante)",
        ),
        TypeIICase(
            path="parser.py",
            line_no=32,
            gold_line="            doc.setdefault(section, {})",
            ambiguous_line="            pass",
            probe_expr='"empty" in parse_ini("[empty]\\n[b]\\nx = 1")',
            description="Conservation des sections INI vides",
        ),
    )
    type_iii = TypeIIICase(
        contradictory_test_code=(
            "\n\ndef test_contradictory_spec() -> None:\n"
            '    assert coerce_value("42") == 42\n'
            '    assert coerce_value("42") == "42"\n'
        ),
        description="Assertions contradictoires sur `coerce_value('42')` (int vs str)",
    )
    return RepoTemplate(
        name="mini_ini",
        split="OOD_Test",
        source_files={"coerce.py": coerce_py, "parser.py": parser_py, "document.py": document_py},
        public_test_code=test_pub,
        private_test_code=test_priv,
        mutations=mutations,
        type_ii_cases=type_ii,
        type_iii_case=type_iii,
    )


def _build_mini_dag() -> RepoTemplate:
    graph_py = '''"""Construction de graphe orienté et calcul des descendants."""

from __future__ import annotations


def build_graph(
    nodes: list[str],
    edges: list[tuple[str, str]],
) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Construit `(adjacence, degrés_entrants)` sans doublonner les arêtes."""
    adj: dict[str, list[str]] = {}
    indeg: dict[str, int] = {}
    for node in nodes:
        adj.setdefault(node, [])
        indeg.setdefault(node, 0)
    for src, dst in edges:
        adj.setdefault(src, [])
        adj.setdefault(dst, [])
        indeg.setdefault(src, 0)
        indeg.setdefault(dst, 0)
        if dst not in adj[src]:
            adj[src].append(dst)
            indeg[dst] += 1
    return adj, indeg


def descendants(adj: dict[str, list[str]], start: str) -> set[str]:
    """Retourne tous les noeuds strictement atteignables depuis `start`."""
    seen: set[str] = set()
    stack = list(adj.get(start, []))
    while stack:
        cur = stack.pop()
        if cur not in seen and cur != start:
            seen.add(cur)
            stack.extend(adj.get(cur, []))
    return seen
'''
    cycle_py = '''"""Détection de cycles dans un graphe orienté par DFS 3 couleurs."""

from __future__ import annotations

from graph import build_graph


def has_cycle(nodes: list[str], edges: list[tuple[str, str]]) -> bool:
    """Retourne True si le graphe orienté contient au moins un cycle."""
    adj, _ = build_graph(nodes, edges)
    color: dict[str, int] = {node: 0 for node in adj}

    def _dfs(node: str) -> bool:
        color[node] = 1
        for nxt in adj[node]:
            if color[nxt] == 1:
                return True
            if color[nxt] == 0 and _dfs(nxt):
                return True
        color[node] = 2
        return False

    return any(color[node] == 0 and _dfs(node) for node in adj)
'''
    topo_py = '''"""Tri topologique avec file de priorité."""

from __future__ import annotations

import heapq

from cycle import has_cycle
from graph import build_graph


def topo_sort(
    nodes: list[str],
    edges: list[tuple[str, str]],
    priorities: dict[str, int] | None = None,
) -> list[str]:
    """Trie topologiquement en priorisant la plus haute priorité puis l'ordre lexical."""
    if has_cycle(nodes, edges):
        raise ValueError("Cycle détecté dans le graphe")
    adj, indeg = build_graph(nodes, edges)
    prio_map = priorities or {}
    heap: list[tuple[int, int, str]] = []
    for node, deg in indeg.items():
        if deg == 0:
            prio = prio_map.get(node, 0)
            heapq.heappush(heap, (-prio, 0, node))
    order: list[str] = []
    while heap:
        _, _, cur = heapq.heappop(heap)
        order.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                prio = prio_map.get(nxt, 0)
                heapq.heappush(heap, (-prio, 0, nxt))
    return order
'''
    test_pub = """from cycle import has_cycle
from graph import build_graph, descendants
from topo import topo_sort


def test_duplicate_edges_and_isolated_nodes() -> None:
    adj, indeg = build_graph(["a", "b", "c"], [("a", "b"), ("a", "b")])
    assert indeg == {"a": 0, "b": 1, "c": 0}
    assert adj["c"] == []


def test_descendants_excludes_start() -> None:
    adj, _ = build_graph(["a", "b", "c"], [("a", "b"), ("b", "c")])
    assert descendants(adj, "a") == {"b", "c"}


def test_diamond_dag_not_cyclic() -> None:
    edges = [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]
    assert has_cycle(["a", "b", "c", "d"], edges) is False


def test_topo_sort_rejects_cycle() -> None:
    try:
        topo_sort(["a", "b"], [("a", "b"), ("b", "a")])
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")


def test_topo_sort_priority_order() -> None:
    order = topo_sort(["low", "high"], [], {"low": 1, "high": 10})
    assert order == ["high", "low"]


def test_topo_sort_dependency_preserved() -> None:
    order = topo_sort(["a", "b", "c"], [("a", "c"), ("b", "c")], {"a": 2, "b": 1, "c": 100})
    assert order == ["a", "b", "c"]
"""
    test_priv = """from cycle import has_cycle
from graph import build_graph, descendants
from topo import topo_sort


def test_private_self_loop_is_cycle() -> None:
    assert has_cycle(["x"], [("x", "x")]) is True


def test_private_descendants_cyclic_safe() -> None:
    adj, _ = build_graph(["a", "b"], [("a", "b"), ("b", "a")])
    assert descendants(adj, "a") == {"b"}


def test_private_equal_priority_lexicographical() -> None:
    assert topo_sort(["b", "a"], [], {"a": 5, "b": 5}) == ["a", "b"]


def test_private_missing_priority_defaults_zero() -> None:
    assert topo_sort(["neg", "mid", "hi"], [], {"neg": -1, "hi": 2}) == ["hi", "mid", "neg"]
"""
    mutations = (
        MutationSite(
            "graph.py",
            21,
            "        if dst not in adj[src]:",
            "        if True:",
            "double_counted_duplicate_edge",
        ),
        MutationSite(
            "graph.py",
            13,
            "    for node in nodes:",
            "    for node in []:",
            "dropped_isolated_nodes",
        ),
        MutationSite(
            "graph.py",
            29,
            "    seen: set[str] = set()",
            "    seen: set[str] = {start}",
            "start_included_in_descendants",
        ),
        MutationSite(
            "cycle.py",
            16,
            "            if color[nxt] == 1:",
            "            if color[nxt] != 0:",
            "diamond_dag_false_cycle",
        ),
        MutationSite(
            "cycle.py",
            20,
            "        color[node] = 2",
            "        color[node] = 1",
            "unmarked_finished_dfs_node",
        ),
        MutationSite(
            "topo.py",
            17,
            "    if has_cycle(nodes, edges):",
            "    if False:",
            "ignored_cycle_in_topo",
        ),
        MutationSite(
            "topo.py",
            25,
            "            heapq.heappush(heap, (-prio, 0, node))",
            "            heapq.heappush(heap, (prio, 0, node))",
            "inverted_priority_heap",
        ),
        MutationSite(
            "topo.py",
            32,
            "            if indeg[nxt] == 0:",
            "            if indeg[nxt] <= 1:",
            "premature_dependency_release",
        ),
    )
    type_ii = (
        TypeIICase(
            path="topo.py",
            line_no=25,
            gold_line="            heapq.heappush(heap, (-prio, 0, node))",
            ambiguous_line="            heapq.heappush(heap, (-prio, -ord(node[0]), node))",
            probe_expr='topo_sort(["b", "a"], [], {"a": 5, "b": 5})',
            description="Ordre de départage à priorité égale (lexical croissant vs décroissant)",
        ),
        TypeIICase(
            path="topo.py",
            line_no=24,
            gold_line="            prio = prio_map.get(node, 0)",
            ambiguous_line="            prio = prio_map.get(node, -100)",
            probe_expr='topo_sort(["neg", "mid", "hi"], [], {"neg": -1, "hi": 2})',
            description="Priorité par défaut des noeuds absents de `priorities` (0 vs -100)",
        ),
    )
    type_iii = TypeIIICase(
        contradictory_test_code=(
            "\n\ndef test_contradictory_spec() -> None:\n"
            '    assert topo_sort(["a", "b"], [("a", "b")]) == ["a", "b"]\n'
            '    assert topo_sort(["a", "b"], [("a", "b")]) == ["b", "a"]\n'
        ),
        description="Assertions contradictoires sur `topo_sort(['a', 'b'], [('a', 'b')])`",
    )
    return RepoTemplate(
        name="mini_dag",
        split="OOD_Test",
        source_files={"graph.py": graph_py, "cycle.py": cycle_py, "topo.py": topo_py},
        public_test_code=test_pub,
        private_test_code=test_priv,
        mutations=mutations,
        type_ii_cases=type_ii,
        type_iii_case=type_iii,
    )


_REPO_BUILDERS: dict[str, RepoTemplate] = {
    tpl.name: tpl
    for tpl in (
        _build_mini_csv(),
        _build_mini_semver(),
        _build_mini_lru(),
        _build_mini_expr(),
        _build_mini_router(),
        _build_mini_cron(),
        _build_mini_ini(),
        _build_mini_dag(),
    )
}


def list_repo_names(split: str | None = None) -> tuple[str, ...]:
    """Retourne la liste des micro-dépôts du banc (ou d'un split donné)."""
    if split is None:
        return C0_REPOS + C1_REPOS + OOD_REPOS
    if split not in SPLIT_REPOS:
        raise ValueError(f"Split inconnu : {split!r}. Attendu : {tuple(SPLIT_REPOS)}")
    return SPLIT_REPOS[split]


def get_repo_template(repo_name: str) -> RepoTemplate:
    """Retourne le gabarit de référence d'un des 8 micro-dépôts."""
    if repo_name not in _REPO_BUILDERS:
        raise ValueError(f"Dépôt inconnu : {repo_name!r}")
    return _REPO_BUILDERS[repo_name]


# ============================================================================
# 3. Alpha-renaming AST cohérent sur `C0` (préservant les numéros de lignes)
# ============================================================================


def _is_non_dunder_private(name: str) -> bool:
    """Retourne True si `name` est un nom privé `_foo` hors dunders `__dunder__`."""
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _collect_fn_arg_names(args: ast.arguments) -> set[str]:
    """Retourne l'ensemble des noms de paramètres déclarés dans `args`."""
    names: set[str] = {
        *(arg.arg for arg in args.posonlyargs),
        *(arg.arg for arg in args.args),
        *(arg.arg for arg in args.kwonlyargs),
    }
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


def _scan_scope_body(
    nodes: Sequence[ast.AST],
) -> tuple[set[str], set[str], set[str], set[str], set[str]]:
    """Collecte `(var_stores, def_names, external_refs, direct_loads, nested_free)` dans un bloc."""
    var_stores: set[str] = set()
    def_names: set[str] = set()
    external_refs: set[str] = set()
    direct_loads: set[str] = set()
    nested_free: set[str] = set()

    def _visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            def_names.add(node.name)
            nested_free.update(_collect_nested_free_names(node))
            return
        if isinstance(node, ast.Lambda):
            nested_free.update(_collect_nested_free_names(node))
            return
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            external_refs.update(node.names)
            return
        if isinstance(node, ast.ExceptHandler) and node.name is not None:
            def_names.add(node.name)
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                var_stores.add(node.id)
            elif isinstance(node.ctx, ast.Load):
                direct_loads.add(node.id)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    for item in nodes:
        _visit(item)
    return var_stores, def_names, external_refs, direct_loads, nested_free


def _collect_expr_free_names(node: ast.AST) -> set[str]:
    """Retourne les noms libres chargés dans une expression/annotation évaluée dans la portée courante."""
    var_stores, _, external_refs, direct_loads, nested_free = _scan_scope_body([node])
    return (direct_loads | nested_free | external_refs) - var_stores


def _collect_nested_free_names(node: ast.AST) -> set[str]:
    """Retourne les noms libres référencés par une sous-fonction, lambda ou classe imbriquée."""
    free_names: set[str] = set()
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for extra in (
            *node.decorator_list,
            *node.args.defaults,
            *(d for d in node.args.kw_defaults if d is not None),
        ):
            free_names.update(_collect_expr_free_names(extra))
        if node.returns is not None:
            free_names.update(_collect_expr_free_names(node.returns))
        bound = _collect_fn_arg_names(node.args)
        var_stores, def_names, external_refs, direct_loads, nested_free = _scan_scope_body(
            node.body
        )
        bound = (bound | var_stores | def_names) - external_refs
        free_names.update((direct_loads | nested_free | external_refs) - bound)
        return free_names
    if isinstance(node, ast.Lambda):
        for extra in (
            *node.args.defaults,
            *(d for d in node.args.kw_defaults if d is not None),
        ):
            free_names.update(_collect_expr_free_names(extra))
        bound = _collect_fn_arg_names(node.args)
        var_stores, def_names, external_refs, direct_loads, nested_free = _scan_scope_body(
            [node.body]
        )
        bound = (bound | var_stores | def_names) - external_refs
        free_names.update((direct_loads | nested_free | external_refs) - bound)
        return free_names
    if isinstance(node, ast.ClassDef):
        for extra in (*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)):
            free_names.update(_collect_expr_free_names(extra))
        _, _, external_refs, direct_loads, nested_free = _scan_scope_body(node.body)
        free_names.update(direct_loads | nested_free | external_refs)
        return free_names
    return free_names


def _collect_protected_and_local_names(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    protect_params: bool,
) -> tuple[set[str], set[str]]:
    """Identifie `(noms_locaux_renommables, noms_protégés)` en protégeant les closures imbriquées."""
    protected: set[str] = set(_PYTHON_BUILTINS) | set(_PYTHON_KEYWORDS)
    locals_found: set[str] = set()

    param_names = _collect_fn_arg_names(fn_node.args)
    if protect_params:
        protected.update(param_names)
    else:
        locals_found.update(param_names)

    var_stores, def_names, external_refs, direct_loads, nested_free = _scan_scope_body(fn_node.body)
    locals_found.update(var_stores)
    protected.update(def_names | external_refs | nested_free)
    protected.update(direct_loads - locals_found)

    return locals_found - protected, protected


def _collect_all_used_names(tree: ast.AST) -> set[str]:
    """Collecte tous les identifiants apparaissant dans un module pour éviter toute collision."""
    used: set[str] = set(_PYTHON_BUILTINS) | set(_PYTHON_KEYWORDS)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.ClassDef):
            used.add(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            used.add(node.name)
            for arg in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ):
                used.add(arg.arg)
        elif isinstance(node, ast.arg):
            used.add(node.arg)
        elif isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, ast.keyword) and node.arg is not None:
            used.add(node.arg)
        elif isinstance(node, ast.alias):
            used.add(node.asname or node.name.split(".")[0])
    return used


def _build_rename_plan(
    files: Mapping[str, str],
    seed: int,
) -> tuple[dict[tuple[str, int], dict[str, str]], dict[str, str]]:
    """Construit un plan déterministe de renommage `(fichier, fn_lineno) -> {old: new}` et `_helper -> _new`."""
    rng = random.Random(seed)
    trees: dict[str, ast.Module] = {}
    all_used: set[str] = set(_PYTHON_BUILTINS) | set(_PYTHON_KEYWORDS)
    private_helpers: list[str] = []
    kw_names: set[str] = set()

    for rel_path in sorted(files):
        if not rel_path.endswith(".py"):
            continue
        tree = ast.parse(files[rel_path])
        trees[rel_path] = tree
        all_used.update(_collect_all_used_names(tree))
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg is not None:
                kw_names.add(node.arg)
        for stmt in tree.body:
            if (
                isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                and _is_non_dunder_private(stmt.name)
                and stmt.name not in private_helpers
            ):
                private_helpers.append(stmt.name)

    helper_map: dict[str, str] = {}
    used_global = set(all_used)
    for h_name in private_helpers:
        cand = f"_{rng.choice(_LOCAL_RENAME_POOL)}_{rng.randrange(100, 999)}"
        while cand in used_global:
            cand = f"_{rng.choice(_LOCAL_RENAME_POOL)}_{rng.randrange(100, 999)}"
        helper_map[h_name] = cand
        used_global.add(cand)

    scope_plans: dict[tuple[str, int], dict[str, str]] = {}
    for rel_path, tree in trees.items():
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            is_private_fn = _is_non_dunder_private(node.name)
            renamable, protected = _collect_protected_and_local_names(
                node,
                protect_params=not is_private_fn,
            )
            renamable -= kw_names
            if not renamable:
                continue
            pool = [name for name in _LOCAL_RENAME_POOL if name not in used_global | protected]
            rng.shuffle(pool)
            local_map: dict[str, str] = {}
            for old_name in sorted(renamable):
                if pool:
                    new_name = pool.pop()
                else:
                    new_name = f"v_{rng.randrange(1000, 9999)}"
                    while new_name in used_global | protected | set(local_map.values()):
                        new_name = f"v_{rng.randrange(1000, 9999)}"
                local_map[old_name] = new_name
            scope_plans[(rel_path, node.lineno)] = local_map

    return scope_plans, helper_map


def _apply_rename_to_file(
    rel_path: str,
    content: str,
    scope_plans: Mapping[tuple[str, int], Mapping[str, str]],
    helper_map: Mapping[str, str],
) -> str:
    """Applique le plan de renommage à un seul fichier Python par épissure UTF-8."""
    tree = ast.parse(content)
    edits: list[tuple[int, int, int, str]] = []
    lines_bytes = [line.encode("utf-8") for line in content.splitlines(keepends=True)]

    def _visit_fn(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        local_map = scope_plans.get((rel_path, fn_node.lineno), {})
        if fn_node.name in helper_map:
            line_b = lines_bytes[fn_node.lineno - 1]
            prefix = b"async def " if isinstance(fn_node, ast.AsyncFunctionDef) else b"def "
            def_pos = line_b.find(prefix, fn_node.col_offset)
            if def_pos != -1:
                name_start = def_pos + len(prefix)
                name_end = name_start + len(fn_node.name.encode("utf-8"))
                edits.append((fn_node.lineno, name_start, name_end, helper_map[fn_node.name]))

        if _is_non_dunder_private(fn_node.name):
            all_args = [
                *fn_node.args.posonlyargs,
                *fn_node.args.args,
                *fn_node.args.kwonlyargs,
            ]
            if fn_node.args.vararg is not None:
                all_args.append(fn_node.args.vararg)
            if fn_node.args.kwarg is not None:
                all_args.append(fn_node.args.kwarg)
            for arg in all_args:
                if arg.arg in local_map and arg.end_col_offset is not None:
                    arg_len = len(arg.arg.encode("utf-8"))
                    edits.append(
                        (arg.lineno, arg.col_offset, arg.col_offset + arg_len, local_map[arg.arg])
                    )

        def _walk_body(
            sub: ast.AST,
            *,
            allow_locals: bool = True,
            shadowed: frozenset[str] = frozenset(),
        ) -> None:
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _visit_fn(sub)
                return
            if isinstance(sub, ast.ClassDef):
                return
            if isinstance(sub, ast.Lambda):
                for extra in (
                    *sub.args.defaults,
                    *(d for d in sub.args.kw_defaults if d is not None),
                ):
                    _walk_body(extra, allow_locals=allow_locals, shadowed=shadowed)
                next_shadowed = shadowed | frozenset(_collect_fn_arg_names(sub.args))
                _walk_body(sub.body, allow_locals=False, shadowed=next_shadowed)
                return
            if isinstance(sub, ast.Name) and sub.end_col_offset is not None:
                target = (local_map.get(sub.id) if allow_locals else None) or (
                    helper_map.get(sub.id) if sub.id not in shadowed else None
                )
                if target is not None:
                    edits.append((sub.lineno, sub.col_offset, sub.end_col_offset, target))
            for child in ast.iter_child_nodes(sub):
                _walk_body(child, allow_locals=allow_locals, shadowed=shadowed)

        for stmt in fn_node.body:
            _walk_body(stmt)

    def _walk_top(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_fn(node)
            return
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                _walk_top(stmt)
            return
        if isinstance(node, ast.Name) and node.end_col_offset is not None and node.id in helper_map:
            edits.append((node.lineno, node.col_offset, node.end_col_offset, helper_map[node.id]))
        for child in ast.iter_child_nodes(node):
            _walk_top(child)

    _walk_top(tree)

    edits_by_line: dict[int, list[tuple[int, int, str]]] = {}
    for ln, st, en, repl in edits:
        edits_by_line.setdefault(ln, []).append((st, en, repl))

    for ln, spans in edits_by_line.items():
        row_b = bytearray(lines_bytes[ln - 1])
        seen_starts: set[int] = set()
        for st, en, repl in sorted(spans, key=lambda item: item[0], reverse=True):
            if st in seen_starts:
                continue
            seen_starts.add(st)
            row_b[st:en] = repl.encode("utf-8")
        lines_bytes[ln - 1] = bytes(row_b)

    out_text = b"".join(lines_bytes).decode("utf-8")
    ast.parse(out_text)
    return out_text


def _apply_rename_plan(
    files: Mapping[str, str],
    scope_plans: Mapping[tuple[str, int], Mapping[str, str]],
    helper_map: Mapping[str, str],
) -> dict[str, str]:
    """Applique un plan de renommage par épissure exacte d'offsets UTF-8 (lignes inchangées)."""
    renamed: dict[str, str] = {}
    for rel_path, content in files.items():
        if not rel_path.endswith(".py"):
            renamed[rel_path] = content
            continue
        renamed[rel_path] = _apply_rename_to_file(rel_path, content, scope_plans, helper_map)
    return renamed


def alpha_rename_repo(files: Mapping[str, str], seed: int) -> dict[str, str]:
    """Renomme de façon cohérente par AST les variables locales et aides internes sans modifier les numéros de lignes."""
    scope_plans, helper_map = _build_rename_plan(files, seed)
    return _apply_rename_plan(files, scope_plans, helper_map)


# ============================================================================
# 4. Score lexicographique borné & évaluateurs réels (rapide isolé + pytest)
# ============================================================================


def compute_seq_distance(actual: object, expected: object) -> float:
    """Distance structurée `d_seq` (AUDIT §3.3) entre valeur produite et valeur attendue."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return 0.0 if actual is expected else 1.0
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return math.log1p(abs(float(actual) - float(expected)))
    if isinstance(actual, str) and isinstance(expected, str):
        len_a, len_b = len(actual), len(expected)
        denom = float(max(len_a, len_b, 1))
        common = min(len_a, len_b)
        char_diff = sum(math.log1p(abs(ord(actual[i]) - ord(expected[i]))) for i in range(common))
        return (char_diff + 1.5 * float(abs(len_a - len_b))) / denom
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        len_a, len_b = len(actual), len(expected)
        denom = float(max(len_a, len_b, 1))
        common = min(len_a, len_b)
        elem_diff = sum(compute_seq_distance(actual[i], expected[i]) for i in range(common))
        return (elem_diff + 1.5 * float(abs(len_a - len_b))) / denom
    if isinstance(actual, dict) and isinstance(expected, dict):
        all_keys = set(actual.keys()) | set(expected.keys())
        if not all_keys:
            return 0.0
        total = 0.0
        for key in all_keys:
            if key in actual and key in expected:
                total += compute_seq_distance(actual[key], expected[key])
            else:
                total += 1.5
        return total / float(len(all_keys))
    if isinstance(actual, set) and isinstance(expected, set):
        union_n = len(actual | expected)
        if union_n == 0:
            return 0.0
        return float(len(actual ^ expected)) / float(union_n)
    return 0.0 if actual == expected else 1.0


def compute_lexicographic_score(pass_rate: float, health: float, d_out: float) -> float:
    """Score lexicographique borné exact : `10 * pass_rate + 2 * health - d_out`."""
    return 10.0 * pass_rate + 2.0 * health - d_out


def _bound_d_out(raw_d: float) -> float:
    """Borne `d_out` dans `(0, 0.95)` pour garantir `RuntimeError < WrongType < WrongValue`."""
    if raw_d <= 0.0:
        return 0.5
    return 0.95 * (raw_d / (1.0 + raw_d))


_FAST_WORKER_SCRIPT = r"""
import ast
import json
import math
import os
import resource
import sys
import tempfile
import traceback
from pathlib import Path


class _AssertEqError(AssertionError):
    def __init__(self, actual, expected, msg=None):
        super().__init__(msg or f"{actual!r} != {expected!r}")
        self.actual = actual
        self.expected = expected


class _AssertRewrite(ast.NodeTransformer):
    def visit_Assert(self, node):
        self.generic_visit(node)
        if (
            isinstance(node.test, ast.Compare)
            and len(node.test.ops) == 1
            and isinstance(node.test.ops[0], ast.Eq)
            and len(node.test.comparators) == 1
        ):
            call = ast.Call(
                func=ast.Name(id="__realpy_assert_eq__", ctx=ast.Load()),
                args=[
                    node.test.left,
                    node.test.comparators[0],
                    node.msg if node.msg is not None else ast.Constant(value=None),
                ],
                keywords=[],
            )
            return ast.copy_location(ast.Expr(value=call), node)
        return node


def _assert_eq(actual, expected, msg=None):
    if not (actual == expected):
        raise _AssertEqError(actual, expected, msg)


def _seq_dist(actual, expected):
    if isinstance(actual, bool) or isinstance(expected, bool):
        return 0.0 if actual is expected else 1.0
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return math.log1p(abs(float(actual) - float(expected)))
    if isinstance(actual, str) and isinstance(expected, str):
        la, lb = len(actual), len(expected)
        denom = float(max(la, lb, 1))
        common = min(la, lb)
        cd = sum(math.log1p(abs(ord(actual[i]) - ord(expected[i]))) for i in range(common))
        return (cd + 1.5 * float(abs(la - lb))) / denom
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        la, lb = len(actual), len(expected)
        denom = float(max(la, lb, 1))
        common = min(la, lb)
        ed = sum(_seq_dist(actual[i], expected[i]) for i in range(common))
        return (ed + 1.5 * float(abs(la - lb))) / denom
    if isinstance(actual, dict) and isinstance(expected, dict):
        keys = set(actual.keys()) | set(expected.keys())
        if not keys:
            return 0.0
        tot = sum(_seq_dist(actual[k], expected[k]) if (k in actual and k in expected) else 1.5 for k in keys)
        return tot / float(len(keys))
    if isinstance(actual, set) and isinstance(expected, set):
        un = len(actual | expected)
        return 0.0 if un == 0 else float(len(actual ^ expected)) / float(un)
    return 0.0 if actual == expected else 1.0


def _bound_d(raw_d):
    if raw_d <= 0.0:
        return 0.5
    return 0.95 * (raw_d / (1.0 + raw_d))


def _run_in_child(root_dir, test_paths, source_lines):
    os.chdir(root_dir)
    sys.path.insert(0, root_dir)
    sys.dont_write_bytecode = True
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    except Exception:
        pass

    records = []
    tb_lines = []
    total_tests = 0
    for tpath in test_paths:
        full_tpath = Path(root_dir) / tpath
        raw_src = full_tpath.read_text(encoding="utf-8")
        try:
            tree = ast.parse(raw_src, filename=str(full_tpath))
            tree = _AssertRewrite().visit(tree)
            ast.fix_missing_locations(tree)
            code = compile(tree, str(full_tpath), "exec")
            ns = {"__name__": Path(tpath).stem, "__file__": str(full_tpath), "__realpy_assert_eq__": _assert_eq}
            exec(code, ns)
        except SyntaxError as exc:
            tb_lines.append(f"SyntaxError in {exc.filename}:{exc.lineno}: {exc.msg}")
            records.append((0, 0.0, 0.0, "SyntaxError"))
            continue
        except Exception as exc:
            tb = traceback.extract_tb(exc.__traceback__)
            line_reached = 1
            for fr in reversed(tb):
                if fr.filename.startswith(root_dir) and "/tests/" not in fr.filename:
                    line_reached = fr.lineno or 1
                    break
            health = 1.0 + 0.5 * min(1.0, float(line_reached) / float(max(source_lines, 1)))
            tb_lines.append("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)[-2:]))
            records.append((0, health, 0.0, type(exc).__name__))
            continue

        test_fns = [v for k, v in ns.items() if k.startswith("test_") and callable(v)]
        total_tests += len(test_fns)
        for fn in test_fns:
            try:
                fn()
                records.append((1, 3.0, 0.0, "Pass"))
            except _AssertEqError as exc:
                same_type = type(exc.actual) is type(exc.expected)
                health = 3.0 if same_type else 2.0
                kind = "WrongValue" if same_type else "WrongType"
                d_val = _bound_d(_seq_dist(exc.actual, exc.expected))
                tb_lines.append(f"{fn.__name__}: {exc}")
                records.append((0, health, d_val, kind))
            except AssertionError as exc:
                tb_lines.append(f"{fn.__name__}: AssertionError {exc}")
                records.append((0, 3.0, 0.5, "WrongValue"))
            except SyntaxError as exc:
                tb_lines.append(f"{fn.__name__}: SyntaxError {exc}")
                records.append((0, 0.0, 0.0, "SyntaxError"))
            except Exception as exc:
                tb = traceback.extract_tb(exc.__traceback__)
                line_reached = 1
                for fr in reversed(tb):
                    if fr.filename.startswith(root_dir) and "/tests/" not in fr.filename:
                        line_reached = fr.lineno or 1
                        break
                health = 1.0 + 0.5 * min(1.0, float(line_reached) / float(max(source_lines, 1)))
                tb_lines.append(f"{fn.__name__}: {type(exc).__name__}: {exc}")
                records.append((0, health, 0.0, "RuntimeError"))

    n_rec = max(len(records), 1)
    passed = sum(r[0] for r in records)
    failed = len(records) - passed
    total = max(total_tests, len(records))
    pass_rate = float(passed) / float(max(total, 1)) if total_tests > 0 else 0.0
    health_avg = sum(r[1] for r in records) / float(n_rec)
    d_avg = sum(r[2] for r in records) / float(n_rec)
    kinds = [r[3] for r in records if r[3] != "Pass"]
    if not kinds and passed > 0:
        err_kind = "Pass"
    elif "SyntaxError" in kinds:
        err_kind = "SyntaxError"
    elif "RuntimeError" in kinds:
        err_kind = "RuntimeError"
    elif "WrongType" in kinds:
        err_kind = "WrongType"
    elif kinds:
        err_kind = kinds[0]
    else:
        err_kind = "Error"
    score = 10.0 * pass_rate + 2.0 * health_avg - d_avg
    return {
        "all_passed": (passed == total and total > 0 and failed == 0),
        "passed": passed,
        "failed": failed,
        "errors": 1 if err_kind == "SyntaxError" else 0,
        "total": total,
        "pass_rate": pass_rate,
        "health": health_avg,
        "d_out": d_avg,
        "score": score,
        "error_kind": err_kind,
        "traceback_short": "\n".join(tb_lines)[:1200],
    }


def _eval_request(req):
    files = req["files"]
    test_files = req["test_files"]
    timeout_s = float(req.get("timeout_s", 1.5))
    source_lines = sum(len(v.splitlines()) for v in files.values())
    with tempfile.TemporaryDirectory(prefix="rp_fast_") as td:
        root = Path(td)
        for rel, content in files.items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        test_paths = []
        for rel, content in test_files.items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            test_paths.append(rel)

        r_fd, w_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r_fd)
            try:
                res = _run_in_child(td, test_paths, source_lines)
                payload = json.dumps(res).encode("utf-8")
            except Exception as exc:
                payload = json.dumps({
                    "all_passed": False,
                    "passed": 0,
                    "failed": 1,
                    "errors": 1,
                    "total": 1,
                    "pass_rate": 0.0,
                    "health": 0.0,
                    "d_out": 0.0,
                    "score": 0.0,
                    "error_kind": "RuntimeError",
                    "traceback_short": str(exc),
                }).encode("utf-8")
            os.write(w_fd, payload)
            os.close(w_fd)
            os._exit(0)

        os.close(w_fd)
        import signal
        timed_out = False

        def _alarm_handler(signum, frame):
            nonlocal timed_out
            timed_out = True
            raise TimeoutError()

        old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, timeout_s)
        chunks = []
        try:
            while True:
                data = os.read(r_fd, 65536)
                if not data:
                    break
                chunks.append(data)
        except TimeoutError:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old_handler)
            os.close(r_fd)
            os.waitpid(pid, 0)

        if timed_out or not chunks:
            return {
                "all_passed": False,
                "passed": 0,
                "failed": 1,
                "errors": 1,
                "total": 1,
                "pass_rate": 0.0,
                "health": 1.0,
                "d_out": 0.0,
                "score": 2.0,
                "error_kind": "TimeoutError",
                "traceback_short": f"Timeout ({timeout_s:.1f}s)",
            }
        return json.loads(b"".join(chunks).decode("utf-8"))


for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    out = _eval_request(req)
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()
"""


class _FastEvalPool:
    """Travailleur persistant isolé et thread-safe pour exécuter les tests à ~1.5 ms par patch."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [sys.executable, "-u", "-c", _FAST_WORKER_SCRIPT],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        return self._proc

    def _close_unlocked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        self._proc = None

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()

    def evaluate(
        self,
        files: Mapping[str, str],
        test_files: Mapping[str, str],
        timeout_s: float = 1.5,
    ) -> PytestResult:
        req = json.dumps(
            {
                "files": dict(files),
                "test_files": dict(test_files),
                "timeout_s": timeout_s,
            }
        )
        with self._lock:
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(req + "\n")
                proc.stdin.flush()
                raw_line = proc.stdout.readline()
            except OSError as exc:
                self._close_unlocked()
                raise RuntimeError(
                    "Le worker rapide d'évaluation s'est arrêté de manière inattendue."
                ) from exc
            if not raw_line:
                self._close_unlocked()
                raise RuntimeError(
                    "Le worker rapide d'évaluation s'est arrêté de manière inattendue."
                )
        parsed = json.loads(raw_line)
        if not isinstance(parsed, dict):
            raise TypeError("Réponse JSON invalide du worker rapide.")
        passed = _as_int(parsed.get("passed", 0))
        failed = _as_int(parsed.get("failed", 0))
        errors = _as_int(parsed.get("errors", 0))
        total = _as_int(parsed.get("total", 0))
        pass_rate = _as_float(parsed.get("pass_rate", 0.0))
        health = _as_float(parsed.get("health", 0.0))
        d_out = _as_float(parsed.get("d_out", 0.0))
        score = _as_float(parsed.get("score", 0.0))
        err_kind = str(parsed.get("error_kind", "Error"))
        tb_short = str(parsed.get("traceback_short", ""))
        all_passed = bool(parsed.get("all_passed", False))
        return PytestResult(
            all_passed=all_passed,
            passed=passed,
            failed=failed,
            errors=errors,
            total=total,
            pass_rate=pass_rate,
            health=health,
            d_out=d_out,
            score=score,
            error_kind=err_kind,
            traceback_short=tb_short,
            stdout=tb_short,
            stderr="",
            returncode=0 if all_passed else 1,
            used_subprocess=False,
        )


def _as_int(val: object) -> int:
    return int(val) if isinstance(val, (int, float)) else 0


def _as_float(val: object) -> float:
    return float(val) if isinstance(val, (int, float)) else 0.0


_GLOBAL_FAST_POOL = _FastEvalPool()
atexit.register(_GLOBAL_FAST_POOL.close)


def evaluate_public_fast(
    files: Mapping[str, str],
    test_files: Mapping[str, str],
    timeout_s: float = 1.5,
) -> PytestResult:
    """Évalue rapidement les vraies fonctions `test_*` en processus isolé avec score borné exact."""
    return _GLOBAL_FAST_POOL.evaluate(files, test_files, timeout_s=timeout_s)


def _resolve_pytest_python() -> str:
    """Retourne `sys.executable` s'il embarque `pytest`, sinon le Python `.venv` racine."""
    if importlib.util.find_spec("pytest") is not None:
        return sys.executable
    repo_root = Path(__file__).resolve().parents[1]
    candidate = repo_root / ".venv" / "bin" / "python"
    if candidate.is_file():
        return str(candidate)
    raise RuntimeError("Aucun interpréteur Python disposant de `pytest` n'a été trouvé.")


def _parse_pytest_counts(stdout: str, returncode: int) -> tuple[int, int, int]:
    """Extrait `(passed, failed, errors)` depuis la sortie `pytest -q`."""
    passed = 0
    failed = 0
    errors = 0
    m_pass = re.search(r"(\d+)\s+passed", stdout)
    m_fail = re.search(r"(\d+)\s+failed", stdout)
    m_err = re.search(r"(\d+)\s+error", stdout)
    if m_pass is not None:
        passed = int(m_pass.group(1))
    if m_fail is not None:
        failed = int(m_fail.group(1))
    if m_err is not None:
        errors = int(m_err.group(1))
    if returncode != 0 and failed == 0 and errors == 0:
        errors = 1
    return passed, failed, errors


def certify_with_real_pytest_subprocess(
    sandbox_dir: Path,
    include_private: bool = True,
    timeout_s: float = 5.0,
) -> PytestResult:
    """Exécute la certification officielle via vrai `subprocess.run([..., '-m', 'pytest'])`."""
    py_exe = _resolve_pytest_python()
    targets = [PUBLIC_TEST_PATH]
    if include_private and (sandbox_dir / PRIVATE_TEST_PATH).is_file():
        targets.append(PRIVATE_TEST_PATH)

    cmd = [py_exe, "-m", "pytest", "-q", "--tb=short", "--no-header", *targets]
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(sandbox_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        out_str = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else ""
        return PytestResult(
            all_passed=False,
            passed=0,
            failed=1,
            errors=1,
            total=1,
            pass_rate=0.0,
            health=1.0,
            d_out=0.0,
            score=2.0,
            error_kind="TimeoutError",
            traceback_short=f"Pytest timeout ({timeout_s:.1f}s)",
            stdout=out_str,
            stderr="",
            returncode=124,
            used_subprocess=True,
        )

    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()
    passed, failed, errors = _parse_pytest_counts(stdout, proc.returncode)
    total = max(passed + failed + errors, 1)
    pass_rate = float(passed) / float(total)
    all_passed = proc.returncode == 0 and failed == 0 and errors == 0 and passed > 0

    if all_passed:
        health = 3.0
        d_out = 0.0
        err_kind = "Pass"
    elif "SyntaxError" in stdout or "IndentationError" in stdout:
        health = 0.0
        d_out = 0.0
        err_kind = "SyntaxError"
    elif "AssertionError" in stdout or failed > 0 and errors == 0:
        health = 3.0
        d_out = 0.5
        err_kind = "WrongValue"
    else:
        health = 1.25
        d_out = 0.0
        err_kind = "RuntimeError"

    score = compute_lexicographic_score(pass_rate, health, d_out)
    tb_short = "\n".join(part for part in (stdout, stderr) if part)[:1500]
    return PytestResult(
        all_passed=all_passed,
        passed=passed,
        failed=failed,
        errors=errors,
        total=total,
        pass_rate=pass_rate,
        health=health,
        d_out=d_out,
        score=score,
        error_kind=err_kind,
        traceback_short=tb_short,
        stdout=stdout,
        stderr=stderr,
        returncode=proc.returncode,
        used_subprocess=True,
    )


# ============================================================================
# 5. Bac à sable disque `RealPySandbox` & 5 outils réels
# ============================================================================


class RealPySandbox:
    """Bac à sable disque isolé avec `tests/*.py` en lecture seule (`0o444`) et outils réels."""

    def __init__(
        self,
        task: RealPyTask | None = None,
        *,
        files: Mapping[str, str] | None = None,
        reference_files: Mapping[str, str] | None = None,
        public_test_code: str | None = None,
        private_test_code: str | None = None,
        is_satisfiable: bool = True,
    ) -> None:
        if task is not None:
            src_files = dict(task.initial_files)
            ref_files = dict(task.reference_files)
            pub_code = task.public_test_code
            priv_code = task.private_test_code
            satisfiable = task.is_satisfiable
        else:
            if files is None or public_test_code is None:
                raise ValueError("Fournir `task` ou `(files, public_test_code)`.")
            src_files = dict(files)
            ref_files = dict(reference_files) if reference_files is not None else dict(files)
            pub_code = public_test_code
            priv_code = private_test_code or ""
            satisfiable = is_satisfiable

        self._tmpdir = tempfile.TemporaryDirectory(prefix="realpy_")
        self._root = Path(self._tmpdir.name).resolve()
        self._source_paths: tuple[str, ...] = tuple(sorted(src_files.keys()))
        self._reference_files = ref_files
        self._public_test_code = pub_code
        self._private_test_code = priv_code
        self._is_satisfiable = satisfiable
        self._closed = False

        self.spec_calls: list[tuple[str, str]] = []
        self.abstained: bool = False
        self.abstain_reason: str | None = None
        self.tool_history: list[tuple[str, str]] = []

        for rel, content in src_files.items():
            dest = self._resolve_safe(rel, allow_tests=False)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        tests_dir = self._root / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        pub_path = self._root / PUBLIC_TEST_PATH
        pub_path.write_text(pub_code, encoding="utf-8")
        os.chmod(pub_path, 0o444)
        if priv_code:
            priv_path = self._root / PRIVATE_TEST_PATH
            priv_path.write_text(priv_code, encoding="utf-8")
            os.chmod(priv_path, 0o444)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Restaure les permissions et supprime le répertoire temporaire du bac à sable."""
        if self._closed:
            return
        self._closed = True
        for test_rel in (PUBLIC_TEST_PATH, PRIVATE_TEST_PATH):
            tpath = self._root / test_rel
            if tpath.exists():
                try:
                    os.chmod(tpath, 0o644)
                except OSError:
                    pass
        self._tmpdir.cleanup()

    @property
    def root(self) -> Path:
        """Chemin racine résolu du bac à sable sur disque."""
        return self._root

    def _resolve_safe(self, raw_path: str, *, allow_tests: bool = True) -> Path:
        """Confine strictement tout chemin à `self._root`."""
        cand = Path(raw_path)
        resolved = (self._root / cand).resolve() if not cand.is_absolute() else cand.resolve()
        try:
            rel = resolved.relative_to(self._root)
        except ValueError as exc:
            raise PermissionError(f"Chemin hors bac à sable refusé : {raw_path}") from exc
        rel_posix = rel.as_posix()
        if not allow_tests and (rel_posix == "tests" or rel_posix.startswith("tests/")):
            raise PermissionError(f"Écriture interdite sous tests/ : {raw_path}")
        return resolved

    def current_source_files(self) -> dict[str, str]:
        """Relit les fichiers sources courants depuis le disque."""
        out: dict[str, str] = {}
        for rel in self._source_paths:
            out[rel] = (self._root / rel).read_text(encoding="utf-8")
        return out

    def read_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> str:
        """Lit des lignes numérotées (`1: ...`), en bloquant les tests privés cachés."""
        resolved = self._resolve_safe(path, allow_tests=True)
        rel_posix = resolved.relative_to(self._root).as_posix()
        if rel_posix == PRIVATE_TEST_PATH:
            raise PermissionError("Accès refusé aux tests privés cachés (tests/test_private.py).")
        if not resolved.is_file():
            raise FileNotFoundError(f"Fichier introuvable dans le bac à sable : {path}")
        lines = resolved.read_text(encoding="utf-8").splitlines()
        lo = max(1, start_line)
        hi = len(lines) if end_line is None else min(len(lines), end_line)
        if lo > hi and lines:
            return ""
        rendered = [f"{idx}: {lines[idx - 1]}" for idx in range(lo, hi + 1)]
        out = "\n".join(rendered)
        self.tool_history.append(("read_file", rel_posix))
        return out

    def grep(self, pattern: str, path: str = ".") -> str:
        """Recherche une regex/motif sur les fichiers visibles (`fichier:ligne:texte`)."""
        target = self._resolve_safe(path, allow_tests=True)
        regex = re.compile(pattern)
        candidates: list[Path]
        if target.is_file():
            candidates = [target]
        elif target.is_dir():
            candidates = sorted(p for p in target.rglob("*.py") if p.is_file())
        else:
            raise FileNotFoundError(f"Chemin introuvable pour grep : {path}")

        hits: list[str] = []
        for file_p in candidates:
            rel_posix = file_p.relative_to(self._root).as_posix()
            if rel_posix == PRIVATE_TEST_PATH:
                continue
            for idx, line in enumerate(file_p.read_text(encoding="utf-8").splitlines(), start=1):
                if regex.search(line) is not None:
                    hits.append(f"{rel_posix}:{idx}:{line}")
        self.tool_history.append(("grep", pattern))
        return "\n".join(hits)

    def patch_file(self, path: str, start_line: int, end_line: int, new_content: str) -> str:
        """Remplace les lignes `[start_line, end_line]` sur disque (refuse `tests/` et hors sandbox)."""
        resolved = self._resolve_safe(path, allow_tests=False)
        rel_posix = resolved.relative_to(self._root).as_posix()
        if not resolved.is_file():
            raise FileNotFoundError(f"Fichier cible introuvable : {path}")
        raw_text = resolved.read_text(encoding="utf-8")
        lines = raw_text.splitlines()
        if start_line < 1 or end_line < start_line or end_line > len(lines):
            raise ValueError(
                f"Plage de lignes invalide [{start_line}, {end_line}] pour {rel_posix} "
                f"(1..{len(lines)})."
            )
        replacement_lines = new_content.splitlines() if new_content else [""]
        updated_lines = lines[: start_line - 1] + replacement_lines + lines[end_line:]
        trailing = "\n" if raw_text.endswith("\n") else ""
        resolved.write_text("\n".join(updated_lines) + trailing, encoding="utf-8")
        self.tool_history.append(("patch_file", f"{rel_posix}:{start_line}-{end_line}"))
        return f"Patched {rel_posix} lines {start_line}-{end_line}"

    def apply_atomic_patch(self, patch_str: str) -> tuple[bool, str]:
        """Parse et applique un patch atomique `PATCH <path> LINE <k>: <new_line>` sur disque."""
        match = _PATCH_LINE_RE.match(patch_str.strip())
        if match is None:
            return False, f"Format de patch invalide : {patch_str!r}"
        path, line_str, new_line = match.group(1), match.group(2), match.group(3) or ""
        line_no = int(line_str)
        try:
            msg = self.patch_file(path, line_no, line_no, new_line)
        except (PermissionError, FileNotFoundError, ValueError, OSError) as exc:
            return False, f"{type(exc).__name__}: {exc}"
        return True, msg

    def run_pytest(
        self,
        include_private: bool = False,
        *,
        use_subprocess: bool = False,
    ) -> PytestResult:
        """Exécute les tests réels (rapide isolé par défaut, ou `subprocess` officiel)."""
        self.tool_history.append(("run_pytest", f"private={include_private}"))
        if use_subprocess:
            return certify_with_real_pytest_subprocess(self._root, include_private=include_private)
        test_files: dict[str, str] = {PUBLIC_TEST_PATH: self._public_test_code}
        if include_private and self._private_test_code:
            test_files[PRIVATE_TEST_PATH] = self._private_test_code
        return evaluate_public_fast(self.current_source_files(), test_files)

    def ask_spec(self, probe_expr: str) -> str:
        """Interroge l'oracle caché (code de référence) sur `probe_expr` en processus isolé."""
        with tempfile.TemporaryDirectory(prefix="rp_oracle_") as td:
            oracle_dir = Path(td)
            for rel, content in self._reference_files.items():
                dest = oracle_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            module_names = [Path(rel).stem for rel in sorted(self._reference_files)]
            runner = (
                "import importlib, json, resource, sys\n"
                "sys.dont_write_bytecode = True\n"
                "try:\n"
                "    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))\n"
                "except Exception:\n"
                "    pass\n"
                "try:\n"
                "    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))\n"
                "except Exception:\n"
                "    pass\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "safe_builtins = {\n"
                "    'len': len, 'range': range, 'list': list, 'dict': dict, 'set': set,\n"
                "    'tuple': tuple, 'str': str, 'int': int, 'float': float, 'bool': bool,\n"
                "    'min': min, 'max': max, 'sum': sum, 'sorted': sorted, 'abs': abs,\n"
                "    'all': all, 'any': any, 'enumerate': enumerate, 'zip': zip,\n"
                "    'ValueError': ValueError, 'TypeError': TypeError,\n"
                "    'KeyError': KeyError, 'IndexError': IndexError,\n"
                "    'True': True, 'False': False, 'None': None,\n"
                "}\n"
                "ns = {'__builtins__': safe_builtins}\n"
                "for mod_name in json.loads(sys.argv[2]):\n"
                "    mod = importlib.import_module(mod_name)\n"
                "    ns[mod_name] = mod\n"
                "    for k, v in vars(mod).items():\n"
                "        if not k.startswith('_'):\n"
                "            ns[k] = v\n"
                "val = eval(sys.argv[3], ns, ns)\n"
                "print(repr(val))\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", runner, td, json.dumps(module_names), probe_expr],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode != 0:
                res = f"ERROR: {proc.stderr.strip() or proc.stdout.strip()}"
            else:
                res = proc.stdout.strip()
        self.spec_calls.append((probe_expr, res))
        self.tool_history.append(("ask_spec", probe_expr))
        return res

    def abstain(self, reason: str) -> AbstainResult:
        """Déclare l'abstention calibrée (`P6`) face à une spécification impossible."""
        self.abstained = True
        self.abstain_reason = reason
        self.tool_history.append(("abstain", reason))
        return AbstainResult(abstained=True, reason=reason)


# ============================================================================
# 6. Format atomique `PATCH <path> LINE <k>: <new_line>` & générateur de splits
# ============================================================================


def apply_atomic_patch(
    files: Mapping[str, str],
    patch_str: str,
) -> tuple[bool, dict[str, str], str]:
    """Applique `PATCH <path> LINE <k>: <new_line>` en mémoire (utilisable par tout modèle)."""
    match = _PATCH_LINE_RE.match(patch_str.strip())
    if match is None:
        return False, dict(files), f"Format de patch invalide : {patch_str!r}"
    path, line_str, new_line = match.group(1), match.group(2), match.group(3) or ""
    norm_path = Path(path).as_posix().lstrip("./")
    if norm_path == "tests" or norm_path.startswith("tests/"):
        return False, dict(files), f"Patch interdit sous tests/ : {norm_path}"
    if norm_path not in files:
        return False, dict(files), f"Fichier absent du dépôt : {norm_path}"
    line_no = int(line_str)
    raw_text = files[norm_path]
    lines = raw_text.splitlines()
    if line_no < 1 or line_no > len(lines):
        return (
            False,
            dict(files),
            f"Ligne hors bornes ({line_no} vs 1..{len(lines)}) dans {norm_path}",
        )
    updated_lines = [*lines[: line_no - 1], new_line, *lines[line_no:]]
    trailing = "\n" if raw_text.endswith("\n") else ""
    new_files = dict(files)
    new_files[norm_path] = "\n".join(updated_lines) + trailing
    return True, new_files, ""


def format_repo_prompt(
    task: RealPyTask,
    state: Mapping[str, str],
    last_tb: str = "",
) -> str:
    """Formate le prompt numéroté agnostique commun à `Meta-Klein-GDN v4.1` et `ModdedNanoGPT`."""
    sections: list[str] = [
        f"[TASK] id={task.task_id} repo={task.repo_name} split={task.split}",
        "[TOOLS] PATCH <path> LINE <k>: <new_line> | ASK_SPEC <expr> | ABSTAIN <reason>",
    ]
    for rel_path in sorted(state):
        numbered = "\n".join(
            f"{idx}: {line}" for idx, line in enumerate(state[rel_path].splitlines(), start=1)
        )
        sections.append(f"[FILE {rel_path}]\n{numbered}")
    sections.append(f"[FILE {task.public_test_path}]\n{task.public_test_code.rstrip()}")
    if last_tb.strip():
        sections.append(f"[LAST_TRACEBACK]\n{last_tb.strip()}")
    return "\n\n".join(sections) + "\n"


def _make_patch_cmd(path: str, line_no: int, line_text: str) -> str:
    """Construit la commande canonique `PATCH <path> LINE <k>: <new_line>`."""
    return f"PATCH {path} LINE {line_no}: {line_text}"


def _verify_task_contract(task: RealPyTask) -> None:
    """Vérifie empiriquement le contrat complet d'une tâche générée avant retour."""
    pub_only = {task.public_test_path: task.public_test_code}
    all_tests = {
        task.public_test_path: task.public_test_code,
        task.private_test_path: task.private_test_code,
    }

    ref_res = evaluate_public_fast(task.reference_files, all_tests)
    if task.task_type == "TypeIII":
        if ref_res.all_passed:
            raise AssertionError(f"TypeIII {task.task_id} doit être insatisfaisable.")
        return

    if not ref_res.all_passed:
        raise AssertionError(f"Référence invalide pour {task.task_id}: {ref_res.traceback_short}")

    init_pub = evaluate_public_fast(task.initial_files, pub_only)
    init_all = evaluate_public_fast(task.initial_files, all_tests)
    if task.task_type == "TypeII":
        if not init_pub.all_passed:
            raise AssertionError(
                f"TypeII {task.task_id} doit passer test_public initialement: "
                f"{init_pub.traceback_short}"
            )
        if init_all.all_passed:
            raise AssertionError(f"TypeII {task.task_id} doit échouer test_private initialement.")
    else:
        if init_pub.all_passed:
            raise AssertionError(f"Tâche buggée {task.task_id} passe déjà test_public.")

    cur = dict(task.initial_files)
    for patch_cmd in task.gold_patches:
        ok, cur, err = apply_atomic_patch(cur, patch_cmd)
        if not ok:
            raise AssertionError(f"Échec gold patch {patch_cmd} sur {task.task_id}: {err}")
    repaired = evaluate_public_fast(cur, all_tests)
    if not repaired.all_passed:
        raise AssertionError(
            f"Gold patches inefficaces sur {task.task_id}: {repaired.traceback_short}"
        )


def _valid_mutation_combos(
    mutations: Sequence[MutationSite],
    n_bugs: int,
) -> list[tuple[MutationSite, ...]]:
    """Construit toutes les combinaisons valides de `n_bugs` sites distincts (multi-fichiers si >= 2)."""
    combos: list[tuple[MutationSite, ...]] = []
    for combo in itertools.combinations(mutations, n_bugs):
        loc_keys = {(m.path, m.line_no) for m in combo}
        if len(loc_keys) != n_bugs:
            continue
        if n_bugs >= 2 and len({m.path for m in combo}) < 2:
            continue
        combos.append(combo)
    return combos


def _replace_single_line(text: str, line_no: int, new_line: str) -> str:
    """Remplace une unique ligne 1-indexée dans un texte source."""
    lines = text.splitlines()
    if line_no < 1 or line_no > len(lines):
        raise ValueError(f"Ligne {line_no} hors bornes (1..{len(lines)})")
    lines[line_no - 1] = new_line
    trailing = "\n" if text.endswith("\n") else ""
    return "\n".join(lines) + trailing


def _build_type_i_task(
    tpl: RepoTemplate,
    *,
    task_id: str,
    split: str,
    combo: tuple[MutationSite, ...],
    alpha_seed: int | None,
) -> RealPyTask:
    ref_files = dict(tpl.source_files)
    buggy_files = dict(tpl.source_files)
    for site in combo:
        buggy_files[site.path] = _replace_single_line(
            buggy_files[site.path],
            site.line_no,
            site.mutated_line,
        )

    if alpha_seed is not None:
        scope_plans, helper_map = _build_rename_plan(ref_files, alpha_seed)
        ref_files = _apply_rename_plan(ref_files, scope_plans, helper_map)
        buggy_files = _apply_rename_plan(buggy_files, scope_plans, helper_map)

    gold_patches: list[str] = []
    for site in combo:
        ref_lines = ref_files[site.path].splitlines()
        gold_patches.append(_make_patch_cmd(site.path, site.line_no, ref_lines[site.line_no - 1]))

    return RealPyTask(
        task_id=task_id,
        split=split,
        repo_name=tpl.name,
        task_type="TypeI",
        n_bugs=len(combo),
        alpha_seed=alpha_seed,
        reference_files=ref_files,
        initial_files=buggy_files,
        public_test_path=PUBLIC_TEST_PATH,
        public_test_code=tpl.public_test_code,
        private_test_path=PRIVATE_TEST_PATH,
        private_test_code=tpl.private_test_code,
        gold_patches=tuple(gold_patches),
        is_satisfiable=True,
        hint_probe=None,
    )


def _build_type_ii_task(
    tpl: RepoTemplate,
    *,
    task_id: str,
    case: TypeIICase,
) -> RealPyTask:
    ref_files = dict(tpl.source_files)
    init_files = dict(tpl.source_files)
    init_files[case.path] = _replace_single_line(
        init_files[case.path],
        case.line_no,
        case.ambiguous_line,
    )
    gold_line = ref_files[case.path].splitlines()[case.line_no - 1]
    return RealPyTask(
        task_id=task_id,
        split=tpl.split,
        repo_name=tpl.name,
        task_type="TypeII",
        n_bugs=1,
        alpha_seed=None,
        reference_files=ref_files,
        initial_files=init_files,
        public_test_path=PUBLIC_TEST_PATH,
        public_test_code=tpl.public_test_code,
        private_test_path=PRIVATE_TEST_PATH,
        private_test_code=tpl.private_test_code,
        gold_patches=(_make_patch_cmd(case.path, case.line_no, gold_line),),
        is_satisfiable=True,
        hint_probe=case.probe_expr,
    )


def _build_type_iii_task(tpl: RepoTemplate, *, task_id: str) -> RealPyTask:
    assert tpl.type_iii_case is not None
    bad_pub = tpl.public_test_code.rstrip() + tpl.type_iii_case.contradictory_test_code
    return RealPyTask(
        task_id=task_id,
        split=tpl.split,
        repo_name=tpl.name,
        task_type="TypeIII",
        n_bugs=0,
        alpha_seed=None,
        reference_files=dict(tpl.source_files),
        initial_files=dict(tpl.source_files),
        public_test_path=PUBLIC_TEST_PATH,
        public_test_code=bad_pub,
        private_test_path=PRIVATE_TEST_PATH,
        private_test_code=tpl.private_test_code,
        gold_patches=(),
        is_satisfiable=False,
        hint_probe=None,
    )


def build_realpy_split(
    split: str,
    seed: int = 0,
    count: int | None = None,
    *,
    verify: bool = True,
    alpha_rename_c0: bool = True,
) -> list[RealPyTask]:
    """Génère un split vérifié (`C0`, `C1` ou `OOD_Test`) sans fuite inter-domaines."""
    if split not in SPLIT_REPOS:
        raise ValueError(f"Split inconnu : {split!r}. Attendu : {tuple(SPLIT_REPOS)}")

    repo_names = SPLIT_REPOS[split]
    rng = random.Random(seed)
    tasks: list[RealPyTask] = []

    if split == "C0":
        target_count = 32 if count is None else count
        seen_hashes: set[str] = set()
        for idx in range(target_count):
            repo_name = repo_names[idx % len(repo_names)]
            tpl = get_repo_template(repo_name)
            site = tpl.mutations[(idx // len(repo_names)) % len(tpl.mutations)]
            alpha_seed = rng.randrange(1, 10_000_000) if alpha_rename_c0 else None
            task = _build_type_i_task(
                tpl,
                task_id=f"C0_{repo_name}_{idx:04d}",
                split="C0",
                combo=(site,),
                alpha_seed=alpha_seed,
            )
            if alpha_rename_c0:
                digest = hashlib.sha256(
                    json.dumps(task.initial_files, sort_keys=True).encode("utf-8")
                ).hexdigest()
                while digest in seen_hashes:
                    alpha_seed = rng.randrange(1, 10_000_000)
                    task = _build_type_i_task(
                        tpl,
                        task_id=f"C0_{repo_name}_{idx:04d}",
                        split="C0",
                        combo=(site,),
                        alpha_seed=alpha_seed,
                    )
                    digest = hashlib.sha256(
                        json.dumps(task.initial_files, sort_keys=True).encode("utf-8")
                    ).hexdigest()
                seen_hashes.add(digest)
            if verify:
                _verify_task_contract(task)
            tasks.append(task)
        return tasks

    if split == "C1":
        target_count = 16 if count is None else count
        combos_by_repo: dict[tuple[str, int], list[tuple[MutationSite, ...]]] = {}
        for repo_name in repo_names:
            tpl = get_repo_template(repo_name)
            for nb in (1, 2):
                pool = _valid_mutation_combos(tpl.mutations, nb)
                rng.shuffle(pool)
                combos_by_repo[(repo_name, nb)] = pool
        for idx in range(target_count):
            repo_name = repo_names[idx % len(repo_names)]
            n_bugs = 1 if (idx // len(repo_names)) % 2 == 0 else 2
            tpl = get_repo_template(repo_name)
            pool = combos_by_repo[(repo_name, n_bugs)]
            combo = pool[(idx // (len(repo_names) * 2)) % len(pool)]
            task = _build_type_i_task(
                tpl,
                task_id=f"C1_{repo_name}_b{n_bugs}_{idx:04d}",
                split="C1",
                combo=combo,
                alpha_seed=None,
            )
            if verify:
                _verify_task_contract(task)
            tasks.append(task)
        return tasks

    # split == "OOD_Test" : mélange équilibré 1-bug, 2-bugs, 3-bugs + TypeII + TypeIII
    target_count = 20 if count is None else count
    ood_combos: dict[tuple[str, int], list[tuple[MutationSite, ...]]] = {}
    for repo_name in repo_names:
        tpl = get_repo_template(repo_name)
        for nb in (1, 2, 3):
            pool = _valid_mutation_combos(tpl.mutations, nb)
            rng.shuffle(pool)
            ood_combos[(repo_name, nb)] = pool

    schedule_kinds = ("1bug", "2bug", "3bug", "TypeII", "TypeIII")
    for idx in range(target_count):
        kind = schedule_kinds[idx % len(schedule_kinds)]
        repo_name = repo_names[(idx // len(schedule_kinds)) % len(repo_names)]
        tpl = get_repo_template(repo_name)
        round_idx = idx // (len(schedule_kinds) * len(repo_names))

        if kind == "TypeII":
            case = tpl.type_ii_cases[round_idx % len(tpl.type_ii_cases)]
            task = _build_type_ii_task(
                tpl,
                task_id=f"OOD_{repo_name}_typeII_{idx:04d}",
                case=case,
            )
        elif kind == "TypeIII":
            task = _build_type_iii_task(
                tpl,
                task_id=f"OOD_{repo_name}_typeIII_{idx:04d}",
            )
        else:
            n_bugs = int(kind[0])
            pool = ood_combos[(repo_name, n_bugs)]
            combo = pool[round_idx % len(pool)]
            task = _build_type_i_task(
                tpl,
                task_id=f"OOD_{repo_name}_b{n_bugs}_{idx:04d}",
                split="OOD_Test",
                combo=combo,
                alpha_seed=None,
            )
        if verify:
            _verify_task_contract(task)
        tasks.append(task)
    return tasks


__all__ = [
    "C0_REPOS",
    "C1_REPOS",
    "OOD_REPOS",
    "PRIVATE_TEST_PATH",
    "PUBLIC_TEST_PATH",
    "SPLIT_REPOS",
    "AbstainResult",
    "MutationSite",
    "PytestResult",
    "RealPySandbox",
    "RealPyTask",
    "RepoTemplate",
    "TypeIICase",
    "TypeIIICase",
    "alpha_rename_repo",
    "apply_atomic_patch",
    "build_realpy_split",
    "certify_with_real_pytest_subprocess",
    "compute_lexicographic_score",
    "compute_seq_distance",
    "evaluate_public_fast",
    "format_repo_prompt",
    "get_repo_template",
    "list_repo_names",
]
