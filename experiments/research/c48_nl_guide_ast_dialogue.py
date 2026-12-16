"""C48 — Guide Markdown brut → Synthèse d'AST (pipelines, `if/else`, multi-arguments) + `P2` + Dialogue actif `<EOT>`.

100 % Python stdlib, 0 réseau de neurones, 0 exemple de programme composé dans le guide, Kraft = 1 exact (`D5`).
Unifie les briques validées (`P2` C46, `P6` C44, `P9/P10/P11` C47) en un moteur complet :
1. **Ingestion 1-shot d'un vrai guide texte/Markdown (`P8`)** : parse automatiquement les blocs ```python```
   via `ast.parse`, extrait signatures, types et docstrings FR, compile les fonctions réelles (`exec`).
2. **Espace d'AST riche (0 exemple composé)** :
   - pipelines unaires sur listes (`list[int] -> list[int] | int`),
   - branchements conditionnels `if pred(x): branch_a(x) else: branch_b(x)` (`int -> int`),
   - fonctions multi-arguments `(a: int, b: int) -> int` et `(xs: list[int], k: int) -> list[int] | int`.
3. **Prior linguistique + MDL (Kraft = 1 exact)** :
   `P_0(AST | q, guide) ∝ 2^{-L_MDL(AST)} · exp(β · score_lang(AST | q))`, couplé à `P2` (`C46`, 0 bruit
   en entraînement) pour comprendre les requêtes bruitées/SMS (*« gard les nombr pair... »*).
4. **Dialogue actif `IG` (`P6` + `P10` + `P11` + `P9`)** :
   pose uniquement les questions/tests d'information maximale `x* = argmax_x IG(x | h)` pour lever toute
   ambiguïté résiduelle, assemble la fonction Python exécutable, répond avec `<EOT>`, et gère les
   modifications incrémentales en dialogue multi-tours.

Usage :
    uv run python -u -m experiments.research.c48_nl_guide_ast_dialogue
"""

from __future__ import annotations

import ast
import json
import math
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from experiments.research.c46_p2_phonetic_z_tool import (
    BayesianNoisyChannelP2,
    LearnedG2P,
    levenshtein,
    load_lexique_ortho_phon,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "experiments" / "research" / "results" / "c48b_nl_guide_ast_dialogue.json"

# ---------------------------------------------------------------------------
# 1. Vrai guide utilisateur en Markdown brut (ZERO exemple de programme composé !)
# ---------------------------------------------------------------------------

GUIDE_MARKDOWN = """
# Guide du mini-SDK de calcul (primitives atomiques uniquement)

Ce guide décrit les briques élémentaires disponibles. Aucun programme composé n'est montré.

## Prédicats sur entiers

```python
def is_even(x: int) -> bool:
    \"\"\"Vérifie si le nombre entier est pair.\"\"\"
    return x % 2 == 0

def is_positive(x: int) -> bool:
    \"\"\"Vérifie si le nombre entier est strictement positif.\"\"\"
    return x > 0

def is_zero(x: int) -> bool:
    \"\"\"Vérifie si le nombre entier est nul ou égal à zéro.\"\"\"
    return x == 0
```

## Transformations d'entiers

```python
def inc(x: int) -> int:
    \"\"\"Ajoute un au nombre entier.\"\"\"
    return x + 1

def dec(x: int) -> int:
    \"\"\"Retire un ou enlève un au nombre entier.\"\"\"
    return x - 1

def double(x: int) -> int:
    \"\"\"Double ou multiplie par deux le nombre entier.\"\"\"
    return x * 2

def square(x: int) -> int:
    \"\"\"Met au carré le nombre entier.\"\"\"
    return x * x

def negate(x: int) -> int:
    \"\"\"Inverse le signe ou rend négatif le nombre entier.\"\"\"
    return -x

def abs_val(x: int) -> int:
    \"\"\"Prend la valeur absolue du nombre entier.\"\"\"
    return abs(x)
```

## Opérations binaires sur deux entiers

```python
def add(a: int, b: int) -> int:
    \"\"\"Additionne ou fait la somme de deux nombres entiers.\"\"\"
    return a + b

def sub(a: int, b: int) -> int:
    \"\"\"Soustrait le second nombre entier du premier (différence).\"\"\"
    return a - b

def mul(a: int, b: int) -> int:
    \"\"\"Multiplie deux nombres entiers (produit).\"\"\"
    return a * b
```

## Primitives sur listes d'entiers

```python
def keep_even(xs: list[int]) -> list[int]:
    \"\"\"Garde ou filtre uniquement les nombres pairs de la liste.\"\"\"
    return [v for v in xs if v % 2 == 0]

def keep_pos(xs: list[int]) -> list[int]:
    \"\"\"Garde ou filtre uniquement les nombres positifs de la liste.\"\"\"
    return [v for v in xs if v > 0]

def map_square(xs: list[int]) -> list[int]:
    \"\"\"Met au carré chaque élément de la liste.\"\"\"
    return [v * v for v in xs]

def map_double(xs: list[int]) -> list[int]:
    \"\"\"Double chaque élément de la liste.\"\"\"
    return [v * 2 for v in xs]

def sort_asc(xs: list[int]) -> list[int]:
    \"\"\"Trie la liste par ordre croissant.\"\"\"
    return sorted(xs)

def reverse_list(xs: list[int]) -> list[int]:
    \"\"\"Inverse ou retourne l'ordre de la liste (décroissant après tri).\"\"\"
    return list(reversed(xs))

def sum_list(xs: list[int]) -> int:
    \"\"\"Calcule la somme totale des éléments de la liste.\"\"\"
    return sum(xs)

def count_list(xs: list[int]) -> int:
    \"\"\"Compte le nombre d'éléments ou la longueur de la liste.\"\"\"
    return len(xs)

def max_or_zero(xs: list[int]) -> int:
    \"\"\"Retourne le maximum ou le plus grand élément de la liste (zéro si vide).\"\"\"
    return max(xs) if xs else 0
```

## Primitives sur liste avec paramètre entier

```python
def keep_gt(xs: list[int], k: int) -> list[int]:
    \"\"\"Garde uniquement les éléments de la liste strictement supérieurs au seuil.\"\"\"
    return [v for v in xs if v > k]

def scale_list(xs: list[int], k: int) -> list[int]:
    \"\"\"Multiplie chaque élément de la liste par le facteur donné.\"\"\"
    return [v * k for v in xs]
```
"""

# ---------------------------------------------------------------------------
# 2. Ingestion automatique du guide Markdown (AST Python réel + profil lexical)
# ---------------------------------------------------------------------------

WORD_RE = re.compile(r"[a-zàâäéèêëîïôöùûüç]+", re.IGNORECASE)
STOPWORDS_FR = frozenset(
    {
        "le",
        "la",
        "les",
        "un",
        "une",
        "des",
        "du",
        "de",
        "d",
        "au",
        "aux",
        "en",
        "et",
        "ou",
        "ce",
        "cette",
        "ces",
        "qui",
        "que",
        "est",
        "par",
        "pour",
        "sur",
        "dans",
        "avec",
        "sans",
        "puis",
        "ensuite",
        "alors",
        "donne",
        "moi",
        "fait",
        "fais",
        "faire",
        "chaque",
        "liste",
        "nombre",
        "nombres",
        "entier",
        "entiers",
        "element",
        "elements",
        "élément",
        "éléments",
        "vérifie",
        "verifie",
        "retourne",
        "calcule",
        "prend",
        "donné",
    }
)


def strip_accents(s: str) -> str:
    """Normalisation simple sans accent pour l'appariement lexical."""
    trans = str.maketrans("àâäéèêëîïôöùûüç", "aaaeeeeiioouuuc")
    return s.lower().translate(trans)


def stem_fr(w: str) -> str:
    """Racine morphologique légère (pure suffixation, sans liste métier)."""
    s = strip_accents(w)
    for suf in ("ement", "ation", "er", "es", "s", "e"):
        if len(s) > len(suf) + 3 and s.endswith(suf):
            return s[: -len(suf)]
    return s


def extract_words(text: str) -> list[str]:
    """Extrait les mots alphabétiques en minuscules d'un texte français."""
    return [m.group(0).lower() for m in WORD_RE.finditer(text)]


@dataclass(frozen=True)
class GuidePrimitive:
    """Primitive extraite automatiquement d'un guide Markdown + code Python."""

    name: str
    param_types: tuple[str, ...]
    return_type: str
    docstring: str
    doc_stems: frozenset[str]
    fn: Callable[..., object]
    cost_bits: float


def ingest_markdown_guide(markdown: str) -> list[GuidePrimitive]:
    """Extrait, analyse par `ast.parse` et compile réellement les primitives du guide Markdown."""
    code_blocks = re.findall(r"```python\s*(.*?)```", markdown, flags=re.DOTALL)
    full_code = "\n\n".join(code_blocks)
    tree = ast.parse(full_code)
    namespace: dict[str, object] = {}
    exec(compile(tree, "<guide_markdown>", "exec"), {}, namespace)

    primitives: list[GuidePrimitive] = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        p_types = tuple(
            ast.unparse(arg.annotation) if arg.annotation is not None else "object"
            for arg in node.args.args
        )
        r_type = ast.unparse(node.returns) if node.returns is not None else "object"
        doc = ast.get_docstring(node) or ""
        raw_words = extract_words(doc) + [tok for tok in node.name.split("_") if len(tok) > 1]
        stems = frozenset(stem_fr(w) for w in raw_words if w not in STOPWORDS_FR and len(w) > 1)
        fn_obj = namespace[node.name]
        if not callable(fn_obj):
            continue
        # Coût MDL léger basé sur l'arité (plus d'arguments = coût légèrement supérieur)
        cost = 2.5 + 0.5 * (len(p_types) - 1)
        primitives.append(
            GuidePrimitive(
                name=node.name,
                param_types=p_types,
                return_type=r_type,
                docstring=doc,
                doc_stems=stems,
                fn=fn_obj,
                cost_bits=cost,
            )
        )
    return primitives


# ---------------------------------------------------------------------------
# 3. Espace d'AST typés (pipelines, branchements if/else, multi-arguments)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProgramAST:
    """Programme assemblé (AST) depuis les primitives du guide, compilable en Python."""

    kind: str  # "list_pipe" | "if_else" | "bin_int" | "list_k"
    signature: str
    code: str
    used_primitives: tuple[str, ...]
    cost_bits: float
    fn: Callable[..., object]


def _compile_expr(params: str, expr: str, ns: dict[str, object]) -> Callable[..., object]:
    """Compile réellement une fonction Python `def f(<params>): return <expr>`."""
    src = f"def _synth_fn({params}):\n    return {expr}\n"
    local_ns: dict[str, object] = {}
    exec(compile(src, "<synthesized_ast>", "exec"), ns, local_ns)
    fn = local_ns["_synth_fn"]
    if not callable(fn):
        raise RuntimeError("La fonction compilée n'est pas appelable")
    return fn


def build_ast_spaces(primitives: list[GuidePrimitive]) -> dict[str, list[ProgramAST]]:
    """Construit les 4 familles d'AST typés uniquement depuis les signatures du guide."""
    ns: dict[str, object] = {p.name: p.fn for p in primitives}
    preds = [p for p in primitives if p.param_types == ("int",) and p.return_type == "bool"]
    int_un = [p for p in primitives if p.param_types == ("int",) and p.return_type == "int"]
    int_bin = [p for p in primitives if p.param_types == ("int", "int") and p.return_type == "int"]
    list_to_list = [
        p for p in primitives if p.param_types == ("list[int]",) and p.return_type == "list[int]"
    ]
    list_to_int = [
        p for p in primitives if p.param_types == ("list[int]",) and p.return_type == "int"
    ]
    list_k_to_list = [
        p
        for p in primitives
        if p.param_types == ("list[int]", "int") and p.return_type == "list[int]"
    ]

    # Famille 1 : pipelines sur listes (profondeur 1 à 3)
    list_pipes: list[ProgramAST] = []
    # Profondeur 1
    for p1 in list_to_list + list_to_int:
        expr = f"{p1.name}(x)"
        list_pipes.append(
            ProgramAST(
                "list_pipe",
                p1.name,
                f"def f(x): return {expr}",
                (p1.name,),
                p1.cost_bits,
                _compile_expr("x", expr, ns),
            )
        )
    # Profondeur 2
    for p1 in list_to_list:
        for p2 in list_to_list + list_to_int:
            if p2.name == p1.name:
                continue
            expr = f"{p2.name}({p1.name}(x))"
            list_pipes.append(
                ProgramAST(
                    "list_pipe",
                    f"{p1.name} |> {p2.name}",
                    f"def f(x): return {expr}",
                    (p1.name, p2.name),
                    p1.cost_bits + p2.cost_bits,
                    _compile_expr("x", expr, ns),
                )
            )
    # Profondeur 3
    for p1 in list_to_list:
        for p2 in list_to_list:
            if p2.name == p1.name:
                continue
            for p3 in list_to_list + list_to_int:
                if p3.name == p2.name:
                    continue
                expr = f"{p3.name}({p2.name}({p1.name}(x)))"
                list_pipes.append(
                    ProgramAST(
                        "list_pipe",
                        f"{p1.name} |> {p2.name} |> {p3.name}",
                        f"def f(x): return {expr}",
                        (p1.name, p2.name, p3.name),
                        p1.cost_bits + p2.cost_bits + p3.cost_bits,
                        _compile_expr("x", expr, ns),
                    )
                )
        for p2 in list_to_int:
            for p3 in int_un:
                expr = f"{p3.name}({p2.name}({p1.name}(x)))"
                list_pipes.append(
                    ProgramAST(
                        "list_pipe",
                        f"{p1.name} |> {p2.name} |> {p3.name}",
                        f"def f(x): return {expr}",
                        (p1.name, p2.name, p3.name),
                        p1.cost_bits + p2.cost_bits + p3.cost_bits,
                        _compile_expr("x", expr, ns),
                    )
                )

    # Famille 2 : branchements conditionnels `if pred(x): a(x) else: b(x)`
    if_elses: list[ProgramAST] = []
    # Inclut l'identité "x" comme branche possible (coût 1.0 bit)
    branches: list[tuple[str, str, tuple[str, ...], float]] = [("id", "x", (), 1.0)]
    for p in int_un:
        branches.append((p.name, f"{p.name}(x)", (p.name,), p.cost_bits))
    for pr in preds:
        for n1, e1, u1, c1 in branches:
            for n2, e2, u2, c2 in branches:
                if n1 == n2:
                    continue
                expr = f"({e1} if {pr.name}(x) else {e2})"
                if_elses.append(
                    ProgramAST(
                        "if_else",
                        f"if {pr.name} then {n1} else {n2}",
                        f"def f(x): return {expr}",
                        (pr.name, *u1, *u2),
                        1.5 + pr.cost_bits + c1 + c2,
                        _compile_expr("x", expr, ns),
                    )
                )

    # Famille 3 : multi-arguments sur deux entiers `(a, b) -> int`
    bin_ints: list[ProgramAST] = []
    arg_exprs_a: list[tuple[str, str, tuple[str, ...], float]] = [("a", "a", (), 1.0)] + [
        (f"{p.name}(a)", f"{p.name}(a)", (p.name,), p.cost_bits) for p in int_un
    ]
    arg_exprs_b: list[tuple[str, str, tuple[str, ...], float]] = [("b", "b", (), 1.0)] + [
        (f"{p.name}(b)", f"{p.name}(b)", (p.name,), p.cost_bits) for p in int_un
    ]
    for op in int_bin:
        for na, ea, ua, ca in arg_exprs_a:
            for nb, eb, ub, cb in arg_exprs_b:
                expr = f"{op.name}({ea}, {eb})"
                bin_ints.append(
                    ProgramAST(
                        "bin_int",
                        f"{op.name}({na}, {nb})",
                        f"def f(a, b): return {expr}",
                        (*ua, *ub, op.name),
                        op.cost_bits + ca + cb,
                        _compile_expr("a, b", expr, ns),
                    )
                )

    # Famille 4 : multi-arguments `(xs, k) -> list[int] | int`
    list_ks: list[ProgramAST] = []
    # 1 étape `(xs, k)` puis 0..2 étapes unaires
    for pk in list_k_to_list:
        expr1 = f"{pk.name}(xs, k)"
        list_ks.append(
            ProgramAST(
                "list_k",
                pk.name,
                f"def f(xs, k): return {expr1}",
                (pk.name,),
                pk.cost_bits,
                _compile_expr("xs, k", expr1, ns),
            )
        )
        for p2 in list_to_list + list_to_int:
            expr2 = f"{p2.name}({expr1})"
            list_ks.append(
                ProgramAST(
                    "list_k",
                    f"{pk.name} |> {p2.name}",
                    f"def f(xs, k): return {expr2}",
                    (pk.name, p2.name),
                    pk.cost_bits + p2.cost_bits,
                    _compile_expr("xs, k", expr2, ns),
                )
            )
        for p2 in list_to_list:
            for p3 in list_to_list + list_to_int:
                if p3.name == p2.name:
                    continue
                expr3 = f"{p3.name}({p2.name}({expr1}))"
                list_ks.append(
                    ProgramAST(
                        "list_k",
                        f"{pk.name} |> {p2.name} |> {p3.name}",
                        f"def f(xs, k): return {expr3}",
                        (pk.name, p2.name, p3.name),
                        pk.cost_bits + p2.cost_bits + p3.cost_bits,
                        _compile_expr("xs, k", expr3, ns),
                    )
                )
        for pk2 in list_k_to_list:
            if pk2.name == pk.name:
                continue
            expr_kk = f"{pk2.name}({expr1}, k)"
            list_ks.append(
                ProgramAST(
                    "list_k",
                    f"{pk.name} |> {pk2.name}",
                    f"def f(xs, k): return {expr_kk}",
                    (pk.name, pk2.name),
                    pk.cost_bits + pk2.cost_bits,
                    _compile_expr("xs, k", expr_kk, ns),
                )
            )
            for p3 in list_to_int:
                expr_kk3 = f"{p3.name}({expr_kk})"
                list_ks.append(
                    ProgramAST(
                        "list_k",
                        f"{pk.name} |> {pk2.name} |> {p3.name}",
                        f"def f(xs, k): return {expr_kk3}",
                        (pk.name, pk2.name, p3.name),
                        pk.cost_bits + pk2.cost_bits + p3.cost_bits,
                        _compile_expr("xs, k", expr_kk3, ns),
                    )
                )

    return {
        "list_pipe": list_pipes,
        "if_else": if_elses,
        "bin_int": bin_ints,
        "list_k": list_ks,
    }


# ---------------------------------------------------------------------------
# 4. Prior bayésien linguistique + P2 + MDL (Kraft = 1 exact) & Dialogue actif IG
# ---------------------------------------------------------------------------


class NaturalLanguageASTPrior:
    """Calcule `P_0(AST | requête_FR, guide)` avec Kraft = 1 exact, avec ou sans `P2`."""

    def __init__(
        self,
        primitives: list[GuidePrimitive],
        p2: BayesianNoisyChannelP2 | None,
    ) -> None:
        self.prim_by_name = {p.name: p for p in primitives}
        self.p2 = p2
        # IDF des stems sur l'ensemble des docstrings du guide (0 règle codée en dur)
        df: Counter[str] = Counter()
        for p in primitives:
            for st in p.doc_stems:
                df[st] += 1
        n_docs = len(primitives)
        self.idf: dict[str, float] = {
            st: math.log((n_docs + 1.0) / (cnt + 0.5)) + 0.5 for st, cnt in df.items()
        }
        # Vocabulaire propre du guide + prononciation (Lexique 3.83 ou G2P appris) pour P2 + P8
        lex_phon: dict[str, str] = {}
        if p2 is not None:
            for w, ph, _ in p2.vocab:
                lex_phon[w] = ph
        self.guide_words: set[str] = set()
        self.guide_phon: dict[str, str] = {}
        for p in primitives:
            for w in extract_words(p.docstring):
                self.guide_words.add(w)
                if p2 is not None and w not in self.guide_phon:
                    self.guide_phon[w] = lex_phon.get(w, p2.g2p.predict(w))

    def normalize_query(self, query: str, use_p2: bool) -> tuple[list[str], list[str]]:
        """Normalise la requête en stems via `P2` conditionné par le prior du guide (`P2 + P8`)."""
        words = extract_words(query)
        repaired: list[str] = []
        for w in words:
            if w in STOPWORDS_FR or len(w) <= 1:
                continue
            if use_p2 and self.p2 is not None and w not in self.guide_words:
                # Inversion bayésienne P(w_g | w_tilde, guide) sur les mots du guide (orthographe + G2P)
                ph_q = self.p2.g2p.predict(w)
                best_g = w
                best_like = 0.0
                for gw, gph in self.guide_phon.items():
                    if gw in STOPWORDS_FR or len(gw) <= 1:
                        continue
                    d_ed = levenshtein(w, gw, max_d=3)
                    d_ph = levenshtein(ph_q, gph, max_d=2)
                    if d_ed > 3 and d_ph > 2:
                        continue
                    like_ed = math.exp(-3.0 * d_ed) if d_ed <= 3 else 1e-9
                    like_ph = math.exp(-4.0 * d_ph) if d_ph <= 2 else 1e-9
                    like = 0.25 * like_ed + 0.75 * like_ph
                    if like > best_like:
                        best_like = like
                        best_g = gw
                if best_like >= 0.012:
                    repaired.append(best_g)
                elif w not in self.p2.word_set:
                    top5, _, _ = self.p2.infer(w, use_phonetic=True)
                    repaired.append(top5[0][0] if top5 else w)
                else:
                    repaired.append(w)
            else:
                repaired.append(w)
        stems = [stem_fr(w) for w in repaired if w not in STOPWORDS_FR and len(w) > 1]
        return repaired, stems

    def build_prior(
        self,
        programs: list[ProgramAST],
        query: str | None,
        use_p2: bool = False,
        beta_lang: float = 1.25,
        prev_ast: ProgramAST | None = None,
        beta_edit: float = 1.5,
    ) -> tuple[list[float], float, list[str]]:
        """Retourne `(probs, kraft_err, repaired_words)` avec Kraft = 1 exact."""
        if query is None:
            log_w = [-p.cost_bits * math.log(2.0) for p in programs]
            repaired: list[str] = []
        else:
            repaired, q_stems = self.normalize_query(query, use_p2=use_p2)
            q_set = set(q_stems)
            q_pos: dict[str, int] = {}
            for idx, st in enumerate(q_stems):
                if st not in q_pos:
                    q_pos[st] = idx

            # Score lexical + position moyenne de chaque primitive dans la requête
            prim_score: dict[str, float] = {}
            prim_pos: dict[str, float] = {}
            for name, prim in self.prim_by_name.items():
                matched = prim.doc_stems & q_set
                sc = sum(self.idf.get(st, 1.0) for st in matched)
                prim_score[name] = sc
                if matched:
                    prim_pos[name] = sum(q_pos[st] for st in matched) / len(matched)

            log_w = []
            prev_set = set(prev_ast.used_primitives) if prev_ast is not None else set()
            for prog in programs:
                # Score linguistique : couverture des primitives mentionnées + pénalité des non mentionnées
                used = prog.used_primitives
                hit = sum(prim_score.get(u, 0.0) for u in set(used))
                unmentioned = sum(1.0 for u in used if prim_score.get(u, 0.0) == 0.0)
                # Cohérence d'ordre relatif entre primitives mentionnées (ex. "pair puis carré puis somme")
                order_bonus = 0.0
                pos_seq = [prim_pos[u] for u in used if u in prim_pos]
                for i in range(len(pos_seq) - 1):
                    if pos_seq[i] <= pos_seq[i + 1]:
                        order_bonus += 0.6
                    else:
                        order_bonus -= 0.4
                lang_sc = hit - 0.85 * unmentioned + order_bonus
                # En dialogue incrémental, favorise la conservation des primitives non contredites
                edit_bonus = 0.0
                if prev_set:
                    kept = len(set(used) & prev_set)
                    edit_bonus = beta_edit * kept
                log_w.append(-prog.cost_bits * math.log(2.0) + beta_lang * lang_sc + edit_bonus)

        m = max(log_w)
        ws = [math.exp(v - m) for v in log_w]
        z = sum(ws)
        probs = [w / z for w in ws]
        kraft_err = abs(sum(probs) - 1.0)
        return probs, kraft_err, repaired


def _call_prog(fn: Callable[..., object], inp: object) -> object:
    """Appelle un programme unaire ou multi-arguments `(tuple)`."""
    if isinstance(inp, tuple):
        return fn(*inp)
    return fn(inp)


def _freeze(val: object) -> object:
    """Rend une sortie hashable (`list -> tuple`)."""
    if isinstance(val, list):
        return tuple(val)
    return val


@dataclass(frozen=True)
class DialogueResult:
    """Résultat typé d'une session de synthèse + dialogue actif `IG`."""

    exact_0shot: float
    exact_entrees_cachees: float
    nb_questions: int
    programme_code: str
    programme_signature: str
    kraft_max_ecart: float
    trace: list[dict[str, object]]
    best_ast: ProgramAST


def discover_via_active_dialogue(
    programs: list[ProgramAST],
    prior: list[float],
    hidden_fn: Callable[..., object],
    query_pool: list[object],
    hidden_inputs: list[object],
    max_turns: int = 10,
) -> DialogueResult:
    """Boucle active `P6 + P10 + P11 + P9` : 0-shot puis questions `argmax IG(x | h)` jusqu'à convergence."""
    # Vérifie d'abord la précision 0-shot du top-1 avant tout test
    best_0_idx = max(range(len(programs)), key=lambda i: prior[i])
    best_0 = programs[best_0_idx]
    exact_0shot = sum(
        1 for x in hidden_inputs if _call_prog(best_0.fn, x) == _call_prog(hidden_fn, x)
    ) / len(hidden_inputs)

    # Pré-calcule les sorties sur le pool de questions
    outputs: list[list[object]] = [
        [_freeze(_call_prog(p.fn, x)) for x in query_pool] for p in programs
    ]

    alive = list(range(len(programs)))
    post = list(prior)
    tested: set[int] = set()
    trace: list[dict[str, object]] = []
    max_kraft_err = 0.0

    for turn in range(1, max_turns + 1):
        # Critère d'arrêt P6/P9 : postérieur >= 0,99 OU tous les survivants sont équivalents sur le pool
        top_i = max(alive, key=lambda i: post[i])
        if post[top_i] >= 0.99 or len(alive) == 1:
            break

        best_q = -1
        best_ig = -1.0
        for q_idx in range(len(query_pool)):
            if q_idx in tested:
                continue
            by_y: dict[object, float] = defaultdict(float)
            for i in alive:
                by_y[outputs[i][q_idx]] += post[i]
            if len(by_y) <= 1:
                continue
            ig = -sum(py * math.log2(py) for py in by_y.values() if py > 0.0)
            if ig > best_ig:
                best_ig = ig
                best_q = q_idx

        if best_q < 0 or best_ig <= 1e-12:
            break

        tested.add(best_q)
        x_q = query_pool[best_q]
        y_obs = _freeze(_call_prog(hidden_fn, x_q))

        new_alive = [i for i in alive if outputs[i][best_q] == y_obs]
        if not new_alive:
            break
        alive = new_alive
        z = sum(post[i] for i in alive)
        for i in alive:
            post[i] /= z
        max_kraft_err = max(max_kraft_err, abs(sum(post[i] for i in alive) - 1.0))

        top_i = max(alive, key=lambda i: post[i])
        trace.append(
            {
                "tour": turn,
                "question_IG": f"Sur l'entrée {x_q!r}, quel résultat attends-tu ?",
                "IG_bits": round(best_ig, 3),
                "reponse_oracle": list(y_obs) if isinstance(y_obs, tuple) else y_obs,
                "hypotheses_survivantes": len(alive),
                "meilleur_AST": programs[top_i].signature,
                "p_post": round(post[top_i], 4),
            }
        )

    best_idx = max(alive, key=lambda i: post[i])
    best_prog = programs[best_idx]
    exact_hidden = sum(
        1 for x in hidden_inputs if _call_prog(best_prog.fn, x) == _call_prog(hidden_fn, x)
    ) / len(hidden_inputs)

    return DialogueResult(
        exact_0shot=round(exact_0shot, 4),
        exact_entrees_cachees=round(exact_hidden, 4),
        nb_questions=len(trace),
        programme_code=best_prog.code,
        programme_signature=best_prog.signature,
        kraft_max_ecart=max_kraft_err,
        trace=trace,
        best_ast=best_prog,
    )


# ---------------------------------------------------------------------------
# 5. Banc de 15 tâches inédites (5 list_pipe, 5 if_else, 5 multi-arguments)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NLCodeTask:
    """Tâche de synthèse depuis guide Markdown + demande FR propre / bruitée."""

    name: str
    family: str
    query_clean: str
    query_noisy: str
    hidden_fn: Callable[..., object]


def _as_int(v: object) -> int:
    if not isinstance(v, int) or isinstance(v, bool):
        raise TypeError("int attendu")
    return v


def _as_list(v: object) -> list[int]:
    if not isinstance(v, list):
        raise TypeError("list[int] attendu")
    return [_as_int(x) for x in v]


def main() -> None:
    t0 = time.time()

    # 1. Ingestion automatique du guide Markdown brut
    primitives = ingest_markdown_guide(GUIDE_MARKDOWN)
    spaces = build_ast_spaces(primitives)
    print(
        f"[C48] Guide Markdown ingéré (0 exemple) : {len(primitives)} primitives | "
        f"ASTs: list_pipe={len(spaces['list_pipe'])}, if_else={len(spaces['if_else'])}, "
        f"bin_int={len(spaces['bin_int'])}, list_k={len(spaces['list_k'])}",
        flush=True,
    )

    # 2. Apprentissage du canal phonétique P2 sur Lexique 3.83 propre uniquement (0 bruit)
    lex_items = load_lexique_ortho_phon(max_words=25_000)
    g2p = LearnedG2P()
    g2p.fit(lex_items)
    p2 = BayesianNoisyChannelP2(lex_items, g2p)
    prior_engine = NaturalLanguageASTPrior(primitives, p2)

    # 3. 15 tâches inédites (5 list_pipe, 5 if_else, 5 multi-arguments)
    tasks: list[NLCodeTask] = [
        # 5 pipelines sur listes
        NLCodeTask(
            "sum(map_square(keep_even(x)))",
            "list_pipe",
            "Garde les nombres pairs, mets chaque élément au carré puis calcule la somme.",
            "gard les nombr pair, met chak elemen au caré pui calcul la som",
            lambda xs: sum(v * v for v in _as_list(xs) if v % 2 == 0),
        ),
        NLCodeTask(
            "reverse_list(sort_asc(keep_pos(x)))",
            "list_pipe",
            "Garde les nombres positifs, trie par ordre croissant puis inverse l'ordre.",
            "gard les nombr positif, tri par ordr croisan pui invers lordr",
            lambda xs: sorted((v for v in _as_list(xs) if v > 0), reverse=True),
        ),
        NLCodeTask(
            "double(count_list(keep_pos(x)))",
            "list_pipe",
            "Filtre les nombres positifs, compte le nombre d'éléments puis double le résultat.",
            "filtr les nombr positif, kont le nombr delemen pui doubl le resulta",
            lambda xs: len([v for v in _as_list(xs) if v > 0]) * 2,
        ),
        NLCodeTask(
            "max_or_zero(map_square(keep_even(x)))",
            "list_pipe",
            "Garde les nombres pairs, mets au carré puis retourne le maximum.",
            "gard les nombr pair, met au caré pui retourn le maximom",
            lambda xs: max([v * v for v in _as_list(xs) if v % 2 == 0], default=0),
        ),
        NLCodeTask(
            "inc(sum_list(keep_even(x)))",
            "list_pipe",
            "Filtre les nombres pairs, calcule la somme puis ajoute un.",
            "filtr les nombr pair, calcul la som pui ajout un",
            lambda xs: sum(v for v in _as_list(xs) if v % 2 == 0) + 1,
        ),
        # 5 branchements conditionnels if/else
        NLCodeTask(
            "if is_even(x): double(x) else: inc(x)",
            "if_else",
            "Si le nombre est pair double le, sinon ajoute un.",
            "si le nombr es pair doubl le, sinon ajout un",
            lambda x: _as_int(x) * 2 if _as_int(x) % 2 == 0 else _as_int(x) + 1,
        ),
        NLCodeTask(
            "if is_positive(x): square(x) else: negate(x)",
            "if_else",
            "Si le nombre est positif mets au carré, sinon inverse le signe.",
            "si le nombr es positif met au caré, sinon invers le sign",
            lambda x: _as_int(x) ** 2 if _as_int(x) > 0 else -_as_int(x),
        ),
        NLCodeTask(
            "if is_zero(x): inc(x) else: double(x)",
            "if_else",
            "Si le nombre est zéro ajoute un, sinon double le.",
            "si le nombr es zéro ajout un, sinon doubl le",
            lambda x: 1 if _as_int(x) == 0 else _as_int(x) * 2,
        ),
        NLCodeTask(
            "if is_even(x): dec(x) else: abs_val(x)",
            "if_else",
            "Si le nombre est pair retire un, sinon prends la valeur absolue.",
            "si le nombr es pair retir un, sinon pren la valeur absolu",
            lambda x: _as_int(x) - 1 if _as_int(x) % 2 == 0 else abs(_as_int(x)),
        ),
        NLCodeTask(
            "if is_positive(x): dec(x) else: inc(x)",
            "if_else",
            "Si le nombre est positif enlève un, sinon ajoute un.",
            "si le nombr es positif enlev un, sinon ajout un",
            lambda x: _as_int(x) - 1 if _as_int(x) > 0 else _as_int(x) + 1,
        ),
        # 5 multi-arguments (3 bin_int + 2 list_k)
        NLCodeTask(
            "add(square(a), double(b))",
            "bin_int",
            "Mets le premier au carré, double le second puis additionne les deux.",
            "met le premié au caré, doubl le segon pui adision les deu",
            lambda a, b: _as_int(a) ** 2 + _as_int(b) * 2,
        ),
        NLCodeTask(
            "mul(inc(a), dec(b))",
            "bin_int",
            "Ajoute un au premier, retire un au second puis multiplie les deux.",
            "ajout un au premié, retir un au segon pui multipli les deu",
            lambda a, b: (_as_int(a) + 1) * (_as_int(b) - 1),
        ),
        NLCodeTask(
            "sub(abs_val(a), b)",
            "bin_int",
            "Prends la valeur absolue du premier puis soustrait le second.",
            "pren la valeur absolu du premié pui soustré le segon",
            lambda a, b: abs(_as_int(a)) - _as_int(b),
        ),
        NLCodeTask(
            "sum_list(scale_list(keep_gt(xs, k), k))",
            "list_k",
            "Garde les éléments supérieurs au seuil, multiplie par le facteur puis calcule la somme.",
            "gard les elemen superieur au seuy, multipli par le faktèr pui calcul la som",
            lambda xs, k: sum(v * _as_int(k) for v in _as_list(xs) if v > _as_int(k)),
        ),
        NLCodeTask(
            "count_list(keep_gt(xs, k))",
            "list_k",
            "Garde les éléments supérieurs au seuil puis compte le nombre d'éléments.",
            "gard les elemen superieur au seuy pui kont le nombr delemen",
            lambda xs, k: len([v for v in _as_list(xs) if v > _as_int(k)]),
        ),
    ]

    pools: dict[str, tuple[list[object], list[object]]] = {
        "list_pipe": (
            [
                [],
                [0],
                [1, 2],
                [-2, 3, 4],
                [-3, -1, 2, 5],
                [4, 1, -2, 3],
                [5, 0, 6, -1],
                [3, 1, 2],
            ],
            [
                [-4, -1, 0, 2, 7],
                [3, 4, 5, 6],
                [-5, -2, -1],
                [10, -3, 8, 1],
                [0, 0, 1],
                [7, 2, 9, 4, -6],
                [-8, 3, 6],
                [1, 3, 5, 7],
                [2, 4, 6],
                [-10, 10, -5, 5],
            ],
        ),
        "if_else": (
            [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
            [-10, -7, -5, -6, 6, 7, 8, 9, 11, 14],
        ),
        "bin_int": (
            [(-3, 2), (2, -3), (0, 4), (3, 5), (-2, -4), (4, 1), (1, 3), (-5, 0)],
            [(-6, 3), (5, 2), (7, -1), (0, 0), (-4, -5), (6, 4), (2, 8), (-1, 9), (8, -3), (3, 3)],
        ),
        "list_k": (
            [([1, 4, 2, 5], 2), ([-2, 0, 3, 6], 1), ([5, 1, 7], 3), ([0, 2, 4], 0), ([1, 2], 5)],
            [
                ([2, 6, 8, 1], 3),
                ([-1, 4, 5, 2], 2),
                ([10, 20, 5], 6),
                ([0, 1, 2, 3], 1),
                ([-5, -2, 0], -3),
                ([3, 3, 4], 3),
                ([9, 1, 8, 2], 4),
                ([], 2),
                ([7, 8, 9], 2),
                ([1, 5, 2, 6], 4),
            ],
        ),
    }

    # 4. Exécution des 4 régimes (ablation rigoureuse)
    regimes = ("B0_MDL_aveugle", "C48_FR_propre", "C48_FR_bruite_sans_P2", "C48_FR_bruite_avec_P2")
    metrics: dict[str, dict[str, float]] = {}
    max_kraft_all = 0.0
    demos: list[dict[str, object]] = []

    for reg in regimes:
        ex0_list: list[float] = []
        exh_list: list[float] = []
        q_list: list[int] = []
        for task in tasks:
            progs = spaces[task.family]
            q_pool, h_in = pools[task.family]
            if reg == "B0_MDL_aveugle":
                prior, k_err, rep = prior_engine.build_prior(progs, query=None)
            elif reg == "C48_FR_propre":
                prior, k_err, rep = prior_engine.build_prior(
                    progs, query=task.query_clean, use_p2=False
                )
            elif reg == "C48_FR_bruite_sans_P2":
                prior, k_err, rep = prior_engine.build_prior(
                    progs, query=task.query_noisy, use_p2=False
                )
            else:
                prior, k_err, rep = prior_engine.build_prior(
                    progs, query=task.query_noisy, use_p2=True
                )
            max_kraft_all = max(max_kraft_all, k_err)

            res = discover_via_active_dialogue(progs, prior, task.hidden_fn, q_pool, h_in)
            max_kraft_all = max(max_kraft_all, res.kraft_max_ecart)
            ex0_list.append(res.exact_0shot)
            exh_list.append(res.exact_entrees_cachees)
            q_list.append(res.nb_questions)

            if reg == "C48_FR_bruite_avec_P2" and task.name in {
                "sum(map_square(keep_even(x)))",
                "if is_even(x): double(x) else: inc(x)",
                "add(square(a), double(b))",
            }:
                demos.append(
                    {
                        "tache": task.name,
                        "requete_bruitee": task.query_noisy,
                        "mots_normalises_P2": rep,
                        "exact_0shot": res.exact_0shot,
                        "nb_questions_IG": res.nb_questions,
                        "tours_clarification": res.trace,
                        "code_assemble": res.programme_code,
                        "exact_10_entrees_cachees": res.exact_entrees_cachees,
                    }
                )

        metrics[reg] = {
            "exact_0shot_moyen": round(sum(ex0_list) / len(ex0_list), 4),
            "taches_resolues_0shot": sum(1 for v in ex0_list if v == 1.0),
            "exact_150_entrees_cachees": round(sum(exh_list) / len(exh_list), 4),
            "questions_IG_moyennes": round(sum(q_list) / len(q_list), 3),
        }

    # 5. Démos de modification incrémentale en dialogue multi-tours (P9 + R2)
    inc_cases: list[
        tuple[str, str, str, str, Callable[..., object], Callable[..., object], object]
    ] = [
        (
            "list_pipe",
            "Garde les nombres pairs, mets au carré puis calcule la somme.",
            "Finalement garde les nombres positifs.",
            "sum(map_square(keep_pos(x)))",
            lambda xs: sum(v * v for v in _as_list(xs) if v % 2 == 0),
            lambda xs: sum(v * v for v in _as_list(xs) if v > 0),
            [-2, 3, 4],
        ),
        (
            "if_else",
            "Si le nombre est pair double le, sinon ajoute un.",
            "Finalement sinon mets au carré.",
            "if is_even(x): double(x) else: square(x)",
            lambda x: _as_int(x) * 2 if _as_int(x) % 2 == 0 else _as_int(x) + 1,
            lambda x: _as_int(x) * 2 if _as_int(x) % 2 == 0 else _as_int(x) ** 2,
            5,
        ),
        (
            "bin_int",
            "Mets le premier au carré, double le second puis additionne les deux.",
            "Finalement multiplie les deux.",
            "mul(square(a), double(b))",
            lambda a, b: _as_int(a) ** 2 + _as_int(b) * 2,
            lambda a, b: (_as_int(a) ** 2) * (_as_int(b) * 2),
            (3, 4),
        ),
    ]
    inc_demos: list[dict[str, object]] = []
    for fam, q1, q2, target2, fn1, fn2, test_in in inc_cases:
        progs = spaces[fam]
        q_pool, h_in = pools[fam]
        p1, k1, _ = prior_engine.build_prior(progs, query=q1, use_p2=False)
        r1 = discover_via_active_dialogue(progs, p1, fn1, q_pool, h_in)
        ast1 = r1.best_ast
        p2_dist, k2, _ = prior_engine.build_prior(progs, query=q2, use_p2=False, prev_ast=ast1)
        r2 = discover_via_active_dialogue(progs, p2_dist, fn2, q_pool, h_in)
        ast2 = r2.best_ast
        max_kraft_all = max(max_kraft_all, k1, k2)
        out_val = _call_prog(ast2.fn, test_in)
        inc_demos.append(
            {
                "tour1_requete": q1,
                "tour1_code": ast1.code,
                "tour2_modification": q2,
                "tour2_code": ast2.code,
                "tour2_cible": target2,
                "tour2_questions_IG": r2.nb_questions,
                "tour2_exact_10_entrees_cachees": r2.exact_entrees_cachees,
                "tour3_dialogue_EOT": f"USER: Applique sur {test_in!r}.\nASSISTANT: {out_val!r} <EOT>",
            }
        )

    b0_q = metrics["B0_MDL_aveugle"]["questions_IG_moyennes"]
    clean_q = metrics["C48_FR_propre"]["questions_IG_moyennes"]
    gain_clean = (b0_q - clean_q) / b0_q if b0_q > 0 else 0.0

    report = {
        "id": "C48_NL_GUIDE_AST_DIALOGUE",
        "secondes": round(time.time() - t0, 2),
        "kraft_max_ecart": max_kraft_all,
        "guide_ingere_zero_exemple": {
            "n_primitives": len(primitives),
            "n_ast_list_pipe": len(spaces["list_pipe"]),
            "n_ast_if_else": len(spaces["if_else"]),
            "n_ast_bin_int": len(spaces["bin_int"]),
            "n_ast_list_k": len(spaces["list_k"]),
            "n_ast_total": sum(len(v) for v in spaces.values()),
        },
        "ablation_15_taches_150_entrees_cachees": metrics,
        "gain_questions_FR_propre_vs_MDL_aveugle": round(gain_clean, 4),
        "demos_FR_bruite_P2_et_clarification": demos,
        "demos_modification_incrementale_dialogue": inc_demos,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
