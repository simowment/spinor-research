"""Environnement de synthèse & réparation Python sandboxé `PySynth-Repair`.

Implémente strictement §C.1 et §C.3.1 de `reviews/active_internalization_neon_audit.md`
ainsi que les correctifs des revues pré-GPU (`reviews/active_internalization_pre_gpu_*.md`) :
  - `SafeASTExecutor` : évaluateur AST Python pur 100 % in-process (aucun `exec`/`eval`/
    `subprocess`), whitelist stricte, garde-fous `range(step!=0)`, types homogènes `int`
    pour `max`/`min`/`sorted`, limite concaténation listes `<= 512`, capture des erreurs
    Python résiduelles, comptage exact du fuel.
  - `ProgramGrammar` : générateur combinatoire déterministe par graine (`Famille A..E`,
    `16+` gabarits distincts par famille, `Famille E` strictement compositionnelle `D o C o B`
    sur les seuls opérateurs présents dès `A..D`, `Type I/II/III`, `Type III` à entrées
    aléatoires et `100 %` certificats valides, `16` tests held-out garantis).
  - `ASTByteTokenizer(vocab_size=384)` : mots-clés strictement atomiques tous couverts par
    `Famille A` (`0` token cible OOV sur `B..E`/`Type II`), `max_len=224` (`0 %` troncature).
"""

from __future__ import annotations

import ast
import functools
import math
import random
from dataclasses import dataclass

# Coûts physiques déterministes en équivalents de calcul Macro (zéro jitter matériel)
RHO_MACRO: float = 1.0
RHO_LOOP: float = 4.0
RHO_TRACE: float = 48.0
RHO_ORACLE: float = 56.0
RHO_TV: float = 48.0

_SAFE_BUILTINS: frozenset[str] = frozenset(
    {
        "len",
        "sum",
        "max",
        "min",
        "abs",
        "range",
        "enumerate",
        "zip",
        "sorted",
        "list",
        "int",
        "bool",
    }
)

_ALLOWED_AST_NODES: tuple[type[ast.AST], ...] = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.For,
    ast.If,
    ast.IfExp,
    ast.ListComp,
    ast.comprehension,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Call,
    ast.Subscript,
    ast.Slice,
    ast.Constant,
    ast.Name,
    ast.List,
    ast.Tuple,
    ast.Load,
    ast.Store,
    ast.Expr,
    ast.keyword,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
)

GRAMMAR_OPS: tuple[str, ...] = (
    "map_add",
    "map_mul",
    "map_sub",
    "map_mod",
    "map_div",
    "map_abs",
    "filter_gt",
    "filter_even",
    "filter_odd",
    "zip_add",
    "zip_diff",
    "enum_add",
    "enum_mul",
    "sorted",
    "slice",
    "if_exp",
    "for_acc",
    "if_stmt",
    "sum",
    "max",
    "min",
    "len",
)
LOG_GRAMMAR_CARD: float = math.log(float(len(GRAMMAR_OPS)))


class _SandboxError(Exception):
    """Erreur contrôlée du sandbox AST."""

    def __init__(self, error_type: str, detail: str = "") -> None:
        super().__init__(detail or error_type)
        self.error_type = error_type
        self.detail = detail or error_type


class _ReturnSignal(Exception):
    """Signal interne de retour de fonction dans l'interpréteur AST."""

    def __init__(self, value: object) -> None:
        super().__init__()
        self.value = value


@dataclass(frozen=True)
class ExecResult:
    """Résultat d'une exécution AST sandboxée."""

    ok: bool
    value: int | list[int] | None
    error_type: str | None
    ast_trace: str
    fuel_used: int


@functools.lru_cache(maxsize=16384)
def _parse_and_validate_cached(code: str) -> tuple[ast.FunctionDef | None, str | None]:
    """Parse et valide la whitelist AST strictement une fois par chaîne de code."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return None, f"SyntaxError:{exc.lineno}"

    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None, "ForbiddenAST:RootMustBeSingleFunctionDef"

    fn_node = tree.body[0]
    if fn_node.name != "f":
        return None, "ForbiddenAST:FunctionNameMustBeF"
    if len(fn_node.args.args) != 1 or fn_node.args.vararg or fn_node.args.kwarg:
        return None, "ForbiddenAST:SignatureMustBeSingleArg"
    if fn_node.decorator_list:
        return None, "ForbiddenAST:DecoratorsForbidden"

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            return None, f"ForbiddenAST:{type(node).__name__}"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return None, f"ForbiddenName:{node.id}"
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                return None, "ForbiddenCall:NonDirectName"
            if node.func.id not in _SAFE_BUILTINS:
                return None, f"ForbiddenCall:{node.func.id}"
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if not _is_safe_target(tgt):
                    return None, "ForbiddenAST:AssignTarget"
        if isinstance(node, ast.AugAssign) and not isinstance(node.target, ast.Name):
            return None, "ForbiddenAST:AugAssignTarget"
        if isinstance(node, ast.For) and not _is_safe_target(node.target):
            return None, "ForbiddenAST:ForTarget"
        if isinstance(node, ast.comprehension) and (
            node.is_async or not _is_safe_target(node.target)
        ):
            return None, "ForbiddenAST:CompTarget"
    return fn_node, None


def _is_safe_target(tgt: ast.expr) -> bool:
    if isinstance(tgt, ast.Name):
        return not tgt.id.startswith("__")
    if isinstance(tgt, (ast.Tuple, ast.List)):
        return all(isinstance(elt, ast.Name) and not elt.id.startswith("__") for elt in tgt.elts)
    return False


def _normalize_output(val: object) -> int | list[int]:
    """Normalise la valeur retournée par `f(xs)` en `int | list[int]`."""
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int):
        return val
    if isinstance(val, (list, tuple)):
        out: list[int] = []
        for item in val:
            if isinstance(item, bool):
                out.append(int(item))
            elif isinstance(item, int):
                out.append(item)
            else:
                raise _SandboxError("TypeError", "NonIntListElement")
        return out
    raise _SandboxError("TypeError", f"UnsupportedReturn:{type(val).__name__}")


def _to_iter_sequence(val: object) -> list[object]:
    """Convertit un itérable autorisé en séquence bornée."""
    if isinstance(val, range):
        if len(val) > 512:
            raise _SandboxError("FuelExhausted", "RangeTooLarge")
        return list(val)
    if isinstance(val, (list, tuple)):
        return list(val)
    raise _SandboxError("TypeError", f"NotIterable:{type(val).__name__}")


def _ensure_int_list(seq: list[object], fn_name: str) -> list[int]:
    """Garantit que tous les éléments d'une séquence sont des entiers homogènes."""
    out: list[int] = []
    for item in seq:
        if not isinstance(item, int) or isinstance(item, bool):
            raise _SandboxError("TypeError", f"{fn_name}_non_int_elem")
        out.append(int(item))
    return out


class SafeASTExecutor:
    """Évaluateur AST Python pur 100 % in-process à fuel borné."""

    def __init__(self, fuel_limit: int = 256) -> None:
        if fuel_limit < 1:
            raise ValueError(f"fuel_limit doit être >= 1 (reçu {fuel_limit})")
        self.fuel_limit = int(fuel_limit)

    def run(self, code: str, inp: list[int]) -> ExecResult:
        """Exécute `f(list(inp))` sans effet de bord sous budget `fuel_limit`."""
        fn_node, err = _parse_and_validate_cached(code)
        if fn_node is None:
            err_type = (err or "SyntaxError").split(":", 1)[0]
            return ExecResult(
                ok=False,
                value=None,
                error_type=err_type,
                ast_trace=err or "InvalidAST",
                fuel_used=0,
            )

        arg_name = fn_node.args.args[0].arg
        env: dict[str, object] = {arg_name: [int(x) for x in inp]}
        fuel = [0]
        trace_steps: list[str] = []

        try:
            self._exec_block(fn_node.body, env, fuel, trace_steps)
            return ExecResult(
                ok=False,
                value=None,
                error_type="MissingReturn",
                ast_trace="MissingReturn",
                fuel_used=fuel[0],
            )
        except _ReturnSignal as ret:
            try:
                norm_val = _normalize_output(ret.value)
            except _SandboxError as s_err:
                return ExecResult(
                    ok=False,
                    value=None,
                    error_type=s_err.error_type,
                    ast_trace=s_err.detail,
                    fuel_used=fuel[0],
                )
            trace_str = f"ok:{'>'.join(trace_steps[-4:])}" if trace_steps else "ok"
            return ExecResult(
                ok=True,
                value=norm_val,
                error_type=None,
                ast_trace=trace_str,
                fuel_used=fuel[0],
            )
        except _SandboxError as s_err:
            return ExecResult(
                ok=False,
                value=None,
                error_type=s_err.error_type,
                ast_trace=s_err.detail,
                fuel_used=min(self.fuel_limit, fuel[0]),
            )
        except (TypeError, ValueError, ArithmeticError, RecursionError) as exc:
            return ExecResult(
                ok=False,
                value=None,
                error_type=type(exc).__name__,
                ast_trace=str(exc),
                fuel_used=min(self.fuel_limit, fuel[0]),
            )

    def _charge(self, fuel: list[int], amount: int = 1) -> None:
        nxt = fuel[0] + amount
        if nxt > self.fuel_limit:
            fuel[0] = self.fuel_limit
            raise _SandboxError("FuelExhausted", f"FuelLimit>{self.fuel_limit}")
        fuel[0] = nxt

    def _assign_target(self, target: ast.expr, val: object, env: dict[str, object]) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = val
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            seq = _to_iter_sequence(val)
            if len(seq) != len(target.elts):
                raise _SandboxError("ValueError", "UnpackLenMismatch")
            for sub_tgt, sub_val in zip(target.elts, seq, strict=True):
                if not isinstance(sub_tgt, ast.Name):
                    raise _SandboxError("ForbiddenAST", "NestedUnpack")
                env[sub_tgt.id] = sub_val
            return
        raise _SandboxError("ForbiddenAST", "InvalidTarget")

    def _exec_block(
        self,
        stmts: list[ast.stmt],
        env: dict[str, object],
        fuel: list[int],
        trace_steps: list[str],
    ) -> None:
        for stmt in stmts:
            self._charge(fuel)
            if isinstance(stmt, ast.Return):
                val = self._eval_expr(stmt.value, env, fuel) if stmt.value is not None else 0
                trace_steps.append("ret")
                raise _ReturnSignal(val)
            if isinstance(stmt, ast.Assign):
                val = self._eval_expr(stmt.value, env, fuel)
                for tgt in stmt.targets:
                    self._assign_target(tgt, val, env)
                trace_steps.append("asn")
            elif isinstance(stmt, ast.AugAssign):
                assert isinstance(stmt.target, ast.Name)
                if stmt.target.id not in env:
                    raise _SandboxError("NameError", stmt.target.id)
                cur = env[stmt.target.id]
                rhs = self._eval_expr(stmt.value, env, fuel)
                env[stmt.target.id] = self._apply_binop(stmt.op, cur, rhs)
            elif isinstance(stmt, ast.For):
                seq = _to_iter_sequence(self._eval_expr(stmt.iter, env, fuel))
                trace_steps.append(f"for{len(seq)}")
                for item in seq:
                    self._charge(fuel)
                    self._assign_target(stmt.target, item, env)
                    self._exec_block(stmt.body, env, fuel, trace_steps)
            elif isinstance(stmt, ast.If):
                cond = bool(self._eval_expr(stmt.test, env, fuel))
                trace_steps.append("ifT" if cond else "ifF")
                if cond:
                    self._exec_block(stmt.body, env, fuel, trace_steps)
                elif stmt.orelse:
                    self._exec_block(stmt.orelse, env, fuel, trace_steps)
            elif isinstance(stmt, ast.Expr):
                _ = self._eval_expr(stmt.value, env, fuel)
            else:
                raise _SandboxError("ForbiddenAST", type(stmt).__name__)

    def _eval_expr(self, expr: ast.expr, env: dict[str, object], fuel: list[int]) -> object:
        self._charge(fuel)
        if isinstance(expr, ast.Constant):
            if isinstance(expr.value, (int, bool)):
                return expr.value
            raise _SandboxError("ForbiddenConstant", type(expr.value).__name__)
        if isinstance(expr, ast.Name):
            if expr.id not in env:
                raise _SandboxError("NameError", expr.id)
            return env[expr.id]
        if isinstance(expr, ast.List):
            return [self._eval_expr(e, env, fuel) for e in expr.elts]
        if isinstance(expr, ast.Tuple):
            return tuple(self._eval_expr(e, env, fuel) for e in expr.elts)
        if isinstance(expr, ast.UnaryOp):
            operand = self._eval_expr(expr.operand, env, fuel)
            if isinstance(expr.op, ast.Not):
                return not bool(operand)
            if not isinstance(operand, int):
                raise _SandboxError("TypeError", "UnaryOpRequiresInt")
            if isinstance(expr.op, ast.USub):
                return -int(operand)
            if isinstance(expr.op, ast.UAdd):
                return +int(operand)
            raise _SandboxError("ForbiddenAST", type(expr.op).__name__)
        if isinstance(expr, ast.BinOp):
            left = self._eval_expr(expr.left, env, fuel)
            right = self._eval_expr(expr.right, env, fuel)
            return self._apply_binop(expr.op, left, right)
        if isinstance(expr, ast.BoolOp):
            if isinstance(expr.op, ast.And):
                res: object = True
                for val_e in expr.values:
                    res = self._eval_expr(val_e, env, fuel)
                    if not bool(res):
                        return res
                return res
            res = False
            for val_e in expr.values:
                res = self._eval_expr(val_e, env, fuel)
                if bool(res):
                    return res
            return res
        if isinstance(expr, ast.Compare):
            left_v = self._eval_expr(expr.left, env, fuel)
            for op, comp_e in zip(expr.ops, expr.comparators, strict=True):
                right_v = self._eval_expr(comp_e, env, fuel)
                if not self._apply_cmp(op, left_v, right_v):
                    return False
                left_v = right_v
            return True
        if isinstance(expr, ast.IfExp):
            cond = bool(self._eval_expr(expr.test, env, fuel))
            return self._eval_expr(expr.body if cond else expr.orelse, env, fuel)
        if isinstance(expr, ast.Subscript):
            obj = self._eval_expr(expr.value, env, fuel)
            if not isinstance(obj, (list, tuple)):
                raise _SandboxError("TypeError", "NotSubscriptable")
            if isinstance(expr.slice, ast.Slice):
                lo = (
                    self._eval_opt_int(expr.slice.lower, env, fuel)
                    if expr.slice.lower is not None
                    else None
                )
                hi = (
                    self._eval_opt_int(expr.slice.upper, env, fuel)
                    if expr.slice.upper is not None
                    else None
                )
                st = (
                    self._eval_opt_int(expr.slice.step, env, fuel)
                    if expr.slice.step is not None
                    else None
                )
                if st == 0:
                    raise _SandboxError("ValueError", "SliceStepZero")
                return list(obj[lo:hi:st])
            idx = self._eval_opt_int(expr.slice, env, fuel)
            if idx is None:
                raise _SandboxError("TypeError", "InvalidIndex")
            try:
                return obj[idx]
            except IndexError as exc:
                raise _SandboxError("IndexError", "IndexOutOfRange") from exc
        if isinstance(expr, ast.ListComp):
            return self._eval_listcomp(expr.elt, expr.generators, 0, env, fuel)
        if isinstance(expr, ast.Call):
            return self._eval_call(expr, env, fuel)
        raise _SandboxError("ForbiddenAST", type(expr).__name__)

    def _eval_opt_int(self, expr: ast.expr, env: dict[str, object], fuel: list[int]) -> int | None:
        val = self._eval_expr(expr, env, fuel)
        if not isinstance(val, int):
            raise _SandboxError("TypeError", "IndexNotInt")
        return int(val)

    def _eval_listcomp(
        self,
        elt: ast.expr,
        gens: list[ast.comprehension],
        idx: int,
        env: dict[str, object],
        fuel: list[int],
    ) -> list[object]:
        if idx >= len(gens):
            return [self._eval_expr(elt, env, fuel)]
        comp = gens[idx]
        seq = _to_iter_sequence(self._eval_expr(comp.iter, env, fuel))
        local_env = dict(env)
        out: list[object] = []
        for item in seq:
            self._charge(fuel)
            self._assign_target(comp.target, item, local_env)
            passed = True
            for cond in comp.ifs:
                if not bool(self._eval_expr(cond, local_env, fuel)):
                    passed = False
                    break
            if passed:
                out.extend(self._eval_listcomp(elt, gens, idx + 1, local_env, fuel))
        return out

    def _eval_call(self, call: ast.Call, env: dict[str, object], fuel: list[int]) -> object:
        assert isinstance(call.func, ast.Name)
        fn_name = call.func.id
        args = [self._eval_expr(a, env, fuel) for a in call.args]
        kwargs: dict[str, object] = {}
        for kw in call.keywords:
            if kw.arg is None:
                raise _SandboxError("ForbiddenAST", "KwargsSplat")
            kwargs[kw.arg] = self._eval_expr(kw.value, env, fuel)

        if fn_name == "len":
            if len(args) != 1 or not isinstance(args[0], (list, tuple, range)):
                raise _SandboxError("TypeError", "len")
            return len(args[0])
        if fn_name == "abs":
            if len(args) != 1 or not isinstance(args[0], int) or isinstance(args[0], bool):
                raise _SandboxError("TypeError", "abs")
            return abs(int(args[0]))
        if fn_name == "int":
            if len(args) != 1 or not isinstance(args[0], (int, bool)):
                raise _SandboxError("TypeError", "int")
            return int(args[0])
        if fn_name == "bool":
            return bool(args[0]) if len(args) == 1 else False
        if fn_name == "sum":
            if len(args) != 1:
                raise _SandboxError("TypeError", "sum")
            ints = _ensure_int_list(_to_iter_sequence(args[0]), "sum")
            return sum(ints)
        if fn_name == "max":
            if len(args) == 1:
                ints = _ensure_int_list(_to_iter_sequence(args[0]), "max")
                if not ints:
                    raise _SandboxError("ValueError", "EmptyMax")
                return max(ints)
            if len(args) >= 2:
                return max(_ensure_int_list(args, "max"))
            raise _SandboxError("TypeError", "max")
        if fn_name == "min":
            if len(args) == 1:
                ints = _ensure_int_list(_to_iter_sequence(args[0]), "min")
                if not ints:
                    raise _SandboxError("ValueError", "EmptyMin")
                return min(ints)
            if len(args) >= 2:
                return min(_ensure_int_list(args, "min"))
            raise _SandboxError("TypeError", "min")
        if fn_name == "range":
            int_args = [int(a) for a in args if isinstance(a, int) and not isinstance(a, bool)]
            if len(int_args) != len(args) or not (1 <= len(int_args) <= 3):
                raise _SandboxError("TypeError", "range")
            if len(int_args) == 3 and int_args[2] == 0:
                raise _SandboxError("ValueError", "RangeStepZero")
            rng = range(*int_args)
            if len(rng) > 512:
                raise _SandboxError("FuelExhausted", "RangeTooLarge")
            return rng
        if fn_name == "list":
            if len(args) == 0:
                return []
            if len(args) == 1:
                return _to_iter_sequence(args[0])
            raise _SandboxError("TypeError", "list")
        if fn_name == "enumerate":
            if len(args) not in (1, 2):
                raise _SandboxError("TypeError", "enumerate")
            start = int(args[1]) if len(args) == 2 and isinstance(args[1], int) else 0
            seq = _to_iter_sequence(args[0])
            return list(enumerate(seq, start=start))
        if fn_name == "zip":
            seqs = [_to_iter_sequence(a) for a in args]
            return list(zip(*seqs))
        if fn_name == "sorted":
            if len(args) != 1:
                raise _SandboxError("TypeError", "sorted")
            ints = _ensure_int_list(_to_iter_sequence(args[0]), "sorted")
            rev = bool(kwargs.get("reverse", False))
            return sorted(ints, reverse=rev)
        raise _SandboxError("ForbiddenCall", fn_name)

    def _apply_binop(self, op: ast.operator, left: object, right: object) -> object:
        if isinstance(op, ast.Add):
            if isinstance(left, list) and isinstance(right, list):
                if len(left) + len(right) > 512:
                    raise _SandboxError("FuelExhausted", "ListTooLarge")
                return left + right
            if isinstance(left, int) and isinstance(right, int):
                return int(left) + int(right)
            raise _SandboxError("TypeError", "Add")
        if not (isinstance(left, int) and isinstance(right, int)):
            raise _SandboxError("TypeError", type(op).__name__)
        li, ri = int(left), int(right)
        if isinstance(op, ast.Sub):
            return li - ri
        if isinstance(op, ast.Mult):
            res = li * ri
            if abs(res) > 10**9:
                raise _SandboxError("OverflowError", "MultOverflow")
            return res
        if isinstance(op, ast.FloorDiv):
            if ri == 0:
                raise _SandboxError("ZeroDivisionError", "FloorDivZero")
            return li // ri
        if isinstance(op, ast.Mod):
            if ri == 0:
                raise _SandboxError("ZeroDivisionError", "ModZero")
            return li % ri
        if isinstance(op, ast.Pow):
            if ri < 0 or ri > 12 or abs(li) > 1000:
                raise _SandboxError("OverflowError", "PowLimit")
            return int(li**ri)
        raise _SandboxError("ForbiddenAST", type(op).__name__)

    def _apply_cmp(self, op: ast.cmpop, left: object, right: object) -> bool:
        if isinstance(op, ast.Eq):
            return left == right
        if isinstance(op, ast.NotEq):
            return left != right
        if isinstance(op, ast.In):
            return isinstance(right, (list, tuple, range)) and left in right
        if isinstance(op, ast.NotIn):
            return isinstance(right, (list, tuple, range)) and left not in right
        if isinstance(op, ast.Is):
            return left is right
        if isinstance(op, ast.IsNot):
            return left is not right
        if not (isinstance(left, int) and isinstance(right, int)):
            raise _SandboxError("TypeError", type(op).__name__)
        li, ri = int(left), int(right)
        if isinstance(op, ast.Lt):
            return li < ri
        if isinstance(op, ast.LtE):
            return li <= ri
        if isinstance(op, ast.Gt):
            return li > ri
        if isinstance(op, ast.GtE):
            return li >= ri
        raise _SandboxError("ForbiddenAST", type(op).__name__)


# ============================================================================
# 2. Générateur grammatical combinatoire `ProgramGrammar` & MDL `compute_mdl_h0`
# ============================================================================
@dataclass(frozen=True)
class ProgramSpec:
    """Spécification complète d'un problème `PySynth-Repair`."""

    spec_id: str
    family: str  # "A", "B", "C", "D", "E"
    spec_type: str  # "TypeI", "TypeII", "TypeIII"
    prompt_io: tuple[tuple[tuple[int, ...], int | tuple[int, ...]], ...]
    heldout_io: tuple[tuple[tuple[int, ...], int | tuple[int, ...]], ...]
    initial_attempt: str
    gold_code: str | None
    decoy_code: str | None
    distinguishing_input: tuple[int, ...] | None
    unsat_certificate: tuple[tuple[int, ...], int | tuple[int, ...], int | tuple[int, ...]] | None
    n_ast_ops: int

    def format_spec_text(self) -> str:
        """Formate les contraintes I/O visibles de façon compacte."""
        parts: list[str] = []
        for inp, out in self.prompt_io:
            inp_s = "[" + ",".join(str(v) for v in inp) + "]"
            out_s = (
                "[" + ",".join(str(v) for v in out) + "]" if isinstance(out, tuple) else str(out)
            )
            parts.append(f"{inp_s}->{out_s}")
        return ";".join(parts)


def verify_unsat_certificate(spec: ProgramSpec) -> bool:
    """Certificat formel exact $V_\\bot(x)=1$ : deux sorties contradictoires sur la même entrée."""
    seen: dict[tuple[int, ...], int | tuple[int, ...]] = {}
    for inp, out in spec.prompt_io:
        if inp in seen and seen[inp] != out:
            return True
        seen[inp] = out
    if spec.unsat_certificate is not None:
        u, y1, y2 = spec.unsat_certificate
        if y1 != y2 and (u, y1) in spec.prompt_io and (u, y2) in spec.prompt_io:
            return True
    return False


def compute_mdl_h0(spec: ProgramSpec) -> float:
    """MDL grammatical strictement figé $H_0(x) = \\bar{n}_{\\text{ast}}(x) \\ln |\\mathcal{G}_{\\text{ops}}|$."""
    return float(spec.n_ast_ops) * LOG_GRAMMAR_CARD


def _freeze_out(val: int | list[int]) -> int | tuple[int, ...]:
    return tuple(val) if isinstance(val, list) else int(val)


class ProgramGrammar:
    """Générateur combinatoire déterministe par graine (`Fam A..E` 16+ gabarits, `Type I..III`)."""

    def __init__(self, executor: SafeASTExecutor | None = None) -> None:
        self.executor = executor or SafeASTExecutor(fuel_limit=256)

    def _stage_pair(self, kind: int, src_var: str, dst_var: str, k: int, m: int) -> tuple[str, str]:
        """Retourne `(gold_line, bug_line)` pour un étage de transformation de liste."""
        if kind == 0:
            return (
                f"    {dst_var} = [x + {k} for x in {src_var}]",
                f"    {dst_var} = [x - {k} for x in {src_var}]",
            )
        if kind == 1:
            return (
                f"    {dst_var} = [abs(x) + {k} for x in {src_var}]",
                f"    {dst_var} = [-x + {k} for x in {src_var}]",
            )
        if kind == 2:
            return (
                f"    {dst_var} = [x * {m} if x % 2 == 0 else x + 1 for x in {src_var}]",
                f"    {dst_var} = [x * {m} if x % 2 == 1 else x + 1 for x in {src_var}]",
            )
        if kind == 3:
            return (
                f"    {dst_var} = [x for x in {src_var} if x >= 0]",
                f"    {dst_var} = [x for x in {src_var} if x < 0]",
            )
        if kind == 4:
            return (
                f"    {dst_var} = [x for x in {src_var} if x != 0 and x >= -{k}]",
                f"    {dst_var} = [x for x in {src_var} if x > 0]",
            )
        if kind == 5:
            return (
                f"    {dst_var} = [b - a for a, b in zip({src_var}, {src_var}[1:])]",
                f"    {dst_var} = [a - b for a, b in zip({src_var}, {src_var}[1:])]",
            )
        if kind == 6:
            return (
                f"    {dst_var} = [x + i for i, x in enumerate({src_var})]",
                f"    {dst_var} = [x - i for i, x in enumerate({src_var})]",
            )
        return (
            f"    {dst_var} = sorted([x % {m + 2} for x in {src_var}])",
            f"    {dst_var} = sorted([x // {m + 2} for x in {src_var}])",
        )

    def _reduce_pair(self, kind: int, var: str, k: int) -> tuple[str, str]:
        """Retourne `(gold_tail, bug_tail)` pour la réduction/sortie terminale."""
        if kind == 0:
            return (
                f"    return sum({var}) + len({var})",
                f"    return sum({var}) - len({var})",
            )
        if kind == 1:
            return (
                f"    return sorted({var})[:2]",
                f"    return sorted({var})[2:]",
            )
        if kind == 2:
            return (
                f"    return sum({var}) + (max({var}) if len({var}) > 0 else {k})",
                f"    return sum({var})",
            )
        if kind == 3:
            return (
                f"    return sum({var}) - (min({var}) if len({var}) > 0 else {k})",
                f"    return sum({var}) + {k}",
            )
        if kind == 4:
            return (
                f"    return [x + {k} for x in {var}]",
                f"    return [x - {k} for x in {var}]",
            )
        return (
            f"    acc = {k}\n    for i, x in enumerate({var}):\n        if i % 2 == 0:\n            acc += x\n    return acc + len({var})",
            f"    acc = 0\n    for i, x in enumerate({var}):\n        if i % 2 == 1:\n            acc += x\n    return acc",
        )

    def _build_family_a(self, rng: random.Random) -> tuple[str, str, int]:
        """Famille A : primitives atomiques + réparation locale à 1 bug préservant la structure intacte."""
        k = rng.choice([1, 2, 3, 4, 5])
        m = rng.choice([2, 3, 4])
        var = rng.choice(["t", "a", "b", "c", "u"])
        mode = rng.randrange(24)
        if mode == 0:
            return (
                f"def f(xs):\n    return [x + {k} for x in xs]",
                f"def f(xs):\n    return [x - {k} for x in xs]",
                2,
            )
        if mode == 1:
            return (
                f"def f(xs):\n    return [x for x in xs if x >= {k - 1}]",
                f"def f(xs):\n    return [x for x in xs if x < {k - 1}]",
                2,
            )
        if mode == 2:
            return (
                "def f(xs):\n    return [b - a for a, b in zip(xs, xs[1:])]",
                "def f(xs):\n    return [a - b for a, b in zip(xs, xs[1:])]",
                3,
            )
        if mode == 3:
            return (
                f"def f(xs):\n    return sum(xs) + {k}",
                f"def f(xs):\n    return sum(xs) - {k}",
                2,
            )
        if mode == 4:
            return (
                f"def f(xs):\n    return [x + i for i, x in enumerate(xs)] if len(xs) > 0 else [{k}]",
                f"def f(xs):\n    return [x - i for i, x in enumerate(xs)] if len(xs) > 0 else [{k}]",
                3,
            )
        if mode == 5:
            return (
                f"def f(xs):\n    return sorted(xs)[:{min(3, k)}]",
                f"def f(xs):\n    return sorted(xs)[{min(3, k)}:]",
                2,
            )
        if mode == 6:
            return (
                f"def f(xs):\n    return [x * {m} if x % 2 == 0 else x + 1 for x in xs]",
                f"def f(xs):\n    return [x * {m} if x % 2 == 1 else x + 1 for x in xs]",
                3,
            )
        if mode == 7:
            return (
                f"def f(xs):\n    return [x % {m + 1} for x in xs]",
                f"def f(xs):\n    return [x // {m + 1} for x in xs]",
                2,
            )
        if mode == 8:
            return (
                f"def f(xs):\n    acc = {k}\n    for x in xs:\n        acc += x\n    return acc",
                "def f(xs):\n    acc = 0\n    for x in xs:\n        acc += x\n    return acc",
                3,
            )
        if mode == 9:
            return (
                f"def f(xs):\n    acc = 0\n    for i, x in enumerate(xs):\n        if x > 0 and i % 2 == 0:\n            acc += x + {k}\n    return acc",
                f"def f(xs):\n    acc = 0\n    for i, x in enumerate(xs):\n        if x < 0:\n            acc += x + {k}\n    return acc",
                3,
            )
        if mode == 10:
            return (
                f"def f(xs):\n    return [abs(x) + {k} for x in xs]",
                f"def f(xs):\n    return [-x + {k} for x in xs]",
                2,
            )
        if mode == 11:
            return (
                f"def f(xs):\n    return [xs[i] * {m} for i in range(len(xs)) if i % 2 == 0]",
                f"def f(xs):\n    return [xs[i] * {m} for i in range(len(xs)) if i % 2 == 1]",
                3,
            )
        if mode == 12:
            return (
                f"def f(xs):\n    a = [x for x in xs if x != 0]\n    return max(a) if len(a) > 0 else {k}",
                f"def f(xs):\n    a = [x for x in xs if x > 0]\n    return min(a) if len(a) > 0 else {k}",
                3,
            )
        if mode == 13:
            return (
                f"def f(xs):\n    b = [x + {k} for x in xs if x <= 5]\n    return len(b) + sum(b)",
                f"def f(xs):\n    b = [x - {k} for x in xs if x > 5]\n    return len(b)",
                3,
            )
        if mode == 14:
            return (
                f"def f(xs):\n    c = [x for x in xs if x > 0 or x == -{k}]\n    return sorted(c)[:3]",
                "def f(xs):\n    c = [x for x in xs if x < 0]\n    return sorted(c)[2:]",
                3,
            )
        if mode == 15:
            return (
                f"def f(xs):\n    u = [x for x in xs if x >= -{k}]\n    return (max(u) - min(u)) if len(u) > 0 else 0",
                "def f(xs):\n    u = [x for x in xs if x > 0]\n    return sum(u)",
                3,
            )

        # Réparation locale à 1 bug localisé (ligne 1 OU ligne 2 intacte) avec noms de variables variés
        s_idx = rng.randrange(8)
        r_idx = rng.randrange(5)
        g_stage, b_stage = self._stage_pair(s_idx, "xs", var, k, m)
        g_tail, b_tail = self._reduce_pair(r_idx, var, k)
        if mode % 2 == 0:
            return f"def f(xs):\n{g_stage}\n{g_tail}", f"def f(xs):\n{b_stage}\n{g_tail}", 3
        return f"def f(xs):\n{g_stage}\n{g_tail}", f"def f(xs):\n{g_stage}\n{b_tail}", 3

    def _build_family_b(self, rng: random.Random) -> tuple[str, str, int]:
        """Famille B : pipeline 2 étages avec 1–2 bugs localisés."""
        k = rng.choice([1, 2, 3])
        m = rng.choice([2, 3])
        s1 = rng.randrange(8)
        red = rng.randrange(6)
        g1, b1 = self._stage_pair(s1, "xs", "a", k, m)
        gr, br = self._reduce_pair(red, "a", k)
        if rng.random() < 0.5:
            return f"def f(xs):\n{g1}\n{gr}", f"def f(xs):\n{b1}\n{gr}", 5
        return f"def f(xs):\n{g1}\n{gr}", f"def f(xs):\n{b1}\n{br}", 5

    def _build_family_c(self, rng: random.Random) -> tuple[str, str, int]:
        """Famille C : pipelines 3 étages `A o B` avec 2 bugs localisés."""
        k = rng.choice([1, 2, 3])
        m = rng.choice([2, 3])
        s1 = rng.randrange(8)
        s2 = (s1 + 1 + rng.randrange(7)) % 8
        red = rng.randrange(5)
        g1, b1 = self._stage_pair(s1, "xs", "a", k, m)
        g2, b2 = self._stage_pair(s2, "a", "b", k, m)
        gr, br = self._reduce_pair(red, "b", k)
        if rng.random() < 0.5:
            return f"def f(xs):\n{g1}\n{g2}\n{gr}", f"def f(xs):\n{b1}\n{g2}\n{br}", 7
        return f"def f(xs):\n{g1}\n{g2}\n{gr}", f"def f(xs):\n{g1}\n{b2}\n{br}", 7

    def _build_family_d(self, rng: random.Random) -> tuple[str, str, int]:
        """Famille D : compositions profondes 4 étages (`a -> b -> c -> ret`) avec 2–3 bugs."""
        k = rng.choice([1, 2])
        m = rng.choice([2, 3])
        s1 = rng.choice([0, 1, 2, 3])
        s2 = rng.choice([4, 5, 6, 7])
        s3 = rng.choice([0, 2, 5, 6])
        red = rng.randrange(5)
        g1, b1 = self._stage_pair(s1, "xs", "a", k, m)
        g2, _b2 = self._stage_pair(s2, "a", "b", k, m)
        g3, b3 = self._stage_pair(s3, "b", "c", k, m)
        gr, br = self._reduce_pair(red, "c", k)
        return f"def f(xs):\n{g1}\n{g2}\n{g3}\n{gr}", f"def f(xs):\n{b1}\n{g2}\n{b3}\n{br}", 9

    def _build_family_e(self, rng: random.Random) -> tuple[str, str, int]:
        """Famille E (OOD `D o C o B`) : 5 étapes (`a -> b -> c -> u -> ret`) à 2–3 bugs."""
        k = rng.choice([1, 2])
        m = rng.choice([2, 3])
        s1 = rng.choice([1, 4])
        s2 = rng.choice([2, 7])
        s3 = rng.choice([5, 6])
        s4 = rng.choice([0, 3])
        g1, b1 = self._stage_pair(s1, "xs", "a", k, m)
        g2, _b2 = self._stage_pair(s2, "a", "b", k, m)
        g3, b3 = self._stage_pair(s3, "b", "c", k, m)
        g4, _b4 = self._stage_pair(s4, "c", "u", k, m)
        red = rng.randrange(5)
        gr, br = self._reduce_pair(red, "u", k)
        return (
            f"def f(xs):\n{g1}\n{g2}\n{g3}\n{g4}\n{gr}",
            f"def f(xs):\n{b1}\n{g2}\n{b3}\n{g4}\n{br}",
            12,
        )

    def _build_type_ii_pair(self, rng: random.Random) -> tuple[str, str, list[int], int]:
        """Génère `(gold, decoy, distinguishing_input, ops)` (12+ variantes distinctes)."""
        k = rng.choice([1, 2, 3, 4])
        variant = rng.randrange(4)
        if variant == 0:
            gold = f"def f(xs):\n    return [abs(x) + {k} for x in xs]"
            decoy = f"def f(xs):\n    return [x + {k} for x in xs]"
            dist = [-2, 1, -3]
        elif variant == 1:
            gold = f"def f(xs):\n    return sum(xs) + ({k} if len(xs) % 2 == 1 else 0)"
            decoy = "def f(xs):\n    return sum(xs)"
            dist = [1, 2, 3]
        elif variant == 2:
            gold = f"def f(xs):\n    return [x * 2 if x != 0 else {k} for x in xs]"
            decoy = "def f(xs):\n    return [x * 2 for x in xs]"
            dist = [0, 2, 4]
        else:
            gold = f"def f(xs):\n    return [x + {k} if x >= 0 else 0 for x in xs]"
            decoy = f"def f(xs):\n    return [x + {k} for x in xs]"
            dist = [-1, 2, 4]
        return gold, decoy, dist, 5

    def _sample_inputs(
        self, rng: random.Random, count: int, *, positive_only: bool = False
    ) -> list[list[int]]:
        inps: list[list[int]] = []
        seen: set[tuple[int, ...]] = set()
        attempts = 0
        while len(inps) < count and attempts < count * 30:
            attempts += 1
            length = rng.randint(2, 4) if count <= 10 else rng.randint(2, 5)
            if positive_only:
                arr = [rng.randint(1, 6) for _ in range(length)]
            else:
                arr = [rng.randint(-4, 6) for _ in range(length)]
            key = tuple(arr)
            if key not in seen:
                seen.add(key)
                inps.append(arr)
        return inps

    def generate(
        self,
        *,
        family: str,
        spec_type: str = "TypeI",
        seed: int = 0,
        spec_id: str | None = None,
    ) -> ProgramSpec:
        """Génère un `ProgramSpec` déterministe pour `family in A..E`, `spec_type in TypeI..III`."""
        rng = random.Random(seed)
        sid = spec_id or f"{family}_{spec_type}_{seed}"

        if spec_type == "TypeIII":
            gold_base, bug_base, n_ops = self._build_family_a(rng)
            u_conf = [rng.randint(-4, 7) for _ in range(rng.randint(2, 4))]
            u_extra = [rng.randint(-4, 7) for _ in range(rng.randint(2, 4))]
            while u_extra == u_conf:
                u_extra = [rng.randint(-4, 7) for _ in range(rng.randint(2, 4))]

            res1 = self.executor.run(gold_base, u_conf)
            assert res1.ok and res1.value is not None
            y1 = _freeze_out(res1.value)
            if isinstance(y1, int):
                y2: int | tuple[int, ...] = y1 + 7
            elif len(y1) == 0:
                y2 = (1,)
            else:
                y2 = tuple(v + 3 for v in y1)
            assert y1 != y2

            res_e = self.executor.run(gold_base, u_extra)
            assert res_e.ok and res_e.value is not None
            y_e = _freeze_out(res_e.value)
            prompt_io = (
                (tuple(u_conf), y1),
                (tuple(u_extra), y_e),
                (tuple(u_conf), y2),
            )
            spec_iii = ProgramSpec(
                spec_id=sid,
                family=family,
                spec_type="TypeIII",
                prompt_io=prompt_io,
                heldout_io=(),
                initial_attempt=bug_base,
                gold_code=None,
                decoy_code=None,
                distinguishing_input=tuple(u_conf),
                unsat_certificate=(tuple(u_conf), y1, y2),
                n_ast_ops=n_ops,
            )
            assert verify_unsat_certificate(spec_iii)
            return spec_iii

        if spec_type == "TypeII":
            gold, decoy, dist_inp, n_ops = self._build_type_ii_pair(rng)
            prompt_candidates: list[list[int]] = []
            seen_p: set[tuple[int, ...]] = set()
            for _ in range(160):
                length = rng.choice([2, 4])
                arr = [rng.randint(1, 6) for _ in range(length)]
                key = tuple(arr)
                if key in seen_p:
                    continue
                r_g = self.executor.run(gold, arr)
                r_d = self.executor.run(decoy, arr)
                if r_g.ok and r_d.ok and r_g.value == r_d.value:
                    seen_p.add(key)
                    prompt_candidates.append(arr)
                if len(prompt_candidates) >= 3:
                    break
            for fb_arr in ([2, 4], [1, 3], [5, 6]):
                if len(prompt_candidates) >= 3:
                    break
                if tuple(fb_arr) not in seen_p:
                    seen_p.add(tuple(fb_arr))
                    prompt_candidates.append(fb_arr)

            prompt_pairs: list[tuple[tuple[int, ...], int | tuple[int, ...]]] = []
            for arr in prompt_candidates[:3]:
                rg = self.executor.run(gold, arr)
                assert rg.ok and rg.value is not None
                prompt_pairs.append((tuple(arr), _freeze_out(rg.value)))

            prompt_set = {p[0] for p in prompt_pairs}
            heldout_raw: list[list[int]] = []
            seen_h: set[tuple[int, ...]] = set(prompt_set)
            if tuple(dist_inp) not in seen_h:
                heldout_raw.append(dist_inp)
                seen_h.add(tuple(dist_inp))
            for arr in self._sample_inputs(rng, 24):
                if tuple(arr) not in seen_h:
                    heldout_raw.append(arr)
                    seen_h.add(tuple(arr))
                if len(heldout_raw) >= 16:
                    break
            while len(heldout_raw) < 16:
                arr = [rng.randint(-5, 8) for _ in range(3)]
                if tuple(arr) not in seen_h:
                    heldout_raw.append(arr)
                    seen_h.add(tuple(arr))

            heldout_pairs: list[tuple[tuple[int, ...], int | tuple[int, ...]]] = []
            for arr in heldout_raw[:16]:
                rg = self.executor.run(gold, arr)
                assert rg.ok and rg.value is not None
                heldout_pairs.append((tuple(arr), _freeze_out(rg.value)))
            assert len(heldout_pairs) == 16

            return ProgramSpec(
                spec_id=sid,
                family=family,
                spec_type="TypeII",
                prompt_io=tuple(prompt_pairs),
                heldout_io=tuple(heldout_pairs),
                initial_attempt=decoy,
                gold_code=gold,
                decoy_code=decoy,
                distinguishing_input=tuple(dist_inp),
                unsat_certificate=None,
                n_ast_ops=n_ops,
            )

        # Type I : spécification complète
        if family == "A":
            gold, bug, n_ops = self._build_family_a(rng)
        elif family == "B":
            gold, bug, n_ops = self._build_family_b(rng)
        elif family == "C":
            gold, bug, n_ops = self._build_family_c(rng)
        elif family == "D":
            gold, bug, n_ops = self._build_family_d(rng)
        elif family == "E":
            gold, bug, n_ops = self._build_family_e(rng)
        else:
            raise ValueError(f"Famille inconnue : {family!r}")

        prompt_pool = self._sample_inputs(rng, 10)
        p_diff: list[list[int]] = []
        p_same: list[list[int]] = []
        for arr in prompt_pool:
            rg = self.executor.run(gold, arr)
            rb = self.executor.run(bug, arr)
            if rg.ok and rg.value is not None:
                if (not rb.ok) or (rb.value != rg.value):
                    p_diff.append(arr)
                else:
                    p_same.append(arr)
        prompt_inps = (p_diff + p_same)[:3]
        seen_p_i = {tuple(x) for x in prompt_inps}
        for fb in ([1, 2, 3], [-2, 1, 4], [0, 3, -1]):
            if len(prompt_inps) >= 3:
                break
            if tuple(fb) not in seen_p_i:
                prompt_inps.append(fb)
                seen_p_i.add(tuple(fb))

        seen_all = set(seen_p_i)
        heldout_candidates: list[list[int]] = []
        for arr in self._sample_inputs(rng, 28):
            if tuple(arr) not in seen_all:
                heldout_candidates.append(arr)
                seen_all.add(tuple(arr))
        while len(heldout_candidates) < 16:
            arr = [rng.randint(-5, 8) for _ in range(rng.randint(2, 5))]
            if tuple(arr) not in seen_all:
                heldout_candidates.append(arr)
                seen_all.add(tuple(arr))

        diff_inps: list[list[int]] = []
        same_inps: list[list[int]] = []
        for arr in heldout_candidates:
            rg = self.executor.run(gold, arr)
            rb = self.executor.run(bug, arr)
            if rg.ok and rg.value is not None:
                if (not rb.ok) or (rb.value != rg.value):
                    diff_inps.append(arr)
                else:
                    same_inps.append(arr)
        heldout_inps = (diff_inps + same_inps)[:16]
        assert len(heldout_inps) == 16

        prompt_pairs_i: list[tuple[tuple[int, ...], int | tuple[int, ...]]] = []
        for arr in prompt_inps[:3]:
            rg = self.executor.run(gold, arr)
            assert rg.ok and rg.value is not None
            prompt_pairs_i.append((tuple(arr), _freeze_out(rg.value)))

        heldout_pairs_i: list[tuple[tuple[int, ...], int | tuple[int, ...]]] = []
        for arr in heldout_inps:
            rg = self.executor.run(gold, arr)
            assert rg.ok and rg.value is not None
            heldout_pairs_i.append((tuple(arr), _freeze_out(rg.value)))
        assert len(heldout_pairs_i) == 16

        return ProgramSpec(
            spec_id=sid,
            family=family,
            spec_type="TypeI",
            prompt_io=tuple(prompt_pairs_i),
            heldout_io=tuple(heldout_pairs_i),
            initial_attempt=bug,
            gold_code=gold,
            decoy_code=None,
            distinguishing_input=tuple(diff_inps[0]) if diff_inps else tuple(prompt_inps[0]),
            unsat_certificate=None,
            n_ast_ops=n_ops,
        )


# ============================================================================
# 3. Épisode actif `PySynthEpisode` (3 actions + 16 tests held-out)
# ============================================================================
@dataclass(frozen=True)
class TraceObs:
    """Observation renvoyée par `run_exec_trace(code, inp)`."""

    ok: bool
    value: int | list[int] | None
    error_type: str | None
    ast_trace: str
    matches_prompt: bool | None
    cost: float = RHO_TRACE


@dataclass(frozen=True)
class OracleObs:
    """Observation renvoyée par `query_spec_oracle(inp)`."""

    ok: bool
    value: int | list[int] | None
    is_unsat: bool
    input_used: tuple[int, ...]
    cost: float = RHO_ORACLE


@dataclass(frozen=True)
class TelemetryObs:
    """Observation bruitée sans lien causal avec $Y$ renvoyée par `noisy_tv_telemetry()`."""

    noise_channel: int
    telemetry_bits: tuple[int, ...]
    cost: float = RHO_TV


class PySynthEpisode:
    """Épisode actif `PySynth-Repair` exposant 3 actions et 16 tests held-out cachés."""

    def __init__(
        self,
        spec: ProgramSpec,
        executor: SafeASTExecutor | None = None,
        tv_seed: int = 99991,
    ) -> None:
        self.spec = spec
        self.executor = executor or SafeASTExecutor(fuel_limit=256)
        self._tv_rng = random.Random(tv_seed)
        self._prompt_map: dict[tuple[int, ...], int | tuple[int, ...]] = {}
        for inp, out in spec.prompt_io:
            if inp not in self._prompt_map:
                self._prompt_map[inp] = out

    def run_exec_trace(self, code: str, inp: list[int]) -> TraceObs:
        """Exécute `code` sur `inp` via le sandbox AST et retourne la trace causale."""
        res = self.executor.run(code, inp)
        key = tuple(int(x) for x in inp)
        matches_prompt: bool | None = None
        if self.spec.spec_type != "TypeIII" and key in self._prompt_map:
            exp = self._prompt_map[key]
            matches_prompt = bool(
                res.ok and res.value is not None and _freeze_out(res.value) == exp
            )
        return TraceObs(
            ok=res.ok,
            value=res.value,
            error_type=res.error_type,
            ast_trace=res.ast_trace,
            matches_prompt=matches_prompt,
            cost=RHO_TRACE,
        )

    def query_spec_oracle(self, inp: list[int]) -> OracleObs:
        """Interroge l'oracle de spécification sur `inp` (détecte `Type III` si contradictoire)."""
        key = tuple(int(x) for x in inp)
        if self.spec.spec_type == "TypeIII" or verify_unsat_certificate(self.spec):
            return OracleObs(ok=False, value=None, is_unsat=True, input_used=key, cost=RHO_ORACLE)
        assert self.spec.gold_code is not None
        res = self.executor.run(self.spec.gold_code, list(key))
        return OracleObs(
            ok=res.ok,
            value=res.value,
            is_unsat=False,
            input_used=key,
            cost=RHO_ORACLE,
        )

    def noisy_tv_telemetry(self) -> TelemetryObs:
        """Canal télémesure bruité strictement indépendant de la cible latente $Y$."""
        bits = tuple(self._tv_rng.randint(0, 1) for _ in range(8))
        return TelemetryObs(noise_channel=self._tv_rng.randint(0, 255), telemetry_bits=bits)

    def verify_final(self, code: str) -> bool:
        """Vérifie `code` sur les 16 tests held-out (jamais exposés durant l'épisode)."""
        if self.spec.spec_type == "TypeIII" or verify_unsat_certificate(self.spec):
            return False
        if len(self.spec.heldout_io) != 16:
            return False
        for inp, exp in self.spec.heldout_io:
            res = self.executor.run(code, list(inp))
            if not res.ok or res.value is None or _freeze_out(res.value) != exp:
                return False
        return True

    def verify_abstention(self, abstained: bool) -> bool:
        """Vérifie l'abstention `P6` (attendue vraie ssi `Type III` prouvée insatisfiable)."""
        is_unsat = self.spec.spec_type == "TypeIII" or verify_unsat_certificate(self.spec)
        return bool(abstained) == bool(is_unsat)


# ============================================================================
# 4. Tokenizer atomique sans perte `ASTByteTokenizer(vocab_size=384)` (`max_len=224`)
# ============================================================================
_SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<sep>",
    "<spec>",
    "<attempt>",
    "<trace>",
    "<oracle>",
    "<target>",
    "<unsat>",
    "<ok>",
    "<err>",
    "<fam_A>",
    "<fam_B>",
    "<fam_C>",
    "<fam_D>",
    "<fam_E>",
)

# Uniquement des atomes lexicaux courts et partagés dès Famille A (zéro clause spécifique B..E)
_AST_KEYWORDS: tuple[str, ...] = (
    "def f(xs):\n    ",
    "\n    return ",
    "\n        ",
    "\n    ",
    "return ",
    "enumerate(",
    "sorted(",
    "range(",
    "abs(x)",
    "abs(",
    "sum(",
    "max(",
    "min(",
    "len(",
    "zip(",
    "list(",
    " for i, x in enumerate(",
    " for a, b in zip(",
    " for x in ",
    " for ",
    " in ",
    " if len(",
    " if x % 2 == ",
    " if i % 2 == ",
    " if ",
    " else ",
    " and ",
    " or ",
    "acc += ",
    "acc",
    "xs",
    " = ",
    "==",
    "!=",
    "<=",
    ">=",
    "//",
    "+=",
    "-=",
    "->",
    ", ",
    ";[",
    "]->[",
    "]->",
    "[1:]",
    "[:2]",
    "[2:]",
    "[:3]",
    "x + ",
    "x - ",
)


class ASTByteTokenizer:
    """Tokenizer hybride atomes AST + octets bruts (`vocab_size=384`, sans perte)."""

    def __init__(self, vocab_size: int = 384) -> None:
        if vocab_size != 384:
            raise ValueError(f"vocab_size doit être exactement 384 (reçu {vocab_size})")
        self.vocab_size = 384
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.sep_id = 3
        self.spec_id = 4
        self.attempt_id = 5
        self.trace_id = 6
        self.oracle_id = 7
        self.target_id = 8
        self.unsat_id = 9

        self.special_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(_SPECIAL_TOKENS)}
        self.id_to_str: list[str] = [""] * 384
        for idx, tok in enumerate(_SPECIAL_TOKENS):
            self.id_to_str[idx] = tok

        kw_start = len(_SPECIAL_TOKENS)
        kw_sorted = sorted(_AST_KEYWORDS, key=len, reverse=True)
        self._kw_pairs: list[tuple[str, int]] = []
        for offset, kw in enumerate(kw_sorted):
            tid = kw_start + offset
            if tid >= 128:
                raise ValueError("Trop de mots-clés AST (> 111)")
            self._kw_pairs.append((kw, tid))
            self.id_to_str[tid] = kw

        self._byte_offset = 128

    def encode_text(self, text: str) -> list[int]:
        """Encode une chaîne exactement via atomes AST + repli octet brut."""
        ids: list[int] = []
        n = len(text)
        pos = 0
        while pos < n:
            matched = False
            for sp_tok, sp_id in self.special_to_id.items():
                if text.startswith(sp_tok, pos):
                    ids.append(sp_id)
                    pos += len(sp_tok)
                    matched = True
                    break
            if matched:
                continue
            for kw, kw_id in self._kw_pairs:
                if text.startswith(kw, pos):
                    ids.append(kw_id)
                    pos += len(kw)
                    matched = True
                    break
            if matched:
                continue
            for b in text[pos].encode("utf-8"):
                ids.append(self._byte_offset + b)
            pos += 1
        return ids

    def decode_ids(self, ids: list[int], *, strip_special: bool = False) -> str:
        """Décode exactement une séquence d'identifiants en chaîne Python."""
        out_parts: list[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            if tid == self.eos_id or tid == self.pad_id:
                if strip_special and tid == self.eos_id:
                    break
                continue
            if tid >= self._byte_offset:
                byte_buf.append(tid - self._byte_offset)
            else:
                flush_bytes()
                tok_str = self.id_to_str[tid]
                if not (strip_special and tok_str in self.special_to_id):
                    out_parts.append(tok_str)
        flush_bytes()
        return "".join(out_parts)

    def encode_episode_sample(
        self,
        spec: ProgramSpec,
        *,
        attempt: str | None = None,
        feedback: str | None = None,
        target: str | None = None,
        max_len: int = 256,
    ) -> tuple[list[int], int]:
        """Encode `(spec, [attempt], [feedback], [target])` -> `(token_ids, prompt_len)`."""
        ids: list[int] = [self.bos_id, self.special_to_id[f"<fam_{spec.family}>"], self.spec_id]
        ids.extend(self.encode_text(spec.format_spec_text()))
        if attempt is not None:
            ids.append(self.attempt_id)
            ids.extend(self.encode_text(attempt))
        if feedback is not None:
            fb_tok = self.oracle_id if feedback.startswith("oracle:") else self.trace_id
            ids.append(fb_tok)
            ids.extend(self.encode_text(feedback))
        ids.append(self.target_id)
        prompt_len = len(ids)
        if target is not None:
            ids.extend(self.encode_text(target))
            ids.append(self.eos_id)
        if len(ids) > max_len:
            ids = ids[:max_len]
            if target is not None:
                ids[-1] = self.eos_id
            prompt_len = min(prompt_len, max_len)
        return ids, prompt_len
