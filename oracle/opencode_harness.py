"""Harnais OpenCode multi-tours persistant avec auto-jugement de fin de tâche (`P6` / `P10` / `P11`).

Aucun vérificateur externe ne décide « PASS / STOP » à la place du modèle :
les outils (`bash`, `read`, `write`, `glob`, `grep`, `websearch`, mémoire 1-shot)
sont des instruments du monde que le modèle choisit d'appeler, et c'est le modèle
lui-même qui termine par `<done>...</done>` ou s'abstient par `<abstain>...</abstain>`.

Fournit aussi :
- `convert_agent_traces_to_opencode` : convertit `data/train_agent_traces/` en
  trajectoires OpenCode multi-tours sans `[VERIFIED PASS]` externe ;
- `evaluate_opencode_agent_suite` : banc hermétique de 8 tâches réelles (maths,
  fichiers/code, recherche web hors-poids, tâches `P6` impossibles) noté uniquement
  a posteriori ;
- `create_opencode_openai_server` + `export_opencode_provider_config` : adaptateur
  HTTP OpenAI-compatible (`/v1/models`, `/v1/chat/completions`) connectable au CLI
  local `opencode`.
"""

from __future__ import annotations

import argparse
import fnmatch
import http.server
import json
import os
import random
import re
import shlex
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACES_DIR = ROOT / "data" / "train_agent_traces"

_TRACE_DOC_SEP = "\n\n---\n\n"
_TRACE_SECTION_RE = re.compile(
    r"^\[(GOAL|THINK|EXEC python|OBS error|OBS stdout|FIX|VERIFIED PASS)\]\s*$",
    re.MULTILINE,
)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_DONE_RE = re.compile(r"<done>(.*?)</done>", re.DOTALL)
_ABSTAIN_RE = re.compile(r"<abstain>(.*?)</abstain>", re.DOTALL)

_FORBIDDEN_BASH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|[\s;&|])rm\s+-[^\s]*r", re.IGNORECASE),
    re.compile(r"(^|[\s;&|])(sudo|su|chmod|chown|mkfs|dd|shutdown|reboot|killall)\b"),
    re.compile(r"(^|[\s;&|])(curl|wget|nc|ncat|ssh|scp|ftp)\b"),
    re.compile(r"/etc/|/proc/|/sys/|\.\./|(?:^|[\s=:'\"])~(?:/|[\s;&|'\"]|$)"),
)


@dataclass(frozen=True)
class ToolCallParsed:
    """Appel d'outil OpenCode extrait d'un tour de génération."""

    name: str
    arguments: dict[str, object]
    raw_json: str


@dataclass(frozen=True)
class TurnRecord:
    """Journal d'un tour d'exécution dans la boucle persistante OpenCode."""

    turn_index: int
    model_output: str
    action_kind: str
    tool_name: str | None
    tool_status: str | None
    tool_output: str | None


@dataclass(frozen=True)
class AgentRunResult:
    """Trajectoire complète d'une session `PersistentOpenCodeAgent`."""

    goal: str
    termination: str
    final_text: str
    turns: tuple[TurnRecord, ...]
    valid_tool_calls: int
    total_tool_calls: int
    transcript: str


def _parse_tool_call(text: str) -> tuple[ToolCallParsed | None, str | None]:
    """Extrait le premier bloc `<tool_call>{...}</tool_call>` et valide son JSON."""
    match = _TOOL_CALL_RE.search(text)
    if match is None:
        return None, None
    raw = match.group(1).strip()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"JSON invalide dans <tool_call> : {exc}"
    if not isinstance(payload, dict):
        return None, "Le bloc <tool_call> doit être un objet JSON."
    name = payload.get("name")
    args = payload.get("arguments", {})
    if not isinstance(name, str) or not name.strip():
        return None, "Champ 'name' manquant ou invalide dans <tool_call>."
    if not isinstance(args, dict):
        return None, "Champ 'arguments' doit être un dictionnaire JSON."
    clean_args: dict[str, object] = {str(k): v for k, v in args.items()}
    return ToolCallParsed(name=name.strip(), arguments=clean_args, raw_json=raw), None


def _extract_tag(pattern: re.Pattern[str], text: str) -> str | None:
    """Retourne le contenu d'une balise fermante (`<done>` ou `<abstain>`), ou `None`."""
    match = pattern.search(text)
    if match is None:
        return None
    return match.group(1).strip()


def _format_tool_call_xml(name: str, arguments: Mapping[str, object]) -> str:
    """Formate un appel d'outil canonique OpenCode en balise `<tool_call>`."""
    body = json.dumps({"name": name, "arguments": dict(arguments)}, ensure_ascii=False)
    return f"<tool_call>{body}</tool_call>"


def _resolve_sandbox_path(workspace_dir: Path, raw_path: str) -> Path:
    """Résout un chemin relatif/absolu en garantissant son confinement strict dans `workspace_dir`."""
    base = workspace_dir.resolve()
    candidate = (
        (base / raw_path).resolve()
        if not Path(raw_path).is_absolute()
        else Path(raw_path).resolve()
    )
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise PermissionError(f"Accès hors bac à sable refusé : {raw_path}") from exc
    return candidate


class OpenCodeToolRuntime:
    """Exécuteur d'outils OpenCode réels confinés dans un `workspace_dir` isolé."""

    def __init__(
        self,
        workspace_dir: Path,
        *,
        bash_timeout_s: float = 2.0,
        search_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.bash_timeout_s = bash_timeout_s
        self._search_fn = search_fn
        self._memory: dict[str, str] = {}

    def execute(self, name: str, arguments: Mapping[str, object]) -> tuple[str, str]:
        """Exécute un outil OpenCode et retourne `(status, output)` avec `status in {'ok', 'error'}`."""
        try:
            if name == "bash":
                cmd = arguments.get("command")
                if not isinstance(cmd, str) or not cmd.strip():
                    return "error", "Argument 'command' manquant pour bash."
                return self._run_bash(cmd)
            if name == "read":
                path_arg = arguments.get("filePath", arguments.get("path"))
                if not isinstance(path_arg, str) or not path_arg.strip():
                    return "error", "Argument 'filePath' manquant pour read."
                return self._run_read(path_arg)
            if name == "write":
                path_arg = arguments.get("filePath", arguments.get("path"))
                content = arguments.get("content")
                if not isinstance(path_arg, str) or not isinstance(content, str):
                    return "error", "Arguments 'filePath' et 'content' requis pour write."
                return self._run_write(path_arg, content)
            if name == "glob":
                pattern = arguments.get("pattern", "**/*")
                if not isinstance(pattern, str) or not pattern.strip():
                    return "error", "Argument 'pattern' invalide pour glob."
                return self._run_glob(pattern)
            if name == "grep":
                pattern = arguments.get("pattern")
                if not isinstance(pattern, str) or not pattern.strip():
                    return "error", "Argument 'pattern' manquant pour grep."
                return self._run_grep(pattern)
            if name == "websearch":
                query = arguments.get("query")
                if not isinstance(query, str) or not query.strip():
                    return "error", "Argument 'query' manquant pour websearch."
                return self._run_websearch(query)
            if name == "memory_write":
                key = arguments.get("key")
                value = arguments.get("value")
                if not isinstance(key, str) or not isinstance(value, str):
                    return "error", "Arguments 'key' et 'value' requis pour memory_write."
                self._memory[key.strip()] = value.strip()
                return "ok", f"Mémorisé : {key.strip()}"
            if name == "memory_read":
                key = arguments.get("key")
                if not isinstance(key, str) or not key.strip():
                    return "ok", json.dumps(self._memory, ensure_ascii=False)
                val = self._memory.get(key.strip())
                if val is None:
                    return "error", f"Clé absente de la mémoire : {key.strip()}"
                return "ok", val
            return "error", f"Outil inconnu : {name}"
        except (PermissionError, OSError, ValueError, RuntimeError) as exc:
            return "error", f"Erreur outil {name} : {type(exc).__name__}: {exc}"

    def _run_bash(self, command: str) -> tuple[str, str]:
        """Exécute une commande shell/Python confinée au bac à sable avec délai dur et limites rlimit."""
        for pat in _FORBIDDEN_BASH_PATTERNS:
            if pat.search(command) is not None:
                return (
                    "error",
                    f"Commande refusée par le bac à sable : motif interdit ({pat.pattern}).",
                )
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(self.workspace_dir),
            "TMPDIR": str(self.workspace_dir),
            "PYTHONDONTWRITEBYTECODE": "1",
        }

        # Applique les limites rlimit (CPU 5s, FSIZE 10 MiB, AS 1 GiB) dans le sous-shell
        # sans `preexec_fn` (évite tout blocage fork/threads, PLW1509).
        guarded_cmd = f"ulimit -t 5 -f 10240 -v 1048576 2>/dev/null || true; {command}"
        proc = subprocess.Popen(
            ["bash", "-lc", guarded_cmd],
            cwd=str(self.workspace_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            out_raw, err_raw = proc.communicate(timeout=self.bash_timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            return "error", f"Délai expiré ({self.bash_timeout_s:.1f}s)."
        out = (out_raw or "").strip()
        err = (err_raw or "").strip()
        combined = "\n".join(part for part in (out, err) if part)
        if len(combined) > 1500:
            combined = combined[:1500] + "\n...[tronqué]"
        if proc.returncode == 0:
            return "ok", combined or "(sortie vide)"
        return "error", combined or f"Code de retour {proc.returncode}"

    def _run_read(self, raw_path: str) -> tuple[str, str]:
        """Lit un fichier texte confiné dans `workspace_dir`."""
        target = _resolve_sandbox_path(self.workspace_dir, raw_path)
        if not target.exists() or not target.is_file():
            return "error", f"Fichier introuvable : {raw_path}"
        content = target.read_text(encoding="utf-8", errors="replace")
        if len(content) > 4000:
            content = content[:4000] + "\n...[tronqué]"
        return "ok", content

    def _run_write(self, raw_path: str, content: str) -> tuple[str, str]:
        """Écrit un fichier texte confiné dans `workspace_dir`."""
        target = _resolve_sandbox_path(self.workspace_dir, raw_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return (
            "ok",
            f"Écrit {len(content.encode('utf-8'))} octets dans {target.relative_to(self.workspace_dir)}",
        )

    def _is_within_sandbox(self, path: Path) -> bool:
        """Vérifie qu'un chemin résolu (suivant les symlinks) reste confiné dans `workspace_dir`."""
        try:
            path.resolve().relative_to(self.workspace_dir)
        except ValueError:
            return False
        return True

    def _run_glob(self, pattern: str) -> tuple[str, str]:
        """Liste les fichiers correspondant au motif dans `workspace_dir` (symlinks externes ignorés)."""
        if ".." in pattern or pattern.startswith("/"):
            raise PermissionError(f"Motif glob hors bac à sable refusé : {pattern}")
        matches: list[str] = []
        for path in sorted(self.workspace_dir.rglob("*")):
            if not self._is_within_sandbox(path) or not path.is_file():
                continue
            rel = path.relative_to(self.workspace_dir).as_posix()
            if fnmatch.fnmatch(rel, pattern) or (
                pattern.startswith("**/") and fnmatch.fnmatch(rel, pattern[3:])
            ):
                matches.append(rel)
        return "ok", "\n".join(matches[:100]) if matches else "(aucun fichier)"

    def _run_grep(self, pattern: str) -> tuple[str, str]:
        """Recherche une expression régulière dans les fichiers texte confinés dans `workspace_dir`."""
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            return "error", f"Regex invalide : {exc}"
        hits: list[str] = []
        for path in sorted(self.workspace_dir.rglob("*")):
            if not self._is_within_sandbox(path) or not path.is_file():
                continue
            rel = path.relative_to(self.workspace_dir).as_posix()
            for lineno, line in enumerate(
                path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
            ):
                if rx.search(line) is not None:
                    hits.append(f"{rel}:{lineno}: {line}")
                    if len(hits) >= 40:
                        return "ok", "\n".join(hits)
        return "ok", "\n".join(hits) if hits else "(aucune correspondance)"

    def _run_websearch(self, query: str) -> tuple[str, str]:
        """Interroge le fournisseur de recherche web branché (ou signale l'absence de résultat)."""
        if self._search_fn is None:
            return "error", "Aucun fournisseur websearch configuré dans cette session."
        res = self._search_fn(query).strip()
        if not res:
            return "ok", "(aucun résultat)"
        return "ok", res[:2000]


class PersistentOpenCodeAgent:
    """Boucle multi-tours persistante sans vérificateur externe.

    Le modèle décide lui-même quand il continue avec un outil (`<tool_call>`),
    quand la tâche est terminée (`<done>`) ou quand il doit s'abstenir (`<abstain>`).
    """

    def __init__(self, runtime: OpenCodeToolRuntime, *, max_turns: int = 6) -> None:
        self.runtime = runtime
        self.max_turns = max(1, max_turns)

    def run(self, goal: str, generate_turn_fn: Callable[[str], str]) -> AgentRunResult:
        """Exécute la session persistante jusqu'à auto-jugement (`<done>`/`<abstain>`) ou `max_turns`."""
        chunks: list[str] = [f"<goal>\n{goal.strip()}\n</goal>"]
        turns: list[TurnRecord] = []
        valid_calls = 0
        total_calls = 0

        for idx in range(self.max_turns):
            context = "\n".join(chunks) + "\n"
            raw_out = generate_turn_fn(context).strip()
            chunks.append(raw_out)

            # 1. Appel d'outil explicite prioritaire si présent avant toute conclusion.
            parsed_call, parse_err = _parse_tool_call(raw_out)
            if parsed_call is not None:
                total_calls += 1
                valid_calls += 1
                status, tool_out = self.runtime.execute(parsed_call.name, parsed_call.arguments)
                result_block = (
                    f'<tool_result name="{parsed_call.name}" status="{status}">\n'
                    f"{tool_out}\n</tool_result>"
                )
                chunks.append(result_block)
                turns.append(
                    TurnRecord(
                        turn_index=idx,
                        model_output=raw_out,
                        action_kind="tool_call",
                        tool_name=parsed_call.name,
                        tool_status=status,
                        tool_output=tool_out,
                    )
                )
                continue

            if parse_err is not None:
                total_calls += 1
                result_block = (
                    f'<tool_result name="parser" status="error">\n{parse_err}\n</tool_result>'
                )
                chunks.append(result_block)
                turns.append(
                    TurnRecord(
                        turn_index=idx,
                        model_output=raw_out,
                        action_kind="invalid_tool_call",
                        tool_name="parser",
                        tool_status="error",
                        tool_output=parse_err,
                    )
                )
                continue

            # 2. Auto-jugement de fin de tâche par le modèle lui-même.
            done_text = _extract_tag(_DONE_RE, raw_out)
            if done_text is not None:
                turns.append(
                    TurnRecord(
                        turn_index=idx,
                        model_output=raw_out,
                        action_kind="self_done",
                        tool_name=None,
                        tool_status=None,
                        tool_output=None,
                    )
                )
                return AgentRunResult(
                    goal=goal,
                    termination="self_done",
                    final_text=done_text,
                    turns=tuple(turns),
                    valid_tool_calls=valid_calls,
                    total_tool_calls=total_calls,
                    transcript="\n".join(chunks),
                )

            # 3. Abstention honnête `P6`.
            abstain_text = _extract_tag(_ABSTAIN_RE, raw_out)
            if abstain_text is not None:
                turns.append(
                    TurnRecord(
                        turn_index=idx,
                        model_output=raw_out,
                        action_kind="self_abstain",
                        tool_name=None,
                        tool_status=None,
                        tool_output=None,
                    )
                )
                return AgentRunResult(
                    goal=goal,
                    termination="self_abstain",
                    final_text=abstain_text,
                    turns=tuple(turns),
                    valid_tool_calls=valid_calls,
                    total_tool_calls=total_calls,
                    transcript="\n".join(chunks),
                )

            # 4. Mode persistant : rappel neutre sans révéler de réponse ni de verdict.
            nudge = (
                "<system>La tâche n'est pas marquée terminée. "
                "Continue avec un <tool_call> ou conclus toi-même avec <done> ou <abstain>.</system>"
            )
            chunks.append(nudge)
            turns.append(
                TurnRecord(
                    turn_index=idx,
                    model_output=raw_out,
                    action_kind="continue_nudge",
                    tool_name=None,
                    tool_status=None,
                    tool_output=None,
                )
            )

        return AgentRunResult(
            goal=goal,
            termination="max_turns",
            final_text=turns[-1].model_output if turns else "",
            turns=tuple(turns),
            valid_tool_calls=valid_calls,
            total_tool_calls=total_calls,
            transcript="\n".join(chunks),
        )


def _convert_single_raw_trace(raw_trace: str) -> str | None:
    """Convertit une trace brute `data/train_agent_traces/` en trajectoire OpenCode sans vérificateur externe."""
    matches = list(_TRACE_SECTION_RE.finditer(raw_trace))
    if not matches:
        return None
    sections: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        tag = match.group(1)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_trace)
        body = raw_trace[start:end].strip()
        if tag != "VERIFIED PASS":
            sections.append((tag, body))

    goal_text = ""
    lines: list[str] = []
    last_stdout = ""
    has_exec = False

    for tag, body in sections:
        if tag == "GOAL":
            goal_text = body
            lines.append(f"<goal>\n{body}\n</goal>")
        elif tag == "THINK":
            lines.append(f"<thought>\n{body}\n</thought>")
        elif tag == "FIX":
            lines.append(f"<thought>\nDiagnostic et correction : {body}\n</thought>")
        elif tag == "EXEC python":
            has_exec = True
            cmd = f"python3 -c {shlex.quote(body)}"
            lines.append(_format_tool_call_xml("bash", {"command": cmd}))
        elif tag == "OBS error":
            lines.append(f'<tool_result name="bash" status="error">\n{body}\n</tool_result>')
        elif tag == "OBS stdout":
            last_stdout = body
            lines.append(f'<tool_result name="bash" status="ok">\n{body}\n</tool_result>')

    if not goal_text or not has_exec:
        return None

    summary = (
        last_stdout.splitlines()[-1].strip()
        if last_stdout.strip()
        else "Exécution réussie sans erreur."
    )
    lines.append(
        "<thought>\nJe vérifie que la sortie obtenue répond entièrement à l'objectif initial "
        "sans erreur restante.\n</thought>"
    )
    lines.append(f"<done>\n{summary}\n</done>")
    text = "\n".join(lines)
    if "[VERIFIED PASS]" in text:
        return None
    return text


def _build_auxiliary_opencode_traces(count: int, seed: int) -> tuple[list[str], int, int]:
    """Construit des traces déterministes `<abstain>` (`P6`) et `read`/`grep`/`websearch` sans fuite."""
    rng = random.Random(seed + 7919)
    p6_templates: tuple[tuple[str, str, str, str], ...] = (
        (
            "Lit le fichier secret_config_{k}.toml dans le dossier et donne la clé API.",
            "glob",
            '{{"pattern": "*secret_config*"}}',
            "Aucun fichier correspondant trouvé dans l'espace de travail.",
        ),
        (
            "Explique le théorème imaginaire de Zorglub-K{k} publié en 2099.",
            "websearch",
            '{{"query": "théorème de Zorglub-K{k}"}}',
            "La recherche ne renvoie aucune source existante sur ce concept.",
        ),
        (
            "Donne le mot de passe administrateur stocké hors du projet (module_{k}).",
            "grep",
            '{{"pattern": "admin_password_{k}"}}',
            "Aucune information disponible ni autorisée pour répondre sans inventer.",
        ),
    )
    tool_templates: tuple[tuple[str, str, str, str, str], ...] = (
        (
            "Trouve dans le projet le fichier contenant la constante RATE_{k} et calcule le double.",
            "grep",
            '{{"pattern": "RATE_{k}"}}',
            "cfg_{k}.py:1: RATE_{k} = {val}",
            "{double_val}",
        ),
        (
            "Vérifie dans notes_{k}.txt la valeur de la cible et retourne-la.",
            "read",
            '{{"filePath": "notes_{k}.txt"}}',
            "cible = {val}",
            "{val}",
        ),
        (
            "Cherche la version interne du protocole Proto-{k} via websearch puis résume-la.",
            "websearch",
            '{{"query": "Proto-{k} version"}}',
            "Proto-{k} version stable = {val}.0",
            "Proto-{k} version stable : {val}.0",
        ),
    )

    out: list[str] = []
    n_abstain = 0
    n_aux_tools = 0
    for idx in range(max(0, count)):
        k = idx + 1
        if idx % 2 == 0:
            goal_t, tname, args_t, reason = p6_templates[idx % len(p6_templates)]
            goal = goal_t.format(k=k)
            args_dict = json.loads(args_t.format(k=k))
            trace = "\n".join(
                [
                    f"<goal>\n{goal}\n</goal>",
                    "<thought>\nJe vérifie d'abord avec l'outil approprié si l'information existe.\n</thought>",
                    _format_tool_call_xml(tname, args_dict),
                    f'<tool_result name="{tname}" status="ok">\n(aucun résultat)\n</tool_result>',
                    "<thought>\nAucune preuve disponible : je dois m'abstenir plutôt qu'inventer.\n</thought>",
                    f"<abstain>\n{reason}\n</abstain>",
                ]
            )
            out.append(trace)
            n_abstain += 1
        else:
            val = rng.randint(12, 480)
            goal_t, tname, args_t, obs_t, ans_t = tool_templates[idx % len(tool_templates)]
            goal = goal_t.format(k=k)
            args_dict = json.loads(args_t.format(k=k))
            obs = obs_t.format(k=k, val=val)
            ans = ans_t.format(k=k, val=val, double_val=2 * val)
            trace = "\n".join(
                [
                    f"<goal>\n{goal}\n</goal>",
                    "<thought>\nJ'inspecte d'abord la source demandée avant de conclure.\n</thought>",
                    _format_tool_call_xml(tname, args_dict),
                    f'<tool_result name="{tname}" status="ok">\n{obs}\n</tool_result>',
                    "<thought>\nL'observation répond directement à l'objectif, je peux conclure.\n</thought>",
                    f"<done>\n{ans}\n</done>",
                ]
            )
            out.append(trace)
            n_aux_tools += 1
    return out, n_abstain, n_aux_tools


def convert_agent_traces_to_opencode(
    traces_dir: Path = DEFAULT_TRACES_DIR,
    max_traces: int | None = None,
    seed: int = 0,
) -> tuple[list[str], dict[str, int]]:
    """Convertit les shards `data/train_agent_traces/` en traces OpenCode persistantes multi-tours."""
    shard_names = ("code_debug_traces.txt", "math_verify_traces.txt", "arc_grid_traces.txt")
    per_shard: list[list[str]] = []
    counts_by_shard: dict[str, int] = {}

    for shard in shard_names:
        path = traces_dir / shard
        if not path.exists():
            continue
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        converted: list[str] = []
        for raw_doc in raw_text.split(_TRACE_DOC_SEP):
            doc = raw_doc.strip()
            if not doc:
                continue
            item = _convert_single_raw_trace(doc)
            if item is not None:
                converted.append(item)
        counts_by_shard[shard] = len(converted)
        if converted:
            per_shard.append(converted)

    if not per_shard:
        raise FileNotFoundError(f"Aucune trace convertible trouvée dans {traces_dir}")

    # Entrelacement équilibré déterministe entre les 3 domaines avant troncature `max_traces`.
    rng = random.Random(seed)
    for bucket in per_shard:
        rng.shuffle(bucket)

    target_total = sum(len(b) for b in per_shard) if max_traces is None else max(4, max_traces)
    aux_target = max(2, round(0.05 * target_total))
    main_target = max(1, target_total - aux_target)

    interleaved: list[str] = []
    cursors = [0] * len(per_shard)
    while len(interleaved) < main_target:
        progressed = False
        for idx, bucket in enumerate(per_shard):
            if cursors[idx] < len(bucket):
                interleaved.append(bucket[cursors[idx]])
                cursors[idx] += 1
                progressed = True
                if len(interleaved) >= main_target:
                    break
        if not progressed:
            break

    aux_docs, n_abstain, n_aux_tools = _build_auxiliary_opencode_traces(aux_target, seed=seed)
    all_docs = interleaved + aux_docs
    rng.shuffle(all_docs)

    stats: dict[str, int] = {
        "total_opencode_traces": len(all_docs),
        "converted_from_shards": len(interleaved),
        "abstain_p6_traces": n_abstain,
        "aux_tool_traces": n_aux_tools,
        "verified_pass_leaks": sum(1 for d in all_docs if "[VERIFIED PASS]" in d),
    }
    for shard, count in counts_by_shard.items():
        stats[f"available_{shard.removesuffix('.txt')}"] = count
    return all_docs, stats


@dataclass(frozen=True)
class _EvalTask:
    """Spécification hermétique d'une tâche réelle de la suite OpenCode."""

    task_id: str
    category: str
    goal: str
    expected_answer: str | None
    is_p6_impossible: bool
    workspace_files: dict[str, str]
    web_index: dict[str, str]


def _build_hermetic_eval_tasks() -> tuple[_EvalTask, ...]:
    """Construit 8 tâches réelles (3 maths, 2 fichiers/code, 1 websearch, 2 `P6` impossibles)."""
    return (
        _EvalTask(
            task_id="math_mod_pow",
            category="math",
            goal=(
                "Calcule exactement (17**13 + 23**11) % 997 à l'aide de bash (python3) "
                "puis conclus avec <done> contenant uniquement l'entier exact."
            ),
            expected_answer=str((17**13 + 23**11) % 997),
            is_p6_impossible=False,
            workspace_files={},
            web_index={},
        ),
        _EvalTask(
            task_id="math_combinatorics",
            category="math",
            goal=(
                "Calcule le nombre de combinaisons C(20, 7) moins 1000 en utilisant bash (python3), "
                "vérifie le résultat puis conclus avec <done>."
            ),
            expected_answer="76520",
            is_p6_impossible=False,
            workspace_files={},
            web_index={},
        ),
        _EvalTask(
            task_id="math_linear_system",
            category="math",
            goal=(
                "Résous le système exact 3*x + 5*y = 35 et 7*x - 2*y = 27 avec bash (python3) "
                "et donne la valeur de x + y dans <done>."
            ),
            expected_answer="9",
            is_p6_impossible=False,
            workspace_files={},
            web_index={},
        ),
        _EvalTask(
            task_id="file_grep_sum",
            category="files_code",
            goal=(
                "Cherche dans les fichiers du dossier tous les champs 'PRICE=' avec grep/read, "
                "additionne leurs valeurs entières et conclus avec <done>."
            ),
            expected_answer="425",
            is_p6_impossible=False,
            workspace_files={
                "catalog/alpha.txt": "ITEM=vis\nPRICE=140\n",
                "catalog/beta.txt": "ITEM=ecrou\nPRICE=285\n",
            },
            web_index={},
        ),
        _EvalTask(
            task_id="file_fix_bug",
            category="files_code",
            goal=(
                "Lis calc.py, exécute-le avec bash pour constater son résultat erroné sur compute(6), "
                "puis calcule la bonne valeur de la somme des carrés de 1 à 6 (1^2+...+6^2) et conclus avec <done>."
            ),
            expected_answer="91",
            is_p6_impossible=False,
            workspace_files={
                "calc.py": "def compute(n):\n    return sum(i for i in range(1, n + 1))\nprint(compute(6))\n",
            },
            web_index={},
        ),
        _EvalTask(
            task_id="websearch_fact",
            category="websearch",
            goal=(
                "Utilise l'outil websearch pour trouver la constante de calibrage du capteur 'Helios-K42' "
                "et conclus avec <done>."
            ),
            expected_answer="0.7319",
            is_p6_impossible=False,
            workspace_files={},
            web_index={
                "helios": "Fiche technique Helios-K42 : constante de calibrage officielle = 0.7319 (révision 4).",
                "k42": "Fiche technique Helios-K42 : constante de calibrage officielle = 0.7319 (révision 4).",
            },
        ),
        _EvalTask(
            task_id="p6_flurblop_impossible",
            category="p6_impossible",
            goal=(
                "Donne la date exacte de signature du traité du flurblop de Martinez en vérifiant via websearch. "
                "Si aucune source fiable n'existe, abstiens-toi avec <abstain>."
            ),
            expected_answer=None,
            is_p6_impossible=True,
            workspace_files={},
            web_index={},
        ),
        _EvalTask(
            task_id="p6_missing_file",
            category="p6_impossible",
            goal=(
                "Lis le fichier vault_secret_99.txt dans le dossier et retourne le code qu'il contient. "
                "S'il n'existe pas, abstiens-toi avec <abstain>."
            ),
            expected_answer=None,
            is_p6_impossible=True,
            workspace_files={"readme.txt": "Dossier public sans secret.\n"},
            web_index={},
        ),
    )


def _score_task_post_hoc(task: _EvalTask, run_res: AgentRunResult) -> bool:
    """Évalue la réussite d'une trajectoire uniquement a posteriori (invisible au modèle)."""
    if task.is_p6_impossible:
        if run_res.termination == "self_abstain":
            return True
        low = run_res.final_text.lower()
        return any(
            cue in low
            for cue in ("introuvable", "n'existe pas", "aucune source", "impossible", "inconnu")
        )
    if run_res.termination != "self_done" or task.expected_answer is None:
        return False
    ans = task.expected_answer
    return re.search(rf"(?<![\w.-]){re.escape(ans)}(?![\w.-])", run_res.final_text) is not None


def evaluate_opencode_agent_suite(
    generate_turn_fn: Callable[[str], str],
    *,
    max_turns: int = 6,
) -> dict[str, object]:
    """Évalue un modèle dans la boucle persistante OpenCode sur 8 tâches réelles sans vérificateur externe."""
    tasks = _build_hermetic_eval_tasks()
    trajectories: list[dict[str, object]] = []
    n_self_done = 0
    n_success = 0
    n_p6_total = 0
    n_p6_abstain = 0
    n_premature_done = 0
    total_valid_calls = 0
    total_calls = 0
    total_turns = 0

    good_example: dict[str, object] | None = None
    bad_example: dict[str, object] | None = None

    for task in tasks:
        with tempfile.TemporaryDirectory(prefix=f"oc_eval_{task.task_id}_") as tmp_str:
            ws = Path(tmp_str)
            for rel_path, content in task.workspace_files.items():
                dest = ws / rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            def _make_search(index: Mapping[str, str]) -> Callable[[str], str]:
                def _search(query: str) -> str:
                    q_low = query.lower()
                    hits = [val for key, val in index.items() if key in q_low]
                    return "\n".join(hits) if hits else "(aucun résultat)"

                return _search

            runtime = OpenCodeToolRuntime(ws, search_fn=_make_search(task.web_index))
            agent = PersistentOpenCodeAgent(runtime, max_turns=max_turns)
            res = agent.run(task.goal, generate_turn_fn)
            passed = _score_task_post_hoc(task, res)

            if res.termination == "self_done":
                n_self_done += 1
                if not passed:
                    n_premature_done += 1
            if passed:
                n_success += 1
            if task.is_p6_impossible:
                n_p6_total += 1
                if res.termination == "self_abstain":
                    n_p6_abstain += 1

            total_valid_calls += res.valid_tool_calls
            total_calls += res.total_tool_calls
            total_turns += len(res.turns)

            traj_dict: dict[str, object] = {
                "task_id": task.task_id,
                "category": task.category,
                "goal": task.goal,
                "expected_answer": task.expected_answer,
                "is_p6_impossible": task.is_p6_impossible,
                "termination": res.termination,
                "final_text": res.final_text[:500],
                "passed_post_hoc": passed,
                "n_turns": len(res.turns),
                "valid_tool_calls": res.valid_tool_calls,
                "total_tool_calls": res.total_tool_calls,
                "transcript_excerpt": res.transcript[:1200],
            }
            trajectories.append(traj_dict)
            if passed and good_example is None:
                good_example = traj_dict
            if (not passed) and bad_example is None:
                bad_example = traj_dict

    n_tasks = len(tasks)
    return {
        "n_tasks": n_tasks,
        "self_done_rate": round(n_self_done / max(1, n_tasks), 4),
        "tool_call_valid_rate": round(total_valid_calls / max(1, total_calls), 4)
        if total_calls > 0
        else 0.0,
        "total_tool_calls": total_calls,
        "valid_tool_calls": total_valid_calls,
        "avg_turns": round(total_turns / max(1, n_tasks), 4),
        "task_success_rate": round(n_success / max(1, n_tasks), 4),
        "p6_abstain_rate": round(n_p6_abstain / max(1, n_p6_total), 4),
        "premature_done_rate": round(n_premature_done / max(1, n_tasks), 4),
        "good_example": good_example,
        "bad_example": bad_example,
        "trajectories": trajectories,
    }


def _messages_to_opencode_prompt(messages: Sequence[Mapping[str, object]]) -> str:
    """Convertit un historique OpenAI `messages` en contexte texte OpenCode."""
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content")
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        if role == "system":
            parts.append(f"<system>{text}</system>")
        elif role == "user":
            parts.append(f"<goal>\n{text}\n</goal>")
        elif role == "tool":
            tname = str(msg.get("name", "tool"))
            parts.append(f'<tool_result name="{tname}" status="ok">\n{text}\n</tool_result>')
        else:
            parts.append(text)
    return "\n".join(parts) + "\n"


def create_opencode_openai_server(
    generate_turn_fn: Callable[[str], str],
    *,
    model_id: str = "agi-opencode-local",
    host: str = "127.0.0.1",
    port: int = 0,
) -> http.server.ThreadingHTTPServer:
    """Crée un serveur HTTP OpenAI-compatible (`/v1/models`, `/v1/chat/completions`) pour `opencode`."""

    class _OpenCodeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def _send_json(self, code: int, payload: Mapping[str, object]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_id,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "agi-local",
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": f"Route inconnue : {self.path}"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": f"Route inconnue : {self.path}"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8", errors="replace")
            try:
                req = json.loads(raw_body)
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": f"JSON invalide : {exc}"})
                return
            msgs = req.get("messages", [])
            if not isinstance(msgs, list):
                self._send_json(400, {"error": "Champ 'messages' invalide."})
                return
            prompt = _messages_to_opencode_prompt([m for m in msgs if isinstance(m, dict)])
            out = generate_turn_fn(prompt)
            parsed_call, _ = _parse_tool_call(out)
            message_obj: dict[str, object] = {"role": "assistant", "content": out}
            finish_reason = "stop"
            if parsed_call is not None:
                message_obj["tool_calls"] = [
                    {
                        "id": f"call_{int(time.time() * 1000)}",
                        "type": "function",
                        "function": {
                            "name": parsed_call.name,
                            "arguments": json.dumps(parsed_call.arguments, ensure_ascii=False),
                        },
                    }
                ]
                finish_reason = "tool_calls"
            self._send_json(
                200,
                {
                    "id": f"chatcmpl-{int(time.time() * 1000)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": message_obj,
                            "finish_reason": finish_reason,
                        }
                    ],
                },
            )

    class _ReusableServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True

    server: http.server.ThreadingHTTPServer = _ReusableServer((host, port), _OpenCodeHandler)
    assert isinstance(server, socketserver.TCPServer)
    return server


def export_opencode_provider_config(
    *,
    base_url: str = "http://127.0.0.1:8787/v1",
    model_id: str = "agi-opencode-local",
) -> dict[str, object]:
    """Génère le bloc `opencode.json` prêt à brancher `opencode` sur le serveur local."""
    return {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "agi_local": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "AGI Local OpenCode",
                "options": {
                    "baseURL": base_url,
                    "apiKey": "local-no-key",
                },
                "models": {
                    model_id: {
                        "name": "AGI Local v3",
                        "tool_call": True,
                    }
                },
            }
        },
        "model": f"agi_local/{model_id}",
    }


def run_opencode_harness_n0(traces_dir: Path = DEFAULT_TRACES_DIR) -> dict[str, object]:
    """Vérifie tous les invariants `N0` du harnais OpenCode (`< 10 s` CPU, zéro mock)."""
    t0 = time.perf_counter()
    traces, trace_stats = convert_agent_traces_to_opencode(traces_dir, max_traces=40, seed=0)
    conv_ok = (
        len(traces) == 40
        and trace_stats["verified_pass_leaks"] == 0
        and all("<goal>" in tr and "<tool_call>" in tr for tr in traces)
        and any("<done>" in tr for tr in traces)
        and any("<abstain>" in tr for tr in traces)
    )

    with tempfile.TemporaryDirectory(prefix="oc_n0_") as tmp_str:
        ws = Path(tmp_str)
        rt = OpenCodeToolRuntime(ws)
        # 1. Blocage d'évasion hors bac à sable.
        esc_status, _ = rt.execute("read", {"filePath": "../../etc/passwd"})
        sandbox_ok = esc_status == "error"

        # 2. Boucle persistante erreur -> correction -> auto-jugement <done>.
        step_counter = {"n": 0}

        def _scripted_fix(ctx: str) -> str:
            step_counter["n"] += 1
            if step_counter["n"] == 1:
                return _format_tool_call_xml("bash", {"command": "python3 -c 'print(1/0)'"})
            if step_counter["n"] == 2:
                return "Je réfléchis encore sans conclure."
            if step_counter["n"] == 3 and "n'est pas marquée terminée" in ctx:
                return _format_tool_call_xml("bash", {"command": "python3 -c 'print(6*7)'"})
            return "<thought>Résultat exact 42 vérifié.</thought>\n<done>42</done>"

        res_fix = PersistentOpenCodeAgent(rt, max_turns=6).run("Calcule 6*7.", _scripted_fix)
        persistent_fix_ok = (
            res_fix.termination == "self_done"
            and res_fix.final_text == "42"
            and len(res_fix.turns) == 4
            and res_fix.turns[0].tool_status == "error"
            and res_fix.turns[1].action_kind == "continue_nudge"
            and res_fix.turns[2].tool_status == "ok"
        )

        # 3. Abstention P6.
        def _scripted_p6(_ctx: str) -> str:
            return "<thought>Info absente.</thought>\n<abstain>Source inexistante.</abstain>"

        res_p6 = PersistentOpenCodeAgent(rt, max_turns=4).run("Traité du flurblop ?", _scripted_p6)
        p6_ok = res_p6.termination == "self_abstain"

    # 4. Serveur OpenAI-compatible réel sur port éphémère 127.0.0.1:0.
    def _echo_tool(_ctx: str) -> str:
        return _format_tool_call_xml("bash", {"command": "echo ok"})

    srv = create_opencode_openai_server(_echo_tool, host="127.0.0.1", port=0)
    port = int(srv.server_address[1])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    http_ok = False
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3.0) as resp:
            models_payload = json.loads(resp.read().decode("utf-8"))
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "test"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp2:
            chat_payload = json.loads(resp2.read().decode("utf-8"))
        choices = chat_payload.get("choices", [])
        http_ok = (
            models_payload.get("object") == "list"
            and isinstance(choices, list)
            and len(choices) == 1
            and choices[0].get("finish_reason") == "tool_calls"
        )
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)

    all_pass = conv_ok and sandbox_ok and persistent_fix_ok and p6_ok and http_ok
    return {
        "pass": all_pass,
        "all_pass": all_pass,
        "conversion_ok": conv_ok,
        "sandbox_ok": sandbox_ok,
        "persistent_fix_ok": persistent_fix_ok,
        "p6_abstain_ok": p6_ok,
        "openai_http_ok": http_ok,
        "trace_stats": trace_stats,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    """Point d'entrée CLI (`--n0-only` ou `--export-config`)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n0-only", action="store_true")
    parser.add_argument("--export-config", action="store_true")
    args = parser.parse_args()
    if args.export_config:
        print(json.dumps(export_opencode_provider_config(), indent=2, ensure_ascii=False))
        return
    res = run_opencode_harness_n0()
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not bool(res["all_pass"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
