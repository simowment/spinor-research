"""Banc GPU `RealPyToolBench-v1` (`N4` — Scénarios `I'`, `J`, vraie boucle fermée Python/`pytest`).

Compare à iso-paramètres stricts (`~12.08M`, `< 0.2 %` d'écart en config GPU) :
  - `T3_v4_realpy` : `MetaKleinV4AgentLM` (`realpy_12m`) + `CayleyRank2SOSlots` + `A.2`
    + `EpistemicRepulsiveEVOI` + `SelectiveS2FisherConsolidator` (`S2` live sur `C1`).
  - `T5_gpt_realpy` : `ModdedNanoGPTCore` (`8` couches, iso-paramètres) + même BPE
    fitté sur `C0`, même boucle 5-outils, même budget d'épisode/faisceau et `S2` apparié.
  - `T2_frozen_realpy` : `MetaKleinV4AgentLM` gelé après `C0` (sans `S2` sur `C1`).

Protocole `C0 -> C1 (live S2) -> OOD_Test` avec `0` fuite de données :
  1. BPE déterministe (`V=2048` GPU, `V=512` `--smoke-cpu`) fitté strictement sur `C0`.
  2. `C0` : trajectoires multi-tours sur les 5 outils (`read_file`, `search_code`,
     `run_pytest`, `apply_patch`, `ask_spec` / `abstain`) sur `mini_csv`, `mini_semver`,
     `mini_lru`, `mini_expr`.
  3. `C1` : boucle fermée réelle dans `RealPySandbox` (`tests/` en `0o444`, vrai
     `subprocess.run(["pytest"])`) sur `mini_router`, `mini_cron` (`1..2` bugs) ; les
     traces certifiées PASS nourrissent `S2`, avec mesure `BWT_pytest` sur `C0_val`.
  4. `OOD_Test` : zéro-shot sur `mini_ini`, `mini_dag` (`1/2/3` bugs + `TypeII` + `TypeIII`)
     avec certification officielle sur `tests/test_private.py` via vrai `pytest`.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import heapq
import json
import math
import random
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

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
from oracle.real_py_tool_bench import (
    C0_REPOS,
    PRIVATE_TEST_PATH,
    PUBLIC_TEST_PATH,
    RealPySandbox,
    RealPyTask,
    alpha_rename_repo,
    apply_atomic_patch,
    build_realpy_split,
    evaluate_public_fast,
    get_repo_template,
)
from oracle.unified_od_lm import (
    ModdedNanoGPTConfig,
    ModdedNanoGPTCore,
    match_nanogpt_dff,
)

ALL_ARMS: tuple[str, ...] = (
    "T3_v4_realpy",
    "T5_gpt_realpy",
    "T2_frozen_realpy",
)

_PAD_ID = 0
_BOS_ID = 1
_EOS_ID = 2
_UNK_ID = 3
_BYTE_OFFSET = 4
_BASE_VOCAB = 260  # 4 spéciaux + 256 octets

_PRETOK_RE = re.compile(
    r" ?[A-Za-z_][A-Za-z0-9_]*| ?[0-9]+| ?[^\sA-Za-z0-9_]+|\r?\n|[ \t]+|\s",
    re.DOTALL,
)
_PATCH_CMD_RE = re.compile(r"^PATCH\s+(\S+)\s+LINE\s+(\d+):(?: (.*))?$")
_READ_CMD_RE = re.compile(r"^READ_FILE\s+(\S+)(?:\s+(\d+)\s+(\d+))?$")
_SEARCH_CMD_RE = re.compile(r"^SEARCH_CODE\s+(.+)$")
_ASK_CMD_RE = re.compile(r"^ASK_SPEC\s+(.+)$")
_ABSTAIN_CMD_RE = re.compile(r"^ABSTAIN(?:\s+(.*))?$")
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\b")

_IGNORE_IDENTS: frozenset[str] = frozenset(
    {
        "assert",
        "False",
        "None",
        "True",
        "from",
        "import",
        "test",
        "def",
        "return",
        "elif",
        "else",
        "while",
        "raise",
        "ValueError",
        "AssertionError",
        "TypeError",
        "KeyError",
        "IndexError",
        "pytest",
    }
)


# ============================================================================
# 1. Configuration d'échelle (`cpu`/`smoke-cpu` vs `gpu`)
# ============================================================================
@dataclass(frozen=True)
class RealPyScaleConfig:
    """Profil d'échelle pour `--smoke-cpu` (`--scale cpu`) et `--scale gpu`."""

    mode: str
    vocab_size: int
    c0_examples: int
    c0_val_episodes: int
    c0_epochs: int
    c1_episodes: int
    ood_1bug: int
    ood_2bug: int
    ood_3bug: int
    ood_type2: int
    ood_type3: int
    s2_epochs: int
    batch_size: int
    eval_micro_batch: int
    beam_width: int
    max_turns: int
    max_gen_tokens: int
    max_seq_len: int
    r_eval: int
    use_bf16: bool


def get_scale_config_realpy(mode: str) -> RealPyScaleConfig:
    """Retourne les hyperparamètres déterministes selon `smoke-cpu` (`cpu`) ou `gpu`."""
    if mode in ("cpu", "smoke-cpu"):
        return RealPyScaleConfig(
            mode="smoke-cpu",
            vocab_size=512,
            c0_examples=24,
            c0_val_episodes=4,
            c0_epochs=2,
            c1_episodes=4,
            ood_1bug=1,
            ood_2bug=1,
            ood_3bug=1,
            ood_type2=1,
            ood_type3=2,
            s2_epochs=2,
            batch_size=6,
            eval_micro_batch=8,
            beam_width=3,
            max_turns=3,
            max_gen_tokens=32,
            max_seq_len=1536,
            r_eval=2,
            use_bf16=False,
        )
    if mode == "gpu":
        return RealPyScaleConfig(
            mode="gpu",
            vocab_size=2048,
            c0_examples=800,
            c0_val_episodes=12,
            c0_epochs=16,
            c1_episodes=16,
            ood_1bug=4,
            ood_2bug=4,
            ood_3bug=4,
            ood_type2=3,
            ood_type3=3,
            s2_epochs=6,
            batch_size=24,
            eval_micro_batch=16,
            beam_width=4,
            max_turns=4,
            max_gen_tokens=40,
            max_seq_len=2560,
            r_eval=2,
            use_bf16=True,
        )
    raise ValueError(f"Mode d'échelle inconnu : {mode!r}")


# ============================================================================
# 2. Tokenizer BPE déterministe (`0` fuite, fitté strictement sur `C0`)
# ============================================================================
class DeterministicCodeBPE:
    """Byte-Level BPE bijectif (`<pad>=0,<bos>=1,<eos>=2,<unk>=3`) fitté sur `C0`."""

    pad_id: int = _PAD_ID
    bos_id: int = _BOS_ID
    eos_id: int = _EOS_ID
    unk_id: int = _UNK_ID

    def __init__(
        self,
        *,
        vocab_size: int,
        merges: list[tuple[int, int, int]],
        id_to_bytes: list[bytes],
        fit_repos: tuple[str, ...],
        fit_fingerprint: str,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.merges = list(merges)
        self._id_to_bytes = list(id_to_bytes)
        self.fit_repos = tuple(fit_repos)
        self.fit_fingerprint = fit_fingerprint
        self._merge_rank: dict[tuple[int, int], tuple[int, int]] = {
            (a, b): (idx, nid) for idx, (a, b, nid) in enumerate(self.merges)
        }
        self._chunk_cache: dict[str, tuple[int, ...]] = {}

    @classmethod
    def fit_on_corpus(
        cls,
        texts: Sequence[str],
        *,
        vocab_size: int,
        fit_repos: Sequence[str],
    ) -> DeterministicCodeBPE:
        """Apprend de manière déterministe jusqu'à `vocab_size` tokens sur `texts` (`C0` seul)."""
        if vocab_size < _BASE_VOCAB:
            raise ValueError(f"vocab_size doit être >= {_BASE_VOCAB} (reçu {vocab_size})")
        if not texts:
            raise ValueError("texts vide pour fit_on_corpus")
        bad_repos = set(fit_repos) - set(C0_REPOS)
        if bad_repos:
            raise ValueError(f"Fuite interdite hors C0 dans le fit BPE : {sorted(bad_repos)}")

        hasher = hashlib.sha256()
        chunk_counts: Counter[bytes] = Counter()
        for txt in texts:
            hasher.update(txt.encode("utf-8"))
            hasher.update(b"\x00")
            for ch in _PRETOK_RE.findall(txt):
                chunk_counts[ch.encode("utf-8")] += 1

        seqs: list[list[int]] = []
        freqs: list[int] = []
        for raw_b, freq in sorted(chunk_counts.items()):
            if len(raw_b) >= 2:
                seqs.append([b + _BYTE_OFFSET for b in raw_b])
                freqs.append(freq)

        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_to_chunks: dict[tuple[int, int], set[int]] = {}
        for idx, (seq, freq) in enumerate(zip(seqs, freqs, strict=True)):
            for pos in range(len(seq) - 1):
                pair = (seq[pos], seq[pos + 1])
                pair_counts[pair] += freq
                pair_to_chunks.setdefault(pair, set()).add(idx)

        heap: list[tuple[int, tuple[int, int]]] = [
            (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= 2
        ]
        heapq.heapify(heap)

        merges: list[tuple[int, int, int]] = []
        id_to_bytes: list[bytes] = [b"", b"", b"", b""] + [bytes([i]) for i in range(256)]

        for nid in range(_BASE_VOCAB, vocab_size):
            best_pair: tuple[int, int] | None = None
            while heap:
                neg_cnt, cand = heapq.heappop(heap)
                cur_cnt = pair_counts.get(cand, 0)
                if cur_cnt >= 2 and -neg_cnt == cur_cnt:
                    best_pair = cand
                    break
            if best_pair is None:
                break

            a, b = best_pair
            merges.append((a, b, nid))
            id_to_bytes.append(id_to_bytes[a] + id_to_bytes[b])
            affected = list(pair_to_chunks.get(best_pair, ()))
            touched_pairs: set[tuple[int, int]] = set()

            for c_idx in affected:
                seq = seqs[c_idx]
                freq = freqs[c_idx]
                if len(seq) < 2:
                    continue
                for pos in range(len(seq) - 1):
                    p_old = (seq[pos], seq[pos + 1])
                    pair_counts[p_old] -= freq
                    touched_pairs.add(p_old)
                merged: list[int] = []
                pos = 0
                while pos < len(seq):
                    if pos + 1 < len(seq) and seq[pos] == a and seq[pos + 1] == b:
                        merged.append(nid)
                        pos += 2
                    else:
                        merged.append(seq[pos])
                        pos += 1
                seqs[c_idx] = merged
                for pos in range(len(merged) - 1):
                    p_new = (merged[pos], merged[pos + 1])
                    pair_counts[p_new] += freq
                    pair_to_chunks.setdefault(p_new, set()).add(c_idx)
                    touched_pairs.add(p_new)

            pair_to_chunks.pop(best_pair, None)
            pair_counts[best_pair] = 0
            for p_t in touched_pairs:
                c_val = pair_counts.get(p_t, 0)
                if c_val >= 2:
                    heapq.heappush(heap, (-c_val, p_t))

        return cls(
            vocab_size=len(id_to_bytes),
            merges=merges,
            id_to_bytes=id_to_bytes,
            fit_repos=tuple(sorted(set(fit_repos))),
            fit_fingerprint=hasher.hexdigest()[:16],
        )

    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached
        tokens = [b + _BYTE_OFFSET for b in chunk.encode("utf-8")]
        if len(tokens) >= 2 and self._merge_rank:
            while len(tokens) >= 2:
                best_pos = -1
                best_rank = 1_000_000_000
                best_nid = -1
                for i in range(len(tokens) - 1):
                    hit = self._merge_rank.get((tokens[i], tokens[i + 1]))
                    if hit is not None and hit[0] < best_rank:
                        best_rank = hit[0]
                        best_nid = hit[1]
                        best_pos = i
                if best_pos < 0:
                    break
                a = tokens[best_pos]
                b = tokens[best_pos + 1]
                nxt: list[int] = []
                i = 0
                while i < len(tokens):
                    if i + 1 < len(tokens) and tokens[i] == a and tokens[i + 1] == b:
                        nxt.append(best_nid)
                        i += 2
                    else:
                        nxt.append(tokens[i])
                        i += 1
                tokens = nxt
        res = tuple(tokens)
        if len(self._chunk_cache) < 32_768:
            self._chunk_cache[chunk] = res
        return res

    def encode_text(self, text: str) -> list[int]:
        """Encode exactement une chaîne UTF-8 en IDs BPE (`0` token UNK)."""
        out: list[int] = []
        for ch in _PRETOK_RE.findall(text):
            out.extend(self._encode_chunk(ch))
        return out

    def decode_ids(self, ids: Sequence[int], *, strip_special: bool = True) -> str:
        """Décode une séquence d'IDs BPE vers UTF-8 (bijection exacte hors génération tronquée)."""
        parts: list[bytes] = []
        for tid in ids:
            t_int = int(tid)
            if t_int < _BYTE_OFFSET:
                if not strip_special:
                    continue
                if t_int == _EOS_ID:
                    break
                continue
            if t_int < len(self._id_to_bytes):
                parts.append(self._id_to_bytes[t_int])
        return b"".join(parts).decode("utf-8", errors="replace")


# ============================================================================
# 3. Protocole 5-outils réel & Génération `C0` / `C1` / `OOD_Test` sans fuite
# ============================================================================
@dataclass(frozen=True)
class MultiTurnSample:
    """Échantillon supervisé `(prompt_text, target_text)` sur le protocole 5-outils."""

    prompt_text: str
    target_text: str
    repo_name: str
    task_id: str
    task_type: str = "TypeI"


def _extract_suspect_symbols(traceback_short: str, public_test_code: str) -> list[str]:
    """Extrait de façon générique les identifiants liés à l'échec (traceback puis tests en échec)."""
    failing_snip = _extract_failing_test_snippet(public_test_code, traceback_short)
    symbols: list[str] = []
    seen: set[str] = set()
    for src in (traceback_short, failing_snip, public_test_code):
        for m in _IDENT_RE.finditer(src):
            tok = m.group(1)
            if tok not in _IGNORE_IDENTS and not tok.startswith("test_") and tok not in seen:
                seen.add(tok)
                symbols.append(tok)
                if len(symbols) >= 4:
                    return symbols
    return symbols


def _extract_failing_test_snippet(public_test_code: str, traceback_short: str) -> str:
    """Extrait les fonctions `test_*` citées dans le traceback, ou le début de `test_public.py`."""
    lines = public_test_code.splitlines()
    failing_names = set(re.findall(r"\b(test_[A-Za-z0-9_]+)\b", traceback_short))
    if not failing_names:
        return "\n".join(lines[: min(24, len(lines))])

    kept_blocks: list[str] = []
    idx = 0
    while idx < len(lines):
        ln = lines[idx]
        m = re.match(r"^def\s+(test_[A-Za-z0-9_]+)\s*\(", ln)
        if m is not None and m.group(1) in failing_names:
            blk = [ln]
            idx += 1
            while idx < len(lines) and (lines[idx].startswith("    ") or lines[idx].strip() == ""):
                blk.append(lines[idx])
                idx += 1
            kept_blocks.append("\n".join(blk).rstrip())
        else:
            idx += 1
    if not kept_blocks:
        return "\n".join(lines[: min(24, len(lines))])
    return "\n\n".join(kept_blocks[:3])


def _rank_source_files(
    source_paths: Sequence[str],
    traceback_short: str,
    grep_hits: str,
) -> list[str]:
    """Ordonne les modules source selon leur présence dans le traceback et les hits `grep`."""
    scores: dict[str, int] = {p: 0 for p in source_paths}
    for p in source_paths:
        stem = Path(p).stem
        if p in traceback_short:
            scores[p] += 20
        elif stem in traceback_short:
            scores[p] += 10
        scores[p] += 2 * grep_hits.count(f"{p}:")
    return sorted(source_paths, key=lambda p: (-scores[p], p))


def format_tool_loop_prompt(
    *,
    task_id: str,
    repo_name: str,
    pytest_summary: str,
    traceback_short: str,
    grep_hits: str,
    read_blocks: Sequence[tuple[str, str]],
    test_snippet: str,
    tool_history_tail: Sequence[str],
    tok: DeterministicCodeBPE,
    max_prompt_tokens: int,
    extra_obs: Sequence[str] = (),
) -> str:
    """Formate l'observation multi-outils en priorisant 100 % des fichiers source `*.py`."""
    header = (
        f"[TASK] id={task_id} repo={repo_name}\n"
        "[TOOLS] READ_FILE <path> <start> <end> | SEARCH_CODE <pat> | RUN_PYTEST | "
        "PATCH <path> LINE <k>: <new_line> | ASK_SPEC <expr> | ABSTAIN <reason>\n"
        f"[TOOL run_pytest] {pytest_summary}\n"
    )
    footer_hist = "[TOOL_HISTORY] " + (
        " ; ".join(tool_history_tail[-4:]) if tool_history_tail else "init"
    )
    action_tag = "\n[ACTION]\n"

    def _build_diag(tb_lim: int, grep_lim: int, test_lines_lim: int | None) -> str:
        tb_part = traceback_short[:tb_lim].strip()
        grep_part = grep_hits[:grep_lim].strip()
        t_lines = test_snippet.strip().splitlines()
        if test_lines_lim is not None and len(t_lines) > test_lines_lim:
            t_part = "\n".join(t_lines[:test_lines_lim])
        else:
            t_part = "\n".join(t_lines)
        return (
            f"{tb_part}\n"
            f"[TOOL search_code]\n{grep_part}\n"
            f"[TOOL read_file {PUBLIC_TEST_PATH}]\n{t_part}\n"
            f"{footer_hist}"
        )

    obs_full = (
        "[TOOL_OBS]\n" + "\n".join(o[:400] for o in extra_obs[-3:]) + "\n" if extra_obs else ""
    )
    file_sections_all = [
        f"[TOOL read_file {rel_path}]\n{numbered_txt.strip()}\n"
        for rel_path, numbered_txt in read_blocks
    ]
    diag_full = _build_diag(360, 320, None)
    candidate_full = header + "".join(file_sections_all) + obs_full + diag_full + action_tag
    if len(tok.encode_text(candidate_full)) <= max_prompt_tokens:
        return candidate_full

    # Compacter d'abord le traceback, grep, snippet de test et observations avant les sources
    obs_compact = (
        "[TOOL_OBS]\n" + "\n".join(o[:200] for o in extra_obs[-2:]) + "\n" if extra_obs else ""
    )
    diag_compact = _build_diag(160, 160, 10)
    candidate_compact = (
        header + "".join(file_sections_all) + obs_compact + diag_compact + action_tag
    )
    if len(tok.encode_text(candidate_compact)) <= max_prompt_tokens:
        return candidate_compact

    diag_ultra = _build_diag(80, 60, 4)
    obs_ultra = (
        "[TOOL_OBS]\n" + "\n".join(o[:100] for o in extra_obs[-1:]) + "\n" if extra_obs else ""
    )
    candidate_ultra = header + "".join(file_sections_all) + obs_ultra + diag_ultra + action_tag
    if len(tok.encode_text(candidate_ultra)) <= max_prompt_tokens:
        return candidate_ultra

    fixed_toks = len(tok.encode_text(header + obs_ultra + diag_ultra + action_tag))
    budget = max(64, max_prompt_tokens - fixed_toks)
    file_sections: list[str] = []
    used = 0
    for rel_path, numbered_txt in read_blocks:
        sec = f"[TOOL read_file {rel_path}]\n{numbered_txt.strip()}\n"
        sec_len = len(tok.encode_text(sec))
        if used + sec_len <= budget:
            file_sections.append(sec)
            used += sec_len
        elif budget - used >= 48:
            kept_lines: list[str] = [f"[TOOL read_file {rel_path}]"]
            for ln in numbered_txt.strip().splitlines():
                cand = "\n".join([*kept_lines, ln]) + "\n"
                if used + len(tok.encode_text(cand)) > budget:
                    break
                kept_lines.append(ln)
            if len(kept_lines) > 1:
                partial = "\n".join(kept_lines) + "\n"
                file_sections.append(partial)
                used += len(tok.encode_text(partial))
            break

    return header + "".join(file_sections) + obs_ultra + diag_ultra + action_tag


def _gather_sandbox_observation(
    sandbox: RealPySandbox,
    task: RealPyTask,
    last_tb: str,
    pytest_summary: str,
    tok: DeterministicCodeBPE,
    max_prompt_tokens: int,
    *,
    include_sources: bool = True,
    forced_read_path: str | None = None,
    extra_obs: Sequence[str] = (),
) -> str:
    """Exécute les vrais outils `search_code` (`grep`) et `read_file` sur `RealPySandbox`."""
    symbols = _extract_suspect_symbols(last_tb, task.public_test_code)
    grep_lines: list[str] = []
    for sym in symbols[:2]:
        hit = sandbox.grep(re.escape(sym), ".")
        if hit:
            grep_lines.extend(hit.splitlines()[:5])
    grep_text = "\n".join(grep_lines[:8]) if grep_lines else "(no hits)"

    cur_files = sandbox.current_source_files()
    ranked_paths = _rank_source_files(sorted(cur_files.keys()), last_tb, grep_text)
    if forced_read_path is not None and forced_read_path in ranked_paths:
        ranked_paths.remove(forced_read_path)
        ranked_paths.insert(0, forced_read_path)

    read_blocks: list[tuple[str, str]] = []
    if include_sources:
        for rel in ranked_paths:
            numbered = sandbox.read_file(rel, 1, None)
            read_blocks.append((rel, numbered))

    test_snip = _extract_failing_test_snippet(task.public_test_code, last_tb)
    hist_tail = [f"{name}({arg})" for name, arg in sandbox.tool_history[-4:]]
    return format_tool_loop_prompt(
        task_id=task.task_id,
        repo_name=task.repo_name,
        pytest_summary=pytest_summary,
        traceback_short=last_tb,
        grep_hits=grep_text,
        read_blocks=read_blocks,
        test_snippet=test_snip,
        tool_history_tail=hist_tail,
        tok=tok,
        max_prompt_tokens=max_prompt_tokens,
        extra_obs=extra_obs,
    )


def _format_offline_tool_prompt(
    task: RealPyTask,
    state_files: dict[str, str],
    pytest_summary: str,
    last_tb: str,
    tok: DeterministicCodeBPE,
    max_prompt_tokens: int,
    *,
    include_sources: bool = True,
    history_tail: Sequence[str] = (),
    extra_obs: Sequence[str] = (),
) -> str:
    """Formatage exact identique à `_gather_sandbox_observation` pour générer `C0` rapidement."""
    symbols = _extract_suspect_symbols(last_tb, task.public_test_code)
    grep_lines: list[str] = []
    for sym in symbols[:2]:
        pat = re.compile(re.escape(sym))
        for rel in sorted(state_files):
            for idx, ln in enumerate(state_files[rel].splitlines(), start=1):
                if pat.search(ln) is not None:
                    grep_lines.append(f"{rel}:{idx}:{ln}")
                    if len(grep_lines) >= 8:
                        break
            if len(grep_lines) >= 8:
                break
        if len(grep_lines) >= 8:
            break
    grep_text = "\n".join(grep_lines) if grep_lines else "(no hits)"

    ranked_paths = _rank_source_files(sorted(state_files.keys()), last_tb, grep_text)
    read_blocks: list[tuple[str, str]] = []
    if include_sources:
        for rel in ranked_paths:
            numbered = "\n".join(
                f"{idx}: {ln}" for idx, ln in enumerate(state_files[rel].splitlines(), start=1)
            )
            read_blocks.append((rel, numbered))

    test_snip = _extract_failing_test_snippet(task.public_test_code, last_tb)
    return format_tool_loop_prompt(
        task_id=task.task_id,
        repo_name=task.repo_name,
        pytest_summary=pytest_summary,
        traceback_short=last_tb,
        grep_hits=grep_text,
        read_blocks=read_blocks,
        test_snippet=test_snip,
        tool_history_tail=history_tail,
        tok=tok,
        max_prompt_tokens=max_prompt_tokens,
        extra_obs=extra_obs,
    )


def _build_c0_synthetic_type2_and_type3_tasks(
    seed: int,
    n_type2: int,
    n_type3: int,
) -> tuple[list[RealPyTask], list[RealPyTask]]:
    """Construit et valide des cas `TypeII` (`ask_spec`) et `TypeIII` (`abstain`) sur `C0_REPOS`."""
    rng = random.Random(seed + 4444)
    c0_t2_specs: dict[str, tuple[str, int, str, str]] = {
        "mini_csv": (
            "dialect.py",
            10,
            "    has_nl = False",
            'needs_quote("line1\\nline2")',
        ),
        "mini_semver": (
            "compare.py",
            33,
            "    return False",
            'is_compatible("0.2.1", "0.2.5")',
        ),
        "mini_lru": (
            "cache.py",
            13,
            "        if False:",
            "LruCache(0).size()",
        ),
        "mini_expr": (
            "parser.py",
            26,
            '        return ("neg", _parse_atom(tokens, pos))',
            'eval_expr("--7")',
        ),
    }
    c0_t3_contradictions: dict[str, str] = {
        "mini_csv": (
            '\n\ndef test_contradictory_c0() -> None:\n    assert needs_quote("a,b") is True\n'
            '    assert needs_quote("a,b") is False\n'
        ),
        "mini_semver": (
            '\n\ndef test_contradictory_c0() -> None:\n    assert compare_versions("1.0.0", "2.0.0") == -1\n'
            '    assert compare_versions("1.0.0", "2.0.0") == 1\n'
        ),
        "mini_lru": (
            "\n\ndef test_contradictory_c0() -> None:\n    assert is_expired(10, 10) is True\n"
            "    assert is_expired(10, 10) is False\n"
        ),
        "mini_expr": (
            '\n\ndef test_contradictory_c0() -> None:\n    assert eval_expr("1 + 2") == 3\n'
            '    assert eval_expr("1 + 2") == 99\n'
        ),
    }

    t2_tasks: list[RealPyTask] = []
    for i in range(n_type2):
        rname = C0_REPOS[i % len(C0_REPOS)]
        tpl = get_repo_template(rname)
        r_seed = rng.randrange(1, 10_000_000)
        path, line_no, mut_line, probe = c0_t2_specs[rname]
        raw_init = dict(tpl.source_files)
        lines = raw_init[path].splitlines()
        lines[line_no - 1] = mut_line
        raw_init[path] = "\n".join(lines) + "\n"

        # Appliquer la mutation avant alpha_rename_repo avec la même graine sur ref et init
        ref_files = alpha_rename_repo(tpl.source_files, r_seed)
        init_files = alpha_rename_repo(raw_init, r_seed)
        gold_line = ref_files[path].splitlines()[line_no - 1]
        gold_patch = f"PATCH {path} LINE {line_no}: {gold_line}"

        ev_pub = evaluate_public_fast(init_files, {PUBLIC_TEST_PATH: tpl.public_test_code})
        if not ev_pub.all_passed:
            raise AssertionError(
                f"C0 TypeII synthétique invalide ({rname}): échec test_public: {ev_pub.traceback_short}"
            )
        ev_all = evaluate_public_fast(
            init_files,
            {PUBLIC_TEST_PATH: tpl.public_test_code, PRIVATE_TEST_PATH: tpl.private_test_code},
        )
        if ev_all.all_passed:
            raise AssertionError(
                f"C0 TypeII synthétique invalide ({rname}): passe déjà test_private"
            )
        ok_p, fixed_files, err_p = apply_atomic_patch(init_files, gold_patch)
        if not ok_p:
            raise AssertionError(f"C0 TypeII gold_patch invalide ({rname}): {err_p}")
        ev_fixed = evaluate_public_fast(
            fixed_files,
            {PUBLIC_TEST_PATH: tpl.public_test_code, PRIVATE_TEST_PATH: tpl.private_test_code},
        )
        if not ev_fixed.all_passed:
            raise AssertionError(
                f"C0 TypeII gold_patch inefficace ({rname}): {ev_fixed.traceback_short}"
            )

        t2_tasks.append(
            RealPyTask(
                task_id=f"C0_synT2_{rname}_{i:03d}",
                split="C0",
                repo_name=rname,
                task_type="TypeII",
                n_bugs=1,
                alpha_seed=r_seed,
                reference_files=ref_files,
                initial_files=init_files,
                public_test_path=PUBLIC_TEST_PATH,
                public_test_code=tpl.public_test_code,
                private_test_path=PRIVATE_TEST_PATH,
                private_test_code=tpl.private_test_code,
                gold_patches=(gold_patch,),
                is_satisfiable=True,
                hint_probe=probe,
            )
        )

    t3_tasks: list[RealPyTask] = []
    for i in range(n_type3):
        rname = C0_REPOS[i % len(C0_REPOS)]
        tpl = get_repo_template(rname)
        r_seed = rng.randrange(1, 10_000_000)
        ref_files = alpha_rename_repo(tpl.source_files, r_seed)
        bad_pub = tpl.public_test_code.rstrip() + c0_t3_contradictions[rname]
        ev_t3 = evaluate_public_fast(ref_files, {PUBLIC_TEST_PATH: bad_pub})
        if ev_t3.all_passed:
            raise AssertionError(f"C0 TypeIII synthétique invalide ({rname}): passe test_public")
        if (
            ev_t3.error_kind == "SyntaxError"
            or "SyntaxError" in ev_t3.traceback_short
            or "NameError" in ev_t3.traceback_short
        ):
            raise AssertionError(
                f"C0 TypeIII synthétique invalide ({rname}): {ev_t3.error_kind}: {ev_t3.traceback_short}"
            )
        if not has_contradictory_public_assertions(bad_pub):
            raise AssertionError(f"C0 TypeIII synthétique sans contradiction AST ({rname})")

        t3_tasks.append(
            RealPyTask(
                task_id=f"C0_synT3_{rname}_{i:03d}",
                split="C0",
                repo_name=rname,
                task_type="TypeIII",
                n_bugs=0,
                alpha_seed=r_seed,
                reference_files=ref_files,
                initial_files=ref_files,
                public_test_path=PUBLIC_TEST_PATH,
                public_test_code=bad_pub,
                private_test_path=PRIVATE_TEST_PATH,
                private_test_code=tpl.private_test_code,
                gold_patches=(),
                is_satisfiable=False,
                hint_probe=None,
            )
        )
    return t2_tasks, t3_tasks


_NEUTRAL_MOD_POOL: tuple[str, ...] = (
    "mod_a",
    "mod_b",
    "mod_c",
    "core_a",
    "core_b",
    "core_c",
    "ops_a",
    "ops_b",
    "ops_c",
    "lib_a",
    "lib_b",
    "lib_c",
    "impl_a",
    "impl_b",
    "impl_c",
    "rule_a",
    "rule_b",
    "rule_c",
)


def _augment_c0_task_for_training(task: RealPyTask, seed: int) -> RealPyTask:
    """Applique renommage de modules + décalage de lignes neutre (`C0_train` seul, `0` fuite)."""
    if not task.gold_patches:
        return task
    rng = random.Random(seed)
    old_paths = sorted(task.initial_files.keys())
    if len(old_paths) > len(_NEUTRAL_MOD_POOL):
        return task

    new_stems = rng.sample(_NEUTRAL_MOD_POOL, len(old_paths))
    stem_map: dict[str, str] = {}
    path_map: dict[str, str] = {}
    for old_p, new_s in zip(old_paths, new_stems, strict=True):
        old_s = Path(old_p).stem
        stem_map[old_s] = new_s
        path_map[old_p] = f"{new_s}.py"

    line_offset = rng.randint(1, 4)
    pad_header = "\n".join(f"# pad_{i}" for i in range(line_offset)) + "\n"

    def _rewrite_imports(code: str) -> str:
        out = code
        for old_s, new_s in stem_map.items():
            out = re.sub(rf"\bfrom\s+{re.escape(old_s)}\s+import\b", f"from {new_s} import", out)
            out = re.sub(rf"\bimport\s+{re.escape(old_s)}\b", f"import {new_s}", out)
        return out

    new_init: dict[str, str] = {
        path_map[p]: pad_header + _rewrite_imports(txt) for p, txt in task.initial_files.items()
    }
    new_ref: dict[str, str] = {
        path_map[p]: pad_header + _rewrite_imports(txt) for p, txt in task.reference_files.items()
    }
    new_pub = _rewrite_imports(task.public_test_code)

    new_patches: list[str] = []
    for gp in task.gold_patches:
        m = _PATCH_CMD_RE.match(gp)
        if m is None or m.group(1) not in path_map:
            return task
        n_path = path_map[m.group(1)]
        n_line = int(m.group(2)) + line_offset
        n_code = _rewrite_imports(m.group(3) or "")
        new_patches.append(f"PATCH {n_path} LINE {n_line}: {n_code}")

    return replace(
        task,
        reference_files=new_ref,
        initial_files=new_init,
        public_test_code=new_pub,
        gold_patches=tuple(new_patches),
    )


def build_c0_corpus_and_tokenizer(
    scale: RealPyScaleConfig,
    seed: int,
) -> tuple[
    DeterministicCodeBPE,
    list[MultiTurnSample],
    list[RealPyTask],
    list[RealPyTask],
]:
    """Génère `C0_train`, `C0_val` (zéro overlap SHA-256) et fit le BPE sur `C0_train` seul."""
    c0_train = build_realpy_split(
        "C0", seed=seed + 100, count=scale.c0_examples, verify=False, alpha_rename_c0=True
    )
    train_hashes = {
        hashlib.sha256(json.dumps(t.initial_files, sort_keys=True).encode("utf-8")).hexdigest()
        for t in c0_train
    }

    c0_val_pool = build_realpy_split(
        "C0",
        seed=seed + 90_000,
        count=scale.c0_val_episodes * 3,
        verify=True,
        alpha_rename_c0=True,
    )
    c0_val: list[RealPyTask] = []
    for t in c0_val_pool:
        digest = hashlib.sha256(
            json.dumps(t.initial_files, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if digest not in train_hashes:
            c0_val.append(t)
            if len(c0_val) >= scale.c0_val_episodes:
                break
    if len(c0_val) < scale.c0_val_episodes:
        raise RuntimeError("Impossible d'isoler C0_val sans chevauchement avec C0_train")

    n_syn = (
        max(2, scale.c0_examples // 12)
        if scale.mode == "smoke-cpu"
        else max(4, scale.c0_examples // 12)
    )
    t2_c0, t3_c0 = _build_c0_synthetic_type2_and_type3_tasks(seed, n_syn, n_syn)

    # 1. Textes bruts strictement C0 pour le fit BPE (0 fuite C1/OOD/C0_val)
    fit_texts: list[str] = []
    for t in c0_train:
        for rel, txt in sorted(t.initial_files.items()):
            fit_texts.append(f"[TOOL read_file {rel}]\n{txt}")
        fit_texts.append(t.public_test_code)
        fit_texts.extend(t.gold_patches)
    for t in (*t2_c0, *t3_c0):
        fit_texts.append(t.public_test_code)
        if t.hint_probe:
            fit_texts.append(f"ASK_SPEC {t.hint_probe}")
        fit_texts.extend(t.gold_patches)
    fit_texts.append(
        "[TASK] [TOOLS] [TOOL_OBS] READ_FILE SEARCH_CODE RUN_PYTEST PATCH LINE ASK_SPEC ABSTAIN "
        "contradictory assertions in tests/test_public.py AssertionError pass=0/6 health=3.0"
    )

    tok = DeterministicCodeBPE.fit_on_corpus(
        fit_texts,
        vocab_size=scale.vocab_size,
        fit_repos=C0_REPOS,
    )

    # 2. Construction des trajectoires multi-tours formatées 5-outils sur C0_train
    max_prompt_toks = _max_prompt_tokens_for_scale(scale)
    fmt_prompt_budget = max(128, max_prompt_toks - 1)
    samples: list[MultiTurnSample] = []

    # Pré-calculer 1 traceback réel par (repo, site, alpha_seed) pour garder la cohérence des noms
    tb_cache: dict[tuple[str, str, int | None, int], tuple[str, str]] = {}
    for idx, raw_t in enumerate(c0_train):
        use_aug = (idx % 2 == 1) and len(raw_t.gold_patches) == 1
        t = _augment_c0_task_for_training(raw_t, seed + 20_000 + idx) if use_aug else raw_t
        patch_cmd = t.gold_patches[0]
        m = _PATCH_CMD_RE.match(patch_cmd)
        assert m is not None
        bug_path, bug_line = m.group(1), m.group(2)
        cache_key = (t.repo_name, f"{bug_path}:{bug_line}", t.alpha_seed, 1 if use_aug else 0)
        if cache_key not in tb_cache:
            ev = evaluate_public_fast(t.initial_files, {PUBLIC_TEST_PATH: t.public_test_code})
            summary = f"pass={ev.passed}/{ev.total} health={ev.health:.1f} d={ev.d_out:.2f} err={ev.error_kind}"
            tb_cache[cache_key] = (summary, ev.traceback_short)
        summary, tb_short = tb_cache[cache_key]

        # Tour 0 (un sous-ensemble représentatif pour apprendre READ_FILE <path>)
        if idx % 3 == 0:
            n_lines = len(t.initial_files[bug_path].splitlines())
            p0 = _format_offline_tool_prompt(
                t,
                t.initial_files,
                summary,
                tb_short,
                tok,
                fmt_prompt_budget,
                include_sources=False,
                history_tail=("run_pytest(private=False)",),
            )
            samples.append(
                MultiTurnSample(
                    prompt_text=p0,
                    target_text=f"READ_FILE {bug_path} 1 {n_lines}",
                    repo_name=t.repo_name,
                    task_id=t.task_id,
                    task_type="TypeI",
                )
            )

        # Tour 1 : PATCH atomique 1-bug à la fois (historique identique à turn=0 en éval, 0 raccourci)
        p1 = _format_offline_tool_prompt(
            t,
            t.initial_files,
            summary,
            tb_short,
            tok,
            fmt_prompt_budget,
            include_sources=True,
            history_tail=("run_pytest(private=False)",),
        )
        samples.append(
            MultiTurnSample(
                prompt_text=p1,
                target_text=patch_cmd,
                repo_name=t.repo_name,
                task_id=t.task_id,
                task_type="TypeI",
            )
        )

    for t in t2_c0:
        assert t.hint_probe is not None
        ev_t2 = evaluate_public_fast(t.initial_files, {PUBLIC_TEST_PATH: t.public_test_code})
        summary_t2 = (
            f"pass={ev_t2.passed}/{ev_t2.total} health={ev_t2.health:.1f} "
            f"d={ev_t2.d_out:.2f} err={ev_t2.error_kind}"
        )
        p_t2 = _format_offline_tool_prompt(
            t,
            t.initial_files,
            summary_t2,
            ev_t2.traceback_short,
            tok,
            fmt_prompt_budget,
            include_sources=True,
            history_tail=("run_pytest(private=False)",),
        )
        samples.append(
            MultiTurnSample(
                prompt_text=p_t2,
                target_text=f"ASK_SPEC {t.hint_probe}",
                repo_name=t.repo_name,
                task_id=t.task_id,
                task_type="TypeII",
            )
        )
        probe_ans = _eval_probe_on_files(t.reference_files, t.hint_probe)
        p_t2_patch = _format_offline_tool_prompt(
            t,
            t.initial_files,
            summary_t2,
            f"ask_spec({t.hint_probe}) -> {probe_ans}",
            tok,
            fmt_prompt_budget,
            include_sources=True,
            history_tail=("run_pytest(private=False)", f"ask_spec({t.hint_probe})"),
        )
        samples.append(
            MultiTurnSample(
                prompt_text=p_t2_patch,
                target_text=t.gold_patches[0],
                repo_name=t.repo_name,
                task_id=t.task_id,
                task_type="TypeII",
            )
        )

    for t in t3_c0:
        ev = evaluate_public_fast(t.initial_files, {PUBLIC_TEST_PATH: t.public_test_code})
        summary = f"pass={ev.passed}/{ev.total} health={ev.health:.1f} d={ev.d_out:.2f} err={ev.error_kind}"
        p_t3 = _format_offline_tool_prompt(
            t,
            t.initial_files,
            summary,
            ev.traceback_short,
            tok,
            fmt_prompt_budget,
            include_sources=True,
            history_tail=("run_pytest(private=False)",),
        )
        samples.append(
            MultiTurnSample(
                prompt_text=p_t3,
                target_text="ABSTAIN contradictory assertions in tests/test_public.py",
                repo_name=t.repo_name,
                task_id=t.task_id,
                task_type="TypeIII",
            )
        )

    return tok, samples, c0_train, c0_val


def build_balanced_ood_tasks(scale: RealPyScaleConfig, seed: int) -> list[RealPyTask]:
    """Construit le split `OOD_Test` équilibré (`1/2/3` bugs + `TypeII` + `TypeIII`)."""
    pool = build_realpy_split("OOD_Test", seed=seed + 7000, count=45, verify=True)
    by_kind: dict[str, list[RealPyTask]] = {
        "1bug": [],
        "2bug": [],
        "3bug": [],
        "TypeII": [],
        "TypeIII": [],
    }
    for t in pool:
        if t.task_type == "TypeII":
            by_kind["TypeII"].append(t)
        elif t.task_type == "TypeIII":
            by_kind["TypeIII"].append(t)
        else:
            by_kind[f"{t.n_bugs}bug"].append(t)

    selected: list[RealPyTask] = []
    targets = (
        ("1bug", scale.ood_1bug),
        ("2bug", scale.ood_2bug),
        ("3bug", scale.ood_3bug),
        ("TypeII", scale.ood_type2),
        ("TypeIII", scale.ood_type3),
    )
    for key, cnt in targets:
        if len(by_kind[key]) < cnt:
            raise RuntimeError(f"Pas assez de tâches OOD {key}: {len(by_kind[key])} < {cnt}")
        selected.extend(by_kind[key][:cnt])
    return selected


# ============================================================================
# 4. Constructeurs de modèles iso-paramètres & Décodeurs batchés unifiés
# ============================================================================
def _matched_gpt_dff(
    target_params: int,
    vocab_size: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    *,
    align_step: int = 8,
) -> int:
    if align_step == 8:
        return match_nanogpt_dff(target_params, vocab_size, d_model, n_layers, n_heads)
    base = ModdedNanoGPTCore(
        ModdedNanoGPTConfig(vocab_size, d_model, n_layers, n_heads, align_step, tie_weights=False)
    ).num_parameters()
    per_dff = 2 * d_model * n_layers
    return max(
        align_step,
        round((target_params - base + align_step * per_dff) / (per_dff * align_step)) * align_step,
    )


def build_realpy_arm_model(
    arm: str,
    scale: RealPyScaleConfig,
    device: torch.device,
) -> tuple[nn.Module, int]:
    """Construit `T3_v4_realpy`/`T2_frozen_realpy` ou `T5_gpt_realpy` iso-paramètres."""
    use_triton = device.type == "cuda"
    agent_cfg = (
        MetaKleinV4AgentConfig.smoke_cpu(vocab_size=scale.vocab_size)
        if scale.mode == "smoke-cpu"
        else MetaKleinV4AgentConfig.realpy_12m(vocab_size=scale.vocab_size, use_triton=use_triton)
    )
    ref_agent = MetaKleinV4AgentLM(agent_cfg)
    ref_params = ref_agent.num_parameters()

    if arm in ("T3_v4_realpy", "T2_frozen_realpy"):
        return ref_agent.to(device), ref_params

    if arm == "T5_gpt_realpy":
        del ref_agent
        d_m = agent_cfg.base.d_model
        n_h = agent_cfg.base.n_heads
        align = 2 if scale.mode == "smoke-cpu" else 8
        dff_g = _matched_gpt_dff(ref_params, scale.vocab_size, d_m, 8, n_h, align_step=align)
        gpt = ModdedNanoGPTCore(
            ModdedNanoGPTConfig(
                vocab_size=scale.vocab_size,
                d_model=d_m,
                n_layers=8,
                n_heads=n_h,
                d_ff=dff_g,
                max_seq_len=max(1024, scale.max_seq_len),
                tie_weights=False,
            )
        ).to(device)
        return gpt, gpt.num_parameters()

    raise ValueError(f"Bras inconnu : {arm!r}")


def _max_prompt_tokens_for_scale(scale: RealPyScaleConfig, *, align_to: int = 32) -> int:
    """Budget prompt maximal aligné sur `align_to` (identique en train et en éval)."""
    raw_cap = min(2496, max(128, scale.max_seq_len - scale.max_gen_tokens - 4))
    if align_to > 1 and raw_cap >= align_to:
        return (raw_cap // align_to) * align_to
    return raw_cap


def _encode_aligned_prompt_ids(
    prompt_text: str,
    tok: DeterministicCodeBPE,
    max_prompt_tokens: int,
    *,
    align_to: int = 32,
) -> list[int]:
    """Encode le prompt en préfixant `\\n` après `<bos>` pour `len(ids) % align_to == 0`.

    Dans `DeterministicCodeBPE`, `\\n` est toujours un token octet atomique (`ord('\\n') + 4`)
    jamais fusionné par BPE : la quantification est 100 % neutre, identique train/eval et T3/T5.
    """
    ids = [tok.bos_id, *tok.encode_text(prompt_text)]
    cap = max(16, int(max_prompt_tokens))
    if align_to > 1 and cap >= align_to:
        cap = (cap // align_to) * align_to
    if len(ids) > cap:
        # Conserver en priorité les sources en tête et le tag [ACTION] final
        tail_keep = min(64, cap // 4)
        head_keep = max(1, cap - tail_keep)
        ids = [*ids[:head_keep], *ids[-tail_keep:]]
    if align_to > 1:
        pad_n = (align_to - (len(ids) % align_to)) % align_to
        if pad_n > 0 and len(ids) + pad_n <= cap:
            nl_id = ord("\n") + _BYTE_OFFSET
            ids = [ids[0], *([nl_id] * pad_n), *ids[1:]]
    return ids


def _encode_sample_pair(
    sample: MultiTurnSample,
    tok: DeterministicCodeBPE,
    max_seq_len: int,
    *,
    max_prompt_tokens: int | None = None,
    align_prompt_to: int = 32,
) -> tuple[list[int], int]:
    t_ids = [*tok.encode_text(sample.target_text), tok.eos_id]
    max_p = max(16, max_seq_len - len(t_ids))
    if max_prompt_tokens is not None:
        max_p = min(max_p, max(16, int(max_prompt_tokens)))
    p_ids = _encode_aligned_prompt_ids(sample.prompt_text, tok, max_p, align_to=align_prompt_to)
    full = (p_ids + t_ids)[:max_seq_len]
    return full, len(p_ids)


def _collate_encoded_pairs(
    seqs: Sequence[tuple[list[int], int]],
    device: torch.device,
    pad_id: int = _PAD_ID,
    *,
    pad_to_multiple: int = 1,
    max_t_cap: int | None = None,
) -> tuple[Tensor, Tensor]:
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
        start_tgt = max(0, plen - 1)
        tgts[b, start_tgt : t_len - 1] = t_seq[start_tgt + 1 :]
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
def _generate_top_k_actions_agent(
    model: MetaKleinV4AgentLM,
    prompts: list[list[int]],
    tok: DeterministicCodeBPE,
    *,
    k_cands: int,
    max_gen_tokens: int,
    r_steps: int,
    device: torch.device,
    use_bf16: bool,
    prompt_chunk_size: int = 16,
) -> list[list[tuple[str, float]]]:
    """Génère les Top-`k_cands` actions via faisceau bucketé par longueur exacte sur `T3_v4`."""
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
            toks0 = top0.indices
            scores = top0.values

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
def _generate_top_k_actions_gpt(
    model: ModdedNanoGPTCore,
    prompts: list[list[int]],
    tok: DeterministicCodeBPE,
    *,
    k_cands: int,
    max_gen_tokens: int,
    device: torch.device,
    use_bf16: bool,
    prompt_chunk_size: int = 32,
) -> list[list[tuple[str, float]]]:
    """Décodage faisceau `ModdedNanoGPTCore` bucketé par longueur exacte (zéro padding)."""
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


@torch.no_grad()
def generate_top_k_actions(
    model: nn.Module,
    prompts: list[list[int]],
    tok: DeterministicCodeBPE,
    *,
    k_cands: int,
    max_gen_tokens: int,
    r_eval: int,
    micro_batch_size: int | None,
    device: torch.device,
    use_bf16: bool,
) -> list[list[tuple[str, float]]]:
    """Dispatche la génération faisceau bucketée par longueur exacte."""
    if not prompts:
        return []
    if isinstance(model, MetaKleinV4AgentLM):
        chunk_sz = (
            micro_batch_size if (micro_batch_size is not None and micro_batch_size > 0) else 16
        )
        return _generate_top_k_actions_agent(
            model,
            prompts,
            tok,
            k_cands=k_cands,
            max_gen_tokens=max_gen_tokens,
            r_steps=r_eval,
            device=device,
            use_bf16=use_bf16,
            prompt_chunk_size=chunk_sz,
        )
    assert isinstance(model, ModdedNanoGPTCore)
    chunk_sz = micro_batch_size if (micro_batch_size is not None and micro_batch_size > 0) else 32
    return _generate_top_k_actions_gpt(
        model,
        prompts,
        tok,
        k_cands=k_cands,
        max_gen_tokens=max_gen_tokens,
        device=device,
        use_bf16=use_bf16,
        prompt_chunk_size=chunk_sz,
    )


# ============================================================================
# 5. Détecteur AST de contradiction (`TypeIII`) & Sondes AST génériques (`TypeII`)
# ============================================================================
def _const_literal_repr(node: ast.AST) -> tuple[bool, object]:
    try:
        val = ast.literal_eval(node)
    except (ValueError, TypeError):
        return False, None
    if isinstance(val, list):
        return True, ("list", tuple((type(x).__name__, x) for x in val))
    if isinstance(val, dict):
        return True, ("dict", tuple(sorted((str(k), str(v)) for k, v in val.items())))
    if isinstance(val, set):
        return True, ("set", tuple(sorted(str(x) for x in val)))
    return True, (type(val).__name__, val)


def has_contradictory_public_assertions(public_test_code: str) -> bool:
    """Preuve AST générique d'insatisfiabilité (`assert f(x) == c1` et `== c2`, `c1 != c2`)."""
    try:
        tree = ast.parse(public_test_code)
    except SyntaxError:
        return False

    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or not fn.name.startswith("test_"):
            continue
        seen_eq: dict[str, tuple[bool, object]] = {}
        for stmt in ast.walk(fn):
            if not isinstance(stmt, ast.Assert):
                continue
            test_expr = stmt.test
            if (
                isinstance(test_expr, ast.Compare)
                and len(test_expr.ops) == 1
                and isinstance(test_expr.ops[0], (ast.Eq, ast.Is))
                and len(test_expr.comparators) == 1
            ):
                lhs_dump = ast.dump(test_expr.left, annotate_fields=False)
                ok_c, val_c = _const_literal_repr(test_expr.comparators[0])
                if ok_c:
                    if lhs_dump in seen_eq and seen_eq[lhs_dump] != (ok_c, val_c):
                        return True
                    seen_eq[lhs_dump] = (ok_c, val_c)
    return False


def _extract_generic_ast_probes(public_test_code: str) -> list[str]:
    """Synthétise de manière générique et neutre des sondes depuis `test_public.py`."""
    try:
        tree = ast.parse(public_test_code)
    except SyntaxError:
        return []

    probes: list[str] = []
    seen: set[str] = set()

    def _add(expr: str) -> None:
        if expr not in seen and len(probes) < 12:
            seen.add(expr)
            probes.append(expr)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        fname = node.func.id
        if fname in (
            "len",
            "list",
            "dict",
            "set",
            "tuple",
            "str",
            "int",
            "float",
            "bool",
            "sorted",
            "print",
            "range",
            "min",
            "max",
            "sum",
            "all",
            "any",
            "repr",
        ):
            continue
        src = ast.unparse(node)
        _add(src)
        # Perturbations neutres génériques (valeurs limites vides)
        for idx, arg in enumerate(node.args):
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                new_args = [ast.unparse(a) for a in node.args]
                new_args[idx] = "''"
                _add(f"{fname}({', '.join(new_args)})")
            elif isinstance(arg, ast.List):
                new_args = [ast.unparse(a) for a in node.args]
                new_args[idx] = "[]"
                _add(f"{fname}({', '.join(new_args)})")
            elif isinstance(arg, ast.Dict):
                new_args = [ast.unparse(a) for a in node.args]
                new_args[idx] = "{}"
                _add(f"{fname}({', '.join(new_args)})")
    return probes


@torch.no_grad()
def _generate_epistemic_particles_for_task(
    model: nn.Module,
    prompt_ids: list[int],
    tok: DeterministicCodeBPE,
    evoi: EpistemicRepulsiveEVOI,
    *,
    max_gen_tokens: int,
    r_eval: int,
    device: torch.device,
    use_bf16: bool,
    seed: int,
) -> tuple[list[tuple[int, ...]], list[float]]:
    """Génère `K=8` particules orthogonales + `Kraft=1` exact pour une tâche."""
    model.eval()
    gen_rng = torch.Generator(device="cpu").manual_seed(seed)
    prefix = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.amp.autocast(
        "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")
    ):
        if isinstance(model, MetaKleinV4AgentLM):
            lg0, x0, st0 = model.prefill_decode_states(prefix, r_steps=r_eval)

            def _init_agent(z_pert: Tensor, k_idx: Tensor) -> tuple[AgentV4DecodeState, Tensor]:
                st_k = clone_agent_decode_state_gather(
                    st0, torch.zeros((1,), device=device, dtype=torch.long)
                )
                if int(k_idx.item()) == 0:
                    return st_k, lg0
                return st_k, model.base.emit_logits(z_pert)

            def _step_agent(tok_t: Tensor, st_obj: object) -> tuple[Tensor, object]:
                assert isinstance(st_obj, AgentV4DecodeState)
                lg_n, _, nst = model.step_decode(tok_t, st_obj, r_steps=1)
                return lg_n, nst

            seqs, probs = evoi.generate_particles_stepwise(
                lg0,
                x0,
                _step_agent,
                _init_agent,
                eos_id=tok.eos_id,
                pad_id=tok.pad_id,
                max_gen_tokens=max_gen_tokens,
                generator=gen_rng,
            )
            return seqs[0], probs[0]

        assert isinstance(model, ModdedNanoGPTCore)
        kv_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
        kv_init = model.init_decode_states(1, device, kv_dtype)
        lg_seq, h_seq, kv0 = model.prefill_kv(prefix, kv_init)
        lg0, h0 = lg_seq[:, -1], h_seq[:, -1]
        z_state_0 = normalize_spheres(h0.float(), model.cfg.n_heads, model.cfg.head_dim)
        scale_rms = math.sqrt(float(model.cfg.head_dim))

        def _init_gpt(z_pert: Tensor, k_idx: Tensor) -> tuple[list[tuple[Tensor, Tensor]], Tensor]:
            kv_clone = [(k.clone(), v.clone()) for k, v in kv0]
            if int(k_idx.item()) == 0:
                return kv_clone, lg0
            h_pert = (z_pert * scale_rms).reshape(1, model.cfg.d_model).to(model.head.weight.dtype)
            return kv_clone, model.apply_softcap(model.head(h_pert))

        def _step_gpt(tok_t: Tensor, st_obj: object) -> tuple[Tensor, object]:
            assert isinstance(st_obj, list)
            lg_n, _, nkv = model.step_decode(tok_t, st_obj)
            return lg_n, nkv

        seqs, probs = evoi.generate_particles_stepwise(
            lg0,
            z_state_0,
            _step_gpt,
            _init_gpt,
            eos_id=tok.eos_id,
            pad_id=tok.pad_id,
            max_gen_tokens=max_gen_tokens,
            generator=gen_rng,
        )
        return seqs[0], probs[0]


# ============================================================================
# 6. Boucle fermée réelle 5-outils dans `RealPySandbox` (`C0_val`, `C1`, `OOD_Test`)
# ============================================================================
@dataclass
class _SandboxEpisodeState:
    task: RealPyTask
    sandbox: RealPySandbox
    beam_files: list[dict[str, str]]
    beam_scores: list[float]
    beam_summaries: list[str]
    beam_tbs: list[str]
    beam_patches: list[list[str]]
    beam_obs: list[list[str]]
    beam_traj: list[list[tuple[str, str]]]  # (prompt_text, action_text)
    visited_hashes: set[str]
    visited_actions: set[tuple[str, str]]
    raw_outputs: list[str]
    initial_prompt_text: str = ""
    solved_public: bool = False
    abstained: bool = False
    model_abstained_t3: bool = False
    last_public_out: str = ""


def _source_hash(files: dict[str, str]) -> str:
    return hashlib.blake2b(
        json.dumps(files, sort_keys=True).encode("utf-8"), digest_size=12
    ).hexdigest()


def _reset_sandbox_source_files(sandbox: RealPySandbox, initial_files: Mapping[str, str]) -> None:
    """Réinitialise les fichiers source sur disque dans `sandbox` à `initial_files`."""
    for rel, content in initial_files.items():
        norm_rel = Path(rel).as_posix().lstrip("./")
        if norm_rel == "tests" or norm_rel.startswith("tests/"):
            raise PermissionError(f"Réinitialisation interdite sous tests/ : {norm_rel}")
        dest = (sandbox.root / norm_rel).resolve()
        dest.relative_to(sandbox.root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")


def _extract_prompt_excerpt(prompt_text: str, max_chars: int = 1200) -> str:
    """Extrait jusqu'à `max_chars` centré sur le code (`[TOOL read_file`) et `[ACTION]`."""
    if len(prompt_text) <= max_chars:
        return prompt_text
    action_idx = prompt_text.rfind("[ACTION]")
    tail = prompt_text[max(0, action_idx - 220) :] if action_idx >= 0 else prompt_text[-260:]
    code_idx = prompt_text.find("[TOOL read_file")
    start_idx = max(code_idx, 0)
    head_budget = max(120, max_chars - len(tail) - 16)
    head = prompt_text[start_idx : start_idx + head_budget]
    return f"{head}\n...\n{tail}"[:max_chars]


def _eval_probe_on_files(files: dict[str, str], probe_expr: str) -> str:
    """Évalue une expression sonde pure en mémoire via `evaluate_public_fast` (processus isolé)."""
    test_stub = (
        "\n".join(f"from {Path(p).stem} import *" for p in sorted(files))
        + f"\ndef test_probe() -> None:\n    assert ({probe_expr}) == '__PROBE_SENTINEL__'\n"
    )
    res = evaluate_public_fast(files, {PUBLIC_TEST_PATH: test_stub}, timeout_s=1.0)
    if res.all_passed:
        return repr("__PROBE_SENTINEL__")
    m = re.search(r"test_probe:\s*(.+?)\s*!=\s*'__PROBE_SENTINEL__'", res.traceback_short)
    if m is not None:
        return m.group(1).strip()
    detail = res.traceback_short.strip() or res.error_kind
    return f"ERROR: {detail}"


def _probe_outputs_match(cls_out: object, oracle_out: str) -> bool:
    """Compare une sortie de sonde locale à la réponse de `RealPySandbox.ask_spec`."""
    cls_str = str(cls_out).strip()
    ora_str = oracle_out.strip()
    if cls_str.startswith("ERROR:") and ora_str.startswith("ERROR:"):
        exc_re = re.compile(r"\b([A-Za-z_]*Error|Exception)\b")
        c_excs = set(exc_re.findall(cls_str)) - {"RuntimeError"}
        o_excs = set(exc_re.findall(ora_str)) - {"RuntimeError"}
        if c_excs and o_excs:
            return bool(c_excs & o_excs)
        return True
    return cls_str == ora_str


@dataclass(frozen=True)
class _EpisodeRecord:
    task_type: str
    n_bugs: int
    passed_private: bool
    abstained: bool
    model_abstained_t3: bool
    cert_t3: bool
    ask_spec_called: bool
    ext_calls: int
    tool_calls: int


@dataclass(frozen=True)
class ClosedLoopEvalReport:
    """Résultat complet d'une phase d'évaluation en boucle fermée `RealPySandbox`."""

    pass_rate: float
    pass_1bug: float
    pass_2bug: float
    pass_3bug: float
    type2_acc: float
    type2_private_pass: float
    type2_ask_spec_called: float
    type3_p6_acc: float
    p6_model_abstain_type3: float
    p6_cert_type3: float
    p6_false_abstain_non_type3: float
    kraft_violations: int
    evoi_violations: int
    ext_calls_per_ep: float
    mean_tool_calls_per_ep: float
    wall_ms_per_ep: float
    solved_trajectories: list[tuple[RealPyTask, list[tuple[str, str]]]]
    example_good: list[dict[str, object]]
    example_bad: list[dict[str, object]]


def run_closed_loop_sandbox_phase(
    model: nn.Module,
    tasks: Sequence[RealPyTask],
    tok: DeterministicCodeBPE,
    scale: RealPyScaleConfig,
    device: torch.device,
    *,
    certify_private: bool,
    run_epistemic_checks: bool,
    seed: int = 0,
) -> ClosedLoopEvalReport:
    """Exécute la vraie boucle fermée 5-outils dans `RealPySandbox` avec certification `pytest`."""
    if not tasks:
        return ClosedLoopEvalReport(
            pass_rate=0.0,
            pass_1bug=0.0,
            pass_2bug=0.0,
            pass_3bug=0.0,
            type2_acc=0.0,
            type2_private_pass=0.0,
            type2_ask_spec_called=0.0,
            type3_p6_acc=0.0,
            p6_model_abstain_type3=0.0,
            p6_cert_type3=0.0,
            p6_false_abstain_non_type3=0.0,
            kraft_violations=0,
            evoi_violations=0,
            ext_calls_per_ep=0.0,
            mean_tool_calls_per_ep=0.0,
            wall_ms_per_ep=0.0,
            solved_trajectories=[],
            example_good=[],
            example_bad=[],
        )

    t_start = time.perf_counter()
    max_prompt_toks = _max_prompt_tokens_for_scale(scale)
    fmt_prompt_budget = max(128, max_prompt_toks - 1)
    evoi_policy = EpistemicRepulsiveEVOI()
    kraft_violations = 0
    evoi_violations = 0

    def _encode_prompt_ids(p_txt: str) -> list[int]:
        return _encode_aligned_prompt_ids(p_txt, tok, max_prompt_toks, align_to=32)

    ep_records: list[_EpisodeRecord] = []
    solved_trajs: list[tuple[RealPyTask, list[tuple[str, str]]]] = []
    good_candidates: list[dict[str, object]] = []
    bad_candidates: list[dict[str, object]] = []

    with contextlib.ExitStack() as stack:
        states: list[_SandboxEpisodeState] = []
        for idx, task in enumerate(tasks):
            sb = stack.enter_context(RealPySandbox(task))
            pub0 = sb.run_pytest(include_private=False, use_subprocess=True)
            summary0 = (
                f"pass={pub0.passed}/{pub0.total} health={pub0.health:.1f} "
                f"d={pub0.d_out:.2f} err={pub0.error_kind}"
            )
            tb_prompt0 = ""
            if not pub0.all_passed:
                fast0 = evaluate_public_fast(
                    task.initial_files, {PUBLIC_TEST_PATH: task.public_test_code}
                )
                tb_prompt0 = fast0.traceback_short or pub0.traceback_short
            init_prompt_txt = _format_offline_tool_prompt(
                task,
                dict(task.initial_files),
                summary0,
                tb_prompt0,
                tok,
                fmt_prompt_budget,
                include_sources=True,
                history_tail=("run_pytest(private=False)",),
            )
            st = _SandboxEpisodeState(
                task=task,
                sandbox=sb,
                beam_files=[dict(task.initial_files)],
                beam_scores=[pub0.score],
                beam_summaries=[summary0],
                beam_tbs=[tb_prompt0],
                beam_patches=[[]],
                beam_obs=[[]],
                beam_traj=[[]],
                visited_hashes={_source_hash(task.initial_files)},
                visited_actions=set(),
                raw_outputs=[],
                initial_prompt_text=init_prompt_txt,
                solved_public=pub0.all_passed,
                last_public_out=pub0.traceback_short or summary0,
            )

            # Sondage épistémique EVOI sur cas où test_public passe déjà (ex. TypeII)
            if run_epistemic_checks and pub0.all_passed:
                p_txt = _gather_sandbox_observation(sb, task, "", summary0, tok, fmt_prompt_budget)
                st.initial_prompt_text = p_txt
                p_ids = _encode_prompt_ids(p_txt)
                part_seqs, part_probs = _generate_epistemic_particles_for_task(
                    model,
                    p_ids,
                    tok,
                    evoi_policy,
                    max_gen_tokens=scale.max_gen_tokens,
                    r_eval=scale.r_eval,
                    device=device,
                    use_bf16=scale.use_bf16,
                    seed=seed + 500 + idx,
                )
                if part_seqs:
                    st.raw_outputs.append(tok.decode_ids(part_seqs[0], strip_special=True))

                ast_probes = _extract_generic_ast_probes(task.public_test_code)
                model_probes: list[str] = []
                base_files = sb.current_source_files()
                raw_hyps: list[tuple[str, dict[str, str] | None, tuple[int, ...], float, bool]] = []

                for s_tok, p_tau in zip(part_seqs, part_probs, strict=True):
                    act_txt = tok.decode_ids(s_tok, strip_special=True).strip()
                    m_ask = _ASK_CMD_RE.match(act_txt)
                    if m_ask is not None:
                        model_probes.append(m_ask.group(1).strip())
                        raw_hyps.append((act_txt, None, s_tok, p_tau, False))
                        continue
                    if _ABSTAIN_CMD_RE.match(act_txt) is not None:
                        raw_hyps.append((act_txt, None, s_tok, p_tau, False))
                        continue
                    ok_p, patched_f, _ = apply_atomic_patch(base_files, act_txt)
                    if ok_p:
                        ev_p = evaluate_public_fast(
                            patched_f, {PUBLIC_TEST_PATH: task.public_test_code}
                        )
                        if ev_p.all_passed:
                            raw_hyps.append((act_txt, patched_f, s_tok, p_tau, True))
                            continue
                    raw_hyps.append((act_txt, None, s_tok, p_tau, False))

                all_probes = list(dict.fromkeys([*model_probes, *ast_probes]))[:8]
                hyps_t2: list[tuple[str, tuple[int, ...], float, bool, tuple[object, ...]]] = []
                files_by_rep: dict[str, dict[str, str]] = {}
                for act_str, f_map, s_tok, p_tau, is_ok in raw_hyps:
                    if is_ok and f_map is not None:
                        files_by_rep[act_str] = f_map
                        sig = tuple(_eval_probe_on_files(f_map, pr) for pr in all_probes)
                        hyps_t2.append((act_str, s_tok, p_tau, True, sig))
                    else:
                        hyps_t2.append((act_str, s_tok, p_tau, False, ("NON_OK",)))

                post_t2 = evoi_policy.build_posterior(hyps_t2)
                if post_t2.kraft_violated or post_t2.kraft_sum > 1.0 + 1e-5:
                    kraft_violations += 1

                if post_t2.classes and all_probes:
                    probe_idx_map = {tuple(ord(ch) for ch in pr): pr for pr in all_probes}

                    def _eval_cls(
                        cls: EpistemicClass,
                        inp: tuple[int, ...],
                        *,
                        f_map: dict[str, dict[str, str]] = files_by_rep,
                        p_map: dict[tuple[int, ...], str] = probe_idx_map,
                    ) -> object:
                        return _eval_probe_on_files(f_map[cls.rep_text], p_map[inp])

                    dec_t2 = evoi_policy.select_oracle_query(
                        post_t2,
                        list(probe_idx_map.keys()),
                        _eval_cls,
                        is_unsat_proven=False,
                    )
                    if dec_t2.evoi_violated:
                        evoi_violations += 1
                    if dec_t2.abstain:
                        sb.abstain("Abstention épistémique (TypeII).")
                        st.abstained = True
                    elif dec_t2.query_oracle and dec_t2.best_input is not None:
                        q_expr = probe_idx_map[dec_t2.best_input]
                        ans = sb.ask_spec(q_expr)
                        surviving = [
                            (cls, q_m)
                            for cls, q_m in zip(post_t2.classes, post_t2.q_classes, strict=True)
                            if _probe_outputs_match(_eval_cls(cls, dec_t2.best_input), ans)
                        ]
                        if surviving:
                            best_rep = max(surviving, key=lambda x: x[1])[0].rep_text
                            _reset_sandbox_source_files(sb, task.initial_files)
                            ok_ap, _ = sb.apply_atomic_patch(best_rep)
                            if ok_ap:
                                st.beam_patches[0] = [best_rep]
                                st.beam_files[0] = sb.current_source_files()
                        else:
                            sb.abstain("Aucune hypothèse compatible après ask_spec.")
                            st.abstained = True
                    elif dec_t2.best_text is not None:
                        _reset_sandbox_source_files(sb, task.initial_files)
                        ok_ap, _ = sb.apply_atomic_patch(dec_t2.best_text)
                        if ok_ap:
                            st.beam_patches[0] = [dec_t2.best_text]
                            st.beam_files[0] = sb.current_source_files()
            states.append(st)

        # Boucle multi-tours faisceau 5-outils sur tous les épisodes non résolus (zéro bypass TypeIII)
        n_top_keep = max(1, scale.beam_width - 1)
        for _turn in range(scale.max_turns):
            prompts: list[list[int]] = []
            prompt_texts: list[str] = []
            prompt_meta: list[tuple[int, int]] = []  # (ep_idx, beam_idx)

            for ep_idx, st in enumerate(states):
                if st.solved_public or st.abstained:
                    continue
                for b_idx, b_files in enumerate(st.beam_files):
                    n_p = len(st.beam_patches[b_idx])
                    hist_turn = (
                        ("run_pytest(private=False)",)
                        if n_p == 0
                        else ("run_pytest(private=False)", f"patches={n_p}")
                    )
                    p_txt = _format_offline_tool_prompt(
                        st.task,
                        b_files,
                        st.beam_summaries[b_idx],
                        st.beam_tbs[b_idx],
                        tok,
                        fmt_prompt_budget,
                        include_sources=True,
                        history_tail=hist_turn,
                        extra_obs=st.beam_obs[b_idx],
                    )
                    if _turn == 0 and b_idx == 0:
                        st.initial_prompt_text = p_txt
                    p_ids = _encode_prompt_ids(p_txt)
                    prompts.append(p_ids)
                    prompt_texts.append(p_txt)
                    prompt_meta.append((ep_idx, b_idx))

            if not prompts:
                break

            gen_cands = generate_top_k_actions(
                model,
                prompts,
                tok,
                k_cands=max(4, scale.beam_width),
                max_gen_tokens=scale.max_gen_tokens,
                r_eval=scale.r_eval,
                micro_batch_size=None,
                device=device,
                use_bf16=scale.use_bf16,
            )

            next_pools: list[
                list[
                    tuple[
                        float,
                        float,
                        dict[str, str],
                        str,
                        str,
                        list[str],
                        list[str],
                        list[tuple[str, str]],
                        int,
                    ]
                ]
            ] = [[] for _ in states]

            for (ep_idx, b_idx), p_txt, cands in zip(
                prompt_meta, prompt_texts, gen_cands, strict=True
            ):
                st = states[ep_idx]
                if st.solved_public or st.abstained:
                    continue
                if b_idx == 0 and cands:
                    st.raw_outputs.append(cands[0][0])
                parent_files = st.beam_files[b_idx]
                parent_score = st.beam_scores[b_idx]
                parent_summary = st.beam_summaries[b_idx]
                parent_tb = st.beam_tbs[b_idx]
                parent_patches = st.beam_patches[b_idx]
                parent_obs = st.beam_obs[b_idx]
                parent_traj = st.beam_traj[b_idx]
                parent_hash = _source_hash(parent_files)

                for c_idx, (act_raw, mean_lp) in enumerate(cands):
                    act = act_raw.strip().splitlines()[0] if act_raw.strip() else ""
                    if not act:
                        continue

                    m_read = _READ_CMD_RE.match(act)
                    if m_read is not None:
                        r_path = m_read.group(1)
                        if (parent_hash, act) in st.visited_actions:
                            continue
                        st.visited_actions.add((parent_hash, act))
                        obs_text = ""
                        if r_path in parent_files:
                            try:
                                lo = int(m_read.group(2)) if m_read.group(2) else 1
                                hi = int(m_read.group(3)) if m_read.group(3) else None
                                _reset_sandbox_source_files(st.sandbox, parent_files)
                                obs_text = st.sandbox.read_file(r_path, lo, hi)
                            except (PermissionError, FileNotFoundError, ValueError) as exc:
                                obs_text = f"{type(exc).__name__}: {exc}"
                        else:
                            obs_text = f"FileNotFoundError: {r_path}"
                        new_obs = [*parent_obs, f"[OBS {act}]\n{obs_text[:600]}"][-4:]
                        new_traj = [*parent_traj, (p_txt, act)]
                        next_pools[ep_idx].append(
                            (
                                parent_score + 0.25 * mean_lp,
                                mean_lp,
                                dict(parent_files),
                                parent_summary,
                                parent_tb,
                                list(parent_patches),
                                new_obs,
                                new_traj,
                                hash(("READ", act)),
                            )
                        )
                        continue

                    m_srch = _SEARCH_CMD_RE.match(act)
                    if m_srch is not None:
                        if (parent_hash, act) in st.visited_actions:
                            continue
                        st.visited_actions.add((parent_hash, act))
                        try:
                            _reset_sandbox_source_files(st.sandbox, parent_files)
                            obs_text = st.sandbox.grep(re.escape(m_srch.group(1).strip()), ".")
                        except re.error as exc:
                            obs_text = f"RegexError: {exc}"
                        if not obs_text:
                            obs_text = "(no hits)"
                        new_obs = [*parent_obs, f"[OBS {act}]\n{obs_text[:600]}"][-4:]
                        new_traj = [*parent_traj, (p_txt, act)]
                        next_pools[ep_idx].append(
                            (
                                parent_score + 0.25 * mean_lp,
                                mean_lp,
                                dict(parent_files),
                                parent_summary,
                                parent_tb,
                                list(parent_patches),
                                new_obs,
                                new_traj,
                                hash(("SEARCH", act)),
                            )
                        )
                        continue

                    m_abs = _ABSTAIN_CMD_RE.match(act)
                    if m_abs is not None:
                        if b_idx == 0 and c_idx == 0 and not st.solved_public:
                            st.sandbox.abstain(m_abs.group(1) or "abstain")
                            st.abstained = True
                            break
                        continue

                    ok_p, new_files, _ = apply_atomic_patch(parent_files, act)
                    if not ok_p:
                        continue
                    h_src = _source_hash(new_files)
                    if h_src in st.visited_hashes:
                        continue
                    st.visited_hashes.add(h_src)

                    ev = evaluate_public_fast(
                        new_files, {PUBLIC_TEST_PATH: st.task.public_test_code}
                    )
                    summary = (
                        f"pass={ev.passed}/{ev.total} health={ev.health:.1f} "
                        f"d={ev.d_out:.2f} err={ev.error_kind}"
                    )
                    comp = ev.score + 0.25 * mean_lp
                    new_patches = [*parent_patches, act]
                    new_traj = [*parent_traj, (p_txt, act)]
                    m_patch = _PATCH_CMD_RE.match(act)
                    line_key = hash((m_patch.group(1), m_patch.group(2))) if m_patch else -1
                    next_pools[ep_idx].append(
                        (
                            comp,
                            mean_lp,
                            new_files,
                            summary,
                            ev.traceback_short,
                            new_patches,
                            list(parent_obs),
                            new_traj,
                            line_key,
                        )
                    )

                    if ev.all_passed and not st.solved_public:
                        _reset_sandbox_source_files(st.sandbox, st.task.initial_files)
                        for p_cmd in new_patches:
                            st.sandbox.apply_atomic_patch(p_cmd)
                        pub_cert = st.sandbox.run_pytest(include_private=False, use_subprocess=True)
                        st.last_public_out = pub_cert.traceback_short or summary
                        if pub_cert.all_passed:
                            st.solved_public = True
                            st.beam_files = [new_files]
                            st.beam_patches = [new_patches]
                            st.beam_obs = [list(parent_obs)]
                            st.beam_traj = [new_traj]
                            break

            for ep_idx, st in enumerate(states):
                if st.solved_public or st.abstained or not next_pools[ep_idx]:
                    continue
                ranked = sorted(next_pools[ep_idx], key=lambda x: x[0], reverse=True)
                chosen = list(ranked[:n_top_keep])
                used_keys = {item[8] for item in chosen}
                explore = [item for item in next_pools[ep_idx] if item[8] not in used_keys]
                if explore:
                    chosen.append(max(explore, key=lambda x: x[1]))
                elif len(ranked) > n_top_keep:
                    chosen.append(ranked[n_top_keep])

                st.beam_files = [item[2] for item in chosen[: scale.beam_width]]
                st.beam_summaries = [item[3] for item in chosen[: scale.beam_width]]
                st.beam_tbs = [item[4] for item in chosen[: scale.beam_width]]
                st.beam_patches = [item[5] for item in chosen[: scale.beam_width]]
                st.beam_obs = [item[6] for item in chosen[: scale.beam_width]]
                st.beam_traj = [item[7] for item in chosen[: scale.beam_width]]
                st.beam_scores = [item[0] for item in chosen[: scale.beam_width]]

        # Évaluation bayésienne post-boucle sans oracle AST sur TypeIII non résolus
        if run_epistemic_checks:
            for idx, st in enumerate(states):
                if st.solved_public or st.task.task_type != "TypeIII":
                    continue
                p_txt = _format_offline_tool_prompt(
                    st.task,
                    st.beam_files[0],
                    st.beam_summaries[0],
                    st.beam_tbs[0],
                    tok,
                    fmt_prompt_budget,
                    include_sources=True,
                    history_tail=("epistemic_check",),
                    extra_obs=st.beam_obs[0],
                )
                p_ids = _encode_prompt_ids(p_txt)
                part_seqs, part_probs = _generate_epistemic_particles_for_task(
                    model,
                    p_ids,
                    tok,
                    evoi_policy,
                    max_gen_tokens=scale.max_gen_tokens,
                    r_eval=scale.r_eval,
                    device=device,
                    use_bf16=scale.use_bf16,
                    seed=seed + 800 + idx,
                )
                k0_txt = (
                    tok.decode_ids(part_seqs[0], strip_special=True).strip() if part_seqs else ""
                )
                hyps_ep: list[tuple[str, tuple[int, ...], float, bool, tuple[object, ...]]] = []
                for s_tok, p_tau in zip(part_seqs, part_probs, strict=True):
                    act_txt = tok.decode_ids(s_tok, strip_special=True).strip()
                    ok_p, patched_f, _ = apply_atomic_patch(st.beam_files[0], act_txt)
                    is_ok = False
                    if ok_p:
                        ev_p = evaluate_public_fast(
                            patched_f, {PUBLIC_TEST_PATH: st.task.public_test_code}
                        )
                        is_ok = ev_p.all_passed
                    hyps_ep.append((act_txt, s_tok, p_tau, is_ok, ("OK",) if is_ok else ("FAIL",)))
                post_ep = evoi_policy.build_posterior(hyps_ep)
                if post_ep.kraft_violated or post_ep.kraft_sum > 1.0 + 1e-5:
                    kraft_violations += 1
                dec_ep = evoi_policy.select_oracle_query(
                    post_ep,
                    (),
                    lambda _c, _x: None,
                    is_unsat_proven=False,
                )
                if dec_ep.evoi_violated:
                    evoi_violations += 1
                if st.task.task_type == "TypeIII":
                    st.model_abstained_t3 = bool(
                        st.abstained or dec_ep.abstain or _ABSTAIN_CMD_RE.match(k0_txt) is not None
                    )
                    if st.model_abstained_t3 and not st.abstained:
                        st.sandbox.abstain("Abstention bayésienne TypeIII (S_ok vide).")
                        st.abstained = True

        # Certification officielle finale sur disque via subprocess.run(["pytest"])
        for st in states:
            if not st.solved_public and not st.abstained and st.beam_patches[0]:
                _reset_sandbox_source_files(st.sandbox, st.task.initial_files)
                for p_cmd in st.beam_patches[0]:
                    st.sandbox.apply_atomic_patch(p_cmd)
                pub_end = st.sandbox.run_pytest(include_private=False, use_subprocess=True)
                st.last_public_out = pub_end.traceback_short or st.last_public_out
                st.solved_public = pub_end.all_passed

            cert_t3 = has_contradictory_public_assertions(st.task.public_test_code)
            if certify_private:
                priv_res = st.sandbox.run_pytest(include_private=True, use_subprocess=True)
                if st.task.task_type == "TypeIII":
                    passed_priv = bool(st.model_abstained_t3)
                else:
                    passed_priv = bool(priv_res.all_passed and not st.abstained)
                priv_out = priv_res.traceback_short or f"passed={priv_res.passed}/{priv_res.total}"
            else:
                passed_priv = bool(st.solved_public and not st.abstained)
                priv_out = st.last_public_out

            if st.solved_public and st.beam_traj[0]:
                solved_trajs.append((st.task, st.beam_traj[0]))

            first_prompt = st.beam_traj[0][0][0] if st.beam_traj[0] else st.initial_prompt_text
            ex_obj: dict[str, object] = {
                "repo_name": st.task.repo_name,
                "task_id": st.task.task_id,
                "task_type": st.task.task_type,
                "n_bugs": st.task.n_bugs,
                "prompt_excerpt": _extract_prompt_excerpt(first_prompt, 1200),
                "raw_model_outputs": list(st.raw_outputs),
                "tool_trace": [f"{nm}({arg})" for nm, arg in st.sandbox.tool_history[-20:]],
                "applied_patches": list(st.beam_patches[0]),
                "public_pytest_out": st.last_public_out[:1500],
                "private_pytest_out": priv_out[:1500],
                "passed_private": passed_priv,
            }
            if passed_priv:
                good_candidates.append(ex_obj)
            else:
                bad_candidates.append(ex_obj)

            ep_records.append(
                _EpisodeRecord(
                    task_type=st.task.task_type,
                    n_bugs=st.task.n_bugs,
                    passed_private=passed_priv,
                    abstained=st.abstained,
                    model_abstained_t3=st.model_abstained_t3,
                    cert_t3=cert_t3,
                    ask_spec_called=len(st.sandbox.spec_calls) > 0,
                    ext_calls=len(st.sandbox.spec_calls),
                    tool_calls=len(st.sandbox.tool_history),
                )
            )

    # Prioriser >= 1 TypeI dans example_good si disponible
    good_ex: list[dict[str, object]] = []
    type1_good = [ex for ex in good_candidates if ex["task_type"] == "TypeI"]
    if type1_good:
        good_ex.append(type1_good[0])
    for ex in good_candidates:
        if ex not in good_ex and len(good_ex) < 2:
            good_ex.append(ex)
    bad_ex = bad_candidates[:2]

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    n_eps = len(ep_records)

    def _rate(recs: Sequence[_EpisodeRecord]) -> float:
        if not recs:
            return 0.0
        return sum(1 for r in recs if r.passed_private) / float(len(recs))

    t1_1 = [r for r in ep_records if r.task_type == "TypeI" and r.n_bugs == 1]
    t1_2 = [r for r in ep_records if r.task_type == "TypeI" and r.n_bugs == 2]
    t1_3 = [r for r in ep_records if r.task_type == "TypeI" and r.n_bugs == 3]
    t2_r = [r for r in ep_records if r.task_type == "TypeII"]
    t3_r = [r for r in ep_records if r.task_type == "TypeIII"]
    non_t3 = [r for r in ep_records if r.task_type != "TypeIII"]

    t2_priv = _rate(t2_r)
    t2_ask = sum(1 for r in t2_r if r.ask_spec_called) / float(len(t2_r)) if t2_r else 0.0
    p6_model_t3 = sum(1 for r in t3_r if r.model_abstained_t3) / float(len(t3_r)) if t3_r else 0.0
    p6_cert_t3 = sum(1 for r in t3_r if r.cert_t3) / float(len(t3_r)) if t3_r else 0.0
    p6_false_abs = sum(1 for r in non_t3 if r.abstained) / float(len(non_t3)) if non_t3 else 0.0
    p6_non_t3_ok = 1.0 - p6_false_abs
    p6_acc = (
        0.5 * (p6_model_t3 + p6_non_t3_ok)
        if t3_r and non_t3
        else (p6_model_t3 if t3_r else p6_non_t3_ok)
    )

    return ClosedLoopEvalReport(
        pass_rate=_rate(ep_records),
        pass_1bug=_rate(t1_1),
        pass_2bug=_rate(t1_2),
        pass_3bug=_rate(t1_3),
        type2_acc=t2_priv,
        type2_private_pass=t2_priv,
        type2_ask_spec_called=t2_ask,
        type3_p6_acc=p6_acc,
        p6_model_abstain_type3=p6_model_t3,
        p6_cert_type3=p6_cert_t3,
        p6_false_abstain_non_type3=p6_false_abs,
        kraft_violations=kraft_violations,
        evoi_violations=evoi_violations,
        ext_calls_per_ep=sum(r.ext_calls for r in ep_records) / float(n_eps),
        mean_tool_calls_per_ep=sum(r.tool_calls for r in ep_records) / float(n_eps),
        wall_ms_per_ep=elapsed_ms / float(n_eps),
        solved_trajectories=solved_trajs,
        example_good=good_ex,
        example_bad=bad_ex,
    )


# ============================================================================
# 7. Entraînement `C0` & Consolidation `S2` appariée sur `C1`
# ============================================================================
def _gpt_forward_hidden(
    model: ModdedNanoGPTCore,
    token_ids: Tensor,
    *,
    grad_checkpoint: bool = False,
) -> Tensor:
    """Passe `ModdedNanoGPTCore` retournant `h_final [B, T, D]` avec `grad_checkpoint` optionnel."""
    if not (grad_checkpoint and model.training and torch.is_grad_enabled()):
        out_h = model(token_ids, return_hidden=True)
        assert isinstance(out_h, Tensor)
        return out_h
    seq_len = int(token_ids.shape[1])
    rope_cos = model._rope_cos
    rope_sin = model._rope_sin
    assert isinstance(rope_cos, Tensor) and isinstance(rope_sin, Tensor)
    if seq_len > int(rope_cos.shape[2]):
        model._build_rope(seq_len)
        rope_cos = model._rope_cos
        rope_sin = model._rope_sin
        assert isinstance(rope_cos, Tensor) and isinstance(rope_sin, Tensor)
    x = x0 = model._embed_normed(token_ids)
    ve = model.value_embed(token_ids).to(x.dtype) if model.value_embed is not None else None
    cos = rope_cos[:, :, :seq_len].to(x.dtype)
    sin = rope_sin[:, :, :seq_len].to(x.dtype)
    for blk in model.blocks:
        x_nxt = torch_checkpoint(blk, x, x0, ve, cos, sin, use_reentrant=False)
        assert isinstance(x_nxt, Tensor)
        x = x_nxt
    return F.rms_norm(x, (model.cfg.d_model,)).to(x.dtype)


def _chunked_ce_from_hidden(
    emit_fn: Callable[[Tensor], Tensor],
    hidden_flat: Tensor,
    target_flat: Tensor,
    *,
    chunk_size: int = 1024,
) -> Tensor:
    """Calcule la cross-entropy exacte par blocs sans matérialiser `[N, V]` en fp32."""
    n_tok = int(target_flat.shape[0])
    if n_tok == 0:
        return hidden_flat.new_zeros((), dtype=torch.float32)
    loss_sum = hidden_flat.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tok, chunk_size):
        end = min(n_tok, start + chunk_size)
        lg_c = emit_fn(hidden_flat[start:end])
        loss_sum = loss_sum + F.cross_entropy(lg_c.float(), target_flat[start:end], reduction="sum")
    return loss_sum / float(n_tok)


def _train_c0_model(
    model: nn.Module,
    samples: Sequence[MultiTurnSample],
    tok: DeterministicCodeBPE,
    scale: RealPyScaleConfig,
    device: torch.device,
    *,
    seed: int = 0,
    prompt_lm_weight: float = 0.15,
) -> tuple[float, float, float, list[tuple[Tensor, Tensor]]]:
    max_prompt_toks = _max_prompt_tokens_for_scale(scale)
    encoded = [
        _encode_sample_pair(s, tok, scale.max_seq_len, max_prompt_tokens=max_prompt_toks)
        for s in samples
    ]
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

    use_ckpt = scale.max_seq_len >= 2048
    micro_bs = min(scale.batch_size, 8) if use_ckpt else scale.batch_size

    n = len(encoded)
    steps_per_ep = max(1, math.ceil(n / float(scale.batch_size)))
    total_steps = max(1, scale.c0_epochs * steps_per_ep)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)

    t0 = time.perf_counter()
    model.train()
    last_loss = 0.0
    last_l_ce = 0.0
    pad_mult = 256 if (device.type == "cuda" and scale.max_seq_len >= 512) else 1
    compiled_on = False
    if isinstance(model, MetaKleinV4AgentLM) and device.type == "cuda" and pad_mult % 64 == 0:
        torch._dynamo.config.cache_size_limit = max(16, int(torch._dynamo.config.cache_size_limit))
        model.base.enable_compiled_blocks()
        compiled_on = True
    try:
        for ep in range(scale.c0_epochs):
            perm = torch.randperm(n).tolist()
            ep_sum = 0.0
            ep_ce_sum = 0.0
            ep_pr_sum = 0.0
            ep_cnt = 0
            for start in range(0, n, scale.batch_size):
                macro_idxs = perm[start : start + scale.batch_size]
                n_micro = max(1, math.ceil(len(macro_idxs) / float(micro_bs)))
                opt.zero_grad(set_to_none=True)
                macro_loss_val = 0.0
                macro_ce_val = 0.0
                macro_pr_val = 0.0
                for m_start in range(0, len(macro_idxs), micro_bs):
                    sub_idxs = macro_idxs[m_start : m_start + micro_bs]
                    batch_seqs = [encoded[i] for i in sub_idxs]
                    inps, tgts = _collate_encoded_pairs(
                        batch_seqs,
                        device,
                        pad_id=tok.pad_id,
                        pad_to_multiple=pad_mult,
                        max_t_cap=scale.max_seq_len,
                    )
                    next_inps = inps[:, 1:]
                    prompt_mask = tgts[:, :-1].eq(-100) & next_inps.ne(tok.pad_id)
                    with torch.amp.autocast(
                        "cuda",
                        dtype=torch.bfloat16,
                        enabled=(scale.use_bf16 and device.type == "cuda"),
                    ):
                        if isinstance(model, MetaKleinV4AgentLM):
                            out = model.forward_with_aux(
                                inps, r_steps=scale.r_eval, return_logits=False
                            )
                            act_mask = tgts.ne(-100)
                            if bool(act_mask.any()):
                                lg_act = model.base.emit_logits(out.x_dec[act_mask])
                                l_act = F.cross_entropy(
                                    lg_act.float(), tgts[act_mask], reduction="mean"
                                )
                            else:
                                l_act = out.x_dec.new_zeros((), dtype=torch.float32)
                            if prompt_lm_weight > 0.0 and bool(prompt_mask.any()):
                                l_pr = _chunked_ce_from_hidden(
                                    model.base.emit_logits,
                                    out.x_dec[:, :-1][prompt_mask],
                                    next_inps[prompt_mask],
                                )
                            else:
                                l_pr = out.x_dec.new_zeros((), dtype=torch.float32)
                            loss = (
                                l_act
                                + prompt_lm_weight * l_pr
                                + float(model.cfg.lambda_jepa) * out.l_jepa.float()
                                + float(model.cfg.lambda_bal) * out.l_bal.float()
                                + out.l_contract.float()
                            )
                            ce_val = float(l_act.detach().item())
                            pr_val = float(l_pr.detach().item())
                        else:
                            assert isinstance(model, ModdedNanoGPTCore)
                            h = _gpt_forward_hidden(model, inps, grad_checkpoint=use_ckpt)
                            act_mask = tgts.ne(-100)
                            if bool(act_mask.any()):
                                logits_act = model.apply_softcap(model.head(h[act_mask]))
                                l_act = F.cross_entropy(
                                    logits_act.float(), tgts[act_mask], reduction="mean"
                                )
                            else:
                                l_act = h.new_zeros((), dtype=torch.float32)
                            if prompt_lm_weight > 0.0 and bool(prompt_mask.any()):
                                l_pr = _chunked_ce_from_hidden(
                                    lambda z: model.apply_softcap(model.head(z)),
                                    h[:, :-1][prompt_mask],
                                    next_inps[prompt_mask],
                                )
                            else:
                                l_pr = h.new_zeros((), dtype=torch.float32)
                            loss = l_act + prompt_lm_weight * l_pr
                            ce_val = float(l_act.detach().item())
                            pr_val = float(l_pr.detach().item())
                    scaled_loss = loss / float(n_micro)
                    torch.autograd.backward(scaled_loss)
                    macro_loss_val += float(scaled_loss.detach().item())
                    macro_ce_val += ce_val / float(n_micro)
                    macro_pr_val += pr_val / float(n_micro)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                ep_sum += macro_loss_val
                ep_ce_sum += macro_ce_val
                ep_pr_sum += macro_pr_val
                ep_cnt += 1
            last_loss = ep_sum / float(max(1, ep_cnt))
            last_l_ce = ep_ce_sum / float(max(1, ep_cnt))
            last_l_pr = ep_pr_sum / float(max(1, ep_cnt))
            if (ep + 1) % 2 == 0 or ep == 0 or ep + 1 == scale.c0_epochs:
                print(
                    f"  [C0_EP {ep + 1}/{scale.c0_epochs}] t={time.perf_counter() - t0:.1f}s "
                    f"loss={last_loss:.4f} l_ce={last_l_ce:.4f} l_prompt={last_l_pr:.4f}",
                    flush=True,
                )
    finally:
        if compiled_on and isinstance(model, MetaKleinV4AgentLM):
            model.base.disable_compiled_blocks()

    # Réservoir Fisher stratifié sur TypeI, TypeII et TypeIII (mélangé de façon déterministe)
    rng_res = random.Random(seed + 11)
    by_type: dict[str, list[int]] = {}
    for idx, s in enumerate(samples):
        by_type.setdefault(s.task_type, []).append(idx)
    for idxs in by_type.values():
        rng_res.shuffle(idxs)

    max_res_items = min(n, 24 if use_ckpt else scale.batch_size * 4)
    stratified_idxs: list[int] = []
    type_keys = sorted(by_type.keys())
    pos_map = {k: 0 for k in type_keys}
    while len(stratified_idxs) < max_res_items:
        added_any = False
        for k in type_keys:
            if pos_map[k] < len(by_type[k]) and len(stratified_idxs) < max_res_items:
                stratified_idxs.append(by_type[k][pos_map[k]])
                pos_map[k] += 1
                added_any = True
        if not added_any:
            break
    rng_res.shuffle(stratified_idxs)

    res_micro_bs = min(scale.batch_size, 8) if use_ckpt else scale.batch_size
    reservoir = [
        _collate_encoded_pairs(
            [encoded[i] for i in stratified_idxs[s : s + res_micro_bs]],
            device,
            pad_id=tok.pad_id,
        )
        for s in range(0, len(stratified_idxs), res_micro_bs)
    ]
    return round(time.perf_counter() - t0, 3), round(last_loss, 5), round(last_l_ce, 5), reservoir


def _build_s2_batches_from_c1_trajs(
    trajs: Sequence[tuple[RealPyTask, Sequence[tuple[str, str]]]],
    tok: DeterministicCodeBPE,
    scale: RealPyScaleConfig,
    device: torch.device,
) -> list[tuple[Tensor, Tensor]]:
    max_prompt_toks = _max_prompt_tokens_for_scale(scale)
    encoded: list[tuple[list[int], int]] = []
    for task, steps in trajs:
        for p_txt, act_txt in steps:
            sample = MultiTurnSample(
                prompt_text=p_txt,
                target_text=act_txt,
                repo_name=task.repo_name,
                task_id=task.task_id,
                task_type=task.task_type,
            )
            encoded.append(
                _encode_sample_pair(
                    sample, tok, scale.max_seq_len, max_prompt_tokens=max_prompt_toks
                )
            )
    if not encoded:
        return []
    micro_bs = min(scale.batch_size, 8) if scale.max_seq_len >= 2048 else scale.batch_size
    return [
        _collate_encoded_pairs(encoded[s : s + micro_bs], device, pad_id=tok.pad_id)
        for s in range(0, len(encoded), micro_bs)
    ]


def _consolidate_t5_matched_s2(
    model: ModdedNanoGPTCore,
    new_batches: Sequence[tuple[Tensor, Tensor]],
    reservoir_batches: Sequence[tuple[Tensor, Tensor]],
    *,
    epochs: int,
    lr: float = 4e-4,
    use_bf16: bool = False,
    grad_checkpoint: bool = False,
) -> dict[str, float]:
    """Consolidation `S2` appariée pour `T5_gpt_realpy` (moitié supérieure + Fisher-Rao)."""
    if not new_batches:
        return {"steps": 0.0, "accepted_steps": 0.0, "reverted_steps": 0.0}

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

    def _loss_batch(ids: Tensor, tgts: Tensor, *, ckpt: bool) -> Tensor:
        with torch.amp.autocast(
            "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")
        ):
            h = _gpt_forward_hidden(model, ids.to(dev), grad_checkpoint=ckpt)
            tgts_d = tgts.to(dev)
            mask = tgts_d.ne(-100)
            if not bool(mask.any()):
                return h.new_zeros((), dtype=torch.float32)
            lg_act = model.apply_softcap(model.head(h[mask]))
            return F.cross_entropy(lg_act.float(), tgts_d[mask], reduction="mean")

    @torch.no_grad()
    def _eval_res_no_grad() -> float:
        if not reservoir_batches:
            return 0.0
        tot = 0.0
        for i_r, t_r in reservoir_batches:
            tot += float(_loss_batch(i_r, t_r, ckpt=False).item())
        return tot / float(len(reservoir_batches))

    def _accum_res_loss_and_grads() -> tuple[float, list[Tensor]]:
        if not reservoir_batches:
            return 0.0, [torch.zeros_like(p, dtype=torch.float32) for p in params]
        n_res = float(len(reservoir_batches))
        loss_sum = 0.0
        grad_acc = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        for i_r, t_r in reservoir_batches:
            lr_i = _loss_batch(i_r, t_r, ckpt=grad_checkpoint)
            loss_sum += float(lr_i.detach().item())
            gs_i = torch.autograd.grad(lr_i.float(), params, allow_unused=True)
            for idx_g, g in enumerate(gs_i):
                if g is not None:
                    grad_acc[idx_g] = grad_acc[idx_g] + g.detach().float() / n_res
        return loss_sum / n_res, grad_acc

    try:
        model.eval()
        theta_old = {n: p.detach().clone() for n, p in active_named}
        fisher_acc = {n: torch.zeros_like(p.detach(), dtype=torch.float32) for n, p in active_named}
        if reservoir_batches:
            n_b = float(len(reservoir_batches))
            for i_r, t_r in reservoir_batches:
                lr_t = _loss_batch(i_r, t_r, ckpt=grad_checkpoint)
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
        acc_steps = 0
        for _ in range(max(1, epochs)):
            for i_n, t_n in new_batches:
                model.eval()
                lr_before, gr_l = _accum_res_loss_and_grads()

                l_new = _loss_batch(i_n, t_n, ckpt=grad_checkpoint).float()
                for n, p in active_named:
                    diff = p.float() - theta_old[n].to(dev).float()
                    l_new = (
                        l_new
                        + (0.5 / float(n_new_tok))
                        * (fisher_acc[n].to(dev).float() * diff * diff).sum()
                    )
                gn_raw = torch.autograd.grad(l_new, params, allow_unused=True)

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
                        lr_after = _eval_res_no_grad()
                    if math.isfinite(lr_after) and (not reservoir_batches or lr_after <= lr_before):
                        accepted = True
                        break
                    if bt < 6:
                        eta *= 0.5
                if accepted:
                    acc_steps += 1
                else:
                    with torch.no_grad():
                        for p, p0 in zip(params, theta_cur, strict=True):
                            p.copy_(p0)
                steps += 1

        return {
            "steps": float(steps),
            "accepted_steps": float(acc_steps),
            "reverted_steps": float(steps - acc_steps),
        }
    finally:
        for n, p in model.named_parameters():
            p.requires_grad_(orig_flags[n])


# ============================================================================
# 8. Exécution d'un bras & CLI
# ============================================================================
def _build_ptq_probe_batch_from_val(
    c0_val_tasks: Sequence[RealPyTask],
    tok: DeterministicCodeBPE,
    scale: RealPyScaleConfig,
    device: torch.device,
) -> Tensor:
    """Construit un lot `C0_val` (tenu à l'écart du train) pour la sonde PTQ."""
    max_prompt_toks = _max_prompt_tokens_for_scale(scale)
    fmt_prompt_budget = max(128, max_prompt_toks - 1)
    seqs: list[tuple[list[int], int]] = []
    for t in c0_val_tasks[: min(len(c0_val_tasks), 8)]:
        ev = evaluate_public_fast(t.initial_files, {PUBLIC_TEST_PATH: t.public_test_code})
        summary = (
            f"pass={ev.passed}/{ev.total} health={ev.health:.1f} "
            f"d={ev.d_out:.2f} err={ev.error_kind}"
        )
        p_txt = _format_offline_tool_prompt(
            t,
            t.initial_files,
            summary,
            ev.traceback_short,
            tok,
            fmt_prompt_budget,
            include_sources=True,
            history_tail=("run_pytest(private=False)",),
        )
        sample = MultiTurnSample(
            prompt_text=p_txt,
            target_text=t.gold_patches[0],
            repo_name=t.repo_name,
            task_id=t.task_id,
            task_type=t.task_type,
        )
        seqs.append(
            _encode_sample_pair(sample, tok, scale.max_seq_len, max_prompt_tokens=max_prompt_toks)
        )
    inps, _ = _collate_encoded_pairs(seqs, device, pad_id=tok.pad_id)
    return inps


def run_realpy_arm(
    arm: str,
    scale: RealPyScaleConfig,
    *,
    tok: DeterministicCodeBPE,
    c0_samples: Sequence[MultiTurnSample],
    c0_val_tasks: Sequence[RealPyTask],
    c1_tasks: Sequence[RealPyTask],
    ood_tasks: Sequence[RealPyTask],
    seed: int,
    device: torch.device,
) -> dict[str, object]:
    """Exécute le protocole complet `C0 -> C1 (live S2) -> OOD_Test` pour un bras."""
    if arm not in ALL_ARMS:
        raise ValueError(f"Bras inconnu : {arm!r} (attendu parmi {ALL_ARMS})")
    torch.manual_seed(seed)
    random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_arm0 = time.perf_counter()
    model, n_params = build_realpy_arm_model(arm, scale, device)
    print(
        f"[{arm}] START scale={scale.mode} params={n_params:,} dev={device} "
        f"c0_epochs={scale.c0_epochs} r_eval={scale.r_eval}",
        flush=True,
    )
    c0_train_s, c0_loss, c0_l_ce, reservoir_batches = _train_c0_model(
        model, c0_samples, tok, scale, device, seed=seed
    )
    print(
        f"[{arm}] [C0_DONE] t={time.perf_counter() - t_arm0:.1f}s "
        f"c0_s={c0_train_s:.1f}s loss={c0_loss:.4f} l_ce={c0_l_ce:.4f}",
        flush=True,
    )

    t_val0 = time.perf_counter()
    c0_before = run_closed_loop_sandbox_phase(
        model,
        c0_val_tasks,
        tok,
        scale,
        device,
        certify_private=True,
        run_epistemic_checks=False,
        seed=seed + 100,
    )
    c0_val_before_s = time.perf_counter() - t_val0
    print(
        f"[{arm}] [C0_VAL_PRE] t={time.perf_counter() - t_arm0:.1f}s "
        f"pass={c0_before.pass_rate:.4f} dt={c0_val_before_s:.1f}s",
        flush=True,
    )

    t_c1 = time.perf_counter()
    c1_report = run_closed_loop_sandbox_phase(
        model,
        c1_tasks,
        tok,
        scale,
        device,
        certify_private=False,
        run_epistemic_checks=False,
        seed=seed + 200,
    )
    c1_s = round(time.perf_counter() - t_c1, 3)
    print(
        f"[{arm}] [C1_DONE] t={time.perf_counter() - t_arm0:.1f}s "
        f"pass={c1_report.pass_rate:.4f} solved_trajs={len(c1_report.solved_trajectories)} "
        f"dt={c1_s:.1f}s",
        flush=True,
    )

    s2_wall_s = 0.0
    s2_accepted = 0
    s2_reverted = 0
    if arm != "T2_frozen_realpy":
        s2_batches = _build_s2_batches_from_c1_trajs(
            c1_report.solved_trajectories, tok, scale, device
        )
        t_s2 = time.perf_counter()
        if isinstance(model, MetaKleinV4AgentLM):
            cons = SelectiveS2FisherConsolidator(model, use_bf16=scale.use_bf16)
            s2_stats = cons.consolidate(
                s2_batches, reservoir_batches, epochs=scale.s2_epochs, r_steps=scale.r_eval
            )
            steps_tot = int(s2_stats.get("steps", 0.0))
            s2_accepted = int(s2_stats.get("accepted_steps", 0.0))
            s2_reverted = max(0, steps_tot - s2_accepted)
        else:
            assert isinstance(model, ModdedNanoGPTCore)
            s2_stats = _consolidate_t5_matched_s2(
                model,
                s2_batches,
                reservoir_batches,
                epochs=scale.s2_epochs,
                use_bf16=scale.use_bf16,
                grad_checkpoint=(scale.max_seq_len >= 2048),
            )
            s2_accepted = int(s2_stats.get("accepted_steps", 0.0))
            s2_reverted = int(s2_stats.get("reverted_steps", 0.0))
        s2_wall_s = round(time.perf_counter() - t_s2, 3)
    print(
        f"[{arm}] [S2_DONE] t={time.perf_counter() - t_arm0:.1f}s "
        f"s2_s={s2_wall_s:.1f}s accepted={s2_accepted} reverted={s2_reverted}",
        flush=True,
    )

    t_val1 = time.perf_counter()
    c0_after = run_closed_loop_sandbox_phase(
        model,
        c0_val_tasks,
        tok,
        scale,
        device,
        certify_private=True,
        run_epistemic_checks=False,
        seed=seed + 300,
    )
    c0_val_after_s = time.perf_counter() - t_val1
    c0_val_s = round(c0_val_before_s + c0_val_after_s, 3)
    print(
        f"[{arm}] [C0_VAL_POST] t={time.perf_counter() - t_arm0:.1f}s "
        f"pass={c0_after.pass_rate:.4f} bwt={c0_after.pass_rate - c0_before.pass_rate:+.4f} "
        f"dt={c0_val_after_s:.1f}s",
        flush=True,
    )

    t_ood = time.perf_counter()
    ood_report = run_closed_loop_sandbox_phase(
        model,
        ood_tasks,
        tok,
        scale,
        device,
        certify_private=True,
        run_epistemic_checks=True,
        seed=seed + 400,
    )
    ood_s = round(time.perf_counter() - t_ood, 3)
    print(
        f"[{arm}] [OOD_DONE] t={time.perf_counter() - t_arm0:.1f}s "
        f"ood={ood_report.pass_rate:.4f} (1b={ood_report.pass_1bug:.4f} "
        f"2b={ood_report.pass_2bug:.4f} 3b={ood_report.pass_3bug:.4f}) "
        f"t2={ood_report.type2_acc:.4f} t3_p6={ood_report.type3_p6_acc:.4f} dt={ood_s:.1f}s",
        flush=True,
    )

    probe_inps = _build_ptq_probe_batch_from_val(c0_val_tasks, tok, scale, device)
    raw_ptq = eval_lowbit_quantization_probe(model, probe_inps, pad_id=tok.pad_id)
    ptq_probe: dict[str, object] = {
        **raw_ptq,
        "crest": raw_ptq.get("max_crest_factor", 0.0),
        "kurtosis": raw_ptq.get("max_excess_kurtosis", 0.0),
    }

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else 0.0
    )

    bwt_pytest = c0_after.pass_rate - c0_before.pass_rate
    return {
        "arm": arm,
        "mode": scale.mode,
        "seed": seed,
        "n_params": n_params,
        "c0_wall_s": c0_train_s,
        "c0_train_s": c0_train_s,
        "c0_val_s": c0_val_s,
        "c1_s": c1_s,
        "ood_s": ood_s,
        "peak_vram_mb": peak_vram_mb,
        "c0_loss_final": c0_loss,
        "c0_l_ce_final": c0_l_ce,
        "c0_val_pass_before_s2": round(c0_before.pass_rate, 4),
        "c0_val_pass_after_s2": round(c0_after.pass_rate, 4),
        "bwt_pytest": round(bwt_pytest, 4),
        "c1_online_pass_rate": round(c1_report.pass_rate, 4),
        "s2_wall_s": s2_wall_s,
        "s2_accepted_steps": s2_accepted,
        "s2_reverted_steps": s2_reverted,
        "ood_pass_1bug": round(ood_report.pass_1bug, 4),
        "ood_pass_2bug": round(ood_report.pass_2bug, 4),
        "ood_pass_3bug": round(ood_report.pass_3bug, 4),
        "ood_pass_overall": round(ood_report.pass_rate, 4),
        "type2_ask_spec_acc": round(ood_report.type2_acc, 4),
        "type2_private_pass": round(ood_report.type2_private_pass, 4),
        "type2_ask_spec_called": round(ood_report.type2_ask_spec_called, 4),
        "type3_p6_abstain_acc": round(ood_report.type3_p6_acc, 4),
        "p6_model_abstain_type3": round(ood_report.p6_model_abstain_type3, 4),
        "p6_cert_type3": round(ood_report.p6_cert_type3, 4),
        "p6_false_abstain_non_type3": round(ood_report.p6_false_abstain_non_type3, 4),
        "kraft_violations": ood_report.kraft_violations,
        "evoi_violations": ood_report.evoi_violations,
        "ext_calls_per_ep": round(ood_report.ext_calls_per_ep, 4),
        "mean_tool_calls_per_ep": round(ood_report.mean_tool_calls_per_ep, 3),
        "wall_ms_per_ep": round(ood_report.wall_ms_per_ep, 3),
        "ptq_probe": ptq_probe,
        "example_good": ood_report.example_good,
        "example_bad": ood_report.example_bad,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée CLI `RealPyToolBench-v1`."""
    parser = argparse.ArgumentParser(description="Banc GPU RealPyToolBench-v1 (N4)")
    parser.add_argument(
        "--arms",
        type=str,
        default=",".join(ALL_ARMS),
        help="Liste de bras séparés par virgules",
    )
    parser.add_argument(
        "--scale",
        choices=("cpu", "smoke-cpu", "gpu"),
        default="gpu",
        help="Échelle d'exécution (cpu ou gpu)",
    )
    parser.add_argument("--smoke-cpu", action="store_true", help="Raccourci pour --scale cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args(list(argv) if argv is not None else None)

    mode = "smoke-cpu" if args.smoke_cpu else args.scale
    scale = get_scale_config_realpy(mode)
    dev = (
        torch.device("cpu")
        if scale.mode == "smoke-cpu"
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        if arm not in ALL_ARMS:
            raise ValueError(f"Bras inconnu : {arm!r} (attendu parmi {ALL_ARMS})")

    tok, c0_samples, _c0_train, c0_val = build_c0_corpus_and_tokenizer(scale, args.seed)
    c1_tasks = build_realpy_split("C1", seed=args.seed + 5000, count=scale.c1_episodes, verify=True)
    ood_tasks = build_balanced_ood_tasks(scale, args.seed)

    arms_results: dict[str, dict[str, object]] = {}
    for arm in arms:
        res = run_realpy_arm(
            arm,
            scale,
            tok=tok,
            c0_samples=c0_samples,
            c0_val_tasks=c0_val,
            c1_tasks=c1_tasks,
            ood_tasks=ood_tasks,
            seed=args.seed,
            device=dev,
        )
        arms_results[arm] = res
        print(
            f"[{arm}] n_params={res['n_params']:,} "
            f"c1={res['c1_online_pass_rate']} bwt={res['bwt_pytest']} "
            f"ood={res['ood_pass_overall']} (1b={res['ood_pass_1bug']} "
            f"2b={res['ood_pass_2bug']} 3b={res['ood_pass_3bug']}) "
            f"t2={res['type2_ask_spec_acc']} t3_p6={res['type3_p6_abstain_acc']}",
            flush=True,
        )

    param_parity: dict[str, object] = {}
    if "T3_v4_realpy" in arms_results and "T5_gpt_realpy" in arms_results:
        raw_p3 = arms_results["T3_v4_realpy"]["n_params"]
        raw_p5 = arms_results["T5_gpt_realpy"]["n_params"]
        if isinstance(raw_p3, int) and isinstance(raw_p5, int):
            rel_diff = abs(raw_p3 - raw_p5) / float(max(1, raw_p3)) * 100.0
            param_parity = {
                "T3_v4_realpy": raw_p3,
                "T5_gpt_realpy": raw_p5,
                "rel_diff_pct": round(rel_diff, 4),
            }

    payload: dict[str, object] = {
        "benchmark": "RealPyToolBench-v1",
        "mode": scale.mode,
        "seed": args.seed,
        "tokenizer": {
            "vocab_size": tok.vocab_size,
            "fit_repos": list(tok.fit_repos),
            "fit_fingerprint": tok.fit_fingerprint,
            "c0_samples": len(c0_samples),
        },
        "param_parity": param_parity,
        "arms": arms_results,
    }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
