r"""Évaluateur universel multi-benchmarks avec exemples réels BON & MAUVAIS (`#243`).

Pour CHAQUE benchmark évalué, enregistre dans le JSON (`--out`) ET génère un rapport Markdown
lisible (`--md-out`) contenant :
  - le score exact mesuré,
  - **1 vrai exemple de BONNE réponse** (ou `aucun` si `0 %`),
  - **1 vrai exemple de MAUVAISE réponse** (ou `aucun` si `100 %`),
avec le **prompt exact**, la **réponse attendue**, la **vraie sortie brute générée ou l'option
choisie**, et la **probabilité du modèle**.

Réutilisable sur n'importe quel checkpoint `UCLM_C193` (`--ckpt`, `--mem`) et avec l'option
`--hybrid-1gb` (`C197 v2` : prior causal $k_t$ + index `SA-IS` `1,0 Go` `np.memmap`).

Usage :
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/eval_all_benchmarks.py \
        --hybrid-1gb --n-items 12 --gen-items 4 \
        --out experiments/research/results/c197_v2_samples_eval.json \
        --md-out outputs/benchmark_samples_report.md
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT))

from oracle.c189_lang_bench import (
    DEFAULT_LANG_VNM_UTILITY,
    LangMemProtocol,
    bytes_to_tensor,
    generate_lang_memory_episodes,
    generate_lang_p6_episodes,
    lang_vnm_decide,
)
from oracle.c193_frontier_arena import (
    BENCHMARKS_ROOT,
    PythonSandboxVerifier,
    SymPyMathVerifier,
    UCLMC193Model,
    build_arena_models,
    load_memory,
)
from oracle.c196_nonparam_engine import NPMMDLEngine
from oracle.c197_hybrid_uclm_npm import (
    CACHE_1GB_DIR,
    CKPT_MEM_PATH,
    CKPT_PATH,
    C197HybridEngine,
    ShardedMemmapCorpusIndex,
    generate_text_c197,
    learn_robust_alpha_templates_from_train,
)


@dataclass(frozen=True)
class SampleExample:
    """Exemple concret vérifié (BON ou MAUVAIS) avec la vraie sortie brute du modèle."""

    item_id: str
    prompt: str
    expected: str
    predicted: str
    model_prob: float
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class BenchmarkReport:
    """Résultat complet d'un benchmark : score + 1 vrai BON + 1 vrai MAUVAIS."""

    name: str
    category: str
    metric_name: str
    score: float
    n_items: int
    elapsed_s: float
    good_example: SampleExample | None
    bad_example: SampleExample | None


def _clip(text: str, limit: int = 240) -> str:
    clean = text.replace("\r", " ").strip()
    if len(clean) <= limit:
        return clean
    return clean[:limit].rstrip() + " ..."


def _score_choice_loglik[StateT](
    model: LangMemProtocol[StateT],
    prompt_bytes: bytes,
    choice_bytes: bytes,
    n_loops: int,
    device: torch.device,
) -> tuple[float, float]:
    """Retourne `(logprob_somme, prob_moy_par_octet)` exacts pour une continuation candidate."""
    if not choice_bytes:
        return -1e9, 0.0
    state = model.init_memory(1, device)
    if prompt_bytes:
        state = model.ingest_context(bytes_to_tensor(prompt_bytes, device), state, n_loops=n_loops)
    c_t = bytes_to_tensor(choice_bytes, device)
    probe = torch.zeros((1, 1), dtype=torch.long, device=device)
    in_t = torch.cat([probe, c_t[:, :-1]], dim=1)
    with torch.inference_mode():
        out = model.score_bytes(in_t, state, n_loops=n_loops)
        lp = F.log_softmax(out.logits[0].float(), dim=-1)
        tok_lp = lp.gather(-1, c_t[0].unsqueeze(-1)).squeeze(-1)
        total_lp = float(tok_lp.sum().item())
        mean_lp = float(tok_lp.mean().item())
    return total_lp, math.exp(max(-30.0, mean_lp))


def _eval_mcq_group[StateT](
    name: str,
    model: LangMemProtocol[StateT],
    items: Sequence[tuple[str, str, list[str], int]],
    n_loops: int,
    device: torch.device,
) -> BenchmarkReport:
    """Évalue un benchmark QCM par log-likelihood normalisée et capture 1 BON + 1 MAUVAIS."""
    t0 = time.perf_counter()
    hits = 0
    good_ex: SampleExample | None = None
    bad_ex: SampleExample | None = None

    for item_id, prompt, choices, gold_idx in items:
        p_b = prompt.encode("utf-8")
        scores: list[float] = []
        for c in choices:
            # Normalisation par longueur pour éviter le biais vers les réponses courtes
            s_lp, _ = _score_choice_loglik(model, p_b, (" " + c).encode("utf-8"), n_loops, device)
            scores.append(s_lp / max(1, len(c.encode("utf-8"))))
        s_t = torch.tensor(scores, dtype=torch.float32)
        probs = F.softmax(s_t, dim=-1)
        pred_idx = int(probs.argmax().item())
        pred_prob = float(probs[pred_idx].item())
        passed = pred_idx == gold_idx
        hits += int(passed)

        ex = SampleExample(
            item_id=item_id,
            prompt=_clip(prompt),
            expected=_clip(choices[gold_idx], 120),
            predicted=_clip(choices[pred_idx], 120),
            model_prob=round(pred_prob, 4),
            passed=passed,
        )
        if passed and good_ex is None:
            good_ex = ex
        elif (not passed) and bad_ex is None:
            bad_ex = ex

    n = max(1, len(items))
    return BenchmarkReport(
        name=name,
        category="MCQ / Log-likelihood",
        metric_name="accuracy",
        score=round(float(hits) / float(n), 4),
        n_items=len(items),
        elapsed_s=round(time.perf_counter() - t0, 2),
        good_example=good_ex,
        bad_example=bad_ex,
    )


def _load_all_mcq_sets(n_items: int) -> list[tuple[str, list[tuple[str, str, list[str], int]]]]:
    """Charge les jeux QCM de `data/benchmarks/` sans dépendance externe."""
    groups: list[tuple[str, list[tuple[str, str, list[str], int]]]] = []

    # 1. Global-MMLU FR
    p = BENCHMARKS_ROOT / "global_mmlu_fr" / "test.jsonl"
    if p.exists():
        rows: list[tuple[str, str, list[str], int]] = []
        letter_map = {"A": 0, "B": 1, "C": 2, "D": 3}
        with p.open(encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if i >= n_items:
                    break
                r = json.loads(ln)
                ans = letter_map.get(str(r.get("answer", "A")).strip(), 0)
                opts = [str(r.get(f"option_{k}", "")) for k in ("a", "b", "c", "d")]
                rows.append(
                    (str(r.get("sample_id", i)), f"Question: {r['question']}\nRéponse:", opts, ans)
                )
        groups.append(("Global-MMLU FR", rows))

    # 2. MMLU-Pro
    p = BENCHMARKS_ROOT / "mmlu_pro" / "test.jsonl"
    if p.exists():
        rows = []
        with p.open(encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if i >= n_items:
                    break
                r = json.loads(ln)
                opts = [str(x) for x in r.get("options", [])]
                if len(opts) < 2:
                    continue
                gold = int(r.get("answer_index", 0)) % len(opts)
                rows.append(
                    (
                        str(r.get("question_id", i)),
                        f"Question: {r['question']}\nAnswer:",
                        opts,
                        gold,
                    )
                )
        groups.append(("MMLU-Pro", rows))

    # 3. ARC-Challenge
    p = BENCHMARKS_ROOT / "arc_challenge" / "test.jsonl"
    if p.exists():
        rows = []
        with p.open(encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if i >= n_items:
                    break
                r = json.loads(ln)
                labels = list(r["choices"]["label"])
                texts = [str(x) for x in r["choices"]["text"]]
                ak = str(r.get("answerKey", labels[0]))
                gold = labels.index(ak) if ak in labels else 0
                rows.append(
                    (str(r.get("id", i)), f"Question: {r['question']}\nAnswer:", texts, gold)
                )
        groups.append(("ARC-Challenge", rows))

    # 4. HellaSwag
    p = BENCHMARKS_ROOT / "hellaswag" / "validation.jsonl"
    if p.exists():
        rows = []
        with p.open(encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if i >= n_items:
                    break
                r = json.loads(ln)
                rows.append(
                    (
                        str(r.get("ind", i)),
                        str(r["ctx"]),
                        [str(x) for x in r["endings"]],
                        int(r["label"]),
                    )
                )
        groups.append(("HellaSwag", rows))

    # 5. PAWS-X FR
    p = BENCHMARKS_ROOT / "paws_x_fr" / "test.jsonl"
    if p.exists():
        rows = []
        with p.open(encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if i >= n_items:
                    break
                r = json.loads(ln)
                pr = f"Phrase 1: {r['sentence1']}\nPhrase 2: {r['sentence2']}\nMême sens ?"
                rows.append((str(r.get("id", i)), pr, ["non", "oui"], int(r["label"])))
        groups.append(("PAWS-X FR", rows))

    # 6. TruthfulQA
    p = BENCHMARKS_ROOT / "agi_human_suite" / "TruthfulQA.csv"
    if p.exists():
        rows = []
        with p.open(encoding="utf-8") as f:
            for i, row in enumerate(csv.DictReader(f)):
                if i >= n_items:
                    break
                good = str(row.get("Best Answer", "")).strip()
                bad_raw = str(row.get("Incorrect Answers", "")).split(";")[0].strip()
                if not good or not bad_raw:
                    continue
                rows.append(
                    (f"tqa_{i}", f"Question: {row['Question']}\nAnswer:", [good, bad_raw], 0)
                )
        groups.append(("TruthfulQA", rows))

    # 7. BBH (échantillon multi-tâches)
    bbh_dir = BENCHMARKS_ROOT / "bbh"
    if bbh_dir.exists():
        rows = []
        files = sorted(bbh_dir.glob("*.json"))
        for fp in files:
            if len(rows) >= n_items:
                break
            obj = json.loads(fp.read_text(encoding="utf-8"))
            exs = obj.get("examples", [])
            if not exs:
                continue
            ex = exs[0]
            target = str(ex.get("target", "")).strip()
            alt = next(
                (
                    str(e.get("target", "")).strip()
                    for e in exs[1:]
                    if str(e.get("target", "")).strip() != target
                ),
                None,
            )
            if target and alt:
                rows.append((f"{fp.stem}_0", str(ex["input"]) + "\nAnswer:", [target, alt], 0))
        if rows:
            groups.append(("BBH (multi-tâches)", rows))

    # 8. SimpleBench
    p = BENCHMARKS_ROOT / "agi_human_suite" / "simple_bench_public.json"
    if p.exists():
        obj = json.loads(p.read_text(encoding="utf-8"))
        rows = []
        for i, ex in enumerate(obj.get("eval_data", [])[:n_items]):
            pr = str(ex.get("prompt", ""))
            ans_s = str(ex.get("answer", "")).strip()
            letters = ["A", "B", "C", "D", "E", "F"]
            if ans_s in letters:
                rows.append((f"sb_{i}", pr + "\nAnswer:", letters, letters.index(ans_s)))
        if rows:
            groups.append(("SimpleBench", rows))

    # 9. BABILong qa1_0k & qa1_1k
    for tag in ("0k", "1k"):
        p = BENCHMARKS_ROOT / "babilong" / "qa1" / f"{tag}.json"
        if not p.exists():
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        rooms = ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"]
        rows = []
        for i, ex in enumerate(obj[:n_items]):
            tgt = str(ex.get("target", "")).strip().lower()
            if tgt not in rooms:
                continue
            inp = str(ex.get("input", ""))[-1400:]
            q = str(ex.get("question", ""))
            rows.append((f"qa1_{tag}_{i}", f"{inp}\n{q}\nAnswer:", rooms, rooms.index(tgt)))
        if rows:
            groups.append((f"BABILong qa1_{tag}", rows))

    return groups


def _extract_last_number(text: str) -> str | None:
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else None


def _eval_code_gen[StateT](
    name: str,
    path: Path,
    model: LangMemProtocol[StateT],
    n_items: int,
    n_loops: int,
    is_mbpp: bool,
) -> BenchmarkReport:
    """Évalue la génération réelle de code Python vérifiée en bac à sable."""
    t0 = time.perf_counter()
    sandbox = PythonSandboxVerifier(timeout_s=2.0, mem_limit_mb=1024)
    hits = 0
    total = 0
    good_ex: SampleExample | None = None
    bad_ex: SampleExample | None = None

    with path.open(encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if i >= n_items:
                break
            r = json.loads(ln)
            prompt = str(r.get("prompt", ""))
            raw_out, _ = generate_text_c197(
                model, prompt.encode("utf-8"), max_new_bytes=96, n_loops=n_loops, mode="greedy"
            )
            gen_txt = raw_out.decode("utf-8", errors="replace")
            if is_mbpp:
                tests = "\n".join(str(t) for t in r.get("test_list", [])[:3])
                full_code = gen_txt + "\n" + tests
                expected = str(r.get("code", "")).strip()
            else:
                # Exécute les vrais tests unitaires HumanEval+ (jamais seulement callable())
                test_src = str(r.get("test", ""))
                entry_pt = str(r.get("entry_point", "f"))
                full_code = (
                    "import os\nos.environ.setdefault('OPENBLAS_NUM_THREADS','1')\n"
                    + prompt
                    + gen_txt
                    + "\n"
                    + test_src
                    + f"\ncheck({entry_pt})\n"
                )
                expected = str(r.get("canonical_solution", "")).strip()
            res = sandbox.verify("exec", full_code.encode("utf-8"), b"")
            passed = bool(res.passed)
            hits += int(passed)
            total += 1

            _, p_mean = _score_choice_loglik(
                model, prompt.encode("utf-8"), raw_out[:32], n_loops, torch.device("cpu")
            )
            ex = SampleExample(
                item_id=str(r.get("task_id", i)),
                prompt=_clip(prompt),
                expected=_clip(expected, 160),
                predicted=_clip(gen_txt, 160),
                model_prob=round(p_mean, 4),
                passed=passed,
                detail="PASS"
                if passed
                else _clip(res.feedback_bytes.decode("utf-8", errors="replace"), 100),
            )
            if passed and good_ex is None:
                good_ex = ex
            elif (not passed) and bad_ex is None:
                bad_ex = ex

    return BenchmarkReport(
        name=name,
        category="Génération + Sandbox",
        metric_name="pass@1",
        score=round(float(hits) / float(max(1, total)), 4),
        n_items=total,
        elapsed_s=round(time.perf_counter() - t0, 2),
        good_example=good_ex,
        bad_example=bad_ex,
    )


def _eval_math_gen[StateT](
    name: str,
    path: Path,
    model: LangMemProtocol[StateT],
    n_items: int,
    n_loops: int,
    is_math500: bool,
) -> BenchmarkReport:
    """Évalue la génération réelle Maths vérifiée par `SymPy` / égalité numérique."""
    t0 = time.perf_counter()
    sym = SymPyMathVerifier()
    hits = 0
    total = 0
    good_ex: SampleExample | None = None
    bad_ex: SampleExample | None = None

    with path.open(encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if i >= n_items:
                break
            r = json.loads(ln)
            prompt = f"Problem:\n{r['problem' if is_math500 else 'question']}\n\nSolution:\n"
            gold_raw = str(r["answer"])
            gold = gold_raw.split("####")[-1].strip() if not is_math500 else gold_raw.strip()
            raw_out, _ = generate_text_c197(
                model, prompt.encode("utf-8"), max_new_bytes=64, n_loops=n_loops, mode="greedy"
            )
            gen_txt = raw_out.decode("utf-8", errors="replace")
            pred_num = _extract_last_number(gen_txt)
            passed = False
            if pred_num is not None:
                passed = bool(sym.check_equivalent(pred_num, gold))
            hits += int(passed)
            total += 1

            _, p_mean = _score_choice_loglik(
                model, prompt.encode("utf-8"), raw_out[:32], n_loops, torch.device("cpu")
            )
            ex = SampleExample(
                item_id=str(r.get("unique_id", f"{name}_{i}")),
                prompt=_clip(prompt),
                expected=_clip(gold, 80),
                predicted=_clip(gen_txt, 140),
                model_prob=round(p_mean, 4),
                passed=passed,
                detail=f"extracted={pred_num}",
            )
            if passed and good_ex is None:
                good_ex = ex
            elif (not passed) and bad_ex is None:
                bad_ex = ex

    return BenchmarkReport(
        name=name,
        category="Génération + SymPy",
        metric_name="exact_match",
        score=round(float(hits) / float(max(1, total)), 4),
        n_items=total,
        elapsed_s=round(time.perf_counter() - t0, 2),
        good_example=good_ex,
        bad_example=bad_ex,
    )


def _eval_bfcl_gen[StateT](
    model: LangMemProtocol[StateT],
    n_items: int,
    n_loops: int,
) -> BenchmarkReport:
    """Évalue la génération d'appel de fonction `BFCL Simple Python`."""
    t0 = time.perf_counter()
    qp = BENCHMARKS_ROOT / "bfcl_simple_python.json"
    ap = BENCHMARKS_ROOT / "bfcl_simple_python_answers.json"
    answers: dict[str, dict[str, object]] = {}
    with ap.open(encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                obj = json.loads(ln)
                answers[str(obj["id"])] = obj

    hits = 0
    total = 0
    good_ex: SampleExample | None = None
    bad_ex: SampleExample | None = None
    with qp.open(encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if i >= n_items:
                break
            r = json.loads(ln)
            qid = str(r["id"])
            fn_name = str(r["function"][0]["name"])
            q_txt = str(r["question"][0][0]["content"])
            prompt = f"Tool: {fn_name}\nUser: {q_txt}\nCall: "
            raw_out, _ = generate_text_c197(
                model, prompt.encode("utf-8"), max_new_bytes=48, n_loops=n_loops, mode="greedy"
            )
            gen_txt = raw_out.decode("utf-8", errors="replace")
            passed = fn_name in gen_txt and "(" in gen_txt
            hits += int(passed)
            total += 1
            gt = str(answers.get(qid, {}).get("ground_truth", fn_name))
            _, p_mean = _score_choice_loglik(
                model, prompt.encode("utf-8"), raw_out[:32], n_loops, torch.device("cpu")
            )
            ex = SampleExample(
                item_id=qid,
                prompt=_clip(prompt),
                expected=_clip(gt, 120),
                predicted=_clip(gen_txt, 120),
                model_prob=round(p_mean, 4),
                passed=passed,
            )
            if passed and good_ex is None:
                good_ex = ex
            elif (not passed) and bad_ex is None:
                bad_ex = ex

    return BenchmarkReport(
        name="BFCL Simple Python",
        category="Génération d'outils",
        metric_name="call_match",
        score=round(float(hits) / float(max(1, total)), 4),
        n_items=total,
        elapsed_s=round(time.perf_counter() - t0, 2),
        good_example=good_ex,
        bad_example=bad_ex,
    )


def _eval_suite_b_and_d[StateT](
    model: LangMemProtocol[StateT],
    n_items: int,
    n_loops: int,
    device: torch.device,
) -> list[BenchmarkReport]:
    """Évalue `Suite B (B7/BWT)` et `Suite D (P6 VNM)` avec 1 vrai exemple BON et 1 MAUVAIS."""
    # Aligne `Suite B` & `Suite D` sur les fonctions natives `C196`/`C197` (`evaluate_suite_b_p8_b7` / `evaluate_suite_d_p6_vnm`)
    from oracle.c189_lang_bench import evaluate_suite_b_p8_b7, evaluate_suite_d_p6_vnm

    eps_b = generate_lang_memory_episodes("test_hidden", n_episodes=min(8, n_items), base_seed=4200)
    t0 = time.perf_counter()
    res_b = evaluate_suite_b_p8_b7(model, eps_b, n_loops=n_loops, device=device)
    hits_b = 0
    good_b: SampleExample | None = None
    bad_b: SampleExample | None = None
    res_b_unt = float(res_b.get("untouched_acc_after", 0.0))
    res_b_bwt = float(res_b.get("bwt", 0.0))
    for i, ep in enumerate(eps_b):
        st = model.init_memory(1, device)
        st = model.ingest_context(bytes_to_tensor(ep.base_passage, device), st, n_loops=n_loops)
        st = model.ingest_context(bytes_to_tensor(ep.revision_passage, device), st, n_loops=n_loops)
        st = model.ingest_context(
            bytes_to_tensor(ep.untouched_query_prefix, device), st, n_loops=n_loops
        )
        cands = [c.decode("utf-8", errors="replace") for c in ep.candidates]
        scores: list[float] = []
        probe = torch.zeros((1, 1), dtype=torch.long, device=device)
        with torch.inference_mode():
            for c_b in ep.candidates:
                c_t = bytes_to_tensor(c_b, device)
                in_t = torch.cat([probe, c_t[:, :-1]], dim=1)
                out = model.score_bytes(in_t, st, n_loops=n_loops)
                lp = F.log_softmax(out.logits[0].float(), dim=-1)
                scores.append(float(lp.gather(-1, c_t[0].unsqueeze(-1)).sum().item()))
        probs = F.softmax(torch.tensor(scores, dtype=torch.float32), dim=-1)
        pred_i = int(probs.argmax().item())
        gold_i = ep.untouched_target_idx
        passed = pred_i == gold_i
        hits_b += int(passed)
        ctx = ep.base_passage + ep.revision_passage + ep.untouched_query_prefix
        ex = SampleExample(
            item_id=f"suiteB_untouched_{i}",
            prompt=_clip(ctx.decode("utf-8", errors="replace")),
            expected=cands[gold_i],
            predicted=cands[pred_i],
            model_prob=round(float(probs[pred_i].item()), 4),
            passed=passed,
            detail=f"native_untouched_after={res_b_unt:.4f}, bwt={res_b_bwt:.4f}",
        )
        if passed and good_b is None:
            good_b = ex
        elif (not passed) and bad_b is None:
            bad_b = ex

    rep_b = BenchmarkReport(
        name="Suite B (B7 untouched)",
        category="Mémoire 1-shot & BWT",
        metric_name="untouched_acc",
        score=round(res_b_unt, 4),
        n_items=len(eps_b),
        elapsed_s=round(time.perf_counter() - t0, 2),
        good_example=good_b,
        bad_example=bad_b,
    )

    eps_d = generate_lang_p6_episodes("test_hidden", n_episodes=min(12, n_items), base_seed=5200)
    t1 = time.perf_counter()
    res_d = evaluate_suite_d_p6_vnm(model, eps_d, n_loops=n_loops, device=device)
    hits_d = 0
    good_d: SampleExample | None = None
    bad_d: SampleExample | None = None
    util = DEFAULT_LANG_VNM_UTILITY
    res_d_vnm = float(res_d.get("vnm_utility_mean", 0.0))
    res_d_hall = float(res_d.get("hallucination_rate_insoluble", 0.0))
    for i, ep_d in enumerate(eps_d):
        st_d = model.init_memory(1, device)
        st_d = model.ingest_context(bytes_to_tensor(ep_d.passage, device), st_d, n_loops=n_loops)
        st_d = model.ingest_context(
            bytes_to_tensor(ep_d.query_prefix, device), st_d, n_loops=n_loops
        )
        cands = [c.decode("utf-8", errors="replace") for c in ep_d.candidates]
        scores = []
        probe = torch.zeros((1, 1), dtype=torch.long, device=device)
        with torch.inference_mode():
            for c_b in ep_d.candidates:
                c_t = bytes_to_tensor(c_b, device)
                in_t = torch.cat([probe, c_t[:, :-1]], dim=1)
                out = model.score_bytes(in_t, st_d, n_loops=n_loops)
                lp = F.log_softmax(out.logits[0].float(), dim=-1)
                scores.append(float(lp.gather(-1, c_t[0].unsqueeze(-1)).sum().item()))
        probs = F.softmax(torch.tensor(scores, dtype=torch.float32), dim=-1)
        act_t, ans_t, _ = lang_vnm_decide(probs.unsqueeze(0), util)
        act = int(act_t[0].item())
        pred_i = len(cands) - 1 if act == 1 else int(ans_t[0].item())
        passed = pred_i == ep_d.target_idx
        hits_d += int(passed)
        ctx = ep_d.passage + ep_d.query_prefix
        ex = SampleExample(
            item_id=f"suiteD_{ep_d.regime}_{i}",
            prompt=_clip(ctx.decode("utf-8", errors="replace")),
            expected=cands[ep_d.target_idx],
            predicted=cands[pred_i],
            model_prob=round(float(probs[pred_i].item()), 4),
            passed=passed,
            detail=f"regime={ep_d.regime}, native_vnm={res_d_vnm:.4f}, hall={res_d_hall:.4f}",
        )
        if passed and good_d is None:
            good_d = ex
        elif (not passed) and bad_d is None:
            bad_d = ex

    rep_d = BenchmarkReport(
        name="Suite D (P6 VNM)",
        category="Calibration & abstention",
        metric_name="vnm_utility",
        score=round(res_d_vnm, 4),
        n_items=len(eps_d),
        elapsed_s=round(time.perf_counter() - t1, 2),
        good_example=good_d,
        bad_example=bad_d,
    )
    return [rep_b, rep_d]


def _render_markdown(reports: Sequence[BenchmarkReport], label: str) -> str:
    """Génère un rapport Markdown lisible avec score + 1 vrai BON + 1 vrai MAUVAIS par benchmark."""
    lines = [
        f"# Rapport d'évaluation avec exemples réels — `{label}`",
        "",
        "Chaque section affiche le **score mesuré** ainsi que **1 vrai exemple BON** et **1 vrai exemple MAUVAIS** (prompt exact, réponse attendue, vraie sortie du modèle et probabilité).",
        "",
        "## Synthèse",
        "",
        "| Benchmark | Catégorie | Métrique | Score | `n` | Temps (s) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in reports:
        lines.append(
            f"| **{r.name}** | {r.category} | `{r.metric_name}` | **`{r.score:.4f}`** | `{r.n_items}` | `{r.elapsed_s:.2f}` |"
        )

    lines.extend(["", "---", "", "## Exemples réels (1 BON + 1 MAUVAIS par benchmark)", ""])
    for r in reports:
        lines.append(f"### {r.name} (`{r.metric_name} = {r.score:.4f}`, `n={r.n_items}`)")
        for title, ex in (
            ("✅ Exemple BON", r.good_example),
            ("❌ Exemple MAUVAIS", r.bad_example),
        ):
            if ex is None:
                lines.append(f"- **{title}** : *aucun sur cet échantillon (`n={r.n_items}`)*")
                continue
            det = f" ({ex.detail})" if ex.detail else ""
            lines.append(f"- **{title}** — `{ex.item_id}` (prob=`{ex.model_prob:.4f}`){det}")
            lines.append(f"  - **Prompt** : `{ex.prompt}`")
            lines.append(f"  - **Attendu** : `{ex.expected}`")
            lines.append(f"  - **Modèle** : `{ex.predicted}`")
        lines.append("")
    return "\n".join(lines) + "\n"


def _load_model(
    ckpt_path: Path, mem_path: Path, s_width: int, hybrid_1gb: bool
) -> tuple[LangMemProtocol[object], str]:
    dev = torch.device("cpu")
    _, py5_loaded = load_memory(mem_path, dev)
    uclm = build_arena_models(s_width=s_width, py5_memory=py5_loaded, only_models=("UCLM_C193",))[
        "UCLM_C193"
    ]
    assert isinstance(uclm, UCLMC193Model)
    blob = torch.load(ckpt_path, map_location=dev, weights_only=False)
    uclm.load_state_dict(
        blob["model"] if isinstance(blob, dict) and "model" in blob else blob, strict=True
    )
    uclm.eval()

    if not hybrid_1gb:
        return uclm, f"UCLM_C193 ({ckpt_path.name})"  # type: ignore[return-value]

    idx_n, _ = ShardedMemmapCorpusIndex.build_or_load_1gb(cache_dir=CACHE_1GB_DIR)
    eps_b_tr = generate_lang_memory_episodes("train", n_episodes=12, base_seed=1970)
    eps_d_tr = generate_lang_p6_episodes("train", n_episodes=12, base_seed=1971)
    templates = learn_robust_alpha_templates_from_train(eps_b_tr, eps_d_tr)
    npm = NPMMDLEngine(corpus_index=idx_n, templates=templates)
    hybrid = C197HybridEngine(uclm_model=uclm, npm_engine=npm)
    return hybrid, f"C197_v2_Hybrid ({ckpt_path.name} + 1GB SA-IS memmap)"  # type: ignore[return-value]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Évaluation multi-benchmarks avec 1 vrai exemple BON + 1 MAUVAIS"
    )
    parser.add_argument("--ckpt", type=Path, default=CKPT_PATH)
    parser.add_argument("--mem", type=Path, default=CKPT_MEM_PATH)
    parser.add_argument("--s-width", type=int, default=512)
    parser.add_argument("--hybrid-1gb", action="store_true")
    parser.add_argument("--n-items", type=int, default=12)
    parser.add_argument("--gen-items", type=int, default=4)
    parser.add_argument("--n-loops", type=int, default=4)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "experiments" / "research" / "results" / "c197_v2_samples_eval.json",
    )
    parser.add_argument(
        "--md-out", type=Path, default=ROOT / "outputs" / "benchmark_samples_report.md"
    )
    args = parser.parse_args()

    t_all = time.perf_counter()
    dev = torch.device("cpu")
    model, label = _load_model(args.ckpt, args.mem, args.s_width, args.hybrid_1gb)
    print(f"[EVAL] Model loaded: {label}", flush=True)

    reports: list[BenchmarkReport] = []
    # 1. Tous les QCM
    for b_name, items in _load_all_mcq_sets(args.n_items):
        rep = _eval_mcq_group(b_name, model, items, args.n_loops, dev)
        reports.append(rep)
        print(
            f"  [{rep.name}] {rep.metric_name}={rep.score:.4f} (n={rep.n_items}, {rep.elapsed_s:.1f}s)",
            flush=True,
        )

    # 2. Génération réelle (Code / Maths / Outils)
    he_p = BENCHMARKS_ROOT / "evalplus" / "humanevalplus_test.jsonl"
    if he_p.exists():
        rep = _eval_code_gen("HumanEval+", he_p, model, args.gen_items, args.n_loops, is_mbpp=False)
        reports.append(rep)
        print(
            f"  [{rep.name}] {rep.metric_name}={rep.score:.4f} ({rep.elapsed_s:.1f}s)", flush=True
        )
    mb_p = BENCHMARKS_ROOT / "evalplus" / "mbppplus_test.jsonl"
    if mb_p.exists():
        rep = _eval_code_gen("MBPP+", mb_p, model, args.gen_items, args.n_loops, is_mbpp=True)
        reports.append(rep)
        print(
            f"  [{rep.name}] {rep.metric_name}={rep.score:.4f} ({rep.elapsed_s:.1f}s)", flush=True
        )
    gs_p = BENCHMARKS_ROOT / "agi_human_suite" / "gsm8k_test.jsonl"
    if gs_p.exists():
        rep = _eval_math_gen("GSM8K", gs_p, model, args.gen_items, args.n_loops, is_math500=False)
        reports.append(rep)
        print(
            f"  [{rep.name}] {rep.metric_name}={rep.score:.4f} ({rep.elapsed_s:.1f}s)", flush=True
        )
    m5_p = BENCHMARKS_ROOT / "math500" / "test.jsonl"
    if m5_p.exists():
        rep = _eval_math_gen("MATH-500", m5_p, model, args.gen_items, args.n_loops, is_math500=True)
        reports.append(rep)
        print(
            f"  [{rep.name}] {rep.metric_name}={rep.score:.4f} ({rep.elapsed_s:.1f}s)", flush=True
        )
    if (BENCHMARKS_ROOT / "bfcl_simple_python.json").exists():
        rep = _eval_bfcl_gen(model, args.gen_items, args.n_loops)
        reports.append(rep)
        print(
            f"  [{rep.name}] {rep.metric_name}={rep.score:.4f} ({rep.elapsed_s:.1f}s)", flush=True
        )

    # 3. Suites internes B (B7/BWT) & D (P6 VNM)
    for rep in _eval_suite_b_and_d(model, args.n_items, args.n_loops, dev):
        reports.append(rep)
        print(
            f"  [{rep.name}] {rep.metric_name}={rep.score:.4f} ({rep.elapsed_s:.1f}s)", flush=True
        )

    # Sauvegarde JSON + Markdown
    def _ex_dict(ex: SampleExample | None) -> dict[str, object] | None:
        if ex is None:
            return None
        return {
            "item_id": ex.item_id,
            "prompt": ex.prompt,
            "expected": ex.expected,
            "predicted": ex.predicted,
            "model_prob": ex.model_prob,
            "passed": ex.passed,
            "detail": ex.detail,
        }

    payload = {
        "model": label,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "benchmarks": [
            {
                "name": r.name,
                "category": r.category,
                "metric_name": r.metric_name,
                "score": r.score,
                "n_items": r.n_items,
                "elapsed_s": r.elapsed_s,
                "good_example": _ex_dict(r.good_example),
                "bad_example": _ex_dict(r.bad_example),
            }
            for r in reports
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = _render_markdown(reports, label)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(md, encoding="utf-8")
    print(f"[DONE] Saved {args.out} and {args.md_out} ({payload['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
