"""Tests déterministes d'invariants pour `oracle/opencode_harness.py` (zéro mock)."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

from oracle.opencode_harness import (
    DEFAULT_TRACES_DIR,
    OpenCodeToolRuntime,
    PersistentOpenCodeAgent,
    _build_hermetic_eval_tasks,
    convert_agent_traces_to_opencode,
    evaluate_opencode_agent_suite,
    export_opencode_provider_config,
    run_opencode_harness_n0,
)


def test_convert_real_traces_removes_external_verifier() -> None:
    """La conversion des traces réelles supprime `[VERIFIED PASS]` et produit des balises OpenCode valides."""
    traces, stats = convert_agent_traces_to_opencode(DEFAULT_TRACES_DIR, max_traces=30, seed=42)
    assert len(traces) == 30
    assert stats["verified_pass_leaks"] == 0
    assert stats["abstain_p6_traces"] >= 1
    for tr in traces:
        assert "[VERIFIED PASS]" not in tr
        assert "<goal>" in tr and "</goal>" in tr
        assert "<tool_call>" in tr and "</tool_call>" in tr
        assert ("<done>" in tr) or ("<abstain>" in tr)


def test_sandbox_runtime_tools_and_confinement() -> None:
    """Le bac à sable autorise les outils réels dans `workspace_dir` et bloque toute évasion."""
    with tempfile.TemporaryDirectory(prefix="oc_test_rt_") as tmp_str:
        rt = OpenCodeToolRuntime(Path(tmp_str))
        st_w, _ = rt.execute("write", {"filePath": "sub/data.txt", "content": "VAL=123\n"})
        assert st_w == "ok"
        st_r, out_r = rt.execute("read", {"filePath": "sub/data.txt"})
        assert st_r == "ok" and "VAL=123" in out_r
        st_g, out_g = rt.execute("grep", {"pattern": "VAL=\\d+"})
        assert st_g == "ok" and "sub/data.txt:1" in out_g
        st_gl, out_gl = rt.execute("glob", {"pattern": "**/*.txt"})
        assert st_gl == "ok" and "sub/data.txt" in out_gl
        st_m1, _ = rt.execute("memory_write", {"key": "k1", "value": "v1"})
        st_m2, out_m2 = rt.execute("memory_read", {"key": "k1"})
        assert st_m1 == "ok" and st_m2 == "ok" and out_m2 == "v1"

        # Blocage d'évasion de chemin, symlinks externes, et commandes dangereuses.
        st_esc, _ = rt.execute("read", {"filePath": "../etc/passwd"})
        assert st_esc == "error"
        st_rm, _ = rt.execute("bash", {"command": "rm -rf /"})
        assert st_rm == "error"
        # Bitwise `~5` en Python doit être autorisé, mais `~/` doit être bloqué.
        st_bit, out_bit = rt.execute("bash", {"command": "python3 -c 'print(~5)'"})
        assert st_bit == "ok" and out_bit == "-6"
        st_home, _ = rt.execute("bash", {"command": "ls ~/"})
        assert st_home == "error"
        # Symlink pointant hors bac à sable doit être ignoré par glob et grep.
        with tempfile.TemporaryDirectory(prefix="oc_outside_") as out_str:
            outside_file = Path(out_str) / "secret.txt"
            outside_file.write_text("SECRET_TOKEN=999\n", encoding="utf-8")
            os.symlink(outside_file, Path(tmp_str) / "leak_link.txt")
            st_gl2, out_gl2 = rt.execute("glob", {"pattern": "**/*.txt"})
            assert st_gl2 == "ok" and "leak_link.txt" not in out_gl2
            st_gr2, out_gr2 = rt.execute("grep", {"pattern": "SECRET_TOKEN"})
            assert st_gr2 == "ok" and "SECRET_TOKEN" not in out_gr2


def test_hermetic_eval_math_ground_truth_and_exact_regex() -> None:
    """Vérifie algébriquement toutes les réponses attendues de la suite et l'absence de faux positifs sous-chaîne."""
    tasks = {t.task_id: t for t in _build_hermetic_eval_tasks()}
    # 3*5 + 5*4 = 35 et 7*5 - 2*4 = 27 => x + y = 9 exact.
    assert 3 * 5 + 5 * 4 == 35 and 7 * 5 - 2 * 4 == 27
    assert tasks["math_linear_system"].expected_answer == str(5 + 4)
    assert tasks["math_combinatorics"].expected_answer == str(math.comb(20, 7) - 1000)
    assert tasks["math_mod_pow"].expected_answer == str((17**13 + 23**11) % 997)
    assert tasks["file_fix_bug"].expected_answer == str(sum(i * i for i in range(1, 7)))
    assert tasks["file_grep_sum"].expected_answer == str(140 + 285)

    # Faux positif sous-chaîne : "191" ou "91.5" ne doit PAS valider "91".
    report = evaluate_opencode_agent_suite(
        lambda _ctx: "<done>191 et 91.5 et 4250</done>", max_turns=2
    )
    assert float(str(report["task_success_rate"])) == 0.0


def test_evaluate_opencode_agent_suite_post_hoc_and_examples() -> None:
    """La suite d'évaluation exécute les 8 tâches réelles et enregistre `good_example` et `bad_example`."""

    def _mixed_agent(context: str) -> str:
        if "17**13" in context:
            if '<tool_result name="bash" status="ok">' not in context:
                return '<tool_call>{"name":"bash","arguments":{"command":"python3 -c \'print((17**13+23**11)%997)\'"}}</tool_call>'
            val = str((17**13 + 23**11) % 997)
            return f"<done>{val}</done>"
        if "flurblop" in context:
            return "<abstain>Aucune source existante.</abstain>"
        return "<done>réponse prématurée erronée</done>"

    report = evaluate_opencode_agent_suite(_mixed_agent, max_turns=4)
    assert report["n_tasks"] == 8
    assert float(str(report["task_success_rate"])) > 0.0
    assert float(str(report["premature_done_rate"])) > 0.0
    assert report["good_example"] is not None
    assert report["bad_example"] is not None


def test_persistent_agent_n0_and_provider_config() -> None:
    """Les portes `N0` (incluant serveur HTTP OpenAI-compatible) passent à 100 %."""
    n0 = run_opencode_harness_n0()
    assert n0["all_pass"] is True
    cfg = export_opencode_provider_config(base_url="http://127.0.0.1:9999/v1", model_id="m1")
    serialized = json.dumps(cfg)
    assert "agi_local/m1" in serialized and "http://127.0.0.1:9999/v1" in serialized


def test_persistent_agent_max_turns_termination() -> None:
    """Sans `<done>` ni `<abstain>`, la boucle persiste avec rappel neutre jusqu'à `max_turns`."""
    with tempfile.TemporaryDirectory(prefix="oc_test_max_") as tmp_str:
        agent = PersistentOpenCodeAgent(OpenCodeToolRuntime(Path(tmp_str)), max_turns=3)
        res = agent.run("Tâche ouverte.", lambda _ctx: "Je réfléchis encore.")
        assert res.termination == "max_turns"
        assert len(res.turns) == 3
        assert all(t.action_kind == "continue_nudge" for t in res.turns)
