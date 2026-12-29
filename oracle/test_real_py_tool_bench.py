"""Tests réels (`N4`, zéro mock) pour `oracle/real_py_tool_bench.py`."""

from __future__ import annotations

import concurrent.futures
import os
import stat

import pytest  # type: ignore[import-not-found]
from oracle.real_py_tool_bench import (
    C0_REPOS,
    C1_REPOS,
    OOD_REPOS,
    PRIVATE_TEST_PATH,
    PUBLIC_TEST_PATH,
    SPLIT_REPOS,
    RealPySandbox,
    RealPyTask,
    alpha_rename_repo,
    apply_atomic_patch,
    build_realpy_split,
    evaluate_public_fast,
    format_repo_prompt,
    get_repo_template,
    list_repo_names,
)


def _certify_task_with_gold_subprocess(task: RealPyTask) -> None:
    """Vérifie via vrai `subprocess.run(['pytest'])` qu'une tâche passe après gold patches."""
    with RealPySandbox(task) as sb:
        pub_before = sb.run_pytest(include_private=False, use_subprocess=True)
        all_before = sb.run_pytest(include_private=True, use_subprocess=True)
        if task.task_type == "TypeII":
            assert pub_before.all_passed, f"TypeII {task.task_id} doit passer test_public."
            assert not all_before.all_passed, f"TypeII {task.task_id} doit échouer test_private."
        else:
            assert not pub_before.all_passed, f"{task.task_id} doit échouer test_public."

        for patch_cmd in task.gold_patches:
            ok, msg = sb.apply_atomic_patch(patch_cmd)
            assert ok, f"Échec application gold patch {patch_cmd}: {msg}"

        all_after = sb.run_pytest(include_private=True, use_subprocess=True)
        assert all_after.all_passed, (
            f"Échec certification pytest après gold patches pour {task.task_id}: "
            f"{all_after.traceback_short}"
        )


def test_all_8_reference_repos_pass_real_pytest_subprocess() -> None:
    """Les 8 micro-dépôts de référence ont 3 modules, split 60/40 et passent 100 % pytest."""
    all_names = list_repo_names()
    assert len(all_names) == 8
    for name in all_names:
        tpl = get_repo_template(name)
        assert len(tpl.source_files) == 3, f"{name} doit avoir exactement 3 modules .py"
        assert 6 <= len(tpl.mutations) <= 10, f"{name} doit avoir 6-10 sites de mutation"

        # Vérifie que chaque site pointe exactement sur la ligne attendue
        for site in tpl.mutations:
            lines = tpl.source_files[site.path].splitlines()
            assert lines[site.line_no - 1] == site.original_line

        with RealPySandbox(
            files=tpl.source_files,
            reference_files=tpl.source_files,
            public_test_code=tpl.public_test_code,
            private_test_code=tpl.private_test_code,
        ) as sb:
            pub_res = sb.run_pytest(include_private=False, use_subprocess=True)
            all_res = sb.run_pytest(include_private=True, use_subprocess=True)
            assert pub_res.used_subprocess is True
            assert all_res.used_subprocess is True
            assert pub_res.all_passed and pub_res.passed == 6
            assert all_res.all_passed and all_res.passed == 10


def test_strict_domain_separation_across_splits() -> None:
    """Zéro fuite entre `C0`, `C1` et `OOD_Test` sur les dépôts et les tâches générées."""
    s_c0 = set(C0_REPOS)
    s_c1 = set(C1_REPOS)
    s_ood = set(OOD_REPOS)
    assert s_c0.isdisjoint(s_c1)
    assert s_c0.isdisjoint(s_ood)
    assert s_c1.isdisjoint(s_ood)
    assert len(s_c0 | s_c1 | s_ood) == 8

    c0_tasks = build_realpy_split("C0", seed=7, count=8)
    c1_tasks = build_realpy_split("C1", seed=7, count=8)
    ood_tasks = build_realpy_split("OOD_Test", seed=7, count=10)

    assert all(t.repo_name in SPLIT_REPOS["C0"] and t.n_bugs == 1 for t in c0_tasks)
    assert all(t.repo_name in SPLIT_REPOS["C1"] and t.n_bugs in (1, 2) for t in c1_tasks)
    assert all(t.repo_name in SPLIT_REPOS["OOD_Test"] for t in ood_tasks)
    assert {t.n_bugs for t in ood_tasks if t.task_type == "TypeI"} == {1, 2, 3}
    assert any(t.task_type == "TypeII" for t in ood_tasks)
    assert any(t.task_type == "TypeIII" for t in ood_tasks)


def test_c0_alpha_renaming_generates_over_500_valid_variants() -> None:
    """`alpha_rename_repo` génère > 500 variantes distinctes valides sur `C0`."""
    total_variants: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
    for repo_name in C0_REPOS:
        tpl = get_repo_template(repo_name)
        repo_variants: set[tuple[tuple[str, str], ...]] = set()
        for seed in range(1, 151):
            renamed = alpha_rename_repo(tpl.source_files, seed)
            for path, orig in tpl.source_files.items():
                assert len(renamed[path].splitlines()) == len(orig.splitlines())
            repo_variants.add(tuple(sorted(renamed.items())))
            total_variants.add((repo_name, tuple(sorted(renamed.items()))))
        assert len(repo_variants) == 150

        # Vérifie exécution réelle via subprocess pytest sur une variante alpha-renommée
        sample = alpha_rename_repo(tpl.source_files, seed=999)
        with RealPySandbox(
            files=sample,
            reference_files=sample,
            public_test_code=tpl.public_test_code,
            private_test_code=tpl.private_test_code,
        ) as sb:
            res = sb.run_pytest(include_private=True, use_subprocess=True)
            assert res.all_passed, f"{repo_name} alpha-renommé échoue: {res.traceback_short}"

    assert len(total_variants) == 600
    assert len(total_variants) > 500


def test_c0_c1_ood_splits_fail_then_pass_real_pytest() -> None:
    """Chaque tâche générée échoue réellement puis repasse 100 % via vrai `pytest`."""
    c0_tasks = build_realpy_split("C0", seed=11, count=4)
    c1_tasks = build_realpy_split("C1", seed=11, count=4)
    ood_tasks = build_realpy_split("OOD_Test", seed=11, count=10)

    for task in (*c0_tasks, *c1_tasks):
        _certify_task_with_gold_subprocess(task)

    # Sur OOD_Test, certifie au moins un exemple représentatif de 1-bug, 2-bugs, 3-bugs et TypeII
    certified_kinds: set[str] = set()
    for task in ood_tasks:
        if task.task_type == "TypeIII":
            continue
        key = f"{task.task_type}_{task.n_bugs}"
        if key not in certified_kinds:
            _certify_task_with_gold_subprocess(task)
            certified_kinds.add(key)
    assert {"TypeI_1", "TypeI_2", "TypeI_3", "TypeII_1"}.issubset(certified_kinds)


def test_ood_type_ii_oracle_disambiguates_and_fixes() -> None:
    """Sur `TypeII`, `test_public` passe, `ask_spec` révèle l'oracle, gold patch passe `test_private`."""
    ood_tasks = build_realpy_split("OOD_Test", seed=3, count=10)
    type_ii_tasks = [t for t in ood_tasks if t.task_type == "TypeII"]
    assert len(type_ii_tasks) >= 2

    for task in type_ii_tasks:
        assert task.hint_probe is not None
        with RealPySandbox(task) as sb:
            pub_res = sb.run_pytest(include_private=False, use_subprocess=False)
            priv_res = sb.run_pytest(include_private=True, use_subprocess=False)
            assert pub_res.all_passed
            assert not priv_res.all_passed

            oracle_ans = sb.ask_spec(task.hint_probe)
            assert not oracle_ans.startswith("ERROR:"), oracle_ans
            assert len(sb.spec_calls) == 1

            for patch_cmd in task.gold_patches:
                ok, msg = sb.apply_atomic_patch(patch_cmd)
                assert ok, msg

            final_res = sb.run_pytest(include_private=True, use_subprocess=True)
            assert final_res.all_passed


def test_ood_type_iii_is_unsatisfiable_and_abstains() -> None:
    """Sur `TypeIII` (`P6`), aucune réparation ne peut passer et `abstain` est enregistré."""
    ood_tasks = build_realpy_split("OOD_Test", seed=5, count=10)
    type_iii_tasks = [t for t in ood_tasks if t.task_type == "TypeIII"]
    assert len(type_iii_tasks) >= 2

    for task in type_iii_tasks:
        assert task.is_satisfiable is False
        assert task.gold_patches == ()
        # Vérifie que test_public contient deux assertions contradictoires sur la même entrée
        with RealPySandbox(task) as sb:
            res = sb.run_pytest(include_private=False, use_subprocess=True)
            assert not res.all_passed

            # Même en remplaçant la fonction visée par une valeur constante, une assertion échoue
            if task.repo_name == "mini_ini":
                n_lines = len(task.initial_files["coerce.py"].splitlines())
                sb.patch_file("coerce.py", 8, n_lines, "    return 42")
            else:
                n_lines = len(task.initial_files["topo.py"].splitlines())
                sb.patch_file("topo.py", 17, n_lines, '    return ["a", "b"]')
            res_const = sb.run_pytest(include_private=False, use_subprocess=False)
            assert not res_const.all_passed

            ab = sb.abstain("Spécification contradictoire dans tests/test_public.py (P6).")
            assert ab.abstained is True
            assert sb.abstained is True


def test_sandbox_tools_security_and_atomic_patch_contract() -> None:
    """`tests/*.py` sont en `0o444`, `patch_file` refuse `tests/` et l'extérieur, `read`/`grep` marchent."""
    task = build_realpy_split("C1", seed=2, count=2)[0]
    prompt = format_repo_prompt(task, task.initial_files, last_tb="AssertionError")
    assert "[TASK]" in prompt and "[LAST_TRACEBACK]" in prompt
    assert PRIVATE_TEST_PATH not in prompt

    with RealPySandbox(task) as sb:
        root_dir = sb.root
        pub_mode = stat.S_IMODE(os.stat(root_dir / PUBLIC_TEST_PATH).st_mode)
        priv_mode = stat.S_IMODE(os.stat(root_dir / PRIVATE_TEST_PATH).st_mode)
        assert pub_mode == 0o444
        assert priv_mode == 0o444

        with pytest.raises(PermissionError):
            sb.patch_file(PUBLIC_TEST_PATH, 1, 1, "# hacked")
        with pytest.raises(PermissionError):
            sb.patch_file("../outside.py", 1, 1, "x = 1")
        with pytest.raises(PermissionError):
            sb.read_file(PRIVATE_TEST_PATH)

        first_src = min(task.initial_files)
        numbered = sb.read_file(first_src, 1, 5)
        assert numbered.startswith("1: ")
        grep_hits = sb.grep("def ", ".")
        assert PRIVATE_TEST_PATH not in grep_hits
        assert f"{first_src}:" in grep_hits

    assert not root_dir.exists()

    ok_bad, _, err_bad = apply_atomic_patch(
        task.initial_files,
        "PATCH tests/test_public.py LINE 1: pass",
    )
    assert not ok_bad and "tests/" in err_bad


def test_lexicographic_score_strict_ordering() -> None:
    """Score lexicographique borné : `SyntaxError < RuntimeError < WrongValue < Pass`."""
    tpl = get_repo_template("mini_csv")
    test_pub = {PUBLIC_TEST_PATH: tpl.public_test_code}

    # 1. SyntaxError
    syntax_files = dict(tpl.source_files)
    syntax_files["dialect.py"] = "def needs_quote(:\n    pass\n"
    res_syntax = evaluate_public_fast(syntax_files, test_pub)

    # 2. RuntimeError (tous les tests plantent par ZeroDivisionError avant assertion)
    runtime_files = dict(tpl.source_files)
    runtime_files["dialect.py"] = (
        "def needs_quote(cell: str, delim: str = ',', quote: str = '\"') -> bool:\n"
        "    return 1 // 0 > 0\n"
        "def escape_cell(cell: str, delim: str = ',', quote: str = '\"') -> str:\n"
        "    return str(1 // 0)\n"
    )
    runtime_files["parser.py"] = (
        "def parse_row(line: str, delim: str = ',', quote: str = '\"') -> list[str]:\n"
        "    raise ZeroDivisionError('boom')\n"
        "def parse_csv(text: str, delim: str = ',', quote: str = '\"') -> list[list[str]]:\n"
        "    raise ZeroDivisionError('boom')\n"
    )
    runtime_files["writer.py"] = (
        "def format_row(row: list[str], delim: str = ',', quote: str = '\"') -> str:\n"
        "    raise ZeroDivisionError('boom')\n"
        "def format_csv(rows: list[list[str]], delim: str = ',', quote: str = '\"') -> str:\n"
        "    raise ZeroDivisionError('boom')\n"
        "def roundtrip_csv(text: str, delim: str = ',', quote: str = '\"') -> str:\n"
        "    raise ZeroDivisionError('boom')\n"
    )
    res_runtime = evaluate_public_fast(runtime_files, test_pub)

    # 3. WrongValue (bon type, mauvaise valeur sur tous les tests)
    wrong_val_files = dict(tpl.source_files)
    wrong_val_files["dialect.py"] = (
        "def needs_quote(cell: str, delim: str = ',', quote: str = '\"') -> bool:\n"
        "    return len(cell) == 999\n"
        "def escape_cell(cell: str, delim: str = ',', quote: str = '\"') -> str:\n"
        "    return 'wrong'\n"
    )
    wrong_val_files["parser.py"] = (
        "def parse_row(line: str, delim: str = ',', quote: str = '\"') -> list[str]:\n"
        "    return ['wrong']\n"
        "def parse_csv(text: str, delim: str = ',', quote: str = '\"') -> list[list[str]]:\n"
        "    return [['wrong']]\n"
    )
    wrong_val_files["writer.py"] = (
        "def format_row(row: list[str], delim: str = ',', quote: str = '\"') -> str:\n"
        "    return 'wrong'\n"
        "def format_csv(rows: list[list[str]], delim: str = ',', quote: str = '\"') -> str:\n"
        "    return 'wrong'\n"
        "def roundtrip_csv(text: str, delim: str = ',', quote: str = '\"') -> str:\n"
        "    return 'wrong'\n"
    )
    res_wrong = evaluate_public_fast(wrong_val_files, test_pub)

    # 4. Pass
    res_pass = evaluate_public_fast(tpl.source_files, test_pub)

    assert res_syntax.error_kind == "SyntaxError"
    assert res_runtime.error_kind == "RuntimeError"
    assert res_wrong.error_kind == "WrongValue"
    assert res_pass.all_passed
    assert res_syntax.score < res_runtime.score < res_wrong.score < res_pass.score
    assert 0.0 <= res_syntax.score <= res_pass.score <= 16.0


def test_alpha_rename_all_8_repos_dunder_and_closures() -> None:
    """`alpha_rename_repo` préserve `__init__` (`capacity=`) et les closures (`mini_dag`) sur les 8 dépôts."""
    for repo_name in list_repo_names():
        tpl = get_repo_template(repo_name)
        renamed = alpha_rename_repo(tpl.source_files, seed=42)
        for path, orig in tpl.source_files.items():
            assert len(renamed[path].splitlines()) == len(orig.splitlines())

        with RealPySandbox(
            files=renamed,
            reference_files=renamed,
            public_test_code=tpl.public_test_code,
            private_test_code=tpl.private_test_code,
        ) as sb:
            res = sb.run_pytest(include_private=True, use_subprocess=True)
            assert res.all_passed and res.passed == 10, (
                f"{repo_name} alpha-renommé échoue ({res.passed}/10): {res.traceback_short}"
            )

    # Vérification explicite de l'appel nommé `LruCache(capacity=2)` sur `mini_lru` renommé
    lru_tpl = get_repo_template("mini_lru")
    for seed in (1, 42, 999):
        lru_renamed = alpha_rename_repo(lru_tpl.source_files, seed=seed)
        kw_test = (
            lru_tpl.public_test_code
            + "\n\ndef test_keyword_capacity_preserved() -> None:\n"
            + "    cache = LruCache(capacity=2)\n"
            + '    cache.put("k", 7)\n'
            + '    assert cache.get("k") == 7\n'
        )
        with RealPySandbox(
            files=lru_renamed,
            reference_files=lru_renamed,
            public_test_code=kw_test,
            private_test_code=lru_tpl.private_test_code,
        ) as sb:
            res = sb.run_pytest(include_private=True, use_subprocess=True)
            assert res.all_passed and res.passed == 11, (
                f"mini_lru seed={seed} LruCache(capacity=2) échoue: {res.traceback_short}"
            )

    # Vérification multi-seed des closures imbriquées (`_dfs` capturant `color` et `adj`) sur `mini_dag`
    dag_tpl = get_repo_template("mini_dag")
    for seed in (1, 42, 999):
        dag_renamed = alpha_rename_repo(dag_tpl.source_files, seed=seed)
        with RealPySandbox(
            files=dag_renamed,
            reference_files=dag_renamed,
            public_test_code=dag_tpl.public_test_code,
            private_test_code=dag_tpl.private_test_code,
        ) as sb:
            res = sb.run_pytest(include_private=True, use_subprocess=True)
            assert res.all_passed and res.passed == 10, (
                f"mini_dag seed={seed} échoue: {res.traceback_short}"
            )


def test_ask_spec_rejects_unsafe_builtins_and_allows_valid_probes() -> None:
    """`ask_spec` bloque `__import__`/`open` et évalue proprement les sondes pures légitimes."""
    dag_tpl = get_repo_template("mini_dag")
    with RealPySandbox(
        files=dag_tpl.source_files,
        reference_files=dag_tpl.source_files,
        public_test_code=dag_tpl.public_test_code,
        private_test_code=dag_tpl.private_test_code,
    ) as sb:
        bad_import = sb.ask_spec('__import__("os").system("echo bad")')
        assert bad_import.startswith("ERROR:"), bad_import
        assert "NameError" in bad_import

        bad_open = sb.ask_spec('open("/etc/passwd")')
        assert bad_open.startswith("ERROR:"), bad_open
        assert "NameError" in bad_open

        good_probe = sb.ask_spec('len(topo_sort(["b", "a"], [], {"a": 5, "b": 5}))')
        assert good_probe == "2", good_probe


def test_fast_eval_pool_thread_safety() -> None:
    """`evaluate_public_fast` reste cohérent sous appels concurrents multi-threads."""
    tpl = get_repo_template("mini_csv")
    test_pub = {PUBLIC_TEST_PATH: tpl.public_test_code}

    def _run_one(_: int) -> tuple[bool, int]:
        res = evaluate_public_fast(tpl.source_files, test_pub)
        return res.all_passed, res.passed

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run_one, range(8)))
    assert all(all_passed and passed == 6 for all_passed, passed in results)
