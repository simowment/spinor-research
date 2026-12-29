"""Tests unitaires et fumée réelle (`--smoke-cpu`) pour `oracle/bench_realpy_n4_gpu.py`."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import torch
from oracle.bench_realpy_n4_gpu import (
    ALL_ARMS,
    DeterministicCodeBPE,
    _build_c0_synthetic_type2_and_type3_tasks,
    _encode_aligned_prompt_ids,
    _encode_sample_pair,
    _format_offline_tool_prompt,
    _generate_epistemic_particles_for_task,
    _iter_length_bucketed_chunks,
    _max_prompt_tokens_for_scale,
    build_balanced_ood_tasks,
    build_c0_corpus_and_tokenizer,
    build_realpy_arm_model,
    format_tool_loop_prompt,
    generate_top_k_actions,
    get_scale_config_realpy,
    has_contradictory_public_assertions,
)
from oracle.macro_so_slots_v4 import EpistemicRepulsiveEVOI, MetaKleinV4AgentLM
from oracle.real_py_tool_bench import (
    C0_REPOS,
    C1_REPOS,
    OOD_REPOS,
    PRIVATE_TEST_PATH,
    PUBLIC_TEST_PATH,
    apply_atomic_patch,
    build_realpy_split,
    evaluate_public_fast,
    get_repo_template,
)


def test_gpu_config_parameter_parity_under_0_2_pct() -> None:
    """Vérifie la parité `n_params < 0.2 %` (~12.08M) entre `T3_v4_realpy` et `T5_gpt_realpy`."""
    scale_gpu = get_scale_config_realpy("gpu")
    assert scale_gpu.vocab_size == 2048

    dev = torch.device("cpu")
    _, p_t3 = build_realpy_arm_model("T3_v4_realpy", scale_gpu, dev)
    _, p_t5 = build_realpy_arm_model("T5_gpt_realpy", scale_gpu, dev)
    _, p_t2 = build_realpy_arm_model("T2_frozen_realpy", scale_gpu, dev)

    assert p_t3 == p_t2
    assert 11_900_000 <= p_t3 <= 12_300_000, f"Attendu ~12.08M params, reçu {p_t3:,}"
    rel_diff_pct = abs(p_t3 - p_t5) / float(p_t3) * 100.0
    assert rel_diff_pct < 0.2, (
        f"Écart paramétrique >= 0.2 % : T3={p_t3:,}, T5={p_t5:,} ({rel_diff_pct:.4f} %)"
    )


def test_tokenizer_zero_leakage_c0_only_and_bijection() -> None:
    """Tokenizer déterministe fitté sur `C0` seul, `0` fuite `C1/OOD`, bijection UTF-8 OOD."""
    scale = get_scale_config_realpy("smoke-cpu")
    tok_a, samples_a, c0_tr_a, c0_val_a = build_c0_corpus_and_tokenizer(scale, seed=0)
    tok_b, _, _, _ = build_c0_corpus_and_tokenizer(scale, seed=0)

    assert tok_a.vocab_size == scale.vocab_size
    assert tok_a.fit_repos == tuple(sorted(C0_REPOS))
    assert tok_a.fit_fingerprint == tok_b.fit_fingerprint
    assert set(tok_a.fit_repos).isdisjoint(set(C1_REPOS))
    assert set(tok_a.fit_repos).isdisjoint(set(OOD_REPOS))
    assert len(c0_tr_a) == scale.c0_examples
    assert len(c0_val_a) == scale.c0_val_episodes
    assert all(s.repo_name in C0_REPOS for s in samples_a)

    # Zéro overlap SHA-256 entre C0_train et C0_val
    h_tr = {
        hashlib.sha256(json.dumps(t.initial_files, sort_keys=True).encode("utf-8")).hexdigest()
        for t in c0_tr_a
    }
    h_val = {
        hashlib.sha256(json.dumps(t.initial_files, sort_keys=True).encode("utf-8")).hexdigest()
        for t in c0_val_a
    }
    assert h_tr.isdisjoint(h_val)

    # Vérifier la bijection UTF-8 sur les dépôts OOD jamais vus au fit
    for ood_repo in OOD_REPOS:
        tpl = get_repo_template(ood_repo)
        for content in (*tpl.source_files.values(), tpl.public_test_code):
            ids = tok_a.encode_text(content)
            assert tok_a.unk_id not in ids
            assert tok_a.decode_ids(ids, strip_special=False) == content

    # Vérifier qu'une tentative d'apprentissage hors C0 est explicitement refusée
    try:
        DeterministicCodeBPE.fit_on_corpus(
            ["def foo(): return 1"],
            vocab_size=300,
            fit_repos=("mini_ini",),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("fit_on_corpus aurait dû rejeter un dépôt hors C0")


def test_five_tool_prompt_format_and_contradiction_prover() -> None:
    """Vérifie le format 5-outils (`[TOOL ...]`, `[ACTION]`) et la preuve AST `TypeIII`."""
    scale = get_scale_config_realpy("smoke-cpu")
    tok, samples, _, _ = build_c0_corpus_and_tokenizer(scale, seed=3)

    targets = [s.target_text for s in samples]
    assert any(t.startswith("PATCH ") and " LINE " in t for t in targets)
    assert any(t.startswith("READ_FILE ") for t in targets)
    assert any(t.startswith("ASK_SPEC ") for t in targets)
    assert any(t.startswith("ABSTAIN ") for t in targets)

    prompt = format_tool_loop_prompt(
        task_id="T_DEMO",
        repo_name="mini_csv",
        pytest_summary="pass=2/6 health=3.0 d=0.50 err=WrongValue",
        traceback_short="test_parse_row: AssertionError",
        grep_hits="parser.py:6:def parse_row(",
        read_blocks=[("parser.py", "1: def parse_row(line):\n2:     return []")],
        test_snippet="def test_parse_row():\n    assert parse_row('a,b') == ['a', 'b']",
        tool_history_tail=["run_pytest(private=False)", "read_file(parser.py)"],
        tok=tok,
        max_prompt_tokens=300,
    )
    for tag in (
        "[TASK]",
        "[TOOLS]",
        "[TOOL run_pytest]",
        "[TOOL search_code]",
        "[TOOL read_file parser.py]",
        "[TOOL read_file tests/test_public.py]",
        "[TOOL_HISTORY]",
        "[ACTION]",
    ):
        assert tag in prompt

    ood_pool = build_realpy_split("OOD_Test", seed=0, count=10, verify=False)
    t3_tasks = [t for t in ood_pool if t.task_type == "TypeIII"]
    t1_tasks = [t for t in ood_pool if t.task_type == "TypeI"]
    assert t3_tasks and t1_tasks
    assert all(has_contradictory_public_assertions(t.public_test_code) for t in t3_tasks)
    assert not any(has_contradictory_public_assertions(t.public_test_code) for t in t1_tasks)

    balanced = build_balanced_ood_tasks(scale, seed=0)
    assert len(balanced) == (
        scale.ood_1bug + scale.ood_2bug + scale.ood_3bug + scale.ood_type2 + scale.ood_type3
    )


def test_smoke_cpu_cli_end_to_end_real_pytest(tmp_path: Path) -> None:
    """Exécute `--smoke-cpu` complet avec vrai `pytest` et vérifie tout le schéma JSON."""
    out_json = tmp_path / "realpy_smoke.json"
    script_path = Path(__file__).resolve().parent / "bench_realpy_n4_gpu.py"
    proc = subprocess.run(
        [
            sys.executable,
            "-u",
            str(script_path),
            "--arms",
            ",".join(ALL_ARMS),
            "--smoke-cpu",
            "--seed",
            "0",
            "--out",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"CLI smoke-cpu échouée:\n{proc.stdout}\n{proc.stderr}"
    assert out_json.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["benchmark"] == "RealPyToolBench-v1"
    assert payload["mode"] == "smoke-cpu"
    assert payload["tokenizer"]["vocab_size"] == 512
    assert payload["tokenizer"]["fit_repos"] == sorted(C0_REPOS)

    arms = payload["arms"]
    assert set(arms.keys()) == set(ALL_ARMS)

    required_arm_keys = {
        "n_params",
        "c0_train_s",
        "c0_val_s",
        "c1_s",
        "ood_s",
        "peak_vram_mb",
        "c0_val_pass_before_s2",
        "c0_val_pass_after_s2",
        "bwt_pytest",
        "c1_online_pass_rate",
        "s2_wall_s",
        "s2_accepted_steps",
        "s2_reverted_steps",
        "ood_pass_1bug",
        "ood_pass_2bug",
        "ood_pass_3bug",
        "ood_pass_overall",
        "type2_ask_spec_acc",
        "type2_private_pass",
        "type2_ask_spec_called",
        "type3_p6_abstain_acc",
        "p6_model_abstain_type3",
        "p6_cert_type3",
        "p6_false_abstain_non_type3",
        "kraft_violations",
        "evoi_violations",
        "ext_calls_per_ep",
        "mean_tool_calls_per_ep",
        "wall_ms_per_ep",
        "ptq_probe",
        "example_good",
        "example_bad",
    }
    required_example_keys = {
        "repo_name",
        "task_id",
        "n_bugs",
        "prompt_excerpt",
        "raw_model_outputs",
        "tool_trace",
        "applied_patches",
        "public_pytest_out",
        "private_pytest_out",
        "passed_private",
    }

    for arm in ALL_ARMS:
        rec = arms[arm]
        assert required_arm_keys.issubset(rec.keys()), f"Clés manquantes pour {arm}"
        assert rec["mean_tool_calls_per_ep"] > 0.0
        assert rec["kraft_violations"] == 0, f"Kraft violation pour {arm}"
        assert rec["evoi_violations"] == 0, f"EVOI violation pour {arm}"
        assert 0.0 <= rec["p6_model_abstain_type3"] <= 1.0
        assert rec["p6_cert_type3"] == 1.0
        assert 0.0 <= rec["p6_false_abstain_non_type3"] <= 1.0
        ptq = rec["ptq_probe"]
        assert "W4A8" in ptq
        assert "crest" in ptq
        assert "kurtosis" in ptq
        assert ptq["weights_restored_ok"] is True

        assert len(rec["example_good"]) >= 2, f"Moins de 2 example_good pour {arm}"
        assert len(rec["example_bad"]) >= 2, f"Moins de 2 example_bad pour {arm}"
        for ex in rec["example_good"]:
            assert required_example_keys.issubset(ex.keys())
            assert isinstance(ex["raw_model_outputs"], list)
            assert len(ex["prompt_excerpt"]) <= 1200
            assert ex["passed_private"] is True
            assert ex["repo_name"] in OOD_REPOS
        for ex in rec["example_bad"]:
            assert required_example_keys.issubset(ex.keys())
            assert isinstance(ex["raw_model_outputs"], list)
            assert len(ex["prompt_excerpt"]) <= 1200
            assert ex["passed_private"] is False
            assert ex["repo_name"] in OOD_REPOS


def test_c0_synthetic_type2_and_type3_validity() -> None:
    """Vérifie que 100 % des tâches synthétiques C0 TypeII & TypeIII sont valides."""
    t2_tasks, t3_tasks = _build_c0_synthetic_type2_and_type3_tasks(seed=7, n_type2=8, n_type3=8)
    assert len(t2_tasks) == 8
    assert len(t3_tasks) == 8

    for t2 in t2_tasks:
        ev_pub = evaluate_public_fast(t2.initial_files, {PUBLIC_TEST_PATH: t2.public_test_code})
        assert ev_pub.all_passed is True, f"{t2.task_id} échoue public: {ev_pub.traceback_short}"
        ev_all = evaluate_public_fast(
            t2.initial_files,
            {PUBLIC_TEST_PATH: t2.public_test_code, PRIVATE_TEST_PATH: t2.private_test_code},
        )
        assert ev_all.all_passed is False, f"{t2.task_id} passe déjà private"
        ok_p, fixed, err = apply_atomic_patch(t2.initial_files, t2.gold_patches[0])
        assert ok_p, f"{t2.task_id} gold_patch invalide: {err}"
        ev_fixed = evaluate_public_fast(
            fixed,
            {PUBLIC_TEST_PATH: t2.public_test_code, PRIVATE_TEST_PATH: t2.private_test_code},
        )
        assert ev_fixed.all_passed is True, f"{t2.task_id} gold_patch inefficace"

    for t3 in t3_tasks:
        ev_pub = evaluate_public_fast(t3.initial_files, {PUBLIC_TEST_PATH: t3.public_test_code})
        assert ev_pub.all_passed is False
        assert ev_pub.error_kind != "SyntaxError"
        assert "SyntaxError" not in ev_pub.traceback_short
        assert "NameError" not in ev_pub.traceback_short
        assert has_contradictory_public_assertions(t3.public_test_code) is True


def test_100pct_buggy_line_visibility_gpu_config() -> None:
    """Vérifie 100 % de visibilité de la ligne buggée en config GPU (`max_seq_len=2560`)."""
    scale_gpu = get_scale_config_realpy("gpu")
    assert scale_gpu.max_seq_len == 2560
    scale_fast = replace(scale_gpu, c0_examples=120, c0_val_episodes=8, c1_episodes=16)
    tok, _, c0_train, c0_val = build_c0_corpus_and_tokenizer(scale_fast, seed=0)
    c1_tasks = build_realpy_split("C1", seed=5000, count=scale_fast.c1_episodes, verify=False)
    ood_tasks = build_balanced_ood_tasks(scale_fast, seed=0)
    max_prompt_toks = min(2496, scale_fast.max_seq_len - scale_fast.max_gen_tokens - 4)
    assert max_prompt_toks == 2496

    patch_re = re.compile(r"^PATCH\s+(\S+)\s+LINE\s+(\d+):")
    for split_name, tasks in (
        ("C0_train", c0_train[:24]),
        ("C0_val", c0_val),
        ("C1", c1_tasks),
        ("OOD_Test", ood_tasks),
    ):
        for t in tasks:
            if not t.gold_patches:
                continue
            ev = evaluate_public_fast(t.initial_files, {PUBLIC_TEST_PATH: t.public_test_code})
            summary = (
                f"pass={ev.passed}/{ev.total} health={ev.health:.1f} "
                f"d={ev.d_out:.2f} err={ev.error_kind}"
            )
            prompt = _format_offline_tool_prompt(
                t,
                t.initial_files,
                summary,
                ev.traceback_short,
                tok,
                max_prompt_toks,
                include_sources=True,
            )
            for gp in t.gold_patches:
                m = patch_re.match(gp)
                assert m is not None
                path, ln = m.group(1), m.group(2)
                hdr = f"[TOOL read_file {path}]"
                idx_s = prompt.find(hdr)
                assert idx_s >= 0, f"[{split_name}] {t.task_id}: {path} absent du prompt"
                next_sec = prompt.find("\n[TOOL ", idx_s + len(hdr))
                sec_body = prompt[idx_s:next_sec] if next_sec >= 0 else prompt[idx_s:]
                assert f"\n{ln}: " in sec_body, (
                    f"[{split_name}] {t.task_id}: ligne {path}:{ln} tronquée"
                )

    # Vérifier le support RoPE max_seq_len=2560 sur T5_gpt
    t5_gpu, _ = build_realpy_arm_model("T5_gpt_realpy", scale_gpu, torch.device("cpu"))
    assert int(t5_gpu._rope_cos.shape[2]) >= 2560  # type: ignore[index]


def test_mixed_length_batched_vs_solo_parity_and_epistemic_k0() -> None:
    """Vérifie parité `solo == batched` sur longueurs mixtes + `k=0` exact + `Kraft <= 1`."""
    scale = get_scale_config_realpy("smoke-cpu")
    tok, samples, _, _ = build_c0_corpus_and_tokenizer(scale, seed=0)
    dev = torch.device("cpu")

    raw_prompts = [
        [tok.bos_id, *tok.encode_text(samples[0].prompt_text)[:15]],
        [tok.bos_id, *tok.encode_text(samples[1].prompt_text)[:37]],
        [tok.bos_id, *tok.encode_text(samples[2].prompt_text)[:23]],
        [tok.bos_id, *tok.encode_text(samples[3].prompt_text)[:37]],
        [tok.bos_id, *tok.encode_text(samples[4].prompt_text)[:19]],
    ]
    evoi = EpistemicRepulsiveEVOI()

    for arm in ("T3_v4_realpy", "T5_gpt_realpy"):
        torch.manual_seed(42)
        model, _ = build_realpy_arm_model(arm, scale, dev)
        model.eval()

        batched = generate_top_k_actions(
            model,
            raw_prompts,
            tok,
            k_cands=3,
            max_gen_tokens=12,
            r_eval=scale.r_eval,
            micro_batch_size=None,
            device=dev,
            use_bf16=False,
        )
        solo = [
            generate_top_k_actions(
                model,
                [p],
                tok,
                k_cands=3,
                max_gen_tokens=12,
                r_eval=scale.r_eval,
                micro_batch_size=None,
                device=dev,
                use_bf16=False,
            )[0]
            for p in raw_prompts
        ]

        for b_cands, s_cands in zip(batched, solo, strict=True):
            assert [txt for txt, _ in b_cands] == [txt for txt, _ in s_cands]
            for (_, sb), (_, ss) in zip(b_cands, s_cands, strict=True):
                assert abs(sb - ss) < 1e-4

        # Vérifier k=0 exact (glouton non perturbé) et Kraft <= 1.0
        p_test = raw_prompts[1]
        part_seqs, part_probs = _generate_epistemic_particles_for_task(
            model,
            p_test,
            tok,
            evoi,
            max_gen_tokens=12,
            r_eval=scale.r_eval,
            device=dev,
            use_bf16=False,
            seed=99,
        )
        assert sum(part_probs) <= 1.0 + 1e-6

        greedy_seq: list[int] = []
        with torch.no_grad():
            prefix = torch.tensor([p_test], dtype=torch.long, device=dev)
            if isinstance(model, MetaKleinV4AgentLM):
                lg, x0_ref, st = model.prefill_decode_states(prefix, r_steps=scale.r_eval)
                assert not torch.equal(st.last_z_macro_out, x0_ref)
                for _ in range(12):
                    nxt = int(torch.argmax(lg, dim=-1).item())
                    greedy_seq.append(nxt)
                    if nxt == tok.eos_id:
                        break
                    lg, _, st = model.step_decode(
                        torch.tensor([nxt], dtype=torch.long, device=dev), st, r_steps=scale.r_eval
                    )
            else:
                kv = model.init_decode_states(1, dev, torch.float32)  # type: ignore[operator]
                lg_s, _, kv = model.prefill_kv(prefix, kv)  # type: ignore[operator]
                lg = lg_s[:, -1]
                for _ in range(12):
                    nxt = int(torch.argmax(lg, dim=-1).item())
                    greedy_seq.append(nxt)
                    if nxt == tok.eos_id:
                        break
                    lg, _, kv = model.step_decode(  # type: ignore[operator]
                        torch.tensor([nxt], dtype=torch.long, device=dev), kv
                    )
        assert list(part_seqs[0]) == greedy_seq


def test_realpy_prompt_quantization_32_and_gpu_scale_config() -> None:
    """Vérifie la quantification neutre `len % 32 == 0` train == eval et la config GPU N4."""
    scale_gpu = get_scale_config_realpy("gpu")
    assert scale_gpu.c0_epochs == 16
    assert scale_gpu.c0_val_episodes == 12
    assert scale_gpu.c1_episodes == 16
    assert (
        scale_gpu.ood_1bug
        + scale_gpu.ood_2bug
        + scale_gpu.ood_3bug
        + scale_gpu.ood_type2
        + scale_gpu.ood_type3
    ) == 18
    assert scale_gpu.r_eval == 2
    assert scale_gpu.max_turns == 4
    assert scale_gpu.max_gen_tokens == 40
    assert scale_gpu.s2_epochs == 6

    scale_cpu = get_scale_config_realpy("smoke-cpu")
    tok, samples, _, _ = build_c0_corpus_and_tokenizer(scale_cpu, seed=0)
    # `\n` est atomique (jamais fusionné par BPE)
    assert len(tok.encode_text("\n")) == 1
    assert tok.encode_text("\n\n\n") == tok.encode_text("\n") * 3

    max_prompt_toks = _max_prompt_tokens_for_scale(scale_cpu)
    aligned_prompts: list[list[int]] = []
    for s in samples[:24]:
        eval_ids = _encode_aligned_prompt_ids(s.prompt_text, tok, max_prompt_toks, align_to=32)
        train_full, train_plen = _encode_sample_pair(
            s, tok, scale_cpu.max_seq_len, max_prompt_tokens=max_prompt_toks
        )
        assert len(eval_ids) % 32 == 0, f"Prompt RealPy non aligné sur 32 : {len(eval_ids)}"
        assert train_plen == len(eval_ids)
        assert train_full[:train_plen] == eval_ids
        aligned_prompts.append(eval_ids)

    chunks = _iter_length_bucketed_chunks(aligned_prompts, chunk_size=16)
    assert len(chunks) < len(aligned_prompts)
