"""Tests déterministes des invariants de `oracle/o1_memory_runtime.py`."""

from __future__ import annotations

import json
import math
import threading
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F
from oracle.o1_memory_runtime import (
    O1AgentRuntime,
    RingKvCache,
    TttFkAdapter,
    forward_step_with_ring_kv,
    run_o1_runtime_n0,
)
from oracle.opencode_harness import create_opencode_openai_server
from oracle.proto1_fast_latent import Proto1Config, Proto1LanguageModel


def test_ring_kv_constant_memory_and_chronology() -> None:
    """Vérifie la mémoire constante `O(1)` et l'ordre chronologique exact sinks + fenêtre."""
    torch.manual_seed(0)
    n_sinks, win_sz = 4, 16
    cache = RingKvCache(n_sinks=n_sinks, window_size=win_sz)
    k_src = torch.randn(1, 2, 100, 8)
    v_src = torch.randn(1, 2, 100, 8)

    # Remplissage token par token jusqu'à 20 (= n_sinks + window_size).
    for t in range(20):
        cache.update(0, k_src[:, :, t : t + 1, :], v_src[:, :, t : t + 1, :])
    mem_at_cap = cache.memory_bytes()

    # Poursuite jusqu'à 100 avec wrap-around multiple.
    for t in range(20, 100):
        k_cur, v_cur = cache.update(0, k_src[:, :, t : t + 1, :], v_src[:, :, t : t + 1, :])
    mem_after = cache.memory_bytes()

    expected_k = torch.cat((k_src[:, :, :n_sinks, :], k_src[:, :, -win_sz:, :]), dim=2)
    expected_v = torch.cat((v_src[:, :, :n_sinks, :], v_src[:, :, -win_sz:, :]), dim=2)

    assert mem_at_cap == mem_after
    assert cache.total_seen_tokens == 100
    assert torch.equal(k_cur, expected_k)
    assert torch.equal(v_cur, expected_v)

    hf = cache.to_hf_cache_tuples()
    rebuilt = RingKvCache.from_hf_cache_tuples(hf, n_sinks=n_sinks, window_size=win_sz)
    k_r, v_r = rebuilt.to_hf_cache_tuples()[0]
    assert torch.equal(k_r, expected_k)
    assert torch.equal(v_r, expected_v)


def test_ttt_fk_kraft_causality_and_rare_drop() -> None:
    """Vérifie `Kraft = 1`, causalité stricte `0.0`, chute NLL rare `> 5` bits et `reset_doc`."""
    torch.manual_seed(1)
    vocab, dim = 64, 16
    rare_id = 3
    ttt = TttFkAdapter(vocab_size=vocab, d_model=dim, alpha=0.20, gamma_n=0.02, gamma_fs=0.005)

    z_slow = torch.zeros((12, vocab), dtype=torch.float32)
    phi = F.normalize(torch.randn((12, dim)), p=2.0, dim=-1)
    y1 = torch.randint(0, vocab, (12,), dtype=torch.long)
    y2 = y1.clone()
    y2[6:] = (y2[6:] + 5) % vocab

    p1, stats1 = ttt.predict_and_update_chunk(z_slow, phi, y1)
    ttt.reset_doc()
    p2, _ = ttt.predict_and_update_chunk(z_slow, phi, y2)

    assert float(stats1["kraft_err"]) < 1e-6
    assert float((p1[:6] - p2[:6]).abs().max().item()) == 0.0

    # Adaptation sur token rare (p_slow exact = 2^-15 = 15.0 bits) : p_fast chute dès occ 2, p_mix dès occ 3.
    ttt.reset_doc()
    phi_r = F.normalize(torch.randn((dim,)), p=2.0, dim=-1)
    z_r = torch.zeros((vocab,), dtype=torch.float32)
    z_r[rare_id] = math.log(float(vocab - 1)) - 15.0 * math.log(2.0)
    p_slow_r = F.softmax(z_r, dim=-1)
    p_before = ttt.predict_next_probs(z_r, phi_r)
    nll_before = -math.log2(max(float(p_before[rare_id].item()), 1e-12))

    p_fast_1 = F.softmax(z_r + phi_r @ ttt.m.T, dim=-1)
    ttt.observe_token(phi_r, rare_id, p_slow_r, p_fast_1)

    p_fast_2 = F.softmax(z_r + phi_r @ ttt.m.T, dim=-1)
    nll_fast_2 = -math.log2(max(float(p_fast_2[rare_id].item()), 1e-12))
    assert (nll_before - nll_fast_2) > 5.0

    ttt.observe_token(phi_r, rare_id, p_slow_r, p_fast_2)
    p_after_3 = ttt.predict_next_probs(z_r, phi_r)
    nll_after_3 = -math.log2(max(float(p_after_3[rare_id].item()), 1e-12))
    assert (nll_before - nll_after_3) > 10.0

    ttt.reset_doc()
    assert float(ttt.m.abs().max().item()) == 0.0


def test_ring_kv_parity_with_proto1_and_openai_server() -> None:
    """Vérifie la parité `forward_step_with_ring_kv` (SwiGLU + ReLU^2) et le serveur OpenAI."""
    torch.manual_seed(2)
    for use_relu2 in (False, True):
        cfg = Proto1Config(
            vocab_size=256,
            d_model=32,
            n_layers=2,
            n_heads=4,
            d_ff=64,
            max_seq_len=64,
            use_relu2=use_relu2,
        )
        model = Proto1LanguageModel(cfg).eval()
        seq = torch.randint(0, 256, (1, 14), dtype=torch.long)
        with torch.no_grad():
            logits_ref, _ = model.forward_logits_and_hidden(seq)
            kv = RingKvCache(n_sinks=4, window_size=32)
            l0, _ = forward_step_with_ring_kv(model, seq[:, :8], kv, pos_offset=0)
            chunks = [l0]
            for pos in range(8, 14):
                lp, _ = forward_step_with_ring_kv(model, seq[:, pos : pos + 1], kv, pos_offset=pos)
                chunks.append(lp)
            logits_inc = torch.cat(chunks, dim=1)
            assert float((logits_ref - logits_inc).abs().max().item()) < 1e-4

    cfg_srv = Proto1Config(
        vocab_size=256, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64
    )
    model_srv = Proto1LanguageModel(cfg_srv).eval()
    runtime = O1AgentRuntime(model_srv, n_sinks=4, window_size=32, max_new_tokens=6)

    # Vérifie que la mémoire Bayes_2L accepte un fait 1-shot orthogonal.
    key = np.eye(16, dtype=np.float32)[0]
    runtime.remember_fact(key, 777, one_shot=True)
    assert runtime.recall_fact(key)[0] == 777

    server = create_opencode_openai_server(runtime.generate_turn, host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "bonjour"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        choices = payload.get("choices", [])
        assert isinstance(choices, list) and len(choices) == 1
        assert isinstance(choices[0]["message"]["content"], str)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_run_o1_runtime_n0_all_pass() -> None:
    """Vérifie que les 3 portes `N0` intégrées passent à 100 %."""
    report = run_o1_runtime_n0()
    assert bool(report["all_n0_pass"]), json.dumps(report)
