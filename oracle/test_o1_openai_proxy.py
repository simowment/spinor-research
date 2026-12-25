"""Tests déterministes CPU pour `oracle/o1_openai_proxy.py` (zéro mock réseau externe)."""

from __future__ import annotations

from oracle.o1_openai_proxy import (
    EpisodicBayesStore,
    O1PromptCompactor,
    run_o1_proxy_n0,
)


def test_o1_proxy_n0_all_pass() -> None:
    """Les portes N0 CPU (`50` faits, `100` Noisy TV, `B7`, HTTP loopback) passent toutes."""
    rep = run_o1_proxy_n0()
    assert rep["all_n0_pass"] is True
    assert rep["exact_recalled"] == 50
    assert rep["revised_b7_ok"] == 5
    assert rep["intact_after_b7"] == 45
    assert rep["promoted_slots"] == 50
    assert rep["http_loopback_ok"] is True


def test_paraphrase_retrieval_after_b7_revision() -> None:
    """Une requête paraphrasée retrouve la valeur révisée `B7` et jamais l'ancienne."""
    store = EpisodicBayesStore()
    store.observe_fact("cluster_alpha_port", "7411", confirm=True)
    store.observe_fact("vault_beta_token", "K9X-4821", confirm=True)
    store.observe_noisy("noise_gamma_frame", "JUNK-000")
    store.observe_fact("cluster_alpha_port", "9411", confirm=True, revise=True)

    hits = store.retrieve_top_k("Quel est le port du cluster alpha ?", k=3, min_sim=0.20)
    assert hits
    assert hits[0].key == "cluster_alpha_port"
    assert hits[0].value == "9411"
    # Le bruit non confirmé ne doit pas être promu.
    assert all(h.key != "noise_gamma_frame" for h in hits)


def test_ring_compactor_preserves_sinks_and_bounds_budget() -> None:
    """Le compacteur conserve les sinks système et borne la sortie même sur 100 Ko."""
    store = EpisodicBayesStore()
    comp = O1PromptCompactor(store, ring_budget_chars=1200, memory_top_k=4)
    msgs = [{"role": "system", "content": "SINK_SYS"}]
    msgs.append({"role": "user", "content": "FACT: api_secret_port => 8443"})
    for i in range(60):
        msgs.append({"role": "user", "content": f"msg_{i} " + ("a" * 1800)})
    msgs.append({"role": "user", "content": "Rappelle api_secret_port ?"})

    out, rep = comp.compact(msgs, enable_memory=True)
    assert out[0]["content"] == "SINK_SYS"
    assert rep.input_chars > 100_000
    assert rep.output_chars < 3500
    assert any("8443" in m["content"] for m in out if m["role"] == "system")
