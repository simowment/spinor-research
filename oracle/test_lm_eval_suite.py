"""Tests CPU déterministes de `oracle/lm_eval_suite.py` sur un petit `UnifiedODLM` réel."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from oracle.lm_eval_suite import (
    eval_decode_memory_probe,
    eval_generations_d4,
    eval_val_bpc_with_examples,
    eval_w8a8_sqnr,
)
from oracle.unified_od_lm import UnifiedODConfig, UnifiedODLM


def _build_tiny_model() -> UnifiedODLM:
    """Instancie un petit `UnifiedODLM` CPU déterministe (`d_model=32`, `n_layers=2`, `vocab=32`)."""
    torch.manual_seed(42)
    cfg = UnifiedODConfig(
        vocab_size=32,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        d_sphere=16,
        chunk_size=8,
        use_triton=False,
    )
    return UnifiedODLM(cfg)


def _encode_ascii(text: str) -> list[int]:
    """Encode une chaîne en ids bornés dans `[0, 31]`."""
    return [ord(ch) % 32 for ch in text]


def _decode_ids(ids: Sequence[int]) -> str:
    """Décode une séquence d'ids `[0, 31]` en texte lisible déterministe."""
    return "".join(chr(97 + (i % 26)) for i in ids)


def test_lm_eval_suite_all_functions_on_unified_odlm() -> None:
    """Valide les 4 fonctions d'évaluation sur un vrai `UnifiedODLM` sans mock."""
    device = torch.device("cpu")
    model = _build_tiny_model()
    gen = torch.Generator().manual_seed(7)
    val_tokens = torch.randint(0, 32, (96,), generator=gen, dtype=torch.long)
    tok_bytes = torch.ones(32, dtype=torch.long)

    bpc_res = eval_val_bpc_with_examples(
        model, val_tokens, tok_bytes, _decode_ids, seq_len=16, n_windows=4, device=device
    )
    val_bpc = bpc_res["val_bpc"]
    good = bpc_res["example_good"]
    bad = bpc_res["example_bad"]
    assert isinstance(val_bpc, float) and math.isfinite(val_bpc)
    assert isinstance(good, dict) and isinstance(bad, dict)
    assert isinstance(good["bpc"], float) and isinstance(bad["bpc"], float)
    assert good["bpc"] <= bad["bpc"]

    w8_res = eval_w8a8_sqnr(model, val_tokens, tok_bytes, seq_len=16, n_windows=2, device=device)
    assert w8_res["weights_restored_ok"] is True
    assert isinstance(w8_res["n_quant_layers"], int) and w8_res["n_quant_layers"] > 0
    assert isinstance(w8_res["min_sqnr_per_tensor_db"], float)
    assert isinstance(w8_res["mean_sqnr_per_tensor_db"], float)

    gen_res = eval_generations_d4(
        model, None, _encode_ascii, _decode_ids, max_new_tokens=12, device=device
    )
    mean_d4 = gen_res["mean_d4"]
    assert isinstance(mean_d4, float) and 0.0 <= mean_d4 <= 1.0
    samples = gen_res["samples"]
    assert isinstance(samples, dict) and len(samples) == 6

    mem_res = eval_decode_memory_probe(model, ctx_lens=(16, 32), device=device, n_gen_tokens=4)
    assert mem_res["supported"] is True
    t16 = mem_res["T16"]
    t32 = mem_res["T32"]
    assert isinstance(t16, dict) and isinstance(t32, dict)
    assert isinstance(t16["state_mb"], float) and t16["state_mb"] > 0.0
    assert t16["state_mb"] == t32["state_mb"]
    assert t16["state_bytes"] == t32["state_bytes"]
