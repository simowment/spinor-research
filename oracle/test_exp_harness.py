"""Tests déterministes sans mock de `oracle/exp_harness.py`."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import torch
from oracle.exp_harness import (
    build_adamw_groups,
    cosine_lr,
    mean_std,
    pearson_r,
    resolve_device,
    save_strict_json,
    seed_all,
    verify_cuda_parity,
    verify_strict_json,
)
from torch import nn


def test_cosine_lr_and_adamw_groups() -> None:
    assert math.isclose(cosine_lr(0, 100, 1e-3, warmup_frac=0.1, min_ratio=0.1), 1e-4)
    assert math.isclose(cosine_lr(9, 100, 1e-3, warmup_frac=0.1, min_ratio=0.1), 1e-3)
    assert math.isclose(cosine_lr(99, 100, 1e-3, warmup_frac=0.1, min_ratio=0.1), 1e-4)
    seed_all(0)
    assert resolve_device("cpu").type == "cpu"
    model = nn.Sequential(nn.Linear(4, 3), nn.LayerNorm(3))
    opt = build_adamw_groups(model, lr=1e-3, weight_decay=0.02)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["weight_decay"] == 0.02
    assert all(p.ndim >= 2 for p in opt.param_groups[0]["params"])
    assert opt.param_groups[1]["weight_decay"] == 0.0
    assert all(p.ndim < 2 for p in opt.param_groups[1]["params"])


def _assert_value_error(fn: Callable[[], object]) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("ValueError attendu")


def test_stats_strict_json_and_parity(tmp_path: Path) -> None:
    assert mean_std([1.0, 3.0], ndigits=4) == {"mean": 2.0, "std": 1.0}
    assert math.isclose(pearson_r([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]), 1.0)
    assert pearson_r([1.0, 1.0], [2.0, 3.0]) == 0.0
    ok_path, raw_nan = tmp_path / "ok.json", tmp_path / "raw_nan.json"
    save_strict_json(ok_path, {"a": 1.5, "b": [1, 2]})
    assert verify_strict_json(ok_path) == {"a": 1.5, "b": [1, 2]}
    _assert_value_error(lambda: save_strict_json(tmp_path / "nan.json", {"bad": float("nan")}))
    raw_nan.write_text('{"bad": NaN}', encoding="utf-8")
    _assert_value_error(lambda: verify_strict_json(raw_nan))

    def _build() -> nn.Module:
        torch.manual_seed(7)
        return nn.Linear(4, 2)

    errs = verify_cuda_parity(_build, _build, (torch.randn(3, 4),), fwd_tol=1e-6, bwd_tol=1e-6)
    assert errs == {"fwd_err": 0.0, "bwd_err": 0.0}
