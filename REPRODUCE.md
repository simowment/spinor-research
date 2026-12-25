# Reproducing UCLM (`C187`–`C206` & `UCLM v3`)

This guide covers environment setup, open-source dataset preparation, standalone and GPU benchmarks, and the local interactive CLI.

---

## 1. Environment Installation (`uv`, Python >= 3.13)

The root workspace manages `coremind`, tests, `ruff`, `mypy`, and `pytest` (`pyproject.toml`), while the PyTorch runtime lives in `oracle/` (`oracle/pyproject.toml`, `torch>=2.6`, `numpy>=2.1`).

```bash
# Install root dev environment (ruff, mypy, pytest)
uv sync

# Install PyTorch / NumPy environment for UCLM experiments
uv sync --project oracle

# Optional static checks & unit test suite
uv run ruff check coremind tests experiments/research
uv run mypy coremind tests
uv run pytest -q
```

*(For CUDA training on A100/L4/H100, install a CUDA-enabled PyTorch wheel matching your driver inside `oracle/`.)*

---

## 2. Data & Benchmark Layout

Large datasets, benchmarks, and checkpoints are gitignored (`.gitignore`):

- **Lexical sources (`data/raw/`)**: Re-fetch and SHA256-verify with:
  ```bash
  bash tools/fetch_data.sh
  ```
- **Multi-domain raw UTF-8 corpus (`data/train_multidomain/`, `2.595 GB`)**: Built from open HuggingFace/GitHub datasets (`IFM/TxT360-v2`, `HuggingFaceFW/fineweb-edu`, `HuggingFaceFW/fineweb-2`, `wikimedia/wikipedia` EN/FR, `nvidia/Nemotron-SFT-Science-v2`, `nvidia/OpenCodeInstruct`, `allenai/Dolci-Think-SFT-Python`, `openai/grade-school-math` train, `fchollet/ARC-AGI` training, `arcprize/ARC-AGI-2` training, `allenai/Dolci-Think-SFT-Clean-v2`, `nvidia/Nemotron-Math-v2`, `nvidia/OpenMathReasoning`) and strictly decontaminated via `pyahocorasick` (`130,328` eval patterns + `62` WikiText-103 test titles, `0` leaks). See `data/train_multidomain/MANIFEST.md` when present locally.
- **Executable agent traces (`data/train_agent_traces/`, `39.39 MB`)**: Sandboxed Python/SymPy/ARC traces built strictly from `train` splits (`0` leaks).
- **SpecSuite (`data/spec_suite/`, `7.22 MB`)**: Disjoint `train` / `eval_hidden` splits for `P3/P9`, `P5`, `P7+B7`, and `P10`.

---

## 3. Standalone Core Validation (`C187`–`C192`, CPU)

These scripts generate their dynamic environments/controls on the fly and run cleanly on CPU:

```bash
# P1: Looped core R x Living Memory vMF-GLRT (P4/P8/B7/P2/P6)
uv run --project oracle python -u oracle/c187_uclm.py --n0-only
uv run --project oracle python -u oracle/c187_uclm.py --s-width 64 --steps 360 --n-t1 36 --n-t2 16 --n-t3 40 --seed 187

# P2: Zero-human-data RLVR + RK4 physics self-play
uv run --project oracle python -u oracle/c188_uclm_p2.py

# P3: Raw French prose (LODO-PY5 + M_t)
uv run --project oracle python -u oracle/c189_uclm_lang.py

# P4: Unified Language + Tools + Physics cross-modal transfer
OMP_NUM_THREADS=4 uv run --project oracle python -u oracle/c190_multimodal_unified.py --s-width 64 --steps 550 --n-ep 24 --seed 190

# Verified MDL Lemma Library consolidation
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --project oracle python -u oracle/c192_mdl_lemma_lib.py
```

---

## 4. GPU Scaling, Non-Parametric Hybrids & SpecSuite (`C193`–`C201`)

```bash
# N0 invariant checks + smoke CPU verification for frontier arena
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c193_frontier_arena.py --n0-only
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c193_frontier_arena.py --smoke-cpu

# GPU training run (example: S=512 on CUDA bf16)
uv run --project oracle python -u oracle/c193_frontier_arena.py \
    --models UCLM_C193 --s-width 512 --steps 12000 --batch-size 32 --seq-len 512 \
    --dtype bf16 --compile --ckpt-dir outputs/checkpoints

# Speed & algorithmic ablations (C195)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c195_speed_kernels.py
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c195_ablation_algo.py

# Non-parametric SA-IS engine (C196) & zero-retrain 1 GB memmap hybrid (C197 v2)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c196_nonparam_engine.py
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c197_hybrid_uclm_npm.py

# 17-benchmark evaluation with 1 good + 1 bad qualitative sample per benchmark
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/eval_all_benchmarks.py \
    --hybrid-1gb --n-items 12 --gen-items 4 \
    --out experiments/research/results/c197_v2_samples_eval.json \
    --md-out outputs/benchmark_samples_report.md

# Backprop-free LOO-ROLL / EGGROLL vs. GRPO (C198)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c198_looroll_agent.py

# Non-commutative semantic vMF memory (C200 v2) & unified SpecSuite (C201)
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 uv run --project oracle python -u oracle/c200_vmf_semantic_memory.py
uv run --project oracle python -u oracle/c201_unified_spec_core.py --s-width 64 --n-layers 2 --steps 1200

# Exact kernel speedups (C203), Residual Causal Hourglass (C205a), and Lossless Speculative Decoding (C206-1)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c203_lossless_speedup.py --n0-only
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c203_lossless_speedup.py
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c205_rch_chain_mtp.py --n0-only
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c205_rch_chain_mtp.py
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c206_speculative_inference.py --n0-only

# Unified UCLM v3 (C205a RCH-MSGDN P=4 + C203 MTP ckpt & BatchedMuon2D + C206-1 ReplaySSM Speculative)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/uclm_v3.py --n0-only
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/uclm_v3.py --bench --out experiments/research/results/uclm_v3_bench.json
uv run --project oracle python -u oracle/uclm_v3.py --prompt "def sum_sq(xs):" --n-gen 12 --sample --temp 0.8
```

---

## 5. Interactive Local Agent CLI

Once a checkpoint and persistent memory state exist under `outputs/checkpoints/`:

```bash
uv run --project oracle python oracle/uclm_agent_cli.py \
    --ckpt outputs/checkpoints/c194_UCLM_C193_S512.pt \
    --mem outputs/checkpoints/c194_UCLM_C193_S512_mem.pt
```

Interactive commands: `/remember <fact>`, `/revise <fact>`, `/facts`, `/quit`.

---

## 6. Phase 2 & Phase 2B (`Householder-WY` & `Spinor-WY` Ablation)

```bash
# Phase 2 N0 invariants & tests (CPU)
uv run --project oracle python -u oracle/householder_wy.py --n0-only
uv run --project oracle pytest -q oracle/test_householder_wy.py

# Phase 2B N0 invariants & tests (CPU)
uv run --project oracle python -u oracle/looped_spinor_wy.py --n0-only
uv run --project oracle pytest -q oracle/test_looped_spinor_wy.py

# Phase 2B GPU ablation (6 arms, T=4096, 120 s iso-wall-clock, requires CUDA + cleaned FR/DiaBLa slices)
uv run --project oracle python -u oracle/bench_phase2b_spinor_wy_gpu.py \
    --train-txt data/cache/p2_clean_fr_train.txt \
    --val-txt data/cache/p2_clean_fr_val.txt \
    --diabla-jsonl data/corpora/diabla/diabla_noisy_fr.jsonl \
    --seq-len 4096 --wall-s 120 --seed 0 \
    --out experiments/research/results/bench_phase2b_spinor_wy_gpu.json
```
