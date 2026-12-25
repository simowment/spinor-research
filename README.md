# UCLM — Universal Looped Cognitive Processor with Living Memory

**Tokenizer-free (`|V| = 256` UTF-8 bytes + continuous numeric channel), uniform width scaling (`S`), weight-tied latent loop $F_\theta^{(R)}$ ($R \in \{1,2,4,8\}$), and external living `vMF–GLRT` / `1 GB` prequential memory (`BWT = 0`, `Kraft = 1.0`).**

> Technical paper: [PAPER.md](PAPER.md) · Reproduction guide: [REPRODUCE.md](REPRODUCE.md) · Normative spec: [docs/MODEL_SPEC.md](docs/MODEL_SPEC.md) · License: [LICENSE](LICENSE)

---

## Phase 2 Flagship (Dec 2026) — Pure Non-Transformer `Householder-WY` ($O(d)$) + `TTT-FK` Beats SOTA Transformer at `T = 4096`

> **Replacing UCLM v1–v3 as the primary architecture:** a single homogeneous `D4` recurrence ($S_t = e^{g_t} S_{t-1}(I - \tilde{\beta}_t k_t k_t^\top) + \tilde{\beta}_t v_t k_t^\top$, $\beta_t \in [0, 2]$, zero Transformer layers) paired with zero-train-cost prequential **`TTT-FK`** (`Kraft = 1`) and **`BayesProbationMemory2L`** (`B7` 1-shot revision). See [householder_wy.py](oracle/householder_wy.py), [phase2_householder_wy_design.md](reviews/phase2_householder_wy_design.md), and [bench_phase2_householder_gpu.json](experiments/research/results/bench_phase2_householder_gpu.json).

| Metric (`T = 4096`, `120 s` equal GPU wall-clock, `31.4M` iso-params, NVIDIA L4, Clean FineWeb-2 FR) | `ModernTransformer` (FA2 + RoPE + SwiGLU + FastMuon) | **`HouseholderWY_nh1`** (`O(d)`, **0 TF layers**) | Delta |
|---|---:|---:|---:|
| **Params** | `31,467,008` | **`31,319,232`** | `-0.47%` |
| **`val_bpc` raw (`T = 4096`)** | `1.8011` | **`1.6886`** (`127` vs `160` steps) | **`-0.1125 bpc`** |
| **`val_bpc` EMA-RMS (`T = 4096`)** | `1.8629` | **`1.7867`** | **`-0.0762 bpc`** |
| **With `TTT-FK` (`Kraft = 1`, `0` train cost)** | `1.7127` | **`1.6387`** (`-0.0825` free) | **`-0.0740 bpc`** |
| **`DiaBLa P2` (801 real noisy FR pairs)** | `2.1212` | **`2.0356`** | **`-0.0856 bpc`** |
| **Operator Speed vs FlashAttention-2 (`T = 4K / 8K`)** | `11.52 / 19.98 ms` | **`10.66 / 10.74 ms`** | **`1.08x` / `1.86x`** |
| **Inference State (`O(1)` vs `O(T)` KV at `4K / 32K`)** | `64.0 / 512.0 MB` | **`1.141 MB` flat** | **`56.1x` / `448.9x`** |
| **Unrestricted $S_5$ (`L = 512`, constructive 2L `n_h = 2`)** | fails `L > L_train` | **`512/512 (100.0%)`** (`orth = 3.5e-13`) | exact $O(d)$ |

*Honest note:* At short context `T = 1024` on L4, `ModernTransformer` remains faster and ahead (`1.4228` vs `1.5077` raw, `208` vs `162` steps); the crossover occurs between `1K` and `4K`, where `HouseholderWY` wins decisively on every quality metric, operator speed, and `O(1)` memory.

```bash
# Phase 2 N0 verification (fp64 ReWY <= 2.4e-15, bf16 512 reflections, S_5 512/512, O(1) decode)
uv run --project oracle python -u oracle/householder_wy.py --n0-only
```

---

## Architecture Overview

```text
  Raw UTF-8 bytes b_t (|V|=256) + Continuous x_num_t (48D, 0 if modality)
                     │
                     ▼  e_t = E_byte[b_t] + W_num * asinh(x_num_t)
         ┌───────────────────────┐
         │  MS-GDN Trunk + RoPE  │  (L(S) blocks, O(1) fast-weight state)
         └───────────┬───────────┘
                     ▼
         ┌───────────────────────┐     R loops (frozen-weight inference scaling)
         │  Shared Core F_theta  │◄───┐
         └───────────┬───────────┘    │  read/write/B7 Bayes-factor excess
                     │                │
                     ▼                ▼
         ┌────────────────────────────────────────┐
         │ Living Memory M_t (Ark-vMF, GL128 fp64)│ ──► Persistent Disk (.pt, 0.0 drift)
         │  + LODO-PY5 (114.8 MB) + C197 1GB SA-IS│     (2.11 MB RAM memmap, 0 leak)
         └───────────┬────────────────────────────┘
                     ▼
        Calibrated 4-State VNM Output (Kraft = 1.0): Answer | Loop | Ask | Abstain
```

---

## Headline Verified Results (`experiments/research/results/*.json`)

| Capability | Run / Scale | Verified Result | Source Artifact |
|---|---|---|---|
| **Frozen-Weight Depth Extrapolation (`P4`)** | `C187` `S=64` (`107k` params) | `T1_ood`: `0.028 (R=1) -> 0.361 (R=4) -> 1.000 (R=8)` | [c187_uclm.json](experiments/research/results/c187_uclm.json) |
| **Zero-Data Self-Play (`P2` + RK4 Physics)** | `C188` `S=64` (`122k` params) | AST comp ID `0.4583 (R=2)`, Physics RMSE `0.0560` vs. `0.3148` `MS-GDN` | [c188_uclm_p2.json](experiments/research/results/c188_uclm_p2.json) |
| **Cross-Modal `D4` Transfer (Lang/Tools/Phys)** | `C190` `S=64` (`117k` params) | `S1` law `1.000`, `S2` OOD `0.125->1.000 (R=1->4)`, `S3` B7 `1.000` (`BWT=0.0`) | [c190_multimodal_unified.json](experiments/research/results/c190_multimodal_unified.json) |
| **MDL Verified Lemma Consolidation** | `C192` `S=64` (`122k` params) | `810.4 -> 781.9` bits (`100%` duplicate/tautology reject), OOD `0.3333` (`BWT=0.0`) | [c192_mdl_lemma_lib.json](experiments/research/results/c192_mdl_lemma_lib.json) |
| **GPU Scaling (`16.4 -> 196.6 -> 590 MB`)** | `C194 S=512 Slice1` (`35.43M`, A100) | `Suite A FR`: `1.6237 -> 1.3682 -> 1.2851 bpc`, `HE+ = 0.6907`, `GSM8K = 0.7913` | [c194_uclm_S512_slice1.json](experiments/research/results/c194_uclm_S512_slice1.json) |
| **`1 GB Memmap` Prequential Hybrid (`0` Retrain)** | `C197 v2` (`S=512 12k + 1 GB`) | `FR 1.2993 bpc`, `Suite B BWT = 0.0` (`1.000` untouched), `P6 ECE = 0.0002` | [c197_hybrid_v2_1gb.json](experiments/research/results/c197_hybrid_v2_1gb.json) |
| **Backprop-Free VNM Head Calibration** | `C198 LOO-ROLL` (`9.17s` CPU) | `VNM 0.2361 -> 0.4444` (`100%` soluble), `0` `.backward()`, preserves `FR 1.8971` | [c198_looroll_bench.json](experiments/research/results/c198_looroll_bench.json) |
| **Unified `SpecSuite` (`0 if modality`)** | `C201` `S=64` (`193k` params) | `P5` `0.9500` (`100%` ceil), `P7` Phys `0.965` (`B7` `0.825`), `P10` OOD `1.000` (symb `R1`) | [c201_unified_spec.json](experiments/research/results/c201_unified_spec.json) |
| **Exact Lossless Kernel & Opt Speedup** | `C203` (`S=64/256/512`) | `1.168x–1.28x` train (`11.7k B/s`), `1.36x` inf, `4.0x` MTP VRAM (`128->32 MB`), `2.56e-6` parity | [c203_lossless_speedup.json](experiments/research/results/c203_lossless_speedup.json) |
| **Residual Causal Hourglass (`RCH-MSGDN`)** | `C205a` (`S=128/256`, `P=4`) | **`1.66x` train / `1.67x` inf (`S128`)**, **`1.834x` (`S256`)**, `mean4 -0.0688 bpc`, `ctx_sens 0.0992` | [c205_rch_chain_mtp.json](experiments/research/results/c205_rch_chain_mtp.json) |
| **Exact Speculative Byte Decoding** | `C206-1` (`S=512 Slice1`) | **`4.03x` CPU vs 1-pass AR (`92.1 B/s`)**, **`tau=5.26` / `4.87x` L4 proj.**, `TV_err=2.24e-16` | [c206_speculative_inference.json](experiments/research/results/c206_speculative_inference.json) |
| **`UCLM v3` Unified Stack (`C205a+C203+C206`)** | `UCLM v3` (`oracle/uclm_v3.py`) | **`1.90x` train / `2.08x` inf (`S128`)**, `mean4 2.2174`, **`2.51x` spec CPU (`3.94x` L4)**, `4x` MTP VRAM | [uclm_v3_bench.json](experiments/research/results/uclm_v3_bench.json) |

**Honest Limitations:** Pure-neural 2-hop revision still suffers untouched interference (`untouched_after = 0.0`, resolved at system level by `C197 v2`'s causal graph). Initial agent post-training (`C199` v1 on `S=512 Slice1`, `L4` GPU) lifted hybrid MCQ/BABILong scores (`BBH 0.50->0.75`, `BABILong qa1_0k 0.00->0.4167`, `PAWS-X FR 0.4167->0.5833`), **but** caused catastrophic neural forgetting without prose KL replay (`FR bpc 1.2851->8.4912`, `WT103 1.8398->7.6967`, `P6 VNM +0.2969->-1.1094` with `hall=0.75`, open-ended generation `0.0000`, `C206` speculative `tau=1.48–1.65` vs `4.72–5.26` on `Slice1`) due to unanchored GRPO and perturbing `ln_f` in `LOO-ROLL`; keeping `c194_UCLM_C193_S512_slice1.pt` as healthy reference for `UCLM v3` (`C205a + C203 + C206-1`). Finally, `C201` `P10` OOD accuracy is driven by the symbolic AST `R1` solver (`pure_neural = 0.05`).

---

## Local Agent CLI (CPU, Persistent `BWT = 0` Memory)

```bash
# Single-query inference
uv run --project oracle python oracle/uclm_agent_cli.py \
    --ckpt outputs/checkpoints/c194_UCLM_C193_S512.pt \
    --mem outputs/checkpoints/c194_UCLM_C193_S512_mem.pt \
    --prompt "En physique, la gravité est " --max-bytes 96

# Interactive session (/remember <fact> | /revise <fact> | /facts | /quit)
uv run --project oracle python oracle/uclm_agent_cli.py \
    --ckpt outputs/checkpoints/c194_UCLM_C193_S512.pt \
    --mem outputs/checkpoints/c194_UCLM_C193_S512_mem.pt
```

---

## Quick Reproduction

See [REPRODUCE.md](REPRODUCE.md) for full setup and dataset details.

```bash
# 1. Algebraic N0 invariants (fast CPU sanity checks, < 30s)
uv run --project oracle python -u oracle/c187_uclm.py --n0-only
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c193_frontier_arena.py --n0-only
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c197_hybrid_uclm_npm.py --n0-only

# 2. Full 17-benchmark qualitative + quantitative evaluation (1 GB hybrid memmap)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/eval_all_benchmarks.py \
    --hybrid-1gb --n-items 12 --gen-items 4 \
    --out experiments/research/results/c197_v2_samples_eval.json \
    --md-out outputs/benchmark_samples_report.md

# 3. Unified multi-modal SpecSuite (P3/P5/P7/P9/P10) & Semantic vMF (C200 v2)
uv run --project oracle python -u oracle/c201_unified_spec_core.py --s-width 64 --n-layers 2 --steps 1200
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 uv run --project oracle python -u oracle/c200_vmf_semantic_memory.py

# 4. Exact Speedups, Residual Causal Hourglass (C205a), and Lossless Speculative Decoding (C206-1)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c203_lossless_speedup.py --n0-only
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c205_rch_chain_mtp.py --n0-only
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c206_speculative_inference.py --n0-only

# 5. Unified UCLM v3 (N0 verification + CLI speculative generation + full benchmark)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/uclm_v3.py --n0-only
uv run --project oracle python -u oracle/uclm_v3.py --prompt "def sum_sq(xs):" --n-gen 12 --sample --temp 0.8

# 6. December 2026 Wave — O(1) Memory Runtime (Ring-KV + TTT-FK + Bayes_2L) & OpenAI Proxy
uv run --project oracle python -u oracle/o1_memory_runtime.py --n0-only
uv run --project oracle python -u oracle/o1_openai_proxy.py --n0-only
```

---

## December 2026 Research Wave — Scaling, Verified Negative Laws, Active Epistemics & $O(1)$ Memory

See [RESEARCH_LOG.md](RESEARCH_LOG.md) and [reviews/shannon_aistudio_swarm.md](reviews/shannon_aistudio_swarm.md) for full derivations and falsified hypotheses.

### Verified Positive Results

| Result | Hardware / Scale | Verified Measurement | Code & JSON Artifact |
|---|---|---|---|
| **Optimizer `L1` (`FastMuon` + `EmaRmsReadout`) & `B0_Gstack`** | A100-80GB (`FineWeb-2 FR` `160 MB`, `35.4M`, `T=1024`) | **`45.0%` MFU** (`B0_clean`), **`B0_Gstack`** (`L4/T256 -> L8/T1024`) **`1.27x`** excl / **`1.42x`** incl compile (`1.6700 bpc`, `DiaBLa 1.4048`, `d4 = 0.533` vs `0.202`) | [fast_optim.py](oracle/fast_optim.py), [proto1_fast_latent.py](oracle/proto1_fast_latent.py), [bench_v2_fast_active_gpu.json](experiments/research/results/bench_v2_fast_active_gpu.json) |
| **Active Epistemic Loop (`SVGP-FS-EFE`)** | Closed-loop Scenario `I` (`Noisy TV` + `B7` shift) | `disc = 8`, `tv_tail = 0.075` (vs `entropy = 1.0`), **`B7 = 1` step** (vs `80`), **`BWT = +0.0022`** | [proto2_svgp_efe.py](oracle/proto2_svgp_efe.py), [bench_v2_fast_active_gpu.json](experiments/research/results/bench_v2_fast_active_gpu.json) |
| **Clean FR + `BPE-dropout` + Self-Judging OpenCode (`v3`)** | NVIDIA L4 (`160 MB` clean FR, `360 s`, `700` steps) | **`1.2729 bpc`** (`-0.0235` vs raw `240 s`), **`mean_d4 = 0.7605`** (vs `0.4573`, eliminates `....`/CJK loops), emergent `<done>`/`<abstain>` (`self_done = 0.50`, `p6_abstain = 0.50`, `0` external verifier) | [data_cleanup.py](oracle/data_cleanup.py), [opencode_harness.py](oracle/opencode_harness.py), [bench_v3_clean_opencode_gpu.json](experiments/research/results/bench_v3_clean_opencode_gpu.json) |
| **Prequential `TTT-FK` + `RingKvCache` + `Bayes_2L` Runtime (`O(1)`)** | CPU `N0` (`0.041 s`) | `RingKvCache`: `mem(260) == mem(4096)` (`diff = 0.0`); **`TTT-FK`** (`Kraft = 1`, `err = 1.19e-7`, `0` train cost, `0` decay on $M$): rare token **`-12.44 bits`** (`15.0 -> 2.56`), stationary tax `-0.010` bit/tok; **`Bayes_2L`**: `50/50` 1-shot facts after `100` `Noisy TV`, `5/5` local `B7` revisions, `45/45` intact | [o1_memory_runtime.py](oracle/o1_memory_runtime.py), [reviews/shannon_aistudio_swarm.md](reviews/shannon_aistudio_swarm.md) |
| **Live `O(1)` Proxy on `Qwen4-35B-A3B` (8 GB RX 7600)** | Consumer AMD RX 7600 8 GB (`--ctx 4096`, `91.8 KB` overflow) | **Flat VRAM** (`6876 -> 6791 MiB`, `0 MiB` growth), **`9/12`** vs **`0/12`** stock (`6/6` early intact facts + `3/3` direct `B7` revisions; `0/3` cross-lingual FR->EN paraphrases under lexical hash) | [o1_openai_proxy.py](oracle/o1_openai_proxy.py), [bench_o1_qwen4_live.json](experiments/research/results/bench_o1_qwen4_live.json) |

### Verified Negative Results & Mathematical Obstructions (Equally Published)

- **Looped wall-clock illusion (`L1` control)**: earlier eager looped speedup vanished once `FastMuon` batching + vectorized EMA removed `~55 ms/step` overhead (`B0_opt 1.4994` vs `Poly_coda0 1.6034` at iso-60s A100; `Polyphase` retains better calibration `ECE 0.0114` vs `0.0191`). ([bench_polyphase_speed_run1_gpu.json](experiments/research/results/bench_polyphase_speed_run1_gpu.json))
- **Non-SGD deep-trunk obstruction**: Pitman–Koopman–Darmois (no finite sufficient statistic at depth $\ge 2$) + Baur–Strassen (`+75.5%` wall cost for 2nd backprop) + 2nd-order *lazy-trunk* collapse (synonym cosine `0.507 -> 0.273` when fast memory residual couples to $\phi_t$ during training). Kills dense `SW-OF` & coupled `H-EMDL`; motivates zero-train-cost `TTT-FK`. ([reviews/shannon_aistudio_swarm.md](reviews/shannon_aistudio_swarm.md))
- **Decisive A100 kills**: `Tangent-Muon` (`10.3x–27.6x` slower than compiled dense `FastMuon`, FP32 `cuSOLVER`, `max_orth_err = 0.0075`), `B0_Engram` (`0.75x`, *lazy-trunk* `+0.1356`), `B0_ScCpc` (`-0.0013` noise), and `SVGP` on frozen non-bi-Lipschitz LM embeddings (`OOD F/A = 1.013`, `H(p) 0.805 >> SVGP 0.422`). ([bench_v2_fast_active_gpu.json](experiments/research/results/bench_v2_fast_active_gpu.json))

