# Spinor Research — Sovereign Unified `BW-vMF-CRP` (`O(1)` Memory, `140 Kt/s` Tensor-Core Chunk Scan, OOD Reasoning & Active Search)

Research codebase exploring compact geometric sequence architectures on spherical and orthogonal manifolds:
1. **Sovereign Unified `BWVMFChunkLM`** (`oracle/bw_vmf_chunk.py` + `oracle/bw_vmf_kernels.py`): strictly `O(1)`-state non-linear associative memory with **chunk-parallel Tensor-Core scan (`B = 64`)**, **Triton `B1` (`53.4×` fwd / `6.2×` bwd)**, **CUDA SRAM `B2` (`1.94×` vs cuSOLVER)**, **Full-64 `CUDAGraph`**, **1 dimensionless constant ($\kappa = 8.0$)**, **0 legacy imports**, **multimodal `inputs_embeds`**, and **zero-shock `expand_capacity` (`|Δlogits₀| = 1.19e-7`)**:
   - **Long-context French Prose (`T = 4096`, `35.5M` iso-params, `240 s`, A100-80GB)**: **`139.9 Kt/s`** (`19.2×` vs sequential scan `7.3 Kt/s`), **`1.3137 bpc`** (`1.2838` with `E2_ep_latent`, beating `UnifiedODLM` at iso-tokens `1.4770` vs `1.4877`), **`DiaBLa P2 = 1.6548`** (tied with `ModdedNanoGPT` `1.6534` using `2.8×` fewer tokens), **`W8A8 = +0.0056`** (`36.22 dB`), **`mean_d4 = 0.9945`**, **`6.062 MiB` flat decode state `T = 4K → 8K`**.
   - **Algorithmic OOD Extrapolation (`CLRS Sink-Color N = 36`, `d = 0..5 → 7..16`, `2.56M`, `4` seeds × `4000` steps, A100-40GB)**: **`4/4` seeds converged**, **`ID = 96.42% ± 1.92%`**, **`OOD (d = 7..16) = 97.12% ± 0.64%`** (`+14.2 pp` over `O(T²)` `NoRoPE+τ` Transformer `83.0%` and `+81.3 pp` over `Householder-WY` `15.9%`), `0.72 GB` VRAM.
   - **Unified Active Search (`oracle/active_search_bw_vmf.py`, `Debug-Causal-Sandbox N1`, real Python subprocesses, 3 seeds)**: `Bellman-EVOI (H = 2)` + 1-equation `R-SafeBayes` reaches **`0.701 ± 0.008` OOD net utility (`97.1%` of Bayes optimum `0.7225`)** vs `GRPO` (`0.017`) and `BALD` (`0.065`), **`0.0%` Noisy TV**, **`100.0%` P6 abstention (`ECE = 0.020`)**, **`B7 = 1.0` step**, **`0.0%` suboptimal tool calls**.
2. **`UnifiedODLM`** (`oracle/unified_od_lm.py`): homogeneous **`Householder-WY`** in $O(d_h)$ $\times$ **`Gnomonic-Klein`** retraction on $S^{d_s-1}$ (`0` `RMSNorm`, lossless `W8A8`, `1.07 MiB` flat decode state).
3. **Sequential `BW-vMF-CRP`** (`oracle/bw_vmf_crp.py`): original persistent `r=1` / read-only `r >= 2` prototype (`4/4` seeds `98.44% ± 0.48%` OOD, `r(d, K) = +0.871` on `CLRS N=36`).

Every positive result and every negative ablation below is backed by runnable code, deterministic `N0` invariant tests, independent code audits (`reviews/`), and raw JSON artifacts (`experiments/research/results/`).

---

## Core Ideas & Unified Architecture

### 1. Sovereign `BWVMFChunkLM` (`oracle/bw_vmf_chunk.py`, `oracle/bw_vmf_kernels.py`)
A single `O(1)`-in-$T$, `SO(d_h)`-equivariant non-linear associative memory with fixed capacity `M = 64` slots per head (`0` `RMSNorm`, `0` `RoPE`, `0` `conv1d`, `0` hard thresholds, `1` dimensionless constant $\kappa = 8.0$):

1. **Canonical Projective Hemisphere Retraction & Klein-Ball FFN (`C1`):**
   $$\mathrm{Exp}_S(x, v) = \frac{x + v_\perp}{\|x + v_\perp\|_2}, \qquad \hat{h}_{\mathrm{ff}} = \frac{h_{\mathrm{ff}}}{\sqrt{1 + \mathrm{mean}(h_{\mathrm{ff}}^2)}}$$
   Eliminates antipodal cut-locus plateaus under Muon, guarantees exact unit-sphere norms (`1.8e-7` drift), and caps FFN outliers (`W8A8 +0.0056`, `36.22 dB`).
2. **Unified Poisson Presence & Exact vMF Mixture-vs-Null Bayes Factor (`C2` + `pres + K_eff`):**
   - Unified presence weight $\mathrm{pres}_m = 1 - e^{-c_m}$ in both read (Eq. 1) and assignment (Eq. 2).
   - Birth log-evidence $l_{\mathrm{birth}} = \log(K_{\mathrm{eff}} + 1) + \frac{\tau^2}{2 d_h} + \log\alpha_{\mathrm{CRP}}$ with $K_{\mathrm{eff}} = \sum_m \mathrm{pres}_m + \sum_{j < i} g_j \le M + B$.
   - Eviction $\log(1 - a_{\mathrm{evict}})$ strictly gated by $p_{\mathrm{birth}}$ with additive slot counts and pure causal local reads.
3. **Chunk-Parallel Tensor-Core Scan (`B = 64`) + GPU Kernel Stack (`B1` / `B2` / `CUDAGraph`):**
   - **Triton `B1`** (`bw_vmf_nilp_assign_fwd` / `bwd`): exact nilpotent lower-triangular assignment in SRAM (`0.073 ms` fwd = `53.4×` vs ref `3.58e-7`; `0.063 ms` bwd = `6.2×` `1.43e-6`).
   - **CUDA SRAM `B2`** (`bw_vmf_cholesky_trsm_64_cuda`, plus pure-Triton `B2` fallback): CUDAGraph-safe Cholesky-TRSM whitener update (`0.096 ms` CUDA / `0.106 ms` Triton vs `0.186 ms` cuSOLVER, `5.41e-6` parity), updated at chunk `0` (`t = 64`) and every `prec_update_every` chunks.
   - **Full-64 per-layer `CUDAGraph`** (`_ChunkScanGraphRunner`): eliminates vCPU host-dispatch bottlenecks (`3.54e-7` fwd / `1.53e-5` bwd parity).
4. **Zero-Shock Online Capacity Growth (`expand_capacity`):**
   Isometric width/head expansion (`new_n_heads`, `new_d_ff`) with one-way active incoming weights and zero outgoing projection (`|Δlogits₀| = 1.19e-7`, non-zero step-1 gradients on new parameters) ready for Guided Capacity Expansion.

### 2. Unified Active Search (`oracle/active_search_bw_vmf.py`)
Built directly on `BWVMFChunkLM` spherical states: **1-equation `R-SafeBayes` posterior update** (tempered likelihood + Fixed-Share `B7` regime recovery) coupled to exact **`Bellman-EVOI (H = 2)`** lookahead over real tools, clarification questions, answers, and abstention (`P6`).

---

## Key Verified Results (A100 GPU & CPU)

### A. Long-Context French Prose (`FineWeb-2 FR`, `T = 4096`, `35.5M` iso-params, A100)
Sources: [bench_meta_klein_gdn_prose_4k_phase_gpu.json](experiments/research/results/bench_meta_klein_gdn_prose_4k_phase_gpu.json), [bench_klein_gdn_prose_4k_isotok_gpu.json](experiments/research/results/bench_klein_gdn_prose_4k_isotok_gpu.json), [bench_bw_vmf_step1_loxo_prose_n2_gpu.json](experiments/research/results/bench_bw_vmf_step1_loxo_prose_n2_gpu.json), [bench_bw_vmf_keff_prose_n2_gpu.json](experiments/research/results/bench_bw_vmf_keff_prose_n2_gpu.json).

| Arm | Budget | Throughput | `FineWeb 4K` (`bpc`) | `bpc_early` / `first_rare` | `DiaBLa P2` (`noisy / norm`) | `W8A8 Δ` (`min / mean SQNR`) | `mean_d4` | Decode State (`T = 8192`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`M1_meta_klein_gdn`** (`Meta-Klein-GDN` multi-clock latent-idea router, `91.7%` Macro skip, `0` thresholds) | `44.56M` tok (`680` st, `240 s` 40GB) | `185.5 Kt/s` (`14.8 GB`, `xg=0`) | `1.3098` (`1.2773` + `E2`) | `1.5094 / 1.4925` | **`1.6201 / 1.5363`** | **`+0.0005`** (`16.88 / 37.87 dB`) | **`0.9945`** | **`2.004 MiB` flat (`O(1)`)** |
| **`G1_klein_gdn_8l`** (`Spherical RKHS Klein-Hadamard GDN WY`, `D=128`, `Loxo-Rel`, `0` `RMSNorm`/`conv1d`) | **`93.65M` tok** (`1,429` st, exact iso-tok vs `A0`) | **`268.3 Kt/s`** (A100-40GB `mbs=8`, `13.1 GB`, `xg=0`) | `1.2200` (`1.2035` + `E2`) | **`1.4652 / 1.4205`** | **`1.5326 / 1.4505`** (`-0.121/-0.146` vs `A0`!) | **`+0.0010`** (`23.45 / 37.48 dB`) | **`1.0000`** | **`2.00 MiB` flat (`O(1)`)** |
| `A0_modded_gpt_sota` (RoPE + QK-Norm + ReLU² + FA2) | `93.65M` tok (`1,429` st, `240 s` 80GB) | `390.0 Kt/s` | **`1.1926`** (`1.1864` + `E2`) | `1.5057 / 1.4612` | `1.6534 / 1.5963` | `+0.0020` (`15.07 / 35.27 dB`) | `0.8251` | `128.0 MiB` (`O(T)`) |
| `A8_bw_vmf_chunk_8l` (Sovereign `BW-vMF-CRP` `B=64, M=64`, Step 1 Option B) | `32.51M` tok (`496` st, `240 s` 80GB) | `135.2 Kt/s` | `1.3184` (`1.4262` @ `24.4M`) | `1.5414 / 1.5013` | `1.6685 / 1.5867` | `+0.0060` (`10.63 / 35.80 dB`) | `0.9809` | `6.062 MiB` flat (`O(1)`) |
| `A6_bw_vmf_8l` (Sequential token-by-token `C=128`, baseline) | `1.8M` tok (`27` st, `240 s`) | `7.3 Kt/s` | `1.9130` | — | `2.027 / 2.006` | `+0.0004` | — | `3.03 MiB` flat (`O(1)`) |

- **`Meta-Klein-GDN` (`oracle/meta_klein_gdn.py`)**: emergent `10.2×` latent-idea compression (`p_mean = 0.0981`, `z_rate = 0.0979` via exact phase-integrator `cumsum(p_t)` with `0` arbitrary thresholds, **`91.7%` Macro skip** in `O(1)` `step_decode`), all-time record `W8A8 +0.0005` (`37.87 dB`), `Needle 4K = +0.0885`, and `DiaBLa 1.6201 / 1.5363` (ahead of `ModdedNanoGPT` using `2.1×` fewer tokens). Varlen `fla` overhead keeps throughput at `185.5 Kt/s` (`val_bpc = 1.3098`).

- **`G1-Klein-GDN` (`oracle/klein_gdn.py`)**: beats `ModdedNanoGPT` at exact iso-tokens (`93.65M`) on **`DiaBLa P2` (`1.5326 / 1.4505` vs `1.6534 / 1.5963`, `-0.121/-0.146 bpc`)**, **`bpc_early` (`1.4652` vs `1.5057`)**, **`first_rare` (`1.4205` vs `1.4612`)**, **`W8A8` (`+0.0010`, `min SQNR 23.45 dB` vs `15.07 dB`)**, **`mean_d4` (`1.0000` vs `0.8251`)**, zero chunk-boundary seam (`pos1_3 = 3.251` vs `pos16_63 = 3.267`), and flat `2.00 MiB` `O(1)` state (`64×` smaller at `8K`). Open prose gaps vs `O(T)` KV cache: `val_bpc` (`1.2200` vs `1.1926`), `repeat_rare` (`-0.1028` vs `+0.1405`), and `Needle 4K` (`+0.0937` vs `+1.0904`, partial copy `"5734" -> "\n57"`).
- **On `CLRS N=36` (`bench_klein_gdn_clrs_t7_gpu.json`, 4 seeds × 4000 steps)**: `T7_klein_gdn_fp` (`2.54M`) breaks out of the linear `Householder-WY` ceiling (`15.9%` OOD) on **`s=1` (`ID = 87.2%`, `OOD = 56.6%`, `K40_id = 76.0%`, `r(d,K) = +0.898`)**, while `3/4` seeds stalled at the `step 1000` jump under sparse `b_beta = -3.5` and `2/5` `NoPE` heads (`4`-seed mean `ID = 46.1%`, `OOD = 32.3%`) — still behind `BW-vMF-CRP` `T6` (`4/4` `97.12%` OOD).

### B. Algorithmic OOD Extrapolation (`CLRS Sink-Color N = 36`, `d = 0..5 → 7..16`, `4` seeds × `4000` steps, A100-40GB)
Sources: [bench_bw_vmf_clrs_t6_sovereign.json](experiments/research/results/bench_bw_vmf_clrs_t6_sovereign.json), [bench_bw_vmf_clrs_t5b_bnull035.json](experiments/research/results/bench_bw_vmf_clrs_t5b_bnull035.json), [bench_mars_a100_n2.json](experiments/research/results/bench_mars_a100_n2.json) (`~2.56M` iso-params, `n_eval = 128`).

| Arm | State | Seeds `> 90%` OOD | `ID` (`d=0..5`) | `OOD` (`d=7..16`) | `K40_ood` (`40` loops) | Speed / VRAM |
|---|---|---:|---:|---:|---:|---:|
| **`T6_bw_vmf_sovereign_fp`** (Sovereign `BWVMFChunkLM`, `K_max=18`) | **`O(1)`** | **`4 / 4` (100%)** | **`96.42% ± 1.92%`** (med `97.2%`) | **`97.12% ± 0.64%`** (med `97.3%`) | **`86.67% ± 7.15%`** (med `89.9%`) | **`127.5 ms/st` / `0.72 GB`** |
| `T5_bw_vmf_persist_bnull_fp` (Sequential `BW-vMF-CRP`, adaptive) | `O(1)` | `4 / 4` (100%) | `99.22% ± 0.36%` | `98.44% ± 0.48%` | `97.61% ± 0.76%` | `136.1 ms/st` / `2.02 GB` |
| `T0_gpt_norope_learntau` (`No RoPE` + learned $\tau$, `2000` steps) | `O(T²)` | `1 / 2` (`s0`) | `99.9%` (`s0`) | `83.0%` (`s0`) | `82.2%` (`s0`) | `102 ms/st` |
| `T1_householder_wy_fp` (`Householder-WY` + `Gnomonic-Klein`) | `O(1)` | `0 / 4` | `21.4%` | `15.9%` | `15.4%` | `140.8 ms/st` |

- Note: In the archived `T6` JSON, `acc_ood_adapt` (`17.6%`) was affected by an axis-stacking bug (`dim=1` vs `dim=0`) in `BWVMFChunkLM.forward_adaptive`'s `vel_trace`, fixed locally right after the run (`oracle/bw_vmf_chunk.py`); GPU re-evaluation of the adaptive halt curve on `T6` remains open.

### C. Unified Active Search (`Debug-Causal-Sandbox N1`, real Python subprocesses, `3` seeds)
Source: [bench_active_search_n1.json](experiments/research/results/bench_active_search_n1.json) (Dual-Neon [design](reviews/active_search_bw_vmf_neon_design.md) & [audit](reviews/active_search_bw_vmf_neon_audit.md)).

| Arm | `OOD Net Utility` (Bayes opt `0.7225`) | `ID Net Utility` | `Noisy TV Rate` | `P6 Abstain` | `ECE OOD` | `B7 Recovery` | `Suboptimal Tool` | `Unnecessary Tool` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C_bw_vmf_evoi_sb`** (`Bellman-EVOI H=2` + `R-SafeBayes`) | **`0.701 ± 0.008` (`97.1%`)** | **`0.659 ± 0.079`** | **`0.0%`** | **`100.0%`** | **`0.020`** | **`1.0` step** | **`0.0%`** | `13.3%` |
| `B_bald_curiosity` (BALD info gain) | `0.065 ± 0.273` | `0.494 ± 0.074` | `49.2%` | `77.8%` | `0.042` | `1.0` step | `0.0%` | `10.0%` |
| `A_tool_rl_fair` (GRPO tool RL) | `0.017 ± 0.024` | `0.017 ± 0.024` | `0.0%` | `100.0%` | `0.0003` | `1.0` step | `0.0%` | `0.0%` |

### D. Active Verification & Weight Internalization (`PySynth-Repair`, real Python AST verifier, `10.27M` vs `10.25M` `ModdedNanoGPT`, A100-80GB)
Sources: [bench_active_internalization_v2_gpu.json](experiments/research/results/bench_active_internalization_v2_gpu.json), [oracle/pysynth_env.py](oracle/pysynth_env.py), [oracle/active_internalization.py](oracle/active_internalization.py) (Dual-Neon [design](reviews/active_internalization_neon_design.md) & [audit](reviews/active_internalization_neon_audit.md), pre-GPU [XHigh](reviews/active_internalization_pre_gpu_xhigh.md) & [Neon](reviews/active_internalization_pre_gpu_neon.md)).

| Arm | Backbone (`params`) | `Acc_A` | `Acc_B` | `Acc_C` | `TypeII` (hidden rule) | `Noisy TV` | `P6 Abstain` | `ECE` | `BWT` | `ms/ep` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`T3`** (Full `Meta-Klein` + vMF-EM + Internalization) | **`Meta-Klein-GDN`** (`10.27M`) | `56.2%` | **`73.4%`** (`+37.5` vs `T2`) | `12.5%` | `29.7%` | **`0.0%`** | **`100.0%`** | `0.079` | **`+0.109`** | **`144.4`** |
| **`T4`** (`Meta-Klein` + Laplace + Internalization) | **`Meta-Klein-GDN`** (`10.27M`) | **`64.1%`** | **`73.4%`** | **`15.6%`** | **`31.2%`** | **`0.0%`** | **`100.0%`** | **`0.053`** | **`+0.068`** | `145.3` |
| `T2` (Active frozen `C0`, no internalization) | `Meta-Klein-GDN` (`10.27M`) | `42.2%` | `35.9%` | `7.8%` | `29.7%` | `0.0%` | `100.0%` | `0.122` | `+0.000` | `134.8` |
| `T1` (Passive self-train, no verifier) | `Meta-Klein-GDN` (`10.27M`) | `92.2%` | `60.9%` | `4.7%` | `1.6%` | `0.0%` | `0.0%` | `0.683` | `-0.031` | `52.1` |
| `T5` (Transformer baseline, identical loop) | `ModdedNanoGPT` (`10.25M`) | `0.0%` | `32.8%` | `0.0%` | `0.0%` | `0.0%` | `100.0%` | `0.172` | `-0.031` | `453.5` |

- `Meta-Klein-GDN` (`T3/T4`) discovers `178/256` (`69.5%`) unseen `Family B` Python programs, boosts `Acc_B` by `+37.5 pp` via weight internalization with **positive backward transfer (`BWT = +0.109`)**, beats iso-parameter `ModdedNanoGPT` (`T5`) by `+40.6 pp` on `Acc_B` / `+29.7 pp` on hidden-rule `TypeII`, and runs **`3.14×` faster** (`144.4` vs `453.5 ms/ep`). Open work: lowering external calls on mastered families (`ExtI = 1.45–1.98`) and unlocking deeper `C → D → E` composition via subroutine chunking + decoupled verbatim loss $\mathcal{L}_\omega$.

---

## Repository Layout

```text
docs/
  MODEL_SPEC.md                     Normative mathematical specification (D1–D5, P1–P12, B1–B7)
oracle/
  bw_vmf_chunk.py                   Sovereign unified BWVMFChunkLM (C1–C3, pres+K_eff, Full-64 CUDAGraph, expand_capacity)
  bw_vmf_kernels.py                 Triton B1 (fwd/bwd), CUDA SRAM B2 & Triton B2 fallback kernels
  active_search_bw_vmf.py           Unified Bellman-EVOI (H=2) + 1-eq R-SafeBayes active search
  bench_active_search_n1.py         Real Python subprocess sandbox benchmark (N1)
  bw_vmf_crp.py                     Sequential O(1) BW-vMF-CRP prototype (T4/T5 baseline)
  householder_wy.py                 O(d_h) Householder-WY operator + Triton 2+2 kernel
  unified_od_lm.py                  UnifiedODLM (WY × Gnomonic-Klein S^{d_s-1}) & ModdedNanoGPTCore
  geodesic_fixed_point.py           Adaptive fixed-point looped models (0 halting params)
  active_geodesic_field.py          Spherical RFF Laplace-Newton + Fixed-Share + O(1) EVOI search
  exp_harness.py, lm_eval_suite.py  Shared seeding, LR, bpc, W8A8 SQNR, generation & decode-memory probes
  bench_*.py / test_*.py            Reproducible CPU/GPU benchmarks and deterministic N0 unit tests
experiments/research/results/       Strict JSON benchmark results (with real good/bad samples)
reviews/                            Independent pre-GPU and post-run mathematical & code audits
```

---

## Quickstart & Verification

Requires Python 3.13+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# Run sovereign N0 invariant and regression tests (28 tests)
uv run --project oracle --with pytest pytest -q \
    oracle/test_bw_vmf_kernels.py \
    oracle/test_bw_vmf_chunk.py \
    oracle/test_active_search_bw_vmf.py

# Reproduce Active Search N1 real Python sandbox benchmark (CPU, 3 seeds)
uv run --project oracle python -u oracle/bench_active_search_n1.py \
    --seeds 0,1,2 --out experiments/research/results/bench_active_search_n1.json

# Reproduce Sovereign CLRS N=36 4/4 OOD proof (GPU A100)
uv run --project oracle python -u oracle/bench_bw_vmf_clrs.py \
    --device cuda --scale gpu --arms T6_bw_vmf_sovereign_fp \
    --seeds 0,1,2,3 --steps 4000 --batch-size 32 --lr 1.5e-3 --use-triton

# Reproduce Sovereign 4K French prose shootout at 140 Kt/s (GPU A100)
uv run --project oracle python -u oracle/bench_bw_vmf_prose_n2_gpu.py \
    --arms A8_bw_vmf_chunk_8l --seq-len 4096 --micro-batch-size 16 \
    --eff-tokens-per-step 65536 --chunk-size 64 --prec-update-every 2 \
    --wall-s 240 --seed 0
```

## License

MIT — see [LICENSE](LICENSE).
