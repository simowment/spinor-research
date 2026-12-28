# Spinor Research — Geometric $O(1)$ Memory (`BW-vMF-CRP` & `Householder-WY`) and Adaptive Fixed-Point Reasoning

Research codebase exploring compact geometric sequence architectures on orthogonal and spherical manifolds:
1. **`BW-vMF-CRP`** (`oracle/bw_vmf_crp.py`): strictly `O(1)`-state non-linear associative memory with bounded relaxed whitening on $(S^{d_h-1})^H$ and fused SRAM Triton kernels — achieves **`4/4` seeds at `98.44% ± 0.48%` OOD** (`3.2×` depth extrapolation, `r(d, K) = +0.871`, up to `+0.964`) on `CLRS Sink-Color (N=36)`, beating an iso-parameter $O(T^2)$ `NoRoPE+τ` Transformer (`83.0%`) by **`+15.4 pp`**.
2. **`UnifiedODLM`** (`oracle/unified_od_lm.py`): homogeneous **`Householder-WY`** in $O(d_h)$ $\times$ **`Gnomonic-Klein`** retraction on $S^{d_s-1}$ (`0` `RMSNorm`, lossless `W8A8`, `1.07 MiB` flat decode state, beats `ModdedNanoGPT` on noisy dialogue `DiaBLa P2`).
3. **Intrinsic Adaptive Fixed-Point Reasoning** (`oracle/geodesic_fixed_point.py`, `oracle/bw_vmf_crp.py`) without learned halting parameters or reasoning tokens.
4. **Active Geodesic Inference** (`oracle/active_geodesic_field.py`) with `O(1)` multi-step EVOI Tree Search.

Every positive result and every negative ablation below is backed by runnable code, deterministic `N0` invariant tests, independent code audits (`reviews/`), and raw JSON artifacts (`experiments/research/results/`).

---

## Core Ideas & Architecture

### 1. `BW-vMF-CRP` (`oracle/bw_vmf_crp.py`)
A strictly `O(1)`-in-$T$, `SO(d_h)`-equivariant non-linear associative memory with fixed capacity `M = 64` slots (`48.5 KB` FP32 state per head in SRAM, zero `RMSNorm`, zero `RoPE`), governed by 3 equations and 2 dimensionless constants ($\cos_0 = 0.65, \kappa = 8.0, \gamma = 1/(\kappa M)$):

1. **Read-BEFORE-Write with learned per-head null threshold $b_{\text{null}} = 2\tanh(0.5\,\theta_{\text{null}})$:**
   $$s_q[m] = \frac{K_m^\top P q_t}{\sqrt{(K_m^\top P K_m)(q_t^\top P q_t)}}, \qquad a_t = \frac{c_m e^{\tau s_q[m]}}{\sum_j c_j e^{\tau s_q[j]} + e^{\tau b_{\text{null}}}}, \qquad y_t = \sum_m a_t[m]\, V_m$$
2. **Match-or-Birth routing & smooth surprise $\sigma_t = 1 - \exp(-\tfrac{1}{2}\kappa\|\hat{v}_t - v_t\|^2)$:**
   Exact algebraic stick-breaking recycling with zero zombie slots and detached occupancy priors.
3. **Contracting slot EMA + bounded relaxed whitening $P_t \in (0, I]$:**
   $$\tilde{P}_t = (1 - \gamma g_{\text{eff}}) P_{t-1} + \gamma g_{\text{eff}} I, \qquad P_t = \tilde{P}_t - \frac{\kappa g_{\text{eff}}}{1 + \kappa g_{\text{eff}} k_t^\top \tilde{P}_t k_t} (\tilde{P}_t k_t)(\tilde{P}_t k_t)^\top$$
   With **persistent `r = 1` memory / read-only `r >= 2` pondering** for looped reasoning, and **`O(T/C)` chunked SRAM checkpointing** (`_BWVMFCRPChunkedAutogradFn`) for long contexts (`T = 4096+`, exact `0.0` forward / `9.54e-7` backward parity vs unchunked scan).

### 2. `UnifiedODLM` (`oracle/unified_od_lm.py`)
Homogeneous `O(1)`-state linear-time sequence backbone combining **`Householder-WY`** in $O(d_h)$ (`oracle/householder_wy.py`, Triton `2+2` + `fla`) with **`Gnomonic-Klein`** depth integration on $S^{d_s-1}$ and Klein-ball $\Pi_1$ outlier bounding.

### 3. Active Geodesic Inference (`oracle/active_geodesic_field.py`)
Zero-table, zero-threshold active inference head built on bi-Lipschitz spherical RFF features `[h_t, α·x0_t]`, rank-1 Multinomial Softmax Laplace-Newton updates with exact Joseph PSD covariance, sharpness-gated Fixed-Share (`B7` regime switches), and **`O(1)` multi-step EVOI Tree Search**.

---

## Key Verified Results (A100 GPU & CPU)

### A. Algorithmic OOD Extrapolation (`CLRS Sink-Color`, `N = 36`, `d = 0..5 → 7..16`, `4` seeds × `4000` steps, A100-40GB)
Sources: [bench_bw_vmf_clrs_t5b_bnull035.json](experiments/research/results/bench_bw_vmf_clrs_t5b_bnull035.json), [bench_bw_vmf_clrs_t4_persist.json](experiments/research/results/bench_bw_vmf_clrs_t4_persist.json), [bench_mars_a100_n2.json](experiments/research/results/bench_mars_a100_n2.json) (`~2.56M` iso-params, `n_eval = 128`, pre-GPU audits: [design](reviews/bw_vmf_crp_dual_neon_design.md), [T4 Neon](reviews/bw_vmf_persist_pre_gpu_neon.md), [T5 Neon](reviews/bw_vmf_t5_bnull_pre_gpu_neon.md), [T5 postmortem](reviews/bw_vmf_t5_postmortem_neon.md)).

| Arm | State | Seeds `> 90%` OOD | `ID_adapt` (`d=0..5`) | `OOD_adapt` (`d=7..16`) | `K40_ood` (`40` loops) | `r(d, K_halt)` | Speed / VRAM (`k=7`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`T5_bw_vmf_persist_bnull_fp`** (`BW-vMF-CRP` persistent + learned $b_{\text{null}}$, init `0.35`) | **`O(1)`** | **`4 / 4` (100%)** | **`0.9922 ± 0.0036`** (med `0.9916`) | **`0.9844 ± 0.0048`** (med `0.9864`) | **`0.9761 ± 0.0076`** (med `0.9737`) | **`+0.871 ± 0.057`** (max **`+0.964`**) | **`136.1 ms/st` / `2.02 GB`** |
| `T4_bw_vmf_persist_fp` (`BW-vMF-CRP` persistent, fixed $b_{\text{null}}=0.65$) | `O(1)` | `3 / 4` | `0.839` (med `0.990`) | `0.812` (med `0.981`) | `0.785` (med `0.945`) | `+0.755` | `134.8 ms/st` / `2.02 GB` |
| `T0_gpt_norope_learntau` (`No RoPE` + learned $\tau$, `2000` steps) | `O(T²)` | `1 / 2` (`s0`) | `0.999` (`s0`) | `0.830` (`s0`) | `0.822` (`s0`) | `+0.909` (`s0`) | `102 ms/st` |
| `T1_householder_wy_fp` (`Householder-WY` + `Gnomonic-Klein`) | `O(1)` | `0 / 4` | `0.214` | `0.159` | `0.154` | `+0.02` | `140.8 ms/st` |

- Trained strictly on depths `d = 0..5` (`k ∈ [6, 8]`, zero halting parameters, zero intermediate supervision), **`T5_bw_vmf_persist_bnull_fp`** achieves **`97.66%–98.83%` OOD accuracy across all 4 seeds** up to `d = 16` (`3.2×` training depth) while self-scaling compute linearly with graph depth (`d0: 5.3–9.7` ticks → `d16: 19.4–21.5` ticks; `s=1: r = +0.9641`).
- Exact streaming `O(1)` parity (`< 1e-5` vs `forward_equilibrium`), strict causality (`0.0`), and CUDA Triton SRAM parity (`fwd = 6.26e-7`, `bwd = 2.74e-6`).

### B. Long-Context French Prose & Noise (`35.5M` iso-params, `FineWeb-2 FR`, `T = 4096`, `240 s` iso-wall-clock, A100-40GB)
Sources: [bench_bw_vmf_prose_n2_gpu.json](experiments/research/results/bench_bw_vmf_prose_n2_gpu.json) (`240 s`, `mbs = 16`, `C = 128`, pre-GPU audits: [Neon](reviews/bw_vmf_prose4k_pre_gpu_neon.md), [XHigh](reviews/bw_vmf_prose4k_pre_gpu_xhigh.md)) & [bench_unified_vs_modded_n2_gpu.json](experiments/research/results/bench_unified_vs_modded_n2_gpu.json).

| Arm | Params | Steps (`240 s`) | Throughput | `FineWeb 4K` (`bpc`) | `repeat_rare` gain | `Needle 4K` (`Δ bits TF`) | `DiaBLa P2` (`noisy / norm`) | `W8A8 Δ bpb` | Decode State (`T = 8192`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_modded_gpt_sota` (RoPE + QK-Norm + ReLU² + FA2) | `35.52M` | `1,424` | **`388.8 Kt/s`** | **`1.1915`** | **`+0.1531`** | **`+1.455`** | `1.673 / 1.611` | `+0.0022` | `128.0 MiB` (`O(T)`) |
| `A2_unified_gk_8l` (`WY` + `Gnomonic-Klein` $S^{63}$) | `35.51M` | `1,029` | `280.8 Kt/s` | `1.2513` | `-0.1601` | `+0.044` | **`1.603 / 1.525`** | **`+0.0002`** | **`1.07 MiB` flat (`O(1)`)** |
| `A6_bw_vmf_8l` (`BW-vMF-CRP` chunked `C=128`, pure) | `35.55M` | `27` | `7.3 Kt/s` | `1.9130` | `-1.0466` | `-0.010` | `2.027 / 2.006` | `+0.0004` | **`3.03 MiB` flat (`O(1)`)** |
| `A7_bw_vmf_conv_8l` (`BW-vMF-CRP` + causal `conv1d k=4`) | `35.50M` | `27` | `7.3 Kt/s` | `1.9157` | `-1.0518` | `-0.007` | `2.035 / 2.012` | **`+0.0002`** | **`3.10 MiB` flat (`O(1)`)** |

- **`UnifiedODLM` (`A2`)** beats `ModdedNanoGPT` on noisy dialogue (`DiaBLa P2`: `1.603` vs `1.673`), `W8A8` quantization (`+0.0002` vs `+0.0022`), and flat `O(1)` decode memory (`1.07 MiB` vs `128.0 MiB` at `8K`).
- **`BW-vMF-CRP` (`A6`/`A7`) at `T = 4096`**: exact chunked Triton parity (`chunk_vs_full_fwd = 0.0`, `bwd = 9.54e-7`), zero recompilations (`xg = 0`), `1.2e-7` sphere drift, `+0.0002` `W8A8`, and `3.03 MiB` flat `O(1)` state (`42×` smaller than GPT KV cache at `T = 8192`). **Open hardware bottleneck measured:** running `8` layers of sequential token-by-token FP32 associative updates caps training throughput at `7.3 Kt/s` (`38×–53×` slower than chunk-parallel Tensor Core `FLA`/`FA2`), limiting `240 s` training to `27` steps. Block-parallel Tensor Core `BW-vMF-CRP` or hybrid `Householder-WY + BW-vMF-CRP` routing is the clear next step for long-context prose.

### C. Active Geodesic Field (`oracle/active_geodesic_field.py`, CPU `N1`)
Source: [bench_active_geodesic_n1.json](experiments/research/results/bench_active_geodesic_n1.json) ([audit](reviews/active_geodesic_n1_v2_audit.md)).
- **`0 / 960` false `B7` resets** across 20 seeds of uniform i.i.d. Noisy TV (`max_delta = 0.0031`, `EVOI = 0.0000`, `min_eig(Σ) = 0.144 > 0`).
- **Online `O(1)` Multi-Step (`H = 3`) Tree Search (`2,880 B` flat state):** `O1_EVOI_TreeSearch` (`mean = +1.12`, `fin5 = +1.50`) causally beats `BestFirst_NoEVOI` (`-0.17`), `BestFirst_Entropy` (`-0.50`), `Greedy_H1` (`+0.50`), and `UniformRandom` (`fin5 = -0.37`).
- **Passive in-vocab prose data selection (`FineWeb-2 FR`):** refuted (`NO-GO` GPU) — `AGF_BALD_own` (`4.410`) loses to uniform sampling (`4.358`), and `AGF_ReducibleIG` (`4.132`) is fully explained by the clean reference model `-L_ref` (`4.001`).

---

## Repository Layout

```text
docs/
  MODEL_SPEC.md                     Normative mathematical specification (D1–D5, P1–P12, B1–B7)
oracle/
  bw_vmf_crp.py                     O(1) BW-vMF-CRP associative memory + SRAM Triton & chunked autograd
  householder_wy.py                 O(d_h) Householder-WY operator + Triton 2+2 kernel
  unified_od_lm.py                  UnifiedODLM (WY × Gnomonic-Klein S^{d_s-1}) & ModdedNanoGPTCore
  geodesic_fixed_point.py           Adaptive fixed-point looped models (0 halting params)
  active_geodesic_field.py          Spherical RFF Laplace-Newton + Fixed-Share + O(1) EVOI search
  ttt_vmf.py                        Spherical exponential map & baseline TTT-vMF associative probe
  cayley_mobius_llg.py              Generalized S^{d_s-1} Cayley–Möbius LLG integrator
  sphere_vcycle_dm.py               Strictly causal DM sphere attention & multi-scale V-Cycle
  mp2s_optimizer.py                 PyTorch port of MP-2S + WSD 1-sqrt schedule
  fast_optim.py                     Batched FastMuonAdamW & vectorized EMA-RMS readout
  exp_harness.py                    Shared seeding, LR, stats, and strict JSON harness
  lm_eval_suite.py                  Shared bpc, W8A8 SQNR, generation, and decode-memory probes
  bench_*.py / test_*.py            Reproducible CPU/GPU benchmarks and N0 unit tests
experiments/research/results/       Strict JSON benchmark results (with real good/bad samples)
reviews/                            Independent pre-GPU and post-run mathematical & code audits
```

---

## Quickstart & Verification

Requires Python 3.13+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# Run all deterministic N0 invariant and regression tests
uv run --project oracle --with pytest pytest -q \
    oracle/test_bw_vmf_crp.py \
    oracle/test_ttt_vmf.py \
    oracle/test_householder_wy.py \
    oracle/test_unified_od_lm.py \
    oracle/test_geodesic_fixed_point.py \
    oracle/test_active_geodesic_field.py \
    oracle/test_active_od_agent.py \
    oracle/test_cayley_mobius_llg.py \
    oracle/test_sphere_vcycle_dm.py \
    oracle/test_mp2s_optimizer.py \
    oracle/test_exp_harness.py \
    oracle/test_lm_eval_suite.py

# Reproduce the 4/4 CLRS N=36 O(1) breakthrough (GPU A100)
uv run --project oracle python -u oracle/bench_bw_vmf_clrs.py \
    --device cuda --scale gpu --arms T5_bw_vmf_persist_bnull_fp \
    --seeds 0,1,2,3 --steps 4000 --batch-size 32 --lr 1.5e-3 --use-triton

# Reproduce the 4K French prose shootout (GPU A100)
uv run --project oracle python -u oracle/bench_bw_vmf_prose_n2_gpu.py \
    --arms A0_modded_gpt_sota,A2_unified_gk_8l,A6_bw_vmf_8l,A7_bw_vmf_conv_8l \
    --seq-len 4096 --micro-batch-size 16 --chunk-size 128 --wall-s 240 --seed 0
```

## License

MIT — see [LICENSE](LICENSE).
