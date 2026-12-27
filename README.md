# Spinor Research — Unified $O(d_h) \times S^{d_s-1}$ Architecture & Adaptive Fixed-Point Reasoning

Research codebase exploring compact geometric sequence architectures on orthogonal and spherical manifolds (**`Householder-WY`** in $O(d_h)$ $\times$ **`Gnomonic-Klein`** retraction on $S^{d_s-1}$), intrinsic **adaptive fixed-point reasoning** without learned halting parameters, and **`O(1)` active geodesic inference** (`ActiveGeodesicField`).

Every positive result and every negative ablation below is backed by runnable code, deterministic `N0` invariant tests, independent code audits (`reviews/`), and raw JSON artifacts (`experiments/research/results/`).

---

## Core Ideas & Architecture

### 1. `UnifiedODLM` (`oracle/unified_od_lm.py`)
A single homogeneous `O(1)`-state sequence architecture replacing unconstrained Euclidean residuals and `RMSNorm` layers with two coupled geometric operations:

1. **Temporal mixing in $O(d_h)$ (`Householder-WY`, `oracle/householder_wy.py`):**
   $$S_t = e^{g_t}\, S_{t-1}\,(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top, \qquad y_t = S_t q_t, \qquad \beta_t \in [0, 2]$$
   Includes a zero-spill Triton `2+2` chunkwise kernel (`chunk_size=64, d_k=d_v=64`) and native `fla` (`chunk_gated_delta_rule`) acceleration.
2. **Depth integration on $S^{d_s-1}$ (`Gnomonic-Klein` retraction + Klein-ball $\Pi_1$ weight-free outlier cap):**
   $$x_{\ell+1} = \frac{x_\ell + \Delta t_s\, v_\perp}{\|x_\ell + \Delta t_s\, v_\perp\|_2}, \qquad v_\perp = v - \langle v, x_\ell\rangle x_\ell, \qquad \Delta t_s = \frac{\Delta t}{\sqrt{d_s / 4}}$$
   Available in both sequential (`A2/A3`) and single-equation parallel (`A4/A5`: `v_WY + v_MLP + λ_0 x_0` in one step) variants.

### 2. Adaptive Fixed-Point Reasoning (`oracle/geodesic_fixed_point.py`, `oracle/bench_mars_a100_n2.py`)
Weight-tied looped models that halt per example purely on intrinsic state velocity ($\|\Delta x_k\| < \varepsilon$, **zero halting parameters**, **zero intermediate supervision**, **zero reasoning tokens**).

### 3. Active Geodesic Inference (`oracle/active_geodesic_field.py`)
Zero-table, zero-threshold active inference head built on bi-Lipschitz spherical RFF features `[h_t, α·x0_t]`, rank-1 Multinomial Softmax Laplace-Newton updates with exact Joseph PSD covariance, sharpness-gated Fixed-Share (`B7` regime switches), and **`O(1)` multi-step EVOI Tree Search**.

---

## Key Verified Results (A100 GPU & CPU)

### A. Language Modeling & Quantization (`35.5M` params, `FineWeb-2 FR`, `T = 4096`, `120 s` iso-wall-clock, A100-80GB)
Source: [bench_unified_vs_modded_n2_gpu.json](experiments/research/results/bench_unified_vs_modded_n2_gpu.json) & [bench_parallel_gk_n2_gpu.json](experiments/research/results/bench_parallel_gk_n2_gpu.json) ([audit](reviews/unified_od_antihack_review.md)).

| Arm | Params | Throughput | `FineWeb 4K` (`bpc`) | `DiaBLa P2` (`noisy / norm`) | `W8A8` (`Δ bpc` / `min SQNR`) | Decode State (`4K → 8K`) |
|---|---:|---:|---:|---:|---:|---:|
| `A0_modded_gpt_sota` (RoPE + QK-Norm + ReLU² + FA2) | `35.5M` | **`412.0 Kt/s`** | **`1.2307`** | `1.681 / 1.634` | `+0.0019` / `18.4 dB` | `64 → 128 MiB` (`O(T)`) |
| `A2_unified_gk_8l` (`WY` + `Gnomonic-Klein` $S^{63}$) | `35.5M` | `303.3 Kt/s` | `1.3234` (`1.2913` + E2) | `1.557` | `0.0000` / `28.8 dB` | **`1.07 MiB` flat (`O(1)`)** |
| `A3_unified_gk_4lx2` (`-38%` params, looped) | **`21.95M`** | `305.9 Kt/s` | `1.3287` | **`1.622 / 1.535`** | `0.0000` / `31.9 dB` | **`1.07 MiB` flat (`O(1)`)** |
| `A4_parallel_gk_8l` (1-eq parallel block, A100-40GB) | `35.5M` | `274.9 Kt/s` | `1.3436` | **`1.625 / 1.560`** *(vs `A0 1.708`)* | **`0.0000` / `36.6 dB`** | **`1.07 MiB` flat (`-1.52 GB` train VRAM)** |

- `UnifiedODLM` (`A2/A3/A4`) beats `ModdedNanoGPT` on noisy dialogue (`DiaBLa P2`, `-0.099 bpc` with `-38%` params), W8A8 quantization (`0.0000` loss, `36.6 dB` min SQNR vs `18.4 dB`), and flat `O(1)` decode memory (`1.07 MiB` vs `64 → 128 MiB`).
- `ModdedNanoGPT` retains the lead on raw `FineWeb 4K` bpc (`1.2307` vs `1.3234`) and throughput (`412` vs `303 Kt/s`).

### B. Adaptive Fixed-Point OOD Extrapolation (`CLRS Sink-Color`, `N = 36`, `d = 0..5 → 7..16`, A100-40GB)
Source: [bench_mars_a100_n2.json](experiments/research/results/bench_mars_a100_n2.json) (`2.56M` params, `steps = 2000`, `seeds = 0,1`, `n_eval = 128`, pre-GPU audits: [XHigh](reviews/mars_a100_n2_xhigh_pre_gpu.md), [Neon](reviews/mars_a100_n2_neon_pre_gpu.md)).

| Arm | `loss` (`s0 / s1`) | `ID_adapt` (`d=0..5`) | `OOD_adapt` (`d=7..16`) | `K40_id` | `r(d, K_halt)` |
|---|---:|---:|---:|---:|---:|
| **`A1_gpt_norope_learntau`** (`No RoPE` + learned $\tau \le 4\sqrt{d_h}$) | **`0.044`** / `0.749` | **`0.999`** / `0.327` | **`0.830`** / `0.184` | **`0.840`** / `0.271` | **`+0.909`** / `+0.017` |
| `A0_modded_gpt_looped` (`RoPE` + fixed $\tau$) | `0.836` / `0.756` | `0.337` / `0.337` | `0.197` / `0.162` | `0.279` / `0.365` | `-0.279` / `-0.250` |
| `A2_unified_gk_fp` (`WY` + `Gnomonic-Klein`, A100-80GB) | `1.372` / `1.367` | `0.302` / `0.294` | `0.240` / `0.240` | `0.305` / `0.296` | `-0.037` / `-0.066` |
| `A3_vcycle_wy_fp` (`WY` + causal `V-Cycle B=4`) | `1.381` / `1.404` | `0.292` / `0.267` | `0.252` / `0.262` | `0.293` / `0.271` | `-0.003` / `-0.022` |
| `A4_vcycle_muon_wsd` (`A3` + `FastMuonAdamW` + `WSD 1-sqrt`) | `1.965` / `1.701` | `0.251` / `0.240` | `0.227` / `0.289` | `0.251` / `0.241` | `+0.020` / `+0.061` |
| `A5_sym_sphere_fp` (cosine sphere attn + `Gnomonic-Klein`, no DM) | `2.080` / `2.075` | `0.147` / `0.126` | `0.111` / `0.123` | `0.147` / `0.126` | `+0.074` / `+0.033` |

- **`A1_gpt_norope_learntau` (`seed=0`, bit-exact across A100-80GB and A100-40GB)** trained only on `d = 0..5` (`k ∈ [6, 8]`) extrapolates to **`3.2×` training depth** (`d7 = 95.3%`, `d10 = 79.7%`, `d14 = 77.3%`, `d16 = 79.7%`) while self-scaling compute from **`4.02` ticks (`d0`) to `23.08` ticks (`d16`)** (`r(d, K_halt) = +0.909`) with zero halting parameters. (`seed=1` has not crossed the phase transition by step 2000.)
- **Negative findings on GPU:** neither `CausalSphereVCycle`, Dzyaloshinskii–Moriya antisymmetric sphere coupling (`V3`), nor `SphereDMBlock` (`A5`) closes the graph-state rank bottleneck of `Householder-WY` on shuffled 36-node graphs; `Cayley–Möbius LLG` (`oracle/cayley_mobius_llg.py`) requires final sphere renormalization (`H1`) to prevent exponential FP32 radial amplification when $\cos(s, B) < 0$.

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
  householder_wy.py                 O(d_h) Householder-WY operator + Triton 2+2 kernel
  unified_od_lm.py                  UnifiedODLM (WY × Gnomonic-Klein S^{d_s-1}) & ModdedNanoGPTCore
  geodesic_fixed_point.py           Adaptive fixed-point looped models (0 halting params)
  active_geodesic_field.py          Spherical RFF Laplace-Newton + Fixed-Share + O(1) EVOI search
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

# Reproduce the active geodesic field benchmark (CPU, ~47 s)
uv run --project oracle python -u oracle/bench_active_geodesic_n1.py

# Reproduce the adaptive fixed-point CLRS shootout (GPU A100)
uv run --project oracle python -u oracle/bench_mars_a100_n2.py \
    --scale gpu --steps 2000 --seeds 0,1 --n-eval 128 --use-triton
```

## License

MIT — see [LICENSE](LICENSE).
