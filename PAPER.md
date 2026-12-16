# UCLM: Universal Looped Cognitive Processor with Living Memory

**Project:** `agi` (`UCLM` Research Line, Cycles `C187`–`C201`)  
**Normative Specification:** `docs/MODEL_SPEC.md` (`D1`–`D5`, `P1`–`P12`, `B1`–`B7`, `Kraft = 1.0`)  
**Scope & Verification:** Every quantitative figure in this document is reported directly from executed runs logged under `experiments/research/results/*.json` without synthetic mocks or hidden-split leakage (`train_eval_overlap = 0`).

---

## Abstract

We introduce **UCLM** (*Universal Looped Cognitive Processor with Living Memory*), a compact, tokenizer-free neural architecture that separates **recurrent algorithmic computation** from **non-parametric factual and procedural memory**. Instead of scaling dense Transformer parameters to memorize encyclopedic facts in weights, UCLM pairs: (1) a homogeneous byte-and-sensor core built from Multi-Scale Gated DeltaNet (`MS-GDN`) layers with a single weight-tied latent loop $F_\theta^{(R)}$ whose iteration budget $R \in \{1, 2, 4, 8\}$ can be scaled at inference time without retraining; and (2) an external living associative memory $\mathcal{M}_t$ grounded in non-commutative bilinear von Mises–Fisher Generalized Likelihood Ratio Tests (`vMF–GLRT`) with exact Bayes-factor excess overwriting, complemented at scale by a causal Pitman–Yor 5-gram surface table (`LODO-PY5`), a Minimum Description Length (`MDL`) lemma library, and a prequential `1.000 GB` suffix-array `memmap` hybrid (`2.11 MB` process RAM). All modalities share the exact same parameter tensor (`0 if modality` code branches) via raw UTF-8 byte tokens (`|V| = 256`) summed with a scaled continuous numeric projection $W_{\text{num}}\operatorname{asinh}(x_{\text{num},t})$, and output calibrated probability distributions over an absorbing 4-state decision space (`Kraft = 1.0`) governed by expected von Neumann–Morgenstern (VNM) utility plus expected information gain (`EIG`). Across `15` experimental cycles (`C187`–`C201`), we show zero-forget 1-shot episodic memory updates (`BWT = 0.0` at slot/graph level), frozen-weight depth extrapolation ($R = 1 \to 8$), smooth byte compression scaling up to `S = 512` (`35.43M` parameters, `590 MB` seen on A100, `Suite A FR = 1.2851 bpc`, `HumanEval+ = 0.6907 bpc`), exact `P5` clarification (`VNM = 0.9500`, `100%` oracle ceiling), and cross-modal Bayesian fusion (`P7` up to `96.5%` bimodal physics, `82.5%` counterfactual override). We also report all falsified hypotheses (`C195`: `Rho-1`, 1-step Jacobian-free backprop, byte patching, MoD routing, `μP` growth), pure-neural 2-hop backward transfer blindness (`untouched_after = 0.0`), zero-shot pre-SFT generation collapse (`0%` `pass@1` at `36k` steps), and active-discovery/semantic bottlenecks.

---

## 1. Introduction & Design Principles

Standard large language models bundle two fundamentally distinct functions inside static MLP and attention weights: (a) **algorithmic reasoning and world modeling**, and (b) **associative storage of encyclopedic and session-specific facts**. That entanglement forces massive parameter counts, couples inference compute rigidly to model depth, induces catastrophic interference under local belief updates, and degrades calibration when inputs are unanswerable or ambiguous.

UCLM is designed directly around the normative axioms `D1`–`D5` and properties `P1`–`P12` in `docs/MODEL_SPEC.md`:

- **Homogeneity & Uniform Width Scaling (`D4`)**: One universal sequence processor parameterized by width $S$ (default head geometry and `MS-GDN` encoder depth derived strictly from $S$: $S \in \{64, 144, 256, 512\}$), accepting arbitrary streams—French/English prose, Python code, mathematical derivations, or multi-dimensional sensor vectors—with **zero modality-conditioned branches** (`0 if modality` in the active forward path, `zero_if_modality_ast = true`).
- **Tokenizer-Free Universal Encoding (`D1`/`D3`)**: Raw UTF-8 bytes ($|V|=256$) summed with an inverse-hyperbolic numeric channel $e_t = E_{\text{byte}}[b_t] + W_{\text{num}}\operatorname{asinh}(x_{\text{num},t})$ where $W_{\text{num}}(\operatorname{asinh}(0)) \equiv 0$ exactly.
- **Test-Time Recurrent Compute Separation (`D5`, `P4`)**: Weight-tied loop iteration $r = 1 \dots R$ in latent space with initial-state re-injection, enabling frozen-weight extrapolation beyond training depth ($R=1 \to 2 \to 4 \to 8$).
- **Living External Memory & Exact Revision (`B4`, `B7`, `R2`)**: Non-commutative bilinear memory $\mathcal{M}_t$ on the hypersphere $\mathbb{S}^{S-1} \times \mathbb{S}^{S-1}$ supporting 1-shot injection (`P8`) and selective counterfactual overwriting (`B7`) without passive decay on orthogonal keys (`BWT = 0.0`), persisted atomically to disk with `max_reload_drift = 0.0`.
- **Calibrated Prefix Coding & VNM Decision Law (`D5`, `P5`, `P6`)**: Every predictive step forms a strictly normalized distribution (`Kraft = 1.0`) augmented with interactive actions (`a_ask` clarification, `a_∅` abstention) selected via $\arg\max_a (\mathbb{E}[U(a)] + \lambda\,\mathrm{IG})$.

### Positioning Against 2025–2026 Prior Art

| Prior Line | Mechanism | Key Missing Piece Addressed by UCLM |
|---|---|---|
| **Engram** (`arXiv:2601.07372`) | Conditional static N-gram tables offloaded for frozen lookup | Static pre-trained table only; lacks dynamic 1-shot `B7` belief revision, VNM abstention, and continuous sensor streams |
| **Ouro** (`arXiv:2510.25741`), **Huginn** (`arXiv:2502.05171`), **TRM** (`arXiv:2510.04871`) | Weight-tied latent looping / depth-recurrent computation with adaptive halting | Encyclopedic storage remains inside looped weights; lacks external `vMF–GLRT` living memory (`BWT = 0`) and `1-step JFB` fails `B7` recall in our `C195 A2` ablation |
| **Absolute Zero Reasoner (`AZR`)** (`arXiv:2505.03335`) | Self-play program synthesis via executable code verifiers | No continuous physics unification (`D4`) or external MDL lemma compression library (`C192`) |
| **PREPING** (`arXiv:2605.13880`) | Non-parametric corpus n-gram prediction | Surface statistics only; no learned latent loop, no `B7` counterfactual revision, and high RAM without `memmap` |
| **Ark** (`arXiv:2612.06276`), **GDN** (`arXiv:2412.06464`), **KDA+** (`arXiv:2611.34051`) | Gated DeltaNet / structured fast-weight linear recurrence & hyperspherical routing | Pure fast weights overwrite or interfere over long horizons without Bayes-factor excess gating and external persistent memory |
| **EGGROLL / LOO-ROLL** (Kaya & Hashemi, 2026) | Rank-1 ES / leave-one-out backprop-free optimization | Confirmed effective on smooth head/VNM calibration (`C198 Bench 1b`), but falsified on sparse binary code execution rewards vs. `GRPO` (`Bench 2`) |

No prior system couples a **tokenizer-free `MS-GDN` looped core**, **exact Bayes-factor excess `vMF–GLRT` memory**, **prequential `SA-IS` corpus mixing (`Kraft = 1`)**, and **VNM+EIG active decision making** inside one homogeneous `D4` model.

---

## 2. Mathematical Formulation

### 2.1 Homogeneous Embedding & Multi-Scale Recurrent Core (`MS-GDN`)

For any input step $t$ carrying a byte $b_t \in \{0, \dots, 255\}$ (or `BYTE_SENSOR = 0` for non-text sensor frames) and a padded continuous numeric vector $x_{\text{num},t} \in \mathbb{R}^{D_{\text{num}}}$ ($D_{\text{num}} = 48$ in `C201`), the unified input representation is:

$$e_t = E_{\text{byte}}[b_t] + W_{\text{num}} \operatorname{asinh}(x_{\text{num},t}) \in \mathbb{R}^S$$

Notice that when $x_{\text{num},t} = \mathbf{0}$ (pure text), $W_{\text{num}}\operatorname{asinh}(\mathbf{0}) = \mathbf{0}$ identically (`num_zero_err = 0.0`). Input embeddings pass through a causal multi-scale rotary filter with head-wise exponential decays $\gamma_h \in [0.25, 0.985]$ and frequency pairs $\omega_p \in [0.05, 1.6]$ (`O(1)` state) followed by $L(S)$ `MSSHKDALayer` encoder blocks (`n_enc_layers`: `4` at $S=64$, `6` at $S=144$, `8` at $S=256$, `11` at $S=512$ in `C191`/`C193`), producing trunk representation $h_t^{(0)} \in \mathbb{R}^S$.

### 2.2 Autonomous Latent Loop $F_\theta^{(R)}$ & Absorbing 4-State Halting (`Kraft = 1`)

To decouple parameter count from sequential reasoning depth without layer-specific weights, a shared 3-token causal `MS-GDN` core block (`core_layer`, operating over `[x_0, z^{(r-1)}, m_read]` in `C193` / `[x_0, z^{(r-1)}, \bar{v}]` in `C187`) is iterated $r = 1 \dots R$ times on the hypersphere $\mathbb{S}^{S-1}$ (without LayerNorm):

$$u_r = \mathrm{Core}\!\big([x_0,\, z^{(r-1)},\, m_{\text{read}}]\big), \qquad z^{(r)} = \operatorname{normalize}\!\Big((1 - m_{\text{hit}})\, z^{(r-1)} + m_{\text{hit}}\, W_{\text{upd}} \bar{v} + g_{\text{upd}} \odot u_r\Big)$$

(in `C187`, $z^{(r)} = \operatorname{normalize}(W_{\text{val}} \bar{v} + \tanh(g_{\text{upd}}) \odot u_r)$).

In `C187` (`UCLM-P1`), halting and answer emission form an exact **4-state absorbing chain** over steps $r = 1 \dots R$ (`EMIT`, `LOOP`, `ASK`, `ABSTAIN`): with conditioned halting gate $h_{\text{term}} = \sigma(\cdot)$, step-wise absorption masses are $q_{\text{halt}} = p_{\text{alive}} m_{\text{hit}} h_{\text{term}}$, $q_{\text{miss}} = p_{\text{alive}} m_{\text{miss}}$, and $q_{\text{conf}} = p_{\text{alive}} m_{\text{conf}}$, while surviving mass decays via $p_{\text{alive}}^{(r)} = p_{\text{alive}}^{(r-1)} m_{\text{hit}} (1 - h_{\text{term}})$ (in `C193`, remaining survival factor $1 - h_{\text{term}}$). Any residual mass $p_{\text{alive}}^{(R)}$ upon budget exhaustion routes strictly to `ABSTAIN` ($E+1$), guaranteeing exact Kraft equality $\sum_{y} p(y) + p(\text{ask}) + p(\text{abstain}) = 1.0$ (`kraft_max_err = 0.0`). In `C193`/`C194`, `R` scales over `{1, 2, 4}` (or `{1, 2, 4, 8}`) at frozen weights.

### 2.3 Living Associative Memory (`Ark-vMF` GLRT & Exact `B7` Overwrite)

Each memory slot $n$ stores two unit-norm hyperspherical key halves and a value vector $(k_{1,n}, k_{2,n}, v_n) \in \mathbb{S}^{S-1} \times \mathbb{S}^{S-1} \times \mathbb{R}^S$ along with a log-weight $\ell_n \in (-\infty, 0]$ initialized by the causal write gate $\log \sigma(\cdot)$. To break key-query commutativity (`B4`), `C187` and `C193` use a **bilinear tensor-product kernel** ($K_\otimes$):

$$\mathrm{sim}\!\big((q_1, q_2), (k_{1,n}, k_{2,n})\big) = \langle q_1, k_{1,n} \rangle \, \langle q_2, k_{2,n} \rangle$$

where $\langle a, b \rangle \in [-1, 1]$ ensures non-commutativity (`R(A, B) != R(B, A)`). Under an isotropic hyperspherical null on $\mathbb{S}^{S-1}$, the exact vMF log normalization constant $\log Z_S(\kappa)$ is computed differentiably in `float64` via width-adaptive Gauss–Legendre quadrature with `eff_gl_points = max(128, S // 2)` points (`128` pts up to $S=256$, `256` pts at $S=512$; `gl128_max_err = 0.0` verified up to $\kappa \le 1024$):

$$\log \mathrm{BF}_{m,n}(\kappa) = \kappa \cdot \mathrm{sim}_{m,n} - \log Z_S(\kappa)$$

with concentration bounded above a dimension-dependent hyperspherical floor $\kappa_{\text{floor}} = \sqrt{0.5\, S \ln S}$ and decoupled into $\kappa_{\text{read}}$ (retrieval) and $\kappa_{\text{ov}} \ge \kappa_{\text{read}}$ (sharp counterfactual overwrite).

**Selective `B7` Belief Revision (`BWT = 0` exact on orthogonal slots):** When slot $m$ writes with overwrite gate $u_{\text{ov},m} \in (0, 1)$, every prior slot $n < m$ has its log-weight decremented strictly by the **Bayes-factor excess**:

$$r_{m,n} = 1 - \exp\!\left(-\max\!\big(0, \log \mathrm{BF}_{m,n}(\kappa_{\text{ov}})\big)\right) = -\operatorname{expm1}\!\left(-\mathrm{ReLU}\!\big(\log \mathrm{BF}_{m,n}(\kappa_{\text{ov}})\big)\right)$$

$$\ell_n \leftarrow \ell_n + \log\!\left(1 - u_{\text{ov},m}\, r_{m,n}\right)$$

Whenever $\log \mathrm{BF}_{m,n} \le 0$ ($\mathrm{BF} \le 1$, i.e., unrelated facts), $r_{m,n} \equiv 0.0$ identically, completely eliminating passive exponential forgetting of intact slots (`orth_bwt_err = 0.0`). Readout weights aggregate active slots by `ell_safe = lw + log_bf`, producing retrieval vector $m_{\text{hit}}$, miss signal $m_{\text{miss}}$, and posterior confidence gating Bayesian trunk–memory blending (`p_trunk_eff = 1 - g_trunk * p_hit`).

### 2.4 Non-Parametric Surface, Lemma, and Prequential `1 GB` Hybrid Layers

1. **`LODO-PY5` (`C189`–`C194`)**: A causal Pitman–Yor 5-gram compressed sparse row (`CSR`) surface table constructed from the training corpus (`114.83 MB` RAM over `2.595 GB` in `C193`), queried strictly via leave-one-document-out (`LODO`) masking during training (`lodo_straddle_err = 0.0`) and fused via a learned surprise tilt gate.
2. **MDL Verified Lemma Library (`C192`)**: Verified program trajectories from Wake self-play are admitted as reusable macros only when they strictly reduce exact two-part Kraft-bit description length:
   $$\Delta \mathrm{MDL} = \big[L(\mathcal{M}') + \sum_i L(p_i \mid \mathcal{M}')\big] - \big[L(\mathcal{M}) + \sum_i L(p_i \mid \mathcal{M})\big] < 0$$
   Automatically rejecting duplicates and tautologies (`duplicates_rejected_rate = 1.0`, `tautologies_rejected_rate = 1.0`).
3. **Causal Hybrid Prequential Mixture (`C197 v2`)**: Couples any frozen `UCLM_C193` checkpoint with a `1.000 GB` disk-backed `SA-IS` suffix array (`ShardedMemmapCorpusIndex`, `2.11 MB` process RAM) without retraining. At each byte $t$, let $k_t \ge 0$ be the longest strictly causal historical match length (`> 0` bytes past window or disk corpus, `future_leak_err = 0.0`) and $\mathrm{excess\_k}_t = \max(0, k_t - 5)$ beyond the `PY5` order. With discounted cumulative prequential regrets $(R_{\text{UCLM},<t}, R_{\text{SA},<t})$ updated **exclusively when $\mathrm{excess\_k}_t > 0$** (to eliminate short-horizon noise at $k_t \le 5$), the mixture weight $w_{s,t} = \sigma(\cdot)$ combines neural and suffix distributions, followed by causal episodic graph override:
   $$\operatorname{logit} w_{s,t} = b_0 + \alpha_m \log(1 + \mathrm{excess\_k}_t) + \eta \,\operatorname{clip}\!\big(R_{\text{UCLM},<t} - R_{\text{SA},<t}, -4, 4\big)$$
   $$P_{\text{base},t} = (1 - w_{s,t})\, P_{\text{UCLM},t} + w_{s,t}\, P_{\text{SA},t}, \qquad P_{\text{mix},t} = (1 - \mathrm{conf}_{\text{ep}})\, P_{\text{base},t} + \mathrm{conf}_{\text{ep}}\, P_{\text{ep},t}$$
   preserving exact normalization (`kraft_err = 1.8e-7`).
4. **Ordered Semantic `vMF` Projection (`C200 v2`)**: Replaces commutative mean pooling (`b4_cos_raw_ab = 0.9997`) with an order-sensitive 8-slice + final-state (`h_last`) `OrderedVMFProjector` (`b4_ord_slots_l2_ab = 0.7840`), trained with `InfoNCE + SADL (arXiv:2611.21596) + hard-negative margin`.

### 2.5 Unified VNM Decision, Multi-Modal Huber Fusion (`P7`), and Active EIG (`P10`)

In `C201` (`UnifiedUCLMC201Model`), one backbone (`S=64`, `192,771` active parameters) processes vision patches (`[16, 6]`), audio spectral frames (`[48, 24]`), physics RK4 trajectories (`[64, 2]`), and UTF-8 text identically via a 4-quarter chronological summary $z \in \mathbb{S}^{S-1}$:

- **Huber Bayesian Sensor Fusion (`P7`)**: With one calibrated contamination scalar $\epsilon = \sigma(\theta_{\text{corr}})$ learned on train, sensory likelihood $P_s(c_i)$ and textual prior $P_t(c_i)$ fuse via:
  $$P_{\text{fused}}(c_i) \propto P_s(c_i) \cdot \left[(1 - \epsilon) P_t(c_i) + \frac{\epsilon}{K}\right]$$
  preserving perceptual cues against misleading text (`B7` counterfactuals) while leaning on text when sensors are corrupted.
- **VNM Clarification (`P5`)**: Using utility table $(u_{\text{correct}}=1.0,\, u_{\text{wrong}}=-2.0,\, u_{\text{ask}}=-0.1,\, u_{\text{abstain}}=-0.25)$ and calibrated posterior $P_t(y \mid h)$ (`p5_temp`, `p5_q_post`), the agent chooses $\arg\max_a \mathbb{E}[U(a)]$ directly (`answer`, `a_ask`, `abstain`) without keyword heuristics.
- **Active Information-Gain Probing (`P10`)**: Combines an exact `MDL` AST version space (`R1`) weighted by neural log-prior $\log P_{\text{UCLM}}(\text{expr} \mid \text{obs})$ with exact active probe selection $x^* = \arg\max_x H(Y \mid x, \text{obs})$.

---

## 3. Experimental Methodology & Decontaminated Corpora

All data pipelines enforce strict train/evaluation separation with independent post-build Aho–Corasick audits:

1. **`data/train_multidomain/` (`2,595,350,291` bytes, `623,050` docs, 100% valid UTF-8)**: Built from open 2025–2026 datasets across 4 balanced shards: `general_en.txt` (`900,042,460` B, `220,033` docs), `general_fr.txt` (`600,011,396` B, `87,733` docs), `code_python.txt` (`600,004,877` B, `243,121` docs), and `math_think.txt` (`495,291,558` B, `72,163` docs). Streamed through a `pyahocorasick` automaton indexing `130,328` normalized evaluation strings plus `62` WikiText-103 test titles across 20 local benchmarks (`21,614` docs dropped inline; post-write full-byte scan confirmed `0` leaks in `147.0 s`).
2. **`data/train_agent_traces/` (`39,385,321` bytes, `19,322` traces)**: `8,320` multi-turn sandbox-verified *fail $\to$ diagnostic $\to$ fix* traces (`43.1%`) + `11,002` direct *pass* traces (`56.9%`) across `code_debug_traces.txt` (`24.00 MB`), `math_verify_traces.txt` (`11.38 MB`), and `arc_grid_traces.txt` (`4.00 MB`), executed in an isolated read-only Python/SymPy sandbox (`0` leaks).
3. **`data/spec_suite/` (`7,221,866` bytes)**: Disjoint `train` / `eval_hidden` suite covering `P7+B7` (`vision 1000/300` with `60` counterfactual conflicts, `audio 600/200`, `physics 600/200`), `P3/P9` (`pairs 2000/500`, `dialogues 600/200`, `pawsx_test_leaks = 0`), `P5` (`160/80` scenarios), and `P10` (`120/60` tasks across 4 black-box families).

All architectural comparisons run at **iso-active parameters** (`spread_pct < 2%` across `S in {64, 144, 256, 512}`), pass `N0` algebraic invariants (`0` future leak, `kraft_max_err = 0.0`, exact `float64` quadrature, zero field leakage on raw-token models), and record **mandatory real good and bad examples** on every benchmark (`eval_all_benchmarks.py`).

---

## 4. Empirical Results (`C187`–`C201`)

### 4.1 Core Mechanics: Looping, Self-Play, Language, Cross-Modal Transfer, and MDL Libraries

#### `C187` (`UCLM-P1`, `S=64`, `seed=187`, `687.44 s` CPU)

On unseen dynamic multi-hop non-commutative relational graphs (`train hop in {1,2,3}`, OOD `hop in {4,5,6}`):

| Model (`S=64`) | Params | `T1_id` (`R=1/2/4/8`) | `T1_ood` (`R=1/2/4/8`) | `T2 BWT` (`N=16/64/128`) | `P2` Noisy Acc | `P6` VNM Util (Ceil `0.600`) | `P6` Ask Miss | `P6` Abst Amb |
|---|---:|---|---|---|---|---|---|---|
| `Oracle` | `0` | `0.333 / 0.667 / 1.000 / 1.000` | `0.028 / 0.028 / 0.361 / 1.000` | `0.0 / 0.0 / 0.0` | `1.000` | `0.6000` | `1.000` | `1.000` |
| `UCLMRawToken` | `107,364` | `0.333 / 0.667 / 1.000 / 1.000` | `0.028 / 0.028 / 0.361 / 1.000` | `-0.125 / 0.0 / 0.0` | `0.800` (`clean 1.0`) | `0.2025` | `0.700` | `0.800` |
| `NoLoopWithMem` | `107,364` | `0.333 / 0.333 / 0.333 / 0.333` | `0.028 / 0.028 / 0.028 / 0.028` | `0.0 / 0.0 / 0.0` | `0.000` (`clean 0.1`) | `-0.4425` | `0.100` | `0.200` |
| `LoopedCoreNoMem` | `98,793` | `0.056 / 0.056 / 0.056 / 0.056` | `0.0 / 0.0 / 0.0 / 0.0` | `0.0 / 0.0 / 0.0` | `0.000` | `-0.2500` | `0.000` | `1.000` |
| `RoPE_iso` | `100,736` | `0.111 / 0.111 / 0.111 / 0.111` | `0.028 / 0.028 / 0.028 / 0.028` | `0.0 / 0.0 / 0.0` | `0.000` (`clean 0.1`) | `-0.2500` | `0.000` | `1.000` |
| `MSGDN_iso` | `102,816` | `0.028 / 0.028 / 0.028 / 0.028` | `0.056 / 0.056 / 0.056 / 0.056` | `0.0 / 0.0 / 0.0` | `0.000` | `-0.2500` | `0.000` | `1.000` |
| `UCLMStructured` | `86,308` | `0.333 / 0.667 / 1.000 / 1.000` | `0.028 / 0.028 / 0.361 / 1.000` | `0.0 / 0.0 / 0.0` | `1.000` | `0.5650` | `1.000` | `1.000` |

Both ablations (`NoLoopWithMem` stalled at `0.333` ID / `0.028` OOD; `LoopedCoreNoMem` collapsed to `0.056` / `0.0`) fail, proving the strict emergence of coupling $F_\theta^{(R)}$ with $\mathcal{M}_t$ (`hallucination_rate_insoluble = 0.0` on `UCLMRawToken`, `raw_token_structured_leak_diff = 0.0`).

#### `C188`, `C189`, `C190`, and `C192` Summary (`S=64` CPU Validation)

- **`C188` (`UCLM-P2`, zero human data, `122,124` params, `537.62 s`)**: Joint executable AST RLOO + 16-step RK4 physics yields `ast_comp_id_with_mt = 0.4167` (`R=4`, rising to `0.4583` at `R=2`) vs. `0.0000` for `MSGDNRLVRBaseline`, `RoPERLVRBaseline`, `UCLMP2_RLVR_NoMem`, and `UCLMP2_MemNoLoopNoRLVR`; `ast_comp_id_no_mt = 0.0` confirms causal memory reliance. On RK4 physics, `UCLMP2_full_R4` achieves `phys_rmse_h1 = 0.0560` and `phys_mean_reward = 0.7871` (`aba_bwt_delta = -0.0057`) vs. `MSGDNRLVRBaseline` (`0.3148` RMSE, `-0.1557` BWT) and `RoPERLVRBaseline` (`0.4828` RMSE, `-0.2551` BWT). Notice `UCLMP2_PermutedVer` drops to `0.0833` AST and `0.4968` physics RMSE.
- **`C189` (`UCLM-P3`, `524 KB` French prose, `101,342` params, `691.76 s`)**: At `524,288` training bytes, `UCLMLang_full` reaches `1.7426 bpc` (`R=4`, improving monotonically from `R=1`: `1.8860 -> R=2: 1.7492 -> R=4: 1.7426`), outperforming `MSGDN_iso` (`3.2342`), `RoPE_iso` (`3.9091`), `UCLMLang_no_mem` (`1.8024`), and `UCLMLang_no_py5` (`2.8575`), while `post_b7_2hop_acc = 1.0000` (`pre = 0.4167`, `inject = 0.9167`). However, `UCLMLang_full` already displays 2-hop interference (`untouched_after = 0.0`, `bwt = -0.1667`) and pre-calibration negative VNM utility (`-0.9063`). Across low-data regimes (`16 KB -> 64 KB -> 256 KB -> 512 KB`), `uclm_full_bpc` drops `2.9368 -> 2.2952 -> 1.8931 -> 1.8529`, whereas `MSGDN_iso` remains flat at `3.7624 -> 3.7955`.
- **`C190` (Cross-modal Language + Tools + Physics, `116,779` params, `1050.57 s`)**: One unified model achieves:
  - `S1` (Language $\to$ Physics control): `law_acc = 1.000` (`with_Mt`) vs. `0.4583` (`no_Mt`) and `0.1667` (`permuted_Mt`), `ctrl_stab_reward = 0.6773` vs. `0.0791` (`no_Mt`), `act_cosine = 0.9816`.
  - `S2` (Language $\to$ OOD Tools, frozen weights): `exec_acc` scales with loop budget `R=1: 0.1250 -> R=2: 0.1250 -> R=4: 1.0000 -> R=8: 1.0000` (`mean_steps = 3.2746`; causal gain `+0.9583` over `permuted_Mt = 0.0417`).
  - `S3/S4` (Cross-modal `B7` revision): `post_b7_with_Mt = 1.000` in both Physics $\to$ Lang (`BWT = 0.0`) and Tool $\to$ Lang (`BWT = -0.125`). `S5` `VNM = 0.5625` (ceiling `0.600`, `hallucination = 0.0`, `ece = 0.0415`).
- **`C192` (MDL Lemma Consolidation, `122,124` params, `133.62 s`)**: Consolidating solved Wake trajectories by strict two-part Kraft-bit MDL reduces corpus+library size from `810.427` to `781.941` bits (`ratio = 0.9649`, admitting `3` macros while rejecting `2` duplicates and `5` tautologies at `100%`), whereas append-only interleaved (`928.123` bits) and append-only overflow (`1021.485` bits) inflate description length. Evaluated blind on unseen SymPy-verified compositions (`depth 3` and `depth 4`), `UCLM_MDL_Library` achieves `0.5000` (`depth 3`) and `0.4583` (`depth 4`) at `R=1`, settling to `0.3333` on both at `R=4` with `decoy_falsified_rate = 1.0` on `b7_macro_decoy` (`behavioral_bwt_delta = 0.0`) vs. `0.0000` for `UCLM_NoMDL`, `UCLM_AppendOnly_Over`, and `UCLM_Permuted_MDL_Mt`, while `PureSearch_d2_MDL` halves search evaluations (`64.0` vs. `183.4` append-interleaved at `depth 3`).

### 4.2 GPU Scaling (`C191` & `C193`/`C194`: `16.4 MB` $\to$ `196.6 MB` $\to$ `590 MB`)

#### `C191 v1` vs. `C191 v2` (`S=256`, `6.91M` params, `4000` steps on `CUDA bf16`)

`C191 v1` (`6,906,670` params, `Suite A = 0.9013 bpc` vs. `MSGDN_GPU_iso = 1.0073`) revealed under-sharpened overwrites (`post_b7 = 0.7500`). `C191 v2` decoupled `kappa_ov` from `kappa_read` (`kappa_read = 22.2302`, `kappa_ov = 236.4324`), restoring `post_b7_2hop_acc = 1.0000`, `inject_1shot_acc = 1.0000`, `p12_clean_acc = 0.5714`, `p12_noisy_acc = 1.0000` (vs. `MSGDN_GPU_iso = 0.0000`), and cutting `Suite D ECE` from `0.4864` to `0.2201` (`brier = 0.9775 -> 0.6233`). Frozen `R`-scaling reduced `Suite A` `0.9433 (R=1) -> 0.9193 (R=2) -> 0.9199 (R=4)` and lifted `P6` VNM `-0.6094 (R=1) -> -0.2500 (R=2/4)`.

#### `C193` & `C194` Multi-Domain GPU Scaling (`2.595 GB` Decontaminated Corpus)

| Run | GPU & Steps | Bytes Seen | Active Params | `Suite A FR` ($\downarrow$) | `WT103 EN` ($\downarrow$) | `HumanEval+` BPC ($\downarrow$) | `MBPP+` BPC ($\downarrow$) | `GSM8K` BPC ($\downarrow$) | `MATH-500` BPC ($\downarrow$) | `ARC-AGI-1` BPC ($\downarrow$) | `BABILong 0k / 1k` ($\uparrow$) | `Suite D P6` VNM (`ECE`) | `Cold Post-B7 / Warm BWT` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **`C193 S=256`** | GPU `4k` (`1143.8s`) | `16.4 MB` | `6,908,207` | `1.6937` | `2.2755` | `1.0470` | `1.5746` | `1.3875` | `1.5346` | `1.7669` | `0.6250 / 0.5000` | `0.2656` (`0.0666`) | `0.125` / `-0.1875` |
| **`C194 S=256`** | L4 `4k` (`3552.6s`) | `16.4 MB` | `6,908,207` | `1.6849` | `2.2693` | `1.0771` | `1.5187` | `1.3915` | `1.5181` | `1.6909` | `0.6875 / 0.5625` | `-0.0625` (`0.1402`) | **`1.000`** / `-0.3750` |
| **`C193 S=512`** | GPU `4k` (`3347.4s`) | `16.4 MB` | `35,432,975` | `1.6237` | `2.2185` | `1.0216` | `1.5381` | `1.3223` | `1.4441` | `1.7902` | `0.5625 / 0.3750` | **`0.3750`** (`0.0579`) | `0.125` / `-0.3125` |
| **`C194 S=512 Long`** | L4 `12k` (`11852.8s`) | `196.6 MB` | `35,432,975` | `1.3682` | `1.9481` | `0.7842` | `1.1991` | `0.8897` | `1.1719` | **`1.2391`** | `0.4375 / 0.5625` | **`0.3750`** (`0.0163`) | **`1.000`** / `-0.3750` |
| **`C194 S=512 Slice1`** | A100 `12k->36k` (`7774.3s`) | `~590 MB` | `35,432,975` | **`1.2851`** | **`1.8398`** | **`0.6907`** | **`1.1169`** | **`0.7913`** | **`1.0767`** | `1.2594` | **`0.6875`** / `0.3125` | `0.2969` (`0.0285`)* | **`1.000`** / `-0.3125` |

*\*On `C194 S=512 Slice1`, frozen inference at `R=1` maintains exact oracle `Suite D P6 VNM = 0.3750` with `ECE = 0.0014`, while `R=2/4` dips slightly (`0.2969`, `soluble_acc = 0.875`) under sparser `--ep-every 8` replay; disk reload preserves `max_reload_drift = 0.0` across all checkpoints.*

### 4.3 Non-Parametric Scaling (`C196`) and Zero-Retrain Hybrid (`C197 v1` / `C197 v2`)

#### `C196` CPU Non-Parametric Engine Scaling (`73.48 s` total)

Scaling indexed bytes across 4 equal domain shards strictly improves language compression without weight updates, while maintaining exact `BWT = 0.0` and `Suite D` oracle utility (`0.3750`, `ece = 0.0`):

| Scale (`N`) | Index RAM | Build (s) | Query B/s | `Suite A FR` | `WT103 EN` | `MMLU-Pro` | `ARC-C` | `MATH-500` BPC | `HE+` BPC | `Suite B` (`Post-B7` / `Untouched` / `BWT`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `16 MB` | `80.53 MB` | `1.325` | `55,705.9` | `2.6455` | `3.2560` | `0.0625` | `0.1875` | `3.7345` | `2.5491` | `—` |
| `64 MB` | `320.53 MB` | `6.106` | `28,222.8` | `2.4312` | `3.1681` | `0.0625` | `0.1875` | `3.1067` | `2.4929` | `—` |
| `256 MB` | `1280.53 MB` | `28.969` | `20,063.4` | `2.3499` | `3.0007` | `0.1250` | `0.2812` | `2.9268` | `2.3065` | `1.000 / 0.9375 / 0.0000` |

#### `C197 v1` (`256 MB`) vs. `C197 v2` (`1.000 GB Memmap`, `2.11 MB` RAM, Zero Retraining)

In `C197 v1` (`c197_hybrid_bench.json`, `256 MB` index, naive constant prior), mixing degraded `Suite A FR` slightly (`1.3682 -> 1.3816`). Replacing the static prior with `C197 v2`'s causal `excess_k = max(0, k_t - 5)` gate over a `1,000,011,396`-byte `SA-IS` `np.memmap` index (`2.11 MB` RAM, `c197_hybrid_v2_1gb.json`, `856.96 s` CPU) strictly beats both constituents simultaneously:

| Model (`S=512` `12k` base) | `Suite A FR` | `WT103 EN` | `GSM8K` BPC | `MATH-500` BPC | `MBPP+` BPC | `HellaSwag` | `Suite B` (`Untouched` / `BWT`) | `Suite D P6` (`VNM` / `ECE` / `NLL`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `C194_S512` (Neural alone) | `1.3682` | `1.9481` | `0.8897` | `1.1719` | `1.1991` | `0.3125` | `0.0000` / `-0.1875` | `0.3750` / `0.0123` / `0.0137` |
| `C196_1GB` (NPM alone) | `1.8137` | `2.7990` | `2.1628` | `2.7363` | `2.9000` | `0.2812` | **`1.0000`** / **`0.0000`** | `0.3750` / `0.0008` / `0.0008` |
| **`C197_v2_Hybrid` (1 GB)** | **`1.2993`** | **`1.9249`** | **`0.8754`** | **`1.1632`** | **`1.1862`** | **`0.3438`** | **`1.0000`** / **`0.0000`** | **`0.3750`** / **`0.0002`** / **`0.0002`** |

**Full Qualitative Sample Evaluations (`eval_all_benchmarks.py`, `17` benchmarks with 1 real good + 1 real bad example each):**

- `c197_v2_samples_eval.json` (`step=12k + 1 GB memmap`): `BBH = 0.7500` (`n=12`), `PAWS-X FR = 0.4167`, `TruthfulQA = 0.3333`, `ARC-C = 0.2500`, `MMLU-Pro = 0.1667`, `Suite D = 0.5000` (`n=12`), `Suite B untouched = 0.0000` (`n=8`). *(Note: the recorded `HumanEval+ = 0.7500` on `n=4` in `c197_v2_samples_eval.json` was a harness false positive caused by checking only `assert callable(entry_point)` prior to the unit-test execution fix.)*
- `c197_v2_slice1_samples_eval.json` (`step=36k slice1 + 1 GB memmap`, post-unit-test fix): `Global-MMLU FR = 0.3333`, `MMLU-Pro = 0.2500`, `ARC-C = 0.3333`, `HellaSwag = 0.2500`, `PAWS-X FR = 0.4167`, `TruthfulQA = 0.5000`, `BBH = 0.5000`, `SimpleBench = 0.1000`, `BABILong qa1_1k = 0.0833`, `Suite B untouched = 1.0000` (`n=8`, `bwt = 0.0`), `Suite D = 0.3750` (`hall = 0.0`), while **open-ended Python/Math generation (`HumanEval+`, `MBPP+`, `GSM8K`, `MATH-500`, `BFCL`) scored `0.0000` (`0/4`)** prior to agent SFT/GRPO.

### 4.4 Backprop-Free Optimization (`C198`) & Agent Post-Training (`C199`)

`C198` (`c198_looroll_bench.json`, `275.98 s` CPU, iso-`12.0 s` optimization budget) tests rank-1 antithetic ES (`EGGROLL`) and leave-one-out ES (`LOO-ROLL`) against `B1_Backprop_GRPO`:

1. **`N0` Variance & Zero-Activation Proof**: On quadratic objective matching, `LOO-ROLL` cuts MSE by `55.5%` vs. `EGGROLL` (`13.3118` vs. `29.9193`, ratio `0.4449`), with `0.0 KB` saved activations (`0` `.backward()` calls) vs. `72,642.9 KB` (`70.9 MB`) for `GRPO`.
2. **Smooth VNM Head Calibration on `C194 S=512 + C197` (`Bench 1b`, `9.0 s`)**: Both `EGGROLL` and `LOO-ROLL` reach the same optimal score as `GRPO` (`vnm_utility = 0.4444`, `soluble_acc = 1.000`, `combined_score = 0.7361 -> 0.9444`, `hallucination = 0.0`, `suite_b_acc = 1.000`) with **`0` backprop** while **preserving prose and MMLU** (`C198_EGGROLL suite_a_fr = 1.8241`, `C198_LOO_ROLL = 1.8971`, `mmlu_pro = 0.0938`), whereas `B1_Backprop_GRPO` suffers forgetting (`suite_a_fr = 2.5540`, `mmlu_pro = 0.0625`, `7,722.6 KB` activations).
3. **High-Dim End-to-End `S=64` (`Bench 1a`) & Sparse Sandbox Code/Math (`Bench 2`)**: Over full `S=64` parameters (`Bench 1a`) or sparse binary execution rewards (`Bench 2`, `124` real sandbox executions), `B1_Backprop_GRPO` climbs to **`0.6000 pass@1`** (`math = 0.7000`, `code = 0.4000`, `train = 0.9333` in `25` steps, `739,001.6 KB` activations), while `EGGROLL` stalls at `0.0667` and `LOO-ROLL` at `0.0000`.

These findings directly determine the 3-stage architecture implemented and `N0`/smoke-verified in `oracle/c199_agent_sft_grpo.py`: (1) Executable Agent SFT on `train_agent_traces/` + replay, (2) backprop `GRPO` under real sandbox verification, and (3) `LOO-ROLL` zero-forgetting calibration on decision heads.

### 4.5 Semantic Memory (`C200 v2`) and Unified Multi-Modal SpecSuite (`C201`)

- **`C200 v2` (`c200_v2_semantic_bench.json`, `127.24 s`)**: Breaking permutation invariance (`b4_cos_raw_ab = 0.9997 -> b4_ord_slots_l2_ab = 0.7840`), `V3_vMF_Ordered` reaches `PAWS-X FR` `ROC-AUC = 0.6277` and `best_acc = 0.6850` (vs. `V1_vMF_Raw`: `0.5750` / `0.6350`; `V2_vMF_Whitened`: `0.5648` / `0.6300`; `V0_Literal_SAIS`: `0.6145` / `0.6450`) and preserves `post_b7 = 1.0`, `untouched_after = 1.0`, `BWT = 0.0`, and `abstain_noise = 1.0` (`noise_false_injection = 0.0`).
- **`C201` Unified Homogeneous Core (`c201_unified_spec.json`, `S=64`, `n_layers=2`, `192,771` active params, `zero_if_modality_ast = true`, `562.94 s` CPU)**:
  - **`P5` Clarification (`n=80`)**: Exact VNM EVSI attains **`vnm_utility_mean = 0.9500`** (`100%` of `0.9500` oracle ceiling), `a_ask_rate_ambiguous = 1.0000`, `a_ask_rate_clear = 0.0000`, `final_answer_acc = 1.0000` (`0` errors, `0` false abstentions).
  - **`P7` Multimodal + `B7` (`eval_hidden`)**:
    - Vision (`n=300`): `unimodal = 0.3033`, `noisy_unimodal = 0.2267`, `text_only = 0.8000`, `bimodal = 0.7933`, `agree_only = 0.9583`, `noisy_bimodal = 0.7833`.
    - Audio (`n=200`): `audio_only = 0.7000 -> audio_bimodal = 0.9250`.
    - Physics (`n=200`): `physics_only = 0.9250 -> physics_bimodal = 0.9650`, counterfactual `physics_b7_override_acc = 0.8250`.
    - Iso-parameter unimodal baselines confirm modality synergy: `vision_only_iso` achieves `0.3633` unimodal (`0.2000` noisy), `text_only_iso` gets `0.8000` text (`0.0000` counterfactual override).
  - **`P9` Dialogue Compression (`n=200`)**: `bpc_full_history = 3.1358` vs. `bpc_last_turn_only = 3.2459` (`ctx_gain_bpc = +0.1101`).
  - **`P10` Active Discovery (`n=60` OOD black-box expressions)**: **`ood_exact_acc = 1.0000`**, `ood_mae = 0.0000` in `5.78` mean probes across all 4 families (`linear_bias`, `modular_python`, `piecewise_threshold`, `quadratic`), outperforming `fixed_4_mdl` (`0.8167`, `piecewise_threshold = 0.4667`, `mae = 7.0`).

### 4.6 Architecture & Inference Acceleration (`C203`, `C205a`, `C206-1`)

- **Exact Lossless Speedups (`C203`, `c203_lossless_speedup.json`)**: Profiling `UCLM_C193` across `S in {64, 256, 512}` locates `53.4%–66.5%` of step time in `enc_layers` and `30.6%` in Muon optimizer steps at `S=512` (`mem_update` is only `1.6%–5.1%`). Replacing sequential sweeps with `C=16` Schur-complement chunking, fused `QKV`/`GateUp` projections, checkpointed `MTP` (`4.0x` VRAM reduction: `128 -> 32 MB` analytic at `B=32, T=512`), pre-projected loop probes (`x0`, `log_z`), and `BatchedMuon2D` preserves **`2.56e-6`** full-model forward parity (`kraft_max_err = 2.4e-7`, `dynamo [1,0]`) while accelerating training **`1.168x`** at `S=64` (`11,701.8` vs. `10,015.9 B/s`, `258` vs. `221` steps in `45s`; `1.28x` at `S=256`, `1.14x` at `S=512`) and inference **`1.36x`** (`37,127.2` vs. `27,223.7 B/s`), improving iso-time `test_FR` (`2.3456` vs. `2.3635`), `HumanEval+` (`1.7470` vs. `1.7940`), and `GSM8K` (`1.7568` vs. `1.7856`).
- **Residual Causal Hourglass (`C205a_RCH_MSGDN`, `c205_rch_chain_mtp.json`)**: Compresses the deep trunk (`L_M = L - 2` layers) by factor `P=4` via learned `Muon2D` linear pooling (`W_down`) and expansion (`W_up`) shifted by 1 causal block, while keeping `L_E=1`, `L_D=1`, `M_t`, loop `R`, `B7`, and `P6` at **100% raw byte resolution** (`N0 PASS` `21.61s`, `stream_T1 = 8e-7`, `dynamo [1,0]` `8/8`). At `S=128, L=6` (`1.46M` vs. `1.43M` params, `6/6` gates `KEEP`), `C205a` accelerates training **`1.66x`** (`4,862.1` vs. `2,936.3 B/s`) and inference **`1.67x`** (`14,011.2` vs. `8,385.6 B/s`), lowers 4-domain `mean4_bpc` (`2.2330` vs. `2.3018`, `-0.0688`) and `test_fr_bpc` (`2.3935` vs. `2.4557`), raises `ctx_sens` (`0.0992` vs. `0.0820`), preserves `BWT=0.0` and `p6_hall=0.0`, and scales to **`1.834x`** step throughput at `S=256, L=8` (`843.6` vs. `1,546.9 ms/step`).
- **Exact Lossless Speculative Byte Decoding (`C206-1`, `c206_speculative_inference.json`)**: Implements exact $O(1)$ fast-weight `ReplaySSM` rollback, `Ark-vMF` `k_v`/`lw` history slicing, and Leviathan rejection sampling over a zero-training cascade (`SAM + LODO-PY5 + MTP_k4`, optionally `+ 1 GB SA-IS`). `N0` confirms exact greedy parity (`exact_greedy_match = True`, `max_state_rollback_err = 4.65e-6`, `b7_r_excess_lw_rollback_err = 0.0`, `leviathan_tv_err = 2.24e-16`, `kraft_max_err = 2.22e-16`). Benchmarked fairly against a **1-pass AR baseline** (`22.37–24.23 B/s` CPU vs. `11.63–12.13 B/s` 2-pass) on `c194_UCLM_C193_S512_slice1.pt`, `Cascade_SAM_PY5_MTP_K8` achieves **`tau = 4.715 B/verify`**, **`92.1 B/s` CPU (`4.03x` real CPU speedup)** and `4.37x` projected L4 speedup (`5,020.1 B/s`); `Cascade_SA1GB_K8` reaches **`tau = 5.257 B/verify`** (`3.79x` CPU 1-pass, **`4.87x`** L4 projected, `5,598.0 B/s`).

---

## 5. Ablations, Falsifications, and Honest Limitations

We treat falsified hypotheses and architectural gaps as primary scientific outputs rather than omitting them:

1. **`C195` Speed Ablations (`c195_ablation_speed_cpu.json`, `S=64` iso-time `35s`, all 3 `DROP`ped)**:
   - `S1_FastGDN` (Schur-complement chunk elimination replacing `solve_triangular`): exact parity (`err = 1.72e-5`), yet **slower** in PyTorch (`bf16 S=512` microkernel `0.868x`; full CPU `5264.2 vs 6160.0 B/s`, `FR test bpc = 2.6424 vs 2.6114`). Kernel acceleration requires native Triton/`FLA`.
   - `S2_PatchUCLM` (entropy-gated byte patching) & `S3_MoDPatch` (Mixture-of-Depths): faster raw throughput (`7868.2` & `9192.4 B/s` vs. `6160.0 B/s`), yet **severely collapse context sensitivity** (`ctx_sens = 0.0004` and `0.0002` vs. `0.0224`) and degrade test compression (`2.6789` / `2.6909` vs. `2.6114`; `WT103`: `3.0646` / `3.0445` vs. `2.9850`).

2. **`C195` Algorithmic Ablations (`c195_ablation_algo.json`, all 4 `DROP`ped)**:
   - `A1` (`PY5`-guided `Rho-1` surprise-weighted backprop): degrades unweighted `val_bpc` (`2.5058 -> 2.6108`, `-0.1050` iso-step and iso-time) and OOD benchmarks (`mean_ood_bench_gain_bpc = -0.1362`).
   - `A2` (1-step Jacobian-free backprop through loops `0..R-2` under `no_grad`): saves `43.5%` activation memory at `R=8` (`497.19 -> 280.75 MB`), but **collapses multi-hop `B7` revision recall** (`post_b7 = 0.50 -> 0.00` at both `R=4` and `R=8`). Full loop BPTT is mandatory for associative key-value learning.
   - `A3` (`μP` progressive width growth `S=64 -> S=128`): at equal FLOPs (`ratio = 1.0005`), grown model loses to scratch `S=128` (`2.5316` vs. `2.5135 val_bpc`, with a `+0.0379` transition spike).
   - `A4` (Symmetrized multi-chain `B7` episodes): leaves pure-neural 2-hop untouched recall stagnant (`0.375 -> 0.375` warm, `0.375 -> 0.250` cold).

3. **Pure-Neural 2-Hop `BWT` Blindness**: Across `C191 v2`, `C193`, and `C194` (`16.4 -> 590 MB`), slot-level `vMF–GLRT` preserves orthogonal keys (`orth_bwt_err = 0.0`), yet end-to-end pure-neural multi-hop evaluation exhibits `untouched_acc_after = 0.0` (`BWT = -0.3125` on `Slice1`). Currently, `BWT = 0.0` (`untouched = 1.0000`) in full end-to-end language evaluation relies on `C196`/`C197`'s external causal episodic graph.

4. **`C199` v1 GPU Post-Training & Generation Collapse (`c199_agent_gpu.json`, `c199_eval_all_benchmarks.json`, `c199_internal_mechanics.json`)**: On `C194 Slice1` (`36k`), pure-neural `Suite A` and code/math byte-level BPC scale smoothly (`HumanEval+ = 0.6907 bpc`, `GSM8K = 0.7913 bpc`), yet unconstrained greedy/top-$p$ generation remains repetitive and scores `0.0000` (`0/4`) on `HumanEval+`, `MBPP+`, `GSM8K`, `MATH-500`, and `BFCL`. Executing `C199` v1 (`2000` SFT + `40` GRPO + `24` LOO-ROLL on `NVIDIA L4`, `2607.9s`) improved `--hybrid-1gb` MCQ/BABILong accuracy (`BBH 0.5000 -> 0.7500`, `BABILong qa1_0k 0.0000 -> 0.4167`, `qa1_1k 0.0833 -> 0.1667`, `PAWS-X FR 0.4167 -> 0.5833`, `SimpleBench 0.1000 -> 0.2000`), **but triggered severe pure-neural forgetting** (`DROPPED` as-is): `Suite A FR` regressed `1.2851 -> 8.4912 bpc` (`ctx_sens -0.1162`), `WT103 EN` regressed `1.8398 -> 7.6967 bpc`, `Suite D P6 VNM` dropped `+0.2969 -> -1.1094` (`hallucination = 0.7500`), open generation remained `0.0000` (CLI & eval), and speculative `tau` (`C206-1`) fell from `4.72–5.26` (`Slice1`) to `1.48–1.65 B/verify`. Root cause: `GRPO` ran without prose KL/replay anchor (`eval_pass1 0.7692 -> 0.6923`) and `LOO-ROLL` perturbed `ln_f`. `C194 Slice1` remains the healthy reference checkpoint while migrating the kept acceleration stack (`C205a + C203 + C206-1`) into `UCLM v3`.

5. **Symbolic vs. Neural Attribution in `C201` (`P10`, `P7`, `P3`)**:
   - In `P10`, exact OOD discovery (`1.0000`) is carried by the exact AST `R1` version space + active EIG (`active_eig_mdl_only = 1.0000`, `active_eig_uclm = 1.0000`), whereas `pure_neural` scores only **`0.0500`** (`mae = 757.72`, `modular_python = 0.2000`).
   - In `P7` vision counterfactuals (`n=60`), calibrating $\epsilon = 0.5$ optimizes clean agreement (`vision_agree_only = 0.9583`) but yields only `vision_b7_override_acc = 0.1333`. Increasing $\epsilon$ across `{0.20, 0.35, 0.50, 0.70, 0.85}` reveals a strict Pareto frontier (`b7_override`: `0.000 -> 0.083 -> 0.133 -> 0.200 -> 0.283` while `agree_only` drops `0.996 -> 0.992 -> 0.958 -> 0.900 -> 0.717`).
   - In `P3` (`n=500`), total AUC is `0.4945` (`acc = 0.5040`): `pawsx_fr` (`400` pairs) reaches `AUC = 0.6791` (`acc = 0.6300`), while the `141` low-lexical-overlap pairs (`100` `clear_fr` + `41` low-overlap `pawsx_fr`) drop to `AUC = 0.3966` (`acc = 0.2128`, `copy_paste_gap = 0.2912`).

6. **Semantic Memory Tradeoffs (`C200 v2`) & `C193` Pending Multi-Model GPU Run**: In `C200 v2`, improving `PAWS-X FR` (`0.6850` vs. target `> 0.68`) comes at the cost of dense reformulation recall (`V3_vMF_Ordered` drops to `recall@1 = 0.63` vs. `0.70` `V1` and `0.97` literal `SA-IS`), and raw retrieval injection hurts `Global-MMLU FR` (`0.4375 -> 0.2500`) and `Suite A FR` (`1.4355 -> 1.5182`) due to noisy span matches (`top_vmf_sim = 0.5171`). Full 4-way GPU parity runs (`DeepSeekMini` & `Qwen4Mini` vs. `UCLM_C193`) are verified on CPU/N0 and pending scheduled GPU execution.

7. **Additional Dropped Variants (`C203_SparseArk`, `C205b_TiedChainMTP`)**: Top-$K$ sparse Ark routing (`C203_SparseArk`) reduces analytic Ark activation VRAM `17.1x` (`256 -> 15 MB`) but slows CPU execution (`0.78x`) and slightly hurts `test_FR` (`+0.025 bpc`); weight-tied repeated inner blocks (`C205b_TiedChainMTP`) trail `B0` at `S=64` (`+0.0402 bpc`) and fail to match `C205a` speedups at `S=128`.

---

## 6. Reproducibility & Verified Artifact Index

All files are strictly typed (`mypy --strict`) and verified via `uv run pytest -q` and `N0` algebraic suites.

| Cycle | Script | Reproduction Command | Output Artifact (`experiments/research/results/`) |
|---|---|---|---|
| `C187` | `oracle/c187_uclm.py` | `uv run --project oracle python -u oracle/c187_uclm.py --s-width 64 --steps 360 --n-t1 36 --n-t2 16 --n-t3 40 --seed 187` | `c187_uclm.json` |
| `C188` | `oracle/c188_uclm_p2.py` | `uv run --project oracle python -u oracle/c188_uclm_p2.py` | `c188_uclm_p2.json` |
| `C189` | `oracle/c189_uclm_lang.py` | `uv run --project oracle python -u oracle/c189_uclm_lang.py` | `c189_uclm_lang.json` |
| `C190` | `oracle/c190_multimodal_unified.py` | `OMP_NUM_THREADS=4 uv run --project oracle python -u oracle/c190_multimodal_unified.py --s-width 64 --steps 550 --n-ep 24 --seed 190` | `c190_multimodal_unified.json` |
| `C191` | `oracle/c191_uclm_gpu_scale.py` | `uv run --project oracle python -u oracle/c191_uclm_gpu_scale.py --s-width 256 --steps 4000 --compile` | `c191_gpu_S256.json`, `c191_gpu_S256_v2.json` |
| `C192` | `oracle/c192_mdl_lemma_lib.py` | `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --project oracle python -u oracle/c192_mdl_lemma_lib.py` | `c192_mdl_lemma_lib.json` |
| `C193`/`C194` | `oracle/c193_frontier_arena.py` | GPU (`bf16` + `--compile`, `--models UCLM_C193`, `--s-width 256/512`, `--steps 4000/12000/36000`) | `c193_uclm_gpu_S256.json`, `c193_uclm_gpu_S512.json`, `c194_uclm_S256_bwtcheck.json`, `c194_uclm_S512_long.json`, `c194_uclm_S512_slice1.json` |
| `C195` | `oracle/c195_speed_kernels.py` & `oracle/c195_ablation_algo.py` | `OMP_NUM_THREADS=4 uv run --project oracle python -u oracle/c195_speed_kernels.py` & `c195_ablation_algo.py` | `c195_ablation_speed_cpu.json`, `c195_ablation_algo.json` |
| `C196` | `oracle/c196_nonparam_engine.py` | `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c196_nonparam_engine.py` | `c196_nonparam_bench.json` |
| `C197 v2` | `oracle/c197_hybrid_uclm_npm.py` & `oracle/eval_all_benchmarks.py` | `OMP_NUM_THREADS=4 uv run --project oracle python -u oracle/c197_hybrid_uclm_npm.py` & `oracle/eval_all_benchmarks.py --hybrid-1gb --n-items 12 --gen-items 4` | `c197_hybrid_bench.json`, `c197_hybrid_v2_1gb.json`, `c197_v2_samples_eval.json`, `c197_v2_slice1_samples_eval.json` |
| `C198` | `oracle/c198_looroll_agent.py` | `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c198_looroll_agent.py` | `c198_looroll_bench.json` |
| `C199` | `oracle/c199_agent_sft_grpo.py` | `uv run --project oracle python -u oracle/c199_agent_sft_grpo.py --n0-only` & `eval_all_benchmarks.py` | `c199_agent_gpu.json`, `c199_eval_all_benchmarks.json`, `c199_internal_mechanics.json` |
| `C200 v2` | `oracle/c200_vmf_semantic_memory.py` | `OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 uv run --project oracle python -u oracle/c200_vmf_semantic_memory.py` | `c200_v2_semantic_bench.json` |
| `C201` | `oracle/c201_unified_spec_core.py` | `uv run --project oracle python -u oracle/c201_unified_spec_core.py --s-width 64 --n-layers 2 --steps 1200` | `c201_unified_spec.json` |
| `C203` | `oracle/c203_lossless_speedup.py` | `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c203_lossless_speedup.py` | `c203_lossless_speedup.json` |
| `C205a` | `oracle/c205_rch_chain_mtp.py` | `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c205_rch_chain_mtp.py` | `c205_rch_chain_mtp.json` |
| `C206-1` | `oracle/c206_speculative_inference.py` | `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c206_speculative_inference.py --n0-only` | `c206_speculative_inference.json` |

---

## References

- **Engram**: *Conditional Memory via Scalable Lookup* (`arXiv:2601.07372`).
- **Ouro**: *Scaling Latent Reasoning via Looped Language Models* (`arXiv:2510.25741`).
- **Huginn**: *Scaling up Test-Time Compute with Latent Reasoning* (`arXiv:2502.05171`).
- **TRM**: *Less is More: Recursive Reasoning with Tiny Networks* (`arXiv:2510.04871`).
- **AZR**: *Absolute Zero: Reinforced Self-play Reasoning with Zero Data* (`arXiv:2505.03335`).
- **PREPING**: *Non-Parametric Language Modeling via Exact Suffix Retrieval* (`arXiv:2605.13880`).
- **Ark**: *Hyperspherical Associative Routing and Knowledge Persistence* (`arXiv:2612.06276`).
- **Gated DeltaNet (`GDN`) & `KDA+`**: Linear-complexity delta-rule recurrent architectures (`arXiv:2412.06464`, `arXiv:2611.34051`).
- **World Models Can Doubt**: Calibrated uncertainty and epistemic abstention (`arXiv:2611.34830`).
- **SADL**: Self-adaptive directional metric alignment (`arXiv:2611.21596`).
- **EGGROLL / LOO-ROLL**: Kaya & Hashemi (2026), *Backpropagation-Free Fine-Tuning via Antithetic and Leave-One-Out Rank-1 Perturbations*.
