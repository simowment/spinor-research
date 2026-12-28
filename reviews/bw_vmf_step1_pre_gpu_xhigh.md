# Audit adversarial pré-GPU — Étape 1 (`BW-vMF-CRP` `B1` split, Option B RoPE, CUDAGraph)

- **Périmètre relu (lecture seule)** : `git diff` + fichiers complets `oracle/bw_vmf_kernels.py`, `oracle/bw_vmf_chunk.py`, `oracle/bench_bw_vmf_prose_n2_gpu.py`, `oracle/bench_bw_vmf_clrs.py`, `oracle/test_bw_vmf_kernels.py`, `oracle/test_bw_vmf_chunk.py` (+ `oracle/exp_harness.py`, `oracle/sl2c_spinor.py`).
- **Verdict global** : **GO** (0 bug **High** bloquant ; **2 Medium** non bloquants côté performance/marge préflight CUDA ; plusieurs **Minor** de couverture et d'hygiène).

## Vérifications exécutées (CPU)

- `ruff check` & `ruff format --check` (6 fichiers) : **PASS** (`6 files already formatted`).
- `mypy --explicit-package-bases --python-executable oracle/.venv/bin/python --ignore-missing-imports --strict` (6 fichiers) : **0 erreur de type réelle** (3 `unused-ignore` seulement : `bw_vmf_kernels.py:19-20`, `test_bw_vmf_kernels.py:12` car `triton`/`pytest` résolus).
- `PYTHONPATH=.venv/lib/python3.13/site-packages:. oracle/.venv/bin/python -m pytest oracle/test_bw_vmf_kernels.py oracle/test_bw_vmf_chunk.py -q` : **24 passed in 3.55s**.
- **Non exécuté** : exécution GPU réelle (Triton `B1`, CUDA SRAM `B2`, capture/replay `CUDAGraph`, `torch.compile` CUDA) faute de GPU local.

---

## Findings classés par sévérité

### High
Aucun.

### Medium

1. **Pression registres / risque de spill SM80 dans les noyaux Triton `B1` splités**
   - `oracle/bw_vmf_kernels.py:218-333` (`_bw_vmf_nilp_assign_fwd_kernel`, `num_warps=4` ; `_bw_vmf_nilp_assign_bwd_kernel`, `num_warps=8`).
   - En **forward**, garder simultanément `pm0..pm3` **et** `pb0..pb3` (`8 × (16, 64)` FP32 = `8 192` flottants = `64` floats/thread à 128 threads, **2×** avant le split) jusqu'à `rb=3` avec `m41..m44` et les accumulateurs `_d32` peut provoquer du register spilling ou faire chuter l'occupancy.
   - En **backward**, 5 tuiles complètes `(64, 64)` FP32 (`gw, gwb, wf, wbf, xf` puis `wbf, xf, gx_mem, d_gx_birth, mt` = `~80` floats/thread à 256 threads) sont simultanément vivantes autour de **4** `tl.dot(..., input_precision="ieee")` `64×64` (vs 3 avant le split).
   - **Action pré-run / contrôle A100** : surveiller `b1_triton_fwd_ms`, `b1_triton_bwd_ms` vs `b1_ref_*` dans `[kernels_parity]` (ne bloque pas la justesse numérique, mais peut consommer une part notable du temps couche si spill > 0).

2. **Seuil `b1_bf16_fwd_abs < 5e-4` fragile aux bascules 1-ULP BF16**
   - `oracle/bench_bw_vmf_prose_n2_gpu.py:477-498`.
   - `b1_bf16_fwd_abs` compare `m_r.float() - m_t.float()` et `x_r.float() - x_t.float()` après quantification `BF16` (`max_m_bf16 = 1.0`, ULP BF16 `= 7.81e-3` ; `max_x_bf16 = 0.0918`, ULP BF16 `= 4.88e-4` mesuré sur CPU à `seed=202601`). Le split `x_mem + x_birth` modifie légèrement l'arrondi FP32 vs `m @ (p_mem + b_oh)` ; un écart `~1e-7` entre `tl.dot("ieee")` et `torch.bmm` sur un point milieu BF16 ferait sauter `m_r - m_t` / `x_r - x_t` de 1 ULP (`>= 5e-4`) et échouerait le préflight (faux positif), et `b1_bf16_bwd_abs < 1e-3` hérite de `m_r/x_r` vs `m_t/x_t`.
   - **Action** : si le préflight lève sur `b1_bf16_*` uniquement (avec `b1_fp32_* < 1e-4` et `w_r - w_t`, `wb_r - wb_t`, `is_r - is_t` FP32 propres), comparer `m/x` avec une tolérance BF16 (ex. `1e-2` ou en FP32 avant cast) plutôt que `5e-4`.

### Minor

1. **`_eval_nll_by_chunk_pos` code `chunk_size=64` en dur** — `oracle/bench_bw_vmf_prose_n2_gpu.py:1438` (ne passe pas `chunk_size`). Si un run utilise `--chunk-size 128` ou `32` (ou mode smoke `A8` à `chunk_size=16`), le modulo `pos % 64` ne correspond plus aux frontières de bloc. Pas de fuite ni d'OOM (`B=1`, `inference_mode()`).
2. **Step `2b` CUDAGraph vérifié en FP32 uniquement** — `oracle/bench_bw_vmf_prose_n2_gpu.py:787-911`. Le chemin `CUDAGraph` en `BF16` est exercé par le microbench Step `4` (`lines 1039-1095`), sans assertion de parité numérique contre `ref`. Aussi `mbs_bm = 16` est codé en dur en Step `4` même si `vgb < 45.0` (1 seule couche donc sans OOM, mais `est_8l_kt_s` ne reflète alors pas `mbs=8` sur A100-40GB).
3. **Surcoût VRAM `w_birth` + `mi`/`xs` FP32 en CUDAGraph** — `oracle/bw_vmf_chunk.py:1482`, `2029-2032`. Sauvegarder `w_birth` en FP32 ajoute `+2 MiB/chunk` (`+1.0 GiB` sur 8 couches à `mbs=16`, `+0.5 GiB` à `mbs=8`). De plus, `p_mem` étant FP32 (sortie de `softmax(logits_k)`), `bw_vmf_nilp_assign_fwd` produit `m_inv`/`x_sol` en FP32 : `saved_full` les downcast en `mm_dtype` (`BF16`), tandis que `_ChunkScanGraphRunner._saved` les garde en FP32 (`+1.0 GiB` pré-existant sur 8 couches à `mbs=16`, `+0.5 GiB` à `mbs=8`). À vérifier dans `peak_vram_gb` (confortable sur A100-80GB et à `mbs=8` sur 40GB).
4. **Écart doc design vs config sur `alpha_bias_range`** — `oracle/bw_vmf_chunk.py:204`, `oracle/bench_bw_vmf_prose_n2_gpu.py:230`. `alpha_bias_range=(-8.52, -3.89)` donne `sigmoid ∈ [0.000199, 0.020036]` (`H=8` et `H=5`), alors que `reviews/bw_vmf_prose_sota_neon_design.md` §2B.3 mentionnait `[2e-4, 0.08]`. Cohérent entre `A8` et `T6` (mais à confirmer si la borne haute `0.02` vs `0.08` est voulue).
5. **Couverture préflight et diagnostics `T6` dans `bench_bw_vmf_clrs.py`** — `oracle/bench_bw_vmf_clrs.py:318-360, 456`. `T6_bw_vmf_sovereign_fp` ne déclenche pas de parité `B1`/`B2` ni de `bw_diag` (`bw_backend` affiche `"pytorch_ref"` même si `T6` utilise `use_kernels=True`). Lancer d'abord le préflight Prose `A8` avant `T6 --use-triton`.
6. **Garde `retain_graph=True` dans `_BWVMFChunkAutogradFn.backward`** — `oracle/bw_vmf_chunk.py:2301-2303`. `ctx._graph_runner = None` dans le `finally` ferait échouer un éventuel 2e `backward()` sur le même graphe (`saved_tensors` vide). Sans impact en entraînement standard.
7. **Couverture de tests CPU (`test_bw_vmf_kernels.py`, `test_bw_vmf_chunk.py`)** — aucun test n'est vacueux, mais quelques angles restent non couverts hors CUDA :
   - `test_a_evict_no_spurious_eviction` teste `p_loc=0` (`M=I`), sans couplage `(I - R)^{-1}` (couvert toutefois par `test_b1_gradcheck_w_birth` et `test_03`).
   - `test_06_b2_backend_and_triton_jit_no_module_globals` ne scanne que `ast.Assign` préfixés `_` (ignore `ast.AnnAssign` et les noms sans `_`).
   - `test_03` section `eval no_grad` omet `phi_rot` non vide.
   - `test_10` vérifie FP32 sur `saved_full` (`14+10`, `14+11`), pas sur `saved_tail` (`33+10`, `33+11`, vérifiés `.float()` dans le code à `bw_vmf_chunk.py:2167-2168`), et ne teste pas de tolérance numérique multi-chunks en BF16 (chunk 0 uniquement en `2c`).
   - `test_init_calibration_chunk0_and_match` (`lines 1240-1265`) réécrit le softmax en ligne au lieu d'appeler `_bw_vmf_chunk_pre_assign` / `BWVMFChunkLayer` : une régression sur `l_birth` dans `bw_vmf_chunk.py` ne le ferait pas échouer.
   - `test_11` ne couvre que le repli CPU (`CUDAGraph` réel couvert uniquement sur A100).
   - Cas théoriques bénins dans `bw_vmf_kernels.py` : `s_ok` (`iv < 999999.0`) crée une micro-bande `[1e-6, 1.000001e-6]` ; `0x7FFFFFFF - b64` suppose `bm` fini (ok car `p_birth, g_eff ∈ [0, 1]`) ; `wbf > 0.0` suppose absence de underflow subnormal `< 1e-38` ; `bw_vmf_kernels.py:19-20` et `test_bw_vmf_kernels.py:12` ont 3 `# type: ignore` devenus inutiles sous `oracle/.venv`.

---

## Checklist des 5 axes audités

| Axe | Statut | Détails vérifiés |
|---|---|---|
| **1. Noyaux Triton `B1`** | **PASS (Medium perf)** | Offsets `pid * 4096 + r[:, None] * 64 + c[None, :]`, `tl.int64` anti-overflow, broadcasts `_ldw_split`/`_ns_split`, bit-sort `tl.sort` exact (`pi_t << 6 \| pi_s`), dérivée analytique exacte de `(w_assign, w_birth)` (`g_pm`, `d_gp`, `g_pb_mat`, `x_birth = wbf / iv[:, None]`, `gpl` `r > c`), 0 aliasing (`torch.empty`), **0 constante globale** dans les 9 `@triton.jit`. |
| **2. `_ChunkScanGraphRunner` & `_BWVMFChunkAutogradFn`** | **PASS** | `saved_full` / `saved_tail` : `14` tenseurs de base + `8` pre + `6` B1 (`m_inv, x_sol, w_assign, w_birth, inv_s, slot_idx`) + `5` post (`n_ctx = 19`), indices `14+10`/`14+11` FP32 et `saved_tail[14:]` exacts. `self._saved` 13-tuple identique pack/unpack (`k_in, v_in, p_in, c_in, k_nxt, pre_c, wa, wb, mi, xs, is_, si, post_c`), 17 args `bwd_post_fn`, 34 args `bwd_pre_fn`, 21 entrées / 21 sorties sur les deux branches. Buffers `g_omega_bh`, `phi_rot`, `dg_omega_out` câblés sans aliasing (`zeros_like` dans `bwd_graph`, `.clone()` avant release). Compatible `torch.compile(fullgraph=True)` (`mode="default"`, aucun noyau dans Dynamo, cache cléé par `(mode, dtype, n_rot_pairs)`). |
| **3. Option B RoPE partiel intra-bloc** | **PASS** | `_rotate_partial_fwd` / `_rotate_partial_bwd` : signes exacts (`g_theta = g_o*ur_e - g_e*ur_o`, `gu_e = g_e*cos + g_o*sin`, `gu_o = -g_e*sin + g_o*cos`), réduction `dg_omega` exacte (`dim=(1,2)` puis `.view(bsz, n_heads).sum(0)`), masque clamp `s_q_loc_ok = (raw >= -1) & (raw <= 1)` exact, `step_decode` (incl. flush `r+1 == chunk_size`, `loc_k` FP32, `prec_update_every`, `chunk_size=1`) exact vs `forward`, `expand_capacity` (`raw_omega[:old_h]`, `alpha_bias_range`, `n_new_h==1` et `>1`, `_graph_cache.clear()`) exact. |
| **4. `bench_bw_vmf_prose_n2_gpu.py` & `bench_bw_vmf_clrs.py`** | **PASS (Medium BF16 tol)** | `_check_chunk_parallel_parity_cuda` entièrement câblé sur `gwb_k`/`g_omega`/`phi_rot` (étapes `0a, 0b, 1, 2, 2b, 3, 4`). `_ProseMuonAdamW` route `.raw_omega` vers `adam_gates` (`lr = 0.5 * lr_adam_base`, `wd = 0.0`). `_eval_nll_by_chunk_pos` sans fuite ni OOM (minor `chunk_size=64` en dur). `T6_bw_vmf_sovereign_fp` aligné sur les défauts `BWVMFChunkConfig` (`tau` dérivé de `sqrt(d_h)`, `alpha_bias_range=(-8.52, -3.89)`, `read_null_init=0.0`, `birth_init=0.0`, `lam_0_init=0.05`). |
| **5. Tests `test_bw_vmf_kernels.py` & `test_bw_vmf_chunk.py`** | **PASS (24/24 CPU)** | Aucun test vacueux ; lacunes mineures documentées ci-dessus (exécution Triton/CUDA/CUDAGraph réservée au préflight A100). |

## Recommandation avant lancement A100

**GO** pour lancer d'abord le préflight Prose `A8_bw_vmf_chunk_8l` puis les runs **Prose 4K** et **CLRS N=36 `T6 --use-triton`**, en vérifiant dans les logs préflight :
1. `B1` (`b1_triton_fwd_ms`, `b1_triton_bwd_ms` vs `b1_ref_*` et absence d'échec BF16 1-ULP sur `b1_bf16_fwd_abs`),
2. `cg_fwd_abs`, `cg_bwd_abs`, `cg_double_fwd_abs` et `peak_vram_gb` (marge sur A100-40GB si non-80GB).
