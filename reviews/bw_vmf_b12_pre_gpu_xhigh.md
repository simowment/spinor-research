## Audit pré-GPU READ-ONLY — `BW-vMF-Chunk` & noyaux `B1`/`B2`

Aucun fichier modifié, aucun GPU lancé. Reproductions exécutées sur CPU (`python 3.13.5`, `torch 2.15.0+cpu`, pas de module `triton` installé localement).

### Résumé des points validés
- **`tools/colab_run.py --dry-run`** : `oracle/bw_vmf_kernels.py` **est bien inclus** automatiquement (`31` fichiers résolus par AST, `0.318 MB`).
- **CUDA SRAM `B2` (`oracle/bw_vmf_kernels.py:270-318`)** :
  - **Zéro data race, zéro divergence sur `__syncthreads()`** : `if (k < 63)` est uniforme sur tous les threads ; dans `trsm`, `__syncthreads()` est hors de `if (col <= k)` ; écritures disjointes par `(r, col)` (`grp = tid >> 6` ∈ `0..3`, `col = tid & 63` ∈ `0..63`, `256` threads = **8 warps**, pas 4).
  - **Exactitude algébrique** : `W` calcule bien `L^{-1}`, puis `wt_ptr[base + i] = W[i & 63][i >> 6]` écrit `L^{-T}`, d'où `W_T W_T^T = Sigma^{-1}`. Shared memory statique = `(64*65*2 + 64) * 4 = 33 536 B` (`32.75 KiB < 48 KiB`). Headers, `CUDAGuard`, `getCurrentCUDAStream`, `C10_CUDA_KERNEL_LAUNCH_CHECK`, `cpp_sources`/`cuda_sources`/`functions` conformes à `load_inline`.
- **`torch.compile(fullgraph=True)` sur CPU (`torch 2.15.0+cpu`)** : les 4 fonctions (`_bw_vmf_chunk_pre_assign`, `_bw_vmf_chunk_post_assign`, `_bw_vmf_chunk_bwd_post`, `_bw_vmf_chunk_bwd_pre`) passent en `fp32`, `bf16` sans autocast et `bf16` avec `autocast('cpu', bfloat16, enabled=True)` : **0 graph break**, **0 recompile**, `sigma_new` reste `torch.float32`, parité vs eager `dy=0.00` (bf16) / `4.10e-8` (fp32), `dsig=2.38e-7..4.77e-7`, `dkn=5.96e-8`.
- **Parité mathématique CPU `FP32`** :
  - `bw_vmf_chunk_scan` vs `ref` : `T=58, cs=24, pe=1` (`fwd=1.19e-7, bwd=3.58e-7`), `T=146, cs=64, pe=1` (`fwd=1.19e-7, bwd=4.77e-7`), `T=146, cs=64, pe=2` (`fwd=1.19e-7, bwd=2.45e-7`).
  - Cas limites `T=1, 64, 65` avec `tau`/`b_null` gelés : `fwd_diff <= 2.24e-8`, grads finis, `bb.grad` OK.
  - `step_decode` vs `fwd` à `pe=1` : `1.490e-7`.
  - `expand_capacity(new_n_heads=6, new_d_ff=160)` : `|dlogits| = 5.960e-8`.
  - Simulation exacte de `B1` (logique `int64` bitcast/shift de `pi_s`, `pi_t`, `sidx`, `_inv16`, fusion des 6 blocs sous-diagonaux, backward `g_pm`/`g_pl`/`g_pb`) : `sidx equal=True` sur random, zéros, `-0.0`/négatifs, subnormals/`+inf`, ties identiques ; `_inv16 max_abs=3.73e-9` ; fusion 64×64 `max_abs=1.49e-8` ; `(I-R)@M - I = 1.49e-8` ; `bwd` `0.00e+0`.
- **Routage optimiseur `_ProseMuonAdamW`** (`bench_bw_vmf_prose_n2_gpu.py`) : `.w_gates.*`, `.raw_tau`, `.raw_b_null`, `.raw_b_birth` correctement routés vers `adam_gates`.

---

### BLOCKER

1. **Risque OOM critique sur A100-40GB (`39.49 GiB`) à `mbs=16, T=4096, B=64, M=64, H=8, 8L`** (`oracle/bw_vmf_chunk.py:1418-1448`, `oracle/bench_bw_vmf_prose_n2_gpu.py:1100-1108`)
   - Détail exact calculé pour `ctx` de `_BWVMFChunkAutogradFn` (non fusionnable par `torch.compile`, `@torch.compiler.disable(recursive=False)` ligne `1720`) :
     - **`saved_full` (21 tenseurs, BF16 `mm_dtype`)** : `1494.00 MiB/couche` (`uh_qkm` 192, `u_inv_norm` 6, `u_norm_ok` 1.5, `sim_all_raw` 256, `sim_all_ok` 128, `probs_k` 129, `a_all` 129, `v_hat` 64, `sigma_c` 2, `g_eff` 2, `m_inv` 64, `x_sol` 64, `w_assign` 64, `inv_s` 2, `slot_idx` 0.5, `w_eff` 128, `beta_old` 2, `nk_new` 128, `inv_nk_norm` 2, `c_new` 2, `v_new` 128) → **`11.672 GiB` sur 8L**.
     - **`k_ckpt, v_ckpt, p_ckpt, c_ckpt` (FP32)** : `386.00 MiB/couche` → **`3.016 GiB` sur 8L**.
     - **`q_bh, k_bh, v_bh, g_bh, a_bh` sauvegardés** : `196.00 MiB/couche` → **`1.531 GiB` sur 8L**.
     - **Sous-total incompressible `ctx` × 8L = `16.219 GiB`**.
   - **Mesure empirique `saved_tensors_hooks` (delta `mbs=2 - mbs=1`, `T=128`, `_mm_dtype` forcé à `bfloat16`, extrapolé `×512`)** :
     - Hors-scan d'un bloc (`exp_sphere` ×2 en FP32, `F.normalize` Q/K/V en FP32, `SwiGLU`, `w_q/k/v/o`) : **`21.848 GiB` sur 8L** (bloc isolé : `38.067 GiB` ; modèle complet 8L : **`37.286 GiB`** de `saved_tensors` seuls, dont ~`9× FP32 [16,4096,8,64]` = `9.0 GiB`, `3× BF16 [16,4096,1520]` = `4.45 GiB`, `3× FP32 [16,8,4096,64]` = `3.0 GiB`, plus tenseurs 2D/reshaped).
     - En ajoutant params+grads+opt (`~0.53–0.55 GiB`), temporaires backward actifs (`q_full..da_full` = `652 MiB`), `_chunked_ce` et workspace/fragmentation CUDA (`~1–2 GiB`), le pic estimé en eager est **`39.5 – 41.5 GiB`** (dépasse/frôle `39.49 GiB`).
     - Même si `torch.compile(_ProseHiddenTrunk(m))` fusionne/rematérialise une partie des `exp_sphere` hors-scan (8 segments séparés autour du graph break), lancer `--micro-batch-size 16` en défaut présente un fort risque d'OOM dès le warmup/step 1.
   - **Correctif** : passer à **`--micro-batch-size 8`** (avec `ga=2`, même `eff=65536`, divise les activations par ~2 → `~19–21 GiB`), et/ou ajouter `torch.utils.checkpoint` autour de `exp_sphere`/bloc ; accessoirement supprimer la sauvegarde de `sim_all_ok`/`u_norm_ok` (`1.01 GiB`) en les recalculant à la volée, et éviter `nk_new`/`v_new` si recomputés.

---

### HIGH

1. **Troncature `FP32 -> BF16` de `w_assign` (et `m_inv`, `x_sol`) dans `saved_full[10..12]` / `saved_tail`** (`oracle/bw_vmf_chunk.py:1430-1432, 1484, 1536-1538, 793-795`)
   - En forward, `probs_k = torch.softmax(logits_k, dim=-1)` est **FP32**, donc `p_mem, p_loc, p_birth` et les sorties `w_assign, m_inv, x_sol` de `B1` sont **FP32**.
   - `saved_full[10..12]` (et `saved_tail`) les castent en `mm_dtype` (`bf16` sous autocast CUDA).
   - Dans `_bw_vmf_chunk_bwd_post:793-795`, `raw_aw = g_eff * w_assign`, `a_write = raw_aw.clamp(0.0, _WRITE_CAP=0.9999)`, `g_log_stay / (1.0 - a_write)`, `mask_aw = (raw_aw >= 0.0) & (raw_aw <= _WRITE_CAP)`.
   - **Preuve empirique CPU** :
     - `raw_w = [0.9999, 0.99985, 0.9995, 0.998, 0.996, 0.992]` → `w_bf16 = [1.0, 1.0, 1.0, 0.99609375, 0.99609375, 0.9921875]`.
     - `1/(1-w)` passe de `[9998.3, 6665.6, 1999.9, 500.0, 250.0, 125.0]` à `[MASKED/0, MASKED/0, MASKED/0, 256.0, 256.0, 128.0]` (gradient annulé ou erroné d'un facteur `2x`).
     - Test complet BF16 (`high g_eff`) vs ref BF16 : `grad q max_abs=3.125e-2 (rel 6.0e-3)`, `grad k max_abs=3.906e-2 (rel 6.8e-3)` ; isolation `B1.bwd` avec `w/m/x` castés en BF16 : `gpm=2.50e-3, gpl=1.80e-3, gpb=2.48e-3`.
   - **Correctif** : stocker `saved_full[12]` (`w_assign`) en `torch.float32` (`+0.5 GiB` sur 8L), ou sauver `a_write`/`mask_aw` calculés en FP32 dans `post_assign`. Idéalement garder aussi `m_inv`/`x_sol` en FP32 si la VRAM le permet après passage à `mbs=8`.

2. **Triton `B1` : `tl.sort` sur `tl.int64` non vérifiable localement + forte pression registres / spilling en `bwd`** (`oracle/bw_vmf_kernels.py:211-256`)
   - `triton` n'est pas installé localement, donc la compilation CUDA de `tl.sort` sur `tl.int64` (`pi_s`, `pi_t`, `sidx`, lignes `218-220`) doit impérativement être validée au preflight `0a)` sur Colab A100 (certains chemins/versions Triton 3.x ont des restrictions ou surcoûts sur `tl.sort(int64)` via `xor_sum`). À noter que `sidx = tl.sort((pi_t << 6) | pi_s) & 63` tient entièrement dans **`tl.int32`** (`<= 4095`).
   - Dans `_bw_vmf_nilp_assign_bwd_kernel` (`lines 245-256`), `gw, wf, xf, gx, m, gwd, gpl` sont des matrices `[64, 64]` `tl.float32` (`32 floats/thread` par matrice à `num_warps=4`, 128 threads), et dans `_bw_vmf_nilp_assign_fwd_kernel`, `w0..w3` (4×`[16,64]` FP32) + `m11..m44` (10×`[16,16]` FP32) coexistent (risque élevé de **register spilling** en local memory et régression possible vs cuBLAS `bmm`).
   - **Correctif** : caster `pi_t, pi_s` en `int32` pour le 3e `tl.sort`, vérifier `kernel.n_spills` / le temps de `B1` vs ref PyTorch dans le preflight `0a)`, et augmenter `num_warps=8` ou tuiler `B1.bwd` en blocs si `n_spills > 0`.

3. **`step_decode` diverge de `forward` quand `prec_update_every > 1`** (`oracle/bw_vmf_chunk.py:2081-2095`)
   - Lors du flush à `r + 1 == self.chunk_size`, `step_decode` appelle `_bw_vmf_chunk_step_impl(...)` sans `update_whitener` (donc `True` à chaque bloc), et `BWVMFChunkState` ne stocke pas d'index de chunk.
   - **Preuve empirique CPU** : `pe=1` → `max_abs = 1.490e-7`, `pe=2` → `max_abs = 4.582e-3`.
   - **Correctif** : stocker `chunk_idx: int = 0` dans `BWVMFChunkState` et passer `update_whitener=(chunk_idx == 0 or chunk_idx % self.prec_update_every == 0)` dans `step_decode` (ou lever `ValueError` si `prec_update_every != 1` dans `step_decode`).

---

### MEDIUM

1. **Trous dans le preflight `_check_chunk_parallel_parity_cuda`** (`oracle/bench_bw_vmf_prose_n2_gpu.py:501-525, 560-605`)
   - Test `2)` (`T=2*C+18`) appelle `bw_vmf_chunk_scan_ref` et `bw_vmf_chunk_scan` **sans** `prec_update_every=prec_update_every` (teste toujours `pe=1`).
   - Test `0b)` (`b2_resid >= 1e-4` sur `cond=3000` en FP32) : sur 10 tirages CPU FP32, `min=4.139e-5, max=6.297e-5` (marge `< 2x` face au bruit d'arrondi FMA `O(cond * eps_fp32) ~ 3.6e-4`). Envisager un seuil `5e-4` (ou comparer principalement `b2_vs_ref`).
   - Test `3)` (BF16 Tensor Core) vérifie `isfinite`, mais n'impose aucune borne sur `bf16_fwd_vs_fp32_mean_abs` ni ne vérifie la proximité de `_WRITE_CAP`.
   - **Correctif** : transmettre `prec_update_every=prec_update_every` au test `2)` et ajouter un check de parité BF16 relatif / `b2_resid < 2e-4` (si le tirage GPU varie).

2. **`_probe_inference_all` omet le coût amorti du flush `B2` dans `ms_per_tok`** (`oracle/bench_bw_vmf_prose_n2_gpu.py:713-736`)
   - Prefill de `min(tl, 8)` tokens suivi de `ng=16` pas (`r` reste dans `8..24 < 64`) : aucun flush de bloc (`_bw_vmf_chunk_step_impl` + Cholesky) n'est jamais déclenché pendant la mesure de `ms_per_tok`.
   - **Correctif** : préremplir jusqu'à `min(tl, max(8, chunk_size - 4))` ou mesurer `ng >= chunk_size` pas pour inclure 1 flush réel.

3. **Observabilité trompeuse de `bw_cuda_ext_available` si `load_inline` échoue (ex. absence de `ninja`)** (`oracle/bw_vmf_kernels.py:32, 338-360`, `oracle/bench_bw_vmf_prose_n2_gpu.py:1170`)
   - `CUDA_EXT_AVAILABLE` est évalué à l'import (`cuda_is_available and which("nvcc")`) et ne reflète ni la présence de `ninja` ni l'échec effectif de `load_inline` (`_CUDA_EXT_FAILED = True`, repli avec `RuntimeWarning`).
   - **Correctif** : exposer une fonction `is_cuda_ext_loaded()` (`_CUDA_EXT_MODULE is not None`) dans `meta` et journaliser `_CUDA_EXT_FAILED` après le preflight `0b)`.

4. **Recompilation Dynamo `bh=128` → `bh=8` en évaluation** (`oracle/bw_vmf_chunk.py:1188`)
   - `DiaBLa`/`Needle`/`FineWeb` ont souvent `seq_len >= 2*cs`, donc `compile_active=True` pour `bh=8` (alors que `bh=128` a été compilé au train). Comme `n_full` boucle sur des chunks fixes `cs=64` et que le tail est eager, il n'y aura qu'1 recompilation supplémentaire par mode (2 `< cache_size_limit=8`, donc pas de `FailOnRecompileLimitHit`), mais un surcoût de compile à prévoir.
   - **Correctif** : remplacer `(bh >= 32 or seq_len >= 2 * cs)` par `bh >= 32` si l'on veut éviter la compile `bh=8` sur les petits evals.

---

### MINOR

1. **`_can_triton`** (`oracle/bw_vmf_kernels.py:259-261`) ne vérifie pas `ndim == 3`, `bh > 0`, ni les shapes de `p_loc` (`[BH,64,64]`), `c_det`/`p_birth`/`g_eff` (`[BH,64]`).
2. **`_nilp_assign_bwd_ref` / `_bw_vmf_nilp_assign_bwd_kernel`** (`oracle/bw_vmf_kernels.py:106-114, 245-256`) ignorent `s_ok` (`s_raw < 1e-6`) ; sans effet nominal (les lignes de `p_mem + p_birth * b_oh` somment à `1` et `(I-R)^{-1} >= I`), mais divergence `9.11e+3` si entrée dégénérée `< 1e-6`.
3. **`_invert_unit_lower_block`** (`oracle/bw_vmf_kernels.py:65`) fait une assignation in-place incompatible avec autograd si `_nilp_assign_fwd_ref` était appelé hors `no_grad` (non atteint actuellement).
4. **`bw_vmf_cholesky_trsm_64_kernel`** (`oracle/bw_vmf_kernels.py:277, 368`) : `256` threads = `8 warps` ; `fmaxf(S[k][k], 1e-6f)` est inactif pour `Sigma >= I` mais masquerait une entrée non-SPD ; `bw_vmf_cholesky_trsm_64` détache silencieusement si `sigma.requires_grad=True` sur la branche CUDA.
5. **`_mm_dtype`** (`oracle/bw_vmf_chunk.py:1933`) ne teste que `cuda` autocast (retombe en `float32` sous autocast CPU).
6. **`_check_chunk_parallel_parity_cuda`** : `triton_bwd` vérifie `max < 1e-4` alors que `input_precision="ieee"` sur FP32 vs BF16 `p_mem` peut être vérifié mais noter que `_bw_vmf_nilp_assign_fwd_kernel` convertit bien tout en `fp32` avant de caster `m`/`x` en `dt` (parité exacte avec `_nilp_assign_fwd_ref`).