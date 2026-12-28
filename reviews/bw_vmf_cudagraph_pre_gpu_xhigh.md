# Verdict audit pré-GPU (lecture seule)

**Aucun `BLOCKER` syntaxique ou mathématique bloquant la parité**, mais **1 risque `HIGH` d'OOM sur A100-40GB** (`--micro-batch-size 16` sur 8 couches avec 8 pools `CUDAGraph`), **3 points `MEDIUM`**, et **5 points `MINOR`**. Aucun fichier modifié, aucun GPU lancé.

---

## Findings classés par sévérité

### HIGH
1. **Risque OOM élevé sur A100-40GB à `mbs=16, T=4096, 8 couches, pe=1` (`oracle/bw_vmf_chunk.py` + `oracle/bench_bw_vmf_prose_n2_gpu.py:986,988,1391`)**
   - Calcul exact par couche (`bh=128, n_full=64, cs=64, M=64, d_h=64, mm_dtype=bf16, pe=1`) :
     - Buffers statiques `__init__` (`q_full..dv_fin`, `eye`, `tril`) : `272.05 MiB/couche` (**`2.125 GiB` × 8**).
     - `self._saved` (tenseurs uniques retenus, `k_in/v_in/p_in/c_in` alias du chunk précédent et `c_new` alias de `cc`, `sc` non retenu hors `s_fin`) : `21.34 MiB × 64 = 1366.00 MiB/couche` (**`10.672 GiB` × 8**), dont `w_assign + w_eff` FP32 = **`2.000 GiB` × 8** et `pc` (`pe=1`) = **`1.000 GiB` × 8**.
     - `s_fin` (`2 MiB`) + `y_chunks + y_out` (`2 × 64 MiB = 128 MiB`) + `dq_l..da_l + stacks + scalaires` (`396 MiB`) = `526.00 MiB/couche`.
     - **Plancher exact `self.pool` seul (zéro transitoire, zéro fragmentation)** : `1892.00 MiB/couche` (**`14.781 GiB` × 8**).
     - **Plancher exact 8 runners (`io + pool`)** : **`16.907 GiB`** (+ ~40–80 MiB/couche de transitoires dans le pool et fragmentation entre **8 pools isolés** ne partageant pas leurs blocs libres → ~`17.5–18.5 GiB` réels).
     - **Activations hors graphe (8 couches, estimation prudente)** : `mem_act` (`q_raw/k_raw/v_raw` FP32 + `q/k/v/x_in/y_bt` BF16 + gates) ≈ `776 MiB/couche` (`6.06 GiB`), `SwiGLU` (`d_ff=1520`) ≈ `824 MiB/couche` (`6.44 GiB`), `exp_sphere × 2` FP32 ≥ `512 MiB/couche` (`4.00+ GiB`) → **`~16.5+ GiB`**.
     - Paramètres + grads + Muon/AdamW (≈ `35.5M` params) ≈ `0.40 GiB`, contexte CUDA + clones backward (`dq_g..da_g` = `256 MiB/couche`).
     - **Total estimé à `mbs=16`** : **`~34–39+ GiB`** contre ~`39.2 GiB` utilisables sur **A100-40GB** (marge quasi nulle, OOM probable ; sûr sur **A100-80GB**).
     - **Total estimé à `mbs=8`** : **`~18–21 GiB`** (plancher 8 runners = **`8.45 GiB`** + activations ≈ `8.25 GiB` + params/ctx).
   - Le microbench `4)` (`bench_bw_vmf_prose_n2_gpu.py:986-988`) ne mesure qu'**1 couche** (`~2.87 GiB`) et masque totalement l'OOM 8 couches. De plus, `del opt, comp` (`:1322`) laisse les 8 `_graph_cache` actifs pendant toute l'évaluation jusqu'à `del m`.

### MEDIUM
2. **Pression registres & réductions cross-warp dans `_bw_vmf_cholesky_trsm_64_triton_kernel` + couplage preflight (`oracle/bw_vmf_kernels.py` + `bench_bw_vmf_prose_n2_gpu.py:514`)**
   - Avec `num_warps=4` (128 threads), `s` (`64×64` FP32 = 32 reg/thread) et `w` (32 reg/thread) + `v` (32 reg/thread) + produits externes (`32` reg/thread) coexistent en registres (>128–160+ reg/thread, risque de spill local). Chaque itération exécute 2 réductions complètes `tl.sum` cross-warp (`64×2 + 63×2 = 254` réductions + barrières par matrice) contre `S[64][65]`/`W[64][65]` en SRAM CUDA (`256` threads) pour `B2` `cuda_sram`.
   - Note compilation : `for k in range(64)` / `range(63)` en Triton 3.x s'abaisse en boucle dynamique `scf.for` (contrairement à `tl.static_range` qui déroule) : pas d'explosion d'IR attendue.
   - `test 0b)` (`:514`) compile et exécute **systématiquement** le noyau Triton `B2` dès que `TRITON_AVAILABLE=True`, même si `cuda_sram` est déjà chargé ; une lenteur/erreur de compilation ou spill Triton bloque alors tout le run dès le preflight.
3. **Cache `_COMPILED_CHUNK_CORE_CACHE` non cléé par `autocast_enabled` (`oracle/bw_vmf_chunk.py`)**
   - `capture()` (`:1179`) tourne sous `torch.amp.autocast(device_type=dev.type, enabled=False)` (cohérent avec `mm_dtype` figé avant entrée). En revanche, les chemins hors graphe (repli `is_leased()`, `has_tail=True`, `eval`) appelés sous `autocast('cuda', bfloat16)` partagent la même clé `(mode, dtype)` → guard Dynamo `is_autocast_enabled` et recompilation supplémentaire de `pre_fn/post_fn/bwd_post_fn/bwd_pre_fn` (surcoût latence, pas d'erreur numérique). `mode="default"` n'active pas de cudagraphs internes, donc compose proprement avec `torch.cuda.graph`.
4. **Interaction `expandable_segments:True` + `torch.cuda.graph_pool_handle()` (`tools/colab_run.py:158` + `oracle/bw_vmf_chunk.py:1059`)**
   - `PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'` est injecté avant import `torch` et propagé au worker via `os.environ` hérité. Sans NCCL ici (pas d'IMA `NCCL_GRAPH_REGISTER`), mais PyTorch a des bugs historiques d'assert allocateur (`curr_block->next == nullptr`) entre segments VMM extensibles et pools privés de graphes lors de captures/redimensionnements. À surveiller sur le premier run CUDA réel (et garder un repli sans `expandable_segments` si assert allocateur).

### MINOR
5. **Cache pollué si `runner.capture()` échoue en cours de route (`oracle/bw_vmf_chunk.py:1701-1704`)** : `graph_cache[g_key] = runner` est inséré avant `runner.capture(...)`. Un OOM ou erreur CUDA pendant la capture laisse un `runner` partiel (`captured=False`) avec ses buffers/pool en mémoire.
6. **`tools/colab_run.py:159-161` ignore l'échec d'installation de `ninja`** : `subprocess.run(cmd, check=False)` n'affiche ni échec ni `shutil.which('ninja')` après installation. Sur Colab standard (`/usr/bin/python3` → `/usr/local/bin/ninja` dans `PATH`), `shutil.which('ninja')` et `torch.utils.cpp_extension.is_ninja_available()` (qui exécute `subprocess.check_output(['ninja', '--version'])` sans cache) voient bien le binaire dans le même process Python et ses sous-processus. Le timeout `_execute` de 90 s couvre `ninja + tokenizers + fla-core==0.6.2` cumulés.
7. **`b2_backend_name()` ne déclenche pas le chargement paresseux (`oracle/bw_vmf_kernels.py`)** : teste `_CUDA_EXT_MODULE is not None`. Appelé avant un premier `bw_vmf_cholesky_trsm_64(...)`, il retourne `"triton"` même si `cuda_sram` est disponible. Dans `bench_bw_vmf_prose_n2_gpu.py`, l'ordre est correct (`wt_ext_b2` avant `:581`).
8. **Trou de couverture dans `test 2b)` (`oracle/bench_bw_vmf_prose_n2_gpu.py:752`)** : vérifie `capture+replay` (2 échelles `1.0` et `0.85`, ce qui attrape bien une non-remise à zéro de `dtau/dbn/dbb`) et le repli double-forward sous bail actif, mais uniquement en FP32 (`allow_tf32=False`) et sans `d_k_fin`/`d_v_fin` non nuls.
9. **Double allocation `torch.stack` dans les graphes (`oracle/bw_vmf_chunk.py:1312` + `bwd_graph`)** : `y_chunks` + `y_out` et `dq_l..da_l` + stacks coûtent `0.50 + 1.55 = 2.05 GiB` cumulés sur 8 couches à `mbs=16`. De plus, `backward(retain_graph=True)` casserait au 2e appel (`ctx._graph_runner` mis à `None` après `release_lease()` à `:2070` → chute vers la branche sans `ctx.meta`). Enfin `old_blk.mem._graph_cache.clear()` (`:3329`) mute le modèle source lors de `expand_capacity` (delta vérifié à `0.0` sur CPU).

---

## Checks demandés — synthèse chiffrée

### 1. Simulation exacte `_bw_vmf_cholesky_trsm_64_triton_kernel` (CPU PyTorch FP32)
Reproduit ligne par ligne (`tl.sum(..., axis=...)`, `l_col`, `sub_mask`, `inv_d`, TRSM `L W = I`, `tl.trans(w)`).
- `cond=1.0` : `l_err=0.000e+00`, `vs_ref=0.000e+00`, `resid=3.931e-31`
- `cond=3000.0` (seed `202601` exact de `bench_bw_vmf_prose_n2_gpu.py`) :
  - `|W_T - L^{-T}| = 1.162e-05` (seuil `< 1e-4`)
  - `|W_T W_T^T Sigma - I| = 3.821e-05` (seuil `< 3e-4`)
  - Écart simulation `CUDA SRAM` vs `Triton` = `0.0`
- `cond=50000.0` : `vs_ref=9.978e-05`, `resid=6.853e-04` (vs ref cuSOLVER `8.649e-04`)
- Matrice nulle : fini, max `1000.0` (`1/sqrt(1e-6)`)
- Règles Triton 3.x : `tl.sum(2D)` sans `axis` (`axis=None`) valide et retourne un scalaire ; broadcasts `[64,1]` / `[64]` / `[64,64]` et promotion `0.0`/`1e-6` → `float32` valides ; aucun global Python référencé dans `@triton.jit`.
- Ordre de dispatch `bw_vmf_cholesky_trsm_64` : `cuda_sram` → `triton` → `pytorch_cusolver` conforme.

### 2. Sécurité CUDAGraph (`_ChunkScanGraphRunner` + `_BWVMFChunkAutogradFn`)
- **Warmup avant capture** : oui — 3 itérations sur `stream` dédié (`:1185` `wait_stream` avant, `:1266` `current_stream.wait_stream(stream)` après) échauffent `pre_fn`, `B1`, `post_fn`, `bw_vmf_cholesky_trsm_64` (`cuda_sram` ou `triton`), `bwd_post_fn`, `B1 bwd`, `bwd_pre_fn`. `C10_CUDA_KERNEL_LAUNCH_CHECK()` (`cudaGetLastError()`) est sûr en capture. Cas limite : sans preflight préalable, `can_graph` (`:1682`) peut entrer via `TRITON_AVAILABLE=True` avant compilation de `load_inline`, déclenchant `nvcc/ninja` sur CPU depuis le contexte `with torch.cuda.stream(stream):`.
- **Entrées pendant `capture()`** : `capture()` opère exclusivement sur les tenseurs factices créés dans `__init__`. Les vraies entrées sont copiées *après* `capture()`, suivies immédiatement de `runner.fwd_graph.replay()`. Toutes les sorties de `forward()` et `backward()` sont `.clone()`ées hors des buffers statiques.
- **Remise à zéro `dtau/dbn/dbb`** : `dtau = torch.zeros_like(self.tau_bh)` (`:1326`), `dbn`, `dbb` sont exécutés **à l'intérieur** de `with torch.cuda.graph(self.bwd_graph, pool=self.pool):` (`:1321`), donc remis à zéro à chaque `bwd_graph.replay()` avant `.add_()`.
- **Autocast & `torch.compile`** : `capture()` désactive `autocast` (`enabled=False`) sur le warmup, `fwd_graph` et `bwd_graph`, ce qui correspond au `mm_dtype` résolu avant entrée et rend `replay()` indépendant de l'état autocast appelant (avec seulement le surcoût de recompilation mentionné au point `MEDIUM #3` sur les chemins hors graphe).
- **Exclusivité `_GraphLease`** : vérifiée (`weakref.ref` + repli propre si `is_leased()` + libération en `finally` à `:2070`). Tous les tenseurs de `fwd_graph` lus par `bwd_graph` sont référencés dans `self._saved` (épinglés dans `self.pool`).
- **`expand_capacity`** : testé CPU (`expand_capacity delta: 0.0`, `old graph caches empty: True`).

### 3. `tools/colab_run.py`
- Concaténation `env + SETUP_ENV_CODE` syntaxiquement valide (parsée AST), ordre correct (`PYTORCH_CUDA_ALLOC_CONF` posé avant `import torch`).
- Propagation `os.environ` vers `worker` et `argv` vérifiée dans `outputs/colab/run_hbcto_eval.py:_launch_code`.
- `shutil.which('ninja')` et `torch.utils.cpp_extension.is_ninja_available()` (sans cache) détectent `/usr/local/bin/ninja` dès la fin du `pip install -q ninja` dans le même process Python.

---

## Recommandations minimales avant lancement GPU
1. Lancer le premier run `A8` avec `--micro-batch-size 8` sur A100-40GB (ou vérifier que le runtime alloué est A100-80GB/H100 avant `mbs=16`).
2. Ajouter `check=False` → log de `shutil.which('ninja')` dans `tools/colab_run.py` (et prévoir de retirer `expandable_segments:True` en cas d'assert allocateur `CUDAGraph`).
3. Protéger `graph_cache[g_key] = runner` (`:1701`) pour n'insérer qu'après succès de `runner.capture(...)` (ou `pop` en `except`).
4. Optionnel : découpler le blocage dur du preflight Triton `B2` si `cuda_sram` est déjà chargé, et étendre `test 2b)` à `d_k_fin/d_v_fin` non nuls + BF16.

## Environnement local vérifié
- `torch 2.15.0+cpu`, pas de `triton` local (audit Triton 3.x statique + simulation PyTorch exacte + docs Triton 3.x).
- `git diff --stat` : `oracle/bench_bw_vmf_prose_n2_gpu.py` (+819/-38), `tools/colab_run.py` (+8/-1) ; `oracle/bw_vmf_chunk.py` et `oracle/bw_vmf_kernels.py` non suivis (`??`).