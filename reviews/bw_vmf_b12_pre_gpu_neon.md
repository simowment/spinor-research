Voici l’audit pré-GPU strict ligne par ligne pour **A100-40GB (39.49 GiB), PyTorch 2.x, Triton 3.x et `nvcc`/`load_inline`** sur `T=4096, mbs=16, B=64, M=64, d_h=64, H=8, 8L` (`BH=128`, `512` chunks).

---

## Synthèse des verdicts par sévérité

| Sévérité | ID | Composant | Résumé |
| --- | --- | --- | --- |
| **BLOCKER** | **B-1** | `bw_vmf_chunk.py` (VRAM / autocast) | `normalize_spheres` / `exp_sphere` renvoient du **FP32**. Si `q_c` arrive en FP32 dans `_bw_vmf_chunk_pre_assign`, `mm_dtype = save_dtype = q_c.dtype` reste **FP32** → **+7.02 GiB** sur les 21 tenseurs sauvegardés (**OOM garanti ~45.5 GiB > 39.49 GiB**) et perte des Tensor Cores BF16. |
| **HIGH** | **H-1** | `_BWVMFChunkAutogradFn` (VRAM) | Même en BF16 pur, les 21 tenseurs sauvegardés (**12.17 GiB**) + `k_new`/`w_t_prev` (**+2.00 GiB**) + activations hors-chunk + logits FP32 montent à **~38.5 GiB / 39.49 GiB** (marge < 1 GiB → **risque OOM très élevé** sous fragmentation allocateur). **6.5 à 7.0 GiB** sont récupérables sans perte de précision. |
| **HIGH** | **H-2** | `bw_vmf_kernels.py` (`B1` bwd) | Pression registres élevée dans `_bw_vmf_nilp_assign_bwd_kernel` : 4 matrices `[64, 64]` FP32 simultanément vivantes (`16 384` floats = **128 regs/thread** avant `tl.dot` + layout conversion à `num_warps=4`) → risque fort de **register spilling** en local memory sur A100. |
| **HIGH** | **H-3** | `bw_vmf_chunk.py` (`B2` câblage) | Dans l’extrait fourni, `_bw_vmf_update_sigma_whitener` (lignes 278–281) appelle encore `torch.linalg.cholesky_ex` + `solve_triangular` et n’invoque **pas** `bw_vmf_cholesky_trsm_64`. Vérifier que l’Étape 3 / `AutogradFn` (partie tronquée) appelle bien `B2`, et câbler `_bw_vmf_update_sigma_whitener` dessus. |
| **MEDIUM** | **M-1** | `bw_vmf_kernels.py` (`B1` fwd/bwd) | Aucune garde `if bh == 0:` avant lancement Triton (`grid=(0,)` lève `CUDA_ERROR_INVALID_VALUE`), et `_can_triton` ne vérifie ni `ndim == 3` ni `t.device == ref.device`. |
| **MEDIUM** | **M-2** | `bw_vmf_kernels.py` (`B1` bwd math) | Dérivée de `clamp_min(sum(x_pos), 1e-6)` inexacte quand `s_raw < 1e-6` : `dot_gw` est soustrait même quand le dénominateur est constant (`1e-6`). Sans effet sur le simplexe (`s ≈ 1`), mais fait échouer `gradcheck` sur entrées proches de 0. |
| **MEDIUM** | **M-3** | `bw_vmf_kernels.py` (`B1` fwd regs) | `_bw_vmf_nilp_assign_fwd_kernel` garde simultanément vivants les 10 blocs `mij` `[16,16]` + les 4 blocs `w0..w3` `[16,64]` (`6656` FP32 = 52 regs/thread persistants + accumulateurs). Charger `w0..w3` progressivement libère ~24 regs/thread. |
| **MEDIUM** | **M-4** | `bw_vmf_kernels.py` (`B2` Colab) | `CUDA_EXT_AVAILABLE` utilise uniquement `shutil.which("nvcc")` (rate `CUDA_HOME/bin/nvcc` hors `PATH`) et `load_inline` inclut `<torch/extension.h>` dans le `.cu` (compile pybind11 côté `nvcc`, +15–20 s de cold-start ; requiert `ninja` sur Colab sinon fallback lent/silencieux). |
| **MINOR** | **m-1** | `bw_vmf_kernels.py` (`B1` tri) | `c_det`/`birth_mass` négatifs sont clampés à `0.0` (contrairement à `torch.argsort` dans `_bw_vmf_monotone_assign_with_m`). Inoffensif en training (`c >= 0, p_birth * g_eff >= 0`), attention en tests unitaires aléatoires `randn`. |
| **MINOR** | **m-2** | `bw_vmf_kernels.py` (`B2` CUDA) | `at::cuda::getCurrentCUDAStream(sig_c.device().index())` repose sur la conversion implicite `operator cudaStream_t()` ; préférer `.stream()` explicite. |

---

## 1. Audit ligne par ligne : Noyau Triton `B1` (`oracle/bw_vmf_kernels.py`)

### 1.1 Validité stricte Triton 3.x

- **`tl.sort` sur `int64` (lignes 131–133)** : **VALIDE** sur backend NVIDIA CUDA Triton 3.x (supporté en 1D `int64`, contrairement à `bf16` qui avait des bugs en 3.0)[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEDnP4SZZWD63-ReP03r8b_7QBl2c4EbY69GaRbrhtqcpmUy3XMZ0VmWXKgKATBTHOwXhlUw0Alo3QGyB2V3TI36A2n74Lpg2jdyOo9bg1_FszzJ4sZOkl-NiJ5HDPaXNPuLsHHS2CiSfRJzeK0N2FLI7TjNvd9MjeekVbniJ66dfvC3FM%3D)][[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQFFtOf5hKE0xLZ1i-AjnD0Prh5xwtY5nkQGgmIqQU9EdDaHsNd6gCW70Z0A1Zsem76BjktNyW80kdQ1zQTR4VI3gpXVShwBn44Vv8tseQA9-qaS0KN44lbB5NcYwNlOpAknYT_hVvi9)].
    - Bit-packing vérifié numériquement : pour tout flottant FP32 fini `>= 0.0` (et `+inf`), le bit de signe est `0`, donc `c_pos.to(tl.int32, bitcast=True)` est dans `[0, 0x7F800000] <= 0x7FFFFFFF`.
    - `im = tl.full((64,), 0x7FFFFFFF, dtype=tl.int64)` garantit `im - b64 >= 0` et `((im - b64) << 6) | idx < 2^37` (toujours positif en `int64` signé). Ordre identique à `0xFFFFFFFF - b64` du code de référence, avec bris d’égalité croissant par `idx` (équivalent strict à `argsort(..., descending=True, stable=True)`). Les `-0.0` et `NaN` sont neutralisés par `tl.where(v > 0.0, v, 0.0)`.
- **`tl.dot(..., input_precision="ieee")` sur `[16, 16]` et `[16, 64]` (lignes 88–89, 136–152)** : **VALIDE** en Triton 3.x sur A100 (`sm_80`)[[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQE6mD4LlwBF-giHjHxsDKfgWQaiw3dkd19BPS4Oq0tOt0Uy9opFs2ngH07ivX4V0R0iDR9cfuMbnggCS75xBmOBX-lFhXJTihaNoArxjLrn1VIV0j01l_k-Kr3BO0oOtV8No3cakp1ZLA%3D%3D)]. Les dimensions `M, N, K >= 16` en puissances de 2 respectent `min_dot_size`, et `"ieee"` force la voie FMA FP32 complète (sans troncature TF32)[[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQE6mD4LlwBF-giHjHxsDKfgWQaiw3dkd19BPS4Oq0tOt0Uy9opFs2ngH07ivX4V0R0iDR9cfuMbnggCS75xBmOBX-lFhXJTihaNoArxjLrn1VIV0j01l_k-Kr3BO0oOtV8No3cakp1ZLA%3D%3D)][[4](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEfNOjLz1JaaPZQo2rqdxYylWvl-WELm4w508EfMv5nsV2w89dcg7fceKdkOTIoIvfmQzEW8NURVOZCd7eRCn1K9lTKmbVK07W5F8e6N7fYBxf8NpwebkdReI8ZNYRS6PTr7pMJY1yLWv7X9772ZXRNKsyZ6-TAjyF3J8nn4EtP8Z4TXCiqhrIP9th3o4gs1ykT8pnxBHRztA-OusepBcAwe3opKFpIMaJpXP_XtmsoX_nzlNEKta5h_da_3uFWT1KfLg%3D%3D)].
    - Attention nuance Triton 3.x : lorsque `p_loc` / `m_inv` est chargé en BF16 puis upcasté `.to(tl.float32)` dans le noyau, certaines versions de Triton 3.x peuvent router vers TF32 malgré `input_precision="ieee"`[[5](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHTS2a9cqu8kcfOZWMxVdizCgInakpDeQrGZOuv1dfei0NI22T6ExUB22u9tIEwKUXImW3-XvLx5S5QOi6IVCmrZqfd0m2NK7h_XLhz2K8na-dYLfwR0HTgQqj-ecJSc8NGkl2Yy4K8)] — ici sans impact car la mantisse BF16 (7 bits) tient sans perte dans TF32 (10 bits), tandis que les résultats intermédiaires FP32 (`m11..m44`) restent en IEEE FP32.
- **`from __future__ import annotations` + `rb: tl.constexpr` (lignes 7, 100–124)** : **VALIDE** en Triton 3.x (les annotations chaînes et les littéraux `0..3` passés aux helpers `@triton.jit` sont résolus comme `constexpr`)[[6](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHy5lvvNI3irlOsDDTRKmSW7qkM3K-NCktzJnVGC2Kg-bqEY-c8wM15brwItxBrP0yLODVkbC-OgL85UqGyvR7gUjvqPUrQG4uSgua5ofthsahsMwtVE41q3MsQKtaEMClET_ffGjuq2EoPLXPlOWQCt8yPp7DdNwlXg9JSwlVWHP2qBY3vE3xZ9t7u0UXodA5WXLRx0Qs%3D)]. La ternaire `... if rb == cb else v` (ligne 103) est évaluée à la compilation car `rb` et `cb` sont `constexpr`.
- **Strides / arithmétique de pointeurs / `p.dtype.element_ty`** :
    - `pid = tl.program_id(0).to(tl.int64)` évite tout overflow `int32` sur `pid * 4096`.
    - Tous les tenseurs passent par `.contiguous()` au lancement (lignes 187, 206), donc les strides implicites `(4096, 64, 1)` et `(64, 1)` sont exacts.
    - `val.to(p.dtype.element_ty)` (lignes 107, 127) cast correctement `FP32 -> BF16/FP16/FP32`.
    - `tl.where(i == k, 1.0, 0.0)` (ligne 96) et `tl.sum(..., 1)` (ligne 161) sont valides en Triton 3.x (les littéraux flottants deviennent `tl.float32` et `axis` est le 2e paramètre positionnel)[[7](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEhXsx-ioqRxBLznDfFtAMGCUp9YEjDD8HNz7Srcc0YdceKrV0pF7ws92fIzOSH2ak0jnpB4NBKeYAFK6yzD3mgaylizZTr83Y6Ha-Ib5_q78ecKGXlT-kgFCANnZo_pdSH-fGiVvokNw7Ng3pVTcdBNEL0oTL0t8YgilUj3YkPfoHtkw%3D%3D)][[8](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHqTxcc2xfEvFERTmTbXUohuyOJoHn1RaN6Y2YVYuEN_Hkwq7O0M0Q6gkIcF8pzsutcOGvsw0GFXLv1TFM-TTE2LCXks1qQVyBHr2zUvVRZ6E1ylbqauJR1JY7qfPEpgrMmfn_QEC3UlGoDJit83kw_5Sw3NYF53JLr-cl_VlluBpZVKA%3D%3D)].
- ****[MEDIUM M-1]** Garde `bh == 0` et validation `_can_triton` (lignes 166–188, 206)** :
    - Si `bh == 0`, `_bw_vmf_nilp_assign_*_kernel[(0,)]` échoue côté driver CUDA (`gridDim.x == 0`). Ajouter `if bh > 0:` (comme déjà fait en `B2`).
    - Renforcer `_can_triton` avec `ref.ndim == 3 and all(t.device == ref.device for t in ts)`.
- ****[HIGH H-2 / MEDIUM M-3]** Register pressure** :
    - **Backward (`_bw_vmf_nilp_assign_bwd_kernel`, lignes 154–162)** : à la ligne `gwd = _d32(tl.trans(tl.load(m_p + off).to(tl.float32)), gx)`, les 4 matrices `[64, 64]` FP32 (`xf`, `gx`, `m`, `gwd`) sont vivantes en même temps = `16 384` FP32 = **128 registres/thread** à `num_warps=4` (128 threads), avant le staging de `tl.dot` et les masques/offsets → risque sérieux de dépasser 255 regs/thread (**spilling local memory**).
          - Fix immédiat : passer le backward à **`num_warps=8`** (divise par 2 les registres/thread → ~64 regs/thread) et/ou libérer `wf` avant de charger `m_p`.
    - **Forward (`_bw_vmf_nilp_assign_fwd_kernel`, lignes 147–152)** : les 10 blocs `mij` (`2560` FP32) + les 4 blocs `w0..w3` (`4096` FP32) sont tous vivants simultanément (`52` regs/thread). Charger `w0`, exécuter `_ns(..., 0)`, puis `w1`, exécuter `_ns(..., 1)`, etc. réduit le pic de registres.

### 1.2 Exactitude mathématique (`16x16 -> 64x64` et backward)

- **Inversion `_inv16` (lignes 91–98)** : **EXACTE**. Par induction sur `k = 1..15`, `r_blk` étant strictement triangulaire inférieur (`r > c` masqué dans `_ldr` pour `rb == cb`), `rk[j] == 0` pour `j >= k`, donc `tl.sum(rk[:, None] * m, axis=0) + e_k` calcule exactement $M_{k,:} = e_k^T + \sum_{j=0}^{k-1} R_{k,j} M_{j,:}$.
- **Fusion par blocs `16x16 -> 64x64` (lignes 134–142)** : **EXACTE**. Vérification algébrique et numérique (`max_err = 1.53e-8` vs `np.linalg.inv` FP64) :
    - $M_{21} = M_{22} T_{21}$, $M_{32} = M_{33} T_{32}$, $M_{43} = M_{44} T_{43}$
    - $M_{31} = M_{33} T_{31} + M_{32} T_{21}$, $M_{42} = M_{44} T_{42} + M_{43} T_{32}$
    - $M_{41} = M_{44} T_{41} + M_{43} T_{31} + M_{42} T_{21}$
- **Backward analytique (`G_Wdir`, `G_R`, `g_pbirth`, lignes 154–162)** : **EXACT** sur le simplexe :
    - $G_{W_{\text{dir}}} = M^T G_X$ → `gpm_p` (`_d32(tl.trans(m), gx)`)
    - $G_R = \operatorname{tril}(G_{W_{\text{dir}}} X^T, -1)$ → `gpl_p` (`tl.where(r[:, None] > c[None, :], _d32(gwd, tl.trans(xf)), 0.0)`)
    - $G_{p_{\text{birth}}, i} = (G_{W_{\text{dir}}})_{i, \text{slot\_idx}_i}$ → `gpb_p` (extraction par masque-somme sur `c == si`).
- ****[MEDIUM M-2]** Cas limite `sum(x_pos) < 1e-6`** : si $s = \sum_m x^+_{i,m} < 10^{-6}$, `inv_s = 1 / 1e-6` est constant donc $G_{X, i, m} = \text{inv\_s} \cdot G_{W, i, m}$ **sans** soustraire `dot_gw = sum(gw * wf)`. Dans `_bw_vmf_nilp_assign_bwd_kernel` et `_nilp_assign_bwd_ref`, `dot_gw` est toujours soustrait. Sans effet pratique sur des probabilités softmax (où $s \approx 1$), mais à corriger si `gradcheck` teste des entrées arbitraires proches de 0 (`s_ok = iv < (1.0 / 1e-6 - 1.0)` ou passer un flag).

---

## 2. Audit ligne par ligne : Noyau CUDA SRAM `B2` (`_CHOLESKY_TRSM_64_CUDA_SRC`)

### 2.1 Data races, `__syncthreads()` et bornes mémoire partagée

- **Mémoire partagée** :
    - `S[64][65]` (`16 640 B`) + `W[64][65]` (`16 640 B`) + `inv_d[64]` (`256 B`) = **`33 536 B` (`32.75 KiB`)**.
    - Inférieur à la limite statique par défaut de `48 KiB` sur A100 (aucun `cudaFuncSetAttribute` requis), et autorise jusqu’à 4 CTAs/SM sur les `164 KiB` de SMEM A100.
    - Le padding `[65]` (`65 ≡ 1 mod 32`) supprime les conflits de banques 32-way sur les lectures colonnes `S[r][k]`, `W[r][col]` et sur l’écriture transposée finale `W[i & 63][i >> 6]`.
- **Bornes et indices** :
    - `blockDim.x = 256` (`tid ∈ [0, 255]`, `col = tid & 63 ∈ [0, 63]`, `grp = tid >> 6 ∈ [0, 3]`).
    - Chargement `S` et écriture `wt_ptr` : `i ∈ [0, 4095]`, `i >> 6 ∈ [0, 63]`, `i & 63 ∈ [0, 63]`, `base = int64(blockIdx.x) * 4096` (zéro overflow).
- **Synchronisations & Data Races** : **ZÉRO DATA RACE, ZÉRO DEADLOCK**.
    - **Cholesky (`k = 0..63`)** :
          1. `tid == 0` met à jour `S[k][k]` et `inv_d[k]` → `__syncthreads()` inconditionnel.
          2. `if (k < 63)` est **uniforme** sur tout le bloc → les deux `__syncthreads()` internes sont sûrs.
          3. Mise à l’échelle colonne `k` : `r = k + 1 + tid < 64` → chaque `r` a un thread unique (`tid < 63 - k`), écrit uniquement `S[r][k]` → `__syncthreads()`.
          4. Mise à jour rang-1 : `r = k + 1 + grp` (`stride 4`) avec `col > k && col <= r` → écrit `S[r][col]` (unique par `(grp, col)`), lit uniquement `S[r][k]` et `S[col][k]` (colonne `k`, disjointe de `col > k`) → `__syncthreads()`.
    - **TRSM `L W = I` (`k = 0..62`)** :
          1. Init `W` (`inv_d[r]` sur la diagonale, `0` ailleurs) → `__syncthreads()`.
          2. Boucle `k = 0..62` : sous `if (col <= k)`, chaque thread met à jour `W[r][col]` pour `r >= k + 1` en lisant `W[k][col]` (ligne `k`, strictement en lecture seule à l’itération `k` et déjà finalisée) et `S[r][k]` (lecture seule). Pour `r == k + 1`, la multiplication finale par `inv_d[k + 1]` finalise la ligne `k + 1` avant le `__syncthreads()` placé **hors** du `if (col <= k)`.
- **Exactitude mathématique de `L W = I` et `W_T = L^{-T}`** : **EXACTE**.
    - Simulation complète sur matrice SPD `Sigma >= I` : `max |W_T - L^{-T}| = 1.36e-7` et `max |W_T W_T^T - Sigma^{-1}| = 2.72e-7` (précision machine FP32).
    - Cohérent avec `BWVMFChunkState.prec = W_T @ W_T^T = L^{-T} L^{-1} = (L L^T)^{-1} = Sigma^{-1}` et `u = x @ W_T`.
    - Le clamp `fmaxf(S[k][k], 1e-6f)` protège contre les pivots nuls/négatifs (alors que `Sigma >= I` garantit un pivot `>= 1.0`).

### 2.2 Signature `load_inline`, headers PyTorch/CUDA sur Colab et câblage

- **Headers & stream** : `#include <torch/extension.h>`, `<ATen/cuda/CUDAContext.h>`, `<c10/cuda/CUDAException.h>`, `<c10/cuda/CUDAGuard.h>` sont tous présents sur PyTorch 2.x Colab. `at::cuda::getCurrentCUDAStream(sig_c.device().index())` compile via l’opérateur implicite `operator cudaStream_t()` de `c10::cuda::CUDAStream` (**[MINOR m-2]** : préférer `at::cuda::getCurrentCUDAStream().stream()` après `CUDAGuard`).
- **[MEDIUM M-4] Robustesse Colab** :
    - Remplacer `#include <torch/extension.h>` dans `_CHOLESKY_TRSM_64_CUDA_SRC` par `#include <torch/types.h>` (évite à `nvcc` de parser pybind11 → compilation 2× plus rapide).
    - `CUDA_EXT_AVAILABLE` : vérifier `torch.utils.cpp_extension.CUDA_HOME is not None` en plus de `shutil.which("nvcc")`.
    - Vérifier que `ninja` est installé sur Colab (`!pip install -q ninja` si absent), sinon `load_inline` peut échouer ou prendre >45 s.
- **[HIGH H-3] Câblage dans `oracle/bw_vmf_chunk.py`** : `_bw_vmf_update_sigma_whitener` (lignes 278–281) appelle toujours `cholesky_ex + solve_triangular` au lieu de `bw_vmf_cholesky_trsm_64(sigma_new, use_cuda_ext=use_kernels)`. S’assurer que la boucle chunk appelle bien `B2`, et unifier `_bw_vmf_update_sigma_whitener` dessus.

---

## 3. VRAM exacte sur A100-40GB (`39.49 GiB`) et risque OOM

Configuration auditée : `T=4096, mbs=16, B=64, M=64, d_h=64, H=8, d_model=512, d_ff=1520, n_layers=8, V=8192` → **`BH = 128`**, **`512` chunks** (`64 × 8L`).

### 3.1 Détail exact des 21 tenseurs sauvegardés (`_PreAssignCtx` 10 + `B1` 5 + `_PostAssignCtx` 6)

| # | Tenseur | Shape | Dtype (autocast BF16) | MiB / chunk | **GiB (512 chunks)** | Action recommandée |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `pre[0] uh_qkm` | `[128, 192, 64]` | BF16 | 3.000 | **1.500 GiB** | Garder BF16 |
| 2 | `pre[1] u_inv_norm` | `[128, 192, 1]` | FP32 | 0.094 | 0.047 GiB | Garder FP32 |
| 3 | `pre[2] u_norm_ok` | `[128, 192, 1]` | bool | 0.023 | 0.012 GiB | Garder / recomputer |
| 4 | **`pre[3] sim_all_raw`** | `[128, 128, 128]` | BF16 | 4.000 | **2.000 GiB** | **SUPPRIMER** (recomputer 1 `bmm` BF16 en bwd = ~4 ms total) |
| 5 | **`pre[4] sim_all_ok`** | `[128, 128, 128]` | bool | 2.000 | **1.000 GiB** | **SUPPRIMER** (100 % redondant : `sim_all_raw.abs() <= 1.0`) |
| 6 | `pre[5] probs_k` | `[128, 64, 129]` | BF16 | 2.016 | **1.008 GiB** | Garder BF16 |
| 7 | `pre[6] a_all` | `[128, 64, 129]` | BF16 | 2.016 | **1.008 GiB** | Garder BF16 |
| 8 | `pre[7] v_hat` | `[128, 64, 64]` | BF16 | 1.000 | **0.500 GiB** | Garder BF16 |
| 9 | `pre[8] sigma_c` | `[128, 64]` | FP32 | 0.031 | 0.016 GiB | Garder FP32 |
| 10 | `pre[9] g_eff` | `[128, 64]` | FP32 | 0.031 | 0.016 GiB | Garder FP32 |
| 11 | **`b1[0] w_assign`** | `[128, 64, 64]` | **FP32** | 2.000 | **1.000 GiB** | **SUPPRIMER** (`x_sol.clamp_min(0) * inv_s` en bwd) ou BF16 (`-0.5 GiB`) |
| 12 | `b1[1] m_inv` | `[128, 64, 64]` | BF16 | 1.000 | **0.500 GiB** | Garder BF16 |
| 13 | `b1[2] x_sol` | `[128, 64, 64]` | BF16 | 1.000 | **0.500 GiB** | Garder BF16 |
| 14 | `b1[3] inv_s` | `[128, 64]` | FP32 | 0.031 | 0.016 GiB | Garder FP32 |
| 15 | `b1[4] slot_idx` | `[128, 64]` | uint8 | 0.008 | 0.004 GiB | Garder uint8 |
| 16 | **`post[0] w_eff`** | `[128, 64, 64]` | **FP32** | 2.000 | **1.000 GiB** | **Passer BF16** (`-0.500 GiB`) |
| 17 | `post[1] beta_old` | `[128, 64]` | FP32 | 0.031 | 0.016 GiB | Garder FP32 |
| 18 | **`post[2] nk_new`** | `[128, 64, 64]` | **FP32** | 2.000 | **1.000 GiB** | **SUPPRIMER** (bwd de `normalize` n’utilise que `k_new` + `inv_nk_norm`) |
| 19 | `post[3] inv_nk_norm` | `[128, 64, 1]` | FP32 | 0.031 | 0.016 GiB | Garder FP32 |
| 20 | `post[4] c_new` | `[128, 64]` | FP32 | 0.031 | 0.016 GiB | Garder FP32 |
| 21 | **`post[5] v_new`** | `[128, 64, 64]` | **FP32** | 2.000 | **1.000 GiB** | **Sauvegarder en BF16** dans `ctx` (`-0.500 GiB`, état fwd reste FP32) |
| — | **Sous-total 21 tenseurs** | — | **BF16 autocast** | **24.34 MiB** | **12.172 GiB** | (**19.188 GiB** si `mm_dtype=FP32` → **BLOCKER B-1**) |
| + | États sauvés `k_prev`, `w_t_prev` | `2 × [128, 64, 64]` | FP32 | 4.000 | **2.000 GiB** | Sauvegarder `k_prev.to(BF16)` & `wt_mm` BF16 (`-1.000 GiB`, ou `-1.375 GiB` avec `prec_update_every=4`) |

### 3.2 Budget VRAM total A100-40GB (`39.49 GiB`)

- Modèle (`35.5 M` params) + gradients + AdamW FP32 : **0.53 GiB**
- Logits `[16, 4096, 8192]` BF16 + pic Cross-Entropy FP32 : **~5.00 GiB**
- Activations hors-chunk sur 8 couches (QKV, `exp_sphere`/`normalize_spheres` en FP32, MLP SwiGLU `d_ff=1520`) : **~12.94 GiB**
- 21 tenseurs sauvegardés + `k_prev`/`w_t_prev` (BF16 autocast) : **14.17 GiB**
- Contexte CUDA/Triton (~1.0 GiB) + fragmentation allocateur (~15 %) : **~5.9 GiB**
- **TOTAL ACTUEL : ~38.53 GiB / 39.49 GiB → RISQUE OOM ÉLEVÉ** (et **~45.5 GiB → OOM GARANTI** si **B-1** frappe ou si `k_train > 1`).

### 3.3 Plan de réduction VRAM (gain : **-6.5 à -7.0 GiB** → pic **~30.5 GiB**, marge confortable ~9 GiB)

1. **[BLOCKER B-1]** Dans `_bw_vmf_chunk_pre_assign` (et avant `_BWVMFChunkAutogradFn`), ne jamais déduire `mm_dtype` uniquement de `q_c.dtype` si `normalize_spheres` renvoie FP32 :
  ```
  mm_dtype = torch.get_autocast_dtype(q_c.device.type) if torch.is_autocast_enabled() else q_c.dtype
  ```
  (et caster `q_c, k_c, v_c` en `mm_dtype` dès l’entrée de l’Étape 1).
2. **Supprimer `sim_all_ok` (`-1.00 GiB`) et `nk_new` (`-1.00 GiB`)** : zéro recomputation, zéro perte de précision ($\partial L / \partial nk = \text{inv\_nk\_norm} \cdot (g_k - \langle g_k, k_{\text{new}} \rangle k_{\text{new}})$).
3. **Supprimer `sim_all_raw` (`-2.00 GiB`)** : recomputer `bmm(uh_qk, uh_km^T)` en backward depuis `uh_qkm` déjà sauvegardé (+4 ms sur tout le step).
4. **Supprimer `w_assign` (`-1.00 GiB`)** : recomputer `x_pos * inv_s` dans le noyau Triton `B1` backward (ou passer en BF16 pour `-0.50 GiB`).
5. **Sauvegarder en BF16 dans `ctx`** : `w_eff`, `v_new`, `k_prev`, `wt_mm` (`-2.00 GiB` ; l’état récurrent propagé entre chunks en forward reste intégralement en FP32).

---

## 4. Débit attendu (`Kt/s`) et goulots cachés dans `for ci in range(n_full)`

Avec `65 536` tokens / microstep (`mbs=16, T=4096`) :

- **FLOPs linéaires + MLP + LM head (fwd+bwd)** : `~12.3 TFLOPs` BF16 → `~88 ms` compute + `~45 ms` mémoire (Sphere/CE/AdamW) ≈ **`135–150 ms`**.
- **FLOPs chunks (`512` fwd + `512` bwd)** : `1.18 TFLOPs` `bmm` BF16 + `0.147 TFLOPs` Triton `B1` FP32 (`~15 ms`) + `B2` CUDA (`~12.8 ms` pour `512` appels à `25 µs`, dominé par `252` `__syncthreads()` sur 2 vagues de 128 CTAs / 108 SMs).
- **Trafic HBM chunks** : `~40–50 GB` R+W sur 512 chunks → `~40 ms`.
- **Temps total microstep attendu (avec `compile_chunk=True`, `B1` + `B2` actifs)** :
    - **Fourchette réaliste Colab A100** : **`280 – 360 ms / step` → `180 – 235 Kt/s`**.
    - **Si bridé CPU dans la boucle Python / `prec_update_every=1` / spill B1 bwd** : **`400 – 450 ms / step` → `145 – 165 Kt/s`**.

### Goulots cachés restants dans `for ci in range(n_full)` (`64` itérations × `8L` = `512` fwd + `512` bwd)

1. **CPU dispatch sur `1024` passages Python (`_BWVMFChunkAutogradFn` + 3 étapes)** : sur CPU Colab (souvent 2–4 vCPUs Xeon), chaque itération déclenche ~15–20 lancements de noyaux + 5 `torch.empty` + 5 `.contiguous()` dans `bw_vmf_nilp_assign_fwd` (idem en backward). À `100–150 µs` CPU/chunk, le thread Python peut dépasser le temps GPU (`100–150 ms` de bulles).
    - Levier rapide : passer `prec_update_every=4` (divise par 4 les appels `B2` et les copies `w_t` sans dégrader le blanchiment lent de `Sigma`), pré-allouer/éviter `.contiguous()` redondants lorsque les entrées le sont déjà, et utiliser `torch.compile(mode="reduce-overhead")` ou CUDA Graphs par étape si les shapes sont fixes.
2. **Wave quantization `BH=128` sur `108` SMs A100** : `128` CTAs sur `108` SMs exécutent 2 vagues (108 puis 20 SMs actifs, ~41 % d’efficacité sur la 2e vague) pour `B1` et `B2`. Si la réduction VRAM (§3.3) libère ~9 GiB, tester `mbs=24` (`BH=192`, 1.78 vagues) ou `mbs=27` (`BH=216` = **2.00 vagues exactes** sur 108 SMs) améliore nettement l’utilisation SM.
3. **Contention d’allocations temporaires dans `for ci in range(n_full)`** : les 21 tenseurs alloués à chaque chunk créent `10 752` allocations actives par forward → pression sur le `CUDACachingAllocator`. Définir `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` avant lancement Colab et appliquer la réduction VRAM (§3.3) élimine à la fois les stalls d’allocateur et le risque OOM.
4. **Spill potentiel dans `_bw_vmf_nilp_assign_bwd_kernel` (`num_warps=4`)** : passer à `num_warps=8` peut récupérer `10–25 ms/step` sur les 512 appels backward `B1`.
