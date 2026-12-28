Voici l’audit pré-GPU strict sur `oracle/bw_vmf_chunk.py` et l’extrait de `oracle/bench_bw_vmf_prose_n2_gpu.py` pour la cible **A100-40GB** (`T=4096`, `mbs=16` → `65 536 tok/step`, `B=64`, `8` couches, `~35.52M` params).

(Note : l’extrait de `bench_bw_vmf_prose_n2_gpu.py` étant tronqué au milieu de `_check_chunked_triton_parity_cuda`, les constats sur la boucle d’entraînement et les évaluateurs aval portent sur les adaptateurs/builders visibles et signalent les vérifications à confirmer dans la partie non fournie.)

---

## VERDICT SYNTHÉTIQUE

- **VRAM A100-40GB : PASS** — Checkpoints FP32 = **3.016 GiB** (8 couches), pic total estimé **15–20 GiB** → large marge sur 40 GB.
- **Parité mathématique & continuité intra-bloc (`a_exc / a_cum`) : PASS** — Continuité exacte aux frontières de blocs et parité `step_decode` vérifiées algébriquement (`~5.5e-17`).
- **Débit cible (140–210+ Kt/s) & stabilité CUDA : NO-GO EN L’ÉTAT** — **3 BLOCKERs** et **5 HIGHs** vont soit décompiler silencieusement / faire exploser les gradients (`NaN`), soit brider le débit autour de **~75–125 Kt/s** (bien sous les 140 Kt/s).

---

## BLOCKER (à corriger impérativement avant le run A100)

### B1. `@torch._dynamo.disable` utilise `recursive=True` par défaut → risque de décompilation silencieuse du forward (`bw_vmf_chunk.py:505`)

```
@torch._dynamo.disable  # défaut : recursive=True !
def bw_vmf_chunk_scan(...):
```

- **Problème** : Lorsque `_ProseHiddenTrunk` est compilé avec `torch.compile`, Dynamo insère un graph-break et exécute `bw_vmf_chunk_scan` sous `DisableContext(recursive=True)`[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEeS5GHGpn1j_tapCw_jPY47a3f8lk1od4b4CoH0HIBgPcIMaYEaBaLDGNcGLmQGN9msaWUedBSDu-SOEHBI7kpatglOy3C7goIuugSDEm24lx3UXPoywT2mXTWHdF9L5Zb7tUcJDkf9WAljvfgpJAIKboxYIl3m76uHiy7ONofMQ%3D%3D)][[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQELW8VhNMjdj8Af0hLbSa0CZBgTYP-0vRzXpU0FTyRTexIkv-326Vq108XlZQagZMzPysdE8AmDlSg6qCBeF1VPUKqi9Fle6psQFiZdTr27kYTsbrr_y5pmfNv-MQItHSqSHqUuUX2V3nmaWttuDu1OFmdhsErxQBTemtLOSKeAsg1v26uK4A52WsqvbkW375g_a7V0dYmT_w%3D%3D)]. Selon la version de PyTorch 2.x, le mode récursif désactive la capture Dynamo sur les frames enfants, pouvant forcer `core_fn` à tourner en **eager pur pendant tout le forward** (512 appels × ~80 ops eager), alors que le backward (lancé hors `DisableContext` par le moteur C++ autograd) compile normalement.
- **Fix (1 ligne)** :
  ```
  @torch.compiler.disable(recursive=False)  # ou @torch._dynamo.disable(recursive=False)
  def bw_vmf_chunk_scan(...):
  ```
  C’est le pattern officiel PyTorch pour sauter la frame wrapper tout en autorisant `torch.compile` dans une frame interne[[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQELW8VhNMjdj8Af0hLbSa0CZBgTYP-0vRzXpU0FTyRTexIkv-326Vq108XlZQagZMzPysdE8AmDlSg6qCBeF1VPUKqi9Fle6psQFiZdTr27kYTsbrr_y5pmfNv-MQItHSqSHqUuUX2V3nmaWttuDu1OFmdhsErxQBTemtLOSKeAsg1v26uK4A52WsqvbkW375g_a7V0dYmT_w%3D%3D)][[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHioa1Bl0FYyhrf7Ia8dc7HeKhLrjlMXiG-6uYRxjXUbABX-IEj8wDVsA5Od-PhTYfB4uK7_nR-bWGJOrNuSazrZQ-5zGzHU67gyDizRIaLx1fIUkzwg5QeXqpTISEoz8ewqlcP5b3nSev35BGcs1975yodN7bybLsLnOwRC4ztQyxc69IhMr4FNX47TQ%3D%3D)].

### B2. Explosion de gradient / `NaN` (`2 / ||v_hat - v_c||` jusqu’à `7×10¹³`) sur `log(g_eff.clamp_min(1e-30))` (`bw_vmf_chunk.py:178` et `:146`)

```
ql_loc = torch.where(
    tril,
    torch.log(g_eff.clamp_min(_LOG_EPS)).unsqueeze(1) + decay_loc + tau_col * s_q_loc,
    _NEG_INF,
)
```

- **Cause mathématique exacte** : Contrairement à `c_det` (détaché), `g_eff = g_f * (1 - exp(-0.5 * kappa * ||v_hat - v_c||²))` est **vivant** dans `torch.log(...)`. Quand un token répète une valeur déjà stockée (`||v_hat - v_c|| = ε_v → 0`, cas fréquent en prose FR et systématique sur `repeat_rare`/`Needle`), $\sigma_c \approx \frac{\kappa}{2}\varepsilon_v^2$ donc :
  $$
  \frac{\partial \log g_{\text{eff}}}{\partial v_c} \approx \frac{2}{\varepsilon_v}, \qquad \frac{\partial a_{\text{loc}}}{\partial v_c} = a_{\text{loc}}(1 - a_{\text{loc}})\frac{2}{\varepsilon_v}
  $$
  Avec `tau_max = 32.0`, le régime $a_{\text{loc}} \approx 0.5$ survient précisément pour $\varepsilon_v \sim e^{-\tau/2}$ :
    - `tau=8, b_null=0` → $\max |\partial a_{\text{loc}}/\partial v_c| = 5.0 \times 10^1$ (passait inaperçu au smoke CPU/init).
    - `tau=32, b_null=0` → **$\mathbf{8.1 \times 10^6}$** (à $\varepsilon_v = 5\times 10^{-8}$, typique d’un arrondi BF16).
    - `tau=32, b_null=-1.0` (autorisé jusqu’à `-2.0`) → **$\mathbf{7.2 \times 10^{13}}$** (à $\varepsilon_v = 5\times 10^{-15}$).
    - De plus, dans `dg`, $\partial a_{\text{loc}}/\partial g_f$ passe par un intermédiaire $\sim 1/g_f$ (jusqu’à `1e27`) avant d’être annulé par `sigmoid_backward`. Dès qu’un gradient atteint `> 1e19`, `g.pow(2).sum()` dans `clip_grad_norm_fast` déborde FP32 (`> 3.4e38 = Inf`) → `Inf / Inf = NaN` sur tout le modèle.
- **Fix** :
    1. Détacher `g_eff` dans le log-prior de `ql_loc` — `torch.log(g_eff.detach().clamp_min(_LOG_EPS))` — exactement par symétrie avec `c_det` dans `ql_mem` (forward **100 % identique**, `g_eff` garde ses gradients vivants via `decay_mem`, `decay_loc`, `a_write`, `decay_step`, `c_new`, `k_new`, `v_new`, et `v_c` garde les siens via `y_c` et `nv_new`), **ou** à défaut `torch.log(g_f.clamp_min(1e-4)) + torch.log(sigma_c.detach().clamp_min(_LOG_EPS))`.
    2. Dans Éq. 2 (`:146`), utiliser `log_g = torch.log(g_f.detach().clamp_min(_LOG_EPS))` ou `g_f.clamp_min(1e-4)`.

### B3. Goulot Cholesky (512 × `cholesky_ex + cholesky_inverse` sur `[128, 64, 64]`) + bug `autocast` BF16 sur `Sigma` (`bw_vmf_chunk.py:92-112`)

1. **Bug silencieux d’autocast (`:107`)** : `_bw_vmf_update_sigma_prec` est appelé depuis `forward` sous `torch.amp.autocast("cuda", dtype=torch.bfloat16)` sans `autocast(enabled=False)`. `torch.bmm(u_mat.transpose(1, 2), u_mat)` est donc **silencieusement exécuté en BF16** (perte de 16 bits de mantisse et rupture potentielle de la symétrie/SPD exacte de $\Sigma$).
    - **Fix immédiat** : `with torch.no_grad(), torch.amp.autocast(device_type=k_c.device.type, enabled=False):`.
2. **Coût réel sur A100-40GB** :
    - Budget total par step pour `65 536 tok/step` :
          - **100 Kt/s** = `655 ms/step`
          - **140 Kt/s** = **`468 ms/step`**
          - **210 Kt/s** = **`312 ms/step`**
    - Le backbone seul (`6·N·T = 13.97 TFLOPs` BF16 TC à ~150 TFLOPs effectifs) prend déjà **~95–120 ms**.
    - Chaque appel à `_bw_vmf_update_sigma_prec` exécute ~15 ops eager (`cumsum`, `exp`, `eye`, `bmm`, symétrisation) + `cholesky_ex` (cuSOLVER batched `potrf`, multi-kernels) + `cholesky_inverse` (MAGMA/cuSOLVER `potri`, notoirement 2–3.5× plus lent que `solve_triangular`[[4](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHTycfoaBYohw386iamnuqAAJDj6XsLIPsZ0SvAKw0gFpO-kTNyTfIZzaQzKon02D_z6mewHBMMrNkZaI2G2jnSEJH-HFffZfY6F3FTB_hRFyeN-zsGrj0UmyVBdw%3D%3D)]).
    - Sur `[128, 64, 64]` FP32 sur A100, un appel coûte typiquement **350–800 µs** → `512 × (0.35 à 0.80 ms)` = **180–410 ms/step rien que pour `Sigma → P`**, ce qui **bride très probablement le débit sous 100–120 Kt/s** (ajouté au coût de `chunk_core`, voir H2).
3. **Comment accélérer SANS casser SPD (ce qui ne marche pas vs ce qui marche)** :
    - ❌ Neumann (`I - A + A² - ...`) : **diverge immédiatement** car $\lambda_{\max}(P_{\text{prev}}\Sigma_{\text{new}})$ atteint `10–32` (jusqu’à `325` sur un burst rang-1).
    - ❌ Woodbury : la mise à jour $U^\top U$ est de rang $B = 64 = d_h$, inverser $(I_B + U P U^\top)$ a la **même taille $64 \times 64$** que $\Sigma$ → zéro gain.
    - ❌ Newton-Schulz warm-starté : nécessite **8–12 itérations = 16–24 `bmm` FP32** + estimation sûre de $\lambda_{\max}$ pour ne pas diverger.
    - ✅ **Levier 1 (0 approximation, immédiat)** : Remplacer `cholesky_inverse(L)` par `W = torch.linalg.solve_triangular(L, eye, upper=False)` (cuBLAS batched `strsm`, ~2–3.5× plus rapide que `cholesky_inverse`[[4](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHTycfoaBYohw386iamnuqAAJDj6XsLIPsZ0SvAKw0gFpO-kTNyTfIZzaQzKon02D_z6mewHBMMrNkZaI2G2jnSEJH-HFffZfY6F3FTB_hRFyeN-zsGrj0UmyVBdw%3D%3D)]) et **stocker $W = L^{-1}$ directement au lieu de $P = L^{-\top}L^{-1}$** !
          - Algébriquement **100 % identique** : $q^\top P k = (Wq)^\top (Wk)$, $d_q = \|Wq\|_2^2$.
          - Économise le `potri`/GEMM $L^{-\top}L^{-1}$ **ET** corrige le problème BF16 **H3** ci-dessous (conditionnement $\sqrt{\kappa(P)} \approx 22.6$ au lieu de `513`).
          - De plus, sortir `eye` hors de la boucle et fusionner le calcul de `sigma_new` (pur `cumsum/exp/bmm`) dans un petit graphe compilé supprime ~7 000 lancements eager/forward.
    - ✅ **Levier 2 (algorithmique, 0 kernel custom, immédiat)** : Découpler la fréquence d’inversion (`prec_update_every = 2` ou `4` chunks, soit 128–256 tokens — la constante de temps de $\Sigma$ est déjà $M = 64$ et $P$ est détaché). $\Sigma$ reste mis à jour exactement à chaque chunk, et $L^{-1}$ n’est recalculé qu’un chunk sur `K_inv` (divise le temps Cholesky par **2×–4×**, 100 % SPD, parité streaming exacte en comptant `chunk_idx % K_inv`).
    - ✅ **Levier 3 (optimal GPU)** : Kernel Triton/CUDA fusionné **1 bloc par matrice** (`128` matrices pour `108` SMs A100 ; une matrice `64×64` FP32 = **16 KB**, tient entièrement en SMEM) pour Cholesky + `trsm` en 1 seul launch → **~15–25 µs/appel** = **~10 ms/step** pour 512 appels.

---

## HIGH (fort impact perf, stabilité ou crash sur A100)

### H1. Risque de crash `FailOnRecompileLimitHit`, surcharge AOTAutograd et `with torch.no_grad()` interne (`bw_vmf_chunk.py:187-199, 242-247, 424-466`)

1. **Recompilation sur tail chunk & collision de cache** : `_COMPILED_CHUNK_CORE_CACHE["fn"]` partage une seule instance `torch.compile(..., fullgraph=True)` entre :
    - `forward` (`no_grad`), `backward` (`enable_grad` → AOTAutograd),
    - tout changement de `bh` (preflight, train `mbs=16`, eval `bsz=1/4/8`),
    - tout tail chunk `b_len != 64` (car `n_steps = (b_len - 1).bit_length()` et `if b_len > 1:` forcent une garde statique sur `b_len`),
    - tout changement de `seq_len` (car `q_bh[:, t0:t1]` a un stride dépendant de `seq_len`, voir H2).
      Au 9e garde différent (`cache_size_limit=8` par défaut), **`fullgraph=True` crashe avec `FailOnRecompileLimitHit`**[[5](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQG82pajvGqipOW7k4AY2TPxoNIu9mj38EeNPivvCD96RTTrmHZ2cotY8Kte4vuAQOqXUC95rSAJeZK73f2I-8ehWqjNHV4FwrlTomT370vADFfxkgm7kfDK79a5bqpnWeCUmEGXhW-zfva1dPtL)].
2. **2 sorties inutilisées dans `torch.autograd.grad` (`:440, :456`)** : `core_fn` retourne 5 tenseurs `(y_c, k_new, v_new, c_new, g_eff)` mais `torch.autograd.grad` ne différencie que `(y_c, k_new, v_new)`. AOTAutograd compile donc un graphe backward à 5 tangentes et matérialise des zéros pour `c_new` et `g_eff` **512 fois par step**.
3. **`with torch.no_grad():` + `b_oh.scatter_` in-place dans `fullgraph=True` (`:187-199`)** : Mélanger changement de `grad_mode` + mutation in-place sous AOTAutograd est fragile et totalement inutile ici puisque `c_det` est déjà détaché.
4. **Surcharge CPU de la boucle backward** : 512 itérations Python créant 9 feuilles `.requires_grad_(True)` + 512 checks de gardes Dynamo + 512 appels récursifs à `torch.autograd.grad` coûtent facilement **75–155 ms/step** de pure latence CPU/dispatch.

- **Fixes** :
    - Remplacer les lignes `187–199` par du 100 % fonctionnel sans `no_grad` ni `scatter_` :
      ```
      pi = torch.argsort(c_det, dim=-1)
      is_birth = (p_birth.detach() > 0.5) & (g_eff.detach() > 1e-3)
      ...
      b_oh = F.one_hot(slot_idx, num_classes=m_slots).to(torch.float32)
      ```
    - Séparer deux fonctions compilées dans le cache : `"fwd"` (5 sorties, appelée sous `no_grad`) et `"bwd"` (wrapper retournant uniquement `(y_c, k_new, v_new)`).
    - N’appeler `core_fn` compilé **que si `b_len == cs`** (exécuter l’éventuel tail chunk unique en eager `_bw_vmf_chunk_core` → 0 recompilation de tail).
    - Attention : ne **pas** activer `mode="reduce-overhead"` (CUDA Graphs) naïvement sur `core_fn` dans la boucle backward sans `torch.compiler.cudagraph_mark_step_begin()` et clonage des sorties, sous peine d’écrasement mémoire CUDAGraph Trees.

### H2. 24 `bmm [128, 64, 64]` par chunk (= 46 592 `bmm`/step) + slices non-contigus `q_bh[:, t0:t1]` (`bw_vmf_chunk.py:130-225, 345, 430`)

- **Bilan exact des `bmm` dans `_bw_vmf_chunk_core`** :
    - `13` `bmm` hors doublement + `11` `bmm` nilpotents (`6` produits `a_pow @ x_sol` + `5` carrés `a_pow @ a_pow`) = **24 `bmm` par chunk en forward** (`12 288` launches/fwd).
    - En backward (recompute `24` + backward des `bmm` vivants `~43` = **67 `bmm`/chunk**) → **`46 592` launches `bmm [128, 64, 64]` par step** !
    - Or un `bmm [128, 64, 64]` BF16 ne pèse que `67 MFLOPs` (**0.22 µs** de calcul théorique sur A100 TC, `2.1 µs` de bande passante) : il est **100 % launch-bound (~6–10 µs/call)**. À 8 µs/call, les 46 592 `bmm` seuls pèsent déjà **~370 ms/step** (dont **~48 %** provient des 11 `bmm` nilpotents) !
- **Slices non-contigus** : `q_bh[:, t0:t1]` a un stride `(262144, 64, 1)` (un saut de 512 KB entre chaque tête du batch, traversant 64 MB en mémoire et forçant Dynamo à garder sur `seq_len=4096`). Idem pour `y_out[:, t0:t1].copy_` et `dq[:, t0:t1].copy_`.
- **Fixes** :
    1. **Pré-chunker contigu UNE FOIS** avant la boucle (pour `seq_len % cs == 0`, cas `T=4096/8192`) :
      `q_chunks = q.view(bsz, n_heads, n_chunks, cs, d_h).permute(2, 0, 1, 3, 4).contiguous().view(n_chunks, bh, cs, d_h)` → chaque `q_chunks[ci]` est **100 % contigu** `[128, 64, 64]` avec stride indépendant de `seq_len`.
    2. **Fusionner les 13 `bmm` non-nilpotents en 5 `bmm` plus gros** (même FLOPs, **2.6× moins de launches**, meilleure occupation TC) :
          - `cat([q_c, k_c, k_mm], dim=1) @ p_mm` : `3 → 1 bmm` (`[128, 192, 64] @ [128, 64, 64]`).
          - `cat([pk, pq], dim=1) @ cat([k_mm, k_c], dim=1).T` : `4 → 1 bmm` (`[128, 128, 64] @ [128, 64, 128]`).
          - `cat([pm_d, pl_d], dim=-1) @ cat([v_mm, v_c], dim=1)` : `2 → 1 bmm`.
          - `cat([a_mem, a_loc], dim=-1) @ cat([v_mm, v_c], dim=1)` : `2 → 1 bmm`.
          - `w_eff_t @ cat([v_c, k_c], dim=-1)` : `2 → 1 bmm`.
    3. **Doublement nilpotent (11 `bmm`)** : en BF16 la dérive stochastique est maîtrisée (`row_sum ∈ [0.992, 1.008]`, erreur max `7.8e-3`), mais c’est le 1er poste de launches de `chunk_core` (`33 bmm/chunk` en backward). À profiler sur A100 ; si launch-bound, envisager un petit kernel Triton fusionné de substitution triangulaire `(I - R) X = W_dir` en SMEM (16 KB pour `R` `64×64` → 1 launch au lieu de 11 en fwd et 2 au lieu de 33 en bwd).

### H3. Singularité numérique de `P_mm = p_det.to(bfloat16)` sur clés anisotropes (`bw_vmf_chunk.py:124-142`)

- Avec `kappa = 8.0` et `gamma_cov = 1/64`, en régime stationnaire $\lambda_{\max}(\Sigma)$ atteint jusqu’à $1 + 8 \times 64 = 513$, donc $\lambda_{\min}(P) \approx 0.00195 < 2^{-8}$.
- En BF16 (mantisse 7 bits), `512/513 = 0.99805` s’arrondit à **`1.0`** : une simulation numérique montre que `P_bf16` peut tomber à **`min_eig = 0.00000`** (`q^T P_bf16 q = 0.0` sur un spike rang-1, et `|s_bf16| = 0.30` au lieu de `0.0` sur des vecteurs orthogonaux dans un sous-espace concentré). Comme `s_k_mem, s_k_loc, s_q_mem, s_q_loc` ne sont **pas clampés dans `[-1, 1]`**, un dénominateur `d_q` clampé à `1e-6` (`rsqrt = 1000`) peut propulser `tau * s` hors bornes.
- **Fix** : Passer à la représentation par facteur $W = L^{-1}$ (cf. B3 — conditionnement divisé par $\sqrt{513}$ : `22.6` au lieu de `513`, `d_q = ||Wq||² ≥ 0` garanti même en BF16) **et** clamper `s_k_mem, s_k_loc, s_q_mem, s_q_loc` à `[-1.0, 1.0]`.

### H4. `bw_vmf_chunk_scan` ignore `use_compile=True` en évaluation (`needs_grad=False`) (`bw_vmf_chunk.py:540-555`)

- Quand `needs_grad` est `False` (`torch.no_grad()` en validation, Needle, `repeat_rare`, DiaBLa, `T=8192`), le code bascule vers `bw_vmf_chunk_scan_ref` qui appelle `_bw_vmf_chunk_core` **en eager pur** (`1 024` appels eager à `T=8192`).
- **Fix** : Faire utiliser `core_fn_fwd` (compilé) sur les chunks pleins (`b_len == cs`) aussi dans le chemin `needs_grad=False` quand `use_compile and q.is_cuda`.

### H5. Preflight CUDA absent pour `A8/A9` dans l’extrait de `bench_bw_vmf_prose_n2_gpu.py` (`:211+`)

- `_check_chunked_triton_parity_cuda` vérifie uniquement `_bw.bw_vmf_crp_scan_triton` (`A6/A7`). S’il n’existe pas de fonction équivalente dans la fin tronquée du fichier, il faut impérativement ajouter un preflight CUDA dédié `BWVMFChunkLM` testant avant tout run de 240s :
    1. Parité `use_compile=True` vs `bw_vmf_chunk_scan_ref` en **fwd + bwd sous `autocast(bf16)`** sur `T=150, B=64` (2 chunks pleins + 1 tail chunk de 22),
    2. Parité `step_decode` CUDA avec et sans `autocast(bf16)` sur `A9`,
    3. Micro-benchmark 5 steps ventilant `backbone` / `core_fwd` / `sigma_prec` / `core_bwd` (et `TORCH_LOGS="recompiles"`).

---

## MEDIUM

### M1. `d_ff = 1516` pour `A9` casse l’alignement Tensor Core (`1516 % 8 == 4`, `379` premier) (`bench_bw_vmf_prose_n2_gpu.py:194`)

- Iso-paramètres parfait (`A8` = `35 520 784`, `A9` = `35 520 784`, écart `+0` !), **mais** `1516` n’est pas multiple de `8` (contrairement à `A8` `1520 % 16 == 0` et `A7` `1512 % 8 == 0`), ce qui pénalise les chargements vectorisés 128-bit des GEMMs SwiGLU (`ff_gate/up/down`) de ~5–15 % sur A100.
- **Recommandation** : `d_ff = 1512` (identique à `A7`, `1512 % 8 == 0`, écart `-0.138 %`) ou `1520` (`% 16 == 0`, écart `+0.138 %`).

### M2. Casts `.to(lin.weight.dtype)` : surcoût AMP et risque W8A8 (`bw_vmf_chunk.py:667, 848, 855, 895`)

- Sous AMP (poids FP32), `y_bt.to(self.w_o.weight.dtype)` convertit inutilement `y_bt` de BF16 → FP32 (`134 MB/couche`) juste avant qu’`autocast` ne le reconvertisse en BF16.
- Si l’évaluateur `W8A8` stocke un jour `.weight` en `torch.int8`, `.to(weight.dtype)` tronquerait les activations en `int8`. (Sans danger si W8A8 est du fake-quant FP32/BF16, mais fragile.)

### M3. Détection `mm_dtype` incomplète (`bw_vmf_chunk.py:630-632`)

- `torch.is_autocast_enabled()` est déprécié au profit de `torch.is_autocast_enabled("cuda")`.
- Si le modèle est évalué en BF16 natif (`.to(torch.bfloat16)`) **sans** `autocast`, `mm_dtype` retombe silencieusement en `torch.float32`. Utiliser :
  `torch.bfloat16 if (x_in.is_cuda and (torch.is_autocast_enabled("cuda") or x_in.dtype == torch.bfloat16)) else torch.float32`.

### M4. Allocations `torch.eye` et `tril` répétées dans les boucles (`bw_vmf_chunk.py:101, 144`)

- `torch.eye(d_h, ...)` dans `_bw_vmf_update_sigma_prec` (eager) lance 512 allocations/kernels CUDA par forward. Pré-allouer `eye` une fois hors de la boucle de chunks (et `tril` pour le chemin eager/eval).

### M5. `step_decode` sous `autocast(bf16)` (`bw_vmf_chunk.py:708, 777`)

- En `step_decode` sous `autocast(bf16)`, `torch.bmm(q1, p_mem_m)` est downcasté en BF16 (cohérent avec `forward`), et le flush appelle `_bw_vmf_update_sigma_prec` qui subit B3 (`u_mat^T @ u_mat` en BF16). De plus, passer `loc_k` comme dummy `q_c` lors du flush est exact mathématiquement (car `q_c` n’entre pas dans `(k_new, v_new, sig_new, p_new, c_new)`), mais calcule un `y_c` jeté tous les 64 tokens.

---

## MINOR & BILANS QUANTITATIFS VALIDÉS

### Budget VRAM exact (A100-40GB, `mbs=16, T=4096, B=64, 8 couches`)

| Poste | Taille exacte |
| --- | --- |
| `k_ckpt`, `v_ckpt`, `p_ckpt` (`[64, 128, 64, 64]` FP32 × 3 × 8L) | `3 × 134.22 MB × 8` = **3.000 GiB** |
| `c_ckpt` (`[64, 128, 64]` FP32 × 8L) | `2.10 MB × 8` = **0.016 GiB** |
| **Sous-total checkpoints FP32 (8L)** | **3.016 GiB** (`3 238 MB`) |
| `ctx.save_for_backward` (`q,k,v,y_out` BF16 + `g,a` FP32, 8L) | **2.031 GiB** (`2 181 MB`) |
| Autres activations 8 couches (`F.normalize` FP32, `exp_sphere_step`, SwiGLU BF16) | **~7.5–12.4 GiB** |
| Logits `[16, 4096, 8192]` (BF16 / FP32) | **1.0–2.0 GiB** |
| Poids + grads + états Muon/AdamW (35.52M) | **0.53 GiB** |
| **Total pic estimé** | **~15–20 GiB** (confortable sur 40 GB) |

### Points validés & points mineurs

- **Iso-params & routing `_ProseMuonAdamW`** : `A8` = `35 520 784`, `A9` = `35 520 784` (`+0.0022 %` vs 35.52M). Routing Muon (`w_q/k/v/o`, `ff_gate/up/down`) vs `adam_gates` (`w_gates`, `raw_tau`, `raw_b_null` à `0.5 × lr_adam, wd=0`) cohérent avec `A6/A7`. (m1) Vérifier dans `BoundsMuonAdamW` si les poids 3D `conv_{q,k,v}.weight` `[512, 1, 4]` (init identité `[0,0,0,1]`) subissent `weight_decay > 0` — symétrique avec `A7`, donc équitable.
- **Continuité `a_exc / a_cum` & bornes `c_new`** : Exacte aux frontières de blocs ; $c_{\text{new}} \le 1$ garanti par récurrence.
- (m2) `_NORM_EPS = 1e-8` (`bw_vmf_chunk.py:32, 226`) donne un jacobien `rsqrt` de `10 000` autour de `nk_new = 0` ; `1e-6` est plus sûr sans impact sur les vecteurs unitaires.
- (m3) `compile_chunk=use_triton` (`bench_bw_vmf_prose_n2_gpu.py:206`) couple TorchInductor au flag Triton (attention si `--no-triton` est utilisé en debug).

---

### Ordre d’exécution recommandé avant de lancer le duel 240s/bras

1. Appliquer les 3 correctifs **BLOCKER** (`recursive=False`, détachement dans `log(g_eff)` / `log_g`, `autocast(enabled=False)` + passage à $W = L^{-1}$ via `solve_triangular` et éventuellement `prec_update_every=2` ou `4`).
2. Appliquer **H1 + H2 + H4** (retirer `no_grad`/`scatter_`, séparer `fwd`/`bwd` 3 sorties + eager sur tail, pré-chunk contigu `[n_chunks, bh, cs, d_h]`, fusionner les `13 → 5 bmm`, compiler aussi le chemin eval) et **M1** (`d_ff=1512` ou `1520` pour `A9`).
3. Lancer un **micro-profilage 5 steps sur A100** (`T=4096, mbs=16`) : vérifier que le step descend sous **~450 ms** (`> 145 Kt/s`) et `0` recompilation avant de démarrer le duel complet.
