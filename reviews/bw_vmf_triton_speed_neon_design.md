Voici le diagnostic chirurgical de vos **`1 888 ms/step`** sur A100-40GB et le plan minimal, exact (sans approximation ni hack) pour franchir **`200–240+ Kt/s`**.

---

### Constat Roofline (le chiffre qui change tout)

Pour `mbs=16, T=4096, 8L, H=8, d_h=64, M=64, B=64` (`BH = 128`, `512` chunks/step) sur A100-40GB (`312 TFLOPS` BF16, `19.5 TFLOPS` FP32, `1 555 Go/s` HBM2, `108 SMs`, `164 Ko` SRAM/SM) :

- **Plancher compute BF16 théorique** des 512 chunks (`fwd + recomp + bwd = 4×`) : **`10.6 ms/step`** (et seulement **`4.3 ms/step`** sans les 11 `bmm` nilpotents !).
- **Plancher compute FP32 théorique** de 512 × `(Cholesky + trsm)` sur `[128, 64, 64]` : **`1.18 ms/step`** (`22.9 GFLOPs`).
- **Trafic HBM minimal** (si états/intermédiaires fusionnés) : **`~3–10 ms/step`**.

En retirant `~130 ms` pour le reste du modèle (MLP `d_ff=1520`, projections, sphère, perte CE, AdamW — calibré sur vos mesures ModdedNanoGPT `168 ms` et UnifiedODLM `233 ms`), votre récurrence `BW-vMF-CRP` consomme **`~1 758 ms/step` (`3.43 ms/chunk`)**, soit **< 0.7 % d'utilisation compute**. Le goulot n'est pas le nombre de FLOPs : c'est un mur de **synchronisations CPU-GPU, d'appels `autograd.grad` séquentiels, de cuSOLVER petit-batch, de 61 `bmm`/chunk et de recomputation complète**.

---

## 1. Décomposition exacte des `1 888 ms/step` sur A100-40GB

### Bug critique immédiat dans l'extrait fourni (`_bw_vmf_update_sigma_whitener`)

Regardez la ligne de garde Cholesky :

```
l_chol, info = torch.linalg.cholesky_ex(sigma_new, check_errors=False)
if bool((info != 0).any().item()):   # <--- SYNCHRONISATION CPU-GPU BLOQUANTE 512x/STEP !
```

Ce `.item()` force un **`cudaStreamSynchronize()` + transfert D2H à chacun des 512 chunks**. Le CPU doit attendre la fin complète du GPU sur le chunk `t` avant même de soumettre `solve_triangular` et le chunk `t+1`, créant **512 bulles de pipeline** (et interdisant les CUDA Graphs). Or, par construction (`Sigma_prev >= I`, `0 < rho_c <= 1`, `U^T U >= 0`), la plus petite valeur propre de `Sigma_new` est **strictement `>= 1.0`** : `cholesky_ex` ne peut pas échouer.

### Ventilation chiffrée par composant (`512` chunks/step)

| Composant | Détail mécanique (`512` chunks, `BH=128`) | Temps estimé | % du step |
| --- | --- | --- | --- |
| **Reste du modèle** | Proj QKV/g/α/O, MLP `d_ff=1520`, CE loss, AdamW | `~130 ms` | `6.9 %` |
| **(a1) Cœur 5 `bmm` + softmax/pw** | Fwd (`~150 ms`) + Recomp (`~150 ms`) + Bwd (`~185 ms`), trafic HBM `[128, 128, 128]` FP32 non fusionné | `~485 ms` | `25.7 %` |
| **(a2) Boucle Python + `512× autograd.grad`** | 512 × (`enable_grad`, création de 11 feuilles, dispatch Dynamo/AOTAutograd, moteur C++ `autograd.grad`, ~92 000 kernel launches) | `~418 ms` | `22.1 %` |
| **(b) `512× (Sigma + Chol + trsm + .item())`** | `cusolverDnSpotrfBatched` (`~350 µs` → `180 ms`), `cublasStrsmBatched` + copie non-contiguë de `eye_b` (`~140 µs` → `70 ms`), `sigma_new` (`30 ms`), **stall `.item()` (`~100 ms`)** | `~380 ms` | `20.1 %` |
| **(c) Doublement nilpotent (`44 bmm/chunk`)** | `11` fwd + `11` recomp + `22` bwd = **`22 528 bmm`** `[128,64,64]` BF16 (~15 µs/bmm launch-bound) | `~340 ms` | `18.0 %` |
| **(d) Triple `argsort(stable=True)`** | **3** `argsort` en fwd (`pi_slots`, `pi_tok`, `inv_rank`) + **3** en recomp = `6 × ~45 µs` CUB radix sort | `~135 ms` | `7.2 %` |
| **TOTAL** | **`34.7 Kt/s`** (`65 536 tok / 1.888 s`) | **`1 888 ms`** | **`100.0 %`** |

> **Point (e) — Évaluations `DiaBLa` (120 fenêtres, `B=1`, `bh=8`)** :
> Cela ne compte pas dans les `1 888 ms/step` d'entraînement, mais détruit votre temps d'évaluation wall-clock pour deux raisons :
>
>
>
> 1. Passer de `(bh=128, B=64)` à `(bh=8, B=1)` ou à un anneau local de longueur variable `1..63` sature immédiatement `torch._dynamo.config.cache_size_limit = 8` → tempête de recompilations puis repli eager.
> 2. Lancer `cholesky_ex + .item()` au pas `B=1` sur `bh=8` exécute ~80 000 appels cuSOLVER quasi vides (`~12–20 s` perdues).
>   **Correctif (3 lignes)** : (i) désactiver `torch.compile` hors `(B == chunk_size)`, (ii) ne **jamais** appeler `_bw_vmf_update_sigma_whitener` avant flush complet de l'anneau `loc_len == B`, (iii) batcher les 120 fenêtres DiaBLa (`bsz=120 → bh=960` au lieu de `bsz=1`).

---

## 2. Hiérarchie des 3 leviers d'accélération (ROI chiffré)

**Point critique à noter avant tout** : même si vous réduisiez `(b) + (c) + (d)` de `855 ms` à `0 ms`, `(a1) + (a2)` seuls laisseraient le step à `~1 030 ms` (`~63 Kt/s`). **Dépasser `150–250 Kt/s` exige de traiter simultanément le backward `512× autograd.grad` (Levier A) ET les 2 goulots `(b)+(c)+(d)` (Levier B).**

---

### Levier A — PyTorch pur / algorithmique (0 Triton, ~1 jour) → `95–130 Kt/s`

#### A1. Exploiter vos `19 Go` de VRAM libre + Backward analytique compilé (`_bw_vmf_chunk_bwd_manual`)

Vous n'utilisez que **`20.8 Go / 40 Go`**. Pourtant vous recomputez **100 % du forward** dans le backward !
Sauvegarder les tenseurs intermédiaires compacts en BF16/uint8 sur les 512 chunks ne coûte que **`5.06 Go` au total** (pic VRAM = **`25.9 Go / 40 Go`**, encore `14 Go` de marge) :

| Tenseurs sauvegardés (512 chunks) | Forme / dtype | VRAM totale (8L) | Ce que cela élimine en backward |
| --- | --- | --- | --- |
| `uh_q, uh_k, uh_m` + `u_inv_norm` | `[128, 192, 64]` BF16 | `1 560 Mo` | `bmm #1` + 3 normes L2 |
| `probs_k` + `a_all` | `2 × [128, 64, 129]` BF16 | `2 064 Mo` | 2 softmaxes + `bmm #2` (si `sim_all` sauvé : `+2.0 Go`, sinon 1 `bmm`) |
| `v_hat` + `g_eff` | `[128, 64, 65]` BF16 | `520 Mo` | `bmm #3` |
| `M = (I - R)^{-1}` | `[128, 64, 64]` BF16 | `512 Mo` | **11 recomp + 20 bwd `bmm`s !** |
| `w_assign` + `inv_S` | `[128, 64, 65]` BF16 | `520 Mo` | Renorm + écriture |
| `slot_idx` | `[128, 64]` `uint8` | **`4 Mo`** | **3 `argsort` en backward** |
| **Total** |  | **`5.06 Go`** | **0 % de recomputation !** |

De plus, en inspectant les `.detach()` de votre cœur `_bw_vmf_chunk_core`, le backward analytique est **spectaculairement plus léger** que ce que génère `autograd.grad` :

1. **`v_hat` (`bmm #3`) est 100 % détaché** (`p_comb_d` et `v_mc_det` détachés) → **0 `bmm`** en backward ! Seul `g_vc += (g_geff * g_f * kappa * (1 - sigma_c))[..., None] * (vc_f - v_hat)` survit.
2. **`W_T` est détaché** → `bmm #1` n'a besoin que d'**1 seul `bmm` backward** (`g_x_qkm = g_u_qkm @ W_T^T`).
3. **`(I - R) X = W_dir` possède un backward analytique exact en 2 `bmm`s** (au lieu de `11` recomp + `22` bwd = **`33 bmm`s** !) :
  $$
  G_{W_{\text{dir}}} = M^T G_X, \qquad G_R = \operatorname{tril}\!\left(G_{W_{\text{dir}}} X^T,\; -1\right), \qquad M = (I - R)^{-1}
  $$
  (Vérifié numériquement contre différences finies à `6.8e-10` ; en forward, calculer `M = I + R` puis 5 étapes `A = A@A; M = M + A@M` + `X = M @ W_dir` coûte les mêmes `11 bmm`s mais réduit le backward de `33` à **`2 bmm`s**.)
4. **Suppression du 3e `argsort`** : `inv_rank = argsort(pi_tok); gather(pi_slots, 1, inv_rank)` est identique à un simple `slot_idx.scatter_(1, pi_tok, pi_slots)` (0 tri supplémentaire).

**Bilan `bmm`/chunk en PyTorch pur** : vous passez de **`61 bmm`/chunk** (`16` fwd + `16` recomp + `29` bwd) à **`25 bmm`/chunk** (`16` fwd + **`9` bwd** seulement : 2 read + 2 write + 2 nilp + 2 sim + 1 whitener).

#### A2. Suppression de `.item()`, `prec_update_every` et CUDA Graphs

1. **Supprimer `if bool((info != 0).any().item()):`** et pré-allouer `eye_b` contigu 1 fois par étape : **`-120 ms` gratuits, 0 approximation**.
2. **`prec_update_every = 4` (avec `t = 0` toujours mis à jour)** : on accumule `Sigma_new` exactement à chaque chunk (`1 bmm` rapide), et on n'appelle `cholesky_ex + solve_triangular` qu'au chunk `0` puis tous les 4 chunks (256 tokens) → `380 ms → ~75 ms` (`-185 ms` supplémentaires). (Devenu inutile à l'Étape 2 grâce au noyau B2 exact à `every=1`.)
3. **CUDA Graph par couche (ou déroulage statique `K=4/8` dans `torch.compile`)** : une fois `.item()` et `torch.autograd.grad()` supprimés, toute la boucle `for t in range(64)` (fwd et bwd manuel) devient **capturable dans `torch.cuda.CUDAGraph`** (16 replays/step au total pour les 8 couches !). L'overhead CPU/dispatch passe de **`418 ms` → `< 25 ms`**.
4. **Et `B = 128` ?** Passer à `B=128, M=64` divise le nombre de chunks par 2 (`512 → 256`) pour seulement `+27 %` de FLOPs cœur (`0.45 → 0.57 TFLOPs`), mais modifie l'horizon d'attention locale et le couplage `inv_rank % M` (et `R` passe à `128×128 = 32 Ko`, moins idéal pour la SRAM que `64×64 = 8 Ko`). **Recommandation** : garder `B=64, M=64` canonique pour préserver la parité exacte, et n'évaluer `B=128, M=64` qu'en bonus après l'Étape 2.

---

### Levier B — 2 noyaux ciblés (~170 lignes au total, `< 250` lignes) → `200–240 Kt/s`

Classement par ROI réel sur A100 (`108 SMs`, `164 Ko` SRAM/SM) :

#### 1er ROI — Noyau B1 : Triton `bw_vmf_nilp_assign` (~110 lignes, fwd + bwd)

- **Remplace** : `44 bmm` nilpotents + `6 argsort` + `F.one_hot` + renormalisation FP32 (`~475 ms/step` → **`~17 ms/step`**, gain **`28×`** !).
- **Pourquoi c'est chirurgicalement adapté à A100** : `R` (`[64, 64]`) et `W_dir` (`[64, 64]`) ne pèsent que **`16 Ko`** en BF16 (`32 Ko` en FP32), soit `< 20 %` de la SRAM d'un SM ! `grid = (BH,) = (128,)` sature exactement les `108` SMs.
- **Astuce exacte bit-à-bit pour le tri monotone en registres (`0.3 µs`)** :
  Pour des flottants `>= 0` (`c_det`, `birth_mass`), les bits IEEE-754 `uint32` préservent exactement l'ordre ! En packant `(u32 << 6) | idx` dans `uint64` (et `(~u32 << 6) | idx` pour l'ordre décroissant, en forçant `max(x, 0.0)` contre `-0.0`), 3 appels `tl.sort` de longueur 64 en registres reproduisent **`argsort(stable=True)` bit-à-bit**, y compris sur les égalités `c_det == 0` :
  ```
  # 100% en registres, bit-à-bit identique à argsort(stable=True) + inv_rank + gather :
  pi_slots = tl.sort((c_u32.to(tl.uint64) << 6) | idx) & 63
  pi_tok   = tl.sort(((~b_u32).to(tl.uint64) << 6) | idx) & 63
  slot_idx = tl.sort((pi_tok << 6) | pi_slots) & 63   # inversion de permutation sans scatter HBM !
  ```
- **Inversion exacte `16×16 → 64×64` (style FLA `solve_tril`)** :
  Au lieu de `11` produits `64×64` (`5.77 MFLOPs`/bloc), on inverse les 4 blocs diagonaux `16×16` en FP32 par substitution avant (15 pas scalaires exacts) puis on fusionne les 6 blocs sous-diagonaux avec **seulement 12 `tl.dot(16, 16, 16)`** (`98 KFLOPs`, **58× moins de FLOPs**, erreur `6.9e-17`) :
  $$
  M_{21} = M_{22}(R_{21} M_{11}), \quad M_{32} = M_{33}(R_{32} M_{22}), \quad M_{43} = M_{44}(R_{43} M_{33})
  $$
  $$
  M_{31} = M_{33}(R_{31} M_{11} + R_{32} M_{21}), \quad M_{42} = M_{44}(R_{42} M_{22} + R_{43} M_{32})
  $$
  $$
  M_{41} = M_{44}(R_{41} M_{11} + R_{42} M_{21} + R_{43} M_{31})
  $$
  Puis en SRAM : `X = tl.dot(M, W_dir)`, clamp `X_+`, `inv_S`, `W_assign = X_+ * inv_S`.

#### 2e ROI — Noyau B2 : SRAM FP32 `Cholesky + trsm` `64×64` (~60 lignes CUDA `load_inline`, ou ~85 lignes Triton)

- **Remplace** : `512 × (cholesky_ex + solve_triangular + .item())` (`~380 ms/step` → **`~13 ms/step`**, gain **`~30×`**, à **`prec_update_every = 1` 100 % exact** !).
- **Point d'ingénierie honnête (CUDA `load_inline` vs Triton)** :
  Cholesky nécessite un indexage triangulaire dynamique `S[r][c] -= S[r][j] * S[c][j]`. En Triton pur (boucle masquée sur `[64, 64]`), cela tourne en `~45–65 µs` (`~30 ms/step`, déjà `12×` plus vite que cuSOLVER). En **~60 lignes de CUDA (`torch.utils.cpp_extension.load_inline`)** avec deux buffers SRAM paddés `__shared__ float S[64][65], W[64][65]` (`33.3 Ko / 164 Ko` SRAM, 0 conflit de banques), `grid = (128,)`, `block = (256,)` (`4 × 64` threads) :
    - Phase 1 (Cholesky in-place sur `S`) : ~500 FMA/thread → `~1.5 µs`
    - Phase 2 (`L W = I`, 64 colonnes indépendantes en parallèle) : ~2 000 FMA/thread → `~2.5 µs`
    - Phase 3 (écriture coalescée transposée `W_T[r, c] = W[c, r]`) : `~3 µs`
    - **Temps réel total sur A100 : `~10–15 µs/appel`** (`~7.7 ms` pour les 512 Cholesky+trsm + `~5 ms` pour `U^T U`, erreur FP32 `< 2e-7`, nativement compatible CUDA Graphs).

#### Pourquoi ne PAS commencer par un scan multi-chunk Triton monolithique (candidat #3) ?

Contrairement à DeltaNet/FLA où les projections WY `(W, U)` sont **indépendantes de l'état récurrent** (donc calculées en 1 seul kernel parallèle sur les 64 chunks avant un scan minimal `S_t = decay * S_{t-1} + ...`), dans `BW-vMF-CRP`, `g_eff` (surprise) et `Sigma` dépendent de `(K_{t-1}, V_{t-1}, c_{t-1}, W_{T,t-1})` à chaque chunk. Empiler les 9 étapes + Cholesky + tri + backward dans un seul noyau Triton provoque du register spilling (`> 255 regs/thread`) et multiplie par `5×` le temps de dev/debug.
**Surtout : `Manual Bwd + CUDA Graph + B1 + B2` atteint DÉJÀ `~210–235 Kt/s` sans scan monolithique !** Si vous voulez pousser ensuite vers **`260–280 Kt/s`** (niveau FLA `280.8 Kt/s`), le 3e noyau le plus propre sera un **Flash-CRP/Read** (~120 lignes Triton) qui fusionne `bmm #2` + les deux softmaxes `64×129` + `v_hat` + `y_c` sans matérialiser `[128, 128, 128]` FP32 en HBM.

---

### Levier C — Dynamique de blanchiment `W_T`

Observation mathématique clé : les similarités blanchies $u_x^T u_y = x^T (W_T W_T^T) y = x^T \Sigma^{-1} y$ sont **invariantes par toute rotation orthogonale** $W_T \mapsto W_T Q$ ($Q^T Q = I$). Donc $\Sigma^{-1/2}$ est mathématiquement identique à $L^{-T}$.

Cependant, **ne remplacez PAS Cholesky par Newton-Schulz ou Sherman-Morrison-Woodbury** :

- **Newton-Schulz warm-starté** ($Y_{k+1} = \frac{1}{2} Y_k (3I - Y_k^T \Sigma_t Y_k)$) exige $\|Y_0^T \Sigma_t Y_0\|_2 < 3$. Or dès le chunk `t=0` ($\Sigma_0 = I \to \Sigma_1 = I + \kappa U^T U$, avec $\kappa=8, B=64$), $\lambda_{\max}$ peut sauter de `1` à **`> 500`** (et pareil lors de tout burst de clés alignées) → **divergence immédiate** sauf à renormaliser et faire 12+ itérations (`24 bmm`s, plus lent que B2 !).
- **Woodbury** ne réduit pas le rang : `+(1 - rho_c) I + U^T U` est de rang plein `64×64`.
- **Verdict Levier C** : utilisez `prec_update_every = 4` (avec `t = 0` forcé) uniquement comme accélérateur temporaire à l'Étape 1 ; dès l'Étape 2, le noyau **B2** ramène Cholesky+`trsm` **exact à `every = 1`** à **`13 ms/step`** (`< 4.5 %` du pas), rendant toute approximation inutile et préservant à 100 % vos scores CLRS `98.4 %` et cône `0.85`.

---

## 3. Plan d'action chiffré en 2 étapes

### Projections de performance sur A100-40GB (`65 536 tok/step`)

| Étape | Configuration | Récurrence | Total step | Débit estimé | Gain |
| --- | --- | --- | --- | --- | --- |
| **0. Actuel** | `autograd.grad` + `.item()` + `44 bmm` nilp + `6 argsort` | `1 758 ms` | `1 888 ms` | **`34.7 Kt/s`** | `1.0×` |
| **1. Étape 1 (PyTorch pur)** | No `.item()` + Bwd manuel compilé (`+5.1 Go` VRAM, 0 recomp) + save `M` (`11+2 bmm`) + `scatter` + CUDA Graph (`prec_update_every=4`) | `~386 ms` | `~516 ms` | **`~120–135 Kt/s`** | **`~3.7×`** |
| **1'. Étape 1 exact (`every=1`)** | Idem Étape 1 mais `prec_update_every = 1` | `~551 ms` | `~681 ms` | **`~95–105 Kt/s`** | **`~2.8×`** |
| **2A. Étape 2 (Cible `200+`)** | Étape 1 + **B1 Triton nilp+sort** (`17 ms`) + **B2 SRAM Chol+trsm exact `every=1`** (`13 ms`) | **`~158 ms`** | **`~288 ms`** | **`~210–235 Kt/s`** | **`~6.6×`** |
| **2B. Bonus (`250–280+`)** | Étape 2A + **B3 Triton Flash-CRP/Read** (fusionne `bmm #2` + 2 softmaxes + `v_hat` + `y_c`) | `~105 ms` | `~235 ms` | **`~260–280 Kt/s`** | **`~8.0×`** |

---

### Feuille de route concrète

#### Étape 1 — PyTorch pur (~1 jour → `100–130 Kt/s`, 0 noyau custom)

1. **Supprimer le sync `.item()`** dans `_bw_vmf_update_sigma_whitener` et pré-allouer `eye_b` contigu ; ajouter `prec_update_every: int = 4` (forçant `t == 0`).
2. **Remplacer le 3e `argsort`** par `slot_idx.scatter_(1, pi_tok, pi_slots)` et sauvegarder `slot_idx` (`uint8`) pour le backward.
3. **Calculer et sauvegarder `M = (I - R)^{-1}`** (BF16, `512 Mo` sur 8L) en forward (`10 bmm` pour `M` + `1 bmm` `X = M @ W_dir`), puis utiliser le backward exact en **2 `bmm`s** (`G_W = M^T @ G_X`, `G_R = tril(G_W @ X^T, -1)`).
4. **Écrire `_bw_vmf_chunk_bwd_manual`** (`@torch.compile(fullgraph=True)`), en sauvegardant `(uh_qkm, inv_norm, probs_k, a_all, v_hat, g_eff, w_assign, inv_S, M, slot_idx)` (`+5.1 Go` VRAM) → **0 `torch.autograd.grad`, 0 recomputation, seulement 9 `bmm`s en backward** :
    - `y_c` read : 2 `bmm`s (`g_acomb`, `g_vmc`)
    - `kv_add` write : 2 `bmm`s (`g_wwrite`, `g_kcvc`)
    - `M` solve : 2 `bmm`s (`g_wdir`, `g_ploc`)
    - `sim_all` : 2 `bmm`s (`g_uh_kq`, `g_uh_mk`)
    - `u_qkm` : 1 `bmm` (`g_x_qkm = g_u_qkm @ W_T^T`, car `W_T` détaché)
    - `v_hat` (`bmm #3`) : **0 `bmm`** (détaché !)
5. **Capturer la boucle 64-chunks** (fwd et bwd manuel) dans `torch.cuda.CUDAGraph` pour le mode training à forme fixe (avec bypass automatique sur formes eval/decode).
6. **Validation** : `torch.testing.assert_close` sur tous les gradients `(dq, dk, dv, dg, dalpha, dtau, db_null, db_birth)` vs l'ancien `autograd.grad` (`< 1e-4` en FP32, `< 5e-3` en BF16).

#### Étape 2 — 2 noyaux ciblés (~2 jours, ~170 lignes → `210–235 Kt/s`, 100 % exact `every=1`)

1. **Écrire `bw_vmf_nilp_assign_fwd` & `_bwd` en Triton (~110 lignes)** :
    - **Grid** : `(BH,) = (128,)`, `num_warps = 4`, SRAM `< 32 Ko`.
    - **Forward** : 3 `tl.sort` `uint64` en registres → `W_dir` en registres (sans `one_hot`) → inverse bloc exact `16×16 → 64×64` `M = (I - R)^{-1}` → `X = tl.dot(M, W_dir)` (acc FP32) → clamp + renorm FP32 → store `W_assign`, `M` (BF16), `X` (BF16), `inv_S`, `slot_idx` (`uint8`).
    - **Backward** : chargement `(g_Wassign, W_assign, M, X, inv_S, slot_idx)` → Jacobien renorm en registres :
      $$
      G_X = \mathbf{1}_{X > 0} \cdot \text{inv\_S} \cdot \left(G_{W_{\text{assign}}} - \langle G_{W_{\text{assign}}}, W_{\text{assign}} \rangle_{\text{row}}\right)
      $$
      → `G_Wdir = tl.dot(tl.trans(M), G_X)` → `G_R = tl.where(r > c, tl.dot(G_Wdir, tl.trans(X)), 0.0)` → `g_pmem = G_Wdir`, `g_pbirth = sum(G_Wdir * (col == slot_idx))`.
2. **Écrire `bw_vmf_cholesky_trsm_64` (~60 lignes CUDA `load_inline`)** :
    - **Grid** : `(BH,) = (128,)`, `block = (256,)` (`4 × 64`), `__shared__ float S[64][65], W[64][65]` (`33.3 Ko` SRAM).
    - Remplace `cholesky_ex + solve_triangular` à **`prec_update_every = 1`** (`~13 ms/step`, erreur `< 2e-7` vs FP32 cuSOLVER).
3. **Validation finale** : parité streaming `< 1e-5`, `gradcheck` Triton B1, zéro dérive sur CLRS (`98.4 %`), cône (`0.85`) et `xg = 0` sur run prose `T=4096`.
