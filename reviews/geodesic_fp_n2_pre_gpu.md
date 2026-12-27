## Verdict global : **NO-GO**

Ne lance pas l’A100 en l’état. Il y a **3 défauts `CRITICAL`** (dont une fuite/dégénérescence mathématique sur vos tâches OOD et un biais d’architecture qui transforme `M1` en homme de paille) et **3 risques `HIGH`** côté CUDA/BF16/`forward_adaptive` qui risquent d’invalider les courbes sans planter le script.

---

### 1. Bugs CUDA / `fla` / `BF16` / `forward_adaptive`

- **`[HIGH]` `fla_chunk_gdr` avec `chunk_size=16` sur `T=75` et `T=85` :**
    - `75 % 16 = 11` et `85 % 16 = 5` (non multiples de 16), et plusieurs versions de `fla` hardcodent `BT=64` ou gèrent mal les chunks partiels en fin de séquence.
    - **Piège mortel :** vos `Q=8` requêtes sont **exactement dans le dernier chunk incomplet** (`[67:75]` et `[77:85]`). Un bug silencieux de padding/masking corrompt 100 % de la loss.
    - Vérification obligatoire avant run : assert numérique `fwd + bwd` entre `use_triton=True` et référence PyTorch pure à `T=75` et `T=85` (sur les 8 derniers tokens).
- **`[HIGH]` État sphérique $S^{63}$ et `_vel_sq` sous `BF16` autocast :**
    - Sur $S^{63}$, chaque coordonnée vaut $\sim 1/\sqrt{64} = 0.125$, où 1 ULP en BF16 vaut $\approx 10^{-3}$.
    - Si `st` repasse en BF16 entre itérations, `x + dt*v` s’arrondit à `x` dès que le pas devient fin (**gel artificiel** avant le vrai point fixe) et $\|x\|_2$ dérive de $\pm 0.008$, bruitant `_vel_sq` et `eps_halt`.
    - Exigence : garder l’état `st`, `x0` et `gnomonic_klein_step` en **FP32** (BF16 uniquement sur les projections/matmuls/Triton).
- **`[HIGH]` `forward_adaptive` (`st[active_idx]` + calibration `quantile 50%`) :**
    1. **Dynamic batch slicing `st[active_idx]` :** faire varier `B_active` à chaque itération (`128 → 91 → 17 → 1`) déclenche du ré-autotuning Triton massif dans `fla`, casse `torch.compile`, et est un nid à bugs d’alignement (`x0[active_idx]`, ré-écriture `out[global_idx]`). À `B=128, T=85`, masque booléen figé (geler l’état des échantillons arrêtés ou ne slicer qu’en `eval` sans Triton autotune) est plus sûr.
    2. **`quantile 50%` sur `vel(k=7)` ID est inversé :** par définition, la médiane déclare **50 % de vos exemples ID (déjà censés être convergés à `k=7`) comme "non convergés"**. Ils boucleront jusqu’à `K_max` inutilement. Utiliser un quantile haut (`p85–p95` de `vel(k=7)` sur ID), et vérifier qu’il est bien `< p10` de `vel(k=1)`.
    3. **Agrégation sur `Q=8` requêtes :** utiliser `max` sur les 8 positions de requête (pas `mean`, sinon 7 requêtes convergées masquent 1 requête encore en calcul).

---

### 2. Dégénérescence des tâches OOD, stabilité au point fixe & overshoot

- **`[CRITICAL]` Data leakage / dégénérescence géométrique sur OOD `d_max` (Tâches 1 & 2) :**
    - **Task 1 (`N=22`, `4` puits, `d=18`) :** il n’y a que $22 - 4 = 18$ nœuds non-puits. Pour atteindre `d=18`, les 18 nœuds forment **une unique chaîne vers 1 seul puits** ; les 3 autres puits ont **degré entrant = 0**. Un raccourci 1-couche (« quel puits apparaît comme cible `v` ? ») obtient **100 % sans aucun saut**, et il n’existe qu’**un seul nœud** de profondeur 18 pour `Q=8` requêtes.
    - **Task 2 (`N=19`, `3` racines, `d=16`) :** exactement pareil ($19 - 3 = 16$ nœuds non-racines). À `d=16`, tous les arcs non-racines appartiennent à l’unique chaîne : sommer globalement tous les `delta_mod_8` de la séquence sans suivre aucun pointeur donne la réponse exacte !
    - **Conséquence :** toute courbe brillante à `d=16/18` sera immédiatement invalidée par un reviewer (même `M0` pourrait exploiter le biais de degré entrant à `d=14, 18`).
- **`[CRITICAL]` Collision `k_iters ∈ [3, 7]` vs `d_ID = 5` avec `CE(K-1) + lam_fp * vel(K)` :**
    - Quand `k_iters = 3` tombe sur un batch `d = 5`, `CE(logits_{K-1})` impose la réponse finale après **2 itérations** (4 blocs pour 5 sauts) et `lam_fp * vel(3)` **punit le modèle de continuer à calculer à `k=3`**.
    - Cela détruit l’invariance temporelle (1 saut par pas récurrent) nécessaire pour extrapoler à `d=18`.
    - De plus, avec `dt_step = 0.25`, si un saut géodésique requiert $>1$ itération, `k_max = 7` ne laisse même pas `M3` converger sur `d = 5`.
- **`[HIGH]` Risque d’overshoot à `K=24, 40` et dilution de `final_vel` :**
    - Si `final_vel` est moyennée sur tous les `T=75/85` tokens, les 67–77 tokens de contexte (vite stationnaires) diluent **~90 %** du signal sur les `Q=8` requêtes, qui peuvent osciller/dériver librement à `K=24, 40`.
    - `k_max = 7` vs `K_eval = 40` (ratio $\sim 6\times$) : un rayon spectral local de `1.03` autour du point fixe est invisible sur 2 pas (`K-1 → K`), mais amplifie l’erreur de $1.03^{33} \approx 2.65\times$ à `K=40` (sur $S^{63}$ la norme n’explose pas, mais la trajectoire tourne hors du bassin).
- **`[MEDIUM]` `grad_iters = 3` sur `M1` & `M3` :**
    - À `B=128, T=85, d=320, 2L`, la BPTT complète sur `k=10` pèse **< 1.5 Go sur un A100 (40/80 Go)**. Tronquer à `grad_iters=3` dès le step 0 empêche le gradient de traverser une chaîne de longueur 5 (et coupe 80 % des gradients vers les embeddings de `M1` sans `x_0` skip). Si `O(1)` est revendiqué scientifiquement, prévoir au moins `grad_iters >= 4` ou un warm-up BPTT complet sur les phases 1–2.

---

### 3. Équité `M0..M3` (biais cachés)

- **`[CRITICAL]` `x_0 skip` absent sur `M1` (`use_value_residual=False`) vs présent sur `M2/M3` :**
    - Dans un modèle bouclé (`M1`), sans injection de `x_0` ($h_{k+1} = f(h_k)$ au lieu de $f(h_k, x_0)$), **aucun point fixe non trivial dépendant du graphe n’existe mathématiquement** : les représentations des arêtes dérivent à `K=24, 40` et `emb(ids)` ne reçoit aucun gradient dès que `warm = k - grad_iters > 0`.
    - Sans `x_0 skip` (ou `use_value_residual` ancré sur `v0`) sur `M1`, la comparaison `M3 vs M1` est scientifiquement invalide.
- **`[HIGH]` `use_conv=True` uniquement sur `M2/M3` :**
    - Vos enregistrements font exactement **3 tokens** `(u, v, REC_SEP)` (Task 1) et **4 tokens** `(u, next_u, delta, REC_SEP)` (Task 2).
    - Un `ShortConv` (`k=4`) fusionne gratuitement tout l’enregistrement en 1 token dès la couche 0, alors que `M0/M1` doivent dépenser une couche d’attention entière pour assembler `(u, v)` / `(u, next_u, delta)`. Sur un modèle `2L` partagées ou `6L` fixe, c’est un avantage structurel massif sans lien avec $S^{63}$.
- **`[MEDIUM]` Norm inflation dans `_rel_vel_sq` sur `M1` :**
    - Les deux vitesses ont bien la même échelle adimensionnelle $2(1-\cos\theta) \in [0, 4]$ à norme constante. Mais en Pre-Norm euclidien (`M1`), $\|x_k\|$ croît naturellement avec $k$, faisant décroître `_rel_vel_sq` en $O(1/k^2)$ **sans convergence réelle** (faux arrêt dans `forward_adaptive`).
- **`[MEDIUM]` Optimiseur (`AdamW`, `lr=2e-3`) :**
    - `AdamW` partout est équitable (mieux que `Muon` asymétrique), mais vérifiez : **`grad_clip=1.0`** obligatoire (boucles à `lr=2e-3` instables sinon) et **`wd=0.0`** sur tous les paramètres 1D (normes, biais, `lam_0`, `dt_step`).

---

### 4. Liste stricte des correctifs indispensables avant A100

1. **Supprimer le shortcut OOD (Tâches 1 & 2) :** augmenter `N` pour garantir au moins **2 composantes équilibrées de profondeur `d_OOD`** vers 2 puits/racines distincts (ex. Task 1 : `N=36`, 4 puits, `d_OOD ∈ {7, 10, 14, 16}` avec 2 chaînes de longueur `d` ; Task 2 : `N=35`, 3 racines, `d_OOD ∈ {7, 10, 14, 16}` avec 2 chaînes de longueur `d`), en répartissant les `Q=8` requêtes entre les 2 chaînes.
2. **Rendre `M1` équitable (et non dégénéré) :** ajouter le même `x_0` skip (`+ lam_0 * x0` projeté/scalé) à `M1` (et `M0`, ou réactiver `use_value_residual=True` sur `v0`). Pour `use_conv`, soit le mettre aussi sur `M0/M1`, soit ajouter une ablation `M3(use_conv=False)`.
3. **Corriger `k_iters` et `final_vel` :** lier `k_iters` au curriculum (`d∈[1,2] → k∈[3,6]`, `d∈[1..4] → k∈[5,8]`, `d∈[1..5] → k∈[6,10]`, jamais `k_min < d_max`). Calculer `final_vel` explicitement sur `query_pos` (`0.5*vel(K-1, q) + 0.5*vel(K, q) + 0.1*vel(K, all)`).
4. **Sécuriser FP32 / Triton / `grad_clip` :** forcer l’état sphérique `st`, `x0` et `gnomonic_klein_step` en `FP32` ; ajouter `clip_grad_norm_(1.0)` et `wd=0.0` sur params 1D ; exécuter un test unitaire `use_triton=True` vs PyTorch pur (fwd+bwd) à `T=75` et `T=85` (nouveaux `T` après fix #1).
5. **Corriger `forward_adaptive` :** calibrer `eps_halt` au quantile `p90` (non `p50`) de `vel(k=k_train_max)` sur ID, agréger par `max` sur les `Q=8` requêtes, et éviter le ré-indexage dynamique `st[active_idx]` sous Triton (ou vérifier `x0_active` + désactiver autotune dynamique en eval).
