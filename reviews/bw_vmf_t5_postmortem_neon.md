### 1. Validité et pièges de `log(max(C_tot, 1)) + tau * b_null`

L’invariance tient **en espérance pour les puits** (`s_q ~ 0`), car `sum_m (c_m / C_tot) = 1` (à la queue extrême `max_m s_q ~ sigma*sqrt(2 log N_occ)` près si `tau` est grand). **Mais pas de repas gratuit** : le terme `-log(C_tot)` n’est pas éliminé, il est transféré du puits vers le **match rare**.

- **Piège 1 — Prose `T=4096` (cécité aux faits rares) :** la marge match-vs-null devient `tau*(s* - b_null) - log(C_tot / c_{m*})`. Sur CLRS (`c_m=1, N=36`), la pénalité vaut `-3.58` (absorbable si `tau >= 8..10`). En prose (`M=64`), un fait unique (`c_{m*}=1`) paie `-4.16` si `C_tot=64`, et jusqu’à **`-8.32` si `c_m` cumule les comptes bruts (`C_tot ~ 4096`, Zipf)** : même avec 2 slots (`c_1=500, c_2=1`), le slot rare disparaît sous `a_null` dès que `tau*(s* - b_null) < log(C_tot / c_{m*})`. En prose, il faut donc garantir `C_tot` borné (EMA/décroissance) et `tau` suffisant.
- **Piège 2 — `b_null ∈ (0,1)` et init `0.15..0.25` :** avec cette normalisation, `b_null > 0` impose `a_null(puits) = sigmoid(tau*b_null) > 0.5` en permanence. À `b_null_init = 0.25` (`tau ~ 10`), `a_null(t=0) = 0.92` étouffe le gradient Q/K (`∝ 1 - a_null`) et **risque de recréer le blocage `d=0` de `T4 s=1`**. De plus, `sigmoid` freine ×13 la montée près de `0.08` (`σ'=0.074`) et interdit une tête « toujours en lecture » (`b_null < 0`) en prose.
- **Recommandation :** `b_null` **non borné** (scalaire libre, sans sigmoïde), init **`0.0`** (`a_null(t=0) = 0.5`, gradient maximal `a(1-a) = 0.25`).

### 2. Deuxième cause du spike `step 2000 -> 2500` (hors `C_tot`)

À `step 2000`, `log(24/16) = +0.405` est inférieur à `log(16/8) = +0.693` (survécu par `4/4` graines), et `s=2` (`b_null=0.156`) échoue alors que `s=3` (`0.176`) survit.

**Cause alternative : marge Q/K trop faible + cumul d’erreur en profondeur (`d: 3 -> 4..6`).** Freiné par `σ'=0.074`, `T5` résout `d<=3` avec des clés peu orthogonales (`s_distracteur ~ 0.15..0.30 > b_null`, fuite même à `C_tot` fixe), alors que `T4` (`b_null=0.65`) impose dès `d=1` une géométrie haute marge qui généralise à `d=4..6`.

**Pour trancher (0 ré-entraînement, checkpoints `T5 s=1,2` à `step 2000`) :**

1. Grille 2×2 en éval : `(N=24, d=3)` vs `(N=16, d=4..6)`. Chute sur `(24, 3)` seul → `C_tot` ; sur `(16, 4..6)` seul → profondeur/marge.
2. Mesurer `max_distracteur s_q` vs `b_null` et comparer l’override inférence `+log(C_tot)` vs `b_null = 0.35`.
