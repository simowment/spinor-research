# Re-audit adversarial indépendant (v2) — `ActiveGeodesicField` (`N0`/`N1`)

Périmètre relu ligne par ligne (lecture seule sur code, données et JSON ; seul ce rapport est écrit) :
- `oracle/active_geodesic_field.py` (443 L)
- `oracle/test_active_geodesic_field.py` (233 L)
- `oracle/bench_active_geodesic_n1.py` (1052 L)
- `experiments/research/results/bench_active_geodesic_n1.json` (661 L)

Référence : `reviews/active_geodesic_n1_audit.md`.

## Verdict global : **`PARTIAL`**

| Volet | Verdict | Résumé |
|---|---|---|
| 1. Statique, tests & JSON | **`PASS`** | `ruff` ok, `0` erreur `mypy --strict` sur les 3 fichiers cibles, `6/6 pytest`, JSON strict ok. |
| 2. Math cœur (`GeodesicLaplaceHead`) | **`PASS`** | Laplace-Newton softmax rang 1 + Fisher `c_t` + *Fixed-Share* borné corrects ; `Noisy TV` i.i.d. sur tous les pas `0..47` (`max_delta = 0.00306` sur 20 graines), `EVOI == 0`, `Sigma` strictement PD. |
| 3. Régime 1 (équité & `P5/P6`) | **`PARTIAL`** | Hardcode `0.5` supprimé, `select_action` branché, `0` faux reset `B7` sur `Noisy TV`. Mais `st85` à égalité avec `EntropyCuriosity` (`17.3` vs `17.7`), `tv_exp = 0.817`, `tv_cl = 0.000` sur politique gelée, `ask = 0.00` après 80 pas vs `0.58` à 10 obs/cluster. |
| 4. Régime 2 (`O(1)` Tree Search) | **`PASS`** | Zéro pré-mémorisation de `goal`/jalon ; `EVOI > 0` sépare réellement `O1_EVOI_TreeSearch` (`+1.12` / `fin5 +1.50`) de `BestFirst_NoEVOI` (`-0.17`). `seed=2` rate `goal` par verrouillage prématuré sur le piège `+0.5` à `ep=8`. |
| 5. Régime 3 (`AGF_ReducibleIG`) | **`FAIL`** *(attribution)* | Plages disjointes, bruit *in-vocab*, `||u_mean|| = 1.0` et iso-mural tous **corrigés**. **Mais** `ref_model` seul (entraîné sur `FineWeb-2 FR` propre i.i.d. à `val`) bat déjà `AGF_ReducibleIG` (`4.0802` vs `4.1317`), **`-L_ref` seul obtient `4.0006`** (`-0.1311 bpc` vs `AGF_ReducibleIG`, bruit `3.96×` plus bas), `L_theta` dégrade `+0.114`, `sigma2` dégrade `+0.017` et `update_online` est sans effet (`NoUpdate == Update`). |

---

## 1. Vérifications statiques, unitaires et JSON

- `uv run ruff check oracle/active_geodesic_field.py oracle/test_active_geodesic_field.py oracle/bench_active_geodesic_n1.py` → **`All checks passed!`**
- `uv run ruff format --check` (mêmes 3 fichiers) → **`3 files already formatted`**
- `uv run --project oracle --with mypy mypy --strict --explicit-package-bases oracle/active_geodesic_field.py oracle/test_active_geodesic_field.py oracle/bench_active_geodesic_n1.py` → **`0` erreur** dans les 3 fichiers cibles (`30` erreurs au total, toutes dans 6 fichiers importés : `householder_wy.py`, `looped_spinor_wy.py`, `sl2c_spinor.py`, `lie_w1_lm.py`, `unified_od_lm.py`, `active_od_agent.py`).
- `uv run --project oracle --with pytest pytest -v oracle/test_active_geodesic_field.py` → **`6 passed in 2.39s`**.
- Contrôle JSON strict (`parse_constant` rejetant `NaN`/`Inf`) sur `experiments/research/results/bench_active_geodesic_n1.json` → **`STRICT_JSON_OK seeds= [0, 1, 2] elapsed_s= 47.392`**.
- **`MINOR`** : `bench_active_geodesic_n1.py` importe `Any` (toléré par `mypy --strict` mais contraire à la préférence `AGENTS.md` zéro `Any`) et importe le helper privé `_slice_state` depuis `active_geodesic_field.py`.

---

## 2. Mathématiques cœur (`GeodesicLaplaceHead`) — **`PASS`**

- **Pas Laplace-Newton Multinomial Softmax rang 1 (`active_geodesic_field.py:235-244`)** : exact pour la linéarisation autour de `W_mean` : $(I_V + \eta s H_\mu) a = \eta (y - p_{\text{cur}})$, $W^+ = W + a v^T$ avec $v = \Sigma \phi$, $s = \phi^T \Sigma \phi$, $H_\mu = \operatorname{diag}(p_{\text{cur}}) - p_{\text{cur}} p_{\text{cur}}^T$.
- **Courbure de Fisher exacte `c_t` (`:245-248`)** : quand `r_obs is None`, $c_t = \eta (1 - \|p_{\text{post}}\|_2^2)/(V-1)$ égale la valeur propre non nulle moyenne de $\eta H_{\text{post}}$ (rang $\le V-1$), puis `r_eff = 1 / max(c_t, 1e-6)` alimente la mise à jour Joseph symétrisée (`:252-255`). Quand `r_obs` est fourni, Joseph suit exactement `r_obs` (`test_joseph_covariance_matches_exact_ridge_inverse` vérifie `< 1e-5` et `min_eig > 0`).
- **Rupture `B7` *Fixed-Share* bornée (`:218-233`)** : `delta = d_raw * prec_conf * sharp` (`prec_conf = 1/(1 + sigma2/sig_prior)`, `sharp = max(0, 1 - H_tot/log V)^2`), puis inflation rang 1 PSD vers `1/lam_0` pondérée par `min(1, q_shift * delta) * gap`. Sur `Noisy TV`, `H_tot ≈ log V` annule `sharp` ; sur une loi apprise nette et confiante, un basculement déclenche `delta > 0` (`test_b7_local_shift_adapts_fast_with_near_zero_orthogonal_bwt` passe en `<= 3` pas, `|BWT| < 0.01`).
- **Test `Noisy TV` i.i.d. uniforme (`test_active_geodesic_field.py:42-77`)** : vérifie **tous les pas `0..47`** (aucun slicing `deltas[v_out:]`). Mesure directe (Python via `uv run --project oracle python`) :
  - Graine exacte du test (`seed=7`, `48` pas) : `max_delta_all48 = 0.00082`, `first8 = [0.0, 0.00012, 8e-5, 5e-5, 8e-5, 0.0, 0.0, 0.00082]`, `min_eig(Sigma) = 0.155706`.
  - Balayage `20` graines (`960` pas i.i.d. uniformes) : `max_delta = 0.00306`, **`0/960` pas `> 0.05`**, `max_eu = -1.3943`, **`max_evoi = 0.00000`**, **`min_eig(Sigma) = 0.143537 > 0`** (strictement PD).
- **`MINOR`** : le test `Noisy TV` n'asserte pas directement `min_eig(Sigma) > 0` sur le chemin `q_shift > 0` (vérifié empiriquement ci-dessus) ; il vérifie bien `EVOI == 0.0` et `max_eu_tv < 0.3`. Le test `fork_rollout_multi` snapshotte désormais `s_mat` et `conv_q/k/v` (`:137-159`).

---

## 3. Régime 1 — équité & réserves exactes — **`PARTIAL`**

Points corrigés depuis v1 :
- **Zéro hardcode `0.5` sur la causalité** : `_eval_causal_orientation` (`:222-279`) exécute un vrai témoin passif observationnel sur la même bijection symétrique (`passive = 0.5833 ± 0.1443` vs `active = 1.0000 ± 0.0000`). *(Réserve mineure : instancie toujours deux paires `GeodesicLaplaceHead` neuves hors de `ActiveGeodesicField`.)*
- **`P5/P6` branché strictement sur `agent.select_action`** (`:147, 174, 198`), zéro court-circuit. *(Réserve mineure : le cas ambigu `a_ask` construit encore une mixture oracle `pk_mix = stack(pa, pb)` de deux prédictions held-out.)*
- **Boucle de faux resets `B7` éliminée** : `0/57` visites `Noisy TV` avec `delta > 0.05` sur chacune des 3 graines (`max_tv_delta = 0.00096 / 0.00093 / 0.00042`, contre `14/25 = 56 %` en v1).
- **Séparation exploration pure (Phase A) / exploitation (Phase B)** : `BALD` pur en Phase A sans mélange `eu_best`.

Réserves exactes à ne pas masquer :
- **Vitesse d'exploration (`st85`)** : `ActiveGeodesicField = 17.3 ± 1.5` (`3.63x`) vs `EntropyCuriosity = 17.7 ± 2.3` (`3.57x`) — égalité statistique (loin devant `PassiveRandom 63.0 ± 18.0` et `LossGreedy 57.3 ± 25.4`).
- **`tv_exp = 0.8167` vs `tv_cl = 0.000`** : en Phase A (`BALD` pur), `AGF` passe **`81.7 %`** des pas `40..79` sur `Noisy TV` (vs `EntropyCuriosity 96.7 %`, `PassiveRandom 75.0 %`). En Phase B, `tv_cl = 0.000` (vs `1.000` pour `EntropyCuriosity`) valide bien que `EVOI == 0` détourne la politique du `Noisy TV` convergé, **mais** la boucle `n_cl = 40` (`:345-363`) ré-évalue 40 fois l'`argmax` sur la même postérieure **gelée** (sans mise à jour ni rétroaction environnementale).
- **`ask` après 80 pas d'exploration vs `p5p6_mastered`** :
  - Après 80 pas (`57/80` absorbés par `Noisy TV`), les clusters structurés restent sous-confiants : **`ask = 0.00`**, `u_p5p6 = 0.00`, `evoi_ask = 0.0`, `score_ask = -0.3 < 0.0 -> a_abstain` (`b7 = 3.0`, `bwt = 0.0`).
  - Dans `p5p6_mastered` (`10` obs/cluster via `select_action`) : `ood = 1.00`, **`ask = 0.5833 ± 0.1443`**, **`u_p5p6 = +0.8983 ± 0.0491`**, `b7 = 4.0`, `bwt = 0.0`. Sur `seed=0`, 3/4 paires dépassent le coût `0.3` (`evoi = 0.536, 0.575, 0.412`), et la paire `(2, 3)` reste à `evoi = 0.261 < 0.3` (`max_pa = 0.707`, juste sous la bascule VNM `0.7143`).

---

## 4. Régime 2 — `O(1)` Tree Search & diagnostic `goal = 0.67` — **`PASS`**

- **Zéro pré-mémorisation de `goal` ou jalon `+0.3`** (`:503-511`) : seules `trap_first (+0.5)` et `tv_first` (bruit `2,4,5`) reçoivent `6` mises à jour initiales.
- **`EVOI > 0` est bien le facteur causal** séparant `O1_EVOI_TreeSearch` de `BestFirst_NoEVOI` :
  - Prévision `d=1` à `ep=0` (`seed=0`) : `eu = [0.0, 0.0, 0.289, 0.0, 0.0]`, **`evoi = [0.109, 0.100, 0.001, 0.0, 0.110]`**, `sc = [1.088, 1.003, 0.295, 0.0, 1.102]`. `EVOI` évite strictement `trap=3` et `tv=4` et explore `{1, 2, 5}`.
  - Résultats (3 graines) : `O1_EVOI_TreeSearch` `goal=0.67, mean=+1.12, fin5=+1.50` vs `BestFirst_NoEVOI` `goal=0.00, mean=-0.17, fin5=-0.17`, `BestFirst_Entropy` `goal=0.00, mean=-0.50, fin5=-0.50`, `Greedy_H1` `goal=0.00, mean=+0.50, fin5=+0.50`, `UniformRandomSearch` `goal=1.00, ep1=16.7, mean=-0.18, fin5=-0.37`.
- **Trace exacte par graine (`O1_EVOI_TreeSearch`) et cause du `goal = 0.67`** :
  - `seed=0` (`goal=(2,5,2)`): trouve `(2,5,2)` à `ep=8` (`evoi=0.041`), exploite `ep=9..25` (`mean=+1.300, fin5=+2.000`).
  - `seed=1` (`goal=(2,1,2)`): trouve `(2,1,1)` (bon préfixe `[2,1]`) dès **`ep=1`** (`evoi=0.166`), explore `5,1`, exploite `ep=4..25` (`mean=+1.800, fin5=+2.000`).
  - **`seed=2` (`goal=(2,5,3)`, la graine ratée, `mean=+0.260, fin5=+0.500`)** : explore `5,2,1,1,5` (`ep=1..5`), heurte `trap=(3,5,5)` (`+0.5`) à `ep=6`, tente `5` à `ep=7` ; dès `ep=8`, la décroissance de `EVOI` sur les branches `{1,2,5}` (mises à jour `-0.5` + généralisation RFF) passe sous `eu(trap) = 0.276` (`evoi=0.002`), d'où un **verrouillage prématuré sur `(3,3,3)`** (`+0.5`) de `ep=8` à `ep=25`.
- **Autres réserves factuelles** :
  - `UniformRandomSearch` bat `O1_EVOI_TreeSearch` en `goal_found_rate` (`1.00` vs `0.67`), mais ne sait pas exploiter (`fin5=-0.37` vs `+1.50`).
  - Par hasard sur 3 graines, les 3 ont tiré `goal[0]=2, trap=3, tv=4`.
  - Sur `seed=1,2`, `BestFirst_NoEVOI` obtient `-0.50` (et non `+0.50`) car il choisit `(1,3,3)` (`best_eu=0.277/0.275`, le jeton feuille `3` imitant `trap_first=3` dans l'état RFF alors que `_env_outcome` teste `seq[0] == trap_first`).
  - Mémoire `O(1)` (`2880 B` à `t=0` et `t=40`) vs KV-cache `O(L)` (`393 216 / 1 572 864 / 12 582 912 B` à `1K/4K/32K`) : exact.

---

## 5. Régime 3 — Disjonction, bruit *in-vocab* et ablation `RHO-Loss` — **`FAIL`** *(attribution)*

### Correctifs validés
- **Disjonction stricte des tranches** de `data/train_multidomain/general_fr.txt` (`600 011 396` octets, vraie prose `FineWeb-2 FR`) :
  - `train=[355 000 000, 356 000 000]`, écart `1 000 000 B`, `ref=[357 000 000, 357 200 000]`, écart `800 000 B`, `val=[358 000 000, 358 050 000]`.
  - Chevauchement exact de fenêtres 33 octets : `tr&rf=0, tr&va=0, rf&va=0`. Boilerplate absent de `ref` et `val` (`[(False, False)] * 3`).
- **Bruit *in-vocab* authentique** : fraction d'octets `>= 128` égale à `0.0640` (`train`), `0.0671` (`ref`), `0.0669` (`val`), **`0.0685`** (`noise_invocab`, `TV_vs_tr = 0.0467` vs `clean_fr 0.0508`). *(Mineur : `boilerplate` reste ASCII pur `0.0000`, `TV_vs_tr = 0.2655`.)*
- **Normalisation sphérique** : `||u_mean||` `min = max = 1.000000` sur les 3 classes (`clean_fr`, `boilerplate`, `noise_invocab`).
- **Iso-temps mural** : `AGF_ReducibleIG` `2.2685s` (`ref_train_s = 0.3389s` inclus) vs `PassiveUniform_IsoWall` `2.2715s` (`195.7` pas).

### Fuite / confusion critique : ablation `-L_ref` seul vs `L_theta - L_ref` (3 graines)

`ref_model` est entraîné `24` pas (`192` fenêtres) sur **`FineWeb-2 FR` 100 % propre**, issu de la **même distribution que `val`** (`[357M, 357.2M]`). Mesure directe (reproduisible via l'ablation ci-dessous) :

| Bras (3 graines, `60` pas sauf `IsoWall`) | `val_bpc` (`± std`) | Graines `[0, 1, 2]` | `clean / boil / noise` |
|---|---|---|---|
| **`ref_model` seul** (`24` pas sur `ref_wins`, `0.34s`) | **`4.0802`** | `[4.085, 4.054, 4.102]` | `1.00 / 0.00 / 0.00` |
| `PassiveUniform` (`60` pas) | `4.3584 ± 0.1025` | `[4.253, 4.458, 4.363]` | `0.283 / 0.326 / 0.390` |
| `PassiveUniform_IsoWall` (`195.7` pas, `2.27s`) | `4.2428 ± 0.0458` | *(JSON)* | `0.294 / 0.314 / 0.392` |
| `AGF_BALD_own` (sans `ref_model`) | `4.4101 ± 0.0510` | *(JSON)* | `0.311 / 0.192 / 0.497` |
| **`RefOnly_NegLref`** (`-L_ref` seul, **0 `L_theta`, 0 `sigma2`**) | **`4.0006 ± 0.1118`** | `[3.889, 4.113, 4.000]` | **`0.850 / 0.103 / 0.047`** |
| `RefOnly_NegLref_Sigma2` (`(max L_ref - L_ref)·sigma2`) | `3.9991 ± 0.1055` | `[3.896, 4.106, 3.995]` | `0.843 / 0.106 / 0.051` |
| `Reducible_NoSigma2` (`max(0, L_theta - L_ref)`, **0 `sigma2`**) | `4.1147 ± 0.0587` | `[4.048, 4.159, 4.137]` | `0.697 / 0.124 / 0.179` |
| `Reducible_Sigma2_NoUpdate` (tête gelée, 0 `update_online`) | `4.1317 ± 0.0521` | `[4.072, 4.169, 4.154]` | `0.701 / 0.113 / 0.186` |
| `AGF_ReducibleIG` (v2 complet) | `4.1317 ± 0.0521` | `[4.072, 4.169, 4.154]` | `0.701 / 0.113 / 0.186` |
| `OracleCleanOnly` | `3.9609 ± 0.1135` | `[3.833, 4.002, 4.048]` | `1.000 / 0.000 / 0.000` |

Décomposition par classe de `AGF_ReducibleIG` (`seed=0`) :

| Classe | `l_mod` | `l_ref` | `l_mod - l_ref` | `red` clampé | `sigma2` | `||u_mean||` | `score` |
|---|---|---|---|---|---|---|---|
| `clean_fr` | `2.9890` | **`2.8513`** | `+0.1378` | `0.1909` | `1.3792` | `1.00000` | `0.3274` |
| `boilerplate` | `2.8526` | `3.3818` | `-0.5291` | `0.0399` | `1.3658` | `1.00000` | `0.0731` |
| `noise_invocab` | `3.5088` | `3.5717` | `-0.0629` | `0.0385` | **`1.3927`** | `1.00000` | `0.0709` |

**Verdict causal Régime 3** :
1. **100 %+ du gain de `-0.1111 bpc` face à `PassiveUniform_IsoWall` provient du `ref_model` propre i.i.d. à `val`**, qui atteint à lui seul **`4.0802 bpc`** (`-0.0515` **meilleur** que `AGF_ReducibleIG` en `0.34s`).
2. **Enlever `L_theta` (`-L_ref` seul) gagne `-0.1311 bpc`** (`4.1317 → 4.0006`), divise le bruit par **`3.96×`** (`0.186 → 0.047`), et égale presque `OracleCleanOnly` (`3.9609`). Soustraire `L_ref` à `L_theta` dégrade donc le filtre dans ce protocole (`+0.1141 bpc` de `RefOnly_NegLref` à `Reducible_NoSigma2`).
3. **La tête géodésique `sigma2` n'apporte aucun gain** : la retirer (`Reducible_NoSigma2`) **améliore** `val_bpc` (`4.1317 → 4.1147`, `-0.0170 bpc`) et baisse le bruit (`0.186 → 0.179`) ; `sigma2` est quasi plat et légèrement **maximum sur `noise_invocab`** (`1.3927 > 1.3792`) ; et `update_online` avec `V=256, r_obs=None` (`c_t ≈ 1/256 ⇒ r_eff ≈ 256`) produit exactement les mêmes résultats qu'une tête gelée (`NoUpdate == Update`).
4. **Nuance réelle** : `L_theta - L_ref` réprime fortement le `boilerplate` appris (`-0.5291`), mais sur ce banc où `ref_model` est 100 % propre i.i.d. à `val`, `-L_ref` seul fait aussi bien voire mieux (`boil = 0.103` vs `0.113`). Pour prouver un vrai gain de `L_theta - L_ref` (RHO-Loss), il faudrait soit un `ref_model` **également exposé au boilerplate / déjà convergent sur une sous-distribution distincte**, soit comparer explicitement à `RefOnly_NegLref` et à `ref_model` seul (un résultat `bpc` pire que `ref_model` seul ne prouve pas un gain net en données).

---

## 6. Recommandations prioritaires

1. **`CRITICAL` — Régime 3** : ajouter **`ref_model` seul** et **`RefOnly_NegLref` (`-L_ref`)** comme témoins obligatoires, et retirer l'affirmation que `AGF_ReducibleIG` (ou `sigma2`) crée le gain de `-0.111 bpc`. Tester `L_theta - L_ref` là où `-L_ref` seul échoue (ex. `ref_model` entraîné sur un mélange incluant le boilerplate ou sur une époque antérieure / shard moins propre, où `L_theta` doit distinguer le *déjà appris* du *bruit*) — ou calibrer `r_obs` / la tête épistémique pour que `update_online` à `V=256` réduise réellement `sigma2` sur le vu.
2. **`MEDIUM` — Régime 1 & 2** : rendre Phase B (`tv_cl`) véritablement dynamique (mises à jour en boucle fermée au lieu d'un `argmax` répété sur postérieure gelée) ; reporter explicitement `ask = 0.00` après 80 pas vs `0.58` maîtrisé et `st85` à égalité avec `EntropyCuriosity` ; élargir Régime 2 à ≥ 10 graines (les 3 graines actuelles ont toutes tiré `goal[0]=2`) et diagnostiquer la décroissance prématurée d'`EVOI` sur `seed=2`.
3. **`MINOR`** : ajouter une assertion `min_eig(Sigma) > 0` dans le test `Noisy TV` (`q_shift > 0`), éliminer `Any` et l'import privé `_slice_state` dans `bench_active_geodesic_n1.py`.
