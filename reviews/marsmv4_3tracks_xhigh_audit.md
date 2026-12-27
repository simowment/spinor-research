# Audit indépendant (`mars-xhigh-audit`) — 3 pistes `evaccorp/MarsMV4`

Lecture seule intégrale sur le code et les résultats (aucun fichier source modifié).

## Verdicts par piste

| Piste | Fichiers | Verdict | Motif principal |
|---|---|---|---|
| **1. Cayley–Möbius LLG** ($S^2, S^{d_s-1}$) | `oracle/cayley_mobius_llg.py`, `test_cayley_mobius_llg.py`, `bench_mars_llg_n1.py`, `bench_mars_llg_n1.json` | **`FAIL`** *(en l'état pour comparaison loyale `N1`)* / math de base `PASS_WITH_CAVEATS` | Biais de scaling massif sur `B2_llg_s2` (`lam_0 * x0` **`11.5×`** plus fort relativement à `v` que `B0/B1/B3`) ; absence du facteur `1/sqrt(d_s/4)` (`B1` a `||dx||` **`2.28×`** plus grand que `B0`) ; **amplification radiale exponentielle** FP32 de `mobius_gilbert_step` dans $\cos(s, B) < 0$ (explique `drift_K40 = 2.78e-3` et `inf` sous champ antiparallèle). |
| **2. Attention sphérique DM & V-Cycle causal** | `oracle/sphere_vcycle_dm.py`, `test_sphere_vcycle_dm.py`, `bench_mars_vcycle_n1.py`, `bench_mars_vcycle_n1.json` | **`PASS_WITH_CAVEATS`** | Causalité **100 % exacte** (`0.0` fwd ET bwd, intra-bloc et `T=45` non multiple de `B`), `V4_sym_sphere_fp` **réel sans bug ni fuite** (`235,064` params, le plus petit). Réserves : `seeds=[0]` unique, 4 confondeurs architecturaux entre `V4` et `V0` (pas de `RoPE`, `tau` appris jusqu'à `22.63` vs `4.90` fixe, `hd=32` vs `24`, `c_proj` non nul), effondrement `K=40` (`0.159`, `r(d,K)=-0.202`). |
| **3. `MP-2S` + `WSD 1-sqrt`** | `reviews/marsmv4_mp2s_audit.md`, `oracle/mp2s_optimizer.py`, `test_mp2s_optimizer.py`, `bench_mars_mp2s_n1.py`, `bench_mars_mp2s_n1.json` | **`PASS_WITH_CAVEATS`** | Port PyTorch fidèle à `src/mp2s_optimizer.h` (`mat_lr_mult=1.0`, `rms_mult=0.20` en `N1`, pas `1.50`). Le gain `M3` (`+0.0814` ID) n'est **pas** un biais de LR gonflé (`MP-2S` produit **`0.30×–0.60×`** le RMS($\Delta W$) d'`AdamW` à `lr` égal), mais `d>=1` reste au hasard, il manque un bras `muon_wsd` (`use_precond=False`), et `shortcuts` est absent du JSON. |

---

## 1. Vérifications statiques, tests & parité JSON/board

| Contrôle | Commande exécutée | Résultat |
|---|---|---|
| `git status -s` | `git status -s` | Seuls les fichiers hors-périmètre préexistants du dépôt (`M .gitignore RESEARCH_LOG.md docs/ROADMAP.md oracle/sl2c_spinor.py`) sont modifiés ; aucun fichier existant cassé par les 3 pistes. |
| `ruff check` & `format --check` | `uv run ruff check ... && uv run ruff format --check ...` (9 fichiers Python) | **`PASS`** (`All checks passed!`, `9 files already formatted`). |
| `mypy --strict` (9 fichiers) | `uv run mypy --strict --python-executable oracle/.venv/bin/python --explicit-package-bases --follow-imports=silent <9 fichiers>` | **`11` erreurs dans 2 fichiers de test** (`test_cayley_mobius_llg.py`, `test_mp2s_optimizer.py`) : stubs `pytest` absents de `oracle/.venv` (`import-not-found`, `untyped-decorator`). **7/7 autres fichiers : `0` erreur** (`Success: no issues found in 7 source files`). |
| `grep` `Any` / `# type: ignore` | `grep -rnE "\bAny\b|type:\s*ignore" <9 fichiers>` | **`NONE FOUND`** (`0` occurrence). |
| Tests `N0` nouveaux | `uv run --project oracle --with pytest pytest -q oracle/test_cayley_mobius_llg.py oracle/test_sphere_vcycle_dm.py oracle/test_mp2s_optimizer.py` | **`50 passed in 2.25s`**. |
| Tests hérités `coremind/` | `uv run pytest -q tests/` | **`38 passed in 10.72s`**. |
| JSON strict (`NaN`/`Inf`) | `exp_harness.verify_strict_json(...)` sur les 3 JSON | **`PASS`** (`0` `NaN`/`Infinity`). |
| Vérité-terrain des prompts & agrégats | Re-résolution indépendante du graphe encodé dans chaque `good_example`/`bad_example` + recalcul `acc_id`, `acc_ood`, `mean`, `std` | **`PASS`** sur les 3 JSON (tous les exemples et toutes les moyennes/écarts-types concordent à `< 1e-3`). |
| Longueurs de bancs vs briefs | `wc -l oracle/bench_mars_*_n1.py` | `llg`: `176` (`< 180` OK) ; `vcycle`: **`324`** (brief demandait `< 180`) ; `mp2s`: **`261`** (brief demandait `< 120`). |

---

## 2. Constats classés par sévérité

### `High`

#### H1 — [Piste 1] Instabilité radiale exponentielle FP32 dans `mobius_gilbert_step` (`drift_K40 = 2.78e-3` et divergence vers `inf`)
- **Preuve** : [cayley_mobius_llg.py](../oracle/cayley_mobius_llg.py#L46-L70) n'applique aucune renormalisation finale (contrairement à `gnomonic_klein_step`). Sur le rayon $r = \|s\|$, l'application de Möbius colinéaire à $\hat{B}$ se réduit à $f(r) = \frac{r + a}{1 + a r}$ avec $a = \frac{2 p_0 \rho}{p_0^2 + \rho^2} \in (0, 1)$ ($\rho = \|p\|$). Sa dérivée radiale vaut $f'(\pm 1) = \frac{1 \mp a}{1 \pm a}$ :
  - **En $s = +\hat{B}$** (point attractif) : contracte l'erreur radiale.
  - **En $s = -\hat{B}$** (point répulsif) : **amplifie exponentiellement** l'erreur d'arrondi FP32 (`gamma=0.4, ||B||=50` $\implies a = 0.381027$, vérifié numériquement : `f'(+1) = 0.448197` vs théorie `0.448198`, `f'(-1) = 2.231160` vs théorie `2.231159`).
- **Pourquoi `B2_llg_s2` dérive à `2.78e-3` / `2.08e-4` alors que `B1`/`B3` restent `< 2e-6`** :
  - Dans $S^2$ ($d_s=3$), `E[|cos(s, B)|] = 0.4951` et `P(cos < -0.5) = 0.2456`, contre `0.1428` et `0.0014` sur $S^{31}$ ($d_s=32$, **175× plus rare**).
  - Mesure directe sur 160 ticks FP32 (`B ~ N(0, 1)`, $d_s=3$) : `mean_err = 6.890e-7`, `max_err = 2.291e-4` (conforme à la queue lourde `2.08e-4` / `2.78e-3` observée sur `B2_llg_s2`).
  - Isolé à `||B||=50`, 160 ticks : $d_s=3$ `prec_only = 2.265e-6` vs `mob_only = 1.233e-4` ; $d_s=32$ `prec_only = 2.921e-6` vs `mob_only = 2.980e-7`.
  - **Cas critique antiparallèle (`B = -2 s` + bruit `1e-3`, 160 ticks FP32)** : **$d_s=3$ explose à `inf` et $d_s=32$ explose à `4.066e+06`**.
  - De plus, appelé directement avec `gamma=4.0`, `||B||=100`, `s=-B_hat`, `den = 0` produit `[inf, nan, nan]`.
- **Correction minimale** : renormaliser `F.normalize(num / den, p=2.0, dim=-1, eps=1e-12)` (ou `(num / den)` en FP64 suivi de `F.normalize`) et valider `0 <= gamma < 4` si exposition directe.

#### H2 — [Piste 1] Biais de scaling `lam_0` et `dt` entre `B0_gk_fp`, `B1_llg_s31`, `B2_llg_s2` et `B3_mobius_only`
- **Preuve** :
  - `gnomonic_klein_step` ([unified_od_lm.py](../oracle/unified_od_lm.py#L45)) divise `dt` par $\sqrt{d_s/4}$ (`0.5 / sqrt(8) = 0.1768` à $d_s=32$). `LLGUnifiedBlock._step` ([cayley_mobius_llg.py](../oracle/cayley_mobius_llg.py#L182)) **ne divise pas** par $\sqrt{d_s/4}$ (`b_field = v * 0.5`).
  - `bench_mars_llg_n1.py` ([bench_mars_llg_n1.py](../oracle/bench_mars_llg_n1.py#L45)) fixe `lam_0 = 0.1 / sqrt(d_sphere)` : comme `||v||` croît en $\sqrt{d_s}$ tandis que `||x0|| = 1`, le rapport `||lam_0 * x0|| / ||v||` est **`11.5×` plus grand** sur `B2_llg_s2` ($d_s=3$) que sur `B0/B1/B3` ($d_s=32$).
  - **Mesures réelles à l'init (`seed=0`, lot `CLRS` `N=36`)** :

| Bras | `scale_rms` | `lam_0` | `||v||` | `||lam_0*x0||` | `||b||` | `||dx||` (1 pas) | `drift_K40` (init) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0_gk_fp` ($S^{31}$) | `5.657` | `0.01768` | `0.0515` | `0.0177` (`0.34×`) | `0.0267` | **`0.0090`** | `1.192e-7` |
| `B1_llg_s31` ($S^{31}$) | `5.657` | `0.01768` | `0.0529` | `0.0177` (`0.33×`) | `0.0280` | **`0.0205`** (`2.28×`) | `1.371e-6` |
| `B2_llg_s2` ($S^2$) | `1.732` | `0.05774` | `0.0150` | **`0.0577` (`3.85×`)** | `0.0297` | **`0.0047`** (`0.52×`) | `1.669e-6` |
| `B3_mobius_only` ($S^{31}$) | `5.657` | `0.01768` | `0.0529` | `0.0177` (`0.33×`) | `0.0280` | **`0.0104`** (`1.16×`) | `1.192e-7` |

- **Conséquence sur l'interprétation de #461** :
  1. `B2_llg_s2` ne « stabilise pas intrinsèquement » `K=18/40` : son champ est dominé par l'ancre `x0` (`3.85× ||v||`, `||dx|| = 0.0047`, loss figée à `1.378 / 1.379`).
  2. L'effondrement `B1_llg_s31` à `K=18` (`0.145`) ne vient **pas** d'un « cycle limite » intrinsèque de la précession : à champ fixe `B = 1.0`, `B1` et `B3` convergent exactement au même rythme (`cos(k=7)=0.9635`, `cos(k=18)=0.9999`, `cos(k=40)=1.0000`), mais `B1` a une **vitesse tangentielle `2.44×` supérieure** (`||ds||` = `0.2126` vs `0.0870` à `k=7`), visible dans le JSON via `eps_halt = 0.280 / 0.324` (`2.2–2.4×` vs `B0`/`B3`) et `k_halt = 4.3–5.1` (contre `6.1–6.6` pour `B0`/`B3`). En boucle fermée $B = v(s)$, ce pas effectif `2×` plus grand + la rotation orthogonale amplifient le dépassement hors `k ∈ [6,8]`.
  3. À noter également : `cayley_precession_step` ($d_s \ge 4$) dépend de la base canonique via `J`, ce qui brise l'équivariance `SO(32)` (erreur **`0.4896`**, contre **`1.110e-16`** pour `mobius_gilbert_step`). L'algèbre de préservation de norme de `mobius_gilbert_step` et de `cayley_precession_step` ($d_s=3$ et pair $\ge 4$) est par ailleurs **exacte**.

---

### `Medium`

#### M1 — [Piste 2] Résultat `V4_sym_sphere_fp` réel et causal, mais `1 seed` et 4 confondeurs face à `V0_modded_gpt_looped`
- **Vérifications anti-triche / anti-fuite (`PASS`)** :
  - Même `RecordEncoder`, même `sample_batch`/`eval_sets`/`cal_batch`, même boucle d'entraînement et optimiseur (`AdamW`).
  - `V4` a le **moins** de paramètres (`235,064` vs `V0=237,652`, `V1=236,292`, `V2=236,779`, `V3=236,606`).
  - Causalité vérifiée à **`0.000e+00`** en forward et en backward (y compris bloc `0` entièrement masqué, milieu de bloc `10` `t<42` → `grad[t>=42]=0`, `T=45` non multiple de `B=4` → `grad[t=44]=0`, et `V2` perturbant `t=39` → `t<=38` inchangé).
- **Confondeurs architecturaux entre `V4` et `V0`** (non frauduleux, mais à isoler avant toute conclusion générale) :
  1. **`V4` supprime `RoPE`**, alors que `V0` applique `RoPE` sur une liste d'arêtes mélangée aléatoirement (`CLRS`).
  2. **`V4` apprend `raw_tau` jusqu'à `tau_max = 4*sqrt(32) = 22.627`** (init `5.657`, `logit_std = 1.0457`), contre **`tau = sqrt(24) = 4.899` fixe** dans `V0` (`logit_std = 0.9930`).
  3. `V4` a `n_heads=3, hd=32` vs `V0` `n_heads=4, hd=24`, et `c_proj` init `std=0.01` vs `0.0` dans `V0`, plus `lam_0 = 0.01768` vs `0.1` (`lam_r=1.0`).
  4. **Un seul seed (`seeds=[0]`)** ; l'acc `K=18` de `V4` (`0.3307`) est en fait **inférieure** à `V0` (`0.3984`) et `V1` (`0.3463`) — seul `acc_id_adapt` (`k_halt ≈ 8.5`, collé au train `k ∈ [6,8]`) monte à `0.4661` (`d0=0.9531, d1=0.7188, d2=0.5156`), puis **`K=40` s'effondre à `0.1589` (`r(d,K) = -0.2018`)**.

#### M2 — [Piste 2] Cause de la chute de `V3_dm_sphere_fp` : pas l'amplitude initiale des logits DM
- Contrairement à l'hypothèse de #460 (`dm_raw_beta=0.15` perturbe `Q/K`), nos mesures à l'init sur `CLRS` donnent :
  - `beta = 0.5955`, **`dm_std = 0.0070`**, `dm_max = 0.0376` (vs `logit_std = 1.0322` — **147× plus faible**, `0.68 %`).
  - Gradients initiaux : `dm_u = 3.45e-5`, `dm_v = 4.18e-5`, `dm_raw_beta = 1.75e-5` (vs `w_q = 1.10e-2` — **~300× plus faibles**).
- Deux causes plausibles à tester (1 seed ne tranche pas) : (a) **variance `seed=0`** autour de la transition multi-sauts à `steps=600` ; (b) **normalisation AdamW** qui donne malgré des gradients `300×` plus faibles un pas complet `lr=1.5e-3` à `dm_raw_beta`/`dm_u`/`dm_v`, faisant croître `beta` trop tôt vers `dm_beta_max=4.0`.

#### M3 — [Piste 3] Parité `MP-2S` propre et absence de biais de LR gonflé, mais attribution Kronecker non isolée + écart de schedule
- **Vérification upstream (`src/mp2s_optimizer.h` et `src/marsv4_train.cu`)** :
  - Toutes les équations clés concordent (`WsdSchedule::Eval`, `TightSpecBound`, `NsInvSqrtStep`, `RefreshP4AndQ`, `ComputeExactQFromP4`, `PolarNS5` `3.4445/-4.7750/2.0315`, greffe RMS, WD sur `lr` et non `eta_mat`, `max_precond_dim=160`). `marsv4_train.cu` l. 8834–8836 confirme bien `mat_lr_mult=1.50, rms_mult=0.25, refresh=10`.
  - **En `N1` ([bench_mars_mp2s_n1.json](../experiments/research/results/bench_mars_mp2s_n1.json))**, les paramètres réels sont **`rms_mult=0.20, mat_lr_mult=1.0, refresh_every=5`** (et **non** `1.50`).
- **Mesure du RMS effectif de mise à jour (`step 20`, même `lr=1.5e-3`, `M3_unified_gk_fp` et `M1_modded_gpt_looped`)** :
  - `MP-2S` produit **`0.30×` à `0.60×`** le RMS($\Delta W$) d'`AdamW` (`w_q`: `0.37×`, `w_o`: `0.35×`, `c_fc`: `0.46×`, `c_proj`: `0.53×`, `emb_node`: `0.60×`, `head`: `0.46×`). Le gain `M3` `mp2s_wsd` (`+0.0814` ID, `d0: 0.586 → 0.980`) **n'est donc pas un biais de LR gonflé** !
  - En revanche, `wsd_1sqrt_lr` a un LR moyen **`1.566×`** supérieur à `cosine_lr` (`1.282e-3` vs `8.191e-4`). Comme `adamw_wsd` régresse sur `M3` (`d0: 0.586 → 0.481`) tandis que `mp2s_cos` (`0.33–0.60×` RMS) progresse déjà (`d0: 0.586 → 0.734`), l'hypothèse plausible est qu'`AdamW` à `1.5e-3` est trop agressif pour `M3` (ou que la normalisation polaire stabilise `M3`).
  - **Manque** : aucun bras `muon_wsd` (`use_precond=False`) pour séparer Kronecker de Muon+RMS ; `d >= 1` reste au hasard (`~0.24`).
  - Couverture réelle vérifiée exacte : `M1` `MP-2S 32.8% / MP-1S 67.2% / Scalar 0.00% (4)` ; `M3` `MP-2S 41.3% / MP-1S 58.5% / Scalar 0.24% (564)`.

#### M4 — [Bancs Pistes 1 & 2] Raccourci structurel élevé à `d16` dans `clrs_sink_color` (`N=36`)
- `shortcuts.d16.struct_shortcut_acc = 0.5625` (et `d14 = 0.0938`) dans `bench_mars_llg_n1.json` et `bench_mars_vcycle_n1.json` (`d0..d5 = 0.0`, `d7 = 0.0156`, `d10 = 0.0`), car 2 chaînes de longueur 17 occupent 34/36 nœuds. Non problématique pour `ID`, mais à noter pour `OOD`.

---

### `Minor`

1. **Parité `mp2s_optimizer.py` vs `src/mp2s_optimizer.h`** :
   - [mp2s_optimizer.py](../oracle/mp2s_optimizer.py#L364-L378) applique `wd_fac` même si `pol_fnorm < 1e-12` ou `ump_fnorm < 1e-12` (le C++ fait `continue` sans WD — amélioration mineure).
   - `if slot.param.grad is None: continue` saute l'incrément `steps_seen` / décroissance `m_ema`, alors que le buffer dense C++ passe des zéros (sans effet en entraînement dense).
   - `wsd_1sqrt_lr(0, 600, ...)` retourne `0.0` (`step / total`), vs `cosine_lr(0, 600, ...)` = `3.125e-5` (`(step + 1) / total`) — 1 pas de warmup perdu.
2. **Audit JSON `bench_mars_mp2s_n1.json`** : clé `shortcuts` absente (présente dans les pistes 1 et 2).
3. **Arrondi `drift_k40` dans `bench_mars_llg_n1.json`** : `mean_std(..., 6)` arrondit `B0_gk_fp.drift_k40` agrégé à `{"mean": 0.0, "std": 0.0}` alors que les runs bruts valent `1.79e-7` et `2.38e-7` (le board #461 rapporte les valeurs brutes correctement).
4. **Dépassement des limites de lignes fixées dans les briefs** : `bench_mars_vcycle_n1.py` (`324` l. vs `< 180`), `bench_mars_mp2s_n1.py` (`261` l. vs `< 120`).
5. **Duplication mineure dans `sphere_vcycle_dm.py`** : `_project_klein_linear` ([sphere_vcycle_dm.py](../oracle/sphere_vcycle_dm.py#L129-L135)) recode `project_klein` de `sl2c_spinor.py` ; `CausalSphereVCycle` dépend de `w_res` `bias=False` pour l'invariance exacte de padding `T=45` (fragile si un biais est ajouté plus tard) ; la restriction `macro_st` est une moyenne extrinsèque renormalisée (pas Fréchet).
6. **Dégradation `mypy --strict` sur les tests** : `test_cayley_mobius_llg.py` et `test_mp2s_optimizer.py` importent `pytest` sans stub dans `oracle/.venv` (`11` erreurs). Tous les modules non-test (`cayley_mobius_llg.py`, `sphere_vcycle_dm.py`, `mp2s_optimizer.py`, les 3 bancs et `test_sphere_vcycle_dm.py`) passent à `0` erreur.
7. **Poids mort partagé** : `backbone.emb.weight` (`8x96`) reçoit un gradient `0.0` dans tous les bras `CLRS` (`inputs_embeds` contourne `emb`).
8. **Parité `Elapsed` track 3** : `M3 mp2s_wsd` ne semble coûter que `1.05×` (`1828 s` vs `1743 s`) contre `1.33×` sur `M1` (`984 s` vs `739 s`) uniquement parce que `Householder-WY` pur PyTorch CPU domine le pas sur `M3`.

---

## 3. Recommandation concrète pour un run A100 unifié

Ne lancer que **3 bras** (+1 optionnel optimiseur) à `steps >= 1200`, `seeds=0,1,2`, `n_eval=128`, afin d'isoler chaque effet sans bruit :

1. **`V0_modded_gpt_looped`** (`AdamW + cosine`) — témoin de référence existant (`A100 ID=0.975, K40=0.501`).
2. **`V2_vcycle_wy_fp`** (`WY O(T) + CausalSphereVCycle`, `B=4`) — seul candidat **$O(T)$** qui a nettement amélioré la rétention `K=40` vs `V1_unified_gk_fp` (`+8.1 pp` `K40_id`, `+5.1 pp` `K40_ood`) pour `+1.5 %` de temps mur. Conserver **`V1_unified_gk_fp`** en témoin direct pour l'ablation `V2 vs V1`.
3. **`V4_sym_sphere_fp`** *(uniquement en sonde d'explication $O(T^2)$)* — avec `V4` sans `RoPE` et `tau` appris vs `V0` : **ajouter un bras `V0_norope_learntau`** si l'on veut savoir si le bond `d1=0.719, d2=0.516` vient de la sphère `gnomonic_klein_step` ou simplement du retrait de `RoPE` + `tau` appris.
- **À tester en parallèle côté optimiseur** (sans `MP-2S` FP64 CPU) : `FastMuonAdamW + WSD 1-sqrt` (déjà GPU-batché dans `oracle/fast_optim.py`) sur `V1` / `V2` face à `AdamW` à **RMS($\Delta W$) apparié**.
- **Écarter du run A100** : `B1_llg_s31` et `B2_llg_s2` (tant que **H1** renormalisation de `mobius_gilbert_step` et **H2** scaling `dt / sqrt(d_s/4)` + `lam_0` homogène ne sont pas corrigés et revérifiés en `N1`) et `V3_dm_sphere_fp` (aucun signal à `r=4`, init `dm_raw_beta=0.0` uniquement si repris plus tard).
