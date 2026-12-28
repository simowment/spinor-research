# Audit adversarial pré-GPU — `Action → Vérifieur Réel → Internalisation` (`PySynth-Repair`)

**Verdict global : `NO-GO`** (5 **Blocker**, 7 **High**, 6 **Medium**, 6 **Minor**).

Audit en lecture seule confronté au contrat figé `reviews/active_internalization_neon_audit.md` (§B et §C) :
- `oracle/pysynth_env.py`
- `oracle/active_internalization.py`
- `oracle/test_active_internalization.py`
- `oracle/bench_active_internalization_gpu.py`
- dépendance active `oracle/meta_klein_gdn.py` (modifiée sur disque pendant l'audit — voir **B1**) et `oracle/unified_od_lm.py`.

Aucune modification n'a été apportée au code du dépôt.

---

## 1. Vérifications empiriques exécutées (CPU, lecture seule)

| Vérification | Résultat mesuré |
|---|---|
| `N0-1..5` | `PASS` : `N0-1` `2,42 s`, `N0-2` `0,08 s`, `N0-3` `0,00 s`, `N0-4` `0,36 s`, `N0-5` `1,47 s` (`4,33 s` cumulés) |
| `N0-6` | Interrompu à `> 70 s` CPU sans terminer (dépasse largement le budget `< 15 s` CPU de §C.3.3 — voir **M4**) |
| `N0-7..8` | `PASS` : `N0-7` `5,72 s`, `N0-8` `0,18 s` (cumul `N0-1..5 + N0-7..8` = `10,23 s` hors `N0-6`) |
| Iso-paramètres `--scale gpu` | `MetaKleinGDNLM` : `10 157 448` (`enc=1, macro=4, dec=1`) vs `ModdedNanoGPTBaseline` (`d_ff=1344`) : `10 175 052` (écart **`0,173 %`** ≤ `2 %`) |
| Expansion `8 → 10` têtes (`384 → 480`) | `max |Δlogits| = 2,980e-7` (`10 157 448 → 13 820 008` params) — sain isolément, mais crash dans `m_step` (voir **B4**) |
| `log_bessel_i_nu` & `bessel_ratio_a_d` (`d_s=48`, `ν=23`) | vs série `Decimal` (80 chiffres) : `|Δ ln I| ≤ 5,68e-14` (`κ ≤ 150`), `1,18e-10` (`κ=150,1`), `2,00e-8` (`κ=10⁴` vs Hankel 3 termes) ; `|Δ A_48| ≤ 6,76e-12` (`κ ≤ 1 000`), `8,24e-9` (`κ=10⁴`). Fini sur FP32/BF16 |
| `SphericalVMFSupport` cluster identique (`κ_max=10⁴`) | `κ = 10 000,0`, **`κ_a_bar = 9 976,53`**, `w_id(same)=1,0`, `w_id(-same)=0,0` (voir **M1**) |
| `SafeASTExecutor(fuel_limit=256)` | `Fam A` `197 089` exec/s (`fuel_max=63`), `B` `100 186` (`68`), `C` `48 028` (`107`), `D` `38 147` (`155`), `E` `13 431` (`213`) ; `0` échec de `gold_code` |
| `verify_final` (`500` graines × `A..E`, `200` `Type II`) | `0` chevauchement `prompt_io ∩ heldout_io`, `0` cas `len(heldout_io) != 16`, `0` faux positif du code buggé/decoy |
| `verify_unsat_certificate` (`200` graines `Type III`) | **`2/200` (`5/500`) certificats invalides** (`y1 == y2 == ()`, voir **H6**) |
| Cardinalité `ProgramGrammar` (`500` graines/fam.) | `A: 44`, `B: 14`, `C: 15`, `D: 8`, **`E: 4`** `gold_code` uniques ; `Type II: 9 gold / 5 decoy` (voir **H7**) |
| Longueurs `ASTByteTokenizer` (`200` graines/fam.) | Multi-tours max : `A:135`, `B:152`, `C:147`, **`D:169` (`17/200` tronqués à 160)**, **`E:168` (`60/200` tronqués à 160)** ; `max_code_toks=57 ≤ 72` ; `0` échec round-trip (voir **H4**) |
| Tokens cibles absents de `C0` (`500` graines `A`) | **`B: 13`**, **`C: 16`**, **`D: 21`**, **`E: 16`** token IDs cibles **jamais vus en `C0`** (`Type II`: `7` tokens absents, voir **B2**) |
| `compute_fisher_diagonal` (`N=16`) | `sum(F)` : `1 590,78` (`B=1`) vs `99,74` (`B=16`) → biais **`15,95×`** (voir **H3**) |
| Décode CPU `_decode_beam_meta` (`M=8, T_gen=72`) | `946,3 ms` par appel (avec `~1 224` syncs CPU↔GPU potentiels sur CUDA, voir **B3**) |
| `fla` local | Absent de l'environnement CPU local ; dernier run A100 archivé (`experiments/research/results/bench_meta_klein_gdn_prose_4k_gpu.json`) valide `d_k=128, d_v=64`, pas `d_k=96, d_v=48` (voir **H5**) |

---

## 2. Findings classés par sévérité

### Blocker

#### [B1] Crash `TypeError` immédiat : signature `MetaDecodeState` obsolète dans `_prefill_meta_state` et `_tile_state`
- **Fichiers & lignes** : `oracle/bench_active_internalization_gpu.py:311-319`, `:347-365` ; `oracle/meta_klein_gdn.py:160-170`, `:448-469`, `:1477-1519`.
- **Preuve** : `oracle/meta_klein_gdn.py` exige désormais `router_phase: Tensor` (sans valeur par défaut) dans `MetaDecodeState` suite au passage de `CausalIdeaRouter` en intégrateur de phase (`z_t = (floor(phi) > floor(phi_prev))`). Les deux constructeurs dans `bench_active_internalization_gpu.py` omettent `router_phase`, provoquant `TypeError: missing 1 required positional argument: 'router_phase'` dès le tout premier appel `_decode_beam_meta`.
- **Correctif** : calculer `router_phase = torch.remainder(aux.p_t.float().sum(dim=1), 1.0)` dans `_prefill_meta_state` et propager `router_phase=s.router_phase.repeat(m)` dans `_tile_state` (puis vérifier par test `N0` la parité exacte `prefill + step_decode` vs `forward`).

#### [B2] Effondrement de vocabulaire `ASTByteTokenizer` : `13` à `21` tokens cibles de `B..E` jamais vus en `C0` (`≈ 0 %` de découverte)
- **Fichiers & lignes** : `oracle/pysynth_env.py:1255-1370` (`_AST_KEYWORDS`), `:1393-1402` (match glouton du plus long préfixe).
- **Preuve** : parce que `_AST_KEYWORDS` fusionne des clauses entières monolithiques, `Famille A` encode `' if x % 2 == 0 else '` en **un seul token** et ne voit jamais `'=='`, `'%'`, `' else '`, etc. Mesure sur `500` graines `A` vs `200` graines `B..E` (cibles `gold_code` seules) :
  - **`Fam B`** : **13 tokens jamais vus** (`' in enumerate('`, `' for x in a]'`, `' if x >= 0'`, `']\n    '`, `'abs(x)'`, `' else '`, `'len(a)'`, `'a = ['`, `'b - a'`, `'=='`, `', '`, `'%'`, `'a'`) ;
  - **`Fam C`** : **16 tokens jamais vus** (`' for u, v in zip(a, a[1:])'`, `' if len(a) > 0 else '`, `'\n    b = ['`, `'sorted(['`, `'u + v'`, `'max('`, `'min('`, etc.) ;
  - **`Fam D`** : **21 tokens jamais vus** (`'\n    acc = 0\n    for '`, `' if len(c) > 0 else '`, `' if x >= -1'`, `'c = ['`, `'len(b)'`, etc.) ;
  - **`Fam E`** : **16 tokens jamais vus**, incluant des lignes complètes codées en dur (`'\n    c = [v - u for u, v in zip(b, b[1:])]'`, `'\n    acc = 1\n    for '`, `'\n    acc = 2\n    for '`, `'acc + len(b)'`).
  - Ces lignes d'`emb` et `head` restent figées à `N(0, 0.02²)`. Découvrir `13` tokens aléatoires non entraînés dès `C1` (`M=8`) a une probabilité pratique nulle (`≈ 0 %`), bloquant toute la chaîne `C1 → C2 → C3`.
- **Correctif** : réduire `_AST_KEYWORDS` aux seuls atomes lexicaux Python courts partagés (`def`, `return`, `for`, `in`, `if`, `else`, `and`, `abs`, `sum`, `max`, `min`, `len`, `sorted`, `enumerate`, `zip`, `range`, identifiants, opérateurs, ponctuation — ou octets UTF-8 bruts), supprimer les fragments propres à `Famille E`, et ajouter un invariant `N0` imposant `100 %` de couverture des tokens cibles de `B..E` et `Type II` par `C0`.

#### [B3] Explosion du temps mural A100 (`~42–84 min` réalistes vs budget `<= 15 min`, génération `B=1` non batchée + `~1 224` syncs GPU→CPU/appel)
- **Fichiers & lignes** : `oracle/bench_active_internalization_gpu.py:139-158`, `:324-455`, `:373,387,389,430,444,446` ; `oracle/meta_klein_gdn.py:1480`.
- **Calcul exact du temps mural** :
  - Nombre d'appels séquentiels `_decode_beam_*` (1 épisode à la fois, zéro `torch.compile`, zéro autocast en décodage) :
    - `T1` (`turn 0` seul) : `3 × 1 500 = 4 500` appels ;
    - `T2` (gelé à `C0`, échoue sur `B..D` → `T_max=4` tours) : `~4 500 × 4 = ~18 000` appels ;
    - `T3, T4, T5` (`~2,5` tours moyens en exploration, `~1,5` en éval) : `3 × (4 500 × 2,5 + 1 520 × 1,5) ≈ 40 590` appels ;
    - **Total** : **`~63 000` appels séquentiels** (`~80 000` pire cas).
  - Par appel (`M=8, T_gen=72`) : **`17` synchronisations GPU→CPU bloquantes par token** (`1` via `int(z_t.sum().item())` à `meta_klein_gdn.py:1480` + `8` via `int(nxt_toks[m].item())` + `8` via `torch.log(nxt_probs[m, tid]).item()`), soit **`~1 224` syncs/appel**, plus `~200` lancements de noyaux eager/token (si `1` seule des `8` branches active `z_t`, les `4` couches Macro s'exécutent).
  - **Budget temps** :
    - Optimiste (`15 ms/appel`) : `63 000 × 0,015 s = 945 s` (**`15,8 min`**) — déjà au-dessus du plafond **avant** `C0`, `m_step` (`T3` : `3 × ~15 000` séq.×ép. × `4` passes `AnytimeLoop` en FP32 eager sans autocast), `compute_fisher_diagonal`, `vMF-EM` et `SafeASTExecutor`.
    - Réaliste (`40–80 ms/appel` sur A100 avec `1 224` syncs + eager Python) : **`2 520–5 040 s` (`42–84 min`)**.
- **Correctif** : (1) batcher la génération sur `B_ep = 64–128` épisodes simultanément (`B_eff = B_ep × M`) ; (2) vectoriser entièrement `step_decode` et la boucle de beam sur GPU (tenseurs `log_probs`, `finished`, `gen_ids`, zéro `.item()` dans la boucle interne, check d'arrêt par tranche de `8–16` tokens) ; (3) ne pas lancer les `4 500` épisodes d'exploration sur `T2` (qui ne consolide jamais ses poids) ; (4) activer `autocast(bfloat16)` sur `m_step`, `T1`, `T4`, `T5` et `compute_fisher_diagonal` ; (5) envisager `torch.compile` pour `train`/`m_step`.

#### [B4] Crash `RuntimeError` garanti si `expand_if_stagnating` déclenche en `C2` (`T3`)
- **Fichiers & lignes** : `oracle/bench_active_internalization_gpu.py:1074` (`allow_expand=(cyc_name == "C2")`) ; `oracle/active_internalization.py:1044`, `:1187`, `:1204-1253`, `:1347-1350`.
- **Preuve** : lorsque `expand_if_stagnating` fait passer `n_heads` de `8` à `10`, `self.verifier_head` et `self.bot_head` sont recréés avec `in_features = 480`. Immédiatement après (`:1350`), `self.calibrate_heads(calibration_records)` appelle `self.verifier_head(x_flat)` sur les anciens `CalibrationRecord.z_state` restés en `[8, 48]` (`d_flat = 384`) → **`RuntimeError: mat1 and mat2 shapes cannot be multiplied (256x384 and 480x1)`**. À `C3`, `torch.stack([s.z_post_star for s in chunk])` (`:1044`) plante également en mélangeant `[8, 48]` (issus du `replay_buffer`) et `[10, 48]` (`new_verified`).
- **Correctif** : dans `expand_if_stagnating` (ou juste après dans `m_step`), recalculer (ou padder proprement) `z_post_star` de `replay_buffer` et `z_state` de `calibration_records` avec `new_model` sous `torch.no_grad()` afin que tous les tenseurs passent à `[new_h, d_s]`.

#### [B5] Fuites d'oracle directes (`distinguishing_input`, `gold_code`) et témoin `T5` (`ModdedNanoGPTBaseline`) non fonctionnel
- **Fichiers & lignes** :
  - `oracle/bench_active_internalization_gpu.py:774` (**fuite `spec.distinguishing_input`**) : `_run_episode` lit directement `spec.distinguishing_input` sur `spec` pour construire `ActionCandidate(kind="oracle", inp=dist_inp)`. Sur `Type II`, l'agent reçoit donc directement l'entrée cachée séparant `decoy` de `gold` au lieu de la découvrir.
  - `oracle/bench_active_internalization_gpu.py:1045-1049` (**fuite `sp.gold_code`**) : pour `T3/T4/T5`, quand `out.verified` est vrai, `new_verified` enregistre **`sp.gold_code`** au lieu de `out.raw_output` (et à `:840-845`, en exploration `arm != "T1"`, le code retient un candidat de `last_codes` même quand la décision choisie était `Abst`).
  - `oracle/bench_active_internalization_gpu.py:974`, `:1117-1126`, `:1130-1132` (**`T5` cassé et inéquitable**) :
    1. `fisher_diag` est initialisé à zéro (`torch.zeros_like(p)`) et **jamais calculé** → pénalité Fisher-Rao identiquement `0,0` pour `T5`.
    2. `ce = F.cross_entropy(..., reduction="mean")` (`~0,1–3` nats/token) est sommé avec `fr` (somme sur tous les paramètres × `n_prev/(2*n_tot)`), alors que `T3` somme `ell_bt` sur la séquence (`~20–50` nats) → déséquilibre d'échelle `~20–50×`.
    3. `verifier_head` et `bot_head` de `T5` ne sont **jamais calibrées** (`calibrate_heads` jamais appelé → poids aléatoires), et `pi_bot` reste figé à `0,15`.
- **Correctif** : générer les entrées candidates `oracle` sans lire `spec.distinguishing_input` (entrées synthétiques indépendantes + différentiation entre classes `C_1..C_{M'}` du beam) ; enregistrer `out.raw_output` (jamais `sp.gold_code`) dans `new_verified` et ne pas court-circuiter `Abst` ; doter `T5` du même consolidateur (vrai `compute_fisher_diagonal`, `calibrate_heads`, CE sommée par séquence en nats, `kl_vmf`).

---

### High

#### [H1] Éviction totale des exemples `Type III` lors de la recalibration `T3` (`pi_bot → 0.0`, `bot_head → -inf`)
- **Fichiers & lignes** : `oracle/bench_active_internalization_gpu.py:613`, `:1035-1041`, `:1071` ; `oracle/active_internalization.py:1190`.
- **Preuve** : `c0_cal` contient au plus `16` exemples `Type III` (`is_unsat=1.0`). En `C1`, `1 500` épisodes `Type I` (`is_unsat=0.0`) sont ajoutés, puis `:1071` passe `cal_records[-min(256, len(cal_records)):]`. Les `16` exemples `Type III` disparaissent intégralement : `self.pi_bot = float(y_unsat.mean().item())` tombe à `0,0000` et `bot_head` apprend `p_bot → 0`.
- **Correctif** : utiliser un tampon stratifié conservant des quotas équilibrés de `(PASS, FAIL, UNSAT)` pour `calibrate_heads`.

#### [H2] Désalignement `k=0` vs `k=1` du support vMF / têtes calibrées et `AnytimeLoop.infer_equilibrium` jamais appelé
- **Fichiers & lignes** : `oracle/bench_active_internalization_gpu.py:273-320`, `:595-597`, `:620`, `:1101`, `:1130` ; `oracle/active_internalization.py:763`, `:1343-1344`.
- **Preuve** : `_extract_c0_features` (`:595-597, 620`) et le refit vMF en fin de `m_step` (`:1343-1344`) calculent `z` via `_run_dec(_run_enc(x0), x0)` (**`k=0`, sans couche Macro**), tandis que `_decode_beam_meta` appelle `_prefill_meta_state` (**`k=1`, avec couche Macro**). De plus, `T4` et `T5` (`:1101, 1130`) fittent sur `c.z_post_star` (mélange `k=0` pour `C0` et `k=1` pour `C1..C3`). Enfin, `AnytimeLoopWrapper.infer_equilibrium` (`:763`) n'est **jamais appelé** dans `bench_active_internalization_gpu.py`.
- **Correctif** : unifier l'extraction de `z` (`k=1` ou `infer_equilibrium`) dans `_extract_c0_features`, `m_step` et `_run_episode`, et appeler effectivement `infer_equilibrium` sur `T3`.

#### [H3] `compute_fisher_diagonal` biaisée par `batch_size` (`15,95×` mesuré entre `B=1` et `B=16`)
- **Fichiers & lignes** : `oracle/active_internalization.py:1115-1122`.
- **Preuve** : calculer le carré du gradient moyenné d'un chunk `g_chunk = (1/N) ∑_{i∈B} ∇ℓ_i` puis multiplier par `N/B` donne `E[F] = σ² / B` sur la variance des gradients centrés (vérifié à `N=16` : `1 590,78` à `B=1` vs `99,74` à `B=16`, ratio **`15,95×`**).
- **Correctif** : calculer la vraie diagonale de Fisher empirique par échantillon (`(1/N) ∑_i (∇ℓ_i)²` via `B=1` ou `torch.func.vmap`/`grad` sur un sous-échantillon stratifié).

#### [H4] Troncature silencieuse à `T <= 160` (`Fam D`: `8,5 %`, `Fam E`: `30 %`), `oracle_id` inutilisé et `oracle:` absent de `C0`
- **Fichiers & lignes** : `oracle/pysynth_env.py:1383`, `:1464`, `:1473`, `:1480-1484` ; `oracle/bench_active_internalization_gpu.py:493`, `:820`, `:827`.
- **Preuve** : `max_len=160` écrase `ids[-1]` par `eos_id` et tronque le code cible sur **`17/200` (`8,5 %`)** exemples multi-tours `Fam D` (`max=169`) et **`60/200` (`30,0 %`)** `Fam E` (`max=168`). En outre, `self.oracle_id = 7` n'est jamais émis (`:1473` utilise toujours `self.trace_id`), `C0` (`:493`) n'expose jamais le format `"oracle:..."` envoyé en `:820`, et `feedback = f"trace:..."` (`:827`) omet l'entrée testée, `matches_prompt`, la sortie attendue et `ast_trace`.
- **Correctif** : porter `max_len` à `256` (cohérent avec `max_seq_len=256`), utiliser `self.oracle_id`, inclure des interactions `oracle:...` dans `C0` (`Famille A`) et inclure `inp`, `matches_prompt` et `ast_trace` dans le feedback `trace:`.

#### [H5] Aucune sonde CUDA `fla` pour `d_key_macro=96, d_v=48` (non puissances de 2, non validé sur A100)
- **Fichiers & lignes** : `oracle/bench_active_internalization_gpu.py:149`.
- **Preuve** : le run A100 validé (`experiments/research/results/bench_meta_klein_gdn_prose_4k_gpu.json`) utilise `d_k=128, d_v=64`. `d_k=96, d_v=48` déclenche le pad-and-mask Triton dans `fla` sans sonde preflight `fwd+bwd+output_final_state` au démarrage de `bench_active_internalization_gpu.py`.
- **Correctif** : basculer vers `d_s=64, d_key_micro=64, d_key_macro=128` (ex. `d_model=384, n_heads=6` ou `d_model=512, n_heads=8`) déjà validé sur A100 (`≤ 0,005`), **ou** ajouter une sonde fail-fast `fla` multi-chunk (`m_pad=256, cu=[0,1,70,150,256]`) et `pad==0` vérifiant `isfinite(grad)` avant le run.

#### [H6] Certificat `Type III` invalide sur `1 %` des graines (`y1 == y2 == ()`)
- **Fichiers & lignes** : `oracle/pysynth_env.py:970-972`.
- **Preuve** : lorsque `gold_base` retourne `[]` sur `[1, 2, 3]` (ex. `kind==1, k==4`, seeds `83, 171, 272, 293, 322`), `y2 = tuple(v + 3 for v in ()) == () == y1` → `verify_unsat_certificate(spec)` vaut **`False`** (`2/200`).
- **Correctif** : poser `y2 = (1,) if len(y1) == 0 else tuple(v + 3 for v in y1)` et asserter `verify_unsat_certificate(spec)` dans `generate()`.

#### [H7] Faible cardinalité de `ProgramGrammar` (`Fam E` = 4 programmes, `Fam D` = 8, `Fam B` = 14)
- **Fichiers & lignes** : `oracle/pysynth_env.py:752-910`.
- **Preuve** : sur `500` graines/famille, `Fam A` ne compte que `44` `gold_code` distincts, `B: 14`, `C: 15`, `D: 8`, `E: 4`, `Type II: 9`. Sur `1 500` épisodes/cycle, chaque template de `B..D` est vu `~100–187×` ; `C4` (`Fam E`) n'évalue qu'un unique squelette AST paramétré par `(k, m)`.
- **Correctif** : générer les programmes `A..E` par composition combinatoire d'opérateurs/prédicats/constantes (centaines de templates distincts) avec séparation train/eval **par programme**.

---

### Medium

- **[M1] Risque d'explosion de `kl_vmf` (`κ_max=1e4 → κ_a_bar = 9 976,5 nats`)** — `oracle/active_internalization.py:126, 219, 1157`. Sur des templates répétitifs, `r_bar → 0.9999` sature `κ` à `10⁴`, ce qui multiplie `kl_vmf` par `20×–200×` face à `f_zero` (`~20–50` nats). Régulariser/journaliser `kappa_a_bar` et les 3 termes (`f_zero`, `kl_vmf`, `fisher_rao`).
- **[M2] `AnytimeLoopWrapper.train_free_energy_with_state` omet `loss_base`, `loss_sf` et `-τ H(p)` ; `τ=0.2` figé** — `oracle/active_internalization.py:706-745, 1139`, `oracle/bench_active_internalization_gpu.py:1066`. `baseline_head` cesse de recevoir du gradient et `τ` n'est pas recuit (`1.0 → 0.05` dans §B Correctif 3).
- **[M3] `c_probs` utilise une moyenne arithmétique (commentée « géométrique »)** — `oracle/bench_active_internalization_gpu.py:736` (`0.5 * c_head + 0.5 * tp`). Sur un programme faux mais syntaxiquement fluide (`c_head=0, tp=0.9`), la confiance reste `0,45`. Préférer `c_head` calibré seul (ou la vraie moyenne géométrique recalibrée).
- **[M4] Budget `N0` CPU dépassé (`N0-6 > 70 s` vs `< 15 s`)** — `oracle/test_active_internalization.py:579-586`. `N0-1..5` + `N0-7..8` consomment déjà `10,23 s` ; `N0-6` a été interrompu après `70 s`. Réduire le nombre d'époques ou la taille de `N0-6` tout en gardant un test non vacuous.
- **[M5] `autocast(bfloat16)` absent hors `C0`** — `oracle/bench_active_internalization_gpu.py:518, 554`. `m_step`, `T1`, `T4`, `T5`, `compute_fisher_diagonal` et le décodage tournent en FP32 eager (`2×–3×` plus lents/gourmands en VRAM).
- **[M6] Marge de fuel serrée sur `Fam E` (`213/256`)** — `oracle/pysynth_env.py:244`. Passer `fuel_limit=512` (ou borner strictement `len(xs) <= 6`) pour éviter les faux `FuelExhausted` sur candidats longs.

---

### Minor

- **[m1] Discontinuité bénigne `~2e-6` de `log_bessel_i_nu` à `κ=150`** (`oracle/active_internalization.py:55-86`) : saut `2,02e-6` sur `ln I_23` et `1,78e-9` sur `A_48` à `150 ± 1e-6`, sans impact pratique.
- **[m2] Cohérence `kl_vmf` / `f_zero`** (`oracle/active_internalization.py:1143, 1157`) : la moyenne sur `(B, H)` correspond bien à l'Éq. (8).
- **[m3] Interaction `Abst` / `explore` dans `_run_episode`** (`oracle/bench_active_internalization_gpu.py:840`) : même après `Abst`, la boucle balaye `last_codes` ; documenter ou séparer la métrique `decision_verified` de `beam_hit`.
- **[m4] Graines `BWT` différentes entre référence et `C4`** (`oracle/bench_active_internalization_gpu.py:1007, 1142, 1168`) : réutiliser les mêmes graines held-out pour supprimer le bruit d'échantillonnage.
- **[m5] Déclencheur `allow_expand` bruité** (`oracle/active_internalization.py:1325-1334`) : comparer `first_loss` et `last_loss` sur des moyennes d'époque plutôt que sur le 1er et le dernier mini-batch.
- **[m6] État sain confirmé de `OpenWorldEVOI` & `verify_final`** : `N0-2` et `N0-3` passent proprement (`0,0 %` Noisy-TV, invariance d'échelle `H_0`, coupure post-internalisation), et `verify_final` est exempt de chevauchement `prompt/heldout`.

---

## 3. Verdict & conditions minimales de passage à `GO`

**Verdict : `NO-GO`** (un run A100 lancé en l'état crashera immédiatement sur **B1**, puis obtiendra `~0 %` de découverte sur `B..E` à cause de **B2**, dépassera largement `15 min` sur **B3**, plantera en `C2` si expansion via **B4**, et produira des comparaisons `T3` vs `T5` invalides via **B5** et **H1–H3**).

Ordre minimal des correctifs avant ré-audit & lancement A100 :
1. **B1** (`router_phase` dans `_prefill_meta_state` et `_tile_state`).
2. **B2** + **H4** + **H6** + **H7** (tokenizer atomique couvert à `100 %` par `C0`, `max_len=256`, `oracle_id` + format `oracle:` dans `C0`, fix `Type III` liste vide, combinatoire `ProgramGrammar` + split par programme).
3. **B3** + **M5** + **H5** (génération batchée `B_ep=64–128` sans `.item()` par token, suppression de l'exploration sur `T2`, `autocast(bf16)` partout, `d_s=64, D_macro=128` ou sonde CUDA `fla` multi-chunk fail-fast).
4. **B4** + **B5** + **H1** + **H2** + **H3** (recalcul `z` après expansion, zéro fuite `distinguishing_input`/`gold_code`, `T5` complet et calibré, tampon de calibration stratifié `PASS/FAIL/UNSAT`, alignement `k=1`/`infer_equilibrium`, Fisher empirique par échantillon).
5. **M1–M4** + vérification `N0-1..8` complets en `< 15 s` CPU + `--smoke-cpu` vert avant toute allocation A100.

---

## Contre-vérification post-correctifs

**Verdict final : `NO-GO`** (quasi-prêt : 3 correctifs résiduels courts, `< 35` lignes au total).

### Points vérifiés corrigés (**PASS**)
- **B1 (`router_phase`)** : corrigé dans `prefill_meta_state_batch` (`bench:311-319`), `_clone_meta_state_gather` (`bench:338`) et `_assign_meta_state_rows` (`bench:352`) ; parité `single == batched` exacte (`0.007761 == 0.007761`).
- **B2 (`OOV C0` / `attempt` / `oracle:`)** : **`0` token cible absent de `C0`** sur `Fam B..E` et `Type II` (500/200 graines vs 6 000 `C0`) ; `attempt=initial_attempt` et formats `trace:`/`oracle:` câblés dans `C0`.
- **H6 & H7 & SafeAST (`pysynth_env.py`)** : `Type III` **`0/500`** certificat invalide (`unique_u_conf=430`), cardinalité `gold` portée à `A:58, B:116, C:387, D:354, E:216`, `max_fuel=170/512`, `0` échec gold / `0` overlap `prompt/heldout`, 4 attaques (`range(...,0)`, `sorted(zip(...))`, `a=a+a`, `min(1,[2])`) interceptées proprement.
- **B3 (temps mural)** : génération batchée `B_ep=64`, zéro `.item()` dans la boucle de beam (check `finished.all()` tous les 8 pas ; 1 sync résiduelle `n_fired` dans `meta_klein_gdn.py:1480`), `autocast(bf16)` partout, saut `C1..C3` sur `T2`, vrai beam search + filtrage syntaxe/`prompt_io` + synchro CUDA (`~3–6 min` estimés sur A100 une fois les 3 résiduels corrigés).
- **B5 (fuites & `T5`)** : zéro lecture de `distinguishing_input` (`_GENERIC_PROBES`), zéro injection de `sp.gold_code` en `C1..C3` (`discovered_code`/`raw_output`), `T5` doté de Fisher exact, CE sommée en nats, `kl_vmf`, `calibrate_logistic_heads` et refit vMF (`MetaKlein=10 266 440` vs `NanoGPT=10 248 636`, écart **`0,173 %`**).
- **H1, H2 (partiel), H3 (`trace` & Fisher), H5** : tampon stratifié `PASS/FAIL/UNSAT`, `compute_evoi("trace")` (`trace=2.40 / net=0.48`, `trace_pass=0.0`, `oracle=7.34 / net=5.10`), `compute_model_fisher_diagonal` par exemple (`B=1`, zéro biais `1/B`) + `merge_fisher_diagonals`, preset puissances de 2 `d_s=64, d_key_micro=64, d_key_macro=128` + preflight CUDA `fla` (`pad=0` et `pad>0` + expansion `+2`). `extract_model_sphere_states` unifié sur `k=1` ; `infer_equilibrium` câblé en `T3` (à noter : moyenne `w_id/c_head/p_bot` sur le lot `64` avec code factice).

### Résiduels / régressions empêchant le `GO`
1. **[Blocker] `max_gen_tokens=72` tronque `52,2 %` de `Fam E`** (`bench:165`) : après atomisation du tokenizer, mesure empirique sur `500` graines/fam. : `Fam C: max_code=85 (64/500 = 12,8 % > 72)`, `Fam D: max_code=77 (21/500 = 4,2 % > 72)`, **`Fam E: max_code=90 (261/500 = 52,2 % > 72)`**. De plus, `Fam C` (`1/500`, `226`) et `Fam E` (`2/500`, `229`) dépassent légèrement `max_len=224`. **Fix** : `max_gen_tokens=104` (ou `112`) dans `get_scale_config("gpu")` et `max_len=256` dans `encode_episode_sample`.
2. **[Blocker résiduel B4] `cal_pass` / `cal_fail` / `cal_unsat` non réalignés après `expand_if_stagnating` en `C2`** (`bench:1609, 1618, 1641`) : `m_step` ne padde que la liste temporaire `strat_cal`, pas les 3 tampons parents de `_run_arm_lifecycle`. Si l'expansion déclenche en `C2`, `C3` mélangera `[6, 64]` et `[8, 64]` → `RuntimeError` dans `torch.stack` (`calibrate_logistic_heads`). **Fix** : padder `cal_pass`, `cal_fail`, `cal_unsat` à `[new_h, d_s]` si `model.n_spheres` a changé après `m_step`.
3. **[High] Padding `kv_fin` à zéro non masqué dans `_decode_beam_gpt_batch` (`T5`)** (`bench:489-515`, `oracle/unified_od_lm.py:424`) : quand `max_len > min_len`, les positions `[lens[b] : max_len]` restent à zéro et reçoivent un poids `exp(q·0) = 1.0` sans masque (`is_causal=False` à `seq_len=1`), et `RoPE` saute à `max_len` (écart mesuré dès `B=2`, `p1=6` vs `p2=11` : `0.007700` vs `0.007692` à poids aléatoires, amplifié en régime entraîné avec `Δlen ~ 20–80`). **Fix** : passer un masque d'attention `kv_valid_mask` + offset `RoPE` par ligne dans `forward_kv`, ou grouper le décodage `T5` par longueur de prompt exacte.
4. *(Minor)* `N0-1..8` non ré-exécuté dans cette passe rapide (à confirmer `< 15 s` après les 3 correctifs) ; code mort mineur sur `n_act` dans `_run_cuda_fla_preflight` (`bench:617-622`).

