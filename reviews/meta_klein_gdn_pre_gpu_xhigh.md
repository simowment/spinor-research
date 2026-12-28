# Audit Adversarial Pré-GPU — `Meta-Klein-GDN` (A100 Colab)

Audit en lecture seule de :
- `oracle/meta_klein_gdn.py`
- `oracle/test_meta_klein_gdn.py`
- modifications `M1_meta_klein_gdn` dans `oracle/bench_bw_vmf_prose_n2_gpu.py`
- modifications `T8_meta_klein_gdn_fp` dans `oracle/bench_bw_vmf_clrs.py`

Confrontation directe à `reviews/meta_klein_gdn_neon_audit.md` (§1–§5.3).

---

## 1. Vérifications empiriques exécutées (CPU)

| Vérification | Commande / Scope | Résultat |
|---|---|---|
| Suite `N0` complète (9 tests) | `uv run --project oracle python -c "..."` (`oracle/test_meta_klein_gdn.py`) | **9/9 PASS** (`test_emergent_adaptive_rate_cpu` : `12.74s`, `p_random=0.8534`, `p_redundant=0.3200`) |
| Lint | `uv run ruff check oracle/meta_klein_gdn.py oracle/test_meta_klein_gdn.py oracle/bench_bw_vmf_prose_n2_gpu.py oracle/bench_bw_vmf_clrs.py` | **All checks passed** |
| Budgets exacts | `build_prose_arm` & `build_arm(..., "gpu", False)` | Prose `A0`: `35,521,296`, `G1`: `35,619,152`, `M1`: **`35,481,516`** (`-0.11 %`). CLRS `T0`: `2,553,454`, `T7`: `2,542,617`, `T8`: **`2,534,131`** (`-0.76 %` vs `T0`) |
| Routage optimiseurs | `_ProseMuonAdamW` & `_build_clrs_optimizer` | Prose : `70` matrices Muon (`14+42+14`), `router.*` + `gamma_macro` + `w_gates.*` + `raw_tau` + `raw_omega` dans `adam_gates` (`lr=0.0015, wd=0.0`), `p_rkhs`/`lam_0`/`raw_tau_out` dans `adam_nodecay` (`wd=0.0`), `emb`/`head` dans `adam_decay`. CLRS : `router.*`/`gamma_macro`/`p_rkhs`/`w_gates.weight` dans `no_decay` (`278,387` params) |
| Isolation cross-séquence RBW `B=2` | Sonde FP64 `output_final_state=True`, `z[0,15]=1` | `seq1 -> lp[0] = 0.0`, `seq0 -> lp[1] = 0.0`, `last_idea[0,15] -> s_macro[0] = 1.715`, `K_b=1` fini (`norm=3.95`) |
| Stabilité extrême `a_t` | `BF16` (`±80`) sur `log_p`/`log_1mp`/`c_k` & `FP32` (`±100`) sur `H_p`/`loss_fe` | **100 % fini**, zéro NaN, zéro divergence de gradient (`dc/da` borné dans `[0, 1]`) |
| `torch.compile` `M_real` dynamique | `_MetaProseHiddenTrunk` (`m_real`: `0→34→0→64→32→0→63` et `57..72`) | `unique_graphs`: `3` au step 0 → `4` au step 1 → constant à `4` ensuite ; `torch.bernoulli` ne provoque aucun graph break ; 2 graph breaks contigus attendus (`_run_macro_varlen`, `_build_delta_table`) |
| Smoke CLI CLRS `T8` | `oracle/bench_bw_vmf_clrs.py --scale smoke --device cpu --steps 6 --arms T8_meta_klein_gdn_fp` | **PASS** (`4.1s`, `p=321,336`, `p_mean_eval=0.5076`, `gamma_macro_mean=0.9995`) |
| Smoke CLI Prose `M1` | `oracle/bench_bw_vmf_prose_n2_gpu.py --smoke-cpu --arms M1_meta_klein_gdn` | **PASS** (`16s`, `p=220,446`, `bpc=4.2775`, `w8=0.0`, `xg=0`, `p=0.502`) |
| Audit statique hygiène | `grep` sur `oracle/meta_klein_gdn.py` | Zéro `rms_norm`/`RMSNorm`, zéro `conv1d`/`Conv1d`, zéro ratio cible `1/8`, `log_sphere` absent du chemin actif (uniquement en commentaire docstring L10) |
| `W8A8` | `_eval_w8a8` sur `MetaKleinGDNLM` (CPU aléatoire) | **PASS** (`35` couches linéaires quantifiées, `weights_restored_ok=True`, `min_sqnr=33.2 dB`) |

---

## 2. Contrôle point par point du cahier des charges

1. **Zéro double-comptage RBW & Canal 1 / Canal 2 — CONFORME**
   - Décalage à droite de `1` + remise à zéro sur `seq_starts` exact dans `_rbw_gdn_varlen_torch` (`oracle/meta_klein_gdn.py:223-229`) et `_apply_rbw_gdn_varlen_fla` (`oracle/meta_klein_gdn.py:306-313`).
   - Positions `Loxo-Rel` par séquence active sans fuite cross-séquence (`oracle/meta_klein_gdn.py:909-915`).
   - `c_k = 1.0 + log_p[z_bool] - log_p[z_bool].detach()` (`oracle/meta_klein_gdn.py:899`) multipliant `beta` et `log_alpha` dans toutes les couches Macro (`oracle/meta_klein_gdn.py:524-526`), `log_p = F.logsigmoid(a_t)` et `log_1mp = F.logsigmoid(-a_t)` en FP32 (`wd = torch.float32`, car `_run_enc` retourne `st.float()`).
   - `R_seg` exact `O(BT)` vectorisé (`oracle/meta_klein_gdn.py:1052-1062`), validé contre boucle naïve (`< 1e-12`) sur `z=0`, `z=1`, `z` aléatoire et `ignore_index=-100`.
   - `h_hat` détaché dans `CausalIdeaRouter` (`oracle/meta_klein_gdn.py:415`), `ell_f` détaché dans `loss_base`, `(ell_f - b_hat)` détaché dans `r` : zéro fuite de gradient de `b_hat` ou `a_t` vers `enc`.
   - `u_k` reste **non détaché** vers `Macro` (BPTT complet vers `enc`).

2. **Contrat `fla` varlen `cu_seqlens` sur CUDA — CONFORME AVEC LACUNE DE PREFLIGHT (#1)**
   - `B == 1` (`st_pad` via `.unsqueeze(0)`), `cu_seqlens` `int64` sur CUDA, filtrage `active_b = (k_per_seq > 0)` (jamais de séquence de longueur `0`), Dummy Tail Bucket (`pad > 0` et `pad == 0`), `scale=1.0`, `use_qk_l2norm_in_kernel=False`, `output_final_state=True` (écarte le dummy tail, transpose `(K, V) -> (V, K)` à `L332`, mise à jour finale différentiable rang `1` sur `last_idx` avec `k, v, beta_eff, g_eff` non décalés à `L339-346`, `index_copy` hors-place vers `[B, H, d_s, D_macro]` dans le graphe autograd à `L939-943`).
   - Isolation `@torch.compiler.disable` sur `_apply_rbw_gdn_varlen_fla`, `_run_macro_varlen` et `_build_delta_table`.
   - **Limite** : les 3 vérifications CUDA `fla` ne dépassent pas `m_pad = 64` (1 seul chunk), voir **High #1**.

3. **VRAM & débit A100-40GB / 80GB — 1 GASPILLEUR `High` (#2) + 1 `Medium` (#3)**
   - `compute_phi` s'exécute bien en BF16 sous autocast CUDA (`mm_dtype = self._mm_dtype(x_in)`).
   - Aucune matérialisation `[M, H, d_s, D_macro]` en `read_only=True` (`oracle/meta_klein_gdn.py:566-570` : padding `q` en `[B, K_max, H, D_macro]` + `einsum`).
   - `mbs_arm` plafonné à `8` sur `< 45 GB` (`oracle/bench_bw_vmf_prose_n2_gpu.py:2111-2116`).
   - Aucune boucle Python lente sur le chemin chaud CUDA.
   - À `step 0` (`mbs=8, T=4096, p_0=0.5`, `m_real ≈ 16,384`), estimation VRAM totale : `~18–23 GiB` (passe sur A100-40GB ; `~25–28 GiB` si `p → 1`).
   - Voir **High #2** (`_choose_bucket` saut `4096 → 8192`) et **Medium #3** (`_chunked_ce_per_token`).

4. **Parité `step_decode` co-mobile RBW + ZOH — CONFORME**
   - `Loxo-Rel` par séquence active (`m_rot` tourné exactement de `pos1 = 1` uniquement sur les lignes `z_t == True`, `oracle/meta_klein_gdn.py:594-605, 1436-1446`).
   - `prev_h_enc` initialisé à `0` (`oracle/meta_klein_gdn.py:1381`), `last_delta_m` initialisé à `0` (`L1382`), états `S` maintenus en `float32` (même si `dtype=torch.bfloat16` passé à `init_decode_states`).
   - `0 FLOP` Macro quand `n_fired == 0` (`L1432-1434`).
   - Gestion correcte `B == 1` et `B > 1` (y compris `n_fired == 1` en `B > 1`, `token_ids` 1D et 2D). Parité FP32 vérifiée `< 1e-4`.

5. **CLRS `T8_meta_klein_gdn_fp` — CONFORME AVEC 1 ASYMÉTRIE `Medium` (#4) ET 1 GARDE `Medium` (#5)**
   - `S_macro` conservé dans le graphe autograd sur `r=1`, `read_only=True` sur `r=2..K`, y compris quand `k_it=8, grad_iters=6` (`warm=2`, vérifié empiriquement : `macro.0.w_k.grad = 0.0348`, `router.b_gate.grad = 0.2859`).
   - `b_alpha = linspace(-2.0, -8.0, H)` et tête DC `omega_mask[-1] = 0.0` (`raw_omega[h-1] = -20.0`).
   - Perte Énergie Libre complète avec `full_targets` masqués `-100` sur les arêtes, warmup `lambda_c_eff`, et `m.lam_fp * vel_q`.
   - Note sur `loss_fe` `.mean()` vs `1 / N_valid` : voir **Medium #4**.

6. **Fairness & zéro rustine — CONFORME**
   - Zéro seuil arbitraire, zéro ratio cible `1/8`, zéro `RMSNorm`, zéro `conv1d`, budgets iso-paramètres exacts (`-0.11 %` Prose, `-0.76 %` CLRS vs `T0` / `-0.33 %` vs `T7`). Tests `N0` tous non vacuous.

---

## 3. Findings classés par sévérité

**Blocker : aucun.**

### High

#### [H1] Preflights CUDA `fla` varlen limités à `m_pad = 64` (1 seul chunk) et incomplets sur `pad == 0` / `len == 1`
- **Fichiers & lignes** :
  - `oracle/test_meta_klein_gdn.py:290-303` (`m_pad=64, cu=[0, 12, 29, 64]`)
  - `oracle/bench_bw_vmf_prose_n2_gpu.py:1433-1488` (`m_pad=64, cu=[0, 17, 48, 64]` ; `m_probe` à `B=2, T=24` ne vérifie pas `torch.isfinite(p.grad)`)
  - `oracle/bench_bw_vmf_clrs.py:536-578` (`m_pad=64, cu=[0, 18, 44, 64]`)
- **Preuve** : `chunk_size` de `fla` vaut `64`. Les 3 sondes CUDA ne dépassent jamais `64` tokens packés : le chemin récurrent inter-chunks (`chunk_fwd_h` / `chunk_bwd_dhu`), le cas `pad == 0` (`N_seqs == n_active`), le cas d'une séquence active de longueur `1` (`k_s = v_s = beta_s = g_s = 0` sur toute la séquence) et le cas `g_s == 0` sur un Dummy Tail long (`fla` issue #389) ne sont pas exercés avant le lancement de l'entraînement alors que Prose traite `m_real ≈ 4 096–16 384` (`64–256` chunks) et CLRS `m_real ≈ 700–1 408` (`11–22` chunks).
- **Correctif précis** : dans `_check_meta_klein_gdn_fla_varlen_parity_cuda`, `_check_meta_klein_gdn_fla_varlen_clrs_cuda` et `test_varlen_edge_cases_and_fla_parity`, tester en plus :
  1. multi-chunk avec longueur `1` et Dummy Tail : `m_pad=256, cu=[0, 1, 70, 150, 256], n_active=3` (`fwd`, `final_state`, `bwd`) ;
  2. sans Dummy Tail : `m_pad=128, cu=[0, 64, 128], n_active=2` (`pad == 0`) ;
  3. vérifier `all(torch.isfinite(p.grad).all() for p in m_probe.parameters() if p.grad is not None)` sur `m_probe` dans `bench_bw_vmf_prose_n2_gpu.py`.

#### [H2] Saut de bucket `2×` (`4096 → 8192`) exécutant les 6 blocs Macro complets sur les tokens dummy
- **Fichiers & lignes** : `oracle/meta_klein_gdn.py:81, 171-176, 901, 916-940` et `oracle/meta_klein_gdn.py:499-535, 666-690`.
- **Preuve** : `_choose_bucket` arrondit à la puissance de `2` suivante jusqu'à `8192` (`4097 → 8192` à `mbs=8, T=4096, p=0.125` ; `1025 → 2048` sur CLRS `B=32`). `real_mask` annule `psi_rot, phi_rot, v, c_write` pour `rbw_gdn_varlen_scan`, mais les `pad` tokens dummy (`4 095` sur Prose) traversent malgré tout les `6` blocs Macro (`w_q/k/v/o/gates`, `compute_phi` BF16, `exp_sphere`, `log_sphere`, et FFN SwiGLU Klein `d_ff=1248` en FP32), soit jusqu'à **`2×` de FLOPs et VRAM Macro gaspillés** autour de la cible de compression `8×`.
- **Correctif précis** :
  - *Minimal* : remplacer les paliers puissance de `2` par un arrondi direct au multiple de `64` (`((m_real + 63) // 64) * 64`), puisque `_apply_rbw_gdn_varlen_fla` est déjà `@torch.compiler.disable` et utilise `cu_seqlens` (au plus `63` tokens dummy au lieu de `4 095`).
  - *Optimal* : garder `st_cur` à `[1, m_real, H, d_s]` dans les projections/FFN Macro et ne padder à `m_pad` que l'entrée/sortie de `rbw_gdn_varlen_scan`.

---

### Medium

#### [M1] `_chunked_ce_per_token` retient tous les chunks `[B*T, V]` FP32 dans l'autograd
- **Fichiers & lignes** : `oracle/bench_bw_vmf_prose_n2_gpu.py:164-174, 1887`.
- **Preuve** : sans `torch.utils.checkpoint` (même conception que `_uvm._chunked_ce`), les `16` chunks `F.cross_entropy(lg.float(), ...)` (`[2048, 8192]` FP32) conservent leurs buffers `lg.float()`/`log_softmax` simultanément jusqu'au backward (`~1–2 GiB` à `mbs=8`, `~2–4 GiB` à `mbs=16`, portant le pic estimé vers `50–58 GiB` si `p → 1` sur A100-80GB). Parité de mesure VRAM préservée avec les autres bras (`_uvm._chunked_ce`), mais marge réduite à grand `mbs`/`p`.
- **Correctif précis** : envelopper chaque chunk dans `torch.utils.checkpoint.checkpoint` (ou calcul manuel du gradient cross-entropy chunk par chunk) pour borner la VRAM CE à `O(ck * V) ≈ 64 MiB`.

#### [M2] Déséquilibre d'échelle `1/N_valid` vs `1/(B*T)` dans `loss_fe` sur `CLRS`
- **Fichiers & lignes** : `oracle/meta_klein_gdn.py:1048-1065`, `oracle/bench_bw_vmf_clrs.py:746-763`.
- **Preuve** : fidèle à la lettre de `reviews/meta_klein_gdn_neon_audit.md` §5.3.6, mais sur `CLRS` (`N_QUERIES=8, T=44`, `T/Q = 5.5×`, et `2×–4×` pendant le curriculum `n_a=8..24`), `loss_nll`, `loss_base` et `loss_sf` sont divisés par `N_valid = 8*B`, tandis que `loss_fe` est moyenné par `.mean()` = `1 / (B*T)`. La pression de compression sur les arêtes face au gradient Canal 2 des requêtes est donc `5.5×` plus faible que sur Prose (`λ_c` effectif `≈ 0.0073` nat au lieu de `0.04` nat).
- **Correctif précis** : documenter ce facteur `T/Q` dans l'interprétation de `p_mean` sur `CLRS` (ou diviser `loss_fe` par `n_valid` si l'on souhaite une calibration stricte en nats/token prédit).

#### [M3] `forward_equilibrium(..., grad_iters=0)` laisse `logits.requires_grad=True` hors `torch.no_grad()`
- **Fichiers & lignes** : `oracle/meta_klein_gdn.py:1244-1275`.
- **Preuve** : vérifié empiriquement (`k=4, g=0` sans `torch.no_grad()` : `lq.req_grad=True`, `macro.0.w_k.grad=None`, mais `enc`/`dec`/`head` restent dans le graphe autograd). Sans impact sur `bench_bw_vmf_clrs.py` (tous les appels `grad_iters=0` sont dans `with torch.no_grad():`).
- **Correctif précis** : entourer le corps de `forward_equilibrium` par `contextlib.nullcontext() if g_it > 0 else torch.no_grad()`.

#### [M4] Deux graph breaks contigus sous `torch.compile` (`xg ≥ 1` attendu sur Prose)
- **Fichiers & lignes** : `oracle/meta_klein_gdn.py:856, 963`, `oracle/bench_bw_vmf_prose_n2_gpu.py:1829, 1941`.
- **Preuve** : testé empiriquement sur CPU : `unique_graphs` passe de `3` (warmup step 0) à `4` (step 1, spécialisation dynamique de `M_real`) puis reste stable à `4` (`xg = 1` en régime permanent, zéro runaway). Toutefois `_run_macro_varlen` et `_build_delta_table` sont tous deux décorés `@torch.compiler.disable` et appelés dos à dos (2 graph breaks au lieu d'1).
- **Correctif précis** : calculer et retourner `delta_table` directement depuis `_run_macro_varlen` (hors boucle `forward_equilibrium`, ou via un booléen `return_delta_table=True`) pour diviser par 2 le nombre de graph breaks.

---

### Minor

#### [m1] Écart documentaire `d_ff` vs `reviews/meta_klein_gdn_neon_audit.md` §5.2
- **Fichiers & lignes** : `oracle/meta_klein_gdn.py:96-130`.
- **Détail** : §5.2 supposait `2*H` portes sans `p_rkhs` (`d_ff=(640, 1024)` / `(128, 256)`). Le vrai `KleinGDNLayer` ayant `3*H` portes (`alpha, beta, g_o`) + `p_rkhs`, l'implémentation ajuste à `d_ff=(640, 1248)` (`35,481,516` Prose) et `(224, 256)` (`2,555,763` à `V=64`, `2,588,531` à `V=128`, `2,534,131` total CLRS `V=8`). Budgets iso-paramètres exacts respectés ; mettre à jour la note dans §5.2 si l'on archive la spec.

#### [m2] Pas de quantification BF16 (`0.0625`) sur `w_gates` autour de `b_alpha = -8.0` sous autocast
- **Fichiers & lignes** : `oracle/meta_klein_gdn.py:519-526`.
- **Détail** : `self.w_gates(x_in)` est calculé sous autocast BF16 avant `.to(wd)` (`float32`), soit un pas BF16 de `0.0625` près de `-8.0` (représentation exacte de `-8.0`, mais quantification grossière des petites mises à jour). Comportement identique à `oracle/klein_gdn.py`.

#### [m3] Branche morte `if lp is not None:` sur `CLRS T8`
- **Fichiers & lignes** : `oracle/bench_bw_vmf_clrs.py:764-767`, `oracle/meta_klein_gdn.py:1280`.
- **Détail** : `logits_prev` est toujours `None` dans `MetaKleinGDNLM.forward_equilibrium`. Contrairement à `T1..T7` (moyenne `k_it` et `k_it - 1`), `T8` ne supervise que `k_it` (légère asymétrie conservatrice pour `T8`).

#### [m4] Diagnostics Macro approximés sur `st_enc` dans `_bw_prose_diagnostics`
- **Fichiers & lignes** : `oracle/bench_bw_vmf_prose_n2_gpu.py:1665-1675`.
- **Détail** : évalue `blk.mem.inspect_batch` sur `st_enc` brut pour les 6 couches Macro (sans chaîner `blk` ni filtrer `z_t == 1`, et hors `autocast`). À corriger si l'on compare les portes Macro couche par couche.

#### [m5] `pre_st.step` partagé sur le batch dans `step_decode`
- **Fichiers & lignes** : `oracle/meta_klein_gdn.py:1445`.
- **Détail** : `KleinGDNState.step` s'incrémente globalement sur tout le batch même pour les séquences `z_t == False`. Sans impact numérique car `step_decode_rbw` n'utilise pas `pre_st.step` (rotation fixe `pos1 = 1` sur lignes actives).

#### [m6] Marge temps fragile de `test_emergent_adaptive_rate_cpu` (`12.74s < 15.0s`) & test `B=2` RBW absent
- **Fichiers & lignes** : `oracle/test_meta_klein_gdn.py:67-105, 508`.
- **Détail** : `assert elapsed < 15.0` laisse `2.26s` de marge sur CPU au repos. Par ailleurs, `test_zero_double_counting_rbw` pourrait inclure `B=2` (vérifié ici à `0.0` exact).

---

## 4. Verdict final

**NO-GO** (temporaire — **zéro `Blocker` mathématique/autograd/CPU**).

Passer immédiatement à **GO** pour le lancement A100 Colab dès application des **2 correctifs ciblés `High` (< 30 lignes au total)** :
1. **[H1]** Étendre les 3 sondes CUDA `fla` varlen au multi-chunk (`m_pad=256, cu=[0, 1, 70, 150, 256], n_active=3`), à `pad == 0` (`m_pad=128, cu=[0, 64, 128]`) et au check `isfinite(p.grad)` de `m_probe`.
2. **[H2]** Remplacer les paliers puissance de `2` de `_choose_bucket` par un arrondi direct au multiple de `64` (ou ne padder que l'appel `rbw_gdn_varlen_scan`) pour éliminer jusqu'à `2×` de gaspillage FLOPs/VRAM dans les blocs Macro.
