# Audit adversarial pré-GPU — `G1-Klein-GDN` (`klein_gdn_pre_gpu_xhigh`)

**Périmètre (lecture seule)** : `oracle/klein_gdn.py`, `oracle/test_klein_gdn.py`, `git diff oracle/bench_bw_vmf_prose_n2_gpu.py oracle/bench_bw_vmf_clrs.py` (+ dépendances vérifiées : `oracle/exp_harness.py`, `oracle/fast_optim.py`, `oracle/sl2c_spinor.py`, `oracle/bench_unified_vs_modded_n2_gpu.py`, `oracle/bench_multiplier_n2_gpu.py`, `oracle/bench_mars_a100_n2.py`, `oracle/householder_wy.py`).

**Note d'environnement** : `torch 2.15.0+cpu`, **`fla` absent en local** (`No module named 'fla'`) — la conformité du contrat `fla.ops.gated_delta_rule.chunk_gated_delta_rule` a été vérifiée contre la documentation publique `fla-org/flash-linear-attention` et l'appel existant dans `oracle/householder_wy.py:1112-1138`. Les 5 tests `N0` passent via `uv run --project oracle python` (`pytest` absent du venv `oracle`, `torch` absent du `.venv` racine).

---

## Verdict : **NO-GO** avant correctifs ciblés

Les fondations mathématiques de la récurrence `WY`, de la rotation co-mobile `step_decode` (`M_t = S_t R(omega_h t)`), du routage `_ProseMuonAdamW` (`107/107` tenseurs), de l'appariement iso-params (`G1 = 35,619,152` vs `A0 = 35,521,296`, `+0.275 %` ; `CLRS T7 = 2,557,977` vs `T6 = 2,559,907`, `-0.075 %`) et du schedule `--max-tokens` sont sains. Quatre défauts **High** doivent toutefois être corrigés avant le run A100 (en particulier sur A100-40GB, reprise multi-tronçons, `expand_capacity` sur `d_ff`, et préflight `CLRS`).

---

## 1. Constats par sévérité

### High

- **H1 — Corruption silencieuse en reprise `forward_with_state` (désalignement de repère + `positions` remis à 0)** — `oracle/klein_gdn.py:614, 636-659`
  - `KleinGDNState` documente `M_t = S_t R(omega_h t)` mais ne porte aucun indicateur de repère. `forward_with_state(..., read_only=False)` retourne **`S_{T-1}` (repère labo)**, pas `M_{T-1}`. Pourtant les lignes 637–646 désrotatent systématiquement `cur.m_mat` par `R(-omega_h (cur.step - 1))` dès `cur.step > 0` (double désrotation si l'on repasse `s1`), **et** la ligne 614 génère toujours `positions = torch.arange(seq_len)` depuis `0` au lieu de `cur.step`.
  - **Preuve empirique** (`d=64, H=4, D=32, T=48` coupé à `24`, `raw_omega=2.0`, `bias_b=1.0`, `use_fla=False`) :
    - erreur relative en repassant `s1` brut (labo) : **`0.5573`** (`55,7 %`) ;
    - erreur relative même après `prefill_to_comoving(s1)` : **`0.4882`** (`48,8 %`).
  - *Impact immédiat* : inactif pour `k_train=1` en prose (`cur.step==0`), `prefill_decode_states -> step_decode`, et `read_only=True` en CLRS (`r>=2`), mais casse toute continuation chunkée / mémoire persistante inter-fenêtres.
  - *Correctif* : unifier le repère stocké dans `KleinGDNState` (ou champ explicite `is_comoving: bool`) et calculer `positions = cur.step + torch.arange(seq_len, ...)`.

- **H2 — Risque OOM A100-40GB + goulot FP32 dans `compute_phi` + `mbs_bm=16` figé en preflight** — `oracle/klein_gdn.py:517-527`, `oracle/bench_bw_vmf_prose_n2_gpu.py:1248-1255, 1779-1783`
  - `compute_phi` force `uw`, `p1`, `p2`, `z1`, `z2`, `tanh(z1)`, `tanh(z2)`, `psi`, `phi`, `psi_rot`, `phi_rot` en **FP32** (`wd = float32`), court-circuitant totalement `autocast(bfloat16)`. Les deux `torch.einsum("bthd,hmd->bthm", ...)` tournent donc en FP32/TF32 au lieu de Tensor Cores BF16.
  - Estimation VRAM pour `8` couches sans gradient checkpointing :
    - `B*T = 65,536` (`mbs=16, T=4096` ou `mbs=4, T=16384`) : `compute_phi` FP32 seul = **`16.00 GiB`** (sauvegardes `z1, z2, tanh(z1), tanh(z2)` pour `q` et `k`), `psi/phi/psi_rot/phi_rot` = **`8.00 GiB`**, `fla` `chunk_h` BF16 = `1.00 GiB`, total plancher ≈ **`33.44 GiB`** *avant* poids, optimiseur, `_rotate_vec_partial`/`exp_sphere`/`log_sphere` et tampons `torch.compile`/Inductor.
    - `bench_bw_vmf_prose_n2_gpu.py:1780-1783` plafonne `mbs_arm <= 8` sur `< 45 GB` **uniquement pour `A8_bw_vmf_chunk_8l`**, pas pour `G1_klein_gdn_8l` (à `T=4096`, `G1` lance `mbs=16` sur A100-40GB → OOM probable). De plus, `_check_klein_gdn_fla_parity_cuda` code en dur `mbs_bm=16, T=4096` même si l'utilisateur passe `--micro-batch-size 2 --seq-len 16384`.
  - *Correctif* : ajouter `G1_klein_gdn_8l` au plafond `mbs_arm` sur `<45 GB` (ex. `min(mbs_arm, 8)` à `4K`, `<=2` à `16K`), paramétrer `mbs_bm` dans le preflight, et passer les projections `einsum` de `compute_phi` en `mm_dtype` (BF16 sous autocast) tout en gardant la normalisation/tanh en FP32 si souhaité (après mesure de parité).

- **H3 — `expand_capacity(new_d_ff > old_d_ff)` non zéro-choc à l'échelle entraînée** — `oracle/klein_gdn.py:768, 1222-1231`
  - Les nouveaux neurones `old_ff:target_ff` de `ff_gate` et `ff_up` sont initialisés à `N(0, 0.02^2)` (non nuls). Dans `_apply_ff`, `h_klein = h_ff_f * torch.rsqrt(1.0 + h_ff_f.pow(2).mean(dim=-1, keepdim=True))` change à la fois le dénominateur (`old_ff -> target_ff`) et le numérateur (`+ sum(h_new^2)`), perturbant l'échelle des **anciens** neurones.
  - **Preuve empirique** (poids `ff_*` multipliés par `5`, `d_ff: 128 -> 192`) : **`|Δlogits| max = 5.4216e-3`** (erreur relative **`7.70e-3`**), contre `0.0000e+00` pour `new_n_heads=6` seul. `test_n0_5` ne détecte rien car à l'init `std=0.02`, `mean(h_ff_f^2) ≈ 1e-5`.
  - *Correctif* : figer la constante de normalisation radiale sur `d_ff_ref` initial (ou `sum / old_ff` + initialisation à 0 de `ff_up[old_ff:]` pour préserver le choc nul exact).

- **H4 — Routage optimiseur `CLRS` incohérent (`p_rkhs` et `w_gates.weight` avec `weight_decay=0.01`) + absence de preflight `fla` sur `T7_klein_gdn_fp`** — `oracle/bench_bw_vmf_clrs.py:396-455, 480`, `oracle/exp_harness.py:67-68`
  - `exp_harness.build_adamw_groups` place tout tenseur `ndim >= 2` dans `decay` (`weight_decay=0.01`). Vérifié empiriquement sur `T7_klein_gdn_fp` :
    - `backbone.blocks.{0,1}.mem.p_rkhs` `(5, 2, 128, 64)` `ndim=4` → **`decay=True`** (alors que `_ProseMuonAdamW` route `.p_rkhs` vers `adam_gates` avec `wd=0.0` et `lr_g = 0.5 * lr_adam_base`). La décroissance de `||P_h||` réduit implicitement la température effective `tau * ||P_h||`.
    - `backbone.blocks.{0,1}.mem.w_gates.weight` `(15, 320)` `ndim=2` → **`decay=True`** (contre `wd=0.0` en prose).
  - `_preflight` dans `bench_bw_vmf_clrs.py` n'exécute aucune vérification de parité `fla` pour `T7_klein_gdn_fp` (`K=128, V=64, H=5` impair, `T=44 < chunk_size=64`), uniquement `_check_triton_parity_cuda` pour `T3/T4/T5`.
  - *Correctif* : exclure `p_rkhs` (et aligner `w_gates.weight` selon choix documenté) du `weight_decay` dans `bench_bw_vmf_clrs.py`, et ajouter un check `fla` (`K=128, V=64, H=5, T=44, chunk_size=64`) dans `_preflight` quand `T7_klein_gdn_fp` est sélectionné.

---

### Medium

- **M1 — Angles morts du preflight `_check_klein_gdn_fla_parity_cuda`** — `oracle/bench_bw_vmf_prose_n2_gpu.py:1183-1245`
  - `fwd_s_abs` est calculé et loggé (ligne 1203) **mais non vérifié** dans l'assertion ligne 1219 (`fwd_y_abs >= 2e-2 or max(bwd_rel.values()) >= 5e-2`).
  - `b0 = 2 * sigmoid(randn - 1.5)` (moyenne `0.36`, seulement ~`6,7 %` > `1.0`) et `g0 = -softplus(randn - 3.0)` (moyenne `-0.05`) n'éprouvent ni `beta -> 2.0` ni forte décroissance `g << 0`, ni `T` non multiple de `64`, ni `s0=None`, ni `n_h=8` ou `5`.
  - Le test CUDA `step_decode` (ligne 1225) est exécuté avec **`use_fla=False`**, donc jamais contre le chemin `fla` + `prefill_to_comoving`.

- **M2 — Biais d'évaluation `W8A8` : `p_rkhs` (`1,048,576` params, `2,94 %` de `G1`) non quantifié** — `oracle/bench_unified_vs_modded_n2_gpu.py:103`, `oracle/klein_gdn.py:488`
  - `_eval_w8a8` quantifie uniquement les `nn.Linear` (hors `head`). Vérifié empiriquement en configuration GPU :
    - `A0_modded_gpt_sota` : seuls **`768`** paramètres non-`Linear` `>=2D` sont sautés (`8 × ve_gate [8, 12]`).
    - `G1_klein_gdn_8l` : **`1,048,576`** paramètres non-`Linear` `>=2D` sont sautés (`8 × p_rkhs [8, 2, 128, 64]`, soit **`2,94 %`** du modèle), et les activations d'entrée/sortie de `compute_phi` ne sont pas quantifiées A8. Cela favorise légèrement `w8a8_delta_bpb` de `G1` tant que `p_rkhs` reste en `nn.Parameter` brut non couvert par `_eval_w8a8`.

- **M3 — Initialisation `beta` très conservatrice sur les têtes `NoPE` en `CLRS` (`H=5`) et gradient `raw_omega` figé** — `oracle/klein_gdn.py:382-422`
  - Pour `H=5` (`n_nope=2, n_rot=3`), vérifié empiriquement :
    - `g_omega = [6.14e-6, 6.14e-6, 0.0500, 0.2121, 0.9000]` (`sigmoid'(-12.0) = 6.14e-6`, têtes `NoPE` quasi figées ; dérive `angle@16K = 0.1007 rad`, `angle@128K = 0.8053 rad`).
    - `hl_init = [4096, 262144, 16, 128, 1024]`, `alpha_init = [0.9998, 1.0000, 0.9576, 0.9946, 0.9993]`.
    - `beta_init = [0.0586, 0.0586, 0.3649, 0.3649, 0.3649]` : sur des séquences `CLRS N=36` (`T=44`), les 2 têtes globales `NoPE` écrivent initialement très faiblement (`0.0586`), ralentissant la phase initiale d'apprentissage associatif (même si `bias_b` reste entraînable sans `weight_decay`).

- **M4 — Zones non couvertes / fragilités des 5 tests `N0`** — `oracle/test_klein_gdn.py`
  - `test_n0_1` (solide : FP64/FP32, `T=147`, `beta in (0,2)`, 6 gradients, invariance `chunk_size`, parité `step_decode` et causalité) : ne teste pas la continuation `forward_with_state(x2, s1)` (d'où H1 manqué) ni `use_fla=True`.
  - `test_n0_2` : `Zipf 4K` utilise un routage oracle par tête (`beta_com=0.005`, `beta_rare=0.95`, `0.0` ailleurs, `g=0.0`) ; `CLRS` force `beta=1.0, g=0.0` sans `w_q/w_k`. *(Contrôle indépendant vérifié : `Klein-Hadamard phi` `acc=1.0000, cos=0.8242` bat bien le relèvement linéaire orthogonal `D=128` `acc=0.9444, cos=0.6145`, donc le gain `N0-2` n'est pas dû au seul doublage de dimension.)*
  - `test_n0_3` : ratio `|g(p_rkhs)|/|g(w_k)| = 0.0254 / 0.0369 = 0.689` sain, mais `INT8` n'est testé que sur `phi` à l'init (ni `p_rkhs`, ni `psi_rot/phi_rot`, ni post-entraînement).
  - `test_n0_4` : `forward_adaptive(..., eps_halt=0.0)` ne déclenche jamais l'arrêt précoce *(contrôle indépendant vérifié : `eps_halt=10.0` s'arrête proprement à `k_used=2` avec écart `0.0` vs `forward_equilibrium(k_iters=2)`)* ; pas de test de gradient à travers `read_only=True` ; le seuil CPU `t_ro_per_pass < 0.35 * t_r1` (3 répétitions `perf_counter`) peut devenir instable sous charge.
  - `test_n0_5` : `expand_capacity` testé uniquement sur poids `std=0.02` non entraînés (d'où H3 manqué) ; la boucle `for seq_len_t in (4096, 8192, 131072)` ré-enveloppe le même tenseur `s.m_mat` sans exécution (tautologique).

---

### Minor

- **m1 — Appel dupliqué `_eval_nll_by_chunk_pos`** — `oracle/bench_bw_vmf_prose_n2_gpu.py:1644-1645` (pré-existant) : la ligne 1645 écrase `chunk_size=cs_eval` par `64` et gaspille une passe de validation complète (`ew=16`) par bras.
- **m2 — `s0` nul explicite transmis à `fla`** — `oracle/klein_gdn.py:307, 635, 656` : quand `cur.step == 0` (`k_train=1`), passer `s0=None` à `_apply_klein_gdn_fla` évite la lecture/allocation de `h0` et du gradient `dh0` dans `fla`.
- **m3 — Cas limites de `--max-tokens` et `_probe_inference_all`** — `oracle/bench_bw_vmf_prose_n2_gpu.py:1575-1622, 1779-1783` : le schedule `_wsd_sqrt_lr(prog)` et les seeds sont équitables face à `A0_modded_gpt_sota` lorsque `eff % (mbs_arm * sl) == 0`. En cas de non-divisibilité, `ga = max(1, eff // (mbs * sl))` tronque silencieusement les tokens/pas ; si `mbs_arm` diffère entre bras, la consommation RNG de `torch.randint(..., (mbs,))` se décale légèrement ; `ctxs=(4096, 8192)` reste figé même pour `--seq-len 16384`.
- **m4 — Granularité `inspect_batch` & sauts de graphe Dynamo** — `oracle/klein_gdn.py:298, 704` : `@torch.compiler.disable` introduit 1 coupure de graphe par couche (8 au total, attendu pour `fla`). `inspect_batch` agrège `alpha, beta, g_o` en moyenne globale, masquant la spécialisation `NoPE` vs `Loxo-Rel`.
- **m5 — Précision d'éval `CLRS` et `w_q/w_k` sous Muon** : en `CLRS eval`, les couches linéaires tournent en FP32 tandis que `fla` caste `q, k, v` en BF16. Sous Muon en prose (`lr_muon=0.02, rms_scale=1.0`), `w_q/w_k` à `std=0.5` ont un pas relatif `0.02 / sqrt(512) / 0.5 ≈ 0.18 %/pas`, bien aligné avec `p_rkhs` sous `adam_gates` (`lr=1.5e-3`, RMS `1.0` → `0.15 %/pas`), tandis que `w_v` (`0.02204`) et `w_o` (`0.00499`) correspondent à `A0` (`0.02207`, `0.00500`).

---

## 2. Vérifications exécutées

- Contrat `fla.ops.gated_delta_rule.chunk_gated_delta_rule` : formes `[B, T, H, K]`, `[B, T, H, V]`, `g/beta [B, T, H]`, `initial_state = s0.transpose(-1, -2)` (`[B, H, K, V]` FP32), `scale=1.0`, `use_qk_l2norm_in_kernel=False`, `output_final_state=True`, `q/k/v` BF16, `g/beta` FP32 alignés avec `oracle/householder_wy.py:1112-1138`. *(Non exécutable en local faute de `fla` — à revalider en preflight CUDA avec H4 + M1 corrigés.)*
- `uv run --project oracle python` :
  - 5/5 tests `oracle/test_klein_gdn.py` : **PASS** (`N0-1` à `N0-5`).
  - Comptes de paramètres GPU : Prose `A0=35,521,296`, `A8=35,520,912`, `G1=35,619,152` (`107/107` tenseurs routés) ; CLRS `T0=2,553,454`, `T1=2,561,600`, `T6=2,559,907`, `T7=2,557,977`.
  - Preuves empiriques des constats H1 (`0.5573` / `0.4882`), H3 (`5.4216e-3`), H4 (`p_rkhs` `decay=True`), M2 (`1,048,576` vs `768` params hors `nn.Linear`), M3 (`beta=0.0586` `NoPE`), M4 (`ad_hi k_used=[2,2,2]` vs `eq2` `0.0`, contrôle linéaire `D=128` `0.9444`/`0.6145`).
- Aucun fichier de code modifié (`git status -s` identique à l'état initial hors ce rapport).
