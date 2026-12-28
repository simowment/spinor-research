# Verdict pré-GPU : **NO-GO** (en l'état)

**Résumé exécutif :**
Sur le plan purement **ingénierie / implémentation** (noyaux Triton B1, indices `int64`, gradients analytiques Option B, CUDA Graph, `saved_full`/`saved_tail`, parité `step_decode`, preflight), le diff est **propre et numériquement exact** (0 bug d'aliasing, 0 erreur de signe, 0 mismatch d'index).

En revanche, il existe **1 défaut algorithmique bloquant** dans la sémantique de `w_birth = (M @ W_birth) / s` combinée à l'Éq. 3 (`l_rev_exc`) : toute fusion intra-bloc (`p_loc`) sur un cluster né dans le même bloc **auto-évince le token fondateur** et **empêche le compteur `c_new` de dépasser `~1.0` sur le bloc 0** (où `p_mem == 0` impose identiquement `w_birth == w_assign`). Lancer un run coûteux A100-80GB (Prose 4K + CLRS N=36) avec ce biais invaliderait l'ablation de l'Étape 1.

---

## Liste des constats classés par sévérité

### BLOQUANT

#### 1. Auto-éviction intra-bloc des clusters naissants et effondrement du compteur CRP sur le bloc 0 (`bw_vmf_chunk.py` + `bw_vmf_kernels.py`)

- **Où :** `_bw_vmf_monotone_assign_with_m`, `_bw_vmf_chunk_core`, `_bw_vmf_chunk_post_assign`, `_nilp_assign_fwd_ref`, `_bw_vmf_nilp_assign_fwd_kernel`.
- **Cause :** Le diff calcule `w_birth = (M @ (p_birth * b_oh)) / s` puis injecte `a_evict = (g_eff * w_birth).clamp(0, _WRITE_CAP)` dans `log_stay = -(a_f * g_eff) + log1p(-a_evict)`, qui entre **à la fois** dans `beta_old` (éviction du passé `k_prev`) **et** dans `l_rev_exc` (décroissance des tokens antérieurs $j < i$ du **même bloc**).
- **Conséquences prouvées :**
    1. **Bloc 0 de toute séquence (`c_prev == 0` $\implies$ `p_mem == 0`) :** on a `x_mem == 0`, donc **`w_birth == w_assign` identiquement pour les 64 tokens**. L'Éq. 3 devient $c_{t,m} = (1 - a_{t,m}) c_{t-1,m} + a_{t,m}$ avec $c_{0,m} = 0$, ce qui borne **`c_new <= 1.0` partout** (quelle que soit la taille du cluster) au lieu de compter les occurrences pour le prior CRP $\log c_m$.
    2. **Tout cluster né intra-bloc (tous blocs confondus) :** si un token fondateur $j$ naît sur le slot $m$ (`p_birth[j] ≈ 0.95`) et que 3 tokens $j+1, j+2, j+3$ fusionnent sur lui via `p_loc` (`p_loc[i, j] ≈ 0.95`, `p_birth[i] ≈ 0.05`, avec `g_eff ≈ 0.88` à `gate_bias=2.0`), la propagation par $M = (I-R)^{-1}$ donne `w_birth[i, m] ≈ 0.95` pour chaque fusion. Résultat :
          - **Ancien code (`p_birth * w_assign`) :** poids `w_eff[:, m] = [0.740, 0.732, 0.763, 0.794]`, `c_new = 3.03` (mais fuite inter-slots sur $m' \ne s_j$).
          - **Ce diff (`(M @ W_birth) / s`) :** poids `w_eff[:, m] = [0.0073, 0.0336, 0.1634, 0.7942]`, `c_new = 0.999` — le token fondateur $j$ est rasé à **0.73 %** de poids !
          - **CRP séquentiel exact (`cs = 1`) / `p_birth * b_oh` :** poids `w_eff[:, m] = [0.836, 0.794, 0.794, 0.794]`, `c_new = 3.22`, **zéro** fuite inter-slots (`beta_old[m'] = 1.0`).
- **Correctif recommandé :**
  Remplacer l'éviction par l'événement de naissance direct **`w_birth_direct = p_birth.unsqueeze(-1) * b_oh`** (sans multiplication par $M$).
    - Parité exacte avec le CRP séquentiel `cs=1` : seul le token qui naît évince l'ancien slot $m$ ; les tokens suivants qui fusionnent via `p_loc` accumulent le centroïde et font croître `c_new` ; zéro fuite sur les slots $m' \ne s_i$.
    - **Double bonus perf/VRAM :** supprime les 2× FLOPs supplémentaires de B1 (`_d32` sur `pb` en fwd et 2 `_d32` en bwd), réduit la pression registres de B1 bwd, et évite de sauvegarder un tenseur FP32 `[n_full, BH, 64, 64]` (`w_birth`) dans `saved_full`.

(Note : si vous souhaitiez explicitement que `M @ W_birth` renforce l'éviction de `k_prev`, il faudrait alors séparer `log_stay_past` pour `beta_old` et `log_stay_intra` pour `l_rev_exc` — mais même sur `beta_old`, `p_birth * b_oh` reste plus fidèle au CRP séquentiel.)

---

### MOYEN

#### 2. Pression registres élevée dans `_bw_vmf_nilp_assign_bwd_kernel` (`oracle/bw_vmf_kernels.py:305-333`)

- **Constat :** À `num_warps=4` (128 threads/CTA), chaque tuile `[64, 64]` FP32 consomme `4096 / 128 = 32` registres/thread.
    - Dans le backward Triton, **`gw, gwb, wf, wbf, xf`** sont tous vivants simultanément au calcul de `dot_gw` (5 × 32 = **160 regs/thread**), puis `wbf, xf, d_gx_birth, mt, g_pm` lors du premier `_d32` (160 regs + accumulateurs/temporaires de `tl.dot`), puis `xf, g_pm, d_gp, x_birth` sur les deux derniers `_d32`.
    - Le pic dépasse probablement le seuil de spilling local-memory (plafond matériel A100 : 255 regs/thread), sans OOM shared memory (~32 KB réutilisés séquentiellement entre les `_d32`), mais avec risque de ralentissement notable par rapport au backward précédent (4 `_d32` au lieu de 2 + spills).
    - De même, dans `_bw_vmf_nilp_assign_fwd_kernel`, les 8 tuiles `[16, 64]` FP32 (`pm0..3, pb0..3`) sont toutes vivantes au bloc 3 (~64 regs/thread + `m4*` + accumulateurs ≈ 95–110 regs/thread, acceptable mais sous-optimal puisque `pb` est 1-hot).
- **Piste simple (si `w_birth` reste dans B1) :** ne pas garder `xf` vivant depuis la ligne 314 (seul le masque booléen `xf > 0.0` est nécessaire tôt ; recharger `x_p` juste avant le dernier `_d32` libère immédiatement 32 regs/thread) et vérifier `b1_triton_bwd_ms` vs `b1_ref_bwd_ms` dans le preflight.

#### 3. Optimiseur CLRS et `.raw_omega` (`oracle/bench_bw_vmf_clrs.py`)

- **Constat :** `.raw_omega` a été ajouté à `gate_suffixes` dans `_ProseMuonAdamW` (`bench_bw_vmf_prose_n2_gpu.py:129`), mais **pas** dans `BoundsMuonAdamW` ni dans `bench_bw_vmf_clrs.py`.
- **Impact :** Si `bench_bw_vmf_clrs.py` utilise `BoundsMuonAdamW` (ou un groupe de paramètres dédié aux paramètres de porte sans weight decay / LR dédié), `.raw_omega` (1D) tombera dans le groupe AdamW par défaut (potentiellement avec weight decay ou LR différent des autres scalaires de tête `.raw_tau`, `.raw_b_null`, `.raw_b_birth`). À vérifier avant le run CLRS N=36.

#### 4. Biais de démarrage à froid (`t = 0`) dans `_eval_nll_by_chunk_pos` (`oracle/bench_bw_vmf_prose_n2_gpu.py:1292-1329`)

- **Constat :** `pos = torch.arange(sl, device=dev) % int(chunk_size)` inclut le **premier bloc froid `t = 0..63`**, en particulier `t = 0` (aucun contexte ni slot mémoire, NLL ~8 nats) dans le bucket `pos0`.
- **Impact :** Sur `sl = 4096` (64 blocs), `t = 0` biaise `pos0` vers le haut d'environ `+0.07` nat par rapport aux vrais bords inter-blocs (`t = 64, 128, ...`), et de `+0.56` nat sur `sl = 512`. Le delta entre deux modèles (`bw_vmf` vs `modded_nanogpt`) sur `pos0` reste juste, mais la lecture intra-modèle `pos0 - pos16_63` surestime artificiellement la discontinuité de bord de bloc.
- **Correctif :** Filtrer `steady = torch.arange(sl, device=dev) >= int(chunk_size)` et intersecter chaque masque avec `steady`.

---

### MINEUR

#### 5. `chunk_size=64` codé en dur à l'appel de `_eval_nll_by_chunk_pos` (`oracle/bench_bw_vmf_prose_n2_gpu.py:1438`)

- `fw["nll_by_chunk_pos"] = _eval_nll_by_chunk_pos(adp, va, sl, dev, ew, chunk_size=64)` ne correspond pas à `chunk_size=16` en mode `--smoke` (ligne 227) ni à un `--chunk-size` personnalisé. Aucun crash (les masques vides retournent `None`), mais passer `chunk_size=getattr(m.cfg, "chunk_size", 64)` éviterait une lecture trompeuse hors `cs=64`.

#### 6. Hypothèse implicite `x_birth >= 0` dans `x_birth = wbf / inv_s` (`oracle/bw_vmf_kernels.py:174, 330`)

- Mathématiquement exact tant que `p_loc >= 0` et `p_birth >= 0` (toujours vrai en sortie de softmax : $M \ge 0 \implies X_{\text{birth}} \ge 0$, et `inv_s >= 1 / max(s_raw, 1e-6) > 0` jamais nul ni infini même quand `s_raw < 1e-6`). En revanche, un test unitaire qui injecterait des `p_birth`/`p_loc` négatifs casserait la reconstruction `wbf / inv_s`. À documenter si des tests aléatoires `randn` étaient un jour ajoutés sur B1.

#### 7. Vérification hors-diff du lancement de `_bw_vmf_nilp_assign_bwd_kernel` (`oracle/bw_vmf_kernels.py:441+`)

- Le hunk du diff s'arrête avant l'appel au noyau dans `bw_vmf_nilp_assign_bwd`. L'ordre de `mats = (g_w_assign, g_w_birth, w_assign, w_birth, m_inv, x_sol)` correspond exactement aux 6 premiers pointeurs du noyau `(gw_p, gwb_p, w_p, wb_p, m_p, x_p)`. Confirmer par le preflight que le lancement utilise bien `*(t.contiguous() for t in (*mats, *vecs))` (comme dans `fwd`).

---

## Audit détaillé par axe demandé

### 1. Noyaux Triton B1 (`oracle/bw_vmf_kernels.py`)

- **Indices mémoire :** `pid` casté en `tl.int64`, `off = pid * 4096 + r[:, None] * 64 + c[None, :]` et `pid * 64 + r` tous en `int64` → **aucun risque d'overflow**.
- **Masques :** Géométrie 64×64 exacte (vérifiée par `_can_triton`), masque triangulaire strict `r[:, None] > c[None, :]` sur `gpl_p`, `c[None, :] == si[:, None]` sur `gpb_p`, `xf > 0.0`, `wbf > 0.0`, `iv < 999999.0` → **OK**.
- **Globales module :** **Aucune** globale Python référencée dans les noyaux (`1e-6` et `999999.0` en littéraux) → **OK**.
- **Exactitude analytique `w_birth` + `x_birth = w_birth / inv_s` :** Vérifiée par dérivation et différences finies (erreur max `~3e-10` sur `g_pm`, `g_pl`, `g_pb`) pour la formule implémentée — sous réserve du **Bloquant #1** sur la sémantique de `w_birth` dans l'Éq. 3.
- **`_invert_unit_lower_block` :** Réécriture out-of-place (`rows` + `torch.cat`) propre et compatible autograd.

### 2. `_ChunkScanGraphRunner` et `_BWVMFChunkAutogradFn` (`oracle/bw_vmf_chunk.py`)

- **Indices `saved_full` / `saved_tail` (19 tenseurs) :**
    - `pre` `[0..7]` (`uh_qkm, u_inv_norm, u_norm_ok, probs_k, a_all, v_hat, sigma_c, g_eff`) — `p_birth` correctement retiré.
    - `B1` `[8..13]` (`m_inv, x_sol, w_assign, w_birth, inv_s, slot_idx`).
    - `post` `[14..18]` (`w_eff, beta_old, inv_nk_norm, c_new, v_new`).
    - Tous les dépaquetages (`all_saved[:14]`, `offset=14`, `n_ctx=19`, `bwd_post_fn`, `bw_vmf_nilp_assign_bwd`, `bwd_pre_fn`, tail et full) sont **100 % alignés**.
- **Arity autograd :** 21 arguments en `forward`, 21 retours en `backward` (chemins Graph et non-Graph), `ctx.needs_input_grad[8]` pointe bien sur `g_omega` → **OK**.
- **Zéro aliasing & CUDA Graph :**
    - `self.dg_omega_out` est initialisé en placeholder sur `self.g_omega_bh` dans `__init__`, puis réassigné à un tenseur distinct (`torch.zeros_like(self.g_omega_bh)`) capturé dans `bwd_graph` (pool partagé), puis `.clone()` avant `lease.release()`.
    - `runner.g_omega_bh` et `runner.phi_rot` sont copiés avant `fwd_graph.replay()`.
    - `_GraphKey` et `_COMPILED_CHUNK_CORE_CACHE` incluent `n_rot_pairs`, garantissant la spécialisation statique de `int(phi_rot.shape[0]) > 0` dans `torch.compile(..., fullgraph=True)`.
    - `self._saved` contient exactement 13 éléments en capture fwd et bwd.
    - `torch.arange(b_len, device=q_c.device, dtype=torch.float32)` avec `b_len` statique se compile sans synchro CPU-GPU dans le CUDA Graph → **OK**.

### 3. Backward analytique Option B et parité `step_decode` (`oracle/bw_vmf_chunk.py`)

- **`_rotate_partial_fwd` / `_rotate_partial_bwd` :**
    - Rotation directe $(r_e, r_o) = (u_e \cos\theta - u_o \sin\theta,\; u_e \sin\theta + u_o \cos\theta)$ préservant la norme unitaire, partie NoPE `u[..., d_rot:]` intacte.
    - Inverse $R(-\theta)$ : $(g_e \cos\theta + g_o \sin\theta,\; -g_e \sin\theta + g_o \cos\theta)$ exact.
    - Signe de $g_\theta$ : $\partial r_e/\partial\theta = -r_o$, $\partial r_o/\partial\theta = +r_e \implies g_\theta = g_o r_e - g_e r_o$ → **exact**.
    - `dg_omega = ((g_theta_q + g_theta_k) * (pos * phi_rot)).sum(dim=(1, 2))` → **vérifié par différences finies à `~1e-9`**.
- **Split `sim_all` :**
    - `s_kq_mem` (NoPE), `s_k_loc` (NoPE, backward symétrisé `g_s_k_loc_mm + g_s_k_loc_mm.transpose(1, 2)` exact), `s_q_loc` (RoPE partiel), recombinaison exacte de `g_uh_q`, `g_uh_k`, `g_uh_m` → **OK**.
- **Parité `step_decode` :**
    - Pour $r > 0$, `uh_q` est tourné à `pos = r` et `uh_lk` sur `pos = 0..r-1` uniquement pour `s_q_loc` ; au flush fin de bloc, `g_omega=g_omega_bh` et `phi_rot=self.phi_rot` sont transmis à `_bw_vmf_chunk_step_impl` → **parité exacte** avec `bw_vmf_chunk_scan`.

### 4. Calibration, `expand_capacity` et scripts benchmark

- **`birth_init=0.0` (`b_birth = 0.0`, $\alpha_{\text{CRP}} = 1.0$) et `alpha_bias_range=(-8.52, -3.89)` :** correspond à $\sigma(-8.52) \approx 2\times 10^{-4}$ ($\sim 5000$ tokens) jusqu'à $\sigma(-3.89) \approx 2\times 10^{-2}$ ($\sim 50$ tokens). Cohérent avec des fenêtres 4K / blocs 64.
- **`expand_capacity` :** propage `alpha_bias_range`, initialise les nouvelles têtes avec `linspace(lo_a, hi_a, n_new_h)` (ou milieu si `n_new_h == 1`), et recopie `raw_omega[:old_h]` en préservant les anciennes têtes → **OK**.
- **Preflight CUDA (`_check_chunk_parallel_parity_cuda`) :** couvre bien les 11 gradients (dont `dg_omega`), le scan long compilé, capture + replay CUDA Graph avec `scale_r=0.85` (testant réellement la copie `g_omega_bh`), repli double-forward, finitude BF16 et parité BF16 à `g=0.995` → **très complet**.

---

## Condition pour passer en **GO**

1. **Trancher/corriger le Bloquant #1** (fortement recommandé : `a_evict = (g_eff * p_birth).unsqueeze(-1) * b_oh`, qui élimine l'auto-éviction intra-bloc, rétablit la parité avec le CRP séquentiel `cs=1` et divise par 2 le coût + registres de B1).
2. Vérifier que `bench_bw_vmf_clrs.py` / `BoundsMuonAdamW` traite `.raw_omega` dans le même groupe d'optimiseur que `.raw_tau`/`.raw_b_null`/`.raw_b_birth` (**Moyen #3**).
3. Idéalement exclure le bloc 0 (`idx >= chunk_size`) et passer le `chunk_size` réel du modèle dans `_eval_nll_by_chunk_pos` (**Moyen #4** & **Mineur #5**).
