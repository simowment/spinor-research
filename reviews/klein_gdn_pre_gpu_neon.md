## Verdict global : **NO-GO** (4 bloquants à corriger avant lancement A100)

Le cœur algébrique (`klein_gdn_chunk_wy_ref`, parité `prefill_to_comoving` ↔ `step_decode` à `~1e-11` en FP64, initialisation orthogonale QR de `p_rkhs`, câblage `--max-tokens`) est sain, mais **4 bugs bloquants** invalideraient soit le run CLRS, soit l'apprentissage de `Q/K`, soit la stabilité/validité du run A100.

---

### BLOQUANTS (à corriger impérativement avant GPU)

#### B1. CLRS `forward_equilibrium` : gradients strictement nuls sur `w_k`, `w_v`, `log_alpha` et `beta` dès que `grad_iters < k_iters`

- **Où** : `oracle/klein_gdn.py` (`forward_equilibrium`, boucle `warm` puis `read_only=(r > 0)`).
- **Diagnostic** : Sur `T7_klein_gdn_fp` (`k_train=6`, BPTT tronquée `grad_iters < k_iters`, donc `warm >= 1`), la **seule** itération en écriture (`r = 0`, `read_only=False`) tourne dans `with torch.no_grad():`, puis `mem_states` est détaché (`_detach_klein_state`). Toutes les itérations avec gradient (`r >= warm >= 1`) ont `read_only=True`, qui ne traverse que `w_q`, `p_rkhs` (côté `Q`), `g_o` et `w_o`.
- **Conséquence** : `w_k.weight`, `w_v.weight`, `w_gates.weight[:2*H]` et `w_gates.bias[:2*H]` ne reçoivent **aucun gradient (`None` / `0`) pendant les 4 000 pas CLRS**. La mémoire `S_{T-1}` lue en boucle reste une projection aléatoire gelée.
- **Correctif** : Si `grad_iters > 0`, exécuter la passe d'écriture `r = 0` **hors `torch.no_grad()`** et **ne détacher que `st`** (pas `mem_states`) à la sortie de `warm`. Comme `mem_states` n'est écrit qu'à `r = 0` (profondeur 1 passe = 2 couches sur `T = 44`), le surcoût VRAM est négligeable, les gradients vers `w_k, w_v, alpha, beta` sont exacts, et la parité train/eval avec `forward_adaptive` reste 100 % préservée.

#### B2. `w_q` et `w_k` initialisés à `std = 0.5` : gel angulaire ×25 sous Muon et AdamW

- **Où** : `oracle/klein_gdn.py` (`KleinGDNLayer.__init__` et `expand_capacity`).
- **Diagnostic** : Juste après `w_q(x_in)` / `w_k(x_in)`, le vecteur est normalisé par tête (`F.normalize`). Seule sa direction compte, donc la vitesse d'apprentissage angulaire vaut `~ ||ΔW|| / ||W||`.
  Pour `d_model = 512`, `std = 0.5` donne `||W||_2 ≈ 22.4` (contre `0.89` à `std = 0.02`) et `||(W x)_h||_2 ≈ 71.2` :
    - Sous **Muon** (`lr = 0.02`) : pas relatif `0.00089` vs `0.0224` (**25× trop lent**).
    - Sous **AdamW CLRS** (`lr = 1.5e-3`) : pas relatif `0.003` vs `0.075` (**25× trop lent**).
    - L'oubli de `/ math.sqrt(float(d_model))` est flagrant face à la ligne suivante `w_v` (`std = 0.5 / sqrt(d_model) ≈ 0.0221`). De plus, cette sur-échelle ×25 dégrade l'homogénéité dynamique en `W8A8`.
- **Correctif** : Initialiser `w_q` et `w_k` à `std = 0.02` (ou `0.5 / math.sqrt(float(d_model))`, aligné sur `w_v` et `ff_gate/up`), dans `__init__` **et** dans `expand_capacity`.

#### B3. Preflight CUDA `fla` silencieux en cas d'échec d'import + risque OOM sur A100 40 GB à `T = 4096, mbs = 16`

- **Où** : `oracle/klein_gdn.py` (`FLA_AVAILABLE`), `oracle/bench_bw_vmf_prose_n2_gpu.py` (`_check_klein_gdn_fla_parity_cuda` et calcul de `mbs_arm`).
- **Diagnostic** :
    1. Si `fla` est absent ou échoue à l'import sur la machine A100, `FLA_AVAILABLE` vaut `False`, `klein_gdn_scan` bascule silencieusement sur `klein_gdn_chunk_wy_ref` (boucle Python FP32 + `solve_triangular`), et la condition `if _kgdn.FLA_AVAILABLE and (...)` **ne lève rien** (elle compare ref PyTorch à ref PyTorch).
    2. À `T = 4096, mbs = 16`, `compute_phi` + `_apply_ff` conservent les intermédiaires `[B, T, H, D]` (×8 tenseurs/couche) et `[B, T, d_ff]` en **FP32** : ~5.5 GB/couche, soit **~41 GB d'activations sur 8 couches** hors logits/optimizer/workspace FLA. Or `G1_klein_gdn_8l` n'est pas plafonné à `mbs_arm = min(mbs_arm, 8)` pour `vgb < 45.0` (contrairement à `A8_bw_vmf_chunk_8l`), et le micro-bench preflight ne teste qu'**1 seule couche** (~6 GB), masquant l'OOM jusqu'au démarrage du training.
- **Correctif** :
    1. Lever `RuntimeError` dans `_check_klein_gdn_fla_parity_cuda` (et en préflight CLRS) si `use_triton=True` sur CUDA et `not _kgdn.FLA_AVAILABLE`. Ajouter `fwd_s_abs >= 2e-2` au seuil d'échec.
    2. Étendre le cap `vgb < 45.0` à `G1_klein_gdn_8l` (`mbs_arm = min(mbs_arm, 8)` à `T = 4096`) **et** passer les matmuls `p_rkhs` en BF16 (voir M2).

#### B4. Reprise multi-chunks `forward_with_state(..., state != None)` incohérente en repère `Loxo-Rel`

- **Où** : `oracle/klein_gdn.py` (`KleinGDNLayer.forward_with_state`, lignes `positions = arange(seq_len)` et bloc `if cur.step > 0 and self.d_rot > 0`).
- **Diagnostic** :
    - `forward_with_state` retourne l'état `s_final` en **repère laboratoire** `S_{T-1}` (malgré la docstring `M_t = S_t R(omega_h t)` de `KleinGDNState`).
    - Si on le repasse en reprise (`cur.step > 0`), le code applique `R(-omega * (cur.step - 1))` **tout en repartant à `positions = 0 .. T2-1`**.
    - Ce double décalage est faux à la fois pour un état lab-frame `S_{T1-1}` (rotaté à tort de `-(T1-1)` et évalué à `t=0`) et pour un état co-mobile `M_{T1-1}` (ramené en lab-frame `T1-1` mais confronté à `phi_rot` à `t=0` au lieu de `t=T1`).
    - (Note : le chemin `prefill_decode_states` depuis `step=0` → `prefill_to_comoving` → `step_decode` est bien **exact** ; le chemin `read_only=True` à `r >= 1` après `r = 0` l'est aussi uniquement parce que `forward_with_state` stocke `S_{T-1}` lab-frame.)
- **Correctif** : Stocker explicitement le repère (`comoving: bool = False`) ou normaliser en vrai repère co-mobile : pour une reprise depuis `M_{t-1}` avec `positions = 0 .. T2-1`, pré-rotater `s0 = _rotate_state_right(M, cos_1, sin_1)` (un pas `+1`), exécuter le scan sur `0 .. T2-1`, puis convertir l'état de sortie avec `T2 - 1`. (Ou en repère lab-frame pur : `positions = cur.step + arange(seq_len)` sans rotation inverse de `s0`.)

---

### MOYENS (à corriger pour débit iso-temps, fidélité mathématique et équité)

#### M1. Overhead FLA inutile en Prose : `initial_state = zeros` et `output_final_state = True` systématiques

- **Où** : `oracle/klein_gdn.py` (`forward_with_state`, `_apply_klein_gdn_fla`, `forward_prose`).
- **Diagnostic** : En `forward_prose` (`state=None`, état final ignoré), `forward_with_state` alloue tout de même `zeros [B, H, d_v, D]`, le transpose en FP32 contigu et force `initial_state != None` + `output_final_state = True` dans `chunk_gated_delta_rule`[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQFRQ4FMIW_rzGGWzumV5k2ngZmA708p1HMNVi327n_YbXuVYncU1nWg9cxxcxdMUlxrTpv9pJoj7DnM6EWKahb0h3EP5aGWv4V5xyjsY9aEVTtjN2JDuJQ5LG2-VoRAHvgc4bi1NGb_BlC6-GYVDdiCNZonWmrQg_nHy0poD-xfu2VoY2XqB3m__Lgm2Dvzd5xFF74%3D)][[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGgm5iMymcERijjaMRYtjY5K23OTJF7MgmhI4mOe-5PsbEKTaCGx_bbsDKoXxYTCDxgqrG0CqXdnjfvo4f2WyudBQKt2MCbvdN6SUm1zl68LDtSC4uZNGZo8TdtdQlFkItvYijyAnPXEsgv0y3RbD0b_Ax91nVnwQgZS9nPW8b6K4xuFQ%3D%3D)]. Les kernels Triton FLA exécutent alors les chemins `USE_INITIAL_STATE` et `STORE_FINAL_STATE` (dont le calcul backward `dh0`) sur les 8 couches à chaque step.
- **Correctif** : Ne pas instancier de tenseur nul quand `state is None` (`s0 = None`), et exposer `need_final_state: bool = False` (transmis à `output_final_state`) pour `forward_prose`.

#### M2. `compute_phi` exécute 4 `torch.einsum` en FP32 au lieu de BF16 Tensor Cores + micro-bench preflight faussé par `allow_tf32 = False`

- **Où** : `oracle/klein_gdn.py` (`compute_phi`) et `oracle/bench_bw_vmf_prose_n2_gpu.py` (`_check_klein_gdn_fla_parity_cuda`).
- **Diagnostic** :
    1. `compute_phi` convertit `u` et `p_rkhs` en `wd = float32` avant les deux `torch.einsum("bthd,hmd->bthm", ...)` (×2 pour `Q` et `K`). Sur A100 sous autocast BF16, cela double la VRAM d'activation et divise par 2× (TF32) à 16× (FP32 pur) la vitesse de projection par rapport aux Tensor Cores BF16.
    2. Dans `_check_klein_gdn_fla_parity_cuda`, `torch.backends.cuda.matmul.allow_tf32 = False` reste actif **pendant tout le micro-benchmark 1 couche**, forçant les 4 einsums FP32 sur les CUDA cores 19.5 TFLOPS et sous-estimant `est_8l_kt_s`.
- **Correctif** : Faire les projections `z1, z2` en `mm_dtype` (BF16 sous autocast CUDA, FP64/FP32 sinon) puis `tanh` et `F.normalize` en `wd`, et restaurer `allow_tf32` avant le micro-benchmark.

#### M3. `expand_capacity` brise `|Δlogits_0| == 0` quand `new_d_ff > old_d_ff`

- **Où** : `oracle/klein_gdn.py` (`KleinGDNBlock._apply_ff` et `expand_capacity`).
- **Diagnostic** : `h_klein = h_ff_f * torch.rsqrt(1.0 + h_ff_f.pow(2).mean(dim=-1, keepdim=True))` normalise par la moyenne globale sur `d_ff`. Lorsqu'on augmente `d_ff`, les nouveaux neurones initialisés aléatoirement (`std=0.02`) modifient cette moyenne quadratique — et même à poids nuls, le dénominateur change de `1 / old_ff` à `1 / target_ff`. Les anciens canaux `h_klein[..., :old_ff]` sont donc rescalés et `|Δlogits_0| != 0`.
  (À l'inverse, l'expansion de `new_n_heads` seule à `d_ff` constant respecte exactement `|Δlogits_0| == 0` et les nouveaux canaux se débloquent proprement en 2–3 pas de gradient.)
- **Correctif** : Si le zéro-choc strict est requis sur `d_ff`, normaliser par groupes fixes ou par une référence `d_ff_ref` constante dans `h_klein`, sinon documenter explicitement que `|Δlogits_0| == 0` ne vaut que pour l'expansion en têtes (`new_n_heads`).

#### M4. Routage `p_rkhs` (`adam_gates` à `0.5 * lr_adam_base`) et asymétrie `W8A8`

- **Où** : `oracle/bench_bw_vmf_prose_n2_gpu.py` (`_ProseMuonAdamW`).
- **Diagnostic** :
    - L'initialisation QR × `sqrt(d_h)` de `p_rkhs` (4D `[H, 2, D, d_h]`, 1.05M params sur 8L) est mathématiquement excellente : `std(z1) = std(z2) = 1.00`, `mean(tanh(z1)*tanh(z2)) ≈ 0` (zéro cône positif), produits scalaires aléatoires `0.00 ± 0.085`.
    - En revanche, son RMS élémentaire est `1.0` (50× supérieur à `0.02`). Routé dans `adam_gates` (`0.5 * lr_adam_base`, WD = 0), son taux d'évolution relatif est `~1e-3/pas` : il reste un banc RFF quasi-fixe. Ce choix est défendable pour préserver l'orthogonalité **une fois `w_q/w_k` corrigés (B2)** ; sinon, `adam` à `1.0 * lr_adam_base` (toujours `wd=0`) permettrait une adaptation plus rapide.
    - **Équité `W8A8`** : `p_rkhs` étant un `nn.Parameter` brut et non un `nn.Linear`, un pipeline `W8A8` ne quantifiant que les `nn.Linear` laissera `p_rkhs` (~3.8 % des poids hors embeddings) en pleine précision face à `A0_modded_gpt_sota` (100 % `nn.Linear`). À quantifier aussi ou à mentionner dans la table `W8A8`.

#### M5. Absence de parité `fla` dans `_preflight` de `bench_bw_vmf_clrs.py` sur `(T=44, H=5, K=128, V=64)`

- **Où** : `oracle/bench_bw_vmf_clrs.py` (`_check_triton_parity_cuda` / `_preflight`).
- **Diagnostic** : Le preflight CLRS vérifie la parité Triton de `BW-vMF`, mais pas `klein_gdn_scan` / `fla` sur le régime spécifique CLRS (`T = 44 < 64`, `H = 5` non puissance de 2, `K = 128 != V = 64`). À ajouter quand `"T7_klein_gdn_fp" in arms`.

---

### MINEURS (robustesse & équité fine)

1. **8 graph breaks `torch.compile` par passe (`@torch.compiler.disable` sur `_apply_klein_gdn_fla`)** : évite un crash Dynamo (`xg == 0` après warmup à formes constantes), mais fragmente `G1` en ≥9 sous-graphes contre 1 graphe fusionné pour `A0_modded_gpt_sota` (petit handicap iso-temps pour `G1`). À terme, enregistrer un `torch.library.custom_op` (ou s'appuyer sur le support natif FLA récent).
2. **Signature `chunk_gated_delta_rule`** : formes `[B, T, H, K/V]`, `g <= 0`, `beta in [0, 2]` (en passant `beta = 2 * sigmoid(...)` avec `use_beta_sigmoid_in_kernel=False`, FLA l'utilise directement dans le système triangulaire WY[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQFRQ4FMIW_rzGGWzumV5k2ngZmA708p1HMNVi327n_YbXuVYncU1nWg9cxxcxdMUlxrTpv9pJoj7DnM6EWKahb0h3EP5aGWv4V5xyjsY9aEVTtjN2JDuJQ5LG2-VoRAHvgc4bi1NGb_BlC6-GYVDdiCNZonWmrQg_nHy0poD-xfu2VoY2XqB3m__Lgm2Dvzd5xFF74%3D)][[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQF4bkNqUK0_extBJBpeaf0sJoeX5HP4QIdbU-hzuWqgIa824UGwcRjNGVXDT_8N5RURAzxVEjOBkkQRLenN5hEOqxcFWbdICwD7r7f_X97ol3Hgn7wiBzAf585XFZRBmcXxJPX0sZS3IUac7j-ow__RqMQ9yy_9XyrsyyYokDExmDK7_LkWIsiUfhkx3XI299_13GQ%3D)]), `scale=1.0`, `use_qk_l2norm_in_kernel=False`, transposition `[B, H, V, K] ↔ [B, H, K, V]` pour `initial_state`/`final_h` sont tous **conformes** à la récurrence `klein_gdn_sequential_ref`[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQFRQ4FMIW_rzGGWzumV5k2ngZmA708p1HMNVi327n_YbXuVYncU1nWg9cxxcxdMUlxrTpv9pJoj7DnM6EWKahb0h3EP5aGWv4V5xyjsY9aEVTtjN2JDuJQ5LG2-VoRAHvgc4bi1NGb_BlC6-GYVDdiCNZonWmrQg_nHy0poD-xfu2VoY2XqB3m__Lgm2Dvzd5xFF74%3D)][[4](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHufNbC_ocQ7BJGPfnp9e1VwNswlIMBPCaHXaDllRGPEh4aohay_J_mg01elmOk5uSqbnA_LBYfY6o87DR-cYK3YKuKiJkiS51pWulstZ8lp6WuKWzilyjMagYep1gZX7jgO2WJQQzwNUDS00JrKs-M3eAQmOKE2tXR2DHvH3lBFl2zzUxUeJs%3D)].
3. **Équité `--max-tokens` et `T = 16384`** :
    - Le mode `--max-tokens` (`iso_tok_mode`, `prog = min(1.0, toks / max_tokens)`, checkpoints à 25/50/75/100 %, `ga = max(1, eff // (mbs * sl))`) est **équitable** iso-tokens et iso-pas.
    - À `T = 16384`, le plafonnement `mbs_arm = min(mbs_arm, 2)` sur `vgb < 45.0` s'applique symétriquement à `A0` et `G1`.
    - Dans `_probe_inference_all`, `init_decode_states` force `m_mat` en FP32 malgré `dt_s = bf16` (sain numériquement, mais double les octets d'état rapportés ; et le prefill boucle token par token via `step_decode`, ce qui ne mesure pas `prefill_decode_states` mais reste cohérent avec `BW-vMF`).
4. **CLRS `--scale smoke`** : vérifier que le reste de `bench_bw_vmf_clrs.py` teste bien `scale == "gpu"` (et non `scale == "cpu"`) partout où des hyperparamètres dépendent de `scale`, afin que `"smoke"` ne tombe pas dans une branche GPU.
5. **`forward_adaptive` (`vel_trace [K, B]`) et `H = 5`** : `_init_omega_values(5)` (`2 NoPE + 3 Loxo-Rel`), `_init_gate_biases(5)`, `_select_query_vel` (max sur `N_QUERIES`), le masquage `active` et l'empilement `vel_trace` de forme `[K_actual, B]` sont **corrects**.

---

### Checklist minimale pour passer en **GO**

1. Garder `r = 0` dans le graphe autograd dans `forward_equilibrium` (ne détacher que `st`, pas `mem_states`).
2. Passer `w_q` et `w_k` de `std = 0.5` à `std = 0.02` (ou `0.5 / sqrt(d_model)`) dans `__init__` et `expand_capacity`.
3. Rendre `not FLA_AVAILABLE` bloquant sur CUDA (`use_triton=True`), vérifier `fwd_s_abs`, restaurer `allow_tf32` avant le micro-bench, passer les projections `compute_phi` en `mm_dtype` (BF16) et capper `G1` à `mbs_arm <= 8` sur 40 GB.
4. Corriger la reprise `forward_with_state(..., state != None)` et passer `s0=None, output_final_state=False` en `forward_prose`.
5. Ajouter le test de parité FLA `(T=44, H=5, K=128, V=64)` dans `_preflight` de `bench_bw_vmf_clrs.py`.
