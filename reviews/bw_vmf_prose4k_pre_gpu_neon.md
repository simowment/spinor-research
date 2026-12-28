### Verdict : **NO-GO (mineur — ~5 min de vérifications/micro-correctifs pré-GPU)**

Le cœur **`_BWVMFCRPChunkedAutogradFn` est mathématiquement et mécaniquement sain** (contiguïté dim 0 sur toutes les tranches `q_c[t0:t1]`/`k_buf[:c_len]`/`k_ckpt[ci]`, dernier tronçon `T % C != 0` exact car les strides ne dépendent que de `(bh, M, D_H)`, ping-pong `d_ki_cur`/`d_ki_nxt` sans aliasing même si `n_chunks == 1`, réduction `dtau`/`db_null` cohérente avec `(b*H+h)`, signature 16/16 exacte, `@torch._dynamo.disable` propre sans recompilation). La VRAM à `T=4096, mbs=8, 8L, C=64` passe très largement sur A100 40 GB : **`3.04 GiB`** sauvés en autograd (`8 × 389 MiB`) + **`0.46 GiB`** de scratch backward (1 couche active à la fois) + **`~5.5–8.0 GiB`** d’activations SwiGLU/projections/conv + **`~1–2 GiB`** poids/optim/corpus ≈ **`10–14 GiB` pic**.

En revanche, **2 points High** et **5 points Medium** doivent être vérifiés/verrouillés avant de brûler du temps A100 :

---

### Constats **HIGH**

1. **Goulot bande passante HBM + sous-occupation SM sur A100 (`~0.8–1.8 s/step` -> famine de steps en `wall_s=180s`)**
    - Avec `mbs=8, H=8`, la grille Triton `(bh,)` ne lance que **`64` CTAs sur les `108` SMs de l’A100** (**41 % du GPU inactif** pendant tout le scan), sur `3 072` lancements Triton/step (`8L × ga=2 × 64 chunks × 3`).
    - En backward, `k_buf + v_buf + p_buf` pèse **`192 MiB`** par tronçon (`4.8×` le cache L2 de `40 MiB` de l’A100) : chaque tronçon évince intégralement le L2 entre `fwd_kernel(SAVE_HIST=True)` et `bwd_kernel`, générant **`412.3 GB` de trafic HBM par step** (`8L × ga=2 × 64 chunks × 192 MiB × 2 R/W`), soit **`~400–500 ms/step` rien qu’en HBM**, avant même les 3 passes séquentielles FP32 sur `T=4096` (`~0.8–1.8 s/step` total, soit **`~35–80 Ktok/s`**).
    - **Conséquence** : à `--wall-s 180`, `A6`/`A7` risque de ne faire que **`~100–220` steps (`6.5–14M` tokens)** contre `~25–45M` tokens pour `A0` (`ModdedNanoGPT`), rendant la lecture de convergence fragile.
    - **Correctif immédiat (sans toucher aux noyaux)** : passer `A6`/`A7` (ou tous les bras si VRAM OK sur `A0`/`A2`) à **`mbs=16, ga=1`** (`bh=128 > 108 SMs`, lancements divisés par 2 à `1 536`, VRAM `~20–25 GiB < 40 GB`) et/ou **`C=128`** (divise encore les lancements par 2 et `ckpt` par 2 à `0.75 GiB`, le test de parité `T=150` restant chunké). Prévoir aussi `wall_s >= 300s` ou exploiter systématiquement la comparaison iso-tokens via `curve`.
2. **Chemin CUDA BF16 non couvert par le smoke CPU dans `step_decode` (`A7` `use_conv=True`) et `_ProseMuonAdamW`**
    - **`_causal_conv1d_step` / `_causal_conv1d_forward` (absents de l'extrait, jamais testés en BF16)** : dans `_probe_inference_all`, `init_decode_states` alloue `conv_q/k/v` en `dt_s = torch.bfloat16` alors que `conv_q.weight` est `fp32`. Sous `autocast(bf16)`, `F.conv1d` cast les poids, mais si `_ld._eval_gens` appelle `init_decode_states(..., bf16)` puis `step_decode` **hors autocast** (ou si `_causal_conv1d_step` caste `x` vers `buf.dtype` avant `F.conv1d`), `A7` plantera sur CUDA (`Input type BFloat16 and weight type float`). **Vérifier** que `_causal_conv1d_step` opère en FP32 ou aligne explicitement `win` sur `conv.weight.dtype` (et reconvertit `new_buf` vers `buf.dtype`).
    - **Routage non maîtrisé dans `_ProseMuonAdamW`** :
          - `conv_q.weight`, `conv_k.weight`, `conv_v.weight` ont **`ndim == 3`** `(512, 1, 4)` et ne sont pas dans `gate_keys` : vérifier impérativement dans `_sl2c.BoundsMuonAdamW` qu'ils ne tombent pas dans un groupe `weight_decay > 0` (qui éroderait l'init identité `[0,0,0,1]`) ni à `lr_emb`/`lr_head`. Les router explicitement avec `weight_decay=0.0`.
          - **Collision de sous-chaîne** : `"raw_tau" in n` capture silencieusement **`raw_tau_out`** (dans `A6`/`A7`, et **potentiellement dans `A2_unified_gk_8l`** si `UnifiedODLM` possède un paramètre contenant `raw_tau` ou `w_gates`, ce qui modifierait le LR de `A2` par rapport aux baselines N2 !). Imprimer/asserter `opt.param_routing` sur les 4 bras avant run GPU, et utiliser des suffixes exacts (`.w_gates.`, `.raw_tau`, `.raw_b_null`) si `raw_tau_out` ou `A2` ne doivent pas être touchés.

---

### Constats **MEDIUM**

1. **Alignement Tensor Cores de `d_ff = 1516` dans `A6_bw_vmf_8l`**
    - `1516 % 8 == 4` (alors que `A7` est à `1512`, multiple de 8, et `A0`/`A2` à `1344`, multiple de 64). Sur A100 BF16, un `N`/`K` non multiple de 8 pénalise `cublasLt` sur `ff_gate`/`ff_up`/`ff_down`. `d_ff = 1520` (multiple de 16) ne rajoute que `+49K` params (`35.55M`, écart `< 0.1 %` vs `A0=35.52M`).
2. **`BWVMFCRPLayer.forward_with_state` ignore et efface `state.conv_q/k/v` (`use_conv=True`)**
    - `_project_inputs` appelle `_causal_conv1d_forward` avec padding zéro sans lire `state.conv_q/k/v`, et `_run_scan_triton` retourne un `BWVMFCRPState` avec `conv_q=conv_k=conv_v=None`. Sans impact sur le banc actuel (`_probe_inference_all` boucle sur `step_decode`), mais cassera tout futur chemin prefill -> decode ou chunking d'état sur `A7`.
3. **Garde de parité `_check_chunked_triton_parity_cuda` figée à `t_len = 150`**
    - Valide pour `C=64` (`64+64+22`) et `C=128` (`128+22`), mais si l'on teste `--chunk-size >= 150`, `_run_scan_triton` basculera silencieusement sur `_BWVMFCRPAutogradFn` non chunké (`seq_len <= chunk_size`). Remplacer par `t_len = max(150, 2 * chunk_size + 22)`.
4. **Asymétrie mineure dans `_eval_w8a8` et latence `step_decode` eager dans `_probe_inference_all`**
    - `_eval_w8a8` reçoit `m` directement (OK via le routage `forward -> forward_prose`), mais `conv_q/k/v` (`nn.Conv1d`, 0.017 % des poids) échappent vraisemblablement à la quantification `nn.Linear`, tandis que `w_gates` (`nn.Linear(512, 24)`) est quantifié en INT8 (à surveiller si `w8a8_delta_bpb` de `A6`/`A7` est sensible aux portes).
    - Dans `_probe_inference_all`, le prefill est borné à `min(tl, 8)` tokens pour `A6`/`A7` : exact pour `state_mb` (`3.03 MiB` pour `8L` FP32, `22×` < KV-cache 4K de `A0`) et `ms_per_tok` (ops denses `O(1)`), et `peak_vram_mb` est mesuré après `reset_peak_memory_stats` (donc comparable au décodage de `A0`). Noter toutefois que `step_decode` appelle `bw_vmf_crp_step_ref` en PyTorch eager (~160 lancements CUDA/tok pour `8L`), donc `ms/tok` sera dominé par l'overhead CPU (~2–4 ms/tok), pas par les FLOPs.
5. **Forme implicite `(T, B, H, 1)` dans `_BWVMFCRPChunkedAutogradFn.backward` et `tr_dev` en `int64`**
    - `backward` fait `dg.view(seq_len, bsz, n_heads, 1)` sans vérifier que `g/beta/alpha` étaient 4D (sûr aujourd'hui via `_project_inputs`, mais `ctx.g_shape = tuple(g.shape)` élimine tout risque).
    - `tr_dev = tr_ids.to(dev, torch.long)` double l'empreinte VRAM du corpus train vs `int32` + `.long()` sur le micro-batch `b` (négligeable si `< 100M` tokens, ~4 GB si `500M` tokens).

---

### Checklist express avant relance `GO` (5 minutes)

1. Inspecter `_causal_conv1d_step` / `_causal_conv1d_forward` pour la sûreté `bf16` / `fp32` (avec et sans `autocast`) et ajouter un micro-test GPU `step_decode` sous `autocast(bf16)` et hors `autocast` avec `dt_s=bf16`.
2. Vérifier `opt.param_routing` + `lr`/`weight_decay` de `conv_q/k/v`, `lam_0`, `raw_tau_out` sur les 4 bras (en particulier s'assurer que `A2` n'est pas altéré par `"raw_tau"`).
3. Choisir `mbs=16, ga=1` (ou `C=128` + `wall_s >= 300s`) pour éviter les 41 % de SMs inactifs et le sous-entraînement en 180s, et aligner `A6` à `d_ff=1520`.
