## Verdict : `FIX_BEFORE_GPU`

Aucun risque d'OOM sur A100-40GB (2.56M params, `B=32`, `T=44` → pic VRAM < 2 GB, run largement **CPU/kernel-launch bound**, estimé ~25–60 min pour 14 runs). En revanche, **4 points `High`** (risques de crash/perte totale du JSON, dérive BF16 sur $S^{63}$, et un biais fort sur `A6` qui fausse la comparaison `Möbius` vs `GK`) doivent être corrigés ou vérifiés par un smoke-test CUDA 10 steps avant le shootout.

---

### High (bloquants avant GPU)

1. **`A6_mobius_wy_fp` sous-dimensionné en pas réel (`2.15×` plus petit que `A2`) + bug de double-init (`cayley_mobius_llg.py`)**
    - **Saturation précoce (`L181`, `L67`)** : `b_field = v * (dt_s / 0.4) = 2.5 * dt_s * v` gonfle $\|B\|^2$ d'un facteur `6.25×` dans `rsqrt(1 + b_sq)`, tandis que `DEFAULT_GAMMA_MAX = 0.8` plafonne $\|p\| < 0.4$ (angle géodésique max `0.395 rad` à l'init `gamma=0.4`, `0.761 rad` même à `gamma -> 0.8`, contre `1.57 rad` pour `GK`). À $d_s=64$ pour un champ réaliste $\text{rms}(v)=1$ ($\|v\|\approx 8$, $\|B\|\approx 2.5$), `A6` est déjà à **91% de sa saturation dès l'init** (`0.360 rad` vs `0.777 rad` pour `A2`, ratio `0.46×`). L'appariement 1:1 n'est vrai qu'à $\|v\| \to 0$.
    - **Double-init destructif (`L209-225`)** : `LLGGeodesicFixedPointLM.__init__` appelle `super().__init__(cfg)` (construit `self.blocks` en consommant le RNG), puis **écrase** `self.blocks` par de nouveaux `LLGUnifiedBlock`. Conséquences : (a) perte de parité RNG entre `A2` et `A6` à seed égale, (b) si `GeodesicFixedPointLM.__init__` applique un post-init spécifique sur `self.blocks` (ex. scaling résiduel ou zero-init), il est silencieusement effacé sur `A6`.
2. **Triton `chunk_size=64` avec `T <= 44` + `FastMuonAdamW` (`torch.compile` & routage `WrappedCLRS`) — smoke-test CUDA obligatoire**
    - **Triton `T < C`** : Sur `clrs_sink_color`, `T = 44 < chunk_size = 64` (et `T = 16, 20, 24, 32, 44` si `sample_batch` ne padde pas pendant le curriculum). Vérifier en CUDA+BF16 (forward **et** backward) que le noyau Triton `2+2` gère correctement `T < 64` et `T % 64 != 0` sans accès hors-bornes ni fuite des tokens paddés. (Note méthodo : avec `T <= 44 < 64`, il n'y a qu'**un seul chunk paddé** — 0 récurrence inter-chunk, 31–75% de FLOPs sur du padding ; le run teste l'algèbre WY intra-chunk, pas le scaling $O(T)$.)
    - **`FastMuonAdamW` sur `WrappedCLRS`** :
          - `WrappedCLRS` nomme l'encodeur `self.encoder` (pas `embed`/`wte`). Vérifier que `FastMuonAdamW` n'envoie **ni** les embeddings de `RecordEncoder`, **ni** `lm_head` (`N_CLASSES x 320`), **ni** les petites têtes de gate `(5, 320)` dans Newton-Schulz.
          - Vérifier que `@torch.compile` dans `FastMuonAdamW` ne sature pas `torch._dynamo.config.recompile_limit = 8` sur les formes 2D hétérogènes de `VCycleUnifiedFPLM` (et ajouter `torch._dynamo.reset()` entre les seeds).
3. **Précision BF16 sur l'état sphérique `st`, `drift_k40` et `eps_halt` (`bench_mars_a100_n2.py:190,204`, `cayley_mobius_llg.py:75`)**
    - `mobius_gilbert_step` renvoie `.to(out_dtype)`. Or `encoder(rec)` est exécuté **dans** `torch.autocast(..., bfloat16)`. Si `GeodesicFixedPointLM` ne force pas `st` en **FP32** dans la boucle d'équilibre :
          - Un simple cast BF16 d'un vecteur unitaire sur $S^{63}$ induit `max_sphere_drift ≈ 1.44e-3` (le diagnostic `drift_k40` devient du bruit de quantification BF16).
          - Le plancher ULP BF16 (`~1e-3` par coordonnée) écrase les petites vitesses `vel_trace` à `K=11..40`, corrompant `eps_halt` et `r(d, K)`.
    - Confirmer que `st` reste en FP32 dans tous les backbones sphériques (ou sortir `cal_batch` / `eval` de l'autocast BF16 pour `eps_halt` et `drift_k40`).
4. **Aucune sauvegarde incrémentale + risque de crash `save_strict_json` sur un `NaN` (`bench_mars_a100_n2.py:267-284`)**
    - Les 14 runs s'enchaînent avant un unique `save_strict_json` final. Une déconnexion Colab au run 13, ou un seul `NaN` (ex. `r_d_k` si `k_halt` est constant sur toutes les profondeurs, ou divergence `A4` Muon), fait perdre l'intégralité du JSON.
    - **Fix** : sauvegarder le JSON après chaque bras (voire chaque run) et sécuriser `r_d_k` / `NaN` avant sérialisation.

---

### Medium (confondeurs & vérifications ciblées)

1. **Parité `A1` (`NoRoPELearnTauGPTLM`) vs `A0` (`bench_mars_a100_n2.py:57-83`)**
    - Vérifier que `LoopedModdedGPTLM.forward_adaptive` appelle bien `self._iter_blocks` (sinon `A1` rebascule silencieusement en `RoPE + tau fixe` pour `eps_halt`, `acc_adapt` et `r(d, K)` !).
    - Vérifier que `_ModdedNanoGPTBlock.forward` ne contient aucun scaling résiduel/norme supplémentaire omis par `NoRoPELearnTauGPTLM._iter_blocks`, et que `q_s, k, v` ont exactement le même dtype en BF16 autocast (piège classique si `cos/sin` sont FP32 et promeuvent `q, k` en FP32 tandis que `v` reste BF16 → `RuntimeError` SDPA).
2. **`step20_update_rms`, `lr_muon` et confondeur 2-facteurs sur `A4` (`bench_mars_a100_n2.py:155-187`)**
    - `probe_step = 20` tombe à **12.5% du warmup** (`0.08 * 2000 = 160` steps), avec un décalage d'index (`step + 1` dans `wsd_1sqrt_lr` vs `step` dans `cosine_lr`, où `step=0` peut donner `lr=0` pour AdamW), et agrège **tous** les tenseurs 2D (mélangeant embeddings/head AdamW et matrices Muon). Mesurer le RMS **au pic de LR** (`step = int(0.08 * steps) + 10`) en séparant les groupes Muon vs AdamW pour valider `lr_muon=0.015` (vérifier si `FastMuonAdamW` applique le facteur `0.2 * sqrt(max(m,n))` ou `sqrt(max(1, m/n))`).
    - `A4` modifie simultanément optimiseur (`Muon`) **et** schedule (`WSD 1-sqrt`, `min_ratio=0.05` vs `Cosine`, `min_ratio=0.10`) : le gain/perte vs `A3` ne sera pas attribuable à Muon seul.
3. **Échelles `lam_fp`, `lam_sphere` et profondeur effective (`bench_mars_a100_n2.py:118-151,178`)**
    - `lam_fp = 0.05` est identique pour `A0/A1` (`vel_q` euclidienne dans $\mathbb{R}^d$) et `A2..A6` (`vel_q` sur $S^{63}$) : vérifier que `LoopedModdedGPTLM` normalise `vel_q` à la même échelle que la sphère unitaire.
    - `lam_sphere = 0.1 * sqrt(ds) / 32.0` (`0.025` à `ds=64`) n'est invariant en $d_s$ (après multiplication par `dt_s = 2*dt/sqrt(ds)`) **que si** `x0_scale = 1.0`, pas si `x0_scale = scale_rms = sqrt(ds)`.
    - `A3/A4` exécutent 3 pas de rétraction (`2 blocks + 1 vcycle`, chacun à `dt=0.5`, `lam_0=lam_sphere`) par itération `k` contre 2 pour `A2/A5/A6` (`1.5×` de `dt` total et de rappel `x0` par `k_iter`, compensé par MLP `864` vs `1184`). À garder en tête pour l'interprétation de `K=18/40` et `r(d, K)`.

---

### Minor

- **`cal_batch` (`L266`)** : appelle `sample_batch` sans `exact_depth=True, is_eval=True` (contrairement à `eval_sets`), et `eps_halt == 0.0` (underflow) n'est pas gardé.
- **Métrique manquante (`L230,274`)** : `acc_ood_adapt` est calculé dans `_train_eval_one` mais absent du résumé `mean_std` et du `print`.
- **Hygiène** : docstring indique "6 bras" (il y en a 7) ; `--arms` ignore silencieusement les fautes de frappe/espaces ; ajouter `del model, muon_opt, adam_opt; torch.cuda.empty_cache()` entre runs.

---

### Checklist express avant de passer `GO_GPU` (5 min sur 1 GPU)

1. Lancer un smoke-test CUDA (`--steps 30 --seeds 0 --use-triton --arms A1_gpt_norope_learntau,A4_vcycle_muon_wsd,A6_mobius_wy_fp`) et inspecter : (a) zéro crash Triton/SDPA/Dynamo, (b) param groups de `FastMuonAdamW` (0 embedding / `lm_head` dans Muon), (c) `drift_k40 < 1e-5` (preuve que `st` est en FP32), (d) `rms` au pic LR de `A4` dans `[0.5×, 3×]` celui de `A3`.
2. Corriger la double-init de `LLGGeodesicFixedPointLM.__init__` et décider explicitement si `DEFAULT_GAMMA_MAX = 0.8` (et le facteur `1/0.4` sur `b_field`) doit être relevé (ex. `gamma_max=2.0`, init `gamma=0.4` sans gonfler `b_field` de `2.5×`) pour ne pas handicaper `A6` en grand champ.
3. Sauvegarder le JSON après chaque bras + garder `NaN` dans `r_d_k`.
