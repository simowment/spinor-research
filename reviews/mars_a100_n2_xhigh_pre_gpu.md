# Audit pré-GPU XHigh — Shootout A100 `oracle/bench_mars_a100_n2.py`

- **Verdict : `FIX_BEFORE_GPU`** (**0 `High`**, **4 `Medium`**, **5 `Minor`**).
  - Aucun bug bloquant (OOM, fuite causale, NaN, dépendance manquante, régression H1/H2 ou erreur `mypy --strict`/`ruff`).
  - **3 petits correctifs recommandés avant le run A100** (`M1` mesure RMS au plateau, `M2` sauvegarde JSON incrémentale + marge `--max-wall-s`, `M3` cast `.to(v.dtype)` avant SDPA dans `A0/A1` + sonde GPU `T=44` au démarrage). `M4` (confondeurs `A1` vs `A5` et `A3` vs `A4`) peut être corrigé ou simplement acté dans l'interprétation.

## 1. Contrôles exécutés (lecture seule)

| Contrôle | Résultat |
|---|---|
| `uv run --project oracle python tools/colab_run.py --script oracle/bench_mars_a100_n2.py --dry-run -- --scale gpu --use-triton --steps 2000 --batch-size 32 --seeds 0,1` | `exit 0` — **13/13 fichiers**, `bundle_mb=0.094`, **0 import dynamique `importlib`/`outputs/`** dans les 13 fichiers (`bench_clrs_fp.py`, `bench_mars_a100_n2.py`, `cayley_mobius_llg.py`, `exp_harness.py`, `fast_optim.py`, `geodesic_fixed_point.py`, `householder_wy.py`, `lie_w1_lm.py`, `looped_spinor_wy.py`, `mp2s_optimizer.py`, `sl2c_spinor.py`, `sphere_vcycle_dm.py`, `unified_od_lm.py`) |
| `uv run --project oracle --with pytest pytest oracle/test_cayley_mobius_llg.py -q` | **`42 passed in 2.18s`** |
| `uv run ruff check` & `ruff format --check` (4 fichiers) | **`All checks passed! 4 files already formatted`** |
| `uv run mypy --strict --explicit-package-bases --python-executable oracle/.venv/bin/python` | **0 erreur** dans `bench_mars_a100_n2.py`, `cayley_mobius_llg.py`, `colab_run.py` (`test_cayley_mobius_llg.py` : stubs `pytest` absents uniquement) |
| Autocast CPU `bfloat16` (`fwd + bwd + forward_adaptive + eq10`, `scale=cpu`) | **7/7 bras PASS**, `g_bad=[]` (`A2..A5` drift `0.0042..0.0045` ; `A6` drift `1.19e-7`) |
| Parité paramètres (`scale=gpu`) | `A0=2,553,444` / `A1=2,553,454` / `A2=2,561,600` / `A3=2,563,851` / `A4=2,563,851` / `A5=2,555,052` / `A6=2,561,610` (écart max **`0.41 %`**) |
| Non-vacuité **H1** (`d_s=32`, 160 ticks antiparallèles FP32 sans `F.normalize`) | `max \|norm-1\| = 10,594.78` sans `F.normalize` vs `< 1e-5` avec `F.normalize` |
| Parité **H2** à la vraie dimension GPU `d_s=64` | `v_std=0.01 -> ratio=0.998`, `0.1 -> 0.969`, `0.5 -> 0.665`, `1.0 -> 0.475`, `2.0 -> 0.363` (saturation bornée Möbius attendue) |
| Génération CPU `sample_batch(N=36, B=32)` | `0.59 s / 200 lots` ⇒ `~5.9 s / run` (non bloquant) |

*Non vérifié localement (pas de GPU CUDA)* : exécution CUDA effective de `fla-core==0.6.2` sur `T=44`, du noyau Triton `2+2`, de `torch.compile(_batched_ns5)` et du temps mural réel sur A100.

## 2. Vérification détaillée des points critiques

### 2.1 Budget temps A100, OOM, Triton / `fla` & `torch.compile`
- **OOM / VRAM** : nul (`2.56M` params, `B=32`, `T=44`, `d=320`, `grad_iters <= 6`, `k_it <= 8`, `eq40` sous `no_grad` ⇒ `< 300 MiB` sur A100-40GB).
- **Backend réel `householder_wy`** : `outputs/colab/run_bounds_n2_gpu.py:61` (`SETUP_ENV_CODE`, appelé par `tools/colab_run.py:155`) installe **`fla-core==0.6.2`**. Or `householder_wy()` (`oracle/householder_wy.py:1143`) met `prefer_fla=True` par défaut : sur Colab A100, `A2/A3/A4/A6` exécutent **`_apply_householder_wy_fla`** (`chunk_gated_delta_rule`), **pas** `_apply_householder_wy_triton` (`2+2`). `fla-core==0.6.2` a déjà tourné sur A100 (`puli15_householder_gpu.log:18`, `torch 2.14.1+cu130, triton 3.8.0`) et passé `sl=3 -> t_ext=6, s0=None, bf<=2.0` (`reviews/bounds_n2_pre_gpu.md:11`). Le fallback Triton `2+2` padde proprement `T=44 -> 64` (zéros `b=g=k=v=q=0`, `n_chunks=1`, slice `:44`).
- **`torch.compile(_batched_ns5)` (`oracle/fast_optim.py:112-115`)** : les 3 buckets Muon de `A4_vcycle_muon_wsd` ont des formes statiques à tous les pas (`(14, 320, 320)`, `(2, 864, 320)`, `(2, 320, 864)`), indépendantes de `k_it` dynamique. Pas de recompilation liée à `k_it` (`TORCHINDUCTOR_FX_GRAPH_CACHE=1` actif).
- **Temps mural (`7 bras × 2 seeds × 2000 steps`, `--max-wall-s 2400`)** : moyenne `k_it = 5.25`, `grad_iters = 4.95` (`~20` appels `fla`/bloc par pas, dominé par le dispatch Python/Triton eager `@torch.compiler.disable`). À `10–40 ms/step` : `~5–19 min` (+ `~2 min` setup/compile/eval) ; si `A6` ou `A3/A4` atteignent `~75–80 ms/step`, le total frôle `~2300–2400 s`.

### 2.2 Loyauté mathématique des 7 bras
- **`A1_gpt_norope_learntau` vs `A5_sym_sphere_fp`** :
  - Alignés : `d_model=320`, `n_heads=5`, `hd=64`, `d_ff=1344`, `n_layers=2`, sans RoPE, `use_value_residual=False`, `tau_max=32.0`, `tau_init=8.0` (`raw=-log(3)`). Scaling `tau / sqrt(64)` exact avec `SDPA` (`1/sqrt(64)`) : logit std à l'init `A1=0.9985 (max=3.7868)` vs `A5=0.9959 (max=3.6822)`.
  - Confondeurs résiduels (`M4`) : `c_proj` init **`zeros`** (`A1`) vs `std=0.01` (`A5`) ; `c_fc` init `0.0280` (`A1`) vs `0.0200` (`A5`) ; `_KleinLinear` (`Π_1`) sur `w_o/c_proj` (`A5` seul) ; `logit_softcap=15.0` (`A1` seul) ; skip `x_0` euclidien `lam_r=1.0, lam_0=0.1` une fois/bloc (`A1`) vs `lam_0=0.025` à chaque sous-pas attn+FFN + gains `gamma_in1/2/f` (`A5`, `+1600` params).
- **`A4_vcycle_muon_wsd` (`FastMuonAdamW` + `wsd_1sqrt_lr`)** :
  - Routage exact vérifié : **MUON** (`18` matrices, `3` buckets) = `w_q/k/v/z/o` des 2 blocs `WY`, `c_fc/c_proj` des 2 blocs, `vcycle.w_q/k/v/o` ; **ADAM** = `encoder.emb_*`, `backbone.emb/head` (`wd=0.01`, `lr=1.5e-3`), `w_beta/w_gamma/a_log` (`wd=0.0`, `lr=0.75e-3`), `dt_bias/y_norm/gamma_*/lam_0/raw_tau_m/p` et `vcycle.w_res.weight` `(5, 320)` (`min(shape)=5 < 16`, donc `wd=0.0` vs `0.01` dans `A3`, `lr=1.5e-3`).
  - Schedules alignés (tous deux indexés `(step + 1) / total_steps`) : `0.00625` à `step=0`, `0.13125` à `step=20`, `1.000` (WSD) vs `0.96244` (cosine) à `step=400`, `0.05` vs `0.10` à `step=1999`.
  - Confondeur mineur `A4` vs `A3` : `FastMuonAdamW` utilise `AdamW(betas=(0.9, 0.95))` contre `(0.9, 0.999)` par défaut dans `exp_harness.build_adamw_groups` (`A3`).
- **`A6_mobius_wy_fp` vs `A2_unified_gk_fp` (`H1` / `H2` / `lam_0`)** :
  - **`H1` clos** (`oracle/cayley_mobius_llg.py:76`) : `F.normalize(num / den, p=2.0, dim=-1, eps=1e-12).to(out_dtype)`. `LLGUnifiedBlock` borne `gamma = 0.8 * sigmoid(gl) < 0.8 < 4` (`den >= 0.4096`). Test `test_h1` non vacuous (cf. §1).
  - **`H2` clos en régime linéaire** (`oracle/cayley_mobius_llg.py:194-198`) : `b_field = v * (dt_s / (0.5 * DEFAULT_GAMMA_MAX))` apparie `||dx||` 1:1 à l'init (`gamma=0.4`) en `d_s=3, 32, 64` (saturation attendue pour `v_std >= 0.5`). `test_h2` non vacuous sur `d_s=3,32` à `v_std=0.01` (passe toutefois `x0=st`, donc ne teste pas `x0 != st`, ni `d_s=64`).
  - **`lam_0` cohérent** : `A2, A3, A4, A5, A6` reçoivent tous `lam_sphere = 0.1 * sqrt(64) / 32.0 = 0.025`, rendant `dt_s * lam_0 = 0.003125` invariant à `d_s`.
- **Autocast `bfloat16` sur `CausalSphereVCycle` & `DMSphereAttention`** :
  - `CausalSphereVCycle.forward` (`oracle/sphere_vcycle_dm.py:299-345`) : **OK**. `44 % 4 == 0` (`n_macro=11`, `pad_len=0`), lignes vides `t=0..3` masquées sans NaN (`safe_mask` + `has_valid`), `attn.to(v.dtype) @ v` homogène `bf16`, retour `st.float()`.
  - `DMSphereAttention.forward` (`oracle/sphere_vcycle_dm.py:194-219`) : **OK**. Même cohérence `fp32` logits → `bf16` matmul/Klein.
  - `HouseholderWYLayer.forward` (`oracle/householder_wy.py:1353-1380`) : `q_h` est `fp32` au bloc 0 (`x.dtype`) alors que `k_hat/v_h` sont `bf16`, mais les 3 backends (`fla`, `triton`, `pytorch`) castent uniformément `q, k, v` en entrée → **OK**.

## 3. Correctifs classés (`Medium` / `Minor`)

### Medium
1. **`M1` — `step20_update_rms` mesuré en plein warmup** ([bench_mars_a100_n2.py](../oracle/bench_mars_a100_n2.py#L219)) : `probe_step = 20` correspond à `21/160 = 13.1 %` du LR pic (`warmup_frac=0.08`, `steps=2000`). **Action** : déplacer à `probe_step = int(0.2 * args.steps)` (`step=400`, `WSD=1.000`, `cosine=0.962`) et renommer la clé `plateau_update_rms` (avec split optionnel Muon vs AdamW 2D).
2. **`M2` — Aucune sauvegarde JSON incrémentale & marge `--max-wall-s`** ([bench_mars_a100_n2.py](../oracle/bench_mars_a100_n2.py#L367)) : `save_strict_json` n'est appelé qu'après les 14 runs ; un timeout à `2400 s` ou crash tardif perd tout. **Action** : sauvegarder atomiquement après chaque bras/seed terminé (et lancer avec `--gpu A100 --max-wall-s 3000`).
3. **`M3` — `q, k` FP32 vs `v` BF16 avant `SDPA` (`A0`/`A1`) & absence de sonde GPU `T=44`** ([bench_mars_a100_n2.py](../oracle/bench_mars_a100_n2.py#L77-L78), [unified_od_lm.py](../oracle/unified_od_lm.py#L409)) : `_resolve_context` renvoie `init_emb.float()`, donc `_qkv` caste `q, k` en `fp32` tandis que `v` sort en `bf16` (crash `RuntimeError` hors autocast ; fonctionne sous autocast via `AT_FORALL_LOWER_PRECISION_FP`, mais jamais exécuté sur CUDA pour `A0`/`A1`). **Action** : forcer `q_s.to(v.dtype), k.to(v.dtype)` avant `SDPA` (et dans `_ModdedNanoGPTBlock.forward` ou wrapper `A0`), plus une sonde fail-fast 1-pas `fla`/`triton` fwd+bwd sur `(B=2, H=5, T=44, d=64)` au démarrage CUDA affichant le backend effectif.
4. **`M4` — Confondeurs résiduels `A1` vs `A5` et `A3` vs `A4`** ([bench_mars_a100_n2.py](../oracle/bench_mars_a100_n2.py#L143-L176)) : documenter explicitement (ou aligner `c_proj`/`c_fc` init de `A1` et `betas` de `A4` si l'on veut isoler strictement géométrie sphérique / Muon).

### Minor
1. Docstring [bench_mars_a100_n2.py](../oracle/bench_mars_a100_n2.py#L3-L4) obsolète : indique « 6 bras » et « Triton `2+2` » alors qu'il y a **7 bras** et que `fla_chunk_gdr` s'exécute par défaut sur Colab via `SETUP_ENV_CODE`.
2. `drift_k40` initialisé à `0.0` (devrait être `None` pour `A0`/`A1` euclidiens) ; `acc_ood_adapt` absent du dict `mean_std` agrégé ([bench_mars_a100_n2.py](../oracle/bench_mars_a100_n2.py#L254), [L349](../oracle/bench_mars_a100_n2.py#L349)).
3. `--arms` filtre silencieusement les fautes de frappe/espaces au lieu de lever `ValueError` ([bench_mars_a100_n2.py](../oracle/bench_mars_a100_n2.py#L324)).
4. Asymétrie de précision BF16 : `A2..A5` quantifient la rétraction en `bf16` (`drift ~ 0.0044` + `UserWarning` `y_norm` FP32 non fusé au bloc 1) alors que `A6` rétracte en `fp32` (`drift ~ 1.19e-7`, `b_field` pré-arrondi `bf16`).
5. `mobius_gilbert_step` ([cayley_mobius_llg.py](../oracle/cayley_mobius_llg.py#L58)) ne valide `0 <= gamma < 4` que pour les scalaires, pas les tenseurs `gamma` (sans impact sur `LLGUnifiedBlock` où `gamma < 0.8`) ; `SETUP_ENV_CODE` ([run_bounds_n2_gpu.py](../outputs/colab/run_bounds_n2_gpu.py#L61)) installe `fla-core==0.6.2` sans `--no-deps` (déjà validé sur A100 Colab).
