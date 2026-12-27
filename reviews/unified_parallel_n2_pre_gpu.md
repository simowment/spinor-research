# Audit pré-GPU `N2` — `A4_parallel_gk_8l` / `A5_parallel_gk_4lx2` (`UnifiedODLM` parallèle)

**Verdict strict : `GO`** (`0 CRITICAL`, `3 MEDIUM`, `3 MINOR`). Aucun bloqueur BF16, `torch.compile`, VRAM ou loyauté `N2`/`W8A8`.

Revue **Gemini Neon** (`--site aistudio --model Neon --no-py-hint`, `212 s`, `9,208 / 300,000` tok) :
`https://aistudio.google.com/prompts/1MZa_nO_cP6P4EVXJqitJB832C3BJzub-`

## 1. Checklist vérifiée (`PASS`)

- **Iso-paramètres & `eff_dt`** (`oracle/unified_od_lm.py:91-96,596-605`) : `A4=35,509,448` (`-0.012 %` vs `A2=35,513,536`, `-0.033 %` vs `A0=35,521,296`, `d_ff=2016`, `2*2016==3*1344=4032` MACs MLP) ; `A5=21,949,284` (`-0.009 %` vs `A3=21,951,328`) ; `eff_dt=1/(2*sqrt(8))=0.176777` (`dt_s=0.044194`) sur `A4` et `A5` ; `0` `RMSNorm` sur le flux (`wy.y_norm` seule).
- **Branche `ReLU²` + `W8A8`** (`unified_od_lm.py:127-131,144-147` ; `bench_unified_vs_modded_n2_gpu.py:98-146`) : `c_fc` (`std=0.02`) + `F.relu(...).square()` + `_KleinLinear(c_proj)` (`std_o=0.005`, `2` GEMMs). `BF16` fini même à `x*1e3` (`h_max=1.204e6`, post-Klein fini `BF16`). `W8A8` loyal (`72` `nn.Linear` sur `A4`, `36` sur `A5` vs `80` `A2` / `48` `A0`, `weights_restored_ok=True`).
- **`x_in` partagé, `lam_0 * (x0 * scale_rms)` & `BF16` `AutocastCUDA`** (`unified_od_lm.py:36-47,149-174`) : `gamma_in2=None`, `gamma_in1` unique. `v_dyn` (sortie `w_o`) et `v_stat` (sortie `c_proj`) reviennent `BF16` sous `AutocastCUDA` (`linear=True`, `relu/square=False`). `lam_0.to(v.dtype) * (x0.to(v.dtype) * 8.0)` évite toute promotion `FP32` silencieuse (`8.0` exact en `BF16`) ; `gnomonic_klein_step` cast en `.to(xt.dtype)` (`BF16`) malgré `sum.dim_IntList=True`. Une seule rétraction par bloc.
- **Parité `step_decode`, `probe_so_angle_stats` & routage `BoundsMuonAdamW`** (`unified_od_lm.py:179-193,304-314` ; `sl2c_spinor.py:560-585`) : `forward == step_decode` (`2.98e-7 < 1e-5` avec `lam_0=0.35`, `drift=1.19e-7` FP32 / `0.00164` BF16). `probe_so_angle_stats` compatible `parallel_block=True` (`p99_dt_omega`: `A4=0.00261`, `A5=0.00268` vs `A2=0.00287` en smoke). Routage vérifié : `A4` `muon=56` (`w_q/k/v/z/o.linear, c_fc, c_proj.linear`), `adam_gates=32`, `adam_nodecay=57` (`gamma_in1, lam_0, dt_bias, y_norm, conv_q/k/v, gamma_f`), `adam_decay=2` (`emb, head`) ; `A5` `28/16/29/2`.
- **Bundle & runner** (`outputs/colab/run_unified_vs_modded_n2_gpu.py`) : validation `--arms` sur `ALL_DUEL_ARMS`, `--dry-run-bundle` OK (`28` fichiers, `33.91 MB`), `delete_runtime` + `list_runtimes()==[]` en `finally:`.

## 2. Findings (`MEDIUM` / `MINOR`, non bloquants)

- **`MEDIUM` — Saturation `project_klein` (`kappa=1.0`) sur `ReLU²`** (`oracle/sl2c_spinor.py:75-81` ; `unified_od_lm.py:129,146`) : `ReLU² >= 0` a `50 %` de zéros et une queue quadratique (init `v_ffn=0.3913` vs `0.1545` sur `A2`, soit `2.53×`, `max 4.447 -> 1.820`). Un groupe `R^4` mono-neurone sature dès `z >= ~1.4` (Jacobien `∝ z^{-5}`, ~`68 %` à `σ=2`), ce qui sécurise `BF16`/`W8A8` mais peut plafonner le gain BPC sous Muon.
- **`MEDIUM` — `blocks.0.lam_0` mort en `A4` / asymétrique en `A5`** (`unified_od_lm.py:45,154,174`) : en passe 1 au bloc `0`, `st == x0` donc `v_perp` annihile `lam_0 * (x0 * scale_rms)` (`grad == 0` exact en `A4` ; actif uniquement en passe 2 sur `A5`, scalaire partagé entre passes `1/2` et en `depth_extrap k>2`).
- **`MEDIUM` — Couplage `gamma_in1` / `ReLU²` & échelle initiale `v_ffn`** (`unified_od_lm.py:121-131,170-174`) : `dt_s * v_tot = 0.0193 rad` à l'init (vs `0.0156 rad` `A2`), mais `gamma_in1` agit quadratiquement sur `ReLU²` alors que `wy` est normalisé par `y_norm`, avec `v_ffn/v_dyn = 2.02×` à surveiller via `p99_dt_omega`.
- **`MINOR` — Coût `FP32` de `project_klein` & `blocks[0]` `q_h`** (`sl2c_spinor.py:79` ; `householder_wy.py:1410`) : `project_klein` cast explicitement `d_ff=2016` en `FP32` (`0.49 GiB`/couche, `+1.31 GiB` pire cas vs `A2` avant fusion Inductor ; ~`19–20 GiB` estimé A100 vs `17.7 GiB` `A2`). `blocks[0]` reçoit `st` `FP32` depuis `emb` (`q_h` `FP32` sur passe 1 seule), puis `st` passe `BF16` via `w_o`/`c_proj`.
- **`MINOR` — `probe_so_angle_stats`** (`unified_od_lm.py:304-314`) : `mean_v_norm` inclut la composante radiale de `lam_0` (gonflée si `lam_0 != 0`), mais `p99_dt_omega` utilise bien `vp` (exact). `.to(st.dtype)` conserve `st` en `FP32` sur les `8` blocs dans la sonde.
- **`MINOR` — `A4 vs A2` multi-facteurs & warning CPU** : `A4` cumule `parallel` + `ReLU²` + `lam_0` + `eff_dt` ; `x0_scale=1.0` reste asymétrique dans la branche séquentielle (`use_x0_skip=False` sur `A2/A3`) ; `UserWarning` `torch.rms_norm` eager CPU (`wy.y_norm` `FP32` sur `BF16`) ; test Dynamo `fullgraph=True` couvre `_blk_step` seul (`smoke-cpu`: `xg=0`).

## 3. Recommandation post-run

Lancer `A0,A2,A4,A5` sur A100 sans modifier le patch ; vérifier `p99_dt_omega` (`< 0.7`), `lam_0` par couche (`blocks.0 ≈ 0` sur `A4`, `≠ 0` sur `A5`) et l'écart BPC `A4 vs A2`. Si `A4` plafonne en BPC malgré un meilleur débit (`+13.8 %` CPU en smoke), tester en suivi `kappa > 1` sur `c_proj` (ou `nn.Linear` pur si `W8A8` tient) et omettre `lam_0` au bloc `0` si `k_train=1`.

## 4. Commandes exécutées (lecture seule code)

- `uv run --project oracle --with pytest pytest -q oracle/test_unified_od_lm.py` → `20 passed, 1 warning in 8.41s`.
- `uv run ruff check` & `ruff format --check` (4 fichiers) → `All checks passed!`, `4 files already formatted`.
- Vérifs `oracle/.venv` : parité `A0..A5`, routage `BoundsMuonAdamW`, table `AutocastCUDA`, `BF16 ReLU²/x*1e3`, `lam_0=0.35` parité `2.98e-7` & grads finis, normes init `A2/A4`.
- `uv run --project oracle python -u oracle/bench_unified_vs_modded_n2_gpu.py --smoke-cpu --arms A0_modded_gpt_sota,A2_unified_gk_8l,A4_parallel_gk_8l,A5_parallel_gk_4lx2 --out /tmp/smoke_par_audit.json` → JSON strict OK, `xg=0`, `drift=1.2e-7`, `n_q=48/80/72/36`, `weights_restored_ok=True` (supprimé).
- `uv run --project oracle python -u outputs/colab/run_unified_vs_modded_n2_gpu.py --arms A0_modded_gpt_sota,A2_unified_gk_8l,A4_parallel_gk_8l,A5_parallel_gk_4lx2 --dry-run-bundle` → `DRY-RUN OK` (`28` fichiers, `33.91 MB`).
- `gemini-web --site aistudio --model Neon --no-py-hint --timeout 360` → `done (212s, 4617 chars)`, `Verdict: GO`.
