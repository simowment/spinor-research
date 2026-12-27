# Audit anti-hacks & pré-GPU `N2` — `UnifiedODLM` (`Gnomonic-Klein`) vs `ModdedNanoGPTCore`

**Verdict strict : `HOLD`** (`1 CRITICAL`, `3 MEDIUM`, `5 MINOR`). Correctifs minimaux (~25 lignes) → **`GO`** immédiat après vérification `k/v.dtype == bf16` et `muon == 48` sur `A0`.

Revue **Gemini Neon** (`--site aistudio --model Neon --no-py-hint`, `254 s`, `34,040 / 300,000` tok) :
`https://aistudio.google.com/prompts/1IO2wWx9_QE0_Kq4YAfrcxCpqXB5eUPjS`

## 1. Inventaire honnête des hacks restants (`UnifiedODLM` — `A2`, `A3`)

- **Propre (vérifié)** : zéro `_quat_left_i` ; zéro `RMSNorm` sur le flux résiduel (`S^{d_s-1}` porte la norme) ; `emb`/`head` déliés (`p_self < 0.01`, assert `bench:211`). `gnomonic_klein_step` (`unified_od_lm.py:24-35`) est algébriquement exact (`(x+u)/sqrt(1+||u||^2)`, identique à `cayley_su2_step` à `d_s=4`, angle géodésique `atan(||u||)` cohérent avec `:286`). Sous `AutocastCUDA BF16` (vérifié `torch 2.15` `autocast_mode.h:853,876,923`), `sum.dim_IntList` et `linalg_vector_norm` promeuvent en `FP32` puis `.to(xt.dtype)` redescend en `BF16` (`blocks.1..7` restent `BF16` ; VRAM attendue A100-40GB `mbs=16, T=4096` : ~18–21 GiB vs `K1v2` `21.9 GiB` / `K0` `16.9 GiB`, plus léger sans `sin/cos/cross3`).
- **`[MEDIUM]` `_KleinLinear` figé sur des tranches `R^4` même à `d_sphere=64`** (`unified_od_lm.py:101,104` ; `sl2c_spinor.py:75-81`) : `project_klein` découpe en `R^4` (`||g||<2`), cassant l'invariance `O(64)` en `O(4)^16` (norme max `2` si concentré sur 1 tranche vs `8` réparti).
- **`[MEDIUM]` Constante `/ 4.0` dans `dt_s = dt / sqrt(d_s / 4.0)`** (`unified_od_lm.py:34,252`) : la loi **`1/sqrt(d_s)`** est légitime (`||v_perp|| ~ sqrt(d_s)` face à `||x||=1`), mais `/ 4.0` est un héritage arbitraire de `d_s=4` (`S^3`) absorbant un facteur `2.0` (`dt_s = 2*dt/sqrt(d_s)`) qui compense exactement les `d_s/4` tranches `R^4` de `_KleinLinear`. Non bloquant pour `N2`, dette post-`N2` (aligner `project_klein` sur `d_sphere`).
- **`[MINOR]` `gamma_in1/2` & `gamma_f` (`8,704` params, `adam_nodecay`)** (`unified_od_lm.py:98,113,165,181`) : vestige affine d'`RMSNorm` (gain diagonal repliable dans les linéaires suivantes ; `gamma_f` redondant avec `head.weight` déliée mais hors `wd`). `ModdedNanoGPTCore` n'a même pas de `γ` (`F.rms_norm`). En `T3` (`bench_unified_od_n1.json`), `nogamma` égale/bat légèrement `bpc` (`2.7893` vs `2.7945`, `-3.9%` ms/st) tandis que `gamma` réduit `k2_dt_half` (`+0.0045` vs `+0.0107`).
- **`[MINOR]` `wy.y_norm` interne (`nn.RMSNorm(64, eps=1e-5)`, `512` params)** (`householder_wy.py:1349`) : hors flux résiduel (stabilise `y_h = S_t q_t` avant `silu(z) -> w_o`, standard Gated DeltaNet), mais reste une `RMSNorm` interne et promeut `y_h` en `FP32` avant `w_o` (`BF16`). Ne revendiquer « zéro `RMSNorm` résiduelle » et non « zéro `RMSNorm` globale ».
- **`[MINOR]` `blocks[0]` `emb` & `probe_so_angle_stats` en `FP32`** (`unified_od_lm.py:186,256,274`) : `nn.Embedding` sort en `FP32` sous `AutocastCUDA` (`blocks[0].wy` tourne en `FP32`, puis `gnomonic_klein_step` passe `st` en `BF16` via `v` issu de `w_o`). Dans `probe_so_angle_stats`, `.to(st.dtype)` garde `FP32` sur les 8 blocs.
- **`[MINOR]` Résidus mineurs** : garde morte `cfg.d_ff % 4` (`:90`) ; `lam0` inactif (`use_x0_skip=False`) ; prieurs hérités `HouseholderWY` (`conv_q/k/v k=4`, `b_beta=-1.1`, `dt_bias` géométrique). Note : `tie_weights=False` remplace `_quat_left_i` proprement mais ajoute `+4.19M` params (`11.8 %`).

## 2. Audit d'équité de `A0_modded_gpt_sota` & validité du banc `N2`

- **`[CRITICAL]` Fuite `FP32` intégrale dans `ModdedNanoGPTCore` sous `AutocastCUDA BF16`** (`unified_od_lm.py:336-345,368-370,420-427,447-456`) :
  - `nn.Embedding` sort en `FP32` et `aten::rms_norm` est dans `AT_FORALL_FP32` (`autocast_mode.h:876`). Donc `x`, `x0`, `ve`, `cos`, `sin`, `q`, `k` (via `F.rms_norm` sur `q/k`) et `v` (via `v + vg * ve`) passent tous en **`FP32`**.
  - **Preuve locale** : `prefill_kv` avec `kv` initialisé `bfloat16` renvoie `kv2[0][0].dtype == torch.float32` (`cat(bf16, fp32) -> fp32`).
  - **Impact 1 (KV-cache saboté)** : dans `_probe_inference`, `state_mb` de `A0` double (`128 MiB` à `T=4096` / `256 MiB` à `T=8192` au lieu de `64 / 128 MiB`), avec `torch.cat` + cast `FP32 -> BF16` sur tout le cache à chaque pas !
  - **Impact 2 (biais vitesse `120 s`)** : FlashAttention-2 s'active bien (`SDPA` sans masque booléen, `AT_FORALL_LOWER_PRECISION_FP:853`), mais le flux résiduel et `q/k/v` paient `2×` bande passante + allers-retours `BF16 <-> FP32` absents de `A2`/`A3` et du vrai `modded-nanogpt` (`resid_lambdas.bfloat16()`).
- **`[MEDIUM]` `_probe_inference` asymétrique sur `peak_vram_mb` et warmup** (`bench_unified_vs_modded_n2_gpu.py:159-192`) : `reset_peak_memory_stats` précède `prefill_kv(T=8192)` (qui matérialise les logits `[1, 8192, 8192]` jetés aussitôt), tandis que `A1..A3` n'exécutent que `8` pas `T=1` qui chauffent en plus `step_decode` (premier `step_decode` `A0` mesuré à froid).
- **`[MEDIUM]` `w_qkv` concaténé `[1536, 512]` dans Muon sur `A0`** (`unified_od_lm.py:321`) : `A1..A3` orthogonalisent `w_q`, `w_k`, `w_v` séparément (`[512, 512]`), comme `modded-nanogpt` (`qk_bank`/`vo_bank`). Orthogonaliser `[1536, 512]` couple Q/K/V inutilement.
- **Loyal / `PASS`** :
  - Cœur `modded-nanogpt` 2026 fidèle (iso-params `35,521,296` vs `35,513,536`, `+0.022 %`, `d_ff=1776` `ReLU²` vs `1344` `SwiGLU` ; `emb+head+ve = 12.58M = 35.42 %`, compromis loyal à `35M`). `RoPE`, `QK-Norm` sans `γ`, `c_proj` zero-init, `x_0` skip, `ve_gate` (`2*sigmoid`, 1 table partagée vs 4 dans `gpt.py`). Softcap `15*tanh(z/15)` vérifié sur **8/8 chemins** (`_chunked_ce:92`, `forward:427`, `prefill_kv:457`, `step_decode:463`, `_DuelEvalAdapter:68`, `E2`, `Needle`, `DiaBLa`, `W8A8`).
  - Routage `BoundsMuonAdamW` vérifié : `A0` `adam_decay=[emb, value_embed, head]`, `adam_nodecay=24`, `muon=32` ; `A2` `adam_decay=[emb, head]`, `adam_gates=32`, `adam_nodecay=57`, `muon=64`.
  - `Needle 4K` `Q2` (`bench_lie_depth_n2_gpu.py:316`) : zéro fuite (`s1+ni+s2+qp+sep+qp+tg`, `tg` unique en fin). `E2_ep_latent` : causal (`0..t-1`).
  - `W8A8` (`bench:98-146`) : loyal, même plus sévère sur `A2` (`80` `nn.Linear` incluant `16` portes `w_beta/w_gamma`, vs `32` hors `ve_gate` sur `A0` ; `rd == 0.0`). Bundle `28` fichiers vérifié (`0` import manquant, `--dry-run-bundle` OK). Colab runner : `A100,H100`, traps `SIGTERM`/`SIGINT`, `delete_runtime` + `list_runtimes() == []` en `finally:` (`run:113-167`).
- **`[MINOR]`** : (1) `forward_kv:370` : `is_causal=(seq_len > 1 and kp.shape[2] == 0)` fuit en *chunked prefill* (écart `0.1021` reproduit localement ; inactif dans `_probe_inference`). (2) `tanh` softcap exécuté en `BF16` avant `.float()` (`bench:92`, `AT_FORALL_FP32` absent). (3) `torch.cat` réalloue le KV à chaque pas (`ng=16`). (4) `32` chunks vivants dans `_chunked_ce` (~2–3 GiB VRAM).

## 3. Correctifs minimaux exacts avant `GO`

1. **`oracle/unified_od_lm.py` (`CRITICAL` + `MEDIUM` + `MINOR`)** :
   - `:321,326` : séparer `w_qkv` en `w_q, w_k, w_v` (`3 × Linear(d, d, False)`, init `std=0.5/sqrt(d)`) → mettre à jour `oracle/test_unified_od_lm.py:146` (`("w_q","w_k","w_v","w_o","c_fc","c_proj")`).
   - `:420,426,447,456` : caster la sortie de `F.rms_norm(self.emb(...), ...)` vers `torch.get_autocast_dtype(dev_t)` si `torch.is_autocast_enabled(dev_t)` sinon `emb.weight.dtype`, et `h = F.rms_norm(x, ...).to(x.dtype)`.
   - `:337-345,353,367-372` : `.to(x.dtype)` après chaque `F.rms_norm` et `vg = 2.0 * sigmoid(...).to(x.dtype)` ; dans `forward_kv`, ajouter `assert not (seq_len > 1 and kp.shape[2] > 0)` et `k, v = k.to(kp.dtype), v.to(vp.dtype)` avant `torch.cat`.
2. **`oracle/bench_unified_vs_modded_n2_gpu.py:159-192` (`MEDIUM`)** : après `prefill_kv`/boucle `8` pas, exécuter `1` pas warmup `step_decode` (sur référence temporaire `st` non écrasée), puis appeler `torch.cuda.reset_peak_memory_stats(dev)` juste avant la boucle chronométrée `ng` (`:185`).
3. **Gate de passage `GO`** : confirmer localement `A0` `35,521,296` params, `muon=48`, `prefill_kv` `k/v.dtype == bfloat16` sous autocast, et `tests` PASS (`oracle/.venv` n'a pas `pytest` ; vérifier via `.venv` adéquat ou runner direct).

## 4. Commandes exécutées (lecture seule)

- `gemini-web --site aistudio --model Neon --no-py-hint --timeout 360` (`neon_antihack_prompt.md` → `neon_antihack_out.md`, `254 s`).
- `uv run --project oracle python -u outputs/colab/run_unified_vs_modded_n2_gpu.py --dry-run-bundle` (`28` fichiers, `33.9 MB`, `OK`).
- Vérifications Python `oracle/.venv` : table `autocast_mode.h`, routage `BoundsMuonAdamW` `A0..A3`, `prefill_kv` dtype (`float32` confirmé), *chunked prefill* leak (`0.1021`), dénombrement `Linear` `W8A8` (`32` vs `80`), vérification transitive AST des `28` imports `oracle.*` (`0` manquant), stats VRAM `bench_lie_v2_n2_gpu.json` (`16.9–21.9 GiB`).
- Non exécuté : `pytest oracle/test_unified_od_lm.py` (`torch` absent du `.venv` racine, `pytest` absent de `oracle/.venv`).

## 5. Correctifs appliqués — Verdict final : **`GO`**
- `CRITICAL` + `MEDIUM` (`oracle/unified_od_lm.py`) : `w_qkv` séparé en `w_q`, `w_k`, `w_v` (`muon == 48`, `35,521,296` params exacts) ; cast explicite `.to(dt)` / `.to(x.dtype)` après chaque `F.rms_norm` et `ve_gate`, plus `k.to(kp.dtype), v.to(vp.dtype)` et garde `chunked prefill` dans `forward_kv` (`prefill_kv` confirmé `torch.bfloat16`).
- `MEDIUM` (`oracle/bench_unified_vs_modded_n2_gpu.py`) : `1` pas warmup `step_decode` avant `reset_peak_memory_stats` et la boucle chronométrée dans `_probe_inference`.
- Gate vérifié : `ruff check/format` OK, `pytest` `17/17 PASS`, `A0_GATE_OK 35521296 muon=48 kv=torch.bfloat16`, `--dry-run-bundle` OK.
