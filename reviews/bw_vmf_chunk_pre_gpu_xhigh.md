# Audit pré-GPU `Chunk-Parallel BW-vMF-CRP` — Gemini Helium (XHigh) (READ-ONLY)

## Verdict synthétique
**NO-GO en l'état** avant correction du **BLOCKER 1** (crash déterministe `FailOnRecompileLimitHit` reproduit empiriquement sur `torch 2.15.0+cpu` dans la séquence exacte de `_check_chunk_parallel_parity_cuda`).
Tests existants : `test_01..test_05` **5/5 PASS**. Iso-paramètres (`A8=A9=35,520,784`) et routage optimiseur validés.

## BLOCKER
- **B1 (`FailOnRecompileLimitHit` sur `torch.compile(..., fullgraph=True)`)** : 5 causes de spécialisation Dynamo reproduites :
  1. `p_new` issu de `cholesky_inverse` non row-major → `.contiguous()` sur `p_new`.
  2. Queue incomplète (`b_len != cs`) → exécuter eager sur la queue incomplète (`t1 - t0 != cs`).
  3. `grad_mode` différent entre `forward` (`no_grad`) et `backward` (`enable_grad`) → 2 entrées de cache compilées distinctes `("fwd", dtype)` et `("bwd", dtype)`.
  4. `storage_offset` sur `q_bh[:, t0:t1]` (`0` pour `ci=0` vs `>=2` pour `ci>=1`) → pré-découper en `[n_full, bh, cs, ...]` contigu.
  5. Changement de `dtype` (`FP32` puis `BF16` dans le même cache) → cléer par `(mode, dtype)` + vider `_COMPILED_CHUNK_CORE_CACHE` dans `torch._dynamo.reset()`.

## HIGH
- **H1 (`torch.bmm` involontairement en BF16 sous `autocast`)** dans `_bw_vmf_update_sigma_prec` (`sigma_diff_max=2.25e-2`, `prec_diff_max=3.11e-3`) et `step_decode` → envelopper dans `torch.amp.autocast(device_type=..., enabled=False)`.
- **H2 (défaut CLI `--chunk-size 128` > `n_slots=64`)** → collisions de naissances si lancé sans `--chunk-size 64` + 4× FLOPs.
- **H3 (gradient explosif `dg = 2.11e28` sur `log(g_eff.clamp_min(1e-30))`)** → plancher `1e-8` pour `g_f`/`g_eff` (vivants), garder `1e-30` pour `c_det` (détaché).

## MEDIUM
- **M1** : Oubli causal absent d'Éq. 2 (`l_mem`/`l_loc`), présent dans Éq. 1 et Éq. 3.
- **M2** : `loc_k/loc_v` en BF16 donne écart `5.35e-3` et le flush `r+1==chunk_size` n'était pas atteint en test BF16 (`2` pas < `16`) ni dans `_probe_inference_all` (`24 < 64`).
- **M3** : VRAM checkpoints FP32 = `3.016 GiB` (8L), pic total estimé `18-22 GiB` sur A100-40GB (confortable).
- **M4** : Débit estimé `~87-180 Kt/s` (milieu `~100-150 Kt/s`), postes principaux : `512` appels `cholesky_ex + cholesky_inverse` (`~75-200 ms/step`) + boucle Python + 11 `bmm` de doublement.

## MINOR
- **m1** : Dérive BF16 doublement nilpotent acceptable (`row_sum in [0.9985, 1.0098]`).
- **m2** : Utiliser `torch.get_autocast_dtype("cuda")` au lieu de coder `bfloat16` en dur.
- **m3/m4/m5** : Parité complète du banc confirmée (`A8=A9=35,520,784` params, routage Muon/AdamW exact, `state_mb = 5.06-5.13 MiB` plat à `T=4096/8192`).
