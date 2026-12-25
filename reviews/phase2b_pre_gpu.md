# Audit de Code & Revue Pré-GPU — Phase 2B (`Looped Contracting Spinor-WY`)

- **Auditeur** : `spinor-code-audit` (indépendant, lecture seule stricte sur `oracle/` et `outputs/`)
- **Fichiers audités** :
  - [looped_spinor_wy.py](../oracle/looped_spinor_wy.py)
  - [test_looped_spinor_wy.py](../oracle/test_looped_spinor_wy.py)
  - [bench_phase2b_spinor_wy_gpu.py](../oracle/bench_phase2b_spinor_wy_gpu.py)
  - [run_phase2b_spinor_wy_gpu.py](../outputs/colab/run_phase2b_spinor_wy_gpu.py)
- **Références normatives** : [phase2b_looped_spinor_wy_design.md](../reviews/phase2b_looped_spinor_wy_design.md) (`Rev 2`), [phase2b_looped_spinor_wy_audit.md](../reviews/phase2b_looped_spinor_wy_audit.md) (`#168`).
- **Revue pré-GPU externe obligatoire (`AGENTS.md`)** : `gemini-web --site aistudio --model Neon --no-py-hint` — session `https://aistudio.google.com/prompts/1_Ub8DkYyg64yMRO-wt5HaBU87hXNgDig` (`17,667 / 300,000` tokens, `310 s`, réponse `20,476` car.).
- **Verdict final** : **`GO`** (**`0 CRITICAL`**, **`0 MEDIUM`**, **`3 MINOR` watchpoints non bloquants**).

---

## 1. Bugs interceptés (audit local + Gemini `Neon`) et clos avant GPU

| Sévérité | ID | Constat vérifié empiriquement / ligne par ligne | Fix appliqué & revérifié |
|---|---|---|---|
| **CRITICAL** | **C1** | Sous `autocast("cuda", bf16)`, `emb` retourne `fp32` et `project_su2_manifold` conserve `orig_dtype` (`fp32`) → `q_hat`/`k_hat` restaient `fp32` dans `SpinorWYLayer.forward` : compensation `beta_eff = beta_raw / detach(||k_hat||^2)` inopérante *avant* le cast `bf16` interne de `_apply_householder_wy_fla`, et surcoût mémoire/BP (`~+2 Go` VRAM sur `B1/B2/C1`). | `fla_dtype = torch.bfloat16 if (self.cfg.use_triton and x.is_cuda and x.dtype != torch.float64) else x.dtype` appliqué à `q_hat`, `k_hat`, `v_fla` **avant** `_quantized_norm_compensated_beta` ([looped_spinor_wy.py#L565-L573](../oracle/looped_spinor_wy.py#L565-L573)) + garde `dtype` sur `wo_in` ([looped_spinor_wy.py#L588-L595](../oracle/looped_spinor_wy.py#L588-L595)). |
| **HIGH** | **C2** | `SpinorAttentionBlock` (`C1_hybrid15_1`) utilisait `nn.RMSNorm` avec poids `fp32` sur entrée `bf16` → `UserWarning: Cannot dispatch to fused implementation` vérifié localement et risque de chemin non fusionné sous `torch.compile`. | Remplacé par `F.rms_norm(..., self.q_norm.weight.to(q_raw.dtype), self.q_norm.eps)` (idem `k_norm`) + `.to(v.dtype)` après `_apply_rope` avant `F.scaled_dot_product_attention` dans `forward` et `step_decode` ([looped_spinor_wy.py#L761-L808](../oracle/looped_spinor_wy.py#L761-L808)). |
| **HIGH** | **C3** | `_eval_diabla_p2_rich` comparait `id_tau_glia` (`val`, `t >= 64`) à `DiaBLa` court (`t = 0..L_i`, incluant `tau_glia[0] == 0.0`) → biais longueur / transitoire dans `ood_auroc`. | `t == 0` exclu des deux côtés ; chaque `DiaBLa_noisy[1:]` (longueur `seq_l`) est comparé à une tranche ID `val_tokens` de **même longueur exacte `seq_l`** + `auroc_*_noisy_vs_norm` ([bench_phase2b_spinor_wy_gpu.py#L430-L525](../oracle/bench_phase2b_spinor_wy_gpu.py#L430-L525)). |
| **HIGH** | **C5** | `measure_w8a8_layer_diagnostics` mutait `head.weight` *in-place* (`copy_`) sous `tie_weights=True`, quantifiant silencieusement `emb.weight` en `W8` ; et recalculait `per_tensor`/`per_token` + 2 SQNRs dans les hooks sur les 4 modes. | Remplacement temporaire `mod.weight = nn.Parameter(quantize_weight_w8_per_channel(orig_param), requires_grad=False)` avec restauration de l'objet `orig_param` exact dans `finally` + flag `record_stats: bool = True` ([looped_spinor_wy.py#L1425-L1515](../oracle/looped_spinor_wy.py#L1425-L1515)) + test `test_measure_w8a8_preserves_tied_emb_identity`. |
| **MEDIUM** | **C4** | `Needle 4K + TTT-FK` (`+12.8299` bits en smoke CPU). Vérifié **sans fuite** : `TttFkAdapter.predict_and_update_chunk` utilise `tril(gram, -1)` (causal strict) et `_eval_needle_4k` utilise déjà une **fausse aiguille** (`wrong_digits`). Le `+12.86` bits sur `boussole = 4757` vient d'un vrai rappel 1-shot bigramme (`predicted='b757'`, 3/4 chiffres exacts). | Ajout des moyennes `mean_nll_bits_with_needle` / `mean_nll_bits_wrong_needle` dans le résumé JSON + test déterministe `test_ttt_fk_strict_causality_in_needle_template`. |
| **MEDIUM** | **M1** | `_ns5_fn = torch.compile(_batched_ns5)` compilait à la step 0 dans le chrono `120 s` ; pas de `torch._dynamo.reset()` après libération du modèle avant évals. | Préchauffe `opt._ns5_fn(torch.zeros_like(bucket.bufs), opt.ns_steps)` hors chrono (0 mutation des poids) ([bench_phase2b_spinor_wy_gpu.py#L1255-L1265](../oracle/bench_phase2b_spinor_wy_gpu.py#L1255-L1265)) + `torch._dynamo.reset()` avant les évals. |
| **MEDIUM** | **M2** | `_eval_w8a8` tournait en `fp32` sans `autocast` (`32` passes `fp32` + hooks complets) ; risque de perte de bras sur `SIGALRM` ; budget réaliste Neon `~21–25 min` A100 / `~13.5–17 min` par vague L4. | `autocast(bf16)` activé dans `_eval_w8a8` + `record_stats=(not qw and not qa)` ; dump JSON incrémental après chaque bras (`meta.complete`) ; `--max-wall-s` porté à `2400` par défaut dans `run_phase2b_spinor_wy_gpu.py`. |
| **MEDIUM** | **M3** | Parité `forward_loop == step_decode` sur `C1_hybrid15_1` (`attn_layer_indices=(1,)`, KV-cache + `pos_offset`) non couverte par `N0-2`. | Ajout du test `test_c1_hybrid_forward_matches_step_decode` (`n_iters=1,2`) dans `test_looped_spinor_wy.py`. |
| **MEDIUM** | **M4** | `pip install -q fla-core` non journalisé (pas de version devinée, conforme `AGENTS.md`). | Journalisation explicite des versions `fla-core`, `torch`, et `inspect.signature(chunk_gated_delta_rule)` au démarrage Colab (`try/except`). |
| **MEDIUM** | **M5** | `_eval_probe_mlp_gain` pouvait gagner de la CE par simple rescaling de norme (température). | Renormalisation de `h_adj = h_in + probe(h_in)` à la norme L2 par token de `h_in` en train et en éval sur les 6 bras. |
| **MINOR** | **mypy** | `4` erreurs `mypy --strict` dans `oracle/bench_phase2b_spinor_wy_gpu.py` (`977, 1035, 1045, 1283`) + troncature `float64` dans `project_su2_manifold` + commentaire `N0-2`. | Tous corrigés (`mypy --explicit-package-bases --strict` : `0` erreur sur les 3 fichiers). |

*(Note sur la passe Neon : Neon avait aussi pointé un hypothétique `tie_weights` sans `is`-check, une absence de fausse aiguille dans `Needle`, et un risque de cache `h` manquant dans `probe_mlp_gain`. Vérifiés dans le code réel : la fausse aiguille existait déjà, `tr_hs`/`va_hs` étaient déjà mis en cache une fois, `torch._dynamo.reset()` était déjà présent en début de bras, et `MISSING_CODE_FILES == []` vérifié par AST.)*

---

## 2. Invariants Rev 2 + `#168` vérifiés

- **Jauge co-rotative `SO(2)^{d_h/2}` exacte (`fp64`)** : `T128_norm_err=2.22e-16`, `T128_y_err=2.44e-15`, `T128_s_err=2.66e-15`, `T128_grad_rel=1.86e-15` (`T93` : `<= 2.66e-15`) ; noyau `oracle/householder_wy.py` strictement inchangé.
- **Zéro rétention de graphe sur `k=1..K-1`** : `call_grad_flags == [False, False, True]` vérifié par `test_no_graph_retention_phantom1_and_bptt_k2` (+ `emb.weight.grad` actif via `h0_live`).
- **Variété compacte (`eps=1e-6` `fp32`), `tau_log.clamp(-2.0, 5.0)`, contrat `TTT-FK`** : `antipodal_grad_max=500.0 <= 2e3` ; `manifold_outlier_ratio=1.997768 <= 2.0`, `min_sqnr=46.797 dB` ; `w_o_max_abs=0.904748 <= 2.0` (`ratio=5.835538`, `sqnr=37.526 dB` loggés honnêtement) ; `bf16` colinéaire 512 pas avec précession `ratio=1.00002`, `orth_err=4.17e-05` ; `kraft_err=1.19e-07`.
- **Routage `FastMuonAdamW` exact à `H=8` et `H=16`** : `routing_forbidden={"H8_D512": [], "H16_D1024": []}`, `c1_routing_ok=True` (`q/k/v/o_proj -> muon`, `q/k_norm -> adam_nodecay`, `w_omega/freq_log -> adam_gates`, `logit_scale_log -> adam_nodecay`).
- **Paramètres exacts vérifiés (analytique == instancié)** : `A0_base_wy=31,319,232`, `A1_spinor_k1=31,344,897`, `A2_loop_k3=31,344,897`, `B1_light23=31,756,801`, `B2_pure0=30,783,105`, `C1_hybrid15_1=31,476,065`.
- **Évaluations non compilées, zéro fuite, `delete_runtime` garanti** : `del compiled_core, compiled_hidden, opt` + `torch._dynamo.reset()` avant évals ; `probe_train_tokens` réservé en queue disjointe de `all_train_ids` ; `rare_mask` calculé exclusivement sur `train_ids` ; `_allocate_runtime` appelle `_delete_runtime(runtime)` dans son `finally` (`run_hbcto_eval.py#L204-L208`).
- **Échantillons qualitatifs réels obligatoires (`AGENTS.md`)** : `example_good` et `example_bad` présents sur les 6 bras pour `eval_raw`, `diabla_p2` et `needle_4k` (+ `generations`).

---

## 3. Commandes reproduites localement (après correctifs)

Toutes exécutées le 2026-12-25 avec exit code `0` (zéro mock) :

1. `uv run --project oracle python -u oracle/looped_spinor_wy.py --n0-only` → **`PHASE2B_LOOPED_SPINOR_WY N0 PASS`** (`1.002 s` CPU).
2. `uv run --project oracle --with pytest pytest -q oracle/test_looped_spinor_wy.py` → **`10 passed in 3.50s`**.
3. `uv run --project oracle python -u oracle/bench_phase2b_spinor_wy_gpu.py --smoke-cpu --arms A0_base_wy,A1_spinor_k1,A2_loop_k3,B1_light23,B2_pure0,C1_hybrid15_1` → **`[PHASE2B DONE] 8.12s`** (`A0..C1` 2 pas CPU réels sur tranche `FineWeb-2 FR` + 6 vraies paires `DiaBLa`).
4. `uv run ruff check oracle/looped_spinor_wy.py oracle/test_looped_spinor_wy.py oracle/bench_phase2b_spinor_wy_gpu.py outputs/colab/run_phase2b_spinor_wy_gpu.py && uv run ruff format --check ...` → **`All checks passed!` / `4 files already formatted`**.
5. `uv run python -m py_compile outputs/colab/run_phase2b_spinor_wy_gpu.py` → exit `0`.
6. `uv run mypy --explicit-package-bases --python-executable oracle/.venv/bin/python --strict --follow-imports=silent oracle/looped_spinor_wy.py oracle/bench_phase2b_spinor_wy_gpu.py outputs/colab/run_phase2b_spinor_wy_gpu.py` → **`Success: no issues found in 3 source files`**.
7. `uv run pytest -q` (`coremind/` hérité) → **`38 passed in 10.11s`**.

*(Attention : [bench_phase2b_spinor_wy_gpu.json](../experiments/research/results/bench_phase2b_spinor_wy_gpu.json) contient actuellement la sortie `--smoke-cpu` (`smoke_cpu: true`), pas un run GPU.)*

---

## 4. Points de vigilance `MINOR` (non bloquants)

1. **`--merge-existing` inter-vagues L4** : `report["meta"]` reflète uniquement la dernière vague exécutée (lancer les 2 vagues sur le même type de GPU pour que `gpu_name`/`vram_gb` restent homogènes).
2. **`_eval_diabla_p2_rich` `auroc_*_ood`** : le `val_tokens` ID n'a pas de `burn_in=64` dans le calcul apparié en longueur (choix volontaire pour apparier exactement `t=1..L_i-1` aux phrases courtes DiaBLa) ; compléter la lecture par `auroc_*_noisy_vs_norm`.
3. **Temps mural réaliste (`Neon`)** : compter **`~21–25 min` sur A100-80GB** (6 bras) ou **`~13.5–17 min` par vague de 3 bras sur L4-24GB** ; ne **jamais** lancer les 6 bras en une seule vague sur L4.

---

## 5. Commandes de lancement Colab recommandées

- **Option recommandée — A100-80GB (1 vague, `~21–25 min`, marge `--max-wall-s 2400`)** :
  ```bash
  uv run --project oracle python -u outputs/colab/run_phase2b_spinor_wy_gpu.py \
      --preferred-gpu A100 --max-wall-s 2400 --wall-s 120 --seq-len 4096 --seed 0 \
      --out experiments/research/results/bench_phase2b_spinor_wy_gpu.json
  ```
- **Repli L4-24GB (2 vagues obligatoires `~13.5–17 min` chacune)** :
  ```bash
  uv run --project oracle python -u outputs/colab/run_phase2b_spinor_wy_gpu.py \
      --preferred-gpu L4 --max-wall-s 1800 --wall-s 120 --seq-len 4096 --seed 0 \
      --arms A0_base_wy,A1_spinor_k1,A2_loop_k3 \
      --out experiments/research/results/bench_phase2b_spinor_wy_gpu.json

  uv run --project oracle python -u outputs/colab/run_phase2b_spinor_wy_gpu.py \
      --preferred-gpu L4 --max-wall-s 1800 --wall-s 120 --seq-len 4096 --seed 0 \
      --arms B1_light23,B2_pure0,C1_hybrid15_1 --merge-existing \
      --out experiments/research/results/bench_phase2b_spinor_wy_gpu.json
  ```
