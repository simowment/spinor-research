# Audit Adversarial Mathématique & Système — Phase 2B (`Looped Contracting Spinor-WY`)

- **Auditeur** : `spinor-arch-audit` (indépendant, lecture seule stricte sur `oracle/` et `docs/`)
- **Document audité** : [phase2b_looped_spinor_wy_design.md](../reviews/phase2b_looped_spinor_wy_design.md) (`Rev 1 → Rev 2`)
- **Socles confrontés** : `docs/MODEL_SPEC.md`, `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`, `RESEARCH_LOG.md`, `literature/PAPERS.md`, `oracle/householder_wy.py`, `oracle/bench_phase2_householder_gpu.py`, `oracle/fast_optim.py`, `oracle/gated_fixed_point_loop.py`, `oracle/polyphase_loop.py`, `experiments/research/results/bench_phase2_householder_gpu.json`
- **Verdict final (Round 2)** : **`GO`** (**`0 CRITICAL`**, **`0 MEDIUM`**, **`4 MINOR` points de vigilance à l'implémentation**)

---

## 1. Vérifications empiriques et algébriques exécutées

Toutes les vérifications ci-dessous ont été exécutées localement en lecture seule via `uv run --project oracle python` :

1. **Théorème 1 — Jauge co-rotative $SO(2)^{d_h/2}$ sur noyau `Householder-WY` inchangé (`fp64`, $T = 64, d = 8$)** :
   - `max|y_gauge - y_lab| = 1.998e-15`
   - `max|S_hat @ R(-Phi_T) - S_lab| = 1.776e-15` (identité $(s^\top R(-\Phi)) = (R(+\Phi) s)^\top$ exacte)
   - `max| ||R(-Phi) k||_2 - 1 | = 2.220e-16`
   - Orthogonalité après 64 réflexions isométriques ($\beta = 2, g = 0$) : `6.206e-15`
2. **Stabilité `bf16` colinéaire 512 pas AVEC précession $\omega_t \neq 0$ (`d = 64`)** :
   - $\|\hat{k}_{\text{bf16}}\|_2^2 \in [0.998393, 1.001608]$
   - Compensation $\tilde{\beta}_t = 2 / \max(\|\hat{k}\|_2^2, 10^{-6})$ : **`orth_err_fro = 4.094e-05`** (aucune explosion ni effondrement)
   - À $T = 4096, m = 0$ : $\Phi_{\max} \approx 3963\text{ rad}$, $\operatorname{ulp}_{\text{fp32}}(4000) = 2.38 \times 10^{-4}\text{ rad}$ (sûr jusqu'à 4K ; wrapping/`fp64` documenté dès $T \ge 64\text{K}$).
3. **Comptes de paramètres exacts et empreinte d'état `O(1)` (`V = 8192, D = 512, H = 8, d_h = 64`, cible `31 467 008`)** :
   - `A0_base_wy` (`L=8, d_ff=1344`, `HouseholderWY_nh1`) : **`31 319 232`** (`-0.47 %`), état `1.141 MiB` (correspondance exacte avec `bench_phase2_householder_gpu.json`).
   - `A1_spinor_k1` (`L=8, d_ff=1344`) : **`31 344 897`** (`-0.39 %`), SwiGLU `60.8 %` tronc / `52.7 %` total, état `1.148 MiB` (`with_phi`).
   - `A2_loop_k3` (`L=8, d_ff=1344, K=3`) : **`31 344 897`** (`-0.39 %`), état `3.445 MiB` (`3 × 1.148 MiB`, strictement `O(1)` en `T`).
   - `B1_light23` (`L=16, d_ff=256`) : **`31 756 801`** (`+0.92 %`), SwiGLU `22.8 %` tronc / `19.8 %` total, état `2.297 MiB`.
   - `B2_pure0` (`L=20, d_ff=0`) : **`30 783 105`** (`-2.17 %`), SwiGLU `0.0 %` (conserve `20 × (w_z, w_o)` = `10.49M` params), état `2.871 MiB`.
   - `C1_hybrid15_1` (`15 SpinorWY + 1 FA2-RoPE L9`) : **`31 476 065`** (`+0.03 %`), état `2.15 MiB` + KV 4K `8.00 MiB` = **`10.15 MiB`** (hors `D4` pur, diagnostic borne supérieure).
4. **Quantification `W8A8` et détection du défaut `w_o` (Round 1)** :
   - Sur $\mathcal{M} = (\sqrt{4}\,\mathbb{S}^3)^{D/4}$ (`u` aléatoire uniforme) : `SQNR = 46.84 dB`, `max|u| = 1.9998`, `outlier_ratio <= 2.0` exact.
   - Sur `a = proj_M(y_h) * tanh(z_gate)` (`w_o` entrée) : `max|a| <= 2.0` reste vrai, **mais** `outlier_ratio = 4.195` (`std(z)=0.45`, init), `3.193` (`std(z)=1.0`), `22.627` (`z` creux adversaire) → corrigé proprement dans Rev 2.
5. **Gradient `emb` (`Pi_M` vs `RMSNorm`) et singularité antipodale** :
   - Ratio `||grad_emb(Pi_M)|| / ||grad_emb(RMSNorm)|| = 1.221×` à l'init `std=0.02` (aucune régression vs `A0_base_wy`).
   - Cas antipodal exact `0.5*h + 0.5*(-h) = 0` : `||grad_h1|| = 1.000e3` (`eps=1e-6`), `1.000e4` (`1e-8`), `1.000e6` (`1e-12`) → `eps=1e-6` `fp32` fixé en Rev 2.
6. **Invariance `D4` et `FastMuonAdamW`** :
   - `w_omega` (`[H, D]`) et `freq_log` (`[H, d_h//2]`) ont `min(shape) >= 16` dès `H >= 16` (`D >= 1024`) → routage explicite vers `adam_gates` exigé en `N0-5` à `H=8` et `H=16`.
   - `w_omega ~ N(0, (0.25/sqrt(D))^2)` stabilise la variance d'entrée de `tanh` lors du passage `D = 512 → 1024 → 2048`.
7. **Bibliographie vérifiée** : `arXiv:2412.06464`, `2411.12537`, `2502.10297`, `2505.16381` (PaTH Attention), `2609.24797` (Complex KDA), `2111.05177` (Phantom Gradient), `2410.01131` (nGPT), `2502.05171` (Huginn), `2510.25741` (Ouro), `2612.39608` (Polyphase). Classement honnête `SOCLE_CONNU` (candidat `ASSEMBLAGE_ÉMERGENT` sous preuve `N2` uniquement ; jamais `INÉDIT`).

---

## 2. Synthèse Round 1 → Round 2 (16/16 findings clos)

| Sévérité | # | Constat Round 1 | Statut Rev 2 |
|---|---:|---|---|
| **CRITICAL** | 1 | Théorème 2 & `N0-3` faux sur `w_o` (`outlier_ratio = 4.195..22.627 > 2.0`) | **CLOS** — Séparation explicite $\Pi_{\mathcal{M}}$ (`max\|a\|<=2, ratio<=2, SQNR>=40dB`), `w_o` (`max\|a\|<=2` + logs honnêtes `w_o_outlier_ratio/sqnr`), `ff_down` (non borné). |
| **CRITICAL** | 2 | Arrêt adaptatif §2.3(i).4 creuse des trous d'état dans `(S^{(k,l)}, conv, phi_phase)` | **CLOS** — Mode 1 `readout-only` (0 gain `Core`, états avancés `1..K`) et Mode 2 séquence entière / plafond monotone décroissant `K_max(t) <= K_max(t-1)`. |
| **CRITICAL** | 3 | Budget mural §4.1 (`14.2–15.0 min` L4) contredit Phase 2 (`1292.01 s` pour 5 bras) | **CLOS** — `Gate 5` GPU sauté (`householder_wy.py` inchangé, `-190 s`), `eval_ema` retiré (`-48 s`), évals réduits non compilés : **`~15.1 min` A100 / `~19.5 min` L4** (`--arms` en 2 vagues `<= 10.2 min`). |
| **CRITICAL** | 4 | Confusion train/éval `A2` (`grad_steps=1`) : `K=1` et `h^{(2)} <- h^{(0)}` hors-distribution | **CLOS** — Évaluation `A2` ancrée sur `A2(K=3)` vs `A1`, `K=4,6` vs `K=3` (`K=3 < K=2`), et permutation inter-séquences `h^{(2)}_pi` (marginale exacte) + sonde `A2_loop_k2_bptt`. |
| **MEDIUM** | 5 | Singularité antipodale et `eps` absent dans $\Pi_{\mathcal{M}}$ | **CLOS** — `eps = 1e-6` `fp32` strict + test antipodal/zéro dans `N0-3`. |
| **MEDIUM** | 6 | Contraction `||J_F||_op = 0.75 < 1` survendue post-entraînement (`2/||h+h0||_g` max `3.12`) | **CLOS** — Restreinte à « locale à l'init » ; post-train vérifiée via $\hat{\lambda}_{\text{Lyap}}$ et `K=3→4→6`. |
| **MEDIUM** | 7 | `probe_mlp_gain` (coquille + risque fuite `val`) et `bpc_rare_top20` (rang sur `val`) | **CLOS** — Probe entraînée sur `16` fenêtres `train` disjointes ; `top20` défini sur fréquences `train_ids` avec `bpc` **et** `nats/tok`. |
| **MEDIUM** | 8 | Effet plancher `Needle 4K` exact-match à `120 s` | **CLOS** — Métrique continue principale `needle_delta_nll_bits`. |
| **MEDIUM** | 9 | Évals à longueurs variables risquent des recompiles ; symétrie `(emb, tau_log)` sous `wd=0.01` | **CLOS** — Modèle **non compilé** imposé en éval ; `tau_log.clamp(-2.0, 5.0)` + logs `emb_rms`/`s_logit`. |
| **MEDIUM** | 10 | Formes `N0` CPU `31M × K=6` trop lentes ; confusion `w_z/w_o` et `2.5× fla` sur `B2_pure0` | **CLOS** — Formes compactes CPU (`<10 s`) spécifiées ; `20×(w_z,w_o)=10.49M` et `2.5× fla` explicités. |
| **MINOR** | 11–16 | `w_omega` init `0.25/sqrt(D)`, `r_bar_0=r_0` (`t>=64`), libellé `3 Fwd + 1 Bwd (≈2 Fwd-eq)`, wrap `T>=64K`, `eval_raw` seul, `DiaBLa 120p` + contrat `TTT-FK` | **6/6 CLOS**. |

---

## 3. Spécification approuvée (résumé de référence pour l'implémentation)

- **3 équations, 2 constantes sans dimension** : `alpha_gilb = 0.5`, `lambda_fp = 0.05` (`eps = 1e-6` `fp32` dans $\Pi_{\mathcal{M}}$, `tau_log.clamp(-2.0, 5.0)`).
- **Précession `SO(2)^{d_h/2}` en jauge co-rotative** : `cumsum` scalaire `[B, H, T]` + rotation `R(-Phi_t)` `2×2` sur `q, k` avant cast `bf16` et compensation `beta_eff`, appel strictement inchangé à `householder_wy` (`fla` / Triton `2+2`).
- **6 bras orthogonaux (`~30.8–31.8M`, `T=4096`, `120 s` train/bras, `seed=0`, `FineWeb-2 FR` propre, `V=8192`)** : `A0_base_wy`, `A1_spinor_k1`, `A2_loop_k3`, `B1_light23`, `B2_pure0`, `C1_hybrid15_1`.
- **Portes `N0` CPU bloquantes** : `N0-1..N0-5` compactes (`< 10 s`, zéro mock) avant tout lancement GPU.

---

## 4. Points de vigilance `MINOR` à l'implémentation (non bloquants)

1. **`N0-3` test antipodal (`max|grad| <= 2e3`)** : évaluer sur une perte unitaire par groupe (`mid.sum()` sur un seul groupe `[1, 4]` ou `mean` par coordonnée) afin de tester la vraie borne dérivée `0.5 / sqrt(eps) = 500 <= 2e3` sans gonflement artificiel par nombre de groupes.
2. **Parité `B2_pure0` vs `B1_light23` (`30.78M` vs `31.76M`, écart `3.1 %`)** : direction conservative (`B2` a moins de paramètres que `A0/A1/B1`) ; journaliser `n_params` exact et ne jamais masquer le différentiel `steps`/`tok_per_s` dû aux `2.5×` appels `@torch.compiler.disable` `fla`.
3. **Marge murale Colab & compilation `A2_loop_k3`** : lancer avec `--max-wall-s 1800` (marge pour BPE + transferts) et utiliser `--arms` en 2 vagues sur L4. Dans `A2_loop_k3`, s'assurer que les itérations `k = 1, 2` sous `torch.no_grad()` ne retiennent aucun graphe d'activation ni état `fla`, et mesurer `compile_s` séparément de `wall_s_excl_compile` (vérifier 0 recompile pendant le train et 0 appel compilé en éval).
4. **Couche attention diagnostique `C1_hybrid15_1`** : vérifier que `FastMuonAdamW` route `q_proj/k_proj/v_proj/o_proj` vers Muon et `q_norm/k_norm` vers `adam_nodecay`, et rapporter séparément les stats `W8A8` de la couche attention (ex. entrée `o_proj`) face aux couches `Spinor-WY`.
