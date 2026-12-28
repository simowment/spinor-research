# Audit global anti-rustines & élégance architecturale — Gemini Helium (XHigh) (READ-ONLY)

Périmètre vérifié ligne par ligne : `docs/MODEL_SPEC.md`, `oracle/bw_vmf_chunk.py`, `oracle/bw_vmf_crp.py`, `oracle/sphere_vcycle_dm.py`, `oracle/ttt_vmf.py`, `reviews/active_search_bw_vmf_neon_design.md`.

## Findings critiques & majeurs retenus

### 1. Cœur mémoire `BW-vMF-CRP` (`bw_vmf_chunk.py` & `bw_vmf_crp.py`)
- **CRITIQUE — Allocation injective discrète/détachée (`bw_vmf_chunk.py:266-275`)** : seuils durs `p_birth > 0.5 & g_eff > 1e-3` + `argsort` sans gradient ; fuite d'écriture à `p_birth=0.49` ; collision intra-bloc si `B > M`.
- **MAJEURE — Divergence `bw_vmf_chunk.py` ↔ `bw_vmf_crp.py`** : 2 backends (`Σ/W_T` vs `P/d_k`), `gamma_cov` `8×` différent (`1/M` vs `1/(κM)`), `v_prev` non détaché dans `v_hat` en `chunk:193,233` (gradient antagoniste possible), `(1 - p_birth)` manquant sur `v_hat` en `crp:225`, `beta` présent en `crp` absent en `chunk`, `persistent_memory` absent en `chunk`.
- **MAJEURE — `occ_ev = E[ℓ]` ≠ `LSE(ℓ)` + `_LOG_EPS=1e-30` + `cos_0=0.65` + `tau` figé à `d_h=64`** : brise l'invariance d'échelle `D4` et la règle de Bayes CRP exacte (remplaçable par `log α_CRP - logsumexp(ℓ)` avec masquage `-inf` sur slots vides et `τ ∝ √d_h`).
- **MAJEURE — Asymétrie Éq. 1 / Éq. 2 / Éq. 3** : oubli intra-bloc et `g_eff` absents d'Éq. 2 ; taux fixe `gamma_cov` sur `Σ` vs oubli appris `α_c` sur `c_m`. Unifiable par une seule décroissance temps-continu `ρ_t = exp(-α_t g_eff_t Δt_t)` sur `(n_m, s_m^k, s_m^v, Σ)`.
- **MAJEURE — Clamps `1 - 1e-4` & `x_sol` BF16 non renormalisé** (`chunk:283-293`).

### 2. Bloc sphérique & tronc
- **MAJEURE** : `conv1d k=4` (béquille 1D incompatible `persistent_memory` et multimodal 2D/3D/graphes) ; `SwiGLU` euclidien saturé asymétrique (`v_ff` saturé, `v_mem` non saturé) + double squash `rsqrt` + `tanh` dans `exp_sphere_step` (`θ ≤ 0.76 rad`) ; ancrage euclidien `lam_0 * x_0` au lieu de `-λ_0 Log_x(x_0)` ; `head` euclidien non borné ; bug BPTT `crp:2700` (`r=1` vivant même si `warm > 0`) ; arrêt adaptatif `tol` fixe sans compactage.

### 3. Couplage modalité texte
- **CRITIQUE** : `forward_prose` / `step_decode` verrouillés sur `token_ids` entiers BPE + sortie uniquement catégorielle (`CE` sur surface brute vs `D5`), pas de pas physique `Δt_t`, pas de canal d'action `a_t` (`B2`).

### 4. Conception Recherche Active (`active_search_bw_vmf_neon_design.md`)
- **CRITIQUE** : inversion matricielle dans la prose (`Σ = W_T^T W_T` vs code réel `P = Σ^{-1} = W_T W_T^T`) ; `U_hat` monolithique incompatible avec `P6` 0-shot sur `C_err` inédit (doit factoriser `P(succès | a, S, g) × payoff(R, -C_err)`), `g` omis, `U_max` indéfini.
- **MAJEURE** : `EVOI(a_think)` sur `δ_k` géométrique vulnérable à une `Noisy TV` interne ; perturbation tangentielle aléatoire des `J` forks ne génère pas d'hypothèses causales cohérentes ; `b_null`/`σ_c` absents des Éq. 1–3 ; coût réel `O(J^2 · |A_cand|)` ; `H=1` aveugle à `a_tool → a_think`.
