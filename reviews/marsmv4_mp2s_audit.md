# Audit mathématique & empirique — `MP-2S` (`evaccorp/MarsMV4`)

**Verdict : `CONNU_OU_MINEUR`** *(avec deux nuances utiles : (1) le sous-module `S2LlgDyadicF64` est `SPECIFIQUE_CUDA_OTHELLO` ; (2) la brique `MP-2S` est une instanciation propre mais non inédite de descente polaire préconditionnée `Shampoo(p=1/4) + Muon/PolarGrad + Moonlight RMS`, non scalable en l'état hors petits modèles `d <= 160` en FP64 CPU — en revanche, son gain mesuré sur le lookup `d0` de `M3_unified_gk_fp` motive de tester `FastMuonAdamW` + `WSD 1-sqrt` face à `AdamW`.)*

Sources inspectées (branche `master`, SHA arbre `420e29b58196f2a6270bd178c97a2411ea9bc08f`) :
- `src/mp2s_optimizer.h` (623 lignes)
- `src/marsv4_train.cu` (lignes 8544–9166 : `BuildV4Mp2sMatrices`, `VerifyV4Gates`, `marsv4_train_main`)
- `README.md`, `ARCHITECTURE.md`

---

## 1. Équations exactes lues ligne par ligne (`src/mp2s_optimizer.h`)

### 1.1 Schedule `WSD 1 - sqrt(q)` (`WsdSchedule::Eval`, l. 24–40)
Pour $p = \mathrm{clip}(\text{prog}, 0, 1)$, `warmup_frac` $= w$ (`0.05`), `quench_start` $= q_0$ (`0.80`) :
$$\eta(p) = \begin{cases} \eta_{\max} \cdot \dfrac{p}{w} & p < w, \\ \eta_{\max} & w \le p < q_0, \\ \eta_{\min} + (\eta_{\max} - \eta_{\min})\left(1 - \sqrt{\mathrm{clip}\!\left(\dfrac{p - q_0}{1 - q_0}, 0, 1\right)}\right) & p \ge q_0. \end{cases}$$

### 1.2 Partition & clipping (`BuildV4Mp2sMatrices`, `marsv4_train.cu` l. 8546–8593 ; `Step`, l. 370–394)
- Toutes les matrices 2D $(m \ge 2, n \ge 2)$ vont dans `mat_slots` (embeddings compris : `tile_emb`, `hopf_w`, `orbit_emb`, etc., soit `34` slots = `87,5 %` des `32 666` paramètres de MarsMV4). Les autres paramètres (1D, scalaires, repères $SO(3)$) vont dans un `AdamW` découplé FP32 (`beta1=0.9`, `beta2=0.999`, `eps=1e-8`).
- Clipping global $L_2$ identique sur les deux branches (`clip=1.0`, calculé en FP64) : $g_{\text{scale}} = \min\!\left(1, \frac{\text{clip}}{\|G\|_2 + 10^{-12}}\right)$.
- **Seuil de désactivation silencieuse (`Init`, l. 285–289)** : `use_L = (2 <= m <= max_precond_dim)`, `use_R = (2 <= n <= max_precond_dim)` avec `max_precond_dim = 160`. Au-delà, `MP-2S` se dégrade en `MP-1S` (un seul côté préconditionné) ou en `Polar-Muon` pur (`use_L = use_R = false`).

### 1.3 Momentum Nesterov & covariances de Kronecker normalisées par trace (l. 417–439)
Sur chaque matrice $G_t \in \mathbb{R}^{m \times n}$ écrêtée (en FP64) :
$$M_t = \mu M_{t-1} + (1 - \mu) G_t, \qquad M^{\text{nes}}_t = \mu M_t + (1 - \mu) G_t \qquad (\mu = 0.90,\ \text{sans correction de biais}).$$
Si $\|G_t\|_F^2 > 10^{-24}$ (avec $\beta_c^{(1)} = 0$, $\beta_c^{(t>1)} = 0.95$) :
$$L_t = \beta_c L_{t-1} + (1 - \beta_c)\,\frac{m}{\|G_t\|_F^2}\,G_t G_t^\top, \qquad R_t = \beta_c R_{t-1} + (1 - \beta_c)\,\frac{n}{\|G_t\|_F^2}\,G_t^\top G_t.$$
Chaque pas force $\mathrm{Tr}(\text{terme courant}) = d$, rendant la métrique invariante à la norme du gradient (au risque de surpondérer des pas très bruités de faible norme).

### 1.4 Amortissement heuristique et racine inverse $C^{-1/4} O$ sans SVD (l. 141–215, 442–464)
Déclenché à $t = 1$ ou $t \bmod K = 0$ (`K=5` dans l'en-tête, **`K=10`** dans `marsv4_train.cu` l. 8836). Pour chaque côté $C \in \{L_t, R_t\}$ de dimension $d$ :
$$N_{\mathrm{eff}} = \min\!\left(t, \frac{1}{1-\beta_c}\right)\max(m, n), \qquad \lambda_{\mathrm{MP}} = \mathrm{clip}\!\left(\sqrt{\frac{d}{N_{\mathrm{eff}}}}, \lambda_{\min}, 0.50\right) \quad (\lambda_{\min}=0.05),$$
$$\hat{C} = (1 - \lambda_{\mathrm{MP}})\,\frac{d}{\mathrm{Tr}(C)}\,\frac{C + C^\top}{2} + \lambda_{\mathrm{MP}} I_d.$$
La mise à jour couplée à droite de Newton–Schulz pour $P \to A^{-1/2} O$ ($A \succ 0$) utilise une borne supérieure spectrale exacte sans SVD ni *power iteration* :
$$S = P^\top A P, \qquad \alpha_{\text{tight}} = \max\!\Bigl(10^{-12},\ \min\bigl(\|S\|_\infty,\ 1 + \|S - I\|_F,\ \max(10^{-12}, \mathrm{Tr}(S))\bigr)\Bigr),$$
$$s = \min\!\left(1, \frac{2}{\alpha_{\text{tight}}}\right), \qquad P \leftarrow \frac{\sqrt{s}}{2}\,P\,(3I - s S).$$
Validité mathématique : comme $S \succeq 0$, chacune des trois quantités majore $\lambda_{\max}(S)$ (Gershgorin/norme submultiplicative, Weyl/Frobenius, positivité des valeurs propres), donc $s S$ reste dans $(0, 2]$. Deux étages (`iters = 6` si `steps_seen <= K`, puis `2` en *warm-start*) maintiennent :
1. $Z \to \hat{C}^{-1/2}$ (resymétrisé à chaque itération), puis $Y = \frac{1}{2}(\hat{C} Z + Z \hat{C}) \approx \hat{C}^{+1/2}$ ;
2. $P_4 \to Y^{-1/2} O = \hat{C}^{-1/4} O$ ($O \in O(d)$ orthogonal arbitraire).

`ComputeExactQFromP4` calcule $Q = (P_4 P_4^\top)^2 = \hat{C}^{-1}$ (annulation exacte de $O$), mais **`GetExactQL`/`GetExactQR` ne sont jamais appelés** dans `Step()` ni dans `marsv4_train.cu` (uniquement en vérification `Gate B`).

### 1.5 Pas polaire préconditionné, greffe RMS & weight decay (l. 219–257, 467–514)
1. Blanchiment : $\tilde{M} = P_{4,L}^\top M^{\text{nes}}_t P_{4,R}$.
2. Facteur polaire `PolarNS5` : **exactement** les coefficients quintiques de Keller Jordan (`a = 3.4445, b = -4.7750, c = 2.0315`, 5 itérations, normalisation `1 / (||M||_F + 1e-7)`, transposée si $m > n$).
3. Déblanchiment : $U_{\mathrm{MP}} = P_{4,L}\,U_{\text{pol}}\,P_{4,R}^\top$.
   Par équivariance orthogonale de $\mathrm{NS}_5$, les jauges $O_L, O_R$ s'annulent exactement :
   $$U_{\mathrm{MP}} = \hat{L}^{-1/4}\,\mathrm{NS}_5\!\bigl(\hat{L}^{-1/4} M^{\text{nes}}_t \hat{R}^{-1/4}\bigr)\,\hat{R}^{-1/4}.$$
   C'est exactement la direction de **plus forte descente sous la norme spectrale pondérée par Kronecker** $\|\hat{L}^{1/4} \Delta W \hat{R}^{1/4}\|_2 \le \epsilon$, avec $\langle M^{\text{nes}}_t, U_{\mathrm{MP}}\rangle = \langle \tilde{M}, U_{\text{pol}}\rangle > 0$.
4. Greffe RMS Frobenius (l. 510) + weight decay découplé (l. 511–513) :
   $$\eta_{\text{mat}} = \eta \cdot \text{mat\_lr\_mult}, \qquad s_{\text{step}} = \eta_{\text{mat}} \cdot \text{rms\_mult} \cdot \sqrt{\max(m, n)} \cdot \frac{\|U_{\text{pol}}\|_F}{\|U_{\mathrm{MP}}\|_F},$$
   $$W_{t+1} = W_t (1 - \eta \cdot \text{wd}) - s_{\text{step}}\,U_{\mathrm{MP}}.$$
   À noter : `wd` utilise $\eta$ et **non** $\eta_{\text{mat}}$. Défauts en-tête : `rms_mult=0.20, mat_lr_mult=1.0, refresh=5` ; surcharges dans `marsv4_train.cu` (l. 8834–8836) : `rms_mult=0.25, mat_lr_mult=1.50, refresh=10`.

### 1.6 `S2LlgDyadicF64` (l. 59–99) — hors optimiseur
Sous-routine exacte de subdivision dyadique en 12 FLOPs pour le pas Cayley $SO(3)$ + boost de Lorentz Padé $SO^+(3,1)$ sur $S^2$ (`r_half = r/(1+sqrt(1+||r||^2))`, `p_half = p/(1+sqrt(1-0.25||p||^2))`). Mathématiquement propre mais **strictement spécifique** à l'intégrateur de spineurs $S^2$ de MarsMV4 (`SPECIFIQUE_CUDA_OTHELLO`).

---

## 2. Comparaison à la littérature 2024–2026

| Composante de `MP-2S` | Équivalent connu | Statut |
|---|---|---|
| $P_4 = \hat{L}^{-1/4}, \hat{R}^{-1/4}$ sur covariances EMA `G G^T`, `G^T G` | **Shampoo** (Gupta et al., 2018) / **SOAP** (Vyas et al., 2024) | Connu |
| $\mathrm{NS}_5$ (`3.4445, -4.7750, 2.0315`) + Nesterov EMA | **Muon** (Jordan, 2024) ; raffiné par *Polar Express* / *CANS* (2025–2026) | Connu (copié à 4 décimales) |
| Blanchiment $\to$ polaire $\to$ déblanchiment | **PolarGrad** / descente polaire sous métrique (Lau, Long & Su, 2025) / **SOAP–Muon** | Connu (assemblage cohérent) |
| `0.20 * sqrt(max(m, n))` | **Moonlight** (Liu et al., 2025, `arXiv:2502.16982`) — alignement RMS sur AdamW | Connu (`rms_mult=0.20` exact) |
| `pol_fnorm / ump_fnorm` | Rescaling Frobenius pour compenser la distorsion AM–HM de la métrique | Ajustement pratique simple |
| `TightSpecBound` + `NsInvSqrtStep` à deux étages + `Q=(P4 P4^T)^2` | Itération de Schulz couplée (Higham, 2008) avec majorant Gershgorin/Frobenius/trace | Astuce numérique propre (zéro SVD) |
| `lam_MP = clip(sqrt(d / N_eff), 0.05, 0.50)` | Shrinkage linéaire type Ledoit–Wolf / heuristique Marchenko–Pastur | Heuristique (surestime $N_{\mathrm{eff}}$ si gradients corrélés) |
| `WSD 1 - sqrt(q)` | **Hägele et al. (NeurIPS 2024)**, `arXiv:2405.18392` | Connu |
| `Cautious WD` / `NorMuon` | Non présents dans `mp2s_optimizer.h` | Absent |

**Faiblesse de la preuve dans `evaccorp/MarsMV4`** : le `README.md` rapporte `Val-4K MAE : 4.18d -> 3.96d` (`Top1 : 60.8 % -> 60.9 %`) en comparant `MP-2S + WSD` (avec `rms_mult=0.25, mat_lr_mult=1.50, TF32, SWA`) à un ancien champion `AdamW + cosine`, **sans aucune ablation isolant** l'optimiseur, le schedule, la métrique Kronecker ou le ratio de LR.

**Incompatibilité de mise à l'échelle (`D2`/`D4`)** : `marsv4_train.cu` (l. 9110–9112) télécharge les gradients sur CPU à chaque pas (`DownloadGrads()` $\to$ OpenMP FP64 $\to$ `UploadParams()`), avec coût $O(m^3 + n^3)$ par rafraîchissement et coupure dure à `max_precond_dim=160`. Acceptable à `32,6K` paramètres (`63,8 Ko`), non viable pour nos cœurs GPU `13M–35M+` (`d=512..4096`).

---

## 3. Vérification `N0` & Benchmark contrôlé `N1` CPU

### 3.1 Port PyTorch & tests `N0`
- Implémentation stricte : [oracle/mp2s_optimizer.py](../oracle/mp2s_optimizer.py) (`mypy --strict --follow-imports=silent`, zéro `Any`, zéro `# type: ignore`).
- Tests déterministes : [oracle/test_mp2s_optimizer.py](../oracle/test_mp2s_optimizer.py) — **`5/5 PASS`** (`wsd_1sqrt_lr`, `Gate B` `Q=(P4 P4^T)^2 == C^{-1}` à $\kappa=64$ et jauge $O$ asymétrique, `Gate C` descente stricte, parité pas-à-pas + invariance de jauge $(O_L, O_R)$, weight decay exact `(1 - lr * wd)` & stabilité `0 / 1e-12 / 1e6`, convergence sur quadratique tournée $\kappa=100$ + déterminisme).
- Commande : `uv run --project oracle --with pytest pytest -q oracle/test_mp2s_optimizer.py`

### 3.2 Benchmark `N1` (`clrs_sink_color`, `steps=600`, `batch_size=32`, `lr=1.5e-3`, `seeds=0,1`, `n_eval=128`, `k_eval=18`)
Commande exacte :
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --project oracle python -u oracle/bench_mars_mp2s_n1.py --steps 600 --seeds 0,1 --workers 12 --out experiments/research/results/bench_mars_mp2s_n1.json
```
Résultats complets : [experiments/research/results/bench_mars_mp2s_n1.json](../experiments/research/results/bench_mars_mp2s_n1.json) (`total_wall_s = 1834.52 s` sous charge CPU partagée avec un autre run parallèle ; un run isolé `OMP_NUM_THREADS=1` tourne en `~1,66 s/10 st` sur `M1`).

Couverture des slots (`max_precond_dim=160`) :
- `M1_modded_gpt_looped` (`237 652` params) : `MP-2S` `32,8 %` (`77 904`), `MP-1S` `67,2 %` (`159 744`), `Scalar` `0,0 %` (`4`).
- `M3_unified_gk_fp` (`236 292` params) : `MP-2S` `41,3 %` (`97 488`), `MP-1S` `58,5 %` (`138 240`), `Scalar` `0,2 %` (`564`).

| Bras | Condition | `ID` (mean±std) | `OOD` (mean±std) | `loss` | `d0` | `d1` | `d5` | `d16` | Temps/run |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M1_modded_gpt_looped` | `adamw_cos` | `0.3659 ± 0.0013` | `0.2529 ± 0.0127` | `1.2835` | `0.977` | `0.234` | `0.246` | `0.262` | `739 s` |
| `M1_modded_gpt_looped` | `adamw_wsd` | `0.3639 ± 0.0059` | `0.2354 ± 0.0010` | `1.2792` | `1.000` | `0.246` | `0.246` | `0.277` | `735 s` |
| `M1_modded_gpt_looped` | `mp2s_cos` | `0.3360 ± 0.0312` | `0.2344 ± 0.0371` | `1.3169` | `0.895` | `0.184` | `0.242` | `0.172` | `995 s` |
| `M1_modded_gpt_looped` | `mp2s_wsd` | `0.3665 ± 0.0085` | `0.2520 ± 0.0352` | `1.2919` | `0.969` | `0.277` | `0.238` | `0.246` | `984 s` |
| `M3_unified_gk_fp` | `adamw_cos` | `0.2845 ± 0.0033` | `0.2549 ± 0.0263` | `1.3449` | `0.586` | `0.207` | `0.211` | `0.234` | `1743 s` |
| `M3_unified_gk_fp` | `adamw_wsd` | `0.2955 ± 0.0183` | `0.2324 ± 0.0137` | `1.3364` | `0.481` | `0.281` | `0.266` | `0.219` | `1736 s` |
| `M3_unified_gk_fp` | `mp2s_cos` | `0.3314 ± 0.0137` | `0.2559 ± 0.0097` | `1.3358` | `0.734` | `0.195` | `0.270` | `0.254` | `1812 s` |
| `M3_unified_gk_fp` | **`mp2s_wsd`** | **`0.3659 ± 0.0000`** | `0.2354 ± 0.0048` | **`1.2890`** | **`0.980`** | `0.231` | `0.254` | `0.238` | `1828 s` |

Échantillons bruts enregistrés (`M3_unified_gk_fp | mp2s_wsd | seed=0`) :
- **Bonne réponse (`d=0`)** : `... n22:c6 ... | Q: n28 n25 n32 n30 n15 n21 [*n22*] n12` → attendu `6`, prédit `6`.
- **Mauvaise réponse (`d=1`)** : `... n11:c0 ... n1->n11 ... | Q: n35 [*n1*] n0 n3 n12 n16 n27 n17` → attendu `0`, prédit `5`.

---

## 4. Lecture scientifique & recommandation

1. **Aucune maîtrise multi-sauts à 600 pas** : les 4 conditions plafonnent à `~0.24–0.26` sur `d >= 1` (choix parmi les 4 ancres).
2. **Gain net sur `M3_unified_gk_fp` à `d0` uniquement** : `mp2s_wsd` fait passer `d0` de `0.586` (`adamw_cos`) à **`0.980`** (`+0.0814` ID, `-0.0559` loss), avec `mp2s_cos` déjà à `+0.0469` (`0.734`) alors qu'`adamw_wsd` régresse sur `d0` (`0.481`). Sur `M1_modded_gpt_looped`, `MP-2S` est au mieux égal à `AdamW` (`+0.0006` ID en WSD, `-0.0299` en cosinus, surcoût CPU `1.33×`).
3. **Limite de ce banc** : aucun bras `muon_wsd` (`use_precond=False`) n'a été lancé, donc l'effet de la **métrique de Kronecker** ($P_{4,L}, P_{4,R}$) n'est **pas** isolé de la simple **orthogonalisation polaire + RMS** (`Muon` déjà présent dans [oracle/fast_optim.py](../oracle/fast_optim.py)).
4. **Action recommandée pour `agi`** : ne **pas** adopter `MP-2S` FP64 CPU en production (trop lent et plafonné à `d=160`). Retenir l'idée **directement exploitable et gratuite** : comparer **`FastMuonAdamW` + `WSD 1-sqrt`** (déjà GPU-batché) contre `AdamW` sur `M3_unified_gk_fp` / `Householder-WY` lors du prochain run GPU, et garder [oracle/mp2s_optimizer.py](../oracle/mp2s_optimizer.py) uniquement comme sonde de référence `N0/N1` (éventuellement avec `--use-precond=0` pour isoler Kronecker vs Muon pur).
