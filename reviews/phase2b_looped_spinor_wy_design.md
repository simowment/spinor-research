# Phase 2B — Spécification Mathématique & Plan d'Ablation : `Looped Contracting Spinor-WY` (Rev 2)

Statut : **Révision 2 — intègre l'ensemble des 16 corrections (`4 CRITICAL`, `6 MEDIUM`, `6 MINOR`) de l'audit adversarial Round 1 (`@spinor-arch-audit`)** — lecture seule maintenue sur `oracle/` et `docs/` jusqu'au verdict `0 CRITICAL`.

Socle mesuré étendu : `HouseholderWY_nh1` (`oracle/householder_wy.py`, `31 319 232` params, 0 couche Transformer, L4 `T = 4096`, `120 s` muraux) : **`1,6886 bpc`** brut vs `ModernTransformer` `1,8011` (`−0,1125 bpc`), **`1,6387`** vs `1,7127` avec `TTT-FK`, **`DiaBLa P2 2,0356`** vs `2,1212` (`200` paires), état `O(1)` **`1,141 Mio`**, opérateur **`1,08×`** à 4K / **`1,86×`** à 8K vs FlashAttention-2 (`experiments/research/results/bench_phase2_householder_gpu.json`).

---

## 1. Principe Variationnel Unique & 3 Équations Propres (`D1–D5`, `≤ 2` constantes)

### 1.1 Principe unique : Flot Dissipatif–Symplectique Discret (LLG–WY) sur Variété Spineur Compacte

L'équation de Landau–Lifshitz–Gilbert (LLG) $\dot{s} = -\gamma(s \times H_{\text{eff}}) - \alpha(s \times (s \times H_{\text{eff}}))$ décompose toute dynamique sur variété compacte en **(i) une précession symplectique conservatrice** (isométrie orthogonale préservant exactement la norme) et **(ii) un amortissement dissipatif de Gilbert** (descente de gradient riemannienne contractante vers un point fixe, bornant strictement les activations).

Phase 2B réalise ce principe unique sur les deux axes du calcul sans aucun empilement ad hoc ni modification du noyau `fla` / Triton `2+2` `ReWY` :
- **Axe temporel ($t = 1 \dots T$)** : précession symplectique planaire $R(\omega_t)^\top \in SO(2)^{d_h/2}$ couplée à la descente associative orthogonale `Householder-WY` dans $O(d_h)$ ($\beta_t \in [0, 2]$).
- **Axe de relaxation interne ($k = 1 \dots K$)** : contraction amortie de Krasnosel'skii–Mann / Gilbert sur le produit de sphères spineurs $SU(2) \cong \mathbb{S}^3$ :
  $$\mathcal{M} := \big(\sqrt{4}\,\mathbb{S}^3\big)^{D/4} \subset \mathbb{R}^D, \qquad \Pi_{\mathcal{M}}(u)_g := \frac{u_g}{\sqrt{\tfrac{1}{4}\|u_g\|_2^2 + \varepsilon}} \quad (g = 1 \dots D/4, \;\; \mathbf{\varepsilon = 10^{-6}\text{ en fp32 strict}}).$$
  Fixer $\varepsilon = 10^{-6}$ en `fp32` strict borne le gradient même à la singularité antipodale exacte ($u_g = 0 \implies \|\nabla \Pi_{\mathcal{M}}\| \le 10^3$, fini et contrôlé par `clip_grad_norm_fast(..., 1.0)`).

### 1.2 Les 3 équations normatives (exactement `2` constantes sans dimension)

1. **Équation (1) — Récurrence Symplectique–Householder en jauge co-rotative** (pour chaque tête $h \in \{1 \dots H\}$, $d_h = 64$, $\|\tilde{k}_t\|_2 = \|\tilde{q}_t\|_2 = 1$) :
   En repère physique, l'état $\tilde{S}_t \in \mathbb{R}^{d_h \times d_h}$ évolue selon
   $$\tilde{S}_t = e^{g_t}\,\tilde{S}_{t-1}\,R(\omega_t)^\top\!\left(I - \beta_t \tilde{k}_t \tilde{k}_t^\top\right) + \beta_t v_t \tilde{k}_t^\top, \qquad y_t = \tilde{S}_t \tilde{q}_t,$$
   avec $R(\omega_t) = \bigoplus_{m=0}^{d_h/2 - 1} \begin{pmatrix} \cos\omega_{t,m} & -\sin\omega_{t,m} \\ \sin\omega_{t,m} & \cos\omega_{t,m} \end{pmatrix} \in SO(2)^{d_h/2}$ et vitesse angulaire de Larmor factorisée :
   $$\omega_{t,h,m} = \theta_{h,m}\,\delta_{t,h}, \qquad \delta_{t,h} = \tanh(W_\omega x_t + b_\omega)_h \in (-1, 1), \qquad \theta_{h,m} = \pi \tanh\!\left(\frac{e^{f_{\log, h, m}}}{\pi}\right) \in (0, \pi).$$
   En posant la phase cumulée $\Phi_{t,h,m} = \theta_{h,m}\sum_{r=1}^{t}\delta_{r,h}$ et l'état en jauge co-rotative $\widehat{S}_t := \tilde{S}_t R(\Phi_t)$ (**Théorème 1**), la récurrence s'écrit exactement sous forme **`Householder-WY` standard non modifiée** :
   $$\boxed{\widehat{S}_t = e^{g_t}\,\widehat{S}_{t-1}\!\left(I - \tilde{\beta}_t \hat{k}_t \hat{k}_t^\top\right) + \tilde{\beta}_t v_t \hat{k}_t^\top, \qquad y_t = \widehat{S}_t \hat{q}_t}$$
   où $\hat{k}_t = \operatorname{bf16}\!\big(R(-\Phi_t)\tilde{k}_t\big)$, $\hat{q}_t = \operatorname{bf16}\!\big(R(-\Phi_t)\tilde{q}_t\big)$ et $\tilde{\beta}_t = \dfrac{2\sigma(W_\beta x_t + b_\beta)}{\operatorname{detach}(\|\hat{k}_t\|_2^2 + \varepsilon)}$ (compensation exacte de norme quantifiée Phase 2 appliquée **après** rotation + cast `bf16`).

2. **Équation (2) — Contraction bouclée de Gilbert–Mann sur $\mathcal{M}$ et lecture linéaire `Kraft = 1`** :
   Avec $h^{(0)} = \Pi_{\mathcal{M}}(\operatorname{emb}(x))$, un cœur homogène partagé $\operatorname{Core}_\theta$ de $L$ blocs `SpinorWYBlock`, et une température inverse scalaire bornée $s_{\text{logit}} = \exp(\operatorname{clamp}(\tau_{\log}, -2{,}0, 5{,}0)) \in [0{,}135, 148{,}4]$ :
   $$\boxed{
   \begin{aligned}
   h^{(1)} &= \tilde{h}^{(1)} = \Pi_{\mathcal{M}}\!\big(\operatorname{Core}_\theta(h^{(0)})\big), \\
   \tilde{h}^{(k)} &= \Pi_{\mathcal{M}}\!\Big(\operatorname{Core}_\theta\!\big(\Pi_{\mathcal{M}}(h^{(k-1)} + h^{(0)})\big)\Big), \qquad h^{(k)} = \Pi_{\mathcal{M}}\!\Big((1 - \alpha_{\text{gilb}})\,h^{(k-1)} + \alpha_{\text{gilb}}\,\tilde{h}^{(k)}\Big) \quad (k = 2 \dots K), \\
   p_\theta(\cdot \mid x_{\le t}) &= \operatorname{softmax}\!\Big(s_{\text{logit}}\,W_{\text{head}}\,h_t^{(K)}\Big).
   \end{aligned}
   }$$
   - À $K = 1$, $h^{(1)} = \tilde{h}^{(1)}$ coïncide exactement avec le régime non bouclé sans dilution par $h^{(0)}$.
   - **Garde anti-dérive de jauge `(emb -> c*emb, tau_log -> tau_log - ln c)`** : le bornage explicite `tau_log.clamp(-2.0, 5.0)` empêche `weight_decay = 0.01` sur `emb.weight` d'écraser `emb` vers `0` en compensant par `tau_log -> +inf` ; `emb_rms` et `s_logit` sont obligatoirement journalisés pour chaque bras.
   - **Contrat `TTT-FK`** : `forward_logits_and_hidden(x)` retourne exactement `(s_logit * head(h^{(K)}), h^{(K)})`, préservant la parité exacte avec `TttFkAdapter` (`Kraft = 1`).

3. **Équation (3) — Objectif variationnel unique & Tension Gliale endogène (`0` paramètre supplémentaire)** :
   $$\boxed{\mathcal{L}(\theta) = \mathcal{L}_{\text{CE}}\!\big(p_\theta(\cdot \mid x),\,y\big) + \lambda_{\text{fp}} \cdot \frac{1}{D}\,\mathbb{E}\!\left[\big\|\tilde{h}^{(K)} - \operatorname{sg}(h^{(K-1)})\big\|_2^2\right], \qquad \tau_t^{\text{glia}} = \big(r_t^{(K)} - \bar{r}_{t-1}\big)_+}$$
   où le résidu géodésique borné $r_t^{(k)} := \frac{1}{\sqrt{D}}\|\tilde{h}_t^{(k)} - h_t^{(k-1)}\|_2 \in [0, 2]$ est bien défini pour tout $k \ge 1$ (y compris à $K = 1$ sur `A1/B1/B2` via $r_t^{(1)} = \frac{1}{\sqrt{D}}\|\tilde{h}_t^{(1)} - h_t^{(0)}\|_2$). La trace causale lente s'initialise sans transitoire par $\bar{r}_0 = r_0^{(K)}$ puis $\bar{r}_t = (1 - \frac{1}{C})\bar{r}_{t-1} + \frac{1}{C} r_t^{(K)}$ ($C = 64$, taille de chunk déjà fixée ; les $C = 64$ premiers tokens de chaque fenêtre sont exclus du calcul d'`AUROC` Glial).

**Décompte strict des constantes sans dimension introduites** : exactement **`2`** :
1. **`alpha_gilb = 0.5`** — facteur d'amortissement de Krasnosel'skii–Mann (fixe, 0 paramètre).
2. **`lambda_fp = 0.05`** — poids de la pénalité de point fixe (`~0,4 %` de $\mathcal{L}_{\text{CE}}$ ; calculée sur $\tilde{h}^{(K)} - \operatorname{sg}(h^{(K-1)})$ **avant** amortissement et sur $\mathcal{M}$, donc doublement immunisée contre toute triche d'échelle `RESEARCH_LOG.md` §1 et contre le gel $\alpha_{\text{gilb}} \to 0$).

---

## 2. Preuves Algébriques, Flux de Gradient, Noyau GPU & Architecture Modulaire (Axes A, B, C)

### 2.1 Axe A — Précession Symplectique + Boucle Contractante (0 casse vitesse, 0 recompile)

#### (i) Théorème 1 : Équivalence exacte de jauge co-rotative (zéro modification du noyau `fla` / Triton `2+2`)
*Preuve* : Le tore maximal $SO(2)^{d_h/2} \subset SO(d_h)$ est abélien, donc $\Omega_t := R(\Phi_t) = \prod_{r=1}^t R(\omega_r) = R(\omega_t)\Omega_{t-1}$ vérifie $R(\omega_t)^\top \Omega_t = \Omega_{t-1}$ et $\Omega_t \Omega_t^\top = I$. En multipliant l'équation physique $\tilde{S}_t = e^{g_t}\tilde{S}_{t-1} R(\omega_t)^\top(I - \beta_t \tilde{k}_t \tilde{k}_t^\top) + \beta_t v_t \tilde{k}_t^\top$ à droite par $\Omega_t$ et en insérant $\Omega_t \Omega_t^\top$ :
$$\widehat{S}_t = e^{g_t}(\tilde{S}_{t-1}\Omega_{t-1})\!\left(I - \beta_t (\Omega_t^\top \tilde{k}_t)(\Omega_t^\top \tilde{k}_t)^\top\right) + \beta_t v_t (\Omega_t^\top \tilde{k}_t)^\top, \qquad y_t = (\widehat{S}_t \Omega_t^\top)\tilde{q}_t = \widehat{S}_t(\Omega_t^\top \tilde{q}_t).$$
*Conséquences exactes* :
- **Isométrie & contraction de Lyapunov** : $\|R(-\Phi_t)\tilde{k}_t\|_2 = \|\tilde{k}_t\|_2 = 1$, $\|\widehat{S}_t\|_F = \|\tilde{S}_t\|_F$, et $\|R(\omega_t)^\top(I - \beta_t \tilde{k}_t \tilde{k}_t^\top)\|_{\text{op}} = \max(1, |1 - \beta_t|) \le 1 \;\forall \omega_t, \forall \beta_t \in [0, 2]$. Pour $\beta_t = 0$, $M_t = R(\omega_t)^\top$ possède $d_h/2$ paires de valeurs propres complexes conjuguées $e^{\pm i\omega_{t,m}}$ et ne commute pas avec $(I - \beta_t \tilde{k}_t \tilde{k}_t^\top)$ dès que $\tilde{k}_t$ couple plusieurs plans $2 \times 2$.
- **Coût noyau quasi nul (`< 1 %`)** : $\Phi_{t,h,m} = \theta_{h,m} C_{t,h}$ ne nécessite qu'**un seul `cumsum` scalaire par tête** $C_{t,h} = \sum_{r \le t} \delta_{r,h}$ sur `[B, H, T]` (`< 0,02 ms` en `fp32` sur L4, exact à `ulp ≈ 2,4e-4 rad` jusqu'à `T = 4096` ; pour `T >= 64K` en Phase 3, passer `C_{t,h}` en `fp64` ou wrappé par chunks), suivi d'une rotation $2 \times 2$ fusionnée par `torch.compile`, puis de l'appel **strictement inchangé** à `householder_wy` (`fla.ops.gated_delta_rule` / Triton `2+2` `ReWY`).
- **Coût paramètres & initialisation invariante en $D$ (`D4`)** : `w_omega: Linear(D, H, bias=True)` + `freq_log: Parameter(H, d_h // 2)` = `4 360` params/couche (`34 880` params sur 8L = **`0,11 %`** de 31,4M). Initialisation : $f_{\log,h,m}^{(0)} = \ln(10000^{-2m/d_h})$ (spectre géométrique RoPE), **`W_omega ~ N(0, (0.25 / sqrt(D))^2)`** (variance d'entrée `0,25^2` **invariante en $D$** sur `D = 512..2048+`), $b_\omega = 0$. À $\Phi = 0$, $\partial_\Phi R(-\Phi)|_0 = \bigoplus \begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix}$ est de norme opérateur `1,0` (zéro point mort).
- **Streaming `O(1)` sans dérive (`T -> inf`)** : `LayerDecodeState` ajoute uniquement `phi_phase: Tensor [B, H, d_h // 2]` (`fp32`, `1 Ko/couche`), mis à jour par $\Phi_t = \operatorname{rem}(\Phi_{t-1} + \omega_t + \pi, 2\pi) - \pi \in [-\pi, \pi)$.

#### (ii) Variété Spineur Compacte $\mathcal{M} = (\sqrt{4}\,\mathbb{S}^3)^{D/4}$ & Bornes Exactes d'Outliers (`W8A8`)
Dans chaque `SpinorWYBlock` :
- **Pré-projection sur $\mathcal{M}$** (zéro gain appris $\gamma_{\text{norm}}$ non borné) :
  - `wy_out, s_final = self.wy(project_su2_manifold(x), s0=s0)` ; `x = x + wy_out`
  - Si `d_ff > 0` : `h2 = project_su2_manifold(x)` ; `x = x + self.ff_down(F.silu(self.ff_gate(h2)) * self.ff_up(h2))`
  - Le résidu additif interne conserve l'autoroute de gradient Pre-Norm ($I + O(1/\sqrt{L})$) jusqu'à $L = 20$.
- **Porte de sortie bornée** dans `SpinorWYLayer` : `project_su2_manifold(y_h) * torch.tanh(z_gate)` (`tanh(0) = 0`, `tanh'(0) = 1,0`, `|tanh(z)| < 1`). (`v_act = F.silu(v_raw)` reste inchangé en entrée du noyau WY `bf16/fp32`.)
- **Théorème 2 (Bornes d'activations exactes, distinguant entrées $\Pi_{\mathcal{M}}$ vs sortie gatée `w_o` vs `ff_down`)** :
  1. **Couches alimentées directement par $\Pi_{\mathcal{M}}$** (`w_q, w_k, w_v, w_z, head`, et `ff_gate, ff_up` si présents) : chaque quadruplet vérifie $\|a_g\|_2 = 2$ et $\operatorname{RMS}(a) = 1$, d'où la **double borne dure exacte** :
     $$\forall i : \quad |a_i| \le 2{,}0, \qquad \frac{\|a\|_\infty}{\operatorname{RMS}(a)} \le 2{,}0 \qquad (\text{INT8 symétrique : } \Delta = \tfrac{2}{127} \implies \text{SQNR} \ge 46{,}8\text{ dB}).$$
  2. **Couche de sortie gatée `w_o`** ($a = \Pi_{\mathcal{M}}(y_h) \odot \tanh(z_{\text{gate}})$) : **borne absolue stricte** $|a_i| \le 2{,}0$ partout (aucun pic de magnitude non borné), **mais** $\operatorname{RMS}(a) \le 1{,}0$ varie selon la sélectivité de la porte `tanh(z_gate)` (ex. ratio $\approx 3\text{–}4$ à l'init, plus élevé si la porte est très creuse). Pour préserver la capacité de gating d'amplitude sans re-normaliser `w_o`, on ne revendique PAS `outlier_ratio <= 2.0` sur `w_o` : on vérifie `max(|a_{w_o}|) <= 2.0` et on journalise honnêtement `w_o_outlier_ratio` et `w_o_sqnr` séparément.
  3. **Couche `ff_down`** (`B0_std61` / `B1_light23` uniquement, absente de `B2_pure0`) : `F.silu(ff_gate) * ff_up` est non bornée en magnitude et en ratio — source principale d'*outliers* SwiGLU mesurée directement par l'Axe B.

#### (iii) Itérations bouclées $K$, flux de gradient, zéro recompile `torch.compile` & causalité `O(1)`
- **Topologie iso-paramètres stricte** : même cœur `L = 8, D = 512, H = 8, d_ff = 1344` (`31 344 897` params) que `A1`, entraîné à $K_{\text{train}} = 3$ et évalué à $K \in \{1, 2, 3, 4, 6\}$ à poids gelés.
- **Sémantique causale & état `O(1)` par itération (zéro boucle Python sur $T$)** : chaque itération $k \in \{1 \dots K\}$ s'exécute en parallèle sur $1 \dots T$ via le noyau `fla`/Triton non modifié avec son propre banc d'états causaux $(S^{(k,\ell)}_t, \text{conv}^{(k,\ell)}_t, \Phi^{(k,\ell)}_t)$ initialisé à $0$. Par induction sur $k$, $h^{(k)}_t$ ne dépend que de $x_{\le t}$ ; en streaming `step_decode`, $K \times L$ emplacements maintiennent un état strictement $O(1)$ en $T$ (`3 × 1,15 = 3,45 Mio` à $K=3$, `18,6×` sous le KV 4K et `148×` sous le KV 32K) à parité exacte avec `forward`.
- **Flux de gradient (`K_train = 3, grad_steps = 1`, Phantom-1 DEQ — Geng et al., `arXiv:2111.05177`)** :
  - $k = 1, 2$ sous `torch.no_grad()` (`0` VRAM d'activations extra), $k = 3$ avec gradient exact sur `h_tilde^{(3)}`, `h^{(3)}`, $\mathcal{L}_{\text{CE}}$ et $\mathcal{L}_{\text{fp}} = \frac{1}{D}\|\tilde{h}^{(3)} - \operatorname{sg}(h^{(2)})\|_2^2$.
  - **Coût calcul réel** : sur `Core`, `3 Fwd + 1 Bwd (≈ 2 Fwd-eq) = 5` unités contre `3` à $K = 1$ (`1,67×` sur `Core`), soit **`~1,45–1,60×` bout-en-bout** (`chunked CE`, optimiseur et EMA exécutés une seule fois par pas $\implies$ `~80–87` pas en `120 s` L4, VRAM `~4,8 Go`).
  - **Analyse honnête de contraction (locale à l'init vs post-entraînement)** :
    - *À l'initialisation* ($\operatorname{Core}_\theta(u) \approx u$, $h^{(k-1)} \approx h^{(0)}$), $\partial_h \Pi_{\mathcal{M}}(h + h^{(0)})|_{h=h^{(0)}} = \frac{1}{2} P_{T\mathcal{M}}$, d'où $J_{\mathcal{F}} \approx (1 - \frac{\alpha_{\text{gilb}}}{2}) P_{T\mathcal{M}} = 0{,}75\,P_{T\mathcal{M}}$ : **contraction locale stricte à l'initialisation** ($\|J_{\mathcal{F}}\|_{\text{op}} = 0{,}75 < 1$), tandis que le gradient pénètre sans atténuation dans $\operatorname{Core}_\theta$ ($\alpha_{\text{gilb}} = 0{,}5$) et directement dans `emb` via $h^{(0)}$ au pas $k=3$.
    - *Post-entraînement* : le Jacobien de $\Pi_{\mathcal{M}}(h + h^{(0)})$ vaut localement $2/\|h + h^{(0)}\|_g$ (qui peut dépasser `1` sur paires de spineurs presque opposés) et $\operatorname{Core}_\theta \neq I$ ; aucune contraction globale n'est donc revendiquée a priori. La contraction effective est encouragée par $\alpha_{\text{gilb}} = 0{,}5$ + $\mathcal{L}_{\text{fp}}$ et **vérifiée empiriquement** via l'exposant de Lyapunov mesuré $\hat{\lambda}_{\text{Lyap}} < 0$ et la stabilité $K = 3 \to 4 \to 6$.
  - **Protocole anti-shift d'entrée sur `A2` (`grad_steps = 1`)** : comme $k=1$ reçoit $h^{(0)}$ (jamais supervisé en `no_grad`) tandis que $k=3$ reçoit $\Pi_{\mathcal{M}}(h^{(2)} + h^{(0)})$, `bpc(K=3) < bpc(K=1)` ou la substitution $h^{(2)} \leftarrow h^{(0)}$ ne suffisent PAS à prouver le raffinement itératif (risque de *distribution shift*). `A2` est donc jugé sur **3 critères distribution-appariés** :
    1. **`A2(K=3)` vs `A1_spinor_k1(K=1)`** à `120 s` muraux (chacun dans sa distribution exacte d'entraînement) ;
    2. **$K$-extrapolation intra-distribution** (`Pi_M(h + h^{(0)})`) : `val_bpc(K=4)` et `val_bpc(K=6)` vs `val_bpc(K=3)` (plus `K=2` vs `K=3` ; `K=1` rapporté uniquement en diagnostic) ;
    3. **Contrôle causal sans shift marginal** : permutation inter-séquences du lot $h^{(2)}_\pi$ (même marginale exacte sur $\mathcal{M}$) et perturbation géodésique $\Pi_{\mathcal{M}}(h^{(2)} + 0{,}5\xi)$ avant $k = 3$, mesurant $\Delta\text{bpc}_{\text{perm}} > 0{,}02$.
    Si `A2` échoue à **(2)** ou **(3)** (ou si `bpc(K=3) >= bpc(K=2)`), une sonde conditionnelle **`A2_loop_k2_bptt`** (`K_train=2, grad_steps=2`, BPTT exact supervisant `k=1` et `k=2`, VRAM `~6,0 Go`) tranche immédiatement biais Phantom-1 vs boucle.
- **Zéro recompile `torch.compile` (train & éval)** :
  - En **entraînement**, on compile une seule fois `compiled_core = torch.compile(model.core_step)` (signature fixe `[B, T, D] -> [B, T, D]`) appelée en boucle Python externe `for k in range(K):`, avec warmup pré-chronomètre couvrant les 2 chemins (`no_grad` et `grad`) avant `t_start`.
  - En **évaluation** (`val`, `DiaBLa` longueurs variables, `TTT-FK`, `Needle 4K`, `W8A8`, `Glial`, `K=1..6`, `step_decode` `B=1`), on appelle **impérativement le modèle non compilé** (`model` brut) : **`0,00 s` de recompile Dynamo en évaluation**.

#### (iv) Routage exact `FastMuonAdamW` (invariance d'échelle $H = 8$ et $H \ge 16$)
Dans `oracle/fast_optim.py`, la condition `p.ndim == 2 and min(p.shape) >= 16` routerait accidentellement `w_omega` (`[H, D]`) et `freq_log` (`[H, d_h//2]`) vers **Muon** dès $H \ge 16$ ($D \ge 1024$). **Règle normative** (vérifiée en `N0-5` à `H = 8` **et** `H = 16`) :
- **FastMuon** (`lr_muon = 0,02`, `wd = 0,01`, NS5 batché) : **uniquement** `w_q, w_k, w_v, w_z, w_o` et `ff_gate, ff_up, ff_down`.
- **AdamW `adam_gates`** (`0,5 * lr_adam`, `wd = 0,0`) : `w_beta`, `w_gamma`, `a_log`, **`w_omega`**, **`freq_log`**.
- **AdamW `adam_nodecay`** (`lr_adam`, `wd = 0,0`) : `dt_bias`, `conv_q/k/v`, **`logit_scale_log`** (et `q_norm/k_norm` sur `C1`).
- **AdamW `adam_decay`** (`lr_adam = 3e-3`, `wd = 0,01`) : `emb.weight` (lié à `head.weight`).

---

### 2.2 Axe B — Audit « Unburying » (Désenfouissement) sur Prose Réelle (`FineWeb-2 FR`)

Contrairement à Othello ou TinyStories, `FineWeb-2 FR` a une **forte entropie de Kolmogorov lexicale et factuelle** où les MLP SwiGLU servent de mémoire factuelle dense. L'Axe B mesure cet arbitrage à **paramètres égaux** (`~31,4M`, `D = 512, H = 8, d_h = 64` fixes, `emb/head = 4 194 304` **strictement identique** sur les 3 bras) :

| Bras | Budget SwiGLU (Tronc / Total) | Config (`D=512, H=8, d_h=64`) | Params exacts (`Δ vs 31,47M`) | État `O(1)` (`fp32`) | Note système honnête |
|---|---|---|---|---|---|
| **`B0_std61`** (= `A1`) | **`60,8 %`** / `52,7 %` | `L = 8, d_ff = 1344` | `31 344 897` (`−0,39 %`) | `1,15 Mio` | Référence SwiGLU standard |
| **`B1_light23`** (= `C0`) | **`22,8 %`** / `19,8 %` | `L = 16, d_ff = 256` | `31 756 801` (`+0,92 %`) | `2,30 Mio` | `2,0×` appels `fla` ; MLP léger |
| **`B2_pure0`** | **`0,0 %`** / `0,0 %` | `L = 20, d_ff = 0` | `30 783 105` (`−2,17 %`) | `2,87 Mio` | **0 % SwiGLU** (conserve `20×(w_z,w_o)` `tanh` = `10,49M` params) ; **`2,5×` appels `@torch.compiler.disable` `fla`** |

*(Transparence de confusion : réduire `d_ff` à `D = 512` fixé réalloue les poids en profondeur `L = 8 → 16 → 20` et multiplie les appels `@torch.compiler.disable` `fla` par `2,0–2,5×`, impactant directement `steps` et `tok_per_s` dans les `120 s` muraux. De plus, `B2_pure0` élimine 100 % du SwiGLU mais conserve la capacité non linéaire point-par-point des portes de sortie `w_z, w_o`.)*

**Métriques obligatoires sans fuite ni *cherry-picking* sur Axe B** :
1. **Langage global & longue portée** : **`val_bpc_raw`** (métrique principale ; `eval_ema` à `tau=80` retiré car il a dégradé tous les bras Phase 2 à `127–160` pas et lag encore plus à `~80` pas sur `A2`), `bpc_early` (64 premiers tok), `bpc_late` (2048 derniers tok), `delta_long = bpc_early - bpc_late`.
2. **Décomposition Factuel vs Structurel (zéro fuite sur `val`)** :
   - **`bpc_rare_top20` ET `nats_rare_top20`** : entropie croisée sur les **20 % d'IDs BPE les plus rares définis exclusivement d'après les fréquences de `train_ids`** (rapporter `bpc` **et** `nats/tok`, les tokens rares étant plus longs en octets UTF-8).
   - **`bpc_struct_top80` ET `nats_struct_top80`** : entropie croisée sur les 80 % restants.
   - **Sonde de saturation de la lecture linéaire (`probe_mlp_gain`)** : entraîne un petit MLP résiduel **entraînable** (`D -> 2D -> D`, 50 pas AdamW) au-dessus des représentations $h_t^{(K)}$ gelées **exclusivement sur une tranche disjointe de `train_tokens`** (`16` fenêtres `train`), puis mesure $\Delta\text{bpc}_{\text{probe}} = \text{bpc}_{\text{lin}} - \text{bpc}_{\text{MLP}}$ sur **`val_tokens`** (zéro fit sur `val`).
3. **Quantification `W8A8` déterministe (PTQ sans calibration ad hoc, `8` fenêtres val)** :
   - Poids `W8` symétrique par canal `[-127, 127]` ; activations `A8` symétriques dynamiques **par tenseur** ET **par token**.
   - Rapporte `w8a8_trunk_delta_bpb` (tronc seul) et `w8a8_full_delta_bpb` (incluant `head`), rappelant que `val_bpc` divise les bits par les octets UTF-8 (**`bpc == bpb` exact**).
   - Rapporte séparément **`max_outlier_ratio_manifold`** (couches $\Pi_{\mathcal{M}}$, plafond exact $\le 2{,}0$), **`w_o_outlier_ratio`** + **`w_o_sqnr`**, et **`ff_down_outlier_ratio`** (absent sur `B2_pure0`).

---

### 2.3 Axe C — Tension Gliale (`D5`) & Contrôle Hybride `15:1 {L9}`

#### (i) Tension Gliale endogène (`0` module, `0` paramètre)
Sur `A2_loop_k3` (et en contrôle sur `A1/B1/B2` via $r_t^{(1)}$), on compare sur `FineWeb-2 FR` val (`t >= 64` pour exclure le transitoire initial) + `DiaBLa P2` bruité (`120` paires) + `F_ignorance` (`flurblop`) :
1. **Témoin obligatoire** : entropie prédictive de sortie $H(p_t)$ (`AUROC = 0,8047` sur erreur locale dans `RESEARCH_LOG.md` §3).
2. **Tension Gliale seule** : $\tau^{\text{fast}}_t = r_t^{(K)}$ et $\tau^{\text{glia}}_t = (r_t^{(K)} - \bar{r}_{t-1})_+$.
3. **Combinaison calibrée (`H(p_t) + Glial`)** : Spearman $r$ vs erreur NLL par token, `AUROC` détection d'erreur top-1, et **`AUROC` OOD (`DiaBLa P2` bruité vs `FineWeb-2 FR` propre)**.
4. **Arrêt adaptatif cohérent en état (`D5`, `Kraft = 1`, zéro corruption d'état `S/conv/phi_phase`)** :
   - **Mode 1 — Arrêt tête seule (*readout-only*, éval Pareto qualité/calibration)** : tous les bancs d'états $k = 1 \dots K_{\max}$ avancent sur chaque token ; seul l'indice de lecture $k^*(t) = \min\{k : r_t^{(k)} < \epsilon_{\text{halt}}\}$ varie pour émettre $p_\theta(\cdot \mid h_t^{(k^*)})$. **0 économie FLOP sur `Core`** ; aucun trou dans `(S^{(k,\ell)}, conv^{(k,\ell)}, \Phi^{(k,\ell)})`.
   - **Mode 2 — Arrêt séquence entière / plafond monotone décroissant (gain réel de calcul en inférence `B = 1`)** : arrête l'ensemble de la séquence à $K_{\text{seq}} = \min\{k : \max_t r_t^{(k)} < \epsilon_{\text{halt}}\}$, ou abaisse de manière monotone un plafond $K_{\max}(t) \le K_{\max}(t-1)$ en streaming (un banc $k > K_{\max}(t)$ fermé n'est jamais rouvert). **Limite d'Amdahl assumée** (`RESEARCH_LOG.md` §1 & §3) : aucun gain mural sur préfill/entraînement en lot hétérogène.

#### (ii) Contrôle diagnostique Hybride `15:1 {L9}` (`C1_hybrid15_1` vs `B1_light23`)
- **Paire parfaitement appariée (`1` variable)** : `B1_light23` (`16` couches `Spinor-WY`, `31 756 801` params) vs **`C1_hybrid15_1`** (`15` `Spinor-WY` + **`1` couche FlashAttention-2 RoPE QK-Norm à l'indice `8` = 9ᵉ couche**, `31 476 065` params, `+0,03 %` vs cible).
- **Statut normatif explicite (`D4`)** : `C1_hybrid15_1` viole l'homogénéité stricte `D4` et ajoute `8,0 Mio` de cache KV à 4K (`64 Mio` à 32K) aux `2,16 Mio` d'état WY ; c'est un **contrôle diagnostique de borne supérieure**, jamais le tronc canonique par défaut.
- **Sonde de rappel exact `Needle 4K` (zéro effet plancher à `120 s`)** : sur `16` fenêtres `FineWeb-2 FR` de `4096` tokens, insérer `Code secret : <mot> = <4 chiffres>` aux positions `10 % / 50 % / 90 %`.
  - **Métrique principale continue** : **`needle_delta_nll_bits`** = $\mathrm{NLL}_{\text{bits}}(\text{4 chiffres} \mid \text{fausse aiguille / sans aiguille}) - \mathrm{NLL}_{\text{bits}}(\text{4 chiffres} \mid \text{bonne aiguille})$ (évite tout effet plancher à `0 %` sur un modèle `31M / 120 s`), mesurée pour `B1_light23`, `B1_light23 + TTT-FK`, et `C1_hybrid15_1`.
  - **Métrique secondaire** : exact-match 4 chiffres + 1 BON et 1 MAUVAIS exemple réel.

---

## 3. Portes Mathématiques `N0` CPU (`< 10 s`, formes compactes déterministes, zéro mock)

Exécution bloquante avant tout run GPU (`uv run --project oracle python -u oracle/spinor_wy.py --n0-only`) :

| Porte `N0` | Formes compactes CPU (`< 10 s` total) & Invariant testé | Critère de passage strict (`PASS`) |
|---|---|---|
| **N0-1 — Précession & Jauge (`fp64`)** | `B=2, H=2, T=128` et `T=93, d_h=16` (`< 1 s`). Compare référence directe en repère physique $\tilde{S}_t$ vs jauge co-rotative `R(-Phi_t)` + `householder_wy_chunk_pytorch` (`C=64`). | `max|\|\|R(-\Phi)k\|\|_2 - 1| <= 1e-14` ; `max|y_gauge - y_lab| <= 1e-12` ; `max|S_hat @ R(-\Phi_T) - S_lab| <= 1e-12` ; `dQ, dK, dV, dbeta, dg, domega` `max_rel_err <= 1e-12`. |
| **N0-2 — Causalité & Streaming `O(1)` (`K=3`)** | `V=128, D=64, H=2, L=2, K=3, T=19` (`< 1 s`). Perturbation $t_0 = 10$ ; parité `forward` vs `step_decode` (phase wrappée $[-\pi, \pi)$ + $K \times L$ états) ; vérification taille d'état constante sur $T=19$ vs $T=1024$. | `max|Δlogits[:, :t0]| == 0.0` ; `max|Δtau_glia[:, :t0]| == 0.0` ; `max|logits_par - logits_dec| < 1e-4` ; `state_bytes(19) == state_bytes(1024)`. |
| **N0-3 — Variété $\mathcal{M}$, Antipodal, `W8A8` & `bf16`** | `V=128, D=64, H=2, L=4, d_ff=0, K=1..6, T=32` (`< 1,5 s`). Pics Dirac `1e4` + cas antipodal exact ($\tilde{h} = -h$ et $u = 0$, $\varepsilon = 10^{-6}$ `fp32`) + 512 réflexions colinéaires `bf16` avec $\beta=2$ et $\omega_t \neq 0$. | Couches $\Pi_{\mathcal{M}}$ (`w_q/k/v/z, head`) : `max(|A|) <= 2.0 + 1e-5`, `outlier_ratio <= 2.0 + 1e-4`, `SQNR >= 40 dB` ; `w_o` : `max(|A|) <= 2.0 + 1e-5` (+ log `w_o_outlier_ratio`, `w_o_sqnr`) ; antipodal `isfinite(out, grad)` & `max|grad| <= 2e3` ; `bf16` colinéaire `\|\|S_512 k\|\| / \|\|k\|\| in 1.0 ± 1e-3`. |
| **N0-4 — Contraction, $K$-extrapolation & Kick** | `V=128, D=64, H=2, L=2, K=1..12, T=32` (`< 3,5 s`). Déroulage $K=1..12$ + micro-entraînement CPU (15 pas, $\lambda_{\text{fp}}=0,05$) + *kick* $h^{(2)} \leftarrow \Pi_{\mathcal{M}}(h^{(2)} + 0,5\xi)$. | `isfinite` et `rms(h^{(k)}) = 1.0 ± 1e-5` jusqu'à $K=12$ ; `r^{(6)} < r^{(2)}` ($\hat{\lambda}_{\text{Lyap}} < 0$) ; récupération *kick* : `\|\|h^{(8)}_kick - h^{(8)}_clean\|\|_2 < \|\|h^{(2)}_kick - h^{(2)}_clean\|\|_2`. |
| **N0-5 — Gradients, `FastMuon` (`H=8/16`), Params & `Kraft=1`** | Gradients sur `D=64, H=2, L=2` (`K=3/grad1` et `K=2/grad2`) ; instantiation `L=1` pour routage `FastMuonAdamW` à **`H=8` (`D=512`) ET `H=16` (`D=1024`)** ; comptage analytique exact des 6 bras `31,4M` (`< 1 s`). | `1e-7 < grad_norm < 1e3` sur tous les params (`w_omega`, `freq_log`, `emb`, `logit_scale_log` inclus) ; `forbidden_in_muon == []` à `H=8` et `H=16` ; `max|sum(p)-1| < 1e-6` ; tous les bras dans `31,47M ± 2,2 %`. |

---

## 4. Plan d'Ablation GPU A100 / L4 & Critères Go / No-Go

### 4.1 Protocole figé & budget temps mural réaliste (ancré sur `bench_phase2_householder_gpu.json`)

- **Corpus & Hyperparamètres** : `FineWeb-2 FR` propre (`data/cache/p2_clean_fr_train.txt` / `val.txt`, `FastCurriculumBPE V = 8192`), `T = 4096`, `eff_tokens_per_step = 65 536` (`B = 4`, `cur_ga = 4`), `seed = 0`, `FastMuonAdamW` (`lr_muon=0,02, lr_adam=3e-3`), `chunked CE`, **`120 s` muraux d'entraînement stricts/bras** (warmup compile hors chronomètre et rapporté séparément ; `torch._dynamo.reset()` entre bras).
- **Optimisations d'évaluation sans perte scientifique** :
  - `Gate 5` GPU **sauté** (`householder_wy.py` noyau Triton/`fla` strictement inchangé et déjà validé en Phase 2 : économise **`~190 s`** vs Phase 2).
  - `eval_ema` (`tau=80`) **retiré** (dégradait tous les bras Phase 2 à `127–160` pas ; économise **`~48 s`**).
  - Tous les évals tournent en **modèle non compilé** (`0` recompile) : `val_windows = 16`, `diabla_pairs = 120` (**comparé uniquement au `A0_base_wy` ré-exécuté sur les mêmes `120` paires**, jamais aux `2,0356` historiques de Phase 2 sur `200` paires), `needle_windows = 16`, `ttt_windows = 6`, `w8a8_windows = 8`, `probe_mlp` (`50` pas sur `16` fenêtres `train` disjointes), générations `64` tokens (`4` prompts).
- **Échantillons qualitatifs réels obligatoires (`AGENTS.md`)** : **≥ 1 BON et ≥ 1 MAUVAIS exemple réel** (prompt exact, cible attendue, vraie sortie brute) pour **chaque bras et chaque banc** (`FineWeb-2 FR` val, `DiaBLa P2`, `Needle 4K`, génération libre).
- **Budget temps mural honnête (cible primaire : Colab `A100` `≤ 15 min` ; repli `L4` scindable)** :

| # | Bras | Contraste 1-variable | Params | VRAM est. | Train | Compile + Évals (A100 / L4) | Total (A100 / L4) |
|---|---|---|---|---|---|---|---|
| 1 | **`A0_base_wy`** | Témoin Phase 2 (`HouseholderWY_nh1`) | `31,32M` | `4,7 Go` | `120 s` | `24 s` / `54 s` | `144 s` / `174 s` |
| 2 | **`A1_spinor_k1`** (= `B0`) | `+ SO(2)` précession + $\Pi_{\mathcal{M}}$ (`tanh(z)`) | `31,34M` | `4,7 Go` | `120 s` | `25 s` / `58 s` | `145 s` / `178 s` |
| 3 | **`A2_loop_k3`** | `+ K_train=3 (grad_steps=1)` + `fp_loss` + Glial | `31,34M` | `4,8 Go` | `120 s` | `36 s` / `88 s` *(2 graphes + K=1..6 + perm)* | `156 s` / `208 s` |
| 4 | **`B1_light23`** (= `C0`) | SwiGLU `60,8 % → 22,8 %` (`L=16, d_ff=256`) | `31,76M` | `5,8 Go` | `120 s` | `28 s` / `74 s` | `148 s` / `194 s` |
| 5 | **`B2_pure0`** | SwiGLU `60,8 % → 0,0 %` (`L=20, d_ff=0`) | `30,78M` | `6,3 Go` | `120 s` | `30 s` / `84 s` | `150 s` / `204 s` |
| 6 | **`C1_hybrid15_1`** | `+ 1` couche FA2-RoPE à `L9` vs `B1_light23` | `31,48M` | `5,8 Go` | `120 s` | `28 s` / `74 s` | `148 s` / `194 s` |
| **∑** | **6 bras + pré-vol (`~15–20 s`)** | **Axes A + B + C complets** | `30,8–31,8M` | **`≤ 6,5 Go`** | **`720 s`** | **`186 s` / `452 s`** | **`~15,1 min` (A100) / `~19,5 min` (L4)** |

*(Sur **A100-80GB**, la suite complète 6 bras tient en **`~15 min`** en un seul run ; en cas de repli **L4**, le script expose `--arms` pour exécuter proprement en **2 vagues `≤ 10,5 min`** chacune : Vague 2B-A `A0,A1,A2` `~9,6 min` puis Vague 2B-B `B1,B2,C1` `~10,2 min`, `delete_runtime` obligatoire en fin de chaque run. Deux sondes conditionnelles hors run principal : **(a)** `A1_prec_only` — précession sans $\Pi_{\mathcal{M}}$/`tanh(z)` — si `A1` perd `> 0,01 bpc` vs `A0` ; **(b)** `A2_loop_k2_bptt` — `K_train=2, grad_steps=2` — si `A2` échoue aux tests intra-distribution/permutation.)*

### 4.2 Phrase falsifiable (`recherche-agi`) & Critères de décision Go / No-Go

- **Phrase falsifiable** : *« Quand on ajoute la précession symplectique $SO(2)^{d_h/2}$ et la variété compacte $\mathcal{M}$ (`A1`), la loi prédit un débit quasi inchangé (`≤ 1,05× ms/st`), un maintien ou gain de `val_bpc_raw` / `DiaBLa`, et un plafond dur `max_outlier_ratio_manifold ≤ 2,0` ; quand on déroule `A2` à $K = 3 \to 4 \to 6$ à poids gelés, la loi prédit une contraction monotone $r^{(k)} \searrow$, `bpc(K=4,6) <= bpc(K=3) + 0,005`, une dégradation causale `Δbpc_perm > 0,02` sous permutation de $h^{(2)}$, et un signal OOD Glial complémentaire à $H(p_t)$, alors que le témoin nu `A0_base_wy` n'a ni $K$-extrapolation ni incertitude endogène ; retirer le SwiGLU (`B2_pure0`) supprime `ff_down_outlier_ratio` et réduit `w8a8_delta_bpb`, mais risque de dégrader `bpc_rare_top20` / `nats_rare_top20` et le nombre de pas en `120 s` (`2,5×` appels `fla`), arbitrage mesuré face à `B1_light23` et `C1_hybrid15_1`. »*
- **Décisions franches après run `N2`** :
  - **Précession + $\mathcal{M}$ (`A1`)** : retenue si `ms/st <= 1,05× A0` ET (`val_bpc_raw <= A0` OU (`val_bpc_raw <= A0 + 0,005` avec gain W8A8 $\Delta\text{bpb} \ge 5\times$ plus faible)).
  - **Boucle contractante (`A2`)** : retenue pour le scaling $R$ uniquement si **(i)** `val_bpc_raw(K=4,6) <= val_bpc_raw(K=3) + 0,005` (et `K=3 < K=2`), **(ii)** `Δbpc_perm > 0,02`, et **(iii)** rapport qualité/temps honnête face à `A1` à `120 s` (sans masquer une éventuelle perte murale de type `Polyphase` Run 1).
  - **Unburying (`B1`/`B2`)** : choisir le point Pareto `(val_bpc_raw, nats_rare_top20, w8a8_trunk_delta_bpb, probe_mlp_gain)` ; si `B2_pure0` perd `> 0,05 bpc` sur `bpc_rare_top20`, acter la limite factuelle sans SwiGLU en prose haute entropie et arbitrer entre `B1_light23` et `B0_std61` + `BayesProbationMemory2L`.
  - **Glial Tension & `15:1 {L9}` (`C1`)** : conserver Glial si `AUROC(H(p) + Glial) > AUROC(H(p)) + 0,01` sur OOD `DiaBLa` ou erreur locale ; conserver `0`-attention `D4` tant que `C1_hybrid15_1` ne bat pas `B1_light23` de `> 0,02 bpc` en prose (et comparer `needle_delta_nll_bits` face à `B1 + TTT-FK`).

---

## 5. Classement de Nouveauté Honnête (Littérature 2019–2026)

Zéro théâtre de nouveauté (`AGENTS.md` §3) : chaque brique atomique est issue de la littérature vérifiée :

| Composant | Antériorités primaires vérifiées | Classement |
|---|---|---|
| `Householder-WY` $O(d)$ ($\beta \in [0, 2]$, `ReWY`) | **Gated DeltaNet** (`arXiv:2412.06464`), **Grazzi et al.** (`arXiv:2411.12537`), **DeltaProduct** (`arXiv:2502.10297`), **PaTH Attention** (Yang et al., NeurIPS 2025, `arXiv:2505.16381`), **ReWY** (2026). | **`SOCLE_CONNU`** |
| Précession symplectique $SO(2)^{d_h/2}$ via jauge `R(-Phi)` | Équivalence rotative complexe prouvée dans **Mamba-3** (Lahoti, Dao, Gu et al., mars 2026) et **Complex KDA** (Siems et al., sept. 2026, `arXiv:2609.24797`). Spécialisation factorisée par tête sur noyau `fla` inchangé. | **`SOCLE_CONNU`** |
| Boucle contractante + `fp_loss` + Phantom-1 | **DEQ** (`arXiv:1909.01377`), **Phantom Gradient** (`arXiv:2111.05177`), **Huginn** (`arXiv:2502.05171`), **Ouro** (`arXiv:2510.25741`), **Polyphase** (`arXiv:2612.39608`), **LLG / SpinorStack** (Korobochka, déc. 2026). | **`SOCLE_CONNU`** |
| Variété compacte $(\sqrt{4}\,\mathbb{S}^3)^{D/4}$ (`W8A8`) | **nGPT** (Loshchilov et al., ICLR 2025, `arXiv:2410.01131`, sphère globale $\mathbb{S}^{D-1}$) + spineurs $S^2/SU(2)$ (Korobochka, déc. 2026). Borne élémentaire $\|a\|_\infty \le 2$ par blocs $d_s = 4$. | **`SOCLE_CONNU`** |
| **Système Phase 2B complet** | **Synthèse `Looped Contracting Spinor-WY` + Désenfouissement + Tension Gliale + `TTT-FK` (`O(1)` VRAM, `O(T)` Triton)** : classé **`SOCLE_CONNU`** par défaut ; promu **`ASSEMBLAGE_ÉMERGENT`** **uniquement** si `N2` démontre un effet croisé absent isolément (ex. $K$-extrapolation stable + `W8A8 Δbpb ≤ 0,002` + `bpc ≤ 1,6886` à `T=4096` en état `O(1)`). **Jamais revendiqué `INÉDIT`.** | **`SOCLE_CONNU`** *(candidat `ASSEMBLAGE_ÉMERGENT` sous preuve `N2`)* |
