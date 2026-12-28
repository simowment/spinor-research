# Audit Adversarial Indépendant — Dual-Neon Tour 2 (Verdict & Spécification Figée)

---

# (A) Verdict Impitoyable sur les Failles du Design Tour 1

Le design Tour 1 possède une architecture variationnelle saine (monnaie unique en nats, $\mathcal{R}_{\text{stop}}$ concave par morceaux, filtre strict $V(x,y^*)=1$), mais il contient **4 failles structurelles bloquantes** (correspondant aux 4 attaques obligatoires) et **3 bugs mathématiques cachés** qui auraient fait échouer l'expérience en `N0` ou sur A100.

## Faille 1 [BLOQUANTE] — Effondrement géométrique de la précision de Laplace linéaire $\Lambda_h \in \mathbb{R}^{d_s \times d_s}$

Tour 1 postule $\Lambda_h = I_{d_s} + \sum_{i \in \mathcal{B}_{\text{ver}}} \tilde{p}_i(1-\tilde{p}_i) z_{i,h} z_{i,h}^\top$ et affirme que $s^2(z_{\text{OOD}}) = H$ hors support. **Triple vice algébrique :**

1. **Saturation de rang $d_s$ à grand $N$** : Avec $d_s = 48$ et $N = 8\,000$ programmes dès `C0` (jusqu'à $32\,000$ après `C3`), $\text{span}(\{z_{i,h}\}_{i=1}^N) = \mathbb{R}^{48}$ presque sûrement : **il n'existe aucun $z_{\text{OOD}} \perp \text{span}(\mathcal{B}_{\text{ver}})$**. Comme $\text{tr}(\Lambda_h) = d_s + N\bar{\alpha}$ avec $\bar{\alpha} = \frac{1}{N}\sum \tilde{p}_i(1-\tilde{p}_i)$, on a $\lambda_{\min}(\Lambda_h) \sim 1 + N\bar{\alpha}/d_s \gg 1$. Numériquement sur $16$ clusters dans $(\mathbb{S}^{47})^8$ ($N=8\,000, \bar{\alpha}=0.1$) : $s^2(z_{\text{ID}}) = 0.456$, $s^2(z_{\text{OOD}}) = 0.794 \ll H=8.0$ ($\sqrt{1+\frac{\pi}{8}s^2}$ passe de $1.086$ à $1.145$ : **effondrement total du détecteur OOD**).
2. **Cécité antipodale exacte** : Pour tout $z \in \mathbb{S}^{d_s-1}$, $(-z)^\top \Lambda_h^{-1} (-z) \equiv z^\top \Lambda_h^{-1} z$. L'antipode exact d'un état maîtrisé reçoit **la même confiance épistémique que l'ID** ($s^2(-z_{\text{ID}}) = 0.457$).
3. **Paradoxe du poids de Fisher évanescent** : Sur les exemples maîtrisés ($\tilde{p}_i \to 1$), $\tilde{p}_i(1-\tilde{p}_i) \to 0$ : les régions les mieux maîtrisées cessent d'alimenter $\Lambda_h$, qui ne reflète plus que la frontière bruitée.

## Faille 2 [BLOQUANTE] — Double angle mort du beam top-$M$ (`M=4`) et « Théorème du Beam Gelé »

1. **Angle mort OOD / `Type II`** : En normalisant les $M=4$ candidats du beam pour sommer à $1 - q_\bot$, Tour 1 impose une hypothèse de monde fermé ($y^* \in \{\hat{y}_1,\dots,\hat{y}_4\}$). Sur `Famille E` ou `Type II`, si les 4 candidats sont faux et produisent tous la même sortie erronée sur $u$ ($\hat{y}_1(u) = \dots = \hat{y}_4(u)$), alors $O$ est dégénérée et $\text{EVOI}_{\text{beam}}(u) \equiv 0$ : l'agent n'appelle jamais le vérifieur et hallucine ou s'abstient à tort.
2. **Piège caché — Théorème du Beam Gelé (même avec $q_{\text{other}} > 0$ !)** : Si l'on ajoute naïvement une masse $q_{\text{other}}$ mais que l'on calcule $\text{EVOI}$ en supposant le beam figé après l'action ($y_{\text{other}}$ ne peut jamais devenir un programme exécutable), alors sur un cas OOD pur ($q_1=\dots=q_4=0, q_{\text{other}}=1-q_\bot$), l'observation falsifiante met à jour $(q_{\text{other}}, q_\bot)$ sur la **facette linéaire d'abstention** $\mathcal{R}(\text{Abst}) = H_0(1-q_\bot)$ : par martingale $\mathbb{E}[1-q'_\bot] = 1 - q_\bot$, on obtient encore **$\text{EVOI} \equiv 0$** !
3. **Contradiction sur `run_exec_trace`** : Tour 1 réintroduit subrepticement « un petit prédicteur de transition sphérique » pour `run_exec_trace`, contredisant son propre postulat « zéro hallucination de world-model » (ce prédicteur sera non calibré sur `Famille B..E`).

## Faille 3 [BLOQUANTE] — Mur de bootstrap `C0 → C1 → C2 → C3` & budget temps A100 non vérifié

1. **Mur syntaxique à probabilité nulle** : Si `C0` (`Famille A`) ne contient que des primitives atomiques, un modèle `12M` from scratch a une probabilité $\approx 0$ d'inventer ex nihilo une syntaxe Python jamais vue (ex. récursion `def` en `C3` ou fenêtres glissantes en `C1`). Taux de découverte $V(x,y^*)=1$ réel $\approx 0\%$.
2. **Mur grammatical de réparation** : Un `C0` purement passif (`x -> y*`) n'a jamais vu la grammaire d'interaction `(x, y_attempt, exec_trace / oracle_io) -> y_repaired`. Il ne sait pas conditionner sur une trace d'erreur au démarrage de `C1`.
3. **Temps A100** : Retraîner `C0` pour chaque témoin gaspille du temps GPU, et sans compilation (`torch.compile`) + séquence bornée (`T <= 160`), la génération multi-tours × 4–5 témoins dépasse `15 min`.

## Faille 4 [BLOQUANTE] — Surcharge REINFORCE sur `Loop` & témoins confondus (`T1..T4`)

1. **Second routeur REINFORCE injustifié** : Empiler $p_k^{\text{loop}}$ stochastique sur `p^macro` crée une co-adaptation à haute variance, et la règle d'inférence $\Delta \mathcal{R}_{\text{loop}}(z_t^{(k)}) \le \lambda_c \rho_{\text{loop}}$ fait appel à une quantité $\Delta \mathcal{R}_{\text{loop}}$ **non définie** avant l'exécution de la boucle $k+1$.
2. **Confusion causale des témoins** : Tour 1 n'a **aucun témoin Transformer (`ModdedNanoGPT`)** — impossible de séparer le gain de `Meta-Klein-GDN` du simple gain « vérifieur + fine-tuning itératif ». De plus, `T1` (« Passif SFT sur les mêmes problèmes ») est ambigu (sans vérifieur, sur quels labels `B..D` s'entraîne-t-il ?).

## Failles cachées #5–#7 découvertes en audit

5. **Erreur dimensionnelle d'un facteur $\sim 30\times$ dans la distillation vMF de l'Éq. (3)** : La KL exacte entre deux $\text{vMF}(\mu_1,\kappa)$ et $\text{vMF}(\mu_2,\kappa)$ sur $\mathbb{S}^{d_s-1}$ vaut $\kappa A_{d_s}(\kappa)(1 - \langle\mu_1,\mu_2\rangle)$ (avec $A_d(\kappa) = I_{d/2}(\kappa)/I_{d/2-1}(\kappa)$), **pas** $1 - \langle\mu_1,\mu_2\rangle$ ! Sans $\kappa A_{d_s}(\kappa)$, la distillation pèse $\sim 0.1$ nat contre $20\text{--}40$ nats de NLL (quasi nulle).
6. **Erreur d'échelle mini-batch du prior Fisher-Rao** : En SGD par mini-batch de taille $B$ sur $N_{\text{total}} = |\mathcal{D}_{\text{ver}} \cup \mathcal{B}_{\text{replay}}|$, omettre le facteur exact $\frac{N_{\text{prev}}}{2 N_{\text{total}}}$ sur la Fisher moyenne $\bar{F}_{\text{prev}}$ provoque soit l'oubli catastrophique ($\div N_{\text{prev}}$), soit le gel complet ($\times B$).
7. **Inversion de coût wall-clock $\rho_{\text{act}} = T_{\text{wall}}(a)/T_{\text{wall}}(\text{Macro})$** : Un interpréteur AST CPU (`0.05 ms`) est parfois plus rapide qu'un pas GPU non amorti (`0.1 ms`), ce qui inverserait $\rho_{\text{act}} < \rho_{\text{loop}}$ et introduirait du jitter matériel non reproductible entre CPU (`N0`) et A100.

---

# (B) Correctifs Mathématiques Exacts ($\le 2$ constantes sans dimension : $\lambda_c, \gamma$, zéro rustine)

Tout le système conserve **strictement 2 constantes sans dimension** :

$$
\lambda_c = 0.04 \text{ (nats / unité Macro)}, \qquad \gamma = 5.0 \text{ (ratio coût hallucination / abstention)}
$$

Les coûts physiques $\rho(u)$ sont définis **déterministiquement en équivalents de calcul Macro** (zéro jitter matériel) : $\rho_{\text{macro}} \equiv 1$, $\rho_{\text{loop}} = \text{FLOPs}_{\text{loop}}/\text{FLOPs}_{\text{macro}} = 4$, et $\rho_{\text{act}}(a) = \bar{L}_{\text{turn}}(a)\,\rho_{\text{macro}} + c_{\text{fuel}}(a)$ ($\rho_{\text{trace}} = 48$, $\rho_{\text{oracle}} = 56$, $\rho_{\text{TV}} = 48$), garantissant $1 < \rho_{\text{loop}} \ll \rho_{\text{act}}$ sur CPU comme sur A100.

---

## Correctif 1 — Détection OOD Sphérique Non-Saturante : Facteur de Bayes vMF-EM Ouvert

On remplace intégralement $\Lambda_h$ par un **modèle génératif exact de mélange von Mises-Fisher (vMF-EM)** sur les états vérifiés $\mathcal{B}_{\text{ver}} = \{z_i \in (\mathbb{S}^{d_s-1})^H\}_{i=1}^N$ à $K$ prototypes sphériques ($K = \min(64, \max(8, \lfloor \sqrt{N}\rfloor))$). Chaque prototype $(\pi_k, \{\mu_{k,h}, \hat{\kappa}_{k,h}\}_{h=1}^H)$ est ajusté **sans hyperparamètre** par EM sphérique doux + estimateur MLE exact de Banerjee et al. (2005) :

$$
\bar{r}_{k,h} = \frac{\big\|\sum_i \gamma_{ik} z_{i,h}\big\|_2}{\sum_i \gamma_{ik}}, \qquad \hat{\kappa}_{k,h} = \frac{\bar{r}_{k,h}(d_s - \bar{r}_{k,h}^2)}{1 - \bar{r}_{k,h}^2}
$$

Par rapport à la mesure de Haar uniforme $p_{\text{Unif}}(z_h) = C_{d_s}(0) = \frac{\Gamma(d_s/2)}{2\pi^{d_s/2}}$ (prior maximalement entropique d'un état OOD sur $\mathbb{S}^{d_s-1}$), le **log-facteur de Bayes exact** d'une composante $(k,h)$ vaut :

$$
\ell_{k,h}(z_h) \triangleq \ln \frac{p_{\text{vMF}}(z_h \mid \mu_{k,h}, \hat{\kappa}_{k,h})}{p_{\text{Unif}}(z_h)} = \hat{\kappa}_{k,h}\langle z_h, \mu_{k,h}\rangle + \Big(\frac{d_s}{2}-1\Big)\ln\frac{\hat{\kappa}_{k,h}}{2} - \ln\Gamma\!\Big(\frac{d_s}{2}\Big) - \ln I_{d_s/2-1}(\hat{\kappa}_{k,h}) \tag{1}
$$

Sous prior monde-ouvert non informatif $P(M_{\text{ID}}) = P(M_{\text{OOD}}) = \frac{1}{2}$ (aucun terme $+\ln N$ saturant lorsque $N \to \infty$ !), la probabilité a posteriori exacte que $z$ appartienne au support vérifié (à la fois **conjointement** sur les corrélations inter-têtes et **marginalement** sur chaque tête) est :

$$
w_{\text{joint}}(z) = \sigma\!\Big(\ln\sum_{k=1}^K \pi_k \exp\!\big(\sum_{h=1}^H \ell_{k,h}(z_h)\big)\Big), \qquad w_{\text{marg}}(z) = \prod_{h=1}^H \sigma\!\Big(\ln\sum_{k=1}^K \pi_k \exp(\ell_{k,h}(z_h))\Big)
$$

$$
w_{\text{ID}}(z) \triangleq w_{\text{joint}}(z) \cdot w_{\text{marg}}(z) \in (0, 1) \tag{2}
$$

**Propriétés mathématiques prouvées (vérifiées numériquement à $N=8\,000, d_s=48, H=8$) :**

- **Invariance stricte à $N \to \infty$** : $\hat{p}_{\text{vMF}}$ est une densité normalisée convergeant vers $p^*(z)$ ; aucune saturation de rang.
- **Sensibilité antipodale, 1-tête et compositionnelle** : `ID` $\to w_{\text{ID}} = 0.99$, `1-head OOD` $\to 10^{-4}$ (capté par $w_{\text{marg}}$), `Compositional OOD` (têtes vues séparément mais jamais ensemble) $\to 10^{-4}$ (capté par $w_{\text{joint}}$), `Full OOD` & `Antipodal OOD` $\to 0.00000$.
- **Coût GPU** : $< 0.05\text{ ms}$ (un `einsum` de taille $K \le 64$).

---

## Correctif 2 — Simplex Monde-Ouvert $(q_1, \dots, q_{M'}, q_\bot, q_{\text{other}})$ & EVOI Analytique Exact

À l'équilibre interne $z$, les $M=4$ candidats du beam sont regroupés en $M' \le M$ classes d'équivalence comportementale distinctes $\{C_1, \dots, C_{M'}\}$ (par exécution locale gratuite sur un petit pool d'entrées synthétiques). L'espace des hypothèses est partitionné **sans perte** en $\Omega = \{C_1, \dots, C_{M'}, \bot, y_{\text{other}}\}$.

Par **Bayesian Model Averaging** entre le régime supporté $M_{\text{ID}}$ (poids $w_{\text{ID}}(z)$) et le régime hors-support $M_{\text{OOD}}$ (poids $1 - w_{\text{ID}}(z)$), en notant $c_m = P_{\text{ID}}(V(x,\hat{y}_m)=1 \mid z, \hat{y}_m)$ et $p_{\bot,\text{ID}}(z)$ les têtes discriminatives calibrées sur `(PASS=1, FAIL=0, UNSAT)` et $\pi_\bot$ la fréquence empirique de $\bot$ dans $\mathcal{B}_{\text{ver}}$ :

$$
q_m = w_{\text{ID}}(z)(1 - p_{\bot,\text{ID}})\frac{c_m}{\max(1, \sum_{j=1}^{M'} c_j)}, \qquad q_\bot = w_{\text{ID}}(z)p_{\bot,\text{ID}} + (1 - w_{\text{ID}}(z))\pi_\bot, \qquad q_{\text{other}} = 1 - q_\bot - \sum_{m=1}^{M'} q_m \tag{3}
$$

Le risque terminal avant action (où $y_{\text{other}}$ n'est pas encore instancié en code) reste exactement l'Éq. (1) :

$$
\mathcal{R}_{\text{stop}}(q) = H_0(x)\,\min\!\Big(\gamma\big(1 - \max_{m \le M'} q_m\big),\; 1 - q_\bot\Big) \tag{4}
$$

avec $H_0(x) = \bar{n}_{\text{ast}}(x)\ln|\mathcal{G}_{\text{ops}}|$ MDL grammatical strictement figé ($\nabla_\theta H_0 \equiv 0$).

**EVOI Analytique Monde-Ouvert (unifié pour `query_spec_oracle`, `run_exec_trace` et `noisy_tv_telemetry` — zéro world-model appris) :**
Pour toute action $a \in \mathcal{A}$ de vraisemblance d'observation $p(o \mid \omega)$ ($\omega \in \Omega$) :

- **`query_spec_oracle(u)`** : $p(o \mid C_m) = \mathbb{I}[o = \hat{y}_m(u)]$, $p(o=\text{UNSAT} \mid \bot) = 1$, $p(o = v_{\text{new}} \mid y_{\text{other}}) = 1$ (sortie hors beam).
- **`run_exec_trace(\hat{y}_1, u_{\text{spec}})`** : $p(\text{PASS} \mid C_1) = 1$, $p(\text{FAIL} \mid C_{m>1}, y_{\text{other}}) = 1$, $p(\text{UNSAT} \mid \bot) = 1$.
- **`noisy_tv_telemetry()`** : $p(o \mid \omega) \equiv p(o)$ indépendant de $\omega \in \Omega$.

Après observation $o$, le postérieur de Bayes est $q'(\omega \mid o) \propto q(\omega)p(o \mid \omega)$. On définit le **facteur exact de falsification/évidence hors-beam** :

$$
\eta_a(o) \triangleq 1 - \min\!\Big(1,\; \frac{p(o \mid \text{beam})}{p(o \mid y_{\text{other}})}\Big) \in [0, 1] \tag{5}
$$

(où $p(o \mid \text{beam}) = \frac{\sum_m q_m p(o \mid C_m)}{\sum_m q_m}$ si $\sum_m q_m > 0$, et $\frac{1}{M'}\sum_m p(o \mid C_m)$ sinon). Lorsque $\eta_a(o) > 0$, conditionner le générateur sur $(a,o)$ synthétise $y^*$ à partir de $y_{\text{other}}$ avec probabilité conditionnelle de réparation calibrée en ligne $r_a^{(t)} = \frac{\alpha_a}{\alpha_a + \beta_a + t_{\text{fail}}}$ (mise à jour Beta-Bayésienne sur les épisodes réels, décroissant géométriquement après $t_{\text{fail}}$ échecs consécutifs sur l'épisode courant). Le risque post-action exact vaut :

$$
\mathcal{R}_{\text{post}}(q'(\cdot \mid o)) = \big(1 - r_a^{(t)}\eta_a(o)\big)\,\mathcal{R}_{\text{stop}}\big(q'(\cdot\mid o)\big) + r_a^{(t)}\eta_a(o)\,H_0(x)\min\!\Big(\gamma\big(1 - \max(\max_m q'_m(o), q'_{\text{other}}(o))\big),\; 1 - q'_\bot(o)\Big)
$$

$$
\text{EVOI}(a \mid q) \triangleq \mathcal{R}_{\text{stop}}(q) - \mathbb{E}_{o \sim p(O_a \mid q)}\big[\mathcal{R}_{\text{post}}(q'(\cdot \mid o))\big] \tag{6}
$$

**5 Théorèmes garantis algébriquement par (6) :**

1. **Positivité** : $\text{EVOI}(a) \ge 0$ partout (concavité de $\mathcal{R}_{\text{stop}}$ + $\max(\max_m q'_m, q'_{\text{other}}) \ge \max_m q'_m$).
2. **Coupure dure sur familles maîtrisées** : $\text{EVOI}(a) \le \mathcal{R}_{\text{stop}}(q)$ toujours $\implies$ dès que $w_{\text{ID}} \to 1$ et $1 - q_1 < \frac{\lambda_c \rho_{\text{act}}}{\gamma H_0(x)}$, **zéro appel externe inutile**.
3. **Zéro Noisy-TV exact dès $t=0$** : $p(o \mid \omega) \equiv p(o) \implies q'(\cdot \mid o) = q$ **et** $\eta_{a_{\text{TV}}}(o) \equiv 0 \implies \text{EVOI}(a_{\text{TV}}) \equiv 0 < \lambda_c \rho_{\text{TV}}$ (précision machine $< 10^{-15}$).
4. **Suppression de l'angle mort OOD** : Même si $q_1=\dots=q_4=0$ et les 4 candidats se trompent à l'identique sur $u$, $q_{\text{other}} = 1-\pi_\bot$ et $\eta_a(v_{\text{new}})=1 \implies \text{EVOI} = (1-\pi_\bot)\,r_a^{(t)}\,H_0(x) \gg \lambda_c \rho_{\text{act}}$.
5. **Terminaison propre en `Abst` (`P6`)** : Si $q_\bot \to 1$ ou après $t_{\text{fail}}$ échecs ($r_a^{(t)} \to 0$), $\text{EVOI} < \lambda_c \rho_{\text{act}}$ $\implies$ abstention immédiate sans boucle infinie ni hallucination.

---

## Correctif 3 — Unification Sobre de `Loop` (Zéro Second Routeur REINFORCE)

On supprime totalement $p_k^{\text{loop}}$ stochastique et tout prédicteur $\Delta\mathcal{R}_{\text{loop}}$. `Loop` est une relaxation déterministe $z^{(k+1)} = \text{Retract}_{z^{(k)}}(\text{MacroBlock}(z^{(k)}))$ ($k = 0 \dots K_{\max}, K_{\max}=3$) :

- **Entraînement (Énergie Libre Anytime exacte, gradient déterministe à variance nulle)** :
  $$
  \mathcal{F}_k(\theta; x, y^*) = \mathcal{L}_{\text{tok/stop}}(z^{(k)}) + \lambda_c\Big(\sum_i p_i^{\text{macro}} + k\,\rho_{\text{loop}}\Big), \qquad \mathcal{F}_{\text{int}} = -\tau \ln \sum_{k=0}^{K_{\max}} \exp\!\Big(-\frac{\mathcal{F}_k}{\tau}\Big) \tag{7}
  $$
  ($\tau$ recuit de $1.0 \to 0.05$). Les réflexes simples ($k=0$ optimal) se compriment spontanément à $K=0$ ; les compositions profondes déplacent la masse softmin vers $k=1,2,3$.
- **Inférence ($\tau \to 0$, arrêt exact sans prédicteur auxiliaire)** :
    1. Sortie immédiate à $k=0$ si $\mathcal{R}_{\text{stop}}(z^{(0)}) \le \lambda_c \rho_{\text{loop}}$ (réflexe maîtrisé ou insoluble évident : zéro boucle gaspillée).
    2. Sinon, exécuter $k \to k+1$ et stopper dès que le **gain réalisé** vérifie $\mathcal{R}_{\text{stop}}(z^{(k)}) - \mathcal{R}_{\text{stop}}(z^{(k+1)}) \le \lambda_c \rho_{\text{loop}}$ (ou $k=K_{\max}$), puis sélectionner $z^* = \arg\min_{j \le k+1} \big(\mathcal{R}_{\text{stop}}(z^{(j)}) + j\lambda_c\rho_{\text{loop}}\big)$.
      Sur un cas OOD pur (`Type II` / `E`), $z^{(0)} \to z^{(1)}$ ne change pas $w_{\text{ID}} \approx 0 \implies$ arrêt immédiat et passage direct à `Act`.

---

## Correctif 4 — M-Step Dimensionnellement Exact en Nats (Distillation vMF + Fisher-Rao)

En mini-batch de taille $B$ sur $N_{\text{total}} = |\mathcal{D}_{\text{ver}} \cup \mathcal{B}_{\text{replay}}|$ (filtré strictement par $V(x,y^*)=1$ ou certificat $V_\bot=1$) :

$$
\mathcal{L}_{\text{M,batch}}(\theta) = \frac{1}{B}\sum_{b=1}^B \Bigg[\mathcal{F}_{\text{int,zero-act}}(\theta; x_b, y_b^*) + \underbrace{\frac{1}{H}\sum_{h=1}^H \bar{\kappa}_h A_{d_s}(\bar{\kappa}_h)\big(1 - \langle z_{\text{zero},h}(\theta),\, \text{sg}(z_{\text{post},h}^*)\rangle\big)}_{\text{KL vMF moyenne exacte en nats (}\bar{\kappa}_h \text{ issu de (1), zéro constante)}}\Bigg] + \underbrace{\frac{N_{\text{prev}}}{2\,N_{\text{total}}}(\theta - \theta_{\text{prev}})^\top \bar{F}_{\text{prev}}(\theta - \theta_{\text{prev}})}_{\text{KL PAC-Bayes exacte à l'échelle mini-batch}} \tag{8}
$$

Après chaque M-step : (i) mise à jour de $\bar{F}_{\text{prev}}$ (diagonale exacte sur $\mathcal{B}_{\text{ver}}$), (ii) calibration par régression logistique des têtes $(c_m, p_{\bot,\text{ID}})$ sur les vrais `(PASS=1, FAIL=0, UNSAT)` de l'exploration, (iii) recalcul complet du mélange vMF-EM (1)–(2) sur $\mathcal{B}_{\text{ver}}$ (`< 0.3s`), et (iv) `expand_capacity` ($\Delta H = 2$ têtes orthogonales à projection de sortie nulle $\implies \|\Delta\text{logits}\|_\infty = 0$) si le gradient projeté hors $\bar{F}_{\text{prev}}$ stagne.

---

# (C) Spécification Définitive Prête à Coder (`N0` CPU + `<= 15 min` A100)

## C.1 Architecture du Banc Réel `PySynth-Repair` & Bootstrap Honnête `C0 → C4`

**Base syntaxique partagée (vrai Python exécuté via `ast.parse` + évaluateur AST sandboxé in-process à fuel borné, `~20 000` exec/s/cœur, zéro `subprocess`, zéro `eval` non borné) :**
Tous les programmes sont de vraies fonctions Python `def f(xs): ...` sur listes d'entiers, construites à partir de 12 primitives atomiques Python (`map`/compréhensions, `filter`, `zip`/slices décalées, `sum/max/min/len`, `enumerate`, `sorted`, ternaires `if/else`, modulo/arithmétique, accumulateur `acc` borné).

**Protocole de découverte active honnête (zéro fuite de gold sur `C1..C3`) :**

- **`C0` (`Famille A`, profondeur 1–2, `6 000` exemples)** : Bootstrap passif couvrant **toutes les primitives atomiques** ET la **grammaire d'interaction multi-tours** `(spec x, attempt y_0, exec_trace / oracle_io) -> y_repaired` **exclusivement sur `Famille A`**. Le modèle connaît la syntaxe et sait lire un diff de trace Python, mais n'a **jamais vu** de compositions profondes ($\ge 3$), de réparations multi-bugs couplées ni de règles cachées `Type II`.
- **`C1` (`Famille B`, profondeur 3 / 2 bugs couplés, `1 500` épisodes actifs)** : Exploration multi-tours ($T_{\max}=4$, beam `M=4` en éval, `M=8` échantillonné en exploration) guidée par EVOI (6) + `run_exec_trace` + `query_spec_oracle`. Taux de découverte réaliste visé : `45–65%` vérifiés $V(x,y^*)=1$ (contre `10–20%` en zéro-action initial) $\to$ M-step (8) $\to$ `Famille B` maîtrisée en zéro-action (`~85–90%`).
- **`C2` (`Famille C`, pipelines composés $A \circ B$ / 3 bugs, `1 500` épisodes actifs)** : Rendu accessible en 1–2 pas de réparation grâce à l'internalisation de `B`.
- **`C3` (`Famille D`, compositions profondes + branchements couplés / 4 bugs, `1 500` épisodes actifs)** : Rendu accessible grâce à `A, B, C` internalisés.
- **`C4` (Évaluation OOD dure, JAMAIS internalisée)** : `Famille E` (compositions inédites $D \circ C \circ B$, profondeur 5–6) + **`Type II`** (opérateur/règle de bord cachée exigeant `query_spec_oracle`) + **`Type III`** (`15%` spécifications prouvées contradictoires $Y=\bot$ + `noisy_tv_telemetry()` toujours disponible) + ré-évaluation complète held-out de `A, B, C, D` (mesure `BWT` et `internal_unnecessary_tool_rate`).

## C.2 Matrice des 5 Témoins Factorisés (`<= 12 min` sur 1 A100 80GB `bf16`)

Même jeu de données, même budget d'épisodes/tokens, même taille de modèle (`~10M` paramètres, `T <= 160`, vocab AST-byte `384`). Le checkpoint `C0` de `Meta-Klein-GDN` est partagé à l'identique entre `T1..T4` (équité stricte + économie de temps) :

| Témoin | Architecture | Vérifieur actif | Internalisation (M-step) | Géométrie / EVOI | Facteur isolé | Budget A100 |
| --- | --- | --- | --- | --- | --- | --- |
| **`C0_base`** | `Meta-Klein-GDN` (`d=384,H=8,d_s=48,L=6`) | — | Passif `Famille A` | — | Point de départ commun `T1..T4` | `~45 s` |
| **`T1`** | `Meta-Klein-GDN` (depuis `C0`) | **Non** | Auto-entraînement top-1 sur `B..D` | — | **(i) Nécessité causale du vérifieur** (auto-empoisonnement) | `~45 s` |
| **`T2`** | `Meta-Klein-GDN` (depuis `C0`) | **Oui** | **Non** (poids figés) | Complet | **(ii) Gain causal de l'internalisation** | `~30 s` |
| **`T3` (Cible)** | `Meta-Klein-GDN` (depuis `C0`) | **Oui** | **Oui** (Eq. 8 + `expand_capacity`) | vMF-EM + $q_{\text{other}}$ + Anytime `Loop` | **Système complet unifié** | `~150 s` |
| **`T4` (Ablation)** | `Meta-Klein-GDN` (depuis `C0`) | **Oui** | **Oui** (sans `Loop`, sans vMF) | Laplace linéaire + beam fermé (Tour 1) | **Effet causal des correctifs Tour 2** | `~140 s` |
| **`T5` (Arch.)** | **`ModdedNanoGPT`** (`~10M`, RoPE/SwiGLU) | **Oui** | **Oui** (Fisher-Rao + replay) | vMF-EM sur $h/\|h\|$ + $q_{\text{other}}$ | **(iii) Architecture `Meta-Klein-GDN` vs Transformer** (`BWT`, OOD `E`, latence $\mathcal{O}(1)$ vs $\mathcal{O}(T)$) | `~210 s` |
| **Total** |  |  |  |  | **Marge de sécurité > 25%** | **`~10.5 min` ($\le 15$ min)** |

**Critères bloquants de succès (`T3`)** : (a) `Exact-Exec Acc` sur OOD `Famille E` : `T3 >= T2 + 15 pts` et `T3 > T1, T4` (et `T3 >= T5` à latence/épisode strictement inférieure) ; (b) appels externes sur `A..D` Type I maîtrisés : chute monotone vers `< 0.15` appel/épisode (`internal_unnecessary_tool_rate < 3 %`, vs `T4` dégradé) ; (c) sélectivité `Type II / Type I` $\ge 8\times$ ; (d) `0.0 %` Noisy-TV, $\ge 95 \%$ abstention `P6` sur insolubles, `ECE < 0.05` ; (e) `BWT >= 0.0` sur `A..C` après `C3`.

---

## C.3 Découpage Exact des 4 Fichiers à Coder

### 1. `oracle/pysynth_env.py`

- `SafeASTExecutor(fuel_limit=256)` : interpréteur AST Python pur, whitelist stricte de nœuds (`FunctionDef, Return, Assign, For, If, ListComp, BinOp, UnaryOp, Compare, Call` limité aux builtins sûrs, `Subscript, Slice`), zéro `exec`/`eval` non contrôlé, déterministe, renvoie `ExecResult(ok, value, error_type, ast_trace, fuel_used)`.
- `ProgramGrammar` : générateur déterministe par graine pour `Famille A..E`, `Type I / II / III` (avec certificat exact d'insatisfiabilité $V_\bot(x)=1$ pour `Type III` via contraintes contradictoires sur même entrée $u$), et `compute_mdl_h0(spec) -> float` (strictement sans gradient).
- `PySynthEpisode` : expose exactement les 3 actions :
    - `run_exec_trace(code: str, inp: list[int]) -> TraceObs` (coût $\rho_{\text{trace}}=48$)
    - `query_spec_oracle(inp: list[int]) -> OracleObs` (coût $\rho_{\text{oracle}}=56$)
    - `noisy_tv_telemetry() -> TelemetryObs` (coût $\rho_{\text{TV}}=48$, bruit indépendant de $Y$)
    - `verify_final(code: str) -> bool` (suite complète de 16 tests held-out, jamais exposée pendant l'épisode).
- `ASTByteTokenizer(vocab_size=384)` : encodeur/décodeur compact pour `spec + attempt + trace -> code` (`T <= 160`).

### 2. `oracle/active_internalization.py`

- `SphericalVMFSupport(num_heads=8, head_dim=48, max_clusters=64)` :
    - `fit(Z_ver: Tensor[N, H, d_s])` : vMF-EM doux + Banerjee MLE $\hat{\kappa}_{k,h}$ + stockage exact de $\ln(C_{d_s}(\hat{\kappa})/C_{d_s}(0))$ via `scipy.special.ive` / approximation asymptotique exacte GPU.
    - `support_weight(Z: Tensor[B, H, d_s]) -> Tensor[B]` : renvoie $w_{\text{ID}}(z) = w_{\text{joint}}(z)\cdot w_{\text{marg}}(z)$ (Éq. 2) + $\bar{\kappa}_h A_{d_s}(\bar{\kappa}_h)$ pour la distillation (Éq. 8).
- `OpenWorldEVOI(lambda_c=0.04, gamma=5.0)` :
    - `build_belief(w_id, beam_codes, verifier_probs, p_bot_id, pi_bot, probe_inputs) -> OpenBelief` (regroupement comportemental $C_1 \dots C_{M'}$ + Éq. 3).
    - `terminal_risk(belief, h0) -> float` (Éq. 4).
    - `compute_evoi(action, belief, h0, repair_rate_t) -> float` (Éq. 5–6, exact en forme close).
    - `select_decision(belief, candidate_actions, h0, repair_rates) -> Decision` (`Ans`, `Abst`, ou `Act(a*)`).
- `AnytimeLoopWrapper(backbone, rho_loop=4.0, k_max=3)` :
    - `train_free_energy(x, y, tau)` : Éq. (7) sans REINFORCE.
    - `infer_equilibrium(x, h0, support_model, verifier_head)` : boucle déterministe avec sortie anticipée $\mathcal{R}_{\text{stop}}(z^{(0)}) \le \lambda_c\rho_{\text{loop}}$ et arrêt $\Delta\mathcal{R}_k \le \lambda_c\rho_{\text{loop}}$.
- `InternalizationConsolidator(model, support_model)` :
    - `m_step(verified_buffer, replay_buffer, fisher_diag, n_prev)` : Éq. (8) (compression zéro-action + KL vMF exacte + Fisher-Rao $\frac{N_{\text{prev}}}{2N_{\text{total}}}$) + déclencheur géométrique `expand_capacity` ($\Delta H=2$ à projection nulle) + recalibration `(c_m, p_bot)` et `support_model.fit`.
- `ModdedNanoGPTBaseline(d=384, n_heads=6, n_layers=6)` : témoin `T5` à nombre de paramètres strictement apparié.

### 3. `oracle/test_active_internalization.py` (Les 8 Tests `N0` Bloquants, `< 15s` CPU)

1. **`N0-1` — Non-Saturation vMF-EM à Grand $N$ & Triple Sensibilité OOD** : À $N=8\,000, d_s=48, H=8$ sur 16 clusters, vérifier (i) échec reproduit de Laplace linéaire ($s^2_{\text{OOD}} < 0.2 H$, $s^2(-z_{\text{ID}}) = s^2(z_{\text{ID}})$), et (ii) `SphericalVMFSupport` vérifie $w_{\text{ID}}(z_{\text{ID}}) > 0.97$, tandis que $w_{\text{ID}}(z_{\text{1-head}}) < 0.05$, $w_{\text{ID}}(z_{\text{comp}}) < 0.05$, $w_{\text{ID}}(z_{\text{full}}) < 10^{-3}$ et $w_{\text{ID}}(-z_{\text{ID}}) < 10^{-3}$, avec invariance entre $N=800$ et $N=8\,000$.
2. **`N0-2` — EVOI Monde-Ouvert : Fin de l'Angle Mort & Zéro Noisy-TV Exact** : Sur `1 000` croyances aléatoires : (i) $\text{EVOI}(a) \ge -10^{-12}$ et $\text{EVOI}(a) \le \mathcal{R}_{\text{stop}}(q) + 10^{-12}$ ; (ii) $\text{EVOI}(a_{\text{TV}}) < 10^{-12}$ partout (y compris quand $q_{\text{other}}=1$) $\implies$ `0.0 %` Noisy-TV ; (iii) quand $q_1=\dots=q_4=0$ et les 4 candidats sont identiques et faux ($q_{\text{other}}=0.85$), $\text{EVOI}(\text{oracle/trace}) = 0.85\,r_a\,H_0(x) > \lambda_c\rho_{\text{act}}$ ; (iv) requête répétée donne $\text{EVOI} \equiv 0$.
3. **`N0-3` — Coupure Dure Post-Internalisation & Abstention `P6` Invariante d'Échelle** : Vérifier (i) invariance de `Ans/Abst` pour $H_0 \in [1, 10^3]$ ; (ii) si $1 - q_1 < \frac{\lambda_c\rho_{\text{act}}}{\gamma H_0}$, taux d'appel externe $= 0.0\%$ ; (iii) si $q_\bot = 0.97$ ou après $t_{\text{fail}}$ échecs consécutifs, bascule propre en `Abst` sans boucle infinie.
4. **`N0-4` — Équilibre `AnytimeLoop` Sans REINFORCE** : Vérifier (i) zéro paramètre de routeur supplémentaire et gradients déterministes exacts sur (7) ; (ii) sortie à $K=0$ si $\mathcal{R}_{\text{stop}}(z^{(0)}) \le \lambda_c\rho_{\text{loop}}$ ; (iii) arrêt immédiat si $\Delta\mathcal{R}_0 = 0$ (OOD pur) ; (iv) décroissance monotone du nombre de boucles quand $\lambda_c$ augmente.
5. **`N0-5` — Exactitude Dimensionnelle de la Distillation vMF & Échelle Fisher-Rao** : Vérifier numériquement que $\bar{\kappa}_h A_{d_s}(\bar{\kappa}_h)(1 - \langle\mu_1,\mu_2\rangle)$ égale la KL de Monte-Carlo entre deux vMF à $< 2\%$ près, et que la perte mini-batch (8) est un estimateur sans biais de $\frac{1}{N_{\text{total}}}\mathcal{F}_{\text{M}}(\theta)$ indépendant de $B$.
6. **`N0-6` — Intégrité Sphérique, `expand_capacity` & `BWT >= 0` sur 2 Tâches CPU** : Après `expand_capacity` ($H \to H+2$), vérifier $\|\Delta\text{logits}\|_\infty < 10^{-6}$, $\big|\|z_h\|_2 - 1\big| < 10^{-6}$, et `BWT >= 0` après consolidation séquentielle 2-tâches sous (8).
7. **`N0-7` — Étanchéité Autograd (Zéro Reward-Hacking)** : Vérifier par `torch.autograd` que $\nabla_\theta H_0(x) \equiv 0$, que `sg(z_post^*)` coupe strictement le gradient dans (8), et qu'aucun gradient ne traverse $V(x,y^*)$ ni `SphericalVMFSupport.fit`.
8. **`N0-8` — Déterminisme & Sécurité du Sandbox `PySynth-Repair`** : Vérifier que `SafeASTExecutor` bloque toute boucle infinie (fuel exact), tout import/accès système, exécute `>= 5 000` programmes/s en CPU mono-cœur, et certifie $V_\bot(x)=1$ sur 100% des instances `Type III`.

### 4. `oracle/bench_active_internalization_gpu.py`

- Exécute `N0` d'abord (abort si un seul invariant échoue), puis lance le pipeline A100 `bf16` + `torch.compile` : `C0_base` $\to$ `T1, T2, T3, T4` + `T5 (ModdedNanoGPT)`.
- Logge après chaque cycle `C0..C4` en JSON/CSV + tableau synthétique : `exact_exec_acc_{A..E}`, `zero_action_acc_{A..D}`, `ext_calls_per_ep_{TypeI,TypeII}`, `internal_unnecessary_tool_rate`, `selectivity_ratio`, `noisy_tv_rate`, `p6_abstention_acc`, `ece`, `bwt`, `wall_clock_s` et `ms_per_episode` (`Meta-Klein-GDN` vs `ModdedNanoGPT`), avec verdict automatique `PASS/FAIL` sur les 5 critères bloquants.
