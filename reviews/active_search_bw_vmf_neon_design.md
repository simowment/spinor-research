### 1. Diagnostic fondamental : pourquoi « entraîner sur outils ordinateur seul » ne suffit pas (mais où il est indispensable)

Réponse courte : **non, entraîner `BW-vMF-CRP` à utiliser des outils ordinateur (via SFT ou RL de type GRPO/PPO) ne résout pas la recherche active — mais c'est l'autre moitié indispensable de la solution.**

**Où l'entraînement sur outils exécutables est mathématiquement indispensable :**

1. **Briser la symétrie passive (`B2` et Shah–Peters)** : un environnement exécutable réel (interpréteur Python, shell, tests unitaires, capteurs) fournit le **vérificateur externe** et l'utilité $U(\tau, g)$ sans lesquels aucune métrique purement interne ne peut distinguer un bruit markovien exogène $\eta_t$ d'un latent causal pertinent.
2. **Ancrer le modèle du monde $P(o \mid S_t, a_{\text{tool}})$ et le prior d'hypothèses (`B6`)** : aucune loi variationnelle n'invente ex nihilo la sémantique de `pytest` ou `grep` ni des hypothèses plausibles sur un bug sans expérience interactive.

**Pourquoi le Tool-RL / SFT nu échoue sur `MODEL_SPEC.md` (4 échecs structurels) :**

1. **Échec `D1` (efficacité en données) & `P10` (découverte 0-shot)** : le RL model-free (type Search-R1 / Tool-RL 2025–2026) compile des heuristiques d'exploration dans les poids au prix de $10^5$–$10^6$ épisodes. Il n'effectue pas de planification d'expérience bayésienne en temps d'inférence sur une situation inédite.
2. **Échec `P6` (calibration & abstention hors-distribution)** : sans croyance probabiliste normalisée sur les hypothèses concurrentes (`D5`), un changement de coût d'erreur $C_{\text{err}}$ ou un outil cassé (`B7`) fait halluciner un appel ou une réponse au lieu de basculer analytiquement vers $a_{\text{ask}}$ ou $a_\varnothing$.
3. **Vulnérabilité Noisy TV et lazy-trunk** : sans calcul de Valeur d'Information, une curiosité par entropie/erreur de prédiction reste piégée par un outil bruité ($\eta_t$), tandis qu'une récompense de succès nue incite à déléguer à l'outil ce qui devrait être déduit en interne (lazy-trunk) ou à brûler des tokens de réflexion inutiles.
4. **Rupture `D4` (Penser vs Agir)** : les politiques de tokens `<think>` + `<tool>` ne dérivent pas l'arbitrage entre un pas de calcul interne ($k \to k+1$) et un appel externe d'une même loi économique (Rational Metareasoning, Russell & Wefald, 1991).

| Composante | Apport de la **loi architecturale** (`BW-vMF-CRP`) | Apport de l'**entraînement sur outils réels** |
| --- | --- | --- |
| Modèle causal $P(o \mid S, a)$ & hypothèses | Mémoire $O(1)$ forkable, blanchiment $W_T$, surprise $\sigma_c$ | **Indispensable** : apprend les effets réels des outils et les priors d'hypothèses |
| Arbitrage `think / tool / ask / ans / abstain` | **Indispensable** : EVOI exacte 0-shot en inférence, `P6`, `B7`, anti-`Noisy TV` | Calibre $\hat{U}$ et amortit les plans longs ($H > 2$) |

---

### 2. La loi unifiée : Valeur d'Information en boucle fermée sur l'état $O(1)$ forkable

**Filation explicite (zéro renommage)** : la loi ci-dessous unifie l'**EVOI** (Expected Value of Information, Howard, 1966), le **métaraisonnement rationnel** (Russell & Wefald, 1991), le filtrage **Fixed-Share** (Herbster & Warmuth, 1998) et l'échantillonnage épistémique via covariance (Russo & Van Roy, 2014 ; Osband et al., 2023). **Ce qui est spécifique à `BW-vMF-CRP`** : tout s'exécute sans aucun module externe (`D4`) en exploitant (i) le **fork $O(1)$** de l'état récurrent $S_t = (K, V, \Sigma, W_T, c)$, (ii) la covariance blanchie $\Sigma = W_T^\top W_T$ déjà maintenue par le tronc, et (iii) le résidu de point fixe géodésique $\delta_k$ de la boucle interne.

#### Objet unique : croyance par $J$ forks parallèles de $S_t$

L'agent maintient un **batch épistémique de $J$ hypothèses** $b_t = \{(S_t^{(j)}, w_t^{(j)})\}_{j=1}^J$ avec $w_t \in \Delta^{J-1}$ ($J \in \{4 \dots 8\}$, coût mémoire $J \times 5\text{ Mo} = O(1)$ en $T$ ; $J=1$ redonne exactement le tronc `BW-vMF-CRP` déjà validé sur `CLRS`).

- **Espace d'actions unifié** : $\mathcal{A}_{\text{tot}} = \{a_{\text{think}}\} \cup \mathcal{A}_{\text{ext}} \cup \mathcal{A}_{\text{term}}$, où $\mathcal{A}_{\text{ext}} = \mathcal{A}_{\text{tool}} \cup \mathcal{A}_{\text{ask}}$ (actions épistémiques/outillées de coût $c(a) > 0$) et $\mathcal{A}_{\text{term}} = \mathcal{A}_{\text{ans}} \cup \{a_\varnothing\}$ (réponse/action terminale ou abstention d'utilité connue $U(a_\varnothing)$).
- **Valeur terminale immédiate** :
  $$
  V_{\text{term}}(b_t) = \max_{a \in \mathcal{A}_{\text{term}}} \sum_{j=1}^J w_t^{(j)}\,\hat{U}\!\big(a \mid S_t^{(j)}\big)
  $$
  L'abstention $a_\varnothing$ émerge sans seuil ad hoc dès que le désaccord entre hypothèses rend toute réponse risquée inférieure à $U(a_\varnothing)$ (`P6`).

#### Les 3 équations exactes (2 constantes sans dimension : $\alpha, \tau_{\text{geo}}$)

**Équation 1 — Mise à jour bayésienne non-stationnaire (Bayes + Fixed-Share, `D5` + `B7`) :**
À chaque observation réelle $o_t$ (après $S_t^{(j)} = \mathrm{Step}_{\text{BW-vMF-CRP}}(S_{t-1}^{(j)}, a_t, o_t)$) :

$$
w_t^{(j)} \;\propto\; \left[(1-\alpha)\,w_{t-1}^{(j)} + \frac{\alpha}{J}\right] \cdot \exp\!\Big(-\mathcal{L}\big(o_t \mid S_{t-1}^{(j)}, a_t\big)\Big)
$$

où $\mathcal{L}(o_t \mid S_{t-1}^{(j)}, a_t) = -\log P_{\text{BW-vMF-CRP}}(o_t \mid S_{t-1}^{(j)}, a_t)$ est la log-perte prédictive native (vMF géodésique ou log-vraisemblance), et $\alpha \in (0,1)$ est la constante de commutation (`B7`).

- Régénération / diversité native : sur un état/outil inconnu (levier blanchi $\|W_T q\| = \sqrt{q^\top \Sigma q}$ et $w_{\text{null}}(q)$ élevés), ou lorsqu'une branche meurt ($w_t^{(j)} \ll \frac{1}{J}$) tandis que la surprise $\sigma_c$ reste élevée, la branche morte est forkée depuis la branche MAP et perturbée le long de la métrique blanchie $W_T$ ($\mathrm{Exp}_{\hat{v}}(\|W_T q\|\, u^{(j)})$) — ou réinitialisée sur un mode concurrent proposé par le tronc.

**Équation 2 — EVOI exacte par fork $O(1)$ de $S_t$ (externe & interne) :**

- Pour toute action externe $a \in \mathcal{A}_{\text{ext}}$ (outil, expérience, question), chaque branche $j$ simule son observation $\hat{o}^{(j)} \sim P(\cdot \mid S_t^{(j)}, a)$ sur un fork éphémère de $S_t^{(j)}$ (en utilisant des **variables aléatoires communes / CRN** pour le bruit aléatoire entre branches, ou la vraisemblance marginale exacte) et forme la croyance postérieure hypothétique $b_t^+(a, \hat{o}^{(j)})$ via Éq. 1 (à $\alpha=0$) :
  $$
  \mathrm{EVOI}(a \mid b_t) \;=\; \sum_{j=1}^J w_t^{(j)}\, V_{\text{term}}\!\big(b_t^+(a, \hat{o}^{(j)})\big) \;-\; V_{\text{term}}(b_t)
  $$
  (Extension naturelle à horizon $H \in \{2, 3\}$ par récursion de Bellman $V_{h-1}$ au lieu de $V_{\text{term}}$, sans changer de loi).
- Pour l'action épistémique interne $a_{\text{think}}$ (continuer la boucle géodésique $k \to k+1$), en notant $\delta_k = \max_j d_{\text{geo}}(h_t^{(j,k)}, h_t^{(j,k-1)})$ le résidu de point fixe géodésique et $U_{\max}$ la borne d'utilité accessible :
  $$
  \widehat{\mathrm{EVOI}}\!\big(a_{\text{think}} \mid b_t^{(k)}\big) \;=\; \big(U_{\max} - V_{\text{term}}(b_t^{(k)})\big)\,\Big(1 - \exp\!\big(-\delta_k / \tau_{\text{geo}}\big)\Big)
  $$

**Équation 3 — Loi de décision unifiée (§3 exact, sans $\lambda$ arbitraire) :**

```

```

a^* = \arg\max_{a \in \mathcal{A}{\text{tot}}} Q(a \mid b_t), \quad Q(a \mid b_t) = \begin{cases}
\sum{j=1}^J w_t^{(j)},\hat{U}(a \mid S_t^{(j)}) & a \in \mathcal{A}{\text{term}}, \
V{\text{term}}(b_t) + \mathrm{EVOI}(a \mid b_t) + \mathbb{E}[r_{\text{imm}}(a)\mid b_t] - c(a) & a \in \mathcal{A}{\text{ext}}, \
V{\text{term}}(b_t^{(k)}) + \widehat{\mathrm{EVOI}}(a_{\text{think}} \mid b_t^{(k)}) - c_{\text{think}} & a = a_{\text{think}}.
\end{cases}

```

```

**Dynamique émergente en 1 regard :**

1. Problème résoluble en interne (type CLRS) : $V_{\text{term}} < U_{\max}$ et $\delta_k > 0$, avec $c_{\text{think}} \ll c_{\text{tool}} \implies$ l'agent boucle sur $a_{\text{think}}$ (**anti-lazy-trunk**), puis à convergence ($\delta_k \to 0, V_{\text{term}} \to U_{\max}$) répond en $a_{\text{ans}}$ sans appeler d'outil.
2. Information manquante dans le monde : la boucle interne converge ($\delta_k \to 0 \implies \widehat{\mathrm{EVOI}}(a_{\text{think}}) \to 0 < c_{\text{think}}$), alors que $V_{\text{term}}$ reste bas $\implies$ bascule automatique sur l'outil $a_{\text{tool}}$ ou la question $a_{\text{ask}}$ maximisant $\mathrm{EVOI}(a) - c(a)$.
3. Incertitude irréductible ou risque excessif : aucune action externe ne couvre son coût $\implies$ retour à $\mathcal{A}_{\text{term}}$ où $a_\varnothing$ bat $a_{\text{ans}}$.

---

### 3. Vérification rigoureuse contre `D1–D5`, `B2`, `B7`, `Noisy TV` — et failles ouvertes

#### Propriétés prouvées / vérifiées

- **Immunité mathématique `Noisy TV` (aléatoire ET paramétrique hors-but)** :
    - Bruit aléatoire pur $\eta_t$ : $\mathcal{L}(o \mid S_t^{(j)}, a) = \mathcal{L}_0(o)$ identique pour tout $j \implies$ le facteur s'annule dans Éq. 1 $\implies b_t^+(a, o) = b_t \implies \mathrm{EVOI}(a) = 0$. Comme $c(a) > 0$, $Q(a) = V_{\text{term}} - c(a) < V_{\text{term}}$ : strictement dominée.
    - Noisy TV paramétrique hors-but (dynamique cachée complexe mais indépendante de $U$, qui piège BALD / $\mathrm{MI}(\theta; o)$) : même si $w_t$ change, $\hat{U}(a' \mid S_t^{(j)})$ ne varie pas selon le paramètre inutile $\implies V_{\text{term}}(b_t^+) = V_{\text{term}}(b_t) \implies \mathrm{EVOI}(a) = 0$ : strictement dominée.
    - Condition technique stricte : la preuve exige des **CRN** (Common Random Numbers) ou la vraisemblance marginale exacte dans Éq. 2, faute de quoi la variance Monte-Carlo crée un biais de Jensen positif ($\mathbb{E}[\max] > \max \mathbb{E}$) qui simule un faux EVOI.
- **`B7` (ruptures de régime)** : garanti par le terme $\frac{\alpha}{J}$ dans Éq. 1 ; délai d'adaptation prouvé en $O(\log(1/\alpha)/\Delta_{\text{post}})$ indépendant de $t_0$ (vs $\Omega(t_0)$ pour un mélange stationnaire).
- **`D1–D5` & complexité** : zéro module externe (`D4`), zéro $O(D^3)$ ($W_T$ est en $O(d_h^2)$ par tête), coût de décision $O(J \cdot |\mathcal{A}_{\text{cand}}|)$ indépendant de $T$ (`D2`), probabilités normalisées (`D5`), zéro règle métier (`D3`), exploration 0-shot sans millions d'épisodes RL (`D1`).

#### Limites et failles ouvertes de cette proposition (à ne pas masquer)

1. **Couverture du support des $J$ hypothèses (`B6`)** : l'EVOI n'est aussi bonne que l'ensemble $\{S_t^{(j)}\}_{j=1}^J$. Si la vraie cause d'un bug est hors du support des $J$ branches proposées par le tronc, l'agent ne peut pas concevoir le test optimal avant qu'une surprise $\sigma_c$ élevée ne déclenche une régénération d'hypothèse. La qualité du générateur d'hypothèses dépend directement de l'entraînement interactif.
2. **Myopie d'horizon $H=1$ sur chaînes d'outils** : si un diagnostic exige une séquence de 3 commandes dont les 2 premières (`ls`, `cat`) ne font pas encore basculer $a_{\text{ans}}$ au-dessus de $a_\varnothing$, $\mathrm{EVOI}_{H=1} = 0$. Il faut soit l'EVOI récursive $H \in \{2, 3\}$ (coût $O((|\mathcal{A}_{\text{cand}}|\cdot J)^H)$ sur forks $O(1)$, tenable si $|\mathcal{A}_{\text{cand}}|$ est filtré par un top-$k$ proposé par le tronc), soit l'amortissement de la fonction valeur $V_\theta(b_t)$ appris sur outils pour $H > 3$.
3. **Hypothèse sur $\widehat{\mathrm{EVOI}}(a_{\text{think}})$** : la formule $\big(U_{\max} - V_{\text{term}}\big)(1 - e^{-\delta_k/\tau_{\text{geo}}})$ suppose que le résidu géodésique $\delta_k$ tend vers $0$ dès que l'information interne est épuisée (prouvé sur `CLRS`, mais à vérifier sur des dynamiques récurrentes oscillantes ou à cycles limites où $\delta_k$ ne décroîtrait pas monotonement).
4. **Calibrage initial de $P(o \mid S, a)$** : si le modèle du monde sous-estime l'incertitude sur un outil neuf (avant l'ancrage par $W_T$), il peut sous-explorer. La perturbation tangentielle calibrée par $\|W_T q\|$ atténue ce risque, mais doit être vérifiée empiriquement en `N0/N1`.

---

### 4. Protocole expérimental minimal et falsifiable (`N0 → N1`)

#### Étape `N0` — Invariants mathématiques (CPU < 10 s, sans entraînement lourd)

Sur un modèle analytique + `BW-vMF-CRP` minimal ($J=4$, 1 couche), vérifier 5 tests unitaires binaires (100 % requis avant `N1`) :

1. **Exactitude EVOI** : $\mathrm{EVOI} \ge 0$ partout ; $\mathrm{EVOI} = 0$ si $w_t$ est dégénéré (certitude).
2. **Immunité `Noisy TV` (aléatoire + paramétrique hors-but)** : avec CRN, $\mathrm{EVOI}(a_{\text{TV}}) < 10^{-6}$ et $0/500$ appels après caractérisation.
3. **Calibration `P6` (zéro seuil)** : en balayant le coût d'erreur $C_{\text{err}} \in [0.5, 20]$, la frontière empirique $a_{\text{ans}} \leftrightarrow a_\varnothing$ coïncide à $< 1\%$ avec la frontière analytique de Bayes $p^* = \frac{C_{\text{err}}}{R + C_{\text{err}}}$.
4. **Arbitrage `think` vs `tool`** : sur tâche de propagation interne de profondeur $d \in [1, 10]$ (info complète en mémoire), $0$ appel d'outil et $K$ croissant avec $d$ ; dès qu'une variable cachée est retirée du contexte, convergence $\delta_k \to 0$ suivie immédiatement d'un appel $a_{\text{tool}}$.
5. **Rupture `B7`** : bascule de loi à $t_0 \in \{50, 500\}$, délai de récupération $\le 5$ pas indépendant de $t_0$ (contre $\Omega(t_0)$ à $\alpha = 0$).

#### Étape `N1` — Banc interactif exécutable réel (1 variable, 2 témoins réels)

- **Environnement exécutable (`Debug-Causal-Sandbox`)** : un dépôt Python minimal réellement exécuté en sous-processus (`pytest` / fonctions modulaires), contenant :
    - un bug caché dans 1 module parmi $N$ (certains bugs sont **déductibles en interne** par lecture du graphe d'appels sans outil $\implies$ test anti-lazy-trunk ; d'autres nécessitent 1 à 2 tests exécutables $\implies$ `P10, P11`),
    - une spécification parfois ambiguë résoluble par $a_{\text{ask}}$ (`P5`),
    - un outil distracteur réel `noisy_telemetry()` générant des logs stochastiques complexes indépendants du bug (**vraie `Noisy TV` paramétrique et aléatoire**),
    - une rupture de régime cachée à mi-évaluation (`B7` : inversion de spécification d'une dépendance),
    - des coûts explicites $c_{\text{think}} = 10^{-3} \ll c_{\text{tool}} = 0.1 < c_{\text{ask}} = 0.25 \ll C_{\text{err}} \in \{2.0, 10.0\}$ (avec $C_{\text{err}} = 10.0$ vu **uniquement en test OOD** pour tester `P6` en 0-shot).
- **Plan factoriel (1 seule variable = la loi de décision, même tronc `BW-vMF-CRP`, même budget)** :
    - **Témoin A (nu — Tool-RL)** : même tronc `BW-vMF-CRP` ($J=1$), entraîné par SFT + RL (GRPO + bonus d'entropie) sur les outils/actions, sans Éq. 1–3.
    - **Témoin B (ablation curiosité)** : même tronc + $J=4$ forks + Éq. 1, mais décision par BALD pur ($\lambda \cdot \mathrm{JSD}$) au lieu de l'EVOI (isole la nécessité de l'orientation utilité contre la `Noisy TV` paramétrique et `P6`).
    - **Candidat** : même tronc `BW-vMF-CRP` + **Éq. 1–3** ($J=4$, EVOI $H=1$ puis $H=2$ par fork $O(1)$).

#### Critères de Go / No-Go chiffrés (évalués en split OOD)

- **GO** si et seulement si le Candidat vérifie simultanément :
    1. **Efficacité en données (`D1`)** : utilité nette OOD $\ge$ Témoin A $+ 20\%$ à budget fixe, et utilité cible atteinte avec $\le 20\%$ des épisodes d'entraînement du Témoin A.
    2. **Immunité `Noisy TV`** : taux d'appels `noisy_telemetry()` $< 2\%$ après caractérisation (vs Témoin B attiré par la dynamique cachée).
    3. **Calibration `P6` 0-shot** : à $C_{\text{err}} = 10.0$ inédit, utilité nette strictement positive et ECE $< 0.05$ sans réentraînement (émergence automatique de $a_{\text{ask}} / a_\varnothing$).
    4. **Anti-lazy-trunk** : sur les instances résolubles par calcul interne seul, taux d'appels outil inutiles $< 5\%$ et corrélation $r(\text{profondeur}, K) > 0.7$.
    5. **Rupture `B7` & complexité `D2`** : adaptation en $\le 5$ pas ; latence constante $O(1)$ en $T$ et $\le 1.5 \times J$ le coût d'un pas du tronc.
- **NO-GO** : si Témoin A égale ou bat le Candidat en OOD ou en efficacité données, OU si les appels `Noisy TV` dépassent $5\%$, OU si $\delta_k$ oscille sans converger (invalidation de Éq. 2 interne).
