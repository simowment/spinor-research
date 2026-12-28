### VERDICT DUAL-NEON : **`GO AVEC MODIFICATIONS BLOQUANTES (AVANT TOUTE LIGNE DE CODE N0/N1)`**

Le principe directeur de Pass 1 (décision orientée utilité par EVOI sur $J$ forks $O(1)$ de l’état `BW-vMF-CRP` + Fixed-Share) est sain et évite bien les impasses du Tool-RL model-free. **En revanche, codée telle quelle, la conception Pass 1 échoue mathématiquement sur 4 points bloquants** (collapse à $t=0$, confusion $\Sigma / \Sigma^{-1}$ et perturbation hors-variété, myopie $H=1$ qui détruit le test `P6` OOD, et fausse immunité `Noisy TV` sous bruit neuronal) et masque une heuristique non bayésienne derrière un habillage EVOI.

---

## PARTIE A — AUDIT ADVERSARIAL DE LA RECHERCHE ACTIVE (PASS 1)

### 1. La fraude $(U_{\max} - V_{\text{term}})(1 - e^{-\delta_k/\tau_{\text{geo}}})$ et le flou sur $\hat{U}(a \mid S_t^{(j)})$

Pass 1 commet **trois fautes conceptuelles graves** sur $\hat{U}$, $U_{\max}$ et $a_{\text{think}}$ :

1. **Boîte noire $\hat{U}(a \mid S_t^{(j)})$ = promesse `P6` OOD cassée** :
  Pass 1 ne définit pas d’où sort $\hat{U}$. Si $\hat{U}$ est une tête valeur entraînée pour prédire l’utilité scalaire sur $C_{\text{err}} = 2.0$, alors au test OOD $C_{\text{err}} = 10.0$, **$\hat{U}$ ignore le nouveau coût d’erreur** et le zéro-shot `P6` est impossible.
    - **Exigence structurelle** : le tronc doit prédire la **distribution native sur les issues vérifiables** $P(y \mid S_t^{(j)})$, et $\hat{U}$ doit être calculée **analytiquement** à partir de la matrice d’utilité de la tâche $u(a, y)$ (fournie par le protocole au même titre que $c(a)$) :
      $$
      \hat{U}\!\big(a \mid S_t^{(j)}\big) = \sum_{y \in \mathcal{Y}} P\!\big(y \mid S_t^{(j)}\big)\, u(a, y)
      $$
2. **$\widehat{\mathrm{EVOI}}(a_{\text{think}})$ est une heuristique déguisée, vulnérable à une « Noisy TV interne »** :
    - **$U_{\max}$ n’existe pas en général** et surestime systématiquement ce qui est atteignable sur une instance intrinsèquement ambiguë ou perdante.
    - **$\tau_{\text{geo}}$ n’est pas sans dimension** au sens architectural : la taille d’un pas géodésique $\delta_k$ dépend de $d_h$, $H$ et $L$.
    - **Confusion entre incertitude interne et externe** : même quand chaque branche $j$ a parfaitement convergé sur sa déduction interne, tant que les branches divergent entre elles (manque d’info dans le monde), $U_{\max} - V_{\text{term}}(b_t)$ reste grand ! Le moindre bruit numérique $\delta_k > 0$ fait alors boucler $a_{\text{think}}$ pour essayer de « réfléchir » à une information qui n’existe que dehors.
    - **Piège du cycle limite** : si $h^{(k)}$ oscille dans un sous-espace orthogonal à la décision (cycle limite de période $p$), alors $\delta_k = \text{const} > 0$ tandis que $V_{\text{term}}$ ne progresse jamais $\implies \widehat{\mathrm{EVOI}}(a_{\text{think}}) > c_{\text{think}}$ indéfiniment.
3. **Remplacement exact (zéro $U_{\max}$, zéro $\tau_{\text{geo}}$)** :
  En factorisant $\hat{U}$ par $P(y \mid S_t^{(j)})$, on obtient une **décomposition algébrique exacte** de la valeur d’information parfaite ($\mathrm{EVPI}_{\text{tot}} \ge 0$), où les deux termes sont $\ge 0$ par convexité de $\max$ :
  $$
  \underbrace{V_{\text{oracle}}(b_t) - V_{\text{term}}(b_t)}_{\mathrm{EVPI}_{\text{tot}}(b_t)} \;=\; \underbrace{\sum_{j=1}^J w_t^{(j)}\Big(V_{\text{oracle}}(S_t^{(j)}) - V_{\text{term}}(S_t^{(j)})\Big)}_{\mathrm{EVPI}_{\text{intra}}(b_t)\;\text{(incertitude interne à chaque branche)}} \;+\; \underbrace{\sum_{j=1}^J w_t^{(j)} V_{\text{term}}(S_t^{(j)}) - V_{\text{term}}(b_t)}_{\mathrm{EVPI}_{\text{inter}}(b_t)\;\text{(désaccord épistémique externe)}}
  $$
  avec $V_{\text{oracle}}(S_t^{(j)}) = \sum_y P(y \mid S_t^{(j)}) \max_{a \in \mathcal{A}_{\text{term}}} u(a, y)$.
    - **Gain immédiat** : $a_{\text{think}}$ est borné par $\mathrm{EVPI}_{\text{intra}}(b_t^{(k)})$, **jamais** par $U_{\max} - V_{\text{term}}$. Si chaque hypothèse a fini sa déduction ($\mathrm{EVPI}_{\text{intra}} = 0$), l’agent bascule immédiatement sur l’outil externe.
    - **Piège à éviter (ne pas utiliser $\Delta V_k = V_{\text{term}}^{(k)} - V_{\text{term}}^{(k-1)}$ seul)** : sur un problème multi-sauts (BFS/CLRS de profondeur $d=10$), $\Delta V_k \approx 0$ aux pas $k=1 \dots 8$ avant de sauter au pas $9$. Un critère purement myope sur $\Delta V_k$ casserait la propagation algorithmique !
    - **Remède anti-cycle-limite honnête** (explicitement présenté comme **borne d’arrêt de point fixe** et non comme une EVOI exacte) : pondérer $\mathrm{EVPI}_{\text{intra}}$ par le pas géodésique normalisé $\frac{\delta_k}{\pi} \in [0, 1]$ **et** l’efficacité de trajectoire $\eta_{\text{traj}}^{(k)} = \frac{d_{\text{geo}}(h^{(k)}, h^{(0)})}{\sum_{m=1}^k \delta_m + \varepsilon} \in [0, 1]$. Sur une propagation multi-sauts, $h^{(k)}$ s’éloigne de $h^{(0)}$ ($\eta_{\text{traj}}^{(k)} > 0$) puis $\delta_k \to 0$ à convergence ; sur tout cycle limite, $d_{\text{geo}}(h^{(k)}, h^{(0)}) \le \pi$ tandis que $\sum \delta_m \to \infty$, donc $\eta_{\text{traj}}^{(k)} = O(1/k) \to 0$ $\implies$ **arrêt garanti en temps fini sans aucune constante $U_{\max}$ ni $\tau_{\text{geo}}$**.

---

### 2. Effondrement des $J$ forks à $t=0$, erreur d’algèbre sur $W_T$, et rustine hors-variété

C’est la **faille la plus fatale** de Pass 1 :

1. **Collapse identitaire à $t=0$** :
  Les $J$ forks démarrent au même état vierge $(0, 0, I, I, 0)$ avec les mêmes poids du tronc $\theta$. Après le prompt initial, $S_0^{(1)} = \dots = S_0^{(J)}$ au bit près $\implies P(o \mid S_0^{(j)}, a)$ identique pour tout $j \implies \mathrm{EVOI}(a \mid b_0) = 0$ pour **tout** outil/question. L’agent est paralysé dès le premier tour.
2. **Double erreur mathématique sur $W_T$ dans Pass 1** :
  Dans `oracle/bw_vmf_chunk.py` (lignes 66 et 153–155), $\Sigma = L L^\top \ge I$, $W_T = L^{-\top}$, et $P = \Sigma^{-1} = W_T W_T^\top \le I$.
    - Pass 1 affirme « $\Sigma = W_T^\top W_T$ » et « $\|W_T q\| = \sqrt{q^\top \Sigma q}$ » : **les deux identités sont fausses**. En vecteur colonne, $\sqrt{q^\top \Sigma^{-1} q} = \|W_T^\top q\| \in (0, 1]$ (qui vaut $1$ sur une direction inconnue et décroît vers $0$ sur une direction connue), tandis que $\|W_T q\| = \sqrt{q^\top L^{-1} L^{-\top} q}$ n’est ni $q^\top \Sigma q$ ni $q^\top \Sigma^{-1} q$.
3. **La perturbation $\mathrm{Exp}_{\hat{v}}(\|W_T q\|\, u^{(j)})$ est une rustine hors-variété** :
  Injecter un bruit isotrope $u^{(j)} \in S^{d_h-1}$ dans les tenseurs mémoire internes $(K, V)$ d’un réseau neuronal ne génère **pas** des hypothèses causales sémantiques (« bug dans `auth.py` » vs « bug dans `db.py` ») : cela pousse $S_t^{(j)}$ hors de la variété d’états appris et fait délirer le tronc.
4. **Solution intrinsèque sur la variété (et réponse sur les $M$ slots)** :
    - **Pourquoi on ne peut pas loger les $J$ hypothèses dans les $M$ slots d’un seul état** : les $M$ slots de `BW-vMF-CRP` forment une mémoire associative unique en superposition (un seul monde) ; y mêler des hypothèses mutuellement exclusives corrompt la covariance $\Sigma$ et mélange leurs valeurs au softmax. **Le fork $O(1)$ de $S_t$ en $J$ copies reste donc le bon choix architectural.**
    - **Comment générer la diversité proprement (100 % sur la variété)** : le tronc est déjà un modèle génératif $P(z \mid S_t^{\text{base}})$. À $t=0$ (et lors des régénérations si une branche meurt sous surprise élevée), le tronc propose $J$ **hypothèses latentes distinctes** $z^{(1)}, \dots, z^{(J)}$ (beam top-$J$ / échantillonnage sans remise de tokens/codes latents d’hypothèse), puis **conditionne chaque fork $O(1)$ par une transition native du tronc** :
      $$
      S_t^{(j)} = \mathrm{Step}_{\text{BW-vMF-CRP}}\!\big(S_t^{\text{base}},\; z^{(j)}\big), \qquad w_0^{(j)} \propto P\!\big(z^{(j)} \mid S_0^{\text{base}}\big)
      $$
      Chaque $S_t^{(j)}$ est un état 100 % authentique sur la variété, zéro collapse à $t=0$, et en multimodal/contrôle continu $z^{(j)}$ est simplement un identifiant de mode/slot latent issu d’un codebook discret ou d’une petite tête épistémique sur la couche finale (jamais du bruit brut dans les couches mémoire internes).

---

### 3. CRN sur observations discrètes, biais de Jensen et myopie fatale $H=1$

1. **L’Éq. 2 de Pass 1 (1 tirage $\hat{o}^{(j)}$ par branche + CRN) est cassée sur texte/discret** :
    - En génération auto-régressive (sortie `pytest` / traceback), le CRN par inverse-CDF/Gumbel est instable : un écart de $10^{-4}$ sur le token 1 fait basculer le tirage et diverger toute la suite $\hat{o}^{(j_1)} \neq \hat{o}^{(j_2)}$, réintroduisant un énorme biais de Jensen positif ($\mathbb{E}[\max] > \max \mathbb{E}$).
    - **Remède exact (zéro CRN, zéro biais de Jensen)** : utiliser la **vraisemblance marginale exacte sur un support d’observations commun** $\mathcal{O}_{\text{cand}}(a)$ :
          - Si $\mathcal{O}(a)$ est discret fini petit (ex. statuts `PASS / FAIL / ERROR`, réponses `ask`, signatures typées), on somme **exactement** sur tout $\mathcal{O}(a)$.
          - Si $\mathcal{O}(a)$ est grand (texte libre), on construit un support commun $\mathcal{O}_{\text{cand}}(a)$ de taille $K \le J$ (les modes top-1 dédupliqués de chaque branche $j$), puis on évalue **chaque** $o \in \mathcal{O}_{\text{cand}}(a)$ de façon croisée sur **toutes** les $J$ branches (matrice $L_{o,j} = P(o \mid S_t^{(j)}, a)$ renormalisée sur $\mathcal{O}_{\text{cand}}$). Zéro CRN requis.
2. **Faille bloquante de `H=1` sur le test phare `P6` OOD ($C_{\text{err}} = 10.0$)** :
  Contre-exemple chiffré dans `Debug-Causal-Sandbox` : $R = 1$, $C_{\text{err}} = 10 \implies$ seuil de Bayes $p^* = \frac{10}{11} = 0.909$. Avec 4 modules suspects ($w_0 = 0.25$ chacun) et deux tests dichotomiques successifs ($0.25 \to 0.50 \to 1.00$) de coût $c_{\text{tool}} = 0.1$ :
    - Après le test 1 seul, quelle que soit son issue, $\max_j w_1^{+(j)} = 0.50 < 0.909 \implies V_{\text{term}}(b_1^+) = U(a_\varnothing) = 0$.
    - Donc **$\mathrm{EVOI}_{H=1}(\text{test 1}) = 0 - 0 = 0 < c_{\text{tool}}$** ! L’agent $H=1$ s’abstient immédiatement (utilité $0$) au lieu d’enchaîner test 1 + test 2 (utilité nette $+0.8$).
    - **Remède gratuit en calcul réseau** : pour les actions diagnostiques (read-only, conditionnellement indépendantes sachant l’hypothèse $z^{(j)}$), on pré-calcule **une seule fois** les matrices $L_{o,j}(a)$ en $O(J \cdot |\mathcal{A}_{\text{cand}}|)$ passes réseau, puis la **récursion Bellman exacte à horizon $H \in \{2, 3\}$** sur les poids $w \in \Delta^{J-1}$ s’exécute en microsecondes sans aucun forward supplémentaire du tronc !

---

### 4. Effondrement de l’immunité `Noisy TV` sous erreur d’approximation neuronale

La preuve de Pass 1 repose sur $\mathcal{L}(o \mid S^{(j)}, a_{\text{TV}}) = \mathcal{L}_0(o)$ **strictement identique** pour tout $j$.

- **En pratique sur un réseau neuronal, c’est faux** : deux branches $S^{(1)} \neq S^{(2)}$ ont toujours un bruit résiduel d’approximation $\epsilon_j(o_\ell) \neq 0$ par token. Sur un log `noisy_telemetry()` de $L = 100$ tokens, ces erreurs s’accumulent en $\pm 1\text{ à }10\text{ nats}$ !
- **Double catastrophe** : (i) dans Éq. 2, ce bruit crée un faux effondrement de $w^+$ et donc un **faux $\mathrm{EVOI} \approx \mathrm{EVPI}_{\text{inter}} \gg c(a_{\text{TV}})$** ; (ii) dans Éq. 1, après l’appel réel, ces nats de bruit corrompent les vrais poids bayésiens $w_t$ !
- **Remède mathématique propre — Generalized Bayes / SafeBayes (Grünwald & van Ommen, 2017)** :
  Introduire une **température bayésienne par outil $\eta_a \in [0, 1]$** (initialisée à $1$ pour l’optimisme initial), mise à jour en ligne par descente sur la log-perte marginale prédictive (ou ratio de gain prédictif par rapport à la base $P(o \mid S_t^{\text{base}}, a)$).
    - Si un outil est une `Noisy TV` dont les faux écarts inter-branches $\epsilon_j$ n’améliorent pas la prédiction marginale (et augmentent la variance prédictive), **$\eta_a \to 0$** en 1–2 observations de caractérisation.
    - Avec la vraisemblance tempérée $P(o \mid S_t^{(j)}, a)^{\eta_a}$ dans Éq. 1 **et** Éq. 2, dès que $\eta_a \to 0$, $b^+(a, o) \to b$ et $\mathrm{EVOI}_H(a_{\text{TV}}) \to 0$ **même sous bruit neuronal $\epsilon_j \neq 0$**, tout en protégeant $w_t$ contre la corruption !

### 5. Failles du protocole `N0 → N1` à corriger

- **Témoin A (Tool-RL) est un homme de paille sur `P6`** : lui cacher $C_{\text{err}}$ pendant l’entraînement et le tester à $C_{\text{err}} = 10$ OOD rend la comparaison invalide. Le Témoin A doit recevoir $(C_{\text{err}}, c(a))$ en entrée et être entraîné sur une plage $C_{\text{err}} \in [1, 3]$ avant l’extrapolation $C_{\text{err}} = 10$.
- **Ajouter un test `N0-4b` adversarial sur cycle limite** : rotation sur $S^{d-1}$ avec $\delta_k = \text{const} > 0$ et $V_{\text{term}}$ constant, exigeant arrêt en temps fini (invaliderait Pass 1, valide notre formule $\eta_{\text{traj}}^{(k)}$).
- **Tester `N0` sur un vrai bruit d’approximation $\epsilon_j \sim \mathcal{N}(0, 0.2^2)$ par token** sur la `Noisy TV` (test `N0-2b`) pour vérifier que SafeBayes $\eta_a$ écrase effectivement le faux EVOI.

---

## PARTIE B — AUDIT GLOBAL ANTI-RUSTINES DE `BW-vMF-CRP` (`oracle/bw_vmf_chunk.py`)

Audit ligne par ligne du cœur actif vis-à-vis de `MODEL_SPEC.md` (`1 principe / 2–3 équations / <= 2 constantes sans dimension`, généralité langage/code/multimodal/contrôle/agents).

### 1. Vraies rustines à corriger / unifier MAINTENANT

| # | Localisation exacte (`bw_vmf_chunk.py`) | Diagnostic de la rustine | Simplification / Correction propre |
| --- | --- | --- | --- |
| **R1** | Lignes 218–219 : `occ_ev = (probs_k * safe_logits_k).sum(-1)` puis `p_birth = sigmoid(tau*cos_0 - occ_ev)` | **Erreur CRP** : omet l’entropie $H(p)$ du `logsumexp`. Si un concept est partagé sur $K$ slots, `occ_ev` le pénalise de $-\ln K$, déclenchant des naissances parasites et fragmentant la mémoire. De plus, asymétrie inutile avec le bucket nul de Éq. 1. | **Un seul softmax CRP exact** : concaténer une colonne `tau * b_birth` directement dans `logits_k` (symétrie exacte avec `tau * b_null` en Éq. 1). Supprime `safe_logits_k`, `occ_ev` et le biais $-\ln K$. Faire de `b_birth` un paramètre appris par tête (init `0.65`) élimine la constante gelée `cos_0` et rend la naissance adaptative à toute modalité. |
| **R2** | Lignes 244–253 : `is_birth = (p_birth > 0.5) & (g_eff > 1e-3)` + double cumul `r_b / r_nb` + modulo `rem` | **2 seuils durs cachés + discontinuité** : un token à `p_birth=0.49, g_eff=0.9` est classé non-birth et envoie `0.49` de sa masse écraser un slot occupé, au lieu d’un slot vide. | **Couplage monotone sans seuil** : trier les slots par `c_det` croissant (`pi_slots`) et les tokens du bloc par `p_birth.detach() * g_eff.detach()` décroissant (`pi_tok`), puis assigner le rang $r$ de `pi_tok` au slot `pi_slots[r % M]`. **0 seuil dur (`0.5`, `1e-3` supprimés), 0 discontinuité.** |
| **R3** | Lignes 132–157 : `gamma_cov` fixe (ex. `1/M`) dans `_bw_vmf_update_sigma_whitener` | **Asymétrie d’échelle de temps** : $(K, V, c)$ oublient à la vitesse apprise $\alpha_c g_{\text{eff}}$, mais la métrique blanchie $\Sigma$ oublie à une constante fixe `gamma_cov`. Une tête longue mémoire perd son blanchiment en $M$ pas. | Remplacer `gamma_cov * g_det` par **`alpha_c.detach().float() * g_det`** dans la récurrence de $\Sigma$. Supprime la constante `gamma_cov` ; avec `alpha_bias = -6.0` ($\sigma(-6) \approx 2.5\times 10^{-3}$), le conditionnement sur $W_T$ reste $\sim \sqrt{\kappa/\alpha} \approx 56$, parfaitement stable en BF16. |
| **R4** | Config lignes 81–83 : `tau_min=4.0, tau_max=32.0, tau_init=8.0` | **3 constantes dépendantes de $d_h=64$** : sur $S^{d_h-1}$, le cosinus aléatoire est $O(1/\sqrt{d_h})$. Ces bornes cassent si $d_h = 16$ ou $256$. | **Invariance géométrique** : dériver l’échelle de la dimension de sphère : $\tau_{\text{init}} = \sqrt{d_h}$ (vaut exactement $8$ à $d_h=64$) et borne $[1, 4\sqrt{d_h}]$. **0 hyperparamètre libre.** |
| **R5** | Imports lignes 26–37 + `use_conv / conv_kernel=4` + schize `bw_vmf_chunk.py` vs `bw_vmf_crp.py` | **Dette architecturale & biais 1D** : `conv1d k=4` est une rustine texte-1D incompatible avec 2D/graphes/contrôle. Le fichier importe 5 anciens prototypes (`householder_wy`, `ttt_vmf`, `sphere_vcycle_dm`, `unified_od_lm`, `bw_vmf_crp`). Or `bw_vmf_chunk.py` à $B=1$ (`n_steps=0`) contient déjà le régime CLRS. | **Supprimer `conv1d`** (`conv_q/k/v` de `BWVMFChunkState`). Consolider les helpers sphériques en **un seul tronc autonome** valable pour CLRS ($k>1$), prose/code ($B=64$), multimodalité et agents. |

(Bilan constantes du tronc après R1–R5 : **1 seule constante sans dimension**, $\kappa = 8.0$, qui est la précision d’observation unique du modèle génératif vMF-gaussien pour la surprise Éq. 2 et la covariance Éq. 3 !)

### 2. Ce qu’il faut LAISSER TEL QUEL (mathématiquement fondé, ne pas casser)

- **Factorisation de blanchiment $W_T = L^{-\top}$ en FP32 `no_grad` via `solve_triangular`** : divise le conditionnement BF16 par $\sim 22.6\times$, évite $O(d_h^3)$ en backward, et garde le gradient exact sur $q, k$ (norme $\|u\|$ vivante). **Intouchable.**
- **Allocation injective détachée via `argsort(c_det)`** : nécessaire pour empêcher les $B$ tokens d’un bloc de s’écraser sur le même `argmin(c)` en parallèle ; seule la logique `is_birth > 0.5 & g_eff > 1e-3` était une rustine (corrigée en R2).
- **Doublement nilpotent exact $(I - R)^{-1} W_{\text{dir}}$ en $\lceil \log_2 B \rceil$ `bmm`** : résolution algébrique exacte sans approximation et 100 % Tensor Cores.
- **Asymétrie `log(g_f)` en Éq. 2 vs `log(g_eff)` + `decay_loc` en Éq. 1** : imposée par la causalité intra-bloc (`g_eff` n’existe qu’après Éq. 2) ; acceptable tant que la parité streaming `< 1e-5` tient via l’anneau local.
- **Mise à jour log-espace `c_new in [0, 1]` et anneau local `< B`** : garantit la parité streaming $O(1)$ exacte et la stabilité numérique.
- **Injection de $x_0$ (`lam_0 x_0`) dans la boucle de point fixe (`k > 1`)** : **pas une rustine** pour `k > 1` (tout opérateur de point fixe $h^* = F(h^*, x_0)$ doit être ancré à son entrée $x_0$, sinon l’état oublie le prompt). En revanche, ne l’activer que lorsque la boucle récurrente est active (`k > 1`) et garder un FFN sphérique/SwiGLU propre sans empiler de `raw_tau_out` redondant si le norm-head final suffit.

---

## PARTIE C — ÉQUATIONS FINALES CORRIGÉES PRÊTES POUR `N0 → N1`

**1 principe** : Décision bayésienne séquentielle orientée utilité (Bellman-EVOI) sur $J$ forks $O(1)$ sur la variété.
**Constantes sans dimension** : $\le 2$ ($\alpha \in (0, 1)$ Fixed-Share + taux $\gamma_{\text{SB}}$ de calibration SafeBayes ; **zéro $U_{\max}$, zéro $\tau_{\text{geo}}$, zéro CRN**).

#### Représentation & utilité factorisée

- **Forks sur la variété** : $S_t^{(j)} = \mathrm{Step}_{\text{BW-vMF-CRP}}(S_t^{\text{base}}, z^{(j)})$ pour $J$ modes distincts $z^{(1)}, \dots, z^{(J)} \sim P_{\text{top-}J}(z \mid S_t^{\text{base}})$, de poids $w_t \in \Delta^{J-1}$.
- **Utilité factorisée (garantit `P6` 0-shot sur tout $C_{\text{err}}$)** :
  $$
  \hat{U}\!\big(a \mid S_t^{(j)}\big) = \sum_{y \in \mathcal{Y}} P\!\big(y \mid S_t^{(j)}\big)\, u(a, y), \qquad V_{\text{term}}(b_t) = \max_{a \in \mathcal{A}_{\text{term}}} \sum_{j=1}^J w_t^{(j)}\,\hat{U}\!\big(a \mid S_t^{(j)}\big)
  $$
- **Plafond interne exact (sans $U_{\max}$)** :
  $$
  \mathrm{EVPI}_{\text{intra}}(b_t) = \sum_{j=1}^J w_t^{(j)}\!\left(\sum_{y \in \mathcal{Y}} P\!\big(y \mid S_t^{(j)}\big)\max_{a \in \mathcal{A}_{\text{term}}} u(a, y) \;-\; \max_{a \in \mathcal{A}_{\text{term}}}\hat{U}\!\big(a \mid S_t^{(j)}\big)\right) \;\ge\; 0
  $$

#### Équation 1 — Mise à jour bayésienne non-stationnaire tempérée (Fixed-Share + SafeBayes)

$$
\tilde{w}_{t-1}^{(j)} = (1 - \alpha)\, w_{t-1}^{(j)} + \frac{\alpha}{J}, \qquad w_t^{(j)} \;\propto\; \tilde{w}_{t-1}^{(j)} \cdot \exp\!\Big(-\eta_{a_t}\,\mathcal{L}\big(o_t \mid S_{t-1}^{(j)}, a_t\big)\Big)
$$

où $\eta_a \in [0, 1]$ (initialisé à $1$) est la température SafeBayes de l’outil $a$, diminuée en ligne si les écarts inter-branches sur $a$ dégradent ou n’améliorent pas la log-perte marginale prédictive (tue le faux EVOI neuronal sur `Noisy TV`). Si une branche meurt ($w_t^{(j)} \ll 1/J$) alors que la surprise reste élevée, elle est régénérée en re-proposant un mode $z^{\text{new}} \sim P(z \mid S_t^{\text{base}}, o_{1:t})$ sur la variété.

#### Équation 2 — Bellman-EVOI exacte à horizon $H \ge 2$ sur support commun $\mathcal{O}_{\text{cand}}(a)$ (Zéro CRN, Zéro myopie)

Pour chaque $a \in \mathcal{A}_{\text{ext}}$, soit $\mathcal{O}_{\text{cand}}(a)$ le support discret exact (ou les modes dédupliqués des $J$ branches) muni de la vraisemblance croisée tempérée $L_{o,j}(a) \propto P(o \mid S_t^{(j)}, a)^{\eta_a}$ et de la marginale $P_{\eta_a}(o \mid b, a) = \sum_j w^{(j)} L_{o,j}(a)$ :

$$
V_0(b) = V_{\text{term}}(b), \qquad Q_H(a \mid b) = \sum_{o \in \mathcal{O}_{\text{cand}}(a)} P_{\eta_a}(o \mid b, a)\, V_{H-1}\!\big(b^+(a, o)\big) + \mathbb{E}[r_{\text{imm}}(a)\mid b] - c(a)
$$

avec $V_h(b) = \max\big(V_{\text{term}}(b), \max_{a \in \mathcal{A}_{\text{ext}}} Q_h(a \mid b)\big)$. (Pour les tests read-only conditionnellement indépendants sachant $z^{(j)}$, $H \in \{2, 3\}$ s’exécute sur $w \in \Delta^{J-1}$ sans aucun forward supplémentaire du tronc.)

#### Équation 3 — Loi de décision unifiée `term / ext / think` (anti-cycle-limite)

$$
a^* = \arg\max_{a \in \mathcal{A}_{\text{tot}}} Q(a \mid b_t), \qquad Q(a \mid b_t) = \begin{cases} \sum_{j=1}^J w_t^{(j)}\,\hat{U}(a \mid S_t^{(j)}) & a \in \mathcal{A}_{\text{term}}, \\ Q_H(a \mid b_t) & a \in \mathcal{A}_{\text{ext}}, \\ V_{\text{term}}(b_t^{(k)}) + \mathrm{EVPI}_{\text{intra}}(b_t^{(k)})\cdot \dfrac{\delta_k}{\pi}\cdot \eta_{\text{traj}}^{(k)} - c_{\text{think}} & a = a_{\text{think}}, \end{cases}
$$

où $\eta_{\text{traj}}^{(k)} = \dfrac{d_{\text{geo}}(h^{(k)}, h^{(0)})}{\sum_{m=1}^k \delta_m + \varepsilon} \in [0, 1]$ (prise comme borne d’arrêt de point fixe économiquement bornée : s’annule en $O(1/k)$ sur tout cycle limite, s’annule dès que $\mathrm{EVPI}_{\text{intra}} = 0$ ou $\delta_k \to 0$, et préserve la propagation multi-sauts sur CLRS).

### Checklist minimale avant démarrage de `N0`

1. Implémenter les **Éq. 1–3 corrigées** ci-dessus (avec $H=2$, support $\mathcal{O}_{\text{cand}}$ sans CRN, SafeBayes $\eta_a$, et $\mathrm{EVPI}_{\text{intra}} \cdot \frac{\delta_k}{\pi} \cdot \eta_{\text{traj}}^{(k)}$).
2. Ajouter à `N0` les 2 tests adversariaux manquants : **`N0-2b`** (`Noisy TV` avec bruit d’approximation $\epsilon_j \sim \mathcal{N}(0, 0.2^2)$ sur 100 tokens) et **`N0-4b`** (cycle limite sur $S^{d-1}$ avec $\delta_k > 0$ constant).
3. Appliquer les 5 simplifications **R1–R5** sur `oracle/bw_vmf_chunk.py` (en vérifiant la non-régression de parité streaming `< 1e-5` et de vitesse Tensor Cores) avant d’entrer en `N1`.
4. Donner $(C_{\text{err}}, c(a))$ en observation au **Témoin A** en `N1` (entraîné sur $C_{\text{err}} \in [1, 3]$, évalué en extrapolation à $10.0$) pour un benchmark non biaisé.
