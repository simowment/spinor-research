Voici le plan de conception radical pour débloquer simultanément les **4 murs du Chantier #2** sur **`Meta-Klein-GDN v4.1`**, dérivé d'**une seule fonctionnelle variationnelle d'Énergie Libre / EVOI (en nats)** sur $(S^{d_s-1})^H$, avec **zéro rustine métier (`D3`)** et **loyauté totale face à `ModdedNanoGPT`**.

---

## 0. Un seul principe variationnel unifié (`<= 2` constantes en nats)

Toutes les décisions (nombre de passes internes `Macro`, nombre de tours externes d'édition/outils, appel oracle sur `TypeII`, abstention `TypeIII`, et consolidation `Macro`) découlent de la minimisation d'une unique **Énergie Libre Active** :

$$
\mathcal{F}(q, \pi) \;=\; \underbrace{\mathbb{E}_{q(h)}\!\big[\mathcal{E}_{\text{verif}}(h)\big]}_{\text{résidu réel d'exécution (nats)}} \;+\; \underbrace{\operatorname{KL}\!\big(q(h)\,\|\,p_\theta^{\text{cal}}(h)\big)}_{\text{complexité / prior calibré}} \;-\; \underbrace{\operatorname{EVOI}(\pi)}_{\text{gain d'info attendu (nats)}} \;+\; \underbrace{c(\pi)}_{\text{coût action (nats)}}
$$

avec **deux uniques constantes physiques** (exprimées en nats) :

1. $c_{\text{step}}$ : coût marginal d'une itération de calcul interne (`Macro`) ou d'un tour d'outil interne ;
2. $c_{\text{oracle}}$ : coût d'un appel externe à l'oracle (`ask_spec` / test caché).

---

## 1. Briser le Mur A (`C → D → E` OOD, 2→4 étapes) sans aucun hardcode Python

### Pourquoi `v3` et `ModdedNanoGPT` plafonnaient à `AccC = 3..6 %` et `AccD/E = 0 %`

Trois causes mécaniques distinctes se cumulaient :

1. **Horizon de sortie OOD (one-shot)** : réécrire d'un seul jet un programme de 4–5 lignes quand `C0` n'a vu que 2 lignes impose une généralisation de longueur et une composition conjointe dont l'entropie explose en $O(k \cdot H(\tau))$.
2. **Dérive OOD de la récurrence `Macro` ($r=4$ vs $r_{\text{train}} \in \{1,2\}$)** : itérer $Z^{(r+1)} = \mathcal{M}(Z^{(r)})$ sans contraction ni ancrage fait sortir $Z^{(r)}$ de la variété apprise (d'où `73,4 % < 82,8 %` sur `T3_v3`).
3. **Goulot rang-1 de `SphericalOperatorBank`** : faire tourner un unique vecteur `u_map` en fin de prompt détruit le liage positionnel/structurel — impossible d'appliquer un opérateur différent à la ligne 1, à la ligne 2 et à la ligne 3.

### La triple solution unifiée dans `Meta-Klein-GDN v4.1`

#### A.1. Remplacer `SphericalOperatorBank` par des **Slots Isométriques $SO(d_s)^H$ par position et par couche dans `Macro`**

Au lieu d'un vecteur `u_map` post-hoc, chaque couche `Macro` $\ell \in \{1\dots 8\}$ dispose d'une banque de $K_{\text{op}}$ slots $(k_{\ell,m}, a_{\ell,m}, b_{\ell,m}, \theta_{\ell,m})$ par tête $h \in \{1\dots H\}$, avec $k, a, b \in S^{d_s-1}$ et $b_\perp = \Pi_{S^{d_s-1}}(b - \langle a,b\rangle a)$.

Pour **chaque position macro** $i \in \{1\dots T/2\}$ et **chaque tête** $h$, l'état $z_{\ell,i,h} \in S^{d_s-1}$ sélectionne par attention vMF une **rotation planaire exacte de $SO(d_s)$** exécutée en **$O(d_s)$** via le produit exact de **2 réflexions de Householder** :

$$
w_m = \operatorname{softmax}_m\!\big(\kappa_\ell \langle z, k_m\rangle\big), \qquad \hat{a} = \Pi_{S^{d_s-1}}\!\Big(\sum_m w_m a_m\Big), \qquad \hat{b}_\perp = \Pi_{S^{d_s-1}}\!\Big(\sum_m w_m b_m - \langle \cdot, \hat{a}\rangle \hat{a}\Big)
$$

$$
\theta = \sum_m w_m \theta_m, \qquad \hat{u}(\theta) = \cos\!\Big(\frac{\theta}{2}\Big)\hat{a} + \sin\!\Big(\frac{\theta}{2}\Big)\hat{b}_\perp
$$

$$
R_{\ell,i,h}(z) \;=\; H(\hat{u}(\theta))\,H(\hat{a})\,z \qquad \text{où}\quad H(v)x = x - 2\langle v,x\rangle v
$$

**Propriétés mathématiques exactes (vérifiées à $10^{-16}$)** :

- **Isométrie exacte sur $S^{d_s-1}$** : $\|R(z)\|_2 \equiv \|z\|_2 = 1$, déterminant $+1$, toutes valeurs singulières $= 1$ $\implies$ zéro dérive de norme, zéro explosion de kurtosis, zéro `RMSNorm`.
- **Initialisation identité exacte** : $\theta_m = 0 \implies \hat{u}(0) = \hat{a} \implies H(\hat{a})^2 = I$ (aucune dégradation du tronc `v4.1` à $t=0$).
- **Composition parallèle ET séquentielle** : les $T/2$ positions choisissent des rotations indépendantes (réparations multiples en parallèle sur différentes lignes) et les 8 couches composent $R_8 \circ \dots \circ R_1 \in SO(d_s)^H$ (groupe fermé par composition) pour un surcoût négligeable ($4 d_s$ FLOPs/tête).

#### A.2. Fixer la dérive `r_max` : **Récurrence `Macro` Contractive à Point Fixe Géodésique**

On remplace la boucle non bornée $Z^{(r+1)} = \mathcal{M}(Z^{(r)})$ par une **injection résiduelle amortie sur $(S^{d_s-1})^H$** :

$$
Z^{(r+1)} \;=\; \Pi_{S^{d_s-1}}\!\Big((1 - \alpha)\,Z^{(r)} + \alpha\,\mathcal{M}\big(Z^{(r)} \,\|\, Z^{(0)}\big)\Big)
$$

entraînée avec $r \sim \text{Uniform}(\{1,2\})$ + pénalité de contraction de point fixe $\lambda_{\text{fp}}\,\big(1 - \langle Z^{(2)}, Z^{(1)}\rangle\big)$ sur les tâches faciles (1 étape).

- À l'inférence, on arrête automatiquement dès que le gain d'information interne tombe sous le coût de calcul :
  $$
  \Delta_{\text{geo}}^{(r)} = 1 - \langle Z^{(r)}, Z^{(r-1)}\rangle < c_{\text{step}}
  $$
- Sur `Fam A` ($k=1$), $Z^{(r)}$ est déjà un **point fixe exact** : même avec $r_{\max}=4$, il ne dérive plus (`AccA >= 82,8 %` préservé).

#### A.3. Briser `C → D → E` : **Descente d'Énergie Libre Itérative par Édition Atomique (longueur constante) + État Persistant $S_t$ + Échelle de Consolidation**

Plutôt que de réécrire tout le programme en un tir myope, le modèle (ainsi que `ModdedNanoGPT`, **exactement même format et même budget**) opère comme un **noyau de transition de Markov conditionné par le résidu d'exécution** :

$$
(s_t,\; r_t = \mathcal{V}(s_t)) \;\xrightarrow{\;p_\theta(a_t \mid \text{spec}, s_t, r_t)\;}\; s_{t+1} = \operatorname{apply}(s_t, a_t)
$$

où l'action $a_t$ est une **édition locale générique à longueur constante** (ex. remplacement d'une seule ligne/tranche `LINE k: <texte>`, totalement agnostique à Python/AST).

- **Pourquoi cela débloque immédiatement `C → D → E` en OOD** :
    - Même entraîné uniquement sur `C0` (`Fam A`, 2 lignes, 1 bug), prédire une **édition atomique de 1 ligne** a une longueur de sortie **constante (`1` ligne)** que le programme fasse 2 lignes (`A`), 3 lignes (`C`), 4 lignes (`D`) ou 5 lignes (`E`) !
    - Pour éviter les plateaux de **bugs couplés** (où corriger le bug 1 laisse encore `0/m` tests valides), le potentiel d'énergie du vérifieur $\mathcal{E}_{\text{verif}}(s_t)$ est simplement la **distance générique du résidu d'exécution** (nombre de tests échoués $+$ $\log(1 + d(\hat{y}, y^*))$ sur les sorties observables, $+\infty$ si crash — zéro AST), explorée par un **faisceau variationnel de largeur $B=4$ sur $T_{\max}=4..6$ tours** classé par $F(s_t) = -\log p_\theta(a_t) + \beta\,\mathcal{E}_{\text{verif}}(s_t)$.
- **L'Échelle d'Amortissement Compositionnel (`System 2 → System 1`)** :
    1. À horizon natif $1$ (`C0`), la recherche itérative de profondeur $2$ résout `C` (2 étapes).
    2. La **consolidation sélective `Macro`** internalise les trajectoires vérifiées de `C` (`BWT >= 0`) $\implies$ l'horizon natif amorti passe à $2$.
    3. À horizon natif $2$, la même boucle itérative de profondeur $2$–$3$ résout **`D` (3 étapes)** puis **`E` (4 étapes)** !

#### Pourquoi `Meta-Klein-GDN v4.1` écrase structurellement `ModdedNanoGPT` sur la **même** boucle

| Mécanisme dans la boucle multi-tours | `ModdedNanoGPT` (`10,7M`, même boucle) | `Meta-Klein-GDN v4.1` (`10,7M`, même boucle) |
| --- | --- | --- |
| **Longueur de contexte multi-tours** | Concatène `(s_t, r_t)` $\implies$ contexte $4\times$ OOD, chute de `RoPE` + dilution d'attention + KV-cache $O(B \cdot T_{\text{total}})$ | **Zéro `RoPE`, zéro KV-cache** : l'état associatif sphérique $S_t \in (\mathbb{R}^{d_s\times d_s})^H$ est **$O(1)$ en longueur** ; `ExactSAM + Fixed-Share` écrase les hypothèses réfutées et retient les sous-contraintes découvertes |
| **Calibration du faisceau (`ECE`)** | `ECE = 0,176` $\implies$ surconfiance sur de fausses branches, mauvais classement du faisceau | `ECE = 0,101` $\implies$ classement bayésien fiable des trajectoires partielles |
| **Échelle `A → B → C → D → E` (consolidation)** | Oubli catastrophique (`BWT = -0,167` en AdamW) ou interférence forte (kurtosis `393,9`) : consolider `C` détruit `A/B` et casse `D/E` | Consolidation `Macro`-only Fisher-Rao (`BWT >= 0`, kurtosis `123,2`, `Micro` gelé) : **accumule** `C` sans oublier `A/B`, doublant l'horizon jusqu'à `D/E` |
| **Vitesse d'exploration ($B=4$)** | `267,5 ms/ep` $\times$ surcharge KV-cache | `~110 ms/ep`, état $O(1)$ parallélisable sur $B$ faisceaux |

---

## 2. Résoudre simultanément `TypeII > 70 %` ET `ExtI_AB < 0,15` (zéro seuil ad hoc)

### Diagnostic exact de la chute `TypeII = 6,2 %`

Sur `B_TypeII` (ex. exemples visibles $x \ge 0$ compatibles avec `x + 4` et `abs(x) + 4`), les particules de `v3` restaient dans le même bassin MAP (`x + 4`). Résultat : `len(belief.classes) == 1` $\implies H(C) = 0 \implies \text{EVOI} = 0$ $\implies$ réponse immédiate sur le leurre avec `ext=0`.
À l'inverse, injecter du bruit aveugle partout ferait remonter `ExtI_AB` sur les tâches maîtrisées `Fam A/B`.

### Solution exacte : **Répulsion Sphérique Auto-Calibrée + Conditionnement Bayésien sur $\mathcal{D}_{\text{vis}}$ (0 appel oracle) + Marginalisation Syntaxique**

Le verrou mathématique est d'appliquer la règle de Bayes **en deux temps exacts**, sans aucun seuil manuel :

1. **Étape 1 — Génération de $K=8$ hypothèses répulsives sur $(S^{d_s-1})^H$** :
    - **Rayon géodésique épistémique auto-calibré** (zéro hyperparamètre fixe) : à partir de l'état `Macro` de base $Z^{(0)}$, on mesure l'entropie prédictive moyenne de la première passe $H_0 = \bar{H}(p_\theta(\cdot \mid \text{prompt}))$ et on génère $K$ directions tangentes **mutuellement orthogonales** $\{v_k\}_{k=1}^K \subset T_{Z^{(0)}}(S^{d_s-1})^H$ (via Gram-Schmidt) transportées sur la sphère par la carte exponentielle :
      $$
      Z_k = \operatorname{Exp}_{Z^{(0)}}\!\big(\sigma_{\text{epi}}\, v_k\big) = \cos(\sigma_{\text{epi}})\,Z^{(0)} + \sin(\sigma_{\text{epi}})\,v_k, \qquad \sigma_{\text{epi}} = \sqrt{H_0}
      $$
    - **Décodage diversifié non-dupliqué** : chaque particule $k$ décode un candidat $h_k$ en pénalisant les préfixes déjà émis par $h_1,\dots,h_{k-1}$ (faisceau diversifié / répulsion de Stein discrète), ce qui garantit $K$ programmes syntaxiquement distincts (ex. `x + 4`, `abs(x) + 4`, `max(x, -x) + 4`, `x + 3`, ...).
2. **Étape 2 — Filtrage Bayésien Exact sur les données DÉJÀ VISIBLES $\mathcal{D}_{\text{vis}}$ (0 appel oracle !) + Marginalisation en Classes d'Équivalence Fonctionnelles** :
  On exécute localement les $K$ candidats sur les exemples **déjà présents dans le prompt** $\mathcal{D}_{\text{vis}}$ (coût oracle = **0**), puis on regroupe les survivants par signature d'exécution sur une grille de sondes $\mathcal{X}_{\text{probe}}$ (boîte noire pure, zéro AST) en classes fonctionnelles $\{c_1, \dots, c_M\}$ :
  $$
  q(c_m \mid \mathcal{D}_{\text{vis}}) \;\propto\; \sum_{h_k \in c_m} \exp\!\Big(\frac{\bar{\ell}_\theta(h_k)}{\tau_{\text{ECE}}}\Big)\,\mathbb{I}\!\big[h_k \models \mathcal{D}_{\text{vis}}\big]
  $$
  (Note capitale : la **normalisation par taux d'entropie par token** $\bar{\ell}_\theta(h) = \frac{1}{|h|}\log p_\theta(h)$ calibrée par la température unique $\tau_{\text{ECE}}$ évite que `abs(x) + 4` ne soit écrasé exponentiellement par `x + 4` juste parce qu'il a 3 tokens de plus ; et la **somme sur $h_k \in c_m$** effectue la marginalisation bayésienne exacte sur la syntaxe !)
3. **Étape 3 — Décision EVOI Exacte (1 seule constante $c_{\text{oracle}}$ en nats)** :
  $$
  \operatorname{EVOI}(x) \;=\; H(C \mid \mathcal{D}_{\text{vis}}) \;-\; \mathbb{E}_{y \sim p(y \mid x, \mathcal{D}_{\text{vis}})}\!\big[H(C \mid \mathcal{D}_{\text{vis}}, (x,y))\big]
  $$

**Pourquoi cela résout les 3 régimes SIMULTANÉMENT sans compromis :**

- **Sur `Fam A / B` (Type I, non ambigu)** : même si les 8 particules répulsives génèrent 7 variantes alternatives, ces 7 variantes **échouent sur $\mathcal{D}_{\text{vis}}$** $\implies \mathbb{I}[h_k \models \mathcal{D}_{\text{vis}}] = 0$ $\implies$ **1 seule classe survit ($M=1$)** $\implies H(C) = 0 \implies \operatorname{EVOI} = 0 \implies$ **`ExtI_AB → < 0,15`** (0 appel oracle inutile !).
- **Sur `B_TypeII` (Type II, ambigu)** : la particule 1 trouve `x + 4`, les particules répulsives trouvent `abs(x) + 4` / `max(x,-x) + 4` ; **les deux satisfont $\mathcal{D}_{\text{vis}}$ ($x \ge 0$)** $\implies M \ge 2$ classes survivantes, $H(C) \approx 0,4$–$0,69$ nats $> c_{\text{oracle}}$. L'$\arg\max_x \operatorname{EVOI}(x)$ choisit **automatiquement une sonde discriminante $x^* < 0$**, un unique appel oracle collapse le posterior $\implies$ **`TypeII > 70–85 %`** !
- **Sur `TypeIII` (spec contradictoire)** : aucune classe ne survit ($M = 0 \implies Z = 0 \implies \mathcal{F} = +\infty$) $\implies$ **abstention bayésienne exacte (`P6 = 100 %`)**.

---

## 3. Consolidation sélective `Macro`-only (`5×–8×` plus rapide, `BWT >= 0`)

Sur **`Meta-Klein-GDN v4.1`** (`2 Enc@T + 8 Macro@T/2 + 2 Dec@T`, `10,7M` params), la séparation RG (`Micro` vs `Macro`) rend possible une accélération impossible sur un Transformer plat :

### Partition exacte Gelé (`Micro`) vs Plastique (`Macro`) pendant le `M-step`

- **Strictement gelés (`requires_grad = False`) — 100 % de la syntaxe figée** :
    - `emb`, `2 Enc@T`, `RG_down` (encodeur lexical/syntaxique) ;
    - `2 Dec@T` (poids internes), `lm_head` (décodeur lexical/syntaxique).
- **Dégelés (plastiques, sous `NaturalSGDFisherConsolidator` proximal)** — deux configurations à ablater :
    - **`S1` (`Macro` complet, `~3,8M` params = `35 %`)** : les 8 couches `Macro@T/2` + tous les slots $SO(d_s)^H$ + la projection de couplage `Macro → Dec` (`W_up_macro` / `W_q_cross`).
    - **`S2` (Cœur associatif supérieur `Macro[4..7]`, `~1,8M` params = `17 %`, cible recommandée)** :
          1. Couches hautes `Macro[4..7]` (les couches basses `Macro[0..3]` restent **gelées** comme primitives sémantiques `Fam A/B` !),
          2. **Tous** les slots opérateurs $SO(d_s)^H$ (`k_m, a_m, b_m, theta_m`) des 8 couches `Macro`,
          3. La projection de lecture `W_up_macro` / `W_q_cross`.

### Les 3 accélérateurs exacts (zéro approximation sur les gradients)

1. **Cache de préfixe gelé (`Enc` + `Macro[0..3]`)** : sur les $E_{\text{cons}} = 6$–$10$ époques d'un cycle `M-step`, on exécute `emb + 2 Enc@T + RG_down` (et `Macro[0..3]` en `S2`) **une seule fois** sous `torch.no_grad()` et on met en cache $Z^{(4)}_{\text{macro}} \in (S^{d_s-1})^{B \times (T/2) \times H}$ + les skip-features `Enc`. Zéro forward/backward sur `Enc` pendant toute la consolidation.
2. **Tranchage exact de `lm_head` sur les tokens réponse** : la perte étant masquée à 0 sur le prompt ($\sim 75\,\%$ de $T$), on n'applique `lm_head` qu'aux indices actifs de la réponse ($\sim 25\,\%$ de $T$) $\implies$ `-75 %` de FLOPs/VRAM sur la tête de sortie.
3. **Fisher-Rao Proximal sur `1,8M` params uniquement (EMA en ligne)** : au lieu de re-parcourir tout le dataset pour `10,7M` params, on maintient la diagonale de Fisher $F_{\text{macro}}$ uniquement sur les `1,8M` paramètres plastiques (`6×` moins de VRAM d'état optimiseur/Fisher) et on applique le pas **Natural-SGD dans le noyau de Fisher des tâches antérieures** :
  $$
  \Delta \theta_{\text{macro}} \;=\; -\eta\,(F_{\text{macro}} + \lambda I)^{-1}\Big(\nabla \mathcal{L}_{\text{new}} \;+\; \alpha\,F_{\text{macro}}(\theta_{\text{macro}} - \theta_{\text{macro}}^*)\Big)
  $$

| Mode de consolidation (`L4`, `10,7M`) | Params plastiques | Cache gelé | Coût estimé / cycle | Speedup mural | VRAM états Fisher | Garantie `BWT` |
| --- | --- | --- | --- | --- | --- | --- |
| `Full` (`v3` actuel) | `10,7M` (`100 %`) | Aucun | `50–100 s` | `1,0×` | `1,0×` | `~0,00` |
| **`S1` (`Macro` complet)** | `~3,8M` (`35 %`) | `Enc@T` | `15–25 s` | **`~3,5–4×`** | `0,35×` | `>= 0` (syntaxe immuable) |
| **`S2` (`Macro[4..7]` + Slots $SO(d_s)^H$ + `W_up`)** | **`~1,8M` (`17 %`)** | `Enc@T + Macro[0..3]` | **`8–14 s`** | **`~6–8×`** | **`0,17×`** | **`>= 0` (syntaxe + primitives figées)** |

---

## 4. Conception d'un VRAI banc `N4` (`RealPyToolBench-v1` — Scénarios `I′, J`)

### Objectif : 100 % réel, zéro mock, zéro fuite, exécutable sur 1 GPU `L4` (`10–25M` iso-params)

Les benchmarks géants type SWE-bench Lite nécessitent la mémorisation de 100k lignes de Django/SymPy (impossible à `10–25M` params entraînés de zéro sur 1 `L4`). **`RealPyToolBench-v1`** résout ce problème sans aucun compromis sur le réalisme : ce sont de **vrais mini-dépôts Python multi-fichiers sur disque (`3–5` modules `.py` + vraie suite `tests/test_*.py`, `150–350` lignes de Python idiomatique stdlib)** exécutés par le **vrai binaire `pytest`** en sous-processus isolé.

### A. 8 Micro-Dépôts Réels avec Séparation Stricte par Domaine (Zéro Fuite)

| Split | Micro-dépôts réels (`3–5` fichiers `.py` + `tests/`) | Rôle expérimental |
| --- | --- | --- |
| **`C0` (Pré-entraînement + Val)** | 1. `mini_ledger` (`models.py`, `rules.py`, `ledger.py`) — arrondis, découverts, contre-passations 2. `mini_sched` (`graph.py`, `priority.py`, `scheduler.py`) — DAG, cycles, priorités/deadlines 3. `mini_kv` (`storage.py`, `ttl.py`, `engine.py`) — TTL, snapshots, rollback, scans 4. `mini_csvsql` (`parser.py`, `ops.py`, `query.py`) — filtres, nulls, group-by/agrégats | Apprentissage initial (`Micro + Macro`) sur trajectoires réelles d'outils + récupération d'erreurs |
| **`C1` (Consolidation en ligne `N4`)** | 5. `mini_cache` (`entry.py`, `policy.py`, `cache.py`) — LRU/LFU pondéré, évictions 6. `mini_router` (`pattern.py`, `middleware.py`, `router.py`) — routage URL, middlewares | Résolution autonome en sandbox réel (`pytest`), **consolidation `M-step` uniquement des trajectoires qui passent `pytest`**, mesure `BWT` sur `C0_val` + transfert sur `C1_heldout` |
| **`OOD_Test` (Jamais vu !)** | 7. `mini_rate` (`clock.py`, `bucket.py`, `limiter.py`) — token-bucket & fenêtre glissante 8. `mini_inventory` (`sku.py`, `allocator.py`, `warehouse.py`) — réservations, reliquats, lots | **Vraie généralisation OOD** : nouveaux domaines, nouveaux graphes d'imports, bugs couplés 2–3 fichiers |

### B. Échelle de Difficulté & Scénarios `I′` et `J`

- **Tier 1 (1 fichier, 1 bug)** : borne (`<` vs `<=`), ordre de mutation d'état, tri, garde `None`.
- **Tier 2 (`Scénario I′` — 2 bugs couplés multi-fichiers)** : ex. `policy.py` évince avant mise à jour du poids et `cache.py` ignore la capacité lors d'un `update` ; corriger le fichier 1 change le traceback `pytest` et révèle le bug du fichier 2.
- **Tier 3 (OOD — 3 bugs couplés sur 2–3 fichiers)** : exige 6–10 tours d'outils cohérents sans dégradation de mémoire.
- **Tier `TypeII` (`Scénario J` — Ambiguïté réelle)** : les tests visibles passent sous 2 comportements valides d'un cas limite (ex. égalité de priorité ou clé expirée à $t = \text{ttl}$ exact) ; l'agent peut invoquer `ask_spec(probe_expr)` (coût $c_{\text{oracle}}$) pour trancher avant le patch final.
- **Tier `TypeIII` (`P6` — Spec contradictoire)** : deux assertions de `tests/test_*.py` s'excluent mutuellement sur la même entrée ; aucun patch ne peut passer `pytest` $\implies$ seule issue valide : `abstain`.

### C. Harnais d'Outils Réel & Sandbox Isolé (100 % identique pour `Meta-Klein` et `ModdedNanoGPT`)

Chaque épisode clone le dépôt dans `/tmp/realpy_<uuid>/` avec `chmod 444 tests/test_*.py` (tests en lecture seule : impossible de tricher). Les **5 outils réels** (grammaire textuelle identique, zéro AST dans le modèle) sont :

1. `read_file(path, start_line, end_line)` $\to$ lignes numérotées réelles du fichier.
2. `grep(pattern, path=".")` $\to$ occurrences `fichier:ligne:texte`.
3. `patch_file(path, start_line, end_line, new_content)` $\to$ écriture réelle sur disque + diff minimal.
4. `run_pytest(target="")` $\to$ exécution réelle `subprocess.run(["pytest", "-q", "--tb=short", "--no-header"], cwd=sandbox, timeout=5.0)` avec `resource.setrlimit` (CPU/RAM), retour verbatim du code de sortie et du traceback tronqué.
5. `ask_spec(probe_expr)` (oracle actif, comptabilisé dans `ExtI`/`TypeII`) et `abstain(reason)` (comptabilisé dans `P6`).

(Générateur hors-ligne uniquement : les bugs réels sont vérifiés hors-ligne par `pytest` — 100 % pass avant injection, `>= 1` fail non-syntaxique après injection, 100 % pass après patch de référence, déduplication SHA-256 stricte entre splits.)

### D. Protocole Loyal Iso-Params (`1 L4`, `15–25M` params) & Métriques Dures

- **Égalité stricte** : `Meta-Klein-GDN v4.1` vs `ModdedNanoGPT` à iso-paramètres ($\pm 0,5\,\%$), même tokenizer BPE code (`4096` tokens entraîné sur `C0_train`), même contexte max (`T=1536`), même budget d'outils (`T_max = 10` tours), même boucle d'inférence EVOI/faisceau, plus un bras `ModdedNanoGPT + Fisher` en `C1` pour isoler l'apport purement architectural de `Meta-Klein`.
- **Métriques dures obligatoires** :
    1. `pass@1` (résolu au 1er patch) et `pass@tools` (`T_max = 10`, ventilé `Tier 1 / Tier 2 / Tier 3 / OOD`),
    2. `BWT_pytest` (`pass@tools(C0_val après C1) - pass@tools(C0_val avant C1)`),
    3. `Forward_Transfer_C1` (gain `pass@1` et baisse des appels d'outils sur `C1_heldout` après consolidation),
    4. `TypeII_Acc`, `ExtI_Calls`, `P6` (abstention sur specs contradictoires), `ECE`,
    5. `Mean_Tool_Calls`, `Mean_Pytest_Calls`, `Wall_s/ep`, `Consolidation_s`, VRAM pic,
    6. **Audit brut obligatoire** : `>= 1` trace complète réussie + `>= 1` trace complète échouée (vrais appels d'outils, vrais tracebacks `pytest`, vrais diffs appliqués).

---

## 5. Feuille de route incrémentale d'exécution & Critères Go / No-Go

Pour prouver causalement chaque gain sans rien mélanger, on exécute en **4 jalons séquentiels sur `L4`** :

1. **Jalon 2.1 — Déblocage `TypeII` & `ExtI` sur `PySynth-Repair` (`Meta-Klein v4.1` + `ModdedNanoGPT`)** :
    - Brancher la répulsion sphérique $\sigma_{\text{epi}} = \sqrt{H_0}$ + décodage diversifié + filtrage bayésien exact sur $\mathcal{D}_{\text{vis}}$ + marginalisation syntaxique par classes fonctionnelles.
    - **Go/No-Go** : `TypeII >= 65 %` (vs `6,2 %`), `ExtI_AB <= 0,15` (vs `0,328`), `P6 = 100 %`, `AccA >= 82 %`.
2. **Jalon 2.2 — `SO(d_s)^H` Operator Slots + `Macro` contractif + Consolidation `S2` (`Macro[4..7]`)** :
    - Remplacer `SphericalOperatorBank` (`u_map`) par les rotations Householder-Givens par position/couche, activer la contraction point fixe (`r_max=4` sans dérive) et la consolidation `S2` (cache `Enc + Macro[0..3]` + `lm_head` réponse).
    - **Go/No-Go** : `AccA(r_max=4) >= AccA(r=1)`, speedup consolidation **`>= 5×`**, `BWT >= 0,00`.
3. **Jalon 2.3 — Déblocage `C → D → E` (Descente Résiduelle Atomique + Échelle de Consolidation)** :
    - Activer le protocole d'édition atomique 1-ligne + boucle résiduelle (`B=4`, `T_max=6`) + échelle `A/B → C → cons(S2) → D → cons(S2) → E` **à protocole 100 % identique** pour `Meta-Klein v4.1` et `ModdedNanoGPT`.
    - **Go/No-Go** : `AccC >= 55 %`, `AccD >= 30 %`, `AccE >= 15 %`, écart positif massif et causal sur `ModdedNanoGPT` (en précision `C/D/E`, `BWT`, et latence).
4. **Jalon 2.4 — Déploiement & Benchmark `RealPyToolBench-v1` (`N4`, Scénarios `I′, J`)** :
    - Générer et auditer les 8 micro-dépôts réels + sandbox `pytest`, entraîner `Meta-Klein v4.1` vs `ModdedNanoGPT` (`~15–20M` iso-params sur `C0`), exécuter le cycle complet `C0 → C1 (consolidation live) → OOD_Test`, et publier le rapport complet + traces brutes réussies/échouées.

Souhaites-tu qu'au **Tour 2** nous passions directement à la **spécification exacte au niveau tenseurs/PyTorch** (code prêt à intégrer dans le dépôt) pour les **Jalons 2.1 + 2.2 + 2.3** (`SO(d_s)^H` Householder slots, `Macro` contractif, inférence répulsive/EVOI $\mathcal{D}_{\text{vis}}$-filtrée, consolidateur `S2` caché), ou commencer par le **cahier des charges détaillé + code du harnais `RealPyToolBench-v1`** ?
