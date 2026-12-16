# MODEL — spécification mathématique du modèle recherché

Ce document décrit **ce qu'est** le modèle recherché : ses objets, ses axiomes, ses propriétés exigées et les bornes qui s'imposent à lui. Il ne dit **ni comment** l'implémenter, ni comment on le teste, ni ce qui a été mesuré.

Le reste vit ailleurs :
- les bancs, les scénarios et les seuils : `ROADMAP.md` ;
- le code et les chiffres : `ARCHITECTURE.md` ;
- les lois candidates déjà essayées : le journal de recherche.

Statut de chaque énoncé : *axiome* (choix normatif), *prouvé* (théorème cité), *postulé* (hypothèse de modélisation) ou *ouvert*.

---

## 0. Axiomes — contraintes dures et préférences

Le but central est une **intelligence générale (AGI) proche du fonctionnement humain — unifiant langage, action (physique et outillée) et perception multimodale — avec le minimum de données et de matériel possible**, sans sur-ajustement ni modules cloisonnés. Les **contraintes dures** définissent la classe des modèles admissibles : un modèle qui en viole une est disqualifié. Les **préférences** classent les modèles admissibles : ne pas satisfaire une préférence ne disqualifie jamais.

### Contraintes dures

- **D1 — Efficacité en données.** Le modèle atteint les propriétés §4 avec un volume d'expérience de l'**ordre de grandeur humain**, très inférieur à celui d'un LLM ou d'un agent RL massif. Il exploite la structure, les symétries et la causalité plutôt que la redondance. *(axiome)*
- **D2 — Efficacité de calcul et de matériel.** L'apprentissage et l'inférence tiennent sur du matériel modeste, sans grappe de calcul ni entraînement massif. *(axiome)*
- **D3 — Zéro connaissance métier ou linguistique écrite à la main.** Aucune composante ne dépend de règles linguistiques, d'heuristiques de domaine ou de parseurs métier écrits à la main. Les seuls a priori sont mathématiques et physiques généraux (symétries, causalité, parcimonie, conservation, compression). *(axiome)*
- **D4 — Système dynamique multi-échelles homogène et passage à l'échelle uniforme.** La même loi d'apprentissage et d'inférence opère de façon couplée à plusieurs échelles de temps et d'abstraction (perception, mémoire de travail, dynamique physique continue ou discrète, concepts/programmes, boucle action–observation), pour toutes les modalités et tâches, sans empilement de modules ad hoc ni cascade rigide sans rétroaction. Les représentations internes sont **distribuées, continues et non linéaires** (afin de généraliser géométriquement entre observations proches et reformulations). La capacité passe à l'échelle **uniformément** à partir d'un paramètre d'échelle (nombre d'unités / largeur / profondeur, sans jamais ajouter de nouveaux types de modules), à complexité maîtrisée (pas de goulot global en $O(D^3)$). *(axiome — révisé le 2026-12-16)*
- **D5 — Incertitude probabiliste calibrée.** Toute croyance sur l'état latent pertinent, toute prédiction utile et toute décision repose sur des distributions de probabilité normalisées (sommant à 1), sans imposer la reconstruction générative du bruit exogène brut en entrée. *(axiome — révisé le 2026-12-10)*

### Préférences, par ordre d'importance

- **R1 — Formalisable, analytique et explicable.** À capacité égale, sont privilégiés les solutions analytiques, le comptage, l'inférence bayésienne, la recherche et la compression — souvent plus sobres et explicables. Les composantes apprises par gradient (réseaux de neurones, encodeurs continus) ne sont pas exclues : elles sont admises dès qu'elles surpassent l'analytique (ex. perception brute ou variétés physiques fortement non linéaires), en restant sobres et circonscrites. *(axiome — révisé le 2026-12-10)*
- **R2 — Apprentissage continu sans oubli catastrophique.** Chaque expérience met à jour le modèle de façon incrémentale : un fait ou une loi saillante s'acquiert en peu d'exemples sans effacer les acquis précédents, tandis que le bruit non pertinent peut être compressé ou oublié. *(axiome — révisé le 2026-12-10)*

## 1. Notations

| Symbole | Définition |
|---|---|
| $\mathcal{X}, x_t, h_t$ | espace d'observation (continu $\mathbb{R}^d$, discret/octets $\Sigma^*$, champs 2D/signaux), observation courante, historique |
| $s_t, f, \eta_t$ | état dynamique latent (continu, discret ou hybride), invariants/identités conservés, bruit/nuisance exogène |
| $\mathcal{I}, \mathcal{F}, \mathcal{G}, \mathcal{O}$ | idées/concepts, formes/styles, intentions/buts, opérateurs compositionnels $o : \mathcal{I}^k \to \mathcal{I}$ |
| $\mathcal{A}, a_t, a_\varnothing$ | espace des actions (contrôle continu, commandes/outils, réponses, questions de clarification $a_{\text{ask}}$ et abstention $a_\varnothing$) |
| $U(\tau, g)$ | utilité d'une trajectoire $\tau$ relativement au but/intention $g$ (continue ou discrète, coûts d'action inclus) |
| $\mathrm{IG}(a \mid h)$ | gain d'information espéré sur $(M, s, g)$ en exécutant $a$ : $\mathbb{E}_o[\mathrm{KL}(P(M, s, g \mid h, a, o) \parallel P(M, s, g \mid h))]$ |
| $L(\cdot)$ | longueur de description en bits (ou énergie libre variationnelle) |

## 2. Modèle génératif postulé du monde et des interactions

Un environnement (physique, logiciel, ou interactionnel) est produit par un système dynamique partiellement observable :

  $f \sim P(f), \quad s_{t+1} \sim P(\cdot \mid f, s_t, a_t), \quad \eta_{t+1} \sim P_0(\cdot \mid \eta_t), \quad x_t \sim P(\cdot \mid f, s_t, \eta_t)$

*(postulé — révisé le 2026-12-10)*

- **Dynamique physique et causale non linéaire.** L'évolution $P(s_{t+1} \mid f, s_t, a_t)$ couvre à la fois les dynamiques physiques continues non linéaires (équations différentielles $\dot{s} = F(s, a)$, interactions multi-corps, lois de conservation éventuellement courbes, contrôle continu), les systèmes discrets/hybrides (programmes, états logiques, seuils) et les ruptures de régime locales (`B7`). *(postulé)*
- **Invariance et filtrage du bruit.** Les invariants $f$ (identités d'objets, grandeurs conservées, constantes de contexte) restent stables sous les transitions ordinaires ; la nuisance exogène $\eta_t$ évolue indépendamment de l'action et n'a pas à être reconstruite. *(postulé)*
- **Cas particulier des interactions symboliques et langagières.** Un énoncé se factorise en intention $g \sim P(g \mid h)$, idée et forme $(i, f_{\text{form}}) \sim P(\cdot \mid g, h)$, réalisation factorisée $R(i, f_{\text{form}}) = W_{f_{\text{form}}}(C(i))$ et canal de bruit $N(x \mid x')$. Une idée est la classe d'équivalence des réalisations invariante sous changement de forme et sous bruit ; pour tout opérateur $o \in \mathcal{O}$, $o(i_1, \dots, i_k)$ se réalise sous toute forme, y compris inédite. *(postulé)*

## 3. La loi recherchée

Le modèle unifie **modélisation prédictive parcimonieuse du monde** et **décision séquentielle sous incertitude**. La forme exacte de la fonctionnelle reste *ouverte* (évidence bayésienne / MDL différentielle, énergie libre variationnelle ou prédiction en espace latent non reconstructive), pourvu qu'elle satisfasse `D1–D5` sans gaspiller de capacité à prédire le bruit exogène $\eta_t$. *(postulé ; ouvert pour la loi complète)*

- **Apprentissage.** Sélectionner ou mettre à jour un modèle $M$ (et une représentation latente $(f, s_t)$) qui minimise la complexité du modèle plus l'erreur prédictive sur les dynamiques pertinentes et contrôlables :
  - Structures **causales factorisées** (chaque action ou interaction n'affecte qu'un sous-ensemble local de variables),
  - **Dynamiques non linéaires** continues, discrètes ou hybrides multi-pas (sans hypothèse de linéarité du capteur ni de la transition),
  - **Variables latentes créées sur surprise** et **prior non-stationnaire local** (`B7` : réparation locale d'une loi rompue sans oublier les lois intactes). *(postulé)*
- **Inférence.** Le modèle maintient une croyance calibrée $P_M(f, s_t, g \mid h_t)$ inversant le modèle génératif §2 sous observabilité partielle. *(postulé)*
- **Décision.** À chaque pas, l'agent choisit une action $a \in \mathcal{A}$ (contrôle physique, outil, réponse, clarification $a_{\text{ask}}$ ou abstention $a_\varnothing$) maximisant l'utilité espérée en boucle fermée (Von Neumann–Morgenstern) plus la valeur d'information :

    $a^* = \arg\max_{a \in \mathcal{A}} \big[ \mathbb{E}_{M, g, \tau \mid h, a}\,[U(\tau, g)] + \lambda \cdot \mathrm{IG}(a \mid h) \big], \quad \lambda \ge 0$

  - L'utilité $U(\tau, g)$ couvre autant les objectifs continus (trajectoire, stabilité, énergie, coût d'action) que les buts discrets (réussite, erreur, coût d'outil ou de question).
  - L'abstention $a_\varnothing$ émerge de l'`argmax` sans seuil fixé à la main dès que l'incertitude postérieure rend l'action risquée moins utile que l'abstention (`P6`).
  - En boucle fermée, le terme $\mathrm{IG}(a \mid h)$ (ou la Valeur d'Information directe sur l'utilité future) pilote à la fois l'expérimentation sur le monde (`P10`, `P11`) et les questions de clarification sur l'intention (`P5`, `P9`), en découlant du modèle lui-même. *(postulé)*
- **Statut.** Aucune loi candidate connue ne satisfait conjointement les propriétés §4 sous `D1–D5`. *(ouvert)*

## 4. Propriétés exigées

| | Propriété | Énoncé |
|---|---|---|
| P1 | Modélisation prédictive & physique non linéaire | $M$ compresse et prédit avec précision des dynamiques non linéaires multi-pas (physique continue/hybride, lois de conservation éventuellement courbes, systèmes discrets et langage) sous `D1–D2`, sans gaspiller sa capacité sur le bruit exogène. |
| P2 | Robustesse au bruit et perturbations | L'inférence de l'état et des idées reste stable sous bruit d'observation, capteurs dégradés ou perturbations de surface (ex. fautes, omissions), sans exiger de paires propres/bruitées dédiées. |
| P3 | Séparation contenu / invariant vs forme / nuisance | Les facteurs invariants ($f$, contenu/idée) et variables ($s$, forme/style) sont identifiables séparément grâce aux variables auxiliaires observées (actions, transitions, contexte ; voir `B2`). |
| P4 | Composition et généralisation relationnelle | Les opérateurs, lois physiques et relations se composent et se transfèrent en 0-shot sur de nouveaux objets, nombres d'entités ou combinaisons jamais co-observés. |
| P5 | Intention | L'action et la réponse dépendent de $P(g \mid h)$, y compris quand l'intention $g$ est implicite ou ambiguë. |
| P6 | Ignorance calibrée et sécurité | Quand l'incertitude postérieure rend une action ou une réponse moins utile que l'abstention (ou le risque irréversible trop élevé), $M$ s'abstient ou demande clarification ; le seuil découle de $U$, jamais d'une règle ad hoc. |
| P7 | Multimodalité unifiée (langage + action + perception) | La même loi (`D4`) couple perception multimodale (vision/champs 2D, audio/parole, capteurs physiques continus), langage/dialogue et action (contrôle physique et outils), de sorte qu'une connaissance acquise dans une modalité informe les autres comme chez un humain. |
| P8 | Mémoire rapide (1-shot) et rappel sémantique | Un fait, un objet ou une loi saillante observé en 1 ou quelques exemples est immédiatement utilisable, rappelable **par le sens** (rappel associatif continu résistant aux reformulations, sans dépendre d'une correspondance littérale exacte rigide) et composable (`P4`), sans réentraînement massif. |
| P9 | Dialogue et contexte long | L'historique $h$ conditionne l'inférence et la décision sur plusieurs tours (objections, reformulations, contraintes persistantes). |
| P10 | Découverte et innovation | $M$ formule des hypothèses/lois nouvelles (absentes des données), les teste activement via la boucle action → observation (§3), et retient celles qui réduisent l'erreur prédictive future. |
| P11 | Agent outillé et contrôle | Outils logiciels (fichiers, CLI, code, recherche) et actionneurs continus sont des actions de $\mathcal{A}$ apprises et planifiées par la même loi. |
| P12 | Généralisation sur motifs/symboles inédits | La structure ou le sens d'un motif/symbole jamais vu s'infère de ses sous-parties réutilisées (racines, sous-structures, paramètres physiques partagés) avec confiance calibrée (`P6`) et robustesse au bruit (`P2`). |

Toutes ces propriétés sont *postulées* comme exigences ; leur satisfaction conjointe est *ouverte*.

## 5. Bornes qui s'imposent à toute loi candidate

- **B1 — Absence de repas gratuit.** Moyennée uniformément sur toutes les cibles, aucune généralisation hors entraînement ne bat le hasard (Wolpert, 1996). Le biais inductif est donc nécessaire. *(prouvé)*
- **B2 — Non-identifiabilité de la démêlée sans auxiliaire.** Depuis la seule marginale $p(x)$, une factorisation $(i, f)$ n'est pas identifiable (Locatello et al., 2019, arXiv:1811.12359). Elle le devient avec une variable auxiliaire observée qui module les facteurs (Hyvärinen et al., 2019, arXiv:1805.08651 ; Khemakhem et al., 2020, arXiv:1907.04809), ou avec des paires de vues partageant le contenu (von Kügelgen et al., 2021, arXiv:2106.04619). Ces résultats sont démontrés pour des modèles à latents continus et générateur inversible ; leur transfert aux structures discrètes est *postulé*. *(prouvé dans leur cadre)*
- **B3 — Oubli markovien.** Pour un prédicteur d'ordre $D$, toute contrainte placée à plus de $D$ symboles vérifie $I(x_t ; u \mid x_{t-D:t-1}) = 0$. *(prouvé)*
- **B4 — Superposition commutative.** Une représentation $\Psi(x) = \sum_t \varphi(x_t)$ est invariante par permutation, donc ne lie pas les rôles : $R(A, B)$ et $R(B, A)$ ont la même représentation. *(prouvé)*
- **B5 — Rang des automates pondérés.** Une série est réalisable par un automate pondéré de dimension $r$ si et seulement si le rang de sa matrice de Hankel est au plus $r$ (Fliess, 1974). Une imbrication non bornée est de rang infini. *(prouvé)*
- **B6 — Incalculabilité.** Le prédicteur de Solomonoff borne $\sum_t \mathrm{KL}(\mu \parallel M)$ par $K(\mu)\ln 2$, mais il est incalculable, et la recherche universelle de Levin coûte $O(2^{|p|} T(p))$. Toute loi admissible restreint donc la classe des hypothèses. *(prouvé)*
- **B7 — Inertie bayésienne des mélanges stationnaires homogènes.** Dans un mélange bayésien sur une classe $\mathcal{M}_{\mathrm{stat}}$ de modèles homogènes en temps, si le régime réel bascule de $M_1$ à $M_2$ à l'instant $t_0$ avec un écart KL moyen pré-rupture $\Delta_{\mathrm{pre}} > 0$ et un gain KL post-rupture borné par pas $\Delta_{\mathrm{post}} < \infty$, alors le délai attendu pour que $P(M_2 \mid h_t) > P(M_1 \mid h_t)$ croît en $\Omega((\Delta_{\mathrm{pre}} / \Delta_{\mathrm{post}}) \cdot t_0)$ — contre $O((\log t_0) / \Delta_{\mathrm{post}})$ en Solomonoff non contraint (qui inclut les programmes à bascule) et $O(\log(1/\alpha) / \Delta_{\mathrm{post}}) = O(1)$ en $t_0$ sous un prior de commutation locale de taux $\alpha > 0$ (ex. *Fixed-Share*, Herbster et Warmuth, 1998 ; BOCPD, Adams et MacKay, 2007). *(prouvé en prédiction séquentielle)*
