Voici la spécification mathématique et expérimentale complète (**Tour 1**) de la boucle unifiée **`Action → Vérifieur Réel → Internalisation`** sur **`Meta-Klein-GDN`**, conçue pour résister à un audit adversarial Tour 2 (zéro seuil câblé à la main, homogénéité dimensionnelle stricte en **nats**, $\le 2$ constantes sans dimension).

---

# 1. Unification Mathématique : Énergie Libre Multi-Échelle & Internalisation

## 1.1 Le Principe Variationnel Unifié (3 équations, 2 constantes sans dimension)

Toute opération du système — activer `Macro` sur un token, boucler en espace latent, exécuter un outil externe vérifiable, s'abstenir ou consolider les poids — est évaluée dans une **monnaie unique : les nats**.

Le principe ne repose que sur **2 constantes sans dimension** :

1. $\lambda_c > 0$ : le **taux de change énergie-information** (nats par unité de calcul physique normalisé $\rho$), hérité directement de `Meta-Klein-GDN`.
2. $\gamma > 1$ : le **multiplicateur de coût d'hallucination** (ratio coût d'une réponse fausse / coût d'une abstention sur problème soluble ; ex. $\gamma = 5$).
  (La température d'entropie $\tau \to 0^+$ de `Meta-Klein-GDN` est une homotopie d'optimisation pure qui s'annule exactement au temps de décision.)

Toutes les échelles physiques sont mesurées par leur **coût physique relatif objectif** $\rho(u)$ normalisé à $1$ transition `Macro` par token ($\rho(\text{Macro}) \equiv 1$, $\rho(\text{Loop}) = \text{FLOPs}_{\text{loop}}/\text{FLOPs}_{\text{macro}}$, $\rho(\text{Act}(a)) = T_{\text{wall}}(a)/T_{\text{wall}}(\text{Macro})$).

### Équation (1) — Risque Terminal de Bayes en nats (`Ans` vs `Abst`, `P6`)

Soit $H_0(x) = -\ln p_{\text{gram}}(Y \mid x) > 0$ la **longueur de description a priori MDL** (en nats) de la cible sous une grammaire formelle **figée** ($\nabla_\theta H_0(x) \equiv 0$). S'abstenir sur un problème soluble revient informationnellement à refuser de compresser ces $H_0(x)$ nats (coût $H_0(x)$) ; halluciner une réponse fausse coûte $\gamma H_0(x)$ ; répondre juste ou s'abstenir sur un problème insoluble ($Y = \bot$) coûte $0$.

Pour un état sphérique $z \in (\mathbb{S}^{d_s-1})^H$ induisant une croyance calibrée $q(\cdot \mid z)$ sur $\mathcal{Y} \cup \{\bot\}$, avec $q_{\max}(z) = \max_{y \in \mathcal{Y}} q(y \mid z)$ et $q_\bot(z) = q(\bot \mid z)$, le **risque terminal optimal d'arrêt** est :

$$
\mathcal{R}_{\text{stop}}(z) = \min\Big(\underbrace{\gamma H_0(x)\big(1 - q_{\max}(z)\big)}_{\mathcal{R}(\text{Ans}(\hat{y}))},\; \underbrace{H_0(x)\big(1 - q_\bot(z)\big)}_{\mathcal{R}(\text{Abst})}\Big) \tag{1}
$$

**Propriétés immédiates (sans aucun seuil arbitraire) :**

- **Abstention `P6` invariante d'échelle** : $H_0(x)$ se simplifie dans le duel `Ans` vs `Abst` :
  $$
  \text{Abst} \prec \text{Ans}(\hat{y}) \iff q_{\max}(z) < 1 - \frac{1}{\gamma}\big(1 - q_\bot(z)\big)
  $$
  Sur un problème insoluble ($q_\bot \to 1$), l'abstention domine pour tout $q_{\max} < 1$. Sur un problème soluble ($q_\bot = 0$), elle domine exactement si $q_{\max} < 1 - 1/\gamma$.
- **Concavité stricte par morceaux** : $\mathcal{R}_{\text{stop}}(q)$ étant le minimum de fonctionnelles affines de $q$, il est **concave et linéaire par morceaux** en $q$.

### Équation (2) — Énergie Libre Multi-Échelle (E-step interne + Action externe)

L'arbitrage entre **(a) Répondre**, **(b) Boucler en latent (`Loop`)**, **(c) Agir sur le vérifieur (`Act`)** et **(d) S'abstenir (`Abst`)** obéit au même fonctionnel $\mathcal{F}$ en deux temps variationnels exacts :

1. **Relaxation variationnelle interne (E-step : Échelles 1 `Micro→Macro` & 2 `Loop`)** :
  Étant donné le contexte vérifié $h_t$, `Meta-Klein-GDN` minimise son énergie libre interne par transitions `Macro` et boucles latentes $k = 1 \dots K_{\max}$ régies par le même routeur variationnel :
  $$
  \mathcal{F}_{\text{int}}(h_t) = \mathbb{E}_{p^{\text{macro}},\, p^{\text{loop}}}\Big[\mathcal{L}_{\text{tok/stop}}(z^{(K)}) + \lambda_c \Big(\sum_i p_i^{\text{macro}} + \rho_{\text{loop}} \sum_{k=1}^{K_{\max}} p_k^{\text{loop}}\Big) - \tau H(p)\Big] \tag{2a}
  $$
  En inférence ($\tau \to 0$), la boucle latente s'arrête exactement à l'**équilibre interne** $z_t^*$ dès que le gain marginal prédit d'une boucle ne paie plus son coût physique : $\Delta \mathcal{R}_{\text{loop}}(z_t^{(k)}) \le \lambda_c \rho_{\text{loop}}$.
  (Si le problème est purement ambigu / impossible à résoudre de tête, $\Delta \mathcal{R}_{\text{loop}} \approx 0$ stoppe immédiatement à $K=0$, sans gaspillage de boucles.)
2. **Arbitrage externe à l'équilibre interne $z_t^*$ (Échelle 3a `Act` vs `Stop`)** :
  À l'équilibre $z_t^*$, l'agent choisit la décision minimisant l'Énergie Libre attendue :
  $$
  d^* = \arg\min_{d \in \{\text{Ans}(\hat{y}),\, \text{Abst},\, \text{Act}(a)_{a \in \mathcal{A}}\}} \mathcal{F}(d \mid z_t^*) \tag{2b}
  $$
  avec $\mathcal{F}(\text{Stop} \mid z_t^*) = \mathcal{R}_{\text{stop}}(z_t^*)$ et :
  $$
  \mathcal{F}(\text{Act}(a) \mid z_t^*) = \lambda_c \rho_{\text{act}}(a) + \mathbb{E}_{o \sim q(O_a \mid z_t^*)}\big[\mathcal{R}_{\text{stop}}(z_{t+1}^*(z_t^*, a, o))\big]
  $$
  Donc une action externe $a^*$ n'est exécutée **si et seulement si** :
  $$
  \text{EVOI}(a^* \mid z_t^*) \triangleq \mathcal{R}_{\text{stop}}(z_t^*) - \mathbb{E}_{o}\big[\mathcal{R}_{\text{stop}}(z_{t+1}^*)\big] > \lambda_c \rho_{\text{act}}(a^*)
  $$

**Théorème Zéro Noisy-TV** : Par concavité de $\mathcal{R}_{\text{stop}}$, $\text{EVOI}(a) \ge 0$ toujours, et pour toute action $a_{\text{TV}}$ dont l'observation $O_{a_{\text{TV}}} \perp Y \mid z_t^*$, $q(\cdot \mid z_t^*, o) = q(\cdot \mid z_t^*)$, donc $\text{EVOI}(a_{\text{TV}}) \equiv 0 < \lambda_c \rho_{\text{act}}(a_{\text{TV}})$. Toute Noisy-TV est **strictement dominée**.

### Équation (3) — Internalisation dans les Poids (Variational M-step)

Après chaque cycle d'exploration, les trajectoires **déterministiquement vérifiées** $\mathcal{D}_{\text{ver}} = \{(x, z_{\text{post}}^*, y^*) : V(x, y^*)=1\} \cup \{(x, \bot) : V_\bot(x)=1\}$ sont consolidées dans les poids $\theta$ en minimisant la même Énergie Libre **en passe zéro-action** sous prior PAC-Bayes/Fisher-Rao sur les poids précédents (poids canonique $= 1$, zéro constante supplémentaire) :

$$
\mathcal{F}_{\text{M}}(\theta) = \sum_{(x, z_{\text{post}}^*, y^*) \in \mathcal{D}_{\text{ver}} \cup \mathcal{B}_{\text{replay}}} \Big[\underbrace{\mathcal{F}_{\text{zero-act}}(\theta; x, y^*)}_{\text{compression de trajectoire}} + \underbrace{\sum_{h=1}^H \big(1 - \langle z_{\text{zero},h}(\theta),\, \text{sg}(z_{\text{post},h}^*)\rangle\big)}_{\text{distillation géodésique vMF sur } (\mathbb{S}^{d_s-1})^H}\Big] + \underbrace{\frac{1}{2}(\theta - \theta_{\text{prev}})^\top F_{\text{prev}}(\theta - \theta_{\text{prev}})}_{\text{KL}(q(\theta) \,\|\, p_{\text{prev}}(\theta)) \text{ en nats}} \tag{3}
$$

---

## 1.2 Diagnostic & Élimination Définitive des `13,3 %` d'Appels Externes Inutiles

Pourquoi nos essais CPU précédents (`C_bw_vmf_evoi_sb`) conservaient `13,3 %` d'appels inutiles sur des cas résolubles en interne ? Trois causes mathématiques exactes :

1. **Anxiété de vérification sous poids figés** : Sous un vérifieur falsificateur exact, $\text{EVOI}(\text{verify}) \le \mathcal{R}_{\text{stop}}(z) = \gamma H_0(x)(1 - q_{\max}(z))$. Avec des poids figés et un Safe-Bayes conservateur, les cas résolubles gardaient une queue de confiance modérée $q_{\max} \in [0.85, 0.95)$ : bien que le MAP $\hat{y}$ soit déjà juste, $1 - q_{\max} > \frac{\lambda_c \rho_{\text{act}}}{\gamma H_0(x)}$ déclenchait rationnellement l'outil pour "se rassurer".
2. **Absence d'option intermédiaire bon marché (`Loop`)** : Sans boucle latente `Macro` ($\rho_{\text{loop}} \ll \rho_{\text{act}}$), toute incertitude compositionnelle résiduelle à $k=0$ partait directement en appel externe au lieu d'être résolue en 1–2 pas latents.
3. **Biais de Jensen d'un modèle d'observation bruité** : Estimer $\text{EVOI}$ via un modèle d'observation stochastique mal calibré gonfle artificiellement $\mathcal{R}(q) - \mathbb{E}[\mathcal{R}(q_o)]$.

**Résolution mathématique en 3 verrous combinés :**

- **Verrou A — Linéarité par facettes de (1)** : Sur toute facette où l'observation ne renverse pas la décision optimale $d^*$, la martingale $\mathbb{E}_o[q_o] = q$ annule identiquement le gap de Jensen ($\text{EVOI} \equiv 0$, contrairement à l'entropie de Shannon qui paie même une confirmation inutile).
- **Verrou B — Précision Bayésienne Sphérique de Laplace-MacKay (zéro hyperparamètre)** :
  Sur les têtes sphériques $z_h \in \mathbb{S}^{d_s-1}$ ($h=1\dots H$), on maintient la matrice de précision de Laplace bloc-diagonale sur les états **vérifiés** ($\mathcal{O}(H d_s^2)$, soit $\sim 128\text{ Ko}$) :
  $$
  \Lambda_{h} = I_{d_s} + \sum_{i \in \mathcal{B}_{\text{ver}}} \tilde{p}_i(1-\tilde{p}_i) z_{i,h} z_{i,h}^\top, \qquad s^2(z) = \sum_{h=1}^H z_h^\top \Lambda_h^{-1} z_h \in (0, H]
  $$
  La probabilité prédictive marginalisée de MacKay est exactement :
  $$
  q(V(x, \hat{y})=1 \mid z) = \sigma\!\left(\frac{\sum_h w_h^\top z_h}{\sqrt{1 + \frac{\pi}{8} s^2(z)}}\right)
  $$
    - **Sur famille maîtrisée & internalisée** ($N$ visites vérifiées le long de $z_h$) : $s^2(z) \sim \mathcal{O}(H/N) \to 0$, la marge $\sum_h w_h^\top z_h$ croît et pousse $1 - q_{\max}(z) < \frac{\lambda_c \rho_{\text{act}}}{\gamma H_0(x)}$, ce qui **verrouille mathématiquement la porte externe** ($\max_a \text{EVOI}(a) \le \mathcal{R}_{\text{stop}}(z) < \lambda_c \rho_{\text{act}}$).
    - **Sur OOD orthogonal** ($z_{\text{OOD}} \perp \text{span}(\mathcal{B}_{\text{ver}})$) : $s^2(z_{\text{OOD}}) = H$ maximal, compressant $q_{\text{ok}}$ sous $1 - 1/\gamma$ $\implies$ déclenche automatiquement `Act` ou `Abst` (`P6`).
- **Verrou C — Équilibre `Loop` avant `Act` + EVOI analytique sur beam exécutable** :
  La relaxation `Loop` (2a) absorbe l'incertitude compositionnelle à faible coût $\rho_{\text{loop}}$. Et à l'équilibre $z_t^*$, l'EVOI des probes externes est calculée **analytiquement en forme close** sur la partition des top-$M$ candidats décodés ($M=4$, cf. §2.1), éliminant tout bruit de simulation Monte-Carlo.

---

## 1.3 Mécanisme d'Internalisation Sans Oubli (`BWT >= 0`) ni Sur-Confiance

Comment l'équation (3) garantit simultanément **compression**, **calibration OOD** et **`BWT >= 0`** :

1. **Compression multi-actions $\to$ zéro-action** : On retire les observations externes $o_{1:m}$ du contexte et on optimise $\mathcal{F}_{\text{zero-act}}(\theta; x, y^*)$ (NLL du programme vérifié $y^*$ + coût $\lambda_c(\text{Macro} + \rho_{\text{loop}} K)$). La pénalité $\lambda_c \rho_{\text{loop}} K$ compresse même progressivement les boucles latentes sur les réflexes simples tout en les préservant sur les compositions profondes.
2. **Distillation géodésique sur $(\mathbb{S}^{d_s-1})^H$** : Le terme $\sum_h (1 - \langle z_{\text{zero},h}(\theta), \text{sg}(z_{\text{post},h}^*)\rangle)$ (KL exact entre deux vMF isotropes) enseigne directement à la dynamique `Macro` comment transporter l'état initial $z_0(x)$ vers le bassin sphérique découvert par l'expérience réelle, sans effondrement grâce au `stop_gradient`.
3. **Protection anti-oubli géométrique (`BWT >= 0`)** :
    - Mise à jour par **rétraction riemannienne** sur $(\mathbb{S}^{d_s-1})^H$ sous métrique de Fisher-Rao $F_{\text{prev}}$ (diagonale/K-FAC calculée sur les familles antérieures) + **replay stratifié** sur $\mathcal{B}_{\text{ver}}$.
    - **Déclencheur géométrique exact de `expand_capacity`** : Si la projection du gradient nouveau sur le sous-espace libre (orthogonal aux directions de forte courbure $F_{\text{prev}}$) ne suffit plus à décroître $\mathcal{F}_{\text{M}}$, `Meta-Klein-GDN` ajoute $\Delta H$ têtes sphériques orthogonales initialisées à projection de sortie nulle : **invariance numérique exacte** ($\Delta \text{NLL}_{\text{ancien}} \equiv 0$ à l'initialisation) + capacité fraîche pour la nouvelle famille.
4. **Calibration post-internalisation sans biais positif** :
    - **Filtre strict** : Seules les solutions ayant passé $V(x, y^*)=1$ (ou certificat exact $V_\bot=1$) entrent dans $\mathcal{D}_{\text{ver}}$ (zéro auto-empoisonnement).
    - **Exemples négatifs réels** : La tête bayésienne de confiance $w_h$ est calibrée sur le flux réel `(PASS=1, FAIL=0)` issu des hypothèses testées durant l'exploration, puis $\Lambda_h$ est **recalculée exactement** en une passe sur $\mathcal{B}_{\text{ver}}$ (`< 0.2s` GPU) après chaque M-step (zéro dérive de Hessienne).

---

# 2. Banc Vérifiable Réel : `PySynth-Repair` (`<= 15 min` sur 1 A100, `12M–20M` from scratch)

## 2.1 Pourquoi `PySynth-Repair` n'est PAS un jouet et prouve la loi

**Domaine** : Synthèse et réparation de **vrais programmes Python fonctionnels exécutés** sur listes, entiers, chaînes et dictionnaires (compréhensions, `map`/`filter`/réductions à état, branchements conditionnels, pipelines composés, récursion bornée) avec **interpréteur AST Python sandboxé in-process déterministe** (`ast.parse` + fuel de pas borné, `~20 000` exécutions réelles/sec/cœur CPU, zéro overhead `subprocess`).

**Actions externes exactes $\mathcal{A}$ (vérifieur réel, coût $\lambda_c \rho_{\text{act}}$)** :

1. `run_exec_trace(code, inp)` : exécute un candidat Python réel et renvoie valeur, exception ou trace intermédiaire de l'AST.
2. `query_spec_oracle(inp)` : interroge la spécification réelle (boîte noire) sur un cas limite choisi par l'agent ; renvoie la sortie attendue exacte $f^*(inp)$.
3. `noisy_tv_telemetry()` : **distracteur Noisy-TV** renvoyant une télémétrie réaliste à haute entropie (hash mémoire, jitter horloge, compteurs GC aléatoires) strictement indépendante de $Y$.

**Calcul analytique exact de l'EVOI (zéro hallucination de world-model)** :
À l'équilibre $z_t^*$, le modèle décode un beam de $M=4$ programmes candidats $\{\hat{y}_1, \dots, \hat{y}_4\}$ avec postérieurs calibrés $\{q_1, \dots, q_4, q_\bot\}$. En évaluant ses propres hypothèses localement sur un pool d'entrées candidates $u$, l'agent connaît déterministiquement la partition $v_m(u) = \hat{y}_m(u)$ : la mise à jour de Bayes consécutive à `query_spec_oracle(u)` (élimination exacte des candidats incompatibles) donne **$\text{EVOI}(\text{query\_spec\_oracle}(u))$ en forme close exacte en `< 0.1 ms`** (et pour `run_exec_trace`, un petit prédicteur de transition sphérique calibré estime le risque post-trace).

## 2.2 Les 3 Types d'Épisodes (Anti-Triche Structurel) et Curriculum Ouvert (`C0 → C4`)

Chaque phase d'évaluation combine obligatoirement **3 types d'épisodes** :

- **Type I (Spécification complète / Réparation compositionnelle)** : Résoluble en interne en principe une fois la famille maîtrisée (permet de mesurer la chute réelle des appels vers `0 %` et `internal_unnecessary_tool_rate`).
- **Type II (Règle cachée / Opérateur OOD sous-spécifié)** : Spécification volontairement ambiguë (ou nouvel opérateur `lib_k` jamais vu) rendant l'action externe **mathématiquement nécessaire** (interdit la triche "ne jamais appeler l'outil").
- **Type III (Insolubles `P6` + Noisy-TV)** : ~15 % de spécifications **prouvées contradictoires/insatisfiables** ($Y = \bot$) + action `noisy_tv_telemetry()` disponible en permanence.

**Curriculum progressif (`12M–16M` `Meta-Klein-GDN`, $d=384, H=8, d_s=48, L=6$, vocab AST-byte `512`, `T <= 192`)** :

- **`C0` (Bootstrap passif, ~50s A100)** : `Famille A` (primitives atomiques Python, profondeur 1–2, `8 000` programmes).
- **`C1` (Cycle actif + M-step, ~40s)** : Introduction `Famille B` (fenêtres glissantes / accumulateurs à état + bugs de bord, profondeur 3 — OOD à l'entrée de `C1`). Exploration active $\to$ internalisation (3).
- **`C2` (~40s)** : `Famille C` (pipelines composés $A \circ B$ + filtres conditionnels imbriqués, profondeur 4–5).
- **`C3` (~40s)** : `Famille D` (réparation multi-bugs + branchements couplés + récursion bornée, profondeur 5–6).
- **`C4` (Évaluation OOD dure, jamais internalisée)** : `Famille E` (compositions profondes inédites $D \circ C \circ B$ + opérateurs inédits Type II + insolubles `P6` + Noisy-TV) + ré-évaluation complète de `A, B, C, D` tenus hors entraînement.

**Budget temps total sur 1 A100 80GB (`bf16`)** : `3 min` pour 1 run complet `C0→C4` (grâce à la récurrence $\mathcal{O}(1)$/token de `Meta-Klein-GDN` en génération batchée) $\implies$ **`11–13 min` au total** pour le système complet + les 3 témoins/ablations.

## 2.3 Témoins Nus Forts & Preuve Quantitative de la Courbe d'Internalisation

**Protocole comparatif (exactement mêmes données, budget FLOPs/tokens équivalent, 3 seeds rapides ou 1 seed + audit)** :

1. **`T1 — Passif SFT pur`** : Même `Meta-Klein-GDN` entraîné par imitation sur les mêmes problèmes **sans accès au vérifieur** (borne inférieure passive).
2. **`T2 — Actif SANS Internalisation`** : Même architecture + boucle active EVOI/RL sur vérifieur, **poids figés** après `C0` (ou sans compression zéro-action). Prouve ce que l'exploration seule fait (et ses limites : appels externes constants qui ne décroissent jamais, saturation sur `E`).
3. **`T3 — Meta-Klein-GDN Actif + Internalisation (Complet)`** : Équations (1)–(3) complètes (`Macro` + `Loop` + `EVOI-Laplace` + M-step géodésique/Fisher).
4. **`T4 — Ablation diagnostique`** : `T3` **sans** `Loop` interne et **sans** précision de Laplace (vérifie l'effet causal sur la réduction de `13,3 % → < 3 %` et sur `P6`).

**Critères quantitatifs irréfutables (Pass/Fail de la courbe d'internalisation)** :

| Métrique (évaluée après chaque cycle `C1..C4`) | `T1` Passif | `T2` Actif figé | **`T3` Complet (Cible bloquante)** |
| --- | --- | --- | --- |
| **(a) Exact-Exec Acc sur OOD profond `Famille E`** | faible | moyen | **Strictement supérieur à `T1` et `T2` ($\ge +10\text{ pts}$ vs `T2`)** |
| **(b) Appels externes / épisode sur familles maîtrisées (`A..D` Type I)** | `0` (échoue) | plat ($\sim 2.0$) | **Décroissance monotone vers `< 0.15` appel/épisode** (`internal_unnecessary_tool_rate < 3 %`) |
| **(c) Sélectivité d'action (ratio appels OOD Type II / maîtrisé Type I)** | N/A | $\approx 1.0\times$ | **$\ge 8\times$** (les appels se concentrent sur le vraiment nouveau/OOD) |
| **(d) Noisy-TV & Abstention `P6` (Type III)** | échoue `P6` | `0 %` TV | **`0,0 %` Noisy-TV**, **$\ge 95 \%$ abstention sur insolubles**, ECE `< 0.05` |
| **(e) Non-oubli (`BWT` sur `A..C` après `C3`)** | N/A | `0.0` (figé) | **`BWT >= 0.0`** (zéro régression sur les familles antérieures) |

---

# 3. Invariants `N0` Bloquants (`< 15s` CPU) & 3 Pièges Mathématiques Majeurs

## 3.1 Les 6 Invariants `N0` Bloquants (vérifiés avant tout run GPU)

1. **`N0-1` — Concavité & Zéro Noisy-TV Exact** : Sur `1 000` simplexes de croyances et canaux aléatoires, vérifier $\text{EVOI}(a) \ge -10^{-12}$ partout, et $\text{EVOI}(a_{\text{TV}}) < 10^{-12}$ pour tout canal $O_{\text{TV}} \perp Y$ $\implies$ `0 %` sélection Noisy-TV.
2. **`N0-2` — Zéro Anxiété de Vérification & Coupure Dure Post-Internalisation** : Vérifier que (i) toute observation qui ne renverse pas $d^*$ donne $\text{EVOI} \equiv 0$, et (ii) dès que $1 - q_{\max} < \frac{\lambda_c \rho_{\text{act}}}{\gamma H_0(x)}$, $\max_a \text{EVOI}(a) < \lambda_c \rho_{\text{act}}$ (taux d'appel inutile $= 0,0 \%$).
3. **`N0-3` — Invariance d'Échelle `P6` & Monotonie de Laplace sur $(\mathbb{S}^{d_s-1})^H$** : Vérifier que la frontière `Ans/Abst` est invariante à $H_0(x) \in [1, 10^3]$, que tout $z_{\text{OOD}} \perp \text{span}(\mathcal{B}_{\text{ver}})$ atteint exactement $s^2(z_{\text{OOD}}) = H$ (forçant `Act/Abst`), et que $s^2(z_{\text{ID}})$ décroît monotonement en $\mathcal{O}(1/N)$.
4. **`N0-4` — Équilibre Multi-Échelle (`Macro` / `Loop` / `Act`)** : Sur une chaîne synthétique à 2 pas, vérifier que (i) `Loop` stoppe à $K=0$ si $\Delta \mathcal{R}_{\text{loop}} = 0$ (passage direct à `Act`/`Abst`), (ii) `Loop` résout les cas compositionnels bon marché en coupant `Act`, et (iii) augmenter $\lambda_c$ réduit monotonement le coût physique total $\sum \rho(u)$.
5. **`N0-5` — Intégrité Sphérique & Non-Oubli (`expand_capacity` + Rétraction Fisher)** : Sur un module CPU `Meta-Klein-GDN`, vérifier qu'après `expand_capacity` ($H \to H+\Delta H$), $\|\Delta \text{logits}\|_\infty < 10^{-6}$, que la rétraction maintient $\big|\|z_h\|_2 - 1\big| < 10^{-6}$, et qu'un entraînement séquentiel 2-tâches sous (3) vérifie `BWT >= 0`.
6. **`N0-6` — Étanchéité Autograd (Zéro Reward-Hacking)** : Vérifier par `torch.autograd` que $\nabla_\theta H_0(x) \equiv 0$, que `sg(z_post^*)` coupe strictement le gradient dans la distillation géodésique, et qu'aucun gradient ne traverse les labels binaires du vérifieur.

## 3.2 Les 3 Pièges Mathématiques Majeurs & Garde-Fous Exacts

| Piège Mathématique | Mécanisme de Défaillance | Garde-Fou Exact Intégré |
| --- | --- | --- |
| **1. Effondrement de l'exploration** (Tool-Use Collapse) | Après internalisation de `A..C`, le modèle généralise abusivement sa confiance sur `D/E` et cesse d'appeler le vérifieur sur les vrais cas OOD Type II. | **(i)** Précision de Laplace $\Lambda_h$ calculée uniquement sur états vérifiés $\implies s^2(z_{\text{OOD}}) \to H$ garanti hors du sous-espace vu ; **(ii)** Calibration de $w_h$ sur les **échecs réels (`FAIL=0`)** autant que les succès ; **(iii)** EVOI analytique sur le désaccord exécutable du beam (non annulable par un biais de gate). |
| **2. Effondrement de variété & Hessienne périmée** (Feature Collapse sur $(\mathbb{S}^{d_s-1})^H$) | Si la distillation géodésique projette aussi des entrées OOD dans le sous-espace sphérique ID déjà couvert par $\Lambda_h$, $s^2(z_{\text{OOD}})$ s'effondre artificiellement (sur-confiance OOD). | **(i)** Transport géodésique résiduel bi-Lipschitz dans `Meta-Klein-GDN` (mises à jour tangentes à norme spectrale bornée $\le 1$, préservant les distances OOD sur la sphère) ; **(ii)** Recalcul exact de $\Lambda_h$ sur $\mathcal{B}_{\text{ver}}$ après chaque M-step ; **(iii)** `stop_gradient` strict sur $z_{\text{post}}^*$. |
| **3. Reward-Hacking & Auto-Empoisonnement** (Model Collapse) | (a) Réduire $H_0(x)$ si $H_0$ dépend de $\theta$ ; (b) Internaliser des réponses auto-générées non vérifiées amplifiant les erreurs ; (c) Gonfler $\mathcal{R}_{\text{stop}}(z^{(0)})$ pour simuler un faux gain $\Delta \mathcal{R}_{\text{loop}}$. | **(a)** $H_0(x)$ figé (MDL grammatical pur, `requires_grad=False`) ; **(b)** Consolidation **strictement filtrée par $V(x,y^*)=1$** ou certificat $V_\bot=1$ ; **(c)** Le routeur `Loop` minimise $\mathcal{F}$ terminale (2a) et jamais $\Delta \mathcal{R}$, rendant tout gonflement de $\mathcal{R}(z^{(0)})$ strictement pénalisé. |

---

Design prêt pour l'audit adversarial Tour 2 (attaque sur la calibration Laplace-sphérique, le calcul exact d'EVOI sur beam, la compatibilité temporelle A100 et la complétude des témoins).
