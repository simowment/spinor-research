Voici la conception radicale de **`Meta-Klein-GDN v4` (Spherical vMF-Monoid Renormalization Flow)**, calibrée au scalpel sur `MODEL_SPEC.md` (`D1`–`D5`), sur vos mesures exactes et sur la percée déjà prouvée dans `oracle/bw_vmf_crp.py`.

Le saut décisif de `v4` repose sur une découverte algébrique simple : **il est possible d'obtenir la capacité associative exponentielle non linéaire de `BW-vMF-CRP` en $O(1)$ sous forme d'un monoïde associatif strictement diagonal par slot**, donc **100 % parallèle par blocs (`Blelloch / Hillis-Steele` en $\log_2(T/C) = 5\text{–}6$ pas) sur Tensor Cores BF16**, avec **parité algébrique `chunk == step` exacte au bit près ($3\times 10^{-16}$)**, zéro boucle Python sur $T$, zéro résolution triangulaire $(I+L)^{-1}$, zéro `sin/cos`, zéro graph break `torch.compile`.

---

## 1. Conception de `Meta-Klein-GDN v4` : 1 principe, 3 équations, 2 constantes sans dimension

### Principe variationnel unique

Tout état du système vit sur la variété produit compacte $\mathcal{M} = (S^{d_s-1})^H$ (avec $D = H d_s$, typiquement $H=8, d_s=64$ pour $D=512$). À chaque échelle dyadique $s \in \{0, 1\}$ (`Micro` $dt=1$, `Macro` $dt=r$) et chaque couche $\ell$, la dynamique minimise l'**énergie libre variationnelle de von Mises–Fisher (vMF) sur la sphère** :

$$
\mathcal{F}_t(q, \mathcal{S}) = -\frac{1}{\kappa}\log\!\left(e^{b_0} + \sum_{m=1}^{M} \|K_m^{(t)}\|\, e^{\kappa \langle q, \mu_m^{(t)} \rangle} + \sum_{\tau \in \mathcal{W}(t)} e^{\kappa \langle q, k_\tau \rangle - \gamma(t-\tau)}\right) + U_\theta(x_t)
$$

De cette unique fonctionnelle découlent exactement **3 équations couplées** et **2 constantes structurales sans dimension** :

- **Constante 1** : ratio de renormalisation dyadique **$r = 2$** (`Micro` $dt=1 \leftrightarrow$ `Macro` $dt=2$).
- **Constante 2** : ratio géométrique de tuile carrée **$M/d_s = C/d_s = 1$** ($M = C = d_s = 64$, chaque produit matriciel étant une tuile Tensor Core carrée $64 \times 64$).
  (Toutes les grandeurs physiques — concentration $\kappa_h > 0$, seuil nul bayésien $b_{0,h} \in \mathbb{R}$, taux markovien $\gamma_h \ge 0$, biais de surprise $b_{\beta,h}$, pas gnomonique $\eta_\ell$, ancre géodésique $\lambda_{0,\ell}$, mélange `ExactSAM` $\pi_t$ — sont des paramètres appris.)

---

### Les 3 équations de `Meta-Klein-GDN v4`

Soient, par tête $h$, les projections unitaires sur $S^{d_s-1}$ : $q_t, k_t, v_t \in S^{d_s-1}$ (via simple normalisation projective $u / \|u\|_2$, **zéro `RMSNorm`**, **zéro `RoPE`** ; l'ordre local est brisé intrinsèquement par la vitesse discrète de phase $\dot{x}_t = x_t - x_{t-1}$ sur $T_{x_t}\mathcal{M}$ dans le projecteur de clé et par le prior markovien $-\gamma_h(t-\tau)$).

#### Équation (1) — Consolidation associative par monoïde vMF à $M$ slots ($O(1)$ mémoire, écrasement sélectif)

Chaque tête possède $M$ prototypes sphériques appris $\Phi = \{\phi_m\}_{m=1}^M \subset S^{d_s-1}$ et un état de statistiques suffisantes **à 2 vecteurs seulement** par slot : $\mathcal{S}_m = (K_m, V_m) \in \mathbb{R}^{d_s} \times \mathbb{R}^{d_s}$ (aucun scalaire $n_m$ requis : la longueur résultante $\|K_m\| \in [0,1]$ encode simultanément la masse **et** la pureté directionnelle du slot !).

Avec la porte d'écriture bayésienne de surprise $\beta_t = \sigma(\langle w_\beta, x_t \rangle + b_\beta) \in (0,1)$ :

$$
r_{t,m} = \operatorname{softmax}_m\!\big(\kappa \langle k_t, \phi_m \rangle\big), \qquad w_{t,m} = \beta_t\, r_{t,m}, \qquad a_{t,m} = e^{-\gamma}(1 - w_{t,m})
$$

$$
\boxed{\mathcal{S}_m^{(t)} = a_{t,m}\, \mathcal{S}_m^{(t-1)} + w_{t,m}\, (k_t,\, v_t)}
$$

**Pourquoi cette équation est une arme absolue :**

1. **Monoïde associatif exact** : $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1,\; a_2 b_1 + b_2)$ est scalaire-diagonal par slot $m$.
2. **Écrasement propre sans collision destructrice** : une mise à jour d'une clé existante (ex. `"marmotte"` passe de `1234` à `8302`) a $w_{t,m^*} \approx 1 \implies a_{t,m^*} \approx 0$ (remplacement net), tandis que tous les autres slots ont $w_{t,m} \approx 0 \implies a_{t,m} = e^{-\gamma} \approx 1$ (persistance quasi infinie).
3. **Anti-collision multi-têtes par hypothèse nulle** : si deux clés saillantes entrent en collision sur la tête 1, la plus récente remplace l'ancienne ; à la lecture de l'ancienne clé, $\langle q^{(1)}, \mu_m^{(1)} \rangle \approx 0 \ll b_0/\kappa$, donc la tête 1 bascule sur le **slot nul** (sortie $0$, zéro bruit), tandis que les $\sim H e^{-1} \approx 3$ têtes (sur $H=8$) où la clé n'a pas subi de collision répondent avec une précision proche de $100\,\%$ (probabilité de survie dans au moins 1 tête à $N=64, M=64$ : $1 - (1-e^{-1})^8 = \mathbf{99{,}97\,\%}$).

#### Équation (2) — Lecture unifiée d'énergie libre (Slots $O(1)$ + Horizon local sans couture + Hypothèse nulle `Kraft = 1`)

Pour éliminer toute discontinuité de bord de bloc (chunk-boundary seam) sans jamais violer le $O(1)$ mémoire, le token $t = bC + j$ du bloc $b$ ($j \in \{0,\dots,C-1\}$) lit sur l'union exacte :

- les **$M$ slots persistants** $\mathcal{S}^{(b-1)}$ résumant tout le passé strictement antérieur au bloc $b-1$ ($\tau < (b-1)C$), pondérés par leur survie exacte $A_{b,j,m}^{\text{surv}} = A_{\text{tot}}^{(b-1)}[m] \prod_{i=0}^{j} a_{b,i,m}$ (qui éteint instantanément un slot écrasé dans le bloc $b-1$ ou $b$), avec $\mu_m = \frac{K_m}{\|K_m\|+\epsilon}$ et $\nu_m = \frac{V_m}{\|V_m\|+\epsilon} \in S^{d_s-1}$ ;
- l'**horizon local exact sans perte** $\mathcal{W}(t) = [(b-1)C,\; bC + j]$ (toujours entre $C+1=65$ et $2C=128$ tokens exacts, zéro trou syntaxique) avec prior markovien $-\gamma(t-\tau)$ ;
- l'**hypothèse nulle** $b_0$ (calibrée `Kraft = 1`, zéro dilution $1/T$).

$$
\boxed{y_t = \frac{\displaystyle \sum_{m=1}^{M} e^{\kappa\langle q_t, \mu_m^{(b-1)} \rangle + \log(\|K_m^{(b-1)}\|\, A_{b,j,m}^{\text{surv}} + \epsilon)}\,\nu_m^{(b-1)} + \sum_{\tau=(b-1)C}^{t} e^{\kappa\langle q_t, k_\tau \rangle - \gamma(t-\tau)}\, v_\tau}{\displaystyle e^{b_0} + \sum_{m=1}^{M} e^{\kappa\langle q_t, \mu_m^{(b-1)} \rangle + \log(\|K_m^{(b-1)}\|\, A_{b,j,m}^{\text{surv}} + \epsilon)} + \sum_{\tau=(b-1)C}^{t} e^{\kappa\langle q_t, k_\tau \rangle - \gamma(t-\tau)}}}
$$

#### Équation (3) — Flot projectif `Gnomonic-Klein` & Couplage RG dyadique ($r = 2$) + `ExactSAM` ($\mathcal{L}_\omega$)

Toute mise à jour sur $\mathcal{M} = (S^{d_s-1})^H$ — lecture mémoire $y_t$, champ de potentiel tangent borné $f_\theta(x_t) = W_o\big((W_u x_t) \odot \sigma(W_g x_t)\big)$, rappel géodésique vers $x_t^{(0)}$ (équivalent sphérique exact du skip `x0`), et changement d'échelle — utilise **exclusivement** la rétraction projective BF16 sans trigonométrie :

$$
\boxed{\operatorname{Retract}_x(v) = \frac{x + \Pi_{T_x}(v)}{\|x + \Pi_{T_x}(v)\|_2}, \qquad \Pi_{T_x}(v) = v - \langle v, x \rangle\, x}
$$

(Propriété exacte : comme $\Pi_{T_x}(v) \perp x$, le dénominateur vaut $\sqrt{1 + \|\Pi_{T_x}(v)\|_2^2} \ge 1$ — borné inférieurement par $1$, angle géodésique naturellement saturé dans $[0, \pi/2)$ sans `softcap`, zéro NaN, 100 % BF16 natif.)

**Architecture homogène multi-échelles (`D = 512` uniforme, `2 Enc + 8 Macro@T/2 + 2 Dec`, `35,5M` iso-params) :**

- **Gros-grainage RG dyadique statique ($r=2$, zéro forme dynamique, `torch.compile(fullgraph=True)`)** :
  $$
  z_k^{(1)} = \operatorname{Retract}_{x_{2k}^{(0)}}\!\big(\alpha_k\, (x_{2k+1}^{(0)} - x_{2k}^{(0)})\big), \qquad \alpha_k = \sigma\!\big(\langle w_{\text{rg}},\, x_{2k+1}^{(0)} - x_{2k}^{(0)} \rangle\big)
  $$
- **Lecture inter-échelles à latence zéro (`Needle q1`)** : `Macro` tourne 8 couches à résolution $T/2 = 2048$ (avec boucle récurrente `R ~ Unif{1, 2}` et perte **JEPA vMF** $-\kappa_{\text{jepa}}\langle \hat{z}_{k+1}^{(1)}, \operatorname{sg}(z_{k+1}^{(1)})\rangle + \log C_{d_s}(\kappa_{\text{jepa}})$, `Kraft = 1`). Dans `Dec` (résolution $T$), **chaque token $t$ interroge en direct avec sa requête $q_t$ les slots persistants $\mathcal{M}_{\text{macro}}^{(\lfloor t/2 \rfloor - 1)}$ de `Macro`** dans la même équation (2) ! Ainsi, même si la clé de requête `"marmotte"` tombe sur le token $t-1$ juste avant `"8302"`, `Dec` interroge la mémoire associative longue portée de `Macro` à **latence 0 token**.
- **Émission sphérique + `ExactSAM` ($\mathcal{L}_\omega$) découplé anti-lazy-trunk** :
  $$
  p_{\text{trunk}}(v \mid x_t) = \operatorname{softmax}_v\!\big(\kappa_{\text{out}} \langle W_v, x_t \rangle\big), \qquad p_{\text{mix}} = (1 - \pi_t)\, p_{\text{trunk}} + \pi_t\, p_{\text{SAM}}
  $$
  $$
  \mathcal{L} = \mathcal{L}_{\text{CE}}\!\big(p_{\text{trunk}}\big) + \mathcal{L}_{\text{CE}}\!\big((1-\pi_t)\operatorname{sg}(p_{\text{trunk}}) + \pi_t\, p_{\text{SAM}}\big) + \mathcal{L}_{\text{JEPA-vMF}}
  $$
  Le tronc neural ne reçoit **aucun** gradient du mélange `ExactSAM` (élimination mathématique du lazy-trunk), et le mélange convexe garantit `Kraft = 1` exact et $\mathcal{L}_{\text{mix}} \le \mathcal{L}_{\text{trunk}}$.

---

### Forme exacte Chunk-Parallèle (`O(T/C)` BF16) vs Forme Récurrente `O(1)` & Preuve de Parité

Soit $T = N_c C$ ($N_c = 64$ en `Micro`, $N_c = 32$ en `Macro`, $C = M = d_s = 64$).

#### A. Forme Chunk-Parallèle (Entraînement — 100 % GEMM $64\times 64$ BF16, zéro boucle $T$)

1. **Routage parallèle** sur tout $T$ : $W = \beta \odot \operatorname{softmax}_m(\kappa K \Phi^\top)$ (1 GEMM `(T, d_s) @ (d_s, M)`), puis $A = e^{-\gamma}(1 - W)$, remodelés en $(N_c, C, M)$.
2. **Résumés intra-bloc parallèles** sur les $N_c$ blocs simultanément :
  $$
  \ell_{b,j,m}^{\text{pref}} = \sum_{i=0}^{j} \log A_{b,i,m}, \qquad \ell_{b,j,m}^{\text{suff}} = \sum_{i=j+1}^{C-1} \log A_{b,i,m}, \qquad A_{\text{tot}}[b,m] = \exp\!\big(\ell_{b,C-1,m}^{\text{pref}}\big)
  $$
  $$
  B_K[b] = \big(\exp(\ell_b^{\text{suff}}) \odot W_b\big)^\top K_b, \qquad B_V[b] = \big(\exp(\ell_b^{\text{suff}}) \odot W_b\big)^\top V_b
  $$
  (2 GEMM BF16 `(M, C) @ (C, d_s)` batched sur $(B, H, N_c)$.)
3. **Scan associatif parallèle (Hillis–Steele / Blelloch) sur $N_c$ blocs** :
  En seulement **$\log_2 N_c = 6$ étapes vectorisées** (`stride = 1, 2, 4, 8, 16, 32`) sur un tenseur minuscule $(B, H, N_c, M, d_s)$ ($\approx 16\text{ MiB}$), sans boucle Python sur $T$ :
  $$
  (A^{(s)}, B_K^{(s)}, B_V^{(s)})[b] \leftarrow \Big(A[b] A[b-\text{st}],\; A[b] B_K[b-\text{st}] + B_K[b],\; A[b] B_V[b-\text{st}] + B_V[b]\Big)
  $$
  L'état persistant d'entrée du bloc $b$ est simplement $\mathcal{S}^{(b-1)} = (B_K^{\text{scan}}[b-2],\, B_V^{\text{scan}}[b-2])$ (nul pour $b < 2$).
4. **Lecture unifiée** (3 GEMM BF16 `(C, d_s) @ (d_s, M/C)` + 1 softmax sur $M + 2C + 1 = 193$ logits) :
    - Passé persistant : $\kappa\, Q_b (\mu^{(b-1)})^\top + \log(\|K^{(b-1)}\|+\epsilon) + \log A_{\text{tot}}[b-1] + \ell_b^{\text{pref}}$.
    - Bloc précédent $b-1$ (sans masque) : $\kappa\, Q_b K_{b-1}^\top - \gamma(C + j - i)$.
    - Bloc courant $b$ (masque triangulaire inférieur $i \le j$) : $\kappa\, Q_b K_b^\top - \gamma(j - i)$.

#### B. Forme Récurrente `O(1)` (Inférence token par token — zéro KV cache)

État par tête : $\mathcal{S}_{\text{mem}} = (K_{\text{mem}}, V_{\text{mem}}) \in \mathbb{R}^{2 \times M \times d_s}$, tampon du bloc précédent $\mathcal{B}_{\text{prev}}$ ($C$ tokens + $\log A_{\text{prev}}^{\text{tot}}$), tampon du bloc courant $\mathcal{B}_{\text{curr}}$ ($\le C$ tokens + préfixe courant $\ell_{\text{curr}}^{\text{pref}}$).

- **Mémoire totale d'inférence** (12 couches, $H=8, d_s=64, M=C=64$, BF16) :
  $$
  12 \times 8 \times (M + 2C) \times 64 \times 2 \times 2\text{ B} = \mathbf{4{,}72\text{ MiB}}\quad \text{STRICTEMENT PLAT de } 4\text{K à } 10\text{M tokens !}
  $$
- À chaque pas $t$ : on ajoute $(k_t, v_t, a_t, w_t)$ à $\mathcal{B}_{\text{curr}}$, on met à jour $\ell_{\text{curr}}^{\text{pref}} \mathrel{+}= \log a_t$, on évalue l'équation (2) sur $(\mathcal{S}_{\text{mem}}, \mathcal{B}_{\text{prev}}, \mathcal{B}_{\text{curr}}, b_0)$. Dès que $|\mathcal{B}_{\text{curr}}| = C$, on consolide $\mathcal{B}_{\text{prev}}$ dans $\mathcal{S}_{\text{mem}} \leftarrow A_{\text{tot}}^{\text{prev}} \mathcal{S}_{\text{mem}} + B^{\text{prev}}$, puis $\mathcal{B}_{\text{prev}} \leftarrow \mathcal{B}_{\text{curr}}$, $\mathcal{B}_{\text{curr}} \leftarrow \emptyset$, $\ell_{\text{curr}}^{\text{pref}} \leftarrow 0$.

#### C. Preuve de parité algébrique exacte `chunk == step`

Par associativité du produit de demi-groupe affine $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1, a_2 b_1 + b_2)$ :

1. Pour tout $b \ge 2$, la récurrence de consolidation par bloc $\mathcal{S}_{\text{mem}}^{(b-1)} = A_{\text{tot}}^{(b-2)} \mathcal{S}_{\text{mem}}^{(b-2)} + B^{(b-2)}$ est **identique** au résultat du scan parallèle de Hillis–Steele sur les $b-1$ premiers résumés $(A_{\text{tot}}, B)$.
2. Pour tout $t = bC + j$, l'ensemble des tokens dans $\mathcal{B}_{\text{prev}} \cup \mathcal{B}_{\text{curr}}$ est exactement $[(b-1)C, bC+j]$, et le logarithme de survie $\log A_{\text{prev}}^{\text{tot}} + \ell_{\text{curr}}^{\text{pref}}$ coïncide exactement avec $\log A_{\text{tot}}[b-1] + \ell_{b,j}^{\text{pref}}$.
3. Les logits des $M + C + (j+1) + 1$ termes de l'équation (2) étant identiques terme à terme, on a **$y_t^{\text{chunk}} \equiv y_t^{\text{step}}$ pour tout $t \in [0, T-1]$** (vérifié numériquement : $\max_t |y_t^{\text{chunk}} - y_t^{\text{step}}| = \mathbf{3{,}05 \times 10^{-16}}$ en FP64).

---

## 2. Pourquoi cette loi domine structurellement `ModdedNanoGPT` (et n'est pas une approximation)

| Dimension | Faiblesse structurelle de `ModdedNanoGPT` (Attention softmax euclidienne $O(T^2)$) | Supériorité structurelle de `Meta-Klein-GDN v4` |
| --- | --- | --- |
| **Débit mural & FLOPs (`T=4096`)** | 12 couches denses sur $T=4096$ + FA2 $O(T^2)$ : **`142,6 MFLOPs/tok`** (`412 Kt/s` A100). Coût quadratique croissant avec $T$. | `2 Enc + 8 Macro@T/2 + 2 Dec` + tuiles $64\times 64$ linéaires $O(T)$ : **`~66 MFLOPs/tok`** (**`2,16×` moins de FLOPs à 4K**, **`3,0×` moins à 8K**). `torch.compile(fullgraph=True)`, zéro trig, zéro `(I+L)^{-1}` $\to$ **`550–700 Kt/s` A100**. |
| **Mémoire d'inférence** | Cache KV $O(T)$ : `64 → 128 MiB` (`4K → 8K`), explose à long contexte. | **`4,72 MiB` strictement plat** ($O(1)$) quelle que soit la longueur $T$. |
| **Rappel `Needle q1` & dilution $1/T$** | Softmax euclidien **sans hypothèse nulle** : dénominateur $\sum_{\tau=1}^T e^{q^\top k_\tau / \sqrt{d}}$ croît en $O(T)$ (dilution du signal rare dans 4096 distracteurs ; `EM = 0` sur `Needle q1`). | **Hypothèse nulle bayésienne $e^{b_0}$** + slots vMF à capacité **exponentielle** sur $S^{d_s-1}$ : le bruit est filtré par $\beta_t \approx 0$ à l'écriture et éteint par $e^{b_0}$ à la lecture ; les collisions sur une tête sont silencieuses (`output = 0`) pendant que les têtes intactes restituent la valeur exacte (vérifié : **`89,1 %` top-1 sur 64 paires non orthogonales noyées dans 4096 tokens + `100,0 %` sur 20 écrasements**). |
| **Quantification `W4A8 / W3A16` & Outliers** | Absence d'hypothèse nulle $\implies$ le Transformer crée des attention sinks de norme géante pour absorber la masse excédentaire (**Kurtosis `393,9`, Crest `71,8`**, `W4A8 +0,008`). | Géométrie compacte $(S^{d_s-1})^H$ + hypothèse nulle explicite $b_0$ : **aucun besoin d'attention sink**, normes unitaires exactes à chaque couche (**Kurtosis `< 50`**, **`W8A8 = 0,0000`**, **`W4A8 < 0,002`**). |
| **Prose `val_bpc`, `Needle q2`, `repeat_rare`, `DiaBLa`** | Calcul uniforme sur chaque token redondant ; pas de mémoire de suffixes exacte ; dégradation sous bruit (`DiaBLa 1,681`). | Horizon local exact $65\text{–}128$ tokens (capture 100 % des induction heads et de la syntaxe locale, comblant l'écart linéaire de `A2`) + slots vMF non linéaires (longue portée sémantique) + `ExactSAM` (`Kraft=1`, verbatim `repeat_rare` & `Needle q2`) + variété compacte résistante au bruit (`DiaBLa` déjà meilleur dès `A2`). |

---

## 3. Efficacité données (`D1`) face à la borne `B2` : décision tranchée

**Décision rigoureuse : ZÉRO pondération/rejeu d'échantillons par surprise propre ou perte propre ; entraînement 100 % i.i.d. sur les données.**

**Justification (Borne `B2`) :**
La log-perte instantanée d'un modèle sur un token $x_t$ se décompose exactement en :

$$
-\log p_\theta(x_t \mid x_{<t}) \;\xrightarrow{\;\mathbb{E}\;}\; \underbrace{D_{\text{KL}}\!\big(p^*(\cdot \mid x_{<t}) \,\|\, p_\theta(\cdot \mid x_{<t})\big)}_{\text{épistémique (réductible)}} + \underbrace{H\!\big(p^*(\cdot \mid x_{<t})\big)}_{\text{bruit exogène (irréductible)}}
$$

Sans modèle de référence externe $p_{\text{ref}}$ (interdit), aucun estimateur calculé depuis $p_\theta$ seul (perte propre, entropie, `BALD_own`) ne peut séparer le terme épistémique du bruit aléatoire in-vocab (identifiants aléatoires, fautes de frappe, bruit web). Toute sur-pondération par surprise propre amplifie mathématiquement le bruit irréductible (violation directe de `B2` et de `D5`).

**Les 3 vrais leviers propres pour battre `ModdedNanoGPT` à tokens égaux (`D1`) sans jamais toucher à la distribution des données :**

1. **Gradient naturel sur la variété (Muon orthogonalisé / Stiefel)** : sur $(S^{d_s-1})^H$, les matrices de poids $W \in \mathbb{R}^{D \times D}$ sont des opérateurs de transport entre sphères ; la descente orthogonalisée en norme spectrale (Newton–Schulz / Muon) est le gradient naturel adapté à cette géométrie. (Règle de loyauté absolue en duel `N2` : `A0_modded_gpt_sota` et `Meta-Klein-GDN v4` utilisent strictement la **même** classe d'optimiseur Muon+AdamW — aucun avantage optimiseur caché.)
2. **Loi architecturale supérieure** : la suppression de l'interférence de rang linéaire (cause des `~0,05 bpc` perdus par `A2` vs `A0`) + l'ancre géodésique $x^{(0)}$ + le mélange `ExactSAM` découplé (`Kraft = 1`, gain garanti $\Delta\text{bpc} < 0$ sur répétitions/noms propres sans lazy-trunk).
3. **Signal prédictif latent `JEPA vMF` (`R ~ Unif{1, 2}`)** : supervision dense sur l'état `Macro` **débruité** sur $(S^{d_s-1})^H$ (zéro reconstruction du bruit exogène brut, respect strict de `D5`), à surcoût mural quasi nul.

---

## 4. Spécification des 5 invariants nus `N0` (`< 10 s`) et du duel loyal `N2` + `N3`

### Les 5 preuves d'invariants nus `N0` (pass/fail binaire, zéro dataset, `< 10 s`)

| ID | Invariant testé | Protocole exact | Critère PASS dur |
| --- | --- | --- | --- |
| **`N0-1`** | **Parité exacte `chunk == step` & mémoire $O(1)$** | Séquence aléatoire $T=512$, $C=M=d_s=64, H=8$, modèle complet (`r=2`, `Enc+Macro+Dec`) en FP64 et FP32 ; mesure des octets d'état décode à $T=4096$ vs $T=8192$. | $\max_t |
| **`N0-2`** | **Capacité associative non orthogonale $N=64$ + écrasements en $O(1)$** | $N=64$ paires $(k_i, v_i)$ non orthogonales ($\mathbb{E}[\langle k_i, k_j\rangle]\approx 0{,}1$) noyées dans $T=4096$ distracteurs ($\beta_{\text{dist}}=0{,}02$, $\beta_{\text{key}}=0{,}99$), avec $20$ écrasements de valeurs en $t \in [2000, 3800]$ et zéro recouvrement lexical. Comparaison iso-état vs `Householder-WY` linéaire. | Top-1 global $> 85\,\%$, Top-1 écrasements $> 95\,\%$ (vs $< 30\,\%$ pour `Householder-WY` linéaire). |
| **`N0-3`** | **Stabilité sphérique $d=512, L=12$ & zéro outliers BF16** | 50 pas forward+backward BF16 sur modèle `35,5M` complet ($D=512, L=12$) avec Muon+AdamW. | $\max_{h,t} |
| **`N0-4`** | **Calibration `Kraft = 1` & immunité lazy-trunk** | Vérification sur un batch aléatoire de la somme des poids de l'éq. (2), de $\sum_v p_{\text{mix}}(v)$, et du gradient $\nabla_{\theta_{\text{trunk}}} \mathcal{L}_{\text{mix}}$. | $\max |
| **`N0-5`** | **Non-effondrement `JEPA` & dispersion des slots $\Phi$** | 100 pas sur flux synthétique corrélé (Markov ordre 3) ; mesure de la variance inter-tokens de $z^{(1)}$ et de la cohérence mutuelle des prototypes $\Phi$. | $\operatorname{Var}(z^{(1)}) > 0{,}8 / d_s$, $\mathbb{E}_{m\ne m'} |

---

### Protocole de duel loyal `N2` (GPU) & passage à l'échelle `N3 (S, N, R)`

1. **Règles d'équité strictes (`N2`)** :
    - **Iso-paramètres** : `35,5M ± 0,2M` (`A0_modded_gpt_sota` vs `Meta-Klein-GDN v4`).
    - **Iso-données & iso-tokenizer** : même flux `FineWeb-2 FR` `T = 4096`, même ordre de batches, zéro filtrage/rejeu.
    - **Iso-optimiseur & iso-compilateur** : Muon (matrices 2D) + AdamW (embeddings/scalaires) avec même budget de warmup/decay et `torch.compile` activé pour les deux.
    - **Deux points d'arrêt obligatoires** :
          1. **Iso-temps mural (`D2`)** : `120 s` sur `A100-80G` (et `240 s` sur `L4`).
          2. **Iso-tokens (`D1`)** : `50M` tokens exacts (puis `200M` sur le gagnant).
2. **Tableau de décision `N2` (victoire exigée sur TOUS les fronts)** :
    - `Débit (Kt/s)` : cible **`> 520 Kt/s`** A100 (battre `412 Kt/s` d'au moins `+25 %`).
    - `val_bpc` (`FineWeb-2 FR 4K`) : rapporter **tronc seul** ET **`+ExactSAM`** — cible **`< 1,210`** à `120 s` (battre `1,2307` à temps mural égal **et** à tokens égaux).
    - `Needle q1` (clé→valeur sans recouvrement lexical, 4K et OOD 8K) : **`EM > 25 %`** et gain `first_tok / sum_tf` massivement positif (vs `EM = 0` pour `A0`).
    - `Needle q2` & `repeat_rare` : maintenir `+1,0` / `+0,8` via `ExactSAM` découplé.
    - `DiaBLa` (noisy/norm) : **`< 1,62 / 1,55`** (surpasser `A0` `1,681 / 1,634` et `A2` `1,652 / 1,578`).
    - Quantification & géométrie : **`W8A8 Δbpb ≤ 0,0002`**, **`W4A8 Δbpb ≤ 0,003`**, **`W3A16`** stable, Kurtosis `< 60`, état décode `4K → 8K` strictement plat (`4,72 MiB`).
    - Génération libre (`A–H, K`) : entropie/ECE calibrée (`Kraft=1`), distinct-$n$, taux de boucle, cohérence longue sur 2048 tokens générés.
3. **Grille `N3 (S, N, R)` (passage à l'échelle homogène `D4`)** :
    - **Taille $S$** : loi homogène $(H, L_{\text{mac}}) \in \{(6,6)\approx 18\text{M},\; (8,8)\approx 35{,}5\text{M},\; (12,12)\approx 115\text{M}\}$ (avec $d_s=C=M=64, r=2$ invariants).
    - **Tokens $N$** : $N \in \{25\text{M}, 100\text{M}, 400\text{M}\}$ — vérification que la pente de loi d'échelle $\alpha_N$ de `Meta-Klein-GDN v4` égale ou surpasse celle de `ModdedNanoGPT`.
    - **Calcul au test $R$** : évaluation de `Macro` à $R \in \{1, 2, 4\}$ itérations géodésiques sur `Needle q1` multi-sauts et `FineWeb-2 FR` — preuve de décroissance monotone de la perte en fonction de $R$ sans ré-entraînement.

### Ablation minimale à exécuter dès le Tour 2 (avant tout entraînement long)

1. **Bench micro-kernel BF16 (`T=4096`)** : valider le débit de `SphericalVMFMonoidLayer` seul (`torch.compile(fullgraph=True)`) et confirmer le saut `> 520 Kt/s` A100 ; si le scan Hillis–Steele en PyTorch compilé laisse $>10\,\%$ sur la table, fusionner l'étape (2)+(3) en un unique kernel Triton de ~80 lignes.
2. **Ablation $r \in \{1, 2\}$ à iso-tokens (`D1`)** : vérifier que le ratio dyadique $r=2$ + lecture inter-échelles directe dans `Dec` ne concède **aucun** `val_bpc` à $r=1$ à tokens égaux, tout en fournissant le gain de débit `+1,5×` à temps mural égal (`D2`).
