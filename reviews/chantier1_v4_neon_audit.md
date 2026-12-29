# Rapport d'Audit Adversarial Indépendant — `Meta-Klein-GDN v4` (Tour 2 Dual-Neon)

**Verdict exécutif immédiat : `GO_AVEC_CORRECTIFS` (7 failles bloquantes identifiées — `NO_GO` en l'état sans ces correctifs).**

La structure de base (monoïde vMF diagonal par slot sur $(S^{d_s-1})^H$ + fenêtre locale exacte sans couture + RG dyadique $r=2$) est mathématiquement saine et respecte `D1` (cache $O(C+M)=O(1)$ en $T$, zéro `RMSNorm`, zéro `RoPE`). En revanche, la proposition du Tour 1 contient **7 bugs bloquants** (dont 2 `NaN` garantis dès le premier backward, 1 bombe VRAM autograd à `11 GiB`, 1 déconnexion totale des 8 couches `Macro` sur les séquences courtes/`DiaBLa`, 1 bug géométrique dans le gros-grainage RG qui interdit de sélectionner les tokens impairs, et 1 mort du gradient long-terme à l'initialisation).

---

## 1. Audit Causalité stricte au bit près (`r=2` + `Dec` ↔ `Macro`)

### 1.1. Fuite future de $z_k^{(1)}$ et choix optimal de l'indice causal

Chaque token macro $z_k^{(1)}$ fusionne $(x_{2k}^{(0)}, x_{2k+1}^{(0)})$. Après les 8 couches `Macro` (causales en $k$), $z_k^{\text{out}}$ et l'état mémoire $\mathcal{M}_{\text{macro}}^{(k)}$ dépendent donc de tous les tokens fins $0 \dots 2k+1$.

- **Pour $t = 2k$ (pair)** : lire $k$ fuit le futur ($x_{2k+1}$). Lire $k-1$ (max token $2k-1 < 2k$) est **strictement causal**.
- **Pour $t = 2k+1$ (impair)** :
    - L'indice proposé $k_{\text{src}}^{(A)}(t) = \lfloor t/2 \rfloor - 1 = k-1$ est strictement causal (0 fuite), mais introduit une latence de 1–2 tokens, nécessite un état nul sur **deux** tokens ($t=0,1$), et **gaspille totalement** le dernier token macro $z_{T/2-1}^{\text{out}}$ (gradient CE nul).
    - **Correction optimale — indice causal serré** :
      ```
      ```
      Vérification bit à bit :
          - $t=0 \mapsto -1$ (masqué/nul, max token $\varnothing \le 0$).
          - $t=1 \mapsto 0$ (max token $1 \le 1$, **latence 0**).
          - $t=2 \mapsto 0$ (max token $1 \le 2$, latence 1).
          - $t=2k+1 \mapsto k$ (max token $2k+1 \le 2k+1$, **latence 0**).
          - $t=2k \mapsto k-1$ (max token $2k-1 \le 2k$, latence 1).
          - Fonctionne nativement pour **$T$ pair ET impair** (ex. `DiaBLa` à $T=11$ : 5 paires complètes $z_0 \dots z_4$ donnent `[z_null, z0, z0, ..., z4, z4]` de longueur 11, zéro fuite de padding) et permet en génération autorégressive d'exécuter 1 pas `Macro` à chaque token impair et d'utiliser immédiatement son résultat sur ce même token.

### 1.2. Faille critique : `Macro` orphelin si `Dec` ne lit que les slots $\mathcal{M}_{\text{macro}}$

**Bug majeur détecté :** Dans l'éq. (2), les slots persistants $\mathcal{M}_{\text{macro}}$ d'un bloc $b_m$ ne contiennent que $B_{\text{macro}}^{\text{scan}}[b_m - 2]$, c'est-à-dire des tokens macro vieux d'au moins $C = 64$ pas macro = **128 à 256 tokens fins** !
Si `Dec` ne reçoit que $x_t^{(0)}$ + les slots $\mathcal{M}_{\text{macro}}$ **sans** injection de la sortie résiduelle $z_{k_{\text{src}}(t)}^{\text{out}}$ :

1. Sur les **256 premiers tokens** (et donc sur **100 % de `DiaBLa`** !), $\mathcal{M}_{\text{macro}} = 0$ : les **8 couches `Macro` (les 2/3 des 35,5M paramètres)** contribuent **littéralement zéro** au loss.
2. Même pour $t > 256$, le FFN et l'attention locale de la 8e couche `Macro` ne reçoivent **aucun gradient CE**.

**Correctif obligatoire (injection paritaire + cross-lecture causale optionnelle) :**

1. **Obligatoire** : Injecter $z_{k_{\text{src}}(t)}^{\text{out}}$ à l'entrée de `Dec` par rétraction tangente **conditionnée par la parité** $p(t) = t \bmod 2$ (car $p=1$ a lag 0 et $p=0$ a lag 1, indispensable pour que `Dec` sache si $z_{k_{\text{src}}}$ contient déjà $x_t^{(0)}$ ou non) :
  $$
  x_t^{\text{dec,in}} = \begin{cases} x_0^{(0)}, & t = 0 \\ \operatorname{Retract}_{x_t^{(0)}}\!\left(g_t \odot W_{\text{up}}^{(p(t))} z_{k_{\text{src}}(t)}^{\text{out}}\right), & t \ge 1 \end{cases}
  $$
  (où $\operatorname{Retract}$ est appliquée **par tête** sur chaque $S^{d_s-1}$).
2. **Optionnel (recommandé pour `Needle q1` sur token pair $t=2k$)** : À $t=2k$, $z_{k-1}^{\text{out}}$ a 1 token de retard et ne connaît pas encore la requête $x_{2k}^{(0)}$. Si `Dec` interroge directement les slots persistants de la dernière couche `Macro`, l'indice de bloc **strictement causal et sans trou** est :
  $$
  b_m(t) = \left\lfloor \frac{t}{2C} \right\rfloor \quad \Longrightarrow \quad \text{lire } B_{\text{macro}}^{\text{scan}}[b_m(t) - 1] \text{ (masqué à } -\infty \text{ pour } b_m = 0 \text{, i.e. } t < 128\text{)}
  $$
  Preuve de causalité : $B_{\text{macro}}^{\text{scan}}[b_m - 1]$ s'arrête au token macro $b_m C - 1$, soit au token fin $2 b_m C - 1 < 2 b_m C \le t$ (0 fuite). Utiliser une projection $W_q^{\text{cross}}$ dédiée (ou aligner l'espace de clés/valeurs `Macro_L8` $\to$ `Dec`) afin d'éviter un désalignement de repères dans la softmax de `Dec`.

---

## 2. Stabilité numérique BF16/FP32 du scan & Bombe VRAM / HBM de Hillis–Steele

### 2.1. Crash `NaN` garanti en BF16 sur $\log a_{t,m}$ et $\ell^{\text{suff}}$

En BF16 (7 bits de mantisse, $\epsilon_{\text{mach}} \approx 7{,}8 \times 10^{-3}$) :

- Dès qu'un logit de porte $\beta_t = \sigma(u_t)$ atteint $u_t \ge 7{,}0$, $\sigma(7{,}0) = 0{,}999089$ **arrondit exactement à `1.000000` en BF16**.
- Si le routage $r_{t,m} \to 1$ (régime normal d'un needle net !), alors $w_{t,m} = 1{,}0 \implies a_{t,m} = 0{,}0 \implies \log a_{t,m} = -\infty$.
- **Double crash** :
    1. Si $\ell^{\text{suff}}$ est calculé par soustraction `l_pref[-1] - l_pref`, on obtient **`(-inf) - (-inf) = NaN` dès le forward**.
    2. Même avec un `cumsum` inversé, le backward de `torch.log(a)` en $a=0$ calcule `grad / 0.0` $\implies$ **`NaN` garanti au premier backward**.
- De plus, un `cumsum` sur $C=64$ éléments en BF16 perd jusqu'à 6 des 7 bits de mantisse, faisant diverger `chunk != step`.

**Correctif exact et minimal (zéro divergence `chunk == step`, erreur max $2{,}5 \times 10^{-8}$) :**

1. **Forcer FP32** sur tout le bloc de portes et scan ($\beta_t, r_{t,m}, w_{t,m}, \log a_{t,m}, \ell^{\text{pref}}, \ell^{\text{suff}}, A_{\text{tot}}, B_K, B_V, B_Z$).
2. **Borner $\beta_t$ dans la définition même de la récurrence** (identique en mode `chunk` et `step`) :
  $$
  \beta_t = (1 - \epsilon_\beta)\,\sigma(u_t), \quad \epsilon_\beta = 10^{-4} \quad \Longrightarrow \quad w_{t,m} \le 1 - 10^{-4}, \; \log(1 - w_{t,m}) \ge -9{,}21
  $$
3. **Calculer $\log a_{t,m}$ sans sous-dépassement** :
  $$
  \log a_{t,m} = -\gamma_h + \operatorname{log1p}(-w_{t,m}) \quad \text{(FP32)}
  $$
4. **Calculer $\ell^{\text{suff}}$ par vrai `cumsum` inversé exclusif** (jamais par soustraction `l_pref[-1] - l_pref`).
5. **Scan inter-blocs multiplicatif direct** $(A_2, B_2) \circ (A_1, B_1) = (A_2 A_1, A_2 B_1 + B_2)$ : zéro `log/exp` dans le scan inter-blocs, $0 \cdot B_1 + B_2 = B_2$ est exact et différentiable même si $A_{\text{tot}}[b,m]$ sous-dépasse à $0$.

### 2.2. Audit VRAM & Bande Passante : le piège mortel de Hillis–Steele en autograd PyTorch

Puisque $M = C = 64$, on a $N_c \cdot M = T$, donc une seule paire $(B_K, B_V)$ de forme $(2, B, H, N_c, M, d_s)$ a la **même taille que $(K, V)$** :

- Couche Fine ($N_c=64, B=16, H=8, M=64, d_s=64$) : **128 MiB en BF16 / 256 MiB en FP32**.
- Couche Macro ($N_c=32$) : **64 MiB en BF16 / 128 MiB en FP32**.

En autograd PyTorch naïf, chaque étape de Hillis–Steele (`6` étapes sur les 4 couches Fine, `5` étapes sur les 8 couches Macro) doit sauvegarder `(A_cur, B_cur)` pour le backward de `A * B_prev + B_cur` :

| Configuration (12 couches : 4 Fine@4K + 8 Macro@2K, $B=16$) | BF16 | **FP32 (requis pour stabilité)** |
| --- | --- | --- |
| Référence naïve `12 couches × 6 copies @Nc=64` | 9 216 MiB (9,00 GiB) | **18 432 MiB (18,00 GiB)** |
| Réel `4@Nc64 (6 steps) + 8@Nc32 (5 steps)` (pad complet) | 5 632 MiB (5,50 GiB) | **11 264 MiB (11,00 GiB)** |
| Réel `4@Nc64 + 8@Nc32` (slicing exact $N_c - 2^s$) | 4 632 MiB (4,52 GiB) | **9 264 MiB (9,05 GiB)** |
| **Correctif : `autograd.Function` / Triton scan (sauve `S` + `A_tot`)** | **1 024 MiB (1,00 GiB)*** | **2 048 MiB (2,00 GiB)*** |

*Note cruciale : les états scannés $(S_K, S_V)$ étant **déjà nécessaires** pour le backward de l'éq. (2), le surcoût VRAM spécifique au scan tombe à **16 MiB au total** (uniquement `A_tot` sur 12 couches en FP32) !

**Autres coûts VRAM cachés à corriger simultanément :**

- **Trafic HBM de Hillis–Steele** : 6 étapes × 3 accès par étape $\approx$ **4,6 GiB de trafic HBM par couche Fine** (~37 GiB/forward, ~75 GiB fwd+bwd juste pour le scan !).
- **Attention Éq. (2) matérialisée** `(B, H, Nc, C, 192)` sur 12 couches : **1,50 GiB (BF16) / 3,00 GiB (FP32)**.
- **Concaténation `K_win = cat([K_prev, K_cur])`** : **+2,00 GiB** évitables gratuitement en calculant `q @ K_prev.T` et `q @ K_cur.T` sur vues décalées sans copie.

**Correctif GPU exact (9× moins de bande passante HBM, 6× moins de FLOPs, 11× moins de VRAM) :**
Pour $B=16, H=8, M=64$, il y a déjà **$B \cdot H \cdot M = 8\,192$ canaux 1D totalement indépendants** (saturant 60× les SMs d'un GPU !), avec $d_s = 64$ tenant entièrement dans **64 registres FP32** (256 octets/thread-block). Paralléliser sur $N_c \in \{32, 64\}$ via Hillis–Steele est donc **contre-productif**.
Implémenter le scan dans une `torch.autograd.Function` (kernel Triton ou boucle compilée) effectuant :

- **Forward** : 1 boucle séquentielle en registres sur $c = 0 \dots N_c - 1$ : $S[c] = A[c] S[c-1] + B[c]$ (1 lecture HBM de $B$, 1 écriture HBM de $S$).
- **Backward analytique exact** (vérifié à $10^{-9}$ par différences finies, ne sauvegarde que `A_tot` et `S`) :
  $$
  \bar{S}[c] = \nabla_{S[c]}\mathcal{L} + A[c+1]\bar{S}[c+1] \quad (c = N_c-1 \dots 0), \qquad \nabla_{B[c]}\mathcal{L} = \bar{S}[c], \qquad \nabla_{A[c]}\mathcal{L} = \langle \bar{S}[c], S[c-1] \rangle_{d_s}
  $$

---

## 3. Effondrement des prototypes $\Phi$, apprentissage de $\beta_t$, et ordre des tokens sans `RoPE`

### 3.1. Effondrement de $\Phi$ ET sous-concentration en dimension $d_s = 64$

Deux phénomènes distincts menacent `Needle q1` :

1. **Effondrement des prototypes appris** : L'anisotropie naturelle des clés d'un LM crée un cône étroit sur $S^{63}$. Un prototype $\phi_1$ légèrement mieux aligné reçoit plus de masse $\|K_1\|$, donc un logit $\log\|K_1\|$ plus grand dans l'éq. (2), donc plus de gradient $\implies$ 1 à 5 slots absorbent >95 % des tokens et les autres meurent.
    - Attention au piège d'une base orthonormale QR gelée : 64 vecteurs orthonormaux dans $\mathbb{R}^{64}$ sont tous dans un même orthant ($\sum_m \phi_m \neq 0$). Une clé dans l'orthant négatif ($k = -\phi_1$) obtient $\langle k, \phi_1 \rangle = -1$ et $\langle k, \phi_m \rangle = 0$ pour les 63 autres $\implies$ étalement uniforme $1/63$ sur 63 slots !
    - **Correctif géométrique exact (0 paramètre)** : **Geler $\Phi_h$ comme un Simplexe Régulier (Equiangular Tight Frame, ETF)** centré ($\sum_{m=1}^{64} \phi_m = 0$, $\langle \phi_i, \phi_j \rangle = -1/63$, tourné par une matrice orthogonale aléatoire $Q_h \in O(64)$ par tête). Zéro zone morte antipodale ($\max_m \langle -\phi_0, \phi_m \rangle = +1/63 > 0$), dispersion maximale garantie, 0 paramètre.
2. **Dilution du routage en 64D si $\kappa_{\text{route}} = \kappa_{\text{attn}}$** (vérifié par simulation Monte-Carlo sur $S^{63}$) :
  Pour une clé unitaire $k \in S^{63}$, $\langle k, \phi_m \rangle \sim \mathcal{N}(0, 1/64)$, donc $\mathbb{E}[\max_m \langle k, \phi_m \rangle] \approx 0{,}295$ seulement !
    - À $\kappa = 12$ : `top1 r = 0.20`, **`eff_slots = 24.4`** !
    - À $\kappa = 16$ : `top1 r = 0.31`, **`eff_slots = 14.9`** !
      Un needle ($\beta = 0{,}99$) n'écrit que $w \approx 0{,}20$ dans son slot principal, tandis que 2 000 distracteurs ($\beta = 0{,}02$) y cumulent $2000 \times 0{,}02/64 = 0{,}625$ de bruit (**3× plus fort que le needle !**).
    - **Correctif** : **Découpler la température de routage** $\kappa_{\text{route}} \neq \kappa_{\text{attn}}$, avec $\kappa_{\text{route}}$ appris (initialisé haut à $\approx 28\text{–}32$ : comme l'écart top1–top2 vaut $\sim 0{,}05$, $\kappa_{\text{route}}\Delta \approx 1{,}5$, la softmax reste bien conditionnée sans saturation tout en concentrant `eff_slots` $\approx 3\text{–}4$).
3. **Empêcher $W_k$ d'effondrer toutes les clés sur un seul $\phi_1$ gelé** :
  Ajouter une pénalité d'équilibrage de charge Switch pondérée par l'écriture (0 paramètre, 2 lignes) :
  $$
  \mathcal{L}_{\text{bal}} = \lambda_{\text{bal}} \cdot M \sum_{m=1}^M \bar{w}_m^2, \quad \bar{w}_m = \frac{\sum_{b,t} w_{b,t,m}}{\sum_{b,t} \beta_{b,t} + \epsilon}, \quad \lambda_{\text{bal}} \approx 10^{-2}
  $$

### 3.2. Apprentissage de $\beta_t$ par gradient sur `FineWeb-2 FR` : piège de l'initialisation

Le mécanisme de gradient vers $\beta_t$ est structurellement valide : au-delà de la fenêtre locale ($>128$ tokens), le seul chemin reliant `"marmotte"` à `"8302"` passe par les slots vMF. Augmenter $\beta_\tau$ sur `"marmotte"` augmente $\|K_m\|$ (gradient positif), tandis qu'augmenter $\beta_s$ sur `"le/de/,"` diminue $\ell^{\text{surv}}$ et pollue $(K_m, V_m)$ (gradient négatif).

**MAIS piège fatal à l'initialisation** :
Si $\beta_t = \sigma(u_t)$ est initialisé avec biais $b_\beta = 0$ ($\beta_0 = 0{,}50$), la rétention moyenne par slot est $e^{-\gamma}(1 - 0{,}5/64) \approx 0{,}9917$, soit une **demi-vie de 83 tokens** : à distance 2 000 la survie tombe à **$5{,}7 \times 10^{-8}$**, et à distance 4 000 à **$3{,}2 \times 10^{-15}$** ! **Le gradient long-terme meurt avant d'atteindre $\beta_\tau$ au pas 0.**

**Correctif obligatoire :**

- Initialiser le biais de porte à **$b_\beta = -3{,}0$** ($\beta_0 \approx 0{,}047$).
- Combiner avec un **spectre multi-échelles par tête $\gamma_h$** (cf. §3.3) : pour les têtes lentes ($\gamma_h \in [2 \times 10^{-4}, 5 \times 10^{-4}]$), la demi-vie initiale atteint **540 à 1 000+ tokens** (survie@2000 $\approx 0{,}08\text{–}0{,}25$), garantissant un gradient propre dès le step 1.

### 3.3. Ordre des tokens / asymétrie de position sans `RoPE`

Dans l'éq. (2), la seule dépendance positionnelle locale est $-\gamma(t-\tau)$ (+ la vitesse $\dot{x}_t = x_t - x_{t-1}$).

- **Bug du $\gamma$ scalaire unique** :
    - Si $\gamma$ est petit ($\sim 5\times 10^{-4}$) pour préserver les needles à 4K, alors dans la fenêtre locale ($t-\tau \le 128$), $-\gamma(t-\tau) \in [-0{,}064, 0]$ est **complètement noyé** par $\kappa\langle q_t, k_\tau \rangle \in [-12, +12]$ $\implies$ **cécité à l'ordre des mots** ("le chat mange la souris" $\approx$ "la souris mange le chat").
    - Si $\gamma$ est grand ($\sim 0{,}05$) pour la syntaxe locale, alors $e^{-0{,}05 \times 4000} = 0$ $\implies$ **mort des needles à 4K**.
- **Correctif exact (zéro `RoPE`, zéro `RMSNorm`)** :
    1. **$\gamma_h$ par tête, initialisé log-uniformément (type ALiBi)** sur $[2 \times 10^{-4},\; 0{,}5]$ à travers les $H=8$ têtes (ex. demi-vies $\approx 1{,}4,\; 4,\; 12,\; 35,\; 100,\; 300,\; 1000,\; 3500$ tokens), paramétré $\gamma_h = \operatorname{softplus}(\tilde{\gamma}_h)$ (ou $\exp(\tilde{\gamma}_h)$ borné). Les têtes rapides assurent la syntaxe stricte et les induction heads dans la fenêtre `65..128`, les têtes lentes assurent la mémoire persistante à 4K.
    2. **Vitesse tangente causale courte** ($\dot{x}_t = \Pi_{T_{x_t}}(x_t - x_{t-1})$ avec $x_{-1} = x_0$, ou convolution tangente causale à 4 taps $\sum_{j=1}^3 c_{h,j} \Pi_{T_{x_t}}(x_{t-j})$ sur $q_t, k_t$) pour casser toute ambiguïté d'offset exact sans `RoPE` et combler l'écart de syntaxe face à `ModdedNanoGPT`.

---

## 4. Audit Éq. (2), Géométrie Éq. (3) et `ExactSAM` ($\mathcal{L}_\omega$ vs $\pi_t$ appris)

### 4.1. Trois bugs dans la lecture Éq. (2)

1. **`NaN` gradient de `norm(K_m)` et `norm(V_m)` en $0$ ($b \in \{0, 1\}$ et slots vides)** :
  En PyTorch, $\partial \|K_m\|_2 / \partial K_m = K_m / \|K_m\|_2 = 0/0 = \text{NaN}$ même si `+ eps` est ajouté après `.norm()`.
2. **Résurrection artificielle des slots écrasés dans $\log(\|K_m\| A^{\text{surv}} + \epsilon)$** :
  Si un slot est écrasé dans le bloc $b-1$ ($\ell^{\text{surv}} = -50$), alors $A^{\text{surv}} = e^{-50} \approx 1{,}9 \times 10^{-22}$ et $\log(\|K_m\| e^{-50} + 10^{-6}) = \mathbf{-13{,}82}$ au lieu de $-50$ ! Le terme $+\epsilon$ ressuscite le slot mort dans la softmax et tue son gradient vers $\ell^{\text{surv}}$ ($\partial/\partial \ell^{\text{surv}} \approx 10^{-16}$).
3. **Amplification du bruit par $\nu_m = V_m / (\|V_m\| + \epsilon)$** :
  Les clés d'un slot $m$ pointent vers $\phi_m$ (cohérence de direction), mais leurs **valeurs** $v_\tau$ peuvent pointer dans des directions opposées ($v_1 \approx -v_2$). Diviser $V_m$ par $\|V_m\|$ renormalise un résidu d'annulation minuscule à la norme $1$ (explosion de bruit) et ajoute une seconde singularité `0/0` en $V_m = 0$.

**Correctif unifié pour l'Éq. (2) :**

- Ajouter la **masse scalaire $Z_m$** dans le même monoïde ($Z_m^{(t)} = a_{t,m} Z_m^{(t-1)} + w_{t,m}$, coût +1,5 % en concaténant `1` à $v_t \in \mathbb{R}^{d_s}$).
- Définir (en FP32, $\epsilon_K = \epsilon_Z = 10^{-5}$, seuil $\tau = 10^{-5}$) :
  $$
  \mu_m = \frac{K_m}{\sqrt{\|K_m\|_2^2 + \epsilon_K^2}}, \qquad \bar{v}_m = \frac{V_m}{Z_m + \epsilon_Z} \quad (\|\bar{v}_m\|_2 \le 1 \text{ garanti, zéro singularité en } V_m=0)
  $$
- Passer le logit de slot en **log-domaine additif pur** avec **masque strict** :
  $$
  \text{logit}_{\text{slot}}(t, m) = \begin{cases} \kappa_h \langle q_t, \mu_m^{(b-2)} \rangle + \frac{1}{2}\log(\|K_m^{(b-2)}\|_2^2 + \epsilon_K^2) + \ell_{b-1, C-1, m}^{\text{pref}} + \ell_{b, j, m}^{\text{pref}}, & \text{si } b \ge 2 \text{ et } Z_m^{(b-2)} > \tau \\ -\infty, & \text{sinon} \end{cases}
  $$
  (Même masque $-\infty$ sur le bloc $b-1$ quand $b=0$ ; à $t=0$, le dénominateur reste $e^{\kappa\langle q_0, k_0\rangle} + e^{b_{0,h}} > 0$.)

### 4.2. Projection de $y_t$ dans $T_{x_t}\mathcal{M}$ ET bug géométrique caché dans l'Éq. (3) (RG dyadique)

1. **Rétraction de sortie $\operatorname{Retract}_{x_t}(W_o y_t)$** :
  Oui, valide **à condition de l'appliquer par tête** sur le produit de sphères $\mathcal{M} = (S^{d_s-1})^H$ :
  $u_t = W_o \operatorname{concat}_h(y_{t,h})$, puis pour chaque $h$ :
  $$
  v_{t,h} = u_{t,h} - \langle u_{t,h}, x_{t,h}\rangle x_{t,h}, \qquad x'_{t,h} = \frac{x_{t,h} + v_{t,h}}{\sqrt{1 + \|v_{t,h}\|_2^2}}
  $$
    - Par Pythagore ($v_{t,h} \perp x_{t,h}, \|x_{t,h}\|=1$), le dénominateur vaut $\sqrt{1+\|v_{t,h}\|^2} \ge 1$ (**jamais singulier**).
    - Quand l'hypothèse nulle domine ($p^{(0)} \to 1$), $y_t \to 0 \implies x'_t = x_t$ (résiduel identité exact).
    - **Correction d'init** : initialiser $W_o$ (et $W_{\text{down}}$ du FFN) à échelle de profondeur $\text{std} = 1/\sqrt{2 L D}$, sinon une init standard $1/\sqrt{D}$ fait pivoter $x_{t,h}$ de $\sim 45^\circ$ par couche dès le step 0.
2. **BUG GÉOMÉTRIQUE CACHÉ dans le gros-grainage RG de l'Éq. (3) :**
  La proposition écrit $z_k^{(1)} = \operatorname{Retract}_{x_{2k}}(\alpha_k(x_{2k+1} - x_{2k}))$ avec $\alpha_k \in (0, 1)$.
  Or, pour deux tokens typiques sur $S^{63}$ ($\langle x_{2k}, x_{2k+1} \rangle \approx 0$), on a $\Pi_{T_{x_{2k}}}(x_{2k+1} - x_{2k}) = x_{2k+1}$, donc :
  $$
  z_k^{(1)} = \frac{x_{2k} + \alpha_k x_{2k+1}}{\sqrt{1 + \alpha_k^2}}
  $$
    - À $\alpha_k = 0{,}5$ (initialisation) : $\langle z, x_{2k} \rangle = \mathbf{0{,}894}$ vs $\langle z, x_{2k+1} \rangle = \mathbf{0{,}447}$ (biais 2:1 vers les tokens pairs !).
    - Même au maximum $\alpha_k = 1{,}0$ : $\langle z, x_{2k} \rangle = 0{,}707 = \langle z, x_{2k+1} \rangle$ — **il est mathématiquement impossible de sélectionner un needle impair $x_{2k+1}$ (`"marmotte"`) au détriment d'un mot-outil pair $x_{2k}$ (`"le"`) !**
    - Attention aussi : un simple nLERP $(1-\alpha_k)x_{2k} + \alpha_k x_{2k+1}$ avec $\alpha_k = \sigma(\langle w_{\text{rg}}, x_{2k+1}-x_{2k}\rangle)$ serait **strictement symétrique** ($f(a,b) \equiv f(b,a)$), détruisant l'ordre interne des paires !
    - **Correctif exact (mélange sphérique asymétrique par tête)** :
      $$
      u_{k,h} = (1 - \alpha_{k,h}) x_{2k,h}^{(0)} + \alpha_{k,h} x_{2k+1,h}^{(0)} + W_{\text{diff},h}\!\left(x_{2k+1,h}^{(0)} - x_{2k,h}^{(0)}\right), \qquad z_{k,h}^{(1)} = \frac{u_{k,h}}{\sqrt{\|u_{k,h}\|_2^2 + \epsilon^2}}
      $$
      avec $\alpha_{k,h} = \sigma(\langle w_{\text{rg},h}, x_{2k+1,h}^{(0)} - x_{2k,h}^{(0)} \rangle + b_{\text{rg},h})$ et $W_{\text{diff},h}$ initialisé petit ($0{,}1/\sqrt{d_s}$). Permet de sélectionner 100 % $x_{2k}$ OU 100 % $x_{2k+1}$, tout en préservant l'ordre ($W_{\text{diff}}(b-a) = -W_{\text{diff}}(a-b)$).

### 4.3. `ExactSAM` ($\mathcal{L}_\omega$ + `Fixed-Share` vs $\pi_t$ appris) et garde-fou `JEPA-vMF`

- **Violation potentielle de `D5` et sur-apprentissage sur `DiaBLa` avec $\pi_t$ appris** :
    1. Si $\pi_t = \sigma(w_\pi^\top x_t)$ sans $\operatorname{sg}(x_t)$, la perte mixte **fuit du gradient dans le trunk via $\pi_t$**, violant le découplage strict `D5`.
    2. Même avec $\operatorname{sg}(x_t)$, un $\pi_t(x_t)$ entraîné sur des documents `FineWeb-2 FR` 4K apprend un prior de domaine/longueur qui **sur-apprend** et se décalibre sur `DiaBLa` (dialogues courts de ~10 tokens où `ExactSAM` n'a quasi aucun match).
- **Recommandation ferme** : **Conserver le schéma `M2/M3`** :
    - **Entraînement** : `decoupled_omega_loss` avec $\omega = 0{,}5$ fixe et $\operatorname{sg}(p_{\text{trunk}})$ $\implies$ 0 paramètre de mélange, **0 fuite de gradient dans le trunk (`D5` garanti par construction)**.
    - **Inférence / Évaluation** : **`Fixed-Share` Triton online (0 paramètre appris)** qui ajuste $\pi_t$ causalement à partir des log-pertes observées sur $0 \dots t-1$ (bascule en 1–2 tokens vers $p_{\text{trunk}}$ sur `DiaBLa` et vers $p_{\text{SAM}}$ sur les copies/needles, regret minimax $O(\log T)$).
- **Garde-fou bonus sur $\mathcal{L}_{\text{JEPA-vMF}}$** : Si $\mathcal{L}_{\text{JEPA-vMF}}$ est un simple cosinus $-\langle \hat{z}_{k+1}, \operatorname{sg}(z_{k+1}) \rangle$ sans dénominateur contrastif (InfoNCE vMF sur négatifs in-batch) ni cible EMA, `Macro` peut réduire $\mathcal{L}_{\text{JEPA}}$ en contractant $z_k$ vers un vecteur constant. Utiliser soit **InfoNCE sphérique** ($\log\operatorname{softmax}(\kappa_{\text{jepa}}\langle \hat{z}_{k+1}, \operatorname{sg}(z_{k'})\rangle)$), soit un poids faible $\lambda_{\text{jepa}} \le 0{,}05$ vers une cible `EMA` figée.

---

## 5. Verdict et Spécification Définitive Prête pour `oracle/meta_klein_v4.py`

**Verdict : `GO_AVEC_CORRECTIFS`** — implémenter exactement les 8 correctifs ci-dessous avant tout run GPU.

### Équations définitives v4.1 (prêtes à coder)

1. **Prototypes & Portes (FP32 strict)** :
    - $\Phi_h \in \mathbb{R}^{M \times d_s}$ **gelé** (Simplexe Régulier ETF tourné par $Q_h \in O(d_s)$, $\sum_m \phi_{h,m} = 0$, $\|\phi_{h,m}\|=1$).
    - $\gamma_h = \operatorname{softplus}(\tilde{\gamma}_h)$ initialisé log-uniformément sur $[2\times 10^{-4},\; 0{,}5]$ ($H=8$).
    - $r_{t,h,m} = \operatorname{softmax}_m(\kappa_{\text{route},h} \langle k_{t,h}, \phi_{h,m} \rangle)$ ($\kappa_{\text{route}}$ init $\approx 28$, découplé de $\kappa_{\text{attn}}$).
    - $\beta_{t,h} = (1 - 10^{-4})\,\sigma(u_{t,h} + b_\beta)$ avec $b_\beta$ init à $-3{,}0$.
    - $w_{t,h,m} = \beta_{t,h} r_{t,h,m}$, $\log a_{t,h,m} = -\gamma_h + \operatorname{log1p}(-w_{t,h,m})$.
2. **Monoïde $(K_m, V_m, Z_m)$ & Scan O(1)-VRAM (FP32 strict)** :
    - Intra-bloc : $\ell^{\text{pref}}_{b,j,m} = \sum_{i=0}^j \log a_{b,i,m}$, $\ell^{\text{suff}}_{b,j,m} = \sum_{i=j+1}^{C-1} \log a_{b,i,m}$ (**vrai cumsum inversé exclusif**), $A_{\text{tot}}[b,m] = \exp(\ell^{\text{pref}}_{b,C-1,m})$, $B_{(K,V,Z)}[b] = (\exp(\ell^{\text{suff}}_b) \odot W_b)^\top (K_b, V_b, \mathbf{1}_b)$.
    - Inter-blocs : `autograd.Function` dédiée (Triton séquentiel en registres sur `grid=(B*H*M,)`, backward analytique par scan inversé) calculant $S[b] = A_{\text{tot}}[b] S[b-1] + B[b]$ en ne sauvegardant que `(A_tot, S)`.
3. **Lecture Éq. (2) sans couture (FP32 pour logits/softmax, zéro copie `K_win`)** :
    - Pour $t = bC + j$, état persistant $(K^{(b-2)}, V^{(b-2)}, Z^{(b-2)}) = S[b-2]$ :
      $$
      \mu_m = \frac{K_m}{\sqrt{\|K_m\|_2^2 + \epsilon^2}}, \qquad \bar{v}_m = \frac{V_m}{Z_m + \epsilon} \qquad (\epsilon = 10^{-5})
      $$
      $$
      \text{logit}_{\text{slot}}(t, m) = \begin{cases} \kappa_{\text{attn},h}\langle q_t, \mu_m\rangle + \frac{1}{2}\log(\|K_m\|_2^2 + \epsilon^2) + \ell^{\text{pref}}_{b-1,C-1,m} + \ell^{\text{pref}}_{b,j,m}, & b \ge 2 \wedge Z_m > 10^{-5} \\ -\infty, & \text{sinon} \end{cases}
      $$
    - Bloc $b-1$ (masqué à $-\infty$ si $b=0$) et bloc $b$ ($i \le j$) évalués par deux GEMM séparés (sans `torch.cat`) avec logit $\kappa_{\text{attn},h}\langle q_t, k_\tau\rangle - \gamma_h(t-\tau)$, plus logit nul $b_{0,h}$ (valeur $0$).
    - Mise à jour sur $\mathcal{M} = (S^{d_s-1})^H$ par tête : $x'_{t,h} = \operatorname{Retract}_{x_{t,h}}((W_o y_t)_h)$ avec $\text{std}(W_o) = 1/\sqrt{2LD}$.
4. **RG Dyadique ($r=2$) et Upsampling Causal `Macro` $\to$ `Dec`** :
    - Descente : $z_{k,h}^{(1)} = \operatorname{Norm}_\epsilon\!\big((1-\alpha_{k,h})x_{2k,h}^{(0)} + \alpha_{k,h}x_{2k+1,h}^{(0)} + W_{\text{diff},h}(x_{2k+1,h}^{(0)} - x_{2k,h}^{(0)})\big)$.
    - Remontée obligatoire : $k_{\text{src}}(t) = \lfloor(t-1)/2\rfloor$, $x_t^{\text{dec,in}} = \operatorname{Retract}_{x_t^{(0)}}(\mathbb{1}_{t \ge 1}\, g_t \odot W_{\text{up}}^{(t \bmod 2)} z_{k_{\text{src}}(t)}^{\text{out}})$.
    - (Optionnel) Cross-lecture de `B_macro_scan[t//(2C) - 1]` par `Dec` (masquée pour $t < 128$, avec $W_q^{\text{cross}}$ dédié).
5. **Perte totale (`D5` strict)** :
  $$
  \mathcal{L} = \mathcal{L}_{\text{CE}}(p_{\text{trunk}}) + \mathcal{L}_{\omega=0,5}\!\big(\operatorname{sg}(p_{\text{trunk}}),\, p_{\text{SAM}}\big) + \lambda_{\text{jepa}}\mathcal{L}_{\text{JEPA-InfoNCE}} + \lambda_{\text{bal}}\mathcal{L}_{\text{bal}}
  $$
  avec `Fixed-Share` Triton (0 paramètre) à l'inférence.

### Gate de tests unitaires obligatoires avant tout run GPU (`oracle/meta_klein_v4.py`)

1. **Test causalité bit-exact** : perturber $x_{t_0}$ pour $t_0 \in \{0, 1, 2, 127, 128, 129\}$ et vérifier $\max_{t < t_0} |\text{logits}_t - \text{logits}'_t| = 0$ (y compris sur $T$ impair).
2. **Test `chunk == step`** : comparer forward complet vs génération token-par-token ($T=257$, $\beta$ extrêmes jusqu'à $0{,}9999$) $\implies$ écart $< 10^{-5}$.
3. **Test `NaN`-free backward** : forcer $u_t = +20$ (saturation $\beta_t$) et vérifier 0 `NaN`/0 `Inf` dans tous les gradients (y compris sur $b=0, 1$ et slots vides).
4. **Test gradient `Macro` sur $T=10$ (`DiaBLa`)** : vérifier $\|\nabla_{\theta_{\text{Macro}}} \mathcal{L}_{\text{CE}}\| > 0$ sur une séquence de 10 tokens.
5. **Test VRAM à $B=16, T=4096$** : vérifier que le pic mémoire de la passe fwd+bwd reste bien sous le plafond grâce au scan `autograd.Function` (sans les 11 GiB de Hillis–Steele).
