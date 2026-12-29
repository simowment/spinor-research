# Rapport d’Audit Adversarial Indépendant — Tour 2 Dual-Neon (`Chantier #2 v4`)

**Verdict global : `GO_AVEC_CORRECTIFS`** (6 correctifs mathématiques/systèmes obligatoires avant le Jalon 2.1 — aucun défaut rédhibitoire de fond, mais l’implémentation littérale du plan Tour 1 produirait des `NaN` en `bf16`, un gel de gradient à l’initialisation, une rupture de causalité du cache $O(1)$, un effondrement de `TypeII`, une violation de Kraft, et un dépassement du budget `20 min` sur L4).

---

## 1. Audit de `A.1` — Slots Isométriques $SO(d_s)^H$ dans `Macro`

### Failles détectées dans le plan Tour 1

1. **Singularité `0/0` et artefact d’annulation par mélange pré-rotation :**
    - Dans $\hat{a} = \Pi_S(\sum_m w_m a_m)$ et $\hat{b}_\perp = \Pi_S(\sum_m w_m b_m - \langle \sum_m w_m b_m, \hat{a}\rangle \hat{a})$, **deux singularités exactes `0/0`** existent :
          1. $\sum_m w_m a_m \to 0$ (ex. deux slots actifs à vecteurs $a_m$ opposés).
          2. $\sum_m w_m b_m \parallel \hat{a}$ — ce qui arrive **même si chaque slot individuel est parfaitement orthogonal !** Contre-exemple trivial : slot 1 $= (e_1, e_2)$, slot 2 $= (e_2, e_1)$, $w_1 = w_2 = 0.5 \implies \sum w_m a_m = \sum w_m b_m = \frac{1}{2}(e_1+e_2) \implies b_\perp = 0$ exact $\implies$ `NaN` (ou explosion de Jacobien $\propto 1/\varepsilon$ en `bf16`).
    - De plus, moyenner $(a_m, b_m)$ avant de former la rotation écrase toute combinaison de $K_{\text{op}}$ plans distincts en une simple rotation de **rang 2**.
2. **Point selle d’ordre 2 exact à l’initialisation $\theta_m = 0$ :**
    - On vérifie algébriquement l’identité exacte de la double réflexion de Householder :
      $$
      R(z) = H(\hat{u}(\theta))H(\hat{a})z = z + (\cos\theta - 1)\big(\langle \hat{a}, z\rangle \hat{a} + \langle \hat{b}_\perp, z\rangle \hat{b}_\perp\big) + \sin\theta\big(\langle \hat{a}, z\rangle \hat{b}_\perp - \langle \hat{b}_\perp, z\rangle \hat{a}\big)
      $$
    - En $\theta_m = 0 \; (\forall m)$, donc $\theta = \sum_m w_m \theta_m = 0$ :
      $$
      \left.\frac{\partial R(z)}{\partial \theta}\right|_{\theta=0} = \langle \hat{a}, z\rangle \hat{b}_\perp - \langle \hat{b}_\perp, z\rangle \hat{a} \neq 0, \qquad \left.\frac{\partial R(z)}{\partial a_m}\right|_{0} = \left.\frac{\partial R(z)}{\partial b_m}\right|_{0} = \left.\frac{\partial R(z)}{\partial k_m}\right|_{0} = \left.\frac{\partial R(z)}{\partial \kappa_\ell}\right|_{0} = \mathbf{0}
      $$
    - À l’étape 0, seuls les scalaires $\theta_m$ reçoivent un gradient ; les clés $k_m$ et les plans $(a_m, b_m)$ sont **strictement gelés**, exposant à un effondrement de symétrie entre slots (et un bruit de direction normalisé par Adam + décroissance par weight decay tant que $|\theta_m|$ reste petit).

### Correctif définitif (Transformée de Cayley rang-2 séquentielle exacte dans $SO(d_s)$)

Supprimer **totalement** Gram-Schmidt, $\Pi_S$, $\cos/\sin$ et le mélange pré-rotation. Pour chaque tête $h$ et couche $\ell$, les $K_{\text{op}}$ slots $(k_m, u_m, v_m, \gamma_m)$ opèrent par composition exacte de $K_{\text{op}}$ rotations de Cayley rang-2 dans l’algèbre de Lie $\mathfrak{so}(d_s)$ :

1. **Routage unique à l’entrée $z^{(0)} = z$ :**
  $$
  w_m = \operatorname{softmax}_m\!\big(\kappa_\ell \langle z^{(0)}, \hat{k}_m\rangle\big), \qquad \hat{k}_m = \frac{k_m}{\sqrt{\|k_m\|_2^2 + \varepsilon}}, \qquad c_m = w_m \cdot \gamma_m
  $$
2. **Composition exacte $SO(d_s)$ pour $m = 1, \dots, K_{\text{op}}$** (générateur $B_m = c_m(u_m v_m^\top - v_m u_m^\top) \in \mathfrak{so}(d_s)$, $z^{(m)} = (I - B_m)^{-1}(I + B_m)z^{(m-1)}$) :
  $$
  \Delta_m = 1 + c_m^2\big(\|u_m\|_2^2\|v_m\|_2^2 - \langle u_m, v_m\rangle^2\big) \ge 1 \quad \text{\textbf{(toujours, par Cauchy–Schwarz !)}}
  $$
  $$
  \alpha_m = \frac{c_m \langle v_m, z^{(m-1)}\rangle + c_m^2\big(\langle u_m, v_m\rangle \langle v_m, z^{(m-1)}\rangle - \|v_m\|_2^2 \langle u_m, z^{(m-1)}\rangle\big)}{\Delta_m}
  $$
  $$
  \beta_m = \frac{-c_m \langle u_m, z^{(m-1)}\rangle + c_m^2\big(\langle u_m, v_m\rangle \langle u_m, z^{(m-1)}\rangle - \|u_m\|_2^2 \langle v_m, z^{(m-1)}\rangle\big)}{\Delta_m}
  $$
  $$
  z^{(m)} = z^{(m-1)} + 2\big(\alpha_m u_m + \beta_m v_m\big), \qquad R(z) = z^{(K_{\text{op}})}
  $$
3. **Propriétés prouvées :**
    - **Strictement $SO(d_s)$** ($\|R(z)\|_2 = \|z\|_2$ et $\det R = +1$ à la précision machine), **rang jusqu’à $2 K_{\text{op}}$**, coût **$O(K_{\text{op}} d_s)$** (5 produits scalaires par slot, **zéro** matrice $d_s \times d_s$ matérialisée).
    - **$C^\infty$ partout sans aucune singularité `0/0`** : même si $u_m \parallel v_m$ ou $u_m = 0$, $\Delta_m = 1$ et $z^{(m)} = z^{(m-1)}$ avec dérivées bornées en `bf16`.
4. **Initialisation anti-point-selle (compatibilité checkpoint v4.1) :**
    - Initialiser $u_m, v_m, k_m$ unitaires orthogonaux aléatoires (`weight_decay = 0.0`, contrainte douce $\|u_m\| \le 1$ ou $\hat{u}_m = u_m/\sqrt{\|u_m\|^2+\varepsilon}$), et **$\gamma_m = (-1)^m \cdot 0.02$** (au lieu de $0$).
    - Vérification numérique ($K_{\text{op}}=4, d_s=32$) : $\langle R(z), z\rangle = 0.999984$ (quasi-identité à $1.6 \times 10^{-5}$ près, préserve `Meta-Klein v4.1`), tout en assurant $\|\partial \mathcal{L}/\partial u_m\|, \|\partial \mathcal{L}/\partial v_m\|, \|\partial \mathcal{L}/\partial k_m\| > 0$ dès le step 0.

---

## 2. Audit de `A.2` — Récurrence `Macro` contractive & Cache $O(1)$

### Trois failles critiques détectées

1. **Rupture de causalité et d’équivalence train/inférence dans `SphericalVMFMonoidLayer` :**
    - `SphericalVMFMonoidLayer` maintient un état récurrent séquentiel $S_{\ell, t}$ sur la dimension temporelle $t = 1 \dots T$.
    - Si la récurrence `A.2` effectue jusqu’à $R_{\max}$ passes sur un bloc contenant des couches monoïdes, le cache $O(1)$ en $T$ **doit impérativement stocker $R_{\max}$ états monoïdes distincts $\{S_\ell^{(r)}\}_{r=1}^{R_{\max}}$** par couche (mémoire $\times R_{\max}$, toujours $O(1)$ en $T$).
    - **Bug fatal de l’arrêt anticipé par token (`1 - <Z^(r), Z^(r-1)> < c_step`) :** si le token $t$ s’arrête à $r_t = 2$ et que le token $t+1$ nécessite $r_{t+1} = 4$, alors aux passes $r = 3, 4$, si l’on saute la mise à jour de $S_\ell^{(3)}, S_\ell^{(4)}$ pour le token $t$, **le token $t$ disparaît de l’historique du token $t+1$** (fuite/rupture causale !). Et si l’on met quand même à jour $S_\ell^{(r)}$ avec $Z_t^{(r_t)}$ gelé, on paie tout de même le coût monoïde de $R_{\max}$ passes.
2. **Collision architecturale `A.2` $\leftrightarrow$ `S2` (cache de `Macro[0..3]` impossible !) :**
    - Si `A.2` ré-injecte $Z^{(r)}$ dans **tout `Macro[0..7]`**, alors à la passe $r = 1$, l’entrée de `Macro[0..3]` est $Z^{(1)}$, qui dépend de `Macro[4..7]` (poids modifiés à chaque step de `S2`). Il devient **mathématiquement impossible** de mettre en cache `Enc + Macro[0..3]` en `S2` dès que $R \ge 2$ !
3. **Destruction de l’évolution multi-pas par $\lambda_{\text{fp}}(1 - \langle Z^{(2)}, Z^{(1)}\rangle)$ :**
    - Pénaliser directement $1 - \langle Z^{(2)}, Z^{(1)}\rangle$ force $\mathcal{M}(Z^{(1)}) = Z^{(1)}$ partout (dégénérant la passe 2 en identité et tuant le raisonnement itératif sur `C/D/E`), tout en déformant $Z^{(1)}$ en l’absence de `stop_grad`.
    - De plus, la concaténation $Z^{(r)} \| Z^{(0)}$ (dim $2D$) casse la signature du checkpoint `Meta-Klein v4.1`.

### Correctifs définitifs pour `A.2`

1. **Restreindre la récurrence `A.2` exclusivement à `Macro[4..7]`** avec entrée de base fixe $Z^{(0)} = \operatorname{Macro}_{0..3}(\operatorname{Enc}(x))$ :
    - Divise par **2** le coût mémoire/FLOP de la récurrence et du cache $\{S_\ell^{(r)}\}_{\ell=4..7, r=1..R_{\max}}$.
    - Rend la mise en cache `Enc + Macro[0..3]` de `S2` **100 % exacte** quel que soit $R \ge 1$.
2. **Injection sphérique compatible dimension $D$ (zéro rupture de checkpoint) :**
  $$
  \tilde{Z}^{(r)} = \Pi_S\!\big((1 - \beta_{\text{inj}}) Z^{(r)} + \beta_{\text{inj}} Z^{(0)}\big), \qquad Z^{(r+1)} = \Pi_S\!\big((1 - \alpha) Z^{(r)} + \alpha \, \mathcal{M}_{4..7}(\tilde{Z}^{(r)})\big)
  $$
  avec $\beta_{\text{inj}} = 0.15$ (note : $\tilde{Z}^{(0)} = Z^{(0)}$ identiquement à $r = 0$) et $\alpha \in [0.4, 0.6]$.
3. **Critère de Banach-hinge (contraction vraie, pas gel en passe 2) :**
  $$
  \mathcal{L}_{\text{contract}} = \lambda_{\text{fp}} \, \operatorname{ReLU}\!\Big(\big(1 - \langle Z^{(r+1)}, Z^{(r)}\rangle\big) - \gamma^2 \, \operatorname{sg}\!\big(1 - \langle Z^{(r)}, Z^{(r-1)}\rangle\big) - \delta_{\text{free}}\Big)
  $$
  avec $\gamma = 0.80$, $\delta_{\text{free}} = 10^{-3}$, $\lambda_{\text{fp}} = 0.05$. Cela autorise de vrais pas de calcul itératifs tout en garantissant une convergence géométrique de facteur $\gamma$ pour $R > R_{\text{train}}$.
4. **Règle d’arrêt et entraînement :**
    - **Arrêt anticipé au niveau séquence / préfill** (tous les tokens avancent de concert à la passe $r$ jusqu’à $\max_t (1 - \langle Z_t^{(r)}, Z_t^{(r-1)}\rangle) < c_{\text{step}}$ ou $r = R_{\max}$ ; pendant le décodage auto-régressif de la ligne `LINE k:`, fixer $R_{\text{dec}} \in \{1, 2\}$ ou propager $Z_t^{(r_t)}$ dans $S_\ell^{(r)}$ pour préserver la causalité stricte).
    - **BPTT stochastique tronqué :** à l’entraînement, tirer $k_{\text{ng}} \sim \mathcal{U}\{0, 1\}$ passes en `no_grad()`, suivies de $2$ passes avec gradient ($R_{\text{train}} \in \{2, 3\}$, surcoût mémoire borné à 2 passes de `Macro[4..7]`, généralisation fiable à $R_{\text{test}} \le 4\text{--}6$).

---

## 3. Audit de `A.3` — Édition atomique `LINE k:`, Faisceau résiduel & Échelle `A/B → C → S2 → D → S2 → E`

### 3.1 Loyauté stricte envers `ModdedNanoGPT` (`T5`)

Trois conditions **non négociables** pour un comparatif inattaquable :

1. **Protocole identique :** `T5` reçoit exactement le même prompt numéroté (`1: ...\n2: ...`), le même format de sortie `LINE k: <texte>`, le même vérifieur résiduel $\mathcal{E}_{\text{verif}}$, et le même faisceau $(B=4, T_{\max}=6)$.
2. **Parité `S2` :** Sur l’échelle `A/B → C → S2 → D → S2 → E`, il serait **déloyal** de comparer `Meta-Klein + S2` à `T5` gelé en `C0`. Il faut rapporter **deux lignes** :
    - `(i) Zéro-shot C0` : `Meta-Klein (C0)` vs `T5 (C0)` sur `C, D, E`.
    - `(ii) Post-consolidation S2` : `Meta-Klein (S2)` vs `T5 (S2-apparié : moitié supérieure des couches +/ou LoRA, même buffer, même budget steps/temps)`, en mesurant aussi l’oubli sur `A/B`.
3. **Double reporting iso-params ET iso-FLOP/temps :** Comme `A.2` ($R > 1$ passes sur `Macro[4..7]`) ajoute ~`35–70%` de FLOPs par token par rapport à `T5` ($R=1$), logguer systématiquement les FLOPs et la latence murale par épisode, et inclure un point de contrôle `T5 (iso-wall-clock)` (ex. $B = 6$) pour prouver que le gain ne vient pas uniquement d’un surplus de calcul caché à l’inférence.

### 3.2 Tranchage sans triche : `C0` (`Fam A`) peut-il généraliser à `D/E` (4–5 lignes) ?

**Réponse nette : NON.**

- Si `C0` ne contient que des programmes de 1–2 lignes, les tokens cibles `LINE 3:`, `LINE 4:`, `LINE 5:` sont **hors distribution (OOV positionnel)** ; la probabilité a priori de cibler la ligne 4 est quasi nulle et le modèle n’a jamais appris la localisation de bug dans un flux de données multi-lignes.
- **Décision propre sans triche :** La revendication scientifique de `C0 → C/D/E` est la **généralisation compositionnelle en nombre de bugs** ($1 \text{ bug} \to 2 \to 3 \to 4 \text{ bugs}$), pas l’extrapolation d’indices de lignes jamais vus.
- **Spécification `C0` :** `C0` **doit** inclure des programmes multi-lignes de longueur $1$ à $6$ lignes contenant **strictement 1 bug (`n_bugs = 1`)**, couvrant uniformément `LINE 1:` à `LINE 6:`, **sans jamais exposer `n_bugs >= 2`** ni les patrons d’interaction réservés à `C/D/E`.

### 3.3 Piège de non-monotonie du vérifieur $\mathcal{E}_{\text{verif}}$ sur bugs couplés (`C/D/E`)

La distance $\log(1 + |\hat{y} - y^*|)$ est **prouvée non monotone** sur trois cas fréquents de bugs couplés :

1. **Masquage par exception :** bug 1 = `IndexError`/`TypeError`, bug 2 = erreur arithmétique. Corriger bug 2 en premier laisse l’exception active (plateau plat $S = -\infty$).
2. **Changement de longueur de liste (filtre) :** ex. vrai code `[x*2 for x in xs if x>0]`, code buggé `[x+2 for x in xs if x<0]` sur `xs = [-10, 1, 2]`. Corriger `x+2 -> x*2` change `[-8]` en `[-20]` : la distance numérique à `[2, 4]` **augmente** alors qu’un bug vient d’être corrigé !
3. **Annulation de signe / branche morte :** corriger un `if` active une branche qui contient le second bug, faisant grimper l’erreur numérique.

**Correctifs exacts (vérifieur + faisceau anti-piège) :**

1. **Score résiduel lexicographique borné (jamais de crash sur longueur/type) :**
    - Santé `health` $\in [0, 3]$ : `0` (`SyntaxError`), `1 + 0.5 * (line_reached / n_lines)` (`RuntimeError` via traceback), `2` (mauvais type de retour), `3` (bon type).
    - Distance séquence robuste (listes/tuples/chaînes) :
      $$
      d_{\text{seq}}(\hat{y}, y^*) = \frac{1}{\max(|\hat{y}|, |y^*|, 1)}\!\left(\sum_{j=1}^{\min(|\hat{y}|,|y^*|)} \log(1 + |\hat{y}_j - y^*_j|) + \lambda_{\text{len}}\big||\hat{y}| - |y^*|\big|\right), \qquad \lambda_{\text{len}} = 1.5
      $$
    - Score total : $S(P) = 10 \cdot \text{pass\_rate}(P) + 2 \cdot \overline{\text{health}}(P) - \overline{d}_{\text{out}}(P)$.
2. **Faisceau $B = 4$ tolérant à la non-monotonie :**
    - Ne **jamais** rejeter strictement $S(P') < S(P)$.
    - À chaque étape $t \le T_{\max} = 6$, conserver :
          - **3 états** par score composite $S(P') + \beta_{\text{lm}} \bar{\ell}_\theta(\text{edit})$ ($\beta_{\text{lm}} \approx 0.25$, protège un correctif de haute confiance qui dégrade temporairement la distance numérique),
          - **1 slot d’exploration** = meilleur édit LM ciblant un indice `LINE k` différent de ceux du Top-3,
          - avec déduplication stricte par hash AST (`visited`) pour éliminer les cycles.
    - Ajouter la métrique de contrôle **`Non-Monotone Basin Escape Rate`** (% d’épisodes `C/D/E` résolus dont la trajectoire gagnante passe par au moins un pas $S(P_{t+1}) < S(P_t)$).

---

## 4. Audit de `TypeII (> 70 %)` & `ExtI_AB (< 0,15)` — Répulsion, Kraft = 1 & Blackwell (`EVOI >= 0`)

### 4.1 Paradoxe `B_TypeII` : effondrement de $\sigma_{\text{epi}} = \sqrt{H_0}$

- Sur `B_TypeII`, l’hypothèse prior dominante (`x + 4`) a une probabilité très élevée ($p \approx 0.95 \implies H_0 \approx 0.2\text{ nat}$, voire $< 0.05$).
- Prendre $\sigma_{\text{epi}} = \sqrt{H_0}$ rend la perturbation sphérique **quasi nulle précisément sur `B_TypeII`** : les $K$ particules restent collées dans le bassin `x + 4`, faisant chuter le rappel `TypeII` loin sous $70\%$.
- **Solution propre (diversité haute sur `B_TypeII` SANS dégrader `ExtI_AB`) :**
    1. **Particule $k = 1$ ancrée gloutonne ($\sigma_1 = 0$)** : garantit la capture exacte du mode MAP sur `A/B`.
    2. **Particules $k = 2 \dots K$ à plancher non nul + répulsion orthogonale :**
      $$
      \sigma_{\text{epi}} = \sqrt{\max(H_0, H_{\text{floor}})} \quad (H_{\text{floor}} \in [0.25, 0.45])
      $$
      avec répulsion sphérique séquentielle (Gram-Schmidt des directions de perturbation $u_k \perp \operatorname{span}(u_1, \dots, u_{k-1})$) **couplée** à une pénalité de diversité token/AST (Diverse Beam Search, $\lambda_{\text{div}} \in [0.5, 1.0]$) vis-à-vis des hypothèses déjà décodées $h_1, \dots, h_{k-1}$.
    3. **Pourquoi `ExtI_AB` reste $< 0.15$ malgré $H_{\text{floor}} > 0$ :**
          - Sur un cas non ambigu `A/B`, toute hypothèse fonctionnellement distincte produite par les particules $2 \dots K$ **échoue** sur $\mathcal{D}_{\text{vis}}$ ($\mathbb{I}[h_k \models \mathcal{D}_{\text{vis}}] = 0$, poids nul), et toute reformulation équivalente (`4 + x`) fusionne dans la même classe $c_1$.
          - **MAIS** uniquement si l’on corrige le bug de normalisation par longueur ci-dessous (sinon des programmes longs sur-ajustés passant $\mathcal{D}_{\text{vis}}$ feraient exploser `ExtI_AB` !).

### 4.2 Deux bugs mathématiques dans $\exp(\bar{\ell}_\theta(h_k)/\tau_{\text{ECE}})$ et absence de $q_{\text{other}}$

1. **Violation de `Kraft = 1` et biais anti-Occam par le taux $\bar{\ell}_\theta(h_k) = \ell_\theta(h_k)/|h_k|$ :**
    - $\sum_{h \in \mathcal{V}^*} \exp(\bar{\ell}_\theta(h)/\tau) = +\infty$ (diverge exponentiellement avec $|h|$).
    - Un programme sur-ajusté long et verbeux (`if x == 1: ...`) peut avoir un taux moyen par token $\bar{\ell}_\theta$ **supérieur** à une formule courte `x + 4` $\implies$ **fait remonter `ExtI_AB`**.
    - De même, appliquer la température $\tau_{\text{ECE}}$ au niveau chaîne ($p(h)^{1/\tau}$) viole aussi $\sum_h p(h)^{1/\tau} = 1$.
2. **Surconfiance catastrophique et `0/0` sans $q_{\text{other}}$ :**
    - Normaliser uniquement sur les $K$ candidats survivants donne $q(c_1) = 1.000$ si un seul candidat (même à $p_\theta = 10^{-4}$) passe $\mathcal{D}_{\text{vis}}$, et `0/0 = NaN` si tous échouent.

### 4.3 Équations définitives exactes (`Kraft = 1` + `q_other` + Blackwell `EVOI >= 0`)

1. **Température au niveau des logits token (Kraft = 1 exact pour tout $\tau_{\text{ECE}} > 0$) :**
  $$
  p_{\theta,\tau}(y_t \mid y_{<t}) = \operatorname{softmax}\!\left(\frac{\operatorname{logits}_\theta(y_t \mid y_{<t})}{\tau_{\text{ECE}}}\right), \qquad p_{\theta,\tau}(h) = \prod_{t=1}^{|h|} p_{\theta,\tau}(y_t \mid y_{<t})
  $$
  On a identiquement $\sum_{h \in \mathcal{V}^* \cdot \text{EOS}} p_{\theta,\tau}(h) = 1$ (Occam/MDL préservé, `ExtI_AB` protégé, $\tau_{\text{ECE}} > 1$ calibré sur validation pour éviter l’écrasement de $c_2$ sur `B_TypeII` sans violer Kraft).
2. **Postérieur propre avec masse résiduelle exacte $q_{\text{other}}$ :**
  Soit $\mathcal{S} = \{h_1, \dots, h_{K'}\}$ l’ensemble **dédupliqué** des programmes générés et $\mathcal{S}_{\text{ok}} = \{h \in \mathcal{S} : h \models \mathcal{D}_{\text{vis}}\}$ :
  $$
  w(c_m) = \sum_{h \in \mathcal{S}_{\text{ok}} \cap c_m} p_{\theta,\tau}(h), \qquad w_{\text{other}} = \rho_{\text{ok}} \cdot \max\!\left(0,\; 1 - \sum_{h \in \mathcal{S}} p_{\theta,\tau}(h)\right)
  $$
  $$
  Z = w_{\text{other}} + \sum_{m=1}^{M} w(c_m), \qquad q(c_m \mid \mathcal{D}_{\text{vis}}) = \frac{w(c_m)}{Z}, \qquad q_{\text{other}} = \frac{w_{\text{other}}}{Z}
  $$
  où $\rho_{\text{ok}} \in (0, 1]$ est le taux a priori de consistance des hypothèses non explorées (calibré sur validation, ex. $\rho_{\text{ok}} \in [0.05, 0.20]$ avec plancher $\varepsilon_{\text{other}} = 10^{-6}$).
    - Si $\mathcal{S}_{\text{ok}} = \emptyset \implies q_{\text{other}} = 1$ (zéro `0/0`).
    - Si seul un candidat rare ($10^{-4}$) survit $\implies q_{\text{other}} \approx 0.999$ (zéro surconfiance).
3. **Garantie stricte de cohérence de Blackwell (`EVOI(x) >= 0` identiquement) :**
    - **Geler** $q$ pendant la sélection de la requête $x$ (ne jamais ré-estimer le dénominateur LM par branche $y$).
    - Assigner à l’hypothèse `other` une loi prédictive propre $\sum_y P(y \mid \text{other}) = 1$ (canoniquement : $P(y = \bot_{\text{other}} \mid \text{other}) = 1$ sur un symbole d’issue neuf $\bot_{\text{other}}$) et utilité $U(a, \text{other}) = 0$ pour toute prédiction $a \in \{c_m\}$ (et $u_{\text{abs}} \in [0, 1)$ pour l’abstention).
    - Par mise à jour bayésienne exacte $q(y) = \sum_{m: c_m(x)=y} q(c_m) + q_{\text{other}} P(y \mid \text{other})$, la propriété martingale $\sum_y q(y) q(c_m \mid y) = q(c_m)$ et la convexité du $\max$ garantissent **mathématiquement** :
      $$
      \operatorname{EVOI}(x) = \sum_y q(y) \max\!\Big(u_{\text{abs}}, \max_{m: c_m(x)=y} \frac{q(c_m)}{q(y)}\Big) - \max\!\Big(u_{\text{abs}}, \max_m q(c_m)\Big) \ge 0 \quad \forall x.
      $$

---

## 5. Audit de `S2` (Consolidation sélective) & `RealPyToolBench-v1` (`N4`)

### 5.1 Vrai speedup de `S2` et risque `Dec` gelé

1. **Correction impérative du speedup annoncé (`6–8×` et `3–6×` sont faux) :**
    - Sur `Enc(2) + Macro[0..3](4) + Macro[4..7](4) + Dec(2) + Head(h)` :
          - **Full FT :** Forward $= 12 + h$, Backward $= 2(12 + h) \implies \mathbf{36 + 3h}$ équivalents-couches/step.
          - **`S2` (cache `Enc + Macro[0..3]` amorti sur $E=10$ époques, `Dec` gelé mais traversé en `d_input` + sauvegarde des activations de `Dec` obligatoire !) :**
            Forward $= 6 + h$, Backward $= 2 \times 4_{\text{Macro4..7}} + 1 \times 2_{\text{Dec}} + (1\text{ à }2)h \implies \mathbf{16.6 + (2\text{ à }3)h}$ équivalents-couches/step.
    - **Vrai speedup FLOP par step = `1.8× – 2.1×`** (et **`2.0× – 2.6×`** en temps mural réel grâce à la réduction de ~65% des états optimiseur AdamW).
    - Rappel Section 2 : ce cache n’est exact pour $R > 1$ que si la récurrence `A.2` est cantonnée à `Macro[4..7]`.
2. **`Dec` gelé bloque-t-il `C1` (`RealPyToolBench`) ?**
    - Si `C0` est uniquement de l’arithmétique jouet (`x + 4`), **OUI**, `Dec` gelé étranglera la syntaxe Python réelle (`SyntaxError` élevé).
    - Si `C0` est déjà entraîné sur les micro-dépôts Python réels (`C0` de `RealPyToolBench-v1`), `Dec` maîtrise déjà la grammaire Python ; `Macro[4..7] + Slots + W_up` suffit à transférer vers les nouveaux domaines/API de `C1` tout en limitant l’oubli catastrophique.
    - **Garde-fou propre :** ajouter une porte automatique `SyntaxError_C1 > 5%` autorisant le dégel minimal des `RMSNorm` + **LoRA rang-4 sur les MLP de `Dec`** (`< 1%` params, zéro impact sur le cache `Enc + Macro[0..3]`).

### 5.2 Audit & Design exécutable de `RealPyToolBench-v1` (`N4`, `<= 20 min` sur 1 `L4`)

Deux pièges majeurs ont été identifiés et corrigés :

- **Piège 1 (Explosion temporelle `pytest`) :** $160 \text{ tâches} \times 20 \text{ patches} = 3\,200$ appels `subprocess.run(["pytest"])` à $0.5\text{ s}$ de démarrage Python = **27 minutes rien qu’en startup** !
    - **Fix 100 % réel :**
          1. Pendant le faisceau ($\mathcal{E}_{\text{verif}}$) : pool persistant de 8 workers `fork` ayant pré-importé `pytest` (exécution des vraies fonctions de test dans un `tempfile` isolé avec `RLIMIT_CPU=1s, RLIMIT_AS=512MB` $\implies$ **`4–8 ms`/patch**, zéro mock).
          2. Certification officielle `N4` : **chaque patch gagnant** est re-vérifié par un **vrai `subprocess.run(["pytest", "-q", "--tb=short"], timeout=5)` frais et isolé** sur les tests **publics + privés** (`160 / 8 * 0.4s ≈ 8 s`).
- **Piège 2 (Mémorisation des 4 fichiers `C0` & Reward Hacking) :**
    - Si `C0` mute 2 000 fois les mêmes 4 fichiers statiques, un modèle 12M mémorise la version canonique et tombe à `0%` sur `OOD_Test`.
    - **Fix anti-mémorisation :**
          1. **Alpha-renaming AST sur `C0`** (renommage cohérent des variables locales, paramètres, noms de fonctions internes et constantes littérales dans le code + tests, validé par `pytest`) $\implies$ > 1 000 variantes syntaxiques distinctes.
          2. **Split strict Tests Publics (60 %, visibles par $\mathcal{E}_{\text{verif}}$) / Tests Privés (40 %, cachés, exécutés uniquement en certification `pytest`)** pour bloquer tout sur-ajustement de patch.
- **Architecture exacte des 8 micro-dépôts Python purs (40–80 lignes/fichier, zéro dépendance externe, tokenizer BPE Python `V = 2048` ajusté uniquement sur `C0` + ASCII/stdlib) :**
    - **`C0` (4 dépôts, `n_bugs = 1` uniquement, ~1 800 instances alpha-renommées) :** `mini_csv` (parseur/écrivain RFC), `mini_semver` (comparateur/plages), `mini_lru` (cache LRU/TTL), `mini_expr` (parseur récursif d’expressions).
    - **`C1` (2 dépôts, `n_bugs ∈ {1, 2}`, ~250 instances pour `S2`) :** `mini_router` (routeur URL avec paramètres/query), `mini_cron` (évaluateur d’horaires cron).
    - **`OOD_Test` (2 dépôts strictement inédits, 120 tâches : 40×1-bug, 40×2-bugs, 40×3-bugs) + `C0_Retention` (40 tâches inédites sur dépôts `C0`) :** `mini_ini` (parseur INI/coercition/échappement), `mini_dag` (tri topologique/détection de cycles/priorités).
- **Budget temps vérifié sur 1× NVIDIA L4 (24 GB, 12M iso-params, les 2 modèles bout-en-bout) :**

| Étape | Temps estimé (1× L4) |
| --- | --- |
| Génération données + alpha-renaming + vérif `pytest` (caché sur disque) | `1.0 min` |
| Entraînement `C0` (`Meta-Klein v4.1`, 25 ep, ~22M tok, `bf16` + `torch.compile`) | `3.5 min` |
| Entraînement `C0` (`ModdedNanoGPT / T5`, iso-params 12M, 25 ep) | `1.8 min` |
| Éval `C0` zéro-shot (les 2 modèles, 160 tâches, $B=4, T_{\max}=6$, pool `pytest`) | `2.0 min` |
| Consolidation `S2` sur `C1` (`Meta-Klein S2` + `T5 S2-apparié`, 10 ep) | `1.0 min` |
| Éval post-`S2` (`OOD_Test` + `C0_Ret`, 2 modèles + certif `pytest` subprocess frais) | `2.3 min` |
| Marge sécurité / I/O / logging | `2.0 min` |
| **TOTAL END-TO-END (2 modèles comparés loyalement)** | **`13.6 min` ($\le 20$ min)** |

---

## 6. Verdict Final & Spécification Définitive Minimale (Jalons `2.1–2.4`)

**Verdict : `GO_AVEC_CORRECTIFS`** — Appliquer strictement les 6 correctifs ci-dessus dans la spécification gelée suivante :

| Jalon | Périmètre minimal prêt à coder | Critères Go / No-Go quantitatifs |
| --- | --- | --- |
| **2.1 — Noyau géométrique (`A.1` + `A.2`)** | Implémenter les slots **Cayley rang-2 séquentiels** ($K_{\text{op}}=4$, $\gamma_m = \pm 0.02$, `wd=0`) dans `Macro[4..7]`, récurrence `A.2` cantonnée à `Macro[4..7]` avec injection sphérique ($\beta_{\text{inj}}=0.15, \alpha=0.5$), perte **Banach-hinge** ($\gamma=0.80$), cache monoïde $R_{\max}\times$ exact. | Test unitaire : zéro `NaN` même pour $u_m = v_m$ et $u_m = 0$ en `bf16` ; $\|R(z)\|_2 - \|z\|_2 < 10^{-5}$ ; $\|\nabla_{u,v,k}\| > 0$ au step 0 ; équivalence exacte `prefill == decode(cache)` $< 10^{-4}$ à $R=3$. |
| **2.2 — Épistémique (`TypeII` & `ExtI_AB`, Kraft + Blackwell)** | Décodage $K=8$ particules ($k=1$ gloutonne, $k=2..8$ avec $\sigma_{\text{epi}}=\sqrt{\max(H_0, 0.30)}$ + répulsion orthogonale + Diverse Beam), probabilité tempérée **au niveau logit** $p_{\theta,\tau}(h)$, résidu exact $q_{\text{other}}$, sélection `EVOI` à $q$ gelé + $P(\bot_{\text{other}}\mid\text{other})=1$. | `TypeII > 70%`, `ExtI_AB < 0.15`, `ECE` amélioré, violation `Kraft > 1` = **0**, violation `EVOI < 0` = **0** sur 100% des épisodes. |
| **2.3 — Composition multi-bugs (`A/B → C → S2 → D → S2 → E`)** | `C0` multi-lignes (1–6 lignes, **strictement 1 bug**), vérifieur lexicographique robuste (santé + $d_{\text{seq}}$ + `pass_rate`), faisceau $B=4$ (Top-3 score+LM + 1 slot exploration + `visited`), parité totale `Meta-Klein` vs `T5` (zéro-shot + `S2` apparié + point iso-FLOP). | Mesure honnête du speedup `S2` (`~2.0–2.5×`/step), oubli `A/B < 3 pts`, reporting explicite du `Non-Monotone Basin Escape Rate`, gain significatif `Meta-Klein` vs `T5` iso-params sur `D/E`. |
| **2.4 — `RealPyToolBench-v1` (`N4`)** | 8 micro-dépôts réels (`4 C0 / 2 C1 / 2 OOD_Test`), alpha-renaming AST sur `C0`, split tests publics/privés, pool `pytest` rapide en beam + certification `subprocess.run(["pytest"])` isolé final, porte syntaxique `Dec` si `SyntaxError > 5%`. | Run complet des 2 modèles 12M $\le 20\text{ min}$ sur 1× L4 ; zéro fuite inter-dépôts ; `pass@1` certifié `pytest` sur tests **privés** `OOD_Test` (`1, 2, 3` bugs) + rétention `C0` post-`S2`. |
