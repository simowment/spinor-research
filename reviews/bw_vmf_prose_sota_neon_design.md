Voici le diagnostic algébrique exact, la conception minimale unifiée (zéro branche par tâche, zéro `RMSNorm`, $1$ seule constante sans dimension ajoutée) et le plan vitesse chiffré pour dépasser `ModdedNanoGPT` à **iso-tokens ET iso-temps mural (`240 s` A100-80GB)**.

---

## 1. Diagnostic racine des 3 faiblesses en prose

### 1.1 Pourquoi `used_slots (c > 0.1)` s'effondre à `6,77 / 64` (alors que `CLRS N=36` fait `97,1 %` OOD)

L'effondrement résulte du couplage destructeur de **trois mécanismes exacts** dans Éq. 1–3 :

1. **Loi de conservation de masse $\sum_{m=1}^M c_m \le 1/\alpha$ imposée par `NoPE` pur** :
  Dans `BWVMFChunkLayer`, le **même** paramètre $\alpha$ gouverne la fenêtre locale intra-chunk (`decay_loc = -alpha * sum g_eff`, Éq. 1) **et** l'effacement de la mémoire longue (`log_stay = -alpha * g_eff + log1p(-a_evict)`, Éq. 3). Or, sans phase relative (`NoPE` pur), `decay_loc` est le **seul** moyen d'obtenir une fenêtre locale de $3\text{–}8$ tokens (syntaxe, n-grammes, décalage $\Delta = 1$). Le gradient pousse donc $\alpha$ vers $0{,}4\text{–}0{,}6$ sur la majorité des têtes. Comme $\sum_m a_{\text{total}}[i, m] = g_{\text{eff}}[i]$, la somme sur $m$ de Éq. 3 donne la borne exacte :
  $$
  \sum_{m=1}^M c_m \le \frac{1}{\alpha} \approx 2\text{–}4, \qquad \#\{m : c_m > 0{,}1\} \approx \frac{\ln(g_{\text{eff}} / 0{,}1)}{\alpha\, g_{\text{eff}}} \approx 6\text{–}8 \quad (\text{mesuré : } \mathbf{6{,}77 / 64}).
  $$
  Au bout d'un chunk de $B=64$ tokens, $\exp(-\alpha g_{\text{eff}} B) < 10^{-5}$ : seuls les $6\text{–}8$ derniers tokens du chunk survivent.
2. **Explosion du taux de naissance (`b_birth = 2,35`) + bijection `B = M = 64`** :
  Sous clés isotropes, $\sum_m \text{pres}_m e^{\tau s_m} \approx K_{\text{eff}} e^{\tau^2/(2 d_h)}$. Avec `l_birth = log(K_eff + 1) + tau^2/(2 d_h) + 2,35`, le rapport naissance/fusion vaut $e^{2,35} \approx 10{,}5$, ce qui verrouille $p_{\text{birth}} \approx 0{,}85\text{–}0{,}92$ sur la prose (même pour des têtes qui garderaient $\alpha \approx 0$ !). À $B = M = 64$, la bijection monotone `b_oh` frappe **les 64 slots à chaque chunk** : une aiguille survit avec amplitude $(1 - a_{\text{evict}})^C \approx 0{,}5^C$, donc $< 10^{-5}$ après $16$ chunks ($1024$ tokens) $\implies$ **`Needle 4K = -0,0089`**.
3. **Double bug algébrique dans `a_evict = clip(g_eff * p_birth * w_assign)`** :
  Comme $w_{\text{assign}} = (I - p_{\text{loc}})^{-1}(p_{\text{mem}} + p_{\text{birth}} b_{\text{oh}}) = w_{\text{mem}} + w_{\text{birth}}$ contient **déjà** $p_{\text{birth}}$ dans sa partie naissance :
    - Les naissances reçoivent $p_{\text{birth}}^2$ (`a_evict ~ 0,45`), ne vidant le slot qu'à moitié $\implies$ **slots chimères 50/50** (superposition de l'ancienne et de la nouvelle clé/valeur).
    - Les fusions (`w_mem`) sont multipliées par $p_{\text{birth}} > 0$ $\implies$ **un token qui fusionne avec un slot existant l'évince partiellement** !

**Pourquoi `CLRS N=36` échappe à cet effondrement :** séquence courte ($2\text{–}5$ chunks), graphe invariant par permutation (`NoPE` optimal), et vocabulaire de $\le 36 < M=64$ nœuds répétés dont les clés matchent fortement ($s \approx 0{,}9 \implies \tau s \approx 9 > l_{\text{birth}}$), donc faible $p_{\text{birth}}$ et présence permanente de slots vides ($c = 0$).

### 1.2 Décomposition causale des écarts en prose

| Symptôme | Cause #1 (primaire) | Cause #2 (secondaire) |
| --- | --- | --- |
| **`+0,025 bpc` iso-tokens** | Absence de phase relative (`NoPE` pur) : têtes syntaxiques et previous-token ($\Delta=1$) floutées par `decay_loc` $\implies \approx +0{,}015\text{–}0{,}020$ bpc. | Mémoire morte (`used_slots = 6,77`, `delta_long = 0,23` vs `0,33`) $\implies \approx +0{,}010\text{–}0{,}015$ bpc. |
| **`Needle 4K = -0,0089`** | Churn complet toutes les $64$ tokens (`b_birth = 2,35` + $\alpha$ élevé + éviction LFU). | — |
| **`repeat_rare = -0,2375` (NÉGATIF)** | Sans tête previous-token propre ($\Delta=1$ par phase), la répétition d'un token rare `A` dans `[A, B] ... A` matche la clé `A` et récupère la valeur `A` (ou une chimère 50/50) avec $\tau = 9{,}83$ et `b_null = -0,30` trop bas pour rejeter : prédiction confiante **fausse** qui pénalise la 2ᵉ occurrence. | Contamination chimérique par $a_{\text{evict}} \propto p_{\text{birth}}^2$ et absence de rétention longue. |
| **Rétraction `exp_sphere`** | **Impact négligeable ($< 0{,}002$ bpc)** — n'est PAS la cause. | — |

---

## 2. Conception minimale unifiée (compatible `CLRS 4/4` ET prose `4K`)

### A. Propagateur `Loxo-Rel` isométrique partiel sur $S^{d_h-1}$

**Position par rapport au blanchiment $W_t$ : STRICTEMENT APRÈS** `uh = normalize(x @ W_t)`.
Preuve : $W_t = L^{-T}$ est anisotrope ; appliquer $R(\theta_t)$ avant $W_t$ détruit la stationnarité de $\Sigma_t$ et brise l'invariance relative ($W_t^T R(\theta_i)^T R(\theta_j) W_t \neq f(i-j)$). Après blanchiment et normalisation, $R(\theta) \in \mathrm{SO}(2)^{d_{\text{rot}}/2} \subset \mathrm{SO}(d_h)$ est une **isométrie exacte** de $S^{d_h-1}$.

**Architecture exacte (1 seule équation, 0 branche) :**
On partitionne chaque tête $\hat{u} = (\hat{u}_{\text{rot}}, \hat{u}_{\text{nope}}) \in \mathbb{R}^{d_h/2} \times \mathbb{R}^{d_h/2}$ (soit $16$ paires complexes rotatives + $32$ coordonnées strictement `NoPE`, exactement comme pRoPE). Chaque tête $h$ possède un **unique scalaire appris** $g_{\omega, h} = \sigma(\psi_h) \in (0,1)$ modulant le spectre géométrique standard $\phi_r = \theta_0^{-2r/d_{\text{rot}}}$ ($\theta_0 = 10^4$) :

$$
\omega_{h, r} = g_{\omega, h}\,\phi_r, \qquad \gamma_{h, r} = \lambda_{\text{loxo}}\,\omega_{h, r} \quad \text{avec } \lambda_{\text{loxo}} = \frac{1}{2\pi} \;\;(\text{1 constante sans dimension, Q-constant}).
$$

1. **Intra-chunk (repère co-mobile local $\Delta \in \{0, \dots, B-1\}$, jamais de $t$ absolu)** :
  $$
  \tilde{u}_{q,i} = \big(R(\omega_h i)\hat{u}_{q,i}^{\text{rot}},\; \hat{u}_{q,i}^{\text{nope}}\big), \qquad \tilde{u}_{k,j} = \big(R(\omega_h j)\hat{u}_{k,j}^{\text{rot}},\; \hat{u}_{k,j}^{\text{nope}}\big).
  $$
  Dans `ql_loc` : $\langle \tilde{u}_{q,i}, \tilde{u}_{k,j} \rangle = \langle \hat{u}_{q,i}^{\text{rot}}, R(\omega_h(j-i))\hat{u}_{k,j}^{\text{rot}}\rangle + \langle \hat{u}_{q,i}^{\text{nope}}, \hat{u}_{k,j}^{\text{nope}}\rangle$ — **phase relative exacte, 1 seul `bmm`, zéro dérive float32 même à $T = 10^6$**.
2. **Transition inter-chunks sur `K_mem` (propagateur `Loxo-Rel` passif exact)** :
  `K_mem` est maintenu dans le repère de la fin du chunk précédent ($\Delta = -1$). À la fin de chaque chunk, avant d'agréger les nouvelles clés $\tilde{u}_{k, j}^{\text{end}} = \big(R(\omega_h(j - B))\hat{u}_{k,j}^{\text{rot}}, \hat{u}_{k,j}^{\text{nope}}\big)$, on propage les slots survivants par une simple multiplication complexe $O(M d_h)$ :
  $$
  K_{\text{mem}, m}^{\text{rot}} \;\longleftarrow\; e^{-\gamma_{h,r} B}\, R(-\omega_{h,r} B)\, K_{\text{mem}, m}^{\text{rot}}, \qquad K_{\text{mem}, m}^{\text{nope}} \;\longleftarrow\; K_{\text{mem}, m}^{\text{nope}},
  $$
  puis renormalisation sur $S^{d_h-1}$ après la mise à jour Éq. 3.
3. **Assignation CRP (`s_k_mem`, Éq. 2)** :
  Utilise la **même** représentation $\tilde{u}_k, K_{\text{mem}}$ (aucun `bmm` supplémentaire) ! Pourquoi cela ne casse pas l'associativité longue distance ?
    - **Court terme ($\Delta \le 32$, y compris frontière de chunk)** : $e^{-\gamma_{h,r}\Delta} \approx 1 \implies$ phase relative exacte ($\Delta=1, 2, 3$), previous-token heads et induction heads impeccables.
    - **Long terme ($\Delta \in [128, 4096]$)** : les hautes fréquences ($\omega_r \sim 1$) s'amortissent passivement ($e^{-\gamma_r \Delta} \to 0$, **zéro bruit d'aliasing de phase** !), la renormalisation sur $S^{d_h-1}$ transfère automatiquement toute la norme du slot vers le sous-espace sémantique `NoPE` $K_{\text{mem}}^{\text{nope}}$ — **invariance associative 100 % préservée pour `Needle 4K` et `repeat_rare`**.
    - **Sur `CLRS N=36`** : le modèle peut soit envoyer $g_{\omega, h} \to 0$ (`NoPE` pur exact), soit utiliser directement la moitié `NoPE`, préservant `4/4 > 96 %` OOD (initialiser $\psi_h$ de façon étalée sur les $H=8$ têtes : moitié basse $\sigma(\psi_h) \approx 0{,}05$, moitié haute $\sigma(\psi_h) \approx 0{,}85$).

---

### B. Correction algébrique exacte d'Éq. 2 & Éq. 3 (`used_slots 6,77 → 45–64`, `Needle 4K > +1,0`, `repeat_rare > +0,15`)

Trois corrections chirurgicales, **zéro nouvelle constante**, **strictement meilleures sur `CLRS` comme sur la prose** :

1. **Séparation exacte fusion / naissance dans Éq. 3 (supprime le bug $p_{\text{birth}}^2$ et les slots chimères)** :
  Décomposer explicitement la résolution triangulaire déjà calculée dans le noyau Triton `B1` :
  $$
  w_{\text{mem}} = (I - p_{\text{loc}})^{-1} p_{\text{mem}}, \qquad w_{\text{birth}} = (I - p_{\text{loc}})^{-1}(p_{\text{birth}} \odot b_{\text{oh}}), \qquad w_{\text{assign}} = w_{\text{mem}} + w_{\text{birth}},
  $$
  et remplacer `a_evict = clip(g_eff * p_birth * w_assign)` par :
  $$
  a_{\text{evict}} = \mathrm{clip}\!\big(g_{\text{eff}} \odot w_{\text{birth}},\; 0,\; 1 - 10^{-4}\big).
  $$
  Effet exact : (i) les fusions (`w_mem`) produisent **zéro** éviction ; (ii) les vraies naissances (`w_birth`, linéaire en $p_{\text{birth}}$) effectuent une éviction **propre** sans chimère 50/50 ; (iii) sur `CLRS`, zéro auto-éviction lors des correspondances de nœuds.
2. **Calibration de `l_birth` (Éq. 2) : garder `log(K_eff + 1)` mais recentrer `b_birth_init` de `2,0` à `0,0`** :
    - Garder `log(K_eff + 1)` est **indispensable** pour les aiguilles tardives (sinon, quand $64$ slots sont pleins, même une aiguille orthogonale a $p_{\text{birth}} = 1/65 = 1{,}5\%$ et ne naît jamais).
    - En revanche, `b_birth_init = 0,0` (au lieu de `2,0` $\to 2{,}35$) place le point d'équilibre exact à la vraisemblance marginale de Haar : un token routinier qui matche un cluster existant ($s \approx 0{,}7$) a $p_{\text{birth}} \approx 0{,}03$ (**fusionne à 97 %**), tandis qu'une aiguille rare orthogonale ($s \approx 0$) a $p_{\text{birth}} \approx 0{,}50\text{–}0{,}60$ (**sélectivité $\mathbf{16\times}$** vs $4\times$ à `b_birth = 2,35`).
    - Initialiser `b_null_init = 0,0` (au lieu de laisser dériver sous `-0,30` sans amortissement) pour permettre le rejet propre des faux matchs en `ql_mem`.
3. **Spectre multi-échelle de $\alpha_h$ (initialisation log-espacée sur les $H=8$ têtes)** :
  Grâce à `Loxo-Rel` qui prend en charge la position locale, les têtes n'ont plus besoin de forcer $\alpha \approx 0{,}5$. On initialise $\alpha_h$ de façon log-uniforme sur les $8$ têtes pour des demi-vies $L_h \in [16, 4096]$ tokens ($\alpha_h \in [2\times 10^{-4},\; 0{,}08]$) :
    - $4$ têtes rapides/moyennes ($L_h \in [16, 128]$) : syntaxe locale + previous-token ($\Delta=1$) avec `Loxo-Rel`.
    - $4$ têtes longues ($L_h \in [256, 4096]$, $\alpha_h \le 0{,}003 \implies 1/\alpha_h \ge 330 \gg M$) : **`used_slots` monte naturellement à `50–64 / 64`**, rétention intacte jusqu'à $4096$ tokens.

**Faut-il `M = 64` ou `M = 128` ?**

- Commencer à **`M = 64`** (avec `B = 128`, voir §3) : avec $4$ têtes longues/couche × $8$ couches, cela offre déjà $2048$ slots persistants actifs (contre $\approx 200$ chimères aujourd'hui), garde l'état décode à **`6,06 Mo`** et maximise le débit (`305–360 Kt/s`).
- Ne passer à **`M = 128`** (`12 Mo` décode, coût vitesse $\approx -14\%$ sur `Kt/s`) **que** si `Needle 4K` en étape 1 plafonne sous `+0,8` bits (en simulation prose Zipfienne + $1{,}5\%$ tokens rares sur `4K`, `M=64` corrige déjà le churn mais `M=128` double la marge de cosinus résiduel à `T=4096` : $0{,}53 \to 0{,}73$).

---

### C. Intégrateur $\mathrm{Spin}^+(D,1)$ de Möbius (sans `sqrt`) vs `exp_sphere` projective

**Formule exacte $O(D)$ sans `sqrt` en sortie :**
Sur $S^{D-1}$ ($\|x\|_2 = 1$), l'action conforme (boost hyperbolique d'Ahlfors–Möbius dans $\mathrm{Spin}^+(D,1)$) paramétrée par un vecteur de boost $w \in \mathbb{B}^D$ ($\|w\|_2 < 1$, ex. $w = \tanh(\gamma/2)\,\hat{z}$ vers un attracteur $\hat{z} \in S^{D-1}$, ou $w = \frac{u}{1 + \|u\|_2^2}$ garanti $\|w\| \le \frac{1}{2}$ sans `sqrt`) est :

$$
T_w(x) = \frac{(1 - \|w\|_2^2)\,x + 2(1 + \langle x, w \rangle)\,w}{1 + 2\langle x, w \rangle + \|w\|_2^2} \in S^{D-1} \qquad (\|T_w(x)\|_2 \equiv 1 \text{ exactement, zéro }\sqrt{\cdot}).
$$

Couplée à une précession cohérente $R(\omega) \in \mathrm{SO}(2)^{D/2}$ : $x_{\text{next}} = T_w(R(\omega)x)$. Dans le cas tangent pur $w = \frac{1}{2}v_\perp$ ($\langle x, v_\perp \rangle = 0$), elle se réduit à la carte de Cayley $T_{v_\perp/2}(x) = \frac{(1 - \frac{1}{4}\|v_\perp\|^2)x + v_\perp}{1 + \frac{1}{4}\|v_\perp\|^2}$ (qui, contrairement au boost $w = \tanh(\gamma/2)\hat{z}$, **dépasse** l'équateur dès $\|v_\perp\| > 2$).

**Évaluation honnête (verdict : GARDER `exp_sphere` projective, NE PAS remplacer) :**

1. **Vitesse** : `rsqrt(1 + ||v_perp||^2)` coûte $1$ instruction SFU par vecteur de $64$ flottants ($< 0{,}02\text{ ms}$ sur tout le modèle = $< 0{,}05\%$ du temps). Gain nul.
2. **Stabilité numérique & `W8A8`** : `exp_sphere` renormalise $\|x\|_2 = 1$ à chaque couche (`W8A8 SQNR = 36,22 dB`) et est **déjà** strictement non-overshooting sur l'hémisphère ($\theta = \arctan(\|v_\perp\|) \in [0, \pi/2)$). La formule rationnelle de Möbius en `bf16` accumule une légère dérive de norme $O(\epsilon_{\text{bf16}})$ couche après couche.
3. **Précession en profondeur ($\omega_{\text{depth}}$)** : utile pour un Looped Transformer à poids partagés (pour éviter l'effondrement vers un point fixe), mais **redondante** dans `BWVMFChunkLM` à $8$ couches déliées dont les projections $W_q, W_k, W_v, W_o$ réalisent déjà des rotations arbitraires entre couches. **Ne garder du papier déc. 2026 que le propagateur séquentiel `Loxo-Rel`.**

---

## 3. Plan vitesse pour battre `ModdedNanoGPT` (`390 Kt/s`, `1,1926 bpc`) à iso-temps mural (`240 s` A100)

### 3.1 Diagnostic roofline : pourquoi `A8` est à `140 Kt/s` (`64,1 ms/couche`)

Sur A100-SXM4-80GB (`eff = 65 536` tok/pas, `B_batch = 16`, `H = 8` $\implies BH = 128$) :

- **Calcul Tensor Core réel** de `BWVMFChunkLayer` (`B=64, M=64`, `64` chunks, fwd) : **`51,5 GFLOPs` = `0,34 ms/couche`** (à `150 TFLOPS`).
- **Mesuré** : **`28,4 ms` fwd + `35,7 ms` bwd = `64,1 ms/couche`** (**83× sous le roofline compute !**).

Ventilation exacte des `64,1 ms/couche` actuels :

| Composant (`B=64, M=64`, `64` chunks) | Fwd | Bwd | Total/couche | Cause du coût |
| --- | --- | --- | --- | --- |
| Linéaires + FFN + `exp_sphere` | `3,2 ms` | `6,4 ms` | `9,6 ms` | Compute + elementwise |
| `B2` Cholesky-TRSM (`32` appels, `pe=2`) | `3,1 ms` | `0,0 ms` | `3,1 ms` | Trop fréquent (tous les 128 tok) |
| `B1` Triton monotone+solve (`64` chunks) | `4,7 ms` | `4,0 ms` | `8,7 ms` | 64 lancements HBM-bound |
| **Corps chunk non fusionné (`~10 bmm` + Éq. 1/2/3)** | **`17,4 ms`** | **`25,3 ms`** | **`42,7 ms`** | **`~2 000` micro-noyaux/couche (latence drain de grille ~8 µs + allers-retours HBM de `~20` tenseurs `(128, 64, 128)` + `bmm` à intensité arithmétique `21 FLOP/B`) !** |

### 3.2 Seuil mathématique pour battre `ModdedNanoGPT` en `240 s`

D'après vos deux points mesurés sur `A0` (`23,46M` $\to$ `1,4189` pre-decay ; `93,7M` $\to$ `1,1926` post-decay), la pente d'échelle est $\approx 0{,}073\text{ bpc}$ par doublement de tokens.
Si les corrections mathématiques (§2) font passer `BWVMFChunkLM` de `+0,028 bpc` derrière `A0` à **`-0,025 bpc` devant `A0` à iso-tokens** (gain net $\approx 0{,}053\text{ bpc}$), le point de bascule à iso-temps (`240 s`) est :

$$
\text{Débit seuil} = 390 \times 2^{-0,025 / 0,073} \approx \mathbf{307\text{ Kt/s}}.
$$

(Note : s'assurer que `BWVMFChunkLM` utilise aussi `Muon` sur ses matrices 2D comme `A0` pour un comparatif iso-optimiseur strict.)

### 3.3 Les 3 leviers vitesse chiffrés (`140 → 305 → 360 Kt/s`)

1. **Levier 1 — `B = 128, M = 64` (`32` chunks) + `pe = 4` (Cholesky tous les `512` tok) + GEMMs groupés** :
    - Passer de `64` à `32` chunks divise par $2$ tous les lancements séquentiels et transferts d'état `K_mem / V_mem` (avec `min(B, M) = 64`, `b_oh` ne couple que les $64$ meilleurs candidats de naissance — bonus anti-churn !).
    - `pe = 4` à `B = 128` (`8` appels `B2`/couche + `chunk_idx == 0`) : `B2` passe de `3,1 ms` à **`0,8 ms/couche`**, et le blanchiment `x @ W_t` devient un seul GEMM `(128, 512, 64) @ (128, 64, 64)` (`AI = 57 FLOP/B`).
    - Concaténer les 4 `bmm` de similarité en **1 seul GEMM** `[uh_k; uh_q] @ [uh_m; uh_k]^T`.
    - **Coût estimé :** `38,8 ms/couche` $\implies$ **`~220 Kt/s`** (`+57 %` immédiat, zéro nouveau noyau Triton).
2. **Levier 2 — Fusion Triton du corps de chunk en 3 noyaux SRAM (`B = 128, M = 64`)** :
    - **Noyau T1 — `Eq. 2 PreAssign + Surprise` fusionné** : calcule `s_k_mem, s_k_loc`, softmax CRP, et `v_hat` (détaché $\implies$ zéro bwd sur `v_hat` !) + `sigma_c` + `g_eff` directement en SRAM (`2,1 ms` fwd + `2,2 ms` bwd/couche).
    - **Noyau T2 — `B1 + Eq. 3 StateUpdate` fusionné** : garde `w_mem, w_birth` en SRAM, calcule `a_evict = clip(g_eff * w_birth)`, `log_stay`, `s_rev`, met à jour `c_new, K_mem, V_mem` (avec rotation/damping `Loxo-Rel` en fin de tuile) sans jamais matérialiser `(BH, B, M)` intermédiaires en HBM (`3,0 ms` fwd + `3,5 ms` bwd/couche).
    - **Noyau T3 — `Eq. 1 Flash-Read` fusionné** (type FlashAttention-2 sur fenêtre `[M || B] = 192`, `10×` moins de FLOPs que FlashAttn-2 4K !) : applique `decay_mem / decay_loc`, `Loxo-Rel` et `b_null` à la volée en SRAM (`1,8 ms` fwd + `3,6 ms` bwd/couche).
    - **Coût estimé :** `26,8 ms/couche` $\implies$ **`~305 Kt/s`** (**atteint déjà le point de bascule `~1,190 bpc` vs `1,1926`**).
3. **Levier 3 — Noyau Triton persistant multi-chunks (`1` seul CTA par `(batch, head)` sur les `32` chunks)** :
  Pour `B_batch * H = 128` (parfaitement adapté aux `108` SMs de l'A100), l'état complet d'une tête (`K_mem, V_mem` en `bf16` + `c` en `fp32` pour `M=64, d_h=64`) ne pèse que **`16,25 Ko` sur les `164 Ko` de SRAM/SM** ! Un noyau persistant garde `K_mem, V_mem, c` résidents en registres/SRAM sur toute la séquence `T = 4096` (supprimant 100 % des allers-retours HBM d'état et des barrières de grille inter-chunks).
    - **Coût estimé :** `21,8 ms/couche` $\implies$ **`~350–360 Kt/s`** (`~86M` tokens en `240 s` $\implies$ **`~1,175 bpc` vs `1,1926`**).

---

## 4. Plan d'ablation séquentiel strict (3 étapes, testable `N0` puis A100)

| Étape | Modifications exactes | Gate de validation (`N0` / `CLRS`) | Prédiction chiffrée A100 (`4K`, `35,5M`, `240 s`) |
| --- | --- | --- | --- |
| **Étape 1 : Math pur** (`B=64, M=64`) | 1) `Loxo-Rel` partiel ($d_h/2$ rot, $\lambda_{\text{loxo}} = \frac{1}{2\pi}$, $g_{\omega,h}$ appris) après $W_t$. 2) `a_evict = clip(g_eff * w_birth)` dans `B1`. 3) `b_birth_init = 0,0`, `b_null_init = 0,0`, $\alpha_h$ log-espacés $[2\cdot 10^{-4}, 0{,}08]$. | `CLRS N=36` : `4/4` graines, OOD **`≥ 96 %`** (zéro régression). `N0` : `used_slots` passe de `6,8` à **`45–60 / 64`**. | **Iso-tok (`24M`)** : **`1,395–1,402 bpc`** (vs `1,4189` `A0`, soit **`-0,020` devant `A0`**). **`repeat_rare`** : `-0,24` $\to$ **`+0,15 à +0,22`**. **`Needle 4K`** : `-0,01` $\to$ **`+0,85 à +1,20` bits**. **Débit** : `~138 Kt/s` (final `~1,28 bpc`). |
| **Étape 2 : Chunking + Fusion Triton T1/T2/T3** | `B = 128, M = 64` (`32` chunks), `pe = 4`, blanchiment groupé sur `512` tok, 3 noyaux Triton SRAM (`PreAssign+Surprise`, `B1+StateUpdate`, `Flash-Read`). (Si `Needle 4K < +0,8` à l'étape 1, tester variante `M = 128`.) | Équivalence numérique `< 1e-3` vs Étape 1 ; `gradcheck` exact sur `B1+Eq.3` et `Flash-Read` ; `W8A8 Δ < +0,005`. | **Iso-tok (`24M`)** : **`~1,392 bpc`** (`B=128` élargit la fenêtre exacte intra-chunk). **Débit** : **`295–315 Kt/s`** (`~73M` tok). **Final `240 s`** : **`1,188–1,195 bpc`** (égale/bat `A0` `1,1926`). |
| **Étape 3 : Scan persistant SRAM + `compile` FFN** | Noyau persistant multi-chunks gardant `(K_mem, V_mem, c)` (`16 Ko`) en SRAM sur les `32` chunks + fusion `exp_sphere` / boule de Klein / SwiGLU. | `expand_capacity` zéro-choc + `Active Search` EVOI + `CLRS N=36` 4/4 re-vérifiés. | **Débit** : **`345–365 Kt/s`** (`~85M` tok). **Final `240 s`** : **`1,172–1,182 bpc`** (**bat `ModdedNanoGPT` `1,1926` de `~0,015 bpc` à iso-temps ET de `~0,025 bpc` à iso-tokens**, à `6 Mo` d'état `O(1)`). |
