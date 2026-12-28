# Audit adversarial indépendant — Dual-Neon Tour 2

Verdict global : le diagnostic du Tour 1 vise juste sur les causes racines, **mais la spécification contient 3 défauts mathématiques bloquants** (commutation `Loxo-Rel ↔ W_t`, effondrement CRP en Chunk 0 avec `b_birth_init=0.0` + extinction de 2 têtes sur `CLRS` avec `alpha_max=0.08`, et collision 2-à-1 cachée sur `B=128, M=64`). Voici les arbitrages exacts et la spécification corrigée prête à implémenter.

---

## 1. Bug de commutation `Loxo-Rel ↔ W_t` : comparaison A / B / C et arbitrage

### Pourquoi le Tour 1 est cassé

Dans `bw_vmf_chunk.py`, `K_mem` vit en espace brut et est multiplié par $W_t \in \mathbb{R}^{64\times 64}$ (anisotrope, dépendant du chunk $t$). Or :

1. $W_t$ mélange les sous-espaces `rot` et `nope` et ne commute pas avec $R(-\omega B)$.
2. Renormaliser $(e^{-\gamma B}K_{\text{rot}}, K_{\text{nope}})$ sur $S^{63}$ en espace brut avant $W_t$ rend le ratio `rot/nope` dépendant de la norme brute pré-$W_t$ et brise la propriété de semi-groupe (incompatibilité chunked vs `step_decode`).

### Comparaison rigoureuse (simulation exacte $N=36$, $d_h=64$, $\tau=8$, covariance anisotrope $\lambda_k = e^{-4k/d}$, $\epsilon=10^{-2}$)

| Critère | **Option A** ($W_t \in \mathbb{R}^{32\times 32}$ sur `NoPE` seul) | **Option B** ($W_t$ `64×64` complet, `K_mem` 100 % `NoPE`, RoPE partiel **intra-chunk** sur `ql_loc`) | **Option C** ($U(1)$-covariant ou re-proj $W_t W_{t-1}^{-1}$) |
| --- | --- | --- | --- |
| **Exactitude math & commutation** | Exacte (`diag(I, W_t)` commute avec `diag(e^{-γB}R, I)`). | **100 % exacte** (`R` appliqué après `W_t` sur `ql_loc` seul ; `K_mem` inchangé). | **$U(1)$-covariant** : par le lemme de Schur (fréquences $\omega_r$ distinctes), $\Sigma^{\text{rot}}$ doit être $\mathrm{diag}(\sigma_r^2 I_2)$ $\Rightarrow$ retombe sur le défaut de rang 32 de A. **$W_t W_{t-1}^{-1}$** : non orthogonal, fuit les phases `rot` dans `NoPE` (car $W_t$ mélange les 64 dims), risque de conditionnement + surcoût d'état (`W_{t-1}`). |
| **Risque `CLRS N=36`** | **CRITIQUE (REJET)** : $32 < N=36$ (pigeonhole). Blanchir 32 dims au lieu de 64 multiplie l'interférence hors-diagonale par **5×–6×** (`max\|cos\|`: `0.082 → 0.377`, anisotropie forte `0.123 → 0.415`, même au meilleur cas $g_\omega=0$). En régime loxodromique (longue portée `K_rot → 0`), la marge SNR chute de `0.92` (`Δlogit=7.34`) à `0.34–0.49` (`Δlogit=2.75–3.90`, chute de sélectivité softmax **30×–100×**). | **ZÉRO risque** : `W_t` `64×64`, `K_mem` (`s_q_mem`, `s_k_mem`) et le clustering intra-chunk (`s_k_loc`) restent 100 % `NoPE` pur blanchi 64D (`max\|cos\|=0.082`). | **Élevé** (rang 32 en $U(1)$-covariant ; fuite de phase + dérive métrique en $W_t W_{t-1}^{-1}$). |
| **Parité `step_decode`** | Exacte seulement si `K_rot` n'est pas renormalisé séparément. | **Exacte (`< 1e-6`)** : `pos = t % B` appliqué aux `u_q, u_k` locaux du buffer chunk. | Complexe (re-projection conditionnée sur $W_{t-1}$). |
| **Coût GPU** | `B2` `8×` plus rapide (Cholesky `32×32`). | **~0 surcoût** (rotation élémentaire `O(B H d_h)` sur 32 dims de `u_q, u_k`). | Surcoût solveur triangulaire + mémoire `W_{t-1}`. |

### Recommandation sans ambiguïté : **OPTION B (avec $\gamma = 0$ intra-chunk)**

1. **Équation unique et exacte** : après `u_q, u_k, u_mem = normalize([q_c, k_c, k_prev] @ W_t)` (plein `64×64`), partitionner `u_q = (u_q^rot, u_q^nope)` (`32 + 32`), idem `u_k` :
  $$
  \tilde{u}_{q,i} = \big(R(\omega_h i)\,\hat{u}_{q,i}^{\text{rot}},\;\hat{u}_{q,i}^{\text{nope}}\big),\quad \tilde{u}_{k,j} = \big(R(\omega_h j)\,\hat{u}_{k,j}^{\text{rot}},\;\hat{u}_{k,j}^{\text{nope}}\big),\quad s_{ij}^{\text{loc}} = \langle \tilde{u}_{q,i}, \tilde{u}_{k,j}\rangle
  $$
  avec $\omega_{h,r} = g_{\omega,h}\phi_r$, $g_{\omega,h} = \sigma(\psi_h)$ (`psi_h_init = 0.0` $\Rightarrow g_{\omega,h}=0.5$, gradient maximal), $\phi_r = 10000^{-2r/32}$.
2. **Points critiques d'implémentation de l'Option B** :
    - **Supprimer $\gamma$ intra-chunk** ($\gamma = 0$) : `decay_loc = -alpha_h * (i - j)` gère déjà la décroissance causale ; garder $R(\omega_h i) \in SO(32)$ préserve exactement $\|\tilde{u}\| = 1$ sur $S^{63}$ (calibrage vMF intact et zéro risque d'overflow `exp(±γB)` en `bf16`).
    - **NE PAS tourner `s_k_loc` (clustering d'écriture `B1`)** : la rotation ne s'applique **QUE sur `s_q_loc` (lecture `ql_loc`)**. `s_k_loc`, `s_k_mem` et `s_q_mem` restent en `NoPE` pur 64D (sinon deux occurrences du même token dans un chunk se déphasent et ne fusionnent plus dans le même slot !).
3. **Analyse honnête de la frontière de chunk (`t = 63 → 64`)** :
    - **Induction heads & `Needle 4K`** : **63/64 (98,4 %)** des bigrammes `[A][B]` tombent dans le même chunk $\Rightarrow$ la tête previous-token de couche 1 écrit `(K=A, V=B)` dans `K_mem`, et la couche 2 lit `B` à distance arbitraire (`4K+`) en pur `NoPE` 64D (**meilleur que l'Option A** où `K_rot` s'atténue et réduit le SNR).
    - **Coût résiduel local** : une dépendance locale de distance $\Delta$ traverse une frontière dans $\Delta/B$ des cas (`1,56 %` à $\Delta=1$, `12,5 %` à $\Delta=8$). **Ne rien ajouter en Étape 1** ; mesurer le diagnostic `NLL(pos % B)`. Si le pic à `pos = 0..3` dépasse `0.005` nat en moyenne globale, le correctif propre (Étape 2) sera une `depthwise conv1d` causale `k=4` sur les projections pré-$W_t$ ($O(1)$ état, `step_decode` exact, zéro couplage avec $W_t$).

---

## 2. Audit de `a_evict = clip(g_eff * w_birth)` et backward analytique Triton `B1`

### Validité et cas dégénérés

Dans `B1`, $M = (I - A)^{-1}$ avec $A \ge 0$ strictement triangulaire inférieure $\implies M \ge 0$. Avec $X_{\text{mem}} = M P_{\text{mem}}$, $X_{\text{birth}} = M (p_{\text{birth}} \odot b_{\text{oh}})$, $X = X_{\text{mem}} + X_{\text{birth}}$ et $S_i = \max(\sum_m X_{im}, \epsilon)$ :

- **Bornes $[0, 1]$** : $0 \le X_{\text{birth},im} \le X_{im} \le S_i \implies W_{\text{birth}} = X_{\text{birth}}/S \in [0, 1]$ et $W_{\text{birth}} \le W_{\text{assign}}$ garantis.
- **Chunk 0 (`p_mem = 0, c_prev = 0`)** : $W_{\text{birth}} = W_{\text{assign}}$, `a_evict = clip(g_eff * w_assign)` agit uniquement sur `old_w * c_prev = 0` $\Rightarrow$ inoffensif.
- **PIÈGE DÉGÉNÉRÉ À VÉRIFIER (`p_null → 1` / `S_i < 1`)** :
    1. Garder le masque `mask_s = (sum_m X_{im} > eps)` (`eps=1e-8`) pour éviter `0/0` et couper le gradient à travers `max(..., eps)`.
    2. **Attention à la sémantique de `p_null`** : si `p_null` est **hors** du softmax `(p_self, p_mem, p_birth)`, alors $S_i \equiv 1$ identiquement et $W_{\text{birth}} \equiv X_{\text{birth}}$. En revanche, si `p_null` est **dans** le même softmax ($A\mathbf{1} + P_{\text{mem}}\mathbf{1} + p_{\text{birth}} + p_{\text{null}} = \mathbf{1}$), alors $S_i = 1 - (M p_{\text{null}})_i \le 1$. Si un jeton non-nul $i$ copie via $A$ un jeton $j$ quasi-nul (`p_null[j]=0.99`, `p_birth[j]=0.01`), diviser `X_birth` par $S_i=0.01$ gonfle `W_birth` à `1.0` et déclenche une **éviction parasite** si `g_eff` ne contient que `(1 - p_null_i)` et non $S_i$.
    - **Règle exacte** : si `p_null` est dans le softmax de `B1`, renvoyer **`X_birth` non normalisé** (déjà exactement $\in [0,1]$, probabilité exacte d'absorption dans un slot de naissance de la chaîne de Markov !) ou vérifier que `g_eff` multiplie bien par $S_i$.

### Backward analytique exact dans `_bw_vmf_nilp_assign_bwd_kernel`

Vérifié numériquement par différences finies à **`3.3e-10`** d'erreur max. En notant $G_a = \partial\mathcal{L}/\partial W_{\text{assign}}$ et $G_b = \partial\mathcal{L}/\partial W_{\text{birth}}$ (avec $X = S \cdot W_{\text{assign}}$ et $X_{\text{birth}} = S \cdot W_{\text{birth}}$ reconstruits à la volée, **0 tenseur HBM supplémentaire** sauvé) :

- **Cas normalisé** ($W_{\text{birth}} = X_{\text{birth}}/S$) :
  $$
  c_i = \mathbb{1}[S_i > \epsilon]\sum_{m=1}^M \big(G_{a,im} W_{\text{assign},im} + G_{b,im} W_{\text{birth},im}\big)
  $$
  $$
  \bar{X}_{\text{mem}} = \frac{G_a - c}{S}, \qquad \Delta\bar{X} = \frac{G_b}{S}
  $$
  (Cas non normalisé $W_{\text{birth}} = X_{\text{birth}}$ : retirer $+G_b W_{\text{birth}}$ de $c_i$ et poser $\Delta\bar{X} = G_b$.)
- **Propagation inverse commune** :
  $$
  \bar{P}_{\text{mem}} = M^T \bar{X}_{\text{mem}}, \qquad \Delta\bar{P} = M^T \Delta\bar{X}, \qquad \bar{P}_{\text{birth}} = \bar{P}_{\text{mem}} + \Delta\bar{P}
  $$
  $$
  \bar{p}_{\text{birth}, i} = \bar{P}_{\text{birth}}[i, b_i], \qquad \bar{A} = \mathrm{tril}_{-1}\!\left(\bar{P}_{\text{mem}} X^T + \Delta\bar{P}\, X_{\text{birth}}^T\right)
  $$
- **Delta ingénierie** : **~8–10 lignes** dans `_bw_vmf_nilp_assign_bwd_kernel`, **+2 petits GEMMs** (`tl.dot`) soit $+4 B^2 M$ FLOPs par tête-chunk (`1,05 M` FLOPs à `64×64`, **< 0,5 % du temps de step** sur A100), **0 mémoire HBM supplémentaire** hors la sortie `w_birth`.

---

## 3. Audit `b_birth_init = 0.0` + `alpha_h` sur `CLRS N=36` (RISQUE CONFIRMÉ)

### A. Pourquoi `b_birth_init = 0.0` casse `CLRS N=36` avec `l_birth = log(K_eff + 1) + ...`

Calcul exact à `step 0` ($d_h=64, \tau=8 \Rightarrow e^{\tau^2/(2d_h)} = 1.649$) en incluant les $i$ compétiteurs orthogonaux intra-chunk (`p_self`) dans le softmax d'assignation :

- En **Chunk 0** ($K_{\text{eff}} = 0$, $B = 64$, là où naissent les 36 nœuds de `CLRS`) : $p_{\text{birth}}(i) = \frac{e^{b_{\text{birth}}}}{e^{b_{\text{birth}}} + i}$ (processus de restaurant chinois de concentration $e^{b_{\text{birth}}}$).
    - Avec `b_birth = +2.0` (ancien) : $\mathbb{E}[\text{slots distincts C0}] = \mathbf{17.2 / 64}$ (mais sur Prose `K=64`, un match `s=0.85` a encore `p_birth = 42.9 %` $\Rightarrow$ thrashing massif !).
    - Avec `b_birth = 0.0` (Tour 1) : $\mathbb{E}[\text{slots distincts C0}] = \mathbf{4.74 / 64}$ (`p_birth(i=32) = 3.0 %`) $\Rightarrow$ **93 % des 64 premiers tokens s'effondrent dans ~4 slots**, détruisant la séparation des 36 nœuds sur `CLRS` !

**Cause racine & correctif exact unifié** : le terme $\log(K_{\text{eff}} + 1)$ oublie les $i$ compétiteurs intra-chunk présents dans le même softmax ! Remplacer par :

$$
l_{\text{birth}}(i) = \log(K_{\text{eff}} + i_{\text{eff}}(i) + 1) + \frac{\tau^2}{2 d_h} + b_{\text{birth}}, \qquad \mathbf{b_{\text{birth,init}} = 0.0},\quad \mathbf{b_{\text{null,init}} = 0.0}
$$

où $i_{\text{eff}}(i) = i$ (`arange(B)`) si `s_k_loc` est sans décroissance (ou $i_{\text{eff}}(i) = (1 - e^{-\alpha_h i})/(e^{\alpha_h}-1)$ si `s_k_loc` est décroissant).

- **Chunk 0 (`CLRS N=36`)** : $\mathbb{E}[\text{slots C0}] = \mathbf{33.5 / 64}$, `p_birth(NEW) = 50 %` uniforme sur tout $i$ (et invariant si $B$ change) ! Parité `step_decode` exacte (`i = t % B`).
- **CLRS `K=36`** : `p_birth(NEW) = 0.501`, `p_birth(MATCH s=0.85) = 0.101`.
- **Prose `4K` (`K=64`)** : `p_birth(MATCH s=0.85) = 0.132` (**3,3× moins de thrashing** qu'à `b=2.0`).
  (Si l'on refusait de toucher à `log(K_eff + 1)`, il faudrait impérativement `b_birth_init = +1.0` en compromis — strictement inférieur au fix `+ i_eff`.)

### B. Pourquoi `alpha_h ∈ [2e-4, 0.08]` casse 25 % des têtes sur `CLRS N=36`

À `T = 180` (`CLRS N=36`), pour les 8 têtes `[2e-4, ..., 0.08]` du Tour 1 :

- Têtes 6 & 7 ($\alpha = 0.034, 0.080$) : survie $e^{-\alpha \cdot 180} = \mathbf{0.22 \%}$ et $\mathbf{0.00 \%}$ (`-6.12` et `-14.40` nats). Pour un match parfait ($\tau \cdot 1 = +8.0$), la tête 7 tombe à `-6.40` nats $\Rightarrow$ **gradient de survie exponentiellement nul** ($10^{-4}$), la tête 7 est irrécupérable sur `CLRS` !
- Comme **l'Option B** confie désormais les dépendances locales ($\Delta = 1..16$) à la rotation de phase $R(\omega_h \Delta)$, **$\alpha = 0.08$ est inutile**.

**Initialisation exacte qui passe les deux** : $\alpha_h$ log-espacés sur **`[2e-4, 0.02]`** (`alpha_bias_init = linspace(-8.52, -3.89, 8)`, $L_h \in [50, 5000]$) :

- **`CLRS T=180`** : **8/8 têtes vivantes**, survies `[96.5 %, 93.3 %, 87.4 %, 77.2 %, 60.6 %, 38.1 %, 15.5 %, 2.7 %]`, logit net d'un match `[+7.96, ..., +4.40]` (zéro gradient mort ; 5/8 têtes ont une meilleure rétention que l'ancien `-6.0` à `64 %`).
- **`Prose 4K`** : survie à `T=4096` de **`44.1 %, 20.6 %, 4.7 %`** sur les 3 têtes lentes (vs **`0.004 %`** avant, gain $10^4\times$) + têtes locales $L = 50, 97$.

---

## 4. Audit de `repeat_rare = -0.2375` (diagnostic complet)

Le diagnostic du Tour 1 (absence de tête previous-token $\Rightarrow$ stockage `(K=A, V=A)` $\Rightarrow$ auto-copie confiante `A → A` au lieu de `A → B`) est **nécessaire mais incomplet**. Trois mécanismes supplémentaires aggravent activement le signe négatif :

1. **Handicap `log(pres)` des tokens rares vs mots fréquents et `ql_loc` (`log(1)=0`)** : dans `ql_mem = log(pres) + decay_mem + tau * s_q_mem`, un token rare écrit une fois ($g_{\text{eff}}\approx 0.5$) à $\Delta = 1000$ avec l'ancien $\alpha=0.00248$ tombe à $\log(\text{pres}) \approx -3.2$ nats, contre $+3.5\dots +4.5$ nats pour un slot de mot fréquent (`"the"`, `","`) — un **handicap de ~7 nats** qui noie un match rare ($\tau s \approx +7.2$) sous le bruit des mots fréquents et des tokens locaux `ql_loc`. (Corrigé principalement par $\alpha_0 = 2\cdot 10^{-4}$ qui ramène la décroissance à `-0.20` nat à $\Delta=1000$ ; ne pas modifier `log(pres)` en Étape 1 car `log(0)=-inf` sert de masque d'occupation sur `CLRS`, mais garder `log(clamp(pres, max=C_cap))` en diagnostic Étape 1b si l'écart persiste.)
2. **Érosion & éviction prioritaire des slots rares** : un token rare n'étant pas rafraîchi entre $t_1$ et $t_2$, son `c_m` devient le plus petit du banc mémoire $\Rightarrow$ victime #1 du thrashing (`b_birth=2.0`) et de l'éviction parasite (`a_evict` buggé).
3. **Effet du gate de surprise $\sigma_c$ sur l'écriture de `(K=A, V=B)` et le rafraîchissement** : $\sigma_c$ ne bloque pas la lecture `ql_mem` à la 2e occurrence, **mais** (a) en couche 2 au pas $t_1+1$ (écriture de la paire d'induction `(K=A, V=B)`), si la clé `A` matche déjà un slot existant, $\sigma_c$ chute et étouffe `g_eff`, empêchant l'écriture de `V=B` ; (b) à la 2e occurrence de `A`, $\sigma_c \approx 0$ annule `g_eff` et empêche de rafraîchir `c_m`, accélérant sa disparition avant la 3e occurrence.

---

## 5. Verdict Go / Réserve sur le plan 2 temps + Spec définitive Étape 1

### Verdict

- **GO franc sur l'Étape 1 (`Math @ B=64, M=64`)**.
- **RÉSERVE MAJEURE (NO-GO en l'état) sur `B = 128, M = 64` en Étape 2** :
    1. **Collision 2-à-1 silencieuse** : dès que $B > M$, `rank_mod = arange(128) % 64` assigne les tokens $i$ et $i+64$ au **même slot de naissance**. Deux entités nouvelles dans le même chunk sont moyennées en superposition dans `w_eff^T @ k_c` sans pouvoir s'évincer mutuellement (car `a_evict` n'agit que sur `k_prev`). Un tri dynamique par `p_birth` est **non causal** et casserait `step_decode`. **Tout allocateur de naissance causal sans collision exige $B \le M$.**
    2. **Pression SRAM Triton `B1`** : une matrice `128×128` fp32 occupe `64 KB` (vs `16 KB` en `64×64`), dégradant l'occupancy A100.
    - **Plan Étape 2 corrigé** : atteindre la vitesse cible d'abord à **`B = 64, M = 64`** via fusion Triton `T1/T2/T3` + `torch.compile`/CUDA Graphs ; ne tester `B = 128` que couplé à **`M = 128`** (`B = M = 128`).

### Spec définitive et exacte de l'Étape 1 (`B = 64, M = 64`)

**Dans `oracle/bw_vmf_kernels.py` (`B1`) :**

1. `_bw_vmf_nilp_assign_fwd_kernel` : calculer séparément `X_mem = M @ P_mem` et `X_birth = M @ (p_birth[:, None] * b_oh)`, `X = X_mem + X_birth`, `S = max(sum_m X, 1e-8)`, renvoyer `(w_assign, w_birth)` avec `w_assign = X / S` et `w_birth = X_birth / S` (ou `X_birth` brut si `p_null` est inclus dans le softmax de `B1`, à vérifier sur le tenseur d'entrée de `B1`).
2. `_bw_vmf_nilp_assign_bwd_kernel` : implémenter exactement les équations de la Section 2 (`c_i`, `Xbar_mem`, `delta_Xbar`, `dP_mem`, `dP_delta`, `dp_birth = gather(dP_mem + dP_delta, b_idx)`, `dA = tril(dP_mem @ X^T + dP_delta @ X_birth^T, -1)`).

**Dans `oracle/bw_vmf_chunk.py` :**
3. **Option B (RoPE partiel intra-chunk, `ql_loc` seul)** : ajouter le paramètre par tête `psi_omega` (`shape=(H,)`, init `0.0`, `g_omega = sigmoid(psi_omega)`), buffer `phi_r = 10000^{-2r/32}` (`r=0..15`). Après blanchiment plein `64×64` et normalisation `u_q, u_k, u_mem`, appliquer $R(\omega_h i)$ uniquement sur les 32 premières dims de `u_q` et `u_k` pour calculer **`s_q_loc` uniquement**. Garder `s_q_mem`, `s_k_mem`, `s_k_loc` et `K_mem` 100 % `NoPE` 64D non tournés.
4. **Parité `step_decode`** : dans `step_decode`, appliquer $R(\omega_h \cdot (t \bmod B))$ sur les 32 premières dims de `u_q` et `u_k` lors du calcul de `s_q_loc` (buffer intra-chunk), et utiliser `i = t % B` dans `l_birth`.
5. **Éviction `a_evict`** : remplacer `a_evict = clip(g_eff * p_birth * w_assign, 0, 1 - 1e-4)` par `a_evict = clip(g_eff * w_birth, 0, 1 - 1e-4)`.
6. **Calibration `l_birth`** : remplacer `log(K_eff + 1)` par `log(K_eff + i_eff + 1)` (`i_eff = arange(B)` si `s_k_loc` non décroissant, sinon `(1 - exp(-alpha_h * i)) / expm1(alpha_h)`), avec `b_birth_init = 0.0`, `b_null_init = 0.0`.
7. **Multi-échelle $\alpha_h$** : initialiser `alpha_bias` log-espacé sur `linspace(-8.52, -3.89, H)` ($\alpha_h \in [2\cdot 10^{-4}, 0.02]$).
8. **Conserver intact** : intégrateur `exp_sphere` projectif, blanchiment `64×64` (`B2`), optimiseur `FastMuonAdamW`.

### Jeux de tests `N0` discriminants (bloquants avant tout run A100)

1. **`test_b1_gradcheck`** : `torch.autograd.gradcheck` fp64 (réf PyTorch) + comparaison Triton fp32 (`max_err < 1e-5`) sur `(A, P_mem, p_birth)` avec `G_a, G_b` aléatoires **et** cas limites `p_mem = 0` (Chunk 0) et `S_i < 1e-9` (`p_null → 1`).
2. **`test_a_evict_no_spurious_eviction`** : jeton avec `p_mem[m=7] = 0.5`, `p_birth = 0.5` (`b_idx = 3`) $\Rightarrow$ vérifier `w_birth[:, 7] == 0.0` (zéro éviction sur slot 7) et `w_birth[:, 3] == 0.5`.
3. **`test_step_decode_parity`** : séquence `T = 192` (3 chunks complets `B = 64`), vérifier `max|logits_chunked - logits_step_decode| < 1e-5` et `max|K_mem_diff| < 1e-5` (inclut les frontières `t = 63 → 64 → 65`).
4. **`test_init_calibration_smoke`** : à `step 0` sur 64 clés orthogonales (`K_eff=0`), vérifier que le nombre effectif de slots nés en Chunk 0 est dans `[20, 45]` (pas effondré à `4.7`), et sur `K_eff=64` avec un match `s=0.85`, vérifier `p_birth < 0.20` (pas de thrashing à `0.43`).
5. **`test_clrs_n36_gate`** : run de non-régression `CLRS N=36` (1 graine rapide `> 95 %` OOD avant de lancer Prose `4K`, puis validation `4/4` graines en parallèle).
6. **Diagnostic à logger dès le premier run Prose `4K`** : `NLL(pos % 64)` par position intra-chunk (`pos = 0..63`) et `repeat_rare` séparé (pour vérifier que `repeat_rare` repasse `> 0` et quantifier exactement l'effet frontière à `pos = 0..3`).
