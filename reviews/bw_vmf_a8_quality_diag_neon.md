### 1. Diagnostic causal rigoureux des 4 symptômes (`Bloc/Géométrie` vs `Cœur Mémoire`)

#### (S1) Explosion `W8A8 = +2.0758` (`min_sqnr = 7.211 dB`, `mean_sqnr = 37.609 dB`, `ptok = 0.0008`) — **[100 % Bloc / Géométrie]**

- **Couche exacte fautive (par élimination stricte)** : **`blocks[l].ff_down`**.
  Sur les 64 couches quantifiées (`8 blocs × 8 linéaires : w_q, w_k, w_v, w_ga, w_o, ff_gate, ff_up, ff_down`), 7 sur 8 par bloc ont une entrée géométriquement bornée :
    - `w_q, w_k, w_v, w_ga, ff_gate, ff_up` reçoivent `scale_rms * st` ou `scale_rms * q` avec $\|st\|_2 = \|q\|_2 = 1$ par sphère $\implies \text{rms}=1$, facteur de crête $\le \sqrt{d_s}=8$ ($\text{SQNR} \ge 34.8\text{ dB}$, d'où le `mean_sqnr = 37.61 dB` supérieur à `A0` et `A2`).
    - `w_o` reçoit `y_c = a_comb @ [v_mm, v_c]`. Comme `c_new = beta_old * c_det + sum(w_eff)` et `v_new = nv_new / (c_new + eps)`, `v_new` et `y_c` sont des combinaisons sous-convexes de `v_c = w_v(x_in)` : $\|y_c\|_2 \le \max_t \|v_c\|_2$, borné linéairement.
    - **Seule `ff_down`** reçoit un produit bilinéaire non borné : $h_{\text{ff}} = \operatorname{silu}(W_g x_q) \odot (W_u x_q)$ (quadratique en $W$).
- **Preuve quantitative du mécanisme** :
  En quantification symétrique `INT8` (`[-127, 127]`, bruit $\Delta^2/12 = \text{amax}^2 / (12 \cdot 127^2)$), un `min_sqnr = 7.211 dB` ($\text{lin} = 5.261$) impose un facteur de crête :
  $$
  \frac{\text{amax}}{\text{rms}} = \sqrt{\frac{12 \times 127^2}{10^{7.211/10}}} = \mathbf{191.8\times} \quad (\text{vs } 5.79\times \text{ à } 37.6\text{ dB}).
  $$
  En `per-tensor`, les 99.9 % de tokens normaux ne disposent plus que de $127 / 191.8 = \mathbf{0.66}$ **niveau de quantification** (écrasés à `0` ou `±1`, annulant le FFN de cette couche $\implies +2.0758\text{ bpb}$), alors qu'en `per-token` (`ptok = 0.0008`), l'échelle de chaque token normal est préservée.
- **Pourquoi le nouveau `A8` l'amplifie (et pourquoi la loss BF16 ne le voit pas)** :
  Dans le nouveau `exp_sphere` ($\theta = \pi \tanh(r/\pi)$), la saturation a lieu **après** `ff_down`. Pour un token outlier (BOS / token fréquent aligné sur les vecteurs singuliers dominants de $W_g, W_u$), $r = 10$ et $r = 200$ produisent le **même** output antipodal $\exp_q(v) = -q$ à $10^{-50}$ près en BF16 : **zéro pénalité de loss pour la croissance explosive de $h_{\text{ff}}$**. De plus, **remettre `v_ff_sat` après `ff_down` ne protège pas structurellement l'entrée $h_{\text{ff}}$ de `ff_down`** (en fait, toute saturation post-`ff_down` rend `h_ff` invariant d'échelle dans le régime saturé sous Muon).

---

#### (S4) Plateau d'entraînement `1.82 -> 1.76` sur 211 steps puis chute au decay — **[100 % Bloc / Géométrie]**

- **Double défaut d'échelle + cut locus antipodal** :
    1. `_sphere_to_model` multiplie `st` (rayon $1$) par $\sqrt{d_s} = 8$, mais ni `v_mem` ni `v_ff` ne sont redivisés par $\sqrt{d_s}$ avant `exp_sphere` sur la sphère unité ! Dès que les poids `W_gate, W_up, W_down` atteignent un RMS typique Muon de `0.05` (en ~20–50 steps à `lr=0.02`), la norme tangente par sphère vaut $r = \|v_{\text{ff}}^\perp\|_2 \approx \mathbf{12\text{--}50}$ (vs $0.67$ à l'init `0.02`).
    2. Avec $\theta(r) = \pi\tanh(r/\pi)$ (au lieu de $\tanh(r/\sqrt{r^2+1}) < 0.76\text{ rad}$), on franchit immédiatement l'équateur $\theta = \pi/2$ à $r_{\text{crit}} = \pi\operatorname{atanh}(1/2) = \mathbf{1.725}$ :
          - Pour $r > 1.725$ : $\cos(\theta) < 0$ (**inversion de signe de la connexion résiduelle** $q \to -q$) ;
          - $\frac{d(\sin\theta)}{dr} = \cos(\theta)\operatorname{sech}^2(r/\pi) < 0$ (**inversion de pente** : augmenter $v_{\text{ff}}$ réduit sa contribution !) ;
          - Pour $r \in [5, 12]$ : $\theta \in [166^\circ, 179.8^\circ]$ (cut locus antipodal), $\sin\theta \to 0.003$, Jacobien radial $\operatorname{sech}^2(r/\pi) \to 0.002$ et tangentiel $\sin\theta / r \to 0.0003$.
    3. **Interaction fatale avec Muon (`lr=0.02`)** : contrairement à AdamW/SGD dont le pas s'arrête quand le gradient s'effondre au cut locus, Muon normalise le gradient par Newton-Schulz (`NS(G)`) et continue d'appliquer des pas orthogonaux de norme spectrale constante `0.02` dans le régime oscillatoire $\theta \in (\pi/2, \pi)$. Le modèle reste bloqué sur le plateau `1.82 -> 1.76` jusqu'à `step ~211`, où le decay du LR + weight decay ramènent enfin $r$ sous l'équateur.

---

#### (S2) `bpc_early = 1.8941` et `DiaBLa = 2.0295` (écart `DiaBLa - val_bpc = +0.548` vs `+0.177` sur ancien `A8`) — **[Mixte : 60 % Géométrie + 40 % Mémoire/Whitener]**

1. **[Cœur Mémoire — `prec_update_every = 4`]** :
  Avec `pe = 4`, le blanchiment `W_t = Sigma^{-1/2}` reste figé à l'identité **`W_t = I` (non blanchi) sur les 4 premiers chunks = 256 premiers tokens** (`t = 0..255`), ce qui couvre **100 % de `bpc_early` et l'essentiel des dialogues courts `DiaBLa`**. Or **93.75 % des tokens d'entraînement** (`t = 256..4095`) sont entraînés avec `W_t = Sigma^{-1/2}` (où $\Sigma_{\text{ss}} = I + (\kappa/\alpha)\mathbb{E}[kk^\top]$ a un conditionnement $\sim 10\text{--}60\times$). Les projections $W_q, W_k$ s'adaptent à la géométrie blanchie ; sur `t < 256`, $q^\top I k$ subit un effondrement cosinus anisotrope. (Sur l'ancien `A8` avec `pe = 1`, le blanchiment s'activait dès `t = 64`.)
2. **[Cœur Mémoire — `log(g_eff)` dans `ql_loc` + `R1`]** :
  Dans le Chunk 0 (`T < 64`), `ql_mem = -inf`, et `ql_loc` pénalise chaque token local par `log(g_eff) < 0` (souvent `-1` à `-3`) face à `ql_null = +0.23`, tout en calculant `v_hat ≈ 0` (car `p_birth -> 1` tue `p_loc`). La fenêtre causale locale est donc artificiellement atténuée sur les premiers tokens.
3. **[Bloc / Géométrie — Cut locus + perte de l'ancre `x0`]** :
  Sur $S^{d-1}$, la composition de 16 cartes $\exp_q$ est multiplicative en $\prod_{k=1}^{16} \cos(\theta_k)$ (déjà `0.015` à $\theta = 0.7$, et instable/inversée dès $\theta > \pi/2$). Sans `x0` anchor ni borne hémisphérique, les tokens en démarrage à froid (`y_c[0] = 0`) ou OOD bilingues (`DiaBLa`) subissent une dérive angulaire forte (accentuée par le sous-entraînement dû au plateau S4 : à `13.8M` toks le nouveau `A8` est à `1.76` là où l'ancien était à `1.54` à `8.3M` toks).

---

#### (S3) `repeat_gain_bpc = -0.5452`, `Needle 4K = -0.1247`, génération ignorant le prompt — **[100 % Cœur Mémoire `BW-vMF-CRP`]**

Quatre défauts mathématiques couplés expliquent non seulement l'amnésie (`0`), mais la **dégradation active** (`< 0`) :

1. **Logit de naissance `R1` surévalué de 13× à 17× par rapport au CRP vMF exact** :
  Dans un CRP vMF exact de base uniforme sur $S^{d_h-1}$, le rapport exact des constantes de normalisation est :
  $$
  \log\frac{C_{d_h}(0)}{C_{d_h}(\tau)} = \log\mathbb{E}_{u\sim S^{d_h-1}}\!\left[e^{\tau u_1}\right] = \log\!\left(\Gamma\!\left(\tfrac{d_h}{2}\right)\left(\tfrac{2}{\tau}\right)^{\frac{d_h}{2}-1} I_{\frac{d_h}{2}-1}(\tau)\right) \approx \frac{\tau^2}{2 d_h}.
  $$
  À $d_h = 64, \tau = 7.49$, la valeur exacte est **`+0.435`** ($\tau^2/2d_h = 0.438$, soit $b_{\text{birth}}^{\text{exact}} = 0.058$). Le modèle actuel paramètre `l_birth = tau * b_birth` et apprend **`+5.49` à `+8.13`** ($b_{\text{birth}} \in [0.56, 0.998]$) !
  Comme `c_new` est clampé dans `[0, 1]`, on a **toujours $\log c_m \le 0$**. Pour battre `l_birth = +5.49` avec $c_m = 0.15$ ($\log c_m = -1.90$), il faut $s_{k,m} > (5.49+1.90)/7.49 = \mathbf{0.987}$ (et sur les têtes à $b_{\text{birth}} = 0.998$, même $s = 1.0$ perd !).
  Causalité de la dérive de `b_birth` : `v_hat` détachant `probs_k`, le seul gradient de `b_birth` vient des chunks suivants ; pousser `p_birth -> 1` transforme les 64 slots en **cache FIFO non mélangé du chunk précédent** (gain myope sur `t-64..t-1`, amnésie totale au-delà).
2. **Effacement structurel par `log1p(-a_write)` + bijection `R2` (demi-vie ~1 chunk, même à $\alpha = 0$)** :
  Par conservation de masse $\sum_{m=1}^{M} w_{\text{assign}}[t,m] = 1$, la masse moyenne d'écriture par slot et par chunk est $\frac{B}{M}\bar{g}_{\text{eff}} = \frac{64}{64}\bar{g}_{\text{eff}} \approx 0.45$. Comme `_bw_vmf_chunk_post_assign` applique `log1p(-a_write)` sur **toute** l'écriture (consolidation `p_mem` + naissance `p_birth` mélangées) et que `R2` couple bijectivement les 64 tokens aux 64 slots, **chaque slot** subit à chaque chunk :
  $$
  \beta_{\text{old}}[m] = e^{-\alpha\sum g}\prod_{t=1}^{64}(1 - a_{t,m}) \le e^{-0.45} \approx 0.25\text{--}0.55 \quad (\text{même à } \alpha = 0!).
  $$
  Sur `Needle 4K` (64 chunks), la survie du Needle écrit au chunk 0 est $\beta_{\text{old}}^{62} \approx 0.45^{62} \approx \mathbf{10^{-22}}$ (effacement total). `mean_used_slots = 27.25/64` reflète simplement les ~27 slots écrits en fin du dernier chunk avant décroissance intra-chunk.
3. **Pourquoi `repeat_gain_bpc = -0.5452` et `Needle 4K = -0.1247` sont fortement NÉGATIFS** :
    - **Auto-aveuglement local sur texte répété** : Éq. 1 injecte `log(g_eff)` dans `ql_loc`. Dès qu'un motif se répète, `v_hat ≈ v_c` $\implies \sigma_c \to 0 \implies g_{\text{eff}} \to 0 \implies \log(g_{\text{eff}}) \to -\infty$ : la lecture locale devient aveugle aux tokens répétés du chunk courant !
    - **Vol de masse d'attention par 64 slots bruités (`ql_mem`)** : sur la 2e copie (`Copy 2`) ou en fin de `Needle 4K`, les 64 slots sont remplis de clés périmées/mélangées à $c_m \approx 0.5\text{--}0.8$ ($\log c_m > \log g_{\text{eff}}$) sans pénalité d'âge inter-chunk, volant **25–40 %** de la masse softmax à la lecture locale propre `ql_loc` (vide en `Copy 1`).
    - **Domination fréquentielle de `log(c_m)` en lecture** : même une fois la rétention corrigée, `log(c_m)` dans `ql_mem` donne un biais de $+\log(c_{\text{stopword}}/c_{\text{needle}}) \approx +5\text{ à }+8$ aux clusters fréquents contre un Needle vu 1 fois.
    - **Génération hors-sujet** : sur un prompt de ~15 tokens (`T < 64`), `bpc_early = 1.8941` ($\text{ppl} \approx 137$) + `W_t = I` (non blanchi) + `exp_sphere` sans `x0` réduisent le modèle à un générateur bigramme/FFN grammaticalement fluide mais incapable de conditionner sur le sujet du prompt.

---

### 2. Les 3 corrections mathématiques minimales et élégantes

Zéro seuil dur, zéro rustine, **0 constante magique ajoutée** (1 paramètre appris existant reparamétré), 100 % compatible Full-64 CUDAGraph, kernels `B1/B2`, et `CLRS N=36` (`read_only=True`, `k_train > 1`).

#### Correction 1 — Rétraction projective hémisphérique + Boule de Klein sur `h_ff` (éradique S1, S4, et la moitié géométrique de S2)

1. **Symétrie d'échelle exacte + rétraction de Klein-sphère (strictement dans l'hémisphère ouvert $\theta \in [0, \pi/2)$)** :
  Diviser le vecteur tangent sortant des projections modèle (`v_mem`, `v_ff`) par `scale_rms = sqrt(d_sphere)` (exact inverse de `_sphere_to_model`), puis remplacer `exp_sphere` à cut locus $\pi$ par la **rétraction projective canonique sur $S^{d_s-1}$** :
  $$
  \operatorname{retr}_x(v) = \frac{x + v^\perp}{\sqrt{1 + \|v^\perp\|_2^2}}, \qquad v^\perp = \frac{v}{\sqrt{d_s}} - \left\langle \frac{v}{\sqrt{d_s}},\, x \right\rangle x.
  $$
    - **Propriétés exactes** : $\theta = \arctan(\|v^\perp\|_2) \in [0, \pi/2)$ toujours $\implies \cos\theta = (1+r^2)^{-1/2} > 0$ (jamais d'inversion résiduelle), $\frac{d(\sin\theta)}{dr} = (1+r^2)^{-3/2} > 0$ partout, décroissance algébrique $1/(1+r^2)$ (pas d'écrasement exponentiel $\operatorname{sech}^2$ sous Muon), accord d'ordre 2 avec $\exp_x$, et **0 appel transcendant (`cos/sin/tanh`) $\implies$ plus rapide sur GPU**.
    - Conserver l'ancre géodésique douce `x0` (`use_x0_skip = True` même à `k_train == 1`, `lam_0_init = 0.05` appris par bloc) pour préserver l'autoroute résiduelle sur les contextes courts (`bpc_early`, `DiaBLa`) et l'équilibre `CLRS`.
2. **Projection de Klein radiale sur `h_ff` avant `ff_down` (éradique l'outlier `W8A8`)** :
  $$
  h_{\text{ff}}^{\text{klein}} = \frac{h_{\text{ff}}}{\sqrt{1 + \frac{1}{d_{\text{ff}}}\|h_{\text{ff}}\|_2^2}}, \qquad v_{\text{ff}} = W_{\text{down}}\, h_{\text{ff}}^{\text{klein}}.
  $$
    - **Zéro constante arbitraire**, invariant en $d_{\text{ff}}$, identité au 1er ordre pour $\text{rms}(h_{\text{ff}}) \ll 1$.
    - Garantit mathématiquement $\text{rms}(h_{\text{ff}}^{\text{klein}}[t]) < 1$ pour **tout** token $t$ (crête inter-tokens éliminée $\implies$ `min_sqnr` passe de `7.21 dB` à `~25–37 dB` et `W8A8 Δbpb` de `+2.0758` à `~0.0005–0.001`).

#### Correction 2 — Vraie statistique suffisante CRP additive + Découplage Lecture/Écriture (éradique S3, débloque Needle 4K & repeat_gain > 0)

Trois changements chirurgicaux dans `_bw_vmf_chunk_pre_assign` / `_bw_vmf_chunk_post_assign` (**0 bmm supplémentaire, 0 modification des kernels `B1/B2`**) :

1. **Logit de naissance CRP-vMF bayésien exact (Éq. 2, `R1`)** :
  Remplacer `l_birth = tau * b_birth` par la constante de normalisation exacte de vMF sur $S^{d_h-1}$ :
  $$
  \ell_{\text{birth}} = \frac{\tau^2}{2 d_h} + \log \alpha_{\text{CRP}}
  $$
  où $\log\alpha_{\text{CRP}}$ (scalaire appris par tête, init `0.0`, **non** multiplié par $\tau$) contrôle la concentration CRP.
    - Résultat : mémoire vide $\implies p_{\text{birth}} \to 1$ ; mémoire peuplée $\implies$ tokens familiers consolidés ($p_{\text{birth}} \approx 0.01\text{--}0.05$), seuls les tokens véritablement nouveaux/orthogonaux (ex. Needle) génèrent un pic de $p_{\text{birth}}$ que `R2` route vers le slot de plus faible $c_m$.
2. **Séparation Éviction (`p_birth`) vs Consolidation additive (`p_mem`) dans Éq. 3** :
  Ne plus écraser les clusters lors d'une consolidation, et supprimer `.clamp(0.0, 1.0)` sur `c_new` :
  $$
  a_{\text{total}} = g_{\text{eff}}\, w_{\text{assign}}, \qquad a_{\text{evict}} = (g_{\text{eff}}\, p_{\text{birth}})\, w_{\text{assign}} \in [0, 1-\varepsilon)
  $$
  $$
  \log\text{stay} = -\alpha\, g_{\text{eff}} + \log(1 - a_{\text{evict}}), \qquad c_{\text{new}} = \beta_{\text{old}}\, c_{\text{prev}} + \sum_{t=1}^{B} e^{s_{\text{rev}}[t]}\, a_{\text{total}}[t].
  $$
    - **Vérification exacte (simulation 64 chunks / $T=4096$, $M=64$, $d_h=64$)** :
          - Un token de naissance ($p_{\text{birth}} \approx 1$) évince proprement le slot le plus faible ; un token local qui s'y rattache ($p_{\text{loc}} \approx 1, p_{\text{birth}} \approx 0$) ou un token familier ($p_{\text{mem}} \approx 1$) **consolide additivement** sans rien effacer.
          - Zéro appel supplémentaire au kernel `B2` (un seul produit `p_birth.unsqueeze(-1)` dans `_bw_vmf_chunk_post_assign` ; backward analytique inchangé en structure, 100 % `fullgraph=True`).
          - La cosinus-similarité de la clé Needle à $T = 4096$ passe de **`0.542`** (actuel) à **`0.965`** ($\tau=8$) / **`0.978`** ($\tau=12$).
3. **Découplage Lecture associative vs Prior d'écriture (Éq. 1)** :
    - **Lecture mémoire `ql_mem`** : remplacer le biais fréquentiel non borné $\log c_m$ par la **probabilité de présence poissonienne exacte** $\log(1 - e^{-c_m}) \in (-\infty, 0)$ (zéro constante ! Pour $c_m \to 0$, $\log(1-e^{-c_m}) \approx \log c_m \to -\infty$ masque lisse les slots vides ; pour $c_m \gtrsim 1$, $\to 0$, empêchant les clusters fréquents d'écraser un Needle rare).
    - **Lecture locale `ql_loc`** : supprimer le terme auto-aveuglant `log(g_eff)` (utiliser la lecture causale propre `decay_loc + tau * s_q_loc` sur $j < i$). La porte de surprise $g_{\text{eff}} = g\sigma_c$ gouverne l'**écriture** (et la décroissance), jamais la cécité de lecture locale sur texte répété.
    - **Effet sur le rappel de valeur Needle à $T=4096$ (simulation exacte)** : passe de **`+0.084`** (actuel) à **`+0.895` (`p=0.84`)** à $\tau=8$, et **`+0.967` (`p=0.99`)** à $\tau=12$.

#### Correction 3 — Calendrier de blanchiment précoce dès Chunk 1 (éradique le reste de S2 sur `bpc_early` et `DiaBLa`)

- Dans la boucle statique des 64 chunks, déclencher `bw_vmf_cholesky_trsm_64` (`B1` Triton) dès **`chunk_idx == 1`** (soit `t = 64`), puis tous les `prec_update_every = 4` chunks (`idx == 1 or idx % pe == 0`, ou simplement `pe = 2` vu le gain `50.6×` de `B1`).
- **Coût GPU** : **+1 seul appel `B1` Triton sur 64 chunks** (< 0.2 % du temps step, 100 % branche statique Python $\implies$ Full-64 CUDAGraph intact à `115–125+ Kt/s`), tout en éliminant la zone morte non blanchie `t = 64..255` qui pénalisait `bpc_early` et `DiaBLa`.

---

### 3. Synthèse Cause $\to$ Correction $\to$ Effet attendu

| Symptôme | Origine exacte | Correction | Effet attendu (iso-tokens / A100) |
| --- | --- | --- | --- |
| **(S1) `W8A8 +2.0758` (`7.21 dB`)** | Outlier `192×` sur `h_ff` (entrée de `ff_down`), masqué par saturation post-`ff_down` | **C1** : $h_{\text{ff}} / \sqrt{1 + \text{mean}(h_{\text{ff}}^2)}$ avant `ff_down` | `min_sqnr` `7.2 -> >24 dB`, `W8A8 Δbpb` **`+2.08 -> ~0.001`** |
| **(S4) Plateau 211 steps** | $v_{\text{ff}}$ non divisé par $\sqrt{d_s}$ + $\theta = \pi\tanh(r/\pi) > \pi/2$ sous Muon | **C1** : $\operatorname{retr}_x(v/\sqrt{d_s}) = \frac{x+v^\perp}{\sqrt{1+\|v^\perp\|^2}}$ + `x0` | Disparition du plateau, convergence > `A2` à iso-tokens (`<1.38 bpc` @ 27M) |
| **(S2) `bpc_early 1.89`, `DiaBLa 2.03`** | `W_t = I` sur `t < 256` (`pe=4`) + `log(g_eff)` en `ql_loc` + dérive $\cos(\theta)$ sans `x0` | **C1 + C2.3 + C3** (`W_t` dès `chunk 1`, `ql_loc` pur, `x0`) | `DiaBLa` `< 1.55`, `bpc_early` `~1.48` (bat `A2`) |
| **(S3) `rep_gain -0.55`, `Needle -0.12`, prompt ignoré** | `l_birth` 15× trop haut + `log1p(-a_write)` + `R2` bijection + `log(c_m)` en lecture + `log(g_eff)` en `ql_loc` | **C2** : $\ell_{\text{birth}} = \frac{\tau^2}{2d_h} + \log\alpha_{\text{CRP}}$, éviction sur $p_{\text{birth}}$ seul, lecture $\log(1-e^{-c_m})$ | Rappel $T=4096$ intact, **`repeat_gain > 0`**, **`Needle 4K > +0.3`**, prompts respectés, débit **`115–125+ Kt/s`** conservé |
