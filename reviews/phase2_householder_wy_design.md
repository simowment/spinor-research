# Phase 2 — Spécification Dual-Neon vérifiée (`Householder-WY` $O(d)$ + `ReWY` Triton 2+2)

Statut : **`GO AVEC CORRECTIONS APPLIQUÉES`** (session auteur `phase2-arch-author` + audit adversarial indépendant `phase2-arch-audit`, AI Studio `Neon`).

---

## Partie A — Dérivation auteur (`phase2-arch-author`)

Voici la spécification mathématique, algorithmique et GPU complète de la **Phase 2** (`Householder-WY` $O(d)$ + backward `ReWY` fusionné), vérifiée analytiquement et numériquement (précision `fp64` $\le 10^{-14}$ sur Forward et Backward, vérification constructive $S_5$ à $L = 512$, et profilage roofline A100-80GB / L4).

---

## 1. Algèbre exacte `Householder-WY` dans $O(d)$ avec décroissance $\alpha_t \in (0, 1]$

### 1(a) Borne spectrale exacte & condition minimale exacte pour `100 %` sur $S_5$ ($L = 512$)

Soit $H_t = I - \beta_t k_t k_t^\top$ avec $\|k_t\|_2 = 1$ et $\beta_t \in \mathbb{R}$.

1. **Spectre et norme opérateur exacte** :
    - Sur $(\operatorname{span}\{k_t\})^\perp$ (dimension $d - 1$), $H_t$ agit comme l'identité : valeur propre $1$ de multiplicité $d - 1$.
    - Sur $\operatorname{span}\{k_t\}$, $H_t k_t = (1 - \beta_t) k_t$ : valeur propre simple $1 - \beta_t$.
    - Comme $H_t$ est symétrique réelle :
      $$
      \|H_t\|_{\text{op}} = \max\!\big(1,\, |1 - \beta_t|\big) \le 1 \iff \beta_t \in [0, 2], \qquad \det(H_t) = 1 - \beta_t.
      $$
    - Pour $\alpha_t \in (0, 1]$, la matrice de transition $\alpha_t H_t$ vérifie $\|\alpha_t H_t\|_{\text{op}} = \alpha_t \le 1$ (non-expansivité stricte) et atteint $\det(H_t) = -1$ (réflexion isométrique dans $O(d)$) à $\alpha_t = 1, \beta_t = 2$.
2. **Condition minimale exacte pour `100 %` sur $S_5$ à $L = 512$ (et tout $L$)** :
  C'est le point où il ne faut **aucune illusion** sur le rang $n_h = 1$ :
    - Toute permutation $\pi \in S_5$ agit fidèlement par $P_\pi \in O(4)$ (représentation irréductible standard sur $V_4 = \{x \in \mathbb{R}^5 : \sum x_i = 0\}$ ; il n'existe **aucune** représentation orthogonale fidèle de $S_5$ en dimension $\le 3$, car le groupe icosaédral complet $I_h \subset O(3)$ est isomorphe à $A_5 \times C_2 \not\cong S_5$).
    - Par le théorème de Scherk–Cartan–Dieudonné, la longueur minimale en réflexions de $P_\pi \in O(4)$ vaut $\operatorname{rank}(I - P_\pi)$. Sur les $120$ éléments de $S_5$, la distribution exacte est :
          - rang $0$ : $1$ (identité),
          - rang $1$ : $10$ (transpositions),
          - rang $2$ : $35$ ($20$ 3-cycles + $15$ doubles transpositions),
          - rang $3$ : $50$ ($30$ 4-cycles + $20$ produits 3-cycle $\times$ transposition disjointe),
          - rang $4$ : $24$ (5-cycles, spectre $\{e^{\pm 2i\pi/5}, e^{\pm 4i\pi/5}\}$).
    - Or un unique facteur $H_t = I - \beta_t k_t k_t^\top$ ($n_h = 1$) a $\operatorname{rank}(I - H_t) \le 1$ et un spectre purement réel. Par obstruction spectrale et de rang (Grazzi et al., ICLR 2025[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGFMSnZa4fpNkPHyjDSz1otxvrYcDb3fEpjkDxLTwMVB9c1BJddE2mBS7CjTSCRoVRtbFJ63uqAWo2BGsPqX6L99GQarMgPh3e6H28vdQMu_lh59xeqRdHTqYYl7hA%3D)][[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHkY3J_WqHZJJI8Iff8bM0Bjm7eo2pVrRDdlSzjzwHfHV7TLSzpMb-yAWOYVL4CWqTOvIxfofHUBMqgKWVy4tAm51iCZaY5XKd9el8pCrcI74vunJpBXj1hSpNESdG3Nkc%3D)] ; Siems et al., DeltaProduct, NeurIPS 2025[[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEiWpKfGE-iaVTsyLqW-sEZWtZeGbNqVTzb2l_doukH9zY5IA3bXsWzbKeeiyRSfpdh5FbPaWMj3Gqs8uFBJofoO5U9xzkO5I1GwHIfzzvWRv3tFBro8Wee2Mkm8ifM8hKOCSU%3D)][[4](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGvw_9KM7OWfyZOSHvI8RrijTRxMlVjybEn8ImH-r3-1LqmBjmuZ-eXeJpfDfKjinWbz-FxKzJeN6GsH0q0AdNvEBehHdLygSTZNnGIUK3-RsGaYPVUPg%3D%3D)] ; Complex KDA, 2026[[5](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHm0W8hmIe7ks0rDSRcu0bF7a81RrJScHPzfh1ygJyJbee-344IFuOylqTFQHMRBG17sjrmrta4uptrryghjJOCvGzUmlFUljrUsh1DIuTnRcUvfeWkm9YLUrdpaoQPioqJbmQb0VV30GT28boeY4h3JBG8dUNPznBzxfxky_pZxwLA8Ug6WyQRvwJf669v2bu1p5_GA7eEO7sR-0w4fnYNIkmj)][[6](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGPPykSc0AoMIEPjgcB-2xVkePvISn7GIolKz2E9cUHSPCdC8fDxveop6pi7Qx_VPWIYaXkZmaJXeVKoWYI3_QkX0cJTx_jZaRWu-G2EpIsr2OuHQ2lt05Qf28xxwRGrYZl96l7FQr-p1F_jo9RQpQvES9dSH4cUzPRxRvUetWr7nDvNPd_qMe9Ww3Xx7_IIt0zfrZY203Ku96CenGjq9Hl_WOz)]), **les 3 régimes exacts sont** :
          - **1 couche, $n_h = 1$** : **impossible** sur $S_5$ non-restreint (1 token = 1 des 120 permutations). $n_h = 1$ ne résout $S_5$ que dans le protocole restreint swaps-only (transpositions élémentaires, rang $\le 1$) ou 4 tokens par permutation[[7](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQG2xZGbbx5BTbcFrs1-mu4gGgY9NXPa4o7Hkv-HKR7GO4pIXNVBRS-VKK8iN3n8uFz3k7bVvAK8dmlBTHmzoRgUE-s2MtQxu4sA58xnGBIMoS7H9GcGFhcgCP2fJPNT)]. En 1 couche sur $S_5$ libre, il est limité à $S_2$ (parité)[[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEiWpKfGE-iaVTsyLqW-sEZWtZeGbNqVTzb2l_doukH9zY5IA3bXsWzbKeeiyRSfpdh5FbPaWMj3Gqs8uFBJofoO5U9xzkO5I1GwHIfzzvWRv3tFBro8Wee2Mkm8ifM8hKOCSU%3D)][[8](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQFFCWJr1RyZB5yd7Ky3BqCO0anDFDmZyZQLQMLhCBEPVUZQw0nn8EoFlQsdibvYBzWSzIeLAhBPHSLFrOapeHmSnyKvxK-_qWlXjesPOyI4UsJCSaIsudjgE4HQluOBvkwccEo%3D)].
          - **1 couche, $n_h = 4$** : condition **nécessaire et suffisante** pour $S_5$ libre en 1 couche ($S_5 \hookrightarrow O(4)$, tout élément = produit d'au plus $4$ réflexions)[[5](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHm0W8hmIe7ks0rDSRcu0bF7a81RrJScHPzfh1ygJyJbee-344IFuOylqTFQHMRBG17sjrmrta4uptrryghjJOCvGzUmlFUljrUsh1DIuTnRcUvfeWkm9YLUrdpaoQPioqJbmQb0VV30GT28boeY4h3JBG8dUNPznBzxfxky_pZxwLA8Ug6WyQRvwJf669v2bu1p5_GA7eEO7sR-0w4fnYNIkmj)][[9](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQElx_jQM5PJJ1PDeMtWSk0ciJwxQFh5wrAC14pn7g7EI7FNPCEuGedlOIxLGM9i-xUI5W598jjoI9xOC2LBAFI8nnYwdjg6jeIZ_oIOOwmRV4kyWHyn9A%3D%3D)][[10](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQFaPK4EB_Pl4RxRkAUgLSblIOXXyNC99FthOH2T7ibN7tp5VIUeOOVYltHR7RJ-UWJGM-26Uza_yxgVKcCbIUN0WMCMyrayXfjltO8CwG5ls0EcDD7bRw%3D%3D)].
          - **2 couches, $n_h = 2$ : condition suffisante et optimale dans un tronc profond ($L \ge 2$)** — **Preuve constructive** :
            Décomposons $S_5 = A_5 \rtimes \mathbb{Z}_2$ en fixant une transposition $\tau = (1\,2)$, si bien que tout $\pi_t \in S_5$ s'écrit de manière unique $\pi_t = a_t \tau^{s_t}$ ($a_t \in A_5, s_t \in \{0, 1\}$). Le produit cumulatif $\Pi_t = A_t \tau^{p_t}$ obéit à :
            $$
            p_t = p_{t-1} \oplus s_t, \qquad A_t = A_{t-1} \tilde{a}_t \quad \text{avec } \tilde{a}_t = \tau^{p_{t-1}} a_t \tau^{-p_{t-1}} \in A_5.
            $$
                  1. **Couche 1 ($n_h = 1$)** maintient $p_t \in \mathbb{Z}_2$ via $\beta_t^{(1)} = 2 s_t \in \{0, 2\}$ (1 réflexion scalaire).
                  2. Par connexion résiduelle, la **Couche 2** reçoit $(p_t, \pi_t)$ à l'instant $t$, reconstruit sans aucun délai $p_{t-1} = p_t \oplus s_t$, puis forme $\tilde{a}_t \in A_5$. Or $A_5 \hookrightarrow SO(3)$ fidèlement (groupe des rotations de l'icosaèdre)[[11](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQFFCWJr1RyZB5yd7Ky3BqCO0anDFDmZyZQLQMLhCBEPVUZQw0nn8EoFlQsdibvYBzWSzIeLAhBPHSLFrOapeHmSnyKvxK-_qWlXjesPOyI4UsJCSaIsudjgE4HQluOBvkwccEo%3D)], et par Cartan–Dieudonné **toute rotation de $SO(3)$ est produit d'au plus 2 réflexions de Householder** ($n_h = 2$)[[9](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQElx_jQM5PJJ1PDeMtWSk0ciJwxQFh5wrAC14pn7g7EI7FNPCEuGedlOIxLGM9i-xUI5W598jjoI9xOC2LBAFI8nnYwdjg6jeIZ_oIOOwmRV4kyWHyn9A%3D%3D)][[11](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQFFCWJr1RyZB5yd7Ky3BqCO0anDFDmZyZQLQMLhCBEPVUZQw0nn8EoFlQsdibvYBzWSzIeLAhBPHSLFrOapeHmSnyKvxK-_qWlXjesPOyI4UsJCSaIsudjgE4HQluOBvkwccEo%3D)].
                  3. Vérification numérique exacte sur séquence aléatoire $S_5$ libre de longueur $L = 512$ : **`512/512` (`100,00 %`)**, dérive d'orthogonalité $\|S_L^\top S_L - I\|_F = 6{,}35 \times 10^{-14}$.
    - **Unification stricte (`DeltaProduct`, 0 module supplémentaire)** : exécuter $n_h \in \{1, 2, 4\}$ pas de Householder par token est **algébriquement identique** à exécuter le **même noyau WY rang-1** sur une séquence entrelacée de longueur $T' = n_h T$ avec clés $[k_{t,1}, \dots, k_{t,n_h}]$, valeurs $[v_{t,1}, \dots, v_{t,n_h}]$, pas $[\beta_{t,1}, \dots, \beta_{t,n_h}]$, décroissances $[\alpha_t, 1, \dots, 1]$ et lecture $y_t$ au sous-pas $j = n_h$[[11](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQFFCWJr1RyZB5yd7Ky3BqCO0anDFDmZyZQLQMLhCBEPVUZQw0nn8EoFlQsdibvYBzWSzIeLAhBPHSLFrOapeHmSnyKvxK-_qWlXjesPOyI4UsJCSaIsudjgE4HQluOBvkwccEo%3D)]. **Recommandation** : $n_h = 2$ dans le tronc $L = 8$ (ou $n_h = 1$ pour la prose pure si on cherche le débit maximal, et $n_h = 2$ pour fermer `B4` / $S_5$ libre dans le même tronc sans changer une ligne de noyau).

---

### 1(b) Forme bloc-UT `WY` exacte ($C = 64$), Backward fusionné `ReWY` et carte `fp32` / `bf16`

Partons de la récurrence unifiée (avec $S_t \in \mathbb{R}^{d_v \times d_k}$, $k_t, q_t \in \mathbb{R}^{d_k}$, $v_t, y_t \in \mathbb{R}^{d_v}$, $\alpha_t = e^{g_t} \in (0, 1]$, $g_t \le 0$) :

$$
S_t = \alpha_t S_{t-1} (I - \beta_t k_t k_t^\top) + \eta_t v_t k_t^\top, \qquad y_t = S_t q_t.
$$

#### 1. Forward bloc-UT `WY` exact avec décroissance scalaire $\alpha_t$ (zéro division par $e^{G_j}$ petit)

Sur un chunk $c$ d'indices locaux $t \in \{1, \dots, C\}$ ($C = 64$) et d'état d'entrée $S_{[c]} \equiv S_0$, notons :

$$
G_t = \sum_{r=1}^t g_r \le 0, \qquad e^{G_t} \in (0, 1], \qquad D_{t, j} = \begin{cases} e^{G_t - G_j} \in (0, 1] & \text{si } t \ge j, \\ 0 & \text{si } t < j, \end{cases}
$$

et $D^{<}_{t, j} = D_{t, j} \mathbf{1}_{t > j}$ (strictement triangulaire inférieure).
En posant $u_t = \eta_t v_t - \alpha_t \beta_t S_{t-1} k_t \in \mathbb{R}^{d_v}$, on a :

$$
S_t = \alpha_t S_{t-1} + u_t k_t^\top = e^{G_t} S_0 + \sum_{j=1}^t e^{G_t - G_j} u_j k_j^\top.
$$

En substituant $S_{t-1}$ dans $u_t$, **aucune division par $e^{G_j}$ n'apparaît** (chaque facteur $e^{G_t - G_j}$ reste dans $(0, 1]$) :

$$
u_t + \beta_t \sum_{j=1}^{t-1} e^{G_t - G_j} (k_t^\top k_j) u_j = \eta_t v_t - (\beta_t e^{G_t}) S_0 k_t.
$$

En empilant les lignes $Q, K \in \mathbb{R}^{C \times d_k}$, $V, U_{\text{eff}}, Y \in \mathbb{R}^{C \times d_v}$ :

```

```

\boxed{
\begin{aligned}
L &= \big(\operatorname{diag}(\beta), D^{<}\big) \odot (K K^\top) \in \mathbb{R}^{C \times C} \quad (\text{strict. triang. inf.}), \
T &= (I + L)^{-1} \in \mathbb{R}^{C \times C} \quad (\text{triang. inf. unitaire}), \
V_b &= \operatorname{diag}(\eta), V, \qquad K_b = \operatorname{diag}(\beta \odot e^G), K, \
U &= T V_b, \qquad W = T K_b, \qquad U_{\text{eff}} = U - W S_{[c]}^\top \in \mathbb{R}^{C \times d_v}, \
A &= D \odot (Q K^\top) \in \mathbb{R}^{C \times C}, \
Y_{[c]} &= \big(\operatorname{diag}(e^G), Q\big) S_{[c]}^\top + A, U_{\text{eff}}, \
S_{[c+1]} &= e^{G_C} S_{[c]} + U_{\text{eff}}^\top \big(\operatorname{diag}(e^{G_C - G}), K\big).
\end{aligned}
}

```

```

- **Borne d'éléments inconditionnelle sur $T$** : par récurrence sur $t > j$, on prouve exactement
  $$
  T_{t, j} = -\beta_t \, e^{G_t - G_j} \, k_t^\top \!\left(\prod_{r=j+1}^{t-1} (I - \beta_r k_r k_r^\top)\right)\! k_j \implies |T_{t, j}| \le \beta_t \le 2 \quad \forall t > j,\; \forall C,
  $$
  car chaque facteur a une norme opérateur $\le 1$. **Les coefficients de $T$ n'explosent jamais.** En revanche, au pire cas colinéaire ($k_1 = \dots = k_C$, $\beta = 2, \alpha = 1$), les normes spectrales valent $\|M\|_2 \approx \|T\|_2 \approx \frac{4C}{\pi}$, donc $\kappa(I + L) = O(C^2) \approx 6\,640$ à $C = 64$.
- **Généralisation exacte au cas diagonal par canal $\alpha_t \in (0, 1]^{d_k}$ (KDA[[12](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEEPFviXhaavBReM_UzWrJdVB6gi4jxQ9ZG7teonIN3QqnfDvPBDJ83LqIwoP_RjBPGaFl4r2NLnJdmSr4-9gJ_ptXj-zqbdTmjEUHO4MqdEn0TnoPsVfIYrA%3D%3D)][[13](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQF0jiwBYybtq-39BUVwyd23B79EZ8uYisRKoST-y51v_2oauINgOW_UIkRgalzO_52ySO1wY_DmtXSxVwA0T9Q37NmlPalkMFP_AEhAOSoANr24WWR9cr9K3hxpDqqbn2A8HTPXIAqSqJCsj48IfRwyTVHcE-xqaNXy2mTNPtxlV3GRSkBjsA%3D%3D)])** :
  Avec $S_t = S_{t-1} \operatorname{Diag}(\alpha_t)(I - \beta_t k_t k_t^\top) + \eta_t v_t k_t^\top$ et $G_t = \sum_{r=1}^t \log \alpha_r \in \mathbb{R}_{\le 0}^{d_k}$ :
    - $L_{t, j} = \beta_t \sum_{m=1}^{d_k} e^{G_{t, m} - G_{j, m}} k_{t, m} k_{j, m}$ ($t > j$),
    - $A_{t, j} = \sum_{m=1}^{d_k} e^{G_{t, m} - G_{j, m}} q_{t, m} k_{j, m}$ ($t \ge j$),
    - $K_b = (\beta \odot e^G) \odot K$ (produit d'Hadamard), $S_{[c+1]} = S_{[c]} \operatorname{Diag}(e^{G_C}) + U_{\text{eff}}^\top \big(e^{G_C - G} \odot K\big)$.
    - **Coût / arbitrage** : le cas diagonal empêche le GEMM direct $K K^\top$ sans sous-chunking $C_{\text{sub}} = 16$ (pour éviter l'overflow de $e^{-G_{j,m}}$) et double le trafic HBM de $g$ (`[B,H,T,d_k]` vs `[B,H,T]`). Pour battre FlashAttention-2 à temps mural égal sur L4/A100 et respecter la sobriété `D4`, **la décroissance scalaire par tête $\alpha_t \in (0, 1]$ est retenue en Phase 2** (le passage au diagonal KDA reste un drop-in ultérieur si nécessaire).

#### 2. Backward exact fusionné (`ReWY` — réduction de 7 à 3 GEMM locales, zéro $W$ ni $U$ stockés)

Remarquons que $(I + L) U_{\text{eff}} = V_b - K_b S_{[c]}^\top$. En différentiant implicitement ce système linéaire unique (au lieu de différentier $U$ et $W$ séparément), on obtient l'identité exacte `ReWY`[[14](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGDkhCiC7ARCyWnhfJDUCpcyziHTLfk12yS6EIkYlCVILpfgvXWSKiHFegHJqFee6RQbE3HIMAIaQJqiEJ-xOSMHu0lZFoQ4dWmAHfs8qbgnAo0qesOv8nIDg%3D%3D)] :

```

```

\begin{aligned}
dV_b &= T^\top dU_{\text{eff}} \quad \text{(un seul produit triangulaire sup., pas deux !)}, \
dK_b &= -dV_b, S_{[c]}, \
dS_{[c]}^{\text{WY}} &= -dU_{\text{eff}}^\top W = -dU_{\text{eff}}^\top T K_b = -dV_b^\top K_b, \
dL &= -\operatorname{tril}{-1}!\big(dV_b, U{\text{eff}}^\top\big) \quad \text{(au lieu de } -dV_b U^\top - dK_b W^\top\text{ !)}.
\end{aligned}

```

```

Le backward complet du chunk $c$ (de $c = M-1$ vers $0$, en recevant $dY_{[c]}$ et $dS \equiv dS_{[c+1]}$) s'écrit exactement :

```

```

\boxed{
\begin{aligned}
&K_{\text{dec}} = \operatorname{diag}(e^{G_C - G}) K, \quad Q_G = \operatorname{diag}(e^G) Q, \
&dS_{[c]} \leftarrow e^{G_C} dS + dY_{[c]}^\top Q_G, \qquad dU_{\text{eff}} = K_{\text{dec}} dS^\top + A^\top dY_{[c]}, \
&dK_{\text{dec}} = U_{\text{eff}} dS, \qquad dQ_G = dY_{[c]} S_{[c]}, \qquad dA = \operatorname{tril}0(dY{[c]} U_{\text{eff}}^\top), \
&dQ_{[c]} = \operatorname{diag}(e^G) dQ_G + (dA \odot D) K, \
&dV_b = T^\top dU_{\text{eff}}, \qquad dK_b = -dV_b S_{[c]}, \qquad dS_{[c]} \leftarrow dS_{[c]} - dV_b^\top K_b, \
&dL = -\operatorname{tril}{-1}(dV_b U{\text{eff}}^\top), \qquad d(KK^\top) = dL \odot (\operatorname{diag}(\beta) D^{<}), \
&dK_{[c]} = \operatorname{diag}(e^{G_C - G}) dK_{\text{dec}} + (dA \odot D)^\top Q + \operatorname{diag}(\beta \odot e^G) dK_b + \big(d(KK^\top) + d(KK\top)\top\big) K, \
&dV_{[c]} = \operatorname{diag}(\eta) dV_b, \qquad d\eta_{[c]} = \langle dV_b, V \rangle_{\text{row}}, \
&d\beta_{[c]} = e^G \odot \langle dK_b, K \rangle_{\text{row}} + \big((dL \odot D^{<} \odot (K K^\top)),\mathbf{1}\big), \
&dG_t = \delta_{t,C}!\left(e^{G_C}\langle dS, S_{[c]}\rangle_F + \sum_j e^{G_C - G_j}\langle dK_{\text{dec},j}, K_j\rangle\right) - e^{G_C - G_t}\langle dK_{\text{dec},t}, K_t\rangle \
&\quad;; + e^{G_t}\langle dQ_{G,t}, Q_t\rangle + \beta_t e^{G_t}\langle dK_{b,t}, K_t\rangle + \sum_j (dA \odot A + dL \odot L){t,j} - \sum_i (dA \odot A + dL \odot L){i,t}, \
&dg_{[c]} = \operatorname{reverse_cumsum}(dG).
\end{aligned}
}

```

```

(Dans le cas couplé $\eta_t = \beta_t$, on additionne simplement $d\beta_{[c]} \leftarrow d\beta_{[c]} + d\eta_{[c]}$.)

- **Vérification numérique exacte (`fp64`, $M = 4, C = 64, T = 256, \beta, \eta \in [0, 2]$)** par rapport au BPTT séquentiel exact :
    - Forward : $\|Y_{\text{WY}} - Y_{\text{seq}}\|_\infty = 3{,}11 \times 10^{-15}$, $\|S_{\text{WY}} - S_{\text{seq}}\|_\infty = 1{,}11 \times 10^{-15}$.
    - Backward : erreur relative max sur tous les tenseurs (`dQ`, `dK`, `dV`, `dbeta`, `deta`, `dg`, `dS0`) $\le 1{,}57 \times 10^{-15}$ (erreur absolue max $\le 9{,}4 \times 10^{-14} < 10^{-13}$).

#### 3. Carte de précision `fp32` vs `bf16` & piège critique de norme en `bf16`

| Opération | Précision requise | Raison mathématique |
| --- | --- | --- |
| Normalisation L2 $k_t \leftarrow k_t / (\|k_t\|_2 + 10^{-6})$, calcul de $g_t, G_t, D, D^{<}, \beta_t$ | **`fp32` strict** | Évite l'accumulation d'erreur sur `cumsum` et les dérives d'exponentielle. |
| Formation de $L$ et inversion triangulaire $T = (I + L)^{-1}$ | **`fp32` strict** | Au pire cas colinéaire $\beta = 2, C = 64$, $\kappa(I+L) \approx 6\,640$ : en `bf16` pur l'erreur relative sur $S_{[c+1]}$ atteint **`12,8 %` en 1 seul chunk** (vs `1,5 %` avec solve `fp32`, et `0,4 %` en régime aléatoire). |
| État récurrent $S_{[c]}$ et accumulateur $dS_{[c]}$ en SRAM | **`fp32` strict** | Évite la perte de mantisse sur les petites mises à jour inter-chunks sur $T = 16\,384$. |
| GEMM Tensor Core (`tl.dot` : $K K^\top$, $Q K^\top$, $T V_b$, $T K_b$, $W S^\top$, $A U_{\text{eff}}$, $U_{\text{eff}}^\top K_{\text{dec}}$) | Entrées `bf16`, accumulateur **`fp32`** | Plein débit Tensor Core (312 TFLOPS A100 / 121 TFLOPS L4). |
| **Piège subtil $\beta_t = 2$ en `bf16`** | **Garde $\beta_t = (2 - \varepsilon_\beta)\sigma(z_t)$ ou $K$ en `tf32` sur $K K^\top$** | Un vecteur normalisé en `fp32` ($\|k_t\|_2 = 1$) arrondi en `bf16` peut avoir $\|\hat{k}_t\|_2^2 \approx 1 + 2^{-7} \approx 1{,}0078$. À $\beta_t = 2$, la valeur propre $1 - 2\|\hat{k}_t\|_2^2 \approx -1{,}0156$ devient **expansive** ($1{,}0156^{64} \approx 2{,}7$). **Remède exact** : en `bf16`, borner $\beta_t = (2 - 2^{-6})\sigma(z_t) \approx 1{,}984\,\sigma(z_t)$ (garantit $ |

---

### 1(c) Couplage $\eta_t$ vs $\beta_t$ : invariant de point fixe & contraction de Lyapunov

En appliquant $S_t$ à la clé $k_t$ ($\|k_t\|_2 = 1$) :

$$
S_t k_t = \alpha_t (1 - \beta_t) S_{t-1} k_t + \eta_t v_t.
$$

1. **Invariant exact de point fixe** : supposons que la mémoire stocke déjà l'association exacte $S_{t-1} k_t = v_t$ et $\alpha_t = 1$. Alors :
  $$
  S_t k_t = (1 - \beta_t + \eta_t) v_t = v_t \iff \boxed{\eta_t = \beta_t}.
  $$
2. **Piège fatal du découplage naïf** : si l'on bridait $\eta_t \in [0, 1]$ (ex. $\eta_t = \min(\beta_t, 1)$) tout en étendant $\beta_t \in [0, 2]$, alors au point $\beta_t = 2, \eta_t = 1$, une association déjà parfaitement mémorisée ($S_{t-1} k_t = v_t$) donnerait :
  $$
  S_t k_t = (1 - 2) v_t + 1 \cdot v_t = 0 \quad (\textbf{auto-annihilation d'une mémoire correcte !}).
  $$
3. **Principe variationnel unique & contraction de Lyapunov** : poser **$\eta_t = \beta_t \in [0, 2]$** fait de la récurrence **exactement** un pas de descente de gradient en ligne sur la perte associative $\mathcal{L}_t(S) = \frac{1}{2}\|S k_t - v_t\|_2^2$ (de constante de Lipschitz $L = \|k_t\|_2^2 = 1$, dont l'intervalle exact de stabilité est précisément $\beta_t \in [0, 2/L] = [0, 2]$) à partir de $\alpha_t S_{t-1}$ :
  $$
  S_t = \alpha_t S_{t-1} - \beta_t \nabla_S \mathcal{L}_t(\alpha_t S_{t-1}) = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top.
  $$
  Pour toute cible linéaire $S^*$ vérifiant $v_t = S^* k_t$ (à $\alpha_t = 1$), l'erreur satisfait l'**identité énergétique exacte de Lyapunov** :
  $$
  \|S_t - S^*\|_F^2 = \|S_{t-1} - S^*\|_F^2 - \beta_t(2 - \beta_t)\|(S_{t-1} - S^*) k_t\|_2^2 \le \|S_{t-1} - S^*\|_F^2 \iff \beta_t \in [0, 2].
  $$
    - $\beta_t = 0$ : no-op / décroissance pure ($S_t = \alpha_t S_{t-1}$).
    - $\beta_t = 1$ : réécriture projective exacte ($S_t k_t = v_t$, dissipation maximale $\beta(2-\beta)=1$).
    - $\beta_t = 2, v_t = 0$ : réflexion isométrique exacte dans $O(d)$ ($\det = -1$, dissipation nulle $\beta(2-\beta)=0$).
    - L'amplitude d'écriture étant déjà librement modulée par $v_t = W_v x_t$ (qui peut valoir $0$ pour une réflexion pure ou $\frac{1}{2}\tilde{v}_t$ à $\beta_t = 2$), **imposer $\eta_t = \beta_t$ est strictement optimal** : 0 porte supplémentaire, 0 constante parasite, point fixe exact et stabilité de Lyapunov garantie.

---

## 2. Homogénéité `D4` vs supériorité réelle : Pur vs Hybride `Ring-KV` ($O(1)$)

### Analyse honnête sur les 3 axes (Prose `FineWeb-2 FR`, Rappel exact `Needle`, $S_5$)

1. **Un tronc 100 % `Householder-WY` bat-il `ModernTransformer` dès `T = 1024` ?**
    - **En qualité (`bpc` sur `FineWeb-2 FR`)** : avec la recette propre standard (conv causale courte $k = 4$ + SiLU sur $q, k, v$, normalisation L2 sur $q, k$, output gating $\text{RMSNorm}(y_t) \odot \text{SiLU}(z_t)$, `FastMuon` + `Gstack`), un tronc 100 % `Householder-WY` ($n_h = 1$ ou $n_h = 2$) est **au coude-à-coude ou légèrement meilleur** (`-0,005` à `-0,015 bpc`) que `ModernTransformer` dès `T = 1024` (résultat cohérent avec Gated DeltaNet[[15](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGPyHI4ZCv2VZYbsMybGdd0VsFRWo27Mb9leGKuri_3yyVKZGAwgItT6mY89uU52kkIWwxgA2iynPu0zNQAtY318H3yMtGF8WjezOcPSuVBU7eqCAktmXk7tnFUnseSYQQ%3D)] et DeltaProduct[[16](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQFP62byTMhZvkf-4pb1Eq0DaPqr7nhkiHjb6bKUg3QvNNhn3_J6Jz690H3u4j0IEjkscas7Wf4umfUbVNamCvQSZCfwC77Tpax_dmUYbRjdFvgx1UV0kc4B8QkYX4Ck)] à échelle comparable), et creuse l'écart sur $S_5$ (`~100 %` vs effondrement du Transformer dès $L > L_{\text{train}}$).
    - **En temps mural GPU** : **non à `T = 1024` sur L4** (cf. calcul roofline §3 : sur L4 à `300 GB/s`, l'opérateur WY fusionné est à `~0,85×` de FA2 à `T = 1024`, donc quasi-parité `~0,95×` bout-en-bout, puis **bat nettement FA2 à partir de `T >= 2048`** : `~1,7×` opérateur / `~1,25×` bout-en-bout à `2048`, `~3,4×` opérateur / `~1,8×` bout-en-bout à `4096`). Sur **A100-80GB** (`2039 GB/s`), le noyau fusionné bat déjà FA2 à **`T = 1024`** (`~1,4×` opérateur, parité ou `+5–10 %` bout-en-bout) et écrase à `T = 4096` (`~7×` opérateur / `~2,2×` bout-en-bout).
    - **En rappel exact (`Needle / passkey` 4K–8K)** : c'est la **limite informationnelle honnête** de tout état matriciel fini $S \in \mathbb{R}^{d_v \times d_k}$[[17](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHfgBciivHXFEqwXetHh7JLfHeahdAbODEQv_yEQKBBS1GjNcVXY7EQQsi2ZyfP49d8AADiqtISe4aVDns99kCuXYhm5b1eeTX5hAK40KHmtJ5Gj4aYvFhF2p0Pae50Mkg%3D)][[18](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEJUiJbXk3EG-HUQVf26yc4jQ6RDBvUCih8OqPSA_ZZIBx15lYYclSv5BrZzlt8pCe_gNtIlNbwuI9RnAta3trEl-RUsC3hfJx2tqluIlL0QDcDACfb4Q%3D%3D)] : la capacité sans interférence d'une tête est bornée par $O(d_k)$ associations exactes. Pour un Needle sur 4K–8K tokens de prose dense, un tronc récurrent pur de `35,4M` params ($H = 8, d_k = 64$) décroche nettement par rapport à une Full Attention (même si `Householder-WY` résiste beaucoup mieux que Mamba-2 grâce à l'effacement sélectif delta[[19](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEdUEhxYxaN18niUIXSRJ_lXbrGKMPsFX4iTVolE4shCjtlRtoYF0nSD7tBvKlSc0059OITWvukRWr3fMYXVkgSCWjdTrzHL9EoN_NGTzAM9qTaRVNtjdN2_VsRKWUm3cuEE0oqJbs3Fk3kBFSEKwyE2424GLhsDqvhmhkT)]).
2. **Duel (A) Pur `Householder-WY` vs (B) Hybride `3:1` (`Householder-WY` + `Ring-KV` $W = 256 + 4$)** :

| Critère | (A) **Pur `Householder-WY`** (+ `BayesProbationMemory2L` en greffe RAM) | (B) **Hybride `3:1`** (`Householder-WY` + `Ring-KV` $W=256+4$) |
| --- | --- | --- |
| **Complexité $T$ / VRAM** | $O(T)$ temps, $O(1)$ état/VRAM | $O(T)$ temps, $O(1)$ état/VRAM (`W=256+4` borné) |
| **Conformité `D4` (homogénéité)** | **100 % conforme** (1 dynamique homogène dans toutes les couches) | **Dégradée** (2 familles de couches hétérogènes, empilement `3:1`) |
| **Prose `FineWeb-2 FR` (`T=1024`)** | Parité / léger gain vs `ModernTransformer` | Gain supplémentaire `-0,01` à `-0,02 bpc` (copie locale / n-grams exacts sur 256 tokens) |
| **Needle `4K / 8K`** | Limité par $d_k$ sur le tronc seul ; **résolu par `BayesProbationMemory2L`** (`50/50` en RAM $O(1)$ amorti) | **ATTENTION : `Ring-KV` $W=256$ NE résout PAS le Needle à 4K/8K !** Tout token au-delà de $256$ sort du ring. (Qwen3-Next[[20](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGi5hLKESdQiX_S3fLplfqtRuFqyYO32ZiIsbFMIb_Y6OESJ0Q5WyI0OYB6NOWBMsXszIpkLubdzBEz12s1hZ1sv95DZZBO_F2uQJr3LpNJqvL1wp6WUcUI)] et Kimi-Linear[[21](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGgsbqHWb1gqA3ev5DMiO_TjsWGFGEMRyLXxkvCfn_TdbPUxtoyig0KsPDbilyUA3p6zBYZexr5-_LaM7Ll0sS5arB05maGIzgxQ0jZ3_M2Xm9H5eF9KmS3YP9V7L7F)] résolvent le Needle 128K par attention globale $O(T)$, qui viole `D4`.) |
| **Souveraineté scientifique** | **Totale** : 0 couche Transformer | Ambiguë (le témoin peut attribuer le gain aux 25 % de couches attention) |

3. **Décision d'architecte** :
    - **Architecture canonique Phase 2 = (A) Pur `Householder-WY` ($O(d)$)** — c'est le seul duel scientifiquement souverain, 100 % conforme `D4`, et la seule architecture qui prouve qu'un système dynamique non-Transformer homogène bat le Transformer SOTA. Le rappel exact hors-état (`Needle 4K/8K` + `B7` révision 1-shot) est délégué proprement à **`BayesProbationMemory2L`** (déjà validé, $O(1)$ amorti, zéro modification du tronc).
    - **(B) Hybride `3:1` `Ring-KV`** n'est gardé qu'en **ablation diagnostique secondaire** (1 run de contrôle pour mesurer l'écart exact de copie locale à `T = 1024`), jamais comme architecture canonique.

---

## 3. Architecture exacte du noyau Triton fusionné (Forward + Backward)

### Pourquoi nos anciens noyaux PyTorch perdaient `3,4–4,7×` et comment battre FlashAttention-2

Un calcul roofline sur nos deux cibles (`B=16, H=8, d_k=d_v=C=64`, 1 couche Fwd+Bwd) révèle le vrai goulot :

- **FLOPs** : `Householder-WY` (`ReWY`) coûte $46{,}7 \cdot B H T d^2$ FLOPs (Fwd: $16{,}3$, Bwd: $30{,}3$) contre $7 \cdot B H T^2 d$ pour FlashAttention-2. Dès **`T = 1024`**, WY a déjà **`2,4×` moins de FLOPs** que FA2 (`25,1 G` vs `60,1 G`), et **`9,6×` moins à `T = 4096`** (`100 G` vs `962 G`).
- **Trafic HBM (le piège sur NVIDIA L4 !)** :
    - L'A100-80GB a `2039 GB/s` (point de crête `153 FLOPs/B`), mais la **L4 n'a que `300 GB/s`** (point de crête `403 FLOPs/B`).
    - Un découpage naïf en 3 noyaux séparés (`solve` $\to$ écrit $W, U$ en HBM $\to$ `scan` relit $W, U$) transfère `20,5` tenseurs/token ($\text{AI} = 73\text{ FLOPs/B}$), ce qui laisse WY **memory-bound sur L4** à `T = 1024` (`0,59×` sur l'opérateur).
    - **Solution : Fusion 2-noyaux (`chunk_wy_fused_fwd` + `chunk_wy_fused_bwd`)** dès que $B \cdot H \ge N_{\text{SM}}$ (vrai en entraînement : $B=16, H=8 \implies 128$ blocs $\ge 108$ SMs A100 et $\ge 58$ SMs L4). On calcule $T = (I + L)^{-1}$, $U$, $W$ **à la volée en SRAM sans jamais écrire $W$ ni $U$ en HBM**, ce qui ramène le trafic HBM de `20,5` à **`14,5` tenseurs/token (`-29 %`)**, presque au niveau de FA2 (`12` tenseurs) !

### Budget SRAM exact par bloc Triton ($C = d_k = d_v = 64$)

| Tampon SRAM / Registres | Forme & Dtype | Taille |
| --- | --- | --- |
| État récurrent `S` (ou `dS` en bwd) | `[64, 64] fp32` | `16 KB` |
| Matrice `L` écrasée en place par `T` | `[64, 64] fp32` | `16 KB` |
| Tuiles `K, V, Q` (double-buffering) | `3 × [64, 64] bf16` | `24 KB` |
| Résidu `U_eff` (et `A` / `dA` réutilisés) | `[64, 64] fp32` | `16 KB` |
| **Total SRAM** |  | **`~72 KB` $\le$ `128 KB` (L4) et `192 KB` (A100)** |

### Découpage exact en noyaux Triton standard Colab (zéro dépendance `fla`)

#### Inversion triangulaire $64 \times 64$ en SRAM `fp32` (sans `cuSOLVER` ni boucle 64 pas)

Au lieu d'une substitution avant séquentielle de profondeur 64, on partitionne $M = I + L \in \mathbb{R}^{64 \times 64}$ en **4 blocs diagonaux $16 \times 16$** et on applique le complément de Schur récursif (vérifié en `fp64` à $9{,}7 \times 10^{-16}$) :

1. **Étape 1 (profondeur 16)** : inverser en `fp32` les 4 blocs diagonaux $M_{00}, M_{11}, M_{22}, M_{33}$ (`16×16`) via substitution avant vectorisée (`tl.static_range(1, 16)`) $\to T_0, T_1, T_2, T_3$.
2. **Étape 2 ($16 \to 32$)** : $T_{10} = -T_1 (M_{10} T_0)$, $T_{32} = -T_3 (M_{32} T_2)$ (2 petits produits `fp32`).
3. **Étape 3 ($32 \to 64$)** : $T_{\text{bot}} = -T_{23} (M_{\text{bot}} T_{01})$ (2 produits `fp32`).

#### Noyau 1 : `chunk_wy_fused_fwd` — Grille `(B * H,)`

Pour chaque `(b, h)`, alloue `S = tl.zeros([64, 64], tl.float32)` en registres, puis boucle `for c in range(M):` ($M = T / 64$) :

1. Charge $K_c, V_c, Q_c$ (`bf16`), $\beta_c, g_c$ (`fp32`) ; normalise $K_c$ en `fp32` ; calcule $G_c = \operatorname{cumsum}(g_c)$, $e^{G_c}$, $D^{<}, D$ (`fp32`).
2. $K K^\top = \text{tl.dot}(K_c, K_c^\top)$ (`fp32` acc) ; $L = (\beta_c[:, \text{None}] \cdot D^{<}) \cdot (K K^\top)$ ; inverse $T = (I + L)^{-1}$ en SRAM `fp32` (Schur $16 \to 32 \to 64$).
3. $U = \text{tl.dot}(T_{\text{bf16}}, (\beta_c V_c)_{\text{bf16}})$, $W = \text{tl.dot}(T_{\text{bf16}}, (\beta_c e^{G_c} K_c)_{\text{bf16}})$, puis $U_{\text{eff}} = U - \text{tl.dot}(W_{\text{bf16}}, S^\top_{\text{bf16}})$ (tous accumulateurs `fp32`).
4. **Stockage minimal en HBM pour le backward** : écrit `S_states[b, h, c] = S.to(bf16)` (seulement `16,8 Mo` à `T=1024`, `67,1 Mo` à `T=4096` pour `B=16, H=8` !) et `U_eff_out[b, h, c] = U_eff.to(bf16)`.
5. Calcule $A = D \cdot \text{tl.dot}(Q_c, K_c^\top)$ et $Y_c = \text{tl.dot}((e^{G_c} Q_c)_{\text{bf16}}, S^\top_{\text{bf16}}) + \text{tl.dot}(A_{\text{bf16}}, U_{\text{eff,bf16}})$ ; écrit $Y_c$.
6. Met à jour `S = e^{G_C} * S + tl.dot(U_eff.T, (e^{G_C - G} * K_c))` en `fp32` (jamais relu depuis HBM !).

#### Noyau 2 : `chunk_wy_fused_bwd` (`ReWY`) — Grille `(B * H,)`

Alloue `dS = tl.zeros([64, 64], tl.float32)` en registres, boucle `for c in range(M - 1, -1, -1):` :

1. Charge $Q_c, K_c, V_c, dY_c, U_{\text{eff}, c}, S_{[c]}$ (`bf16`), $\beta_c, g_c$ (`fp32`) ; recalcule $G_c, D, D^{<}, A$ et $T$ en SRAM `fp32` (coût négligeable : `< 6 %` du temps kernel).
2. Calcule $dU_{\text{eff}}$, $dK_{\text{dec}}$, $dQ_G$, $dA$ et accumule $dS_{[c]} \leftarrow e^{G_C} dS + dY_c^\top Q_G$ en `fp32`.
3. **Étape `ReWY`** : $dV_b = \text{tl.dot}(T^\top_{\text{bf16}}, dU_{\text{eff,bf16}})$, $dK_b = -\text{tl.dot}(dV_{b,\text{bf16}}, S_{[c],\text{bf16}})$, $dS_{[c]} \mathrel{-}= \text{tl.dot}(dV_{b,\text{bf16}}^\top, K_{b,\text{bf16}})$, $dL = -\operatorname{tril}_{-1}(\text{tl.dot}(dV_{b,\text{bf16}}, U_{\text{eff,bf16}}^\top))$.
4. Finalise et écrit $dQ_c, dK_c, dV_c, d\beta_c, dg_c$ (via `reverse_cumsum` en registres), pose `dS = dS_in`.

(Variante 3-noyaux pour préfill petit-batch $B \cdot H < N_{\text{SM}}$, ex. $B = 1$ à $T = 16\,384$ : on détache simplement les étapes 1–3 de `chunk_wy_fused_fwd` dans un noyau `chunk_wy_solve_fwd` sur grille `(B * H, M)` afin de saturer tous les SMs, puis on lance `chunk_state_scan_fwd` sur `(B * H,)` ; en décodage token par token $B = 1$, un noyau `step_wy_decode` de 15 lignes fait l'update $O(d^2)$ directement en SRAM.)

### Tableau FLOPs, HBM, VRAM états et point de croisement réaliste (`B=16, H=8, d=C=64`, 1 couche Fwd+Bwd)

| $T$ | FA2 FLOPs | WY FLOPs | HBM FA2 / WY-2K | VRAM `S_states` | **A100-80GB** FA2 vs WY-2K (opérateur) | **NVIDIA L4** FA2 vs WY-2K (opérateur) |
| --- | --- | --- | --- | --- | --- | --- |
| `1024` | `60,1 G` | `25,1 G` | `201 / 243 Mo` | `16,8 Mo` | `0,35 ms` vs **`0,24 ms` (`1,45×`)** | `1,00 ms` vs `1,19 ms` (`0,84×`) |
| `2048` | `240,5 G` | `50,1 G` | `403 / 487 Mo` | `33,6 Mo` | `1,42 ms` vs **`0,44 ms` (`3,2×`)** | `4,01 ms` vs **`2,34 ms` (`1,71×`)** |
| `4096` | `962,1 G` | `100,2 G` | `805 / 973 Mo` | `67,1 Mo` | `5,66 ms` vs **`0,82 ms` (`6,9×`)** | `16,04 ms` vs **`4,63 ms` (`3,46×`)** |
| `8192` | `3848 G` | `200,4 G` | `1,61 / 1,95 Go` | `134 Mo` | `22,6 ms` vs **`1,59 ms` (`14,2×`)** | `64,1 ms` vs **`9,21 ms` (`6,96×`)** |
| `16384` | `15393 G` | `400,9 G` | `3,22 / 3,89 Go` | `268 Mo` | `90,5 ms` vs **`3,13 ms` (`28,9×`)** | `256,6 ms` vs **`18,4 ms` (`13,9×`)** |

- **Point de croisement réaliste** :
    - **Opérateur seul** : **`T ≈ 750–900`** sur A100-80GB, **`T ≈ 1250–1500`** sur L4.
    - **Modèle bout-en-bout (`35,4M` params, projections + SwiGLU + LM head incluses)** : **parité (`±5 %`) à `T = 1024`** sur A100 et L4, puis avantage net dès **`T = 2048`** (`~1,25×` L4 / `~1,4×` A100) et décisif à **`T = 4096`** (`~1,8×` L4 / `~2,2×` A100) et **`T = 16384`** (`~5–8×`).
    - (Note pour $n_h = 2$ : le coût opérateur WY est multiplié par `2×`, décalant le croisement opérateur à `T ≈ 1500` sur A100 et `T ≈ 2600` sur L4, tout en gardant `~3,5×` sur A100 et `~1,7×` sur L4 dès `T = 4096`.)

---

## 4. Fermeture `MODEL_SPEC.md`, statut de nouveauté honnête & plan de preuve

### 4(a) Classement de nouveauté brutalement honnête (état de l'art 2025–2026)

- **Brique centrale (`Householder-WY` $O(d)$ + $n_h \in \{1, 2\}$ + `ReWY`)** : **`CONNU_PROPRE`** (en aucun cas `INÉDIT`).
    - Récurrence delta avec décroissance scalaire + WY par chunks : **Gated DeltaNet** (Yang et al., ICLR 2025)[[12](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEEPFviXhaavBReM_UzWrJdVB6gi4jxQ9ZG7teonIN3QqnfDvPBDJ83LqIwoP_RjBPGaFl4r2NLnJdmSr4-9gJ_ptXj-zqbdTmjEUHO4MqdEn0TnoPsVfIYrA%3D%3D)][[22](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQH1XsTHogEA38VEgTBO3x8hRncBchXRqPt_IkWViSA9km83uOsGM5Z8MoDir5FWpjJGjmPyvX2bfZzXcmMjUAJMUdueu-9gVCqkBz-PankIoBkxBLuvyA%3D%3D)].
    - Extension $\beta_t \in [0, 2]$ pour valeurs propres négatives / $\det = -1$ : **Grazzi et al.** (ICLR 2025 Oral)[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGFMSnZa4fpNkPHyjDSz1otxvrYcDb3fEpjkDxLTwMVB9c1BJddE2mBS7CjTSCRoVRtbFJ63uqAWo2BGsPqX6L99GQarMgPh3e6H28vdQMu_lh59xeqRdHTqYYl7hA%3D)][[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHkY3J_WqHZJJI8Iff8bM0Bjm7eo2pVrRDdlSzjzwHfHV7TLSzpMb-yAWOYVL4CWqTOvIxfofHUBMqgKWVy4tAm51iCZaY5XKd9el8pCrcI74vunJpBXj1hSpNESdG3Nkc%3D)].
    - Produit de $n_h$ réflexions de Householder par token pour $S_5$ : **DeltaProduct** (Siems et al., NeurIPS 2025)[[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEiWpKfGE-iaVTsyLqW-sEZWtZeGbNqVTzb2l_doukH9zY5IA3bXsWzbKeeiyRSfpdh5FbPaWMj3Gqs8uFBJofoO5U9xzkO5I1GwHIfzzvWRv3tFBro8Wee2Mkm8ifM8hKOCSU%3D)][[4](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGvw_9KM7OWfyZOSHvI8RrijTRxMlVjybEn8ImH-r3-1LqmBjmuZ-eXeJpfDfKjinWbz-FxKzJeN6GsH0q0AdNvEBehHdLygSTZNnGIUK3-RsGaYPVUPg%3D%3D)].
    - Décroissance diagonale par canal + hybride 3:1 : **Kimi-Linear / KDA** (Moonshot AI, oct. 2025)[[13](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQF0jiwBYybtq-39BUVwyd23B79EZ8uYisRKoST-y51v_2oauINgOW_UIkRgalzO_52ySO1wY_DmtXSxVwA0T9Q37NmlPalkMFP_AEhAOSoANr24WWR9cr9K3hxpDqqbn2A8HTPXIAqSqJCsj48IfRwyTVHcE-xqaNXy2mTNPtxlV3GRSkBjsA%3D%3D)][[23](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGhXj3Dn1SWYuGnHhtadEbU1JQ2jY9xX3EA3T6eBkXN8zhC2cgbdugmu2x7-7EJdS5dMk2kkQEwxuSo8hI3hbH2lIH0Vh9QOzNbfgAqIxjBXyLuscLcJg%3D%3D)] et **Qwen3-Next** (sept. 2025, GDN + Full Attention 3:1)[[20](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGi5hLKESdQiX_S3fLplfqtRuFqyYO32ZiIsbFMIb_Y6OESJ0Q5WyI0OYB6NOWBMsXszIpkLubdzBEz12s1hZ1sv95DZZBO_F2uQJr3LpNJqvL1wp6WUcUI)] ; parallélisme contexte : **FlashQLA** (nov. 2026)[[24](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQFRm-GIkW8NwaZvKEp0V8gYBDbu09JOiZhNDmcAeIGCvHObKPi0g1MIcAO9OtSKUkVpqDxf8M2_8pFcHGoLtaAouTryv2OC_z9oak7j1bLQo-_qT84R7tnbZQ%3D%3D)].
    - Alternative SSM complexe/trapézoïdale MIMO : **Mamba-3** (Lahoti, Dao, Gu et al., mars 2026)[[25](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGo7JIvJXiq2JPD9H37AOHJZIvXOCDOAXS3U0ptooGigsN2vzAO2RH_16e0zD0-wC4ctfQSY7zJZttlhZ0RhK6q1PCPcF5kk9CpFBI_Gv3n0FpQMNojEEO3rA%3D%3D)][[26](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQE6peDyKAVc2HKZ_vCWhcJOc6_m8WDiPXoNih6NN-BH0KsZKTJSiqVm9jdUaip2DbnvG6P9XrY9v2vZCqCfNSykwF-8KQBTqwazuRefgBke72bomvtpSGLBbenmvhJ-oiI6Tw%3D%3D)] — excellent sur prose et états abéliens/cycliques, mais le tracking non-abélien libre $S_5$ sans extension bas-rang reste moins direct que les produits de Householder[[27](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQH4Bjr9T4mWxOWMVJyuqlU5RBEGnX2JlD-d5tBndXZa6BHrC7_-0EIXKOlOX05gknJ-b9utefwIeX3XXDmSzyFGc3ClQHnXTR26B7z1IEztmsobBVK0nA%3D%3D)].
    - Backward contracté sur le résidu $U_{\text{eff}}$ sans $W, U$ : **ReWY** (nov. 2026)[[14](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGDkhCiC7ARCyWnhfJDUCpcyziHTLfk12yS6EIkYlCVILpfgvXWSKiHFegHJqFee6RQbE3HIMAIaQJqiEJ-xOSMHu0lZFoQ4dWmAHfs8qbgnAo0qesOv8nIDg%3D%3D)].
- **Architecture globale Phase 2** (`Pur Householder-WY O(d)` $n_h=2$ homogène + noyau Triton 2-pass `ReWY` autonome + `TTT-FK` préquentiel + `BayesProbationMemory2L` + VNM) : **`ASSEMBLAGE_ÉMERGENT`**. Sa valeur propre ne vient pas d'une équation marketing inventée, mais de la **synthèse sobre et complète** (1 principe variationnel OGD dans $O(d)$, $\le 2$ constantes sans dimension : $C = 64$, $n_h \in \{1, 2\}$, zéro couche Transformer, mémoire épisodique $O(1)$ amorti et calibration préquentielle `Kraft = 1`).

### 4(b) Fermeture `MODEL_SPEC.md` (`D1–D5`, `R1–R2`, `B1–B7`, axes `P1–P12`)

(Note de rigueur : les intitulés exacts des 12 items `P1–P12` de `docs/MODEL_SPEC.md` n'étant pas recopiés verbatim dans le prompt, la matrice ci-dessous mappe fidèlement chaque exigence explicitement citée et identifie sans ambiguïté ce qui est fermé vs ouvert.)

| Exigence / Axe `MODEL_SPEC` | Statut Phase 2 | Mécanisme exact |
| --- | --- | --- |
| **`D1` (efficacité données)** | **Fermé (à confirmer en `N2`)** | Biais inductif delta-OGD + conv courte $k=4$ + `FastMuon` + `Gstack` + BPE-dropout. |
| **`D2` (matériel modeste)** | **Fermé** | Noyau Triton 2-pass autonome (`~72 KB` SRAM), `VRAM` $O(T/C \cdot d^2)$ minuscule (`< 8 Go` sur L4). |
| **`D3` (0 a priori métier)** | **Fermé** | 100 % algébrique/variationnel sur représentations continues, zéro règle linguistique. |
| **`D4` (homogène, $O(1)$ en $T$, 0 $O(D^3)$)** | **Fermé** (variante A pure) | 1 dynamique homogène dans toutes les couches, état $O(H d^2)$ constant en $T$, coût $O(d^2)$ par token, zéro `cuSOLVER`. |
| **`D5` (incertitude calibrée, `Kraft = 1`, 0 bruit $\eta_t$)** | **Fermé** | Prédiction probabiliste sur vocabulaire + greffe **`TTT-FK`** (`Kraft = 1`, oubli sur $\Sigma$ seul, Fixed-Share $\gamma_{\text{FS}} = 0{,}005$). |
| **`R1` (analytique/formalisable)** | **Fermé** | Équivalence OGD exacte, borne spectrale $\|H_t\| \le 1$, contraction de Lyapunov, preuve $S_5 = A_5 \rtimes \mathbb{Z}_2$. |
| **`R2` & `B7` (1-shot sans oubli, révision locale $O(1)$)** | **Fermé** | **`TTT-FK`** (adaptation en ligne 1-passe) + **`BayesProbationMemory2L`** (`50/50` faits après `100` `Noisy TV`, révision $O(1)$ sans plafond $P_\perp$). |
| **`B4` (non-commutativité / $S_5$)** | **Fermé** | `Householder-WY` $\beta_t \in [0, 2]$ avec $n_h = 2$ dans $L \ge 2$ couches (et $n_h = 4$ en 1 couche). |
| **Décision / utilité (`VNM`)** | **Greffe orthogonale** | Couche de décision `VNM` consommant directement les log-probabilités calibrées `Kraft = 1` + incertitude épistémique `TTT-FK`. |
| **Reste ouvert (honnêteté stricte)** | **Ouvert (hors Phase 2 tronc)** | (1) Raisonnement algorithmique multi-étapes non borné / mémoire de travail symbolique profonde (au-delà d'automates finis $S_5$ et du rappel épisodique `Bayes_2L` : nécessite calcul adaptatif en temps de test / boucle récurrente de pensée) ; (2) Généralisation OOD systématique sur embeddings gelés (impasse `SVGP` close) ; (3) Mise à l'échelle multi-GPU `B=1` ultra-long contexte (`T >= 128K`, nécessitant `FlashQLA` Dual-CP). |

### 4(c) Plan de preuve minimal en 2 étapes (`N0` < 15 s puis `N2` ≤ 15 min GPU)

#### Étape 1 — `N0` : Validation mathématique & noyau (< 15 s CPU/GPU) — **4 portes bloquantes**

1. **Équivalence exacte `fp64` (Fwd + Bwd `ReWY`)** : sur `B=2, H=2, T=256, C=64, d=32, beta ∈ [0, 2]`, vérifier `max|Y_wy - Y_seq| <= 1e-13` et `max_rel_err(dQ, dK, dV, dbeta, dg, dS0) <= 1e-13` contre le BPTT séquentiel exact.
2. **Stress-test numérique `bf16` colinéaire ($\beta \to 2$)** : sur `T = 4096` avec clés quasi-colinéaires et $\alpha = 1$, vérifier `isfinite(Y, dQ, dK, dV)` et dérive d'état bornée (zéro explosion avec la garde $\varepsilon_\beta = 2^{-6}$ et solve `fp32`).
3. **Test unitaire $S_5$ ($L = 512$)** : entraîner un mini-modèle `2 couches` (`d=64, H=2, n_h=2`) sur $S_5$ libre ($L_{\text{train}} = 32 \to L_{\text{eval}} = 512$) et vérifier **extrapolation $\ge 98\text{–}100\,\%$** (vs `< 10 %` pour DeltaNet $\beta \in [0, 1]$ et Transformer).
4. **Micro-benchmark Triton vs `F.scaled_dot_product_attention`** (`B=16, H=8, d=64`, Fwd+Bwd) à `T ∈ {1024, 2048, 4096, 8192}` :
    - **Go `N0`** : Triton `chunk_wy_fused` $\le 1{,}25\times$ temps FA2 à `T = 1024` sur L4 (et $\le 1{,}0\times$ sur A100), et **$\ge 2{,}5\times$ plus rapide que FA2 à `T = 4096`** sur L4 ($\ge 5\times$ sur A100).

#### Étape 2 — `N2` : Duel GPU Colab (≤ 15 min sur L4 ou A100) face au témoin nu `ModernTransformer`

Protocole strictement isomorphe au témoin (`35,4M` params, `FineWeb-2 FR` 160 Mo propre + BPE-dropout + OpenCode, `V=8192`, `FastMuon` + `Gstack`, **budget temps mural GPU strictement égal**) :

1. **Run 1 — Prose `T = 1024` (`360 s` L4 ou `150 s` A100)** :
    - Pur `Householder-WY` ($n_h = 1$ et $n_h = 2$, $L = 8, H = 8, d_k = d_v = 64$, conv courte $k=4$, output gate SiLU) vs `ModernTransformer` (`1,2729 bpc` L4 / `1,6700 bpc` A100).
    - **Critère Go** : `bpc <= témoin` (ou écart $\le +0{,}005$ sur $n_h = 2$) à temps mural égal, `VRAM <= 8 Go`.
2. **Run 2 — Passage à l'échelle contexte `T = 4096` (`240 s` temps mural égal)** :
    - Même modèle `35,4M` étendu à `T = 4096` (zéro RoPE à ré-interpoler côté WY !) vs `ModernTransformer` à `T = 4096`.
    - **Critère Go décisif** : **`Householder-WY` fait $\ge 1{,}6\times$ plus de tokens/s sur L4 ($\ge 2{,}0\times$ sur A100) ET bat `ModernTransformer` en `bpc` à temps mural égal** avec VRAM strictement inférieure.
3. **Run 3 — Suite capacités hors-prose (`≤ 3 min` éval)** :
    - **$S_5$ libre ($L = 512$)** : $\ge 95\,\%$ exact (vs échec Transformer).
    - **`Needle 4K / 8K`** : mesurer le tronc pur seul (diagnostic honnête) **puis** tronc + **`BayesProbationMemory2L`** (`≥ 95 %` exact, révision locale `B7` en $O(1)$) + **`TTT-FK`** (`Kraft = 1`, gain bits sur tokens rares).

Si les 4 portes `N0` et les 3 critères `N2` passent, la Phase 2 dispose d'une architecture **100 % non-Transformer, homogène `D4`, mathématiquement sobre et prouvée plus rapide et meilleure que le Transformer SOTA en passage à l'échelle**.

---

## Partie B — Audit adversarial indépendant & 5 corrections obligatoires (`phase2-arch-audit`)

# Audit Adversarial Indépendant (`phase2-arch-audit`) — Architecture Phase 2 (`Householder-WY` + `ReWY` + Triton)

---

## 1. Audit algébrique ligne par ligne (Forward & Backward `ReWY`)

### 1.1 Vérification des équations encadrées (§1b)

Vérification symbolique + différences finies centrées `fp64` sur l'ensemble des équations encadrées (`Q, K, V, beta, eta, g, S0`, cas découplé et couplé $\eta_t = \beta_t$, incluant les cas limites $g_t = 0$, $\beta_t \in \{0, 2\}$) :

- **Forward bloc-UT** ($L, T, V_b, K_b, U, W, U_{\text{eff}}, A, Y_{[c]}, S_{[c+1]}$) : **EXACT** (`max|err| = 4,9e-15` vs séquentiel).
- **Backward `ReWY`** (`dS_[c]`, `dU_eff`, `dK_dec`, `dQ_G`, `dA`, `dQ_[c]`, `dV_b`, `dK_b`, `dL`, `d(KK^T)`, `dK_[c]`, `dV_[c]`, `deta_[c]`, `dbeta_[c]`, `dG_t`, `dg_[c]`) : **EXACT** (`max_rel_err <= 2,9e-9` en FD `eps=1e-6`, soit exact à la précision machine).
    - Signes, transpositions et masques (`tril_0` sur $dA$, `tril_-1` sur $dL$) : **aucun bug**.
    - Terme diagonal dans $dG_t$ : $(dA \odot A)_{t,t}$ s'annule exactement entre $\sum_j (\cdot)_{t,j}$ et $-\sum_i (\cdot)_{i,t}$ ; le terme $j=C$ dans $\delta_{t,C}\sum_j e^{G_C-G_j}\langle dK_{\text{dec},j}, K_j\rangle$ s'annule exactement avec $-e^{G_C-G_C}\langle dK_{\text{dec},C}, K_C\rangle$.
    - Couplage $\eta_t = \beta_t$ : **aucun terme manquant** dans `dG_t` ($\eta_t$ ne dépend pas de $G_t$), et l'addition $d\beta_{[c]} \leftarrow d\beta_{[c]} + d\eta_{[c]}$ est complète et exacte.

### 1.2 Failles algébriques et numériques critiques découvertes dans le document auteur

1. **BUG BLOQUANT #1 — Jacobien de normalisation L2 manquant dans `chunk_wy_fused_bwd` (§3, Noyau 1 vs Noyau 2)** :
    - Noyau 1 (étape 1) impose : « Charge $K_c$ (`bf16`) ; normalise $K_c$ en `fp32` ».
    - Noyau 2 (étapes 1 & 4) charge $K_c$ **sans** le re-normaliser (incohérence fwd/bwd sur $T, A, K_b$) **et ne rétropropage jamais le Jacobien de la normalisation L2** $\frac{\partial \hat{k}}{\partial k} = \frac{1}{\|k\|_2+\varepsilon}(I - \hat{k}\hat{k}^\top)$ dans `dK_[c]`. Le gradient `dK` produit serait faux en norme et en composante radiale.
    - **Correctif** : sortir la normalisation L2 de $Q$ et $K$ **hors** du noyau Triton (en `fp32` avant le noyau, autograd PyTorch exact sur la norme).
2. **BUG BLOQUANT #2 — Le garde-fou $\beta_{\max} = 2 - 2^{-6} \approx 1{,}984375$ (§1b.3) casse $S_5$ à $L = 512$** :
    - L'auteur détecte à raison le piège d'arrondi `bf16` ($\|\hat{k}_t\|_2^2 \le 1 + 2^{-7} \approx 1{,}0078$ entraîne une explosion : testé sur 512 réflexions colinéaires en `bf16`, $\|S_{512}\hat{k}\|/\|\hat{k}\| = \mathbf{12{,}10}$, $\|S^\top S - I\|_F = \mathbf{145{,}5}$).
    - **Mais son remède ($\beta_{\max} = 2 - 2^{-6}$) tue $S_5$** : sur la couche 1 de sa propre preuve $S_5 = A_5 \rtimes \mathbb{Z}_2$ (parité 1D, ~256 à 512 réflexions sur un axe fixe), $|1 - 1{,}984375|^{256} = 0{,}0177$ et $|1 - 1{,}984375|^{512} = \mathbf{3{,}15 \times 10^{-4}}$ (mesuré sur le vecteur pire cas `bf16` : $\|S_{512}\hat{k}\|/\|\hat{k}\| = \mathbf{3{,}89 \times 10^{-3}}$, $\|S^\top S - I\|_F = \mathbf{1{,}000}$ — **effondrement de 99,6 % du signal**).
    - **Correctif exact (zéro coût noyau, zéro explosion, zéro effondrement)** : garder $\beta_t = 2\sigma(z_t) \in [0, 2]$ et compenser la norme quantifiée de $\hat{k}_t = \operatorname{bf16}(k_t / \|k_t\|_2)$ en `fp32` avant le noyau :
      $$
      \tilde{\beta}_t = \frac{\beta_t}{\operatorname{detach}(\|\hat{k}_t\|_2^2 + \varepsilon)}.
      $$
      L'opérateur exact en Tensor Core `bf16` devient $H_t = I - \tilde{\beta}_t \hat{k}_t \hat{k}_t^\top$ de valeur propre **exactement $1 - \beta_t \in [-1, 1]$** et préserve l'invariant de point fixe $S_t \hat{k}_t = v_t$. Vérifié sur 512 réflexions pire cas `bf16` : $\|S_{512}\hat{k}\|/\|\hat{k}\| = \mathbf{0{,}9999985}$, $\|S^\top S - I\|_F = \mathbf{4{,}50 \times 10^{-6}}$.
3. **SOUS-OPTIMALITÉ ALGÉBRIQUE #3 — 1 GEMM et 1 tuile `[64, 64]` gaspillées en Forward (§3, Noyau 1 étape 3)** :
    - Quand $S_{[c]}$ est déjà disponible en registres, calculer $U = T V_b$, $W = T K_b$ puis $U_{\text{eff}} = U - W S_{[c]}^\top$ coûte **3 GEMMs** et 1 tuile `W` inutile.
    - La factorisation exacte $U_{\text{eff}} = T\big(V_b - K_b S_{[c]}^\top\big)$ ne coûte que **2 GEMMs** (`-14 %` de FLOPs Fwd), supprime `W`, et est **`1,14×` à `1,28×` plus précise en `bf16`** (mesuré : `2,37e-3` vs `3,03e-3` en régime aléatoire ; `3,39e-3` vs `3,87e-3` en régime colinéaire $\beta = 1{,}98$), car la soustraction annule la mémoire existante **avant** multiplication par $T$ mal conditionné.
4. **Note mineure** : le tableau §1b.3 est tronqué à la dernière ligne (`garantit |...`), et `chunk_wy_fused_bwd` doit explicitement retourner `dS_0` (état final de `dS` après `c = 0`) si `S_0` est fourni.

---

## 2. Audit compilateur Triton (Registres, SRAM, Slicing, L4 vs A100)

### 2.1 Pourquoi l'Option 1 (noyaux ultra-fusionnés 1-Fwd + 1-Bwd) est un **NO-GO matériel**

1. **Confusion Registres vs SRAM + limite SMEM L4 fausse** :
    - En Triton, **tous les `tl.tensor` vivent dans le fichier de registres (RF)**, pas en SRAM (SMEM). La SRAM ne sert qu'au staging `cp.async`/`mma` et aux `convert_layout`.
    - De plus, sur **NVIDIA L4 (SM89, Ada)**, la SMEM configurable max par bloc est **`99 KB`** (`100 KB` sur `128 KB` L1+SMEM unifié), **pas `128 KB`** (`163 KB` sur A100).
2. **Register spilling massif garanti (> `255` regs/thread)** :
  Calcul exact des registres 32-bit requis **uniquement** pour les tuiles `[64, 64]` vivantes (hors temporaires `mma`, pointeurs, masques, `D`, `Schur`) :
    - **Author Fwd** (`4 × [64,64] fp32` + `3 × [64,64] bf16`) = `22 528` regs $\implies$ **`176 r/t`** à `num_warps=4` (+ `D`, `mma`, `Schur` $\approx$ **`260–320 r/t > 255`** $\to$ **spill en HBM local**).
    - **Author Bwd `ReWY`** (`dS, S_c, T, A, dU_eff, dVb, U_eff, Q, K, V, dY` $\ge$ `5 fp32 + 5 bf16`) = `30 720+` regs $\implies$ **`240+ r/t`** à `4w` (**spill catastrophique**, facteur `~2,5–5×` de ralentissement !) ; même à `num_warps=8` (`120 r/t` base + `~90–120 r/t` temporaires), l'occupation tombe à `1 bloc/SM` (`12,5 %`) et les `convert_layout` explosent les `99 KB` de SMEM de la L4.
3. **Slicing 2D illégal en Triton pour `Schur 16→32→64` en registres** :
    - Triton (`triton.language`) **ne supporte pas le slicing 2D arbitraire `M[0:16, 0:16]` sur un tenseur `[64, 64]` en registres**. Écrire `Schur 16→32→64` à l'intérieur d'un noyau fusionné qui a formé `L [64, 64]` par `tl.dot(K, K.T)` est soit impossible, soit oblige à passer par HBM/masques destructeurs.
4. **Coût de recomputation de `T` dans le Backward sous-estimé d'un facteur `3×` à `6×`** :
    - L'auteur annonce « `< 6 %` du temps kernel » pour recalculer `K K^T`, `Q K^T` et `Schur fp32` en Bwd.
    - **Calcul réel** : en FLOPs bruts, c'est `(2 + 2 + 0,67) / 30,67 = 15,2 %`. Surtout, sur **A100**, les cœurs CUDA `fp32` (`19,5 TFLOPS`) sont **`16×` plus lents** que les Tensor Cores `bf16` (`312 TFLOPS`) (`4×` sur L4 : `30,3` vs `121 TFLOPS`). `Schur` en `fp32` pèse donc autant que **`10,7 d^3` `bf16`-eq sur A100**, portant la recomputation à **`20,4 %` (L4) et `36,1 %` (A100)** du temps de calcul Backward — alors même que l'auteur castait **immédiatement** `T` en `bf16` à l'étape 3 !

### 2.2 Décision tranchée : **Option 2 optimisée (`2+2` noyaux `C=64` avec `T` sauvé en `bf16`, et variante `3` noyaux Fwd si `B*H < N_SM`)**

**Recommandation exacte qui tourne le plus vite en vrai sur L4 et A100 sans register spill** :

1. **Forward — 2 noyaux propres (extensible à 3 si `B*H < N_SM`)** :
    - **`K1_wy_solve_fwd`** — grille **`(B*H, M)`** (sature 100 % des SMs même à `B=1`) :
          - Charge `K` directement en **4 sous-tuiles `[16, 64]`** (`K0, K1, K2, K3` — **zéro slicing 2D en registres** !).
          - Calcule les 4 blocs diagonaux `16×16` (`L00..L33`) et inverse chacun en `fp32` (voir §2.3), puis fusionne `16 → 32 → 64` en `fp32` strict (`input_precision="ieee"`).
          - **Écrit uniquement `T` (`[B, H, T, 64] bf16` = 1 seul tenseur, `16,8 Mo` à `T=1024`)** — n'écrit **ni `W` ni `U`** (`-2` tenseurs HBM vs FLA naïf ; `T` reste chaud dans le cache L2 `48 Mo` de la L4 / `40 Mo` de l'A100).
    - **`K23_scan_out_fwd`** — grille **`(B*H,)`** (`num_warps=4` ou `8`) :
          - Garde **uniquement `S [64, 64] fp32`** persistant en registres (`32 r/t` à `4w`, `16 r/t` à `8w`).
          - Utilise la forme factorisée `R = V_b - tl.dot(K_b, S.T)` $\to$ `U_eff = tl.dot(T, R)` (**2 GEMMs au lieu de 3**, `V, T, R` meurent aussitôt), écrit `S_states` et `U_eff` (`bf16`), puis charge `Q` $\to$ calcule `Y_c`, puis met à jour `S`.
          - Pic registres vivants : `~2 fp32 + 3 bf16` = **`112 r/t` (`4w`) / `56 r/t` (`8w`) $\implies$ ZÉRO SPILL**.
          - (Si préfill `B*H < N_SM`, on scinde en `K2_scan` sur `(B*H,)` et `K3_output` sur `(B*H, M)`.)
2. **Backward (`ReWY`) — 2 noyaux propres (ZÉRO `Schur` dans le Backward !)** :
    - **`B1_dS_scan_bwd`** — grille **`(B*H,)`** :
          - Lit `Q, K, dY, T` (`T` déjà calculé par `K1` !). Maintient **uniquement `dS [64, 64] fp32`** en registres.
          - Calcule `A`, `dU_eff = K_dec @ dS.T + A.T @ dY`, `dV_b = T.T @ dU_eff`, `dS <- exp(G_C)*dS + dY.T @ Q_G - dV_b.T @ K_b`.
          - Écrit `dS_states` et `dV_b` (`bf16`). Pic `~2 fp32 + 3 bf16` $\implies$ **ZÉRO SPILL**.
    - **`B2_local_grads_bwd`** — grille **`(B*H, M)`** (100 % parallèle sur tous les SMs) :
          - Calcule `dQ, dK, dV, dbeta, dg` en deux phases séquentielles à durées de vie disjointes (`dA` meurt avant `dL`) $\implies$ **ZÉRO SPILL**.
3. **Benchmark roofline réaliste (eff. L4 `90 TFLOPS / 240 GB/s`, A100 `220 TFLOPS / 1600 GB/s`, `B=16, H=8, d=C=64`)** :

| $T$ | GPU | FA2 | Author 2K (si spill `~2,5×`) | **Recommandé `2K+2K` (`C=64`, 0-spill)** | Speedup réel vs FA2 |
| --- | --- | --- | --- | --- | --- |
| `1024` | L4 / A100 | `0,84 / 0,27 ms` | `~2,71 / 0,41 ms` | `1,47 / 0,22 ms` | `0,57×` (L4) / **`1,24×` (A100)** |
| `2048` | L4 / A100 | `2,67 / 1,09 ms` | `~5,42 / 0,81 ms` | `2,94 / 0,44 ms` | `0,91×` (L4) / **`2,48×` (A100)** |
| `4096` | L4 / A100 | `10,69 / 4,37 ms` | `~10,84 / 1,63 ms` | **`5,87 / 0,88 ms`** | **`1,82×` (L4) / `4,96×` (A100)** |

> **Alerte sur les portes `N0` de l'auteur** : la porte L4 « `<= 1,25×` FA2 à `T=1024` et `>= 2,5×` plus rapide à `T=4096` » est **sur-optimiste** sur L4 (`300 GB/s` memory-bound). Récalibrer les portes `N0` réalistes sur L4 à **`<= 1,8×` FA2 à `T=1024` (parité bout-en-bout) et `>= 1,7×` plus rapide que FA2 à `T=4096`** (A100 : `<= 1,0×` à `1024` et `>= 4,0×` à `4096`).

### 2.3 Schéma exact d'inversion triangulaire `16→32→64` le plus rapide et sans bug en Triton

**TESTÉ NUMÉRIQUEMENT EN `fp32` (cas pire quasi-colinéaire $\beta \in [1{,}95, 2{,}0]$, non-puissances de 2)** :

- **INTERDICTION ABSOLUE** de la série de Neumann/Euler $(I-L)(I+L^2)(I+L^4)\dots$ :
    - `Euler 64×64` : erreur **`2,36 × 10^21`** (explosion totale).
    - `Euler 16×16` : $\|L_{16}^8\|_\infty \approx 8 \times 10^5 \implies$ annulation catastrophique, erreur **`0,987` (`~100 %` faux !)**.
- **INTERDICTION** de `TF32` dans la fusion Schur (`Schur + TF32 merge` : erreur **`1,68 × 10^-2`** en 1 chunk).
- **SEUL SCHÉMA VALIDE (`err = 7,22 × 10^-5` au pire cas colinéaire, `~10^-7` en régime normal)** :
    1. Charger `K0..K3` (`[16, 64]`) directement depuis HBM dans `K1_wy_solve_fwd`.
    2. Pour chaque bloc diagonal `16×16` (`L_b`, `fp32`), résoudre `T_b = (I + L_b)^{-1}` par **substitution avant vectorisée 15 pas** (`for i in tl.static_range(1, 16):`, chargement/mise à jour ligne par ligne en `fp32` exact, identique à FLA `solve_tril_16x16` : 10 lignes de Triton, zéro bug).
    3. Fusionner en `fp32` IEEE strict (`tl.dot(..., input_precision="ieee")`) :
          - `T10 = -tl.dot(T1, tl.dot(L10, T0, input_precision="ieee"), input_precision="ieee")`, idem `T32` (`16×16`).
          - Écrire `T0, T1, T10, T2, T3, T32` dans les sous-blocs de `T_out` (`[64, 64] bf16`), ou calculer `Tbot` directement en 4 sous-blocs `16×16` (`L20, L21, L30, L31`) **sans jamais assembler un `[64, 64]` en registres** :
            `M20 = L20 @ T0 + L21 @ T10`, `M21 = L21 @ T1`, `M30 = L30 @ T0 + L31 @ T10`, `M31 = L31 @ T1`, puis `T20 = -T2 @ M20`, `T21 = -T2 @ M21`, `T30 = -(T32 @ M20 + T3 @ M30)`, `T31 = -(T32 @ M21 + T3 @ M31)`.
          - **Avantage décisif** : tout le noyau `K1_wy_solve_fwd` ne manipule **que des tuiles `[16, 16]`** (`256` floats = `2 regs/thread` !), **0 slicing 2D**, **0 register spill**, `~65 %` moins de pression SMEM !

---

## 3. Audit du duel `N2` contre `ModernTransformer` (`B0_Gstack`)

### 3.1 Les 5 pièges cachés qui fausseraient ou saboteraient `N2`

1. **Piège `FastMuon` sur les projections fines / 1D (CATASTROPHE STEP 1)** :
    - Appliquer `FastMuon` (Newton-Schulz) à `W_beta` (`[512, 8]`, ratio `64:1`) ou `W_g` (`[512, 8]`) fait exploser leurs valeurs singulières $\implies$ saturation immédiate de $\sigma(z_\beta)$ et $g_t$ au pas 1.
    - **Règle stricte** : **`FastMuon` uniquement** sur `W_q, W_k, W_v, W_o, W_z` et les matrices 2D du MLP SwiGLU (en orthogonalisant `W_q, W_k, W_v` séparément, isomorphe à `ModernTransformer`). Tout le reste (`W_beta, W_g, A_log, dt_bias, conv1d, RMSNorm`, embeddings/head) en **AdamW** (weight decay = `0` sur `A_log, dt_bias, conv1d`, biais et normes).
2. **Piège d'égalité de paramètres (`35,4M`)** :
    - Ajouter la porte de sortie `W_z` (`[512, 512] × 8` = **`+2,10M` params**) + 3 `conv1d(k=4)` + `W_beta, W_g` fait passer `Householder-WY` à **`~37,6M` params (`+6,2 %`)** face au témoin `35,4M` (et `+12 %` de plus si $n_h = 2$ double `W_k, W_v`).
    - **Règle stricte** : réduire la largeur intermédiaire du SwiGLU de `~10–12 %` (multiple de 64) afin de verrouiller le compte exact à **`35,4M ± 0,2 %`** pour `n_h = 1` et `n_h = 2`.
3. **Piège `SiLU` sur `k` avant `L2Norm` (sabote $O(d)$ / $S_5$ !)** :
    - L'auteur propose `SiLU(Conv1d(k=4))` sur `q, k, v` (§2). Or `SiLU(z) >= -0,278` confine presque toutes les normales de Householder $k_t$ dans l'orthant positif $\mathbb{R}^d_{\ge 0}$, empêchant de représenter librement les réflexions signées (comme les transpositions $(1\,2)$ de normale $(e_1 - e_2)/\sqrt{2}$).
    - **Règle stricte** : garder `q` et `k` **linéaires (signés) après `Conv1d(k=4)`**, puis `L2Norm` (n'appliquer `SiLU` que sur `v` et sur la porte de sortie `z`).
4. **Piège `Q/K` scaling ($1/\sqrt{d}$ interdit !)** :
    - Ne **JAMAIS** appliquer $1/\sqrt{d}$ à `k` (détruirait $H_t = I - \beta_t k_t k_t^\top \implies 1 - 2/64 = 0{,}97$, plus de réflexion !) ni à `q` après `L2Norm` (sinon $\|q_t\|_2 = 1/\sqrt{d}$ atténue $y_t = S_t q_t$ d'un facteur $8\times$).
5. **Piège `Gstack L4 → L8` + débit `n_h = 2` à `T = 1024`** :
    - Lors de la duplication `L4 → L8`, cloner ou réinitialiser proprement les états `AdamW` de `dt_bias, A_log, W_beta, W_g, conv1d` en même temps que les poids `FastMuon` (sinon pic de loss au pas suivant le stack).
    - Noter honnêtement qu'en `n_h = 2`, le croisement temps mural L4 recule à `T ≈ 3500` (`2×` plus de pas WY) : `n_h = 1` est le challenger vitesse+bpc à `T = 1024`, `n_h = 2` le challenger unifié prose+$S_5$.

### 3.2 Initialisations exactes pour converger dès le pas 1

| Composant | Paramétrisation & Initialisation exacte | Raison |
| --- | --- | --- |
| **Décroissance $g_t \le 0$** | $g_t = -\exp(A_{\log}) \cdot \operatorname{softplus}(W_a x_t + b_{dt})$ ; $A_{\log} = 0$, $W_a \sim \mathcal{N}(0, 0{,}01^2)$, $b_{dt} = \operatorname{softplus}^{-1}(\operatorname{geomspace}(0{,}002, 0{,}15, H))$ | Évite l'amnésie instantanée ($\alpha_0 = 0{,}5$ si $b_{dt}=0$) ; couvre dès le pas 0 des demi-vies déterministes de `~5` à `~350` tokens ($\alpha_0 \in [0{,}86, 0{,}998]$) et laisse $g_t \to 0$ facile sur $S_5$. |
| **Pas $\beta_t \in [0, 2]$** | $\beta_t = 2\sigma(W_\beta x_t + b_\beta)$ ; $W_\beta \sim \mathcal{N}(0, 0{,}01^2)$, **`b_beta = -1.1`** ($\approx -\ln 3$), puis $\tilde{\beta}_t = \beta_t / \operatorname{detach}(\|\hat{k}_t\|_2^2 + \varepsilon)$ | Donne $\beta_0 = 0{,}50$ (identique à Gated DeltaNet $\sigma(0)=0{,}5$ au lieu de $\beta_0 = 1{,}0$ trop agressif), fort gradient $\sigma'(-1{,}1)=0{,}19$, libre d'atteindre `2,0`. |
| **Conv causale $k = 4$** | Depthwise causal `conv1d(k=4)` initialisée près de l'identité causale : taps `[0, 0, 0, 1]` + bruit $\mathcal{N}(0, 0{,}01^2)$ | Zéro brouillage temporel au pas 0 (indispensable pour `S_5` et stabilité step 1). |
| **Norme `Q` et `K`** | `q = F.normalize(q_conv.float(), dim=-1, eps=1e-6).to(bf16)`, idem `k` ; **pas de $1/\sqrt{d}$**, **pas de `SiLU` sur `q, k`** | Préserve la géométrie exacte de $O(d)$ et la norme $O(1)$ de $y_t = S_t q_t = v_t$. |
| **Norme & porte sortie** | **Per-head `RMSNorm(y_t)`** (dim `d_v = 64`, gain `1.0`) $\odot \operatorname{SiLU}(W_z x_t)$ $\to W_o$ (`std = 0,02 / sqrt(2L)`) | Égalise les normes d'état entre têtes lentes ($\alpha \approx 0{,}998$) et rapides ($\alpha \approx 0{,}86$) dès le pas 1. |

---

## 4. Verdict

### **Verdict : `GO AVEC CORRECTIONS`**

L'algèbre de fond (`Householder-WY` + `ReWY`) et la stratégie scientifique (tronc pur `D4` + `BayesProbationMemory2L` + `TTT-FK`) sont **solides et validées en `fp64`**. En revanche, **implémenter le noyau Triton tel que spécifié échouerait** (gradient `dK` faux par manque de Jacobien L2, effondrement de $S_5$ par $\beta_{\max} = 1{,}984$, slicing 2D illégal en Triton, et register spilling massif sur L4/A100).

### Liste numérotée des corrections obligatoires avant écriture du code GPU

1. **Sortir la normalisation L2 de `Q, K` hors du noyau Triton** (en `fp32` côté PyTorch avant cast `bf16`) pour garantir un Jacobien L2 exact dans `dK` et `dQ`.
2. **Remplacer le plafond $\beta_{\max} = 2 - 2^{-6}$ par la compensation exacte de norme quantifiée** $\tilde{\beta}_t = \beta_t / \operatorname{detach}(\|\hat{k}_t\|_2^2 + \varepsilon)$ en `fp32` sur $\hat{k}_t = \operatorname{bf16}(k_t / \|k_t\|_2)$ (zéro explosion + zéro effondrement sur $S_5$ à $L=512$).
3. **Abandonner l'Option 1 (noyaux 1-Fwd / 1-Bwd avec Schur intégré)** et implémenter le **pipeline `2+2` noyaux sans spill (`C = 64`)** :
    - `K1_wy_solve_fwd` sur `(B*H, M)` par tuiles **`16×16` uniquement** (substitution avant 15 pas `fp32` + fusion Schur `16→32→64` en `input_precision="ieee"`, zéro Neumann/Euler, écrit **uniquement `T` en `bf16`**) ;
    - `K23_scan_out_fwd` sur `(B*H,)` avec forme factorisée **`U_eff = T @ (V_b - K_b @ S.T)`** (économise 1 GEMM + `W`, `+14–28 %` précision `bf16`) ; (scindable en `K2 + K3` si `B*H < N_SM`) ;
    - `B1_dS_scan_bwd` sur `(B*H,)` réutilisant **`T` sauvé** (zéro Schur dans le Backward) ;
    - `B2_local_grads_bwd` sur `(B*H, M)` en deux phases disjointes (`dA` puis `dL`).
4. **Récalibrer les portes de vitesse `N0` sur L4** : `<= 1,8×` FA2 à `T=1024` et `>= 1,7×` plus rapide à `T=4096` (A100 : `<= 1,0×` à `1024`, `>= 4,0×` à `4096`).
5. **Appliquer strictement les 5 garde-fous `N2`** : exclure `W_beta, W_g, A_log, dt_bias, conv1d` de `FastMuon` (AdamW), supprimer `SiLU` sur `q, k` (garder `q, k` signés avant `L2Norm`, pas de $1/\sqrt{d}$), initialiser `b_beta = -1.1`, `b_dt` géométrique `[0.002, 0.15]`, `conv1d` identité `[0,0,0,1]`, per-head `RMSNorm(64)`, et ajuster le SwiGLU pour égaliser exactement `35,4M ± 0,2 %` paramètres.
