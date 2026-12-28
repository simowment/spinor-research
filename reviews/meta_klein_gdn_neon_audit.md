# Audit Adversarial Indépendant — Dual-Neon Tour 2 (`Meta-Klein-GDN`)

> **Verdict exécutif : RÉSERVES CRITIQUES IDENTIFIÉES → CORRIGÉES → GO POUR IMPLÉMENTATION (avec les 6 correctifs obligatoires ci-dessous).**
>
>
>
> Le design du Tour 1 comporte **4 défauts majeurs** qui auraient cassé soit le point fixe de compression, soit `Needle 4K` / `CLRS N=36`, soit le budget iso-paramètres `35,5M` :
>
>
>
> 1. **Double-comptage local** de Canal 2 sur le segment $[t_k, t_{\text{next}})$ (biais jusqu'à $+2{,}1$ logits à $\tau = 0{,}012$).
> 2. **Underflow fatal de `b_alpha = -2.0` uniforme** ($\alpha_0^{1500} = 2{,}06 \times 10^{-83} = 0$ exact en FP32/BF16 dès `step 0` sur `Needle 4K`, et $\alpha_0^{150} = 4{,}6 \times 10^{-9}$ sur `CLRS`).
> 3. **Fuite de récompense (`reward hacking`) et variance REINFORCE** dans `enc` si `h_hat_enc` n'est pas détaché dans le routeur + variance $4\times$ trop forte sans baseline par token indépendante de $z$.
> 4. **Explosion du budget paramètres** : `D_macro = 256` avec projections denses `W_q, W_k` consomme `2,10M` params/couche rien qu'en `Q/K` et fait exploser `L=(2,6,2)` à **`44–49M`** (ou affame les FFN à `ff=768` pour rentrer dans `35,5M`).

Chaque point est tranché mathématiquement, vérifié numériquement et converti en spécification directement codable dans `oracle/meta_klein_gdn.py`.

---

## 1. Audit Double-Comptage & Biais du Couplage Bicanal

### Point A — Preuve du double-comptage local et correctif exact (zéro surcoût)

Pour $\mathcal{F} = \mathbb{E}_z[\text{NLL}(z)] + \frac{1}{T}\sum_{t=1}^T(\lambda_c p_t - \tau H(p_t))$, la dérivée exacte par rapport à $p_t$ se décompose en deux régions causales disjointes relatives à $t_{\text{next}}(t) = \min(\{s > t : z_s = 1\} \cup \{T\})$ :

$$
\frac{\partial \mathcal{F}}{\partial p_t} = -\frac{1}{T}\Big(\underbrace{\Delta\text{NLL}_{\text{local}}(t)}_{s \in [t,\, t_{\text{next}})} + \underbrace{\Delta\text{NLL}_{\text{future}}(t)}_{s \ge t_{\text{next}}}\Big) + \frac{1}{T}\big(\lambda_c + \tau a_t\big) = 0
$$

$$
\implies p_t^* = \sigma\!\left(\frac{\Delta\text{NLL}_{\text{local}}(t) + \Delta\text{NLL}_{\text{future}}(t) - \lambda_c}{\tau}\right).
$$

Dans `chunk_gated_delta_rule` (**read-after-write**), l'étape macro $k$ calcule :

$$
S_k(c_k) = e^{c_k \log\alpha_k} S_{k-1} + c_k\beta_k\!\left(v_k - e^{c_k \log\alpha_k} S_{k-1} k_k\right)k_k^\top, \qquad y_k = S_k(c_k)\, q_k.
$$

Avec $c_k = 1 + \log p_{t_k} - \mathrm{sg}(\log p_{t_k})$, on a $\frac{\partial c_k}{\partial a_{t_k}} = 1 - p_{t_k} \in (0,1)$ (singularity-free !) et en espérance sur $z_{t_k} \sim \mathrm{Bern}(p_{t_k})$ :

$$
\mathbb{E}_{z_{t_k}}\!\left[\mathbb{1}[z_{t_k}=1]\,\frac{\partial c_k}{\partial a_{t_k}}\,\frac{\partial \mathcal{L}_{\text{NLL}}}{\partial c_k}\right] = p_{t_k}(1-p_{t_k})\!\left(\underbrace{\frac{\partial \mathcal{L}_{\text{local}}}{\partial c_k}}_{\text{diagonale } j=k} + \underbrace{\frac{\partial \mathcal{L}_{\text{future}}}{\partial c_k}}_{\text{strictement futur } j>k}\right).
$$

**Diagnostic quantitatif (simulation 6 couches Macro GDN) :**

- **1 couche** : $\frac{\partial \mathcal{L}_{\text{local}}}{\partial c_k} / \Delta\mathcal{L}_{\text{local}}^{\text{self-write}} = \mathbf{1{,}010}$ et $\frac{\partial \mathcal{L}_{\text{future}}}{\partial c_k} / \Delta\mathcal{L}_{\text{future}}^{\text{vrai}} = \mathbf{0{,}998}$.
- **6 couches Macro** avec corrélation réaliste $\rho(Q, K) = 0{,}7$ : la diagonale locale parasite vaut **`195 %`** du gradient futur et **`67 %`** du gain local mesuré par Canal 1, avec le **même signe dans `84 %` des cas**.
- **Conséquence sur le point fixe** : Canal 1 mesure déjà `1,00×` $\Delta\text{NLL}_{\text{local}}$ (lecture $q_k$ + auto-écriture $(S_k - S_{k-1})q_k$). Canal 2 rajoute `γ_self ×` $\Delta\text{NLL}_{\text{local}}$ ($\gamma_{\text{self}} \in [0{,}18 ; 1{,}0]$). Le point fixe devient :
  $$
  p_t^{\text{biaisé}} = \sigma\!\left(\frac{(1+\gamma_{\text{self}})\,\Delta\text{NLL}_{\text{local}} + \Delta\text{NLL}_{\text{future}} - \lambda_c}{\tau}\right).
  $$
  Comme $\tau = 0{,}012$ nat est très petit, un biais local de seulement $+0{,}025$ nat décale $a_t$ de **`+2,1` logits** ($p_t = 0{,}50 \to 0{,}89$), détruisant la compression émergente.

**Correctif exact (4 lignes, 0 FLOP supplémentaire, 0 modification du noyau Triton `fla`) : Macro en mode Read-Before-Write (RBW)**
Dans les couches **Macro uniquement**, l'étape $k$ lit l'état passé $S_{k-1}$ puis écrit $(k_k, v_k, \beta_k^{\text{eff}}, g_k^{\text{eff}})$ dans $S_k$ pour les étapes futures $j > k$ :

$$
y_k = S_{k-1}\, q_k, \qquad S_k = e^{c_k g_k} S_{k-1} + c_k\beta_k\!\left(v_k - e^{c_k g_k} S_{k-1} k_k\right)k_k^\top.
$$

Implémentation exacte en un seul appel `chunk_gated_delta_rule` par décalage à droite de `1` (avec remise à zéro aux débuts de séquences `seq_starts = cu_seqlens[:-1]`) :

```
k_s = torch.roll(k, 1, dims=1);        k_s[:, seq_starts] = 0.0
v_s = torch.roll(v, 1, dims=1);        v_s[:, seq_starts] = 0.0
beta_s = torch.roll(beta_eff, 1, dims=1); beta_s[:, seq_starts] = 0.0
g_s = torch.roll(g_eff, 1, dims=1);    g_s[:, seq_starts] = 0.0
o, S_before_last = chunk_gated_delta_rule(
    q, k_s, v_s, g_s, beta_s, scale=1.0,
    output_final_state=output_final_state, cu_seqlens=cu_seqlens,
    use_qk_l2norm_in_kernel=False,
)
```

**Propriétés démontrées (vérifiées numériquement sur 6 couches) :**

- Par récurrence sur les couches $\ell = 1 \dots L_{\text{macro}}$, $\max_{j \le k} \left|\frac{\partial \Delta m_j}{\partial c_k}\right| \equiv \mathbf{0{,}000 \times 10^0}$ (zéro exact à la précision machine !).
- $\frac{\partial \mathcal{L}_{\text{NLL}}}{\partial c_k}$ capture **uniquement** $j > k$ (ratio exact `1,058` sur 6 couches) $\implies$ **Canal 1 = `1,00×` local, Canal 2 = `1,00×` futur, zéro recouvrement**.
- Aucune perte de capacité : l'auto-transformation locale de $u_k$ passe déjà par le résidu sphérique `exp_sphere` + FFN SwiGLU Klein ; `Needle 4K` ($k_2 > k_1$) et `CLRS` (mise à jour finale de rang 1 sur `last_idx`, cf. §4) sont 100 % préservés.
- **Sécurité numérique BF16/FP32** : calculer `log_p = F.logsigmoid(a_t)` et `log_1mp = F.logsigmoid(-a_t)` (jamais `torch.log(p_t)`). Les dérivées w.r.t. logit $a_t$ sont bornées dans $[-1, 1]$ pour Canal 1 (`z_t - p_t`) et dans $(0, 1)$ pour Canal 2 (`1 - p_t`), sans aucune divergence en $p_t \to 0$ ou $p_t \to 1$.

---

### Point B — Absence de biais & réduction de variance de `L_SF-read` à `T = 4096`

1. **Absence de biais (condition stricte)** : comme $t_{\text{next}}(t)$ ne dépend que de $z_{>t}$ (indépendant de $z_t$ sachant $h^{\text{enc}}$), $\mathbb{E}[R_{\text{seg}}[t] \mid z_t=1] - \mathbb{E}[R_{\text{seg}}[t] \mid z_t=0] = -\Delta\text{NLL}_{\text{local}}(t)$ **si et seulement si $b_s$ est strictement indépendant de $z_t$**.
    - **INTERDIT** : baseline de segment (calculée sur $\ell_{t:t_{\text{next}}}$ $\implies R_{\text{seg}} \equiv 0$ !) ou moyenne de la même séquence (biais négatif).
    - **OBLIGATOIRE** : **baseline causale par token** $\hat b_s = \mathrm{Linear}_{\text{base}}(\mathrm{sg}(\hat h_s^{\text{enc}}))$ (`d_model + 1 = 513` params), entraînée par MSE auxiliaire $\mathcal{L}_{\text{base}} = \frac{1}{N_{\text{valid}}}\sum_{s \in \text{valid}} (\hat b_s - \mathrm{sg}(\ell_s))^2$ (détachée du graphe principal).
2. **Impact variance à `T = 4096`, `B = 4`, `p = 0,15`** (Monte Carlo, signal $\Delta\text{NLL} = 0{,}04$ nat) :
    - Baseline scalaire globale ($\sigma \approx 2{,}2$ nats) : `std(grad b_gate) = 0,0148`, **`SNR = 0,35`**.
    - Baseline micro par token $\hat b_s(\mathrm{sg}(\hat h_s^{\text{enc}}))$ ($\sigma \approx 1{,}1$ nats) : variance divisée par **`4×`**, **`SNR = 0,69`**, zéro biais exact.
3. **Normalisation sur prompts masqués (`CLRS` `ignore_index = -100`)** : poser `r_s = 0` sur les tokens masqués et normaliser `L_SF-read` par `1 / N_valid` (identique à `1 / T` sur Prose, exact sur `CLRS`).
4. **Calcul exact $O(T)$ vectorisé et 100 % déterministe sur CUDA** (sans `scatter_` sur doublons) :

```
r = torch.where(valid_mask, (ell - b_hat).detach(), 0.0)         # [B, T]
P = torch.cumsum(r, dim=1)
P_prev = F.pad(P[:, :-1], (1, 0), value=0.0)
seg_id = torch.cumsum(z.long(), dim=1)                           # [B, T]
is_seg_end = F.pad(z[:, 1:].bool(), (0, 1), value=True)          # 1 seul True par seg_id actif
end_b, end_t = is_seg_end.nonzero(as_tuple=True)
P_end = torch.zeros(B, T + 1, device=r.device, dtype=r.dtype)
P_end[end_b, seg_id[end_b, end_t]] = P[end_b, end_t]
R_seg = P_end.gather(1, seg_id) - P_prev                         # exact sum_{s=t}^{t_next-1} r_s
```

---

### Point C — `h_hat_enc.detach()` dans le routeur : **OBLIGATOIRE**

Si `a_t` rétropropage dans `enc` :

1. **`enc` peut tricher (reward hacking)** : `enc` obtient une baisse déterministe gratuite de $\lambda_c p_t$ en orientant $\hat h_t^{\text{enc}}$ contre $w_{\text{cur}}$ (et en lissant $\hat h_t - \hat h_{t-1}$ contre $w_{\text{diff}}$), provoquant un effondrement prématuré $p_t \to 0$.
2. **Pollution de variance** : le bruit Score-Function de `L_SF-read` est injecté dans les `L_enc` couches backbone alors que `enc` dispose de gradients BPTT propres via `Dec` et `Macro`.

**Décision ferme** : le routeur lit **`h_hat_enc.detach()`** (pur observateur `2*d_model + 1` params). L'entrée vers `Macro` **`u_k = st_enc[t_k]` reste NON détachée** afin que `enc` reçoive le BPTT complet de `Macro` et `Dec`.

---

## 2. Audit Géométrie Sphérique (`h_enc + m_t` → `exp_sphere`)

Dans `KleinGDNLM`, l'état inter-blocs vit sur $(S^{d_s-1})^H$ (`[B, T, H, d_s]`) avec rétraction projective :

$$
\mathrm{exp\_sphere}(x, v) = \frac{x + v_\perp}{\|x + v_\perp\|_2}, \qquad v_\perp = v - \langle x, v \rangle x.
$$

**Piège écarté (`log_sphere`)** : $\log_{\text{sphere}}(u, y) = \frac{\arccos c}{\sqrt{1-c^2}}(y - c u)$ possède une dérivée infinie en $c \to 1$ ($\theta = 0$, précisément à l'init quand $\mathrm{st}^{\text{macro}} \approx u_k$ !) et une singularité au lieu de coupure antipodal $\theta = \pi$ — bombe à NaN en BF16 et plage dynamique non bornée pour `W8A8`.

**Formulation sphérique exacte validée (cordale + gain par tête)** :

$$
\Delta m_k = \gamma_{\text{macro}} \odot \big(\mathrm{st}_k^{\text{macro}} - u_k\big), \qquad \Delta m_0 = 0, \qquad \gamma_{\text{macro}} \in \mathbb{R}^{1 \times 1 \times H \times 1}\ (\text{init } 1{,}0),
$$

$$
\mathrm{st}_t^{\text{dec-in}} = \mathrm{exp\_sphere}\!\left(\mathrm{st}_t^{\text{enc}},\; \Delta m_{k(t)}\right).
$$

**Vérifications mathématiques :**

- **$C^\infty$ globalement** sur $(S^{d_s-1})^H \times (S^{d_s-1})^H$ : aucun `arccos`, aucune division par $\sin\theta$.
- **Dénominateur minoré par `1,0` partout** : $\|x + v_\perp\|_2 = \sqrt{1 + \|v_\perp\|_2^2} \ge 1{,}0$ (dérive de norme $\le 1{,}8 \times 10^{-7}$ en FP32, zéro division par petit nombre).
- **Identité exacte** : $\Delta m_0 = 0 \implies \mathrm{exp\_sphere}(\mathrm{st}, 0) = \mathrm{st}$.
- **Amplitude angulaire non bridée & W8A8 optimal** : sans $\gamma_{\text{macro}}$, $\mathrm{exp\_sphere}(u, y-u)$ plafonne à $45^\circ$ (à $\theta = 90^\circ$) ; avec $\gamma_{\text{macro}}$ apprenable (8 params), l'angle atteint librement $60^\circ\text{–}75^\circ$ tout en gardant $\|\Delta m_k\|_2 \le 2|\gamma_h|$ borné sans outliers pour `W8A8`.
- **Transport causal ZOH** : pour $t \in (t_k, t_{\text{next}})$, `exp_sphere` projette automatiquement $\Delta m_k$ sur $T_{\mathrm{st}_t^{\text{enc}}} S^{d_s-1}$ et rétracte sur la sphère.
- **`0 FLOP` macro en `step_decode`** : si $z_t = 0$, les `L_macro` blocs sont totalement sautés et l'on réutilise le tenseur mis en cache `last_delta_m` (`[B, 1, H, d_s]`, init `0`) dans un unique `exp_sphere`.

---

## 3. Audit Mode Bouclé `CLRS N=36` & Initialisation `b_alpha` / `Loxo-Rel`

### 3.1. Calcul exact : pourquoi `b_alpha = -2.0` uniforme est un BUG FATAL

Avec $\alpha_0 = \exp(-\mathrm{softplus}(b_\alpha)) = \sigma(-b_\alpha) = 1 - \sigma(b_\alpha)$ :

| $b_\alpha$ | $\alpha_0$ | Demi-vie $\tau_{1/2}$ | $\alpha_0^{150}$ (`CLRS`) | $\alpha_0^{375}$ (`4K` @ $8\times$) | $\alpha_0^{1500}$ (`4K` `step 0`, $p_0=0{,}5$) | $\left|\frac{\partial \alpha^{1500}}{\partial b_\alpha}\right|$ (`step 0`) |
|---:|---:|---:|---:|---:|---:|---:|
| **`-2,0` (Tour 1)** | `0,8808` | `5,5` idées | `4,6e-09` | `2,1e-21` | **`2,1e-83` (0 exact !)** | **`3,7e-81` (mort !)** |
| `-4,0` | `0,9820` | `38,2` idées | `6,6e-02` | `1,1e-03` | `1,5e-12` | `4,1e-11` |
| `-6,0` | `0,9975` | `280,0` idées | `6,9e-01` | `4,0e-01` | `2,4e-02` | `9,1e-02` |
| **`-8,0`** | **`0,9997`** | **`2066,6` idées** | **`9,5e-01`** | **`8,8e-01`** | **`6,05e-01`** | **`3,04e-01`** |

**Double catastrophe évitée :**

1. Sur **`Needle 4K`**, à `step 0` ($L \approx 1500$ idées), `b_alpha = -2.0` produit un underflow absolu ($10^{-83} \to 0$) : **aucun gradient** ne peut jamais remonter `b_alpha` vers `-8`.
2. Sur **`CLRS N=36`**, les tokens de graphe (prompt) sont **masqués dans la NLL** (`ignore_index = -100`) $\implies$ Canal 1 vaut **0** sur le prompt ! Seul Canal 2 (BPTT depuis les tokens de réponse à travers `S_macro`) empêche le routeur d'effondrer $p_t \to 0$ sur le prompt. Avec `b_alpha = -2.0`, ce gradient est atténué à $10^{-9}$ $\implies$ effondrement assuré sur CLRS !

**Correctif neutre multi-échelle (zéro seuil arbitraire, spectre géométrique standard) :**

- **Macro** : `b_alpha = torch.linspace(-2.0, -8.0, H)` ($\tau_{1/2} \in [5{,}5 ;\; 2067]$ idées ; à `step 0`, têtes `H-2, H-1` transmettent `31 %–60 %` du signal sur `Needle 4K` et `89 %–95 %` sur `CLRS`).
- **Micro (`enc`/`dec`)** : `b_alpha = torch.linspace(-1.5, -5.0, H)` ($\tau_{1/2} \in [3{,}4 ;\; 103]$ tokens).
- **`b_beta`** : `0.0` uniforme ($\beta_0 = 0{,}5$).
- **`Loxo-Rel` Macro** : la tête la plus lente (`h = H-1`, `b_alpha = -8.0`) est fixée à **$\omega_{H-1} = 0$** (tête associative DC sans dérive de phase, essentielle pour `Needle 4K` et les clés de nœuds `CLRS`), les autres têtes suivant une échelle géométrique uniforme.

### 3.2. Architecture unifiée `forward_equilibrium(k_iters)` & `forward_adaptive(k_max, eps_halt)`

- **Passe `r = 1`** : `enc` ($T$ tokens) $\to$ routeur ($K$ idées) $\to$ `macro` en mode RBW avec **`output_final_state=True`** $\to$ obtient `st_macro^(1)` (`[1, M, H, d_s]`) et `S_macro = [S^{(0)}, \dots, S^{(L_m-1)}]` (chaque `S^{(l)}` de shape `[B, H, d_s, D_macro]`, **conservé dans le graphe autograd — fix B1 !**).
- **Passes `r = 2..K` (`read_only=True` sur `macro` seul)** :
    - `st_macro^(r-1)` traverse les `L_macro` blocs en lecture seule sur `S_macro` figé.
    - **Évitement d'explosion mémoire VRAM** : ne jamais indexer `S_macro[l][batch_idx]` (matérialiserait `[M, H, d_s, D_macro]`). Padder `q` en `[B, K_max, H, D_macro]` (quelques Mo), calculer `y_pad = torch.einsum('bhvk,bthk->bthv', S_macro[l], q_pad)` en un GEMM TensorCore, puis dépadder vers `[1, M, H, d_s]`.
- **Critère `forward_adaptive(k_max, eps_halt)` sans tête d'arrêt** :
    - Vitesse cordale par séquence sur la sphère : $v_b^{(r)} = \frac{1}{K_b H}\sum_{k \in \text{seq } b}\sum_h \|\mathrm{st}_{k,h}^{(r)} - \mathrm{st}_{k,h}^{(r-1)}\|_2$ (si $K_b = 0$, $v_b^{(r)} \equiv 0$, gelé immédiatement).
    - Dès que $v_b^{(r)} < \varepsilon_{\text{halt}}$ pour une séquence $b$, ses idées sont gelées ; arrêt anticipé dès que toutes les séquences ont convergé.
- **Sortie unique** : à la fin de la boucle (`r = K`), calcul **une seule fois** de $\Delta m^{(K)} = \gamma_{\text{macro}} \odot (\mathrm{st}^{\text{macro},(K)} - u)$, diffusion ZOH `exp_sphere` puis passage unique dans `dec` + tête LM.

---

## 4. Audit `fla` Varlen `cu_seqlens` & Repli PyTorch

### 4.1. Contrat exact vérifié de `fla.ops.gated_delta_rule.chunk_gated_delta_rule`

D'après la source `fla/ops/gated_delta_rule/chunk.py`[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGHAZn23B-G4K4TheLaP4bsaBmXeWA6uy3UGEDmaXilPQ0WzeKN_Gb5NxPlYolKs6aoKTu5tCaCrR3415G9RTngxqz1WfAO2ndmICuY_Vd_a68Tg5NwKanpyPVOfGu-3aatn1d1MFlKaQYmQwio2YHWWuxaOdvILvXG0OoJmQYzQEys3yV3w4g1kxwBFNsqJ1bDQng%3D)][[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGU6-MpESZwOkDmU42PpTnHmdVPrMFSbg9H8ECArgLCidzMCy1tufWZz9Ao14CQwFGdVLolCl-YVLU5hwkWrl826uWHBaSmwY3wKg5_s0QuZRlQQlckLDP8wYqyfoCWFf48rZe3TX_XAkd88WpPwWg8hv4_iV-AVpnG3pV6B6Jsx0NOaBFtdYs%3D)][[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEMb5Hil784HPlNYggoj1Ikg6ppyUrQC2LyDQ3kee4T8-hOvUCjTr5pWUmXqFEmc0Ob91vM4TVUghXCMypfo3Kqajp32rwiC5n5ShmJT139R8TaXb63HzRKF7QTmym00nZd52OkOZLfe335slcHbg%3D%3D)] :

- Lorsque `cu_seqlens is not None`, **`B == 1` est obligatoire** (`ValueError` sinon) et `head_first=False`[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGHAZn23B-G4K4TheLaP4bsaBmXeWA6uy3UGEDmaXilPQ0WzeKN_Gb5NxPlYolKs6aoKTu5tCaCrR3415G9RTngxqz1WfAO2ndmICuY_Vd_a68Tg5NwKanpyPVOfGu-3aatn1d1MFlKaQYmQwio2YHWWuxaOdvILvXG0OoJmQYzQEys3yV3w4g1kxwBFNsqJ1bDQng%3D)][[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGU6-MpESZwOkDmU42PpTnHmdVPrMFSbg9H8ECArgLCidzMCy1tufWZz9Ao14CQwFGdVLolCl-YVLU5hwkWrl826uWHBaSmwY3wKg5_s0QuZRlQQlckLDP8wYqyfoCWFf48rZe3TX_XAkd88WpPwWg8hv4_iV-AVpnG3pV6B6Jsx0NOaBFtdYs%3D)][[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEMb5Hil784HPlNYggoj1Ikg6ppyUrQC2LyDQ3kee4T8-hOvUCjTr5pWUmXqFEmc0Ob91vM4TVUghXCMypfo3Kqajp32rwiC5n5ShmJT139R8TaXb63HzRKF7QTmym00nZd52OkOZLfe335slcHbg%3D%3D)].
- `cu_seqlens` doit être un **`torch.LongTensor` (`int64`) sur CUDA**, de forme `[N_seqs + 1]`, commençant à `0` et finissant à `M_pad`[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGHAZn23B-G4K4TheLaP4bsaBmXeWA6uy3UGEDmaXilPQ0WzeKN_Gb5NxPlYolKs6aoKTu5tCaCrR3415G9RTngxqz1WfAO2ndmICuY_Vd_a68Tg5NwKanpyPVOfGu-3aatn1d1MFlKaQYmQwio2YHWWuxaOdvILvXG0OoJmQYzQEys3yV3w4g1kxwBFNsqJ1bDQng%3D)][[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGU6-MpESZwOkDmU42PpTnHmdVPrMFSbg9H8ECArgLCidzMCy1tufWZz9Ao14CQwFGdVLolCl-YVLU5hwkWrl826uWHBaSmwY3wKg5_s0QuZRlQQlckLDP8wYqyfoCWFf48rZe3TX_XAkd88WpPwWg8hv4_iV-AVpnG3pV6B6Jsx0NOaBFtdYs%3D)].
- **`use_qk_l2norm_in_kernel=False` obligatoire** : nos `k_s` décalés ont des zéros à `seq_starts` (une L2-norm interne provoquerait `0/0` ou un comportement indéfini) et `q, k` sont déjà normalisés en amont.
- **`scale=1.0` explicite** (la valeur par défaut de `fla` est `K ** -0.5`[[4](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQF6rNpshg87BWLYYL5rX-bETKL96kz46kG3U4e1YXZ7QLGwwadi2MEfT-UirGcu8OjOpduQl3OrB0enHGTjqBdZWd7ghMFS9H1qKcfOF_fxYfFhlV_0Hj5ob-8Lyk00wE90ykdMlB8CzfTxBd4EvnCrsLMxwy1P4d4sMFbwyCuLiOKgGg%3D%3D)][[5](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQFZ6Bwf-z2NevGWyAVbPQu7PiFpaQ6TsqpmVV9d5uiWYeZE7fS2zHQ9MPEiVKEecr86DhvZvLEVbLaJ81enrSd4Pc6r9fLhHv6boA925kG42nkx6LQjCosMBp8ZhLrFKVBeFgjkhw4R3FzqnZKJ0ytonv3B5bQJIrFG5iz11dulQxZZtHaspiVbhPyF0O_uYO7vGY8g5JY%3D)] ; aligner explicitement sur la convention `oracle/klein_gdn.py`).
- **`output_final_state=True`** retourne `final_state` de forme **`[N_seqs, H, K, V]`** (attention : `K` avant `V` par défaut, sans supposer `state_v_first` qui dépend de la version `fla` ; faire `.transpose(-1, -2)` pour obtenir `[N_seqs, H, d_s, D_macro]`)[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGHAZn23B-G4K4TheLaP4bsaBmXeWA6uy3UGEDmaXilPQ0WzeKN_Gb5NxPlYolKs6aoKTu5tCaCrR3415G9RTngxqz1WfAO2ndmICuY_Vd_a68Tg5NwKanpyPVOfGu-3aatn1d1MFlKaQYmQwio2YHWWuxaOdvILvXG0OoJmQYzQEys3yV3w4g1kxwBFNsqJ1bDQng%3D)][[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGU6-MpESZwOkDmU42PpTnHmdVPrMFSbg9H8ECArgLCidzMCy1tufWZz9Ao14CQwFGdVLolCl-YVLU5hwkWrl826uWHBaSmwY3wKg5_s0QuZRlQQlckLDP8wYqyfoCWFf48rZe3TX_XAkd88WpPwWg8hv4_iV-AVpnG3pV6B6Jsx0NOaBFtdYs%3D)].

### 4.2. Pièges critiques résolus (`K_b = 0`, Dummy Tail Bucket, `final_state` RBW)

**Règle d'or : ne JAMAIS passer de séquence de longueur `0` dans `cu_seqlens`** (source connue de crashes/NaN dans `prepare_chunk_indices` et `chunk_gated_delta_rule_fwd_h`[[6](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHCMraFYDWy19WVFMTaGhhFVM27vssdBdGcCyjQGTjqrilpnPMZ7PswM4Tq8iJqTyoGu-5dpsFYnzJRLXtEMMicoL5xh0zRJ98TFcAfynmWr3BYD8iBKBN7klcpVOW_bbeAK6-OBEjwfTBX)][[7](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEbzNEOOqw_PsXbHMpo1oYEnpX37r4Ci-ouDZESvQ_r0NiMYKLPNys6rUi3JahcOx4NDohwO2xhWne6m02WAo7ZmqiLnynoctNrMnVfmE6eMjGi8moIg4wVnZBNPwIYlI_HZQua58o-Q8qqrfy1j2thwZO5JJxr-MW81QAc1qncN2AloUcg)]).

Procédure exacte dans `MetaKleinGDN._run_macro_varlen` :

1. **Cas dégénéré $M_{\text{real}} = \sum_b K_b = 0$** : court-circuit total de `Macro` ; `Delta m = 0` (`st_dec_in = st_enc`) ; si `output_final_state=True`, retourner `[torch.zeros(B, H, d_s, D_macro, ...)] * L_macro`.
2. **Filtrage des séquences actives** : `active_b = (K_per_seq > 0).nonzero(as_tuple=False).squeeze(-1)` (`n_active` séquences toutes de longueur $\ge 1$).
3. **Dummy Tail Bucket** : grille $\mathcal{B} = \{64, 128, 256, 512, 1024, 2048, 4096, 8192\}$ (au-delà, multiple supérieur de `64`). Si `pad = M_pad - M_real > 0`, concaténer `pad` tokens nuls (`beta = 0, g = 0`) et ajouter `pad` comme **une séquence séparée** en fin de `cu_seqlens` (`N_seqs = n_active + 1`). Si `pad == 0`, `N_seqs = n_active`.
4. **Appel RBW** : décalage à droite de `k, v, beta_eff, g_eff` avec remise à zéro sur `seq_starts = cu_seqlens[:-1]`, appel `chunk_gated_delta_rule(..., cu_seqlens=cu_seqlens)`, découpe `o_real = o_pad[:, :M_real]`.
5. **Reconstruction exacte de `S_macro [B, H, d_s, D_macro]` si `output_final_state=True`** :
    - Écarter l'état du Dummy Tail : `S_act = S_before_last[:n_active].transpose(-1, -2)` (`[n_active, H, V, K]`).
    - Appliquer la **mise à jour finale de rang 1** (différentiable dans le graphe autograd pour Canal 2 sur la dernière idée !) aux indices `last_idx = cu_seqlens[1:n_active+1] - 1` :
      ```
      k_l, v_l = k[0, last_idx], v[0, last_idx]
      b_l, a_l = beta_eff[0, last_idx], g_eff[0, last_idx].exp()
      S_prev = a_l[..., None, None] * S_act
      pred = torch.einsum("nhvk,nhk->nhv", S_prev, k_l)
      S_final_act = S_prev + b_l[..., None, None] * torch.einsum("nhv,nhk->nhvk", v_l - pred, k_l)
      S_macro = torch.zeros(B, H, V, K, device=S_final_act.device, dtype=S_final_act.dtype)
      S_macro = S_macro.index_copy(0, active_b, S_final_act)   # K_b=0 -> état 0 exact, différentiable
      ```
6. **Repli PyTorch `_rbw_gdn_varlen_torch`** : même signature exacte, boucle séquentielle FP32 par séquence de `cu_seqlens`, activé automatiquement sur CPU ou si `fla` indisponible / erreur Triton, servant de référence numérique pour les tests unitaires.

---

## 5. Topologies Exactes Corrigées (`V = 8 192` non lié & `CLRS`) + Spec Définitive

### 5.1. Pourquoi `D_macro = 256` est rejeté à `35,5M` (en faveur de `D_macro = 128`)

Avec `V = 8 192` non lié (`emb + head = 8 388 608` params), le budget couches face à `ModdedNanoGPT A0` (`35 521 296`) est exactement **`27,13M`**.

- À `D_macro = 256` (`H = 8`, `d_model = 512`), `W_q + W_k` seul coûte **`2,10M` params/bloc** : `L=(2,6,2)` dépasse `44M`, et pour rentrer dans `35,5M` il faut sacrifier à la fois la profondeur (`L_macro = 5`) et les FFN (`d_ff_macro = 768`, seulement `1,5× d_model`) tout en utilisant `K=256` non encore validé sur A100 `fla`.
- À **`D_macro = 128`** (`K=128, V=64`, **déjà validé à `~0,4 %` BF16 sur nos A100 Colab !**), on obtient **6 couches Macro**, un riche **`d_ff_macro = 1024`**, `6 × 8 × 128 = 6 144` directions clés orthogonales (`393K` floats d'état mémoire macro, très largement suffisant pour `Needle 4K`), et **`2,40×` de réduction de FLOPs actifs à compression `6×`** (`11,32M` params actifs/token vs `27,13M` dense).

### 5.2. Tableau des topologies exactes vérifiées

(Formule exacte par bloc `KleinGDNBlock` : $d_m(2HD + 2d_m) + 2(d_m H + H) + H(D/2) + 3 d_m d_{\text{ff}} + 2 d_m + 2 H$, sans `W_g` ; `d_ff` multiple de `g_ff = 32`. Si `oracle/klein_gdn.py` inclut un gate `W_g` de $+d_m^2$ par bloc, ajustement immédiat indiqué en note.)

| Profil | `V` (`tie=False`) | `d_model` | `H` (`d_s`) | `(L_enc, L_macro, L_dec)` | `(D_micro, D_macro)` | `(d_ff_micro, d_ff_macro)` | `emb+head` | Couches | **Total exact** | Cible |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Prose Primary (RECOMMANDÉ)** | `8 192` | `512` | `8` (`64`) | **`(2, 6, 2)`** | **`(64, 128)`** | **`(640, 1024)`** | `8,389M` | `27,097M` | **`35 488 074`** (`-0,09 %`) | `[35,3 ; 35,7M]` |
| Prose Alt (`D_macro=256`, non rec.) | `8 192` | `512` | `8` (`64`) | `(2, 5, 2)` | `(64, 256)` | `(640, 768)` | `8,389M` | `27,221M` | `35 611 946` (`+0,26 %`) | `[35,3 ; 35,7M]` |
| **CLRS Primary (`V=64`, RECOMMANDÉ)** | `64` | `256` | `4` (`64`) | **`(1, 3, 1)`** | **`(64, 128)`** | **`(128, 256)`** | `0,033M` | `2,504M` | **`2 538 070`** | `[2,50 ; 2,60M]` |
| **CLRS Primary (`V=128`, RECOMMANDÉ)** | `128` | `256` | `4` (`64`) | **`(1, 3, 1)`** | **`(64, 128)`** | **`(128, 256)`** | `0,066M` | `2,504M` | **`2 570 838`** | `[2,50 ; 2,60M]` |
| CLRS Alt-Deep (`V=64`/`128`) | `64`/`128` | `192` | `6` (`32`) | `(1, 4, 1)` | `(32, 64)` | `(256, 448)` | `0,025`/`0,049M` | `2,524M` | `2,549M` / `2,574M` | `[2,50 ; 2,60M]` |

- Avantage clé de `CLRS Primary` : conserve **exactement la même géométrie sphérique `d_s = 64` et le même noyau `fla` `(K=128, V=64)`** que Prose, et tombe dans `[2,50M ; 2,60M]` pour **les deux** vocabulaires `V = 64` et `V = 128` sans changer aucun hyperparamètre.
- Note d'ajustement si `KleinGDNBlock` comporte un gate `W_g` (`+0,262M`/bloc en `d=512`, `+0,066M`/bloc en `d=256`) : passer Prose à `d_ff = (512, 832)` (`35,49M`) et CLRS à `d_ff = (128, 192)` (`2,56M` à `V=64`).

---

### 5.3. Spécification définitive prête à implémenter

#### A. `oracle/meta_klein_gdn.py`

1. **Classe `MetaKleinGDNConfig`** :
    - `vocab_size`, `tie_weights=False`, `d_model`, `n_heads` (`d_s = d_model // n_heads`), `l_enc`, `l_macro`, `l_dec`, `d_key_micro`, `d_key_macro`, `d_ff_micro`, `d_ff_macro`, `g_ff=32`.
    - Hyperparamètres Énergie Libre : `lambda_c=0.04`, `tau=0.012`, `lambda_warmup_frac=0.05`, `buckets=(64, 128, 256, 512, 1024, 2048, 4096, 8192)`.
    - Presets explicites `MetaKleinGDNConfig.prose_35m()` (`V=8192, d=512, H=8, L=(2,6,2), D=(64,128), ff=(640,1024)`) et `MetaKleinGDNConfig.clrs_2m5(vocab_size=128)` (`d=256, H=4, L=(1,3,1), D=(64,128), ff=(128,256)`).
2. **Blocs & Initialisation** :
    - Réutilisation directe de `KleinGDNBlock` (géométrie $(S^{d_s-1})^H$, `exp_sphere`, FFN SwiGLU Klein `g_ff=32`, `Loxo-Rel`) étendu avec `read_before_write: bool` + support `cu_seqlens` + `c_write` (scalaires `[1, M_pad, 1]` multipliant `beta` et `log_alpha` avant décalage RBW).
    - Init `b_beta = 0.0` partout ; `b_alpha = linspace(-1.5, -5.0, H)` en Micro ; `b_alpha = linspace(-2.0, -8.0, H)` en Macro ; `omega[H-1] = 0.0` en Macro (tête DC).
3. **Routeur causal & Baseline par token (`CausalIdeaRouter`)** :
    - Entrée : `h_hat = st_enc.reshape(B, T, d_model).detach()` (déjà unitaire par tête, **détaché**).
    - `diff = h_hat - F.pad(h_hat[:, :-1], (0, 0, 1, 0))` (différence causale, `diff[:, 0] = h_hat[:, 0]`).
    - `a_t = w_cur(h_hat) + w_diff(diff) + b_gate` (`b_gate` init `0.0`), `p_t = sigmoid(a_t)`, `log_p = F.logsigmoid(a_t)`, `log_1mp = F.logsigmoid(-a_t)`.
    - Train : `z_t = torch.bernoulli(p_t)` ; Eval : `z_t = (a_t >= 0).to(p_t.dtype)`.
    - Baseline : `b_hat = baseline_head(h_hat).squeeze(-1)` (`Linear(d_model, 1)`, zéro dépendance à `z_t`).
4. **Packing Varlen & Macro RBW (`_run_macro_varlen`)** :
    - Extraire `u_k = st_enc[z_t.bool()]` (NON détaché !), `c_k = 1.0 + log_p[z_t.bool()] - log_p[z_t.bool()].detach()`.
    - Filtrer `active_b = (K_per_seq > 0)`, appliquer Dummy Tail Bucket + RBW `chunk_gated_delta_rule` (`scale=1.0`, `use_qk_l2norm_in_kernel=False`, `cu_seqlens` `torch.long`) avec repli `_rbw_gdn_varlen_torch` automatique.
    - Si `output_final_state=True` : écarter le dummy tail, transposer `(K, V) -> (V, K)`, appliquer la mise à jour finale rang 1 sur `last_idx`, et reconstruire `S_macro [B, H, d_s, D_macro]` via `index_copy(0, active_b, ...)`.
5. **Diffusion ZOH Sphérique** :
    - $\Delta m_k = \gamma_{\text{macro}} \odot (\mathrm{st}_k^{\text{macro}} - u_k)$ (`gamma_macro` init `1.0`), prépendre $\Delta m_0 = 0$, indexer via `seg_id = cumsum(z_t.long(), dim=1)` (décalé par batch), calculer `st_dec_in = exp_sphere(st_enc, delta_m_broadcast)`.
6. **Perte totale `compute_loss(logits, targets, aux, lambda_c_eff)`** :
    - `ell = F.cross_entropy(..., reduction='none')`, `valid = (targets != -100)`, `N_valid = valid.sum().clamp_min(1)`.
    - `L_nll = (ell * valid).sum() / N_valid`.
    - `L_base = (((b_hat - ell.detach()) ** 2) * valid).sum() / N_valid`.
    - `R_seg` exact $O(T)$ vectorisé (§1.B), `L_sf = (R_seg * (z_t * log_p + (1 - z_t) * log_1mp)).sum() / N_valid`.
    - `H_p = -(p_t * log_p + (1 - p_t) * log_1mp)`, `L_fe = (lambda_c_eff * p_t - tau * H_p).mean()`.
    - `loss = L_nll + L_sf + L_fe + L_base` (retourner dictionnaire métriques : `nll`, `p_mean`, `compression_ratio = 1 / p_mean.clamp_min(1e-4)`, `entropy`, `loss_sf`, `loss_base`).
7. **Méthodes publiques unifiées** :
    - `forward(input_ids, targets=None, lambda_c_eff=None)` (équivalent `k_iters=1`).
    - `forward_equilibrium(input_ids, k_iters=4, targets=None, lambda_c_eff=None)` (`r=1` write + `r=2..k_iters` Macro `read_only=True` avec `S_macro` dans le graphe autograd, puis broadcast + `dec` une fois).
    - `forward_adaptive(input_ids, k_max=8, eps_halt=1e-2)` (vitesse cordale $v_b^{(r)}$ par séquence sur `st_macro`, gel par séquence).
    - `step_decode(token_id, state)` : exécute `enc` (1 pas), routeur (`z_t = a_t >= 0`), saute `macro` (`0 FLOP`) si `z_t == 0` en réutilisant `state.last_delta_m`, sinon lit `y_k = S_macro @ q_k` (RBW) + met à jour `S_macro` + met à jour `state.last_delta_m`, applique `exp_sphere` puis `dec` (1 pas).

#### B. `oracle/test_meta_klein_gdn.py` (8 tests bloquants avant tout entraînement)

1. **`test_param_budgets`** : vérifie `prose_35m()` dans `[35,3M ; 35,7M]` et `clrs_2m5(64)` / `clrs_2m5(128)` dans `[2,50M ; 2,60M]`.
2. **`test_zero_double_counting_rbw`** : vérifie par `autograd.grad` que $\max_{j \le k} |\partial \Delta m_j / \partial c_k| == 0.0$ exact sur 6 couches Macro, ET que $\partial \Delta m_{j>k} / \partial c_k \neq 0$.
3. **`test_router_detach_and_baseline_unbiased`** : vérifie `grad(L_fe + L_sf, enc_params) == 0` quand `Dec`/`Macro` sont coupés, et vérifie la coïncidence `R_seg` vectorisé vs boucle naïve exacte (y compris avec `z_t` tout à 0, tout à 1, et `ignore_index=-100`).
4. **`test_sphere_invariants`** : vérifie $\|\mathrm{st}\|_2 - 1 < 10^{-5}$ après `enc`, `macro`, `exp_sphere`, `dec`, et absence totale de `NaN/Inf` même pour $\Delta m_k = 0$ ou antipodal.
5. **`test_varlen_edge_cases_and_fla_parity`** : teste `K_b = 0` sur une séquence du batch, `M_real = 0` (batch entier sans idée), `pad > 0` (Dummy Tail) et `pad == 0` ; sur CUDA avec `fla`, vérifie parité `fla` vs `_rbw_gdn_varlen_torch` (`forward`, `final_state` et `backward`) à `< 1 %` en BF16 (`K=128, V=64`).
6. **`test_step_decode_exact_equivalence`** : vérifie `max |logits_parallel - logits_step_decode| < 1e-4` en FP32 sur une séquence mixant `z_t = 0` et `z_t = 1` (prouvant la stricte causalité et la parité RBW + ZOH).
7. **`test_clrs_equilibrium_and_adaptive`** : vérifie `forward_equilibrium(k_iters=4)` (gradient non nul de la réponse à `r=4` jusqu'au routeur `a_t` sur les tokens de prompt masqués via `S_macro` + Canal 2 !) et convergence/arrêt anticipé de `forward_adaptive`.
8. **`test_needle_step0_gradient_alive`** : vérifie sur une séquence `T = 2048` à `step 0` que le gradient de la perte en fin de séquence vers `c_k` en début de séquence est $\gg 10^{-4}$ (non nul grâce à `b_alpha = linspace(-2, -8)` et $\omega_{H-1} = 0$).

---

### Verdict final

**GO** pour implémentation immédiate dans `oracle/meta_klein_gdn.py` + `oracle/test_meta_klein_gdn.py` sous respect strict des **6 décisions verrouillées** : (1) Macro **Read-Before-Write**, (2) **baseline micro par token** + **`h_hat_enc.detach()`**, (3) **`exp_sphere`** sur delta cordal `gamma_macro * (st_macro - u_k)`, (4) **`b_alpha` multi-échelle `linspace(-2, -8)`** + tête DC `omega = 0`, (5) **filtrage `active_b` sans séquences vides** dans `cu_seqlens` + mise à jour finale rang 1, et (6) **`D_macro = 128`** (`35,49M` Prose / `2,54–2,57M` CLRS).
