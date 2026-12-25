# Swarm AI Studio (`Neon`) — Vers la borne de Shannon $H(X)$ sans bruit mini-lot

Synthèse structurée du cycle multi-sessions AI Studio (`gemini-web --site aistudio --model Neon --no-py-hint`), avec vérifications `N0` CPU reproduites localement. Aucun fichier `.py` ni `docs/` modifié, aucun GPU Colab lancé.

## 1. Sessions AI Studio exécutées

| Session | Rôle | URL | Tokens DOM |
|---|---|---|---|
| `shannon-det-1` (S1) | Chercheur A (*Statistiques suffisantes / Dualité convexe / Algèbre opératorielle*) | https://aistudio.google.com/prompts/1GS5L49zRHYxzo-LelZx4sLx6RsvAHAko | — (récupérée via CDP après 77 tours) |
| `shannon-det-2` (S2 + T2) | Chercheur B (*Compression MDL continue / Grammaires / Anti-lazy-trunk*) + Tour 2 de raffinement | https://aistudio.google.com/prompts/1gdCZgp17dbxckcdxwVvTfVPLrg7cdrvH | `50 148` → `88 262 / 300 000` |
| `shannon-auditor` (S3) | Auditeur Adversarial Mathématique & Roofline GPU (A100-SXM4-80GB) | https://aistudio.google.com/prompts/1rAvG4g7l34o4pwbO80bxL0qm3FT8_HkY | `45 608 / 300 000` |

> Note opérationnelle : S1 et S2 ont été menées de façon **strictement indépendante** (S2 ne connaissait pas S1). La relance dupliquée `task-56` a été annulée dès confirmation que l'onglet S1 d'origine avait terminé (`Inférence SW-OF vs FastMuon`).

---

## 2. Verdict exécutif sur la question centrale

> « Approcher la borne de Shannon $H(X)$ avec un algorithme moins stochastique, très efficace et élégant, en beaucoup moins de temps mural GPU que `B0_Gstack + FastMuon` (`35,4M`, `45,0 %` MFU sur A100-SXM4-80GB, `1,6700` bpc `FineWeb-2 FR`). »

**Constat unanime des 3 sessions (convergé après audit adversarial et Tour 2) :**

1. **En régime i.i.d. pur sur tronc profond dense (`L=8, D=512`), il existe une obstruction fondamentale prouvée** à battre `B0_Gstack` par statistiques suffisantes ou mémoires rapides :
   - **Pitman–Koopman–Darmois (1936)** : aucune statistique suffisante de dimension finie pour une composition profonde non linéaire ($\ge 2$ couches) ; toute méthode analytique doit relinéariser autour de $W_t$.
   - **Baur–Strassen + couplage GGN inter-couches** : la vraie matrice de Fisher multi-couches exige une 2ᵉ rétropropagation (`+67 %` FLOPs, `+75,5 %` au total vs `+31,25 %` couche carrée / `+15,0 %` total pour `FastMuon` à `N=8192`) ; la majoration bloc-diagonale divise le pas par $L$.
   - **Lazy-Trunk d'ordre 2** (identifié indépendamment par S2) : coupler le résidu d'une mémoire rapide à l'encodeur profond $\phi_t$ effondre l'alignement géométrique des synonymes (`+0,507` → `+0,273` cosinus) ; le découpler strictement renvoie `~88 %` des FLOPs du tronc sur la courbe $C^{-\alpha}$ de `FastMuon`.
   - **Bilan Roofline A100 (`312 TFLOP/s`, `2,0 TB/s`, crête `156 F/B`, `40 Mo` L2)** : battre `B0_Gstack` en bpc i.i.d. à temps mural égal exige de réduire les FLOPs par bit d'information du tronc lui-même (structure/calcul adaptatif statique, croissance progressive plus fine que `Gstack`, factorisations structurées `> 156 F/B`), pas de raffiner la métrique d'un optimiseur dense.
2. **Deux brèches hybrides réelles survivent à l'audit** (toutes deux sur **`B0_Gstack` intact** sur le tronc, `Kraft = 1`, zéro `cuSOLVER`, zéro $O(D^3)$) :
   - **`DiagV-SW-OF`** (tête `V=8192` en train i.i.d., **`+0,08 %` FLOPs / `+0,23 %` temps mural**) : corrige le bug fatal de `SW-OF` brut (`f_t <= 1/V`) et ne contrôle que la tête terminale (`~10 %` du modèle).
   - **`TTT-FK`** (greffe évaluation préquentielle / `R2` / `DiaBLa`, **zéro coût train, zéro *lazy-trunk* d'ordre 2**) : court-circuite la variance de lot $k/\sqrt{B_{\text{tok}}}$ dès la 1ʳᵉ–2ᵉ occurrence en temps de test, sans decay biaisant sur $M$ et avec Fixed-Share découplé ($\gamma_{\text{FS}}=0,005$).

---

## 3. Résumé des propositions initiales & failles attrapées par l'Auditeur

| Proposition | Classification honnête | Verdict Auditeur (`S3`) | Failles critiques attrapées (`S3`) |
|---|---|---|---|
| **A — `SW-OF`** (`S1`, Fisher–Woodbury rang-$r$ + Schulz BF16) | `ASSEMBLAGE_ÉMERGENT` | **Rejet motivé** (tronc) / **Révision majeure** (tête) | **(1)** Scalaire $f_t = \frac{1}{VN}\sum p(1-p) \le 1/V$ surestime le pas de **`936×–3127×`** sur tokens fréquents Zipf `V=8192` → explosion CE (`30,62` à `t=2`). **(2)** `Hotelling–Bodewig` (`q=14`) et `Schulz` cubique impossibles en BF16 pur dès $\kappa > 128$ (`orth=0,30` à `t=1`) ; le `N0` tournait en FP64 caché. **(3)** Fuite de courbure `tr((I-C^T C)(M-λ_⊥ I))` omise dans $\lambda_\perp$. **(4)** Amortissement `FastMuon` calculé à `N=65536` (`+3,91 %`) au lieu de `N=8192` (`+31,25 %` couche carrée / `+15,0 %` total), mais tête `SW-OF` côté $D$ surestimée $10\times$ (`+0,08 %` FLOPs réels). |
| **B — `H-EMDL`** (`S2`, hiérarchie exponentielle MDL + repliement conservatif + anti-lazy-trunk d'ordre 2) | `ASSEMBLAGE_ÉMERGENT` | **Rejet motivé** (tronc & train i.i.d.) / **Sous conditions** (`R2`/éval) | **(1)** Contradiction Eq. (3b) vs `N0` : le code n'appliquait `(1-γ)` qu'à `n`, pas à `M` ; restaurer `(1-γ)` sur `M` fait exploser `KL` de `0,0675` à **`3,208` bits** ($\gamma=0,25$) / **`1,103` bits** ($\gamma=0,02$). **(2)** Couplage $\gamma_{\text{FS}}=\gamma_{\text{échelle}}=0,25$ → taxe stationnaire **`0,300–0,415` bit/tok**, demi-vie $\ell=1$ de `2,4` tokens (et Fixed-Share omis dans `[I4]`). **(3)** Roofline sous-estimé de `71 %` : **`0,722 TF`** (vs `0,421 TF`), **`222,3 Mo >> 40 Mo` L2** et **`56,5 F/B`** (*memory-bound*) en par-séquence → **`+24–45 %`** mural sur `B0_Gstack`. **(4)** Diaphonie $g_{\text{mdl}} > 0$ sur `36 %` du bruit pur $\eta_t$ ; Picard instable dès $C \ge 128$. |

---

## 4. Équations finales corrigées (Tour 2 — `ACCORD TOTAL` entre Chercheur et Auditeur)

### 4.1 `DiagV-SW-OF` — Tête train i.i.d. (`B0_Gstack` intact sur le tronc, `< 0,3 %` surcoût mural)

Lot $H_t \in \mathbb{R}^{N\times D}$, cibles $y_t \in \{1,\dots,V\}^N$, logits $Z_t = H_t W_{t-1}^\top + \mathbf{1}b_{t-1}^\top$, $P_t = \operatorname{softmax}(Z_t)$ (`Kraft = 1`), gradients $G_t = \frac{1}{N}(P_t - E_t)^\top H_t$, $g_{b,t} = \frac{1}{N}\sum_i (P_{t,i} - e_{y_{t,i}})$.

1. **Facteur gauche diagonal sécant-Fisher sur $V$** (`32 Ko` FP32, élimine l'explosion Zipf) :
   $$d_t^{\text{cur}}(v) = \max\!\Big(\frac{1}{N}\sum_{i=1}^N P_{t,i}(v)(1-P_{t,i}(v)),\; \hat{q}_t(v)(1-\hat{q}_t(v))\Big), \quad \hat{d}_t = \frac{\beta d_{t-1} + (1-\beta)d_t^{\text{cur}}}{1-\beta^t}$$
   $$L_{W,t}^{-1} = \operatorname{diag}\!\big((\hat{d}_t + D/N)^{-1}\big), \quad L_{b,t}^{-1} = \operatorname{diag}\!\big((\hat{d}_t + 1/N)^{-1}\big)$$
2. **Facteur droit Woodbury rang $r$ en FP32 + $\lambda_\perp$ conservatif sans fuite + NS quintique sans branchement** (`torch.compile`-safe) :
   $$U_t = \operatorname{NS5}_{\text{FP32}}\!\Big(\beta U_{t-1} M_{t-1} + \frac{1-\beta}{N} H_t^\top(H_t U_{t-1})\Big), \quad C_t = U_t^\top U_{t-1}, \quad A_{t-1} = M_{t-1} - \lambda_{\perp,t-1} I_r$$
   $$M_t = \beta\big(C_t A_{t-1} C_t^\top + \lambda_{\perp,t-1} I_r\big) + \frac{1-\beta}{N}(H_t U_t)^\top(H_t U_t)$$
   $$\lambda_{\perp,t} = \beta\lambda_{\perp,t-1} + \frac{\beta}{D-r}\operatorname{tr}\!\big((I_r - C_t^\top C_t)A_{t-1}\big) + \frac{1-\beta}{N(D-r)}\big(\|H_t\|_F^2 - \|H_t U_t\|_F^2\big)$$
3. **Mise à jour Kronecker–Woodbury** ($\tilde{M}_t = \frac{M_t}{1-\beta^t} + \varepsilon_h I_r$, inverse par 12 pas quartiques sans branchement en FP32, zéro `cuSOLVER`) :
   $$R_t^{-1} = \tilde{\lambda}_t^{-1} I_D + U_t(\tilde{M}_t^{-1} - \tilde{\lambda}_t^{-1} I_r)U_t^\top, \quad W_t = W_{t-1} - \eta L_{W,t}^{-1} G_t R_t^{-1}, \quad b_t = b_{t-1} - \eta L_{b,t}^{-1} g_{b,t}$$

### 4.2 `TTT-FK` — Greffe préquentielle / `R2` / `DiaBLa` (zéro coût train, zéro *lazy-trunk* d'ordre 2)

Tronc lent gelé ($z_t^{(0)}, p_t^{(0)} = \operatorname{softmax}(z_t^{(0)}), \phi_t \in \mathbb{S}^{D-1}$). Une seule échelle **$L=1$** : $M \in \mathbb{R}^{V\times D}$ (**zéro decay sur $M$**, reset par document), $\Sigma \in \mathbb{R}^{D\times D}$ (oubli $\gamma_n=0,02$ sur $\Sigma$ seul), Fixed-Share découplé $\gamma_{\text{FS}} = 0,005$, $\alpha = 0,20$, chunk $C \le 32$.

1. **Prédiction causale normalisée par multiplicité** ($G = \Phi\Phi^\top$, $G_{\text{caus}} = \operatorname{tril}(G, -1)$, $m_{\text{caus},i} = \sum_{j<i} G_{ij}^2$, $m_{\text{tot},i} = \sum_{j=1}^C G_{ij}^2 \ge 1$) :
   $$n_i^{\text{exc}} = \Big[\phi_i^\top \Sigma \phi_i - \frac{\operatorname{tr}(\Sigma)}{D}\Big]_+ + m_{\text{caus},i}, \quad Z^{(0)} = Z_{\text{lent}} + \Phi M^\top, \quad P^{(0)} = \operatorname{softmax}(Z^{(0)})$$
   $$\Delta_i^{(0)} = \frac{e_{x_i} - P_i^{(0)}}{n_i^{\text{exc}} P_i^{(0)} + \alpha m_{\text{tot},i}}, \quad Z^{(1)} = Z^{(0)} + G_{\text{caus}} \Delta^{(0)}, \quad P^{(1)} = \operatorname{softmax}(Z^{(1)})$$
2. **Mélange Fixed-Share découplé (`Kraft = 1`, taxe stationnaire $\le -\log_2(1-\gamma_{\text{FS}}/2) = 0,0036$ bit/tok)** & **mise à jour sans biais sur $M$** :
   $$p_i = (1-\pi_i)p_i^{(0)} + \pi_i P_i^{(1)}, \quad \pi_{i+1} = (1-\gamma_{\text{FS}})\frac{\pi_i P_i^{(1)}(x_i)}{p_i(x_i)} + \frac{\gamma_{\text{FS}}}{2}$$
   $$M \leftarrow M + (\Delta^{(1)})^\top \Phi \;\text{(zéro decay sur }M\text{)}, \quad \Sigma \leftarrow (1-\gamma_n)^C \Sigma + \Phi^\top \Phi$$

---

## 5. Preuves `N0` CPU reproduites localement

Toutes les exécutions ont été lancées localement via `uv run --project oracle python` :

| Test | Commande (scratch) | Temps CPU | Résultat mesuré |
|---|---|---|---|
| `S1` (`SW-OF` brut) | `verify_s1_n0.py` | `0,74 s` | `Kraft=6,66e-16`, `orth=3,00e-01` (FAIL t=1), `inv=7,05e-15`, `KL=0,0379` (`1,30× CR`, `CR=0,0292`), `B7: 6,9154 → 0,3432` |
| `S2` (`H-EMDL` brut, **sans decay sur `M`**) | `verify_s2_n0.py` | `0,87 s` | `Kraft=2,0e-15`, `KL1=0,0675`, `KL2=0,0843`, `preq: 2,934 vs 6,907`, `ref(W seul): 3,172 vs 4,510` |
| **`T2` (`DiagV-SW-OF` + `TTT-FK` corrigés)** | `verify_t2_n0.py` | **`1,46 s`** | **`ALL PASS`** — `N0-A`: `orth5k=2,4e-07`, `inv10k=2,4e-04`, `tr=1,4e-07`, `CE=9,01→8,85→8,15` (`SGD=8,50`, `Bug=25,7`) ; `N0-B`: `KL_stat=0,0654`, `rare=15,0→1,62`, `freq(p=0,05)=4,32→0,67`, `Doc2_tax=+0,011`, `ref=0,93`, `pi=0,008` |

---

## 6. Protocole `N2` GPU minimal prêt à prototyper (`6 min` A100-SXM4-80GB max)

Exécuter uniquement si souhaité — **ne touche pas au tronc `B0_Gstack`** :

- **Bras 0 (témoin)** : `B0_Gstack` nu (`150 s`, `FineWeb-2 FR`, réf. `1,6700` bpc, `DiaBLa 1,4048`).
- **Bras 1 (1 variable — train i.i.d.)** : `B0_Gstack` + tête `DiagV-SW-OF` (`r=32`, `150 s` mural strict, même seed & ordre de lots).
  - **Go/No-Go** : débit $\ge 0,97\times$ `B0_Gstack` **ET** $\Delta\text{bpc} \le -0,010$ (`≤ 1,6600` bpc). En deçà de `-0,005` bpc → **No-Go définitif**.
- **Bras 2 (zéro coût train — éval `R2` / `DiaBLa` en `≤ 60 s`)** : `B0_Gstack` du Bras 0 + greffe test-time `TTT-FK` ($L=1$, $C=32$, $\gamma_{\text{FS}}=0,005$, zéro decay sur $M$).
  - **Go/No-Go** : $\Delta\text{bpc} \le -0,050$ sur `DiaBLa` (`≤ 1,355`) et $\le -0,020$ sur `FineWeb-2 FR` préquentiel, latence éval $\le 1,30\times$.
