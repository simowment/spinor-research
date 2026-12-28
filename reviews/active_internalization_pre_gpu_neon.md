# Audit Pré-GPU Adversarial (Gemini Neon) — `PySynth-Repair` & `Active Internalization`

## Verdict immédiat : **NO-GO**

Les tests `N0` CPU et le smoke CPU passent uniquement parce que `B_ep` est minuscule (`2` épisodes), que `use_fla=False` sur CPU, que `batch_size=1` masque les bugs d'échelle, et que `allow_expand` ne se déclenche pas en smoke.
En l'état, un run `--scale gpu` sur Colab A100 va :

1. **Dépasser le budget de `15 min` d'un facteur 4× à 10×** (`~50–150 min` estimées à cause du décodage séquentiel `B=1` + 16 synchronisations CUDA `.item()` par token).
2. **Risquer un crash Triton/FLA ou une dégradation numérique** sur `d_s=48, d_key_micro=48, d_key_macro=96` (non puissances de 2) et sur des appels `use_fla=True` hors `autocast(bf16)` (tenseurs FP32).
3. **S'effondrer à ~0 % de découverte réelle sur `B/C/D/E`** (tous les bras à ~0 %) tout en contenant **2 fuites de vérité terrain** (`spec.distinguishing_input` et `sp.gold_code`), **un crash `RuntimeError` garanti en `C3`** si `expand_if_stagnating` se déclenche en `C2`, et **un sabotage involontaire du témoin `T5`** (`ModdedNanoGPTBaseline` jamais calibré avec Fisher nul).

---

## Findings classés par sévérité

---

### BLOCKERS (lancement A100 impossible / résultats invalides)

#### [B1] Goulot murale A100 : `30 900` épisodes séquentiels en `B=1` + 16 CUDA syncs/token (`~50–150 min >> 15 min`)

- **Fichier & lignes** : `oracle/bench_active_internalization_gpu.py`, `_decode_beam_meta` (l. ~302–368), `_decode_beam_gpt` (l. ~372–425), `_run_arm_lifecycle` (l. ~588–685).
- **Calcul réel** :
    - Par bras : `3 × 1 500` actifs (`C1..C3`) + `160 + 3×160 + 6×160 + 80 = 1 680` évaluations = `6 180` épisodes/bras → **`30 900` épisodes** sur `T1..T5`.
    - Chaque épisode tourne en **`B=1`** séquentiel en Python, avec jusqu'à `T_max=4` tours × `72` tokens en **FP32** (aucun `autocast(bf16)` en décodage).
    - Dans la boucle `for _ in range(1, max_gen_tokens):`, pour chaque branche `m in range(beam_size)` (`beam_explore=8`), il y a **2 `.item()`** (`int(nxt_toks[m].item())` et `torch.log(nxt_probs[m, tid]).item()`), soit **16 synchronisations CPU↔GPU par token** (~1 136 syncs par tour !).
    - À ~`1–2.5 ms/tok` (eager PyTorch 6 couches + 16 CUDA syncs), sur `~2.2` tours moyens et `~45` tokens : **51 à 130 minutes rien que pour le décodage** (et `T2` exécute inutilement `4 500` épisodes actifs alors que ses poids sont figés à `C0` !).
- **Correctif minimal** :
    1. **Batcher les épisodes par paquets `B_ep = 64`** (tous les épisodes du paquet avancent tour par tour en parallèle ; préfill batché `[B_ep, T_pad]` avec padding à gauche ou masque de position + `step_decode` sur `[B_ep * beam, ...]`).
    2. **Zéro `.item()` dans la boucle de génération** : stocker `gen_ids`, `log_probs`, `finished` dans des tenseurs GPU pré-alloués, tester `finished.all()` tous les 8 pas (ou en fin de boucle), et ne faire qu'un seul `.cpu().tolist()` par tour.
    3. Envelopper préfill + `step_decode` dans `torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=...)`.
    4. **Sauter la boucle d'exploration active `C1..C3` pour `T2`** (poids figés à `C0`, aucune consolidation).
    - Budget estimé après correctif : `~676` appels batchés `B_ep=64` × `~40–60 ms` ≈ **30–45 s de décodage** + `~80 s` d'entraînement `C0`/M-steps + `~25 s` AST CPU = **~2.5 à 4 min total sur A100**.

#### [B2] Effondrement garanti à ~0 % de découverte sur `B/C/D/E` (pas de `initial_attempt` + tokens OOV morts en `C0`)

- **Fichier & lignes** :
    - `oracle/bench_active_internalization_gpu.py`, `_run_episode` (l. ~525 : `attempt: str | None = None`), `_build_c0_dataset` (l. ~438–463), `_run_arm_lifecycle` (l. ~635).
    - `oracle/pysynth_env.py`, `_AST_KEYWORDS` (l. ~650–760), `_build_family_e` (l. ~455–482).
- **Preuve** :
    1. **Absence du programme bruité à réparer** : sur `turn == 0`, `_run_episode` passe `attempt=None` (et `C0` passif ainsi que `m_step` encodent `spec -> target` sans `initial_attempt`). Un modèle `10M` entraîné uniquement sur des 1-liners `Famille A` doit donc **synthétiser ex nihilo** des programmes de 4 à 7 lignes (`B/C/D/E`) à partir de 3 paires I/O scalaires (problème informationnellement sous-déterminé !).
    2. **Tokens OOV jamais vus en `C0`** : `_AST_KEYWORDS` contient 110 méga-expressions propres à `B/C/D/E` (ex. `'a = ['`, `' if x >= 0'`, `']\n    '`, `'len(a)'`, `'b - a'`, `'\n    c = [v - u for u, v in zip(b, b[1:])]'`, `' if x > 0 and i % 2 == 0'`, `'acc + len(b)'`). Vérification exacte : **toutes** les 4 variantes de `Famille B` contiennent **4 à 5 IDs de tokens qui n'apparaissent jamais une seule fois en `C0` (`Famille A`)**, et `Famille E` contient **5 IDs de tokens jamais vus même après `A+B+C+D`** (`' if x != 0'`, `'\n    c = [v - u for u, v in zip(b, b[1:])]'`, `'\n    acc = 2\n    for '`, `' and '`). Après 4 époques sur `C0`, leurs logits de sortie sont poussés vers $-\infty$ ($p \sim 10^{-6}$). Résultat : `verified_discovered == 0` en `C1`, le `M-step` ne tourne jamais, et tout reste à 0 %.
    3. **Format `"oracle:..."` jamais vu en `C0`** : `_build_c0_dataset` n'entraîne que sur `feedback = "trace:..."`, jamais sur `"oracle:..."`.
- **Correctif minimal** :
    1. **Purger `_AST_KEYWORDS`** pour ne garder que des **primitives Python/AST atomiques** présentes dès `C0` (`def f(xs):\n    `, `\n    return `, `for`, `in`, `if`, `else`, `zip(`, `enumerate(`, `range(`, `sorted(`, `abs(`, `sum(`, `max(`, `min(`, `len(`, `==`, `!=`, `>=`, `<=`, `//`, `+=`, etc.) — supprimer toutes les lignes pré-mâchées spécifiques à `B/C/D/E`.
    2. **Rendre `Famille E` strictement compositionnelle** (`D o C o B`) à partir des opérateurs déjà présents dans `A..D` (supprimer les opérateurs inédits `!=` et `and` absents de `A..D`, ou les introduire comme primitives atomiques dans `Famille A`).
    3. **Passer `attempt = spec.initial_attempt` dès `turn == 0`** (dans `_run_episode`, dans la moitié zéro-action de `C0`, et dans `m_step`) : `PySynth-Repair` devient une vraie **réparation zéro-action** `(spec, initial_attempt) -> y*` puis multi-tours `(spec, attempt, trace/oracle) -> y*`.
    4. **Ajouter des exemples `feedback="oracle:..."`** dans le bootstrap `C0` (sur `Famille A` uniquement) pour aligner la grammaire d'interaction multi-tours.

#### [B3] Fuites de vérité terrain (anti-triche) : `spec.distinguishing_input` et `sp.gold_code`

- **Fichier & lignes** : `oracle/bench_active_internalization_gpu.py`, `_run_episode` (l. ~571–573) et `_run_arm_lifecycle` (l. ~635–640).
- **Preuve** :
    1. **Fuite directe de l'entrée discriminante cachée** :
      ```
      dist_inp = spec.distinguishing_input or ...
      ActionCandidate(kind="oracle", cost=RHO_ORACLE, inp=dist_inp)
      ```
      Pour `Type II`, `spec.distinguishing_input` est l'entrée secrète qui sépare `gold` de `decoy` (et `heldout_io[0][0]`). Pour `Type I`, c'est aussi `heldout_io[0][0]` ! L'agent reçoit gratuitement l'entrée held-out optimale sans la chercher.
    2. **Fuite de `sp.gold_code` en consolidation** :
      ```
      target_code = (
          out.raw_output
          if (arm == "T1" and out.raw_output and not out.raw_output.startswith("<"))
          else (sp.gold_code or "")
      )
      ```
      Pour `T3/T4/T5`, on entraîne sur `sp.gold_code` canonique au lieu de `out.raw_output` (le programme réellement découvert et vérifié $y^*$). Et pour `T1`, si `out.raw_output` est vide ou `<Abst>`, le `else` injecte `sp.gold_code` dans `T1` !
- **Correctif minimal** :
    1. **Ne jamais lire `spec.distinguishing_input` dans `_run_episode`** : doter l'agent d'une banque fixe de sondes génériques agnostiques à la spec (ex. `[-2, 1, -3]`, `[0, 2, 4]`, `[1, 2, 3]`, `[-1, 0, 2, 5]`, `[4, 2, 1]`) + sondes où deux classes du beam `C_i, C_j` divergent, et laisser `OpenWorldEVOI.select_decision` choisir la sonde `u*` qui maximise l'EVOI !
    2. **Utiliser strictement `out.raw_output`** comme `target_code` (pour `T3/T4/T5` quand `out.verified == True`, et pour `T1` uniquement si `out.raw_output` est non vide et ne commence pas par `<`, sinon ignorer l'échantillon sans jamais toucher `sp.gold_code`).

#### [B4] Crash `RuntimeError` garanti en `C3` si `expand_if_stagnating` se déclenche en `C2`

- **Fichier & lignes** : `oracle/active_internalization.py`, `InternalizationConsolidator.expand_if_stagnating` (l. ~683–725), `m_step` (l. ~759–773), `_pad_stack_samples` (l. ~585–601), `calibrate_heads` (l. ~661–681) ; `oracle/bench_active_internalization_gpu.py` (l. ~649–658).
- **Preuve** :
    - Lorsque `expand_if_stagnating` passe `n_heads` de `H` à `H+2` en `C2`, les anciens `ConsolidationSample.z_post_star` dans `replay_buffer` et les anciens `CalibrationRecord.z_state` dans `cal_records` conservent la forme **`[H, d_s]`**, tandis que les nouveaux épisodes `C3` produisent **`[H+2, d_s]`**.
    - Au premier batch de `m_step` en `C3`, `torch.stack([s.z_post_star ...])` et `(z_z * z_p).sum(dim=-1)` crashent immédiatement (`RuntimeError: stack expects each tensor to be equal size`). Idem dans `calibrate_heads`.
    - De plus, `expand_if_stagnating` est appelé **après** la boucle d'optimisation de `m_step`, donc les 2 nouvelles têtes reçoivent **0 pas de gradient** en `C2` !
- **Correctif minimal** :
    - Si `expand_if_stagnating` déclenche : (a) ré-extraire `z_post_star` (ou zéro-padder `H -> H+2` et masquer la KL vMF sur les têtes nouvellement ajoutées pour les vieux exemples) dans `replay_buffer` et `cal_records`, et (b) exécuter au moins 1 époque de consolidation post-expansion pour entraîner les nouvelles têtes.

#### [B5] Incompatibilité / risque Triton `fla` sur dimensions non puissances de 2 (`d_s=48, d_key_micro=48, d_key_macro=96`) + appels FP32 hors `autocast`

- **Fichier & lignes** : `oracle/bench_active_internalization_gpu.py`, `get_scale_config("gpu")` (l. ~134–156) ; `oracle/active_internalization.py`, `compute_fisher_diagonal` (l. ~616–648) et `m_step` (l. ~715–770).
- **Preuve** :
    1. `d_s = 384 // 8 = 48`, `d_key_micro = 48`, `d_key_macro = 96` ne sont **pas des puissances de 2**. Les kernels Triton de `fla.ops.gated_delta_rule.chunk_gated_delta_rule` (ainsi que `FlashAttention`/SDPA pour `ModdedNanoGPTCore` avec `head_dim=48`) utilisent des tuiles `BK/BV ∈ {16, 32, 64, 128}` : les dimensions non puissances de 2 provoquent soit un crash/assertion selon la version de `fla`/Triton installée sur Colab, soit un padding massif (25–33 % de FLOPs/SRAM gaspillés) et un risque accru d'erreurs numériques backward sur tuiles masquées[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQFWoJbU3y_CvAwDJXpigi8jR94Ke-VO4zcXypNVEfzjl3Lkh6H6-DSn7V-iWaOI-1IXzWa6_BxmAAxvirVKBpQi04J6WqT_dbEooRrGdi1CY0pROvPcuJ0boiHkwv-yLIR86kus4x3tVxIv0oURTw%3D%3D)][[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEwU01-V98fSCOg_92qlW0IzzNgINqynxeGiVTpN3fGzXP4b81jCkq2aUr0oI2YdvZjYoDksTfaec9IYQpltR4GTvOuBl0zhWL54rdSuNCb_L49ybWnSB5mfMUtTxtdO9BpjelGpJWCue761jf_sjGdw09erqLghr-D76L3R2jdfrGbFZqAFpsHXJINxhH8ANdnmiawaEHAGOPEHTZq1ioU5hbpXNw9j_4o58E%3D)].
    2. `compute_fisher_diagonal`, `m_step`, `T1/T4/T5` M-steps, `_prefill_meta_state` et `_extract_c0_features` appellent `MetaKleinGDNLM(..., use_fla=True)` **sans `torch.amp.autocast("cuda", dtype=torch.bfloat16)`**, envoyant du **FP32** aux kernels `fla` (beaucoup plus lents, voire rejetés sur certains builds `fla` exigeant `bf16`/`fp16`).
- **Correctif minimal (Preset exact en puissances de 2, iso-paramètres `~10.02M`)** :
  ```
  BenchScaleConfig(
      mode="gpu",
      d_model=384,
      n_heads=6,          # d_s = 64 (puissance de 2 !)
      l_enc=1,
      l_macro=4,
      l_dec=1,
      d_key_micro=64,     # puissance de 2 !
      d_key_macro=128,    # puissance de 2 !
      d_ff_micro=512,
      d_ff_macro=1024,
      g_ff=32,
      ...
  )
  ```
    - Vérification : `~10.02M` paramètres (vs `~9.97M` actuellement), `d_s=64`, `d_key_micro=64`, `d_key_macro=128` sont **tous des puissances de 2 exactes** ; `ModdedNanoGPTBaseline` hérite de `head_dim=64` (optimal SDPA/FlashAttention-2) ; et si `expand_meta_klein_heads(delta_heads=2)` passe `n_heads: 6 -> 8`, `d_model` passe à `512` (puissance de 2 !) tout en gardant `d_s=64, d_key_macro=128`.
    - Ajouter `torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16)` dans `m_step`, `compute_fisher_diagonal`, `_extract_c0_features`, `_prefill_meta_state`, et les M-steps de `T1/T4/T5`.

---

### HIGH (critères `T1..T5`, EVOI, BWT, équité ou stabilité compromis)

#### [H1] Sabotage involontaire du témoin `T5` (`ModdedNanoGPTBaseline`) : têtes aléatoires jamais calibrées + Fisher identiquement nul

- **Fichier & lignes** : `oracle/bench_active_internalization_gpu.py`, `_run_arm_lifecycle` (l. ~586–591, l. ~676–701).
- **Preuve** :
    - Pour `T5`, `verifier_head` et `bot_head` sont créés aléatoirement (`nn.Linear(d_flat, 1)`) et **ne sont jamais calibrés** (ni après `C0`, ni après `C1..C3`).
    - `fisher_diag` pour `T5` est initialisé à `torch.zeros_like(p)` et **jamais calculé** → la pénalité Fisher-Rao de `T5` vaut exactement `0.0` (détruisant son BWT).
    - La perte CE de `T5` (l. ~689) est une **moyenne par token** (`reduction="mean"`), alors que `T3` somme sur la séquence (`reduction="none"` → `.sum(dim=1)` en nats totaux, cohérent avec Fisher-Rao).
    - Le refit vMF de `T5` (l. ~699) utilise les anciens `c.z_post_star` périmés (jamais recalculés avec les nouveaux poids).
    - De même, `T4` ne recalibre jamais `verifier_head`/`bot_head` après `C0`.
- **Correctif minimal** : Extraire des utilitaires communs `calibrate_heads(...)`, `compute_fisher_diagonal(...)`, `refit_vmf(...)` agnostiques au backbone (`MetaKleinGDNLM` et `ModdedNanoGPTBaseline`), et utiliser la même perte somme-en-nats pour `T5` afin que la comparaison `T3 vs T5` soit scientifiquement irréprochable.

#### [H2] "Beam search" factice à l'évaluation (3/4 des branches sont des erreurs de syntaxe garanties) + piège d'abstention `q_max < 0.80`

- **Fichier & lignes** : `oracle/bench_active_internalization_gpu.py`, `_decode_beam_meta` (l. ~321–359), `_decode_beam_gpt` (l. ~386–418), `_run_episode` (l. ~534) ; `oracle/active_internalization.py`, `OpenWorldEVOI.build_belief` (l. ~294–308).
- **Preuve** :
    1. Quand `sample=False`, `_decode_beam_*` ne branche **qu'au token 0** (`torch.topk(probs0, k=beam_size)`), puis fait du greedy `argmax` par branche. Or 100 % des fonctions valides commencent par le même token `"def f(xs):\n    "`. Les branches 1, 2, 3 commencent donc par les 2e/3e/4e tokens (erreurs de syntaxe garanties) et ne séparent jamais une vraie ambiguïté (ex. `abs(x)` vs `x` en `Type II`).
    2. Dans `_run_episode` : `c_probs = [0.5 * c_head + 0.5 * tp ...]`. Même si `codes[1..3]` sont des `SyntaxError` et que `codes[0]` est parfait (`c_head=0.95, tp=0.90`), chaque branche invalide reçoit `c_prob >= 0.48`, forme sa propre classe comportementale, porte `sum_c ≈ 2.68`, et écrase `q_max = 0.925 / 2.68 = 0.346`.
    3. Comme `GAMMA = 5.0`, `ans_risk <= abst_risk` exige **`q_max >= 0.80`**. Avec `q_max = 0.346`, l'agent choisit **des appels d'outils inutiles ou une fausse abstention (`Abst`)** sur des problèmes `Type I` parfaitement résolus !
- **Correctif minimal** :
    1. Remplacer le pseudo-beam par un **vrai beam search top-$M$** (expansion sur `(beam, vocab)` avec `log_probs` cumulés) ou par du sampling tempéré + déduplication.
    2. **Filtrer/annuler les candidats qui échouent au parsing ou violent les contraintes visibles `spec.prompt_io`** (ceci n'utilise aucune info cachée) avant `build_belief`, et pondérer les classes valides par `c_head * softmax(log_probs_valid)` (pour que `sum_c <= c_head <= 1.0`, sans écraser `q_max`).

#### [H3] Bug mathématique dans `OpenWorldEVOI.compute_evoi` pour `trace` : `trace` bat `oracle` sur `Type III` et `Type II`

- **Fichier & lignes** : `oracle/active_internalization.py`, `OpenWorldEVOI.compute_evoi` (l. ~384–431).
- **Preuve** :
    - Pour `action.kind == "trace"`, le modèle d'observation inclut `o == "UNSAT"` avec `p_o_bot = 1.0` et `o == "FAIL"` avec `p_o_other = 1.0`.
    - Or `PySynthEpisode.run_exec_trace` **ne détecte jamais `Type III` (`UNSAT`)** — seul `query_spec_oracle` le fait ! Et sur `Type II`, `decoy` passe déjà `prompt_io[0]`, donc `run_exec_trace(decoy, prompt_io[0])` renvoie toujours `OK` sans rien discriminer.
    - Conséquence vérifiée numériquement : sur `Type III` (`q=(0.3,), q_bot=0.5, q_other=0.2`), `EVOI(trace) == EVOI(oracle) == 2.658`, donc comme `RHO_TRACE=48 < RHO_ORACLE=56`, `net(trace) = +0.738 > net(oracle) = +0.418` → l'agent appelle `trace` au lieu d'`oracle`, rate la preuve `UNSAT`, et casse le critère `p6_abstention_acc >= 0.95` (et la sélectivité `Type II`).
- **Correctif minimal** :
    - Dans `compute_evoi("trace")`, supprimer la branche `"UNSAT"` (`p("FAIL" | bot) = 1.0` ou même vraisemblance que `"PASS"` selon exécution locale, donc `trace` n'identifie jamais `bot`), et si `target_code` a déjà été vérifié passant sur `action.inp` (ex. `prompt_io[0]` pour le decoy en `Type II`), `p("PASS" | other) = 1.0` → `EVOI(trace) = 0.0`.

#### [H4] `AnytimeLoopWrapper.infer_equilibrium` n'est jamais appelé à l'inférence + désalignement `k=0` (fit vMF) vs `k=1` (query vMF)

- **Fichier & lignes** : `oracle/bench_active_internalization_gpu.py`, `_extract_c0_features` (l. ~494–499), `_prefill_meta_state` (l. ~255–290), `_decode_beam_meta` (l. ~318–319) ; `oracle/active_internalization.py`, `m_step` (l. ~777–785).
- **Preuve** :
    1. `AnytimeLoopWrapper.infer_equilibrium` n'est **jamais invoqué** dans `bench_active_internalization_gpu.py`. À l'inférence, `T3` exécute systématiquement `_prefill_meta_state` (`k = 1`, jamais de sortie anticipée `k = 0`, jamais de boucles `k = 2, 3`). Sans sortie `k = 0`, `MetaKleinGDN` perd son avantage de vitesse `ms_per_episode < T5` sur séquences courtes (`T <= 160` où SDPA de `ModdedNanoGPT` est très rapide sur A100).
    2. **Décalage de représentation sur `SphericalVMFSupport`** : `m_step` et `_extract_c0_features` ajustent la vMF sur `st_dec` **sans Macro (`k=0`)**, tandis que `_decode_beam_meta` évalue `support_weight`, `verifier_head`, et `bot_head` sur `z_prompt` issu de `_prefill_meta_state` **avec Macro (`k=1`)**. Avec des concentrations $\kappa \sim 50\text{--}500$ sur $S^{63}$, un faible décalage cosinus entre `k=0` et `k=1` suffit à faire chuter `w_id -> 0` sur des requêtes `Type I` parfaitement in-distribution (détruisant les critères `ext_calls_TypeI < 0.15` et `selectivity >= 8x`).
- **Correctif minimal** :
    - Brancher `infer_equilibrium` (version batchée) dans `_prefill_meta_state` pour `T3` (test `k=0` d'abord ; si `R_0 <= lambda_c * rho_loop`, décoder directement sans Macro avec `macro_states` nuls et `k_used=0`, sinon exécuter `k=1..K_max`).
    - Garantir que `SphericalVMFSupport`, `verifier_head` et `bot_head` sont **ajustés et interrogés sur exactement le même état sphérique** (`st_dec` à `k=0` pour la décision de sortie `k=0`, et `z_star` cohérent à `k=k_used`).

#### [H5] Sous-estimation d'un facteur `1/B` (`32×`) de la diagonale de Fisher en GPU (risque `BWT < 0`)

- **Fichier & lignes** : `oracle/active_internalization.py`, `InternalizationConsolidator.compute_fisher_diagonal` (l. ~633–647).
- **Preuve algébrique** :
    - `loss = ell_b.sum() / n_tot` donne `p.grad` $= \frac{1}{N} \sum_{i \in \text{chunk}} g_i$, dont la variance à l'optimum ($\mathbb{E}[g_i] \approx 0$) est $\frac{B}{N^2} \sigma^2$.
    - Multiplier `p.grad ** 2` par `n_tot / len(chunk)` (`N/B`) donne $\frac{1}{N}\sigma^2$ par chunk ; sommé sur $N/B$ chunks, cela converge vers **$\frac{1}{B} \sigma^2 = \frac{1}{32} \sigma^2$** ! (Non détecté par `N0-5` car testé à `B=1`.)
    - De plus, en `C1..C3` (`bench` l. ~651), `fisher_diag` écrase la Fisher précédente sur seulement `replay_buffer[:128]` au lieu d'accumuler/pondérer proprement les tâches `A..D`.
- **Correctif minimal** :
    - Multiplier `(p.grad.detach().float() ** 2)` par `float(n_tot)` (au lieu de `float(n_tot) / float(len(chunk))`) — ou mieux, calculer la Fisher exacte par micro-batch `batch_size=1` (ou `4`) sur un sous-échantillon stratifié de `256` exemples vérifiés (`~0.5 s` sur A100), et maintenir un accumulateur pondéré `(n_prev * F_prev + n_new * F_new) / (n_prev + n_new)`.

#### [H6] Exceptions Python non interceptées dans `SafeASTExecutor` (crash mid-run en exploration)

- **Fichier & lignes** : `oracle/pysynth_env.py`, `SafeASTExecutor.run` (l. ~206–234), `_eval_call` (l. ~322–356), `_apply_binop` (l. ~365).
- **Preuve** :
    - `SafeASTExecutor.run` n'intercepte que `_ReturnSignal` et `_SandboxError`.
    - En exploration (`beam_explore=8`, `22 500` épisodes), le modèle générera inévitablement des appels comme `range(0, 5, 0)` (`ValueError` natif), `max([1, (2, 3)])` ou `sorted(zip(xs, xs))` / `min(1, [2])` (`TypeError` natif), ou `a = a + a` en boucle (explosion mémoire exponentielle car `ast.Add` sur listes ne borne pas la longueur). L'une ou l'autre tue immédiatement le processus GPU.
- **Correctif minimal** :
    - Dans `_eval_call` : vérifier `step != 0` pour `range`, vérifier que tous les éléments de `max`/`min`/`sorted` sont des `int`.
    - Dans `_apply_binop` (`ast.Add` sur `list`) : lever `_SandboxError("FuelExhausted", "ListTooLarge")` si `len(left) + len(right) > 512`.
    - Dans `SafeASTExecutor.run` : ajouter un garde-fou `except (TypeError, ValueError, ArithmeticError, RecursionError) as exc:` retournant `ExecResult(ok=False, error_type=type(exc).__name__, ...)`.

---

### MEDIUM (stabilité BF16, calibration, autograd, qualité expérimentale)

#### [M1] Précision BF16 dans `kl_vmf` et `z_agg` (`active_internalization.py`)

- **Fichier & lignes** : `oracle/active_internalization.py`, `AnytimeLoopWrapper.train_free_energy_with_state` (l. ~472) et `InternalizationConsolidator.compute_m_step_batch_loss` (l. ~667–677).
- **Symptôme** : Une fois `autocast(bf16)` activé dans `m_step`, `z_zero` et `z_post_star` sont en `bf16` ($\epsilon_{\text{mach}} \approx 7.8 \times 10^{-3}$). Le calcul `kappa_a * (1.0 - cos_sim)` avec `kappa_a ~ 200` amplifie l'erreur de quantification BF16 en bruit `±1.5 nats` et annule le gradient quand `cos_sim > 0.996` (arrondi à `1.0` en BF16).
- **Correctif minimal** : Caster explicitement `z_stack`, `z_zero`, `z_post_star`, `kappa_a` en `.float()` (`torch.float32`) avant `F.normalize` et `1.0 - cos_sim`.

#### [M2] ~180 synchronisations CUDA `.item()` par mini-batch dans `m_step`

- **Fichier & lignes** : `oracle/active_internalization.py`, `InternalizationConsolidator.m_step` (l. ~740–754).
- **Symptôme** : Le calcul de `last_orth_grad_ratio` appelle `.item()` sur `g2.sum()` et `(g2 * inv_f).sum()` pour chaque paramètre à **chaque mini-batch**, même quand `allow_expand=False`.
- **Correctif minimal** : Ne calculer `last_orth_grad_ratio` que si `allow_expand=True` (et uniquement sur la dernière itération de l'époque), en accumulant sur tenseurs GPU scalaires avec un seul `.item()` final.

#### [M3] Gradient du routeur `p_t` dans `AnytimeLoopWrapper` (`p_t -> 0` si pas de STE dans `_run_macro_varlen`)

- **Fichier & lignes** : `oracle/active_internalization.py`, `AnytimeLoopWrapper.train_free_energy_with_state` (l. ~452–469).
- **Symptôme** : `cost_b = self.lambda_c * (p_sum + k * rho_loop)` pénalise positivement `p_t`. Si `backbone._run_macro_varlen` ne propage pas de gradient utile de la NLL vers `p_t` (ex. via STE ou couplage différentiable de `aux.log_p`), `m_step` pousse monotoniquement le routeur vers `p_t -> 0` (effondrement du Macro sur `C1..C3`).
- **Correctif minimal** : Vérifier par un test `N0` que `p_t.grad` possède une composante négative venant de `nll_b` (ou ajouter un terme baseline/STE sur `aux.log_p` dans `train_free_energy_with_state` si `z_t` est purement discret).

#### [M4] Calibration initiale biaisée (`0` négatifs `Type I` dans `c0_cal`) + raccourci trivial en `Type III`

- **Fichier & lignes** : `oracle/bench_active_internalization_gpu.py`, `_extract_c0_features` (l. ~495–520) ; `oracle/pysynth_env.py`, `ProgramGrammar.generate` (`TypeIII`, l. ~534–545).
- **Symptôme** :
    1. En `C0`, tous les exemples `Type I` ont `passed=1.0` (aucun exemple `passed=0.0, is_unsat=0.0`) → `verifier_head` est sur-confiant (`c_head ≈ 0.99`) tant que `C1` n'a pas été consolidé, dégradant l'`ECE` initiale.
    2. En `Type III`, `u_conf = [1, 2, 3]` et `u_extra = [2, 4, 5]` sont toujours codés en dur → `bot_head` peut apprendre la signature constante `[1,2,3]` au lieu de la contradiction $f(u)=y_1 \neq y_2$.
- **Correctif minimal** :
    1. Dans `_extract_c0_features`, évaluer le modèle `C0` sur un petit lot de `Famille A` (ou de perturbations) pour enregistrer de vrais `passed = 0.0 / 1.0`.
    2. Dans `ProgramGrammar.generate("TypeIII")`, tirer `u_conf` et `u_extra` aléatoirement via `rng` (longueur 2–4, entiers `[-4, 7]`).

---

### MINOR

#### [m1] Garde-fou `if n_pts == 0:` placé après `z_f[0]`

- **Fichier & lignes** : `oracle/active_internalization.py`, `SphericalVMFSupport._init_centers_farthest` (l. ~148–160).
- **Correctif** : Déplacer `if n_pts == 0: raise ValueError(...)` en première ligne de la méthode.

#### [m2] Assertion manquante `len(heldout_inps) == 16` dans `ProgramGrammar.generate`

- **Fichier & lignes** : `oracle/pysynth_env.py`, `ProgramGrammar.generate` (l. ~615–636).
- **Correctif** : Ajouter une boucle de secours déterministe garantissant `len(heldout_inps) == 16` (`assert len(heldout_pairs_i) == 16`) pour que `verify_final` ne retourne jamais `False` par défaut de taille.

#### [m3] Mesure `ms_per_episode` sur CUDA sans `torch.cuda.synchronize()`

- **Fichier & lignes** : `oracle/bench_active_internalization_gpu.py`, `_run_episode` (l. ~493, ~631).
- **Correctif** : Une fois le batching `B_ep=64` en place, mesurer `ms_per_episode` sur `C4` avec `torch.cuda.synchronize()` autour de chaque batch d'évaluation (`elapsed_batch_ms / len(batch)`), condition indispensable pour rendre fiable le critère (a) `t3["ms_per_episode"] < t5["ms_per_episode"]`.

---

## Plan de déblocage avant run A100 (ordre recommandé)

1. **`oracle/pysynth_env.py`** : sécuriser `SafeASTExecutor` (**H6**), nettoyer `_AST_KEYWORDS` en primitives atomiques + `Famille E` compositionnelle (**B2**), randomiser `u_conf`/`u_extra` en `Type III` (**M4**).
2. **`oracle/active_internalization.py`** : corriger `compute_evoi("trace")` (**H3**), corriger le facteur `1/B` de `compute_fisher_diagonal` (**H5**), corriger `expand_if_stagnating` (alignement formes `replay_buffer`/`cal_records` + époque post-expansion, **B4**), forcer `float32` dans `kl_vmf`/`z_agg` (**M1**), ajouter `autocast(bf16)` (**B5**), supprimer les `.item()` par mini-batch (**M2**).
3. **`oracle/bench_active_internalization_gpu.py`** :
    - Passer au preset GPU puissances de 2 (`d_model=384, n_heads=6, d_s=64, d_key_micro=64, d_key_macro=128`, **B5**).
    - Implémenter le **batching d'épisodes (`B_ep=64`) sans `.item()` en boucle** + vrai beam search + saut `C1..C3` actif pour `T2` (**B1, H2**).
    - Passer `attempt=spec.initial_attempt` dès `turn=0` + ajouter `"oracle:"` dans `C0` (**B2**), supprimer les fuites `spec.distinguishing_input` et `sp.gold_code` (**B3**).
    - Câbler `AnytimeLoopWrapper.infer_equilibrium` en `T3` + aligner fit/query vMF (**H4**) et donner exactement la même calibration/Fisher/vMF à `T5` (**H1**).
4. **Dry-run de validation pré-run (`~30 s` sur A100)** : ajouter un test `N0-9` CUDA vérifiant : (i) forward+backward `fla` en BF16 sur `d_s=64, d_key_macro=128` + après `expand_meta_klein_heads(+2)`, (ii) `m_step` après expansion sur `replay_buffer` mixte sans crash, (iii) `verified_discovered > 0` sur un mini-cycle `C0 -> C1` (`Famille B`) de 32 épisodes, et (iv) débit mesuré `>= 150` épisodes/s en `B_ep=64`.

Une fois ces **5 Blockers** et **6 High** corrigés et le dry-run 30 s vert, ce sera **GO** pour le run complet A100 en **~3–5 min**.
