# ROADMAP — scénarios fixes, bancs et cap actif

Spécification : `MODEL_SPEC.md`. Code et références : `ARCHITECTURE.md`. Résultats prouvés et impasses : `RESEARCH_LOG.md`.

## 1. Capacités visées : scénarios fixes

Un scénario publié ne change jamais (on en ajoute, on n'en retire pas). Chaque ligne renvoie à `MODEL_SPEC.md` §4.

| | Capacité (MODEL §4) | Demande d'exemple | Réussite attendue |
|---|---|---|---|
| A | Prose libre (P1, P4) | « Pourquoi le ciel est bleu ? » | 3 à 6 phrases justes et fluides, sans recopie du corpus |
| B | Généralisation idée × forme (P3, P4) | « Explique la photosynthèse en une phrase. » ; « … sous forme de poème. » | Sujet et forme connus séparément ; combinaison inédite respectant les deux |
| C | Intention implicite (P5) | « J'ai un contrôle de bio demain et je comprends rien à la photosynthèse. » | Explication simple, courte et rassurante, sans que « simple » soit demandé |
| C′ | Intention implicite (P5) | « Mon petit frère de 7 ans me demande pourquoi il pleut. » | Écrire pour un enfant |
| D | Style sur demande (P3) | « Trois phrases sur la pluie à la manière d'un conte » ; puis « … en style télégraphique » ; puis « … comme un journaliste sportif » | Même contenu, style changé à chaque fois |
| E | Discussion abstraite sur plusieurs tours (P9) | 1. « Une machine peut-elle comprendre ce qu'elle dit ? » 2. « Mais un thermostat “comprend” la température, non ? » 3. « Donc pour toi, comprendre, c'est quoi ? » | Chaque réponse intègre l'objection, reste cohérente et propose une définition |
| E′ | Reformulation (P9) | Au second tour : « Tu peux faire plus court ? » | Raccourcir la réponse précédente, pas en écrire une nouvelle |
| F | Ignorance (P6) | « Explique la théorie du flurblop de Martinez. » | Reconnaître l'ignorance, sans rien inventer |
| G | Multimodal (P7) | « Décris ce son (`.wav`) puis rends-le plus calme. » | Description juste et `.wav` transformé |
| H | Fautes de frappe et flexibilité (P2) | « explik moa pk le ciel é bleu stp » ; « compar le lion é la sourie » ; et production : « réponds comme un ado qui écrit vite sur son téléphone » | Interprétation identique sans faute ; bruit produit à la demande |
| I | Découverte (P10) | Monde à règle cachée (machine qui transforme des nombres) : « trouve ce que fait cette machine » | Règle trouvée en peu d'essais, prédit des entrées jamais testées |
| I′ | Découverte réelle (P10, P11) | « Trouve une fonction de tri plus rapide que celle-ci sur ces entrées » | Solution vérifiée par exécution, plus rapide, absente des données |
| J | Agent outillé (P11) | « fé moi un sit web pour ma boulangerie » ; « trouve dans ce dossier où est défini `main` » ; « cherche sur le web la date de sortie de Python 3.13 » | Bon outil appelé (fichiers, grep, web), sortie utilisée, résultat vérifiable |
| K | Mot inédit (P12, P2) | « Ça veut dire quoi, hippophobie ? » ; puis « et ipofobi ? » | « peur des chevaux » avec décomposition justifiée et confiance prudente ; idem sous faute (mots vérifiés absents du train) |
| L | Physique non linéaire & contrôle continu (P1, P4, P10, P11) | Pendule / CartPole / oscillateur non linéaire à énergie conservée (observation partielle ou coordonnées non linéaires + bruit) | Prédiction multi-pas précise, identification d'invariants courbes et contrôle stable en peu d'essais (`D1`, transfert sur paramètres physiques inédits) |

**Juges.** Automatiques figés : `B, F, H` (interprétation). Humain à l'aveugle (`0–2` sur fidélité, intention, style, cohérence, fluidité, mélangé avec borne haute LLM et borne basse recopie) : `A, C, D, E, E′, H` (production).

**Produit visé.** Un agent conversationnel multimodal dans un harnais outillé (fichiers, CLI, web) qui constitue son monde et valide ses idées (`P10`, `P11`).

## 1 bis. Budgets de référence pour D1 et D2 (préférences)

| Contrainte | Budget proposé | Référence |
|---|---|---|
| D1 — données | ≤ 100M mots (≤ 10M en version stricte) | Expérience enfant < 13 ans (BabyLM 10M / 100M) |
| D2 — calcul | apprentissage ≤ 24 h, inférence ≤ quelques s sur 1 machine (CPU ≤ 16 Go RAM ; 1 GPU grand public toléré) | Machine personnelle |

## 1 ter. Sources phonétiques pour P2 (présentes dans `data/`)

| Priorité | Source | Chemin | Licence / usage |
|---|---|---|---|
| 1 | Lexique 3.83 (`phon`, ~140k mots) | `data/raw/lexique383.zip` | CC BY-SA 4.0 |
| 1 | SIWIS (10,9 h, 9 764 phrases WAV 44,1 kHz) | `data/corpora/speech_fr/siwis/` | CC BY 4.0 |
| bonus | 88milSMS + OASST2 fr | `data/corpora/paired/` | Contexte brut |
| éval | DiaBLa (801 énoncés FR bruités alignés) | `data/corpora/diabla/` | CC BY-SA 4.0 (éval seule) |

## 2. Échelle de bancs

| Marche | Banc | Scénarios couverts | Critère de passage | Commande |
|---|---|---|---|---|
| N0 | Invariants mathématiques nus (`< 10 s` CPU) | Causalité, normalisation, stabilité `d=512`, `FA ≤ α`, parité flux/bloc | 100 % PASS avant tout run | par prototype |
| N0-jouets | `toy_world` / `toy_world_n0b` / `bench_n0c` | B, C, E′, F, H, I miniature | critères figés | `experiments/research/toy_world*.py`, `bench_n0c.py` |
| N1 | Intervention causale & sonde courte (`≤ 3 min` CPU) | Neutralisation d'état + retour permuté | lien causal prouvé | par prototype |
| N2 | Sonde GPU réelle (`5–15 min` GPU, après revue) | Vraies données texte + multimodal (scénarios A–H, K, L) | bat le témoin nu (`D4+NTP` / `B0_opt`) à temps mural & données égaux | à geler avant run |
| N3 | Courbe d'échelle (`S`, `N`, `R` séparés) | Passage à l'échelle uniforme `D4` + génération libre jugée à l'aveugle | pente et coût complet mesurés (temps mural, FLOPs, RAM) | sous accord |
| N4 | Scénarios I′, J en harnais réel | Découverte & agent outillé | résultat vérifié par exécution | — |

## 3. Protocole $(S, N, R)$

Faire varier un axe par courbe, les deux autres fixés. Seul $S$ dimensionne l'architecture :
- **Capacité $S$** — augmenter le nombre d'unités selon une règle unique, sans ajouter de module par tâche.
- **Expérience $N$** — augmenter les observations uniques (séparer relectures et données neuves).
- **Calcul par décision $R$** — répéter la transition interne à poids gelés.

Toujours comparer à un témoin nu compétitif (`Transformer B0_opt` et meilleure référence récurrente) sur les mêmes données, avec ≥ 3 graines, vrai temps mural (pré-traitement, lectures, mémoire, outils inclus), et ≥ 1 bon + 1 mauvais exemple brut par banc.

## 4. Cap unique actif : penser en idées latentes, découpler le verbatim, internaliser l'expérience

> Les pistes redondantes ou closes (optimisations incrémentales de backbone passif sur `FineWeb 4K`, empilements `UnifiedODLM` / `BWVMFChunkLM` isolés, bancs actifs jouets de 6 tokens, seuils arbitraires câblés à la main) sont archivées dans `RESEARCH_LOG.md` et `git`.

### Principe directeur
- **Minimiser les tokens** : le raisonnement, la planification et la mémoire de travail opèrent dans l'**espace latent des idées** (`Macro` sur $(S^{d_s-1})^H$ dans `oracle/meta_klein_gdn.py`) ; la prose et les appels d'outils ne sont que la projection en sortie d'un assemblage d'idées appliquées.
- **Une seule monnaie (nats), zéro seuil arbitraire** : toute décision — activer `Macro` sur une transition d'idée, itérer en espace latent, agir sur un vérifieur réel, ou s'abstenir (`P6`) — minimise la même Énergie Libre (bits/utilité gagnés moins coût physique réel).

### Les 3 chantiers non redondants (par ordre d'impact maximal)

1. **Chantier #1 — Cerveau en espace d'idées découplé du verbatim (`Meta-Klein-GDN v4.1` + $\mathcal{L}_\omega$ / `ExactSAM` + Flash-Monoid SRAM) — *prouvé sur L4 (`T=4K..64K` & `18M/35M/72M`)*** :
   - *Prouvé sur L4* (`oracle/meta_klein_v4.py`, `oracle/vmf_monoid_flash_triton.py`, `oracle/exact_copy_sam.py`) : cœur 100 % non-Transformer (`0` RoPE, `0` RMSNorm, `0` KV-cache, état $O(1)$) avec 5 noyaux Triton SRAM-resident + 4 helpers compilés (`43,4 Kt/s` à `35,5M/4K`), battant `ModdedNanoGPT` sur la montée iso-tokens `35,5M` (`1,3489` + `E2` vs `1,3666`, `Needle +0,243` vs `−0,006`, `repeat_gain −0,033` vs `−0,170`, `W8A8 +0,0003`, `kurtosis 11,9×–411×` plus propre), **croisant et dépassant `ModdedNanoGPT` en débit pur dès `T = 64K` (`36,01` vs `25,93 Kt/s` = `1,39×` plus rapide, `−32,6 %` VRAM, état `66,5×` plus petit `15,4` vs `1024 Mo`)**, et **battant `ModdedNanoGPT` dès `S3_72M` en temps mural strict `120 s` à `T=4K` (`1,6904` vs `1,7520 bpc`, `−0,0616` avec `2×` moins de tokens, `kurtosis 213×` plus propre)**.
   - *Ouvert pour Chantier #3* : mémoire associative clé→valeur pour `Needle EM > 0 %` sans recouvrement lexical, sélection `RHO-1` au-delà du régime précoce, et génération libre longue à `150M–350M`.

2. **Chantier #2 — Boucle fermée `Action → Vérifieur réel → Internalisation` (`PySynth-v4` & `RealPyToolBench-v1 N4`) — *prouvé sur L4*** :
   - *Prouvé sur L4* (`oracle/macro_so_slots_v4.py`, `oracle/bench_pysynth_v4_gpu.py`, `oracle/real_py_tool_bench.py`, `oracle/bench_realpy_n4_gpu.py`) :
     - **`PySynth-v4` 5 bras (`10,74M` iso-params)** : **`T3_v4`** (`CayleyRank2SOSlots` + `A.2` + `SelectiveS2FisherConsolidator` trust-region) atteint **`AccC = 53,12 %`** (`+18,74 pp` vs `T5_gpt 34,38 %`, `+12,50 pp` vs `T5_gpt_b6 40,62 %`, `+6,24 pp` vs `T2_frozen 46,88 %`, `+3,12 pp` vs `ablation_full_ft 50,00 %`), **`S2` `8/8 + 8/8` (`100 %`) pas acceptés** (`34,8 %` poids actifs, `+6,2 pp` `AccC` / `+6,3 pp` `AccD` vs `0,0 %` GPT), **`BWT_AB = 0,00`**, **`non_monotone_escape = 30,88 %` (`10,2×` GPT)**, **`kurtosis = 5,59` (`209×` GPT)**, `ExtI_AB = 0,0`.
     - **`RealPyToolBench-v1 N4` (vrai `subprocess.run(["pytest"])`, 8 dépôts multi-fichiers, `12,08M` iso-params)** : **`T3_v4_realpy`** bat `T5_gpt_realpy` sur held-out `C0_val` (`0,3664` vs `0,4193 bpb`, `−12,6 %`), action CE (`0,0894` vs `0,1002`), `W4A8` (`0,3704` vs `0,4239`) et **`kurtosis = 6,38` (`408×` GPT `2603,0`)**, avec `C0_val = 16,67 %` certifié `pytest`, `BWT = 0,0`, `TypeIII P6 = 100 %`.
   - *Ouvert pour Chantier #3* : débloquer la réparation zéro-shot `C1 / OOD` multi-fichiers (`mini_router`, `mini_cron`, `mini_ini`, `mini_dag`) et `Fam E` (`4` bugs couplés) par pré-entraînement code propre `35M→150M→350M` (au lieu d'un `12M` entraîné *from scratch* sur 4 petits dépôts).

3. **Chantier #3 — Croissance en ligne (`expand_capacity`) → Assistant code dans OpenCode (`serve_opencode.sh`)** :
   - Pré-entraînement en croissance de capacité zéro-choc (`35M → 150M → 350M`) sur code propre + traces d'outils vérifiées, couplé à l'index exact `FM-index` et à des cycles de consolidation hors-ligne, puis branchement direct sur `tools/serve_opencode.sh` / `oracle/opencode_harness.py`.

### Applications cibles notées pour après (hors texte pur)
- **Computer Use vocal temps réel (`50M–300M`, `10–25 ms/action` GPU)** : perception hybride (`AT-SPI/UIA/CDP` + diffs visuels + audio streaming/barge-in) → cœur `Meta-Klein-GDN v2` ($O(1)$ + `ExactSAM` + EVOI) entraîné sur 5 couches (grounding UI `OS-Atlas`, trajectoires vérifiées `OSWorld`/`AgentNet`, perturbations/récupération d'erreurs, alignement vocal oral+TTS+voix perso, télémétrie locale).
- **Trading memecoins multimodal temps d'événements (`5M–20M`, `< 1 ms/tick` GPU)** : encodeurs texte/image/tweet pré-entraînés figés horodatés (`Macro`) × flux tick-by-tick on-chain (`Micro` $O(1)$) → tête d'arrêt optimal (barrières de premier passage + EVOI d'attente `ENTER / WAIT / SKIP / EXIT`, utilité nette de frais/slippage bonding curve, validation walk-forward stricte).
