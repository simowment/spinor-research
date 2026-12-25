# ARCHITECTURE — code actif et chiffres mesurés

Un fait = un endroit : specs dans `MODEL_SPEC.md`, scénarios/bancs dans `ROADMAP.md`, synthèse/impasses dans `RESEARCH_LOG.md`. Chaque chiffre cite sa commande.

## 1. Carte réelle du code actif (2026-12-21)

```text
oracle/                                projet uv PyTorch/NumPy — troncs actifs, bancs & témoins
├── core_gdn_muon.py, core_fast_gdn.py, core_gdn_state.py,
│   core_msshkda.py, core_engram_py5.py                Couches GDN/Muon & mémoires partagées
├── uclm_v3.py, uclm_hybrid_npm.py, uclm_speculative.py,
│   uclm_nonparam.py, uclm_lang*.py, uclm_gpu_scale.py,
│   uclm_agent_cli.py, eval_all_benchmarks.py          Tronc UCLM v3 + hybride SA-IS + CLI
├── d4_unified.py                                      Prototype unifié D4 (`Sym(256)` + Flash-WY + Fixed-Share)
├── gated_fixed_point_loop.py, polyphase_loop.py       Cœurs bouclés gâtés & tête Polyphase (`Kraft = 1`, `epistemic_jsd`)
├── agi_core.py (+ test_agi_core.py)                   Tronc unifié `AGICore` (Phase 1 direct / Phase 2 Polyphase + VNM `P5/P6`)
├── proto1_fast_latent.py (+ test_proto1_fast_latent.py) Proto 1 vitesse & latent (`B0_clean`, `B0_Gstack`, `B0_Engram`, `B0_ScCpc`, micro-bench `Tangent-Muon`)
├── proto2_svgp_efe.py (+ test_proto2_svgp_efe.py)       Proto 2 épistémique actif (`SVGP-FS-EFE`, Scénarios `I`/`L`, suite LM OOD + `p5_clarification` VNM)
├── data_cleanup.py (+ test_data_cleanup.py)             Filtre `FineWeb-2 FR` propre (EN/spam/U+FFFD) + `Byte-BPE` avec `bpe_dropout` natif (`tokenizers<1`)
├── opencode_harness.py (+ test_opencode_harness.py)     Harnais OpenCode multi-tours persistant (auto-jugement `<done>`/`<abstain>`, 0 vérificateur externe, 8 tâches)
├── o1_memory_runtime.py (+ test_o1_memory_runtime.py)   Runtime `O(1)` PyTorch (`RingKvCache`, `TttFkAdapter` §4.2, `BayesProbationMemory2L`, `O1AgentRuntime`)
├── o1_openai_proxy.py (+ test_o1_openai_proxy.py)       Proxy OpenAI `O(1)` drop-in (`Ring-Window + Bayes_2L`, 0 VRAM extra) pour `Qwen4-35B-A3B` & `opencode`
├── householder_wy.py (+ test_householder_wy.py)         Cœur souverain Phase 2 `D4` (`Householder-WY` $O(d)$, $\beta\in[0,2]$, $n_h\in\{1,2,4\}$, Triton `2+2` `ReWY` + `fla` auto)
├── looped_spinor_wy.py (+ test_looped_spinor_wy.py)   Ablation Phase 2B `D4` (`SO(2)` co-rotatif, $\Pi_{\mathcal{M}}$, boucle Gilbert–Mann, `Glial`, hybride `C1`, diagnostics `W8A8`)
├── fast_optim.py                                      Optimiseur `L1` (Muon batché + EMA vectorisée)
├── bench_polyphase_prose_gpu.py,
│   bench_polyphase_speed_run1.py, bench_n2_unified.py,
│   bench_agi_core_gpu.py, bench_v2_fast_active_gpu.py,
│   bench_v3_clean_opencode_gpu.py,
│   bench_phase2_householder_gpu.py,
│   bench_phase2b_spinor_wy_gpu.py                     Bancs GPU (prose, Run 1 `L1–L4`, `N2`, `AGICore`, v2, v3, Phase 2 & Phase 2B `Spinor-WY`)
├── spec_suite_harness.py, bench_*.py                  Bancs d'évaluation (`SpecSuite`, flux, mémoire, transfert, SQLite)
├── model_hbcto_ptw.py (+ ptw_beff.c), model_tgbkpy.py,
│   model_pert*.py, prose_*.py                         Prototypes & témoins de comparaison (références conservées)
└── exp_t92_p{1..5}_*.py                               Sondes locales N0/N1 de la campagne T92

experiments/research/                  piliers stdlib + bancs figés (0 NN, 0 LLM)
├── causal_os_pillar.py                Pilier 1 : agent causal OS lifted + MixedBOCPD (B7) + dialogue D3/P2/P6/IG
├── ast_dialogue_pillar.py             Pilier 2 : guide Markdown -> AST Python exécutable + dialogue actif IG
├── phonetic_channel.py                Canal phonétique bayésien P2 (Lexique 3.83)
├── canonical_trie_kn5.py              Socle CanonicalPrefixTrie (bijection UTF-8 exacte, Kraft = 1)
├── toy_world.py, toy_world_n0b.py     Bancs figés N0 / N0b
├── bench_p12.py, bench_n0c.py         Bancs figés P12 (mots inédits) et N0c (règles cachées AST)
├── scenarios/                         Scénarios figés N2 (`H_demandes_tapees.tsv`)
└── results/                           Preuves JSON mesurées (`*.json`)

coremind/                              substrat hérité (`38/38` tests invariants dans `tests/`)
reviews/                               audits mathématiques & revues pré-GPU (`t92_synthesis.md`, ...)
outputs/                               checkpoints GPU (`checkpoints/`), scripts Colab (`colab/`, incl. `run_v2_fast_active_gpu.py`)
tools/                                 utilitaires (`build_research_prompt.py`, `fetch_data.sh`)
```

## 2. Chiffres de référence mesurés (non poussés à l'optimal)

| Référence | Système | Résultat mesuré | Commande | Statut |
|---|---|---|---|---|
| **Prose `D1` FR** (`49,2 Mo`, 2 ép. T4, 3 gr.) | **`core_gdn_muon.py`** (`13,16 M`, état `384 Ko`) | **`0,8010 ± 0,0031`** bpc brut, **`0,7712`** stream `128k` (vs `RoPE 0,8963`) | `uv run --project oracle python -u oracle/core_gdn_muon.py --epochs 2` | mesuré |
| **Tronc `UCLM v3`** (`S=512`, `590 Mo` A100) | **`uclm_v3.py`** / **`uclm_hybrid_npm.py`** | `FR 1,2851` (`1,2993` hyb. `1 Go`), `HE+ 0,6907`, `GSM8K 0,7913`, **`BWT=0,0`**, **`P6 hall=0,0`** | `uv run --project oracle python -u oracle/uclm_v3.py --n0-only` | mesuré |
| **Prototype `D4`** (`N0-1..N0-5`) | **`d4_unified.py`** | **`5/5 PASS`** : Flash-WY `C=64` exact, `Sym(256)` (`0,0` fuite `E_lex`), `Kraft=1`, état $O(1)$ | `uv run --project oracle python -u oracle/d4_unified.py --n0-only` | mesuré |
| **Duel prose `D2` A100** (`10 Mo`, `60 s`, 3 gr.) | **`polyphase_loop.py`** / **`bench_polyphase_prose_gpu.py`** | **`Looped_Gated 1,8829`** (`+8,0 %` vit.) & **`Polyphase 1,8869`** (`ECE 0,0345`, `JSD AUROC 0,7142`) vs `B0_opt 1,9283` bpc *(gain vitesse = artefact `MuonAdamW` eager, corrigé par `fast_optim.py`)* | `uv run --project oracle python -u outputs/colab/run_polyphase_prose_gpu.py --preferred-gpu A100,H100,L4 --seeds 0,1,2 --wall-s 60 --eval-steps 200,400,800 --train-mb 10 --val-kb 256 --max-wall-s 1800 --out experiments/research/results/bench_polyphase_prose_gpu.json` | mesuré |
| **Run 1 vitesse `L1–L4` A100-80GB** (`64 Mo`, `60 s`, `seed=0`) | **`fast_optim.py`** / **`bench_polyphase_speed_run1.py`** (`bench_polyphase_speed_run1_gpu.json`) | **`BPE_V8192_B0_opt 1,4994 bpc`** (`1 265 Ko/s`, `2,95 Go` VRAM, `DiaBLa P2 1,9711`) vs `Poly_coda0 1,6034` (`ECE 0,0114`, `JSD AUROC 0,7261`, `5,25 Go`) ; `L2` `0,383 Go` (`Δloss=0,0`) ; `L3` `−0,293 bpc` & `3,17×` VRAM | `uv run --project oracle python -u outputs/colab/run_polyphase_speed_run1_gpu.py --out experiments/research/results/bench_polyphase_speed_run1_gpu.json` | mesuré |
| **Banc `N2` Volets 2–4 A100** (3 gr., `1055 s`) | **`bench_n2_unified.py`** (`bench_n2_v234_gpu.json`) | `V2` : `B0_opt_MM` domine (`14,0 s`, `ece_n 0,142`) ; `D4_ProdCode_D5` `keff 0,873` ; `V3` : compaction eager `0,96–1,04×` ; `V4` : `Bayes_2L` `BWT -0,150` vs `-0,425` | `uv run --project oracle python -u outputs/colab/run_n2_unified_gpu.py --volets 2,3,4 --out experiments/research/results/bench_n2_v234_gpu.json` | mesuré |
| **Unified `AGICore` L4 — 4 piliers** (`128 Mo`, `360 s`, `f_sw=0,65`, `seed=0`) | **`agi_core.py`** / **`bench_agi_core_gpu.py`** (`bench_agi_core_gpu.json`, `run_agi_core_gpu.py`) | Duel (`35,4M`, `V=8192`) : `P1` (`234 s`) **`1,4507`** vs `B0 1,4678` (`−0,0171`), fin `360 s` `1,4448` (`+0,0223`) vs `B0 1,4225` (`6,47` vs `3,41 Go`, `155,55 s` recompile `P2`, `JSD AUROC 0,737`, `DiaBLa P2 1,8805` vs `1,8509`) ; OOD `R1..R8` : `1,4425..1,5480` (`adapt_tol=0,10` saturé à `max`) ; Mémoire `Bayes_2L` vs `Naive_1L` : `after_noisy 0,7125` vs `0,4000` (`BWT −0,0375` vs `−0,3125`, intacts `B7 0,6875`) ; `VNM P5/P6` (2 tours) : **`U=+0,2388`**, `F1=0,7692`, `err=17,5 %` vs `B0_VNM` (`−0,15`, `0,7273`, `25,0 %`) | `uv run --project oracle python -u outputs/colab/run_agi_core_gpu.py --out experiments/research/results/bench_agi_core_gpu.json` | mesuré |
| **Banc v2 A100-SXM4-80GB** (`FineWeb-2 FR` `159,9 Mo`, `T=1024`, `150 s/bras`, `929,36 s`, `seed=0`) | **`proto1_fast_latent.py`**, **`proto2_svgp_efe.py`** / **`bench_v2_fast_active_gpu.py`** (`bench_v2_fast_active_gpu.json`, `v2_fast_active_gpu.log`) | `B0_clean` (**`45,0 %` MFU**, `1,6759`, `DiaBLa 1,4095`) ; **`B0_Gstack` gagnant (`1,27×`/`1,42×`, `1,6700`, `DiaBLa 1,4048`, `d4=0,533`)** ; `B0_Engram` KILL (`0,75×`, *lazy-trunk* `+0,1356`) ; `B0_ScCpc` KILL (`-0,0013` bruit) ; `Tangent-Muon` KILL (`10,3×–27,6×` plus lent que dense compilé, `max_orth_err=0,0075`) ; `SVGP-FS-EFE` Scénario `I` PASS (`disc=8`, `tv=0,075` vs `entropy=1,0`, `b7=1` pas, `bwt=+0,0022`) mais KILL sur prose FR gelée (`OOD F/A=1,013`, `H(p) 0,805 >> SVGP 0,422`) | `uv run --project oracle python -u outputs/colab/run_v2_fast_active_gpu.py --out experiments/research/results/bench_v2_fast_active_gpu.json` | mesuré |
| **Banc v3 L4 `Clean + Curriculum + OpenCode`** (`160 Mo`, `T=1024`, `240/360 s`, `seed=0`) | **`data_cleanup.py`**, **`opencode_harness.py`**, **`bench_v3_clean_opencode_gpu.py`** (`bench_v3_clean_opencode_gpu.json`, `v3_gstack_opencode.pt`) | `Gstack_Raw` (`240 s`, `455` pas) : `1,2964 bpc`, `DiaBLa 1,4935`, `d4=0,4573`, `OC 0,00` ; `Gstack_Clean` iso (`240 s`, `510` pas) : `1,2928` (`1,025×` excl / `1,251×` incl compile) ; **`Gstack_Clean_Curr_OC` (`360 s`, `700` pas)** : **`1,2729 bpc`**, `DiaBLa 1,4955`, **`d4=0,7605`** (fin des boucles `....`/CJK), `OC self_done=0,50 / p6_abstain=0,50 / valid_tc=0,00` (`0,29` ép.) | `uv run --project oracle python -u outputs/colab/run_v3_clean_opencode_gpu.py --out experiments/research/results/bench_v3_clean_opencode_gpu.json` | mesuré |
| **Runtime `O(1)` produit (`N0` CPU)** | **`o1_memory_runtime.py`** & **`o1_openai_proxy.py`** | `RingKvCache` `mem(260)==mem(4096)==66 560 B` (`diff=0,0`) ; `TTT-FK` `kraft_err=1,19e-7`, `causal=0,0`, rare `-12,44` bits ; `Bayes_2L` + proxy HTTP `48,6 Ko → 2,36 Ko` (`20,5×`), `50/50` faits 1-shot après `100` `Noisy TV`, `5/5` `B7`, `45/45` intacts ; live `Qwen4-35B-A3B` RX 7600 : VRAM plate `6876→6791 MiB`, `9/12` vs `0/12` stock | `uv run --project oracle python -u oracle/o1_memory_runtime.py --n0-only && uv run --project oracle python -u oracle/o1_openai_proxy.py --n0-only` | mesuré |
| **Phase 2 `Householder-WY` ($O(d)$) vs `ModernTransformer` L4** (`31,4M` iso-params, `FineWeb-2 FR` propre, `T=1024/4096`, `120 s`, `seed=0`) | **`householder_wy.py`** / **`bench_phase2_householder_gpu.py`** (`bench_phase2_householder_gpu.json`, `phase2_householder_run3_gpu.log`) | **Opérateur** : `1,08×` vs FA2 à `T=4096`, **`1,86×` à `T=8192`** (parité `Gate 5` Triton `2+2` & `fla` PASS `<=0,0064`). **Duel `T=4096` (`120 s`, 0 couche Transformer)** : **`HouseholderWY_nh1` bat `ModernTransformer` partout** : **`1,6886` vs `1,8011 bpc` brut (`−0,1125`!)**, **`1,7867` vs `1,8629` EMA**, **`1,6387` vs `1,7127` + `TTT-FK` (`−0,0825` gratuit)**, **`DiaBLa P2 2,0356` vs `2,1212`**, `d4=1,0000`, état `O(1)` **`1,141 Mo` (`56,1×` à 4K / `448,9×` à 32K)**. À `T=1024` : `ModernTransformer 1,4228` vs `WY 1,5077` (`208` vs `162` pas). `$S_5$ L=512` constructif `512/512` (`100 %`). | `uv run --project oracle python -u outputs/colab/run_phase2_householder_gpu.py --wall-1k-s 120 --wall-4k-s 120 --s5-steps 0 --out experiments/research/results/bench_phase2_householder_gpu.json` | mesuré |
| **Phase 2B `Spinor-WY` ablation A100-SXM4-80GB** (`30,8–31,8M`, `T=4096`, `120 s`/bras, `1278,77 s`, `seed=0`, `120` paires `DiaBLa`) | **`looped_spinor_wy.py`** / **`bench_phase2b_spinor_wy_gpu.py`** ([`bench_phase2b_spinor_wy_gpu.json`](experiments/research/results/bench_phase2b_spinor_wy_gpu.json), `phase2b_spinor_wy_gpu.log`) | **`A0_base_wy` retenu** : **`1,3581 bpc`** (`456` pas, `263,3 ms/st`, `1,2969` + `TTT-FK`, rare `1,6228`, `P2 1,8200`, `Needle +0,0148 bits`, `w8a8_d=0,0041`, `d4=0,9795`, état `1,14 MiB`). `A1_spinor_k1` : `1,4041` (`+0,0460`, `285,6 ms/st = 1,085×`, `P2` **`1,6635`**, `early −0,0102 / late +0,0499`, `Pi_M/w_o <= 2,0`, `ff_down=113,0`, `w8a8_d=0,0028`). `A2_loop_k3` : `1,4920` (`261` pas, `K=3/4/6 = 1,5129/1,5142/1,5293`, `perm +1,5942`, `d4=0,9426`). `B1_light23` : `1,4967` (`244` pas, rare `1,8227`, `B1+TTT-FK Needle +1,5469 bits / em=0,0`). `B2_pure0` : `1,5721` (`217` pas, rare `1,9404`, `P2 2,0055`, `w8a8_d=0,0001`, `d4=0,8074`). `C1_hybrid15_1` : `1,4890` (`251` pas, `Needle −0,0271 bits`, `10,15 MiB` KV+état). `Glial` < `H(p)` (`ID −0,050..−0,082`, `NvN 0,486..0,504`). Réplique L4 W1 (`bench_phase2b_spinor_wy_l4_w1.json`) concordante. | `uv run --project oracle python -u outputs/colab/run_phase2b_spinor_wy_gpu.py --preferred-gpu A100 --max-wall-s 2400 --wall-s 120 --seq-len 4096 --seed 0 --out experiments/research/results/bench_phase2b_spinor_wy_a100.json` | mesuré |
| **Bornes 0-NN (`R1` / `§3`)** | **`causal_os_pillar.py`**, **`ast_dialogue_pillar.py`**, **`prose_speech_action.py`** | OS `100 %` 0-shot (`23,2` pas), AST `99,3 %` (`−36,1 %` q. `IG`), parole `60/60 B4` (`0 %` halluc.) | `uv run python -u experiments/research/causal_os_pillar.py --seeds 20 --seed-offset 300` | mesuré |
| **Invariants hérités** | `coremind/` + `tests/` | `pytest` **`38/38 PASS`** | `uv run pytest -q` | mesuré |

## 3. Dettes & alignement

1. **Choix unique avant tout nouveau code** : voir `ROADMAP.md` §4 — aucun nouveau prototype partiel tant qu'un seul tronc sobre (2–3 équations `D4`) n'est pas choisi et poussé à son régime optimal sur vraies données GPU face à `B0_opt`.
2. **Checkpoints non versionnés** : `oracle/checkpoints/` et `outputs/checkpoints/` ignorés par git ; `coremind/` hérité conservé pour ses `38` tests invariants.
