### Verdict : **NO-GO** (4 bugs bloquants avant GPU)

Les mathématiques des 4 noyaux Triton (`K1`, `K23`, `B1`, `B2` : signes, transpositions, Schur 4×4, scan `dS`, `dL/dA/dbeta/dg`, dtypes `tl.dot`) sont **exactes**, le budget VRAM L4 24 Go tient (~10–12 Go pic en Stage 2 `nh2`, ~5 Go en Stage 3 `T=4096`) et le temps total est estimé à ~15.5 min (≤ 18 min) une fois corrigé.
En revanche, **4 bugs bloquants** (1 crash compilation Triton garanti, 1 corruption silencieuse de strides si `H=1`, 2 bugs majeurs de benchmark/équité dans la boucle d'entraînement, 1 risque critique de fuite train/val) imposent un **NO-GO** immédiat.

---

### 1. Audit `oracle/householder_wy.py` (Triton `2+2`)

- **[BLOQUANT — CRASH TRITON] Slicing 2D illégal `cols[0, :]` dans `_solve_tril_16x16_fp32`** :
    - Ligne : `t_row = tl.where(cols[0, :] == i, 1.0, t_row)`
    - En Triton, `tensor.__getitem__` n'accepte que `None` et `:` (zéro indexation entière) : cela plante à la compilation (`ValueError: unsupported tensor index: 0`)[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEvU7YVU0j2FH5G-Mzpxd5E6AlJPqXMjHUmZ5ihkfpoQsbK5iMzZlBXPBK0ZV9QilbEq0zcwZaR-Sc2We3vli_pVqjAc7B7O9l7L8TYvAOr_wwdaQ-jbrgq17mOC2lINgT5dWgOb_klNYvurs-dpCQ46s0fvrAvUcTlqokW9iNgdxljMA%3D%3D)].
    - **Correctif** : remplacer par `t_row = tl.where(offs == i, 1.0, t_row)`.
- **[BLOQUANT — CORRUPTION SILENCIEUSE] Strides `stride(1)` fragiles dans `_HouseholderWYTritonFn`** :
    - Passer `q_bf.stride(1)` (partagé pour `q_bf, k_bf, v_bf, y_out, dy_bf`) suppose `stride(0) == n_heads * stride(1)` et des strides identiques entre tenseurs.
    - En PyTorch, `is_contiguous()` **ignore le stride des dimensions de taille 1** : si `B > 1` et `H == 1` après un `.transpose(1, 2)` (cas typique d'un tenseur `(B, T, 1, 64).transpose(1, 2)` déjà en `bf16`), `.to(bf16).contiguous()` est un **no-op** qui conserve `stride(1) == 64` au lieu de `T * 64` → corruption silencieuse inter-batch.
    - **Correctif** : aplatir explicitement en 3D/2D `(bh, ...)` avant le lancement :
      ```
      q_bf = q.to(torch.bfloat16).contiguous().view(bh, seq_len, 64)
      k_bf = k.to(torch.bfloat16).contiguous().view(bh, seq_len, 64)
      v_bf = v.to(torch.bfloat16).contiguous().view(bh, seq_len, 64)
      b_f = beta.to(torch.float32).contiguous().view(bh, seq_len)
      g_f = g.to(torch.float32).contiguous().view(bh, seq_len)
      s0_f = s0.to(torch.float32).contiguous().view(bh, 64, 64)
      ```
      Passer `q_bf.stride(0), q_bf.stride(1), q_bf.stride(2)` (idem `b_f`, `s0_f`, `t_mat.view(bh, n_chunks, 64, 64)`, et `dy_bf`, `ds_f` dans `backward`), puis `.view(bsz, n_heads, ...)` au retour.
- **[DURCISSEMENT FORT] Overflow `tl.exp(big_g[:, None] - big_g[None, :])` hors triangle causal** :
    - Pour `g_t < -1.4` sur un chunk de 64 tokens, le triangle supérieur a `big_g[i] - big_g[j] > +88.7` → `+inf` dans `tl.exp` (puis `inf * 0 = NaN` dans `K1` avant `tl.where`).
    - **Correctif** : masquer **avant** `tl.exp` dans `K1`, `K23`, `B1`, `B2` :
      ```
      d_le = tl.where(mask_le, tl.exp(tl.where(mask_le, big_g[:, None] - big_g[None, :], 0.0)), 0.0)
      ```
      (idem pour `mask_lt`).
- **[VÉRIFICATION APPELANT `householder_wy`]** :
    - S'assurer que la partie tronquée après `if not can_triton:` pad bien `seq_len` au multiple de 64 avant `_HouseholderWYTritonFn.apply` (car Stage 1 `DeltaNet_beta01` utilise `seq_len=32` et `DiaBLa P2` a des longueurs arbitraires).
    - Encapsuler `_HouseholderWYTritonFn.apply(...)` dans une fonction utilitaire décorée `@torch.compiler.disable` (ne pas décorer la classe `autograd.Function` directement) pour permettre la compilation de `HouseholderWYLM`.
- **Synthèse maths / syntaxe Triton** : `tl.cumsum`, `tl.sum` (y compris `axis=None` en 2D[[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQFSBcgiRX03M54vcaimPCzxtEqsPcYc4akj_SF71k_IzvXxPwUOUZNUoBm6BxIvjC4NuUOLDFtvvVNJvc0jCtYy13vKM1yDFKj9NdnkMEG7mckIIq4Axnp7ofRSal8hWyc89XKcgOwOwkMZoUww)]), `tl.trans`, `tl.dot(..., input_precision="ieee")`, types de variables portées par boucles (`s_mat`, `ds_mat` en `fp32`), dtypes des opérandes `tl.dot` (`bf16 × bf16 → fp32`), signes et transpositions de `K1/K23/B1/B2` → **OK**.

---

### 2. Audit `oracle/bench_phase2_householder_gpu.py`

- **[BLOQUANT — FAUSSAGE TEMPS MURAL & LR] Bug `compile_s` dans `_train_one_arm`** :
    - Le warmup initial tourne **avant** `t_start = time.perf_counter()`, mais ajoute sa durée à `compile_s`. Ensuite la boucle calcule `elapsed = time.perf_counter() - t_start - compile_s`.
    - Conséquence : `elapsed` démarre **négatif** (`-init_compile_s`), offrant `init_compile_s` secondes d'entraînement gratuites, bloquant le warmup LR à `prog=0.0` pendant toute cette période, et faussant `wall_excl`, `ms_per_step` et `tok_per_s`.
    - **Correctif** : séparer `init_compile_s` (avant `t_start`) et `mid_compile_s` (uniquement la bascule Gstack après `t_start`), puis utiliser `elapsed = time.perf_counter() - t_start - mid_compile_s` et rapporter `compile_s = init_compile_s + mid_compile_s`.
- **[BLOQUANT — INÉQUITÉ + BYPASS `torch.compile` + DOUBLE `lm_head`]** :
    1. `run_model.forward_logits_and_hidden(...)` sur un `OptimizedModule` (`torch.compile(m)`) passe par `__getattr__` et **contourne totalement `torch.compile`** (exécution 100% eager même pour `ModernTransformer`)[[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEUiOu7Ncv_FGp-Nxyr3sXdfNsU49Kp59oW3XGqyBnE9ZJkrjuylCdS7pF-RVQxEyu9tpFnykPh5rArn5AzBuh4cRTjbOuP2JN8Nr4d1NiqtmdIQZIsrQpyX7-NTHbaJrPwHYPvyw%3D%3D)].
    2. `forward_logits_and_hidden` calcule et alloue `[B, T, V]` (~536 Mo à `B=32, T=1024`) pour le jeter immédiatement (`_, h_out = ...`) avant que `_compute_chunked_ce` ne recalcule `F.linear(h_out, model.head.weight)`.
    3. `_compile_or_keep` excluait `HouseholderWYLM`, ce qui serait inéquitable dès que la compilation est réellement active.
    - **Correctif** :
          - Ajouter `forward_hidden(self, idx)` sur `Proto1LanguageModel` et `HouseholderWYLM` (sans `self.head`).
          - Envelopper dans un module minimal `_HiddenTrunk(model)` dont `forward(x)` appelle `self.m.forward_hidden(x)` et compiler `run_hidden = torch.compile(_HiddenTrunk(model))` pour **les deux architectures** (avec `@torch.compiler.disable` sur le wrapper `_apply_householder_wy_triton`).
          - Appeler `h_out = run_hidden(batch[:, :-1])` (vrai `forward` compilé, zéro matmul `lm_head` redondant).
- **[MINEUR / HYGIÈNE VRAM]** :
    - Vérifier que `ModernTransformerLM` dans Stage 1 accepte `seq_len=512` (`max_seq_len >= 512`).
    - Libérer explicitement `del run_model, opt, ema` avant d'allouer `big_model` lors du switch Gstack, et appeler `gc.collect(); torch.cuda.empty_cache()` entre bras.

---

### 3. Audit `outputs/colab/run_phase2_householder_gpu.py`

- **[BLOQUANT — RISQUE DE FUITE `train` / `val`]** :
    - `_build_bundle` lit `135_000_000` octets depuis `FINEWEB_START_BYTE` et `3_000_000` octets depuis `FINEWEB_VAL_START_BYTE` **sans aucune assertion de disjonction**. Si `FINEWEB_VAL_START_BYTE - FINEWEB_START_BYTE < 135_000_000` (très probable si les constantes proviennent d'un slice v3 plus petit), `val_blob` est inclus dans `train_blob`.
    - De plus, `clean_fineweb2_fr` déduplique `train` et `val` séparément, sans déduplication croisée `val \ train`.
    - **Correctif** :
          1. Forcer et asserter la disjonction d'octets :
            ```
            train_read_bytes = 135_000_000
            val_read_bytes = 3_000_000
            val_start = max(FINEWEB_VAL_START_BYTE, FINEWEB_START_BYTE + train_read_bytes + 1_000_000)
            file_size = raw_path.stat().st_size
            assert val_start + val_read_bytes <= file_size, "val dépasse la taille du corpus"
            ```
            (ou si `FINEWEB_VAL_START_BYTE + val_read_bytes <= FINEWEB_START_BYTE`, l'asserter explicitement).
          2. Filtrer `clean_val_docs` contre le set de hash SHA-256 des documents de `clean_train_docs` et asserter `len(val_text.encode("utf-8")) >= 262_144`.
- **`CODE_FILES` & `delete_runtime`** :
    - Tous les modules importés directement par `bench_phase2_householder_gpu.py` sont dans `CODE_FILES`.
    - `with _allocate_runtime(...) as runtime:` garantit bien `delete_runtime` même en cas d'exception.

---

### Checklist exacte pour passer en `GO`

1. `oracle/householder_wy.py` : remplacer `cols[0, :]` par `offs` ; aplatir `(B, H, ...)` → `(bh, ...)` et utiliser `.stride(0)` ; masquer avant `tl.exp` dans `K1/K23/B1/B2` ; exposer `forward_hidden` + wrapper `@torch.compiler.disable` autour de `_HouseholderWYTritonFn.apply`.
2. `oracle/bench_phase2_householder_gpu.py` (et `proto1_fast_latent.py`) : exposer `forward_hidden`, compiler `_HiddenTrunk` pour `ModernTransformer` **et** `HouseholderWYLM`, corriger `init_compile_s` vs `mid_compile_s`.
3. `outputs/colab/run_phase2_householder_gpu.py` : asserter la disjonction stricte d'octets `train`/`val` + déduplication croisée `clean_val_docs` contre `clean_train_docs`.
4. Relancer `--n0-only` en local avant soumission Colab.
