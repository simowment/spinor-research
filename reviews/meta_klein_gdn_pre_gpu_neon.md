# Audit Pré-GPU Adversarial — `Meta-Klein-GDN` (`M1_meta_klein_gdn` & `T8_meta_klein_gdn_fp`)

## Verdict : **NO-GO** (2 Blockers + 1 High à corriger avant lancement A100 — correctifs légers ~35 lignes)

Le cœur algorithmique (RBW exact, bicanal `Canal 1` / `Canal 2`, `R_seg` vectorisé sur `ignore_index=-100`, stabilité FP32 `F.logsigmoid`, contrat `fla` varlen + mise à jour finale rang-1 différentiable, lecture `read_only` sans matérialiser `[M, H, d_s, D_macro]`, décodage co-mobile `O(1)` à `0 FLOP` Macro quand `z_t = 0`, routage optimiseur) est **sain et propre**.

En revanche, **2 défauts bloquants** sur le chemin GPU (`torch.compile` `xg==0` et VRAM `_chunked_ce_per_token`) et **1 défaut High** sur les paliers `buckets` à l'échelle Prose 4K vont soit casser l'invariant `xg == 0`, soit consommer 1–2 Go de VRAM inutile et fragmenter l'allocateur CUDA dès le pas 1.

---

## Findings classés par sévérité

### [BLOCKER 1] `torch.compile` (`xg == 0`) cassé par la forme dynamique `[1 + M_real, H, d_s]` de `delta_table` en entrée de `_zoh_broadcast`

- **Localisation** : `oracle/meta_klein_gdn.py` — `_run_macro_varlen`, `_build_delta_table`, `_zoh_broadcast`, `_forward_trunk` (`st_dec_in = self._zoh_broadcast(st_enc, aux.z_t, delta_table)`).
- **Analyse** :
    - `_run_macro_varlen` et `_build_delta_table` sont décorés `@torch.compiler.disable`, mais `_zoh_broadcast` est tracé par TorchDynamo.
    - À la sortie de `_build_delta_table`, `delta_table` a une forme dynamique `[1 + M_real, H, d_s]` où `M_real = z_t.sum()` fluctue stochastiquement (`torch.bernoulli`) à chaque micro-batch.
    - Le warmup (`xw`) compile la continuation (`_zoh_broadcast` → `_run_dec` → `_hidden_from_state`) avec une garde statique `delta_table.shape[0] == 1 + M_warmup`. Dès le premier micro-batch d'entraînement (`M_1 != M_warmup`), la garde échoue et déclenche une recompilation Dynamo (**`xg >= 1` garanti**, avec re-spécialisation additionnelle si `M_real ∈ {0, 1}`).
    - De plus, enchaîner deux méthodes `@torch.compiler.disable` séparées (`_run_macro_varlen` puis `_build_delta_table`) induit 2 graph breaks au lieu d'un seul.
- **Correctif minimal** :
  Fusionner la frontière dynamique (`_run_macro_varlen` + `_build_delta_table` + l'indexation ZOH `index_select`) dans **une seule** méthode `@torch.compiler.disable` renvoyant `delta_bc` de forme **strictement statique `[B, T, H, d_s]`**, et laisser `exp_sphere(st_enc, delta_bc)` compilé :
  ```
  @torch.compiler.disable  # type: ignore[untyped-decorator]
  def _run_macro_to_delta_bc(self, st_enc: Tensor, z_t: Tensor, log_p: Tensor) -> Tensor:
      pack = self._run_macro_varlen(st_enc, z_t, log_p, output_final_state=False)
      delta_table = self._build_delta_table(pack.st_macro_real, pack.u_k)
      bsz, seq_len = int(st_enc.shape[0]), int(st_enc.shape[1])
      z_long = z_t.long()
      seg_id = torch.cumsum(z_long, dim=1)
      k_per_seq = z_long.sum(dim=1)
      offset_b = F.pad(torch.cumsum(k_per_seq[:-1], dim=0), (1, 0), value=0)
      idx_bt = torch.where(seg_id > 0, offset_b.unsqueeze(1) + seg_id, 0)
      return delta_table.index_select(0, idx_bt.reshape(-1)).view(
          bsz, seq_len, self.n_spheres, self.d_sphere
      )
  ```
  Dans `_forward_trunk` :
  ```
  delta_bc = self._run_macro_to_delta_bc(st_enc, aux.z_t, aux.log_p)
  st_dec_in = exp_sphere(st_enc, delta_bc)
  ```
  → **1 seul graph break**, frontière 100 % statique `[B, T, H, d_s]`, **`xg == 0` garanti**, et `exp_sphere` fusionné par Inductor avec `dec_blocks[0]`.

---

### [BLOCKER 2] `_chunked_ce_per_token` matérialise l'intégralité des `[B, T, V]` FP32 `log_softmax` dans le graphe autograd (1.0–2.0 Go VRAM)

- **Localisation** : `oracle/bench_bw_vmf_prose_n2_gpu.py`, lignes 164–174 (`_chunked_ce_per_token`).
- **Analyse** :
    - La boucle `for s in range(0, n, ck):` calcule `F.cross_entropy(F.linear(fh[s:s+ck], hw).float(), ..., reduction="none")` **sans** `torch.utils.checkpoint` ni `autograd.Function` custom.
    - Or `F.cross_entropy` conserve le tenseur `log_softmax` **en FP32** de forme `[ck, V]` (`2048 × 8192 × 4 B = 64 Mo`) pour chaque chunk dans le graphe autograd jusqu'à `backward()`.
    - Sur Prose 4K (`B=8, T=4096, V=8192`, 16 chunks), les 16 tenseurs restent simultanément résidents en VRAM : **`16 × 64 Mo = 1 024 Mo`** (et **`2 048 Mo`** à `B=16` sur A100-80GB) — exactement le coût VRAM de la matérialisation `[B, 4096, 8192]` FP32 qu'on voulait éviter.
- **Correctif minimal** :
  Envelopper chaque chunk avec `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` (pic VRAM réduit de **1 024 Mo → 64 Mo**) :
  ```
  def _ce_chunk_per_token(h_c: Tensor, hw: Tensor, t_c: Tensor) -> Tensor:
      lg = F.linear(h_c, hw)
      return F.cross_entropy(lg.float(), t_c, ignore_index=-100, reduction="none")
  def _chunked_ce_per_token(h: Tensor, hw: Tensor, tgt: Tensor, ck: int = 2048) -> Tensor:
      """Calcule `ell [B, T]` par chunks sans retenir `[B, T, V]` FP32 en autograd."""
      fh, ft = h.reshape(-1, int(h.shape[-1])), tgt.reshape(-1)
      n = int(ft.numel())
      parts: list[Tensor] = []
      for s in range(0, n, ck):
          hc, tc = fh[s : s + ck], ft[s : s + ck]
          if torch.is_grad_enabled() and (hc.requires_grad or hw.requires_grad):
              parts.append(
                  torch.utils.checkpoint.checkpoint(
                      _ce_chunk_per_token, hc, hw, tc, use_reentrant=False
                  )
              )
          else:
              parts.append(_ce_chunk_per_token(hc, hw, tc))
      return torch.cat(parts, dim=0).reshape_as(tgt)
  ```

---

### [HIGH 3] `MetaKleinGDNConfig.buckets` plafonné à `8192` alors que `M_real ≈ 16 384–32 768` au démarrage de Prose 4K

- **Localisation** : `oracle/meta_klein_gdn.py` — `MetaKleinGDNConfig.buckets` et `_choose_bucket`.
- **Analyse** :
    - En Prose 4K, `B=8, T=4096` (`BT = 32 768`) ou `B=16, T=4096` (`BT = 65 536`). À l'initialisation (`b_gate = 0.0`, `p_t ≈ 0.50`), `M_real ≈ 16 384` (40GB) voire `32 768` (80GB), bien au-delà de `8192`.
    - `_choose_bucket` tombe alors systématiquement dans le fallback `((m_real + 63) // 64) * 64`, changeant `M_pad` à chaque micro-batch (`16256, 16384, 16448, ...`), ce qui annule l'intérêt du Dummy Tail Bucket, fragmente le CUDA Caching Allocator et risque des miss d'autotune Triton/FLA[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGYxe1NGpi-jICmDW2cuoqO5PZiPdIqBkD5bOjj13-UouHZGAT5s3pMq15AN-Pikq3n9256EHHowoQCFqnSFxXuyAxlV858zjoc-Yl_nkuJsz7IpyfbE9ecz9xatVD0DEtaMEww2HystDP_Xil-OTIQ1g%3D%3D)].
- **Correctif minimal** :
  Étendre les paliers par défaut (multiples de 64, surcoût de padding ≤ 1.33×) :
  ```
  buckets: tuple[int, ...] = (
      64, 128, 256, 512, 1024, 2048, 4096, 8192,
      12288, 16384, 24576, 32768, 49152, 65536,
  )
  ```

---

### [MEDIUM 4] 6 synchronisations GPU→CPU `.item()` + 1 sync `nonzero()` par micro-batch dans `compute_loss_from_per_token_nll`

- **Localisation** : `oracle/meta_klein_gdn.py` — `compute_loss_from_per_token_nll` (`end_b, end_t = is_seg_end.nonzero(as_tuple=True)` et les 6 appels `.item()` sur `p_t`, `loss_nll`, `h_p`, `loss_sf`, `loss_base`, `loss_fe`).
- **Analyse** :
    - Appelée à **chaque micro-batch** (`for _ in range(ga):`) juste avant `torch.autograd.backward(loss)`, cette fonction provoque 6 stalls CUDA séquentiels pour transférer 6 scalaires (soit 24–48 syncs par step si `ga = 4..8`), plus une sync sur `nonzero()`.
- **Correctif minimal** :
  Regrouper les 6 métriques en **un seul** transfert (ou exposer `return_metrics: bool = True` pour ne synchroniser qu'au dernier micro-batch / aux pas de log) :
  ```
  vals = torch.stack(
      (loss_nll, p_t.mean(), h_p.mean(), loss_sf, loss_base, loss_fe)
  ).detach().float().cpu().tolist()
  nll_v, p_mean, ent_v, sf_v, base_v, fe_v = vals
  ```
  (Optionnellement, si `torch.use_deterministic_algorithms` n'est pas activé, remplacer `nonzero()` par `p_end = torch.zeros((bsz, seq_len + 2), ...); p_end.scatter_(1, torch.where(is_seg_end, seg_id, seq_len + 1), p_cum)` : zéro sync, zéro collision sur les slots valides `0..seq_len`).

---

### [MEDIUM 5] Preflight CUDA `fla` varlen uniquement mono-chunk (`K_b < 64`), sans test `pad == 0` ni `K_i == 1`, et filtrage silencieux des `.grad is None`

- **Localisation** :
    - `oracle/bench_bw_vmf_prose_n2_gpu.py`, lignes 1433–1473 (`_check_meta_klein_gdn_fla_varlen_parity_cuda`).
    - `oracle/bench_bw_vmf_clrs.py`, lignes 536–574 (`_check_meta_klein_gdn_fla_varlen_clrs_cuda`).
- **Analyse** :
    - Avec `m_pad = 64` et `cu = [0, 17, 48, 64]` (ou `[0, 18, 44, 64]`), toutes les séquences ont une longueur `< 64` (1 seul chunk Triton). La propagation d'état **inter-chunks** sous `cu_seqlens` (pourtant critique sur Prose 4K où `K_b ~ 500–2048` et sur CLRS `K_b > 64`), ainsi que les cas limites `K_i == 1` et `pad == 0`, ne sont jamais testés en preflight.
    - Le filtre `if xr.grad is not None and xt.grad is not None` dans la compréhension `bwd_rel` masquerait silencieusement un gradient manquant (`None`).
- **Correctif minimal** :
    - Tester `m_pad = 256, cu = [0, 1, 75, 210, 256], n_active = 3` (couvre `K_i = 1`, multi-chunks `74` & `135`, et Dummy Tail `pad = 46`) + une seconde passe `pad == 0` (`m_pad = 192, cu = [0, 75, 192], n_active = 2`).
    - Remplacer le filtre `if` par `assert xr.grad is not None and xt.grad is not None, f"grad None sur {name}"` avant de calculer `bwd_rel`.

---

### [MINOR 6] `gamma_macro` paramétré en 4D `(1, 1, H, 1)` au lieu de 1D `(H,)`

- **Localisation** : `oracle/meta_klein_gdn.py` — `MetaKleinGDNLM.__init__` (`self.gamma_macro = nn.Parameter(torch.ones((1, 1, self.n_spheres, 1), dtype=torch.float32))`).
- **Analyse** : `gamma_macro` est systématiquement reshaped en `.view(1, h, 1)` dans `_build_delta_table` et `step_decode`, tandis que `raw_tau_out` juste au-dessus est en 1D `(H,)`. Le déclarer 4D expose inutilement ce vecteur de `H` scalaires à toute heuristique `p.ndim >= 2` (dans `BoundsMuonAdamW.__init__` avant déplacement par `_ProseMuonAdamW`, ou tout futur script).
- **Correctif minimal** : `self.gamma_macro = nn.Parameter(torch.ones((self.n_spheres,), dtype=torch.float32))`.

---

### [MINOR 7] Cohérence `warm == 1` dans `forward_equilibrium` & vérification amont de `g_omega_values()`

- **Localisation** : `oracle/meta_klein_gdn.py` — `MacroKleinGDNLayer.g_omega_values` et `MetaKleinGDNLM.forward_equilibrium`.
- **Détails** :
    1. Lorsque `k_iters = 7, grad_iters = 6` (`warm = 1`, régime exact CLRS), `if warm > 1:` est faux : `st_cur` issu de `r = 1` n'est pas détaché, donc l'autograd traverse les 7 itérations au lieu de 6 (`r = 1` + 6 pas `read_only`). Sans danger (et `S_macro` doit rester dans autograd de toute façon), simplement à noter si l'on attendait strictement `grad_iters` itérations.
    2. Sur `CLRS` (`k_iters >= 2`), à `r >= 2` les 6 tokens query relisent `S_macro` qui contient leur propre écriture pondérée par `c_k` (issue de `r = 1`), créant un léger recouvrement Canal 1 / Canal 2 sur ces 6 tokens uniquement (Prose `k_iters = 1` reste à **zéro double-comptage strict**).
    3. **Vérification rapide à confirmer dans `oracle/klein_gdn.py`** (hors diff fourni) : s'assurer que `KleinGDNLayer._rot_cos_sin` appelle bien `self.g_omega_values()` (et non `torch.sigmoid(self.raw_omega)` directement) pour que `omega_mask[-1] = 0.0` force effectivement la tête DC à `0.0` exact dans la rotation (même si `raw_omega[-1] = -20.0` donne déjà `~2e-9`).

---

## Points validés (RAS)

1. **RBW + Bicanal (Prose `k_iters=1`)** : Décalage à droite + zéro sur `seq_starts` exact (aucune fuite inter-séquences ni wrap-around gradient via `torch.where(keep_mask, torch.roll(...), 0.0)`), positions `Loxo-Rel` par séquence active (`pos_varlen`), `c_k = 1 + log_p - sg(log_p)` exclusivement sur les écritures `beta_eff, g_eff`, `h_hat.detach()` dans `CausalIdeaRouter`, `F.logsigmoid` FP32 anti-NaN, `R_seg` exact sans collision de scatter même avec `ignore_index=-100`.
2. **Contrat `fla` varlen CUDA** : `B == 1`, `cu_seqlens` `int64` CUDA, filtrage `active_b` (aucune séquence de longueur 0), Dummy Tail isolé sur toutes les couches Macro (`real_mask` + `c_write_pad=0`), `scale=1.0`, `use_qk_l2norm_in_kernel=False`, transposition `final_h[:n_active].transpose(-1, -2)` `(K, V) -> (V, K)` + mise à jour rang-1 différentiable exacte sur `last_idx` avec `k, v, beta, g` non décalés et `index_copy` vers `bsz`[[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQFfchOfiGXGaZSyvd15tqvlzJ2RQK2QxYUhkfDIZb0bg61q6njaotlZoxDannWVbQi_GBBVUQivpvV8CzSkMt8Zj0T7DrT2ifV7rvqGc3nw7b3GmRAcHYxizpvHfX3Z2-1N8HyC3FiSsF1Mhp_QfQyfYFH_KWCtGNFw1oFmuG0yGVeutB9H9g%3D%3D)][[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEKdS_rksck1ws_oGJPVHFe7Iaxz2HCNVBJhz5EMTGhslMwX1ya517ueodC-LRnt2wIe3VtCZOd9jp9oIwR1RoI6FEzjl-_hhc-2Aizz_GbJo-OUUJmsuTgXVrjXSZRJ6H5CvSsqN_YXKB5is0KzmwHx5ueLuU353tPDmZIvz4mz9U1cNNZEhRL-YDuEz_kJ-2u61s%3D)].
3. **Absence de matérialisation `[M, H, d_s, D_macro]`** : `forward_rbw_read_only` padde `q` en `[B, K_max, H, D_macro]` et utilise un `einsum` batché sur `s_macro [B, H, V, K]`.
4. **Parité `step_decode` & routage optimiseur** : Rotation co-mobile exacte `M_rot = M @ R(1)` avant lecture RBW, `0 FLOP` Macro quand `z_t = 0`, ZOH exact, et routage complet de `.router.*`, `.gamma_macro`, `w_gates`, `p_rkhs`, `raw_omega` dans `_ProseMuonAdamW` et `_build_clrs_optimizer`.

---

## Plan d'action minimal pour passer **GO**

1. Appliquer **Blocker 1** (`_run_macro_to_delta_bc` unique `@torch.compiler.disable` retournant `delta_bc [B, T, H, d_s]` statique).
2. Appliquer **Blocker 2** (`checkpoint(..., use_reentrant=False)` dans `_chunked_ce_per_token`).
3. Appliquer **High 3** (étendre `buckets` jusqu'à `65536`), puis idéalement **Medium 4** (1 seul `.tolist()` au lieu de 6 `.item()`) et **Medium 5** (preflight multi-chunk `m_pad=256` + `pad==0` + `assert grad is not None`).
4. Relancer la suite CPU `N0` + 1 smoke test rapide → **GO A100**.
