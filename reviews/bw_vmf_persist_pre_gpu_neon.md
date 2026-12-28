# Audit pré-GPU (Neon) — Expérience 1 (`T4_bw_vmf_persist_fp`)

## Verdict : **`FIX_BEFORE_GPU`**

L'architecture de la passe `r=1` + cache différenciable `r>=2` et l'algèbre du noyau Triton `HAS_HIST_GRAD` sont solides, **mais 1 bug `HIGH` avéré dans `forward_adaptive`** (qui corrompt silencieusement l'évaluation adaptative pour `B > 1`) et **1 point `HIGH` critique à verrouiller dans `_BWVMFCRPAutogradFn.forward`** (`ctx.set_materialize_grads(False)`) doivent être corrigés avant le run A100. Les correctifs prennent < 15 lignes.

---

## 1. Indexation, signe de `d_k_hist`/`d_v_hist` et autograd PyTorch

### Validé — Indexation et signe (`OK`)

- **Convention pré-écriture** : en forward, `k_hist[t] = K_{t-1}` et `v_hist[t] = V_{t-1}` (`j < t`). En backward (`for t in range(T - 1, -1, -1)`), `step_md` pointe sur l'index `(t, bh, offs_m, offs_d)` dans un tenseur contigu `(T, BH, M, D_H)`, aligné 1-à-1 avec `d_kh_c` / `d_vh_c` (`oracle/bw_vmf_crp.py:1208, 1215`).
- **Position dans la boucle Triton (`oracle/bw_vmf_crp.py:980-981, 992-993`)** :
    - `dV_out = dV_out + tl.load(DV_hist_grad_ptr + step_md).to(tl.float32)` est appliqué **après** la mise à jour `dV_out = D_v[:, None] * dV_out + a_t[:, None] * dy_t[None, :]` (les lignes suivantes `982–984` n'utilisent plus `dV_out`, uniquement `d_D_v` et `d_w_v`).
    - `dK_out = dK_out + tl.load(DK_hist_grad_ptr + step_md).to(tl.float32)` est appliqué **après** `dK_out = A[:, None] * dS_K + dK_prev_y` (les lignes suivantes `994–996` n'utilisent plus `dK_out`, uniquement `dS_K`).
    - À la sortie de l'itération `t`, `dK_out` vaut bien $\frac{\partial L}{\partial K_{t-1}} = \frac{\partial L}{\partial K_{\text{prev}}} + \frac{\partial L}{\partial k\_\text{hist}[t]}$ (signe `+`), et à `t = 0` la contribution `d_k_hist[0]` remonte proprement dans `d_keys_init`. Miroir exact de `bw_vmf_crp_backward_ref:635-640`.
- **Alias `ctx.save_for_backward` + `.view(...)` (`oracle/bw_vmf_crp.py:1153-1159`) (`OK`)** :
    - `k_hist` / `v_hist` sont alloués en `NoGradMode` à l'intérieur de `forward` et ont un `TensorImpl` distinct de `kh_v` / `vh_v` (qui reçoivent `grad_fn` à la sortie de `Function.apply`).
    - Aucun cycle de référence sur `grad_fn`, zéro copie mémoire (partage de `StorageImpl`), et aucune mutation in-place en aval dans `build_cache` ou `_read_attention_from_cache`.

### **[HIGH — À vérifier / corriger]** `ctx.set_materialize_grads(False)` dans `_BWVMFCRPAutogradFn.forward` (`oracle/bw_vmf_crp.py:1062–1159`)

- Le diff ne montre pas les lignes `1065–1149` de `_BWVMFCRPAutogradFn.forward`. **Si `ctx.set_materialize_grads(False)` n'y est pas déjà présent**, PyTorch applique son comportement par défaut (`materialize_grads=True`).
- **Conséquence critique** : lorsque `kh_v` et `vh_v` ne sont pas utilisés dans la loss (`T3` où `return_history=False`, ou `T4` à `k=1`), PyTorch matérialise `d_k_hist` et `d_v_hist` en **tenseurs denses de zéros FP32 `[T, B, H, M, d_h]`** (~92 Mo × 2 = **184 Mo/couche** alloués pour rien à `B=32, T=44, H=4, M=64, d_h=64`) au lieu de `None`.
- Pire : `has_hist_grad = (d_k_hist is not None) or (d_v_hist is not None)` vaudrait **toujours `True`**, rendant la branche Triton `HAS_HIST_GRAD=False` inatteignable (jamais testée même dans `_check_triton_parity_cuda` !) et ralentissant `T3`.
- **Correctif** : vérifier sa présence et, s'il manque, ajouter en tête de `_BWVMFCRPAutogradFn.forward` :
  ```
  ctx.set_materialize_grads(False)
  ```

---

## 2. Triton 3.x / pression registres / SMEM (`_bw_vmf_crp_bwd_kernel`)

- **Shared Memory (`OutOfResources`) : risque nul (`OK`)**. Avec `num_stages=1`, les `tl.load(DV_hist_grad_ptr + step_md)` et `tl.load(DK_hist_grad_ptr + step_md)` sont des chargements globaux vers registres (hors `tl.dot`), soit **0 octet de SMEM supplémentaire**.
- **Pression registres / spill (`OK`, surcoût marginal)** :
    - À `M=64, D_H=64, num_warps=8` (256 threads/bloc), une tuile `[64, 64]` FP32 occupe 16 registres/thread.
    - Les deux `tl.load` sont immédiatement réduits dans `dV_out` / `dK_out` (durée de vie nulle), et interviennent juste après la mort de `V_prev` (ligne `977`, libérant 16 regs) puis de `K_new` et `dK_prev_y` (lignes `990–991`, libérant 32 regs).
    - `HAS_HIST_GRAD: tl.constexpr` est plié à la compilation Triton 3.x sans surcoût pour `T3` (à condition que `set_materialize_grads(False)` soit actif).
    - `step_md` est déjà en `int64` (`bh = tl.program_id(0).to(tl.int64)`).

---

## 3. Boucles `forward_equilibrium`, `forward_adaptive` et `read_from_cache`

### **[HIGH — Bug confirmé]** `mask` jamais recalculé dans `forward_adaptive` (`oracle/bw_vmf_crp.py:2125, 2139`)

```
mask = halted.view(bsz, *([1] * (st.ndim - 1)))  # <-- calculé UNE SEULE FOIS (halted = tout False !)
        st = torch.where(mask, st, nxt)
        ...
        for step in range(2, k_max + 1):
            if bool(halted.all().item()):
                break
            nxt = self._run_read_only_iter(st, x0, caches)
            vel_all = _select_query_vel(self._vel_sq(nxt, st).sqrt(), query_pos)
            vel_steps.append(torch.where(halted, torch.zeros_like(vel_all), vel_all))
            st = torch.where(mask, st, nxt)  # <-- mask est TOUJOURS False !
```

- **Impact** : dès que `B > 1` et que les exemples du batch s'arrêtent à des pas différents, `st[b]` des exemples déjà arrêtés (`halted[b] == True`) continue d'être écrasé par `nxt[b]` jusqu'à `max(k_used)` (ou `k_max`). `k_used` enregistre le bon pas d'arrêt, mais les logits retournés proviennent d'un état futur faux.
- **Correctif exact** (lignes `2125–2140`) :
  ```
  # À r=1, halted est tout False :
        st = nxt
        if 1 >= k_min:
            newly = (~halted) & (vel_all < eps_halt)
            if bool(newly.any().item()):
                halted = halted | newly
                k_used = torch.where(newly, torch.full_like(k_used, 1), k_used)
        for step in range(2, k_max + 1):
            if bool(halted.all().item()):
                break
            nxt = self._run_read_only_iter(st, x0, caches)
            vel_all = _select_query_vel(self._vel_sq(nxt, st).sqrt(), query_pos)
            vel_steps.append(torch.where(halted, torch.zeros_like(vel_all), vel_all))
            mask = halted.view(bsz, *([1] * (st.ndim - 1)))
            st = torch.where(mask, st, nxt)
  ```
- Ajouter un test `N0` dans `test_12` vérifiant la parité `forward_adaptive(batch)` vs `forward_adaptive(item_par_item)` avec `B=4` et un `eps_halt` qui arrête les exemples à des `k_used` distincts.

### Validé — `forward_equilibrium` (`warm > 0`) (`OK`)

- **`k_iters=7, grad_iters=6` (`active=6, warm=1`)** :
    - `r=1` s'exécute avec grad (caches vivants), `st_1` est détaché.
    - Boucle `no_grad` : `range(warm - 1) = range(0)` (0 itération).
    - Boucle active : `range(6)` exécute `r=2..7` (`1 + 0 + 6 = 7` itérations exactes).
    - À `step_idx = 5` (`r=7`) : `logits_prev = readout(st_6)`, `vel_sq_prev = sq_6` (avec grad), `logits = readout(st_7)`, `vel_sq_last = sq_7` (avec grad).
- **`k_iters=8, grad_iters=6` (`active=6, warm=2`)** :
    - `r=1` avec grad (caches vivants, `st_1` détaché) -> `r=2` en `no_grad` (`range(1)`) -> `r=3..8` avec grad (`1 + 1 + 6 = 8` itérations exactes).
    - `logits_prev` à `r=7`, `vel_sq_prev = sq_7` (grad), `logits` à `r=8`, `vel_sq_last = sq_8` (grad).
- Les cas limites `active=0`, `active=1`, `warm=0` et `k_iters=1` sont également cohérents.

### Validé + vigilance VRAM — `read_from_cache` / `build_cache`

- **Biais `d_K` (`OK`)** : `build_cache` recalcule `dk_live_hist = (kf * (kf @ p_det)).sum(-1).clamp_min(_EPS)` en gardant le graphe autograd sur `kf` (`k_hist`), exactement comme `use_live_dk=True` et `read_from_state`. Le gradient w.r.t. `k_hist` reste donc bien normalisé sur l'ellipsoïde (zéro biais de norme, et slots vides `K_m = 0` clampés proprement sans `NaN`).
- **Fuite `BF16` (`OK`)** : `build_cache`, `_read_attention_from_cache` et `read_from_state` exécutent les produits matriciels et la normalisation sous `torch.autocast(..., enabled=False)` en FP32, puis recadrent vers `self.w_o.weight.dtype`.
    - **[MINOR]** Ajouter `.float()` sur `self.tau_values()` aux lignes `1677` et `1715` (`tau = self.tau_values().float().view(...)`) par cohérence défensive avec `bw_vmf_crp_scan_ref:284`.
    - **[MINOR]** `log_c = torch.log(cache.c_hist.clamp_min(_LOG_EPS))` est recalculé à chaque boucle `r=2..K` ; négligeable mais pré-calculable dans `BWVMFCRPCache`.
- **VRAM à `B=32, T=44, H=4, M=64, d_h=64, k=8, grad=6` (`OK` en training, `[MEDIUM]` en eval)** :
    - **Training** : `T4` consomme **~3× moins de VRAM que `T3`** (~1,1–1,3 Go pour `L=2`, ~2,1–2,4 Go pour `L=4`, contre ~3,4 / 6,7 Go pour `T3`), car les historiques `(k_hist, v_hist, p_hist)` (~280 Mo/bloc) ne sont sauvés qu'une fois à `r=1` et partagés par les 6 passes `read_only` (~16 Mo/passe/bloc).
    - **[MEDIUM — Vigilance eval `no_grad`]** : contrairement à `T3` qui utilisait `SAVE_HIST=False` (0 Mo) en `no_grad`, `T4` matérialise les caches `k_hist, v_hist, p_hist` pour tous les `L` blocs simultanément pendant l'évaluation (`K=40`, OOD). À `B_eval=256, T=80, L=2, H=4`, cela représente ~8,1 Go (confortable sur A100 40/80 Go), mais monterait à ~26 Go si `B_eval=512, T=128, L=2`. S'assurer que `eval_sets` reste à `B_eval <= 256` (ou chunker si besoin).

---

## 4. Protocole `bench_bw_vmf_clrs.py` et `inspect_diagnostics`

- **[MEDIUM] Branche `no_grad` + `return_history=True` non couverte par `_check_triton_parity_cuda` (`oracle/bench_bw_vmf_clrs.py:175–235`)** :
    - Le bloc ajouté teste uniquement `bw_vmf_crp_scan_with_history_triton` avec `requires_grad=True` (chemin `_BWVMFCRPAutogradFn.apply`).
    - La branche `needs_grad=False, return_history=True` dans `_run_scan_triton:1353–1422` (utilisée par toute l'évaluation `T4` : `K40`, OOD, `forward_adaptive`, `inspect_diagnostics`) n'est pas couverte.
    - **Correctif** : ajouter 6 lignes dans `_check_triton_parity_cuda` :
      ```
      with torch.no_grad():
          _, _, h_ref_ng = bw_vmf_crp.bw_vmf_crp_scan_with_history_ref(
              q0, k0, v0, g0, b0, a0, t0, st0, use_live_dk=True
          )
          _, _, h_tri_ng = bw_vmf_crp.bw_vmf_crp_scan_with_history_triton(
              q0, k0, v0, g0, b0, a0, t0, st0
          )
      fwd_hist_ng = max(float((a - b).abs().max().item()) for a, b in zip(h_ref_ng, h_tri_ng, strict=True))
      ```
      et ajouter `or fwd_hist_ng >= 1e-4` dans le garde-fou ligne `233`.
- **[MEDIUM — Vérification hors-diff] Appel à `inspect_diagnostics` dans `_train_eval_one` (`oracle/bench_bw_vmf_clrs.py:385–418`)** :
    - Les 13 clés de `diag_acc` correspondent exactement 13/13 aux clés retournées par `inspect_diagnostics`.
    - Vérifier dans les lignes non-diffées `385–418` que le déclenchement de `inspect_diagnostics` teste `isinstance(..., bw_vmf_crp.BWVMFCRPLoopedLM)` et **non** `arm == "T3_bw_vmf_crp_fp"` (sinon `T4` enregistrerait des listes vides).
- **Mesure `r=1` vs `r=k_eval` dans `inspect_diagnostics` (`OK` + notes `[MINOR]`)** :
    - Le comptage des boucles est exact pour `k_iters=1`, `k_iters=2` et `k_iters > 2`, autant en mode persistant (`T4`) que non-persistant (`T3`).
    - **[MINOR]** `mean_g_*` / `mean_used_slots` pointent désormais sur `r=1` (avant ce diff, ils mesuraient `r=k_eval` pour `T3`) — pertinent pour `T4`, mais penser à comparer les anciens logs `T3` avec `rk_*`.
    - **[MINOR]** En `T4`, `rk_g_edge`/`rk_g_query` sont contre-factuels (les portes d'écriture ne sont pas appliquées à `r>=2`), tandis que `rk_a_null` reflète bien la masse d'attention nulle réelle ; noter aussi que `a_null.mean()` moyenne sur tous les tokens `0..T-1` (incluant `t=0` où `a_null = 1.0` et les 36 tokens d'arêtes), ce qui dilue le signal sur les tokens requêtes.

---

## 5. Checklist avant `GO` sur A100

| Priorité | Fichier | Action |
| --- | --- | --- |
| **HIGH** | `oracle/bw_vmf_crp.py:2125,2139` | Recalculer `mask = halted.view(...)` dans la boucle `for step in range(2, k_max + 1):` de `forward_adaptive` + test `B=4` hétérogène |
| **HIGH** | `oracle/bw_vmf_crp.py:1062–1159` | Vérifier / ajouter `ctx.set_materialize_grads(False)` dans `_BWVMFCRPAutogradFn.forward` |
| **MEDIUM** | `oracle/bench_bw_vmf_clrs.py:175–235` | Ajouter le test `no_grad` (`fwd_hist_ng < 1e-4`) dans `_check_triton_parity_cuda` |
| **MEDIUM** | `oracle/bench_bw_vmf_clrs.py:385–418` | Vérifier que `inspect_diagnostics` n'est pas filtré sur `arm == "T3_bw_vmf_crp_fp"` |
| **MINOR** | `oracle/bw_vmf_crp.py:1677,1715` | Ajouter `.float()` sur `self.tau_values()` |

Une fois ces 4 premiers points verrouillés et les tests `N0` relancés, c'est **GO** pour A100.
