### Verdict : **GO** (0 bug High, 0 bug Medium)

Le diff est mathématiquement exact, cohérent entre PyTorch ref / Triton fwd / Triton bwd / `read_from_cache` / `read_from_state` / `step_decode`, et sans risque de régression sur `T4` ou le halting `P6`.

---

### Vérification point par point

1. **Maths (`dtau_q`, `dtau_birth`, `db_null`) — OK**
    - Éq. 1 (Lecture) : avec `log_null_read = tau * b_null` et valeur nulle `0` sur le bucket nul, `dot_a = sum_m a_t * d_a`, `d_log_null = -a_null * dot_a`, d'où exactement :
          - `dtau_q = sum_m (d_logits_q * s_q) + d_log_null * b_null`
          - `db_null_q = d_log_null * tau`
    - Éq. 2 (Écriture / Match-or-Birth) : `p_birth` utilise bien `log_null_write = tau * cos_0` (en fwd et bwd, ref et Triton), et `dtau_birth` reste inchangé avec `cos_0`. Le découplage Lecture / Écriture est strict.
    - Bornage `b_null = sigmoid(raw_b_null) ∈ (0, 1)` : garantit `log_null_read > 0` pour tout `tau > 0`, donc l'abstention exacte (`a_null = 1`, `y_0 = 0`) à `t = 0` quand la mémoire est vide (`log_c = log(1e-30) ≈ -69.1`), tout en laissant chaque tête remonter librement `b_null` vers `cos_0` (ou au-delà) si besoin.
2. **Noyaux Triton fwd/bwd — OK**
    - `_bw_vmf_crp_fwd_kernel` : `BNull_ptr` aligné 1-à-1 sur le layout `(bh,)` de `Tau_ptr`, appelé de manière cohérente dans les deux chemins (`_BWVMFCRPAutogradFn.forward` et chemin `not needs_grad` de `_run_scan_triton`).
    - `_bw_vmf_crp_bwd_kernel` : `BNull_ptr` et `DBNull_bh_ptr` alignés avec `_BWVMFCRPAutogradFn.backward`, accumulateur `db_null_acc` initialisé à `0.0` en FP32, surcoût registres négligeable (+3 scalaires FP32).
    - `_preflight` inclut bien `"T5_bw_vmf_persist_bnull_fp"` dans `has_bw`, donc `_check_triton_parity_cuda` validera la parité CUDA fwd/bwd (incluant `db_null` et l'historique) avant le premier pas GPU.
3. **`ctx.needs_input_grad` et autograd — OK**
    - Indices dans `_BWVMFCRPAutogradFn.forward(ctx, q[0], k[1], v[2], g[3], beta[4], alpha[5], tau[6], b_null[7], k_init[8], v_init[9], ...)` : l'index `7` correspond exactement à `b_null`.
    - En `backward`, le tuple retourné place `db_null` à l'index `7` (`None` si `not ctx.needs_input_grad[7]`, typiquement `T3`/`T4` où `b_null_t` est constant sans `requires_grad`).
    - Dans `_run_scan_triton`, `b_null_t` est inclus dans le test `needs_grad`.
4. **Parité `read_from_cache` / `read_from_state` / `step_decode` / diagnostics — OK**
    - `read_from_cache` : `b_null.view(1, 1, h, 1)` aligné avec `tau.view(1, 1, h, 1)`, `a_null` recalculé avec le nouveau `log_null`, gradient propagé dans `raw_b_null` sur toutes les itérations `r >= 2`.
    - `read_from_state` : `b_null.view(1, h, 1)` aligné avec `tau.view(1, h, 1)`.
    - `step_decode` : passe `b_null=b_null` à `bw_vmf_crp_step_ref` (qui reshape en `(1, n_heads, 1)`), validé `< 1e-5` contre `forward_equilibrium(k_iters=6)` dans `test_14`.
    - `inspect_diagnostics` et `_train_eval_one` loggent `b_null_mean` proprement (repli sur `cos_0` si `raw_b_null is None`).
5. **Risques de régression `T4` et halting `P6` — Nuls**
    - **T4** (`learn_read_null=False`) : `raw_b_null = None` (pas de paramètre ajouté, pas de consommation RNG, `state_dict` inchangé), `log_null_read == tau * cos_0` bit-à-bit en ref et en Triton.
    - **P6 halting** : `b_null` n'altère pas la dynamique de naissance/occupation des slots en `r=1`, reste borné dans `(0, 1)` (pas d'explosion de Lipschitz en `r>=2`), et peut être ré-augmenté par tête pendant l'entraînement pour favoriser l'abstention/convergence vers vitesse nulle.

---

### Remarques mineures (non bloquantes)

- **[Low — hygiène test]** `oracle/test_bw_vmf_crp.py` (fin de `test_13_persistent_k40_drift_and_bf16`, ligne ~752) : la ligne `assert all(math.isfinite(v) for v in diag.values())` a été supprimée par inadvertance (déplacée à la fin de `test_14`). À restaurer après ou avant le run pour conserver la vérification de finitude sur `T4`/BF16/`K=40`.
- **[Info — vérif rapide hors diff]** Vérifier que le groupe AdamW applique le weight decay uniquement aux tenseurs `p.ndim >= 2` (ce qui exclut automatiquement `raw_b_null` de forme `(n_heads,)` comme `raw_tau` ; à défaut, un weight decay non nul tirerait `raw_b_null -> 0`, soit `b_null -> 0.50`).

Tu peux lancer le run A100 40GB (`T5_bw_vmf_persist_bnull_fp`, 4 graines, 4000 pas) en l'état.
