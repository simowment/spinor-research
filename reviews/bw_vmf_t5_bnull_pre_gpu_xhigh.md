# Revue pré-GPU (Helium XHigh, lecture seule) — `T5_bw_vmf_persist_bnull_fp`

Verdict : **GO** (`0 High`, `2 Medium`, `5 Minor`).

- Exactitude mathématique confirmée (`dtau_q`, `dtau_birth`, `db_null`, isolation Éq. 2 = `0.0`, différences finies centrales `db_null` exactes).
- Parité complète PyTorch ref / backward manuel / Triton SRAM fwd & bwd / `read_from_cache` / `read_from_state` / `step_decode_persistent`.
- `raw_b_null` (`ndim=1`) dans groupe `weight_decay=0.0`, `+10` scalaires (`2,563,097` vs `2,563,087`), zéro régression `T3`/`T4`.
- Améliorations Medium intégrées avant A100 :
  1. Check explicite `b_null=None` (`ctx.needs_input_grad[7] == False`) ajouté dans `_check_triton_parity_cuda`.
  2. Conservation volontaire de `WrappedCLRS(...)` identique pour le run solo `T5` afin d'affronter exactement la même init `s=1` où `T4` s'était bloqué.
  3. Ajout `b_null_min` / `b_null_max` dans `inspect_diagnostics` + restauration de `assert all(math.isfinite(v) for v in diag.values())` dans `test_13`.
