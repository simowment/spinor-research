# Revue pré-GPU (Helium XHigh, lecture seule) — Stage 1 Prose 4K (`BW-vMF-CRP` chunké)

Verdict : **GO** (`0 High`, `2 Medium`, `7 Minor`).

- `_BWVMFCRPChunkedAutogradFn` vérifié : contiguïté dim 0 sur toutes les tranches (y compris tronçon incomplet `T % C != 0`), arité `16/6`, ping-pong `d_ki_cur`/`d_ki_nxt`, réduction `dtau`/`db_null`, `ctx.needs_input_grad[7]`.
- `use_conv` (`conv1d` causale `k=4`) + `step_decode` vérifiés (`test_15` + CPU BF16 `autocast`).
- Routage `_ProseMuonAdamW` vérifié (`conv_q/k/v` en `adam_nodecay` avec `wd=0.0`, `w_gates/raw_tau/raw_b_null` en `adam_gates`).
- Correctifs intégrés suite aux deux revues (`Helium XHigh` + `Gemini Neon`) :
  1. Passage à `mbs=16, ga=1, C=128, wall_s=240.0` (`BH=128 > 108` SMs A100, `4×` moins de lancements Triton, alignement `mbs=16` avec `bench_unified_vs_modded_n2_gpu.json`).
  2. Alignement Tensor Cores `d_ff=1520` (`A6`, multiple de 16) et `d_ff=1512` (`A7`, multiple de 8).
  3. Suffixes exacts `(".w_gates.weight", ".w_gates.bias", ".raw_tau", ".raw_b_null")` dans `_ProseMuonAdamW` (aucun impact sur `raw_tau_out` ni sur `A2`).
  4. `_check_chunked_triton_parity_cuda` étendu à `t_len = 2 * chunk_size + 22`, check `b_null=None`, et sonde CUDA `step_decode` BF16 (avec et sans `autocast`) sur `A7` ; `test_15` étendu à `model(ids) == forward_prose(ids)` et `step_decode` BF16.
