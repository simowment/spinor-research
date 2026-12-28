# Adversarial Pre-GPU Audit — Expérience 1 (`T4_bw_vmf_persist_fp`, `Gemini Helium XHigh`)

**Verdict: `FIX_BEFORE_GPU`**

## High
1. **Stale `mask` in `BWVMFCRPLoopedLM.forward_adaptive`** (`oracle/bw_vmf_crp.py:2125,2133-2144`):
   - `mask = halted.view(...)` computed once before `for step in range(2, k_max + 1):`, so halted samples never freeze (repro: `max|ad.logits[1] - eq(k=2).logits[0]| = 1.15e-2`).
   - Fix: recompute `mask` inside the loop immediately before `st = torch.where(mask, st, nxt)`.
2. **Missing `ctx.set_materialize_grads(False)` in `_BWVMFCRPAutogradFn.forward`** (`oracle/bw_vmf_crp.py:1140-1158,1201-1220`):
   - PyTorch defaults to `materialize_grads=True`, making `HAS_HIST_GRAD=False` dead code (`~2.64 GiB/step` wasted HBM reads on `T3`).
   - Fix: call `ctx.set_materialize_grads(False)` at the top of `_BWVMFCRPAutogradFn.forward`.

## Medium
3. **`inspect_diagnostics` legacy key semantics (`T3`) and counterfactual `rk_g_*` (`T4`)** (`oracle/bw_vmf_crp.py:2187-2226`).
4. **Test & CUDA parity gaps** (`test_13` heterogeneous halt assertion `< 1e-5`, `_check_triton_parity_cuda` `no_grad` history mode + `yr_h`/`str_h`).

## Minor
5. Move `dk_t_k / d_A / d_B` above `tl.load(DK_hist_grad_ptr + step_md)` so `dS_K` dies before loading `DK_hist_grad`.
6. Verified clean: `DK_hist_grad`/`DV_hist_grad` indexing exact, `.view(...)` + `save_for_backward` safe, `forward_equilibrium` semantics exact, `||g_orth|| = 4.48e-8 < 1e-6`, param parity exact (`2,563,087`).
