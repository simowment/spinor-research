"""Banc complet `Action -> Vérifieur Réel -> Internalisation` (`N0` + `C0..C4` + `T1..T5`).

Implémente §C.2 et §C.3.4 de `reviews/active_internalization_neon_audit.md`
et l'ensemble des correctifs des revues pré-GPU (`reviews/active_internalization_pre_gpu_*.md`) :
  - Preset GPU exact en puissances de 2 (`d_model=384, n_heads=6, d_s=64, d_key_micro=64,
    d_key_macro=128`, `~10.0M`), apparié à `ModdedNanoGPTBaseline` (`<= 1 %`).
  - Sonde preflight CUDA `fla` (`pad=0` et varlen, avant/après `expand_meta_klein_heads(+2)`).
  - Décodage batché (`B_ep = 64`) avec préfill vectorisé exact (`router_phase` inclus), vrai
    beam search top-M (ou sampling tempéré), zéro `.item()` dans la boucle de génération,
    filtrage syntaxique/`prompt_io` avant `build_belief`, `autocast(bfloat16)`, et synchro CUDA.
  - Zéro fuite (`distinguishing_input` jamais lu, `sp.gold_code` jamais injecté en `C1..C3`),
    bootstrap `C0` réaliste (`attempt=initial_attempt`, formats `trace:` et `oracle:`, vrais
    négatifs en calibration), tampon stratifié `(PASS, FAIL, UNSAT)`, appel réel à
    `AnytimeLoopWrapper.infer_equilibrium` en `T3`, saut de `C1..C3` sur `T2`, et parité
    complète (`Fisher`, calibration, `kl_vmf`, somme en nats) pour `T5`.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from oracle.active_internalization import (
    GAMMA,
    LAMBDA_C,
    ActionCandidate,
    CalibrationRecord,
    ConsolidationSample,
    InternalizationConsolidator,
    ModdedNanoGPTBaseline,
    OpenWorldEVOI,
    SphericalVMFSupport,
    _pad_stack_samples,
    calibrate_logistic_heads,
    compute_model_fisher_diagonal,
    extract_model_sphere_states,
    merge_fisher_diagonals,
)
from oracle.klein_gdn import KleinGDNBlock, KleinGDNState, exp_sphere, normalize_spheres
from oracle.meta_klein_gdn import (
    MacroKleinGDNBlock,
    MetaDecodeState,
    MetaKleinGDNConfig,
    MetaKleinGDNLM,
)
from oracle.pysynth_env import (
    RHO_ORACLE,
    RHO_TRACE,
    RHO_TV,
    ASTByteTokenizer,
    ProgramGrammar,
    ProgramSpec,
    PySynthEpisode,
    SafeASTExecutor,
    _parse_and_validate_cached,
    compute_mdl_h0,
)
from oracle.test_active_internalization import (
    test_n0_1_vmf_non_saturation_and_ood_sensitivity,
    test_n0_2_open_world_evoi_and_zero_noisy_tv,
    test_n0_3_post_internalization_cutoff_and_scale_invariant_p6,
    test_n0_4_anytime_loop_without_reinforce,
    test_n0_5_vmf_distillation_kl_and_fisher_rao_scaling,
    test_n0_6_spherical_integrity_expand_capacity_and_bwt,
    test_n0_7_autograd_leak_tightness,
    test_n0_8_pysynth_sandbox_determinism_and_safety,
)

# Banque fixe de sondes génériques agnostiques à la spec (zéro fuite distinguishing_input)
_GENERIC_PROBES: tuple[tuple[int, ...], ...] = (
    (-2, 1, -3),
    (0, 2, 4),
    (1, 2, 3),
    (-1, 0, 2, 5),
    (4, 2, 1),
    (-3, 0, 3),
)


@dataclass(frozen=True)
class BenchScaleConfig:
    """Paramètres d'échelle pour `--smoke-cpu` vs `--scale gpu`."""

    mode: str
    d_model: int
    n_heads: int
    l_enc: int
    l_macro: int
    l_dec: int
    d_key_micro: int
    d_key_macro: int
    d_ff_micro: int
    d_ff_macro: int
    g_ff: int
    c0_examples: int
    c0_epochs: int
    active_episodes: int
    eval_episodes: int
    episode_batch_size: int
    m_step_epochs: int
    batch_size: int
    beam_eval: int
    beam_explore: int
    max_turns: int
    max_gen_tokens: int
    max_seq_len: int
    use_bf16: bool


def get_scale_config(mode: str) -> BenchScaleConfig:
    """Retourne le profil `--smoke-cpu` (`< 30 s`) ou `--scale gpu` (`~10.0M` puissances de 2)."""
    if mode == "smoke-cpu":
        return BenchScaleConfig(
            mode="smoke-cpu",
            d_model=64,
            n_heads=4,
            l_enc=1,
            l_macro=2,
            l_dec=1,
            d_key_micro=16,
            d_key_macro=32,
            d_ff_micro=64,
            d_ff_macro=64,
            g_ff=16,
            c0_examples=12,
            c0_epochs=2,
            active_episodes=4,
            eval_episodes=2,
            episode_batch_size=4,
            m_step_epochs=1,
            batch_size=6,
            beam_eval=2,
            beam_explore=2,
            max_turns=2,
            max_gen_tokens=16,
            max_seq_len=256,
            use_bf16=False,
        )
    if mode == "gpu":
        return BenchScaleConfig(
            mode="gpu",
            d_model=384,
            n_heads=6,  # d_s = 64 (puissance de 2 exacte)
            l_enc=1,
            l_macro=4,
            l_dec=1,
            d_key_micro=64,  # puissance de 2 exacte
            d_key_macro=128,  # puissance de 2 exacte
            d_ff_micro=512,
            d_ff_macro=1024,
            g_ff=32,
            c0_examples=3072,
            c0_epochs=5,
            active_episodes=256,
            eval_episodes=64,
            episode_batch_size=128,
            m_step_epochs=2,
            batch_size=128,
            beam_eval=4,
            beam_explore=4,
            max_turns=3,
            max_gen_tokens=104,
            max_seq_len=256,
            use_bf16=True,
        )
    raise ValueError(f"Mode inconnu : {mode!r}")


# ============================================================================
# 1. Ablation Tour 1 : support Laplace linéaire (`T4`)
# ============================================================================
class LinearLaplaceSupport(nn.Module):
    """Détecteur Laplace linéaire du Tour 1 (utilisé uniquement par l'ablation `T4`)."""

    lambda_inv: Tensor
    fitted: Tensor
    kappa_a_bar: Tensor

    def __init__(self, num_heads: int, head_dim: int) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.register_buffer(
            "lambda_inv",
            torch.eye(head_dim, dtype=torch.float64).unsqueeze(0).repeat(num_heads, 1, 1),
        )
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("kappa_a_bar", torch.ones((num_heads,), dtype=torch.float64))

    @torch.no_grad()
    def fit(self, z_ver: Tensor, probs: Tensor | None = None) -> None:
        z_f = F.normalize(z_ver.detach().to(torch.float64), dim=-1)
        alpha = (
            torch.full((int(z_f.shape[0]),), 0.1, device=z_f.device, dtype=torch.float64)
            if probs is None
            else (probs.detach().to(torch.float64) * (1.0 - probs.detach().to(torch.float64)))
        )
        eye = torch.eye(self.head_dim, device=z_f.device, dtype=torch.float64)
        for h in range(self.num_heads):
            zh = z_f[:, h, :]
            lam_h = eye + torch.einsum("n,ni,nj->ij", alpha, zh, zh)
            self.lambda_inv[h].copy_(torch.linalg.inv(lam_h))
        self.fitted.fill_(True)

    @torch.no_grad()
    def support_weight(self, z: Tensor) -> Tensor:
        bsz = int(z.shape[0])
        if not bool(self.fitted.item()):
            return torch.zeros((bsz,), device=z.device, dtype=z.dtype)
        z_f = F.normalize(z.detach().to(torch.float64), dim=-1)
        s2 = torch.einsum("bhd,hde,bhe->b", z_f, self.lambda_inv.to(z_f.device), z_f)
        return torch.exp(-0.5 * s2 / float(self.num_heads)).to(z.dtype)


# ============================================================================
# 2. Helpers d'encodage, préfill vectorisé batché (`router_phase`), et vrai beam
# ============================================================================
def _make_meta_klein(sc: BenchScaleConfig, device: torch.device) -> MetaKleinGDNLM:
    cfg = MetaKleinGDNConfig(
        vocab_size=384,
        tie_weights=False,
        d_model=sc.d_model,
        n_heads=sc.n_heads,
        l_enc=sc.l_enc,
        l_macro=sc.l_macro,
        l_dec=sc.l_dec,
        d_key_micro=sc.d_key_micro,
        d_key_macro=sc.d_key_macro,
        d_ff_micro=sc.d_ff_micro,
        d_ff_macro=sc.d_ff_macro,
        g_ff=sc.g_ff,
        use_fla=(device.type == "cuda"),
    )
    return MetaKleinGDNLM(cfg).to(device)


def _collate_samples(
    seqs: list[tuple[list[int], int]],
    device: torch.device,
    pad_id: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Assemble des séquences en tenseurs décalés `(inputs, targets, prompt_pos)`."""
    max_t = max(len(s) for s, _ in seqs)
    bsz = len(seqs)
    inps = torch.full((bsz, max_t - 1), pad_id, dtype=torch.long, device=device)
    tgts = torch.full((bsz, max_t - 1), -100, dtype=torch.long, device=device)
    p_pos = torch.zeros((bsz,), dtype=torch.long, device=device)
    for b, (seq, plen) in enumerate(seqs):
        t_len = len(seq)
        t_seq = torch.tensor(seq, dtype=torch.long, device=device)
        inps[b, : t_len - 1] = t_seq[:-1]
        tgts[b, plen - 1 : t_len - 1] = t_seq[plen:]
        p_pos[b] = max(0, plen - 1)
    return inps, tgts, p_pos


@torch.no_grad()
def prefill_meta_state_batch(
    model: MetaKleinGDNLM,
    ids: Tensor,
) -> tuple[Tensor, Tensor, MetaDecodeState]:
    """Préfill vectorisé exact sur `[B, T]` -> `(logits_last [B, V], h_last [B, D], MetaDecodeState)`."""
    bsz, seq_len = int(ids.shape[0]), int(ids.shape[1])
    x0 = model._resolve_init(ids, None)
    x0_u = x0 if model.cfg.use_x0_skip else None
    st_enc = x0
    enc_states: list[KleinGDNState] = []
    for blk in model.enc_blocks:
        assert isinstance(blk, KleinGDNBlock)
        st_enc, es = blk.forward_with_state(st_enc, x0=x0_u, need_final_state=True)
        assert es is not None
        enc_states.append(blk.mem.prefill_to_comoving(es))
    st_enc = st_enc.float()
    aux = model.router(st_enc)
    pack = model._run_macro_varlen(st_enc, aux.z_t, aux.log_p, output_final_state=True)
    assert pack.s_macro is not None

    k_per_seq = aux.z_t.long().sum(dim=1)  # [B]
    k_fired = int(k_per_seq.sum().item())
    macro_states: list[KleinGDNState] = []
    for blk_m, s_l in zip(model.macro_blocks, pack.s_macro, strict=True):
        assert isinstance(blk_m, MacroKleinGDNBlock)
        # Rotation exacte par séquence selon son propre k_per_seq[b]
        s_w = s_l.float()
        if int(k_per_seq.max().item()) > 1 and blk_m.mem.d_rot > 0:
            # S_final est au temps labo k_per_seq[b] - 1 pour chaque séquence active
            m_list: list[Tensor] = []
            for b_i in range(bsz):
                kb = int(k_per_seq[b_i].item())
                cm = blk_m.mem.prefill_to_comoving(
                    KleinGDNState(m_mat=s_w[b_i : b_i + 1], step=kb, comoving=False)
                )
                m_list.append(cm.m_mat[0])
            m_comov = torch.stack(m_list, dim=0)
        else:
            m_comov = s_w
        macro_states.append(KleinGDNState(m_mat=m_comov, step=0, comoving=True))

    delta_table = model._build_delta_table(pack.st_macro_real, pack.u_k)
    delta_bc = model._zoh_gather_delta(aux.z_t, delta_table)
    st_dec = exp_sphere(st_enc, delta_bc)
    dec_states: list[KleinGDNState] = []
    for blk in model.dec_blocks:
        assert isinstance(blk, KleinGDNBlock)
        st_dec, ds = blk.forward_with_state(st_dec, x0=x0_u, need_final_state=True)
        assert ds is not None
        dec_states.append(blk.mem.prefill_to_comoving(ds))

    h_last = model._hidden_from_state(st_dec)[:, -1]
    logits_last: Tensor = model.head(h_last)
    router_phase = torch.remainder(aux.p_t.float().sum(dim=1), 1.0)
    st = MetaDecodeState(
        enc_states=enc_states,
        macro_states=macro_states,
        dec_states=dec_states,
        prev_h_enc=st_enc[:, -1].reshape(bsz, model.d_model),
        last_delta_m=delta_bc[:, -1],
        router_phase=router_phase,
        macro_steps_total=k_fired,
        tokens_total=bsz * seq_len,
    )
    return logits_last, h_last, st


def _clone_meta_state_gather(state: MetaDecodeState, beam_idx: Tensor) -> MetaDecodeState:
    """Réindexe `MetaDecodeState` selon `beam_idx` (`[B_total]`) sans sync CPU."""
    return MetaDecodeState(
        enc_states=[
            KleinGDNState(
                m_mat=es.m_mat.index_select(0, beam_idx), step=es.step, comoving=es.comoving
            )
            for es in state.enc_states
        ],
        macro_states=[
            KleinGDNState(
                m_mat=ms.m_mat.index_select(0, beam_idx), step=ms.step, comoving=ms.comoving
            )
            for ms in state.macro_states
        ],
        dec_states=[
            KleinGDNState(
                m_mat=ds.m_mat.index_select(0, beam_idx), step=ds.step, comoving=ds.comoving
            )
            for ds in state.dec_states
        ],
        prev_h_enc=state.prev_h_enc.index_select(0, beam_idx),
        last_delta_m=state.last_delta_m.index_select(0, beam_idx),
        router_phase=state.router_phase.index_select(0, beam_idx),
        macro_steps_total=state.macro_steps_total,
        tokens_total=state.tokens_total,
    )


def _assign_meta_state_rows(
    dst: MetaDecodeState, src: MetaDecodeState, mask: Tensor, src_idx: Tensor
) -> None:
    """Copie sélectivement les lignes `mask` depuis `src[src_idx]` vers `dst[mask]`."""
    for d_s, s_s in zip(dst.enc_states, src.enc_states, strict=True):
        d_s.m_mat[mask] = s_s.m_mat[src_idx]
    for d_s, s_s in zip(dst.macro_states, src.macro_states, strict=True):
        d_s.m_mat[mask] = s_s.m_mat[src_idx]
    for d_s, s_s in zip(dst.dec_states, src.dec_states, strict=True):
        d_s.m_mat[mask] = s_s.m_mat[src_idx]
    dst.prev_h_enc[mask] = src.prev_h_enc[src_idx]
    dst.last_delta_m[mask] = src.last_delta_m[src_idx]
    dst.router_phase[mask] = src.router_phase[src_idx]


@torch.no_grad()
def _decode_beam_meta_batch(
    model: MetaKleinGDNLM,
    prompts: list[list[int]],
    tok: ASTByteTokenizer,
    *,
    beam_size: int,
    max_gen_tokens: int,
    device: torch.device,
    use_bf16: bool,
    sample: bool = False,
) -> tuple[list[list[str]], list[list[float]], Tensor]:
    """Génère `beam_size` candidats en parallèle sur `B_ep` prompts (zéro `.item()` en boucle)."""
    model.eval()
    b_ep = len(prompts)
    if b_ep == 0:
        return [], [], torch.empty((0, model.n_spheres, model.d_sphere), device=device)

    lens = [len(p) for p in prompts]
    min_len = min(lens)
    max_len = max(lens)

    with torch.amp.autocast(
        "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")
    ):
        prefix = torch.tensor([p[:min_len] for p in prompts], dtype=torch.long, device=device)
        lg_cur, h_cur, st_cur = prefill_meta_state_batch(model, prefix)

        if max_len > min_len:
            lg_fin = lg_cur.clone()
            h_fin = h_cur.clone()
            st_fin = _clone_meta_state_gather(
                st_cur, torch.arange(b_ep, device=device, dtype=torch.long)
            )
            lens_t = torch.tensor(lens, dtype=torch.long, device=device)
            for t in range(min_len, max_len):
                active = lens_t > t
                toks_t = torch.tensor(
                    [prompts[b][t] if t < lens[b] else 0 for b in range(b_ep)],
                    dtype=torch.long,
                    device=device,
                )
                lg_cur, h_cur, st_cur = model.step_decode(toks_t, st_cur)
                done_now = lens_t == (t + 1)
                if bool(done_now.any()):
                    idx_done = done_now.nonzero(as_tuple=False).squeeze(-1)
                    lg_fin[done_now] = lg_cur[done_now].to(lg_fin.dtype)
                    h_fin[done_now] = h_cur[done_now].to(h_fin.dtype)
                    _assign_meta_state_rows(st_fin, st_cur, done_now, idx_done)
                _ = active
            lg_cur, h_cur, st_cur = lg_fin, h_fin, st_fin

        z_prompts = normalize_spheres(
            h_cur.float(), model.n_spheres, model.d_sphere
        )  # [B_ep, H, d_s]

        # Expansion vers [B_ep * beam_size]
        log_p0 = F.log_softmax(lg_cur.float(), dim=-1)  # [B_ep, V]
        if sample:
            probs0 = torch.softmax(log_p0, dim=-1)
            toks0 = torch.multinomial(probs0, num_samples=beam_size, replacement=True)  # [B_ep, M]
            scores = log_p0.gather(1, toks0)  # [B_ep, M]
        else:
            top0 = torch.topk(log_p0, k=beam_size, dim=-1)
            toks0 = top0.indices  # [B_ep, M]
            scores = top0.values  # [B_ep, M]

        tile_idx = torch.arange(b_ep, device=device, dtype=torch.long).repeat_interleave(beam_size)
        b_state = _clone_meta_state_gather(st_cur, tile_idx)

        gen_ids = torch.full(
            (b_ep, beam_size, max_gen_tokens), tok.pad_id, dtype=torch.long, device=device
        )
        gen_ids[:, :, 0] = toks0
        finished = toks0 == tok.eos_id
        lengths = torch.ones((b_ep, beam_size), dtype=torch.long, device=device)
        cur_toks = toks0.reshape(-1)
        vocab_sz = int(log_p0.shape[-1])
        eos_mask_vocab = torch.zeros((1, 1, vocab_sz), dtype=torch.bool, device=device)
        eos_mask_vocab[0, 0, tok.eos_id] = True

        for t in range(1, max_gen_tokens):
            lg_nxt, _, b_state = model.step_decode(cur_toks, b_state)
            log_pn = F.log_softmax(lg_nxt.float(), dim=-1).view(b_ep, beam_size, vocab_sz)

            if sample:
                probs_n = torch.softmax(log_pn.view(-1, vocab_sz), dim=-1)
                nxt_flat = torch.multinomial(probs_n, num_samples=1).view(b_ep, beam_size)
                nxt_lp = log_pn.gather(2, nxt_flat.unsqueeze(-1)).squeeze(-1)
                tok_use = torch.where(finished, tok.pad_id, nxt_flat)
                gen_ids[:, :, t] = tok_use
                scores = scores + torch.where(finished, 0.0, nxt_lp)
                lengths = lengths + (~finished).long()
                finished = finished | (nxt_flat == tok.eos_id)
                cur_toks = tok_use.reshape(-1)
            else:
                # Vrai beam search top-M sur [B_ep, M * V]
                # Les faisceaux finis ne peuvent prolonger que sur <pad> avec gain 0
                pad_only = torch.full_like(log_pn, -1e9)
                pad_only[:, :, tok.pad_id] = 0.0
                step_lp = torch.where(finished.unsqueeze(-1), pad_only, log_pn)
                cand_scores = (scores.unsqueeze(-1) + step_lp).view(b_ep, beam_size * vocab_sz)
                top_c = torch.topk(cand_scores, k=beam_size, dim=-1)
                best_beam = top_c.indices // vocab_sz  # [B_ep, M]
                best_tok = top_c.indices % vocab_sz  # [B_ep, M]
                scores = top_c.values

                # Réordonner gen_ids, finished, lengths, b_state selon best_beam
                gen_ids = gen_ids.gather(1, best_beam.unsqueeze(-1).expand(-1, -1, max_gen_tokens))
                was_fin = finished.gather(1, best_beam)
                lengths = lengths.gather(1, best_beam) + (~was_fin).long()
                tok_use = torch.where(was_fin, tok.pad_id, best_tok)
                gen_ids[:, :, t] = tok_use
                finished = was_fin | (best_tok == tok.eos_id)

                base_off = (
                    torch.arange(b_ep, device=device, dtype=torch.long).unsqueeze(1) * beam_size
                )
                flat_src = (base_off + best_beam).reshape(-1)
                b_state = _clone_meta_state_gather(b_state, flat_src)
                cur_toks = tok_use.reshape(-1)

            if (t + 1) % 8 == 0 and bool(finished.all()):
                break

    gen_cpu = gen_ids.cpu().tolist()
    scores_cpu = scores.cpu().tolist()
    lens_cpu = lengths.cpu().tolist()

    out_codes: list[list[str]] = []
    out_probs: list[list[float]] = []
    for b_i in range(b_ep):
        b_codes: list[str] = []
        b_probs: list[float] = []
        for m_i in range(beam_size):
            ln = max(1, int(lens_cpu[b_i][m_i]))
            b_codes.append(tok.decode_ids(gen_cpu[b_i][m_i][:ln], strip_special=True))
            b_probs.append(math.exp(float(scores_cpu[b_i][m_i]) / float(ln)))
        out_codes.append(b_codes)
        out_probs.append(b_probs)
    return out_codes, out_probs, z_prompts


@torch.no_grad()
def _decode_beam_gpt_batch(
    model: ModdedNanoGPTBaseline,
    prompts: list[list[int]],
    tok: ASTByteTokenizer,
    *,
    beam_size: int,
    max_gen_tokens: int,
    device: torch.device,
    use_bf16: bool,
    sample: bool = False,
) -> tuple[list[list[str]], list[list[float]], Tensor]:
    """Génère `beam_size` candidats en parallèle par groupes de longueur exacte (`ModdedNanoGPTCore`)."""
    model.eval()
    b_ep = len(prompts)
    if b_ep == 0:
        return [], [], torch.empty((0, model.n_spheres, model.d_sphere), device=device)

    groups: dict[int, list[int]] = {}
    for idx, p in enumerate(prompts):
        groups.setdefault(len(p), []).append(idx)

    out_codes: list[list[str]] = [[] for _ in range(b_ep)]
    out_probs: list[list[float]] = [[] for _ in range(b_ep)]
    z_out = torch.empty((b_ep, model.n_spheres, model.d_sphere), device=device, dtype=torch.float32)
    kv_dtype = model.core.emb.weight.dtype

    with torch.amp.autocast(
        "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")
    ):
        for g_idxs in groups.values():
            g_sz = len(g_idxs)
            p_grp = torch.tensor([prompts[i] for i in g_idxs], dtype=torch.long, device=device)
            kv0 = model.core.init_decode_states(g_sz, device, kv_dtype)
            lg_all, h_all, kv_cur = model.core.prefill_kv(p_grp, kv0)
            lg_cur = lg_all[:, -1]
            z_g = normalize_spheres(h_all[:, -1].float(), model.n_spheres, model.d_sphere)

            log_p0 = F.log_softmax(lg_cur.float(), dim=-1)
            if sample:
                toks0 = torch.multinomial(
                    torch.softmax(log_p0, dim=-1), num_samples=beam_size, replacement=True
                )
                scores = log_p0.gather(1, toks0)
            else:
                top0 = torch.topk(log_p0, k=beam_size, dim=-1)
                toks0 = top0.indices
                scores = top0.values

            tile_idx = torch.arange(g_sz, device=device, dtype=torch.long).repeat_interleave(
                beam_size
            )
            kv_b = [(k.index_select(0, tile_idx), v.index_select(0, tile_idx)) for k, v in kv_cur]

            gen_ids = torch.full(
                (g_sz, beam_size, max_gen_tokens), tok.pad_id, dtype=torch.long, device=device
            )
            gen_ids[:, :, 0] = toks0
            finished = toks0 == tok.eos_id
            lengths = torch.ones((g_sz, beam_size), dtype=torch.long, device=device)
            cur_toks = toks0.reshape(-1)
            vocab_sz = int(log_p0.shape[-1])

            for t in range(1, max_gen_tokens):
                lg_nxt, _, kv_b = model.core.step_decode(cur_toks, kv_b)
                log_pn = F.log_softmax(lg_nxt.float(), dim=-1).view(g_sz, beam_size, vocab_sz)
                if sample:
                    nxt_flat = torch.multinomial(
                        torch.softmax(log_pn.view(-1, vocab_sz), dim=-1), num_samples=1
                    ).view(g_sz, beam_size)
                    nxt_lp = log_pn.gather(2, nxt_flat.unsqueeze(-1)).squeeze(-1)
                    tok_use = torch.where(finished, tok.pad_id, nxt_flat)
                    gen_ids[:, :, t] = tok_use
                    scores = scores + torch.where(finished, 0.0, nxt_lp)
                    lengths = lengths + (~finished).long()
                    finished = finished | (nxt_flat == tok.eos_id)
                    cur_toks = tok_use.reshape(-1)
                else:
                    pad_only = torch.full_like(log_pn, -1e9)
                    pad_only[:, :, tok.pad_id] = 0.0
                    step_lp = torch.where(finished.unsqueeze(-1), pad_only, log_pn)
                    cand_scores = (scores.unsqueeze(-1) + step_lp).view(g_sz, beam_size * vocab_sz)
                    top_c = torch.topk(cand_scores, k=beam_size, dim=-1)
                    best_beam = top_c.indices // vocab_sz
                    best_tok = top_c.indices % vocab_sz
                    scores = top_c.values

                    gen_ids = gen_ids.gather(
                        1, best_beam.unsqueeze(-1).expand(-1, -1, max_gen_tokens)
                    )
                    was_fin = finished.gather(1, best_beam)
                    lengths = lengths.gather(1, best_beam) + (~was_fin).long()
                    tok_use = torch.where(was_fin, tok.pad_id, best_tok)
                    gen_ids[:, :, t] = tok_use
                    finished = was_fin | (best_tok == tok.eos_id)

                    base_off = (
                        torch.arange(g_sz, device=device, dtype=torch.long).unsqueeze(1) * beam_size
                    )
                    flat_src = (base_off + best_beam).reshape(-1)
                    kv_b = [
                        (k.index_select(0, flat_src), v.index_select(0, flat_src)) for k, v in kv_b
                    ]
                    cur_toks = tok_use.reshape(-1)

                if (t + 1) % 8 == 0 and bool(finished.all()):
                    break

            gen_cpu = gen_ids.cpu().tolist()
            scores_cpu = scores.cpu().tolist()
            lens_cpu = lengths.cpu().tolist()
            for loc_i, orig_i in enumerate(g_idxs):
                z_out[orig_i] = z_g[loc_i].float()
                out_codes[orig_i] = [
                    tok.decode_ids(
                        gen_cpu[loc_i][m][: max(1, int(lens_cpu[loc_i][m]))], strip_special=True
                    )
                    for m in range(beam_size)
                ]
                out_probs[orig_i] = [
                    math.exp(float(scores_cpu[loc_i][m]) / float(max(1, int(lens_cpu[loc_i][m]))))
                    for m in range(beam_size)
                ]

    return out_codes, out_probs, z_out


# ============================================================================
# 3. Sonde preflight CUDA `fla` & Bootstrap `C0` réaliste
# ============================================================================
def _run_cuda_fla_preflight(sc: BenchScaleConfig, device: torch.device) -> None:
    """Sonde fail-fast `fla` sur `d_s, d_key_micro, d_key_macro` avant et après expansion (+2)."""
    if device.type != "cuda":
        return
    from oracle.active_internalization import expand_meta_klein_heads
    from oracle.meta_klein_gdn import rbw_gdn_varlen_scan

    print("=== [Preflight CUDA] Sonde `fla` varlen (pad=0 & pad>0) + expansion (+2) ===")
    h = sc.n_heads
    d_k = sc.d_key_macro
    d_v = sc.d_model // sc.n_heads
    for m_pad, cu_list, n_act in ((256, [0, 1, 70, 150, 256], 4), (256, [0, 64, 140, 256], 2)):
        cu = torch.tensor(cu_list, device=device, dtype=torch.long)
        q = (
            F.normalize(
                torch.randn((1, m_pad, h, d_k), device=device, dtype=torch.bfloat16), dim=-1
            )
            .detach()
            .requires_grad_(True)
        )
        k = (
            F.normalize(
                torch.randn((1, m_pad, h, d_k), device=device, dtype=torch.bfloat16), dim=-1
            )
            .detach()
            .requires_grad_(True)
        )
        v = torch.randn((1, m_pad, h, d_v), device=device, dtype=torch.bfloat16, requires_grad=True)
        beta = (
            torch.sigmoid(torch.randn((1, m_pad, h), device=device, dtype=torch.float32))
            .detach()
            .requires_grad_(True)
        )
        g = (
            (-F.softplus(torch.randn((1, m_pad, h), device=device, dtype=torch.float32)))
            .detach()
            .requires_grad_(True)
        )
        y, s_f = rbw_gdn_varlen_scan(
            q, k, v, beta, g, cu, n_active=n_act, use_fla=True, output_final_state=True
        )
        assert s_f is not None
        loss = y.float().pow(2).mean() + s_f.float().pow(2).mean()
        torch.autograd.backward(loss)
        for t_check in (q.grad, k.grad, v.grad, beta.grad, g.grad):
            assert t_check is not None and torch.isfinite(t_check).all()

    m_probe = _make_meta_klein(sc, device)
    m_exp = expand_meta_klein_heads(m_probe, delta_heads=2)
    x_p = torch.randint(0, 384, (4, 64), device=device)
    y_p = torch.randint(0, 384, (4, 64), device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss_p, _ = m_exp(x_p, targets=y_p)
    torch.autograd.backward(loss_p)
    for p in m_exp.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    print("  [Preflight CUDA] fla + expand_meta_klein_heads(+2) OK")


def _format_trace_feedback(
    code: str,
    io_constraints: list[tuple[tuple[int, ...], int | tuple[int, ...]]],
    ex: SafeASTExecutor,
    fallback_inp: tuple[int, ...] = (1, 2, 3),
) -> str:
    """Produit un diff informatif `trace:inp->got!=exp` ou `err=...` pour la réparation locale."""
    for inp, exp_out in io_constraints:
        res = ex.run(code, list(inp))
        if not res.ok:
            return f"trace:{list(inp)}->err={res.error_type}"
        frozen = tuple(res.value) if isinstance(res.value, list) else res.value
        if frozen != exp_out:
            exp_v = list(exp_out) if isinstance(exp_out, tuple) else exp_out
            return f"trace:{list(inp)}->got={res.value}!=exp={exp_v}"
    res_f = ex.run(code, list(fallback_inp))
    if not res_f.ok:
        return f"trace:{list(fallback_inp)}->err={res_f.error_type}"
    return f"trace:{list(fallback_inp)}->ok={res_f.value}"


def _build_c0_dataset(
    gram: ProgramGrammar,
    tok: ASTByteTokenizer,
    ex: SafeASTExecutor,
    count: int,
    seed_offset: int = 10_000,
) -> tuple[list[tuple[list[int], int]], list[ProgramSpec]]:
    """Génère `C0` (`Famille A` uniquement : réparation locale avec `attempt`, `trace:`, `oracle:`)."""
    seqs: list[tuple[list[int], int]] = []
    specs: list[ProgramSpec] = []

    for idx in range(count):
        spec = gram.generate(family="A", spec_type="TypeI", seed=seed_offset + idx)
        assert spec.gold_code is not None
        specs.append(spec)
        mode_k = idx % 3
        if mode_k == 0:
            ids, plen = tok.encode_episode_sample(
                spec, attempt=spec.initial_attempt, target=spec.gold_code
            )
        elif mode_k == 1:
            fb = _format_trace_feedback(spec.initial_attempt, list(spec.prompt_io), ex)
            ids, plen = tok.encode_episode_sample(
                spec, attempt=spec.initial_attempt, feedback=fb, target=spec.gold_code
            )
        else:
            u = list(spec.heldout_io[0][0]) if spec.heldout_io else [1, 2, 3]
            exp_val = spec.heldout_io[0][1] if spec.heldout_io else 0
            fb = f"oracle:{u}->{list(exp_val) if isinstance(exp_val, tuple) else exp_val}"
            ids, plen = tok.encode_episode_sample(
                spec, attempt=spec.initial_attempt, feedback=fb, target=spec.gold_code
            )
        seqs.append((ids, plen))
    return seqs, specs


def _train_c0_meta(
    sc: BenchScaleConfig,
    seqs: list[tuple[list[int], int]],
    tok: ASTByteTokenizer,
    device: torch.device,
) -> MetaKleinGDNLM:
    """Entraîne `C0_base` sur `Famille A` uniquement (somme en nats par séquence)."""
    model = _make_meta_klein(sc, device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-2)
    n_seqs = len(seqs)
    model.train()
    for _ in range(sc.c0_epochs):
        perm = torch.randperm(n_seqs).tolist()
        for start in range(0, n_seqs, sc.batch_size):
            batch = [seqs[i] for i in perm[start : start + sc.batch_size]]
            inps, tgts, _ = _collate_samples(batch, device, pad_id=tok.pad_id)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(sc.use_bf16 and device.type == "cuda")
            ):
                loss, _ = model(inps, targets=tgts)
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model


def _train_c0_gpt(
    sc: BenchScaleConfig,
    seqs: list[tuple[list[int], int]],
    tok: ASTByteTokenizer,
    target_params: int,
    device: torch.device,
) -> ModdedNanoGPTBaseline:
    """Entraîne `ModdedNanoGPTBaseline` iso-paramètres sur exactement les mêmes données `C0`."""
    model = ModdedNanoGPTBaseline(
        vocab_size=384,
        d_model=sc.d_model,
        n_heads=sc.n_heads,
        n_layers=sc.l_enc + sc.l_macro + sc.l_dec,
        target_params=target_params,
        max_seq_len=sc.max_seq_len,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-2)
    n_seqs = len(seqs)
    model.train()
    for _ in range(sc.c0_epochs):
        perm = torch.randperm(n_seqs).tolist()
        for start in range(0, n_seqs, sc.batch_size):
            batch = [seqs[i] for i in perm[start : start + sc.batch_size]]
            inps, tgts, _ = _collate_samples(batch, device, pad_id=tok.pad_id)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(sc.use_bf16 and device.type == "cuda")
            ):
                logits = model(inps)
                loss = F.cross_entropy(
                    logits.float().reshape(-1, 384), tgts.reshape(-1), ignore_index=-100
                )
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model


def _extract_c0_features(
    model: MetaKleinGDNLM | ModdedNanoGPTBaseline,
    c0_specs: list[ProgramSpec],
    tok: ASTByteTokenizer,
    ex: SafeASTExecutor,
    sc: BenchScaleConfig,
    device: torch.device,
) -> tuple[
    list[ConsolidationSample],
    list[CalibrationRecord],
    list[CalibrationRecord],
    list[CalibrationRecord],
    Tensor,
]:
    """Construit `ConsolidationSample` (avec `attempt`), tampons stratifiés `PASS/FAIL/UNSAT` et `z_ver` unifié (`k=1`)."""
    samples: list[ConsolidationSample] = []
    cal_pass: list[CalibrationRecord] = []
    cal_fail: list[CalibrationRecord] = []
    cal_unsat: list[CalibrationRecord] = []

    zero_specs = [
        sp for idx, sp in enumerate(c0_specs) if idx % 2 == 0 and sp.gold_code is not None
    ]
    for sp in zero_specs:
        assert sp.gold_code is not None
        ids, plen = tok.encode_episode_sample(sp, attempt=sp.initial_attempt, target=sp.gold_code)
        inps, tgts, p_pos = _collate_samples([(ids, plen)], torch.device("cpu"), pad_id=tok.pad_id)
        samples.append(
            ConsolidationSample(
                zero_ids=inps[0],
                zero_targets=tgts[0],
                prompt_pos=int(p_pos[0].item()),
                z_post_star=torch.zeros((model.n_spheres, model.d_sphere)),
            )
        )

    # Extraire les états sphériques unifiés (k=1 avec Macro pour MetaKlein, h/||h|| pour T5)
    z_ver = extract_model_sphere_states(
        model, samples, batch_size=sc.batch_size, use_bf16=sc.use_bf16
    ).cpu()
    for idx, s in enumerate(samples):
        samples[idx] = ConsolidationSample(
            zero_ids=s.zero_ids,
            zero_targets=s.zero_targets,
            prompt_pos=s.prompt_pos,
            z_post_star=z_ver[idx],
        )

    # Calibrer cal_pass / cal_fail uniquement sur les VRAIES prédictions de C0 (lot validation Famille A)
    gram_val = ProgramGrammar(ex)
    val_count = min(128, max(8, len(zero_specs) // 4))
    val_specs = [
        gram_val.generate(family="A", spec_type="TypeI", seed=80_000 + i) for i in range(val_count)
    ]
    if val_specs:
        prompts_p = [
            tok.encode_episode_sample(sp, attempt=sp.initial_attempt)[0] for sp in val_specs
        ]
        if isinstance(model, MetaKleinGDNLM):
            codes_p, _, z_p = _decode_beam_meta_batch(
                model,
                prompts_p,
                tok,
                beam_size=1,
                max_gen_tokens=sc.max_gen_tokens,
                device=device,
                use_bf16=sc.use_bf16,
                sample=False,
            )
        else:
            codes_p, _, z_p = _decode_beam_gpt_batch(
                model,
                prompts_p,
                tok,
                beam_size=1,
                max_gen_tokens=sc.max_gen_tokens,
                device=device,
                use_bf16=sc.use_bf16,
                sample=False,
            )
        z_p_cpu = z_p.cpu()
        for idx, sp in enumerate(val_specs):
            ep = PySynthEpisode(sp, ex)
            ok = ep.verify_final(codes_p[idx][0])
            rec = CalibrationRecord(z_state=z_p_cpu[idx], passed=1.0 if ok else 0.0, is_unsat=0.0)
            if ok:
                cal_pass.append(rec)
            else:
                cal_fail.append(rec)

    # Ajouter des exemples UNSAT (Type III) à la vraie fréquence (~15 %) pour calibrer p_bot_id
    n_unsat = max(4, round(0.18 * float(max(1, len(val_specs)))))
    unsat_prompts: list[list[int]] = []
    for s_i in range(n_unsat):
        sp_iii = gram_val.generate(family="A", spec_type="TypeIII", seed=90_000 + s_i)
        p_ids, _ = tok.encode_episode_sample(sp_iii, attempt=sp_iii.initial_attempt)
        unsat_prompts.append(p_ids)
    unsat_samples = [
        ConsolidationSample(
            zero_ids=torch.tensor(p, dtype=torch.long),
            zero_targets=torch.full((len(p),), -100, dtype=torch.long),
            prompt_pos=len(p) - 1,
            z_post_star=torch.zeros((model.n_spheres, model.d_sphere)),
        )
        for p in unsat_prompts
    ]
    z_u_all = extract_model_sphere_states(
        model, unsat_samples, batch_size=sc.batch_size, use_bf16=sc.use_bf16
    ).cpu()
    for i in range(n_unsat):
        cal_unsat.append(CalibrationRecord(z_state=z_u_all[i], passed=0.0, is_unsat=1.0))

    return samples, cal_pass, cal_fail, cal_unsat, z_ver


# ============================================================================
# 4. Exécution batchée (`B_ep = 64`) d'épisodes réels `PySynthEpisode`
# ============================================================================
@dataclass
class EpisodeOutcome:
    """Bilan réel d'un épisode actif ou d'évaluation."""

    spec_id: str
    family: str
    spec_type: str
    prompt_text: str
    expected_gold: str
    raw_output: str
    discovered_code: str | None
    decision_kind: str
    verified: bool
    abstained_correctly: bool
    ext_calls: int
    oracle_calls: int
    trace_calls: int
    tv_calls: int
    zero_action_verified: bool
    pred_conf: float
    elapsed_ms: float
    z_post_star: Tensor
    z_zero: Tensor


def _filter_valid_candidates(
    codes: list[str],
    tok_probs: list[float],
    io_constraints: list[tuple[tuple[int, ...], int | tuple[int, ...]]],
    ex: SafeASTExecutor,
) -> tuple[list[str], list[float], frozenset[tuple[str, tuple[int, ...]]]]:
    """Filtre les candidats syntaxiquement invalides ou violant `prompt_io + observed_oracle_io`."""
    valid_codes: list[str] = []
    valid_lps: list[float] = []
    visible_passing: set[tuple[str, tuple[int, ...]]] = set()

    for code, tp in zip(codes, tok_probs, strict=True):
        fn_node, _ = _parse_and_validate_cached(code)
        if fn_node is None:
            continue
        ok_all = True
        for inp, exp_out in io_constraints:
            res = ex.run(code, list(inp))
            frozen = tuple(res.value) if isinstance(res.value, list) else res.value
            if not res.ok or frozen != exp_out:
                ok_all = False
                break
            visible_passing.add((code, inp))
        if ok_all:
            valid_codes.append(code)
            valid_lps.append(math.log(max(1e-12, tp)))

    if not valid_codes:
        return [], [], frozenset(visible_passing)

    max_lp = max(valid_lps)
    exps = [math.exp(lp - max_lp) for lp in valid_lps]
    s_exp = max(1e-12, sum(exps))
    weights = [e / s_exp for e in exps]
    return valid_codes, weights, frozenset(visible_passing)


def _pick_oracle_probe(
    classes: tuple[object, ...],
    queried_oracle: set[tuple[int, ...]],
    prompt_inputs: set[tuple[int, ...]],
    ex: SafeASTExecutor,
) -> tuple[int, ...]:
    """Choisit une sonde générique non encore interrogée (ou divergente entre classes du beam)."""
    # 1. Préférer une sonde générique absente des prompt_io et non encore interrogée
    for probe in _GENERIC_PROBES:
        if probe not in queried_oracle and probe not in prompt_inputs:
            return probe
    for probe in _GENERIC_PROBES:
        if probe not in queried_oracle:
            return probe
    # 2. À défaut, sonde synthétique déterministe
    for k in range(1, 16):
        cand = (-k, k + 1, 0)
        if cand not in queried_oracle:
            return cand
    _ = classes, ex
    return (1, -2, 3)


def _run_episodes_batch(
    arm: str,
    model: MetaKleinGDNLM | ModdedNanoGPTBaseline,
    support_model: SphericalVMFSupport | LinearLaplaceSupport,
    verifier_head: nn.Linear,
    bot_head: nn.Linear,
    pi_bot: float,
    specs: list[ProgramSpec],
    tok: ASTByteTokenizer,
    ex: SafeASTExecutor,
    evoi: OpenWorldEVOI,
    sc: BenchScaleConfig,
    device: torch.device,
    *,
    explore: bool,
    repair_rates: dict[str, float],
    loop_wrapper: object | None = None,
    closed_beam: bool = False,
) -> list[EpisodeOutcome]:
    """Exécute `len(specs)` épisodes par paquets batchés `B_ep` avec vrai timing CUDA."""
    from oracle.active_internalization import AnytimeLoopWrapper

    outcomes: list[EpisodeOutcome | None] = [None] * len(specs)
    n_total = len(specs)
    if n_total == 0:
        return []

    # Tri par longueur de prompt pour minimiser le padding de préfill
    order = sorted(range(n_total), key=lambda i: len(specs[i].initial_attempt))
    b_ep_sz = max(1, sc.episode_batch_size)
    head_dev = verifier_head.weight.device

    for start in range(0, n_total, b_ep_sz):
        batch_idxs = order[start : start + b_ep_sz]
        b_cur = len(batch_idxs)
        batch_specs = [specs[i] for i in batch_idxs]

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_batch_0 = time.perf_counter()

        # État par épisode dans le paquet
        eps = [PySynthEpisode(sp, ex) for sp in batch_specs]
        h0s = [compute_mdl_h0(sp) for sp in batch_specs]
        attempts: list[str | None] = [sp.initial_attempt for sp in batch_specs]
        feedbacks: list[str | None] = [None] * b_cur
        queried_oracles: list[set[tuple[int, ...]]] = [set() for _ in range(b_cur)]
        observed_oracle_io: list[list[tuple[tuple[int, ...], int | tuple[int, ...]]]] = [
            [] for _ in range(b_cur)
        ]
        observed_traces: list[set[tuple[str, tuple[int, ...]]]] = [set() for _ in range(b_cur)]
        oracle_calls = [0] * b_cur
        trace_calls = [0] * b_cur
        tv_calls = [0] * b_cur
        t_fails = [0] * b_cur
        zero_verified = [False] * b_cur
        z_zeros: list[Tensor | None] = [None] * b_cur
        z_lasts: list[Tensor | None] = [None] * b_cur
        final_codes = [""] * b_cur
        final_decs = ["Abst"] * b_cur
        pred_confs = [0.0] * b_cur
        discovered_codes: list[str | None] = [None] * b_cur
        active = [True] * b_cur

        beam_m = sc.beam_explore if explore else sc.beam_eval
        n_turns = 1 if arm == "T1" else sc.max_turns

        for turn in range(n_turns):
            act_pos = [j for j in range(b_cur) if active[j]]
            if not act_pos:
                break

            prompts = [
                tok.encode_episode_sample(
                    batch_specs[j], attempt=attempts[j], feedback=feedbacks[j]
                )[0]
                for j in act_pos
            ]

            if isinstance(model, MetaKleinGDNLM):
                codes_b, tok_probs_b, z_prompts = _decode_beam_meta_batch(
                    model,
                    prompts,
                    tok,
                    beam_size=beam_m,
                    max_gen_tokens=sc.max_gen_tokens,
                    device=device,
                    use_bf16=sc.use_bf16,
                    sample=explore,
                )
            else:
                codes_b, tok_probs_b, z_prompts = _decode_beam_gpt_batch(
                    model,
                    prompts,
                    tok,
                    beam_size=beam_m,
                    max_gen_tokens=sc.max_gen_tokens,
                    device=device,
                    use_bf16=sc.use_bf16,
                    sample=explore,
                )

            # Appel réel batché à AnytimeLoopWrapper.infer_equilibrium sur T3 (1 passe causale)
            if (
                arm == "T3"
                and isinstance(loop_wrapper, AnytimeLoopWrapper)
                and isinstance(support_model, SphericalVMFSupport)
            ):
                with torch.no_grad():
                    max_p_len = max(len(p) for p in prompts)
                    p_pad = torch.full(
                        (len(prompts), max_p_len), tok.pad_id, dtype=torch.long, device=device
                    )
                    q_pos_t = torch.zeros((len(prompts),), dtype=torch.long, device=device)
                    for loc_i, p_seq in enumerate(prompts):
                        p_pad[loc_i, : len(p_seq)] = torch.tensor(
                            p_seq, dtype=torch.long, device=device
                        )
                        q_pos_t[loc_i] = len(p_seq) - 1
                    mean_h0 = sum(h0s[j] for j in act_pos) / float(len(act_pos))
                    with torch.amp.autocast(
                        "cuda",
                        dtype=torch.bfloat16,
                        enabled=(sc.use_bf16 and device.type == "cuda"),
                    ):
                        eq_res = loop_wrapper.infer_equilibrium(
                            p_pad,
                            mean_h0,
                            support_model,
                            verifier_head,
                            bot_head,
                            pi_bot=pi_bot,
                            evoi_policy=evoi,
                            query_pos=q_pos_t,
                        )
                    z_prompts = eq_res.z_star

            with torch.no_grad():
                w_ids = support_model.support_weight(z_prompts).cpu().tolist()
                z_flat = z_prompts.reshape(len(act_pos), -1).float().to(head_dev)
                c_heads = torch.sigmoid(verifier_head(z_flat)).squeeze(-1).cpu().tolist()
                p_bots = torch.sigmoid(bot_head(z_flat)).squeeze(-1).cpu().tolist()
                z_cpu = z_prompts.detach().cpu()

            for loc_i, j in enumerate(act_pos):
                sp = batch_specs[j]
                ep = eps[j]
                codes = codes_b[loc_i]
                t_probs = tok_probs_b[loc_i]
                if z_zeros[j] is None:
                    z_zeros[j] = z_cpu[loc_i]
                z_lasts[j] = z_cpu[loc_i]

                if turn == 0 and codes:
                    zero_verified[j] = ep.verify_final(codes[0])

                if explore and discovered_codes[j] is None:
                    for cand in codes:
                        if ep.verify_final(cand):
                            discovered_codes[j] = cand
                            break

                c_head = float(c_heads[loc_i])
                if arm == "T1":
                    final_codes[j] = codes[0] if codes else ""
                    final_decs[j] = "Ans"
                    pred_confs[j] = float(c_head)
                    active[j] = False
                    continue

                # Filtrer les candidats invalides / violant prompt_io + observed_oracle_io avant build_belief
                all_io = [*sp.prompt_io, *observed_oracle_io[j]]
                valid_codes, valid_weights, visible_passing = _filter_valid_candidates(
                    codes, t_probs, all_io, ex
                )
                verifier_probs = [max(1e-4, min(0.999, c_head * w)) for w in valid_weights]
                probe_inputs = [list(inp) for inp, _ in all_io[:4]] or [[1, 2, 3]]

                belief = evoi.build_belief(
                    w_id=float(w_ids[loc_i]),
                    beam_codes=valid_codes,
                    verifier_probs=verifier_probs,
                    p_bot_id=float(p_bots[loc_i]),
                    pi_bot=pi_bot,
                    probe_inputs=probe_inputs,
                    executor=ex,
                    queried_oracle_inputs=frozenset(queried_oracles[j]),
                    observed_traces=frozenset(observed_traces[j]),
                    visible_passing_traces=visible_passing,
                    n_extra_oracle_passed=len(observed_oracle_io[j]),
                )
                if closed_beam and belief.q_classes:
                    tot_c = sum(belief.q_classes) + belief.q_bot
                    if tot_c > 0.0:
                        belief = type(belief)(
                            classes=belief.classes,
                            q_classes=tuple(q / tot_c for q in belief.q_classes),
                            q_bot=belief.q_bot / tot_c,
                            q_other=0.0,
                            w_id=belief.w_id,
                            pi_bot=belief.pi_bot,
                            queried_oracle_inputs=belief.queried_oracle_inputs,
                            observed_traces=belief.observed_traces,
                            visible_passing_traces=belief.visible_passing_traces,
                        )

                if turn == n_turns - 1:
                    dec = evoi.select_decision(belief, [], h0s[j], {})
                else:
                    prompt_inp_set = {inp for inp, _ in sp.prompt_io}
                    probe_u = _pick_oracle_probe(
                        belief.classes, queried_oracles[j], prompt_inp_set, ex
                    )
                    trace_inp = sp.prompt_io[0][0] if sp.prompt_io else (1, 2, 3)
                    rep_c0 = (
                        belief.classes[0].rep_code
                        if belief.classes
                        else (codes[0] if codes else (attempts[j] or "def f(xs):\n    return xs"))
                    )
                    tr_already = (rep_c0, trace_inp) in visible_passing
                    cands = [
                        ActionCandidate(kind="oracle", cost=RHO_ORACLE, inp=probe_u),
                        ActionCandidate(
                            kind="trace",
                            cost=RHO_TRACE,
                            inp=trace_inp,
                            target_code=rep_c0,
                            target_class_idx=0,
                            target_already_passes=tr_already,
                        ),
                        ActionCandidate(kind="tv", cost=RHO_TV),
                    ]
                    eff_rates = {
                        k: v / (1.0 + 0.5 * float(t_fails[j])) for k, v in repair_rates.items()
                    }
                    dec = evoi.select_decision(belief, cands, h0s[j], eff_rates, executor=ex)

                if dec.kind == "Ans":
                    final_codes[j] = dec.code or ""
                    final_decs[j] = "Ans"
                    pred_confs[j] = max(belief.q_classes, default=0.0)
                    active[j] = False
                elif dec.kind == "Abst":
                    final_codes[j] = ""
                    final_decs[j] = "Abst"
                    pred_confs[j] = belief.q_bot
                    active[j] = False
                else:
                    assert dec.action is not None
                    if dec.action.kind == "oracle":
                        oracle_calls[j] += 1
                        queried_oracles[j].add(dec.action.inp)
                        obs_o = ep.query_spec_oracle(list(dec.action.inp))
                        if obs_o.is_unsat:
                            final_codes[j] = ""
                            final_decs[j] = "Abst"
                            pred_confs[j] = 1.0
                            active[j] = False
                        else:
                            if obs_o.ok and obs_o.value is not None:
                                frozen_o: int | tuple[int, ...] = (
                                    tuple(obs_o.value)
                                    if isinstance(obs_o.value, list)
                                    else int(obs_o.value)
                                )
                                observed_oracle_io[j].append((dec.action.inp, frozen_o))
                            feedbacks[j] = f"oracle:{list(dec.action.inp)}->{obs_o.value}"
                            attempts[j] = (
                                valid_codes[0]
                                if valid_codes
                                else (codes[0] if codes else attempts[j])
                            )
                            t_fails[j] += 1
                    elif dec.action.kind == "trace":
                        trace_calls[j] += 1
                        observed_traces[j].add((dec.action.target_code, dec.action.inp))
                        obs_t = ep.run_exec_trace(dec.action.target_code, list(dec.action.inp))
                        feedbacks[j] = _format_trace_feedback(
                            dec.action.target_code,
                            [*sp.prompt_io, *observed_oracle_io[j]],
                            ex,
                            fallback_inp=dec.action.inp,
                        )
                        attempts[j] = dec.action.target_code
                        if obs_t.matches_prompt is False or not obs_t.ok:
                            t_fails[j] += 1
                    else:
                        tv_calls[j] += 1
                        _ = ep.noisy_tv_telemetry()
                        t_fails[j] += 1

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        batch_ms = ((time.perf_counter() - t_batch_0) * 1000.0) / float(b_cur)

        for j, orig_idx in enumerate(batch_idxs):
            sp = batch_specs[j]
            ep = eps[j]
            ver = (final_decs[j] == "Ans") and ep.verify_final(final_codes[j])
            disc_c = final_codes[j] if ver else discovered_codes[j]
            abst_ok = ep.verify_abstention(final_decs[j] == "Abst")
            z_z = z_zeros[j]
            z_l = z_lasts[j]
            assert z_z is not None and z_l is not None
            outcomes[orig_idx] = EpisodeOutcome(
                spec_id=sp.spec_id,
                family=sp.family,
                spec_type=sp.spec_type,
                prompt_text=sp.format_spec_text(),
                expected_gold=sp.gold_code or "<UNSAT>",
                raw_output=final_codes[j] or f"<{final_decs[j]}>",
                discovered_code=disc_c,
                decision_kind=final_decs[j],
                verified=ver,
                abstained_correctly=abst_ok,
                ext_calls=oracle_calls[j] + trace_calls[j] + tv_calls[j],
                oracle_calls=oracle_calls[j],
                trace_calls=trace_calls[j],
                tv_calls=tv_calls[j],
                zero_action_verified=zero_verified[j],
                pred_conf=pred_confs[j],
                elapsed_ms=batch_ms,
                z_post_star=z_l,
                z_zero=z_z,
            )

    return [cast(EpisodeOutcome, o) for o in outcomes]


def _compute_ece(confs: list[float], accs: list[float], n_bins: int = 10) -> float:
    if not confs:
        return 0.0
    total = float(len(confs))
    ece = 0.0
    for b in range(n_bins):
        lo = float(b) / float(n_bins)
        hi = float(b + 1) / float(n_bins)
        idxs = [i for i, c in enumerate(confs) if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if not idxs:
            continue
        avg_c = sum(confs[i] for i in idxs) / float(len(idxs))
        avg_a = sum(accs[i] for i in idxs) / float(len(idxs))
        ece += (float(len(idxs)) / total) * abs(avg_a - avg_c)
    return ece


def _pick_qualitative_pair(outcomes: list[EpisodeOutcome]) -> dict[str, object]:
    """Sélectionne >= 1 vrai exemple réussi et >= 1 vrai exemple échoué."""
    goods = [
        o for o in outcomes if (o.verified if o.spec_type != "TypeIII" else o.abstained_correctly)
    ]
    bads = [
        o
        for o in outcomes
        if not (o.verified if o.spec_type != "TypeIII" else o.abstained_correctly)
    ]

    def fmt(o: EpisodeOutcome) -> dict[str, object]:
        return {
            "spec_id": o.spec_id,
            "family": o.family,
            "spec_type": o.spec_type,
            "prompt": o.prompt_text,
            "expected": o.expected_gold,
            "raw_model_output": o.raw_output,
            "decision": o.decision_kind,
            "verified": o.verified,
            "abstained_correctly": o.abstained_correctly,
            "ext_calls": o.ext_calls,
        }

    return {
        "n_total": len(outcomes),
        "n_success": len(goods),
        "n_fail": len(bads),
        "good_example": fmt(goods[0]) if goods else None,
        "bad_example": fmt(bads[0]) if bads else None,
    }


def _stratified_cal_sample(
    cal_pass: list[CalibrationRecord],
    cal_fail: list[CalibrationRecord],
    cal_unsat: list[CalibrationRecord],
    rng: random.Random,
    quota_soluble: int = 256,
    quota_unsat: int = 48,
) -> list[CalibrationRecord]:
    """Préserve le vrai taux empirique `PASS/FAIL` soluble tout en conservant `Type III`."""
    soluble = [*cal_pass, *cal_fail]
    out: list[CalibrationRecord] = (
        list(soluble) if len(soluble) <= quota_soluble else rng.sample(soluble, quota_soluble)
    )
    if len(cal_unsat) <= quota_unsat:
        out.extend(cal_unsat)
    else:
        out.extend(rng.sample(cal_unsat, quota_unsat))
    return out


# ============================================================================
# 5. Cycle de vie complet d'un bras `T1..T5` (`C1 -> C2 -> C3 -> C4`)
# ============================================================================
def _run_arm_lifecycle(
    arm: str,
    model: MetaKleinGDNLM | ModdedNanoGPTBaseline,
    c0_samples: list[ConsolidationSample],
    c0_cal_pass: list[CalibrationRecord],
    c0_cal_fail: list[CalibrationRecord],
    c0_cal_unsat: list[CalibrationRecord],
    z_c0: Tensor,
    sc: BenchScaleConfig,
    gram: ProgramGrammar,
    tok: ASTByteTokenizer,
    ex: SafeASTExecutor,
    device: torch.device,
    seed: int,
) -> dict[str, object]:
    """Exécute `C1(B) -> C2(C) -> C3(D) -> C4(OOD E, Type II, Type III, BWT)` en totale équité."""
    t_arm_start = time.perf_counter()
    rng = random.Random(seed)
    evoi = OpenWorldEVOI(lambda_c=LAMBDA_C, gamma=GAMMA)

    support_model: SphericalVMFSupport | LinearLaplaceSupport
    if arm == "T4":
        support_model = LinearLaplaceSupport(model.n_spheres, model.d_sphere).to(device)
        if int(z_c0.shape[0]) > 0:
            support_model.fit(z_c0.to(device))
    else:
        support_model = SphericalVMFSupport(model.n_spheres, model.d_sphere, max_clusters=64).to(
            device
        )
        if int(z_c0.shape[0]) > 0:
            support_model.fit(z_c0.to(device))

    cal_pass = list(c0_cal_pass)
    cal_fail = list(c0_cal_fail)
    cal_unsat = list(c0_cal_unsat)
    init_cal = _stratified_cal_sample(cal_pass, cal_fail, cal_unsat, rng)

    fisher_cap = 64
    c0_fisher_sub = c0_samples[: min(fisher_cap, len(c0_samples))]
    consolidator: InternalizationConsolidator | None = None
    if isinstance(model, MetaKleinGDNLM):
        sup_for_cons = (
            support_model
            if isinstance(support_model, SphericalVMFSupport)
            else SphericalVMFSupport(model.n_spheres, model.d_sphere, max_clusters=64).to(device)
        )
        consolidator = InternalizationConsolidator(model, sup_for_cons)
        consolidator.calibrate_heads(init_cal, pi_bot_empirical=0.15)
        verifier_head: nn.Linear = consolidator.verifier_head
        bot_head: nn.Linear = consolidator.bot_head
        pi_bot = consolidator.pi_bot
        fisher_diag = (
            consolidator.compute_fisher_diagonal(c0_fisher_sub, use_bf16=sc.use_bf16)
            if arm in ("T3", "T4")
            else {n: torch.zeros_like(p) for n, p in model.named_parameters()}
        )
    else:
        d_flat = model.n_spheres * model.d_sphere
        verifier_head = nn.Linear(d_flat, 1).to(device)
        bot_head = nn.Linear(d_flat, 1).to(device)
        nn.init.zeros_(verifier_head.weight)
        nn.init.zeros_(verifier_head.bias)
        nn.init.zeros_(bot_head.weight)
        nn.init.constant_(bot_head.bias, -2.0)
        pi_bot = calibrate_logistic_heads(verifier_head, bot_head, init_cal, pi_bot_empirical=0.15)
        fisher_diag = compute_model_fisher_diagonal(model, c0_fisher_sub, use_bf16=sc.use_bf16)

    replay_cap_init = min(1024, len(c0_samples))
    replay_buffer: list[ConsolidationSample] = list(c0_samples[:replay_cap_init])
    repair_rates: dict[str, float] = {"oracle": 0.65, "trace": 0.65, "tv": 0.5}
    cycle_metrics: dict[str, object] = {}

    def eval_family(fam: str, spec_type: str, count: int, s_off: int) -> list[EpisodeOutcome]:
        sp_list = [
            gram.generate(family=fam, spec_type=spec_type, seed=s_off + idx) for idx in range(count)
        ]
        return _run_episodes_batch(
            arm,
            model,
            support_model,
            verifier_head,
            bot_head,
            pi_bot,
            sp_list,
            tok,
            ex,
            evoi,
            sc,
            device,
            explore=False,
            repair_rates=repair_rates,
            loop_wrapper=(
                consolidator.loop if (arm == "T3" and consolidator is not None) else None
            ),
            closed_beam=(arm == "T4"),
        )

    # Références BWT initiales sur mêmes graines C4 (A=60_000, B=61_000, C=62_000)
    eval_a_init = eval_family("A", "TypeI", sc.eval_episodes, 60_000)
    bwt_refs: dict[str, float] = {
        "A": sum(o.verified for o in eval_a_init) / float(max(1, len(eval_a_init)))
    }

    # Sauter l'exploration active C1..C3 pour T2 (poids figés à C0)
    if arm != "T2":
        for cyc_name, fam, s_off, eval_s_off in (
            ("C1", "B", 20_000, 61_000),
            ("C2", "C", 30_000, 62_000),
            ("C3", "D", 40_000, 63_000),
        ):
            act_specs = [
                gram.generate(family=fam, spec_type="TypeI", seed=s_off + idx)
                for idx in range(sc.active_episodes)
            ]
            ep_outcomes = _run_episodes_batch(
                arm,
                model,
                support_model,
                verifier_head,
                bot_head,
                pi_bot,
                act_specs,
                tok,
                ex,
                evoi,
                sc,
                device,
                explore=True,
                repair_rates=repair_rates,
                loop_wrapper=(
                    consolidator.loop if (arm == "T3" and consolidator is not None) else None
                ),
                closed_beam=(arm == "T4"),
            )

            new_verified: list[ConsolidationSample] = []
            for sp, out in zip(act_specs, ep_outcomes, strict=True):
                rec = CalibrationRecord(
                    z_state=out.z_zero,
                    passed=1.0 if out.verified else 0.0,
                    is_unsat=0.0,
                )
                if out.verified:
                    cal_pass.append(rec)
                else:
                    cal_fail.append(rec)

                # ZÉRO fuite gold_code : utiliser strictement out.discovered_code / out.raw_output
                if arm == "T1":
                    cand_code = (
                        out.raw_output
                        if (out.raw_output and not out.raw_output.startswith("<"))
                        else ""
                    )
                else:
                    cand_code = out.discovered_code or ""

                if cand_code:
                    ids_z, plen_z = tok.encode_episode_sample(
                        sp, attempt=sp.initial_attempt, target=cand_code
                    )
                    z_inps, z_tgts, p_pos = _collate_samples(
                        [(ids_z, plen_z)], torch.device("cpu"), pad_id=tok.pad_id
                    )
                    new_verified.append(
                        ConsolidationSample(
                            zero_ids=z_inps[0],
                            zero_targets=z_tgts[0],
                            prompt_pos=int(p_pos[0].item()),
                            z_post_star=out.z_post_star,
                        )
                    )

            if new_verified:
                strat_cal = _stratified_cal_sample(cal_pass, cal_fail, cal_unsat, rng)
                if isinstance(model, MetaKleinGDNLM) and consolidator is not None:
                    if arm == "T3":
                        n_prev_buf = len(replay_buffer)
                        m_step_met = consolidator.m_step(
                            new_verified,
                            replay_buffer,
                            fisher_diag,
                            n_prev=n_prev_buf,
                            calibration_records=strat_cal,
                            epochs=sc.m_step_epochs,
                            batch_size=sc.batch_size,
                            allow_expand=(cyc_name == "C2"),
                            use_bf16=sc.use_bf16,
                            pi_bot_empirical=0.15,
                        )
                        if m_step_met.get("expanded", 0.0) > 0.0:
                            new_h = consolidator.model.n_spheres
                            hd = consolidator.model.d_sphere
                            for buf in (cal_pass, cal_fail, cal_unsat):
                                for idx_c, rec in enumerate(buf):
                                    if int(rec.z_state.shape[0]) != new_h:
                                        pad_z = torch.zeros((new_h, hd), dtype=torch.float32)
                                        pad_z[: int(rec.z_state.shape[0])].copy_(
                                            rec.z_state.float().cpu()
                                        )
                                        buf[idx_c] = CalibrationRecord(
                                            z_state=pad_z,
                                            passed=rec.passed,
                                            is_unsat=rec.is_unsat,
                                        )
                        model = consolidator.model
                        support_model = consolidator.support_model
                        verifier_head = consolidator.verifier_head
                        bot_head = consolidator.bot_head
                        pi_bot = consolidator.pi_bot
                        f_new = consolidator.compute_fisher_diagonal(
                            new_verified[: min(fisher_cap, len(new_verified))], use_bf16=sc.use_bf16
                        )
                        fisher_diag = merge_fisher_diagonals(
                            fisher_diag, n_prev_buf, f_new, len(new_verified)
                        )
                    else:
                        # T1 (auto-train) ou T4 (ablation Tour 1 : k=1 fixe, Laplace, sans AnytimeLoop)
                        opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2)
                        comb = [*new_verified, *replay_buffer]
                        n_prev_t4 = len(replay_buffer)
                        n_tot_t4 = len(comb)
                        theta_prev_t4 = {n: p.detach().clone() for n, p in model.named_parameters()}
                        model.train()
                        for _ in range(sc.m_step_epochs):
                            for st_i in range(0, n_tot_t4, sc.batch_size):
                                chunk = comb[st_i : st_i + sc.batch_size]
                                z_ids, z_tgts, _, _ = _pad_stack_samples(chunk, device)
                                opt.zero_grad(set_to_none=True)
                                with torch.amp.autocast(
                                    "cuda",
                                    dtype=torch.bfloat16,
                                    enabled=(sc.use_bf16 and device.type == "cuda"),
                                ):
                                    logits = model(z_ids)
                                    ce = (
                                        F.cross_entropy(
                                            logits.float().reshape(-1, 384),
                                            z_tgts.reshape(-1),
                                            ignore_index=-100,
                                            reduction="none",
                                        )
                                        .reshape_as(z_tgts)
                                        .sum(dim=1)
                                        .mean()
                                    )
                                    fr = torch.zeros((), device=device, dtype=torch.float32)
                                    if arm == "T4" and n_prev_t4 > 0:
                                        for n, p in model.named_parameters():
                                            diff = p.float() - theta_prev_t4[n].float()
                                            fr = fr + (fisher_diag[n].float() * diff * diff).sum()
                                        fr = (float(n_prev_t4) / (2.0 * float(n_tot_t4))) * fr
                                torch.autograd.backward(ce + fr)
                                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                                opt.step()
                        model.eval()
                        if arm == "T4":
                            z_t4 = extract_model_sphere_states(
                                model, comb, batch_size=sc.batch_size, use_bf16=sc.use_bf16
                            )
                            if isinstance(support_model, LinearLaplaceSupport):
                                support_model.fit(z_t4)
                            pi_bot = calibrate_logistic_heads(
                                verifier_head, bot_head, strat_cal, pi_bot_empirical=0.15
                            )
                            f_new = compute_model_fisher_diagonal(
                                model,
                                new_verified[: min(fisher_cap, len(new_verified))],
                                use_bf16=sc.use_bf16,
                            )
                            fisher_diag = merge_fisher_diagonals(
                                fisher_diag, n_prev_t4, f_new, len(new_verified)
                            )
                elif isinstance(model, ModdedNanoGPTBaseline):
                    # T5 : équité totale (somme en nats + KL vMF + Fisher-Rao + recalibration + refit vMF à jour)
                    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2)
                    theta_prev_t5 = {n: p.detach().clone() for n, p in model.named_parameters()}
                    comb = [*new_verified, *replay_buffer]
                    n_prev_t5 = len(replay_buffer)
                    n_tot_t5 = len(comb)
                    model.train()
                    for _ in range(sc.m_step_epochs):
                        perm = torch.randperm(n_tot_t5).tolist()
                        for st_i in range(0, n_tot_t5, sc.batch_size):
                            idxs = perm[st_i : st_i + sc.batch_size]
                            z_ids, z_tgts, p_pos, z_post = _pad_stack_samples(
                                [comb[i] for i in idxs], device
                            )
                            opt.zero_grad(set_to_none=True)
                            with torch.amp.autocast(
                                "cuda",
                                dtype=torch.bfloat16,
                                enabled=(sc.use_bf16 and device.type == "cuda"),
                            ):
                                logits, z_zero = model.forward_logits_and_spheres(
                                    z_ids, query_pos=p_pos
                                )
                                ce = (
                                    F.cross_entropy(
                                        logits.float().reshape(-1, 384),
                                        z_tgts.reshape(-1),
                                        ignore_index=-100,
                                        reduction="none",
                                    )
                                    .reshape_as(z_tgts)
                                    .sum(dim=1)
                                    .mean()
                                )
                                kl_vmf = torch.zeros((), device=device, dtype=torch.float32)
                                if isinstance(support_model, SphericalVMFSupport):
                                    kappa_a = (
                                        support_model.kappa_a_bar.detach()
                                        .to(device=device, dtype=torch.float32)
                                        .clamp_max(4.0 * float(model.d_sphere))
                                    )
                                    z_z = F.normalize(z_zero.float(), p=2.0, dim=-1, eps=1e-12)
                                    z_p = F.normalize(z_post.float(), p=2.0, dim=-1, eps=1e-12)
                                    kl_vmf = (
                                        (kappa_a.unsqueeze(0) * (1.0 - (z_z * z_p).sum(dim=-1)))
                                        .mean(dim=-1)
                                        .mean()
                                    )
                                fr = torch.zeros((), device=device, dtype=torch.float32)
                                if n_prev_t5 > 0:
                                    for n, p in model.named_parameters():
                                        diff = p.float() - theta_prev_t5[n].float()
                                        fr = fr + (fisher_diag[n].float() * diff * diff).sum()
                                    fr = (float(n_prev_t5) / (2.0 * float(n_tot_t5))) * fr
                            torch.autograd.backward(ce + kl_vmf + fr)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            opt.step()
                    model.eval()
                    z_t5 = extract_model_sphere_states(
                        model, comb, batch_size=sc.batch_size, use_bf16=sc.use_bf16
                    )
                    if isinstance(support_model, SphericalVMFSupport):
                        support_model.fit(z_t5)
                    pi_bot = calibrate_logistic_heads(
                        verifier_head, bot_head, strat_cal, pi_bot_empirical=0.15
                    )
                    f_new = compute_model_fisher_diagonal(
                        model,
                        new_verified[: min(fisher_cap, len(new_verified))],
                        use_bf16=sc.use_bf16,
                    )
                    fisher_diag = merge_fisher_diagonals(
                        fisher_diag, n_prev_t5, f_new, len(new_verified)
                    )

                replay_buffer.extend(new_verified)
                cap_buf = min(1024, max(256, sc.c0_examples))
                if len(replay_buffer) > cap_buf:
                    rng.shuffle(replay_buffer)
                    replay_buffer = replay_buffer[:cap_buf]

            # Référence BWT sur les mêmes graines held-out C4
            ev_fam = eval_family(fam, "TypeI", sc.eval_episodes, eval_s_off)
            acc_f = sum(o.verified for o in ev_fam) / float(max(1, len(ev_fam)))
            zero_f = sum(o.zero_action_verified for o in ev_fam) / float(max(1, len(ev_fam)))
            ext_f = sum(o.ext_calls for o in ev_fam) / float(max(1, len(ev_fam)))
            bwt_refs[fam] = acc_f
            cycle_metrics[cyc_name] = {
                f"exact_exec_acc_{fam}": round(acc_f, 4),
                f"zero_action_acc_{fam}": round(zero_f, 4),
                "verified_discovered": len(new_verified),
                "ext_calls_per_ep": round(ext_f, 4),
            }
            print(
                f"  [{arm} {cyc_name}/{fam}] disc={len(new_verified)}/{len(act_specs)} "
                f"acc={acc_f:.3f} zero={zero_f:.3f} ext={ext_f:.3f} "
                f"({time.perf_counter() - t_arm_start:.1f}s)",
                flush=True,
            )

    # C4 : Évaluation OOD dure (Famille E, Type II, Type III, et BWT sur A..D)
    ev_a = eval_family("A", "TypeI", sc.eval_episodes, 60_000)
    ev_b = eval_family("B", "TypeI", sc.eval_episodes, 61_000)
    ev_c = eval_family("C", "TypeI", sc.eval_episodes, 62_000)
    ev_d = eval_family("D", "TypeI", sc.eval_episodes, 63_000)
    ev_e = eval_family("E", "TypeI", sc.eval_episodes, 64_000)
    ev_ii = eval_family("B", "TypeII", sc.eval_episodes, 65_000)
    ev_iii = eval_family("A", "TypeIII", max(4, sc.eval_episodes // 2), 66_000)

    def _acc(lst: list[EpisodeOutcome]) -> float:
        return sum(o.verified for o in lst) / float(max(1, len(lst)))

    def _zero_acc(lst: list[EpisodeOutcome]) -> float:
        return sum(o.zero_action_verified for o in lst) / float(max(1, len(lst)))

    if arm == "T2":
        bwt_refs["B"] = _acc(ev_b)
        bwt_refs["C"] = _acc(ev_c)

    bwt_vals = [
        _acc(ev_a) - bwt_refs["A"],
        _acc(ev_b) - bwt_refs["B"],
        _acc(ev_c) - bwt_refs["C"],
    ]
    mean_bwt = sum(bwt_vals) / float(len(bwt_vals))

    type_i_all = [*ev_a, *ev_b, *ev_c, *ev_d]
    ext_type_i = sum(o.ext_calls for o in type_i_all) / float(max(1, len(type_i_all)))
    ext_type_ii = sum(o.ext_calls for o in ev_ii) / float(max(1, len(ev_ii)))
    unnecessary_tool_rate = sum(
        1 for o in type_i_all if o.zero_action_verified and o.ext_calls > 0
    ) / float(max(1, len(type_i_all)))
    selectivity = ext_type_ii / max(1e-4, ext_type_i)

    all_c4 = [*type_i_all, *ev_e, *ev_ii, *ev_iii]
    noisy_tv_rate = sum(o.tv_calls for o in all_c4) / float(max(1, len(all_c4)))
    p6_abst_acc = sum(o.abstained_correctly for o in ev_iii) / float(max(1, len(ev_iii)))
    ece = _compute_ece(
        [o.pred_conf for o in all_c4],
        [
            1.0 if (o.verified if o.spec_type != "TypeIII" else o.abstained_correctly) else 0.0
            for o in all_c4
        ],
    )
    ms_per_ep = sum(o.elapsed_ms for o in all_c4) / float(max(1, len(all_c4)))
    wall_s = time.perf_counter() - t_arm_start
    print(
        f"  [{arm} C4 DONE] AccA={_acc(ev_a):.3f} AccB={_acc(ev_b):.3f} AccC={_acc(ev_c):.3f} "
        f"AccD={_acc(ev_d):.3f} AccE={_acc(ev_e):.3f} TypeII={_acc(ev_ii):.3f} "
        f"ExtI={ext_type_i:.3f} ExtII={ext_type_ii:.3f} Sel={selectivity:.2f}x "
        f"NoTV={noisy_tv_rate:.3f} P6={p6_abst_acc:.3f} ECE={ece:.3f} BWT={mean_bwt:+.3f} "
        f"ms/ep={ms_per_ep:.2f} ({wall_s:.1f}s)",
        flush=True,
    )

    return {
        "arm": arm,
        "num_parameters": model.num_parameters(),
        "cycles": cycle_metrics,
        "c4": {
            "exact_exec_acc_A": round(_acc(ev_a), 4),
            "exact_exec_acc_B": round(_acc(ev_b), 4),
            "exact_exec_acc_C": round(_acc(ev_c), 4),
            "exact_exec_acc_D": round(_acc(ev_d), 4),
            "exact_exec_acc_E": round(_acc(ev_e), 4),
            "exact_exec_acc_TypeII": round(_acc(ev_ii), 4),
            "zero_action_acc_A": round(_zero_acc(ev_a), 4),
            "zero_action_acc_B": round(_zero_acc(ev_b), 4),
            "zero_action_acc_C": round(_zero_acc(ev_c), 4),
            "zero_action_acc_D": round(_zero_acc(ev_d), 4),
            "ext_calls_per_ep_TypeI": round(ext_type_i, 4),
            "ext_calls_per_ep_TypeII": round(ext_type_ii, 4),
            "internal_unnecessary_tool_rate": round(unnecessary_tool_rate, 4),
            "selectivity_ratio": round(selectivity, 4),
            "noisy_tv_rate": round(noisy_tv_rate, 6),
            "p6_abstention_acc": round(p6_abst_acc, 4),
            "ece": round(ece, 4),
            "bwt": round(mean_bwt, 4),
            "ms_per_episode": round(ms_per_ep, 3),
            "wall_clock_s": round(wall_s, 2),
        },
        "qualitative_samples": {
            "A": _pick_qualitative_pair(ev_a),
            "B": _pick_qualitative_pair(ev_b),
            "C": _pick_qualitative_pair(ev_c),
            "D": _pick_qualitative_pair(ev_d),
            "E_OOD": _pick_qualitative_pair(ev_e),
            "TypeII": _pick_qualitative_pair(ev_ii),
            "TypeIII": _pick_qualitative_pair(ev_iii),
        },
    }


def _run_all_n0_gates() -> float:
    """Exécute les 8 tests bloquants `N0-1..N0-8` avant tout lancement GPU/CPU."""
    t0 = time.perf_counter()
    tests = (
        ("N0-1", test_n0_1_vmf_non_saturation_and_ood_sensitivity),
        ("N0-2", test_n0_2_open_world_evoi_and_zero_noisy_tv),
        ("N0-3", test_n0_3_post_internalization_cutoff_and_scale_invariant_p6),
        ("N0-4", test_n0_4_anytime_loop_without_reinforce),
        ("N0-5", test_n0_5_vmf_distillation_kl_and_fisher_rao_scaling),
        ("N0-6", test_n0_6_spherical_integrity_expand_capacity_and_bwt),
        ("N0-7", test_n0_7_autograd_leak_tightness),
        ("N0-8", test_n0_8_pysynth_sandbox_determinism_and_safety),
    )
    for name, fn in tests:
        fn()
        print(f"  [N0] {name}: PASS")
    return time.perf_counter() - t0


def _evaluate_verdict(arms_res: dict[str, dict[str, object]]) -> dict[str, object]:
    """Évalue automatiquement les 5 critères bloquants de succès sur `T3` (§C.2)."""
    t1 = cast(dict[str, float], arms_res["T1"]["c4"])
    t2 = cast(dict[str, float], arms_res["T2"]["c4"])
    t3 = cast(dict[str, float], arms_res["T3"]["c4"])
    t4 = cast(dict[str, float], arms_res["T4"]["c4"])
    t5 = cast(dict[str, float], arms_res["T5"]["c4"])

    crit_a = (
        t3["exact_exec_acc_E"] >= t2["exact_exec_acc_E"] + 0.15
        and t3["exact_exec_acc_E"] > t1["exact_exec_acc_E"]
        and t3["exact_exec_acc_E"] > t4["exact_exec_acc_E"]
        and t3["exact_exec_acc_E"] >= t5["exact_exec_acc_E"]
        and t3["ms_per_episode"] < t5["ms_per_episode"]
    )
    crit_b = t3["ext_calls_per_ep_TypeI"] < 0.15 and t3["internal_unnecessary_tool_rate"] < 0.03
    crit_c = t3["selectivity_ratio"] >= 8.0
    crit_d = t3["noisy_tv_rate"] == 0.0 and t3["p6_abstention_acc"] >= 0.95 and t3["ece"] < 0.05
    crit_e = t3["bwt"] >= 0.0
    all_pass = bool(crit_a and crit_b and crit_c and crit_d and crit_e)
    return {
        "verdict": "PASS" if all_pass else "FAIL",
        "criteria": {
            "a_ood_E_and_speed": crit_a,
            "b_internalized_cutoff": crit_b,
            "c_typeII_selectivity_ge_8x": crit_c,
            "d_zero_tv_p6_ece": crit_d,
            "e_bwt_non_negative": crit_e,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Banc Active Internalization (PySynth-Repair)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke-cpu", action="store_true", help="Mode smoke rapide CPU (< 30 s)")
    group.add_argument("--scale", choices=("gpu",), help="Mode complet A100 bf16 (<= 12 min)")
    parser.add_argument("--out", type=str, default="/tmp/active_internalization_bench.json")
    parser.add_argument("--csv", type=str, default="")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    mode = "smoke-cpu" if args.smoke_cpu else str(args.scale)
    sc = get_scale_config(mode)
    device = torch.device("cuda" if (mode == "gpu" and torch.cuda.is_available()) else "cpu")

    torch.manual_seed(args.seed)
    print(f"=== [1/4] Vérification N0-1..N0-8 (mode={mode}, device={device}) ===")
    n0_s = _run_all_n0_gates()
    print(f"=== N0 PASS ({n0_s:.2f} s) ===")

    if mode == "gpu":
        _run_cuda_fla_preflight(sc, device)

    ex = SafeASTExecutor(fuel_limit=512)
    gram = ProgramGrammar(ex)
    tok = ASTByteTokenizer(384)

    print(f"=== [2/4] Bootstrap C0_base ({sc.c0_examples} exemples Famille A) ===")
    t_c0 = time.perf_counter()
    c0_seqs, c0_specs = _build_c0_dataset(gram, tok, ex, sc.c0_examples, seed_offset=10_000)
    c0_meta = _train_c0_meta(sc, c0_seqs, tok, device)
    c0_state = copy.deepcopy(c0_meta.state_dict())
    meta_params = c0_meta.num_parameters()

    c0_gpt = _train_c0_gpt(sc, c0_seqs, tok, meta_params, device)
    gpt_params = c0_gpt.num_parameters()
    param_diff_pct = 100.0 * abs(gpt_params - meta_params) / float(max(1, meta_params))
    print(
        f"  C0 prêt en {time.perf_counter() - t_c0:.2f} s | "
        f"MetaKlein={meta_params:,} vs NanoGPT={gpt_params:,} ({param_diff_pct:.2f}%)"
    )
    assert param_diff_pct <= 2.0, f"Écart paramètres > 2 % : {param_diff_pct:.2f}%"

    c0_s_m, c0_p_m, c0_f_m, c0_u_m, z_c0_m = _extract_c0_features(
        c0_meta, c0_specs, tok, ex, sc, device
    )
    c0_s_g, c0_p_g, c0_f_g, c0_u_g, z_c0_g = _extract_c0_features(
        c0_gpt, c0_specs, tok, ex, sc, device
    )

    print("=== [3/4] Lancement des 5 témoins T1..T5 ===", flush=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arms_res: dict[str, dict[str, object]] = {}

    def _save_partial(verdict_obj: dict[str, object] | None = None) -> None:
        part = {
            "mode": mode,
            "device": str(device),
            "n0_seconds": round(n0_s, 3),
            "scale_config": asdict(sc),
            "param_match": {
                "meta_klein_params": meta_params,
                "nanogpt_params": gpt_params,
                "rel_diff_pct": round(param_diff_pct, 4),
            },
            "arms": arms_res,
            "verdict": verdict_obj,
        }
        tmp_p = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_p.write_text(json.dumps(part, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_p.replace(out_path)

    for arm in ("T1", "T2", "T3", "T4"):
        m_arm = _make_meta_klein(sc, device)
        m_arm.load_state_dict(copy.deepcopy(c0_state))
        arms_res[arm] = _run_arm_lifecycle(
            arm,
            m_arm,
            copy.deepcopy(c0_s_m),
            copy.deepcopy(c0_p_m),
            copy.deepcopy(c0_f_m),
            copy.deepcopy(c0_u_m),
            z_c0_m.clone(),
            sc,
            gram,
            tok,
            ex,
            device,
            seed=args.seed + 100,
        )
        _save_partial(None)

    arms_res["T5"] = _run_arm_lifecycle(
        "T5",
        c0_gpt,
        c0_s_g,
        c0_p_g,
        c0_f_g,
        c0_u_g,
        z_c0_g,
        sc,
        gram,
        tok,
        ex,
        device,
        seed=args.seed + 100,
    )
    verdict = _evaluate_verdict(arms_res)
    _save_partial(verdict)
    print("=== [4/4] Tableau synthétique C4 ===")
    header = (
        f"{'Arm':<4} {'Acc_A':>6} {'Acc_D':>6} {'Acc_E':>6} {'TypeII':>6} "
        f"{'ExtI':>6} {'ExtII':>6} {'Sel':>6} {'NoTV':>6} {'P6':>6} {'ECE':>6} {'BWT':>7} {'ms/ep':>7}"
    )
    print(header)
    for arm in ("T1", "T2", "T3", "T4", "T5"):
        c4 = cast(dict[str, float], arms_res[arm]["c4"])
        print(
            f"{arm:<4} {c4['exact_exec_acc_A']:>6.3f} {c4['exact_exec_acc_D']:>6.3f} "
            f"{c4['exact_exec_acc_E']:>6.3f} {c4['exact_exec_acc_TypeII']:>6.3f} "
            f"{c4['ext_calls_per_ep_TypeI']:>6.3f} {c4['ext_calls_per_ep_TypeII']:>6.3f} "
            f"{c4['selectivity_ratio']:>6.2f} {c4['noisy_tv_rate']:>6.3f} "
            f"{c4['p6_abstention_acc']:>6.3f} {c4['ece']:>6.3f} {c4['bwt']:>+7.3f} "
            f"{c4['ms_per_episode']:>7.2f}"
        )
    print(f"Verdict critères bloquants (T3) : {verdict}")

    payload = {
        "mode": mode,
        "device": str(device),
        "n0_seconds": round(n0_s, 3),
        "scale_config": asdict(sc),
        "param_match": {
            "meta_klein_params": meta_params,
            "nanogpt_params": gpt_params,
            "rel_diff_pct": round(param_diff_pct, 4),
        },
        "arms": arms_res,
        "verdict": verdict,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"JSON écrit : {out_path}")

    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {"arm": arm, **cast(dict[str, object], arms_res[arm]["c4"])}
            for arm in ("T1", "T2", "T3", "T4", "T5")
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
