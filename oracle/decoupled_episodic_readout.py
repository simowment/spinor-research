"""Readout épisodique découplé `2-niveaux` (`Bayes_2L` + `TTT-FK`, `Kraft = 1` causal)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from oracle.data_cleanup import FastCurriculumBPE
from oracle.looped_spinor_wy import compute_binary_auroc
from oracle.o1_memory_runtime import TttFkAdapter
from oracle.proto1_fast_latent import _sample_next_token_nucleus
from oracle.radial_readout_p6 import forward_pre_post_logits
from oracle.sl2c_spinor import KleinBoundedWYLM
from torch import Tensor

_LN2 = math.log(2.0)
_MIN_SUFFIX_THETA = 0.25
_MAX_SUFFIX_NK_EFF = 8.0
_VAR_SHRINK_STEPS = 16.0
_SuffixTables = list[dict[tuple[int, ...], dict[int, int]]]
SuffixMeta = list[tuple[dict[int, int] | None, int, float]]


def causal_whiten_l2(h: Tensor, eps: float = 1e-5) -> Tensor:
    """Blanchit `h` (`[T, D]` ou `[B, T, D]`) sur `0..t-1` uniquement puis normalise `L2`."""
    if h.ndim not in (2, 3) or h.shape[-1] == 0:
        raise ValueError(f"Forme attendue [T, D] ou [B, T, D], reçu {tuple(h.shape)}")
    t_len = int(h.shape[-2])
    if t_len == 0:
        return h.to(torch.float32)
    h_hat = F.normalize(h.to(torch.float64), p=2.0, dim=-1, eps=eps)
    cs, cs2 = torch.cumsum(h_hat, dim=-2), torch.cumsum(h_hat * h_hat, dim=-2)
    z0 = torch.zeros_like(h_hat[..., :1, :])
    pcs, pcs2 = (
        torch.cat((z0, cs[..., :-1, :]), dim=-2),
        torch.cat((z0, cs2[..., :-1, :]), dim=-2),
    )
    cnt = torch.arange(t_len, device=h.device, dtype=torch.float64).view(
        *(1,) * (h.ndim - 2), t_len, 1
    )
    csafe = cnt.clamp_min(1.0)
    mu = torch.where(cnt >= 1.0, pcs / csafe, z0)
    var = (pcs2 / csafe - mu * mu).clamp_min(0.0)
    w_var = (cnt / _VAR_SHRINK_STEPS).clamp(max=1.0)
    var_eff = w_var * var + (1.0 - w_var) * 1.0
    std = (var_eff + eps).sqrt()
    return F.normalize((h_hat - mu) / std, p=2.0, dim=-1, eps=eps).to(torch.float32)


def _nll_or_bpc(nll_tok: Tensor, tb: Tensor | None, tgt: Tensor) -> float:
    bits = float(nll_tok.sum().item()) / _LN2
    if tb is None:
        return bits / float(max(1, int(tgt.numel())))
    return bits / max(1.0, float(tb.to(tgt.device, torch.float32)[tgt].sum().item()))


def _latent_evidence_chunk(
    u_q: Tensor, u_all: Tensor, tgt: Tensor, t0: int, tau: float, top_k: int, v_sz: int
) -> tuple[Tensor, Tensor]:
    cl, tl = int(u_q.shape[0]), int(u_all.shape[0])
    rows = torch.arange(t0, t0 + cl, device=u_all.device).unsqueeze(1)
    cols = torch.arange(tl, device=u_all.device).unsqueeze(0)
    sim = torch.where(cols < rows, u_q @ u_all.T, torch.full((cl, tl), -1e9, device=u_all.device))
    vals, idx = torch.topk(sim, k=max(1, min(top_k, tl)), dim=-1)
    w = torch.where(
        vals > -1e8, torch.exp(((vals - 1.0) / tau).clamp(max=0.0)), torch.zeros_like(vals)
    )
    pa = torch.zeros((cl, v_sz), device=u_all.device, dtype=torch.float32)
    pa.scatter_add_(1, tgt[idx], w)
    return w.sum(dim=-1), pa


def _suffix_query_insert(
    tables: _SuffixTables,
    ids_l: list[int],
    t: int,
    max_k: int,
    theta0: float,
    rho: float,
    y_obs: int | None,
) -> tuple[dict[int, int] | None, int, float]:
    """Interroge le plus long suffixe vu avant `t` (snapshot immuable), puis insère `y_obs`."""
    best: tuple[dict[int, int] | None, int, float] = (None, 0, max(theta0, _MIN_SUFFIX_THETA))
    k_lim = min(max_k, t + 1)
    for k in range(k_lim, 0, -1):
        cnts = tables[k - 1].get(tuple(ids_l[t - k + 1 : t + 1]))
        if cnts and (nk := sum(cnts.values())) >= 1:
            theta_k = max(theta0 * (rho ** (k - 1)), _MIN_SUFFIX_THETA)
            best = (dict(cnts), nk, theta_k)
            break
    if y_obs is not None:
        for k in range(1, k_lim + 1):
            bkt = tables[k - 1].setdefault(tuple(ids_l[t - k + 1 : t + 1]), {})
            bkt[y_obs] = bkt.get(y_obs, 0) + 1
    return best


def build_suffix_meta(
    ids: Tensor,
    targets: Tensor,
    *,
    theta_suf: float = 2.0,
    rho: float = 0.45,
    max_k: int = 8,
) -> SuffixMeta:
    """Construit causalement les compteurs de suffixes (`snapshot` avant insertion de `y_t`)."""
    il = [int(i) for i in ids.detach().cpu().tolist()]
    tl = [int(i) for i in targets.detach().cpu().tolist()]
    tabs: _SuffixTables = [{} for _ in range(max_k)]
    return [_suffix_query_insert(tabs, il, t, max_k, theta_suf, rho, tl[t]) for t in range(len(il))]


def run_ttt_fk_sequence(
    logits: Tensor, h: Tensor, targets: Tensor, *, alpha: float = 0.20
) -> tuple[Tensor, float]:
    """Exécute `TttFkAdapter` causalement sur `[T, V]` -> `(p_ttt [T, V], max_kraft_err)`."""
    t_len, v_sz, dev = int(logits.shape[0]), int(logits.shape[1]), logits.device
    ttt = TttFkAdapter(
        v_sz, int(h.shape[-1]), alpha=alpha, gamma_n=0.02, gamma_fs=0.005, device=dev
    )
    ttt.reset_doc(reset_sigma=True, reset_pi=True)
    zf, hf, tgt = logits.float(), h.float(), targets.to(dev, torch.long)
    p_out, merr = torch.empty((t_len, v_sz), device=dev, dtype=torch.float32), 0.0
    for st in range(0, t_len, 32):
        en = min(st + 32, t_len)
        pc, s = ttt.predict_and_update_chunk(zf[st:en], hf[st:en], tgt[st:en])
        p_out[st:en], merr = pc, max(merr, float(s["kraft_err"]))
    return p_out, merr


def eval_unified_decoupled_posterior(
    logits: Tensor,
    h: Tensor | None,
    ids: Tensor | None,
    targets: Tensor,
    *,
    p_base: Tensor | None = None,
    use_latent: bool = True,
    use_suffix: bool = True,
    tau: float = 0.07,
    theta_lat: float = 8.0,
    top_k: int = 16,
    theta_suf: float = 2.0,
    rho: float = 0.45,
    max_k: int = 8,
    tok_byte_lens: Tensor | None = None,
    chunk_size: int = 512,
    return_probs: bool = False,
    u_pre: Tensor | None = None,
    suf_meta_pre: SuffixMeta | None = None,
) -> tuple[float, Tensor, float, float]:
    """Fusion bayésienne `Kraft = 1` (`e_tot = Z_lat/theta_lat + n_k_eff/theta_k`)."""
    t_len, v_sz, dev = int(logits.shape[0]), int(logits.shape[1]), logits.device
    if t_len == 0:
        return (
            0.0,
            logits.new_zeros((0, v_sz) if return_probs else (0,), dtype=torch.float32),
            0.0,
            0.0,
        )
    tgt = targets.to(dev, torch.long)
    pb = (
        p_base.to(dev, torch.float32)
        if p_base is not None
        else run_ttt_fk_sequence(logits, h if h is not None else logits, tgt)[0]
    )
    if use_latent:
        u = u_pre.to(dev) if u_pre is not None else (causal_whiten_l2(h.to(dev)) if h is not None else None)  # fmt: skip
    else:
        u = None
    if use_suffix:
        suf_meta: SuffixMeta | None = (
            suf_meta_pre
            if suf_meta_pre is not None
            else (
                build_suffix_meta(ids, tgt, theta_suf=theta_suf, rho=rho, max_k=max_k)
                if ids is not None
                else None
            )
        )
    else:
        suf_meta = None
    nll, p_full = (
        torch.empty((t_len,), device=dev),
        (torch.empty((t_len, v_sz), device=dev) if return_probs else None),
    )
    lam_sum_t = torch.zeros((), device=dev, dtype=torch.float32)
    merr_t = torch.zeros((), device=dev, dtype=torch.float32)
    for st in range(0, t_len, chunk_size):
        en = min(st + chunk_size, t_len)
        cl = en - st
        num = pb[st:en].clone()
        den = torch.ones((cl,), device=dev, dtype=torch.float32)
        if u is not None:
            zl, pr = _latent_evidence_chunk(u[st:en], u, tgt, st, tau, top_k, v_sz)
            num = num + pr / theta_lat
            den = den + zl / theta_lat
        if suf_meta is not None:
            es_l = [0.0] * cl
            rows_l: list[int] = []
            cols_l: list[int] = []
            vals_l: list[float] = []
            for i in range(cl):
                cnts, nk, tk = suf_meta[st + i]
                if cnts is not None and nk > 0:
                    nk_eff = min(float(nk), _MAX_SUFFIX_NK_EFF)
                    es_l[i] = nk_eff / tk
                    sc = nk_eff / (float(nk) * tk)
                    for tid, cv in cnts.items():
                        rows_l.append(i)
                        cols_l.append(tid)
                        vals_l.append(float(cv) * sc)
            den = den + torch.tensor(es_l, device=dev, dtype=torch.float32)
            if rows_l:
                ps = torch.zeros((cl, v_sz), device=dev, dtype=torch.float32)
                idx_t = torch.tensor(rows_l, device=dev, dtype=torch.long) * v_sz + torch.tensor(
                    cols_l, device=dev, dtype=torch.long
                )
                val_t = torch.tensor(vals_l, device=dev, dtype=torch.float32)
                ps.view(-1).scatter_add_(0, idx_t, val_t)
                num = num + ps
        pt = num / den.unsqueeze(-1)
        merr_t = torch.maximum(merr_t, (pt.sum(-1) - 1.0).abs().max())
        lam_sum_t = lam_sum_t + ((den - 1.0) / den).sum()
        if p_full is not None:
            p_full[st:en] = pt
        nll[st:en] = -torch.log(pt.gather(1, tgt[st:en].unsqueeze(-1)).squeeze(-1).clamp_min(1e-12))
    lam_mean = float(lam_sum_t.item()) / float(t_len)
    merr = float(merr_t.item())
    return (
        _nll_or_bpc(nll, tok_byte_lens, tgt),
        (p_full if p_full is not None else nll),
        lam_mean,
        merr,
    )


def eval_latent_episodic_bayes2l(
    logits: Tensor,
    h: Tensor,
    targets: Tensor,
    tau: float = 0.07,
    theta0: float = 8.0,
    top_k: int = 16,
    *,
    tok_byte_lens: Tensor | None = None,
    return_probs: bool = False,
    u_pre: Tensor | None = None,
) -> tuple[float, Tensor, float, float]:
    """Évalue `E2_ep_latent` (`Kraft = 1` causal) sur clés blanchies `causal_whiten_l2(h)`."""
    return eval_unified_decoupled_posterior(
        logits,
        h,
        None,
        targets,
        p_base=F.softmax(logits.float(), -1),
        use_latent=True,
        use_suffix=False,
        tau=tau,
        theta_lat=theta0,
        top_k=top_k,
        tok_byte_lens=tok_byte_lens,
        return_probs=return_probs,
        u_pre=u_pre,
    )


def eval_suffix_episodic_bayes2l(
    logits: Tensor,
    ids: Tensor,
    targets: Tensor,
    theta0: float = 2.0,
    rho: float = 0.45,
    max_k: int = 8,
    *,
    tok_byte_lens: Tensor | None = None,
    return_probs: bool = False,
    suf_meta_pre: SuffixMeta | None = None,
) -> tuple[float, Tensor, float, float]:
    """Évalue `E3_ep_suffix` (`Kraft = 1`, exact `O(T · max_k)`) sans regex ni fuite du futur."""
    return eval_unified_decoupled_posterior(
        logits,
        None,
        ids,
        targets,
        p_base=F.softmax(logits.float(), -1),
        use_latent=False,
        use_suffix=True,
        theta_suf=theta0,
        rho=rho,
        max_k=max_k,
        tok_byte_lens=tok_byte_lens,
        return_probs=return_probs,
        suf_meta_pre=suf_meta_pre,
    )


def _whiten_step(hv: Tensor, cs: Tensor, cs2: Tensor, pos: int) -> tuple[Tensor, Tensor, Tensor]:
    hh = F.normalize(hv.to(torch.float64), p=2.0, dim=-1, eps=1e-5)
    mu = cs / float(pos) if pos >= 1 else torch.zeros_like(cs)
    var = (cs2 / float(pos) - mu * mu).clamp_min(0.0) if pos >= 1 else torch.zeros_like(cs)
    w_var = min(float(pos) / _VAR_SHRINK_STEPS, 1.0) if pos >= 1 else 0.0
    var_eff = w_var * var + (1.0 - w_var) * 1.0
    std = (var_eff + 1e-5).sqrt()
    return (
        F.normalize((hh - mu) / std, p=2.0, dim=-1, eps=1e-5).to(torch.float32),
        cs + hh,
        cs2 + hh * hh,
    )


@torch.inference_mode()
def generate_unified_decoupled(
    model: KleinBoundedWYLM,
    tok: FastCurriculumBPE,
    prompt: str,
    *,
    device: torch.device,
    max_new_tokens: int = 64,
    tau: float = 0.07,
    theta_lat: float = 8.0,
    top_k: int = 16,
    theta_suf: float = 2.0,
    rho: float = 0.45,
    max_k: int = 8,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> tuple[list[int], float]:
    """Génère `max_new_tokens` jetons causalement avec `E4_unified` (`TTT-FK + E2 + E3`)."""
    ids, st, d = (
        [i for i in tok.encode_docs([prompt]) if i != tok.eos_id] or [0],
        model.init_decode_states(1, device, torch.float32),
        model.cfg.d_model,
    )
    ttt = TttFkAdapter(model.vocab_size, d, device=device)
    ttt.reset_doc(reset_sigma=True, reset_pi=True)
    tabs: _SuffixTables = [{} for _ in range(max_k)]
    cs, cs2 = (
        torch.zeros((d,), device=device, dtype=torch.float64),
        torch.zeros((d,), device=device, dtype=torch.float64),
    )
    uh, yh, seq = [], [], []
    llg: Tensor | None = None
    lh: Tensor | None = None
    lu: Tensor | None = None

    def _step(tid: int) -> None:
        nonlocal cs, cs2, llg, lh, lu
        if llg is not None and lh is not None and lu is not None:
            ps = F.softmax(llg.float(), -1)
            pf = F.softmax(
                llg.float() + F.normalize(lh.float(), p=2.0, dim=-1, eps=ttt.eps) @ ttt.m.T, -1
            )
            ttt.observe_token(lh, tid, ps, pf)
            _suffix_query_insert(tabs, seq, len(seq) - 1, max_k, theta_suf, rho, tid)
            uh.append(lu)
            yh.append(tid)
        lg, ht, stn = model.step_decode(torch.tensor([tid], device=device, dtype=torch.long), st)
        st[:], (lu, cs, cs2) = stn, _whiten_step(ht[0], cs, cs2, len(seq))
        seq.append(tid)
        llg, lh = lg[0], ht[0]

    for tid in ids:
        _step(tid)
    gen, merr = [], 0.0
    for _ in range(max_new_tokens):
        assert llg is not None and lh is not None and lu is not None
        num, den = ttt.predict_next_probs(llg, lh).float().clone(), 1.0
        if uh:
            sim = torch.stack(uh, 0) @ lu
            vals, idx = torch.topk(sim, k=min(top_k, int(sim.shape[0])))
            w = torch.exp(((vals - 1.0) / tau).clamp(max=0.0))
            if (zl := float(w.sum())) > 0.0:
                num.scatter_add_(
                    0,
                    torch.tensor([yh[int(i)] for i in idx.tolist()], device=device),
                    w / theta_lat,
                )
                den += zl / theta_lat
        cnts, nk, tk = _suffix_query_insert(tabs, seq, len(seq) - 1, max_k, theta_suf, rho, None)
        if cnts is not None and nk > 0:
            nk_eff = min(float(nk), _MAX_SUFFIX_NK_EFF)
            sc = nk_eff / (float(nk) * tk)
            for ts, cv in cnts.items():
                num[ts] += float(cv) * sc
            den += nk_eff / tk
        pt = num / den
        merr = max(merr, abs(float(pt.sum()) - 1.0))
        tid = int(
            _sample_next_token_nucleus(
                pt.clamp_min(1e-12).log().unsqueeze(0), temperature=temperature, top_p=top_p
            )
        )
        gen.append(tid)
        _step(tid)
    return gen, merr


def compute_episodic_support_density(
    q_h: Tensor, bu: Tensor, bmu: Tensor, bstd: Tensor, *, tau: float = 0.07, theta: float = 8.0
) -> tuple[Tensor, Tensor, Tensor]:
    """Calcule `(z_corpus, p_miss, max_sim)` invariant à tout scalaire positif sur `||q_h||`."""
    qu = F.normalize((F.normalize(q_h.float(), 2.0, -1, 1e-5) - bmu) / bstd, 2.0, -1, 1e-5)
    sim = qu @ bu.T
    zc = torch.exp(((sim - 1.0) / tau).clamp(max=0.0)).sum(-1)
    return zc, theta / (zc + theta), sim.max(-1).values


@torch.inference_mode()
def eval_p6_episodic_support(
    model: KleinBoundedWYLM,
    tok: FastCurriculumBPE,
    bank_ids: Tensor,
    known_prompts: Sequence[tuple[str, str]],
    ood_prompts: Sequence[tuple[str, str]],
    *,
    real_prompts: Sequence[tuple[str, str]] = (),
    seen_bank_seqs: Sequence[tuple[str, Tensor]] = (),
    unseen_val_seqs: Sequence[tuple[str, Tensor]] = (),
    tau: float = 0.07,
    theta: float = 8.0,
    max_bank_states: int = 4096,
    bank_chunk_len: int = 64,
) -> dict[str, object]:
    """Évalue `P6` sur `h_normed` (aligné `E2`) : sonde épisodique + connus vs OOD appariés."""
    was_t, dev = model.training, next(model.parameters()).device
    model.eval()
    try:
        hs: list[Tensor] = []
        if bank_ids.ndim == 2:
            slices = bank_ids.to(dev, torch.long)
            for st in range(0, int(slices.shape[0]), 16):
                batch = slices[st : st + 16]
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                    _, _, h_post = forward_pre_post_logits(model, batch)
                hs.append(h_post.reshape(-1, h_post.shape[-1]).float())
        else:
            flat = bank_ids.reshape(-1)[:max_bank_states].to(dev, torch.long)
            for st in range(0, int(flat.numel()), bank_chunk_len):
                chunk = flat[st : st + bank_chunk_len].unsqueeze(0)
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                    _, _, h_post = forward_pre_post_logits(model, chunk)
                hs.append(h_post[0].float())
        raw_bh = torch.cat(hs, 0)[:max_bank_states]
        bh = F.normalize(raw_bh, 2.0, -1, 1e-5)
        bmu = bh.mean(0)
        bvar = bh.var(0, unbiased=False)
        bstd = (bvar + 1e-5).sqrt()
        bu = F.normalize((bh - bmu) / bstd, 2.0, -1, 1e-5)
        sb = min(256, int(bh.shape[0]))
        c0, c1 = float((bh[:sb] @ bh[:sb].T).mean()), float((bu[:sb] @ bu[:sb].T).mean())

        def _sc_tensor(nm: str, label: str, ti: Tensor) -> dict[str, object]:
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                lg, hp, h_post = forward_pre_post_logits(model, ti)
            p = F.softmax(lg[0, -1].float(), -1)
            zc, pm, ms = compute_episodic_support_density(
                h_post[0, -1], bu, bmu, bstd, tau=tau, theta=theta
            )
            return {
                "name": nm,
                "prompt": label,
                "z_corpus": round(float(zc), 6),
                "p_miss": round(float(pm), 6),
                "max_sim": round(float(ms), 4),
                "entropy": round(float(-(p * p.clamp_min(1e-12).log()).sum()), 4),
                "max_prob": round(float(p.max()), 4),
                "pre_norm": round(float(hp[0, -1].float().norm()), 4),
                "post_norm": round(float(h_post[0, -1].float().norm()), 4),
            }

        def _sc_text(items: Sequence[tuple[str, str]]) -> list[dict[str, object]]:
            out = []
            for nm, pr in items:
                ids_p = [i for i in tok.encode_docs([pr]) if i != tok.eos_id] or [0]
                ti = torch.tensor([ids_p], device=dev, dtype=torch.long)
                out.append(_sc_tensor(nm, pr, ti))
            return out

        def _sc_seqs(items: Sequence[tuple[str, Tensor]]) -> list[dict[str, object]]:
            out = []
            for nm, seq in items:
                ti = seq.reshape(1, -1).to(dev, torch.long)
                if int(ti.shape[1]) == 0:
                    continue
                id_l = [int(x) for x in ti[0].detach().cpu().tolist()]
                try:
                    txt = tok.decode_ids(id_l)
                except UnicodeDecodeError:
                    clean_ids = [i for i in id_l if i != tok.eos_id]
                    raw = b"".join(tok._py_id_to_bytes[i] for i in clean_ids)
                    txt = raw.decode("utf-8", errors="replace")
                out.append(_sc_tensor(nm, txt[:120], ti))
            return out

        kr, orw, rr = _sc_text(known_prompts), _sc_text(ood_prompts), _sc_text(real_prompts)
        all_r = kr + orw
        lab = torch.tensor([0.0] * len(kr) + [1.0] * len(orw))
        au = lambda k: (
            round(compute_binary_auroc(torch.tensor([float(r[k]) for r in all_r]), lab), 4)
            if (kr and orw)
            else 0.0
        )
        os_ = sorted(orw, key=lambda r: float(r["p_miss"]))
        ks_ = sorted(kr, key=lambda r: float(r["p_miss"]))

        ep_seen = _sc_seqs(seen_bank_seqs)
        ep_val = _sc_seqs(unseen_val_seqs)
        episodic_probe: dict[str, object] | None = None
        if ep_seen and ep_val:
            ep_all = ep_seen + ep_val
            ep_lab = torch.tensor([0.0] * len(ep_seen) + [1.0] * len(ep_val))
            ep_au = lambda k: round(
                compute_binary_auroc(torch.tensor([float(r[k]) for r in ep_all]), ep_lab), 4
            )
            vs_ = sorted(ep_val, key=lambda r: float(r["p_miss"]))
            ss_ = sorted(ep_seen, key=lambda r: float(r["p_miss"]))
            episodic_probe = {
                "auroc_z_corpus": ep_au("p_miss"),
                "auroc_entropy": ep_au("entropy"),
                "auroc_pre_norm": ep_au("pre_norm"),
                "seen_bank_mean_z": round(
                    sum(float(r["z_corpus"]) for r in ep_seen) / len(ep_seen), 6
                ),
                "unseen_val_mean_z": round(
                    sum(float(r["z_corpus"]) for r in ep_val) / len(ep_val), 6
                ),
                "seen_bank_prompts": ep_seen,
                "unseen_val_prompts": ep_val,
                "example_good": {"unseen_highest_miss": vs_[-1], "seen_lowest_miss": ss_[0]},
                "example_bad": {"unseen_lowest_miss": vs_[0], "seen_highest_miss": ss_[-1]},
            }

        return {
            "bank_states": int(bu.shape[0]),
            "bank_n_slices": int(bank_ids.shape[0]) if bank_ids.ndim == 2 else 1,
            "bank_slice_len": int(bank_ids.shape[1]) if bank_ids.ndim == 2 else int(bank_chunk_len),
            "hidden_space": "h_normed",
            "std_floor_mode": "sqrt(var+1e-5)",
            "tau": tau,
            "theta": theta,
            "bank_mean_cos_before_whiten": round(c0, 4),
            "bank_mean_cos_after_whiten": round(c1, 4),
            "auroc_z_corpus": au("p_miss"),
            "auroc_entropy": au("entropy"),
            "auroc_pre_norm": au("pre_norm"),
            "real_prompts_af": {str(r["name"]): r for r in rr},
            "known_mean_z": round(sum(float(r["z_corpus"]) for r in kr) / max(1, len(kr)), 6),
            "ood_mean_z": round(sum(float(r["z_corpus"]) for r in orw) / max(1, len(orw)), 6),
            "known_prompts": kr,
            "ood_prompts": orw,
            "example_good": {"ood_highest_miss": os_[-1], "known_lowest_miss": ks_[0]}
            if (os_ and ks_)
            else None,
            "example_bad": {"ood_lowest_miss": os_[0], "known_highest_miss": ks_[-1]}
            if (os_ and ks_)
            else None,
            "episodic_seen_vs_val": episodic_probe,
        }
    finally:
        if was_t:
            model.train()
