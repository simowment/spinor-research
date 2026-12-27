"""Jauge `Sym(V)` et horloges de temps propre `Δτ_{t,ℓ}` sur `W1_klein`."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from oracle.householder_wy import (
    HouseholderWYBlock,
    HouseholderWYConfig,
    HouseholderWYLayer,
    LayerDecodeState,
    _causal_conv1d_forward,
    _causal_conv1d_step,
    householder_wy,
    householder_wy_step_decode,
)
from oracle.sl2c_spinor import KleinBoundedWYLM, _KleinLinear, build_bounds_arm
from torch import Tensor, nn

GAUGE_CLOCK_ARMS: tuple[str, ...] = ("G0_klein", "G1_symv", "G2_tau", "G3_symv_tau")
_DTAU_EPS = 1e-6


def build_rare_pool(
    train_ids: Tensor, vocab_size: int, *, eos_id: int, rare_frac: float = 0.5
) -> Tensor:
    """Retourne les `floor(rare_frac * (vocab_size - 1))` IDs rares triés (hors `eos_id`)."""
    if vocab_size <= 1 or not (0 <= eos_id < vocab_size) or not (0.0 <= rare_frac <= 1.0):
        raise ValueError(f"Paramètres invalides : V={vocab_size}, eos={eos_id}, frac={rare_frac}")
    n_rare = math.floor(rare_frac * float(vocab_size - 1))
    if n_rare == 0:
        return torch.empty((0,), dtype=torch.long, device=train_ids.device)
    flat = train_ids.detach().reshape(-1).to(dtype=torch.long)
    counts = torch.bincount(flat[(flat >= 0) & (flat < vocab_size)], minlength=vocab_size)
    cand = torch.arange(vocab_size, dtype=torch.long, device=counts.device)
    cand = cand[cand != eos_id]
    rare_pool, _ = torch.sort(cand[torch.argsort(counts[cand], stable=True)[:n_rare]])
    return rare_pool


def permute_rare_tokens_batch(
    batch_ids: Tensor,
    vocab_size: int,
    rare_pool: Tensor,
    *,
    perm_prob: float = 0.5,
    rng: torch.Generator | None = None,
) -> Tensor:
    """Applique par ligne (prob. `perm_prob`) une bijection uniforme sur `rare_pool` sans mutation."""
    if batch_ids.ndim != 2 or not (0.0 <= perm_prob <= 1.0):
        raise ValueError(f"Entrée invalide : shape={tuple(batch_ids.shape)}, p={perm_prob}")
    out = batch_ids.clone()
    n_pool = int(rare_pool.numel())
    if perm_prob == 0.0 or n_pool <= 1:
        return out
    dev, gen_dev = batch_ids.device, (rng.device if rng is not None else batch_ids.device)
    pool = rare_pool.to(device=dev, dtype=torch.long)
    base_lut = torch.arange(vocab_size, device=dev, dtype=batch_ids.dtype)
    pool_t = pool.to(dtype=batch_ids.dtype)
    for i, d_val in enumerate(
        torch.rand((int(batch_ids.shape[0]),), device=gen_dev, generator=rng).tolist()
    ):
        if float(d_val) < perm_prob:
            lut = base_lut.clone()
            lut[pool] = pool_t[torch.randperm(n_pool, device=gen_dev, generator=rng).to(device=dev)]
            out[i] = lut[batch_ids[i]]
    return out


@dataclass
class ProperTimeDecodeState:
    """État `O(1)` d'une couche `ProperTimeWYLayer` (état WY + entrée précédente `x_{t-1}`)."""

    wy: LayerDecodeState
    prev_x: Tensor  # [B, d_model]


class ProperTimeWYLayer(HouseholderWYLayer):
    """`HouseholderWYLayer` modulée par une horloge causale `Δτ_{t,ℓ} ∈ (0, 1)`."""

    def __init__(self, cfg: HouseholderWYConfig, *, layer_idx: int = 0) -> None:
        super().__init__(cfg)
        del layer_idx  # init uniforme sur toutes les couches (zéro biais de profondeur)
        self.tau_alpha = nn.Parameter(torch.full((1,), 8.0))
        self.tau_bias = nn.Parameter(torch.full((1,), 1.7))

    def _dtau_from_pair(self, x: Tensor, x_prev: Tensor) -> Tensor:
        xf, xpf = x.float(), x_prev.float()
        den = xf.norm(dim=-1, keepdim=True).clamp_min(_DTAU_EPS)
        den = den * xpf.norm(dim=-1, keepdim=True).clamp_min(_DTAU_EPS)
        cos_sim = (xf * xpf).sum(dim=-1, keepdim=True) / den
        return torch.sigmoid(self.tau_alpha.float() * (-cos_sim) + self.tau_bias.float())

    def compute_dtau_sequence(self, x: Tensor) -> Tensor:
        """Calcule `Δτ [B, T, 1]` strictement causal et sans `NaN` même si `x_t == x_{t-1}`."""
        return self._dtau_from_pair(x, F.pad(x[:, :-1, :], (0, 0, 1, 0)))

    def _modulated_gates(self, x: Tensor, dtau: Tensor) -> tuple[Tensor, Tensor]:
        b_raw = self.cfg.beta_max * torch.sigmoid(self.w_beta(x).float())
        g_raw = -torch.exp(self.a_log.float()) * F.softplus(
            self.w_gamma(x).float() + self.dt_bias.float()
        )
        return b_raw, dtau * g_raw

    def init_state(  # type: ignore[override]
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> ProperTimeDecodeState:
        """Alloue l'état `O(1)` initial avec `prev_x = 0` identique au padding `t=0`."""
        prev_x = torch.zeros((batch_size, self.d_model), device=device, dtype=dtype)
        return ProperTimeDecodeState(
            wy=super().init_state(batch_size, device, dtype), prev_x=prev_x
        )

    def forward(self, x: Tensor, s0: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Passe avant parallèle `100 %` compilable (zéro `.item()`, zéro mutation Python)."""
        bsz, seq_len, _ = x.shape
        q_r, k_r, v_r, z = self.w_q(x), self.w_k(x), self.w_v(x), self.w_z(x)
        if self.conv_q is not None and self.conv_k is not None and self.conv_v is not None:
            q_r = _causal_conv1d_forward(q_r, self.conv_q)
            k_r = _causal_conv1d_forward(k_r, self.conv_k)
            v_r = _causal_conv1d_forward(v_r, self.conv_v)
        nh, hd, n_h = self.n_heads, self.d_head, self.n_h
        v_act = F.silu(v_r)
        q_f = F.normalize(q_r.view(bsz, seq_len, nh, hd).float(), dim=-1, eps=1e-6)
        q_h = q_f.to(x.dtype).transpose(1, 2)
        b_raw, g_tok = self._modulated_gates(x, self.compute_dtau_sequence(x))
        if n_h == 1:
            kh = k_r.view(bsz, seq_len, nh, hd).transpose(1, 2)
            vh = v_act.view(bsz, seq_len, nh, hd).transpose(1, 2)
            qh, bh, gh = q_h, b_raw.transpose(1, 2), g_tok.transpose(1, 2)
        else:
            te, p4 = seq_len * n_h, (0, 3, 1, 2, 4)
            kh = k_r.view(bsz, seq_len, n_h, nh, hd).permute(*p4).reshape(bsz, nh, te, hd)
            vh = v_act.view(bsz, seq_len, n_h, nh, hd).permute(*p4).reshape(bsz, nh, te, hd)
            bh = b_raw.view(bsz, seq_len, n_h, nh).permute(0, 3, 1, 2).reshape(bsz, nh, te)
            gp = torch.zeros((bsz, nh, seq_len, n_h), device=x.device, dtype=torch.float32)
            qp = torch.zeros((bsz, nh, seq_len, n_h, hd), device=x.device, dtype=x.dtype)
            gp[:, :, :, 0], qp[:, :, :, n_h - 1, :] = g_tok.transpose(1, 2), q_h
            qh, gh = qp.reshape(bsz, nh, te, hd), gp.reshape(bsz, nh, te)
        k_hat, b_eff = self._quantized_norm_compensated_beta(kh, bh)
        yh, sf = householder_wy(
            qh,
            k_hat,
            vh,
            b_eff,
            gh,
            s0,
            chunk_size=self.cfg.chunk_size,
            use_triton=self.cfg.use_triton,
        )
        if n_h > 1:
            yh = yh.view(bsz, nh, seq_len, n_h, hd)[:, :, :, n_h - 1, :]
        y_flat = self.y_norm(yh.transpose(1, 2)).reshape(bsz, seq_len, self.d_model)
        out: Tensor = self.w_o(y_flat * F.silu(z))
        return out, sf

    def step_decode(  # type: ignore[override]
        self, x_1: Tensor, state: ProperTimeDecodeState
    ) -> tuple[Tensor, ProperTimeDecodeState]:
        """Pas incrémental `O(1)` algébriquement identique à `forward`."""
        bsz = x_1.shape[0]
        q_r, k_r, v_r, z = self.w_q(x_1), self.w_k(x_1), self.w_v(x_1), self.w_z(x_1)
        cq, ck, cv = state.wy.conv_q, state.wy.conv_k, state.wy.conv_v
        if self.conv_q is not None and self.conv_k is not None and self.conv_v is not None:
            assert cq is not None and ck is not None and cv is not None
            q_r, cq = _causal_conv1d_step(q_r, self.conv_q, cq)
            k_r, ck = _causal_conv1d_step(k_r, self.conv_k, ck)
            v_r, cv = _causal_conv1d_step(v_r, self.conv_v, cv)
        v_act = F.silu(v_r)
        q_f = F.normalize(q_r.view(bsz, self.n_heads, self.d_head).float(), dim=-1, eps=1e-6)
        q_h = q_f.to(x_1.dtype)
        beta_raw, g_tok = self._modulated_gates(x_1, self._dtau_from_pair(x_1, state.prev_x))
        s_cur, y_h, zero_g = state.wy.s_mat, q_h, torch.zeros_like(g_tok)
        k_s = k_r.view(bsz, self.n_h, self.n_heads, self.d_head)
        v_s = v_act.view(bsz, self.n_h, self.n_heads, self.d_head)
        b_s = beta_raw.view(bsz, self.n_h, self.n_heads)
        for j in range(self.n_h):
            k_hat, b_eff = self._quantized_norm_compensated_beta(k_s[:, j], b_s[:, j])
            y_h, s_cur = householder_wy_step_decode(
                q_h, k_hat, v_s[:, j], b_eff, g_tok if j == 0 else zero_g, s_cur
            )
        out: Tensor = self.w_o(self.y_norm(y_h).reshape(bsz, self.d_model) * F.silu(z))
        wy_next = LayerDecodeState(s_mat=s_cur, conv_q=cq, conv_k=ck, conv_v=cv)
        return out, ProperTimeDecodeState(wy=wy_next, prev_x=x_1.detach())


class ProperTimeKleinWYLM(KleinBoundedWYLM):
    """`KleinBoundedWYLM` équipée d'une horloge `ProperTimeWYLayer` par couche."""

    def __init__(self, cfg: HouseholderWYConfig) -> None:
        super().__init__(cfg)
        for idx, blk in enumerate(self.blocks):
            assert isinstance(blk, HouseholderWYBlock)
            pt = ProperTimeWYLayer(cfg, layer_idx=idx)
            pt.w_o = _KleinLinear(pt.w_o)  # type: ignore[assignment]
            pt.load_state_dict(blk.wy.state_dict(), strict=False)
            blk.wy = pt

    def init_decode_states(  # type: ignore[override]
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> list[ProperTimeDecodeState]:
        """Alloue les états `O(1)` `ProperTimeDecodeState` par couche."""
        return [
            blk.wy.init_state(batch_size, device, dtype)
            for blk in self.blocks
            if isinstance(blk, HouseholderWYBlock) and isinstance(blk.wy, ProperTimeWYLayer)
        ]


def compute_state_bytes_o1(
    model: KleinBoundedWYLM, batch_size: int = 1, *, dtype: torch.dtype = torch.float32
) -> int:
    """Taille exacte en octets de l'état `O(1)` (`LayerDecodeState` / `ProperTimeDecodeState`)."""
    total = 0
    for st in model.init_decode_states(batch_size, torch.device("cpu"), dtype):
        wy = st.wy if isinstance(st, ProperTimeDecodeState) else st
        ts = (wy.s_mat, wy.conv_q, wy.conv_k, wy.conv_v)
        extra = (st.prev_x,) if isinstance(st, ProperTimeDecodeState) else ()
        total += sum(int(t.numel() * t.element_size()) for t in (*ts, *extra) if t is not None)
    return total


def build_gauge_clock_arm(
    arm: str,
    *,
    vocab_size: int = 8192,
    d_model: int = 512,
    n_layers: int = 8,
    n_heads_wy: int = 8,
    d_ff: int | None = None,
    chunk_size: int = 64,
    use_conv: bool = True,
    use_triton: bool = False,
    tie_weights: bool = True,
) -> KleinBoundedWYLM:
    """Construit l'un des 4 bras `GAUGE_CLOCK_ARMS` à `cfg` identique (`+2*n_layers` params)."""
    if arm not in GAUGE_CLOCK_ARMS:
        raise ValueError(f"Bras inconnu : {arm!r} (attendu parmi {GAUGE_CLOCK_ARMS})")
    base = build_bounds_arm(
        "W1_klein",
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads_wy=n_heads_wy,
        d_ff=d_ff,
        chunk_size=chunk_size,
        use_conv=use_conv,
        use_triton=use_triton,
        tie_weights=tie_weights,
    )
    assert isinstance(base, KleinBoundedWYLM)
    if arm in ("G0_klein", "G1_symv"):
        return base
    pt_model = ProperTimeKleinWYLM(base.cfg)
    pt_model.load_state_dict(base.state_dict(), strict=False)
    return pt_model


def _pearson_corr(a: Tensor, b: Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    if af.numel() < 2:
        return 0.0
    ac, bc = af - af.mean(), bf - bf.mean()
    d = ac.norm() * bc.norm()
    return 0.0 if float(d.item()) < 1e-12 else float((ac @ bc / d).clamp(-1.0, 1.0))


@torch.no_grad()
def collect_proper_time_stats(model: KleinBoundedWYLM, token_ids: Tensor) -> dict[str, object]:
    """Stats `Δτ` par couche et corrélation de Pearson avec la NLL token (`t >= 1`), `{}` sinon."""
    if not any(
        isinstance(b, HouseholderWYBlock) and isinstance(b.wy, ProperTimeWYLayer)
        for b in model.blocks
    ):
        return {}
    was_t = model.training
    model.eval()
    try:
        h, dtaus = model.emb(token_ids), []
        for idx, blk in enumerate(model.blocks):
            assert isinstance(blk, HouseholderWYBlock)
            if isinstance(blk.wy, ProperTimeWYLayer):
                dtaus.append((idx, blk.wy, blk.wy.compute_dtau_sequence(blk.norm1(h))))
            h, _ = blk(h)
        logits: Tensor = model.head(model.norm_f(h))
    finally:
        if was_t:
            model.train()
    bsz, sl = token_ids.shape
    lg = logits[:, :-1].float().reshape(-1, logits.shape[-1])
    nll = (
        F.cross_entropy(lg, token_ids[:, 1:].reshape(-1), reduction="none").reshape(bsz, sl - 1)
        if sl > 1
        else logits[:, :0, 0]
    )
    diff_m = token_ids[:, 1:] != token_ids[:, :-1] if sl > 1 else None
    layers_out: list[dict[str, float | int]] = []
    for idx, layer, dtau in dtaus:
        dt = dtau[:, 1:, 0] if sl > 1 else dtau[:, :, 0]
        f = dt.float().reshape(-1)
        q10, q90 = torch.quantile(f, torch.tensor([0.1, 0.9], device=f.device)).tolist()
        c_all = _pearson_corr(dt, nll) if sl > 1 else 0.0
        c_diff = _pearson_corr(dt[diff_m], nll[diff_m]) if diff_m is not None else 0.0
        layers_out.append(
            {
                "layer": idx,
                "mean_dtau": float(f.mean()),
                "std_dtau": float(f.std(unbiased=False)),
                "p10_dtau": float(q10),
                "p90_dtau": float(q90),
                "corr_dtau_nll": c_all,
                "corr_dtau_nll_diff_tok": c_diff,
                "tau_alpha": float(layer.tau_alpha.detach().float().item()),
                "tau_bias": float(layer.tau_bias.detach().float().item()),
            }
        )
    keys = ("mean_dtau", "corr_dtau_nll", "corr_dtau_nll_diff_tok")
    m_d, m_c, m_cd = (sum(float(e[k]) for e in layers_out) / len(layers_out) for k in keys)
    res: dict[str, object] = {"layers": layers_out, "mean_dtau_all": m_d, "mean_corr_dtau_nll": m_c}
    res["mean_corr_dtau_nll_diff_tok"] = m_cd
    return res


@torch.no_grad()
def eval_repeat_rare_bpc(
    model: KleinBoundedWYLM,
    val_tokens: Tensor,
    rare_mask: Tensor,
    tok_byte_lens: Tensor,
    *,
    seq_len: int,
    device: torch.device,
    max_windows: int = 16,
) -> dict[str, object]:
    """Mesure la BPC sur les cibles rares en 1re occurrence vs 2e+ occurrence intra-fenêtre."""
    if seq_len < 1 or max_windows < 1:
        raise ValueError(f"seq_len={seq_len} et max_windows={max_windows} doivent être >= 1")
    n_win = min(max_windows, (int(val_tokens.numel()) - 1) // seq_len)
    if n_win <= 0:
        raise ValueError(f"val_tokens ({val_tokens.numel()}) trop court pour seq_len={seq_len}")
    rm, bl = rare_mask.to(device, torch.bool), tok_byte_lens.to(device, torch.float32)
    inv_ln2, acc = 1.0 / math.log(2.0), [[0.0, 0.0, 0], [0.0, 0.0, 0], [0.0, 0.0, 0]]
    was_t = model.training
    model.eval()
    try:
        for wi in range(n_win):
            wf = val_tokens[wi * seq_len : (wi + 1) * seq_len + 1]
            wl = wf.tolist()
            seen: set[int] = {wl[0]}
            rep = torch.tensor([t in seen or bool(seen.add(t)) for t in wl[1:]], device=device)
            x, y = wf[:-1].unsqueeze(0).to(device, torch.long), wf[1:].to(device, torch.long)
            with torch.amp.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                lg = model(x)[0].float()
            nll, by, ry = F.cross_entropy(lg, y, reduction="none"), bl[y], rm[y]
            for s, m in zip(acc, (ry & ~rep, ry & rep, ~ry), strict=True):
                if c := int(m.sum().item()):
                    s[0], s[1], s[2] = (
                        s[0] + float(nll[m].sum()) * inv_ln2,
                        s[1] + float(by[m].sum()),
                        s[2] + c,
                    )
    finally:
        if was_t:
            model.train()
    b0, b1, b2 = (s[0] / max(s[1], 1e-12) if s[2] else None for s in acc)
    gain = (b0 - b1) if (b0 is not None and b1 is not None) else None
    n0, n1, n2 = int(acc[0][2]), int(acc[1][2]), int(acc[2][2])
    out: dict[str, object] = {"n_windows": n_win, "first_rare_bpc": b0, "repeat_rare_bpc": b1}
    out |= {
        "freq_bpc": b2,
        "repeat_gain_bpc": gain,
        "n_first_rare": n0,
        "n_repeat_rare": n1,
        "n_freq": n2,
    }
    return out
