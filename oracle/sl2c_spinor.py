"""5 bornes : `Householder-WY` (`n_h=1,2`, `±Π_1`) et `SL(2, C)` (`M2`)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from oracle.fast_optim import _MuonBucket
from oracle.householder_wy import (
    HouseholderWYBlock,
    HouseholderWYConfig,
    HouseholderWYLM,
    _causal_conv1d_forward,
    _causal_conv1d_step,
    _init_identity_causal_conv,
)
from oracle.looped_spinor_wy import (
    SpinorMuonAdamW,
    compute_sqnr_db,
    quantize_act_a8_symmetric,
    quantize_weight_w8_per_channel,
)
from torch import Tensor, nn

BETA_MAX, ETA_MAX, KLEIN_EPS, SAFE_SQ_EPS = 2.0, 1.0, 1e-6, 1e-36
LOG_DEAD_THRESHOLD, LOG_DEAD_VALUE, DEFAULT_CHUNK_SIZE = -1e8, -1e9, 64
ARM_NAMES: tuple[str, ...] = ("W1", "W1_klein", "W2", "W2_klein", "M2")
EXPECTED_31M_PARAMS = {
    "W1": 31_319_232,
    "W1_klein": 31_319_232,
    "W2": 31_302_912,
    "W2_klein": 31_302_912,
    "M2": 31_329_808,
}
EXPECTED_31M_STATE_BYTES_FP32 = {
    "W1": 1_196_032,
    "W1_klein": 1_196_032,
    "W2": 1_294_336,
    "W2_klein": 1_294_336,
    "M2": 1_148_928,
}


def _wd(dt: torch.dtype) -> torch.dtype:
    return torch.float64 if dt == torch.float64 else torch.float32


def _vc(x: Tensor) -> Tensor:
    return torch.view_as_complex(x.contiguous())


def _sq_c(z: Tensor) -> Tensor:
    return z.real.pow(2) + z.imag.pow(2)


def _c_matrix_norm_op_2x2(m: Tensor) -> Tensor:
    """Valeur singulière maximale exacte `||M||_op` (`M [..., 2, 2, 2]`)."""
    z = _vc(m)
    f2 = _sq_c(z).sum((-2, -1))
    d2 = _sq_c(z[..., 0, 0] * z[..., 1, 1] - z[..., 0, 1] * z[..., 1, 0])
    disc = (f2.pow(2) - 4.0 * d2).clamp_min(0.0).sqrt()
    return (0.5 * (f2 + disc)).clamp_min(0.0).sqrt()


def _pauli_c(v: Tensor) -> Tensor:
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    o = torch.zeros_like(z)
    r0 = torch.stack((torch.complex(z, o), torch.complex(x, -y)), -1)
    r1 = torch.stack((torch.complex(x, y), torch.complex(-z, o)), -1)
    return torch.stack((r0, r1), -2)


def project_klein(u: Tensor, *, kappa: float = 1.0) -> Tensor:
    """Boule de Klein `Π_κ(u)_g = u_g / sqrt(0.25 ||u_g||_2² + κ)` sur `R^4`."""
    if u.shape[-1] % 4 != 0 or kappa <= 0.0:
        raise ValueError(f"project_klein invalide : dim={u.shape[-1]}, kappa={kappa}")
    g = u.to(_wd(u.dtype)).reshape(*u.shape[:-1], -1, 4)
    den = (0.25 * g.pow(2).sum(-1, keepdim=True) + kappa).sqrt()
    return (g / den).reshape(u.shape).to(u.dtype)


def klein_readout_weight(ell_b: Tensor) -> Tensor:
    return torch.exp(-0.5 * F.softplus(-2.0 * ell_b.to(_wd(ell_b.dtype))))


def _read_y(q: Tensor, b: Tensor, lb: Tensor) -> Tensor:
    dot = (_vc(q).conj()[..., :, None] * _vc(b)).sum(-2)
    return klein_readout_weight(lb)[..., None, None] * torch.view_as_real(dot)


def build_sl2c_polar_operator(
    om: Tensor,
    xi: Tensor | None,
    u: Tensor,
    beta: Tensor,
    *,
    eta_max: float = 1.0,
    eps: float = 1e-6,
) -> Tensor:
    """Construit `G = (I_2 - beta u u^†) U B_tilde`, `||G||_op <= 1`."""
    d = _wd(om.dtype)
    om, uc, bw = om.to(d), _vc(u.to(d)), beta.to(d)[..., None, None]
    cd = torch.complex128 if d == torch.float64 else torch.complex64
    eye = torch.eye(2, device=om.device, dtype=cd)
    th = (om.pow(2).sum(-1) + eps * eps).sqrt()
    ub = torch.cos(0.5 * th)[..., None, None] * eye
    ub = ub - 1j * (torch.sin(0.5 * th) / th)[..., None, None] * _pauli_c(om)
    if xi is not None and eta_max > 0.0:
        xw = xi.to(d)
        r = (xw.pow(2).sum(-1) + eps * eps).sqrt()
        eta = eta_max * torch.tanh(r)
        cb = 0.5 * (1.0 + torch.exp(-eta))[..., None, None] * eye
        ub = ub @ (cb + (-torch.expm1(-eta) / (2.0 * r))[..., None, None] * _pauli_c(xw))
    return torch.view_as_real((eye - bw * uc[..., :, None] * uc.conj()[..., None, :]) @ ub)


def _snorm(z: Tensor, sq: Tensor, sh: Tensor, act: Tensor, eps2: float) -> tuple[Tensor, Tensor]:
    ok = act & (sq > eps2)
    s = torch.where(ok, sq, 1.0).sqrt()
    er = sh + s.log()
    al = ok & (er > LOG_DEAD_THRESHOLD)
    return torch.where(
        al[..., None, None, None], torch.view_as_real(z) / s[..., None, None, None], 0.0
    ), torch.where(al, er, LOG_DEAD_VALUE)


def build_sl2c_leaves(
    gm: Tensor, u: Tensor, v: Tensor, beta: Tensor, gd: Tensor, *, safe_sq_eps: float = 1e-36
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Construit `(A0, ell_A0, B0, ell_B0)` contractantes (`C1`, `C2`)."""
    d = _wd(gm.dtype)
    gz, uz, vz, bw, gd = _vc(gm.to(d)), _vc(u.to(d)), _vc(v.to(d)), beta.to(d), gd.to(d)
    sq_a = 0.5 * _sq_c(gz).sum((-2, -1))
    ok = torch.ones_like(sq_a, dtype=torch.bool)
    a0, la = _snorm(gz, sq_a, gd, ok, safe_sq_eps)
    bz = bw[..., None, None] * uz[..., :, None] * vz[..., None, :]
    sq_b = bw.pow(2) * _sq_c(uz).sum(-1) * _sq_c(vz).sum(-1)
    b0, lb = _snorm(bz, sq_b, torch.zeros_like(sq_a), ok, safe_sq_eps)
    return a0, la.clamp(max=0.0), b0, lb


def _ca(
    a2: Tensor, la2: Tensor, a1: Tensor, la1: Tensor, e2: float = 1e-36
) -> tuple[Tensor, Tensor]:
    p = _vc(a2) @ _vc(a1)
    return _snorm(p, 0.5 * _sq_c(p).sum((-2, -1)), la2 + la1, (la2 > -1e8) & (la1 > -1e8), e2)


def _cb(
    a2: Tensor, la2: Tensor, b2: Tensor, lb2: Tensor, b1: Tensor, lb1: Tensor, e2: float = 1e-36
) -> tuple[Tensor, Tensor]:
    m1a, m2a = (la2 > -1e8) & (lb1 > -1e8), lb2 > -1e8
    m1 = torch.where(m1a, la2 + lb1, LOG_DEAD_VALUE)
    ab = m1a | m2a
    m = torch.where(ab, torch.maximum(m1, lb2), 0.0)
    w1 = torch.where(ab & m1a, (m1 - m).clamp(max=0.0).exp(), 0.0)[..., None, None]
    w2 = torch.where(ab & m2a, (lb2 - m).clamp(max=0.0).exp(), 0.0)[..., None, None]
    r = w1 * (_vc(a2) @ _vc(b1)) + w2 * _vc(b2)
    return _snorm(r, _sq_c(r).sum((-2, -1)), m, ab, e2)


def sl2c_combine_affine(
    a2: Tensor,
    la2: Tensor,
    b2: Tensor,
    lb2: Tensor,
    a1: Tensor,
    la1: Tensor,
    b1: Tensor,
    lb1: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return (*_ca(a2, la2, a1, la1), *_cb(a2, la2, b2, lb2, b1, lb1))


def sl2c_step_affine(
    a_t: Tensor, la_t: Tensor, b_t: Tensor, lb_t: Tensor, b_p: Tensor, lb_p: Tensor
) -> tuple[Tensor, Tensor]:
    return _cb(a_t, la_t, b_t, lb_t, b_p, lb_p)


def _pscan(xs: tuple[Tensor, ...], sd: int) -> tuple[Tensor, ...]:
    n, step = int(xs[0].shape[sd]), 1
    while step < n:
        rs = (t.narrow(sd, step, n - step) for t in xs)
        ls = (t.narrow(sd, 0, n - step) for t in xs)
        c = sl2c_combine_affine(*rs, *ls)
        xs = tuple(torch.cat((t.narrow(sd, 0, step), x), sd) for t, x in zip(xs, c, strict=True))
        step *= 2
    return xs


def _ex(t: Tensor | None, sd: int, ref: Tensor) -> Tensor:
    assert t is not None
    return t.unsqueeze(sd).expand_as(ref)


def sl2c_scan_parallel(
    a: Tensor,
    la: Tensor,
    b: Tensor,
    lb: Tensor,
    *,
    q: Tensor | None = None,
    chunk_size: int = 64,
    init_b: Tensor | None = None,
    init_ell_b: Tensor | None = None,
    return_all_states: bool = False,
) -> tuple[
    Tensor | None, Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None, Tensor | None
]:
    if chunk_size < 1:
        raise ValueError(f"chunk_size={chunk_size} < 1")
    d, sd = _wd(a.dtype), len(a.shape[:-4])
    xs = (a.to(d), la.to(d), b.to(d), lb.to(d))
    qw = None if q is None else q.to(d)
    ib = None if init_b is None else init_b.to(d)
    ilb = None if init_ell_b is None else init_ell_b.to(d)
    sp = [(i, min(chunk_size, xs[0].shape[sd] - i)) for i in range(0, xs[0].shape[sd], chunk_size)]
    loc = [_pscan(tuple(x.narrow(sd, s, ln) for x in xs), sd) for s, ln in sp]
    ends = [
        torch.stack([p[j].select(sd, ln - 1) for p, (_, ln) in zip(loc, sp, strict=True)], sd)
        for j in range(4)
    ]
    blk = _pscan(tuple(ends), sd)
    if ib is not None and ilb is not None:
        blk = (*blk[:2], *_cb(*blk, _ex(ib, sd, blk[2]), _ex(ilb, sd, blk[3])))
    yc, fa, fb = [], [], []
    for i, ((st, ln), (ap, lap, bp, lbp)) in enumerate(zip(sp, loc, strict=True)):
        pb, plb = (ib, ilb) if i == 0 else (blk[2].select(sd, i - 1), blk[3].select(sd, i - 1))
        bf, lbf = (
            (bp, lbp)
            if (pb is None or plb is None)
            else _cb(ap, lap, bp, lbp, _ex(pb, sd, bp), _ex(plb, sd, lbp))
        )
        if qw is not None:
            yc.append(_read_y(qw.narrow(sd, st, ln), bf, lbf))
        if return_all_states:
            fa.append(
                (ap, lap)
                if i == 0
                else _ca(
                    ap,
                    lap,
                    _ex(blk[0].select(sd, i - 1), sd, ap),
                    _ex(blk[1].select(sd, i - 1), sd, lap),
                )
            )
            fb.append((bf, lbf))
    yo = torch.cat(yc, sd) if qw is not None else None
    bfe, lbfe = blk[2].select(sd, -1), blk[3].select(sd, -1)
    if not return_all_states:
        return (yo, bfe, lbfe, None, None, None, None)
    return (yo, bfe, lbfe, *(torch.cat([x[j] for x in fs], sd) for fs in (fa, fb) for j in (0, 1)))  # type: ignore[return-value]


def sl2c_scan_sequential(
    a: Tensor,
    la: Tensor,
    b: Tensor,
    lb: Tensor,
    *,
    q: Tensor | None = None,
    init_b: Tensor | None = None,
    init_ell_b: Tensor | None = None,
    return_all_states: bool = False,
) -> tuple[Tensor | None, Tensor, Tensor, Tensor | None, Tensor | None]:
    d, sd = _wd(a.dtype), len(a.shape[:-4])
    aw, law, bw, lbw = a.to(d), la.to(d), b.to(d), lb.to(d)
    qw, hi = (None if q is None else q.to(d)), (init_b is not None and init_ell_b is not None)
    bc = init_b.to(d) if (hi and init_b is not None) else bw.select(sd, 0)
    lbc = init_ell_b.to(d) if (hi and init_ell_b is not None) else lbw.select(sd, 0)
    ys = [] if (hi or qw is None) else [_read_y(qw.select(sd, 0), bc, lbc)]
    bs, lbs = ([], []) if (hi or not return_all_states) else ([bc], [lbc])
    for t in range(0 if hi else 1, int(aw.shape[sd])):
        bc, lbc = _cb(
            aw.select(sd, t), law.select(sd, t), bw.select(sd, t), lbw.select(sd, t), bc, lbc
        )
        if qw is not None:
            ys.append(_read_y(qw.select(sd, t), bc, lbc))
        if return_all_states:
            bs.append(bc)
            lbs.append(lbc)
    st = (torch.stack(bs, sd), torch.stack(lbs, sd)) if return_all_states else (None, None)
    return (torch.stack(ys, sd) if qw is not None else None, bc, lbc, *st)


@dataclass(frozen=True)
class SL2CSpinorConfig:
    vocab_size: int = 8192
    d_model: int = 512
    n_layers: int = 8
    n_groups: int = 2
    heads_per_group: int = 32
    d_ff: int = 1372
    chunk_size: int = 64
    use_conv: bool = True
    eta_max: float = 1.0
    klein_eps: float = 1e-6
    tie_weights: bool = True


_SState = tuple[Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None]


class SL2CSpinorLayer(nn.Module):
    def __init__(self, cfg: SL2CSpinorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d, ht = cfg.d_model, cfg.n_groups * cfg.heads_per_group
        qd = 4 * ht
        self.w_q, self.w_u = nn.Linear(d, qd, False), nn.Linear(d, qd, False)
        self.w_v, self.w_z = nn.Linear(d, d, False), nn.Linear(d, d, False)
        self.w_o, self.w_gamma = nn.Linear(d, d, False), nn.Linear(d, ht, False)
        self.w_omega, self.w_xi = nn.Linear(d, 3 * ht, False), nn.Linear(d, 3 * ht, False)
        self.w_beta, self.a_log = nn.Linear(d, cfg.n_groups, True), nn.Parameter(torch.zeros(ht))
        dt = torch.logspace(math.log10(0.002), math.log10(0.15), ht)
        self.dt_bias = nn.Parameter(torch.log(torch.expm1(dt)))
        self.y_norm = nn.RMSNorm(d // cfg.n_groups)
        self.conv_q = nn.Conv1d(qd, qd, 4, groups=qd, bias=False) if cfg.use_conv else None
        self.conv_u = nn.Conv1d(qd, qd, 4, groups=qd, bias=False) if cfg.use_conv else None
        self.conv_v = nn.Conv1d(d, d, 4, groups=d, bias=False) if cfg.use_conv else None
        for lin in (self.w_q, self.w_u, self.w_v, self.w_z):
            nn.init.normal_(lin.weight, std=0.02)
        nn.init.normal_(self.w_o.weight, std=0.02 / math.sqrt(2.0 * max(1, cfg.n_layers)))
        nn.init.normal_(self.w_omega.weight, std=0.25 / math.sqrt(d))
        nn.init.normal_(self.w_xi.weight, std=0.05 / math.sqrt(d))
        for lin in (self.w_gamma, self.w_beta):
            nn.init.normal_(lin.weight, std=0.01)
        nn.init.constant_(self.w_beta.bias, -1.1)
        for c in (self.conv_q, self.conv_u, self.conv_v):
            if c is not None:
                _init_identity_causal_conv(c)

    def init_state(self, bsz: int, dev: torch.device, dt: torch.dtype) -> _SState:
        c, sd = self.cfg, _wd(dt)
        qd, dvc = 4 * c.n_groups * c.heads_per_group, c.d_model // (2 * c.n_groups)
        sh = (bsz, c.n_groups, c.heads_per_group, 2, dvc, 2)
        bs = torch.zeros(sh, device=dev, dtype=sd)
        ls = torch.full(sh[:3], LOG_DEAD_VALUE, device=dev, dtype=sd)
        if not c.use_conv:
            return (bs, ls, None, None, None)
        cs = [torch.zeros((bsz, ch, 3), device=dev, dtype=dt) for ch in (qd, qd, c.d_model)]
        return (bs, ls, cs[0], cs[1], cs[2])

    def _run(self, x: Tensor, st: _SState | None = None) -> tuple[Tensor, ...]:
        qr, ur, vr, z = self.w_q(x), self.w_u(x), self.w_v(x), self.w_z(x)
        cq, cu, cv = (None, None, None) if st is None else st[2:]
        if self.conv_q is not None and self.conv_u is not None and self.conv_v is not None:
            cs = (self.conv_q, self.conv_u, self.conv_v)
            if cq is None or cu is None or cv is None:
                qr, ur, vr = (
                    _causal_conv1d_forward(t, c) for t, c in zip((qr, ur, vr), cs, strict=True)
                )
            else:
                (qr, cq), (ur, cu), (vr, cv) = (
                    _causal_conv1d_step(t, c, b)
                    for t, c, b in zip((qr, ur, vr), cs, (cq, cu, cv), strict=True)
                )
        c, d = self.cfg, _wd(x.dtype)
        pfx, gs = x.shape[:-1], (c.n_groups, c.heads_per_group)
        dvc, om_s = c.d_model // (2 * c.n_groups), (*pfx, *gs, 3)
        qg = F.normalize(qr.to(d).view(*pfx, c.n_groups, -1), dim=-1, eps=c.klein_eps)
        ug = F.normalize(ur.to(d).view(*pfx, c.n_groups, -1), dim=-1, eps=c.klein_eps)
        qg, ug = qg.view(*pfx, *gs, 2, 2), ug.view(*pfx, *gs, 2, 2)
        vg = F.silu(vr).to(d).view(*pfx, c.n_groups, 1, dvc, 2)
        om, xi = self.w_omega(x).to(d).view(om_s), self.w_xi(x).to(d).view(om_s)
        bt = BETA_MAX * torch.sigmoid(self.w_beta(x).to(d)).unsqueeze(-1).expand(*pfx, *gs)
        sp = F.softplus(self.w_gamma(x).to(d) + self.dt_bias.to(d))
        gd = (-torch.exp(self.a_log.to(d)) * sp).view(*pfx, *gs)
        gm = build_sl2c_polar_operator(om, xi, ug, bt, eta_max=c.eta_max, eps=c.klein_eps)
        return (qg, *build_sl2c_leaves(gm, ug, vg, bt, gd), z, cq, cu, cv)

    def _out(self, yr: Tensor, z: Tensor, dt: torch.dtype) -> Tensor:
        yn = self.y_norm(yr.to(self.y_norm.weight.dtype)).reshape(*yr.shape[:-2], self.cfg.d_model)
        return self.w_o((yn * F.silu(z.to(yn.dtype))).to(dt))  # type: ignore[no-any-return]

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        qg, a0, la0, b0, lb0, z, *_ = self._run(x)
        pm = (0, 2, 3, 1)
        pa, pb = a0.permute(*pm, 4, 5, 6), b0.permute(*pm, 4, 5, 6)
        ys, bf, lbf, *_ = sl2c_scan_parallel(
            pa,
            la0.permute(*pm),
            pb,
            lb0.permute(*pm),
            q=qg.permute(*pm, 4, 5),
            chunk_size=self.cfg.chunk_size,
        )
        assert ys is not None
        yr = ys.sum(2).permute(0, 2, 1, 3, 4).reshape(x.shape[0], x.shape[1], self.cfg.n_groups, -1)
        return self._out(yr, z, x.dtype), bf, lbf

    def step_decode(self, x1: Tensor, st: _SState) -> tuple[Tensor, _SState]:
        qg, a0, la0, b0, lb0, z, cq, cu, cv = self._run(x1, st)
        bn, lbn = _cb(a0, la0, b0, lb0, st[0], st[1])
        yr = _read_y(qg, bn, lbn).sum(2).reshape(x1.shape[0], self.cfg.n_groups, -1)
        return self._out(yr, z, x1.dtype), (bn, lbn, cq, cu, cv)


class SL2CSpinorBlock(nn.Module):
    def __init__(self, cfg: SL2CSpinorConfig) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.RMSNorm(cfg.d_model), nn.RMSNorm(cfg.d_model)
        self.spinor = SL2CSpinorLayer(cfg)
        self.ff_gate = nn.Linear(cfg.d_model, cfg.d_ff, False) if cfg.d_ff > 0 else None
        self.ff_up = nn.Linear(cfg.d_model, cfg.d_ff, False) if cfg.d_ff > 0 else None
        self.ff_down = nn.Linear(cfg.d_ff, cfg.d_model, False) if cfg.d_ff > 0 else None
        if self.ff_gate is not None and self.ff_up is not None and self.ff_down is not None:
            nn.init.normal_(self.ff_gate.weight, std=0.02)
            nn.init.normal_(self.ff_up.weight, std=0.02)
            nn.init.normal_(self.ff_down.weight, std=0.02 / math.sqrt(2.0 * max(1, cfg.n_layers)))

    def _mlp(self, y: Tensor) -> Tensor:
        if self.ff_gate is None or self.ff_up is None or self.ff_down is None:
            return y
        h2 = self.norm2(y)
        return y + self.ff_down(F.silu(self.ff_gate(h2)) * self.ff_up(h2))  # type: ignore[no-any-return]

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        a, bf, lbf = self.spinor(self.norm1(x))
        return self._mlp(x + a), bf, lbf

    def step_decode(self, x1: Tensor, st: _SState) -> tuple[Tensor, _SState]:
        a, nst = self.spinor.step_decode(self.norm1(x1), st)
        return self._mlp(x1 + a), nst


class SL2CSpinorLM(nn.Module):
    def __init__(self, cfg: SL2CSpinorConfig) -> None:
        super().__init__()
        self.cfg, self.vocab_size = cfg, cfg.vocab_size
        self.emb, self.norm_f = nn.Embedding(cfg.vocab_size, cfg.d_model), nn.RMSNorm(cfg.d_model)
        self.blocks = nn.ModuleList([SL2CSpinorBlock(cfg) for _ in range(cfg.n_layers)])
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        if cfg.tie_weights:
            self.head.weight = self.emb.weight
        else:
            nn.init.normal_(self.head.weight, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_logits_and_hidden(self, token_ids: Tensor) -> tuple[Tensor, Tensor]:
        h = self.emb(token_ids)
        for blk in self.blocks:
            h, _, _ = blk(h)
        hf: Tensor = self.norm_f(h)
        return self.head(hf), hf

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.forward_logits_and_hidden(token_ids)[0]

    def init_decode_states(self, bsz: int, dev: torch.device, dt: torch.dtype) -> list[_SState]:
        return [
            b.spinor.init_state(bsz, dev, dt) for b in self.blocks if isinstance(b, SL2CSpinorBlock)
        ]

    def step_decode(
        self, tok: Tensor, states: list[_SState]
    ) -> tuple[Tensor, Tensor, list[_SState]]:
        h, nxt = self.emb(tok), []
        for i, blk in enumerate(self.blocks):
            h, st = blk.step_decode(h, states[i])
            nxt.append(st)
        hf: Tensor = self.norm_f(h)
        return self.head(hf), hf, nxt


class _KleinLinear(nn.Module):
    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.linear = linear

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(project_klein(x, kappa=1.0))  # type: ignore[no-any-return]


class KleinBoundedWYLM(HouseholderWYLM):
    """`HouseholderWYLM` (`RMSNorm` intact) + `Π_1` juste avant `w_o` et `ff_down`."""

    def __init__(self, cfg: HouseholderWYConfig) -> None:
        if cfg.d_model % 4 != 0 or cfg.d_ff % 4 != 0:
            raise ValueError(
                f"d_model={cfg.d_model} et d_ff={cfg.d_ff} doivent être multiples de 4"
            )
        super().__init__(cfg)
        for blk in self.blocks:
            assert isinstance(blk, HouseholderWYBlock)
            blk.wy.w_o = _KleinLinear(blk.wy.w_o)  # type: ignore[assignment]
            blk.ff_down = _KleinLinear(blk.ff_down)  # type: ignore[assignment]


AnyBoundsArm = HouseholderWYLM | SL2CSpinorLM


def _pcount(
    arm: str, v: int, d: int, nl: int, h: int, g: int, hg: int, dff: int, cv: bool, tw: bool
) -> int:
    hd = (1 if tw else 2) * v * d + d
    if arm == "M2":
        ht, qd = g * hg, 4 * g * hg
        lay = 2 * d + 2 * qd * d + 3 * d * d + 7 * ht * d + g * (d + 1) + 2 * ht + d // g
        return hd + nl * (lay + 3 * d * dff + (4 * (2 * qd + d) if cv else 0))
    nh = 2 if arm.startswith("W2") else 1
    lay = 2 * d + (3 + 2 * nh) * d * d + nh * h * (d + 1) + h * d + 2 * h + d // h
    return hd + nl * (lay + 3 * d * dff + (4 * (1 + 2 * nh) * d if cv else 0))


def build_bounds_arm(
    arm: str,
    *,
    vocab_size: int = 8192,
    d_model: int = 512,
    n_layers: int = 8,
    n_heads_wy: int = 8,
    n_groups: int = 2,
    heads_per_group: int = 32,
    d_ff: int | None = None,
    chunk_size: int = 64,
    use_conv: bool = True,
    use_triton: bool = False,
    tie_weights: bool = True,
    eta_max: float = 1.0,
) -> AnyBoundsArm:
    if arm not in ARM_NAMES:
        raise ValueError(f"Bras inconnu : {arm!r} (attendu parmi {ARM_NAMES})")
    v, d, nl, h, g, hg = vocab_size, d_model, n_layers, n_heads_wy, n_groups, heads_per_group
    if d_ff is None:
        base = 1344 if d == 512 else max(16, (2 * d // 4) * 4)
        tgt = _pcount("W1", v, d, nl, h, g, hg, base, use_conv, tie_weights)
        b0 = _pcount(arm, v, d, nl, h, g, hg, 0, use_conv, tie_weights)
        lo = 0 if arm == "M2" else 4
        dff = base if arm.startswith("W1") else max(lo, round((tgt - b0) / (12 * d * nl)) * 4)
    else:
        dff = d_ff
    if arm == "M2":
        return SL2CSpinorLM(
            SL2CSpinorConfig(v, d, nl, g, hg, dff, chunk_size, use_conv, eta_max, 1e-6, tie_weights)
        )
    nh = 2 if arm.startswith("W2") else 1
    c_w = HouseholderWYConfig(
        v, d, nl, h, dff, nh, 4, chunk_size, use_triton, use_conv, 2.0, tie_weights
    )
    return KleinBoundedWYLM(c_w) if arm.endswith("_klein") else HouseholderWYLM(c_w)


def compute_model_state_bytes(
    model: AnyBoundsArm, *, batch_size: int = 1, dtype: torch.dtype = torch.float32
) -> int:
    total = 0
    for st in model.init_decode_states(batch_size, torch.device("cpu"), dtype):
        bs = st if isinstance(st, tuple) else (st.s_mat, st.conv_q, st.conv_k, st.conv_v)
        total += sum(int(t.numel() * t.element_size()) for t in bs if t is not None)
    return total


class BoundsMuonAdamW(SpinorMuonAdamW):
    """Réutilise `SpinorMuonAdamW` en ajoutant `w_xi` à `adam_gates`."""

    def __init__(self, model: nn.Module, **kw: float) -> None:
        super().__init__(model, **kw)
        move = [p for n, p in model.named_parameters() if p.requires_grad and "w_xi" in n]
        if not move:
            return
        ids = {id(p) for p in move}
        self.muon_params = [p for p in self.muon_params if id(p) not in ids]
        kept = []
        for pg, lr in zip(self.adam.param_groups, self._adam_base_lrs, strict=True):
            pg["params"] = [p for p in pg["params"] if id(p) not in ids]
            if pg["params"]:
                kept.append((pg, lr))
        self.adam.param_groups[:] = [pg for pg, _ in kept]
        self._adam_base_lrs = tuple(lr for _, lr in kept)
        grp: dict[tuple[int, int, torch.dtype, torch.device], list[Tensor]] = {}
        for p in self.muon_params:
            grp.setdefault((p.shape[0], p.shape[1], p.dtype, p.device), []).append(p)
        b_fn = lambda ps, r, c, dt, dv: _MuonBucket(
            tuple(ps), torch.zeros((len(ps), r, c), dtype=dt, device=dv), math.sqrt(max(1.0, r / c))
        )
        self.buckets = [b_fn(ps, *k) for k, ps in grp.items()]
        lr_g = 0.5 * self.lr_adam_base
        self.adam.add_param_group({"params": move, "lr": lr_g, "weight_decay": 0.0})
        self._adam_base_lrs = (*self._adam_base_lrs, lr_g)
        for n in [k for k in self.param_routing if "w_xi" in k]:
            self.param_routing[n] = "adam_gates"


def build_bounds_optimizer(model: nn.Module, **kw: float) -> BoundsMuonAdamW:
    return BoundsMuonAdamW(model, **kw)


def _act_group(name: str) -> str:
    b = name.removesuffix(".linear")
    if b.endswith((".w_o", ".ff_down")):
        return "w_o" if b.endswith(".w_o") else "ff_down"
    m = (".w_q", ".w_u", ".w_k", ".w_v", ".w_z", ".ff_gate", ".ff_up")
    return "manifold" if (b == "head" or b.endswith(m)) else "other"


@torch.no_grad()
def capture_activation_metrics(
    model: nn.Module, token_ids: Tensor, *, quantize_w8a8: bool = False
) -> dict[str, object]:
    """Capture `w_o`, `ff_down`, `manifold` (post-`Π_1`) sans muter les poids."""
    groups, per, hs, bkp = ("w_o", "ff_down", "manifold"), {}, [], {}
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or _act_group(name) not in groups:
            continue
        dq = quantize_w8a8 and name != "head"
        if dq:
            bkp[name] = (mod, mod.weight)
            w8 = quantize_weight_w8_per_channel(mod.weight)
            mod.weight = nn.Parameter(w8, requires_grad=False)

        def _hk(_m: nn.Module, args: tuple[Tensor, ...], ln: str = name, qf: bool = dq) -> Tensor:
            af = args[0].detach().float()
            pt = compute_sqnr_db(af, quantize_act_a8_symmetric(af, mode="per_tensor"))
            tk = compute_sqnr_db(af, quantize_act_a8_symmetric(af, mode="per_token"))
            ma = float(af.abs().max())
            if ln in per:
                prev = per[ln]
                per[ln] = {
                    "max_abs": max(prev["max_abs"], ma),
                    "pt": min(prev["pt"], pt),
                    "tk": min(prev["tk"], tk),
                }
            else:
                per[ln] = {"max_abs": ma, "pt": pt, "tk": tk}
            return quantize_act_a8_symmetric(args[0], mode="per_tensor") if qf else args[0]

        hs.append(mod.register_forward_pre_hook(_hk))
    was_t = model.training
    model.eval()
    try:
        logits: Tensor = model(token_ids)
    finally:
        for h in hs:
            h.remove()
        for mod, orig in bkp.values():
            mod.weight = orig
        if was_t:
            model.train()
    summary = {}
    for g in groups:
        es = [v for k, v in per.items() if _act_group(k) == g]
        summary[g] = (
            {
                "count": float(len(es)),
                "max_abs": max(e["max_abs"] for e in es),
                "min_sqnr_per_tensor_db": min(e["pt"] for e in es),
                "min_sqnr_per_token_db": min(e["tk"] for e in es),
            }
            if es
            else {"count": 0.0}
        )
    return {"logits": logits, "summary": summary, "per_layer": per}
