"""C186 — `PBDR-Cont + Mahalanobis-RLS` : modèle du monde continu analytique sans rétropropagation.

Issu de l'arbitrage hostile-constructif du Tour 50 (`PBDR` falsifié sur octets discrets `R1`,
promu sur physique continue non linéaire `D4` et révision de rupture `B7`) :
  - **Zéro rétropropagation** (`0` appel à `.backward()`, `0` SGD/Adam/Muon).
  - **Zéro constante arbitraire** : géométrie sous-cubique déterminée uniquement par l'échelle `S`
    (`d = max(2, round(S^(1/3)))`, `H = S // d`, décroissances dyadiques `alpha_h = 1 - 2^{-h}`),
    régularisation RMT exacte `lambda = tr(Sigma) * q / N`, borne radiale empirique `R_emp`
    (identité stricte sur la variété d'entraînement, bornée hors support).
  - **Déflation orthogonale inter-couches** : chaque couche `l` extrait une CCA bilinéaire sur le
    résidu orthogonal `F^{(l)} = F^{(l-1)} - E_hat[F^{(l-1)} | z^{(l-1)}]`.
  - **Couche universelle `B7` (`MahalanobisBayesianRLS`)** : filtre RLS/Kalman bayésien résiduel
    en espace d'observation à bruit de processus adaptatif `Q_t = max(0, nu_t - 1) * sigma^2 / d_k * I`
    (mise à jour de Joseph PSD exacte, zéro hyperparamètre libre, greffable sur tout modèle continu).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


def resolve_subcubic_geometry(s_width: int) -> tuple[int, int, int, Tensor]:
    """Résout la géométrie sous-cubique sans constante arbitraire à partir du seul paramètre `S`.

    Garantit : `d = max(2, round(S^(1/3)))`, `H = max(2, S // d)`, `S_eff = H * d`,
    coût par tête `O(d^2) = O(S^{2/3})` et coût total de covariance `O(N * S^2)` (`D4`),
    ainsi que les décroissances dyadiques `alpha_h = 1 - 2^{-h}`.
    """
    if s_width < 4:
        raise ValueError(f"s_width doit être >= 4, reçu {s_width}")
    head_dim = max(2, round(s_width ** (1.0 / 3.0)))
    n_heads = max(2, s_width // head_dim)
    s_eff = n_heads * head_dim
    alphas = torch.tensor([1.0 - (2.0 ** (-h)) for h in range(n_heads)], dtype=torch.float64)
    return n_heads, head_dim, s_eff, alphas


def build_dct_matrix(size: int) -> Tensor:
    """Construit la matrice orthogonale DCT-II déterministe de taille `(size, size)`."""
    k = torch.arange(size, dtype=torch.float64).unsqueeze(1)
    n = torch.arange(size, dtype=torch.float64).unsqueeze(0)
    mat = torch.cos(math.pi * (n + 0.5) * k / float(size))
    mat[0] *= math.sqrt(1.0 / float(size))
    mat[1:] *= math.sqrt(2.0 / float(size))
    return mat


def build_ema_matrices(seq_len: int, alphas: Tensor) -> Tensor:
    """Construit les matrices triangulaires causales EMA de taille `(H, T, T)`."""
    n_heads = int(alphas.shape[0])
    idx = torch.arange(seq_len, dtype=torch.float64)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    mask = diff >= 0
    mats = torch.zeros((n_heads, seq_len, seq_len), dtype=torch.float64)
    for h in range(n_heads):
        a = float(alphas[h].item())
        if a == 0.0:
            mats[h] = torch.eye(seq_len, dtype=torch.float64)
        else:
            vals = (1.0 - a) * (a ** diff.clamp(min=0.0))
            mats[h] = torch.where(mask, vals, torch.zeros_like(vals))
    return mats


def apply_causal_ema(x: Tensor, ema_mats: Tensor) -> Tensor:
    """Applique la banque EMA causale `ema_mats` `(H, T, T)` sur `x` `(B, T, H, d)`."""
    xh = x.permute(0, 2, 1, 3)
    out = torch.matmul(ema_mats.unsqueeze(0), xh)
    return out.permute(0, 2, 1, 3).contiguous()


def hard_ball_project(u: Tensor, radius: float) -> Tensor:
    """Projection radiale exacte sur `||u||_2 <= radius` (identité stricte dans la boule)."""
    norm = u.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return u * (radius / norm).clamp(max=1.0)


@dataclass(frozen=True)
class CCAProjection:
    """Projection canonique prédictive fermée `(x - mean_x) @ w_x`."""

    mean_x: Tensor
    w_x: Tensor
    rhos: Tensor
    v_f: Tensor

    def transform(self, x: Tensor) -> Tensor:
        """Projette `x` `(..., p)` dans le sous-espace canonique `(..., rank)`."""
        return (x - self.mean_x) @ self.w_x


def fit_ridge_rmt(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Régression Ridge fermée calibrée RMT sans constante libre : `lambda = tr(Sigma_XX) * d_y / N`."""
    n_tot, p = int(x.shape[0]), int(x.shape[1])
    d_y = int(y.shape[1])
    mx = x.mean(dim=0)
    my = y.mean(dim=0)
    xc = x - mx
    yc = y - my
    cov_xx = (xc.T @ xc) / float(n_tot)
    cov_xy = (xc.T @ yc) / float(n_tot)
    lam = max(float(torch.trace(cov_xx).item()) * float(d_y) / float(n_tot), 1e-12)
    w = torch.linalg.solve(cov_xx + lam * torch.eye(p, dtype=torch.float64), cov_xy)
    b = my - mx @ w
    return w, b


def fit_cca_rmt(x: Tensor, f_wh: Tensor, rank: int) -> CCAProjection:
    """CCA prédictive fermée avec régularisation RMT exacte `lambda = tr(Sigma_XX) * q_F / N`."""
    n_tot, p = int(x.shape[0]), int(x.shape[1])
    q_f = int(f_wh.shape[1])
    mean_x = x.mean(dim=0)
    xc = x - mean_x
    cov_xx = (xc.T @ xc) / float(n_tot)
    tr_xx = float(torch.trace(cov_xx).item())
    lam = max(tr_xx * float(q_f) / float(n_tot), 1e-12)
    evals, evecs = torch.linalg.eigh(cov_xx + lam * torch.eye(p, dtype=torch.float64))
    inv_sqrt = evals.clamp(min=1e-12).rsqrt()
    inv_sqrt_mat = (evecs * inv_sqrt.unsqueeze(0)) @ evecs.T

    cov_xf = (xc.T @ f_wh) / float(n_tot)
    k_mat = inv_sqrt_mat @ cov_xf
    u_k, s_k, vh_k = torch.linalg.svd(k_mat, full_matrices=False)
    r_eff = min(rank, int(u_k.shape[1]))

    w_x = inv_sqrt_mat @ u_k[:, :r_eff]
    rhos = s_k[:r_eff].clamp(min=0.0, max=1.0)
    v_f = vh_k[:r_eff, :].T

    if r_eff < rank:
        w_pad = torch.zeros((p, rank), dtype=torch.float64)
        w_pad[:, :r_eff] = w_x
        r_pad = torch.zeros((rank,), dtype=torch.float64)
        r_pad[:r_eff] = rhos
        v_pad = torch.zeros((q_f, rank), dtype=torch.float64)
        v_pad[:, :r_eff] = v_f
        return CCAProjection(mean_x=mean_x, w_x=w_pad, rhos=r_pad, v_f=v_pad)
    return CCAProjection(mean_x=mean_x, w_x=w_x, rhos=rhos, v_f=v_f)


def build_compact_future_whitened(y_seq: Tensor, alphas: Tensor, s_eff: int) -> Tensor:
    """Construit la cible future multi-échelles compacte blanchie `F_wh` `(N, q_F)` (`q_F <= S_eff`)."""
    bsz, seq_len, d_y = int(y_seq.shape[0]), int(y_seq.shape[1]), int(y_seq.shape[2])
    n_tot = bsz * seq_len
    y2 = y_seq.reshape(n_tot, d_y)
    yc = (y2 - y2.mean(dim=0, keepdim=True)).reshape(bsz, seq_len, d_y)

    ema_mats = build_ema_matrices(seq_len, alphas)
    f_list: list[Tensor] = []
    for h in range(int(alphas.shape[0])):
        fh = torch.matmul(ema_mats[h].T.unsqueeze(0), yc)
        fh2 = fh.reshape(n_tot, d_y)
        fh2 = fh2 - fh2.mean(dim=0, keepdim=True)
        tr_h = float((fh2 * fh2).sum().item()) / float(n_tot)
        if tr_h > 1e-12:
            fh2 = fh2 / math.sqrt(tr_h)
        f_list.append(fh2)
    f_all = torch.cat(f_list, dim=-1)

    cov_f = (f_all.T @ f_all) / float(n_tot)
    evals_f, evecs_f = torch.linalg.eigh(cov_f)
    max_ev = float(evals_f.max().clamp(min=1e-12).item())
    lam_floor = max(float(torch.trace(cov_f).item()) / float(n_tot), 1e-8 * max_ev)
    valid = torch.where(evals_f > lam_floor)[0]
    if int(valid.numel()) == 0:
        valid = torch.tensor([int(evals_f.numel()) - 1])
    if int(valid.numel()) > s_eff:
        valid = valid[-s_eff:]
    q_f = int(valid.numel())
    lam_f = float(torch.trace(cov_f).item()) * float(q_f) / float(n_tot * int(cov_f.shape[0]))
    inv_sqrt = (evals_f[valid] + lam_f).rsqrt()
    return (f_all @ evecs_f[:, valid]) * inv_sqrt.unsqueeze(0)


def deflate_and_whiten_target(f_cur: Tensor, z_layer: Tensor) -> Tensor:
    """Déflation orthogonale fermée : projette `f_cur` sur l'orthogonal de `z_layer` et re-blanchit."""
    n_tot, q_f = int(f_cur.shape[0]), int(f_cur.shape[1])
    z2 = z_layer.reshape(n_tot, -1)
    w, b = fit_ridge_rmt(z2, f_cur)
    res = f_cur - (z2 @ w + b)
    res = res - res.mean(dim=0, keepdim=True)
    cov = (res.T @ res) / float(n_tot)
    lam = max(float(torch.trace(cov).item()) * float(q_f) / float(n_tot * q_f), 1e-10)
    evals, evecs = torch.linalg.eigh(cov + lam * torch.eye(q_f, dtype=torch.float64))
    inv_sqrt = evals.clamp(min=1e-10).rsqrt()
    return (res @ evecs) * inv_sqrt.unsqueeze(0)


@dataclass(frozen=True)
class PBDRContBlock:
    """Bloc canonique analytique `PBDR-Cont` (0 rétropropagation, 0 constante arbitraire)."""

    s_eff: int
    n_heads: int
    head_dim: int
    alphas: Tensor
    dct_mat: Tensor
    r_in: int
    r_rec: int
    proj_in: CCAProjection
    in_radius: float
    head_ccas: list[CCAProjection]
    head_radii: list[float]
    ff_cca: CCAProjection
    # Fermeture récurrente bilinéaire 2SLS (R2 : t >= 1 + q_init fermé)
    rec_a0: Tensor
    rec_ak: Tensor
    rec_b: Tensor
    rec_bias: Tensor
    rec_q_init: Tensor
    rec_radius: float
    fuse_cca: CCAProjection

    def _embed_and_mix(self, z_prev: Tensor) -> tuple[Tensor, Tensor]:
        bsz, seq_len, _ = z_prev.shape
        e_t = self.proj_in.transform(z_prev.reshape(-1, int(z_prev.shape[-1]))).reshape(
            bsz, seq_len, self.r_in
        )
        e_t = hard_ball_project(e_t, self.in_radius)
        if self.r_in < self.s_eff:
            e_pad = torch.zeros((bsz, seq_len, self.s_eff), dtype=torch.float64)
            e_pad[:, :, : self.r_in] = e_t
        else:
            e_pad = e_t
        e_mix = e_pad @ self.dct_mat
        return e_t, e_mix.reshape(bsz, seq_len, self.n_heads, self.head_dim)

    def _compute_ff(self, e_tilde: Tensor, ema_mats: Tensor) -> Tensor:
        bsz, seq_len, n_h, d = e_tilde.shape
        m_all = apply_causal_ema(e_tilde, ema_mats)
        m_prev = torch.cat(
            [torch.zeros((bsz, 1, n_h, d), dtype=torch.float64), m_all[:, :-1]], dim=1
        )
        z_heads: list[Tensor] = []
        for h in range(n_h):
            eh = e_tilde[:, :, h, :]
            mh = m_prev[:, :, h, :]
            outer = (eh.unsqueeze(-1) * mh.unsqueeze(-2)).reshape(bsz, seq_len, d * d)
            phi_h = torch.cat([eh, mh, outer], dim=-1)
            zh = (
                self.head_ccas[h]
                .transform(phi_h.reshape(-1, int(phi_h.shape[-1])))
                .reshape(bsz, seq_len, d)
            )
            zh = hard_ball_project(zh, self.head_radii[h])
            z_heads.append(zh)
        z_cat = torch.stack(z_heads, dim=2).reshape(bsz, seq_len, self.s_eff)
        return self.ff_cca.transform(z_cat.reshape(-1, self.s_eff)).reshape(
            bsz, seq_len, self.s_eff
        )

    def _rollout_rec(self, e_drive: Tensor) -> Tensor:
        bsz, seq_len, _ = e_drive.shape
        d = self.head_dim
        e_rec = e_drive[:, :, : self.r_rec]
        q_out = torch.zeros((bsz, seq_len, d), dtype=torch.float64)
        q = self.rec_q_init.unsqueeze(0).expand(bsz, d).clone()
        for t in range(seq_len):
            et = e_rec[:, t, :]
            a_dyn = torch.einsum("bk,kij->bij", et, self.rec_ak)
            q_next = (
                q @ self.rec_a0
                + torch.bmm(q.unsqueeze(1), a_dyn).squeeze(1)
                + et @ self.rec_b
                + self.rec_bias
            )
            q = hard_ball_project(q_next, self.rec_radius)
            q_out[:, t, :] = q
        return q_out

    def forward(self, z_prev: Tensor) -> Tensor:
        """Passe causale complète du bloc retournant `z_out` `(B, T, S_eff)`."""
        seq_len = int(z_prev.shape[1])
        ema_mats = build_ema_matrices(seq_len, self.alphas)
        e_t, e_tilde = self._embed_and_mix(z_prev)
        z_ff = self._compute_ff(e_tilde, ema_mats)
        q_rec = self._rollout_rec(e_t)
        cat = torch.cat([z_ff, q_rec], dim=-1)
        bsz = int(z_prev.shape[0])
        return self.fuse_cca.transform(cat.reshape(-1, int(cat.shape[-1]))).reshape(
            bsz, seq_len, self.s_eff
        )


def _fit_pbdr_cont_block(
    z_prev: Tensor,
    f_wh: Tensor,
    s_width: int,
) -> tuple[PBDRContBlock, Tensor]:
    """Ajuste analytiquement (1 passe, 0 BP) un bloc `PBDRContBlock` et retourne `(bloc, z_out)`."""
    bsz, seq_len, d_in = int(z_prev.shape[0]), int(z_prev.shape[1]), int(z_prev.shape[2])
    n_tot = bsz * seq_len
    n_heads, head_dim, s_eff, alphas = resolve_subcubic_geometry(s_width)
    dct_mat = build_dct_matrix(s_eff)
    ema_mats = build_ema_matrices(seq_len, alphas)

    r_in = min(d_in, s_eff)
    proj_in = fit_cca_rmt(z_prev.reshape(n_tot, d_in), f_wh, rank=r_in)
    e_raw = proj_in.transform(z_prev.reshape(n_tot, d_in)).reshape(bsz, seq_len, r_in)
    in_radius = max(float(e_raw.norm(dim=-1).max().item()), math.sqrt(float(r_in)))
    e_t = hard_ball_project(e_raw, in_radius)

    if r_in < s_eff:
        e_pad = torch.zeros((bsz, seq_len, s_eff), dtype=torch.float64)
        e_pad[:, :, :r_in] = e_t
    else:
        e_pad = e_t
    e_tilde = (e_pad @ dct_mat).reshape(bsz, seq_len, n_heads, head_dim)

    m_all = apply_causal_ema(e_tilde, ema_mats)
    m_prev = torch.cat(
        [torch.zeros((bsz, 1, n_heads, head_dim), dtype=torch.float64), m_all[:, :-1]], dim=1
    )

    head_ccas: list[CCAProjection] = []
    head_radii: list[float] = []
    z_heads: list[Tensor] = []
    for h in range(n_heads):
        eh = e_tilde[:, :, h, :]
        mh = m_prev[:, :, h, :]
        outer = (eh.unsqueeze(-1) * mh.unsqueeze(-2)).reshape(bsz, seq_len, head_dim * head_dim)
        phi_h = torch.cat([eh, mh, outer], dim=-1)
        cca_h = fit_cca_rmt(phi_h.reshape(n_tot, -1), f_wh, rank=head_dim)
        zh = cca_h.transform(phi_h.reshape(n_tot, -1)).reshape(bsz, seq_len, head_dim)
        rad_h = max(float(zh.norm(dim=-1).max().item()), math.sqrt(float(head_dim)))
        zh = hard_ball_project(zh, rad_h)
        head_ccas.append(cca_h)
        head_radii.append(rad_h)
        z_heads.append(zh)

    z_cat = torch.stack(z_heads, dim=2).reshape(bsz, seq_len, s_eff)
    ff_cca = fit_cca_rmt(z_cat.reshape(n_tot, s_eff), f_wh, rank=s_eff)
    z_ff = ff_cca.transform(z_cat.reshape(n_tot, s_eff)).reshape(bsz, seq_len, s_eff)

    # Branche récurrente bilinéaire 2SLS (R2 : t >= 1 + q_init fermé à t = 0)
    r_rec = min(r_in, head_dim)
    s_fut = (f_wh @ ff_cca.v_f[:, :head_dim]).reshape(bsz, seq_len, head_dim)
    psi_hat = (z_ff[:, :, :head_dim] * ff_cca.rhos[:head_dim].view(1, 1, head_dim)).contiguous()
    e_rec = e_t[:, :, :r_rec]

    q_prev_tr = psi_hat[:, :-1, :].reshape(-1, head_dim)
    e_cur_tr = e_rec[:, 1:, :].reshape(-1, r_rec)
    y_cur_tr = s_fut[:, 1:, :].reshape(-1, head_dim)
    cross_tr = (e_cur_tr.unsqueeze(-1) * q_prev_tr.unsqueeze(-2)).reshape(-1, r_rec * head_dim)
    design = torch.cat([q_prev_tr, cross_tr, e_cur_tr], dim=-1)
    w_rec, rec_bias = fit_ridge_rmt(design, y_cur_tr)

    rec_a0 = w_rec[:head_dim, :].contiguous()
    rec_ak = (
        w_rec[head_dim : head_dim + r_rec * head_dim, :]
        .reshape(r_rec, head_dim, head_dim)
        .contiguous()
    )
    rec_b = w_rec[head_dim + r_rec * head_dim :, :].contiguous()

    # Résolution fermée de q_init à t = 0 : (A0 + sum_k e_{0,k} A_k) q_init ≈ s_fut_0 - e_0 B - bias
    e0 = e_rec[:, 0, :]
    a0_eff = rec_a0.unsqueeze(0) + torch.einsum("bk,kij->bij", e0, rec_ak)
    rhs0 = s_fut[:, 0, :] - e0 @ rec_b - rec_bias
    a_t = a0_eff.transpose(1, 2)  # (B, d_out, d_in) -> q_init @ A = rhs => A^T q_init = rhs
    ata = torch.einsum("bji,bjk->ik", a_t, a_t) / float(bsz)
    atr = torch.einsum("bji,bj->i", a_t, rhs0) / float(bsz)
    lam_q = max(float(torch.trace(ata).item()) / float(bsz), 1e-10)
    rec_q_init = torch.linalg.solve(ata + lam_q * torch.eye(head_dim, dtype=torch.float64), atr)

    rec_radius = max(float(s_fut.norm(dim=-1).max().item()), math.sqrt(float(head_dim)))

    # Rollout causal exact du bloc pour entraîner la fusion CCA
    q_out = torch.zeros((bsz, seq_len, head_dim), dtype=torch.float64)
    q = rec_q_init.unsqueeze(0).expand(bsz, head_dim).clone()
    for t in range(seq_len):
        et = e_rec[:, t, :]
        a_dyn = torch.einsum("bk,kij->bij", et, rec_ak)
        q_next = q @ rec_a0 + torch.bmm(q.unsqueeze(1), a_dyn).squeeze(1) + et @ rec_b + rec_bias
        q = hard_ball_project(q_next, rec_radius)
        q_out[:, t, :] = q

    cat_fuse = torch.cat([z_ff, q_out], dim=-1)
    fuse_cca = fit_cca_rmt(cat_fuse.reshape(n_tot, -1), f_wh, rank=s_eff)
    z_out = fuse_cca.transform(cat_fuse.reshape(n_tot, -1)).reshape(bsz, seq_len, s_eff)

    blk = PBDRContBlock(
        s_eff=s_eff,
        n_heads=n_heads,
        head_dim=head_dim,
        alphas=alphas,
        dct_mat=dct_mat,
        r_in=r_in,
        r_rec=r_rec,
        proj_in=proj_in,
        in_radius=in_radius,
        head_ccas=head_ccas,
        head_radii=head_radii,
        ff_cca=ff_cca,
        rec_a0=rec_a0,
        rec_ak=rec_ak,
        rec_b=rec_b,
        rec_bias=rec_bias,
        rec_q_init=rec_q_init,
        rec_radius=rec_radius,
        fuse_cca=fuse_cca,
    )
    return blk, z_out


class MahalanobisBayesianRLS:
    """Couche universelle `R3` de révision `B7` (RLS/Kalman bayésien résiduel, 0 BP, 0 constante).

    En espace d'observation continu :
      - Bruit de mesure calibré sur l'entraînement : `R = sigma2_slow`.
      - Surprise de Mahalanobis : `nu_t = ||e_t||^2 / (d_y * (R + k^T P k))`.
      - Bruit de processus adaptatif : `Q_t = max(0, nu_t - 1) * (R / d_k) * I`
        (strictement nul en régime stationnaire `nu_t <= 1`, ouvre `P` instantanément sur rupture `B7`).
      - Mise à jour de covariance de Joseph garantissant symétrie et définie-positivité exactes.
    """

    def __init__(self, sigma2_slow: float) -> None:
        if sigma2_slow <= 0.0:
            raise ValueError(f"sigma2_slow doit être > 0, reçu {sigma2_slow}")
        self.sigma2_slow = float(sigma2_slow)

    def adapt_sequence(
        self,
        pred_slow: Tensor,
        obs_true: Tensor,
        keys: Tensor,
        return_diagnostics: bool = False,
    ) -> tuple[Tensor, dict[str, float]]:
        """Corrige causalement `pred_slow` `(B, T, d_y)` à partir des observations passées `obs_true`.

        `pred_slow[:, t]` prédit `obs_true[:, t + 1]` (donc `obs_true` a longueur `T + 1` et
        à l'instant `t > 0`, seul `obs_true[:, t]` déjà observé met à jour le filtre).
        """
        bsz, seq_len, d_y = (
            int(pred_slow.shape[0]),
            int(pred_slow.shape[1]),
            int(pred_slow.shape[2]),
        )
        if int(obs_true.shape[1]) < seq_len:
            raise ValueError("obs_true doit contenir au moins seq_len pas")

        k64 = keys.to(torch.float64)
        k_aug = torch.cat([torch.ones((bsz, seq_len, 1), dtype=torch.float64), k64], dim=-1)
        d_k = int(k_aug.shape[-1])

        r_var = self.sigma2_slow
        w_res = torch.zeros((bsz, d_k, d_y), dtype=torch.float64)
        eye_k = torch.eye(d_k, dtype=torch.float64).unsqueeze(0)
        p_mat = (r_var / float(d_k)) * eye_k.expand(bsz, d_k, d_k).clone()

        out = pred_slow.to(torch.float64).clone()
        max_sym_err = 0.0
        min_eig = float("inf")
        max_nu = 0.0

        for t in range(seq_len):
            if t > 0:
                kp = k_aug[:, t - 1, :]  # (B, d_k)
                y_res_obs = obs_true[:, t, :].to(torch.float64) - pred_slow[:, t - 1, :].to(
                    torch.float64
                )
                y_res_hat = torch.bmm(kp.unsqueeze(1), w_res).squeeze(1)
                innov = y_res_obs - y_res_hat

                pk_pre = torch.bmm(p_mat, kp.unsqueeze(-1)).squeeze(-1)
                s_pre = r_var + (kp * pk_pre).sum(dim=-1).clamp(min=1e-12)
                nu = (innov * innov).sum(dim=-1) / (float(d_y) * s_pre)
                q_scale = (nu - 1.0).clamp(min=0.0) * (r_var / float(d_k))
                if return_diagnostics:
                    max_nu = max(max_nu, float(nu.max().item()))

                p_pred = p_mat + q_scale.view(bsz, 1, 1) * eye_k
                pk = torch.bmm(p_pred, kp.unsqueeze(-1)).squeeze(-1)
                s_tot = r_var + (kp * pk).sum(dim=-1).clamp(min=1e-12)
                gain = pk / s_tot.unsqueeze(-1)  # (B, d_k)

                w_res = w_res + torch.bmm(gain.unsqueeze(-1), innov.unsqueeze(1))
                # Forme de Joseph exacte : P = (I - g k^T) P_pred (I - g k^T)^T + R g g^T
                i_minus_gk = eye_k - torch.bmm(gain.unsqueeze(-1), kp.unsqueeze(1))
                p_mat = torch.bmm(
                    torch.bmm(i_minus_gk, p_pred), i_minus_gk.transpose(-1, -2)
                ) + r_var * torch.bmm(gain.unsqueeze(-1), gain.unsqueeze(1))
                p_mat = 0.5 * (p_mat + p_mat.transpose(-1, -2))

                if return_diagnostics:
                    sym_e = float((p_mat - p_mat.transpose(-1, -2)).abs().max().item())
                    ev_min = float(torch.linalg.eigvalsh(p_mat).min().item())
                    max_sym_err = max(max_sym_err, sym_e)
                    min_eig = min(min_eig, ev_min)

            kt = k_aug[:, t, :]
            corr = torch.bmm(kt.unsqueeze(1), w_res).squeeze(1)
            out[:, t, :] = pred_slow[:, t, :].to(torch.float64) + corr

        diag = {"max_sym_err": max_sym_err, "min_eig": min_eig, "max_nu": max_nu}
        return out.to(pred_slow.dtype), diag


class PBDRContModel:
    """Modèle du monde continu multi-niveaux sans rétropropagation (`PBDR-Cont + R3 RLS`)."""

    def __init__(self, s_width: int, n_layers: int = 3, use_deflation: bool = True) -> None:
        self.s_width = s_width
        self.n_layers = n_layers
        self.use_deflation = use_deflation
        self.n_heads, self.head_dim, self.s_eff, self.alphas = resolve_subcubic_geometry(s_width)

        self.x_mean: Tensor | None = None
        self.x_std: Tensor | None = None
        self.blocks: list[PBDRContBlock] = []
        self.w_out: Tensor | None = None
        self.b_out: Tensor | None = None
        self.sigma2_slow: float = 1e-4
        self.rls: MahalanobisBayesianRLS | None = None

    def _assemble_input(self, obs: Tensor, act: Tensor | None) -> Tensor:
        raw = torch.cat([obs, act], dim=-1) if act is not None else obs
        return raw.to(torch.float64)

    def fit(self, obs_seq: Tensor, act_seq: Tensor | None = None) -> PBDRContModel:
        """Apprend toutes les couches et la tête prédictive en forme fermée (0 BP, 1 passe)."""
        obs_prev = obs_seq[:, :-1, :].to(torch.float64)
        obs_next = obs_seq[:, 1:, :].to(torch.float64)
        act_prev = None if act_seq is None else act_seq[:, :-1, :].to(torch.float64)
        delta_y = obs_next - obs_prev

        x_raw = self._assemble_input(obs_prev, act_prev)
        bsz, seq_len, d_in = int(x_raw.shape[0]), int(x_raw.shape[1]), int(x_raw.shape[2])
        x_flat = x_raw.reshape(bsz * seq_len, d_in)
        self.x_mean = x_flat.mean(dim=0)
        self.x_std = x_flat.std(dim=0).clamp(min=1e-6)
        x_std_seq = ((x_flat - self.x_mean) / self.x_std).reshape(bsz, seq_len, d_in)

        f_cur = build_compact_future_whitened(delta_y, self.alphas, self.s_eff)
        self.blocks = []
        z_layers: list[Tensor] = []
        z_cur = x_std_seq
        for _ in range(self.n_layers):
            blk, z_cur = _fit_pbdr_cont_block(z_cur, f_cur, s_width=self.s_width)
            self.blocks.append(blk)
            z_layers.append(z_cur)
            if self.use_deflation:
                f_cur = deflate_and_whiten_target(f_cur, z_cur)

        feats = torch.cat(z_layers, dim=-1)
        f_flat = feats.reshape(bsz * seq_len, -1)
        y_flat = delta_y.reshape(bsz * seq_len, -1)
        self.w_out, self.b_out = fit_ridge_rmt(f_flat, y_flat)

        pred_delta = (f_flat @ self.w_out + self.b_out).reshape_as(delta_y)
        err = delta_y - pred_delta
        # Variance résiduelle stationnaire calibrée (sans constante libre)
        self.sigma2_slow = max(float((err * err).mean().item()), 1e-8)
        self.rls = MahalanobisBayesianRLS(self.sigma2_slow)
        return self

    def forward_features(self, obs_prev: Tensor, act_prev: Tensor | None = None) -> list[Tensor]:
        """Calcule les représentations latentes causales `[z^{(1)}, ..., z^{(L)}]`."""
        assert self.x_mean is not None and self.x_std is not None
        x_raw = self._assemble_input(obs_prev, act_prev)
        bsz, seq_len, d_in = int(x_raw.shape[0]), int(x_raw.shape[1]), int(x_raw.shape[2])
        z_cur = ((x_raw.reshape(-1, d_in) - self.x_mean) / self.x_std).reshape(bsz, seq_len, d_in)
        z_layers: list[Tensor] = []
        for blk in self.blocks:
            z_cur = blk.forward(z_cur)
            z_layers.append(z_cur)
        return z_layers

    def predict_sequence(
        self,
        obs_seq: Tensor,
        act_seq: Tensor | None = None,
        use_rls: bool = False,
        return_diagnostics: bool = False,
    ) -> tuple[Tensor, dict[str, float]]:
        """Prédit `obs_seq[:, 1:]` causalement depuis `obs_seq[:, :-1]` (optionnellement avec `R3`)."""
        assert self.w_out is not None and self.b_out is not None and self.rls is not None
        obs_prev = obs_seq[:, :-1, :].to(torch.float64)
        act_prev = None if act_seq is None else act_seq[:, :-1, :].to(torch.float64)
        z_layers = self.forward_features(obs_prev, act_prev)
        feats = torch.cat(z_layers, dim=-1)
        pred_slow = obs_prev + (feats @ self.w_out + self.b_out)
        if not use_rls:
            return pred_slow.to(obs_seq.dtype), {}
        # Clés causales linéaires non déformées : entrée standardisée [obs_t, act_t] + état latent top-d
        assert self.x_mean is not None and self.x_std is not None
        x_raw = self._assemble_input(obs_prev, act_prev)
        x_std = (x_raw - self.x_mean) / self.x_std
        d_key = self.head_dim
        keys = torch.cat([x_std, z_layers[-1][:, :, :d_key]], dim=-1)
        pred_adapt, diag = self.rls.adapt_sequence(
            pred_slow, obs_seq, keys, return_diagnostics=return_diagnostics
        )
        return pred_adapt.to(obs_seq.dtype), diag

    def rollout(
        self,
        obs_prefix: Tensor,
        act_full: Tensor | None,
        horizon: int,
    ) -> Tensor:
        """Prédiction auto-régressive ouverte sur `horizon` pas après `obs_prefix` `(B, T0, d_y)`."""
        assert self.w_out is not None and self.b_out is not None
        cur = obs_prefix.to(torch.float64).clone()
        for _ in range(horizon):
            t_c = int(cur.shape[1])
            a_c = None if act_full is None else act_full[:, :t_c, :].to(torch.float64)
            z_layers = self.forward_features(cur, a_c)
            feats_last = torch.cat([zl[:, -1:, :] for zl in z_layers], dim=-1)
            nxt = cur[:, -1:, :] + (feats_last @ self.w_out + self.b_out)
            cur = torch.cat([cur, nxt], dim=1)
        return cur[:, -horizon:, :].to(obs_prefix.dtype)


def verify_c186_n0_invariants() -> dict[str, float]:
    """Vérifie les invariants `N0` de `PBDR-Cont + Mahalanobis-RLS` (0 BP, 0 fuite, PSD, B7, D4)."""
    torch.manual_seed(42)

    # 1) Géométrie sous-cubique D4 sans constante (S = 27, 64, 125)
    for s_w, exp_d in ((27, 3), (64, 4), (125, 5)):
        n_h, d_h, s_eff, alphas = resolve_subcubic_geometry(s_w)
        assert d_h == exp_d and n_h * d_h == s_eff
        assert float(alphas[0].item()) == 0.0
        assert 0.0 < float(alphas[-1].item()) < 1.0

    # 2) Zéro fuite causale exacte (backbone + RLS)
    bsz, t_len, d_y, d_a = 32, 24, 2, 1
    obs = torch.randn(bsz, t_len, d_y)
    act = torch.randn(bsz, t_len, d_a)
    mdl = PBDRContModel(s_width=27, n_layers=2).fit(obs, act)

    obs_a = obs[:4].clone()
    obs_b = obs_a.clone()
    act_a = act[:4].clone()
    act_b = act_a.clone()
    t_cut = 11
    obs_b[:, t_cut + 1 :] += 7.5
    act_b[:, t_cut + 1 :] -= 4.2

    pred_a, _ = mdl.predict_sequence(obs_a, act_a, use_rls=False)
    pred_b, _ = mdl.predict_sequence(obs_b, act_b, use_rls=False)
    leak_bb = float((pred_a[:, : t_cut + 1] - pred_b[:, : t_cut + 1]).abs().max().item())

    rls_a, diag = mdl.predict_sequence(obs_a, act_a, use_rls=True, return_diagnostics=True)
    rls_b, _ = mdl.predict_sequence(obs_b, act_b, use_rls=True)
    leak_rls = float((rls_a[:, : t_cut + 1] - rls_b[:, : t_cut + 1]).abs().max().item())
    assert leak_bb == 0.0, f"Fuite backbone: {leak_bb}"
    assert leak_rls == 0.0, f"Fuite RLS: {leak_rls}"
    assert diag["max_sym_err"] < 1e-12, f"Symétrie Joseph cassée: {diag['max_sym_err']}"
    assert diag["min_eig"] > 0.0, f"Covariance Joseph non PSD: {diag['min_eig']}"

    # 3) Garantie B7 synthétique + zéro inflation en régime stationnaire
    # Régime nominal : y_{t+1} = 0.8 * y_t + 0.5 * u_t + bruit(0.01) ; rupture à t=20 : pente u_t -> -1.5
    n_b, t_b = 16, 48
    u_seq = torch.randn(n_b, t_b, 1)
    y_nom = torch.zeros(n_b, t_b, 1)
    y_brk = torch.zeros(n_b, t_b, 1)
    for t in range(t_b - 1):
        eps = 0.01 * torch.randn(n_b, 1)
        y_nom[:, t + 1] = 0.8 * y_nom[:, t] + 0.5 * u_seq[:, t] + eps
        slope = 0.5 if t < 20 else -1.5
        y_brk[:, t + 1] = 0.8 * y_brk[:, t] + slope * u_seq[:, t] + eps

    m_b7 = PBDRContModel(s_width=27, n_layers=2).fit(y_nom, u_seq)
    p_slow, _ = m_b7.predict_sequence(y_brk, u_seq, use_rls=False)
    p_rls, d_b7 = m_b7.predict_sequence(y_brk, u_seq, use_rls=True, return_diagnostics=True)
    rmse_slow_b7 = float(torch.sqrt(((p_slow[:, 25:] - y_brk[:, 26:]) ** 2).mean()).item())
    rmse_rls_b7 = float(torch.sqrt(((p_rls[:, 25:] - y_brk[:, 26:]) ** 2).mean()).item())

    p_nom_slow, _ = m_b7.predict_sequence(y_nom, u_seq, use_rls=False)
    p_nom_rls, _ = m_b7.predict_sequence(y_nom, u_seq, use_rls=True)
    rmse_nom_slow = float(torch.sqrt(((p_nom_slow[:, 5:] - y_nom[:, 6:]) ** 2).mean()).item())
    rmse_nom_rls = float(torch.sqrt(((p_nom_rls[:, 5:] - y_nom[:, 6:]) ** 2).mean()).item())

    assert rmse_rls_b7 < 0.25 * rmse_slow_b7, (
        f"RLS n'a pas réparé B7: {rmse_rls_b7} vs {rmse_slow_b7}"
    )
    assert rmse_nom_rls <= rmse_nom_slow * 1.15, (
        f"RLS dégrade le nominal: {rmse_nom_rls} vs {rmse_nom_slow}"
    )

    metrics = {
        "leak_bb": leak_bb,
        "leak_rls": leak_rls,
        "joseph_sym_err": diag["max_sym_err"],
        "joseph_min_eig": diag["min_eig"],
        "nom_slow_rmse": rmse_nom_slow,
        "nom_rls_rmse": rmse_nom_rls,
        "b7_slow_rmse": rmse_slow_b7,
        "b7_rls_rmse": rmse_rls_b7,
        "b7_max_nu": d_b7["max_nu"],
    }
    print(
        f"C186 N0 PBDR-Cont+RLS PASS : leak=({leak_bb:.1e},{leak_rls:.1e}), "
        f"joseph=(sym={diag['max_sym_err']:.1e}, eig_min={diag['min_eig']:.2e}), "
        f"nom=({rmse_nom_slow:.4f}->{rmse_nom_rls:.4f}), "
        f"B7=({rmse_slow_b7:.4f}->{rmse_rls_b7:.4f}, max_nu={d_b7['max_nu']:.1f})"
    )
    return metrics


if __name__ == "__main__":
    verify_c186_n0_invariants()
