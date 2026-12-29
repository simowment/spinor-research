r"""Cœur mathématique `Meta-Klein-GDN v3` (« Macro-First / Zero-Token-Reasoning »).

Implémente strictement la spécification verrouillée dans
`reviews/macro_first_v3_neon_audit.md` (§1–§2) :
  - Constantes sans dimension uniques : `R_MAX_V3 = 4`, `K_EXPLORE_V3 = 4`.
  - Primitives géodésiques `C^inf` partout (y compris `theta = 0` et antipode) :
    `exp_sphere_cinf`, `log_sphere_cinf`, `geodesic_rotation_q`,
    `vmf_log_c_ratio_analytic`.
  - `SphericalOperatorBank` : opérateurs rotationnels $SO(d_s)^H$ alignés sur
    l'espace `Macro` pré-génération, porte bayésienne vMF indépendante contre le
    nul isotrope, admission MDL stricte et inférence riemannienne de cible $b_i$.
  - `MultiHorizonJEPAHead` : InfoNCE-vMF multi-horizon $\Delta \in \{1, 2, 4\}$
    par blocs contigus $N_{\text{blk}} = \min(\text{block\_size}, M_{\text{real}})$.
  - `NaturalSGDFisherConsolidator` : SGD Naturel exact dans la métrique de
    Fisher-Rao auto-amortie $P = \operatorname{diag}(1 / (\hat{F}_i + \bar{F}))$
    avec projection orthogonale sur le réservoir vérifié $\mathcal{R}$ et backtracking.
  - `eval_lowbit_quantization_probe` : sonde iso-traitement `W4A8 / W4A16 / W4 / W3`
    avec restauration garantie des paramètres.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Strictement 2 constantes sans dimension nouvelles
R_MAX_V3: int = 4
K_EXPLORE_V3: int = 4

_LN2: float = math.log(2.0)


def _work_dtype(t: Tensor) -> torch.dtype:
    """Préserve `float64` pour les preuves `N0` exactes et utilise `float32` sinon."""
    return torch.float64 if t.dtype == torch.float64 else torch.float32


# ============================================================================
# 1. Primitives sphériques C^inf & fonctions vMF pure PyTorch
# ============================================================================
def exp_sphere_cinf(base: Tensor, v: Tensor) -> Tensor:
    r"""Exponentielle géodésique lisse $C^\infty$ sur $S^{d_s-1}$ (zéro singularité en $0$ et antipode)."""
    wd = _work_dtype(base)
    s = F.normalize(base.to(wd), p=2.0, dim=-1, eps=1e-12)
    vf = v.to(wd)
    v_tan = vf - (vf * s).sum(dim=-1, keepdim=True) * s
    theta_sq = (v_tan * v_tan).sum(dim=-1, keepdim=True)

    small = theta_sq < 1e-6
    theta_safe = torch.sqrt(torch.where(small, torch.ones_like(theta_sq), theta_sq))
    cos_taylor = 1.0 - 0.5 * theta_sq + (theta_sq * theta_sq) / 24.0
    sinc_taylor = 1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0
    cos_exact = torch.cos(theta_safe)
    sinc_exact = torch.sin(theta_safe) / theta_safe

    cos_t = torch.where(small, cos_taylor, cos_exact)
    sinc_t = torch.where(small, sinc_taylor, sinc_exact)
    out = cos_t * s + sinc_t * v_tan
    return F.normalize(out, p=2.0, dim=-1, eps=1e-12)


def log_sphere_cinf(base: Tensor, target: Tensor) -> Tensor:
    """Logarithme géodésique lisse sur $S^{d_s-1}$ avec garde antipodale et branche Taylor."""
    wd = _work_dtype(base)
    s = F.normalize(base.to(wd), p=2.0, dim=-1, eps=1e-12)
    t = F.normalize(target.to(wd), p=2.0, dim=-1, eps=1e-12)
    c = (s * t).sum(dim=-1, keepdim=True)
    u_tan = t - c * s
    one_minus_c = 1.0 - c

    small = one_minus_c < 1e-6
    anti = c <= -1.0 + 1e-4
    mid = (~small) & (~anti)

    eps_pos = one_minus_c.clamp_min(0.0)
    scale_small = 1.0 + eps_pos / 3.0 + (2.0 / 15.0) * (eps_pos * eps_pos)
    v_small = u_tan * scale_small

    c_mid_safe = torch.where(mid, c, torch.zeros_like(c))
    theta_mid = torch.acos(c_mid_safe)
    sin_mid = torch.sin(theta_mid).clamp_min(1e-8)
    v_mid = u_tan * (theta_mid / sin_mid)

    # Garde antipodale : direction tangente orthogonale déterministe si u_tan ~ 0
    u_norm_sq = (u_tan * u_tan).sum(dim=-1, keepdim=True)
    u_has_dir = u_norm_sq > 1e-12
    min_idx = torch.argmin(s.abs(), dim=-1)
    e_canon = F.one_hot(min_idx, num_classes=int(s.shape[-1])).to(wd)
    e_tan = e_canon - (e_canon * s).sum(dim=-1, keepdim=True) * s
    e_dir = F.normalize(e_tan, p=2.0, dim=-1, eps=1e-12)
    u_tan_safe = torch.where(u_has_dir, u_tan, e_dir)
    u_dir = F.normalize(u_tan_safe, p=2.0, dim=-1, eps=1e-12)
    u_norm_safe = torch.sqrt(torch.where(u_has_dir, u_norm_sq, torch.ones_like(u_norm_sq)))
    theta_anti = torch.where(
        u_has_dir,
        torch.atan2(u_norm_safe, c),
        torch.full_like(c, math.pi),
    )
    v_anti = u_dir * theta_anti

    return torch.where(small, v_small, torch.where(anti, v_anti, v_mid))


def geodesic_rotation_q(a: Tensor, b: Tensor, x: Tensor) -> Tensor:
    """Rotation géodésique minimale $Q_{a \\to b}(x) \\in SO(d_s)^H$ en $O(D)$ (Éq. §2.2)."""
    wd = _work_dtype(x)
    a_u = F.normalize(a.to(device=x.device, dtype=wd), p=2.0, dim=-1, eps=1e-12)
    b_u = F.normalize(b.to(device=x.device, dtype=wd), p=2.0, dim=-1, eps=1e-12)
    x_w = x.to(wd)

    c_ab = (a_u * b_u).sum(dim=-1, keepdim=True)
    not_anti = c_ab > -1.0 + 1e-4
    denom_safe = torch.where(not_anti, 1.0 + c_ab, torch.ones_like(c_ab))

    a_plus_b = a_u + b_u
    ax = (a_u * x_w).sum(dim=-1, keepdim=True)
    abx = (a_plus_b * x_w).sum(dim=-1, keepdim=True)

    q_rot = x_w - (abx / denom_safe) * a_plus_b + 2.0 * ax * b_u
    q_anti = x_w - 2.0 * ax * a_u
    return torch.where(not_anti, q_rot, q_anti)


def vmf_log_c_ratio_analytic(d_s: int, kappa: Tensor) -> Tensor:
    """Calcule $\\ln(C_{d_s}(\\kappa) / C_{d_s}(0))$ analytique en pure PyTorch ($C^\\infty$)."""
    if d_s < 2:
        raise ValueError(f"d_s doit être >= 2 (reçu {d_s})")
    wd = _work_dtype(kappa)
    nu = 0.5 * float(d_s - 1)
    k = kappa.to(wd)
    s = torch.sqrt(nu * nu + k * k)
    return -(s - nu - nu * torch.log((nu + s) / (2.0 * nu)))


def _bessel_ratio_a_d_torch(d_s: int, kappa: Tensor) -> Tensor:
    """Calcule $A_{d_s}(\\kappa) = I_{d_s/2}(\\kappa) / I_{d_s/2 - 1}(\\kappa)$ en float64."""
    nu = 0.5 * float(d_s) - 1.0
    k = kappa.to(torch.float64).clamp_min(1e-12)

    k_small = k.clamp_max(150.0)
    tail = torch.zeros_like(k_small)
    for m in range(220, 0, -1):
        tail = 1.0 / (2.0 * (nu + float(m)) / k_small + tail)

    # Développement asymptotique de Debye pour kappa > 150
    nu_eff = max(nu, 1e-6)
    z0 = k / nu_eff
    z1 = k / (nu_eff + 1.0)
    sq0 = torch.sqrt(1.0 + z0 * z0)
    sq1 = torch.sqrt(1.0 + z1 * z1)
    eta0 = sq0 + torch.log(z0 / (1.0 + sq0))
    eta1 = sq1 + torch.log(z1 / (1.0 + sq1))
    t0 = 1.0 / sq0
    t1 = 1.0 / sq1
    u1_0 = (3.0 * t0 - 5.0 * t0 * t0 * t0) / 24.0
    u1_1 = (3.0 * t1 - 5.0 * t1 * t1 * t1) / 24.0
    log_i0 = (
        nu_eff * eta0
        - 0.5 * torch.log(2.0 * math.pi * nu_eff * sq0)
        + torch.log((1.0 + u1_0 / nu_eff).clamp_min(1e-12))
    )
    log_i1 = (
        (nu_eff + 1.0) * eta1
        - 0.5 * torch.log(2.0 * math.pi * (nu_eff + 1.0) * sq1)
        + torch.log((1.0 + u1_1 / (nu_eff + 1.0)).clamp_min(1e-12))
    )
    ratio_large = torch.exp(log_i1 - log_i0).clamp(0.0, 1.0)
    return torch.where(k <= 150.0, tail, ratio_large)


# ============================================================================
# 2. Banque d'opérateurs sphériques (`SphericalOperatorBank`)
# ============================================================================
@dataclass
class OperatorEntry:
    """Opérateur compositionnel admis par critère MDL sur $(S^{d_s-1})^H$."""

    a_bar: Tensor  # [H, d_s]
    b_bar: Tensor  # [H, d_s]
    kappa: Tensor  # [H]
    count: int
    mdl_gain: float


class SphericalOperatorBank:
    """Banque d'opérateurs rotationnels $SO(d_s)^H$ activée par facteur de Bayes vMF."""

    def __init__(
        self,
        n_heads: int | None = None,
        head_dim: int | None = None,
    ) -> None:
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.entries: list[OperatorEntry] = []
        self._cache_key: tuple[torch.device, torch.dtype, int] | None = None
        self._cache_val: tuple[Tensor, Tensor, Tensor] | None = None

    def _stacked_tensors(
        self, device: torch.device, dtype: torch.dtype
    ) -> tuple[Tensor, Tensor, Tensor]:
        key = (device, dtype, len(self.entries))
        if self._cache_key != key or self._cache_val is None:
            self._cache_val = (
                torch.stack([e.a_bar.to(device=device, dtype=dtype) for e in self.entries], dim=0),
                torch.stack([e.b_bar.to(device=device, dtype=dtype) for e in self.entries], dim=0),
                torch.stack([e.kappa.to(device=device, dtype=dtype) for e in self.entries], dim=0),
            )
            self._cache_key = key
        return self._cache_val

    def _validate_u(self, u: Tensor) -> tuple[int, int]:
        if u.ndim < 2:
            raise ValueError(
                f"u doit avoir au moins 2 dimensions [..., H, d_s] (reçu {tuple(u.shape)})"
            )
        h, d_s = int(u.shape[-2]), int(u.shape[-1])
        if self.n_heads is not None and h != self.n_heads:
            raise ValueError(f"n_heads attendu={self.n_heads}, reçu={h}")
        if self.head_dim is not None and d_s != self.head_dim:
            raise ValueError(f"head_dim attendu={self.head_dim}, reçu={d_s}")
        return h, d_s

    def gate_scores(self, u: Tensor) -> Tensor:
        """Calcule les portes indépendantes $g_c(u) \\in (0, 1)$ de forme `[..., C]`."""
        _, d_s = self._validate_u(u)
        c_cnt = len(self.entries)
        wd = _work_dtype(u)
        lead = u.shape[:-2]
        if c_cnt == 0:
            return torch.empty((*lead, 0), device=u.device, dtype=wd)

        u_f = F.normalize(u.to(wd), p=2.0, dim=-1, eps=1e-12)
        a_bars, _, kappas = self._stacked_tensors(u.device, wd)  # [C, H, d_s], [C, H]
        log_c = vmf_log_c_ratio_analytic(d_s, kappas)  # [C, H]

        dots = torch.einsum("...hd,chd->...ch", u_f, a_bars)  # [..., C, H]
        ell = (kappas * dots + log_c).mean(dim=-1) - math.log(1.0 + float(c_cnt))
        return torch.sigmoid(ell)

    def apply(self, u: Tensor, *, top_k: int = K_EXPLORE_V3) -> Tensor:
        """Applique séquentiellement par $g_c(u_{\\text{base}})$ décroissant les top-`top_k` opérateurs."""
        h, d_s = self._validate_u(u)
        c_cnt = len(self.entries)
        k_use = min(int(top_k), c_cnt)
        if k_use <= 0:
            return u
        wd = _work_dtype(u)
        lead = u.shape[:-2]
        u_cur = u.to(wd).reshape(-1, h, d_s)  # [N, H, d_s]
        g_flat = self.gate_scores(u).reshape(-1, c_cnt)  # [N, C]
        a_bars, b_bars, _ = self._stacked_tensors(u.device, wd)  # [C, H, d_s]
        top_g, top_idx = torch.topk(g_flat, k=k_use, dim=-1, largest=True, sorted=True)  # [N, K]
        for j in range(k_use):
            idx_j = top_idx[:, j]  # [N]
            g_j = top_g[:, j].view(-1, 1, 1)  # [N, 1, 1]
            u_rot = geodesic_rotation_q(a_bars[idx_j], b_bars[idx_j], u_cur)
            u_cur = exp_sphere_cinf(u_cur, g_j * log_sphere_cinf(u_cur, u_rot))
        res = u_cur.reshape(*lead, h, d_s)
        return res.to(u.dtype if u.dtype in (torch.float32, torch.float64) else wd)

    def top_operator_images(self, u: Tensor, k_max: int) -> list[Tensor]:
        """Retourne jusqu'à `k_max` images $Q_{\\bar{a}_c \\to \\bar{b}_c}(u)$ les plus actives."""
        self._validate_u(u)
        if not self.entries or k_max <= 0:
            return []
        g_all = self.gate_scores(u)
        if g_all.ndim > 1:
            g_rank = g_all.mean(dim=tuple(range(g_all.ndim - 1)))
        else:
            g_rank = g_all
        k_use = min(int(k_max), len(self.entries))
        _, top_idx = torch.topk(g_rank, k=k_use, largest=True, sorted=True)
        a_bars, b_bars, _ = self._stacked_tensors(u.device, _work_dtype(u))
        return [geodesic_rotation_q(a_bars[idx], b_bars[idx], u) for idx in top_idx.tolist()]

    def admit_verified_episodes(
        self,
        a_list: Sequence[Tensor],
        b_list: Sequence[Tensor],
        delta_f_list: Sequence[float],
        *,
        eval_op_delta_f: Callable[[Tensor, Tensor, list[int]], float] | None = None,
    ) -> int:
        """Regroupe les épisodes vérifiés par alignement sphérique et admet selon le critère MDL."""
        if not (len(a_list) == len(b_list) == len(delta_f_list)):
            raise ValueError("a_list, b_list et delta_f_list doivent avoir la même longueur")
        if not a_list:
            return 0

        def _to_hd(t: Tensor) -> Tensor:
            tf = t.detach().to(torch.float64)
            if tf.ndim == 3 and int(tf.shape[0]) == 1:
                tf = tf[0]
            if tf.ndim != 2:
                raise ValueError(f"Forme [H, d_s] attendue (reçu {tuple(t.shape)})")
            return F.normalize(tf, p=2.0, dim=-1, eps=1e-12)

        ref_dtype = (
            a_list[0].dtype if a_list[0].dtype in (torch.float32, torch.float64) else torch.float32
        )
        ref_device = a_list[0].device

        clusters: list[dict[str, object]] = []
        for ep_idx, (a_raw, b_raw, df_val) in enumerate(
            zip(a_list, b_list, delta_f_list, strict=True)
        ):
            a_i = _to_hd(a_raw)
            b_i = _to_hd(b_raw)
            self._validate_u(a_i)
            matched_c: dict[str, object] | None = None
            best_align = 0.0
            for cl in clusters:
                a_bar_c = cl["a_bar"]
                b_bar_c = cl["b_bar"]
                assert isinstance(a_bar_c, Tensor) and isinstance(b_bar_c, Tensor)
                sim_a = float((a_i * a_bar_c).sum(dim=-1).mean().item())
                if sim_a <= 0.0:
                    continue
                q_ai = geodesic_rotation_q(a_bar_c, b_bar_c, a_i)
                sim_rot = float((q_ai * b_i).sum(dim=-1).mean().item())
                sim_raw = float((a_i * b_i).sum(dim=-1).mean().item())
                if sim_rot > sim_raw and sim_a > best_align:
                    best_align = sim_a
                    matched_c = cl

            if matched_c is None:
                clusters.append(
                    {
                        "a_sum": a_i.clone(),
                        "b_sum": b_i.clone(),
                        "a_bar": a_i.clone(),
                        "b_bar": b_i.clone(),
                        "count": 1,
                        "sum_df": float(df_val),
                        "indices": [ep_idx],
                    }
                )
            else:
                a_sum_prev = matched_c["a_sum"]
                b_sum_prev = matched_c["b_sum"]
                cnt_prev = matched_c["count"]
                df_prev = matched_c["sum_df"]
                idx_prev = matched_c["indices"]
                assert (
                    isinstance(a_sum_prev, Tensor)
                    and isinstance(b_sum_prev, Tensor)
                    and isinstance(cnt_prev, int)
                    and isinstance(df_prev, float)
                    and isinstance(idx_prev, list)
                )
                a_sum_new = a_sum_prev + a_i
                b_sum_new = b_sum_prev + b_i
                matched_c["a_sum"] = a_sum_new
                matched_c["b_sum"] = b_sum_new
                matched_c["a_bar"] = F.normalize(a_sum_new, p=2.0, dim=-1, eps=1e-12)
                matched_c["b_bar"] = F.normalize(b_sum_new, p=2.0, dim=-1, eps=1e-12)
                matched_c["count"] = cnt_prev + 1
                matched_c["sum_df"] = df_prev + float(df_val)
                idx_prev.append(ep_idx)

        admitted = 0
        for cl in clusters:
            a_sum_c = cl["a_sum"]
            a_bar_c = cl["a_bar"]
            b_bar_c = cl["b_bar"]
            cnt_c = cl["count"]
            sum_df = cl["sum_df"]
            cluster_indices = cl["indices"]
            assert (
                isinstance(a_sum_c, Tensor)
                and isinstance(a_bar_c, Tensor)
                and isinstance(b_bar_c, Tensor)
                and isinstance(cnt_c, int)
                and isinstance(sum_df, float)
                and isinstance(cluster_indices, list)
            )
            a_bar_out = a_bar_c.to(device=ref_device, dtype=ref_dtype)
            b_bar_out = b_bar_c.to(device=ref_device, dtype=ref_dtype)
            if eval_op_delta_f is not None:
                sum_df = float(eval_op_delta_f(a_bar_out, b_bar_out, cluster_indices))
            d_s = int(a_bar_c.shape[-1])
            r_bar = (a_sum_c.norm(p=2.0, dim=-1) / float(cnt_c + 1)).clamp(1e-6, 1.0 - 1e-4)
            kappa_c = r_bar * (float(d_s) - r_bar * r_bar) / (1.0 - r_bar * r_bar)
            a_d = _bessel_ratio_a_d_torch(d_s, kappa_c)
            dot_ab = (b_bar_c * a_bar_c).sum(dim=-1).clamp(-1.0, 1.0)
            kl_vmf = float((kappa_c * a_d * (1.0 - dot_ab)).mean().item())
            mdl_cost = math.log(1.0 + float(len(self.entries))) + kl_vmf
            if sum_df > mdl_cost:
                self.entries.append(
                    OperatorEntry(
                        a_bar=a_bar_out,
                        b_bar=b_bar_out,
                        kappa=kappa_c.to(device=ref_device, dtype=ref_dtype),
                        count=cnt_c,
                        mdl_gain=sum_df - mdl_cost,
                    )
                )
                self._cache_key = None
                admitted += 1
        return admitted

    def infer_b_riemannian(
        self,
        loss_fn: Callable[[Tensor], Tensor],
        a_init: Tensor,
        *,
        n_steps: int = R_MAX_V3,
    ) -> Tensor:
        """Optimise uniquement $b \\in \\mathcal{M}$ par pas riemanniens `1 / sqrt(d_s)` via `exp_sphere_cinf`."""
        _, d_s = self._validate_u(a_init)
        wd = _work_dtype(a_init)
        a_ref = F.normalize(a_init.detach().to(wd), p=2.0, dim=-1, eps=1e-12)
        step_size = 1.0 / math.sqrt(float(d_s))
        prior_w = math.sqrt(float(d_s))

        def _objective(b_cand: Tensor) -> Tensor:
            prior = prior_w * (1.0 - (b_cand * a_ref).sum(dim=-1)).mean()
            return loss_fn(b_cand) + prior

        b_cur = a_ref.clone()
        with torch.no_grad():
            best_loss = float(_objective(b_cur).item())
        b_best = b_cur.clone()

        for _ in range(max(0, int(n_steps))):
            b_var = b_cur.detach().requires_grad_(True)
            obj = _objective(b_var)
            (grad_b,) = torch.autograd.grad(obj, b_var)
            grad_tan = grad_b - (grad_b * b_var.detach()).sum(dim=-1, keepdim=True) * b_var.detach()
            v_step = -step_size * grad_tan
            v_norm = v_step.norm(p=2.0, dim=-1, keepdim=True)
            max_step = 0.5 * math.pi
            scale = torch.where(
                v_norm > max_step, max_step / v_norm.clamp_min(1e-12), torch.ones_like(v_norm)
            )
            b_next = exp_sphere_cinf(b_cur, v_step * scale).detach()
            with torch.no_grad():
                cand_loss = float(_objective(b_next).item())
            if cand_loss <= best_loss:
                best_loss = cand_loss
                b_best = b_next.clone()
            b_cur = b_next

        return b_best.to(a_init.dtype if a_init.dtype in (torch.float32, torch.float64) else wd)


# ============================================================================
# 3. Tête JEPA Multi-Horizon Zero-Overhead (`MultiHorizonJEPAHead`)
# ============================================================================
class MultiHorizonJEPAHead(nn.Module):
    """Prédicteur JEPA sphérique multi-horizon $\\Delta \\in \\{1, 2, 4\\}$ en InfoNCE-vMF par blocs."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        horizons: tuple[int, ...] = (1, 2, 4),
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} non divisible par n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_sphere = self.d_model // self.n_heads
        self.horizons = tuple(int(h) for h in horizons)
        self.w_pred_h = nn.ModuleList(
            [nn.Linear(self.d_model, self.d_model, bias=False) for _ in self.horizons]
        )
        for lin in self.w_pred_h:
            assert isinstance(lin, nn.Linear)
            nn.init.orthogonal_(lin.weight)

    @torch.compiler.disable  # type: ignore[untyped-decorator]
    def forward_loss(
        self,
        h_macro: Tensor,
        s_enc_target: Tensor,
        batch_idx: Tensor,
        denom_t: Tensor | float,
        *,
        block_size: int = 512,
    ) -> tuple[Tensor, dict[str, float]]:
        """Calcule la perte InfoNCE-vMF multi-horizon sur blocs contigus $N_{\\text{blk}} = \\min(\\text{block\\_size}, M_{\\text{real}})$."""
        h_f = h_macro[0] if h_macro.ndim == 4 else h_macro
        s_t = s_enc_target[0] if s_enc_target.ndim == 4 else s_enc_target
        if h_f.ndim != 3 or s_t.ndim != 3:
            raise ValueError(
                f"Forme [1?, M, H, d_s] attendue, reçu h={tuple(h_macro.shape)}, s={tuple(s_enc_target.shape)}"
            )
        m_real = int(h_f.shape[0])
        h, d_s = self.n_heads, self.d_sphere
        w_terms: list[Tensor] = []
        for lin_w in self.w_pred_h:
            assert isinstance(lin_w, nn.Linear)
            w_terms.append(lin_w.weight.float().sum())
        zero_anchor = (
            torch.stack(w_terms).sum() * 0.0 if w_terms else h_f.new_zeros((), dtype=torch.float32)
        )

        if m_real < 2 or not self.horizons:
            return zero_anchor, {"jepa_loss": 0.0, "jepa_pairs": 0.0}

        s_bar = F.normalize(s_t.detach().float(), p=2.0, dim=-1, eps=1e-6)
        blk_sz = max(1, min(int(block_size), m_real))
        n_blks = (m_real + blk_sz - 1) // blk_sz
        temp = math.sqrt(float(d_s))

        ce_total = zero_anchor
        total_pairs = 0

        for idx, delta in enumerate(self.horizons):
            if delta <= 0 or m_real <= delta:
                continue
            valid = batch_idx[:-delta] == batch_idx[delta:]
            n_pairs_h = int(valid.sum().item())
            if n_pairs_h == 0:
                continue
            total_pairs += n_pairs_h
            src_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            tgt_idx = src_idx + delta
            m_src = h_f.index_select(0, src_idx)

            lin = self.w_pred_h[idx]
            assert isinstance(lin, nn.Linear)
            pred_raw = (
                lin(m_src.reshape(n_pairs_h, self.d_model).to(lin.weight.dtype))
                .float()
                .view(n_pairs_h, h, d_s)
            )
            s_hat = F.normalize(pred_raw, p=2.0, dim=-1, eps=1e-6)

            if m_real <= blk_sz:
                lg = temp * torch.einsum("phd,mhd->hpm", s_hat, s_bar)
                ce_total = ce_total + F.cross_entropy(
                    lg.reshape(h * n_pairs_h, m_real),
                    tgt_idx.unsqueeze(0).expand(h, -1).reshape(-1),
                    reduction="sum",
                )
            else:
                blk_ids = tgt_idx // blk_sz
                for g in range(n_blks):
                    sel = blk_ids == g
                    if not bool(sel.any().item()):
                        continue
                    k0 = g * blk_sz
                    k1 = min(m_real, k0 + blk_sz)
                    s_hat_sel = s_hat[sel]
                    lg = temp * torch.einsum("phd,mhd->hpm", s_hat_sel, s_bar[k0:k1])
                    ce_total = ce_total + F.cross_entropy(
                        lg.reshape(h * int(s_hat_sel.shape[0]), k1 - k0),
                        (tgt_idx[sel] - k0).unsqueeze(0).expand(h, -1).reshape(-1),
                        reduction="sum",
                    )

        if total_pairs == 0:
            return zero_anchor, {"jepa_loss": 0.0, "jepa_pairs": 0.0}

        denom: Tensor | float
        if isinstance(denom_t, Tensor):
            denom = denom_t.to(device=h_f.device, dtype=torch.float32).clamp_min(1.0)
        else:
            denom = float(max(1.0, float(denom_t)))

        loss_jepa = ce_total / (float(len(self.horizons)) * float(h) * denom)
        return loss_jepa, {
            "jepa_loss": float(loss_jepa.detach().item()),
            "jepa_pairs": float(total_pairs),
        }


# ============================================================================
# 4. Consolidateur Fisher-Rao SGD Naturel (`NaturalSGDFisherConsolidator`)
# ============================================================================
class NaturalSGDFisherConsolidator:
    """SGD Naturel exact dans la métrique de Fisher-Rao $P$ avec projection orthogonale et backtracking."""

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 5e-4,
        max_backtracks: int = 6,
    ) -> None:
        self.model = model
        self.lr = float(lr)
        self.max_backtracks = int(max_backtracks)
        self.theta_old: dict[str, Tensor] = {}
        self.fisher_diag: dict[str, Tensor] = {}
        self.precond: dict[str, Tensor] = {}

    def _named_active_params(self) -> list[tuple[str, nn.Parameter]]:
        return [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]

    def _extract_logits(self, x_in: Tensor, *, pad_id: int = 0) -> Tensor:
        if hasattr(self.model, "forward_looped_v3") and bool(
            getattr(getattr(self.model, "cfg", None), "use_looped_macro_v3", False)
        ):
            out_v3 = self.model.forward_looped_v3(  # type: ignore[operator]
                x_in, r_steps=1, non_pad_mask=(x_in != pad_id), adaptive_stop=False
            )
            lg = out_v3["logits"]
            assert isinstance(lg, Tensor)
            return lg
        out = self.model(x_in)
        if isinstance(out, dict):
            lg = out["logits"]
            assert isinstance(lg, Tensor)
            return lg
        if isinstance(out, tuple):
            lg = out[0]
            assert isinstance(lg, Tensor)
            return lg
        assert isinstance(out, Tensor)
        return out

    def snapshot_and_compute_fisher(
        self,
        reservoir_batches: Sequence[tuple[Tensor, Tensor]],
        *,
        pad_id: int = 0,
    ) -> None:
        """Sauvegarde $\\theta_{\\text{old}}$ (sans `deepcopy`) et calcule $P_i = \\bar{F} / (\\hat{F}_i + \\bar{F})$."""
        named_active = self._named_active_params()
        self.theta_old = {n: p.detach().clone() for n, p in named_active}
        fisher_acc = {n: torch.zeros_like(p.detach(), dtype=torch.float32) for n, p in named_active}

        if reservoir_batches and named_active:
            was_training = self.model.training
            self.model.eval()
            n_batches = float(len(reservoir_batches))
            first_p = named_active[0][1]
            dev_type = first_p.device.type
            try:
                for x_raw, y_raw in reservoir_batches:
                    x_b = x_raw.to(first_p.device)
                    y_b = y_raw.to(first_p.device)
                    with torch.amp.autocast(dev_type, torch.bfloat16, enabled=(dev_type == "cuda")):
                        logits = self._extract_logits(x_b, pad_id=pad_id)
                    valid = (y_b != pad_id) & (y_b != -100)
                    if not bool(valid.any().item()):
                        continue
                    targets = torch.where(valid, y_b, torch.full_like(y_b, -100))
                    loss_b = F.cross_entropy(
                        logits.float().reshape(-1, int(logits.shape[-1])),
                        targets.reshape(-1),
                        ignore_index=-100,
                        reduction="mean",
                    )
                    grads = torch.autograd.grad(
                        loss_b, [p for _, p in named_active], allow_unused=True
                    )
                    for (n, _), g in zip(named_active, grads, strict=True):
                        if g is not None:
                            fisher_acc[n] = fisher_acc[n] + g.detach().float().pow(2) / n_batches
            finally:
                self.model.train(was_training)
                self.model.zero_grad(set_to_none=True)

        total_sum = sum(float(f.sum().item()) for f in fisher_acc.values())
        total_cnt = sum(int(f.numel()) for f in fisher_acc.values())
        f_bar = total_sum / float(max(1, total_cnt)) + 1e-8

        self.fisher_diag = fisher_acc
        self.precond = {n: f_bar / (f + f_bar) for n, f in fisher_acc.items()}

    def step_natural_projected(
        self,
        loss_new_fn: Callable[[], Tensor],
        loss_reservoir_fn: Callable[[], Tensor],
        *,
        n_new: int,
    ) -> dict[str, float]:
        """Exécute un pas de SGD Naturel projeté dans la métrique $P$ avec backtracking monotone."""
        named_active = self._named_active_params()
        params = [p for _, p in named_active]
        dev = params[0].device
        was_training = self.model.training

        # 1) Gradient du réservoir g_R en mode déterministe eval()
        self.model.eval()
        try:
            loss_r_before_t = loss_reservoir_fn()
            loss_r_before = float(loss_r_before_t.detach().item())
            grads_r_raw = torch.autograd.grad(loss_r_before_t.float(), params, allow_unused=True)
        finally:
            self.model.train(was_training)

        # 2) Gradient de la nouvelle tâche + terme quadratique Fisher-Rao
        loss_new_base = loss_new_fn().float()
        if self.theta_old and self.fisher_diag:
            inv_2n = 0.5 / float(max(1, n_new))
            quad_pen = loss_new_base.new_zeros((), dtype=torch.float32)
            for n, p in named_active:
                if n in self.theta_old and n in self.fisher_diag:
                    diff = p.float() - self.theta_old[n].to(device=dev, dtype=torch.float32)
                    f_n = self.fisher_diag[n].to(device=dev, dtype=torch.float32)
                    quad_pen = quad_pen + inv_2n * (f_n * diff * diff).sum()
            loss_new_tot = loss_new_base + quad_pen
        else:
            loss_new_tot = loss_new_base

        loss_new_val = float(loss_new_tot.detach().item())
        grads_new_raw = torch.autograd.grad(loss_new_tot, params, allow_unused=True)

        g_r_list = [
            g.detach().float() if g is not None else torch.zeros_like(p, dtype=torch.float32)
            for (_, p), g in zip(named_active, grads_r_raw, strict=True)
        ]
        g_new_list = [
            g.detach().float() if g is not None else torch.zeros_like(p, dtype=torch.float32)
            for (_, p), g in zip(named_active, grads_new_raw, strict=True)
        ]
        p_list = [
            self.precond[n].to(device=dev, dtype=torch.float32)
            if n in self.precond
            else torch.ones_like(p, dtype=torch.float32)
            for n, p in named_active
        ]

        # 3) Projection orthogonale exacte dans la métrique P
        dot_gn_gr_p = 0.0
        norm_gr_p_sq = 0.0
        for p_n, gn, gr in zip(p_list, g_new_list, g_r_list, strict=True):
            dot_gn_gr_p += float((p_n * gn * gr).sum().item())
            norm_gr_p_sq += float((p_n * gr * gr).sum().item())

        proj_coeff = min(0.0, dot_gn_gr_p) / (norm_gr_p_sq + 1e-12)
        g_step_list = [
            gn - proj_coeff * gr + gr for gn, gr in zip(g_new_list, g_r_list, strict=True)
        ]

        # 4) Backtracking halving sur L_R en mode déterministe eval() avec revert strict
        theta_cur = [p.detach().clone() for p in params]
        eta = self.lr
        bt_used = 0
        loss_r_after = loss_r_before
        accepted = False

        self.model.eval()
        try:
            for bt in range(self.max_backtracks + 1):
                with torch.no_grad():
                    for p, p_0, p_n, gs in zip(params, theta_cur, p_list, g_step_list, strict=True):
                        p.copy_((p_0.float() - eta * p_n * gs).to(p.dtype))
                    loss_r_after = float(loss_reservoir_fn().detach().float().item())
                bt_used = bt
                if math.isfinite(loss_r_after) and loss_r_after <= loss_r_before:
                    accepted = True
                    break
                if bt < self.max_backtracks:
                    eta *= 0.5
        finally:
            self.model.train(was_training)

        if not accepted:
            with torch.no_grad():
                for p, p_0 in zip(params, theta_cur, strict=True):
                    p.copy_(p_0)
            eta = 0.0
            loss_r_after = loss_r_before
            dot_gr_delta = 0.0
        else:
            dot_gr_delta = 0.0
            for p, p_0, gr in zip(params, theta_cur, g_r_list, strict=True):
                dot_gr_delta += float((gr * (p.detach().float() - p_0.float())).sum().item())

        self.model.zero_grad(set_to_none=True)
        return {
            "loss_new": loss_new_val,
            "loss_r_before": loss_r_before,
            "loss_r_after": loss_r_after,
            "dot_gr_delta": dot_gr_delta,
            "backtracks": float(bt_used),
            "accepted": 1.0 if accepted else 0.0,
        }


# ============================================================================
# 5. Sonde géométrique bas-bit `W4A8 / W4A16 / W4_per_channel / W3A16`
# ============================================================================
def _quantize_weight_symmetric(w: Tensor, n_bits: int, group_size: int) -> Tensor:
    """Quantification symétrique `INT4`/`INT3` par groupe (`g=64`) ou par canal (`group_size<=0`)."""
    q_max = float((1 << (n_bits - 1)) - 1)
    wf = w.detach().float()
    if wf.ndim < 2 or group_size <= 0:
        max_abs = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = max_abs / q_max
        return (torch.round(wf / scale).clamp(-q_max, q_max) * scale).to(w.dtype)

    out_f, in_f = int(wf.shape[0]), int(wf.shape[1])
    g = min(int(group_size), in_f)
    rem = in_f % g
    pad_c = (g - rem) if rem != 0 else 0
    wf_p = F.pad(wf, (0, pad_c)) if pad_c > 0 else wf
    wf_g = wf_p.view(out_f, -1, g)
    max_abs = wf_g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = max_abs / q_max
    q_g = torch.round(wf_g / scale).clamp(-q_max, q_max) * scale
    return q_g.view(out_f, -1)[:, :in_f].to(w.dtype)


def _quantize_act_a8_per_token(a: Tensor) -> Tensor:
    """Quantification symétrique dynamique `INT8` par token."""
    af = a.detach().float()
    max_abs = af.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = max_abs / 127.0
    return (torch.round(af / scale).clamp(-127.0, 127.0) * scale).to(a.dtype)


def _compute_sqnr_db(orig: Tensor, approx: Tensor) -> float:
    x = orig.detach().float()
    err = x - approx.detach().float()
    sig_pow = float(x.pow(2).sum().item())
    err_pow = float(err.pow(2).sum().item())
    if err_pow <= 1e-20:
        return 120.0
    if sig_pow <= 1e-20:
        return 0.0
    return float(10.0 * math.log10(sig_pow / err_pow))


@torch.inference_mode()
def eval_lowbit_quantization_probe(
    model: nn.Module,
    eval_ids: Tensor,
    *,
    group_size: int = 64,
    include_embeddings: bool = False,
    pad_id: int | None = None,
    r_steps_v3: int = 1,
) -> dict[str, object]:
    """Mesure iso-traitement `W4A8 / W4A16 / W4_per_channel / W3A16` avec restauration exacte."""
    ids = eval_ids.unsqueeze(0) if eval_ids.ndim == 1 else eval_ids
    if int(ids.shape[1]) < 2:
        raise ValueError(f"eval_ids doit contenir >= 2 tokens (reçu {tuple(ids.shape)})")

    first_param = next(model.parameters())
    dev = first_param.device
    ids = ids.to(device=dev, dtype=torch.long)
    x_in, y_tgt = ids[:, :-1], ids[:, 1:]
    ignore_idx = int(pad_id) if pad_id is not None else -100
    n_toks = int((y_tgt != ignore_idx).sum().item())

    # Détection compatible MetaKleinGDNLM & ModdedNanoGPTCore sans import circulaire
    is_meta = (
        hasattr(model, "enc_blocks") and hasattr(model, "macro_blocks") and hasattr(model, "router")
    )

    def _run_model_for_probe() -> tuple[Tensor, Tensor | None]:
        with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            if is_meta and bool(getattr(getattr(model, "cfg", None), "use_looped_macro_v3", False)):
                non_pad = (x_in != pad_id) if pad_id is not None else None
                out_v3 = model.forward_looped_v3(  # type: ignore[operator]
                    x_in, r_steps=r_steps_v3, non_pad_mask=non_pad, adaptive_stop=False
                )
                lg = out_v3["logits"]
                u_sph = out_v3["st_dec_in"]
                assert isinstance(lg, Tensor) and isinstance(u_sph, Tensor)
                return lg.float(), u_sph.float()
            if is_meta:
                st_enc = model._run_enc(model._resolve_init(x_in, None))  # type: ignore[operator]
                lg = model(x_in)
                assert isinstance(lg, Tensor)
                return lg.float(), st_enc.float()
            lg = model(x_in)
            assert isinstance(lg, Tensor)
            return lg.float(), None

    def _is_excluded_linear(name: str) -> bool:
        leaf = name.rsplit(".", 1)[-1]
        return leaf in ("head", "lm_head") or name.startswith("jepa_v3.")

    linear_targets = [
        (n, md)
        for n, md in model.named_modules()
        if isinstance(md, nn.Linear) and not _is_excluded_linear(n)
    ]
    emb_targets = (
        [(n, md) for n, md in model.named_modules() if isinstance(md, nn.Embedding)]
        if include_embeddings
        else []
    )
    orig_lin_params = {n: md.weight for n, md in linear_targets}
    orig_emb_params = {n: md.weight for n, md in emb_targets}
    orig_lin_clones = {n: p.detach().clone() for n, p in orig_lin_params.items()}
    orig_emb_clones = {n: p.detach().clone() for n, p in orig_emb_params.items()}

    was_training = model.training
    model.eval()
    max_crest = 0.0
    max_kurt = 0.0
    mode_results: dict[str, dict[str, object]] = {}

    try:
        # 1) Passe de référence + statistiques de crête / kurtosis des activations linéaires
        stat_hooks: list[torch.utils.hooks.RemovableHandle] = []

        def _stat_hook(_m: nn.Module, args: tuple[Tensor, ...]) -> None:
            nonlocal max_crest, max_kurt
            if not args:
                return
            af = args[0].detach().float()
            if af.numel() == 0:
                return
            rms = float(torch.sqrt(af.pow(2).mean() + 1e-12).item())
            crest = float(af.abs().max().item()) / max(1e-12, rms)
            mu = af.mean()
            diff = af - mu
            var = diff.pow(2).mean() + 1e-12
            kurt_ex = float((diff.pow(4).mean() / (var * var)).item()) - 3.0
            max_crest = max(max_crest, crest)
            max_kurt = max(max_kurt, kurt_ex)

        for _, md in linear_targets:
            stat_hooks.append(md.register_forward_pre_hook(_stat_hook))
        try:
            logits_base, u_base = _run_model_for_probe()
        finally:
            for hk in stat_hooks:
                hk.remove()

        nll_base = float(
            F.cross_entropy(
                logits_base.reshape(-1, int(logits_base.shape[-1])),
                y_tgt.reshape(-1),
                ignore_index=ignore_idx,
                reduction="mean",
            ).item()
        )
        bpb_base = nll_base / _LN2

        # 2) Modes de quantification PTQ
        specs: tuple[tuple[str, int, int, bool], ...] = (
            ("W4A8", 4, int(group_size), True),
            ("W4A16", 4, int(group_size), False),
            ("W4_per_channel", 4, 0, False),
            ("W3A16", 3, int(group_size), False),
        )
        for mode_name, n_bits, g_sz, use_a8 in specs:
            for n, md in linear_targets:
                md.weight = nn.Parameter(
                    _quantize_weight_symmetric(orig_lin_params[n], n_bits, g_sz),
                    requires_grad=False,
                )
            for n, emb_mod in emb_targets:
                emb_mod.weight = nn.Parameter(
                    _quantize_weight_symmetric(orig_emb_params[n], n_bits, g_sz),
                    requires_grad=False,
                )

            a8_hooks: list[torch.utils.hooks.RemovableHandle] = []
            if use_a8:
                for _, md in linear_targets:
                    a8_hooks.append(
                        md.register_forward_pre_hook(lambda _m, a: _quantize_act_a8_per_token(a[0]))
                    )
            try:
                logits_q, u_q = _run_model_for_probe()
            finally:
                for hk in a8_hooks:
                    hk.remove()
                for n, md in linear_targets:
                    md.weight = orig_lin_params[n]
                for n, emb_mod in emb_targets:
                    emb_mod.weight = orig_emb_params[n]

            nll_q = float(
                F.cross_entropy(
                    logits_q.reshape(-1, int(logits_q.shape[-1])),
                    y_tgt.reshape(-1),
                    ignore_index=ignore_idx,
                    reduction="mean",
                ).item()
            )
            bpb_q = nll_q / _LN2
            sqnr_logits = _compute_sqnr_db(logits_base, logits_q)
            geo_dist: float | None = None
            if u_base is not None and u_q is not None and u_base.shape == u_q.shape:
                geo_dist = float((1.0 - (u_base * u_q).sum(dim=-1)).mean().item())

            mode_results[mode_name] = {
                "bpb": round(bpb_q, 6),
                "delta_bpb": round(bpb_q - bpb_base, 6),
                "sqnr_logits_db": round(sqnr_logits, 3),
                "geodesic_distortion_sphere": (
                    round(geo_dist, 6) if geo_dist is not None else None
                ),
            }
    finally:
        for n, md in linear_targets:
            md.weight = orig_lin_params[n]
        for n, emb_mod in emb_targets:
            emb_mod.weight = orig_emb_params[n]
        model.train(was_training)

    max_lin_diff = max(
        (
            float((md.weight.detach() - orig_lin_clones[n]).abs().max().item())
            for n, md in linear_targets
        ),
        default=0.0,
    )
    max_emb_diff = max(
        (
            float((md.weight.detach() - orig_emb_clones[n]).abs().max().item())
            for n, md in emb_targets
        ),
        default=0.0,
    )
    max_restore_diff = max(max_lin_diff, max_emb_diff)
    w4a8 = mode_results["W4A8"]
    return {
        "n_tokens": n_toks,
        "group_size": int(group_size),
        "include_embeddings": bool(include_embeddings),
        "bpb_base": round(bpb_base, 6),
        "delta_bpb": w4a8["delta_bpb"],
        "sqnr_logits_db": w4a8["sqnr_logits_db"],
        "max_crest_factor": round(max_crest, 4),
        "max_excess_kurtosis": round(max_kurt, 4),
        "geodesic_distortion_sphere": w4a8["geodesic_distortion_sphere"],
        "weights_restored_ok": max_restore_diff == 0.0,
        **mode_results,
    }
