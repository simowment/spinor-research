"""Port PyTorch strict de `MP-2S(p=1/4, rms_graft)` et `WSD 1-sqrt(q)` depuis `evaccorp/MarsMV4`.

Reproduit exactement les équations de `src/mp2s_optimizer.h` en FP64 interne pour les
matrices 2D (et en AdamW découplé pour les scalaires/vecteurs), afin de permettre une
vérification `N0` fidèle et une ablation `N1` propre contre `AdamW + cosine`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor, nn


def wsd_1sqrt_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    *,
    warmup_frac: float = 0.05,
    quench_start: float = 0.80,
    min_ratio: float = 0.005,
) -> float:
    """Calcule le schedule WSD : warmup linéaire, plateau constant, trempe `1 - sqrt(q)`."""
    if total_steps < 1:
        raise ValueError(f"total_steps doit être >= 1 (reçu {total_steps})")
    if base_lr < 0.0:
        raise ValueError(f"base_lr doit être >= 0 (reçu {base_lr})")
    if not 0.0 <= warmup_frac < quench_start <= 1.0:
        raise ValueError("Exige 0 <= warmup_frac < quench_start <= 1")
    if not 0.0 <= min_ratio <= 1.0:
        raise ValueError(f"min_ratio hors [0, 1] (reçu {min_ratio})")
    prog = min(1.0, max(0.0, float(step) / float(total_steps)))
    if warmup_frac > 0.0 and prog < warmup_frac:
        return base_lr * (prog / warmup_frac)
    if prog < quench_start:
        return base_lr
    q = min(1.0, max(0.0, (prog - quench_start) / max(1e-6, 1.0 - quench_start)))
    lr_min = base_lr * min_ratio
    return lr_min + (base_lr - lr_min) * (1.0 - math.sqrt(q))


def tight_spec_bound(s_mat: Tensor) -> float:
    """Borne supérieure spectrale continue sans SVD (Eq. 35b de `mp2s_optimizer.h`)."""
    d = int(s_mat.shape[0])
    eye = torch.eye(d, dtype=s_mat.dtype, device=s_mat.device)
    inf_n = float(s_mat.abs().sum(dim=1).max().item())
    frob_b = 1.0 + float(torch.linalg.matrix_norm(s_mat - eye, ord="fro").item())
    tr = max(1e-12, float(torch.trace(s_mat).item()))
    return max(1e-12, min(inf_n, frob_b, tr))


def ns_inv_sqrt_step(a_mat: Tensor, p_mat: Tensor) -> Tensor:
    """Un pas de Newton-Schulz couplé à droite : `P <- 0.5*sqrt(s)*P*(3I - s*P^T A P)`."""
    d = int(a_mat.shape[0])
    s_mat = p_mat.T @ (a_mat @ p_mat)
    alpha = tight_spec_bound(s_mat)
    s_fac = min(1.0, 2.0 / alpha)
    scale = 0.5 * math.sqrt(s_fac)
    eye = torch.eye(d, dtype=a_mat.dtype, device=a_mat.device)
    return scale * (p_mat @ (3.0 * eye - s_fac * s_mat))


def refresh_p4_and_z(
    c_hat: Tensor,
    z_sym: Tensor,
    p4_mat: Tensor,
    iters_z: int,
    iters_p4: int,
) -> tuple[Tensor, Tensor]:
    """Maintient `Z = C_hat^{-1/2}` et `P4 = C_hat^{-1/4} O` (O orthogonal arbitraire)."""
    z_cur = z_sym.clone()
    for _ in range(iters_z):
        z_cur = ns_inv_sqrt_step(c_hat, z_cur)
        z_cur = 0.5 * (z_cur + z_cur.T)
    y_mat = 0.5 * (c_hat @ z_cur + z_cur @ c_hat)
    p4_cur = p4_mat.clone()
    for _ in range(iters_p4):
        p4_cur = ns_inv_sqrt_step(y_mat, p4_cur)
    return z_cur, p4_cur


def compute_exact_q_from_p4(p4_mat: Tensor) -> Tensor:
    """Calcule `Q = (P4 P4^T)^2 = C_hat^{-1}` en annulant la jauge orthogonale `O`."""
    gram = p4_mat @ p4_mat.T
    return gram @ gram


def polar_ns5(m_in: Tensor, eps_ns: float = 1e-7) -> Tensor:
    """Facteur polaire approché via 5 itérations quintiques Newton-Schulz (Keller Jordan)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    fnorm = float(torch.linalg.matrix_norm(m_in, ord="fro").item())
    if fnorm < eps_ns:
        return torch.zeros_like(m_in)
    tall = int(m_in.shape[0]) > int(m_in.shape[1])
    x = (m_in.T if tall else m_in) / (fnorm + eps_ns)
    for _ in range(5):
        gram = x @ x.T
        b_mat = b * gram + c * (gram @ gram)
        x = a * x + b_mat @ x
    return x.T if tall else x


@dataclass
class _Mp2sSlot:
    """État FP64 d'une matrice 2D suivie par `MP-2S(p=1/4, rms_graft)`."""

    name: str
    param: nn.Parameter
    rows: int
    cols: int
    decay: bool
    use_l: bool
    use_r: bool
    m_ema: Tensor
    l_ema: Tensor | None
    r_ema: Tensor | None
    z_l: Tensor | None
    p4_l: Tensor | None
    z_r: Tensor | None
    p4_r: Tensor | None
    lam_l: float = 0.10
    lam_r: float = 0.10
    steps_seen: int = 0


def _make_eye_f64(dim: int, device: torch.device) -> Tensor:
    """Crée une matrice identité FP64 sur `device`."""
    return torch.eye(dim, dtype=torch.float64, device=device)


class MP2SHybridOptimizer:
    """Optimiseur hybride `MP-2S(p=1/4, rms_graft)` (2D) + `AdamW` découplé (1D/scalaires).

    Reproduit fidèlement `cybernetics::Mp2sHybridOptimizer` (`src/mp2s_optimizer.h`) :
    - clipping global L2 sur l'ensemble des gradients avant les deux branches ;
    - EMA Nesterov sans correction de biais sur chaque matrice 2D ;
    - covariances de Kronecker `L_ema`, `R_ema` normalisées par trace à chaque pas ;
    - amortissement linéaire heuristique `lam_MP = clip(sqrt(d / N_eff), lam_min, 0.50)` ;
    - blanchiment `P4_L^T M_nes P4_R`, `polar_ns5`, déblanchiment `P4_L U_pol P4_R^T` ;
    - greffe RMS Frobenius `eta_mat * rms_mult * sqrt(max(m, n)) * (||U_pol||_F / ||U_mp||_F)` ;
    - weight decay découplé `w * (1 - lr * wd)` (basé sur `lr`, pas `eta_mat`).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 1.5e-3,
        weight_decay: float = 0.01,
        mu_mom: float = 0.90,
        beta_cov: float = 0.95,
        lam_min: float = 0.05,
        rms_mult: float = 0.20,
        mat_lr_mult: float = 1.0,
        refresh_every: int = 5,
        max_precond_dim: int = 160,
        clip: float = 1.0,
        use_precond: bool = True,
        no_decay_names: Iterable[str] = (),
    ) -> None:
        if refresh_every < 1:
            raise ValueError(f"refresh_every doit être >= 1 (reçu {refresh_every})")
        self.lr = lr
        self.weight_decay = weight_decay
        self.mu_mom = mu_mom
        self.beta_cov = beta_cov
        self.lam_min = lam_min
        self.rms_mult = rms_mult
        self.mat_lr_mult = mat_lr_mult
        self.refresh_every = refresh_every
        self.max_precond_dim = max_precond_dim
        self.clip = clip
        self.use_precond = use_precond
        self.step_count = 0

        no_decay_set = set(no_decay_names)
        self.mat_slots: list[_Mp2sSlot] = []
        self.scalar_params: list[tuple[nn.Parameter, bool]] = []
        self._adam_m: list[Tensor] = []
        self._adam_v: list[Tensor] = []

        seen: set[int] = set()
        for name, param in model.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            decay = param.ndim >= 2 and name not in no_decay_set
            if param.ndim == 2 and int(param.shape[0]) >= 2 and int(param.shape[1]) >= 2:
                rows, cols = int(param.shape[0]), int(param.shape[1])
                use_l = use_precond and (2 <= rows <= max_precond_dim)
                use_r = use_precond and (2 <= cols <= max_precond_dim)
                dev = param.device
                self.mat_slots.append(
                    _Mp2sSlot(
                        name=name,
                        param=param,
                        rows=rows,
                        cols=cols,
                        decay=decay,
                        use_l=use_l,
                        use_r=use_r,
                        m_ema=torch.zeros((rows, cols), dtype=torch.float64, device=dev),
                        l_ema=_make_eye_f64(rows, dev) if use_l else None,
                        r_ema=_make_eye_f64(cols, dev) if use_r else None,
                        z_l=_make_eye_f64(rows, dev) if use_l else None,
                        p4_l=_make_eye_f64(rows, dev) if use_l else None,
                        z_r=_make_eye_f64(cols, dev) if use_r else None,
                        p4_r=_make_eye_f64(cols, dev) if use_r else None,
                    )
                )
            else:
                self.scalar_params.append((param, decay))
                self._adam_m.append(torch.zeros_like(param, dtype=torch.float32))
                self._adam_v.append(torch.zeros_like(param, dtype=torch.float32))

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Remet à zéro les gradients de tous les paramètres gérés."""
        for slot in self.mat_slots:
            if set_to_none:
                slot.param.grad = None
            elif slot.param.grad is not None:
                slot.param.grad.zero_()
        for param, _ in self.scalar_params:
            if set_to_none:
                param.grad = None
            elif param.grad is not None:
                param.grad.zero_()

    def _refresh_side(
        self,
        c_ema: Tensor,
        z_mat: Tensor,
        p4_mat: Tensor,
        steps_seen: int,
        n_eff: float,
    ) -> tuple[Tensor, Tensor, float]:
        """Met à jour `Z`, `P4` et le facteur d'amortissement `lam_MP` d'un côté."""
        dim = int(c_ema.shape[0])
        tr = float(torch.trace(c_ema).item())
        inv_tr = (float(dim) / tr) if tr > 1e-20 else 1.0
        lam_mp = min(0.50, max(self.lam_min, math.sqrt(float(dim) / max(1.0, n_eff))))
        c_sym = 0.5 * (c_ema + c_ema.T) * inv_tr
        c_hat = (1.0 - lam_mp) * c_sym + lam_mp * _make_eye_f64(dim, c_ema.device)
        iters = 6 if steps_seen <= self.refresh_every else 2
        z_new, p4_new = refresh_p4_and_z(c_hat, z_mat, p4_mat, iters, iters)
        return z_new, p4_new, lam_mp

    def get_exact_q_pair(self, slot_name: str) -> tuple[Tensor | None, Tensor | None]:
        """Retourne `(Q_L, Q_R) = (L_hat^{-1}, R_hat^{-1})` pour le slot demandé."""
        for slot in self.mat_slots:
            if slot.name == slot_name:
                q_l = compute_exact_q_from_p4(slot.p4_l) if slot.p4_l is not None else None
                q_r = compute_exact_q_from_p4(slot.p4_r) if slot.p4_r is not None else None
                return q_l, q_r
        raise KeyError(f"Slot MP-2S inconnu : {slot_name}")

    @torch.no_grad()
    def step(self, lr: float | None = None) -> float:
        """Exécute un pas d'optimisation et retourne la norme L2 globale avant clipping."""
        cur_lr = self.lr if lr is None else lr
        self.step_count += 1

        # 1. Norme globale L2 (FP64) et facteur d'écrêtage identique à mp2s_optimizer.h
        gsq = 0.0
        for param, _ in self.scalar_params:
            if param.grad is not None:
                g = param.grad.detach().double()
                gsq += float((g * g).sum().item())
        for slot in self.mat_slots:
            if slot.param.grad is not None:
                g = slot.param.grad.detach().double()
                gsq += float((g * g).sum().item())
        gnorm = math.sqrt(gsq)
        gscale = (self.clip / (gnorm + 1e-12)) if (self.clip > 0.0 and gnorm > self.clip) else 1.0

        # 2. Branche scalaire / 1D : AdamW découplé (FP32)
        bc1 = 1.0 - (0.9**self.step_count)
        bc2 = 1.0 - (0.999**self.step_count)
        inv_bc1 = 1.0 / max(1e-7, bc1)
        inv_bc2 = 1.0 / max(1e-7, bc2)
        for idx, (param, decay) in enumerate(self.scalar_params):
            if param.grad is None:
                continue
            g_f = (param.grad.detach().double() * gscale).float()
            self._adam_m[idx].mul_(0.9).add_(g_f, alpha=0.1)
            self._adam_v[idx].mul_(0.999).addcmul_(g_f, g_f, value=0.001)
            m_hat = self._adam_m[idx] * inv_bc1
            v_hat = self._adam_v[idx] * inv_bc2
            w_f = param.detach().float()
            if decay:
                w_f = w_f * (1.0 - cur_lr * self.weight_decay)
            w_f = w_f - cur_lr * m_hat / (torch.sqrt(v_hat) + 1e-8)
            param.copy_(w_f.to(param.dtype))

        # 3. Branche matricielle 2D : MP-2S(p=1/4, rms_graft) (FP64)
        eta_mat = cur_lr * self.mat_lr_mult
        do_refresh = self.step_count == 1 or (self.step_count % self.refresh_every == 0)
        one_m_mu = 1.0 - self.mu_mom
        for slot in self.mat_slots:
            if slot.param.grad is None:
                continue
            slot.steps_seen += 1
            m, n = slot.rows, slot.cols
            g_mat = slot.param.grad.detach().double() * gscale
            g_f2 = float((g_mat * g_mat).sum().item())

            # Momentum EMA + Nesterov sans correction de biais
            slot.m_ema = self.mu_mom * slot.m_ema + one_m_mu * g_mat
            m_nes = self.mu_mom * slot.m_ema + one_m_mu * g_mat

            # Covariances de Kronecker normalisées par trace
            if g_f2 > 1e-24:
                inv_g = 1.0 / g_f2
                bc = 0.0 if slot.steps_seen == 1 else self.beta_cov
                one_m_bc = 1.0 - bc
                if slot.use_l and slot.l_ema is not None:
                    slot.l_ema = bc * slot.l_ema + one_m_bc * (
                        (g_mat @ g_mat.T) * (float(m) * inv_g)
                    )
                if slot.use_r and slot.r_ema is not None:
                    slot.r_ema = bc * slot.r_ema + one_m_bc * (
                        (g_mat.T @ g_mat) * (float(n) * inv_g)
                    )

            # Rafraîchissement des facteurs P4_L et P4_R
            if do_refresh:
                n_eff = min(float(slot.steps_seen), 1.0 / max(1e-6, 1.0 - self.beta_cov)) * float(
                    max(m, n)
                )
                if (
                    slot.use_l
                    and slot.l_ema is not None
                    and slot.z_l is not None
                    and slot.p4_l is not None
                ):
                    slot.z_l, slot.p4_l, slot.lam_l = self._refresh_side(
                        slot.l_ema, slot.z_l, slot.p4_l, slot.steps_seen, n_eff
                    )
                if (
                    slot.use_r
                    and slot.r_ema is not None
                    and slot.z_r is not None
                    and slot.p4_r is not None
                ):
                    slot.z_r, slot.p4_r, slot.lam_r = self._refresh_side(
                        slot.r_ema, slot.z_r, slot.p4_r, slot.steps_seen, n_eff
                    )

            # Blanchiment -> facteur polaire NS_5 -> déblanchiment
            m_tilde = m_nes
            if slot.use_l and slot.p4_l is not None:
                m_tilde = slot.p4_l.T @ m_tilde
            if slot.use_r and slot.p4_r is not None:
                m_tilde = m_tilde @ slot.p4_r

            u_pol = polar_ns5(m_tilde)
            pol_fnorm = float(torch.linalg.matrix_norm(u_pol, ord="fro").item())
            if pol_fnorm < 1e-12:
                if slot.decay and self.weight_decay != 0.0:
                    wd_fac = 1.0 - cur_lr * self.weight_decay
                    slot.param.mul_(wd_fac)
                continue

            u_mp = u_pol
            if slot.use_l and slot.p4_l is not None:
                u_mp = slot.p4_l @ u_mp
            if slot.use_r and slot.p4_r is not None:
                u_mp = u_mp @ slot.p4_r.T

            ump_fnorm = float(torch.linalg.matrix_norm(u_mp, ord="fro").item())
            if ump_fnorm < 1e-12:
                if slot.decay and self.weight_decay != 0.0:
                    wd_fac = 1.0 - cur_lr * self.weight_decay
                    slot.param.mul_(wd_fac)
                continue

            # Greffe RMS Frobenius (annule le déséquilibre AM-HM) + weight decay découplé sur lr
            step_scale = (
                eta_mat * self.rms_mult * math.sqrt(float(max(m, n))) * (pol_fnorm / ump_fnorm)
            )
            wd_fac = (1.0 - cur_lr * self.weight_decay) if slot.decay else 1.0
            w_new = slot.param.detach().double() * wd_fac - step_scale * u_mp
            slot.param.copy_(w_new.to(slot.param.dtype))

        return gnorm
