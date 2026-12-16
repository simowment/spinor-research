r"""C185 — `MS-SHKDA` (*Multi-Scale Spherical-Harmonic Kernel Delta Attention*).

Primitive homogène sans constantes arbitraires (zéro `conv4`, zéro `head_dim` fixe, zéro `top-k`,
zéro cache `C` câblé, zéro `dropout`, zéro `ratio_loss`, zéro `KN5` externe, zéro tokenizer) issue
de l'arbitrage hostile constructif Tour 49 (`ASSEMBLAGE_ÉMERGENT` prouvé en factoriel 2×2) :

Un seul bouton d'échelle : la largeur $S = k^2$ (et la profondeur $L$), qui fixe automatiquement
$H = d = \sqrt{S}$ (état $\Theta(H D d) = \frac{1}{2} S^2 + \frac{3}{2} S^{3/2} = \Theta(S^2)$,
capacité par tête $D = d + \frac{d(d+1)}{2} = \Theta(S)$, capacité totale $\Theta(S^{3/2})$).

Les 3 lois couplées (identiques sur octets bruts `|V|=256` et physique continue/actions `D4`) :
1. **R1 — Barrière multi-échelles par tête sans constante (zéro glare intra-tête)** :
   $$\alpha_{t,h} = \sigma(z_{t,h})^{1 - \frac{h}{H-1}}, \qquad h = 0, \dots, H-1$$
   $h=0$ reste libre pour les motifs locaux (remplace `conv4`), $h=H-1$ est structurellement
   conservatif ($\alpha \equiv 1$, oubli uniquement par règle Delta sélective `B7`).
2. **R2 — Plongement Harmonique Sphérique Sans Trace $\mathcal{H}_1 \oplus \mathcal{H}_2$ couplé à l'échelle $h$** :
   $$\phi_h(x) = \Big[\sqrt{w_1(h)}\,x,\;\; \sqrt{1 - w_1(h)}\,\sqrt{\frac{d}{d-1}}\big(x_i^2 - \tfrac{1}{d},\; \sqrt{2} x_i x_j\big)_{i<j}\Big] \in \mathbb{R}^D$$
   avec $w_1(h) = \frac{1}{2} - \frac{h}{H-1}\big(\frac{1}{2} - \frac{d}{D-1}\big)$ :
   - $\|\phi_h(x)\|_2 \equiv 1$ exactement sur $\mathbb{S}^{d-1}$, biais de trace nul ;
   - sur $h=0$ : $w_1(0) = \frac{1}{2} \implies K_0(-1) = 0$ (orthogonalité antipodale exacte pour `S_3`) ;
   - sur $h=H-1$ : $w_1(H-1) = \frac{d}{D-1} \implies$ équipartition spectrale exacte ($\kappa = 1,000$).
3. **R3 — `WY` exact sans division par kernel trick ($O(C^3 + C^2 d + C D d)$, 0 coût $O(C^2 D)$)** :
   La matrice de Gram intra-bloc $\Phi_K \Phi_K^\top = K_h(K K^\top)$ et l'attention intra-bloc
   $K_h(Q K^\top)$ sont calculées en dimension $d$, avec produits cumulés sans division $P_{r,j}$
   (exact `< 1e-6` même si $\alpha_t \le 0$).

Vérification `N0` intégrée :
    uv run --project oracle python -u oracle/c185_msshkda.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def resolve_head_geometry(s_width: int, head_dim_override: int | None = None) -> tuple[int, int]:
    """Résout `(n_heads, head_dim)` depuis le seul paramètre `s_width` (`d = H = sqrt(S)` par défaut).

    Garantit qu'aucune constante arbitraire `head_dim` n'est requise quand `s_width` est un carré
    parfait (`64 -> 8×8`, `144 -> 12×12`, `256 -> 16×16`) ; si `s_width` n'est pas un carré parfait
    et aucun override n'est passé, choisit le diviseur le plus proche de `sqrt(s_width)`.
    """
    if head_dim_override is not None:
        assert s_width % head_dim_override == 0, (
            f"s_width={s_width} non divisible par {head_dim_override}"
        )
        return s_width // head_dim_override, head_dim_override
    root = math.isqrt(s_width)
    for d in range(root, 1, -1):
        if s_width % d == 0:
            return s_width // d, d
    return 1, s_width


def spherical_harmonic_dim(head_dim: int) -> int:
    """Dimension exacte `D = d + d(d+1)/2` de la représentation $\\mathcal{H}_1 \\oplus \\mathcal{H}_2$."""
    return head_dim + (head_dim * (head_dim + 1)) // 2


def compute_head_scales(n_heads: int, head_dim: int) -> tuple[Tensor, Tensor]:
    """Calcule `(decay_exps, w1_per_head)` sans aucun hyperparamètre arbitraire.

    - `decay_exps[h] = 1 - h/(H-1)` (1.0 sur `h=0` rapide, 0.0 sur `h=H-1` conservatif $\\alpha\\equiv 1$).
    - `w1[h] = 0.5 - (h/(H-1)) * (0.5 - d/(D-1))` (0.5 antipodal sur `h=0`, `d/(D-1)` isotrope $\\kappa=1$ sur `h=H-1`).
    """
    d_feat = spherical_harmonic_dim(head_dim)
    w1_iso = float(head_dim) / float(max(1, d_feat - 1))
    if n_heads <= 1:
        return torch.tensor([1.0], dtype=torch.float32), torch.tensor([0.5], dtype=torch.float32)
    frac = torch.linspace(0.0, 1.0, n_heads, dtype=torch.float32)
    decay_exps = 1.0 - frac
    w1 = 0.5 - frac * (0.5 - w1_iso)
    return decay_exps, w1


def spherical_harmonic_lift(
    x: Tensor,
    w1: Tensor,
    triu_i: Tensor,
    triu_j: Tensor,
) -> Tensor:
    """Plongement exact normé $\\phi_h(x) \\in \\mathbb{R}^D$ sans biais de trace (`||phi_h(x)||_2 == 1`).

    Entrée `x` de forme `[..., H, ..., d]` (avec axe tête `H` en dim `1`, `x` normé L2 sur dim `-1`).
    """
    d = x.shape[-1]
    inv_d = 1.0 / float(d)
    scale2 = math.sqrt(float(d) / float(max(1, d - 1)))
    sqrt2 = math.sqrt(2.0)

    # Composante harmonique degré-1 : sqrt(w1) * x
    sw1 = torch.sqrt(w1.clamp(min=0.0, max=1.0)).to(dtype=x.dtype, device=x.device)
    sw2 = torch.sqrt((1.0 - w1).clamp(min=0.0, max=1.0)).to(dtype=x.dtype, device=x.device)
    view_shape = [1] * x.ndim
    view_shape[1] = x.shape[1]
    sw1_v = sw1.view(*view_shape)
    sw2_v = sw2.view(*view_shape)

    # Composante harmonique degré-2 sans trace : scale2 * [x_i^2 - 1/d, sqrt(2) * x_i * x_j (i<j)]
    diag_part = (x * x - inv_d) * scale2
    off_part = (x[..., triu_i] * x[..., triu_j]) * (scale2 * sqrt2)
    phi1 = sw1_v * x
    phi2_diag = sw2_v * diag_part
    phi2_off = sw2_v * off_part
    return torch.cat([phi1, phi2_diag, phi2_off], dim=-1)


def spherical_harmonic_kernel(sim: Tensor, w1: Tensor, head_dim: int) -> Tensor:
    """Évalue le noyau exact $K_h(c) = w_1(h) c + (1 - w_1(h)) \\frac{c^2 - 1/d}{1 - 1/d}$ en $O(1)$."""
    inv_d = 1.0 / float(head_dim)
    denom = 1.0 - inv_d
    view_shape = [1] * sim.ndim
    view_shape[1] = sim.shape[1]
    w1_v = w1.to(dtype=sim.dtype, device=sim.device).view(*view_shape)
    k2 = (sim * sim - inv_d) / denom
    return w1_v * sim + (1.0 - w1_v) * k2


def _division_free_decay_matrix(alpha_c: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Calcule `(P_mat, P_from0, P_chunk)` sans division ni logarithme (`O(C^2)` scalaire).

    Garantit une exactitude `< 1e-6` y compris pour `alpha_t <= 0` ou `alpha_t == 0`.
    Entrée `alpha_c`: `[B, H, N, C]`.
    Sorties :
      - `P_mat[..., r, j] = prod_{s=j+1..r} alpha_s` pour `r >= j`, `0` pour `r < j` (`[B, H, N, C, C]`)
      - `P_from0[..., r]  = prod_{s=0..r} alpha_s` (`[B, H, N, C]`)
      - `P_chunk[...]     = prod_{s=0..C-1} alpha_s` (`[B, H, N]`)
    """
    bsz, n_h, n_chunks, c_sz = alpha_c.shape
    dev = alpha_c.device
    a = alpha_c.float()
    zeros = torch.zeros((bsz, n_h, n_chunks, c_sz), device=dev, dtype=torch.float32)
    ones = torch.ones((bsz, n_h, n_chunks, 1), device=dev, dtype=torch.float32)

    # Récurrence fonctionnelle pure (zéro mutation in-place -> backward autograd exact !)
    p_from0_list: list[Tensor] = [a[..., 0]]
    row_prev = torch.cat([ones, zeros[..., 1:]], dim=-1)  # [B, H, N, C] : [1, 0, ..., 0]
    p_rows: list[Tensor] = [row_prev]
    for r in range(1, c_sz):
        ar = a[..., r]
        p_from0_list.append(p_from0_list[-1] * ar)
        # row_r[j] = row_{r-1}[j] * ar pour j < r, 1 pour j == r, 0 pour j > r
        left = row_prev[..., :r] * ar.unsqueeze(-1)
        if r + 1 < c_sz:
            row_r = torch.cat([left, ones, zeros[..., r + 1 :]], dim=-1)
        else:
            row_r = torch.cat([left, ones], dim=-1)
        p_rows.append(row_r)
        row_prev = row_r

    p_mat = torch.stack(p_rows, dim=-2)  # [B, H, N, C, C]
    p_from0 = torch.stack(p_from0_list, dim=-1)  # [B, H, N, C]
    p_chunk = p_from0[..., -1]
    return p_mat, p_from0, p_chunk


def msshkda_chunkwise_exact(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
    w1: Tensor,
    triu_i: Tensor,
    triu_j: Tensor,
    chunk_size: int = 32,
    s_init: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Noyau `WY` exact sans division avec kernel trick $O(C^3 + C^2 d + C D d)$ (zéro $O(C^2 D)$).

    Algébriquement identique à la récurrence exacte :
        M_t = alpha_t * M_{t-1} * (I - beta_t * phi_h(k_t) phi_h(k_t)^T) + beta_t * v_t phi_h(k_t)^T
        y_t = M_t * phi_h(q_t)
    où l'état `M_t` est stocké sous forme `[B, H, D, d]` (`y_t = phi_h(q_t)^T M_t`).
    """
    bsz, n_h, t_len, d_k = k.shape
    d_v = v.shape[-1]
    d_feat = spherical_harmonic_dim(d_k)
    pad = (chunk_size - (t_len % chunk_size)) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        alpha = F.pad(alpha, (0, pad), value=1.0)
        beta = F.pad(beta, (0, pad), value=0.0)

    t_pad = q.shape[2]
    n_chunks = t_pad // chunk_size

    q_c = q.float().view(bsz, n_h, n_chunks, chunk_size, d_k)
    k_c = k.float().view(bsz, n_h, n_chunks, chunk_size, d_k)
    v_c = v.float().view(bsz, n_h, n_chunks, chunk_size, d_v)
    a_c = alpha.float().view(bsz, n_h, n_chunks, chunk_size)
    b_c = beta.float().view(bsz, n_h, n_chunks, chunk_size)

    p_mat, p_from0, p_chunk = _division_free_decay_matrix(a_c)

    # Gram intra-bloc calculé en dimension d (ZERO coût O(C^2 D) !)
    kk_sim = torch.matmul(k_c, k_c.transpose(-1, -2))  # [B, H, N, C, C]
    qk_sim = torch.matmul(q_c, k_c.transpose(-1, -2))  # [B, H, N, C, C]
    kk_kern = spherical_harmonic_kernel(kk_sim, w1, d_k)
    qk_kern = spherical_harmonic_kernel(qk_sim, w1, d_k)

    tril_strict = torch.tril(
        torch.ones((chunk_size, chunk_size), device=k.device, dtype=torch.bool), diagonal=-1
    )
    eye_c = torch.eye(chunk_size, device=k.device, dtype=torch.float32)
    # L_{r,j} = delta_{r,j} + 1_{r>j} * beta_r * P_{r,j} * K_h(k_r, k_j)
    l_mat = eye_c + (b_c.unsqueeze(-1) * p_mat * kk_kern) * tril_strict
    # Inverse L^{-1} en parallèle sur tous les blocs en O(N C^3) (indépendant de D !)
    eye_exp = eye_c.view(1, 1, 1, chunk_size, chunk_size).expand_as(l_mat)
    l_inv = torch.linalg.solve_triangular(l_mat, eye_exp, upper=False, unitriangular=True)

    # Attention intra-bloc : A_intra_{r,j} = 1_{r>=j} * P_{r,j} * K_h(q_r, k_j)
    a_intra = p_mat * qk_kern  # p_mat est déjà nul pour r < j !

    # Plongement explicite phi_h(K) et phi_h(Q) matérialisé uniquement pour les produits avec M [D, d]
    phi_k = spherical_harmonic_lift(k_c, w1, triu_i, triu_j)  # [B, H, N, C, D]
    phi_q = spherical_harmonic_lift(q_c, w1, triu_i, triu_j)  # [B, H, N, C, D]
    bv_c = b_c.unsqueeze(-1) * v_c  # [B, H, N, C, d_v]

    # Décroissance de fin de bloc : P_to_end[j] = P[C-1, j]
    p_to_end = p_mat[..., -1, :]  # [B, H, N, C]

    state = (
        torch.zeros((bsz, n_h, d_feat, d_v), device=k.device, dtype=torch.float32)
        if s_init is None
        else s_init.float().clone()
    )

    out_chunks: list[Tensor] = []
    for c in range(n_chunks):
        pk_c = phi_k[:, :, c]  # [B, H, C, D]
        pq_c = phi_q[:, :, c]  # [B, H, C, D]
        li_c = l_inv[:, :, c]  # [B, H, C, C]
        pf0_c = p_from0[:, :, c]  # [B, H, C]
        bc_c = b_c[:, :, c]  # [B, H, C]

        # RHS = beta_r * (v_r - P_from0[r] * (phi_k_r^T M_{-1}))  -> [B, H, C, d_v] (O(C D d_v)!)
        k_state = torch.matmul(pk_c, state)  # [B, H, C, d_v]
        rhs = bv_c[:, :, c] - (bc_c * pf0_c).unsqueeze(-1) * k_state
        # u = L^{-1} RHS  -> [B, H, C, d_v] (O(C^2 d_v), ZERO O(C^2 D) !)
        u_c = torch.matmul(li_c, rhs)

        # Sortie : y_r = P_from0[r] * (phi_q_r^T M_{-1}) + sum_{j<=r} A_intra_{r,j} u_j
        q_state = torch.matmul(pq_c, state)  # [B, H, C, d_v]
        y_c = pf0_c.unsqueeze(-1) * q_state + torch.matmul(a_intra[:, :, c], u_c)
        out_chunks.append(y_c)

        # Mise à jour inter-bloc exacte : M_end = P_chunk * M_{-1} + sum_j P_to_end[j] * phi_k_j u_j^T
        u_dec = p_to_end[:, :, c].unsqueeze(-1) * u_c  # [B, H, C, d_v]
        state = p_chunk[:, :, c].unsqueeze(-1).unsqueeze(-1) * state + torch.matmul(
            pk_c.transpose(-1, -2), u_dec
        )

    out_full = torch.cat(out_chunks, dim=2)[:, :, :t_len, :]
    return out_full.to(q.dtype), state.to(q.dtype)


def msshkda_recurrent_exact(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
    w1: Tensor,
    triu_i: Tensor,
    triu_j: Tensor,
    s_init: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Référence récurrente pas-à-pas exacte pour vérification `N0` de l'équivalence `WY`."""
    bsz, n_h, t_len, d_k = k.shape
    d_v = v.shape[-1]
    d_feat = spherical_harmonic_dim(d_k)
    phi_k = spherical_harmonic_lift(k.float(), w1, triu_i, triu_j)  # [B, H, T, D]
    phi_q = spherical_harmonic_lift(q.float(), w1, triu_i, triu_j)  # [B, H, T, D]
    state = (
        torch.zeros((bsz, n_h, d_feat, d_v), device=k.device, dtype=torch.float32)
        if s_init is None
        else s_init.float().clone()
    )
    outs: list[Tensor] = []
    for t in range(t_len):
        pk = phi_k[:, :, t, :]  # [B, H, D]
        pq = phi_q[:, :, t, :]  # [B, H, D]
        vt = v[:, :, t, :].float()  # [B, H, d_v]
        at = alpha[:, :, t].float().unsqueeze(-1).unsqueeze(-1)
        bt = beta[:, :, t].float().unsqueeze(-1)
        s_dec = at * state
        pred = torch.einsum("bhij,bhi->bhj", s_dec, pk)
        err = vt - pred
        state = s_dec + torch.einsum("bhi,bhj->bhij", pk, bt * err)
        outs.append(torch.einsum("bhij,bhi->bhj", state, pq))
    return torch.stack(outs, dim=2).to(q.dtype), state.to(q.dtype)


class MSSHKDALayer(nn.Module):
    """Couche homogène `MS-SHKDA` : zéro `conv4`, zéro constante arbitraire, `WY` exact."""

    def __init__(
        self,
        s_width: int,
        head_dim_override: int | None = None,
        chunk_size: int = 32,
        use_multiscale: bool = True,
        use_spherical: bool = True,
        use_delta: bool = True,
        signed_alpha: bool = False,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_heads, self.head_dim = resolve_head_geometry(s_width, head_dim_override)
        self.proj_dim = self.n_heads * self.head_dim
        self.chunk_size = chunk_size
        self.use_multiscale = use_multiscale
        self.use_spherical = use_spherical
        self.use_delta = use_delta
        self.signed_alpha = signed_alpha

        decay_exps, w1_heads = compute_head_scales(self.n_heads, self.head_dim)
        if not use_multiscale:
            decay_exps = torch.ones_like(decay_exps)
            w1_heads = torch.full_like(w1_heads, 0.5)
        self.decay_exps: Tensor
        self.w1_heads: Tensor
        self.triu_i: Tensor
        self.triu_j: Tensor
        self.register_buffer("decay_exps", decay_exps)
        self.register_buffer("w1_heads", w1_heads)

        triu_idx = torch.triu_indices(self.head_dim, self.head_dim, offset=1)
        self.register_buffer("triu_i", triu_idx[0])
        self.register_buffer("triu_j", triu_idx[1])

        self.ln1 = nn.LayerNorm(s_width)
        self.q_proj = nn.Linear(s_width, self.proj_dim, bias=False)
        self.k_proj = nn.Linear(s_width, self.proj_dim, bias=False)
        self.v_proj = nn.Linear(s_width, self.proj_dim, bias=False)
        self.alpha_proj = nn.Linear(s_width, self.n_heads)
        self.beta_proj = nn.Linear(s_width, self.n_heads)
        if signed_alpha:
            self.sign_proj: nn.Linear | None = nn.Linear(s_width, self.n_heads)
            nn.init.constant_(
                self.sign_proj.bias, 2.0
            )  # démarre positif (+0.96), libre de basculer
        else:
            self.sign_proj = None
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, 0.0)

        self.o_proj = nn.Linear(self.proj_dim, s_width, bias=False)
        self.ln2 = nn.LayerNorm(s_width)
        ff_dim = 2 * s_width
        self.w_gate = nn.Linear(s_width, ff_dim, bias=False)
        self.w_up = nn.Linear(s_width, ff_dim, bias=False)
        self.w_down = nn.Linear(ff_dim, s_width, bias=False)

    def forward(
        self,
        x: Tensor,
        state: Tensor | None = None,
        chunk_size: int | None = None,
        use_recurrent: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Passe complète retournant `(x_out, new_state)`."""
        bsz, t_len, _ = x.shape
        h_in = self.ln1(x)
        q = F.normalize(
            self.q_proj(h_in).view(bsz, t_len, self.n_heads, self.head_dim), dim=-1
        ).transpose(1, 2)
        k = F.normalize(
            self.k_proj(h_in).view(bsz, t_len, self.n_heads, self.head_dim), dim=-1
        ).transpose(1, 2)
        v = self.v_proj(h_in).view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Barrière multi-échelles sans constante : alpha_{t,h} = exp(-exp_h * softplus(-z_{t,h}))
        z_a = self.alpha_proj(h_in).transpose(1, 2)  # [B, H, T]
        exps = self.decay_exps.to(dtype=z_a.dtype, device=z_a.device).view(1, self.n_heads, 1)
        alpha = torch.exp(-exps * F.softplus(-z_a))
        if self.sign_proj is not None:
            s_a = torch.tanh(self.sign_proj(h_in).transpose(1, 2))
            alpha = alpha * s_a
        beta = 2.0 * torch.sigmoid(self.beta_proj(h_in).transpose(1, 2))

        c_sz = self.chunk_size if chunk_size is None else chunk_size
        if not self.use_spherical:
            # Ablation linéaire pure (GDN exact dans le même code, w1=1.0 via dégradation degré-1)
            from oracle.c71_d1_arch_state_tracking import gated_deltanet_chunkwise_exact

            y_h, new_state = gated_deltanet_chunkwise_exact(
                q, k, v, alpha.clamp(min=1e-5), beta, chunk_size=c_sz, s_init=state
            )
        elif not self.use_delta:
            # Ablation additive pure (Sympow / SH sans règle Delta)
            y_h, new_state = self._additive_spherical(q, k, v, alpha, beta, state=state)
        elif use_recurrent:
            y_h, new_state = msshkda_recurrent_exact(
                q, k, v, alpha, beta, self.w1_heads, self.triu_i, self.triu_j, s_init=state
            )
        else:
            y_h, new_state = msshkda_chunkwise_exact(
                q,
                k,
                v,
                alpha,
                beta,
                self.w1_heads,
                self.triu_i,
                self.triu_j,
                chunk_size=c_sz,
                s_init=state,
            )

        y = y_h.transpose(1, 2).reshape(bsz, t_len, self.proj_dim)
        x_mid = x + self.o_proj(y)
        h2 = self.ln2(x_mid)
        x_out = x_mid + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x_out, new_state

    def _additive_spherical(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        alpha: Tensor,
        beta: Tensor,
        state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Ablation sans règle Delta : `M_t = alpha_t M_{t-1} + beta_t phi_h(k_t) v_t^T`."""
        bsz, n_h, t_len, d_k = k.shape
        d_v = v.shape[-1]
        d_feat = spherical_harmonic_dim(d_k)
        phi_k = spherical_harmonic_lift(k.float(), self.w1_heads, self.triu_i, self.triu_j)
        phi_q = spherical_harmonic_lift(q.float(), self.w1_heads, self.triu_i, self.triu_j)
        st = (
            torch.zeros((bsz, n_h, d_feat, d_v), device=k.device, dtype=torch.float32)
            if state is None
            else state.float().clone()
        )
        outs: list[Tensor] = []
        for t in range(t_len):
            at = alpha[:, :, t].float().unsqueeze(-1).unsqueeze(-1)
            bt = beta[:, :, t].float().unsqueeze(-1)
            st = at * st + torch.einsum(
                "bhi,bhj->bhij", phi_k[:, :, t, :], bt * v[:, :, t, :].float()
            )
            outs.append(torch.einsum("bhij,bhi->bhj", st, phi_q[:, :, t, :]))
        return torch.stack(outs, dim=2).to(q.dtype), st.to(q.dtype)


class MSSHKDAModel(nn.Module):
    """Modèle homogène `MS-SHKDA` sans constante arbitraire (octets bruts & physique `D4`)."""

    def __init__(
        self,
        s_width: int,
        obs_dim: int,
        d_act: int = 0,
        obs_kind: str = "discrete",
        n_layers: int = 2,
        head_dim_override: int | None = None,
        chunk_size: int = 32,
        use_multiscale: bool = True,
        use_spherical: bool = True,
        use_delta: bool = True,
        signed_alpha: bool = False,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.obs_dim = obs_dim
        self.d_act = d_act
        self.obs_kind = obs_kind
        self.n_layers = n_layers

        if obs_kind == "discrete":
            self.emb = nn.Embedding(obs_dim + 1, s_width)
            nn.init.normal_(self.emb.weight, std=0.02)
            self.act_proj = nn.Linear(max(d_act, 1), s_width) if d_act > 0 else None
            self.head_bias = nn.Parameter(torch.zeros(obs_dim))
        else:
            self.in_proj = nn.Linear(obs_dim + d_act, s_width)
            self.cont_mu = nn.Linear(s_width, obs_dim)
            self.cont_logstd = nn.Linear(s_width, obs_dim)
            nn.init.zeros_(self.cont_logstd.weight)
            nn.init.constant_(self.cont_logstd.bias, -1.5)

        self.layers = nn.ModuleList(
            [
                MSSHKDALayer(
                    s_width,
                    head_dim_override=head_dim_override,
                    chunk_size=chunk_size,
                    use_multiscale=use_multiscale,
                    use_spherical=use_spherical,
                    use_delta=use_delta,
                    signed_alpha=signed_alpha,
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(s_width)

    def forward(
        self,
        prev_obs: Tensor,
        act_seq: Tensor | None = None,
        states: list[Tensor | None] | None = None,
        chunk_size: int | None = None,
        use_recurrent: bool = False,
    ) -> tuple[Tensor, list[Tensor]]:
        """Passe complète retournant `(logits_ou_mu, new_states)`."""
        if self.obs_kind == "discrete":
            h = self.emb(prev_obs)
            if self.act_proj is not None and act_seq is not None:
                h = h + self.act_proj(act_seq)
        else:
            x_in = (
                torch.cat([prev_obs, act_seq], dim=-1)
                if (self.d_act > 0 and act_seq is not None)
                else prev_obs
            )
            h = self.in_proj(x_in)

        new_states: list[Tensor] = []
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, MSSHKDALayer)
            st_in = None if states is None else states[idx]
            h, st_out = layer(h, state=st_in, chunk_size=chunk_size, use_recurrent=use_recurrent)
            new_states.append(st_out)

        hf = self.ln_f(h)
        if self.obs_kind == "discrete":
            return F.linear(hf, self.emb.weight[: self.obs_dim], self.head_bias), new_states
        return prev_obs + self.cont_mu(hf), new_states

    def seq_loss(self, obs_seq: Tensor, act_seq: Tensor | None = None) -> Tensor:
        """Perte NLL exacte (entropie croisée en discret, gaussienne hétéroscédastique en continu)."""
        if self.obs_kind == "discrete":
            bos = torch.full(
                (obs_seq.shape[0], 1), self.obs_dim, device=obs_seq.device, dtype=torch.long
            )
            prev = torch.cat([bos, obs_seq[:, :-1]], dim=1)
            logits, _ = self.forward(prev, act_seq=act_seq)
            return F.cross_entropy(logits.reshape(-1, self.obs_dim), obs_seq.reshape(-1))

        prev_c, tgt_c = obs_seq[:, :-1, :], obs_seq[:, 1:, :]
        act_c = None if act_seq is None else act_seq[:, :-1, :]
        x_in = (
            torch.cat([prev_c, act_c], dim=-1) if (self.d_act > 0 and act_c is not None) else prev_c
        )
        h = self.in_proj(x_in)
        for layer in self.layers:
            assert isinstance(layer, MSSHKDALayer)
            h, _ = layer(h)
        hf = self.ln_f(h)
        mu = prev_c + self.cont_mu(hf)
        ls = self.cont_logstd(hf).clamp(min=-4.0, max=2.0)
        loss_c: Tensor = (0.5 * ((tgt_c - mu) ** 2 * torch.exp(-2.0 * ls) + 2.0 * ls)).mean()
        return loss_c


def verify_c185_n0_invariants() -> dict[str, float]:
    """Vérifie les invariants algébriques, spectraux, causaux et capacité/B7 de `MS-SHKDA`."""
    torch.manual_seed(42)

    # 1) Norme unitaire, noyau exact, antipode h=0 et isotropie spectrale h=H-1
    n_h, d = 16, 16
    _, w1 = compute_head_scales(n_h, d)
    triu = torch.triu_indices(d, d, offset=1)
    x = F.normalize(torch.randn(1, n_h, 20000, d), dim=-1)
    y = F.normalize(torch.randn(1, n_h, 20000, d), dim=-1)
    px = spherical_harmonic_lift(x, w1, triu[0], triu[1])
    py = spherical_harmonic_lift(y, w1, triu[0], triu[1])
    norm_err = float((px.norm(dim=-1) - 1.0).abs().max())
    sim = (x * y).sum(dim=-1)
    ip_exact = (px * py).sum(dim=-1)
    ip_kern = spherical_harmonic_kernel(sim, w1, d)
    kern_err = float((ip_exact - ip_kern).abs().max())
    # Antipode sur h=0 : K_0(-1) == 0 exactement
    anti_h0 = float(spherical_harmonic_kernel(torch.full((1, n_h, 1), -1.0), w1, d)[0, 0, 0].abs())
    # Isotropie spectrale sur h=H-1 (cov sans la composante nulle de trace) :
    p_iso = px[0, -1]  # [2000, D]
    cov = (p_iso.T @ p_iso) / p_iso.shape[0]
    eigs = torch.linalg.eigvalsh(cov)
    # 1 valeur propre exactement nulle (somme des diag sans trace = 0), les D-1 autres égales à 1/(D-1)
    nz_eigs = eigs[1:]
    kappa_iso = float(nz_eigs.max() / nz_eigs.min())
    assert norm_err < 1e-5, f"Norm err: {norm_err}"
    assert kern_err < 1e-5, f"Kernel trick err: {kern_err}"
    assert anti_h0 < 1e-6, f"Antipode h=0 err: {anti_h0}"
    assert kappa_iso < 2.0, f"Isotropy kappa too large: {kappa_iso}"

    # 2) Équivalence WY exact sans division vs récurrent (incluant alpha signé et zéros exacts !)
    q = F.normalize(torch.randn(2, 4, 24, 8), dim=-1)
    k = F.normalize(torch.randn(2, 4, 24, 8), dim=-1)
    v = torch.randn(2, 4, 24, 8)
    alpha = torch.empty(2, 4, 24).uniform_(-0.95, 0.95)
    alpha[:, :, 7] = 0.0
    alpha[:, :, 15] = 1.0
    beta = torch.empty(2, 4, 24).uniform_(0.0, 1.95)
    _, w1_4 = compute_head_scales(4, 8)
    t8 = torch.triu_indices(8, 8, offset=1)
    y_wy, s_wy = msshkda_chunkwise_exact(q, k, v, alpha, beta, w1_4, t8[0], t8[1], chunk_size=8)
    y_rc, s_rc = msshkda_recurrent_exact(q, k, v, alpha, beta, w1_4, t8[0], t8[1])
    wy_y_err = float((y_wy - y_rc).abs().max())
    wy_s_err = float((s_wy - s_rc).abs().max())
    assert wy_y_err < 1e-5 and wy_s_err < 1e-5, f"WY err: {wy_y_err}, {wy_s_err}"

    # 3) Zéro fuite causale exacte (discret & continu, loi sans constante d = H = sqrt(S))
    mdl_d = MSSHKDAModel(s_width=64, obs_dim=256, n_layers=2, chunk_size=8)
    mdl_d.eval()
    prev_d = torch.randint(0, 256, (2, 16))
    prev_d[:, 0] = 256
    with torch.no_grad():
        base_d, _ = mdl_d(prev_d)
        pert_d = prev_d.clone()
        pert_d[:, 9] = (pert_d[:, 9] + 55) % 256
        out_p, _ = mdl_d(pert_d)
        leak_d = float((out_p[:, :9] - base_d[:, :9]).abs().max())
    assert leak_d == 0.0, f"Discrete leak: {leak_d}"

    mdl_c = MSSHKDAModel(
        s_width=64, obs_dim=4, d_act=2, obs_kind="continuous", n_layers=2, chunk_size=8
    )
    xc = torch.randn(1, 16, 4, requires_grad=True)
    ac = torch.randn(1, 16, 2)
    mu_c, _ = mdl_c(xc, act_seq=ac)
    g_c = torch.autograd.grad(mu_c[0, 6].sum(), xc)[0]
    leak_c = float(g_c[0, 7:].abs().max())
    assert leak_c == 0.0, f"Continuous leak: {leak_c}"

    # 4) Capacité 1-passe & révision sélective B7 sur la tête conservative (d=16, N=64 clés + 5 mutations)
    d_cap = 16
    _, w1_cap = compute_head_scales(16, d_cap)
    t16 = torch.triu_indices(d_cap, d_cap, offset=1)
    w_cons = w1_cap[-1:].clone()
    keys = F.normalize(torch.randn(1, 1, 64, d_cap), dim=-1)
    vals = F.normalize(torch.randn(1, 1, 64, d_cap), dim=-1)
    mut_vals = F.normalize(torch.randn(1, 1, 5, d_cap), dim=-1)
    k_seq = torch.cat([keys, keys[:, :, :5]], dim=2)
    v_seq = torch.cat([vals, mut_vals], dim=2)
    a_seq = torch.ones(1, 1, 69)
    b_seq = torch.ones(1, 1, 69)
    _, st_cap = msshkda_chunkwise_exact(
        k_seq, k_seq, v_seq, a_seq, b_seq, w_cons, t16[0], t16[1], chunk_size=32
    )
    phi_all = spherical_harmonic_lift(keys, w_cons, t16[0], t16[1])
    rec = torch.matmul(phi_all, st_cap)  # [1, 1, 64, 16]
    intact_cos = float(F.cosine_similarity(rec[0, 0, 5:], vals[0, 0, 5:], dim=-1).mean())
    mut_cos = float(F.cosine_similarity(rec[0, 0, :5], mut_vals[0, 0], dim=-1).mean())
    assert intact_cos > 0.80 and mut_cos > 0.95, f"Cap/B7 failed: {intact_cos}, {mut_cos}"

    metrics = {
        "norm_err": norm_err,
        "kern_err": kern_err,
        "anti_h0": anti_h0,
        "kappa_iso_mc": kappa_iso,
        "wy_y_err": wy_y_err,
        "wy_s_err": wy_s_err,
        "leak_disc": leak_d,
        "leak_cont": leak_c,
        "cap64_intact_cos": intact_cos,
        "cap64_b7_mut_cos": mut_cos,
    }
    print(
        f"C185 N0 MS-SHKDA PASS : norm={norm_err:.1e}, kern={kern_err:.1e}, anti_h0={anti_h0:.1e}, "
        f"kappa_mc={kappa_iso:.2f}, WY=({wy_y_err:.1e},{wy_s_err:.1e}), leak=({leak_d:.1e},{leak_c:.1e}), "
        f"N64(intact={intact_cos:.3f}, B7_mut={mut_cos:.3f})"
    )
    return metrics


if __name__ == "__main__":
    verify_c185_n0_invariants()
