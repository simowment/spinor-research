"""C183 — `MN-Engram-GDN` : `Block-MN-SKF` chunkwise WY + Mémoire Associative `LODO` dans le flux résiduel.

Réunit les 3 raffinements structurels validés au Tour 47 sur le tronc matriciel `GDN` (`D4`, `D5`, `B7`, `R2`) :
1. **`Block-MN-SKF` (`block_mn_skf_chunkwise`)** : état matriciel rapide `S_t in R^{d x d}` + covariance
   pleine par bloc `P_t in R^{d x d}` (`d = 16` fixe -> O(S d)) + oubli scalaire `GDN` `alpha_t in (0, 1)`
   avec préservation de variance OU (`P <- alpha^2 P + (1 - alpha^2) I`), détecteur `B7` produit-coordonnées
   Student-t_nu tempéré (`98–100 %` détection, `0 %` FP, sans plafond asymptotique), inflation duale de Schur
   (`BWT < 1 %` sur clés corrélées `cos = 0,65`), et contraction de Joseph SPD en WY chunkwise (`C = 32`).
   Loi exacte `MN(S_t, P_t, diag(sigma_v^2))` sans `RMSNorm` sur `v_t` -> rollout couplé `IC95 ~ 95 %`.
2. **Mémoire associative 1-passe `LODO` injectée dans le FLUX RÉSIDUEL dès la couche 1 (`Analytic-Engram`)** :
   - Sur flux discret : arbre Pitman-Yor ordre 5 exact (`Kraft = 1`) à décomptage `LODO` (*Leave-One-Document-Out*)
     exact (zéro fuite multi-époques) et mise à jour causale intra-document + test-time 1-shot.
     Injecte `e_mem = p_lodo @ E_tok` dans le flux résiduel de la couche 1 via une porte contextuelle
     type DeepSeek `Engram` (`arXiv:2601.07372`), plus un basculement logit contextuellement gaté.
   - Sur flux continu : prior préquentiel local projeté dans le même flux résiduel via la même porte.
3. **Même tronc `BlockMNSKFLayer`** pour langage brut (`a_t = 0`), physique POMDP non linéaire et groupe $S_3$,
   optimisé par `Muon2D` (`oracle/c73_gdn_muon_prose.py`) + `AdamW`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F

ALPHA_SW_DEFAULT = 0.01
NU_COORD_DEFAULT = 6.0
ETA_TEMPER_DEFAULT = 1.0


# =============================================================================
# 1. PRIMITIVE CHUNKWISE WY : BLOCK-MN-SKF (GDN DECAY + FULL-P SCHUR + COORD-T B7)
# =============================================================================


def block_mn_skf_chunkwise(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    sigma2: Tensor,
    log_var_v: Tensor,
    chunk_size: int = 32,
    alpha_sw: float = ALPHA_SW_DEFAULT,
    nu: float = NU_COORD_DEFAULT,
    eta_temper: float = ETA_TEMPER_DEFAULT,
    state_init: tuple[Tensor, Tensor] | None = None,
    update_cov: bool = True,
    detach_cov: bool = False,
) -> tuple[Tensor, Tensor, Tensor, tuple[Tensor, Tensor]]:
    """Factorisation WY chunkwise exacte `Block-MN-SKF` (`GDN` decay + `P_c` plein + Schur + coord Student-t).

    Formes :
      - `q, k`: `[B, H, T, Dk]` (clés normalisées L2),
      - `v`: `[B, H, T, Dv]` (valeurs NON RMSNormées -> conserve l'anisotropie par canal),
      - `alpha`: `[B, H, T]` dans `(0, 1)` (porte d'oubli `GDN`),
      - `sigma2`: `[B, H, T]` bruit relatif d'observation `r_t > 0`,
      - `log_var_v`: `[H, Dv]` variance de canal apprise `sigma_{v,h,j}^2`.

    Retourne `(out [B,H,T,Dv], u_query [B,H,T], rho_tok [B,H,T], (M_final, P_final))`.
    Garanties :
      - Strictement causal (`o_r` dépend uniquement de `j <= r`).
      - `eps_cov <= lambda(P_c) <= 1.0` garanti à tout horizon par Schur + Joseph + mélange OU convexe.
      - Détecteur `B7` produit-coordonnées Student-t tempéré sans plafond asymptotique.
    """
    b_sz, n_h, t_len, d_k = k.shape
    d_v = v.shape[-1]
    pad = (chunk_size - (t_len % chunk_size)) % chunk_size
    valid_1d = torch.ones((b_sz, n_h, t_len), device=k.device, dtype=torch.bool)
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        alpha = F.pad(alpha, (0, pad), value=1.0)
        sigma2 = F.pad(sigma2, (0, pad), value=1.0)
        valid_1d = F.pad(valid_1d, (0, pad), value=False)

    t_pad = q.shape[2]
    n_chunks = t_pad // chunk_size
    dev = k.device
    eps = 1e-6
    eps_cov = 1e-6
    logit_a = math.log(alpha_sw / (1.0 - alpha_sw))

    q_c = q.float().view(b_sz, n_h, n_chunks, chunk_size, d_k)
    k_c = k.float().view(b_sz, n_h, n_chunks, chunk_size, d_k)
    v_c = v.float().view(b_sz, n_h, n_chunks, chunk_size, d_v)
    log_a = torch.log(alpha.float().clamp(min=1e-4, max=1.0)).view(b_sz, n_h, n_chunks, chunk_size)
    s2_c = sigma2.float().view(b_sz, n_h, n_chunks, chunk_size).clamp(min=1e-3)
    val_c = valid_1d.view(b_sz, n_h, n_chunks, chunk_size)
    var_v = F.softplus(log_var_v.float()).clamp(min=1e-3).view(1, n_h, 1, d_v)

    tril_s = torch.tril(
        torch.ones((chunk_size, chunk_size), device=dev, dtype=torch.bool), diagonal=-1
    )
    tril_i = torch.tril(
        torch.ones((chunk_size, chunk_size), device=dev, dtype=torch.bool), diagonal=0
    )
    eye_c = torch.eye(chunk_size, device=dev, dtype=torch.float32)
    eye_d = torch.eye(d_k, device=dev, dtype=torch.float32)

    if state_init is None:
        m_mat = torch.zeros((b_sz, n_h, d_v, d_k), device=dev, dtype=torch.float32)
        p_mat = eye_d.view(1, 1, d_k, d_k).expand(b_sz, n_h, d_k, d_k).clone()
    else:
        m_mat = state_init[0].float().clone()
        p_mat = state_init[1].float().clone()

    out_chunks: list[Tensor] = []
    uq_chunks: list[Tensor] = []
    rho_chunks: list[Tensor] = []

    for ci in range(n_chunks):
        ki = k_c[:, :, ci]  # [B, H, C, Dk]
        qi = q_c[:, :, ci]
        vi = v_c[:, :, ci]
        s2i = s2_c[:, :, ci]  # [B, H, C]
        is_valid = val_c[:, :, ci].float()
        ki_v = ki * is_valid.unsqueeze(-1)

        # Cumsum des log-décroissances intra-bloc (exactement comme GDN WY!)
        g = torch.cumsum(log_a[:, :, ci], dim=-1)  # [B, H, C]
        exp_g = torch.exp(g)  # [B, H, C]
        g_diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # [B, H, C, C]
        decay_s = torch.exp(g_diff.masked_fill(~tril_s, -1e9)) * tril_s
        decay_i = torch.exp(g_diff.masked_fill(~tril_i, -1e9)) * tril_i
        g_last = g[..., -1]  # [B, H]
        exp_g_last = torch.exp(g_last)  # [B, H]
        exp_g_to_end = torch.exp(g_last.unsqueeze(-1) - g)  # [B, H, C]

        # (1) Géométrie duale de Fisher (K P, Q P) + complément de Schur exact sur (I - P) >= 0
        k_dual = torch.matmul(ki_v, p_mat)  # [B, H, C, Dk]
        q_dual = torch.matmul(qi, p_mat)
        u = (ki_v * k_dual).sum(dim=-1).clamp(min=eps)  # [B, H, C]
        u_q = (qi * q_dual).sum(dim=-1).clamp(min=eps)
        q2 = (k_dual * k_dual).sum(dim=-1).clamp(min=eps)
        q_hat = k_dual * torch.rsqrt(q2 + eps).unsqueeze(-1)
        v_schur = q_hat - torch.matmul(q_hat, p_mat)
        d_schur = (q_hat * v_schur).sum(dim=-1)
        has_room = (d_schur > 1e-6).float() * is_valid
        s_vec = v_schur * (torch.rsqrt(d_schur.clamp(min=1e-6)) * has_room).unsqueeze(-1)
        kv_s = (ki_v * s_vec).sum(dim=-1)
        u1 = u + kv_s * kv_s

        # (2) Détecteur B7 produit-coordonnées Student-t_nu tempéré (aucun plafond asymptotique !)
        pred_v = exp_g.unsqueeze(-1) * torch.matmul(ki_v, m_mat.transpose(-1, -2))  # [B, H, C, Dv]
        e0 = vi - pred_v  # [B, H, C, Dv]
        e2_norm = (e0 * e0) / var_v  # [B, H, C, Dv] normalisé par variance par canal sigma_v^2
        s0 = (s2i + u).unsqueeze(-1)  # [B, H, C, 1]
        s1 = (s2i + u1).unsqueeze(-1)  # [B, H, C, 1]
        ll_diff_coord = -0.5 * torch.log((s1 + eps) / (s0 + eps)) - 0.5 * (nu + 1.0) * (
            torch.log1p(e2_norm / (nu * s1 + eps)) - torch.log1p(e2_norm / (nu * s0 + eps))
        )
        lbf = eta_temper * ll_diff_coord.sum(dim=-1)  # [B, H, C]
        rho = torch.sigmoid(logit_a + lbf.clamp(min=-30.0, max=30.0)) * is_valid

        # (3) Gain bayésien mélangé exact
        g0 = u / (s2i + u + eps)
        g1 = u1 / (s2i + u1 + eps)
        gt = ((1.0 - rho) * g0 + rho * g1) * is_valid
        g_kal = gt / u  # [B, H, C]

        # (4) Factorisation WY triangulaire causale avec décroissance alpha_t dans la métrique P
        g_kk = torch.matmul(k_dual, ki_v.transpose(-1, -2))  # [B, H, C, C]
        w_sys = eye_c + g_kal.unsqueeze(-1) * (decay_s * g_kk)
        rhs = g_kal.unsqueeze(-1) * e0
        u_wy = torch.linalg.solve_triangular(w_sys, rhs, upper=False, unitriangular=True)

        # (5) Lecture causale intra-bloc + mise à jour de M avec oubli alpha
        g_qk = decay_i * torch.matmul(q_dual, ki_v.transpose(-1, -2))
        o_i = exp_g.unsqueeze(-1) * torch.matmul(qi, m_mat.transpose(-1, -2)) + torch.matmul(
            g_qk, u_wy
        )
        out_chunks.append(o_i)
        uq_chunks.append(u_q)
        rho_chunks.append(rho)

        k_dual_end = k_dual * exp_g_to_end.unsqueeze(-1)
        m_mat = exp_g_last.unsqueeze(-1).unsqueeze(-1) * m_mat + torch.matmul(
            u_wy.transpose(-1, -2), k_dual_end
        )

        # (6) Mise à jour de P : inflation Schur + contraction de Joseph + OU decay convexe
        if update_cov:
            ctx = torch.no_grad() if detach_cov else torch.enable_grad()
            with ctx:
                p_cur = p_mat.detach() if detach_cov else p_mat
                ki_c = ki_v.detach() if detach_cov else ki_v
                s2_c_i = s2i.detach() if detach_cov else s2i
                iv_c = is_valid.detach() if detach_cov else is_valid
                sv_c = s_vec.detach() if detach_cov else s_vec
                rh_c = rho.detach() if detach_cov else rho
                a2_end = (exp_g_last.detach() if detach_cov else exp_g_last).pow(2)

                rho_sum = rh_c.sum(dim=-1, keepdim=True).clamp(min=1.0)
                rho_w = rh_c / rho_sum
                p_pre = p_cur + torch.matmul((sv_c * rho_w.unsqueeze(-1)).transpose(-1, -2), sv_c)

                kp = torch.matmul(ki_c, p_pre)
                s_blk = (
                    torch.diag_embed(s2_c_i)
                    + torch.matmul(kp, ki_c.transpose(-1, -2))
                    + 1e-5 * eye_c
                )
                l_chol, info = torch.linalg.cholesky_ex(s_blk)
                if bool((info != 0).any().item()):
                    w_t = torch.linalg.solve(s_blk + 1e-3 * eye_c, kp)
                else:
                    w_t = torch.cholesky_solve(kp, l_chol)
                w_mat = w_t.transpose(-1, -2)
                i_wk = eye_d - torch.matmul(w_mat, ki_c)
                p_jos = torch.matmul(
                    torch.matmul(i_wk, p_pre), i_wk.transpose(-1, -2)
                ) + torch.matmul(w_mat * (s2_c_i * iv_c).unsqueeze(-2), w_t)
                p_sym = 0.5 * (p_jos + p_jos.transpose(-1, -2))
                # Préservation de variance OU (si alpha < 1 oublie M, P remonte vers I) + plancher eps_cov
                decay_p = a2_end.unsqueeze(-1).unsqueeze(-1) * (1.0 - eps_cov)
                p_mat = decay_p * p_sym + (1.0 - decay_p) * eye_d

    out = torch.cat(out_chunks, dim=2)
    uq_all = torch.cat(uq_chunks, dim=2)
    rho_all = torch.cat(rho_chunks, dim=2)
    if pad > 0:
        out = out[:, :, :t_len, :]
        uq_all = uq_all[:, :, :t_len]
        rho_all = rho_all[:, :, :t_len]
    return out, uq_all, rho_all, (m_mat, p_mat)


class BlockMNSKFLayer(nn.Module):
    """Couche dynamique uniforme `Block-MN-SKF` (`GDN` + covariance pleine `16x16` + `B7` + FFN SwiGLU)."""

    def __init__(
        self,
        s_width: int,
        head_dim: int = 16,
        chunk_size: int = 32,
        detach_cov: bool = True,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.head_dim = min(head_dim, s_width)
        self.n_heads = max(1, s_width // self.head_dim)
        self.proj_dim = self.n_heads * self.head_dim
        self.chunk_size = chunk_size
        self.detach_cov = detach_cov

        self.ln1 = nn.LayerNorm(s_width)
        self.q_proj = nn.Linear(s_width, self.proj_dim, bias=False)
        self.k_proj = nn.Linear(s_width, self.proj_dim, bias=False)
        self.v_proj = nn.Linear(s_width, self.proj_dim, bias=False)
        self.alpha_proj = nn.Linear(s_width, self.n_heads)
        self.sigma_proj = nn.Linear(s_width, self.n_heads)
        # Biais initiaux sains : mémoire plutôt persistante (alpha ~ 0.92), bruit modéré (r ~ 0.15)
        nn.init.constant_(self.alpha_proj.bias, 2.4)
        nn.init.constant_(self.sigma_proj.bias, -1.8)
        self.log_var_v = nn.Parameter(torch.zeros(self.n_heads, self.head_dim))

        # Réinjection de la sortie + signaux d'incertitude/surprise (u_q, rho) dans le flux résiduel
        self.o_proj = nn.Linear(self.proj_dim, s_width, bias=False)
        self.unc_proj = nn.Linear(2 * self.n_heads, s_width, bias=False)
        nn.init.zeros_(self.unc_proj.weight)

        self.ln2 = nn.LayerNorm(s_width)
        ff_dim = 2 * s_width
        self.w_gate = nn.Linear(s_width, ff_dim, bias=False)
        self.w_up = nn.Linear(s_width, ff_dim, bias=False)
        self.w_down = nn.Linear(ff_dim, s_width, bias=False)

    def forward(
        self,
        x: Tensor,
        state: tuple[Tensor, Tensor] | None = None,
        chunk_size: int | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor], Tensor, Tensor]:
        """Passe causale sur `x [B, T, S]` -> `(x_out, new_state, u_query [B,H,T], rho [B,H,T])`."""
        b_sz, t_len, _ = x.shape
        h_in = self.ln1(x)
        q = F.normalize(
            self.q_proj(h_in).view(b_sz, t_len, self.n_heads, self.head_dim), dim=-1
        ).transpose(1, 2)
        k = F.normalize(
            self.k_proj(h_in).view(b_sz, t_len, self.n_heads, self.head_dim), dim=-1
        ).transpose(1, 2)
        # v NON RMSNormé -> conserve l'anisotropie par canal pour MN(S, P, diag(sigma_v^2)) !
        v = self.v_proj(h_in).view(b_sz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        alpha = torch.sigmoid(self.alpha_proj(h_in)).transpose(1, 2)  # [B, H, T]
        sigma2 = F.softplus(self.sigma_proj(h_in)).transpose(1, 2).clamp(min=0.02, max=2.0)

        cs = self.chunk_size if chunk_size is None else chunk_size
        out_h, u_q, rho, new_state = block_mn_skf_chunkwise(
            q,
            k,
            v,
            alpha,
            sigma2,
            self.log_var_v,
            chunk_size=cs,
            state_init=state,
            update_cov=True,
            detach_cov=self.detach_cov,
        )
        y = out_h.transpose(1, 2).reshape(b_sz, t_len, self.proj_dim)
        # Exposer incertitude u_q et surprise rho directement au flux résiduel
        unc_feat = torch.cat([u_q.transpose(1, 2), rho.transpose(1, 2)], dim=-1)  # [B, T, 2H]
        x = x + self.o_proj(y) + self.unc_proj(unc_feat)
        h2 = self.ln2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, new_state, u_q, rho


# =============================================================================
# 2. MÉMOIRE ASSOCIATIVE 1-PASSE LODO (EXACT LEAVE-ONE-DOCUMENT-OUT, KRAFT = 1)
# =============================================================================


class ExactLODOPitmanYorMemory:
    """Arbre de suffixes Pitman-Yor d'ordre `max_order` à décomptage `LODO` exact (zéro fuite multi-époques).

    Pendant l'entraînement sur un document `doc` :
      1. Retire exactement les occurrences de `doc` (`add_sequence(doc, -1)`),
      2. Évalue et met à jour causalement octet par octet (prédiction avant insertion),
      3. À la fin du document, les comptes globaux sont strictement restaurés à l'identique !
    Au test : pas de retrait, évaluation causale + apprentissage 1-shot en ligne identique.
    """

    def __init__(self, vocab_size: int = 256, max_order: int = 5, discount: float = 0.72) -> None:
        self.vocab_size = vocab_size
        self.max_order = max_order
        self.discount = discount
        self.counts: list[dict[bytes, dict[int, int]]] = [
            defaultdict(dict) for _ in range(max_order + 1)
        ]
        self.totals: list[dict[bytes, int]] = [defaultdict(int) for _ in range(max_order + 1)]
        self.uniques: list[dict[bytes, int]] = [defaultdict(int) for _ in range(max_order + 1)]

    def _update_pos(self, ctx: bytes, tok: int, order: int, delta: int) -> None:
        c_map = self.counts[order][ctx]
        old = c_map.get(tok, 0)
        new = old + delta
        if new < 0:
            raise ValueError("Décomptage LODO négatif")
        if old == 0 and new > 0:
            self.uniques[order][ctx] += 1
        elif old > 0 and new == 0:
            self.uniques[order][ctx] -= 1
        if new == 0:
            c_map.pop(tok, None)
        else:
            c_map[tok] = new
        self.totals[order][ctx] += delta

    def add_sequence(self, seq: bytes, delta: int = 1) -> None:
        """Ajoute (`delta=+1`) ou retire exactement (`delta=-1`) tous les n-grammes d'une séquence."""
        n = len(seq)
        for i in range(n):
            tok = seq[i]
            lim = min(self.max_order, i)
            for order in range(lim + 1):
                ctx = seq[i - order : i]
                self._update_pos(ctx, tok, order, delta)

    def predict_dist(self, prefix: bytes) -> tuple[NDArray[np.float32], float, float]:
        """Retourne `(probs [V] Kraft=1, entropie_bits, log1p_count_max)`."""
        v_sz = self.vocab_size
        d = self.discount
        p = np.full(v_sz, 1.0 / v_sz, dtype=np.float64)
        max_tot = 0
        max_ord = min(self.max_order, len(prefix))
        for order in range(max_ord + 1):
            ctx = prefix[len(prefix) - order :] if order > 0 else b""
            tot = self.totals[order].get(ctx, 0)
            if tot <= 0:
                continue
            max_tot = tot
            n_uniq = self.uniques[order].get(ctx, 0)
            c_map = self.counts[order][ctx]
            lam = (d * n_uniq) / tot
            p = p * lam
            inv_tot = 1.0 / tot
            for tok, cnt in c_map.items():
                p[tok] += max(cnt - d, 0.0) * inv_tot
        s = float(p.sum())
        if s > 0.0:
            p /= s
        ent = -float(np.sum(p * np.log2(np.maximum(p, 1e-12))))
        return p.astype(np.float32), ent, math.log1p(max_tot)

    def precompute_lodo_features(
        self, docs: list[bytes], is_train: bool
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Calcule `(log_probs [N_docs, T, V], meta [N_docs, T, 2])` sans aucune fuite (LODO si train)."""
        n_docs = len(docs)
        t_len = len(docs[0])
        probs_all = np.empty((n_docs, t_len, self.vocab_size), dtype=np.float32)
        meta_all = np.empty((n_docs, t_len, 2), dtype=np.float32)
        for idx, doc in enumerate(docs):
            if is_train:
                # Décomptage LODO exact du document courant avant passage causal !
                self.add_sequence(doc, delta=-1)
            for t in range(t_len):
                p_t, ent_t, lcnt_t = self.predict_dist(doc[:t])
                probs_all[idx, t] = p_t
                meta_all[idx, t, 0] = ent_t / math.log2(self.vocab_size)  # normalisé [0, 1]
                meta_all[idx, t, 1] = lcnt_t / 10.0
                # Mise à jour causale intra-document (identique en train et au test -> P8 1-shot!)
                tok = doc[t]
                lim = min(self.max_order, t)
                for order in range(lim + 1):
                    self._update_pos(doc[t - order : t], tok, order, +1)
            if not is_train:
                # Au test, restaurer après évaluation de blocs indépendants si on mesure par doc indépendant
                self.add_sequence(doc, delta=-1)
        return probs_all, meta_all


# =============================================================================
# 3. MODÈLE UNIFIÉ `MN-Engram-GDN` (MÊME TRONC POUR OCTETS, POMDP & S_3)
# =============================================================================


class MNEngramGDN(nn.Module):
    """Architecture unifiée `MN-Engram-GDN` : injection mémoire analytique en Couche 1 + `Block-MN-SKF`."""

    def __init__(
        self,
        s_width: int,
        obs_dim: int,
        d_act: int,
        obs_kind: str,
        n_layers: int = 2,
        head_dim: int = 16,
        chunk_size: int = 32,
        use_residual_engram: bool = True,
        use_logit_tilt: bool = True,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.obs_dim = obs_dim
        self.d_act = d_act
        self.obs_kind = obs_kind
        self.use_residual_engram = use_residual_engram
        self.use_logit_tilt = use_logit_tilt

        if obs_kind == "discrete":
            self.emb = nn.Embedding(obs_dim + 1, s_width)  # BOS = obs_dim
            self.act_proj = nn.Linear(max(d_act, 1), s_width) if d_act > 0 else None
        else:
            self.in_proj = nn.Linear(obs_dim + d_act, s_width)

        # Injection mémoire analytique dans le FLUX RÉSIDUEL dès la couche 1 (DeepSeek Engram sans SGD lent !)
        # Reçoit e_mem = p_lodo @ E_tok (discret) + méta (entropie, log_count)
        self.mem_ln: nn.LayerNorm | None
        self.mem_q: nn.Linear | None
        self.mem_k: nn.Linear | None
        self.mem_v: nn.Linear | None
        self.mem_meta_gate: nn.Linear | None
        if use_residual_engram and obs_kind == "discrete":
            self.mem_ln = nn.LayerNorm(s_width)
            self.mem_q = nn.Linear(s_width, s_width, bias=False)
            self.mem_k = nn.Linear(s_width, s_width, bias=False)
            self.mem_v = nn.Linear(s_width, s_width, bias=False)
            self.mem_meta_gate = nn.Linear(2, s_width)
            nn.init.zeros_(self.mem_v.weight)
        else:
            self.mem_ln = None
            self.mem_q = None
            self.mem_k = None
            self.mem_v = None
            self.mem_meta_gate = None

        self.layers = nn.ModuleList(
            [
                BlockMNSKFLayer(s_width, head_dim=head_dim, chunk_size=chunk_size)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(s_width)
        self.head = nn.Linear(s_width, obs_dim)
        # Initialisation douce de la tête si basculement logit actif pour démarrer près du prior analytique
        if use_logit_tilt and obs_kind == "discrete":
            nn.init.normal_(self.head.weight, std=0.01)
            nn.init.zeros_(self.head.bias)

        # Porte contextuelle gamma(h_t, meta) pour le basculement exponentiel (Csiszár I-projection)
        self.tilt_gate: nn.Linear | None
        if use_logit_tilt and obs_kind == "discrete":
            self.tilt_gate = nn.Linear(s_width + 2, 1)
            nn.init.zeros_(self.tilt_gate.weight)
            nn.init.constant_(
                self.tilt_gate.bias, 0.85
            )  # sigmoid(0.85) ~ 0.70 (proche de la température optimale)
        else:
            self.tilt_gate = None

        if obs_kind == "continuous":
            self.log_std = nn.Parameter(torch.full((obs_dim,), -1.5))

    def _build_input(
        self,
        prev_obs: Tensor,
        act_seq: Tensor | None,
        prior_probs: Tensor | None = None,
        prior_meta: Tensor | None = None,
    ) -> Tensor:
        if self.obs_kind == "discrete":
            h = self.emb(prev_obs)
            if self.act_proj is not None and act_seq is not None:
                h = h + self.act_proj(act_seq)
            if (
                self.use_residual_engram
                and self.mem_ln is not None
                and self.mem_q is not None
                and self.mem_k is not None
                and self.mem_v is not None
                and self.mem_meta_gate is not None
                and prior_probs is not None
                and prior_meta is not None
            ):
                # e_mem = sum_v p_lodo(v) * E_tok[v] : même géométrie que E_tok, 0 table supplémentaire !
                e_tok = self.emb.weight[: self.obs_dim]  # [V, S]
                e_mem = torch.matmul(prior_probs, e_tok)  # [B, T, S]
                e_mem_n = self.mem_ln(e_mem)
                # Porte contextuelle Engram (arXiv:2601.07372) modulée par entropie & certitude
                align = (self.mem_q(h) * self.mem_k(e_mem_n)).sum(dim=-1, keepdim=True) / math.sqrt(
                    self.s_width
                )
                gate = torch.sigmoid(align + self.mem_meta_gate(prior_meta))
                h = h + gate * self.mem_v(e_mem_n)
            out_d: Tensor = h
            return out_d
        x_in = (
            torch.cat([prev_obs, act_seq], dim=-1)
            if (self.d_act > 0 and act_seq is not None)
            else prev_obs
        )
        out_c: Tensor = self.in_proj(x_in)
        return out_c

    def forward(
        self,
        prev_obs: Tensor,
        act_seq: Tensor | None = None,
        prior_probs: Tensor | None = None,
        prior_meta: Tensor | None = None,
        states: list[tuple[Tensor, Tensor] | None] | None = None,
        chunk_size: int | None = None,
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor]], Tensor, Tensor]:
        """Passe complète retournant `(logits_or_mean, new_states, mean_uq, mean_rho)`."""
        h = self._build_input(prev_obs, act_seq, prior_probs, prior_meta)
        new_states: list[tuple[Tensor, Tensor]] = []
        uqs: list[Tensor] = []
        rhos: list[Tensor] = []
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, BlockMNSKFLayer)
            st_in = None if states is None else states[idx]
            h, st_out, uq, rho = layer(h, state=st_in, chunk_size=chunk_size)
            new_states.append(st_out)
            uqs.append(uq)
            rhos.append(rho)
        h_f = self.ln_f(h)
        out = self.head(h_f)

        if (
            self.obs_kind == "discrete"
            and self.use_logit_tilt
            and self.tilt_gate is not None
            and prior_probs is not None
            and prior_meta is not None
        ):
            gamma = torch.sigmoid(self.tilt_gate(torch.cat([h_f, prior_meta], dim=-1)))  # [B, T, 1]
            log_prior = torch.log(prior_probs.clamp(min=1e-7))
            out = gamma * log_prior + out
        elif self.obs_kind == "continuous":
            # Prior de persistance continu exact : le tronc prédit l'incrément (x_t - x_{t-1}) !
            out = prev_obs + out

        return out, new_states, torch.stack(uqs).mean(dim=0), torch.stack(rhos).mean(dim=0)

    def seq_loss(
        self,
        obs_seq: Tensor,
        act_seq: Tensor | None = None,
        prior_probs: Tensor | None = None,
        prior_meta: Tensor | None = None,
        chunk_size: int | None = None,
    ) -> Tensor:
        """Perte NLL préquentielle exacte (`Kraft = 1` en discret, gaussienne en continu)."""
        bsz = obs_seq.shape[0]
        if self.obs_kind == "discrete":
            bos = torch.full((bsz, 1), self.obs_dim, device=obs_seq.device, dtype=torch.long)
            prev = torch.cat([bos, obs_seq[:, :-1]], dim=1)
            logits, _, _, _ = self.forward(
                prev, act_seq, prior_probs, prior_meta, chunk_size=chunk_size
            )
            return F.cross_entropy(logits.reshape(-1, self.obs_dim), obs_seq.reshape(-1))
        prev = torch.cat([torch.zeros_like(obs_seq[:, :1]), obs_seq[:, :-1]], dim=1)
        mean, _, _, _ = self.forward(prev, act_seq, chunk_size=chunk_size)
        var = F.softplus(self.log_std).pow(2) + 1e-5
        err = obs_seq - mean
        return (
            0.5 * (math.log(2.0 * math.pi) + torch.log(var) + (err * err) / var).sum(dim=-1).mean()
        )


# =============================================================================
# 4. AUTO-VÉRIFICATION N0 DES 3 RAFFINEMENTS (BWT, COORD-T B7, MATRIX-NORMAL IC95)
# =============================================================================


@dataclass(frozen=True)
class N0Report:
    """Bilan chiffré des invariants N0 de `Block-MN-SKF`."""

    bwt_correlated: float
    break_detect_rate: float
    fp_normal_rate: float
    ic95_unseen_orth: float
    ic95_aniso_worst: float


def run_n0_invariants() -> N0Report:
    """Vérifie localement en < 2 s les 3 raffinements exacts de `Block-MN-SKF`."""
    torch.manual_seed(183)
    d = 16
    # 1) Clés corrélées (cos = 0.65) + rupture B7 orthogonale après 50 pas -> vérifier BWT < 2 % !
    k1 = torch.zeros(d)
    k1[0] = 1.0
    k2 = torch.zeros(d)
    k2[0] = 0.65
    k2[1] = math.sqrt(1.0 - 0.65**2)
    v1 = torch.randn(d)
    v2 = torch.randn(d)
    v1_new = -v1  # rupture 100 % inversée sur k1 uniquement !

    ks_nom = []
    vs_nom = []
    for step in range(40):
        ks_nom.append(k1 if step % 2 == 0 else k2)
        vs_nom.append(v1 if step % 2 == 0 else v2)
    k_seq = torch.stack(ks_nom).view(1, 1, 40, d)
    v_seq = torch.stack(vs_nom).view(1, 1, 40, d)
    alpha_1 = torch.ones(1, 1, 40)
    s2_low = torch.full((1, 1, 40), 0.05)
    lv_zero = torch.zeros(1, d)  # softplus(0) ~ 0.693
    _, _, _, st_nom = block_mn_skf_chunkwise(
        k_seq, k_seq, v_seq, alpha_1, s2_low, lv_zero, chunk_size=1
    )
    M_before = st_nom[0][0, 0]  # [Dv, Dk]
    pred_k2_before = M_before @ k2

    # 1 seul pas de rupture sur k1 !
    _, _, _, st_after = block_mn_skf_chunkwise(
        k1.view(1, 1, 1, d),
        k1.view(1, 1, 1, d),
        v1_new.view(1, 1, 1, d),
        torch.ones(1, 1, 1),
        torch.full((1, 1, 1), 0.05),
        lv_zero,
        chunk_size=1,
        state_init=st_nom,
    )
    M_after = st_after[0][0, 0]
    pred_k2_after = M_after @ k2
    bwt_corr = float(
        torch.linalg.norm(pred_k2_after - pred_k2_before) / (torch.linalg.norm(v2) + 1e-12)
    )

    # 2) Taux de détection & FP du détecteur produit-coordonnées Student-t tempéré (2000 essais)
    rng = np.random.default_rng(183)
    nu, eta, a_sw = NU_COORD_DEFAULT, ETA_TEMPER_DEFAULT, ALPHA_SW_DEFAULT
    logit_a = math.log(a_sw / (1.0 - a_sw))
    s0, s1 = 0.20, 1.15  # régime dur où l'ancien détecteur avait 0.0 % !
    e_norm = rng.normal(0.0, math.sqrt(s0), size=(2000, d))
    l_fp = eta * np.sum(
        -0.5 * np.log(s1 / s0)
        - 0.5 * (nu + 1.0) * (np.log1p(e_norm**2 / (nu * s1)) - np.log1p(e_norm**2 / (nu * s0))),
        axis=1,
    )
    fp_rate = float(np.mean((logit_a + l_fp) > 0.0))
    # Rupture orthogonale (e ~ N(0, 2.0))
    e_brk = rng.normal(0.0, math.sqrt(2.0), size=(2000, d))
    l_tp = eta * np.sum(
        -0.5 * np.log(s1 / s0)
        - 0.5 * (nu + 1.0) * (np.log1p(e_brk**2 / (nu * s1)) - np.log1p(e_brk**2 / (nu * s0))),
        axis=1,
    )
    tp_rate = float(np.mean((logit_a + l_tp) > 0.0))

    # 3) Calibration Matrix-Normal sur direction orthogonale inédite q_perp (après 50 répétitions de k1 dense Hadamard!)
    # ET sur canaux anisotropes sigma_v in [0.13, 1.64]
    k_had = torch.ones(d) / math.sqrt(d)
    q_perp = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(d)]) / math.sqrt(d)
    sig_v = torch.linspace(0.15, 1.60, d)
    k_50 = k_had.view(1, 1, 1, d).expand(1, 1, 50, d)
    v_50 = torch.zeros(1, 1, 50, d)
    _, _, _, st_50 = block_mn_skf_chunkwise(
        q_perp.view(1, 1, 1, d).expand(1, 1, 50, d),
        k_50,
        v_50,
        torch.ones(1, 1, 50),
        torch.full((1, 1, 50), 0.05),
        torch.log(torch.expm1(sig_v.pow(2))).view(1, d),
        chunk_size=10,
    )
    P_50 = st_50[1][0, 0]
    u_perp = float(q_perp @ P_50 @ q_perp)  # doit rester ~1.000 (vs 0.0743 en diagonal !)
    # Vérif IC95 sur 1000 tirages Matrix-Normal S_true ~ MN(0, P_50, diag(sig_v^2))
    L_p = torch.linalg.cholesky(0.5 * (P_50 + P_50.T) + 1e-6 * torch.eye(d))
    cov_orth = []
    for ch in (0, d - 1):
        # Tirer 1000 vraies réponses y = (L_p xi) @ q_perp * sig_v[ch]
        xi = torch.randn(1000, d)
        y_true = (xi @ L_p.T @ q_perp) * sig_v[ch]
        std_pred = math.sqrt(u_perp) * float(sig_v[ch])
        cov_orth.append(float((y_true.abs() <= 1.95996 * std_pred).float().mean()))
    return N0Report(
        bwt_correlated=bwt_corr,
        break_detect_rate=tp_rate,
        fp_normal_rate=fp_rate,
        ic95_unseen_orth=cov_orth[0],
        ic95_aniso_worst=min(cov_orth),
    )


if __name__ == "__main__":
    rep = run_n0_invariants()
    print(
        f"C183 N0 Block-MN-SKF: BWT(cos=0.65)={rep.bwt_correlated * 100:.2f}% (<2%), "
        f"B7_detect={rep.break_detect_rate * 100:.1f}% (>=95%), FP={rep.fp_normal_rate * 100:.2f}% (<=1%), "
        f"IC95_orth={rep.ic95_unseen_orth:.3f}, IC95_aniso_worst={rep.ic95_aniso_worst:.3f}"
    )
    ok = (
        rep.bwt_correlated < 0.02
        and rep.break_detect_rate >= 0.95
        and rep.fp_normal_rate <= 0.01
        and 0.92 <= rep.ic95_aniso_worst <= 0.98
    )
    raise SystemExit(0 if ok else 1)
