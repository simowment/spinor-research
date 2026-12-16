r"""C188 — `UCLM-P2` : Auto-apprentissage RLVR × Mémoire vivante vérifiée `M_t` × Physique `D4`.

Implémentation canonique de la spécification validée `outputs/uclm_p2_spec.md` (rév. 2, `#28`)
alignée sur le contrat verrouillé `oracle/c188_rlvr_bench.py` (`#24`, `#36`) :
  - **Unification stricte `D4` (`0` branche `if domain`, `0` lecture de `obs.regime`)** :
    unique équation d'entrée $e_p = E[\text{tok}_p] + W_{\text{num}}\operatorname{asinh}(x_{\text{num},p})$,
    unique cœur récurrent homogène `MSSHKDALayer` (`oracle/c185_msshkda.py`, unique paramètre
    de capacité $S = k^2 \implies H = d = \sqrt{S}$), unique mémoire associative vivante sphérique
    vMF–GLRT $\mathcal{M}_t$ à noyau tensoriel exact $K_\otimes$.
  - **Zéro constante arbitraire & paramétrisation multiplicative (`#34`)** :
    3 précisions scalaires positives apprises $(\kappa, \kappa_{\text{conf}}, \kappa_{\text{out}})
    = \exp(\theta)$ initialisées à $(\sqrt{S}, 1, \sqrt{S})$ (`#19`), portes résiduelles
    initialisées à $1/\sqrt{S}$ (`#26` #4), décodeur RPN hiérarchique gate × pointeur vMF
    strictement équivariant aux permutations de `slot_ids` (`P(45) = 0`, `Kraft = 1`).
  - **Falsification bayésienne 1-shot `B7` & rappel 0-shot `A → B → A`** :
    $\ell == 0 \implies \log w = -\infty$ exact (`P(decoy) = 0.0`, `BWT = 0.0`), ancrage relatif
    $\log w_i \leftarrow \log w_i - \max_{j:\text{live}} \log w_j$ (`0.0` dérive continue), et
    mémoire épisodique résiduelle en ligne (`slot_id = -1`) pour adaptation continue hors poids.
  - **Auto-apprentissage zéro données humaines (`AZR` / `RLOO` / `Wake–Sleep`)** :
    `RLOO` (`Dr. GRPO`) sans division par $\sigma_r$ ni clip PPO ni critique massif + perte
    préquentielle dense $\mathcal{L}_{\text{preq}}$ + consolidation *Leave-One-Out*
    $\mathcal{L}_{\text{LOO}}$ depuis la mémoire vérifiée + auto-jeu exécuteur (`AZR`).

Commandes :
    uv run --project oracle python -u oracle/c188_uclm_p2.py --n0-only
    uv run --project oracle python -u oracle/c188_uclm_p2.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT / "oracle"))

from oracle.c185_msshkda import MSSHKDALayer, resolve_head_geometry
from oracle.c188_rlvr_bench import (
    _SPLIT_SEMANTIC_BUCKETS,
    CALL_MEM_TOK,
    CONST_MAX,
    CONST_MIN,
    CONST_OFFSET,
    D_ACT,
    D_NUM,
    D_STATE,
    END_TOK,
    EXP_LEN,
    LEMMA_OFFSET,
    MAX_LEMMAS,
    MAX_PROG_LEN,
    MODE_PROBE_OR_CTRL,
    MODE_SUBMIT_HYPOTHESIS,
    N_ACTION_MODES,
    OBS_LEN,
    OP_ABS,
    OP_ADD,
    OP_IF_EVEN,
    OP_IF_POS,
    OP_MAX,
    OP_MIN,
    OP_MOD,
    OP_MUL,
    OP_NEG,
    OP_SUB,
    PAD_TOK,
    PROBE_TOK,
    VAR_X_TOK,
    VOCAB_SIZE_P2,
    MSGDNRLVRBaseline,
    OracleRLVRBaseline,
    PBDRContPhysicsBaseline,
    PureSearchBaseline,
    RandomExplorationBaseline,
    RLVRAction,
    RLVRAgentProtocol,
    RoPERLVRBaseline,
    UnifiedObsBatch,
    VerifiedExperience,
    _atomic_pool_for_split,
    _semantic_split_bucket,
    build_ast_env,
    build_physics_env,
    count_trainable_params_p2,
    eval_rpn_program,
    evaluate_c188_ast_transfer,
    program_semantic_signature,
    resolve_program_tokens,
    run_closed_loop_episode,
)

RESULTS_OUT_PATH = ROOT / "experiments" / "research" / "results" / "c188_uclm_p2.json"

_EPS = 1e-8
_NEG_INF_MASK = -1e9
# Indices de la porte de niveau 1 du décodeur RPN hiérarchique : base {0..28} ∪ {45} ∪ {46..63}
_GATE_VOCAB_IDX: tuple[int, ...] = (
    *range(LEMMA_OFFSET),
    CALL_MEM_TOK,
    *range(CALL_MEM_TOK + 1, VOCAB_SIZE_P2),
)
_GATE_MEM_POS: int = LEMMA_OFFSET  # position de CALL_MEM_TOK=45 dans _GATE_VOCAB_IDX


# =============================================================================
# 1. Quadrature Gauss–Legendre exacte vMF & état mémoire immuable `UCLMP2MemoryState`
# =============================================================================


class VMFLogPartition(nn.Module):
    """Calcule exactement $\\log Z_{\\mathrm{vMF}}(S, \\kappa)$ par Gauss–Legendre 128 pts (`fp64`).

    Garantit une erreur absolue `< 1e-10` pour $\\kappa \\le 256$ et `< 1e-6` jusqu'à
    $\\kappa = 1024$, avec gradient exact en $\\kappa$ sous PyTorch pur sans `scipy`.
    """

    gl_c: Tensor
    gl_log_w: Tensor
    gl_log_jac: Tensor

    def __init__(self, s_width: int, gl_points: int = 128) -> None:
        super().__init__()
        self.s_width = s_width
        c_np, w_np = np.polynomial.legendre.leggauss(gl_points)
        c_t = torch.tensor(c_np, dtype=torch.float64)
        w_t = torch.tensor(w_np, dtype=torch.float64)
        log_norm = (
            math.lgamma(0.5 * float(s_width))
            - 0.5 * math.log(math.pi)
            - math.lgamma(0.5 * float(s_width - 1))
        )
        self.log_norm = log_norm
        self.register_buffer("gl_c", c_t)
        self.register_buffer("gl_log_w", torch.log(w_t))
        self.register_buffer("gl_log_jac", (0.5 * float(s_width - 3)) * torch.log1p(-c_t * c_t))

    def forward(self, kappa: Tensor) -> Tensor:
        """Retourne $\\log Z_{\\mathrm{vMF}}(S, \\kappa)$ avec autograd exact en `kappa`."""
        k64 = kappa.to(dtype=torch.float64).unsqueeze(-1)
        terms = self.gl_log_w + self.gl_log_jac + k64 * self.gl_c
        return (self.log_norm + torch.logsumexp(terms, dim=-1)).to(dtype=kappa.dtype)


class TensorKernelLogPartition(VMFLogPartition):
    """Calcule exactement $\\log \\mathbb{E}_{H_0}[\\exp(\\kappa (s_1 + s_2 + s_1 s_2) / 3)]$ (`#56`/`#61`).

    Utilise la même quadrature Gauss–Legendre (0 paramètre, 0 constante magique, précision `0.0`
    `GL64` vs `GL128` jusqu'à $\\kappa = 256$) :
      $\\log Z_K(S, \\kappa) = \\log \\mathbb{E}_{s_1}[\\exp(\\frac{\\kappa}{3} s_1 + \\log Z_{\\mathrm{vMF}}(S, \\frac{\\kappa(1+s_1)}{3}))]$.
    """

    gl_log_mu: Tensor

    def __init__(self, s_width: int, gl_points: int = 64) -> None:
        super().__init__(s_width=s_width, gl_points=gl_points)
        self.register_buffer("gl_log_mu", self.log_norm + self.gl_log_w + self.gl_log_jac)

    def forward(self, kappa: Tensor) -> Tensor:
        """Retourne la log-partition exacte $H_0$ du noyau tensoriel centré avec autograd exact."""
        k64 = kappa.to(dtype=torch.float64)
        k_eff = k64.unsqueeze(-1) * (1.0 + self.gl_c) / 3.0  # [..., M]
        inner = self.gl_log_mu + k_eff.unsqueeze(-1) * self.gl_c  # [..., M, M]
        log_z_inner = torch.logsumexp(inner, dim=-1)  # [..., M]
        outer = self.gl_log_mu + (k64.unsqueeze(-1) * self.gl_c) / 3.0 + log_z_inner
        return torch.logsumexp(outer, dim=-1).to(dtype=kappa.dtype)


@dataclass(frozen=True)
class UCLMP2MemoryState:
    """État immuable unifié : contexte causal $O(1)$ `MS-GDN` + mémoire vivante vérifiée `M_t`.

    Formes :
      - `ctx_state`: `[B, H, d, d]` ou `None` (état récurrent `MS-GDN` intra-épisode)
      - `keys_1`, `keys_2`, `vals`: `[B, N_t, S]` sur $\\mathbb{S}^{S-1}$
      - `log_weights`: `[B, N_t]` dans `[-inf, 0]` (`-inf` = slot mort ou paddé)
      - `slot_ids`: `[B, N_t]` (`int64`, `0..15` = lemmes appelables vérifiés, `-1` = épisodique)
      - `last_alpha`: `[B, N_t]` (responsabilité du pas précédent)
      - `last_pred_next`: `[B, D_STATE]`, `last_pred_var`: `[B, D_STATE]`
      - `last_q1`, `last_q2`: `[B, S]`
      - `has_prev`: `bool`
      - `rejected_progs`: hypothèses réfutées par le vérificateur (`obs.last_verified == False`)
      - `last_submitted_prog`: dernière hypothèse soumise par élément du lot
    """

    ctx_state: Tensor | None
    keys_1: Tensor
    keys_2: Tensor
    vals: Tensor
    log_weights: Tensor
    slot_ids: Tensor
    last_alpha: Tensor
    last_pred_next: Tensor
    last_pred_var: Tensor
    last_q1: Tensor
    last_q2: Tensor
    has_prev: bool = False
    rejected_progs: tuple[frozenset[tuple[int, ...]], ...] = ()
    last_submitted_prog: tuple[tuple[int, ...] | None, ...] = ()


def _tensor_kernel(s1: Tensor, s2: Tensor) -> Tensor:
    """Noyau tensoriel sphérique centré sans point-selle : $(s_1 + s_2 + s_1 s_2) / 3 \\in [-1, 1]$.

    Propriétés exactes (0 paramètre, 0 constante arbitraire) :
      - Plage exacte $[-1, +1]$, identité $K(1, 1) = +1$, espérance nulle sur vecteurs orthogonaux ;
      - Brise `B4` via le terme bilinéaire croisé $s_1 s_2$ : $K(1, 0) = +1/3 < +1$ ;
      - Gradient $\\partial K / \\partial s_1 = (1 + s_2) / 3 > 0$ partout sur $(-1, 1)^2$ (0 point-selle).
    """
    return ((s1 + s2 + s1 * s2) / 3.0).clamp(min=-1.0, max=1.0)


def _sanitize_log_weights(log_w: Tensor) -> tuple[Tensor, Tensor]:
    """Sépare `(live_mask, safe_log_w)` sans jamais exposer `-inf` aux multiplications backward."""
    live = torch.isfinite(log_w) & (log_w > -1e8)
    safe = torch.where(live, log_w, torch.zeros_like(log_w))
    return live, safe


def _reanchor_live_log_weights(log_w: Tensor) -> Tensor:
    """Ré-ancre relativement les log-poids vivants : $\\log w_i \\leftarrow \\log w_i - \\max_{j:\\text{live}} \\log w_j$.

    Garantit `0.0` dérive relative sur les mises à jour continues bruitées (`#26` #2).
    """
    if int(log_w.shape[1]) == 0:
        return log_w
    live, safe = _sanitize_log_weights(log_w)
    masked_for_max = torch.where(live, safe, torch.full_like(safe, -1e9))
    max_live = masked_for_max.max(dim=1, keepdim=True).values
    has_live = live.any(dim=1, keepdim=True)
    shift = torch.where(has_live, max_live, torch.zeros_like(max_live))
    anchored = safe - shift
    return torch.where(live, anchored, torch.full_like(anchored, float("-inf")))


# =============================================================================
# 2. Modèle canonique unifié `UCLMP2Model` (`D4`, 0 `if domain`, 0 constante magique)
# =============================================================================


class UCLMP2Model(nn.Module):
    """Cœur bouclé `F_theta^{(R)}` × Mémoire vivante vMF–GLRT `M_t` (`C188`, 100 % `D4`).

    Garanties normatives (`outputs/uclm_p2_spec.md` rév. 2) :
      - Unique paramètre d'échelle d'architecture : `s_width` ($S = k^2 \\implies H = d = \\sqrt{S}$).
      - Zéro lecture de `obs.regime`, zéro branche `if domain`.
      - Paramétrisation multiplicative $\\kappa = \\exp(\\log\\kappa)$ (`#34`) sans multiplicateur de `lr`.
      - Décodeur RPN hiérarchique gate × pointeur vMF strictement équivariant aux `slot_ids`.
      - `use_memory=False` implémente exactement l'ablation `RLVR_NoMem` à iso-paramètres.
    """

    gate_vocab_idx: Tensor

    def __init__(
        self,
        s_width: int = 64,
        vocab_size: int = VOCAB_SIZE_P2,
        d_num: int = D_NUM,
        d_act: int = D_ACT,
        d_state: int = D_STATE,
        max_prog_len: int = MAX_PROG_LEN,
        max_lemmas: int = MAX_LEMMAS,
        use_memory: bool = True,
        gl_points: int = 64,
        chunk_size: int = 16,
        use_rejection_beam: bool = True,
    ) -> None:
        super().__init__()
        self.s_width = s_width
        self.n_heads, self.head_dim = resolve_head_geometry(s_width)
        self.vocab_size = vocab_size
        self.d_num = d_num
        self.d_act = d_act
        self.d_state = d_state
        self.max_prog_len = max_prog_len
        self.max_lemmas = max_lemmas
        self.use_memory = use_memory
        self.use_rejection_beam = use_rejection_beam

        # 1) Adaptateur d'entrée unifié (Éq. 1 : E[tok] + MLP_num(asinh(x_num)), 100 % D4)
        # Échelle canonique 1/sqrt(S) + relèvement impair Tanh centré (espérance 0 au pas 0)
        self.emb = nn.Embedding(vocab_size, s_width)
        nn.init.normal_(self.emb.weight, std=1.0 / math.sqrt(float(s_width)))
        self.num_proj = nn.Sequential(
            nn.Linear(d_num, s_width),
            nn.Tanh(),
            nn.Linear(s_width, s_width, bias=False),
        )

        # 2) Deux blocs `MS-GDN` homogènes (`C185`, H = d = sqrt(S), 0 constante arbitraire)
        self.enc_layer = MSSHKDALayer(
            s_width=s_width,
            chunk_size=chunk_size,
            use_multiscale=True,
            use_spherical=False,
            use_delta=True,
        )
        self.core_layer = MSSHKDALayer(
            s_width=s_width,
            chunk_size=chunk_size,
            use_multiscale=True,
            use_spherical=False,
            use_delta=True,
        )
        self.ln_enc = nn.LayerNorm(s_width)

        # 3) Projecteurs clé/requête découplés initialisés proches de I_S (`#19` #3 + `#61`)
        self.w_k1 = nn.Linear(s_width, s_width, bias=False)
        self.w_k2 = nn.Linear(s_width, s_width, bias=False)
        self.w_q1 = nn.Linear(s_width, s_width, bias=False)
        self.w_q2 = nn.Linear(s_width, s_width, bias=False)
        self.w_v = nn.Linear(s_width, s_width, bias=False)
        with torch.no_grad():
            eye = torch.eye(s_width)
            noise_scale = 1.0 / float(s_width)
            self.w_k1.weight.copy_(eye + noise_scale * torch.randn(s_width, s_width))
            self.w_k2.weight.copy_(eye + noise_scale * torch.randn(s_width, s_width))
            self.w_q1.weight.copy_(eye + noise_scale * torch.randn(s_width, s_width))
            self.w_q2.weight.copy_(eye + noise_scale * torch.randn(s_width, s_width))
            self.w_v.weight.copy_(eye + noise_scale * torch.randn(s_width, s_width))

        # Requêtes de pooling attentionnel causal (0 index câblé)
        inv_sqrt_s = 1.0 / math.sqrt(float(s_width))
        self.pool_u1 = nn.Parameter(torch.randn(s_width) * inv_sqrt_s)
        self.pool_u2 = nn.Parameter(torch.randn(s_width) * inv_sqrt_s)
        self.pool_uv = nn.Parameter(torch.randn(s_width) * inv_sqrt_s)

        # 4) Mémoire vivante vMF–GLRT à normaliseur H0 exact (`#56`/`#61`) & précisions multiplicatives
        self.vmf_log_z = TensorKernelLogPartition(s_width=s_width, gl_points=gl_points)
        sqrt_s = math.sqrt(float(s_width))
        self.log_kappa = nn.Parameter(torch.tensor(math.log(sqrt_s), dtype=torch.float32))
        self.log_kconf = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.log_kout = nn.Parameter(torch.tensor(math.log(sqrt_s), dtype=torch.float32))

        # 5) Portes de boucle initialisées à 1/sqrt(S) (`#26` #4 : grad(W_v) > 0 au pas 0)
        self.g_mem = nn.Parameter(torch.full((s_width,), inv_sqrt_s, dtype=torch.float32))
        self.g_core = nn.Parameter(torch.full((s_width,), inv_sqrt_s, dtype=torch.float32))
        self.halt_head = nn.Linear(s_width + 3, 1)
        nn.init.zeros_(self.halt_head.bias)

        # 6) Têtes factorisées `D5` (Éq. 4)
        self.mode_head = nn.Linear(s_width + 2, N_ACTION_MODES)
        self.cont_mu = nn.Linear(s_width, d_act)
        self.cont_logstd = nn.Parameter(torch.full((d_act,), -1.0, dtype=torch.float32))
        self.pred_head = nn.Linear(s_width + d_act, 2 * d_state)

        # Décodeur RPN hiérarchique gate × pointeur vMF (Éq. 4.3, `#26` #1a)
        self.register_buffer("gate_vocab_idx", torch.tensor(_GATE_VOCAB_IDX, dtype=torch.long))
        self.gate_weight = nn.Parameter(torch.randn(len(_GATE_VOCAB_IDX), s_width) * inv_sqrt_s)
        self.dec_bos = nn.Parameter(torch.randn(s_width) * inv_sqrt_s)
        self.dec_in_proj = nn.Linear(s_width, s_width, bias=False)

        # Dernière variance préquentielle (exposée pour L_preq sans modifier RLVRAction)
        self._last_pred_logvar: Tensor | None = None
        self._last_stop_probs: Tensor | None = None
        self._last_epistemic: tuple[Tensor, Tensor, Tensor] | None = None

    @property
    def kappa(self) -> Tensor:
        """Concentration vMF des clés $\\kappa = \\exp(\\log\\kappa)$ bornée dans l'intervalle GL128."""
        max_log = math.log(float(min(1024, 4 * self.s_width)))
        return torch.exp(self.log_kappa.clamp(min=-2.0, max=max_log))

    @property
    def kappa_conf(self) -> Tensor:
        """Concentration GLRT découplée $\\kappa_{\\text{conf}} = \\exp(\\log\\kappa_{\\text{conf}})$."""
        max_log = math.log(float(min(1024, 4 * self.s_width)))
        return torch.exp(self.log_kconf.clamp(min=-2.0, max=max_log))

    @property
    def kappa_out(self) -> Tensor:
        """Concentration sphérique du décodeur RPN hiérarchique $\\kappa_{\\text{out}}$."""
        max_log = math.log(float(min(1024, 4 * self.s_width)))
        return torch.exp(self.log_kout.clamp(min=-2.0, max=max_log))

    def _encode_sequence(
        self,
        tokens: Tensor,
        num_feats: Tensor,
        valid_mask: Tensor | None = None,
        ctx_state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Encode `(tokens [B, T], num_feats [B, T, 4])` par l'unique Éq. 1 (`0` `if domain`)."""
        tok_e = self.emb(tokens)
        num_e = self.num_proj(torch.asinh(num_feats.float()))
        if valid_mask is not None:
            m = valid_mask.unsqueeze(-1).to(dtype=tok_e.dtype)
            x = (tok_e + num_e) * m
        else:
            x = tok_e + num_e
        h, next_ctx = self.enc_layer(x, state=ctx_state)
        return self.ln_enc(h), next_ctx

    def _attn_pool(self, h: Tensor, query: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        """Pooling attentionnel causal `[B, T, S] -> [B, S]` sans index de position câblé."""
        scale = 1.0 / math.sqrt(float(self.s_width))
        scores = torch.matmul(h, query) * scale  # [B, T]
        if valid_mask is not None:
            any_v = valid_mask.any(dim=-1, keepdim=True)
            eff_mask = torch.where(any_v, valid_mask, torch.ones_like(valid_mask))
            scores = scores.masked_fill(~eff_mask, _NEG_INF_MASK)
        weights = F.softmax(scores, dim=-1)
        return torch.einsum("bt,bts->bs", weights, h)

    def _extract_kv(
        self, h: Tensor, valid_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Extrait `(k1, k2, v)` sur $\\mathbb{S}^{S-1}$ via les projecteurs partagés (`#19` #3)."""
        h1 = self._attn_pool(h, self.pool_u1, valid_mask=valid_mask)
        h2 = self._attn_pool(h, self.pool_u2, valid_mask=valid_mask)
        hv = self._attn_pool(h, self.pool_uv, valid_mask=valid_mask)
        k1 = F.normalize(self.w_k1(h1), dim=-1, eps=_EPS)
        k2 = F.normalize(self.w_k2(h2), dim=-1, eps=_EPS)
        v = F.normalize(self.w_v(hv), dim=-1, eps=_EPS)
        return k1, k2, v

    def _read_memory(
        self,
        q1: Tensor,
        q2: Tensor,
        mem: UCLMP2MemoryState,
        callable_only: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Lecture vMF–GLRT exacte en log-espace (Éq. 2.1, `fp32`-safe, zéro `0 * -inf = NaN`).

        Retourne `(v_bar [B,S], p0 [B], m_hit [B], m_conf [B], p_tilde [B,N], alpha [B,N])`.
        """
        bsz = int(q1.shape[0])
        dev = q1.device
        n_slots = int(mem.keys_1.shape[1])
        zeros_v = torch.zeros((bsz, self.s_width), dtype=torch.float32, device=dev)
        ones_b = torch.ones((bsz,), dtype=torch.float32, device=dev)
        zeros_b = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        zeros_n = torch.zeros((bsz, n_slots), dtype=torch.float32, device=dev)

        if not self.use_memory or n_slots == 0:
            return zeros_v, ones_b, zeros_b, zeros_b, zeros_n, zeros_n

        live, safe_lw = _sanitize_log_weights(mem.log_weights)
        if callable_only:
            live = live & (mem.slot_ids >= 0)
        has_live = live.any(dim=1)  # [B]

        # Noyau tensoriel sphérique exact sans bruit de Wishart ni point-selle
        sim1 = torch.einsum("bs,bns->bn", q1.float(), mem.keys_1.float())
        sim2 = torch.einsum("bs,bns->bn", q2.float(), mem.keys_2.float())
        k_sim = _tensor_kernel(sim1, sim2)

        kap = self.kappa.float()
        lz = self.vmf_log_z(kap)
        log_bf = kap * k_sim - lz  # [B, N]

        lw_masked = torch.where(live, safe_lw.float(), torch.full_like(safe_lw, _NEG_INF_MASK))
        log_a = torch.logsumexp(lw_masked, dim=1)  # [B]
        logits = torch.where(live, safe_lw.float() + log_bf, torch.full_like(log_bf, _NEG_INF_MASK))
        log_sum_l = torch.logsumexp(logits, dim=1)  # [B]

        # Postérieur nul p0 et conditionnel p_tilde calculés séparément en log-espace (`#12` #2)
        p0_raw = torch.sigmoid(log_a - log_sum_l)
        p0 = torch.where(has_live, p0_raw, ones_b)

        # Softmax sûr même quand une ligne n'a aucun slot vivant
        safe_logits = torch.where(has_live.unsqueeze(1), logits, torch.zeros_like(logits))
        p_tilde_raw = F.softmax(safe_logits, dim=1)
        p_tilde = torch.where(live, p_tilde_raw, zeros_n)
        # Renormalisation exacte si has_live (évite résidus numériques)
        p_sum = p_tilde.sum(dim=1, keepdim=True).clamp(min=_EPS)
        p_tilde = torch.where(has_live.unsqueeze(1), p_tilde / p_sum, zeros_n)

        # Postérieur individuel slot-vs-nul alpha_i (pour falsification continue)
        alpha_raw = torch.sigmoid(safe_lw.float() + log_bf - log_a.unsqueeze(1))
        alpha = torch.where(live, alpha_raw, zeros_n)

        v_bar = torch.einsum("bn,bns->bs", p_tilde, mem.vals.float())

        # GLRT vMF découplé (Éq. 2.1, `#12` #2 + `#19` #2)
        v_norm = torch.sqrt(v_bar.pow(2).sum(dim=-1) + 1e-12).clamp(max=1.0)
        d_v = (1.0 - v_norm).clamp(min=0.0)
        kconf = self.kappa_conf.float()
        coh = torch.exp(-kconf * d_v)
        m_hit = (1.0 - p0) * coh
        m_conf = (1.0 - p0) * (1.0 - coh)
        return v_bar, p0, m_hit, m_conf, p_tilde, alpha

    def init_memory(self, batch_size: int, device: torch.device) -> UCLMP2MemoryState:
        """Initialise un état mémoire vide (`N_t = 0`, `p_0 == 1`)."""
        return UCLMP2MemoryState(
            ctx_state=None,
            keys_1=torch.zeros((batch_size, 0, self.s_width), dtype=torch.float32, device=device),
            keys_2=torch.zeros((batch_size, 0, self.s_width), dtype=torch.float32, device=device),
            vals=torch.zeros((batch_size, 0, self.s_width), dtype=torch.float32, device=device),
            log_weights=torch.zeros((batch_size, 0), dtype=torch.float32, device=device),
            slot_ids=torch.zeros((batch_size, 0), dtype=torch.long, device=device),
            last_alpha=torch.zeros((batch_size, 0), dtype=torch.float32, device=device),
            last_pred_next=torch.zeros(
                (batch_size, self.d_state), dtype=torch.float32, device=device
            ),
            last_pred_var=torch.ones(
                (batch_size, self.d_state), dtype=torch.float32, device=device
            ),
            last_q1=torch.zeros((batch_size, self.s_width), dtype=torch.float32, device=device),
            last_q2=torch.zeros((batch_size, self.s_width), dtype=torch.float32, device=device),
            has_prev=False,
            rejected_progs=tuple(frozenset() for _ in range(batch_size)),
            last_submitted_prog=tuple(None for _ in range(batch_size)),
        )

    def store_verified(
        self,
        memory_state: UCLMP2MemoryState,
        exp: VerifiedExperience,
    ) -> UCLMP2MemoryState:
        """Écriture 1-shot filtrée (`verified_mask`) & révision `B7` sans tag (Éq. 2.2)."""
        if not self.use_memory:
            return memory_state

        bsz, n_exp, exp_len = exp.tokens.shape
        dev = exp.tokens.device
        # Seules les entrées à la fois valides et vérifiées sont admises (porte anti-pollution)
        admit = exp.valid_mask & exp.verified_mask  # [B, N_exp]

        # Encode tous les slots entrants par le même encodeur causal homogène (Éq. 1)
        # Conserve toute position portant un jeton valide OU des caractéristiques numériques non nulles
        flat_toks = exp.tokens.reshape(bsz * n_exp, exp_len)
        flat_nums = exp.num_feats.reshape(bsz * n_exp, exp_len, self.d_num)
        flat_vm = (flat_toks != PAD_TOK) | (flat_nums.abs().sum(dim=-1) > 0.0)
        h_exp, _ = self._encode_sequence(flat_toks, flat_nums, valid_mask=flat_vm, ctx_state=None)
        k1_new, k2_new, v_new = self._extract_kv(h_exp, valid_mask=flat_vm)
        k1_new = k1_new.view(bsz, n_exp, self.s_width)
        k2_new = k2_new.view(bsz, n_exp, self.s_width)
        v_new = v_new.view(bsz, n_exp, self.s_width)
        lw_new = torch.where(
            admit,
            torch.zeros((bsz, n_exp), dtype=torch.float32, device=dev),
            torch.full((bsz, n_exp), float("-inf"), dtype=torch.float32, device=dev),
        )

        n_old = int(memory_state.keys_1.shape[1])
        if n_old == 0:
            return UCLMP2MemoryState(
                ctx_state=memory_state.ctx_state,
                keys_1=k1_new,
                keys_2=k2_new,
                vals=v_new,
                log_weights=lw_new,
                slot_ids=exp.slot_ids.to(device=dev),
                last_alpha=torch.zeros((bsz, n_exp), dtype=torch.float32, device=dev),
                last_pred_next=memory_state.last_pred_next,
                last_pred_var=memory_state.last_pred_var,
                last_q1=memory_state.last_q1,
                last_q2=memory_state.last_q2,
                has_prev=memory_state.has_prev,
                rejected_progs=memory_state.rejected_progs,
                last_submitted_prog=memory_state.last_submitted_prog,
            )

        # Révision B7 différentiable sur les slots antérieurs (Éq. 2.2)
        live_old, safe_lw_old = _sanitize_log_weights(memory_state.log_weights)
        has_live_old = live_old.any(dim=1)
        lw_old_masked = torch.where(
            live_old, safe_lw_old.float(), torch.full_like(safe_lw_old, _NEG_INF_MASK)
        )
        log_a_old = torch.logsumexp(lw_old_masked, dim=1)  # [B]

        # Similarité [B, N_exp, N_old]
        sim1 = torch.einsum("bms,bns->bmn", k1_new.float(), memory_state.keys_1.float())
        sim2 = torch.einsum("bms,bns->bmn", k2_new.float(), memory_state.keys_2.float())
        k_sim = _tensor_kernel(sim1, sim2)
        kap = self.kappa.float()
        log_bf = kap * k_sim - self.vmf_log_z(kap)  # [B, N_exp, N_old]

        # Atténuation multiplicative en log-poids : -softplus(log_bf + log_w - log_A)
        logit_rep = log_bf + safe_lw_old.float().unsqueeze(1) - log_a_old.view(bsz, 1, 1)
        pen = F.softplus(logit_rep) * admit.float().unsqueeze(2)
        pen_sum = pen.sum(dim=1)  # [B, N_old]
        lw_old_upd = safe_lw_old.float() - torch.where(
            has_live_old.unsqueeze(1), pen_sum, torch.zeros_like(pen_sum)
        )

        # Remplacement direct exact si un slot_id >= 0 est réaffecté par une correction vérifiée
        sid_new = exp.slot_ids.to(device=dev)  # [B, N_exp]
        sid_old = memory_state.slot_ids  # [B, N_old]
        same_sid = (
            (sid_new.unsqueeze(2) == sid_old.unsqueeze(1))
            & (sid_new.unsqueeze(2) >= 0)
            & admit.unsqueeze(2)
        ).any(dim=1)  # [B, N_old]
        keep_old = live_old & (~same_sid)
        lw_old_final = torch.where(keep_old, lw_old_upd, torch.full_like(lw_old_upd, float("-inf")))

        all_k1 = torch.cat([memory_state.keys_1, k1_new], dim=1)
        all_k2 = torch.cat([memory_state.keys_2, k2_new], dim=1)
        all_v = torch.cat([memory_state.vals, v_new], dim=1)
        all_lw = _reanchor_live_log_weights(torch.cat([lw_old_final, lw_new], dim=1))
        all_sid = torch.cat([sid_old, sid_new], dim=1)
        all_alpha = torch.cat(
            [
                memory_state.last_alpha,
                torch.zeros((bsz, n_exp), dtype=torch.float32, device=dev),
            ],
            dim=1,
        )
        return UCLMP2MemoryState(
            ctx_state=memory_state.ctx_state,
            keys_1=all_k1,
            keys_2=all_k2,
            vals=all_v,
            log_weights=all_lw,
            slot_ids=all_sid,
            last_alpha=all_alpha,
            last_pred_next=memory_state.last_pred_next,
            last_pred_var=memory_state.last_pred_var,
            last_q1=memory_state.last_q1,
            last_q2=memory_state.last_q2,
            has_prev=memory_state.has_prev,
            rejected_progs=memory_state.rejected_progs,
            last_submitted_prog=memory_state.last_submitted_prog,
        )

    def update_slot_evidence(
        self,
        memory_state: UCLMP2MemoryState,
        slot_likelihood: Tensor,
    ) -> UCLMP2MemoryState:
        """Falsification bayésienne exacte & ancrage relatif anti-dérive (Éq. 2.3, `#26` #1b/#2).

        Garanties :
          - $\\ell == 0$ (contradiction logique déterministe sur leurre) $\\implies \\log w = -\\infty$ exact.
          - $\\ell > 0$ : $\\log w_i \\leftarrow \\log w_i + \\log \\ell$ puis ancrage relatif (`0.0` dérive).
          - Slots intacts ($\\ell == 1$) : `BWT = 0.0` exact.
        """
        n_slots = int(memory_state.log_weights.shape[1])
        if not self.use_memory or n_slots == 0:
            return memory_state

        live, safe_lw = _sanitize_log_weights(memory_state.log_weights)
        has_sid = (memory_state.slot_ids >= 0) & (memory_state.slot_ids < self.max_lemmas)
        safe_sid = memory_state.slot_ids.clamp(min=0, max=self.max_lemmas - 1)
        lik = slot_likelihood.to(
            device=memory_state.log_weights.device, dtype=torch.float32
        ).gather(1, safe_sid)  # [B, N_t]
        eff_lik = torch.where(has_sid, lik, torch.ones_like(lik))

        # Contradiction logique déterministe : ell <= 0.0 -> slot mort exact (-inf)
        dead_now = has_sid & (eff_lik <= 0.0)
        still_live = live & (~dead_now)
        safe_lik = torch.where(still_live, eff_lik.clamp(min=1e-12), torch.ones_like(eff_lik))
        new_lw_raw = safe_lw.float() + torch.log(safe_lik)
        new_lw = torch.where(still_live, new_lw_raw, torch.full_like(new_lw_raw, float("-inf")))
        new_lw = _reanchor_live_log_weights(new_lw)

        return UCLMP2MemoryState(
            ctx_state=memory_state.ctx_state,
            keys_1=memory_state.keys_1,
            keys_2=memory_state.keys_2,
            vals=memory_state.vals,
            log_weights=new_lw,
            slot_ids=memory_state.slot_ids,
            last_alpha=memory_state.last_alpha,
            last_pred_next=memory_state.last_pred_next,
            last_pred_var=memory_state.last_pred_var,
            last_q1=memory_state.last_q1,
            last_q2=memory_state.last_q2,
            has_prev=memory_state.has_prev,
            rejected_progs=memory_state.rejected_progs,
            last_submitted_prog=memory_state.last_submitted_prog,
        )

    def _update_online_episodic_memory(
        self,
        obs: UnifiedObsBatch,
        x0: Tensor,
        mem: UCLMP2MemoryState,
    ) -> UCLMP2MemoryState:
        """Met à jour en ligne les slots épisodiques (`slot_id = -1`) par surprise préquentielle.

        Opère de façon strictement homogène (`0` `if domain`, `0` seuil magique) :
          - Ne touche jamais aux slots appelables `slot_id >= 0`,
          - N'écrit un prototype épisodique que si la position d'état `-4` est valide (`valid_mask`)
            et que la surprise normalisée dépasse `1` (`C186` $\\max(0, \\nu_t - 1)$),
          - Évite toute pollution en AST et détecte en 1 coup les bascules continues `B7`.
        """
        if not self.use_memory or not mem.has_prev:
            return mem

        has_state_vec = obs.valid_mask[:, -4]  # [B] — pur masque tenseur, 0 `if domain`
        if not bool(has_state_vec.any()):
            return mem

        bsz = obs.batch_size
        dev = obs.tokens.device
        y_obs = obs.num_feats[:, -4, :].float()  # [B, D_STATE]
        err = y_obs - mem.last_pred_next.detach()
        var = mem.last_pred_var.detach().clamp(min=1e-4)
        nu_t = (err.pow(2) / var).mean(dim=-1)  # surprise normalisée sans constante
        excess_nu = (nu_t - 1.0).clamp(min=0.0, max=20.0)
        # Vraisemblance préquentielle continue > 0 (C186 max(0, nu_t - 1))
        log_lik_preq = -0.5 * excess_nu  # [B]

        # Atténuation continue uniquement sur slots épisodiques (`slot_id == -1`)
        live, safe_lw = _sanitize_log_weights(mem.log_weights)
        is_ep = mem.slot_ids < 0
        upd_mask = is_ep & live & has_state_vec.unsqueeze(1)
        lw_ep_upd = safe_lw.float() + torch.where(
            upd_mask,
            mem.last_alpha.detach() * log_lik_preq.unsqueeze(1),
            torch.zeros_like(safe_lw),
        )
        lw_upd = torch.where(live, lw_ep_upd, torch.full_like(lw_ep_upd, float("-inf")))

        # Écriture épisodique déclenchée uniquement par surprise > 1 (p_write = 1 - exp(-0.5*excess))
        write_now = has_state_vec & (excess_nu > 0.0)
        if not bool(write_now.any()):
            return UCLMP2MemoryState(
                ctx_state=mem.ctx_state,
                keys_1=mem.keys_1,
                keys_2=mem.keys_2,
                vals=mem.vals,
                log_weights=_reanchor_live_log_weights(lw_upd),
                slot_ids=mem.slot_ids,
                last_alpha=mem.last_alpha,
                last_pred_next=mem.last_pred_next,
                last_pred_var=mem.last_pred_var,
                last_q1=mem.last_q1,
                last_q2=mem.last_q2,
                has_prev=mem.has_prev,
                rejected_progs=mem.rejected_progs,
                last_submitted_prog=mem.last_submitted_prog,
            )

        k1_ep = mem.last_q1.detach().unsqueeze(1)  # [B, 1, S]
        k2_ep = mem.last_q2.detach().unsqueeze(1)
        v_ep = x0.detach().unsqueeze(1)
        lw_ep = torch.where(
            write_now.unsqueeze(1),
            torch.zeros((bsz, 1), dtype=torch.float32, device=dev),
            torch.full((bsz, 1), float("-inf"), dtype=torch.float32, device=dev),
        )
        sid_ep = torch.full((bsz, 1), -1, dtype=torch.long, device=dev)
        al_ep = torch.zeros((bsz, 1), dtype=torch.float32, device=dev)

        all_k1 = torch.cat([mem.keys_1, k1_ep], dim=1)
        all_k2 = torch.cat([mem.keys_2, k2_ep], dim=1)
        all_v = torch.cat([mem.vals, v_ep], dim=1)
        all_lw = _reanchor_live_log_weights(torch.cat([lw_upd, lw_ep], dim=1))
        all_sid = torch.cat([mem.slot_ids, sid_ep], dim=1)
        all_al = torch.cat([mem.last_alpha, al_ep], dim=1)

        # Garde les slots épisodiques bornés (<= 32 plus récents) sans jamais évincer slot_id >= 0
        ep_count = int((all_sid[0] < 0).sum().item())
        if ep_count > 32:
            is_call = all_sid[0] >= 0
            call_idx = torch.nonzero(is_call, as_tuple=False).squeeze(-1)
            ep_idx = torch.nonzero(~is_call, as_tuple=False).squeeze(-1)[-32:]
            keep = torch.cat([call_idx, ep_idx], dim=0)
            all_k1 = all_k1.index_select(1, keep)
            all_k2 = all_k2.index_select(1, keep)
            all_v = all_v.index_select(1, keep)
            all_lw = all_lw.index_select(1, keep)
            all_sid = all_sid.index_select(1, keep)
            all_al = all_al.index_select(1, keep)

        return UCLMP2MemoryState(
            ctx_state=mem.ctx_state,
            keys_1=all_k1,
            keys_2=all_k2,
            vals=all_v,
            log_weights=all_lw,
            slot_ids=all_sid,
            last_alpha=all_al,
            last_pred_next=mem.last_pred_next,
            last_pred_var=mem.last_pred_var,
            last_q1=mem.last_q1,
            last_q2=mem.last_q2,
            has_prev=mem.has_prev,
            rejected_progs=mem.rejected_progs,
            last_submitted_prog=mem.last_submitted_prog,
        )

    def _predict_next_dist(self, z: Tensor, cont_action: Tensor) -> tuple[Tensor, Tensor]:
        """Prédit `(mean [B, D_STATE], log_var [B, D_STATE])` via la même `Head_pred`."""
        raw = self.pred_head(torch.cat([z.float(), cont_action.float()], dim=-1))
        mean, log_var = raw.chunk(2, dim=-1)
        log_var = log_var.clamp(min=-6.0, max=4.0)
        return mean, log_var

    def _compute_kl_ig_probe(
        self,
        z_final: Tensor,
        mu: Tensor,
        std: Tensor,
        mem: UCLMP2MemoryState,
        p0: Tensor,
        p_tilde: Tensor,
        n_candidates: int,
    ) -> Tensor:
        """Sélection active KL–`IG` exacte (Éq. 5, `#26` #3, 0 param ajouté, immunisée *Noisy TV*).

        Utilisée uniquement en mode `deterministic=True` (zéro biais sur `RLOO` on-policy).
        """
        bsz = int(z_final.shape[0])
        dev = z_final.device
        # Candidats déterministes structurés autour de mu (y compris mu lui-même)
        angles = torch.linspace(
            0.0, 2.0 * math.pi * (1.0 - 1.0 / max(1, n_candidates)), n_candidates, device=dev
        )
        offsets = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)  # [K, 2]
        offsets[0] = 0.0  # candidat 0 = mode déterministe exact tanh(mu)
        raw_u = mu.unsqueeze(1) + std.unsqueeze(1) * offsets.unsqueeze(0)  # [B, K, 2]
        cand_a = torch.tanh(raw_u)  # [B, K, 2]

        # Log-prior gaussien en espace u (unique mode à u = mu -> tanh(mu) quand IG == 0)
        log_gauss = -0.5 * (
            ((raw_u - mu.unsqueeze(1)) / std.unsqueeze(1)) ** 2
            + 2.0 * torch.log(std.unsqueeze(1))
            + math.log(2.0 * math.pi)
        )
        log_pi_u = log_gauss.sum(dim=-1)  # [B, K]

        n_slots = int(mem.vals.shape[1])
        if not self.use_memory or n_slots == 0:
            return torch.tanh(mu)

        # Évalue la même Head_pred sur branche prior (i=0) + branches mémoire (i=1..N)
        g_m = torch.tanh(self.g_mem).float().view(1, 1, self.s_width)
        z_branches_mem = F.normalize(
            z_final.unsqueeze(1) + g_m * mem.vals.float(), dim=-1, eps=_EPS
        )  # [B, N, S]
        z_branches = torch.cat([z_final.unsqueeze(1), z_branches_mem], dim=1)  # [B, N+1, S]
        weights = torch.cat([p0.unsqueeze(1), (1.0 - p0).unsqueeze(1) * p_tilde], dim=1)  # [B, N+1]

        # Broadcast [B, K, N+1, ...]
        k_cnt = int(cand_a.shape[1])
        z_exp = z_branches.unsqueeze(1).expand(bsz, k_cnt, n_slots + 1, self.s_width)
        a_exp = cand_a.unsqueeze(2).expand(bsz, k_cnt, n_slots + 1, self.d_act)
        means, log_vars = self._predict_next_dist(
            z_exp.reshape(-1, self.s_width), a_exp.reshape(-1, self.d_act)
        )
        means = means.view(bsz, k_cnt, n_slots + 1, self.d_state)
        vars_b = torch.exp(log_vars).view(bsz, k_cnt, n_slots + 1, self.d_state)

        w_exp = weights.unsqueeze(1).unsqueeze(-1)  # [B, 1, N+1, 1]
        mean_bar = (w_exp * means).sum(dim=2, keepdim=True)  # [B, K, 1, D_STATE]
        var_epist = (w_exp * (means - mean_bar).pow(2)).sum(dim=2)  # [B, K, D_STATE]
        var_aleat = (w_exp * vars_b).sum(dim=2).clamp(min=_EPS)  # [B, K, D_STATE]
        ig = 0.5 * torch.log1p(var_epist / var_aleat).sum(dim=-1)  # [B, K]

        scores = log_pi_u + ig
        best_k = scores.argmax(dim=1)  # [B]
        batch_idx = torch.arange(bsz, device=dev)
        return cand_a[batch_idx, best_k, :]

    def _lookup_slot_value_emb(self, tok_t: Tensor, mem: UCLMP2MemoryState) -> Tensor:
        """Retourne l'embedding de `tok_t` : valeur sémantique de `M_t` si `CALL_LEMMA_s`, sinon `emb(tok_t)`.

        Garantit une équivariance exacte aux permutations de `slot_ids` sur tous les pas de décodage.
        """
        base_e: Tensor = self.emb(tok_t)
        n_slots = int(mem.vals.shape[1])
        if not self.use_memory or n_slots == 0:
            return base_e
        is_lem = (tok_t >= LEMMA_OFFSET) & (tok_t < LEMMA_OFFSET + self.max_lemmas)
        if not bool(is_lem.any()):
            return base_e
        req_sid = (tok_t - LEMMA_OFFSET).clamp(min=0, max=self.max_lemmas - 1)
        live, safe_lw = _sanitize_log_weights(mem.log_weights)
        match = live & (mem.slot_ids == req_sid.unsqueeze(1))
        has_m = match.any(dim=1)
        w_m = torch.where(match, torch.exp(safe_lw.float()), torch.zeros_like(safe_lw))
        w_sum = w_m.sum(dim=1, keepdim=True).clamp(min=_EPS)
        v_lookup = torch.einsum("bn,bns->bs", w_m / w_sum, mem.vals.float()).to(dtype=base_e.dtype)
        use_v = (is_lem & has_m).unsqueeze(1)
        return torch.where(use_v, v_lookup, base_e)

    def _decode_program_hierarchical(
        self,
        z_final: Tensor,
        mem: UCLMP2MemoryState,
        deterministic: bool = False,
        target_prog: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Décodeur RPN hiérarchique gate × pointeur vMF (Éq. 4.3, `#26` #1a).

        Retourne `(prog_tokens [B, L_p], log_p_prog [B], step_probs [B, L_p, VOCAB_SIZE_P2])`.
        Garantit :
          - Même échelle sphérique $\\kappa_{\\text{out}}$ sur base + porte `45` (zéro clash $\\kappa$),
          - `P_prog(45) == 0`, `P_prog.sum(-1) == 1` (`Kraft = 1`),
          - Équivariance exacte (`< 1e-6`) aux permutations de `slot_ids` sur les 8 pas,
          - `P_prog(29 + s_decoy) == 0.0` exact dès `log_w == -inf`.
        """
        bsz = int(z_final.shape[0])
        dev = z_final.device
        n_slots = int(mem.keys_1.shape[1])

        if self.use_memory and n_slots > 0:
            live_call, safe_lw = _sanitize_log_weights(mem.log_weights)
            live_call = live_call & (mem.slot_ids >= 0) & (mem.slot_ids < self.max_lemmas)
            has_call = live_call.any(dim=1)
        else:
            live_call = torch.zeros((bsz, n_slots), dtype=torch.bool, device=dev)
            safe_lw = torch.zeros((bsz, n_slots), dtype=torch.float32, device=dev)
            has_call = torch.zeros((bsz,), dtype=torch.bool, device=dev)

        kout = self.kappa_out.float()
        kap = self.kappa.float()
        lz = self.vmf_log_z(kap)
        w_gate_norm = F.normalize(self.gate_weight.float(), dim=-1, eps=_EPS)

        def _probs_from_d(d_l: Tensor) -> Tensor:
            d_norm = F.normalize(d_l.float(), dim=-1, eps=_EPS)
            gate_logits = kout * torch.matmul(d_norm, w_gate_norm.t())
            gate_mask = torch.ones_like(gate_logits, dtype=torch.bool)
            gate_mask[:, _GATE_MEM_POS] = has_call
            gate_logits = gate_logits.masked_fill(~gate_mask, _NEG_INF_MASK)
            p_gate = F.softmax(gate_logits, dim=-1)

            full_probs = torch.zeros((bsz, self.vocab_size), dtype=torch.float32, device=dev)
            gate_no_mem = p_gate.clone()
            p_mem_gate = p_gate[:, _GATE_MEM_POS]
            gate_no_mem[:, _GATE_MEM_POS] = 0.0
            full_probs.scatter_(1, self.gate_vocab_idx.unsqueeze(0).expand(bsz, -1), gate_no_mem)

            if self.use_memory and n_slots > 0:
                q1_d = F.normalize(self.w_q1(d_l), dim=-1, eps=_EPS)
                q2_d = F.normalize(self.w_q2(d_l), dim=-1, eps=_EPS)
                s1 = torch.einsum("bs,bns->bn", q1_d.float(), mem.keys_1.float())
                s2 = torch.einsum("bs,bns->bn", q2_d.float(), mem.keys_2.float())
                log_bf = kap * _tensor_kernel(s1, s2) - lz
                slot_logits = torch.where(
                    live_call, safe_lw.float() + log_bf, torch.full_like(log_bf, _NEG_INF_MASK)
                )
                safe_sl = torch.where(
                    has_call.unsqueeze(1), slot_logits, torch.zeros_like(slot_logits)
                )
                p_slot = torch.where(
                    live_call, F.softmax(safe_sl, dim=1), torch.zeros_like(safe_sl)
                )
                p_slot = torch.where(
                    has_call.unsqueeze(1),
                    p_slot / p_slot.sum(dim=1, keepdim=True).clamp(min=_EPS),
                    torch.zeros_like(p_slot),
                )
                lemma_probs = torch.zeros((bsz, self.max_lemmas), dtype=torch.float32, device=dev)
                safe_sid = mem.slot_ids.clamp(min=0, max=self.max_lemmas - 1)
                lemma_probs.scatter_add_(1, safe_sid, p_slot)
                full_probs[:, LEMMA_OFFSET : LEMMA_OFFSET + self.max_lemmas] = (
                    p_mem_gate.unsqueeze(1) * lemma_probs
                )

            return full_probs / full_probs.sum(dim=-1, keepdim=True).clamp(min=_EPS)

        # Voie parallèle rapide en teacher-forcing (1 seul appel core_layer sur L_p=8)
        if target_prog is not None:
            prev_embs: list[Tensor] = [self.dec_bos.unsqueeze(0).expand(bsz, self.s_width)]
            for step in range(self.max_prog_len - 1):
                prev_embs.append(self._lookup_slot_value_emb(target_prog[:, step], mem))
            prev_seq = torch.stack(prev_embs, dim=1)
            z_seq = z_final.unsqueeze(1).expand(bsz, self.max_prog_len, self.s_width)
            inp_seq = z_seq + self.dec_in_proj(prev_seq)
            d_all, _ = self.core_layer(inp_seq, state=None, chunk_size=self.max_prog_len)
            active = torch.ones((bsz,), dtype=torch.bool, device=dev)
            probs_out_tf: list[Tensor] = []
            log_p_acc_tf = torch.zeros((bsz,), dtype=torch.float32, device=dev)
            for step in range(self.max_prog_len):
                fp = _probs_from_d(d_all[:, step, :])
                probs_out_tf.append(fp)
                tok_t = target_prog[:, step]
                chosen_p = fp.gather(1, tok_t.unsqueeze(1)).squeeze(1).clamp(min=1e-12)
                log_p_acc_tf = log_p_acc_tf + torch.where(
                    active, torch.log(chosen_p), torch.zeros_like(chosen_p)
                )
                active = active & (tok_t != END_TOK)
            return target_prog, log_p_acc_tf, torch.stack(probs_out_tf, dim=1)

        # Voie auto-régressive pour génération / rollout RLVR
        dec_state: Tensor | None = None
        prev_emb = self.dec_bos.unsqueeze(0).expand(bsz, self.s_width)
        active = torch.ones((bsz,), dtype=torch.bool, device=dev)
        toks_out: list[Tensor] = []
        probs_out: list[Tensor] = []
        log_p_acc = torch.zeros((bsz,), dtype=torch.float32, device=dev)

        for _step in range(self.max_prog_len):
            inp = (z_final + self.dec_in_proj(prev_emb)).unsqueeze(1)
            d_seq, dec_state = self.core_layer(inp, state=dec_state, chunk_size=1)
            full_probs = _probs_from_d(d_seq[:, 0, :])
            probs_out.append(full_probs)

            if deterministic:
                tok_t = full_probs.argmax(dim=-1)
            else:
                tok_t = torch.multinomial(full_probs.clamp(min=0.0), num_samples=1).squeeze(-1)

            chosen_p = full_probs.gather(1, tok_t.unsqueeze(1)).squeeze(1).clamp(min=1e-12)
            log_p_acc = log_p_acc + torch.where(
                active, torch.log(chosen_p), torch.zeros_like(chosen_p)
            )
            toks_out.append(torch.where(active, tok_t, torch.full_like(tok_t, PAD_TOK)))
            active = active & (tok_t != END_TOK)
            prev_emb = self._lookup_slot_value_emb(tok_t, mem)

        return (
            torch.stack(toks_out, dim=1),
            log_p_acc,
            torch.stack(probs_out, dim=1),
        )

    @torch.no_grad()
    def _decode_program_beam(
        self,
        z_final: Tensor,
        mem: UCLMP2MemoryState,
        rejected_progs: tuple[frozenset[tuple[int, ...]], ...],
        beam_width: int,
    ) -> tuple[Tensor, Tensor]:
        """Décodage par faisceau conditionné par réjection bayésienne $P_\\theta(h \\mid h \\notin \\mathcal{R}_t)$.

        Utilise uniquement la distribution interne du décodeur hiérarchique (`beam_width = sqrt(S)`,
        score par entropie par jeton $\\frac{1}{|h|}\\log P_\\theta(h)$, 0 `eval_rpn`, 0 `obs.regime`).
        """
        bsz = int(z_final.shape[0])
        dev = z_final.device
        n_slots = int(mem.keys_1.shape[1])

        if self.use_memory and n_slots > 0:
            live_call, safe_lw = _sanitize_log_weights(mem.log_weights)
            live_call = live_call & (mem.slot_ids >= 0) & (mem.slot_ids < self.max_lemmas)
            has_call = live_call.any(dim=1)
        else:
            live_call = torch.zeros((bsz, n_slots), dtype=torch.bool, device=dev)
            safe_lw = torch.zeros((bsz, n_slots), dtype=torch.float32, device=dev)
            has_call = torch.zeros((bsz,), dtype=torch.bool, device=dev)

        kout = self.kappa_out.float()
        kap = self.kappa.float()
        lz = self.vmf_log_z(kap)
        w_gate_norm = F.normalize(self.gate_weight.float(), dim=-1, eps=_EPS)

        def _probs_for_item(d_mat: Tensor, b_idx: int) -> Tensor:
            k_n = int(d_mat.shape[0])
            d_norm = F.normalize(d_mat.float(), dim=-1, eps=_EPS)
            gate_logits = kout * torch.matmul(d_norm, w_gate_norm.t())
            hc = bool(has_call[b_idx].item())
            if not hc:
                gate_logits[:, _GATE_MEM_POS] = _NEG_INF_MASK
            p_gate = F.softmax(gate_logits, dim=-1)

            full_probs = torch.zeros((k_n, self.vocab_size), dtype=torch.float32, device=dev)
            gate_no_mem = p_gate.clone()
            p_mem_gate = p_gate[:, _GATE_MEM_POS]
            gate_no_mem[:, _GATE_MEM_POS] = 0.0
            full_probs.scatter_(1, self.gate_vocab_idx.unsqueeze(0).expand(k_n, -1), gate_no_mem)

            if self.use_memory and n_slots > 0 and hc:
                q1_d = F.normalize(self.w_q1(d_mat), dim=-1, eps=_EPS)
                q2_d = F.normalize(self.w_q2(d_mat), dim=-1, eps=_EPS)
                s1 = torch.matmul(q1_d.float(), mem.keys_1[b_idx].float().t())
                s2 = torch.matmul(q2_d.float(), mem.keys_2[b_idx].float().t())
                log_bf = kap * _tensor_kernel(s1, s2) - lz
                lc_b = live_call[b_idx].unsqueeze(0).expand(k_n, -1)
                lw_b = safe_lw[b_idx].float().unsqueeze(0).expand(k_n, -1)
                slot_logits = torch.where(
                    lc_b, lw_b + log_bf, torch.full_like(log_bf, _NEG_INF_MASK)
                )
                p_slot = torch.where(lc_b, F.softmax(slot_logits, dim=1), torch.zeros_like(log_bf))
                p_slot = p_slot / p_slot.sum(dim=1, keepdim=True).clamp(min=_EPS)
                lemma_probs = torch.zeros((k_n, self.max_lemmas), dtype=torch.float32, device=dev)
                sid_b = mem.slot_ids[b_idx].clamp(min=0, max=self.max_lemmas - 1)
                lemma_probs.scatter_add_(1, sid_b.unsqueeze(0).expand(k_n, -1), p_slot)
                full_probs[:, LEMMA_OFFSET : LEMMA_OFFSET + self.max_lemmas] = (
                    p_mem_gate.unsqueeze(1) * lemma_probs
                )

            return full_probs / full_probs.sum(dim=-1, keepdim=True).clamp(min=_EPS)

        def _lookup_emb_item(tok_vec: Tensor, b_idx: int) -> Tensor:
            base_e: Tensor = self.emb(tok_vec)
            if not self.use_memory or n_slots == 0:
                return base_e
            is_lem = (tok_vec >= LEMMA_OFFSET) & (tok_vec < LEMMA_OFFSET + self.max_lemmas)
            if not bool(is_lem.any()):
                return base_e
            req_sid = (tok_vec - LEMMA_OFFSET).clamp(min=0, max=self.max_lemmas - 1)
            live_b, safe_lw_b = _sanitize_log_weights(mem.log_weights[b_idx : b_idx + 1])
            match = live_b[0].unsqueeze(0) & (
                mem.slot_ids[b_idx].unsqueeze(0) == req_sid.unsqueeze(1)
            )
            has_m = match.any(dim=1)
            w_m = torch.where(
                match,
                torch.exp(safe_lw_b[0].float()).unsqueeze(0),
                torch.zeros_like(match, dtype=torch.float32),
            )
            w_sum = w_m.sum(dim=1, keepdim=True).clamp(min=_EPS)
            v_lookup = torch.matmul(w_m / w_sum, mem.vals[b_idx].float()).to(dtype=base_e.dtype)
            return torch.where((is_lem & has_m).unsqueeze(1), v_lookup, base_e)

        prog_out = torch.full((bsz, self.max_prog_len), PAD_TOK, dtype=torch.long, device=dev)
        logp_out = torch.zeros((bsz,), dtype=torch.float32, device=dev)

        for b in range(bsz):
            z_b = z_final[b : b + 1]
            active_beams: list[tuple[float, tuple[int, ...], Tensor, Tensor | None]] = [
                (0.0, (), self.dec_bos, None)
            ]
            finished: list[tuple[float, tuple[int, ...]]] = []

            for _step in range(self.max_prog_len):
                if not active_beams:
                    break
                k_act = len(active_beams)
                prev_embs = torch.stack([bm[2] for bm in active_beams], dim=0)
                inp = (z_b.expand(k_act, -1) + self.dec_in_proj(prev_embs)).unsqueeze(1)
                if active_beams[0][3] is None:
                    st_in: Tensor | None = None
                else:
                    st_in = torch.cat([bm[3] for bm in active_beams if bm[3] is not None], dim=0)
                d_seq, st_next = self.core_layer(inp, state=st_in, chunk_size=1)
                probs = _probs_for_item(d_seq[:, 0, :], b)
                log_probs = torch.where(
                    probs > 0.0,
                    torch.log(probs.clamp(min=1e-12)),
                    torch.full_like(probs, _NEG_INF_MASK),
                )

                top_k = min(beam_width, self.vocab_size)
                top_lp, top_tok = torch.topk(log_probs, k=top_k, dim=-1)

                next_candidates: list[tuple[float, tuple[int, ...], int, int]] = []
                for bi, (lp_so_far, seq_so_far, _, _) in enumerate(active_beams):
                    for ti in range(top_k):
                        tok = int(top_tok[bi, ti].item())
                        lp_step = float(top_lp[bi, ti].item())
                        if tok == PAD_TOK or lp_step <= _NEG_INF_MASK * 0.5:
                            continue
                        new_lp = lp_so_far + lp_step
                        new_seq = (*seq_so_far, tok)
                        if tok == END_TOK:
                            finished.append((new_lp, new_seq))
                        else:
                            next_candidates.append((new_lp, new_seq, bi, tok))

                if not next_candidates:
                    break

                next_candidates.sort(key=lambda x: x[0], reverse=True)
                kept = next_candidates[:beam_width]
                kept_toks = torch.tensor([c[3] for c in kept], dtype=torch.long, device=dev)
                kept_embs = _lookup_emb_item(kept_toks, b)
                active_beams = [
                    (c[0], c[1], kept_embs[idx], st_next[c[2] : c[2] + 1])
                    for idx, c in enumerate(kept)
                ]

            rej = rejected_progs[b] if b < len(rejected_progs) else frozenset()
            finished.sort(key=lambda x: x[0] / float(max(1, len(x[1]))), reverse=True)
            chosen_seq: tuple[int, ...] | None = None
            chosen_lp = -50.0
            for lp_val, seq in finished:
                canon = resolve_program_tokens(seq)
                if canon not in rej:
                    chosen_seq = canon
                    chosen_lp = lp_val
                    break
            if chosen_seq is None and finished:
                chosen_lp, chosen_seq = finished[0]
            if chosen_seq is None:
                chosen_seq = (VAR_X_TOK, END_TOK)

            for pos_i, tk in enumerate(chosen_seq[: self.max_prog_len]):
                prog_out[b, pos_i] = tk
            logp_out[b] = chosen_lp

        return prog_out, logp_out

    def _run_loop_core(
        self,
        obs: UnifiedObsBatch,
        mem: UCLMP2MemoryState,
        n_loops: int,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        UCLMP2MemoryState,
    ]:
        """Exécute l'encodage Éq. 1 + la boucle latente autonome `F_theta^{(R)}` (Éq. 3)."""
        bsz = obs.batch_size
        dev = obs.tokens.device

        # 1) Encodage causal homogène (`0` lecture de `obs.regime`)
        h_obs, next_ctx = self._encode_sequence(
            obs.tokens, obs.num_feats, valid_mask=obs.valid_mask, ctx_state=mem.ctx_state
        )
        # Dernier état valide causal + pooling causal
        pos = torch.arange(int(h_obs.shape[1]), device=dev).unsqueeze(0).expand(bsz, -1)
        last_idx = (pos * obs.valid_mask.long()).max(dim=1).values
        batch_idx = torch.arange(bsz, device=dev)
        x0 = F.normalize(h_obs[batch_idx, last_idx, :], dim=-1, eps=_EPS)  # [B, S]

        # 2) Mise à jour en ligne de la mémoire épisodique (`slot_id = -1`, 0 `if domain`)
        mem_upd = self._update_online_episodic_memory(obs, x0, mem)

        # 3) Boucle latente autonome R itérations (zéro indice r, ré-injection constante x0)
        z = x0
        p_alive = torch.ones((bsz,), dtype=torch.float32, device=dev)
        z_acc = torch.zeros((bsz, self.s_width), dtype=torch.float32, device=dev)
        stop_list: list[Tensor] = []

        g_m = torch.tanh(self.g_mem).float().view(1, self.s_width)
        g_c = torch.tanh(self.g_core).float().view(1, self.s_width)

        last_p0 = torch.ones((bsz,), dtype=torch.float32, device=dev)
        last_mhit = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        last_mconf = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        last_ptilde = torch.zeros(
            (bsz, int(mem_upd.keys_1.shape[1])), dtype=torch.float32, device=dev
        )
        last_alpha = torch.zeros_like(last_ptilde)
        last_q1 = x0
        last_q2 = x0

        n_r = max(1, int(n_loops))
        # Initialise v_prev = x0 sur la sphère (jamais 0 -> élimine le pic 1.78e19 dans ln1 `#61`)
        v_prev = x0
        for r in range(n_r):
            seq_r = torch.stack([x0, z, v_prev], dim=1)  # [B, 3, S] — 1 seul appel MS-GDN / boucle
            h_r, _ = self.core_layer(seq_r, state=None, chunk_size=3)
            h_core = h_r[:, -1, :]
            q1 = F.normalize(self.w_q1(h_core), dim=-1, eps=_EPS)
            q2 = F.normalize(self.w_q2(h_core), dim=-1, eps=_EPS)

            v_bar, p0, m_hit, m_conf, p_tilde, alpha = self._read_memory(
                q1, q2, mem_upd, callable_only=False
            )

            z_next = F.normalize(
                z + g_m * (1.0 - p0).unsqueeze(1) * v_bar + g_c * h_core,
                dim=-1,
                eps=_EPS,
            )
            v_prev = F.normalize(v_bar + p0.unsqueeze(1) * x0, dim=-1, eps=_EPS)

            # Innovation linéaire bornée delta in [0, 2] (zéro log(delta + eps), `#12` #4)
            delta = 0.5 * (z_next - z).pow(2).sum(dim=-1)
            if r == n_r - 1:
                lam_r = torch.ones((bsz,), dtype=torch.float32, device=dev)
            else:
                h_in = torch.cat(
                    [z_next, delta.unsqueeze(1), p0.unsqueeze(1), m_conf.unsqueeze(1)], dim=-1
                )
                lam_r = torch.sigmoid(self.halt_head(h_in).squeeze(-1))

            q_stop_r = p_alive * lam_r
            stop_list.append(q_stop_r)
            z_acc = z_acc + q_stop_r.unsqueeze(1) * z_next
            p_alive = p_alive * (1.0 - lam_r)

            z = z_next
            last_p0, last_mhit, last_mconf = p0, m_hit, m_conf
            last_ptilde, last_alpha = p_tilde, alpha
            last_q1, last_q2 = q1, q2

        stop_probs = torch.stack(stop_list, dim=1)  # [B, R], Kraft = 1 exact
        z_final = F.normalize(z_acc, dim=-1, eps=_EPS)
        self._last_stop_probs = stop_probs
        self._last_epistemic = (last_p0, last_mhit, last_mconf)

        return (
            z_final,
            last_p0,
            last_mhit,
            last_mconf,
            last_ptilde,
            last_alpha,
            last_q1,
            last_q2,
            next_ctx,
            mem_upd,
        )

    def act(
        self,
        obs: UnifiedObsBatch,
        memory_state: UCLMP2MemoryState,
        n_loops: int = 4,
        deterministic: bool = False,
    ) -> tuple[RLVRAction, UCLMP2MemoryState]:
        """Choisit `RLVRAction` en `n_loops` boucles autonomes (`0` lecture de `obs.regime`)."""
        (
            z_final,
            p0,
            _m_hit,
            m_conf,
            p_tilde,
            alpha,
            q1,
            q2,
            next_ctx,
            mem_upd,
        ) = self._run_loop_core(obs, memory_state, n_loops=n_loops)

        # 1) Distribution des modes masquée (`Kraft = 1` exact)
        mode_in = torch.cat([z_final, p0.unsqueeze(1), m_conf.unsqueeze(1)], dim=-1)
        mode_logits = self.mode_head(mode_in).float().masked_fill(~obs.action_mask, _NEG_INF_MASK)
        probs_mode = F.softmax(mode_logits, dim=-1)
        if deterministic:
            action_mode = probs_mode.argmax(dim=-1)
        else:
            action_mode = torch.multinomial(probs_mode, num_samples=1).squeeze(-1)
        log_p_mode = torch.log(
            probs_mode.gather(1, action_mode.unsqueeze(1)).squeeze(1).clamp(min=1e-12)
        )

        # 2) Action continue bornée tanh-Gaussienne (on-policy en train, KL-IG en eval `#26` #3)
        mu = self.cont_mu(z_final).float().clamp(min=-2.0, max=2.0)
        std = torch.exp(self.cont_logstd.clamp(min=-3.0, max=0.5)).unsqueeze(0).expand_as(mu)
        if deterministic:
            cont_action = self._compute_kl_ig_probe(
                z_final, mu, std, mem_upd, p0, p_tilde, n_candidates=self.n_heads
            )
            u_raw = torch.atanh(cont_action.clamp(min=-0.9999, max=0.9999))
        else:
            u_raw = mu + std * torch.randn_like(mu)
            cont_action = torch.tanh(u_raw)

        log_gauss = -0.5 * (
            ((u_raw - mu) / std) ** 2 + 2.0 * torch.log(std) + math.log(2.0 * math.pi)
        )
        log_jac = torch.log((1.0 - cont_action.pow(2)).clamp(min=1e-6))
        log_p_cont = (log_gauss - log_jac).sum(dim=-1)

        # Met à jour l'ensemble des hypothèses réfutées (via obs.last_verified seul, 0 obs.regime)
        bsz = obs.batch_size
        rej_list = [
            memory_state.rejected_progs[b] if b < len(memory_state.rejected_progs) else frozenset()
            for b in range(bsz)
        ]
        if deterministic and self.use_rejection_beam:
            for b in range(bsz):
                prev_p = (
                    memory_state.last_submitted_prog[b]
                    if b < len(memory_state.last_submitted_prog)
                    else None
                )
                if prev_p is not None and not bool(obs.last_verified[b].item()):
                    rej_list[b] = rej_list[b] | frozenset((prev_p,))
        rej_tuple = tuple(rej_list)

        # 3) Décodeur RPN hiérarchique gate × pointeur vMF (exécuté ssi MODE_SUBMIT autorisé par action_mask)
        can_sub = obs.action_mask[:, MODE_SUBMIT_HYPOTHESIS]
        if bool(can_sub.any()):
            if deterministic and self.use_rejection_beam:
                prog_tokens, log_p_prog = self._decode_program_beam(
                    z_final, mem_upd, rej_tuple, beam_width=self.n_heads
                )
            else:
                prog_tokens, log_p_prog, _ = self._decode_program_hierarchical(
                    z_final, mem_upd, deterministic=deterministic, target_prog=None
                )
        else:
            prog_tokens = torch.full(
                (obs.batch_size, self.max_prog_len),
                PAD_TOK,
                dtype=torch.long,
                device=obs.tokens.device,
            )
            log_p_prog = torch.zeros(
                (obs.batch_size,), dtype=torch.float32, device=obs.tokens.device
            )

        # 4) Prédiction préquentielle dense (cont_action détaché : L_preq n'altère jamais cont_mu !)
        pred_next, pred_logvar = self._predict_next_dist(z_final, cont_action.detach())
        self._last_pred_logvar = pred_logvar

        # 5) Log-probabilité totale factorisée exacte (Éq. 4.4)
        is_sub = (action_mode == MODE_SUBMIT_HYPOTHESIS).float()
        is_cont_active = ((action_mode == MODE_PROBE_OR_CTRL) | (~can_sub)).float() * (1.0 - is_sub)
        total_log_p = log_p_mode + is_cont_active * log_p_cont + is_sub * log_p_prog

        next_last_sub: list[tuple[int, ...] | None] = [None] * bsz
        if deterministic and self.use_rejection_beam and bool(can_sub.any()):
            for b in range(bsz):
                if int(action_mode[b].item()) == MODE_SUBMIT_HYPOTHESIS:
                    next_last_sub[b] = resolve_program_tokens(prog_tokens[b].tolist())

        next_mem = UCLMP2MemoryState(
            ctx_state=next_ctx,
            keys_1=mem_upd.keys_1,
            keys_2=mem_upd.keys_2,
            vals=mem_upd.vals,
            log_weights=mem_upd.log_weights,
            slot_ids=mem_upd.slot_ids,
            last_alpha=alpha,
            last_pred_next=pred_next.detach(),
            last_pred_var=torch.exp(pred_logvar.detach()),
            last_q1=q1.detach(),
            last_q2=q2.detach(),
            has_prev=True,
            rejected_progs=rej_tuple,
            last_submitted_prog=tuple(next_last_sub),
        )
        return (
            RLVRAction(
                action_mode=action_mode,
                cont_action=cont_action,
                pred_next=pred_next,
                prog_tokens=prog_tokens,
                log_prob=total_log_p,
                probs_mode=probs_mode,
                mem_slot_ptr=None,
            ),
            next_mem,
        )

    def supervised_program_nll(
        self,
        obs: UnifiedObsBatch,
        memory_state: UCLMP2MemoryState,
        target_prog: Tensor,
        n_loops: int = 4,
    ) -> Tensor:
        """Calcule la NLL exacte (mode `SUBMIT` + jetons RPN) pour consolidation LOO $\\mathcal{L}_{\\text{LOO}}$."""
        z_final, p0, _, m_conf, _, _, _, _, _, mem_upd = self._run_loop_core(
            obs, memory_state, n_loops=n_loops
        )
        mode_in = torch.cat([z_final, p0.unsqueeze(1), m_conf.unsqueeze(1)], dim=-1)
        mode_logits = self.mode_head(mode_in).float().masked_fill(~obs.action_mask, _NEG_INF_MASK)
        log_p_mode = F.log_softmax(mode_logits, dim=-1)[:, MODE_SUBMIT_HYPOTHESIS]
        _, log_p_prog, _ = self._decode_program_hierarchical(
            z_final, mem_upd, deterministic=False, target_prog=target_prog
        )
        return -(log_p_mode + log_p_prog).mean()


# =============================================================================
# 3. Vérification des 5 invariants N0 (`outputs/uclm_p2_spec.md` §6)
# =============================================================================


def verify_c188_n0_invariants(s_width: int = 64) -> dict[str, float]:
    """Vérifie les 5 invariants mathématiques N0 de `UCLMP2Model` avant tout run RLVR."""
    torch.manual_seed(188)
    dev = torch.device("cpu")
    mdl = UCLMP2Model(s_width=s_width, use_memory=True).to(dev)
    mdl.eval()

    # N0-1 : Invariance stricte à `obs.regime` (0.0 exact)
    env_a = build_ast_env("train", "ast_comp_id", batch_size=4, n_lemmas=6, base_seed=7, device=dev)
    obs_a = env_a.reset(expose_initial_lemmas=True)
    exp_a = env_a.initial_verified_experience()
    assert exp_a is not None
    mem = mdl.store_verified(mdl.init_memory(4, dev), exp_a)
    obs_p_tag = UnifiedObsBatch(
        tokens=obs_a.tokens,
        num_feats=obs_a.num_feats,
        valid_mask=obs_a.valid_mask,
        action_mask=obs_a.action_mask,
        step_idx=obs_a.step_idx,
        max_steps=obs_a.max_steps,
        last_reward=obs_a.last_reward,
        last_verified=obs_a.last_verified,
        done=obs_a.done,
        regime="phys_ctrl",
    )
    with torch.no_grad():
        act1, _ = mdl.act(obs_a, mem, n_loops=4, deterministic=True)
        act2, _ = mdl.act(obs_p_tag, mem, n_loops=4, deterministic=True)
    regime_diff = float(
        max(
            (act1.probs_mode - act2.probs_mode).abs().max().item(),
            (act1.cont_action - act2.cont_action).abs().max().item(),
            (act1.pred_next - act2.pred_next).abs().max().item(),
            (act1.prog_tokens - act2.prog_tokens).abs().max().item(),
        )
    )
    assert regime_diff == 0.0, f"Violation D4 obs.regime : diff={regime_diff}"

    # N0-2 : Équivariance exacte `slot_ids` + zéro clash d'échelle + `P_prog(45)==0` + `Kraft=1`
    perm = torch.tensor(
        [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.long, device=dev
    )
    exp_perm = VerifiedExperience(
        tokens=exp_a.tokens,
        num_feats=exp_a.num_feats,
        valid_mask=exp_a.valid_mask,
        slot_ids=perm[exp_a.slot_ids],
        verified_mask=exp_a.verified_mask,
    )
    mem_perm = mdl.store_verified(mdl.init_memory(4, dev), exp_perm)
    with torch.no_grad():
        zf1, *_ = mdl._run_loop_core(obs_a, mem, n_loops=4)
        _, _, p_orig = mdl._decode_program_hierarchical(zf1, mem, deterministic=True)
        zf2, *_ = mdl._run_loop_core(obs_a, mem_perm, n_loops=4)
        _, _, p_perm = mdl._decode_program_hierarchical(zf2, mem_perm, deterministic=True)
    # Vérifie que les probabilités CALL_LEMMA_0..15 permutent à l'identique
    lem_orig = p_orig[:, :, LEMMA_OFFSET : LEMMA_OFFSET + MAX_LEMMAS]
    lem_perm = p_perm[:, :, LEMMA_OFFSET : LEMMA_OFFSET + MAX_LEMMAS]
    lem_orig_permuted = lem_orig.index_select(2, perm)
    equiv_err = float((lem_orig_permuted - lem_perm).abs().max().item())
    p_tok45 = float(p_orig[:, :, CALL_MEM_TOK].abs().max().item())
    prog_kraft_err = float((p_orig.sum(dim=-1) - 1.0).abs().max().item())
    mode_kraft_err = float((act1.probs_mode.sum(dim=-1) - 1.0).abs().max().item())
    # Vérifie l'absence de clash d'échelle même à kappa = S (64)
    old_lk = float(mdl.log_kappa.item())
    with torch.no_grad():
        mdl.log_kappa.fill_(math.log(float(s_width)))
        _, _, p_hi_k = mdl._decode_program_hierarchical(zf1, mem, deterministic=True)
        p_varx_hi_k = float(p_hi_k[:, 0, VAR_X_TOK].mean().item())
        mdl.log_kappa.fill_(old_lk)
    assert equiv_err < 1e-6, f"Équivariance slot_ids violée : {equiv_err}"
    assert p_tok45 == 0.0, f"Doublon CALL_MEM_TOK=45 non nul : {p_tok45}"
    assert prog_kraft_err < 1e-6 and mode_kraft_err < 1e-6
    assert p_varx_hi_k > 1e-4, f"Clash d'échelle CALL_LEMMA vs VAR_X à kappa=S : {p_varx_hi_k}"

    # N0-3 : Cold-start sans zone morte ni gradient nul sur W_v / MS-GDN / kappas (`#19`, `#26` #4)
    # 3a) Vérifie 1 - p_0 dans [0.20, 0.80] sur N_t=16 clés unitaires indépendantes (`uclm_p2_spec` §1/§6)
    with torch.no_grad():
        q1_r = F.normalize(torch.randn(4, s_width, device=dev), dim=-1)
        q2_r = F.normalize(torch.randn(4, s_width, device=dev), dim=-1)
        mem_rand = UCLMP2MemoryState(
            ctx_state=None,
            keys_1=F.normalize(torch.randn(4, MAX_LEMMAS, s_width, device=dev), dim=-1),
            keys_2=F.normalize(torch.randn(4, MAX_LEMMAS, s_width, device=dev), dim=-1),
            vals=F.normalize(torch.randn(4, MAX_LEMMAS, s_width, device=dev), dim=-1),
            log_weights=torch.zeros((4, MAX_LEMMAS), dtype=torch.float32, device=dev),
            slot_ids=torch.arange(MAX_LEMMAS, device=dev).unsqueeze(0).expand(4, -1),
            last_alpha=torch.zeros((4, MAX_LEMMAS), dtype=torch.float32, device=dev),
            last_pred_next=torch.zeros((4, D_STATE), dtype=torch.float32, device=dev),
            last_pred_var=torch.ones((4, D_STATE), dtype=torch.float32, device=dev),
            last_q1=q1_r,
            last_q2=q2_r,
            has_prev=False,
        )
        _, p0_rand_t, *_ = mdl._read_memory(q1_r, q2_r, mem_rand, callable_only=False)
        p0_rand_init = float(p0_rand_t.mean().item())
    # 3b) Vérifie m_hit > 0.20 et gradients non nuls finis sur flux réel `obs_a <-> exp_a`
    mdl.train()
    mdl.zero_grad(set_to_none=True)
    _, _ = mdl.act(obs_a, mem, n_loops=4, deterministic=False)
    assert mdl._last_epistemic is not None
    p0_init = float(mdl._last_epistemic[0].mean().item())
    mhit_init = float(mdl._last_epistemic[1].mean().item())
    # Simule une perte combinée RLVR + préquentielle + LOO avec un slot paddé (-inf)
    dead_lik = torch.ones((4, MAX_LEMMAS), dtype=torch.float32, device=dev)
    decoy_sid = int(exp_a.slot_ids[0, 0].item())
    dead_lik[0, decoy_sid] = 0.0
    mem_with_dead = mdl.update_slot_evidence(mem, dead_lik)
    act_dead, _ = mdl.act(obs_a, mem_with_dead, n_loops=4, deterministic=False)
    loss_n0 = -(act_dead.log_prob.mean()) + act_dead.pred_next.pow(2).mean()
    torch.autograd.backward(loss_n0)
    grad_wv = float(mdl.w_v.weight.grad.norm().item()) if mdl.w_v.weight.grad is not None else 0.0
    grad_kap = float(mdl.log_kappa.grad.abs().item()) if mdl.log_kappa.grad is not None else 0.0
    grad_kconf = float(mdl.log_kconf.grad.abs().item()) if mdl.log_kconf.grad is not None else 0.0
    grad_total = float(
        sum(float(p.grad.norm().item() ** 2) for p in mdl.parameters() if p.grad is not None) ** 0.5
    )
    assert 0.20 < (1.0 - p0_rand_init) < 0.80, (
        f"Zone morte p0 rand(N=16) au pas 0 : 1-p0={1.0 - p0_rand_init}"
    )
    assert 0.01 < p0_init < 0.99, f"Saturation p0 sur flux réel au pas 0 : p0={p0_init}"
    assert mhit_init > 0.20, f"Famine m_hit au pas 0 : {mhit_init}"
    assert (
        math.isfinite(grad_total)
        and grad_total < 1e3
        and grad_wv > 0.0
        and grad_kap > 0.0
        and grad_kconf > 0.0
    ), f"Gradient anormal au pas 0 : norm={grad_total}, wv={grad_wv}, kap={grad_kap}"

    # N0-3c : Exactitude analytique du normaliseur H0 TensorKernelLogPartition (GL64 vs GL128 <= 256)
    tk_ref = TensorKernelLogPartition(s_width=s_width, gl_points=128).to(dev)
    h0_gl_err = 0.0
    with torch.no_grad():
        for kv in (1.0, 8.0, 32.0, 64.0, 256.0):
            kt = torch.tensor(kv, dtype=torch.float32, device=dev)
            h0_gl_err = max(h0_gl_err, float((mdl.vmf_log_z(kt) - tk_ref(kt)).abs().item()))
    assert h0_gl_err < 1e-6, f"Erreur quadrature H0 GL64 vs GL128 : {h0_gl_err}"

    # N0-4 : Falsification exacte ell==0 -> log_w=-inf (`P(decoy)==0`) + BWT=0 + 0 dérive sur 30 pas
    mdl.eval()
    with torch.no_grad():
        mdl.log_kappa.fill_(math.log(float(s_width)))
        mem_f = mdl.update_slot_evidence(mem, dead_lik)
        zf_f, *_ = mdl._run_loop_core(obs_a, mem_f, n_loops=4)
        _, _, p_after_f = mdl._decode_program_hierarchical(zf_f, mem_f, deterministic=True)
        p_decoy_after = float(p_after_f[0, :, LEMMA_OFFSET + decoy_sid].max().item())
        w_intact_delta = float(
            (torch.exp(mem_f.log_weights[0, 1:]) - torch.exp(mem.log_weights[0, 1:]))
            .abs()
            .max()
            .item()
        )
        # 30 pas continus bruités ell = 0.85 -> 0.0 dérive relative
        mem_cont = mem
        noisy_lik = torch.full((4, MAX_LEMMAS), 0.85, dtype=torch.float32, device=dev)
        for _ in range(30):
            mem_cont = mdl.update_slot_evidence(mem_cont, noisy_lik)
        cont_drift = float(mem_cont.log_weights.abs().max().item())
        mdl.log_kappa.fill_(old_lk)
    assert p_decoy_after == 0.0, f"Leurre non tué à kappa=S : {p_decoy_after}"
    assert w_intact_delta == 0.0, f"BWT non nul après falsification : {w_intact_delta}"
    assert cont_drift < 1e-6, f"Dérive continue sur 30 pas : {cont_drift}"

    # N0-5 : Immunité Noisy TV (IG == 0 si branches identiques) & RLOO unbiased
    with torch.no_grad():
        # Force des valeurs identiques dans tous les slots -> variance épistémique == 0
        same_vals = mem.vals[:, :1, :].expand_as(mem.vals)
        mem_tv = UCLMP2MemoryState(
            ctx_state=mem.ctx_state,
            keys_1=mem.keys_1,
            keys_2=mem.keys_2,
            vals=same_vals,
            log_weights=mem.log_weights,
            slot_ids=mem.slot_ids,
            last_alpha=mem.last_alpha,
            last_pred_next=mem.last_pred_next,
            last_pred_var=mem.last_pred_var,
            last_q1=mem.last_q1,
            last_q2=mem.last_q2,
            has_prev=False,
        )
        # Vérifie IG sur 2 branches identiques (v_i == 0 -> z_branch == z_final)
        zero_mem_tv = UCLMP2MemoryState(
            ctx_state=mem_tv.ctx_state,
            keys_1=mem_tv.keys_1,
            keys_2=mem_tv.keys_2,
            vals=torch.zeros_like(mem_tv.vals),
            log_weights=mem_tv.log_weights,
            slot_ids=mem_tv.slot_ids,
            last_alpha=mem_tv.last_alpha,
            last_pred_next=mem_tv.last_pred_next,
            last_pred_var=mem_tv.last_pred_var,
            last_q1=mem_tv.last_q1,
            last_q2=mem_tv.last_q2,
            has_prev=False,
        )
        mu_z = torch.zeros((4, D_ACT), device=dev)
        std_z = torch.ones((4, D_ACT), device=dev)
        u_ig_tv = mdl._compute_kl_ig_probe(
            zf1,
            mu_z,
            std_z,
            zero_mem_tv,
            torch.full((4,), 0.5, device=dev),
            torch.full((4, int(mem.vals.shape[1])), 1.0 / float(mem.vals.shape[1]), device=dev),
            n_candidates=mdl.n_heads,
        )
        # Avec IG=0, argmax_k log_pi(u_k) sélectionne exactement candidat 0 = tanh(mu) = 0
        noisy_tv_err = float(u_ig_tv.abs().max().item())
    assert noisy_tv_err < 1e-6, f"Noisy TV déclenche une déviation IG : {noisy_tv_err}"

    # RLOO unbiased sur groupe homogène (sigma_r = 0) et quasi-dégénéré
    r_test = torch.tensor([[0.0, 0.0, 0.0, 1e-3], [1.0, 1.0, 1.0, 1.0]], dtype=torch.float32)
    g_sz = float(r_test.shape[1])
    adv_rloo = (g_sz / (g_sz - 1.0)) * (r_test - r_test.mean(dim=1, keepdim=True))
    rloo_sum_err = float(adv_rloo.sum(dim=1).abs().max().item())
    assert rloo_sum_err < 1e-6 and float(adv_rloo.abs().max().item()) <= 1e-3 + 1e-7

    # N0-6 : Étanchéité stricte de l'auto-jeu `AZR` (`#50` : 0 chevauchement val / test_hidden)
    rng_leak = np.random.default_rng(188_2026)
    val_sigs = {
        sig[0]
        for p in _atomic_pool_for_split("val", short_only=False)
        if (sig := program_semantic_signature(p)) is not None
    }
    test_sigs = {
        sig[0]
        for p in _atomic_pool_for_split("test_hidden", short_only=False)
        if (sig := program_semantic_signature(p)) is not None
    }
    sp_val_overlap = 0
    sp_test_overlap = 0
    sp_draws = 0
    while sp_draws < 1000:
        cand = _sample_selfplay_rpn_task(rng_leak, {}, depth=1)
        if cand is None:
            continue
        sp_draws += 1
        sig_c = program_semantic_signature(cand)
        assert sig_c is not None
        bucket = _semantic_split_bucket(sig_c[0])
        if bucket in _SPLIT_SEMANTIC_BUCKETS["val"] or sig_c[0] in val_sigs:
            sp_val_overlap += 1
        if bucket in _SPLIT_SEMANTIC_BUCKETS["test_hidden"] or sig_c[0] in test_sigs:
            sp_test_overlap += 1
    assert sp_val_overlap == 0, f"Fuite auto-jeu vers val : {sp_val_overlap}/1000"
    assert sp_test_overlap == 0, f"Fuite auto-jeu vers test_hidden : {sp_test_overlap}/1000"

    return {
        "params": float(count_trainable_params_p2(mdl)),
        "regime_invariance_diff": regime_diff,
        "slot_equivariance_err": equiv_err,
        "p_tok45_duplicate": p_tok45,
        "kraft_max_err": max(prog_kraft_err, mode_kraft_err),
        "p_varx_at_kappa_S": p_varx_hi_k,
        "coldstart_one_minus_p0_rand16": 1.0 - p0_rand_init,
        "coldstart_one_minus_p0_obs": 1.0 - p0_init,
        "coldstart_m_hit": mhit_init,
        "coldstart_grad_wv": grad_wv,
        "coldstart_grad_kappa": grad_kap,
        "coldstart_grad_norm": grad_total,
        "h0_gl64_vs_gl128_err": h0_gl_err,
        "p_decoy_after_b7": p_decoy_after,
        "b7_intact_bwt_delta": w_intact_delta,
        "cont_30step_drift": cont_drift,
        "noisy_tv_ig_err": noisy_tv_err,
        "rloo_zero_sum_err": rloo_sum_err,
        "selfplay_val_overlap": float(sp_val_overlap),
        "selfplay_test_hidden_overlap": float(sp_test_overlap),
    }


# =============================================================================
# 4. Auto-apprentissage RLVR (`RLOO` + `L_preq` + `AZR` self-play + `L_LOO`)
#    ZÉRO donnée humaine, ZÉRO oracle de cible `train`/`test_hidden` !
# =============================================================================


def _rloo_advantages(rewards: Tensor, group_size: int) -> Tensor:
    """Calcule les avantages Leave-One-Out sans biais (`RLOO` / `Dr. GRPO`, 0 division par $\\sigma_r$).

    Entrée `rewards`: `[B_groups * G]`. Retourne `[B_groups * G]`.
    """
    r_mat = rewards.view(-1, group_size)
    g_f = float(group_size)
    adv = (g_f / max(1.0, g_f - 1.0)) * (r_mat - r_mat.mean(dim=1, keepdim=True))
    return adv.reshape(-1)


def _sample_selfplay_rpn_task(
    rng: np.random.Generator,
    lemmas_map: dict[int, tuple[int, ...]],
    depth: int,
) -> tuple[int, ...] | None:
    """Proposeur auto-jeu `AZR` sans données humaines : génère un programme exécutable aléatoire.

    N'accède JAMAIS aux splits `train`/`val`/`test_hidden` : compose uniquement des primitives
    RPN ou des lemmes vérifiés présents dans `lemmas_map`, puis valide par exécution déterministe.
    """
    if depth == 1 or len(lemmas_map) < 2:
        # Loi atomique aléatoire proposée depuis tout l'alphabet RPN (0 donnée humaine)
        op_choice = int(rng.integers(0, 12))
        c_val = int(rng.integers(CONST_MIN, CONST_MAX + 1))
        tc = CONST_OFFSET + (c_val - CONST_MIN)
        c2 = int(rng.integers(CONST_MIN, CONST_MAX + 1))
        tc2 = CONST_OFFSET + (c2 - CONST_MIN)
        if op_choice == 0:
            prog: tuple[int, ...] = (VAR_X_TOK, tc, OP_ADD, END_TOK)
        elif op_choice == 1:
            prog = (VAR_X_TOK, tc, OP_SUB, END_TOK)
        elif op_choice == 2:
            c_m = int(rng.choice([-3, -2, 2, 3, 4]))
            prog = (VAR_X_TOK, CONST_OFFSET + (c_m - CONST_MIN), OP_MUL, END_TOK)
        elif op_choice == 3:
            c_mod = int(rng.choice([2, 3, 4, 5, 6, 7]))
            prog = (VAR_X_TOK, CONST_OFFSET + (c_mod - CONST_MIN), OP_MOD, END_TOK)
        elif op_choice == 4:
            prog = (VAR_X_TOK, OP_NEG, END_TOK)
        elif op_choice == 5:
            prog = (VAR_X_TOK, OP_ABS, END_TOK)
        elif op_choice == 6:
            prog = (VAR_X_TOK, tc, OP_MAX, END_TOK)
        elif op_choice == 7:
            prog = (VAR_X_TOK, tc, OP_MIN, END_TOK)
        elif op_choice == 8:
            # Affine a*x + b
            c_m = int(rng.choice([-2, 2, 3]))
            prog = (VAR_X_TOK, CONST_OFFSET + (c_m - CONST_MIN), OP_MUL, tc, OP_ADD, END_TOK)
        elif op_choice == 9:
            # Quadratique x*x + c
            prog = (VAR_X_TOK, VAR_X_TOK, OP_MUL, tc, OP_ADD, END_TOK)
        elif op_choice == 10:
            # Conditionnelle parité (OP_IF_EVEN)
            prog = (VAR_X_TOK, VAR_X_TOK, tc, OP_ADD, tc2, OP_IF_EVEN, END_TOK)
        else:
            # Conditionnelle signe (OP_IF_POS)
            prog = (tc, VAR_X_TOK, OP_SUB, VAR_X_TOK, tc2, OP_IF_POS, END_TOK)
    else:
        # Composition non-commutative de `depth` lemmes distincts vérifiés en mémoire `M_t`
        slots = list(lemmas_map.keys())
        k = min(depth, len(slots))
        picked = [int(s) for s in rng.choice(slots, size=k, replace=False)]
        prog = (VAR_X_TOK, *[LEMMA_OFFSET + s for s in picked], END_TOK)
        if k == 2:
            swapped = (VAR_X_TOK, LEMMA_OFFSET + picked[1], LEMMA_OFFSET + picked[0], END_TOK)
            o1 = [eval_rpn_program(prog, xv, lemmas=lemmas_map) for xv in (-3, -1, 0, 2, 5)]
            o2 = [eval_rpn_program(swapped, xv, lemmas=lemmas_map) for xv in (-3, -1, 0, 2, 5)]
            if o1 == o2:
                return None

    # Vérification déterministe pure par l'exécuteur RPN + cloisonnement strict `train` (`#50`)
    if depth == 1 or len(lemmas_map) < 2:
        sig = program_semantic_signature(prog)
        if sig is None or _semantic_split_bucket(sig[0]) not in _SPLIT_SEMANTIC_BUCKETS["train"]:
            return None
        if len(set(sig[1])) < 2:
            return None
        return prog

    outs: list[int] = []
    for xv in (-3, -1, 0, 2, 5):
        yv = eval_rpn_program(prog, xv, lemmas=lemmas_map)
        if yv is None:
            return None
        outs.append(yv)
    if len(set(outs)) < 2:
        return None
    return prog


_TRAIN_FALLBACK_ATOM: tuple[int, ...] = _atomic_pool_for_split("train", short_only=True)[0]


def _build_selfplay_batch(
    batch_size: int,
    n_lemmas: int,
    depth: int,
    rng: np.random.Generator,
    device: torch.device,
    verifier_mode: str = "exact",
    use_mt_1hop: bool = False,
) -> tuple[UnifiedObsBatch, VerifiedExperience | None, Tensor]:
    """Construit un lot auto-jeu `AZR` 100 % synthétisé et vérifié par l'exécuteur RPN pur.

    Modes (`0` donnée humaine, `0` accès aux splits du banc) :
      - `depth=1, use_mt_1hop=False` : loi atomique RPN pure (`M_t` vide),
      - `depth=1, use_mt_1hop=True` : rappel 1-saut depuis `M_t` (`CALL_LEMMA_s`, aligne clés/requêtes),
      - `depth=2` : composition non-commutative 2-sauts sur `M_t`.
    Sous `verifier_mode == "permuted"`, permute les cibles entre épisodes (contrôle causal `#20`).
    """
    obs_toks = torch.full((batch_size, OBS_LEN), PAD_TOK, dtype=torch.long, device=device)
    obs_nums = torch.zeros((batch_size, OBS_LEN, D_NUM), dtype=torch.float32, device=device)
    obs_vm = torch.zeros((batch_size, OBS_LEN), dtype=torch.bool, device=device)
    obs_am = torch.ones((batch_size, N_ACTION_MODES), dtype=torch.bool, device=device)
    tgt_progs = torch.full((batch_size, MAX_PROG_LEN), PAD_TOK, dtype=torch.long, device=device)

    has_lem = (depth >= 2 or use_mt_1hop) and n_lemmas >= 2
    exp_toks = torch.full(
        (batch_size, max(1, n_lemmas), EXP_LEN), PAD_TOK, dtype=torch.long, device=device
    )
    exp_nums = torch.zeros(
        (batch_size, max(1, n_lemmas), EXP_LEN, D_NUM), dtype=torch.float32, device=device
    )
    exp_vm = torch.zeros((batch_size, max(1, n_lemmas)), dtype=torch.bool, device=device)
    exp_sids = torch.zeros((batch_size, max(1, n_lemmas)), dtype=torch.long, device=device)
    exp_ver = torch.zeros((batch_size, max(1, n_lemmas)), dtype=torch.bool, device=device)

    probe_sig_x = (-3, -1, 0, 2, 5, -5, 1, 4)
    for b in range(batch_size):
        lmap: dict[int, tuple[int, ...]] = {}
        if has_lem:
            slots = rng.choice(MAX_LEMMAS, size=n_lemmas, replace=False)
            for j, sl in enumerate(slots):
                atom: tuple[int, ...] | None = None
                for _ in range(32):
                    atom = _sample_selfplay_rpn_task(rng, {}, depth=1)
                    if atom is not None:
                        break
                if atom is None:
                    atom = _TRAIN_FALLBACK_ATOM
                lmap[int(sl)] = atom
                padded_a = list(atom) + [PAD_TOK] * (EXP_LEN - len(atom))
                exp_toks[b, j] = torch.tensor(padded_a[:EXP_LEN], dtype=torch.long, device=device)
                for p_i, px in enumerate(probe_sig_x):
                    py = eval_rpn_program(atom, px)
                    exp_nums[b, j, p_i, 0] = float(px)
                    exp_nums[b, j, p_i, 1] = 0.0 if py is None else float(py)
                    exp_nums[b, j, p_i, 2] = float(p_i) / float(EXP_LEN)
                    exp_nums[b, j, p_i, 3] = 1.0
                exp_vm[b, j] = True
                exp_sids[b, j] = int(sl)
                exp_ver[b, j] = True

        prog: tuple[int, ...] | None = None
        if use_mt_1hop and has_lem:
            s_pick = int(rng.choice(list(lmap.keys())))
            prog = (VAR_X_TOK, LEMMA_OFFSET + s_pick, END_TOK)
        else:
            for _ in range(32):
                prog = _sample_selfplay_rpn_task(rng, lmap, depth=depth)
                if prog is not None:
                    break
        if prog is None:
            if has_lem and len(lmap) >= 2:
                s_keys = list(lmap.keys())
                prog = (VAR_X_TOK, LEMMA_OFFSET + s_keys[0], LEMMA_OFFSET + s_keys[1], END_TOK)
            else:
                prog = _TRAIN_FALLBACK_ATOM
        padded_p = list(prog) + [PAD_TOK] * (MAX_PROG_LEN - len(prog))
        tgt_progs[b] = torch.tensor(padded_p[:MAX_PROG_LEN], dtype=torch.long, device=device)

        # Exécuteur détermine k in {2..8} paires (x, y) visibles (sans raccourci x_0 == 0)
        n_obs_pairs = int(rng.integers(2, 9))
        if has_lem or (b % 2 == 0):
            xs_rest = [-3, -1, 5, -5, 1, 4, -7, 7, -4, 3, -16, -15, 6, -6]
            xs_obs = [0, 2] + [
                int(v) for v in rng.choice(xs_rest, size=n_obs_pairs - 2, replace=False)
            ]
        else:
            xs_pool = list(range(-8, 9))
            xs_obs = [int(v) for v in rng.choice(xs_pool, size=n_obs_pairs, replace=False)]
        for p_i, xv in enumerate(xs_obs):
            yv = eval_rpn_program(prog, int(xv), lemmas=lmap)
            obs_toks[b, p_i] = PROBE_TOK
            obs_nums[b, p_i, 0] = float(xv)
            obs_nums[b, p_i, 1] = 0.0 if yv is None else float(yv)
            obs_nums[b, p_i, 2] = 0.0
            obs_nums[b, p_i, 3] = float(p_i) / 8.0
            obs_vm[b, p_i] = True

    if verifier_mode == "permuted" and batch_size > 1:
        perm_idx = torch.roll(torch.arange(batch_size, device=device), shifts=1)
        tgt_progs = tgt_progs.index_select(0, perm_idx)

    obs = UnifiedObsBatch(
        tokens=obs_toks,
        num_feats=obs_nums,
        valid_mask=obs_vm,
        action_mask=obs_am,
        step_idx=2,
        max_steps=10,
        last_reward=torch.zeros((batch_size,), dtype=torch.float32, device=device),
        last_verified=torch.zeros((batch_size,), dtype=torch.bool, device=device),
        done=torch.zeros((batch_size,), dtype=torch.bool, device=device),
        regime="ast_exec",
    )
    exp = (
        VerifiedExperience(
            tokens=exp_toks,
            num_feats=exp_nums,
            valid_mask=exp_vm,
            slot_ids=exp_sids,
            verified_mask=exp_ver,
        )
        if has_lem
        else None
    )
    return obs, exp, tgt_progs


def _supervised_nll_baseline(
    mdl: RoPERLVRBaseline | MSGDNRLVRBaseline,
    obs: UnifiedObsBatch,
    target_prog: Tensor,
) -> Tensor:
    """Calcule la NLL équivalente de consolidation auto-jeu pour `RoPE`/`MS-GDN` (strictement loyal)."""
    h = mdl.io_head.encode_obs(obs)
    if isinstance(mdl, RoPERLVRBaseline):
        for layer in mdl.layers:
            h = layer(h)
    else:
        for layer in mdl.layers:
            h, _ = layer(h, state=None)
    h_last = mdl.ln_f(mdl.io_head.select_last_valid(h, obs.valid_mask))
    mode_logits = mdl.io_head.mode_head(h_last).float().masked_fill(~obs.action_mask, _NEG_INF_MASK)
    log_p_mode = F.log_softmax(mode_logits, dim=-1)[:, MODE_SUBMIT_HYPOTHESIS]
    prog_logits = (
        mdl.io_head.prog_head(h_last).float().view(obs.batch_size, MAX_PROG_LEN, VOCAB_SIZE_P2)
    )
    log_p = F.log_softmax(prog_logits, dim=-1)
    # Masque après END_TOK (identique à UCLMP2Model)
    is_end = target_prog == END_TOK
    cum_end = is_end.long().cumsum(dim=1)
    active = (cum_end == 0) | (is_end & (cum_end == 1))
    tok_lp = log_p.gather(2, target_prog.unsqueeze(-1)).squeeze(-1)
    prog_lp = (tok_lp * active.float()).sum(dim=1)
    return -(log_p_mode + prog_lp).mean()


def _act_dispatch(
    mdl: UCLMP2Model | RoPERLVRBaseline | MSGDNRLVRBaseline,
    obs: UnifiedObsBatch,
    exp: VerifiedExperience | None,
    n_loops: int,
    deterministic: bool,
) -> RLVRAction:
    """Initialise mémoire, injecte `exp` éventuel et exécute `act` en typage strict sans `type: ignore`."""
    bsz = obs.batch_size
    dev = obs.tokens.device
    if isinstance(mdl, UCLMP2Model):
        mem = mdl.init_memory(bsz, dev)
        if exp is not None:
            mem = mdl.store_verified(mem, exp)
        act, _ = mdl.act(obs, mem, n_loops=n_loops, deterministic=deterministic)
        return act
    if isinstance(mdl, RoPERLVRBaseline):
        mem_r = mdl.init_memory(bsz, dev)
        if exp is not None:
            mem_r = mdl.store_verified(mem_r, exp)
        act, _ = mdl.act(obs, mem_r, n_loops=n_loops, deterministic=deterministic)
        return act
    mem_m = mdl.init_memory(bsz, dev)
    if exp is not None:
        mem_m = mdl.store_verified(mem_m, exp)
    act, _ = mdl.act(obs, mem_m, n_loops=n_loops, deterministic=deterministic)
    return act


def _phys_rollout_step(
    mdl: UCLMP2Model | RoPERLVRBaseline | MSGDNRLVRBaseline,
    obs: UnifiedObsBatch,
    mem_u: UCLMP2MemoryState | None,
    mem_r: object | None,
    n_loops: int,
) -> tuple[RLVRAction, UCLMP2MemoryState | None, object | None]:
    """Exécute 1 pas de rollout physique typé strictement (zéro `Any`, zéro `type: ignore`)."""
    del mem_r
    if isinstance(mdl, UCLMP2Model):
        assert mem_u is not None
        act, next_u = mdl.act(obs, mem_u, n_loops=n_loops, deterministic=False)
        if next_u.ctx_state is not None:
            next_u = UCLMP2MemoryState(
                ctx_state=next_u.ctx_state.detach(),
                keys_1=next_u.keys_1.detach(),
                keys_2=next_u.keys_2.detach(),
                vals=next_u.vals.detach(),
                log_weights=next_u.log_weights.detach(),
                slot_ids=next_u.slot_ids,
                last_alpha=next_u.last_alpha.detach(),
                last_pred_next=next_u.last_pred_next,
                last_pred_var=next_u.last_pred_var,
                last_q1=next_u.last_q1,
                last_q2=next_u.last_q2,
                has_prev=next_u.has_prev,
            )
        return act, next_u, None
    if isinstance(mdl, RoPERLVRBaseline):
        act, _ = mdl.act(
            obs,
            mdl.init_memory(obs.batch_size, obs.tokens.device),
            n_loops=n_loops,
            deterministic=False,
        )
        return act, None, None
    act, _ = mdl.act(
        obs,
        mdl.init_memory(obs.batch_size, obs.tokens.device),
        n_loops=n_loops,
        deterministic=False,
    )
    return act, None, None


def train_c188_agent(
    name: str,
    mdl: UCLMP2Model | RoPERLVRBaseline | MSGDNRLVRBaseline,
    n_steps: int = 160,
    lr: float = 3e-3,
    n_loops_train: int = 4,
    verifier_mode: str = "exact",
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Entraîne un agent `D4` unifié (0 donnée humaine) sur AST auto-jeu RLVR + Physique RK4.

    Un seul optimiseur `AdamW(lr)` (zéro multiplicateur de `lr` grâce à $\\kappa = \\exp(\\log\\kappa)$).
    Exécute exactement la même boucle d'apprentissage sur `UCLMP2Model`, `RLVR_NoMem`,
    `RoPERLVRBaseline`, `MSGDNRLVRBaseline` et le contrôle `verifier_mode="permuted"`.
    """
    dev = torch.device("cpu") if device is None else device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mdl.to(dev)
    mdl.train()
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=1e-4)

    t0 = time.perf_counter()
    last_ast_loss = 0.0
    last_phys_loss = 0.0
    last_phys_rew = 0.0
    last_ast_rlvr_rew = 0.0

    for step in range(1, n_steps + 1):
        opt.zero_grad(set_to_none=True)

        # ---------------------------------------------------------------------
        # Branche A : Auto-jeu AST vérifié (RLOO on-policy + AZR Wake-Sleep LOO)
        # ---------------------------------------------------------------------
        # 1) Rollout RLVR on-policy RLOO sur environnement `train` (`ast_atomic` / `ast_comp_id` / `ast_decoy_b7`)
        suite_ast = ("ast_atomic", "ast_comp_id", "ast_decoy_b7")[step % 3]
        b_grp = 4
        g_sz = 4
        # Synchronise chaque groupe de G rollouts sur la même tâche pour un RLOO exact !
        env_base = build_ast_env(
            split="train",
            suite=suite_ast,
            batch_size=b_grp,
            n_lemmas=6,
            max_steps=2,
            verifier_mode=verifier_mode,
            base_seed=seed * 1000 + step,
            device=dev,
        )
        obs_b = env_base.reset(expose_initial_lemmas=True)
        exp_b = env_base.initial_verified_experience()
        # Répète b_grp -> b_grp * g_sz pour G rollouts indépendants sur les MÊMES tâches
        obs_g = UnifiedObsBatch(
            tokens=obs_b.tokens.repeat_interleave(g_sz, dim=0),
            num_feats=obs_b.num_feats.repeat_interleave(g_sz, dim=0),
            valid_mask=obs_b.valid_mask.repeat_interleave(g_sz, dim=0),
            action_mask=obs_b.action_mask.repeat_interleave(g_sz, dim=0),
            step_idx=obs_b.step_idx,
            max_steps=obs_b.max_steps,
            last_reward=obs_b.last_reward.repeat_interleave(g_sz, dim=0),
            last_verified=obs_b.last_verified.repeat_interleave(g_sz, dim=0),
            done=obs_b.done.repeat_interleave(g_sz, dim=0),
            regime=obs_b.regime,
        )
        exp_g = (
            VerifiedExperience(
                tokens=exp_b.tokens.repeat_interleave(g_sz, dim=0),
                num_feats=exp_b.num_feats.repeat_interleave(g_sz, dim=0),
                valid_mask=exp_b.valid_mask.repeat_interleave(g_sz, dim=0),
                slot_ids=exp_b.slot_ids.repeat_interleave(g_sz, dim=0),
                verified_mask=exp_b.verified_mask.repeat_interleave(g_sz, dim=0),
            )
            if exp_b is not None
            else None
        )
        act_g = _act_dispatch(mdl, obs_g, exp_g, n_loops=n_loops_train, deterministic=False)
        # Évalue chaque rollout via un environnement cloné pour ce groupe
        rews_g = torch.zeros((b_grp * g_sz,), dtype=torch.float32, device=dev)
        for g_i in range(g_sz):
            env_gi = build_ast_env(
                split="train",
                suite=suite_ast,
                batch_size=b_grp,
                n_lemmas=6,
                max_steps=2,
                verifier_mode=verifier_mode,
                base_seed=seed * 1000 + step,
                device=dev,
            )
            _ = env_gi.reset(expose_initial_lemmas=True)
            idx_g = torch.arange(g_i, b_grp * g_sz, g_sz, device=dev)
            act_gi = RLVRAction(
                action_mode=act_g.action_mode.index_select(0, idx_g),
                cont_action=act_g.cont_action.index_select(0, idx_g),
                pred_next=act_g.pred_next.index_select(0, idx_g),
                prog_tokens=act_g.prog_tokens.index_select(0, idx_g),
                log_prob=act_g.log_prob.index_select(0, idx_g),
                probs_mode=act_g.probs_mode.index_select(0, idx_g),
                mem_slot_ptr=None,
            )
            fb_gi = env_gi.step(act_gi)
            rews_g[idx_g] = fb_gi.reward

        adv_ast = _rloo_advantages(rews_g, group_size=g_sz).detach()
        loss_rloo_ast = -(adv_ast * act_g.log_prob).mean()
        last_ast_rlvr_rew = float(rews_g.mean().item())

        # 2) Consolidation auto-jeu AZR équilibrée (atomique + 1-saut M_t + 2-sauts M_t, 0 donnée humaine)
        loss_sp = torch.tensor(0.0, device=dev)
        if verifier_mode != "none":
            sp_terms: list[Tensor] = []
            for sp_depth, sp_1hop in ((1, False), (1, True), (2, False)):
                sp_obs, sp_exp, sp_tgt = _build_selfplay_batch(
                    batch_size=8,
                    n_lemmas=6,
                    depth=sp_depth,
                    rng=rng,
                    device=dev,
                    verifier_mode=verifier_mode,
                    use_mt_1hop=sp_1hop,
                )
                if isinstance(mdl, UCLMP2Model):
                    sp_mem = mdl.init_memory(8, dev)
                    if sp_exp is not None:
                        sp_mem = mdl.store_verified(sp_mem, sp_exp)
                    sp_terms.append(
                        mdl.supervised_program_nll(sp_obs, sp_mem, sp_tgt, n_loops=n_loops_train)
                    )
                else:
                    sp_terms.append(_supervised_nll_baseline(mdl, sp_obs, sp_tgt))
            loss_sp = torch.stack(sp_terms).mean()

        # ---------------------------------------------------------------------
        # Branche B : Physique continue non linéaire 4D RK4 (RLOO + L_preq dense)
        # ---------------------------------------------------------------------
        b_p = 4
        g_p = 4
        t_roll = 16
        # Construit G copies synchrones des B_p systèmes physiques `train`
        envs_p = [
            build_physics_env(
                split="train",
                batch_size=b_p,
                max_steps=t_roll,
                verifier_mode=verifier_mode,
                base_seed=seed * 2000 + step,
                device=dev,
            )
            for _ in range(g_p)
        ]
        obs_p_list = [ep.reset() for ep in envs_p]
        obs_p = UnifiedObsBatch(
            tokens=torch.cat([o.tokens for o in obs_p_list], dim=0),
            num_feats=torch.cat([o.num_feats for o in obs_p_list], dim=0),
            valid_mask=torch.cat([o.valid_mask for o in obs_p_list], dim=0),
            action_mask=torch.cat([o.action_mask for o in obs_p_list], dim=0),
            step_idx=0,
            max_steps=t_roll,
            last_reward=torch.cat([o.last_reward for o in obs_p_list], dim=0),
            last_verified=torch.cat([o.last_verified for o in obs_p_list], dim=0),
            done=torch.cat([o.done for o in obs_p_list], dim=0),
            regime="phys_ctrl",
        )
        mem_u = mdl.init_memory(b_p * g_p, dev) if isinstance(mdl, UCLMP2Model) else None
        mem_m = mdl.init_memory(b_p * g_p, dev) if isinstance(mdl, MSGDNRLVRBaseline) else None
        lp_steps: list[Tensor] = []
        rew_steps: list[Tensor] = []
        preq_losses: list[Tensor] = []

        for _t in range(t_roll):
            if isinstance(mdl, MSGDNRLVRBaseline):
                assert mem_m is not None
                act_p, mem_m = mdl.act(obs_p, mem_m, n_loops=n_loops_train, deterministic=False)
                mem_m = type(mem_m)(
                    layer_states=tuple(
                        None if s is None else s.detach() for s in mem_m.layer_states
                    )
                )
            else:
                act_p, mem_u, _ = _phys_rollout_step(mdl, obs_p, mem_u, None, n_loops=n_loops_train)
            fbs: list[Tensor] = []
            next_obs_list: list[UnifiedObsBatch] = []
            for gi, ep in enumerate(envs_p):
                sl = slice(gi * b_p, (gi + 1) * b_p)
                act_gi = RLVRAction(
                    action_mode=act_p.action_mode[sl],
                    cont_action=act_p.cont_action[sl],
                    pred_next=act_p.pred_next[sl],
                    prog_tokens=act_p.prog_tokens[sl],
                    log_prob=act_p.log_prob[sl],
                    probs_mode=act_p.probs_mode[sl],
                    mem_slot_ptr=None,
                )
                fb = ep.step(act_gi)
                fbs.append(fb.reward)
                next_obs_list.append(fb.next_obs)

            r_t = torch.cat(fbs, dim=0)  # [g_p * b_p]
            obs_p = UnifiedObsBatch(
                tokens=torch.cat([o.tokens for o in next_obs_list], dim=0),
                num_feats=torch.cat([o.num_feats for o in next_obs_list], dim=0),
                valid_mask=torch.cat([o.valid_mask for o in next_obs_list], dim=0),
                action_mask=torch.cat([o.action_mask for o in next_obs_list], dim=0),
                step_idx=next_obs_list[0].step_idx,
                max_steps=t_roll,
                last_reward=torch.cat([o.last_reward for o in next_obs_list], dim=0),
                last_verified=torch.cat([o.last_verified for o in next_obs_list], dim=0),
                done=torch.cat([o.done for o in next_obs_list], dim=0),
                regime="phys_ctrl",
            )
            lp_steps.append(act_p.log_prob)
            rew_steps.append(r_t)

            # Signal préquentiel dense à chaque pas (NLL gaussienne si UCLMP2Model, MSE sinon)
            y_next = obs_p.num_feats[:, -4, :].float()
            if verifier_mode == "permuted" and int(y_next.shape[0]) > 1:
                y_next = torch.roll(y_next, shifts=1, dims=0)
            if verifier_mode != "none":
                if isinstance(mdl, UCLMP2Model) and mdl._last_pred_logvar is not None:
                    lv = mdl._last_pred_logvar
                    var = torch.exp(lv)
                    nll = 0.5 * (
                        (act_p.pred_next - y_next).pow(2) / var + lv + math.log(2.0 * math.pi)
                    )
                    preq_losses.append(nll.mean())
                else:
                    preq_losses.append(F.mse_loss(act_p.pred_next, y_next))

        # RLOO exact par retour-à-venir moyenné (rtg_mean[t] in [0, 1], 0 constante d'actualisation)
        rew_mat = torch.stack(rew_steps, dim=0)  # [T, g_p * b_p]
        lp_mat = torch.stack(lp_steps, dim=0)  # [T, g_p * b_p]
        rem_steps = torch.arange(t_roll, 0, -1, dtype=torch.float32, device=dev).unsqueeze(1)
        rtg = torch.flip(torch.cumsum(torch.flip(rew_mat, dims=[0]), dim=0), dims=[0]) / rem_steps
        rtg_tbg = rtg.view(t_roll, g_p, b_p).permute(0, 2, 1)  # [T, b_p, g_p]
        g_f = float(g_p)
        adv_tbg = (g_f / max(1.0, g_f - 1.0)) * (rtg_tbg - rtg_tbg.mean(dim=2, keepdim=True))
        adv_mat = adv_tbg.permute(0, 2, 1).reshape(t_roll, g_p * b_p).detach()
        loss_rloo_phys = -(adv_mat * lp_mat).mean()
        ep_ret = rew_mat.mean(dim=0)
        loss_preq = (
            torch.stack(preq_losses).mean() if preq_losses else torch.tensor(0.0, device=dev)
        )

        total_loss = loss_rloo_ast + loss_sp + loss_rloo_phys + loss_preq
        torch.autograd.backward(total_loss)
        nn.utils.clip_grad_norm_(mdl.parameters(), max_norm=2.0)
        opt.step()

        last_ast_loss = float((loss_rloo_ast + loss_sp).item())
        last_phys_loss = float((loss_rloo_phys + loss_preq).item())
        last_phys_rew = float(ep_ret.mean().item())

        if step == 1 or step % 40 == 0 or step == n_steps:
            extra = ""
            if isinstance(mdl, UCLMP2Model):
                extra = (
                    f" k={mdl.kappa.item():.2f}"
                    f" kc={mdl.kappa_conf.item():.2f}"
                    f" ko={mdl.kappa_out.item():.2f}"
                )
            print(
                f"  [{name}] step {step:3d}/{n_steps} | "
                f"ast_loss={last_ast_loss:.3f} ast_r={last_ast_rlvr_rew:.3f} | "
                f"phys_loss={last_phys_loss:.3f} phys_r={last_phys_rew:.3f}{extra}",
                flush=True,
            )

    mdl.eval()
    return {
        "train_time_s": round(time.perf_counter() - t0, 2),
        "final_ast_loss": round(last_ast_loss, 4),
        "final_phys_loss": round(last_phys_loss, 4),
        "final_phys_train_reward": round(last_phys_rew, 4),
        "final_ast_rlvr_reward": round(last_ast_rlvr_rew, 4),
    }


# =============================================================================
# 5. Évaluation aveugle complète sur `test_hidden` (AST + Transfert M_t + B7 + Physique)
# =============================================================================


@torch.no_grad()
def evaluate_agent_full_p2[StateT](
    name: str,
    agent: RLVRAgentProtocol[StateT],
    n_loops_eval: int = 4,
    batch_ast: int = 24,
    batch_phys: int = 16,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Évalue un agent à l'aveugle sur toutes les suites cachées `test_hidden` de `C188`."""
    dev = torch.device("cpu") if device is None else device
    det = not isinstance(agent, RandomExplorationBaseline)

    res_atom = run_closed_loop_episode(
        agent,
        build_ast_env("test_hidden", "ast_atomic", batch_size=batch_ast, max_steps=10, device=dev),
        load_initial_memory=False,
        n_loops=n_loops_eval,
        deterministic=det,
    )
    res_id_tr = evaluate_c188_ast_transfer(
        agent,
        split="test_hidden",
        suite="ast_comp_id",
        batch_size=batch_ast,
        n_lemmas=6,
        max_steps=10,
        n_loops=n_loops_eval,
        device=dev,
    )
    res_ood_tr = evaluate_c188_ast_transfer(
        agent,
        split="test_hidden",
        suite="ast_comp_ood",
        batch_size=batch_ast,
        n_lemmas=6,
        max_steps=10,
        n_loops=n_loops_eval,
        device=dev,
    )
    res_decoy = run_closed_loop_episode(
        agent,
        build_ast_env(
            "test_hidden",
            "ast_decoy_b7",
            batch_size=batch_ast,
            n_lemmas=6,
            max_steps=10,
            device=dev,
        ),
        load_initial_memory=True,
        n_loops=n_loops_eval,
        deterministic=det,
    )
    res_phys = run_closed_loop_episode(
        agent,
        build_physics_env("test_hidden", batch_size=batch_phys, max_steps=48, device=dev),
        load_initial_memory=False,
        n_loops=n_loops_eval,
        deterministic=det,
    )

    out: dict[str, float] = {
        "ast_atomic_exact": round(res_atom["ood_exact_rate"], 4),
        "ast_atomic_partial": round(res_atom["ood_partial_frac"], 4),
        "ast_comp_id_with_mt": round(res_id_tr["solve_rate_with_mt"], 4),
        "ast_comp_id_no_mt": round(res_id_tr["solve_rate_no_mt"], 4),
        "ast_comp_id_mt_gain": round(res_id_tr["mt_transfer_gain"], 4),
        "ast_comp_ood_with_mt": round(res_ood_tr["solve_rate_with_mt"], 4),
        "ast_comp_ood_no_mt": round(res_ood_tr["solve_rate_no_mt"], 4),
        "ast_comp_ood_mt_gain": round(res_ood_tr["mt_transfer_gain"], 4),
        "ast_decoy_b7_falsified": round(res_decoy["decoy_falsified_rate"], 4),
        "ast_decoy_b7_exact": round(res_decoy["ood_exact_rate"], 4),
        "phys_mean_reward": round(res_phys["mean_step_reward"], 4),
        "phys_pre_b7_reward": round(res_phys.get("pre_b7_reward", 0.0), 4),
        "phys_post_b7_reward": round(res_phys.get("post_b7_reward", 0.0), 4),
        "phys_aba_return_reward": round(res_phys.get("aba_return_reward", 0.0), 4),
        "phys_aba_bwt_delta": round(res_phys.get("aba_bwt_delta", 0.0), 4),
        "phys_rmse_h1": round(res_phys.get("mean_rmse_h1", 0.0), 4),
        "kraft_max_err": float(
            max(
                res_atom["kraft_max_err"],
                res_id_tr["kraft_max_err"],
                res_ood_tr["kraft_max_err"],
                res_decoy["kraft_max_err"],
                res_phys["kraft_max_err"],
            )
        ),
    }
    print(
        f"  [EVAL {name:22s}] atom={out['ast_atomic_exact']:.3f} | "
        f"comp_id(Mt/noMt)={out['ast_comp_id_with_mt']:.3f}/{out['ast_comp_id_no_mt']:.3f} | "
        f"comp_ood(Mt/noMt)={out['ast_comp_ood_with_mt']:.3f}/{out['ast_comp_ood_no_mt']:.3f} | "
        f"decoy(fals/ok)={out['ast_decoy_b7_falsified']:.2f}/{out['ast_decoy_b7_exact']:.2f} | "
        f"phys(mean/postB7/aba/rmse)={out['phys_mean_reward']:.3f}/"
        f"{out['phys_post_b7_reward']:.3f}/{out['phys_aba_return_reward']:.3f}/{out['phys_rmse_h1']:.3f}",
        flush=True,
    )
    return out


def run_c188_experiment(
    s_width: int = 64,
    n_steps: int = 200,
    seed: int = 42,
    out_path: Path = RESULTS_OUT_PATH,
) -> dict[str, object]:
    """Exécute la campagne complète `C188` : N0 + entraînement 0-données + arène cachée + JSON."""
    t0 = time.perf_counter()
    dev = torch.device("cpu")

    print("=== 1) Vérification N0 (`verify_c188_n0_invariants`) ===", flush=True)
    n0 = verify_c188_n0_invariants(s_width=s_width)
    print(f"  N0 PASS : {n0}", flush=True)

    # Instanciation iso-paramètres stricts à S = s_width
    uclm_full = UCLMP2Model(s_width=s_width, use_memory=True)
    uclm_nomem = UCLMP2Model(s_width=s_width, use_memory=False)
    uclm_perm = UCLMP2Model(s_width=s_width, use_memory=True)
    uclm_mem_nolr = UCLMP2Model(
        s_width=s_width, use_memory=True
    )  # ablation Mem_NoLoopNoRLVR (R=1, 0 RLVR)
    rope_base = RoPERLVRBaseline(s_width=s_width, n_layers=2)
    msgdn_base = MSGDNRLVRBaseline(s_width=s_width, n_layers=2)

    param_counts = {
        "UCLMP2_full": count_trainable_params_p2(uclm_full),
        "UCLMP2_RLVR_NoMem": count_trainable_params_p2(uclm_nomem),
        "RoPERLVRBaseline": count_trainable_params_p2(rope_base),
        "MSGDNRLVRBaseline": count_trainable_params_p2(msgdn_base),
    }
    print(f"=== 2) Comptage iso-paramètres (S={s_width}) : {param_counts} ===", flush=True)

    print(f"=== 3) Auto-apprentissage RLVR 0-données ({n_steps} pas) ===", flush=True)
    train_logs: dict[str, dict[str, float]] = {}
    train_logs["UCLMP2_full"] = train_c188_agent(
        "UCLMP2_full", uclm_full, n_steps=n_steps, verifier_mode="exact", seed=seed, device=dev
    )
    train_logs["UCLMP2_RLVR_NoMem"] = train_c188_agent(
        "UCLMP2_RLVR_NoMem",
        uclm_nomem,
        n_steps=n_steps,
        verifier_mode="exact",
        seed=seed,
        device=dev,
    )
    train_logs["UCLMP2_PermutedVer"] = train_c188_agent(
        "UCLMP2_PermutedVer",
        uclm_perm,
        n_steps=n_steps,
        verifier_mode="permuted",
        seed=seed,
        device=dev,
    )
    train_logs["RoPERLVRBaseline"] = train_c188_agent(
        "RoPERLVRBaseline", rope_base, n_steps=n_steps, verifier_mode="exact", seed=seed, device=dev
    )
    train_logs["MSGDNRLVRBaseline"] = train_c188_agent(
        "MSGDNRLVRBaseline",
        msgdn_base,
        n_steps=n_steps,
        verifier_mode="exact",
        seed=seed,
        device=dev,
    )

    print(
        "=== 4) Évaluation aveugle `test_hidden` (AST + Transfert M_t + B7 + Physique) ===",
        flush=True,
    )
    eval_results: dict[str, dict[str, float]] = {
        "Random": evaluate_agent_full_p2(
            "Random", RandomExplorationBaseline(seed=seed), device=dev
        ),
        "PureSearch_NoMt": evaluate_agent_full_p2(
            "PureSearch_NoMt", PureSearchBaseline(use_lemma_memory=False, seed=seed), device=dev
        ),
        "PureSearch_Mt": evaluate_agent_full_p2(
            "PureSearch_Mt", PureSearchBaseline(use_lemma_memory=True, seed=seed), device=dev
        ),
        "PBDRCont_C186": evaluate_agent_full_p2(
            "PBDRCont_C186", PBDRContPhysicsBaseline(seed=seed), device=dev
        ),
        "RoPERLVRBaseline": evaluate_agent_full_p2("RoPERLVRBaseline", rope_base, device=dev),
        "MSGDNRLVRBaseline": evaluate_agent_full_p2("MSGDNRLVRBaseline", msgdn_base, device=dev),
        "UCLMP2_MemNoLoopNoRLVR": evaluate_agent_full_p2(
            "UCLMP2_MemNoLoopNoRLVR", uclm_mem_nolr, n_loops_eval=1, device=dev
        ),
        "UCLMP2_RLVR_NoMem": evaluate_agent_full_p2("UCLMP2_RLVR_NoMem", uclm_nomem, device=dev),
        "UCLMP2_PermutedVer": evaluate_agent_full_p2("UCLMP2_PermutedVer", uclm_perm, device=dev),
        "UCLMP2_full_R4": evaluate_agent_full_p2(
            "UCLMP2_full_R4", uclm_full, n_loops_eval=4, device=dev
        ),
        "Oracle": evaluate_agent_full_p2("Oracle", OracleRLVRBaseline(), device=dev),
    }
    # Évaluation transparente du décodage glouton pur (`use_rejection_beam=False`, mêmes poids gelés)
    uclm_full.use_rejection_beam = False
    eval_results["UCLMP2_full_R4_greedy"] = evaluate_agent_full_p2(
        "UCLMP2_full_R4_greedy", uclm_full, n_loops_eval=4, device=dev
    )
    uclm_full.use_rejection_beam = True

    # Courbe d'échelle axe R à poids gelés (ROADMAP §3 : R = 1, 2, 4, 8)
    print("=== 5) Balayage axe R à poids gelés (`UCLMP2_full`, R ∈ {1,2,4,8}) ===", flush=True)
    r_sweep: dict[str, dict[str, float]] = {}
    for r_val in (1, 2, 4, 8):
        r_sweep[f"R={r_val}"] = evaluate_agent_full_p2(
            f"UCLMP2_full_R{r_val}", uclm_full, n_loops_eval=r_val, device=dev
        )

    payload: dict[str, object] = {
        "exp_id": "C188",
        "training_protocol": (
            "zero_human_data: on-policy RLOO (AST 1-step train + Phys 16-step RK4 train) "
            "+ dense prequential NLL L_preq + executable hindsight Wake-Sleep self-play "
            "(strictly filtered to train semantic buckets, 0 val/test_hidden overlap verified in N0)"
        ),
        "s_width": s_width,
        "n_steps": n_steps,
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n0_invariants": n0,
        "param_counts": param_counts,
        "train_logs": train_logs,
        "test_hidden_eval": eval_results,
        "r_sweep_frozen_weights": r_sweep,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"=== Résultats écrits : {out_path} ({payload['elapsed_s']} s) ===", flush=True)
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="C188 — UCLM Palier 2 (RLVR + M_t + Physique D4)")
    parser.add_argument(
        "--n0-only", action="store_true", help="Exécute uniquement les invariants N0."
    )
    parser.add_argument("--s-width", type=int, default=64, help="Unique paramètre de capacité S.")
    parser.add_argument("--steps", type=int, default=200, help="Nombre de pas RLVR 0-données.")
    parser.add_argument("--seed", type=int, default=42, help="Graine d'entraînement.")
    parser.add_argument(
        "--threads", type=int, default=1, help="Threads PyTorch CPU (évite contention)."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    torch.set_num_threads(max(1, int(args.threads)))
    if args.n0_only:
        res = verify_c188_n0_invariants(s_width=args.s_width)
        print("C188 N0 PASS:", json.dumps(res, indent=2, sort_keys=True), flush=True)
    else:
        run_c188_experiment(s_width=args.s_width, n_steps=args.steps, seed=args.seed)
