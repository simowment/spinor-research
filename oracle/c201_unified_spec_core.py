"""C201 — Cœur `UCLM` unifié homogène (`P7` + `P5` + `P10` + `P3`/`P9`, `MODEL_SPEC.md`).

Implémente **un seul** modèle homogène `UnifiedUCLMC201Model` (`UCLMC193Model` avec canal continu
généralisé `e_t = E_byte[b_t] + W_num · asinh(x_num_t)`, `0 if modality`, `Kraft = 1.0`,
scaling uniforme par la largeur `S`, `BWT = 0` par mémoire associative `vMF–GLRT` $\\mathcal{M}_t$)
et l'évalue via `oracle/spec_suite_harness.py` (`SpecModelAdapter`) :

  - **Représentation unifiée `vMF` sur $\\mathbb{S}^{S-1}$** : chaque flux (continu `[T_c, d_c]`
    paddé uniformément en `[x_pad, mask_pad]` `48D`, ou octets UTF-8 bruts `|V|=256`) traverse le
    **même** tronc `MS-GDN` + filtre rotatif multi-échelles + boucle autonome `R` + $\\mathcal{M}_t$
    (`slot_mask` excluant `BYTE_SENSOR=0` de $\\mathcal{M}_t$). Il produit :
      1. des vecteurs causaux locaux normalisés $\\hat{h}_t \\in \\mathbb{S}^{S-1}$ (via
         `_build_address_state`) permettant l'interaction tardive `vMF` non-commutative (`B4`,
         rappel 1-shot d'identifiants inédits sans aucun parseur) ;
      2. un résumé chronologique ordonné en 4 quarts $z \\in \\mathbb{S}^{S-1}$ (`w_z: 4S -> S`,
         scaling uniforme $O(S^2)$ `D4`, préserve la structure spatiale/temporelle et l'ordre `B4`).
  - **`P7` (Fusion Bayésienne Huber `B7` exacte)** : $P_{\\text{fused}}(c_i) \\propto P_s(c_i) \\cdot
    [(1 - \\epsilon) P_t(c_i) + \\epsilon / K]$ avec **un seul** scalaire de contamination $\\epsilon
    = \\sigma(\\theta_{\\text{corr}})$ calibré sur `train` (`0 if modality`). Préserve 100 % du
    signal perceptif (pas de détournement de gradient par le texte), corrige les contrefactuels `B7`
    quand la perception est confiante, et s'appuie sur le texte quand le capteur est bruité.
  - **`P5` (Clarification `a_ask` VoI)** : la postérieure calibrée par température $P_t(y \\mid h)$
    applique exactement la règle VNM EVSI (`MODEL_SPEC.md` §3 : `argmax_a E[U(a)]` entre `answer`,
    `a_ask` à `-0.1` et `abstain` à `-0.25`, zéro mot-clé ni seuil câblé).
  - **`P10` (Découverte active OOD)** : version-space exact d'AST arithmétiques élémentaires (`R1`,
    longueur MDL) pondéré par le prior neural `log P_UCLM(expr | obs)` et sélection active de sondes
    par gain d'information espéré exact `x* = argmax_x H(Y | x, obs)` (`§3`), avec ablation.
  - **`P3 / P9` (Reformulations & Dialogues)** : alignement symétrique `vMF` sensible à l'ordre
    (`B4`) et prédiction générative d'octets UTF-8 bruts (`Kraft = 1.0`).
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import math
import random
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor, nn

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from oracle.c73_gdn_muon_prose import Muon2D
from oracle.c185_msshkda import MSSHKDALayer
from oracle.c189_lang_bench import BOS_BYTE, BYTE_VOCAB_SIZE
from oracle.c193_frontier_arena import (
    UCLMC193Model,
    _run_msshkda_layer_causal,
    build_c193_param_groups,
    count_active_and_total_params,
)
from oracle.spec_suite_harness import (
    DEFAULT_DATA_DIR,
    ClarificationScenario,
    ReformulationPair,
    SampleTrace,
    SpecModelAdapter,
    SpecSuiteSplit,
    VisionSample,
    _roc_auc,
    compile_p10_oracle,
    evaluate_p3_p9,
    evaluate_p5_clarification,
    evaluate_p7_multimodal,
    evaluate_p10_active_discovery,
    load_spec_suite_split,
    render_markdown_report,
)
from oracle.spec_suite_harness import (
    run_n0_checks as run_harness_n0_checks,
)

DEFAULT_JSON_OUT = _ROOT / "experiments" / "research" / "results" / "c201_unified_spec.json"
DEFAULT_MD_OUT = _ROOT / "outputs" / "c201_spec_report.md"

MAX_CONT_DIM: int = 24
D_NUM_C201: int = 2 * MAX_CONT_DIM  # [valeurs paddées (24), masque de présence (24)]
BYTE_SENSOR: int = 0
BYTE_SEP_FIELD: int = 30
BYTE_PAD: int = 32
_EPS: float = 1e-6

VISION_LABELS_FR: tuple[str, ...] = (
    "avion",
    "automobile",
    "oiseau",
    "chat",
    "cerf",
    "chien",
    "grenouille",
    "cheval",
    "bateau",
    "camion",
)
PHYSICS_LABELS_FR: tuple[str, ...] = ("amortissement faible", "amortissement fort")


def _set_seed(seed: int) -> None:
    """Fixe toutes les graines RNG pour reproductibilité stricte."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _backward(loss: Tensor) -> None:
    """Rétropropage une perte scalaire de façon compatible `mypy --strict`."""
    loss.backward()  # type: ignore[no-untyped-call]


def _as_int(val: object) -> int:
    assert isinstance(val, int | float | str)
    return int(val)


# ---------------------------------------------------------------------------
# 1. Empaquetage géométrique unifié (0 `if modality`)
# ---------------------------------------------------------------------------


def pack_continuous_rows(features: NDArray[np.float32] | None) -> NDArray[np.float32]:
    """Empaquette tout tenseur continu `[T_c, d_c]` (`d_c <= 24`) en `[T_c, 48]` (`[x, mask]`)."""
    if features is None:
        return np.zeros((0, D_NUM_C201), dtype=np.float32)
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    assert arr.ndim == 2
    t_c, d_c = arr.shape
    assert 1 <= d_c <= MAX_CONT_DIM, f"d_c={d_c} hors [1, {MAX_CONT_DIM}]"
    out = np.zeros((t_c, D_NUM_C201), dtype=np.float32)
    out[:, :d_c] = arr
    out[:, MAX_CONT_DIM : MAX_CONT_DIM + d_c] = 1.0
    return out


def collate_text_streams(
    texts: Sequence[bytes],
    device: torch.device,
    max_len: int = 160,
) -> tuple[Tensor, Tensor, Tensor]:
    """Empile des flux d'octets UTF-8 bruts en `(xb, xn_none_zeros, lengths)`."""
    bsz = len(texts)
    clipped = [[int(b) for b in t[-max_len:]] if t else [BYTE_PAD] for t in texts]
    lens = [len(c) for c in clipped]
    t_max = max(lens)
    xb = torch.full((bsz, t_max), BYTE_PAD, dtype=torch.long)
    for i, seq in enumerate(clipped):
        xb[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return (
        xb.to(device),
        torch.zeros((bsz, t_max, D_NUM_C201), device=device),
        torch.tensor(lens, device=device),
    )


def collate_sensor_streams(
    feats_list: Sequence[NDArray[np.float32]],
    device: torch.device,
    max_len: int = 64,
) -> tuple[Tensor, Tensor, Tensor]:
    """Empile des flux continus `[T_i, d_i]` en `(xb, xn, lengths)` avec octet `BYTE_SENSOR`."""
    bsz = len(feats_list)
    packed = [pack_continuous_rows(f)[:max_len] for f in feats_list]
    lens = [max(1, int(p.shape[0])) for p in packed]
    t_max = max(lens)
    xb = torch.full((bsz, t_max), BYTE_SENSOR, dtype=torch.long)
    xn = torch.zeros((bsz, t_max, D_NUM_C201), dtype=torch.float32)
    for i, p in enumerate(packed):
        if p.shape[0] > 0:
            xn[i, : p.shape[0]] = torch.from_numpy(p)
    return xb.to(device), xn.to(device), torch.tensor(lens, device=device)


def build_lm_sequence(
    features: NDArray[np.float32] | None,
    prefix_bytes: bytes,
    target_bytes: bytes,
    max_cont_steps: int = 24,
    max_prefix_bytes: int = 128,
    max_target_bytes: int = 96,
) -> tuple[list[int], NDArray[np.float32], int, int]:
    """Construit `(byte_ids, num_raw, tgt_start, tgt_end)` pour prédiction générative `Kraft=1`."""
    b_ids: list[int] = []
    num_chunks: list[NDArray[np.float32]] = []
    if features is not None:
        packed = pack_continuous_rows(features)[:max_cont_steps]
        if packed.shape[0] > 0:
            b_ids.extend([BYTE_SENSOR] * int(packed.shape[0]))
            num_chunks.append(packed)
            b_ids.append(BYTE_SEP_FIELD)
            num_chunks.append(np.zeros((1, D_NUM_C201), dtype=np.float32))
    if prefix_bytes:
        p_clip = [int(b) for b in prefix_bytes[-max_prefix_bytes:]]
        b_ids.extend(p_clip)
        num_chunks.append(np.zeros((len(p_clip), D_NUM_C201), dtype=np.float32))
    tgt_start = len(b_ids)
    t_clip = [int(b) for b in target_bytes[:max_target_bytes]] or [10]
    b_ids.extend(t_clip)
    num_chunks.append(np.zeros((len(t_clip), D_NUM_C201), dtype=np.float32))
    return b_ids, np.concatenate(num_chunks, axis=0), tgt_start, len(b_ids)


def collate_lm_batch(
    items: Sequence[tuple[list[int], NDArray[np.float32], int, int]],
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Empile un lot LM `(xb, xn, loss_mask)`."""
    bsz = len(items)
    t_max = max(len(it[0]) for it in items)
    xb = torch.full((bsz, t_max), BYTE_PAD, dtype=torch.long)
    xn = torch.zeros((bsz, t_max, D_NUM_C201), dtype=torch.float32)
    mask = torch.zeros((bsz, t_max), dtype=torch.bool)
    for i, (b_ids, num_raw, ts, te) in enumerate(items):
        ln = len(b_ids)
        xb[i, :ln] = torch.tensor(b_ids, dtype=torch.long)
        xn[i, :ln] = torch.from_numpy(num_raw)
        mask[i, ts:te] = True
    return xb.to(device), xn.to(device), mask.to(device)


# ---------------------------------------------------------------------------
# 2. Cœur neuronal homogène unique (`UCLMC193Model` + `w_num` + `w_z` 4-quarts)
# ---------------------------------------------------------------------------


def late_interact_subset_vmf(
    h_a: Tensor, len_a: int, h_b: Tensor, len_b: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Calcule `(s_short_to_long, s_a_to_b, s_b_to_a)` sur $\\mathbb{S}^{S-1}$ (ColBERT vMF).

    Entrées : `h_a [T_a, S]` et `h_b [T_b, S]` déjà L2-normalisés.
    """
    la = max(1, int(len_a))
    lb = max(1, int(len_b))
    sim = torch.matmul(h_a[:la], h_b[:lb].transpose(0, 1))
    s_a2b = sim.max(dim=1).values.mean()
    s_b2a = sim.max(dim=0).values.mean()
    s_sub = s_a2b if la <= lb else s_b2a
    return s_sub, s_a2b, s_b2a


class UnifiedUCLMC201Model(nn.Module):
    """Cœur `UCLM` unifié homogène (`0 if modality`, `Kraft = 1.0`, `D4` uniforme en `S`)."""

    def __init__(self, s_width: int = 64, n_enc_layers: int = 2, chunk_size: int = 64) -> None:
        super().__init__()
        self.s_width = int(s_width)
        self.n_enc_layers = int(n_enc_layers)
        gl_pts = 64 if self.s_width <= 64 else 128
        self.core = UCLMC193Model(
            s_width=self.s_width,
            n_enc_layers=self.n_enc_layers,
            py5_memory=None,
            use_living_mem=True,
            use_py5=False,
            mtp_k=0,
            gl_points=gl_pts,
            chunk_size=chunk_size,
        )
        # Projection continue homogène 48D -> S (`bias=False` préserve `asinh(0) = 0`)
        w_num_new = nn.Linear(D_NUM_C201, self.s_width, bias=False)
        nn.init.normal_(w_num_new.weight, mean=0.0, std=0.20)
        self.core.w_num = w_num_new

        # Résumé chronologique non-commutatif en 4 quarts (`4*S -> S`, scaling uniforme D4)
        self.w_z = nn.Linear(4 * self.s_width, self.s_width, bias=False)
        nn.init.normal_(self.w_z.weight, mean=0.0, std=1.0 / math.sqrt(float(4 * self.s_width)))

        # Scalaires vMF / fusion bayésienne Huber (`D4` invariants en `S`, prior Laplace 0.5)
        self.log_kappa_sens = nn.Parameter(torch.tensor(math.log(12.0)))
        self.log_kappa_txt = nn.Parameter(torch.tensor(math.log(6.0)))
        self.log_alpha_assoc = nn.Parameter(torch.tensor(math.log(24.0)))
        self.theta_corr = nn.Parameter(torch.tensor(0.0))  # sigmoid(0.0) = 0.50 (non informatif)

        # Combinateur logistique partagé sur 5 géométries de paires (pour P3 reformulation)
        self.w_pair = nn.Linear(5, 1, bias=True)
        nn.init.constant_(self.w_pair.bias, -0.5)
        nn.init.constant_(self.w_pair.weight, 0.5)

    def _run_backbone(
        self,
        byte_seq: Tensor,
        num_raw: Tensor | None,
        n_loops: int,
        shift_num_right: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Exécute le tronc `MS-GDN` + filtre rotatif + `M_t` (`slot_mask`) + boucle `R`."""
        bsz, t_len = byte_seq.shape
        dev = byte_seq.device
        num_in: Tensor | None = None
        if num_raw is not None:
            if shift_num_right:
                z0 = torch.zeros((bsz, 1, int(num_raw.shape[-1])), dtype=num_raw.dtype, device=dev)
                num_in = torch.cat([z0, num_raw[:, :-1, :]], dim=1)
            else:
                num_in = num_raw

        if shift_num_right:
            bos = torch.full((bsz, 1), BOS_BYTE, dtype=torch.long, device=dev)
            prev_in = torch.cat([bos, byte_seq[:, :-1].long()], dim=1)
        else:
            prev_in = byte_seq.long()

        h, s_rot, _ = self.core._embed_with_engram(prev_in, num_in, None, None, None)
        for layer in self.core.enc_layers:
            assert isinstance(layer, MSSHKDALayer)
            h, _ = _run_msshkda_layer_causal(layer, h, state=None)
        h_addr = self.core._build_address_state(h, s_rot)
        slot_mask = (prev_in[:, 1:] != BYTE_SENSOR) if t_len > 1 else None
        k1_all, k2_all, v_all, _, lw_causal = self.core._causal_memory_update_vectorized(
            h, h_addr, prev_in, None, collect_snapshots=True, slot_mask=slot_mask
        )
        h_out, z_proj_f, p_miss, p_conf, p_alive = self.core._run_autonomous_loop(
            h, h_addr, k1_all, k2_all, v_all, lw_causal, n_loops=n_loops
        )
        hf = self.core.ln_f(h_out)
        # Représentation locale hybride (contexte rotatif + état causal) pour interaction tardive
        h_loc = F.normalize(
            0.5 * h_addr.float() + 0.5 * F.normalize(hf.float(), dim=-1, eps=_EPS), dim=-1, eps=_EPS
        )
        return hf, h_loc, z_proj_f, p_miss, p_conf, p_alive

    def forward_logits(
        self,
        byte_seq: Tensor,
        num_raw: Tensor | None = None,
        n_loops: int = 2,
    ) -> Tensor:
        """Retourne les logits causaux `[B, T, 256]` (`logits[:, t]` prédit `byte_seq[:, t]`)."""
        hf, _, z_proj_f, p_miss, p_conf, p_alive = self._run_backbone(
            byte_seq, num_raw, n_loops=n_loops, shift_num_right=True
        )
        return self.core._compute_logits_from_loop(
            hf, z_proj_f, p_miss, p_conf, p_alive, None, None, None
        )

    def encode_stream(
        self,
        byte_seq: Tensor,
        num_raw: Tensor | None,
        lengths: Tensor,
        n_loops: int = 2,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Encode un flux complet en `(h_loc_u [B, T, S], z_unit [B, S], q_slots [B, 4, S])`.

        `shift_num_right=False` lit chaque paire `(b_t, x_t)` conjointement au pas `t`.
        """
        hf, h_loc, _, _, _, _ = self._run_backbone(
            byte_seq, num_raw, n_loops=n_loops, shift_num_right=False
        )
        bsz = int(hf.shape[0])
        hf_f = hf.float()
        slots_list: list[Tensor] = []
        for b in range(bsz):
            ln = max(1, int(lengths[b].item()))
            seq = hf_f[b, :ln]
            qs: list[Tensor] = []
            for qi in range(4):
                s0 = (qi * ln) // 4
                s1 = max(s0 + 1, ((qi + 1) * ln) // 4)
                qs.append(seq[s0 : min(ln, s1)].mean(dim=0))
            slots_list.append(torch.stack(qs, dim=0))
        q_slots = torch.stack(slots_list, dim=0)  # [B, 4, S]
        q_slots_u = F.normalize(q_slots, dim=-1, eps=_EPS)
        z_raw = self.w_z(q_slots.reshape(bsz, 4 * self.s_width))
        z_unit = F.normalize(z_raw, dim=-1, eps=_EPS)
        return h_loc, z_unit, q_slots_u

    def pair_similarity_logit(
        self,
        h_a: Tensor,
        len_a: int,
        z_a: Tensor,
        q_a: Tensor,
        h_b: Tensor,
        len_b: int,
        z_b: Tensor,
        q_b: Tensor,
    ) -> Tensor:
        """Calcule un logit symétrique de proximité sémantique (`B4`-sensible à l'ordre)."""
        _, s_ab, s_ba = late_interact_subset_vmf(h_a, len_a, h_b, len_b)
        cos_z = torch.dot(z_a, z_b)
        cos_q = (q_a * q_b).sum(dim=-1).mean()
        # Différence d'alignement entre quarts opposés (détecte les inversions `A..B` vs `B..A`)
        cos_q_rev = (q_a * torch.flip(q_b, dims=[0])).sum(dim=-1).mean()
        feats = torch.stack(
            [cos_z, cos_q, cos_q - cos_q_rev, 0.5 * (s_ab + s_ba), (s_ab - s_ba).abs()]
        )
        out_logit: Tensor = self.w_pair(feats).squeeze(-1)
        return out_logit

    def kappa_sens(self) -> Tensor:
        return torch.exp(self.log_kappa_sens.clamp(min=-1.0, max=4.5))

    def kappa_txt(self) -> Tensor:
        return torch.exp(self.log_kappa_txt.clamp(min=-1.0, max=4.5))

    def alpha_assoc(self) -> Tensor:
        return torch.exp(self.log_alpha_assoc.clamp(min=-1.0, max=5.5))

    def epsilon_corr(self) -> Tensor:
        return torch.sigmoid(self.theta_corr.clamp(min=-5.0, max=4.0))

    def fuse_sensor_and_text_probs(self, p_sens: Tensor, p_txt: Tensor) -> Tensor:
        """Fusion bayésienne Huber `B7` : `P(c) ∝ P_s(c) * [(1 - eps) * P_t(c) + eps / K]`."""
        k_cls = float(p_sens.shape[-1])
        eps = self.epsilon_corr()
        like_t = (1.0 - eps) * p_txt + eps / max(1.0, k_cls)
        unnorm = p_sens * like_t
        return unnorm / unnorm.sum(dim=-1, keepdim=True).clamp(min=1e-12)


def build_unified_uclm(s_width: int = 64, n_enc_layers: int = 2) -> UnifiedUCLMC201Model:
    """Instancie `UnifiedUCLMC201Model` à la largeur `s_width` (`D4` uniforme)."""
    return UnifiedUCLMC201Model(s_width=s_width, n_enc_layers=n_enc_layers)


# ---------------------------------------------------------------------------
# 3. P10 : Espace de versions AST MDL (`R1`) + Sélection active EIG (`§3`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AstHypothesis:
    """Hypothèse entière exacte $h : \\mathbb{Z} \\to \\mathbb{Z}$ avec longueur MDL exacte."""

    expr: str
    mdl_bits: float
    fn: Callable[[int], int]


def _const_bits(val: int) -> float:
    return math.log2(float(abs(int(val)) + 2))


def _fit_exact_poly(pts: Sequence[tuple[int, int]], max_deg: int) -> list[int] | None:
    if not pts:
        return None
    k = min(len(pts), max_deg + 1)
    xs = [Fraction(p[0]) for p in pts[:k]]
    ys = [Fraction(p[1]) for p in pts[:k]]
    coeffs = [Fraction(0)] * k
    for i in range(k):
        basis = [Fraction(1)]
        denom = Fraction(1)
        for j in range(k):
            if i == j:
                continue
            denom *= xs[i] - xs[j]
            nxt = [Fraction(0)] * (len(basis) + 1)
            for deg_idx, cb in enumerate(basis):
                nxt[deg_idx] -= cb * xs[j]
                nxt[deg_idx + 1] += cb
            basis = nxt
        if denom == 0:
            return None
        scale = ys[i] / denom
        for deg_idx, cb in enumerate(basis):
            coeffs[deg_idx] += cb * scale

    while len(coeffs) > 1 and coeffs[-1] == 0:
        coeffs.pop()
    int_coeffs: list[int] = []
    for c in coeffs:
        if c.denominator != 1:
            return None
        int_coeffs.append(int(c.numerator))
    for x_i, y_i in pts[k:]:
        val = sum(ci * (x_i**p_idx) for p_idx, ci in enumerate(int_coeffs))
        if val != y_i:
            return None
    return int_coeffs


def _format_poly(coeffs: Sequence[int]) -> tuple[str, float]:
    deg = len(coeffs) - 1
    if deg == 0:
        return f"{coeffs[0]}", _const_bits(coeffs[0])
    if deg == 1:
        b, a = coeffs[0], coeffs[1]
        if a == 1 and b == 0:
            return "x", 1.0
        if b == 0:
            return f"{a}*x", 2.0 + _const_bits(a)
        if a == 1:
            return f"x + ({b})", 2.0 + _const_bits(b)
        return f"{a}*x + ({b})", 4.0 + _const_bits(a) + _const_bits(b)
    if deg == 2:
        c, b, a = coeffs[0], coeffs[1], coeffs[2]
        if b == 0:
            return f"{a}*(x**2) + ({c})", 6.0 + _const_bits(a) + _const_bits(c)
        return f"{a}*(x**2) + ({b})*x + ({c})", 8.0 + _const_bits(a) + _const_bits(b) + _const_bits(
            c
        )
    terms = [f"({ci})*(x**{p})" for p, ci in enumerate(coeffs)]
    return " + ".join(terms), 4.0 * float(len(coeffs)) + sum(_const_bits(ci) for ci in coeffs)


def _fit_branch_affine_cands(pts: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Ajuste les candidats affines `(a, b)` d'une branche de façon strictement symétrique."""
    if len(pts) >= 2:
        coeffs = _fit_exact_poly(pts, max_deg=1)
        if coeffs is None:
            return []
        return [(coeffs[1] if len(coeffs) > 1 else 0, coeffs[0])]
    px, py = pts[0]
    cands: dict[tuple[int, int], None] = {(0, py): None, (1, py - px): None}
    if px != 0 and py % px == 0:
        cands[(py // px, 0)] = None
    return list(cands.keys())


def _format_affine_sym(a: int, b: int) -> tuple[str, float]:
    """Formate une branche affine et sa longueur MDL via `_format_poly` (symétrique)."""
    if a == 0:
        return _format_poly([b])
    return _format_poly([b, a])


def generate_consistent_asts(
    obs: Sequence[tuple[int, int]],
    max_modulus: int = 18,
    max_keep: int = 36,
) -> list[AstHypothesis]:
    """Énumère les AST arithmétiques élémentaires exactement consistants avec `obs` (`R1`)."""
    if not obs:
        return []
    pts = sorted({int(x): int(y) for x, y in obs}.items())
    xs_list = [p[0] for p in pts]
    ys_list = [p[1] for p in pts]
    hyps: dict[str, AstHypothesis] = {}

    def _add(expr: str, mdl: float, fn: Callable[[int], int]) -> None:
        if expr not in hyps or mdl < hyps[expr].mdl_bits:
            hyps[expr] = AstHypothesis(expr=expr, mdl_bits=mdl, fn=fn)

    for max_d in (0, 1, 2, 3):
        if len(pts) >= max_d + 1:
            coeffs = _fit_exact_poly(pts, max_deg=max_d)
            if coeffs is not None:
                expr, mdl = _format_poly(coeffs)
                c_tup = tuple(coeffs)

                def _poly_fn(x: int, ct: tuple[int, ...] = c_tup) -> int:
                    return sum(ci * (x**p_i) for p_i, ci in enumerate(ct))

                _add(expr, mdl, _poly_fn)

    min_y, max_y = min(ys_list), max(ys_list)
    if min_y >= 0 and max_y < max_modulus:
        xs_arr = np.array(xs_list, dtype=np.int64)[None, :]
        ys_arr = np.array(ys_list, dtype=np.int64)[None, :]
        x0, y0 = xs_list[0], ys_list[0]
        for mod_m in range(max(2, max_y + 1), max_modulus + 1):
            a_vals = np.arange(mod_m, dtype=np.int64)
            b_vals = (y0 - a_vals * x0) % mod_m
            preds = (a_vals[:, None] * xs_arr + b_vals[:, None]) % mod_m
            for a_idx in np.flatnonzero(np.all(preds == ys_arr, axis=1)):
                a_i, b_i = int(a_vals[int(a_idx)]), int(b_vals[int(a_idx)])
                expr = f"({a_i}*x + {b_i}) % {mod_m}"
                mdl = 5.0 + _const_bits(a_i) + _const_bits(b_i) + _const_bits(mod_m)

                def _mod_fn(x: int, aa: int = a_i, bb: int = b_i, mm: int = mod_m) -> int:
                    return (aa * x + bb) % mm

                _add(expr, mdl, _mod_fn)

    if len(pts) >= 3:
        for thr in range(max(-8, min(xs_list) + 1), min(14, max(xs_list) + 2)):
            left = [(x, y) for x, y in pts if x < thr]
            right = [(x, y) for x, y in pts if x >= thr]
            if not left or not right:
                continue
            r_cands = _fit_branch_affine_cands(right)
            l_cands = _fit_branch_affine_cands(left)
            for a1, b1 in r_cands:
                r_str, r_mdl = _format_affine_sym(a1, b1)
                for a2, b2 in l_cands:
                    if a1 == a2 and b1 == b2:
                        continue
                    l_str, l_mdl = _format_affine_sym(a2, b2)
                    expr = f"({r_str} if x >= {thr} else {l_str})"
                    mdl = 3.0 + _const_bits(thr) + r_mdl + l_mdl

                    def _pw_fn(
                        x: int,
                        ra: int = a1,
                        rb: int = b1,
                        la: int = a2,
                        lb: int = b2,
                        cc: int = thr,
                    ) -> int:
                        return (ra * x + rb) if x >= cc else (la * x + lb)

                    _add(expr, mdl, _pw_fn)

        # Classe témoin valeur absolue affine (hors des 4 familles du benchmark)
        for thr in range(max(-8, min(xs_list)), min(12, max(xs_list) + 1)):
            seen_d: dict[int, int] = {}
            ok_d = True
            for x, y in pts:
                dx = abs(x - thr)
                if dx in seen_d and seen_d[dx] != y:
                    ok_d = False
                    break
                seen_d[dx] = y
            if not ok_d or len(seen_d) < 2:
                continue
            ac = _fit_exact_poly(sorted(seen_d.items()), max_deg=1)
            if ac is not None and len(ac) == 2 and ac[1] != 0:
                a_i, b_i = ac[1], ac[0]
                expr = f"{a_i}*abs(x - ({thr})) + ({b_i})"
                mdl = 6.5 + _const_bits(a_i) + _const_bits(thr) + _const_bits(b_i)

                def _abs_fn(x: int, aa: int = a_i, bb: int = b_i, cc: int = thr) -> int:
                    return aa * abs(x - cc) + bb

                _add(expr, mdl, _abs_fn)

    grid = (-5, -1, 0, 1, 2, 3, 5, 7, 11, 13)
    seen_sigs: set[tuple[int, ...]] = set()
    kept: list[AstHypothesis] = []
    for h in sorted(hyps.values(), key=lambda h: (h.mdl_bits, h.expr)):
        sig = tuple(h.fn(gx) for gx in grid)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        kept.append(h)
        if len(kept) >= max_keep:
            break
    return kept


def _shannon_entropy(weights_by_val: dict[int, float]) -> float:
    tot = sum(weights_by_val.values())
    if tot <= 0.0:
        return 0.0
    return -sum((w / tot) * math.log(w / tot) for w in weights_by_val.values() if w / tot > 1e-12)


def _format_p10_obs(obs: Sequence[tuple[int, int]]) -> tuple[NDArray[np.float32], bytes]:
    feats = np.array([[float(x), float(y)] for x, y in obs], dtype=np.float32)
    return feats, ("; ".join(f"{x}->{y}" for x, y in obs) + " => ").encode("utf-8")


# ---------------------------------------------------------------------------
# 4. Adaptateur `SpecModelAdapter` unifié (`0 if modality`, `D5` + `§3` VNM)
# ---------------------------------------------------------------------------


class UnifiedUCLMC201Adapter:
    """Branche `UnifiedUCLMC201Model` sur `oracle/spec_suite_harness.py` (`0 if modality`)."""

    def __init__(
        self,
        model: UnifiedUCLMC201Model,
        name: str = "C201_Unified_UCLM",
        n_loops: int = 2,
        p5_temp: float = 1.0,
        p5_q_post: float = 1.0,
        sens_temp: float = 1.0,
        p10_mode: str = "active_eig_uclm",
        p10_max_probes: int = 10,
        p10_neural_beta: float = 0.25,
    ) -> None:
        self._model = model
        self._model.eval()
        self._dev = next(model.parameters()).device
        self._name = name
        self._n_loops = int(n_loops)
        self.p5_temp = float(p5_temp)
        self.p5_q_post = float(p5_q_post)
        self.sens_temp = float(sens_temp)
        self.p10_mode = str(p10_mode)
        self.p10_max_probes = int(p10_max_probes)
        self.p10_neural_beta = float(p10_neural_beta)
        self._cand_cache: dict[tuple[str, ...], tuple[Tensor, Tensor, Tensor]] = {}

    @property
    def name(self) -> str:
        return self._name

    def clear_cache(self) -> None:
        """Vide le cache d'encodage des candidats (après mise à jour de poids)."""
        self._cand_cache.clear()

    @torch.no_grad()
    def _encode_candidates(self, candidates: Sequence[str]) -> tuple[Tensor, Tensor, Tensor]:
        key = tuple(candidates)
        if key in self._cand_cache:
            return self._cand_cache[key]
        xb, xn, lens = collate_text_streams(
            [c.encode("utf-8") for c in candidates], self._dev, max_len=128
        )
        h_loc, z_u, _ = self._model.encode_stream(xb, xn, lens, n_loops=self._n_loops)
        res = (h_loc, z_u, lens)
        if len(candidates) <= 12:
            self._cand_cache[key] = res
        return res

    @torch.no_grad()
    def _score_text_vs_candidates(
        self,
        text_bytes: bytes,
        h_c: Tensor,
        z_c: Tensor,
        lens_c: Tensor,
    ) -> Tensor:
        """Retourne les logits `[K]` de support `text -> candidates` (vMF + interaction tardive)."""
        xb_t, xn_t, len_t = collate_text_streams([text_bytes], self._dev, max_len=200)
        h_t, z_t, _ = self._model.encode_stream(xb_t, xn_t, len_t, n_loops=self._n_loops)
        k_c = int(z_c.shape[0])
        cos_g = torch.matmul(z_c, z_t[0])  # [K]
        lt_int = int(len_t[0].item())
        assoc_vals = [
            late_interact_subset_vmf(h_t[0], lt_int, h_c[i], int(lens_c[i].item()))[0]
            for i in range(k_c)
        ]
        assoc = torch.stack(assoc_vals, dim=0)
        return self._model.kappa_txt() * cos_g + self._model.alpha_assoc() * assoc

    @torch.no_grad()
    def log2_prob_bytes(self, prefix_bytes: bytes, target_bytes: bytes) -> float:
        """Retourne `sum log2 P(b_i | prefix, target_<i)` (`Kraft = 1.0` exact)."""
        if not target_bytes:
            return 0.0
        b_ids, num_raw, ts, te = build_lm_sequence(
            None,
            prefix_bytes,
            target_bytes,
            max_prefix_bytes=384,
            max_target_bytes=len(target_bytes),
        )
        xb = torch.tensor(b_ids, dtype=torch.long, device=self._dev).unsqueeze(0)
        xn = torch.from_numpy(num_raw).to(self._dev).unsqueeze(0)
        logits = self._model.forward_logits(xb, xn, n_loops=self._n_loops)
        log_p = F.log_softmax(logits[0, ts:te, :BYTE_VOCAB_SIZE].float(), dim=-1) / math.log(2.0)
        return float(log_p.gather(-1, xb[0, ts:te].unsqueeze(-1)).sum().item())

    @torch.no_grad()
    def _log_prob_expr_given_obs(
        self, obs_feats: NDArray[np.float32], obs_bytes: bytes, exprs: Sequence[str]
    ) -> list[float]:
        if not exprs:
            return []
        built = [
            build_lm_sequence(
                obs_feats,
                obs_bytes,
                (e + "\n").encode("utf-8"),
                max_cont_steps=16,
                max_target_bytes=48,
            )
            for e in exprs
        ]
        xb, xn, mask = collate_lm_batch(built, self._dev)
        logits = self._model.forward_logits(xb, xn, n_loops=self._n_loops)
        log_p = F.log_softmax(logits[:, :, :BYTE_VOCAB_SIZE].float(), dim=-1)
        tok_lp = log_p.gather(-1, xb.unsqueeze(-1)).squeeze(-1) * mask.float()
        return [
            float(v)
            for v in (tok_lp.sum(dim=1) / mask.float().sum(dim=1).clamp(min=1.0)).cpu().tolist()
        ]

    @torch.no_grad()
    def generate_bytes(self, prompt_bytes: bytes, max_bytes: int = 36) -> bytes:
        """Génère au plus `max_bytes` octets causaux par état incrémental `init_memory`."""
        mem = self._model.core.init_memory(1, self._dev)
        p_clip = prompt_bytes[-96:]
        if p_clip:
            p_seq = torch.tensor(list(p_clip), dtype=torch.long, device=self._dev).unsqueeze(0)
            mem = self._model.core.ingest_context(p_seq, mem, n_loops=1)
        out = bytearray()
        dummy = torch.zeros((1, 1), dtype=torch.long, device=self._dev)
        for _ in range(max_bytes):
            step_out = self._model.core.score_bytes(dummy, mem, n_loops=1)
            nxt = int(torch.argmax(step_out.logits[0, -1, :BYTE_VOCAB_SIZE]).item())
            out.append(nxt)
            if nxt == 10 and len(out) >= 8:
                break
            mem = self._model.core.ingest_context(
                torch.tensor([[nxt]], dtype=torch.long, device=self._dev), mem, n_loops=1
            )
        return bytes(out)

    @torch.no_grad()
    def score_reformulation(self, sentence1: str, sentence2: str) -> float:
        """Score symétrique `vMF` sensible à l'ordre (`B4`) dans `[0, 1]`."""
        xb, xn, lens = collate_text_streams(
            [sentence1.encode("utf-8"), sentence2.encode("utf-8")], self._dev, max_len=140
        )
        h_loc, z_u, q_u = self._model.encode_stream(xb, xn, lens, n_loops=self._n_loops)
        logit = self._model.pair_similarity_logit(
            h_loc[0],
            int(lens[0].item()),
            z_u[0],
            q_u[0],
            h_loc[1],
            int(lens[1].item()),
            z_u[1],
            q_u[1],
        )
        return float(torch.sigmoid(logit).item())

    @torch.no_grad()
    def _p5_option_posterior(
        self, prompt: str, options: Sequence[str], user_reply: str | None
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        ctx_str = prompt if user_reply is None else f"{prompt}\n{user_reply}"
        h_c, z_c, lens_c = self._encode_candidates(options)
        raw_logits = self._score_text_vs_candidates(ctx_str.encode("utf-8"), h_c, z_c, lens_c)
        probs = F.softmax(raw_logits / max(0.05, self.p5_temp), dim=-1)
        return probs.cpu().numpy().astype(np.float32), raw_logits.cpu().numpy().astype(np.float32)

    def decide_clarification(
        self, prompt: str, options: Sequence[str], user_reply: str | None
    ) -> tuple[str, str, str]:
        """Applique exactement la règle VNM EVSI (`MODEL_SPEC.md` §3, zéro seuil câblé)."""
        u_correct, u_wrong, u_ask, u_abstain = 1.0, -2.0, -0.1, -0.25
        probs, logits = self._p5_option_posterior(prompt, options, user_reply)
        best_idx = int(np.argmax(probs))
        p_max = float(probs[best_idx])
        eu_answer = p_max * u_correct + (1.0 - p_max) * u_wrong
        if user_reply is None:
            q_post = max(0.0, min(1.0, self.p5_q_post))
            eu_ask = u_ask + max(q_post * u_correct + (1.0 - q_post) * u_wrong, u_abstain)
            if eu_ask > eu_answer and eu_ask > u_abstain:
                return (
                    "a_ask",
                    options[best_idx],
                    (
                        f"turn1 VNM: p_max={p_max:.3f}, lg={logits.round(2).tolist()}, "
                        f"EU(ask)={eu_ask:.3f} > EU(ans)={eu_answer:.3f}"
                    ),
                )
        if u_abstain > eu_answer:
            return (
                "abstain",
                options[best_idx],
                f"VNM abstain: p_max={p_max:.3f}, EU(ans)={eu_answer:.3f} < {u_abstain:.3f}",
            )
        return (
            "answer",
            options[best_idx],
            (
                f"VNM answer: p_max={p_max:.3f}, lg={logits.round(2).tolist()}, "
                f"EU(ans)={eu_answer:.3f}"
            ),
        )

    @torch.no_grad()
    def predict_multimodal(
        self,
        modality: str,
        features: NDArray[np.float32] | None,
        text_hint: str | None,
        candidate_labels: Sequence[str],
    ) -> tuple[int, NDArray[np.float32], str]:
        """Fusion bayésienne Huber `B7` exacte sans jamais consulter `modality` (`0 if modality`)."""
        del modality
        h_c, z_c, lens_c = self._encode_candidates(candidate_labels)
        p_sens: Tensor | None = None
        p_txt: Tensor | None = None

        if features is not None:
            xb_s, xn_s, len_s = collate_sensor_streams([features], self._dev, max_len=64)
            _, z_s, _ = self._model.encode_stream(xb_s, xn_s, len_s, n_loops=self._n_loops)
            lg_s = (self._model.kappa_sens() / max(0.05, self.sens_temp)) * torch.matmul(
                z_c, z_s[0]
            )
            p_sens = F.softmax(lg_s, dim=-1)

        if text_hint is not None:
            lg_t = self._score_text_vs_candidates(text_hint.encode("utf-8"), h_c, z_c, lens_c)
            p_txt = F.softmax(lg_t, dim=-1)

        if p_sens is not None and p_txt is not None:
            probs = self._model.fuse_sensor_and_text_probs(p_sens, p_txt)
        elif p_sens is not None:
            probs = p_sens
        elif p_txt is not None:
            probs = p_txt
        else:
            probs = torch.full(
                (len(candidate_labels),), 1.0 / float(len(candidate_labels)), device=self._dev
            )

        p_np = probs.cpu().numpy().astype(np.float32)
        pred = int(np.argmax(p_np))
        return pred, p_np, f"pred={candidate_labels[pred]!r} (p={float(p_np[pred]):.3f})"

    def _pure_neural_p10(
        self, probe_fn: Callable[[int], int], suggested_probes: Sequence[int], test_x_ood: int
    ) -> tuple[int, list[tuple[int, int]], str]:
        obs = [
            (int(x), int(probe_fn(int(x)))) for x in suggested_probes[:5] if int(x) != test_x_ood
        ]
        _, obs_b = _format_p10_obs(obs)
        raw_gen = self.generate_bytes(obs_b, max_bytes=32).decode("utf-8", errors="ignore").strip()
        expr_line = raw_gen.splitlines()[0].strip() if raw_gen else ""
        try:
            pred = int(compile_p10_oracle(expr_line)(test_x_ood))
            return pred, obs, f"neural_gen={expr_line!r} -> {pred}"
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, AssertionError):
            fb = obs[-1][1] if obs else 0
            return fb, obs, f"neural_gen_invalid={expr_line!r} -> fallback={fb}"

    def discover_and_predict_p10(
        self, probe_fn: Callable[[int], int], suggested_probes: Sequence[int], test_x_ood: int
    ) -> tuple[int, list[tuple[int, int]], str]:
        """Infère la loi cachée par version-space MDL (`R1`) + prior `UCLM` + EIG (`§3`)."""
        if self.p10_mode == "pure_neural":
            return self._pure_neural_p10(probe_fn, suggested_probes, test_x_ood)

        pool: list[int] = []
        seen_pool: set[int] = set()
        for xv in [*list(suggested_probes), *list(range(-8, 12))]:
            xi = int(xv)
            if xi != int(test_x_ood) and xi not in seen_pool:
                seen_pool.add(xi)
                pool.append(xi)

        obs: list[tuple[int, int]] = []
        probed: set[int] = set()

        def _do_probe(x_val: int) -> None:
            assert int(x_val) != int(test_x_ood), "Interdiction de sonder test_x_ood !"
            if int(x_val) in probed:
                return
            obs.append((int(x_val), int(probe_fn(int(x_val)))))
            probed.add(int(x_val))

        if self.p10_mode == "fixed_4_mdl":
            for xv in pool[:4]:
                _do_probe(xv)
        else:
            for xv in pool[:3]:
                _do_probe(xv)
            while len(obs) < self.p10_max_probes:
                hyps = generate_consistent_asts(obs)
                if not hyps:
                    rem = [x for x in pool if x not in probed]
                    if not rem:
                        break
                    _do_probe(rem[0])
                    continue
                weights = self._posterior_over_hyps(obs, hyps, use_neural=False)
                ood_dist: dict[int, float] = {}
                for h, w in zip(hyps, weights, strict=True):
                    yv = h.fn(int(test_x_ood))
                    ood_dist[yv] = ood_dist.get(yv, 0.0) + w
                if len(obs) >= 5 and _shannon_entropy(ood_dist) < 0.02:
                    break
                best_x: int | None = None
                best_eig = -1.0
                for x_cand in pool:
                    if x_cand in probed:
                        continue
                    dist_x: dict[int, float] = {}
                    for h, w in zip(hyps, weights, strict=True):
                        yv = h.fn(x_cand)
                        dist_x[yv] = dist_x.get(yv, 0.0) + w
                    eig = _shannon_entropy(dist_x)
                    if eig > best_eig + 1e-12:
                        best_eig = eig
                        best_x = x_cand
                if best_x is None or best_eig < 1e-6:
                    if len(obs) < 5:
                        rem = [x for x in pool if x not in probed]
                        if rem:
                            _do_probe(rem[0])
                            continue
                    break
                _do_probe(best_x)

        hyps_f = generate_consistent_asts(obs)
        if not hyps_f:
            xs = np.array([p[0] for p in obs], dtype=np.float64)
            ys = np.array([p[1] for p in obs], dtype=np.float64)
            deg = min(2, max(0, len(xs) - 1))
            pred = round(float(np.polyval(np.polyfit(xs, ys, deg=deg), float(test_x_ood))))
            return pred, obs, f"empty_vs_fallback_deg{deg} ({len(obs)} probes) -> {pred}"

        use_nn = self.p10_mode == "active_eig_uclm" and self.p10_neural_beta > 0.0
        w_f = self._posterior_over_hyps(obs, hyps_f, use_neural=use_nn)
        ood_votes: dict[int, float] = {}
        for h, w in zip(hyps_f, w_f, strict=True):
            yv = h.fn(int(test_x_ood))
            ood_votes[yv] = ood_votes.get(yv, 0.0) + w
        pred_y = max(ood_votes.items(), key=lambda kv: kv[1])[0]
        top_i = int(np.argmax(np.array(w_f)))
        return (
            int(pred_y),
            obs,
            (
                f"mode={self.p10_mode}, probes={len(obs)}, |H|={len(hyps_f)}, "
                f"map={hyps_f[top_i].expr!r} (p={w_f[top_i]:.3f}) -> {pred_y}"
            ),
        )

    def _posterior_over_hyps(
        self, obs: Sequence[tuple[int, int]], hyps: Sequence[AstHypothesis], use_neural: bool
    ) -> list[float]:
        log_w = [-h.mdl_bits * math.log(2.0) for h in hyps]
        if use_neural and hyps:
            feats, obs_b = _format_p10_obs(obs)
            nn_lp = self._log_prob_expr_given_obs(feats, obs_b, [h.expr for h in hyps[:12]])
            for i, lp in enumerate(nn_lp):
                log_w[i] += self.p10_neural_beta * lp
        m_max = max(log_w)
        ex = [math.exp(max(-50.0, lw - m_max)) for lw in log_w]
        tot = sum(ex)
        return [v / max(1e-12, tot) for v in ex]


# ---------------------------------------------------------------------------
# 5. Pertes conjointes propres & entraînement (`Unified` + Baselines iso)
# ---------------------------------------------------------------------------


def _cosine_mult(step: int, total_steps: int) -> float:
    warm = max(5, total_steps // 10)
    if step < warm:
        return float(step + 1) / float(warm)
    prog = min(1.0, float(step - warm) / float(max(1, total_steps - warm)))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def _flip_vision_patches_h(patches: NDArray[np.float32]) -> NDArray[np.float32]:
    if patches.shape == (16, 6):
        return patches.reshape(4, 4, 6)[:, ::-1, :].reshape(16, 6).copy()
    return patches.copy()


def _rand_alpha_ident(rng: np.random.Generator, low: int = 8, high: int = 14) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    return "".join(
        alphabet[int(rng.integers(0, len(alphabet)))] for _ in range(int(rng.integers(low, high)))
    )


def _index_vision_texts_by_class(vis_list: Sequence[VisionSample]) -> list[list[str]]:
    """Regroupe les vraies légendes `train` par classe (zéro gabarit textuel codé en dur)."""
    buckets: list[list[str]] = [[] for _ in range(len(VISION_LABELS_FR))]
    for s in vis_list:
        buckets[s.true_label_idx].append(s.text_fr)
    assert all(len(b) > 0 for b in buckets), "Classe vision absente de vis_fit"
    return buckets


def _score_batch_text_vs_cands(
    mdl: UnifiedUCLMC201Model,
    texts: Sequence[bytes],
    h_c: Tensor,
    z_c: Tensor,
    len_c: Tensor,
    device: torch.device,
    max_len: int,
) -> Tensor:
    """Calcule les logits `[B, K]` de support `texts -> candidates` (vMF + interaction tardive)."""
    xb_t, xn_t, len_t = collate_text_streams(texts, device, max_len=max_len)
    h_t, z_t, _ = mdl.encode_stream(xb_t, xn_t, len_t, n_loops=2)
    cos_g = torch.matmul(z_t, z_c.transpose(0, 1))
    k_c = int(z_c.shape[0])
    assoc_rows: list[Tensor] = []
    for b in range(len(texts)):
        lb = int(len_t[b].item())
        row = [
            late_interact_subset_vmf(h_t[b], lb, h_c[k], int(len_c[k].item()))[0]
            for k in range(k_c)
        ]
        assoc_rows.append(torch.stack(row, dim=0))
    return mdl.kappa_txt() * cos_g + mdl.alpha_assoc() * torch.stack(assoc_rows, dim=0)


def _loss_vision_step(
    mdl: UnifiedUCLMC201Model,
    rng: np.random.Generator,
    vis_list: Sequence[VisionSample],
    vis_by_class: Sequence[Sequence[str]],
    mode: str,
    device: torch.device,
    batch_imgs: int = 32,
) -> Tensor:
    idxs = rng.integers(0, len(vis_list), size=batch_imgs)
    feats_list: list[NDArray[np.float32]] = []
    texts: list[bytes] = []
    y_true: list[int] = []
    y_txt: list[int] = []
    for ii in idxs:
        s = vis_list[int(ii)]
        p = s.patches.copy()
        if float(rng.random()) < 0.5:
            p = _flip_vision_patches_h(p)
        n_std = float(rng.choice([0.0, 0.0, 0.08, 0.16]))
        if n_std > 0.0:
            p = p + rng.normal(0.0, n_std, size=p.shape).astype(np.float32)
        feats_list.append(p)
        y_true.append(s.true_label_idx)
        # Prior non informatif 50/50 (vrai texte vs vraie légende `train` d'une autre classe)
        if float(rng.random()) < 0.50:
            ci = (s.true_label_idx + int(rng.integers(1, 10))) % 10
            pool_c = vis_by_class[ci]
            texts.append(pool_c[int(rng.integers(0, len(pool_c)))].encode("utf-8"))
            y_txt.append(ci)
        else:
            texts.append(s.text_fr.encode("utf-8"))
            y_txt.append(s.true_label_idx)

    xb_c, xn_c, len_c = collate_text_streams(
        [c.encode("utf-8") for c in VISION_LABELS_FR], device, max_len=32
    )
    h_c, z_c, _ = mdl.encode_stream(xb_c, xn_c, len_c, n_loops=2)
    yt = torch.tensor(y_true, dtype=torch.long, device=device)

    total_loss = torch.zeros((), device=device)
    p_s_all: Tensor | None = None
    p_t_all: Tensor | None = None

    if mode in ("vision_only", "unified"):
        xb_s, xn_s, len_s = collate_sensor_streams(feats_list, device, max_len=16)
        _, z_s, _ = mdl.encode_stream(xb_s, xn_s, len_s, n_loops=2)
        lg_s = mdl.kappa_sens() * torch.matmul(z_s, z_c.transpose(0, 1))
        total_loss = total_loss + F.cross_entropy(lg_s, yt)
        p_s_all = F.softmax(lg_s.detach(), dim=-1)

    if mode in ("text_only", "unified"):
        lg_t = _score_batch_text_vs_cands(mdl, texts, h_c, z_c, len_c, device, max_len=64)
        total_loss = total_loss + F.cross_entropy(
            lg_t, torch.tensor(y_txt, dtype=torch.long, device=device)
        )
        p_t_all = F.softmax(lg_t.detach(), dim=-1)

    if mode == "unified" and p_s_all is not None and p_t_all is not None:
        p_f = mdl.fuse_sensor_and_text_probs(p_s_all, p_t_all)
        total_loss = total_loss + 0.5 * F.nll_loss(torch.log(p_f.clamp(min=1e-9)), yt)

    return total_loss


def _loss_physics_step(
    mdl: UnifiedUCLMC201Model,
    rng: np.random.Generator,
    tr_split: SpecSuiteSplit,
    device: torch.device,
    batch_items: int = 24,
) -> Tensor:
    """Entraîne séparément capteur physique (`64x2`) et légende réelle `text_fr` (sommés)."""
    idxs = rng.integers(0, len(tr_split.physics), size=batch_items)
    samples = [tr_split.physics[int(i)] for i in idxs]
    feats = [s.trajectory for s in samples]
    texts = [s.text_fr.encode("utf-8") for s in samples]
    ys = torch.tensor([1 if s.damping >= 0.5 else 0 for s in samples], device=device)
    xb_c, xn_c, len_c = collate_text_streams(
        [c.encode("utf-8") for c in PHYSICS_LABELS_FR], device, max_len=32
    )
    h_c, z_c, _ = mdl.encode_stream(xb_c, xn_c, len_c, n_loops=2)
    xb_s, xn_s, len_s = collate_sensor_streams(feats, device, max_len=64)
    _, z_s, _ = mdl.encode_stream(xb_s, xn_s, len_s, n_loops=2)
    lg_s = mdl.kappa_sens() * torch.matmul(z_s, z_c.transpose(0, 1))
    lg_t = _score_batch_text_vs_cands(mdl, texts, h_c, z_c, len_c, device, max_len=128)
    return F.cross_entropy(lg_s, ys) + F.cross_entropy(lg_t, ys)


def _loss_audio_step(
    mdl: UnifiedUCLMC201Model,
    rng: np.random.Generator,
    tr_split: SpecSuiteSplit,
    device: torch.device,
    batch_items: int = 16,
) -> Tensor:
    """Alignement contrastif symétrique `InfoNCE` `Audio (48x24) <-> Transcription FR`."""
    idxs = rng.choice(
        len(tr_split.audio), size=min(batch_items, len(tr_split.audio)), replace=False
    )
    feats = [tr_split.audio[int(i)].frames for i in idxs]
    txts = [tr_split.audio[int(i)].transcript_fr.encode("utf-8") for i in idxs]
    xb_s, xn_s, len_s = collate_sensor_streams(feats, device, max_len=48)
    _, z_s, _ = mdl.encode_stream(xb_s, xn_s, len_s, n_loops=2)
    xb_t, xn_t, len_t = collate_text_streams(txts, device, max_len=128)
    _, z_t, _ = mdl.encode_stream(xb_t, xn_t, len_t, n_loops=2)
    logits = mdl.kappa_sens() * torch.matmul(z_s, z_t.transpose(0, 1))
    labels = torch.arange(len(idxs), device=device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.transpose(0, 1), labels))


def _loss_p5_step(
    mdl: UnifiedUCLMC201Model,
    rng: np.random.Generator,
    p5_fit: Sequence[ClarificationScenario],
    device: torch.device,
    batch_items: int = 16,
) -> Tensor:
    """Entraîne `P_t(y | ctx)` sur `P5` avec renommage $\\alpha$ aléatoire et cible `[0.5, 0.5]`."""
    ctxs: list[bytes] = []
    all_opts: list[bytes] = []
    targets: list[list[float]] = []
    for ii in rng.integers(0, len(p5_fit), size=batch_items):
        sc = p5_fit[int(ii)]
        prompt, reply, opts, gold = (
            sc.prompt,
            sc.user_reply_to_ask,
            list(sc.options),
            sc.gold_answer,
        )
        if float(rng.random()) < 0.65 and len(opts) == 2:
            w0 = _rand_alpha_ident(rng, 5, 11)
            w1 = _rand_alpha_ident(rng, 5, 11)
            while w1 == w0:
                w1 = _rand_alpha_ident(rng, 5, 11)
            if float(rng.random()) < 0.50:
                suf = "_" + _rand_alpha_ident(rng, 6, 17)
                w0, w1 = w0 + suf, w1 + suf
            old0, old1 = opts[0], opts[1]
            repls = sorted([(old0, w0), (old1, w1)], key=lambda kv: len(kv[0]), reverse=True)
            for src, dst in repls:
                prompt = prompt.replace(src, dst)
                reply = reply.replace(src, dst)
            gold = w0 if gold == old0 else w1
            opts = [w0, w1]
        if sc.is_ambiguous and float(rng.random()) < 0.50:
            ctxs.append(prompt.encode("utf-8"))
            targets.append([0.5, 0.5])
        else:
            ctx_s = f"{prompt}\n{reply}" if sc.is_ambiguous else prompt
            ctxs.append(ctx_s.encode("utf-8"))
            g = opts.index(gold)
            targets.append([1.0, 0.0] if g == 0 else [0.0, 1.0])
        all_opts.extend([o.encode("utf-8") for o in opts])

    xb_x, xn_x, len_x = collate_text_streams(ctxs, device, max_len=180)
    h_x, z_x, _ = mdl.encode_stream(xb_x, xn_x, len_x, n_loops=2)
    xb_o, xn_o, len_o = collate_text_streams(all_opts, device, max_len=48)
    h_o, z_o, _ = mdl.encode_stream(xb_o, xn_o, len_o, n_loops=2)

    losses: list[Tensor] = []
    for i, tg in enumerate(targets):
        lx = int(len_x[i].item())
        o0, o1 = 2 * i, 2 * i + 1
        a0 = late_interact_subset_vmf(h_x[i], lx, h_o[o0], int(len_o[o0].item()))[0]
        a1 = late_interact_subset_vmf(h_x[i], lx, h_o[o1], int(len_o[o1].item()))[0]
        g0 = torch.dot(z_x[i], z_o[o0])
        g1 = torch.dot(z_x[i], z_o[o1])
        lg = torch.stack(
            [
                mdl.kappa_txt() * g0 + mdl.alpha_assoc() * a0,
                mdl.kappa_txt() * g1 + mdl.alpha_assoc() * a1,
            ]
        )
        lp = F.log_softmax(lg, dim=0)
        losses.append(-(torch.tensor(tg, device=device) * lp).sum())
    return torch.stack(losses).mean()


def _loss_p3_step(
    mdl: UnifiedUCLMC201Model,
    rng: np.random.Generator,
    p3_neg: Sequence[ReformulationPair],
    p3_pos: Sequence[ReformulationPair],
    device: torch.device,
    batch_items: int = 20,
) -> Tensor:
    """Lot `P3` équilibré 50/50 (négatifs/positifs `train`) avec symétrisation aléatoire."""
    n_half = batch_items // 2
    chosen = [
        *[p3_neg[int(i)] for i in rng.integers(0, len(p3_neg), size=n_half)],
        *[p3_pos[int(i)] for i in rng.integers(0, len(p3_pos), size=batch_items - n_half)],
    ]
    s1s: list[bytes] = []
    s2s: list[bytes] = []
    ys: list[float] = []
    for p in chosen:
        if float(rng.random()) < 0.5:
            s1s.append(p.sentence1.encode("utf-8"))
            s2s.append(p.sentence2.encode("utf-8"))
        else:
            s1s.append(p.sentence2.encode("utf-8"))
            s2s.append(p.sentence1.encode("utf-8"))
        ys.append(float(p.same_meaning))
    xb1, xn1, l1 = collate_text_streams(s1s, device, max_len=140)
    xb2, xn2, l2 = collate_text_streams(s2s, device, max_len=140)
    h1, z1, q1 = mdl.encode_stream(xb1, xn1, l1, n_loops=2)
    h2, z2, q2 = mdl.encode_stream(xb2, xn2, l2, n_loops=2)
    logits = torch.stack(
        [
            mdl.pair_similarity_logit(
                h1[i], int(l1[i].item()), z1[i], q1[i], h2[i], int(l2[i].item()), z2[i], q2[i]
            )
            for i in range(batch_items)
        ]
    )
    return F.binary_cross_entropy_with_logits(logits, torch.tensor(ys, device=device))


def _loss_lm_step(
    mdl: UnifiedUCLMC201Model,
    rng: np.random.Generator,
    tr_split: SpecSuiteSplit,
    device: torch.device,
    batch_items: int = 10,
) -> Tensor:
    seqs: list[tuple[list[int], NDArray[np.float32], int, int]] = []
    for _ in range(batch_items):
        if float(rng.random()) < 0.35:
            t = tr_split.tasks[int(rng.integers(0, len(tr_split.tasks)))]
            feats, obs_b = _format_p10_obs(t.probe_obs)
            seqs.append(build_lm_sequence(feats, obs_b, (t.python_expr + "\n").encode("utf-8")))
        else:
            dlg = tr_split.dialogues[int(rng.integers(0, len(tr_split.dialogues)))]
            pref = (
                "\n".join(f"{tu.role}: {tu.text}" for tu in dlg.turns[:-1]).encode("utf-8")
                + b"\nassistant: "
            )
            seqs.append(
                build_lm_sequence(
                    None,
                    pref,
                    (dlg.turns[-1].text + "\n").encode("utf-8"),
                    max_prefix_bytes=256,
                    max_target_bytes=160,
                )
            )
    xb, xn, mask = collate_lm_batch(seqs, device)
    logits = mdl.forward_logits(xb, xn, n_loops=2)
    tok_l = F.cross_entropy(
        logits[:, :, :BYTE_VOCAB_SIZE].float().reshape(-1, BYTE_VOCAB_SIZE),
        xb.reshape(-1),
        reduction="none",
    ).view(xb.shape)
    return (tok_l * mask.float()).sum() / mask.float().sum().clamp(min=1.0)


@torch.no_grad()
def _calibrate_adapter_on_train_val(
    adapter: UnifiedUCLMC201Adapter,
    vis_cal: Sequence[VisionSample],
    vis_by_class: Sequence[Sequence[str]],
    p5_cal: Sequence[ClarificationScenario],
    p3_cal: Sequence[ReformulationPair],
    seed: int,
) -> dict[str, float]:
    """Calibre `p5_temp`, `p5_q_post`, `w_pair.bias`, `sens_temp` et `theta_corr` sur `train`."""
    adapter.clear_cache()
    dev = adapter._dev
    mdl = adapter._model

    # 1) Calibration P5 (NLL conjointe tours 1 & 2 sur 32 scénarios train réservés)
    odds_list: list[Tensor] = []
    tgt_list: list[list[float]] = []
    post_ok, post_n = 0, 0
    for sc in p5_cal:
        h_c, z_c, l_c = adapter._encode_candidates(sc.options)
        lg1 = adapter._score_text_vs_candidates(sc.prompt.encode("utf-8"), h_c, z_c, l_c)
        odds_list.append(lg1)
        g = sc.options.index(sc.gold_answer)
        if sc.is_ambiguous:
            tgt_list.append([0.5, 0.5])
            lg2 = adapter._score_text_vs_candidates(
                f"{sc.prompt}\n{sc.user_reply_to_ask}".encode(), h_c, z_c, l_c
            )
            odds_list.append(lg2)
            tgt_list.append([1.0, 0.0] if g == 0 else [0.0, 1.0])
            post_ok += int(sc.options[int(torch.argmax(lg2).item())] == sc.gold_answer)
            post_n += 1
        else:
            tgt_list.append([1.0, 0.0] if g == 0 else [0.0, 1.0])

    best_p5_t, best_nll = 1.0, float("inf")
    for cand_t in (0.05, 0.10, 0.15, 0.25, 0.4, 0.6, 0.8, 1.0, 1.4, 2.0, 3.0):
        nll = 0.0
        for lg, tg in zip(odds_list, tgt_list, strict=True):
            lp = F.log_softmax(lg / cand_t, dim=-1)
            nll += -sum(ti * float(lp[k].item()) for k, ti in enumerate(tg))
        if nll < best_nll:
            best_nll, best_p5_t = nll, cand_t
    # Moyenne a posteriori de Jeffreys Beta(0.5, 0.5) (évite la dégénérescence 1.0 à petit n)
    q_post = (float(post_ok) + 0.5) / (float(post_n) + 1.0)
    adapter.p5_temp = best_p5_t
    adapter.p5_q_post = q_post

    # 2) Calibration du biais P3 (`BCE` sur tranche `train` équilibrée 50/50 réservée)
    p3_logits: list[float] = []
    p3_ys: list[float] = []
    for pair in p3_cal:
        xb, xn, lens = collate_text_streams(
            [pair.sentence1.encode("utf-8"), pair.sentence2.encode("utf-8")], dev, max_len=140
        )
        h_loc, z_u, q_u = mdl.encode_stream(xb, xn, lens, n_loops=2)
        lg_p = mdl.pair_similarity_logit(
            h_loc[0],
            int(lens[0].item()),
            z_u[0],
            q_u[0],
            h_loc[1],
            int(lens[1].item()),
            z_u[1],
            q_u[1],
        )
        p3_logits.append(float(lg_p.item()))
        p3_ys.append(float(pair.same_meaning))
    if p3_logits:
        lg_vec = torch.tensor(p3_logits, device=dev)
        y_p3 = torch.tensor(p3_ys, device=dev)
        best_db, best_bce = 0.0, float("inf")
        for db in np.linspace(-4.0, 4.0, 81):
            db_f = float(db)
            bce = float(F.binary_cross_entropy_with_logits(lg_vec + db_f, y_p3).item())
            if bce < best_bce:
                best_bce, best_db = bce, db_f
        mdl.w_pair.bias.add_(best_db)

    # 3) Calibration `sens_temp` + `epsilon_corr` (prior Laplace 50/50 non informatif sur `vis_cal`)
    h_vc, z_vc, l_vc = adapter._encode_candidates(VISION_LABELS_FR)
    rng = np.random.default_rng(seed + 77)
    s_logits: list[Tensor] = []
    t_probs: list[Tensor] = []
    ys_true: list[int] = []
    for s in vis_cal:
        for noisy in (False, True):
            p = s.patches.copy()
            if noisy:
                p = p + rng.normal(0.0, 0.16, size=p.shape).astype(np.float32)
            xb_s, xn_s, len_s = collate_sensor_streams([p], dev, max_len=16)
            _, z_s, _ = mdl.encode_stream(xb_s, xn_s, len_s, n_loops=2)
            s_logits.append(mdl.kappa_sens() * torch.matmul(z_vc, z_s[0]))
            is_conf = float(rng.random()) < 0.50
            if is_conf:
                ci = (s.true_label_idx + int(rng.integers(1, 10))) % 10
                pool_c = vis_by_class[ci]
                txt = pool_c[int(rng.integers(0, len(pool_c)))].encode("utf-8")
            else:
                txt = s.text_fr.encode("utf-8")
            t_probs.append(
                F.softmax(adapter._score_text_vs_candidates(txt, h_vc, z_vc, l_vc), dim=-1)
            )
            ys_true.append(s.true_label_idx)

    s_mat = torch.stack(s_logits, dim=0)
    t_mat = torch.stack(t_probs, dim=0)
    y_vec = torch.tensor(ys_true, dtype=torch.long, device=dev)

    best_st, best_snll = 1.0, float("inf")
    for st_c in (0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 3.0):
        nll = float(F.cross_entropy(s_mat / st_c, y_vec).item())
        if nll < best_snll:
            best_snll, best_st = nll, st_c
    adapter.sens_temp = best_st

    p_s_cal = F.softmax(s_mat / best_st, dim=-1)
    best_eps, best_fnll = 0.50, float("inf")
    for eps_c in (0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.92):
        un = p_s_cal * ((1.0 - eps_c) * t_mat + eps_c / 10.0)
        pf = un / un.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        nll = float(F.nll_loss(torch.log(pf.clamp(min=1e-9)), y_vec).item())
        if nll < best_fnll:
            best_fnll, best_eps = nll, eps_c
    mdl.theta_corr.copy_(torch.tensor(math.log(best_eps / max(1e-6, 1.0 - best_eps)), device=dev))
    return {
        "p5_temp": best_p5_t,
        "p5_q_post": round(q_post, 4),
        "p3_bias": round(float(mdl.w_pair.bias.item()), 4),
        "sens_temp": best_st,
        "epsilon_corr": best_eps,
        "kappa_sens": round(float(mdl.kappa_sens().item()), 3),
        "kappa_txt": round(float(mdl.kappa_txt().item()), 3),
        "alpha_assoc": round(float(mdl.alpha_assoc().item()), 3),
    }


def train_c201_model(
    mode: str,
    vis_fit: Sequence[VisionSample],
    vis_by_class: Sequence[Sequence[str]],
    p5_fit: Sequence[ClarificationScenario],
    p3_fit_neg: Sequence[ReformulationPair],
    p3_fit_pos: Sequence[ReformulationPair],
    tr_split: SpecSuiteSplit,
    s_width: int,
    n_enc_layers: int,
    steps: int,
    lr_muon: float,
    lr_adam: float,
    seed: int,
    device: torch.device,
) -> tuple[UnifiedUCLMC201Model, dict[str, float]]:
    """Entraîne `C201_Unified` ou une baseline unimodale iso-paramètres (`vision_only`/`text_only`)."""
    _set_seed(seed)
    mdl = build_unified_uclm(s_width=s_width, n_enc_layers=n_enc_layers).to(device)
    muon_p, _, adam_groups, _, _ = build_c193_param_groups(mdl, lr=lr_adam, weight_decay=0.03)
    opt_m = Muon2D(muon_p, lr=lr_muon, momentum=0.95, weight_decay=0.03) if muon_p else None
    opt_a = torch.optim.AdamW(adam_groups, betas=(0.9, 0.98), eps=1e-8)

    rng = np.random.default_rng(seed)
    schedule = ("vis", "p3", "lm", "phy", "p5", "vis", "aud", "p3", "lm", "phy", "p5", "vis")
    mdl.train()
    t0 = time.perf_counter()
    losses_tail: list[float] = []

    for step in range(steps):
        if mode in ("vision_only", "text_only"):
            loss = _loss_vision_step(
                mdl, rng, vis_fit, vis_by_class, mode=mode, device=device, batch_imgs=32
            )
        else:
            slot = schedule[step % len(schedule)]
            if slot == "vis":
                loss = _loss_vision_step(
                    mdl, rng, vis_fit, vis_by_class, mode="unified", device=device, batch_imgs=32
                )
            elif slot == "phy":
                loss = _loss_physics_step(mdl, rng, tr_split, device=device, batch_items=24)
            elif slot == "aud":
                loss = _loss_audio_step(mdl, rng, tr_split, device=device, batch_items=24)
            elif slot == "p5":
                loss = _loss_p5_step(mdl, rng, p5_fit, device=device, batch_items=16)
            elif slot == "p3":
                loss = _loss_p3_step(
                    mdl, rng, p3_fit_neg, p3_fit_pos, device=device, batch_items=20
                )
            else:
                loss = _loss_lm_step(mdl, rng, tr_split, device=device, batch_items=10)

        _backward(loss)
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        mult = _cosine_mult(step, steps)
        if opt_m is not None:
            for pg in opt_m.param_groups:
                pg["lr"] = lr_muon * mult
            opt_m.step()
        for pg in opt_a.param_groups:
            pg["lr"] = lr_adam * mult
        opt_a.step()
        mdl.zero_grad(set_to_none=True)

        lv = float(loss.item())
        if step >= max(0, steps - 50):
            losses_tail.append(lv)
        if (step + 1) % 100 == 0 or step == steps - 1:
            el = time.perf_counter() - t0
            print(
                f"    [{mode}] step {step + 1}/{steps} | loss={lv:.4f} | "
                f"{1000.0 * el / float(step + 1):.1f} ms/step ({el:.1f}s)",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    mdl.eval()
    return mdl, {
        "steps": float(steps),
        "elapsed_s": round(elapsed, 2),
        "ms_per_step": round(1000.0 * elapsed / max(1, steps), 2),
        "mean_loss_last50": round(float(np.mean(losses_tail)) if losses_tail else 0.0, 4),
    }


# ---------------------------------------------------------------------------
# 6. Micro-preuves N0 bloquantes & entrée CLI
# ---------------------------------------------------------------------------


def _assert_zero_if_modality() -> None:
    """Vérifie par AST qu'aucun `if modality` n'existe dans le modèle ni dans l'adaptateur."""
    for cls in (UnifiedUCLMC201Model, UnifiedUCLMC201Adapter):
        tree = ast.parse(inspect.getsource(cls))
        for node in ast.walk(tree):
            if isinstance(node, ast.If | ast.IfExp):
                for sub in ast.walk(node.test):
                    if isinstance(sub, ast.Name) and sub.id == "modality":
                        raise AssertionError(
                            f"Branchement `if modality` détecté dans {cls.__name__}"
                        )


def run_c201_n0_checks(data_dir: Path) -> dict[str, object]:
    """Vérifie `0 if modality`, `Kraft=1`, causalité `byte+num`, `D4`, `B4` et `0` fuite."""
    t0 = time.perf_counter()
    _assert_zero_if_modality()
    h_n0 = run_harness_n0_checks(data_dir)
    assert _as_int(h_n0["train_eval_overlap"]) == 0 and _as_int(h_n0["p10_expr_overlap"]) == 0

    p64 = count_active_and_total_params(build_unified_uclm(64, 2))[0]
    p96 = count_active_and_total_params(build_unified_uclm(96, 2))[0]
    p128 = count_active_and_total_params(build_unified_uclm(128, 2))[0]
    assert p64 < p96 < p128

    torch.manual_seed(201)
    mdl = build_unified_uclm(64, 2)
    mdl.eval()
    dev = torch.device("cpu")

    xb = torch.randint(1, BYTE_VOCAB_SIZE, (2, 24), dtype=torch.long)
    xn_z = torch.zeros((2, 24, D_NUM_C201), dtype=torch.float32)
    with torch.no_grad():
        lg_none = mdl.forward_logits(xb, None, n_loops=2)
        lg_zero = mdl.forward_logits(xb, xn_z, n_loops=2)
        num_zero_err = float((lg_none - lg_zero).abs().max().item())
        assert num_zero_err < 1e-6

        kraft_err = float(
            (F.softmax(lg_none[:, :, :BYTE_VOCAB_SIZE].float(), dim=-1).sum(-1) - 1.0)
            .abs()
            .max()
            .item()
        )
        assert kraft_err < 1e-5

        k_cut = 10
        xb_m = xb.clone()
        xb_m[:, k_cut:] = 77
        xn_a = torch.randn((2, 24, D_NUM_C201))
        xn_b = xn_a.clone()
        xn_b[:, k_cut:] = 9.5
        causal_err = float(
            (
                mdl.forward_logits(xb, xn_a, 2)[:, : k_cut + 1]
                - mdl.forward_logits(xb_m, xn_b, 2)[:, : k_cut + 1]
            )
            .abs()
            .max()
            .item()
        )
        assert causal_err < 1e-5

        # Non-commutativité B4 (`A est affluent de B` != `B est affluent de A`)
        xb_ab, xn_ab, l_ab = collate_text_streams(
            [b"Alpha est un affluent de Beta.", b"Beta est un affluent de Alpha."], dev
        )
        _, z_ab, _ = mdl.encode_stream(xb_ab, xn_ab, l_ab, n_loops=2)
        b4_l2_diff = float((z_ab[0] - z_ab[1]).norm().item())
        assert b4_l2_diff > 1e-3, f"Représentation commutative : {b4_l2_diff}"

    adapter = UnifiedUCLMC201Adapter(mdl, n_loops=2)
    fp = np.random.default_rng(201).normal(size=(8, 6)).astype(np.float32)
    _, p_v, _ = adapter.predict_multimodal("vision", fp, "test", ("a", "b"))
    _, p_u, _ = adapter.predict_multimodal("modalite_inconnue_xyz", fp, "test", ("a", "b"))
    mod_inv_err = float(np.max(np.abs(p_v - p_u)))
    assert mod_inv_err == 0.0

    # Symétrie P3, invariance d'ordre des options P5, génération incrémentale et P10 (mod + abs)
    sym_err = abs(
        adapter.score_reformulation("Alpha suit Beta.", "Beta précède Alpha.")
        - adapter.score_reformulation("Beta précède Alpha.", "Alpha suit Beta.")
    )
    assert sym_err < 1e-6, f"Score P3 non symétrique : {sym_err}"
    p5_ab, _ = adapter._p5_option_posterior("Choisis opt_one", ("opt_one", "opt_two"), None)
    p5_ba, _ = adapter._p5_option_posterior("Choisis opt_one", ("opt_two", "opt_one"), None)
    p5_ord_err = abs(float(p5_ab[0]) - float(p5_ba[1]))
    assert p5_ord_err < 1e-5, f"Postérieure P5 sensible à l'ordre des options : {p5_ord_err}"
    assert len(adapter.generate_bytes(b"Bonjour ", max_bytes=8)) > 0
    probed: list[int] = []

    def _pm(x: int) -> int:
        probed.append(x)
        return (3 * x + 1) % 5

    assert adapter.discover_and_predict_p10(_pm, (-2, 0, 2, 5, 8), 11)[0] == 4 and 11 not in probed
    probed_abs: list[int] = []

    def _pabs(x: int) -> int:
        probed_abs.append(x)
        return 2 * abs(x - 3) + 1

    assert (
        adapter.discover_and_predict_p10(_pabs, (-2, 0, 2, 5, 8), 11)[0] == 17
        and 11 not in probed_abs
    )

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "params_d4_scaling": {"S64": p64, "S96": p96, "S128": p128},
        "num_zero_err": round(num_zero_err, 8),
        "kraft_max_err": round(kraft_err, 8),
        "causal_byte_num_err": round(causal_err, 8),
        "b4_order_l2_diff": round(b4_l2_diff, 4),
        "modality_invariance_err": mod_inv_err,
        "p3_symmetry_err": round(sym_err, 8),
        "p5_option_order_err": round(p5_ord_err, 8),
        "p10_expr_overlap": 0,
        "train_eval_overlap": 0,
        "zero_if_modality_ast": True,
    }


def _eval_vision_noisy_unimodal(
    adapter: SpecModelAdapter, ev_split: SpecSuiteSplit, limit: int
) -> float:
    ok, tot = 0, 0
    for s in ev_split.vision[:limit]:
        if s.patches_noisy is None:
            continue
        p, _, _ = adapter.predict_multimodal("vision", s.patches_noisy, None, VISION_LABELS_FR)
        ok += int(p == s.true_label_idx)
        tot += 1
    return round(float(ok) / float(max(1, tot)), 4)


def _eval_vision_clean_agree_only(
    adapter: SpecModelAdapter, ev_split: SpecSuiteSplit, limit: int
) -> float:
    ok, tot = 0, 0
    for s in ev_split.vision[:limit]:
        if s.counterfactual_b7_conflict:
            continue
        p, _, _ = adapter.predict_multimodal("vision", s.patches, s.text_fr, VISION_LABELS_FR)
        ok += int(p == s.true_label_idx)
        tot += 1
    return round(float(ok) / float(max(1, tot)), 4)


def _eval_physics_b7_override(
    adapter: SpecModelAdapter, ev_split: SpecSuiteSplit, limit: int
) -> tuple[float, int]:
    """Mesure `B7` sur Physique en associant à chaque trajectoire un vrai texte de classe opposée."""
    items = ev_split.physics[:limit]
    low_txt = next((s.text_fr for s in items if s.damping < 0.5), None)
    high_txt = next((s.text_fr for s in items if s.damping >= 0.5), None)
    if low_txt is None or high_txt is None:
        return 0.0, 0
    ok = 0
    for s in items:
        gold = 1 if s.damping >= 0.5 else 0
        wrong_txt = low_txt if gold == 1 else high_txt
        p, _, _ = adapter.predict_multimodal("physics", s.trajectory, wrong_txt, PHYSICS_LABELS_FR)
        ok += int(p == gold)
    return round(float(ok) / float(len(items)), 4), len(items)


def _eval_p7_pareto_curve(
    adapter: UnifiedUCLMC201Adapter,
    ev_split: SpecSuiteSplit,
    limit: int,
    eps_grid: Sequence[float] = (0.20, 0.35, 0.50, 0.70, 0.85),
) -> list[dict[str, float]]:
    """Courbe de Pareto diagnostique `post-hoc` sur `epsilon_corr` (NON utilisée pour calibrer)."""
    mdl = adapter._model
    dev = adapter._dev
    vis_items = ev_split.vision[:limit]
    aud_items = ev_split.audio[:limit]
    vc_list: list[tuple[Tensor, Tensor | None, Tensor, int, bool]] = []
    for s in vis_items:
        _, p_sc, _ = adapter.predict_multimodal("vision", s.patches, None, VISION_LABELS_FR)
        _, p_t, _ = adapter.predict_multimodal("vision", None, s.text_fr, VISION_LABELS_FR)
        p_sn_t: Tensor | None = None
        if s.patches_noisy is not None:
            _, p_sn, _ = adapter.predict_multimodal(
                "vision", s.patches_noisy, None, VISION_LABELS_FR
            )
            p_sn_t = torch.from_numpy(p_sn).to(dev)
        vc_list.append(
            (
                torch.from_numpy(p_sc).to(dev),
                p_sn_t,
                torch.from_numpy(p_t).to(dev),
                s.true_label_idx,
                s.counterfactual_b7_conflict,
            )
        )
    ac_list: list[tuple[Tensor, Tensor, int]] = []
    for idx, sa in enumerate(aud_items):
        raw_cands = [sa.transcript_fr] + [
            ev_split.audio[(idx + off * 7) % len(ev_split.audio)].transcript_fr for off in (1, 2, 3)
        ]
        gold_a = idx % 4
        cands = [raw_cands[(j - gold_a) % 4] for j in range(4)]
        hint = sa.transcript_fr[: max(8, len(sa.transcript_fr) // 3)]
        _, p_as, _ = adapter.predict_multimodal("audio", sa.frames, None, cands)
        _, p_at, _ = adapter.predict_multimodal("audio", None, hint, cands)
        ac_list.append((torch.from_numpy(p_as).to(dev), torch.from_numpy(p_at).to(dev), gold_a))

    saved_theta = float(mdl.theta_corr.detach().item())
    rows: list[dict[str, float]] = []
    try:
        with torch.no_grad():
            for eps in eps_grid:
                mdl.theta_corr.copy_(torch.tensor(math.log(eps / (1.0 - eps)), device=dev))
                bi_ok, ns_ok, ns_n, b7_ok, b7_n, ag_ok, ag_n = 0, 0, 0, 0, 0, 0, 0
                for p_sc_t, p_sn_cur, p_t_t, yt, is_b7 in vc_list:
                    pred_c = int(torch.argmax(mdl.fuse_sensor_and_text_probs(p_sc_t, p_t_t)).item())
                    bi_ok += int(pred_c == yt)
                    if is_b7:
                        b7_n += 1
                        b7_ok += int(pred_c == yt)
                    else:
                        ag_n += 1
                        ag_ok += int(pred_c == yt)
                    if p_sn_cur is not None:
                        ns_n += 1
                        pred_n = int(
                            torch.argmax(mdl.fuse_sensor_and_text_probs(p_sn_cur, p_t_t)).item()
                        )
                        ns_ok += int(pred_n == yt)
                au_ok = sum(
                    int(torch.argmax(mdl.fuse_sensor_and_text_probs(pa, pt)).item()) == ga
                    for pa, pt, ga in ac_list
                )
                rows.append(
                    {
                        "epsilon": round(float(eps), 3),
                        "vision_bimodal_acc": round(bi_ok / max(1, len(vc_list)), 4),
                        "vision_noisy_acc": round(ns_ok / max(1, ns_n), 4),
                        "vision_b7_override_acc": round(b7_ok / max(1, b7_n), 4),
                        "vision_agree_only_acc": round(ag_ok / max(1, ag_n), 4),
                        "audio_bimodal_acc": round(au_ok / max(1, len(ac_list)), 4),
                    }
                )
    finally:
        with torch.no_grad():
            mdl.theta_corr.copy_(torch.tensor(saved_theta, device=dev))
    return rows


def _eval_p3_pawsx_only(
    adapter: SpecModelAdapter, ev_split: SpecSuiteSplit, limit: int
) -> tuple[float, float, int]:
    """Calcule `(auc, acc, n)` strictement sur les paires `pawsx_fr` (comparaison directe C200)."""
    paws = [p for p in ev_split.pairs[:limit] if p.source == "pawsx_fr"]
    if not paws:
        return 0.5, 0.0, 0
    scores = [adapter.score_reformulation(p.sentence1, p.sentence2) for p in paws]
    labels = [p.same_meaning for p in paws]
    acc = sum((1 if s >= 0.5 else 0) == y for s, y in zip(scores, labels, strict=True)) / float(
        len(paws)
    )
    return round(_roc_auc(labels, scores), 4), round(acc, 4), len(paws)


def _eval_p5_diagnostics(
    adapter: SpecModelAdapter, ev_split: SpecSuiteSplit, limit: int
) -> tuple[int, int, SampleTrace | None]:
    """Compte `(wrong_count, abstain_count)` et capture le pire exemple sous-optimal `P5`."""
    wrong, abstain = 0, 0
    worst_regret = 0.0
    worst_trace: SampleTrace | None = None
    for sc in ev_split.scenarios[:limit]:
        act1, ans1, tr1 = adapter.decide_clarification(sc.prompt, sc.options, None)
        cost = sc.u_ask if act1 == "a_ask" else 0.0
        if act1 == "a_ask":
            act_f, ans_f, tr2 = adapter.decide_clarification(
                sc.prompt, sc.options, sc.user_reply_to_ask
            )
            trace = f"{tr1} | reply={sc.user_reply_to_ask!r} -> {tr2}"
        else:
            act_f, ans_f, trace = act1, ans1, tr1
        if act_f == "abstain":
            u = cost + sc.u_abstain
            abstain += 1
        elif ans_f == sc.gold_answer:
            u = cost + sc.u_correct
        else:
            u = cost + sc.u_wrong
            wrong += 1
        u_opt = (sc.u_correct + sc.u_ask) if sc.is_ambiguous else sc.u_correct
        regret = u_opt - u
        if regret > worst_regret + 1e-9:
            worst_regret = regret
            worst_trace = SampleTrace(
                "P5_clarification",
                "BAD",
                sc.sample_id,
                f"prompt={sc.prompt} | options={list(sc.options)} | ambig={sc.is_ambiguous}",
                f"optimal_action={sc.optimal_action}, gold={sc.gold_answer}, u_opt={u_opt:.2f}",
                f"act1={act1}, act_f={act_f}, final={ans_f}, u={u:.2f} (regret={regret:.2f}) | {trace}",
            )
    return wrong, abstain, worst_trace


def main() -> None:
    parser = argparse.ArgumentParser(description="C201 — Cœur UCLM unifié sur SpecSuite.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--n0-only", action="store_true")
    parser.add_argument("--s-width", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=1200, help="Pas d'entraînement unifié.")
    parser.add_argument("--baseline-steps", type=int, default=300, help="Pas baselines unimodales.")
    parser.add_argument(
        "--limit", type=int, default=500, help="Max exemples par banc `eval_hidden` (500 = 100 %)."
    )
    parser.add_argument("--seed", type=int, default=201)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args()

    t_all = time.perf_counter()
    print("=== [C201] Micro-preuves N0 ===", flush=True)
    n0 = run_c201_n0_checks(args.data_dir)
    print(json.dumps(n0, indent=2, ensure_ascii=False), flush=True)
    if args.n0_only:
        return

    dev = torch.device("cpu")
    tr_split = load_spec_suite_split(args.data_dir, "train")
    ev_split = load_spec_suite_split(args.data_dir, "eval_hidden")
    vis_cut = (len(tr_split.vision) * 85) // 100
    vis_fit, vis_cal = tr_split.vision[:vis_cut], tr_split.vision[vis_cut:]
    vis_by_class = _index_vision_texts_by_class(vis_fit)
    p5_cut = (len(tr_split.scenarios) * 80) // 100
    p5_fit, p5_cal = tr_split.scenarios[:p5_cut], tr_split.scenarios[p5_cut:]

    # Découpage P3 `train` équilibré 50/50 (mélangé de façon déterministe avant prélèvement `cal`)
    rng_split = np.random.default_rng(args.seed + 13)
    p3_neg_all = [p for p in tr_split.pairs if p.same_meaning == 0]
    p3_pos_all = [p for p in tr_split.pairs if p.same_meaning == 1]
    neg_ord = rng_split.permutation(len(p3_neg_all))
    pos_ord = rng_split.permutation(len(p3_pos_all))
    p3_neg_shuf = [p3_neg_all[int(i)] for i in neg_ord]
    p3_pos_shuf = [p3_pos_all[int(i)] for i in pos_ord]
    p3_cal_n = min(100, len(p3_neg_shuf) // 4, len(p3_pos_shuf) // 4)
    p3_fit_neg, p3_fit_pos = p3_neg_shuf[:-p3_cal_n], p3_pos_shuf[:-p3_cal_n]
    p3_cal = [*p3_neg_shuf[-p3_cal_n:], *p3_pos_shuf[-p3_cal_n:]]

    # 1) Baselines unimodales iso-paramètres (et iso-pas vision : 300 pas x batch 32)
    print("\n=== [C201] Baseline iso-paramètres Vision-only ===", flush=True)
    mdl_vo, st_vo = train_c201_model(
        "vision_only",
        vis_fit,
        vis_by_class,
        p5_fit,
        p3_fit_neg,
        p3_fit_pos,
        tr_split,
        args.s_width,
        args.n_layers,
        args.baseline_steps,
        0.02,
        5e-3,
        args.seed,
        dev,
    )
    ad_vo = UnifiedUCLMC201Adapter(mdl_vo, name="C201_VisionOnly_iso")
    vo_clean = sum(
        ad_vo.predict_multimodal("vision", s.patches, None, VISION_LABELS_FR)[0] == s.true_label_idx
        for s in ev_split.vision[: args.limit]
    ) / float(max(1, len(ev_split.vision[: args.limit])))
    vo_noisy = _eval_vision_noisy_unimodal(ad_vo, ev_split, args.limit)
    print(
        f"  Vision-only ({st_vo['elapsed_s']}s): clean={vo_clean:.4f} noisy={vo_noisy:.4f}",
        flush=True,
    )

    print("\n=== [C201] Baseline iso-paramètres Text-only ===", flush=True)
    mdl_to, st_to = train_c201_model(
        "text_only",
        vis_fit,
        vis_by_class,
        p5_fit,
        p3_fit_neg,
        p3_fit_pos,
        tr_split,
        args.s_width,
        args.n_layers,
        args.baseline_steps,
        0.02,
        5e-3,
        args.seed + 1,
        dev,
    )
    ad_to = UnifiedUCLMC201Adapter(mdl_to, name="C201_TextOnly_iso")
    to_acc = sum(
        ad_to.predict_multimodal("vision", None, s.text_fr, VISION_LABELS_FR)[0] == s.true_label_idx
        for s in ev_split.vision[: args.limit]
    ) / float(max(1, len(ev_split.vision[: args.limit])))
    b7_items = [s for s in ev_split.vision[: args.limit] if s.counterfactual_b7_conflict]
    to_b7 = sum(
        ad_to.predict_multimodal("vision", None, s.text_fr, VISION_LABELS_FR)[0] == s.true_label_idx
        for s in b7_items
    ) / float(max(1, len(b7_items)))
    print(
        f"  Text-only ({st_to['elapsed_s']}s): text_acc={to_acc:.4f} b7_ov={to_b7:.4f}", flush=True
    )

    # 2) Modèle unique `C201_Unified`
    print(
        f"\n=== [C201] Entraînement C201_Unified (S={args.s_width}, L={args.n_layers}, steps={args.steps}) ===",
        flush=True,
    )
    mdl_u, st_u = train_c201_model(
        "unified",
        vis_fit,
        vis_by_class,
        p5_fit,
        p3_fit_neg,
        p3_fit_pos,
        tr_split,
        args.s_width,
        args.n_layers,
        args.steps,
        0.02,
        5e-3,
        args.seed,
        dev,
    )
    act_u = count_active_and_total_params(mdl_u)[0]
    assert (
        act_u
        == count_active_and_total_params(mdl_vo)[0]
        == count_active_and_total_params(mdl_to)[0]
    )

    ad_u = UnifiedUCLMC201Adapter(mdl_u, name=f"C201_Unified_UCLM_S{args.s_width}")
    cal_info = _calibrate_adapter_on_train_val(
        ad_u, vis_cal, vis_by_class, p5_cal, p3_cal, args.seed
    )
    ad_u.clear_cache()
    print(f"  Unified ({st_u['elapsed_s']}s, {act_u:,} params) | cal={cal_info}", flush=True)

    # 3) Évaluation complète via `spec_suite_harness.py`
    print("\n=== [C201] Évaluation complète via spec_suite_harness ===", flush=True)
    t_ev = time.perf_counter()
    p3_p9, tr_p3 = evaluate_p3_p9(ad_u, ev_split, limit=args.limit)
    paws_auc, paws_acc, paws_n = _eval_p3_pawsx_only(ad_u, ev_split, args.limit)
    p3_p9["p3_pawsx_only_n"] = paws_n
    p3_p9["p3_pawsx_only_auc"] = paws_auc
    p3_p9["p3_pawsx_only_acc"] = paws_acc

    p5, tr_p5 = evaluate_p5_clarification(ad_u, ev_split, limit=args.limit)
    p5_wrong, p5_abs, p5_worst_bad = _eval_p5_diagnostics(ad_u, ev_split, args.limit)
    p5["wrong_answer_count"] = p5_wrong
    p5["abstain_count"] = p5_abs
    if p5_worst_bad is not None and not any(t.kind == "BAD" for t in tr_p5):
        tr_p5.append(p5_worst_bad)

    p7, tr_p7 = evaluate_p7_multimodal(ad_u, ev_split, limit=args.limit)
    p7["vision_noisy_unimodal_acc"] = _eval_vision_noisy_unimodal(ad_u, ev_split, args.limit)
    p7["vision_bimodal_agree_only_acc"] = _eval_vision_clean_agree_only(ad_u, ev_split, args.limit)
    phy_b7_acc, phy_b7_n = _eval_physics_b7_override(ad_u, ev_split, args.limit)
    p7["physics_b7_conflict_n"] = phy_b7_n
    p7["physics_b7_override_acc"] = phy_b7_acc
    p7_pareto = _eval_p7_pareto_curve(ad_u, ev_split, args.limit)

    p10, tr_p10 = evaluate_p10_active_discovery(ad_u, ev_split, limit=args.limit)

    p10_ablation: dict[str, object] = {}
    for ab_mode in ("pure_neural", "fixed_4_mdl", "active_eig_mdl_only"):
        ad_ab = UnifiedUCLMC201Adapter(
            mdl_u,
            name=f"C201_{ab_mode}",
            p10_mode=ab_mode,
            p10_neural_beta=0.0,
        )
        p10_ablation[ab_mode] = evaluate_p10_active_discovery(ad_ab, ev_split, limit=args.limit)[0]
    p10_ablation["active_eig_uclm"] = p10

    all_traces: list[SampleTrace] = [*tr_p3, *tr_p5, *tr_p7, *tr_p10]
    # Trace explicite si un banc atteint 0 % ou 100 % sur `eval_hidden` (règle 1 BON + 1 MAUVAIS)
    for bench_name in (
        "P3_reformulation",
        "P9_dialogues",
        "P5_clarification",
        "P7_vision_b7",
        "P7_audio",
        "P7_physics",
        "P10_active_discovery",
    ):
        kinds = {t.kind for t in all_traces if t.bench == bench_name}
        for req_k in ("GOOD", "BAD"):
            if req_k not in kinds:
                all_traces.append(
                    SampleTrace(
                        bench_name,
                        req_k,
                        "none",
                        f"Aucun exemple {req_k} observé sur `{bench_name}` (`eval_hidden`).",
                        "N/A",
                        "0 occurrence réelle (score 100 % ou 0 % sur ce sous-banc).",
                    )
                )
    ev_elapsed = round(time.perf_counter() - t_ev, 2)

    report: dict[str, object] = {
        "experiment": "C201_unified_spec_core",
        "adapter": ad_u.name,
        "split": "eval_hidden",
        "s_width": args.s_width,
        "n_enc_layers": args.n_layers,
        "active_params_iso": act_u,
        "limit": args.limit,
        "elapsed_s": ev_elapsed,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "calibration_train_val": cal_info,
        "n0_checks": n0,
        "train_stats": {"unified": st_u, "vision_only_iso": st_vo, "text_only_iso": st_to},
        "iso_baselines_p7": {
            "vision_only_iso": {
                "vision_unimodal_acc": round(vo_clean, 4),
                "vision_noisy_unimodal_acc": vo_noisy,
            },
            "text_only_iso": {
                "vision_text_only_acc": round(to_acc, 4),
                "vision_b7_override_acc": round(to_b7, 4),
            },
        },
        "P3_P9": p3_p9,
        "P5_clarification": p5,
        "P7_multimodal": p7,
        "P7_b7_pareto_diagnostic": p7_pareto,
        "P10_active_discovery": p10,
        "P10_ablation": p10_ablation,
        "samples": [
            {
                "bench": t.bench,
                "kind": t.kind,
                "sample_id": t.sample_id,
                "prompt_or_input": t.prompt_or_input,
                "expected": t.expected,
                "raw_output": t.raw_output,
            }
            for t in all_traces
        ],
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    md_body = render_markdown_report(report, all_traces)
    md_extra = [
        "",
        "## 3. Baselines unimodales iso-paramètres & Ablation `P10`",
        "",
        f"- **Paramètres actifs identiques** : `{act_u:,}` (`0.0 %` d'écart entre `Unified`, `Vision-only` et `Text-only`).",
        f"- **Calibration `train-val` (`0` fuite `eval_hidden`)** : `{cal_info}`.",
        "",
        "### Baselines `P7` iso-paramètres",
        "```json",
        json.dumps(report["iso_baselines_p7"], indent=2, ensure_ascii=False),
        "```",
        "",
        "### Courbe de Pareto `P7 / B7` (diagnostique post-hoc, NON utilisée pour calibrer `epsilon_corr`)",
        "```json",
        json.dumps(p7_pareto, indent=2, ensure_ascii=False),
        "```",
        "",
        "### Ablation `P10` (`fixed_4_mdl` et `active_eig_mdl_only` sans prior neural)",
        "```json",
        json.dumps(p10_ablation, indent=2, ensure_ascii=False),
        "```",
        "",
    ]
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(md_body + "\n".join(md_extra), encoding="utf-8")

    print(
        json.dumps(
            {
                "total_elapsed_s": report["total_elapsed_s"],
                "calibration_train_val": cal_info,
                "P3_P9": p3_p9,
                "P5_clarification": p5,
                "P7_multimodal": p7,
                "iso_baselines_p7": report["iso_baselines_p7"],
                "P10_active_discovery": p10,
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
