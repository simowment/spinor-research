"""Banc unifié N2 GPU (`ROADMAP.md` §4) : témoin nu `B0_opt` vs cœur sobre `D4_FastWY` + 3 ablations T92.

Implémente 4 volets réels (0 mock) et 6 portes mathématiques N0 (`--n0-only`, < 10 s CPU) :
  - Volet 1 (Prose FR réelle, 10 Mo -> val 256 Ko, 3 graines, temps mural égal) :
      `B0_opt` (`ModernTransformerLM` BF16 + SDPA + compile + MuonAdamW)
      vs `B0_opt + EMA-RMS` (readout EMA + restauration de norme par ligne, 0 surcoût)
      vs `D4_FastWY` (`ACOLFastProseLM` état O(1), évalué brut, EMA-RMS et streaming continu 64 Ko).
  - Volet 2 (Multimodal perceptif bruité `D5` sur `data/spec_suite/p7_multimodal/`, 3 graines) :
      Vision CIFAR-10 propre/bruitée (`patches_noisy`), Audio SIWIS FR, Physique RK4 (`t+1..t+16`).
      Compare 4 bras à facteurs découplés : `B0_opt_MM`, `D4_Supervised`, `D4_ReconMSE` et
      `D4_ProdCode_D5` (codes produit discrets EMA 1/N_k + anti-collapse pré-activation + Kraft=1).
  - Volet 3 (Compaction GPU réelle par blocs actifs `T92-P3` / `D2`) :
      Mesure la parité avant+arrière et le vrai speedup mural CUDA (`B=32`, `T in {512, 1024}`,
      `p_wake in {1.0, 0.25, 0.10}`) de `D4_Compacted` vs `D4_Dense` et `B0_opt`.
  - Volet 4 (Mémoire externe 1-shot découplée à probation 2-niveaux `T92-P1` / `P8` / `R2`) :
      Branchée sur les vraies représentations `D4_FastWY` gelées sur les paires de reformulations
      `data/spec_suite/p3_p9_reformulation/pairs_eval_hidden.jsonl` + 50 % `Noisy TV` + révision `B7`.

Enregistre obligatoirement >= 1 vrai exemple BON et >= 1 vrai exemple MAUVAIS par banc (`AGENTS.md`).

Usage :
    uv run --project oracle python -u oracle/bench_n2_unified.py --n0-only
    uv run --project oracle python -u oracle/bench_n2_unified.py --dry-run
    uv run --project oracle python -u oracle/bench_n2_unified.py --device cuda --seeds 0,1,2 --volets 1,2,3,4
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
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

from oracle.acol_fast_prose import (
    _HAS_TRITON,
    BYTE_VOCAB,
    ACOLFastProseLM,
    FastWYBlockV2,
    FastWYConfig,
    MuonAdamW,
)
from oracle.bench_prose_duel_gpu import ModernTransformerBlock, ModernTransformerLM

DEFAULT_OUT = ROOT / "experiments" / "research" / "results" / "bench_n2_unified.json"
DEFAULT_N0_OUT = ROOT / "experiments" / "research" / "results" / "bench_n2_unified_n0.json"
FR_TRAIN_PATH = ROOT / "data" / "train_multidomain" / "general_fr.txt"
FR_VAL_PATH = ROOT / "data" / "derived" / "oracle" / "test.txt"
SPEC_DIR = ROOT / "data" / "spec_suite"

PROSE_PROMPTS = (
    "La science moderne repose sur l'observation et ",
    "Dans un système physique isolé, l'énergie ",
    "Pour comprendre un texte complexe, il faut ",
    "Au début du vingtième siècle, les chercheurs ",
)


def _seed_all(seed: int) -> None:
    """Fixe les générateurs Python, NumPy et PyTorch pour reproductibilité stricte."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync(device: torch.device) -> None:
    """Synchronise CUDA avant mesure murale."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _compute_ece_multiclass(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Calcule l'Expected Calibration Error (ECE) exact sur probabilités normalisées."""
    if len(targets) == 0:
        return 0.0
    confs = probs.max(axis=-1)
    preds = probs.argmax(axis=-1)
    correct = (preds == targets).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(targets))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        if np.any(mask):
            ece += (float(mask.sum()) / n) * abs(
                float(correct[mask].mean()) - float(confs[mask].mean())
            )
    return float(ece)


def _mean_std(vals: list[float]) -> dict[str, float]:
    """Retourne moyenne et écart-type exacts d'une liste de mesures."""
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()) if len(arr) else 0.0,
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
    }


def _cosine_lr(step: int, total_steps: int, warmup_steps: int) -> float:
    """Calcule le facteur LR warmup linéaire + décroissance cosinus vers 0.1."""
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


# ============================================================================
# 1. Readout EMA + Restauration de norme par ligne (PR #434, 0 surcoût train)
# ============================================================================
class EmaRmsReadout:
    """Maintient un EMA des poids et restaure la norme RMS par ligne pour annuler le biais Jensen."""

    def __init__(self, model: nn.Module, tau_ema: float = 80.0, tau_rms: float = 40.0) -> None:
        self.decay_ema = math.exp(-1.0 / max(1.0, tau_ema))
        self.decay_rms = math.exp(-1.0 / max(1.0, tau_rms))
        self.ema_params: list[Tensor] = []
        self.rms_sq: list[Tensor | None] = []
        self.initialized = False
        self._params: list[nn.Parameter] = [p for p in model.parameters() if p.requires_grad]

    @torch.no_grad()
    def update(self) -> None:
        """Met à jour les tampons EMA et RMS-carré par ligne sans gradient."""
        if not self.initialized:
            self.ema_params = [p.detach().float().clone() for p in self._params]
            self.rms_sq = [
                p.detach().float().pow(2).sum(dim=1, keepdim=True) if p.ndim == 2 else None
                for p in self._params
            ]
            self.initialized = True
            return
        d_e = self.decay_ema
        d_r = self.decay_rms
        for idx, p in enumerate(self._params):
            pf = p.detach().float()
            self.ema_params[idx].mul_(d_e).add_(pf, alpha=1.0 - d_e)
            rsq = self.rms_sq[idx]
            if rsq is not None:
                cur_sq = pf.pow(2).sum(dim=1, keepdim=True)
                rsq.mul_(d_r).add_(cur_sq, alpha=1.0 - d_r)

    @torch.no_grad()
    def apply_and_stash(self) -> list[Tensor]:
        """Applique les poids EMA restaurés en norme par ligne et retourne les originaux."""
        stash = [p.detach().clone() for p in self._params]
        if not self.initialized:
            return stash
        for idx, p in enumerate(self._params):
            target = self.ema_params[idx].clone()
            rsq = self.rms_sq[idx]
            if rsq is not None:
                cur_norm = target.norm(dim=1, keepdim=True).clamp_min(1e-12)
                target.mul_(rsq.sqrt() / cur_norm)
            p.copy_(target.to(p.dtype))
        return stash

    @torch.no_grad()
    def restore(self, stash: list[Tensor]) -> None:
        """Restaure les poids originaux avant la suite de l'entraînement."""
        for p, s in zip(self._params, stash, strict=True):
            p.copy_(s)


# ============================================================================
# 2. Brique D5 : Codes Produit Discrets EMA 1/N_k + Anti-Collapse Pré-Activation
# ============================================================================
class ProductCodeQuantizerD5(nn.Module):
    """Quantificateur par codes produit discrets (`M` sous-espaces x `K` prototypes) pour `D5`.

    Garantit :
      - Pas de reconstruction du bruit exogène brut : produit des indices discrets `z in {0..K-1}^M`
        comme cible latente prédictive.
      - Mise à jour des prototypes par EMA préconditionnée par la masse `1 / N_k` (sans LR à régler,
        évite la lenteur des codes rares).
      - Régularisation anti-collapse appliquée sur la pré-activation linéaire (zéro biais de kurtosis
        d'ordre 4 sur mélanges multimodaux).
    """

    def __init__(
        self,
        d_in: int,
        n_sub: int = 4,
        n_codes: int = 16,
        ema_decay: float = 0.96,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        assert d_in % n_sub == 0, f"d_in ({d_in}) doit être divisible par n_sub ({n_sub})"
        self.d_in = d_in
        self.n_sub = n_sub
        self.d_sub = d_in // n_sub
        self.n_codes = n_codes
        self.ema_decay = ema_decay
        self.eps = eps

        self.proj = nn.Linear(d_in, d_in, bias=False)
        self.register_buffer(
            "codebook", F.normalize(torch.randn(n_sub, n_codes, self.d_sub), dim=-1)
        )
        self.register_buffer("cluster_mass", torch.ones(n_sub, n_codes))
        self.register_buffer("embed_sum", self.codebook.clone())

    def pre_activation_anti_collapse_loss(self, pre: Tensor) -> Tensor:
        """Régularise variance et covariance sur la pré-activation linéaire (avant quantization)."""
        flat = pre.reshape(-1, self.d_in).float()
        if flat.shape[0] < 4:
            return flat.new_zeros(())
        centered = flat - flat.mean(dim=0, keepdim=True)
        std = torch.sqrt(centered.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()
        # Covariance intra-sous-espaces normalisée (complexité O(M * d_sub^2), pas O(D^3))
        sub = centered.view(-1, self.n_sub, self.d_sub)
        sub_std = torch.sqrt(sub.var(dim=0, unbiased=False) + 1e-4)
        sub_norm = sub / sub_std.unsqueeze(0)
        cov = torch.einsum("nmd,nme->mde", sub_norm, sub_norm) / float(flat.shape[0])
        eye = torch.eye(self.d_sub, device=pre.device, dtype=cov.dtype).unsqueeze(0)
        off_diag = cov * (1.0 - eye)
        cov_loss = (off_diag.pow(2).sum(dim=(-1, -2)) / float(max(1, self.d_sub * (self.d_sub - 1)))).mean()
        return var_loss + 0.25 * cov_loss

    def forward(self, x: Tensor, *, update_ema: bool = False) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Retourne `(z_ste, indices [..., M], pre_collapse_loss, k_eff_ratio)`."""
        orig_shape = x.shape[:-1]
        pre = self.proj(x)
        collapse_loss = self.pre_activation_anti_collapse_loss(pre)

        sub = F.normalize(pre.float().reshape(-1, self.n_sub, self.d_sub), dim=-1, eps=self.eps)
        cb = F.normalize(self.codebook.float(), dim=-1, eps=self.eps)  # [M, K, d_sub]
        # Similarité cosinus [N, M, K]
        sims = torch.einsum("nmd,mkd->nmk", sub, cb)
        idx = sims.argmax(dim=-1)  # [N, M]

        if update_ema and self.training:
            with torch.no_grad():
                one_hot = F.one_hot(idx, num_classes=self.n_codes).float()  # [N, M, K]
                mass_batch = one_hot.sum(dim=0)  # [M, K]
                sum_batch = torch.einsum("nmk,nmd->mkd", one_hot, sub)  # [M, K, d_sub]
                self.cluster_mass.mul_(self.ema_decay).add_(mass_batch, alpha=1.0 - self.ema_decay)
                # Préconditionnement réel 1 / N_k par moyenne normalisée du lot (non annulé par F.normalize)
                active = mass_batch > 0
                batch_mean = F.normalize(
                    sum_batch / mass_batch.clamp_min(1.0).unsqueeze(-1), dim=-1, eps=self.eps
                )
                new_cb = torch.where(
                    active.unsqueeze(-1),
                    self.ema_decay * cb + (1.0 - self.ema_decay) * batch_mean,
                    cb,
                )
                # Réanimation douce uniquement pour les codes totalement morts (< 1e-3), sans branchement tensoriel
                dead = self.cluster_mass < 1e-3
                if sub.shape[0] > 0:
                    rand_idx = torch.randint(0, sub.shape[0], (self.n_sub, self.n_codes), device=x.device)
                    repl = sub[rand_idx, torch.arange(self.n_sub, device=x.device)[:, None]]
                    new_cb = torch.where(dead.unsqueeze(-1), repl, new_cb)
                    self.cluster_mass.copy_(torch.where(dead, torch.ones_like(self.cluster_mass), self.cluster_mass))
                self.codebook.copy_(F.normalize(new_cb, dim=-1, eps=self.eps))

        quant = torch.gather(
            self.codebook.float().unsqueeze(0).expand(sub.shape[0], -1, -1, -1),
            2,
            idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, self.d_sub),
        ).squeeze(2)  # [N, M, d_sub]
        # Straight-through estimator
        z_ste = (sub + (quant - sub).detach()).reshape(*orig_shape, self.d_in).to(x.dtype)

        # Nombre effectif de codes utilisés (exp(entropie) / K) moyenné sur les M sous-espaces
        with torch.no_grad():
            probs = F.one_hot(idx, num_classes=self.n_codes).float().mean(dim=0)  # [M, K]
            ent = -(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=-1)
            k_eff_ratio = (ent.exp() / float(self.n_codes)).mean()

        return z_ste, idx.reshape(*orig_shape, self.n_sub), collapse_loss, k_eff_ratio


# ============================================================================
# 3. Modèle multimodal sobre (Volet 2 : B0_opt vs D4_ReconMSE vs D4_ProdCode_D5)
# ============================================================================
class _UnifiedBackbone(nn.Module):
    """Tronc partagé (4 couches) compilable une seule fois par famille (`transformer` ou `fastwy`)."""

    def __init__(
        self,
        *,
        backbone_kind: str,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
    ) -> None:
        super().__init__()
        self.backbone_kind = backbone_kind
        self.d_head = d_model // n_heads
        if backbone_kind == "transformer":
            self.blocks = nn.ModuleList(
                [ModernTransformerBlock(d_model, n_heads, d_ff, n_layers) for _ in range(n_layers)]
            )
        elif backbone_kind == "fastwy":
            self.blocks = nn.ModuleList(
                [
                    FastWYBlockV2(
                        d_model,
                        n_heads,
                        self.d_head,
                        d_ff,
                        n_layers_total=n_layers,
                        layer_idx=i,
                        conv_k=4,
                        chunk_size=16,
                    )
                    for i in range(n_layers)
                ]
            )
        else:
            raise ValueError(f"backbone_kind inconnu : {backbone_kind}")
        self.norm_f = nn.RMSNorm(d_model)

    def forward(self, h: Tensor) -> Tensor:
        if self.backbone_kind == "transformer":
            seq_len = h.shape[1]
            inv = 1.0 / (
                10000.0
                ** (
                    torch.arange(0, self.d_head, 2, device=h.device, dtype=torch.float32)
                    / self.d_head
                )
            )
            pos = torch.arange(seq_len, device=h.device, dtype=torch.float32)
            ang = torch.outer(pos, inv)
            cos = ang.cos()[None, None, :, :].to(h.dtype)
            sin = ang.sin()[None, None, :, :].to(h.dtype)
            for blk in self.blocks:
                assert isinstance(blk, ModernTransformerBlock)
                h = blk(h, cos, sin)
            res_tf: Tensor = self.norm_f(h)
            return res_tf
        v0: Tensor | None = None
        for blk in self.blocks:
            assert isinstance(blk, FastWYBlockV2)
            h, v0, _, _ = blk(h, v_first=v0)
        res_d4: Tensor = self.norm_f(h)
        return res_d4


class UnifiedMultimodalModel(nn.Module):
    """Modèle multimodal homogène (Vision, Audio, Physique) partageant un seul tronc sobre."""

    def __init__(
        self,
        *,
        backbone_kind: str,  # "transformer" | "fastwy"
        objective_kind: str,  # "supervised" | "recon_mse" | "prodcode_d5"
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 320,
        n_sub: int = 4,
        n_codes: int = 16,
    ) -> None:
        super().__init__()
        self.backbone_kind = backbone_kind
        self.objective_kind = objective_kind
        self.d_model = d_model
        self.d_head = d_model // n_heads
        self.n_sub = n_sub
        self.n_codes = n_codes

        # Encodeurs d'entrée légers (1 projection par modalité continue)
        self.vis_in = nn.Linear(6, d_model)
        self.aud_in = nn.Linear(24, d_model)
        self.phy_in = nn.Linear(2, d_model)
        self.txt_emb = nn.Embedding(BYTE_VOCAB, d_model)
        self.mod_emb = nn.Embedding(4, d_model)  # 0=vis, 1=aud, 2=phy, 3=txt

        self._backbone = _UnifiedBackbone(
            backbone_kind=backbone_kind,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
        )
        # Têtes d'émission calibrées (Kraft = 1 sur discret)
        self.vis_cls = nn.Linear(d_model, 10)
        self.aud_proj = nn.Linear(d_model, d_model, bias=False)
        self.txt_proj = nn.Linear(d_model, d_model, bias=False)
        self.phy_next = nn.Linear(d_model, 2)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

        # Têtes d'objectif perceptif
        self.vis_recon = nn.Linear(d_model, 6) if objective_kind == "recon_mse" else None
        self.aud_recon = nn.Linear(d_model, 24) if objective_kind == "recon_mse" else None
        self.prod_code = (
            ProductCodeQuantizerD5(d_model, n_sub=n_sub, n_codes=n_codes)
            if objective_kind == "prodcode_d5"
            else None
        )
        self.latent_pred = (
            nn.Linear(d_model, n_sub * n_codes) if objective_kind == "prodcode_d5" else None
        )

    def _run_backbone(self, h: Tensor) -> Tensor:
        res: Tensor = self._backbone(h)
        return res

    def encode_vision(self, patches: Tensor) -> Tensor:
        h = self.vis_in(patches) + self.mod_emb.weight[0]
        return self._run_backbone(h)

    def encode_audio(self, frames: Tensor) -> Tensor:
        h = self.aud_in(frames) + self.mod_emb.weight[1]
        return self._run_backbone(h)

    def encode_physics(self, traj: Tensor) -> Tensor:
        h = self.phy_in(traj) + self.mod_emb.weight[2]
        return self._run_backbone(h)

    def encode_text_bytes(self, byte_ids: Tensor) -> Tensor:
        h = self.txt_emb(byte_ids) + self.mod_emb.weight[3]
        return self._run_backbone(h)

    def compute_d5_aux_loss(
        self, h_seq: Tensor, raw_seq: Tensor, recon_head: nn.Linear | None, *, update_ema: bool
    ) -> tuple[Tensor, Tensor]:
        """Calcule la perte auxiliaire perceptive (`ReconMSE` vs `ProdCode_D5` sans reconstruction)."""
        if self.objective_kind == "recon_mse" and recon_head is not None:
            pred_next = recon_head(h_seq[:, :-1, :])
            return F.mse_loss(pred_next, raw_seq[:, 1:, :]), h_seq.new_zeros(())
        if self.objective_kind == "prodcode_d5":
            assert self.prod_code is not None and self.latent_pred is not None
            _, target_codes, collapse_loss, k_eff = self.prod_code(
                h_seq[:, 1:, :].detach(), update_ema=update_ema
            )
            # Aussi appliquer l'anti-collapse sur les états amont non détachés
            collapse_live = self.prod_code.pre_activation_anti_collapse_loss(
                self.prod_code.proj(h_seq[:, :-1, :])
            )
            logits = self.latent_pred(h_seq[:, :-1, :]).reshape(
                -1, self.n_sub, self.n_codes
            )
            pred_loss = F.cross_entropy(
                logits.reshape(-1, self.n_codes), target_codes.reshape(-1)
            )
            return pred_loss + 0.5 * (collapse_loss + collapse_live), k_eff
        return h_seq.new_zeros(()), h_seq.new_zeros(())

    def forward(
        self,
        vx_in: Tensor,
        vis_y: Tensor,
        ax_in: Tensor,
        t_ids: Tensor,
        px: Tensor,
        backbone_mod: nn.Module | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Passe avant unifiée des 4 modalités ; utilise `backbone_mod` (compilé) si fourni."""
        bb = backbone_mod if backbone_mod is not None else self._backbone
        hv: Tensor = bb(self.vis_in(vx_in) + self.mod_emb.weight[0])
        v_logits = self.vis_cls(hv.mean(dim=1))
        loss_v = F.cross_entropy(v_logits.float(), vis_y)
        aux_v, keff_v = self.compute_d5_aux_loss(hv, vx_in, self.vis_recon, update_ema=True)

        ha: Tensor = bb(self.aud_in(ax_in) + self.mod_emb.weight[1])
        ht: Tensor = bb(self.txt_emb(t_ids) + self.mod_emb.weight[3])
        t_mask = (t_ids != 0).float().unsqueeze(-1)
        ht_pool = (ht.float() * t_mask).sum(dim=1) / t_mask.sum(dim=1).clamp_min(1.0)
        ea = F.normalize(self.aud_proj(ha.mean(dim=1)).float(), dim=-1)
        et = F.normalize(self.txt_proj(ht_pool.to(ha.dtype)).float(), dim=-1)
        scale = self.logit_scale.exp().clamp(1.0, 50.0)
        sim_at = scale * (ea @ et.T)
        lbl_a = torch.arange(ax_in.shape[0], device=ax_in.device)
        loss_a = 0.5 * (F.cross_entropy(sim_at, lbl_a) + F.cross_entropy(sim_at.T, lbl_a))
        aux_a, keff_a = self.compute_d5_aux_loss(ha, ax_in, self.aud_recon, update_ema=True)

        hp: Tensor = bb(self.phy_in(px[:, :-1, :]) + self.mod_emb.weight[2])
        pred_dp = self.phy_next(hp)
        loss_p = F.mse_loss((px[:, :-1, :] + pred_dp).float(), px[:, 1:, :].float())

        loss = loss_v + loss_a + 2.0 * loss_p + 0.25 * (aux_v + aux_a)
        keff_mean = 0.5 * (keff_v + keff_a)
        return loss, keff_mean


# ============================================================================
# 4. Brique D2 : Compaction GPU par blocs actifs (zéro padding au max, T92-P3)
# ============================================================================
def run_fastwy_compacted_blocks(
    blocks: nn.ModuleList, x: Tensor, wake_mask: Tensor, block_size: int
) -> Tensor:
    """Exécute `blocks` (`FastWYBlockV2`) uniquement sur les blocs actifs compactés en lot dense.

    Entrées :
      - `x` : `[B, T, D]` (`T` multiple de `block_size`)
      - `wake_mask` : `[B, N_blk]` booléen indiquant les blocs actifs à traiter.
    Garantit :
      - Zéro padding au maximum du lot : les blocs actifs sont compactés en `[N_act, C, D]`.
      - Parité numérique exacte avec l'exécution dense masquée par bloc (avant et gradients).
    """
    bsz, seq_len, d_model = x.shape
    assert seq_len % block_size == 0
    n_blk = seq_len // block_size
    x_blk = x.view(bsz, n_blk, block_size, d_model)
    flat_mask = wake_mask.reshape(-1)
    active_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
    if active_idx.numel() == 0:
        return x
    x_flat = x_blk.reshape(bsz * n_blk, block_size, d_model)
    x_act = x_flat.index_select(0, active_idx)  # [N_act, C, D]

    h = x_act
    v0: Tensor | None = None
    for blk in blocks:
        assert isinstance(blk, FastWYBlockV2)
        h, v0, _, _ = blk(h, v_first=v0)

    out_flat = x_flat.clone()
    out_flat.index_copy_(0, active_idx, h.to(out_flat.dtype))
    return out_flat.view(bsz, seq_len, d_model)


def run_fastwy_dense_masked_blocks(
    blocks: nn.ModuleList, x: Tensor, wake_mask: Tensor, block_size: int
) -> Tensor:
    """Référence dense équivalente (traite 100 % des blocs puis masque les inactifs)."""
    bsz, seq_len, d_model = x.shape
    n_blk = seq_len // block_size
    x_flat = x.view(bsz * n_blk, block_size, d_model)
    h = x_flat
    v0: Tensor | None = None
    for blk in blocks:
        assert isinstance(blk, FastWYBlockV2)
        h, v0, _, _ = blk(h, v_first=v0)
    mask_exp = wake_mask.reshape(bsz * n_blk, 1, 1)
    out_flat = torch.where(mask_exp, h.to(x_flat.dtype), x_flat)
    return out_flat.view(bsz, seq_len, d_model)


# ============================================================================
# 5. Brique P8/R2/B7 : Mémoire découplée à probation 2-niveaux (T92-P1)
# ============================================================================
@dataclass
class MemoryEntry:
    """Entrée mémoire persistante ou en probation."""

    key: np.ndarray  # vecteur unitaire float32
    val: int
    log_bf: float
    hits: int


class BayesProbationMemory2L:
    """Mémoire associative découplée 2-niveaux (probation -> promotion par facteur de Bayes).

    Garantit :
      - Zéro modification des poids du cœur (`BWT = 0` sur les faits non révisés orthogonaux).
      - Résistance à `Noisy TV` (les clés/valeurs aléatoires non confirmées restent en probation
        à capacité bornée et n'évincement jamais les faits promus).
      - Révision locale `B7` (un fait confirmé avec une nouvelle valeur remplace localement l'ancien
        sans toucher aux autres entrées).
    """

    def __init__(
        self,
        *,
        probation_cap: int = 128,
        sim_threshold: float = 0.65,
        promote_log_bf: float = 1.0,
        n_classes: int = 256,
        eps_obs: float = 0.05,
        two_level: bool = True,
    ) -> None:
        self.probation_cap = probation_cap
        self.sim_threshold = sim_threshold
        self.promote_log_bf = promote_log_bf
        self.n_classes = n_classes
        self.eps_obs = eps_obs
        self.two_level = two_level
        self.probation: list[MemoryEntry] = []
        self.promoted: list[MemoryEntry] = []
        # Log-BF d'une confirmation exacte vs hypothèse nulle uniforme 1/n_classes
        self._bf_match = math.log((1.0 - eps_obs + eps_obs / n_classes) * float(n_classes))
        self._bf_mismatch = math.log((eps_obs / n_classes) * float(n_classes))

    def _norm(self, k: np.ndarray) -> np.ndarray:
        kf = np.asarray(k, dtype=np.float32)
        return kf / max(1e-8, float(np.linalg.norm(kf)))

    def _best_match(self, entries: list[MemoryEntry], kn: np.ndarray) -> tuple[int, float]:
        if not entries:
            return -1, -1.0
        mat = np.stack([e.key for e in entries], axis=0)
        sims = mat @ kn
        idx = int(np.argmax(sims))
        return idx, float(sims[idx])

    def observe(self, key: np.ndarray, val: int) -> None:
        """Observe une paire `(key, val)` et met à jour probation / mémoire promue."""
        kn = self._norm(key)
        if not self.two_level:
            # Mémoire naïve 1-niveau à capacité bornée (sensible à Noisy TV)
            idx, sim = self._best_match(self.promoted, kn)
            if idx >= 0 and sim >= self.sim_threshold:
                self.promoted[idx].val = val
                self.promoted[idx].key = self._norm(0.7 * self.promoted[idx].key + 0.3 * kn)
                self.promoted[idx].hits += 1
            else:
                if len(self.promoted) >= self.probation_cap:
                    self.promoted.pop(0)
                self.promoted.append(MemoryEntry(kn, val, 0.0, 1))
            return

        # 1) Déjà dans la mémoire promue ?
        p_idx, p_sim = self._best_match(self.promoted, kn)
        if p_idx >= 0 and p_sim >= self.sim_threshold:
            entry = self.promoted[p_idx]
            if entry.val == val:
                entry.log_bf = min(20.0, entry.log_bf + self._bf_match)
                entry.hits += 1
                entry.key = self._norm(0.8 * entry.key + 0.2 * kn)
                return
            # Désaccord (B7) : la révision exige que l'évidence contre l'ancien fait dépasse son log_bf
            entry.log_bf += 0.5 * self._bf_mismatch
            if entry.log_bf < 0.0:
                entry.val = val
                entry.log_bf = self.promote_log_bf
                entry.hits = 1
            return

        # 2) Sinon, vérifier/mettre à jour la file de probation bornée
        q_idx, q_sim = self._best_match(self.probation, kn)
        if q_idx >= 0 and q_sim >= self.sim_threshold:
            cand = self.probation[q_idx]
            if cand.val == val:
                cand.log_bf += self._bf_match
                cand.hits += 1
                cand.key = self._norm(0.5 * cand.key + 0.5 * kn)
                if cand.log_bf >= self.promote_log_bf:
                    self.probation.pop(q_idx)
                    # Si révision d'un fait promu existant, remplacer localement
                    if p_idx >= 0 and p_sim >= self.sim_threshold:
                        self.promoted[p_idx] = cand
                    else:
                        self.promoted.append(cand)
            else:
                cand.log_bf += self._bf_mismatch
                if cand.log_bf < -2.0:
                    self.probation.pop(q_idx)
        else:
            if len(self.probation) >= self.probation_cap:
                self.probation.pop(0)
            self.probation.append(MemoryEntry(kn, val, 0.0, 1))

    def query(self, key: np.ndarray) -> tuple[int | None, float]:
        """Rappelle la valeur associée la plus proche dans la mémoire promue (ou None)."""
        if not self.promoted:
            return None, 0.0
        kn = self._norm(key)
        idx, sim = self._best_match(self.promoted, kn)
        if idx >= 0 and sim >= self.sim_threshold * 0.75:
            return self.promoted[idx].val, sim
        return None, sim


# ============================================================================
# 6. Portes N0 mathématiques (< 10 s CPU) obligatoires avant tout run GPU
# ============================================================================
def run_n0_gates() -> dict[str, object]:
    """Vérifie les 6 invariants mathématiques nus N0 sur CPU (100 % PASS obligatoire)."""
    t0 = time.perf_counter()
    _seed_all(42)
    gates: dict[str, dict[str, object]] = {}

    # N0-1 : Causalité stricte (0.0 fuite future) sur B0_opt et D4_FastWY
    tf_m = ModernTransformerLM(vocab_size=BYTE_VOCAB, d_model=64, n_layers=2, n_heads=4, d_ff=128).eval()
    d4_m = ACOLFastProseLM(
        FastWYConfig(d_model=64, n_layers=2, n_heads=2, d_head=32, d_ff=128, chunk_size=16)
    ).eval()
    x_a = torch.randint(0, BYTE_VOCAB, (2, 32))
    x_b = x_a.clone()
    x_b[:, 16:] = (x_b[:, 16:] + 7) % BYTE_VOCAB
    with torch.no_grad():
        tf_diff = float((tf_m(x_a)[:, :16] - tf_m(x_b)[:, :16]).abs().max().item())
        d4_a, _ = d4_m(x_a)
        d4_b, _ = d4_m(x_b)
        d4_diff = float((d4_a[:, :16] - d4_b[:, :16]).abs().max().item())
    gates["N0_1_causality"] = {
        "tf_future_leak": tf_diff,
        "d4_future_leak": d4_diff,
        "pass": tf_diff == 0.0 and d4_diff == 0.0,
    }

    # N0-2 : Conservation Kraft = 1 (< 1e-6) sur toutes les têtes d'émission
    with torch.no_grad():
        p_tf = F.softmax(tf_m(x_a), dim=-1).sum(dim=-1)
        p_d4 = F.softmax(d4_a, dim=-1).sum(dim=-1)
        kraft_err = max(float((p_tf - 1.0).abs().max().item()), float((p_d4 - 1.0).abs().max().item()))
    gates["N0_2_kraft_eq_1"] = {
        "max_abs_err": kraft_err,
        "pass": kraft_err < 1e-6,
    }

    # N0-3 : Parité exacte streaming (chunked vs continu < 1e-4) + état O(1) constant en T
    x_long = torch.randint(0, BYTE_VOCAB, (1, 64))
    with torch.no_grad():
        full_out, st_full = d4_m(x_long)
        part1, st1 = d4_m(x_long[:, :32])
        part2, _st2 = d4_m(x_long[:, 32:], states=st1)
        stream_diff = float((full_out - torch.cat((part1, part2), dim=1)).abs().max().item())
        bytes_t32 = sum(t.numel() * t.element_size() for tup in st1 for t in tup)
        bytes_t64 = sum(t.numel() * t.element_size() for tup in st_full for t in tup)
    gates["N0_3_stream_parity_o1_state"] = {
        "stream_max_diff": stream_diff,
        "state_bytes_t32": bytes_t32,
        "state_bytes_t64": bytes_t64,
        "pass": stream_diff < 1e-4 and bytes_t32 == bytes_t64,
    }

    # N0-4 : Non-effondrement des codes produit D5 à d=512 (K_eff / K >= 0.75, 0 NaN)
    pc = ProductCodeQuantizerD5(d_in=512, n_sub=4, n_codes=16)
    opt_pc = torch.optim.Adam(pc.parameters(), lr=1e-2)
    x_512 = torch.randn(256, 512)
    last_keff = 0.0
    for _ in range(15):
        opt_pc.zero_grad()
        z_ste, _, c_loss, k_eff = pc(x_512, update_ema=True)
        (c_loss + 0.01 * z_ste.pow(2).mean()).backward()
        opt_pc.step()
        last_keff = float(k_eff.item())
    has_nan = any(torch.isnan(p).any().item() for p in pc.parameters()) or torch.isnan(pc.codebook).any().item()
    gates["N0_4_prodcode_d512"] = {
        "k_eff_ratio": last_keff,
        "has_nan": bool(has_nan),
        "pass": (not has_nan) and last_keff >= 0.75,
    }

    # N0-5 : Parité exacte compaction blocs actifs vs dense masqué (avant + gradients < 1e-4)
    blks = nn.ModuleList(
        [FastWYBlockV2(64, 2, 32, 128, n_layers_total=2, layer_idx=i, chunk_size=16) for i in range(2)]
    )
    x_c1 = torch.randn(4, 64, 64, requires_grad=True)
    x_c2 = x_c1.detach().clone().requires_grad_(True)
    w_mask = torch.tensor(
        [[True, False, True, False], [False, True, False, False], [False, False, False, True], [True, True, False, False]]
    )
    y_comp = run_fastwy_compacted_blocks(blks, x_c1, w_mask, block_size=16)
    y_dens = run_fastwy_dense_masked_blocks(blks, x_c2, w_mask, block_size=16)
    fwd_diff = float((y_comp - y_dens).abs().max().item())
    y_comp.sum().backward()
    grad_comp = x_c1.grad.detach().clone()  # type: ignore[union-attr]
    for p in blks.parameters():
        p.grad = None
    y_dens.sum().backward()
    grad_dens = x_c2.grad.detach().clone()  # type: ignore[union-attr]
    bwd_diff = float((grad_comp - grad_dens).abs().max().item())
    gates["N0_5_compaction_parity"] = {
        "fwd_max_diff": fwd_diff,
        "bwd_max_diff": bwd_diff,
        "pass": fwd_diff < 1e-4 and bwd_diff < 1e-4,
    }

    # N0-6 : EMA-RMS préserve exactement les normes de ligne + Probation 2-niveaux BWT == 0.0
    ema_r = EmaRmsReadout(tf_m, tau_ema=10.0, tau_rms=10.0)
    ema_r.update()
    with torch.no_grad():
        for p in tf_m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    ema_r.update()
    stash = ema_r.apply_and_stash()
    max_norm_err = 0.0
    with torch.no_grad():
        for idx, p in enumerate(ema_r._params):
            rsq = ema_r.rms_sq[idx]
            if rsq is not None:
                err = float((p.float().norm(dim=1, keepdim=True) - rsq.sqrt()).abs().max().item())
                max_norm_err = max(max_norm_err, err)
    ema_r.restore(stash)

    mem = BayesProbationMemory2L(probation_cap=32, sim_threshold=0.6, promote_log_bf=1.0)
    rng = np.random.default_rng(7)
    fact_keys = [rng.standard_normal(32).astype(np.float32) for _ in range(10)]
    for i, k in enumerate(fact_keys):
        mem.observe(k, i)
        mem.observe(k + 0.05 * rng.standard_normal(32).astype(np.float32), i)
    before = [mem.query(k)[0] == i for i, k in enumerate(fact_keys)]
    # 200 entrées Noisy TV aléatoires
    for j in range(200):
        mem.observe(rng.standard_normal(32).astype(np.float32), 100 + j)
    after = [mem.query(k)[0] == i for i, k in enumerate(fact_keys)]
    bwt = float(np.mean(after) - np.mean(before))
    gates["N0_6_ema_rms_and_memory_bwt"] = {
        "ema_rms_max_norm_err": max_norm_err,
        "mem_acc_before_noisy_tv": float(np.mean(before)),
        "mem_acc_after_noisy_tv": float(np.mean(after)),
        "bwt": bwt,
        "pass": max_norm_err < 1e-5 and bwt == 0.0 and float(np.mean(after)) == 1.0,
    }

    all_pass = all(bool(g["pass"]) for g in gates.values())
    return {
        "all_pass": all_pass,
        "wall_s": round(time.perf_counter() - t0, 3),
        "gates": gates,
    }


# ============================================================================
# 7. Volet 1 : Prose FR réelle (B0_opt vs B0_opt+EMA-RMS vs D4_FastWY)
# ============================================================================
def _load_bytes(path: Path, max_bytes: int) -> torch.Tensor:
    raw = path.read_bytes()[:max_bytes]
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).long()


@torch.no_grad()
def _eval_prose_window_bpc(
    model: nn.Module,
    val_ids: Tensor,
    *,
    seq_len: int,
    device: torch.device,
    is_d4: bool,
) -> float:
    """Évalue le bpc exact par fenêtres glissantes à recouvrement 50 % sur `val_ids`."""
    model.eval()
    stride = seq_len // 2
    total_nll = 0.0
    total_bytes = 0
    n_tot = len(val_ids)
    pos = 0
    while pos + 2 <= n_tot:
        end = min(pos + seq_len + 1, n_tot)
        chunk = val_ids[pos:end].unsqueeze(0).to(device)
        x = chunk[:, :-1]
        y = chunk[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x)
            logits = out[0] if is_d4 else out
        score_start = 0 if pos == 0 else stride
        if score_start < y.shape[1]:
            nll = F.cross_entropy(
                logits[:, score_start:, :].float().reshape(-1, BYTE_VOCAB),
                y[:, score_start:].reshape(-1),
                reduction="sum",
            )
            total_nll += float(nll.item())
            total_bytes += int(y.shape[1] - score_start)
        if end >= n_tot:
            break
        pos += stride
    return total_nll / (max(1, total_bytes) * math.log(2.0))


@torch.no_grad()
def _eval_d4_stream_carry_bpc(
    model: ACOLFastProseLM,
    val_ids: Tensor,
    *,
    chunk_len: int,
    max_stream_bytes: int,
    device: torch.device,
) -> float:
    """Évalue `D4_FastWY` en flux continu (carry d'état O(1) sans remise à zéro)."""
    model.eval()
    stream = val_ids[: min(len(val_ids), max_stream_bytes + 1)]
    states = None
    total_nll = 0.0
    total_bytes = 0
    pos = 0
    while pos + 2 <= len(stream):
        end = min(pos + chunk_len + 1, len(stream))
        chunk = stream[pos:end].unsqueeze(0).to(device)
        x = chunk[:, :-1]
        y = chunk[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, states = model(x, states=states)
        nll = F.cross_entropy(
            logits.float().reshape(-1, BYTE_VOCAB),
            y.reshape(-1),
            reduction="sum",
        )
        total_nll += float(nll.item())
        total_bytes += int(y.shape[1])
        pos += chunk_len
    return total_nll / (max(1, total_bytes) * math.log(2.0))


@torch.no_grad()
def _generate_prose_samples(
    model: nn.Module,
    val_ids: Tensor,
    *,
    device: torch.device,
    is_d4: bool,
    gen_bytes: int = 96,
) -> dict[str, object]:
    """Génère de vraies continuations brutes et extrait 1 BON + 1 MAUVAIS exemple réels."""
    model.eval()
    # 1) Échantillons de continuation sur vrais extraits de validation (prompt + attendu + sortie brute)
    val_bytes = bytes(val_ids[:8192].tolist())
    val_text = val_bytes.decode("utf-8", errors="replace")
    snippets = [s.strip() for s in val_text.split("\n") if len(s.strip()) >= 110][:8]
    if len(snippets) < 2:
        snippets = [p + "le modèle apprend à partir d'expériences réelles sans surajustement." for p in PROSE_PROMPTS]

    scored: list[dict[str, object]] = []
    for sn in snippets[:6]:
        raw = sn.encode("utf-8")
        if len(raw) < 80:
            continue
        prompt_b = raw[:48]
        target_b = raw[48 : min(len(raw), 48 + gen_bytes)]
        # Mesure bpc réel sur la suite attendue
        full = torch.tensor(list(prompt_b + target_b), dtype=torch.long, device=device).unsqueeze(0)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(full[:, :-1])
            logits = out[0] if is_d4 else out
        p_len = len(prompt_b)
        nll = F.cross_entropy(
            logits[:, p_len - 1 :, :].float().reshape(-1, BYTE_VOCAB),
            full[:, p_len:].reshape(-1),
            reduction="mean",
        )
        bpc = float(nll.item()) / math.log(2.0)

        # Vraie génération autorégressive (température 0.8, top-p 0.9)
        ctx = torch.tensor(list(prompt_b), dtype=torch.long, device=device).unsqueeze(0)
        gen_out = bytearray()
        rng_gen = torch.Generator(device=device)
        rng_gen.manual_seed(123)
        for _ in range(min(gen_bytes, len(target_b))):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                g_out = model(ctx[:, -256:])
                g_logits = (g_out[0] if is_d4 else g_out)[:, -1, :].float() / 0.8
            probs = F.softmax(g_logits, dim=-1)
            sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum_p = torch.cumsum(sorted_p, dim=-1)
            keep = cum_p <= 0.9
            keep[:, 0] = True
            filtered = sorted_p * keep
            filtered = filtered / filtered.sum(dim=-1, keepdim=True)
            pick = torch.multinomial(filtered, num_samples=1, generator=rng_gen)
            tok = sorted_idx.gather(-1, pick)
            gen_out.append(int(tok.item()))
            ctx = torch.cat((ctx, tok), dim=1)

        scored.append(
            {
                "prompt": prompt_b.decode("utf-8", errors="replace"),
                "expected": target_b.decode("utf-8", errors="replace"),
                "generated_raw": bytes(gen_out).decode("utf-8", errors="replace"),
                "bpc": round(bpc, 4),
            }
        )

    scored.sort(key=lambda d: float(d["bpc"]))  # type: ignore[arg-type]
    good = scored[0] if scored else {}
    bad = scored[-1] if scored else {}
    return {"good_example": good, "bad_example": bad, "all_checked": len(scored)}


def _train_prose_arm(
    *,
    arm_name: str,
    seed: int,
    train_ids: Tensor,
    val_ids: Tensor | None,
    device: torch.device,
    wall_budget_s: float,
    max_steps: int,
    batch_size: int,
    seq_len: int,
    use_compile: bool,
    small: bool,
    capture_samples: bool,
    capture_d4_model: bool,
    log_progress: bool = True,
) -> tuple[dict[str, object], dict[str, object], dict[str, object] | None, ACOLFastProseLM | None]:
    """Entraîne un bras prose (`B0_opt` ou `D4_FastWY`) à temps mural fixé et retourne métriques/modèle."""
    if use_compile and device.type == "cuda":
        torch._dynamo.reset()
        torch.cuda.empty_cache()
    _seed_all(seed)
    is_d4 = arm_name == "D4_FastWY"
    if small:
        model: nn.Module = (
            ACOLFastProseLM(
                FastWYConfig(d_model=64, n_layers=2, n_heads=2, d_head=32, d_ff=128, chunk_size=32)
            )
            if is_d4
            else ModernTransformerLM(vocab_size=BYTE_VOCAB, d_model=64, n_layers=2, n_heads=4, d_ff=128)
        )
    else:
        model = (
            ACOLFastProseLM(
                FastWYConfig(d_model=192, n_layers=8, n_heads=3, d_head=64, d_ff=448, chunk_size=64)
            )
            if is_d4
            else ModernTransformerLM(vocab_size=BYTE_VOCAB, d_model=192, n_layers=8, n_heads=6, d_ff=512)
        )
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = MuonAdamW(model, lr_muon=0.02, lr_adam=3e-3, wd_muon=0.01, wd_adam=0.01)
    ema_ro = EmaRmsReadout(model, tau_ema=80.0, tau_rms=40.0)

    train_mod: nn.Module = model
    if use_compile and device.type == "cuda":
        train_mod = torch.compile(model)  # type: ignore[assignment]

    max_start = len(train_ids) - seq_len - 2

    def _next_batch(gen: np.random.Generator, m_start: int = max_start) -> tuple[Tensor, Tensor]:
        starts = gen.integers(0, m_start, size=batch_size)
        idx_mat = starts[:, None] + np.arange(seq_len + 1)[None, :]
        blk = train_ids[torch.from_numpy(idx_mat)].to(device, non_blocking=True)
        return blk[:, :-1], blk[:, 1:]

    if use_compile and device.type == "cuda":
        warm_rng = np.random.default_rng(seed * 1009 + 1)
        for _ in range(2):
            xb, yb = _next_batch(warm_rng)
            opt.zero_grad()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = train_mod(xb)
                logits = out[0] if is_d4 else out
                loss = F.cross_entropy(logits.reshape(-1, BYTE_VOCAB), yb.reshape(-1))
            loss.backward()
            opt.zero_grad()
        _sync(device)

    # Flux de données strictement identique entre bras pour la même graine
    rng = np.random.default_rng(seed * 1009 + 7)
    _sync(device)
    t_start = time.perf_counter()
    step = 0
    elapsed = 0.0
    curve: list[dict[str, float]] = []
    next_log_t = wall_budget_s / 4.0

    train_mod.train()
    while step < max_steps:
        xb, yb = _next_batch(rng)
        opt.zero_grad()
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            out = train_mod(xb)
            logits = out[0] if is_d4 else out
            loss = F.cross_entropy(logits.reshape(-1, BYTE_VOCAB), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        # Schedule cosine piloté en fraction continue du temps mural (équitable entre bras)
        prog_t = min(1.0, elapsed / max(wall_budget_s, 1e-6))
        if prog_t < 0.08:
            lr_scale = max(0.05, prog_t / 0.08)
        else:
            c_prog = (prog_t - 0.08) / 0.92
            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * c_prog))
        opt.set_lr_scale(lr_scale)
        opt.step()
        ema_ro.update()
        step += 1

        if step % 10 == 0 or step == max_steps:
            _sync(device)
            elapsed = time.perf_counter() - t_start
            if elapsed >= next_log_t and elapsed < wall_budget_s:
                curve.append(
                    {
                        "wall_s": round(elapsed, 2),
                        "step": float(step),
                        "train_bpc": round(float(loss.item()) / math.log(2.0), 4),
                    }
                )
                next_log_t += wall_budget_s / 4.0
            if elapsed >= wall_budget_s:
                break

    _sync(device)
    wall_s = time.perf_counter() - t_start
    bytes_seen = step * batch_size * seq_len
    kb_s = (bytes_seen / 1024.0) / max(wall_s, 1e-6)
    ms_step = (wall_s * 1000.0) / max(1, step)

    val_bpc_raw = (
        _eval_prose_window_bpc(model, val_ids, seq_len=seq_len, device=device, is_d4=is_d4)
        if val_ids is not None
        else 0.0
    )
    stream_bpc_raw = (
        (
            _eval_d4_stream_carry_bpc(
                model,  # type: ignore[arg-type]
                val_ids,
                chunk_len=min(seq_len, 512),
                max_stream_bytes=len(val_ids) - 1,
                device=device,
            )
            if is_d4
            else val_bpc_raw
        )
        if val_ids is not None
        else 0.0
    )

    stash = ema_ro.apply_and_stash()
    val_bpc_ema = (
        _eval_prose_window_bpc(model, val_ids, seq_len=seq_len, device=device, is_d4=is_d4)
        if val_ids is not None
        else 0.0
    )
    stream_bpc_ema = (
        (
            _eval_d4_stream_carry_bpc(
                model,  # type: ignore[arg-type]
                val_ids,
                chunk_len=min(seq_len, 512),
                max_stream_bytes=len(val_ids) - 1,
                device=device,
            )
            if is_d4
            else val_bpc_ema
        )
        if val_ids is not None
        else 0.0
    )
    sample_out = (
        _generate_prose_samples(model, val_ids, device=device, is_d4=is_d4)
        if capture_samples and val_ids is not None
        else None
    )
    saved_model = copy.deepcopy(model).eval() if capture_d4_model and is_d4 else None  # type: ignore[arg-type]
    ema_ro.restore(stash)
    del train_mod, model, opt, ema_ro
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rec_raw: dict[str, object] = {
        "seed": seed,
        "n_params": n_params,
        "steps": step,
        "wall_s": round(wall_s, 2),
        "ms_per_step": round(ms_step, 2),
        "kb_per_s": round(kb_s, 1),
        "bytes_seen_mb": round(bytes_seen / 1e6, 2),
        "val_bpc": round(val_bpc_raw, 4),
        "stream_bpc": round(stream_bpc_raw, 4),
        "curve": curve,
    }
    rec_ema: dict[str, object] = {
        "seed": seed,
        "steps": step,
        "wall_s": round(wall_s, 2),
        "val_bpc": round(val_bpc_ema, 4),
        "stream_bpc": round(stream_bpc_ema, 4),
        "delta_vs_raw": round(val_bpc_ema - val_bpc_raw, 4),
    }
    if log_progress:
        print(
            f"  [{arm_name:10s} s={seed}] steps={step:4d} wall={wall_s:5.1f}s "
            f"({ms_step:5.1f}ms/st, {kb_s:6.1f} Ko/s) "
            f"val_bpc={val_bpc_raw:.4f} -> ema_rms={val_bpc_ema:.4f} "
            f"stream_ema={stream_bpc_ema:.4f}",
            flush=True,
        )
    return rec_raw, rec_ema, sample_out, saved_model


def run_volet1_prose(
    *,
    device: torch.device,
    seeds: list[int],
    wall_budget_s: float,
    max_steps: int,
    batch_size: int,
    seq_len: int,
    train_mb: int,
    val_kb: int,
    use_compile: bool,
    small: bool,
) -> tuple[dict[str, object], ACOLFastProseLM]:
    """Volet 1 : duel `B0_opt` vs `B0_opt+EMA-RMS` vs `D4_FastWY` à temps mural égal sur prose FR."""
    train_ids = _load_bytes(FR_TRAIN_PATH, train_mb * 1_000_000)
    val_ids = _load_bytes(FR_VAL_PATH, val_kb * 1024)
    print(
        f"\n[VOLET 1 PROSE FR] train={len(train_ids)/1e6:.2f} Mo val={len(val_ids)/1024:.1f} Ko "
        f"seeds={seeds} wall_budget={wall_budget_s:.0f}s/bras",
        flush=True,
    )

    arm_records: dict[str, list[dict[str, object]]] = {
        "B0_opt": [],
        "B0_opt_ema_rms": [],
        "D4_FastWY": [],
        "D4_FastWY_ema_rms": [],
    }
    saved_d4_model: ACOLFastProseLM | None = None
    prose_samples: dict[str, object] = {}

    for seed in seeds:
        for arm_name in ("B0_opt", "D4_FastWY"):
            rec_raw, rec_ema, sample_out, maybe_d4 = _train_prose_arm(
                arm_name=arm_name,
                seed=seed,
                train_ids=train_ids,
                val_ids=val_ids,
                device=device,
                wall_budget_s=wall_budget_s,
                max_steps=max_steps,
                batch_size=batch_size,
                seq_len=seq_len,
                use_compile=use_compile,
                small=small,
                capture_samples=(seed == seeds[0]),
                capture_d4_model=(seed == seeds[0] and arm_name == "D4_FastWY"),
                log_progress=True,
            )
            arm_records[arm_name].append(rec_raw)
            arm_records[f"{arm_name}_ema_rms"].append(rec_ema)
            if sample_out is not None:
                prose_samples[arm_name] = sample_out
            if maybe_d4 is not None:
                saved_d4_model = maybe_d4

    summary = {
        arm: {
            "val_bpc": _mean_std([float(r["val_bpc"]) for r in recs]),
            "stream_bpc": _mean_std([float(r["stream_bpc"]) for r in recs]),
            "runs": recs,
        }
        for arm, recs in arm_records.items()
    }
    assert saved_d4_model is not None
    return {"summary": summary, "samples": prose_samples}, saved_d4_model


def _pretrain_d4_for_volet4(
    *,
    device: torch.device,
    seed: int,
    max_steps: int,
    batch_size: int,
    seq_len: int,
    train_mb: int,
    use_compile: bool,
    small: bool,
) -> tuple[ACOLFastProseLM, float]:
    """Pré-entraîne brièvement `D4_FastWY` (15 s max) quand Volet 1 est ignoré via `--volets`."""
    t0 = time.perf_counter()
    train_ids = _load_bytes(FR_TRAIN_PATH, train_mb * 1_000_000)
    budget_s = 1.0 if small else 15.0
    print(
        f"\n[VOLET 4 PRE-TRAIN] D4_FastWY rapide (seed={seed}, budget={budget_s:.0f}s)",
        flush=True,
    )
    rec_raw, _, _, d4_model = _train_prose_arm(
        arm_name="D4_FastWY",
        seed=seed,
        train_ids=train_ids,
        val_ids=None,
        device=device,
        wall_budget_s=budget_s,
        max_steps=max_steps,
        batch_size=batch_size,
        seq_len=seq_len,
        use_compile=use_compile,
        small=small,
        capture_samples=False,
        capture_d4_model=True,
        log_progress=False,
    )
    total_wall = time.perf_counter() - t0
    assert d4_model is not None
    print(
        f"  [D4_FastWY pretrain s={seed}] steps={rec_raw['steps']} "
        f"train_wall={rec_raw['wall_s']}s total_wall={total_wall:.2f}s",
        flush=True,
    )
    return d4_model, total_wall


# ============================================================================
# 8. Volet 2 : Multimodal perceptif bruité `D5` (`data/spec_suite/p7_multimodal/`)
# ============================================================================
def _text_to_byte_tensor(texts: list[str], max_len: int = 64) -> Tensor:
    arr = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, t in enumerate(texts):
        b = t.encode("utf-8")[:max_len]
        arr[i, : len(b)] = list(b)
    return torch.from_numpy(arr)


def _load_p7_multimodal() -> dict[str, object]:
    p7 = SPEC_DIR / "p7_multimodal"
    vis_tr = np.load(p7 / "vision_train.npz")
    vis_ev = np.load(p7 / "vision_eval_hidden.npz")
    vis_ev_meta = [json.loads(line) for line in (p7 / "vision_eval_hidden.jsonl").read_text().splitlines() if line.strip()]

    aud_tr = np.load(p7 / "audio_train.npz")
    aud_ev = np.load(p7 / "audio_eval_hidden.npz")
    aud_tr_meta = [json.loads(line) for line in (p7 / "audio_train.jsonl").read_text().splitlines() if line.strip()]
    aud_ev_meta = [json.loads(line) for line in (p7 / "audio_eval_hidden.jsonl").read_text().splitlines() if line.strip()]

    phy_tr = np.load(p7 / "physics_train.npz")
    phy_ev = np.load(p7 / "physics_eval_hidden.npz")
    phy_ev_meta = [json.loads(line) for line in (p7 / "physics_eval_hidden.jsonl").read_text().splitlines() if line.strip()]

    return {
        "vis_tr_x": torch.from_numpy(vis_tr["patches"].astype(np.float32)),
        "vis_tr_y": torch.from_numpy(vis_tr["labels"].astype(np.int64)),
        "vis_ev_x": torch.from_numpy(vis_ev["patches"].astype(np.float32)),
        "vis_ev_x_noisy": torch.from_numpy(vis_ev["patches_noisy"].astype(np.float32)),
        "vis_ev_y": torch.from_numpy(vis_ev["labels"].astype(np.int64)),
        "vis_ev_meta": vis_ev_meta,
        "aud_tr_x": torch.from_numpy(aud_tr["frames"].astype(np.float32)),
        "aud_tr_txt": _text_to_byte_tensor([m["transcript_fr"] for m in aud_tr_meta], max_len=64),
        "aud_ev_x": torch.from_numpy(aud_ev["frames"].astype(np.float32)),
        "aud_ev_txt": _text_to_byte_tensor([m["transcript_fr"] for m in aud_ev_meta], max_len=64),
        "aud_ev_meta": aud_ev_meta,
        "phy_tr_x": torch.from_numpy(phy_tr["trajectories"].astype(np.float32)),
        "phy_ev_x": torch.from_numpy(phy_ev["trajectories"].astype(np.float32)),
        "phy_ev_meta": phy_ev_meta,
    }


def run_volet2_multimodal(
    *, device: torch.device, seeds: list[int], epochs: int, use_compile: bool, small: bool
) -> dict[str, object]:
    """Volet 2 : duel `B0_opt` vs `D4_ReconMSE` vs `D4_ProdCode_D5` sur `p7_multimodal` réel."""
    t_volet0 = time.perf_counter()
    data = _load_p7_multimodal()
    vis_tr_x: Tensor = data["vis_tr_x"].to(device)  # type: ignore[union-attr]
    vis_tr_y: Tensor = data["vis_tr_y"].to(device)  # type: ignore[union-attr]
    vis_ev_x: Tensor = data["vis_ev_x"].to(device)  # type: ignore[union-attr]
    vis_ev_xn: Tensor = data["vis_ev_x_noisy"].to(device)  # type: ignore[union-attr]
    vis_ev_y: Tensor = data["vis_ev_y"].to(device)  # type: ignore[union-attr]
    vis_ev_meta: list[dict[str, object]] = data["vis_ev_meta"]  # type: ignore[assignment]

    aud_tr_x: Tensor = data["aud_tr_x"].to(device)  # type: ignore[union-attr]
    aud_tr_t: Tensor = data["aud_tr_txt"].to(device)  # type: ignore[union-attr]
    aud_ev_x: Tensor = data["aud_ev_x"].to(device)  # type: ignore[union-attr]
    aud_ev_t: Tensor = data["aud_ev_txt"].to(device)  # type: ignore[union-attr]
    aud_ev_meta: list[dict[str, object]] = data["aud_ev_meta"]  # type: ignore[assignment]

    phy_tr_x: Tensor = data["phy_tr_x"].to(device)  # type: ignore[union-attr]
    phy_ev_x: Tensor = data["phy_ev_x"].to(device)  # type: ignore[union-attr]
    phy_ev_meta: list[dict[str, object]] = data["phy_ev_meta"]  # type: ignore[assignment]

    # Normalisation z-score stricte fit sur TRAIN uniquement (zéro fuite eval_hidden)
    v_mean = vis_tr_x.mean(dim=(0, 1), keepdim=True)
    v_std = vis_tr_x.std(dim=(0, 1), keepdim=True).clamp_min(1e-5)
    vis_tr_x = (vis_tr_x - v_mean) / v_std
    vis_ev_x = (vis_ev_x - v_mean) / v_std
    vis_ev_xn = (vis_ev_xn - v_mean) / v_std

    a_mean = aud_tr_x.mean(dim=(0, 1), keepdim=True)
    a_std = aud_tr_x.std(dim=(0, 1), keepdim=True).clamp_min(1e-5)
    aud_tr_x = (aud_tr_x - a_mean) / a_std
    aud_ev_x = (aud_ev_x - a_mean) / a_std

    p_std = phy_tr_x.std(dim=(0, 1), keepdim=True).clamp_min(1e-5)
    phy_tr_x = phy_tr_x / p_std
    phy_ev_x = phy_ev_x / p_std

    arms = (
        ("B0_opt_MM", "transformer", "supervised"),
        ("D4_Supervised", "fastwy", "supervised"),
        ("D4_ReconMSE", "fastwy", "recon_mse"),
        ("D4_ProdCode_D5", "fastwy", "prodcode_d5"),
    )
    print(f"\n[VOLET 2 MULTIMODAL D5] epochs={epochs} seeds={seeds}", flush=True)
    results: dict[str, list[dict[str, object]]] = {a[0]: [] for a in arms}
    samples: dict[str, object] = {}

    d_m, n_l, n_h, d_ff = (64, 2, 2, 128) if small else (128, 4, 4, 320)
    bsz = 64

    prev_bk: str | None = None
    for arm_name, bk, obj in arms:
        if use_compile and device.type == "cuda" and bk != prev_bk:
            # Ne réinitialise Dynamo qu'au changement de famille de tronc (`transformer` <-> `fastwy`)
            # pour réutiliser les noyaux `FastWYBlockV2` entre les 3 bras `D4_*`.
            torch._dynamo.reset()
            torch.cuda.empty_cache()
        prev_bk = bk
        for seed in seeds:
            _seed_all(seed)
            model = UnifiedMultimodalModel(
                backbone_kind=bk, objective_kind=obj, d_model=d_m, n_layers=n_l, n_heads=n_h, d_ff=d_ff
            ).to(device)
            n_params_mm = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
            ema_ro = EmaRmsReadout(model, tau_ema=40.0, tau_rms=20.0)
            compiled_bb: nn.Module = model._backbone
            if use_compile and device.type == "cuda":
                compiled_bb = torch.compile(model._backbone)  # type: ignore[assignment]

            n_v = vis_tr_x.shape[0]
            n_a = aud_tr_x.shape[0]
            n_p = phy_tr_x.shape[0]
            n_batches = max(1, n_v // bsz)

            warmup_s = 0.0
            if use_compile and device.type == "cuda":
                t_warm0 = time.perf_counter()
                pc_stash = (
                    (
                        model.prod_code.codebook.detach().clone(),
                        model.prod_code.cluster_mass.detach().clone(),
                        model.prod_code.embed_sum.detach().clone(),
                    )
                    if model.prod_code is not None
                    else None
                )
                model.train()
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        w_loss, _ = model(
                            vis_tr_x[:bsz],
                            vis_tr_y[:bsz],
                            aud_tr_x[:bsz],
                            aud_tr_t[:bsz],
                            phy_tr_x[:bsz],
                            backbone_mod=compiled_bb,
                        )
                    w_loss.backward()
                    opt.zero_grad(set_to_none=True)
                if pc_stash is not None and model.prod_code is not None:
                    with torch.no_grad():
                        model.prod_code.codebook.copy_(pc_stash[0])
                        model.prod_code.cluster_mass.copy_(pc_stash[1])
                        model.prod_code.embed_sum.copy_(pc_stash[2])
                _sync(device)
                warmup_s = time.perf_counter() - t_warm0

            _sync(device)
            t0 = time.perf_counter()
            last_ep_keffs: list[Tensor] = []

            model.train()
            for ep in range(epochs):
                perm_v = torch.randperm(n_v, device=device)
                perm_a = torch.randperm(n_a, device=device)
                perm_p = torch.randperm(n_p, device=device)
                if ep == epochs - 1:
                    last_ep_keffs = []
                for bi in range(n_batches):
                    iv = perm_v[bi * bsz : (bi + 1) * bsz]
                    off = torch.arange(bsz, device=device)
                    ia = perm_a[(bi * bsz + off) % n_a]
                    ip = perm_p[(bi * bsz + off) % n_p]

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                    ):
                        # Injection d'un bruit capteur exogène modéré sur les entrées visuelles/audio (test D5)
                        vx_in = vis_tr_x[iv] + 0.35 * torch.randn_like(vis_tr_x[iv])
                        ax_in = aud_tr_x[ia] + 0.35 * torch.randn_like(aud_tr_x[ia])
                        loss, keff_mean = model(
                            vx_in,
                            vis_tr_y[iv],
                            ax_in,
                            aud_tr_t[ia],
                            phy_tr_x[ip],
                            backbone_mod=compiled_bb,
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    ema_ro.update()
                    if obj == "prodcode_d5" and ep == epochs - 1:
                        last_ep_keffs.append(keff_mean.detach())

            last_keff = float(torch.stack(last_ep_keffs).mean().item()) if last_ep_keffs else 0.0
            _sync(device)
            wall_s = time.perf_counter() - t0

            # Évaluation sur eval_hidden avec readout EMA-RMS
            stash = ema_ro.apply_and_stash()
            model.eval()
            with torch.no_grad():
                # 1) Vision propre & bruitée (`patches_noisy`)
                lv_clean = model.vis_cls(model.encode_vision(vis_ev_x).mean(dim=1))
                pv_clean = F.softmax(lv_clean.float(), dim=-1).cpu().numpy()
                y_v_np = vis_ev_y.cpu().numpy()
                vis_acc_clean = float((pv_clean.argmax(axis=-1) == y_v_np).mean())
                vis_ece_clean = _compute_ece_multiclass(pv_clean, y_v_np)

                lv_noisy = model.vis_cls(model.encode_vision(vis_ev_xn).mean(dim=1))
                pv_noisy = F.softmax(lv_noisy.float(), dim=-1).cpu().numpy()
                vis_acc_noisy = float((pv_noisy.argmax(axis=-1) == y_v_np).mean())
                vis_ece_noisy = _compute_ece_multiclass(pv_noisy, y_v_np)

                # 2) Audio SIWIS retrieval (propre + bruité SNR dégradé, padding octet 0 masqué)
                ea_ev = F.normalize(model.aud_proj(model.encode_audio(aud_ev_x).mean(dim=1)).float(), dim=-1)
                ht_ev = model.encode_text_bytes(aud_ev_t)
                tm_ev = (aud_ev_t != 0).float().unsqueeze(-1)
                ht_ev_pool = (ht_ev.float() * tm_ev).sum(dim=1) / tm_ev.sum(dim=1).clamp_min(1.0)
                et_ev = F.normalize(model.txt_proj(ht_ev_pool.to(ht_ev.dtype)).float(), dim=-1)
                sim_ev = (ea_ev @ et_ev.T).cpu().numpy()
                n_ae = sim_ev.shape[0]
                ranks_clean = np.argsort(-sim_ev, axis=1)
                aud_top1_clean = float(np.mean(ranks_clean[:, 0] == np.arange(n_ae)))
                aud_top5_clean = float(np.mean([i in ranks_clean[i, :5] for i in range(n_ae)]))

                g_noise = torch.Generator(device=device).manual_seed(999)
                aud_ev_noisy = aud_ev_x + 0.8 * torch.randn(aud_ev_x.shape, device=device, generator=g_noise)
                ea_n = F.normalize(model.aud_proj(model.encode_audio(aud_ev_noisy).mean(dim=1)).float(), dim=-1)
                sim_n = (ea_n @ et_ev.T).cpu().numpy()
                ranks_n = np.argsort(-sim_n, axis=1)
                aud_top5_noisy = float(np.mean([i in ranks_n[i, :5] for i in range(n_ae)]))

                # 3) Physique RK4 rollout multi-pas (16 pas autorégressifs à partir de t=0..31)
                ctx_p = phy_ev_x[:, :32, :].clone()
                preds_roll: list[Tensor] = []
                for _ in range(16):
                    hp_r = model.encode_physics(ctx_p)
                    nxt = ctx_p[:, -1:, :] + model.phy_next(hp_r[:, -1:, :])
                    preds_roll.append(nxt)
                    ctx_p = torch.cat((ctx_p, nxt), dim=1)
                pred_16 = torch.cat(preds_roll, dim=1)  # [N, 16, 2]
                gt_16 = phy_ev_x[:, 32:48, :]
                phy_mse_16 = float(F.mse_loss(pred_16, gt_16).item())
                phy_per_sample = (pred_16 - gt_16).pow(2).mean(dim=(1, 2)).cpu().numpy()

                if seed == seeds[0]:
                    # 1 vrai BON + 1 vrai MAUVAIS par modalité (Vision noisy, Audio, Physique)
                    v_pred = pv_noisy.argmax(axis=-1)
                    v_ok = np.where(v_pred == y_v_np)[0]
                    v_ko = np.where(v_pred != y_v_np)[0]
                    vi_g = int(v_ok[0]) if len(v_ok) else 0
                    vi_b = int(v_ko[0]) if len(v_ko) else 0

                    a_ok = [i for i in range(n_ae) if ranks_clean[i, 0] == i]
                    a_ko = [i for i in range(n_ae) if ranks_clean[i, 0] != i]
                    ai_g = a_ok[0] if a_ok else 0
                    ai_b = a_ko[0] if a_ko else 0

                    pi_g = int(np.argmin(phy_per_sample))
                    pi_b = int(np.argmax(phy_per_sample))

                    samples[arm_name] = {
                        "vision_noisy": {
                            "good": {
                                "id": vis_ev_meta[vi_g]["id"],
                                "expected": vis_ev_meta[vi_g]["true_label_fr"],
                                "pred_idx": int(v_pred[vi_g]),
                                "true_idx": int(y_v_np[vi_g]),
                                "conf": round(float(pv_noisy[vi_g, v_pred[vi_g]]), 4),
                            },
                            "bad": {
                                "id": vis_ev_meta[vi_b]["id"],
                                "expected": vis_ev_meta[vi_b]["true_label_fr"],
                                "pred_idx": int(v_pred[vi_b]),
                                "true_idx": int(y_v_np[vi_b]),
                                "conf": round(float(pv_noisy[vi_b, v_pred[vi_b]]), 4),
                            },
                        },
                        "audio_siwis": {
                            "good": {
                                "id": aud_ev_meta[ai_g]["id"],
                                "expected_transcript": aud_ev_meta[ai_g]["transcript_fr"],
                                "pred_transcript": aud_ev_meta[int(ranks_clean[ai_g, 0])]["transcript_fr"],
                                "sim": round(float(sim_ev[ai_g, int(ranks_clean[ai_g, 0])]), 4),
                            },
                            "bad": {
                                "id": aud_ev_meta[ai_b]["id"],
                                "expected_transcript": aud_ev_meta[ai_b]["transcript_fr"],
                                "pred_transcript": aud_ev_meta[int(ranks_clean[ai_b, 0])]["transcript_fr"],
                                "sim": round(float(sim_ev[ai_b, int(ranks_clean[ai_b, 0])]), 4),
                            },
                        },
                        "physics_rk4_16step": {
                            "good": {
                                "id": phy_ev_meta[pi_g]["id"],
                                "mse_16": round(float(phy_per_sample[pi_g]), 5),
                                "expected_t47": [round(float(x), 4) for x in gt_16[pi_g, -1].cpu().tolist()],
                                "pred_t47": [round(float(x), 4) for x in pred_16[pi_g, -1].cpu().tolist()],
                            },
                            "bad": {
                                "id": phy_ev_meta[pi_b]["id"],
                                "mse_16": round(float(phy_per_sample[pi_b]), 5),
                                "expected_t47": [round(float(x), 4) for x in gt_16[pi_b, -1].cpu().tolist()],
                                "pred_t47": [round(float(x), 4) for x in pred_16[pi_b, -1].cpu().tolist()],
                            },
                        },
                    }
            ema_ro.restore(stash)
            del compiled_bb, model, opt, ema_ro
            if device.type == "cuda":
                torch.cuda.empty_cache()

            results[arm_name].append(
                {
                    "seed": seed,
                    "n_params": n_params_mm,
                    "wall_s": round(wall_s, 2),
                    "compile_warmup_s": round(warmup_s, 2),
                    "vis_acc_clean": round(vis_acc_clean, 4),
                    "vis_ece_clean": round(vis_ece_clean, 4),
                    "vis_acc_noisy": round(vis_acc_noisy, 4),
                    "vis_ece_noisy": round(vis_ece_noisy, 4),
                    "aud_top1_clean": round(aud_top1_clean, 4),
                    "aud_top5_clean": round(aud_top5_clean, 4),
                    "aud_top5_noisy": round(aud_top5_noisy, 4),
                    "phy_mse_16": round(phy_mse_16, 5),
                    "prodcode_keff_ratio": round(last_keff, 4),
                }
            )
            print(
                f"  [{arm_name:14s} s={seed}] wall={wall_s:4.1f}s (warm={warmup_s:4.1f}s) "
                f"vis(clean/noisy)={vis_acc_clean:.3f}/{vis_acc_noisy:.3f} "
                f"ece={vis_ece_noisy:.3f} aud_top5(c/n)={aud_top5_clean:.3f}/{aud_top5_noisy:.3f} "
                f"phy_mse16={phy_mse_16:.5f} keff={last_keff:.3f}",
                flush=True,
            )

    summary = {
        arm: {
            k: _mean_std([float(r[k]) for r in recs])
            for k in (
                "wall_s",
                "vis_acc_clean",
                "vis_ece_clean",
                "vis_acc_noisy",
                "vis_ece_noisy",
                "aud_top1_clean",
                "aud_top5_clean",
                "aud_top5_noisy",
                "phy_mse_16",
                "prodcode_keff_ratio",
            )
        }
        for arm, recs in results.items()
    }
    return {
        "volet_wall_s": round(time.perf_counter() - t_volet0, 2),
        "compiled": bool(use_compile and device.type == "cuda"),
        "summary": summary,
        "runs": results,
        "samples": samples,
    }


# ============================================================================
# 9. Volet 3 : Compaction GPU réelle par blocs actifs (`T92-P3` / `D2`)
# ============================================================================
def run_volet3_compaction_gpu(*, device: torch.device, small: bool) -> dict[str, object]:
    """Mesure le vrai speedup mural avant+arrière sur GPU de la compaction par blocs actifs."""
    print("\n[VOLET 3 COMPACTION GPU D2] mesure avant+arrière réelle", flush=True)
    d_m, n_l, n_h, d_head, d_ff = (64, 2, 2, 32, 128) if small else (192, 4, 3, 64, 448)
    bsz = 8 if small else 32
    seq_lens = (128,) if small else (512, 1024)
    block_size = 32
    n_iters = 5 if small else 25

    d4_blocks = nn.ModuleList(
        [FastWYBlockV2(d_m, n_h, d_head, d_ff, n_layers_total=n_l, layer_idx=i, chunk_size=block_size) for i in range(n_l)]
    ).to(device)
    tf_blocks = nn.ModuleList(
        [ModernTransformerBlock(d_m, n_h, d_ff, n_l) for _ in range(n_l)]
    ).to(device)

    report: dict[str, object] = {}
    for seq_len in seq_lens:
        n_blk = seq_len // block_size
        x = torch.randn(bsz, seq_len, d_m, device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)

        # Temps B0_opt (Transformer Flash SDPA sur toute la séquence)
        inv = 1.0 / (10000.0 ** (torch.arange(0, d_head, 2, device=device, dtype=torch.float32) / d_head))
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        ang = torch.outer(pos, inv)
        cos = ang.cos()[None, None, :, :].to(x.dtype)
        sin = ang.sin()[None, None, :, :].to(x.dtype)

        def _bench_tf(x_in: Tensor = x, c_in: Tensor = cos, s_in: Tensor = sin) -> float:
            for _ in range(3):
                for p in tf_blocks.parameters():
                    p.grad = None
                h = x_in.detach().requires_grad_(True)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    for b in tf_blocks:
                        assert isinstance(b, ModernTransformerBlock)
                        h = b(h, c_in, s_in)
                h.sum().backward()
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(n_iters):
                for p in tf_blocks.parameters():
                    p.grad = None
                h = x_in.detach().requires_grad_(True)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    for b in tf_blocks:
                        assert isinstance(b, ModernTransformerBlock)
                        h = b(h, c_in, s_in)
                h.sum().backward()
            _sync(device)
            return ((time.perf_counter() - t0) * 1000.0) / n_iters

        tf_ms = _bench_tf()

        def _bench_d4_full_seq(x_in: Tensor = x) -> float:
            for _ in range(3):
                for p in d4_blocks.parameters():
                    p.grad = None
                h = x_in.detach().requires_grad_(True)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    v0: Tensor | None = None
                    for b in d4_blocks:
                        assert isinstance(b, FastWYBlockV2)
                        h, v0, _, _ = b(h, v_first=v0)
                h.sum().backward()
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(n_iters):
                for p in d4_blocks.parameters():
                    p.grad = None
                h = x_in.detach().requires_grad_(True)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    v0 = None
                    for b in d4_blocks:
                        assert isinstance(b, FastWYBlockV2)
                        h, v0, _, _ = b(h, v_first=v0)
                h.sum().backward()
            _sync(device)
            return ((time.perf_counter() - t0) * 1000.0) / n_iters

        d4_full_ms = _bench_d4_full_seq()
        by_wake: dict[str, object] = {
            "tf_full_ms": round(tf_ms, 2),
            "d4_full_causal_ms": round(d4_full_ms, 2),
            "note": "compacted/dense mesurent la compaction intra-bloc [N_act, C, D] sans report d'état inter-blocs ; d4_full_causal_ms donne le coût causal complet [B, T, D].",
        }

        for p_wake in (1.0, 0.25, 0.10):
            _seed_all(1234)
            wake_mask = torch.rand(bsz, n_blk, device=device) < p_wake
            # Garantir au moins 1 bloc actif dans le lot
            wake_mask[0, 0] = True
            real_p = float(wake_mask.float().mean().item())

            # Vérification de parité numérique réelle sur GPU
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                x1 = x.detach().clone().requires_grad_(True)
                y1 = run_fastwy_compacted_blocks(d4_blocks, x1, wake_mask, block_size)
                x2 = x.detach().clone().requires_grad_(True)
                y2 = run_fastwy_dense_masked_blocks(d4_blocks, x2, wake_mask, block_size)
                parity_fwd = float((y1 - y2).abs().max().item())

            def _bench_d4(
                compacted: bool, x_in: Tensor = x, m_in: Tensor = wake_mask
            ) -> float:
                fn = run_fastwy_compacted_blocks if compacted else run_fastwy_dense_masked_blocks
                for _ in range(3):
                    for p in d4_blocks.parameters():
                        p.grad = None
                    xi = x_in.detach().requires_grad_(True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        yi = fn(d4_blocks, xi, m_in, block_size)
                    yi.sum().backward()
                _sync(device)
                t0 = time.perf_counter()
                for _ in range(n_iters):
                    for p in d4_blocks.parameters():
                        p.grad = None
                    xi = x_in.detach().requires_grad_(True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        yi = fn(d4_blocks, xi, m_in, block_size)
                    yi.sum().backward()
                _sync(device)
                return ((time.perf_counter() - t0) * 1000.0) / n_iters

            dense_ms = _bench_d4(compacted=False)
            comp_ms = _bench_d4(compacted=True)
            spd_vs_dense = dense_ms / max(comp_ms, 1e-6)
            spd_vs_tf = tf_ms / max(comp_ms, 1e-6)
            by_wake[f"p_wake_{p_wake:.2f}"] = {
                "real_p_wake": round(real_p, 4),
                "dense_ms": round(dense_ms, 2),
                "compacted_ms": round(comp_ms, 2),
                "speedup_vs_dense": round(spd_vs_dense, 2),
                "speedup_vs_tf": round(spd_vs_tf, 2),
                "parity_fwd_max_abs": round(parity_fwd, 6),
            }
            print(
                f"  [T={seq_len:4d} p={real_p:.2f}] tf={tf_ms:5.2f}ms dense={dense_ms:5.2f}ms "
                f"comp={comp_ms:5.2f}ms | vs_dense={spd_vs_dense:.2f}x vs_tf={spd_vs_tf:.2f}x "
                f"parity={parity_fwd:.2e}",
                flush=True,
            )
        report[f"T={seq_len}"] = by_wake
    return report


# ============================================================================
# 10. Volet 4 : Mémoire 1-shot découplée sur vraies représentations D4 + Noisy TV
# ============================================================================
@torch.no_grad()
def _embed_sentences_d4(model: ACOLFastProseLM, texts: list[str], device: torch.device) -> np.ndarray:
    """Extrait l'état caché moyen (normalisé L2) du cœur `D4_FastWY` gelé pour chaque phrase."""
    model.eval()
    ids = _text_to_byte_tensor(texts, max_len=128).to(device)
    vecs: list[np.ndarray] = []
    for i in range(0, len(texts), 64):
        xb = ids[i : i + 64]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = model.emb(xb)
            v0: Tensor | None = None
            for blk in model.blocks:
                assert isinstance(blk, FastWYBlockV2)
                h, v0, _, _ = blk(h, v_first=v0)
            h = model.norm_f(h)
        mask = (xb != 0).float().unsqueeze(-1)
        pooled = (h.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        pooled = F.normalize(pooled, dim=-1)
        vecs.append(pooled.cpu().numpy())
    return np.concatenate(vecs, axis=0)


def run_volet4_memory_real(
    *, model_d4: ACOLFastProseLM, device: torch.device, small: bool
) -> dict[str, object]:
    """Volet 4 : Mémoire 1-shot découplée sur reformulations réelles (`p3_p9`) + 50 % Noisy TV + B7."""
    pairs_path = SPEC_DIR / "p3_p9_reformulation" / "pairs_eval_hidden.jsonl"
    raw_pairs = [json.loads(line) for line in pairs_path.read_text().splitlines() if line.strip()]
    pos_pairs = [p for p in raw_pairs if int(p["same_meaning"]) == 1]
    n_facts = 30 if small else min(80, len(pos_pairs))
    pos_pairs = pos_pairs[:n_facts]

    s1_list = [str(p["sentence1"]) for p in pos_pairs]
    s2_list = [str(p["sentence2"]) for p in pos_pairs]
    k1 = _embed_sentences_d4(model_d4, s1_list, device)
    k2 = _embed_sentences_d4(model_d4, s2_list, device)

    # Centrage sans fuite eval_hidden : estimé exclusivement sur un corpus de fond TRAIN
    bg_text = FR_TRAIN_PATH.read_bytes()[:65536].decode("utf-8", errors="replace")
    bg_lines = [s.strip() for s in bg_text.splitlines() if len(s.strip()) >= 40][:256]
    k_bg = _embed_sentences_d4(model_d4, bg_lines, device)
    mu = k_bg.mean(axis=0, keepdims=True)
    k1 = k1 - mu
    k2 = k2 - mu
    k1 = k1 / np.clip(np.linalg.norm(k1, axis=1, keepdims=True), 1e-8, None)
    k2 = k2 / np.clip(np.linalg.norm(k2, axis=1, keepdims=True), 1e-8, None)

    cos_pairs = (k1 * k2).sum(axis=1)
    print(
        f"\n[VOLET 4 MÉMOIRE 1-SHOT P8/R2/B7] n_facts={n_facts} "
        f"cos_mean(s1,s2)={float(cos_pairs.mean()):.3f}",
        flush=True,
    )

    # Vrai Noisy TV sur le même manifold textuel (phrases FR réelles distractrices encodées par D4)
    noisy_raw = FR_TRAIN_PATH.read_bytes()[65536:262144].decode("utf-8", errors="replace")
    noisy_lines = [s.strip() for s in noisy_raw.splitlines() if len(s.strip()) >= 40]
    n_noisy = min(n_facts * 4, len(noisy_lines))
    noisy_keys = _embed_sentences_d4(model_d4, noisy_lines[:n_noisy], device) - mu
    noisy_keys /= np.clip(np.linalg.norm(noisy_keys, axis=1, keepdims=True), 1e-8, None)
    n_revise = max(4, n_facts // 5)  # 20 % des faits sont révisés localement (B7)

    report: dict[str, object] = {
        "mean_reformulation_cos": round(float(cos_pairs.mean()), 4),
        "n_noisy_real_fr": n_noisy,
    }
    samples: dict[str, object] = {}

    for mode_name, two_level in (("Naive_Memory_1L", False), ("Bayes_Probation_2L", True)):
        # Capacité équitable : Naive peut stocker tous les faits + marge avant Noisy TV
        mem = BayesProbationMemory2L(
            probation_cap=(n_facts + max(32, n_facts // 2)) if not two_level else max(32, n_facts // 2),
            sim_threshold=0.55,
            promote_log_bf=1.0,
            n_classes=max(256, n_facts * 4),
            two_level=two_level,
        )
        # 1) Observation des faits (2 confirmations pour promotion en 2-niveaux)
        for i in range(n_facts):
            mem.observe(k1[i], i)
            mem.observe(k1[i], i)
        acc_clean_before = float(np.mean([mem.query(k2[i])[0] == i for i in range(n_facts)]))

        # 2) Injection massive de Noisy TV réel (phrases FR distractrices non répétées)
        for j in range(n_noisy):
            mem.observe(noisy_keys[j], 10000 + j)
        acc_after_noisy = float(np.mean([mem.query(k2[i])[0] == i for i in range(n_facts)]))
        bwt_noisy = acc_after_noisy - acc_clean_before

        # 3) Révision locale B7 sur les `n_revise` premiers faits (nouvelle valeur `5000 + i`)
        for i in range(n_revise):
            for _ in range(6):
                mem.observe(k1[i], 5000 + i)
        t_q0 = time.perf_counter()
        preds_all = [mem.query(k2[i]) for i in range(n_facts)]
        query_ms = ((time.perf_counter() - t_q0) * 1000.0) / max(1, n_facts)

        rev_ok = [preds_all[i][0] == 5000 + i for i in range(n_revise)]
        intact_ok = [preds_all[i][0] == i for i in range(n_revise, n_facts)]
        acc_rev = float(np.mean(rev_ok))
        acc_intact = float(np.mean(intact_ok))

        report[mode_name] = {
            "recall_before_noisy_tv": round(acc_clean_before, 4),
            "recall_after_noisy_tv": round(acc_after_noisy, 4),
            "bwt_under_noisy_tv": round(bwt_noisy, 4),
            "b7_revision_acc": round(acc_rev, 4),
            "intact_facts_acc_after_b7": round(acc_intact, 4),
            "promoted_count": len(mem.promoted),
            "query_ms_per_item": round(query_ms, 4),
        }
        print(
            f"  [{mode_name:18s}] before={acc_clean_before:.3f} after_noisy={acc_after_noisy:.3f} "
            f"BWT={bwt_noisy:+.3f} B7_rev={acc_rev:.3f} intact={acc_intact:.3f} "
            f"q={query_ms:.3f}ms",
            flush=True,
        )

        # Vrais exemples BON et MAUVAIS sur les faits intacts reformulés
        ok_idx = [i for i in range(n_revise, n_facts) if preds_all[i][0] == i]
        ko_idx = [i for i in range(n_revise, n_facts) if preds_all[i][0] != i]
        samples[mode_name] = {
            "good": (
                {
                    "stored_s1": s1_list[ok_idx[0]],
                    "query_reformulated_s2": s2_list[ok_idx[0]],
                    "expected_fact_id": ok_idx[0],
                    "retrieved_fact_id": preds_all[ok_idx[0]][0],
                    "sim": round(preds_all[ok_idx[0]][1], 4),
                }
                if ok_idx
                else {"note": "aucun exemple correct dans ce mode"}
            ),
            "bad": (
                {
                    "stored_s1": s1_list[ko_idx[0]],
                    "query_reformulated_s2": s2_list[ko_idx[0]],
                    "expected_fact_id": ko_idx[0],
                    "retrieved_fact_id": preds_all[ko_idx[0]][0],
                    "sim": round(preds_all[ko_idx[0]][1], 4),
                }
                if ko_idx
                else {"note": "aucune erreur dans ce mode"}
            ),
        }

    report["samples"] = samples
    return report


# ============================================================================
# 11. Point d'entrée principal
# ============================================================================
def _parse_volets(raw: str) -> set[int]:
    """Valide et retourne l'ensemble des numéros de volets demandés dans `{1, 2, 3, 4}`."""
    volets: set[int] = set()
    for tok in raw.split(","):
        tok_s = tok.strip()
        if not tok_s:
            continue
        val = int(tok_s)
        if val not in (1, 2, 3, 4):
            raise ValueError(f"Volet invalide : {val} (attendu dans 1,2,3,4)")
        volets.add(val)
    if not volets:
        raise ValueError("Au moins un volet doit être sélectionné via --volets")
    return volets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n0-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--volets", default="1,2,3,4")
    parser.add_argument("--prose-wall-s", type=float, default=60.0)
    parser.add_argument("--prose-max-steps", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--train-mb", type=int, default=10)
    parser.add_argument("--val-kb", type=int, default=256)
    parser.add_argument("--mm-epochs", type=int, default=25)
    parser.add_argument("--compile", type=int, default=1)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    volets = _parse_volets(args.volets)

    n0 = run_n0_gates()
    print(f"[N0 GATES] all_pass={n0['all_pass']} wall={n0['wall_s']}s", flush=True)
    for k, v in n0["gates"].items():  # type: ignore[union-attr]
        print(f"  - {k}: {v}", flush=True)
    if args.n0_only:
        DEFAULT_N0_OUT.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_N0_OUT.write_text(json.dumps(n0, indent=2, ensure_ascii=False), encoding="utf-8")
        if not n0["all_pass"]:
            sys.exit(1)
        return
    if not n0["all_pass"]:
        raise RuntimeError("Échec d'au moins une porte bloquante N0 — arrêt avant exécution GPU.")

    if args.dry_run:
        device = torch.device("cpu")
        seeds = [0]
        wall_s = 1.0
        max_steps = 4
        bsz, seq_len, train_mb, val_kb = 2, 128, 1, 8
        mm_epochs = 2
        use_compile = False
        small = True
    else:
        device = torch.device(args.device)
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        wall_s = args.prose_wall_s
        max_steps = args.prose_max_steps
        bsz, seq_len, train_mb, val_kb = args.batch_size, args.seq_len, args.train_mb, args.val_kb
        mm_epochs = args.mm_epochs
        use_compile = bool(args.compile)
        small = False

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        gpu_name = torch.cuda.get_device_name(device)
    else:
        gpu_name = "CPU"
    print(
        f"[N2 UNIFIED] device={device} ({gpu_name}) triton={_HAS_TRITON} "
        f"seeds={seeds} volets={sorted(volets)}",
        flush=True,
    )

    t_all = time.perf_counter()
    d4_model: ACOLFastProseLM | None = None
    if 1 in volets:
        v1, d4_model = run_volet1_prose(
            device=device,
            seeds=seeds,
            wall_budget_s=wall_s,
            max_steps=max_steps,
            batch_size=bsz,
            seq_len=seq_len,
            train_mb=train_mb,
            val_kb=val_kb,
            use_compile=use_compile,
            small=small,
        )
    else:
        v1 = {"skipped": True, "reason": "non inclus dans --volets"}

    if 2 in volets:
        v2 = run_volet2_multimodal(
            device=device,
            seeds=seeds,
            epochs=mm_epochs,
            use_compile=use_compile,
            small=small,
        )
    else:
        v2 = {"skipped": True, "reason": "non inclus dans --volets"}

    if 3 in volets:
        v3 = run_volet3_compaction_gpu(device=device, small=small)
    else:
        v3 = {"skipped": True, "reason": "non inclus dans --volets"}

    if 4 in volets:
        d4_embed_train_wall_s = 0.0
        d4_embed_source = "volet1_seed0"
        if d4_model is None:
            d4_model, d4_embed_train_wall_s = _pretrain_d4_for_volet4(
                device=device,
                seed=seeds[0],
                max_steps=max_steps,
                batch_size=bsz,
                seq_len=seq_len,
                train_mb=train_mb,
                use_compile=use_compile,
                small=small,
            )
            d4_embed_source = "pretrain_15s_single_seed"
        v4 = run_volet4_memory_real(model_d4=d4_model, device=device, small=small)
        v4["d4_embed_train_wall_s"] = round(d4_embed_train_wall_s, 2)
        v4["d4_embed_source"] = d4_embed_source
    else:
        v4 = {"skipped": True, "reason": "non inclus dans --volets"}

    out_data = {
        "meta": {
            "device": str(device),
            "gpu_name": gpu_name,
            "triton": _HAS_TRITON,
            "seeds": seeds,
            "volets": sorted(volets),
            "dry_run": args.dry_run,
            "total_wall_s": round(time.perf_counter() - t_all, 2),
        },
        "n0_gates": n0,
        "volet1_prose_fr": v1,
        "volet2_multimodal_d5": v2,
        "volet3_compaction_gpu": v3,
        "volet4_memory_p8_r2_b7": v4,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[N2 UNIFIED] Terminé en {out_data['meta']['total_wall_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
