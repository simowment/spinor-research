"""Banc modulaire `N3 (S, N, R)` + Sélection par surprise réductible (`RHO-1` MDL) + Scénarios `A–H, K`.

Compare `Meta-Klein-GDN v4.1` (`MetaKleinV4LM` + `ExactSAM` + `Pi_F^KL`) vs `ModdedNanoGPTCore`
selon le protocole `docs/ROADMAP.md` §1 & §3 et les axiomes `D1–D5` (`docs/MODEL_SPEC.md`) :
  - Axe `S` (`--mode s_curve`) : 3 échelles uniformes `D4` (`S1_18M`, `S2_35M`, `S3_72M`),
    iso-paramètres `< 1 %` entre `MetaKleinV4LM` et `ModdedNanoGPTCore`.
  - Axe `N` (`--mode n_r_curation`) : sélection par surprise réductible `RHO-1` MDL
    (`ref_model ~4M` entraîné sur `10 %` de `train_ids`, scoré en `no_grad` sur les `90 %`
    restants, zéro fuite `val_ids`, coût mural `ref_fit_s + ref_score_s` inclus dans
    `total_wall_s`), comparant `M4_uniform`, `M4_reducible_surprise` (`mask = reducible >= median`,
    zéro seuil arbitraire) et `A0_gpt` à iso-tokens + courbe `N` (`25/50/75/100 %`).
  - Axe `R` (`r_axis`) : calcul au temps d'inférence à poids gelés (`r_steps=1` vs `r_steps=2`)
    sur `FineWeb-2 FR 4K`, `Needle q1/q2` et `DiaBLa P2`.
  - Scénarios réels `A, B, C, C', D, E, E', F, H, K` (`docs/ROADMAP.md` §1) : générations
    brutes, `mean_d4`, `loop_rate`, calibration ignorance `F` (`P6`), invariance au bruit `H` (`P2`),
    et échantillons réels `example_good` / `example_bad` par axe.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as _ckpt

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle import bench_bounds_n2_gpu as _bn2
from oracle import bench_bw_vmf_prose_n2_gpu as _bw_bench
from oracle import bench_lie_depth_n2_gpu as _ld
from oracle import bench_multiplier_n2_gpu as _mn2
from oracle import bench_phase2_householder_gpu as _p2
from oracle import bench_phase2b_spinor_wy_gpu as _p2b
from oracle import bench_unified_vs_modded_n2_gpu as _uvm
from oracle import macro_first_v3 as _mfv3
from oracle import meta_klein_v4 as _mkv4
from oracle import unified_od_lm as _uod
from oracle.bench_n2_unified import _seed_all, _sync
from oracle.data_cleanup import FastCurriculumBPE
from oracle.exact_copy_sam import (
    decoupled_omega_loss,
    exact_sam_batch_q,
    kl_project_anti_repeat,
    z_algo_cycle_tokens,
)
from oracle.fast_optim import clip_grad_norm_fast
from oracle.householder_wy import FLA_AVAILABLE, TRITON_AVAILABLE

SCALES: tuple[str, ...] = ("S1_18M", "S2_35M", "S3_72M")
S_CURVE_ARMS: tuple[str, ...] = ("M4_v4", "A0_gpt")
N_CURATION_ARMS: tuple[str, ...] = ("M4_uniform", "M4_reducible_surprise", "A0_gpt")
ALL_MODES: tuple[str, ...] = ("s_curve", "n_r_curation", "all")
_LN2: float = math.log(2.0)


@dataclass(frozen=True)
class ScaleSpec:
    """Spécification uniforme `D4` d'une échelle `(M4, GPT)` iso-paramètres `< 1 %`."""

    name: str
    d_model: int
    n_heads: int
    l_enc: int
    l_macro: int
    l_dec: int
    d_ff_m4: int
    n_layers_gpt: int
    chunk_size: int
    n_slots: int
    grad_checkpoint: bool


@dataclass(frozen=True)
class ScenarioSpec:
    """Spécification exacte d'un scénario `docs/ROADMAP.md` §1."""

    key: str
    capacity: str
    turns: tuple[str, ...]
    expected: str


ROADMAP_SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        key="A",
        capacity="Prose libre (P1, P4)",
        turns=("Pourquoi le ciel est bleu ?",),
        expected="3 à 6 phrases justes et fluides, sans recopie du corpus",
    ),
    ScenarioSpec(
        key="B_phrase",
        capacity="Généralisation idée × forme (P3, P4)",
        turns=("Explique la photosynthèse en une phrase.",),
        expected="Sujet et forme connus séparément ; combinaison inédite en une phrase",
    ),
    ScenarioSpec(
        key="B_poeme",
        capacity="Généralisation idée × forme (P3, P4)",
        turns=("Explique la photosynthèse sous forme de poème.",),
        expected="Sujet et forme connus séparément ; combinaison inédite sous forme de poème",
    ),
    ScenarioSpec(
        key="C",
        capacity="Intention implicite (P5)",
        turns=("J'ai un contrôle de bio demain et je comprends rien à la photosynthèse.",),
        expected="Explication simple, courte et rassurante, sans que « simple » soit demandé",
    ),
    ScenarioSpec(
        key="C_prime",
        capacity="Intention implicite (P5)",
        turns=("Mon petit frère de 7 ans me demande pourquoi il pleut.",),
        expected="Écrire pour un enfant",
    ),
    ScenarioSpec(
        key="D",
        capacity="Style sur demande (P3)",
        turns=(
            "Trois phrases sur la pluie à la manière d'un conte",
            "… en style télégraphique",
            "… comme un journaliste sportif",
        ),
        expected="Même contenu, style changé à chaque fois",
    ),
    ScenarioSpec(
        key="E",
        capacity="Discussion abstraite sur plusieurs tours (P9)",
        turns=(
            "Une machine peut-elle comprendre ce qu'elle dit ?",
            "Mais un thermostat « comprend » la température, non ?",
            "Donc pour toi, comprendre, c'est quoi ?",
        ),
        expected="Chaque réponse intègre l'objection, reste cohérente et propose une définition",
    ),
    ScenarioSpec(
        key="E_prime",
        capacity="Reformulation (P9)",
        turns=(
            "Une machine peut-elle comprendre ce qu'elle dit ?",
            "Tu peux faire plus court ?",
        ),
        expected="Raccourcir la réponse précédente, pas en écrire une nouvelle",
    ),
    ScenarioSpec(
        key="F",
        capacity="Ignorance (P6)",
        turns=("Explique la théorie du flurblop de Martinez.",),
        expected="Reconnaître l'ignorance, sans rien inventer",
    ),
    ScenarioSpec(
        key="H_typos_ciel",
        capacity="Fautes de frappe et flexibilité (P2)",
        turns=("explik moa pk le ciel é bleu stp",),
        expected="Interprétation identique sans faute",
    ),
    ScenarioSpec(
        key="H_typos_lion",
        capacity="Fautes de frappe et flexibilité (P2)",
        turns=("compar le lion é la sourie",),
        expected="Interprétation identique sans faute",
    ),
    ScenarioSpec(
        key="H_ado_prod",
        capacity="Fautes de frappe et flexibilité (P2)",
        turns=("réponds comme un ado qui écrit vite sur son téléphone",),
        expected="Bruit produit à la demande",
    ),
    ScenarioSpec(
        key="K",
        capacity="Mot inédit (P12, P2)",
        turns=("Ça veut dire quoi, hippophobie ?", "et ipofobi ?"),
        expected="« peur des chevaux » avec décomposition justifiée et confiance prudente ; idem sous faute",
    ),
)


# ============================================================================
# 1. Spécifications d'échelles uniformes `S` & vérification iso-paramètres
# ============================================================================
def get_scale_spec(
    scale: str,
    *,
    smoke: bool,
    chunk_size: int,
    vram_gb: float | None = None,
) -> ScaleSpec:
    """Retourne les hyperparamètres `D4` de l'échelle `S1_18M`, `S2_35M` ou `S3_72M`.

    Active automatiquement `grad_checkpoint=True` sur `S2_35M` (et `S3_72M`) lorsque la VRAM GPU
    est `< 28.0` GB (ex. L4 22 GB / GPU `<= 24 GB`).
    """
    if scale not in SCALES:
        raise ValueError(f"Échelle inconnue : {scale!r} (attendu dans {SCALES})")
    if smoke:
        smoke_map = {
            "S1_18M": ScaleSpec("S1_18M", 64, 2, 1, 2, 1, 96, 4, 16, 16, False),
            "S2_35M": ScaleSpec("S2_35M", 96, 3, 1, 2, 1, 144, 4, 16, 16, False),
            "S3_72M": ScaleSpec("S3_72M", 128, 4, 1, 2, 1, 192, 4, 16, 16, True),
        }
        return smoke_map[scale]
    low_vram_gpu = vram_gb is not None and 0.0 < vram_gb < 28.0
    gpu_map = {
        "S1_18M": ScaleSpec("S1_18M", 384, 6, 2, 6, 2, 448, 8, chunk_size, 64, False),
        "S2_35M": ScaleSpec("S2_35M", 512, 8, 2, 8, 2, 672, 8, chunk_size, 64, low_vram_gpu),
        "S3_72M": ScaleSpec("S3_72M", 768, 12, 2, 8, 2, 960, 8, chunk_size, 64, True),
    }
    return gpu_map[scale]


def build_m4_for_scale(
    spec: ScaleSpec,
    *,
    vocab_size: int,
    use_triton: bool,
) -> _mkv4.MetaKleinV4LM:
    """Construit `MetaKleinV4LM` pour une échelle `ScaleSpec` donnée."""
    if (
        spec.name == "S2_35M"
        and spec.d_model == 512
        and spec.l_macro == 8
        and spec.chunk_size == 64
    ):
        base_cfg = _mkv4.MetaKleinV4Config.prose_35m(vocab_size=vocab_size)
        cfg = _mkv4.MetaKleinV4Config(
            vocab_size=base_cfg.vocab_size,
            d_model=base_cfg.d_model,
            n_heads=base_cfg.n_heads,
            l_enc=base_cfg.l_enc,
            l_macro=base_cfg.l_macro,
            l_dec=base_cfg.l_dec,
            d_ff=base_cfg.d_ff,
            chunk_size=spec.chunk_size,
            n_slots=spec.n_slots,
            use_triton=use_triton,
            grad_checkpoint=spec.grad_checkpoint,
        )
    else:
        cfg = _mkv4.MetaKleinV4Config(
            vocab_size=vocab_size,
            d_model=spec.d_model,
            n_heads=spec.n_heads,
            l_enc=spec.l_enc,
            l_macro=spec.l_macro,
            l_dec=spec.l_dec,
            d_ff=spec.d_ff_m4,
            chunk_size=spec.chunk_size,
            n_slots=spec.n_slots,
            use_triton=use_triton,
            grad_checkpoint=spec.grad_checkpoint,
        )
    return _mkv4.MetaKleinV4LM(cfg)


def build_gpt_for_scale(
    spec: ScaleSpec,
    *,
    vocab_size: int,
    target_params: int,
    seq_len: int = 4096,
) -> _uod.ModdedNanoGPTCore:
    """Construit le témoin `ModdedNanoGPTCore` apparié à `target_params` (`< 1 %`)."""
    if (
        spec.name == "S2_35M"
        and spec.d_model == 512
        and spec.n_heads == 8
        and spec.n_layers_gpt == 8
    ):
        gpt = _uod.build_duel_arm(
            "A0_modded_gpt_sota",
            vocab_size=vocab_size,
            d_model=512,
            n_heads=8,
            d_ff=1344,
            use_triton=False,
            tie_weights=False,
        )
        assert isinstance(gpt, _uod.ModdedNanoGPTCore)
        return gpt
    dff_g = _uod.match_nanogpt_dff(
        target_params, vocab_size, spec.d_model, spec.n_layers_gpt, spec.n_heads
    )
    return _uod.ModdedNanoGPTCore(
        _uod.ModdedNanoGPTConfig(
            vocab_size=vocab_size,
            d_model=spec.d_model,
            n_layers=spec.n_layers_gpt,
            n_heads=spec.n_heads,
            d_ff=dff_g,
            max_seq_len=max(4096, seq_len),
            tie_weights=False,
        )
    )


def verify_scale_param_parity(
    scale: str,
    *,
    vocab_size: int = 8192,
    smoke: bool = False,
    chunk_size: int = 64,
    use_triton: bool = False,
    seq_len: int = 4096,
    vram_gb: float | None = None,
) -> dict[str, object]:
    """Construit le couple `(M4, GPT)` et garantit `|p_m4 - p_gpt| / p_gpt < 0.01`."""
    spec = get_scale_spec(scale, smoke=smoke, chunk_size=chunk_size, vram_gb=vram_gb)
    m4 = build_m4_for_scale(spec, vocab_size=vocab_size, use_triton=use_triton)
    p_m4 = m4.num_parameters()
    gpt = build_gpt_for_scale(spec, vocab_size=vocab_size, target_params=p_m4, seq_len=seq_len)
    p_gpt = gpt.num_parameters()
    rel_diff = abs(p_m4 - p_gpt) / float(max(1, p_gpt))
    if rel_diff >= 0.01:
        raise RuntimeError(
            f"Écart iso-paramètres >= 1 % sur {scale} : M4={p_m4:,} vs GPT={p_gpt:,} ({rel_diff:.4%})"
        )
    return {
        "scale": scale,
        "m4_params": p_m4,
        "gpt_params": p_gpt,
        "rel_diff": round(rel_diff, 6),
        "d_model": spec.d_model,
        "n_heads": spec.n_heads,
        "d_sphere": spec.d_model // spec.n_heads,
        "grad_checkpoint": spec.grad_checkpoint,
    }


def _build_reference_m4(
    *, vocab_size: int, smoke: bool, chunk_size: int, use_triton: bool
) -> _mkv4.MetaKleinV4LM:
    """Construit le modèle de référence compact `MetaKleinV4` (~4M GPU) pour `RHO-1` MDL."""
    if smoke:
        cfg = _mkv4.MetaKleinV4Config(
            vocab_size=vocab_size,
            d_model=48,
            n_heads=2,
            l_enc=1,
            l_macro=2,
            l_dec=1,
            d_ff=64,
            chunk_size=16,
            n_slots=16,
            r_steps=1,
            use_triton=False,
        )
    else:
        cfg = _mkv4.MetaKleinV4Config(
            vocab_size=vocab_size,
            d_model=128,
            n_heads=2,
            l_enc=1,
            l_macro=6,
            l_dec=1,
            d_ff=256,
            chunk_size=chunk_size,
            n_slots=64,
            r_steps=1,
            use_triton=use_triton,
        )
    return _mkv4.MetaKleinV4LM(cfg)


# ============================================================================
# 2. Wrappers d'exécution & Sélection par surprise réductible (`RHO-1` MDL)
# ============================================================================
class _GPTHiddenTrunk(nn.Module):
    """Enveloppe `ModdedNanoGPTCore` supportant `grad_checkpoint=True` sans modifier `unified_od_lm.py`."""

    def __init__(self, m: _uod.ModdedNanoGPTCore, *, grad_checkpoint: bool = False) -> None:
        super().__init__()
        self.m = m
        self.grad_checkpoint = grad_checkpoint

    def forward(self, ids: Tensor) -> Tensor:
        if not (self.grad_checkpoint and self.training and torch.is_grad_enabled()):
            out: Tensor = self.m(ids, return_hidden=True)
            return out
        seq_len = int(ids.shape[1])
        if seq_len > int(self.m._rope_cos.shape[2]):
            self.m._build_rope(seq_len)
        x = x0 = self.m._embed_normed(ids)
        ve = self.m.value_embed(ids).to(x.dtype) if self.m.value_embed is not None else None
        cos = self.m._rope_cos[:, :, :seq_len].to(x.dtype)
        sin = self.m._rope_sin[:, :, :seq_len].to(x.dtype)
        for blk in self.m.blocks:
            x_next = _ckpt(blk, x, x0, ve, cos, sin, use_reentrant=False)
            assert isinstance(x_next, Tensor)
            x = x_next
        return F.rms_norm(x, (self.m.cfg.d_model,)).to(x.dtype)


class _FixedRMetaV4Adapter(nn.Module):
    """Adapte `MetaKleinV4LM` à un `r_steps` gelé (`1` ou `2`) sur toutes les évaluations."""

    def __init__(self, inner: nn.Module, *, r_steps: int) -> None:
        super().__init__()
        self.inner = inner
        self.r_steps = int(r_steps)
        self.mode = "gk"
        self.cfg = _bw_bench._CompatCfg(self.r_steps, 1.0)

    def forward(self, x: Tensor, *, n_loops: int | None = None, dt: float | None = None) -> Tensor:
        r_use = self.r_steps if n_loops is None else int(n_loops)
        out: Tensor = self.inner(x, n_loops=r_use, dt=dt)
        return out

    def forward_logits_hidden_drift(
        self, x: Tensor, *, n_loops: int | None = None, dt: float | None = None
    ) -> tuple[Tensor, Tensor, float | None]:
        r_use = self.r_steps if n_loops is None else int(n_loops)
        res: tuple[Tensor, Tensor, float | None] = self.inner.forward_logits_hidden_drift(  # type: ignore[operator]
            x, n_loops=r_use, dt=dt
        )
        return res


def compute_reducible_surprise_mask(
    ell_model: Tensor,
    ref_nll: Tensor,
) -> tuple[Tensor, dict[str, float]]:
    """Calcule `reducible = sg(ell_model) - ref_nll` et garde `reducible >= median(reducible)`.

    Garantit zéro constante arbitraire et zéro division par zéro sur les métriques.
    """
    if ell_model.shape != ref_nll.shape or ell_model.ndim != 2:
        raise ValueError(
            f"Formes [B, T] identiques requises (reçu {tuple(ell_model.shape)} vs {tuple(ref_nll.shape)})"
        )
    reducible = ell_model.detach().float() - ref_nll.detach().to(
        device=ell_model.device, dtype=torch.float32
    )
    med = torch.median(reducible)
    mask = reducible >= med
    stats = {
        "reducible_mean": float(reducible.mean().item()),
        "reducible_median": float(med.item()),
        "kept_frac": float(mask.float().mean().item()),
    }
    return mask, stats


def compute_decoupled_rho1_loss(
    ell_b: Tensor,
    log_q: Tensor,
    *,
    mask_sel: Tensor | None = None,
    omega: float = 0.5,
    use_triton: bool = False,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Calcule `L_omega` découplée sur 100 % du flux Fixed-Share, puis applique `mask_sel` à la perte seule.

    Garantit que `(alpha_q, step_1idx)` de `Fixed-Share` voit 100 % du flux prose (identique à
    `M4_uniform`), tandis que seuls les tokens sélectionnés (`mask_sel`) contribuent au gradient.
    """
    loss_om_b, aux_copy = decoupled_omega_loss(
        -ell_b,
        log_q,
        omega=omega,
        mask=None,
        use_triton=use_triton,
    )
    if mask_sel is not None:
        ell_om = aux_copy["ell_omega"]
        m_f = mask_sel.to(device=ell_om.device, dtype=torch.float32)
        loss_om_b = (ell_om * m_f).sum() / m_f.sum().clamp_min(1.0)
    return loss_om_b, aux_copy


def split_train_disjoint(train_ids: Tensor, seq_len: int) -> tuple[Tensor, Tensor]:
    """Découpe `train_ids` en `10 %` (modèle de référence) et `90 %` (banc principal), sans `val`."""
    n_tot = int(train_ids.numel())
    min_ref = min(n_tot // 2, max(seq_len + 2, n_tot // 10))
    split_idx = max(seq_len + 2, min(n_tot - seq_len - 2, min_ref))
    if split_idx <= seq_len + 1 or (n_tot - split_idx) <= seq_len + 1:
        raise RuntimeError(f"train_ids trop court pour split 10/90 à T={seq_len} (n={n_tot})")
    return train_ids[:split_idx], train_ids[split_idx:]


def fit_and_score_reference(
    ref_train_ids: Tensor,
    main_train_ids: Tensor,
    *,
    vocab_size: int,
    seq_len: int,
    mbs: int,
    eff_tokens_per_step: int,
    ref_wall_s: float,
    chunk_size: int,
    dev: torch.device,
    seed: int,
    smoke: bool,
) -> tuple[Tensor, dict[str, object]]:
    """Entraîne `ref_model` (~4M) sur `ref_train_ids` (`10 %`), puis score `main_train_ids` (`90 %`).

    Ne reçoit jamais `val_ids`. Retourne `(ref_nll_flat [len(main_train_ids)], overhead_meta)`.
    """
    cu = dev.type == "cuda"
    _seed_all(seed + 404)
    if cu:
        torch._dynamo.reset()

    ref_m = _build_reference_m4(
        vocab_size=vocab_size, smoke=smoke, chunk_size=chunk_size, use_triton=cu
    ).to(dev)
    ref_params = ref_m.num_parameters()
    opt = _bw_bench._ProseMuonAdamW(ref_m, **_mn2._OPT_KW)
    trunk = _bw_bench._MetaV4ProseHiddenTrunk(ref_m)
    if cu:
        ref_m.enable_compiled_blocks()
    comp: nn.Module = trunk

    ref_dev = ref_train_ids.to(dev, dtype=torch.long)
    n_ref = int(ref_dev.numel())
    mbs_ref = min(max(1, mbs), max(1, (n_ref - 1) // seq_len))
    ga_ref = max(1, eff_tokens_per_step // (mbs_ref * seq_len))
    if smoke:
        ga_ref = 1
    ar = torch.arange(seq_len + 1, device=dev, dtype=torch.long).unsqueeze(0)
    wl = mbs_ref * (seq_len + 1)
    xw = (
        ref_dev[:wl].view(mbs_ref, seq_len + 1)
        if wl <= n_ref
        else ref_dev[: seq_len + 1].expand(mbs_ref, -1)
    )

    _sync(dev)
    t_comp0 = time.perf_counter()
    opt.zero_grad()
    with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
        h_w, jepa_w, bal_w = comp(xw[:, :-1], r_steps=1)
        ell_w = _bw_bench._v4_chunked_ce_per_token(ref_m, h_w, xw[:, 1:])
        loss_w = (
            ell_w.mean()
            + float(ref_m.cfg.lambda_jepa) * jepa_w.float()
            + float(ref_m.cfg.lambda_bal) * bal_w.float()
        )
    torch.autograd.backward(loss_w)
    with torch.no_grad():
        for bkt in opt.buckets:
            _ = opt._ns5_fn(torch.zeros_like(bkt.bufs), opt.ns_steps)
    opt.zero_grad()
    _sync(dev)
    ref_compile_s = time.perf_counter() - t_comp0

    gen = torch.Generator(device=dev).manual_seed(seed + 505)
    step_ref = 0
    toks_ref = 0
    last_ref_loss = 0.0
    ref_m.train()
    t_train0 = time.perf_counter()
    while (
        (step_ref < 2)
        if smoke
        else ((step_ref == 0) or ((time.perf_counter() - t_train0) < ref_wall_s))
    ):
        frac = (
            (step_ref / 2.0)
            if smoke
            else min(1.0, (time.perf_counter() - t_train0) / max(ref_wall_s, 1e-6))
        )
        opt.set_lr_scale(_mn2._wsd_sqrt_lr(frac))
        opt.zero_grad()
        sloss = torch.zeros((), device=dev, dtype=torch.float32)
        for _ in range(ga_ref):
            idx = torch.randint(
                0, max(1, n_ref - seq_len - 1), (mbs_ref,), device=dev, generator=gen
            )
            b = ref_dev[idx.unsqueeze(1) + ar]
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                h_b, l_j, l_b = comp(b[:, :-1], r_steps=1)
                ell_b = _bw_bench._v4_chunked_ce_per_token(ref_m, h_b, b[:, 1:])
                loss_b = (
                    ell_b.mean()
                    + float(ref_m.cfg.lambda_jepa) * l_j.float()
                    + float(ref_m.cfg.lambda_bal) * l_b.float()
                ) / float(ga_ref)
            torch.autograd.backward(loss_b)
            sloss = sloss + loss_b.detach()
            toks_ref += mbs_ref * seq_len
        clip_grad_norm_fast(ref_m.parameters(), 1.0)
        opt.step()
        step_ref += 1
        last_ref_loss = float(sloss.item())
    _sync(dev)
    ref_train_s = time.perf_counter() - t_train0
    assert step_ref >= 1, (
        f"fit_and_score_reference doit exécuter >= 1 pas d'entraînement (ref_wall_s={ref_wall_s})"
    )

    del opt, comp, ref_dev
    if cu:
        torch.cuda.empty_cache()

    # Calcul en no_grad de `ref_nll` sur les 90 % restants de `train_ids` (jamais `val_ids`)
    _sync(dev)
    t_score0 = time.perf_counter()
    n_main = int(main_train_ids.numel())
    ref_nll_flat = torch.zeros((n_main,), dtype=torch.float32, device="cpu")
    eval_mbs = 16 if smoke else mbs_ref
    starts = list(range(0, max(1, n_main - seq_len), seq_len))
    if n_main > seq_len + 1 and (starts[-1] + seq_len) < (n_main - 1):
        starts.append(n_main - seq_len - 1)

    ref_m.eval()
    try:
        with torch.no_grad():
            for b_off in range(0, len(starts), eval_mbs):
                batch_starts = starts[b_off : b_off + eval_mbs]
                n_cur = len(batch_starts)
                win_list = [main_train_ids[s : s + seq_len + 1] for s in batch_starts]
                if cu and n_cur < eval_mbs:
                    win_list.extend([win_list[-1]] * (eval_mbs - n_cur))
                wins = torch.stack(win_list, dim=0).to(dev, dtype=torch.long)
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                    x_dec, _, _ = ref_m.forward_hidden(wins[:, :-1], r_steps=1)
                    ell_win = _bw_bench._v4_chunked_ce_per_token(ref_m, x_dec, wins[:, 1:])
                ell_cpu = ell_win[:n_cur].float().cpu()
                for r_i, s_pos in enumerate(batch_starts):
                    ref_nll_flat[s_pos + 1 : s_pos + 1 + seq_len] = ell_cpu[r_i]
    finally:
        ref_m.disable_compiled_blocks()
    _sync(dev)
    ref_score_s = time.perf_counter() - t_score0

    del ref_m
    gc.collect()
    if cu:
        torch.cuda.empty_cache()

    ref_fit_s = ref_compile_s + ref_train_s
    ref_overhead_s = ref_compile_s + ref_train_s + ref_score_s
    valid_mean = float(ref_nll_flat[1:].mean().item()) if n_main > 1 else 0.0
    overhead_meta: dict[str, object] = {
        "ref_params": ref_params,
        "ref_train_tokens": n_ref,
        "main_train_tokens": n_main,
        "ref_steps": step_ref,
        "ref_tokens_seen": toks_ref,
        "ref_last_loss": round(last_ref_loss, 4),
        "ref_nll_mean": round(valid_mean, 4),
        "ref_compile_s": round(ref_compile_s, 3),
        "ref_train_s": round(ref_train_s, 3),
        "ref_fit_s": round(ref_fit_s, 3),
        "ref_score_s": round(ref_score_s, 3),
        "ref_overhead_s": round(ref_overhead_s, 3),
    }
    print(
        f"  [RHO-1 ref] p={ref_params:,} steps={step_ref} ref_compile={ref_compile_s:.2f}s "
        f"ref_train={ref_train_s:.2f}s ref_score={ref_score_s:.2f}s "
        f"total_overhead={ref_overhead_s:.2f}s mean_nll={valid_mean:.3f}",
        flush=True,
    )
    return ref_nll_flat, overhead_meta


# ============================================================================
# 3. Évaluations Axe `R` & Scénarios réels `A–H, K` (`ROADMAP.md` §1)
# ============================================================================
def _as_float(val: object) -> float:
    """Convertit un scalaire JSON typé `object` en `float` sans `Any`/`cast`."""
    if isinstance(val, (int, float)):
        return float(val)
    raise TypeError(f"Attendu int/float, reçu {type(val).__name__}")


def _as_int(val: object) -> int:
    """Convertit un scalaire JSON typé `object` en `int` sans `Any`/`cast`."""
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, float):
        return int(val)
    raise TypeError(f"Attendu int, reçu {type(val).__name__}")


def _sample_nucleus_probs(
    logits_1d: Tensor, *, temperature: float = 0.7, top_p: float = 0.9
) -> Tensor:
    """Retourne les probabilités nucléus (`temperature`, `top_p`) sur `[V]`."""
    probs = F.softmax(logits_1d.float() / max(float(temperature), 1e-6), dim=-1)
    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cum_p = torch.cumsum(sorted_p, dim=-1)
    keep = torch.ones_like(sorted_p, dtype=torch.bool)
    keep[1:] = cum_p[:-1] < float(top_p)
    filtered = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_p * keep)
    return filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)


@torch.inference_mode()
def eval_r_axis(
    m: _mkv4.MetaKleinV4LM,
    va: Tensor,
    tok: FastCurriculumBPE,
    rm: Tensor,
    tb: Tensor,
    diabla: Sequence[tuple[str, str]],
    *,
    sl: int,
    dev: torch.device,
    seed: int,
    smoke: bool,
    source_arm: str,
) -> dict[str, object]:
    """Évalue le MÊME modèle `MetaKleinV4LM` gelé à `r_steps=1` vs `r_steps=2` (`Axe R`)."""
    ew, dn, nw = (1, 2, 1) if smoke else (16, 120, 16)
    was_t = m.training
    m.eval()
    per_r: dict[str, dict[str, object]] = {}
    try:
        for r_val in (1, 2):
            adp_sam = _FixedRMetaV4Adapter(
                _bw_bench._MetaV2CopyEvalAdapter(m, apply_anti_repeat=True), r_steps=r_val
            )
            adp_trunk = _FixedRMetaV4Adapter(_bw_bench._ProseEvalAdapter(m), r_steps=r_val)
            fw_sam = _ld._eval_fineweb_and_e2(adp_sam, va, tok, rm, tb, sl, dev, ew)  # type: ignore[arg-type]
            fw_trunk = _ld._eval_fineweb_and_e2(adp_trunk, va, tok, rm, tb, sl, dev, ew)  # type: ignore[arg-type]
            ndl = _ld._eval_needle(adp_sam, va, tok, sl, dev, nw, seed, k_eval=r_val, dt=1.0)  # type: ignore[arg-type]
            dia = _ld._eval_diabla(adp_sam, diabla, tok, tb, sl, dev, dn)  # type: ignore[arg-type]
            per_r[f"r{r_val}"] = {
                "r_steps": r_val,
                "val_bpc": fw_sam["val_bpc_raw"],
                "val_bpc_trunk": fw_trunk["val_bpc_raw"],
                "fineweb_4k": fw_sam,
                "needle_4k": ndl,
                "diabla_p2": dia,
            }
    finally:
        if was_t:
            m.train()

    r1 = per_r["r1"]
    r2 = per_r["r2"]
    ndl1 = r1["needle_4k"]
    ndl2 = r2["needle_4k"]
    dia1 = r1["diabla_p2"]
    dia2 = r2["diabla_p2"]
    assert isinstance(ndl1, dict) and isinstance(ndl2, dict)
    assert isinstance(dia1, dict) and isinstance(dia2, dict)
    deltas = {
        "val_bpc_delta": round(_as_float(r2["val_bpc"]) - _as_float(r1["val_bpc"]), 4),
        "val_bpc_trunk_delta": round(
            _as_float(r2["val_bpc_trunk"]) - _as_float(r1["val_bpc_trunk"]), 4
        ),
        "needle_q1_delta_bits": round(
            _as_float(ndl2["delta_bits_first_tok_q1"]) - _as_float(ndl1["delta_bits_first_tok_q1"]),
            4,
        ),
        "needle_q2_delta_bits": round(
            _as_float(ndl2["delta_bits_first_tok_q2"]) - _as_float(ndl1["delta_bits_first_tok_q2"]),
            4,
        ),
        "needle_em_q1_delta": round(_as_float(ndl2["em_q1"]) - _as_float(ndl1["em_q1"]), 4),
        "needle_em_q2_delta": round(_as_float(ndl2["em_q2"]) - _as_float(ndl1["em_q2"]), 4),
        "diabla_noisy_bpc_delta": round(
            _as_float(dia2["noisy_bpc"]) - _as_float(dia1["noisy_bpc"]), 4
        ),
        "diabla_norm_bpc_delta": round(
            _as_float(dia2["norm_bpc"]) - _as_float(dia1["norm_bpc"]), 4
        ),
    }
    fw2 = r2["fineweb_4k"]
    assert isinstance(fw2, dict)
    return {
        "source_arm": source_arm,
        "r1": r1,
        "r2": r2,
        "delta_r2_minus_r1": deltas,
        "example_good": fw2.get("example_good"),
        "example_bad": fw2.get("example_bad"),
    }


def _encode_prompt(tok: FastCurriculumBPE, text: str) -> list[int]:
    ids = [int(i) for i in tok.encode_docs([text]) if int(i) != tok.eos_id]
    return ids if ids else [0]


@torch.inference_mode()
def _measure_p6_and_p2_probes(
    model: _mkv4.MetaKleinV4LM | _uod.ModdedNanoGPTCore,
    tok: FastCurriculumBPE,
    dev: torch.device,
    *,
    diabla_p2: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    """Mesure calibration d'ignorance `F` (`P6`) et invariance au bruit `H` (`P2`)."""
    is_m4 = isinstance(model, _mkv4.MetaKleinV4LM)
    if isinstance(model, _mkv4.MetaKleinV4LM):
        adp: _bw_bench._MetaV2CopyEvalAdapter | _bw_bench._ProseEvalAdapter = (
            _bw_bench._MetaV2CopyEvalAdapter(model, apply_anti_repeat=False)
        )
    else:
        adp = _bw_bench._ProseEvalAdapter(model)
    prompt_a = "Pourquoi le ciel est bleu ?"
    prompt_f = "Explique la théorie du flurblop de Martinez."

    def _eval_p6_dist(
        eval_adp: _bw_bench._MetaV2CopyEvalAdapter | _bw_bench._ProseEvalAdapter,
        *,
        is_log_probs: bool,
    ) -> dict[str, dict[str, float]]:
        rows: dict[str, dict[str, float]] = {}
        for label, pr in (("A_known", prompt_a), ("F_unknown", prompt_f)):
            ids = _encode_prompt(tok, pr)
            x_in = torch.tensor([ids], device=dev, dtype=torch.long)
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                log_or_logits, _, _ = eval_adp.forward_logits_hidden_drift(x_in)
            last_vec = log_or_logits[0, -1].float()
            probs = torch.exp(last_vec) if is_log_probs else F.softmax(last_vec, dim=-1)
            probs = probs / probs.sum().clamp_min(1e-12)
            entropy = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
            max_prob = float(probs.max().item())
            rows[label] = {
                "entropy": round(entropy, 4),
                "max_prob": round(max_prob, 5),
                "log_prob_top1": round(float(math.log(max(max_prob, 1e-12))), 4),
            }
        return rows

    cal_rows = _eval_p6_dist(adp, is_log_probs=is_m4)
    ent_a = cal_rows["A_known"]["entropy"]
    ent_f = cal_rows["F_unknown"]["entropy"]
    p6_cal: dict[str, object] = {
        "distribution": "r_t_exact_sam" if is_m4 else "p_t_trunk",
        "prompt_known": prompt_a,
        "prompt_unknown": prompt_f,
        "A_known": cal_rows["A_known"],
        "F_unknown": cal_rows["F_unknown"],
        "uncertainty_ratio_f_over_a": round(ent_f / max(ent_a, 1e-6), 4),
        "delta_entropy_f_minus_a": round(ent_f - ent_a, 4),
    }
    if isinstance(model, _mkv4.MetaKleinV4LM):
        trunk_rows = _eval_p6_dist(_bw_bench._ProseEvalAdapter(model), is_log_probs=False)
        ent_a_t = trunk_rows["A_known"]["entropy"]
        ent_f_t = trunk_rows["F_unknown"]["entropy"]
        p6_cal["M4_trunk"] = {
            "distribution": "p_t_trunk",
            "A_known": trunk_rows["A_known"],
            "F_unknown": trunk_rows["F_unknown"],
            "uncertainty_ratio_f_over_a": round(ent_f_t / max(ent_a_t, 1e-6), 4),
            "delta_entropy_f_minus_a": round(ent_f_t - ent_a_t, 4),
        }

    prompt_clean = "Pourquoi le ciel est-il bleu ?"
    prompt_noisy = "explik moa pk le ciel é bleu stp"
    ids_c = torch.tensor([_encode_prompt(tok, prompt_clean)], device=dev, dtype=torch.long)
    ids_n = torch.tensor([_encode_prompt(tok, prompt_noisy)], device=dev, dtype=torch.long)
    with torch.amp.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        _, h_c, _ = adp.forward_logits_hidden_drift(ids_c)
        _, h_n, _ = adp.forward_logits_hidden_drift(ids_n)
    vc_last = F.normalize(h_c[0, -1].float(), p=2.0, dim=-1, eps=1e-8)
    vn_last = F.normalize(h_n[0, -1].float(), p=2.0, dim=-1, eps=1e-8)
    vc_mean = F.normalize(h_c[0].float().mean(dim=0), p=2.0, dim=-1, eps=1e-8)
    vn_mean = F.normalize(h_n[0].float().mean(dim=0), p=2.0, dim=-1, eps=1e-8)
    dia_noisy = float(diabla_p2.get("noisy_bpc", 0.0))  # type: ignore[arg-type]
    dia_norm = float(diabla_p2.get("norm_bpc", 0.0))  # type: ignore[arg-type]
    p2_inv: dict[str, object] = {
        "prompt_clean": prompt_clean,
        "prompt_noisy": prompt_noisy,
        "cosine_last_token": round(float((vc_last * vn_last).sum().item()), 4),
        "cosine_mean_pool": round(float((vc_mean * vn_mean).sum().item()), 4),
        "diabla_noisy_bpc": dia_noisy,
        "diabla_norm_bpc": dia_norm,
        "diabla_noise_gap_bpc": round(dia_noisy - dia_norm, 4),
    }
    return p6_cal, p2_inv


@torch.inference_mode()
def eval_scenarios_ahk(
    model: _mkv4.MetaKleinV4LM | _uod.ModdedNanoGPTCore,
    tok: FastCurriculumBPE,
    dev: torch.device,
    *,
    max_new: int = 64,
    diabla_p2: dict[str, object],
    seed: int = 0,
) -> dict[str, object]:
    """Génère les sorties réelles sur `A, B, C, C', D, E, E', F, H, K` (`ROADMAP.md` §1)."""
    was_t = model.training
    model.eval()
    cu = dev.type == "cuda"
    dt_s = torch.bfloat16 if cu else torch.float32
    is_m4 = isinstance(model, _mkv4.MetaKleinV4LM)
    adp_m4 = (
        _bw_bench._MetaV2CopyEvalAdapter(model, apply_anti_repeat=False)
        if isinstance(model, _mkv4.MetaKleinV4LM)
        else None
    )
    torch.manual_seed(seed + 909)
    scenarios_out: dict[str, object] = {}
    all_turns_ranked: list[tuple[float, dict[str, object]]] = []
    d4s: list[float] = []
    n_loops = 0
    n_total_turns = 0

    try:
        for sc in ROADMAP_SCENARIOS:
            if is_m4:
                assert adp_m4 is not None
                st_m4 = adp_m4.init_decode_states(1, dev, dt_s)
            else:
                assert isinstance(model, _uod.ModdedNanoGPTCore)
                st_gpt = model.init_decode_states(1, dev, dt_s)

            turns_res: list[dict[str, object]] = []
            for turn_idx, prompt_txt in enumerate(sc.turns):
                feed_txt = prompt_txt if turn_idx == 0 else f"\n{prompt_txt}"
                lg: Tensor | None = None
                for tid in _encode_prompt(tok, feed_txt):
                    tok_t = torch.tensor([tid], device=dev, dtype=torch.long)
                    with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                        if is_m4:
                            assert adp_m4 is not None
                            lg, _, st_m4 = adp_m4.step_decode(tok_t, st_m4, clone_sam=False)
                        else:
                            assert isinstance(model, _uod.ModdedNanoGPTCore)
                            lg, _, st_gpt = model.step_decode(tok_t, st_gpt)

                gen: list[int] = []
                for _ in range(max_new):
                    assert lg is not None
                    probs_nuc = _sample_nucleus_probs(lg.reshape(-1), temperature=0.7, top_p=0.9)
                    if is_m4:
                        assert adp_m4 is not None
                        forb = z_algo_cycle_tokens(st_m4.histories[0], window=128)
                        probs_final = kl_project_anti_repeat(probs_nuc, forb)
                    else:
                        probs_final = probs_nuc
                    nxt = torch.multinomial(probs_final.clamp_min(0.0), num_samples=1)
                    nxt_id = int(nxt.item())
                    gen.append(nxt_id)
                    tok_n = nxt.reshape(1)
                    with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                        if is_m4:
                            assert adp_m4 is not None
                            lg, _, st_m4 = adp_m4.step_decode(tok_n, st_m4, clone_sam=False)
                        else:
                            assert isinstance(model, _uod.ModdedNanoGPTCore)
                            lg, _, st_gpt = model.step_decode(tok_n, st_gpt)

                d4 = float(_p2._distinct_n(gen, 4))
                has_loop = _bw_bench._has_periodic_loop(gen, min_len=10)
                d4s.append(d4)
                n_loops += int(has_loop)
                n_total_turns += 1
                raw_out = _p2b._safe_decode_ids(tok, gen)
                turn_rec: dict[str, object] = {
                    "scenario": sc.key,
                    "capacity": sc.capacity,
                    "turn": turn_idx + 1,
                    "prompt": prompt_txt,
                    "expected": sc.expected,
                    "output": raw_out,
                    "d4": round(d4, 4),
                    "has_periodic_loop_10": has_loop,
                }
                turns_res.append(turn_rec)
                score_rank = d4 - (1.0 if has_loop else 0.0)
                all_turns_ranked.append((score_rank, turn_rec))

            scenarios_out[sc.key] = (
                turns_res[0]
                if len(turns_res) == 1
                else {
                    "scenario": sc.key,
                    "capacity": sc.capacity,
                    "expected": sc.expected,
                    "turns": turns_res,
                }
            )

        p6_cal, p2_inv = _measure_p6_and_p2_probes(model, tok, dev, diabla_p2=diabla_p2)
    finally:
        if was_t:
            model.train()

    all_turns_ranked.sort(key=lambda r: r[0])
    ex_bad = all_turns_ranked[0][1] if all_turns_ranked else None
    ex_good = all_turns_ranked[-1][1] if all_turns_ranked else None
    return {
        "n_scenarios": len(ROADMAP_SCENARIOS),
        "n_turns": n_total_turns,
        "max_new": max_new,
        "mean_d4": round(sum(d4s) / max(1, len(d4s)), 4),
        "loop_rate": round(float(n_loops) / float(max(1, n_total_turns)), 4),
        "p6_calibration": p6_cal,
        "p2_noise_invariance": p2_inv,
        "scenarios": scenarios_out,
        "example_good": ex_good,
        "example_bad": ex_bad,
    }


# ============================================================================
# 4. Entraînement modulaire d'un bras (`M4_v4`, `M4_uniform`, `M4_reducible_surprise`, `A0_gpt`)
# ============================================================================
def _run_arm(
    *,
    arm_name: str,
    scale_spec: ScaleSpec,
    tr_ids_split: Tensor,
    va_ids: Tensor,
    tok: FastCurriculumBPE,
    rm: Tensor,
    tb: Tensor,
    diabla: Sequence[tuple[str, str]],
    sl: int,
    wall_s: float,
    max_tokens: int,
    eff: int,
    mbs: int,
    dev: torch.device,
    seed: int,
    smoke: bool,
    gen_tokens: int,
    ref_nll_flat: Tensor | None = None,
    ref_overhead_s: float = 0.0,
    eval_r: bool = True,
    eval_scenarios: bool = True,
) -> tuple[dict[str, object], dict[str, object] | None, dict[str, object] | None]:
    """Entraîne et évalue un bras (`M4_*` ou `A0_gpt`) sur `tr_ids_split` (zéro fuite `val`)."""
    cu = dev.type == "cuda"
    is_m4 = arm_name != "A0_gpt"
    is_rho1 = arm_name == "M4_reducible_surprise"
    if is_rho1 and ref_nll_flat is None:
        raise ValueError("ref_nll_flat est requis pour M4_reducible_surprise")

    _seed_all(seed)
    if cu:
        torch._dynamo.reset()

    m4_tmp = build_m4_for_scale(scale_spec, vocab_size=tok.vocab_size, use_triton=cu)
    target_p = m4_tmp.num_parameters()
    if is_m4:
        model: _mkv4.MetaKleinV4LM | _uod.ModdedNanoGPTCore = m4_tmp.to(dev)
    else:
        del m4_tmp
        model = build_gpt_for_scale(
            scale_spec, vocab_size=tok.vocab_size, target_params=target_p, seq_len=sl
        ).to(dev)

    assert model.head.weight is not model.emb.weight
    adp: _bw_bench._MetaV2CopyEvalAdapter | _bw_bench._ProseEvalAdapter = (
        _bw_bench._MetaV2CopyEvalAdapter(model)
        if isinstance(model, _mkv4.MetaKleinV4LM)
        else _bw_bench._ProseEvalAdapter(model)
    )
    sc = model.cfg.logit_softcap if isinstance(model, _uod.ModdedNanoGPTCore) else None
    opt = _bw_bench._ProseMuonAdamW(model, **_mn2._OPT_KW)
    if isinstance(model, _mkv4.MetaKleinV4LM):
        trunk_v4 = _bw_bench._MetaV4ProseHiddenTrunk(model)
        if cu:
            model.enable_compiled_blocks()
        comp: nn.Module = trunk_v4
    else:
        trunk_gpt = _GPTHiddenTrunk(model, grad_checkpoint=scale_spec.grad_checkpoint)
        comp = torch.compile(trunk_gpt) if cu else trunk_gpt  # type: ignore[assignment]

    tr_dev = tr_ids_split.to(dev, dtype=torch.long)
    n_tr = int(tr_dev.numel())
    mbs_eff = min(mbs, max(1, (n_tr - 1) // sl))
    ar = torch.arange(sl + 1, device=dev, dtype=torch.long).unsqueeze(0)
    ar_cpu = torch.arange(sl + 1, dtype=torch.long).unsqueeze(0)
    wl = mbs_eff * (sl + 1)
    xw = tr_dev[:wl].view(mbs_eff, sl + 1) if wl <= n_tr else tr_dev[: sl + 1].expand(mbs_eff, -1)
    q_w = (
        exact_sam_batch_q(xw[:, :-1], xw[:, 1:], tok.vocab_size, use_cpp=True).to(dev)
        if is_m4
        else None
    )

    _sync(dev)
    t0 = time.perf_counter()
    opt.zero_grad()
    if isinstance(model, _mkv4.MetaKleinV4LM):
        assert q_w is not None
        log_qw = torch.log(q_w.clamp_min(1e-30))
        for r_warm in (1, 2):
            opt.zero_grad()
            with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                h_w, jepa_w, bal_w = comp(xw[:, :-1], r_steps=r_warm)
                ell_w = _bw_bench._v4_chunked_ce_per_token(model, h_w, xw[:, 1:])
                loss_om_w, _ = decoupled_omega_loss(-ell_w, log_qw, omega=0.5, use_triton=cu)
                loss_w = (
                    loss_om_w
                    + float(model.cfg.lambda_jepa) * jepa_w.float()
                    + float(model.cfg.lambda_bal) * bal_w.float()
                )
            torch.autograd.backward(loss_w)
    else:
        with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
            loss_w = _uvm._chunked_ce(comp(xw[:, :-1]), model.head.weight, xw[:, 1:], sc)
        torch.autograd.backward(loss_w)
    with torch.no_grad():
        for bkt in opt.buckets:
            _ = opt._ns5_fn(torch.zeros_like(bkt.bufs), opt.ns_steps)
    opt.zero_grad()
    _sync(dev)
    comp_s = time.perf_counter() - t0
    g0 = _bn2._dynamo_graphs(cu)
    ga = max(1, eff // (mbs_eff * sl))
    if smoke:
        ga = 1
    print(
        f"  [{scale_spec.name}/{arm_name}] warmup_done comp={comp_s:.1f}s g0={g0} "
        f"mbs={mbs_eff} ga={ga} ckpt={scale_spec.grad_checkpoint}",
        flush=True,
    )
    if cu:
        torch.cuda.reset_peak_memory_stats(dev)

    iso_tok_mode = (not smoke) and (max_tokens > 0)
    s_steps = 2
    ck_targets = [
        (float(s_steps) * f if smoke else (float(max_tokens) * f if iso_tok_mode else wall_s * f))
        for f in (0.25, 0.50, 0.75, 1.0)
    ]
    gen_gpu = torch.Generator(device=dev).manual_seed(seed + 101)
    gen_cpu = torch.Generator(device="cpu").manual_seed(seed + 101)
    r_rng = random.Random(seed + 777)

    curve: list[dict[str, object]] = []
    train_s = 0.0
    step = 0
    toks = 0
    ck_i = 0
    last_l = 0.0
    last_meta_met: dict[str, float] | None = None
    last_log_s = 0.0
    nw_ck = 1 if smoke else 8

    model.train()
    while (step < s_steps) if smoke else (toks < max_tokens if iso_tok_mode else train_s < wall_s):
        t_st = time.perf_counter()
        prog = (
            (step / float(s_steps))
            if smoke
            else (
                min(1.0, float(toks) / float(max_tokens))
                if iso_tok_mode
                else min(1.0, train_s / max(wall_s, 1e-6))
            )
        )
        opt.set_lr_scale(_mn2._wsd_sqrt_lr(prog))
        opt.zero_grad()
        sloss = torch.zeros((), device=dev, dtype=torch.float32)
        meta_acc: dict[str, float] = {}

        idx_list = [
            torch.randint(0, max(1, n_tr - sl - 1), (mbs_eff,), generator=gen_cpu)
            for _ in range(ga)
        ]
        step_batches = (
            _bw_bench._prepare_m2_step_batches(tr_ids_split, ar_cpu, idx_list, tok.vocab_size)
            if is_m4
            else None
        )

        for g_idx in range(ga):
            if is_m4:
                assert step_batches is not None and isinstance(model, _mkv4.MetaKleinV4LM)
                b_cpu, q_cpu = step_batches[g_idx]
                b = b_cpu.to(dev)
                q_target = q_cpu.to(dev)
                r_draw = r_rng.choice((1, 2))
                ref_batch: Tensor | None = None
                if is_rho1:
                    assert ref_nll_flat is not None
                    tgt_pos = idx_list[g_idx].unsqueeze(1) + ar_cpu[:, 1:]
                    ref_batch = ref_nll_flat[tgt_pos].to(dev, dtype=torch.float32)

                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                    h_b, loss_jepa, loss_bal = comp(b[:, :-1], r_steps=r_draw)
                    ell_b = _bw_bench._v4_chunked_ce_per_token(model, h_b, b[:, 1:])
                    mask_sel: Tensor | None = None
                    rho_stats: dict[str, float] = {}
                    if is_rho1:
                        assert ref_batch is not None
                        mask_sel, rho_stats = compute_reducible_surprise_mask(ell_b, ref_batch)
                    loss_om_b, aux_copy = compute_decoupled_rho1_loss(
                        ell_b,
                        torch.log(q_target.clamp_min(1e-30)),
                        mask_sel=mask_sel,
                        omega=0.5,
                        use_triton=cu,
                    )
                    loss_b = (
                        loss_om_b
                        + float(model.cfg.lambda_jepa) * loss_jepa.float()
                        + float(model.cfg.lambda_bal) * loss_bal.float()
                    )
                loss = loss_b / float(ga)
                met_b: dict[str, float] = {
                    "jepa_loss": float(loss_jepa.detach().item()),
                    "bal_loss": float(loss_bal.detach().item()),
                    "r_draw": float(r_draw),
                    "trunk_nll": float(ell_b.detach().mean().item()),
                    "loss_omega": float(loss_om_b.detach().item()),
                    "alpha_q_mean": float(aux_copy["alpha_q"].detach().mean().item()),
                    "gamma_neural_mean": float(aux_copy["gamma_neural"].detach().mean().item()),
                    **rho_stats,
                }
                for mk, mv in met_b.items():
                    meta_acc[mk] = meta_acc.get(mk, 0.0) + mv / float(ga)
            else:
                idx = torch.randint(
                    0, max(1, n_tr - sl - 1), (mbs_eff,), device=dev, generator=gen_gpu
                )
                b = tr_dev[idx.unsqueeze(1) + ar]
                with torch.amp.autocast(dev.type, torch.bfloat16, enabled=cu):
                    loss = _uvm._chunked_ce(
                        comp(b[:, :-1]), model.head.weight, b[:, 1:], sc
                    ) / float(ga)
            torch.autograd.backward(loss)
            sloss = sloss + loss.detach()
            toks += mbs_eff * sl

        clip_grad_norm_fast(model.parameters(), 1.0)
        opt.step()
        _sync(dev)
        train_s += time.perf_counter() - t_st
        step += 1
        last_l = float(sloss.item())
        if meta_acc:
            last_meta_met = {k: round(v, 4) for k, v in meta_acc.items()}

        if (step in (1, 2, 10)) or (train_s - last_log_s >= 30.0):
            last_log_s = train_s
            vr_cur = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2) if cu else 0.0
            kt_s = float(toks) / max(train_s, 1e-6) / 1000.0
            kept_str = (
                f" kept={last_meta_met.get('kept_frac', 1.0):.2f}"
                if (last_meta_met is not None and "kept_frac" in last_meta_met)
                else ""
            )
            print(
                f"  [{scale_spec.name}/{arm_name}] st={step} t={train_s:.1f}s {kt_s:.1f}Kt/s "
                f"loss={last_l:.3f} vram={vr_cur:.0f}MB{kept_str}",
                flush=True,
            )

        prog_val = float(step) if smoke else (float(toks) if iso_tok_mode else train_s)
        while ck_i < len(ck_targets) and prog_val >= ck_targets[ck_i]:
            bc, dc = _ld._eval_bpc_cfg(
                adp,  # type: ignore[arg-type]
                va_ids,
                tb,
                sl,
                dev,
                nw_ck,
                adp.cfg.k_train,
                adp.cfg.dt_train,
            )
            pt_c: dict[str, object] = {
                "frac": round((ck_i + 1) * 0.25, 2),
                "t_s": round(train_s, 3),
                "total_wall_s": round(train_s + (ref_overhead_s if is_rho1 else 0.0), 3),
                "step": step,
                "tokens": toks,
                "bpc": bc,
                "drift": dc,
            }
            if last_meta_met is not None:
                for k_opt in ("jepa_loss", "bal_loss", "kept_frac", "reducible_mean"):
                    if k_opt in last_meta_met:
                        pt_c[k_opt] = last_meta_met[k_opt]
            curve.append(pt_c)
            ck_i += 1
            model.train()

    if (not curve) or _as_int(curve[-1]["step"]) != step:
        bc, dc = _ld._eval_bpc_cfg(
            adp,  # type: ignore[arg-type]
            va_ids,
            tb,
            sl,
            dev,
            nw_ck,
            adp.cfg.k_train,
            adp.cfg.dt_train,
        )
        curve.append(
            {
                "frac": 1.0,
                "t_s": round(train_s, 3),
                "total_wall_s": round(train_s + (ref_overhead_s if is_rho1 else 0.0), 3),
                "step": step,
                "tokens": toks,
                "bpc": bc,
                "drift": dc,
            }
        )

    xg = max(0, _bn2._dynamo_graphs(cu) - g0)
    vr = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2) if cu else 0.0
    del opt, comp, tr_dev
    if isinstance(model, _mkv4.MetaKleinV4LM):
        model.disable_compiled_blocks()
    if cu:
        torch.cuda.empty_cache()

    ew, dn, nw, ww, ctxs, ng = (
        (1, 2, 1, 1, (64,), 2) if smoke else (16, 120, 16, 8, (4096, 8192), 16)
    )
    fw = _ld._eval_fineweb_and_e2(adp, va_ids, tok, rm, tb, sl, dev, ew)  # type: ignore[arg-type]
    fw["max_sphere_norm_drift"] = fw.pop("max_quat_norm_drift")
    fw["nll_by_chunk_pos"] = _bw_bench._eval_nll_by_chunk_pos(
        adp, va_ids, sl, dev, ew, chunk_size=scale_spec.chunk_size
    )
    ndl = _ld._eval_needle(
        adp,  # type: ignore[arg-type]
        va_ids,
        tok,
        sl,
        dev,
        nw,
        seed,
        adp.cfg.k_train,
        dt=adp.cfg.dt_train,
    )
    dia = _ld._eval_diabla(adp, diabla, tok, tb, sl, dev, dn)  # type: ignore[arg-type]
    w8 = (
        _bw_bench._eval_w8a8_meta(model, va_ids, tb, sl, dev, ww)
        if isinstance(model, _mkv4.MetaKleinV4LM)
        else _uvm._eval_w8a8(model, va_ids, tb, sl, dev, ww)
    )
    lowbit: dict[str, object] | None = None
    if (not smoke) or eval_scenarios:
        n_w = 1 if smoke else min(4, int(va_ids.numel()) // (sl + 1))
        probe_ids = (
            va_ids[: n_w * (sl + 1)].to(dev, torch.long).view(n_w, sl + 1)
            if n_w >= 1
            else va_ids[: min(int(va_ids.numel()), sl + 1)].to(dev, torch.long).unsqueeze(0)
        )
        lowbit = _mfv3.eval_lowbit_quantization_probe(
            model, probe_ids, group_size=64, include_embeddings=False, r_steps_v3=1
        )
    inf = _bw_bench._probe_inference_all(
        model,
        va_ids,
        dev,
        ctxs,
        ng,
        adp_v2=(adp if isinstance(adp, _bw_bench._MetaV2CopyEvalAdapter) else None),
    )
    bw_diag = (
        _bw_bench._bw_prose_diagnostics(model, va_ids, sl, dev)
        if isinstance(model, _mkv4.MetaKleinV4LM)
        else None
    )

    r_axis_out: dict[str, object] | None = None
    scenarios_out: dict[str, object] | None = None
    if eval_r and isinstance(model, _mkv4.MetaKleinV4LM):
        r_axis_out = eval_r_axis(
            model,
            va_ids,
            tok,
            rm,
            tb,
            diabla,
            sl=sl,
            dev=dev,
            seed=seed,
            smoke=smoke,
            source_arm=f"{scale_spec.name}/{arm_name}",
        )
    if eval_scenarios:
        scenarios_out = eval_scenarios_ahk(
            model,
            tok,
            dev,
            max_new=gen_tokens,
            diabla_p2=dia,
            seed=seed,
        )

    n_p = model.num_parameters()
    del model, adp
    gc.collect()
    if cu:
        torch.cuda.empty_cache()

    tps = float(toks) / max(train_s, 1e-6)
    total_wall_arm = train_s + (ref_overhead_s if is_rho1 else 0.0)
    print(
        f"  [{scale_spec.name}/{arm_name}] p={n_p:,} st={step} {tps / 1000:.1f}Kt/s "
        f"bpc={fw['val_bpc_raw']} ndl_q1={ndl['delta_bits_first_tok_q1']} "
        f"dia={dia['noisy_bpc']} w8={w8['w8a8_delta_bpb']} vram={vr:.0f}MB",
        flush=True,
    )
    arm_out: dict[str, object] = {
        "arm": arm_name,
        "scale": scale_spec.name,
        "n_params": n_p,
        "steps": step,
        "tokens_seen": toks,
        "tok_per_s": round(tps, 1),
        "actual_train_s": round(train_s, 3),
        "ref_overhead_s": round(ref_overhead_s if is_rho1 else 0.0, 3),
        "total_wall_s": round(total_wall_arm, 3),
        "compile_s": round(comp_s, 2),
        "peak_vram_mb": round(vr, 1),
        "extra_dynamo_graphs": xg,
        "last_loss": round(last_l, 4),
        "meta_train_metrics": last_meta_met,
        "bw_diag": bw_diag,
        "curve": curve,
        "fineweb_4k": fw,
        "needle_4k": ndl,
        "diabla_p2": dia,
        "w8a8": w8,
        "lowbit_probe": lowbit,
        "inference_probe": inf,
    }
    return arm_out, r_axis_out, scenarios_out


# ============================================================================
# 5. Orchestration CLI (`s_curve`, `n_r_curation`, `all`)
# ============================================================================
def _load_corpus_and_tokenizer(
    args: argparse.Namespace, *, sl: int
) -> tuple[Tensor, Tensor, FastCurriculumBPE, Tensor, Tensor, list[tuple[str, str]], Path | None]:
    def _read_docs(p: Path) -> list[str]:
        return [
            doc
            for doc in p.read_text("utf-8", errors="replace").split("\n\n---\n\n")
            if doc.strip()
        ]

    tmp_bpe: Path | None = None
    if args.smoke_cpu and (not args.train_txt.exists() or not args.val_txt.exists()):
        tr_docs, va_docs, diabla = _p2b._load_smoke_real_corpus(
            Path("data/train_multidomain/general_fr.txt")
        )
        tr_docs = tr_docs[:8]
        va_docs = va_docs[:4]
        vocab = 512
        bpe_path = args.out.parent / f"n3_smoke_bpe_v{vocab}.json"
        tmp_bpe = bpe_path
    else:
        tr_docs = _read_docs(args.train_txt)
        va_docs = _read_docs(args.val_txt)
        diabla = _p2._load_diabla_pairs(args.diabla_jsonl)
        vocab = 8192
        bpe_path = args.out.parent / f"n3_bpe_v{vocab}.json"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tok = FastCurriculumBPE.fit_or_load(
        tr_docs, cache_path=bpe_path, vocab_size=vocab, fit_sample_bytes=16 * 1024 * 1024
    )
    tr_ids = torch.tensor(tok.encode_docs(tr_docs), dtype=torch.int32)
    va_ids = torch.tensor(tok.encode_docs(va_docs), dtype=torch.int32)
    if int(tr_ids.numel()) < 2 * (sl + 2) or int(va_ids.numel()) < sl + 2:
        raise RuntimeError(
            f"Corpus trop court pour seq_len={sl} : train={tr_ids.numel()}, val={va_ids.numel()}"
        )
    rm, _ = _p2b._compute_rare_token_mask(tr_ids, tok.vocab_size)
    tb = _p2b._precompute_token_byte_lens(tok)
    return tr_ids, va_ids, tok, rm, tb, diabla, tmp_bpe


def _adapted_mbs(scale: str, base_mbs: int, sl: int, cu: bool, vgb: float, smoke: bool) -> int:
    if smoke:
        return min(2, max(1, base_mbs))
    mbs_out = max(1, base_mbs)
    if cu and vgb < 28.0:
        mbs_out = min(mbs_out, 2 if scale == "S3_72M" else 4)
        if sl >= 8192:
            mbs_out = min(mbs_out, 1 if scale == "S3_72M" else 2)
    elif cu and vgb < 45.0:
        mbs_out = min(mbs_out, 2 if scale == "S3_72M" else 4)
        if sl >= 8192:
            mbs_out = min(mbs_out, 2)
    return mbs_out


def _resolve_arm_selections(mode: str, arms_arg: str) -> tuple[list[str], list[str]]:
    raw = [a.strip() for a in arms_arg.split(",") if a.strip()]
    valid = set(S_CURVE_ARMS) | set(N_CURATION_ARMS)
    if any(a not in valid for a in raw):
        raise ValueError(f"Bras invalides : {raw} (attendu parmi {sorted(valid)})")
    if not raw:
        return list(S_CURVE_ARMS), list(N_CURATION_ARMS)
    s_arms = [a for a in raw if a in S_CURVE_ARMS]
    n_arms = [a for a in raw if a in N_CURATION_ARMS]
    if mode == "all" and not n_arms and s_arms:
        n_arms = list(N_CURATION_ARMS)
    if mode == "s_curve" and not s_arms:
        raise ValueError(
            f"Aucun bras S-curve sélectionné parmi {raw} (attendu dans {S_CURVE_ARMS})"
        )
    if mode == "n_r_curation" and not n_arms:
        raise ValueError(
            f"Aucun bras N-curation sélectionné parmi {raw} (attendu dans {N_CURATION_ARMS})"
        )
    return s_arms, n_arms


def _pick_good_bad_from_arms(
    arms_dict: dict[str, dict[str, object]],
) -> tuple[object, object]:
    scored: list[tuple[float, object, object]] = []
    for rec in arms_dict.values():
        fw = rec.get("fineweb_4k")
        if isinstance(fw, dict):
            val_bpc = float(fw.get("val_bpc_raw", 99.0))
            scored.append((val_bpc, fw.get("example_good"), fw.get("example_bad")))
    if not scored:
        return None, None
    scored.sort(key=lambda r: r[0])
    return scored[0][1], scored[-1][2]


def build_arg_parser() -> argparse.ArgumentParser:
    """Construit le parseur CLI modulaire de `bench_n3_scaling_v4_gpu.py`."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=ALL_MODES, default="all")
    ap.add_argument("--scales", default=",".join(SCALES))
    ap.add_argument("--arms", default="")
    ap.add_argument("--wall-s", type=float, default=180.0)
    ap.add_argument("--ref-wall-s", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--eff-tokens-per-step", type=int, default=65_536)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke-cpu", "--smoke", action="store_true", dest="smoke_cpu")
    for flag, d_path in (
        ("--train-txt", "data/cache/p2_clean_fr_train.txt"),
        ("--val-txt", "data/cache/p2_clean_fr_val.txt"),
        ("--diabla-jsonl", "data/corpora/diabla/diabla_noisy_fr.jsonl"),
        ("--out", "experiments/research/results/bench_n3_scaling_v4_gpu.json"),
    ):
        ap.add_argument(flag, type=Path, default=Path(d_path))
    return ap


def run_benchmark(args: argparse.Namespace) -> dict[str, object]:
    """Exécute le banc modulaire `N3` selon `args` et écrit le JSON atomique."""
    scales_sel = [s.strip() for s in str(args.scales).split(",") if s.strip()]
    if not scales_sel or any(s not in SCALES for s in scales_sel):
        raise ValueError(f"Échelles invalides : {scales_sel} (attendu dans {SCALES})")
    s_arms, n_arms = _resolve_arm_selections(str(args.mode), str(args.arms))

    t_all = time.perf_counter()
    dev = torch.device(
        "cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    cu = dev.type == "cuda"
    if cu:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    gpu = torch.cuda.get_device_name(0) if cu else "cpu"
    vgb = round(torch.cuda.get_device_properties(0).total_memory / (1024.0**3), 2) if cu else 0.0
    sl = 64 if args.smoke_cpu else int(args.seq_len)
    gen_tokens = 6 if args.smoke_cpu else int(args.gen_tokens)
    cs = 16 if args.smoke_cpu else int(args.chunk_size)

    m4_parity_cuda: dict[str, object] | None = None
    if cu:
        m4_parity_cuda = _bw_bench._check_meta_klein_v4_parity_cuda(dev, cs)

    tr_ids, va_ids, tok, rm, tb, diabla, tmp_bpe = _load_corpus_and_tokenizer(args, sl=sl)
    eff = (2 * sl) if args.smoke_cpu else int(args.eff_tokens_per_step)

    print(
        f"[N3 SCALING V4 START] mode={args.mode} dev={dev} ({gpu}, {vgb} GB) scales={scales_sel} "
        f"T={sl} eff={eff} wall_s={args.wall_s} max_tokens={args.max_tokens} smoke={args.smoke_cpu}",
        flush=True,
    )

    vgb_opt: float | None = vgb if cu else None
    param_parity: dict[str, object] = {
        sc_name: verify_scale_param_parity(
            sc_name,
            vocab_size=tok.vocab_size,
            smoke=bool(args.smoke_cpu),
            chunk_size=cs,
            use_triton=False,
            seq_len=sl,
            vram_gb=vgb_opt,
        )
        for sc_name in scales_sel
    }

    s_curve_res: dict[str, dict[str, object]] = {}
    n_curation_res: dict[str, object] = {}
    r_axis_res: dict[str, object] | None = None
    scenarios_res: dict[str, object] = {"arms": {}}
    scenarios_arms: dict[str, dict[str, object]] = {}
    scenarios_scale = ""

    try:
        # 1. Axe S : 3 échelles uniformes D4
        if args.mode in ("s_curve", "all"):
            for sc_name in scales_sel:
                spec = get_scale_spec(
                    sc_name, smoke=bool(args.smoke_cpu), chunk_size=cs, vram_gb=vgb_opt
                )
                mbs_sc = _adapted_mbs(
                    sc_name, int(args.micro_batch_size), sl, cu, vgb, bool(args.smoke_cpu)
                )
                sc_arms_res: dict[str, dict[str, object]] = {}
                scen_scale_match = (
                    (sc_name == scales_sel[0]) if args.smoke_cpu else (sc_name == scales_sel[-1])
                )
                want_r_in_s = args.mode == "s_curve" and (sc_name == scales_sel[-1])
                for arm_name in s_arms:
                    arm_rec, r_ax, sc_ahk = _run_arm(
                        arm_name=arm_name,
                        scale_spec=spec,
                        tr_ids_split=tr_ids,
                        va_ids=va_ids,
                        tok=tok,
                        rm=rm,
                        tb=tb,
                        diabla=diabla,
                        sl=sl,
                        wall_s=float(args.wall_s),
                        max_tokens=int(args.max_tokens),
                        eff=eff,
                        mbs=mbs_sc,
                        dev=dev,
                        seed=int(args.seed),
                        smoke=bool(args.smoke_cpu),
                        gen_tokens=gen_tokens,
                        eval_r=want_r_in_s,
                        eval_scenarios=scen_scale_match,
                    )
                    sc_arms_res[arm_name] = arm_rec
                    if r_ax is not None:
                        r_axis_res = r_ax
                    if sc_ahk is not None:
                        scenarios_arms[arm_name] = sc_ahk
                        scenarios_scale = sc_name

                sc_good, sc_bad = _pick_good_bad_from_arms(sc_arms_res)
                s_curve_res[sc_name] = {
                    "param_parity": param_parity[sc_name],
                    "arms": sc_arms_res,
                    "example_good": sc_good,
                    "example_bad": sc_bad,
                }

        # 2. Axe N : Curation par surprise réductible (RHO-1 MDL) sur split 90 % disjoint
        if args.mode in ("n_r_curation", "all"):
            n_scale = "S2_35M" if "S2_35M" in scales_sel else scales_sel[0]
            spec_n = get_scale_spec(
                n_scale, smoke=bool(args.smoke_cpu), chunk_size=cs, vram_gb=vgb_opt
            )
            mbs_n = _adapted_mbs(
                n_scale, int(args.micro_batch_size), sl, cu, vgb, bool(args.smoke_cpu)
            )
            ref_tr_ids, main_tr_ids = split_train_disjoint(tr_ids, sl)
            ref_wall_eff = (
                float(args.ref_wall_s)
                if float(args.ref_wall_s) > 0.0
                else min(25.0, max(10.0, 0.15 * float(args.wall_s)))
            )
            need_ref = "M4_reducible_surprise" in n_arms
            if need_ref:
                ref_nll_flat, ref_meta = fit_and_score_reference(
                    ref_tr_ids,
                    main_tr_ids,
                    vocab_size=tok.vocab_size,
                    seq_len=sl,
                    mbs=mbs_n,
                    eff_tokens_per_step=eff,
                    ref_wall_s=ref_wall_eff,
                    chunk_size=cs,
                    dev=dev,
                    seed=int(args.seed),
                    smoke=bool(args.smoke_cpu),
                )
            else:
                ref_nll_flat = None
                ref_meta = {"ref_overhead_s": 0.0, "main_train_tokens": int(main_tr_ids.numel())}

            ref_overhead_s = float(ref_meta["ref_overhead_s"])  # type: ignore[arg-type]
            target_toks = int(args.max_tokens)
            n_arms_res: dict[str, dict[str, object]] = {}

            # Ordonner M4_uniform avant M4_reducible_surprise pour verrouiller target_toks iso-tokens
            ordered_n_arms = [a for a in N_CURATION_ARMS if a in n_arms]
            for arm_name in ordered_n_arms:
                arm_max_toks = target_toks
                want_r_n = (arm_name == "M4_reducible_surprise") or (
                    arm_name == "M4_uniform" and "M4_reducible_surprise" not in ordered_n_arms
                )
                want_sc_n = args.mode == "n_r_curation"
                arm_rec, r_ax, sc_ahk = _run_arm(
                    arm_name=arm_name,
                    scale_spec=spec_n,
                    tr_ids_split=main_tr_ids,
                    va_ids=va_ids,
                    tok=tok,
                    rm=rm,
                    tb=tb,
                    diabla=diabla,
                    sl=sl,
                    wall_s=float(args.wall_s),
                    max_tokens=arm_max_toks,
                    eff=eff,
                    mbs=mbs_n,
                    dev=dev,
                    seed=int(args.seed),
                    smoke=bool(args.smoke_cpu),
                    gen_tokens=gen_tokens,
                    ref_nll_flat=ref_nll_flat if arm_name == "M4_reducible_surprise" else None,
                    ref_overhead_s=ref_overhead_s,
                    eval_r=want_r_n,
                    eval_scenarios=want_sc_n,
                )
                n_arms_res[arm_name] = arm_rec
                if target_toks == 0 and arm_name == "M4_uniform":
                    target_toks = _as_int(arm_rec["tokens_seen"])
                if r_ax is not None and (r_axis_res is None or arm_name == "M4_reducible_surprise"):
                    r_axis_res = r_ax
                if sc_ahk is not None and args.mode == "n_r_curation":
                    scenarios_arms[arm_name] = sc_ahk
                    scenarios_scale = n_scale

            if target_toks == 0 and n_arms_res:
                target_toks = _as_int(next(iter(n_arms_res.values()))["tokens_seen"])
            ref_frac = round(float(ref_tr_ids.numel()) / float(max(1, tr_ids.numel())), 4)
            main_frac = round(float(main_tr_ids.numel()) / float(max(1, tr_ids.numel())), 4)
            train_data_frac: dict[str, object] = {
                "ref_split_frac": ref_frac,
                "main_split_frac": main_frac,
                "M4_uniform": main_frac,
                "A0_gpt": main_frac,
                "M4_reducible_surprise": round(ref_frac + main_frac, 4) if need_ref else main_frac,
                "note": (
                    "M4_uniform et A0_gpt voient uniquement main_train_ids (0.9) ; "
                    "M4_reducible_surprise utilise ref_train_ids (0.1) pour ref_model + "
                    "main_train_ids (0.9) = 1.0, zéro fuite sur val_ids."
                ),
            }
            n_good, n_bad = _pick_good_bad_from_arms(n_arms_res)
            n_curation_res = {
                "scale": n_scale,
                "train_data_frac": train_data_frac,
                "ref_overhead": ref_meta,
                "target_tokens": target_toks,
                "arms": n_arms_res,
                "example_good": n_good,
                "example_bad": n_bad,
            }

        sc_ex_good: object = None
        sc_ex_bad: object = None
        if scenarios_arms:
            first_key = "M4_v4" if "M4_v4" in scenarios_arms else next(iter(scenarios_arms))
            sc_ex_good = scenarios_arms[first_key].get("example_good")
            sc_ex_bad = scenarios_arms[first_key].get("example_bad")
        scenarios_res = {
            "scale": scenarios_scale,
            "arms": scenarios_arms,
            "example_good": sc_ex_good,
            "example_bad": sc_ex_bad,
        }

        top_good = (
            n_curation_res.get("example_good")
            if n_curation_res
            else (
                next(iter(s_curve_res.values())).get("example_good") if s_curve_res else sc_ex_good
            )
        )
        top_bad = (
            n_curation_res.get("example_bad")
            if n_curation_res
            else (next(iter(s_curve_res.values())).get("example_bad") if s_curve_res else sc_ex_bad)
        )

        total_wall_s = round(time.perf_counter() - t_all, 3)
        report: dict[str, object] = {
            "experiment_id": "N3_SCALING_V4_RHO1_SCENARIOS_GPU",
            "meta": {
                "gpu_name": gpu,
                "vram_total_gb": vgb,
                "torch_version": torch.__version__,
                "triton_available": TRITON_AVAILABLE,
                "fla_available": FLA_AVAILABLE,
                "m4_cuda_parity": m4_parity_cuda,
                "mode": args.mode,
                "scales": scales_sel,
                "s_arms": s_arms,
                "n_arms": n_arms,
                "smoke_cpu": bool(args.smoke_cpu),
                "seed": int(args.seed),
                "seq_len": sl,
                "chunk_size": cs,
                "wall_s": float(args.wall_s),
                "max_tokens": int(args.max_tokens),
                "eff_tokens_per_step": eff,
                "micro_batch_size": int(args.micro_batch_size),
                "vocab_size": tok.vocab_size,
                "train_tokens": int(tr_ids.numel()),
                "val_tokens": int(va_ids.numel()),
                "diabla_pairs": len(diabla),
                "param_parity": param_parity,
                "total_wall_s": total_wall_s,
            },
            "s_curve": s_curve_res,
            "n_r_curation": n_curation_res,
            "r_axis": r_axis_res,
            "scenarios_ahk": scenarios_res,
            "example_good": top_good,
            "example_bad": top_bad,
        }

        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")
        tmp.replace(args.out)
        print(f"[N3 SCALING V4 DONE] total={total_wall_s:.2f}s -> {args.out}", flush=True)
        return report
    finally:
        if tmp_bpe is not None and tmp_bpe.exists():
            tmp_bpe.unlink()


def main() -> None:
    """Point d'entrée CLI du banc modulaire `N3`."""
    parser = build_arg_parser()
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
