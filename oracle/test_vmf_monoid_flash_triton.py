"""Tests de parité algébrique, `gradcheck` FP64 et audit structurel des noyaux Flash-Monoid."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest  # type: ignore[import-not-found]
import torch
import torch.nn.functional as F
from oracle.meta_klein_v4 import _EPS_NORM, _SLOT_Z_THRESH, SphericalVMFMonoidLayer, monoid_scan
from oracle.vmf_monoid_flash_triton import (
    TRITON_AVAILABLE,
    flash_vmf_monoid_read,
    fused_vmf_chunk_write_prep,
)
from torch import Tensor

_KERNEL_MODULE_PATH = Path(__file__).with_name("vmf_monoid_flash_triton.py")


def _backward(loss: Tensor) -> None:
    """Déclenche `loss.backward()` avec compatibilité stricte `mypy --strict`."""
    loss.backward()  # type: ignore[no-untyped-call]


def _assert_grad_close(
    name: str,
    g_ref: Tensor | None,
    g_fl: Tensor | None,
    *,
    atol: float,
    ctx_label: str,
) -> None:
    """Vérifie la parité stricte entre gradient référence et gradient Flash-Monoid."""
    if g_ref is None:
        if g_fl is not None and g_fl.numel() > 0:
            err_zero = float(g_fl.abs().max().item())
            assert err_zero == 0.0, f"Gradient non nul pour {name} ({ctx_label}): {err_zero:.3e}"
        return
    assert g_fl is not None, f"Gradient manquant pour {name} ({ctx_label})"
    if g_ref.numel() == 0:
        assert g_fl.numel() == 0
        return
    err = float((g_fl - g_ref).abs().max().item())
    assert err < atol, f"Erreur grad {name} ({ctx_label}): {err:.3e} >= {atol:.3e}"


def _reference_eq2_autograd(
    q_blk: Tensor,
    k_blk: Tensor,
    v_blk: Tensor,
    mu_m: Tensor,
    v_bar_m: Tensor,
    log_k_norm: Tensor,
    slot_valid: Tensor,
    l_pref: Tensor,
    gamma: Tensor,
    kappa_attn: Tensor,
    b0: Tensor,
) -> Tensor:
    """Réplique littérale de la lecture Éq. (2) de `SphericalVMFMonoidLayer.forward_monoid`."""
    bsz, n_heads, n_c, c_sz, _ = q_blk.shape
    wd = q_blk.dtype
    dev = q_blk.device

    idx_c = torch.arange(c_sz, device=dev, dtype=wd)
    dist_curr = idx_c.unsqueeze(1) - idx_c.unsqueeze(0)
    causal_mask_curr = dist_curr >= 0
    dist_curr_safe = torch.where(causal_mask_curr, dist_curr, torch.zeros_like(dist_curr))

    dot_curr = torch.matmul(q_blk, k_blk.transpose(-1, -2))
    logit_curr_raw = (
        kappa_attn[None, :, None, None, None] * dot_curr
        - gamma[None, :, None, None, None] * dist_curr_safe[None, None, None, :, :]
    )
    logit_curr = torch.where(causal_mask_curr[None, None, None, :, :], logit_curr_raw, -math.inf)
    logit_null = b0[None, :, None, None, None].expand(bsz, n_heads, n_c, c_sz, 1)

    m_cur = torch.maximum(logit_curr.max(dim=-1, keepdim=True).values, logit_null)
    e_curr = torch.exp(logit_curr - m_cur)
    e_null = torch.exp(logit_null - m_cur)
    num = torch.matmul(e_curr, v_blk)
    den = e_curr.sum(dim=-1, keepdim=True) + e_null

    if n_c >= 2:
        dist_prev = float(c_sz) + idx_c.unsqueeze(1) - idx_c.unsqueeze(0)
        dot_prev = torch.matmul(q_blk[:, :, 1:], k_blk[:, :, :-1].transpose(-1, -2))
        logit_prev = (
            kappa_attn[None, :, None, None, None] * dot_prev
            - gamma[None, :, None, None, None] * dist_prev[None, None, None, :, :]
        )
        m_prev = logit_prev.max(dim=-1, keepdim=True).values
        m_new_1 = torch.maximum(m_cur[:, :, 1:], m_prev)
        s_old_1 = torch.exp(m_cur[:, :, 1:] - m_new_1)
        s_prev_1 = torch.exp(m_prev - m_new_1)
        e_prev = torch.exp(logit_prev - m_prev)
        num_1 = num[:, :, 1:] * s_old_1 + torch.matmul(e_prev, v_blk[:, :, :-1]) * s_prev_1
        den_1 = den[:, :, 1:] * s_old_1 + e_prev.sum(dim=-1, keepdim=True) * s_prev_1
        num = torch.cat([num[:, :, :1], num_1], dim=2)
        den = torch.cat([den[:, :, :1], den_1], dim=2)
        m_cur = torch.cat([m_cur[:, :, :1], m_new_1], dim=2)

    if n_c >= 3:
        dot_slot = torch.matmul(q_blk[:, :, 2:], mu_m.transpose(-1, -2))
        surv_log = l_pref[:, :, 1:-1, -1:, :] + l_pref[:, :, 2:, :, :]
        logit_slot_raw = (
            kappa_attn[None, :, None, None, None] * dot_slot + log_k_norm.unsqueeze(3) + surv_log
        )
        logit_slot = torch.where(slot_valid.bool().unsqueeze(3), logit_slot_raw, -math.inf)
        m_new_2 = torch.maximum(m_cur[:, :, 2:], logit_slot.max(dim=-1, keepdim=True).values)
        s_old_2 = torch.exp(m_cur[:, :, 2:] - m_new_2)
        e_slot = torch.exp(logit_slot - m_new_2)
        num_2 = num[:, :, 2:] * s_old_2 + torch.matmul(e_slot, v_bar_m)
        den_2 = den[:, :, 2:] * s_old_2 + e_slot.sum(dim=-1, keepdim=True)
        num = torch.cat([num[:, :, :2], num_2], dim=2)
        den = torch.cat([den[:, :, :2], den_2], dim=2)

    return num / den


def _make_read_tensors(
    *,
    bsz: int,
    n_heads: int,
    n_c: int,
    c_sz: int,
    n_slots: int,
    d_s: int,
    dtype: torch.dtype,
    device: torch.device,
    seed: int = 1234,
    all_slots_invalid: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Génère un jeu synthétique réaliste de tenseurs unitaires et états monoïdes."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_cm = max(0, n_c - 2)
    q_blk = F.normalize(
        torch.randn((bsz, n_heads, n_c, c_sz, d_s), generator=gen, dtype=dtype), dim=-1
    ).to(device)
    k_blk = F.normalize(
        torch.randn((bsz, n_heads, n_c, c_sz, d_s), generator=gen, dtype=dtype), dim=-1
    ).to(device)
    v_blk = F.normalize(
        torch.randn((bsz, n_heads, n_c, c_sz, d_s), generator=gen, dtype=dtype), dim=-1
    ).to(device)
    mu_m = F.normalize(
        torch.randn((bsz, n_heads, n_cm, n_slots, d_s), generator=gen, dtype=dtype), dim=-1
    ).to(device)
    v_bar_m = (
        torch.randn((bsz, n_heads, n_cm, n_slots, d_s), generator=gen, dtype=dtype) * 0.5
    ).to(device)
    log_k_norm = (
        torch.randn((bsz, n_heads, n_cm, n_slots), generator=gen, dtype=dtype) * 0.7 - 0.5
    ).to(device)
    if all_slots_invalid:
        slot_valid = torch.zeros((bsz, n_heads, n_cm, n_slots), dtype=torch.bool, device=device)
    else:
        slot_valid = (torch.rand((bsz, n_heads, n_cm, n_slots), generator=gen) > 0.25).to(device)
    la_neg = -torch.rand((bsz, n_heads, n_c, c_sz, n_slots), generator=gen, dtype=dtype) * 0.15
    l_pref = torch.cumsum(la_neg, dim=3).to(device)
    gamma = (0.02 + 0.3 * torch.rand((n_heads,), generator=gen, dtype=dtype)).to(device)
    kappa_attn = (2.0 + 6.0 * torch.rand((n_heads,), generator=gen, dtype=dtype)).to(device)
    b0 = (torch.randn((n_heads,), generator=gen, dtype=dtype) * 0.5).to(device)
    return q_blk, k_blk, v_blk, mu_m, v_bar_m, log_k_norm, slot_valid, l_pref, gamma, kappa_attn, b0


def test_flash_vmf_read_parity_exact_fp32() -> None:
    """Parité forward (<1e-6) et tous gradients (<1e-5) vs référence Éq. (2) sur N_c in {1,2,3,5}."""
    diff_indices = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10)
    names = (
        "q_blk",
        "k_blk",
        "v_blk",
        "mu_m",
        "v_bar_m",
        "log_k_norm",
        "l_pref",
        "gamma",
        "kappa_attn",
        "b0",
    )

    for n_c in (1, 2, 3, 5):
        invalid_modes = (False, True) if n_c >= 3 else (False,)
        for all_slots_invalid in invalid_modes:
            tensors_ref = _make_read_tensors(
                bsz=2,
                n_heads=3,
                n_c=n_c,
                c_sz=16,
                n_slots=16,
                d_s=16,
                dtype=torch.float32,
                device=torch.device("cpu"),
                seed=100 + n_c + (50 if all_slots_invalid else 0),
                all_slots_invalid=all_slots_invalid,
            )
            ref_in = [
                t.clone().detach().requires_grad_(idx in diff_indices)
                for idx, t in enumerate(tensors_ref)
            ]
            fl_in = [
                t.clone().detach().requires_grad_(idx in diff_indices)
                for idx, t in enumerate(tensors_ref)
            ]

            y_ref = _reference_eq2_autograd(*ref_in)
            y_fl = flash_vmf_monoid_read(*fl_in, use_triton=False, use_bf16_dot=False)

            fwd_err = float((y_fl - y_ref).abs().max().item())
            assert fwd_err < 1e-6, f"Erreur forward N_c={n_c}: {fwd_err:.3e}"

            gen_w = torch.Generator(device="cpu").manual_seed(777 + n_c)
            grad_out = torch.randn(y_ref.shape, generator=gen_w, dtype=torch.float32) / math.sqrt(
                float(y_ref.numel())
            )
            _backward((y_ref * grad_out).sum())
            _backward((y_fl * grad_out).sum())

            for name, idx in zip(names, diff_indices, strict=True):
                _assert_grad_close(
                    name,
                    ref_in[idx].grad,
                    fl_in[idx].grad,
                    atol=1e-5,
                    ctx_label=f"N_c={n_c}, all_invalid={all_slots_invalid}",
                )


def test_flash_vmf_read_parity_vs_spherical_monoid_layer() -> None:
    """Parité bout-en-bout exacte entre `SphericalVMFMonoidLayer.forward_monoid` et Flash-Monoid."""
    bsz, n_heads, d_s, c_sz, n_slots = 2, 2, 16, 16, 16

    for seq_len in (c_sz, 2 * c_sz, 3 * c_sz, 5 * c_sz, 3 * c_sz + 5):
        torch.manual_seed(42 + seq_len)
        n_c = max(1, math.ceil(seq_len / c_sz))
        t_pad = n_c * c_sz
        pad_len = t_pad - seq_len
        layer = SphericalVMFMonoidLayer(
            d_model=n_heads * d_s,
            n_heads=n_heads,
            n_slots=n_slots,
            chunk_size=c_sz,
            n_total_layers=4,
            use_triton=False,
        )

        q0 = F.normalize(torch.randn(bsz, seq_len, n_heads, d_s), dim=-1)
        k0 = F.normalize(torch.randn(bsz, seq_len, n_heads, d_s), dim=-1)
        v0 = F.normalize(torch.randn(bsz, seq_len, n_heads, d_s), dim=-1)
        beta0 = torch.sigmoid(torch.randn(bsz, seq_len, n_heads) - 1.5) * 0.99

        # 1. Chemin référence `SphericalVMFMonoidLayer.forward_monoid`
        q_ref = q0.clone().detach().requires_grad_(True)
        k_ref = k0.clone().detach().requires_grad_(True)
        v_ref = v0.clone().detach().requires_grad_(True)
        b_ref = beta0.clone().detach().requires_grad_(True)
        y_ref, l_bal_ref, _, _ = layer.forward_monoid(q_ref, k_ref, v_ref, b_ref, use_triton=False)

        # 2. Chemin Flash-Monoid (write_prep + monoid_scan + flash_vmf_monoid_read)
        q_fl = q0.clone().detach().requires_grad_(True)
        k_fl = k0.clone().detach().requires_grad_(True)
        v_fl = v0.clone().detach().requires_grad_(True)
        b_fl = beta0.clone().detach().requires_grad_(True)

        gamma, kappa_route, kappa_attn, b0 = layer._effective_scalars(torch.float32)
        dot_route = torch.matmul(
            k_fl.permute(0, 2, 1, 3), layer.phi.transpose(-1, -2).unsqueeze(0)
        ).permute(0, 2, 1, 3)
        w_write = b_fl.unsqueeze(-1) * F.softmax(
            kappa_route[None, None, :, None] * dot_route, dim=-1
        )
        log_a = -gamma[None, None, :, None] + torch.log1p(-w_write)

        if pad_len > 0:
            q_p = F.pad(q_fl, (0, 0, 0, 0, 0, pad_len), value=0.0)
            k_p = F.pad(k_fl, (0, 0, 0, 0, 0, pad_len), value=0.0)
            v_p = F.pad(v_fl, (0, 0, 0, 0, 0, pad_len), value=0.0)
            w_p = F.pad(w_write, (0, 0, 0, 0, 0, pad_len), value=0.0)
            la_p = F.pad(log_a, (0, 0, 0, 0, 0, pad_len), value=0.0)
            ones_z: Tensor | None = F.pad(
                torch.ones((bsz, seq_len, n_heads, 1), dtype=torch.float32),
                (0, 0, 0, 0, 0, pad_len),
                value=0.0,
            )
        else:
            q_p, k_p, v_p, w_p, la_p = q_fl, k_fl, v_fl, w_write, log_a
            ones_z = None

        q_blk = q_p.view(bsz, n_c, c_sz, n_heads, d_s).permute(0, 3, 1, 2, 4).contiguous()
        k_blk = k_p.view(bsz, n_c, c_sz, n_heads, d_s).permute(0, 3, 1, 2, 4).contiguous()
        v_blk = v_p.view(bsz, n_c, c_sz, n_heads, d_s).permute(0, 3, 1, 2, 4).contiguous()
        w_blk = w_p.view(bsz, n_c, c_sz, n_heads, n_slots).permute(0, 3, 1, 2, 4).contiguous()
        la_blk = la_p.view(bsz, n_c, c_sz, n_heads, n_slots).permute(0, 3, 1, 2, 4).contiguous()

        l_pref, a_tot, w_decayed_t = fused_vmf_chunk_write_prep(la_blk, w_blk, use_triton=False)
        kv_blk = torch.cat([k_blk, v_blk], dim=-1)
        b_kv = torch.matmul(w_decayed_t, kv_blk)
        if ones_z is not None:
            z_blk = ones_z.view(bsz, n_c, c_sz, n_heads, 1).permute(0, 3, 1, 2, 4)
            b_z = torch.matmul(w_decayed_t, z_blk)
        else:
            b_z = w_decayed_t.sum(dim=-1, keepdim=True)
        b_state = torch.cat([b_kv, b_z], dim=-1)
        s_scan = monoid_scan(a_tot, b_state, use_triton=False)

        if n_c >= 3:
            s_b2 = s_scan[:, :, :-2]
            k_s = s_b2[..., :d_s]
            v_s = s_b2[..., d_s : 2 * d_s]
            z_s = s_b2[..., 2 * d_s]
            k_norm_sq = (k_s * k_s).sum(dim=-1) + (_EPS_NORM * _EPS_NORM)
            mu_m = k_s / torch.sqrt(k_norm_sq).unsqueeze(-1)
            v_bar_m = v_s / (z_s.unsqueeze(-1) + _EPS_NORM)
            log_k_norm = 0.5 * torch.log(k_norm_sq)
            slot_valid = z_s > _SLOT_Z_THRESH
        else:
            mu_m = torch.empty((bsz, n_heads, 0, n_slots, d_s), dtype=torch.float32)
            v_bar_m = torch.empty((bsz, n_heads, 0, n_slots, d_s), dtype=torch.float32)
            log_k_norm = torch.empty((bsz, n_heads, 0, n_slots), dtype=torch.float32)
            slot_valid = torch.empty((bsz, n_heads, 0, n_slots), dtype=torch.bool)

        y_blk_fl = flash_vmf_monoid_read(
            q_blk,
            k_blk,
            v_blk,
            mu_m,
            v_bar_m,
            log_k_norm,
            slot_valid,
            l_pref,
            gamma,
            kappa_attn,
            b0,
            use_triton=False,
            use_bf16_dot=False,
        )
        y_fl = y_blk_fl.permute(0, 2, 3, 1, 4).reshape(bsz, t_pad, n_heads, d_s)[:, :seq_len]

        fwd_err = float((y_fl - y_ref).abs().max().item())
        assert fwd_err < 1e-6, f"Dérive forward vs forward_monoid (T={seq_len}): {fwd_err:.3e}"
        assert torch.isfinite(l_bal_ref)

        grad_out = torch.randn_like(y_ref) / math.sqrt(float(y_ref.numel()))
        layer.zero_grad()
        _backward((y_ref * grad_out).sum())
        ref_grads = (
            q_ref.grad,
            k_ref.grad,
            v_ref.grad,
            b_ref.grad,
            layer.raw_gamma.grad.clone() if layer.raw_gamma.grad is not None else None,
            layer.raw_kappa_attn.grad.clone() if layer.raw_kappa_attn.grad is not None else None,
            layer.b0.grad.clone() if layer.b0.grad is not None else None,
        )

        layer.zero_grad()
        _backward((y_fl * grad_out).sum())
        fl_grads = (
            q_fl.grad,
            k_fl.grad,
            v_fl.grad,
            b_fl.grad,
            layer.raw_gamma.grad,
            layer.raw_kappa_attn.grad,
            layer.b0.grad,
        )

        for gname, g_r, g_f in zip(
            ("q", "k", "v", "beta", "raw_gamma", "raw_kappa_attn", "b0"),
            ref_grads,
            fl_grads,
            strict=True,
        ):
            _assert_grad_close(gname, g_r, g_f, atol=1e-5, ctx_label=f"forward_monoid T={seq_len}")


def test_flash_vmf_read_gradcheck_fp64() -> None:
    """`torch.autograd.gradcheck` strict en FP64 sur toutes les 10 entrées différentiables."""
    q, k, v, mu_m, v_bar_m, log_k_norm, slot_valid, l_pref, gamma, kappa_attn, b0 = (
        _make_read_tensors(
            bsz=1,
            n_heads=2,
            n_c=4,
            c_sz=3,
            n_slots=3,
            d_s=4,
            dtype=torch.float64,
            device=torch.device("cpu"),
            seed=2026,
        )
    )
    inputs = (
        q.requires_grad_(True),
        k.requires_grad_(True),
        v.requires_grad_(True),
        mu_m.requires_grad_(True),
        v_bar_m.requires_grad_(True),
        log_k_norm.requires_grad_(True),
        l_pref.requires_grad_(True),
        gamma.requires_grad_(True),
        kappa_attn.requires_grad_(True),
        b0.requires_grad_(True),
    )

    def _fn(
        q_i: Tensor,
        k_i: Tensor,
        v_i: Tensor,
        mu_i: Tensor,
        vb_i: Tensor,
        lkn_i: Tensor,
        lp_i: Tensor,
        g_i: Tensor,
        ka_i: Tensor,
        b0_i: Tensor,
    ) -> Tensor:
        return flash_vmf_monoid_read(
            q_i,
            k_i,
            v_i,
            mu_i,
            vb_i,
            lkn_i,
            slot_valid,
            lp_i,
            g_i,
            ka_i,
            b0_i,
            use_triton=False,
            use_bf16_dot=False,
        )

    assert torch.autograd.gradcheck(_fn, inputs, eps=1e-6, atol=1e-5, rtol=1e-4)


def test_fused_chunk_write_prep_parity_and_gradcheck_fp64() -> None:
    """Parité exacte et `gradcheck` FP64 pour `fused_vmf_chunk_write_prep`."""
    gen = torch.Generator(device="cpu").manual_seed(99)
    la_64 = (-torch.rand((1, 2, 3, 5, 4), generator=gen, dtype=torch.float64) * 0.4).requires_grad_(
        True
    )
    w_64 = (torch.rand((1, 2, 3, 5, 4), generator=gen, dtype=torch.float64) * 0.3).requires_grad_(
        True
    )

    def _prep_fn(la_i: Tensor, w_i: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return fused_vmf_chunk_write_prep(la_i, w_i, use_triton=False)

    assert torch.autograd.gradcheck(_prep_fn, (la_64, w_64), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Cas C=1 également
    la_c1 = (-torch.rand((1, 2, 2, 1, 4), generator=gen, dtype=torch.float64)).requires_grad_(True)
    w_c1 = torch.rand((1, 2, 2, 1, 4), generator=gen, dtype=torch.float64).requires_grad_(True)
    assert torch.autograd.gradcheck(_prep_fn, (la_c1, w_c1), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_flash_vmf_read_production_shape_64_cpu_smoke() -> None:
    """Vérifie le wrapper complet à taille cible production `C = M = D = 64` sans erreur."""
    tensors = _make_read_tensors(
        bsz=1,
        n_heads=2,
        n_c=4,
        c_sz=64,
        n_slots=64,
        d_s=64,
        dtype=torch.float32,
        device=torch.device("cpu"),
        seed=6464,
    )
    q, k, v, mu_m, v_bar_m, log_k_norm, slot_valid, l_pref, gamma, kappa_attn, b0 = tensors
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    l_pref.requires_grad_(True)
    gamma.requires_grad_(True)
    kappa_attn.requires_grad_(True)
    b0.requires_grad_(True)

    y = flash_vmf_monoid_read(
        q, k, v, mu_m, v_bar_m, log_k_norm, slot_valid, l_pref, gamma, kappa_attn, b0
    )
    assert y.shape == (1, 2, 4, 64, 64)
    assert torch.isfinite(y).all()
    _backward(y.pow(2).mean())
    for t in (q, k, v, l_pref, gamma, kappa_attn, b0):
        assert t.grad is not None and torch.isfinite(t.grad).all()


def test_triton_kernels_structural_and_zero_atomic_audit() -> None:
    """Audit AST des noyaux Triton : présence, décorateurs, `tl.int64`, zéro `atomic_add`."""
    source = _KERNEL_MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_KERNEL_MODULE_PATH))

    # Interdiction absolue de tout appel ou référence AST à atomic_add dans le code exécutable
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr != "atomic_add", "Appel interdit à atomic_add détecté"
        elif isinstance(node, ast.Name):
            assert node.id != "atomic_add", "Symbole interdit atomic_add détecté"

    expected_kernels = {
        "_flash_vmf_read_fwd_kernel": {"C", "M", "D", "USE_BF16_DOT"},
        "_flash_vmf_read_bwd_dq_dslot_kernel": {"C", "M", "D", "USE_BF16_DOT"},
        "_flash_vmf_read_bwd_dkv_kernel": {"C", "D", "USE_BF16_DOT"},
        "_fused_vmf_write_prep_fwd_kernel": {"C", "M", "C_PAD", "M_PAD"},
        "_fused_vmf_write_prep_bwd_kernel": {"C", "M", "C_PAD", "M_PAD"},
    }

    found: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in expected_kernels:
            found[node.name] = node

    assert set(found.keys()) == set(expected_kernels.keys())

    for kname, required_constexpr in expected_kernels.items():
        fn = found[kname]
        has_triton_jit = any(
            isinstance(dec, ast.Attribute)
            and dec.attr == "jit"
            and isinstance(dec.value, ast.Name)
            and dec.value.id == "triton"
            for dec in fn.decorator_list
        )
        assert has_triton_jit, f"{kname} doit être décoré par @triton.jit"

        constexpr_args = {
            arg.arg
            for arg in fn.args.args
            if isinstance(arg.annotation, ast.Attribute)
            and arg.annotation.attr == "constexpr"
            and isinstance(arg.annotation.value, ast.Name)
            and arg.annotation.value.id == "tl"
        }
        assert required_constexpr.issubset(constexpr_args), (
            f"{kname} manque les tl.constexpr {required_constexpr - constexpr_args}"
        )

        fn_src = ast.get_source_segment(source, fn)
        assert fn_src is not None
        assert "tl.int64" in fn_src, f"{kname} doit utiliser tl.int64 pour l'adressage"


def test_cuda_triton_vs_pytorch_parity_when_available() -> None:
    """Parité CUDA Triton FP32 strict + BF16 TC + `write_prep` si CUDA & Triton disponibles."""
    if not (TRITON_AVAILABLE and torch.cuda.is_available()):
        pytest.skip("CUDA/Triton indisponibles")

    dev = torch.device("cuda")
    diff_indices = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10)
    names = (
        "q_blk",
        "k_blk",
        "v_blk",
        "mu_m",
        "v_bar_m",
        "log_k_norm",
        "l_pref",
        "gamma",
        "kappa_attn",
        "b0",
    )

    # 1. Parité FP32 stricte (`use_bf16_dot=False`) sur C=M=D in {16, 32, 64}, N_c in {1, 2, 3, 5}
    for dim in (16, 32, 64):
        for n_c in (1, 2, 3, 5):
            tensors = _make_read_tensors(
                bsz=2,
                n_heads=4,
                n_c=n_c,
                c_sz=dim,
                n_slots=dim,
                d_s=dim,
                dtype=torch.float32,
                device=dev,
                seed=500 + n_c * 17 + dim,
            )
            ref_in = [
                t.clone().detach().requires_grad_(idx in diff_indices)
                for idx, t in enumerate(tensors)
            ]
            tri_in = [
                t.clone().detach().requires_grad_(idx in diff_indices)
                for idx, t in enumerate(tensors)
            ]

            y_ref = _reference_eq2_autograd(*ref_in)
            y_tri = flash_vmf_monoid_read(*tri_in, use_triton=True, use_bf16_dot=False)
            assert float((y_tri - y_ref).abs().max().item()) < 1e-4

            grad_out = torch.randn_like(y_ref) / math.sqrt(float(y_ref.numel()))
            _backward((y_ref * grad_out).sum())
            _backward((y_tri * grad_out).sum())

            for name, idx in zip(names, diff_indices, strict=True):
                _assert_grad_close(
                    name,
                    ref_in[idx].grad,
                    tri_in[idx].grad,
                    atol=1e-4,
                    ctx_label=f"CUDA FP32 dim={dim} N_c={n_c}",
                )

    # 1b. Cas `all_slots_invalid=True` et formes asymétriques (`C=32, M=64, D=64`)
    for c_sz, n_slots, d_s, all_invalid, seed_c in (
        (64, 64, 64, True, 7101),
        (32, 64, 64, False, 7102),
    ):
        tensors_ex = _make_read_tensors(
            bsz=2,
            n_heads=4,
            n_c=4,
            c_sz=c_sz,
            n_slots=n_slots,
            d_s=d_s,
            dtype=torch.float32,
            device=dev,
            seed=seed_c,
            all_slots_invalid=all_invalid,
        )
        ref_ex = [
            t.clone().detach().requires_grad_(idx in diff_indices)
            for idx, t in enumerate(tensors_ex)
        ]
        tri_ex = [
            t.clone().detach().requires_grad_(idx in diff_indices)
            for idx, t in enumerate(tensors_ex)
        ]
        y_ref_ex = _reference_eq2_autograd(*ref_ex)
        y_tri_ex = flash_vmf_monoid_read(*tri_ex, use_triton=True, use_bf16_dot=False)
        assert float((y_tri_ex - y_ref_ex).abs().max().item()) < 1e-4

        grad_out_ex = torch.randn_like(y_ref_ex) / math.sqrt(float(y_ref_ex.numel()))
        _backward((y_ref_ex * grad_out_ex).sum())
        _backward((y_tri_ex * grad_out_ex).sum())
        for name, idx in zip(names, diff_indices, strict=True):
            _assert_grad_close(
                name,
                ref_ex[idx].grad,
                tri_ex[idx].grad,
                atol=1e-4,
                ctx_label=f"CUDA FP32 C={c_sz} M={n_slots} D={d_s} all_invalid={all_invalid}",
            )

    # 2. Parité BF16 Tensor Core à taille cible production `C=M=D=64` (entrées FP32 & BF16)
    for in_dtype in (torch.float32, torch.bfloat16):
        tensors_64 = _make_read_tensors(
            bsz=2,
            n_heads=4,
            n_c=4,
            c_sz=64,
            n_slots=64,
            d_s=64,
            dtype=in_dtype,
            device=dev,
            seed=9001 if in_dtype == torch.float32 else 9002,
        )
        ref_bf = [
            t.clone().detach().requires_grad_(idx in diff_indices)
            for idx, t in enumerate(tensors_64)
        ]
        tri_bf = [
            t.clone().detach().requires_grad_(idx in diff_indices)
            for idx, t in enumerate(tensors_64)
        ]

        y_ref_bf = flash_vmf_monoid_read(*ref_bf, use_triton=False, use_bf16_dot=True)
        y_tri_bf = flash_vmf_monoid_read(*tri_bf, use_triton=True, use_bf16_dot=True)
        assert y_tri_bf.dtype == in_dtype
        fwd_tol = 2e-3 if in_dtype == torch.float32 else 1e-2
        bwd_tol = 5e-3 if in_dtype == torch.float32 else 2e-2
        assert float((y_tri_bf.float() - y_ref_bf.float()).abs().max().item()) < fwd_tol

        grad_out_bf = (
            torch.randn(y_ref_bf.shape, device=dev, dtype=torch.float32)
            / math.sqrt(float(y_ref_bf.numel()))
        ).to(in_dtype)
        _backward((y_ref_bf * grad_out_bf).sum())
        _backward((y_tri_bf * grad_out_bf).sum())
        for name, idx in zip(names, diff_indices, strict=True):
            g_ref_i = ref_bf[idx].grad
            g_tri_i = tri_bf[idx].grad
            _assert_grad_close(
                name,
                g_ref_i.float() if g_ref_i is not None else None,
                g_tri_i.float() if g_tri_i is not None else None,
                atol=bwd_tol,
                ctx_label=f"CUDA BF16 dim=64 in_dtype={in_dtype}",
            )

    # 3. Parité `fused_vmf_chunk_write_prep` CUDA Triton vs PyTorch (`C=17,M=63`, `32,64`, `64,64`)
    for c_p, m_p in ((17, 63), (32, 64), (64, 64)):
        la0 = -torch.rand((2, 4, 5, c_p, m_p), device=dev, dtype=torch.float32) * 0.2
        w0 = torch.rand((2, 4, 5, c_p, m_p), device=dev, dtype=torch.float32) * 0.2
        la_r, w_r = la0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        la_t, w_t = la0.clone().requires_grad_(True), w0.clone().requires_grad_(True)

        lp_r, at_r, wd_r = fused_vmf_chunk_write_prep(la_r, w_r, use_triton=False)
        lp_t, at_t, wd_t = fused_vmf_chunk_write_prep(la_t, w_t, use_triton=True)
        assert float((lp_t - lp_r).abs().max().item()) < 1e-5
        assert float((at_t - at_r).abs().max().item()) < 1e-5
        assert float((wd_t - wd_r).abs().max().item()) < 1e-5

        g_lp = torch.randn_like(lp_r) / math.sqrt(float(lp_r.numel()))
        g_at = torch.randn_like(at_r) / math.sqrt(float(at_r.numel()))
        g_wd = torch.randn_like(wd_r) / math.sqrt(float(wd_r.numel()))
        _backward((lp_r * g_lp).sum() + (at_r * g_at).sum() + (wd_r * g_wd).sum())
        _backward((lp_t * g_lp).sum() + (at_t * g_at).sum() + (wd_t * g_wd).sum())
        _assert_grad_close(
            "la_blk", la_r.grad, la_t.grad, atol=1e-4, ctx_label=f"CUDA write_prep C={c_p} M={m_p}"
        )
        _assert_grad_close(
            "w_blk", w_r.grad, w_t.grad, atol=1e-4, ctx_label=f"CUDA write_prep C={c_p} M={m_p}"
        )
