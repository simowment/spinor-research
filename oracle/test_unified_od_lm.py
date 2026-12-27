"""Tests `N0` déterministes pour `UnifiedODLM` (`Gnomonic-Klein`) et `ModdedNanoGPTCore`."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from oracle.lie_hyperbolic_cayley import cayley_su2_step
from oracle.sl2c_spinor import BoundsMuonAdamW
from oracle.unified_od_lm import (
    ALL_DUEL_ARMS,
    DUEL_ARMS,
    ModdedNanoGPTConfig,
    ModdedNanoGPTCore,
    UnifiedODConfig,
    UnifiedODLM,
    build_duel_arm,
    gnomonic_klein_step,
    normalize_spheres,
    probe_so_angle_stats,
)
from torch import Tensor, nn


@pytest.mark.parametrize("d_s", [4, 16, 64])
@pytest.mark.parametrize(
    ("dtype", "tol"), [(torch.float32, 1e-6), (torch.float64, 1e-14), (torch.bfloat16, 0.006)]
)
def test_gnomonic_klein_norm_drift_k32(d_s: int, dtype: torch.dtype, tol: float) -> None:
    """Norme `== 1.0` exacte sur `K=32` pas et `out.dtype == v.dtype` pour `d_s ∈ {4,16,64}`."""
    gen = torch.Generator().manual_seed(d_s)
    x = normalize_spheres(torch.randn(4, 128, generator=gen), 128 // d_s, d_s).to(dtype)
    for step in range(32):
        scale = 1e4 if step % 8 == 0 else 1.2
        v = torch.randn_like(x, dtype=torch.float32).to(dtype) * scale
        out = gnomonic_klein_step(v, x, 0.5)
        assert out.dtype == v.dtype
        x = out
    ref = x if dtype == torch.float64 else x.float()
    err = float((ref.norm(dim=-1) - 1.0).abs().max().item())
    assert err < tol, f"Dérive norme d_s={d_s} dtype={dtype}: {err}"


def test_gnomonic_klein_matches_cayley_su2_at_d4() -> None:
    """Identité exacte entre `gnomonic_klein_step` et `cayley_su2_step` à `d_s=4` (`<1e-6`)."""
    gen = torch.Generator().manual_seed(7)
    x = F.normalize(torch.randn(8, 16, 4, generator=gen), dim=-1)
    v = torch.randn(8, 16, 4, generator=gen) * 2.0
    for dt in (0.25, 0.5, 1.0):
        diff = (gnomonic_klein_step(v, x, dt) - cayley_su2_step(v, x, dt)).abs().max().item()
        assert float(diff) < 1e-6, f"Écart à cayley_su2_step (dt={dt}): {diff}"


@pytest.mark.parametrize("d_s", [4, 16, 64])
def test_gnomonic_klein_tangent_hemisphere_and_bf16_autocast(d_s: int) -> None:
    """Dérivée tangente `dt_s * v_perp` (`<1e-9`), `<out, x> > 0` à `||v||=1e6`, autocast BF16."""
    gen = torch.Generator().manual_seed(100 + d_s)
    x = F.normalize(torch.randn(4, 8, d_s, generator=gen, dtype=torch.float64), dim=-1)
    v = F.normalize(torch.randn(4, 8, d_s, generator=gen, dtype=torch.float64), dim=-1)
    v_perp = v - (v * x).sum(dim=-1, keepdim=True) * x
    scale = 1.0 / math.sqrt(float(d_s) / 4.0)
    eps = 1e-6
    deriv = (gnomonic_klein_step(v, x, eps) - gnomonic_klein_step(v, x, -eps)) / (2.0 * eps)
    assert float((deriv - scale * v_perp).abs().max().item()) < 1e-9
    v_huge = F.normalize(v_perp, dim=-1) * 1e6
    out_huge = gnomonic_klein_step(v_huge, x, 1.0)
    cos_ang = (out_huge * x).sum(dim=-1)
    assert bool((cos_ang > 0.0).all().item())
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf = gnomonic_klein_step(v.bfloat16(), x.bfloat16(), 0.25)
    assert out_bf.dtype == torch.bfloat16 and torch.isfinite(out_bf).all()


def test_gnomonic_klein_no_dynamo_graph_break() -> None:
    """`gnomonic_klein_step` trace dans un seul graphe Dynamo (`fullgraph=True`)."""
    x = F.normalize(torch.randn(4, 4, 16), dim=-1)
    out = torch.compile(gnomonic_klein_step, fullgraph=True)(torch.randn(4, 4, 16), x, 0.25)
    assert torch.isfinite(out).all()
    assert float((out.norm(dim=-1) - 1.0).abs().max().item()) < 1e-6


def test_unified_od_echo_norm_parity_and_grads() -> None:
    """`p_self < 0.01`, zéro `RMSNorm` résiduelle, `forward == step_decode`, grads finis."""
    torch.manual_seed(7)
    m_echo = UnifiedODLM(
        UnifiedODConfig(8192, 512, 1, 1, 8, 1024, 64, use_triton=False, tie_weights=False)
    )
    assert m_echo.head.weight is not m_echo.emb.weight
    ids = torch.arange(0, 64).unsqueeze(0)
    with torch.no_grad():
        h0 = m_echo._readout(m_echo._init_state(m_echo.emb(ids)), (1, 64))
        p_s = float(
            F.softmax(m_echo.head(h0)[0].float(), -1).gather(1, ids[0].unsqueeze(-1)).mean()
        )
    assert p_s < 0.01, f"Auto-écho trop élevé: {p_s:.5f}"

    cfg = UnifiedODConfig(
        64, 128, 2, 2, 2, 256, 64, chunk_size=8, use_triton=False, use_x0_skip=True
    )
    model = UnifiedODLM(cfg)
    assert cfg.eff_dt == pytest.approx(0.35355339059)
    rms_names = [n for n, m in model.named_modules() if isinstance(m, nn.RMSNorm)]
    assert rms_names and all(n.endswith(".wy.y_norm") for n in rms_names)

    toks = torch.randint(0, 64, (2, 16))
    model.eval()
    with torch.no_grad():
        lg_fwd, _, drift = model.forward_logits_hidden_drift(toks)
        st = model.init_decode_states(2, toks.device, torch.float32)
        outs = []
        for t in range(16):
            lg_t, _, st = model.step_decode(toks[:, t], st)
            outs.append(lg_t)
    assert drift < 1e-5 and float((lg_fwd - torch.stack(outs, 1)).abs().max().item()) < 1e-5

    model.train()
    loss = F.cross_entropy(model(toks[:, :-1]).reshape(-1, 64), toks[:, 1:].reshape(-1))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert max(float(p.grad.abs().max()) for p in model.parameters() if p.grad is not None) > 0.0


def test_modded_nanogpt_causality_kv_grads_and_routing() -> None:
    """Causalité stricte, parité `forward == prefill_kv/step_decode`, routage `BoundsMuonAdamW`."""
    torch.manual_seed(11)
    model = ModdedNanoGPTCore(ModdedNanoGPTConfig(64, 64, 2, 4, 128))
    assert model.head.weight is not model.emb.weight
    ids_a = torch.randint(0, 64, (2, 16))
    ids_b = ids_a.clone()
    ids_b[:, 9:] = (ids_b[:, 9:] + 17) % 64
    model.eval()
    with torch.no_grad():
        lg_a = model(ids_a)
        assert float((lg_a[:, :9] - model(ids_b)[:, :9]).abs().max().item()) == 0.0
        kv = model.init_decode_states(2, ids_a.device, torch.float32)
        outs = []
        for t in range(16):
            lg_t, _, kv = model.step_decode(ids_a[:, t], kv)
            outs.append(lg_t)
        assert float((lg_a - torch.stack(outs, 1)).abs().max().item()) < 1e-5

    opt = BoundsMuonAdamW(model, lr_muon=0.02, lr_adam=3e-3)
    for k in ("emb.weight", "head.weight", "value_embed.weight"):
        assert opt.param_routing[k] == "adam_decay"
    for k in ("w_q", "w_k", "w_v", "w_o", "c_fc", "c_proj"):
        assert opt.param_routing[f"blocks.0.{k}.weight"] == "muon"
    for k in ("lam_r", "lam_0", "ve_gate"):
        assert opt.param_routing[f"blocks.0.{k}"] == "adam_nodecay"

    # Vérifie que `prefill_kv` garde bien le cache KV en `bfloat16` sous autocast.
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        kv_bf = model.init_decode_states(1, ids_a.device, torch.bfloat16)
        _, _, kv_out = model.prefill_kv(ids_a[:1, :8], kv_bf)
        assert kv_out[0][0].dtype == torch.bfloat16 and kv_out[0][1].dtype == torch.bfloat16

    model.train()
    for _ in range(2):
        opt.zero_grad()
        loss = F.cross_entropy(model(ids_a[:, :-1]).reshape(-1, 64), ids_a[:, 1:].reshape(-1))
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step()
    assert all(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in model.parameters())


def test_duel_arms_param_parity_512() -> None:
    """Parité `±1 %` de paramètres entre `A0`, `A1`, `A2` à `D=512, V=8192` (`tie_weights=False`)."""
    counts = {
        arm: build_duel_arm(arm, vocab_size=8192, d_model=512, n_heads=8, use_triton=False).num_parameters()
        for arm in DUEL_ARMS
    }  # fmt: skip
    ref = counts["A2_unified_gk_8l"]
    for arm in ("A0_modded_gpt_sota", "A1_w1_klein_euler"):
        assert abs(counts[arm] - ref) / ref < 0.01, f"Écart iso-params {arm}: {counts}"
    assert counts["A3_unified_gk_4lx2"] < 0.70 * ref


@pytest.mark.parametrize("arm", ["A4_parallel_gk_8l", "A5_parallel_gk_4lx2"])
def test_parallel_gk_invariants_parity_routing_and_compile(arm: str) -> None:
    """Invariants `N0` pour `A4`/`A5` : `dt`, `0` `RMSNorm` flux, parité, routage, Dynamo, BF16."""
    torch.manual_seed(23)
    m = build_duel_arm(arm, vocab_size=64, d_model=128, n_heads=4, d_ff=256, chunk_size=8, use_triton=False)  # fmt: skip
    assert isinstance(m, UnifiedODLM)
    assert m.cfg.parallel_block and m.cfg.mlp_type == "relu2" and m.cfg.use_x0_skip
    assert m.cfg.eff_dt == pytest.approx(1.0 / (2.0 * math.sqrt(8.0)))
    assert m.head.weight is not m.emb.weight
    assert all(blk.gamma_in2 is None and blk.gamma_in1 is not None for blk in m.blocks)
    rms_names = [n for n, mod in m.named_modules() if isinstance(mod, nn.RMSNorm)]
    assert rms_names and all(n.endswith(".wy.y_norm") for n in rms_names)

    ids = torch.arange(0, 64).unsqueeze(0)
    with torch.no_grad():
        h0 = m._readout(m._init_state(m.emb(ids)), (1, 64))
        p_s = float(F.softmax(m.head(h0)[0].float(), -1).gather(1, ids[0].unsqueeze(-1)).mean())
    assert p_s < 0.05, f"Auto-écho {arm} trop élevé: {p_s:.5f}"

    toks = torch.randint(0, 64, (2, 16))
    m.eval()
    with torch.no_grad():
        lg_fwd, _, drift = m.forward_logits_hidden_drift(toks)
        st = m.init_decode_states(2, toks.device, torch.float32)
        outs = []
        for t in range(16):
            lg_t, _, st = m.step_decode(toks[:, t], st)
            outs.append(lg_t)
        stats = probe_so_angle_stats(m, toks)
    assert drift < 1e-5 and float((lg_fwd - torch.stack(outs, 1)).abs().max().item()) < 1e-5
    assert stats["p99_dt_omega"] >= 0.0 and math.isfinite(stats["mean_v_norm"])

    # Zéro graph break Dynamo sur le pas parallèle + préservation BF16 autocast.
    def _blk_step(x_in: Tensor, st_in: Tensor, x0_in: Tensor) -> Tensor:
        blk = m.blocks[0]
        v_tot = blk.wy.w_o(x_in) + blk._ffn(x_in)
        return blk._step(v_tot, st_in, m.cfg.eff_dt, x0_in, x0_scale=blk.scale_rms)

    x_d = torch.randn(2, 8, 128)
    st_d = normalize_spheres(torch.randn(2, 8, 128), 2, 64)
    out_dyn = torch.compile(_blk_step, fullgraph=True)(x_d, st_d, st_d)
    assert torch.isfinite(out_dyn).all()
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        lg_bf = m(toks)
    assert lg_bf.dtype == torch.bfloat16 and torch.isfinite(lg_bf).all()

    opt = BoundsMuonAdamW(m, lr_muon=0.02, lr_adam=3e-3)
    assert opt.param_routing["gamma_f"] == "adam_nodecay"
    for idx in range(m.cfg.n_layers):
        assert opt.param_routing[f"blocks.{idx}.c_fc.weight"] == "muon"
        assert opt.param_routing[f"blocks.{idx}.c_proj.linear.weight"] == "muon"
        assert opt.param_routing[f"blocks.{idx}.wy.w_o.linear.weight"] == "muon"
        assert opt.param_routing[f"blocks.{idx}.lam_0"] == "adam_nodecay"
        assert opt.param_routing[f"blocks.{idx}.gamma_in1"] == "adam_nodecay"

    m.train()
    opt.zero_grad()
    loss = F.cross_entropy(m(toks[:, :-1]).reshape(-1, 64), toks[:, 1:].reshape(-1))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    # Sur S^{d_s-1}, à la couche 0 non bouclée (st == x0), P_{x0}(x0) == 0 exactement.
    zero_grads = [
        n
        for n, p in m.named_parameters()
        if p.grad is not None and float(p.grad.abs().max()) == 0.0
    ]
    allowed_zero = {"blocks.0.lam_0"} if m.cfg.k_train == 1 else set()
    assert set(zero_grads).issubset(allowed_zero), (
        f"Gradients nuls inattendus ({arm}): {zero_grads}"
    )


def test_parallel_duel_arms_param_parity_512() -> None:
    """Parité `±0.5 %` de params `A4 == A0 == A2` à `D=512, V=8192` + `p_self < 0.01`."""
    counts = {
        arm: build_duel_arm(arm, vocab_size=8192, d_model=512, n_heads=8, use_triton=False).num_parameters()
        for arm in ALL_DUEL_ARMS
    }  # fmt: skip
    ref_a2, ref_a0 = counts["A2_unified_gk_8l"], counts["A0_modded_gpt_sota"]
    assert abs(counts["A4_parallel_gk_8l"] - ref_a2) / ref_a2 < 0.005, counts
    assert abs(counts["A4_parallel_gk_8l"] - ref_a0) / ref_a0 < 0.005, counts
    assert counts["A5_parallel_gk_4lx2"] < 0.70 * ref_a2

    torch.manual_seed(7)
    m_a4 = build_duel_arm("A4_parallel_gk_8l", vocab_size=8192, d_model=512, n_heads=8, use_triton=False)  # fmt: skip
    assert isinstance(m_a4, UnifiedODLM) and m_a4.cfg.d_ff == 2016
    ids = torch.arange(0, 64).unsqueeze(0)
    with torch.no_grad():
        h0 = m_a4._readout(m_a4._init_state(m_a4.emb(ids)), (1, 64))
        p_s = float(F.softmax(m_a4.head(h0)[0].float(), -1).gather(1, ids[0].unsqueeze(-1)).mean())
    assert p_s < 0.01, f"Auto-écho A4 à D=512 trop élevé: {p_s:.5f}"
