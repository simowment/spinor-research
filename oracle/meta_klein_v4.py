"""Cœur souverain `Meta-Klein-GDN v4.1` (Spherical vMF-Monoid Renormalization Flow).

Implémente la spécification normative `reviews/chantier1_v4_neon_audit.md` (§5) :
  - Variété produit compacte `(S^{d_s-1})^H`, `r = 2` (RG dyadique), `M = C = d_s = 64`
    (zéro `RMSNorm`, zéro `LayerNorm`, zéro `RoPE`, zéro cache KV `O(T)`).
  - Prototypes sphériques `Phi_h [H, M, d_s]` gelés en Simplexe Régulier (ETF) centré,
    températures découplées `kappa_route != kappa_attn`, porte bornée `beta <= 1 - 1e-4`
    (`b_beta = -3.0`), spectre multi-échelles `gamma_h in [2e-4, 0.5]`, vitesse tangente
    causale courte `dx_t = Pi_{T_{x_t}}(x_t - x_{t-1})` injectée dans `q_t, k_t`.
  - Monoïde associatif `(K_m, V_m, Z_m)` et scan inter-blocs `MonoidScanFn` à `O(1)` VRAM
    (noyau Triton séquentiel en registres sur CUDA, backward analytique exact ne sauvegardant
    que `(A_tot, S)`), cumulatif inversé exclusif exact pour `l_suff`.
  - Lecture Éq. (2) sans couture en FP32 (zéro copie `K_win`, deux GEMM locaux séparés +
    hypothèse nulle bayésienne `b_0` garantissant `Kraft = 1`).
  - RG dyadique asymétrique par tête (`W_diff`), `Macro` (`r_steps in {1, 2}`, `JEPA-InfoNCE`
    sphérique), remontée causale serrée `k_src(t) = (t - 1) // 2` conditionnée par parité
    `t % 2`, cross-lecture causale `Dec -> slots Macro`, compatibilité `ExactSAM`
    (`decoupled_omega_loss` + `Fixed-Share`) et mode récurrent `O(1)` exact `step_decode`.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from oracle.exact_copy_sam import decoupled_omega_loss, exact_sam_batch_q
from oracle.vmf_monoid_flash_triton import flash_vmf_monoid_read, fused_vmf_chunk_write_prep
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False

_EPS_NORM = 1e-5
_EPS_BETA = 1e-4
_SLOT_Z_THRESH = 1e-5
_NEG_INF = -math.inf


# ============================================================================
# 1. Primitives géométriques sur `(S^{d_s-1})^H` & Simplexe Régulier ETF
# ============================================================================
def _work_dtype(t: Tensor) -> torch.dtype:
    """Préserve `float64` pour `gradcheck` et force `float32` sous BF16/FP16/FP32."""
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def _use_bf16_tc(t: Tensor, wd: torch.dtype) -> bool:
    """Active les Tensor Cores BF16 sur les GEMM de vecteurs unitaires sous autocast CUDA."""
    return bool(t.is_cuda and wd == torch.float32 and torch.is_autocast_enabled("cuda"))


def _tc_matmul(a: Tensor, b: Tensor, use_bf16: bool) -> Tensor:
    """Produit matriciel accéléré sur Tensor Cores BF16 (retourne FP32) si actif."""
    if use_bf16:
        return torch.matmul(a.to(torch.bfloat16), b.to(torch.bfloat16)).float()
    return torch.matmul(a, b)


def _inv_softplus(y: Tensor) -> Tensor:
    """Inverse exact de `softplus` sur `y > 0` pour initialiser les paramètres positifs."""
    y_c = y.clamp_min(1e-6)
    return torch.where(y_c > 20.0, y_c, torch.log(torch.expm1(y_c)))


def normalize_spheres(x: Tensor, n_heads: int, d_sphere: int) -> Tensor:
    """Projette `x [..., n_heads * d_sphere]` sur `(S^{d_sphere-1})^H`."""
    wd = _work_dtype(x)
    shaped = x.to(wd).reshape(*x.shape[:-1], n_heads, d_sphere)
    return F.normalize(shaped, p=2.0, dim=-1, eps=1e-12).to(x.dtype)


def retract_gnomonic(x: Tensor, v: Tensor) -> Tensor:
    """Rétraction gnomonique par tête sur `S^{d_s-1}` : `(x + v_perp) / sqrt(1 + ||v_perp||^2)`."""
    wd = _work_dtype(x)
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.to(wd)
        vf = v.to(wd)
        v_perp = vf - (vf * xf).sum(dim=-1, keepdim=True) * xf
        denom = torch.sqrt(1.0 + (v_perp * v_perp).sum(dim=-1, keepdim=True)).clamp_min(1.0)
        out = F.normalize((xf + v_perp) / denom, p=2.0, dim=-1, eps=1e-12)
    return out.to(x.dtype)


def max_sphere_norm_drift(state: Tensor) -> float:
    """Dérive maximale `| ||state_h||_2 - 1 |` sur l'ensemble des sphères `S^{d_s-1}`."""
    return float((state.detach().float().norm(p=2.0, dim=-1) - 1.0).abs().max().item())


def build_etf_prototypes(
    n_heads: int,
    n_slots: int,
    d_sphere: int,
    *,
    seed: int = 42,
) -> Tensor:
    """Construit `Phi [H, M, d_s]` en Simplexe Régulier (ETF) centré et tourné par `Q_h in O(d_s)`.

    Garantit `||sum_m phi_{h,m}|| < 1e-12`, `||phi_{h,m}|| = 1` et
    `<phi_{h,i}, phi_{h,j}> = -1 / (M - 1)` exact lorsque `2 <= M <= d_s + 1`.
    """
    if n_heads < 1 or n_slots < 2 or d_sphere < 2:
        raise ValueError(f"Dimensions ETF invalides : H={n_heads}, M={n_slots}, d_s={d_sphere}")

    if n_slots <= d_sphere + 1:
        # Matrice de Helmert [M, M - 1] : base orthonormée de l'hyperplan sum_m x_m = 0
        helmert = torch.zeros((n_slots, n_slots - 1), dtype=torch.float64)
        for j in range(n_slots - 1):
            k = float(j + 1)
            scale = 1.0 / math.sqrt(k * (k + 1.0))
            helmert[: j + 1, j] = scale
            helmert[j + 1, j] = -k * scale
        eye_m = torch.eye(n_slots, dtype=torch.float64)
        centered = eye_m - (1.0 / float(n_slots))
        simplex_m = math.sqrt(float(n_slots) / float(n_slots - 1)) * centered
        s_base = simplex_m @ helmert  # [M, M - 1]
        s_pad = torch.zeros((n_slots, d_sphere), dtype=torch.float64)
        s_pad[:, : n_slots - 1] = s_base
    else:
        # Repli pour M > d_s + 1 : répulsion symétrique centrée sur la sphère
        g_rep = torch.Generator(device="cpu").manual_seed(seed)
        pts = torch.randn((n_slots, d_sphere), generator=g_rep, dtype=torch.float64)
        pts = pts - pts.mean(dim=0, keepdim=True)
        pts = F.normalize(pts, p=2.0, dim=-1, eps=1e-12)
        for _ in range(250):
            gram = pts @ pts.T
            gram.fill_diagonal_(0.0)
            # Répulsion de Thomson sphérique projetée et recentrée
            grad = (gram @ pts) - (gram.sum(dim=-1, keepdim=True) * 0.0)
            pts = pts - 0.05 * grad
            pts = pts - pts.mean(dim=0, keepdim=True)
            pts = F.normalize(pts, p=2.0, dim=-1, eps=1e-12)
        s_pad = pts

    phis: list[Tensor] = []
    for h in range(n_heads):
        gen = torch.Generator(device="cpu").manual_seed(seed + h * 9973)
        mat = torch.randn((d_sphere, d_sphere), generator=gen, dtype=torch.float64)
        q_h, r_h = torch.linalg.qr(mat)
        diag_sign = torch.sign(torch.diag(r_h))
        diag_sign = torch.where(diag_sign == 0.0, torch.ones_like(diag_sign), diag_sign)
        q_h = q_h * diag_sign.unsqueeze(0)
        phi_h = s_pad @ q_h
        phi_h = phi_h - phi_h.mean(dim=0, keepdim=True)
        phi_h = F.normalize(phi_h, p=2.0, dim=-1, eps=1e-12)
        phis.append(phi_h)
    return torch.stack(phis, dim=0).float()


# ============================================================================
# 2. Scan inter-blocs `O(1)` VRAM (`MonoidScanFn` : Triton CUDA + CPU analytique)
# ============================================================================
if TRITON_AVAILABLE:

    @triton.jit  # type: ignore[untyped-decorator]
    def _monoid_scan_fwd_kernel(  # type: ignore[no-untyped-def]
        a_ptr,
        b_ptr,
        s_ptr,
        n_c,
        n_slots: tl.constexpr,
        d_st: tl.constexpr,
        d_pad: tl.constexpr,
    ):
        chan = tl.program_id(0).to(tl.int64)
        bh = chan // n_slots
        m = chan % n_slots
        offs = tl.arange(0, d_pad)
        mask = offs < d_st
        acc = tl.zeros([d_pad], dtype=tl.float32)
        a_base = bh * n_c * n_slots + m
        b_base = (bh * n_c * n_slots + m) * d_st
        for c in range(n_c):
            a_c = tl.load(a_ptr + a_base + c * n_slots).to(tl.float32)
            b_c = tl.load(b_ptr + b_base + c * n_slots * d_st + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            acc = a_c * acc + b_c
            tl.store(s_ptr + b_base + c * n_slots * d_st + offs, acc, mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _monoid_scan_bwd_kernel(  # type: ignore[no-untyped-def]
        a_ptr,
        s_ptr,
        gs_ptr,
        ga_ptr,
        gb_ptr,
        n_c,
        n_slots: tl.constexpr,
        d_st: tl.constexpr,
        d_pad: tl.constexpr,
    ):
        chan = tl.program_id(0).to(tl.int64)
        bh = chan // n_slots
        m = chan % n_slots
        offs = tl.arange(0, d_pad)
        mask = offs < d_st
        s_bar = tl.zeros([d_pad], dtype=tl.float32)
        a_next = tl.full([], 0.0, dtype=tl.float32)
        a_base = bh * n_c * n_slots + m
        s_base = (bh * n_c * n_slots + m) * d_st
        for idx in range(n_c):
            c = n_c - 1 - idx
            gs_c = tl.load(gs_ptr + s_base + c * n_slots * d_st + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            s_bar = gs_c + a_next * s_bar
            tl.store(gb_ptr + s_base + c * n_slots * d_st + offs, s_bar, mask=mask)
            c_prev = tl.maximum(c - 1, 0)
            prev_mask = (c > 0) & mask
            s_prev = tl.load(
                s_ptr + s_base + c_prev * n_slots * d_st + offs, mask=prev_mask, other=0.0
            ).to(tl.float32)
            ga_c = tl.sum(s_bar * s_prev, axis=0)
            tl.store(ga_ptr + a_base + c * n_slots, ga_c)
            a_next = tl.load(a_ptr + a_base + c * n_slots, mask=(c > 0), other=0.0).to(tl.float32)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _monoid_scan_fwd_impl(a_tot: Tensor, b_state: Tensor, use_triton: bool) -> Tensor:
    """Implémentation noyau forward du scan affine inter-blocs `S[c] = A[c] * S[c-1] + B[c]`."""
    if a_tot.ndim != 4 or b_state.ndim != 5 or a_tot.shape != b_state.shape[:4]:
        raise ValueError(
            f"Formes invalides pour MonoidScanFn : a_tot={tuple(a_tot.shape)}, "
            f"b_state={tuple(b_state.shape)}"
        )
    wd = _work_dtype(b_state)
    with torch.amp.autocast(device_type=b_state.device.type, enabled=False):
        a_w = a_tot.to(wd).contiguous()
        b_w = b_state.to(wd).contiguous()
        bsz, n_heads, n_c, n_slots, d_st = b_w.shape
        n_chan = bsz * n_heads * n_slots

        if (
            use_triton
            and TRITON_AVAILABLE
            and a_w.is_cuda
            and b_w.is_cuda
            and wd == torch.float32
            and n_chan > 0
            and n_c > 0
        ):
            s_out = torch.empty_like(b_w)
            d_pad = _next_pow2(d_st)
            _monoid_scan_fwd_kernel[(n_chan,)](
                a_w,
                b_w,
                s_out,
                n_c,
                n_slots=n_slots,
                d_st=d_st,
                d_pad=d_pad,
                num_warps=4,
            )
            return s_out
        if n_c == 0:
            return torch.empty_like(b_w)
        s_list: list[Tensor] = []
        acc = b_w[:, :, 0]
        s_list.append(acc)
        for c in range(1, n_c):
            acc = a_w[:, :, c].unsqueeze(-1) * acc + b_w[:, :, c]
            s_list.append(acc)
        return torch.stack(s_list, dim=2)


def _monoid_scan_bwd_impl(
    a_w: Tensor, s_out: Tensor, grad_s: Tensor, use_triton: bool
) -> tuple[Tensor, Tensor]:
    """Implémentation noyau backward analytique exact du scan affine inter-blocs."""
    wd = a_w.dtype
    with torch.amp.autocast(device_type=grad_s.device.type, enabled=False):
        a_c = a_w.contiguous()
        s_c = s_out.contiguous()
        gs_w = grad_s.to(wd).contiguous()
        bsz, n_heads, n_c, n_slots, d_st = s_c.shape
        n_chan = bsz * n_heads * n_slots

        if (
            use_triton
            and TRITON_AVAILABLE
            and gs_w.is_cuda
            and a_c.is_cuda
            and wd == torch.float32
            and n_chan > 0
            and n_c > 0
        ):
            grad_a = torch.empty_like(a_c)
            grad_b = torch.empty_like(s_c)
            d_pad = _next_pow2(d_st)
            _monoid_scan_bwd_kernel[(n_chan,)](
                a_c,
                s_c,
                gs_w,
                grad_a,
                grad_b,
                n_c,
                n_slots=n_slots,
                d_st=d_st,
                d_pad=d_pad,
                num_warps=4,
            )
            return grad_a, grad_b

        if n_c == 0:
            return torch.empty_like(a_c), torch.empty_like(s_c)

        grad_b_list: list[Tensor] = [torch.empty(0)] * n_c
        grad_a_list: list[Tensor] = [torch.empty(0)] * n_c
        s_bar = gs_w[:, :, n_c - 1]
        grad_b_list[n_c - 1] = s_bar
        if n_c > 1:
            grad_a_list[n_c - 1] = (s_bar * s_c[:, :, n_c - 2]).sum(dim=-1)
        else:
            grad_a_list[0] = torch.zeros_like(a_c[:, :, 0])
        for c in range(n_c - 2, -1, -1):
            s_bar = gs_w[:, :, c] + a_c[:, :, c + 1].unsqueeze(-1) * s_bar
            grad_b_list[c] = s_bar
            if c > 0:
                grad_a_list[c] = (s_bar * s_c[:, :, c - 1]).sum(dim=-1)
            else:
                grad_a_list[0] = torch.zeros_like(a_c[:, :, 0])
        return torch.stack(grad_a_list, dim=2), torch.stack(grad_b_list, dim=2)


class MonoidScanFn(torch.autograd.Function):
    """Scan affine inter-blocs `S[c] = A[c] * S[c-1] + B[c]` à `O(1)` surcoût VRAM.

    Sauvegarde uniquement `(A_tot, S)` pour le backward analytique par scan inversé exact.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        a_tot: Tensor,
        b_state: Tensor,
        use_triton: bool = True,
    ) -> Tensor:
        wd = _work_dtype(b_state)
        s_out = _monoid_scan_fwd_impl(a_tot, b_state, use_triton)
        ctx.save_for_backward(a_tot.to(wd).contiguous(), s_out)
        ctx.a_dtype = a_tot.dtype  # type: ignore[attr-defined]
        ctx.b_dtype = b_state.dtype  # type: ignore[attr-defined]
        ctx.use_triton = bool(use_triton)  # type: ignore[attr-defined]
        return s_out

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_s: Tensor,
    ) -> tuple[Tensor, Tensor, None]:
        a_w, s_out = ctx.saved_tensors  # type: ignore[attr-defined]
        a_dtype: torch.dtype = ctx.a_dtype  # type: ignore[attr-defined]
        b_dtype: torch.dtype = ctx.b_dtype  # type: ignore[attr-defined]
        use_triton: bool = ctx.use_triton  # type: ignore[attr-defined]
        grad_a, grad_b = _monoid_scan_bwd_impl(a_w, s_out, grad_s, use_triton)
        return grad_a.to(a_dtype), grad_b.to(b_dtype), None


@torch.compiler.disable  # type: ignore[untyped-decorator]
def _monoid_scan_disabled(a_tot: Tensor, b_state: Tensor, use_triton: bool) -> Tensor:
    out = MonoidScanFn.apply(a_tot, b_state, use_triton)
    assert isinstance(out, Tensor)
    return out


def monoid_scan(a_tot: Tensor, b_state: Tensor, *, use_triton: bool = True) -> Tensor:
    """Wrapper typé autour de `MonoidScanFn.apply` (frontière `torch.compile` sûre)."""
    out = _monoid_scan_disabled(a_tot, b_state, bool(use_triton))
    assert isinstance(out, Tensor)
    return out


# ============================================================================
# 3. Configuration & États de décodage `O(1)`
# ============================================================================
@dataclass(frozen=True)
class MetaKleinV4Config:
    """Configuration complète de `Meta-Klein-GDN v4.1` (défaut `35.5M` iso-`A0`)."""

    vocab_size: int = 8192
    d_model: int = 512
    n_heads: int = 8
    l_enc: int = 2
    l_macro: int = 8
    l_dec: int = 2
    d_ff: int = 672
    chunk_size: int = 64
    n_slots: int = 64
    r_steps: int = 1
    use_x0_skip: bool = True
    use_cross_read: bool = True
    use_triton: bool = True
    grad_checkpoint: bool = False
    detach_macro_pass0: bool = True
    tie_weights: bool = False
    lambda_jepa: float = 0.02
    lambda_bal: float = 0.01
    kappa_route_init: float = 28.0
    kappa_out_init: float = 16.0
    kappa_jepa_init: float = 12.0
    b_beta_init: float = -3.0
    gamma_min: float = 2e-4
    gamma_max: float = 0.5
    seed_etf: int = 42

    @property
    def d_sphere(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_total_layers(self) -> int:
        return self.l_enc + self.l_macro + self.l_dec

    @classmethod
    def prose_35m(cls, vocab_size: int = 8192, *, r_steps: int = 1) -> MetaKleinV4Config:
        """Preset iso-paramètres `35.54M` (`+0.06 %` vs `A0_modded_gpt_sota`) pour Prose 4K."""
        return cls(vocab_size=vocab_size, r_steps=r_steps)


@dataclass(frozen=True)
class MonoidLayerDecodeState:
    """État incrémental `O(1)` fixe par couche `SphericalVMFMonoidBlock`."""

    prev_x: Tensor  # [B, H, d_s]
    has_prev: bool
    s_mem_b2: Tensor  # [B, H, M, 2*d_s + 1] (S[b-2], work_dtype)
    s_mem_b1: Tensor  # [B, H, M, 2*d_s + 1] (S[b-1], work_dtype)
    has_mem: bool
    prev_k: Tensor  # [B, H, C, d_s]
    prev_v: Tensor  # [B, H, C, d_s]
    prev_l_tot: Tensor  # [B, H, M] (work_dtype)
    has_prev_blk: bool
    curr_k: Tensor  # [B, H, C, d_s]
    curr_v: Tensor  # [B, H, C, d_s]
    curr_l_pref: Tensor  # [B, H, M] (work_dtype)
    curr_b_state: Tensor  # [B, H, M, 2*d_s + 1] (work_dtype)
    curr_len: int


@dataclass(frozen=True)
class MetaV4DecodeState:
    """État incrémental `O(1)` complet de `MetaKleinV4LM.step_decode`."""

    enc_states: list[MonoidLayerDecodeState]
    macro_states_r1: list[MonoidLayerDecodeState]
    macro_states_r2: list[MonoidLayerDecodeState] | None
    dec_states: list[MonoidLayerDecodeState]
    prev_even_x_enc: Tensor  # [B, H, d_s]
    last_z_macro_out: Tensor  # [B, H, d_s]
    macro_snapshot: Tensor  # [B, H, M, 2*d_s + 1]
    has_macro_snapshot: bool
    step_idx: int


@dataclass(frozen=True)
class MetaV4Output:
    """Sortie structurée de `MetaKleinV4LM.forward_with_aux`."""

    logits: Tensor
    x_dec: Tensor
    z_1: Tensor
    z_out: Tensor
    l_bal: Tensor
    l_jepa: Tensor
    max_kraft_err: float


def _tensor_nbytes(t: Tensor) -> int:
    return int(t.numel() * t.element_size())


def _layer_state_nbytes(st: MonoidLayerDecodeState) -> int:
    return (
        _tensor_nbytes(st.prev_x)
        + _tensor_nbytes(st.s_mem_b2)
        + _tensor_nbytes(st.s_mem_b1)
        + _tensor_nbytes(st.prev_k)
        + _tensor_nbytes(st.prev_v)
        + _tensor_nbytes(st.prev_l_tot)
        + _tensor_nbytes(st.curr_k)
        + _tensor_nbytes(st.curr_v)
        + _tensor_nbytes(st.curr_l_pref)
        + _tensor_nbytes(st.curr_b_state)
    )


# ============================================================================
# 4. Couche `SphericalVMFMonoidLayer` & Bloc `SphericalVMFMonoidBlock`
# ============================================================================
class SphericalVMFMonoidLayer(nn.Module):
    """Couche monoïde vMF diagonale par slot sur `(S^{d_s-1})^H` avec lecture Éq. (2)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_slots: int,
        chunk_size: int,
        n_total_layers: int,
        *,
        kappa_route_init: float = 28.0,
        b_beta_init: float = -3.0,
        gamma_min: float = 2e-4,
        gamma_max: float = 0.5,
        seed_etf: int = 42,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} non divisible par n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_s = d_model // n_heads
        self.n_slots = n_slots
        self.chunk_size = chunk_size
        self.use_triton = use_triton
        self.scale_rms = math.sqrt(float(self.d_s))

        # Prototypes gelés ETF [H, M, d_s]
        phi_buf = build_etf_prototypes(n_heads, n_slots, self.d_s, seed=seed_etf)
        self.phi: Tensor
        self.register_buffer("phi", phi_buf, persistent=True)

        # Projections linéaires Q, K, V, O + vitesse tangente courte par tête
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.w_qv = nn.Parameter(torch.empty(n_heads, self.d_s, self.d_s))
        self.w_kv = nn.Parameter(torch.empty(n_heads, self.d_s, self.d_s))
        self.w_beta = nn.Linear(d_model, n_heads, bias=True)

        std_proj = 0.5 / math.sqrt(float(d_model))
        for lin in (self.w_q, self.w_k, self.w_v):
            nn.init.normal_(lin.weight, std=std_proj)
        std_o = 1.0 / math.sqrt(2.0 * float(max(1, n_total_layers)) * float(d_model))
        nn.init.normal_(self.w_o.weight, std=std_o)
        nn.init.normal_(self.w_qv, std=0.1 / math.sqrt(float(self.d_s)))
        nn.init.normal_(self.w_kv, std=0.1 / math.sqrt(float(self.d_s)))
        nn.init.normal_(self.w_beta.weight, std=0.02 / math.sqrt(float(d_model)))
        nn.init.constant_(self.w_beta.bias, b_beta_init)

        # Paramètres scalaires par tête : gamma_h, kappa_route, kappa_attn, b0
        gammas = torch.exp(
            torch.linspace(math.log(gamma_min), math.log(gamma_max), n_heads, dtype=torch.float32)
        )
        self.raw_gamma = nn.Parameter(_inv_softplus(gammas))
        self.raw_kappa_route = nn.Parameter(
            _inv_softplus(torch.full((n_heads,), kappa_route_init - 1e-2, dtype=torch.float32))
        )
        self.raw_kappa_attn = nn.Parameter(
            _inv_softplus(
                torch.full((n_heads,), math.sqrt(float(self.d_s)) - 1e-2, dtype=torch.float32)
            )
        )
        self.b0 = nn.Parameter(torch.zeros((n_heads,), dtype=torch.float32))

    def _effective_scalars(self, wd: torch.dtype) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        gamma = F.softplus(self.raw_gamma.to(wd))
        kappa_route = F.softplus(self.raw_kappa_route.to(wd)) + 1e-2
        kappa_attn = F.softplus(self.raw_kappa_attn.to(wd)) + 1e-2
        b0 = self.b0.to(wd)
        return gamma, kappa_route, kappa_attn, b0

    def _project_qkv_beta(self, x: Tensor, x_prev: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Projette `(x, dx_t)` vers `(q, k, v, beta)` en `work_dtype` (FP32 strict)."""
        wd = _work_dtype(x)
        lead = x.shape[:-2]
        h, ds = self.n_heads, self.d_s
        diff = x - x_prev
        dx = diff - (diff * x).sum(dim=-1, keepdim=True) * x

        x_in = (self.scale_rms * x).reshape(*lead, self.d_model)
        dx_in = self.scale_rms * dx

        q_base = self.w_q(x_in).reshape(*lead, h, ds)
        k_base = self.w_k(x_in).reshape(*lead, h, ds)
        v_base = self.w_v(x_in).reshape(*lead, h, ds)

        q_vel = torch.einsum("...hd,hdg->...hg", dx_in, self.w_qv.to(x_in.dtype))
        k_vel = torch.einsum("...hd,hdg->...hg", dx_in, self.w_kv.to(x_in.dtype))
        u_beta = self.w_beta(x_in)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q = F.normalize((q_base + q_vel).to(wd), p=2.0, dim=-1, eps=1e-6)
            k = F.normalize((k_base + k_vel).to(wd), p=2.0, dim=-1, eps=1e-6)
            v = F.normalize(v_base.to(wd), p=2.0, dim=-1, eps=1e-6)
            beta = (1.0 - _EPS_BETA) * torch.sigmoid(u_beta.to(wd))
        return q, k, v, beta

    def forward_monoid(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        beta: Tensor,
        *,
        return_scan_state: bool = False,
        return_kraft_err: bool = False,
        use_triton: bool | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None, float]:
        """Exécute Éq. (1) + `MonoidScanFn` + Éq. (2) sur `(q, k, v, beta)` `[B, T, H, ...]`.

        Retourne `(y [B, T, H, d_s], l_bal, s_scan [B, H, N_c, M, 2*d_s+1] | None, max_kraft_err)`.
        """
        wd = _work_dtype(q)
        use_bf16 = _use_bf16_tc(q, wd)
        triton_flag = self.use_triton if use_triton is None else bool(use_triton)
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            qf, kf, vf, betaf = q.to(wd), k.to(wd), v.to(wd), beta.to(wd)
            bsz, seq_len, n_heads, d_s = qf.shape
            c_sz = self.chunk_size
            n_slots = self.n_slots
            phi = self.phi.to(wd)
            gamma, kappa_route, kappa_attn, b0 = self._effective_scalars(wd)

            # Routage vMF (GEMM sur vecteurs unitaires BF16 Tensor Core, softmax en FP32 strict)
            dot_route = _tc_matmul(
                kf.permute(0, 2, 1, 3), phi.transpose(-1, -2).unsqueeze(0), use_bf16
            ).permute(0, 2, 1, 3)  # [B, T, H, M]
            logits_route = kappa_route[None, None, :, None] * dot_route
            r_route = F.softmax(logits_route, dim=-1)  # [B, T, H, M]
            w_write = betaf.unsqueeze(-1) * r_route  # [B, T, H, M]

            # Pénalité d'équilibrage Switch
            w_sum = w_write.sum(dim=(0, 1))  # [H, M]
            b_sum = betaf.sum(dim=(0, 1)).unsqueeze(-1) + 1e-6  # [H, 1]
            w_bar = w_sum / b_sum
            l_bal = (float(n_slots) * (w_bar * w_bar).sum(dim=-1)).mean()

            log_a = -gamma[None, None, :, None] + torch.log1p(-w_write)  # [B, T, H, M]

            # Padding causal à droite si T % C != 0 (masquage des tokens pad dans le dernier bloc)
            n_c = max(1, math.ceil(seq_len / c_sz))
            t_pad = n_c * c_sz
            pad_len = t_pad - seq_len
            if pad_len > 0:
                qf_p = F.pad(qf, (0, 0, 0, 0, 0, pad_len), value=0.0)
                kf_p = F.pad(kf, (0, 0, 0, 0, 0, pad_len), value=0.0)
                vf_p = F.pad(vf, (0, 0, 0, 0, 0, pad_len), value=0.0)
                w_p = F.pad(w_write, (0, 0, 0, 0, 0, pad_len), value=0.0)
                la_p = F.pad(log_a, (0, 0, 0, 0, 0, pad_len), value=0.0)
                ones_z = F.pad(
                    torch.ones((bsz, seq_len, n_heads, 1), device=qf.device, dtype=wd),
                    (0, 0, 0, 0, 0, pad_len),
                    value=0.0,
                )
            else:
                qf_p, kf_p, vf_p, w_p, la_p = qf, kf, vf, w_write, log_a
                ones_z = None

            # Réorganisation en blocs [B, H, N_c, C, ...]
            q_blk = qf_p.view(bsz, n_c, c_sz, n_heads, d_s).permute(0, 3, 1, 2, 4)
            k_blk = kf_p.view(bsz, n_c, c_sz, n_heads, d_s).permute(0, 3, 1, 2, 4)
            v_blk = vf_p.view(bsz, n_c, c_sz, n_heads, d_s).permute(0, 3, 1, 2, 4)
            w_blk = w_p.view(bsz, n_c, c_sz, n_heads, n_slots).permute(0, 3, 1, 2, 4)
            la_blk = la_p.view(bsz, n_c, c_sz, n_heads, n_slots).permute(0, 3, 1, 2, 4)

            use_flash_triton = (
                triton_flag
                and TRITON_AVAILABLE
                and qf.is_cuda
                and wd == torch.float32
                and not return_kraft_err
                and c_sz in (16, 32, 64)
                and n_slots in (16, 32, 64)
                and d_s in (16, 32, 64)
            )
            if use_flash_triton:
                l_pref, a_tot, w_decayed_t = fused_vmf_chunk_write_prep(
                    la_blk, w_blk, use_triton=True
                )
                kv_blk = torch.cat([k_blk, v_blk], dim=-1)  # [B, H, N_c, C, 2*d_s]
                b_kv = _tc_matmul(w_decayed_t, kv_blk, use_bf16)  # [B, H, N_c, M, 2*d_s]
                if ones_z is not None:
                    z_blk = ones_z.view(bsz, n_c, c_sz, n_heads, 1).permute(0, 3, 1, 2, 4)
                    b_z = torch.matmul(w_decayed_t, z_blk)
                else:
                    b_z = w_decayed_t.sum(dim=-1, keepdim=True)
                b_state = torch.cat([b_kv, b_z], dim=-1)  # [B, H, N_c, M, 2*d_s + 1]
                s_scan = monoid_scan(a_tot, b_state, use_triton=True)

                if n_c >= 3:
                    s_b2 = s_scan[:, :, :-2]  # [B, H, N_c - 2, M, 2*d_s + 1]
                    k_s = s_b2[..., :d_s]
                    v_s = s_b2[..., d_s : 2 * d_s]
                    z_s = s_b2[..., 2 * d_s]
                    k_norm_sq = (k_s * k_s).sum(dim=-1) + (_EPS_NORM * _EPS_NORM)
                    k_norm = torch.sqrt(k_norm_sq)
                    mu_m = k_s / k_norm.unsqueeze(-1)
                    v_bar_m = v_s / (z_s.unsqueeze(-1) + _EPS_NORM)
                    log_k_norm = 0.5 * torch.log(k_norm_sq)
                    slot_valid = z_s > _SLOT_Z_THRESH  # [B, H, N_c - 2, M]
                else:
                    mu_m = torch.empty((bsz, n_heads, 0, n_slots, d_s), device=qf.device, dtype=wd)
                    v_bar_m = torch.empty(
                        (bsz, n_heads, 0, n_slots, d_s), device=qf.device, dtype=wd
                    )
                    log_k_norm = torch.empty((bsz, n_heads, 0, n_slots), device=qf.device, dtype=wd)
                    slot_valid = torch.empty(
                        (bsz, n_heads, 0, n_slots), device=qf.device, dtype=torch.bool
                    )

                y_blk = flash_vmf_monoid_read(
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
                    use_triton=True,
                    use_bf16_dot=use_bf16,
                )
                y_flat = y_blk.permute(0, 2, 3, 1, 4).reshape(bsz, t_pad, n_heads, d_s)[:, :seq_len]
                return y_flat, l_bal, (s_scan if return_scan_state else None), 0.0

            # Cumuls intra-blocs : l_pref et vrai cumsum inversé exclusif l_suff
            l_pref = torch.cumsum(la_blk, dim=3)
            if c_sz > 1:
                rev_cum = torch.cumsum(torch.flip(la_blk[:, :, :, 1:, :], dims=[3]), dim=3)
                l_suff = F.pad(torch.flip(rev_cum, dims=[3]), (0, 0, 0, 1), value=0.0)
            else:
                l_suff = torch.zeros_like(la_blk)

            a_tot = torch.exp(l_pref[:, :, :, -1, :])  # [B, H, N_c, M]
            w_decayed_t = (torch.exp(l_suff) * w_blk).transpose(-1, -2)  # [B, H, N_c, M, C]
            kv_blk = torch.cat([k_blk, v_blk], dim=-1)  # [B, H, N_c, C, 2*d_s]
            b_kv = _tc_matmul(w_decayed_t, kv_blk, use_bf16)  # [B, H, N_c, M, 2*d_s]
            if ones_z is not None:
                z_blk = ones_z.view(bsz, n_c, c_sz, n_heads, 1).permute(0, 3, 1, 2, 4)
                b_z = torch.matmul(w_decayed_t, z_blk)
            else:
                b_z = w_decayed_t.sum(dim=-1, keepdim=True)
            b_state = torch.cat([b_kv, b_z], dim=-1)  # [B, H, N_c, M, 2*d_s + 1]

            # Scan inter-blocs O(1)-VRAM
            s_scan = monoid_scan(a_tot, b_state, use_triton=triton_flag)

            # Lecture Éq. (2) sans couture (deux GEMM locaux séparés + slots persistants + b0)
            idx_c = torch.arange(c_sz, device=qf.device, dtype=wd)
            dist_curr = idx_c.unsqueeze(1) - idx_c.unsqueeze(0)  # [C, C]
            causal_mask_curr = dist_curr >= 0
            dist_curr_safe = torch.where(causal_mask_curr, dist_curr, torch.zeros_like(dist_curr))

            dot_curr = _tc_matmul(q_blk, k_blk.transpose(-1, -2), use_bf16)  # [B, H, N_c, C, C]
            logit_curr_raw = (
                kappa_attn[None, :, None, None, None] * dot_curr
                - gamma[None, :, None, None, None] * dist_curr_safe[None, None, None, :, :]
            )
            logit_curr = torch.where(
                causal_mask_curr[None, None, None, :, :], logit_curr_raw, _NEG_INF
            )
            logit_null = b0[None, :, None, None, None].expand(bsz, n_heads, n_c, c_sz, 1)

            m_cur = torch.maximum(logit_curr.max(dim=-1, keepdim=True).values, logit_null)
            e_curr = torch.exp(logit_curr - m_cur)
            e_null = torch.exp(logit_null - m_cur)
            num = _tc_matmul(e_curr, v_blk, use_bf16)  # [B, H, N_c, C, d_s]
            den = e_curr.sum(dim=-1, keepdim=True) + e_null  # [B, H, N_c, C, 1]

            # Contribution du bloc b - 1 (si N_c >= 2)
            if n_c >= 2:
                dist_prev = float(c_sz) + idx_c.unsqueeze(1) - idx_c.unsqueeze(0)  # [C, C]
                q_b1 = q_blk[:, :, 1:]
                k_p1 = k_blk[:, :, :-1]
                v_p1 = v_blk[:, :, :-1]
                dot_prev = _tc_matmul(q_b1, k_p1.transpose(-1, -2), use_bf16)
                logit_prev = (
                    kappa_attn[None, :, None, None, None] * dot_prev
                    - gamma[None, :, None, None, None] * dist_prev[None, None, None, :, :]
                )
                m_prev = logit_prev.max(dim=-1, keepdim=True).values
                m_new_1 = torch.maximum(m_cur[:, :, 1:], m_prev)
                s_old_1 = torch.exp(m_cur[:, :, 1:] - m_new_1)
                s_prev_1 = torch.exp(m_prev - m_new_1)
                e_prev = torch.exp(logit_prev - m_prev)
                num_1 = num[:, :, 1:] * s_old_1 + _tc_matmul(e_prev, v_p1, use_bf16) * s_prev_1
                den_1 = den[:, :, 1:] * s_old_1 + e_prev.sum(dim=-1, keepdim=True) * s_prev_1
                num = torch.cat([num[:, :, :1], num_1], dim=2)
                den = torch.cat([den[:, :, :1], den_1], dim=2)
                m_cur = torch.cat([m_cur[:, :, :1], m_new_1], dim=2)

            # Contribution des slots persistants S[b - 2] (si N_c >= 3)
            if n_c >= 3:
                s_b2 = s_scan[:, :, :-2]  # [B, H, N_c - 2, M, 2*d_s + 1]
                k_s = s_b2[..., :d_s]
                v_s = s_b2[..., d_s : 2 * d_s]
                z_s = s_b2[..., 2 * d_s]
                k_norm_sq = (k_s * k_s).sum(dim=-1) + (_EPS_NORM * _EPS_NORM)
                k_norm = torch.sqrt(k_norm_sq)
                mu_m = k_s / k_norm.unsqueeze(-1)
                v_bar_m = v_s / (z_s.unsqueeze(-1) + _EPS_NORM)
                log_k_norm = 0.5 * torch.log(k_norm_sq)
                slot_valid = z_s > _SLOT_Z_THRESH  # [B, H, N_c - 2, M]

                q_b2 = q_blk[:, :, 2:]
                dot_slot = _tc_matmul(
                    q_b2, mu_m.transpose(-1, -2), use_bf16
                )  # [B, H, N_c - 2, C, M]
                surv_log = l_pref[:, :, 1:-1, -1:, :] + l_pref[:, :, 2:, :, :]
                logit_slot_raw = (
                    kappa_attn[None, :, None, None, None] * dot_slot
                    + log_k_norm.unsqueeze(3)
                    + surv_log
                )
                logit_slot = torch.where(slot_valid.unsqueeze(3), logit_slot_raw, _NEG_INF)
                m_new_2 = torch.maximum(
                    m_cur[:, :, 2:], logit_slot.max(dim=-1, keepdim=True).values
                )
                s_old_2 = torch.exp(m_cur[:, :, 2:] - m_new_2)
                e_slot = torch.exp(logit_slot - m_new_2)
                num_2 = num[:, :, 2:] * s_old_2 + _tc_matmul(e_slot, v_bar_m, use_bf16)
                den_2 = den[:, :, 2:] * s_old_2 + e_slot.sum(dim=-1, keepdim=True)
                num = torch.cat([num[:, :, :2], num_2], dim=2)
                den = torch.cat([den[:, :, :2], den_2], dim=2)
                m_cur = torch.cat([m_cur[:, :, :2], m_new_2], dim=2)

            y_blk = num / den  # [B, H, N_c, C, d_s]
            y_flat = y_blk.permute(0, 2, 3, 1, 4).reshape(bsz, t_pad, n_heads, d_s)[:, :seq_len]

            max_kraft_err = 0.0
            if return_kraft_err:
                p_sum = (
                    torch.exp(logit_curr - m_cur).sum(dim=-1, keepdim=True)
                    + torch.exp(logit_null - m_cur)
                ) / den
                if n_c >= 2:
                    p_prev_sum = (
                        torch.exp(logit_prev - m_cur[:, :, 1:]).sum(dim=-1, keepdim=True)
                        / den[:, :, 1:]
                    )
                    p_sum = torch.cat([p_sum[:, :, :1], p_sum[:, :, 1:] + p_prev_sum], dim=2)
                if n_c >= 3:
                    p_slot_sum = (
                        torch.exp(logit_slot - m_cur[:, :, 2:]).sum(dim=-1, keepdim=True)
                        / den[:, :, 2:]
                    )
                    p_sum = torch.cat([p_sum[:, :, :2], p_sum[:, :, 2:] + p_slot_sum], dim=2)
                p_sum_unpad = p_sum.permute(0, 2, 3, 1, 4).reshape(bsz, t_pad, n_heads, 1)[
                    :, :seq_len
                ]
                max_kraft_err = float((p_sum_unpad - 1.0).abs().max().item())

        return y_flat, l_bal, (s_scan if return_scan_state else None), max_kraft_err

    def forward(
        self,
        x: Tensor,
        *,
        return_scan_state: bool = False,
        return_kraft_err: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor | None, float]:
        """Passe complète sur `x [B, T, H, d_s]`, retourne `(u_out, l_bal, s_scan, kraft_err)`."""
        x_prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        q, k, v, beta = self._project_qkv_beta(x, x_prev)
        y, l_bal, s_scan, kraft_err = self.forward_monoid(
            q,
            k,
            v,
            beta,
            return_scan_state=return_scan_state,
            return_kraft_err=return_kraft_err,
        )
        bsz, seq_len = int(x.shape[0]), int(x.shape[1])
        u_out = self.w_o(y.to(self.w_o.weight.dtype).reshape(bsz, seq_len, self.d_model)).reshape(
            bsz, seq_len, self.n_heads, self.d_s
        )
        return u_out, l_bal, s_scan, kraft_err

    def init_state(
        self, bsz: int, device: torch.device, dtype: torch.dtype
    ) -> MonoidLayerDecodeState:
        """Alloue un état `O(1)` fixe pour le décodage incrémental."""
        wd = torch.float64 if dtype == torch.float64 else torch.float32
        h, ds, m, c_sz = self.n_heads, self.d_s, self.n_slots, self.chunk_size
        d_st = 2 * ds + 1
        return MonoidLayerDecodeState(
            prev_x=torch.zeros((bsz, h, ds), device=device, dtype=dtype),
            has_prev=False,
            s_mem_b2=torch.zeros((bsz, h, m, d_st), device=device, dtype=wd),
            s_mem_b1=torch.zeros((bsz, h, m, d_st), device=device, dtype=wd),
            has_mem=False,
            prev_k=torch.zeros((bsz, h, c_sz, ds), device=device, dtype=wd),
            prev_v=torch.zeros((bsz, h, c_sz, ds), device=device, dtype=wd),
            prev_l_tot=torch.zeros((bsz, h, m), device=device, dtype=wd),
            has_prev_blk=False,
            curr_k=torch.zeros((bsz, h, c_sz, ds), device=device, dtype=wd),
            curr_v=torch.zeros((bsz, h, c_sz, ds), device=device, dtype=wd),
            curr_l_pref=torch.zeros((bsz, h, m), device=device, dtype=wd),
            curr_b_state=torch.zeros((bsz, h, m, d_st), device=device, dtype=wd),
            curr_len=0,
        )

    def step_decode(
        self, x_t: Tensor, state: MonoidLayerDecodeState
    ) -> tuple[Tensor, MonoidLayerDecodeState]:
        """Pas récurrent `O(1)` algébriquement identique à `forward`."""
        wd = _work_dtype(x_t)
        bsz, n_heads, d_s = x_t.shape
        c_sz = self.chunk_size

        x_prev = state.prev_x if state.has_prev else x_t
        q_t, k_t, v_t, beta_t = self._project_qkv_beta(x_t, x_prev)

        with torch.amp.autocast(device_type=x_t.device.type, enabled=False):
            phi = self.phi.to(wd)
            gamma, kappa_route, kappa_attn, b0 = self._effective_scalars(wd)
            logits_route = kappa_route[None, :, None] * torch.einsum("bhd,hmd->bhm", k_t, phi)
            r_route = F.softmax(logits_route, dim=-1)
            w_t = beta_t.unsqueeze(-1) * r_route
            log_a_t = -gamma[None, :, None] + torch.log1p(-w_t)
            a_t = torch.exp(log_a_t)

            j = state.curr_len
            curr_k = state.curr_k.clone()
            curr_v = state.curr_v.clone()
            curr_k[:, :, j, :] = k_t
            curr_v[:, :, j, :] = v_t

            curr_l_pref = state.curr_l_pref + log_a_t
            kv1_t = torch.cat(
                [k_t, v_t, torch.ones((bsz, n_heads, 1), device=x_t.device, dtype=wd)], dim=-1
            )  # [B, H, 2*d_s + 1]
            curr_b_state = a_t.unsqueeze(-1) * state.curr_b_state + w_t.unsqueeze(
                -1
            ) * kv1_t.unsqueeze(2)

            # Lecture Éq. (2) au pas (b, j)
            idx_curr = torch.arange(j + 1, device=x_t.device, dtype=wd)
            dist_curr = float(j) - idx_curr  # [j + 1]
            dot_curr = torch.einsum("bhd,bhid->bhi", q_t, curr_k[:, :, : j + 1])
            logit_curr = (
                kappa_attn[None, :, None] * dot_curr
                - gamma[None, :, None] * dist_curr[None, None, :]
            )
            logit_null = b0[None, :, None].expand(bsz, n_heads, 1)

            m_cur = torch.maximum(logit_curr.max(dim=-1, keepdim=True).values, logit_null)
            e_curr = torch.exp(logit_curr - m_cur)
            e_null = torch.exp(logit_null - m_cur)
            num = torch.einsum("bhi,bhid->bhd", e_curr, curr_v[:, :, : j + 1])
            den = e_curr.sum(dim=-1, keepdim=True) + e_null

            if state.has_prev_blk:
                idx_prev = torch.arange(c_sz, device=x_t.device, dtype=wd)
                dist_prev = float(c_sz + j) - idx_prev
                dot_prev = torch.einsum("bhd,bhid->bhi", q_t, state.prev_k)
                logit_prev = (
                    kappa_attn[None, :, None] * dot_prev
                    - gamma[None, :, None] * dist_prev[None, None, :]
                )
                m_prev = logit_prev.max(dim=-1, keepdim=True).values
                m_new = torch.maximum(m_cur, m_prev)
                s_old = torch.exp(m_cur - m_new)
                s_prev = torch.exp(m_prev - m_new)
                e_prev = torch.exp(logit_prev - m_prev)
                num = num * s_old + torch.einsum("bhi,bhid->bhd", e_prev, state.prev_v) * s_prev
                den = den * s_old + e_prev.sum(dim=-1, keepdim=True) * s_prev
                m_cur = m_new

            if state.has_mem:
                k_s = state.s_mem_b2[..., :d_s]
                v_s = state.s_mem_b2[..., d_s : 2 * d_s]
                z_s = state.s_mem_b2[..., 2 * d_s]
                k_norm_sq = (k_s * k_s).sum(dim=-1) + (_EPS_NORM * _EPS_NORM)
                k_norm = torch.sqrt(k_norm_sq)
                mu_m = k_s / k_norm.unsqueeze(-1)
                v_bar_m = v_s / (z_s.unsqueeze(-1) + _EPS_NORM)
                log_k_norm = 0.5 * torch.log(k_norm_sq)
                slot_valid = z_s > _SLOT_Z_THRESH

                dot_slot = torch.einsum("bhd,bhmd->bhm", q_t, mu_m)
                surv_log = state.prev_l_tot + curr_l_pref
                logit_slot_raw = kappa_attn[None, :, None] * dot_slot + log_k_norm + surv_log
                logit_slot = torch.where(slot_valid, logit_slot_raw, _NEG_INF)
                m_new_s = torch.maximum(m_cur, logit_slot.max(dim=-1, keepdim=True).values)
                s_old_s = torch.exp(m_cur - m_new_s)
                e_slot = torch.exp(logit_slot - m_new_s)
                num = num * s_old_s + torch.einsum("bhm,bhmd->bhd", e_slot, v_bar_m)
                den = den * s_old_s + e_slot.sum(dim=-1, keepdim=True)

            y_t = num / den
        u_out = self.w_o(y_t.to(self.w_o.weight.dtype).reshape(bsz, self.d_model)).reshape(
            bsz, n_heads, d_s
        )

        # Consolidation en fin de bloc (O(1) : bascule curr -> prev -> s_mem)
        if j + 1 == c_sz:
            a_tot_curr = torch.exp(curr_l_pref).unsqueeze(-1)
            s_new = a_tot_curr * state.s_mem_b1 + curr_b_state
            next_state = MonoidLayerDecodeState(
                prev_x=x_t.detach(),
                has_prev=True,
                s_mem_b2=state.s_mem_b1,
                s_mem_b1=s_new,
                has_mem=state.has_prev_blk,
                prev_k=curr_k,
                prev_v=curr_v,
                prev_l_tot=curr_l_pref,
                has_prev_blk=True,
                curr_k=torch.zeros_like(curr_k),
                curr_v=torch.zeros_like(curr_v),
                curr_l_pref=torch.zeros_like(curr_l_pref),
                curr_b_state=torch.zeros_like(curr_b_state),
                curr_len=0,
            )
        else:
            next_state = MonoidLayerDecodeState(
                prev_x=x_t.detach(),
                has_prev=True,
                s_mem_b2=state.s_mem_b2,
                s_mem_b1=state.s_mem_b1,
                has_mem=state.has_mem,
                prev_k=state.prev_k,
                prev_v=state.prev_v,
                prev_l_tot=state.prev_l_tot,
                has_prev_blk=state.has_prev_blk,
                curr_k=curr_k,
                curr_v=curr_v,
                curr_l_pref=curr_l_pref,
                curr_b_state=curr_b_state,
                curr_len=j + 1,
            )
        return u_out, next_state


_ProjRouteFn = Callable[..., tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]]
_BStateFn = Callable[..., Tensor]
_SlotExtractFn = Callable[..., tuple[Tensor, Tensor, Tensor, Tensor]]
_WoFfnFn = Callable[..., Tensor]


def _proj_route_pack_functional(
    st: Tensor,
    w_q: Tensor,
    w_k: Tensor,
    w_v: Tensor,
    w_qv: Tensor,
    w_kv: Tensor,
    w_beta: Tensor,
    b_beta: Tensor | None,
    phi: Tensor,
    raw_gamma: Tensor,
    raw_kappa_route: Tensor,
    raw_kappa_attn: Tensor,
    chunk_size: int,
    use_bf16: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Fusionne `_project_qkv_beta`, routage vMF, `l_bal`, `log_a` et packing en blocs contigus."""
    bsz, seq_len, n_heads, d_s = st.shape
    d_model = n_heads * d_s
    n_slots = int(phi.shape[1])
    n_c = seq_len // chunk_size
    scale_rms = math.sqrt(float(d_s))
    wd = _work_dtype(st)

    x_prev = torch.cat([st[:, :1], st[:, :-1]], dim=1)
    diff = st - x_prev
    dx = diff - (diff * st).sum(dim=-1, keepdim=True) * st

    x_in = (scale_rms * st).reshape(bsz, seq_len, d_model)
    dx_in = scale_rms * dx

    qkv_base = F.linear(x_in, torch.cat([w_q, w_k, w_v], dim=0)).view(bsz, seq_len, 3, n_heads, d_s)
    q_base = qkv_base[:, :, 0].permute(0, 2, 1, 3)  # [B, H, T, d_s]
    k_base = qkv_base[:, :, 1].permute(0, 2, 1, 3)  # [B, H, T, d_s]
    v_base = qkv_base[:, :, 2].permute(0, 2, 1, 3)  # [B, H, T, d_s]

    dx_h = dx_in.permute(2, 0, 1, 3).reshape(n_heads, bsz * seq_len, d_s)
    w_vel = torch.cat([w_qv, w_kv], dim=-1).to(dx_in.dtype)  # [H, d_s, 2*d_s]
    vel = torch.bmm(dx_h, w_vel).view(n_heads, bsz, seq_len, 2, d_s)
    q_vel = vel[:, :, :, 0].transpose(0, 1)  # [B, H, T, d_s]
    k_vel = vel[:, :, :, 1].transpose(0, 1)  # [B, H, T, d_s]

    u_beta = F.linear(x_in, w_beta, b_beta)  # [B, T, H]

    with torch.amp.autocast(device_type=st.device.type, enabled=False):
        q_bh = F.normalize((q_base + q_vel).to(wd), p=2.0, dim=-1, eps=1e-6)
        k_bh = F.normalize((k_base + k_vel).to(wd), p=2.0, dim=-1, eps=1e-6)
        v_bh = F.normalize(v_base.to(wd), p=2.0, dim=-1, eps=1e-6)
        beta_bh = (1.0 - _EPS_BETA) * torch.sigmoid(u_beta.to(wd)).transpose(1, 2)  # [B, H, T]

        gamma = F.softplus(raw_gamma.to(wd))
        kappa_route = F.softplus(raw_kappa_route.to(wd)) + 1e-2
        kappa_attn = F.softplus(raw_kappa_attn.to(wd)) + 1e-2

        phi_w = phi.to(wd)
        dot_route = _tc_matmul(k_bh, phi_w.transpose(-1, -2).unsqueeze(0), use_bf16)  # [B, H, T, M]
        logits_route = kappa_route[None, :, None, None] * dot_route
        r_route = F.softmax(logits_route, dim=-1)  # [B, H, T, M]
        w_bh = beta_bh.unsqueeze(-1) * r_route  # [B, H, T, M]

        w_sum = w_bh.sum(dim=(0, 2))  # [H, M]
        b_sum = beta_bh.sum(dim=(0, 2)).unsqueeze(-1) + 1e-6  # [H, 1]
        w_bar = w_sum / b_sum
        l_bal = (float(n_slots) * (w_bar * w_bar).sum(dim=-1)).mean()

        la_bh = -gamma[None, :, None, None] + torch.log1p(-w_bh)  # [B, H, T, M]

        q_blk = q_bh.contiguous().view(bsz, n_heads, n_c, chunk_size, d_s)
        k_blk = k_bh.contiguous().view(bsz, n_heads, n_c, chunk_size, d_s)
        v_blk = v_bh.contiguous().view(bsz, n_heads, n_c, chunk_size, d_s)
        w_blk = w_bh.contiguous().view(bsz, n_heads, n_c, chunk_size, n_slots)
        la_blk = la_bh.contiguous().view(bsz, n_heads, n_c, chunk_size, n_slots)

    return q_blk, k_blk, v_blk, w_blk, la_blk, l_bal, gamma, kappa_attn


def _b_state_pack_functional(
    k_blk: Tensor,
    v_blk: Tensor,
    w_decayed_t: Tensor,
    use_bf16: bool,
) -> Tensor:
    """Assemble `b_state [B, H, N_c, M, 2*d_s + 1]` en un graphe fusionné."""
    with torch.amp.autocast(device_type=k_blk.device.type, enabled=False):
        kv_blk = torch.cat([k_blk, v_blk], dim=-1)  # [B, H, N_c, C, 2*d_s]
        b_kv = _tc_matmul(w_decayed_t, kv_blk, use_bf16)  # [B, H, N_c, M, 2*d_s]
        b_z = w_decayed_t.sum(dim=-1, keepdim=True)  # [B, H, N_c, M, 1]
        return torch.cat([b_kv, b_z], dim=-1).contiguous()


def _slot_extract_functional(
    s_b2: Tensor,
    d_s: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Extrait `(mu_m, v_bar_m, log_k_norm, slot_valid)` depuis `s_b2 [B, H, N_c-2, M, 2*d_s+1]`."""
    with torch.amp.autocast(device_type=s_b2.device.type, enabled=False):
        k_s = s_b2[..., :d_s]
        v_s = s_b2[..., d_s : 2 * d_s]
        z_s = s_b2[..., 2 * d_s]
        k_norm_sq = (k_s * k_s).sum(dim=-1) + (_EPS_NORM * _EPS_NORM)
        k_norm = torch.sqrt(k_norm_sq)
        mu_m = (k_s / k_norm.unsqueeze(-1)).contiguous()
        v_bar_m = (v_s / (z_s.unsqueeze(-1) + _EPS_NORM)).contiguous()
        log_k_norm = (0.5 * torch.log(k_norm_sq)).contiguous()
        slot_valid = (z_s > _SLOT_Z_THRESH).contiguous()
        return mu_m, v_bar_m, log_k_norm, slot_valid


def _wo_ffn_retract_functional(
    st: Tensor,
    y_blk: Tensor,
    x0: Tensor | None,
    w_o: Tensor,
    ff_gate: Tensor,
    ff_up: Tensor,
    ff_down: Tensor,
    lam_0: Tensor | None,
) -> Tensor:
    """Noyau fusionné `w_o + retract + SwiGLU + retract` depuis `y_blk [B, H, N_c, C, d_s]`."""
    bsz, seq_len, n_heads, d_s = st.shape
    d_model = n_heads * d_s
    scale_rms = math.sqrt(float(d_s))
    y_flat = y_blk.permute(0, 2, 3, 1, 4).reshape(bsz, seq_len, d_model)
    u_attn = F.linear(y_flat.to(w_o.dtype), w_o).reshape(bsz, seq_len, n_heads, d_s)
    if lam_0 is not None and x0 is not None:
        delta_1 = u_attn + lam_0.to(u_attn.dtype) * x0.to(u_attn.dtype)
    else:
        delta_1 = u_attn
    mid = retract_gnomonic(st, delta_1)
    mid_in = (scale_rms * mid).reshape(bsz, seq_len, d_model)
    gu = F.linear(mid_in, torch.cat([ff_gate, ff_up], dim=0))
    g_ff, u_ff = gu.chunk(2, dim=-1)
    h_ff = F.silu(g_ff) * u_ff
    u_ffn = F.linear(h_ff, ff_down).reshape(bsz, seq_len, n_heads, d_s)
    if lam_0 is not None and x0 is not None:
        delta_2 = u_ffn + lam_0.to(u_ffn.dtype) * x0.to(u_ffn.dtype)
    else:
        delta_2 = u_ffn
    return retract_gnomonic(mid, delta_2)


class SphericalVMFMonoidBlock(nn.Module):
    """Bloc complet `Monoïde vMF + FFN SwiGLU` avec rétraction gnomonique par tête."""

    def __init__(self, cfg: MetaKleinV4Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.scale_rms = math.sqrt(float(cfg.d_sphere))
        self.attn = SphericalVMFMonoidLayer(
            cfg.d_model,
            cfg.n_heads,
            cfg.n_slots,
            cfg.chunk_size,
            cfg.n_total_layers,
            kappa_route_init=cfg.kappa_route_init,
            b_beta_init=cfg.b_beta_init,
            gamma_min=cfg.gamma_min,
            gamma_max=cfg.gamma_max,
            seed_etf=cfg.seed_etf,
            use_triton=cfg.use_triton,
        )
        self.ff_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.ff_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.ff_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

        std_in = 0.5 / math.sqrt(float(cfg.d_model))
        std_down = 1.0 / math.sqrt(2.0 * float(max(1, cfg.n_total_layers)) * float(cfg.d_model))
        nn.init.normal_(self.ff_gate.weight, std=std_in)
        nn.init.normal_(self.ff_up.weight, std=std_in)
        nn.init.normal_(self.ff_down.weight, std=std_down)

        self.lam_0 = (
            nn.Parameter(torch.full((1,), 0.1, dtype=torch.float32)) if cfg.use_x0_skip else None
        )
        self._fn_proj_route: _ProjRouteFn | None = None
        self._fn_b_state: _BStateFn | None = None
        self._fn_slot_extract: _SlotExtractFn | None = None
        self._fn_wo_ffn: _WoFfnFn | None = None
        self._allow_cpu_functional: bool = False

    def _ffn(self, x: Tensor) -> Tensor:
        lead = x.shape[:-2]
        x_in = (self.scale_rms * x).reshape(*lead, self.cfg.d_model)
        h = F.silu(self.ff_gate(x_in)) * self.ff_up(x_in)
        return self.ff_down.forward(h).reshape(*lead, self.cfg.n_heads, self.cfg.d_sphere)

    def _retract_with_x0(self, st: Tensor, delta: Tensor, x0: Tensor | None) -> Tensor:
        if self.lam_0 is not None and x0 is not None:
            delta = delta + self.lam_0.to(delta.dtype) * x0.to(delta.dtype)
        return retract_gnomonic(st, delta)

    def _post_attn(self, st: Tensor, u_attn: Tensor, x0: Tensor | None) -> Tensor:
        mid = self._retract_with_x0(st, u_attn, x0)
        return self._retract_with_x0(mid, self._ffn(mid), x0)

    def _can_use_functional_path(self, st: Tensor, return_kraft_err: bool) -> bool:
        """Indique si le chemin rapide 4-fonctions autour des 3 noyaux Triton est applicable."""
        if self._fn_proj_route is None or return_kraft_err or st.dtype == torch.float64:
            return False
        if not self._allow_cpu_functional and not st.is_cuda:
            return False
        seq_len = int(st.shape[1])
        c_sz = self.attn.chunk_size
        if seq_len <= 0 or seq_len % c_sz != 0:
            return False
        return (
            c_sz in (16, 32, 64)
            and self.attn.n_slots in (16, 32, 64)
            and self.attn.d_s in (16, 32, 64)
        )

    def _forward_functional_block(
        self,
        st: Tensor,
        x0: Tensor | None,
        *,
        return_scan_state: bool,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Exécute le bloc via les 4 fonctions fusionnées + les 3 noyaux Triton hors graphe."""
        assert self._fn_proj_route is not None
        assert self._fn_b_state is not None
        assert self._fn_slot_extract is not None
        assert self._fn_wo_ffn is not None

        attn = self.attn
        wd = _work_dtype(st)
        use_bf16 = _use_bf16_tc(st, wd)
        triton_flag = bool(
            attn.use_triton and TRITON_AVAILABLE and st.is_cuda and wd == torch.float32
        )

        st_in = st.detach() if not torch.is_grad_enabled() else st
        x0_in = x0.detach() if (x0 is not None and not torch.is_grad_enabled()) else x0

        q_blk, k_blk, v_blk, w_blk, la_blk, l_bal, gamma, kappa_attn = self._fn_proj_route(
            st_in,
            attn.w_q.weight,
            attn.w_k.weight,
            attn.w_v.weight,
            attn.w_qv,
            attn.w_kv,
            attn.w_beta.weight,
            attn.w_beta.bias,
            attn.phi,
            attn.raw_gamma,
            attn.raw_kappa_route,
            attn.raw_kappa_attn,
            attn.chunk_size,
            use_bf16,
        )
        l_pref, a_tot, w_decayed_t = fused_vmf_chunk_write_prep(
            la_blk, w_blk, use_triton=triton_flag
        )
        b_state = self._fn_b_state(k_blk, v_blk, w_decayed_t, use_bf16)
        s_scan = monoid_scan(a_tot, b_state, use_triton=triton_flag)

        bsz, n_heads, n_c, _, d_s = q_blk.shape
        if n_c >= 3:
            mu_m, v_bar_m, log_k_norm, slot_valid = self._fn_slot_extract(s_scan[:, :, :-2], d_s)
        else:
            n_slots = attn.n_slots
            mu_m = torch.empty((bsz, n_heads, 0, n_slots, d_s), device=st.device, dtype=wd)
            v_bar_m = torch.empty((bsz, n_heads, 0, n_slots, d_s), device=st.device, dtype=wd)
            log_k_norm = torch.empty((bsz, n_heads, 0, n_slots), device=st.device, dtype=wd)
            slot_valid = torch.empty((bsz, n_heads, 0, n_slots), device=st.device, dtype=torch.bool)

        y_blk = flash_vmf_monoid_read(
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
            attn.b0.to(wd),
            use_triton=triton_flag,
            use_bf16_dot=use_bf16,
        )
        x0_arg = st_in.clone() if (x0 is st) else x0_in
        out = self._fn_wo_ffn(
            st_in,
            y_blk,
            x0_arg,
            attn.w_o.weight,
            self.ff_gate.weight,
            self.ff_up.weight,
            self.ff_down.weight,
            self.lam_0,
        )
        return out, l_bal, (s_scan if return_scan_state else None)

    def forward_ckpt_no_scan(self, st: Tensor, x0: Tensor) -> tuple[Tensor, Tensor]:
        """Variante pure-tenseurs sans `s_scan` pour `torch.utils.checkpoint`."""
        if self._can_use_functional_path(st, return_kraft_err=False):
            out, l_bal, _ = self._forward_functional_block(st, x0, return_scan_state=False)
            return out, l_bal
        u_attn, l_bal, _, _ = self.attn(st, return_scan_state=False, return_kraft_err=False)
        return self._post_attn(st, u_attn, x0), l_bal

    def forward_ckpt_with_scan(self, st: Tensor, x0: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Variante pure-tenseurs avec `s_scan` pour `torch.utils.checkpoint`."""
        if self._can_use_functional_path(st, return_kraft_err=False):
            out, l_bal, s_scan = self._forward_functional_block(st, x0, return_scan_state=True)
            assert s_scan is not None
            return out, l_bal, s_scan
        u_attn, l_bal, s_scan, _ = self.attn(st, return_scan_state=True, return_kraft_err=False)
        assert s_scan is not None
        return self._post_attn(st, u_attn, x0), l_bal, s_scan

    def forward(
        self,
        st: Tensor,
        *,
        x0: Tensor | None = None,
        return_scan_state: bool = False,
        return_kraft_err: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor | None, float]:
        """Exécute `Attn + SwiGLU` sur `(S^{d_s-1})^H`."""
        if self._can_use_functional_path(st, return_kraft_err=return_kraft_err):
            out, l_bal, s_scan = self._forward_functional_block(
                st, x0, return_scan_state=return_scan_state
            )
            return out, l_bal, s_scan, 0.0
        u_attn, l_bal, s_scan, kraft_err = self.attn(
            st, return_scan_state=return_scan_state, return_kraft_err=return_kraft_err
        )
        return self._post_attn(st, u_attn, x0), l_bal, s_scan, kraft_err

    def init_state(
        self, bsz: int, device: torch.device, dtype: torch.dtype
    ) -> MonoidLayerDecodeState:
        return self.attn.init_state(bsz, device, dtype)

    def step_decode(
        self,
        st: Tensor,
        state: MonoidLayerDecodeState,
        *,
        x0: Tensor | None = None,
    ) -> tuple[Tensor, MonoidLayerDecodeState]:
        """Pas récurrent `O(1)` identique à `forward`."""
        u_attn, next_state = self.attn.step_decode(st, state)
        mid = self._retract_with_x0(st, u_attn, x0)
        u_ffn = self._ffn(mid)
        out = self._retract_with_x0(mid, u_ffn, x0)
        return out, next_state


# ============================================================================
# 5. Couplage RG Dyadique (`r=2`), Upsampling Causal & Cross-Lecture `Dec->Macro`
# ============================================================================
class DyadicRGDownsample(nn.Module):
    """Descente RG asymétrique par tête sur paires `(x_{2k}, x_{2k+1})` vers `(S^{d_s-1})^H`."""

    def __init__(self, n_heads: int, d_sphere: int) -> None:
        super().__init__()
        self.w_rg = nn.Parameter(torch.zeros((n_heads, d_sphere), dtype=torch.float32))
        self.b_rg = nn.Parameter(torch.zeros((n_heads,), dtype=torch.float32))
        self.w_diff = nn.Parameter(torch.empty((n_heads, d_sphere, d_sphere), dtype=torch.float32))
        nn.init.normal_(self.w_diff, std=0.1 / math.sqrt(float(d_sphere)))

    def forward(self, x_enc: Tensor) -> Tensor:
        """Gros-graine les paires complètes `k = 0 .. T//2 - 1` -> `[B, T//2, H, d_s]`."""
        t_m = int(x_enc.shape[1]) // 2
        if t_m == 0:
            return x_enc[:, :0]
        x_even = x_enc[:, 0 : 2 * t_m : 2]
        x_odd = x_enc[:, 1 : 2 * t_m : 2]
        return self.step(x_even, x_odd)

    def step(self, x_even: Tensor, x_odd: Tensor) -> Tensor:
        """Mélange asymétrique par tête `z_k = norm((1 - alpha) x_even + alpha x_odd + W_diff diff)`."""
        wd = _work_dtype(x_even)
        with torch.amp.autocast(device_type=x_even.device.type, enabled=False):
            xe = x_even.to(wd)
            xo = x_odd.to(wd)
            diff = xo - xe
            alpha_logit = (diff * self.w_rg.to(wd)).sum(dim=-1, keepdim=True) + self.b_rg.to(
                wd
            ).view(*((1,) * (diff.ndim - 2)), -1, 1)
            alpha = torch.sigmoid(alpha_logit)
            u = (
                (1.0 - alpha) * xe
                + alpha * xo
                + torch.einsum("...hd,hdg->...hg", diff, self.w_diff.to(wd))
            )
            z = u / torch.sqrt((u * u).sum(dim=-1, keepdim=True) + (_EPS_NORM * _EPS_NORM))
        return z.to(x_even.dtype)


class CausalMacroUpsample(nn.Module):
    """Remontée causale serrée `k_src(t) = (t - 1) // 2` conditionnée par parité `t % 2`."""

    def __init__(self, d_model: int, n_heads: int, d_sphere: int, n_total_layers: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_sphere = d_sphere
        self.scale_rms = math.sqrt(float(d_sphere))
        self.w_up_even = nn.Linear(d_model, d_model, bias=False)
        self.w_up_odd = nn.Linear(d_model, d_model, bias=False)
        self.w_gate = nn.Linear(d_model, n_heads, bias=True)
        std_up = 1.0 / math.sqrt(2.0 * float(max(1, n_total_layers)) * float(d_model))
        nn.init.normal_(self.w_up_even.weight, std=std_up)
        nn.init.normal_(self.w_up_odd.weight, std=std_up)
        nn.init.normal_(self.w_gate.weight, std=0.02 / math.sqrt(float(d_model)))
        nn.init.zeros_(self.w_gate.bias)

    def forward(self, x_enc: Tensor, z_out: Tensor) -> Tensor:
        """Construit `x_dec_in [B, T, H, d_s]` sans fuite future (`t=0 -> x_0`)."""
        seq_len = int(x_enc.shape[1])
        if seq_len <= 1 or int(z_out.shape[1]) == 0:
            return x_enc
        bsz = int(x_enc.shape[0])
        t_idx = torch.arange(1, seq_len, device=x_enc.device)
        k_src = (t_idx - 1) // 2
        z_src = z_out[:, k_src]  # [B, T - 1, H, d_s]
        z_in = (self.scale_rms * z_src).reshape(bsz, seq_len - 1, self.d_model)
        up_even = self.w_up_even(z_in)
        up_odd = self.w_up_odd(z_in)
        is_odd = (t_idx % 2 == 1).view(1, seq_len - 1, 1)
        up_sel = torch.where(is_odd, up_odd, up_even).reshape(
            bsz, seq_len - 1, self.n_heads, self.d_sphere
        )

        x_tail = x_enc[:, 1:]
        g_t = torch.sigmoid(
            self.w_gate((self.scale_rms * x_tail).reshape(bsz, seq_len - 1, self.d_model))
        ).unsqueeze(-1)
        x_dec_tail = retract_gnomonic(x_tail, g_t.to(up_sel.dtype) * up_sel)
        return torch.cat([x_enc[:, :1], x_dec_tail], dim=1)

    def step(self, x_enc_t: Tensor, z_macro_t: Tensor, *, parity: int) -> Tensor:
        """Pas récurrent `O(1)` pour `t >= 1` (`parity = t % 2`)."""
        bsz = int(x_enc_t.shape[0])
        z_in = (self.scale_rms * z_macro_t).reshape(bsz, self.d_model)
        up_proj = (self.w_up_odd(z_in) if parity == 1 else self.w_up_even(z_in)).reshape(
            bsz, self.n_heads, self.d_sphere
        )
        g_t = torch.sigmoid(
            self.w_gate((self.scale_rms * x_enc_t).reshape(bsz, self.d_model))
        ).unsqueeze(-1)
        return retract_gnomonic(x_enc_t, g_t.to(up_proj.dtype) * up_proj)


class MacroSlotCrossRead(nn.Module):
    """Cross-lecture causale `Dec -> B_macro_scan[t // (2*C) - 1]` (masquée pour `t < 2*C`)."""

    def __init__(self, d_model: int, n_heads: int, chunk_size: int, n_total_layers: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_s = d_model // n_heads
        self.chunk_size = chunk_size
        self.scale_rms = math.sqrt(float(self.d_s))
        self.w_q_cross = nn.Linear(d_model, d_model, bias=False)
        self.w_o_cross = nn.Linear(d_model, d_model, bias=False)
        self.raw_kappa = nn.Parameter(
            _inv_softplus(torch.full((n_heads,), math.sqrt(float(self.d_s)) - 1e-2))
        )
        self.b0_cross = nn.Parameter(torch.zeros((n_heads,), dtype=torch.float32))
        nn.init.normal_(self.w_q_cross.weight, std=0.5 / math.sqrt(float(d_model)))
        std_o = 1.0 / math.sqrt(2.0 * float(max(1, n_total_layers)) * float(d_model))
        nn.init.normal_(self.w_o_cross.weight, std=std_o)

    def forward(self, x_dec_in: Tensor, s_macro_last: Tensor | None) -> Tensor:
        """Applique la cross-lecture causale sur `[B, T, H, d_s]`."""
        bsz, seq_len, n_heads, d_s = x_dec_in.shape
        two_c = 2 * self.chunk_size
        if s_macro_last is None or seq_len <= two_c or int(s_macro_last.shape[2]) == 0:
            return x_dec_in

        wd = _work_dtype(x_dec_in)
        use_bf16 = _use_bf16_tc(x_dec_in, wd)
        t_active = seq_len - two_c
        n_win = math.ceil(t_active / two_c)
        t_win_pad = n_win * two_c
        x_act = x_dec_in[:, two_c:]
        q_proj = self.w_q_cross((self.scale_rms * x_act).reshape(bsz, t_active, self.d_model))

        with torch.amp.autocast(device_type=x_dec_in.device.type, enabled=False):
            kappa = F.softplus(self.raw_kappa.to(wd)) + 1e-2
            b0 = self.b0_cross.to(wd)
            q_act = F.normalize(
                q_proj.reshape(bsz, t_active, n_heads, d_s).to(wd),
                p=2.0,
                dim=-1,
                eps=1e-6,
            )
            if t_win_pad > t_active:
                q_pad = F.pad(q_act, (0, 0, 0, 0, 0, t_win_pad - t_active), value=0.0)
            else:
                q_pad = q_act
            q_win = q_pad.view(bsz, n_win, two_c, n_heads, d_s).permute(0, 3, 1, 2, 4)

            s_sel = s_macro_last[:, :, :n_win].to(wd)  # s_macro_last[b_m - 1] pour b_m = 1..n_win
            k_s = s_sel[..., :d_s]
            v_s = s_sel[..., d_s : 2 * d_s]
            z_s = s_sel[..., 2 * d_s]
            k_norm_sq = (k_s * k_s).sum(dim=-1) + (_EPS_NORM * _EPS_NORM)
            k_norm = torch.sqrt(k_norm_sq)
            mu_m = k_s / k_norm.unsqueeze(-1)
            v_bar_m = v_s / (z_s.unsqueeze(-1) + _EPS_NORM)
            log_k_norm = 0.5 * torch.log(k_norm_sq)
            slot_valid = z_s > _SLOT_Z_THRESH

            dot = _tc_matmul(q_win, mu_m.transpose(-1, -2), use_bf16)  # [B, H, n_win, 2*C, M]
            logit_raw = kappa[None, :, None, None, None] * dot + log_k_norm.unsqueeze(3)
            logit = torch.where(slot_valid.unsqueeze(3), logit_raw, _NEG_INF)
            logit_null = b0[None, :, None, None, None].expand(bsz, n_heads, n_win, two_c, 1)
            m_max = torch.maximum(logit.max(dim=-1, keepdim=True).values, logit_null)
            e_slot = torch.exp(logit - m_max)
            e_null = torch.exp(logit_null - m_max)
            den = e_slot.sum(dim=-1, keepdim=True) + e_null
            y_win = _tc_matmul(e_slot, v_bar_m, use_bf16) / den  # [B, H, n_win, 2*C, d_s]
            y_act = y_win.permute(0, 2, 3, 1, 4).reshape(bsz, t_win_pad, n_heads, d_s)[:, :t_active]

        u_act = self.w_o_cross(
            y_act.to(self.w_o_cross.weight.dtype).reshape(bsz, t_active, self.d_model)
        )
        x_act_out = retract_gnomonic(x_act, u_act.reshape(bsz, t_active, n_heads, d_s))
        return torch.cat([x_dec_in[:, :two_c], x_act_out], dim=1)

    def step(self, x_dec_t: Tensor, s_snapshot: Tensor) -> Tensor:
        """Pas récurrent `O(1)` quand `t >= 2*C` (`s_snapshot = S_macro[t // (2*C) - 1]`)."""
        wd = _work_dtype(x_dec_t)
        bsz, n_heads, d_s = x_dec_t.shape
        q_proj = self.w_q_cross((self.scale_rms * x_dec_t).reshape(bsz, self.d_model))

        with torch.amp.autocast(device_type=x_dec_t.device.type, enabled=False):
            kappa = F.softplus(self.raw_kappa.to(wd)) + 1e-2
            b0 = self.b0_cross.to(wd)
            q_t = F.normalize(
                q_proj.reshape(bsz, n_heads, d_s).to(wd),
                p=2.0,
                dim=-1,
                eps=1e-6,
            )
            s_f = s_snapshot.to(wd)
            k_s = s_f[..., :d_s]
            v_s = s_f[..., d_s : 2 * d_s]
            z_s = s_f[..., 2 * d_s]
            k_norm_sq = (k_s * k_s).sum(dim=-1) + (_EPS_NORM * _EPS_NORM)
            k_norm = torch.sqrt(k_norm_sq)
            mu_m = k_s / k_norm.unsqueeze(-1)
            v_bar_m = v_s / (z_s.unsqueeze(-1) + _EPS_NORM)
            log_k_norm = 0.5 * torch.log(k_norm_sq)
            slot_valid = z_s > _SLOT_Z_THRESH

            dot = torch.einsum("bhd,bhmd->bhm", q_t, mu_m)
            logit_raw = kappa[None, :, None] * dot + log_k_norm
            logit = torch.where(slot_valid, logit_raw, _NEG_INF)
            logit_null = b0[None, :, None].expand(bsz, n_heads, 1)
            m_max = torch.maximum(logit.max(dim=-1, keepdim=True).values, logit_null)
            e_slot = torch.exp(logit - m_max)
            e_null = torch.exp(logit_null - m_max)
            y_t = torch.einsum("bhm,bhmd->bhd", e_slot, v_bar_m) / (
                e_slot.sum(dim=-1, keepdim=True) + e_null
            )
        u_t = self.w_o_cross(
            y_t.to(self.w_o_cross.weight.dtype).reshape(bsz, self.d_model)
        ).reshape(bsz, n_heads, d_s)
        return retract_gnomonic(x_dec_t, u_t)


# ============================================================================
# 6. Modèle Complet `MetaKleinV4LM`
# ============================================================================
class MetaKleinV4LM(nn.Module):
    """Modèle de langage `Meta-Klein-GDN v4.1` (`2 Enc + 8 Macro@T/2 + 2 Dec`)."""

    def __init__(self, cfg: MetaKleinV4Config) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model={cfg.d_model} non divisible par n_heads={cfg.n_heads}")
        if cfg.r_steps not in (1, 2):
            raise ValueError(f"r_steps doit appartenir à {{1, 2}} (reçu {cfg.r_steps})")
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size

        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.enc_blocks = nn.ModuleList([SphericalVMFMonoidBlock(cfg) for _ in range(cfg.l_enc)])
        self.rg_down = DyadicRGDownsample(cfg.n_heads, cfg.d_sphere)
        self.macro_blocks = nn.ModuleList(
            [SphericalVMFMonoidBlock(cfg) for _ in range(cfg.l_macro)]
        )
        self.macro_up = CausalMacroUpsample(
            cfg.d_model, cfg.n_heads, cfg.d_sphere, cfg.n_total_layers
        )
        self.cross_read = (
            MacroSlotCrossRead(cfg.d_model, cfg.n_heads, cfg.chunk_size, cfg.n_total_layers)
            if cfg.use_cross_read
            else None
        )
        self.dec_blocks = nn.ModuleList([SphericalVMFMonoidBlock(cfg) for _ in range(cfg.l_dec)])

        # Prédicteur JEPA-InfoNCE sphérique sur z_out -> sg(z^{(1)}_{k+1})
        self.w_jepa = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.raw_kappa_jepa = nn.Parameter(
            _inv_softplus(torch.tensor([cfg.kappa_jepa_init - 1e-2], dtype=torch.float32))
        )

        # Tête d'émission sphérique : kappa_out * (normalize(W_head) @ (x_dec / sqrt(H)))
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.raw_kappa_out = nn.Parameter(
            _inv_softplus(torch.tensor([cfg.kappa_out_init - 1e-2], dtype=torch.float32))
        )

        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.w_jepa.weight, std=0.5 / math.sqrt(float(cfg.d_model)))
        if cfg.tie_weights:
            self.head.weight = self.emb.weight
        else:
            nn.init.normal_(self.head.weight, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def enable_functional_blocks(
        self, *, compile_kernels: bool = True, allow_cpu: bool = False
    ) -> None:
        """Active les 4 fonctions pures autour des 3 noyaux Triton sur tous les blocs.

        Avec `compile_kernels=True` (CUDA uniquement), chaque fonction pure PyTorch est compilée
        UNE seule fois par forme `T` (`~15 s` au total, zéro `flip`/`cumsum` dans Inductor).
        Avec `compile_kernels=False, allow_cpu=True`, exécute le même chemin en eager sur CPU
        pour vérifier la parité numérique exacte `< 1e-5`.
        """
        proj_fn: _ProjRouteFn = (
            torch.compile(_proj_route_pack_functional, dynamic=False)
            if compile_kernels
            else _proj_route_pack_functional
        )
        b_state_fn: _BStateFn = (
            torch.compile(_b_state_pack_functional, dynamic=False)
            if compile_kernels
            else _b_state_pack_functional
        )
        slot_fn: _SlotExtractFn = (
            torch.compile(_slot_extract_functional, dynamic=False)
            if compile_kernels
            else _slot_extract_functional
        )
        wo_ffn_fn: _WoFfnFn = (
            torch.compile(_wo_ffn_retract_functional, dynamic=False)
            if compile_kernels
            else _wo_ffn_retract_functional
        )
        for blk in (*self.enc_blocks, *self.macro_blocks, *self.dec_blocks):
            if isinstance(blk, SphericalVMFMonoidBlock):
                blk._fn_proj_route = proj_fn
                blk._fn_b_state = b_state_fn
                blk._fn_slot_extract = slot_fn
                blk._fn_wo_ffn = wo_ffn_fn
                blk._allow_cpu_functional = bool(allow_cpu)

    def enable_compiled_blocks(self) -> None:
        """Compile les 4 noyaux fonctionnels autour des 3 noyaux Triton (`write_prep`/`scan`/`read`)."""
        self.enable_functional_blocks(compile_kernels=True, allow_cpu=False)

    def disable_compiled_blocks(self) -> None:
        """Désactive les noyaux compilés (conserve 100 % du chemin eager et hooks `nn.Linear`)."""
        for blk in (*self.enc_blocks, *self.macro_blocks, *self.dec_blocks):
            if isinstance(blk, SphericalVMFMonoidBlock):
                blk._fn_proj_route = None
                blk._fn_b_state = None
                blk._fn_slot_extract = None
                blk._fn_wo_ffn = None
                blk._allow_cpu_functional = False

    def emit_logits(self, x_dec: Tensor) -> Tensor:
        """Émission sphérique calibrée : `kappa_out * <normalize(W_head), x_dec / sqrt(H)>`."""
        wd = _work_dtype(x_dec)
        use_bf16 = _use_bf16_tc(x_dec, wd)
        lead = x_dec.shape[:-2]
        with torch.amp.autocast(device_type=x_dec.device.type, enabled=False):
            x_flat = x_dec.to(wd).reshape(*lead, self.cfg.d_model) / math.sqrt(
                float(self.cfg.n_heads)
            )
            w_unit = F.normalize(self.head.weight.to(wd), p=2.0, dim=-1, eps=1e-6)
            kappa_out = F.softplus(self.raw_kappa_out.to(wd)) + 1e-2
            if use_bf16:
                raw = F.linear(x_flat.to(torch.bfloat16), w_unit.to(torch.bfloat16)).float()
            else:
                raw = F.linear(x_flat, w_unit)
            return kappa_out * raw

    def _compute_jepa_infonce(self, z_out: Tensor, z_1: Tensor) -> Tensor:
        """InfoNCE sphérique prédisant `sg(z^{(1)}_{k+1})` depuis `z_out_k`."""
        t_m = int(z_1.shape[1])
        if t_m < 2:
            return z_out.new_zeros((), dtype=_work_dtype(z_out))
        wd = _work_dtype(z_out)
        bsz = int(z_out.shape[0])
        n_heads, d_s = self.cfg.n_heads, self.cfg.d_sphere
        scale_rms = math.sqrt(float(d_s))

        z_pred_in = (scale_rms * z_out[:, :-1]).reshape(bsz, t_m - 1, self.cfg.d_model)
        z_pred_delta = self.w_jepa(z_pred_in).reshape(bsz, t_m - 1, n_heads, d_s)
        z_hat = retract_gnomonic(z_out[:, :-1], z_pred_delta)
        z_tgt = z_1[:, 1:].detach()

        with torch.amp.autocast(device_type=z_out.device.type, enabled=False):
            inv_sqrt_h = 1.0 / math.sqrt(float(n_heads))
            q_flat = (z_hat.to(wd) * inv_sqrt_h).reshape(-1, self.cfg.d_model)
            k_flat = (z_tgt.to(wd) * inv_sqrt_h).reshape(-1, self.cfg.d_model)

            n_tot = int(q_flat.shape[0])
            if n_tot > 512:
                step = max(1, n_tot // 512)
                q_flat = q_flat[::step][:512]
                k_flat = k_flat[::step][:512]
                n_tot = int(q_flat.shape[0])

            kappa_jepa = F.softplus(self.raw_kappa_jepa.to(wd)) + 1e-2
            sim = kappa_jepa * torch.matmul(q_flat, k_flat.T)
            labels = torch.arange(n_tot, device=sim.device, dtype=torch.long)
            return F.cross_entropy(sim, labels)

    def _call_block(
        self,
        blk: SphericalVMFMonoidBlock,
        st: Tensor,
        x0: Tensor,
        *,
        return_scan_state: bool = False,
        return_kraft_err: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor | None, float]:
        """Exécute un bloc avec activation checkpointing si `grad_checkpoint=True`."""
        if (
            self.cfg.grad_checkpoint
            and self.training
            and torch.is_grad_enabled()
            and not return_kraft_err
        ):
            if return_scan_state:
                res3 = torch_checkpoint(blk.forward_ckpt_with_scan, st, x0, use_reentrant=False)
                assert isinstance(res3, tuple) and len(res3) == 3
                return res3[0], res3[1], res3[2], 0.0
            res2 = torch_checkpoint(blk.forward_ckpt_no_scan, st, x0, use_reentrant=False)
            assert isinstance(res2, tuple) and len(res2) == 2
            return res2[0], res2[1], None, 0.0
        return blk.forward(
            st,
            x0=x0,
            return_scan_state=return_scan_state,
            return_kraft_err=return_kraft_err,
        )

    def _run_macro(
        self,
        z_1: Tensor,
        *,
        r_steps: int,
        return_kraft_err: bool = False,
    ) -> tuple[Tensor, list[Tensor], Tensor | None, float]:
        """Exécute les `l_macro` couches avec `r_steps in {1, 2}`."""
        if int(z_1.shape[1]) == 0:
            return z_1, [], None, 0.0

        z_cur = z_1
        bal_per_layer: list[Tensor] = []
        s_macro_last: Tensor | None = None
        max_kraft = 0.0
        n_layers = len(self.macro_blocks)

        for r_idx in range(r_steps):
            use_ng = (
                self.cfg.detach_macro_pass0
                and self.cfg.use_x0_skip
                and r_steps == 2
                and r_idx == 0
                and self.training
            )
            ctx = torch.no_grad() if use_ng else contextlib.nullcontext()
            with ctx:
                is_final_pass = r_idx == r_steps - 1
                pass_bals: list[Tensor] = []
                for l_idx, blk in enumerate(self.macro_blocks):
                    assert isinstance(blk, SphericalVMFMonoidBlock)
                    need_scan = (
                        is_final_pass and (l_idx == n_layers - 1) and self.cfg.use_cross_read
                    )
                    z_cur, l_bal, s_scan, k_err = self._call_block(
                        blk,
                        z_cur,
                        z_1,
                        return_scan_state=need_scan,
                        return_kraft_err=return_kraft_err,
                    )
                    max_kraft = max(max_kraft, k_err)
                    if not use_ng:
                        pass_bals.append(l_bal)
                    if need_scan:
                        s_macro_last = s_scan
                if not use_ng:
                    if not bal_per_layer:
                        bal_per_layer = pass_bals
                    else:
                        bal_per_layer = [
                            0.5 * (prev + cur)
                            for prev, cur in zip(bal_per_layer, pass_bals, strict=True)
                        ]

        return z_cur, bal_per_layer, s_macro_last, max_kraft

    def _forward_trunk(
        self,
        token_ids: Tensor,
        *,
        r_steps: int,
        return_kraft_err: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float]:
        """Exécute le tronc `Enc + RG + Macro + Up + Cross + Dec` sans calculer `logits`."""
        x0 = st = normalize_spheres(self.emb(token_ids), self.cfg.n_heads, self.cfg.d_sphere)
        bal_terms: list[Tensor] = []
        max_kraft = 0.0

        for blk in self.enc_blocks:
            assert isinstance(blk, SphericalVMFMonoidBlock)
            st, l_bal, _, k_err = self._call_block(blk, st, x0, return_kraft_err=return_kraft_err)
            bal_terms.append(l_bal)
            max_kraft = max(max_kraft, k_err)
        x_enc = st

        z_1 = self.rg_down(x_enc)
        z_out, bal_macro_list, s_macro_last, k_err_m = self._run_macro(
            z_1, r_steps=r_steps, return_kraft_err=return_kraft_err
        )
        max_kraft = max(max_kraft, k_err_m)
        bal_terms.extend(bal_macro_list)

        x_dec_in = self.macro_up(x_enc, z_out)
        x_dec = self.cross_read(x_dec_in, s_macro_last) if self.cross_read is not None else x_dec_in

        for blk in self.dec_blocks:
            assert isinstance(blk, SphericalVMFMonoidBlock)
            x_dec, l_bal, _, k_err = self._call_block(
                blk, x_dec, x_dec_in, return_kraft_err=return_kraft_err
            )
            bal_terms.append(l_bal)
            max_kraft = max(max_kraft, k_err)

        l_bal_total = torch.stack(bal_terms).mean()
        l_jepa = self._compute_jepa_infonce(z_out, z_1)
        return x_dec, z_1, z_out, l_bal_total, l_jepa, max_kraft

    def forward_hidden(
        self,
        token_ids: Tensor,
        *,
        r_steps: int | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Retourne `(x_dec, l_jepa, l_bal)` sans jamais matérialiser `[B, T, V]`."""
        r_eff = self.cfg.r_steps if r_steps is None else int(r_steps)
        if r_eff not in (1, 2):
            raise ValueError(f"r_steps doit appartenir à {{1, 2}} (reçu {r_eff})")
        x_dec, _, _, l_bal_total, l_jepa, _ = self._forward_trunk(token_ids, r_steps=r_eff)
        return x_dec, l_jepa, l_bal_total

    def forward_with_aux(
        self,
        token_ids: Tensor,
        *,
        r_steps: int | None = None,
        return_kraft_err: bool = False,
        return_logits: bool = True,
    ) -> MetaV4Output:
        """Passe complète retournant logits (si `return_logits=True`), états et pertes."""
        r_eff = self.cfg.r_steps if r_steps is None else int(r_steps)
        if r_eff not in (1, 2):
            raise ValueError(f"r_steps doit appartenir à {{1, 2}} (reçu {r_eff})")

        x_dec, z_1, z_out, l_bal_total, l_jepa, max_kraft = self._forward_trunk(
            token_ids, r_steps=r_eff, return_kraft_err=return_kraft_err
        )
        logits = self.emit_logits(x_dec) if return_logits else x_dec.new_empty(0)
        return MetaV4Output(
            logits=logits,
            x_dec=x_dec,
            z_1=z_1,
            z_out=z_out,
            l_bal=l_bal_total,
            l_jepa=l_jepa,
            max_kraft_err=max_kraft,
        )

    def forward(
        self,
        token_ids: Tensor,
        *,
        r_steps: int | None = None,
        return_hidden: bool = False,
    ) -> Tensor:
        """Interface standard retournant `logits [B, T, V]` ou `x_dec [B, T, H, d_s]`."""
        out = self.forward_with_aux(token_ids, r_steps=r_steps, return_logits=not return_hidden)
        return out.x_dec if return_hidden else out.logits

    def compute_loss(
        self,
        input_ids: Tensor,
        targets: Tensor,
        *,
        use_exact_sam: bool = False,
        omega: float = 0.5,
        r_steps: int | None = None,
        use_cpp_sam: bool = True,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Perte totale `D5` : `L_CE/L_omega + lambda_jepa * L_jepa + lambda_bal * L_bal`."""
        out = self.forward_with_aux(input_ids, r_steps=r_steps)
        valid = targets.ne(-100)
        safe_targets = targets.clamp_min(0)
        log_probs = F.log_softmax(out.logits.float(), dim=-1)
        log_p_target = log_probs.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)

        valid_f = valid.float()
        l_ce = -(log_p_target * valid_f).sum() / valid_f.sum().clamp_min(1.0)

        aux_metrics: dict[str, Tensor] = {
            "l_ce": l_ce.detach(),
            "l_jepa": out.l_jepa.detach(),
            "l_bal": out.l_bal.detach(),
        }
        if use_exact_sam:
            q_target = exact_sam_batch_q(
                input_ids, safe_targets, self.vocab_size, use_cpp=use_cpp_sam
            )
            log_q_target = torch.log(q_target.clamp_min(1e-30))
            l_main, sam_aux = decoupled_omega_loss(
                log_p_target,
                log_q_target,
                omega=omega,
                mask=valid,
                use_triton=self.cfg.use_triton,
            )
            aux_metrics["l_omega"] = l_main.detach()
            aux_metrics["gamma_neural_mean"] = sam_aux["gamma_neural"].detach().mean()
        else:
            l_main = l_ce

        total = (
            l_main
            + float(self.cfg.lambda_jepa) * out.l_jepa.float()
            + float(self.cfg.lambda_bal) * out.l_bal.float()
        )
        return total, aux_metrics

    # ------------------------------------------------------------------------
    # Mode récurrent `O(1)` (`init_decode_states`, `step_decode`, `state_nbytes`)
    # ------------------------------------------------------------------------
    def init_decode_states(
        self,
        bsz: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        r_steps: int | None = None,
    ) -> MetaV4DecodeState:
        """Alloue un état `O(1)` plat quelle que soit la longueur `T` future."""
        r_eff = self.cfg.r_steps if r_steps is None else int(r_steps)
        if r_eff not in (1, 2):
            raise ValueError(f"r_steps doit appartenir à {{1, 2}} (reçu {r_eff})")
        wd = torch.float64 if dtype == torch.float64 else torch.float32
        h, ds, m = self.cfg.n_heads, self.cfg.d_sphere, self.cfg.n_slots

        enc_states = [
            blk.init_state(bsz, device, dtype)
            for blk in self.enc_blocks
            if isinstance(blk, SphericalVMFMonoidBlock)
        ]
        macro_r1 = [
            blk.init_state(bsz, device, dtype)
            for blk in self.macro_blocks
            if isinstance(blk, SphericalVMFMonoidBlock)
        ]
        macro_r2 = (
            [
                blk.init_state(bsz, device, dtype)
                for blk in self.macro_blocks
                if isinstance(blk, SphericalVMFMonoidBlock)
            ]
            if r_eff == 2
            else None
        )
        dec_states = [
            blk.init_state(bsz, device, dtype)
            for blk in self.dec_blocks
            if isinstance(blk, SphericalVMFMonoidBlock)
        ]
        return MetaV4DecodeState(
            enc_states=enc_states,
            macro_states_r1=macro_r1,
            macro_states_r2=macro_r2,
            dec_states=dec_states,
            prev_even_x_enc=torch.zeros((bsz, h, ds), device=device, dtype=dtype),
            last_z_macro_out=torch.zeros((bsz, h, ds), device=device, dtype=dtype),
            macro_snapshot=torch.zeros((bsz, h, m, 2 * ds + 1), device=device, dtype=wd),
            has_macro_snapshot=False,
            step_idx=0,
        )

    def state_nbytes(self, state: MetaV4DecodeState) -> int:
        """Mesure exacte en octets de tous les tenseurs de l'état de décodage `O(1)`."""
        total = (
            _tensor_nbytes(state.prev_even_x_enc)
            + _tensor_nbytes(state.last_z_macro_out)
            + _tensor_nbytes(state.macro_snapshot)
        )
        for st in state.enc_states:
            total += _layer_state_nbytes(st)
        for st in state.macro_states_r1:
            total += _layer_state_nbytes(st)
        if state.macro_states_r2 is not None:
            for st in state.macro_states_r2:
                total += _layer_state_nbytes(st)
        for st in state.dec_states:
            total += _layer_state_nbytes(st)
        return total

    def step_decode(
        self,
        token_id: Tensor,
        state: MetaV4DecodeState,
        *,
        r_steps: int | None = None,
    ) -> tuple[Tensor, Tensor, MetaV4DecodeState]:
        """Pas autorégressif `O(1)` VRAM avec parité algébrique `chunk == step`."""
        r_eff = self.cfg.r_steps if r_steps is None else int(r_steps)
        if r_eff == 2 and state.macro_states_r2 is None:
            raise ValueError("État alloué avec r_steps=1 mais step_decode appelé avec r_steps=2")

        t = state.step_idx
        x0 = st = normalize_spheres(self.emb(token_id), self.cfg.n_heads, self.cfg.d_sphere)

        new_enc: list[MonoidLayerDecodeState] = []
        for idx, blk in enumerate(self.enc_blocks):
            assert isinstance(blk, SphericalVMFMonoidBlock)
            st, nst = blk.step_decode(st, state.enc_states[idx], x0=x0)
            new_enc.append(nst)
        x_enc = st

        next_snapshot = state.macro_snapshot
        next_has_snapshot = state.has_macro_snapshot

        if t % 2 == 0:
            new_prev_even = x_enc.detach()
            new_z_macro_out = state.last_z_macro_out
            new_macro_r1 = state.macro_states_r1
            new_macro_r2 = state.macro_states_r2
        else:
            k_macro = t // 2
            z_1 = self.rg_down.step(state.prev_even_x_enc, x_enc)
            z_cur = z_1
            new_macro_r1 = []
            for idx, blk in enumerate(self.macro_blocks):
                assert isinstance(blk, SphericalVMFMonoidBlock)
                z_cur, nst = blk.step_decode(z_cur, state.macro_states_r1[idx], x0=z_1)
                new_macro_r1.append(nst)

            if r_eff == 2:
                assert state.macro_states_r2 is not None
                new_macro_r2_list: list[MonoidLayerDecodeState] = []
                for idx, blk in enumerate(self.macro_blocks):
                    assert isinstance(blk, SphericalVMFMonoidBlock)
                    z_cur, nst = blk.step_decode(z_cur, state.macro_states_r2[idx], x0=z_1)
                    new_macro_r2_list.append(nst)
                new_macro_r2 = new_macro_r2_list
                last_macro_st = new_macro_r2_list[-1]
            else:
                new_macro_r2 = state.macro_states_r2
                last_macro_st = new_macro_r1[-1]

            new_prev_even = state.prev_even_x_enc
            new_z_macro_out = z_cur
            if self.cfg.use_cross_read and (k_macro + 1) % self.cfg.chunk_size == 0:
                next_snapshot = last_macro_st.s_mem_b1
                next_has_snapshot = True

        x_dec_in = x_enc if t == 0 else self.macro_up.step(x_enc, new_z_macro_out, parity=t % 2)
        # state.has_macro_snapshot n'est True qu'à partir de t >= 2*C (aligné sur S_macro[b_m - 1])
        x_dec = (
            self.cross_read.step(x_dec_in, state.macro_snapshot)
            if (self.cross_read is not None and state.has_macro_snapshot)
            else x_dec_in
        )

        new_dec: list[MonoidLayerDecodeState] = []
        for idx, blk in enumerate(self.dec_blocks):
            assert isinstance(blk, SphericalVMFMonoidBlock)
            x_dec, nst = blk.step_decode(x_dec, state.dec_states[idx], x0=x_dec_in)
            new_dec.append(nst)

        logits = self.emit_logits(x_dec)
        next_state = MetaV4DecodeState(
            enc_states=new_enc,
            macro_states_r1=new_macro_r1,
            macro_states_r2=new_macro_r2,
            dec_states=new_dec,
            prev_even_x_enc=new_prev_even,
            last_z_macro_out=new_z_macro_out,
            macro_snapshot=next_snapshot,
            has_macro_snapshot=next_has_snapshot,
            step_idx=t + 1,
        )
        return logits, x_dec, next_state
