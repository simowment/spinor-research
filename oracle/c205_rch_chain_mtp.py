r"""C205 — Ablations architecturales Tour 55 (`RCH-MSGDN` & `TiedChainMTP`, 1 variable à la fois).

Implémente et évalue en strict 1-variable face à `B0 = UCLM_C193` (`|V| = 256`, `Kraft = 1.0`,
`100 %` des octets traversent `embed+PY5`, encodeur fin `L_E=1`, décodeur fin `L_D=1`, mémoire
`Ark-vMF` `M_t`, et boucle autonome `R`) :
  - `C205a_RCH_MSGDN` (`AU-Net` `2506.14761` / `Hourglass` `2110.13711` adaptés à `MS-GDN`) :
    sablier causal résiduel `P=4` confiné aux couches médianes `enc_layers[1 : L-1]` avec
    downsampling/upsampling 2D `[S, S]` (`Muon2D`), décalage causal strict `1` bloc `v_{m-1}`,
    support exact de `T % 4 != 0` (ex. `T=511`) sans graph break `torch.compile`, et parité
    streaming `T=1`.
  - `C205b_TiedChainMTP` (`DeepSeek-V3` `2412.19437` / `NextLat` `2511.05963` adaptés) :
    remplace les `3` têtes `MTP` indépendantes par `1` opérateur partagé `W_mtp` (`-2 S^2` params)
    déroulé causalement sur `k=4` conditionné par `E[b_{t+j-1}]` (`0 %` surcoût inférence).

Commandes :
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c205_rch_chain_mtp.py --n0-only
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c205_rch_chain_mtp.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch._dynamo as dynamo
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT))

from oracle.c73_gdn_muon_prose import Muon2D
from oracle.c185_msshkda import MSSHKDALayer
from oracle.c189_lang_bench import (
    BYTE_VOCAB_SIZE,
    VAL_BYTE_CUTOFF,
    VALID_CORPUS_PATH,
    LangForwardOutput,
    LangMemoryEpisode,
    LangP6Episode,
    bytes_to_tensor,
    evaluate_suite_a_compression,
    evaluate_suite_b_p8_b7,
    evaluate_suite_d_p6_vnm,
    generate_lang_memory_episodes,
    generate_lang_p6_episodes,
)
from oracle.c191_uclm_gpu_scale import (
    CompactLODOPitmanYor,
    MTPForwardOutput,
    compute_mtp_loss_tensors,
)
from oracle.c193_frontier_arena import (
    D_NUM,
    TRAIN_MULTIDOMAIN_DIR,
    WIKITEXT_TEST_PATH,
    BoundedLODOPitmanYor,
    MultiDomainShardSampler,
    UCLMC193MemoryState,
    UCLMC193Model,
    _load_reference_pairs,
    _load_windows_from_bytes,
    _run_msshkda_layer_causal,
    build_c193_param_groups,
    count_active_and_total_params,
    evaluate_reference_bpc_benchmark,
)
from oracle.c203_lossless_speedup import _run_msshkda_layer_fused_c16

_RCH_PATCH: int = 4
RESULTS_OUT_PATH: Path = ROOT / "experiments" / "research" / "results" / "c205_rch_chain_mtp.json"


# =============================================================================
# 1. État causal C205 & Modèle unifié (`B0`, `C205a_RCH`, `C205b_ChainMTP`)
# =============================================================================


@dataclass(frozen=True)
class C205MemoryState:
    """État causal immuable de `C205UCLMModel` (ajout `O(S)` pour streaming `RCH` `T=1`)."""

    core_state: UCLMC193MemoryState
    rch_pending: Tensor  # [B, r_len, S], 0 <= r_len <= 3
    rch_last_v: Tensor  # [B, 1, S]


class C205UCLMModel(nn.Module):
    """Variantes 1-variable `C205` : `base` (`B0`), `rch` (`RCH-MSGDN`), ou `chain_mtp` (`TiedChainMTP`)."""

    def __init__(
        self,
        variant: str,
        s_width: int = 64,
        n_enc_layers: int = 4,
        py5_memory: CompactLODOPitmanYor | None = None,
        use_py5: bool = True,
        mtp_k: int = 4,
        use_fused_c203: bool = False,
    ) -> None:
        super().__init__()
        assert variant in ("base", "rch", "chain_mtp"), f"Variante inconnue: {variant}"
        assert s_width % _RCH_PATCH == 0, f"s_width={s_width} doit être divisible par 4"
        assert n_enc_layers >= 4, f"RCH exige n_enc_layers >= 4 (reçu {n_enc_layers})"

        self.variant = variant
        self.s_width = int(s_width)
        self.n_enc_layers = int(n_enc_layers)
        self.d_sub = self.s_width // _RCH_PATCH
        self.use_fused_c203 = bool(use_fused_c203)

        self.core = UCLMC193Model(
            s_width=self.s_width,
            n_enc_layers=self.n_enc_layers,
            py5_memory=py5_memory,
            use_living_mem=True,
            use_py5=use_py5,
            mtp_k=mtp_k,
        )

        # Paramètres `C205a` (`RCH-MSGDN`, 2D dans `Muon2D`, `LN` + `g_rch_coarse` dans `AdamW`)
        self.ln_rch_down: nn.LayerNorm | None = None
        self.w_rch_down: nn.Linear | None = None
        self.ln_rch_up: nn.LayerNorm | None = None
        self.w_rch_up: nn.Linear | None = None
        self.g_rch_coarse: nn.Parameter | None = None
        if self.variant == "rch":
            self.ln_rch_down = nn.LayerNorm(self.s_width)
            self.w_rch_down = nn.Linear(self.s_width, self.s_width, bias=False)
            self.ln_rch_up = nn.LayerNorm(self.s_width)
            self.w_rch_up = nn.Linear(self.s_width, self.s_width, bias=False)
            nn.init.orthogonal_(self.w_rch_down.weight)
            nn.init.orthogonal_(self.w_rch_up.weight)
            self.g_rch_coarse = nn.Parameter(torch.full((self.s_width,), math.atanh(0.10)))

        # Paramètres `C205b` (`TiedChainMTP`, remplace les 3 têtes indépendantes par 1 opérateur)
        self.w_mtp_chain: nn.Linear | None = None
        self.ln_mtp_in: nn.LayerNorm | None = None
        self.ln_mtp_emb: nn.LayerNorm | None = None
        self.ln_mtp_out: nn.LayerNorm | None = None
        if self.variant == "chain_mtp":
            self.core.mtp_projs = nn.ModuleList()
            self.core.mtp_lns = nn.ModuleList()
            self.w_mtp_chain = nn.Linear(self.s_width, self.s_width, bias=False)
            nn.init.orthogonal_(self.w_mtp_chain.weight, gain=0.2)
            self.ln_mtp_in = nn.LayerNorm(self.s_width)
            self.ln_mtp_emb = nn.LayerNorm(self.s_width)
            self.ln_mtp_out = nn.LayerNorm(self.s_width)

    def attach_py5(self, py5_memory: CompactLODOPitmanYor | None) -> None:
        """Attache une table CSR `CompactLODOPitmanYor` partagée."""
        self.core.attach_py5(py5_memory)

    def init_memory(self, batch_size: int, device: torch.device) -> C205MemoryState:
        """Initialise un état causal vierge `C205MemoryState`."""
        bsz = max(1, int(batch_size))
        return C205MemoryState(
            core_state=self.core.init_memory(bsz, device),
            rch_pending=torch.zeros((bsz, 0, self.s_width), dtype=torch.float32, device=device),
            rch_last_v=torch.zeros((bsz, 1, self.s_width), dtype=torch.float32, device=device),
        )

    def _run_layer(
        self, layer: MSSHKDALayer, x: Tensor, state: Tensor | None, chunk_size: int | None
    ) -> tuple[Tensor, Tensor]:
        """Exécute `MSSHKDALayer` (standard `c193` ou noyau fusionné `c203`)."""
        if self.use_fused_c203 and (chunk_size is None or chunk_size == 16):
            return _run_msshkda_layer_fused_c16(layer, x, state=state)
        return _run_msshkda_layer_causal(layer, x, state=state, chunk_size=chunk_size)

    def _run_rch_encoder(
        self,
        h_in: Tensor,
        mem_state: C205MemoryState,
    ) -> tuple[Tensor, tuple[Tensor, ...], Tensor, Tensor]:
        """Exécute le sablier `RCH-MSGDN` (`P=4`, `T%4!=0` et `T=1` exacts, `0` fuite future)."""
        assert (
            self.ln_rch_down is not None
            and self.w_rch_down is not None
            and self.ln_rch_up is not None
            and self.w_rch_up is not None
            and self.g_rch_coarse is not None
        )
        bsz, t_len, s_w = h_in.shape
        dtype = h_in.dtype
        enc_st = mem_state.core_state.enc_states

        # 1) Couche fine d'entrée L_E = 1 (100 % des octets)
        ly_in = self.core.enc_layers[0]
        assert isinstance(ly_in, MSSHKDALayer)
        h_e, st_in = self._run_layer(ly_in, h_in, enc_st[0], chunk_size=None)

        # 2) Tampon causal P=4 pour support exact de `T % 4 != 0` (ex. T=511) & `T=1` streaming
        r_len = int(mem_state.rch_pending.shape[1])
        h_buf = torch.cat([mem_state.rch_pending.to(dtype=dtype), h_e], dim=1) if r_len > 0 else h_e
        l_buf = r_len + t_len
        n_full = l_buf // _RCH_PATCH
        full_len = n_full * _RCH_PATCH
        rem = l_buf - full_len

        w_up_view = self.w_rch_up.weight.to(dtype=dtype).view(s_w, _RCH_PATCH, self.d_sub)
        next_coarse: list[Tensor] = []
        if n_full > 0:
            h_full = h_buf[:, :full_len, :].view(bsz, n_full, _RCH_PATCH, s_w)
            h_dn = self.ln_rch_down(h_full)
            w_dn_view = self.w_rch_down.weight.to(dtype=dtype).view(_RCH_PATCH, self.d_sub, s_w)
            u_coarse = torch.einsum("pds,bmps->bmpd", w_dn_view, h_dn).reshape(bsz, n_full, s_w)

            v_cur = u_coarse
            c_chunk = max(16, self.core.chunk_size // _RCH_PATCH)
            for idx in range(1, self.n_enc_layers - 1):
                ly_c = self.core.enc_layers[idx]
                assert isinstance(ly_c, MSSHKDALayer)
                v_cur, st_c = self._run_layer(ly_c, v_cur, enc_st[idx], chunk_size=c_chunk)
                next_coarse.append(st_c)

            last_v_prev = mem_state.rch_last_v.to(dtype=dtype)
            v_shifted = torch.cat([last_v_prev, v_cur[:, :-1, :]], dim=1)
            next_last_v = v_cur[:, -1:, :].float()

            v_tilde = self.ln_rch_up(v_shifted).view(bsz, n_full, _RCH_PATCH, self.d_sub)
            c_full = torch.einsum("spd,bmpd->bmps", w_up_view, v_tilde).reshape(bsz, full_len, s_w)
            if rem > 0:
                v_tail_tilde = self.ln_rch_up(next_last_v.to(dtype=dtype)).view(
                    bsz, _RCH_PATCH, self.d_sub
                )
                c_tail = torch.einsum(
                    "spd,bpd->bps", w_up_view[:, :rem, :], v_tail_tilde[:, :rem, :]
                )
                c_buf = torch.cat([c_full, c_tail], dim=1)
            else:
                c_buf = c_full
        else:
            # L_buf < 4 (streaming T=1) : aucun bloc complet -> état grossier inchangé (`0` FLOP)
            for idx in range(1, self.n_enc_layers - 1):
                prev_st = enc_st[idx]
                if prev_st is None:
                    ly_c = self.core.enc_layers[idx]
                    assert isinstance(ly_c, MSSHKDALayer)
                    prev_st = torch.zeros(
                        (bsz, ly_c.n_heads, ly_c.head_dim, ly_c.head_dim),
                        dtype=torch.float32,
                        device=h_in.device,
                    )
                next_coarse.append(prev_st)
            next_last_v = mem_state.rch_last_v.float()
            v_tail_tilde = self.ln_rch_up(next_last_v.to(dtype=dtype)).view(
                bsz, _RCH_PATCH, self.d_sub
            )
            c_buf = torch.einsum(
                "spd,bpd->bps", w_up_view[:, :l_buf, :], v_tail_tilde[:, :l_buf, :]
            )

        c_out = c_buf[:, r_len:, :]
        g_c = torch.tanh(self.g_rch_coarse).to(dtype=dtype).view(1, 1, s_w)
        h_merge = h_e + g_c * c_out

        # Couche fine de sortie L_D = 1 (100 % des octets)
        ly_out = self.core.enc_layers[-1]
        assert isinstance(ly_out, MSSHKDALayer)
        h_enc, st_out = self._run_layer(ly_out, h_merge, enc_st[-1], chunk_size=None)
        next_pending = h_buf[:, full_len:, :].float()
        return h_enc, (st_in, *next_coarse, st_out), next_pending, next_last_v

    def _encode_sequence(
        self,
        byte_seq: Tensor,
        mem_state: C205MemoryState,
        num_feats: Tensor | None,
        prior_probs: Tensor | None,
        prior_meta: Tensor | None,
        py5_keep_mask: Tensor | None,
        update_tails: bool,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        tuple[Tensor, ...],
        Tensor,
        Tensor,
        Tensor | None,
        Tensor | None,
        tuple[bytes, ...],
    ]:
        """Encode 100 % des octets via `embed+PY5` puis `MS-GDN` standard ou `RCH-MSGDN`."""
        core_st = mem_state.core_state
        if (
            self.core.use_py5
            and self.core.py5_memory is not None
            and (prior_probs is None or prior_meta is None)
        ):
            prior_probs, prior_meta = self.core.py5_memory.predict_batch_readonly(
                byte_seq, core_st.tail_bytes, lodo_subtract=False
            )
        prev_in = torch.cat([core_st.last_byte, byte_seq[:, :-1].long()], dim=1)
        h, s_rot, next_rot = self.core._embed_with_engram(
            prev_in,
            num_feats,
            core_st.rot_state,
            prior_probs,
            prior_meta,
            py5_keep_mask=py5_keep_mask,
        )

        if self.variant == "rch":
            h_enc, next_enc_states, next_pending, next_last_v = self._run_rch_encoder(h, mem_state)
        else:
            next_states_list: list[Tensor] = []
            h_cur = h
            for idx, layer in enumerate(self.core.enc_layers):
                assert isinstance(layer, MSSHKDALayer)
                h_cur, st_out = self._run_layer(layer, h_cur, core_st.enc_states[idx], None)
                next_states_list.append(st_out)
            h_enc = h_cur
            next_enc_states = tuple(next_states_list)
            next_pending = mem_state.rch_pending
            next_last_v = mem_state.rch_last_v

        h_addr = self.core._build_address_state(h_enc, s_rot)
        if update_tails:
            arr = byte_seq.detach().cpu().numpy().astype(np.uint8)
            new_tails = tuple(
                (core_st.tail_bytes[b] + arr[b].tobytes())[-self.core.py5_max_order :]
                for b in range(int(arr.shape[0]))
            )
        else:
            new_tails = core_st.tail_bytes

        return (
            h_enc,
            h_addr,
            prev_in,
            next_rot,
            next_enc_states,
            next_pending,
            next_last_v,
            prior_probs,
            prior_meta,
            new_tails,
        )

    def _compute_chain_mtp_loss(self, hf: Tensor, targets: Tensor) -> Tensor:
        """Perte causale `TiedChainMTP` (`k=4`, `[:, :T-j]`, pondérée `(1/k) * mean`)."""
        assert (
            self.w_mtp_chain is not None
            and self.ln_mtp_in is not None
            and self.ln_mtp_emb is not None
            and self.ln_mtp_out is not None
        )
        t_len = int(targets.shape[1])
        k_total = self.core.mtp_k
        if k_total <= 1 or t_len <= 1:
            return torch.zeros((), dtype=torch.float32, device=hf.device)

        dev = hf.device
        e_tgt = self.core.emb(targets.long()).to(dtype=hf.dtype)
        h_cur = hf
        aux_terms: list[Tensor] = []
        emb_w_f = self.core.emb.weight[:BYTE_VOCAB_SIZE].float()
        bias_f = self.core.head_bias.float()

        for j in range(1, k_total):
            if t_len <= j:
                continue
            h_prev = h_cur[:, :-1, :]
            e_prev = e_tgt[:, j - 1 : t_len - 1, :]
            z_in = self.ln_mtp_in(h_prev) + self.ln_mtp_emb(e_prev)
            h_next = self.ln_mtp_out(h_prev + self.w_mtp_chain(F.silu(z_in)))
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                lg_j = F.linear(h_next.float(), emb_w_f, bias_f)
                aux_terms.append(
                    F.cross_entropy(lg_j.reshape(-1, BYTE_VOCAB_SIZE), targets[:, j:].reshape(-1))
                )
            h_cur = h_next

        if not aux_terms:
            return torch.zeros((), dtype=torch.float32, device=dev)
        return (1.0 / float(k_total)) * torch.stack(aux_terms).mean()

    def _compute_chain_mtp_logits(self, hf: Tensor, targets: Tensor) -> tuple[Tensor, ...]:
        """Retourne les tenseurs logits `(k-1)` de `TiedChainMTP` pour audit de fuite causale `N0`."""
        assert (
            self.w_mtp_chain is not None
            and self.ln_mtp_in is not None
            and self.ln_mtp_emb is not None
            and self.ln_mtp_out is not None
        )
        t_len = int(targets.shape[1])
        e_tgt = self.core.emb(targets.long()).to(dtype=hf.dtype)
        h_cur = hf
        outs: list[Tensor] = []
        emb_w_f = self.core.emb.weight[:BYTE_VOCAB_SIZE].float()
        bias_f = self.core.head_bias.float()
        for j in range(1, self.core.mtp_k):
            if t_len <= j:
                break
            h_prev = h_cur[:, :-1, :]
            e_prev = e_tgt[:, j - 1 : t_len - 1, :]
            z_in = self.ln_mtp_in(h_prev) + self.ln_mtp_emb(e_prev)
            h_next = self.ln_mtp_out(h_prev + self.w_mtp_chain(F.silu(z_in)))
            outs.append(F.linear(h_next.float(), emb_w_f, bias_f))
            h_cur = h_next
        return tuple(outs)

    def _forward_prose_train_loss(
        self,
        byte_seq: Tensor,
        prior_probs: Tensor | None,
        prior_meta: Tensor | None,
        n_loops: int,
        num_feats: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Passe d'entraînement compilable (`[1, 0]` même sur `T=511`) -> `(loss_total, loss_step1)`."""
        bsz = int(byte_seq.shape[0])
        dev = byte_seq.device
        st0 = self.init_memory(bsz, dev)
        py5_keep_mask: Tensor | None = None
        if self.training and self.core.use_py5 and self.core.py5_dropout > 0.0:
            py5_keep_mask = (torch.rand((bsz, 1, 1), device=dev) >= self.core.py5_dropout).float()

        h_enc, h_addr, prev_in, _, _, _, _, p_p, p_m, _ = self._encode_sequence(
            byte_seq, st0, num_feats, prior_probs, prior_meta, py5_keep_mask, update_tails=False
        )
        k1_all, k2_all, v_all, _, lw_causal = self.core._causal_memory_update_vectorized(
            h_enc, h_addr, prev_in, None, collect_snapshots=True
        )
        h_out, z_proj_f, p_miss, p_conf, p_alive = self.core._run_autonomous_loop(
            h_enc, h_addr, k1_all, k2_all, v_all, lw_causal, n_loops=n_loops
        )
        hf = self.core.ln_f(h_out)
        logits = self.core._compute_logits_from_loop(
            hf, z_proj_f, p_miss, p_conf, p_alive, p_p, p_m, py5_keep_mask
        )
        if self.variant == "chain_mtp":
            loss_1 = F.cross_entropy(logits.reshape(-1, BYTE_VOCAB_SIZE), byte_seq.reshape(-1))
            loss_tot = loss_1 + self._compute_chain_mtp_loss(hf, byte_seq)
            return loss_tot, loss_1

        mtp_lg = self.core._compute_mtp_logits(hf)
        return compute_mtp_loss_tensors(logits, mtp_lg, byte_seq)

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: C205MemoryState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
    ) -> C205MemoryState:
        """Ingère `byte_seq` causalement dans `C205MemoryState` (`causal_split == 0.0`)."""
        _ = n_loops
        if int(byte_seq.shape[1]) == 0:
            return memory_state
        (
            h_enc,
            h_addr,
            prev_in,
            next_rot,
            next_states,
            next_pending,
            next_last_v,
            _,
            _,
            new_tails,
        ) = self._encode_sequence(
            byte_seq, memory_state, num_feats, None, None, None, update_tails=True
        )
        k1_all, k2_all, v_all, lw_final, _ = self.core._causal_memory_update_vectorized(
            h_enc, h_addr, prev_in, memory_state.core_state, collect_snapshots=False
        )
        next_core = UCLMC193MemoryState(
            rot_state=next_rot,
            enc_states=next_states,
            last_byte=byte_seq[:, -1:].long(),
            last_h=h_addr[:, -1, :].float(),
            tail_bytes=new_tails,
            keys_1=k1_all,
            keys_2=k2_all,
            vals=v_all,
            log_weights=lw_final,
            lemma_entries=memory_state.core_state.lemma_entries,
        )
        return C205MemoryState(
            core_state=next_core,
            rch_pending=next_pending,
            rch_last_v=next_last_v,
        )

    def forward_with_mtp(
        self,
        byte_seq: Tensor,
        memory_state: C205MemoryState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
        *,
        compute_mtp: bool = False,
    ) -> MTPForwardOutput[C205MemoryState]:
        """Passe causale complète (`Kraft = 1.0`, `0 %` coût `chain_mtp` quand `compute_mtp=False`)."""
        if int(byte_seq.shape[1]) == 0:
            bsz = int(byte_seq.shape[0])
            empty = torch.zeros(
                (bsz, 0, BYTE_VOCAB_SIZE), dtype=torch.float32, device=byte_seq.device
            )
            return MTPForwardOutput(
                step1=LangForwardOutput(logits=empty, probs=empty, memory_state=memory_state),
                mtp_logits=(),
            )
        h_enc, h_addr, prev_in, _, _, _, _, p_p, p_m, _ = self._encode_sequence(
            byte_seq, memory_state, num_feats, None, None, None, update_tails=False
        )
        k1_all, k2_all, v_all, _, lw_causal = self.core._causal_memory_update_vectorized(
            h_enc, h_addr, prev_in, memory_state.core_state, collect_snapshots=True
        )
        h_out, z_proj_f, p_miss, p_conf, p_alive = self.core._run_autonomous_loop(
            h_enc, h_addr, k1_all, k2_all, v_all, lw_causal, n_loops=n_loops
        )
        hf = self.core.ln_f(h_out)
        logits = self.core._compute_logits_from_loop(
            hf, z_proj_f, p_miss, p_conf, p_alive, p_p, p_m, None
        )
        probs = F.softmax(logits, dim=-1)
        if not compute_mtp:
            mtp_lg: tuple[Tensor, ...] = ()
        elif self.variant == "chain_mtp":
            mtp_lg = self._compute_chain_mtp_logits(hf, byte_seq)
        else:
            mtp_lg = self.core._compute_mtp_logits(hf)
        return MTPForwardOutput(
            step1=LangForwardOutput(logits=logits, probs=probs, memory_state=memory_state),
            mtp_logits=mtp_lg,
        )

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: C205MemoryState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
    ) -> LangForwardOutput[C205MemoryState]:
        """Évalue `P(b_t | b_{<t})` conformément à `LangMemProtocol`."""
        return self.forward_with_mtp(
            byte_seq, memory_state, n_loops=n_loops, num_feats=num_feats, compute_mtp=False
        ).step1


# =============================================================================
# 2. Invariants N0 complets (`--n0-only`, 0 mock)
# =============================================================================


def _permute_bytes(raw: bytes, perm: Sequence[int]) -> bytes:
    return bytes(perm[b] for b in raw)


def verify_c205_n0_invariants(seed: int = 205) -> dict[str, object]:
    """Vérifie tous les invariants `N0` sur `base`, `rch` (`T=37`, `T=511`, `T=1`), et `chain_mtp`."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    dev = torch.device("cpu")
    sample_tr = (
        VALID_CORPUS_PATH.read_bytes()[:65536] if VALID_CORPUS_PATH.exists() else b"Bonjour " * 512
    )
    py5_raw = CompactLODOPitmanYor.from_bytes(sample_tr, max_order=5, discount=0.72)

    m_base = C205UCLMModel("base", s_width=64, n_enc_layers=4, py5_memory=py5_raw).to(dev).eval()
    m_rch = C205UCLMModel("rch", s_width=64, n_enc_layers=4, py5_memory=py5_raw).to(dev).eval()
    m_chain = (
        C205UCLMModel("chain_mtp", s_width=64, n_enc_layers=4, py5_memory=py5_raw).to(dev).eval()
    )

    p_b, _ = count_active_and_total_params(m_base)
    p_r, _ = count_active_and_total_params(m_rch)
    p_c, _ = count_active_and_total_params(m_chain)

    # Routage Muon2D exact (`core` partitionné sans préfixe `"core."` + `w_rch_*` / `w_mtp_chain`)
    _, _, _, mu_names_base, _ = build_c193_param_groups(m_base.core, lr=1e-3, weight_decay=0.01)
    mu_p_rch, _, _, mu_names_r, _ = _build_c205_param_groups(m_rch, lr=1e-3, weight_decay=0.01)
    assert len(mu_p_rch) == len(mu_names_base) + 2, f"w_rch_* attendus dans Muon2D: {mu_names_r}"
    assert "w_rch_down.weight" in mu_names_r and "w_rch_up.weight" in mu_names_r
    _, _, _, mu_names_c, _ = _build_c205_param_groups(m_chain, lr=1e-3, weight_decay=0.01)
    assert "w_mtp_chain.weight" in mu_names_c

    probe_b = (b"Dans ce dossier, l'agent examine la loi de conservation de l'energie.\n" * 8)[:511]
    probe_t = bytes_to_tensor(probe_b, dev)
    num_zero = torch.zeros((1, len(probe_b), D_NUM), dtype=torch.float32, device=dev)

    max_kraft = 0.0
    max_split_37 = 0.0
    max_split_511 = 0.0
    max_stream_t1 = 0.0
    max_leak = 0.0
    max_num_zero = 0.0

    with torch.inference_mode():
        for mdl in (m_base, m_rch, m_chain):
            o_511 = mdl.score_bytes(probe_t, mdl.init_memory(1, dev), n_loops=2)
            max_kraft = max(max_kraft, float((o_511.probs.sum(dim=-1) - 1.0).abs().max().item()))

            # Split arbitraire non multiple de 4 (`split_k=37` sur préfixe `129`, et `split_k=255` sur `511`)
            p129 = probe_t[:, :129]
            o_129 = mdl.score_bytes(p129, mdl.init_memory(1, dev), n_loops=2)
            st_37 = mdl.ingest_context(p129[:, :37], mdl.init_memory(1, dev), n_loops=2)
            o_37 = mdl.score_bytes(p129[:, 37:], st_37, n_loops=2)
            max_split_37 = max(
                max_split_37, float((o_129.probs[:, 37:] - o_37.probs).abs().max().item())
            )

            st_255 = mdl.ingest_context(probe_t[:, :255], mdl.init_memory(1, dev), n_loops=2)
            o_255 = mdl.score_bytes(probe_t[:, 255:], st_255, n_loops=2)
            max_split_511 = max(
                max_split_511, float((o_511.probs[:, 255:] - o_255.probs).abs().max().item())
            )

            # Streaming octet par octet (`T=1`) sur les 21 premiers octets
            p21 = probe_t[:, :21]
            o_21 = mdl.score_bytes(p21, mdl.init_memory(1, dev), n_loops=2)
            st_s = mdl.init_memory(1, dev)
            for t in range(21):
                o_t = mdl.score_bytes(p21[:, t : t + 1], st_s, n_loops=2)
                max_stream_t1 = max(
                    max_stream_t1, float((o_21.probs[:, t : t + 1] - o_t.probs).abs().max().item())
                )
                st_s = mdl.ingest_context(p21[:, t : t + 1], st_s, n_loops=2)

            # Fuite future & num_zero
            flip_t = probe_t.clone()
            flip_t[:, 37:] = (flip_t[:, 37:] + 13) % 256
            o_flip = mdl.score_bytes(flip_t, mdl.init_memory(1, dev), n_loops=2)
            max_leak = max(
                max_leak, float((o_511.probs[:, :37] - o_flip.probs[:, :37]).abs().max().item())
            )

            o_num0 = mdl.score_bytes(
                probe_t, mdl.init_memory(1, dev), n_loops=2, num_feats=num_zero
            )
            max_num_zero = max(max_num_zero, float((o_511.probs - o_num0.probs).abs().max().item()))

        # Fuite future spécifique à `TiedChainMTP` sur `[:, :cut - j]`
        cut = 37
        p_a = probe_t[:, :64]
        p_b_seq = p_a.clone()
        p_b_seq[:, cut:] = (p_b_seq[:, cut:] + 17) % 256
        out_a = m_chain.forward_with_mtp(
            p_a, m_chain.init_memory(1, dev), n_loops=2, compute_mtp=True
        )
        out_b = m_chain.forward_with_mtp(
            p_b_seq, m_chain.init_memory(1, dev), n_loops=2, compute_mtp=True
        )
        mtp_leak = 0.0
        for idx, (la, lb) in enumerate(zip(out_a.mtp_logits, out_b.mtp_logits, strict=True)):
            j = idx + 1
            mtp_leak = max(
                mtp_leak, float((la[:, : cut - j] - lb[:, : cut - j]).abs().max().item())
            )

    assert max_kraft <= 1e-6, f"Kraft err: {max_kraft}"
    assert max_split_37 < 1e-5, f"Split T=37 err: {max_split_37}"
    assert max_split_511 < 1e-5, f"Split T=511 err: {max_split_511}"
    assert max_stream_t1 < 1e-5, f"Stream T=1 err: {max_stream_t1}"
    assert max_leak == 0.0 and mtp_leak == 0.0, f"Leak: {max_leak}, mtp_leak={mtp_leak}"
    assert max_num_zero == 0.0, f"Num zero err: {max_num_zero}"

    # Bijection 256 sur `rch` et `chain_mtp`
    rng = np.random.default_rng(seed)
    perm = [int(x) for x in rng.permutation(BYTE_VOCAB_SIZE)]
    perm_t = torch.tensor(perm, dtype=torch.long, device=dev)
    inv_t = torch.argsort(perm_t)
    py5_perm = CompactLODOPitmanYor.from_bytes(
        _permute_bytes(sample_tr, perm), max_order=5, discount=0.72
    )
    probe_perm_t = bytes_to_tensor(_permute_bytes(probe_b[:129], perm), dev)
    max_bij = 0.0
    for var_name, mdl_orig in (("rch", m_rch), ("chain_mtp", m_chain)):
        m_perm = C205UCLMModel(var_name, s_width=64, n_enc_layers=4, py5_memory=py5_perm).to(dev)
        m_perm.load_state_dict(mdl_orig.state_dict())
        with torch.no_grad():
            m_perm.core.emb.weight[:BYTE_VOCAB_SIZE].copy_(mdl_orig.core.emb.weight[inv_t])
            m_perm.core.head_bias[:BYTE_VOCAB_SIZE].copy_(mdl_orig.core.head_bias[inv_t])
        m_perm.eval()
        with torch.inference_mode():
            o1 = mdl_orig.score_bytes(probe_t[:, :129], mdl_orig.init_memory(1, dev), n_loops=2)
            o2 = m_perm.score_bytes(probe_perm_t, m_perm.init_memory(1, dev), n_loops=2)
        max_bij = max(max_bij, float((o1.probs - o2.probs[..., perm_t]).abs().max().item()))
    assert max_bij <= 1e-5, f"Bijection 256 err: {max_bij}"

    # `dynamo.explain == [1, 0]` en fp32 & bf16 sur `T=256` ET `T=511` (`T % 4 != 0`!)
    dynamo_res: dict[str, list[int]] = {}
    for var_name, mdl_tr in (("rch", m_rch), ("chain_mtp", m_chain)):
        mdl_tr.train()
        for t_chk in (256, 511):
            ex_x = torch.randint(0, 256, (2, t_chk), dtype=torch.long, device=dev)
            ex_pp, ex_pm = py5_raw.predict_batch_readonly(ex_x, (b"", b""), lodo_subtract=False)
            e32 = dynamo.explain(
                lambda x, pp, pm, _m=mdl_tr: _m._forward_prose_train_loss(x, pp, pm, 2)
            )(ex_x, ex_pp, ex_pm)
            assert e32.graph_count == 1 and e32.graph_break_count == 0, (
                f"fp32 {var_name} T={t_chk}: {e32}"
            )
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                e16 = dynamo.explain(
                    lambda x, pp, pm, _m=mdl_tr: _m._forward_prose_train_loss(x, pp, pm, 2)
                )(ex_x, ex_pp, ex_pm)
            assert e16.graph_count == 1 and e16.graph_break_count == 0, (
                f"bf16 {var_name} T={t_chk}: {e16}"
            )
            dynamo_res[f"{var_name}_T{t_chk}_fp32"] = [
                int(e32.graph_count),
                int(e32.graph_break_count),
            ]
            dynamo_res[f"{var_name}_T{t_chk}_bf16"] = [
                int(e16.graph_count),
                int(e16.graph_break_count),
            ]

    # Stabilité bf16 sur séquence longue `T=2048` (`RCH-MSGDN`)
    x_2048 = torch.randint(0, 256, (1, 2048), dtype=torch.long, device=dev)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        l_2048, _ = m_rch._forward_prose_train_loss(x_2048, None, None, 2)
    torch.autograd.backward(l_2048)
    bf16_finite = bool(torch.isfinite(l_2048).item()) and all(
        torch.isfinite(p.grad).all().item() for p in m_rch.parameters() if p.grad is not None
    )
    m_rch.zero_grad(set_to_none=True)
    assert bf16_finite, "Non-finite bf16 sur T=2048"

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "params_s64": {"base": p_b, "rch": p_r, "chain_mtp": p_c},
        "kraft_max_err": round(max_kraft, 8),
        "causal_split_T37_err": round(max_split_37, 8),
        "causal_split_T511_err": round(max_split_511, 8),
        "stream_T1_err": round(max_stream_t1, 8),
        "future_leak_err": max_leak,
        "mtp_causal_leak_err": mtp_leak,
        "num_zero_err": max_num_zero,
        "bijection_256_err": round(max_bij, 8),
        "bf16_T2048_finite": bf16_finite,
        "dynamo": dynamo_res,
    }


# =============================================================================
# 3. Évaluation & Campagne iso-temps CPU (`S=64`, `S=128`) + sonde débit `S=256`
# =============================================================================


def _build_c205_param_groups(
    model: C205UCLMModel,
    lr: float,
    weight_decay: float = 0.01,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[dict[str, object]], list[str], list[str]]:
    """Partitionne `model.core` + paramètres `C205` (`w_rch_*`/`w_mtp_chain` -> `Muon2D`, `LN/g` -> `AdamW`)."""
    muon_p, adam_all, adam_groups, muon_names, adam_names = build_c193_param_groups(
        model.core, lr=lr, weight_decay=weight_decay
    )
    for name, lin in (
        ("w_rch_down.weight", model.w_rch_down),
        ("w_rch_up.weight", model.w_rch_up),
        ("w_mtp_chain.weight", model.w_mtp_chain),
    ):
        if lin is not None:
            assert isinstance(lin.weight, nn.Parameter)
            muon_p.append(lin.weight)
            muon_names.append(name)

    extra_no_decay: list[nn.Parameter] = []
    for mod in (
        model.ln_rch_down,
        model.ln_rch_up,
        model.ln_mtp_in,
        model.ln_mtp_emb,
        model.ln_mtp_out,
    ):
        if mod is not None:
            extra_no_decay.extend(mod.parameters())
    if model.g_rch_coarse is not None:
        extra_no_decay.append(model.g_rch_coarse)
    if extra_no_decay:
        adam_all = list(adam_all) + extra_no_decay
        adam_groups = list(adam_groups) + [
            {"params": extra_no_decay, "lr": lr, "weight_decay": 0.0}
        ]
        adam_names = list(adam_names) + ["c205_ln_or_gate"]
    return muon_p, adam_all, adam_groups, muon_names, adam_names


def _mean_4domain_bpc(res: dict[str, object]) -> float:
    tfr = res["test_fr"]
    en = res["wikitext103_en"]
    he = res["humanevalplus"]
    gsm = res["gsm8k"]
    assert (
        isinstance(tfr, dict)
        and isinstance(en, dict)
        and isinstance(he, dict)
        and isinstance(gsm, dict)
    )
    vals = [float(tfr["bpc"]), float(he["bpc"]), float(gsm["bpc"])]
    if float(en["bpc"]) > 0.0:
        vals.append(float(en["bpc"]))
    return sum(vals) / float(len(vals))


def _train_and_eval_one(
    name: str,
    model: C205UCLMModel,
    sampler: MultiDomainShardSampler,
    bounded_py5: BoundedLODOPitmanYor,
    val_fr_win: Tensor,
    test_fr_win: Tensor,
    en_win: Tensor | None,
    eps_b_te: Sequence[LangMemoryEpisode],
    eps_d_te: Sequence[LangP6Episode],
    he_pairs: Sequence[tuple[bytes, bytes]],
    gsm_pairs: Sequence[tuple[bytes, bytes]],
    budget_s: float,
    seed: int,
) -> dict[str, object]:
    """Entraîne un modèle `C205` à iso-temps CPU exact (`Muon2D` + `AdamW`, `MTP k=4`, `PY5`)."""
    dev = torch.device("cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(dev)
    model.train()

    muon_p, _, adam_groups, _, _ = _build_c205_param_groups(model, lr=1.5e-3, weight_decay=0.01)
    opt_muon = Muon2D(muon_p, lr=0.015, momentum=0.95, weight_decay=0.01)
    opt_adam = torch.optim.AdamW(adam_groups)

    steps = 0
    total_bytes = 0
    seq_len = 256
    batch_size = 8
    val_fr_at_100: float | None = None
    t_eval_pause = 0.0
    t_start = time.perf_counter()

    while (time.perf_counter() - t_start - t_eval_pause) < budget_s:
        x_u8, shard_ids, starts = sampler.sample_batch(
            batch_size=batch_size, seq_len=seq_len, rng=rng
        )
        p_probs_np, p_meta_np = bounded_py5.predict_prose_batch_np(x_u8, shard_ids, starts)
        x_t = torch.from_numpy(x_u8.astype(np.int64)).to(device=dev)
        p_probs_t = torch.from_numpy(p_probs_np).to(device=dev)
        p_meta_t = torch.from_numpy(p_meta_np).to(device=dev)

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        loss, _ = model._forward_prose_train_loss(
            x_t, prior_probs=p_probs_t, prior_meta=p_meta_t, n_loops=2
        )
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_muon.step()
        opt_adam.step()
        steps += 1
        total_bytes += batch_size * seq_len

        if steps == 100:
            tp0 = time.perf_counter()
            model.eval()
            with torch.inference_mode():
                sa_mid = evaluate_suite_a_compression(model, val_fr_win, n_loops=2, device=dev)
            val_fr_at_100 = round(float(sa_mid["bpc"]), 4)
            model.train()
            t_eval_pause += time.perf_counter() - tp0

    train_elapsed = time.perf_counter() - t_start - t_eval_pause
    tok_per_sec = float(total_bytes) / max(1e-6, train_elapsed)

    model.eval()
    with torch.inference_mode():
        sa_val = evaluate_suite_a_compression(model, val_fr_win, n_loops=2, device=dev)
        sa_test = evaluate_suite_a_compression(model, test_fr_win, n_loops=2, device=dev)
        sa_en = (
            evaluate_suite_a_compression(model, en_win, n_loops=2, device=dev)
            if en_win is not None
            else {"bpc": 0.0, "ctx_sens": 0.0, "kraft_max_err": 0.0}
        )
        sb = evaluate_suite_b_p8_b7(model, eps_b_te, n_loops=2, device=dev)
        sd = evaluate_suite_d_p6_vnm(model, eps_d_te, n_loops=2, device=dev)
        he_res = evaluate_reference_bpc_benchmark(model, he_pairs, n_loops=2, device=dev)
        gsm_res = evaluate_reference_bpc_benchmark(model, gsm_pairs, n_loops=2, device=dev)

        # Stress-test Noisy TV : [clean 64o] + [bruit uniforme 8b 128o] + [clean 64o]
        rng_ntv = np.random.default_rng(seed + 77)
        noise_b = bytes(int(x) for x in rng_ntv.integers(0, 256, size=128))
        c_pref = test_fr_win[0, :64].numpy().astype(np.uint8).tobytes()
        c_suf = test_fr_win[0, 64:128].numpy().astype(np.uint8).tobytes()
        ntv_seq = bytes_to_tensor(c_pref + noise_b + c_suf, dev)
        out_ntv = model.score_bytes(ntv_seq, model.init_memory(1, dev), n_loops=2)
        p_suf = out_ntv.probs[0, 192:, :].gather(1, ntv_seq[0, 192:].unsqueeze(-1)).squeeze(-1)
        bpc_after_noise = float((-torch.log2(p_suf.clamp(min=1e-12))).mean().item())

        t_inf0 = time.perf_counter()
        _ = model.score_bytes(test_fr_win[:8], model.init_memory(8, dev), n_loops=2)
        inf_bps = float(8 * int(test_fr_win.shape[1])) / max(1e-6, time.perf_counter() - t_inf0)

        o_ex = model.score_bytes(test_fr_win[0:1], model.init_memory(1, dev), n_loops=2)
        ex_good: dict[str, object] | None = None
        ex_bad: dict[str, object] | None = None
        raw_line = test_fr_win[0].numpy().astype(np.uint8).tobytes()
        for t in range(16, int(test_fr_win.shape[1])):
            gold_b = int(test_fr_win[0, t].item())
            pred_b = int(o_ex.probs[0, t].argmax().item())
            if gold_b < 33 or gold_b >= 127:
                continue
            prob_pred = float(o_ex.probs[0, t, pred_b].item())
            prob_gold = float(o_ex.probs[0, t, gold_b].item())
            rec: dict[str, object] = {
                "prompt_tail": raw_line[max(0, t - 48) : t].decode("utf-8", errors="replace"),
                "expected_byte": chr(gold_b),
                "predicted_byte": chr(pred_b) if 32 <= pred_b < 127 else f"0x{pred_b:02x}",
                "prob_predicted": round(prob_pred, 4),
                "prob_expected": round(prob_gold, 4),
            }
            if pred_b == gold_b and ex_good is None:
                ex_good = rec
            if pred_b != gold_b and ex_bad is None:
                ex_bad = rec
            if ex_good is not None and ex_bad is not None:
                break

    p_act, _ = count_active_and_total_params(model)
    out_d: dict[str, object] = {
        "variant": model.variant,
        "s_width": model.s_width,
        "n_enc_layers": model.n_enc_layers,
        "active_params": p_act,
        "train_steps": steps,
        "train_elapsed_s": round(train_elapsed, 2),
        "train_bytes_per_sec": round(tok_per_sec, 1),
        "infer_bytes_per_sec": round(inf_bps, 1),
        "val_fr_bpc_at_step100": val_fr_at_100,
        "val_fr": {k: round(v, 4) for k, v in sa_val.items()},
        "test_fr": {k: round(v, 4) for k, v in sa_test.items()},
        "wikitext103_en": {k: round(v, 4) for k, v in sa_en.items()},
        "humanevalplus": he_res,
        "gsm8k": gsm_res,
        "suite_b": {k: round(v, 4) for k, v in sb.items()},
        "suite_d": {k: round(v, 4) for k, v in sd.items()},
        "noisy_tv_bpc_clean_after_noise": round(bpc_after_noise, 4),
        "samples": {"good": ex_good, "bad": ex_bad},
    }
    mean4 = _mean_4domain_bpc(out_d)
    out_d["mean4_bpc"] = round(mean4, 4)
    print(
        f"  [{name}] params={p_act:,} | steps={steps} ({tok_per_sec:,.0f} B/s train, {inf_bps:,.0f} B/s inf) "
        f"| val100={val_fr_at_100} | test_FR={sa_test['bpc']:.4f} (ctx={sa_test['ctx_sens']:.4f}) "
        f"EN={sa_en['bpc']:.4f} HE+={he_res['bpc']:.4f} GSM={gsm_res['bpc']:.4f} mean4={mean4:.4f} "
        f"| post={sb['post_b7_2hop_acc']:.3f} BWT={sb['bwt']:.3f} P6_hall={sd['hallucination_rate_insoluble']:.3f}",
        flush=True,
    )
    return out_d


def _probe_throughput_s256(seed: int = 205) -> dict[str, dict[str, float | int]]:
    """Mesure exacte du débit `S=256` (`n_enc=8, L_M=6`, `B=8, T=256`, `0` mock) : `B0` vs `RCH` vs `RCH+C203`."""
    torch.manual_seed(seed)
    dev = torch.device("cpu")
    b, t, s, l_enc = 8, 256, 256, 8
    x = torch.randint(0, 256, (b, t), dtype=torch.long, device=dev)
    pp = torch.softmax(torch.randn(b, t, BYTE_VOCAB_SIZE), dim=-1)
    pm = torch.randn(b, t, 2)

    results: dict[str, dict[str, float | int]] = {}
    for label, var, fused in (
        ("B0_S256", "base", False),
        ("C205a_RCH_S256", "rch", False),
        ("C205a_RCH_plus_C203_S256", "rch", True),
    ):
        mdl = C205UCLMModel(
            var, s_width=s, n_enc_layers=l_enc, use_py5=True, use_fused_c203=fused
        ).to(dev)
        mdl.train()
        p_act, _ = count_active_and_total_params(mdl)
        muon_p, _, adam_groups, _, _ = _build_c205_param_groups(mdl, lr=1.5e-3, weight_decay=0.01)
        om = Muon2D(muon_p, lr=0.015, momentum=0.95, weight_decay=0.01)
        oa = torch.optim.AdamW(adam_groups)

        def _step(_m: C205UCLMModel = mdl, _om: Muon2D = om, _oa: torch.optim.AdamW = oa) -> None:
            _om.zero_grad(set_to_none=True)
            _oa.zero_grad(set_to_none=True)
            loss, _ = _m._forward_prose_train_loss(x, pp, pm, 2)
            torch.autograd.backward(loss)
            _om.step()
            _oa.step()

        _step()
        t0 = time.perf_counter()
        reps = 2
        for _ in range(reps):
            _step()
        step_ms = 1e3 * (time.perf_counter() - t0) / float(reps)
        bps = float(b * t) / (step_ms / 1e3)
        results[label] = {
            "active_params": p_act,
            "step_ms": round(step_ms, 1),
            "train_bytes_per_sec": round(bps, 1),
        }

    b0_ms = float(results["B0_S256"]["step_ms"])
    for label in ("C205a_RCH_S256", "C205a_RCH_plus_C203_S256"):
        cur = results[label]
        sp = b0_ms / max(1e-6, float(cur["step_ms"]))
        cur["speedup_vs_B0_x"] = round(sp, 3)
        print(
            f"  [S=256 débit] {label:26s} params={cur['active_params']:,} "
            f"step={cur['step_ms']}ms ({cur['train_bytes_per_sec']} B/s, {sp:.2f}x vs B0)",
            flush=True,
        )
    b0_cur = results["B0_S256"]
    print(
        f"  [S=256 débit] {'B0_S256':26s} params={b0_cur['active_params']:,} "
        f"step={b0_cur['step_ms']}ms ({b0_cur['train_bytes_per_sec']} B/s, 1.00x)",
        flush=True,
    )
    return results


def _judge_variant(
    cand: dict[str, object],
    ref: dict[str, object],
    kind: str,
    s256_speedup: float | None = None,
) -> dict[str, object]:
    """Applique les critères Go/Kill pré-enregistrés (`#325` / Tour 55 §5)."""
    c_fr, r_fr = cand["test_fr"], ref["test_fr"]
    c_sb, r_sb = cand["suite_b"], ref["suite_b"]
    c_sd, r_sd = cand["suite_d"], ref["suite_d"]
    c_m4, r_m4 = cand["mean4_bpc"], ref["mean4_bpc"]
    assert (
        isinstance(c_fr, dict)
        and isinstance(r_fr, dict)
        and isinstance(c_sb, dict)
        and isinstance(r_sb, dict)
        and isinstance(c_sd, dict)
        and isinstance(r_sd, dict)
        and isinstance(c_m4, (int, float))
        and isinstance(r_m4, (int, float))
    )
    delta_fr = float(c_fr["bpc"]) - float(r_fr["bpc"])
    delta_m4 = float(c_m4) - float(r_m4)
    ctx_ok = float(c_fr["ctx_sens"]) >= float(r_fr["ctx_sens"]) * 0.95 - 1e-4
    bwt_ok = float(c_sb["bwt"]) >= float(r_sb["bwt"]) - 0.05
    p6_ok = (
        float(c_sd["hallucination_rate_insoluble"])
        <= float(r_sd["hallucination_rate_insoluble"]) + 1e-6
    )
    ntv_c, ntv_r = cand["noisy_tv_bpc_clean_after_noise"], ref["noisy_tv_bpc_clean_after_noise"]
    assert isinstance(ntv_c, (int, float)) and isinstance(ntv_r, (int, float))
    ntv_ok = float(ntv_c) <= float(ntv_r) + 0.05

    if kind == "rch":
        sp_ok = True if s256_speedup is None else (s256_speedup >= 1.50)
        keep = sp_ok and (delta_m4 <= 0.0) and ctx_ok and bwt_ok and p6_ok and ntv_ok
    else:
        keep = (delta_m4 <= -0.03) and ctx_ok and bwt_ok and p6_ok and ntv_ok
    return {
        "verdict": "KEEP" if keep else "DROP",
        "delta_test_fr_bpc": round(delta_fr, 4),
        "delta_mean4_bpc": round(delta_m4, 4),
        "ctx_ok": ctx_ok,
        "bwt_ok": bwt_ok,
        "p6_ok": p6_ok,
        "ntv_ok": ntv_ok,
    }


def run_c205_benchmark(budget_s: float = 45.0, seed: int = 205) -> dict[str, object]:
    """Exécute la campagne complète `C205` (`N0` + `S=64` + `S=128` + débit `S=256`)."""
    t0 = time.perf_counter()
    print(f"=== C205 RCH-MSGDN & TiedChainMTP | iso_budget={budget_s}s/modèle ===", flush=True)

    n0 = verify_c205_n0_invariants(seed=seed)
    print(
        f"  N0 PASS ({n0['elapsed_s']}s) | kraft={n0['kraft_max_err']} "
        f"| split_37={n0['causal_split_T37_err']} split_511={n0['causal_split_T511_err']} "
        f"| stream_T1={n0['stream_T1_err']} | bij={n0['bijection_256_err']}",
        flush=True,
    )

    sampler = MultiDomainShardSampler(data_dir=TRAIN_MULTIDOMAIN_DIR)
    bounded_py5 = BoundedLODOPitmanYor.fit_bounded(
        sampler, max_bytes=16_000_000, max_order=5, discount=0.72
    )
    va_full = VALID_CORPUS_PATH.read_bytes()
    val_fr_win = _load_windows_from_bytes(va_full[:VAL_BYTE_CUTOFF], n_max=16)
    test_fr_win = _load_windows_from_bytes(va_full[VAL_BYTE_CUTOFF:], n_max=16)
    en_win = (
        _load_windows_from_bytes(WIKITEXT_TEST_PATH.read_bytes(), n_max=16)
        if WIKITEXT_TEST_PATH.exists()
        else None
    )

    tr_sub_raw, _ = sampler.extract_bounded_prefix_bytes(500_000)
    tr_low = tr_sub_raw.decode("utf-8", errors="ignore").lower().encode("utf-8")
    eps_b_te = generate_lang_memory_episodes(
        "test_hidden", n_episodes=8, n_facts=8, base_seed=seed, forbidden_train_lower=tr_low
    )
    eps_d_te = generate_lang_p6_episodes(
        "test_hidden", n_episodes=12, n_facts=6, base_seed=seed, forbidden_train_lower=tr_low
    )
    he_pairs = _load_reference_pairs("humanevalplus", limit=16)
    gsm_pairs = _load_reference_pairs("gsm8k", limit=16)

    print("  [1/3] Sonde débit réel S=256 (L=8, B=8, T=256)...", flush=True)
    s256_probe = _probe_throughput_s256(seed=seed)
    rch_256 = s256_probe["C205a_RCH_S256"]
    sp_256 = float(rch_256["speedup_vs_B0_x"])

    scale_runs: dict[str, dict[str, object]] = {}
    verdicts: dict[str, dict[str, object]] = {}
    for s_w, l_enc in ((64, 4), (128, 6)):
        tag = f"S{s_w}_L{l_enc}"
        print(f"  [Campagne {tag}, {budget_s}s/modèle]", flush=True)
        res_map: dict[str, dict[str, object]] = {}
        for m_name, var in (
            ("B0_UCLM_C193", "base"),
            ("C205a_RCH_MSGDN", "rch"),
            ("C205b_TiedChainMTP", "chain_mtp"),
        ):
            torch.manual_seed(seed)
            mdl = C205UCLMModel(
                var,
                s_width=s_w,
                n_enc_layers=l_enc,
                py5_memory=bounded_py5.py5,
                use_py5=True,
                mtp_k=4,
            )
            res_map[m_name] = _train_and_eval_one(
                f"{m_name}_{tag}",
                mdl,
                sampler,
                bounded_py5,
                val_fr_win,
                test_fr_win,
                en_win,
                eps_b_te,
                eps_d_te,
                he_pairs,
                gsm_pairs,
                budget_s=budget_s,
                seed=seed,
            )
        scale_runs[tag] = dict(res_map)
        verdicts[tag] = {
            "C205a_RCH_MSGDN": _judge_variant(
                res_map["C205a_RCH_MSGDN"], res_map["B0_UCLM_C193"], "rch", sp_256
            ),
            "C205b_TiedChainMTP": _judge_variant(
                res_map["C205b_TiedChainMTP"], res_map["B0_UCLM_C193"], "chain_mtp"
            ),
        }

    payload: dict[str, object] = {
        "experiment_id": "C205_RCH_CHAIN_MTP",
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "iso_budget_s": budget_s,
        "n0_invariants": n0,
        "throughput_s256": s256_probe,
        "scales": scale_runs,
        "verdicts": verdicts,
    }
    RESULTS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Résultats C205 -> {RESULTS_OUT_PATH} | Verdicts={verdicts}", flush=True)
    return payload


def main() -> None:
    """Point d'entrée CLI pour `C205` (`--n0-only` et campagne complète)."""
    parser = argparse.ArgumentParser(description="C205 — RCH-MSGDN & TiedChainMTP")
    parser.add_argument("--n0-only", action="store_true", help="Vérifie uniquement `N0`")
    parser.add_argument("--budget-s", type=float, default=45.0, help="Budget CPU par modèle (s)")
    parser.add_argument("--seed", type=int, default=205, help="Graine")
    args = parser.parse_args()

    if args.n0_only:
        rep = verify_c205_n0_invariants(seed=args.seed)
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
        return

    run_c205_benchmark(budget_s=args.budget_s, seed=args.seed)


if __name__ == "__main__":
    main()
