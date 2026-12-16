r"""UCLM v3 — Architecture cognitive octet-par-octet unifiant nos 3 briques `KEEP`.

Unifie proprement les primitives validées sans surcoût ni rustine :
  1. **Tronc `UCLMC193Model` (`D1–D5`, `Kraft=1.0`, `P6/B7`, `Ark-vMF`)** : 100 % des octets
     traversent `embed + PY5`, `M_t`, la boucle autonome `R` et `VNM decide`.
  2. **`RCH-MSGDN (P=4)` (`C205a`)** : encodeur fin `L_E=1` -> `L_M=L-2` couches médianes à `T/4`
     (`W_down`/`W_up` `nn.Linear(S,S,bias=False)` dans `BatchedMuon2D`, décalage causal strict `1` bloc
     `v_{m-1}`, support exact `T % 4 != 0` & streaming `T=1`) -> décodeur fin `L_D=1`.
  3. **Accélération sans perte d'entraînement (`C203`)** : perte `MTP` checkpointée horizon par
     horizon (`4x -> 1x` VRAM), `BatchedMuon2D`, noyau `chunk16` fusionné et option `--use-fla`
     (explicitement désactivée sur `T=1`).
  4. **Inférence spéculative 100 % exacte (`C206-1`)** : `generate_speculative_v3` combinant
     rollback `ReplaySSM` `O(1)` (`RCH` fin + grossier `P/4` + `Ark-vMF` avec correctifs `#333`),
     cascade `SAM -> (C196_SA) -> PY5 / MTP` et rejet exact de Leviathan (`TV_err === 0`).

Commandes :
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/uclm_v3.py --n0-only
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/uclm_v3.py --bench
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/uclm_v3.py --prompt "def sum_sq(xs):"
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
from torch.utils.checkpoint import checkpoint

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
    LangMemProtocol,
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
from oracle.c191_uclm_gpu_scale import (
    _run_msshkda_layer_causal as _run_msshkda_layer_causal_base,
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
    is_fla_available,
    is_fla_enabled,
    load_memory,
    set_fla_enabled,
)
from oracle.c197_hybrid_uclm_npm import CACHE_1GB_DIR, ShardedMemmapCorpusIndex
from oracle.c203_lossless_speedup import BatchedMuon2D, _run_msshkda_layer_fused_c16
from oracle.c206_speculative_inference import (
    _ArRef,
    _build_draft_cascade,
    _build_real_prompts,
    _gpu_l4_projection,
    _LayerReplayTrace,
    _leviathan_accept_step,
    _replay_gdn_state_prefix,
    _run_msshkda_with_replay_trace,
    _SpecGenResult,
)

_RCH_PATCH: int = 4
RESULTS_OUT_PATH: Path = ROOT / "experiments" / "research" / "results" / "uclm_v3_bench.json"


# =============================================================================
# 1. État causal `UCLMv3MemoryState` & Modèle unifié `UCLMv3Model`
# =============================================================================


@dataclass(frozen=True)
class UCLMv3MemoryState:
    """État causal immuable de `UCLMv3Model` (mémoire `Ark-vMF` + tampon `RCH` `O(S)`)."""

    core_state: UCLMC193MemoryState
    rch_pending: Tensor  # [B, r_len, S], 0 <= r_len <= 3
    rch_last_v: Tensor  # [B, 1, S]


class UCLMv3Model(nn.Module):
    """Architecture `UCLM v3` unifiant `UCLMC193`, `RCH-MSGDN (P=4)` et `MTP ckpt` (`C203`)."""

    def __init__(
        self,
        s_width: int = 256,
        n_enc_layers: int | None = None,
        py5_memory: CompactLODOPitmanYor | None = None,
        use_py5: bool = True,
        mtp_k: int = 4,
        use_fused_c203: bool = True,
    ) -> None:
        super().__init__()
        self.core = UCLMC193Model(
            s_width=int(s_width),
            n_enc_layers=n_enc_layers,
            py5_memory=py5_memory,
            use_living_mem=True,
            use_py5=use_py5,
            mtp_k=mtp_k,
        )
        assert self.core.s_width % _RCH_PATCH == 0, f"s_width={s_width} non divisible par 4"
        assert self.core.n_enc_layers >= 4, (
            f"UCLMv3 RCH exige n_enc_layers >= 4 (reçu {self.core.n_enc_layers})"
        )
        self.s_width: int = self.core.s_width
        self.n_enc_layers: int = self.core.n_enc_layers
        self.d_sub: int = self.s_width // _RCH_PATCH
        self.use_fused_c203: bool = bool(use_fused_c203)

        # Opérateurs `RCH-MSGDN (P=4)` : projections 2D dans `BatchedMuon2D`, LN/gate dans `AdamW`
        self.ln_rch_down = nn.LayerNorm(self.s_width)
        self.w_rch_down = nn.Linear(self.s_width, self.s_width, bias=False)
        self.ln_rch_up = nn.LayerNorm(self.s_width)
        self.w_rch_up = nn.Linear(self.s_width, self.s_width, bias=False)
        nn.init.orthogonal_(self.w_rch_down.weight)
        nn.init.orthogonal_(self.w_rch_up.weight)
        self.g_rch_coarse = nn.Parameter(torch.full((self.s_width,), math.atanh(0.10)))

    def attach_py5(self, py5_memory: CompactLODOPitmanYor | None) -> None:
        """Attache une table CSR `CompactLODOPitmanYor` partagée."""
        self.core.attach_py5(py5_memory)

    def init_memory(self, batch_size: int, device: torch.device) -> UCLMv3MemoryState:
        """Initialise un état causal vierge `UCLMv3MemoryState`."""
        bsz = max(1, int(batch_size))
        return UCLMv3MemoryState(
            core_state=self.core.init_memory(bsz, device),
            rch_pending=torch.zeros((bsz, 0, self.s_width), dtype=torch.float32, device=device),
            rch_last_v=torch.zeros((bsz, 1, self.s_width), dtype=torch.float32, device=device),
        )

    def _run_layer(
        self, layer: MSSHKDALayer, x: Tensor, state: Tensor | None, chunk_size: int | None
    ) -> tuple[Tensor, Tensor]:
        """Dépêche `MSSHKDALayer` : `--use-fla` désactivé sur `T=1`, sinon `fla` / `C203` / base."""
        t_len = int(x.shape[1])
        if t_len <= 1:
            return _run_msshkda_layer_causal_base(layer, x, state=state, chunk_size=None)
        if is_fla_enabled() and x.device.type == "cuda" and layer.head_dim >= 16:
            return _run_msshkda_layer_causal(layer, x, state=state, chunk_size=chunk_size)
        if self.use_fused_c203 and (chunk_size is None or chunk_size == 16):
            return _run_msshkda_layer_fused_c16(layer, x, state=state)
        return _run_msshkda_layer_causal_base(layer, x, state=state, chunk_size=chunk_size)

    def _run_rch_encoder(
        self, h_in: Tensor, mem_state: UCLMv3MemoryState
    ) -> tuple[Tensor, tuple[Tensor, ...], Tensor, Tensor]:
        """Exécute le sablier causal `RCH-MSGDN` (`P=4`, `T%4!=0` et `T=1` exacts, `0` fuite future)."""
        bsz, t_len, s_w = h_in.shape
        dtype = h_in.dtype
        enc_st = mem_state.core_state.enc_states

        ly_in = self.core.enc_layers[0]
        assert isinstance(ly_in, MSSHKDALayer)
        h_e, st_in = self._run_layer(ly_in, h_in, enc_st[0], chunk_size=None)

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

        ly_out = self.core.enc_layers[-1]
        assert isinstance(ly_out, MSSHKDALayer)
        h_enc, st_out = self._run_layer(ly_out, h_merge, enc_st[-1], chunk_size=None)
        next_pending = h_buf[:, full_len:, :].float()
        return h_enc, (st_in, *next_coarse, st_out), next_pending, next_last_v

    def _encode_sequence(
        self,
        byte_seq: Tensor,
        mem_state: UCLMv3MemoryState,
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
        """Encode 100 % des octets via `embed+PY5` puis `RCH-MSGDN (P=4)`."""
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
        h_enc, next_enc_states, next_pending, next_last_v = self._run_rch_encoder(h, mem_state)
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

    def _compute_mtp_loss_checkpointed(self, hf: Tensor, targets: Tensor) -> Tensor:
        """Perte auxiliaire `MTP` checkpointée horizon par horizon (`4x -> 1x` VRAM, `C203`)."""
        t_len = int(targets.shape[1])
        k_total = 1 + len(self.core.mtp_projs)
        if k_total <= 1 or t_len <= 1:
            return torch.zeros((), dtype=torch.float32, device=hf.device)
        dev = hf.device
        aux_terms: list[Tensor] = []
        for idx, (mp, mln) in enumerate(zip(self.core.mtp_projs, self.core.mtp_lns, strict=True)):
            assert isinstance(mp, nn.Linear) and isinstance(mln, nn.LayerNorm)
            offset = idx + 1
            if t_len <= offset:
                continue

            def _horizon_ce(
                h_in: Tensor, _mp: nn.Linear = mp, _mln: nn.LayerNorm = mln, _off: int = offset
            ) -> Tensor:
                h_j = _mln(h_in[:, :-_off, :] + _mp(F.silu(h_in[:, :-_off, :])))
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    lg_j = F.linear(
                        h_j.float(),
                        self.core.emb.weight[:BYTE_VOCAB_SIZE].float(),
                        self.core.head_bias.float(),
                    )
                    return F.cross_entropy(
                        lg_j.reshape(-1, BYTE_VOCAB_SIZE),
                        targets[:, _off:].reshape(-1),
                    )

            loss_j = checkpoint(_horizon_ce, hf, use_reentrant=False)
            assert isinstance(loss_j, Tensor)
            aux_terms.append(loss_j)
        if not aux_terms:
            return torch.zeros((), dtype=torch.float32, device=dev)
        return (1.0 / float(k_total)) * torch.stack(aux_terms).mean()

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
        loss_1 = F.cross_entropy(logits.reshape(-1, BYTE_VOCAB_SIZE), byte_seq.reshape(-1))
        loss_tot = loss_1 + self._compute_mtp_loss_checkpointed(hf, byte_seq)
        return loss_tot, loss_1

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: UCLMv3MemoryState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
    ) -> UCLMv3MemoryState:
        """Ingère `byte_seq` causalement dans `UCLMv3MemoryState` (`causal_split == 0.0`)."""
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
        return UCLMv3MemoryState(
            core_state=next_core,
            rch_pending=next_pending,
            rch_last_v=next_last_v,
        )

    def forward_with_mtp(
        self,
        byte_seq: Tensor,
        memory_state: UCLMv3MemoryState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
        *,
        compute_mtp: bool = False,
    ) -> MTPForwardOutput[UCLMv3MemoryState]:
        """Passe causale complète (`Kraft = 1.0`) sans altérer `memory_state`."""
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
        mtp_lg = self.core._compute_mtp_logits(hf) if compute_mtp else ()
        return MTPForwardOutput(
            step1=LangForwardOutput(logits=logits, probs=probs, memory_state=memory_state),
            mtp_logits=mtp_lg,
        )

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: UCLMv3MemoryState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
    ) -> LangForwardOutput[UCLMv3MemoryState]:
        """Évalue `P(b_t | b_{<t})` conformément à `LangMemProtocol`."""
        return self.forward_with_mtp(
            byte_seq, memory_state, n_loops=n_loops, num_feats=num_feats, compute_mtp=False
        ).step1


def build_v3_param_groups(
    model: UCLMv3Model, lr: float, weight_decay: float = 0.01
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[dict[str, object]], list[str], list[str]]:
    """Partitionne `UCLMv3Model` (`w_rch_down`/`w_rch_up` -> `BatchedMuon2D`, LN/gate -> `AdamW`)."""
    muon_p, adam_all, adam_groups, muon_names, adam_names = build_c193_param_groups(
        model.core, lr=lr, weight_decay=weight_decay
    )
    assert isinstance(model.w_rch_down.weight, nn.Parameter)
    assert isinstance(model.w_rch_up.weight, nn.Parameter)
    muon_p.extend([model.w_rch_down.weight, model.w_rch_up.weight])
    muon_names.extend(["w_rch_down.weight", "w_rch_up.weight"])
    extra_no_decay: list[nn.Parameter] = [
        *model.ln_rch_down.parameters(),
        *model.ln_rch_up.parameters(),
        model.g_rch_coarse,
    ]
    adam_all = list(adam_all) + extra_no_decay
    adam_groups = list(adam_groups) + [{"params": extra_no_decay, "lr": lr, "weight_decay": 0.0}]
    adam_names = list(adam_names) + ["v3_rch_ln_or_gate"]
    return muon_p, adam_all, adam_groups, muon_names, adam_names


# =============================================================================
# 2. Inférence spéculative exacte `ReplaySSM` + `RCH (P=4)` (`C206-1` sur v3)
# =============================================================================


@dataclass(frozen=True)
class _V3VerificationTrace:
    """Traces causales `ReplaySSM` de `UCLMv3Model` (encodeur fin, grossier `P=4`, `Ark-vMF`)."""

    probs: Tensor  # [1, T, 256]
    mtp_logits: tuple[Tensor, ...]
    s_rot: Tensor  # [1, T, S]
    h_addr: Tensor  # [1, T, S]
    trace_in: _LayerReplayTrace
    coarse_traces: tuple[_LayerReplayTrace, ...]
    trace_out: _LayerReplayTrace
    h_buf: Tensor  # [1, r_len + T, S]
    v_cur: Tensor | None  # [1, n_full, S]
    r_len: int
    k1_all: Tensor
    k2_all: Tensor
    vals_all: Tensor
    lw_causal: Tensor | None
    lw_final: Tensor
    n_old: int
    has_prev0: bool


@torch.inference_mode()
def _verify_v3_with_trace(
    model: UCLMv3Model,
    cand_ext: Tensor,
    state: UCLMv3MemoryState,
    n_loops: int,
) -> _V3VerificationTrace:
    """Passe causale unique `UCLMv3Model` sur `cand_ext [1, T]` retournant traces `ReplaySSM`."""
    bsz, t_len = cand_ext.shape
    assert bsz == 1 and t_len >= 1
    core_st = state.core_state

    prior_probs: Tensor | None = None
    prior_meta: Tensor | None = None
    if model.core.use_py5 and model.core.py5_memory is not None:
        prior_probs, prior_meta = model.core.py5_memory.predict_batch_readonly(
            cand_ext, core_st.tail_bytes, lodo_subtract=False
        )

    prev_in = torch.cat([core_st.last_byte, cand_ext[:, :-1].long()], dim=1)
    h, s_rot, _ = model.core._embed_with_engram(
        prev_in, None, core_st.rot_state, prior_probs, prior_meta, py5_keep_mask=None
    )

    dtype = h.dtype
    s_w = model.s_width
    ly_in = model.core.enc_layers[0]
    assert isinstance(ly_in, MSSHKDALayer)
    h_e, trace_in = _run_msshkda_with_replay_trace(ly_in, h, core_st.enc_states[0])

    r_len = int(state.rch_pending.shape[1])
    h_buf = torch.cat([state.rch_pending.to(dtype=dtype), h_e], dim=1) if r_len > 0 else h_e
    l_buf = r_len + t_len
    n_full = l_buf // _RCH_PATCH
    full_len = n_full * _RCH_PATCH
    rem = l_buf - full_len

    w_up_view = model.w_rch_up.weight.to(dtype=dtype).view(s_w, _RCH_PATCH, model.d_sub)
    coarse_traces: list[_LayerReplayTrace] = []
    v_cur: Tensor | None = None
    if n_full > 0:
        h_full = h_buf[:, :full_len, :].view(bsz, n_full, _RCH_PATCH, s_w)
        h_dn = model.ln_rch_down(h_full)
        w_dn_view = model.w_rch_down.weight.to(dtype=dtype).view(_RCH_PATCH, model.d_sub, s_w)
        u_coarse = torch.einsum("pds,bmps->bmpd", w_dn_view, h_dn).reshape(bsz, n_full, s_w)

        v_seq = u_coarse
        for idx in range(1, model.n_enc_layers - 1):
            ly_c = model.core.enc_layers[idx]
            assert isinstance(ly_c, MSSHKDALayer)
            v_seq, tr_c = _run_msshkda_with_replay_trace(ly_c, v_seq, core_st.enc_states[idx])
            coarse_traces.append(tr_c)
        v_cur = v_seq

        last_v_prev = state.rch_last_v.to(dtype=dtype)
        v_shifted = torch.cat([last_v_prev, v_cur[:, :-1, :]], dim=1)
        next_last_v = v_cur[:, -1:, :].float()

        v_tilde = model.ln_rch_up(v_shifted).view(bsz, n_full, _RCH_PATCH, model.d_sub)
        c_full = torch.einsum("spd,bmpd->bmps", w_up_view, v_tilde).reshape(bsz, full_len, s_w)
        if rem > 0:
            v_tail_tilde = model.ln_rch_up(next_last_v.to(dtype=dtype)).view(
                bsz, _RCH_PATCH, model.d_sub
            )
            c_tail = torch.einsum("spd,bpd->bps", w_up_view[:, :rem, :], v_tail_tilde[:, :rem, :])
            c_buf = torch.cat([c_full, c_tail], dim=1)
        else:
            c_buf = c_full
    else:
        v_tail_tilde = model.ln_rch_up(state.rch_last_v.to(dtype=dtype)).view(
            bsz, _RCH_PATCH, model.d_sub
        )
        c_buf = torch.einsum("spd,bpd->bps", w_up_view[:, :l_buf, :], v_tail_tilde[:, :l_buf, :])

    c_out = c_buf[:, r_len:, :]
    g_c = torch.tanh(model.g_rch_coarse).to(dtype=dtype).view(1, 1, s_w)
    h_merge = h_e + g_c * c_out

    ly_out = model.core.enc_layers[-1]
    assert isinstance(ly_out, MSSHKDALayer)
    h_enc, trace_out = _run_msshkda_with_replay_trace(ly_out, h_merge, core_st.enc_states[-1])

    h_addr = model.core._build_address_state(h_enc, s_rot)
    n_old = int(core_st.keys_1.shape[1])
    has_prev0 = core_st.last_h is not None
    k1_all, k2_all, v_all, lw_final, lw_causal = model.core._causal_memory_update_vectorized(
        h_enc, h_addr, prev_in, core_st, collect_snapshots=True
    )
    h_out, z_proj_f, p_miss, p_conf, p_alive = model.core._run_autonomous_loop(
        h_enc, h_addr, k1_all, k2_all, v_all, lw_causal, n_loops=n_loops
    )
    hf = model.core.ln_f(h_out)
    logits = model.core._compute_logits_from_loop(
        hf, z_proj_f, p_miss, p_conf, p_alive, prior_probs, prior_meta, None
    )
    probs = F.softmax(logits, dim=-1)
    mtp_lg = model.core._compute_mtp_logits(hf)
    return _V3VerificationTrace(
        probs=probs,
        mtp_logits=mtp_lg,
        s_rot=s_rot,
        h_addr=h_addr,
        trace_in=trace_in,
        coarse_traces=tuple(coarse_traces),
        trace_out=trace_out,
        h_buf=h_buf,
        v_cur=v_cur,
        r_len=r_len,
        k1_all=k1_all,
        k2_all=k2_all,
        vals_all=v_all,
        lw_causal=lw_causal,
        lw_final=lw_final,
        n_old=n_old,
        has_prev0=has_prev0,
    )


@torch.inference_mode()
def _rollback_v3_after_accept(
    model: UCLMv3Model,
    state: UCLMv3MemoryState,
    tr: _V3VerificationTrace,
    m_accepted: int,
    emitted_bytes: Sequence[int],
) -> UCLMv3MemoryState:
    """Rollback `O(1)` exact (`RCH` fin + grossier `P/4` + `Ark-vMF` avec correctifs `#333`)."""
    assert m_accepted >= 0 and len(emitted_bytes) == m_accepted + 1
    core_st = state.core_state
    dev = tr.s_rot.device
    n_steps = m_accepted + 1

    # 1) Encodeur fin L_E = 1
    ly_in = model.core.enc_layers[0]
    assert isinstance(ly_in, MSSHKDALayer)
    st_in = _replay_gdn_state_prefix(ly_in, core_st.enc_states[0], tr.trace_in, n_steps)

    # 2) Couches grossières L_M = L - 2 (uniquement sur les blocs complets de 4 octets validés)
    l_keep = tr.r_len + n_steps
    n_full_keep = l_keep // _RCH_PATCH
    full_len_keep = n_full_keep * _RCH_PATCH
    next_coarse: list[Tensor] = []
    if n_full_keep > 0:
        assert tr.v_cur is not None and len(tr.coarse_traces) == model.n_enc_layers - 2
        for idx in range(1, model.n_enc_layers - 1):
            ly_c = model.core.enc_layers[idx]
            assert isinstance(ly_c, MSSHKDALayer)
            st_c = _replay_gdn_state_prefix(
                ly_c, core_st.enc_states[idx], tr.coarse_traces[idx - 1], n_full_keep
            )
            next_coarse.append(st_c)
        next_last_v = tr.v_cur[:, n_full_keep - 1 : n_full_keep, :].float()
    else:
        for idx in range(1, model.n_enc_layers - 1):
            prev_st = core_st.enc_states[idx]
            if prev_st is None:
                ly_c = model.core.enc_layers[idx]
                assert isinstance(ly_c, MSSHKDALayer)
                prev_st = torch.zeros(
                    (1, ly_c.n_heads, ly_c.head_dim, ly_c.head_dim),
                    dtype=torch.float32,
                    device=dev,
                )
            next_coarse.append(prev_st)
        next_last_v = state.rch_last_v.float()

    # 3) Décodeur fin L_D = 1
    ly_out = model.core.enc_layers[-1]
    assert isinstance(ly_out, MSSHKDALayer)
    st_out = _replay_gdn_state_prefix(ly_out, core_st.enc_states[-1], tr.trace_out, n_steps)

    next_pending = tr.h_buf[:, full_len_keep:l_keep, :].float()

    # 4) `Ark-vMF` avec correctifs exacts `#333` (`has_prev0` + `lw_causal`)
    keep_len = (tr.n_old + m_accepted + 1) if tr.has_prev0 else (tr.n_old + m_accepted)
    k1_rb = tr.k1_all[:, :keep_len, :]
    k2_rb = tr.k2_all[:, :keep_len, :]
    v_rb = tr.vals_all[:, :keep_len, :]
    lw_rb = (
        tr.lw_causal[:, m_accepted, :keep_len].clone()
        if tr.lw_causal is not None
        else tr.lw_final[:, :keep_len].clone()
    )
    emitted_raw = bytes(emitted_bytes)
    new_tails = (core_st.tail_bytes[0] + emitted_raw)[-model.core.py5_max_order :]
    next_rot = (
        tr.s_rot[:, m_accepted, :].float().view(1, model.core.n_heads, model.core.n_rot_pairs, 2)
    )
    next_core = UCLMC193MemoryState(
        rot_state=next_rot,
        enc_states=(st_in, *next_coarse, st_out),
        last_byte=torch.tensor([[emitted_bytes[-1]]], dtype=torch.long, device=dev),
        last_h=tr.h_addr[:, m_accepted, :].float(),
        tail_bytes=(new_tails,),
        keys_1=k1_rb,
        keys_2=k2_rb,
        vals=v_rb,
        log_weights=lw_rb,
        lemma_entries=core_st.lemma_entries,
    )
    return UCLMv3MemoryState(
        core_state=next_core,
        rch_pending=next_pending,
        rch_last_v=next_last_v,
    )


@torch.inference_mode()
def generate_ar_v3_2pass(
    model: UCLMv3Model,
    prompt_bytes: bytes,
    n_gen: int,
    n_loops: int,
    device: torch.device,
) -> tuple[bytes, UCLMv3MemoryState, float]:
    """Génération greedy autorégressive 2-passes héritée (`score_bytes + ingest_context`)."""
    model.eval()
    st = model.init_memory(1, device)
    if prompt_bytes:
        st = model.ingest_context(bytes_to_tensor(prompt_bytes, device), st, n_loops=n_loops)
    out_bytes: list[int] = []
    probe = torch.zeros((1, 1), dtype=torch.long, device=device)
    t0 = time.perf_counter()
    for _ in range(n_gen):
        out = model.score_bytes(probe, st, n_loops=n_loops)
        b_id = int(out.probs[0, 0].argmax().item())
        out_bytes.append(b_id)
        st = model.ingest_context(
            torch.tensor([[b_id]], dtype=torch.long, device=device), st, n_loops=n_loops
        )
    return bytes(out_bytes), st, time.perf_counter() - t0


@torch.inference_mode()
def generate_ar_v3_1pass(
    model: UCLMv3Model,
    prompt_bytes: bytes,
    n_gen: int,
    n_loops: int,
    device: torch.device,
) -> tuple[bytes, UCLMv3MemoryState, float]:
    """Génération greedy autorégressive équitable 1-passe (`_verify_v3_with_trace(T=1)`)."""
    model.eval()
    st = model.init_memory(1, device)
    if prompt_bytes:
        st = model.ingest_context(bytes_to_tensor(prompt_bytes, device), st, n_loops=n_loops)
    out_bytes: list[int] = []
    probe = torch.zeros((1, 1), dtype=torch.long, device=device)
    t0 = time.perf_counter()
    for _ in range(n_gen):
        tr = _verify_v3_with_trace(model, probe, st, n_loops=n_loops)
        b_id = int(tr.probs[0, 0].argmax().item())
        out_bytes.append(b_id)
        st = _rollback_v3_after_accept(model, st, tr, 0, [b_id])
    return bytes(out_bytes), st, time.perf_counter() - t0


@torch.inference_mode()
def generate_speculative_v3(
    model: UCLMv3Model,
    prompt_bytes: bytes,
    n_gen: int,
    mode: str = "cascade",
    k_draft: int = 8,
    n_loops: int = 2,
    device: torch.device | None = None,
    corpus_idx: ShardedMemmapCorpusIndex | None = None,
    greedy: bool = True,
    temperature: float = 1.0,
    seed: int = 206,
) -> _SpecGenResult:
    """Inférence spéculative 100 % sans perte sur `UCLMv3Model` (`ReplaySSM` + cascade + Leviathan)."""
    dev = device if device is not None else next(model.parameters()).device
    model.eval()
    st = model.init_memory(1, dev)
    history = bytearray(prompt_bytes)
    if prompt_bytes:
        st = model.ingest_context(bytes_to_tensor(prompt_bytes, dev), st, n_loops=n_loops)

    rng = np.random.default_rng(seed)
    generated: list[int] = []
    last_mtp: tuple[Tensor, ...] | None = None
    n_verifies = 0
    draft_s = 0.0
    verify_s = 0.0
    rollback_s = 0.0
    py5 = model.core.py5_memory if model.core.use_py5 else None

    def _apply_temp(p_raw: Tensor) -> Tensor:
        if greedy or abs(temperature - 1.0) < 1e-6:
            return p_raw
        lg = torch.log(p_raw.clamp(min=1e-12)) / max(1e-4, float(temperature))
        return F.softmax(lg, dim=-1)

    t0 = time.perf_counter()
    while len(generated) < n_gen:
        rem = n_gen - len(generated)
        k_eff = min(k_draft, rem - 1) if rem > 1 else 0

        td0 = time.perf_counter()
        if k_eff > 0:
            draft_ids, q_dists = _build_draft_cascade(
                mode=mode,
                k_draft=k_eff,
                history=history,
                py5=py5,
                corpus_idx=corpus_idx,
                last_mtp=last_mtp,
                greedy=greedy,
                rng=rng,
            )
            draft_ids = draft_ids[:k_eff]
            q_dists = q_dists[:k_eff]
        else:
            draft_ids = []
            q_dists = []
        draft_s += time.perf_counter() - td0

        cand_ext = torch.tensor([draft_ids + [0]], dtype=torch.long, device=dev)
        tv0 = time.perf_counter()
        tr = _verify_v3_with_trace(model, cand_ext, st, n_loops=n_loops)
        verify_s += time.perf_counter() - tv0
        n_verifies += 1

        emitted: list[int] = []
        m_rb = 0
        all_accepted = True
        for j, d_id in enumerate(draft_ids):
            p_j = _apply_temp(tr.probs[0, j])
            if greedy:
                t_id = int(p_j.argmax().item())
                if t_id == d_id:
                    emitted.append(d_id)
                else:
                    emitted.append(t_id)
                    m_rb = j
                    all_accepted = False
                    break
            else:
                ok, out_id = _leviathan_accept_step(p_j, q_dists[j], d_id, rng)
                if ok:
                    emitted.append(d_id)
                else:
                    emitted.append(out_id)
                    m_rb = j
                    all_accepted = False
                    break

        if all_accepted:
            m_rb = len(draft_ids)
            p_bonus = _apply_temp(tr.probs[0, m_rb])
            if greedy:
                bonus_id = int(p_bonus.argmax().item())
            else:
                p_bonus_np = p_bonus.detach().cpu().numpy().astype(np.float64)
                p_bonus_np = p_bonus_np / max(1e-15, float(p_bonus_np.sum()))
                bonus_id = int(rng.choice(BYTE_VOCAB_SIZE, p=p_bonus_np))
            emitted.append(bonus_id)

        trb0 = time.perf_counter()
        st = _rollback_v3_after_accept(model, st, tr, m_rb, emitted)
        rollback_s += time.perf_counter() - trb0

        generated.extend(emitted)
        history.extend(emitted)
        # Garde `MTP` après rejet (évite de conditionner sur `hf(b_m)` faux)
        if m_rb == len(draft_ids) and tr.mtp_logits:
            last_mtp = tuple(lg[0, m_rb] for lg in tr.mtp_logits)
        else:
            last_mtp = None

    el = time.perf_counter() - t0
    gen_raw = bytes(generated[:n_gen])
    return _SpecGenResult(
        generated_bytes=gen_raw,
        final_state=st.core_state,
        n_verifies=n_verifies,
        bytes_per_verify=round(float(n_gen) / float(max(1, n_verifies)), 3),
        elapsed_s=el,
        draft_s=draft_s,
        verify_s=verify_s,
        rollback_s=rollback_s,
        bytes_per_sec=round(float(n_gen) / max(1e-6, el), 2),
    )


# =============================================================================
# 3. Invariants N0 complets (`--n0-only`, 0 mock)
# =============================================================================


def verify_uclm_v3_n0_invariants(seed: int = 207) -> dict[str, object]:
    """Vérifie tous les invariants `N0` de `UCLMv3Model` (`0` mock)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cpu")

    sample_tr = (b"def fibonacci(n): return n if n < 2 else fibonacci(n-1)+fibonacci(n-2)\n" * 6)[
        :384
    ]
    py5_raw = CompactLODOPitmanYor.from_bytes(sample_tr, max_order=5, discount=0.72)

    mdl = UCLMv3Model(s_width=64, n_enc_layers=4, py5_memory=py5_raw, use_fused_c203=True).to(dev)
    mdl.eval()
    p_act, _ = count_active_and_total_params(mdl)

    # 1) Kraft == 1.0, causal_split (`T=37`, `T=511`), streaming `T=1`, zéro fuite future
    probe_b = bytes(int(x) for x in rng.integers(0, 256, size=511))
    probe_t = bytes_to_tensor(probe_b, dev)
    num_zeros = torch.zeros((1, 511, D_NUM), dtype=torch.float32, device=dev)
    with torch.inference_mode():
        out_full = mdl.score_bytes(probe_t, mdl.init_memory(1, dev), n_loops=2, num_feats=num_zeros)
        out_no_num = mdl.score_bytes(probe_t, mdl.init_memory(1, dev), n_loops=2, num_feats=None)
    max_kraft = float((out_full.probs.sum(dim=-1) - 1.0).abs().max().item())
    max_num_zero = float((out_full.probs - out_no_num.probs).abs().max().item())
    assert max_kraft <= 1e-6, f"Kraft err: {max_kraft}"
    assert max_num_zero == 0.0, f"num_zeros err: {max_num_zero}"

    def _split_err(t_sub: int, split_at: int) -> float:
        x_s = probe_t[:, :t_sub]
        with torch.inference_mode():
            o_ref = mdl.score_bytes(x_s, mdl.init_memory(1, dev), n_loops=2)
            st_p = mdl.ingest_context(x_s[:, :split_at], mdl.init_memory(1, dev), n_loops=2)
            o_post = mdl.score_bytes(x_s[:, split_at:], st_p, n_loops=2)
        return float((o_ref.probs[:, split_at:, :] - o_post.probs).abs().max().item())

    split_37 = _split_err(37, 17)
    split_511 = _split_err(511, 257)
    assert split_37 <= 1e-5 and split_511 <= 1e-5, f"Split err: {split_37}, {split_511}"

    with torch.inference_mode():
        o_ref_20 = mdl.score_bytes(probe_t[:, :20], mdl.init_memory(1, dev), n_loops=2)
        st_s = mdl.init_memory(1, dev)
        stream_probs: list[Tensor] = []
        for t in range(20):
            tok = probe_t[:, t : t + 1]
            o_1 = mdl.score_bytes(tok, st_s, n_loops=2)
            stream_probs.append(o_1.probs)
            st_s = mdl.ingest_context(tok, st_s, n_loops=2)
        stream_err = float((o_ref_20.probs - torch.cat(stream_probs, dim=1)).abs().max().item())
    assert stream_err <= 1e-5, f"stream_T1_err: {stream_err}"

    probe_mod = probe_t[:, :64].clone()
    probe_mod[0, 32:] = (probe_mod[0, 32:] + 19) % 256
    with torch.inference_mode():
        f_a = mdl.forward_with_mtp(probe_t[:, :64], mdl.init_memory(1, dev), 2, compute_mtp=True)
        f_b = mdl.forward_with_mtp(probe_mod, mdl.init_memory(1, dev), 2, compute_mtp=True)
    causal_leak = float(
        (f_a.step1.probs[:, :33, :] - f_b.step1.probs[:, :33, :]).abs().max().item()
    )
    mtp_leak = max(
        float((la[:, :33, :] - lb[:, :33, :]).abs().max().item())
        for la, lb in zip(f_a.mtp_logits, f_b.mtp_logits, strict=True)
    )
    assert causal_leak == 0.0 and mtp_leak == 0.0, f"Leak: {causal_leak}, {mtp_leak}"

    # 2) Parité exacte gradient MTP checkpointé vs compute_mtp_loss_tensors
    mdl.train()
    x_mtp = torch.randint(0, 256, (2, 40), dtype=torch.long, device=dev)
    hf_1 = torch.randn((2, 40, 64), device=dev, requires_grad=True)
    hf_2 = hf_1.detach().clone().requires_grad_(True)
    lg_d = F.linear(
        hf_1, mdl.core.emb.weight[:BYTE_VOCAB_SIZE], mdl.core.head_bias[:BYTE_VOCAB_SIZE]
    )
    l_tot_ref, l_s1_ref = compute_mtp_loss_tensors(lg_d, mdl.core._compute_mtp_logits(hf_1), x_mtp)
    l_ref = l_tot_ref - l_s1_ref
    l_ckpt = mdl._compute_mtp_loss_checkpointed(hf_2, x_mtp)
    torch.autograd.backward(l_ref)
    torch.autograd.backward(l_ckpt)
    assert hf_1.grad is not None and hf_2.grad is not None
    mtp_grad_err = float((hf_1.grad - hf_2.grad).abs().max().item())
    mdl.zero_grad(set_to_none=True)
    assert mtp_grad_err < 1e-6, f"MTP checkpoint grad err: {mtp_grad_err}"

    # 3) Parité BatchedMuon2D vs Muon2D sur paramètres 2D de `UCLMv3Model`
    mdl_m2 = UCLMv3Model(s_width=64, n_enc_layers=4, py5_memory=py5_raw).to(dev)
    mdl_m2.load_state_dict(mdl.state_dict())
    mp1, _, _, _, _ = build_v3_param_groups(mdl, lr=1e-3)
    mp2, _, _, _, _ = build_v3_param_groups(mdl_m2, lr=1e-3)
    for p1, p2 in zip(mp1, mp2, strict=True):
        g = torch.randn_like(p1) * 0.05
        p1.grad = g.clone()
        p2.grad = g.clone()
    Muon2D(mp1, lr=0.01).step()
    BatchedMuon2D(mp2, lr=0.01).step()
    muon_parity_err = max(
        float((p1 - p2).abs().max().item()) for p1, p2 in zip(mp1, mp2, strict=True)
    )
    mdl.zero_grad(set_to_none=True)
    mdl_m2.zero_grad(set_to_none=True)
    assert muon_parity_err < 1e-5, f"BatchedMuon2D parity err: {muon_parity_err}"

    # 4) `dynamo.explain == [1, 0]` sur `T=256` & `T=511` (`fp32` et `bf16`)
    dynamo_res: dict[str, list[int]] = {}
    mdl.train()
    for t_chk in (256, 511):
        ex_x = torch.randint(0, 256, (2, t_chk), dtype=torch.long, device=dev)
        ex_pp, ex_pm = py5_raw.predict_batch_readonly(ex_x, (b"", b""), lodo_subtract=False)
        e32 = dynamo.explain(lambda x, pp, pm: mdl._forward_prose_train_loss(x, pp, pm, 2))(
            ex_x, ex_pp, ex_pm
        )
        assert e32.graph_count == 1 and e32.graph_break_count == 0, f"fp32 T={t_chk}: {e32}"
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            e16 = dynamo.explain(lambda x, pp, pm: mdl._forward_prose_train_loss(x, pp, pm, 2))(
                ex_x, ex_pp, ex_pm
            )
        assert e16.graph_count == 1 and e16.graph_break_count == 0, f"bf16 T={t_chk}: {e16}"
        dynamo_res[f"T{t_chk}_fp32"] = [int(e32.graph_count), int(e32.graph_break_count)]
        dynamo_res[f"T{t_chk}_bf16"] = [int(e16.graph_count), int(e16.graph_break_count)]

    # 5) Inférence spéculative exacte `v3` (`ReplaySSM` + `RCH P=4` + `Ark-vMF` `#333`) + `B7`
    mdl.eval()
    max_state_err = 0.0
    for p_test in (
        b"",
        b"a",
        b"ab",
        b"abc",
        b"def fibonacci(n): ",
        b"def fibonacci(n): x",
    ):
        ref_2p, st_2p, _ = generate_ar_v3_2pass(mdl, p_test, n_gen=11, n_loops=2, device=dev)
        ref_1p, _st_1p, _ = generate_ar_v3_1pass(mdl, p_test, n_gen=11, n_loops=2, device=dev)
        assert ref_1p == ref_2p, f"1-pass vs 2-pass AR mismatch on len={len(p_test)}"
        for mode in ("mtp", "py5", "cascade"):
            res = generate_speculative_v3(
                mdl, p_test, n_gen=11, mode=mode, k_draft=6, n_loops=2, device=dev, greedy=True
            )
            assert res.generated_bytes == ref_2p, (
                f"Speculative v3 mismatch on {mode} len={len(p_test)}"
            )
            spec_core = res.final_state
            for s_a, s_b in zip(st_2p.core_state.enc_states, spec_core.enc_states, strict=True):
                assert s_a is not None and s_b is not None
                max_state_err = max(max_state_err, float((s_a - s_b).abs().max().item()))
            assert st_2p.core_state.rot_state is not None and spec_core.rot_state is not None
            max_state_err = max(
                max_state_err,
                float((st_2p.core_state.log_weights - spec_core.log_weights).abs().max().item()),
                float((st_2p.core_state.rot_state - spec_core.rot_state).abs().max().item()),
            )
    assert max_state_err < 1e-4, f"State rollback err: {max_state_err}"

    # Contrôle sampling `--sample` (`greedy=False, temperature=0.8`) sur prompt `len % 4 != 0`
    for s_mode in ("mtp", "py5", "cascade"):
        res_smp = generate_speculative_v3(
            mdl,
            b"def sum_sq(xs):",
            n_gen=12,
            mode=s_mode,
            k_draft=6,
            n_loops=2,
            device=dev,
            greedy=False,
            temperature=0.8,
            seed=seed,
        )
        assert len(res_smp.generated_bytes) == 12, f"Sample mode {s_mode} len != 12"

    # Contrôle `B7` explicite (`r_excess > 0` avec atténuation réelle forcée et vérifiée)
    mdl_b7 = UCLMv3Model(s_width=64, n_enc_layers=4, py5_memory=py5_raw, use_fused_c203=True).to(
        dev
    )
    mdl_b7.load_state_dict(mdl.state_dict())
    with torch.no_grad():
        assert mdl_b7.core.write_gate is not None and mdl_b7.core.overwrite_gate is not None
        mdl_b7.core.write_gate.bias.fill_(2.5)
        mdl_b7.core.overwrite_gate.bias.fill_(3.0)
    mdl_b7.eval()
    with torch.inference_mode():
        phrase_b7 = b"Alpha beta gamma delta "
        st_b7 = mdl_b7.ingest_context(
            bytes_to_tensor(phrase_b7 * 2, dev), mdl_b7.init_memory(1, dev), 2
        )
        cand_b7 = bytes_to_tensor(phrase_b7 + b"\x00", dev)
        tr_b7 = _verify_v3_with_trace(mdl_b7, cand_b7, st_b7, n_loops=2)
        lw_att = tr_b7.lw_causal
        assert lw_att is not None
        lw_att_diff = float(
            (lw_att[:, 8, : tr_b7.n_old] - st_b7.core_state.log_weights).abs().max().item()
        )
        assert lw_att_diff > 1e-2, f"Attenuation B7 insuffisante: {lw_att_diff}"
        emitted_b7 = list(phrase_b7[:8]) + [ord("X")]
        rb_b7 = _rollback_v3_after_accept(mdl_b7, st_b7, tr_b7, 8, emitted_b7)
        seq_b7 = mdl_b7.ingest_context(bytes_to_tensor(bytes(emitted_b7), dev), st_b7, n_loops=2)
        b7_lw_err = float(
            (rb_b7.core_state.log_weights - seq_b7.core_state.log_weights).abs().max().item()
        )
        b7_pending_err = float((rb_b7.rch_pending - seq_b7.rch_pending).abs().max().item())
    assert b7_lw_err < 1e-5 and b7_pending_err < 1e-5, (
        f"B7 rollback err: {b7_lw_err}, {b7_pending_err}"
    )

    # 6) Garde `--use-fla` (désactivé sur `T=1`, parité sur `T > 1`)
    fla_prev = is_fla_enabled()
    try:
        set_fla_enabled(False)
        with torch.inference_mode():
            o_no_fla = mdl.score_bytes(probe_t[:, :32], mdl.init_memory(1, dev), n_loops=2)
            o_t1_off = mdl.score_bytes(probe_t[:, :1], mdl.init_memory(1, dev), n_loops=2)
        set_fla_enabled(True)
        with torch.inference_mode():
            o_with_fla = mdl.score_bytes(probe_t[:, :32], mdl.init_memory(1, dev), n_loops=2)
            o_t1_on = mdl.score_bytes(probe_t[:, :1], mdl.init_memory(1, dev), n_loops=2)
        fla_parity_err = float((o_no_fla.probs - o_with_fla.probs).abs().max().item())
        fla_t1_err = float((o_t1_off.probs - o_t1_on.probs).abs().max().item())
        assert fla_t1_err == 0.0 and fla_parity_err < 1e-5
    finally:
        set_fla_enabled(fla_prev)

    # 7) Leviathan exactitude analytique `TV(p_spec, p) === 0`
    p_np = torch.softmax(torch.randn(BYTE_VOCAB_SIZE, dtype=torch.float64), dim=-1).numpy()
    q_np = torch.softmax(torch.randn(BYTE_VOCAB_SIZE, dtype=torch.float64), dim=-1).numpy()
    alpha_vec = np.minimum(1.0, np.divide(p_np, q_np, out=np.ones_like(p_np), where=q_np > 0))
    rej_prob = float(np.sum(q_np * (1.0 - alpha_vec)))
    diff_pos = np.maximum(0.0, p_np - q_np)
    res_dist = diff_pos / float(diff_pos.sum())
    p_spec_exact = q_np * alpha_vec + rej_prob * res_dist
    lev_tv_err = float(0.5 * np.abs(p_spec_exact - p_np).sum())
    assert lev_tv_err <= 1e-12, f"Leviathan TV={lev_tv_err}"

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "params_s64": p_act,
        "kraft_max_err": round(max_kraft, 9),
        "causal_split_T37_err": round(split_37, 9),
        "causal_split_T511_err": round(split_511, 9),
        "stream_T1_err": round(stream_err, 9),
        "causal_leak_max": max(causal_leak, mtp_leak),
        "num_zero_err": max_num_zero,
        "mtp_ckpt_grad_err": round(mtp_grad_err, 9),
        "batched_muon_parity_err": round(muon_parity_err, 9),
        "exact_greedy_match": True,
        "max_state_rollback_err": round(max_state_err, 8),
        "b7_rollback_err": round(b7_lw_err, 9),
        "rch_pending_rollback_err": round(b7_pending_err, 8),
        "fla_t1_diff": fla_t1_err,
        "fla_t32_parity_err": round(fla_parity_err, 9),
        "leviathan_tv_err": lev_tv_err,
        "dynamo": dynamo_res,
    }


# =============================================================================
# 4. Bancs `UCLM v3` (`S=128` qualité, `S=256/512` débit/VRAM, C206-1 exact)
# =============================================================================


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


def _eval_s128_suite[StateT](
    name: str,
    model: LangMemProtocol[StateT],
    module_ref: nn.Module,
    steps: int,
    train_elapsed: float,
    tok_per_sec: float,
    val_fr_win: Tensor,
    test_fr_win: Tensor,
    en_win: Tensor | None,
    eps_b_te: Sequence[LangMemoryEpisode],
    eps_d_te: Sequence[LangP6Episode],
    he_pairs: Sequence[tuple[bytes, bytes]],
    gsm_pairs: Sequence[tuple[bytes, bytes]],
) -> dict[str, object]:
    """Évalue génériquement `UCLMC193Model` ou `UCLMv3Model` (`StateT` typé)."""
    dev = torch.device("cpu")
    module_ref.eval()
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

        t_inf0 = time.perf_counter()
        _ = model.score_bytes(test_fr_win[:8], model.init_memory(8, dev), n_loops=2)
        inf_bps = float(8 * int(test_fr_win.shape[1])) / max(1e-6, time.perf_counter() - t_inf0)

        o_ex = model.score_bytes(test_fr_win[0:1], model.init_memory(1, dev), n_loops=2)
        raw_line = test_fr_win[0].numpy().astype(np.uint8).tobytes()
        ex_good: dict[str, object] | None = None
        ex_bad: dict[str, object] | None = None
        for t in range(16, int(test_fr_win.shape[1])):
            gold_b = int(test_fr_win[0, t].item())
            pred_b = int(o_ex.probs[0, t].argmax().item())
            if gold_b < 33 or gold_b >= 127:
                continue
            rec: dict[str, object] = {
                "prompt_tail": raw_line[max(0, t - 48) : t].decode("utf-8", errors="replace"),
                "expected_byte": chr(gold_b),
                "predicted_byte": chr(pred_b) if 32 <= pred_b < 127 else f"0x{pred_b:02x}",
                "prob_predicted": round(float(o_ex.probs[0, t, pred_b].item()), 4),
                "prob_expected": round(float(o_ex.probs[0, t, gold_b].item()), 4),
            }
            if pred_b == gold_b and ex_good is None:
                ex_good = rec
            if pred_b != gold_b and ex_bad is None:
                ex_bad = rec
            if ex_good is not None and ex_bad is not None:
                break

    p_act, _ = count_active_and_total_params(module_ref)
    out_d: dict[str, object] = {
        "active_params": p_act,
        "train_steps": steps,
        "train_elapsed_s": round(train_elapsed, 2),
        "train_bytes_per_sec": round(tok_per_sec, 1),
        "infer_bytes_per_sec": round(inf_bps, 1),
        "val_fr": {k: round(v, 4) for k, v in sa_val.items()},
        "test_fr": {k: round(v, 4) for k, v in sa_test.items()},
        "wikitext103_en": {k: round(v, 4) for k, v in sa_en.items()},
        "humanevalplus": he_res,
        "gsm8k": gsm_res,
        "suite_b": {k: round(v, 4) for k, v in sb.items()},
        "suite_d": {k: round(v, 4) for k, v in sd.items()},
        "samples": {"good": ex_good, "bad": ex_bad},
    }
    mean4 = _mean_4domain_bpc(out_d)
    out_d["mean4_bpc"] = round(mean4, 4)
    print(
        f"  [{name:14s}] params={p_act:,} | steps={steps} ({tok_per_sec:,.0f} B/s train, {inf_bps:,.0f} B/s inf) "
        f"| test_FR={sa_test['bpc']:.4f} (ctx={sa_test['ctx_sens']:.4f}) EN={sa_en['bpc']:.4f} "
        f"HE+={he_res['bpc']:.4f} GSM={gsm_res['bpc']:.4f} mean4={mean4:.4f} "
        f"| post_b7={sb['post_b7_2hop_acc']:.3f} P6_hall={sd['hallucination_rate_insoluble']:.3f}",
        flush=True,
    )
    return out_d


def _train_eval_s128(
    name: str,
    model: UCLMC193Model | UCLMv3Model,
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
    """Entraîne `UCLM_C193` ou `UCLMv3Model` à iso-temps CPU exact (`S=128, L=6`)."""
    dev = torch.device("cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(dev).train()

    if isinstance(model, UCLMv3Model):
        muon_p, _, adam_groups, _, _ = build_v3_param_groups(model, lr=1.5e-3, weight_decay=0.01)
        opt_muon: Muon2D | BatchedMuon2D = BatchedMuon2D(
            muon_p, lr=0.015, momentum=0.95, weight_decay=0.01
        )
    else:
        muon_p, _, adam_groups, _, _ = build_c193_param_groups(model, lr=1.5e-3, weight_decay=0.01)
        opt_muon = Muon2D(muon_p, lr=0.015, momentum=0.95, weight_decay=0.01)
    opt_adam = torch.optim.AdamW(adam_groups)

    steps = 0
    total_bytes = 0
    seq_len = 256
    batch_size = 8
    t_start = time.perf_counter()

    while (time.perf_counter() - t_start) < budget_s:
        x_u8, shard_ids, starts = sampler.sample_batch(
            batch_size=batch_size, seq_len=seq_len, rng=rng
        )
        p_probs_np, p_meta_np = bounded_py5.predict_prose_batch_np(x_u8, shard_ids, starts)
        x_t = torch.from_numpy(x_u8.astype(np.int64)).to(device=dev)
        p_probs_t = torch.from_numpy(p_probs_np).to(device=dev)
        p_meta_t = torch.from_numpy(p_meta_np).to(device=dev)

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        if isinstance(model, UCLMv3Model):
            loss, _ = model._forward_prose_train_loss(x_t, p_probs_t, p_meta_t, n_loops=2)
        else:
            lg_1, mtp_1 = model._forward_prose_train(x_t, p_probs_t, p_meta_t, n_loops=2)
            loss, _ = compute_mtp_loss_tensors(lg_1, mtp_1, x_t)
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_muon.step()
        opt_adam.step()
        steps += 1
        total_bytes += batch_size * seq_len

    train_elapsed = time.perf_counter() - t_start
    tok_per_sec = float(total_bytes) / max(1e-6, train_elapsed)
    if isinstance(model, UCLMv3Model):
        return _eval_s128_suite(
            name,
            model,
            model,
            steps,
            train_elapsed,
            tok_per_sec,
            val_fr_win,
            test_fr_win,
            en_win,
            eps_b_te,
            eps_d_te,
            he_pairs,
            gsm_pairs,
        )
    return _eval_s128_suite(
        name,
        model,
        model,
        steps,
        train_elapsed,
        tok_per_sec,
        val_fr_win,
        test_fr_win,
        en_win,
        eps_b_te,
        eps_d_te,
        he_pairs,
        gsm_pairs,
    )


def _measure_step_ms(
    model: UCLMC193Model | UCLMv3Model,
    opt_muon: Muon2D | BatchedMuon2D,
    opt_adam: torch.optim.AdamW,
    x: Tensor,
    pp: Tensor,
    pm: Tensor,
) -> float:
    """Mesure le temps réel d'un pas d'entraînement `step1 + MTP k=4` après échauffement."""

    def _one_step() -> None:
        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        if isinstance(model, UCLMv3Model):
            loss, _ = model._forward_prose_train_loss(x, pp, pm, 2)
        else:
            lg1, mtp1 = model._forward_prose_train(x, pp, pm, 2)
            loss, _ = compute_mtp_loss_tensors(lg1, mtp1, x)
        torch.autograd.backward(loss)
        opt_muon.step()
        opt_adam.step()

    _one_step()
    ts = time.perf_counter()
    _one_step()
    return 1e3 * (time.perf_counter() - ts)


def _probe_scale_throughput(seed: int = 207) -> dict[str, object]:
    """Mesure le débit réel d'entraînement `S=256` et `S=512` (`UCLMv3` vs `UCLM_C193`, `0` mock)."""
    dev = torch.device("cpu")
    torch.manual_seed(seed)
    scales: dict[str, object] = {}
    for s_w, l_enc, b_sz, t_len in ((256, 8, 8, 256), (512, 8, 2, 256)):
        x = torch.randint(0, 256, (b_sz, t_len), dtype=torch.long, device=dev)
        pp = torch.softmax(torch.randn(b_sz, t_len, BYTE_VOCAB_SIZE), dim=-1)
        pm = torch.randn(b_sz, t_len, 2)
        row: dict[str, dict[str, float | int]] = {}
        for label, is_v3 in ((f"C193_S{s_w}", False), (f"UCLMv3_S{s_w}", True)):
            if is_v3:
                m_cur: UCLMC193Model | UCLMv3Model = UCLMv3Model(
                    s_width=s_w, n_enc_layers=l_enc, use_py5=True, use_fused_c203=True
                ).to(dev)
                m_cur.train()
                p_act, _ = count_active_and_total_params(m_cur)
                assert isinstance(m_cur, UCLMv3Model)
                mp, _, ag, _, _ = build_v3_param_groups(m_cur, lr=1.5e-3)
                om: Muon2D | BatchedMuon2D = BatchedMuon2D(
                    mp, lr=0.015, momentum=0.95, weight_decay=0.01
                )
                oa = torch.optim.AdamW(ag)
            else:
                m_cur = UCLMC193Model(
                    s_width=s_w, n_enc_layers=l_enc, use_living_mem=True, use_py5=True
                ).to(dev)
                m_cur.train()
                p_act, _ = count_active_and_total_params(m_cur)
                mp0, _, ag0, _, _ = build_c193_param_groups(m_cur, lr=1.5e-3)
                om = Muon2D(mp0, lr=0.015, momentum=0.95, weight_decay=0.01)
                oa = torch.optim.AdamW(ag0)
            step_ms = _measure_step_ms(m_cur, om, oa, x, pp, pm)
            bps = float(b_sz * t_len) / max(1e-6, step_ms / 1e3)
            row[label] = {
                "active_params": p_act,
                "step_ms": round(step_ms, 1),
                "train_bytes_per_sec": round(bps, 1),
            }
        sp = float(row[f"C193_S{s_w}"]["step_ms"]) / max(
            1e-6, float(row[f"UCLMv3_S{s_w}"]["step_ms"])
        )
        row[f"UCLMv3_S{s_w}"]["speedup_vs_c193_x"] = round(sp, 3)
        print(
            f"  [Débit S={s_w} B={b_sz} T={t_len}] C193={row[f'C193_S{s_w}']['step_ms']}ms "
            f"({row[f'C193_S{s_w}']['train_bytes_per_sec']} B/s) | UCLMv3={row[f'UCLMv3_S{s_w}']['step_ms']}ms "
            f"({row[f'UCLMv3_S{s_w}']['train_bytes_per_sec']} B/s, {sp:.2f}x)",
            flush=True,
        )
        scales[f"S{s_w}"] = row
    # VRAM analytique des tenseurs MTP [B, T, 256] fp32 (logits + probs) à T=2048 : 4x -> 1x
    scales["mtp_vram_analytical_mb_T2048_B8"] = {
        "c193_4_horizons_mb": round(4.0 * 2.0 * 8 * 2048 * 256 * 4 / (1024**2), 2),
        "uclm_v3_ckpt_1_horizon_mb": round(1.0 * 2.0 * 8 * 2048 * 256 * 4 / (1024**2), 2),
    }
    return scales


def run_uclm_v3_benchmark(budget_s: float = 45.0, seed: int = 207) -> dict[str, object]:
    """Exécute `N0` + campagne `UCLM v3` (`S=128` qualité, `S=256/512` débit, `C206-1` spéculatif)."""
    t0 = time.perf_counter()
    print(
        "=== UCLM v3 : N0 + S=128 (45s) + S=256/512 débit + Inférence spéculative exacte ===",
        flush=True,
    )
    n0 = verify_uclm_v3_n0_invariants(seed=seed)
    print(
        f"  N0 PASS ({n0['elapsed_s']}s) | dynamo={n0['dynamo']} | exact_match={n0['exact_greedy_match']} "
        f"| b7_rb={n0['b7_rollback_err']} | fla_T1={n0['fla_t1_diff']}",
        flush=True,
    )

    dev = torch.device("cpu")
    sampler = MultiDomainShardSampler(data_dir=TRAIN_MULTIDOMAIN_DIR)
    bounded_py5 = BoundedLODOPitmanYor.fit_bounded(
        sampler, max_bytes=16_000_000, max_order=5, discount=0.72
    )
    raw_fr = VALID_CORPUS_PATH.read_bytes()
    val_fr_win = _load_windows_from_bytes(raw_fr[:VAL_BYTE_CUTOFF], n_max=16)
    test_fr_win = _load_windows_from_bytes(raw_fr[VAL_BYTE_CUTOFF:], n_max=16)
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
    py5_mem = bounded_py5.py5

    m_c193 = UCLMC193Model(
        s_width=128, n_enc_layers=6, py5_memory=py5_mem, use_living_mem=True, use_py5=True
    )
    m_v3 = UCLMv3Model(
        s_width=128, n_enc_layers=6, py5_memory=py5_mem, use_py5=True, use_fused_c203=True
    )
    res_c193 = _train_eval_s128(
        "C193_S128",
        m_c193,
        sampler,
        bounded_py5,
        val_fr_win,
        test_fr_win,
        en_win,
        eps_b_te,
        eps_d_te,
        he_pairs,
        gsm_pairs,
        budget_s,
        seed,
    )
    res_v3 = _train_eval_s128(
        "UCLMv3_S128",
        m_v3,
        sampler,
        bounded_py5,
        val_fr_win,
        test_fr_win,
        en_win,
        eps_b_te,
        eps_d_te,
        he_pairs,
        gsm_pairs,
        budget_s,
        seed,
    )

    scale_probe = _probe_scale_throughput(seed=seed)

    # Inférence spéculative exacte C206-1 sur `m_v3` entraîné (`S=128`, 4 prompts réels, n_gen=24)
    corpus_idx: ShardedMemmapCorpusIndex | None = None
    if (CACHE_1GB_DIR / "general_fr" / "sa.i32").exists():
        corpus_idx, _ = ShardedMemmapCorpusIndex.build_or_load_1gb(cache_dir=CACHE_1GB_DIR)

    prompts = _build_real_prompts()
    n_gen = 24
    ar_refs: dict[str, _ArRef] = {}
    for dom, p_bytes in prompts.items():
        g2, _, e2 = generate_ar_v3_2pass(m_v3, p_bytes, n_gen=n_gen, n_loops=2, device=dev)
        g1, _, e1 = generate_ar_v3_1pass(m_v3, p_bytes, n_gen=n_gen, n_loops=2, device=dev)
        assert g1 == g2
        ar_refs[dom] = _ArRef(
            out_bytes=g2,
            elapsed_1pass_s=e1,
            bytes_per_sec_1pass=round(float(n_gen) / max(1e-6, e1), 2),
            elapsed_2pass_s=e2,
            bytes_per_sec_2pass=round(float(n_gen) / max(1e-6, e2), 2),
        )

    spec_cfgs: list[tuple[str, str, int, ShardedMemmapCorpusIndex | None]] = [
        ("MTP_k4_only_K3", "mtp", 3, None),
        ("PY5_only_K8", "py5", 8, None),
        ("Cascade_SAM_PY5_MTP_K8", "cascade", 8, None),
    ]
    if corpus_idx is not None:
        spec_cfgs.append(("Cascade_SA1GB_K8", "cascade_sa", 8, corpus_idx))

    spec_results: dict[str, object] = {}
    spec_samples: list[tuple[float, dict[str, object]]] = []
    for cfg_name, mode, k_d, c_idx in spec_cfgs:
        taus: list[float] = []
        bps_l: list[float] = []
        sp1_l: list[float] = []
        dom_out: dict[str, object] = {}
        exact_all = True
        for dom, p_bytes in prompts.items():
            res = generate_speculative_v3(
                m_v3,
                p_bytes,
                n_gen=n_gen,
                mode=mode,
                k_draft=k_d,
                n_loops=2,
                device=dev,
                corpus_idx=c_idx,
                greedy=True,
                seed=seed,
            )
            ok = res.generated_bytes == ar_refs[dom].out_bytes
            assert ok, f"Exact match violé sur {cfg_name}/{dom}"
            exact_all = exact_all and ok
            sp1 = res.bytes_per_sec / max(1e-6, ar_refs[dom].bytes_per_sec_1pass)
            taus.append(res.bytes_per_verify)
            bps_l.append(res.bytes_per_sec)
            sp1_l.append(sp1)
            dom_out[dom] = {
                "bytes_per_verify": res.bytes_per_verify,
                "bytes_per_sec_cpu": res.bytes_per_sec,
                "speedup_cpu_1pass_x": round(sp1, 2),
                "exact_greedy_match": ok,
            }
            spec_samples.append(
                (
                    res.bytes_per_verify,
                    {
                        "config": cfg_name,
                        "domain": dom,
                        "bytes_per_verify": res.bytes_per_verify,
                        "speedup_cpu_1pass_x": round(sp1, 2),
                        "prompt_tail": p_bytes[-64:].decode("utf-8", errors="replace"),
                        "generated_text": res.generated_bytes.decode("utf-8", errors="replace"),
                    },
                )
            )
        m_tau = sum(taus) / float(len(taus))
        m_bps = sum(bps_l) / float(len(bps_l))
        m_sp1 = sum(sp1_l) / float(len(sp1_l))
        proj = _gpu_l4_projection(m_tau, k_d)
        spec_results[cfg_name] = {
            "exact_greedy_match": exact_all,
            "mean_bytes_per_verify": round(m_tau, 3),
            "mean_bytes_per_sec_cpu": round(m_bps, 2),
            "mean_speedup_cpu_1pass_x": round(m_sp1, 2),
            "gpu_l4_projection": proj,
            "domains": dom_out,
        }
        print(
            f"  [Spec v3 {cfg_name:22s}] tau={m_tau:5.2f} B/verif | CPU={m_bps:6.1f} B/s "
            f"(1p={m_sp1:.2f}x) | L4_proj={proj['estimated_l4_speedup_x']:.2f}x | exact={exact_all}",
            flush=True,
        )

    payload: dict[str, object] = {
        "experiment_id": "UCLM_V3_UNIFIED",
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "n0_invariants": n0,
        "s128_isotime_quality": {
            "budget_s": budget_s,
            "C193_S128": res_c193,
            "UCLMv3_S128": res_v3,
        },
        "scale_throughput_and_vram": scale_probe,
        "speculative_inference_v3": {
            "ar_1pass_bytes_per_sec": {d: v.bytes_per_sec_1pass for d, v in ar_refs.items()},
            "configs": spec_results,
            "samples": {
                "fast_high_accept": max(spec_samples, key=lambda r: r[0])[1],
                "slow_low_accept": min(spec_samples, key=lambda r: r[0])[1],
            },
        },
    }
    RESULTS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Résultats UCLM v3 -> {RESULTS_OUT_PATH}", flush=True)
    return payload


def _run_prompt_cli(args: argparse.Namespace) -> None:
    """Mode CLI `--prompt` : génère avec `generate_speculative_v3` (CPU/CUDA, exact)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    py5_mem = load_memory(Path(args.mem), dev)[1] if args.mem and Path(args.mem).exists() else None
    mdl = UCLMv3Model(s_width=args.s_width, n_enc_layers=args.n_enc_layers, py5_memory=py5_mem).to(
        dev
    )
    if args.ckpt and Path(args.ckpt).exists():
        blob = torch.load(args.ckpt, map_location=dev, weights_only=False)
        sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        mdl.load_state_dict(sd, strict=True)
    corpus_idx = (
        ShardedMemmapCorpusIndex.build_or_load_1gb(cache_dir=CACHE_1GB_DIR)[0]
        if args.use_sa1gb and (CACHE_1GB_DIR / "general_fr" / "sa.i32").exists()
        else None
    )
    res = generate_speculative_v3(
        mdl,
        args.prompt.encode("utf-8"),
        n_gen=args.n_gen,
        mode="cascade_sa" if corpus_idx is not None else "cascade",
        k_draft=args.k_draft,
        n_loops=args.n_loops,
        device=dev,
        corpus_idx=corpus_idx,
        greedy=not args.sample,
        temperature=args.temp,
    )
    out_d = {
        "prompt": args.prompt,
        "generated_text": res.generated_bytes.decode("utf-8", errors="replace"),
        "bytes_per_verify": res.bytes_per_verify,
        "bytes_per_sec": res.bytes_per_sec,
        "fla_available": is_fla_available(),
        "fla_enabled": is_fla_enabled(),
    }
    print(json.dumps(out_d, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    """Point d'entrée CLI `UCLM v3` (`--n0-only`, `--bench`, `--prompt`, `--use-fla`)."""
    parser = argparse.ArgumentParser(description="UCLM v3 — RCH-MSGDN + C203 + ReplaySSM C206-1")
    parser.add_argument(
        "--n0-only", action="store_true", help="Vérifie uniquement les invariants N0"
    )
    parser.add_argument(
        "--bench", action="store_true", help="Lance le banc complet S=128/256/512 + C206"
    )
    parser.add_argument(
        "--prompt", type=str, default=None, help="Prompt texte pour inférence spéculative"
    )
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint UCLMv3 optionnel")
    parser.add_argument("--mem", type=str, default=None, help="Mémoire PY5 (.pt) optionnelle")
    parser.add_argument("--s-width", type=int, default=128, help="Largeur S (mode --prompt)")
    parser.add_argument("--n-enc-layers", type=int, default=6, help="Nombre de couches encodeur")
    parser.add_argument("--n-gen", type=int, default=32, help="Octets générés (--prompt)")
    parser.add_argument("--k-draft", type=int, default=8, help="Horizon draft spéculatif")
    parser.add_argument("--n-loops", type=int, default=2, help="Boucles autonomes R")
    parser.add_argument("--budget-s", type=float, default=45.0, help="Budget iso-temps S=128 (s)")
    parser.add_argument("--seed", type=int, default=207, help="Graine")
    parser.add_argument(
        "--use-sa1gb", action="store_true", help="Active l'index C196 1Go (--prompt)"
    )
    parser.add_argument(
        "--sample", action="store_true", help="Échantillonnage exact Leviathan (--prompt)"
    )
    parser.add_argument("--temp", type=float, default=1.0, help="Température (--sample)")
    parser.add_argument(
        "--use-fla",
        action="store_true",
        help="Active fla-core sur CUDA T>1 d_k>=16 (désactivé sur T=1)",
    )
    args = parser.parse_args()

    set_fla_enabled(bool(args.use_fla))
    if args.n0_only:
        print(
            json.dumps(verify_uclm_v3_n0_invariants(seed=args.seed), indent=2, ensure_ascii=False)
        )
        return
    if args.prompt is not None:
        _run_prompt_cli(args)
        return
    run_uclm_v3_benchmark(budget_s=args.budget_s, seed=args.seed)


if __name__ == "__main__":
    main()
