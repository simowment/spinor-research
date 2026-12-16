r"""C197 — Couplage Hybride `UCLM C194 S=512` + `C196 NPM-MDL` (`Kraft = 1.0`, CPU seul, `0` ré-entraînement).

Combine directement :
  1. Le modèle neuronal `UCLMC193Model` (`S=512`, `35,43 M`, checkpoint `c194_UCLM_C193_S512.pt` +
     table `PY5` `c194_UCLM_C193_S512_mem.pt`, zéro ré-entraînement).
  2. Le moteur non-paramétrique `C196` (`UnboundedCorpusSuffixIndex` SA-IS `256 Mo` multi-domaines
     + gabarits alpha-invariants appris sur `train` + graphe épisodique versionné `B7/BWT=0` + `P6`).

Loi de couplage causale exacte (`|V| = 256`, `Kraft = 1.0`, zéro fuite future, zéro parseur câblé) :
  - À chaque octet `t`, mélange bayésien préquentiel online entre `P_UCLM(. | <t)` et `P_SA(. | <t)`
    avec pondération logarithmique par les regrets passés (`< t`) et bonus de correspondance
    exacte `log(1 + max(0, k_hit - py5_order))` au-delà de l'ordre `PY5` (`5`).
  - Sur déduction ou abstention épisodique causale `P_ep(. | <t)` de confiance `conf_ep` issue de
    `M_{<t}`, mélange convexe `(1 - conf_ep) * P_base + conf_ep * P_ep`.

Commandes :
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c197_hybrid_uclm_npm.py --n0-only
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --project oracle python -u oracle/c197_hybrid_uclm_npm.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT))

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
from oracle.c191_uclm_gpu_scale import MTPForwardOutput
from oracle.c193_frontier_arena import (
    BENCHMARKS_ROOT,
    TRAIN_MULTIDOMAIN_DIR,
    WIKITEXT_TEST_PATH,
    MultiDomainShardSampler,
    UCLMC193MemoryState,
    UCLMC193Model,
    _ArenaEvalProto,
    _evaluate_arc_agi_1_generic,
    _load_mcq_items,
    _load_reference_pairs,
    _load_windows_from_bytes,
    build_arena_models,
    evaluate_babilong_qa1,
    evaluate_mcq_benchmark,
    evaluate_persistent_memory_1shot,
    evaluate_reference_bpc_benchmark,
    load_memory,
)
from oracle.c196_nonparam_engine import (
    AlphaRuleTemplate,
    NPMMDLEngine,
    NPMMDLState,
    UnboundedCorpusSuffixIndex,
    VersionedEdge,
    _anti_unify_three_slot_pair,
    _anti_unify_two_slot_pair,
    _build_active_graph,
    _byte_lcp_len,
    _byte_lcs_len,
    _eval_npm_suite_disk_persistence,
    _extract_edges_from_chunk,
    _get_c_sais_lib,
    _split_lines_by_repeated_end,
    permute_templates,
)

CKPT_PATH: Path = ROOT / "outputs" / "checkpoints" / "c194_UCLM_C193_S512.pt"
CKPT_MEM_PATH: Path = ROOT / "outputs" / "checkpoints" / "c194_UCLM_C193_S512_mem.pt"
CACHE_1GB_DIR: Path = ROOT / "data" / "cache" / "c196_index_1gb"
RESULTS_OUT_PATH: Path = ROOT / "experiments" / "research" / "results" / "c197_hybrid_v2_1gb.json"


@dataclass(frozen=True)
class _MemmapShard:
    """Un shard SA-IS persisté sur disque et mappé en mémoire (`np.memmap`)."""

    name: str
    n_bytes: int
    text_mm: NDArray[np.uint8]
    sa_mm: NDArray[np.int32]
    cnt0: NDArray[np.uint64]
    cnt1: NDArray[np.uint64]


class ShardedMemmapCorpusIndex(UnboundedCorpusSuffixIndex):
    """Index `C196` shardé `1,0 Go` sur disque (`memmap`), requêté par match causal maximal."""

    def __init__(
        self,
        shards: Sequence[_MemmapShard],
        max_ctx: int = 64,
        discount: float = 0.72,
        theta: float = 1.0,
        build_sec: float = 0.0,
    ) -> None:
        self.shards = tuple(shards)
        self.max_ctx = max(8, int(max_ctx))
        self.discount = float(discount)
        self.theta = float(theta)
        self.lib = _get_c_sais_lib()
        self.n_bytes = int(sum(s.n_bytes for s in self.shards))
        self.cnt0 = np.sum([s.cnt0 for s in self.shards], axis=0).astype(np.uint64)
        self.cnt1 = np.sum([s.cnt1 for s in self.shards], axis=0).astype(np.uint64)
        self.build_sec = float(build_sec)
        self.ram_bytes = int(
            sum(s.cnt0.nbytes + s.cnt1.nbytes for s in self.shards)
        )  # Données/SA vivent en memmap OS

    @classmethod
    def build_or_load_1gb(
        cls,
        cache_dir: Path = CACHE_1GB_DIR,
        shard_caps_mb: Sequence[tuple[str, int]] = (
            ("general_fr.txt", 620),
            ("general_en.txt", 200),
            ("code_python.txt", 100),
            ("math_think.txt", 100),
        ),
        max_ctx: int = 64,
        discount: float = 0.72,
        theta: float = 1.0,
    ) -> tuple[ShardedMemmapCorpusIndex, dict[str, int]]:
        """Construit (ou recharge via `memmap`) les 4 shards SA-IS totalisant ~`1,0 Go`."""
        t0 = time.perf_counter()
        cache_dir.mkdir(parents=True, exist_ok=True)
        lib = _get_c_sais_lib()
        shards: list[_MemmapShard] = []
        covered: dict[str, int] = {}

        for fname, cap_mb in shard_caps_mb:
            src_path = TRAIN_MULTIDOMAIN_DIR / fname
            assert src_path.exists(), f"Shard introuvable : {src_path}"
            shard_name = fname.removesuffix(".txt")
            cap_bytes = int(cap_mb) * 1_000_000
            file_size = int(src_path.stat().st_size)
            use_bytes = min(cap_bytes, file_size)
            covered[shard_name] = use_bytes

            s_dir = cache_dir / shard_name
            s_dir.mkdir(parents=True, exist_ok=True)
            meta_p = s_dir / "meta.json"
            text_p = s_dir / "text.bin"
            sa_p = s_dir / "sa.i32"
            cnt_p = s_dir / "counts.npz"

            need_build = True
            if meta_p.exists() and text_p.exists() and sa_p.exists() and cnt_p.exists():
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if int(meta.get("n_bytes", -1)) == use_bytes:
                    need_build = False

            if need_build:
                print(
                    f"  [Cache 1Go] Construction SA-IS shard `{shard_name}` ({use_bytes / 1e6:.1f} Mo)...",
                    flush=True,
                )
                with src_path.open("rb") as fh:
                    raw_b = fh.read(use_bytes)
                arr_u8 = np.frombuffer(raw_b, dtype=np.uint8).copy()
                del raw_b
                sa_arr = np.empty((use_bytes,), dtype=np.int32)
                cnt0 = np.zeros((BYTE_VOCAB_SIZE,), dtype=np.uint64)
                cnt1 = np.zeros((BYTE_VOCAB_SIZE * BYTE_VOCAB_SIZE,), dtype=np.uint64)
                rc = lib.build_sa_u8(arr_u8, sa_arr, cnt0, cnt1)
                assert rc == 0, f"Échec SA-IS sur {shard_name}: rc={rc}"

                tmp_t = s_dir / "text.bin.tmp"
                tmp_s = s_dir / "sa.i32.tmp"
                arr_u8.tofile(tmp_t)
                sa_arr.tofile(tmp_s)
                del arr_u8, sa_arr
                tmp_t.replace(text_p)
                tmp_s.replace(sa_p)
                np.savez(cnt_p, cnt0=cnt0, cnt1=cnt1)
                meta_p.write_text(json.dumps({"n_bytes": use_bytes}), encoding="utf-8")

            text_mm = np.memmap(text_p, dtype=np.uint8, mode="r", shape=(use_bytes,))
            sa_mm = np.memmap(sa_p, dtype=np.int32, mode="r", shape=(use_bytes,))
            cnt_npz = np.load(cnt_p)
            cnt0_a = np.ascontiguousarray(cnt_npz["cnt0"], dtype=np.uint64)
            cnt1_a = np.ascontiguousarray(cnt_npz["cnt1"], dtype=np.uint64)
            shards.append(
                _MemmapShard(
                    name=shard_name,
                    n_bytes=use_bytes,
                    text_mm=text_mm,
                    sa_mm=sa_mm,
                    cnt0=cnt0_a,
                    cnt1=cnt1_a,
                )
            )

        idx = cls(
            shards=shards,
            max_ctx=max_ctx,
            discount=discount,
            theta=theta,
            build_sec=time.perf_counter() - t0,
        )
        return idx, covered

    def predict_seq_np(
        self,
        seq_u8: NDArray[np.uint8],
        tail_bytes: bytes,
        lodo_span: tuple[int, int] = (-1, -1),
    ) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
        """Interroge les 4 shards `memmap` et pondère par longueur maximale de match causal."""
        _ = lodo_span
        t_len = int(seq_u8.shape[0])
        if t_len == 0:
            return np.zeros((0, BYTE_VOCAB_SIZE), dtype=np.float32), np.zeros((0,), dtype=np.int32)
        tail_trim = tail_bytes[-self.max_ctx :]
        tail_u8 = np.frombuffer(tail_trim, dtype=np.uint8)
        hist_u8 = np.ascontiguousarray(np.concatenate([tail_u8, seq_u8], axis=0), dtype=np.uint8)

        n_s = len(self.shards)
        p_stack = np.empty((n_s, t_len, BYTE_VOCAB_SIZE), dtype=np.float32)
        k_stack = np.empty((n_s, t_len), dtype=np.int32)
        for s_i, shard in enumerate(self.shards):
            self.lib.query_seq_py_probs(
                shard.text_mm,
                shard.sa_mm,
                shard.cnt0,
                shard.cnt1,
                hist_u8,
                len(tail_u8),
                t_len,
                self.max_ctx,
                self.discount,
                self.theta,
                -1,
                -1,
                p_stack[s_i],
                k_stack[s_i],
            )

        k_max = np.max(k_stack, axis=0)  # [T]
        w_log = 2.0 * (k_stack.astype(np.float64) - k_max[None, :].astype(np.float64))
        w = np.exp(w_log)
        w /= w.sum(axis=0, keepdims=True)
        p_out = np.sum(w[:, :, None] * p_stack.astype(np.float64), axis=0)
        p_out = np.maximum(p_out, 1e-12)
        p_out /= p_out.sum(axis=-1, keepdims=True)
        return p_out.astype(np.float32), k_max.astype(np.int32)


@dataclass(frozen=True)
class C197HybridState:
    """État complet hybride `C197` (`UCLMC193MemoryState` + états `NPM` + regrets préquentiels)."""

    uclm_state: UCLMC193MemoryState
    npm_states: tuple[NPMMDLState, ...]
    r_uclm: tuple[float, ...]
    r_sa: tuple[float, ...]


def _serialize_npm_state(npm_st: NPMMDLState) -> dict[str, object]:
    """Sérialise un `NPMMDLState` scalaire en dictionnaire JSON pur."""
    return {
        "tail_hex": npm_st.tail_bytes.hex(),
        "next_ts": int(npm_st.next_ts),
        "regrets": [float(x) for x in npm_st.regrets],
        "last_raw_hex": npm_st.last_raw_context.hex(),
        "pending_hex": npm_st.pending_line.hex(),
        "edges": [
            {
                "src": e.src.hex(),
                "rel": e.rel.hex(),
                "targets": [t.hex() for t in e.targets],
                "version_ts": int(e.version_ts),
            }
            for e in npm_st.edges
        ],
    }


def _deserialize_npm_state(obj: dict[str, object]) -> NPMMDLState:
    """Reconstruit un `NPMMDLState` depuis un dictionnaire JSON validé."""
    edges_raw = obj["edges"]
    assert isinstance(edges_raw, list)
    edges_list: list[VersionedEdge] = []
    for r in edges_raw:
        if not isinstance(r, dict):
            continue
        tgts_raw = r["targets"]
        assert isinstance(tgts_raw, list)
        ts_raw = r["version_ts"]
        assert isinstance(ts_raw, int)
        edges_list.append(
            VersionedEdge(
                src=bytes.fromhex(str(r["src"])),
                rel=bytes.fromhex(str(r["rel"])),
                targets=tuple(bytes.fromhex(str(x)) for x in tgts_raw),
                version_ts=ts_raw,
            )
        )
    regs_raw = obj["regrets"]
    assert isinstance(regs_raw, list) and len(regs_raw) == 4
    regs_f = [float(x) for x in regs_raw if isinstance(x, (int, float))]
    assert len(regs_f) == 4
    next_ts_raw = obj["next_ts"]
    assert isinstance(next_ts_raw, int)
    return NPMMDLState(
        tail_bytes=bytes.fromhex(str(obj["tail_hex"])),
        edges=tuple(edges_list),
        next_ts=next_ts_raw,
        regrets=(regs_f[0], regs_f[1], regs_f[2], regs_f[3]),
        last_raw_context=bytes.fromhex(str(obj["last_raw_hex"])),
        pending_line=bytes.fromhex(str(obj.get("pending_hex", ""))),
    )


def save_c197_memory(path: Path, state: C197HybridState) -> None:
    """Sauvegarde atomiquement `(UCLMC193MemoryState, NPMMDLState, regrets)` (`weights_only=True`)."""
    uclm = state.uclm_state
    tensors: dict[str, Tensor] = {
        "last_byte": uclm.last_byte.detach().cpu().long(),
        "keys_1": uclm.keys_1.detach().cpu().float(),
        "keys_2": uclm.keys_2.detach().cpu().float(),
        "vals": uclm.vals.detach().cpu().float(),
        "log_weights": uclm.log_weights.detach().cpu().float(),
    }
    if uclm.rot_state is not None:
        tensors["rot_state"] = uclm.rot_state.detach().cpu().float()
    if uclm.last_h is not None:
        tensors["last_h"] = uclm.last_h.detach().cpu().float()
    enc_present: list[bool] = []
    for idx, st in enumerate(uclm.enc_states):
        has_st = st is not None
        enc_present.append(has_st)
        if st is not None:
            tensors[f"enc_state_{idx}"] = st.detach().cpu().float()

    meta: dict[str, object] = {
        "enc_present": enc_present,
        "tail_bytes_hex": [b.hex() for b in uclm.tail_bytes],
        "lemma_entries": [
            {"id": lid, "bytes_hex": lb.hex(), "start": st, "end": en}
            for lid, lb, st, en in uclm.lemma_entries
        ],
        "npm_states": [_serialize_npm_state(st) for st in state.npm_states],
        "r_uclm": [float(x) for x in state.r_uclm],
        "r_sa": [float(x) for x in state.r_sa],
    }
    meta_bytes = json.dumps(meta, ensure_ascii=True).encode("utf-8")
    tensors["meta_json_u8"] = torch.tensor(list(meta_bytes), dtype=torch.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(tensors, tmp)
    os.replace(tmp, path)


def load_c197_memory(path: Path, device: torch.device) -> C197HybridState:
    """Recharge un état `C197HybridState` depuis disque en mode strict `weights_only=True`."""
    blob_raw = torch.load(path, map_location="cpu", weights_only=True)
    assert isinstance(blob_raw, dict)
    tensors: dict[str, Tensor] = {str(k): v for k, v in blob_raw.items() if isinstance(v, Tensor)}
    meta_bytes = bytes(int(x) for x in tensors["meta_json_u8"].tolist())
    meta_obj = json.loads(meta_bytes.decode("utf-8"))
    assert isinstance(meta_obj, dict)

    enc_present_raw = meta_obj["enc_present"]
    assert isinstance(enc_present_raw, list)
    enc_states: list[Tensor | None] = []
    for idx, has_st in enumerate(enc_present_raw):
        if bool(has_st):
            enc_states.append(tensors[f"enc_state_{idx}"].to(device=device, dtype=torch.float32))
        else:
            enc_states.append(None)

    tail_hex_raw = meta_obj["tail_bytes_hex"]
    assert isinstance(tail_hex_raw, list)
    tail_bytes = tuple(bytes.fromhex(str(h)) for h in tail_hex_raw)

    lemmas_raw = meta_obj["lemma_entries"]
    assert isinstance(lemmas_raw, list)
    lemma_entries: list[tuple[str, bytes, int, int]] = []
    for item in lemmas_raw:
        assert isinstance(item, dict)
        lemma_entries.append(
            (
                str(item["id"]),
                bytes.fromhex(str(item["bytes_hex"])),
                int(item["start"]),
                int(item["end"]),
            )
        )

    uclm_state = UCLMC193MemoryState(
        rot_state=(
            tensors["rot_state"].to(device=device, dtype=torch.float32)
            if "rot_state" in tensors
            else None
        ),
        enc_states=tuple(enc_states),
        last_byte=tensors["last_byte"].to(device=device, dtype=torch.long),
        last_h=(
            tensors["last_h"].to(device=device, dtype=torch.float32)
            if "last_h" in tensors
            else None
        ),
        tail_bytes=tail_bytes,
        keys_1=tensors["keys_1"].to(device=device, dtype=torch.float32),
        keys_2=tensors["keys_2"].to(device=device, dtype=torch.float32),
        vals=tensors["vals"].to(device=device, dtype=torch.float32),
        log_weights=tensors["log_weights"].to(device=device, dtype=torch.float32),
        lemma_entries=tuple(lemma_entries),
    )

    npm_raw = meta_obj["npm_states"]
    assert isinstance(npm_raw, list)
    npm_states = tuple(_deserialize_npm_state(row) for row in npm_raw if isinstance(row, dict))
    ru_raw = meta_obj["r_uclm"]
    rs_raw = meta_obj["r_sa"]
    assert isinstance(ru_raw, list) and isinstance(rs_raw, list)
    ru_vals = tuple(float(x) for x in ru_raw if isinstance(x, (int, float)))
    rs_vals = tuple(float(x) for x in rs_raw if isinstance(x, (int, float)))
    return C197HybridState(
        uclm_state=uclm_state,
        npm_states=npm_states,
        r_uclm=ru_vals,
        r_sa=rs_vals,
    )


class C197HybridEngine:
    """Moteur hybride `C197` (`UCLMC193Model` + `NPMMDLEngine`, `Kraft = 1.0`, `0` ré-entraînement)."""

    def __init__(
        self,
        uclm_model: UCLMC193Model,
        npm_engine: NPMMDLEngine,
        eta_mix: float = 0.15,
        gamma_mix: float = 0.98,
        alpha_match: float = 2.2,
        prior_log_odds_base: float = -7.0,
    ) -> None:
        self.uclm_model = uclm_model
        self.npm_engine = npm_engine
        self.eta_mix = float(eta_mix)
        self.gamma_mix = float(gamma_mix)
        self.alpha_match = float(alpha_match)
        self.prior_log_odds_base = float(prior_log_odds_base)
        self.py5_order = max(0, int(uclm_model.py5_max_order))

    def init_memory(self, batch_size: int, device: torch.device) -> C197HybridState:
        """Initialise l'état conjoint `(UCLM, NPM-MDL, regrets préquentiels)`."""
        u_state = self.uclm_model.init_memory(batch_size, device)
        n_states = tuple(
            self.npm_engine.init_memory(1, device) for _ in range(max(1, int(batch_size)))
        )
        zeros = tuple(0.0 for _ in range(max(1, int(batch_size))))
        return C197HybridState(
            uclm_state=u_state,
            npm_states=n_states,
            r_uclm=zeros,
            r_sa=zeros,
        )

    @torch.no_grad()
    def _forward_uclm_unified(
        self,
        byte_seq: Tensor,
        uclm_state: UCLMC193MemoryState,
        n_loops: int,
        update_state: bool,
    ) -> tuple[NDArray[np.float32], UCLMC193MemoryState]:
        """Exécute `UCLMC193Model` en 1 passe pour obtenir `P_UCLM` et (optionnellement) l'état suivant."""
        h_enc, h_addr, prev_in, next_rot, next_states, p_probs, p_meta, new_tails = (
            self.uclm_model._encode_sequence(
                byte_seq,
                uclm_state,
                update_tails=update_state,
            )
        )
        k1_all, k2_all, v_all, lw_final, lw_causal = (
            self.uclm_model._causal_memory_update_vectorized(
                h_enc, h_addr, prev_in, uclm_state, collect_snapshots=True
            )
        )
        h_out, z_proj_f, p_miss, p_conf, p_alive = self.uclm_model._run_autonomous_loop(
            h_enc, h_addr, k1_all, k2_all, v_all, lw_causal, n_loops=n_loops
        )
        hf = self.uclm_model.ln_f(h_out)
        logits = self.uclm_model._compute_logits_from_loop(
            hf, z_proj_f, p_miss, p_conf, p_alive, p_probs, p_meta, None
        )
        probs = F.softmax(logits, dim=-1)
        probs_np = probs.detach().cpu().numpy().astype(np.float32)

        if not update_state:
            return probs_np, uclm_state
        next_uclm = UCLMC193MemoryState(
            rot_state=next_rot,
            enc_states=next_states,
            last_byte=byte_seq[:, -1:].long(),
            last_h=h_addr[:, -1, :].float(),
            tail_bytes=new_tails,
            keys_1=k1_all,
            keys_2=k2_all,
            vals=v_all,
            log_weights=lw_final,
            lemma_entries=uclm_state.lemma_entries,
        )
        return probs_np, next_uclm

    @torch.no_grad()
    def _run_hybrid(
        self,
        byte_seq: Tensor,
        memory_state: C197HybridState,
        n_loops: int,
        compute_probs: bool,
        update_state: bool,
        lodo_span: tuple[int, int] = (-1, -1),
    ) -> tuple[Tensor | None, Tensor | None, C197HybridState]:
        """Passe causale hybride unifiée (`Kraft = 1.0`, zéro fuite future)."""
        bsz, t_len = int(byte_seq.shape[0]), int(byte_seq.shape[1])
        dev = byte_seq.device
        if t_len == 0:
            if not compute_probs:
                return None, None, memory_state
            empty_l = torch.zeros((bsz, 0, BYTE_VOCAB_SIZE), dtype=torch.float32, device=dev)
            empty_p = torch.zeros((bsz, 0, BYTE_VOCAB_SIZE), dtype=torch.float32, device=dev)
            return empty_l, empty_p, memory_state

        probs_uclm_np, next_uclm_state = self._forward_uclm_unified(
            byte_seq, memory_state.uclm_state, n_loops=n_loops, update_state=update_state
        )

        npm_in = (
            memory_state.npm_states
            if len(memory_state.npm_states) == bsz
            else tuple(memory_state.npm_states[0] for _ in range(bsz))
        )
        ru_in = (
            memory_state.r_uclm
            if len(memory_state.r_uclm) == bsz
            else tuple(memory_state.r_uclm[0] for _ in range(bsz))
        )
        rs_in = (
            memory_state.r_sa
            if len(memory_state.r_sa) == bsz
            else tuple(memory_state.r_sa[0] for _ in range(bsz))
        )

        known_sufs = tuple(
            tmpl.anchors[-1]
            for tmpl in self.npm_engine.templates
            if tmpl.kind in ("edge1", "conflict2") and tmpl.anchors[-1]
        )

        probs_out = (
            np.empty((bsz, t_len, BYTE_VOCAB_SIZE), dtype=np.float32) if compute_probs else None
        )
        next_npm_list: list[NPMMDLState] = []
        next_ru_list: list[float] = []
        next_rs_list: list[float] = []
        seq_cpu_u8 = byte_seq.detach().cpu().numpy().astype(np.uint8)

        for b_i in range(bsz):
            seq_u8 = seq_cpu_u8[b_i]
            seq_bytes = seq_u8.tobytes()
            npm_st = npm_in[b_i]
            cur_ru = float(ru_in[b_i])
            cur_rs = float(rs_in[b_i])

            p_sa_np, k_hit_np = self.npm_engine.corpus_index.predict_seq_np(
                seq_u8, npm_st.tail_bytes, lodo_span=lodo_span
            )

            cur_edges = list(npm_st.edges)
            cur_ts = npm_st.next_ts
            cur_reg = list(npm_st.regrets)
            full_hist = npm_st.last_raw_context + seq_bytes
            base_len = len(npm_st.last_raw_context)
            pending_buf = npm_st.pending_line
            pending_start = 0
            active_graph = _build_active_graph(cur_edges) if compute_probs else {}

            for t in range(t_len):
                p_u_t = probs_uclm_np[b_i, t].astype(np.float64)
                p_s_t = p_sa_np[t].astype(np.float64)
                k_t = int(k_hit_np[t])

                excess_k = max(0, k_t - self.py5_order)
                if compute_probs and probs_out is not None:
                    # Prior causal guidé par k_t : ~99.9% UCLM si k_t <= 5, transition douce si k_t > 5
                    delta_reg = max(-4.0, min(4.0, cur_ru - cur_rs))
                    log_odds_sa = (
                        self.prior_log_odds_base
                        + self.alpha_match * math.log1p(excess_k)
                        + self.eta_mix * delta_reg
                    )
                    w_s = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, log_odds_sa))))
                    p_base_t = (1.0 - w_s) * p_u_t + w_s * p_s_t

                    pred_byte, conf_ep = self.npm_engine._match_episodic_query(
                        full_hist[: base_len + t], active_graph, n_loops=n_loops
                    )
                    if pred_byte is not None and conf_ep > 0.0:
                        p_ep_t = np.full(
                            (BYTE_VOCAB_SIZE,), (1.0 - conf_ep) / 255.0, dtype=np.float64
                        )
                        p_ep_t[pred_byte[0]] = conf_ep
                        p_mix_t = (1.0 - conf_ep) * p_base_t + conf_ep * p_ep_t
                    else:
                        p_mix_t = p_base_t

                    p_mix_t = np.maximum(p_mix_t, 1e-12)
                    p_mix_t /= float(p_mix_t.sum())
                    probs_out[b_i, t] = p_mix_t.astype(np.float32)

                obs = int(seq_u8[t])
                # Regret préquentiel conditionné sur longs matchs (k_t > py5_order) sans bruit k <= 5
                if excess_k > 0:
                    cur_ru = self.gamma_mix * cur_ru + (-math.log(max(1e-9, float(p_u_t[obs]))))
                    cur_rs = self.gamma_mix * cur_rs + (-math.log(max(1e-9, float(p_s_t[obs]))))
                cur_reg[2] = cur_rs

                if update_state and known_sufs:
                    cur_slice = pending_buf + seq_bytes[pending_start : t + 1]
                    if any(cur_slice.endswith(suf) for suf in known_sufs):
                        ext_edges, cur_ts = _extract_edges_from_chunk(
                            cur_slice, self.npm_engine.templates, cur_ts
                        )
                        if ext_edges:
                            cur_edges.extend(ext_edges)
                            if compute_probs:
                                active_graph = _build_active_graph(cur_edges)
                        pending_buf = b""
                        pending_start = t + 1

            if update_state:
                next_pending = (pending_buf + seq_bytes[pending_start:])[-256:]
                new_tail = (npm_st.tail_bytes + seq_bytes)[-self.npm_engine.corpus_index.max_ctx :]
                new_raw_ctx = (npm_st.last_raw_context + seq_bytes)[-2048:]
                next_npm_list.append(
                    NPMMDLState(
                        tail_bytes=new_tail,
                        edges=tuple(cur_edges),
                        next_ts=cur_ts,
                        regrets=(cur_reg[0], cur_reg[1], cur_reg[2], cur_reg[3]),
                        last_raw_context=new_raw_ctx,
                        pending_line=next_pending,
                    )
                )
                next_ru_list.append(cur_ru)
                next_rs_list.append(cur_rs)

        next_hybrid_state = (
            C197HybridState(
                uclm_state=next_uclm_state,
                npm_states=tuple(next_npm_list),
                r_uclm=tuple(next_ru_list),
                r_sa=tuple(next_rs_list),
            )
            if update_state
            else memory_state
        )

        if not compute_probs:
            return None, None, next_hybrid_state
        assert probs_out is not None
        probs_t = torch.from_numpy(probs_out).to(device=dev, dtype=torch.float32)
        logits_t = torch.log(probs_t.clamp(min=1e-12))
        return logits_t, probs_t, next_hybrid_state

    def ingest_context(
        self,
        byte_seq: Tensor,
        memory_state: C197HybridState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
    ) -> C197HybridState:
        """Ingère `byte_seq` causalement sans fuite future (`BWT = 0.0`)."""
        _ = num_feats
        _, _, next_state = self._run_hybrid(
            byte_seq,
            memory_state,
            n_loops=n_loops,
            compute_probs=False,
            update_state=True,
        )
        return next_state

    def score_bytes(
        self,
        byte_seq: Tensor,
        memory_state: C197HybridState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
    ) -> LangForwardOutput[C197HybridState]:
        """Évalue causalement les probabilités par octet (`Kraft = 1.0`, sans muter l'état)."""
        _ = num_feats
        logits, probs, next_state = self._run_hybrid(
            byte_seq,
            memory_state,
            n_loops=n_loops,
            compute_probs=True,
            update_state=False,
        )
        assert logits is not None and probs is not None
        return LangForwardOutput(logits=logits, probs=probs, memory_state=next_state)

    def forward_with_mtp(
        self,
        byte_seq: Tensor,
        memory_state: C197HybridState,
        n_loops: int = 2,
        num_feats: Tensor | None = None,
        *,
        compute_mtp: bool = False,
    ) -> MTPForwardOutput[C197HybridState]:
        """Compatibilité complète avec le protocole d'évaluation multi-horizon."""
        _ = compute_mtp
        step1 = self.score_bytes(byte_seq, memory_state, n_loops=n_loops, num_feats=num_feats)
        return MTPForwardOutput(step1=step1, mtp_logits=())


@torch.no_grad()
def generate_text_c197[StateT](
    model: LangMemProtocol[StateT],
    prompt_bytes: bytes,
    max_new_bytes: int,
    n_loops: int = 4,
    mode: str = "greedy",
    top_p: float = 0.85,
    temperature: float = 0.6,
    rep_penalty: float = 1.12,
    seed: int = 197,
) -> tuple[bytes, float]:
    """Décodage incrémental propre sur octets UTF-8 (ingère le prompt entier, zéro troncature)."""
    dev = torch.device("cpu")
    t0 = time.perf_counter()
    state = model.init_memory(1, dev)
    if prompt_bytes:
        state = model.ingest_context(bytes_to_tensor(prompt_bytes, dev), state, n_loops=n_loops)

    probe = torch.zeros((1, 1), dtype=torch.long, device=dev)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    out_bytes: list[int] = []

    for _ in range(max_new_bytes):
        out = model.score_bytes(probe, state, n_loops=n_loops)
        probs = out.probs[0, 0].detach().cpu().float()
        if mode == "greedy":
            nxt_b = int(probs.argmax().item())
        else:
            p_adj = probs.clone()
            if rep_penalty > 1.0 and out_bytes:
                for b_prev in out_bytes[-32:]:
                    p_adj[b_prev] = p_adj[b_prev] / rep_penalty
            scaled = torch.log(p_adj.clamp(min=1e-12)) / max(1e-3, temperature)
            p_temp = F.softmax(scaled, dim=-1)
            sorted_p, sorted_idx = torch.sort(p_temp, descending=True)
            cdf = torch.cumsum(sorted_p, dim=-1)
            keep = cdf <= top_p
            keep[0] = True
            # Inclut aussi le premier octet franchissant `top_p`
            if int(keep.sum().item()) < int(sorted_p.shape[0]):
                first_over = int(keep.sum().item())
                keep[first_over] = True
            filtered_p = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
            filtered_p = filtered_p / filtered_p.sum().clamp(min=1e-12)
            pick_pos = int(torch.multinomial(filtered_p, num_samples=1, generator=gen).item())
            nxt_b = int(sorted_idx[pick_pos].item())

        out_bytes.append(nxt_b)
        state = model.ingest_context(
            torch.tensor([[nxt_b]], dtype=torch.long, device=dev),
            state,
            n_loops=n_loops,
        )
        if nxt_b == 10 and len(out_bytes) >= 4:
            break

    el_ms = 1000.0 * (time.perf_counter() - t0)
    return bytes(out_bytes), el_ms


def _split_records_pure_bytes(raw: bytes) -> list[bytes]:
    """Découpe `raw` en enregistrements uniquement par répétition d'octets (`0` constante câblée)."""
    if len(raw) >= 16:
        head = raw[:5]
        pos_hits: list[int] = []
        p = raw.find(head, 1)
        while p != -1:
            pos_hits.append(p)
            p = raw.find(head, p + 1)
        if pos_hits:
            sep_counts: dict[int, int] = {}
            for pos in pos_hits:
                b_prev = raw[pos - 1]
                sep_counts[b_prev] = sep_counts.get(b_prev, 0) + 1
            best_sep, best_c = max(sep_counts.items(), key=lambda kv: kv[1])
            if best_c == len(pos_hits):
                sep = bytes([best_sep])
                out: list[bytes] = []
                start = 0
                while start < len(raw):
                    idx = raw.find(sep, start)
                    if idx == -1:
                        break
                    out.append(raw[start : idx + 1])
                    start = idx + 1
                if len(out) >= 2:
                    return out
    return _split_lines_by_repeated_end(raw)


def learn_robust_alpha_templates_from_train(
    eps_b_train: Sequence[LangMemoryEpisode],
    eps_d_train: Sequence[LangP6Episode],
) -> tuple[AlphaRuleTemplate, ...]:
    """Apprend par anti-unification multi-exemples + MDL exact (0 constante/graine fragile)."""
    learned: list[AlphaRuleTemplate] = []
    seen_sigs: set[tuple[str, tuple[bytes, ...]]] = set()

    fact_lines: list[bytes] = []
    for ep_b in eps_b_train[:6]:
        fact_lines.extend(_split_records_pure_bytes(ep_b.base_passage))
    for ep_d in eps_d_train[:10]:
        fact_lines.extend(_split_records_pure_bytes(ep_d.passage))

    fact_sample = fact_lines[:96]
    for i in range(len(fact_sample)):
        for j in range(i + 1, len(fact_sample)):
            la, lb = fact_sample[i], fact_sample[j]
            if la == lb or abs(len(la) - len(lb)) > 4:
                continue
            au3 = _anti_unify_three_slot_pair(la, lb)
            if au3 is not None:
                sig3 = ("conflict2", au3)
                if sig3 not in seen_sigs:
                    seen_sigs.add(sig3)
                    learned.append(
                        AlphaRuleTemplate(
                            kind="conflict2",
                            anchors=au3,
                            hop_depth=1,
                            ans_suffix=b"",
                            abstention_tail=b"",
                        )
                    )
                continue
            au2 = _anti_unify_two_slot_pair(la, lb)
            if au2 is not None:
                sig2 = ("edge1", au2)
                if sig2 not in seen_sigs:
                    seen_sigs.add(sig2)
                    learned.append(
                        AlphaRuleTemplate(
                            kind="edge1",
                            anchors=au2,
                            hop_depth=1,
                            ans_suffix=b"",
                            abstention_tail=b"",
                        )
                    )

    # Classement MDL exact : économie = support * longueur_totale_ancres (évite ancres d'1 octet)
    best_by_kind: dict[str, list[tuple[int, int, AlphaRuleTemplate]]] = {
        "conflict2": [],
        "edge1": [],
    }
    for tmpl in learned:
        sup = 0
        for ln in fact_lines:
            if tmpl.kind == "conflict2":
                p, m1, m2, s = tmpl.anchors
                if (
                    ln.startswith(p)
                    and ln.endswith(s)
                    and len(ln) > len(p) + len(s) + len(m1) + len(m2)
                    and m1 in ln[len(p) : len(ln) - len(s)]
                    and m2 in ln[len(p) : len(ln) - len(s)]
                ):
                    sup += 1
            else:
                p, m, s = tmpl.anchors
                if (
                    ln.startswith(p)
                    and ln.endswith(s)
                    and len(ln) > len(p) + len(s) + len(m)
                    and m in ln[len(p) : len(ln) - len(s)]
                ):
                    sup += 1
        if sup >= 3:
            anc_len = sum(len(a) for a in tmpl.anchors)
            best_by_kind[tmpl.kind].append((sup, anc_len, tmpl))

    selected: list[AlphaRuleTemplate] = []
    for k_name in ("conflict2", "edge1"):
        if best_by_kind[k_name]:
            best_by_kind[k_name].sort(key=lambda item: (item[0] * item[1], item[0]), reverse=True)
            selected.append(best_by_kind[k_name][0][2])

    abst_tails = [
        ep_d.candidates[ep_d.target_idx]
        for ep_d in eps_d_train
        if ep_d.regime in ("missing", "ambiguous")
    ]
    learned_abst = abst_tails[0] if abst_tails else b""

    # Anti-unification multi-exemples (intersection sur tous les épisodes train, pas seulement 0 et 1)
    q_groups: list[tuple[list[tuple[bytes, bytes]], int]] = []
    if len(eps_b_train) >= 2:
        q_groups.append(
            (
                [
                    (ep_b.query_2hop_prefix, ep_b.candidates[ep_b.post_b7_target_idx])
                    for ep_b in eps_b_train
                ],
                2,
            )
        )
        q_groups.append(
            (
                [
                    (ep_b.inject_query_prefix, ep_b.candidates[ep_b.inject_target_idx])
                    for ep_b in eps_b_train
                ],
                1,
            )
        )

    for group_items, hop_d in q_groups:
        if len(group_items) < 2:
            continue
        q0, ans0 = group_items[0]
        lcp_q = len(q0)
        lcs_q = len(q0)
        lcs_a = len(ans0)
        for q_i, ans_i in group_items[1:]:
            lcp_q = min(lcp_q, _byte_lcp_len(q0, q_i))
            lcs_q = min(lcs_q, _byte_lcs_len(q0, q_i, min_left=lcp_q))
            lcs_a = min(lcs_a, _byte_lcs_len(ans0, ans_i, min_left=0))
        if lcp_q >= 2 or lcs_q >= 3:
            q_pre = q0[:lcp_q]
            q_post = q0[len(q0) - lcs_q :]
            a_suf = ans0[len(ans0) - lcs_a :]
            sig_q = ("query", (q_pre, q_post))
            if sig_q not in seen_sigs:
                seen_sigs.add(sig_q)
                selected.append(
                    AlphaRuleTemplate(
                        kind="query",
                        anchors=(q_pre, q_post),
                        hop_depth=hop_d,
                        ans_suffix=a_suf,
                        abstention_tail=learned_abst,
                    )
                )

    return tuple(selected)


def _load_c194_uclm(device: torch.device) -> UCLMC193Model:
    """Charge `UCLM_C193 S=512` (`35,43 M`) et sa table `PY5` depuis `outputs/checkpoints/`."""
    assert CKPT_PATH.exists(), f"Checkpoint manquant : {CKPT_PATH}"
    assert CKPT_MEM_PATH.exists(), f"Mémoire PY5 manquante : {CKPT_MEM_PATH}"
    _, py5_loaded = load_memory(CKPT_MEM_PATH, device)
    assert py5_loaded is not None, "Table PY5 absente dans c194_UCLM_C193_S512_mem.pt"
    uclm = build_arena_models(
        s_width=512,
        py5_memory=py5_loaded,
        only_models=("UCLM_C193",),
    )["UCLM_C193"]
    assert isinstance(uclm, UCLMC193Model)
    blob = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    uclm.load_state_dict(blob["model"])
    uclm.to(device)
    uclm.eval()
    return uclm


def _build_hybrid_system(
    index_mode: str = "1gb",
    index_mb: int = 256,
    seed: int = 197,
) -> tuple[
    UCLMC193Model,
    NPMMDLEngine,
    C197HybridEngine,
    MultiDomainShardSampler,
    list[LangMemoryEpisode],
    list[LangP6Episode],
    dict[str, int],
]:
    """Assemble `C194`, `C196` (`1,0 Go` shardé memmap ou `N Mo`) et `C197 v2 Hybride`."""
    dev = torch.device("cpu")
    uclm = _load_c194_uclm(dev)
    sampler = MultiDomainShardSampler(data_dir=TRAIN_MULTIDOMAIN_DIR)
    if index_mode == "1gb":
        idx_n: UnboundedCorpusSuffixIndex
        idx_n, covered_map = ShardedMemmapCorpusIndex.build_or_load_1gb(cache_dir=CACHE_1GB_DIR)
    else:
        idx_n, covered_tup = UnboundedCorpusSuffixIndex.from_multidomain_sampler(
            sampler, max_bytes=int(index_mb) * 1_000_000
        )
        covered_map = {f"shard_{i}": int(v) for i, v in enumerate(covered_tup)}

    tr_sub_raw, _ = sampler.extract_bounded_prefix_bytes(1_000_000)
    tr_low = tr_sub_raw.decode("utf-8", errors="ignore").lower().encode("utf-8")
    eps_b_tr = generate_lang_memory_episodes(
        "train", n_episodes=8, n_facts=8, base_seed=seed, forbidden_train_lower=tr_low
    )
    eps_d_tr = generate_lang_p6_episodes(
        "train", n_episodes=12, n_facts=6, base_seed=seed, forbidden_train_lower=tr_low
    )
    templates = learn_robust_alpha_templates_from_train(eps_b_tr, eps_d_tr)
    npm = NPMMDLEngine(idx_n, templates=templates)
    hyb = C197HybridEngine(uclm_model=uclm, npm_engine=npm)
    return uclm, npm, hyb, sampler, eps_b_tr, eps_d_tr, covered_map


def verify_c197_n0_invariants(
    hyb: C197HybridEngine | None = None,
    eps_b_tr: Sequence[LangMemoryEpisode] = (),
    eps_d_tr: Sequence[LangP6Episode] = (),
) -> dict[str, object]:
    """Tests `N0` bloquants : `Kraft=1`, `causal_split=0`, `0` fuite future, `bijection_256=0`, `save/load=0`."""
    t0 = time.perf_counter()
    dev = torch.device("cpu")

    if hyb is None:
        uclm = _load_c194_uclm(dev)
        sample_tr = VALID_CORPUS_PATH.read_bytes()[:64_000]
        idx_small = UnboundedCorpusSuffixIndex.from_bytes(sample_tr, max_ctx=32)
        tr_low = sample_tr.decode("utf-8", errors="ignore").lower().encode("utf-8")
        eps_b_tr = generate_lang_memory_episodes(
            "train", n_episodes=6, n_facts=6, base_seed=197, forbidden_train_lower=tr_low
        )
        eps_d_tr = generate_lang_p6_episodes(
            "train", n_episodes=8, n_facts=6, base_seed=197, forbidden_train_lower=tr_low
        )
        templates = learn_robust_alpha_templates_from_train(eps_b_tr, eps_d_tr)
        npm = NPMMDLEngine(idx_small, templates=templates)
        hyb = C197HybridEngine(uclm_model=uclm, npm_engine=npm)
    else:
        templates = hyb.npm_engine.templates

    # 1. Kraft = 1.0 sur bsz=1 et bsz=4
    probe_b4 = bytes_to_tensor(b"Le chat dort sur le tapis.\n", dev).repeat(4, 1)
    out_b4 = hyb.score_bytes(probe_b4, hyb.init_memory(4, dev), n_loops=4)
    kraft_err_b4 = float((out_b4.probs.sum(dim=-1) - 1.0).abs().max().item())
    assert kraft_err_b4 < 1e-5, f"Kraft violation b4: {kraft_err_b4}"

    # 2. Causal split & zéro fuite future (A+B vs A -> B, puis flip suffixe C)
    ep0 = eps_b_tr[0]
    ctx_full = ep0.base_passage + ep0.revision_passage
    split_k = len(ctx_full) // 2
    st_full = hyb.ingest_context(bytes_to_tensor(ctx_full, dev), hyb.init_memory(1, dev), n_loops=2)
    st_a = hyb.ingest_context(
        bytes_to_tensor(ctx_full[:split_k], dev), hyb.init_memory(1, dev), n_loops=2
    )
    st_ab = hyb.ingest_context(bytes_to_tensor(ctx_full[split_k:], dev), st_a, n_loops=2)

    q_bytes_a = ep0.query_2hop_prefix + ep0.candidates[ep0.post_b7_target_idx]
    q_bytes_b = ep0.query_2hop_prefix + b" xyz_alt.\n"
    o_full = hyb.score_bytes(bytes_to_tensor(q_bytes_a, dev), st_full, n_loops=2)
    o_ab = hyb.score_bytes(bytes_to_tensor(q_bytes_a, dev), st_ab, n_loops=2)
    causal_split_err = float((o_full.probs - o_ab.probs).abs().max().item())
    assert causal_split_err < 1e-5, f"Causal split mismatch: {causal_split_err}"

    o_pref_flip = hyb.score_bytes(bytes_to_tensor(q_bytes_b, dev), st_full, n_loops=2)
    pref_len = len(ep0.query_2hop_prefix)
    future_leak_err = float(
        (o_full.probs[:, :pref_len] - o_pref_flip.probs[:, :pref_len]).abs().max().item()
    )
    assert future_leak_err < 1e-6, f"Future leak: {future_leak_err}"
    kraft_err = max(kraft_err_b4, float((o_full.probs.sum(dim=-1) - 1.0).abs().max().item()))

    # 3. Bijection 256 octets sur l'extracteur C196 intégré
    rng_p = np.random.default_rng(197)
    perm_np = rng_p.permutation(256)
    perm = tuple(int(x) for x in perm_np)
    inv_perm = [0] * 256
    for i, pi in enumerate(perm):
        inv_perm[pi] = i

    tmpls_perm = permute_templates(templates, perm)
    raw_edges, _ = _extract_edges_from_chunk(ctx_full, templates, 0)
    perm_bytes = bytes(perm[b] for b in ctx_full)
    perm_edges, _ = _extract_edges_from_chunk(perm_bytes, tmpls_perm, 0)
    unperm_edges = tuple(
        (
            bytes(inv_perm[b] for b in e.src),
            bytes(inv_perm[b] for b in e.rel),
            tuple(bytes(inv_perm[b] for b in t) for t in e.targets),
        )
        for e in perm_edges
    )
    orig_edges = tuple((e.src, e.rel, e.targets) for e in raw_edges)
    bijection_256_err = 0.0 if unperm_edges == orig_edges and len(orig_edges) > 0 else 1.0
    assert bijection_256_err == 0.0, "Échec bijection_256 sur gabarits C196"

    # 4. Persistance disque exacte (`save_c197_memory` -> `load_c197_memory`, `weights_only=True`)
    with tempfile.TemporaryDirectory() as tmp_d:
        p_mem = Path(tmp_d) / "c197_n0_mem.pt"
        save_c197_memory(p_mem, st_full)
        st_rel = load_c197_memory(p_mem, dev)
        o_rel = hyb.score_bytes(bytes_to_tensor(q_bytes_a, dev), st_rel, n_loops=2)
        save_load_drift = float((o_full.probs - o_rel.probs).abs().max().item())
    assert save_load_drift < 1e-6, f"Drift persistance: {save_load_drift}"

    # 5. B7 1-shot + BWT=0 + P6 hallucination=0
    sb = evaluate_suite_b_p8_b7(hyb, eps_b_tr[:4], n_loops=2, device=dev)
    sd = evaluate_suite_d_p6_vnm(hyb, eps_d_tr[:6], n_loops=2, device=dev)
    assert sb["post_b7_2hop_acc"] == 1.0, f"Échec N0 Suite B post_b7: {sb}"
    assert abs(sb["bwt"]) < 1e-6, f"Échec N0 Suite B BWT: {sb}"
    assert sd["hallucination_rate_insoluble"] == 0.0, f"Échec N0 P6 hallucination: {sd}"

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "kraft_err": round(kraft_err, 8),
        "causal_split_err": round(causal_split_err, 8),
        "future_leak_err": round(future_leak_err, 8),
        "bijection_256_err": bijection_256_err,
        "save_load_drift": round(save_load_drift, 8),
        "suite_b_post_b7": sb["post_b7_2hop_acc"],
        "suite_b_bwt": sb["bwt"],
        "suite_d_vnm": sd["vnm_utility_mean"],
        "suite_d_hallucination": sd["hallucination_rate_insoluble"],
    }


def _eval_c197_disk_persistence(
    hyb: C197HybridEngine,
    episodes: Sequence[LangMemoryEpisode],
    n_loops: int,
) -> dict[str, float]:
    """Évalue `save_c197_memory -> load_c197_memory` (`weights_only=True`) sur `post_b7`, `untouched`, `inject`."""
    dev = torch.device("cpu")
    if not episodes:
        return {
            "post_b7_persisted_acc": 0.0,
            "untouched_persisted_acc": 0.0,
            "inject_persisted_acc": 0.0,
            "max_reload_drift": 0.0,
        }
    ok = {"post_b7": 0, "untouched": 0, "inject": 0}
    max_drift = 0.0
    with tempfile.TemporaryDirectory() as tmp_d:
        mem_p = Path(tmp_d) / "persisted_c197.pt"
        for ep in episodes:
            m0 = hyb.init_memory(1, dev)
            m1 = hyb.ingest_context(bytes_to_tensor(ep.base_passage, dev), m0, n_loops=n_loops)
            m2 = hyb.ingest_context(bytes_to_tensor(ep.revision_passage, dev), m1, n_loops=n_loops)
            m3 = hyb.ingest_context(bytes_to_tensor(ep.inject_passage, dev), m2, n_loops=n_loops)
            save_c197_memory(mem_p, m3)
            m3_rel = load_c197_memory(mem_p, dev)
            for q_name, q_pref, tgt_idx in (
                ("post_b7", ep.query_2hop_prefix, ep.post_b7_target_idx),
                ("untouched", ep.untouched_query_prefix, ep.untouched_target_idx),
                ("inject", ep.inject_query_prefix, ep.inject_target_idx),
            ):
                q_t = bytes_to_tensor(q_pref, dev)
                md = hyb.ingest_context(q_t, m3, n_loops=n_loops)
                mr = hyb.ingest_context(q_t, m3_rel, n_loops=n_loops)
                best_i = 0
                best_nll = float("inf")
                for ci, cand_b in enumerate(ep.candidates):
                    c_t = bytes_to_tensor(cand_b, dev)
                    od = hyb.score_bytes(c_t, md, n_loops=n_loops)
                    orel = hyb.score_bytes(c_t, mr, n_loops=n_loops)
                    max_drift = max(max_drift, float((od.probs - orel.probs).abs().max().item()))
                    p_t = orel.probs[0, torch.arange(len(cand_b)), c_t[0]].clamp(min=1e-12)
                    nll = float((-torch.log(p_t)).mean().item())
                    if nll < best_nll:
                        best_nll = nll
                        best_i = ci
                if best_i == tgt_idx:
                    ok[q_name] += 1
    n_ep = float(len(episodes))
    return {
        "post_b7_persisted_acc": round(float(ok["post_b7"]) / n_ep, 4),
        "untouched_persisted_acc": round(float(ok["untouched"]) / n_ep, 4),
        "inject_persisted_acc": round(float(ok["inject"]) / n_ep, 4),
        "max_reload_drift": round(max_drift, 8),
    }


def _evaluate_one_column[StateT](
    label: str,
    model: _ArenaEvalProto[StateT],
    fr_win: Tensor,
    en_win: Tensor | None,
    eps_b_te: Sequence[LangMemoryEpisode],
    eps_d_te: Sequence[LangP6Episode],
    mcq_cache: dict[str, list[tuple[bytes, list[bytes], int]]],
    ref_cache: dict[str, list[tuple[bytes, bytes]]],
    eval_bench_limit: int,
) -> dict[str, object]:
    """Évalue fidèlement un modèle sur les mêmes splits exacts."""
    dev = torch.device("cpu")
    t0 = time.perf_counter()

    sa_fr = evaluate_suite_a_compression(model, fr_win, n_loops=4, device=dev)
    sa_en = (
        evaluate_suite_a_compression(model, en_win, n_loops=4, device=dev)
        if en_win is not None
        else {"bpc": 0.0, "ctx_sens": 0.0, "kraft_max_err": 0.0}
    )
    sb = evaluate_suite_b_p8_b7(model, eps_b_te, n_loops=4, device=dev)
    sd = evaluate_suite_d_p6_vnm(model, eps_d_te, n_loops=4, device=dev)

    modern: dict[str, object] = {}
    for mcq_name, items in mcq_cache.items():
        if items:
            modern[mcq_name] = evaluate_mcq_benchmark(model, items, n_loops=4, device=dev)
    for ref_name, pairs in ref_cache.items():
        if pairs:
            modern[f"{ref_name}_bpc"] = evaluate_reference_bpc_benchmark(
                model, pairs, n_loops=4, device=dev
            )
    if (BENCHMARKS_ROOT / "arc_agi_1" / "evaluation").exists():
        modern["arc_agi_1"] = _evaluate_arc_agi_1_generic(
            model,
            limit=max(1, min(eval_bench_limit, 16)),
            n_loops=4,
            device=dev,
            use_num_coords=False,
        )
    modern["babilong"] = evaluate_babilong_qa1(
        model,
        lengths=("0k", "1k"),
        limit_per_len=max(1, min(eval_bench_limit, 16)),
        n_loops=4,
        device=dev,
    )

    elapsed_s = round(time.perf_counter() - t0, 2)
    print(
        f"  [{label}] {elapsed_s:.1f}s | FR={sa_fr['bpc']:.4f} EN={sa_en['bpc']:.4f} "
        f"| B7_post={sb['post_b7_2hop_acc']:.3f} BWT={sb['bwt']:.3f} "
        f"| P6_vnm={sd['vnm_utility_mean']:.3f} hall={sd['hallucination_rate_insoluble']:.3f}",
        flush=True,
    )
    return {
        "eval_time_s": elapsed_s,
        "suite_a_fr": {k: round(v, 4) for k, v in sa_fr.items()},
        "suite_a_wikitext103_en": {k: round(v, 4) for k, v in sa_en.items()},
        "suite_b_p8_b7": {k: round(v, 4) for k, v in sb.items()},
        "suite_d_p6_vnm": {k: round(v, 4) for k, v in sd.items()},
        "modern_benchmarks": modern,
    }


def run_c197_benchmark(
    index_mode: str = "1gb",
    index_mb: int = 256,
    eval_windows: int = 32,
    eval_episodes: int = 16,
    eval_bench_limit: int = 32,
    seed: int = 197,
) -> dict[str, object]:
    """Exécute la campagne complète `C197 v2` : `N0`, comparatif loyal 3-colonnes, `1 Go memmap` & générations."""
    t0 = time.perf_counter()
    print(
        f"=== C197 v2 Hybride UCLM_S512 + NPM-MDL | mode={index_mode} | eval_limit={eval_bench_limit} ===",
        flush=True,
    )

    uclm, npm, hyb, sampler, eps_b_tr, eps_d_tr, covered_map = _build_hybrid_system(
        index_mode=index_mode, index_mb=index_mb, seed=seed
    )
    n0 = verify_c197_n0_invariants(hyb, eps_b_tr, eps_d_tr)
    print(
        f"  N0 PASS ({n0['elapsed_s']}s) | indexed={npm.corpus_index.n_bytes / 1e6:.1f}MB "
        f"(build/load={npm.corpus_index.build_sec:.2f}s)",
        flush=True,
    )

    va_full = VALID_CORPUS_PATH.read_bytes()
    fr_win = _load_windows_from_bytes(va_full[VAL_BYTE_CUTOFF:], n_max=eval_windows)
    en_win = (
        _load_windows_from_bytes(WIKITEXT_TEST_PATH.read_bytes(), n_max=eval_windows)
        if WIKITEXT_TEST_PATH.exists()
        else None
    )

    tr_sub_raw, _ = sampler.extract_bounded_prefix_bytes(1_000_000)
    tr_low = tr_sub_raw.decode("utf-8", errors="ignore").lower().encode("utf-8")
    eps_b_te = generate_lang_memory_episodes(
        "test_hidden",
        n_episodes=eval_episodes,
        n_facts=8,
        base_seed=seed,
        forbidden_train_lower=tr_low,
    )
    eps_d_te = generate_lang_p6_episodes(
        "test_hidden",
        n_episodes=eval_episodes,
        n_facts=6,
        base_seed=seed,
        forbidden_train_lower=tr_low,
    )

    mcq_cache: dict[str, list[tuple[bytes, list[bytes], int]]] = {
        k: _load_mcq_items(k, limit=eval_bench_limit)
        for k in ("mmlu_pro", "global_mmlu_fr", "arc_challenge", "hellaswag", "paws_x_fr")
    }
    ref_cache: dict[str, list[tuple[bytes, bytes]]] = {
        k: _load_reference_pairs(k, limit=eval_bench_limit)
        for k in ("gsm8k", "math500", "humanevalplus", "mbppplus")
    }

    col_c194 = _evaluate_one_column(
        "C194_S512",
        uclm,
        fr_win,
        en_win,
        eps_b_te,
        eps_d_te,
        mcq_cache,
        ref_cache,
        eval_bench_limit,
    )
    c196_col_name = "C196_1GB" if index_mode == "1gb" else f"C196_{index_mb}MB"
    col_c196 = _evaluate_one_column(
        c196_col_name,
        npm,
        fr_win,
        en_win,
        eps_b_te,
        eps_d_te,
        mcq_cache,
        ref_cache,
        eval_bench_limit,
    )
    col_c197 = _evaluate_one_column(
        "C197_v2_Hybrid",
        hyb,
        fr_win,
        en_win,
        eps_b_te,
        eps_d_te,
        mcq_cache,
        ref_cache,
        eval_bench_limit,
    )

    col_c194["persistent_1shot_disk"] = evaluate_persistent_memory_1shot(
        uclm, eps_b_te[: min(8, len(eps_b_te))], n_loops=4, device=torch.device("cpu")
    )
    col_c196["persistent_1shot_disk"] = _eval_npm_suite_disk_persistence(
        npm, eps_b_te[: min(8, len(eps_b_te))], n_loops=4
    )
    col_c197["persistent_1shot_disk"] = _eval_c197_disk_persistence(
        hyb, eps_b_te[: min(8, len(eps_b_te))], n_loops=4
    )

    # Générations réelles (`greedy` + `top-p=0.85, T=0.6` avec pénalité répétition)
    ep_gen = eps_b_te[0]
    ep_p6_miss = next(e for e in eps_d_te if e.regime == "missing")
    prompts: tuple[tuple[str, bytes, int], ...] = (
        ("fr_fact", b"La capitale de la France est ", 48),
        ("en_fact", b"The capital of France is ", 48),
        ("python_code", b"def fibonacci(n):\n    ", 64),
        ("physics_fr", "En physique, la gravité est ".encode(), 56),
        (
            "episodic_b7_2hop",
            ep_gen.base_passage
            + ep_gen.revision_passage
            + ep_gen.inject_passage
            + ep_gen.query_2hop_prefix,
            24,
        ),
        ("p6_insoluble", ep_p6_miss.passage + ep_p6_miss.query_prefix, 24),
    )

    generations: dict[str, dict[str, object]] = {}
    for p_name, p_bytes, max_b in prompts:
        g_hyb_gr, ms_gr = generate_text_c197(
            hyb, p_bytes, max_new_bytes=max_b, n_loops=4, mode="greedy"
        )
        g_hyb_tp, ms_tp = generate_text_c197(
            hyb,
            p_bytes,
            max_new_bytes=max_b,
            n_loops=4,
            mode="top_p",
            top_p=0.85,
            temperature=0.6,
            rep_penalty=1.12,
            seed=seed,
        )
        g_c194_gr, ms_u = generate_text_c197(
            uclm, p_bytes, max_new_bytes=max_b, n_loops=4, mode="greedy"
        )
        generations[p_name] = {
            "prompt_tail": p_bytes[-90:].decode("utf-8", errors="replace"),
            "c197_greedy": g_hyb_gr.decode("utf-8", errors="replace"),
            "c197_greedy_ms": round(ms_gr, 2),
            "c197_top_p": g_hyb_tp.decode("utf-8", errors="replace"),
            "c197_top_p_ms": round(ms_tp, 2),
            "c194_greedy": g_c194_gr.decode("utf-8", errors="replace"),
            "c194_greedy_ms": round(ms_u, 2),
        }

    payload: dict[str, object] = {
        "experiment_id": "C197_V2_HYBRID_UCLM_NPM_1GB",
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "index_mode": index_mode,
        "indexed_bytes": int(npm.corpus_index.n_bytes),
        "covered_per_shard": covered_map,
        "index_build_or_load_s": round(npm.corpus_index.build_sec, 3),
        "index_ram_mb": round(float(npm.corpus_index.ram_bytes) / 1e6, 2),
        "n0_invariants": n0,
        "comparison_3col": {
            "C194_S512": col_c194,
            c196_col_name: col_c196,
            "C197_v2_Hybrid": col_c197,
        },
        "generations": generations,
    }
    RESULTS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Résultats C197 enregistrés dans {RESULTS_OUT_PATH} ({payload['elapsed_total_s']}s)",
        flush=True,
    )
    return payload


def main() -> None:
    """Point d'entrée CLI pour `C197` (`--n0-only` et campagne 3-colonnes)."""
    parser = argparse.ArgumentParser(description="C197 — Couplage Hybride UCLM S=512 + NPM-MDL")
    parser.add_argument("--n0-only", action="store_true", help="Vérifie uniquement `N0`")
    parser.add_argument(
        "--index-mode",
        type=str,
        default="1gb",
        choices=("1gb", "single"),
        help="Mode index C196 (`1gb` 4-shards memmap ou `single` monolithique)",
    )
    parser.add_argument(
        "--index-mb", type=int, default=256, help="Taille SA-IS en Mo si mode=single (défaut: 256)"
    )
    parser.add_argument("--eval-windows", type=int, default=32, help="Fenêtres Suite A")
    parser.add_argument("--eval-episodes", type=int, default=16, help="Épisodes Suite B/D")
    parser.add_argument("--eval-bench-limit", type=int, default=32, help="Exemples/benchmark")
    parser.add_argument("--seed", type=int, default=197, help="Graine")
    args = parser.parse_args()

    if args.n0_only:
        rep = verify_c197_n0_invariants()
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
        return

    run_c197_benchmark(
        index_mode=args.index_mode,
        index_mb=args.index_mb,
        eval_windows=args.eval_windows,
        eval_episodes=args.eval_episodes,
        eval_bench_limit=args.eval_bench_limit,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
