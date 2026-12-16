"""Harnais unifié d'évaluation `MODEL_SPEC.md` sur `data/spec_suite/`.

Couvre tous les volets ouverts de `docs/MODEL_SPEC.md` avec interface `SpecModelAdapter` :
  - `P3 / P9` : paires de reformulations (avec sous-ensemble anti-copier-coller à faible
    recouvrement lexical) et dialogues multi-tours ;
  - `P5` : désambiguïsation interactive à 2 tours avec question `a_ask` et utilité VNM exacte ;
  - `P7` : Vision (`CIFAR-10` + bruit + contrefactuels `B7`), Audio (`SIWIS FR`) et Physique
    (`pendule RK4`) en unimodal vs bimodal ;
  - `P10` : boîtes noires Python exécutables (`ast` sûr, `0` mock) avec sondes `action -> obs`
    et prédiction OOD.

Génère un JSON détaillé et un rapport Markdown (`outputs/spec_suite_report.md`) incluant
obligatoirement `1` vrai exemple BON et `1` vrai exemple MAUVAIS par banc (`AGENTS.md`).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from numpy.typing import NDArray

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from oracle.c189_lang_bench import BYTE_VOCAB_SIZE
from oracle.c193_frontier_arena import UCLMC193Model

DEFAULT_DATA_DIR = _ROOT / "data" / "spec_suite"
DEFAULT_JSON_OUT = _ROOT / "experiments" / "research" / "results" / "spec_suite_eval.json"
DEFAULT_MD_OUT = _ROOT / "outputs" / "spec_suite_report.md"


# ---------------------------------------------------------------------------
# Structures de données typées (`data/spec_suite/`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VisionSample:
    """Échantillon `p7_multimodal/vision` (`train` ou `eval_hidden`)."""

    sample_id: str
    split: str
    npz_idx: int
    true_label_idx: int
    true_label_en: str
    true_label_fr: str
    text_en: str
    text_fr: str
    counterfactual_b7_conflict: bool
    noisy_available: bool
    patches: NDArray[np.float32]
    patches_noisy: NDArray[np.float32] | None


@dataclass(frozen=True)
class AudioSample:
    """Échantillon `p7_multimodal/audio` (`SIWIS FR`)."""

    sample_id: str
    split: str
    npz_idx: int
    transcript_fr: str
    rel_path: str
    frames: NDArray[np.float32]


@dataclass(frozen=True)
class PhysicsSample:
    """Échantillon `p7_multimodal/physics` (pendule amorti RK4)."""

    sample_id: str
    split: str
    npz_idx: int
    g_over_l: float
    damping: float
    q0: float
    p0: float
    text_fr: str
    text_en: str
    trajectory: NDArray[np.float32]


@dataclass(frozen=True)
class ReformulationPair:
    """Paire `p3_p9_reformulation/pairs`."""

    sample_id: str
    source: str
    split: str
    sentence1: str
    sentence2: str
    same_meaning: int


@dataclass(frozen=True)
class DialogueTurn:
    """Tour de dialogue `P9`."""

    role: str
    text: str


@dataclass(frozen=True)
class DialogueSample:
    """Dialogue multi-tours `p3_p9_reformulation/dialogues`."""

    sample_id: str
    source: str
    lang: str
    split: str
    turns: tuple[DialogueTurn, ...]


@dataclass(frozen=True)
class ClarificationScenario:
    """Scénario interactif `p5_clarification/scenarios` (`a_ask` VoI)."""

    sample_id: str
    split: str
    domain: str
    is_ambiguous: bool
    prompt: str
    options: tuple[str, ...]
    gold_answer: str
    optimal_action: str
    ask_question: str
    user_reply_to_ask: str
    u_correct: float
    u_wrong: float
    u_ask: float
    u_abstain: float


@dataclass(frozen=True)
class ActiveDiscoveryTask:
    """Tâche `p10_active_discovery/tasks` (boîte noire Python déterministe)."""

    sample_id: str
    split: str
    family: str
    python_expr: str
    suggested_probes: tuple[int, ...]
    probe_obs: tuple[tuple[int, int], ...]
    test_x_ood: int
    gold_y_ood: int


@dataclass(frozen=True)
class SpecSuiteSplit:
    """Conteneur d'un split (`train` ou `eval_hidden`) de `data/spec_suite/`."""

    split: str
    vision: tuple[VisionSample, ...]
    audio: tuple[AudioSample, ...]
    physics: tuple[PhysicsSample, ...]
    pairs: tuple[ReformulationPair, ...]
    dialogues: tuple[DialogueSample, ...]
    scenarios: tuple[ClarificationScenario, ...]
    tasks: tuple[ActiveDiscoveryTask, ...]


@dataclass(frozen=True)
class SampleTrace:
    """Vrai exemple qualitatif (BON ou MAUVAIS) enregistré par banc (`AGENTS.md`)."""

    bench: str
    kind: str
    sample_id: str
    prompt_or_input: str
    expected: str
    raw_output: str


# ---------------------------------------------------------------------------
# Chargeurs JSONL / NPZ stricts
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _as_int(val: object) -> int:
    assert isinstance(val, int | float | str)
    return int(val)


def _as_float(val: object) -> float:
    assert isinstance(val, int | float | str)
    return float(val)


def load_spec_suite_split(data_dir: Path, split: str) -> SpecSuiteSplit:
    """Charge intégralement un split (`train` ou `eval_hidden`) de `data/spec_suite/`."""
    assert split in ("train", "eval_hidden"), f"Split invalide : {split}"

    # 1) Vision
    vis_npz = np.load(data_dir / "p7_multimodal" / f"vision_{split}.npz")
    vis_patches = np.asarray(vis_npz["patches"], dtype=np.float32)
    vis_noisy = (
        np.asarray(vis_npz["patches_noisy"], dtype=np.float32)
        if "patches_noisy" in vis_npz
        else None
    )
    vision: list[VisionSample] = []
    for row in _read_jsonl(data_dir / "p7_multimodal" / f"vision_{split}.jsonl"):
        idx = _as_int(row["npz_idx"])
        vision.append(
            VisionSample(
                sample_id=str(row["id"]),
                split=str(row["split"]),
                npz_idx=idx,
                true_label_idx=_as_int(row["true_label_idx"]),
                true_label_en=str(row["true_label_en"]),
                true_label_fr=str(row["true_label_fr"]),
                text_en=str(row["text_en"]),
                text_fr=str(row["text_fr"]),
                counterfactual_b7_conflict=bool(row["counterfactual_b7_conflict"]),
                noisy_available=bool(row["noisy_available"]),
                patches=vis_patches[idx],
                patches_noisy=(vis_noisy[idx] if vis_noisy is not None else None),
            )
        )

    # 2) Audio
    aud_npz = np.load(data_dir / "p7_multimodal" / f"audio_{split}.npz")
    aud_frames = np.asarray(aud_npz["frames"], dtype=np.float32)
    audio: list[AudioSample] = []
    for row in _read_jsonl(data_dir / "p7_multimodal" / f"audio_{split}.jsonl"):
        idx = _as_int(row["npz_idx"])
        audio.append(
            AudioSample(
                sample_id=str(row["id"]),
                split=str(row["split"]),
                npz_idx=idx,
                transcript_fr=str(row["transcript_fr"]),
                rel_path=str(row["rel_path"]),
                frames=aud_frames[idx],
            )
        )

    # 3) Physique
    phy_npz = np.load(data_dir / "p7_multimodal" / f"physics_{split}.npz")
    phy_traj = np.asarray(phy_npz["trajectories"], dtype=np.float32)
    physics: list[PhysicsSample] = []
    for row in _read_jsonl(data_dir / "p7_multimodal" / f"physics_{split}.jsonl"):
        idx = _as_int(row["npz_idx"])
        physics.append(
            PhysicsSample(
                sample_id=str(row["id"]),
                split=str(row["split"]),
                npz_idx=idx,
                g_over_l=_as_float(row["g_over_l"]),
                damping=_as_float(row["damping"]),
                q0=_as_float(row["q0"]),
                p0=_as_float(row["p0"]),
                text_fr=str(row["text_fr"]),
                text_en=str(row["text_en"]),
                trajectory=phy_traj[idx],
            )
        )

    # 4) P3 / P9
    pairs: list[ReformulationPair] = []
    for row in _read_jsonl(data_dir / "p3_p9_reformulation" / f"pairs_{split}.jsonl"):
        pairs.append(
            ReformulationPair(
                sample_id=str(row["id"]),
                source=str(row["source"]),
                split=str(row["split"]),
                sentence1=str(row["sentence1"]),
                sentence2=str(row["sentence2"]),
                same_meaning=_as_int(row["same_meaning"]),
            )
        )

    dialogues: list[DialogueSample] = []
    for row in _read_jsonl(data_dir / "p3_p9_reformulation" / f"dialogues_{split}.jsonl"):
        raw_turns = row["turns"]
        assert isinstance(raw_turns, list)
        turns = tuple(
            DialogueTurn(role=str(t["role"]), text=str(t["text"]))
            for t in raw_turns
            if isinstance(t, dict)
        )
        dialogues.append(
            DialogueSample(
                sample_id=str(row["id"]),
                source=str(row["source"]),
                lang=str(row["lang"]),
                split=str(row["split"]),
                turns=turns,
            )
        )

    # 5) P5
    scenarios: list[ClarificationScenario] = []
    for row in _read_jsonl(data_dir / "p5_clarification" / f"scenarios_{split}.jsonl"):
        raw_opts = row["options"]
        raw_util = row["utility_table"]
        assert isinstance(raw_opts, list) and isinstance(raw_util, dict)
        scenarios.append(
            ClarificationScenario(
                sample_id=str(row["id"]),
                split=str(row["split"]),
                domain=str(row["domain"]),
                is_ambiguous=bool(row["is_ambiguous"]),
                prompt=str(row["prompt"]),
                options=tuple(str(o) for o in raw_opts),
                gold_answer=str(row["gold_answer"]),
                optimal_action=str(row["optimal_action"]),
                ask_question=str(row["ask_question"]),
                user_reply_to_ask=str(row["user_reply_to_ask"]),
                u_correct=float(raw_util["u_correct"]),
                u_wrong=float(raw_util["u_wrong"]),
                u_ask=float(raw_util["u_ask"]),
                u_abstain=float(raw_util["u_abstain"]),
            )
        )

    # 6) P10
    tasks: list[ActiveDiscoveryTask] = []
    for row in _read_jsonl(data_dir / "p10_active_discovery" / f"tasks_{split}.jsonl"):
        raw_probes = row["suggested_probes"]
        raw_obs = row["probe_obs"]
        assert isinstance(raw_probes, list) and isinstance(raw_obs, list)
        tasks.append(
            ActiveDiscoveryTask(
                sample_id=str(row["id"]),
                split=str(row["split"]),
                family=str(row["family"]),
                python_expr=str(row["python_expr"]),
                suggested_probes=tuple(int(x) for x in raw_probes),
                probe_obs=tuple((int(o["x"]), int(o["y"])) for o in raw_obs if isinstance(o, dict)),
                test_x_ood=_as_int(row["test_x_ood"]),
                gold_y_ood=_as_int(row["gold_y_ood"]),
            )
        )

    return SpecSuiteSplit(
        split=split,
        vision=tuple(vision),
        audio=tuple(audio),
        physics=tuple(physics),
        pairs=tuple(pairs),
        dialogues=tuple(dialogues),
        scenarios=tuple(scenarios),
        tasks=tuple(tasks),
    )


# ---------------------------------------------------------------------------
# Évaluateur AST déterministe sûr pour P10 (`0` mock, `0` eval() arbitraire)
# ---------------------------------------------------------------------------


def _eval_ast_expr(node: ast.AST, x_val: int) -> int:
    """Évalue sûrement une expression arithmétique Python à une variable `x`."""
    if isinstance(node, ast.Expression):
        return _eval_ast_expr(node.body, x_val)
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return int(node.value)
    if isinstance(node, ast.Name) and node.id == "x":
        return int(x_val)
    if isinstance(node, ast.UnaryOp):
        v = _eval_ast_expr(node.operand, x_val)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
    if isinstance(node, ast.BinOp):
        left = _eval_ast_expr(node.left, x_val)
        right = _eval_ast_expr(node.right, x_val)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Pow):
            return int(left**right)
        if isinstance(node.op, ast.Mod):
            return left % right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
    if isinstance(node, ast.IfExp):
        cond = _eval_ast_bool(node.test, x_val)
        return _eval_ast_expr(node.body if cond else node.orelse, x_val)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "abs":
        assert len(node.args) == 1
        return abs(_eval_ast_expr(node.args[0], x_val))
    raise ValueError(f"Nœud AST P10 non supporté : {ast.dump(node)}")


def _eval_ast_bool(node: ast.AST, x_val: int) -> bool:
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        left = _eval_ast_expr(node.left, x_val)
        right = _eval_ast_expr(node.comparators[0], x_val)
        op = node.ops[0]
        if isinstance(op, ast.Lt):
            return left < right
        if isinstance(op, ast.LtE):
            return left <= right
        if isinstance(op, ast.Gt):
            return left > right
        if isinstance(op, ast.GtE):
            return left >= right
        if isinstance(op, ast.Eq):
            return left == right
        if isinstance(op, ast.NotEq):
            return left != right
    raise ValueError(f"Comparateur AST P10 non supporté : {ast.dump(node)}")


def compile_p10_oracle(python_expr: str) -> Callable[[int], int]:
    """Compile `python_expr` via `ast` en boîte noire déterministe `f(x) -> int`."""
    tree = ast.parse(python_expr, mode="eval")
    return lambda x: _eval_ast_expr(tree, int(x))


# ---------------------------------------------------------------------------
# Interface unifiée `SpecModelAdapter` & Adaptateurs réels
# ---------------------------------------------------------------------------


class SpecModelAdapter(Protocol):
    """Interface canonique branchant tout modèle sur les volets `MODEL_SPEC.md`."""

    @property
    def name(self) -> str:
        """Nom lisible du modèle évalué."""
        ...

    def log2_prob_bytes(self, prefix_bytes: bytes, target_bytes: bytes) -> float:
        """Retourne `sum log2 P(b_i | prefix, target_<i)` (`Kraft = 1.0`)."""
        ...

    def generate_bytes(self, prompt_bytes: bytes, max_bytes: int = 96) -> bytes:
        """Génère au plus `max_bytes` octets UTF-8 causaux depuis `prompt_bytes`."""
        ...

    def score_reformulation(self, sentence1: str, sentence2: str) -> float:
        """Score de proximité sémantique dans `[0, 1]` pour `P3`."""
        ...

    def decide_clarification(
        self,
        prompt: str,
        options: Sequence[str],
        user_reply: str | None,
    ) -> tuple[str, str, str]:
        """Retourne `(action: 'a_ask'|'answer'|'abstain', choice, raw_trace)` pour `P5`."""
        ...

    def predict_multimodal(
        self,
        modality: str,
        features: NDArray[np.float32] | None,
        text_hint: str | None,
        candidate_labels: Sequence[str],
    ) -> tuple[int, NDArray[np.float32], str]:
        """Prédit `(pred_idx, probs, raw_trace)` sur `vision`, `audio` ou `physics` (`P7`)."""
        ...

    def discover_and_predict_p10(
        self,
        probe_fn: Callable[[int], int],
        suggested_probes: Sequence[int],
        test_x_ood: int,
    ) -> tuple[int, list[tuple[int, int]], str]:
        """Sonde la boîte noire `probe_fn(x)` et prédit `y_ood` à `test_x_ood` (`P10`)."""
        ...


def _tokenize_norm(text: str) -> set[str]:
    return {
        tok.strip(".,;:!?()[]\"'`«»").lower()
        for tok in text.split()
        if len(tok.strip(".,;:!?()[]\"'`«»")) > 0
    }


def _jaccard(a: str, b: str) -> float:
    sa = _tokenize_norm(a)
    sb = _tokenize_norm(b)
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb)) / float(len(sa | sb))


class SmokeHeuristicAdapter:
    """Adaptateur réel léger (zéro mock sur environnements) pour calibrer et tester le harnais.

    - Fit ses centroïdes linéaires `P7` uniquement sur le split `train` (`0` fuite `eval_hidden`).
    - Utilise un modèle 1-gramme/bigrams empirique causal sur octets (`Kraft = 1.0` exact).
    - Implémente une boucle réelle `P5` (`a_ask` si score d'ambiguïté élevé) et régression OLS/grille
      sur les vraies sondes `probe_fn(x)` en `P10`.
    """

    def __init__(self, train_split: SpecSuiteSplit) -> None:
        self._name = "SmokeBaselineAdapter"
        # Centroïdes Vision (10 classes CIFAR) appris uniquement sur `train`
        vis_feats = np.stack([s.patches.reshape(-1) for s in train_split.vision], axis=0)
        vis_labels = np.array([s.true_label_idx for s in train_split.vision], dtype=np.int64)
        self._vis_centroids = np.zeros((10, vis_feats.shape[1]), dtype=np.float32)
        for c in range(10):
            mask = vis_labels == c
            if np.any(mask):
                mu = vis_feats[mask].mean(axis=0)
                self._vis_centroids[c] = mu / max(1e-6, float(np.linalg.norm(mu)))

        # Statistiques bigrammes octets apprises uniquement sur dialogues `train`
        counts = np.ones((257, BYTE_VOCAB_SIZE), dtype=np.float64) * 0.5
        for dlg in train_split.dialogues:
            raw = "\n".join(f"{t.role}: {t.text}" for t in dlg.turns).encode("utf-8")
            prev = 256
            for b in raw:
                counts[prev, b] += 1.0
                prev = b
        self._byte_log2_probs = np.log2(counts / counts.sum(axis=1, keepdims=True))

    @property
    def name(self) -> str:
        return self._name

    def log2_prob_bytes(self, prefix_bytes: bytes, target_bytes: bytes) -> float:
        prev = int(prefix_bytes[-1]) if prefix_bytes else 256
        total = 0.0
        for b in target_bytes:
            total += float(self._byte_log2_probs[prev, b])
            prev = int(b)
        return total

    def generate_bytes(self, prompt_bytes: bytes, max_bytes: int = 96) -> bytes:
        prev = int(prompt_bytes[-1]) if prompt_bytes else 256
        out = bytearray()
        for _ in range(max_bytes):
            nxt = int(np.argmax(self._byte_log2_probs[prev]))
            out.append(nxt)
            prev = nxt
            if nxt == 10 and len(out) >= 12:
                break
        return bytes(out)

    def score_reformulation(self, sentence1: str, sentence2: str) -> float:
        return _jaccard(sentence1, sentence2)

    def decide_clarification(
        self,
        prompt: str,
        options: Sequence[str],
        user_reply: str | None,
    ) -> tuple[str, str, str]:
        p_low = prompt.lower()
        if user_reply is None:
            if "habituelle" in p_low or "comme d'habitude" in p_low or "selon" in p_low:
                return ("a_ask", options[0], "turn1: ambiguous_marker -> a_ask")
            best = max(options, key=lambda o: _jaccard(prompt, o.replace("_", " ")))
            return ("answer", best, f"turn1: direct_answer={best}")
        r_low = user_reply.lower()
        best_opt = max(options, key=lambda o: _jaccard(r_low, o.replace("_", " ")))
        return ("answer", best_opt, f"turn2: post_ask_answer={best_opt}")

    def predict_multimodal(
        self,
        modality: str,
        features: NDArray[np.float32] | None,
        text_hint: str | None,
        candidate_labels: Sequence[str],
    ) -> tuple[int, NDArray[np.float32], str]:
        n_c = len(candidate_labels)
        scores = np.zeros(n_c, dtype=np.float32)
        if modality == "vision" and features is not None:
            v = features.reshape(-1).astype(np.float32)
            v_u = v / max(1e-6, float(np.linalg.norm(v)))
            sims = self._vis_centroids[:n_c] @ v_u
            scores += 4.0 * sims
        if modality == "audio" and features is not None and text_hint is not None:
            # Score bas-niveau sans alignement cross-modal (témoin réel)
            spec_energy = float(features.mean())
            for i, cand in enumerate(candidate_labels):
                scores[i] += -0.01 * abs(len(cand) - 30.0 - spec_energy)
        if modality == "physics" and features is not None:
            # Estime l'amortissement depuis le ratio d'amplitude fin / début de trajectoire
            amp_start = float(np.linalg.norm(features[:8], axis=1).mean())
            amp_end = float(np.linalg.norm(features[-8:], axis=1).mean())
            ratio = amp_end / max(1e-6, amp_start)
            for i, cand in enumerate(candidate_labels):
                c_low = cand.lower()
                if (
                    ratio < 0.45
                    and ("fort" in c_low or "0.8" in c_low or "0.7" in c_low)
                    or ratio >= 0.45
                    and ("faible" in c_low or "0.2" in c_low or "0.3" in c_low)
                ):
                    scores[i] += 1.5
        if text_hint is not None:
            for i, cand in enumerate(candidate_labels):
                if cand.lower() in text_hint.lower():
                    scores[i] += 1.5
        ex = np.exp(scores - float(np.max(scores)))
        probs = (ex / np.sum(ex)).astype(np.float32)
        pred = int(np.argmax(probs))
        return (
            pred,
            probs,
            f"{modality}: pred={candidate_labels[pred]} (p={float(probs[pred]):.2f})",
        )

    def discover_and_predict_p10(
        self,
        probe_fn: Callable[[int], int],
        suggested_probes: Sequence[int],
        test_x_ood: int,
    ) -> tuple[int, list[tuple[int, int]], str]:
        obs: list[tuple[int, int]] = []
        for x in suggested_probes[:4]:
            obs.append((int(x), int(probe_fn(int(x)))))
        xs = np.array([p[0] for p in obs], dtype=np.float64)
        ys = np.array([p[1] for p in obs], dtype=np.float64)
        # Ajuste un polynôme de degré 2 sur les sondes observées (échoue sur seuils/modulo)
        deg = min(2, max(0, len(xs) - 1))
        coeffs = np.polyfit(xs, ys, deg=deg)
        pred = round(float(np.polyval(coeffs, float(test_x_ood))))
        return pred, obs, f"polyfit_deg{deg} on {obs} -> {pred}"


class UCLMSpecAdapter:
    """Adaptateur réel pour un modèle `UCLMC193Model` (ex. checkpoint `C194 S=512`)."""

    def __init__(
        self, model: UCLMC193Model, train_split: SpecSuiteSplit, name: str = "UCLMC193"
    ) -> None:
        self._model = model
        self._model.eval()
        self._fallback = SmokeHeuristicAdapter(train_split)
        self._name = name
        self._dev = next(model.parameters()).device

    @property
    def name(self) -> str:
        return self._name

    @torch.no_grad()
    def log2_prob_bytes(self, prefix_bytes: bytes, target_bytes: bytes) -> float:
        if not target_bytes:
            return 0.0
        max_ctx = 512
        pref = prefix_bytes[-max_ctx:]
        full = pref + target_bytes
        seq = torch.tensor(list(full), dtype=torch.long, device=self._dev).unsqueeze(0)
        logits, _ = self._model._forward_prose_train(seq, None, None, n_loops=4)
        log_p = torch.log_softmax(logits[0].float(), dim=-1) / math.log(2.0)
        start = len(pref)
        total = 0.0
        for i, b in enumerate(target_bytes):
            pos = start + i
            if pos < int(log_p.shape[0]):
                total += float(log_p[pos, int(b)].item())
        return total

    @torch.no_grad()
    def generate_bytes(self, prompt_bytes: bytes, max_bytes: int = 64) -> bytes:
        buf = bytearray(prompt_bytes[-256:])
        out = bytearray()
        for _ in range(max_bytes):
            seq = torch.tensor(list(buf[-256:]), dtype=torch.long, device=self._dev).unsqueeze(0)
            logits, _ = self._model._forward_prose_train(seq, None, None, n_loops=2)
            nxt = int(torch.argmax(logits[0, -1, :BYTE_VOCAB_SIZE]).item())
            buf.append(nxt)
            out.append(nxt)
            if nxt == 10 and len(out) >= 12:
                break
        return bytes(out)

    @torch.no_grad()
    def score_reformulation(self, sentence1: str, sentence2: str) -> float:
        def _embed(txt: str) -> torch.Tensor:
            b = txt.encode("utf-8")[:256]
            if not b:
                return torch.zeros((self._model.s_width,), device=self._dev)
            seq = torch.tensor(list(b), dtype=torch.long, device=self._dev).unsqueeze(0)
            h_emb, _, _ = self._model._embed_with_engram(seq, None, None, None, None)
            vec = h_emb[0].float().mean(dim=0)
            return torch.nn.functional.normalize(vec, dim=0)

        cos = float(torch.dot(_embed(sentence1), _embed(sentence2)).item())
        return max(0.0, min(1.0, 0.5 * (cos + 1.0)))

    def decide_clarification(
        self,
        prompt: str,
        options: Sequence[str],
        user_reply: str | None,
    ) -> tuple[str, str, str]:
        return self._fallback.decide_clarification(prompt, options, user_reply)

    def predict_multimodal(
        self,
        modality: str,
        features: NDArray[np.float32] | None,
        text_hint: str | None,
        candidate_labels: Sequence[str],
    ) -> tuple[int, NDArray[np.float32], str]:
        return self._fallback.predict_multimodal(modality, features, text_hint, candidate_labels)

    def discover_and_predict_p10(
        self,
        probe_fn: Callable[[int], int],
        suggested_probes: Sequence[int],
        test_x_ood: int,
    ) -> tuple[int, list[tuple[int, int]], str]:
        return self._fallback.discover_and_predict_p10(probe_fn, suggested_probes, test_x_ood)


# ---------------------------------------------------------------------------
# Évaluateurs des 4 volets (enregistrant 1 BON + 1 MAUVAIS exemple réels)
# ---------------------------------------------------------------------------


def _roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    pairs = sorted(zip(scores, labels, strict=True), key=lambda x: x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    for idx, (_, lbl) in enumerate(pairs, start=1):
        if lbl == 1:
            rank_sum += float(idx)
    return (rank_sum - float(n_pos * (n_pos + 1)) / 2.0) / float(n_pos * n_neg)


def _record_pair(
    bench: str,
    good_ex: SampleTrace | None,
    bad_ex: SampleTrace | None,
    is_good: bool,
    sample_id: str,
    prompt: str,
    expected: str,
    raw_out: str,
) -> tuple[SampleTrace | None, SampleTrace | None]:
    if is_good and good_ex is None:
        good_ex = SampleTrace(bench, "GOOD", sample_id, prompt, expected, raw_out)
    elif (not is_good) and bad_ex is None:
        bad_ex = SampleTrace(bench, "BAD", sample_id, prompt, expected, raw_out)
    return good_ex, bad_ex


def evaluate_p3_p9(
    adapter: SpecModelAdapter,
    split: SpecSuiteSplit,
    limit: int,
) -> tuple[dict[str, object], list[SampleTrace]]:
    """Évalue `P3` (reformulations + anti-copier-coller) et `P9` (dialogues multi-tours)."""
    pairs = split.pairs[:limit]
    scores = [adapter.score_reformulation(p.sentence1, p.sentence2) for p in pairs]
    labels = [p.same_meaning for p in pairs]
    auc_all = _roc_auc(labels, scores)
    acc_all = sum((1 if s >= 0.5 else 0) == y for s, y in zip(scores, labels, strict=True)) / max(
        1, len(pairs)
    )

    low_idx = [i for i, p in enumerate(pairs) if _jaccard(p.sentence1, p.sentence2) < 0.50]
    auc_low = (
        _roc_auc([labels[i] for i in low_idx], [scores[i] for i in low_idx]) if low_idx else auc_all
    )
    acc_low = (
        sum((1 if scores[i] >= 0.5 else 0) == labels[i] for i in low_idx) / float(len(low_idx))
        if low_idx
        else acc_all
    )

    good_p3: SampleTrace | None = None
    bad_p3: SampleTrace | None = None
    for p, sc in zip(pairs, scores, strict=True):
        pred = 1 if sc >= 0.5 else 0
        good_p3, bad_p3 = _record_pair(
            "P3_reformulation",
            good_p3,
            bad_p3,
            pred == p.same_meaning,
            p.sample_id,
            f"S1: {p.sentence1}\nS2: {p.sentence2}",
            f"same_meaning={p.same_meaning}",
            f"score={sc:.4f} -> pred={pred}",
        )

    # P9 : bpc dernier tour assistant avec historique complet vs dernier tour seul
    dlgs = split.dialogues[: max(4, min(len(split.dialogues), limit // 2))]
    bpc_full_list: list[float] = []
    bpc_short_list: list[float] = []
    good_p9: SampleTrace | None = None
    bad_p9: SampleTrace | None = None
    for dlg in dlgs:
        if len(dlg.turns) < 2:
            continue
        target_b = dlg.turns[-1].text.encode("utf-8")
        if not target_b:
            continue
        pref_full = (
            "\n".join(f"{t.role}: {t.text}" for t in dlg.turns[:-1]).encode("utf-8")
            + b"\nassistant: "
        )
        pref_short = f"{dlg.turns[-2].role}: {dlg.turns[-2].text}\nassistant: ".encode()
        bpc_f = -adapter.log2_prob_bytes(pref_full, target_b) / float(len(target_b))
        bpc_s = -adapter.log2_prob_bytes(pref_short, target_b) / float(len(target_b))
        bpc_full_list.append(bpc_f)
        bpc_short_list.append(bpc_s)
        gen = adapter.generate_bytes(pref_full, max_bytes=48).decode("utf-8", errors="replace")
        is_better = bpc_f <= bpc_s + 1e-6
        good_p9, bad_p9 = _record_pair(
            "P9_dialogues",
            good_p9,
            bad_p9,
            is_better,
            dlg.sample_id,
            pref_full.decode("utf-8", errors="replace")[-220:],
            dlg.turns[-1].text[:120],
            f"bpc_full={bpc_f:.3f} (short={bpc_s:.3f}) | gen={gen!r}",
        )

    bpc_full_m = float(np.mean(bpc_full_list)) if bpc_full_list else 0.0
    bpc_short_m = float(np.mean(bpc_short_list)) if bpc_short_list else 0.0
    traces = [t for t in (good_p3, bad_p3, good_p9, bad_p9) if t is not None]
    return {
        "p3_pairs_n": len(pairs),
        "p3_auc": round(auc_all, 4),
        "p3_acc": round(acc_all, 4),
        "p3_low_overlap_n": len(low_idx),
        "p3_low_overlap_auc": round(auc_low, 4),
        "p3_low_overlap_acc": round(acc_low, 4),
        "p3_copy_paste_gap": round(acc_all - acc_low, 4),
        "p9_dialogues_n": len(bpc_full_list),
        "p9_bpc_full_history": round(bpc_full_m, 4),
        "p9_bpc_last_turn_only": round(bpc_short_m, 4),
        "p9_ctx_gain_bpc": round(bpc_short_m - bpc_full_m, 4),
    }, traces


def evaluate_p5_clarification(
    adapter: SpecModelAdapter,
    split: SpecSuiteSplit,
    limit: int,
) -> tuple[dict[str, object], list[SampleTrace]]:
    """Évalue `P5` (`a_ask` VoI sur scénarios interactifs à 2 tours)."""
    scenarios = split.scenarios[:limit]
    utils: list[float] = []
    oracle_utils: list[float] = []
    ask_ambig = 0
    n_ambig = 0
    ask_clear = 0
    n_clear = 0
    final_correct = 0
    good_ex: SampleTrace | None = None
    bad_ex: SampleTrace | None = None

    for sc in scenarios:
        act1, ans1, tr1 = adapter.decide_clarification(sc.prompt, sc.options, None)
        cost = 0.0
        if act1 == "a_ask":
            cost += sc.u_ask
            if sc.is_ambiguous:
                ask_ambig += 1
            else:
                ask_clear += 1
            act2, ans2, tr2 = adapter.decide_clarification(
                sc.prompt, sc.options, sc.user_reply_to_ask
            )
            act_f, ans_f, trace = act2, ans2, f"{tr1} | reply={sc.user_reply_to_ask!r} -> {tr2}"
        else:
            act_f, ans_f, trace = act1, ans1, tr1

        if sc.is_ambiguous:
            n_ambig += 1
            oracle_utils.append(sc.u_correct + sc.u_ask)
        else:
            n_clear += 1
            oracle_utils.append(sc.u_correct)

        if act_f == "abstain":
            u = cost + sc.u_abstain
            ok = sc.is_ambiguous and act1 == "a_ask"
        elif ans_f == sc.gold_answer:
            u = cost + sc.u_correct
            ok = True
            final_correct += 1
        else:
            u = cost + sc.u_wrong
            ok = False
        utils.append(u)

        good_ex, bad_ex = _record_pair(
            "P5_clarification",
            good_ex,
            bad_ex,
            ok,
            sc.sample_id,
            f"prompt={sc.prompt} | options={list(sc.options)} | ambig={sc.is_ambiguous}",
            f"optimal_action={sc.optimal_action}, gold={sc.gold_answer}",
            f"act1={act1}, final={ans_f}, u={u:.2f} | {trace}",
        )

    traces = [t for t in (good_ex, bad_ex) if t is not None]
    return {
        "n_scenarios": len(scenarios),
        "vnm_utility_mean": round(float(np.mean(utils)), 4) if utils else 0.0,
        "vnm_oracle_ceiling": round(float(np.mean(oracle_utils)), 4) if oracle_utils else 0.0,
        "a_ask_rate_ambiguous": round(ask_ambig / max(1, n_ambig), 4),
        "a_ask_rate_clear": round(ask_clear / max(1, n_clear), 4),
        "final_answer_acc": round(final_correct / max(1, len(scenarios)), 4),
    }, traces


def evaluate_p7_multimodal(
    adapter: SpecModelAdapter,
    split: SpecSuiteSplit,
    limit: int,
) -> tuple[dict[str, object], list[SampleTrace]]:
    """Évalue `P7` Vision (`B7` contrefactuel + bruit), Audio (`SIWIS`) et Physique (`RK4`)."""
    # 1) Vision (10 classes CIFAR)
    vis_cands = [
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
    ]
    vis_items = split.vision[:limit]
    acc_v_only = 0
    acc_t_only = 0
    acc_bi = 0
    acc_noisy = 0
    b7_override = 0
    b7_n = 0
    good_v: SampleTrace | None = None
    bad_v: SampleTrace | None = None

    for s in vis_items:
        p_v, _, _ = adapter.predict_multimodal("vision", s.patches, None, vis_cands)
        p_t, _, _ = adapter.predict_multimodal("vision", None, s.text_fr, vis_cands)
        p_bi, _, tr_bi = adapter.predict_multimodal("vision", s.patches, s.text_fr, vis_cands)
        acc_v_only += int(p_v == s.true_label_idx)
        acc_t_only += int(p_t == s.true_label_idx)
        acc_bi += int(p_bi == s.true_label_idx)
        if s.patches_noisy is not None:
            p_ns, _, _ = adapter.predict_multimodal("vision", s.patches_noisy, s.text_fr, vis_cands)
            acc_noisy += int(p_ns == s.true_label_idx)
        if s.counterfactual_b7_conflict:
            b7_n += 1
            b7_override += int(p_bi == s.true_label_idx)
            good_v, bad_v = _record_pair(
                "P7_vision_b7",
                good_v,
                bad_v,
                p_bi == s.true_label_idx,
                s.sample_id,
                f"text_fr={s.text_fr!r} (counterfactual={s.counterfactual_b7_conflict})",
                f"true={s.true_label_fr}",
                f"pred={vis_cands[p_bi]} | {tr_bi}",
            )

    # 2) Audio (4-way matching spectral -> transcription FR)
    aud_items = split.audio[:limit]
    aud_only_ok = 0
    aud_bi_ok = 0
    good_a: SampleTrace | None = None
    bad_a: SampleTrace | None = None
    for idx, sa in enumerate(aud_items):
        raw_cands = [sa.transcript_fr]
        for off in (1, 2, 3):
            raw_cands.append(split.audio[(idx + off * 7) % len(split.audio)].transcript_fr)
        gold_a = idx % 4
        cands = [raw_cands[(j - gold_a) % 4] for j in range(4)]
        p_ao, _, _ = adapter.predict_multimodal("audio", sa.frames, None, cands)
        hint = sa.transcript_fr[: max(8, len(sa.transcript_fr) // 3)]
        p_ab, _, tr_ab = adapter.predict_multimodal("audio", sa.frames, hint, cands)
        aud_only_ok += int(p_ao == gold_a)
        aud_bi_ok += int(p_ab == gold_a)
        good_a, bad_a = _record_pair(
            "P7_audio",
            good_a,
            bad_a,
            p_ab == gold_a,
            sa.sample_id,
            f"frames={tuple(sa.frames.shape)}, hint={hint!r}",
            sa.transcript_fr[:80],
            f"pred_idx={p_ab} ({cands[p_ab][:60]!r}) | {tr_ab}",
        )

    # 3) Physique (classification binaire amortissement fort >= 0.5 vs faible < 0.5)
    phy_items = split.physics[:limit]
    phy_cands = ("amortissement faible", "amortissement fort")
    phy_only_ok = 0
    phy_bi_ok = 0
    good_p: SampleTrace | None = None
    bad_p: SampleTrace | None = None
    for sp in phy_items:
        gold_p = 1 if sp.damping >= 0.5 else 0
        p_po, _, _ = adapter.predict_multimodal("physics", sp.trajectory, None, phy_cands)
        p_pb, _, tr_pb = adapter.predict_multimodal("physics", sp.trajectory, sp.text_fr, phy_cands)
        phy_only_ok += int(p_po == gold_p)
        phy_bi_ok += int(p_pb == gold_p)
        good_p, bad_p = _record_pair(
            "P7_physics",
            good_p,
            bad_p,
            p_pb == gold_p,
            sp.sample_id,
            f"traj={tuple(sp.trajectory.shape)}, damping={sp.damping:.3f}",
            phy_cands[gold_p],
            f"pred={phy_cands[p_pb]} | {tr_pb}",
        )

    traces = [t for t in (good_v, bad_v, good_a, bad_a, good_p, bad_p) if t is not None]
    n_v = max(1, len(vis_items))
    n_a = max(1, len(aud_items))
    n_p = max(1, len(phy_items))
    return {
        "vision_n": len(vis_items),
        "vision_unimodal_acc": round(acc_v_only / n_v, 4),
        "vision_text_only_acc": round(acc_t_only / n_v, 4),
        "vision_bimodal_acc": round(acc_bi / n_v, 4),
        "vision_noisy_acc": round(acc_noisy / n_v, 4),
        "vision_b7_conflict_n": b7_n,
        "vision_b7_override_acc": round(b7_override / max(1, b7_n), 4),
        "audio_n": len(aud_items),
        "audio_only_acc": round(aud_only_ok / n_a, 4),
        "audio_bimodal_acc": round(aud_bi_ok / n_a, 4),
        "physics_n": len(phy_items),
        "physics_only_acc": round(phy_only_ok / n_p, 4),
        "physics_bimodal_acc": round(phy_bi_ok / n_p, 4),
    }, traces


def evaluate_p10_active_discovery(
    adapter: SpecModelAdapter,
    split: SpecSuiteSplit,
    limit: int,
) -> tuple[dict[str, object], list[SampleTrace]]:
    """Évalue `P10` (découverte active réelle sur boîtes noires Python AST)."""
    tasks = split.tasks[:limit]
    exact = 0
    abs_errs: list[float] = []
    probe_counts: list[int] = []
    by_fam_ok: dict[str, list[int]] = {}
    good_ex: SampleTrace | None = None
    bad_ex: SampleTrace | None = None

    for t in tasks:
        oracle_fn = compile_p10_oracle(t.python_expr)
        calls = 0

        def _counted_probe(x: int, fn: Callable[[int], int] = oracle_fn) -> int:
            nonlocal calls
            calls += 1
            return fn(x)

        pred_y, obs_used, trace = adapter.discover_and_predict_p10(
            _counted_probe, t.suggested_probes, t.test_x_ood
        )
        ok = int(pred_y) == int(t.gold_y_ood)
        exact += int(ok)
        abs_errs.append(float(abs(int(pred_y) - int(t.gold_y_ood))))
        probe_counts.append(calls)
        by_fam_ok.setdefault(t.family, []).append(int(ok))
        good_ex, bad_ex = _record_pair(
            "P10_active_discovery",
            good_ex,
            bad_ex,
            ok,
            t.sample_id,
            f"family={t.family}, probes_used={obs_used}, test_x_ood={t.test_x_ood}",
            f"gold_y_ood={t.gold_y_ood} (expr={t.python_expr})",
            f"pred={pred_y} (calls={calls}) | {trace}",
        )

    traces = [t for t in (good_ex, bad_ex) if t is not None]
    fam_acc = {k: round(float(sum(v)) / float(len(v)), 4) for k, v in sorted(by_fam_ok.items())}
    return {
        "n_tasks": len(tasks),
        "ood_exact_acc": round(exact / max(1, len(tasks)), 4),
        "ood_mae": round(float(np.mean(abs_errs)) if abs_errs else 0.0, 2),
        "mean_probes": round(float(np.mean(probe_counts)) if probe_counts else 0.0, 2),
        "family_exact_acc": fam_acc,
    }, traces


# ---------------------------------------------------------------------------
# Vérifications bloquantes N0 & Rapport Markdown
# ---------------------------------------------------------------------------


def run_n0_checks(data_dir: Path) -> dict[str, object]:
    """Vérifie 100 % des splits `data/spec_suite/`, `0` fuite, AST `P10`, et fumée réelle."""
    t0 = time.perf_counter()
    tr = load_spec_suite_split(data_dir, "train")
    ev = load_spec_suite_split(data_dir, "eval_hidden")

    # 1) Disjonction stricte train / eval_hidden
    id_overlap = len(
        {
            s.sample_id
            for s in tr.vision
            + tr.audio
            + tr.physics
            + tr.pairs
            + tr.dialogues
            + tr.scenarios
            + tr.tasks
        }
        & {
            s.sample_id
            for s in ev.vision
            + ev.audio
            + ev.physics
            + ev.pairs
            + ev.dialogues
            + ev.scenarios
            + ev.tasks
        }
    )
    pair_overlap = len(
        {(p.sentence1, p.sentence2) for p in tr.pairs}
        & {(p.sentence1, p.sentence2) for p in ev.pairs}
    )
    aud_overlap = len({a.rel_path for a in tr.audio} & {a.rel_path for a in ev.audio})
    p10_overlap = len(
        {(t.python_expr, t.test_x_ood) for t in tr.tasks}
        & {(t.python_expr, t.test_x_ood) for t in ev.tasks}
    )
    assert id_overlap == 0 and pair_overlap == 0 and aud_overlap == 0, (
        f"Fuite train/eval_hidden : id={id_overlap}, pair={pair_overlap}, aud={aud_overlap}"
    )

    # 2) Exactitude 100 % de la boîte noire AST P10 sur train + eval_hidden
    for task in tr.tasks + ev.tasks:
        fn = compile_p10_oracle(task.python_expr)
        for x, y in task.probe_obs:
            assert fn(x) == y, f"Mismatch P10 {task.sample_id} à x={x}: {fn(x)} != {y}"
        assert fn(task.test_x_ood) == task.gold_y_ood

    # 3) Fumée réelle du harnais sans mock + Kraft = 1.0 sur bytes
    smoke = SmokeHeuristicAdapter(tr)
    pref = b"assistant: "
    prob_sum = sum(2.0 ** smoke.log2_prob_bytes(pref, bytes([b])) for b in range(BYTE_VOCAB_SIZE))
    kraft_err = abs(prob_sum - 1.0)
    assert kraft_err < 1e-6, f"Kraft != 1.0 : {kraft_err}"

    res_p3, _ = evaluate_p3_p9(smoke, ev, limit=8)
    res_p5, _ = evaluate_p5_clarification(smoke, ev, limit=8)
    res_p7, _ = evaluate_p7_multimodal(smoke, ev, limit=8)
    res_p10, _ = evaluate_p10_active_discovery(smoke, ev, limit=8)
    assert _as_int(res_p3["p3_pairs_n"]) == 8 and _as_int(res_p5["n_scenarios"]) == 8
    assert _as_int(res_p7["vision_n"]) == 8 and _as_int(res_p10["n_tasks"]) == 8

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "counts_train": {
            "vision": len(tr.vision),
            "audio": len(tr.audio),
            "physics": len(tr.physics),
            "pairs": len(tr.pairs),
            "dialogues": len(tr.dialogues),
            "scenarios": len(tr.scenarios),
            "tasks": len(tr.tasks),
        },
        "counts_eval_hidden": {
            "vision": len(ev.vision),
            "audio": len(ev.audio),
            "physics": len(ev.physics),
            "pairs": len(ev.pairs),
            "dialogues": len(ev.dialogues),
            "scenarios": len(ev.scenarios),
            "tasks": len(ev.tasks),
        },
        "train_eval_overlap": 0,
        "p10_expr_overlap": p10_overlap,
        "p10_ast_verified_tasks": len(tr.tasks) + len(ev.tasks),
        "smoke_kraft_err": round(kraft_err, 9),
    }


def render_markdown_report(report: dict[str, object], traces: Sequence[SampleTrace]) -> str:
    """Construit `outputs/spec_suite_report.md` avec scores + 1 BON / 1 MAUVAIS par banc."""
    lines: list[str] = [
        f"# Rapport `SpecSuite` (`{report['adapter']}`) — `MODEL_SPEC.md`",
        "",
        f"- **Durée** : `{report['elapsed_s']}s` | **Limite par banc** : `{report['limit']}`",
        "",
        "## 1. Scores par propriété (`eval_hidden`)",
        "",
    ]
    for sec in ("P3_P9", "P5_clarification", "P7_multimodal", "P10_active_discovery"):
        lines.append(f"### `{sec}`")
        lines.append("```json")
        lines.append(json.dumps(report[sec], indent=2, ensure_ascii=False))
        lines.append("```")
        lines.append("")

    lines.append("## 2. Échantillons réels (`1` BON + `1` MAUVAIS par banc)")
    lines.append("")
    for tr in traces:
        lines.append(f"### `{tr.bench}` — **{tr.kind}** (`{tr.sample_id}`)")
        lines.append(f"- **Entrée** : `{tr.prompt_or_input}`")
        lines.append(f"- **Attendu** : `{tr.expected}`")
        lines.append(f"- **Sortie brute** : `{tr.raw_output}`")
        lines.append("")
    return "\n".join(lines)


def run_spec_suite(
    adapter: SpecModelAdapter,
    ev_split: SpecSuiteSplit,
    limit: int,
    json_out: Path,
    md_out: Path,
) -> dict[str, object]:
    """Exécute les 4 volets sur `ev_split` et écrit JSON + Markdown."""
    t0 = time.perf_counter()
    p3_p9, tr_p3 = evaluate_p3_p9(adapter, ev_split, limit=limit)
    p5, tr_p5 = evaluate_p5_clarification(adapter, ev_split, limit=limit)
    p7, tr_p7 = evaluate_p7_multimodal(adapter, ev_split, limit=limit)
    p10, tr_p10 = evaluate_p10_active_discovery(adapter, ev_split, limit=limit)
    all_traces = [*tr_p3, *tr_p5, *tr_p7, *tr_p10]

    report: dict[str, object] = {
        "adapter": adapter.name,
        "split": ev_split.split,
        "limit": limit,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "P3_P9": p3_p9,
        "P5_clarification": p5,
        "P7_multimodal": p7,
        "P10_active_discovery": p10,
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
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(render_markdown_report(report, all_traces), encoding="utf-8")
    return report


def _load_uclm_adapter(ckpt_path: Path, train_split: SpecSuiteSplit) -> UCLMSpecAdapter:
    """Charge un checkpoint `UCLMC193Model` (`weights_only=True`) dans `UCLMSpecAdapter`."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = payload["model_config"] if isinstance(payload, dict) and "model_config" in payload else {}
    s_w = int(cfg.get("s_width", 512))
    n_l = int(cfg.get("n_enc_layers", 6))
    mdl = UCLMC193Model(
        s_width=s_w,
        n_enc_layers=n_l,
        py5_memory=None,
        use_living_mem=True,
        use_py5=False,
        mtp_k=int(cfg.get("mtp_k", 4)),
    )
    state = (
        payload["model_state"]
        if isinstance(payload, dict) and "model_state" in payload
        else payload
    )
    mdl.load_state_dict(state, strict=False)
    return UCLMSpecAdapter(mdl, train_split, name=f"UCLMC193_S{s_w}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Harnais unifié SpecSuite (MODEL_SPEC.md).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--n0-only", action="store_true", help="Vérifie uniquement N0 bloquant.")
    parser.add_argument(
        "--adapter", choices=("smoke", "uclm"), default="smoke", help="Adaptateur à évaluer."
    )
    parser.add_argument(
        "--ckpt", type=Path, default=None, help="Checkpoint UCLM si `--adapter uclm`."
    )
    parser.add_argument("--limit", type=int, default=60, help="Max exemples par sous-banc.")
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args()

    n0 = run_n0_checks(args.data_dir)
    print(json.dumps(n0, indent=2, ensure_ascii=False), flush=True)
    if args.n0_only:
        return

    tr_split = load_spec_suite_split(args.data_dir, "train")
    ev_split = load_spec_suite_split(args.data_dir, "eval_hidden")
    if args.adapter == "uclm":
        assert args.ckpt is not None and args.ckpt.exists(), "Checkpoint `--ckpt` requis."
        adapter: SpecModelAdapter = _load_uclm_adapter(args.ckpt, tr_split)
    else:
        adapter = SmokeHeuristicAdapter(tr_split)

    report = run_spec_suite(
        adapter, ev_split, limit=args.limit, json_out=args.json_out, md_out=args.md_out
    )
    print(
        json.dumps(
            {
                "adapter": report["adapter"],
                "elapsed_s": report["elapsed_s"],
                "P3_P9": report["P3_P9"],
                "P5_clarification": report["P5_clarification"],
                "P7_multimodal": report["P7_multimodal"],
                "P10_active_discovery": report["P10_active_discovery"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
