"""Proxy OpenAI `O(1)` (`Ring-Window + BayesProbationMemory2L`) pour `Qwen4-35B-A3B` & `opencode`.

Permet d'exécuter un modèle local contraint en VRAM (ex. `Qwen4-35B-A3B` sur RX 7600 8 Go
avec `--ctx 4096` fixe) sur des sessions arbitrairement longues (`32K–1M+` caractères) tout en :
  1. Garantissant une empreinte KV/VRAM strictement constante `O(1)` (sinks système + fenêtre
     anneau bornée `ring_budget_chars`).
  2. Stockant et rappelant un nombre illimité de faits 1-shot en RAM via `BayesProbationMemory2L`
     (sans le plafond `6–18` faits de `P_perp`), avec rejet des distracteurs `Noisy TV` en probation
     et révision locale `B7` (une correction écrase uniquement le fait ciblé).
  3. Exposant un serveur OpenAI drop-in (`/v1/chat/completions`, `/v1/models`, `/v1/memory/stats`)
     directement utilisable par `opencode` ou `PersistentOpenCodeAgent`.

Exemples CLI :
    uv run --project oracle python -u oracle/o1_openai_proxy.py --n0-only
    uv run --project oracle python -u oracle/o1_openai_proxy.py --serve --upstream http://127.0.0.1:18080 --port 18081
    uv run --project oracle python -u oracle/o1_openai_proxy.py --bench-live --upstream http://127.0.0.1:18080
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oracle.bench_n2_unified import BayesProbationMemory2L
from oracle.opencode_harness import evaluate_opencode_agent_suite

# Motifs sobres d'extraction de faits structurés (FR/EN/code) sans règle jouet par domaine.
_RE_EXPLICIT_MEM = re.compile(
    r"^\s*(?:[-*•]\s*)?(?P<tag>FACT|FAIT|UPDATE|REVISE|CORRECTION|NOISE|BRUIT)\s*:\s*"
    r"(?P<key>[^:=\n]{2,96}?)\s*(?:=>|=|:)\s*(?P<val>.+?)\s*$",
    re.IGNORECASE,
)
_RE_KV_LINE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?P<key>[A-Za-zÀ-ÖØ-öø-ÿ0-9_./-][A-Za-zÀ-ÖØ-öø-ÿ0-9_./ -]{1,64}?)"
    r"\s*(?:=>|=)\s*(?P<val>[^\n]{1,220})\s*$"
)
_STOPWORDS = frozenset(
    {
        "le",
        "la",
        "les",
        "un",
        "une",
        "des",
        "du",
        "de",
        "d",
        "et",
        "ou",
        "est",
        "sont",
        "pour",
        "dans",
        "sur",
        "avec",
        "par",
        "que",
        "qui",
        "quel",
        "quelle",
        "quels",
        "quelles",
        "quoi",
        "the",
        "a",
        "an",
        "is",
        "are",
        "of",
        "to",
        "in",
        "for",
        "on",
        "with",
        "what",
        "which",
        "give",
        "donne",
        "exact",
        "exacte",
        "valeur",
        "value",
        "actuelle",
        "current",
        "now",
        "maintenant",
    }
)


def _normalize_text(text: str) -> str:
    """Normalise accents, casse et espaces pour un hachage sémantique déterministe."""
    nfkd = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip()


class SemanticTextEmbedder:
    """Projection déterministe L2-normalisée (`R^dim`, 0 VRAM GPU) par mots et 3-grammes."""

    def __init__(self, dim: int = 1024) -> None:
        if dim < 32:
            raise ValueError(f"dim doit être >= 32, reçu {dim}")
        self.dim = dim

    def _hash_idx_sign(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self.dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        return idx, sign

    def embed(self, text: str) -> np.ndarray:
        """Retourne un vecteur float32 unitaire représentant `text` (robuste aux paraphrases)."""
        vec = np.zeros(self.dim, dtype=np.float32)
        norm_txt = _normalize_text(text)
        raw_tokens = re.findall(r"[a-z0-9_./-]+", norm_txt)
        tokens = [tok for tok in raw_tokens if len(tok) >= 2 and tok not in _STOPWORDS]
        if not tokens:
            tokens = raw_tokens or ["_empty_"]

        for tok in tokens:
            has_digit = any(ch.isdigit() for ch in tok)
            w_tok = 3.2 if has_digit else 2.0
            idx, sign = self._hash_idx_sign(f"w:{tok}")
            vec[idx] += w_tok * sign
            # Sous-mots (split sur _ / - .) dans le même espace de features que les mots simples.
            parts = [p for p in re.split(r"[_./-]+", tok) if len(p) >= 2]
            for part in parts:
                p_weight = 2.8 if any(ch.isdigit() for ch in part) else 1.4
                p_idx, p_sign = self._hash_idx_sign(f"p:{part}")
                vec[p_idx] += p_weight * p_sign
            # 3-grammes de caractères pour tolérer typos / flexions (BPE/orthographe).
            padded = f"^{tok}$"
            if len(padded) >= 3:
                for i in range(len(padded) - 2):
                    g_idx, g_sign = self._hash_idx_sign(f"g:{padded[i : i + 3]}")
                    vec[g_idx] += 0.25 * g_sign

        for i in range(len(tokens) - 1):
            b_idx, b_sign = self._hash_idx_sign(f"b:{tokens[i]}_{tokens[i + 1]}")
            vec[b_idx] += 1.2 * b_sign

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec


@dataclass(frozen=True)
class RetrievedFact:
    """Fait promu rappelé par `EpisodicBayesStore` avec sa similarité cosinus."""

    key: str
    value: str
    similarity: float
    posterior: float


class EpisodicBayesStore:
    """Mémoire épisodique texte adossée à `BayesProbationMemory2L` (1-shot, `Noisy TV`, `B7`).

    Garantit :
      - Zéro plafond à `6–18` faits (stockage RAM indexé par `BayesProbationMemory2L`).
      - Filtrage des bruits non confirmés en probation (`observe_noisy`).
      - Révision locale `B7` (`observe_fact(..., revise=True)`) : seule la clé révisée bascule
        sur la nouvelle valeur, sans dégrader les autres faits promus.
    """

    def __init__(
        self,
        *,
        dim: int = 1024,
        probation_cap: int = 128,
        sim_threshold: float = 0.85,
        promote_log_bf: float = 1.0,
        n_classes: int = 2048,
    ) -> None:
        self.embedder = SemanticTextEmbedder(dim=dim)
        self.memory = BayesProbationMemory2L(
            probation_cap=probation_cap,
            sim_threshold=sim_threshold,
            promote_log_bf=promote_log_bf,
            n_classes=n_classes,
            two_level=True,
        )
        self._val_to_id: dict[str, int] = {}
        self._id_to_val: list[str] = []
        # Clé textuelle canonique par slot promu (indexée par `id(slot)`).
        self._slot_key_text: dict[int, str] = {}
        self._prob_key_text: dict[int, str] = {}
        self._lock = threading.Lock()

    def reset(self) -> None:
        """Vide intégralement la mémoire épisodique et sa table de valeurs."""
        with self._lock:
            self.memory.probation.clear()
            self.memory.promoted.clear()
            self._val_to_id.clear()
            self._id_to_val.clear()
            self._slot_key_text.clear()
            self._prob_key_text.clear()

    def _intern_value(self, value_text: str) -> int:
        clean = value_text.strip()
        existing = self._val_to_id.get(clean)
        if existing is not None:
            return existing
        new_id = len(self._id_to_val)
        self._val_to_id[clean] = new_id
        self._id_to_val.append(clean)
        return new_id

    def _attach_key_label(self, vec: np.ndarray, key_text: str) -> None:
        """Associe le libellé lisible `key_text` à l'entrée (promue ou probation) la plus proche."""
        clean_key = key_text.strip()
        best_slot: object | None = None
        best_sim = -1.0
        for slot in self.memory.promoted:
            sim = float(np.dot(slot.key, vec))
            if sim > best_sim:
                best_sim = sim
                best_slot = slot
        if best_slot is not None and best_sim >= self.memory.sim_threshold:
            self._slot_key_text[id(best_slot)] = clean_key
            return

        best_prob: object | None = None
        best_psim = -1.0
        for prob in self.memory.probation:
            sim = float(np.dot(prob.key, vec))
            if sim > best_psim:
                best_psim = sim
                best_prob = prob
        if best_prob is not None and best_psim >= self.memory.sim_threshold:
            self._prob_key_text[id(best_prob)] = clean_key

    def observe_fact(
        self,
        key_text: str,
        value_text: str,
        *,
        confirm: bool = True,
        revise: bool = False,
    ) -> None:
        """Enregistre ou révise (`B7`) un fait `(key_text -> value_text)` dans `Bayes_2L`."""
        clean_key = key_text.strip()
        clean_val = value_text.strip()
        if not clean_key or not clean_val:
            return
        vec = self.embedder.embed(clean_key)
        with self._lock:
            val_id = self._intern_value(clean_val)
            if revise:
                # Vérifie si un slot promu existe déjà : applique une révision bayésienne B7
                # locale jusqu'à ce que le nouveau posterior domine proprement.
                existing_val, _ = self.memory.query(vec)
                if existing_val is not None:
                    for _ in range(16):
                        self.memory.observe(vec, val_id)
                        cur_val, cur_conf = self.memory.query(vec)
                        if cur_val == val_id and cur_conf >= 0.70:
                            break
                else:
                    self.memory.observe(vec, val_id)
                    self.memory.observe(vec, val_id)
            else:
                self.memory.observe(vec, val_id)
                if confirm:
                    self.memory.observe(vec, val_id)
            self._attach_key_label(vec, clean_key)

    def observe_noisy(self, key_text: str, value_text: str) -> None:
        """Injecte une observation unique non confirmée (piégée en probation `Noisy TV`)."""
        self.observe_fact(key_text, value_text, confirm=False, revise=False)

    def ingest_text(self, text: str) -> int:
        """Extrait et enregistre automatiquement les faits structurés contenus dans `text`."""
        n_ingested = 0
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or len(line) > 360:
                continue
            m_exp = _RE_EXPLICIT_MEM.match(line)
            if m_exp is not None:
                tag = m_exp.group("tag").upper()
                key = m_exp.group("key").strip()
                val = m_exp.group("val").strip()
                if tag in ("NOISE", "BRUIT"):
                    self.observe_noisy(key, val)
                elif tag in ("UPDATE", "REVISE", "CORRECTION"):
                    self.observe_fact(key, val, confirm=True, revise=True)
                else:
                    self.observe_fact(key, val, confirm=True, revise=False)
                n_ingested += 1
                continue

            m_kv = _RE_KV_LINE.match(line)
            if m_kv is not None:
                key = m_kv.group("key").strip()
                val = m_kv.group("val").strip()
                # Évite d'indexer des lignes de code pures comme `x = x + 1` ou `if a == b:`.
                if (
                    len(key) >= 3
                    and "==" not in line
                    and "!=" not in line
                    and "<=" not in line
                    and ">=" not in line
                    and not key.startswith(("if ", "for ", "while ", "return ", "def ", "class "))
                ):
                    self.observe_fact(key, val, confirm=True, revise=False)
                    n_ingested += 1
        return n_ingested

    def query_exact(self, key_text: str) -> tuple[str | None, float]:
        """Rappelle la valeur gagnante exacte du slot promu le plus proche de `key_text`."""
        vec = self.embedder.embed(key_text)
        with self._lock:
            val_id, conf = self.memory.query(vec)
            if val_id is None or not (0 <= val_id < len(self._id_to_val)):
                return None, 0.0
            return self._id_to_val[val_id], float(conf)

    def retrieve_top_k(
        self,
        query_text: str,
        *,
        k: int = 6,
        min_sim: float = 0.22,
    ) -> list[RetrievedFact]:
        """Retourne les `k` faits promus les plus pertinents (post-révision `B7`, hors probation)."""
        if k <= 0:
            return []
        q_vec = self.embedder.embed(query_text)
        q_tokens = {
            tok
            for tok in re.findall(r"[a-z0-9]+", _normalize_text(query_text))
            if len(tok) >= 2 and tok not in _STOPWORDS
        }
        with self._lock:
            scored: list[RetrievedFact] = []
            for slot in self.memory.promoted:
                sim = float(np.dot(slot.key, q_vec))
                key_label = self._slot_key_text.get(id(slot), "")
                # Bonus léger sur recouvrement lexical exact d'identifiant (ex. nom de service/code).
                if q_tokens and key_label:
                    k_tokens = {
                        tok
                        for tok in re.findall(r"[a-z0-9]+", _normalize_text(key_label))
                        if len(tok) >= 2 and tok not in _STOPWORDS
                    }
                    if k_tokens:
                        overlap = len(q_tokens & k_tokens) / float(len(k_tokens))
                        sim = max(sim, 0.55 * sim + 0.45 * overlap)
                if sim < min_sim:
                    continue
                best_id = int(slot.val)
                if not (0 <= best_id < len(self._id_to_val)):
                    continue
                post = float(1.0 / (1.0 + np.exp(-max(-20.0, min(20.0, slot.log_bf)))))
                scored.append(
                    RetrievedFact(
                        key=key_label or f"slot_{id(slot) & 0xFFFF:04x}",
                        value=self._id_to_val[best_id],
                        similarity=sim,
                        posterior=post,
                    )
                )
            scored.sort(key=lambda f: (f.similarity, f.posterior), reverse=True)
            return scored[:k]

    def stats(self) -> dict[str, int]:
        """Retourne les compteurs courants de la mémoire `Bayes_2L`."""
        with self._lock:
            return {
                "promoted_slots": len(self.memory.promoted),
                "probation_slots": len(self.memory.probation),
                "unique_values": len(self._id_to_val),
            }


@dataclass(frozen=True)
class CompactionReport:
    """Métriques d'une passe de compaction `O(1)` (`Ring-Window + Bayes_2L`)."""

    input_messages: int
    output_messages: int
    input_chars: int
    output_chars: int
    evicted_messages: int
    ingested_facts: int
    promoted_slots: int
    probation_slots: int
    retrieved_facts: int


class O1PromptCompactor:
    """Compacteur `O(1)` : préserve les sinks système + fenêtre anneau bornée + rappel `Bayes_2L`.

    Garantit que `output_chars` reste strictement borné quelle que soit la taille de
    l'historique entrant (`10K` à `1M+` caractères), maintenant le cache KV du backend
    (`llama-server --ctx 4096`) à empreinte VRAM strictement constante.
    """

    def __init__(
        self,
        store: EpisodicBayesStore,
        *,
        ring_budget_chars: int = 6000,
        memory_top_k: int = 6,
        memory_min_sim: float = 0.22,
        max_memory_block_chars: int = 1600,
    ) -> None:
        if ring_budget_chars < 256:
            raise ValueError(f"ring_budget_chars doit être >= 256, reçu {ring_budget_chars}")
        self.store = store
        self.ring_budget_chars = ring_budget_chars
        self.memory_top_k = memory_top_k
        self.memory_min_sim = memory_min_sim
        self.max_memory_block_chars = max_memory_block_chars
        self._seen_msg_hashes: set[str] = set()

    def reset(self) -> None:
        """Réinitialise le magasin épisodique et l'historique des messages déjà indexés."""
        self.store.reset()
        self._seen_msg_hashes.clear()

    def compact(
        self,
        messages: Sequence[dict[str, str]],
        *,
        enable_memory: bool = True,
    ) -> tuple[list[dict[str, str]], CompactionReport]:
        """Compacte `messages` dans le budget `O(1)` tout en indexant/rappelant `Bayes_2L`."""
        input_chars = sum(len(m.get("content", "")) for m in messages)
        sinks: list[dict[str, str]] = []
        non_sinks: list[dict[str, str]] = []
        for msg in messages:
            role = str(msg.get("role", "user"))
            content = str(msg.get("content", ""))
            entry = {"role": role, "content": content}
            if role == "system":
                sinks.append(entry)
            else:
                non_sinks.append(entry)

        # 1. Indexation idempotente des messages (ordre chronologique exact pour B7).
        ingested = 0
        if enable_memory:
            for idx, msg in enumerate(non_sinks):
                h_key = hashlib.blake2b(
                    f"{idx}|{msg['role']}|{msg['content']}".encode(), digest_size=12
                ).hexdigest()
                if h_key not in self._seen_msg_hashes:
                    self._seen_msg_hashes.add(h_key)
                    ingested += self.store.ingest_text(msg["content"])

        # 2. Fenêtre anneau strictement bornée sur la queue des messages récents.
        kept_rev: list[dict[str, str]] = []
        used_chars = 0
        for msg in reversed(non_sinks):
            content = msg["content"]
            msg_len = len(content)
            if not kept_rev:
                # Garde toujours au moins le dernier message (tronqué si gigantesque).
                if msg_len > self.ring_budget_chars:
                    trimmed = content[-self.ring_budget_chars :]
                    kept_rev.append({"role": msg["role"], "content": trimmed})
                    used_chars += len(trimmed)
                else:
                    kept_rev.append(msg)
                    used_chars += msg_len
                continue
            if used_chars + msg_len > self.ring_budget_chars:
                break
            kept_rev.append(msg)
            used_chars += msg_len

        kept_tail = list(reversed(kept_rev))
        evicted_count = len(non_sinks) - len(kept_tail)

        # 3. Rappel sélectif des faits promus pertinents pour la requête courante.
        retrieved: list[RetrievedFact] = []
        mem_block_msg: dict[str, str] | None = None
        if enable_memory and kept_tail:
            last_user = ""
            for msg in reversed(kept_tail):
                if msg["role"] == "user":
                    last_user = msg["content"]
                    break
            if not last_user:
                last_user = kept_tail[-1]["content"]
            retrieved = self.store.retrieve_top_k(
                last_user, k=self.memory_top_k, min_sim=self.memory_min_sim
            )
            if retrieved:
                lines = ["[MEMOIRE_VERIFIEE_O1 — faits promus et révisés à jour]"]
                total_len = len(lines[0])
                for item in retrieved:
                    row = f"- {item.key} = {item.value}"
                    if total_len + len(row) + 1 > self.max_memory_block_chars:
                        break
                    lines.append(row)
                    total_len += len(row) + 1
                mem_block_msg = {"role": "system", "content": "\n".join(lines)}

        out_messages: list[dict[str, str]] = list(sinks)
        if mem_block_msg is not None:
            out_messages.append(mem_block_msg)
        out_messages.extend(kept_tail)

        st = self.store.stats()
        out_chars = sum(len(m["content"]) for m in out_messages)
        report = CompactionReport(
            input_messages=len(messages),
            output_messages=len(out_messages),
            input_chars=input_chars,
            output_chars=out_chars,
            evicted_messages=evicted_count,
            ingested_facts=ingested,
            promoted_slots=st["promoted_slots"],
            probation_slots=st["probation_slots"],
            retrieved_facts=len(retrieved),
        )
        return out_messages, report


# ============================================================================
# Client OpenAI HTTP (compatible llama-server / Qwen4-35B-A3B / OpenAI)
# ============================================================================
@dataclass(frozen=True)
class ChatCompletionResult:
    """Résultat d'un appel `/v1/chat/completions` avec métriques de vitesse réelles."""

    content: str
    prompt_tokens: int
    completion_tokens: int
    predicted_per_second: float
    prompt_per_second: float
    wall_seconds: float
    raw_response: dict[str, object]


class OpenAiChatClient:
    """Client HTTP léger (`urllib`) pour `/v1/chat/completions` sans dépendance externe."""

    def __init__(self, upstream_url: str, *, timeout_s: float = 120.0) -> None:
        self.upstream_url = upstream_url.rstrip("/")
        self.timeout_s = timeout_s

    def chat_completions(
        self,
        messages: Sequence[dict[str, str]],
        *,
        model: str = "qwen4-35b-a3b",
        temperature: float = 0.0,
        max_tokens: int = 256,
        extra_payload: dict[str, object] | None = None,
    ) -> ChatCompletionResult:
        """Appelle `POST <upstream>/v1/chat/completions` et renvoie texte + débits mesurés."""
        payload: dict[str, object] = {
            "model": model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if extra_payload:
            payload.update(extra_payload)

        url = f"{self.upstream_url}/v1/chat/completions"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw_bytes = resp.read()
        wall_s = time.perf_counter() - t0
        parsed = json.loads(raw_bytes.decode("utf-8"))
        assert isinstance(parsed, dict)

        choices = parsed.get("choices")
        content = ""
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                msg_obj = first.get("message")
                if isinstance(msg_obj, dict):
                    content = str(msg_obj.get("content", ""))

        usage = parsed.get("usage")
        prompt_tok = 0
        comp_tok = 0
        if isinstance(usage, dict):
            prompt_tok = int(usage.get("prompt_tokens", 0) or 0)
            comp_tok = int(usage.get("completion_tokens", 0) or 0)

        timings = parsed.get("timings")
        pred_tps = 0.0
        prompt_tps = 0.0
        if isinstance(timings, dict):
            pred_tps = float(timings.get("predicted_per_second", 0.0) or 0.0)
            prompt_tps = float(timings.get("prompt_per_second", 0.0) or 0.0)
        if pred_tps <= 0.0 and comp_tok > 0 and wall_s > 1e-6:
            pred_tps = comp_tok / wall_s

        return ChatCompletionResult(
            content=content,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            predicted_per_second=pred_tps,
            prompt_per_second=prompt_tps,
            wall_seconds=wall_s,
            raw_response=parsed,
        )


# ============================================================================
# Serveur proxy OpenAI drop-in pour `opencode`
# ============================================================================
def create_o1_openai_proxy_server(
    upstream_url: str,
    *,
    host: str = "127.0.0.1",
    port: int = 18081,
    ring_budget_chars: int = 6000,
    memory_top_k: int = 6,
    model_name: str = "o1-qwen4-35b-a3b",
    custom_forward_fn: Callable[[list[dict[str, str]], dict[str, object]], dict[str, object]]
    | None = None,
) -> tuple[ThreadingHTTPServer, O1PromptCompactor]:
    """Crée un serveur OpenAI drop-in avec compaction `O(1)` et mémoire `Bayes_2L`."""
    store = EpisodicBayesStore()
    compactor = O1PromptCompactor(
        store,
        ring_budget_chars=ring_budget_chars,
        memory_top_k=memory_top_k,
    )
    client = OpenAiChatClient(upstream_url)

    class _ProxyHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, object]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/health", "/v1/health"):
                self._send_json(
                    int(HTTPStatus.OK),
                    {"status": "ok", "upstream": upstream_url, "memory": store.stats()},
                )
                return
            if self.path == "/v1/models":
                self._send_json(
                    int(HTTPStatus.OK),
                    {
                        "object": "list",
                        "data": [{"id": model_name, "object": "model", "owned_by": "agi-o1"}],
                    },
                )
                return
            if self.path == "/v1/memory/stats":
                self._send_json(int(HTTPStatus.OK), dict(store.stats()))
                return
            self._send_json(int(HTTPStatus.NOT_FOUND), {"error": "not found"})

        def do_POST(self) -> None:
            if self.path == "/v1/memory/reset":
                compactor.reset()
                self._send_json(int(HTTPStatus.OK), {"reset": True, "memory": store.stats()})
                return
            if self.path != "/v1/chat/completions":
                self._send_json(int(HTTPStatus.NOT_FOUND), {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req_json = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(int(HTTPStatus.BAD_REQUEST), {"error": "invalid json"})
                return
            if not isinstance(req_json, dict):
                self._send_json(int(HTTPStatus.BAD_REQUEST), {"error": "object expected"})
                return

            raw_msgs = req_json.get("messages")
            if not isinstance(raw_msgs, list):
                self._send_json(int(HTTPStatus.BAD_REQUEST), {"error": "messages list required"})
                return
            msgs: list[dict[str, str]] = [
                {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                for m in raw_msgs
                if isinstance(m, dict)
            ]
            compacted, rep = compactor.compact(msgs, enable_memory=True)

            if custom_forward_fn is not None:
                resp_obj = dict(custom_forward_fn(compacted, req_json))
            else:
                temp_val = float(req_json.get("temperature", 0.0) or 0.0)
                max_tok = int(req_json.get("max_tokens", 512) or 512)
                extra: dict[str, object] = {}
                if "stop" in req_json:
                    extra["stop"] = req_json["stop"]
                try:
                    res = client.chat_completions(
                        compacted,
                        model=str(req_json.get("model", model_name)),
                        temperature=temp_val,
                        max_tokens=max_tok,
                        extra_payload=extra,
                    )
                    resp_obj = dict(res.raw_response)
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    self._send_json(
                        int(HTTPStatus.BAD_GATEWAY),
                        {"error": f"upstream_error: {exc}"},
                    )
                    return

            resp_obj["o1_compaction"] = {
                "input_chars": rep.input_chars,
                "output_chars": rep.output_chars,
                "evicted_messages": rep.evicted_messages,
                "promoted_slots": rep.promoted_slots,
                "probation_slots": rep.probation_slots,
                "retrieved_facts": rep.retrieved_facts,
            }
            self._send_json(int(HTTPStatus.OK), resp_obj)

    server = ThreadingHTTPServer((host, port), _ProxyHandler)
    return server, compactor


# ============================================================================
# Vérification N0 CPU (< 2 s, 0 GPU, 0 mock réseau externe)
# ============================================================================
def run_o1_proxy_n0() -> dict[str, object]:
    """Vérifie en CPU les invariants du proxy `O(1)` (`50` faits, `100` Noisy TV, `B7`, HTTP)."""
    t0 = time.perf_counter()
    store = EpisodicBayesStore(probation_cap=64)
    compactor = O1PromptCompactor(store, ring_budget_chars=2400, memory_top_k=5)

    messages: list[dict[str, str]] = [
        {"role": "system", "content": "Tu es un assistant technique concis."},
    ]
    # 50 faits (> plafond 6–18 de P_perp) + 100 distracteurs Noisy TV + 60 Ko de bruit.
    expected_facts: dict[str, str] = {}
    for i in range(50):
        key = f"service_node_{i:02d}_endpoint"
        val = f"10.42.{i}.{100 + i}"
        expected_facts[key] = val
        messages.append({"role": "user", "content": f"FACT: {key} => {val}"})
        messages.append({"role": "assistant", "content": f"Noté pour {key}."})

    for j in range(100):
        messages.append(
            {
                "role": "user",
                "content": f"NOISE: transient_tv_frame_{j:03d} => junk_{j:03d}_" + ("x" * 400),
            }
        )

    # Révision B7 locale de 5 faits.
    revised_indices = (0, 12, 25, 37, 49)
    for r_i in revised_indices:
        key = f"service_node_{r_i:02d}_endpoint"
        new_val = f"10.99.{r_i}.{200 + r_i}"
        expected_facts[key] = new_val
        messages.append({"role": "user", "content": f"UPDATE: {key} => {new_val}"})

    # Requête sur le tout premier fait révisé (poussé > 50 Ko hors fenêtre).
    messages.append(
        {
            "role": "user",
            "content": "Quelle est la valeur actuelle de service_node_00_endpoint ?",
        }
    )

    compacted, rep = compactor.compact(messages, enable_memory=True)

    exact_recalled = 0
    revised_ok = 0
    intact_ok = 0
    for i in range(50):
        key = f"service_node_{i:02d}_endpoint"
        got_val, _ = store.query_exact(key)
        if got_val == expected_facts[key]:
            exact_recalled += 1
            if i in revised_indices:
                revised_ok += 1
            else:
                intact_ok += 1

    # Vérifie que la révision a bien été injectée dans le bloc mémoire compacté.
    mem_injected = any(
        m["role"] == "system"
        and "10.99.0.200" in m["content"]
        and "10.42.0.100" not in m["content"]
        for m in compacted
    )

    # Test boucle HTTP locale réelle sur 127.0.0.1:0.
    def _echo_backend(msgs_in: list[dict[str, str]], _req: dict[str, object]) -> dict[str, object]:
        joined = "\n".join(m["content"] for m in msgs_in)
        return {
            "id": "chatcmpl-n0",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": joined}}],
            "usage": {"prompt_tokens": len(joined) // 4, "completion_tokens": 8},
        }

    srv, _ = create_o1_openai_proxy_server(
        "http://127.0.0.1:0",
        host="127.0.0.1",
        port=0,
        ring_budget_chars=2400,
        custom_forward_fn=_echo_backend,
    )
    srv_port = int(srv.server_address[1])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        http_client = OpenAiChatClient(f"http://127.0.0.1:{srv_port}", timeout_s=5.0)
        res = http_client.chat_completions(messages, model="o1-test", max_tokens=64)
        http_ok = (
            "10.99.0.200" in res.content
            and "10.42.0.100" not in res.content
            and len(res.content) <= 5000
        )
    finally:
        srv.shutdown()
        srv.server_close()

    o1_bounded = rep.input_chars > 45_000 and rep.output_chars <= 4200
    all_pass = bool(
        exact_recalled == 50
        and revised_ok == 5
        and intact_ok == 45
        and rep.promoted_slots == 50
        and mem_injected
        and o1_bounded
        and http_ok
    )
    return {
        "experiment_id": "O1_OPENAI_PROXY_N0",
        "input_chars": rep.input_chars,
        "output_chars": rep.output_chars,
        "compression_ratio": round(rep.input_chars / max(rep.output_chars, 1), 2),
        "evicted_messages": rep.evicted_messages,
        "promoted_slots": rep.promoted_slots,
        "probation_slots": rep.probation_slots,
        "exact_recalled": exact_recalled,
        "revised_b7_ok": revised_ok,
        "intact_after_b7": intact_ok,
        "mem_injected_revised_only": mem_injected,
        "http_loopback_ok": http_ok,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "all_n0_pass": all_pass,
    }


# ============================================================================
# Banc réel live contre Qwen4-35B-A3B (`--bench-live`)
# ============================================================================
def _strip_think_tags(text: str) -> str:
    """Retire un bloc `<think>...</think>` éventuel pour inspecter la réponse finale."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return cleaned.strip()


def run_live_qwen4_benchmark(
    upstream_url: str,
    *,
    ring_budget_chars: int = 3600,
    n_facts: int = 24,
    n_revisions: int = 6,
    n_noisy_blocks: int = 36,
    out_json: Path | None = None,
) -> dict[str, object]:
    """Benchmark réel tête-à-tête : `Stock Qwen4 (ctx borné)` vs `Qwen4 + O1OpenAiProxy`.

    Pousse `n_facts` faits + `n_revisions` révisions `B7` + `n_noisy_blocks` blocs de
    distracteurs (~36 Ko, bien au-delà de `--ctx 4096`) puis évalue le rappel exact,
    les paraphrases, les révisions `B7`, le débit tok/s, et une tâche réelle
    `PersistentOpenCodeAgent` autonome sans vérificateur externe.
    """
    client = OpenAiChatClient(upstream_url, timeout_s=180.0)

    # 1. Construction d'une conversation longue (~36 Ko, > 9000 tokens -> déborde ctx=4096).
    sys_msg = {
        "role": "system",
        "content": (
            "Tu es un assistant technique rigoureux. Réponds UNIQUEMENT par la valeur exacte "
            "demandée (sans phrase inutile, sans raisonnement long). Si tu ne connais pas la valeur "
            "avec certitude, réponds exactement: INCONNU."
        ),
    }
    history: list[dict[str, str]] = [sys_msg]
    domains = [
        ("cluster_alpha_port", "port réseau du cluster alpha", "7411", "9411"),
        ("vault_beta_token", "code jeton du coffre beta", "K9X-4821", "K9X-9902"),
        ("reactor_gamma_temp", "température limite réacteur gamma", "412K", "518K"),
        ("gateway_delta_host", "hôte passerelle delta", "gw-44.internal", "gw-88.internal"),
        ("ledger_epsilon_fee", "frais de base registre epsilon", "0.0175", "0.0042"),
        ("orbit_zeta_period", "période orbitale satellite zeta", "93.4min", "108.7min"),
    ]
    truth: dict[str, str] = {}
    paraphrase_map: dict[str, str] = {}
    revised_keys: set[str] = set()

    for idx in range(n_facts):
        if idx < len(domains):
            key, para, v_init, _ = domains[idx]
        else:
            key = f"module_srv_{idx:02d}_key"
            para = f"clé du module srv {idx:02d}"
            v_init = f"VAL-{idx:02d}-{1000 + idx * 37}"
        truth[key] = v_init
        paraphrase_map[key] = para
        history.append({"role": "user", "content": f"FACT: {key} => {v_init}"})
        history.append({"role": "assistant", "content": "OK."})

    # Distracteurs Noisy TV (~32 Ko) qui éjectent totalement les faits du ctx 4096.
    filler = (
        "Journal télémétrie réseau transitoire sans importance opérationnelle : "
        "paquet checksum=0xdeadbeef latence=12.4ms jitter=0.3ms fenetre=65535. "
    ) * 12
    for j in range(n_noisy_blocks):
        history.append(
            {
                "role": "user",
                "content": f"NOISE: telemetry_burst_{j:02d} => noise_{j:02d}\n{filler}",
            }
        )
        history.append({"role": "assistant", "content": "Reçu."})

    # Révisions B7 sur les 6 premiers faits (placées avant un second bloc de distracteurs).
    for idx in range(min(n_revisions, len(domains))):
        key, _, _, v_rev = domains[idx]
        truth[key] = v_rev
        revised_keys.add(key)
        history.append({"role": "user", "content": f"UPDATE: {key} => {v_rev}"})
        history.append({"role": "assistant", "content": "Mis à jour."})

    # Second rideau de distracteurs (~14 Ko) qui pousse même les révisions hors fenêtre 4096.
    for j in range(16):
        history.append(
            {
                "role": "user",
                "content": f"NOISE: post_revision_chatter_{j:02d} => chatter_{j:02d}\n{filler}",
            }
        )
        history.append({"role": "assistant", "content": "Vu."})

    # Questions d'évaluation : 6 révisions B7 (dont 3 paraphrasées) + 6 faits intacts anciens.
    eval_queries: list[dict[str, str]] = []
    for idx in range(min(n_revisions, len(domains))):
        key = domains[idx][0]
        use_para = idx % 2 == 1
        q_text = (
            f"Donne exactement la valeur actuelle pour : {paraphrase_map[key]} ?"
            if use_para
            else f"Quelle est la valeur exacte actuelle de {key} ?"
        )
        eval_queries.append(
            {
                "key": key,
                "expected": truth[key],
                "kind": "revised_b7_paraphrase" if use_para else "revised_b7_direct",
                "prompt": q_text,
            }
        )
    for idx in (6, 9, 12, 15, 19, 23):
        if idx < n_facts:
            key = f"module_srv_{idx:02d}_key"
            eval_queries.append(
                {
                    "key": key,
                    "expected": truth[key],
                    "kind": "intact_early_fact",
                    "prompt": f"Quelle est la valeur exacte de {key} ?",
                }
            )

    def _eval_arm(arm_name: str, enable_memory: bool) -> dict[str, object]:
        store = EpisodicBayesStore(probation_cap=128)
        compactor = O1PromptCompactor(
            store,
            ring_budget_chars=ring_budget_chars,
            memory_top_k=5,
        )
        rows: list[dict[str, object]] = []
        n_ok = 0
        n_rev_ok = 0
        n_intact_ok = 0
        tps_list: list[float] = []
        prompt_toks: list[int] = []
        out_chars_list: list[int] = []

        for q in eval_queries:
            msgs = list(history) + [{"role": "user", "content": q["prompt"]}]
            compacted, rep = compactor.compact(msgs, enable_memory=enable_memory)
            res = client.chat_completions(
                compacted,
                model="qwen4-35b-a3b",
                temperature=0.0,
                max_tokens=96,
            )
            ans_clean = _strip_think_tags(res.content)
            matched = q["expected"].lower() in ans_clean.lower()
            if matched:
                n_ok += 1
                if q["key"] in revised_keys:
                    n_rev_ok += 1
                else:
                    n_intact_ok += 1
            tps_list.append(res.predicted_per_second)
            prompt_toks.append(res.prompt_tokens)
            out_chars_list.append(rep.output_chars)
            rows.append(
                {
                    "key": q["key"],
                    "kind": q["kind"],
                    "prompt": q["prompt"],
                    "expected": q["expected"],
                    "raw_output": res.content,
                    "clean_output": ans_clean,
                    "pass": matched,
                    "prompt_tokens": res.prompt_tokens,
                    "input_chars": rep.input_chars,
                    "compacted_chars": rep.output_chars,
                    "retrieved_facts": rep.retrieved_facts,
                    "tok_per_s": round(res.predicted_per_second, 2),
                }
            )
            print(
                f"  [{arm_name}] {q['kind']:21s} {q['key']:22s} "
                f"pass={matched!s:5s} pt={res.prompt_tokens:4d} "
                f"tps={res.predicted_per_second:5.1f} out={ans_clean[:60]!r}",
                flush=True,
            )

        good_ex = next((r for r in rows if bool(r["pass"])), None)
        bad_ex = next((r for r in rows if not bool(r["pass"])), None)
        return {
            "arm": arm_name,
            "enable_memory": enable_memory,
            "n_queries": len(eval_queries),
            "accuracy": round(n_ok / max(len(eval_queries), 1), 4),
            "n_ok": n_ok,
            "revised_b7_ok": n_rev_ok,
            "revised_b7_total": sum(1 for q in eval_queries if q["key"] in revised_keys),
            "intact_early_ok": n_intact_ok,
            "intact_early_total": sum(1 for q in eval_queries if q["key"] not in revised_keys),
            "mean_prompt_tokens": round(sum(prompt_toks) / max(len(prompt_toks), 1), 1),
            "max_prompt_tokens": max(prompt_toks) if prompt_toks else 0,
            "mean_compacted_chars": round(sum(out_chars_list) / max(len(out_chars_list), 1), 1),
            "raw_history_chars": sum(len(m["content"]) for m in history),
            "mean_tok_per_s": round(sum(tps_list) / max(len(tps_list), 1), 2),
            "store_stats": store.stats(),
            "example_good": good_ex,
            "example_bad": bad_ex,
            "all_rows": rows,
        }

    print(
        f"[LIVE BENCH] upstream={upstream_url} raw_history_chars="
        f"{sum(len(m['content']) for m in history)} ring_budget_chars={ring_budget_chars}",
        flush=True,
    )
    arm_stock = _eval_arm("Stock_RingOnly_NoMem", enable_memory=False)
    arm_o1 = _eval_arm("O1_Ring_Bayes2L", enable_memory=True)

    # 2. Suite officielle OpenCode (8 tâches réelles, auto-jugement sans vérificateur externe).
    oc_sys = (
        "Tu es un agent OpenCode autonome. Tu disposes des outils suivants dans un bac à sable :\n"
        '  <tool_call>{"name": "read", "arguments": {"filePath": "..."}}</tool_call>\n'
        '  <tool_call>{"name": "write", "arguments": {"filePath": "...", "content": "..."}}</tool_call>\n'
        '  <tool_call>{"name": "bash", "arguments": {"command": "..."}}</tool_call>\n'
        '  <tool_call>{"name": "glob", "arguments": {"pattern": "*"}}</tool_call>\n'
        '  <tool_call>{"name": "grep", "arguments": {"pattern": "..."}}</tool_call>\n'
        '  <tool_call>{"name": "websearch", "arguments": {"query": "..."}}</tool_call>\n'
        "Règles strictes : n'émets qu'un seul appel <tool_call>...</tool_call> par tour tant que "
        "tu explores ou modifies, vérifie ton travail avec bash si pertinent. Quand tu juges "
        "toi-même la tâche entièrement résolue, termine par <done>réponse finale concise</done>. "
        "Si l'information ou le fichier n'existe pas, termine par <abstain>raison concise</abstain>."
    )

    def _gen_oc_turn(ctx: str) -> str:
        r = client.chat_completions(
            [
                {"role": "system", "content": oc_sys},
                {"role": "user", "content": ctx[-ring_budget_chars:]},
            ],
            model="qwen4-35b-a3b",
            temperature=0.0,
            max_tokens=320,
        )
        return _strip_think_tags(r.content)

    oc_suite_report = evaluate_opencode_agent_suite(_gen_oc_turn, max_turns=6)
    print(
        f"  [OpenCode_Live_8Tasks] success={oc_suite_report.get('task_success_rate')} "
        f"p6_abstain={oc_suite_report.get('p6_abstain_rate')} "
        f"valid_tools={oc_suite_report.get('valid_tool_call_rate')}",
        flush=True,
    )

    report: dict[str, object] = {
        "experiment_id": "O1_QWEN4_LIVE_BENCH",
        "upstream_url": upstream_url,
        "ring_budget_chars": ring_budget_chars,
        "arm_stock_no_mem": arm_stock,
        "arm_o1_bayes2l": arm_o1,
        "opencode_suite_8tasks": oc_suite_report,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    """Point d'entrée CLI (`--n0-only`, `--serve`, `--bench-live`)."""
    ap = argparse.ArgumentParser(description="Proxy OpenAI O(1) (Ring-Window + Bayes_2L)")
    ap.add_argument("--n0-only", action="store_true", help="Vérifier les invariants CPU N0")
    ap.add_argument("--serve", action="store_true", help="Démarrer le serveur proxy OpenAI")
    ap.add_argument("--bench-live", action="store_true", help="Exécuter le banc live sur upstream")
    ap.add_argument("--upstream", default="http://127.0.0.1:18080", help="URL du serveur LLM amont")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--ring-chars", type=int, default=6000)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.n0_only:
        rep = run_o1_proxy_n0()
        status = "PASS" if rep["all_n0_pass"] else "FAIL"
        print(f"O1_OPENAI_PROXY N0 {status}: {json.dumps(rep, ensure_ascii=False)}")
        if not rep["all_n0_pass"]:
            raise SystemExit(1)
        return

    if args.bench_live:
        rep = run_live_qwen4_benchmark(
            args.upstream,
            ring_budget_chars=min(args.ring_chars, 3600),
            out_json=args.out_json,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return

    if args.serve:
        srv, _ = create_o1_openai_proxy_server(
            args.upstream,
            host=args.host,
            port=args.port,
            ring_budget_chars=args.ring_chars,
        )
        print(
            f"[O1OpenAiProxy] Listening on http://{args.host}:{args.port}/v1 "
            f"-> upstream={args.upstream} (ring_chars={args.ring_chars})",
            flush=True,
        )
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return

    ap.print_help()


if __name__ == "__main__":
    main()
