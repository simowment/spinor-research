"""Nettoyage statistique réutilisable FineWeb-2 FR et BPE à curriculum (`P2`/`D3`).

Fournit deux briques autonomes et réutilisables sans aucune règle linguistique
écrite à la main (`MODEL_SPEC.md` `D3` & `P2`) :
  1. `clean_fineweb2_fr` : normalisation UTF-8, filtrage structurel général
     (longueur, ratio alphabétique/symboles, listes/spam, répétitions lignes et
     n-grammes, compression `zlib`), cohérence linguistique auto-supervisée par
     entropie croisée trigramme de caractères (`2 passes IRLS`, seuil `médiane + k·MAD`)
     sur le document et sur fenêtres locales (tête/milieu/fin), puis déduplication
     exacte SHA-256, par préfixe et par paragraphes longs.
  2. `FastCurriculumBPE` : Byte-Level BPE (`V=8192`, `<eos>=0`) adossé à
     HuggingFace `tokenizers` (`BPE(dropout=p)`) quand disponible (avec repli
     pur Python déterministe supportant également le dropout de fusions), en
     garantissant la bijection UTF-8 bit-à-bit sous `bpe_dropout=0.0` et `>0.0`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import re
import statistics
import time
import zlib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

FINEWEB_DOC_SEP = b"\n\n---\n\n"
FR_RAW_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "train_multidomain" / "general_fr.txt"
)
DEFAULT_FINEWEB_START_BYTE = 355_000_000
DEFAULT_N0_SLICE_BYTES = 20_000_000
EOS_TOKEN_STR = "<eos>"
EOS_TOKEN_ID = 0

_RE_HORIZ_WS = re.compile(r"[ \t\f\v]+")
_RE_BLANK_LINES = re.compile(r"\n{3,}")
_RE_INLINE_WS = re.compile(r"\s+")
_LIST_PREFIXES: tuple[str, ...] = ("-", "*", "•", "·", "|", "+", "»", ">")
_SEPARATORS: frozenset[str] = frozenset({"-", "--", "---", "*", "|", "—", "–", "•", "/", "+"})


class _HFEncodingProto(Protocol):
    ids: list[int]


class _HFTokenizerProto(Protocol):
    def get_vocab_size(self) -> int: ...
    def token_to_id(self, token: str) -> int | None: ...
    def id_to_token(self, token_id: int) -> str | None: ...
    def to_str(self) -> str: ...
    def encode(self, sequence: str, add_special_tokens: bool = True) -> _HFEncodingProto: ...
    def encode_batch(
        self, inputs: list[str], add_special_tokens: bool = True
    ) -> list[_HFEncodingProto]: ...
    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str: ...


@dataclass(frozen=True)
class CleanupConfig:
    """Hyperparamètres statistiques généraux du nettoyage (`0` règle grammaticale)."""

    min_doc_bytes: int = 400
    max_doc_bytes: int = 80_000
    min_alpha_ratio: float = 0.62
    max_upper_ratio: float = 0.35
    max_pipe_ratio: float = 0.008
    max_url_markers_per_kb: float = 2.0
    max_short_line_ratio: float = 0.78
    short_line_chars: int = 40
    min_lines_for_short_check: int = 8
    max_list_line_ratio: float = 0.45
    min_prose_char_ratio: float = 0.40
    prose_line_min_chars: int = 60
    min_zlib_ratio: float = 0.22
    max_zlib_ratio: float = 0.72
    zlib_sample_bytes: int = 16_384
    max_line_dup_ratio: float = 0.25
    max_word_ngram_dup_ratio: float = 0.22
    word_ngram_size: int = 5
    word_ngram_max_tokens: int = 600
    max_consecutive_dup_lines: int = 3
    lang_fit_max_docs: int = 1200
    lang_fit_chars_per_doc: int = 2000
    lang_smoothing_alpha: float = 0.5
    lang_mad_k: float = 3.5
    lang_window_mad_k: float = 4.8
    lang_window_chars: int = 512
    lang_min_mad: float = 0.08
    lang_core_mad_k: float = 1.5
    prefix_dedup_chars: int = 240
    para_dedup_min_chars: int = 120
    para_dedup_max_ratio: float = 0.60


@dataclass(frozen=True)
class CleanupStats:
    """Statistiques détaillées et motifs de rejet produits par `clean_fineweb2_fr`."""

    raw_docs: int
    raw_bytes: int
    kept_docs: int
    kept_bytes: int
    kept_mb: float
    kept_doc_ratio: float
    kept_byte_ratio: float
    rejected_empty: int
    rejected_short: int
    rejected_long: int
    rejected_symbol: int
    rejected_list_spam: int
    rejected_repetition: int
    rejected_lang: int
    rejected_dup: int
    lang_median_bpc: float
    lang_mad_bpc: float
    lang_threshold_bpc: float
    lang_window_threshold_bpc: float
    fffd_removed: int
    elapsed_s: float
    rejected_examples: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CharTrigramModel:
    """Modèle statistique trigramme de caractères appris sur le corpus dominant."""

    trigram_counts: dict[str, int]
    bigram_counts: dict[str, int]
    vocab_size: int
    alpha: float
    median_bpc: float
    mad_bpc: float

    def score_bpc(self, text: str) -> float:
        """Retourne l'entropie croisée moyenne (bits/caractère) de `text`."""
        s = _RE_INLINE_WS.sub(" ", text.lower()).strip()
        n = len(s) - 2
        if n < 8:
            return 99.0
        tri_get = self.trigram_counts.get
        bi_get = self.bigram_counts.get
        alpha = self.alpha
        denom_add = alpha * self.vocab_size
        log2 = math.log2
        total = 0.0
        for i in range(n):
            g3 = s[i : i + 3]
            c3 = tri_get(g3, 0)
            c2 = bi_get(g3[:2], 0)
            total -= log2((c3 + alpha) / (c2 + denom_add))
        return total / n

    def score_doc_and_worst_window(
        self, text: str, *, window_chars: int = 512
    ) -> tuple[float, float]:
        """Évalue le document échantillonné et le pire segment local (tête/milieu/fin)."""
        t_len = len(text)
        if t_len <= window_chars + 128:
            sc = self.score_bpc(text)
            return sc, sc
        w = window_chars
        head = text[:w]
        mid_start = max(0, (t_len - w) // 2)
        mid = text[mid_start : mid_start + w]
        tail = text[-w:]
        s_head = self.score_bpc(head)
        s_mid = self.score_bpc(mid)
        s_tail = self.score_bpc(tail)
        global_bpc = (s_head + s_mid + s_tail) / 3.0
        worst_win = max(s_head, s_mid, s_tail)
        return global_bpc, worst_win

    def is_in_language(
        self,
        text: str,
        *,
        mad_k: float = 3.5,
        window_mad_k: float = 4.8,
        window_chars: int = 512,
        min_mad: float = 0.08,
    ) -> bool:
        """Indique si `text` reste cohérent avec le profil dominant du corpus."""
        eff_mad = max(self.mad_bpc, min_mad)
        g_thr = self.median_bpc + mad_k * eff_mad
        w_thr = self.median_bpc + window_mad_k * eff_mad
        g_bpc, w_bpc = self.score_doc_and_worst_window(text, window_chars=window_chars)
        return g_bpc <= g_thr and w_bpc <= w_thr

    @classmethod
    def fit_robust(
        cls,
        docs: Sequence[str],
        *,
        max_docs: int = 1200,
        chars_per_doc: int = 2000,
        alpha: float = 0.5,
        core_mad_k: float = 1.5,
        min_mad: float = 0.08,
    ) -> CharTrigramModel:
        """Ajuste en 2 passes IRLS sur le noyau majoritaire des documents fournis."""
        if not docs:
            raise ValueError("docs vide pour CharTrigramModel.fit_robust")

        # Échantillonnage déterministe uniforme sur l'ensemble du lot pour éviter tout biais de position.
        n_total = len(docs)
        if n_total <= max_docs:
            sample = list(docs)
        else:
            step = n_total / max_docs
            sample = [docs[int(i * step)] for i in range(max_docs)]

        def _fit_counts(texts: Sequence[str]) -> tuple[dict[str, int], dict[str, int], int]:
            tri: Counter[str] = Counter()
            bi: Counter[str] = Counter()
            chars: set[str] = set()
            for t in texts:
                s = _RE_INLINE_WS.sub(" ", t[:chars_per_doc].lower()).strip()
                if len(s) < 10:
                    continue
                chars.update(s)
                for i in range(len(s) - 2):
                    g3 = s[i : i + 3]
                    tri[g3] += 1
                    bi[g3[:2]] += 1
            return dict(tri), dict(bi), max(32, len(chars))

        # Passe 1 : distribution brute.
        tri1, bi1, vs1 = _fit_counts(sample)
        m1 = cls(tri1, bi1, vs1, alpha, 0.0, 1.0)
        scores1 = [m1.score_bpc(d[:chars_per_doc]) for d in sample]
        valid1 = [sc for sc in scores1 if sc < 90.0]
        if not valid1:
            return cls(tri1, bi1, vs1, alpha, 3.0, min_mad)
        med1 = float(statistics.median(valid1))
        mad1 = max(
            min_mad,
            1.4826 * float(statistics.median(abs(x - med1) for x in valid1)),
        )

        # Passe 2 : élagage des outliers puis ré-estimation sur le cœur majoritaire.
        core = [d for d, sc in zip(sample, scores1, strict=True) if sc <= med1 + core_mad_k * mad1]
        if len(core) < max(3, len(sample) // 4):
            core = sample
        tri2, bi2, vs2 = _fit_counts(core)
        m2 = cls(tri2, bi2, vs2, alpha, 0.0, 1.0)
        scores2 = [m2.score_bpc(d[:chars_per_doc]) for d in sample]
        valid2 = [sc for sc in scores2 if sc < 90.0]
        med2 = float(statistics.median(valid2))
        mad2 = max(
            min_mad,
            1.4826 * float(statistics.median(abs(x - med2) for x in valid2)),
        )
        return cls(tri2, bi2, vs2, alpha, med2, mad2)


def _normalize_doc_text(raw: bytes) -> tuple[str, int]:
    """Décode UTF-8, compte et retire `U+FFFD`, et replie les espaces horizontaux."""
    decoded = raw.decode("utf-8", errors="replace")
    fffd_count = decoded.count("\ufffd")
    if fffd_count:
        decoded = decoded.replace("\ufffd", "")
    decoded = decoded.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_RE_HORIZ_WS.sub(" ", ln).strip() for ln in decoded.split("\n")]
    normalized = _RE_BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()
    return normalized, fffd_count


def _doc_sha256(text: str) -> str:
    """Retourne le SHA-256 du texte normalisé en espaces simples."""
    return hashlib.sha256(_RE_INLINE_WS.sub(" ", text).strip().encode("utf-8")).hexdigest()


def _is_symbol_noise(text: str, cfg: CleanupConfig) -> bool:
    """Détecte les documents dominés par chiffres, pipes, majuscules OCR ou URLs."""
    n_chars = len(text)
    if n_chars == 0:
        return True
    alpha = 0
    upper = 0
    pipes = 0
    non_space = 0
    for ch in text:
        if not ch.isspace():
            non_space += 1
            if ch.isalpha():
                alpha += 1
                if ch.isupper():
                    upper += 1
            elif ch == "|":
                pipes += 1
    if non_space == 0:
        return True
    if alpha / non_space < cfg.min_alpha_ratio:
        return True
    if alpha > 0 and upper / alpha > cfg.max_upper_ratio:
        return True
    if pipes / non_space > cfg.max_pipe_ratio:
        return True
    url_hits = text.count("://") + text.count("www.")
    return url_hits * 1000.0 / max(1, n_chars) > cfg.max_url_markers_per_kb


def _is_list_or_menu_spam(lines: Sequence[str], total_chars: int, cfg: CleanupConfig) -> bool:
    """Détecte les listes, menus de navigation et fiches spam sans prose continue."""
    n_lines = len(lines)
    if n_lines == 0:
        return True
    short_lines = 0
    list_lines = 0
    prose_chars = 0
    for ln in lines:
        ln_len = len(ln)
        if ln_len < cfg.short_line_chars:
            short_lines += 1
        if ln in _SEPARATORS or ln.startswith(_LIST_PREFIXES):
            list_lines += 1
        if ln_len >= cfg.prose_line_min_chars:
            prose_chars += ln_len
    if (
        n_lines >= cfg.min_lines_for_short_check
        and short_lines / n_lines > cfg.max_short_line_ratio
    ):
        return True
    if n_lines >= 4 and list_lines / n_lines > cfg.max_list_line_ratio:
        return True
    return prose_chars / max(1, total_chars) < cfg.min_prose_char_ratio


def _is_repetitive_or_bad_entropy(
    text: str, raw_utf8: bytes, lines: Sequence[str], cfg: CleanupConfig
) -> bool:
    """Détecte les répétitions de lignes, de n-grammes de mots et les ratios `zlib` extrêmes."""
    sample_b = raw_utf8[: cfg.zlib_sample_bytes]
    if sample_b:
        ratio = len(zlib.compress(sample_b, level=1)) / len(sample_b)
        if ratio < cfg.min_zlib_ratio or ratio > cfg.max_zlib_ratio:
            return True

    n_lines = len(lines)
    if n_lines >= 4:
        low_lines = [ln.lower() for ln in lines]
        dup_line_ratio = 1.0 - (len(set(low_lines)) / n_lines)
        if dup_line_ratio > cfg.max_line_dup_ratio:
            return True
        run = 1
        for i in range(1, n_lines):
            if low_lines[i] == low_lines[i - 1]:
                run += 1
                if run > cfg.max_consecutive_dup_lines:
                    return True
            else:
                run = 1

    tokens = text.lower().split()[: cfg.word_ngram_max_tokens]
    k = cfg.word_ngram_size
    if len(tokens) >= k * 4:
        ngrams = [tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)]
        dup_ng_ratio = 1.0 - (len(set(ngrams)) / len(ngrams))
        if dup_ng_ratio > cfg.max_word_ngram_dup_ratio:
            return True
    return False


def _excerpt(text: str, limit: int = 160) -> str:
    """Formate un court extrait lisible sur une seule ligne pour journalisation."""
    flat = _RE_INLINE_WS.sub(" ", text).strip()
    return flat[:limit]


def clean_fineweb2_fr(
    raw_bytes: bytes,
    cfg: CleanupConfig | None = None,
    *,
    lang_model: CharTrigramModel | None = None,
) -> tuple[list[str], CleanupStats]:
    """Nettoie un flux `FineWeb-2 FR` découpé par `\\n\\n---\\n\\n` par filtres statistiques `D3`."""
    t0 = time.perf_counter()
    c = cfg if cfg is not None else CleanupConfig()
    raw_chunks = raw_bytes.split(FINEWEB_DOC_SEP)
    raw_doc_count = len(raw_chunks)
    raw_total_bytes = len(raw_bytes)

    rej_empty = 0
    rej_short = 0
    rej_long = 0
    rej_symbol = 0
    rej_list_spam = 0
    rej_repetition = 0
    rej_lang = 0
    rej_dup = 0
    fffd_total = 0
    examples: dict[str, str] = {}

    def _record_example(reason: str, text: str) -> None:
        if reason not in examples:
            examples[reason] = _excerpt(text)

    # Étape 1 : normalisation + filtres structurels + déduplication exacte/préfixe.
    candidates: list[tuple[str, bytes, str]] = []
    seen_exact: set[str] = set()
    seen_prefix: set[str] = set()

    for chunk in raw_chunks:
        text, n_fffd = _normalize_doc_text(chunk)
        fffd_total += n_fffd
        if not text:
            rej_empty += 1
            continue
        doc_b = text.encode("utf-8")
        b_len = len(doc_b)
        if b_len < c.min_doc_bytes:
            rej_short += 1
            _record_example("rejected_short", text)
            continue
        if b_len > c.max_doc_bytes:
            rej_long += 1
            _record_example("rejected_long", text)
            continue
        if _is_symbol_noise(text, c):
            rej_symbol += 1
            _record_example("rejected_symbol", text)
            continue
        lines = [ln for ln in text.split("\n") if ln]
        if _is_list_or_menu_spam(lines, len(text), c):
            rej_list_spam += 1
            _record_example("rejected_list_spam", text)
            continue
        if _is_repetitive_or_bad_entropy(text, doc_b, lines, c):
            rej_repetition += 1
            _record_example("rejected_repetition", text)
            continue
        doc_hash = _doc_sha256(text)
        prefix_key = hashlib.sha256(
            _RE_INLINE_WS.sub(" ", text[: c.prefix_dedup_chars].lower()).encode("utf-8")
        ).hexdigest()
        if doc_hash in seen_exact or prefix_key in seen_prefix:
            rej_dup += 1
            _record_example("rejected_dup", text)
            continue
        seen_exact.add(doc_hash)
        seen_prefix.add(prefix_key)
        candidates.append((text, doc_b, doc_hash))

    # Étape 2 : cohérence linguistique auto-supervisée (2 passes IRLS sur le corpus candidat).
    if not candidates:
        elapsed = time.perf_counter() - t0
        return [], CleanupStats(
            raw_docs=raw_doc_count,
            raw_bytes=raw_total_bytes,
            kept_docs=0,
            kept_bytes=0,
            kept_mb=0.0,
            kept_doc_ratio=0.0,
            kept_byte_ratio=0.0,
            rejected_empty=rej_empty,
            rejected_short=rej_short,
            rejected_long=rej_long,
            rejected_symbol=rej_symbol,
            rejected_list_spam=rej_list_spam,
            rejected_repetition=rej_repetition,
            rejected_lang=rej_lang,
            rejected_dup=rej_dup,
            lang_median_bpc=0.0,
            lang_mad_bpc=0.0,
            lang_threshold_bpc=0.0,
            lang_window_threshold_bpc=0.0,
            fffd_removed=fffd_total,
            elapsed_s=elapsed,
            rejected_examples=examples,
        )

    lm = (
        lang_model
        if lang_model is not None
        else CharTrigramModel.fit_robust(
            [t for t, _, _ in candidates],
            max_docs=c.lang_fit_max_docs,
            chars_per_doc=c.lang_fit_chars_per_doc,
            alpha=c.lang_smoothing_alpha,
            core_mad_k=c.lang_core_mad_k,
            min_mad=c.lang_min_mad,
        )
    )
    eff_mad = max(lm.mad_bpc, c.lang_min_mad)
    g_thr = lm.median_bpc + c.lang_mad_k * eff_mad
    w_thr = lm.median_bpc + c.lang_window_mad_k * eff_mad

    # Étape 3 : filtre langue + déduplication de paragraphes boilerplate répétés.
    kept_docs: list[str] = []
    kept_bytes = 0
    seen_paras: set[str] = set()

    for text, doc_b, _ in candidates:
        g_bpc, w_bpc = lm.score_doc_and_worst_window(text, window_chars=c.lang_window_chars)
        if g_bpc > g_thr or w_bpc > w_thr:
            rej_lang += 1
            _record_example("rejected_lang", text)
            continue

        paras = [
            _RE_INLINE_WS.sub(" ", p).strip()
            for p in text.split("\n\n")
            if len(p) >= c.para_dedup_min_chars
        ]
        if len(paras) >= 2:
            para_hashes = [hashlib.sha256(p.lower().encode("utf-8")).hexdigest() for p in paras]
            total_p_chars = sum(len(p) for p in paras)
            dup_p_chars = sum(
                len(p) for p, ph in zip(paras, para_hashes, strict=True) if ph in seen_paras
            )
            if total_p_chars > 0 and dup_p_chars / total_p_chars >= c.para_dedup_max_ratio:
                rej_dup += 1
                _record_example("rejected_dup", text)
                continue
            seen_paras.update(para_hashes)
        elif len(paras) == 1:
            seen_paras.add(hashlib.sha256(paras[0].lower().encode("utf-8")).hexdigest())

        kept_docs.append(text)
        kept_bytes += len(doc_b)

    elapsed = time.perf_counter() - t0
    stats = CleanupStats(
        raw_docs=raw_doc_count,
        raw_bytes=raw_total_bytes,
        kept_docs=len(kept_docs),
        kept_bytes=kept_bytes,
        kept_mb=kept_bytes / 1_000_000.0,
        kept_doc_ratio=len(kept_docs) / max(1, raw_doc_count),
        kept_byte_ratio=kept_bytes / max(1, raw_total_bytes),
        rejected_empty=rej_empty,
        rejected_short=rej_short,
        rejected_long=rej_long,
        rejected_symbol=rej_symbol,
        rejected_list_spam=rej_list_spam,
        rejected_repetition=rej_repetition,
        rejected_lang=rej_lang,
        rejected_dup=rej_dup,
        lang_median_bpc=lm.median_bpc,
        lang_mad_bpc=eff_mad,
        lang_threshold_bpc=g_thr,
        lang_window_threshold_bpc=w_thr,
        fffd_removed=fffd_total,
        elapsed_s=elapsed,
        rejected_examples=examples,
    )
    return kept_docs, stats


def split_train_val_docs(
    docs: list[str],
    val_target_bytes: int = 512 * 1024,
) -> tuple[list[str], list[str]]:
    """Sépare `docs` en `(train_docs, val_docs)` sur frontières entières avec `0` overlap SHA-256."""
    if len(docs) < 2:
        raise ValueError("Au moins 2 documents requis pour split_train_val_docs")
    if val_target_bytes <= 0:
        raise ValueError("val_target_bytes doit être strictement positif")

    val_docs: list[str] = []
    val_bytes = 0
    val_hashes: set[str] = set()
    split_idx = len(docs)

    for idx in range(len(docs) - 1, 0, -1):
        d = docs[idx]
        val_docs.append(d)
        val_bytes += len(d.encode("utf-8"))
        val_hashes.add(_doc_sha256(d))
        split_idx = idx
        if val_bytes >= val_target_bytes:
            break

    val_docs.reverse()
    # Garantit 0 fuite SHA-256 même si la liste fournie n'était pas dédupliquée au préalable.
    train_docs = [d for d in docs[:split_idx] if _doc_sha256(d) not in val_hashes]
    if not train_docs or not val_docs:
        raise RuntimeError("Split train/val dégénéré après déduplication inter-splits")

    tr_hashes = {_doc_sha256(d) for d in train_docs}
    overlap = len(tr_hashes & val_hashes)
    if overlap != 0:
        raise RuntimeError(f"Fuite SHA-256 train/val inattendue : {overlap}")
    return train_docs, val_docs


# ============================================================================
# FastCurriculumBPE : Byte-Level BPE (<eos>=0) avec vrai dropout stochastique
# ============================================================================


def _has_hf_bytelevel_tokenizers() -> bool:
    """Vérifie la disponibilité de HuggingFace `tokenizers` compatible (`ByteLevel` + `BpeTrainer`)."""
    if importlib.util.find_spec("tokenizers") is None:
        return False
    try:
        from tokenizers.pre_tokenizers import ByteLevel  # noqa: F401
        from tokenizers.trainers import BpeTrainer  # noqa: F401
    except ImportError:
        return False
    return True


def _bpe_fingerprint(fit_docs: Sequence[str], vocab_size: int, eos_id: int) -> str:
    """Calcule une empreinte SHA-256 stable du sous-ensemble d'apprentissage BPE."""
    h = hashlib.sha256()
    h.update(f"v={vocab_size}|eos={eos_id}|n={len(fit_docs)}|".encode("ascii"))
    for doc in fit_docs[:64]:
        h.update(doc.encode("utf-8")[:512])
        h.update(b"\x00")
    total_b = sum(len(d.encode("utf-8")) for d in fit_docs)
    h.update(f"|bytes={total_b}".encode("ascii"))
    return h.hexdigest()


class FastCurriculumBPE:
    """Byte-Level BPE sans perte (`<eos>=0`) supportant `BPE(dropout=p)` à bijection exacte.

    - Avec HuggingFace `tokenizers` (`<1`, API `ByteLevel` + `BpeTrainer`) :
      fit multi-thread rapide, cache JSON empreinté, `encode_batch` Rust, et
      `BPE(dropout=p)` natif (le RNG interne Rust de `tokenizers` est thread-local
      non seedé depuis Python).
    - Sans `tokenizers` compatible : repli pur Python compact et 100 % bijectif,
      avec dropout stochastique déterministe gouverné par `random.Random(seed)`.
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        eos_id: int,
        backend: str,
        loaded_from_cache: bool,
        hf_tok: _HFTokenizerProto | None = None,
        py_merges: list[tuple[int, int, int]] | None = None,
        py_id_to_bytes: list[bytes] | None = None,
    ) -> None:
        self.vocab_size = vocab_size
        self.eos_id = eos_id
        self.backend = backend
        self.loaded_from_cache = loaded_from_cache
        self._hf_tok = hf_tok
        self._hf_drop_cache: dict[float, _HFTokenizerProto] = {}
        self._hf_base_json: dict[str, object] | None = None
        self._py_merges = py_merges if py_merges is not None else []
        self._py_id_to_bytes = (
            py_id_to_bytes
            if py_id_to_bytes is not None
            else [b""] + [bytes([i]) for i in range(256)]
        )

    @classmethod
    def fit_or_load(
        cls,
        train_docs: Sequence[str],
        cache_path: Path | None = None,
        vocab_size: int = 8192,
        fit_sample_bytes: int = 16 * 1024 * 1024,
        *,
        eos_id: int = EOS_TOKEN_ID,
        allow_python_fallback: bool = True,
    ) -> FastCurriculumBPE:
        """Charge un BPE mis en cache (empreinte vérifiée) ou l'entraîne sur `train_docs`."""
        if eos_id != EOS_TOKEN_ID:
            raise ValueError(
                f"Seul eos_id={EOS_TOKEN_ID} est supporté actuellement (reçu {eos_id})"
            )
        bounded_docs: list[str] = []
        acc_b = 0
        for doc in train_docs:
            b_len = len(doc.encode("utf-8"))
            if bounded_docs and acc_b + b_len > fit_sample_bytes:
                break
            bounded_docs.append(doc)
            acc_b += b_len
        if not bounded_docs:
            raise ValueError("train_docs vide pour FastCurriculumBPE.fit_or_load")

        fingerprint = _bpe_fingerprint(bounded_docs, vocab_size, eos_id)

        if _has_hf_bytelevel_tokenizers():
            from tokenizers import Tokenizer
            from tokenizers.decoders import ByteLevel as ByteLevelDecoder
            from tokenizers.models import BPE
            from tokenizers.pre_tokenizers import ByteLevel
            from tokenizers.trainers import BpeTrainer

            if cache_path is not None and cache_path.exists():
                payload: object = json.loads(cache_path.read_text(encoding="utf-8"))
                if (
                    isinstance(payload, dict)
                    and isinstance(payload.get("meta"), dict)
                    and payload["meta"].get("backend") == "hf_tokenizers"
                    and payload["meta"].get("fingerprint") == fingerprint
                    and isinstance(payload.get("tokenizer_json"), str)
                ):
                    tok_loaded: _HFTokenizerProto = Tokenizer.from_str(payload["tokenizer_json"])
                    if tok_loaded.token_to_id(EOS_TOKEN_STR) == eos_id:
                        return cls(
                            vocab_size=int(tok_loaded.get_vocab_size()),
                            eos_id=eos_id,
                            backend="hf_tokenizers",
                            loaded_from_cache=True,
                            hf_tok=tok_loaded,
                        )

            tok = Tokenizer(BPE())
            tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
            tok.decoder = ByteLevelDecoder()
            trainer = BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=2,
                initial_alphabet=ByteLevel.alphabet(),
                special_tokens=[EOS_TOKEN_STR],
            )
            tok.train_from_iterator(bounded_docs, trainer=trainer)
            got_eos = tok.token_to_id(EOS_TOKEN_STR)
            if got_eos != eos_id:
                raise RuntimeError(f"ID `<eos>` inattendu : {got_eos} (attendu {eos_id})")
            tok_proto: _HFTokenizerProto = tok
            actual_v = int(tok_proto.get_vocab_size())
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_obj = {
                    "meta": {
                        "backend": "hf_tokenizers",
                        "fingerprint": fingerprint,
                        "vocab_size": actual_v,
                        "eos_token_id": eos_id,
                        "fit_docs": len(bounded_docs),
                        "fit_bytes": acc_b,
                    },
                    "tokenizer_json": tok_proto.to_str(),
                }
                cache_path.write_text(json.dumps(cache_obj, ensure_ascii=False), encoding="utf-8")
            return cls(
                vocab_size=actual_v,
                eos_id=eos_id,
                backend="hf_tokenizers",
                loaded_from_cache=False,
                hf_tok=tok_proto,
            )

        if not allow_python_fallback:
            raise RuntimeError(
                "HuggingFace `tokenizers<1` requis (ByteLevel + BpeTrainer introuvables)."
            )

        # Repli pur Python compact et 100 % bijectif (ID 0 = <eos>, 1..256 = octets bruts).
        if cache_path is not None and cache_path.exists():
            payload_py: object = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                isinstance(payload_py, dict)
                and isinstance(payload_py.get("meta"), dict)
                and payload_py["meta"].get("backend") == "python_fallback"
                and payload_py["meta"].get("fingerprint") == fingerprint
                and isinstance(payload_py.get("merges"), list)
            ):
                merges_loaded: list[tuple[int, int, int]] = []
                id_to_bytes_loaded: list[bytes] = [b""] + [bytes([i]) for i in range(256)]
                for entry in payload_py["merges"]:
                    a, b, nid = int(entry[0]), int(entry[1]), int(entry[2])
                    merges_loaded.append((a, b, nid))
                    id_to_bytes_loaded.append(id_to_bytes_loaded[a] + id_to_bytes_loaded[b])
                return cls(
                    vocab_size=len(id_to_bytes_loaded),
                    eos_id=eos_id,
                    backend="python_fallback",
                    loaded_from_cache=True,
                    py_merges=merges_loaded,
                    py_id_to_bytes=id_to_bytes_loaded,
                )

        raw_fit = "\n".join(bounded_docs).encode("utf-8")[:60_000]
        arr = [b + 1 for b in raw_fit]
        target_v = min(vocab_size, 512)
        merges: list[tuple[int, int, int]] = []
        id_to_bytes: list[bytes] = [b""] + [bytes([i]) for i in range(256)]
        for new_id in range(257, target_v):
            counts: Counter[tuple[int, int]] = Counter()
            for i in range(len(arr) - 1):
                counts[(arr[i], arr[i + 1])] += 1
            if not counts:
                break
            best_pair, best_cnt = counts.most_common(1)[0]
            if best_cnt < 3:
                break
            merges.append((best_pair[0], best_pair[1], new_id))
            id_to_bytes.append(id_to_bytes[best_pair[0]] + id_to_bytes[best_pair[1]])
            nxt: list[int] = []
            i = 0
            while i < len(arr):
                if i + 1 < len(arr) and arr[i] == best_pair[0] and arr[i + 1] == best_pair[1]:
                    nxt.append(new_id)
                    i += 2
                else:
                    nxt.append(arr[i])
                    i += 1
            arr = nxt

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_obj_py = {
                "meta": {
                    "backend": "python_fallback",
                    "fingerprint": fingerprint,
                    "vocab_size": len(id_to_bytes),
                    "eos_token_id": eos_id,
                    "fit_docs": len(bounded_docs),
                    "fit_bytes": acc_b,
                },
                "merges": [[a, b, nid] for a, b, nid in merges],
            }
            cache_path.write_text(json.dumps(cache_obj_py), encoding="utf-8")

        return cls(
            vocab_size=len(id_to_bytes),
            eos_id=eos_id,
            backend="python_fallback",
            loaded_from_cache=False,
            py_merges=merges,
            py_id_to_bytes=id_to_bytes,
        )

    def _get_hf_dropout_tokenizer(self, dropout: float) -> _HFTokenizerProto:
        """Construit et met en cache un clone `Tokenizer` HF configuré avec `BPE(dropout=p)`."""
        key = round(dropout, 6)
        cached = self._hf_drop_cache.get(key)
        if cached is not None:
            return cached
        hf_tok = self._hf_tok
        if hf_tok is None:
            raise RuntimeError("Tokenizer HF absent")
        from tokenizers import Tokenizer

        if self._hf_base_json is None:
            loaded = json.loads(hf_tok.to_str())
            if not isinstance(loaded, dict):
                raise RuntimeError("JSON tokenizer HF invalide")
            self._hf_base_json = loaded
        cloned = dict(self._hf_base_json)
        model_cfg = cloned.get("model")
        if not isinstance(model_cfg, dict):
            raise TypeError("Section `model` absente du tokenizer HF")
        cloned_model = dict(model_cfg)
        cloned_model["dropout"] = float(key)
        cloned["model"] = cloned_model
        tok_drop: _HFTokenizerProto = Tokenizer.from_str(json.dumps(cloned))
        self._hf_drop_cache[key] = tok_drop
        return tok_drop

    def _encode_python_single(
        self, text: str, *, bpe_dropout: float, rng: random.Random | None
    ) -> list[int]:
        """Encode un texte via les fusions pur Python avec dropout stochastique exact."""
        arr = [b + 1 for b in text.encode("utf-8")]
        if not self._py_merges:
            return arr
        for a, b, nid in self._py_merges:
            if len(arr) < 2:
                break
            nxt: list[int] = []
            i = 0
            while i < len(arr):
                if (
                    i + 1 < len(arr)
                    and arr[i] == a
                    and arr[i + 1] == b
                    and (rng is None or rng.random() >= bpe_dropout)
                ):
                    nxt.append(nid)
                    i += 2
                else:
                    nxt.append(arr[i])
                    i += 1
            arr = nxt
        return arr

    def encode_docs(
        self,
        docs: Sequence[str],
        *,
        eos_id: int = EOS_TOKEN_ID,
        bpe_dropout: float = 0.0,
        seed: int = 0,
    ) -> list[int]:
        """Encode `docs` séparés par `<eos>` (`0`) avec `BPE(dropout=bpe_dropout)` exact."""
        if not (0.0 <= bpe_dropout < 1.0):
            raise ValueError(f"bpe_dropout doit être dans [0, 1), reçu {bpe_dropout}")
        if eos_id != self.eos_id:
            raise ValueError(f"eos_id={eos_id} incompatible avec le tokenizer ({self.eos_id})")
        if not docs:
            return []

        flat: list[int] = []
        if self._hf_tok is not None:
            tok = (
                self._hf_tok if bpe_dropout == 0.0 else self._get_hf_dropout_tokenizer(bpe_dropout)
            )
            batch_size = 1024
            for start in range(0, len(docs), batch_size):
                chunk = list(docs[start : start + batch_size])
                encs = tok.encode_batch(chunk, add_special_tokens=False)
                for enc in encs:
                    flat.extend(int(i) for i in enc.ids)
                    flat.append(eos_id)
            return flat

        rng = random.Random(seed) if bpe_dropout > 0.0 else None
        for doc in docs:
            flat.extend(self._encode_python_single(doc, bpe_dropout=bpe_dropout, rng=rng))
            flat.append(eos_id)
        return flat

    def decode_ids(self, ids: Sequence[int]) -> str:
        """Décode une séquence d'IDs BPE en ignorant `<eos>` (bijection UTF-8 exacte)."""
        clean_ids = [int(i) for i in ids if int(i) != self.eos_id]
        if self._hf_tok is not None:
            return self._hf_tok.decode(clean_ids, skip_special_tokens=True)
        return b"".join(self._py_id_to_bytes[i] for i in clean_ids).decode("utf-8", errors="strict")

    def token_byte_lens(self) -> list[int]:
        """Retourne la longueur exacte en octets UTF-8 bruts de chaque jeton (`<eos>=0`)."""
        hf_tok = self._hf_tok
        if hf_tok is not None:
            lens: list[int] = []
            for tid in range(self.vocab_size):
                if tid == self.eos_id:
                    lens.append(0)
                    continue
                tok_str = hf_tok.id_to_token(tid)
                if tok_str is None:
                    raise RuntimeError(f"Jeton BPE introuvable pour id={tid}")
                # En alphabet ByteLevel, 1 codepoint Unicode représente exactement 1 octet brut.
                lens.append(len(tok_str))
            return lens
        return [len(chunk) for chunk in self._py_id_to_bytes]


# ============================================================================
# N0 : Validation réelle sur 20 Mo de FineWeb-2 FR (`general_fr.txt[355 Mo:]`)
# ============================================================================


def run_cleanup_n0(
    *,
    raw_path: Path = FR_RAW_PATH,
    start_byte: int = DEFAULT_FINEWEB_START_BYTE,
    slice_bytes: int = DEFAULT_N0_SLICE_BYTES,
) -> dict[str, object]:
    """Valide les invariants réels de nettoyage et de `BPE-dropout` sur 20 Mo de `FineWeb-2 FR`."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Corpus introuvable : {raw_path}")

    with raw_path.open("rb") as fh:
        fh.seek(start_byte)
        chunk = fh.read(slice_bytes)
    first_sep = chunk.find(FINEWEB_DOC_SEP)
    last_sep = chunk.rfind(FINEWEB_DOC_SEP)
    if first_sep < 0 or last_sep <= first_sep:
        raise ValueError("Séparateur FineWeb-2 FR introuvable dans la tranche N0")
    bounded_raw = chunk[first_sep + len(FINEWEB_DOC_SEP) : last_sep]

    cfg = CleanupConfig()
    clean_docs, stats = clean_fineweb2_fr(bounded_raw, cfg)

    # Invariants hygiène stricts.
    fffd_left = sum(d.count("\ufffd") for d in clean_docs)
    dbl_sp_left = sum(d.count("  ") for d in clean_docs)
    tr_docs, va_docs = split_train_val_docs(clean_docs, val_target_bytes=512 * 1024)
    ov = len({_doc_sha256(d) for d in tr_docs} & {_doc_sha256(d) for d in va_docs})

    # Sondes adverses réelles (EN headers, OCR, spam hôtels répété) testées avec le MÊME modèle appris.
    lm = CharTrigramModel.fit_robust(
        clean_docs,
        max_docs=cfg.lang_fit_max_docs,
        chars_per_doc=cfg.lang_fit_chars_per_doc,
        alpha=cfg.lang_smoothing_alpha,
        core_mad_k=cfg.lang_core_mad_k,
        min_mad=cfg.lang_min_mad,
    )
    probes: dict[str, str] = {
        "en_los_angeles": (
            "Material Information\nSubjects\nNotes\nRecord Information\nFull Text\n\n"
            "This copy of a rare volume in its collections, digitized on-site under the "
            "LLMC Extern-Scanner Program, is made available courtesy of the Los Angeles County "
            "Law Library. Readers may inspect the archival record and download copies directly "
            "from the digital repository for academic research and historical consultation."
        ),
        "en_material_info": (
            "Material Information and archival metadata for the digitized collection. "
            "Published by the University Press in London, this English edition documents "
            "historical treaties, parliamentary records, and administrative proceedings "
            "from the nineteenth century with detailed annotations and subject indices "
            "prepared by the editorial board for scholars and librarians."
        ),
        "spam_piscine": (
            "Rendez-vous au Kenya\n" + "Piscine\n-\nPiscine\n-\n" * 35 + "Restaurant\n-\nBar\n"
        ),
    }
    probe_results: dict[str, bool] = {}
    for name, txt in probes.items():
        lines = [ln for ln in txt.split("\n") if ln]
        rejected = (
            _is_symbol_noise(txt, cfg)
            or _is_list_or_menu_spam(lines, len(txt), cfg)
            or _is_repetitive_or_bad_entropy(txt, txt.encode("utf-8"), lines, cfg)
            or not lm.is_in_language(
                txt,
                mad_k=cfg.lang_mad_k,
                window_mad_k=cfg.lang_window_mad_k,
                window_chars=cfg.lang_window_chars,
                min_mad=cfg.lang_min_mad,
            )
        )
        probe_results[name] = rejected

    # Validation BPE + bijection UTF-8 exacte à dropout=0.0 et dropout=0.10.
    t_bpe = time.perf_counter()
    bpe = FastCurriculumBPE.fit_or_load(
        tr_docs,
        cache_path=None,
        vocab_size=8192,
        fit_sample_bytes=2 * 1024 * 1024,
        allow_python_fallback=True,
    )
    bpe_fit_s = time.perf_counter() - t_bpe

    sample_probe_docs = [d for d in va_docs[:20] if EOS_TOKEN_STR not in d] + [
        (
            "Les modèles d’intelligence artificielle générale apprennent les régularités "
            "anticonstitutionnellement et avec des fautes : explik moa pk le ciel é bleu stp !"
        )
    ]
    ids_canon = bpe.encode_docs(sample_probe_docs, bpe_dropout=0.0, seed=0)
    ids_drop = bpe.encode_docs(sample_probe_docs, bpe_dropout=0.10, seed=42)
    expected_joined = "".join(sample_probe_docs)
    bij_canon = bpe.decode_ids(ids_canon) == expected_joined
    bij_drop = bpe.decode_ids(ids_drop) == expected_joined
    drop_diverse = ids_drop != ids_canon
    tok_lens = bpe.token_byte_lens()
    byte_lens_ok = len(tok_lens) == bpe.vocab_size and tok_lens[0] == 0

    all_pass = (
        fffd_left == 0
        and dbl_sp_left == 0
        and ov == 0
        and stats.kept_byte_ratio >= 0.50
        and all(probe_results.values())
        and bij_canon
        and bij_drop
        and drop_diverse
        and byte_lens_ok
    )

    result: dict[str, object] = {
        "pass": all_pass,
        "slice_bytes": len(bounded_raw),
        "raw_docs": stats.raw_docs,
        "kept_docs": stats.kept_docs,
        "kept_mb": round(stats.kept_mb, 3),
        "kept_doc_ratio": round(stats.kept_doc_ratio, 4),
        "kept_byte_ratio": round(stats.kept_byte_ratio, 4),
        "rejections": {
            "empty": stats.rejected_empty,
            "short": stats.rejected_short,
            "long": stats.rejected_long,
            "symbol": stats.rejected_symbol,
            "list_spam": stats.rejected_list_spam,
            "repetition": stats.rejected_repetition,
            "lang": stats.rejected_lang,
            "dup": stats.rejected_dup,
        },
        "fffd_removed": stats.fffd_removed,
        "fffd_left": fffd_left,
        "dbl_sp_left": dbl_sp_left,
        "train_docs": len(tr_docs),
        "val_docs": len(va_docs),
        "train_val_sha256_overlap": ov,
        "lang_model": {
            "median_bpc": round(stats.lang_median_bpc, 4),
            "mad_bpc": round(stats.lang_mad_bpc, 4),
            "threshold_bpc": round(stats.lang_threshold_bpc, 4),
            "window_threshold_bpc": round(stats.lang_window_threshold_bpc, 4),
        },
        "probes_rejected": probe_results,
        "kept_example": _excerpt(clean_docs[0]) if clean_docs else "",
        "rejected_examples": stats.rejected_examples,
        "bpe": {
            "backend": bpe.backend,
            "vocab_size": bpe.vocab_size,
            "fit_s": round(bpe_fit_s, 3),
            "canon_tokens": len(ids_canon),
            "drop_tokens": len(ids_drop),
            "bij_canon": bij_canon,
            "bij_drop": bij_drop,
            "drop_diverse": drop_diverse,
            "byte_lens_ok": byte_lens_ok,
        },
        "cleanup_elapsed_s": round(stats.elapsed_s, 3),
    }
    return result


def main() -> None:
    """Point d'entrée CLI (`--n0-only`)."""
    parser = argparse.ArgumentParser(description="Nettoyage statistique FineWeb-2 FR + BPE-dropout")
    parser.add_argument("--n0-only", action="store_true", help="Exécute la validation N0 réelle")
    args = parser.parse_args()
    if args.n0_only:
        res = run_cleanup_n0()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if not res["pass"]:
            raise SystemExit(1)
        return
    parser.print_help()


if __name__ == "__main__":
    main()
