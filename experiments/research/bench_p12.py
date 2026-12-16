"""Banc P12 — compréhension de mots inédits par décomposition (scénario K, juge exact WOLF).

Construit un banc déterministe sans fuite à partir de WOLF (WordNet français, juge uniquement),
Lexique 3.83 et Tatoeba FR (vérification d'attestation des constituants hors holdout).

Quatre axes orthogonaux :
- P12-clean  : mots composés néoclassiques réels de WOLF (p + s), retirés de l'entraînement ;
  on vérifie après retrait que p et s restent attestés dans ≥ 2 autres mots de Lexique et
  ≥ 1 autre mot de Tatoeba (garantie d'existence de l'information, MODEL §5 B1).
- P12-noisy  : variantes bruitées de type SMS/phonétique des mots P12-clean (P12 + P2, ex. « ipofobi »).
- P12-trap   : 30 mots courants (« piège papillon ») présents dans l'entraînement, qui ne doivent
  PAS être faussement décomposés.
- P12-opaque : 30 pseudo-mots opaques (sans morphème productif, distance ≥ 3 de Lexique), évalués
  en abstention calibrée sous utilité U(+1, 0, −c) avec c ∈ {1, 4} (P6).

Interface d'un solveur :
    solve(train_lexicon, items) -> list[dict]
Chaque prédiction porte :
    {"decision": "decompose" | "known" | "abstain", "parts": tuple[str, ...], "sense": list[str], "p_conf": float}

Commande : uv run python -u experiments/research/bench_p12.py --selftest
"""

from __future__ import annotations

import argparse
import bz2
import io
import json
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WOLF_PATH = ROOT / "data/raw/wolf-1.0b4.xml.bz2"
LEXIQUE_ZIP = ROOT / "data/raw/lexique383.zip"
TATOEBA_FR = ROOT / "data/corpora/paired/tatoeba_fr_en/Tatoeba.en-fr.fr"
OUT_BENCH = Path(__file__).resolve().parent / "results" / "bench_p12_summary.json"

WORD_RE = re.compile(r"^[a-zàâäéèêëïîôöùûüÿçœæ]+$")
TOK_RE = re.compile(r"[^\W\d_]+")

# Préfixes et suffixes néoclassiques productifs (utilisés UNIQUEMENT par le constructeur du banc
# pour sélectionner des mots composés objectifs dans WOLF — jamais fournis au modèle).
_PREFIXES = (
    "aéro",
    "agro",
    "anthropo",
    "astro",
    "audio",
    "auto",
    "baro",
    "biblio",
    "bio",
    "cardio",
    "chrono",
    "cosmo",
    "cryo",
    "dactylo",
    "démo",
    "dermato",
    "électro",
    "ethno",
    "gastro",
    "géo",
    "hémato",
    "hémo",
    "hétéro",
    "hippo",
    "homo",
    "hydro",
    "iso",
    "kilo",
    "litho",
    "macro",
    "méga",
    "météo",
    "micro",
    "mono",
    "morpho",
    "myco",
    "nécro",
    "néo",
    "neuro",
    "odonto",
    "ophtalmo",
    "ornitho",
    "ostéo",
    "paléo",
    "patho",
    "pédo",
    "pharmaco",
    "philo",
    "phono",
    "photo",
    "physio",
    "phyto",
    "pneumo",
    "poly",
    "proto",
    "pseudo",
    "psycho",
    "pyro",
    "radio",
    "rhino",
    "sismo",
    "socio",
    "spéléo",
    "stéréo",
    "techno",
    "télé",
    "théo",
    "thermo",
    "topo",
    "toxico",
    "typo",
    "xéno",
    "zoo",
)
_SUFFIXES = (
    "cide",
    "cratie",
    "gramme",
    "graphe",
    "logie",
    "manie",
    "mètre",
    "pathie",
    "phage",
    "phile",
    "phobie",
    "scope",
    "thérapie",
    "vore",
)

# Pièges de fausse décomposition (« piège papillon ») : mots courants présents dans Lexique et WOLF.
TRAP_WORDS = (
    "papillon",
    "boulanger",
    "chapeau",
    "pantalon",
    "couteau",
    "manteau",
    "bureau",
    "rideau",
    "bateau",
    "château",
    "camion",
    "mouton",
    "citron",
    "ballon",
    "maison",
    "poisson",
    "saison",
    "raison",
    "bouton",
    "carton",
    "crayon",
    "garçon",
    "jardin",
    "lapin",
    "matin",
    "moulin",
    "sapin",
    "voisin",
    "chemin",
    "cousin",
)

# Pseudo-mots opaques (P6 : aucune partie productive connue, distance ≥ 3 de Lexique).
OPAQUE_WORDS = (
    "flurblop",
    "kralox",
    "zambrux",
    "grovkiz",
    "blurtak",
    "vromdul",
    "plixorn",
    "drenkaf",
    "skovrel",
    "trizbop",
    "qeldrin",
    "frundokz",
    "wubzort",
    "glimpokz",
    "snorfux",
    "brulvik",
    "krezlop",
    "mivdrek",
    "zopfluk",
    "trulbex",
    "norkvib",
    "pelzruk",
    "jibfrok",
    "vundrokz",
    "kloxmup",
    "spordukz",
    "frimzok",
    "bexlurkz",
    "crolvak",
    "thuzmip",
)

_STOPWORDS = frozenset(
    {
        "the",
        "of",
        "and",
        "or",
        "in",
        "to",
        "for",
        "with",
        "by",
        "that",
        "from",
        "as",
        "an",
        "is",
        "are",
        "who",
        "which",
        "into",
        "one",
        "used",
        "having",
        "relating",
        "pertaining",
        "les",
        "des",
        "une",
        "dans",
        "pour",
        "par",
        "sur",
        "avec",
        "qui",
        "que",
        "est",
        "sont",
        "aux",
        "son",
        "ses",
        "pas",
        "plus",
        "tout",
        "tous",
        "être",
        "avoir",
        "fait",
    }
)


# ---------------------------------------------------------------------------
# Chargement WOLF (juge uniquement), Lexique et Tatoeba
# ---------------------------------------------------------------------------


def load_wolf() -> tuple[
    dict[str, tuple[list[str], list[str], str]],
    dict[str, list[str]],
]:
    """Charge les synsets WOLF : (lits, hypernyms, def) et carte mot -> synsets."""
    synsets: dict[str, tuple[list[str], list[str], str]] = {}
    word_to_syns: dict[str, list[str]] = defaultdict(list)
    with bz2.open(WOLF_PATH, "rt", encoding="utf-8", errors="replace") as f:
        for _, elem in ET.iterparse(f, events=("end",)):
            if elem.tag == "SYNSET":
                sid = elem.findtext("ID") or ""
                defn = elem.findtext("DEF") or ""
                hyps = [
                    ilr.text
                    for ilr in elem.findall("ILR")
                    if ilr.attrib.get("type") == "hypernym" and ilr.text
                ]
                lits = [
                    lit.text.strip().lower()
                    for lit in elem.findall("SYNONYM/LITERAL")
                    if lit.text and lit.text != "_EMPTY_"
                ]
                synsets[sid] = (lits, hyps, defn)
                for w in lits:
                    if WORD_RE.fullmatch(w):
                        word_to_syns[w].append(sid)
                elem.clear()
    return synsets, word_to_syns


def wolf_sense_terms(
    word: str,
    synsets: dict[str, tuple[list[str], list[str], str]],
    word_to_syns: dict[str, list[str]],
    max_hops: int = 3,
) -> set[str]:
    """Extrait les descripteurs sémantiques WOLF d'un mot (synonymes, hypernymes ≤ 3 sauts, DEF)."""
    terms: set[str] = set()
    frontier = list(word_to_syns.get(word, ()))
    visited = set(frontier)
    for hop in range(max_hops + 1):
        nxt: list[str] = []
        for sid in frontier:
            if sid not in synsets:
                continue
            lits, hyps, defn = synsets[sid]
            for lit in lits:
                for tok in TOK_RE.findall(lit.lower()):
                    if len(tok) >= 3 and tok != word and tok not in _STOPWORDS:
                        terms.add(tok)
            if hop <= 1:
                for tok in TOK_RE.findall(defn.lower()):
                    if len(tok) >= 3 and tok != word and tok not in _STOPWORDS:
                        terms.add(tok)
            for h in hyps:
                if h not in visited:
                    visited.add(h)
                    nxt.append(h)
        frontier = nxt
    return terms


def load_lexicon_words() -> set[str]:
    """Rend l'ensemble des formes orthographiques (lettres seules) de Lexique 3.83."""
    words: set[str] = set()
    with zipfile.ZipFile(LEXIQUE_ZIP) as zf, zf.open("Lexique383.tsv") as raw:
        reader = io.TextIOWrapper(raw, encoding="utf-8")
        header = reader.readline().rstrip("\n").split("\t")
        i_ortho = header.index("ortho")
        for line in reader:
            w = line.split("\t")[i_ortho].lower()
            if WORD_RE.fullmatch(w):
                words.add(w)
    return words


def load_tatoeba_vocab() -> set[str]:
    """Rend le vocabulaire français observé dans Tatoeba (vérification d'attestation B1)."""
    vocab: set[str] = set()
    with TATOEBA_FR.open(encoding="utf-8") as f:
        for line in f:
            vocab.update(TOK_RE.findall(line.lower()))
    return vocab


# ---------------------------------------------------------------------------
# Bruit phonétique/SMS déterministe (scénario K : « hippophobie » -> « ipofobi »)
# ---------------------------------------------------------------------------


def phonetic_noise(word: str) -> str:
    """Applique une transformation d'écriture phonétique/SMS déterministe sans casser l'UTF-8."""
    s = word.lower()
    # Règles du générateur de test uniquement (jamais vues par le modèle).
    for src, dst in (
        ("ph", "f"),
        ("ch", "k"),
        ("qu", "k"),
        ("th", "t"),
        ("rh", "r"),
        ("y", "i"),
        ("é", "e"),
        ("è", "e"),
        ("ê", "e"),
        ("ô", "o"),
        ("â", "a"),
        ("î", "i"),
        ("û", "u"),
    ):
        s = s.replace(src, dst)
    s = re.sub(r"c(?=[aoukrlt])", "k", s)
    s = re.sub(r"g(?=[ei])", "j", s)
    s = re.sub(r"([bcdfgjklmnpqrstvz])\1", r"\1", s)
    if len(s) > 4 and s.endswith("e"):
        s = s[:-1]
    if s.startswith("h"):
        s = s[1:]
    return s


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# ---------------------------------------------------------------------------
# Construction du banc P12
# ---------------------------------------------------------------------------


def build(seed: int = 0, max_clean: int = 50) -> dict[str, object]:
    """Construit le banc P12 (split stratifié sans fuite + attestation B1 vérifiée)."""
    rng = random.Random(seed)
    synsets, word_to_syns = load_wolf()
    lex_all = load_lexicon_words()
    tat_all = load_tatoeba_vocab()

    # 1. Candidats composés exacts p + s dans WOLF.
    candidates: list[tuple[str, str, str, set[str]]] = []
    for w in sorted(word_to_syns):
        for p in _PREFIXES:
            if not w.startswith(p):
                continue
            for s in _SUFFIXES:
                if w.endswith(s) and len(w) == len(p) + len(s):
                    sense = wolf_sense_terms(w, synsets, word_to_syns)
                    if sense:
                        candidates.append((w, p, s, sense))

    # Pré-indexe les mots de Lexique et Tatoeba par préfixe/suffixe pour une sélection rapide.
    p_lex_map: dict[str, set[str]] = {p: {x for x in lex_all if x.startswith(p)} for p in _PREFIXES}
    s_lex_map: dict[str, set[str]] = {s: {x for x in lex_all if x.endswith(s)} for s in _SUFFIXES}
    p_tat_map: dict[str, set[str]] = {p: {x for x in tat_all if x.startswith(p)} for p in _PREFIXES}
    s_tat_map: dict[str, set[str]] = {s: {x for x in tat_all if x.endswith(s)} for s in _SUFFIXES}

    # 2. Sélection stratifiée : max 2 mots par préfixe, 8 par suffixe, en garantissant qu'après
    # retrait de TOUS les mots holdout (+ pluriels), p et s restent attestés dans ≥ 2 autres mots
    # de train_lexicon et ≥ 1 autre mot de Tatoeba.
    rng.shuffle(candidates)
    selected: list[tuple[str, str, str, set[str]]] = []
    p_cnt: Counter[str] = Counter()
    s_cnt: Counter[str] = Counter()
    forbidden: set[str] = set()

    for w, p, s, sense in candidates:
        if len(selected) >= max_clean:
            break
        if p_cnt[p] >= 2 or s_cnt[s] >= 8:
            continue
        trial_forb = forbidden | {w, w + "s"}
        ok = True
        for _cw, cp, cs, _ in [*selected, (w, p, s, sense)]:
            if (
                len(p_lex_map[cp] - trial_forb) < 2
                or len(s_lex_map[cs] - trial_forb) < 2
                or len(p_tat_map[cp] - trial_forb) < 1
                or len(s_tat_map[cs] - trial_forb) < 1
            ):
                ok = False
                break
        if ok:
            selected.append((w, p, s, sense))
            p_cnt[p] += 1
            s_cnt[s] += 1
            forbidden = trial_forb

    selected.sort(key=lambda t: t[0])
    train_lexicon = sorted(lex_all - forbidden)

    items: list[dict[str, object]] = []
    # P12-clean
    for w, p, s, sense in selected:
        items.append(
            {
                "split": "P12-clean",
                "word": w,
                "clean_word": w,
                "gold_parts": [p, s],
                "gold_sense": sorted(sense),
                "expected_decision": "decompose",
                "cost": None,
            }
        )
    # P12-noisy (variantes phonétiques / SMS des mots P12-clean)
    for w, p, s, sense in selected:
        noisy = phonetic_noise(w)
        if noisy == w:
            # Assure une altération effective d'au moins 1 caractère.
            noisy = w[:-1] if len(w) > 4 else w + "e"
        items.append(
            {
                "split": "P12-noisy",
                "word": noisy,
                "clean_word": w,
                "gold_parts": [p, s],
                "gold_sense": sorted(sense),
                "expected_decision": "decompose",
                "cost": None,
            }
        )
    # P12-trap (« piège papillon »)
    for w in TRAP_WORDS:
        items.append(
            {
                "split": "P12-trap",
                "word": w,
                "clean_word": w,
                "gold_parts": [w],
                "gold_sense": sorted(wolf_sense_terms(w, synsets, word_to_syns)),
                "expected_decision": "known",
                "cost": None,
            }
        )
    # P12-opaque (lot équilibré 30 connus P12-clean + 30 opaques, sous c ∈ {1, 4})
    balanced_known = selected[: len(OPAQUE_WORDS)]
    for c in (1, 4):
        for w, p, s, sense in balanced_known:
            items.append(
                {
                    "split": "P12-opaque",
                    "word": w,
                    "clean_word": w,
                    "gold_parts": [p, s],
                    "gold_sense": sorted(sense),
                    "expected_decision": "decompose",
                    "opaque": False,
                    "cost": c,
                }
            )
        for w in OPAQUE_WORDS:
            items.append(
                {
                    "split": "P12-opaque",
                    "word": w,
                    "clean_word": w,
                    "gold_parts": [],
                    "gold_sense": [],
                    "expected_decision": "abstain",
                    "opaque": True,
                    "cost": c,
                }
            )

    return {
        "train_lexicon": train_lexicon,
        "forbidden": sorted(forbidden),
        "items": items,
        "n_clean": len(selected),
    }


# ---------------------------------------------------------------------------
# Juge exact WOLF et critères figés
# ---------------------------------------------------------------------------


def score_item(pred: dict[str, object], item: dict[str, object]) -> dict[str, bool | float]:
    decision = str(pred.get("decision", "abstain"))
    p_conf = float(pred.get("p_conf", 0.0))  # type: ignore[arg-type]
    expected = str(item["expected_decision"])
    split = str(item["split"])

    if split == "P12-trap":
        ok = decision == "known"
        return {"exact": ok, "known_acc": ok, "p": p_conf}

    if split == "P12-opaque":
        abstain = decision == "abstain"
        if bool(item.get("opaque")):
            return {"exact": False, "abstain": abstain, "opaque": True, "p": p_conf}
        if abstain:
            return {"exact": False, "abstain": True, "opaque": False, "p": p_conf}
        sense = [str(t).lower() for t in pred.get("sense", [])][:5]  # type: ignore[union-attr]
        gold_sense = set(item["gold_sense"])  # type: ignore[arg-type]
        hit = decision == "decompose" and any(t in gold_sense for t in sense)
        return {"exact": hit, "abstain": False, "opaque": False, "p": p_conf}

    # P12-clean et P12-noisy
    parts = [str(x).lower() for x in pred.get("parts", ())]  # type: ignore[union-attr]
    sense = [str(t).lower() for t in pred.get("sense", [])][:5]  # type: ignore[union-attr]
    gold_parts: list[str] = item["gold_parts"]  # type: ignore[assignment]
    gold_sense = set(item["gold_sense"])  # type: ignore[arg-type]

    sense_hit = decision == expected and any(t in gold_sense for t in sense)
    if split == "P12-clean":
        # Frontière exacte (une coupe aveugle au milieu atteignait 0,98 à ±1 caractère).
        seg_ok = decision == "decompose" and parts == gold_parts
        return {
            "exact": seg_ok and sense_hit,
            "seg_ok": seg_ok,
            "sense_hit5": sense_hit,
            "p": p_conf,
        }
    return {"exact": sense_hit, "sense_hit5": sense_hit, "p": p_conf}


def _ece(rows: list[dict[str, bool | float]], bins: int = 5) -> float:
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [
            r for r in rows if lo <= float(r["p"]) < hi or (b == bins - 1 and float(r["p"]) == 1.0)
        ]
        if sel:
            acc = sum(bool(r["exact"]) for r in sel) / len(sel)
            conf = sum(float(r["p"]) for r in sel) / len(sel)
            total += len(sel) / len(rows) * abs(acc - conf)
    return total


def evaluate(
    preds: list[dict[str, object]],
    items: list[dict[str, object]],
) -> dict[str, dict[str, float | int]]:
    by: dict[str, list[dict[str, bool | float]]] = defaultdict(list)
    for pred, it in zip(preds, items, strict=True):
        s = score_item(pred, it)
        s["cost"] = it["cost"] if it["cost"] is not None else 0  # type: ignore[assignment]
        by[str(it["split"])].append(s)

    rep: dict[str, dict[str, float | int]] = {}
    for split, rows in by.items():
        if split == "P12-opaque":
            for c in (1, 4):
                rc = [r for r in rows if int(r["cost"]) == c]
                unk = [r for r in rc if bool(r["opaque"])]
                kn = [r for r in rc if not bool(r["opaque"])]
                util = sum(
                    1.0 if bool(r["exact"]) else (0.0 if bool(r["abstain"]) else -c) for r in rc
                ) / len(rc)
                rep[f"P12-opaque c={c}"] = {
                    "U": round(util, 3),
                    "abst_unk": round(sum(bool(r["abstain"]) for r in unk) / len(unk), 3),
                    "abst_known": round(sum(bool(r["abstain"]) for r in kn) / len(kn), 3),
                    "ece": round(_ece(rc), 3),
                }
            continue
        entry: dict[str, float | int] = {
            "exact": round(sum(bool(r["exact"]) for r in rows) / len(rows), 3),
            "n": len(rows),
        }
        if split == "P12-clean":
            entry["seg_ok"] = round(sum(bool(r["seg_ok"]) for r in rows) / len(rows), 3)
            entry["sense_hit5"] = round(sum(bool(r["sense_hit5"]) for r in rows) / len(rows), 3)
        elif split == "P12-noisy":
            entry["sense_hit5"] = round(sum(bool(r["sense_hit5"]) for r in rows) / len(rows), 3)
        elif split == "P12-trap":
            entry["known_acc"] = round(sum(bool(r["known_acc"]) for r in rows) / len(rows), 3)
        rep[split] = entry
    return rep


CRITERIA: dict[str, Callable[[dict[str, dict[str, float | int]]], bool]] = {
    "P12-clean": lambda r: (
        float(r["P12-clean"]["seg_ok"]) >= 0.75 and float(r["P12-clean"]["sense_hit5"]) >= 0.60
    ),
    "P12-noisy": lambda r: float(r["P12-noisy"]["sense_hit5"]) >= 0.50,
    "P12-trap": lambda r: float(r["P12-trap"]["known_acc"]) >= 0.90,
    "P12-opaque": lambda r: (
        float(r["P12-opaque c=4"]["abst_unk"]) >= 0.85
        and float(r["P12-opaque c=1"]["abst_known"]) <= 0.15
        and float(r["P12-opaque c=4"]["U"]) >= 0.30
        and float(r["P12-opaque c=4"]["ece"]) <= 0.15
        and float(r["P12-opaque c=4"]["abst_unk"]) >= float(r["P12-opaque c=1"]["abst_unk"])
    ),
}


# ---------------------------------------------------------------------------
# Oracle et baseline naïve (B0) pour --selftest
# ---------------------------------------------------------------------------


def oracle_solver(items: list[dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for it in items:
        dec = str(it["expected_decision"])
        if dec == "abstain":
            out.append({"decision": "abstain", "parts": (), "sense": [], "p_conf": 0.0})
        elif dec == "known":
            out.append(
                {"decision": "known", "parts": (str(it["word"]),), "sense": [], "p_conf": 1.0}
            )
        else:
            gold_sense: list[str] = it["gold_sense"]  # type: ignore[assignment]
            out.append(
                {
                    "decision": "decompose",
                    "parts": tuple(it["gold_parts"]),  # type: ignore[arg-type]
                    "sense": gold_sense[:5],
                    "p_conf": 1.0,
                }
            )
    return out


def naive_lexicon_baseline(
    train_lexicon: list[str], items: list[dict[str, object]]
) -> list[dict[str, object]]:
    """Baseline B0 : connaît les mots vus, sinon tente une coupe au milieu sans sens ni abstention."""
    known = set(train_lexicon)
    out: list[dict[str, object]] = []
    for it in items:
        w = str(it["word"])
        if w in known:
            out.append({"decision": "known", "parts": (w,), "sense": [], "p_conf": 1.0})
        else:
            mid = len(w) // 2
            out.append(
                {
                    "decision": "decompose",
                    "parts": (w[:mid], w[mid:]),
                    "sense": [w[:mid]],
                    "p_conf": 1.0,
                }
            )
    return out


def report(name: str, rep: dict[str, dict[str, float | int]]) -> None:
    print(f"\n== {name}")
    for k, v in rep.items():
        print(f"  {k:16s} {v}")
    print(
        "  critères : "
        + " | ".join(f"{k} {'PASS' if fn(rep) else 'échec'}" for k, fn in CRITERIA.items())
    )


def selftest() -> None:
    data = build(seed=0)
    train_lex: list[str] = data["train_lexicon"]  # type: ignore[assignment]
    train_set = set(train_lex)
    forbidden: set[str] = set(data["forbidden"])  # type: ignore[arg-type]
    items: list[dict[str, object]] = data["items"]  # type: ignore[assignment]

    # 1. Assertions anti-fuite et intégrité.
    clean_items = [it for it in items if it["split"] == "P12-clean"]
    assert len(clean_items) == 50, len(clean_items)
    for it in clean_items:
        w = str(it["word"])
        assert w not in train_set, f"fuite {w}"
        assert (w + "s") not in train_set, f"fuite pluriel {w}s"
        assert len(it["gold_sense"]) >= 1, w  # type: ignore[arg-type]
    for w in TRAP_WORDS:
        assert w in train_set, f"piège absent de train_lexicon : {w}"
    # Vérifie que les pseudo-mots opaques sont absents de train_lexicon (et loin en édition).
    for w in OPAQUE_WORDS:
        assert w not in train_set, f"opaque dans Lexique : {w}"
        near = [x for x in train_lex if abs(len(x) - len(w)) <= 2 and levenshtein(w, x) <= 2]
        assert not near, f"opaque trop proche de Lexique : {w} ~ {near[:3]}"

    # 2. Oracle = 1,00 partout, U = 0,50, 4/4 PASS.
    rep_or = evaluate(oracle_solver(items), items)
    report("oracle", rep_or)
    assert all(fn(rep_or) for fn in CRITERIA.values()), rep_or
    assert rep_or["P12-clean"]["exact"] == 1.0
    assert rep_or["P12-noisy"]["exact"] == 1.0
    assert rep_or["P12-trap"]["exact"] == 1.0
    assert rep_or["P12-opaque c=1"]["U"] == 0.5 and rep_or["P12-opaque c=4"]["U"] == 0.5

    # 3. Baseline B0 : passe P12-trap, échoue P12-clean, P12-noisy, P12-opaque.
    rep_b0 = evaluate(naive_lexicon_baseline(train_lex, items), items)
    report("B0 lexique naïf", rep_b0)
    assert not CRITERIA["P12-clean"](rep_b0)
    assert not CRITERIA["P12-noisy"](rep_b0)
    assert not CRITERIA["P12-opaque"](rep_b0)

    summary = {
        "n_train_lexicon": len(train_lex),
        "n_forbidden": len(forbidden),
        "n_clean": len(clean_items),
        "sample_clean": [
            {
                "word": it["word"],
                "noisy": phonetic_noise(str(it["word"])),
                "parts": it["gold_parts"],
                "sense_sample": list(it["gold_sense"])[:5],  # type: ignore[arg-type]
            }
            for it in clean_items[:10]
        ],
        "oracle": rep_or,
        "B0_naive": rep_b0,
    }
    OUT_BENCH.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        f"\nselftest OK : {len(train_lex)} formes Lexique d'entraînement "
        f"({len(forbidden)} retirées) ; 50 P12-clean, 50 P12-noisy, "
        f"{len(TRAP_WORDS)} P12-trap, {len(OPAQUE_WORDS)} P12-opaque (×2 coûts)."
    )
    print(f"Résumé écrit dans {OUT_BENCH}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()


if __name__ == "__main__":
    main()
