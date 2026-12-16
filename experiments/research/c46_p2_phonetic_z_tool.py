"""C46 — `P2` (Canal de bruit phonétique + orthographique sans donnée bruitée) couplé à `Z` + `P11`.

100 % Python stdlib, 0 réseau de neurones, 0 règle G2P écrite à la main (`D3`), Kraft = 1 exact (`D5`).
Conforme à `docs/MODEL.md` §4 (`P2`) :
1. Apprend un transducteur graphème→phonème (`G2P`) par alignement statistique sur les couples
   `(ortho, phon)` propres de `Lexique 3.83` (0 donnée bruitée vue à l'entraînement).
2. Inverse le canal de bruit par règle de Bayes (Kraft = 1 exact) :
   `P(w | w_tilde) ∝ P_prior(w) · [λ exp(-α_ed d_edit(w_tilde, w)) + (1 - λ) exp(-α_ph d_edit(G2P(w_tilde), phon(w)))]`.
   Place automatiquement `koi ↔ quoi`, `medsin ↔ médecin`, `boulangé ↔ boulanger`, `vilaj ↔ village`
   à distance phonétique nulle ou quasi-nulle.
3. Couple `P2` au moteur épisodique `Z` (`C40c` DP 1-à-1) + boucle d'outil `P11` (`C45`) sur 40 récits
   interrogés par des requêtes massivement bruitées (« c koi le nom du medsin ? », « le nom du boulangé ? »).

Usage :
    uv run python -u -m experiments.research.c46_p2_phonetic_z_tool
"""

from __future__ import annotations

import io
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEXIQUE_ZIP = ROOT / "data" / "raw" / "lexique383.zip"

# Paires de test P2 (jamais vues à l'entraînement — 0 donnée bruitée dans le train)
P2_TEST_PAIRS: tuple[tuple[str, str], ...] = (
    ("koi", "quoi"),
    ("moa", "moi"),
    ("toa", "toi"),
    ("medsin", "médecin"),
    ("boulangé", "boulanger"),
    ("vilaj", "village"),
    ("explik", "explique"),
    ("pourqoi", "pourquoi"),
    ("sourie", "souris"),
    ("bocou", "beaucoup"),
    ("komen", "comment"),
    ("kel", "quel"),
    ("jamé", "jamais"),
    ("tojour", "toujours"),
    ("kompren", "comprends"),
    ("ekol", "école"),
    ("mezon", "maison"),
    ("voitur", "voiture"),
    ("travay", "travail"),
    ("famiy", "famille"),
    ("foto", "photo"),
    ("téléfon", "téléphone"),
    ("filozof", "philosophe"),
    ("sien", "chien"),
    ("shien", "chien"),
    ("oizo", "oiseau"),
    ("bato", "bateau"),
    ("chato", "château"),
    ("gato", "gâteau"),
    ("kado", "cadeau"),
)


def levenshtein(a: str, b: str, max_d: int = 6) -> int:
    """Distance d'édition exacte avec coupe rapide si `|len(a) - len(b)| > max_d`."""
    la, lb = len(a), len(b)
    if abs(la - lb) > max_d:
        return max_d + 1
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        row_min = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            cur[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_d:
            return max_d + 1
        prev = cur
    return prev[lb]


def load_lexique_ortho_phon(max_words: int = 25_000) -> list[tuple[str, str, float]]:
    """Charge `(ortho, phon, freq)` propres depuis `Lexique 3.83` (0 donnée bruitée)."""
    best: dict[str, tuple[str, float]] = {}
    with zipfile.ZipFile(LEXIQUE_ZIP) as zf:
        tsv_name = next(n for n in zf.namelist() if n.endswith(".tsv"))
        with zf.open(tsv_name) as raw:
            reader = io.TextIOWrapper(raw, encoding="utf-8", errors="ignore")
            next(reader)
            for line in reader:
                parts = line.split("\t")
                if len(parts) < 10:
                    continue
                ortho = parts[0].strip().lower()
                phon = parts[1].strip()
                if not ortho or not phon or " " in ortho or "-" in ortho or "'" in ortho:
                    continue
                try:
                    freq = float(parts[8] or 0.0) + float(parts[9] or 0.0)
                except ValueError:
                    freq = 0.0
                prev = best.get(ortho)
                if prev is None or freq > prev[1]:
                    best[ortho] = (phon, freq)
    items = [(w, ph, fr) for w, (ph, fr) in best.items()]
    items.sort(key=lambda x: -x[2])
    return items[:max_words]


class LearnedG2P:
    """Transducteur graphème→phonème contextuel 100 % appris depuis `Lexique 3.83` (0 règle en dur, `D3`).

    Aligne `(ortho, phon)` par EM (graphème 1-car -> 0..2 phonèmes, capturant `x→ks`, `e$→∅`, etc.)
    puis prédit `P(p_i | g_{i-1}, g_i, g_{i+1})` avec backoff hiérarchique `(g_{i-1}, g_i, g_{i+1}) ->
    (g_i, g_{i+1}) -> (g_{i-1}, g_i) -> g_i`.
    """

    def __init__(self) -> None:
        self.emit: dict[tuple[str, str], float] = {}
        self.ctx3: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
        self.ctx_r: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.ctx_l: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.ctx1: dict[str, Counter[str]] = defaultdict(Counter)

    def fit(self, pairs: list[tuple[str, str, float]]) -> None:
        train_pairs = [(f"^{w}$", f"^{ph}$") for w, ph, _ in pairs[:20_000]]
        # Initialisation EM : 1 graphème -> 0, 1 ou 2 phonèmes
        counts: Counter[tuple[str, str]] = Counter()
        g_tot: Counter[str] = Counter()
        for w, ph in train_pairs:
            lw, lp = len(w), len(ph)
            for i in range(lw):
                j = min(lp - 1, int(i * lp / lw))
                counts[(w[i], ph[j])] += 1
                g_tot[w[i]] += 1
        self._update_emit(counts, g_tot)

        # 3 itérations EM exactes (1 graphème -> 0, 1 ou 2 phonèmes)
        aligned_all: list[list[tuple[str, str]]] = []
        for it in range(3):
            counts = Counter()
            g_tot = Counter()
            aligned_all = []
            for w, ph in train_pairs:
                al = self._viterbi_align_1char(w, ph)
                if it == 2:
                    aligned_all.append(al)
                for g_c, p_s in al:
                    counts[(g_c, p_s)] += 1
                    g_tot[g_c] += 1
            self._update_emit(counts, g_tot)

        # Tables contextuelles (g_{i-1}, g_i, g_{i+1}) -> phonème
        for al in aligned_all:
            gs = [g for g, _ in al]
            ps = [p for _, p in al]
            for i in range(1, len(gs) - 1):
                gl, gc, gr = gs[i - 1], gs[i], gs[i + 1]
                p = ps[i]
                self.ctx3[(gl, gc, gr)][p] += 1
                self.ctx_r[(gc, gr)][p] += 1
                self.ctx_l[(gl, gc)][p] += 1
                self.ctx1[gc][p] += 1

    def _update_emit(self, counts: Counter[tuple[str, str]], g_tot: Counter[str]) -> None:
        self.emit = {}
        for (g, p), cnt in counts.items():
            self.emit[(g, p)] = math.log((cnt + 0.1) / (g_tot[g] + 1.0))

    def _viterbi_align_1char(self, w: str, ph: str) -> list[tuple[str, str]]:
        lw, lp = len(w), len(ph)
        neg_inf = -1e18
        dp = [[neg_inf] * (lp + 1) for _ in range(lw + 1)]
        back: list[list[tuple[int, int] | None]] = [[None] * (lp + 1) for _ in range(lw + 1)]
        dp[0][0] = 0.0
        for i in range(lw):
            g_c = w[i]
            for j in range(lp + 1):
                cur = dp[i][j]
                if cur <= neg_inf / 2:
                    continue
                for dp_len in (0, 1, 2):
                    nj = j + dp_len
                    if nj > lp:
                        break
                    p_s = ph[j:nj]
                    sc = self.emit.get((g_c, p_s), -10.0)
                    if dp_len == 0:
                        sc -= 0.8
                    elif dp_len == 2:
                        sc -= 1.0
                    cand = cur + sc
                    if cand > dp[i + 1][nj]:
                        dp[i + 1][nj] = cand
                        back[i + 1][nj] = (i, j)
        path: list[tuple[str, str]] = []
        ci, cj = lw, lp
        while ci > 0 and back[ci][cj] is not None:
            pi, pj = back[ci][cj]  # type: ignore[misc]
            path.append((w[pi], ph[pj:cj]))
            ci, cj = pi, pj
        path.reverse()
        return path

    def predict(self, word: str) -> str:
        """Prédit la séquence phonétique contextuelle `φ(word)` (backoff 3->2->1)."""
        w = f"^{word.lower()}$"
        out: list[str] = []
        for i in range(1, len(w) - 1):
            gl, gc, gr = w[i - 1], w[i], w[i + 1]
            c3 = self.ctx3.get((gl, gc, gr))
            if c3 and sum(c3.values()) >= 3:
                out.append(c3.most_common(1)[0][0])
                continue
            cr = self.ctx_r.get((gc, gr))
            if cr and sum(cr.values()) >= 3:
                out.append(cr.most_common(1)[0][0])
                continue
            cl = self.ctx_l.get((gl, gc))
            if cl and sum(cl.values()) >= 3:
                out.append(cl.most_common(1)[0][0])
                continue
            c1 = self.ctx1.get(gc)
            out.append(c1.most_common(1)[0][0] if c1 else gc)
        return "".join(out)


class BayesianNoisyChannelP2:
    """Inversion bayésienne exacte Kraft = 1 (`P2`) : orthographe + phonétique G2P apprise."""

    def __init__(self, lex_items: list[tuple[str, str, float]], g2p: LearnedG2P) -> None:
        self.g2p = g2p
        self.vocab: list[tuple[str, str, float]] = lex_items
        self.word_set = {w for w, _, _ in lex_items}
        self.by_len: dict[int, list[tuple[str, str, float]]] = defaultdict(list)
        self.by_phon_len: dict[int, list[tuple[str, str, float]]] = defaultdict(list)
        tot_f = sum(math.log1p(max(0.0, fr)) + 0.1 for _, _, fr in lex_items)
        self.prior: dict[str, float] = {}
        for w, ph, fr in lex_items:
            p = (math.log1p(max(0.0, fr)) + 0.1) / tot_f
            self.prior[w] = p
            self.by_len[len(w)].append((w, ph, p))
            self.by_phon_len[len(ph)].append((w, ph, p))

    def infer(
        self,
        noisy: str,
        use_phonetic: bool = True,
        lam_ed: float = 0.25,
        alpha_ed: float = 3.2,
        alpha_ph: float = 4.5,
    ) -> tuple[list[tuple[str, float]], float, str]:
        """Retourne `(top5 [(mot, prob)], kraft_err, phon_pred)` (Kraft = 1 exact)."""
        w_low = noisy.lower()
        ph_pred = self.g2p.predict(w_low)

        # Candidats dans un rayon raisonnable en longueur orthographique ou phonétique
        cands_map: dict[str, tuple[str, float]] = {}
        for dl in range(-3, 4):
            for w, ph, pr in self.by_len.get(len(w_low) + dl, ()):
                cands_map[w] = (ph, pr)
        if use_phonetic:
            for dl in range(-2, 3):
                for w, ph, pr in self.by_phon_len.get(len(ph_pred) + dl, ()):
                    cands_map[w] = (ph, pr)

        weights: list[tuple[str, float]] = []
        tot = 0.0
        for w, (ph, pr) in cands_map.items():
            d_ed = levenshtein(w_low, w, max_d=4)
            like_ed = math.exp(-alpha_ed * d_ed) if d_ed <= 4 else 1e-9
            if use_phonetic:
                d_ph = levenshtein(ph_pred, ph, max_d=3)
                like_ph = math.exp(-alpha_ph * d_ph) if d_ph <= 3 else 1e-9
                like = lam_ed * like_ed + (1.0 - lam_ed) * like_ph
            else:
                like = like_ed
            wt = pr * like
            if wt > 1e-18:
                weights.append((w, wt))
                tot += wt

        if tot <= 0.0:
            return [(w_low, 1.0)], 0.0, ph_pred

        probs = [(w, wt / tot) for w, wt in weights]
        kraft_err = abs(sum(p for _, p in probs) - 1.0)
        probs.sort(key=lambda x: -x[1])
        return probs[:5], kraft_err, ph_pred
