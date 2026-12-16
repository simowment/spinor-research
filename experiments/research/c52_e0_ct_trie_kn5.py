"""C52 — Tour 21 (Neon), Étapes `E0.0` (Sonde `C44`) + `E0.1` (Trie Préfixe-Clos Canonique + `Engram KN5`).

100 % Python stdlib, 0 réseau de neurones, 100 % données réelles (`data/derived/oracle/test.txt`),
Kraft = 1 exact sur les octets UTF-8 bruts (`D5`), zéro règle linguistique (`D3`).

Implémente littéralement `outputs/reponse_tour21_neon.md` (§2.1, §2.3 & §4 `E0.0`/`E0.1`) :
1. **`E0.0` — Sonde de diagnostic `C44`** : décompose exactement l'entropie par octet de l'encodage
   `C44` (séparateurs + mots minuscules `|V| = 16 384` + OOV caractère + casse) sur `test.txt` (`20k`
   et `256 Ko`) en `(H_in_vocab, H_OOV_esc, H_OOV_char, H_sep, H_case)` et vérifie si
   `H_OOV + H_sep + H_case >= 0,12` bpc.
2. **`E0.1` — Trie Préfixe-Clos Canonique `T_V` (`|V| = 16 384`, 0 % OOV) + `Engram KN5` canonique** :
   - Construit `V ⊂ Σ+` initialisé aux `256` octets bruts (`0 %` OOV, ponctuation, casse, UTF-8 et
     `<EOS>` unifiés) par extensions gloutonnes préfixe-closes `(w, b) -> w·b` maximisant le gain MDL.
   - Vérifie la **bijection canonique exacte** `τ: Σ* -> L(V)` sur 100 % de `test.txt` (`256 Ko`),
     ainsi que la propriété canonique `v_t · b_1(v_{t+1}) ∉ V`.
   - Évalue `Engram KN5` canonique (renormalisé sur `A(v_{t-1})` par `Z_cont(b)` précalculé, `O(1)` par
     pas, Kraft = 1 exact vérifié) sur `20k` et `256 Ko` de `test.txt` (comparé à `C44 Engram KN4 = 1,4324`).

Usage :
    uv run python -u -m experiments.research.c52_e0_ct_trie_kn5
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "derived" / "oracle"
TRAIN_PATH = DATA_DIR / "train.txt"
TEST_PATH = DATA_DIR / "test.txt"
OUT_PATH = ROOT / "experiments" / "research" / "results" / "c52_e0_ct_trie_kn5.json"

EOS_ID = 0  # ID réservé pour <EOS> (hors des 256 octets 1..256)


# ---------------------------------------------------------------------------
# 1. E0.0 — Sonde de diagnostic exacte sur la décomposition C44
# ---------------------------------------------------------------------------


def run_e0_0_c44_probe(train_bytes: bytes, test_20k: bytes, test_256k: bytes) -> dict[str, object]:
    """Décompose l'entropie par octet de la représentation `C44` (mots minuscules + OOV + sep + casse)."""
    # Séparateurs C40c/C44 appris sur train (octets non-lettres les plus fréquents)
    seps = {
        ord(c) for c in (" ", "!", "+", ",", ".", ":", "=", "?", "[", "\n", "'", "-", "(", ")", '"')
    }

    def seg_c44(raw: bytes) -> list[tuple[bool, bytes]]:
        out: list[tuple[bool, bytes]] = []
        i = 0
        n = len(raw)
        while i < n:
            if raw[i] in seps:
                j = i + 1
                while j < n and raw[j] in seps:
                    j += 1
                out.append((True, raw[i:j]))
                i = j
            else:
                j = i + 1
                while j < n and raw[j] not in seps:
                    j += 1
                out.append((False, raw[i:j]))
                i = j
        return out

    # Entraînement rapide sur 6 Mo de train (même échelle que C40c/C44 pour le vocabulaire/stats)
    alt_tr = seg_c44(train_bytes[:6_000_000])
    word_cnt: Counter[bytes] = Counter()
    sep_cnt: Counter[bytes] = Counter()
    case_cnt: dict[bytes, Counter[int]] = defaultdict(Counter)
    char_bi: dict[int, Counter[int]] = defaultdict(Counter)
    char_bi_tot: Counter[int] = Counter()

    for is_s, ch in alt_tr:
        if is_s:
            sep_cnt[ch] += 1
        else:
            low = ch.lower()
            word_cnt[low] += 1
            # 0 = lower, 1 = Title, 2 = UPPER/other
            if ch == low:
                ck = 0
            elif ch == low[:1].upper() + low[1:]:
                ck = 1
            else:
                ck = 2
            case_cnt[low][ck] += 1
            prev_b = 256
            for b in ch:
                char_bi[prev_b][b] += 1
                char_bi_tot[prev_b] += 1
                prev_b = b
            char_bi[prev_b][257] += 1
            char_bi_tot[prev_b] += 1

    vocab = {w for w, _ in word_cnt.most_common(16_384)}
    tot_w = sum(word_cnt.values())
    tot_sep = sum(sep_cnt.values())
    oov_tr = sum(c for w, c in word_cnt.items() if w not in vocab)
    p_oov_base = (oov_tr + 1.0) / (tot_w + 2.0)

    def probe_split(raw: bytes) -> dict[str, float]:
        alt = seg_c44(raw)
        n_b = len(raw)
        b_in_vocab = 0.0
        b_oov_esc = 0.0
        b_oov_char = 0.0
        b_sep = 0.0
        b_case = 0.0
        n_words = 0
        n_oov = 0
        for is_s, ch in alt:
            if is_s:
                p_s = (sep_cnt.get(ch, 0) + 0.5) / (tot_sep + 0.5 * (len(sep_cnt) + 1))
                b_sep -= math.log2(p_s)
            else:
                n_words += 1
                low = ch.lower()
                if low in vocab:
                    p_w = (word_cnt[low] + 0.5) / (tot_w + 0.5 * (len(vocab) + 1))
                    b_in_vocab -= math.log2(p_w)
                    ck = 0 if ch == low else (1 if ch == low[:1].upper() + low[1:] else 2)
                    cc = case_cnt[low]
                    p_c = (cc.get(ck, 0) + 0.2) / (sum(cc.values()) + 0.6)
                    b_case -= math.log2(p_c)
                else:
                    n_oov += 1
                    b_oov_esc -= math.log2(p_oov_base)
                    prev_b = 256
                    for b in ch:
                        p_ch = (char_bi[prev_b].get(b, 0) + 0.2) / (char_bi_tot[prev_b] + 0.2 * 258)
                        b_oov_char -= math.log2(p_ch)
                        prev_b = b
                    p_end = (char_bi[prev_b].get(257, 0) + 0.2) / (char_bi_tot[prev_b] + 0.2 * 258)
                    b_oov_char -= math.log2(p_end)

        h_oov = (b_oov_esc + b_oov_char) / n_b
        h_sep = b_sep / n_b
        h_case = b_case / n_b
        return {
            "taux_OOV_mots": round(n_oov / max(1, n_words), 4),
            "H_in_vocab_unigram": round(b_in_vocab / n_b, 4),
            "H_OOV_esc": round(b_oov_esc / n_b, 4),
            "H_OOV_char": round(b_oov_char / n_b, 4),
            "H_sep": round(h_sep, 4),
            "H_case": round(h_case, 4),
            "H_OOV_plus_sep_plus_case": round(h_oov + h_sep + h_case, 4),
        }

    p20 = probe_split(test_20k)
    p256 = probe_split(test_256k)
    return {
        "test_20k": p20,
        "test_256k": p256,
        "hypothese_E0_0_validee": p20["H_OOV_plus_sep_plus_case"] >= 0.12
        and p256["H_OOV_plus_sep_plus_case"] >= 0.12,
    }


# ---------------------------------------------------------------------------
# 2. E0.1 — Trie Préfixe-Clos Canonique T_V (bijection exacte Σ* -> L(V))
# ---------------------------------------------------------------------------


class CanonicalPrefixTrie:
    """Trie préfixe-clos `V ⊂ Σ+` (`Σ ⊂ V`, `0 %` OOV) garantissant la bijection canonique `τ`."""

    def __init__(self, target_vocab_size: int = 16_384) -> None:
        self.target_vocab_size = target_vocab_size
        # ID 0 = <EOS>, IDs 1..256 = les 256 octets bruts
        self.id2bytes: list[bytes] = [b""] + [bytes([b]) for b in range(256)]
        self.bytes2id: dict[bytes, int] = {bytes([b]): b + 1 for b in range(256)}
        # Arbre de transition : children[node_id][byte] = child_id
        self.children: list[dict[int, int]] = [{} for _ in range(257)]
        for b in range(256):
            self.children[0][b] = b + 1
        self.first_byte: list[int] = [-1, *range(256)]
        # Masque canonique : forbidden_first_bytes[v_id] = frozenset des octets b tels que v·b ∈ V
        self.forbidden_first_bytes: list[frozenset[int]] = []

    def fit_mdl(self, sample_bytes: bytes, max_len: int = 16) -> None:
        """Construit `V` préfixe-clos (`|V| = target_vocab_size`) par extension MDL de 1 octet."""
        # Collecte rapide des sous-chaînes fréquentes (jusqu'à max_len) par croissance niveau par niveau
        n = len(sample_bytes)
        b_counts = Counter(sample_bytes)
        p_byte = {b: (c + 1.0) / (n + 256.0) for b, c in b_counts.items()}

        # On fait croître le trie par vagues (chaque vague compte les extensions de 1 octet des feuilles)
        cur_positions: dict[int, list[int]] = defaultdict(list)
        # Échantillonnage dense sur les 4 premiers Mo pour construire le trie en ~5 s CPU
        work = sample_bytes[:4_000_000]
        nw = len(work)

        # Comptage rapide des n-grammes d'octets par balayage de longueurs 2..10 sur segments fréquents
        # Étape 1 : compter toutes les paires d'octets, puis étendre uniquement les préfixes déjà dans V
        # Garantit strictement la clôture préfixe : w·b n'est candidat que si w ∈ V !
        v_bytes: set[bytes] = {bytes([b]) for b in range(256)}
        # Représente la séquence actuelle encodée par le trie courant
        while len(self.id2bytes) < self.target_vocab_size:
            # Encodage glouton courant + comptage des extensions 1-octet (v_id, next_byte)
            ext_cnt: Counter[tuple[int, int]] = Counter()
            parent_cnt: Counter[int] = Counter()
            i = 0
            children = self.children
            while i < nw:
                node = 0
                j = i
                while j < nw:
                    nxt = children[node].get(work[j])
                    if nxt is None:
                        break
                    node = nxt
                    j += 1
                parent_cnt[node] += 1
                if j < nw and (j - i) < max_len:
                    ext_cnt[(node, work[j])] += 1
                i = j

            # Score MDL exact §2.1 : c(w·b) * log2(c(w·b) / (c(w) * p(b))) - L_desc
            scored: list[tuple[float, int, int]] = []
            for (pid, nb), cnt in ext_cnt.items():
                if cnt < 4:
                    continue
                cand = self.id2bytes[pid] + bytes([nb])
                if cand in v_bytes:
                    continue
                pw = parent_cnt[pid]
                pb = p_byte.get(nb, 1.0 / (n + 256.0))
                ratio = cnt / max(1e-12, pw * pb)
                if ratio <= 1.0:
                    continue
                gain = cnt * math.log2(ratio) - 16.0
                if gain > 0.0:
                    scored.append((gain, pid, nb))

            if not scored:
                break
            scored.sort(key=lambda x: -x[0])
            # Ajoute un lot par vague (respecte la clôture préfixe car chaque pid est déjà dans V !)
            need = self.target_vocab_size - len(self.id2bytes)
            batch = min(need, max(512, need // 3))
            added = 0
            for _, pid, nb in scored[:batch]:
                cand = self.id2bytes[pid] + bytes([nb])
                if cand in v_bytes:
                    continue
                new_id = len(self.id2bytes)
                self.id2bytes.append(cand)
                self.bytes2id[cand] = new_id
                self.children.append({})
                self.children[pid][nb] = new_id
                self.first_byte.append(cand[0])
                v_bytes.add(cand)
                added += 1
            if added == 0:
                break

        # Précalcule le masque canonique exact : pour chaque v ∈ V, quels octets b vérifient v·b ∈ V
        self.forbidden_first_bytes = [frozenset(ch.keys()) for ch in self.children]
        self.forbidden_first_bytes[0] = frozenset()  # Après <BOS>, tout est autorisé
        del cur_positions

    def encode(self, raw: bytes) -> list[int]:
        """Segmentation gloutonne la plus longue à gauche `τ(raw)` (bijection exacte sur `L(V)`)."""
        out: list[int] = []
        i = 0
        n = len(raw)
        children = self.children
        while i < n:
            node = 0
            while i < n:
                nxt = children[node].get(raw[i])
                if nxt is None:
                    break
                node = nxt
                i += 1
            out.append(node)
        return out

    def decode(self, ids: list[int]) -> bytes:
        """Inverse exact `τ^{-1}`."""
        return b"".join(self.id2bytes[i] for i in ids if i != EOS_ID)

    def verify_canonical_bijection(self, raw: bytes) -> tuple[bool, bool, int]:
        """Vérifie (roundtrip exact, propriété canonique `v_t·b_1(v_{t+1}) ∉ V`, nb_tokens)."""
        ids = self.encode(raw)
        roundtrip_ok = self.decode(ids) == raw
        canon_ok = True
        for t in range(len(ids) - 1):
            fb = self.first_byte[ids[t + 1]]
            if fb in self.forbidden_first_bytes[ids[t]]:
                canon_ok = False
                break
        return roundtrip_ok, canon_ok, len(ids)


# ---------------------------------------------------------------------------
# 3. Engram KN5 Canonique (Kraft = 1 exact sur A(v_{t-1}) en O(1))
# ---------------------------------------------------------------------------


class CanonicalEngramKN5:
    """5-gramme Kneser-Ney interpolé sur `L(V)` avec renormalisation canonique exacte `O(1)`."""

    def __init__(self, trie: CanonicalPrefixTrie, discount: float = 0.75) -> None:
        self.trie = trie
        self.v_size = len(trie.id2bytes)
        self.d = discount
        self.c5: dict[tuple[int, int, int, int], Counter[int]] = defaultdict(Counter)
        self.c4: dict[tuple[int, int, int], Counter[int]] = defaultdict(Counter)
        self.c3: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
        self.c2: dict[int, Counter[int]] = defaultdict(Counter)
        self.c5_tot: Counter[tuple[int, int, int, int]] = Counter()
        self.c4_tot: Counter[tuple[int, int, int]] = Counter()
        self.c3_tot: Counter[tuple[int, int]] = Counter()
        self.c2_tot: Counter[int] = Counter()
        self.p_cont: list[float] = [0.0] * self.v_size
        self.z_cont_by_byte: list[float] = [0.0] * 256

    def fit(self, ids: list[int]) -> None:
        """Apprend les comptages KN5 sur `ids` (0 gradient, 100 % exact)."""
        cont_prev: list[int] = [0] * self.v_size
        seen_bi: set[tuple[int, int]] = set()
        h4 = h3 = h2 = h1 = EOS_ID
        for v in ids:
            self.c2[h1][v] += 1
            self.c2_tot[h1] += 1
            if (h1, v) not in seen_bi:
                seen_bi.add((h1, v))
                cont_prev[v] += 1
            self.c3[(h2, h1)][v] += 1
            self.c3_tot[(h2, h1)] += 1
            self.c4[(h3, h2, h1)][v] += 1
            self.c4_tot[(h3, h2, h1)] += 1
            self.c5[(h4, h3, h2, h1)][v] += 1
            self.c5_tot[(h4, h3, h2, h1)] += 1
            h4, h3, h2, h1 = h3, h2, h1, v

        tot_c = sum(cont_prev) + 0.01 * self.v_size
        self.p_cont = [(c + 0.01) / tot_c for c in cont_prev]
        s_pc = sum(self.p_cont)
        self.p_cont = [x / s_pc for x in self.p_cont]

        # Précalcul exact Z_cont(b) = sum_{b_1(v) = b} P_cont(v) (§2.3)
        self.z_cont_by_byte = [0.0] * 256
        for v in range(1, self.v_size):
            self.z_cont_by_byte[self.trie.first_byte[v]] += self.p_cont[v]

    def prob_canonical(self, v: int, h4: int, h3: int, h2: int, h1: int) -> float:
        """Évalue `P_KN5(v | h4, h3, h2, h1)` sur `A(h1)` en `O(1)` exact."""
        forb = self.trie.forbidden_first_bytes[h1]
        if v != EOS_ID and self.trie.first_byte[v] in forb:
            return 0.0
        # Ordre 1 canonique : renormalisé en O(1) par Z_cont(b)
        forb_mass = sum(self.z_cont_by_byte[b] for b in forb)
        p = self.p_cont[v] / max(1e-12, 1.0 - forb_mass)

        # Ordre 2..5 : tous les k-grammes observés sur L(V) sont déjà dans A(h1) !
        n2 = self.c2_tot.get(h1, 0)
        if n2 > 0:
            m2 = self.c2[h1]
            c2 = m2.get(v, 0)
            p = (max(0.0, c2 - self.d) / n2) + ((self.d * len(m2)) / n2) * p
        n3 = self.c3_tot.get((h2, h1), 0)
        if n3 > 0:
            m3 = self.c3[(h2, h1)]
            c3 = m3.get(v, 0)
            p = (max(0.0, c3 - self.d) / n3) + ((self.d * len(m3)) / n3) * p
        n4 = self.c4_tot.get((h3, h2, h1), 0)
        if n4 > 0:
            m4 = self.c4[(h3, h2, h1)]
            c4 = m4.get(v, 0)
            p = (max(0.0, c4 - self.d) / n4) + ((self.d * len(m4)) / n4) * p
        n5 = self.c5_tot.get((h4, h3, h2, h1), 0)
        if n5 > 0:
            m5 = self.c5[(h4, h3, h2, h1)]
            c5 = m5.get(v, 0)
            p = (max(0.0, c5 - self.d) / n5) + ((self.d * len(m5)) / n5) * p
        return p

    def verify_kraft_sample(self, ids: list[int], n_checks: int = 20) -> float:
        """Vérifie explicitement `max_t |sum_{v in V U {EOS}} P_KN5(v | h_t) - 1|` sur `n_checks` contextes."""
        max_err = 0.0
        h4 = h3 = h2 = h1 = EOS_ID
        step = max(1, len(ids) // n_checks)
        for t, v in enumerate(ids):
            if t % step == 0 and t < step * n_checks:
                tot = sum(self.prob_canonical(u, h4, h3, h2, h1) for u in range(self.v_size))
                max_err = max(max_err, abs(tot - 1.0))
            h4, h3, h2, h1 = h3, h2, h1, v
        return max_err

    def eval_bpc(self, raw: bytes) -> tuple[float, int]:
        """Évalue le bpc exact sur octets UTF-8 bruts."""
        ids = self.trie.encode(raw)
        h4 = h3 = h2 = h1 = EOS_ID
        bits = 0.0
        for v in ids:
            p = self.prob_canonical(v, h4, h3, h2, h1)
            bits -= math.log2(max(1e-15, p))
            h4, h3, h2, h1 = h3, h2, h1, v
        return bits / len(raw), len(ids)


def main() -> None:
    t0 = time.time()
    train_bytes = TRAIN_PATH.read_bytes()
    test_all = TEST_PATH.read_bytes()
    test_20k = test_all[:20_000]
    test_256k = test_all[:256_000]

    # 1. E0.0 : Sonde de diagnostic C44
    t_p = time.time()
    e0_0 = run_e0_0_c44_probe(train_bytes, test_20k, test_256k)
    print(f"[C52 E0.0] Sonde C44 ({time.time() - t_p:.1f}s) : {json.dumps(e0_0)}", flush=True)

    # 2. E0.1 : Construction du Trie Préfixe-Clos Canonique T_V (|V| = 16 384)
    t_tr = time.time()
    trie = CanonicalPrefixTrie(target_vocab_size=16_384)
    trie.fit_mdl(train_bytes)
    rt_ok, canon_ok, n_tok_256 = trie.verify_canonical_bijection(test_256k)
    print(
        f"[C52 E0.1] Trie canonique |V|={len(trie.id2bytes) - 1} ({time.time() - t_tr:.1f}s) | "
        f"bijection={rt_ok}, canonique={canon_ok}, bytes/tok={len(test_256k) / n_tok_256:.2f}",
        flush=True,
    )

    # 3. E0.1 : Engram KN5 canonique sur 15 Mo de train (pour tenir < 90s CPU en Python stdlib pur)
    t_kn = time.time()
    train_ids = trie.encode(train_bytes[:15_000_000])
    kn5 = CanonicalEngramKN5(trie, discount=0.75)
    kn5.fit(train_ids)
    kraft_err = kn5.verify_kraft_sample(trie.encode(test_20k), n_checks=20)
    bpc_20k, n_tok_20k = kn5.eval_bpc(test_20k)
    bpc_256k, _ = kn5.eval_bpc(test_256k)
    print(
        f"[C52 E0.1] Engram KN5 canonique (15 Mo train, {time.time() - t_kn:.1f}s) : "
        f"bpc_20k={bpc_20k:.4f}, bpc_256k={bpc_256k:.4f}, kraft_err={kraft_err:.2e}",
        flush=True,
    )

    # Exemple réel §3 (Le Petit Prince, 203 octets)
    excerpt = (
        "Résume le texte suivant en 50 mots.\n"
        "Le Petit Prince de Antoine de Saint-Exupéry est un conte philosophique qui raconte "
        "l'histoire d'un petit prince qui quitte sa planète pour explorer d'autres mondes."
    ).encode()
    bpc_ex, n_ex = kn5.eval_bpc(excerpt)
    ex_toks = [trie.id2bytes[i].decode("utf-8", errors="replace") for i in trie.encode(excerpt)]

    report = {
        "id": "C52_E0_0_E0_1_CANONICAL_TRIE_KN5",
        "tour": 21,
        "secondes": round(time.time() - t0, 2),
        "E0_0_sonde_C44": e0_0,
        "E0_1_trie_canonique_KN5": {
            "vocab_size": len(trie.id2bytes) - 1,
            "train_mb_cpu": 15.0,
            "bijection_utf8_exacte": rt_ok,
            "propriete_canonique_exacte": canon_ok,
            "bytes_par_token_256k": round(len(test_256k) / n_tok_256, 3),
            "kraft_max_ecart": kraft_err,
            "bpc_20k": round(bpc_20k, 4),
            "bpc_256k": round(bpc_256k, 4),
            "reference_C44_Engram_KN4_20k": 1.4324,
            "gain_vs_C44_Engram_KN4": round(bpc_20k - 1.4324, 4),
            "n_tokens_20k": n_tok_20k,
        },
        "extrait_reel_petit_prince": {
            "n_octets": len(excerpt),
            "n_tokens": n_ex,
            "bpc_KN5_canonique": round(bpc_ex, 4),
            "tokens_exemple": ex_toks[:25],
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
