"""Tests unitaires déterministes pour `oracle/data_cleanup.py` (`D3`/`P2`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from oracle.data_cleanup import (
    EOS_TOKEN_ID,
    FINEWEB_DOC_SEP,
    CharTrigramModel,
    CleanupConfig,
    FastCurriculumBPE,
    _doc_sha256,
    clean_fineweb2_fr,
    split_train_val_docs,
)

_FR_DOCS: tuple[str, ...] = (
    (
        "La physique statistique étudie le comportement collectif des systèmes composés d'un "
        "très grand nombre de particules en interaction. À partir de lois microscopiques simples "
        "et de principes généraux de conservation, elle permet de dériver des grandeurs "
        "macroscopiques telles que la température, la pression ou l'entropie d'un gaz parfait. "
        "Cette approche unifie la thermodynamique classique et la mécanique microscopique dans "
        "un cadre probabiliste rigoureux et parcimonieux."
    ),
    (
        "Les réseaux hydrographiques jouent un rôle essentiel dans la régulation du climat "
        "régional et le transport des sédiments vers les bassins côtiers. Lorsque les précipitations "
        "s'intensifient en montagne, les affluents alimentent rapidement les fleuves principaux, "
        "ce qui modifie la dynamique des plaines alluviales et la fertilité des sols agricoles "
        "tout au long de l'année et assure l'approvisionnement en eau douce de nombreuses régions "
        "densément peuplées durant les périodes sèches."
    ),
    (
        "En informatique théorique, la compression sans perte établit un lien profond entre "
        "l'estimation de probabilité et la longueur minimale de description d'une séquence. "
        "Un modèle capable d'attribuer une forte vraisemblance aux données observées peut être "
        "converti en un code préfixe optimal respectant l'inégalité de Kraft, sans gaspiller "
        "de capacité sur le bruit purement aléatoire ni introduire de règles linguistiques "
        "arbitraires écrites à la main par un concepteur."
    ),
    (
        "L'histoire de l'imprimerie en Europe a profondément transformé la diffusion des savoirs "
        "scientifiques et littéraires dès la seconde moitié du quinzième siècle. Les ateliers "
        "urbains produisaient des ouvrages moins coûteux et plus réguliers que les manuscrits "
        "copiés à la main, favorisant la confrontation critique des observations entre savants, "
        "la normalisation progressive des éditions et la création de grandes bibliothèques "
        "publiques ouvertes aux étudiants."
    ),
    (
        "Dans un laboratoire d'acoustique, la mesure précise du temps de réverbération d'une "
        "salle dépend de la géométrie des parois et du coefficient d'absorption des matériaux "
        "utilisés. Les ingénieurs comparent ensuite les courbes expérimentales aux prédictions "
        "numériques afin d'améliorer l'intelligibilité de la parole, de réduire les échos "
        "indésirables et d'optimiser le confort d'écoute dans les amphithéâtres comme dans les "
        "salles de concert."
    ),
    (
        "La botanique alpine décrit les adaptations remarquables des plantes exposées au froid, "
        "au vent violent et au rayonnement ultraviolet intense. De nombreuses espèces poussent en "
        "coussinets compacts près du sol afin de limiter les pertes de chaleur et de retenir "
        "l'humidité issue de la fonte progressive des neiges, tout en profitant d'une saison de "
        "floraison très courte mais particulièrement intense durant les mois d'été."
    ),
    (
        "L'observation des marées océaniques a longtemps intrigué les navigateurs avant que la "
        "mécanique céleste n'explique l'influence gravitationnelle conjointe de la Lune et du "
        "Soleil. La périodicité semi-diurne reflète directement la rotation de la Terre par "
        "rapport au système formé par ces deux astres, tandis que l'amplitude locale dépend "
        "fortement de la profondeur du plateau continental et de la forme des littoraux."
    ),
    (
        "Les archives municipales conservent des registres précieux permettant de reconstituer "
        "l'évolution démographique, économique et architecturale des quartiers anciens. Leur "
        "numérisation soigneuse facilite la recherche historique tout en protégeant les documents "
        "originaux fragiles contre l'usure liée aux manipulations répétées, offrant ainsi aux "
        "chercheurs un accès durable à des sources primaires fiables."
    ),
)


def _join_raw(docs: list[bytes]) -> bytes:
    return FINEWEB_DOC_SEP.join(docs)


def test_clean_removes_fffd_double_spaces_and_rejects_noise() -> None:
    """Vérifie le retrait `U+FFFD`/espaces multiples et chaque motif statistique de rejet."""
    fr_clean_0 = (_FR_DOCS[0].replace("systèmes", "systèmes\ufffd  \t ") + "   ").encode("utf-8")
    en_doc = (
        b"Material Information and archival catalog metadata for this digitized library "
        b"collection.\n\n"
        b"This copy of a rare volume in its collections, digitized on-site under the "
        b"LLMC Extern-Scanner Program, is made available courtesy of the Los Angeles County "
        b"Law Library. Researchers may inspect archival metadata, browse indexed chapters, "
        b"read background historical annotations, and download complete reference copies "
        b"directly from the digital catalog for academic study."
    )
    hybrid_en_head = (
        "Material Information and archival record supplied courtesy of the Los Angeles County "
        "Law Library. This digitized volume contains administrative notes, catalog subjects, "
        "and English repository instructions prepared for automated library distribution across "
        "participating universities, historians, and research archives worldwide.\n\n"
        "Les bibliothèques publiques françaises conservent des collections variées couvrant "
        "l'histoire régionale, la littérature classique, les sciences naturelles et les "
        "documents administratifs anciens. Chaque fonds fait l'objet d'un catalogage précis "
        "afin de faciliter la consultation par les chercheurs et les lecteurs intéressés.\n\n"
        "La numérisation progressive de ces ouvrages fragiles assure leur préservation à long "
        "terme tout en améliorant la lisibilité des textes originaux et l'accès partagé."
    ).encode()
    spam_list = (
        "Rendez-vous au Kenya\n" + "Piscine\n-\nPiscine\n-\n" * 35 + "Restaurant\n-\nBar\n"
    ).encode("utf-8")
    symbol_noise = ("12345 | 67890 | 54321 | 00001 | https://example.org/a " * 30).encode("utf-8")
    short_doc = b"Bonjour trop court."
    dup_doc = _FR_DOCS[0].encode("utf-8")
    rep_inline = (("mot un deux trois quatre cinq six sept huit neuf " * 25).strip()).encode(
        "utf-8"
    )

    raw = _join_raw(
        [
            fr_clean_0,
            *(_d.encode("utf-8") for _d in _FR_DOCS[1:]),
            en_doc,
            spam_list,
            symbol_noise,
            short_doc,
            dup_doc,
            rep_inline,
        ]
    )
    kept, stats = clean_fineweb2_fr(raw, CleanupConfig())

    assert stats.kept_docs == len(_FR_DOCS)
    assert stats.fffd_removed >= 1
    assert stats.rejected_short >= 1
    assert stats.rejected_symbol >= 1
    assert stats.rejected_list_spam >= 1
    assert stats.rejected_repetition >= 1
    assert stats.rejected_lang >= 1
    assert stats.rejected_dup >= 1
    for d in kept:
        assert "\ufffd" not in d
        assert "  " not in d
        assert "\t" not in d
        assert "Los Angeles County" not in d
        assert "Material Information" not in d
        assert "Piscine\n-\nPiscine" not in d

    # Vérifie aussi qu'une tête EN dans un doc majoritairement FR est rejetée par fenêtre locale.
    lm = CharTrigramModel.fit_robust(list(_FR_DOCS))
    kept_h, stats_h = clean_fineweb2_fr(
        _join_raw([*(_d.encode("utf-8") for _d in _FR_DOCS), en_doc, hybrid_en_head]),
        CleanupConfig(),
        lang_model=lm,
    )
    assert len(kept_h) == len(_FR_DOCS)
    assert stats_h.rejected_lang == 2
    assert all("Material Information" not in d for d in kept_h)


def test_clean_rejects_long_and_paragraph_boilerplate_dup() -> None:
    """Vérifie le rejet des documents trop longs et des doublons par paragraphes longs."""
    para_a = (
        "Ce premier paragraphe suffisamment long décrit une procédure expérimentale complète "
        "incluant l'étalonnage des instruments de mesure, l'enregistrement des séries temporelles "
        "et la vérification systématique des conditions initiales du système étudié."
    )
    para_b = (
        "Ce second paragraphe également long présente l'analyse statistique des résidus après "
        "soustraction du modèle de référence, ainsi que le calcul des intervalles de confiance "
        "par rééchantillonnage indépendant sur l'ensemble des blocs disponibles."
    )
    para_c = (
        "Ce troisième paragraphe entièrement original conclut la comparaison en détaillant "
        "les limites matérielles observées et les pistes de simplification mathématique "
        "qui préservent l'exactitude des prédictions hors échantillon."
    )
    doc_1 = f"{para_a}\n\n{para_b}"
    doc_2 = f"{para_a}\n\n{para_b}\n\n{para_c}"
    huge_doc = "\n\n".join(_FR_DOCS) * 40  # > 100 Ko

    raw = _join_raw(
        [
            doc_1.encode("utf-8"),
            doc_2.encode("utf-8"),
            huge_doc.encode("utf-8"),
            *(_d.encode("utf-8") for _d in _FR_DOCS),
        ]
    )
    _, stats = clean_fineweb2_fr(raw, CleanupConfig(max_doc_bytes=20_000))
    assert stats.rejected_long >= 1
    assert stats.rejected_dup >= 1


def test_char_trigram_model_detects_english_window() -> None:
    """Vérifie que `CharTrigramModel` discrimine un extrait EN même dans une fenêtre locale."""
    lm = CharTrigramModel.fit_robust(list(_FR_DOCS))
    assert lm.is_in_language(_FR_DOCS[0])
    en_txt = (
        "The statistical mechanics framework derives macroscopic observables such as pressure "
        "and entropy from simple microscopic conservation laws across interacting particles."
    )
    assert not lm.is_in_language(en_txt)
    assert lm.score_bpc(en_txt) > lm.score_bpc(_FR_DOCS[0]) + 0.5


def test_split_train_val_zero_overlap_even_with_duplicates() -> None:
    """Vérifie que `split_train_val_docs` garantit `0` recouvrement SHA-256."""
    docs = list(_FR_DOCS) + [_FR_DOCS[-1], _FR_DOCS[-2]]
    tr_docs, va_docs = split_train_val_docs(docs, val_target_bytes=500)
    assert tr_docs and va_docs
    tr_h = {_doc_sha256(d) for d in tr_docs}
    va_h = {_doc_sha256(d) for d in va_docs}
    assert tr_h.isdisjoint(va_h)

    with pytest.raises(ValueError):
        split_train_val_docs([_FR_DOCS[0]], val_target_bytes=100)
    with pytest.raises(ValueError):
        split_train_val_docs(list(_FR_DOCS), val_target_bytes=0)


def test_fast_curriculum_bpe_cache_bijection_and_dropout(tmp_path: Path) -> None:
    """Vérifie cache JSON empreinté, bijection UTF-8 exacte et diversité sous `bpe_dropout`."""
    cache_file = tmp_path / "bpe_cache.json"
    fit_docs = list(_FR_DOCS) * 12
    bpe1 = FastCurriculumBPE.fit_or_load(
        fit_docs,
        cache_path=cache_file,
        vocab_size=512,
        fit_sample_bytes=200_000,
        allow_python_fallback=True,
    )
    assert not bpe1.loaded_from_cache
    assert cache_file.exists()
    payload = json.loads(cache_file.read_text(encoding="utf-8"))
    assert isinstance(payload, dict) and payload["meta"]["eos_token_id"] == EOS_TOKEN_ID

    bpe2 = FastCurriculumBPE.fit_or_load(
        fit_docs,
        cache_path=cache_file,
        vocab_size=512,
        fit_sample_bytes=200_000,
        allow_python_fallback=True,
    )
    assert bpe2.loaded_from_cache
    assert bpe2.vocab_size == bpe1.vocab_size
    assert bpe2.backend == bpe1.backend

    test_docs = [
        _FR_DOCS[0],
        "Accents et caractères spéciaux : é è ê à ç œ ù ’ « » — 😊\nDeuxième ligne.\n\nFin.",
        "Mot long : anticonstitutionnellement et désinstitutionnalisation !",
    ]
    ids_c1 = bpe2.encode_docs(test_docs, eos_id=EOS_TOKEN_ID, bpe_dropout=0.0, seed=0)
    ids_c2 = bpe2.encode_docs(test_docs, eos_id=EOS_TOKEN_ID, bpe_dropout=0.0, seed=99)
    ids_d = bpe2.encode_docs(test_docs, eos_id=EOS_TOKEN_ID, bpe_dropout=0.15, seed=7)

    assert ids_c1 == ids_c2
    assert ids_d != ids_c1
    assert ids_c1[-1] == EOS_TOKEN_ID
    assert ids_d[-1] == EOS_TOKEN_ID

    joined = "".join(test_docs)
    assert bpe2.decode_ids(ids_c1) == joined
    assert bpe2.decode_ids(ids_d) == joined

    byte_lens = bpe2.token_byte_lens()
    assert len(byte_lens) == bpe2.vocab_size
    assert byte_lens[EOS_TOKEN_ID] == 0
    assert sum(byte_lens[i] for i in ids_c1) == len(joined.encode("utf-8"))
    assert sum(byte_lens[i] for i in ids_d) == len(joined.encode("utf-8"))

    with pytest.raises(ValueError):
        bpe2.encode_docs(test_docs, bpe_dropout=1.0)
    with pytest.raises(ValueError):
        bpe2.encode_docs(test_docs, bpe_dropout=-0.1)
    with pytest.raises(ValueError):
        bpe2.encode_docs(test_docs, eos_id=1)
