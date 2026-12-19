import math

import numpy
import pytest

from deboil import Deboil, DeboilError, NotFittedError, SoftBM25
from deboil.score.bm25 import lucene_idf, name_tokens, query_tokens
from tests.data import toy_chinese, toy_portuguese


def lucene_score(query, documents, k1=1.5, b=0.75):
    total = len(documents)
    average = sum(len(document) for document in documents) / total
    scores = []
    for document in documents:
        score = 0.0
        for term in query:
            frequency = document.count(term)
            if frequency:
                containing = sum(term in other for other in documents)
                idf = math.log(1 + (total - containing + 0.5) / (containing + 0.5))
                norm = k1 * (1 - b + b * len(document) / average)
                score += idf * frequency / (frequency + norm)
        scores.append(score)
    return scores


def test_plain_mode_is_lucene_bm25(portuguese_model):
    sections = toy_portuguese.sections
    engine = SoftBM25(portuguese_model, weight=1.0, length="plain").index(sections)
    documents = [list(mask.tokens) for mask in portuguese_model.transform(sections)]
    for query in toy_portuguese.queries[:3]:
        expected = lucene_score(query_tokens(query), documents)
        numpy.testing.assert_allclose(engine.get_scores(query), expected, rtol=1e-5)


def test_plain_mode_matches_bm25s(portuguese_model):
    bm25s = pytest.importorskip("bm25s")
    sections = toy_portuguese.sections
    engine = SoftBM25(portuguese_model, weight=1.0, length="plain").index(sections)
    reference = bm25s.BM25(k1=1.5, b=0.75, method="lucene")
    reference.index(
        [list(mask.tokens) for mask in portuguese_model.transform(sections)], show_progress=False
    )
    for query in toy_portuguese.queries:
        expected = reference.get_scores(query_tokens(query))
        numpy.testing.assert_allclose(engine.get_scores(query), expected, rtol=1e-5)


def test_soft_mode_turns_boilerplate_down_and_content_length_shortens():
    sections = ["shared tail " + word for word in ["alpha", "beta", "gamma", "delta"]]
    sections += ["unique text one", "unique text two"]
    model = Deboil(min_share=0.5).fit(sections)
    soft = SoftBM25(model).index(sections)
    content = SoftBM25(model, length="content").index(sections)
    plain = SoftBM25(model, weight=1.0, length="plain").index(sections)
    assert soft.get_scores("shared")[0] < plain.get_scores("shared")[0]
    assert soft.get_scores("alpha")[0] == pytest.approx(plain.get_scores("alpha")[0])
    assert content.get_scores("alpha")[0] > plain.get_scores("alpha")[0]


def test_idf_comes_from_full_text():
    assert lucene_idf(8, 40) == pytest.approx(math.log(1 + 32.5 / 8.5))


def test_queries_are_never_masked(chinese_model):
    query = toy_chinese.penalty_sentence
    assert len(query_tokens(query)) > 20
    engine = SoftBM25(chinese_model).index(toy_chinese.sections)
    assert engine.get_scores(query)[:8].min() > 0


def test_search_returns_ids_and_breaks_ties_by_position(chinese_model):
    sections = toy_chinese.sections
    ids = [f"s{number}" for number in range(len(sections))]
    engine = SoftBM25(chinese_model).index(sections, ids=ids)
    hits = engine.search("没有任何匹配", k=3)
    assert [hit.position for hit in hits] == [0, 1, 2]
    assert [hit.id for hit in hits] == ["s0", "s1", "s2"]
    assert all(hit.score == 0 for hit in hits)


def test_index_records_model_fingerprint(chinese_model):
    engine = SoftBM25(chinese_model).index(toy_chinese.sections)
    assert engine.model_fingerprint == chinese_model.fingerprint()


@pytest.mark.parametrize(
    "arguments",
    [
        {"weight": -0.1},
        {"weight": 1.5},
        {"section_weight": 2},
        {"k1": -1},
        {"b": 2},
        {"length": "short"},
    ],
)
def test_invalid_parameters(chinese_model, arguments):
    with pytest.raises(DeboilError):
        SoftBM25(chinese_model, **arguments)


def test_misuse(chinese_model):
    engine = SoftBM25(chinese_model)
    with pytest.raises(NotFittedError):
        engine.search("query")
    with pytest.raises(DeboilError, match="empty"):
        engine.index([])
    with pytest.raises(DeboilError, match="ids"):
        engine.index(toy_chinese.sections, ids=["only one"])
    engine.index(toy_chinese.sections)
    with pytest.raises(DeboilError, match="k must be"):
        engine.search("query", k=0)


def test_index_masks_checks_its_input(chinese_model):
    masks = chinese_model.transform(toy_chinese.sections[:3])
    with pytest.raises(DeboilError, match="empty"):
        SoftBM25(chinese_model).index_masks([])
    with pytest.raises(DeboilError, match="2 ids for 3 sections"):
        SoftBM25(chinese_model).index_masks(masks, ids=["a", "b"])


def template_contracts():
    parties = ["Acme", "Brightwater", "Calder", "Dunmore", "Ellery", "Fairholt"]
    clauses = [
        "Either party may end this agreement by giving thirty days written notice.",
        "The receiving party shall keep all confidential information secret.",
        "This agreement is governed by the laws of England and Wales.",
    ]
    sections, documents = [], []
    for party in parties:
        sections.append(f"This agreement is made between {party} Limited and the supplier.")
        documents.append(party)
        for clause in clauses:
            sections.append(clause)
            documents.append(party)
    return sections, documents


def test_document_scores_find_the_named_contract():
    sections, documents = template_contracts()
    model = Deboil(min_prominence=None).fit(sections)
    query = "how many days written notice to end the Dunmore agreement"
    sections_only = SoftBM25(model, weight=1.0).index(sections).search(query, 1)[0]
    assert documents[sections_only.position] == "Acme"
    engine = SoftBM25(model, weight=1.0).index(sections, documents=documents)
    best = engine.search(query, 1)[0]
    assert documents[best.position] == "Dunmore"
    assert "notice" in sections[best.position]
    assert engine.document_count == 6


def test_document_weight_zero_or_no_documents_gives_plain_scores(portuguese_model):
    sections = toy_portuguese.sections
    query = toy_portuguese.queries[0]
    reference = SoftBM25(portuguese_model).index(sections).get_scores(query)
    halves = ["first" if position % 2 else "second" for position in range(len(sections))]
    off = SoftBM25(portuguese_model, document_weight=0).index(sections, documents=halves)
    numpy.testing.assert_array_equal(off.get_scores(query), reference)


def test_one_document_keeps_the_section_order(portuguese_model):
    sections = toy_portuguese.sections
    query = toy_portuguese.queries[0]
    plain = SoftBM25(portuguese_model).index(sections)
    single = SoftBM25(portuguese_model).index(sections, documents=["all"] * len(sections))
    assert [hit.position for hit in single.search(query, 5)] == [
        hit.position for hit in plain.search(query, 5)
    ]
    assert single.document_count == 1


def test_section_weight_scores_sections_on_full_wording(portuguese_model):
    sections = toy_portuguese.sections
    query = toy_portuguese.queries[0]
    plain = SoftBM25(portuguese_model, weight=1.0).index(sections).get_scores(query)
    split = SoftBM25(portuguese_model, weight=0.2, section_weight=1.0).index(sections)
    numpy.testing.assert_allclose(split.get_scores(query), plain, rtol=1e-6)


def test_section_weight_keeps_the_template_down_for_documents():
    sections, documents = template_contracts()
    model = Deboil(min_prominence=None).fit(sections)
    query = "how many days written notice to end the Dunmore agreement"
    engine = SoftBM25(model, weight=0.2, section_weight=1.0).index(sections, documents=documents)
    best = engine.search(query, 1)[0]
    assert documents[best.position] == "Dunmore"
    assert "notice" in sections[best.position]


def test_document_names_are_checked(chinese_model):
    with pytest.raises(DeboilError, match="document_weight"):
        SoftBM25(chinese_model, document_weight=-1)
    with pytest.raises(DeboilError, match="1 document names for 40 sections"):
        SoftBM25(chinese_model).index(toy_chinese.sections, documents=["one"])


def test_query_with_no_known_words_scores_zero_with_documents(chinese_model):
    sections = toy_chinese.sections
    engine = SoftBM25(chinese_model).index(sections, documents=["a", "b"] * 20)
    assert not engine.get_scores("xyzzy").any()


def unnamed_contracts():
    clauses = [
        "This agreement is made between the company and the supplier.",
        "Either party may end this agreement by giving thirty days written notice.",
        "The receiving party shall keep all confidential information secret.",
    ]
    names = [
        "Acme-NDA.txt",
        "Brightwater-NDA.txt",
        "contracts/CalderSupplyNDA.md",
        "Dunmore-NDA.txt",
    ]
    sections = [clause for _ in names for clause in clauses]
    documents = [name for name in names for _ in clauses]
    return sections, documents


def test_document_names_help_when_the_text_has_no_names():
    sections, documents = unnamed_contracts()
    model = Deboil(min_prominence=None).fit(sections)
    engine = SoftBM25(model, weight=1.0).index(sections, documents=documents)
    for query, expected in [
        ("how much notice ends the Dunmore agreement", "Dunmore-NDA.txt"),
        ("how much notice ends the Calder agreement", "contracts/CalderSupplyNDA.md"),
    ]:
        best = engine.search(query, 1)[0]
        assert documents[best.position] == expected
        assert "notice" in sections[best.position]
    off = SoftBM25(model, weight=1.0, match_document_names=False).index(
        sections, documents=documents
    )
    best = off.search("how much notice ends the Dunmore agreement", 1)[0]
    assert documents[best.position] == "Acme-NDA.txt"


def test_document_names_are_ignored_for_words_in_the_text():
    sections, documents = unnamed_contracts()
    model = Deboil(min_prominence=None).fit(sections)
    engine = SoftBM25(model, weight=1.0).index(sections, documents=documents)
    with_names = engine.get_scores("how much notice ends the supplier agreement")
    engine.match_document_names = False
    numpy.testing.assert_array_equal(
        with_names, engine.get_scores("how much notice ends the supplier agreement")
    )


def test_name_tokens_split_paths_extensions_and_camel_case():
    assert name_tokens("contracts/DoiT-ICN_NDA.txt") == ["doit", "icn", "nda", "doi", "t"]
    assert name_tokens("C:\\files\\Acme Supply 2017.md") == ["acme", "supply", "2017"]


def test_search_documents_ranks_whole_documents():
    sections, documents = template_contracts()
    model = Deboil(min_prominence=None).fit(sections)
    engine = SoftBM25(model).index(sections, documents=documents)
    hits = engine.search_documents("how many days written notice to end the Dunmore agreement", 3)
    assert hits[0].name == "Dunmore"
    assert hits[0].score == pytest.approx(1.0)
    assert len(hits) == 3
    assert hits[1].score <= hits[0].score
    assert engine.document_names[0] == documents[0]


def test_search_documents_uses_the_name_fallback():
    sections, documents = unnamed_contracts()
    model = Deboil(min_prominence=None).fit(sections)
    engine = SoftBM25(model).index(sections, documents=documents)
    best = engine.search_documents("how much notice ends the Calder agreement")[0]
    assert best.name == "contracts/CalderSupplyNDA.md"
    assert best.score > 1


def test_search_documents_needs_documents(chinese_model):
    engine = SoftBM25(chinese_model)
    with pytest.raises(NotFittedError):
        engine.search_documents("x")
    engine.index(toy_chinese.sections)
    with pytest.raises(DeboilError, match="documents="):
        engine.search_documents("x")
    engine.index(toy_chinese.sections, documents=["a", "b"] * 20)
    with pytest.raises(DeboilError, match="k must"):
        engine.search_documents("x", 0)
