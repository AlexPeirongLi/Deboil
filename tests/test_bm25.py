import math

import numpy
import pytest

from deboil import Deboil, DeboilError, NotFittedError, SoftBM25
from deboil.score.bm25 import lucene_idf, query_tokens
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
    [{"weight": -0.1}, {"weight": 1.5}, {"k1": -1}, {"b": 2}, {"length": "short"}],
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
