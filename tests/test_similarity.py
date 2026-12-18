import numpy
import pytest

from deboil import DeboilError, confusable_pairs, reciprocal_rank_fusion, similarity_matrix
from tests.data import toy_chinese, toy_portuguese


def test_boilerplate_drives_plain_similarity_but_not_hard(chinese_model):
    plain = similarity_matrix(chinese_model, toy_chinese.sections, hard=False)
    hard = similarity_matrix(chinese_model, toy_chinese.sections)
    assert plain[0, 1] > 0.7
    assert hard[0, 1] < 0.3
    numpy.testing.assert_allclose(numpy.diag(hard), 1.0)
    numpy.testing.assert_allclose(hard, hard.T)


def test_custom_embedder_receives_hard_text(chinese_model):
    received = []

    def embed(texts):
        received.extend(texts)
        return [[len(text), 1.0] for text in texts]

    matrix = similarity_matrix(chinese_model, toy_chinese.sections[:2], method=embed)
    assert received == ["施工单位未按规定设置安全防护设施。", "监理单位未对混凝土强度进行抽检。"]
    assert matrix.shape == (2, 2)


def test_bad_method_or_embedder(chinese_model):
    with pytest.raises(DeboilError, match="tfidf"):
        similarity_matrix(chinese_model, ["a"], method="bm25")  # type: ignore[arg-type]
    with pytest.raises(DeboilError, match="shape"):
        similarity_matrix(chinese_model, ["a", "b"], method=lambda texts: [[1.0]])


def test_empty_content_gives_zero_similarity(chinese_model):
    matrix = similarity_matrix(chinese_model, [toy_chinese.penalty_sentence] * 2)
    assert matrix[0, 1] == 0


def test_confusable_pairs_are_the_penalties(portuguese_model):
    pairs = confusable_pairs(portuguese_model, toy_portuguese.sections, top=5)
    assert len(pairs) == 5
    targets = set(toy_portuguese.targets)
    for pair in pairs:
        assert {pair.first, pair.second} <= targets
        assert pair.drop > 0.5
    drops = [pair.drop for pair in pairs]
    assert drops == sorted(drops, reverse=True)


def test_report_includes_confusable_pairs(portuguese_model):
    report = portuguese_model.scan(toy_portuguese.sections)
    assert report.confusable_pairs
    assert report.section_ids[0] == "0"


def test_reciprocal_rank_fusion():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert [item for item, _ in fused] == ["a", "b", "c", "d"]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert reciprocal_rank_fusion([]) == []


def test_missing_framework_message():
    from deboil.embed import require

    with pytest.raises(ImportError, match=r'pip install "deboil\[langchain\]"'):
        require("langchain-core", "langchain")
