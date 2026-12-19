import pytest

from deboil import Config, Deboil, DeboilError, SoftBM25
from deboil.tokenize import scoring_terms, term_flags
from tests.data import toy_chinese

rjieba = pytest.importorskip("rjieba")


def test_words_mode_segments_han_runs_and_keeps_other_tokens():
    text = "施工单位按gb 50010执行"
    terms = scoring_terms(text, "words")
    assert [term.text for term in terms] == ["施工单位", "按", "gb", "50010", "执行"]
    for term in terms:
        assert text[term.start : term.end] == term.text


def test_long_chinese_words_follow_the_cover_threshold():
    terms = scoring_terms("安全生产责任制", "words")
    assert [term.text for term in terms] == ["安全", "生产", "责任制"]
    assert term_flags(terms, [True] * 6 + [False], 0.8) == [True, True, False]
    assert term_flags(terms, [True] * 7, 0.8) == [True, True, True]


def test_words_mode_keeps_the_content_length_gain_on_the_chinese_toy_set():
    model = Deboil(max_flagged_share=None, chinese_tokens="words").fit(toy_chinese.sections)
    engine = SoftBM25(model, length="content").index(toy_chinese.sections)
    ranks = []
    for query, target in zip(toy_chinese.queries, toy_chinese.targets, strict=True):
        positions = [hit.position for hit in engine.search(query, k=40)]
        ranks.append(positions.index(target) + 1)
    assert ranks == [1] * 8


def test_words_mode_is_saved_with_the_model(tmp_path):
    model = Deboil(max_flagged_share=None, chinese_tokens="words").fit(toy_chinese.sections)
    model.save(tmp_path / "model.json")
    assert Deboil.load(tmp_path / "model.json").config.chinese_tokens == "words"


def test_invalid_mode():
    with pytest.raises(DeboilError, match="chinese_tokens"):
        Config(chinese_tokens="characters")  # type: ignore[arg-type]


def test_missing_rjieba_gives_install_hint(monkeypatch):
    import sys

    from deboil import tokenize

    tokenize._chinese_segmenter.cache_clear()
    monkeypatch.setitem(sys.modules, "rjieba", None)
    with pytest.raises(DeboilError, match=r'pip install "deboil\[cjk\]"'):
        scoring_terms("施工单位", "words")
    tokenize._chinese_segmenter.cache_clear()
