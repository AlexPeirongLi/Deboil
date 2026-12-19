import json

import pytest

from deboil import Deboil, DeboilError, SoftBM25
from deboil.eval import (
    Benchmark,
    Question,
    compare,
    datasets,
    load_stard,
    ndcg_at,
    paired_test,
    recall_at,
    reciprocal_rank,
)
from tests.data import toy_portuguese


def test_recall_and_reciprocal_rank():
    ranked = ["a", "b", "c", "d"]
    assert recall_at(ranked, {"b", "z"}, 2) == 0.5
    assert recall_at(ranked, {"d"}, 3) == 0.0
    assert reciprocal_rank(ranked, {"c"}, 10) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, {"d"}, 3) == 0.0


def test_ndcg():
    assert ndcg_at(["a", "b"], {"a"}, 10) == 1.0
    assert ndcg_at(["x", "a"], {"a"}, 10) == pytest.approx(1 / 1.5849625)
    assert ndcg_at(["a", "x", "b"], {"a", "b"}, 2) == pytest.approx(1 / (1 + 1 / 1.5849625))


def test_metrics_need_relevant_items():
    with pytest.raises(ValueError, match="relevant"):
        recall_at(["a"], set(), 1)
    with pytest.raises(ValueError, match="relevant"):
        ndcg_at(["a"], set(), 1)


def test_paired_test_finds_a_consistent_gain():
    baseline = [0.0] * 30
    system = [1.0] * 25 + [0.0] * 5
    result = paired_test(baseline, system, iterations=2000)
    assert result.mean_difference == pytest.approx(25 / 30)
    assert result.p_value < 0.001
    assert (result.wins, result.losses, result.ties) == (25, 0, 5)
    assert result.ci_low <= result.mean_difference <= result.ci_high


def test_paired_test_sees_no_difference_in_identical_systems():
    scores = [0.1, 0.5, 0.9, 0.3]
    result = paired_test(scores, scores, iterations=500)
    assert result.mean_difference == 0
    assert result.p_value == 1.0


def test_paired_test_is_deterministic_and_checks_input():
    first = paired_test([0, 1, 0, 1], [1, 1, 0, 0.5], iterations=500, seed=3)
    assert first == paired_test([0, 1, 0, 1], [1, 1, 0, 0.5], iterations=500, seed=3)
    with pytest.raises(ValueError, match="baseline"):
        paired_test([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="no questions"):
        paired_test([], [])


def test_compare_on_the_portuguese_toy_set():
    toy = toy_portuguese
    ids = [str(index) for index in range(len(toy.sections))]
    questions = [
        Question(str(number), query, frozenset({str(target)}))
        for number, (query, target) in enumerate(zip(toy.queries, toy.targets, strict=True))
    ]
    benchmark = Benchmark("toy", ids, list(toy.sections), questions)
    model = Deboil().fit(toy.sections)
    plain = SoftBM25(model, weight=1.0).index(toy.sections)
    content = SoftBM25(model, length="content").index(toy.sections)
    results = compare(plain, content, benchmark, ["mrr@40", "recall@1", "ndcg@5"])
    assert [result.metric for result in results] == ["mrr@40", "recall@1", "ndcg@5"]
    recall = results[1]
    assert (recall.baseline, recall.system) == (0.0, 0.5)
    assert recall.test.wins == 4
    with pytest.raises(ValueError, match="unknown metric"):
        compare(plain, content, benchmark, ["precision@3"])


@pytest.fixture
def stard_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("DEBOIL_CACHE", str(tmp_path))
    folder = tmp_path / "stard"
    folder.mkdir()
    corpus = [
        {"id": 1, "name": "Law A", "content": "first article\\nsecond line"},
        {"id": 2, "name": "Law B", "content": "another article"},
    ]
    (folder / "corpus.jsonl").write_text(
        "\n".join(json.dumps(row) for row in corpus) + "\n\n", encoding="utf-8"
    )
    queries = [
        {"query_id": 10, "问题": "question one", "match_id": [1]},
        {"query_id": 11, "问题": float("nan"), "match_id": [2]},
        {"query_id": 12, "问题": "not in the split", "match_id": [2]},
        {"query_id": 13, "问题": "question two", "match_id": [1, 2]},
    ]
    (folder / "queries.json").write_text(json.dumps(queries), encoding="utf-8")
    (folder / "dev.query.txt").write_text("10\tx\n11\ty\n13\tz\n", encoding="utf-8")
    return folder


def test_load_stard_from_the_cache(stard_cache):
    benchmark = load_stard()
    assert benchmark.ids == ["1", "2"]
    assert benchmark.sections[0] == "first article\nsecond line"
    assert [question.id for question in benchmark.questions] == ["10", "13"]
    assert benchmark.questions[1].relevant == {"1", "2"}
    assert load_stard(with_names=True).sections[1] == "Law B\nanother article"


def test_load_stard_rejects_unknown_splits():
    with pytest.raises(DeboilError, match="split"):
        load_stard("test")


def test_failed_download_leaves_no_partial_file(tmp_path, monkeypatch):
    def refuse(url, timeout):
        raise OSError("offline")

    monkeypatch.setattr(datasets.urllib.request, "urlopen", refuse)
    target = tmp_path / "file.json"
    with pytest.raises(DeboilError, match="cannot download"):
        datasets.download("https://example.invalid/file.json", target)
    assert not target.exists()
    assert not (tmp_path / "file.json.part").exists()


def test_default_cache_folder(monkeypatch, tmp_path):
    monkeypatch.delenv("DEBOIL_CACHE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert datasets.cache_folder() == tmp_path / ".cache" / "deboil"
