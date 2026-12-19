"""Run two search systems over a benchmark and compare them question by question."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from deboil.eval.datasets import Benchmark, Question
from deboil.eval.metrics import character_recall, ndcg_at, recall_at, reciprocal_rank
from deboil.eval.significance import PairedResult, paired_test
from deboil.score import SoftBM25

ID_METRICS = {"recall": recall_at, "mrr": reciprocal_rank, "ndcg": ndcg_at}
SPAN_METRICS = ("charrecall", "document")


@dataclass(frozen=True)
class Comparison:
    """One metric at one cutoff: the means of both systems and the paired test."""

    metric: str
    baseline: float
    system: float
    test: PairedResult


def rankings(engine: SoftBM25, benchmark: Benchmark, k: int) -> list[list[int]]:
    """The positions of the top ``k`` sections for every question, best first."""
    return [
        [hit.position for hit in engine.search(question.text, k)]
        for question in benchmark.questions
    ]


def score(benchmark: Benchmark, metric: str, ranked: Sequence[int], question: Question) -> float:
    """One question's value of ``metric`` (for example ``recall@10``) for a ranking."""
    kind, k = _parse_metric(metric)
    top = ranked[:k]
    if kind in ID_METRICS:
        return ID_METRICS[kind]([benchmark.ids[position] for position in top], question.relevant, k)
    if not benchmark.locations:
        raise ValueError(f"{metric} needs a benchmark with section locations")
    retrieved = [benchmark.locations[position] for position in top]
    if kind == "charrecall":
        return character_recall(retrieved, question.spans)
    answer_documents = {document for document, _, _ in question.spans}
    return float(any(document in answer_documents for document, _, _ in retrieved))


def compare(
    baseline: SoftBM25,
    system: SoftBM25,
    benchmark: Benchmark,
    metrics: Sequence[str] = ("recall@10", "recall@100", "mrr@10"),
    seed: int = 0,
) -> list[Comparison]:
    """Score both indexed engines on every question and test each metric.

    Metric names are ``recall@k``, ``mrr@k`` and ``ndcg@k`` on section ids, and for
    span benchmarks ``charrecall@k`` (share of answer characters retrieved) and
    ``document@k`` (an answer document is in the top k).
    """
    depth = max(_parse_metric(name)[1] for name in metrics)
    baseline_ranked = rankings(baseline, benchmark, depth)
    system_ranked = rankings(system, benchmark, depth)
    results = []
    for name in metrics:
        before = [
            score(benchmark, name, ranked, question)
            for ranked, question in zip(baseline_ranked, benchmark.questions, strict=True)
        ]
        after = [
            score(benchmark, name, ranked, question)
            for ranked, question in zip(system_ranked, benchmark.questions, strict=True)
        ]
        results.append(
            Comparison(
                name,
                sum(before) / len(before),
                sum(after) / len(after),
                paired_test(before, after, seed=seed),
            )
        )
    return results


def _parse_metric(name: str) -> tuple[str, int]:
    kind, separator, cutoff = name.partition("@")
    known = kind in ID_METRICS or kind in SPAN_METRICS
    if not known or not separator or not cutoff.isdigit() or int(cutoff) < 1:
        raise ValueError(
            f"unknown metric {name!r}; use recall@k, mrr@k, ndcg@k, charrecall@k or document@k"
        )
    return kind, int(cutoff)
