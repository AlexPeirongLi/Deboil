"""Run two search systems over a benchmark and compare them question by question."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from deboil.eval.datasets import Benchmark
from deboil.eval.metrics import ndcg_at, recall_at, reciprocal_rank
from deboil.eval.significance import PairedResult, paired_test
from deboil.score import SoftBM25

Metric = Callable[[Sequence[str], frozenset[str], int], float]
METRICS: dict[str, Metric] = {"recall": recall_at, "mrr": reciprocal_rank, "ndcg": ndcg_at}


@dataclass(frozen=True)
class Comparison:
    """One metric at one cutoff: the means of both systems and the paired test."""

    metric: str
    baseline: float
    system: float
    test: PairedResult


def rankings(engine: SoftBM25, benchmark: Benchmark, k: int) -> list[list[str]]:
    """The top ``k`` section ids for every question, best first."""
    return [
        [benchmark.ids[hit.position] for hit in engine.search(question.text, k)]
        for question in benchmark.questions
    ]


def compare(
    baseline: SoftBM25,
    system: SoftBM25,
    benchmark: Benchmark,
    metrics: Sequence[str] = ("recall@10", "recall@100", "mrr@10"),
    seed: int = 0,
) -> list[Comparison]:
    """Score both indexed engines on every question and test each metric.

    Metric names are ``recall@k``, ``mrr@k`` or ``ndcg@k``.
    """
    parsed = [_parse_metric(name) for name in metrics]
    depth = max(k for _, k in parsed)
    baseline_ranked = rankings(baseline, benchmark, depth)
    system_ranked = rankings(system, benchmark, depth)
    results = []
    for name, (kind, k) in zip(metrics, parsed, strict=True):
        function = METRICS[kind]
        before = [
            function(ranked, question.relevant, k)
            for ranked, question in zip(baseline_ranked, benchmark.questions, strict=True)
        ]
        after = [
            function(ranked, question.relevant, k)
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
    if kind not in METRICS or not separator or not cutoff.isdigit() or int(cutoff) < 1:
        raise ValueError(f"unknown metric {name!r}; use recall@k, mrr@k or ndcg@k")
    return kind, int(cutoff)
