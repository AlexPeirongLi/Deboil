"""Evaluation harness: retrieval metrics, paired significance tests, dataset loaders.

Loaders download from the original sources into a local cache; no dataset text is
shipped with deboil.
"""

from deboil.eval.datasets import (
    Benchmark,
    Question,
    cache_folder,
    load_legalbench_rag,
    load_stard,
)
from deboil.eval.metrics import character_recall, ndcg_at, recall_at, reciprocal_rank
from deboil.eval.run import Comparison, compare, rankings, score
from deboil.eval.significance import PairedResult, paired_test

__all__ = [
    "Benchmark",
    "Comparison",
    "PairedResult",
    "Question",
    "cache_folder",
    "character_recall",
    "compare",
    "load_legalbench_rag",
    "load_stard",
    "ndcg_at",
    "paired_test",
    "rankings",
    "recall_at",
    "reciprocal_rank",
    "score",
]
