"""Per-question retrieval metrics. ``ranked`` is best first; ``relevant`` is a set of ids."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence, Set


def recall_at(ranked: Sequence[Hashable], relevant: Set[Hashable], k: int) -> float:
    """Share of the relevant items found in the first ``k`` results."""
    if not relevant:
        raise ValueError("a question needs at least one relevant item")
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: Sequence[Hashable], relevant: Set[Hashable], k: int) -> float:
    """1 / rank of the first relevant item within the first ``k`` results, else 0."""
    for rank, item in enumerate(ranked[:k], 1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at(ranked: Sequence[Hashable], relevant: Set[Hashable], k: int) -> float:
    """Binary-relevance nDCG over the first ``k`` results."""
    if not relevant:
        raise ValueError("a question needs at least one relevant item")
    hits = [rank for rank, item in enumerate(ranked[:k], 1) if item in relevant]
    gain = sum(1 / math.log2(rank + 1) for rank in hits)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return gain / ideal
