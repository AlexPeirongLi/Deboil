"""Reciprocal Rank Fusion for hybrid search (BM25 plus dense retrieval)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Sequence
from typing import TypeVar

Key = TypeVar("Key", bound=Hashable)

RRF_CONSTANT = 60


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Key]], k: int = RRF_CONSTANT
) -> list[tuple[Key, float]]:
    """Merge ranked lists: each item scores the sum of 1 / (k + rank) over the lists.

    Ranks start at 1. Ties keep the order in which items were first seen.
    """
    scores: dict[Key, float] = defaultdict(float)
    first_seen: dict[Key, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] += 1 / (k + rank)
            first_seen.setdefault(item, len(first_seen))
    return sorted(scores.items(), key=lambda entry: (-entry[1], first_seen[entry[0]]))
