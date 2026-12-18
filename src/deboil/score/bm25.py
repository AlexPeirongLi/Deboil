"""Soft BM25: boilerplate tokens count less, and do not count towards length.

- Term count = normal occurrences + weight x boilerplate occurrences.
- Section length = non-boilerplate tokens only (``length="content"``).
- IDF from the full text.
- Lucene form without the (k1 + 1) factor, so scores match bm25s and Elasticsearch.

With ``weight=1.0`` and ``length="plain"`` this is plain Lucene BM25.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy
import numpy.typing as npt

from deboil.errors import DeboilError, NotFittedError
from deboil.mask import Mask
from deboil.model import Deboil
from deboil.normalise import normalise
from deboil.tokenize import scoring_terms

LengthMode = Literal["content", "plain"]


@dataclass(frozen=True)
class Hit:
    """One search result: position in the indexed sections, optional id, score."""

    position: int
    score: float
    id: str | None = None


def query_tokens(query: str) -> list[str]:
    """Tokenize a question the same way as sections. Questions are never masked."""
    return [term.text for term in scoring_terms(normalise(query).lowered)]


def lucene_idf(document_frequency: int, total: int) -> float:
    return math.log(1 + (total - document_frequency + 0.5) / (document_frequency + 0.5))


class SoftBM25:
    """BM25 search that turns boilerplate down instead of removing it."""

    def __init__(
        self,
        model: Deboil,
        weight: float = 0.2,
        k1: float = 1.5,
        b: float = 0.75,
        length: LengthMode = "content",
    ) -> None:
        if not 0 <= weight <= 1:
            raise DeboilError(f"weight must be in [0, 1], got {weight!r}")
        if k1 < 0 or not 0 <= b <= 1:
            raise DeboilError(f"need k1 >= 0 and 0 <= b <= 1, got k1={k1!r}, b={b!r}")
        if length not in ("content", "plain"):
            raise DeboilError(f'length must be "content" or "plain", got {length!r}')
        self.model = model
        self.weight = weight
        self.k1 = k1
        self.b = b
        self.length = length
        self.vocabulary: dict[str, int] = {}
        self.ids: list[str] | None = None
        self.model_fingerprint: str | None = None
        self._scores: npt.NDArray[numpy.float32] | None = None

    def index(self, sections: Sequence[str], ids: Sequence[str] | None = None) -> SoftBM25:
        """Mask and index the sections. Returns itself so calls can be chained."""
        if ids is not None and len(ids) != len(sections):
            raise DeboilError(f"{len(ids)} ids for {len(sections)} sections")
        if not sections:
            raise DeboilError("cannot index an empty collection")
        return self.index_masks(self.model.transform(sections), ids)

    def index_masks(self, masks: Sequence[Mask], ids: Sequence[str] | None = None) -> SoftBM25:
        """Index masks that were already built with this index's model."""
        counts_per_section: list[dict[str, float]] = []
        lengths: list[int] = []
        document_frequency: Counter[str] = Counter()
        for mask in masks:
            counts: dict[str, float] = {}
            for token, flag in zip(mask.tokens, mask.flags, strict=True):
                counts[token] = counts.get(token, 0.0) + (self.weight if flag else 1.0)
            counts_per_section.append(counts)
            document_frequency.update(set(mask.tokens))
            if self.length == "content":
                lengths.append(max(1, mask.flags.count(False)))
            else:
                lengths.append(max(1, len(mask.tokens)))

        total = len(masks)
        average_length = sum(lengths) / total
        self.vocabulary = {token: row for row, token in enumerate(sorted(document_frequency))}
        idf = {token: lucene_idf(count, total) for token, count in document_frequency.items()}
        scores = numpy.zeros((len(self.vocabulary), total), dtype=numpy.float32)
        for column, (counts, section_length) in enumerate(
            zip(counts_per_section, lengths, strict=True)
        ):
            norm = self.k1 * (1 - self.b + self.b * section_length / average_length)
            for token, frequency in counts.items():
                if frequency > 0:
                    scores[self.vocabulary[token], column] = (
                        idf[token] * frequency / (frequency + norm)
                    )
        self._scores = scores
        self.ids = list(ids) if ids is not None else None
        self.model_fingerprint = self.model.fingerprint()
        return self

    def get_scores(self, query: str) -> npt.NDArray[numpy.float32]:
        """The score of every indexed section for ``query``."""
        if self._scores is None:
            raise NotFittedError("call index() first")
        rows = [self.vocabulary[token] for token in query_tokens(query) if token in self.vocabulary]
        if not rows:
            return numpy.zeros(self._scores.shape[1], dtype=numpy.float32)
        result: npt.NDArray[numpy.float32] = self._scores[rows].sum(axis=0)
        return result

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """The ``k`` best sections, best first; ties go to the earlier section."""
        if k < 1:
            raise DeboilError(f"k must be at least 1, got {k}")
        scores = self.get_scores(query)
        order = sorted(range(len(scores)), key=lambda position: (-scores[position], position))
        return [
            Hit(position, float(scores[position]), self.ids[position] if self.ids else None)
            for position in order[:k]
        ]
