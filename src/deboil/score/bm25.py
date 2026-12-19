"""Soft BM25: boilerplate tokens count less.

- Term count = normal occurrences + weight x boilerplate occurrences.
- Section length = all tokens (``length="plain"``, the default), or non-boilerplate
  tokens only (``length="content"``).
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
from deboil.tokenize import ChineseTokens, scoring_terms

LengthMode = Literal["content", "plain"]


@dataclass(frozen=True)
class Hit:
    """One search result: position in the indexed sections, optional id, score."""

    position: int
    score: float
    id: str | None = None


def query_tokens(query: str, chinese: ChineseTokens = "bigrams") -> list[str]:
    """Tokenize a question the same way as sections. Questions are never masked."""
    return [term.text for term in scoring_terms(normalise(query).lowered, chinese)]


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
        length: LengthMode = "plain",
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
        self.section_count = 0
        # Precomputed scores in compressed sparse rows, one row per token: the
        # sections containing token t are indices[indptr[t]:indptr[t + 1]].
        self._indptr: npt.NDArray[numpy.int64] | None = None
        self._indices = numpy.zeros(0, dtype=numpy.int32)
        self._data = numpy.zeros(0, dtype=numpy.float32)

    def index(self, sections: Sequence[str], ids: Sequence[str] | None = None) -> SoftBM25:
        """Mask and index the sections. Returns itself so calls can be chained."""
        if ids is not None and len(ids) != len(sections):
            raise DeboilError(f"{len(ids)} ids for {len(sections)} sections")
        if not sections:
            raise DeboilError("cannot index an empty collection")
        return self.index_masks(self.model.transform(sections), ids)

    def index_masks(self, masks: Sequence[Mask], ids: Sequence[str] | None = None) -> SoftBM25:
        """Index masks that were already built with this index's model."""
        if ids is not None and len(ids) != len(masks):
            raise DeboilError(f"{len(ids)} ids for {len(masks)} sections")
        if not masks:
            raise DeboilError("cannot index an empty collection")
        counts_per_section: list[dict[str, float]] = []
        lengths: list[int] = []
        document_frequency: Counter[str] = Counter()
        for mask in masks:
            counts: dict[str, float] = {}
            for token, flag in zip(mask.tokens, mask.flags, strict=True):
                counts[token] = counts.get(token, 0.0) + (self.weight if flag else 1.0)
            counts_per_section.append(counts)
            document_frequency.update(counts.keys())
            if self.length == "content":
                lengths.append(max(1, mask.flags.count(False)))
            else:
                lengths.append(max(1, len(mask.tokens)))

        total = len(masks)
        average_length = sum(lengths) / total
        self.vocabulary = {token: row for row, token in enumerate(sorted(document_frequency))}
        idf = {token: lucene_idf(count, total) for token, count in document_frequency.items()}

        rows: list[int] = []
        columns: list[int] = []
        values: list[float] = []
        for column, (counts, section_length) in enumerate(
            zip(counts_per_section, lengths, strict=True)
        ):
            norm = self.k1 * (1 - self.b + self.b * section_length / average_length)
            for token, frequency in counts.items():
                if frequency > 0:
                    rows.append(self.vocabulary[token])
                    columns.append(column)
                    values.append(idf[token] * frequency / (frequency + norm))

        row_array = numpy.asarray(rows, dtype=numpy.int64)
        order = numpy.argsort(row_array, kind="stable")
        self._indices = numpy.asarray(columns, dtype=numpy.int32)[order]
        self._data = numpy.asarray(values, dtype=numpy.float32)[order]
        row_sizes = numpy.bincount(row_array, minlength=len(self.vocabulary))
        self._indptr = numpy.concatenate(([0], numpy.cumsum(row_sizes))).astype(numpy.int64)
        self.section_count = total
        self.ids = list(ids) if ids is not None else None
        self.model_fingerprint = self.model.fingerprint()
        return self

    def get_scores(self, query: str) -> npt.NDArray[numpy.float32]:
        """The score of every indexed section for ``query``.

        A token repeated in the query counts once per occurrence.
        """
        if self._indptr is None:
            raise NotFittedError("call index() first")
        totals = numpy.zeros(self.section_count, dtype=numpy.float32)
        for token in query_tokens(query, self.model.config.chinese_tokens):
            row = self.vocabulary.get(token)
            if row is not None:
                start, end = self._indptr[row], self._indptr[row + 1]
                totals[self._indices[start:end]] += self._data[start:end]
        return totals

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """The ``k`` best sections, best first; ties go to the earlier section."""
        if k < 1:
            raise DeboilError(f"k must be at least 1, got {k}")
        scores = self.get_scores(query)
        order = numpy.argsort(-scores, kind="stable")[:k]
        return [
            Hit(int(position), float(scores[position]), self.ids[position] if self.ids else None)
            for position in order
        ]
