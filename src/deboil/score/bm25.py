"""Soft BM25: boilerplate tokens count less.

- Term count = normal occurrences + weight x boilerplate occurrences.
- Section length = all tokens (``length="plain"``, the default), or non-boilerplate
  tokens only (``length="content"``).
- IDF from the full text.
- Lucene form without the (k1 + 1) factor, so scores match bm25s and Elasticsearch.

With ``weight=1.0`` and ``length="plain"`` this is plain Lucene BM25.

When sections are indexed with the document each one comes from, whole documents
are scored too (same formula, IDF over documents) and a section's score becomes

    section score / best section score + document_weight x document score / best document score

so the sections of the best-matching document rise to the top. ``section_weight``
sets the boilerplate weight for the section scores alone: with ``weight=0.2`` and
``section_weight=1.0`` the template is turned down to choose the document, while
passages inside it are ranked on their full wording.

Document names count as well, but only as a fallback: a question word that occurs
in no section and in exactly one document name ("the NDA between DoiT and ICN"
for ``DoiT-ICN-NonDisclosure-Agreement.txt``) adds 1 to that document's relative
score, as much as the best text match. Words found in the text never use the
names, so collections whose names repeat words of the text are unaffected.
This treats document names as text: opaque names (hashes, numbers) gain nothing,
and misleading names can pull the wrong document up. Pass
``match_document_names=False`` when names are not meaningful. In collections of
near-identical documents this is what finds the right document: the few words that
tell documents apart (names, places, products) are rare per document but spread
over many sections.
"""

from __future__ import annotations

import math
import re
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
class DocumentHit:
    """One document result: its name as given at indexing, and its score."""

    name: str
    score: float


@dataclass(frozen=True)
class Hit:
    """One search result: position in the indexed sections, optional id, score."""

    position: int
    score: float
    id: str | None = None


def query_tokens(query: str, chinese: ChineseTokens = "bigrams") -> list[str]:
    """Tokenize a question the same way as sections. Questions are never masked."""
    return [term.text for term in scoring_terms(normalise(query).lowered, chinese)]


def name_tokens(name: str, chinese: ChineseTokens = "bigrams") -> list[str]:
    """Words of a document name: path and extension dropped, split at separators,
    and CamelCase words split as well (``MutualNDA_DoiT.txt`` gives mutualnda,
    doit, mutual, nda, doi, t)."""
    stem = re.split(r"[\\/]", name)[-1]
    stem = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", stem)
    words = re.sub(r"[_\-.]+", " ", stem)
    camel_split = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", words)
    tokens = query_tokens(words, chinese) + query_tokens(camel_split, chinese)
    return list(dict.fromkeys(tokens))


def lucene_idf(document_frequency: int, total: int) -> float:
    return math.log(1 + (total - document_frequency + 0.5) / (document_frequency + 0.5))


@dataclass(frozen=True)
class _Postings:
    """Scores in compressed sparse rows, one row per token: the units containing
    token t are indices[indptr[t]:indptr[t + 1]]."""

    indptr: npt.NDArray[numpy.int64]
    indices: npt.NDArray[numpy.int32]
    data: npt.NDArray[numpy.float32]
    size: int

    def score(self, rows: Sequence[int]) -> npt.NDArray[numpy.float32]:
        totals = numpy.zeros(self.size, dtype=numpy.float32)
        for row in rows:
            start, end = self.indptr[row], self.indptr[row + 1]
            totals[self.indices[start:end]] += self.data[start:end]
        return totals


def _weighted(normal: Counter[str], boilerplate: Counter[str], weight: float) -> dict[str, float]:
    counts = {token: float(count) for token, count in normal.items()}
    for token, count in boilerplate.items():
        counts[token] = counts.get(token, 0.0) + weight * count
    return counts


class SoftBM25:
    """BM25 search that turns boilerplate down instead of removing it."""

    def __init__(
        self,
        model: Deboil,
        weight: float = 0.2,
        k1: float = 1.5,
        b: float = 0.75,
        length: LengthMode = "plain",
        document_weight: float = 2.0,
        section_weight: float | None = None,
        match_document_names: bool = True,
    ) -> None:
        if not 0 <= weight <= 1:
            raise DeboilError(f"weight must be in [0, 1], got {weight!r}")
        if section_weight is not None and not 0 <= section_weight <= 1:
            raise DeboilError(f"section_weight must be in [0, 1], got {section_weight!r}")
        if k1 < 0 or not 0 <= b <= 1:
            raise DeboilError(f"need k1 >= 0 and 0 <= b <= 1, got k1={k1!r}, b={b!r}")
        if length not in ("content", "plain"):
            raise DeboilError(f'length must be "content" or "plain", got {length!r}')
        if document_weight < 0:
            raise DeboilError(f"document_weight must be >= 0, got {document_weight!r}")
        self.model = model
        self.weight = weight
        self.section_weight = weight if section_weight is None else section_weight
        self.match_document_names = match_document_names
        self.k1 = k1
        self.b = b
        self.length = length
        self.document_weight = document_weight
        self.vocabulary: dict[str, int] = {}
        self.ids: list[str] | None = None
        self.model_fingerprint: str | None = None
        self.section_count = 0
        # Precomputed scores in compressed sparse rows, one row per token: the
        # sections containing token t are indices[indptr[t]:indptr[t + 1]].
        self._indptr: npt.NDArray[numpy.int64] | None = None
        self._indices = numpy.zeros(0, dtype=numpy.int32)
        self._data = numpy.zeros(0, dtype=numpy.float32)
        self._document_postings: _Postings | None = None
        self._section_documents = numpy.zeros(0, dtype=numpy.int32)
        self.document_count = 0
        self.document_names: list[str] = []
        self._name_owners: dict[str, int] = {}

    def index(
        self,
        sections: Sequence[str],
        ids: Sequence[str] | None = None,
        documents: Sequence[str] | None = None,
    ) -> SoftBM25:
        """Mask and index the sections. Returns itself so calls can be chained.

        ``documents`` names the document each section comes from. With it, search
        also scores whole documents and, unless ``match_document_names`` is off,
        reads the names themselves as a fallback (see the module notes).
        """
        if ids is not None and len(ids) != len(sections):
            raise DeboilError(f"{len(ids)} ids for {len(sections)} sections")
        if not sections:
            raise DeboilError("cannot index an empty collection")
        return self.index_masks(self.model.transform(sections), ids, documents)

    def index_masks(
        self,
        masks: Sequence[Mask],
        ids: Sequence[str] | None = None,
        documents: Sequence[str] | None = None,
    ) -> SoftBM25:
        """Index masks that were already built with this index's model."""
        if ids is not None and len(ids) != len(masks):
            raise DeboilError(f"{len(ids)} ids for {len(masks)} sections")
        if documents is not None and len(documents) != len(masks):
            raise DeboilError(f"{len(documents)} document names for {len(masks)} sections")
        if not masks:
            raise DeboilError("cannot index an empty collection")
        normal_counts: list[Counter[str]] = []
        boilerplate_counts: list[Counter[str]] = []
        lengths: list[int] = []
        seen: set[str] = set()
        for mask in masks:
            normal: Counter[str] = Counter()
            boilerplate: Counter[str] = Counter()
            for token, flag in zip(mask.tokens, mask.flags, strict=True):
                (boilerplate if flag else normal)[token] += 1
            normal_counts.append(normal)
            boilerplate_counts.append(boilerplate)
            seen.update(normal)
            seen.update(boilerplate)
            if self.length == "content":
                lengths.append(max(1, mask.flags.count(False)))
            else:
                lengths.append(max(1, len(mask.tokens)))

        total = len(masks)
        self.vocabulary = {token: row for row, token in enumerate(sorted(seen))}
        counts_per_section = [
            _weighted(normal, boilerplate, self.section_weight)
            for normal, boilerplate in zip(normal_counts, boilerplate_counts, strict=True)
        ]
        postings = self._postings(counts_per_section, lengths)
        self._indptr, self._indices, self._data = postings.indptr, postings.indices, postings.data

        self._document_postings = None
        self._section_documents = numpy.zeros(0, dtype=numpy.int32)
        self.document_count = 0
        self.document_names = []
        self._name_owners = {}
        if documents is not None:
            numbers: dict[str, int] = {}
            section_documents = [numbers.setdefault(name, len(numbers)) for name in documents]
            document_counts: list[dict[str, float]] = [{} for _ in numbers]
            document_lengths = [0] * len(numbers)
            for number, normal, boilerplate, section_length in zip(
                section_documents, normal_counts, boilerplate_counts, lengths, strict=True
            ):
                merged = document_counts[number]
                for token, frequency in _weighted(normal, boilerplate, self.weight).items():
                    merged[token] = merged.get(token, 0.0) + frequency
                document_lengths[number] += section_length
            self._document_postings = self._postings(document_counts, document_lengths)
            self._section_documents = numpy.asarray(section_documents, dtype=numpy.int32)
            self._name_owners = self._unique_name_words(numbers)
            self.document_count = len(numbers)
            self.document_names = list(numbers)
        self.section_count = total
        self.ids = list(ids) if ids is not None else None
        self.model_fingerprint = self.model.fingerprint()
        return self

    def _unique_name_words(self, numbers: dict[str, int]) -> dict[str, int]:
        """Words that appear in exactly one document name and in no section."""
        owners: dict[str, set[int]] = {}
        for name, number in numbers.items():
            for token in name_tokens(name, self.model.config.chinese_tokens):
                if token not in self.vocabulary:
                    owners.setdefault(token, set()).add(number)
        return {token: min(found) for token, found in owners.items() if len(found) == 1}

    def _postings(self, counts: Sequence[dict[str, float]], lengths: Sequence[int]) -> _Postings:
        """BM25 term scores for each unit (section or document), stored per token."""
        total = len(counts)
        average_length = sum(lengths) / total
        frequency_of: Counter[str] = Counter()
        for unit in counts:
            frequency_of.update(unit.keys())
        idf = {token: lucene_idf(count, total) for token, count in frequency_of.items()}

        rows: list[int] = []
        columns: list[int] = []
        values: list[float] = []
        for column, (unit, unit_length) in enumerate(zip(counts, lengths, strict=True)):
            norm = self.k1 * (1 - self.b + self.b * unit_length / average_length)
            for token, frequency in unit.items():
                if frequency > 0:
                    rows.append(self.vocabulary[token])
                    columns.append(column)
                    values.append(idf[token] * frequency / (frequency + norm))

        row_array = numpy.asarray(rows, dtype=numpy.int64)
        order = numpy.argsort(row_array, kind="stable")
        row_sizes = numpy.bincount(row_array, minlength=len(self.vocabulary))
        return _Postings(
            indptr=numpy.concatenate(([0], numpy.cumsum(row_sizes))).astype(numpy.int64),
            indices=numpy.asarray(columns, dtype=numpy.int32)[order],
            data=numpy.asarray(values, dtype=numpy.float32)[order],
            size=total,
        )

    def get_scores(self, query: str) -> npt.NDArray[numpy.float32]:
        """The score of every indexed section for ``query``.

        A token repeated in the query counts once per occurrence. Without document
        names this is the BM25 score; with them, the blend in the module notes.
        """
        if self._indptr is None:
            raise NotFittedError("call index() first")
        tokens = query_tokens(query, self.model.config.chinese_tokens)
        rows = [row for token in tokens if (row := self.vocabulary.get(token)) is not None]
        sections = _Postings(self._indptr, self._indices, self._data, self.section_count)
        totals = sections.score(rows)
        if self._document_postings is None or self.document_weight == 0:
            return totals
        document_totals = self._relative_document_scores(tokens, rows)
        best_section = float(totals.max())
        if best_section > 0:
            totals /= best_section
        blended = (
            totals + numpy.float32(self.document_weight) * document_totals[self._section_documents]
        )
        return blended.astype(numpy.float32)

    def _relative_document_scores(
        self, tokens: Sequence[str], rows: Sequence[int]
    ) -> npt.NDArray[numpy.float32]:
        """Document scores divided by the best one, plus 1 for each matching name word."""
        assert self._document_postings is not None
        document_totals = self._document_postings.score(rows)
        best_document = float(document_totals.max())
        if best_document > 0:
            document_totals /= best_document
        if self.match_document_names:
            for token in set(tokens):
                owner = self._name_owners.get(token)
                if owner is not None:
                    document_totals[owner] += 1
        return document_totals

    def search_documents(self, query: str, k: int = 1) -> list[DocumentHit]:
        """The ``k`` best documents for ``query``, best first.

        Needs ``documents=`` at indexing. The score is the document's BM25 score
        relative to the best document, plus the name fallback, so the best text
        match scores 1. Use it to restrict another retriever (a vector store
        filter, for example) to the documents that deboil picks.
        """
        if self._indptr is None:
            raise NotFittedError("call index() first")
        if self._document_postings is None:
            raise DeboilError("search_documents needs documents= when indexing")
        if k < 1:
            raise DeboilError(f"k must be at least 1, got {k}")
        tokens = query_tokens(query, self.model.config.chinese_tokens)
        rows = [row for token in tokens if (row := self.vocabulary.get(token)) is not None]
        scores = self._relative_document_scores(tokens, rows)
        order = numpy.argsort(-scores, kind="stable")[:k]
        return [DocumentHit(self.document_names[number], float(scores[number])) for number in order]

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
