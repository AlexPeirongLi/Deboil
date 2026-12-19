"""Pairwise similarity between sections, with and without boilerplate."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy
import numpy.typing as npt

from deboil.errors import DeboilError
from deboil.mask import Mask
from deboil.model import Deboil

Matrix = npt.NDArray[numpy.float64]
Embedder = Callable[[list[str]], Sequence[Sequence[float]] | npt.NDArray[numpy.floating]]


@dataclass(frozen=True)
class ConfusablePair:
    """Two sections that look alike mostly because they share boilerplate."""

    first: int
    second: int
    plain_similarity: float
    content_similarity: float

    @property
    def drop(self) -> float:
        return self.plain_similarity - self.content_similarity


def similarity_matrix(
    model: Deboil,
    sections: Sequence[str],
    method: Literal["tfidf"] | Embedder = "tfidf",
    *,
    hard: bool = True,
) -> Matrix:
    """Cosine similarity between every pair of sections.

    ``method`` is "tfidf" (scoring tokens, no extra dependencies) or a function that
    embeds a list of texts. With ``hard=True`` boilerplate is left out first; with
    ``hard=False`` the full text is compared, which is useful as a baseline.
    """
    masks = model.transform(sections)
    if method == "tfidf":
        return tfidf_similarity(masks, hard=hard)
    if not callable(method):
        raise DeboilError(f'method must be "tfidf" or a callable, got {method!r}')
    texts = [mask.hard_text() if hard else mask.original for mask in masks]
    vectors = numpy.asarray(method(texts), dtype=numpy.float64)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise DeboilError(f"embedder returned shape {vectors.shape} for {len(texts)} texts")
    return _cosine(vectors)


def tfidf_similarity(masks: Sequence[Mask], *, hard: bool = True) -> Matrix:
    """Cosine similarity of TF-IDF vectors built from the masks' scoring tokens."""
    documents = [
        [token for token, flag in zip(mask.tokens, mask.flags, strict=True) if not (hard and flag)]
        for mask in masks
    ]
    vocabulary = {
        token: index for index, token in enumerate(sorted({t for d in documents for t in d}))
    }
    total = len(documents)
    frequency: Counter[str] = Counter(token for document in documents for token in set(document))
    vectors = numpy.zeros((total, len(vocabulary)), dtype=numpy.float64)
    for row, document in enumerate(documents):
        for token, count in Counter(document).items():
            idf = math.log((1 + total) / (1 + frequency[token])) + 1
            vectors[row, vocabulary[token]] = count * idf
    return _cosine(vectors)


def confusable_pairs(
    model: Deboil, sections: Sequence[str], top: int = 10, masks: Sequence[Mask] | None = None
) -> list[ConfusablePair]:
    """Pairs whose similarity drops the most once boilerplate is left out."""
    if masks is None:
        masks = model.transform(sections)
    plain = tfidf_similarity(masks, hard=False)
    content = tfidf_similarity(masks, hard=True)
    first, second = numpy.triu_indices(len(masks), k=1)
    drops = plain[first, second] - content[first, second]
    order = numpy.lexsort((second, first, -drops))[:top]
    return [
        ConfusablePair(
            int(first[index]),
            int(second[index]),
            float(plain[first[index], second[index]]),
            float(content[first[index], second[index]]),
        )
        for index in order
        if drops[index] > 0
    ]


def _cosine(vectors: Matrix) -> Matrix:
    norms = numpy.linalg.norm(vectors, axis=1, keepdims=True)
    unit = numpy.divide(vectors, norms, out=numpy.zeros_like(vectors), where=norms > 0)
    result: Matrix = numpy.clip(unit @ unit.T, -1.0, 1.0)
    return result
