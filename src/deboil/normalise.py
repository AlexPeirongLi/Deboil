"""Text normalisation with a map back to the original characters.

Detection works on NFKC + lowercased text; rule packs match on NFKC text with case
kept. Both strings have the same length and share one offset map
(``starts``/``ends``), so a span found in either maps back to the original text.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import regex

GRAPHEME = regex.compile(r"\X")


@dataclass(frozen=True)
class NormalisedText:
    """A normalised view of one original string.

    Attributes:
        original: the text as given.
        cased: NFKC text with case kept (used by rule packs).
        lowered: ``cased`` lowercased character by character (used by detection).
        starts: for every character of ``cased``/``lowered``, the index in the
            original text where its source grapheme cluster starts.
        ends: the same, for where that cluster ends (exclusive).
    """

    original: str
    cased: str
    lowered: str
    starts: tuple[int, ...]
    ends: tuple[int, ...]

    def original_span(self, start: int, end: int) -> tuple[int, int]:
        """Map a non-empty span of the normalised text back to the original text."""
        if not 0 <= start < end <= len(self.starts):
            raise ValueError(f"span ({start}, {end}) outside normalised text")
        return self.starts[start], self.ends[end - 1]


def _lower_one(character: str) -> str:
    lowered = character.lower()
    return lowered if len(lowered) == 1 else character


@lru_cache(maxsize=65536)
def _nfkc(cluster: str) -> str:
    return unicodedata.normalize("NFKC", cluster)


def normalise(text: str) -> NormalisedText:
    """Return the NFKC cased and lowercased forms of ``text`` with their offset map.

    Normalisation runs per grapheme cluster (a base character plus its combining
    marks), so "e" + U+0301 and the precomposed "é" give the same result. Every
    output character maps back to the whole cluster it came from. Lowercasing that
    would change the length of the text (for example "İ") is skipped for those
    characters, so the cased and lowercased text share one offset map.
    """
    if text.isascii() and "\r\n" not in text:
        cased_text = text
        starts: list[int] | range = range(len(text))
        ends: list[int] | range = range(1, len(text) + 1)
    else:
        cased: list[str] = []
        starts, ends = [], []
        for cluster in GRAPHEME.finditer(text):
            start, end = cluster.span()
            normalised = _nfkc(cluster.group())
            cased.append(normalised)
            starts.extend([start] * len(normalised))
            ends.extend([end] * len(normalised))
        cased_text = "".join(cased)
    lowered_text = cased_text.lower()
    if len(lowered_text) != len(cased_text):
        lowered_text = "".join(_lower_one(character) for character in cased_text)
    return NormalisedText(text, cased_text, lowered_text, tuple(starts), tuple(ends))
