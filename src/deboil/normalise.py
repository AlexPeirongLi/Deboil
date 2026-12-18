"""Text normalisation with a map back to the original characters.

Detection works on NFKC + lowercased text; rule packs match on NFKC text with case
kept. Both strings have the same length and share one offset map
(``starts``/``ends``), so a span found in either maps back to the original text.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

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
    """Lowercase one character, keeping it unchanged if lowercasing changes its length.

    A few characters (for example "İ") lowercase to two characters. Keeping them as
    they are keeps ``cased`` and ``lowered`` the same length, so one offset map
    serves both.
    """
    lowered = character.lower()
    return lowered if len(lowered) == 1 else character


def normalise(text: str) -> NormalisedText:
    """Return the NFKC cased and lowercased forms of ``text`` with their offset map.

    Normalisation runs per grapheme cluster (a base character plus its combining
    marks), so "e" + U+0301 and the precomposed "é" give the same result. Every
    output character maps to the first original character of its cluster.
    """
    cased: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for cluster in GRAPHEME.finditer(text):
        for part in unicodedata.normalize("NFKC", cluster.group()):
            cased.append(part)
            starts.append(cluster.start())
            ends.append(cluster.end())
    cased_text = "".join(cased)
    lowered_text = "".join(_lower_one(character) for character in cased)
    return NormalisedText(text, cased_text, lowered_text, tuple(starts), tuple(ends))
