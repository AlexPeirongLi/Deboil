"""Scoring tokens.

Spaced languages use words. Chinese (Han characters) uses overlapping character
pairs by default, like Lucene's CJK bigram analyzer; a Han character with no Han
neighbour becomes a single-character token so it is not lost. With
``chinese="words"``, runs of Han characters are segmented into words with rjieba
(``pip install "deboil[cjk]"``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Literal

import regex

HAN_CHARACTER = regex.compile(r"\p{Han}")
# One Han character, or a run of word characters that are not Han.
BASE_TOKEN = regex.compile(r"\p{Han}|[^\W\p{Han}]+")
HAN_RUN = regex.compile(r"\p{Han}+")

ChineseTokens = Literal["bigrams", "words"]


@dataclass(frozen=True)
class Term:
    """One scoring token and its span in the normalised text."""

    text: str
    start: int
    end: int

    @property
    def is_han(self) -> bool:
        """True for Han unigrams and bigrams."""
        return HAN_CHARACTER.match(self.text) is not None


def base_tokens(text: str) -> list[Term]:
    """Split text into words and single Han characters."""
    return [Term(match.group(), match.start(), match.end()) for match in BASE_TOKEN.finditer(text)]


def scoring_terms(text: str, chinese: ChineseTokens = "bigrams") -> list[Term]:
    """Return the scoring tokens of ``text`` (already normalised and lowercased)."""
    if chinese == "words":
        return _terms_with_chinese_words(text)
    tokens = base_tokens(text)
    terms: list[Term] = []
    for index, token in enumerate(tokens):
        if not token.is_han:
            terms.append(token)
            continue
        previous_joins = index > 0 and _adjacent_han(tokens[index - 1], token)
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        if following is not None and _adjacent_han(token, following):
            terms.append(Term(token.text + following.text, token.start, following.end))
        elif not previous_joins:
            terms.append(token)
    return terms


def _terms_with_chinese_words(text: str) -> list[Term]:
    segment = _chinese_segmenter()
    terms: list[Term] = []
    for token in BASE_TOKEN.finditer(text):
        if HAN_CHARACTER.match(token.group()) is None:
            terms.append(Term(token.group(), token.start(), token.end()))
    for run in HAN_RUN.finditer(text):
        position = run.start()
        for word in segment(run.group()):
            terms.append(Term(word, position, position + len(word)))
            position += len(word)
    return sorted(terms, key=lambda term: term.start)


@cache
def _chinese_segmenter() -> Callable[[str], list[str]]:
    try:
        import rjieba
    except ImportError:
        from deboil.errors import DeboilError

        raise DeboilError(
            'chinese_tokens="words" needs rjieba: pip install "deboil[cjk]"'
        ) from None
    cut: Callable[[str], list[str]] = rjieba.cut
    return cut


def _adjacent_han(left: Term, right: Term) -> bool:
    return left.is_han and right.is_han and left.end == right.start


def term_flags(terms: Sequence[Term], hidden: Sequence[bool], cover_threshold: float) -> list[bool]:
    """Decide which terms are boilerplate, given a hidden flag per character.

    Han characters and pairs are boilerplate only if every character is hidden.
    Words, including segmented Chinese words of three or more characters, are
    boilerplate if at least ``cover_threshold`` of their characters are hidden, so
    a word is never cut into pieces.
    """
    flags: list[bool] = []
    for term in terms:
        covered = sum(hidden[term.start : term.end])
        length = term.end - term.start
        if term.is_han and length <= 2:
            flags.append(covered == length)
        else:
            flags.append(covered / length >= cover_threshold)
    return flags
