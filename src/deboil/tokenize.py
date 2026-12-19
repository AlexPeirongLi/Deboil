"""Scoring tokens.

Spaced languages use words. Chinese (Han characters) uses overlapping character
pairs, like Lucene's CJK bigram analyzer; a Han character with no Han neighbour
becomes a single-character token so it is not lost.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import regex

HAN_CHARACTER = regex.compile(r"\p{Han}")
# One Han character, or a run of word characters that are not Han.
BASE_TOKEN = regex.compile(r"\p{Han}|[^\W\p{Han}]+")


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


def scoring_terms(text: str) -> list[Term]:
    """Return the scoring tokens of ``text`` (already normalised and lowercased)."""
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


def _adjacent_han(left: Term, right: Term) -> bool:
    return left.is_han and right.is_han and left.end == right.start


def term_flags(terms: Sequence[Term], hidden: Sequence[bool], cover_threshold: float) -> list[bool]:
    """Decide which terms are boilerplate, given a hidden flag per character.

    Han terms are boilerplate only if every character is hidden. Words are
    boilerplate if at least ``cover_threshold`` of their characters are hidden, so
    a word is never cut into pieces.
    """
    flags: list[bool] = []
    for term in terms:
        covered = sum(hidden[term.start : term.end])
        length = term.end - term.start
        if term.is_han:
            flags.append(covered == length)
        else:
            flags.append(covered / length >= cover_threshold)
    return flags
