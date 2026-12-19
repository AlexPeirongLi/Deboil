"""The Mask: one boilerplate decision per scoring token, shared by every output."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import regex

from deboil.detect import covered_characters
from deboil.normalise import NormalisedText, normalise
from deboil.protect import RuleSet
from deboil.tokenize import ChineseTokens, scoring_terms, term_flags

Span = tuple[int, int]

_SPACES = regex.compile(r"\s+")
# Punctuation and spaces, except opening brackets and quotes.
_TRAILING_PUNCTUATION = regex.compile(r"(?:(?![\p{Ps}\p{Pi}])[\p{P}\s])*")
_LEADING_PUNCTUATION = regex.compile(r"^(?:(?![\p{Ps}\p{Pi}])[\p{P}\s])+")


@dataclass(frozen=True)
class Mask:
    """The boilerplate decision for one section.

    Attributes:
        original: the section text as given.
        tokens: scoring tokens (normalised, lowercased).
        flags: True where the token is boilerplate.
        spans: for each token, its (start, end) in ``original``.
        protected_spans: spans of ``original`` matched by a protect rule.
        atomic_spans: spans of ``original`` matched by an atomic rule.
        boilerplate_share: share of tokens that are boilerplate (0 for no tokens).
    """

    original: str
    tokens: tuple[str, ...]
    flags: tuple[bool, ...]
    spans: tuple[Span, ...]
    protected_spans: tuple[Span, ...]
    atomic_spans: tuple[Span, ...]
    boilerplate_share: float

    def hard_text(self) -> str:
        """The section with boilerplate tokens removed, for clustering and embeddings.

        Never send this to an LLM: it is for scoring and grouping only.

        A run of boilerplate tokens is cut together with the punctuation and spaces
        that follow it, so the sentence end of a removed clause goes with it.
        """
        pieces: list[str] = []
        position = 0
        index = 0
        while index < len(self.flags):
            if not self.flags[index]:
                index += 1
                continue
            start, end = self.spans[index]
            while index + 1 < len(self.flags) and self.flags[index + 1]:
                index += 1
                end = max(end, self.spans[index][1])
            pieces.append(self.original[position:start])
            position = _skip_trailing_punctuation(self.original, max(position, end))
            index += 1
        pieces.append(self.original[position:])
        text = _SPACES.sub(" ", "".join(pieces))
        return _LEADING_PUNCTUATION.sub("", text).strip()


@dataclass(frozen=True)
class HiddenCharacters:
    """Character-level result of detection plus rule packs, on normalised text."""

    text: NormalisedText
    hidden: list[bool]
    protected: list[Span]
    atomic: list[Span]


def hide_characters(
    section: str,
    boilerplate: frozenset[str],
    ngram_length: int,
    rules: RuleSet,
    allow: Sequence[str],
) -> HiddenCharacters:
    """Decide which normalised characters of ``section`` are hidden.

    Order: cover with boilerplate runs, then un-hide protect matches, then un-hide
    atomic matches that are not fully hidden, then un-hide allow phrases. Rule
    packs match the case-preserved text; detection and allow phrases use the
    lowercased text. Both share one offset map.
    """
    text = normalise(section)
    hidden = covered_characters(text.lowered, boilerplate, ngram_length)
    protected: list[Span] = []
    for rule in rules.protect:
        for match in rule.pattern.finditer(text.cased):
            if match.end() > match.start():
                _set(hidden, match.start(), match.end(), False)
                protected.append((match.start(), match.end()))
    atomic: list[Span] = []
    for rule in rules.atomic:
        for match in rule.pattern.finditer(text.cased):
            if match.end() > match.start():
                atomic.append((match.start(), match.end()))
                if not all(hidden[match.start() : match.end()]):
                    _set(hidden, match.start(), match.end(), False)
    for phrase in allow:
        needle = normalise(phrase).lowered
        if needle:
            for match in regex.finditer(regex.escape(needle), text.lowered):
                _set(hidden, match.start(), match.end(), False)
    return HiddenCharacters(text, hidden, protected, atomic)


def build_mask(
    section: str,
    boilerplate: frozenset[str],
    ngram_length: int,
    cover_threshold: float,
    rules: RuleSet,
    allow: Sequence[str],
    chinese_tokens: ChineseTokens = "bigrams",
) -> Mask:
    """Build the Mask of one section."""
    result = hide_characters(section, boilerplate, ngram_length, rules, allow)
    text = result.text
    terms = scoring_terms(text.lowered, chinese_tokens)
    flags = term_flags(terms, result.hidden, cover_threshold)
    share = sum(flags) / len(flags) if flags else 0.0
    return Mask(
        original=section,
        tokens=tuple(term.text for term in terms),
        flags=tuple(flags),
        spans=tuple(text.original_span(term.start, term.end) for term in terms),
        protected_spans=_original_spans(text, result.protected),
        atomic_spans=_original_spans(text, result.atomic),
        boilerplate_share=share,
    )


def _skip_trailing_punctuation(text: str, position: int) -> int:
    match = _TRAILING_PUNCTUATION.match(text, position)
    return match.end() if match else position


def _set(flags: list[bool], start: int, end: int, value: bool) -> None:
    for position in range(start, end):
        flags[position] = value


def _original_spans(text: NormalisedText, spans: list[Span]) -> tuple[Span, ...]:
    return tuple(sorted({text.original_span(start, end) for start, end in spans}))
