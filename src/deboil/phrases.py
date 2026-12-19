"""Phrase families: readable boilerplate phrases for the scan report.

Two stages, chosen in the prototype because it was the only method that kept a
whole penalty sentence as one family while keeping topic words out of templates:

1. Build phrases from runs of at least four boilerplate words (80% rule). A short
   word (three characters or fewer) inside a run may bridge to the next
   boilerplate word.
2. Join two phrases of the same section when exactly one word separates them,
   that word is at least half boilerplate, and both phrases occur in exactly the
   same sections.

Phrases are then grouped into families of grammar variants by the overlap of
their character runs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from deboil.detect import character_ngrams
from deboil.model import Deboil
from deboil.tokenize import base_tokens

SHORT_WORD_LENGTH = 3


@dataclass(frozen=True)
class PhraseFamily:
    """A boilerplate phrase, its grammar variants, and the sections that contain them."""

    main: str
    variants: tuple[str, ...]
    sections: tuple[int, ...]


@dataclass
class _SectionWords:
    text: str
    spans: list[tuple[int, int]]
    shares: list[float]
    runs: list[list[int]]

    def phrase(self, first: int, last: int) -> str:
        return self.text[self.spans[first][0] : self.spans[last][1]]


def section_phrases(
    model: Deboil,
    sections: Sequence[str],
    *,
    min_words: int = 4,
    gap_cover: float = 0.5,
) -> list[list[str]]:
    """The boilerplate phrases of every section.

    Phrases are in normalised lowercase text, so case and width variants of the same
    wording count as one phrase.
    """
    cover = model.config.cover_threshold
    words = [_find_runs(model, section, cover, min_words) for section in sections]

    sections_of: dict[str, set[int]] = defaultdict(set)
    for number, section in enumerate(words):
        for first, last in section.runs:
            sections_of[section.phrase(first, last)].add(number)

    result: list[list[str]] = []
    for section in words:
        joined: list[list[int]] = []
        for run in section.runs:
            if joined and _can_join(section, joined[-1], run, gap_cover, sections_of):
                joined[-1][1] = run[1]
            else:
                joined.append(list(run))
        result.append([section.phrase(first, last) for first, last in joined])
    return result


def phrase_families(
    model: Deboil,
    sections: Sequence[str],
    *,
    similarity: float = 0.5,
    gap_cover: float = 0.5,
) -> list[PhraseFamily]:
    """Group the boilerplate phrases of a collection into families, largest first."""
    counts: Counter[str] = Counter()
    where: dict[str, set[int]] = defaultdict(set)
    for number, phrases in enumerate(section_phrases(model, sections, gap_cover=gap_cover)):
        for phrase in set(phrases):
            counts[phrase] += 1
            where[phrase].add(number)

    length = model.config.ngram_length
    groups: list[tuple[str, list[str], set[int], set[str]]] = []
    for phrase, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        runs = character_ngrams(phrase, length) or {phrase}
        for _, variants, members, group_runs in groups:
            if len(runs & group_runs) / len(runs | group_runs) >= similarity:
                variants.append(phrase)
                members |= where[phrase]
                group_runs |= runs
                break
        else:
            groups.append((phrase, [], set(where[phrase]), set(runs)))

    families = [
        PhraseFamily(main, tuple(variants), tuple(sorted(members)))
        for main, variants, members, _ in groups
    ]
    return sorted(families, key=lambda family: -len(family.sections))


def _find_runs(model: Deboil, section: str, cover: float, min_words: int) -> _SectionWords:
    hidden = model.hidden_characters(section)
    text = hidden.text.lowered
    tokens = base_tokens(text)
    spans = [(token.start, token.end) for token in tokens]
    shares = [sum(hidden.hidden[start:end]) / (end - start) for start, end in spans]

    runs: list[list[int]] = []
    current: list[int] | None = None
    for index, (start, end) in enumerate(spans):
        boilerplate = shares[index] >= cover
        bridge = (
            current is not None
            and end - start <= SHORT_WORD_LENGTH
            and index + 1 < len(spans)
            and shares[index + 1] >= cover
        )
        if boilerplate or bridge:
            if current is None:
                current = [index, index]
            else:
                current[1] = index
        elif current is not None:
            runs.append(current)
            current = None
    if current is not None:
        runs.append(current)

    long_runs = [run for run in runs if run[1] - run[0] + 1 >= min_words]
    return _SectionWords(text, spans, shares, long_runs)


def _can_join(
    section: _SectionWords,
    previous: list[int],
    run: list[int],
    gap_cover: float,
    sections_of: dict[str, set[int]],
) -> bool:
    if run[0] - previous[1] != 2:
        return False
    if section.shares[previous[1] + 1] < gap_cover:
        return False
    left = section.phrase(previous[0], previous[1])
    right = section.phrase(run[0], run[1])
    return sections_of.get(left, set()) == sections_of.get(right, set())
