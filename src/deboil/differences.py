"""What sets each document apart from the shared template.

For a collection built from one template, every document is the template plus
what was filled in or changed: party names, amounts, dates, extra clauses. This
module lists, per document,

- ``added``: the passages that are not boilerplate, in document order, and
- ``missing``: template phrases that most documents contain but this one lacks
  (a deleted or rewritten standard clause).

It is a review aid, not a redline: it shows where to look, and the passages are
cut from the original text.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from deboil.errors import DeboilError
from deboil.mask import Mask
from deboil.model import Deboil
from deboil.phrases import phrase_families

DEFAULT_COMMON_SHARE = 0.5
# Shorter leftovers (list numbers, single letters) are noise between template words.
MIN_PASSAGE_LENGTH = 3


@dataclass(frozen=True)
class Passage:
    """A piece of a document that is not template wording."""

    section: int
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class DocumentDifferences:
    """How one document differs from the template of its collection."""

    document: str
    added: tuple[Passage, ...]
    missing: tuple[str, ...]
    template_share: float


def template_differences(
    model: Deboil,
    sections: Sequence[str],
    documents: Sequence[str] | None = None,
    common_share: float = DEFAULT_COMMON_SHARE,
    masks: Sequence[Mask] | None = None,
) -> list[DocumentDifferences]:
    """The differences of every document, in order of first appearance.

    ``documents`` names the document of each section (each section is its own
    document when it is left out). A template phrase counts as missing from a
    document when at least ``common_share`` of the documents contain it.
    ``template_share`` is the share of the document's tokens that are boilerplate.
    """
    if documents is None:
        documents = [str(number) for number in range(len(sections))]
    if len(documents) != len(sections):
        raise DeboilError(f"{len(documents)} document names for {len(sections)} sections")
    if not 0 < common_share <= 1:
        raise DeboilError(f"common_share must be in (0, 1], got {common_share!r}")
    if masks is None:
        masks = model.transform(sections)
    elif len(masks) != len(sections):
        raise DeboilError(f"{len(masks)} masks for {len(sections)} sections")

    order = list(dict.fromkeys(documents))
    phrases_of: dict[str, set[str]] = defaultdict(set)
    common: list[str] = []
    for family in phrase_families(model, sections):
        holders = {documents[number] for number in family.sections}
        for name in holders:
            phrases_of[name].add(family.main)
        if len(holders) >= common_share * len(order):
            common.append(family.main)

    added: dict[str, list[Passage]] = defaultdict(list)
    flagged: dict[str, int] = defaultdict(int)
    total: dict[str, int] = defaultdict(int)
    for number, (name, mask) in enumerate(zip(documents, masks, strict=True)):
        added[name].extend(_content_passages(number, mask))
        flagged[name] += sum(mask.flags)
        total[name] += len(mask.flags)

    return [
        DocumentDifferences(
            document=name,
            added=tuple(added[name]),
            missing=tuple(phrase for phrase in common if phrase not in phrases_of[name]),
            template_share=flagged[name] / total[name] if total[name] else 0.0,
        )
        for name in order
    ]


def _content_passages(section: int, mask: Mask) -> list[Passage]:
    """Runs of non-boilerplate tokens, as spans of the original text."""
    passages: list[Passage] = []
    start = end = -1
    for flag, (token_start, token_end) in zip(mask.flags, mask.spans, strict=True):
        if flag:
            if start >= 0:
                passages.append(Passage(section, start, end, mask.original[start:end]))
                start = -1
            continue
        if start < 0:
            start = token_start
        end = max(end, token_end)
    if start >= 0:
        passages.append(Passage(section, start, end, mask.original[start:end]))
    return [
        passage
        for passage in passages
        if len(passage.text) >= MIN_PASSAGE_LENGTH and any(c.isalnum() for c in passage.text)
    ]
