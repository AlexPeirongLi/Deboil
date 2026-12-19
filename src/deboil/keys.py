"""Document keys: the few phrases that tell one document apart from the others.

In a collection built from one template, most chunks of one document read almost
the same as the chunks of every other document. The words that tell documents
apart (party names, places, products, amounts) are rare and spread over many
chunks, so a single chunk often carries none of them and an embedding of it
cannot say which document it comes from.

``document_keys`` finds those words for each document: tokens outside the
boilerplate that occur in few documents, weighted by how often the document uses
them and how rare they are across documents (BM25-style IDF over documents).
Neighbouring key tokens are joined into phrases taken from the original text, so
"Tel Aviv" stays one phrase. ``with_keys`` writes a short header with the keys in
front of each chunk, to be embedded instead of the bare chunk; the LLM still gets
the original chunk.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

from deboil.errors import DeboilError
from deboil.mask import Mask
from deboil.model import Deboil

DEFAULT_KEY_COUNT = 8
DEFAULT_MAX_DOCUMENT_SHARE = 0.05


def document_keys(
    model: Deboil,
    sections: Sequence[str],
    documents: Sequence[str],
    count: int = DEFAULT_KEY_COUNT,
    max_document_share: float = DEFAULT_MAX_DOCUMENT_SHARE,
    masks: Sequence[Mask] | None = None,
) -> dict[str, list[str]]:
    """The ``count`` most distinctive phrases of each document, best first.

    ``documents`` names the document of each section. A token can be part of a key
    only if it is not boilerplate, contains a letter, and occurs in at most
    ``max_document_share`` of the documents (and never in more than half of them;
    at least one document is always allowed). Pass ``masks`` when the sections
    were already transformed with ``model``.
    """
    if len(documents) != len(sections):
        raise DeboilError(f"{len(documents)} document names for {len(sections)} sections")
    if count < 1:
        raise DeboilError(f"count must be at least 1, got {count}")
    if not 0 < max_document_share <= 1:
        raise DeboilError(f"max_document_share must be in (0, 1], got {max_document_share!r}")
    if masks is None:
        masks = model.transform(sections)
    elif len(masks) != len(sections):
        raise DeboilError(f"{len(masks)} masks for {len(sections)} sections")

    content_counts: dict[str, Counter[str]] = defaultdict(Counter)
    tokens_of: dict[str, set[str]] = defaultdict(set)
    for name, mask in zip(documents, masks, strict=True):
        tokens_of[name].update(mask.tokens)
        content_counts[name].update(
            token
            for token, flag in zip(mask.tokens, mask.flags, strict=True)
            if not flag and _has_letter(token)
        )
    document_total = len(tokens_of)
    document_frequency: Counter[str] = Counter()
    for tokens in tokens_of.values():
        document_frequency.update(tokens)
    limit = max(1, min(math.floor(max_document_share * document_total), document_total // 2))

    token_scores: dict[str, dict[str, float]] = {}
    for name, counts in content_counts.items():
        token_scores[name] = {
            token: (1 + math.log(frequency)) * _idf(document_frequency[token], document_total)
            for token, frequency in counts.items()
            if document_frequency[token] <= limit
        }

    phrase_scores: dict[str, dict[str, float]] = defaultdict(dict)
    surface_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for name, mask in zip(documents, masks, strict=True):
        scores = token_scores[name]
        for phrase, score in _phrases(mask, scores):
            folded = phrase.casefold()
            surface_counts[name][phrase] += 1
            if score > phrase_scores[name].get(folded, 0.0):
                phrase_scores[name][folded] = score

    keys: dict[str, list[str]] = {}
    for name in tokens_of:
        best_surface: dict[str, str] = {}
        for phrase, _ in surface_counts[name].most_common():
            best_surface.setdefault(phrase.casefold(), phrase)
        ranked = sorted(phrase_scores[name].items(), key=lambda item: (-item[1], item[0]))
        keys[name] = [best_surface[folded] for folded, _ in ranked[:count]]
    return keys


def with_keys(
    sections: Sequence[str],
    documents: Sequence[str],
    keys: Mapping[str, Sequence[str]],
    names: bool = True,
) -> list[str]:
    """Each section with a header naming its document and that document's keys.

    For embeddings and other indexing only; give the LLM the original sections.
    Leave ``names`` off when document names are opaque (hashes, numbers).
    """
    if len(documents) != len(sections):
        raise DeboilError(f"{len(documents)} document names for {len(sections)} sections")
    keyed = []
    for section, name in zip(sections, documents, strict=True):
        parts = [name] if names else []
        parts.extend(keys.get(name, ()))
        header = "; ".join(parts)
        keyed.append(f"{header}\n\n{section}" if header else section)
    return keyed


def _phrases(mask: Mask, scores: Mapping[str, float]) -> list[tuple[str, float]]:
    """Runs of neighbouring key tokens, as original text with the sum of their scores."""
    found: list[tuple[str, float]] = []
    start = end = -1
    total = 0.0
    seen: set[str] = set()
    for token, (token_start, token_end) in zip(mask.tokens, mask.spans, strict=True):
        score = scores.get(token)
        joins = start >= 0 and _only_space_between(mask.original, end, token_start)
        if score is not None and (joins or start < 0):
            if start < 0:
                start = token_start
            end = max(end, token_end)
            if token not in seen:
                total += score
                seen.add(token)
            continue
        if start >= 0:
            found.append((mask.original[start:end], total))
        start, end, total, seen = -1, -1, 0.0, set()
        if score is not None:
            start, end, total, seen = token_start, token_end, score, {token}
    if start >= 0:
        found.append((mask.original[start:end], total))
    return found


def _only_space_between(text: str, end: int, start: int) -> bool:
    return start <= end or text[end:start].isspace()


def _has_letter(token: str) -> bool:
    return any(character.isalpha() for character in token)


def _idf(document_frequency: int, total: int) -> float:
    return math.log(1 + (total - document_frequency + 0.5) / (document_frequency + 0.5))
