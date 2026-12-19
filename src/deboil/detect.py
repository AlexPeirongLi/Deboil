"""Boilerplate detector: character runs shared by many sections.

1. Collect every n-character run of each section (n = 6 by default).
2. Count the sections that contain each run, once per section.
3. Pick a threshold: "auto" takes the most common count in the histogram of
   counts, above a floor of max(3, 1% of sections). Runs that reach it are
   boilerplate.
4. Mark the characters that boilerplate runs cover.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from deboil.config import MinShare


@dataclass(frozen=True)
class Detection:
    """What fit() learns: the threshold, why it was chosen, and the boilerplate runs."""

    threshold: int
    reason: str
    boilerplate: tuple[str, ...]
    # Set when the flagged-share cap raised the threshold: (old threshold, old share, new share).
    capped: tuple[int, float, float] | None = field(default=None, compare=False)


def character_ngrams(text: str, length: int) -> set[str]:
    """Every distinct run of ``length`` characters in ``text``."""
    return {text[index : index + length] for index in range(len(text) - length + 1)}


def section_frequency(texts: Iterable[str], length: int) -> Counter[str]:
    """For every run, the number of sections that contain it (once per section)."""
    frequency: Counter[str] = Counter()
    for text in texts:
        frequency.update(character_ngrams(text, length))
    return frequency


def document_frequency(texts: Sequence[str], documents: Sequence[str], length: int) -> Counter[str]:
    """For every run, the number of documents that contain it (once per document)."""
    runs_by_document: dict[str, set[str]] = {}
    for text, document in zip(texts, documents, strict=True):
        runs_by_document.setdefault(document, set()).update(character_ngrams(text, length))
    frequency: Counter[str] = Counter()
    for runs in runs_by_document.values():
        frequency.update(runs)
    return frequency


def auto_floor(section_count: int) -> int:
    """Smallest count the automatic threshold may choose: max(3, 1% of sections)."""
    return max(3, math.ceil(section_count / 100))


MIN_PEAK_RUNS = 20
PEAK_WIDTH = 2


def peak_prominence(histogram: Counter[int], count: int, floor: int) -> float:
    """How far the histogram bin at ``count`` stands out from its neighbourhood.

    The ratio of runs at ``count`` to the largest bin between half and one and a
    half times ``count``, leaving out the ``PEAK_WIDTH`` counts on either side
    (small template variants land there). A copied template gives a sharp peak; the
    smooth spread of ordinary repeated wording gives a ratio near 1.
    """
    low = max(floor, count // 2)
    high = count + count // 2
    neighbours = [
        histogram.get(value, 0) for value in range(low, high + 1) if abs(value - count) > PEAK_WIDTH
    ]
    largest = max(neighbours, default=0)
    return math.inf if largest == 0 else histogram[count] / largest


def choose_threshold(
    frequency: Counter[str],
    section_count: int,
    min_share: MinShare,
    unit: str = "sections",
    min_prominence: float | None = None,
) -> tuple[int, str]:
    """Return the section count a run needs to be boilerplate, and the reason.

    With "auto", the threshold is the most common count at or above the floor; ties
    go to the smaller count. If no run reaches the floor, the threshold is one more
    than the number of sections, so nothing is boilerplate.

    With ``min_prominence``, that count must also be a real template peak: above
    the floor, shared by at least ``MIN_PEAK_RUNS`` runs, and at least
    ``min_prominence`` times its neighbouring bins. Otherwise nothing is boilerplate.
    """
    if min_share != "auto":
        count = max(1, math.ceil(min_share * section_count))
        return count, f"min_share {min_share} of {section_count} {unit}"
    floor = auto_floor(section_count)
    histogram = Counter(value for value in frequency.values() if value >= floor)
    if not histogram:
        return section_count + 1, f"auto: no run is shared by {floor} or more {unit}"
    count = min(histogram, key=lambda value: (-histogram[value], value))
    found = (
        f"{histogram[count]} runs are shared by exactly {count} {unit}, "
        f"the most common count at or above the floor of {floor}"
    )
    if min_prominence is not None:
        prominence = peak_prominence(histogram, count, floor)
        if count == floor:
            problem = "the counts only fall away from the floor"
        elif histogram[count] < MIN_PEAK_RUNS:
            problem = f"fewer than {MIN_PEAK_RUNS} runs share it"
        elif prominence < min_prominence:
            problem = f"prominence {prominence:.1f}, needs {min_prominence:g}"
        else:
            problem = ""
        if problem:
            return section_count + 1, (
                f"auto: no template found ({found}, but it is not a clear peak: {problem})"
            )
        return count, f"auto: template peak, {found}, prominence {prominence:.1f}"
    return count, f"auto: {found}"


def detect(
    texts: Sequence[str],
    length: int,
    min_share: MinShare,
    documents: Sequence[str] | None = None,
    flagged_share: Callable[[frozenset[str]], float] | None = None,
    max_flagged_share: float | None = None,
    min_prominence: float | None = None,
) -> Detection:
    """Find the boilerplate runs of a collection of normalised, lowercased texts.

    With ``documents`` (one document id per text), a run counts once per document
    instead of once per section, so wording repeated inside one long document does
    not count as boilerplate.

    With ``min_share`` "auto", ``flagged_share`` (the share of tokens a set of runs
    would flag) and ``max_flagged_share``, the automatic threshold is raised to the
    smallest count whose runs flag at most that share of tokens.
    """
    if documents is None:
        frequency = section_frequency(texts, length)
        threshold, reason = choose_threshold(
            frequency, len(texts), min_share, min_prominence=min_prominence
        )
    else:
        frequency = document_frequency(texts, documents, length)
        document_count = len(set(documents))
        threshold, reason = choose_threshold(
            frequency, document_count, min_share, "documents", min_prominence
        )
    capped = None
    if min_share == "auto" and flagged_share is not None and max_flagged_share is not None:
        threshold, reason, capped = cap_threshold(
            frequency, threshold, reason, flagged_share, max_flagged_share
        )
    boilerplate = tuple(sorted(run for run, count in frequency.items() if count >= threshold))
    return Detection(threshold, reason, boilerplate, capped)


def cap_threshold(
    frequency: Counter[str],
    threshold: int,
    reason: str,
    flagged_share: Callable[[frozenset[str]], float],
    limit: float,
) -> tuple[int, str, tuple[int, float, float] | None]:
    """Raise ``threshold`` until the runs it keeps flag at most ``limit`` of tokens.

    Tries the distinct counts at or above ``threshold`` with a binary search; a
    higher threshold keeps fewer runs, so the flagged share only goes down.
    """

    def share_at(count: int) -> float:
        return flagged_share(frozenset(run for run, value in frequency.items() if value >= count))

    first_share = share_at(threshold)
    if first_share <= limit:
        return threshold, reason, None
    candidates = sorted({value for value in frequency.values() if value > threshold})
    low, high = 0, len(candidates)  # candidates[high] is the first known to pass
    shares: dict[int, float] = {}
    while low < high:
        middle = (low + high) // 2
        shares[middle] = share_at(candidates[middle])
        if shares[middle] <= limit:
            high = middle
        else:
            low = middle + 1
    if high == len(candidates):
        new_threshold = (candidates[-1] if candidates else threshold) + 1
        new_share = 0.0
    else:
        new_threshold = candidates[high]
        new_share = shares[high]
    new_reason = (
        f"capped: {reason.removeprefix('auto: ')} flagged {first_share:.0%} of tokens, above "
        f"the {limit:.0%} limit; raised to {new_threshold} ({new_share:.0%} flagged)"
    )
    return new_threshold, new_reason, (threshold, first_share, new_share)


def covered_characters(
    text: str, boilerplate: frozenset[str] | set[str], length: int
) -> list[bool]:
    """A flag per character: True if any boilerplate run covers it."""
    covered = [False] * len(text)
    reach = 0  # characters before this index are already handled
    for index in range(len(text) - length + 1):
        if text[index : index + length] in boilerplate:
            for position in range(max(index, reach), index + length):
                covered[position] = True
            reach = index + length
    return covered
