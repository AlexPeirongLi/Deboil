"""The scan report: what deboil found in a collection, and how sure it is."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from deboil.mask import Mask
from deboil.model import Deboil
from deboil.phrases import PhraseFamily, phrase_families
from deboil.similarity import ConfusablePair, confusable_pairs

RELIABLE_SECTION_COUNT = 200
CONFUSABLE_PAIRS_LIMIT = 2000


@dataclass(frozen=True)
class SectionSummary:
    id: str
    boilerplate_share: float
    tokens: int
    hard_text: str


@dataclass(frozen=True)
class ScanReport:
    section_count: int
    threshold: int
    threshold_reason: str
    boilerplate_runs: int
    mean_share: float
    affected_sections: int
    families: tuple[PhraseFamily, ...]
    confusable_pairs: tuple[ConfusablePair, ...]
    sections: tuple[SectionSummary, ...]
    section_ids: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self, *, redact: bool = False) -> dict[str, Any]:
        """Plain data for JSON. ``redact`` drops section text and keeps phrases and counts."""
        data = asdict(self)
        if redact:
            for section in data["sections"]:
                section.pop("hard_text")
        return data


def build_scan_report(
    model: Deboil,
    sections: Sequence[str],
    ids: Sequence[str] | None = None,
    masks: Sequence[Mask] | None = None,
) -> ScanReport:
    """Summarise a fitted model on a collection, sections sorted by boilerplate share."""
    if ids is None:
        ids = [str(number) for number in range(len(sections))]
    if masks is None:
        masks = model.transform(sections)
    summaries = sorted(
        (
            SectionSummary(identifier, mask.boilerplate_share, len(mask.tokens), mask.hard_text())
            for identifier, mask in zip(ids, masks, strict=True)
        ),
        key=lambda summary: (-summary.boilerplate_share, summary.id),
    )
    shares = [mask.boilerplate_share for mask in masks]
    families = phrase_families(model, sections)
    pairs = (
        confusable_pairs(model, sections, masks=masks)
        if len(sections) <= CONFUSABLE_PAIRS_LIMIT
        else []
    )
    return ScanReport(
        section_count=len(sections),
        threshold=model.threshold,
        threshold_reason=model.threshold_reason,
        boilerplate_runs=len(model.boilerplate),
        mean_share=sum(shares) / len(shares) if shares else 0.0,
        affected_sections=sum(share > 0 for share in shares),
        families=tuple(families),
        confusable_pairs=tuple(pairs),
        sections=tuple(summaries),
        section_ids=tuple(ids),
        warnings=tuple(_warnings(model, len(sections), shares)),
    )


def _warnings(model: Deboil, section_count: int, shares: Sequence[float]) -> list[str]:
    found: list[str] = []
    if model.config.min_share == "auto" and section_count < RELIABLE_SECTION_COUNT:
        found.append(
            f"only {section_count} sections: the automatic threshold is not reliable below "
            f"{RELIABLE_SECTION_COUNT}; consider setting min_share"
        )
    if not model.boilerplate:
        found.append("no boilerplate found")
    elif shares and max(shares) == 1.0:
        whole = sum(share == 1.0 for share in shares)
        found.append(f"{whole} sections are entirely boilerplate")
    return found
